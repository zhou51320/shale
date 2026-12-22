// src/kernels/cuda/gpu_sample_sm75.cu - Shale v0.3 Architecture 5B:
//   Generic GPU-side T > 0 full-vocabulary sampling (STACK == 0 && LOCAL == 0 && LDL == 0 && STL == 0).
//   Eliminates the 3.97–7.95 MB/round PCIe D2H logits copy and CPU-side 248K heap scan.

#include "strata/kernels/gpu_sample_sm75.hpp"

#include <cuda_runtime.h>

// SHALE_V081_TP2_GPU_SAMPLE
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int kGridBlocks = 64;
constexpr int kMaxCand    = 2048;
constexpr int kMaxPen     = 2048;
constexpr int kPenBlocks  = (kGpuSampleMaxPen + 255) / 256;
constexpr int kHistBins    = 64;
constexpr float kInitMargin = 12.0f;  // initial candidate filter margin
constexpr float kHistRange  = 32.0f;  // 0.5 logit/bin across [0, 32.0) for exact over+under refilter

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ bool cand_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Optional Pass 0: apply repeat / frequency / presence penalty in-place on row 0..n_rows-1 (legacy non-graph path).
__global__ void __launch_bounds__(256)
gpu_sample_penalty_kernel(float* __restrict__ logits, int n_vocab, int n_rows,
                          const int32_t* __restrict__ pen_ids, const int32_t* __restrict__ pen_cnt,
                          int n_pen, float p_rep, float p_freq, float p_pres, int vocab_lo = 0) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n_pen) return;
    const int32_t local_id = pen_ids[i] - vocab_lo;
    if (local_id < 0 || local_id >= n_vocab) return;
    const int32_t c = pen_cnt[i];
    if (c <= 0) return;
    const float sub = float(c) * p_freq + p_pres;
    for (int r = 0; r < n_rows; ++r) {
        float& l = logits[size_t(r) * size_t(n_vocab) + size_t(local_id)];
        l = (l <= 0.0f) ? (l * p_rep) : (l / p_rep);
        l -= sub;
    }
}

// Shale v0.5 D6-D: Graph-capturable exact multi-row sliding-window repeat/frequency/presence penalty kernel.
// Reads dynamic n_pen, penalty params, win_add/win_drop, and deduplicated (pen_ids, pen_cnt) directly from
// mapped pinned host memory (0 B extra VRAM, zero H2D cudaMemcpyAsync inside the Verify-Tail CUDA Graph).
// Grid = (kPenBlocks, 1, 1), Block = 256. Idle blocks beyond n_pen exit on instruction 1; 0 B STACK/LOCAL.
__global__ void __launch_bounds__(256, 4)
gpu_sample_penalty_sliding_kernel(float* __restrict__ logits, int n_vocab, int n_rows,
                                  const int32_t* __restrict__ pen_ids,
                                  const int32_t* __restrict__ pen_cnt,
                                  const GpuSampleExecParams* __restrict__ h_ep,
                                  int vocab_lo = 0) {
    const int n_pen = h_ep->n_pen;
    const int base = int(blockIdx.x) * 256;
    if (base >= n_pen) return;
    const int tid = int(threadIdx.x);
    const int i = base + tid;

    __shared__ int32_t s_add[kGpuSampleMaxRows - 1];
    __shared__ int32_t s_drop[kGpuSampleMaxRows - 1];
    if (tid < kGpuSampleMaxRows - 1) {
        s_add[tid]  = h_ep->win_add[tid];
        s_drop[tid] = h_ep->win_drop[tid];
    }
    __syncthreads();

    if (i >= n_pen) return;
    const int32_t id = pen_ids[i];
    const int32_t local_id = id - vocab_lo;
    if (local_id < 0 || local_id >= n_vocab) return;
    int32_t c = pen_cnt[i];
    const float p_rep  = h_ep->penalty_repeat;
    const float p_freq = h_ep->penalty_freq;
    const float p_pres = h_ep->penalty_present;

    for (int r = 0; r < n_rows; ++r) {
        if (r > 0) {
            if (id == s_add[r - 1])  ++c;
            if (id == s_drop[r - 1]) --c;
        }
        if (c > 0) {
            float& l = logits[size_t(r) * size_t(n_vocab) + size_t(local_id)];
            l = (l <= 0.0f) ? (l * p_rep) : (l / p_rep);
            l -= float(c) * p_freq + p_pres;
        }
    }
}

// Pass 1: per-block max reduction across n_vocab (float4 coalesced) + reset per-row counters & histogram.
// Optional Shale v0.5 D4-2: block (0,0) copies GpuSampleExecParams from mapped pinned host memory into d_ep,
// eliminating the 88-byte cudaMemcpyAsync node (and its ~12 us compute->copy->compute stall) in the tail graph.
// Grid = (64, n_rows), Block = 256.
__global__ void __launch_bounds__(256, 4)
gpu_sample_row_max_kernel(const float* __restrict__ logits, int n_vocab,
                          float* __restrict__ blk_max, int32_t* __restrict__ cand_cnt,
                          int32_t* __restrict__ hist, float* __restrict__ sum_exp,
                          GpuSampleExecParams* __restrict__ d_ep = nullptr,
                          const GpuSampleExecParams* __restrict__ h_ep = nullptr) {
    const int row = int(blockIdx.y);
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* row_p = logits + size_t(row) * size_t(n_vocab);

    if (blk == 0) {
        if (row == 0 && d_ep != nullptr && h_ep != nullptr) {
            constexpr int kWords = int(sizeof(GpuSampleExecParams) / sizeof(uint32_t));
            static_assert(sizeof(GpuSampleExecParams) % sizeof(uint32_t) == 0, "GpuSampleExecParams must be 4-byte aligned");
            static_assert(kWords <= 256, "GpuSampleExecParams must fit single-pass 256-thread copy");
            if (tid < kWords) {
                reinterpret_cast<uint32_t*>(d_ep)[tid] = reinterpret_cast<const uint32_t*>(h_ep)[tid];
            }
        }
        if (tid == 0) {
            cand_cnt[row] = 0;
            sum_exp[row]  = 0.0f;
        }
        if (tid < kHistBins) {
            hist[row * kHistBins + tid] = 0;
        }
    }

    float mx = -FLT_MAX;
    const int n4 = n_vocab >> 2;
    const int stride = kGridBlocks * 256;
    const float4* row4 = reinterpret_cast<const float4*>(row_p);
    for (int idx = blk * 256 + tid; idx < n4; idx += stride) {
        const float4 v = __ldg(row4 + idx);
        mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    if (blk == 0 && tid < (n_vocab & 3)) {
        mx = fmaxf(mx, __ldg(row_p + (n4 << 2) + tid));
    }

    mx = warp_max_f(mx);
    __shared__ float sm[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : -FLT_MAX;
        v = warp_max_f(v);
        if (lane == 0) blk_max[row * kGridBlocks + blk] = v;
    }
}

// Pass 2: compute exact row_max from 64 block maxes, filter candidates >= row_max - kInitMargin
// into cand_val/cand_id[row][0..2047], build 64-bin fine histogram over [0, kInitMargin) for zero-fallback refilter,
// and accumulate full-vocab sum_exp if need_full_sum.
// Grid = (64, n_rows), Block = 256.
__global__ void __launch_bounds__(256, 4)
gpu_sample_filter_kernel(const float* __restrict__ logits, int n_vocab,
                         const float* __restrict__ blk_max,
                         float* __restrict__ cand_val, int32_t* __restrict__ cand_id,
                         int32_t* __restrict__ cand_cnt, int32_t* __restrict__ hist,
                         float* __restrict__ sum_exp,
                         const GpuSampleExecParams* __restrict__ d_ep,
                         int vocab_lo = 0) {
    const bool need_full_sum = (d_ep->need_full_sum != 0);
    const int row = int(blockIdx.y);
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_row_max;
    __shared__ float s_w[8];
    __shared__ int32_t s_hist[kHistBins];

    if (tid < kHistBins) s_hist[tid] = 0;
    if (tid < kGridBlocks) {
        float v = warp_max_f(__ldg(blk_max + row * kGridBlocks + tid));
        if (lane == 0) s_w[warp] = v;
    }
    __syncthreads();
    if (tid == 0) {
        s_row_max = fmaxf(s_w[0], s_w[1]);
    }
    __syncthreads();

    const float rmax = s_row_max;
    const float thresh = rmax - kInitMargin;
    const float* row_p = logits + size_t(row) * size_t(n_vocab);
    float* cval_row = cand_val + size_t(row) * kMaxCand;
    int32_t* cid_row = cand_id + size_t(row) * kMaxCand;

    auto push_val = [&](float val, int id) {
        const float diff = rmax - val;
        if (diff < kHistRange) {
            const int b = min(kHistBins - 1, max(0, __float2int_rd(diff * (float(kHistBins) / kHistRange))));
            atomicAdd(&s_hist[b], 1);
            if (val >= thresh) {
                const int slot = atomicAdd(cand_cnt + row, 1);
                if (slot < kMaxCand) { cval_row[slot] = val; cid_row[slot] = id; }
            }
        }
    };

    float local_se = 0.0f;
    const int n4 = n_vocab >> 2;
    const int stride = kGridBlocks * 256;
    const float4* row4 = reinterpret_cast<const float4*>(row_p);

    for (int idx = blk * 256 + tid; idx < n4; idx += stride) {
        const float4 v = __ldg(row4 + idx);
        const int base = idx << 2;
        if (need_full_sum) {
            local_se += expf(v.x - rmax) + expf(v.y - rmax) + expf(v.z - rmax) + expf(v.w - rmax);
        }
        const int gbase = vocab_lo + base;
        push_val(v.x, gbase + 0);
        push_val(v.y, gbase + 1);
        push_val(v.z, gbase + 2);
        push_val(v.w, gbase + 3);
    }
    if (blk == 0 && tid < (n_vocab & 3)) {
        const int lid = (n4 << 2) + tid;
        const float v = __ldg(row_p + lid);
        if (need_full_sum) local_se += expf(v - rmax);
        push_val(v, vocab_lo + lid);
    }

    __syncthreads();
    if (tid < kHistBins && s_hist[tid] > 0) {
        atomicAdd(hist + row * kHistBins + tid, s_hist[tid]);
    }
    if (need_full_sum) {
        local_se = warp_sum_f(local_se);
        if (lane == 0) s_w[warp] = local_se;
        __syncthreads();
        if (warp == 0) {
            float bsum = (lane < 8) ? s_w[lane] : 0.0f;
            bsum = warp_sum_f(bsum);
            if (lane == 0) atomicAdd(sum_exp + row, bsum);
        }
    }
}

// Pass 2a (1 tiny CTA): reset cand_cnt for any row that needs refiltering (cnt > kMaxCand or cnt < top_k)
// and store the exact tight/wide refilter threshold into blk_max[row * kGridBlocks + 0].
__global__ void __launch_bounds__(64)
gpu_sample_refilter_prep_kernel(int n_vocab, const GpuSampleExecParams* __restrict__ d_ep,
                                float* __restrict__ blk_max,
                                int32_t* __restrict__ cand_cnt, const int32_t* __restrict__ hist) {
    const int top_k = d_ep->top_k;
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int cnt = cand_cnt[row];
    const bool over  = (cnt > kMaxCand);
    const bool under = (top_k > 0 && cnt < top_k && cnt < n_vocab);
    if (!over && !under) {
        if (tid == 0) blk_max[row * kGridBlocks + 1] = 0.0f; // flag: no refilter needed
        return;
    }
    __shared__ float s_w[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float v = warp_max_f(blk_max[row * kGridBlocks + tid]);
    if (lane == 0) s_w[warp] = v;
    __syncthreads();
    if (tid == 0) {
        const float rmax = fmaxf(s_w[0], s_w[1]);
        const int target_min = (top_k > 0) ? top_k : 64;
        int cum = 0;
        int best_b = -1;
        for (int b = 0; b < kHistBins; ++b) {
            const int h = hist[row * kHistBins + b];
            if (cum + h > kMaxCand) {
                if (cum >= target_min) break;
                // Even adding this single bin jumps from <target_min to >kMaxCand; keep best_b and fall back safely if needed
                best_b = b;
                cum += h;
                break;
            }
            cum += h;
            best_b = b;
            if (top_k > 0 && cum >= target_min) break;
            if (top_k == 0 && cum >= target_min && (b + 1 >= kHistBins || cum + hist[row * kHistBins + b + 1] > kMaxCand)) break;
        }
        float new_margin = (best_b >= 0) ? (float(best_b + 1) * (kHistRange / float(kHistBins))) : 64.0f;
        if (top_k > 0 && cum < top_k) new_margin = 64.0f;
        blk_max[row * kGridBlocks + 0] = rmax - new_margin;
        blk_max[row * kGridBlocks + 1] = 1.0f; // flag: refilter active
        cand_cnt[row] = 0;
    }
}

// Pass 2b: conditional refilter (instant early-exit for 99% of rows; eliminates PCIe D2H fallback!).
__global__ void __launch_bounds__(256, 4)
gpu_sample_refilter_kernel(const float* __restrict__ logits, int n_vocab,
                           const float* __restrict__ blk_max,
                           float* __restrict__ cand_val, int32_t* __restrict__ cand_id,
                           int32_t* __restrict__ cand_cnt,
                           int vocab_lo = 0) {
    const int row = int(blockIdx.y);
    if (__ldg(blk_max + row * kGridBlocks + 1) == 0.0f) return;
    const float thresh = __ldg(blk_max + row * kGridBlocks + 0);
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* row_p = logits + size_t(row) * size_t(n_vocab);
    float* cval_row = cand_val + size_t(row) * kMaxCand;
    int32_t* cid_row = cand_id + size_t(row) * kMaxCand;

    const int n4 = n_vocab >> 2;
    const int stride = kGridBlocks * 256;
    const float4* row4 = reinterpret_cast<const float4*>(row_p);
    for (int idx = blk * 256 + tid; idx < n4; idx += stride) {
        const float4 v = __ldg(row4 + idx);
        const int gbase = vocab_lo + (idx << 2);
        if (v.x >= thresh) { const int s = atomicAdd(cand_cnt + row, 1); if (s < kMaxCand) { cval_row[s] = v.x; cid_row[s] = gbase + 0; } }
        if (v.y >= thresh) { const int s = atomicAdd(cand_cnt + row, 1); if (s < kMaxCand) { cval_row[s] = v.y; cid_row[s] = gbase + 1; } }
        if (v.z >= thresh) { const int s = atomicAdd(cand_cnt + row, 1); if (s < kMaxCand) { cval_row[s] = v.z; cid_row[s] = gbase + 2; } }
        if (v.w >= thresh) { const int s = atomicAdd(cand_cnt + row, 1); if (s < kMaxCand) { cval_row[s] = v.w; cid_row[s] = gbase + 3; } }
    }
    if (blk == 0 && tid < (n_vocab & 3)) {
        const int lid = (n4 << 2) + tid;
        const float v = __ldg(row_p + lid);
        if (v >= thresh) { const int s = atomicAdd(cand_cnt + row, 1); if (s < kMaxCand) { cval_row[s] = v; cid_row[s] = vocab_lo + lid; } }
    }
}

// Pass 3: 1 block per row (256 threads). Bitonic sort candidates in SMEM (16 KiB), apply exact
// top_k -> top_p -> min_p -> temperature -> softmax -> CDF draw with u[row].
// When `draft_slots != nullptr && row < n_draft_slots`, executes exact Leviathan/Chen speculative
// rejection sampling: accepts `draft_id` if `u_acc[row] * q(draft_id) < p(draft_id)`, else samples
// from the exact normalized residual `max(0, p(x) - q_sparse(x))` (100% lossless target distribution).
// Writes out_tokens[row] = chosen_id, or -1 if degenerate fallback is required.
__global__ void __launch_bounds__(256, 2)
gpu_sample_select_kernel(const float* __restrict__ cand_val, const int32_t* __restrict__ cand_id,
                         const int32_t* __restrict__ cand_cnt, const float* __restrict__ sum_exp,
                         int n_vocab, const GpuSampleExecParams* __restrict__ d_ep,
                         const DraftDistSlot* __restrict__ draft_slots,
                         int32_t* __restrict__ out_tokens) {
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int cnt = cand_cnt[row];
    const int top_k = d_ep->top_k;
    const float top_p = d_ep->top_p;
    const float min_p = d_ep->min_p;
    const float temperature = d_ep->temperature;
    const int n_draft_slots = d_ep->n_draft_slots;
    const float u_row = d_ep->u[row];
    const float u_acc_row = d_ep->u_acc[row];

    // Degenerate / overflow safety fallback -> exact host Sampler::pick
    if (cnt <= 0 || cnt > kMaxCand || (top_k > 0 && cnt < top_k && cnt < n_vocab)) {
        if (tid == 0) out_tokens[row] = -1;
        return;
    }

    __shared__ float   s_val[kMaxCand];
    __shared__ int32_t s_id[kMaxCand];
    __shared__ int32_t s_qid[kSpecMaxCand];
    __shared__ float   s_qprob[kSpecMaxCand];
    __shared__ int32_t s_keep;
    __shared__ float   s_inv_sum_p;
    __shared__ float   s_pd;
    __shared__ int32_t s_qcnt;
    __shared__ int32_t s_draft_id;
    __shared__ float   s_draft_prob;

    int pad = 1;
    while (pad < cnt) pad <<= 1;

    const float* cval_row  = cand_val + size_t(row) * kMaxCand;
    const int32_t* cid_row = cand_id  + size_t(row) * kMaxCand;

    for (int i = tid; i < pad; i += 256) {
        if (i < cnt) {
            s_val[i] = cval_row[i];
            s_id[i]  = cid_row[i];
        } else {
            s_val[i] = -FLT_MAX;
            s_id[i]  = INT32_MAX;
        }
    }
    __syncthreads();

    // Parallel bitonic sort descending by (val, -id)
    for (int k = 2; k <= pad; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < pad; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const float va = s_val[i], vb = s_val[ixj];
                    const int32_t ia = s_id[i], ib = s_id[ixj];
                    const bool asc = ((i & k) == 0);
                    // We want descending order at the end, so asc means better element goes to lower index i
                    const bool b_better = cand_better(vb, ib, va, ia);
                    if ((asc && b_better) || (!asc && !b_better && (va != vb || ia != ib))) {
                        s_val[i]   = vb; s_id[i]   = ib;
                        s_val[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    const bool try_spec = (draft_slots != nullptr && row < n_draft_slots);

    // Now s_val[0..cnt-1] is strictly sorted descending! Perform exact filter + tempered exp in thread 0.
    if (tid == 0) {
        int keep = (top_k > 0 && top_k < cnt) ? top_k : cnt;
        const float max_l = s_val[0];
        bool need_fallback = false;

        if (top_p < 1.0f && keep > 1) {
            double denom = 0.0;
            if (top_k == 0) {
                denom = double(sum_exp[row]);
            } else {
                for (int i = 0; i < keep; ++i) denom += exp(double(s_val[i] - max_l));
            }
            if (denom > 0.0) {
                double cum = 0.0;
                int new_keep = keep;
                bool reached_top_p = false;
                for (int i = 0; i < keep; ++i) {
                    cum += exp(double(s_val[i] - max_l)) / denom;
                    if (cum >= double(top_p)) {
                        new_keep = i + 1;
                        reached_top_p = true;
                        break;
                    }
                }
                if (top_k == 0 && !reached_top_p && cnt < n_vocab) {
                    need_fallback = true;
                }
                keep = new_keep;
            }
        } else if (top_k == 0 && top_p < 1.0f && cnt < n_vocab) {
            const double denom = double(sum_exp[row]);
            if (denom > 0.0 && (1.0 / denom) < double(top_p)) {
                need_fallback = true;
            }
        }

        if (!need_fallback && min_p > 0.0f && keep > 1) {
            const float floor_l = max_l + logf(min_p);
            int new_keep = 1;
            while (new_keep < keep && s_val[new_keep] >= floor_l) ++new_keep;
            if (top_k == 0 && top_p >= 1.0f && new_keep == cnt && cnt < n_vocab) {
                need_fallback = true;
            }
            keep = new_keep;
        }

        if (need_fallback) {
            s_qcnt = 0;
            out_tokens[row] = -1;
        } else {
            const float inv_t = 1.0f / temperature;
            double sum_p = 0.0;
            for (int i = 0; i < keep; ++i) {
                const float p = float(exp(double((s_val[i] - max_l) * inv_t)));
                s_val[i] = p;
                sum_p += double(p);
            }

            int qcnt = 0;
            if (try_spec && sum_p > 0.0) {
                const DraftDistSlot& ds = draft_slots[row];
                if (ds.count > 0 && ds.count <= kSpecMaxCand && ds.draft_prob > 0.0f) {
                    qcnt = ds.count;
                    s_draft_id   = ds.draft_id;
                    s_draft_prob = ds.draft_prob;
                }
            }
            s_qcnt = qcnt;
            s_keep = keep;
            s_inv_sum_p = (sum_p > 0.0) ? float(1.0 / sum_p) : 0.0f;
            s_pd = 0.0f;

            if (qcnt == 0) {
                const double target = double(u_row) * sum_p;
                double acc = 0.0;
                int chosen = keep - 1;
                for (int i = 0; i < keep; ++i) {
                    acc += double(s_val[i]);
                    if (acc >= target) {
                        chosen = i;
                        break;
                    }
                }
                out_tokens[row] = s_id[chosen];
            }
        }
    }
    __syncthreads();

    const int qcnt = s_qcnt;
    if (qcnt <= 0) return;

    // Parallel exact rejection + residual distribution computation (<= 0.5 us even at keep=2048)
    const DraftDistSlot& ds = draft_slots[row];
    if (tid < qcnt) {
        s_qid[tid]   = ds.id[tid];
        s_qprob[tid] = ds.prob[tid];
    }
    __syncthreads();

    const int keep = s_keep;
    const float inv_sum_p = s_inv_sum_p;
    const int32_t draft_id = s_draft_id;

    for (int i = tid; i < keep; i += 256) {
        const float p = s_val[i] * inv_sum_p;
        const int32_t id = s_id[i];
        if (id == draft_id) s_pd = p;
        float q = 0.0f;
        for (int j = 0; j < qcnt; ++j) {
            if (s_qid[j] == id) {
                q = s_qprob[j];
                break;
            }
        }
        s_val[i] = fmaxf(0.0f, p - q);
    }
    __syncthreads();

    if (tid == 0) {
        const float pd = s_pd;
        if (pd > 0.0f && double(u_acc_row) * double(s_draft_prob) < double(pd)) {
            out_tokens[row] = draft_id;
            return;
        }
        double sum_r = 0.0;
        for (int i = 0; i < keep; ++i) sum_r += double(s_val[i]);
        if (sum_r <= 0.0) {
            out_tokens[row] = (pd > 0.0f) ? draft_id : s_id[0];
            return;
        }
        const double target = double(u_row) * sum_r;
        double acc = 0.0;
        int chosen = keep - 1;
        for (int i = 0; i < keep; ++i) {
            acc += double(s_val[i]);
            if (acc >= target) {
                chosen = i;
                break;
            }
        }
        out_tokens[row] = s_id[chosen];
    }
}

// Pass 3 (TP=2 sharded vocab): 1 block per row (256 threads), 16 KiB SMEM bitonic sort, 0 B stack / 0 B spill.
// Exports descending top-128 (val, global_id) + exact shard max_val, cutoff upper bound, and sum_exp.
__global__ void __launch_bounds__(256, 2)
gpu_sample_tp2_extract_kernel(const float* __restrict__ cand_val,
                              const int32_t* __restrict__ cand_id,
                              const int32_t* __restrict__ cand_cnt,
                              const float* __restrict__ blk_max,
                              const float* __restrict__ sum_exp,
                              int n_vocab_local,
                              const GpuSampleExecParams* __restrict__ d_ep,
                              Tp2RowExport* __restrict__ out_export) {
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int cnt = cand_cnt[row];
    const int top_k = d_ep->top_k;
    Tp2RowExport* dst = out_export + row;

    if (cnt <= 0 || cnt > kMaxCand || top_k > kTp2ExportCand ||
        (top_k > 0 && cnt < top_k && cnt < n_vocab_local)) {
        if (tid == 0) {
            dst->count    = -1;
            dst->cand_cnt = cnt;
            dst->max_val  = -FLT_MAX;
            dst->cutoff   = FLT_MAX;
            dst->sum_exp  = 0.0f;
        }
        return;
    }

    __shared__ float   s_val[kMaxCand];
    __shared__ int32_t s_id[kMaxCand];

    int pad = 1;
    while (pad < cnt) pad <<= 1;

    const float*   cval_row = cand_val + size_t(row) * kMaxCand;
    const int32_t* cid_row  = cand_id  + size_t(row) * kMaxCand;

    for (int i = tid; i < pad; i += 256) {
        if (i < cnt) {
            s_val[i] = cval_row[i];
            s_id[i]  = cid_row[i];
        } else {
            s_val[i] = -FLT_MAX;
            s_id[i]  = INT32_MAX;
        }
    }
    __syncthreads();

    // Parallel bitonic sort descending by (val, -id)
    for (int k = 2; k <= pad; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < pad; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const float va = s_val[i], vb = s_val[ixj];
                    const int32_t ia = s_id[i], ib = s_id[ixj];
                    const bool asc = ((i & k) == 0);
                    const bool b_better = cand_better(vb, ib, va, ia);
                    if ((asc && b_better) || (!asc && !b_better && (va != vb || ia != ib))) {
                        s_val[i]   = vb; s_id[i]   = ib;
                        s_val[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    const int n_out = (cnt < kTp2ExportCand) ? cnt : kTp2ExportCand;
    if (tid < n_out) {
        dst->val[tid] = s_val[tid];
        dst->id[tid]  = s_id[tid];
    }
    if (tid == 0) {
        const float rmax = s_val[0];
        const bool refiltered = (__ldg(blk_max + row * kGridBlocks + 1) != 0.0f);
        const float thresh = refiltered ? __ldg(blk_max + row * kGridBlocks + 0) : (rmax - kInitMargin);
        float cutoff = -FLT_MAX;
        if (cnt > kTp2ExportCand) {
            cutoff = s_val[kTp2ExportCand - 1];
        } else if (cnt < n_vocab_local) {
            cutoff = thresh;
        }
        dst->count    = n_out;
        dst->cand_cnt = cnt;
        dst->max_val  = rmax;
        dst->cutoff   = cutoff;
        dst->sum_exp  = sum_exp[row];
    }
}

// SHALE_V082_TP2_MAX_SPEED: 2-Kernel 1-Pass Exact Top-32 Fast Path (0 B stack / 0 B spill on sm_75).
// Reads wlogits_ ONCE per verify step into 8 KiB SMEM per CTA (64 CTAs/row, chunk <= 2048 floats,
// covering n_vocab_local <= 131,072), extracts exact per-CTA Top-K (1 <= K <= 32) via warp-shuffle
// argmax, then reduces 64*K <= 2048 candidates in 1 CTA directly into Tp2RowExport.
constexpr int kTopk32Parts    = 64;
constexpr int kTopk32ChunkCap = 2048;

__global__ void __launch_bounds__(256, 4)
gpu_sample_tp2_topk32_part_kernel(const float* __restrict__ logits, int n_vocab_local,
                                  float* __restrict__ cand_val, int32_t* __restrict__ cand_id,
                                  const GpuSampleExecParams* __restrict__ h_ep,
                                  int vocab_lo) {
    const int row  = int(blockIdx.y);
    const int blk  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ int s_k;
    if (tid == 0) {
        int k = h_ep->top_k;
        if (k < 1) k = 1;
        if (k > 32) k = 32;
        s_k = k;
    }
    __syncthreads();
    const int k_out = s_k;

    const int chunk_sz = (n_vocab_local + kTopk32Parts - 1) / kTopk32Parts;
    const int lo  = blk * chunk_sz;
    const int hi  = (lo + chunk_sz < n_vocab_local) ? (lo + chunk_sz) : n_vocab_local;
    const int len = (hi > lo) ? (hi - lo) : 0;

    __shared__ float   s_buf[kTopk32ChunkCap];
    __shared__ float   s_wval[8];
    __shared__ int32_t s_wid[8];

    const float* src = logits + size_t(row) * size_t(n_vocab_local) + size_t(lo);
    for (int i = tid; i < len; i += 256) {
        float v = __ldg(src + i);
        if (!(v > -3.0e38f)) v = -3.0e38f;   // NaN/-Inf safe; keeps every valid slot strictly > -FLT_MAX
        s_buf[i] = v;
    }
    __syncthreads();

    float*   cval_row = cand_val + size_t(row) * kMaxCand;
    int32_t* cid_row  = cand_id  + size_t(row) * kMaxCand;

    for (int r = 0; r < k_out; ++r) {
        float   bv = -FLT_MAX;
        int32_t bi = INT32_MAX;
        for (int i = tid; i < len; i += 256) {
            const float v = s_buf[i];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_wval[warp] = bv;
            s_wid[warp]  = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float   wv = (lane < 8) ? s_wval[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? s_wid[lane]  : INT32_MAX;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                const int out_pos = blk * k_out + r;
                if (wi < len && wv > -FLT_MAX) {
                    cval_row[out_pos] = wv;
                    cid_row[out_pos]  = vocab_lo + lo + wi;
                    s_buf[wi] = -FLT_MAX;
                } else {
                    cval_row[out_pos] = -FLT_MAX;
                    cid_row[out_pos]  = INT32_MAX;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
gpu_sample_tp2_topk32_reduce_kernel(const float* __restrict__ cand_val,
                                    const int32_t* __restrict__ cand_id,
                                    int n_vocab_local,
                                    const GpuSampleExecParams* __restrict__ h_ep,
                                    Tp2RowExport* __restrict__ out_export) {
    const int row  = int(blockIdx.y);
    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ int s_k;
    if (tid == 0) {
        int k = h_ep->top_k;
        if (k < 1) k = 1;
        if (k > 32) k = 32;
        s_k = k;
    }
    __syncthreads();
    const int k_out = s_k;
    const int n_in  = kTopk32Parts * k_out;
    const int out_k = (k_out < n_vocab_local) ? k_out : n_vocab_local;

    __shared__ float   s_val[kMaxCand];
    __shared__ int32_t s_id[kMaxCand];
    __shared__ float   s_wval[8];
    __shared__ int32_t s_wid[8];
    __shared__ int32_t s_wpos[8];

    const float*   cval_row = cand_val + size_t(row) * kMaxCand;
    const int32_t* cid_row  = cand_id  + size_t(row) * kMaxCand;
    for (int i = tid; i < n_in; i += 256) {
        s_val[i] = cval_row[i];
        s_id[i]  = cid_row[i];
    }
    __syncthreads();

    Tp2RowExport* dst = out_export + row;
    for (int r = 0; r < out_k; ++r) {
        float   bv   = -FLT_MAX;
        int32_t bid  = INT32_MAX;
        int32_t bpos = -1;
        for (int i = tid; i < n_in; i += 256) {
            const float   v  = s_val[i];
            const int32_t id = s_id[i];
            if (v > -FLT_MAX && cand_better(v, id, bv, bid)) {
                bv   = v;
                bid  = id;
                bpos = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov   = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oid  = __shfl_xor_sync(0xffffffffu, bid, off);
            const int32_t opos = __shfl_xor_sync(0xffffffffu, bpos, off);
            if (ov > -FLT_MAX && cand_better(ov, oid, bv, bid)) {
                bv   = ov;
                bid  = oid;
                bpos = opos;
            }
        }
        if (lane == 0) {
            s_wval[warp] = bv;
            s_wid[warp]  = bid;
            s_wpos[warp] = bpos;
        }
        __syncthreads();
        if (warp == 0) {
            float   wv   = (lane < 8) ? s_wval[lane] : -FLT_MAX;
            int32_t wid  = (lane < 8) ? s_wid[lane]  : INT32_MAX;
            int32_t wpos = (lane < 8) ? s_wpos[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov   = __shfl_xor_sync(0xffffffffu, wv, off);
                const int32_t oid  = __shfl_xor_sync(0xffffffffu, wid, off);
                const int32_t opos = __shfl_xor_sync(0xffffffffu, wpos, off);
                if (ov > -FLT_MAX && cand_better(ov, oid, wv, wid)) {
                    wv   = ov;
                    wid  = oid;
                    wpos = opos;
                }
            }
            if (lane == 0) {
                dst->val[r] = wv;
                dst->id[r]  = wid;
                if (wpos >= 0 && wpos < n_in) s_val[wpos] = -FLT_MAX;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        dst->count    = out_k;
        dst->cand_cnt = out_k;
        dst->max_val  = (out_k > 0) ? dst->val[0] : -FLT_MAX;
        dst->cutoff   = (out_k > 0) ? dst->val[out_k - 1] : FLT_MAX;
        dst->sum_exp  = 0.0f;
    }
}

}  // namespace

bool gpu_sample_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GPU_SAMPLE");
        if (v && v[0] != '\0') return std::atoi(v) != 0;
        return true;
    }();
    return on;
}

bool spec_reject_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SPEC_REJECT");
        if (v && v[0] != '\0') return std::atoi(v) != 0;
        return true;
    }();
    return on;
}

bool gpu_penalty_v05_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GPU_PENALTY_V05");
        if (v && v[0] != '\0') return std::atoi(v) != 0;
        return true;
    }();
    return on;
}

bool tp2_gpu_sample_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TP2_GPU_SAMPLE");
        if (v && v[0] != '\0') return std::atoi(v) != 0;
        return true;
    }();
    return on;
}

bool tp2_topk32_1pass_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TP2_TOPK32_1PASS");
        if (v && v[0] != '\0') return std::atoi(v) != 0;
        return true;
    }();
    return on;
}

bool gpu_sample_sm75_init(GpuSampleState* st, int max_rows, bool tp2_mode) {
    if (!st || max_rows <= 0 || max_rows > kGpuSampleMaxRows) return false;
    gpu_sample_sm75_free(st);
    st->max_rows = max_rows;
    const auto fail = [&] { gpu_sample_sm75_free(st); return false; };
    if (cudaMalloc(&st->d_blk_max,     size_t(max_rows) * kGridBlocks * sizeof(float)) != cudaSuccess) return fail();
    if (cudaMalloc(&st->d_cand_val,    size_t(max_rows) * kMaxCand * sizeof(float)) != cudaSuccess) return fail();
    if (cudaMalloc(&st->d_cand_id,     size_t(max_rows) * kMaxCand * sizeof(int32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&st->d_cand_cnt,    size_t(max_rows) * sizeof(int32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&st->d_hist,        size_t(max_rows) * kHistBins * sizeof(int32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&st->d_sum_exp,     size_t(max_rows) * sizeof(float)) != cudaSuccess) return fail();
    if (cudaMalloc(&st->d_sampled,     size_t(max_rows) * sizeof(int32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&st->d_pen_ids,     size_t(kMaxPen) * sizeof(int32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&st->d_pen_cnt,     size_t(kMaxPen) * sizeof(int32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&st->d_draft_slots, size_t(kSpecMaxSlots) * sizeof(DraftDistSlot)) != cudaSuccess) return fail();
    if (cudaMalloc(&st->d_draft_spec,  sizeof(DraftSpecParams)) != cudaSuccess) return fail();
    if (cudaMalloc(&st->d_exec_params, sizeof(GpuSampleExecParams)) != cudaSuccess) return fail();
    if (cudaHostAlloc(&st->h_sampled,     size_t(max_rows) * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess) return fail();
    if (cudaHostAlloc(&st->h_pen_ids,     size_t(kGpuSampleMaxPen) * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess) return fail();
    if (cudaHostAlloc(&st->h_pen_cnt,     size_t(kGpuSampleMaxPen) * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess) return fail();
    if (cudaHostAlloc(&st->h_draft_spec,  sizeof(DraftSpecParams), cudaHostAllocMapped) != cudaSuccess) return fail();
    if (cudaHostAlloc(&st->h_exec_params, sizeof(GpuSampleExecParams), cudaHostAllocMapped) != cudaSuccess) return fail();
    if (tp2_mode) {
        if (cudaMalloc(&st->d_tp2_export, size_t(max_rows) * sizeof(Tp2RowExport)) != cudaSuccess) return fail();
        if (cudaHostAlloc(&st->h_tp2_export, size_t(max_rows) * sizeof(Tp2RowExport), cudaHostAllocMapped) != cudaSuccess) return fail();
        if (cudaHostAlloc(&st->h_draft_slots, size_t(kSpecMaxSlots) * sizeof(DraftDistSlot), cudaHostAllocMapped) != cudaSuccess) return fail();
        (void) cudaMemset(st->d_tp2_export, 0, size_t(max_rows) * sizeof(Tp2RowExport));
        std::memset(st->h_tp2_export, 0, size_t(max_rows) * sizeof(Tp2RowExport));
        std::memset(st->h_draft_slots, 0, size_t(kSpecMaxSlots) * sizeof(DraftDistSlot));
    }
    *st->h_draft_spec  = DraftSpecParams{};
    *st->h_exec_params = GpuSampleExecParams{};
    (void) cudaMemset(st->d_draft_spec,  0, sizeof(DraftSpecParams));
    (void) cudaMemset(st->d_exec_params, 0, sizeof(GpuSampleExecParams));
    (void) cudaMemset(st->d_draft_slots, 0, size_t(kSpecMaxSlots) * sizeof(DraftDistSlot));
    st->ready = true;
    return true;
}

void gpu_sample_sm75_free(GpuSampleState* st) {
    if (!st) return;
    if (st->d_blk_max)     cudaFree(st->d_blk_max);
    if (st->d_cand_val)    cudaFree(st->d_cand_val);
    if (st->d_cand_id)     cudaFree(st->d_cand_id);
    if (st->d_cand_cnt)    cudaFree(st->d_cand_cnt);
    if (st->d_hist)        cudaFree(st->d_hist);
    if (st->d_sum_exp)     cudaFree(st->d_sum_exp);
    if (st->d_sampled)     cudaFree(st->d_sampled);
    if (st->d_pen_ids)     cudaFree(st->d_pen_ids);
    if (st->d_pen_cnt)     cudaFree(st->d_pen_cnt);
    if (st->d_draft_slots) cudaFree(st->d_draft_slots);
    if (st->d_draft_spec)  cudaFree(st->d_draft_spec);
    if (st->d_exec_params) cudaFree(st->d_exec_params);
    if (st->d_tp2_export)  cudaFree(st->d_tp2_export);
    if (st->h_sampled)     cudaFreeHost(st->h_sampled);
    if (st->h_pen_ids)     cudaFreeHost(st->h_pen_ids);
    if (st->h_pen_cnt)     cudaFreeHost(st->h_pen_cnt);
    if (st->h_draft_spec)  cudaFreeHost(st->h_draft_spec);
    if (st->h_exec_params) cudaFreeHost(st->h_exec_params);
    if (st->h_tp2_export)  cudaFreeHost(st->h_tp2_export);
    if (st->h_draft_slots) cudaFreeHost(st->h_draft_slots);
    *st = GpuSampleState{};
}

void gpu_sample_sm75_set_exec_params(GpuSampleState* st, const GpuSampleParams& params) {
    if (!st || !st->ready || !st->h_exec_params) return;
    GpuSampleExecParams ep{};
    ep.temperature     = params.temperature;
    ep.top_p           = params.top_p;
    ep.min_p           = params.min_p;
    ep.top_k           = params.top_k;
    ep.n_draft_slots   = (params.n_draft_slots > 0 && params.draft_slots) ? params.n_draft_slots : 0;
    ep.need_full_sum   = (params.top_k == 0 && params.top_p < 1.0f) ? 1 : 0;
    ep.penalty_repeat  = params.penalty_repeat;
    ep.penalty_freq    = params.penalty_freq;
    ep.penalty_present = params.penalty_present;
    if (params.n_pen > 0 && params.n_pen <= kGpuSampleMaxPen && params.pen_ids && params.pen_cnt &&
        st->h_pen_ids && st->h_pen_cnt) {
        ep.n_pen = params.n_pen;
        std::memcpy(st->h_pen_ids, params.pen_ids, size_t(params.n_pen) * sizeof(int32_t));
        std::memcpy(st->h_pen_cnt, params.pen_cnt, size_t(params.n_pen) * sizeof(int32_t));
    } else {
        ep.n_pen = 0;
    }
    for (int i = 0; i < kGpuSampleMaxRows; ++i) {
        ep.u[i]     = params.u[i];
        ep.u_acc[i] = params.u_acc[i];
    }
    for (int i = 0; i < kGpuSampleMaxRows - 1; ++i) {
        ep.win_add[i]  = params.win_add[i];
        ep.win_drop[i] = params.win_drop[i];
    }
    *st->h_exec_params = ep;
}

static bool gpu_sample_d4_inline_ep_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_D4_V05");
        if (v != nullptr && v[0] != '\0') return (std::atoi(v) & 2) != 0;
        return true;
    }();
    return on;
}

bool gpu_sample_sm75_launch_graphed(GpuSampleState* st, float* d_logits, int n_vocab, int n_rows, void* stream,
                                    bool with_penalty) {
    if (!st || !st->ready || !d_logits || !st->d_exec_params || !st->h_exec_params ||
        n_vocab <= 0 || n_rows <= 0 || n_rows > st->max_rows)
        return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (with_penalty) {
        if (!st->h_pen_ids || !st->h_pen_cnt) return false;
        gpu_sample_penalty_sliding_kernel<<<unsigned(kPenBlocks), 256, 0, cs>>>(
            d_logits, n_vocab, n_rows, st->h_pen_ids, st->h_pen_cnt, st->h_exec_params);
    }
    const bool inline_ep = gpu_sample_d4_inline_ep_on();
    if (!inline_ep) {
        if (cudaMemcpyAsync(st->d_exec_params, st->h_exec_params, sizeof(GpuSampleExecParams),
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) return false;
    }

    const dim3 grid_scan{static_cast<unsigned>(kGridBlocks), static_cast<unsigned>(n_rows), 1u};
    gpu_sample_row_max_kernel<<<grid_scan, 256, 0, cs>>>(
        d_logits, n_vocab, st->d_blk_max, st->d_cand_cnt, st->d_hist, st->d_sum_exp,
        inline_ep ? st->d_exec_params : nullptr, inline_ep ? st->h_exec_params : nullptr);
    gpu_sample_filter_kernel<<<grid_scan, 256, 0, cs>>>(
        d_logits, n_vocab, st->d_blk_max, st->d_cand_val, st->d_cand_id,
        st->d_cand_cnt, st->d_hist, st->d_sum_exp, st->d_exec_params);

    const dim3 grid_row{1u, static_cast<unsigned>(n_rows), 1u};
    gpu_sample_refilter_prep_kernel<<<grid_row, 64, 0, cs>>>(
        n_vocab, st->d_exec_params, st->d_blk_max, st->d_cand_cnt, st->d_hist);
    gpu_sample_refilter_kernel<<<grid_scan, 256, 0, cs>>>(
        d_logits, n_vocab, st->d_blk_max, st->d_cand_val, st->d_cand_id, st->d_cand_cnt);
    gpu_sample_select_kernel<<<grid_row, 256, 0, cs>>>(
        st->d_cand_val, st->d_cand_id, st->d_cand_cnt, st->d_sum_exp,
        n_vocab, st->d_exec_params, st->d_draft_slots, st->d_sampled);

    if (cudaMemcpyAsync(st->h_sampled, st->d_sampled, size_t(n_rows) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) return false;
    return cudaGetLastError() == cudaSuccess;
}

bool gpu_sample_sm75_launch(GpuSampleState* st, float* d_logits, int n_vocab, int n_rows,
                            const GpuSampleParams& params, void* stream) {
    if (!st || !st->ready || !d_logits || n_vocab <= 0 || n_rows <= 0 || n_rows > st->max_rows || params.temperature <= 0.0f)
        return false;
    const bool pen_v05 = gpu_penalty_v05_enabled();
    const int max_pen = pen_v05 ? kGpuSampleMaxPen : kMaxPen;
    if (params.n_pen > max_pen) return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (pen_v05 && params.n_pen > 0 && params.pen_ids && params.pen_cnt) {
        gpu_sample_sm75_set_exec_params(st, params);
        return gpu_sample_sm75_launch_graphed(st, d_logits, n_vocab, n_rows, stream, /*with_penalty=*/true);
    }

    if (params.n_pen > 0 && params.pen_ids && params.pen_cnt) {
        if (cudaMemcpyAsync(st->d_pen_ids, params.pen_ids, size_t(params.n_pen) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) return false;
        if (cudaMemcpyAsync(st->d_pen_cnt, params.pen_cnt, size_t(params.n_pen) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) return false;
        const unsigned pgrid = unsigned((params.n_pen + 255) / 256);
        gpu_sample_penalty_kernel<<<pgrid, 256, 0, cs>>>(
            d_logits, n_vocab, n_rows, st->d_pen_ids, st->d_pen_cnt, params.n_pen,
            params.penalty_repeat, params.penalty_freq, params.penalty_present);
    }

    gpu_sample_sm75_set_exec_params(st, params);
    return gpu_sample_sm75_launch_graphed(st, d_logits, n_vocab, n_rows, stream, /*with_penalty=*/false);
}

bool gpu_sample_sm75_launch_tp2_graphed(GpuSampleState* st, float* d_logits, int n_vocab_local, int n_rows,
                                        void* stream, bool with_penalty, int vocab_lo, bool copy_draft_slots) {
    if (!st || !st->ready || !d_logits || !st->d_exec_params || !st->h_exec_params ||
        !st->d_tp2_export || !st->h_tp2_export ||
        n_vocab_local <= 0 || n_rows <= 0 || n_rows > st->max_rows)
        return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (with_penalty) {
        if (!st->h_pen_ids || !st->h_pen_cnt) return false;
        gpu_sample_penalty_sliding_kernel<<<unsigned(kPenBlocks), 256, 0, cs>>>(
            d_logits, n_vocab_local, n_rows, st->h_pen_ids, st->h_pen_cnt, st->h_exec_params, vocab_lo);
    }
    const bool inline_ep = gpu_sample_d4_inline_ep_on();
    if (!inline_ep) {
        if (cudaMemcpyAsync(st->d_exec_params, st->h_exec_params, sizeof(GpuSampleExecParams),
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) return false;
    }

    const dim3 grid_scan{static_cast<unsigned>(kGridBlocks), static_cast<unsigned>(n_rows), 1u};
    gpu_sample_row_max_kernel<<<grid_scan, 256, 0, cs>>>(
        d_logits, n_vocab_local, st->d_blk_max, st->d_cand_cnt, st->d_hist, st->d_sum_exp,
        inline_ep ? st->d_exec_params : nullptr, inline_ep ? st->h_exec_params : nullptr);
    gpu_sample_filter_kernel<<<grid_scan, 256, 0, cs>>>(
        d_logits, n_vocab_local, st->d_blk_max, st->d_cand_val, st->d_cand_id,
        st->d_cand_cnt, st->d_hist, st->d_sum_exp, st->d_exec_params, vocab_lo);

    const dim3 grid_row{1u, static_cast<unsigned>(n_rows), 1u};
    gpu_sample_refilter_prep_kernel<<<grid_row, 64, 0, cs>>>(
        n_vocab_local, st->d_exec_params, st->d_blk_max, st->d_cand_cnt, st->d_hist);
    gpu_sample_refilter_kernel<<<grid_scan, 256, 0, cs>>>(
        d_logits, n_vocab_local, st->d_blk_max, st->d_cand_val, st->d_cand_id, st->d_cand_cnt, vocab_lo);
    gpu_sample_tp2_extract_kernel<<<grid_row, 256, 0, cs>>>(
        st->d_cand_val, st->d_cand_id, st->d_cand_cnt, st->d_blk_max, st->d_sum_exp,
        n_vocab_local, st->d_exec_params, st->d_tp2_export);

    if (cudaMemcpyAsync(st->h_tp2_export, st->d_tp2_export, size_t(n_rows) * sizeof(Tp2RowExport),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) return false;
    if (copy_draft_slots && n_rows > 1 && st->d_draft_slots && st->h_draft_slots) {
        const int n_slots = (n_rows - 1 < kSpecMaxSlots) ? (n_rows - 1) : kSpecMaxSlots;
        if (cudaMemcpyAsync(st->h_draft_slots, st->d_draft_slots,
                            size_t(n_slots) * sizeof(DraftDistSlot),
                            cudaMemcpyDeviceToHost, cs) != cudaSuccess) return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gpu_sample_sm75_launch_tp2_topk32_graphed(GpuSampleState* st, float* d_logits, int n_vocab_local, int n_rows,
                                               void* stream, bool with_penalty, int vocab_lo, bool copy_draft_slots) {
    if (!st || !st->ready || !d_logits || !st->h_exec_params ||
        !st->d_tp2_export || !st->h_tp2_export ||
        n_vocab_local <= 0 || n_vocab_local > (kTopk32Parts * kTopk32ChunkCap) ||
        n_rows <= 0 || n_rows > st->max_rows)
        return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (with_penalty) {
        if (!st->h_pen_ids || !st->h_pen_cnt) return false;
        gpu_sample_penalty_sliding_kernel<<<unsigned(kPenBlocks), 256, 0, cs>>>(
            d_logits, n_vocab_local, n_rows, st->h_pen_ids, st->h_pen_cnt, st->h_exec_params, vocab_lo);
    }
    const dim3 grid_part{static_cast<unsigned>(kTopk32Parts), static_cast<unsigned>(n_rows), 1u};
    gpu_sample_tp2_topk32_part_kernel<<<grid_part, 256, 0, cs>>>(
        d_logits, n_vocab_local, st->d_cand_val, st->d_cand_id, st->h_exec_params, vocab_lo);
    const dim3 grid_row{1u, static_cast<unsigned>(n_rows), 1u};
    gpu_sample_tp2_topk32_reduce_kernel<<<grid_row, 256, 0, cs>>>(
        st->d_cand_val, st->d_cand_id, n_vocab_local, st->h_exec_params, st->d_tp2_export);
    if (cudaMemcpyAsync(st->h_tp2_export, st->d_tp2_export, size_t(n_rows) * sizeof(Tp2RowExport),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) return false;
    if (copy_draft_slots && n_rows > 1 && st->d_draft_slots && st->h_draft_slots) {
        const int n_slots = (n_rows - 1 < kSpecMaxSlots) ? (n_rows - 1) : kSpecMaxSlots;
        if (cudaMemcpyAsync(st->h_draft_slots, st->d_draft_slots,
                            size_t(n_slots) * sizeof(DraftDistSlot),
                            cudaMemcpyDeviceToHost, cs) != cudaSuccess) return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gpu_sample_sm75_launch_tp2(GpuSampleState* st, float* d_logits, int n_vocab_local, int n_rows,
                                const GpuSampleParams& params, void* stream, int vocab_lo,
                                bool copy_draft_slots) {
    if (!st || !st->ready || !d_logits || !st->d_tp2_export || !st->h_tp2_export ||
        n_vocab_local <= 0 || n_rows <= 0 || n_rows > st->max_rows || params.temperature <= 0.0f)
        return false;
    const bool pen_v05 = gpu_penalty_v05_enabled();
    const int max_pen = pen_v05 ? kGpuSampleMaxPen : kMaxPen;
    if (params.n_pen > max_pen) return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool fast32 = tp2_topk32_1pass_enabled() &&
                        params.top_k >= 1 && params.top_k <= 32 &&
                        n_vocab_local <= (kTopk32Parts * kTopk32ChunkCap);

    if (pen_v05 && params.n_pen > 0 && params.pen_ids && params.pen_cnt) {
        gpu_sample_sm75_set_exec_params(st, params);
        return fast32
            ? gpu_sample_sm75_launch_tp2_topk32_graphed(st, d_logits, n_vocab_local, n_rows, stream,
                                                        /*with_penalty=*/true, vocab_lo, copy_draft_slots)
            : gpu_sample_sm75_launch_tp2_graphed(st, d_logits, n_vocab_local, n_rows, stream,
                                                 /*with_penalty=*/true, vocab_lo, copy_draft_slots);
    }

    if (params.n_pen > 0 && params.pen_ids && params.pen_cnt) {
        if (cudaMemcpyAsync(st->d_pen_ids, params.pen_ids, size_t(params.n_pen) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) return false;
        if (cudaMemcpyAsync(st->d_pen_cnt, params.pen_cnt, size_t(params.n_pen) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) return false;
        const unsigned pgrid = unsigned((params.n_pen + 255) / 256);
        gpu_sample_penalty_kernel<<<pgrid, 256, 0, cs>>>(
            d_logits, n_vocab_local, n_rows, st->d_pen_ids, st->d_pen_cnt, params.n_pen,
            params.penalty_repeat, params.penalty_freq, params.penalty_present, vocab_lo);
    }

    gpu_sample_sm75_set_exec_params(st, params);
    return fast32
        ? gpu_sample_sm75_launch_tp2_topk32_graphed(st, d_logits, n_vocab_local, n_rows, stream,
                                                    /*with_penalty=*/false, vocab_lo, copy_draft_slots)
        : gpu_sample_sm75_launch_tp2_graphed(st, d_logits, n_vocab_local, n_rows, stream,
                                             /*with_penalty=*/false, vocab_lo, copy_draft_slots);
}

int gpu_sample_tp2_merge_host(const Tp2RowExport* exp0, const Tp2RowExport* exp1,
                              int lv0, int lv1, int n_rows,
                              const GpuSampleParams& params,
                              const DraftDistSlot* h_draft_slots,
                              int32_t* out_tokens) {
    if (!exp0 || !exp1 || !out_tokens || n_rows <= 0 || params.temperature <= 0.0f) {
        if (out_tokens) {
            for (int r = 0; r < n_rows; ++r) out_tokens[r] = -1;
        }
        return std::max(0, n_rows);
    }
    int n_fb = 0;
    const int top_k = params.top_k;
    const float top_p = params.top_p;
    const float min_p = params.min_p;
    const float inv_t = 1.0f / params.temperature;

    for (int r = 0; r < n_rows; ++r) {
        const Tp2RowExport& e0 = exp0[r];
        const Tp2RowExport& e1 = exp1[r];
        if (e0.count <= 0 || e1.count <= 0 ||
            e0.count > kTp2ExportCand || e1.count > kTp2ExportCand ||
            top_k > kTp2ExportCand ||
            (top_k > 0 && (e0.count < std::min(top_k, lv0) || e1.count < std::min(top_k, lv1)))) {
            out_tokens[r] = -1;
            ++n_fb;
            continue;
        }

        // Exact two-pointer merge of sorted top-128 from Rank 0 & Rank 1 using identical (val, -id) order
        float   m_val[2 * kTp2ExportCand];
        int32_t m_id[2 * kTp2ExportCand];
        int i0 = 0, i1 = 0, m_cnt = 0;
        const int n0 = e0.count, n1 = e1.count;
        while (i0 < n0 && i1 < n1) {
            const float va = e0.val[i0], vb = e1.val[i1];
            const int32_t ia = e0.id[i0], ib = e1.id[i1];
            if ((va > vb) || (va == vb && ia < ib)) {
                m_val[m_cnt] = va; m_id[m_cnt] = ia; ++i0;
            } else {
                m_val[m_cnt] = vb; m_id[m_cnt] = ib; ++i1;
            }
            ++m_cnt;
        }
        while (i0 < n0) { m_val[m_cnt] = e0.val[i0]; m_id[m_cnt] = e0.id[i0]; ++i0; ++m_cnt; }
        while (i1 < n1) { m_val[m_cnt] = e1.val[i1]; m_id[m_cnt] = e1.id[i1]; ++i1; ++m_cnt; }

        const float max_l = m_val[0];
        const float safe_floor = std::max(e0.cutoff, e1.cutoff);
        const bool all_covered = (e0.cand_cnt == lv0 && e0.count == lv0 &&
                                  e1.cand_cnt == lv1 && e1.count == lv1);

        int keep = (top_k > 0 && top_k < m_cnt) ? top_k : m_cnt;
        bool need_fallback = false;

        if (top_k > 0) {
            // top_k <= 128 and both shards exported >= min(top_k, lv): m_val[0..keep-1] is 100% exact global top_k.
            if (top_p < 1.0f && keep > 1) {
                double denom = 0.0;
                for (int i = 0; i < keep; ++i) denom += std::exp(double(m_val[i] - max_l));
                if (denom > 0.0) {
                    double cum = 0.0;
                    int new_keep = keep;
                    for (int i = 0; i < keep; ++i) {
                        cum += std::exp(double(m_val[i] - max_l)) / denom;
                        if (cum >= double(top_p)) {
                            new_keep = i + 1;
                            break;
                        }
                    }
                    keep = new_keep;
                }
            }
            if (min_p > 0.0f && keep > 1) {
                const float floor_l = max_l + std::log(min_p);
                int new_keep = 1;
                while (new_keep < keep && m_val[new_keep] >= floor_l) ++new_keep;
                keep = new_keep;
            }
        } else {
            // top_k == 0: verify safe_floor prefix completeness against both shards.
            if (top_p < 1.0f) {
                const double mg = double(max_l);
                const double denom = std::exp(double(e0.max_val) - mg) * double(e0.sum_exp) +
                                     std::exp(double(e1.max_val) - mg) * double(e1.sum_exp);
                if (denom <= 0.0) {
                    need_fallback = true;
                } else {
                    double cum = 0.0;
                    int new_keep = keep;
                    bool reached = false;
                    for (int i = 0; i < keep; ++i) {
                        if (!all_covered && !(m_val[i] > safe_floor)) {
                            need_fallback = true;
                            break;
                        }
                        cum += std::exp(double(m_val[i]) - mg) / denom;
                        if (cum >= double(top_p)) {
                            new_keep = i + 1;
                            reached = true;
                            break;
                        }
                    }
                    if (!need_fallback && !reached && !all_covered) {
                        need_fallback = true;
                    }
                    keep = new_keep;
                }
                if (!need_fallback && min_p > 0.0f && keep > 1) {
                    const float floor_l = max_l + std::log(min_p);
                    int new_keep = 1;
                    while (new_keep < keep && m_val[new_keep] >= floor_l) ++new_keep;
                    keep = new_keep;
                }
            } else if (min_p > 0.0f) {
                const float floor_l = max_l + std::log(min_p);
                if (!all_covered && !(floor_l > safe_floor)) {
                    need_fallback = true;
                } else {
                    int new_keep = 1;
                    while (new_keep < keep && m_val[new_keep] >= floor_l) ++new_keep;
                    if (!all_covered && new_keep == m_cnt) need_fallback = true;
                    keep = new_keep;
                }
            } else {
                // Pure full-vocab temperature sampling with no top_k, top_p, or min_p
                if (!all_covered) need_fallback = true;
            }
        }

        if (need_fallback || keep <= 0) {
            out_tokens[r] = -1;
            ++n_fb;
            continue;
        }

        double sum_p = 0.0;
        for (int i = 0; i < keep; ++i) {
            const float p = float(std::exp(double((m_val[i] - max_l) * inv_t)));
            m_val[i] = p;
            sum_p += double(p);
        }

        const bool try_spec = (h_draft_slots != nullptr && r < params.n_draft_slots &&
                               r < kSpecMaxSlots && sum_p > 0.0);
        if (try_spec) {
            const DraftDistSlot& ds = h_draft_slots[r];
            if (ds.count > 0 && ds.count <= kSpecMaxCand && ds.draft_prob > 0.0f) {
                const float inv_sum_p = float(1.0 / sum_p);
                float pd = 0.0f;
                for (int i = 0; i < keep; ++i) {
                    const float p = m_val[i] * inv_sum_p;
                    const int32_t id = m_id[i];
                    if (id == ds.draft_id) pd = p;
                    float q = 0.0f;
                    for (int j = 0; j < ds.count; ++j) {
                        if (ds.id[j] == id) {
                            q = ds.prob[j];
                            break;
                        }
                    }
                    m_val[i] = (p > q) ? (p - q) : 0.0f;
                }
                if (pd > 0.0f && double(params.u_acc[r]) * double(ds.draft_prob) < double(pd)) {
                    out_tokens[r] = ds.draft_id;
                    continue;
                }
                double sum_r = 0.0;
                for (int i = 0; i < keep; ++i) sum_r += double(m_val[i]);
                if (sum_r <= 0.0) {
                    out_tokens[r] = (pd > 0.0f) ? ds.draft_id : m_id[0];
                    continue;
                }
                const double target = double(params.u[r]) * sum_r;
                double acc = 0.0;
                int chosen = keep - 1;
                for (int i = 0; i < keep; ++i) {
                    acc += double(m_val[i]);
                    if (acc >= target) {
                        chosen = i;
                        break;
                    }
                }
                out_tokens[r] = m_id[chosen];
                continue;
            }
        }

        const double target = double(params.u[r]) * sum_p;
        double acc = 0.0;
        int chosen = keep - 1;
        for (int i = 0; i < keep; ++i) {
            acc += double(m_val[i]);
            if (acc >= target) {
                chosen = i;
                break;
            }
        }
        out_tokens[r] = m_id[chosen];
    }
    return n_fb;
}

}  // namespace strata::kernels
