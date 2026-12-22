// src/poly/qwen4.cu - CUDA/HIP kernels for Qwen4 (general.architecture == "qwen4exp").
//
// Reference: llama.cpp src/models/qwen4exp.cpp and src/llama-memory-hybrid-idx.cpp.
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build identically.
#define STRATA_Q81_FASTMATH_DIV 1
#include "qwen4_kernels.hpp"
#include "fattn_q8_sm75.hpp"
#include "fdec_int8tc_sm75.hpp"
#include "strata/kernels/dense_soa_sm75.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int kQsaChunk = 64;
constexpr int kIdxRawRing = 32;

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
inline int grid_div(size_t n, int per) { return (int) ((n + (size_t) per - 1) / (size_t) per); }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, WARP));
    return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    const float tot = part[0] + part[1] + part[2] + part[3];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float block_sum_256(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = (tid < 8) ? part[tid] : 0.0f;
    if (warp == 0) {
        s = warp_sum(s);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    const float tot = part[0];
    __syncthreads();
    return tot;
}

struct QB {   // q8_1 block matching native_quantize_q8_1 (36 bytes)
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

struct Q80B {  // GGUF Q8_0 block (34 bytes, 2-byte aligned)
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && alignof(Q80B) == 2 && offsetof(Q80B, qs) == 2, "q8_0 block");

struct Q6KB {  // GGUF Q6_K block (210 bytes, 2-byte aligned)
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(Q6KB) == 210 && alignof(Q6KB) == 2 && offsetof(Q6KB, qh) == 128 &&
              offsetof(Q6KB, scales) == 192 && offsetof(Q6KB, d) == 208, "q6_k block");

constexpr int kTypeQ8_0_Id = 8;
constexpr int kTypeQ6_K_Id = 14;
constexpr int kTypeBF16_Id = 30;

__device__ __forceinline__ int load_int_b2(const void* x, int i32) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    return (int) ((uint32_t) x16[2 * i32 + 0] | ((uint32_t) x16[2 * i32 + 1] << 16));
}

// For 4 packed unsigned 6-bit values in [0, 63], returns 4 packed signed int8 values (v - 32).
// Pure bitwise, 0 borrows, identical on CUDA and HIP, bit-exact with __vsubss4(x, 0x20202020).
__device__ __forceinline__ int sub32_u6x4(int x) {
    const uint32_t u = (uint32_t) x ^ 0x20202020u;
    return (int) (u | ((u & 0x20202020u) * 6u));
}

// Quantizes 32 consecutive values held by a full warp into one Q8_1 block.
__device__ __forceinline__ void q8_put(QB* row_q, int elem_idx, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    row_q[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) row_q[elem_idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ float* snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    if (!snap || !(snaps & (1u << row))) return nullptr;
    return snap + size_t(__popc(snaps & ((1u << row) - 1u))) * stride;
}

// ---- 1. Fused Gated Residual Kernels ----

template <bool WRITE_PREV, bool QUANT>
__global__ void __launch_bounds__(256)
q4_gr_norm_kernel(float* r, const float* block_out,
                  const float* prev_inject, const float* __restrict__ w_norm,
                  float* xn, QB* xq,
                  int n_embd, int hc, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    float* r_row = r + row_off;
    float* xn_row = xn + row_off;
    const float* wn = w_norm + w_off;

    float gw = 0.0f;
    const float* bo = nullptr;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_sigmoid(prev_inject[(size_t) t * hc + c] / float(hc));
        bo = block_out + (size_t) t * n_embd;
    }

    float ss = 0.0f;
    if (n_embd <= 2048) {
        // Cache each thread's up-to-8 elements in registers (eliminates the second DRAM read of r_row).
        // Statically unrolled with constant k indexing so ptxas keeps cached[0..7] in registers (STACK == 0).
        float cached[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = tid + k * 256;
            if (i < n_embd) {
                float v = r_row[i];
                if constexpr (WRITE_PREV) {
                    v = fmaf(bo[i], gw, v);
                    r_row[i] = v;
                }
                cached[k] = v;
                ss = fmaf(v, v, ss);
            }
        }
        const float total_ss = block_sum_256(ss, part);
        const float inv = rsqrtf(total_ss / float(n_embd) + eps);
        QB* q_base = nullptr;
        if constexpr (QUANT) {
            q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = tid + k * 256;
            if (i < n_embd) {
                const float xi = cached[k] * inv * __ldg(wn + i);
                xn_row[i] = xi;
                if constexpr (QUANT) q8_put(q_base, i, xi);
            }
        }
        return;
    }

    for (int i = tid; i < n_embd; i += 256) {
        float v = r_row[i];
        if constexpr (WRITE_PREV) {
            v = fmaf(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    const float total_ss = block_sum_256(ss, part);
    const float inv = rsqrtf(total_ss / float(n_embd) + eps);

    QB* q_base = nullptr;
    if constexpr (QUANT) {
        q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
    }
    for (int i = tid; i < n_embd; i += 256) {
        const float xi = r_row[i] * inv * __ldg(wn + i);
        xn_row[i] = xi;
        if constexpr (QUANT) q8_put(q_base, i, xi);
    }
}

__global__ void __launch_bounds__(256)
q4_gr_write_kernel(float* r, const float* block_out,
                   const float* inject, int n_embd, int hc) {
    pdl_trigger();
    pdl_wait();
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * hc + c] / float(hc));
    float* r_row = r + ((size_t) t * hc + c) * n_embd;
    const float* bo = block_out + (size_t) t * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += 256) {
        r_row[i] = fmaf(bo[i], gw, r_row[i]);
    }
}

template <bool SPLIT, bool QUANT>
__global__ void __launch_bounds__(256)
q4_gr_silu_kernel(const float* __restrict__ in, float* __restrict__ lo, QB* __restrict__ lo_xq,
                  float* __restrict__ inject, int hc_lr, int hc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float inv_hc = 1.0f / float(hc);
    const float* src = SPLIT ? (in + (size_t) t * (hc_lr + hc)) : (lo + (size_t) t * hc_lr);
    float* dst = lo + (size_t) t * hc_lr;
    QB* q_dst = QUANT ? (lo_xq + (size_t) t * (hc_lr >> 5)) : nullptr;

    if constexpr (SPLIT) {
        if (tid < hc && inject != nullptr) {
            inject[(size_t) t * hc + tid] = src[hc_lr + tid];
        }
    }
    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + tid;
        if (k < hc_lr) {
            const float v = src[k] * inv_hc;
            const float y = v * q4_sigmoid(v);
            dst[k] = y;
            if constexpr (QUANT) q8_put(q_dst, k, y);
        }
    }
}

template <bool QUANT, int HC_FIXED = 0>
__global__ void __launch_bounds__(256)
q4_gr_gate_mean_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                       float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                       int n_embd, int hc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H = HC_FIXED > 0 ? HC_FIXED : hc;
    const float inv_hc = 1.0f / float(H);
    const size_t base = (size_t) t * H * n_embd;
    float* out = mixed + (size_t) t * n_embd;
    QB* q_out = QUANT ? (mixed_xq + (size_t) t * (n_embd >> 5)) : nullptr;

    for (int d = tid; d < n_embd; d += 256) {
        float acc = 0.0f;
        if constexpr (HC_FIXED > 0) {
#pragma unroll
            for (int c = 0; c < HC_FIXED; ++c) {
                const size_t idx = base + (size_t) c * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        } else {
            for (int c = 0; c < H; ++c) {
                const size_t idx = base + (size_t) c * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        }
        const float y = acc * inv_hc;
        out[d] = y;
        if constexpr (QUANT) q8_put(q_out, d, y);
    }
}

// ---- 2. PLE N-gram Engram Kernels ----

__global__ void __launch_bounds__(256)
q4_ple_gate_norm_kernel(const float* __restrict__ ple_k, const float* __restrict__ ple_v,
                        const float* __restrict__ hidden,
                        const float* __restrict__ w_nk, const float* __restrict__ w_nq,
                        const float* __restrict__ w_nc,
                        float* __restrict__ gated, float* __restrict__ conv_in,
                        int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    const float* kr = ple_k + row_off;
    const float* hr = hidden + row_off;
    const float* vr = ple_v + (size_t) t * n_embd;

    float ssk = 0.0f, ssq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kv = kr[d], hv = hr[d];
        ssk = fmaf(kv, kv, ssk);
        ssq = fmaf(hv, hv, ssq);
    }
    const float inv_k = rsqrtf(block_sum_256(ssk, part) / float(n_embd) + eps);
    const float inv_q = rsqrtf(block_sum_256(ssq, part) / float(n_embd) + eps);

    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kn = kr[d] * inv_k * w_nk[w_off + d];
        const float qn = hr[d] * inv_q * w_nq[w_off + d];
        dot = fmaf(kn, qn, dot);
    }
    const float s = block_sum_256(dot, part) / sqrtf(float(n_embd));
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = q4_sigmoid(sgn * mag);

    float ssg = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float gv = vr[d] * g;
        gated[row_off + d] = gv;
        ssg = fmaf(gv, gv, ssg);
    }
    const float inv_g = rsqrtf(block_sum_256(ssg, part) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        conv_in[row_off + d] = gated[row_off + d] * inv_g * w_nc[w_off + d];
    }
}

__device__ __forceinline__ void ple_conv_res_body(const float* __restrict__ conv_in, const float* __restrict__ gated,
                                                  const float* __restrict__ w_conv, float* __restrict__ hist,
                                                  float* __restrict__ hidden, int channels, int conv_k, int dil,
                                                  int rows, float* __restrict__ snap, size_t stride, unsigned snaps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hlen = (conv_k - 1) * dil;   // 9 for conv_k=4, dil=3
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + (size_t) c * conv_k;
    for (int t = 0; t < rows; ++t) {
        const size_t idx = (size_t) t * channels + c;
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            sum = fmaf(h[k * dil], wc[k], sum);
        }
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (float* sp = snap_of(snap, stride, snaps, t)) {
            float* dst = sp + (size_t) c * hlen;
            for (int r = 0; r < hlen; ++r) dst[r] = h[r];
        }
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                       const float* __restrict__ w_conv, float* __restrict__ hist,
                       float* __restrict__ hidden, int channels, int conv_k, int dil, int rows,
                       float* __restrict__ snap, size_t stride, unsigned snaps) {
    ple_conv_res_body(conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps);
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_seqs_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                            const float* __restrict__ w_conv, const SeqStates seqs,
                            float* __restrict__ hidden, int channels, int conv_k, int dil) {
    const int k = blockIdx.y;
    const size_t off = (size_t) seqs.first[k] * channels;
    ple_conv_res_body(conv_in + off, gated + off, w_conv, seqs.state[k], hidden + off,
                      channels, conv_k, dil, seqs.rows[k], seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u);
}

// Parallel prefill variant (rows >= 32, no snapshots): 2D grid (grid(channels, 256), rows).
__global__ void __launch_bounds__(256)
q4_ple_conv_res_batch_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                             const float* __restrict__ w_conv, const float* __restrict__ hist,
                             float* __restrict__ hidden, int channels, int conv_k, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t = blockIdx.y;
    const int hlen = (conv_k - 1) * dil;
    const float* wc = w_conv + (size_t) c * conv_k;
    const float* hc_ptr = hist + (size_t) c * hlen;
    float sum = 0.0f;
    for (int k = 0; k < conv_k; ++k) {
        const int p = t - (conv_k - 1 - k) * dil;
        const float x = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[hlen + p];
        sum = fmaf(x, wc[k], sum);
    }
    const size_t idx = (size_t) t * channels + c;
    const float act = sum * q4_sigmoid(sum);
    hidden[idx] += gated[idx] + act;
}

__global__ void __launch_bounds__(256)
q4_ple_hist_update_kernel(const float* __restrict__ conv_in, float* __restrict__ hist,
                          int channels, int hlen, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) {
        const int p = rows - hlen + r;
        h[r] = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[rows + r];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

// ---- 3. QSA Indexer & Sparse GQA Attention Kernels ----

template <typename PoolT>
__device__ __forceinline__ PoolT q4_pool_pack(float v) { return v; }

template <>
__device__ __forceinline__ __half q4_pool_pack<__half>(float v) {
    return __float2half_rn(v);
}

template <typename ScoreT>
__device__ __forceinline__ ScoreT q4_encode_score(float val, bool valid) {
    if constexpr (sizeof(ScoreT) == 2) {
        if (!valid) return (ScoreT) 0xFFFFu;
        const float clamped = fminf(fmaxf(val, 0.0f), 65504.0f);
        return (ScoreT) __half_as_ushort(__float2half_rn(clamped));
    } else {
        return valid ? val : -INFINITY;
    }
}

template <typename PoolT>
__device__ __forceinline__ void pool_and_rope_block(
        const float* __restrict__ raw_cur, const float* __restrict__ raw_ring,
        const float* __restrict__ w_k_norm, PoolT* __restrict__ dst_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long p_end, long long p0, long long turn_first, const int32_t* block_axis3,
        float eps, float* s_vec, float* s_part) {
    const int d = threadIdx.x;
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long long pk = p_end - (idx_block - 1 - k);
        const float* src = (pk >= p0)
            ? (raw_cur + (size_t) (pk - p0) * idx_dim)
            : (raw_ring + (size_t) (pk & (kIdxRawRing - 1)) * idx_dim);
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    float ss = m * m;
    const int lane = d & 31, warp = d >> 5;
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    const int n_warps = idx_dim >> 5;
    float total_ss = 0.0f;
    for (int w = 0; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrtf(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    __syncthreads();

    const int half = n_rot >> 1;
    if (d < half) {
        const float rp = block_axis3 ? float(block_axis3[(d % sections) % 3]) : float(turn_first);
        const float theta = rp * powf(theta_scale, float(d));
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = s_vec[d], x1 = s_vec[d + half];
        dst_pool[d] = q4_pool_pack<PoolT>(x0 * c - x1 * s);
        dst_pool[d + half] = q4_pool_pack<PoolT>(x0 * s + x1 * c);
    } else if (d >= n_rot) {
        dst_pool[d] = q4_pool_pack<PoolT>(s_vec[d]);
    }
}

// Small batch (rows <= kIdxRawRing - idx_block): pools completed blocks and writes raw keys to ring in one race-free launch.
template <typename PoolT>
__global__ void q4_idx_store_pool_small_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        float* __restrict__ idx_raw_ring, PoolT* __restrict__ idx_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const long long* __restrict__ at,
        const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    const long long p0 = at ? at[0] : pos;
    const long long t0 = at ? at[1] : turn0;
    const long long p = p0 + t;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = t0 + t - (idx_block - 1);
        const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
        pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, ax, eps, s_vec, s_part);
    }
    idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
}

// Large batch (rows > 12): step 1 pools completed blocks without writing ring; step 2 saves tail to ring.
template <typename PoolT>
__global__ void q4_idx_pool_only_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const float* __restrict__ idx_raw_ring, PoolT* __restrict__ idx_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const long long p = pos + t;
    if (p % idx_block != idx_block - 1) return;
    const long long b = p / idx_block;
    const long long turn_first = turn0 + t - (idx_block - 1);
    const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
    pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim,
                        idx_dim, idx_block, n_rot, theta_scale, sections,
                        p, pos, turn_first, ax, eps, s_vec, s_part);
}

__global__ void q4_idx_save_tail_kernel(
        const float* __restrict__ idx_kraw, float* __restrict__ idx_raw_ring,
        int idx_dim, int idx_block, long long pos, int rows) {
    const int d = threadIdx.x;
    const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
    const int first = rows - keep;
    for (int t = first; t < rows; ++t) {
        const long long p = pos + t;
        idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
    }
}

template <typename PoolT, typename SeqsT>
__global__ void q4_idx_store_pool_seqs_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const SeqsT seqs, const long long* __restrict__ at,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections, float eps) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    float* ring = seqs.raw_ring[r];
    // A sequence in step() has 1 row, or 2 consecutive rows (r-1 and r) with --batch-mtp.
    const bool prev_same = (r > 0 && seqs.raw_ring[r - 1] == ring);
    const long long p0 = prev_same ? at[2 * (r - 1)] : p;
    const float* raw_cur = idx_kraw + (size_t) (prev_same ? (r - 1) : r) * idx_dim;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = trn - (idx_block - 1);
        pool_and_rope_block(raw_cur, ring, w_k_norm,
                            reinterpret_cast<PoolT*>(seqs.pool[r]) + (size_t) b * idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, nullptr, eps, s_vec, s_part);
    }
    ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) r * idx_dim + d];
}

// Wave C1 bit2(4): Split-Plane INT8 block pooling (128 B int8_t + 2 B __half scale per block, STACK:0 / LOCAL:0).
__device__ __forceinline__ void pool_and_rope_block_i8(
        const float* __restrict__ raw_cur, const float* __restrict__ raw_ring,
        const float* __restrict__ w_k_norm, int8_t* __restrict__ dst_q, __half* __restrict__ dst_s,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long p_end, long long p0, long long turn_first, const int32_t* block_axis3,
        float eps, float* s_vec, float* s_part) {
    const int d = threadIdx.x;
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long long pk = p_end - (idx_block - 1 - k);
        const float* src = (pk >= p0)
            ? (raw_cur + (size_t) (pk - p0) * idx_dim)
            : (raw_ring + (size_t) (pk & (kIdxRawRing - 1)) * idx_dim);
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    float ss = m * m;
    const int lane = d & 31, warp = d >> 5;
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    const int n_warps = idx_dim >> 5;
    float total_ss = 0.0f;
    for (int w = 0; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrtf(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    __syncthreads();

    const int half = n_rot >> 1;
    float val = s_vec[d];
    if (d < n_rot) {
        const int pair_d = (d < half) ? d : (d - half);
        const float rp = block_axis3 ? float(block_axis3[(pair_d % sections) % 3]) : float(turn_first);
        const float theta = rp * powf(theta_scale, float(pair_d));
        float s, c;
        __sincosf(theta, &s, &c);
        const float x0 = s_vec[pair_d], x1 = s_vec[pair_d + half];
        val = (d < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) s_part[warp] = amax;
    __syncthreads();
    float blk_amax = 0.0f;
    for (int w = 0; w < n_warps; ++w) blk_amax = fmaxf(blk_amax, s_part[w]);
    const float scale = blk_amax / 127.0f;
    const float inv_s = (blk_amax > 0.0f) ? (127.0f / blk_amax) : 0.0f;
    int qv = __float2int_rn(val * inv_s);
    qv = max(-127, min(127, qv));
    dst_q[d] = (int8_t) qv;
    if (d == 0) *dst_s = __float2half_rn(scale);
}

__global__ void q4_idx_store_pool_i8_small_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        float* __restrict__ idx_raw_ring, int8_t* __restrict__ idx_pool_q, __half* __restrict__ idx_pool_s,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const long long* __restrict__ at,
        const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    const long long p0 = at ? at[0] : pos;
    const long long t0 = at ? at[1] : turn0;
    const long long p = p0 + t;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = t0 + t - (idx_block - 1);
        const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
        pool_and_rope_block_i8(idx_kraw, idx_raw_ring, w_k_norm,
                               idx_pool_q + (size_t) b * idx_dim, idx_pool_s + (size_t) b,
                               idx_dim, idx_block, n_rot, theta_scale, sections,
                               p, p0, turn_first, ax, eps, s_vec, s_part);
    }
    idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
}

__global__ void q4_idx_pool_only_i8_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const float* __restrict__ idx_raw_ring, int8_t* __restrict__ idx_pool_q, __half* __restrict__ idx_pool_s,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const long long p = pos + t;
    if (p % idx_block != idx_block - 1) return;
    const long long b = p / idx_block;
    const long long turn_first = turn0 + t - (idx_block - 1);
    const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
    pool_and_rope_block_i8(idx_kraw, idx_raw_ring, w_k_norm,
                           idx_pool_q + (size_t) b * idx_dim, idx_pool_s + (size_t) b,
                           idx_dim, idx_block, n_rot, theta_scale, sections,
                           p, pos, turn_first, ax, eps, s_vec, s_part);
}

__global__ void q4_idx_store_pool_seqs_i8_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const Q4IdxSeqsI8 seqs, const long long* __restrict__ at,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections, float eps) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    float* ring = seqs.raw_ring[r];
    const bool prev_same = (r > 0 && seqs.raw_ring[r - 1] == ring);
    const long long p0 = prev_same ? at[2 * (r - 1)] : p;
    const float* raw_cur = idx_kraw + (size_t) (prev_same ? (r - 1) : r) * idx_dim;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = trn - (idx_block - 1);
        pool_and_rope_block_i8(raw_cur, ring, w_k_norm,
                               seqs.pool_q[r] + (size_t) b * idx_dim,
                               reinterpret_cast<__half*>(seqs.pool_s[r]) + (size_t) b,
                               idx_dim, idx_block, n_rot, theta_scale, sections,
                               p, p0, turn_first, nullptr, eps, s_vec, s_part);
    }
    ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) r * idx_dim + d];
}

// Warp-per-block indexer scoring: score[t, b] = (1/sqrt(idx_dim)) * sum_h relu(q[t, h] . pool[b]).
template <bool F16_POOL = false, typename ScoreT = float>
__global__ void __launch_bounds__(256)
q4_qsa_score_kernel(const float* __restrict__ idx_q, const void* __restrict__ idx_pool_v,
                    ScoreT* __restrict__ score, int score_stride, int max_blocks,
                    int idx_heads, int idx_dim, int idx_block, long long pos,
                    const long long* __restrict__ at) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    if (b >= nv) {
        if (lane == 0) score[(size_t) t * score_stride + b] = q4_encode_score<ScoreT>(0.0f, false);
        return;
    }

    const float* qt = idx_q + (size_t) t * idx_heads * idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        float4 k4;
        if constexpr (F16_POOL) {
            const __half* kb_h = reinterpret_cast<const __half*>(idx_pool_v) + (size_t) b * 128;
            const uint2 pk = *reinterpret_cast<const uint2*>(kb_h + lane * 4);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
            k4 = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            const float* kb = reinterpret_cast<const float*>(idx_pool_v) + (size_t) b * 128;
            k4 = *reinterpret_cast<const float4*>(kb + lane * 4);
        }
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        const float* kb = F16_POOL ? nullptr : (reinterpret_cast<const float*>(idx_pool_v) + (size_t) b * idx_dim);
        const __half* kb_h = F16_POOL ? (reinterpret_cast<const __half*>(idx_pool_v) + (size_t) b * idx_dim) : nullptr;
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + (size_t) h * idx_dim;
            float d = 0.0f;
            if constexpr (F16_POOL) {
                for (int i = lane; i < idx_dim; i += WARP) d = fmaf(__half2float(kb_h[i]), qh[i], d);
            } else {
                for (int i = lane; i < idx_dim; i += WARP) d = fmaf(kb[i], qh[i], d);
            }
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[(size_t) t * score_stride + b] = q4_encode_score<ScoreT>(total * inv_sqrt_d, true);
}

// Warp-per-block INT8 indexer scoring fallback (rows in 9..15 or idx_dim != 128).
template <typename ScoreT = float>
__global__ void __launch_bounds__(256)
q4_qsa_score_i8_warp_kernel(const float* __restrict__ idx_q, const int8_t* __restrict__ pool_q,
                            const uint16_t* __restrict__ pool_s, ScoreT* __restrict__ score,
                            int score_stride, int max_blocks, int idx_heads, int idx_dim, int idx_block,
                            long long pos, const long long* __restrict__ at) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    if (b >= nv) {
        if (lane == 0) score[(size_t) t * score_stride + b] = q4_encode_score<ScoreT>(0.0f, false);
        return;
    }

    const float* qt = idx_q + (size_t) t * idx_heads * idx_dim;
    const float kscale = __half2float(__ushort_as_half(__ldg(pool_s + b)));
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        const int8_t* kb = pool_q + (size_t) b * 128u;
        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(kb) + lane);
        const int8_t* b4 = reinterpret_cast<const int8_t*>(&qw);
        const float4 k4 = make_float4(float(b4[0]) * kscale, float(b4[1]) * kscale,
                                      float(b4[2]) * kscale, float(b4[3]) * kscale);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        const int8_t* kb = pool_q + (size_t) b * idx_dim;
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + (size_t) h * idx_dim;
            float d = 0.0f;
            for (int i = lane; i < idx_dim; i += WARP) d = fmaf(float(kb[i]) * kscale, qh[i], d);
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[(size_t) t * score_stride + b] = q4_encode_score<ScoreT>(total * inv_sqrt_d, true);
}

// The same scores for a batch of rows, idx_dim 128 (Qwen4's indexer): a CTA scores 32 rows against 64 pooled blocks
// from shared memory, a thread two rows by four blocks, so a block's 512 bytes are read from memory once a CTA instead
// of once a row. A head's dot product is the 32 four-term partials q4_qsa_score_kernel's lanes form, added in the
// order of its warp_sum (the lane 16 apart first, then 8, 4, 2, 1): the partials are taken in bit-reversed lane order
// and merged as a binary counter merges, so each sum pairs the same two values, and the scores have the same bits.
constexpr int kScT = 32, kScB = 64;
__device__ __forceinline__ int sc_swz(int r, int l) { return ((l ^ r) & 31) * 4; }   // a row's quad l in shared memory

static int q4_m9_opt_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_PF_M9_OPT");
        if (v == nullptr || v[0] == '\0') return 1;   // bit0=qsa_score_f16tc (4.65x, +57.6 ms, REG=72, STACK=0)
        const int x = std::atoi(v);
        return x <= 0 ? 0 : x;
    }();
    return mask;
}

// M9-A: Turing sm_75+ FP16 Tensor Core QSA Indexer Score kernel (2 CTAs/SM, 24 KiB Swizzled SMEM, REG<=56, STACK=0).
// Replaces FP32 SIMT q4_qsa_score_tiled_kernel (49 KiB SMEM, 1 CTA/SM, 228 regs, 768 FFMA) with mma.m16n8k8.f32.f16.f16.f32.
// Tile: kScT=32 query rows x kScB=64 pooled blocks, 256 threads (8 warps: 2 along T x 4 along B).
template <bool F16_POOL = false, typename ScoreT = float>
__global__ void __launch_bounds__(256, 2)
q4_qsa_score_f16tc_sm75_kernel(const float* __restrict__ idx_q, const void* __restrict__ idx_pool,
                               ScoreT* __restrict__ score, int score_stride, int max_blocks, int rows,
                               int idx_heads, int idx_dim, int idx_block, long long pos,
                               const long long* __restrict__ at) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ alignas(16) __half sk[kScB][128];   // 16,384 B (3-bit XOR swizzled on 8-half = 16B chunks)
    __shared__ alignas(16) __half sq[kScT][128];   //  8,192 B -> Total 24,576 B <= 32 KiB (2 CTAs/SM)

    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_t = warp & 1;
    const int warp_b = warp >> 1;
    const int t_base = warp_t * 16;
    const int b_base = warp_b * 16;
    const int ld_r   = lane & 15;
    const int ld_sub = lane >> 4;
    const int g      = lane >> 2;
    const int tg     = lane & 3;

    const int b0 = (int) blockIdx.x * kScB;
    const int t0 = (int) blockIdx.y * kScT;
    const long long p0 = at ? at[0] : pos;
    const long long nv_last = (p0 + min(t0 + kScT, rows)) / idx_block;

    // 1. Load sk[64][128] ONCE as FP16 (reused across all idx_heads). 1024 8-half chunks / 256 threads = 4 iters.
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i  = tid + it * 256;
        const int r  = i >> 4;
        const int c8 = i & 15;
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (b0 + r < max_blocks && b0 + r < nv_last) {
            if constexpr (F16_POOL) {
                const uint4* const p4 = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __half*>(idx_pool) + (size_t) (b0 + r) * 128u + c8 * 8);
                packed = __ldg(p4);
            } else {
                const float4* const p4 = reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(idx_pool) + (size_t) (b0 + r) * 128u + c8 * 8);
                const float4 v0 = __ldg(p4);
                const float4 v1 = __ldg(p4 + 1);
                const __half2 h0 = __float22half2_rn(make_float2(v0.x, v0.y));
                const __half2 h1 = __float22half2_rn(make_float2(v0.z, v0.w));
                const __half2 h2 = __float22half2_rn(make_float2(v1.x, v1.y));
                const __half2 h3 = __float22half2_rn(make_float2(v1.z, v1.w));
                packed = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                    *reinterpret_cast<const uint32_t*>(&h1),
                                    *reinterpret_cast<const uint32_t*>(&h2),
                                    *reinterpret_cast<const uint32_t*>(&h3));
            }
        }
        const int c8_swz = c8 ^ (r & 7);
        *reinterpret_cast<uint4*>(&sk[r][c8_swz * 8]) = packed;
    }

    float total[2][4];
#pragma unroll
    for (int nb = 0; nb < 2; ++nb)
#pragma unroll
        for (int k = 0; k < 4; ++k) total[nb][k] = 0.0f;

    const int qr = t_base + ld_r;
    const int kr = b_base + ld_r;
    const int r7 = ld_r & 7;

    // 2. Accumulate ReLU(Q_h * K^T) across idx_heads using FP16 Tensor Core HMMA.1688.F32.F16.
#pragma unroll 1
    for (int h = 0; h < idx_heads; ++h) {
        if (h > 0) __syncthreads();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i  = tid + it * 256;
            const int r  = i >> 4;
            const int c8 = i & 15;
            uint4 packed = make_uint4(0u, 0u, 0u, 0u);
            if (t0 + r < rows) {
                const float4* const p4 = reinterpret_cast<const float4*>(
                    idx_q + ((size_t) (t0 + r) * (size_t) idx_heads + (size_t) h) * 128u + c8 * 8);
                const float4 v0 = __ldg(p4);
                const float4 v1 = __ldg(p4 + 1);
                const __half2 h0 = __float22half2_rn(make_float2(v0.x, v0.y));
                const __half2 h1 = __float22half2_rn(make_float2(v0.z, v0.w));
                const __half2 h2 = __float22half2_rn(make_float2(v1.x, v1.y));
                const __half2 h3 = __float22half2_rn(make_float2(v1.z, v1.w));
                packed = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                    *reinterpret_cast<const uint32_t*>(&h1),
                                    *reinterpret_cast<const uint32_t*>(&h2),
                                    *reinterpret_cast<const uint32_t*>(&h3));
            }
            const int c8_swz = c8 ^ (r & 7);
            *reinterpret_cast<uint4*>(&sq[r][c8_swz * 8]) = packed;
        }
        __syncthreads();

        float h_acc[2][4];
#pragma unroll
        for (int nb = 0; nb < 2; ++nb)
#pragma unroll
            for (int k = 0; k < 4; ++k) h_acc[nb][k] = 0.0f;

#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            const int c8_swz = (k16 * 2 + ld_sub) ^ r7;
            uint32_t qa0, qa1, qb0, qb1;
            uint32_t k00, k10, k01, k11;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(qa0), "=r"(qa1), "=r"(qb0), "=r"(qb1)
                         : "r"((uint32_t) __cvta_generic_to_shared(&sq[qr][c8_swz * 8])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(k00), "=r"(k10), "=r"(k01), "=r"(k11)
                         : "r"((uint32_t) __cvta_generic_to_shared(&sk[kr][c8_swz * 8])));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                         : "+f"(h_acc[0][0]), "+f"(h_acc[0][1]), "+f"(h_acc[0][2]), "+f"(h_acc[0][3])
                         : "r"(qa0), "r"(qa1), "r"(k00));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                         : "+f"(h_acc[1][0]), "+f"(h_acc[1][1]), "+f"(h_acc[1][2]), "+f"(h_acc[1][3])
                         : "r"(qa0), "r"(qa1), "r"(k10));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                         : "+f"(h_acc[0][0]), "+f"(h_acc[0][1]), "+f"(h_acc[0][2]), "+f"(h_acc[0][3])
                         : "r"(qb0), "r"(qb1), "r"(k01));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                         : "+f"(h_acc[1][0]), "+f"(h_acc[1][1]), "+f"(h_acc[1][2]), "+f"(h_acc[1][3])
                         : "r"(qb0), "r"(qb1), "r"(k11));
        }

#pragma unroll
        for (int nb = 0; nb < 2; ++nb)
#pragma unroll
            for (int k = 0; k < 4; ++k)
                total[nb][k] += (h_acc[nb][k] > 0.0f ? h_acc[nb][k] : 0.0f);
    }

    const float inv_sqrt_d = rsqrtf(float(idx_dim));
    const int r_hi = t0 + t_base + g;
    const int r_lo = r_hi + 8;
    const long long nv_hi = (p0 + r_hi + 1) / idx_block;
    const long long nv_lo = (p0 + r_lo + 1) / idx_block;

#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
        const int c0 = b0 + b_base + nb * 8 + 2 * tg;
        const int c1 = c0 + 1;
        if (r_hi < rows) {
            if (c0 < max_blocks) score[(size_t) r_hi * score_stride + c0] = q4_encode_score<ScoreT>(total[nb][0] * inv_sqrt_d, c0 < nv_hi);
            if (c1 < max_blocks) score[(size_t) r_hi * score_stride + c1] = q4_encode_score<ScoreT>(total[nb][1] * inv_sqrt_d, c1 < nv_hi);
        }
        if (r_lo < rows) {
            if (c0 < max_blocks) score[(size_t) r_lo * score_stride + c0] = q4_encode_score<ScoreT>(total[nb][2] * inv_sqrt_d, c0 < nv_lo);
            if (c1 < max_blocks) score[(size_t) r_lo * score_stride + c1] = q4_encode_score<ScoreT>(total[nb][3] * inv_sqrt_d, c1 < nv_lo);
        }
    }
#else
    (void) idx_q; (void) idx_pool; (void) score; (void) score_stride; (void) max_blocks;
    (void) rows; (void) idx_heads; (void) idx_dim; (void) idx_block; (void) pos; (void) at;
#endif
}

#if !defined(STRATA_USE_HIP)
// Shale v0.6 Long-Context Prefill (STRATA_PF_LONGCTX_V06, default 3; =0 reverts strictly to v0.5):
//   bit0 (1): 2-pass vectorized float4 + MATCH.ANY SMEM Top-K (replaces 5-pass q4_qsa_topk_coal_kernel, 0-ULP)
//   bit1 (2): L2-friendly multi-T FP16 TC QSA Score (reuses sk[64][128] across 4 query tiles, 0-ULP)
static int q4_pf_longctx_v06_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_PF_LONGCTX_V06");
        if (v == nullptr || v[0] == '\0') return 3;
        const int x = std::atoi(v);
        return x <= 0 ? 0 : x;
    }();
    return mask;
}

template <int T_MULT, bool F16_POOL = false, typename ScoreT = float>
__global__ void __launch_bounds__(256, 2)
q4_qsa_score_f16tc_l2_sm75_kernel(const float* __restrict__ idx_q, const void* __restrict__ idx_pool,
                                  ScoreT* __restrict__ score, int score_stride, int max_blocks, int rows,
                                  int idx_heads, int idx_dim, int idx_block, long long pos,
                                  const long long* __restrict__ at) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ alignas(16) __half sk[kScB][128];   // 16,384 B (loaded ONCE, reused across T_MULT tiles)
    __shared__ alignas(16) __half sq[kScT][128];   //  8,192 B -> 24,576 B (2 CTAs/SM with 64 KiB carveout)

    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_t = warp & 1;
    const int warp_b = warp >> 1;
    const int t_base = warp_t * 16;
    const int b_base = warp_b * 16;
    const int ld_r   = lane & 15;
    const int ld_sub = lane >> 4;
    const int g      = lane >> 2;
    const int tg     = lane & 3;

    // Swapped grid: blockIdx.x = t_group (varies fastest), blockIdx.y = b_tile -> concurrent CTAs share b_tile in L2!
    const int t_grp0 = (int) blockIdx.x * (kScT * T_MULT);
    const int b0     = (int) blockIdx.y * kScB;
    const int t_end  = min(t_grp0 + kScT * T_MULT, rows);
    const long long p0 = at ? at[0] : pos;
    const long long nv_grp_last = (p0 + t_end) / idx_block;

    // Causal early exit: if all blocks in this b_tile lie beyond every row in this CTA, fill masked sentinel and skip all loads/MMA.
    if ((long long) b0 >= nv_grp_last) {
        const int b_cnt = min(kScB, max_blocks - b0);
        for (int r = t_grp0; r < t_end; ++r) {
            ScoreT* dst = score + (size_t) r * (size_t) score_stride + b0;
            if (tid < b_cnt) dst[tid] = q4_encode_score<ScoreT>(0.0f, false);
        }
        return;
    }

    // 1. Load sk[64][128] ONCE as FP16 (reused across all T_MULT * idx_heads).
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i  = tid + it * 256;
        const int r  = i >> 4;
        const int c8 = i & 15;
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (b0 + r < max_blocks && (long long) (b0 + r) < nv_grp_last) {
            if constexpr (F16_POOL) {
                const uint4* const p4 = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __half*>(idx_pool) + (size_t) (b0 + r) * 128u + c8 * 8);
                packed = __ldg(p4);
            } else {
                const float4* const p4 = reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(idx_pool) + (size_t) (b0 + r) * 128u + c8 * 8);
                const float4 v0 = __ldg(p4);
                const float4 v1 = __ldg(p4 + 1);
                const __half2 h0 = __float22half2_rn(make_float2(v0.x, v0.y));
                const __half2 h1 = __float22half2_rn(make_float2(v0.z, v0.w));
                const __half2 h2 = __float22half2_rn(make_float2(v1.x, v1.y));
                const __half2 h3 = __float22half2_rn(make_float2(v1.z, v1.w));
                packed = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                    *reinterpret_cast<const uint32_t*>(&h1),
                                    *reinterpret_cast<const uint32_t*>(&h2),
                                    *reinterpret_cast<const uint32_t*>(&h3));
            }
        }
        const int c8_swz = c8 ^ (r & 7);
        *reinterpret_cast<uint4*>(&sk[r][c8_swz * 8]) = packed;
    }

    const int qr = t_base + ld_r;
    const int kr = b_base + ld_r;
    const int r7 = ld_r & 7;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));
    const bool f2_aligned = (sizeof(ScoreT) == 4) && ((score_stride & 1) == 0) && (((uintptr_t) score & 7u) == 0);

    for (int tm = 0; tm < T_MULT; ++tm) {
        const int t0 = t_grp0 + tm * kScT;
        if (t0 >= rows) break;

        float total[2][4];
#pragma unroll
        for (int nb = 0; nb < 2; ++nb)
#pragma unroll
            for (int k = 0; k < 4; ++k) total[nb][k] = 0.0f;

#pragma unroll 1
        for (int h = 0; h < idx_heads; ++h) {
            if (h > 0 || tm > 0) __syncthreads();
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int i  = tid + it * 256;
                const int r  = i >> 4;
                const int c8 = i & 15;
                uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                if (t0 + r < rows) {
                    const float4* const p4 = reinterpret_cast<const float4*>(
                        idx_q + ((size_t) (t0 + r) * (size_t) idx_heads + (size_t) h) * 128u + c8 * 8);
                    const float4 v0 = __ldg(p4);
                    const float4 v1 = __ldg(p4 + 1);
                    const __half2 h0 = __float22half2_rn(make_float2(v0.x, v0.y));
                    const __half2 h1 = __float22half2_rn(make_float2(v0.z, v0.w));
                    const __half2 h2 = __float22half2_rn(make_float2(v1.x, v1.y));
                    const __half2 h3 = __float22half2_rn(make_float2(v1.z, v1.w));
                    packed = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                        *reinterpret_cast<const uint32_t*>(&h1),
                                        *reinterpret_cast<const uint32_t*>(&h2),
                                        *reinterpret_cast<const uint32_t*>(&h3));
                }
                const int c8_swz = c8 ^ (r & 7);
                *reinterpret_cast<uint4*>(&sq[r][c8_swz * 8]) = packed;
            }
            __syncthreads();

            float h_acc[2][4];
#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
#pragma unroll
                for (int k = 0; k < 4; ++k) h_acc[nb][k] = 0.0f;

#pragma unroll
            for (int k16 = 0; k16 < 8; ++k16) {
                const int c8_swz = (k16 * 2 + ld_sub) ^ r7;
                uint32_t qa0, qa1, qb0, qb1;
                uint32_t k00, k10, k01, k11;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(qa0), "=r"(qa1), "=r"(qb0), "=r"(qb1)
                             : "r"((uint32_t) __cvta_generic_to_shared(&sq[qr][c8_swz * 8])));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(k00), "=r"(k10), "=r"(k01), "=r"(k11)
                             : "r"((uint32_t) __cvta_generic_to_shared(&sk[kr][c8_swz * 8])));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(h_acc[0][0]), "+f"(h_acc[0][1]), "+f"(h_acc[0][2]), "+f"(h_acc[0][3])
                             : "r"(qa0), "r"(qa1), "r"(k00));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(h_acc[1][0]), "+f"(h_acc[1][1]), "+f"(h_acc[1][2]), "+f"(h_acc[1][3])
                             : "r"(qa0), "r"(qa1), "r"(k10));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(h_acc[0][0]), "+f"(h_acc[0][1]), "+f"(h_acc[0][2]), "+f"(h_acc[0][3])
                             : "r"(qb0), "r"(qb1), "r"(k01));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(h_acc[1][0]), "+f"(h_acc[1][1]), "+f"(h_acc[1][2]), "+f"(h_acc[1][3])
                             : "r"(qb0), "r"(qb1), "r"(k11));
            }

#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    total[nb][k] += (h_acc[nb][k] > 0.0f ? h_acc[nb][k] : 0.0f);
        }

        const int r_hi = t0 + t_base + g;
        const int r_lo = r_hi + 8;
        const long long nv_hi = (p0 + r_hi + 1) / idx_block;
        const long long nv_lo = (p0 + r_lo + 1) / idx_block;

#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            const int c0 = b0 + b_base + nb * 8 + 2 * tg;
            const int c1 = c0 + 1;
            if (r_hi < rows) {
                if constexpr (sizeof(ScoreT) == 2) {
                    if (c0 < max_blocks) score[(size_t) r_hi * (size_t) score_stride + c0] = q4_encode_score<ScoreT>(total[nb][0] * inv_sqrt_d, c0 < nv_hi);
                    if (c1 < max_blocks) score[(size_t) r_hi * (size_t) score_stride + c1] = q4_encode_score<ScoreT>(total[nb][1] * inv_sqrt_d, c1 < nv_hi);
                } else {
                    const float v0 = (c0 >= nv_hi) ? -INFINITY : (total[nb][0] * inv_sqrt_d);
                    const float v1 = (c1 >= nv_hi) ? -INFINITY : (total[nb][1] * inv_sqrt_d);
                    if (f2_aligned && c1 < max_blocks) {
                        *reinterpret_cast<float2*>(score + (size_t) r_hi * (size_t) score_stride + c0) = make_float2(v0, v1);
                    } else {
                        if (c0 < max_blocks) score[(size_t) r_hi * (size_t) score_stride + c0] = v0;
                        if (c1 < max_blocks) score[(size_t) r_hi * (size_t) score_stride + c1] = v1;
                    }
                }
            }
            if (r_lo < rows) {
                if constexpr (sizeof(ScoreT) == 2) {
                    if (c0 < max_blocks) score[(size_t) r_lo * (size_t) score_stride + c0] = q4_encode_score<ScoreT>(total[nb][2] * inv_sqrt_d, c0 < nv_lo);
                    if (c1 < max_blocks) score[(size_t) r_lo * (size_t) score_stride + c1] = q4_encode_score<ScoreT>(total[nb][3] * inv_sqrt_d, c1 < nv_lo);
                } else {
                    const float v0 = (c0 >= nv_lo) ? -INFINITY : (total[nb][2] * inv_sqrt_d);
                    const float v1 = (c1 >= nv_lo) ? -INFINITY : (total[nb][3] * inv_sqrt_d);
                    if (f2_aligned && c1 < max_blocks) {
                        *reinterpret_cast<float2*>(score + (size_t) r_lo * (size_t) score_stride + c0) = make_float2(v0, v1);
                    } else {
                        if (c0 < max_blocks) score[(size_t) r_lo * (size_t) score_stride + c0] = v0;
                        if (c1 < max_blocks) score[(size_t) r_lo * (size_t) score_stride + c1] = v1;
                    }
                }
            }
        }
    }
#else
    (void) idx_q; (void) idx_pool; (void) score; (void) score_stride; (void) max_blocks;
    (void) rows; (void) idx_heads; (void) idx_dim; (void) idx_block; (void) pos; (void) at;
#endif
}

// Wave C1/C2B bit2(4): Turing sm_75+ INT8 Tensor Core QSA Indexer Score kernel (12.4 KiB Swizzled SMEM, 3 CTAs/SM, STACK=0).
// Loads single-head Split-Plane INT8 K [64, 128] + scales ONCE per CTA and reuses across all idx_heads & T_MULT tiles.
template <int T_MULT, typename ScoreT = float>
__global__ void __launch_bounds__(256, 3)
q4_qsa_score_i8tc_l2_sm75_kernel(const float* __restrict__ idx_q, const int8_t* __restrict__ pool_q,
                                  const uint16_t* __restrict__ pool_s, ScoreT* __restrict__ score,
                                  int score_stride, int max_blocks, int rows,
                                  int idx_heads, int idx_dim, int idx_block, long long pos,
                                  const long long* __restrict__ at) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ alignas(16) int8_t sk[kScB][128];   // 8,192 B (loaded ONCE, reused across all heads & T_MULT tiles)
    __shared__ float sk_scale[kScB];                //   256 B
    __shared__ alignas(16) int8_t sq[kScT][128];   // 4,096 B
    __shared__ float sq_scale[kScT];                //   128 B -> 12,672 B total (3 CTAs/SM, STACK=0, LOCAL=0)

    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_t = warp & 1;
    const int warp_b = warp >> 1;
    const int t_base = warp_t * 16;
    const int b_base = warp_b * 16;
    const int g      = lane >> 2;
    const int tg     = lane & 3;
    const int r7     = g;

    const int t_grp0 = (int) blockIdx.x * (kScT * T_MULT);
    const int b0     = (int) blockIdx.y * kScB;
    const int t_end  = min(t_grp0 + kScT * T_MULT, rows);
    const long long p0 = at ? at[0] : pos;
    const long long nv_grp_last = (p0 + t_end) / idx_block;

    if ((long long) b0 >= nv_grp_last) {
        const int b_cnt = min(kScB, max_blocks - b0);
        for (int r = t_grp0; r < t_end; ++r) {
            ScoreT* dst = score + (size_t) r * (size_t) score_stride + b0;
            if (tid < b_cnt) dst[tid] = q4_encode_score<ScoreT>(0.0f, false);
        }
        return;
    }

    // 1. Load sk[64][128] int8 + sk_scale[64] ONCE per CTA (shared across all idx_heads and T_MULT query tiles).
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i   = tid + it * 256;
        const int r   = i >> 3;
        const int c16 = i & 7;
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (b0 + r < max_blocks && (long long) (b0 + r) < nv_grp_last) {
            packed = __ldg(reinterpret_cast<const uint4*>(pool_q + (size_t) (b0 + r) * 128u) + c16);
        }
        const int c16_swz = c16 ^ (r & 7);
        *reinterpret_cast<uint4*>(&sk[r][c16_swz * 16]) = packed;
    }
    if (tid < kScB) {
        sk_scale[tid] = (b0 + tid < max_blocks && (long long) (b0 + tid) < nv_grp_last)
            ? __half2float(__ushort_as_half(__ldg(pool_s + (size_t) (b0 + tid))))
            : 0.0f;
    }

    const int qr = t_base + g;
    const int kr = b_base + g;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    for (int tm = 0; tm < T_MULT; ++tm) {
        const int t0 = t_grp0 + tm * kScT;
        if (t0 >= rows) break;

        float total[2][4];
#pragma unroll
        for (int nb = 0; nb < 2; ++nb)
#pragma unroll
            for (int k = 0; k < 4; ++k) total[nb][k] = 0.0f;

#pragma unroll 1
        for (int h = 0; h < idx_heads; ++h) {
            if (h > 0 || tm > 0) __syncthreads();

            // 2. Quantize 32 query rows [t0..t0+31] for head h into sq[32][128] + sq_scale[32].
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r = it * 8 + warp;
                float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t0 + r < rows) {
                    qv = __ldg(reinterpret_cast<const float4*>(
                        idx_q + ((size_t) (t0 + r) * (size_t) idx_heads + (size_t) h) * 128u) + lane);
                }
                float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                }
                const float qs = amax / 127.0f;
                const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int q0 = max(-127, min(127, __float2int_rn(qv.x * inv_q)));
                const int q1 = max(-127, min(127, __float2int_rn(qv.y * inv_q)));
                const int q2 = max(-127, min(127, __float2int_rn(qv.z * inv_q)));
                const int q3 = max(-127, min(127, __float2int_rn(qv.w * inv_q)));
                const uint32_t qpack = ((uint32_t) (uint8_t) q0) |
                                       (((uint32_t) (uint8_t) q1) << 8) |
                                       (((uint32_t) (uint8_t) q2) << 16) |
                                       (((uint32_t) (uint8_t) q3) << 24);
                const int c16 = lane >> 2;
                const int w_in_16 = lane & 3;
                const int c16_swz = c16 ^ (r & 7);
                *reinterpret_cast<uint32_t*>(&sq[r][c16_swz * 16 + w_in_16 * 4]) = qpack;
                if (lane == 0) sq_scale[r] = qs;
            }
            __syncthreads();

            int32_t h_acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
                const int c16_0 = (k32 << 1) ^ r7;
                const int c16_1 = ((k32 << 1) + 1) ^ r7;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sq[qr][c16_0 * 16 + tg * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sq[qr][c16_1 * 16 + tg * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sq[qr + 8][c16_0 * 16 + tg * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sq[qr + 8][c16_1 * 16 + tg * 4]);

                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sk[kr][c16_0 * 16 + tg * 4]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sk[kr][c16_1 * 16 + tg * 4]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sk[kr + 8][c16_0 * 16 + tg * 4]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sk[kr + 8][c16_1 * 16 + tg * 4]);

                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[0][0]), "+r"(h_acc[0][1]) : "r"(a0), "r"(b00));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[0][0]), "+r"(h_acc[0][1]) : "r"(a2), "r"(b01));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[0][2]), "+r"(h_acc[0][3]) : "r"(a1), "r"(b00));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[0][2]), "+r"(h_acc[0][3]) : "r"(a3), "r"(b01));

                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[1][0]), "+r"(h_acc[1][1]) : "r"(a0), "r"(b10));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[1][0]), "+r"(h_acc[1][1]) : "r"(a2), "r"(b11));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[1][2]), "+r"(h_acc[1][3]) : "r"(a1), "r"(b10));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[1][2]), "+r"(h_acc[1][3]) : "r"(a3), "r"(b11));
            }

            const float qs_hi = sq_scale[qr];
            const float qs_lo = sq_scale[qr + 8];
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                const int kb_c0 = b_base + nb * 8 + 2 * tg;
                const float2 ks2 = *reinterpret_cast<const float2*>(&sk_scale[kb_c0]);
                const float d00 = float(h_acc[nb][0]) * (qs_hi * ks2.x);
                const float d01 = float(h_acc[nb][1]) * (qs_hi * ks2.y);
                const float d10 = float(h_acc[nb][2]) * (qs_lo * ks2.x);
                const float d11 = float(h_acc[nb][3]) * (qs_lo * ks2.y);
                total[nb][0] += (d00 > 0.0f ? d00 : 0.0f);
                total[nb][1] += (d01 > 0.0f ? d01 : 0.0f);
                total[nb][2] += (d10 > 0.0f ? d10 : 0.0f);
                total[nb][3] += (d11 > 0.0f ? d11 : 0.0f);
            }
        }

        const int r_hi = t0 + t_base + g;
        const int r_lo = r_hi + 8;
        const long long nv_hi = (p0 + r_hi + 1) / idx_block;
        const long long nv_lo = (p0 + r_lo + 1) / idx_block;

#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            const int c0 = b0 + b_base + nb * 8 + 2 * tg;
            const int c1 = c0 + 1;
            if constexpr (sizeof(ScoreT) == 2) {
                if (r_hi < rows && c0 < max_blocks) {
                    const uint16_t e0 = q4_encode_score<ScoreT>(total[nb][0] * inv_sqrt_d, c0 < nv_hi);
                    if (c1 < max_blocks) {
                        const uint16_t e1 = q4_encode_score<ScoreT>(total[nb][1] * inv_sqrt_d, c1 < nv_hi);
                        ScoreT* const dst = score + (size_t) r_hi * (size_t) score_stride + c0;
                        if ((((uintptr_t) dst) & 3u) == 0u) {
                            *reinterpret_cast<uint32_t*>(dst) = ((uint32_t) e0) | (((uint32_t) e1) << 16);
                        } else {
                            dst[0] = (ScoreT) e0;
                            dst[1] = (ScoreT) e1;
                        }
                    } else {
                        score[(size_t) r_hi * (size_t) score_stride + c0] = (ScoreT) e0;
                    }
                }
                if (r_lo < rows && c0 < max_blocks) {
                    const uint16_t e0 = q4_encode_score<ScoreT>(total[nb][2] * inv_sqrt_d, c0 < nv_lo);
                    if (c1 < max_blocks) {
                        const uint16_t e1 = q4_encode_score<ScoreT>(total[nb][3] * inv_sqrt_d, c1 < nv_lo);
                        ScoreT* const dst = score + (size_t) r_lo * (size_t) score_stride + c0;
                        if ((((uintptr_t) dst) & 3u) == 0u) {
                            *reinterpret_cast<uint32_t*>(dst) = ((uint32_t) e0) | (((uint32_t) e1) << 16);
                        } else {
                            dst[0] = (ScoreT) e0;
                            dst[1] = (ScoreT) e1;
                        }
                    } else {
                        score[(size_t) r_lo * (size_t) score_stride + c0] = (ScoreT) e0;
                    }
                }
            } else {
                if (r_hi < rows) {
                    const float v0 = (c0 >= nv_hi) ? -INFINITY : (total[nb][0] * inv_sqrt_d);
                    const float v1 = (c1 >= nv_hi) ? -INFINITY : (total[nb][1] * inv_sqrt_d);
                    if (c0 < max_blocks) score[(size_t) r_hi * (size_t) score_stride + c0] = v0;
                    if (c1 < max_blocks) score[(size_t) r_hi * (size_t) score_stride + c1] = v1;
                }
                if (r_lo < rows) {
                    const float v0 = (c0 >= nv_lo) ? -INFINITY : (total[nb][2] * inv_sqrt_d);
                    const float v1 = (c1 >= nv_lo) ? -INFINITY : (total[nb][3] * inv_sqrt_d);
                    if (c0 < max_blocks) score[(size_t) r_lo * (size_t) score_stride + c0] = v0;
                    if (c1 < max_blocks) score[(size_t) r_lo * (size_t) score_stride + c1] = v1;
                }
            }
        }
    }
#else
    (void) idx_q; (void) pool_q; (void) pool_s; (void) score; (void) score_stride; (void) max_blocks;
    (void) rows; (void) idx_heads; (void) idx_dim; (void) idx_block; (void) pos; (void) at;
#endif
}

// Wave C2C: Pre-quantize FP32 idx_q [rows, idx_heads, 128] once per chunk into INT8 q_i8 + FP32 q_scale (STACK=0).
__global__ void __launch_bounds__(256)
q4_idx_quant_q_i8_kernel(const float* __restrict__ idx_q, int8_t* __restrict__ q_i8,
                         float* __restrict__ q_scale, int total_vecs) {
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vec  = (int) blockIdx.x * 8 + warp;
    if (vec >= total_vecs) return;

    const float4 qv = __ldg(reinterpret_cast<const float4*>(idx_q + (size_t) vec * 128u) + lane);
    float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float qs = amax / 127.0f;
    const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(qv.x * inv_q)));
    const int q1 = max(-127, min(127, __float2int_rn(qv.y * inv_q)));
    const int q2 = max(-127, min(127, __float2int_rn(qv.z * inv_q)));
    const int q3 = max(-127, min(127, __float2int_rn(qv.w * inv_q)));
    const uint32_t qpack = ((uint32_t) (uint8_t) q0) |
                           (((uint32_t) (uint8_t) q1) << 8) |
                           (((uint32_t) (uint8_t) q2) << 16) |
                           (((uint32_t) (uint8_t) q3) << 24);
    *reinterpret_cast<uint32_t*>(q_i8 + (size_t) vec * 128u + lane * 4) = qpack;
    if (lane == 0) q_scale[vec] = qs;
}

#if !defined(STRATA_USE_HIP)
// Wave C2C: Q-Resident INT8 Tensor Core QSA Indexer Score kernel (24.75 KiB SMEM, 2 CTAs/SM, STACK=0, LOCAL=0).
// Loads all 4 heads of 32 query rows [16 KiB q_i8 + 512 B q_scale] ONCE into SMEM and sweeps K_TILES x 64 K-blocks
// with causal early-exit pruning (eliminates 64x redundant Q loads & 4,096x redundant Q quantizations).
template <int K_TILES, typename ScoreT = float>
__global__ void __launch_bounds__(256, 2)
q4_qsa_score_i8tc_qres_sm75_kernel(const int8_t* __restrict__ q_i8, const float* __restrict__ q_scale,
                                   const int8_t* __restrict__ pool_q, const uint16_t* __restrict__ pool_s,
                                   ScoreT* __restrict__ score, int score_stride, int max_blocks, int rows,
                                   int idx_dim, int idx_block, long long pos, const long long* __restrict__ at) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ alignas(16) int8_t sq[4][kScT][128]; // 16,384 B (all 4 heads x 32 query rows resident in SMEM)
    __shared__ float sq_scale[4][kScT];             //    512 B
    __shared__ alignas(16) int8_t sk[kScB][128];    //  8,192 B (streamed per 64-block K-tile)
    __shared__ float sk_scale[kScB];                //    256 B -> 25,344 B total (2 CTAs/SM with 64 KiB carveout)

    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_t = warp & 1;
    const int warp_b = warp >> 1;
    const int t_base = warp_t * 16;
    const int b_base = warp_b * 16;
    const int g      = lane >> 2;
    const int tg     = lane & 3;
    const int r7     = g;

    const int t0     = (int) blockIdx.x * kScT;
    const int b_grp0 = (int) blockIdx.y * (kScB * K_TILES);
    if (t0 >= rows || b_grp0 >= max_blocks) return;

    const int t_end  = min(t0 + kScT, rows);
    const long long p0 = at ? at[0] : pos;
    const long long nv_grp_last = (p0 + t_end) / idx_block;

    // Fast causal mask fill when the entire K_TILES range lies strictly in the causal future.
    if ((long long) b_grp0 >= nv_grp_last) {
        const int b_end = min(b_grp0 + kScB * K_TILES, max_blocks);
        for (int r = t0; r < t_end; ++r) {
            ScoreT* const dst = score + (size_t) r * (size_t) score_stride;
            for (int c = b_grp0 + tid; c < b_end; c += 256) {
                dst[c] = q4_encode_score<ScoreT>(0.0f, false);
            }
        }
        return;
    }

    // 1. Load sq[4][32][128] + sq_scale[4][32] ONCE per CTA (1024 uint4s / 256 threads = 4 coalesced loads).
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i   = tid + it * 256;
        const int c16 = i & 7;
        const int rh  = i >> 3;
        const int r   = rh >> 2;
        const int h   = rh & 3;
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (t0 + r < rows) {
            packed = __ldg(reinterpret_cast<const uint4*>(
                q_i8 + ((size_t) (t0 + r) * 4u + (size_t) h) * 128u) + c16);
        }
        const int c16_swz = c16 ^ (r & 7);
        *reinterpret_cast<uint4*>(&sq[h][r][c16_swz * 16]) = packed;
    }
    if (tid < 128) {
        const int r = tid >> 2;
        const int h = tid & 3;
        sq_scale[h][r] = (t0 + r < rows)
            ? __ldg(q_scale + (size_t) (t0 + r) * 4u + (size_t) h)
            : 0.0f;
    }

    const int qr = t_base + g;
    const int kr = b_base + g;
    const int r_hi = t0 + qr;
    const int r_lo = r_hi + 8;
    const long long nv_hi = (p0 + r_hi + 1) / idx_block;
    const long long nv_lo = (p0 + r_lo + 1) / idx_block;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

#pragma unroll 1
    for (int kt = 0; kt < K_TILES; ++kt) {
        const int b0 = b_grp0 + kt * kScB;
        if (b0 >= max_blocks) break;

        if ((long long) b0 >= nv_grp_last) {
            const int b_end = min(b_grp0 + K_TILES * kScB, max_blocks);
            for (int r = t0; r < t_end; ++r) {
                ScoreT* const dst = score + (size_t) r * (size_t) score_stride;
                for (int c = b0 + tid; c < b_end; c += 256) {
                    dst[c] = q4_encode_score<ScoreT>(0.0f, false);
                }
            }
            break;
        }

        if (kt > 0) __syncthreads();

        // 2. Stream sk[64][128] + sk_scale[64] for this 64-block K-tile (reused across 32 queries x 4 heads = 128x).
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i   = tid + it * 256;
            const int r   = i >> 3;
            const int c16 = i & 7;
            uint4 packed = make_uint4(0u, 0u, 0u, 0u);
            if (b0 + r < max_blocks && (long long) (b0 + r) < nv_grp_last) {
                packed = __ldg(reinterpret_cast<const uint4*>(pool_q + (size_t) (b0 + r) * 128u) + c16);
            }
            const int c16_swz = c16 ^ (r & 7);
            *reinterpret_cast<uint4*>(&sk[r][c16_swz * 16]) = packed;
        }
        if (tid < kScB) {
            sk_scale[tid] = (b0 + tid < max_blocks && (long long) (b0 + tid) < nv_grp_last)
                ? __half2float(__ushort_as_half(__ldg(pool_s + (size_t) (b0 + tid))))
                : 0.0f;
        }
        __syncthreads();

        float total[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int32_t h_acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
                const int c16_0 = (k32 << 1) ^ r7;
                const int c16_1 = ((k32 << 1) + 1) ^ r7;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sq[h][qr][c16_0 * 16 + tg * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sq[h][qr][c16_1 * 16 + tg * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sq[h][qr + 8][c16_0 * 16 + tg * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sq[h][qr + 8][c16_1 * 16 + tg * 4]);

                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sk[kr][c16_0 * 16 + tg * 4]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sk[kr][c16_1 * 16 + tg * 4]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sk[kr + 8][c16_0 * 16 + tg * 4]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sk[kr + 8][c16_1 * 16 + tg * 4]);

                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[0][0]), "+r"(h_acc[0][1]) : "r"(a0), "r"(b00));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[0][0]), "+r"(h_acc[0][1]) : "r"(a2), "r"(b01));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[0][2]), "+r"(h_acc[0][3]) : "r"(a1), "r"(b00));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[0][2]), "+r"(h_acc[0][3]) : "r"(a3), "r"(b01));

                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[1][0]), "+r"(h_acc[1][1]) : "r"(a0), "r"(b10));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[1][0]), "+r"(h_acc[1][1]) : "r"(a2), "r"(b11));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[1][2]), "+r"(h_acc[1][3]) : "r"(a1), "r"(b10));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                             : "+r"(h_acc[1][2]), "+r"(h_acc[1][3]) : "r"(a3), "r"(b11));
            }

            const float qs_hi = sq_scale[h][qr];
            const float qs_lo = sq_scale[h][qr + 8];
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                const int kb_c0 = b_base + nb * 8 + 2 * tg;
                const float2 ks2 = *reinterpret_cast<const float2*>(&sk_scale[kb_c0]);
                const float d00 = float(h_acc[nb][0]) * (qs_hi * ks2.x);
                const float d01 = float(h_acc[nb][1]) * (qs_hi * ks2.y);
                const float d10 = float(h_acc[nb][2]) * (qs_lo * ks2.x);
                const float d11 = float(h_acc[nb][3]) * (qs_lo * ks2.y);
                total[nb][0] += (d00 > 0.0f ? d00 : 0.0f);
                total[nb][1] += (d01 > 0.0f ? d01 : 0.0f);
                total[nb][2] += (d10 > 0.0f ? d10 : 0.0f);
                total[nb][3] += (d11 > 0.0f ? d11 : 0.0f);
            }
        }

#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            const int c0 = b0 + b_base + nb * 8 + 2 * tg;
            const int c1 = c0 + 1;
            if constexpr (sizeof(ScoreT) == 2) {
                if (r_hi < rows && c0 < max_blocks) {
                    const uint16_t e0 = q4_encode_score<ScoreT>(total[nb][0] * inv_sqrt_d, c0 < nv_hi);
                    if (c1 < max_blocks) {
                        const uint16_t e1 = q4_encode_score<ScoreT>(total[nb][1] * inv_sqrt_d, c1 < nv_hi);
                        ScoreT* const dst = score + (size_t) r_hi * (size_t) score_stride + c0;
                        if ((((uintptr_t) dst) & 3u) == 0u) {
                            *reinterpret_cast<uint32_t*>(dst) = ((uint32_t) e0) | (((uint32_t) e1) << 16);
                        } else {
                            dst[0] = (ScoreT) e0;
                            dst[1] = (ScoreT) e1;
                        }
                    } else {
                        score[(size_t) r_hi * (size_t) score_stride + c0] = (ScoreT) e0;
                    }
                }
                if (r_lo < rows && c0 < max_blocks) {
                    const uint16_t e0 = q4_encode_score<ScoreT>(total[nb][2] * inv_sqrt_d, c0 < nv_lo);
                    if (c1 < max_blocks) {
                        const uint16_t e1 = q4_encode_score<ScoreT>(total[nb][3] * inv_sqrt_d, c1 < nv_lo);
                        ScoreT* const dst = score + (size_t) r_lo * (size_t) score_stride + c0;
                        if ((((uintptr_t) dst) & 3u) == 0u) {
                            *reinterpret_cast<uint32_t*>(dst) = ((uint32_t) e0) | (((uint32_t) e1) << 16);
                        } else {
                            dst[0] = (ScoreT) e0;
                            dst[1] = (ScoreT) e1;
                        }
                    } else {
                        score[(size_t) r_lo * (size_t) score_stride + c0] = (ScoreT) e0;
                    }
                }
            } else {
                if (r_hi < rows) {
                    const float v0 = (c0 >= nv_hi) ? -INFINITY : (total[nb][0] * inv_sqrt_d);
                    const float v1 = (c1 >= nv_hi) ? -INFINITY : (total[nb][1] * inv_sqrt_d);
                    if (c0 < max_blocks) score[(size_t) r_hi * (size_t) score_stride + c0] = v0;
                    if (c1 < max_blocks) score[(size_t) r_hi * (size_t) score_stride + c1] = v1;
                }
                if (r_lo < rows) {
                    const float v0 = (c0 >= nv_lo) ? -INFINITY : (total[nb][2] * inv_sqrt_d);
                    const float v1 = (c1 >= nv_lo) ? -INFINITY : (total[nb][3] * inv_sqrt_d);
                    if (c0 < max_blocks) score[(size_t) r_lo * (size_t) score_stride + c0] = v0;
                    if (c1 < max_blocks) score[(size_t) r_lo * (size_t) score_stride + c1] = v1;
                }
            }
        }
    }
#else
    (void) q_i8; (void) q_scale; (void) pool_q; (void) pool_s; (void) score; (void) score_stride;
    (void) max_blocks; (void) rows; (void) idx_dim; (void) idx_block; (void) pos; (void) at;
#endif
}
#endif
#endif

template <bool F16_POOL = false, typename ScoreT = float>
__global__ void __launch_bounds__(256)
q4_qsa_score_tiled_kernel(const float* __restrict__ idx_q, const void* __restrict__ idx_pool,
                          ScoreT* __restrict__ score, int score_stride, int max_blocks, int rows, int idx_heads,
                          int idx_dim, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ __align__(16) float sk[kScB][128];
    __shared__ __align__(16) float sq[kScT][128];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int b0 = blockIdx.x * kScB, t0 = blockIdx.y * kScT;
    const long long p0 = at ? at[0] : pos;
    // the pooled blocks this CTA can see: none past the last row's
    const long long nv_last = (p0 + min(t0 + kScT, rows)) / idx_block;
    for (int i = tid; i < kScB * 32; i += 256) {
        const int r = i >> 5, l = i & 31;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (b0 + r < max_blocks && b0 + r < nv_last) {
            if constexpr (F16_POOL) {
                const uint2 pk = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const __half*>(idx_pool) + (size_t) (b0 + r) * 128 + l * 4);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
                v = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                v = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(idx_pool) + (size_t) (b0 + r) * 128 + l * 4);
            }
        }
        *reinterpret_cast<float4*>(&sk[r][sc_swz(r, l)]) = v;
    }
    float total[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) total[a][c] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
        __syncthreads();
        for (int i = tid; i < kScT * 32; i += 256) {
            const int r = i >> 5, l = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + r < rows)
                v = *reinterpret_cast<const float4*>(idx_q + ((size_t) (t0 + r) * idx_heads + h) * 128 + l * 4);
            *reinterpret_cast<float4*>(&sq[r][sc_swz(r, l)]) = v;
        }
        __syncthreads();
        float st[2][4][5];   // a binary counter's partial sums, by level
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int l = ((j & 1) << 4) | ((j & 2) << 2) | (j & 4) | ((j & 8) >> 2) | ((j & 16) >> 4);
            float4 qv[2], kv[4];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const int r = ty + 16 * a;
                qv[a] = *reinterpret_cast<const float4*>(&sq[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = tx + 16 * c;
                kv[c] = *reinterpret_cast<const float4*>(&sk[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 k4 = kv[c], q4 = qv[a];
                    float v = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    int lvl = 0;
#pragma unroll
                    for (; lvl < 5 && ((j >> lvl) & 1); ++lvl) v = st[a][c][lvl] + v;
                    if (lvl < 5) st[a][c][lvl] = v;
                    else total[a][c] += (v > 0.0f ? v : 0.0f);
                }
        }
    }
    const float inv_sqrt_d = rsqrtf(float(idx_dim));   // the argument, not 128.0f: a constant folds to other bits
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int t = t0 + ty + 16 * a;
        if (t >= rows) continue;
        const long long nv = (p0 + t + 1) / idx_block;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int b = b0 + tx + 16 * c;
            if (b >= max_blocks) continue;
            score[(size_t) t * score_stride + b] = q4_encode_score<ScoreT>(total[a][c] * inv_sqrt_d, b < nv);
        }
    }
}

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// 4-pass 8-bit radix top-k over complete blocks [0, nv), emitting selected cells in ascending order + tail cells.
__global__ void __launch_bounds__(256)
q4_qsa_topk_kernel(const float* __restrict__ score, int score_stride,
                   int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                   int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_a[256], s_b[256];
    __shared__ int s_digit, s_above;

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    const int per = (nv + 255) / 256;
    const int b0 = tid * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;

    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = b0; b < b1; ++b) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    s_a[tid] = gt;
    s_b[tid] = eq;
    __syncthreads();
    if (tid == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag;
            s_b[i] = ae;
            ag += g;
            ae += e;
        }
    }
    __syncthreads();
    int my_eq = eq_budget - s_b[tid];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel_blocks = gt + my_eq;
    __syncthreads();
    s_a[tid] = sel_blocks;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int i = 0; i < 256; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    __syncthreads();
    int wpos = s_a[tid] * idx_block;
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        } else if (k == thr && eq_left > 0) {
            --eq_left;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// The same selection as q4_qsa_topk_kernel, with coalesced reads: the four histogram passes take the scores 256 apart
// (a count does not depend on the order it is made in), and one pass writes the selection in rounds of 256 consecutive
// blocks, ranked by a prefix count over the CTA (a warp's ballot, then the warps before it). Blocks above the threshold
// are taken, and of those equal to it the lowest-numbered, as the per-thread ranges of the other kernel take them.
__global__ void __launch_bounds__(256)
q4_qsa_topk_coal_kernel(const float* __restrict__ score, int score_stride,
                        int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                        int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_digit, s_above;
    __shared__ int s_wg[8], s_we[8];

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = tid; b < nv; b += 256) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const unsigned lt = (1u << lane) - 1u;
    int eq_seen = 0, written = 0;
    for (int base = 0; base < nv; base += 256) {
        const int b = base + tid;
        const uint32_t k = b < nv ? order_key(sc[b]) : 0u;
        const bool g = b < nv && k > thr;
        const bool e = b < nv && k == thr;
        const unsigned me = __ballot_sync(0xffffffffu, e);
        if (lane == 0) s_we[warp] = __popc(me);
        __syncthreads();
        int e_before = eq_seen, e_round = 0;
        for (int w = 0; w < 8; ++w) {
            e_before += w < warp ? s_we[w] : 0;
            e_round += s_we[w];
        }
        const bool sel = g || (e && e_before + __popc(me & lt) < eq_budget);
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wg[warp] = __popc(ms);
        __syncthreads();
        int s_before = written, s_round = 0;
        for (int w = 0; w < 8; ++w) {
            s_before += w < warp ? s_wg[w] : 0;
            s_round += s_wg[w];
        }
        if (sel) {
            int wpos = (s_before + __popc(ms & lt)) * idx_block;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
        eq_seen += e_round;
        written += s_round;
        __syncthreads();   // s_we / s_wg are rewritten next round
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// ---- Shale v0.3.5: 0-ULP Decode QSA Score (Multi-Row Subwarp-8 __ldcs) + Multi-CTA Parallel Top-K ----
// Eliminates M-times redundant idx_pool reads in decode (M=1..8) and single-CTA radix bottleneck across 68 SMs.

template<int ROWS, bool F16_POOL = false, typename ScoreT = float>
__global__ void __launch_bounds__(256)
q4_qsa_score_sub8_cs_kernel(const float* __restrict__ idx_q, const void* __restrict__ idx_pool,
                            ScoreT* __restrict__ score, int score_stride, int max_blocks,
                            int idx_heads, int idx_dim, int idx_block, long long pos,
                            const long long* __restrict__ at) {
    const int sub = threadIdx.x >> 3;   // 0..31 -> 32 pooled blocks per CTA
    const int g   = threadIdx.x & 7;    // 0..7  -> 8 threads per block (4 float4s each)
    const int b = blockIdx.x * 32 + sub;
    if (b >= max_blocks) return;

    const long long p0 = at ? at[0] : pos;
    const long long nv_max = (p0 + ROWS) / idx_block;
    if (b >= nv_max) {
        if (g == 0) {
#pragma unroll
            for (int t = 0; t < ROWS; ++t) score[(size_t) t * score_stride + b] = q4_encode_score<ScoreT>(0.0f, false);
        }
        return;
    }

    // Streaming loads (__ldcs) keep idx_q pinned in L1 while reading idx_pool ONCE for all ROWS tokens.
    float4 k0, k1, k2, k3;
    if constexpr (F16_POOL) {
        // 2x 128-bit coalesced streaming loads per thread (256 B/block = half of FP32!).
        const uint4* kb = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(idx_pool) + (size_t) b * 128);
        const uint4 p0 = __ldcs(kb + g);
        const uint4 p1 = __ldcs(kb + g + 8);
        const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&p0.x));
        const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&p0.y));
        const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&p0.z));
        const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&p0.w));
        const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&p1.x));
        const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&p1.y));
        const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&p1.z));
        const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&p1.w));
        k0 = make_float4(a0.x, a0.y, a1.x, a1.y);
        k1 = make_float4(a2.x, a2.y, a3.x, a3.y);
        k2 = make_float4(b0.x, b0.y, b1.x, b1.y);
        k3 = make_float4(b2.x, b2.y, b3.x, b3.y);
    } else {
        const float4* kb = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(idx_pool) + (size_t) b * 128);
        k0 = __ldcs(kb + g);
        k1 = __ldcs(kb + g + 8);
        k2 = __ldcs(kb + g + 16);
        k3 = __ldcs(kb + g + 24);
    }

    float total[ROWS];
#pragma unroll
    for (int t = 0; t < ROWS; ++t) total[t] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
#pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            const float4* qh = reinterpret_cast<const float4*>(idx_q + ((size_t) t * idx_heads + h) * 128);
            float4 q0, q1, q2, q3;
            if constexpr (F16_POOL) {
                q0 = __ldg(qh + (g << 1));
                q1 = __ldg(qh + (g << 1) + 1);
                q2 = __ldg(qh + (g << 1) + 16);
                q3 = __ldg(qh + (g << 1) + 17);
            } else {
                q0 = __ldg(qh + g);
                q1 = __ldg(qh + g + 8);
                q2 = __ldg(qh + g + 16);
                q3 = __ldg(qh + g + 24);
            }
            const float d0 = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w;
            const float d2 = k2.x * q2.x + k2.y * q2.y + k2.z * q2.z + k2.w * q2.w;
            const float d1 = k1.x * q1.x + k1.y * q1.y + k1.z * q1.z + k1.w * q1.w;
            const float d3 = k3.x * q3.x + k3.y * q3.y + k3.z * q3.z + k3.w * q3.w;
            float d = (d0 + d2) + (d1 + d3);
            const unsigned sub_mask = 0xffu << (threadIdx.x & 24);
            d += __shfl_xor_sync(sub_mask, d, 4);
            d += __shfl_xor_sync(sub_mask, d, 2);
            d += __shfl_xor_sync(sub_mask, d, 1);
            total[t] += (d > 0.0f ? d : 0.0f);
        }
    }
    if (g == 0) {
        const float inv_sqrt_d = rsqrtf(float(idx_dim));
#pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            const long long nv_t = (p0 + t + 1) / idx_block;
            score[(size_t) t * score_stride + b] = q4_encode_score<ScoreT>(total[t] * inv_sqrt_d, b < nv_t);
        }
    }
}

// Wave C1 bit2(4): Decode Split-Plane INT8 QSA Score (SMEM Q quantization + 1x uint4 __ldcs + 4x __dp4a, STACK:0 / LOCAL:0).
template <int ROWS, typename ScoreT = float>
__global__ void __launch_bounds__(256)
q4_qsa_score_sub8_cs_i8_kernel(const float* __restrict__ idx_q, const int8_t* __restrict__ pool_q,
                               const uint16_t* __restrict__ pool_s, ScoreT* __restrict__ score,
                               int score_stride, int max_blocks, int idx_heads, int idx_dim,
                               int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ alignas(16) int8_t s_q[ROWS][4][128];
    __shared__ float s_qs[ROWS][4];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

#pragma unroll
    for (int wh = warp; wh < ROWS * 4; wh += 8) {
        const int t = wh >> 2;
        const int h = wh & 3;
        const float4 qv = __ldg(reinterpret_cast<const float4*>(
            idx_q + ((size_t) t * 4u + (size_t) h) * 128u) + lane);
        float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float qs = amax / 127.0f;
        const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(qv.x * inv_q)));
        const int q1 = max(-127, min(127, __float2int_rn(qv.y * inv_q)));
        const int q2 = max(-127, min(127, __float2int_rn(qv.z * inv_q)));
        const int q3 = max(-127, min(127, __float2int_rn(qv.w * inv_q)));
        const uint32_t qpack = ((uint32_t) (uint8_t) q0) |
                               (((uint32_t) (uint8_t) q1) << 8) |
                               (((uint32_t) (uint8_t) q2) << 16) |
                               (((uint32_t) (uint8_t) q3) << 24);
        *reinterpret_cast<uint32_t*>(&s_q[t][h][lane * 4]) = qpack;
        if (lane == 0) s_qs[t][h] = qs;
    }
    __syncthreads();

    const int sub = tid >> 3;
    const int g   = tid & 7;
    const int b   = (int) blockIdx.x * 32 + sub;
    if (b >= max_blocks) return;

    const long long p0 = at ? at[0] : pos;
    const long long nv_max = (p0 + ROWS) / idx_block;
    if (b >= nv_max) {
        if (g == 0) {
#pragma unroll
            for (int t = 0; t < ROWS; ++t) score[(size_t) t * score_stride + b] = q4_encode_score<ScoreT>(0.0f, false);
        }
        return;
    }

    const uint4 kw = __ldcs(reinterpret_cast<const uint4*>(pool_q + (size_t) b * 128u) + g);
    const float kscale = __half2float(__ushort_as_half(__ldg(pool_s + b)));
    const unsigned sub_mask = 0xffu << (tid & 24);

    float total[ROWS];
#pragma unroll
    for (int t = 0; t < ROWS; ++t) total[t] = 0.0f;

#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            const uint4 qw = *reinterpret_cast<const uint4*>(&s_q[t][h][g * 16]);
            int idot = 0;
            idot = __dp4a((int) kw.x, (int) qw.x, idot);
            idot = __dp4a((int) kw.y, (int) qw.y, idot);
            idot = __dp4a((int) kw.z, (int) qw.z, idot);
            idot = __dp4a((int) kw.w, (int) qw.w, idot);
            idot += __shfl_xor_sync(sub_mask, idot, 4);
            idot += __shfl_xor_sync(sub_mask, idot, 2);
            idot += __shfl_xor_sync(sub_mask, idot, 1);
            const float d = float(idot) * (s_qs[t][h] * kscale);
            total[t] += (d > 0.0f ? d : 0.0f);
        }
    }

    if (g == 0) {
        const float inv_sqrt_d = rsqrtf(float(idx_dim));
#pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            const long long nv_t = (p0 + t + 1) / idx_block;
            score[(size_t) t * score_stride + b] = q4_encode_score<ScoreT>(total[t] * inv_sqrt_d, b < nv_t);
        }
    }
}

#if !defined(STRATA_USE_HIP)
static constexpr int kQsaTopkCandCap = 4096;
struct Q4QsaTopkRowWs {
    uint32_t g_hist[2048];
    uint32_t done_p12;
    uint32_t done_p34;
    uint32_t cand_write;
    uint32_t d0, above0, cand_cnt, thr, eq_budget, fast_mode;
    uint32_t cta_gt0[32];
    uint32_t cta_sel_off[32];
    uint32_t cta_eq_off[32];
    uint32_t cand_k[kQsaTopkCandCap];
    uint16_t cand_c[kQsaTopkCandCap];
    uint32_t cta_fine[32][32];
};

__device__ __forceinline__ void q4_warp_hist_add(uint32_t* hist, uint32_t bin, int lane) {
    const unsigned mask = __activemask();
    const unsigned peers = __match_any_sync(mask, bin);
    const int leader = __ffs(peers) - 1;
    if (lane == leader) atomicAdd(&hist[bin], __popc(peers));
}

__device__ __forceinline__ uint32_t order_key_f16(uint16_t raw) {
    return (raw == 0xFFFFu) ? 0u : ((uint32_t) raw + 1u);
}

__device__ __forceinline__ void q4_warp_hist_add_f16_bin(uint32_t* hist, uint16_t raw, int lane) {
    if (raw == 0xFFFFu) return; // causal/invalid -INF sentinel: never enters histogram
    const uint32_t k = (uint32_t) raw + 1u;
    q4_warp_hist_add(hist, k >> 5, lane);
}

__device__ __forceinline__ int q4_warp_sum_i32(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int q4_warp_scan_inc_i32(int v, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, v, d);
        if (lane >= d) v += u;
    }
    return v;
}

// Shale v0.6: Single-CTA 2-pass exact Top-K for prefill (rows >= 16), replacing 5-pass q4_qsa_topk_coal_kernel.
//   Pass 1: vectorized float4 __ldg + Turing MATCH.ANY 11-bit coarse histogram -> finds pivot bin d0 & cand_cnt.
//   Pass 2: vectorized float4 __ldg ascending scan -> stores strictly-ascending s_gt_b (<top_blocks) & s_cand_{k,b} in SMEM.
//   Phase 3: 100% in-SMEM 2-step radix refine (exact 32-bit thr & lowest-block-id tie-break) + O(log K) parallel merge
//            + 100% coalesced emit. Seamless in-kernel 4-pass fallback if cand_cnt > 2048 or top_blocks > 1024 (0-ULP exact).
//   SMEM = 28.2 KiB -> 2 CTAs/SM with 64 KiB carveout, STACK = 0, LOCAL = 0, 0 B extra VRAM.
__global__ void __launch_bounds__(256, 2)
q4_qsa_topk_2pass_sm75_kernel(const float* __restrict__ score, int score_stride,
                              int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                              int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    constexpr int kCandCap = 2048;
    constexpr int kTopCap  = 1024;
    __shared__ union {
        uint32_t hist[2048];
        struct {
            int32_t eq_b[kTopCap];
            int32_t sel_b[kTopCap];
        } m;
    } u_sm;
    __shared__ uint32_t s_cand_k[kCandCap];
    __shared__ int32_t  s_cand_b[kCandCap];
    __shared__ int32_t  s_gt_b[kTopCap];
    __shared__ int      s_wsum[8];
    __shared__ int      s_wg[8];
    __shared__ int      s_we[8];
    __shared__ uint32_t s_d0, s_above0, s_cand_cnt;
    __shared__ int      s_digit, s_above;

    const int qi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * (size_t) sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * (size_t) score_stride;

    // ---- Pass 1: 11-bit coarse histogram via vectorized float4 + MATCH.ANY ----
    for (int i = tid; i < 2048; i += 256) u_sm.hist[i] = 0u;
    __syncthreads();

    const int mis = (int) ((((uintptr_t) sc) & 15u) >> 2);
    const int b_al0 = min(nv, (4 - mis) & 3);
    const int b_al1 = b_al0 + ((nv - b_al0) & ~3);
    if (tid < b_al0) atomicAdd(&u_sm.hist[order_key(__ldg(sc + tid)) >> 21], 1u);
    const float4* sc4 = reinterpret_cast<const float4*>(sc + b_al0);
    const int n4 = (b_al1 - b_al0) >> 2;
    for (int i = tid; i < n4; i += 256) {
        const float4 v = __ldg(sc4 + i);
        q4_warp_hist_add(u_sm.hist, order_key(v.x) >> 21, lane);
        q4_warp_hist_add(u_sm.hist, order_key(v.y) >> 21, lane);
        q4_warp_hist_add(u_sm.hist, order_key(v.z) >> 21, lane);
        q4_warp_hist_add(u_sm.hist, order_key(v.w) >> 21, lane);
    }
    if (b_al1 + tid < nv) atomicAdd(&u_sm.hist[order_key(__ldg(sc + b_al1 + tid)) >> 21], 1u);
    __syncthreads();

    // 8-warp descending reduction over 2048 bins
    {
        const int w_hi = 2047 - warp * 256;
        const int w_lo = w_hi - 255;
        int wsum = 0;
        for (int i = w_hi - lane; i >= w_lo; i -= 32) wsum += (int) u_sm.hist[i];
        wsum = q4_warp_sum_i32(wsum);
        if (lane == 0) s_wsum[warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            int cum = 0, target_w = 7;
            for (int w = 0; w < 8; ++w) {
                if (cum + s_wsum[w] >= top_blocks) { target_w = w; break; }
                cum += s_wsum[w];
            }
            int d = 2047 - target_w * 256;
            const int d_lo = d - 255;
            for (; d > d_lo; --d) {
                if (cum + (int) u_sm.hist[d] >= top_blocks) break;
                cum += (int) u_sm.hist[d];
            }
            s_d0 = (uint32_t) d;
            s_above0 = (uint32_t) cum;
            s_cand_cnt = u_sm.hist[d];
        }
        __syncthreads();
    }

    const uint32_t d0 = s_d0;
    const int above0 = (int) s_above0;
    const int cand_cnt = (int) s_cand_cnt;

    if (top_blocks <= kTopCap && cand_cnt <= kCandCap) {
        // ---- Pass 2: Single ascending float4 HBM scan -> fill s_gt_b[] & (s_cand_k[], s_cand_b[]) ----
        int gt_written = 0;
        int eq_written = 0;
        if (b_al0 > 0) {
            if (tid == 0) {
                for (int b = 0; b < b_al0; ++b) {
                    const uint32_t k = order_key(__ldg(sc + b));
                    const uint32_t bin = k >> 21;
                    if (bin > d0) s_gt_b[gt_written++] = b;
                    else if (bin == d0) { s_cand_k[eq_written] = k; s_cand_b[eq_written] = b; ++eq_written; }
                }
                s_wg[0] = gt_written;
                s_we[0] = eq_written;
            }
            __syncthreads();
            gt_written = s_wg[0];
            eq_written = s_we[0];
            __syncthreads();
        }

        for (int base4 = 0; base4 < n4; base4 += 256) {
            const int i = base4 + tid;
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            int gt0 = 0, gt1 = 0, gt2 = 0, gt3 = 0;
            int eq0 = 0, eq1 = 0, eq2 = 0, eq3 = 0;
            const int b_base = b_al0 + (i << 2);
            if (i < n4) {
                const float4 v = __ldg(sc4 + i);
                k0 = order_key(v.x); const uint32_t c0 = k0 >> 21; gt0 = (c0 > d0); eq0 = (c0 == d0);
                k1 = order_key(v.y); const uint32_t c1 = k1 >> 21; gt1 = (c1 > d0); eq1 = (c1 == d0);
                k2 = order_key(v.z); const uint32_t c2 = k2 >> 21; gt2 = (c2 > d0); eq2 = (c2 == d0);
                k3 = order_key(v.w); const uint32_t c3 = k3 >> 21; gt3 = (c3 > d0); eq3 = (c3 == d0);
            }
            const int my_gt = gt0 + gt1 + gt2 + gt3;
            const int my_eq = eq0 + eq1 + eq2 + eq3;
            const int inc_gt = q4_warp_scan_inc_i32(my_gt, lane);
            const int inc_eq = q4_warp_scan_inc_i32(my_eq, lane);
            if (lane == 31) {
                s_wg[warp] = inc_gt;
                s_we[warp] = inc_eq;
            }
            __syncthreads();
            int g_before = gt_written, g_round = 0;
            int e_before = eq_written, e_round = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                g_before += (w < warp) ? s_wg[w] : 0;
                g_round  += s_wg[w];
                e_before += (w < warp) ? s_we[w] : 0;
                e_round  += s_we[w];
            }
            if (my_gt > 0) {
                int gp = g_before + (inc_gt - my_gt);
                if (gt0) s_gt_b[gp++] = b_base + 0;
                if (gt1) s_gt_b[gp++] = b_base + 1;
                if (gt2) s_gt_b[gp++] = b_base + 2;
                if (gt3) s_gt_b[gp++] = b_base + 3;
            }
            if (my_eq > 0) {
                int ep = e_before + (inc_eq - my_eq);
                if (eq0) { s_cand_k[ep] = k0; s_cand_b[ep] = b_base + 0; ++ep; }
                if (eq1) { s_cand_k[ep] = k1; s_cand_b[ep] = b_base + 1; ++ep; }
                if (eq2) { s_cand_k[ep] = k2; s_cand_b[ep] = b_base + 2; ++ep; }
                if (eq3) { s_cand_k[ep] = k3; s_cand_b[ep] = b_base + 3; ++ep; }
            }
            gt_written += g_round;
            eq_written += e_round;
            __syncthreads();
        }

        if (b_al1 < nv) {
            if (tid == 0) {
                for (int b = b_al1; b < nv; ++b) {
                    const uint32_t k = order_key(__ldg(sc + b));
                    const uint32_t bin = k >> 21;
                    if (bin > d0) s_gt_b[gt_written++] = b;
                    else if (bin == d0) { s_cand_k[eq_written] = k; s_cand_b[eq_written] = b; ++eq_written; }
                }
            }
            __syncthreads();
        }

        // ---- Phase 3: 100% in-SMEM 2-step radix refine (zero HBM reads!) ----
        uint32_t prefix = d0 << 21;
        int above = above0;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int shift = (pass == 0) ? 10 : 0;
            const int nb    = (pass == 0) ? 2048 : 1024;
            const uint32_t bmask   = (uint32_t) (nb - 1);
            const uint32_t hi_mask = (pass == 0) ? (0xffffffffu << 21) : (0xffffffffu << 10);
            for (int i = tid; i < nb; i += 256) u_sm.hist[i] = 0u;
            __syncthreads();
            for (int i = tid; i < cand_cnt; i += 256) {
                const uint32_t k = s_cand_k[i];
                if ((k & hi_mask) == prefix) atomicAdd(&u_sm.hist[(k >> shift) & bmask], 1u);
            }
            __syncthreads();
            const int ch = nb >> 3;
            const int w_hi = nb - 1 - warp * ch;
            const int w_lo = w_hi - ch + 1;
            int wsum = 0;
            for (int i = w_hi - lane; i >= w_lo; i -= 32) wsum += (int) u_sm.hist[i];
            wsum = q4_warp_sum_i32(wsum);
            if (lane == 0) s_wsum[warp] = wsum;
            __syncthreads();
            if (tid == 0) {
                int cum = above, target_w = 7;
                for (int w = 0; w < 8; ++w) {
                    if (cum + s_wsum[w] >= top_blocks) { target_w = w; break; }
                    cum += s_wsum[w];
                }
                int d = nb - 1 - target_w * ch;
                const int d_lo = d - ch + 1;
                for (; d > d_lo; --d) {
                    if (cum + (int) u_sm.hist[d] >= top_blocks) break;
                    cum += (int) u_sm.hist[d];
                }
                s_digit = d;
                s_above = cum;
            }
            __syncthreads();
            prefix |= (uint32_t) s_digit << shift;
            above = s_above;
            __syncthreads();
        }

        // Compact winning pivot-bin blocks into u_sm.m.eq_b[0..need-1] (strictly ascending, lowest-id tie-break)
        const uint32_t thr = prefix;
        const int eq_budget = top_blocks - above;
        const int need = top_blocks - above0;
        const unsigned lt = (1u << lane) - 1u;
        int eq_seen = 0, sel_written = 0;
        for (int base = 0; base < cand_cnt; base += 256) {
            const int idx = base + tid;
            const uint32_t k = (idx < cand_cnt) ? s_cand_k[idx] : 0u;
            const bool g = (idx < cand_cnt) && (k > thr);
            const bool e = (idx < cand_cnt) && (k == thr);
            const unsigned me = __ballot_sync(0xffffffffu, e);
            if (lane == 0) s_we[warp] = __popc(me);
            __syncthreads();
            int e_before = eq_seen, e_round = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                e_before += (w < warp) ? s_we[w] : 0;
                e_round  += s_we[w];
            }
            const bool sel = g || (e && (e_before + __popc(me & lt) < eq_budget));
            const unsigned ms = __ballot_sync(0xffffffffu, sel);
            if (lane == 0) s_wg[warp] = __popc(ms);
            __syncthreads();
            int s_before = sel_written, s_round = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                s_before += (w < warp) ? s_wg[w] : 0;
                s_round  += s_wg[w];
            }
            if (sel) u_sm.m.eq_b[s_before + __popc(ms & lt)] = s_cand_b[idx];
            eq_seen += e_round;
            sel_written += s_round;
            __syncthreads();
        }

        // Parallel O(log K) exact merge of disjoint sorted s_gt_b[0..above0) & eq_b[0..need) -> sel_b[0..top_blocks)
        for (int i = tid; i < above0; i += 256) {
            const int32_t x = s_gt_b[i];
            int lo = 0, hi = need;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (u_sm.m.eq_b[mid] < x) lo = mid + 1;
                else hi = mid;
            }
            u_sm.m.sel_b[i + lo] = x;
        }
        for (int j = tid; j < need; j += 256) {
            const int32_t y = u_sm.m.eq_b[j];
            int lo = 0, hi = above0;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_gt_b[mid] < y) lo = mid + 1;
                else hi = mid;
            }
            u_sm.m.sel_b[j + lo] = y;
        }
        __syncthreads();

        // 100% coalesced write of top_blocks * idx_block cells + tail
        const int total_sel = top_blocks * idx_block;
        for (int j = tid; j < total_sel; j += 256) {
            const int r = j / idx_block;
            const int c = j % idx_block;
            out[j] = u_sm.m.sel_b[r] * idx_block + c;
        }
        if (tid < n_tail) out[total_sel + tid] = nv * idx_block + tid;
        if (tid == 0) sel_count[qi] = total_sel + n_tail;
        return;
    }

    // ---- Exact Fallback (cand_cnt > 2048 or top_blocks > 1024): 2 remaining 11/10-bit HBM passes + emit ----
    uint32_t prefix = d0 << 21;
    int above = above0;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int shift = (pass == 0) ? 10 : 0;
        const int nb    = (pass == 0) ? 2048 : 1024;
        const uint32_t bmask   = (uint32_t) (nb - 1);
        const uint32_t hi_mask = (pass == 0) ? (0xffffffffu << 21) : (0xffffffffu << 10);
        for (int i = tid; i < nb; i += 256) u_sm.hist[i] = 0u;
        __syncthreads();
        for (int b = tid; b < nv; b += 256) {
            const uint32_t k = order_key(__ldg(sc + b));
            if ((k & hi_mask) == prefix) atomicAdd(&u_sm.hist[(k >> shift) & bmask], 1u);
        }
        __syncthreads();
        const int ch = nb >> 3;
        const int w_hi = nb - 1 - warp * ch;
        const int w_lo = w_hi - ch + 1;
        int wsum = 0;
        for (int i = w_hi - lane; i >= w_lo; i -= 32) wsum += (int) u_sm.hist[i];
        wsum = q4_warp_sum_i32(wsum);
        if (lane == 0) s_wsum[warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            int cum = above, target_w = 7;
            for (int w = 0; w < 8; ++w) {
                if (cum + s_wsum[w] >= top_blocks) { target_w = w; break; }
                cum += s_wsum[w];
            }
            int d = nb - 1 - target_w * ch;
            const int d_lo = d - ch + 1;
            for (; d > d_lo; --d) {
                if (cum + (int) u_sm.hist[d] >= top_blocks) break;
                cum += (int) u_sm.hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const unsigned lt = (1u << lane) - 1u;
    int eq_seen = 0, written = 0;
    for (int base = 0; base < nv; base += 256) {
        const int b = base + tid;
        const uint32_t k = (b < nv) ? order_key(__ldg(sc + b)) : 0u;
        const bool g = (b < nv) && (k > thr);
        const bool e = (b < nv) && (k == thr);
        const unsigned me = __ballot_sync(0xffffffffu, e);
        if (lane == 0) s_we[warp] = __popc(me);
        __syncthreads();
        int e_before = eq_seen, e_round = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            e_before += (w < warp) ? s_we[w] : 0;
            e_round  += s_we[w];
        }
        const bool sel = g || (e && (e_before + __popc(me & lt) < eq_budget));
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wg[warp] = __popc(ms);
        __syncthreads();
        int s_before = written, s_round = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s_before += (w < warp) ? s_wg[w] : 0;
            s_round  += s_wg[w];
        }
        if (sel) {
            int wpos = (s_before + __popc(ms & lt)) * idx_block;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
        eq_seen += e_round;
        written += s_round;
        __syncthreads();
    }
    if (tid < n_tail) out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// Shale v0.6 512K Decode Bit 1: 15-bit focused-range monotonic bin map for QSA scores.
// Maps IEEE-754 exponents [120..150] ([2^-7, 2^24) = [0.0078, 16.7M)) with 6-bit mantissa precision
// (64 bins/octave = 16x finer than top-11-bit raw key) into bins [1..1984]; bin 0 for < 2^-7, bin 1985 for >= 2^24.
__device__ __forceinline__ uint32_t qsa_p12_bin(uint32_t k) {
    if (k < 0xbc000000u) return 0u;
    if (k >= 0xcb800000u) return 1985u;
    return 1u + ((k - 0xbc000000u) >> 17);
}

template <bool FINE_BIN = false>
__global__ void __launch_bounds__(256)
q4_qsa_topk_p12_kernel(const float* __restrict__ score, int score_stride,
                       Q4QsaTopkRowWs* __restrict__ ws, int S,
                       int top_blocks, int idx_block, long long pos,
                       const long long* __restrict__ at) {
    __shared__ uint32_t sh[2048];
    __shared__ int s_wsum[8];
    __shared__ int s_is_last;

    const int c = blockIdx.x, qi = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int nv = (int) ((p + 1) / idx_block);
    if (nv <= top_blocks) return;

    for (int i = tid; i < 2048; i += 256) sh[i] = 0;
    __syncthreads();

    const int chunk = (nv + S - 1) / S;
    const int b0 = c * chunk;
    const int b1 = min(nv, b0 + chunk);
    const float* sc = score + (size_t) qi * score_stride;

    auto to_bin = [](uint32_t k) -> uint32_t {
        if constexpr (FINE_BIN) return qsa_p12_bin(k);
        else return k >> 21;
    };

    const int mis = (int) ((((uintptr_t) (sc + b0)) & 15u) >> 2);
    const int b_al0 = min(b1, b0 + ((4 - mis) & 3));
    const int b_al1 = b_al0 + ((b1 - b_al0) & ~3);
    for (int b = b0 + tid; b < b_al0; b += 256) atomicAdd(&sh[to_bin(order_key(sc[b]))], 1);
    const float4* sc4 = reinterpret_cast<const float4*>(sc + b_al0);
    const int n4 = (b_al1 - b_al0) >> 2;
    for (int i = tid; i < n4; i += 256) {
        const float4 v = sc4[i];
        q4_warp_hist_add(sh, to_bin(order_key(v.x)), lane);
        q4_warp_hist_add(sh, to_bin(order_key(v.y)), lane);
        q4_warp_hist_add(sh, to_bin(order_key(v.z)), lane);
        q4_warp_hist_add(sh, to_bin(order_key(v.w)), lane);
    }
    for (int b = b_al1 + tid; b < b1; b += 256) atomicAdd(&sh[to_bin(order_key(sc[b]))], 1);
    __syncthreads();

    Q4QsaTopkRowWs& row = ws[qi];
    for (int i = tid; i < 2048; i += 256) {
        const uint32_t v = sh[i];
        if (v) atomicAdd(&row.g_hist[i], v);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&row.done_p12, 1u);
        s_is_last = (prev + 1u == (uint32_t) S) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    // L2-coherent read of g_hist into SMEM & self-zero for next call (zero cudaMemset!)
    for (int i = tid; i < 2048; i += 256) {
        sh[i] = __ldcg(&row.g_hist[i]);
        row.g_hist[i] = 0;
    }
    __syncthreads();

    const int w_hi = 2047 - warp * 256;
    const int w_lo = w_hi - 255;
    int wsum = 0;
    for (int i = w_hi - lane; i >= w_lo; i -= 32) wsum += (int) sh[i];
    wsum = (int) warp_sum((float) wsum);
    if (lane == 0) s_wsum[warp] = wsum;
    __syncthreads();

    if (tid == 0) {
        int cum = 0, target_w = 7;
        for (int w = 0; w < 8; ++w) {
            if (cum + s_wsum[w] >= top_blocks) { target_w = w; break; }
            cum += s_wsum[w];
        }
        int d = 2047 - target_w * 256;
        const int d_lo = d - 255;
        for (; d > d_lo; --d) {
            if (cum + (int) sh[d] >= top_blocks) break;
            cum += (int) sh[d];
        }
        row.d0 = (uint32_t) d;
        row.above0 = (uint32_t) cum;
        row.cand_cnt = sh[d];
        const bool bin_ok = FINE_BIN ? (d >= 1 && d <= 1984) : true;
        row.fast_mode = (bin_ok && sh[d] <= (uint32_t) kQsaTopkCandCap) ? 1u : 0u;
        row.cand_write = 0;
        row.done_p12 = 0;
    }
}

template <bool FINE_BIN = false>
__global__ void __launch_bounds__(256)
q4_qsa_topk_p34_kernel(const float* __restrict__ score, int score_stride,
                       Q4QsaTopkRowWs* __restrict__ ws, int S,
                       int top_blocks, int idx_block, long long pos,
                       const long long* __restrict__ at) {
    __shared__ uint32_t sh[2048];
    __shared__ int s_wsum[8];
    __shared__ uint32_t s_gt0;
    __shared__ uint32_t s_cta_gt[32], s_cta_eq[32];
    __shared__ int s_digit, s_above, s_is_last;

    const int c = blockIdx.x, qi = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int nv = (int) ((p + 1) / idx_block);
    if (nv <= top_blocks) return;

    Q4QsaTopkRowWs& row = ws[qi];
    if (!__ldcg(&row.fast_mode)) return;
    const uint32_t d0 = __ldcg(&row.d0);

    if (tid == 0) s_gt0 = 0;
    __syncthreads();

    const int chunk = (nv + S - 1) / S;
    const int b0 = c * chunk;
    const int b1 = min(nv, b0 + chunk);
    const float* sc = score + (size_t) qi * score_stride;

    int local_gt = 0;
    const int mis = (int) ((((uintptr_t) (sc + b0)) & 15u) >> 2);
    const int b_al0 = min(b1, b0 + ((4 - mis) & 3));
    const int b_al1 = b_al0 + ((b1 - b_al0) & ~3);

    auto handle_k = [&](uint32_t k) {
        const uint32_t bin = FINE_BIN ? qsa_p12_bin(k) : (k >> 21);
        if (bin > d0) ++local_gt;
        const bool is_eq = (bin == d0);
        const unsigned am = __activemask();
        const unsigned m = __ballot_sync(am, is_eq);
        if (m) {
            const int cnt = __popc(m);
            const int first = __ffs(m) - 1;
            uint32_t base = 0;
            if (lane == first) base = atomicAdd(&row.cand_write, (uint32_t) cnt);
            base = __shfl_sync(am, base, first);
            if (is_eq) {
                const uint32_t slot = base + (uint32_t) __popc(m & ((1u << lane) - 1u));
                if (slot < (uint32_t) kQsaTopkCandCap) {
                    row.cand_k[slot] = k;
                    row.cand_c[slot] = (uint16_t) c;
                }
            }
        }
    };
    for (int b = b0 + tid; b < b_al0; b += 256) handle_k(order_key(sc[b]));
    const float4* sc4 = reinterpret_cast<const float4*>(sc + b_al0);
    const int n4 = (b_al1 - b_al0) >> 2;
    for (int i = tid; i < n4; i += 256) {
        const float4 v = sc4[i];
        handle_k(order_key(v.x));
        handle_k(order_key(v.y));
        handle_k(order_key(v.z));
        handle_k(order_key(v.w));
    }
    for (int b = b_al1 + tid; b < b1; b += 256) handle_k(order_key(sc[b]));

    local_gt = (int) warp_sum((float) local_gt);
    if (lane == 0 && local_gt > 0) atomicAdd(&s_gt0, (uint32_t) local_gt);
    __syncthreads();
    if (tid == 0) row.cta_gt0[c] = s_gt0;
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&row.done_p34, 1u);
        s_is_last = (prev + 1u == (uint32_t) S) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    const int n_cand = (int) __ldcg(&row.cand_cnt);
    uint32_t prefix = FINE_BIN ? (0xbc000000u + ((d0 - 1u) << 17)) : (d0 << 21);
    int above = (int) __ldcg(&row.above0);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int shift = FINE_BIN ? ((pass == 0) ? 8 : 0) : ((pass == 0) ? 10 : 0);
        const int nb    = FINE_BIN ? ((pass == 0) ? 512 : 256) : ((pass == 0) ? 2048 : 1024);
        const uint32_t bmask = (uint32_t) (nb - 1);
        for (int i = tid; i < nb; i += 256) sh[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = FINE_BIN
            ? ((pass == 0) ? 0xfffe0000u : 0xffffff00u)
            : ((pass == 0) ? (0xffffffffu << 21) : (0xffffffffu << 10));
        for (int i = tid; i < n_cand; i += 256) {
            const uint32_t k = __ldcg(&row.cand_k[i]);
            if ((k & hi_mask) == prefix) atomicAdd(&sh[(k >> shift) & bmask], 1);
        }
        __syncthreads();
        const int ch = nb >> 3;
        const int w_hi = nb - 1 - warp * ch;
        const int w_lo = w_hi - ch + 1;
        int wsum = 0;
        for (int i = w_hi - lane; i >= w_lo; i -= 32) wsum += (int) sh[i];
        wsum = (int) warp_sum((float) wsum);
        if (lane == 0) s_wsum[warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            int cum = above, target_w = 7;
            for (int w = 0; w < 8; ++w) {
                if (cum + s_wsum[w] >= top_blocks) { target_w = w; break; }
                cum += s_wsum[w];
            }
            int d = nb - 1 - target_w * ch;
            const int d_lo = d - ch + 1;
            for (; d > d_lo; --d) {
                if (cum + (int) sh[d] >= top_blocks) break;
                cum += (int) sh[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const uint32_t eq_budget = (uint32_t) (top_blocks - above);
    if (tid < S) {
        s_cta_gt[tid] = __ldcg(&row.cta_gt0[tid]);
        s_cta_eq[tid] = 0;
    }
    __syncthreads();
    for (int i = tid; i < n_cand; i += 256) {
        const uint32_t k = __ldcg(&row.cand_k[i]);
        if (k > thr) atomicAdd(&s_cta_gt[__ldcg(&row.cand_c[i])], 1u);
        else if (k == thr) atomicAdd(&s_cta_eq[__ldcg(&row.cand_c[i])], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        row.thr = thr;
        row.eq_budget = eq_budget;
        row.done_p34 = 0;
        uint32_t sel_off = 0, eq_off = 0;
        for (int cc = 0; cc < S; ++cc) {
            row.cta_sel_off[cc] = sel_off;
            row.cta_eq_off[cc] = eq_off;
            const uint32_t take_eq = (eq_off < eq_budget) ? min(s_cta_eq[cc], eq_budget - eq_off) : 0u;
            sel_off += s_cta_gt[cc] + take_eq;
            eq_off += s_cta_eq[cc];
        }
    }
}

__global__ void __launch_bounds__(256)
q4_qsa_topk_p5_fast_kernel(const float* __restrict__ score, int score_stride,
                           const Q4QsaTopkRowWs* __restrict__ ws,
                           int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                           int S, int top_blocks, int idx_block, long long pos,
                           const long long* __restrict__ at) {
    __shared__ int s_wg[8], s_we[8];
    const int c = blockIdx.x, qi = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1), nv = n_kv / idx_block, n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (c == 0) {
            if (tid == 0) sel_count[qi] = n_kv;
            for (int j = tid; j < n_kv; j += 256) out[j] = j;
        }
        return;
    }

    const Q4QsaTopkRowWs& row = ws[qi];
    if (!__ldcg(&row.fast_mode)) return;
    if (c == 0) {
        if (tid < n_tail) out[top_blocks * idx_block + tid] = nv * idx_block + tid;
        if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
    }
    int written = (int) __ldcg(&row.cta_sel_off[c]);
    const int my_end = (c + 1 < S) ? (int) __ldcg(&row.cta_sel_off[c + 1]) : top_blocks;
    if (written >= my_end) return;

    const uint32_t thr = __ldcg(&row.thr);
    const int eq_budget = (int) __ldcg(&row.eq_budget);
    int eq_seen = (int) __ldcg(&row.cta_eq_off[c]);

    const int chunk = (nv + S - 1) / S;
    const int b0 = c * chunk;
    const int b1 = min(nv, b0 + chunk);
    const float* sc = score + (size_t) qi * score_stride;
    const unsigned lt = (1u << lane) - 1u;

    for (int base = b0; base < b1; base += 256) {
        const int b = base + tid;
        const uint32_t k = b < b1 ? order_key(sc[b]) : 0u;
        const bool g = b < b1 && k > thr;
        const bool e = b < b1 && k == thr;
        const unsigned me = __ballot_sync(0xffffffffu, e);
        const unsigned mg = __ballot_sync(0xffffffffu, g);
        if (lane == 0) { s_we[warp] = __popc(me); s_wg[warp] = __popc(mg); }
        __syncthreads();
        int any = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) any |= (s_we[w] | s_wg[w]);
        if (!any) { __syncthreads(); continue; }

        int e_before = eq_seen, e_round = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) { e_before += w < warp ? s_we[w] : 0; e_round += s_we[w]; }
        const bool sel = g || (e && e_before + __popc(me & lt) < eq_budget);
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wg[warp] = __popc(ms);
        __syncthreads();
        int s_before = written, s_round = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) { s_before += w < warp ? s_wg[w] : 0; s_round += s_wg[w]; }
        if (sel) {
            int wpos = (s_before + __popc(ms & lt)) * idx_block;
            for (int cc = 0; cc < idx_block; ++cc) out[wpos++] = b * idx_block + cc;
        }
        eq_seen += e_round;
        written += s_round;
        __syncthreads();
    }
}

// Conditional fallback for pathological ties (cand_cnt > 4096): 1-instruction early exit in all normal rounds!
__global__ void __launch_bounds__(256)
q4_qsa_topk_fallback_kernel(const float* __restrict__ score, int score_stride,
                            const Q4QsaTopkRowWs* __restrict__ ws,
                            int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                            int top_blocks, int idx_block, long long pos,
                            const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_digit, s_above;
    __shared__ int s_wg[8], s_we[8];

    const int qi = blockIdx.x;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1), nv = n_kv / idx_block;
    if (nv <= top_blocks || __ldcg(&ws[qi].fast_mode) != 0u) return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;
    const float* sc = score + (size_t) qi * score_stride;
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = tid; b < nv; b += 256) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) { if (cum + hist[d] >= top_blocks) break; cum += hist[d]; }
            s_digit = d; s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const unsigned lt = (1u << lane) - 1u;
    int eq_seen = 0, written = 0;
    for (int base = 0; base < nv; base += 256) {
        const int b = base + tid;
        const uint32_t k = b < nv ? order_key(sc[b]) : 0u;
        const bool g = b < nv && k > thr;
        const bool e = b < nv && k == thr;
        const unsigned me = __ballot_sync(0xffffffffu, e);
        if (lane == 0) s_we[warp] = __popc(me);
        __syncthreads();
        int e_before = eq_seen, e_round = 0;
        for (int w = 0; w < 8; ++w) { e_before += w < warp ? s_we[w] : 0; e_round += s_we[w]; }
        const bool sel = g || (e && e_before + __popc(me & lt) < eq_budget);
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wg[warp] = __popc(ms);
        __syncthreads();
        int s_before = written, s_round = 0;
        for (int w = 0; w < 8; ++w) { s_before += w < warp ? s_wg[w] : 0; s_round += s_wg[w]; }
        if (sel) {
            int wpos = (s_before + __popc(ms & lt)) * idx_block;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
        eq_seen += e_round;
        written += s_round;
        __syncthreads();
    }
    if (tid < n_tail) out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// Wave C1 bit3(8): 16-bit non-negative FP16 Prefill Exact Top-K (10-bit coarse + 5-bit fine = 15-bit exact, uint4 vectorized).
__global__ void __launch_bounds__(256, 2)
q4_qsa_topk_2pass_f16_sm75_kernel(const uint16_t* __restrict__ score, int score_stride,
                                  int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                                  int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    constexpr int kCandCap = 2048;
    constexpr int kTopCap  = 1024;
    __shared__ union {
        uint32_t hist[1024];
        struct {
            int32_t eq_b[kTopCap];
            int32_t sel_b[kTopCap];
        } m;
    } u_sm;
    __shared__ uint16_t s_cand_f[kCandCap];
    __shared__ int32_t  s_cand_b[kCandCap];
    __shared__ int32_t  s_gt_b[kTopCap];
    __shared__ int      s_wsum[8];
    __shared__ int      s_wg[8];
    __shared__ int      s_we[8];
    __shared__ uint32_t s_d0, s_above0, s_cand_cnt;
    __shared__ int      s_digit, s_above;

    const int qi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * (size_t) sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const uint16_t* sc = score + (size_t) qi * (size_t) score_stride;

    // Pass 1: 10-bit coarse histogram (0..1023) via vectorized uint4 (8 uint16 scores/load)
    for (int i = tid; i < 1024; i += 256) u_sm.hist[i] = 0u;
    __syncthreads();

    const int mis = (int) ((((uintptr_t) sc) & 15u) >> 1);
    const int b_al0 = min(nv, (8 - mis) & 7);
    const int b_al1 = b_al0 + ((nv - b_al0) & ~7);
    uint32_t zero_cnt = 0u;
    if (tid < b_al0) {
        const uint16_t r0 = __ldg(sc + tid);
        if (r0 == 0x0000u) ++zero_cnt;
        else if (r0 != 0xFFFFu) atomicAdd(&u_sm.hist[((uint32_t) r0 + 1u) >> 5], 1u);
    }
    const uint4* sc8 = reinterpret_cast<const uint4*>(sc + b_al0);
    const int n8 = (b_al1 - b_al0) >> 3;
    auto hist_u4 = [&](uint4 v) __attribute__((always_inline)) {
        if ((v.x | v.y | v.z | v.w) == 0u) {
            zero_cnt += 8u;
            return;
        }
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t w = words[wi];
            if (w == 0u) {
                zero_cnt += 2u;
            } else {
                const uint16_t lo = (uint16_t) (w & 0xFFFFu);
                const uint16_t hi = (uint16_t) (w >> 16);
                if (lo == 0x0000u) ++zero_cnt;
                else q4_warp_hist_add_f16_bin(u_sm.hist, lo, lane);
                if (hi == 0x0000u) ++zero_cnt;
                else q4_warp_hist_add_f16_bin(u_sm.hist, hi, lane);
            }
        }
    };
    int i8 = tid;
    for (; i8 + 256 < n8; i8 += 512) {
        const uint4 va = __ldg(sc8 + i8);
        const uint4 vb = __ldg(sc8 + i8 + 256);
        hist_u4(va);
        hist_u4(vb);
    }
    for (; i8 < n8; i8 += 256) {
        hist_u4(__ldg(sc8 + i8));
    }
    if (b_al1 + tid < nv) {
        const uint16_t rt = __ldg(sc + b_al1 + tid);
        if (rt == 0x0000u) ++zero_cnt;
        else if (rt != 0xFFFFu) atomicAdd(&u_sm.hist[((uint32_t) rt + 1u) >> 5], 1u);
    }
    {
        const int w_zero = q4_warp_sum_i32((int) zero_cnt);
        if (lane == 0 && w_zero > 0) atomicAdd(&u_sm.hist[0], (uint32_t) w_zero);
    }
    __syncthreads();

    {
        const int w_hi = 1023 - warp * 128;
        const int w_lo = w_hi - 127;
        int wsum = 0;
        for (int i = w_hi - lane; i >= w_lo; i -= 32) wsum += (int) u_sm.hist[i];
        wsum = q4_warp_sum_i32(wsum);
        if (lane == 0) s_wsum[warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            int cum = 0, target_w = 7;
            for (int w = 0; w < 8; ++w) {
                if (cum + s_wsum[w] >= top_blocks) { target_w = w; break; }
                cum += s_wsum[w];
            }
            int d = 1023 - target_w * 128;
            const int d_lo = d - 127;
            for (; d > d_lo; --d) {
                if (cum + (int) u_sm.hist[d] >= top_blocks) break;
                cum += (int) u_sm.hist[d];
            }
            s_d0 = (uint32_t) d;
            s_above0 = (uint32_t) cum;
            s_cand_cnt = u_sm.hist[d];
        }
        __syncthreads();
    }

    const uint32_t d0 = s_d0;
    const int above0 = (int) s_above0;
    const int cand_cnt = (int) s_cand_cnt;

    if (top_blocks <= kTopCap && cand_cnt <= kCandCap) {
        int gt_written = 0;
        int eq_written = 0;
        if (b_al0 > 0) {
            if (tid == 0) {
                for (int b = 0; b < b_al0; ++b) {
                    const uint32_t k = order_key_f16(__ldg(sc + b));
                    const uint32_t bin = k >> 5;
                    if (bin > d0) s_gt_b[gt_written++] = b;
                    else if (bin == d0) { s_cand_f[eq_written] = (uint16_t) (k & 31u); s_cand_b[eq_written] = b; ++eq_written; }
                }
                s_wg[0] = gt_written;
                s_we[0] = eq_written;
            }
            __syncthreads();
            gt_written = s_wg[0];
            eq_written = s_we[0];
            __syncthreads();
        }

        for (int base8 = 0; base8 < n8; base8 += 256) {
            const int i = base8 + tid;
            uint16_t raw[8] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
            int my_gt = 0, my_eq = 0;
            const int b_base = b_al0 + (i << 3);
            if (i < n8) {
                const uint4 v = __ldg(sc8 + i);
                if (d0 == 0u || (v.x | v.y | v.z | v.w) != 0u) {
                    raw[0] = (uint16_t) (v.x & 0xFFFFu); raw[1] = (uint16_t) (v.x >> 16);
                    raw[2] = (uint16_t) (v.y & 0xFFFFu); raw[3] = (uint16_t) (v.y >> 16);
                    raw[4] = (uint16_t) (v.z & 0xFFFFu); raw[5] = (uint16_t) (v.z >> 16);
                    raw[6] = (uint16_t) (v.w & 0xFFFFu); raw[7] = (uint16_t) (v.w >> 16);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t bin = order_key_f16(raw[j]) >> 5;
                        my_gt += (bin > d0);
                        my_eq += (bin == d0);
                    }
                }
            }
            if (__syncthreads_or((my_gt | my_eq) != 0) == 0) continue;

            const int inc_gt = q4_warp_scan_inc_i32(my_gt, lane);
            const int inc_eq = q4_warp_scan_inc_i32(my_eq, lane);
            if (lane == 31) {
                s_wg[warp] = inc_gt;
                s_we[warp] = inc_eq;
            }
            __syncthreads();
            int g_before = gt_written, g_round = 0;
            int e_before = eq_written, e_round = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                g_before += (w < warp) ? s_wg[w] : 0;
                g_round  += s_wg[w];
                e_before += (w < warp) ? s_we[w] : 0;
                e_round  += s_we[w];
            }
            if (my_gt > 0) {
                int gp = g_before + (inc_gt - my_gt);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((order_key_f16(raw[j]) >> 5) > d0) s_gt_b[gp++] = b_base + j;
                }
            }
            if (my_eq > 0) {
                int ep = e_before + (inc_eq - my_eq);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t k = order_key_f16(raw[j]);
                    if ((k >> 5) == d0) {
                        s_cand_f[ep] = (uint16_t) (k & 31u);
                        s_cand_b[ep] = b_base + j;
                        ++ep;
                    }
                }
            }
            gt_written += g_round;
            eq_written += e_round;
            __syncthreads();
        }

        if (b_al1 < nv) {
            if (tid == 0) {
                for (int b = b_al1; b < nv; ++b) {
                    const uint32_t k = order_key_f16(__ldg(sc + b));
                    const uint32_t bin = k >> 5;
                    if (bin > d0) s_gt_b[gt_written++] = b;
                    else if (bin == d0) { s_cand_f[eq_written] = (uint16_t) (k & 31u); s_cand_b[eq_written] = b; ++eq_written; }
                }
            }
            __syncthreads();
        }

        // Phase 3: Single 32-bin SMEM refine over low 5 bits (0..31) — zero HBM reads!
        if (tid < 32) u_sm.hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < cand_cnt; i += 256) {
            atomicAdd(&u_sm.hist[s_cand_f[i]], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above0, d = 31;
            for (; d > 0; --d) {
                if (cum + (int) u_sm.hist[d] >= top_blocks) break;
                cum += (int) u_sm.hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();

        const uint32_t thr_f = (uint32_t) s_digit;
        const int eq_budget = top_blocks - s_above;
        const int need = top_blocks - above0;
        const unsigned lt = (1u << lane) - 1u;
        int eq_seen = 0, sel_written = 0;
        for (int base = 0; base < cand_cnt; base += 256) {
            const int idx = base + tid;
            const uint32_t f = (idx < cand_cnt) ? (uint32_t) s_cand_f[idx] : 0u;
            const bool g = (idx < cand_cnt) && (f > thr_f);
            const bool e = (idx < cand_cnt) && (f == thr_f);
            const unsigned me = __ballot_sync(0xffffffffu, e);
            if (lane == 0) s_we[warp] = __popc(me);
            __syncthreads();
            int e_before = eq_seen, e_round = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                e_before += (w < warp) ? s_we[w] : 0;
                e_round  += s_we[w];
            }
            const bool sel = g || (e && (e_before + __popc(me & lt) < eq_budget));
            const unsigned ms = __ballot_sync(0xffffffffu, sel);
            if (lane == 0) s_wg[warp] = __popc(ms);
            __syncthreads();
            int s_before = sel_written, s_round = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                s_before += (w < warp) ? s_wg[w] : 0;
                s_round  += s_wg[w];
            }
            if (sel) u_sm.m.eq_b[s_before + __popc(ms & lt)] = s_cand_b[idx];
            eq_seen += e_round;
            sel_written += s_round;
            __syncthreads();
        }

        for (int i = tid; i < above0; i += 256) {
            const int32_t x = s_gt_b[i];
            int lo = 0, hi = need;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (u_sm.m.eq_b[mid] < x) lo = mid + 1;
                else hi = mid;
            }
            u_sm.m.sel_b[i + lo] = x;
        }
        for (int j = tid; j < need; j += 256) {
            const int32_t y = u_sm.m.eq_b[j];
            int lo = 0, hi = above0;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_gt_b[mid] < y) lo = mid + 1;
                else hi = mid;
            }
            u_sm.m.sel_b[j + lo] = y;
        }
        __syncthreads();

        const int total_sel = top_blocks * idx_block;
        for (int j = tid; j < total_sel; j += 256) {
            const int r = j / idx_block;
            const int c = j % idx_block;
            out[j] = u_sm.m.sel_b[r] * idx_block + c;
        }
        if (tid < n_tail) out[total_sel + tid] = nv * idx_block + tid;
        if (tid == 0) sel_count[qi] = total_sel + n_tail;
        return;
    }

    // Fallback (cand_cnt > 2048 or top_blocks > 1024): 1x 32-bin uint4 HBM pass + 1x uint4 emit pass (0-ULP exact).
    if (tid < 32) u_sm.hist[tid] = 0u;
    __syncthreads();
    uint32_t fb_zero = 0u;
    if (tid < b_al0) {
        const uint16_t r0 = __ldg(sc + tid);
        if (r0 == 0x0000u) ++fb_zero;
        else if (r0 != 0xFFFFu) {
            const uint32_t k = (uint32_t) r0 + 1u;
            if ((k >> 5) == d0) atomicAdd(&u_sm.hist[k & 31u], 1u);
        }
    }
    for (int i = tid; i < n8; i += 256) {
        const uint4 v = __ldg(sc8 + i);
        const uint16_t r_arr[8] = {
            (uint16_t) (v.x & 0xFFFFu), (uint16_t) (v.x >> 16),
            (uint16_t) (v.y & 0xFFFFu), (uint16_t) (v.y >> 16),
            (uint16_t) (v.z & 0xFFFFu), (uint16_t) (v.z >> 16),
            (uint16_t) (v.w & 0xFFFFu), (uint16_t) (v.w >> 16)
        };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t rj = r_arr[j];
            if (rj == 0x0000u) {
                ++fb_zero;
            } else if (rj != 0xFFFFu) {
                const uint32_t k = (uint32_t) rj + 1u;
                if ((k >> 5) == d0) q4_warp_hist_add(u_sm.hist, k & 31u, lane);
            }
        }
    }
    if (b_al1 + tid < nv) {
        const uint16_t rt = __ldg(sc + b_al1 + tid);
        if (rt == 0x0000u) ++fb_zero;
        else if (rt != 0xFFFFu) {
            const uint32_t k = (uint32_t) rt + 1u;
            if ((k >> 5) == d0) atomicAdd(&u_sm.hist[k & 31u], 1u);
        }
    }
    {
        const int wz = q4_warp_sum_i32((int) fb_zero);
        if (lane == 0 && wz > 0 && d0 == 0u) atomicAdd(&u_sm.hist[1], (uint32_t) wz);
    }
    __syncthreads();
    if (tid == 0) {
        int cum = above0, d = 31;
        for (; d > 0; --d) {
            if (cum + (int) u_sm.hist[d] >= top_blocks) break;
            cum += (int) u_sm.hist[d];
        }
        s_digit = d;
        s_above = cum;
    }
    __syncthreads();

    const uint32_t thr = (d0 << 5) | (uint32_t) s_digit;
    const int eq_budget = top_blocks - s_above;
    const unsigned lt = (1u << lane) - 1u;
    int eq_seen = 0, written = 0;
    for (int base = 0; base < nv; base += 256) {
        const int b = base + tid;
        const uint32_t k = (b < nv) ? order_key_f16(__ldg(sc + b)) : 0u;
        const bool g = (b < nv) && (k > thr);
        const bool e = (b < nv) && (k == thr);
        const unsigned me = __ballot_sync(0xffffffffu, e);
        if (lane == 0) s_we[warp] = __popc(me);
        __syncthreads();
        int e_before = eq_seen, e_round = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            e_before += (w < warp) ? s_we[w] : 0;
            e_round  += s_we[w];
        }
        const bool sel = g || (e && (e_before + __popc(me & lt) < eq_budget));
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wg[warp] = __popc(ms);
        __syncthreads();
        int s_before = written, s_round = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s_before += (w < warp) ? s_wg[w] : 0;
            s_round  += s_wg[w];
        }
        if (sel) {
            int wpos = (s_before + __popc(ms & lt)) * idx_block;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
        eq_seen += e_round;
        written += s_round;
        __syncthreads();
    }
    if (tid < n_tail) out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// Wave C1 bit3(8): 3-kernel uint4-vectorized 16-bit Decode Top-K (zero cand_cnt limit, zero fallback launch, STACK:0).
__global__ void __launch_bounds__(256)
q4_qsa_topk_f16_p1_kernel(const uint16_t* __restrict__ score, int score_stride,
                          Q4QsaTopkRowWs* __restrict__ ws, int S,
                          int top_blocks, int idx_block, long long pos,
                          const long long* __restrict__ at) {
    __shared__ uint32_t sh[1024];
    __shared__ int s_wsum[8];
    __shared__ int s_is_last;

    const int c = blockIdx.x, qi = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int nv = (int) ((p + 1) / idx_block);
    if (nv <= top_blocks) return;

    for (int i = tid; i < 1024; i += 256) sh[i] = 0u;
    __syncthreads();

    const int chunk = (((nv + S - 1) / S) + 7) & ~7;
    const int b0 = min(nv, c * chunk);
    const int b1 = min(nv, b0 + chunk);
    const uint16_t* sc = score + (size_t) qi * (size_t) score_stride;

    if (b0 < b1) {
        const int mis = (int) ((((uintptr_t) (sc + b0)) & 15u) >> 1);
        const int b_al0 = min(b1, b0 + ((8 - mis) & 7));
        const int b_al1 = b_al0 + ((b1 - b_al0) & ~7);
        for (int b = b0 + tid; b < b_al0; b += 256) atomicAdd(&sh[order_key_f16(__ldg(sc + b)) >> 5], 1u);
        const uint4* sc8 = reinterpret_cast<const uint4*>(sc + b_al0);
        const int n8 = (b_al1 - b_al0) >> 3;
        for (int i = tid; i < n8; i += 256) {
            const uint4 v = __ldg(sc8 + i);
            q4_warp_hist_add(sh, order_key_f16((uint16_t) (v.x & 0xFFFFu)) >> 5, lane);
            q4_warp_hist_add(sh, order_key_f16((uint16_t) (v.x >> 16))      >> 5, lane);
            q4_warp_hist_add(sh, order_key_f16((uint16_t) (v.y & 0xFFFFu)) >> 5, lane);
            q4_warp_hist_add(sh, order_key_f16((uint16_t) (v.y >> 16))      >> 5, lane);
            q4_warp_hist_add(sh, order_key_f16((uint16_t) (v.z & 0xFFFFu)) >> 5, lane);
            q4_warp_hist_add(sh, order_key_f16((uint16_t) (v.z >> 16))      >> 5, lane);
            q4_warp_hist_add(sh, order_key_f16((uint16_t) (v.w & 0xFFFFu)) >> 5, lane);
            q4_warp_hist_add(sh, order_key_f16((uint16_t) (v.w >> 16))      >> 5, lane);
        }
        for (int b = b_al1 + tid; b < b1; b += 256) atomicAdd(&sh[order_key_f16(__ldg(sc + b)) >> 5], 1u);
    }
    __syncthreads();

    Q4QsaTopkRowWs& row = ws[qi];
    for (int i = tid; i < 1024; i += 256) {
        const uint32_t v = sh[i];
        if (v) atomicAdd(&row.g_hist[i], v);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&row.done_p12, 1u);
        s_is_last = (prev + 1u == (uint32_t) S) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    for (int i = tid; i < 1024; i += 256) {
        sh[i] = __ldcg(&row.g_hist[i]);
        row.g_hist[i] = 0u;
    }
    __syncthreads();

    const int w_hi = 1023 - warp * 128;
    const int w_lo = w_hi - 127;
    int wsum = 0;
    for (int i = w_hi - lane; i >= w_lo; i -= 32) wsum += (int) sh[i];
    wsum = q4_warp_sum_i32(wsum);
    if (lane == 0) s_wsum[warp] = wsum;
    __syncthreads();

    if (tid == 0) {
        int cum = 0, target_w = 7;
        for (int w = 0; w < 8; ++w) {
            if (cum + s_wsum[w] >= top_blocks) { target_w = w; break; }
            cum += s_wsum[w];
        }
        int d = 1023 - target_w * 128;
        const int d_lo = d - 127;
        for (; d > d_lo; --d) {
            if (cum + (int) sh[d] >= top_blocks) break;
            cum += (int) sh[d];
        }
        row.d0 = (uint32_t) d;
        row.above0 = (uint32_t) cum;
        row.fast_mode = 1u;
        row.done_p12 = 0u;
    }
}

__global__ void __launch_bounds__(256)
q4_qsa_topk_f16_p2_kernel(const uint16_t* __restrict__ score, int score_stride,
                          Q4QsaTopkRowWs* __restrict__ ws, int S,
                          int top_blocks, int idx_block, long long pos,
                          const long long* __restrict__ at) {
    __shared__ uint32_t sh_fine[32];
    __shared__ uint32_t s_gt0;
    __shared__ int s_is_last;

    const int c = blockIdx.x, qi = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int nv = (int) ((p + 1) / idx_block);
    if (nv <= top_blocks) return;

    Q4QsaTopkRowWs& row = ws[qi];
    const uint32_t d0 = __ldcg(&row.d0);

    if (tid < 32) sh_fine[tid] = 0u;
    if (tid == 0) s_gt0 = 0u;
    __syncthreads();

    const int chunk = (((nv + S - 1) / S) + 7) & ~7;
    const int b0 = min(nv, c * chunk);
    const int b1 = min(nv, b0 + chunk);
    const uint16_t* sc = score + (size_t) qi * (size_t) score_stride;

    int local_gt = 0;
    auto tally = [&](uint16_t raw) {
        const uint32_t k = order_key_f16(raw);
        const uint32_t bin = k >> 5;
        if (bin > d0) ++local_gt;
        else if (bin == d0) atomicAdd(&sh_fine[k & 31u], 1u);
    };

    if (b0 < b1) {
        const int mis = (int) ((((uintptr_t) (sc + b0)) & 15u) >> 1);
        const int b_al0 = min(b1, b0 + ((8 - mis) & 7));
        const int b_al1 = b_al0 + ((b1 - b_al0) & ~7);
        for (int b = b0 + tid; b < b_al0; b += 256) tally(__ldg(sc + b));
        const uint4* sc8 = reinterpret_cast<const uint4*>(sc + b_al0);
        const int n8 = (b_al1 - b_al0) >> 3;
        for (int i = tid; i < n8; i += 256) {
            const uint4 v = __ldg(sc8 + i);
            tally((uint16_t) (v.x & 0xFFFFu)); tally((uint16_t) (v.x >> 16));
            tally((uint16_t) (v.y & 0xFFFFu)); tally((uint16_t) (v.y >> 16));
            tally((uint16_t) (v.z & 0xFFFFu)); tally((uint16_t) (v.z >> 16));
            tally((uint16_t) (v.w & 0xFFFFu)); tally((uint16_t) (v.w >> 16));
        }
        for (int b = b_al1 + tid; b < b1; b += 256) tally(__ldg(sc + b));
    }

    local_gt = q4_warp_sum_i32(local_gt);
    if (lane == 0 && local_gt > 0) atomicAdd(&s_gt0, (uint32_t) local_gt);
    __syncthreads();

    if (tid == 0) row.cta_gt0[c] = s_gt0;
    if (tid < 32) row.cta_fine[c][tid] = sh_fine[tid];
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&row.done_p34, 1u);
        s_is_last = (prev + 1u == (uint32_t) S) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Warp 0 reduces 32 fine buckets across S <= 32 CTAs in registers (handles arbitrary tie counts!).
    if (warp == 0) {
        uint32_t my_cnt = 0u;
        for (int cc = 0; cc < S; ++cc) my_cnt += __ldcg(&row.cta_fine[cc][lane]);
        uint32_t suf = my_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t u = __shfl_down_sync(0xffffffffu, suf, off);
            if (lane + off < 32) suf += u;
        }
        const uint32_t above0 = __ldcg(&row.above0);
        const uint32_t strict_above = above0 + (suf - my_cnt);
        const bool is_pivot = (strict_above < (uint32_t) top_blocks) &&
                              ((strict_above + my_cnt >= (uint32_t) top_blocks) || (lane == 0));
        const unsigned pmask = __ballot_sync(0xffffffffu, is_pivot);
        const int d_fine = pmask ? (31 - __clz(pmask)) : 0;
        const uint32_t final_above = __shfl_sync(0xffffffffu, strict_above, d_fine);
        const uint32_t thr = (d0 << 5) | (uint32_t) d_fine;
        const uint32_t eq_budget = (uint32_t) top_blocks - final_above;

        uint32_t c_gt = 0u, c_eq = 0u;
        if (lane < S) {
            c_gt = __ldcg(&row.cta_gt0[lane]);
            for (int d = d_fine + 1; d < 32; ++d) c_gt += __ldcg(&row.cta_fine[lane][d]);
            c_eq = __ldcg(&row.cta_fine[lane][d_fine]);
        }
        uint32_t inc_eq = c_eq;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t u = __shfl_up_sync(0xffffffffu, inc_eq, off);
            if (lane >= off) inc_eq += u;
        }
        const uint32_t eq_off = inc_eq - c_eq;
        const uint32_t take_eq = (eq_off < eq_budget) ? min(c_eq, eq_budget - eq_off) : 0u;
        const uint32_t c_sel = c_gt + take_eq;
        uint32_t inc_sel = c_sel;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t u = __shfl_up_sync(0xffffffffu, inc_sel, off);
            if (lane >= off) inc_sel += u;
        }
        if (lane < S) {
            row.cta_sel_off[lane] = inc_sel - c_sel;
            row.cta_eq_off[lane] = eq_off;
        }
        if (lane == 0) {
            row.thr = thr;
            row.eq_budget = eq_budget;
            row.done_p34 = 0u;
        }
    }
}

__global__ void __launch_bounds__(256)
q4_qsa_topk_f16_p3_kernel(const uint16_t* __restrict__ score, int score_stride,
                          const Q4QsaTopkRowWs* __restrict__ ws,
                          int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                          int S, int top_blocks, int idx_block, long long pos,
                          const long long* __restrict__ at) {
    __shared__ int s_wg[8], s_we[8];
    const int c = blockIdx.x, qi = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1), nv = n_kv / idx_block, n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * (size_t) sel_cap;

    if (nv <= top_blocks) {
        if (c == 0) {
            if (tid == 0) sel_count[qi] = n_kv;
            for (int j = tid; j < n_kv; j += 256) out[j] = j;
        }
        return;
    }

    const Q4QsaTopkRowWs& row = ws[qi];
    if (c == 0) {
        if (tid < n_tail) out[top_blocks * idx_block + tid] = nv * idx_block + tid;
        if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
    }
    int written = (int) __ldcg(&row.cta_sel_off[c]);
    const int my_end = (c + 1 < S) ? (int) __ldcg(&row.cta_sel_off[c + 1]) : top_blocks;
    if (written >= my_end) return;

    const uint32_t thr = __ldcg(&row.thr);
    const int eq_budget = (int) __ldcg(&row.eq_budget);
    int eq_seen = (int) __ldcg(&row.cta_eq_off[c]);

    const int chunk = (((nv + S - 1) / S) + 7) & ~7;
    const int b0 = min(nv, c * chunk);
    const int b1 = min(nv, b0 + chunk);
    const uint16_t* sc = score + (size_t) qi * (size_t) score_stride;
    const bool aligned16 = ((((uintptr_t) (sc + b0)) & 15u) == 0u);

    for (int base = b0; base < b1; base += 2048) {
        const int b_t0 = base + (tid << 3);
        uint16_t raw[8] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
        int my_eq = 0, my_gt = 0;
        if (aligned16 && b_t0 + 8 <= b1) {
            const uint4 v = *reinterpret_cast<const uint4*>(sc + b_t0);
            raw[0] = (uint16_t) (v.x & 0xFFFFu); raw[1] = (uint16_t) (v.x >> 16);
            raw[2] = (uint16_t) (v.y & 0xFFFFu); raw[3] = (uint16_t) (v.y >> 16);
            raw[4] = (uint16_t) (v.z & 0xFFFFu); raw[5] = (uint16_t) (v.z >> 16);
            raw[6] = (uint16_t) (v.w & 0xFFFFu); raw[7] = (uint16_t) (v.w >> 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t k = order_key_f16(raw[j]);
                my_gt += (k > thr);
                my_eq += (k == thr);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (b_t0 + j < b1) {
                    raw[j] = __ldg(sc + b_t0 + j);
                    const uint32_t k = order_key_f16(raw[j]);
                    my_gt += (k > thr);
                    my_eq += (k == thr);
                }
            }
        }

        const int inc_eq = q4_warp_scan_inc_i32(my_eq, lane);
        if (lane == 31) s_we[warp] = inc_eq;
        __syncthreads();
        int e_before = eq_seen, e_round = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            e_before += (w < warp) ? s_we[w] : 0;
            e_round  += s_we[w];
        }
        int eq_cur = e_before + (inc_eq - my_eq);
        unsigned sel_mask = 0u;
        int my_sel = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (b_t0 + j < b1) {
                const uint32_t k = order_key_f16(raw[j]);
                bool take = false;
                if (k > thr) take = true;
                else if (k == thr) {
                    if (eq_cur < eq_budget) take = true;
                    ++eq_cur;
                }
                if (take) {
                    sel_mask |= (1u << j);
                    ++my_sel;
                }
            }
        }
        const int inc_sel = q4_warp_scan_inc_i32(my_sel, lane);
        if (lane == 31) s_wg[warp] = inc_sel;
        __syncthreads();
        int s_before = written, s_round = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s_before += (w < warp) ? s_wg[w] : 0;
            s_round  += s_wg[w];
        }
        if (sel_mask) {
            int wpos = (s_before + (inc_sel - my_sel)) * idx_block;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if ((sel_mask >> j) & 1u) {
                    const int b = b_t0 + j;
                    for (int cc = 0; cc < idx_block; ++cc) out[wpos++] = b * idx_block + cc;
                }
            }
        }
        eq_seen += e_round;
        written += s_round;
        __syncthreads();
        if (written >= my_end) break;
    }
}
#endif

// Sparse GQA KV loaders (FP16 or Q8_0, with optional hybrid VRAM-ring + UVA-host selection).
template <bool IS_Q8, bool HYBRID_UVA = false>
__device__ __forceinline__ void load_k8(const uint16_t* keys, Kvq8 kq8, size_t row, int kvh, int n_kv,
                                        int dim, int d0, float* out8, int hot_lo = 0, int ring_mask = 0) {
    if constexpr (IS_Q8) {
        size_t eff_row = row;
        size_t cs, ss;
        const int8_t* codes;
        const uint16_t* scales;
        if constexpr (HYBRID_UVA) {
            const int r_i = (int) row;
            if (r_i & 0x40000000) {
                eff_row = (size_t) (r_i & 0x3fffffff);
                cs = kq8.h_rs ? kq8.h_rs : (size_t) n_kv * dim;
                ss = kq8.h_ss ? kq8.h_ss : (cs >> 5);
                codes = kq8.c_codes;
                scales = kq8.c_scales;
            } else if (r_i >= hot_lo) {
                eff_row = (size_t) (r_i & ring_mask);
                cs = kq8.rs ? kq8.rs : (size_t) n_kv * dim;
                ss = kq8.ss ? kq8.ss : (cs >> 5);
                codes = kq8.codes;
                scales = kq8.scales;
            } else {
                cs = kq8.h_rs ? kq8.h_rs : (size_t) n_kv * dim;
                ss = kq8.h_ss ? kq8.h_ss : (cs >> 5);
                codes = kq8.h_codes;
                scales = kq8.h_scales;
            }
        } else {
            cs = kq8.rs ? kq8.rs : (size_t) n_kv * dim;
            ss = kq8.ss ? kq8.ss : (cs >> 5);
            codes = kq8.codes;
            scales = kq8.scales;
        }
        const int8_t* cp = codes + eff_row * cs + (size_t) kvh * dim + d0;
        const float sc = __half2float(__ushort_as_half(scales[eff_row * ss + (size_t) kvh * (dim >> 5) + (d0 >> 5)]));
        const uint2 raw = *reinterpret_cast<const uint2*>(cp);
        const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = float(b[j]) * sc;
    } else {
        const uint16_t* kp = keys + row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d0;
        const uint4 raw = *reinterpret_cast<const uint4*>(kp);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out8[2 * j] = f.x;
            out8[2 * j + 1] = f.y;
        }
    }
}

template <bool IS_Q8, bool HYBRID_UVA = false>
__device__ __forceinline__ float load_v1(const uint16_t* vals, Kvq8 vq8, size_t row, int kvh, int n_kv,
                                         int dim, int d, int hot_lo = 0, int ring_mask = 0) {
    if constexpr (IS_Q8) {
        size_t eff_row = row;
        size_t cs, ss;
        const int8_t* codes;
        const uint16_t* scales;
        if constexpr (HYBRID_UVA) {
            const int r_i = (int) row;
            if (r_i & 0x40000000) {
                eff_row = (size_t) (r_i & 0x3fffffff);
                cs = vq8.h_rs ? vq8.h_rs : (size_t) n_kv * dim;
                ss = vq8.h_ss ? vq8.h_ss : (cs >> 5);
                codes = vq8.c_codes;
                scales = vq8.c_scales;
            } else if (r_i >= hot_lo) {
                eff_row = (size_t) (r_i & ring_mask);
                cs = vq8.rs ? vq8.rs : (size_t) n_kv * dim;
                ss = vq8.ss ? vq8.ss : (cs >> 5);
                codes = vq8.codes;
                scales = vq8.scales;
            } else {
                cs = vq8.h_rs ? vq8.h_rs : (size_t) n_kv * dim;
                ss = vq8.h_ss ? vq8.h_ss : (cs >> 5);
                codes = vq8.h_codes;
                scales = vq8.h_scales;
            }
        } else {
            cs = vq8.rs ? vq8.rs : (size_t) n_kv * dim;
            ss = vq8.ss ? vq8.ss : (cs >> 5);
            codes = vq8.codes;
            scales = vq8.scales;
        }
        const int8_t code = codes[eff_row * cs + (size_t) kvh * dim + d];
        const float sc = __half2float(__ushort_as_half(scales[eff_row * ss + (size_t) kvh * (dim >> 5) + (d >> 5)]));
        return float(code) * sc;
    } else {
        return __half2float(__ushort_as_half(vals[row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d]));
    }
}

// Split-K chunked sparse GQA decode kernel: grid = (n_chunks, n_kv, rows), block = 256.
template <bool IS_Q8, int G_MAX, bool HYBRID_UVA = false>
__global__ void __launch_bounds__(256)
q4_qsa_attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                           int n_chunks, int dim, int n_head, int n_kv, float scale, int ring,
                           long long pos = 0, const long long* __restrict__ at = nullptr, int hot_margin = 16) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    int hot_lo = 0;
    const int ring_mask = ring > 0 ? (ring - 1) : 0;
    if constexpr (HYBRID_UVA) {
        const long long cur_pos = at ? *at : pos;
        const long long lo = cur_pos + (long long) hot_margin - (long long) ring;
        hot_lo = (lo > 0) ? (int) lo : 0;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < kQsaChunk) {
        int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
        if constexpr (!HYBRID_UVA) {
            if (cell >= 0 && ring > 0) cell %= ring;
        }
        scell[tid] = cell;
    }
    __syncthreads();

    // Phase 1: scores (8 warps across cells; 32 lanes read 8 consecutive dims = 256 dims coalesced).
    for (int c = warp; c < n_here; c += 8) {
        const size_t row = (size_t) scell[c];
        float dot[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
        for (int d0 = lane * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8<IS_Q8, HYBRID_UVA>(keys, kq8, row, kvh, n_kv, dim, d0, k8, hot_lo, ring_mask);
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) {
                if (h < G) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
        }
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) {
            if (h < G) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
    }
    __syncthreads();

    // Phase 2: chunk softmax (1 warp per query head), writing transposed spt[c][h] for float4 broadcast in Phase 3.
    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + (size_t) h * n_chunks] = m;
            part_l[ml_base + (size_t) h * n_chunks] = l;
        }
    }
    __syncthreads();

    // Phase 3: weighted V sum (1 thread per output dim d, float4 broadcast of probabilities across heads).
    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const float v = load_v1<IS_Q8, HYBRID_UVA>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid, hot_lo, ring_mask);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
#pragma unroll
                for (int h = 0; h < G_MAX; ++h) if (h < G) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) {
            if (h < G) {
                const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
                part_acc[slot * dim + tid] = acc[h];
            }
        }
    }
}

// Merge partial chunks: grid = (n_head, rows), block = 256.
__global__ void __launch_bounds__(256)
q4_qsa_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                    const float* __restrict__ part_l, float* __restrict__ out,
                    int n_chunks, int dim, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const size_t base = ((size_t) qi * n_head + h) * n_chunks;

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + k];
        if (lk > 0.0f) {
            const float alpha = expf(part_m[base + k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + k) * dim + d], alpha, acc);
        }
    }
    out[((size_t) qi * n_head + h) * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Single-pass batched sparse GQA kernel for prefill (rows > 16): grid = (n_kv, rows), block = 256.
// G8: exactly eight query heads a KV head (Qwen4), the instance with the register path below.
template <bool IS_Q8, int G_MAX, bool G8 = false, bool HYBRID_UVA = false>
__global__ void __launch_bounds__(256)
q4_qsa_attend_batch_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ out, int dim, int n_head, int n_kv, float scale, int ring,
                           long long pos = 0, const long long* __restrict__ at = nullptr, int hot_margin = 16) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];  // the chunk's weights by key, for float4 reads in the V sum
    __shared__ int scell[kQsaChunk];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];
    int hot_lo = 0;
    const int ring_mask = ring > 0 ? (ring - 1) : 0;
    if constexpr (HYBRID_UVA) {
        const long long cur_pos = at ? *at : pos;
        const long long lo = cur_pos + (long long) hot_margin - (long long) ring;
        hot_lo = (lo > 0) ? (int) lo : 0;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    // Eight query heads a KV head (Qwen4): each lane keeps its eight dimensions of the eight queries in registers
    // instead of reading them from shared memory for every key, and the eight dot products are summed across the warp
    // in one transposed reduction (9 shuffles instead of 40). The pairs added are the ones warp_sum() adds (xor 16, 8,
    // 4, 2, 1), so every score has the same bits.
    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    constexpr bool g8 = G8;
    float qr[8][8];
    if constexpr (g8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if constexpr (!HYBRID_UVA) {
                if (cell >= 0 && ring > 0) cell %= ring;
            }
            scell[tid] = cell;
        }
        __syncthreads();

        if constexpr (g8) {
            for (int c = warp; c < n_here; c += 8) {
                const size_t row = (size_t) scell[c];
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8<IS_Q8, HYBRID_UVA>(keys, kq8, row, kvh, n_kv, dim, d0, k8, hot_lo, ring_mask);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else
        for (int c = warp; c < n_here; c += 8) {
            const size_t row = (size_t) scell[c];
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<IS_Q8, HYBRID_UVA>(keys, kq8, row, kvh, n_kv, dim, d0, k8, hot_lo, ring_mask);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float w0 = (lane < n_here) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) if (h < G) acc[h] *= s_alpha[h];
            if constexpr (g8) {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8, HYBRID_UVA>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid, hot_lo, ring_mask);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8, HYBRID_UVA>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid, hot_lo, ring_mask);
#pragma unroll
                    for (int h = 0; h < G_MAX; ++h) if (h < G) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) {
            if (h < G) {
                const float l = s_l[h];
                o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
            }
        }
    }
}

// ---- P3 QSA-PA: q8_0 (int8 codes [cell][kvh][dim], fp16 scale per 32) -> per-kvh contiguous FP16 pool [cell][kvh][dim] --------
// Only cells [0, ncells). Coalesced by dim; register-light (spill-free). page_size=1 identity layout consumed by qsa_prompt_attn_batch.
__global__ void q4_qsa_pa_dequant_kernel(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                         uint16_t* __restrict__ pool, int n_kv, int dim, int ncells) {
    const int g = dim >> 5;                       // scale groups per row (dim/32)
    const size_t cs = (size_t) n_kv * dim;
    const size_t ss = (size_t) n_kv * g;
    const size_t total = (size_t) ncells * cs;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int d = (int) (i % (size_t) dim);
        const size_t r = i / (size_t) dim;        // cell*n_kv + kvh  (qsa pool row = page*n_kv + kvh, page=cell)
        const int kvh = (int) (r % (size_t) n_kv);
        const size_t cell = r / (size_t) n_kv;
        const int8_t c = codes[cell * cs + (size_t) kvh * dim + d];
        const float sc = __half2float(__ushort_as_half(scales[cell * ss + (size_t) kvh * g + (d >> 5)]));
        pool[i] = __half_as_ushort(__float2half(float(c) * sc));
    }
}
// steps[qi*4 + 3(=kStepWidth)] = sel_count[qi]; the FP16 v1 prompt kernel reads only that field.
__global__ void q4_qsa_pa_steps_kernel(const int32_t* __restrict__ counts, int32_t* __restrict__ steps, int n) {
    const int qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi < n) steps[(size_t) qi * 4 + 3] = counts[qi];
}

// ---- 4. MTP (blk.40) Input Fusion Kernel ----

__global__ void __launch_bounds__(256)
q4_mtp_eh_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                        const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                        float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const float* er = e + (size_t) t * n_embd;
    const float* hr = h + ((size_t) t * hc + c) * n_embd;
    const float* wh = w_hnorm + (size_t) c * n_embd;
    float* dst = eh_in + ((size_t) t * hc + c) * (size_t) (2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    const float inv_e = rsqrtf(block_sum_256(sse, part) / float(n_embd) + eps);
    const float inv_h = rsqrtf(block_sum_256(ssh, part) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

__global__ void __launch_bounds__(256)
q4_split_2d_kernel(const float* __restrict__ in, float* __restrict__ out_a, float* __restrict__ out_b,
                   int na, int nb, int rows) {
    const int width = na + nb;
    const size_t total = (size_t) rows * width;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = (int) (idx / width);
    const int c = (int) (idx - (size_t) r * width);
    const float v = in[idx];
    if (c < na) out_a[(size_t) r * na + c] = v;
    else out_b[(size_t) r * nb + (c - na)] = v;
}

// ---- 5. Fused GDN Decode Kernels ----

// Fused conv4+SiLU + Q/K L2 norm + alpha/beta gates directly from strided qkv_gate & beta_alpha.
// Grid: conv_heads + 1 blocks, Block: s_dim (128) threads.
__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_kernel(const float* qkv_gate, const float* beta_alpha,
                            const float* __restrict__ conv_w, float* past,
                            float* qkv_out, float* alpha_out, float* beta_out,
                            const float* __restrict__ dt, const float* __restrict__ a,
                            int s_dim, int k_heads, int v_heads, int rows, float eps,
                            float* snap_past, size_t stride, unsigned snaps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = blockIdx.x;
    const int d = threadIdx.x;

    if (b == conv_heads) {
        // Compute decay (alpha_out) and update share (beta_out) directly from [rows, 2 * v_heads] beta_alpha.
        const int total = rows * v_heads;
        for (int at = d; at < total; at += blockDim.x) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + (size_t) c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[(size_t) t * qg_stride + c];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (float* sp = snap_of(snap_past, stride, snaps, t)) {
            float* dst = sp + (size_t) c * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * conv_dim + c] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Register-resident double-buffered GDN state update (exact same state layout & math as poly gdn_state_reg_kernel).
// 128 threads/block (4 warps/block -> 1024 blocks for v_heads=32, s_dim=128): 99.8% wave efficiency on 114-SM 4090 D
// and 99.6% on 170-SM 5090 (eliminating the 128-block wave-tail penalty).  Streaming stores (__stcs) for snapshots keep
// write-only snapshot traffic (up to 441 MB/step at window=8) from evicting hot weights out of L2 cache.
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_kernel(const float* qkv, const float* decay,
                        const float* share, float* s, float* out,
                        int dim, int n_head, int k_heads, int rows,
                        float* snap, size_t stride, unsigned snaps) {
    pdl_trigger();
    pdl_wait();
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j = (blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * k_heads;
    const size_t d_inner = (size_t) dim * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * dim + j) * dim;
    float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * dim + j];
        dc = decay[(size_t) row * n_head + h];
        sh = share[(size_t) row * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
        float* m = snap_of(snap, stride, snaps, row);
        if (m) m += mine;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + k * WARP;
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
            if (m) __stcs(m + i, nv);
#else
            if (m) m[i] = nv;
#endif
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) row * d_inner + (size_t) h * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

// Shale v0.5 D4-1: Stream-ordered 1-int device write (no copy-engine switch, 0 spills).
__global__ void __launch_bounds__(32)
q4_set_i32_kernel(int* __restrict__ dst, int val) {
    if (threadIdx.x == 0) *dst = val;
}

// Shale v0.5 D4-1: Single-graph indirect ping-pong GDN state update.
// Reads active bank index (0 or 1) from device memory *d_bank so ONE CUDA graph covers both ping-pong banks!
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_pp_ind_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                               const float* __restrict__ share, float* s_bank0, float* s_bank1,
                               const int* __restrict__ d_bank, int windowed_swap,
                               float* __restrict__ out, int dim, int n_head, int k_heads, int rows) {
    pdl_trigger();
    pdl_wait();
    const int b_in = *d_bank;
    const float* s_in = b_in ? s_bank1 : s_bank0;
    float* s_out = (windowed_swap ? (b_in ? s_bank0 : s_bank1) : (b_in ? s_bank1 : s_bank0));

    const int per_head = dim / int(blockDim.x / WARP);
    const int h = (int) blockIdx.x / per_head, hk = h % k_heads;
    const int j = ((int) blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * (size_t) k_heads;
    const size_t d_inner = (size_t) dim * (size_t) n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * (size_t) dim + (size_t) j) * (size_t) dim;
    const float* col_in = s_in + mine;
    float* col_out = s_out + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col_in[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * (size_t) dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * (size_t) dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * (size_t) dim + j];
        dc = decay[(size_t) row * (size_t) n_head + h];
        sh = share[(size_t) row * (size_t) n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) row * d_inner + (size_t) h * (size_t) dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col_out[lane + k * WARP] = c[k];
}

// Shale v0.5 D3: Zero-snapshot ping-pong GDN state update (reads s_in, writes s_out; safe when s_in == s_out).
// Eliminates up to 252 MB/round of write-only snapshot traffic in the inner loop (0-ULP identical recurrence!).
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_pp_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                           const float* __restrict__ share, const float* s_in, float* s_out,
                           float* __restrict__ out, int dim, int n_head, int k_heads, int rows) {
    pdl_trigger();
    pdl_wait();
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = (int) blockIdx.x / per_head, hk = h % k_heads;
    const int j = ((int) blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * (size_t) k_heads;
    const size_t d_inner = (size_t) dim * (size_t) n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * (size_t) dim + (size_t) j) * (size_t) dim;
    const float* col_in = s_in + mine;
    float* col_out = s_out + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col_in[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * (size_t) dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * (size_t) dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * (size_t) dim + j];
        dc = decay[(size_t) row * (size_t) n_head + h];
        sh = share[(size_t) row * (size_t) n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) row * d_inner + (size_t) h * (size_t) dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col_out[lane + k * WARP] = c[k];
}

// Shale v0.5 D3: Single-launch all-layer 0-ULP GDN state replay for partial speculative acceptance (1 <= n_replay < win).
// Grid: (blocks_per_layer, n_gdn), Block: 128 threads. Exact same FMA recurrence as q4_gdn_state_reg_kernel!
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_replay_all_layers_kernel(const float* __restrict__ qkv_log,
                                const float* __restrict__ alpha_log,
                                const float* __restrict__ beta_log,
                                float* const* __restrict__ s_ptrs,
                                int max_win, int dim, int n_head, int k_heads, int n_replay) {
    const int g = (int) blockIdx.y;
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = (int) blockIdx.x / per_head, hk = h % k_heads;
    const int j = ((int) blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;

    const size_t keys = (size_t) dim * (size_t) k_heads;
    const size_t d_inner = (size_t) dim * (size_t) n_head;
    const size_t row_n = 2 * keys + d_inner;
    const float* qkv = qkv_log + (size_t) g * (size_t) max_win * row_n;
    const float* decay = alpha_log + (size_t) g * (size_t) max_win * (size_t) n_head;
    const float* share = beta_log + (size_t) g * (size_t) max_win * (size_t) n_head;
    const size_t mine = ((size_t) h * (size_t) dim + (size_t) j) * (size_t) dim;
    float* col = s_ptrs[g] + mine;

    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) kk[k] = x[keys + (size_t) hk * (size_t) dim + lane + k * WARP];
        v = x[2 * keys + (size_t) h * (size_t) dim + j];
        dc = decay[(size_t) row * (size_t) n_head + h];
        sh = share[(size_t) row * (size_t) n_head + h];
    };
    if (n_replay > 0) fetch(0, ka, va, da, sa);
    for (int row = 0; row < n_replay; ++row) {
        float kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < n_replay) fetch(row + 1, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
#pragma unroll
        for (int k = 0; k < PER; ++k) c[k] = fmaf(da, c[k], ka[k] * delta);
#pragma unroll
        for (int k = 0; k < PER; ++k) ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

// Shale v0.5 D3: Vectorized single-launch restore of tiny conv states (ple_hist + n_gdn * past).
__global__ void __launch_bounds__(256)
q4_restore_small_snap_kernel(float* const* __restrict__ dst_ptrs, const float* __restrict__ src_snap,
                             size_t ple_n, size_t past_n) {
    const int idx = (int) blockIdx.y;
    float* dst = dst_ptrs[idx];
    if (!dst) return;
    const size_t n = (idx == 0) ? ple_n : past_n;
    const float* src = (idx == 0) ? src_snap : (src_snap + ple_n + (size_t) (idx - 1) * past_n);
    const size_t n4 = n >> 2;
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    const size_t stride = (size_t) gridDim.x * (size_t) blockDim.x;
    for (size_t i = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x; i < n4; i += stride) {
        d4[i] = s4[i];
    }
}

// Shale v0.5 D3: Vectorized single-launch copy between ping-pong GDN state banks (barrier only).
__global__ void __launch_bounds__(256)
q4_gdn_copy_bank_kernel(float* const* __restrict__ dst_ptrs, float* const* __restrict__ src_ptrs, size_t s_n4) {
    const int g = (int) blockIdx.y;
    float4* d4 = reinterpret_cast<float4*>(dst_ptrs[g]);
    const float4* s4 = reinterpret_cast<const float4*>(src_ptrs[g]);
    const size_t stride = (size_t) gridDim.x * (size_t) blockDim.x;
    for (size_t i = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x; i < s_n4; i += stride) {
        d4[i] = s4[i];
    }
}

// Fused per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization directly into out_xq for B.wo.
// Grid: rows * v_heads, Block: s_dim (128 = 4 full warps).
template <bool QUANT>
__global__ void __launch_bounds__(128)
q4_gdn_out_sigmoid_quant_kernel(float* out, const float* qkv_gate,
                                const float* __restrict__ o_norm, QB* out_xq,
                                int s_dim, int v_heads, int conv_dim, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[4];
    const int bh = blockIdx.x;
    const int t = bh / v_heads;
    const int h = bh - t * v_heads;
    const int d = threadIdx.x;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);

    const size_t at = (size_t) bh * s_dim + d;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float z = qkv_gate[(size_t) t * qg_stride + (size_t) conv_dim + (size_t) h * s_dim + d];
    const float y = o / sqrtf(os / float(s_dim) + eps) * o_norm[d] * q4_sigmoid(z);
    out[at] = y;
    if constexpr (QUANT) {
        QB* q_row = out_xq + (size_t) t * (d_inner >> 5);
        q8_put(q_row, h * s_dim + d, y);
    }
}

// ---- 6. CUDA/HIP Fused MoE & GR Acceleration Kernels ----

__global__ void __launch_bounds__(256)
q4_swiglu_clamp_q8_1_kernel(const float* gate, const float* up,
                            QB* q8, int n, float limit) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t idx = (size_t) blockIdx.y * (size_t) n + (size_t) i;
    const float g = fminf(gate[idx], limit);
    const float u = fminf(fmaxf(up[idx], -limit), limit);
    const float h = g / (1.0f + expf(-g)) * u;
    q8_put(q8 + (size_t) blockIdx.y * (size_t) (n >> 5), i, h);
}

// ---- 6B. Fused GR Down(+Inject) + SiLU(/hc) + Q8_1 Quantization ----

template <int MAX_T, bool QUANT, int WARPS = 4>
__device__ __forceinline__ void gr_down_epilogue(float (&acc)[MAX_T], int r, int hc_lr, int hc, int rows,
                                                 float* __restrict__ lo, QB* __restrict__ lo_xq,
                                                 float* __restrict__ inject, unsigned* __restrict__ q8_cnt) {
    // Match native_mmvq's exact reduction order: sum warps 1..3 into warp 0 per lane FIRST, then warp_sum across lanes.
    // This makes Q8_0 and Q6_K down projections bit-for-bit identical to native_mmvq.
    __shared__ float part[WARPS - 1][MAX_T][32];
    __shared__ float s_out[MAX_T];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp > 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) part[warp - 1][t][lane] = acc[t];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float v = acc[t];
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) v += part[l][t][lane];
                v = warp_sum(v);
                if (lane == 0) s_out[t] = v;
            }
        }
    }
    __syncthreads();

    if (r >= hc_lr) {
        if (tid < rows && inject != nullptr) {
            inject[(size_t) tid * hc + (r - hc_lr)] = s_out[tid];
        }
        return;
    }

    const float inv_hc = 1.0f / float(hc);
    if (tid < rows) {
        const float v = s_out[tid] * inv_hc;
        lo[(size_t) tid * hc_lr + r] = v * q4_sigmoid(v);
    }

    if constexpr (QUANT) {
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (r >> 5);
            is_last = (atomicAdd(c, 1u) == 31u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = r & ~31;
        for (int t = warp; t < rows; t += WARPS) {
            const float y = *reinterpret_cast<const volatile float*>(lo + (size_t) t * hc_lr + g0 + lane);
            q8_put(lo_xq + (size_t) t * (hc_lr >> 5), g0 + lane, y);
        }
    }
}

template <int MAX_T, bool QUANT, int WARPS = 4>
__global__ void __launch_bounds__(WARPS * 32)
q4_gr_down_q8_kernel(const Q80B* __restrict__ w, const QB* xn_xq,
                     float* lo, QB* lo_xq,
                     float* inject, unsigned* q8_cnt,
                     int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int nb = hc_dim >> 5;
    const Q80B* wrow = w + (size_t) r * nb;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    const int n_pairs = nb << 2;  // 4 VDR=2 pairs per Q8_0 block (exact small_q8_dot layout)
    for (int p = tid; p < n_pairs; p += WARPS * 32) {
        const int b = p >> 2;
        const int iqs = (p & 3) << 1;
        const Q80B* wb = wrow + b;
        const int v0 = load_int_b2(wb->qs, iqs);
        const int v1 = load_int_b2(wb->qs, iqs + 1);
        const float dw = __half2float(wb->d);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb = xn_xq + (size_t) t * nb + b;
                const int* xqs = reinterpret_cast<const int*>(xb->qs);
                int sumi = STRATA_DP4A(v0, xqs[iqs], 0);
                sumi = STRATA_DP4A(v1, xqs[iqs + 1], sumi);
                acc[t] += dw * __low2float(xb->ds) * float(sumi);
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT, WARPS>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q6k_kernel(const Q6KB* __restrict__ w, const QB* xn_xq,
                      float* lo, QB* lo_xq,
                      float* inject, unsigned* q8_cnt,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q6KB* wrow = w + (size_t) r * nb256;
    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int kbx = warp; kbx < nb256; kbx += 4) {
        const Q6KB* wb = wrow + kbx;
        const int vl = load_int_b2(wb->ql, lane);
        const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
        const int sc0 = wb->scales[scale_offset];
        const int sc1 = wb->scales[scale_offset + 4];
        const float dw = __half2float(wb->d);
        const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
        const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
        const int b0 = (kbx << 3) + bq8_offset;
        const int b1 = b0 + 2;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb0 = xn_xq + (size_t) t * nb_q8 + b0;
                const QB* xb1 = xn_xq + (size_t) t * nb_q8 + b1;
                const int u0 = reinterpret_cast<const int*>(xb0->qs)[q_lane];
                const int u1 = reinterpret_cast<const int*>(xb1->qs)[q_lane];
                const float p0 = __low2float(xb0->ds) * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                const float sumf = fmaf(__low2float(xb1->ds), float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                acc[t] += dw * sumf;
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_bf16_kernel(const uint16_t* __restrict__ w, const float* xn_f32,
                       float* lo, QB* lo_xq,
                       float* inject, unsigned* q8_cnt,
                       int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int n8 = hc_dim >> 3;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (size_t) r * hc_dim);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int j = tid; j < n8; j += 128) {
        const uint4 wv = __ldg(wrow + j);
        const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                      __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
        const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                      __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + (size_t) t * hc_dim + (size_t) j * 8);
                const float4 x0 = x4[0];
                const float4 x1 = x4[1];
                float d = 0.0f;
                d = fmaf(wa.x, x0.x, d); d = fmaf(wa.y, x0.y, d); d = fmaf(wa.z, x0.z, d); d = fmaf(wa.w, x0.w, d);
                d = fmaf(wb.x, x1.x, d); d = fmaf(wb.y, x1.y, d); d = fmaf(wb.z, x1.z, d); d = fmaf(wb.w, x1.w, d);
                acc[t] += d;
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

// Shale v0.7 Phase 4 Opt2: High-occupancy 2-row/CTA BF16 GR Down kernel for Turing sm_75 (!QUANT, n_out % 2 == 0).
// Uses 256 threads x 2 CTAs/SM (130 blocks for n_out=260 -> full 68-SM saturation), 2-stage __ldcs weight prefetch,
// and hoisted BF16->FP32 unpack outside the M-loop (8x fewer INT32 unpacks, STACK=0, LOCAL=0).
template <int MAX_T>
__global__ void __launch_bounds__(256, 2)
q4_gr_down_bf16_2r_sm75_kernel(const uint16_t* __restrict__ w, const float* __restrict__ xn_f32,
                               float* __restrict__ lo, float* __restrict__ inject,
                               int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r0   = blockIdx.x << 1;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n8   = hc_dim >> 3;

    const uint4* w0 = reinterpret_cast<const uint4*>(w + (size_t) (r0 + 0) * hc_dim);
    const uint4* w1 = reinterpret_cast<const uint4*>(w + (size_t) (r0 + 1) * hc_dim);

    float acc[2][MAX_T];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[k][t] = 0.0f;

    uint4 q0_cur = (tid < n8) ? __ldcs(w0 + tid) : make_uint4(0, 0, 0, 0);
    uint4 q1_cur = (tid < n8) ? __ldcs(w1 + tid) : make_uint4(0, 0, 0, 0);

    for (int j = tid; j < n8; j += 256) {
        const int jn = j + 256;
        uint4 q0_nxt, q1_nxt;
        if (jn < n8) {
            q0_nxt = __ldcs(w0 + jn);
            q1_nxt = __ldcs(w1 + jn);
        }
        const float a0 = __uint_as_float(q0_cur.x << 16);
        const float a1 = __uint_as_float(q0_cur.x & 0xffff0000u);
        const float a2 = __uint_as_float(q0_cur.y << 16);
        const float a3 = __uint_as_float(q0_cur.y & 0xffff0000u);
        const float a4 = __uint_as_float(q0_cur.z << 16);
        const float a5 = __uint_as_float(q0_cur.z & 0xffff0000u);
        const float a6 = __uint_as_float(q0_cur.w << 16);
        const float a7 = __uint_as_float(q0_cur.w & 0xffff0000u);
        const float b0 = __uint_as_float(q1_cur.x << 16);
        const float b1 = __uint_as_float(q1_cur.x & 0xffff0000u);
        const float b2 = __uint_as_float(q1_cur.y << 16);
        const float b3 = __uint_as_float(q1_cur.y & 0xffff0000u);
        const float b4 = __uint_as_float(q1_cur.z << 16);
        const float b5 = __uint_as_float(q1_cur.z & 0xffff0000u);
        const float b6 = __uint_as_float(q1_cur.w << 16);
        const float b7 = __uint_as_float(q1_cur.w & 0xffff0000u);
        const float* xp = xn_f32 + (size_t) j * 8u;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float4* x4 = reinterpret_cast<const float4*>(xp + (size_t) t * hc_dim);
                const float4 x0 = __ldg(x4 + 0);
                const float4 x1 = __ldg(x4 + 1);
                float d0 = 0.0f;
                d0 = fmaf(a0, x0.x, d0); d0 = fmaf(a1, x0.y, d0);
                d0 = fmaf(a2, x0.z, d0); d0 = fmaf(a3, x0.w, d0);
                d0 = fmaf(a4, x1.x, d0); d0 = fmaf(a5, x1.y, d0);
                d0 = fmaf(a6, x1.z, d0); d0 = fmaf(a7, x1.w, d0);
                acc[0][t] += d0;
                float d1 = 0.0f;
                d1 = fmaf(b0, x0.x, d1); d1 = fmaf(b1, x0.y, d1);
                d1 = fmaf(b2, x0.z, d1); d1 = fmaf(b3, x0.w, d1);
                d1 = fmaf(b4, x1.x, d1); d1 = fmaf(b5, x1.y, d1);
                d1 = fmaf(b6, x1.z, d1); d1 = fmaf(b7, x1.w, d1);
                acc[1][t] += d1;
            }
        }
        q0_cur = q0_nxt;
        q1_cur = q1_nxt;
    }

    __shared__ float s_red[8][2][MAX_T];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float ws = warp_sum(acc[k][t]);
                if (lane == 0) s_red[warp][k][t] = ws;
            }
        }
    }
    __syncthreads();

    if (tid < 2 * rows) {
        const int k = tid & 1;
        const int t = tid >> 1;
        const int r = r0 + k;
        float sum = 0.0f;
#pragma unroll
        for (int w_i = 0; w_i < 8; ++w_i) sum += s_red[w_i][k][t];
        if (r >= hc_lr) {
            if (inject != nullptr) inject[(size_t) t * hc + (r - hc_lr)] = sum;
        } else {
            const float v = sum * (1.0f / float(hc));
            lo[(size_t) t * hc_lr + r] = v * q4_sigmoid(v);
        }
    }
}

// Shale v0.7 Phase 4 Opt3: 16-row/CTA Split-K=8 SMEM-tiled BF16 GR Down kernel for Turing sm_75 (M=2..8, !QUANT).
// Cuts xn_f32 L2 read traffic 8x (17x vs 130x -> 4.45 MB vs 34.1 MB), saturates all 68 SMs (136 CTAs = 2 CTAs/SM),
// overlaps __ldcs weight reads with SMEM xn load, and performs deterministic fixed-order Split-K reduction via self-resetting q8_cnt.
// SHALE_V08_TP2_PHASE3_STEP2C: Turing sm_75 FP16 Tensor Core (mma.m16n8k8) BF16 GR Down (128T, 2KB SMEM, 0-bank-conflict, 0 spill)
__device__ __forceinline__ uint32_t q4_bf16x2_to_f16x2(uint32_t q) {
    const __half2 h = __floats2half2_rn(__uint_as_float(q << 16), __uint_as_float(q & 0xffff0000u));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void q4_hmma_m16n8k8_f32_sm75(float& d0, float& d1, float& d2, float& d3,
                                                         uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
#else
    (void) d0; (void) d1; (void) d2; (void) d3; (void) a0; (void) a1; (void) b0;
#endif
}

template <int K_SPLITS>
__global__ void __launch_bounds__(128, 4)
q4_gr_down_bf16_tc_sm75_kernel(const uint16_t* __restrict__ w, const float* __restrict__ xn_f32,
                               float* __restrict__ part_scratch, float* __restrict__ lo, float* __restrict__ inject,
                               unsigned* __restrict__ q8_cnt, int n_out, int hc_dim, int hc_lr, int hc, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    pdl_trigger();
    pdl_wait();
    // SHALE_V08_TP2_PHASE3_STEP3A: dual-buffered 4KB SMEM (1 sync/iter) + overlapped weight __ldcs
    __shared__ union {
        uint32_t s_x_h2[2][16][32]; // 4,096 B: ping-pong 0-bank-conflict permuted [buf][warp*4+ks][t*4+k4]
        float    s_part[4][16][8];  // 2,048 B: warp reduction buffer
    } smem;

    const int tile_r = blockIdx.x;
    const int ks     = blockIdx.y;
    const int r0     = tile_r << 4;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int r_in8  = lane >> 2;
    const int k4     = lane & 3;

    const int row0 = r0 + r_in8;
    const int row1 = row0 + 8;
    const bool v0  = row0 < n_out;
    const bool v1  = row1 < n_out;
    const uint4* const w0_u4 = v0 ? reinterpret_cast<const uint4*>(w + (size_t) row0 * (size_t) hc_dim) : nullptr;
    const uint4* const w1_u4 = v1 ? reinterpret_cast<const uint4*>(w + (size_t) row1 * (size_t) hc_dim) : nullptr;

    const int k_slice = hc_dim / K_SPLITS;
    const int k_start = ks * k_slice;
    const int k_end   = k_start + k_slice;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k = k_start, step = 0; k < k_end; k += 128, ++step) {
        const int buf = step & 1;
        const int w_idx = ((k + (warp << 5)) >> 3) + k4;
        const uint4 q0 = v0 ? __ldcs(w0_u4 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 q1 = v1 ? __ldcs(w1_u4 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = it * 128 + tid;
            const int t = i >> 6;
            const int k2 = i & 63;
            const int k32 = k2 >> 4;
            const int kk4 = (k2 >> 2) & 3;
            const int ksub = k2 & 3;
            uint32_t h2_u32 = 0u;
            if (t < rows) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(xn_f32 + (size_t) t * (size_t) hc_dim + (size_t) k) + k2);
                const __half2 hv = __float22half2_rn(xv);
                h2_u32 = *reinterpret_cast<const uint32_t*>(&hv);
            }
            smem.s_x_h2[buf][k32 * 4 + ksub][t * 4 + kk4] = h2_u32;
        }
        __syncthreads();
        const int sb = warp << 2;
        q4_hmma_m16n8k8_f32_sm75(d0, d1, d2, d3, q4_bf16x2_to_f16x2(q0.x), q4_bf16x2_to_f16x2(q1.x), smem.s_x_h2[buf][sb + 0][lane]);
        q4_hmma_m16n8k8_f32_sm75(d0, d1, d2, d3, q4_bf16x2_to_f16x2(q0.y), q4_bf16x2_to_f16x2(q1.y), smem.s_x_h2[buf][sb + 1][lane]);
        q4_hmma_m16n8k8_f32_sm75(d0, d1, d2, d3, q4_bf16x2_to_f16x2(q0.z), q4_bf16x2_to_f16x2(q1.z), smem.s_x_h2[buf][sb + 2][lane]);
        q4_hmma_m16n8k8_f32_sm75(d0, d1, d2, d3, q4_bf16x2_to_f16x2(q0.w), q4_bf16x2_to_f16x2(q1.w), smem.s_x_h2[buf][sb + 3][lane]);
    }
    __syncthreads();

    const int t0 = k4 << 1;
    const int t1 = t0 + 1;
    smem.s_part[warp][r_in8][t0]     = d0;
    smem.s_part[warp][r_in8][t1]     = d1;
    smem.s_part[warp][r_in8 + 8][t0] = d2;
    smem.s_part[warp][r_in8 + 8][t1] = d3;
    __syncthreads();

    if (tid < 16 * rows) {
        const int lr = tid & 15;
        const int t  = tid >> 4;
        const int r  = r0 + lr;
        if (r < n_out) {
            const float sum = (smem.s_part[0][lr][t] + smem.s_part[1][lr][t]) +
                              (smem.s_part[2][lr][t] + smem.s_part[3][lr][t]);
            part_scratch[((size_t) ks * (size_t) rows + (size_t) t) * (size_t) n_out + (size_t) r] = sum;
        }
    }
    __threadfence();
    __syncthreads();

    __shared__ int is_last;
    if (tid == 0) {
        unsigned* const cnt = q8_cnt + tile_r;
        const unsigned prev = atomicAdd(cnt, 1u);
        is_last = (prev == (unsigned) (K_SPLITS - 1)) ? 1 : 0;
        if (is_last) atomicExch(cnt, 0u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    const float inv_hc = 1.0f / float(hc);
    if (tid < 16 * rows) {
        const int lr = tid & 15;
        const int t  = tid >> 4;
        const int r  = r0 + lr;
        if (r < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < K_SPLITS; ++s) {
                sum += *reinterpret_cast<const volatile float*>(
                    part_scratch + ((size_t) s * (size_t) rows + (size_t) t) * (size_t) n_out + (size_t) r);
            }
            if (r >= hc_lr) {
                if (inject != nullptr) inject[(size_t) t * (size_t) hc + (size_t) (r - hc_lr)] = sum;
            } else {
                const float v = sum * inv_hc;
                lo[(size_t) t * (size_t) hc_lr + (size_t) r] = v * q4_sigmoid(v);
            }
        }
    }
#else
    (void) w; (void) xn_f32; (void) part_scratch; (void) lo; (void) inject; (void) q8_cnt;
    (void) n_out; (void) hc_dim; (void) hc_lr; (void) hc; (void) rows;
#endif
}

template <int MAX_T, int K_SPLITS>
__global__ void __launch_bounds__(256, 2)
q4_gr_down_bf16_16r_sk_sm75_kernel(const uint16_t* __restrict__ w, const float* __restrict__ xn_f32,
                                   float* __restrict__ part_scratch, float* __restrict__ lo, float* __restrict__ inject,
                                   unsigned* __restrict__ q8_cnt, int n_out, int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ float s_x[MAX_T][128];
    const int tile_r = blockIdx.x;
    const int ks     = blockIdx.y;
    const int r0     = tile_r << 4;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;

    const int row0 = r0 + (warp << 1);
    const int row1 = row0 + 1;
    const bool v0  = row0 < n_out;
    const bool v1  = row1 < n_out;
    const uint2* const w0 = v0 ? reinterpret_cast<const uint2*>(w + (size_t) row0 * (size_t) hc_dim) : nullptr;
    const uint2* const w1 = v1 ? reinterpret_cast<const uint2*>(w + (size_t) row1 * (size_t) hc_dim) : nullptr;

    const int k_slice = hc_dim / K_SPLITS;
    const int k_start = ks * k_slice;
    const int k_end   = k_start + k_slice;

    float acc[2][MAX_T];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[k][t] = 0.0f;

    const int load_t  = tid >> 5;
    const int load_k4 = tid & 31;

    for (int k = k_start; k < k_end; k += 128) {
        if (load_t < rows) {
            reinterpret_cast<float4*>(s_x[load_t])[load_k4] =
                __ldg(reinterpret_cast<const float4*>(xn_f32 + (size_t) load_t * (size_t) hc_dim + (size_t) k) + load_k4);
        }
        const int k4 = (k >> 2) + lane;
        const uint2 q0 = v0 ? __ldcs(w0 + k4) : make_uint2(0u, 0u);
        const uint2 q1 = v1 ? __ldcs(w1 + k4) : make_uint2(0u, 0u);
        const float a0 = __uint_as_float(q0.x << 16);
        const float a1 = __uint_as_float(q0.x & 0xffff0000u);
        const float a2 = __uint_as_float(q0.y << 16);
        const float a3 = __uint_as_float(q0.y & 0xffff0000u);
        const float b0 = __uint_as_float(q1.x << 16);
        const float b1 = __uint_as_float(q1.x & 0xffff0000u);
        const float b2 = __uint_as_float(q1.y << 16);
        const float b3 = __uint_as_float(q1.y & 0xffff0000u);
        __syncthreads();
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float4 x = reinterpret_cast<const float4*>(s_x[t])[lane];
                acc[0][t] = fmaf(a0, x.x, fmaf(a1, x.y, fmaf(a2, x.z, fmaf(a3, x.w, acc[0][t]))));
                acc[1][t] = fmaf(b0, x.x, fmaf(b1, x.y, fmaf(b2, x.z, fmaf(b3, x.w, acc[1][t]))));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < rows) {
            const float s0 = warp_sum(acc[0][t]);
            const float s1 = warp_sum(acc[1][t]);
            if (lane == 0) {
                const size_t base = ((size_t) ks * (size_t) rows + (size_t) t) * (size_t) n_out;
                if (v0) part_scratch[base + (size_t) row0] = s0;
                if (v1) part_scratch[base + (size_t) row1] = s1;
            }
        }
    }
    __threadfence();
    __syncthreads();

    __shared__ int is_last;
    if (tid == 0) {
        unsigned* const cnt = q8_cnt + tile_r;
        const unsigned prev = atomicAdd(cnt, 1u);
        is_last = (prev == (unsigned) (K_SPLITS - 1)) ? 1 : 0;
        if (is_last) atomicExch(cnt, 0u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    const float inv_hc = 1.0f / float(hc);
    if (tid < 16 * rows) {
        const int lr = tid & 15;
        const int t  = tid >> 4;
        const int r  = r0 + lr;
        if (r < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < K_SPLITS; ++s) {
                sum += *reinterpret_cast<const volatile float*>(
                    part_scratch + ((size_t) s * (size_t) rows + (size_t) t) * (size_t) n_out + (size_t) r);
            }
            if (r >= hc_lr) {
                if (inject != nullptr) inject[(size_t) t * (size_t) hc + (size_t) (r - hc_lr)] = sum;
            } else {
                const float v = sum * inv_hc;
                lo[(size_t) t * (size_t) hc_lr + (size_t) r] = v * q4_sigmoid(v);
            }
        }
    }
}

// ---- 6C. Fused GR Up GEMV + Sigmoid Gate + Stream Mean + Q8_1 Quantization ----
// Each block owns 4 consecutive columns (1 warp/column -> n_embd/4 = 512 blocks, saturating 114-SM 4090 D & 170-SM 5090).
// When QUANT is enabled, every 8 blocks (32 columns = 1 Q8_1 block) synchronize via one self-resetting atomic counter.

template <bool QUANT>
__device__ __forceinline__ void gr_up_quant_tail(float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                                                 unsigned* __restrict__ q8_cnt, int d0, int n_embd, int rows) {
    if constexpr (QUANT) {
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (blockIdx.x >> 3);
            is_last = (atomicAdd(c, 1u) == 7u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = d0 & ~31;
        for (int t = warp; t < rows; t += 4) {
            const float y = *reinterpret_cast<const volatile float*>(mixed + (size_t) t * n_embd + g0 + lane);
            q8_put(mixed_xq + (size_t) t * (n_embd >> 5), g0 + lane, y);
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q6k_kernel(const Q6KB* __restrict__ w_up, const QB* lo_xq,
                    const float* xn, float* mixed, QB* mixed_xq,
                    unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 128) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q6KB* wb = w_up + wrow * nb256 + kbx;
            const int vl = load_int_b2(wb->ql, lane);
            const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
            const int sc0 = wb->scales[scale_offset];
            const int sc1 = wb->scales[scale_offset + 4];
            const float dw = __half2float(wb->d);
            const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
            const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
            const int b0 = (kbx << 3) + bq8_offset;
            const int b1 = b0 + 2;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const int u0 = s_u[t][(b0 << 3) + q_lane];
                    const int u1 = s_u[t][(b1 << 3) + q_lane];
                    const float p0 = s_d8[t][b0] * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                    const float sumf = fmaf(s_d8[t][b1], float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                    acc[t] += dw * sumf;
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q8_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq,
                   const float* xn, float* mixed, QB* mixed_xq,
                   unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int n_pairs = nb_q8 << 2;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 128) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const Q80B* wrow = w_up + ((size_t) c * n_embd + (size_t) d) * nb_q8;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int p = lane; p < n_pairs; p += 32) {
            const int b = p >> 2;
            const int iqs = (p & 3) << 1;
            const Q80B* wb = wrow + b;
            const int v0 = load_int_b2(wb->qs, iqs);
            const int v1 = load_int_b2(wb->qs, iqs + 1);
            const float dw = __half2float(wb->d);
            const int base = (b << 3) + iqs;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int sumi = STRATA_DP4A(v0, s_u[t][base], 0);
                    sumi = STRATA_DP4A(v1, s_u[t][base + 1], sumi);
                    acc[t] += dw * s_d8[t][b] * float(sumi);
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_bf16_kernel(const uint16_t* __restrict__ w_up, const float* lo_f32,
                     const float* xn, float* mixed, QB* mixed_xq,
                     unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ __align__(16) float s_lo[MAX_T][512];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int n8 = hc_lr >> 3;

    const int total = rows * hc_lr;
    for (int i = tid; i < total; i += 128) {
        const int t = i / hc_lr;
        const int k = i - t * hc_lr;
        s_lo[t][k] = lo_f32[i];
    }
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const uint4* wrow = reinterpret_cast<const uint4*>(w_up + ((size_t) c * n_embd + (size_t) d) * hc_lr);
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int j = lane; j < n8; j += 32) {
            const uint4 wv = __ldg(wrow + j);
            const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                          __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
            const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                          __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float4* x4 = reinterpret_cast<const float4*>(&s_lo[t][j * 8]);
                    const float4 x0 = x4[0], x1 = x4[1];
                    float dp = 0.0f;
                    dp = fmaf(wa.x, x0.x, dp); dp = fmaf(wa.y, x0.y, dp); dp = fmaf(wa.z, x0.z, dp); dp = fmaf(wa.w, x0.w, dp);
                    dp = fmaf(wb.x, x1.x, dp); dp = fmaf(wb.y, x1.y, dp); dp = fmaf(wb.z, x1.z, dp); dp = fmaf(wb.w, x1.w, dp);
                    acc[t] += dp;
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

// Shale v0.7 Phase 4 Opt3: High-occupancy 32-col/CTA BF16 GR Up + Sigmoid Gate + Mean + In-SMEM Q8_1 Quantization.
// Uses 4-stream-parallel 8-lane sub-warps (c=lane>>3, kl=lane&7): 128B sector-coalesced __ldcs loads,
// zero-bank-conflict LDS.128 on s_lo[MAX_T][8][36], hoisted BF16 unpack (8x fewer INT32 ops), and 6.7x fewer SHFLs!
// SHALE_V08_TP2_PHASE3_STEP2C: Turing sm_75 FP16 Tensor Core (mma.m16n8k8) BF16 GR Up + Sigmoid Gate + Mean + Direct Q8_1 (256T, 8KB SMEM, 0 spill)
// SHALE_V08_TP2_PHASE3_STEP3A: 512T Dual-K-Half Software-Pipelined HMMA BF16 GR Up (16 warps/SM, 8KB SMEM, 0 atomics, 0 spill)
template <bool QUANT>
__global__ void __launch_bounds__(512, 2)
q4_gr_up_bf16_tc_512t_sm75_kernel(const uint16_t* __restrict__ w_up, const float* __restrict__ lo_f32,
                                  const float* __restrict__ xn, float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                                  int n_embd, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    pdl_trigger();
    pdl_wait();
    __shared__ uint32_t s_lo_h2[32][32]; // 4,096 B: 0-bank-conflict permuted
    __shared__ float    s_mix[4][8][32]; // 4,096 B: reused for K-half partial sum then gated output

    const int d0    = blockIdx.x << 5;
    const int tid   = threadIdx.x;       // 0..511
    const int warp  = tid >> 5;          // 0..15: c=warp>>2, hd=(warp>>1)&1, kh=warp&1
    const int lane  = tid & 31;
    const int r_in8 = lane >> 2;
    const int k4    = lane & 3;

    // 512T loads 1024 half2 in just 2 iterations!
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = it * 512 + tid;
        const int t = i >> 7;
        const int k2 = i & 127;
        const int k32 = k2 >> 4;
        const int kk4 = (k2 >> 2) & 3;
        const int ksub = k2 & 3;
        uint32_t h2_u32 = 0u;
        if (t < rows) {
            const float2 lv = __ldg(reinterpret_cast<const float2*>(lo_f32 + (size_t) t * 256u) + k2);
            const __half2 hv = __float22half2_rn(lv);
            h2_u32 = *reinterpret_cast<const uint32_t*>(&hv);
        }
        s_lo_h2[k32 * 4 + ksub][t * 4 + kk4] = h2_u32;
    }

    const int c      = warp >> 2;
    const int hd     = (warp >> 1) & 1;
    const int kh     = warp & 1;
    const int d_loc0 = (hd << 4) + r_in8;
    const int d_loc1 = d_loc0 + 8;
    const uint4* const wrow0 = reinterpret_cast<const uint4*>(w_up + ((size_t) c * (size_t) n_embd + (size_t) (d0 + d_loc0)) * 256u);
    const uint4* const wrow1 = reinterpret_cast<const uint4*>(w_up + ((size_t) c * (size_t) n_embd + (size_t) (d0 + d_loc1)) * 256u);
    const int k_base = kh << 2; // 0 or 4

    // Prefetch first weight tile while s_lo_h2 syncs!
    uint4 q0_cur = __ldcs(wrow0 + (k_base << 2) + k4);
    uint4 q1_cur = __ldcs(wrow1 + (k_base << 2) + k4);
    __syncthreads();

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k32 = k_base + ki;
        uint4 q0_nxt, q1_nxt;
        if (ki < 3) {
            q0_nxt = __ldcs(wrow0 + ((k32 + 1) << 2) + k4);
            q1_nxt = __ldcs(wrow1 + ((k32 + 1) << 2) + k4);
        }
        const int sb = k32 << 2;
        q4_hmma_m16n8k8_f32_sm75(g0, g1, g2, g3, q4_bf16x2_to_f16x2(q0_cur.x), q4_bf16x2_to_f16x2(q1_cur.x), s_lo_h2[sb + 0][lane]);
        q4_hmma_m16n8k8_f32_sm75(g0, g1, g2, g3, q4_bf16x2_to_f16x2(q0_cur.y), q4_bf16x2_to_f16x2(q1_cur.y), s_lo_h2[sb + 1][lane]);
        q4_hmma_m16n8k8_f32_sm75(g0, g1, g2, g3, q4_bf16x2_to_f16x2(q0_cur.z), q4_bf16x2_to_f16x2(q1_cur.z), s_lo_h2[sb + 2][lane]);
        q4_hmma_m16n8k8_f32_sm75(g0, g1, g2, g3, q4_bf16x2_to_f16x2(q0_cur.w), q4_bf16x2_to_f16x2(q1_cur.w), s_lo_h2[sb + 3][lane]);
        if (ki < 3) {
            q0_cur = q0_nxt;
            q1_cur = q1_nxt;
        }
    }

    const int t0 = k4 << 1;
    const int t1 = t0 + 1;
    if (kh == 1) {
        if (t0 < rows) {
            s_mix[c][t0][d_loc0] = g0;
            s_mix[c][t0][d_loc1] = g2;
        }
        if (t1 < rows) {
            s_mix[c][t1][d_loc0] = g1;
            s_mix[c][t1][d_loc1] = g3;
        }
    }
    __syncthreads();

    if (kh == 0) {
        if (t0 < rows) {
            const size_t xbase0 = ((size_t) t0 * 4u + (size_t) c) * (size_t) n_embd + (size_t) d0;
            s_mix[c][t0][d_loc0] = __ldg(xn + xbase0 + (size_t) d_loc0) * q4_sigmoid(g0 + s_mix[c][t0][d_loc0]);
            s_mix[c][t0][d_loc1] = __ldg(xn + xbase0 + (size_t) d_loc1) * q4_sigmoid(g2 + s_mix[c][t0][d_loc1]);
        }
        if (t1 < rows) {
            const size_t xbase1 = ((size_t) t1 * 4u + (size_t) c) * (size_t) n_embd + (size_t) d0;
            s_mix[c][t1][d_loc0] = __ldg(xn + xbase1 + (size_t) d_loc0) * q4_sigmoid(g1 + s_mix[c][t1][d_loc0]);
            s_mix[c][t1][d_loc1] = __ldg(xn + xbase1 + (size_t) d_loc1) * q4_sigmoid(g3 + s_mix[c][t1][d_loc1]);
        }
    }
    __syncthreads();

    if (warp < rows) {
        const float val = 0.25f * ((s_mix[0][warp][lane] + s_mix[1][warp][lane]) +
                                   (s_mix[2][warp][lane] + s_mix[3][warp][lane]));
        mixed[(size_t) warp * (size_t) n_embd + (size_t) (d0 + lane)] = val;
        if constexpr (QUANT) {
            q8_put(mixed_xq + (size_t) warp * (size_t) (n_embd >> 5), d0 + lane, val);
        }
    }
#else
    (void) w_up; (void) lo_f32; (void) xn; (void) mixed; (void) mixed_xq; (void) n_embd; (void) rows;
#endif
}

template <bool QUANT>
__global__ void __launch_bounds__(256, 3)
q4_gr_up_bf16_tc_sm75_kernel(const uint16_t* __restrict__ w_up, const float* __restrict__ lo_f32,
                             const float* __restrict__ xn, float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                             int n_embd, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    pdl_trigger();
    pdl_wait();
    __shared__ uint32_t s_lo_h2[32][32]; // 4,096 B: 0-bank-conflict permuted [k32*4+ks][t*4+k4]
    __shared__ float    s_mix[4][8][32]; // 4,096 B: [c][t][d_loc]

    const int d0   = blockIdx.x << 5;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in8 = lane >> 2;
    const int k4    = lane & 3;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i = it * 256 + tid;
        const int t = i >> 7;
        const int k2 = i & 127;
        const int k32 = k2 >> 4;
        const int kk4 = (k2 >> 2) & 3;
        const int ksub = k2 & 3;
        uint32_t h2_u32 = 0u;
        if (t < rows) {
            const float2 lv = __ldg(reinterpret_cast<const float2*>(lo_f32 + (size_t) t * 256u) + k2);
            const __half2 hv = __float22half2_rn(lv);
            h2_u32 = *reinterpret_cast<const uint32_t*>(&hv);
        }
        s_lo_h2[k32 * 4 + ksub][t * 4 + kk4] = h2_u32;
    }
    __syncthreads();

    const int c = warp >> 1;
    const int hd = warp & 1;
    const int d_loc0 = (hd << 4) + r_in8;
    const int d_loc1 = d_loc0 + 8;
    const uint4* const wrow0 = reinterpret_cast<const uint4*>(w_up + ((size_t) c * (size_t) n_embd + (size_t) (d0 + d_loc0)) * 256u);
    const uint4* const wrow1 = reinterpret_cast<const uint4*>(w_up + ((size_t) c * (size_t) n_embd + (size_t) (d0 + d_loc1)) * 256u);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    uint4 q0_cur = __ldcs(wrow0 + k4);
    uint4 q1_cur = __ldcs(wrow1 + k4);
#pragma unroll 2
    for (int k32 = 0; k32 < 8; ++k32) {
        uint4 q0_nxt, q1_nxt;
        if (k32 < 7) {
            q0_nxt = __ldcs(wrow0 + ((k32 + 1) << 2) + k4);
            q1_nxt = __ldcs(wrow1 + ((k32 + 1) << 2) + k4);
        }
        const int sb = k32 << 2;
        q4_hmma_m16n8k8_f32_sm75(g0, g1, g2, g3, q4_bf16x2_to_f16x2(q0_cur.x), q4_bf16x2_to_f16x2(q1_cur.x), s_lo_h2[sb + 0][lane]);
        q4_hmma_m16n8k8_f32_sm75(g0, g1, g2, g3, q4_bf16x2_to_f16x2(q0_cur.y), q4_bf16x2_to_f16x2(q1_cur.y), s_lo_h2[sb + 1][lane]);
        q4_hmma_m16n8k8_f32_sm75(g0, g1, g2, g3, q4_bf16x2_to_f16x2(q0_cur.z), q4_bf16x2_to_f16x2(q1_cur.z), s_lo_h2[sb + 2][lane]);
        q4_hmma_m16n8k8_f32_sm75(g0, g1, g2, g3, q4_bf16x2_to_f16x2(q0_cur.w), q4_bf16x2_to_f16x2(q1_cur.w), s_lo_h2[sb + 3][lane]);
        if (k32 < 7) { q0_cur = q0_nxt; q1_cur = q1_nxt; }
    }

    const int t0 = k4 << 1;
    const int t1 = t0 + 1;
    if (t0 < rows) {
        const size_t xbase0 = ((size_t) t0 * 4u + (size_t) c) * (size_t) n_embd + (size_t) d0;
        s_mix[c][t0][d_loc0] = __ldg(xn + xbase0 + (size_t) d_loc0) * q4_sigmoid(g0);
        s_mix[c][t0][d_loc1] = __ldg(xn + xbase0 + (size_t) d_loc1) * q4_sigmoid(g2);
    }
    if (t1 < rows) {
        const size_t xbase1 = ((size_t) t1 * 4u + (size_t) c) * (size_t) n_embd + (size_t) d0;
        s_mix[c][t1][d_loc0] = __ldg(xn + xbase1 + (size_t) d_loc0) * q4_sigmoid(g1);
        s_mix[c][t1][d_loc1] = __ldg(xn + xbase1 + (size_t) d_loc1) * q4_sigmoid(g3);
    }
    __syncthreads();

    if (warp < rows) {
        const float val = 0.25f * ((s_mix[0][warp][lane] + s_mix[1][warp][lane]) +
                                   (s_mix[2][warp][lane] + s_mix[3][warp][lane]));
        mixed[(size_t) warp * (size_t) n_embd + (size_t) (d0 + lane)] = val;
        if constexpr (QUANT) {
            q8_put(mixed_xq + (size_t) warp * (size_t) (n_embd >> 5), d0 + lane, val);
        }
    }
#else
    (void) w_up; (void) lo_f32; (void) xn; (void) mixed; (void) mixed_xq; (void) n_embd; (void) rows;
#endif
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512, 1)
q4_gr_up_bf16_32c_sm75_kernel(const uint16_t* __restrict__ w_up, const float* __restrict__ lo_f32,
                              const float* __restrict__ xn, float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                              int n_embd, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    // 9,216 B + 1,024 B = 10,240 B SMEM (zero-bank-conflict LDS.128 across kl=0..7!)
    __shared__ float s_lo[MAX_T][8][36];
    __shared__ float s_mix[MAX_T][32];

    const int d0   = blockIdx.x << 5;   // 32 consecutive columns = 1 exact Q8_1 block
    const int tid  = threadIdx.x;       // 0..511
    const int warp = tid >> 5;          // 0..15 (each warp computes 2 columns)
    const int lane = tid & 31;          // 0..31

    const int total = rows * 256;
    for (int i = tid; i < total; i += 512) {
        const int t = i >> 8;
        const int k = i & 255;
        if (hc == 4) {
            const int quarter = k >> 6;
            const int kl_s    = (k >> 3) & 7;
            const int el      = k & 7;
            s_lo[t][kl_s][(quarter << 3) | el] = __ldg(lo_f32 + i);
        } else {
            s_lo[t][k & 7][k >> 3] = __ldg(lo_f32 + i);
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / float(hc);
    if (hc == 4) {
        const int c  = lane >> 3;       // 0..3 (all 4 HC streams in parallel!)
        const int kl = lane & 7;        // 0..7 (8 contiguous 16B uint4 lanes = 128B sector-coalesced!)
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            const int d_loc = warp * 2 + ci;
            const int d     = d0 + d_loc;
            const uint4* wrow = reinterpret_cast<const uint4*>(
                w_up + ((size_t) c * (size_t) n_embd + (size_t) d) * 256u);
            const uint4 q0 = __ldcs(wrow + kl + 0);
            const uint4 q1 = __ldcs(wrow + kl + 8);
            const uint4 q2 = __ldcs(wrow + kl + 16);
            const uint4 q3 = __ldcs(wrow + kl + 24);

            float dp[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) dp[t] = 0.0f;

            {
                const float w0  = __uint_as_float(q0.x << 16),        w1  = __uint_as_float(q0.x & 0xffff0000u);
                const float w2  = __uint_as_float(q0.y << 16),        w3  = __uint_as_float(q0.y & 0xffff0000u);
                const float w4  = __uint_as_float(q0.z << 16),        w5  = __uint_as_float(q0.z & 0xffff0000u);
                const float w6  = __uint_as_float(q0.w << 16),        w7  = __uint_as_float(q0.w & 0xffff0000u);
                const float w8  = __uint_as_float(q1.x << 16),        w9  = __uint_as_float(q1.x & 0xffff0000u);
                const float w10 = __uint_as_float(q1.y << 16),        w11 = __uint_as_float(q1.y & 0xffff0000u);
                const float w12 = __uint_as_float(q1.z << 16),        w13 = __uint_as_float(q1.z & 0xffff0000u);
                const float w14 = __uint_as_float(q1.w << 16),        w15 = __uint_as_float(q1.w & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const float4* lp = reinterpret_cast<const float4*>(s_lo[t][kl]);
                        const float4 v0 = lp[0];
                        const float4 v1 = lp[1];
                        const float4 v2 = lp[2];
                        const float4 v3 = lp[3];
                        float s = dp[t];
                        s = fmaf(w0,  v0.x, s); s = fmaf(w1,  v0.y, s); s = fmaf(w2,  v0.z, s); s = fmaf(w3,  v0.w, s);
                        s = fmaf(w4,  v1.x, s); s = fmaf(w5,  v1.y, s); s = fmaf(w6,  v1.z, s); s = fmaf(w7,  v1.w, s);
                        s = fmaf(w8,  v2.x, s); s = fmaf(w9,  v2.y, s); s = fmaf(w10, v2.z, s); s = fmaf(w11, v2.w, s);
                        s = fmaf(w12, v3.x, s); s = fmaf(w13, v3.y, s); s = fmaf(w14, v3.z, s); s = fmaf(w15, v3.w, s);
                        dp[t] = s;
                    }
                }
            }
            {
                const float w0  = __uint_as_float(q2.x << 16),        w1  = __uint_as_float(q2.x & 0xffff0000u);
                const float w2  = __uint_as_float(q2.y << 16),        w3  = __uint_as_float(q2.y & 0xffff0000u);
                const float w4  = __uint_as_float(q2.z << 16),        w5  = __uint_as_float(q2.z & 0xffff0000u);
                const float w6  = __uint_as_float(q2.w << 16),        w7  = __uint_as_float(q2.w & 0xffff0000u);
                const float w8  = __uint_as_float(q3.x << 16),        w9  = __uint_as_float(q3.x & 0xffff0000u);
                const float w10 = __uint_as_float(q3.y << 16),        w11 = __uint_as_float(q3.y & 0xffff0000u);
                const float w12 = __uint_as_float(q3.z << 16),        w13 = __uint_as_float(q3.z & 0xffff0000u);
                const float w14 = __uint_as_float(q3.w << 16),        w15 = __uint_as_float(q3.w & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const float4* lp = reinterpret_cast<const float4*>(s_lo[t][kl] + 16);
                        const float4 v0 = lp[0];
                        const float4 v1 = lp[1];
                        const float4 v2 = lp[2];
                        const float4 v3 = lp[3];
                        float s = dp[t];
                        s = fmaf(w0,  v0.x, s); s = fmaf(w1,  v0.y, s); s = fmaf(w2,  v0.z, s); s = fmaf(w3,  v0.w, s);
                        s = fmaf(w4,  v1.x, s); s = fmaf(w5,  v1.y, s); s = fmaf(w6,  v1.z, s); s = fmaf(w7,  v1.w, s);
                        s = fmaf(w8,  v2.x, s); s = fmaf(w9,  v2.y, s); s = fmaf(w10, v2.z, s); s = fmaf(w11, v2.w, s);
                        s = fmaf(w12, v3.x, s); s = fmaf(w13, v3.y, s); s = fmaf(w14, v3.z, s); s = fmaf(w15, v3.w, s);
                        dp[t] = s;
                    }
                }
            }
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    float s = dp[t];
                    s += __shfl_xor_sync(0xffffffffu, s, 4);
                    s += __shfl_xor_sync(0xffffffffu, s, 2);
                    s += __shfl_xor_sync(0xffffffffu, s, 1);
                    if (kl == t) g_mine = s;
                }
            }
            float term = 0.0f;
            if (kl < rows) {
                const float xv = __ldg(xn + ((size_t) kl * 4u + (size_t) c) * (size_t) n_embd + (size_t) d);
                term = xv * q4_sigmoid(g_mine);
            }
            term += __shfl_xor_sync(0xffffffffu, term, 16);
            term += __shfl_xor_sync(0xffffffffu, term, 8);
            if (c == 0 && kl < rows) {
                s_mix[kl][d_loc] = term * 0.25f;
            }
        }
    } else {
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            const int d_loc = warp * 2 + ci;
            const int d     = d0 + d_loc;
            float mix_lane = 0.0f;
            for (int c = 0; c < hc; ++c) {
                const uint4* wrow = reinterpret_cast<const uint4*>(w_up + ((size_t) c * n_embd + (size_t) d) * 256u);
                const uint4 wv = __ldcs(wrow + lane);
                const float w0 = __uint_as_float(wv.x << 16);
                const float w1 = __uint_as_float(wv.x & 0xffff0000u);
                const float w2 = __uint_as_float(wv.y << 16);
                const float w3 = __uint_as_float(wv.y & 0xffff0000u);
                const float w4 = __uint_as_float(wv.z << 16);
                const float w5 = __uint_as_float(wv.z & 0xffff0000u);
                const float w6 = __uint_as_float(wv.w << 16);
                const float w7 = __uint_as_float(wv.w & 0xffff0000u);
                float g_mine = 0.0f;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        float dp = 0.0f;
                        dp = fmaf(w0, s_lo[t][0][lane], dp);
                        dp = fmaf(w1, s_lo[t][1][lane], dp);
                        dp = fmaf(w2, s_lo[t][2][lane], dp);
                        dp = fmaf(w3, s_lo[t][3][lane], dp);
                        dp = fmaf(w4, s_lo[t][4][lane], dp);
                        dp = fmaf(w5, s_lo[t][5][lane], dp);
                        dp = fmaf(w6, s_lo[t][6][lane], dp);
                        dp = fmaf(w7, s_lo[t][7][lane], dp);
                        const float gt = warp_sum(dp);
                        if (lane == t) g_mine = gt;
                    }
                }
                if (lane < rows) {
                    const float xv = __ldg(xn + ((size_t) lane * hc + c) * n_embd + (size_t) d);
                    mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
                }
            }
            if (lane < rows) {
                s_mix[lane][d_loc] = mix_lane * inv_hc;
            }
        }
    }
    __syncthreads();

    if (warp < rows) {
        const float y = s_mix[warp][lane];
        mixed[(size_t) warp * n_embd + (size_t) (d0 + lane)] = y;
        if constexpr (QUANT) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, y);
        }
    }
}

// ---- 6D. Fused MoE Combine (Shared Gate + Routed Sum) + GR Tail Write (+ Optional DFlash2 Tap) ----

template <bool HAS_TAP>
__global__ void __launch_bounds__(128)
q4_moe_combine_gr_write_kernel(float* r,
                               const float* fo,
                               const float* sg,
                               const float* d,
                               const float* w,
                               const float* __restrict__ down_scale,
                               const int32_t* ids,
                               const float* inject,
                               float* tap_out,
                               int64_t tap_stride,
                               int n_embd, int n_used, int hc) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const int t = blockIdx.y;
    const size_t first = (size_t) t * (size_t) n_used;

    float fo_i = fo[(size_t) t * (size_t) n_embd + (size_t) i] * q4_sigmoid(sg[t]);
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + k];
        if (down_scale) wk *= down_scale[ids[first + k]];
        s += wk * d[(first + k) * (size_t) n_embd + (size_t) i];
    }
    fo_i += s;

    float tap_s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
        float* rp = r + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd + (size_t) i;
        const float rv = fmaf(fo_i, gw, *rp);
        *rp = rv;
        if constexpr (HAS_TAP) tap_s += rv;
    }
    if constexpr (HAS_TAP) {
        tap_out[(size_t) t * (size_t) tap_stride + (size_t) i] = tap_s / float(hc);
    }
}

__global__ void __launch_bounds__(256)
q4_mul_sigmoid_q8_1_kernel(const float* att, const float* qg, QB* q8, int head_dim, int n_head) {
    pdl_trigger();
    pdl_wait();
    const int d_inner = n_head * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d_inner) return;
    const int t = blockIdx.y;
    const int h = idx / head_dim;
    const int d = idx - h * head_dim;
    const size_t att_i = (size_t) t * (size_t) d_inner + (size_t) idx;
    const size_t g_i = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * head_dim) + (size_t) head_dim + (size_t) d;
    const float y = att[att_i] * q4_sigmoid(qg[g_i]);
    q8_put(q8 + (size_t) t * (size_t) (d_inner >> 5), idx, y);
}

}  // namespace

// ---- Host Launch Wrappers ----

// M8 bit1: Fused 128-bit float4 attention output gate + 0-ULP planar i8m quantization.
// Grid=(n_head, rows), Block=256 (or head_dim/4 when <=256); 8 consecutive lanes = 1 32-elem i8m block.
template <bool WRITE_ATT>
__global__ void __launch_bounds__(256)
q4_mul_sigmoid_i8m_v4_kernel(float* __restrict__ att, const float* __restrict__ qg,
                             void* __restrict__ out_i8m, int head_dim, int n_head, int rows) {
    const int h   = (int) blockIdx.x;
    const int t   = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int l8  = tid & 7;
    const int d_inner = n_head * head_dim;
    const int h4 = head_dim >> 2;
    const size_t att_base4 = ((size_t) t * (size_t) d_inner + (size_t) h * (size_t) head_dim) >> 2;
    const size_t qg_base4  = (((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * head_dim) + (size_t) head_dim) >> 2;
    const size_t total_elems = (size_t) rows * (size_t) d_inner;
    uint32_t* const i8_q  = reinterpret_cast<uint32_t*>(out_i8m) + att_base4;
    float* const    d_all = reinterpret_cast<float*>(reinterpret_cast<char*>(out_i8m) + total_elems);
    const size_t    blk_base = ((size_t) t * (size_t) d_inner + (size_t) h * (size_t) head_dim) >> 5;
    float* const    i8_d  = d_all + blk_base;
    float* const    i8_ds = d_all + (total_elems >> 5) + blk_base;

    float4* const a4       = reinterpret_cast<float4*>(att) + att_base4;
    const float4* const g4 = reinterpret_cast<const float4*>(qg) + qg_base4;

    for (int j4 = tid; j4 < h4; j4 += (int) blockDim.x) {
        const float4 av = __ldg(a4 + j4);
        const float4 gv = __ldg(g4 + j4);
        float4 o;
        o.x = av.x * q4_sigmoid(gv.x);
        o.y = av.y * q4_sigmoid(gv.y);
        o.z = av.z * q4_sigmoid(gv.z);
        o.w = av.w * q4_sigmoid(gv.w);
        if constexpr (WRITE_ATT) a4[j4] = o;
        float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d_inv = 127.0f / amax;
        const int c0 = amax == 0.0f ? 0 : (int) roundf(o.x * d_inv);
        const int c1 = amax == 0.0f ? 0 : (int) roundf(o.y * d_inv);
        const int c2 = amax == 0.0f ? 0 : (int) roundf(o.z * d_inv);
        const int c3 = amax == 0.0f ? 0 : (int) roundf(o.w * d_inv);
        int sum = c0 + c1 + c2 + c3;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        i8_q[j4] = (uint32_t) (c0 & 255) | ((uint32_t) (c1 & 255) << 8)
                 | ((uint32_t) (c2 & 255) << 16) | ((uint32_t) (c3 & 255) << 24);
        if (l8 == 0) {
            const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            i8_d[j4 >> 3]  = scale;
            i8_ds[j4 >> 3] = scale * (float) sum;
        }
    }
}

// QUANT_MODE: 0 = FP32 only, 1 = Q8_1 blocks (decode), 2 = planar i8m (prompt, 0-ULP identical to i8m_quantize4_kernel).
template<bool WRITE_PREV, int QUANT_MODE = 1>
__global__ void __launch_bounds__(256)
q4_gr_norm_v4_sm75_kernel(float* r, const float* block_out,
                          const float* prev_inject, const float* __restrict__ w_norm,
                          float* xn, void* xq,
                          int hc, int rows, float eps) {
    // Specialized vectorized float4 path for n_embd == 2048 (256 threads * 2 float4 = 2048 floats).
    // 8 consecutive lanes form one 32-element block (3-step sub-warp shuffle, 32-bit packed qs store).
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = ((size_t) t * hc + c) * 2048u;
    float4* r4 = reinterpret_cast<float4*>(r + row_off);
    float4* xn4 = reinterpret_cast<float4*>(xn + row_off);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + (size_t) c * 2048u);

    float gw = 0.0f;
    const float4* bo4 = nullptr;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_sigmoid(prev_inject[(size_t) t * hc + c] / float(hc));
        bo4 = reinterpret_cast<const float4*>(block_out + (size_t) t * 2048u);
    }

    float4 v0 = r4[tid];
    float4 v1 = r4[tid + 256];
    if constexpr (WRITE_PREV) {
        const float4 b0 = bo4[tid];
        const float4 b1 = bo4[tid + 256];
        v0.x = fmaf(b0.x, gw, v0.x); v0.y = fmaf(b0.y, gw, v0.y);
        v0.z = fmaf(b0.z, gw, v0.z); v0.w = fmaf(b0.w, gw, v0.w);
        v1.x = fmaf(b1.x, gw, v1.x); v1.y = fmaf(b1.y, gw, v1.y);
        v1.z = fmaf(b1.z, gw, v1.z); v1.w = fmaf(b1.w, gw, v1.w);
        r4[tid] = v0;
        r4[tid + 256] = v1;
    }
    const float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                     fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
    const float total_ss = block_sum_256(ss, part);
    const float inv = rsqrtf(total_ss * (1.0f / 2048.0f) + eps);
    QB* q_base = nullptr;
    uint32_t* i8_q = nullptr;
    float* i8_d = nullptr;
    float* i8_ds = nullptr;
    if constexpr (QUANT_MODE == 1) {
        q_base = reinterpret_cast<QB*>(xq) + ((size_t) t * hc + c) * 64u;
    } else if constexpr (QUANT_MODE == 2) {
        const size_t total_elems = (size_t) rows * (size_t) hc * 2048u;
        i8_q  = reinterpret_cast<uint32_t*>(xq) + (size_t) b * 512u;
        float* d_all = reinterpret_cast<float*>(reinterpret_cast<char*>(xq) + total_elems);
        i8_d  = d_all + (size_t) b * 64u;
        i8_ds = d_all + (total_elems >> 5) + (size_t) b * 64u;
    }
    const int l8 = tid & 7;

    auto emit4 = [&](int j4, float4 v) {
        const float4 w = __ldg(wn4 + j4);
        float4 o;
        o.x = v.x * inv * w.x; o.y = v.y * inv * w.y;
        o.z = v.z * inv * w.z; o.w = v.w * inv * w.w;
        xn4[j4] = o;
        if constexpr (QUANT_MODE == 1) {
            float amx = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, off, 8));
            const float d = amx * (1.0f / 127.0f);
            const float id = amx > 0.0f ? (127.0f / amx) : 0.0f;
            const int q0 = max(-127, min(127, __float2int_rn(o.x * id)));
            const int q1 = max(-127, min(127, __float2int_rn(o.y * id)));
            const int q2 = max(-127, min(127, __float2int_rn(o.z * id)));
            const int q3 = max(-127, min(127, __float2int_rn(o.w * id)));
            int s = q0 + q1 + q2 + q3;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off, 8);
            QB& blk = q_base[j4 >> 3];
            const uint32_t packed = (uint32_t)(uint8_t)(int8_t)q0
                                  | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                                  | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                                  | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
            memcpy(blk.qs + l8 * 4, &packed, 4);
            if (l8 == 0) blk.ds = __halves2half2(__float2half(d), __float2half(d * (float) s));
        } else if constexpr (QUANT_MODE == 2) {
            float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float d_inv = 127.0f / amax;
            const int c0 = amax == 0.0f ? 0 : (int) roundf(o.x * d_inv);
            const int c1 = amax == 0.0f ? 0 : (int) roundf(o.y * d_inv);
            const int c2 = amax == 0.0f ? 0 : (int) roundf(o.z * d_inv);
            const int c3 = amax == 0.0f ? 0 : (int) roundf(o.w * d_inv);
            int sum = c0 + c1 + c2 + c3;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            i8_q[j4] = (uint32_t)(c0 & 255) | ((uint32_t)(c1 & 255) << 8) |
                       ((uint32_t)(c2 & 255) << 16) | ((uint32_t)(c3 & 255) << 24);
            if (l8 == 0) {
                const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
                i8_d[j4 >> 3]  = scale;
                i8_ds[j4 >> 3] = scale * (float) sum;
            }
        }
    };
    emit4(tid, v0);
    emit4(tid + 256, v1);
}

// Shale v0.5 D2-3: Multi-CTA vectorized float4 GR gate_mean (+ optional Q8_1 quant) for n_embd == 2048, hc == 4.
// Grid: (8, rows), Block: 64 threads (64 * 4 = 256 elems = 8 Q8_1 blocks per CTA, 0 barriers, 128-bit LDG/STG).
template<bool QUANT>
__global__ void __launch_bounds__(64, 8)
q4_gr_gate_mean_v4_multi_sm75_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                     float* __restrict__ mixed, QB* __restrict__ mixed_xq) {
    const int t = (int) blockIdx.y;
    const int j4 = (int) blockIdx.x * 64 + (int) threadIdx.x; // 0..511
    const int l8 = (int) threadIdx.x & 7;
    const float4* xn4   = reinterpret_cast<const float4*>(xn   + (size_t) t * 4u * 2048u);
    const float4* gate4 = reinterpret_cast<const float4*>(gate + (size_t) t * 4u * 2048u);
    float4* out4        = reinterpret_cast<float4*>(mixed      + (size_t) t * 2048u);

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const size_t idx4 = (size_t) c * 512u + (size_t) j4;
        const float4 x = __ldg(xn4   + idx4);
        const float4 g = __ldg(gate4 + idx4);
        acc.x = fmaf(x.x, q4_sigmoid(g.x), acc.x);
        acc.y = fmaf(x.y, q4_sigmoid(g.y), acc.y);
        acc.z = fmaf(x.z, q4_sigmoid(g.z), acc.z);
        acc.w = fmaf(x.w, q4_sigmoid(g.w), acc.w);
    }
    float4 o;
    o.x = acc.x * 0.25f;
    o.y = acc.y * 0.25f;
    o.z = acc.z * 0.25f;
    o.w = acc.w * 0.25f;
    out4[j4] = o;
    if constexpr (QUANT) {
        float amx = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, off, 8));
        const float d = amx * (1.0f / 127.0f);
        const float id = amx > 0.0f ? (127.0f / amx) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(o.x * id)));
        const int q1 = max(-127, min(127, __float2int_rn(o.y * id)));
        const int q2 = max(-127, min(127, __float2int_rn(o.z * id)));
        const int q3 = max(-127, min(127, __float2int_rn(o.w * id)));
        int s = q0 + q1 + q2 + q3;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off, 8);
        QB& blk = mixed_xq[(size_t) t * 64u + (size_t) (j4 >> 3)];
        const uint32_t packed = (uint32_t)(uint8_t)(int8_t)q0
                              | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                              | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                              | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
        memcpy(blk.qs + l8 * 4, &packed, 4);
        if (l8 == 0) blk.ds = __halves2half2(__float2half(d), __float2half(d * (float) s));
    }
}

// Vectorized float4 gated stream mean for n_embd == 2048, hc == 4, with optional FP16 xn/gate read, FP16 mixed cache write,
// skipped FP32 mixed write, and 0-ULP fused planar i8m quantization.
template<bool QUANT_I8M, bool XN_F16 = false, bool WRITE_F16 = false, bool WRITE_F32 = true, bool GATE_F16 = false>
__global__ void __launch_bounds__(256)
q4_gr_gate_mean_v4_sm75_kernel(const void* __restrict__ xn, const void* __restrict__ gate,
                               float* __restrict__ mixed, void* __restrict__ mixed_i8m,
                               __half* __restrict__ mixed_f16, int rows) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int l8 = tid & 7;
    const float4* xn4     = XN_F16 ? nullptr : reinterpret_cast<const float4*>(reinterpret_cast<const float*>(xn) + (size_t) t * 4u * 2048u);
    const uint2*  xn_h4   = XN_F16 ? reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(xn) + (size_t) t * 4u * 2048u) : nullptr;
    const float4* gate4   = GATE_F16 ? nullptr : reinterpret_cast<const float4*>(reinterpret_cast<const float*>(gate) + (size_t) t * 4u * 2048u);
    const uint2*  gate_h4 = GATE_F16 ? reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(gate) + (size_t) t * 4u * 2048u) : nullptr;
    float4* out4          = WRITE_F32 ? reinterpret_cast<float4*>(mixed + (size_t) t * 2048u) : nullptr;
    uint2*  out_h4        = WRITE_F16 ? reinterpret_cast<uint2*>(mixed_f16 + (size_t) t * 2048u) : nullptr;

    uint32_t* i8_q = nullptr;
    float* i8_d = nullptr;
    float* i8_ds = nullptr;
    if constexpr (QUANT_I8M) {
        const size_t total_elems = (size_t) rows * 2048u;
        i8_q  = reinterpret_cast<uint32_t*>(mixed_i8m) + (size_t) t * 512u;
        float* d_all = reinterpret_cast<float*>(reinterpret_cast<char*>(mixed_i8m) + total_elems);
        i8_d  = d_all + (size_t) t * 64u;
        i8_ds = d_all + (total_elems >> 5) + (size_t) t * 64u;
    }

    auto emit4 = [&](int j4) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const size_t idx4 = (size_t) c * 512u + (size_t) j4;
            float4 x;
            if constexpr (XN_F16) {
                const uint2 h = __ldg(xn_h4 + idx4);
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
                x = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                x = __ldg(xn4 + idx4);
            }
            float4 g;
            if constexpr (GATE_F16) {
                const uint2 gh = __ldg(gate_h4 + idx4);
                const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gh.x));
                const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gh.y));
                g = make_float4(g01.x, g01.y, g23.x, g23.y);
            } else {
                g = __ldg(gate4 + idx4);
            }
            acc.x = fmaf(x.x, q4_sigmoid(g.x), acc.x);
            acc.y = fmaf(x.y, q4_sigmoid(g.y), acc.y);
            acc.z = fmaf(x.z, q4_sigmoid(g.z), acc.z);
            acc.w = fmaf(x.w, q4_sigmoid(g.w), acc.w);
        }
        float4 o;
        o.x = acc.x * 0.25f;
        o.y = acc.y * 0.25f;
        o.z = acc.z * 0.25f;
        o.w = acc.w * 0.25f;
        if constexpr (WRITE_F32) out4[j4] = o;
        if constexpr (WRITE_F16) {
            const __half2 h01 = __float22half2_rn(make_float2(o.x, o.y));
            const __half2 h23 = __float22half2_rn(make_float2(o.z, o.w));
            out_h4[j4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                    *reinterpret_cast<const uint32_t*>(&h23));
        }
        if constexpr (QUANT_I8M) {
            float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float d_inv = 127.0f / amax;
            const int c0 = amax == 0.0f ? 0 : (int) roundf(o.x * d_inv);
            const int c1 = amax == 0.0f ? 0 : (int) roundf(o.y * d_inv);
            const int c2 = amax == 0.0f ? 0 : (int) roundf(o.z * d_inv);
            const int c3 = amax == 0.0f ? 0 : (int) roundf(o.w * d_inv);
            int sum = c0 + c1 + c2 + c3;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            i8_q[j4] = (uint32_t)(c0 & 255) | ((uint32_t)(c1 & 255) << 8) |
                       ((uint32_t)(c2 & 255) << 16) | ((uint32_t)(c3 & 255) << 24);
            if (l8 == 0) {
                const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
                i8_d[j4 >> 3]  = scale;
                i8_ds[j4 >> 3] = scale * (float) sum;
            }
        }
    };
    emit4(tid);
    emit4(tid + 256);
}

static bool q4_decode_v02_sm75_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DECODE_V02_SM75");
        if (v != nullptr && v[0] != '\0' && std::atoi(v) == 0) return false;
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        return major == 7 && minor == 5;
    }();
    return on;
}

void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream, void* i8m_xq) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_norm_quant: quantized path requires n_embd % 32 == 0");
    if (xq) {
        const int min_r = strata::kernels::q8_dense_soa_enabled() ? 1 : 2;
        if (rows >= min_r && n_embd == 2048 && q4_decode_v02_sm75_on()) {
            q4_gr_norm_v4_sm75_kernel<false, 1><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
                const_cast<float*>(r), nullptr, nullptr, w_norm, xn, xq, hc, rows, eps);
        } else {
            launch_pdl(q4_gr_norm_kernel<false, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                       const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) xq,
                       n_embd, hc, eps);
        }
    } else if (i8m_xq && n_embd == 2048) {
        q4_gr_norm_v4_sm75_kernel<false, 2><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
            const_cast<float*>(r), nullptr, nullptr, w_norm, xn, i8m_xq, hc, rows, eps);
    } else {
        const int min_r = strata::kernels::q8_dense_soa_enabled() ? 1 : 2;
        if (rows >= min_r && n_embd == 2048 && q4_decode_v02_sm75_on() && fattn_q8_sm75_enabled()) {
            q4_gr_norm_v4_sm75_kernel<false, 0><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
                const_cast<float*>(r), nullptr, nullptr, w_norm, xn, nullptr, hc, rows, eps);
        } else {
            launch_pdl(q4_gr_norm_kernel<false, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                       const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) nullptr,
                       n_embd, hc, eps);
        }
    }
    launched("q4_gr_norm_quant");
}

void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    launch_pdl(q4_gr_write_kernel, dim3(rows * hc), dim3(256), 0, cs(stream), r, block_out, inject, n_embd, hc);
    launched("q4_gr_write");
}

void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream, void* i8m_xq) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_write_norm_quant: quantized path requires n_embd % 32 == 0");
    if (xq) {
        const int min_r = strata::kernels::q8_dense_soa_enabled() ? 1 : 2;
        if (rows >= min_r && n_embd == 2048 && q4_decode_v02_sm75_on()) {
            q4_gr_norm_v4_sm75_kernel<true, 1><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
                r, block_out, prev_inject, w_norm, xn, xq, hc, rows, eps);
        } else {
            launch_pdl(q4_gr_norm_kernel<true, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                       r, block_out, prev_inject, w_norm, xn, (QB*) xq, n_embd, hc, eps);
        }
    } else if (i8m_xq && n_embd == 2048) {
        q4_gr_norm_v4_sm75_kernel<true, 2><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
            r, block_out, prev_inject, w_norm, xn, i8m_xq, hc, rows, eps);
    } else {
        const int min_r = strata::kernels::q8_dense_soa_enabled() ? 1 : 2;
        if (rows >= min_r && n_embd == 2048 && q4_decode_v02_sm75_on() && fattn_q8_sm75_enabled()) {
            q4_gr_norm_v4_sm75_kernel<true, 0><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
                r, block_out, prev_inject, w_norm, xn, nullptr, hc, rows, eps);
        } else {
            launch_pdl(q4_gr_norm_kernel<true, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                       r, block_out, prev_inject, w_norm, xn, (QB*) nullptr, n_embd, hc, eps);
        }
    }
    launched("q4_gr_write_norm_quant");
}

// Fused GR SiLU (+ optional split of inject) with 0-ULP planar i8m quantization (bit-identical to q4_gr_silu_kernel + i8m_quantize4_kernel).
template <bool SPLIT>
__global__ void __launch_bounds__(256)
q4_gr_silu_i8m_kernel(const float* __restrict__ in, float* __restrict__ lo, void* __restrict__ lo_i8m,
                      float* __restrict__ inject, int hc_lr, int hc, int rows) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const float inv_hc = 1.0f / float(hc);
    const float* const src = SPLIT ? (in + (size_t) t * (size_t) (hc_lr + hc)) : (lo + (size_t) t * (size_t) hc_lr);
    float* const dst = lo ? (lo + (size_t) t * (size_t) hc_lr) : nullptr;

    if constexpr (SPLIT) {
        if (tid < hc && inject != nullptr) {
            inject[(size_t) t * (size_t) hc + (size_t) tid] = src[hc_lr + tid];
        }
    }

    const size_t total_elems = (size_t) rows * (size_t) hc_lr;
    uint32_t* const i8_q  = reinterpret_cast<uint32_t*>(lo_i8m) + ((size_t) t * (size_t) hc_lr >> 2);
    float* const    d_all = reinterpret_cast<float*>(reinterpret_cast<char*>(lo_i8m) + total_elems);
    float* const    i8_d  = d_all + (size_t) t * (size_t) (hc_lr >> 5);
    float* const    i8_ds = d_all + (total_elems >> 5) + (size_t) t * (size_t) (hc_lr >> 5);

    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + tid;
        const bool active = k < hc_lr;
        float y = 0.0f;
        if (active) {
            const float v = src[k] * inv_hc;
            y = v * q4_sigmoid(v);
            if (dst) dst[k] = y;
        }
        float amax = fabsf(y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d_inv = 127.0f / amax;
        const int c = amax == 0.0f ? 0 : (int) roundf(y * d_inv);
        int sum = c;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const int c1 = __shfl_down_sync(0xffffffffu, c, 1);
        const int c2 = __shfl_down_sync(0xffffffffu, c, 2);
        const int c3 = __shfl_down_sync(0xffffffffu, c, 3);
        if (active && (lane & 3) == 0) {
            i8_q[k >> 2] = (uint32_t) (c & 255) | ((uint32_t) (c1 & 255) << 8)
                         | ((uint32_t) (c2 & 255) << 16) | ((uint32_t) (c3 & 255) << 24);
        }
        if (active && lane == 0) {
            const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            i8_d[k >> 5]  = scale;
            i8_ds[k >> 5] = scale * (float) sum;
        }
    }
}

__device__ __forceinline__ float4 q4_ld_cs_f4(const float4* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 q4_ld_cs_u2(const uint2* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void q4_st_cs_f4(float4* ptr, float4 v) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ uint4 q4_pack8_f32_to_u4(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
    const __half2 h0 = __float22half2_rn(make_float2(v0, v1));
    const __half2 h1 = __float22half2_rn(make_float2(v2, v3));
    const __half2 h2 = __float22half2_rn(make_float2(v4, v5));
    const __half2 h3 = __float22half2_rn(make_float2(v6, v7));
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}

// M11: Fused optional residual write + per-stream RMSNorm writing FP16 xn_f16 [rows, 4, 2048] directly (cuts DRAM
// traffic by 52 MB/call vs FP32+i8m) + L1-resident 4-row inject dot product partials [rows, 4, 4] from Q8_0 SoA or BF16.
template<bool WRITE_PREV, bool BO_F16 = false, bool W_BF16 = false>
__global__ void __launch_bounds__(256)
q4_gr_norm_v4_f16_inj4_sm75_kernel(float* r, const void* block_out,
                                   const float* prev_inject, const float* __restrict__ w_norm,
                                   __half* __restrict__ xn_f16,
                                   const uint8_t* __restrict__ w_inj_qs,
                                   const uint16_t* __restrict__ w_inj_d,
                                   float* __restrict__ inj_part,
                                   float eps) {
    __shared__ float part[8];
    __shared__ float s_inj[4][8];
    const int b    = blockIdx.x;
    const int t    = b >> 2;
    const int c    = b & 3;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = (size_t) b * 2048u;
    float4* const r4       = reinterpret_cast<float4*>(r + row_off);
    uint2* const  xn_h4    = reinterpret_cast<uint2*>(xn_f16 + row_off);
    const float4* const wn4 = reinterpret_cast<const float4*>(w_norm + (size_t) c * 2048u);

    float4 v0 = r4[tid];
    float4 v1 = r4[tid + 256];
    if constexpr (WRITE_PREV) {
        const float gw = 2.0f * q4_sigmoid(prev_inject[(size_t) t * 4u + (size_t) c] * 0.25f);
        float4 b0, b1;
        if constexpr (BO_F16) {
            const uint2* const boh4 = reinterpret_cast<const uint2*>(
                reinterpret_cast<const __half*>(block_out) + (size_t) t * 2048u);
            const uint2 h0 = __ldg(boh4 + tid);
            const uint2 h1 = __ldg(boh4 + tid + 256);
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h0.y));
            const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&h1.x));
            const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&h1.y));
            b0 = make_float4(f01.x, f01.y, f23.x, f23.y);
            b1 = make_float4(f45.x, f45.y, f67.x, f67.y);
        } else {
            const float4* const bo4 = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(block_out) + (size_t) t * 2048u);
            b0 = bo4[tid];
            b1 = bo4[tid + 256];
        }
        v0.x = fmaf(b0.x, gw, v0.x); v0.y = fmaf(b0.y, gw, v0.y);
        v0.z = fmaf(b0.z, gw, v0.z); v0.w = fmaf(b0.w, gw, v0.w);
        v1.x = fmaf(b1.x, gw, v1.x); v1.y = fmaf(b1.y, gw, v1.y);
        v1.z = fmaf(b1.z, gw, v1.z); v1.w = fmaf(b1.w, gw, v1.w);
        r4[tid]       = v0;
        r4[tid + 256] = v1;
    }

    const float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                     fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
    const float total_ss = block_sum_256(ss, part);
    const float inv = rsqrtf(total_ss * (1.0f / 2048.0f) + eps);

    const float4 w0 = __ldg(wn4 + tid);
    const float4 w1 = __ldg(wn4 + tid + 256);
    float4 o0, o1;
    o0.x = v0.x * inv * w0.x; o0.y = v0.y * inv * w0.y;
    o0.z = v0.z * inv * w0.z; o0.w = v0.w * inv * w0.w;
    o1.x = v1.x * inv * w1.x; o1.y = v1.y * inv * w1.y;
    o1.z = v1.z * inv * w1.z; o1.w = v1.w * inv * w1.w;

    {
        const __half2 h01 = __float22half2_rn(make_float2(o0.x, o0.y));
        const __half2 h23 = __float22half2_rn(make_float2(o0.z, o0.w));
        xn_h4[tid] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                *reinterpret_cast<const uint32_t*>(&h23));
        const __half2 h45 = __float22half2_rn(make_float2(o1.x, o1.y));
        const __half2 h67 = __float22half2_rn(make_float2(o1.z, o1.w));
        xn_h4[tid + 256] = make_uint2(*reinterpret_cast<const uint32_t*>(&h45),
                                      *reinterpret_cast<const uint32_t*>(&h67));
    }

    const int qb0 = tid >> 3;
    const int qb1 = qb0 + 32;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float acc_j;
        if constexpr (W_BF16) {
            const uint2* const w_row = reinterpret_cast<const uint2*>(
                w_inj_d + (size_t) j * 8192u + (size_t) c * 2048u);
            const uint2 q0 = __ldg(w_row + tid);
            const uint2 q1 = __ldg(w_row + tid + 256);
            const float p0 = fmaf(o0.x, __uint_as_float(q0.x << 16),
                             fmaf(o0.y, __uint_as_float(q0.x & 0xffff0000u),
                             fmaf(o0.z, __uint_as_float(q0.y << 16),
                                  o0.w * __uint_as_float(q0.y & 0xffff0000u))));
            const float p1 = fmaf(o1.x, __uint_as_float(q1.x << 16),
                             fmaf(o1.y, __uint_as_float(q1.x & 0xffff0000u),
                             fmaf(o1.z, __uint_as_float(q1.y << 16),
                                  o1.w * __uint_as_float(q1.y & 0xffff0000u))));
            acc_j = p0 + p1;
        } else {
            const uint32_t* const q_row = reinterpret_cast<const uint32_t*>(
                w_inj_qs + (size_t) j * 8192u + (size_t) c * 2048u);
            const uint32_t q0 = __ldg(q_row + tid);
            const uint32_t q1 = __ldg(q_row + tid + 256);
            const uint16_t* const d_row = w_inj_d + (size_t) j * 256u + (size_t) c * 64u;
            const float dj0 = __half2float(__ushort_as_half(__ldg(d_row + qb0)));
            const float dj1 = __half2float(__ushort_as_half(__ldg(d_row + qb1)));
            const float p0 = fmaf(o0.x, (float) (int8_t) (q0 & 0xFFu),
                             fmaf(o0.y, (float) (int8_t) ((q0 >>  8) & 0xFFu),
                             fmaf(o0.z, (float) (int8_t) ((q0 >> 16) & 0xFFu),
                                  o0.w * (float) (int8_t) ((q0 >> 24) & 0xFFu))));
            const float p1 = fmaf(o1.x, (float) (int8_t) (q1 & 0xFFu),
                             fmaf(o1.y, (float) (int8_t) ((q1 >>  8) & 0xFFu),
                             fmaf(o1.z, (float) (int8_t) ((q1 >> 16) & 0xFFu),
                                  o1.w * (float) (int8_t) ((q1 >> 24) & 0xFFu))));
            acc_j = fmaf(p0, dj0, p1 * dj1);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc_j += __shfl_xor_sync(0xffffffffu, acc_j, off);
        if (lane == 0) s_inj[j][warp] = acc_j;
    }
    __syncthreads();
    if (tid < 4) {
        const float sum = ((s_inj[tid][0] + s_inj[tid][1]) + (s_inj[tid][2] + s_inj[tid][3]))
                        + ((s_inj[tid][4] + s_inj[tid][5]) + (s_inj[tid][6] + s_inj[tid][7]));
        inj_part[(size_t) b * 4u + (size_t) tid] = sum;
    }
}

__global__ void __launch_bounds__(256)
q4_q8_soa_dequant_rows_f16_kernel(const uint8_t* __restrict__ w_soa, int n_in, int total_n_out,
                                  int row_start, int n_rows, uint16_t* __restrict__ dst_f16) {
    const int n_q8 = n_in >> 5;
    const size_t total = (size_t) n_rows * (size_t) n_q8;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t src_idx = (size_t) row_start * (size_t) n_q8 + idx;
    const uint4* const qp = reinterpret_cast<const uint4*>(w_soa + src_idx * 32u);
    const uint4 q0 = __ldg(qp);
    const uint4 q1 = __ldg(qp + 1);
    const uint16_t db = __ldg(reinterpret_cast<const uint16_t*>(w_soa + (size_t) total_n_out * (size_t) n_in) + src_idx);
    const float dw = __half2float(__ushort_as_half(db));
    uint4* const out4 = reinterpret_cast<uint4*>(reinterpret_cast<__half*>(dst_f16) + idx * 32u);
    auto emit = [&](uint32_t a, uint32_t b) -> uint4 {
        return q4_pack8_f32_to_u4(
            dw * (float) (int8_t) ((a >>  0) & 0xFFu), dw * (float) (int8_t) ((a >>  8) & 0xFFu),
            dw * (float) (int8_t) ((a >> 16) & 0xFFu), dw * (float) (int8_t) ((a >> 24) & 0xFFu),
            dw * (float) (int8_t) ((b >>  0) & 0xFFu), dw * (float) (int8_t) ((b >>  8) & 0xFFu),
            dw * (float) (int8_t) ((b >> 16) & 0xFFu), dw * (float) (int8_t) ((b >> 24) & 0xFFu));
    };
    out4[0] = emit(q0.x, q0.y);
    out4[1] = emit(q0.z, q0.w);
    out4[2] = emit(q1.x, q1.y);
    out4[3] = emit(q1.z, q1.w);
}

__global__ void __launch_bounds__(256)
q4_gr_silu_i8m_inj4_kernel(const float* __restrict__ lo, const float* __restrict__ inj_part,
                           void* __restrict__ lo_i8m, float* __restrict__ inject,
                           int hc_lr, int hc, int rows) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const float inv_hc = 1.0f / float(hc);
    const float* const src = lo + (size_t) t * (size_t) hc_lr;

    if (tid < 4 && inject != nullptr && inj_part != nullptr) {
        const float* const ip = inj_part + (size_t) t * 16u;
        inject[(size_t) t * 4u + (size_t) tid] = (ip[tid] + ip[4 + tid]) + (ip[8 + tid] + ip[12 + tid]);
    }

    const size_t total_elems = (size_t) rows * (size_t) hc_lr;
    uint32_t* const i8_q  = reinterpret_cast<uint32_t*>(lo_i8m) + (((size_t) t * (size_t) hc_lr) >> 2);
    float* const    d_all = reinterpret_cast<float*>(reinterpret_cast<char*>(lo_i8m) + total_elems);
    float* const    i8_d  = d_all + (size_t) t * (size_t) (hc_lr >> 5);
    float* const    i8_ds = d_all + (total_elems >> 5) + (size_t) t * (size_t) (hc_lr >> 5);

    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + tid;
        const bool active = k < hc_lr;
        float y = 0.0f;
        if (active) {
            const float v = src[k] * inv_hc;
            y = v * q4_sigmoid(v);
        }
        float amax = fabsf(y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d_inv = 127.0f / amax;
        const int c = amax == 0.0f ? 0 : (int) roundf(y * d_inv);
        int sum = c;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const int c1 = __shfl_down_sync(0xffffffffu, c, 1);
        const int c2 = __shfl_down_sync(0xffffffffu, c, 2);
        const int c3 = __shfl_down_sync(0xffffffffu, c, 3);
        if (active && (lane & 3) == 0) {
            i8_q[k >> 2] = (uint32_t) (c & 255) | ((uint32_t) (c1 & 255) << 8)
                         | ((uint32_t) (c2 & 255) << 16) | ((uint32_t) (c3 & 255) << 24);
        }
        if (active && lane == 0) {
            const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            i8_d[k >> 5]  = scale;
            i8_ds[k >> 5] = scale * (float) sum;
        }
    }
}

// Shale v0.7 Phase 4 Opt2: Fused SiLU(lo / hc) -> FP16 lo_f16 + deterministic 4-stream reduction of inj_part -> inject.
__global__ void __launch_bounds__(256)
q4_gr_silu_f16_inj4_kernel(const float* __restrict__ lo, const float* __restrict__ inj_part,
                           __half* __restrict__ lo_f16, float* __restrict__ inject,
                           int hc_lr, int hc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float inv_hc = 1.0f / float(hc);
    const float* const src = lo + (size_t) t * (size_t) hc_lr;
    __half* const dst = lo_f16 + (size_t) t * (size_t) hc_lr;

    if (tid < 4 && inject != nullptr && inj_part != nullptr) {
        const float* const ip = inj_part + (size_t) t * 16u;
        inject[(size_t) t * 4u + (size_t) tid] = (ip[tid] + ip[4 + tid]) + (ip[8 + tid] + ip[12 + tid]);
    }
    for (int k = tid; k < hc_lr; k += 256) {
        const float v = src[k] * inv_hc;
        dst[k] = __float2half_rn(v * q4_sigmoid(v));
    }
}

// Turing sm_75+ Fused Prompt-Path GR Up (Q8_0 Dual-Plane SOA=2, K=256) + Gated Stream Mean (hc=4) + Optional 0-ULP Planar i8m Quant.
// Tile: [D_TILE=32, M_TILE=64], 256 threads (8 warps: 2 along D x 4 along M), SMEM = 27,904 B (<= 32 KiB -> 2 CTAs/SM on sm_75).
// Eliminates the entire [rows, 4 * n_embd] FP32 gr_gate_ DRAM write+read round-trip (82 GB at 16K prefill) with 0-ULP exactness.
// Grid uses 2D CTA swizzle (4 d-tiles x all m-tiles per group) + ld.global.cs / st.global.cs on streaming xn/mixed so w_up & lo_q
// stay 100% resident in the 5.5 MB L2 cache, and prefetches xn before the 64-IMMA loop to hide HBM latency behind Tensor Cores.
// SHALE_V08_TP2_PHASE2I_STEP2: CANON_F32=true canonicalizes mixed FP32 output to FP16 in registers (kills 152x pack_local!)
template <bool QUANT_I8M, bool WRITE_F16 = false, bool XN_F16 = false, bool WRITE_F32 = true, bool CANON_F32 = false>
__global__ void __launch_bounds__(256, 2)
q4_gr_up_gate_mean_i8m_sm75_kernel(const uint8_t* __restrict__ w_up_qs,
                                   const uint16_t* __restrict__ w_up_d,
                                   const uint8_t* __restrict__ lo_q,
                                   const float* __restrict__ lo_d,
                                   const void* __restrict__ xn,
                                   float* __restrict__ mixed,
                                   void* __restrict__ mixed_i8m,
                                   __half* __restrict__ mixed_f16,
                                   int n_embd, int rows) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int D_TILE = 32;
    constexpr int M_TILE = 64;
    constexpr int LD     = 64;   // 64 uint32 = 256 B = K, 0-padding 3-bit XOR swizzled on 16B chunks
    constexpr int LDS    = 9;    // 0-bank-conflict stride for 8 Q8_0 weight scales per row
    constexpr int XD_STR = 68;   // 0-bank-conflict stride for [8][64] activation scales (write & float2 read)
    constexpr int LDG    = 36;   // 0-bank-conflict stride for [64][32] gate staging (MMA write & float4 read)

    __shared__ alignas(16) struct {
        uint32_t s_x[M_TILE * LD];       // 16,384 B
        float    s_xd[8 * XD_STR];       //  2,176 B
        union {
            struct {
                uint32_t s_w[D_TILE * LD];   // 8,192 B
                float    s_ws[D_TILE * LDS]; // 1,152 B (union max = 9,344 B)
            } w;
            float s_gate[M_TILE * LDG];      // 9,216 B
        } u;
    } smem;

    // 2D CTA swizzle: group 4 d-tiles across all m-tiles so w_up working set is only ~136 KiB in L2 (100% L2 hit).
    const int n_d_tiles = n_embd >> 5;
    const int n_m_tiles = (rows + M_TILE - 1) >> 6;
    const int cta_id    = (int) blockIdx.y * (int) gridDim.x + (int) blockIdx.x;
    constexpr int SW_D  = 4;
    const int grp_sz    = SW_D * n_m_tiles;
    const int grp       = cta_id / grp_sz;
    const int rem       = cta_id - grp * grp_sz;
    const int d_rem     = min(SW_D, n_d_tiles - grp * SW_D);
    const int t_tile    = rem / d_rem;
    const int d_tile    = grp * SW_D + (rem - t_tile * d_rem);

    const int d0   = d_tile * D_TILE;
    const int t0   = t_tile * M_TILE;
    const int ntok = min(M_TILE, rows - t0);
    if (ntok <= 0) return;

    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tg     = lane & 3;
    const int l7     = lane & 7;
    const int warp_d = warp & 1;
    const int warp_m = warp >> 1;

    // 1. Load lo_q [M_TILE, 256] and lo_d [M_TILE, 8] ONCE into SMEM (reused 4x across c=0..3).
    const int c16   = tid & 15;
    const int r16   = tid >> 4;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int tok = it * 16 + r16;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (tok < ntok) {
            v = __ldg(reinterpret_cast<const uint4*>(lo_q + (size_t) (t0 + tok) * 256u) + c16);
        }
        *reinterpret_cast<uint4*>(smem.s_x + tok * LD + ((c16 ^ (tok & 7)) << 2)) = v;
    }
    const int kb_ld = tid & 7;
    const int tr_ld = tid >> 3;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int tok = it * 32 + tr_ld;
        smem.s_xd[kb_ld * XD_STR + tok] = (tok < ntok) ? __ldg(lo_d + (size_t) (t0 + tok) * 8u + kb_ld) : 0.0f;
    }

    // Persistent output accumulators for 2 tokens x 4 contiguous channels (128-bit coalesced along d).
    const int d4     = tid & 7;
    const int t_row0 = tid >> 3;
    const int t_row1 = t_row0 + 32;
    const size_t n4_embd = (size_t) (n_embd >> 2);
    const size_t d4_col  = (size_t) (d0 >> 2) + (size_t) d4;
    const float4* const xn4   = reinterpret_cast<const float4*>(xn);
    const uint2* const  xn_h4 = reinterpret_cast<const uint2*>(xn);
    const bool valid0 = t_row0 < ntok;
    const bool valid1 = t_row1 < ntok;
    const size_t xn_off0 = (size_t) (t0 + t_row0) * 4u * n4_embd + d4_col;
    const size_t xn_off1 = (size_t) (t0 + t_row1) * 4u * n4_embd + d4_col;
    const float4* const xn4_p0   = xn4   + xn_off0;
    const float4* const xn4_p1   = xn4   + xn_off1;
    const uint2* const  xn_h4_p0 = xn_h4 + xn_off0;
    const uint2* const  xn_h4_p1 = xn_h4 + xn_off1;

    float4 out0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 out1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Precompute warp Tensor-Core addressing.
    const int i0         = warp_d * 16;
    const int m_base     = warp_m * 16;
    const int a_row_base = (i0 + ((lane >> 3) & 1) * 8 + l7) * LD;
    const int a_c_base   = lane >> 4;
    const int b_c2_base  = (lane >> 3) & 1;
    const float* const sa = smem.u.w.s_ws + (i0 + g) * LDS;

    // 2. Stream c = 0..3 in strict 0-ULP order: overlap streaming xn LDG.CS with w_up MMA compute.
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const size_t w_row_base = (size_t) c * (size_t) n_embd + (size_t) d0;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int wr = it * 16 + r16;
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_up_qs + (w_row_base + (size_t) wr) * 256u) + c16);
            *reinterpret_cast<uint4*>(smem.u.w.s_w + wr * LD + ((c16 ^ (wr & 7)) << 2)) = wv;
        }
        const uint16_t raw_d = __ldg(w_up_d + (w_row_base + (size_t) tr_ld) * 8u + kb_ld);
        smem.u.w.s_ws[tr_ld * LDS + kb_ld] = __half2float(__ushort_as_half(raw_d));

        // Issue streaming HBM reads of xn BEFORE MMA so the 400-cycle HBM latency hides behind 64 IMMA ops!
        float4 x0_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 x1_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint2 h0_reg  = make_uint2(0u, 0u);
        uint2 h1_reg  = make_uint2(0u, 0u);
        if constexpr (XN_F16) {
            if (valid0) h0_reg = q4_ld_cs_u2(xn_h4_p0 + (size_t) c * n4_embd);
            if (valid1) h1_reg = q4_ld_cs_u2(xn_h4_p1 + (size_t) c * n4_embd);
        } else {
            if (valid0) x0_reg = q4_ld_cs_f4(xn4_p0 + (size_t) c * n4_embd);
            if (valid1) x1_reg = q4_ld_cs_f4(xn4_p1 + (size_t) c * n4_embd);
        }

        __syncthreads();

        float acc[2][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[m][k] = 0.0f;

#pragma unroll 2
        for (int kb = 0; kb < 8; ++kb) {
            uint32_t A[4];
            const int ac_off = ((2 * kb + a_c_base) ^ l7) << 2;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(A[0]), "=r"(A[1]), "=r"(A[2]), "=r"(A[3])
                         : "r"((uint32_t) __cvta_generic_to_shared(smem.u.w.s_w + a_row_base + ac_off)));
            const float w0 = sa[kb];
            const float w1 = sa[8 * LDS + kb];
            const int bc_off = ((2 * kb + b_c2_base) ^ l7) << 2;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int j0 = m_base + 8 * m;
                uint32_t B[2];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(B[0]), "=r"(B[1])
                             : "r"((uint32_t) __cvta_generic_to_shared(smem.s_x + (j0 + l7) * LD + bc_off)));
                const float2 xs = *reinterpret_cast<const float2*>(smem.s_xd + kb * XD_STR + j0 + 2 * tg);
                int ci[4] = {0, 0, 0, 0};
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                    : "+r"(ci[0]), "+r"(ci[1]) : "r"(A[0]), "r"(B[0]));
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                    : "+r"(ci[0]), "+r"(ci[1]) : "r"(A[2]), "r"(B[1]));
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                    : "+r"(ci[2]), "+r"(ci[3]) : "r"(A[1]), "r"(B[0]));
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                    : "+r"(ci[2]), "+r"(ci[3]) : "r"(A[3]), "r"(B[1]));
                acc[m][0] = fmaf((float) ci[0], w0 * xs.x, acc[m][0]);
                acc[m][1] = fmaf((float) ci[1], w0 * xs.y, acc[m][1]);
                acc[m][2] = fmaf((float) ci[2], w1 * xs.x, acc[m][2]);
                acc[m][3] = fmaf((float) ci[3], w1 * xs.y, acc[m][3]);
            }
        }

        __syncthreads();
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int j0 = m_base + 8 * m + 2 * tg;
            smem.u.s_gate[(j0)     * LDG + (i0 + g)]     = acc[m][0];
            smem.u.s_gate[(j0 + 1) * LDG + (i0 + g)]     = acc[m][1];
            smem.u.s_gate[(j0)     * LDG + (i0 + g + 8)] = acc[m][2];
            smem.u.s_gate[(j0 + 1) * LDG + (i0 + g + 8)] = acc[m][3];
        }
        __syncthreads();

        if (valid0) {
            if constexpr (XN_F16) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0_reg.x));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h0_reg.y));
                x0_reg = make_float4(f01.x, f01.y, f23.x, f23.y);
            }
            const float4 gv = *reinterpret_cast<const float4*>(smem.u.s_gate + t_row0 * LDG + (d4 << 2));
            out0.x = fmaf(x0_reg.x, q4_sigmoid(gv.x), out0.x);
            out0.y = fmaf(x0_reg.y, q4_sigmoid(gv.y), out0.y);
            out0.z = fmaf(x0_reg.z, q4_sigmoid(gv.z), out0.z);
            out0.w = fmaf(x0_reg.w, q4_sigmoid(gv.w), out0.w);
        }
        if (valid1) {
            if constexpr (XN_F16) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h1_reg.x));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h1_reg.y));
                x1_reg = make_float4(f01.x, f01.y, f23.x, f23.y);
            }
            const float4 gv = *reinterpret_cast<const float4*>(smem.u.s_gate + t_row1 * LDG + (d4 << 2));
            out1.x = fmaf(x1_reg.x, q4_sigmoid(gv.x), out1.x);
            out1.y = fmaf(x1_reg.y, q4_sigmoid(gv.y), out1.y);
            out1.z = fmaf(x1_reg.z, q4_sigmoid(gv.z), out1.z);
            out1.w = fmaf(x1_reg.w, q4_sigmoid(gv.w), out1.w);
        }
        if (c < 3) __syncthreads();
    }

    // 3. Finalize 0.25f mean, write mixed (128-bit streaming store), and optionally emit 0-ULP planar i8m in-place.
    auto emit_tok = [&](int r_idx, bool valid, float4 acc4) {
        float4 o;
        o.x = acc4.x * 0.25f;
        o.y = acc4.y * 0.25f;
        o.z = acc4.z * 0.25f;
        o.w = acc4.w * 0.25f;
        const int tok_g = t0 + r_idx;
        if (valid) {
            if constexpr (WRITE_F16) {
                const __half2 h01 = __float22half2_rn(make_float2(o.x, o.y));
                const __half2 h23 = __float22half2_rn(make_float2(o.z, o.w));
                uint2 h4;
                h4.x = *reinterpret_cast<const uint32_t*>(&h01);
                h4.y = *reinterpret_cast<const uint32_t*>(&h23);
                reinterpret_cast<uint2*>(mixed_f16 + (size_t) tok_g * (size_t) n_embd)[d4_col] = h4;
                if constexpr (WRITE_F32 && CANON_F32) {
                    const float2 f01 = __half22float2(h01);
                    const float2 f23 = __half22float2(h23);
                    o = make_float4(f01.x, f01.y, f23.x, f23.y);
                }
            }
            if constexpr (WRITE_F32) {
                q4_st_cs_f4(reinterpret_cast<float4*>(mixed + (size_t) tok_g * (size_t) n_embd) + d4_col, o);
            }
        }
        if constexpr (QUANT_I8M) {
            float amax = valid ? fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w))) : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float d_inv = 127.0f / amax;
            const int c0 = amax == 0.0f ? 0 : (int) roundf(o.x * d_inv);
            const int c1 = amax == 0.0f ? 0 : (int) roundf(o.y * d_inv);
            const int c2 = amax == 0.0f ? 0 : (int) roundf(o.z * d_inv);
            const int c3 = amax == 0.0f ? 0 : (int) roundf(o.w * d_inv);
            int sum = c0 + c1 + c2 + c3;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (valid) {
                const size_t total_elems = (size_t) rows * (size_t) n_embd;
                uint32_t* const i8_q  = reinterpret_cast<uint32_t*>(mixed_i8m) + (size_t) tok_g * n4_embd;
                float* const    d_all = reinterpret_cast<float*>(reinterpret_cast<char*>(mixed_i8m) + total_elems);
                const size_t    nb    = (size_t) (n_embd >> 5);
                i8_q[d4_col] = (uint32_t) (c0 & 255) | ((uint32_t) (c1 & 255) << 8)
                             | ((uint32_t) (c2 & 255) << 16) | ((uint32_t) (c3 & 255) << 24);
                if (d4 == 0) {
                    const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
                    const size_t b_idx = (size_t) tok_g * nb + (size_t) (d0 >> 5);
                    d_all[b_idx] = scale;
                    d_all[(total_elems >> 5) + b_idx] = scale * (float) sum;
                }
            }
        }
    };
    emit_tok(t_row0, valid0, out0);
    emit_tok(t_row1, valid1, out1);
#else
    (void) w_up_qs; (void) w_up_d; (void) lo_q; (void) lo_d; (void) xn;
    (void) mixed; (void) mixed_i8m; (void) mixed_f16; (void) n_embd; (void) rows;
#endif
}

void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream, void* lo_i8m) {
    if (rows <= 0) return;
    if ((lo_xq || lo_i8m) && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_split_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<true, true><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, (QB*) lo_xq, inject, hc_lr, hc);
    else if (lo_i8m)
        q4_gr_silu_i8m_kernel<true><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, lo_i8m, inject, hc_lr, hc, rows);
    else
        q4_gr_silu_kernel<true, false><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, nullptr, inject, hc_lr, hc);
    launched("q4_gr_split_silu_quant");
}

void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream, void* lo_i8m) {
    if (rows <= 0) return;
    if ((lo_xq || lo_i8m) && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<false, true><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, (QB*) lo_xq, nullptr, hc_lr, hc);
    else if (lo_i8m)
        q4_gr_silu_i8m_kernel<false><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, lo_i8m, nullptr, hc_lr, hc, rows);
    else
        q4_gr_silu_kernel<false, false><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, nullptr, nullptr, hc_lr, hc);
    launched("q4_gr_silu_quant");
}

bool q4_gr_up_gate_mean_i8m_sm75_supported() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool ok = [] {
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        return major > 7 || (major == 7 && minor >= 5);
    }();
    return ok;
#endif
}

void q4_gr_norm_f16_inj4(float* r, const float* block_out, const float* prev_inject,
                         const float* w_norm, void* xn_f16,
                         const void* w_down_inject_q8_soa, int total_n_out, int hc_lr,
                         float* inj_part, int n_embd, int hc, int rows, float eps, void* stream,
                         bool block_out_is_f16, bool w_is_bf16) {
    if (rows <= 0) return;
    const int n_in = n_embd * hc;
    __half* const dst_f16 = reinterpret_cast<__half*>(xn_f16);
    if (w_is_bf16) {
        const uint16_t* const w_inj_bf16 = reinterpret_cast<const uint16_t*>(w_down_inject_q8_soa)
                                         + (size_t) hc_lr * (size_t) n_in;
        if (block_out && prev_inject) {
            if (block_out_is_f16) {
                q4_gr_norm_v4_f16_inj4_sm75_kernel<true, true, true><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
                    r, block_out, prev_inject, w_norm, dst_f16, nullptr, w_inj_bf16, inj_part, eps);
            } else {
                q4_gr_norm_v4_f16_inj4_sm75_kernel<true, false, true><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
                    r, block_out, prev_inject, w_norm, dst_f16, nullptr, w_inj_bf16, inj_part, eps);
            }
        } else {
            q4_gr_norm_v4_f16_inj4_sm75_kernel<false, false, true><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
                r, nullptr, nullptr, w_norm, dst_f16, nullptr, w_inj_bf16, inj_part, eps);
        }
    } else {
        const uint8_t* const base = reinterpret_cast<const uint8_t*>(w_down_inject_q8_soa);
        const uint8_t* const  w_inj_qs = base + (size_t) hc_lr * (size_t) n_in;
        const uint16_t* const w_inj_d  = reinterpret_cast<const uint16_t*>(base + (size_t) total_n_out * (size_t) n_in)
                                       + (size_t) hc_lr * (size_t) (n_in >> 5);
        if (block_out && prev_inject) {
            if (block_out_is_f16) {
                q4_gr_norm_v4_f16_inj4_sm75_kernel<true, true, false><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
                    r, block_out, prev_inject, w_norm, dst_f16, w_inj_qs, w_inj_d, inj_part, eps);
            } else {
                q4_gr_norm_v4_f16_inj4_sm75_kernel<true, false, false><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
                    r, block_out, prev_inject, w_norm, dst_f16, w_inj_qs, w_inj_d, inj_part, eps);
            }
        } else {
            q4_gr_norm_v4_f16_inj4_sm75_kernel<false, false, false><<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
                r, nullptr, nullptr, w_norm, dst_f16, w_inj_qs, w_inj_d, inj_part, eps);
        }
    }
    launched("q4_gr_norm_f16_inj4");
}

void q4_q8_soa_dequant_rows_f16(const void* w_soa, int n_in, int total_n_out, int row_start, int n_rows,
                                uint16_t* dst_f16, void* stream) {
    if (n_rows <= 0) return;
    const size_t total = (size_t) n_rows * (size_t) (n_in >> 5);
    const unsigned grid = (unsigned) ((total + 255u) >> 8);
    q4_q8_soa_dequant_rows_f16_kernel<<<grid, 256, 0, cs(stream)>>>(
        reinterpret_cast<const uint8_t*>(w_soa), n_in, total_n_out, row_start, n_rows, dst_f16);
    launched("q4_q8_soa_dequant_rows_f16");
}

void q4_gr_silu_i8m_inj4(const float* lo, const float* inj_part, void* lo_i8m, float* inject,
                         int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    q4_gr_silu_i8m_inj4_kernel<<<rows, 256, 0, cs(stream)>>>(lo, inj_part, lo_i8m, inject, hc_lr, hc, rows);
    launched("q4_gr_silu_i8m_inj4");
}

void q4_gr_silu_f16_inj4(const float* lo, const float* inj_part, void* lo_f16, float* inject,
                         int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    q4_gr_silu_f16_inj4_kernel<<<rows, 256, 0, cs(stream)>>>(
        lo, inj_part, reinterpret_cast<__half*>(lo_f16), inject, hc_lr, hc);
    launched("q4_gr_silu_f16_inj4");
}

bool q4_gr_up_gate_mean_i8m_sm75(const void* w_up, const void* lo_i8m, const void* xn,
                                 float* mixed, void* mixed_i8m,
                                 int n_embd, int hc, int hc_lr, int rows, void* stream,
                                 void* mixed_f16, bool xn_is_f16, bool write_f32) {
    if (!q4_gr_up_gate_mean_i8m_sm75_supported()) return false;
    if (!w_up || !lo_i8m || !xn || (!mixed && write_f32) || rows <= 0) return false;
    if (hc != 4 || hc_lr != 256 || (n_embd & 31) != 0) return false;
    const size_t n_out = (size_t) hc * (size_t) n_embd;
    const uint8_t* const  w_qs = reinterpret_cast<const uint8_t*>(w_up);
    const uint16_t* const w_d  = reinterpret_cast<const uint16_t*>(w_qs + n_out * 256u);
    const uint8_t* const  lo_q = reinterpret_cast<const uint8_t*>(lo_i8m);
    const float* const    lo_d = reinterpret_cast<const float*>(lo_q + (size_t) rows * 256u);
    __half* const         mf16 = reinterpret_cast<__half*>(mixed_f16);
    const dim3 grid((unsigned) (n_embd >> 5), (unsigned) ((rows + 63) >> 6), 1u);
    auto launch = [&](auto xn_tag) {
        constexpr bool kXnF16 = decltype(xn_tag)::value;
        if (mixed_i8m) {
            if (mf16) {
                q4_gr_up_gate_mean_i8m_sm75_kernel<true, true, kXnF16, true><<<grid, 256, 0, cs(stream)>>>(
                    w_qs, w_d, lo_q, lo_d, xn, mixed, mixed_i8m, mf16, n_embd, rows);
            } else {
                q4_gr_up_gate_mean_i8m_sm75_kernel<true, false, kXnF16, true><<<grid, 256, 0, cs(stream)>>>(
                    w_qs, w_d, lo_q, lo_d, xn, mixed, mixed_i8m, nullptr, n_embd, rows);
            }
        } else {
            if (mf16) {
                if (!write_f32) {
                    q4_gr_up_gate_mean_i8m_sm75_kernel<false, true, kXnF16, false><<<grid, 256, 0, cs(stream)>>>(
                        w_qs, w_d, lo_q, lo_d, xn, mixed, nullptr, mf16, n_embd, rows);
                } else {
                    q4_gr_up_gate_mean_i8m_sm75_kernel<false, true, kXnF16, true><<<grid, 256, 0, cs(stream)>>>(
                        w_qs, w_d, lo_q, lo_d, xn, mixed, nullptr, mf16, n_embd, rows);
                }
            } else {
                q4_gr_up_gate_mean_i8m_sm75_kernel<false, false, kXnF16, true><<<grid, 256, 0, cs(stream)>>>(
                    w_qs, w_d, lo_q, lo_d, xn, mixed, nullptr, nullptr, n_embd, rows);
            }
        }
    };
    if (xn_is_f16) launch(std::true_type{});
    else launch(std::false_type{});
    launched("q4_gr_up_gate_mean_i8m_sm75");
    return true;
}

int q4_gr_v05_mask() {
#if !defined(__HIPCC__)
    static const int mask = [] {
        const char* v = std::getenv("STRATA_GR_V05");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        return (major == 7 && minor == 5) ? 15 : 0;
    }();
    return mask;
#else
    return 0;
#endif
}

int q4_d6b_v05_mask() {
#if !defined(__HIPCC__)
    static const int mask = [] {
        const char* v = std::getenv("STRATA_D6B_V05");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        return (major == 7 && minor == 5) ? 7 : 0;
    }();
    return mask;
#else
    return 0;
#endif
}

void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream, void* mixed_i8m, bool vec4_sm75,
                           bool xn_is_f16, void* mixed_f16, bool write_f32, bool gate_is_f16) {
    if (rows <= 0) return;
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_quant: quantized path requires n_embd % 32 == 0");
    if (mixed_xq) {
        if ((q4_gr_v05_mask() & 4) && n_embd == 2048 && hc == 4 && rows <= 16)
            q4_gr_gate_mean_v4_multi_sm75_kernel<true><<<dim3(8u, (unsigned) rows), 64, 0, cs(stream)>>>(
                xn, gate, mixed, (QB*) mixed_xq);
        else if (hc == 4)
            q4_gr_gate_mean_kernel<true, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, (QB*) mixed_xq, n_embd, 4);
        else
            q4_gr_gate_mean_kernel<true, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, (QB*) mixed_xq, n_embd, hc);
    } else if ((mixed_i8m || vec4_sm75 || xn_is_f16 || gate_is_f16 || mixed_f16 != nullptr || !write_f32) &&
               n_embd == 2048 && hc == 4) {
        __half* const mf16 = reinterpret_cast<__half*>(mixed_f16);
        auto launch = [&](auto xn_tag, auto g_tag) {
            constexpr bool kXnF16   = decltype(xn_tag)::value;
            constexpr bool kGateF16 = decltype(g_tag)::value;
            if (mixed_i8m) {
                if (mf16) {
                    q4_gr_gate_mean_v4_sm75_kernel<true, kXnF16, true, true, kGateF16><<<rows, 256, 0, cs(stream)>>>(
                        xn, gate, mixed, mixed_i8m, mf16, rows);
                } else {
                    q4_gr_gate_mean_v4_sm75_kernel<true, kXnF16, false, true, kGateF16><<<rows, 256, 0, cs(stream)>>>(
                        xn, gate, mixed, mixed_i8m, nullptr, rows);
                }
            } else if (mf16) {
                if (write_f32) {
                    q4_gr_gate_mean_v4_sm75_kernel<false, kXnF16, true, true, kGateF16><<<rows, 256, 0, cs(stream)>>>(
                        xn, gate, mixed, nullptr, mf16, rows);
                } else {
                    q4_gr_gate_mean_v4_sm75_kernel<false, kXnF16, true, false, kGateF16><<<rows, 256, 0, cs(stream)>>>(
                        xn, gate, mixed, nullptr, mf16, rows);
                }
            } else {
                q4_gr_gate_mean_v4_sm75_kernel<false, kXnF16, false, true, kGateF16><<<rows, 256, 0, cs(stream)>>>(
                    xn, gate, mixed, nullptr, nullptr, rows);
            }
        };
        if (xn_is_f16 && gate_is_f16) launch(std::true_type{}, std::true_type{});
        else if (xn_is_f16)           launch(std::true_type{}, std::false_type{});
        else                          launch(std::false_type{}, std::false_type{});
    } else if ((q4_gr_v05_mask() & 4) && n_embd == 2048 && hc == 4 && rows <= 16) {
        q4_gr_gate_mean_v4_multi_sm75_kernel<false><<<dim3(8u, (unsigned) rows), 64, 0, cs(stream)>>>(
            xn, gate, mixed, nullptr);
    } else {
        if (hc == 4)
            q4_gr_gate_mean_kernel<false, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, 4);
        else
            q4_gr_gate_mean_kernel<false, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, hc);
    }
    launched("q4_gr_gate_mean_quant");
}

void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    q4_ple_gate_norm_kernel<<<rows * hc, 256, 0, cs(stream)>>>(
        ple_k, ple_v, hidden, w_norm_key, w_norm_query, w_norm_conv, gated, conv_in, n_embd, hc, eps);
    launched("q4_ple_gate_norm");
}

void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, float* snap, size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res: hist_len must be 1..16");
    if (rows >= 32 && (!snap || !snaps)) {
        q4_ple_conv_res_batch_kernel<<<dim3(grid_div(channels, 256), rows), 256, 0, cs(stream)>>>(
            conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil);
        q4_ple_hist_update_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
            conv_in, hist, channels, hlen, rows);
    } else {
        q4_ple_conv_res_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
            conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps);
    }
    launched("q4_ple_conv_res");
}

void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream) {
    if (seqs.n < 1 || seqs.n > SeqStates::kMax)
        throw std::invalid_argument("q4_ple_conv_res_seqs: 1 to 32 sequences");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_seqs: hist_len must be 1..16");
    q4_ple_conv_res_seqs_kernel<<<dim3(grid_div(channels, 256), seqs.n), 256, 0, cs(stream)>>>(
        conv_in, gated, w_conv, seqs, hidden, channels, conv_k, dil);
    launched("q4_ple_conv_res_seqs");
}

void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool: idx_dim must be a multiple of 32 up to 256");
    if (rows <= kIdxRawRing - idx_block) {
        q4_idx_store_pool_small_kernel<float><<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, at, block_axes);
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool: device `at` is only for small decode/window rows");
        q4_idx_pool_only_kernel<float><<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, block_axes);
        q4_idx_save_tail_kernel<<<1, idx_dim, 0, cs(stream)>>>(
            idx_kraw, idx_raw_ring, idx_dim, idx_block, (long long) pos, rows);
    }
    launched("q4_idx_store_pool");
}

void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqs::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs: bad idx_dim");
    q4_idx_store_pool_seqs_kernel<float, Q4IdxSeqs><<<rows, idx_dim, 0, cs(stream)>>>(
        idx_kraw, w_k_norm, seqs, at, idx_dim, idx_block, n_rot, theta_scale, sections, eps);
    launched("q4_idx_store_pool_seqs");
}

void q4_idx_store_pool_f16(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, uint16_t* idx_pool_f16,
                           int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                           int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                           const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_f16: idx_dim must be a multiple of 32 up to 256");
    auto* pool_h = reinterpret_cast<__half*>(idx_pool_f16);
    if (rows <= kIdxRawRing - idx_block) {
        q4_idx_store_pool_small_kernel<__half><<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, pool_h, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, at, block_axes);
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool_f16: device `at` is only for small decode/window rows");
        q4_idx_pool_only_kernel<__half><<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, pool_h, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, block_axes);
        q4_idx_save_tail_kernel<<<1, idx_dim, 0, cs(stream)>>>(
            idx_kraw, idx_raw_ring, idx_dim, idx_block, (long long) pos, rows);
    }
    launched("q4_idx_store_pool_f16");
}

void q4_idx_store_pool_seqs_f16(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqsF16& seqs,
                                const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                                int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqsF16::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs_f16: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs_f16: bad idx_dim");
    q4_idx_store_pool_seqs_kernel<__half, Q4IdxSeqsF16><<<rows, idx_dim, 0, cs(stream)>>>(
        idx_kraw, w_k_norm, seqs, at, idx_dim, idx_block, n_rot, theta_scale, sections, eps);
    launched("q4_idx_store_pool_seqs_f16");
}

void q4_idx_store_pool_i8(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring,
                          int8_t* idx_pool_q, uint16_t* idx_pool_s,
                          int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                          int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                          const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_i8: idx_dim must be a multiple of 32 up to 256");
    auto* pool_sh = reinterpret_cast<__half*>(idx_pool_s);
    if (rows <= kIdxRawRing - idx_block) {
        q4_idx_store_pool_i8_small_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool_q, pool_sh, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, at, block_axes);
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool_i8: device `at` is only for small decode/window rows");
        q4_idx_pool_only_i8_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool_q, pool_sh, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, block_axes);
        q4_idx_save_tail_kernel<<<1, idx_dim, 0, cs(stream)>>>(
            idx_kraw, idx_raw_ring, idx_dim, idx_block, (long long) pos, rows);
    }
    launched("q4_idx_store_pool_i8");
}

void q4_idx_store_pool_seqs_i8(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqsI8& seqs,
                               const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                               int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqsI8::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs_i8: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs_i8: bad idx_dim");
    q4_idx_store_pool_seqs_i8_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
        idx_kraw, w_k_norm, seqs, at, idx_dim, idx_block, n_rot, theta_scale, sections, eps);
    launched("q4_idx_store_pool_seqs_i8");
}

namespace {
// q4_qsa_score_tiled(): tests compare the kernels; STRATA_QSA_TILED=0 keeps the warp-per-block scoring kernel and
// the per-thread-range top-k. STRATA_QSA_INDEX_OPT=0 disables Shale v0.3.5 decode multi-row score & split-N top-k.
bool g_qsa_score_tiled = [] { const char* v = std::getenv("STRATA_QSA_TILED"); return !(v && std::atoi(v) == 0); }();
bool g_qsa_index_opt = [] {
    const char* v = std::getenv("STRATA_QSA_INDEX_OPT");
    return !(v != nullptr && (v[0] == '0' || v[0] == 'n' || v[0] == 'N'));
}();
}  // namespace

size_t q4_qsa_topk_ws_bytes(int max_rows) {
#if !defined(STRATA_USE_HIP)
    return (size_t) (max_rows > 0 ? max_rows : 1) * sizeof(Q4QsaTopkRowWs);
#else
    (void) max_rows;
    return 64;
#endif
}

void q4_qsa_score_tiled(bool on) { g_qsa_score_tiled = on; }

template <bool F16_POOL, typename ScoreT>
static void q4_qsa_score_impl(const float* idx_q, const void* idx_pool, ScoreT* score, int score_stride,
                              int max_blocks, int idx_heads, int idx_dim, int idx_block,
                              int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
    if (g_qsa_score_tiled && idx_dim == 128 && rows >= 16) {
        if ((q4_m9_opt_mask() & 1) && q4_gr_up_gate_mean_i8m_sm75_supported()) {
#if !defined(STRATA_USE_HIP)
            if (q4_pf_longctx_v06_mask() & 2) {
                static bool l2_carve_set = false;
                if (!l2_carve_set) {
                    l2_carve_set = true;
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<4, false, float>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<2, false, float>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<1, false, float>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<4, true, float>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<2, true, float>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<1, true, float>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<4, false, uint16_t>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<2, false, uint16_t>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<1, false, uint16_t>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<4, true, uint16_t>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<2, true, uint16_t>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(q4_qsa_score_f16tc_l2_sm75_kernel<1, true, uint16_t>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaGetLastError();
                }
                if (rows > 64) {
                    const dim3 tiles(grid_div(rows, kScT * 4), grid_div(max_blocks, kScB));
                    q4_qsa_score_f16tc_l2_sm75_kernel<4, F16_POOL, ScoreT><<<tiles, 256, 0, cs(stream)>>>(
                        idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block, (long long) pos, at);
                } else if (rows > 32) {
                    // 1M context q_chunk=64: keep 2x sk reuse instead of falling back to T_MULT=1 (avoids 2x-4x HBM blowup).
                    const dim3 tiles(grid_div(rows, kScT * 2), grid_div(max_blocks, kScB));
                    q4_qsa_score_f16tc_l2_sm75_kernel<2, F16_POOL, ScoreT><<<tiles, 256, 0, cs(stream)>>>(
                        idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block, (long long) pos, at);
                } else {
                    const dim3 tiles(grid_div(rows, kScT), grid_div(max_blocks, kScB));
                    q4_qsa_score_f16tc_l2_sm75_kernel<1, F16_POOL, ScoreT><<<tiles, 256, 0, cs(stream)>>>(
                        idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block, (long long) pos, at);
                }
                launched("q4_qsa_score");
                return;
            }
#endif
            const dim3 tiles(grid_div(max_blocks, kScB), grid_div(rows, kScT));
            q4_qsa_score_f16tc_sm75_kernel<F16_POOL, ScoreT><<<tiles, 256, 0, cs(stream)>>>(
                idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block, (long long) pos, at);
        } else {
            const dim3 tiles(grid_div(max_blocks, kScB), grid_div(rows, kScT));
            q4_qsa_score_tiled_kernel<F16_POOL, ScoreT><<<tiles, 256, 0, cs(stream)>>>(
                idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block, (long long) pos, at);
        }
        launched("q4_qsa_score");
        return;
    }
    if (g_qsa_index_opt && g_qsa_score_tiled && idx_dim == 128 && rows >= 1 && rows <= 8) {
        const int g = grid_div(max_blocks, 32);
        switch (rows) {
            case 1: q4_qsa_score_sub8_cs_kernel<1, F16_POOL, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 2: q4_qsa_score_sub8_cs_kernel<2, F16_POOL, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 3: q4_qsa_score_sub8_cs_kernel<3, F16_POOL, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 4: q4_qsa_score_sub8_cs_kernel<4, F16_POOL, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 5: q4_qsa_score_sub8_cs_kernel<5, F16_POOL, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 6: q4_qsa_score_sub8_cs_kernel<6, F16_POOL, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 7: q4_qsa_score_sub8_cs_kernel<7, F16_POOL, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 8: q4_qsa_score_sub8_cs_kernel<8, F16_POOL, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
        }
        launched("q4_qsa_score");
        return;
    }
    const dim3 blocks(grid_div(max_blocks, 8), rows);
    q4_qsa_score_kernel<F16_POOL, ScoreT><<<blocks, 256, 0, cs(stream)>>>(
        idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at);
    launched("q4_qsa_score");
}

template <typename ScoreT>
static void q4_qsa_score_i8_impl(const float* idx_q, const int8_t* pool_q, const uint16_t* pool_s,
                                 ScoreT* score, int score_stride,
                                 int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                 int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
#if !defined(STRATA_USE_HIP)
    if (g_qsa_score_tiled && idx_dim == 128 && rows >= 16 && q4_gr_up_gate_mean_i8m_sm75_supported()) {
        if (rows > 64) {
            const dim3 tiles(grid_div(rows, kScT * 4), grid_div(max_blocks, kScB));
            q4_qsa_score_i8tc_l2_sm75_kernel<4, ScoreT><<<tiles, 256, 0, cs(stream)>>>(
                idx_q, pool_q, pool_s, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block, (long long) pos, at);
        } else if (rows > 32) {
            const dim3 tiles(grid_div(rows, kScT * 2), grid_div(max_blocks, kScB));
            q4_qsa_score_i8tc_l2_sm75_kernel<2, ScoreT><<<tiles, 256, 0, cs(stream)>>>(
                idx_q, pool_q, pool_s, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block, (long long) pos, at);
        } else {
            const dim3 tiles(grid_div(rows, kScT), grid_div(max_blocks, kScB));
            q4_qsa_score_i8tc_l2_sm75_kernel<1, ScoreT><<<tiles, 256, 0, cs(stream)>>>(
                idx_q, pool_q, pool_s, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block, (long long) pos, at);
        }
        launched("q4_qsa_score_i8");
        return;
    }
#endif
    if (idx_dim == 128 && idx_heads == 4 && rows >= 1 && rows <= 8) {
        const int g = grid_div(max_blocks, 32);
        switch (rows) {
            case 1: q4_qsa_score_sub8_cs_i8_kernel<1, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, pool_q, pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 2: q4_qsa_score_sub8_cs_i8_kernel<2, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, pool_q, pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 3: q4_qsa_score_sub8_cs_i8_kernel<3, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, pool_q, pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 4: q4_qsa_score_sub8_cs_i8_kernel<4, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, pool_q, pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 5: q4_qsa_score_sub8_cs_i8_kernel<5, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, pool_q, pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 6: q4_qsa_score_sub8_cs_i8_kernel<6, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, pool_q, pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 7: q4_qsa_score_sub8_cs_i8_kernel<7, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, pool_q, pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
            case 8: q4_qsa_score_sub8_cs_i8_kernel<8, ScoreT><<<g, 256, 0, cs(stream)>>>(idx_q, pool_q, pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at); break;
        }
        launched("q4_qsa_score_i8");
        return;
    }
    const dim3 blocks(grid_div(max_blocks, 8), rows);
    q4_qsa_score_i8_warp_kernel<ScoreT><<<blocks, 256, 0, cs(stream)>>>(
        idx_q, pool_q, pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at);
    launched("q4_qsa_score_i8");
}

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at) {
    q4_qsa_score_impl<false, float>(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, stream, at);
}

void q4_qsa_score_f16(const float* idx_q, const uint16_t* idx_pool_f16, float* score, int score_stride,
                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at) {
    q4_qsa_score_impl<true, float>(idx_q, idx_pool_f16, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, stream, at);
}

void q4_idx_quant_q_i8(const float* idx_q, int8_t* q_i8, float* q_scale,
                       int idx_heads, int idx_dim, int rows, void* stream) {
    if (rows <= 0 || idx_heads <= 0) return;
    if (idx_dim != 128) throw std::invalid_argument("q4_idx_quant_q_i8: requires idx_dim == 128");
    const int total_vecs = rows * idx_heads;
    const unsigned grid = (unsigned) ((total_vecs + 7) / 8);
    q4_idx_quant_q_i8_kernel<<<grid, 256, 0, cs(stream)>>>(idx_q, q_i8, q_scale, total_vecs);
    launched("q4_idx_quant_q_i8");
}

template <typename ScoreT>
static void q4_qsa_score_i8_preq_impl(const int8_t* q_i8, const float* q_scale,
                                      const int8_t* pool_q, const uint16_t* pool_s,
                                      ScoreT* score, int score_stride,
                                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                      int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
#if !defined(STRATA_USE_HIP)
    if (g_qsa_score_tiled && idx_dim == 128 && idx_heads == 4 && rows >= 16 &&
        q4_gr_up_gate_mean_i8m_sm75_supported()) {
        static bool qres_carve_set = false;
        if (!qres_carve_set) {
            qres_carve_set = true;
            cudaFuncSetAttribute(q4_qsa_score_i8tc_qres_sm75_kernel<8, float>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(q4_qsa_score_i8tc_qres_sm75_kernel<8, uint16_t>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
        }
        const dim3 tiles(grid_div(rows, kScT), grid_div(max_blocks, kScB * 8));
        q4_qsa_score_i8tc_qres_sm75_kernel<8, ScoreT><<<tiles, 256, 0, cs(stream)>>>(
            q_i8, q_scale, pool_q, pool_s, score, score_stride, max_blocks, rows,
            idx_dim, idx_block, (long long) pos, at);
        launched("q4_qsa_score_i8_preq");
        return;
    }
#endif
    throw std::runtime_error("q4_qsa_score_i8_preq: requires CUDA sm_75+ with idx_dim=128, idx_heads=4, rows>=16");
}

void q4_qsa_score_i8(const float* idx_q, const int8_t* idx_pool_q, const uint16_t* idx_pool_s,
                     float* score, int score_stride,
                     int max_blocks, int idx_heads, int idx_dim, int idx_block,
                     int64_t pos, int rows, void* stream, const long long* at) {
    q4_qsa_score_i8_impl<float>(idx_q, idx_pool_q, idx_pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, stream, at);
}

void q4_qsa_score_i8_preq(const int8_t* q_i8, const float* q_scale,
                          const int8_t* idx_pool_q, const uint16_t* idx_pool_s,
                          float* score, int score_stride,
                          int max_blocks, int idx_heads, int idx_dim, int idx_block,
                          int64_t pos, int rows, void* stream, const long long* at) {
    q4_qsa_score_i8_preq_impl<float>(q_i8, q_scale, idx_pool_q, idx_pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, stream, at);
}

void q4_qsa_score_i8_preq_f16out(const int8_t* q_i8, const float* q_scale,
                                 const int8_t* idx_pool_q, const uint16_t* idx_pool_s,
                                 uint16_t* score, int score_stride,
                                 int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                 int64_t pos, int rows, void* stream, const long long* at) {
    q4_qsa_score_i8_preq_impl<uint16_t>(q_i8, q_scale, idx_pool_q, idx_pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, stream, at);
}

void q4_qsa_score_f16out(const float* idx_q, const float* idx_pool, uint16_t* score, int score_stride,
                         int max_blocks, int idx_heads, int idx_dim, int idx_block,
                         int64_t pos, int rows, void* stream, const long long* at) {
    q4_qsa_score_impl<false, uint16_t>(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, stream, at);
}

void q4_qsa_score_f16_f16out(const float* idx_q, const uint16_t* idx_pool_f16, uint16_t* score, int score_stride,
                             int max_blocks, int idx_heads, int idx_dim, int idx_block,
                             int64_t pos, int rows, void* stream, const long long* at) {
    q4_qsa_score_impl<true, uint16_t>(idx_q, idx_pool_f16, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, stream, at);
}

void q4_qsa_score_i8_f16out(const float* idx_q, const int8_t* idx_pool_q, const uint16_t* idx_pool_s,
                            uint16_t* score, int score_stride,
                            int max_blocks, int idx_heads, int idx_dim, int idx_block,
                            int64_t pos, int rows, void* stream, const long long* at) {
    q4_qsa_score_i8_impl<uint16_t>(idx_q, idx_pool_q, idx_pool_s, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, stream, at);
}

void q4_qsa_topk_f16(const uint16_t* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                     int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                     const long long* at, void* ws) {
    if (rows <= 0) return;
#if !defined(STRATA_USE_HIP)
    if (g_qsa_index_opt && g_qsa_score_tiled && ws != nullptr && rows >= 1 && rows <= 8) {
        auto* row_ws = static_cast<Q4QsaTopkRowWs*>(ws);
        const int S = (rows <= 2) ? 32 : 16;
        q4_qsa_topk_f16_p1_kernel<<<dim3(S, rows), 256, 0, cs(stream)>>>(
            score, score_stride, row_ws, S, top_blocks, idx_block, (long long) pos, at);
        q4_qsa_topk_f16_p2_kernel<<<dim3(S, rows), 256, 0, cs(stream)>>>(
            score, score_stride, row_ws, S, top_blocks, idx_block, (long long) pos, at);
        q4_qsa_topk_f16_p3_kernel<<<dim3(S, rows), 256, 0, cs(stream)>>>(
            score, score_stride, row_ws, sel_ids, sel_cap, sel_count, S, top_blocks, idx_block, (long long) pos, at);
        launched("q4_qsa_topk_f16");
        return;
    }
    q4_qsa_topk_2pass_f16_sm75_kernel<<<rows, 256, 0, cs(stream)>>>(
        score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
    launched("q4_qsa_topk_f16");
#else
    (void) score; (void) score_stride; (void) sel_ids; (void) sel_cap; (void) sel_count;
    (void) top_blocks; (void) idx_block; (void) pos; (void) rows; (void) stream; (void) at; (void) ws;
    throw std::runtime_error("q4_qsa_topk_f16: unsupported on HIP");
#endif
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                 const long long* at, void* ws) {
    if (rows <= 0) return;
#if !defined(STRATA_USE_HIP)
    if (g_qsa_index_opt && g_qsa_score_tiled && ws != nullptr && rows >= 1 && rows <= 8) {
        auto* row_ws = static_cast<Q4QsaTopkRowWs*>(ws);
        const int S = (rows <= 2) ? 32 : 16;
        if (q4_dec_512k_v06_mask() & 2) {
            q4_qsa_topk_p12_kernel<true><<<dim3(S, rows), 256, 0, cs(stream)>>>(
                score, score_stride, row_ws, S, top_blocks, idx_block, (long long) pos, at);
            q4_qsa_topk_p34_kernel<true><<<dim3(S, rows), 256, 0, cs(stream)>>>(
                score, score_stride, row_ws, S, top_blocks, idx_block, (long long) pos, at);
        } else {
            q4_qsa_topk_p12_kernel<false><<<dim3(S, rows), 256, 0, cs(stream)>>>(
                score, score_stride, row_ws, S, top_blocks, idx_block, (long long) pos, at);
            q4_qsa_topk_p34_kernel<false><<<dim3(S, rows), 256, 0, cs(stream)>>>(
                score, score_stride, row_ws, S, top_blocks, idx_block, (long long) pos, at);
        }
        q4_qsa_topk_p5_fast_kernel<<<dim3(S, rows), 256, 0, cs(stream)>>>(
            score, score_stride, row_ws, sel_ids, sel_cap, sel_count, S, top_blocks, idx_block, (long long) pos, at);
        q4_qsa_topk_fallback_kernel<<<rows, 256, 0, cs(stream)>>>(
            score, score_stride, row_ws, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
        launched("q4_qsa_topk");
        return;
    }
#else
    (void) ws;
#endif
    if (g_qsa_score_tiled) {
#if !defined(STRATA_USE_HIP)
        if ((q4_pf_longctx_v06_mask() & 1) && q4_gr_up_gate_mean_i8m_sm75_supported()) {
            static bool topk2_carve_set = false;
            if (!topk2_carve_set) {
                topk2_carve_set = true;
                cudaFuncSetAttribute(q4_qsa_topk_2pass_sm75_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
            }
            q4_qsa_topk_2pass_sm75_kernel<<<rows, 256, 0, cs(stream)>>>(
                score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
            launched("q4_qsa_topk");
            return;
        }
#endif
        q4_qsa_topk_coal_kernel<<<rows, 256, 0, cs(stream)>>>(
            score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
        launched("q4_qsa_topk");
        return;
    }
    q4_qsa_topk_kernel<<<rows, 256, 0, cs(stream)>>>(
        score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
    launched("q4_qsa_topk");
}

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                   int64_t pos, const long long* at, int hot_margin,
                   void* q8_out, const float* gate_qg, bool* q8_fused_done,
                   bool is_rk4v4) {
    if (q8_fused_done) *q8_fused_done = false;
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16 || n_head % n_kv != 0)
        throw std::invalid_argument("q4_qsa_attend: unsupported head geometry");
    const bool fuse_q8 = (q8_out != nullptr) && ((q4_d6b_v05_mask() & 4) != 0);
    if (is_rk4v4) {
        if (rows <= 16 && part_buf != nullptr &&
            fdec_qsa_rk4v4_int8tc_sm75(q, kq8, vq8, sel_ids, sel_cap, sel_count, fuse_q8 ? nullptr : out, part_buf, part_floats,
                                       dim, n_head, n_kv, rows, scale, ring, stream, pos, at, hot_margin,
                                       fuse_q8 ? q8_out : nullptr, fuse_q8 ? gate_qg : nullptr)) {
            if (fuse_q8 && q8_fused_done) *q8_fused_done = true;
            launched("q4_qsa_attend_rk4v4_int8tc");
            return;
        }
        if (out != nullptr &&
            fattn_rk4v4_qsa_sm75(q, kq8, vq8, sel_ids, sel_cap, sel_count, out,
                                 dim, n_head, n_kv, rows, scale, ring, stream, pos, at, hot_margin,
                                 part_buf, part_floats)) {
            launched("q4_qsa_attend_rk4v4_fattn_sm75");
            return;
        }
        throw std::runtime_error("q4_qsa_attend: rk4v4 requires CUDA sm_75 fdec/fattn support (dim=256)");
    }
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    const bool hybrid_uva = is_q8 && kq8.h_codes && kq8.h_scales && vq8.h_codes && vq8.h_scales &&
                            ring > 0 && (ring & (ring - 1)) == 0;
    if (is_q8 && rows <= 16 && part_buf != nullptr &&
        fdec_qsa_q8_int8tc_sm75(q, kq8, vq8, sel_ids, sel_cap, sel_count, fuse_q8 ? nullptr : out, part_buf, part_floats,
                                dim, n_head, n_kv, rows, scale, ring, stream, pos, at, hot_margin,
                                fuse_q8 ? q8_out : nullptr, fuse_q8 ? gate_qg : nullptr)) {
        if (fuse_q8 && q8_fused_done) *q8_fused_done = true;
        launched("q4_qsa_attend_int8tc");
        return;
    }
    if (is_q8 && rows > 16 &&
        fattn_q8_qsa_sm75(q, kq8, vq8, sel_ids, sel_cap, sel_count, out,
                          dim, n_head, n_kv, rows, scale, ring, stream, pos, at, hot_margin,
                          part_buf, part_floats)) {
        launched("q4_qsa_attend_fattn_sm75");
        return;
    }
    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = (size_t) rows * n_head * n_chunks * dim;
    const size_t ml_floats = (size_t) rows * n_head * n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (hybrid_uva) {
            if (G <= 8)
                q4_qsa_attend_split_kernel<true, 8, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring, (long long) pos, at, hot_margin);
            else
                q4_qsa_attend_split_kernel<true, 16, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring, (long long) pos, at, hot_margin);
        } else if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_split_kernel<true, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<true, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_split_kernel<false, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<false, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        }
        q4_qsa_merge_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, n_chunks, dim, n_head);
    } else {
        const dim3 blocks(n_kv, rows);
        if (hybrid_uva) {
            if (G == 8)
                q4_qsa_attend_batch_kernel<true, 8, true, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring, (long long) pos, at, hot_margin);
            else if (G <= 8)
                q4_qsa_attend_batch_kernel<true, 8, false, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring, (long long) pos, at, hot_margin);
            else
                q4_qsa_attend_batch_kernel<true, 16, false, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring, (long long) pos, at, hot_margin);
        } else if (G == 8) {
            if (is_q8)
                q4_qsa_attend_batch_kernel<true, 8, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<false, 8, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<true, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<true, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<false, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<false, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        }
    }
    launched("q4_qsa_attend");
}

void q4_qsa_pa_dequant(const int8_t* codes, const uint16_t* scales, uint16_t* pool, int n_kv, int dim, int ncells, void* stream) {
    if (ncells <= 0 || dim <= 0 || n_kv <= 0) return;
    const size_t tot = (size_t) ncells * (size_t) n_kv * (size_t) dim;
    const int threads = 256; int blocks = (int) ((tot + threads - 1) / threads); if (blocks > 4096) blocks = 4096;
    q4_qsa_pa_dequant_kernel<<<blocks, threads, 0, cs(stream)>>>(codes, scales, pool, n_kv, dim, ncells);
    launched("q4_qsa_pa_dequant");
}
void q4_qsa_pa_steps(const int32_t* counts, int32_t* steps, int n, void* stream) {
    if (n <= 0) return;
    q4_qsa_pa_steps_kernel<<<(n + 255) / 256, 256, 0, cs(stream)>>>(counts, steps, n);
    launched("q4_qsa_pa_steps");
}

void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    q4_mtp_eh_concat_kernel<<<rows * hc, 256, 0, cs(stream)>>>(
        e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    launched("q4_mtp_eh_concat");
}

void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream) {
    if (rows <= 0) return;
    const size_t total = (size_t) rows * (na + nb);
    q4_split_2d_kernel<<<grid_div(total, 256), 256, 0, cs(stream)>>>(in, out_a, out_b, na, nb, rows);
    launched("q4_split_2d");
}

bool q4_gdn_v05_enabled() {
#if !defined(__HIPCC__)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_V05");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        return major == 7 && minor == 5;
    }();
    return on;
#else
    return false;
#endif
}

int q4_d4_v05_mask() {
#if !defined(__HIPCC__)
    static const int mask = [] {
        const char* v = std::getenv("STRATA_D4_V05");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
        return 15;
    }();
    return mask;
#else
    return 0;
#endif
}

void q4_set_i32(int* dst, int val, void* stream) {
    if (!dst) return;
    q4_set_i32_kernel<<<1, 32, 0, cs(stream)>>>(dst, val);
    launched("q4_set_i32");
}

void q4_gdn_decode_fused_pp_ind(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                float* past, float* qkv_log, float* alpha_log, float* beta_log,
                                const float* dt, const float* a, float* s_bank0, float* s_bank1,
                                const int* d_bank, bool windowed_swap,
                                const float* o_norm, float* out, void* out_xq, int s_dim, int v_heads,
                                int k_heads, int rows, float eps, void* stream, float* snap_past,
                                size_t past_stride, unsigned snaps_past) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused_pp_ind: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const unsigned sn_p = snap_past ? snaps_past : 0u;

    launch_pdl(q4_gdn_conv_l2_gates_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, qkv_log, alpha_log, beta_log, dt, a,
               s_dim, k_heads, v_heads, rows, eps, snap_past, past_stride, sn_p);
    launched("q4_gdn_conv_l2_gates");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_pp_ind_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               qkv_log, alpha_log, beta_log, s_bank0, s_bank1, d_bank, windowed_swap ? 1 : 0,
               out, s_dim, v_heads, k_heads, rows);
    launched("q4_gdn_state_reg_pp_ind");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

void q4_gdn_decode_fused_pp(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            float* past, float* qkv_log, float* alpha_log, float* beta_log,
                            const float* dt, const float* a, const float* s_in, float* s_out,
                            const float* o_norm, float* out, void* out_xq, int s_dim, int v_heads,
                            int k_heads, int rows, float eps, void* stream, float* snap_past,
                            size_t past_stride, unsigned snaps_past) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused_pp: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const unsigned sn_p = snap_past ? snaps_past : 0u;

    launch_pdl(q4_gdn_conv_l2_gates_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, qkv_log, alpha_log, beta_log, dt, a,
               s_dim, k_heads, v_heads, rows, eps, snap_past, past_stride, sn_p);
    launched("q4_gdn_conv_l2_gates");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_pp_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               qkv_log, alpha_log, beta_log, s_in, s_out, out, s_dim, v_heads, k_heads, rows);
    launched("q4_gdn_state_reg_pp");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

void q4_gdn_replay_all_layers(const float* qkv_log, const float* alpha_log, const float* beta_log,
                              float* const* s_ptrs, int n_gdn, int max_win, int s_dim, int v_heads,
                              int k_heads, int n_replay, void* stream) {
    if (n_replay <= 0 || n_gdn <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_replay_all_layers: requires s_dim == 128");
    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks_per_layer = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    q4_gdn_replay_all_layers_kernel<4><<<dim3((unsigned) blocks_per_layer, (unsigned) n_gdn), threads, 0, cs(stream)>>>(
        qkv_log, alpha_log, beta_log, s_ptrs, max_win, s_dim, v_heads, k_heads, n_replay);
    launched("q4_gdn_replay_all_layers");
}

void q4_restore_small_snap(float* const* dst_ptrs, const float* src_snap,
                           size_t ple_n, size_t past_n, int n_gdn, void* stream) {
    if (n_gdn <= 0) return;
    const size_t max_n4 = std::max(ple_n, past_n) >> 2;
    const unsigned blocks = (unsigned) std::min<size_t>(32, (max_n4 + 255) / 256);
    q4_restore_small_snap_kernel<<<dim3(std::max(1u, blocks), (unsigned) (1 + n_gdn)), 256, 0, cs(stream)>>>(
        dst_ptrs, src_snap, ple_n, past_n);
    launched("q4_restore_small_snap");
}

void q4_gdn_copy_bank(float* const* dst_ptrs, float* const* src_ptrs,
                      int n_gdn, size_t s_n, void* stream) {
    if (n_gdn <= 0 || s_n == 0) return;
    const size_t s_n4 = s_n >> 2;
    const unsigned blocks = (unsigned) std::min<size_t>(256, (s_n4 + 255) / 256);
    q4_gdn_copy_bank_kernel<<<dim3(std::max(1u, blocks), (unsigned) n_gdn), 256, 0, cs(stream)>>>(
        dst_ptrs, src_ptrs, s_n4);
    launched("q4_gdn_copy_bank");
}

void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, float* snap_past, float* snap_state,
                         size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const unsigned sn_p = snap_past ? snaps : 0u;
    const unsigned sn_s = snap_state ? snaps : 0u;

    launch_pdl(q4_gdn_conv_l2_gates_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
               s_dim, k_heads, v_heads, rows, eps, snap_past, stride, sn_p);
    launched("q4_gdn_conv_l2_gates");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               qkv_tmp, alpha_tmp, beta_tmp, state, out, s_dim, v_heads, k_heads, rows, snap_state, stride, sn_s);
    launched("q4_gdn_state_reg");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("q4_swiglu_clamp_q8_1: requires n % 32 == 0");
    launch_pdl(q4_swiglu_clamp_q8_1_kernel, dim3(grid_div(n, 256), rows), dim3(256), 0, cs(stream),
               gate, up, (QB*) q8, n, limit);
    launched("q4_swiglu_clamp_q8_1");
}

template <int MAX_T>
void launch_gr_down_q8(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                       int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, true, 8>, dim3(n_out), dim3(256), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, false, 8>, dim3(n_out), dim3(256), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_q6k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q6KB*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q6KB*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_bf16(const void* w, const float* xn_f32, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                         int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream, float* part_scratch) {
    if (!lo_xq && rows >= 2 && part_scratch != nullptr && q8_cnt != nullptr &&
        (hc_dim % 1024) == 0 && hc_dim >= 8 * n_out && ((n_out + 15) >> 4) <= 64) {
        const dim3 grid((unsigned) ((n_out + 15) >> 4), 8u);
        #if !defined(__HIPCC__)
        static const bool gr_bf16_dn_tc_on = [] {
            const char* v = std::getenv("STRATA_GR_BF16_TC");
            return !(v != nullptr && v[0] != '\0' && std::atoi(v) == 0);
        }();
        static const int gr_dn_tc_splits = [] {
            const char* v = std::getenv("STRATA_GR_DOWN_TC_SPLITS");
            if (v != nullptr && v[0] != '\0') return std::atoi(v);
            return 16;
        }();
        if (gr_bf16_dn_tc_on && rows >= 2 && rows <= 8 && gr_dn_tc_splits == 16 && (hc_dim % 2048) == 0 && (size_t) 16 * (size_t) n_out <= (size_t) hc_dim) {
            launch_pdl(q4_gr_down_bf16_tc_sm75_kernel<16>, dim3((unsigned) ((n_out + 15) >> 4), 16u), dim3(128), 0, cs(stream), (const uint16_t*) w, xn_f32, part_scratch, lo, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows);
        } else if (gr_bf16_dn_tc_on && rows >= 2 && rows <= 8 && (hc_dim % ((8) * 128)) == 0) {
            launch_pdl(q4_gr_down_bf16_tc_sm75_kernel<8>, grid, dim3(128), 0, cs(stream), (const uint16_t*) w, xn_f32, part_scratch, lo, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows);
        } else
        #endif
        launch_pdl(q4_gr_down_bf16_16r_sk_sm75_kernel<MAX_T, 8>, grid, dim3(256), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, part_scratch, lo, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows);
        return;
    }
    if (!lo_xq && (n_out & 1) == 0 && hc_dim >= 4096) {
        launch_pdl(q4_gr_down_bf16_2r_sm75_kernel<MAX_T>, dim3((unsigned) (n_out >> 1)), dim3(256), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, lo, inject, hc_dim, hc_lr, hc, rows);
        return;
    }
    if (lo_xq)
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_up_q6k(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                      unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q8(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                     unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_bf16(const void* w_up, const float* lo_f32, const float* xn, float* mixed, void* mixed_xq,
                       unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
#if !defined(__HIPCC__)
    static const bool gr_bf16_tc_on = [] {
        const char* v = std::getenv("STRATA_GR_BF16_TC");
        return !(v != nullptr && v[0] != '\0' && std::atoi(v) == 0);
    }();
    // SHALE_V08_TP2_PHASE3_STEP3B: 256T 50-reg HMMA beat 512T 62-reg by 1.2ms; default 0 (256T + prefetch)
    static const bool gr_up_tc_512t_on = [] {
        const char* v = std::getenv("STRATA_GR_UP_TC_512T");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (gr_bf16_tc_on && hc == 4 && hc_lr == 256 && (n_embd & 31) == 0 && rows >= 2 && rows <= 8) {
        if (gr_up_tc_512t_on) {
            if (mixed_xq)
                launch_pdl(q4_gr_up_bf16_tc_512t_sm75_kernel<true>, dim3((unsigned) (n_embd >> 5)), dim3(512), 0, cs(stream),
                           (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) mixed_xq, n_embd, rows);
            else
                launch_pdl(q4_gr_up_bf16_tc_512t_sm75_kernel<false>, dim3((unsigned) (n_embd >> 5)), dim3(512), 0, cs(stream),
                           (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) nullptr, n_embd, rows);
            return;
        }
        if (mixed_xq)
            launch_pdl(q4_gr_up_bf16_tc_sm75_kernel<true>, dim3((unsigned) (n_embd >> 5)), dim3(256), 0, cs(stream),
                       (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) mixed_xq, n_embd, rows);
        else
            launch_pdl(q4_gr_up_bf16_tc_sm75_kernel<false>, dim3((unsigned) (n_embd >> 5)), dim3(256), 0, cs(stream),
                       (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) nullptr, n_embd, rows);
        return;
    }
#endif
    if (hc_lr == 256 && (n_embd & 31) == 0) {
        if (mixed_xq)
            launch_pdl(q4_gr_up_bf16_32c_sm75_kernel<MAX_T, true>, dim3((unsigned) (n_embd >> 5)), dim3(512), 0, cs(stream),
                       (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) mixed_xq, n_embd, hc, rows);
        else
            launch_pdl(q4_gr_up_bf16_32c_sm75_kernel<MAX_T, false>, dim3((unsigned) (n_embd >> 5)), dim3(512), 0, cs(stream),
                       (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) nullptr, n_embd, hc, rows);
        return;
    }
    if (mixed_xq)
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

// ---- 6D. Turing (sm_75) INT8 Tensor Core GR Up / Down Fast Paths (STRATA_DECODE_KERNELS_SM75=1/0) ----
#if !defined(__HIPCC__)
__device__ __forceinline__ uint32_t q4_smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(p16[0]) | (uint32_t(p16[1]) << 16);
}
__device__ __forceinline__ float q4_smem_ld_fp16_b2(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}
__device__ __forceinline__ void q4_mma_m16n8k32_sm75(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(b0), "r"(a2), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3]) : "r"(a1), "r"(b0), "r"(a3), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// 16 output cols/block (grid = n_embd / 16 = 128), 256 threads (8 warps), hc == 4, hc_lr == 256 (nb = 8).
// Coalesced Q8_0 staging + bank-conflict-free s_xq[8][8][9] + sm_75 m8n8k16 INT8 TC, ZERO __threadfence/atomics.
// REG:39 STACK:0 LOCAL:0.
__global__ void __launch_bounds__(256, 4)
q4_gr_up_q8_tc_sm75_kernel(const Q80B* __restrict__ w_up, const QB* __restrict__ lo_xq,
                           const float* __restrict__ xn, float* __restrict__ mixed,
                           int n_embd, int hc, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int d_base = (int) blockIdx.x << 4;

    __shared__ uint32_t s_xq[8][8][9];
    __shared__ float s_dx[8][9];
    __shared__ alignas(16) uint32_t s_w[16][68];
    __shared__ float s_red[8][8][17];

    {
        const int idx64 = tid >> 2;
        const int sub4 = tid & 3;
        const int t = idx64 >> 3;
        const int b = idx64 & 7;
        if (t < rows) {
            const QB& blk = lo_xq[(size_t) t * 8 + b];
            if (sub4 == 0) s_dx[b][t] = __low2float(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            s_xq[b][t][sub4 * 2 + 0] = s32[sub4 * 2 + 0];
            s_xq[b][t][sub4 * 2 + 1] = s32[sub4 * 2 + 1];
        } else {
            if (sub4 == 0) s_dx[b][t] = 0.0f;
            s_xq[b][t][sub4 * 2 + 0] = 0u;
            s_xq[b][t][sub4 * 2 + 1] = 0u;
        }
    }
    __syncthreads();

    float mix_out = 0.0f;
    const int my_tk = tid >> 4;
    const int my_lr = tid & 15;
    const int b = warp;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const float dx0 = s_dx[b][t0];
    const float dx1 = s_dx[b][t1];
    const uint32_t b0 = s_xq[b][g][tig];
    const uint32_t b1 = s_xq[b][g][4 + tig];

    for (int c = 0; c < hc; ++c) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int lr = warp * 2 + rr;
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(w_up + ((size_t) c * n_embd + d_base + lr) * 8);
            s_w[lr][lane] = __ldg(p32 + lane);
            s_w[lr][lane + 32] = __ldg(p32 + lane + 32);
            if (lane < 4) s_w[lr][lane + 64] = __ldg(p32 + lane + 64);
        }
        __syncthreads();
        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(s_w[g]) + b * 34;
        const uint8_t* p1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]) + b * 34;
        const float dw0 = q4_smem_ld_fp16_b2(p0);
        const float dw1 = q4_smem_ld_fp16_b2(p1);
        const uint32_t a0 = q4_smem_ld32_b2(p0 + 2 + tig * 4);
        const uint32_t a2 = q4_smem_ld32_b2(p0 + 18 + tig * 4);
        const uint32_t a1 = q4_smem_ld32_b2(p1 + 2 + tig * 4);
        const uint32_t a3 = q4_smem_ld32_b2(p1 + 18 + tig * 4);
        int32_t d[4] = {0, 0, 0, 0};
        q4_mma_m16n8k32_sm75(d, a0, a1, a2, a3, b0, b1);
        s_red[b][t0][g] = dw0 * dx0 * (float) d[0];
        s_red[b][t1][g] = dw0 * dx1 * (float) d[1];
        s_red[b][t0][8 + g] = dw1 * dx0 * (float) d[2];
        s_red[b][t1][8 + g] = dw1 * dx1 * (float) d[3];
        __syncthreads();
        if (my_tk < rows) {
            float gv = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) gv += s_red[w][my_tk][my_lr];
            const float xv = xn[((size_t) my_tk * hc + c) * n_embd + d_base + my_lr];
            mix_out = fmaf(xv, q4_sigmoid(gv), mix_out);
        }
        __syncthreads();
    }
    if (my_tk < rows) {
        mixed[(size_t) my_tk * n_embd + d_base + my_lr] = mix_out * (1.0f / (float) hc);
    }
#else
    (void) w_up; (void) lo_xq; (void) xn; (void) mixed; (void) n_embd; (void) hc; (void) rows;
#endif
}

__global__ void __launch_bounds__(256)
q4_quant_q8_1_sm75_kernel(const float* __restrict__ in, QB* __restrict__ out, int n, int rows) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (i < n && t < rows) {
        q8_put(out + (size_t) t * (n >> 5), i, in[(size_t) t * n + i]);
    }
}

// Split-K INT8 TC GR Down Q8_0 (hc_dim % 4096 == 0, ks=16, 128 threads, REG:34 STACK:0 LOCAL:0).
__global__ void __launch_bounds__(128, 8)
q4_gr_down_q8_tc_splitk_sm75_kernel(const Q80B* __restrict__ w, const QB* __restrict__ xn_xq,
                                    float* __restrict__ part_out, int hc_dim, int n_out, int rows, int k_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r_base = (int) blockIdx.x * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;
    const int nb32 = hc_dim >> 5;
    const int ks = (int) blockIdx.y;
    const int blks_per_ks = nb32 / k_splits;
    const int k_start = ks * blks_per_ks;
    const int k_end = k_start + blks_per_ks;

    __shared__ uint32_t s_xq[8][8][9];
    __shared__ float s_dx[8][9];
    __shared__ alignas(16) uint32_t s_w[16][68];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    for (int kb = k_start; kb < k_end; kb += 8) {
        const int idx64 = tid >> 1;
        const int sub2 = tid & 1;
        const int t = idx64 >> 3;
        const int b_in = idx64 & 7;
        if (t < rows) {
            const QB& blk = xn_xq[(size_t) t * nb32 + kb + b_in];
            if (sub2 == 0) s_dx[b_in][t] = __low2float(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs) + sub2 * 4;
            s_xq[b_in][t][sub2 * 4 + 0] = s32[0];
            s_xq[b_in][t][sub2 * 4 + 1] = s32[1];
            s_xq[b_in][t][sub2 * 4 + 2] = s32[2];
            s_xq[b_in][t][sub2 * 4 + 3] = s32[3];
        } else {
            if (sub2 == 0) s_dx[b_in][t] = 0.0f;
            s_xq[b_in][t][sub2 * 4 + 0] = 0u;
            s_xq[b_in][t][sub2 * 4 + 1] = 0u;
            s_xq[b_in][t][sub2 * 4 + 2] = 0u;
            s_xq[b_in][t][sub2 * 4 + 3] = 0u;
        }
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int lr = warp * 4 + rr;
            if (r_base + lr < n_out) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(w + (size_t) (r_base + lr) * nb32 + kb);
                s_w[lr][lane] = __ldg(p32 + lane);
                s_w[lr][lane + 32] = __ldg(p32 + lane + 32);
                if (lane < 4) s_w[lr][lane + 64] = __ldg(p32 + lane + 64);
            }
        }
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b = warp + pass * 4;
            const uint8_t* p0 = reinterpret_cast<const uint8_t*>(s_w[g]) + b * 34;
            const uint8_t* p1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]) + b * 34;
            const float dw0 = v0 ? q4_smem_ld_fp16_b2(p0) : 0.0f;
            const float dw1 = v1 ? q4_smem_ld_fp16_b2(p1) : 0.0f;
            const uint32_t a0 = v0 ? q4_smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
            const uint32_t a2 = v0 ? q4_smem_ld32_b2(p0 + 18 + tig * 4) : 0u;
            const uint32_t a1 = v1 ? q4_smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
            const uint32_t a3 = v1 ? q4_smem_ld32_b2(p1 + 18 + tig * 4) : 0u;
            const uint32_t b0 = s_xq[b][g][tig];
            const uint32_t b1 = s_xq[b][g][4 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            q4_mma_m16n8k32_sm75(d, a0, a1, a2, a3, b0, b1);
            acc[0] = fmaf(dw0 * s_dx[b][t0], (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * s_dx[b][t1], (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * s_dx[b][t0], (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * s_dx[b][t1], (float) d[3], acc[3]);
        }
        __syncthreads();
    }
    __shared__ float s_red[4][8][17];
    s_red[warp][t0][g] = acc[0];
    s_red[warp][t1][g] = acc[1];
    s_red[warp][t0][8 + g] = acc[2];
    s_red[warp][t1][8 + g] = acc[3];
    __syncthreads();
    if (tid < rows * 16) {
        const int tk = tid >> 4;
        const int lr = tid & 15;
        if (r_base + lr < n_out) {
            part_out[((size_t) ks * rows + tk) * n_out + r_base + lr] =
                s_red[0][tk][lr] + s_red[1][tk][lr] + s_red[2][tk][lr] + s_red[3][tk][lr];
        }
    }
#else
    (void) w; (void) xn_xq; (void) part_out; (void) hc_dim; (void) n_out; (void) rows; (void) k_splits;
#endif
}

__global__ void __launch_bounds__(256)
q4_gr_down_tc_epilogue_sm75_kernel(const float* __restrict__ part_out, float* __restrict__ lo,
                                   QB* __restrict__ lo_xq, float* __restrict__ inject,
                                   int hc_lr, int hc, int n_out, int rows, int k_splits) {
    const int r = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (r >= n_out || t >= rows) return;
    float s = 0.0f;
    for (int ks = 0; ks < k_splits; ++ks) s += part_out[((size_t) ks * rows + t) * n_out + r];
    if (r >= hc_lr) {
        if (inject != nullptr) inject[(size_t) t * hc + (r - hc_lr)] = s;
        return;
    }
    const float v = s * (1.0f / (float) hc);
    const float y = v * q4_sigmoid(v);
    lo[(size_t) t * hc_lr + r] = y;
    if (lo_xq != nullptr) q8_put(lo_xq + (size_t) t * (hc_lr >> 5), r, y);
}

// ---- Arch 5C: Dual-Plane Q8_0 SoA Hyper-Connection Kernels (LDG.E.EF.128, STACK==0, LOCAL==0) ----
// Fused GR Up Q8_0 Dual-Plane SoA + INT8 TC + Direct Warp Q8_1 Quantization (32 output cols/CTA).
// Loads all 32 rows in one pass (2x LDG.E.EF.128/thread), executes both 16-row MMA passes in ONE barrier window,
// cuts __syncthreads() in half (16 -> 8), ZERO wasted threads, ZERO q4_quant_q8_1 launches!
__global__ void __launch_bounds__(256, 2)
q4_gr_up_q8_soa_tc_fused_sm75_kernel(const uint8_t* __restrict__ w_up_soa, const QB* __restrict__ lo_xq,
                                     const float* __restrict__ xn, float* __restrict__ mixed,
                                     QB* __restrict__ mixed_xq, int n_embd, int hc, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int d_base = (int) blockIdx.x << 5;
    const int n_out  = hc * n_embd;

    const uint4* w_qs4 = reinterpret_cast<const uint4*>(w_up_soa);
    const uint4* w_d4  = reinterpret_cast<const uint4*>(w_up_soa + (size_t) n_out * 256u);

    __shared__ uint32_t s_xq[8][8][9];
    __shared__ float    s_dx[8][9];
    // SHALE_V08_TP2_PHASE2E_COMBO1: 16B-aligned stride 68 enables STS.128 (4x fewer STS, 0 bank conflicts: 4g mod 32)
    __shared__ alignas(16) uint32_t s_w[32][68];
    __shared__ alignas(16) uint16_t s_d[32][8];
    __shared__ float    s_red[8][8][33];

    {
        const int idx64 = tid >> 2;
        const int sub4  = tid & 3;
        const int t     = idx64 >> 3;
        const int b     = idx64 & 7;
        if (t < rows) {
            const QB& blk = lo_xq[(size_t) t * 8 + b];
            if (sub4 == 0) s_dx[b][t] = __low2float(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            s_xq[b][t][sub4 * 2 + 0] = s32[sub4 * 2 + 0];
            s_xq[b][t][sub4 * 2 + 1] = s32[sub4 * 2 + 1];
        } else {
            if (sub4 == 0) s_dx[b][t] = 0.0f;
            s_xq[b][t][sub4 * 2 + 0] = 0u;
            s_xq[b][t][sub4 * 2 + 1] = 0u;
        }
    }

    const int r16 = tid >> 4;
    const int q16 = tid & 15;
    // Prefetch c = 0 weights while loading s_xq!
    uint4 wv0 = __ldcs(w_qs4 + (size_t) (d_base + r16) * 16u + q16);
    uint4 wv1 = __ldcs(w_qs4 + (size_t) (d_base + 16 + r16) * 16u + q16);
    uint4 dv_cur = (tid < 32) ? __ldcs(w_d4 + (size_t) (d_base + tid)) : make_uint4(0u, 0u, 0u, 0u);

    __syncthreads();

    const int b  = warp;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const float dx0 = s_dx[b][t0];
    const float dx1 = s_dx[b][t1];
    const uint32_t b0 = s_xq[b][g][tig];
    const uint32_t b1 = s_xq[b][g][4 + tig];

    float mix_out = 0.0f;

    for (int c = 0; c < hc; ++c) {
        *reinterpret_cast<uint4*>(&s_w[r16][q16 * 4]) = wv0;
        *reinterpret_cast<uint4*>(&s_w[16 + r16][q16 * 4]) = wv1;
        if (tid < 32) {
            *reinterpret_cast<uint4*>(s_d[tid]) = dv_cur;
        }
        // Issue software-pipelined prefetch for c + 1!
        if (c + 1 < hc) {
            const int nxt_base = (c + 1) * n_embd + d_base;
            wv0 = __ldcs(w_qs4 + (size_t) (nxt_base + r16) * 16u + q16);
            wv1 = __ldcs(w_qs4 + (size_t) (nxt_base + 16 + r16) * 16u + q16);
            if (tid < 32) dv_cur = __ldcs(w_d4 + (size_t) (nxt_base + tid));
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int ro = h * 16;
            const float dw0 = __half2float(*reinterpret_cast<const half*>(&s_d[ro + g][b]));
            const float dw1 = __half2float(*reinterpret_cast<const half*>(&s_d[ro + 8 + g][b]));
            const uint32_t a0 = s_w[ro + g][b * 8 + tig];
            const uint32_t a2 = s_w[ro + g][b * 8 + 4 + tig];
            const uint32_t a1 = s_w[ro + 8 + g][b * 8 + tig];
            const uint32_t a3 = s_w[ro + 8 + g][b * 8 + 4 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            q4_mma_m16n8k32_sm75(d, a0, a1, a2, a3, b0, b1);
            s_red[b][t0][ro + g]     = dw0 * dx0 * (float) d[0];
            s_red[b][t1][ro + g]     = dw0 * dx1 * (float) d[1];
            s_red[b][t0][ro + 8 + g] = dw1 * dx0 * (float) d[2];
            s_red[b][t1][ro + 8 + g] = dw1 * dx1 * (float) d[3];
        }
        __syncthreads();
        if (warp < rows) {
            float gv = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) gv += s_red[w][warp][lane];
            const float xv = xn[((size_t) warp * hc + c) * n_embd + d_base + lane];
            mix_out = fmaf(xv, q4_sigmoid(gv), mix_out);
        }
        if (c + 1 < hc) __syncthreads();
    }
    if (warp < rows) {
        const float val = mix_out * (1.0f / (float) hc);
        mixed[(size_t) warp * n_embd + d_base + lane] = val;
        if (mixed_xq != nullptr) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d_base + lane, val);
        }
    }
#else
    (void) w_up_soa; (void) lo_xq; (void) xn; (void) mixed; (void) mixed_xq; (void) n_embd; (void) hc; (void) rows;
#endif
}

// SHALE_V08_TP2_PHASE2I_STEP2: Direct FP16 gr_lo_ SiLU+quant kernel (eliminates 320x tp2_f16_to_f32_u4, 0 spill) + wrappers
__global__ void __launch_bounds__(256)
q4_gr_silu_i8m_inj4_f16_kernel(const __half* __restrict__ lo_h, const float* __restrict__ inj_part,
                               void* __restrict__ lo_i8m, float* __restrict__ inject,
                               int hc_lr, int hc, int rows) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const float inv_hc = 1.0f / float(hc);
    const __half* const src_h = lo_h + (size_t) t * (size_t) hc_lr;

    if (tid < 4 && inject != nullptr && inj_part != nullptr) {
        const float* const ip = inj_part + (size_t) t * 16u;
        inject[(size_t) t * 4u + (size_t) tid] = (ip[tid] + ip[4 + tid]) + (ip[8 + tid] + ip[12 + tid]);
    }

    const size_t total_elems = (size_t) rows * (size_t) hc_lr;
    uint32_t* const i8_q  = reinterpret_cast<uint32_t*>(lo_i8m) + (((size_t) t * (size_t) hc_lr) >> 2);
    float* const    d_all = reinterpret_cast<float*>(reinterpret_cast<char*>(lo_i8m) + total_elems);
    float* const    i8_d  = d_all + (size_t) t * (size_t) (hc_lr >> 5);
    float* const    i8_ds = d_all + (total_elems >> 5) + (size_t) t * (size_t) (hc_lr >> 5);

    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + tid;
        const bool active = k < hc_lr;
        float y = 0.0f;
        if (active) {
            const float v = __half2float(src_h[k]) * inv_hc;
            y = v * q4_sigmoid(v);
        }
        float amax = fabsf(y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d_inv = 127.0f / amax;
        const int c = amax == 0.0f ? 0 : (int) roundf(y * d_inv);
        int sum = c;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const int c1 = __shfl_down_sync(0xffffffffu, c, 1);
        const int c2 = __shfl_down_sync(0xffffffffu, c, 2);
        const int c3 = __shfl_down_sync(0xffffffffu, c, 3);
        if (active && (lane & 3) == 0) {
            i8_q[k >> 2] = (uint32_t) (c & 255) | ((uint32_t) (c1 & 255) << 8)
                         | ((uint32_t) (c2 & 255) << 16) | ((uint32_t) (c3 & 255) << 24);
        }
        if (active && lane == 0) {
            const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            i8_d[k >> 5]  = scale;
            i8_ds[k >> 5] = scale * (float) sum;
        }
    }
}

void q4_gr_silu_i8m_inj4_f16(const void* lo_f16, const float* inj_part, void* lo_i8m, float* inject,
                             int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    q4_gr_silu_i8m_inj4_f16_kernel<<<(unsigned) rows, 256, 0, cs(stream)>>>(
        reinterpret_cast<const __half*>(lo_f16), inj_part, lo_i8m, inject, hc_lr, hc, rows);
    launched("q4_gr_silu_i8m_inj4_f16");
}

bool q4_gr_up_gate_mean_i8m_sm75_canon(const void* w_up, const void* lo_i8m, const void* xn,
                                       float* mixed, void* mixed_f16,
                                       int n_embd, int hc, int hc_lr, int rows, void* stream) {
#if !defined(__HIPCC__)
    if (!w_up || !lo_i8m || !xn || !mixed || !mixed_f16 || n_embd != 2048 || hc != 4 || hc_lr != 256 || rows <= 0)
        return false;
    const uint8_t* const  w_qs = reinterpret_cast<const uint8_t*>(w_up);
    const uint16_t* const w_d  = reinterpret_cast<const uint16_t*>(w_qs + (size_t) hc * (size_t) n_embd * (size_t) hc_lr);
    const uint8_t* const  lo_q = reinterpret_cast<const uint8_t*>(lo_i8m);
    const float* const    lo_d = reinterpret_cast<const float*>(lo_q + (size_t) rows * (size_t) hc_lr);
    static bool init_canon_carve = false;
    if (!init_canon_carve) {
        (void) cudaFuncSetAttribute(q4_gr_up_gate_mean_i8m_sm75_kernel<false, true, true, true, true>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        init_canon_carve = true;
    }
    const dim3 grid((unsigned) (n_embd >> 5), (unsigned) ((rows + 63) >> 6));
    q4_gr_up_gate_mean_i8m_sm75_kernel<false, true, true, true, true><<<grid, 256, 0, cs(stream)>>>(
        w_qs, w_d, lo_q, lo_d, xn, mixed, nullptr, reinterpret_cast<__half*>(mixed_f16), n_embd, rows);
    launched("q4_gr_up_gate_mean_i8m_sm75_canon");
    return true;
#else
    (void) w_up; (void) lo_i8m; (void) xn; (void) mixed; (void) mixed_f16;
    (void) n_embd; (void) hc; (void) hc_lr; (void) rows; (void) stream;
    return false;
#endif
}

// SHALE_V08_TP2_PHASE2E_TURBO: 512-thread (16 warps/SM = 2x occupancy) GR Up Q8_0 SoA INT8 TC + Direct Warp Q8_1 Quantization.
// Warps 0..7 (h=0) and Warps 8..15 (h=1) run both 16-row MMA passes in parallel, 1x LDG.128 + 1x STS.128 per thread, 0 spill.
// SHALE_V08_TP2_PHASE4B_W16: Single-Read Weight 512T Q8_0 SoA GR Up INT8 TC for rows=9..16 (31.3KB SMEM, 16/16 warps active, 0 spill!)
__global__ void __launch_bounds__(512, 1)
q4_gr_up_q8_soa_tc_fused_512_m16_sm75_kernel(const uint8_t* __restrict__ w_up_soa, const QB* __restrict__ lo_xq,
                                             const float* __restrict__ xn, float* __restrict__ mixed,
                                             QB* __restrict__ mixed_xq, int n_embd, int hc, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int d_base = (int) blockIdx.x << 5;
    const int n_out  = hc * n_embd;

    const uint4* w_qs4 = reinterpret_cast<const uint4*>(w_up_soa);
    const uint4* w_d4  = reinterpret_cast<const uint4*>(w_up_soa + (size_t) n_out * 256u);

    __shared__ uint32_t s_xq[8][16][9];
    __shared__ float    s_dx[8][17];
    __shared__ alignas(16) uint32_t s_w[32][68];
    __shared__ alignas(16) uint16_t s_d[32][8];
    __shared__ float    s_red[8][16][33];

    // 512 threads load 16 tokens * 8 blocks * 4 quarters = 512 quarters in 1 exact pass!
    {
        const int idx128 = tid >> 2;
        const int sub4   = tid & 3;
        const int t      = idx128 >> 3;
        const int b      = idx128 & 7;
        if (t < rows) {
            const QB& blk = lo_xq[(size_t) t * 8 + b];
            if (sub4 == 0) s_dx[b][t] = __low2float(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            s_xq[b][t][sub4 * 2 + 0] = s32[sub4 * 2 + 0];
            s_xq[b][t][sub4 * 2 + 1] = s32[sub4 * 2 + 1];
        } else {
            if (sub4 == 0) s_dx[b][t] = 0.0f;
            s_xq[b][t][sub4 * 2 + 0] = 0u;
            s_xq[b][t][sub4 * 2 + 1] = 0u;
        }
    }

    const int r32 = tid >> 4;
    const int q16 = tid & 15;
    uint4 wv = __ldcs(w_qs4 + (size_t) (d_base + r32) * 16u + q16);
    uint4 dv_cur = (tid < 32) ? __ldcs(w_d4 + (size_t) (d_base + tid)) : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    const int h  = warp >> 3;
    const int b  = warp & 7;
    const int ro = h * 16;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const float dx0 = s_dx[b][t0],     dx1 = s_dx[b][t1];
    const float dx2 = s_dx[b][8 + t0], dx3 = s_dx[b][8 + t1];
    const uint32_t b0_lo = s_xq[b][g][tig],     b1_lo = s_xq[b][g][4 + tig];
    const uint32_t b0_hi = s_xq[b][8 + g][tig], b1_hi = s_xq[b][8 + g][4 + tig];

    float mix_out = 0.0f;
    for (int c = 0; c < hc; ++c) {
        *reinterpret_cast<uint4*>(&s_w[r32][q16 * 4]) = wv;
        if (tid < 32) *reinterpret_cast<uint4*>(s_d[tid]) = dv_cur;
        if (c + 1 < hc) {
            const int nxt_base = (c + 1) * n_embd + d_base;
            wv = __ldcs(w_qs4 + (size_t) (nxt_base + r32) * 16u + q16);
            if (tid < 32) dv_cur = __ldcs(w_d4 + (size_t) (nxt_base + tid));
        }
        __syncthreads();

        const float dw0 = __half2float(*reinterpret_cast<const half*>(&s_d[ro + g][b]));
        const float dw1 = __half2float(*reinterpret_cast<const half*>(&s_d[ro + 8 + g][b]));
        const uint32_t a0 = s_w[ro + g][b * 8 + tig];
        const uint32_t a2 = s_w[ro + g][b * 8 + 4 + tig];
        const uint32_t a1 = s_w[ro + 8 + g][b * 8 + tig];
        const uint32_t a3 = s_w[ro + 8 + g][b * 8 + 4 + tig];

        int32_t d_lo[4] = {0, 0, 0, 0};
        q4_mma_m16n8k32_sm75(d_lo, a0, a1, a2, a3, b0_lo, b1_lo);
        s_red[b][t0][ro + g]         = dw0 * dx0 * (float) d_lo[0];
        s_red[b][t1][ro + g]         = dw0 * dx1 * (float) d_lo[1];
        s_red[b][t0][ro + 8 + g]     = dw1 * dx0 * (float) d_lo[2];
        s_red[b][t1][ro + 8 + g]     = dw1 * dx1 * (float) d_lo[3];

        int32_t d_hi[4] = {0, 0, 0, 0};
        q4_mma_m16n8k32_sm75(d_hi, a0, a1, a2, a3, b0_hi, b1_hi);
        s_red[b][8 + t0][ro + g]     = dw0 * dx2 * (float) d_hi[0];
        s_red[b][8 + t1][ro + g]     = dw0 * dx3 * (float) d_hi[1];
        s_red[b][8 + t0][ro + 8 + g] = dw1 * dx2 * (float) d_hi[2];
        s_red[b][8 + t1][ro + 8 + g] = dw1 * dx3 * (float) d_hi[3];

        __syncthreads();
        if (warp < rows) {
            float gv = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) gv += s_red[w][warp][lane];
            const float xv = xn[((size_t) warp * hc + c) * n_embd + d_base + lane];
            mix_out = fmaf(xv, q4_sigmoid(gv), mix_out);
        }
        if (c + 1 < hc) __syncthreads();
    }
    if (warp < rows) {
        const float val = mix_out * (1.0f / (float) hc);
        mixed[(size_t) warp * n_embd + d_base + lane] = val;
        if (mixed_xq != nullptr) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d_base + lane, val);
        }
    }
#else
    (void) w_up_soa; (void) lo_xq; (void) xn; (void) mixed; (void) mixed_xq; (void) n_embd; (void) hc; (void) rows;
#endif
}

__global__ void __launch_bounds__(512, 1)
q4_gr_up_q8_soa_tc_fused_512_sm75_kernel(const uint8_t* __restrict__ w_up_soa, const QB* __restrict__ lo_xq,
                                         const float* __restrict__ xn, float* __restrict__ mixed,
                                         QB* __restrict__ mixed_xq, int n_embd, int hc, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int d_base = (int) blockIdx.x << 5;
    const int n_out  = hc * n_embd;

    const uint4* w_qs4 = reinterpret_cast<const uint4*>(w_up_soa);
    const uint4* w_d4  = reinterpret_cast<const uint4*>(w_up_soa + (size_t) n_out * 256u);

    __shared__ uint32_t s_xq[8][8][9];
    __shared__ float    s_dx[8][9];
    __shared__ alignas(16) uint32_t s_w[32][68];
    __shared__ alignas(16) uint16_t s_d[32][8];
    __shared__ float    s_red[8][8][33];

    if (tid < 256) {
        const int idx64 = tid >> 2;
        const int sub4  = tid & 3;
        const int t     = idx64 >> 3;
        const int b     = idx64 & 7;
        if (t < rows) {
            const QB& blk = lo_xq[(size_t) t * 8 + b];
            if (sub4 == 0) s_dx[b][t] = __low2float(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            s_xq[b][t][sub4 * 2 + 0] = s32[sub4 * 2 + 0];
            s_xq[b][t][sub4 * 2 + 1] = s32[sub4 * 2 + 1];
        } else {
            if (sub4 == 0) s_dx[b][t] = 0.0f;
            s_xq[b][t][sub4 * 2 + 0] = 0u;
            s_xq[b][t][sub4 * 2 + 1] = 0u;
        }
    }

    const int r32 = tid >> 4;
    const int q16 = tid & 15;
    uint4 wv = __ldcs(w_qs4 + (size_t) (d_base + r32) * 16u + q16);
    uint4 dv_cur = (tid < 32) ? __ldcs(w_d4 + (size_t) (d_base + tid)) : make_uint4(0u, 0u, 0u, 0u);

    __syncthreads();

    const int h  = warp >> 3;
    const int b  = warp & 7;
    const int ro = h * 16;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const float dx0 = s_dx[b][t0];
    const float dx1 = s_dx[b][t1];
    const uint32_t b0 = s_xq[b][g][tig];
    const uint32_t b1 = s_xq[b][g][4 + tig];

    float mix_out = 0.0f;

    for (int c = 0; c < hc; ++c) {
        *reinterpret_cast<uint4*>(&s_w[r32][q16 * 4]) = wv;
        if (tid < 32) {
            *reinterpret_cast<uint4*>(s_d[tid]) = dv_cur;
        }
        if (c + 1 < hc) {
            const int nxt_base = (c + 1) * n_embd + d_base;
            wv = __ldcs(w_qs4 + (size_t) (nxt_base + r32) * 16u + q16);
            if (tid < 32) dv_cur = __ldcs(w_d4 + (size_t) (nxt_base + tid));
        }
        __syncthreads();

        const float dw0 = __half2float(*reinterpret_cast<const half*>(&s_d[ro + g][b]));
        const float dw1 = __half2float(*reinterpret_cast<const half*>(&s_d[ro + 8 + g][b]));
        const uint32_t a0 = s_w[ro + g][b * 8 + tig];
        const uint32_t a2 = s_w[ro + g][b * 8 + 4 + tig];
        const uint32_t a1 = s_w[ro + 8 + g][b * 8 + tig];
        const uint32_t a3 = s_w[ro + 8 + g][b * 8 + 4 + tig];
        int32_t d[4] = {0, 0, 0, 0};
        q4_mma_m16n8k32_sm75(d, a0, a1, a2, a3, b0, b1);
        s_red[b][t0][ro + g]     = dw0 * dx0 * (float) d[0];
        s_red[b][t1][ro + g]     = dw0 * dx1 * (float) d[1];
        s_red[b][t0][ro + 8 + g] = dw1 * dx0 * (float) d[2];
        s_red[b][t1][ro + 8 + g] = dw1 * dx1 * (float) d[3];

        __syncthreads();
        if (warp < rows) {
            float gv = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) gv += s_red[w][warp][lane];
            const float xv = xn[((size_t) warp * hc + c) * n_embd + d_base + lane];
            mix_out = fmaf(xv, q4_sigmoid(gv), mix_out);
        }
        if (c + 1 < hc) __syncthreads();
    }
    if (warp < rows) {
        const float val = mix_out * (1.0f / (float) hc);
        mixed[(size_t) warp * n_embd + d_base + lane] = val;
        if (mixed_xq != nullptr) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d_base + lane, val);
        }
    }
#else
    (void) w_up_soa; (void) lo_xq; (void) xn; (void) mixed; (void) mixed_xq; (void) n_embd; (void) hc; (void) rows;
#endif
}

// Shale v0.5 D2-1: Single-kernel fused Split-K INT8 TC GR Down Q8_0 SoA + last-CTA epilogue (SiLU/hc + inject + Q8_1).
// Eliminates standalone q4_gr_down_tc_epilogue_sm75_kernel launch (~60 calls/r) and covers M=2..8 cleanly!
// SMEM union reuses main-loop tiles for s_red (7.0 KiB/CTA -> 8 CTAs/SM full occupancy on sm_75).
// SHALE_V08_TP2_PHASE4B_W16: Single-Read Weight Split-K Q8_0 SoA GR Down INT8 TC for rows=9..16 (9.8KB SMEM, 0 spill!)
__global__ void __launch_bounds__(128, 4)
q4_gr_down_q8_soa_tc_fused_m16_sm75_kernel(const uint8_t* __restrict__ w_soa, const QB* __restrict__ xn_xq,
                                           float* __restrict__ part_out, float* __restrict__ lo,
                                           QB* __restrict__ lo_xq, float* __restrict__ inject,
                                           unsigned* __restrict__ q8_cnt,
                                           int hc_dim, int hc_lr, int hc, int n_out, int rows, int k_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r_base = (int) blockIdx.x * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;
    const int nb32 = hc_dim >> 5;
    const int n_sb = hc_dim >> 8;
    const int ks = (int) blockIdx.y;
    const int blks_per_ks = nb32 / k_splits;
    const int k_start = ks * blks_per_ks;
    const int k_end = k_start + blks_per_ks;

    const uint4* w_qs4 = reinterpret_cast<const uint4*>(w_soa);
    const uint4* w_d4  = reinterpret_cast<const uint4*>(w_soa + (size_t) n_out * (size_t) hc_dim);

    __shared__ union {
        struct {
            uint32_t s_xq[8][16][9];
            float    s_dx[8][17];
            alignas(16) uint32_t s_w[16][68];
            alignas(16) uint16_t s_d[16][8];
        } m;
        float s_red[4][16][17];
    } sm;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    for (int kb = k_start; kb < k_end; kb += 8) {
        const int sb = kb >> 3;
#pragma unroll
        for (int th = 0; th < 2; ++th) {
            const int idx64 = tid >> 1;
            const int sub2  = tid & 1;
            const int t     = th * 8 + (idx64 >> 3);
            const int b_in  = idx64 & 7;
            if (t < rows) {
                const QB& blk = xn_xq[(size_t) t * nb32 + kb + b_in];
                if (sub2 == 0) sm.m.s_dx[b_in][t] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs) + sub2 * 4;
                sm.m.s_xq[b_in][t][sub2 * 4 + 0] = s32[0];
                sm.m.s_xq[b_in][t][sub2 * 4 + 1] = s32[1];
                sm.m.s_xq[b_in][t][sub2 * 4 + 2] = s32[2];
                sm.m.s_xq[b_in][t][sub2 * 4 + 3] = s32[3];
            } else {
                if (sub2 == 0) sm.m.s_dx[b_in][t] = 0.0f;
                sm.m.s_xq[b_in][t][sub2 * 4 + 0] = 0u;
                sm.m.s_xq[b_in][t][sub2 * 4 + 1] = 0u;
                sm.m.s_xq[b_in][t][sub2 * 4 + 2] = 0u;
                sm.m.s_xq[b_in][t][sub2 * 4 + 3] = 0u;
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid;
            const int lr  = idx >> 4;
            const int q16 = idx & 15;
            if (r_base + lr < n_out) {
                const uint4 wv = __ldcs(w_qs4 + ((size_t) (r_base + lr) * (size_t) n_sb + sb) * 16u + q16);
                *reinterpret_cast<uint4*>(&sm.m.s_w[lr][q16 * 4]) = wv;
            }
        }
        if (tid < 16 && r_base + tid < n_out) {
            *reinterpret_cast<uint4*>(sm.m.s_d[tid]) = __ldcs(w_d4 + (size_t) (r_base + tid) * (size_t) n_sb + sb);
        }
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b = warp + pass * 4;
            const float dw0 = v0 ? __half2float(*reinterpret_cast<const half*>(&sm.m.s_d[g][b])) : 0.0f;
            const float dw1 = v1 ? __half2float(*reinterpret_cast<const half*>(&sm.m.s_d[8 + g][b])) : 0.0f;
            const uint32_t a0 = v0 ? sm.m.s_w[g][b * 8 + tig] : 0u;
            const uint32_t a2 = v0 ? sm.m.s_w[g][b * 8 + 4 + tig] : 0u;
            const uint32_t a1 = v1 ? sm.m.s_w[8 + g][b * 8 + tig] : 0u;
            const uint32_t a3 = v1 ? sm.m.s_w[8 + g][b * 8 + 4 + tig] : 0u;

            int32_t d_lo[4] = {0, 0, 0, 0};
            q4_mma_m16n8k32_sm75(d_lo, a0, a1, a2, a3, sm.m.s_xq[b][g][tig], sm.m.s_xq[b][g][4 + tig]);
            acc0[0] = fmaf(dw0 * sm.m.s_dx[b][t0], (float) d_lo[0], acc0[0]);
            acc0[1] = fmaf(dw0 * sm.m.s_dx[b][t1], (float) d_lo[1], acc0[1]);
            acc0[2] = fmaf(dw1 * sm.m.s_dx[b][t0], (float) d_lo[2], acc0[2]);
            acc0[3] = fmaf(dw1 * sm.m.s_dx[b][t1], (float) d_lo[3], acc0[3]);

            int32_t d_hi[4] = {0, 0, 0, 0};
            q4_mma_m16n8k32_sm75(d_hi, a0, a1, a2, a3, sm.m.s_xq[b][8 + g][tig], sm.m.s_xq[b][8 + g][4 + tig]);
            acc1[0] = fmaf(dw0 * sm.m.s_dx[b][8 + t0], (float) d_hi[0], acc1[0]);
            acc1[1] = fmaf(dw0 * sm.m.s_dx[b][8 + t1], (float) d_hi[1], acc1[1]);
            acc1[2] = fmaf(dw1 * sm.m.s_dx[b][8 + t0], (float) d_hi[2], acc1[2]);
            acc1[3] = fmaf(dw1 * sm.m.s_dx[b][8 + t1], (float) d_hi[3], acc1[3]);
        }
        __syncthreads();
    }
    sm.s_red[warp][t0][g]         = acc0[0];
    sm.s_red[warp][t1][g]         = acc0[1];
    sm.s_red[warp][t0][8 + g]     = acc0[2];
    sm.s_red[warp][t1][8 + g]     = acc0[3];
    sm.s_red[warp][8 + t0][g]     = acc1[0];
    sm.s_red[warp][8 + t1][g]     = acc1[1];
    sm.s_red[warp][8 + t0][8 + g] = acc1[2];
    sm.s_red[warp][8 + t1][8 + g] = acc1[3];
    __syncthreads();
    for (int idx = tid; idx < rows * 16; idx += 128) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        if (r_base + lr < n_out) {
            part_out[((size_t) ks * rows + tk) * n_out + r_base + lr] =
                sm.s_red[0][tk][lr] + sm.s_red[1][tk][lr] + sm.s_red[2][tk][lr] + sm.s_red[3][tk][lr];
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        const int grp = r_base >> 5;
        const unsigned expect = (r_base < hc_lr) ? (unsigned) (2 * k_splits - 1) : (unsigned) (k_splits - 1);
        unsigned* const cnt = q8_cnt + grp;
        const unsigned prev = atomicAdd(cnt, 1u);
        is_last = (prev == expect) ? 1 : 0;
        if (is_last) atomicExch(cnt, 0u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (r_base >= hc_lr) {
        if (inject != nullptr) {
            const int rem = n_out - hc_lr;
            for (int idx = tid; idx < rows * rem; idx += 128) {
                const int tk = idx / rem;
                const int c = idx - tk * rem;
                float s = 0.0f;
#pragma unroll 4
                for (int k = 0; k < k_splits; ++k) {
                    s += __ldcg(part_out + ((size_t) k * rows + tk) * n_out + hc_lr + c);
                }
                inject[(size_t) tk * hc + c] = s;
            }
        }
        return;
    }
    const int g0 = r_base & ~31;
    const float inv_hc = 1.0f / (float) hc;
    for (int tk = warp; tk < rows; tk += 4) {
        const int r = g0 + lane;
        float s = 0.0f;
#pragma unroll 4
        for (int k = 0; k < k_splits; ++k) {
            s += __ldcg(part_out + ((size_t) k * rows + tk) * n_out + r);
        }
        const float v = s * inv_hc;
        const float y = v * q4_sigmoid(v);
        lo[(size_t) tk * hc_lr + r] = y;
        if (lo_xq != nullptr) q8_put(lo_xq + (size_t) tk * (hc_lr >> 5), r, y);
    }
#else
    (void) w_soa; (void) xn_xq; (void) part_out; (void) lo; (void) lo_xq; (void) inject; (void) q8_cnt;
    (void) hc_dim; (void) hc_lr; (void) hc; (void) n_out; (void) rows; (void) k_splits;
#endif
}

__global__ void __launch_bounds__(128, 8)
q4_gr_down_q8_soa_tc_fused_sm75_kernel(const uint8_t* __restrict__ w_soa, const QB* __restrict__ xn_xq,
                                       float* __restrict__ part_out, float* __restrict__ lo,
                                       QB* __restrict__ lo_xq, float* __restrict__ inject,
                                       unsigned* __restrict__ q8_cnt,
                                       int hc_dim, int hc_lr, int hc, int n_out, int rows, int k_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r_base = (int) blockIdx.x * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;
    const int nb32 = hc_dim >> 5;
    const int n_sb = hc_dim >> 8;
    const int ks = (int) blockIdx.y;
    const int blks_per_ks = nb32 / k_splits;
    const int k_start = ks * blks_per_ks;
    const int k_end = k_start + blks_per_ks;

    const uint4* w_qs4 = reinterpret_cast<const uint4*>(w_soa);
    const uint4* w_d4  = reinterpret_cast<const uint4*>(w_soa + (size_t) n_out * (size_t) hc_dim);

    __shared__ union {
        struct {
            uint32_t s_xq[8][8][9];
            float    s_dx[8][9];
            alignas(16) uint32_t s_w[16][68];
            alignas(16) uint16_t s_d[16][8];
        } m;
        float s_red[4][8][17];
    } sm;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    // SHALE_V08_TP2_PHASE2F_STEP2: restored clean afb91140c 2-iter GR Down loop (keeps alignas(16) s_w[16][68] + STS.128)
    for (int kb = k_start; kb < k_end; kb += 8) {
        const int sb = kb >> 3;
        const int idx64 = tid >> 1;
        const int sub2 = tid & 1;
        const int t = idx64 >> 3;
        const int b_in = idx64 & 7;
        if (t < rows) {
            const QB& blk = xn_xq[(size_t) t * nb32 + kb + b_in];
            if (sub2 == 0) sm.m.s_dx[b_in][t] = __low2float(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs) + sub2 * 4;
            sm.m.s_xq[b_in][t][sub2 * 4 + 0] = s32[0];
            sm.m.s_xq[b_in][t][sub2 * 4 + 1] = s32[1];
            sm.m.s_xq[b_in][t][sub2 * 4 + 2] = s32[2];
            sm.m.s_xq[b_in][t][sub2 * 4 + 3] = s32[3];
        } else {
            if (sub2 == 0) sm.m.s_dx[b_in][t] = 0.0f;
            sm.m.s_xq[b_in][t][sub2 * 4 + 0] = 0u;
            sm.m.s_xq[b_in][t][sub2 * 4 + 1] = 0u;
            sm.m.s_xq[b_in][t][sub2 * 4 + 2] = 0u;
            sm.m.s_xq[b_in][t][sub2 * 4 + 3] = 0u;
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid;
            const int lr  = idx >> 4;
            const int q16 = idx & 15;
            if (r_base + lr < n_out) {
                const uint4 wv = __ldcs(w_qs4 + ((size_t) (r_base + lr) * (size_t) n_sb + sb) * 16u + q16);
                *reinterpret_cast<uint4*>(&sm.m.s_w[lr][q16 * 4]) = wv;
            }
        }
        if (tid < 16 && r_base + tid < n_out) {
            *reinterpret_cast<uint4*>(sm.m.s_d[tid]) = __ldcs(w_d4 + (size_t) (r_base + tid) * (size_t) n_sb + sb);
        }
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b = warp + pass * 4;
            const float dw0 = v0 ? __half2float(*reinterpret_cast<const half*>(&sm.m.s_d[g][b])) : 0.0f;
            const float dw1 = v1 ? __half2float(*reinterpret_cast<const half*>(&sm.m.s_d[8 + g][b])) : 0.0f;
            const uint32_t a0 = v0 ? sm.m.s_w[g][b * 8 + tig] : 0u;
            const uint32_t a2 = v0 ? sm.m.s_w[g][b * 8 + 4 + tig] : 0u;
            const uint32_t a1 = v1 ? sm.m.s_w[8 + g][b * 8 + tig] : 0u;
            const uint32_t a3 = v1 ? sm.m.s_w[8 + g][b * 8 + 4 + tig] : 0u;
            const uint32_t b0 = sm.m.s_xq[b][g][tig];
            const uint32_t b1 = sm.m.s_xq[b][g][4 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            q4_mma_m16n8k32_sm75(d, a0, a1, a2, a3, b0, b1);
            acc[0] = fmaf(dw0 * sm.m.s_dx[b][t0], (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * sm.m.s_dx[b][t1], (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * sm.m.s_dx[b][t0], (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * sm.m.s_dx[b][t1], (float) d[3], acc[3]);
        }
        __syncthreads();
    }
    sm.s_red[warp][t0][g] = acc[0];
    sm.s_red[warp][t1][g] = acc[1];
    sm.s_red[warp][t0][8 + g] = acc[2];
    sm.s_red[warp][t1][8 + g] = acc[3];
    __syncthreads();
    if (tid < rows * 16) {
        const int tk = tid >> 4;
        const int lr = tid & 15;
        if (r_base + lr < n_out) {
            part_out[((size_t) ks * rows + tk) * n_out + r_base + lr] =
                sm.s_red[0][tk][lr] + sm.s_red[1][tk][lr] + sm.s_red[2][tk][lr] + sm.s_red[3][tk][lr];
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        const int grp = r_base >> 5;
        const unsigned expect = (r_base < hc_lr) ? (unsigned) (2 * k_splits - 1) : (unsigned) (k_splits - 1);
        unsigned* const cnt = q8_cnt + grp;
        const unsigned prev = atomicAdd(cnt, 1u);
        is_last = (prev == expect) ? 1 : 0;
        if (is_last) atomicExch(cnt, 0u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (r_base >= hc_lr) {
        if (inject != nullptr) {
            const int rem = n_out - hc_lr;
            for (int idx = tid; idx < rows * rem; idx += 128) {
                const int tk = idx / rem;
                const int c = idx - tk * rem;
                float s = 0.0f;
#pragma unroll 4
                for (int k = 0; k < k_splits; ++k) {
                    s += __ldcg(part_out + ((size_t) k * rows + tk) * n_out + hc_lr + c);
                }
                inject[(size_t) tk * hc + c] = s;
            }
        }
        return;
    }
    const int g0 = r_base & ~31;
    const float inv_hc = 1.0f / (float) hc;
    for (int tk = warp; tk < rows; tk += 4) {
        const int r = g0 + lane;
        float s = 0.0f;
#pragma unroll 4
        for (int k = 0; k < k_splits; ++k) {
            s += __ldcg(part_out + ((size_t) k * rows + tk) * n_out + r);
        }
        const float v = s * inv_hc;
        const float y = v * q4_sigmoid(v);
        lo[(size_t) tk * hc_lr + r] = y;
        if (lo_xq != nullptr) q8_put(lo_xq + (size_t) tk * (hc_lr >> 5), r, y);
    }
#else
    (void) w_soa; (void) xn_xq; (void) part_out; (void) lo; (void) lo_xq; (void) inject; (void) q8_cnt;
    (void) hc_dim; (void) hc_lr; (void) hc; (void) n_out; (void) rows; (void) k_splits;
#endif
}

// Split-K INT8 TC GR Down Q8_0 Dual-Plane SoA (LDG.E.EF.128, ZERO unaligned SMEM loads, STACK==0).
__global__ void __launch_bounds__(128, 8)
q4_gr_down_q8_soa_tc_splitk_sm75_kernel(const uint8_t* __restrict__ w_soa, const QB* __restrict__ xn_xq,
                                        float* __restrict__ part_out, int hc_dim, int n_out, int rows, int k_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r_base = (int) blockIdx.x * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;
    const int nb32 = hc_dim >> 5;
    const int n_sb = hc_dim >> 8;
    const int ks = (int) blockIdx.y;
    const int blks_per_ks = nb32 / k_splits;
    const int k_start = ks * blks_per_ks;
    const int k_end = k_start + blks_per_ks;

    const uint4* w_qs4 = reinterpret_cast<const uint4*>(w_soa);
    const uint4* w_d4  = reinterpret_cast<const uint4*>(w_soa + (size_t) n_out * (size_t) hc_dim);

    __shared__ uint32_t s_xq[8][8][9];
    __shared__ float    s_dx[8][9];
    __shared__ uint32_t s_w[16][65];
    __shared__ alignas(16) uint16_t s_d[16][8];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    for (int kb = k_start; kb < k_end; kb += 8) {
        const int sb = kb >> 3;
        const int idx64 = tid >> 1;
        const int sub2 = tid & 1;
        const int t = idx64 >> 3;
        const int b_in = idx64 & 7;
        if (t < rows) {
            const QB& blk = xn_xq[(size_t) t * nb32 + kb + b_in];
            if (sub2 == 0) s_dx[b_in][t] = __low2float(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs) + sub2 * 4;
            s_xq[b_in][t][sub2 * 4 + 0] = s32[0];
            s_xq[b_in][t][sub2 * 4 + 1] = s32[1];
            s_xq[b_in][t][sub2 * 4 + 2] = s32[2];
            s_xq[b_in][t][sub2 * 4 + 3] = s32[3];
        } else {
            if (sub2 == 0) s_dx[b_in][t] = 0.0f;
            s_xq[b_in][t][sub2 * 4 + 0] = 0u;
            s_xq[b_in][t][sub2 * 4 + 1] = 0u;
            s_xq[b_in][t][sub2 * 4 + 2] = 0u;
            s_xq[b_in][t][sub2 * 4 + 3] = 0u;
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid;
            const int lr  = idx >> 4;
            const int q16 = idx & 15;
            if (r_base + lr < n_out) {
                const uint4 wv = __ldcs(w_qs4 + ((size_t) (r_base + lr) * (size_t) n_sb + sb) * 16u + q16);
                s_w[lr][q16 * 4 + 0] = wv.x;
                s_w[lr][q16 * 4 + 1] = wv.y;
                s_w[lr][q16 * 4 + 2] = wv.z;
                s_w[lr][q16 * 4 + 3] = wv.w;
            }
        }
        if (tid < 16 && r_base + tid < n_out) {
            *reinterpret_cast<uint4*>(s_d[tid]) = __ldcs(w_d4 + (size_t) (r_base + tid) * (size_t) n_sb + sb);
        }
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b = warp + pass * 4;
            const float dw0 = v0 ? __half2float(*reinterpret_cast<const half*>(&s_d[g][b])) : 0.0f;
            const float dw1 = v1 ? __half2float(*reinterpret_cast<const half*>(&s_d[8 + g][b])) : 0.0f;
            const uint32_t a0 = v0 ? s_w[g][b * 8 + tig] : 0u;
            const uint32_t a2 = v0 ? s_w[g][b * 8 + 4 + tig] : 0u;
            const uint32_t a1 = v1 ? s_w[8 + g][b * 8 + tig] : 0u;
            const uint32_t a3 = v1 ? s_w[8 + g][b * 8 + 4 + tig] : 0u;
            const uint32_t b0 = s_xq[b][g][tig];
            const uint32_t b1 = s_xq[b][g][4 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            q4_mma_m16n8k32_sm75(d, a0, a1, a2, a3, b0, b1);
            acc[0] = fmaf(dw0 * s_dx[b][t0], (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * s_dx[b][t1], (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * s_dx[b][t0], (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * s_dx[b][t1], (float) d[3], acc[3]);
        }
        __syncthreads();
    }
    __shared__ float s_red[4][8][17];
    s_red[warp][t0][g] = acc[0];
    s_red[warp][t1][g] = acc[1];
    s_red[warp][t0][8 + g] = acc[2];
    s_red[warp][t1][8 + g] = acc[3];
    __syncthreads();
    if (tid < rows * 16) {
        const int tk = tid >> 4;
        const int lr = tid & 15;
        if (r_base + lr < n_out) {
            part_out[((size_t) ks * rows + tk) * n_out + r_base + lr] =
                s_red[0][tk][lr] + s_red[1][tk][lr] + s_red[2][tk][lr] + s_red[3][tk][lr];
        }
    }
#else
    (void) w_soa; (void) xn_xq; (void) part_out; (void) hc_dim; (void) n_out; (void) rows; (void) k_splits;
#endif
}

// M=1..2 GR Down Dual-Plane Q8_0 SoA (LDG.E.EF.128, 1 full Q8_0 block per thread, STACK==0).
// SHALE_V08_TP2_PHASE2C: 1-wave 4-CTA/SM occupancy + __ldg on xn_xq
template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(256, MAX_T <= 2 ? 4 : 2)
q4_gr_down_q8_soa_kernel(const uint8_t* __restrict__ w_soa, const QB* __restrict__ xn_xq,
                         float* lo, QB* lo_xq, float* inject, unsigned* q8_cnt,
                         int n_out, int hc_dim, int hc_lr, int hc, int rows) {
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int nb = hc_dim >> 5;
    const uint4* w_qs4 = reinterpret_cast<const uint4*>(w_soa + (size_t) r * (size_t) hc_dim);
    const uint16_t* w_d = reinterpret_cast<const uint16_t*>(w_soa + (size_t) n_out * (size_t) hc_dim) + (size_t) r * (size_t) nb;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int b = tid; b < nb; b += 256) {
        const uint4 w0 = __ldcs(w_qs4 + b * 2 + 0);
        const uint4 w1 = __ldcs(w_qs4 + b * 2 + 1);
        const uint16_t db = __ldcs(w_d + b);
        const float dw = __half2float(*reinterpret_cast<const half*>(&db));
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb = xn_xq + (size_t) t * nb + b;
                const int* xqs = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
                sumi = STRATA_DP4A((int) w0.x, __ldg(xqs + 0), sumi);
                sumi = STRATA_DP4A((int) w0.y, __ldg(xqs + 1), sumi);
                sumi = STRATA_DP4A((int) w0.z, __ldg(xqs + 2), sumi);
                sumi = STRATA_DP4A((int) w0.w, __ldg(xqs + 3), sumi);
                sumi = STRATA_DP4A((int) w1.x, __ldg(xqs + 4), sumi);
                sumi = STRATA_DP4A((int) w1.y, __ldg(xqs + 5), sumi);
                sumi = STRATA_DP4A((int) w1.z, __ldg(xqs + 6), sumi);
                sumi = STRATA_DP4A((int) w1.w, __ldg(xqs + 7), sumi);
                acc[t] = fmaf(dw * __low2float(__ldg(&xb->ds)), (float) sumi, acc[t]);
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT, 8>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

// M=1..2 GR Up Dual-Plane Q8_0 SoA (32 cols/CTA, 256 threads, 8 lanes/row, LDG.E.EF.128, fused Q8_1 quant, ZERO atomics).
template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(256, 2)
q4_gr_up_q8_soa_kernel(const uint8_t* __restrict__ w_up_soa, const QB* __restrict__ lo_xq,
                       const float* __restrict__ xn, float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                       int n_embd, int hc, int hc_lr, int rows) {
    const int tid    = (int) threadIdx.x;
    const int d_base = (int) blockIdx.x << 5;
    const int r_in32 = tid >> 3;
    const int sub8   = tid & 7; // 1 Q8_0 block (32 B = 2 uint4) per lane for hc_lr=256 (or strided by 8 blocks)
    const int nb_q8  = hc_lr >> 5;
    const int n_out  = hc * n_embd;

    __shared__ int4  s_xq[MAX_T][16][2]; // supports hc_lr <= 512 (16 Q8_1 blocks)
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int total_b = rows * nb_q8;
    for (int idx = tid; idx < total_b; idx += 256) {
        const int t = idx / nb_q8;
        const int b = idx % nb_q8;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        const int* qp = reinterpret_cast<const int*>(xb->qs);
        s_xq[t][b][0] = make_int4(qp[0], qp[1], qp[2], qp[3]);
        s_xq[t][b][1] = make_int4(qp[4], qp[5], qp[6], qp[7]);
        s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const uint4* w_qs4 = reinterpret_cast<const uint4*>(w_up_soa);
    const uint16_t* w_d = reinterpret_cast<const uint16_t*>(w_up_soa + (size_t) n_out * (size_t) hc_lr);
    const int d = d_base + r_in32;

    float mix_acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) mix_acc[t] = 0.0f;

    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        const uint4* qrow = w_qs4 + wrow * (size_t) (hc_lr >> 4);
        const uint16_t* drow = w_d + wrow * (size_t) nb_q8;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int b = sub8; b < nb_q8; b += 8) {
            const uint4 w0 = __ldcs(qrow + b * 2 + 0);
            const uint4 w1 = __ldcs(qrow + b * 2 + 1);
            const uint16_t db = __ldcs(drow + b);
            const float dw = __half2float(*reinterpret_cast<const half*>(&db));
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const int4 x0 = s_xq[t][b][0];
                    const int4 x1 = s_xq[t][b][1];
                    int sumi = 0;
                    sumi = STRATA_DP4A((int) w0.x, x0.x, sumi);
                    sumi = STRATA_DP4A((int) w0.y, x0.y, sumi);
                    sumi = STRATA_DP4A((int) w0.z, x0.z, sumi);
                    sumi = STRATA_DP4A((int) w0.w, x0.w, sumi);
                    sumi = STRATA_DP4A((int) w1.x, x1.x, sumi);
                    sumi = STRATA_DP4A((int) w1.y, x1.y, sumi);
                    sumi = STRATA_DP4A((int) w1.z, x1.z, sumi);
                    sumi = STRATA_DP4A((int) w1.w, x1.w, sumi);
                    acc[t] = fmaf(dw * s_d8[t][b], (float) sumi, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float gv = acc[t];
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) gv += __shfl_xor_sync(0xffffffffu, gv, off, 8);
                if (sub8 == 0) {
                    const float xv = xn[((size_t) t * hc + c) * n_embd + (size_t) d];
                    mix_acc[t] = fmaf(xv, q4_sigmoid(gv), mix_acc[t]);
                }
            }
        }
    }
    if (sub8 == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) s_mix[t][r_in32] = mix_acc[t] * (1.0f / (float) hc);
        }
    }
    __syncthreads();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp < rows) {
        const float val = s_mix[warp][lane];
        mixed[(size_t) warp * n_embd + d_base + lane] = val;
        if constexpr (QUANT) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d_base + lane, val);
        }
    }
}

// Phase 2C: 512-thread 2-Way Stream-Parallel + 2-stream Prefetch M=1 GR Up Q8_0 SoA (50% SM occupancy, 4x MLP, 0 spill)
template <bool QUANT>
__global__ void __launch_bounds__(512, 1)
q4_gr_up_q8_soa_m1_512_kernel(const uint8_t* __restrict__ w_up_soa, const QB* __restrict__ lo_xq,
                              const float* __restrict__ xn, float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                              int n_embd) {
    const int tid    = (int) threadIdx.x;
    const int half_c = tid >> 8;         // 0 -> c={0,1}, 1 -> c={2,3}
    const int ltid   = tid & 255;
    const int d_base = (int) blockIdx.x << 5;
    const int r_in32 = ltid >> 3;
    const int sub8   = ltid & 7;         // hc_lr == 256 -> nb_q8 == 8 (exact 1 block/lane!)
    const int d      = d_base + r_in32;

    __shared__ int4  s_xq[8][2];
    __shared__ float s_d8[8];
    __shared__ float s_mix_half[2][32];

    if (tid < 8) {
        const QB* xb = lo_xq + tid;
        const int* qp = reinterpret_cast<const int*>(xb->qs);
        s_xq[tid][0] = make_int4(__ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3));
        s_xq[tid][1] = make_int4(__ldg(qp + 4), __ldg(qp + 5), __ldg(qp + 6), __ldg(qp + 7));
        s_d8[tid] = __low2float(__ldg(&xb->ds));
    }
    __syncthreads();

    const uint4* w_qs4 = reinterpret_cast<const uint4*>(w_up_soa);
    const uint16_t* w_d = reinterpret_cast<const uint16_t*>(w_up_soa + (size_t) (4 * n_embd) * 256u);
    const int4 x0 = s_xq[sub8][0];
    const int4 x1 = s_xq[sub8][1];
    const float dx = s_d8[sub8];

    const int c0 = half_c * 2;
    const int c1 = c0 + 1;
    const size_t wrow0 = (size_t) c0 * n_embd + (size_t) d;
    const size_t wrow1 = (size_t) c1 * n_embd + (size_t) d;
    const uint4* qrow0 = w_qs4 + wrow0 * 16u;
    const uint4* qrow1 = w_qs4 + wrow1 * 16u;
    const uint16_t* drow0 = w_d + wrow0 * 8u;
    const uint16_t* drow1 = w_d + wrow1 * 8u;

    // Issue BOTH streams' loads back-to-back for 2x per-warp MLP (4x total SM MLP)
    const uint4 wa0 = __ldcs(qrow0 + sub8 * 2 + 0);
    const uint4 wa1 = __ldcs(qrow0 + sub8 * 2 + 1);
    const uint16_t dba = __ldcs(drow0 + sub8);
    const uint4 wb0 = __ldcs(qrow1 + sub8 * 2 + 0);
    const uint4 wb1 = __ldcs(qrow1 + sub8 * 2 + 1);
    const uint16_t dbb = __ldcs(drow1 + sub8);

    int sa = 0;
    sa = STRATA_DP4A((int) wa0.x, x0.x, sa); sa = STRATA_DP4A((int) wa0.y, x0.y, sa);
    sa = STRATA_DP4A((int) wa0.z, x0.z, sa); sa = STRATA_DP4A((int) wa0.w, x0.w, sa);
    sa = STRATA_DP4A((int) wa1.x, x1.x, sa); sa = STRATA_DP4A((int) wa1.y, x1.y, sa);
    sa = STRATA_DP4A((int) wa1.z, x1.z, sa); sa = STRATA_DP4A((int) wa1.w, x1.w, sa);
    float ga = __half2float(*reinterpret_cast<const half*>(&dba)) * dx * (float) sa;

    int sb = 0;
    sb = STRATA_DP4A((int) wb0.x, x0.x, sb); sb = STRATA_DP4A((int) wb0.y, x0.y, sb);
    sb = STRATA_DP4A((int) wb0.z, x0.z, sb); sb = STRATA_DP4A((int) wb0.w, x0.w, sb);
    sb = STRATA_DP4A((int) wb1.x, x1.x, sb); sb = STRATA_DP4A((int) wb1.y, x1.y, sb);
    sb = STRATA_DP4A((int) wb1.z, x1.z, sb); sb = STRATA_DP4A((int) wb1.w, x1.w, sb);
    float gb = __half2float(*reinterpret_cast<const half*>(&dbb)) * dx * (float) sb;

#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        ga += __shfl_xor_sync(0xffffffffu, ga, off, 8);
        gb += __shfl_xor_sync(0xffffffffu, gb, off, 8);
    }
    if (sub8 == 0) {
        const float xv0 = __ldg(xn + (size_t) c0 * n_embd + (size_t) d);
        const float xv1 = __ldg(xn + (size_t) c1 * n_embd + (size_t) d);
        s_mix_half[half_c][r_in32] = fmaf(xv1, q4_sigmoid(gb), xv0 * q4_sigmoid(ga));
    }
    __syncthreads();
    if (tid < 32) {
        const float val = (s_mix_half[0][tid] + s_mix_half[1][tid]) * 0.25f;
        mixed[d_base + tid] = val;
        if constexpr (QUANT) {
            q8_put(mixed_xq, d_base + tid, val);
        }
    }
}

static bool q4_decode_kernels_sm75_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DECODE_KERNELS_SM75");
        if (v != nullptr && v[0] != '\0' && std::atoi(v) == 0) return false;
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        return major == 7 && minor == 5;
    }();
    return on;
}
#endif  // !__HIPCC__

bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream,
                           float* part_scratch, bool w_soa) {
    /* SHALE_V08_TP2_PHASE4B_W16 */ if (rows < 1 || rows > 16 || hc < 1 || hc > 8 || hc_lr <= 0 || (hc_lr % 32) != 0) return false;
    if (lo_xq != nullptr && (q8_cnt == nullptr || lo_xq == xn_xq)) return false;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;

    if (w_type == kTypeQ8_0_Id) {
        if (!xn_xq || (hc_dim % 32) != 0) return false;
#if !defined(__HIPCC__)
        if (w_soa) {
            if ((hc_dim % 256) != 0) return false;
            static const int kSplits = [] {
                const char* v = std::getenv("STRATA_GR_DOWN_SPLITS");
                if (v != nullptr && v[0] != '\0') {
                    const int x = std::atoi(v);
                    if (x == 4 || x == 8 || x == 16) return x;
                }
                return 16;
            }();
            const bool gr_v05_down = (q4_gr_v05_mask() & 1) != 0;
            const int min_rows_tc = gr_v05_down ? 2 : (q4_decode_v02_sm75_on() ? 3 : 5);
            // SHALE_V08_TP2_PHASE4B_W16: single-read GR Down Q8_0 SoA INT8 TC for rows=9..16
            if (rows >= 9 && rows <= 16 && hc == 4 && hc_lr == 256 && (hc_dim % (kSplits * 256)) == 0 &&
                part_scratch != nullptr && hc_dim >= kSplits * n_out && gr_v05_down && q8_cnt != nullptr && q4_decode_kernels_sm75_on()) {
                const dim3 grid_sk((unsigned) ((n_out + 15) / 16), (unsigned) kSplits);
                static bool init_gr_dn16 = false;
                if (!init_gr_dn16) {
                    (void) cudaFuncSetAttribute(q4_gr_down_q8_soa_tc_fused_m16_sm75_kernel,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    init_gr_dn16 = true;
                }
                q4_gr_down_q8_soa_tc_fused_m16_sm75_kernel<<<grid_sk, 128, 0, cs(stream)>>>(
                    (const uint8_t*) w, (const QB*) xn_xq, part_scratch, lo, (QB*) lo_xq, inject, q8_cnt,
                    hc_dim, hc_lr, hc, n_out, rows, kSplits);
                launched("q4_gr_down_q8_soa_tc_fused_m16_sm75");
                return true;
            }
            if (rows > 8) return false;
            if (rows >= min_rows_tc && rows <= 8 && hc == 4 && hc_lr == 256 && (hc_dim % (kSplits * 256)) == 0 &&
                part_scratch != nullptr && hc_dim >= kSplits * n_out && q4_decode_kernels_sm75_on()) {
                const dim3 grid_sk((unsigned) ((n_out + 15) / 16), (unsigned) kSplits);
                if (gr_v05_down && q8_cnt != nullptr) {
                    static bool init_gr_down_carve = false;
                    if (!init_gr_down_carve) {
                        (void) cudaFuncSetAttribute(q4_gr_down_q8_soa_tc_fused_sm75_kernel,
                                                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                        init_gr_down_carve = true;
                    }
                    q4_gr_down_q8_soa_tc_fused_sm75_kernel<<<grid_sk, 128, 0, cs(stream)>>>(
                        (const uint8_t*) w, (const QB*) xn_xq, part_scratch, lo, (QB*) lo_xq, inject, q8_cnt,
                        hc_dim, hc_lr, hc, n_out, rows, kSplits);
                    launched("q4_gr_down_q8_soa_tc_fused_sm75");
                    return true;
                }
                q4_gr_down_q8_soa_tc_splitk_sm75_kernel<<<grid_sk, 128, 0, cs(stream)>>>(
                    (const uint8_t*) w, (const QB*) xn_xq, part_scratch, hc_dim, n_out, rows, kSplits);
                q4_gr_down_tc_epilogue_sm75_kernel<<<dim3((unsigned) ((n_out + 255) / 256), (unsigned) rows), 256, 0, cs(stream)>>>(
                    part_scratch, lo, (QB*) lo_xq, inject, hc_lr, hc, n_out, rows, kSplits);
                launched("q4_gr_down_q8_soa_tc_sm75");
                return true;
            }
            auto launch_soa_m = [&]<int MT>() {
                if (lo_xq)
                    q4_gr_down_q8_soa_kernel<MT, true><<<(unsigned) n_out, 256, 0, cs(stream)>>>(
                        (const uint8_t*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows);
                else
                    q4_gr_down_q8_soa_kernel<MT, false><<<(unsigned) n_out, 256, 0, cs(stream)>>>(
                        (const uint8_t*) w, (const QB*) xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows);
            };
            if (rows == 1) launch_soa_m.template operator()<1>();
            else if (rows <= 2) launch_soa_m.template operator()<2>();
            else if (rows <= 4) launch_soa_m.template operator()<4>();
            else launch_soa_m.template operator()<8>();
            launched("q4_gr_down_q8_soa");
            return true;
        }
        if (rows > 8) return false;
        constexpr int kSplits = 16;
        const int min_rows_tc = q4_decode_v02_sm75_on() ? 3 : 5;
        if (rows >= min_rows_tc && rows <= 8 && hc == 4 && hc_lr == 256 && (hc_dim % (kSplits * 256)) == 0 &&
            part_scratch != nullptr && hc_dim >= kSplits * n_out && q4_decode_kernels_sm75_on()) {
            const dim3 grid_sk((unsigned) ((n_out + 15) / 16), (unsigned) kSplits);
            q4_gr_down_q8_tc_splitk_sm75_kernel<<<grid_sk, 128, 0, cs(stream)>>>(
                (const Q80B*) w, (const QB*) xn_xq, part_scratch, hc_dim, n_out, rows, kSplits);
            q4_gr_down_tc_epilogue_sm75_kernel<<<dim3((unsigned) ((n_out + 255) / 256), (unsigned) rows), 256, 0, cs(stream)>>>(
                part_scratch, lo, (QB*) lo_xq, inject, hc_lr, hc, n_out, rows, kSplits);
            launched("q4_gr_down_q8_tc_sm75");
            return true;
        }
#endif
        if (rows == 1) launch_gr_down_q8<1>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q8<2>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q8<4>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q8<8>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q8");
        return true;
    }
    if (rows > 8) return false;
    if (w_type == kTypeQ6_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q6k<1>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q6k<2>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q6k<4>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q6k<8>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q6k");
        return true;
    }
    if (w_type == kTypeBF16_Id) {
        if (!xn_f32 || (hc_dim % 8) != 0 || ((((uintptr_t) w | (uintptr_t) xn_f32) & 15u) != 0)) return false;
        if (rows == 1) launch_gr_down_bf16<1>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream, part_scratch);
        else if (rows <= 2) launch_gr_down_bf16<2>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream, part_scratch);
        else if (rows <= 4) launch_gr_down_bf16<4>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream, part_scratch);
        else launch_gr_down_bf16<8>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream, part_scratch);
        launched("q4_gr_down_bf16");
        return true;
    }
    return false;
}

bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int n_embd, int hc, int hc_lr, int rows, void* stream, bool w_soa) {
    /* SHALE_V08_TP2_PHASE4B_W16 */ if (rows < 1 || rows > 16 || hc < 1 || hc > 8 || n_embd <= 0 || (n_embd % 4) != 0 || hc_lr <= 0 || hc_lr > 512)
        return false;
    if (mixed_xq != nullptr && ((n_embd % 32) != 0 || q8_cnt == nullptr)) return false;
    const int blocks = n_embd >> 2;

    if (w_type == kTypeQ6_K_Id) {
        if (rows > 8 || !lo_xq || (hc_lr % 256) != 0) return false;
        if (rows == 1) launch_gr_up_q6k<1>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q6k<2>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q6k<4>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q6k<8>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q6k");
        return true;
    }
    if (w_type == kTypeQ8_0_Id) {
        if (!lo_xq || (hc_lr % 32) != 0) return false;
#if !defined(__HIPCC__)
        if (w_soa) {
            if ((hc_lr % 256) != 0 || (n_embd % 32) != 0) return false;
            const int min_rows_up_tc = (q4_gr_v05_mask() & 1) ? 2 : 3;
            // SHALE_V08_TP2_PHASE4B_W16: single-read 512T GR Up Q8_0 SoA INT8 TC for rows=9..16
            if (rows >= 9 && rows <= 16 && hc == 4 && hc_lr == 256 && q4_decode_kernels_sm75_on()) {
                static bool init_gr_up16 = false;
                if (!init_gr_up16) {
                    (void) cudaFuncSetAttribute(q4_gr_up_q8_soa_tc_fused_512_m16_sm75_kernel,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    init_gr_up16 = true;
                }
                q4_gr_up_q8_soa_tc_fused_512_m16_sm75_kernel<<<(unsigned) (n_embd >> 5), 512, 0, cs(stream)>>>(
                    (const uint8_t*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, rows);
                launched("q4_gr_up_q8_soa_tc_fused_512_m16_sm75");
                return true;
            }
            if (rows > 8) return false;
            if (rows >= min_rows_up_tc && rows <= 8 && hc == 4 && hc_lr == 256 && q4_decode_kernels_sm75_on()) {
                static const bool gr_up_tc_512_on = [] {
                    const char* v = std::getenv("STRATA_GR_UP_TC_512");
                    return !(v != nullptr && v[0] != '\0' && std::atoi(v) == 0);
                }();
                if (gr_up_tc_512_on) {
                    static bool init_gr_up_512_carve = false;
                    if (!init_gr_up_512_carve) {
                        (void) cudaFuncSetAttribute(q4_gr_up_q8_soa_tc_fused_512_sm75_kernel,
                                                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                        init_gr_up_512_carve = true;
                    }
                    q4_gr_up_q8_soa_tc_fused_512_sm75_kernel<<<(unsigned) (n_embd >> 5), 512, 0, cs(stream)>>>(
                        (const uint8_t*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, rows);
                    launched("q4_gr_up_q8_soa_tc_fused_512_sm75");
                    return true;
                }
                q4_gr_up_q8_soa_tc_fused_sm75_kernel<<<(unsigned) (n_embd >> 5), 256, 0, cs(stream)>>>(
                    (const uint8_t*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, rows);
                launched("q4_gr_up_q8_soa_tc_fused_sm75");
                return true;
            }
            static const bool gr_up_512_on = [] {
                const char* v = std::getenv("STRATA_GR_UP_512");
                return !(v != nullptr && v[0] != '\0' && std::atoi(v) == 0);
            }();
            if (gr_up_512_on && rows == 1 && hc == 4 && hc_lr == 256) {
                if (mixed_xq)
                    q4_gr_up_q8_soa_m1_512_kernel<true><<<(unsigned) (n_embd >> 5), 512, 0, cs(stream)>>>(
                        (const uint8_t*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd);
                else
                    q4_gr_up_q8_soa_m1_512_kernel<false><<<(unsigned) (n_embd >> 5), 512, 0, cs(stream)>>>(
                        (const uint8_t*) w_up, (const QB*) lo_xq, xn, mixed, nullptr, n_embd);
                launched("q4_gr_up_q8_soa_m1_512");
                return true;
            }
            auto launch_up_soa = [&]<int MT>() {
                if (mixed_xq)
                    q4_gr_up_q8_soa_kernel<MT, true><<<(unsigned) (n_embd >> 5), 256, 0, cs(stream)>>>(
                        (const uint8_t*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
                else
                    q4_gr_up_q8_soa_kernel<MT, false><<<(unsigned) (n_embd >> 5), 256, 0, cs(stream)>>>(
                        (const uint8_t*) w_up, (const QB*) lo_xq, xn, mixed, nullptr, n_embd, hc, hc_lr, rows);
            };
            if (rows == 1) launch_up_soa.template operator()<1>();
            else if (rows <= 2) launch_up_soa.template operator()<2>();
            else if (rows <= 4) launch_up_soa.template operator()<4>();
            else launch_up_soa.template operator()<8>();
            launched("q4_gr_up_q8_soa");
            return true;
        }
        if (rows > 8) return false;
        if (rows >= 3 && rows <= 8 && hc == 4 && hc_lr == 256 && (n_embd % 32) == 0 && q4_decode_kernels_sm75_on()) {
            q4_gr_up_q8_tc_sm75_kernel<<<(unsigned) (n_embd >> 4), 256, 0, cs(stream)>>>(
                (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, n_embd, hc, rows);
            if (mixed_xq != nullptr) {
                q4_quant_q8_1_sm75_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0, cs(stream)>>>(
                    mixed, (QB*) mixed_xq, n_embd, rows);
            }
            launched("q4_gr_up_q8_tc_sm75");
            return true;
        }
#endif
        if (rows == 1) launch_gr_up_q8<1>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q8<2>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q8<4>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q8<8>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q8");
        return true;
    }
    if (rows > 8) return false;
    if (w_type == kTypeBF16_Id) {
        if (!lo_f32 || (hc_lr % 8) != 0 || (((uintptr_t) w_up & 15u) != 0)) return false;
        if (rows == 1) launch_gr_up_bf16<1>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_bf16<2>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_bf16<4>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_bf16<8>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_bf16");
        return true;
    }
    return false;
}

template <bool HAS_TAP>
__global__ void __launch_bounds__(64)
q4_moe_combine_gr_write_v4_sm75_kernel(float* __restrict__ r,
                                       const float* __restrict__ fo,
                                       const float* __restrict__ sg,
                                       const float* __restrict__ d,
                                       const float* __restrict__ w,
                                       const float* __restrict__ down_scale,
                                       const int32_t* __restrict__ ids,
                                       const float* __restrict__ inject,
                                       float* __restrict__ tap_out,
                                       int64_t tap_stride,
                                       int n_embd, int n_used, int hc) {
    // Shale v0.2: float4 vectorized MoE combine + GR tail write (0-ULP bit-exact to scalar kernel).
    // Grid: (n_embd / 256, rows), Block: 64 threads -> 64 blocks at M=8, full 128-bit LDG/STG.
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n_embd >> 2;
    if (i4 >= n4) return;
    const int t = blockIdx.y;
    const size_t first = (size_t) t * (size_t) n_used;

    const float sg_w = q4_sigmoid(sg[t]);
    const float4 fo_v = reinterpret_cast<const float4*>(fo + (size_t) t * (size_t) n_embd)[i4];
    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + k];
        if (down_scale) wk *= down_scale[ids[first + k]];
        const float4 dv = reinterpret_cast<const float4*>(d + (first + k) * (size_t) n_embd)[i4];
        sx += wk * dv.x;
        sy += wk * dv.y;
        sz += wk * dv.z;
        sw += wk * dv.w;
    }
    const float fx = fo_v.x * sg_w + sx;
    const float fy = fo_v.y * sg_w + sy;
    const float fz = fo_v.z * sg_w + sz;
    const float fw = fo_v.w * sg_w + sw;

    float tx = 0.0f, ty = 0.0f, tz = 0.0f, tw = 0.0f;
    const float inv_hc = 1.0f / float(hc);
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
        float4* rp = reinterpret_cast<float4*>(r + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd) + i4;
        const float4 rv_in = *rp;
        float4 rv;
        rv.x = fmaf(fx, gw, rv_in.x);
        rv.y = fmaf(fy, gw, rv_in.y);
        rv.z = fmaf(fz, gw, rv_in.z);
        rv.w = fmaf(fw, gw, rv_in.w);
        *rp = rv;
        if constexpr (HAS_TAP) { tx += rv.x; ty += rv.y; tz += rv.z; tw += rv.w; }
    }
    if constexpr (HAS_TAP) {
        float4 tv = {tx * inv_hc, ty * inv_hc, tz * inv_hc, tw * inv_hc};
        reinterpret_cast<float4*>(tap_out + (size_t) t * (size_t) tap_stride)[i4] = tv;
    }
}

void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream) {
    if (rows <= 0) return;
#if !defined(__HIPCC__)
    if (q4_decode_v02_sm75_on() && (n_embd & 3) == 0 &&
        (((uintptr_t) r | (uintptr_t) fo | (uintptr_t) d | (uintptr_t) tap_out) & 15u) == 0u &&
        (tap_out == nullptr || (tap_stride & 3) == 0)) {
        const dim3 blocks(grid_div(n_embd >> 2, 64), rows);
        if (tap_out != nullptr) {
            q4_moe_combine_gr_write_v4_sm75_kernel<true><<<blocks, 64, 0, cs(stream)>>>(
                r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
        } else {
            q4_moe_combine_gr_write_v4_sm75_kernel<false><<<blocks, 64, 0, cs(stream)>>>(
                r, fo, sg, d, w, down_scale, ids, inject, (float*) nullptr, int64_t(0), n_embd, n_used, hc);
        }
        launched("q4_moe_combine_gr_write");
        return;
    }
#endif
    const dim3 blocks(grid_div(n_embd, 128), rows);
    if (tap_out != nullptr) {
        launch_pdl(q4_moe_combine_gr_write_kernel<true>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
    } else {
        launch_pdl(q4_moe_combine_gr_write_kernel<false>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, (float*) nullptr, int64_t(0), n_embd, n_used, hc);
    }
    launched("q4_moe_combine_gr_write");
}

template <bool DET_INT32, bool HAS_TAP>
__global__ void __launch_bounds__(64)
q4_moe_persistent_gr_write_v4_sm75_kernel(float* __restrict__ r,
                                          const float* __restrict__ fo,
                                          const float* __restrict__ sg,
                                          const void* __restrict__ moe_acc,
                                          const float* __restrict__ inject,
                                          float* __restrict__ tap_out,
                                          int64_t tap_stride,
                                          int n_embd, int hc) {
    // Shale v0.3: float4/int4 vectorized DET_INT32 finalize (or FP32 read) + shared expert + GR residual write.
    // Grid: (n_embd / 256, rows), Block: 64 threads; STACK == 0 && LOCAL == 0.
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n_embd >> 2;
    if (i4 >= n4) return;
    const int t = blockIdx.y;

    const float sg_w = q4_sigmoid(sg[t]);
    const float4 fo_v = reinterpret_cast<const float4*>(fo + (size_t) t * (size_t) n_embd)[i4];
    float sx, sy, sz, sw;
    if constexpr (DET_INT32) {
        constexpr float kInvFix = 1.0f / 1048576.0f;
        const int4 iv = reinterpret_cast<const int4*>(reinterpret_cast<const int32_t*>(moe_acc) + (size_t) t * (size_t) n_embd)[i4];
        sx = (float) iv.x * kInvFix;
        sy = (float) iv.y * kInvFix;
        sz = (float) iv.z * kInvFix;
        sw = (float) iv.w * kInvFix;
    } else {
        const float4 mv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(moe_acc) + (size_t) t * (size_t) n_embd)[i4];
        sx = mv.x; sy = mv.y; sz = mv.z; sw = mv.w;
    }
    const float fx = fo_v.x * sg_w + sx;
    const float fy = fo_v.y * sg_w + sy;
    const float fz = fo_v.z * sg_w + sz;
    const float fw = fo_v.w * sg_w + sw;

    float tx = 0.0f, ty = 0.0f, tz = 0.0f, tw = 0.0f;
    const float inv_hc = 1.0f / float(hc);
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
        float4* rp = reinterpret_cast<float4*>(r + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd) + i4;
        const float4 rv_in = *rp;
        float4 rv;
        rv.x = fmaf(fx, gw, rv_in.x);
        rv.y = fmaf(fy, gw, rv_in.y);
        rv.z = fmaf(fz, gw, rv_in.z);
        rv.w = fmaf(fw, gw, rv_in.w);
        *rp = rv;
        if constexpr (HAS_TAP) { tx += rv.x; ty += rv.y; tz += rv.z; tw += rv.w; }
    }
    if constexpr (HAS_TAP) {
        float4 tv = {tx * inv_hc, ty * inv_hc, tz * inv_hc, tw * inv_hc};
        reinterpret_cast<float4*>(tap_out + (size_t) t * (size_t) tap_stride)[i4] = tv;
    }
}

// Shale v0.5 D2-2: Fused persistent MoE finalize + shared expert gate + GR write + next-layer GR RMSNorm (+ Q8_1).
// Eliminates standalone q4_moe_persistent_gr_write_v4_sm75_kernel (38 launches/r + 38 full r_ DRAM round-trips).
// Bit-for-bit identical to q4_moe_persistent_gr_write_v4_sm75_kernel + q4_gr_norm_v4_sm75_kernel!
template <bool DET_INT32, bool QUANT>
__global__ void __launch_bounds__(256)
q4_moe_persistent_gr_write_norm_v4_sm75_kernel(float* __restrict__ r,
                                               const float* __restrict__ fo,
                                               const float* __restrict__ sg,
                                               const void* __restrict__ moe_acc,
                                               const float* __restrict__ prev_inject,
                                               const float* __restrict__ w_norm,
                                               float* __restrict__ xn,
                                               QB* __restrict__ xq,
                                               int hc, float eps) {
    __shared__ float part[8];
    const int b = (int) blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = (int) threadIdx.x;
    const size_t row_off = ((size_t) t * (size_t) hc + (size_t) c) * 2048u;
    float4* r4 = reinterpret_cast<float4*>(r + row_off);
    float4* xn4 = reinterpret_cast<float4*>(xn + row_off);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + (size_t) c * 2048u);
    const float4* fo4 = reinterpret_cast<const float4*>(fo + (size_t) t * 2048u);

    const float sg_w = q4_sigmoid(__ldg(sg + t));
    const float gw = 2.0f * q4_sigmoid(__ldg(prev_inject + (size_t) t * (size_t) hc + (size_t) c) / float(hc));

    auto load_fused = [&](int j4) -> float4 {
        const float4 f = __ldg(fo4 + j4);
        float sx, sy, sz, sw;
        if constexpr (DET_INT32) {
            constexpr float kInvFix = 1.0f / 1048576.0f;
            const int4 iv = __ldg(reinterpret_cast<const int4*>(
                reinterpret_cast<const int32_t*>(moe_acc) + (size_t) t * 2048u) + j4);
            sx = (float) iv.x * kInvFix;
            sy = (float) iv.y * kInvFix;
            sz = (float) iv.z * kInvFix;
            sw = (float) iv.w * kInvFix;
        } else {
            const float4 mv = __ldg(reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(moe_acc) + (size_t) t * 2048u) + j4);
            sx = mv.x; sy = mv.y; sz = mv.z; sw = mv.w;
        }
        const float4 rv_in = r4[j4];
        float4 rv;
        rv.x = fmaf(f.x * sg_w + sx, gw, rv_in.x);
        rv.y = fmaf(f.y * sg_w + sy, gw, rv_in.y);
        rv.z = fmaf(f.z * sg_w + sz, gw, rv_in.z);
        rv.w = fmaf(f.w * sg_w + sw, gw, rv_in.w);
        r4[j4] = rv;
        return rv;
    };

    const float4 v0 = load_fused(tid);
    const float4 v1 = load_fused(tid + 256);
    const float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                     fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
    const float total_ss = block_sum_256(ss, part);
    const float inv = rsqrtf(total_ss * (1.0f / 2048.0f) + eps);
    QB* const q_base = QUANT ? (xq + ((size_t) t * (size_t) hc + (size_t) c) * 64u) : nullptr;
    const int l8 = tid & 7;

    auto emit4 = [&](int j4, float4 v) {
        const float4 w = __ldg(wn4 + j4);
        float4 o;
        o.x = v.x * inv * w.x; o.y = v.y * inv * w.y;
        o.z = v.z * inv * w.z; o.w = v.w * inv * w.w;
        xn4[j4] = o;
        if constexpr (QUANT) {
            float amx = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, off, 8));
            const float d = amx * (1.0f / 127.0f);
            const float id = amx > 0.0f ? (127.0f / amx) : 0.0f;
            const int q0 = max(-127, min(127, __float2int_rn(o.x * id)));
            const int q1 = max(-127, min(127, __float2int_rn(o.y * id)));
            const int q2 = max(-127, min(127, __float2int_rn(o.z * id)));
            const int q3 = max(-127, min(127, __float2int_rn(o.w * id)));
            int s = q0 + q1 + q2 + q3;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off, 8);
            QB& blk = q_base[j4 >> 3];
            const uint32_t packed = (uint32_t)(uint8_t)(int8_t)q0
                                  | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                                  | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                                  | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
            memcpy(blk.qs + l8 * 4, &packed, 4);
            if (l8 == 0) blk.ds = __halves2half2(__float2half(d), __float2half(d * (float) s));
        }
    };
    emit4(tid, v0);
    emit4(tid + 256, v1);
}

void q4_moe_persistent_gr_write_norm_quant(float* r, const float* fo, const float* sg, const void* moe_acc,
                                           const float* prev_inject, const float* w_norm, float* xn, void* xq,
                                           int n_embd, int hc, int rows, float eps, bool det_int32, void* stream) {
    if (rows <= 0) return;
    if (n_embd != 2048) {
        q4_moe_persistent_gr_write(r, fo, sg, moe_acc, prev_inject, nullptr, 0, n_embd, hc, rows, det_int32, stream);
        q4_gr_norm_quant(r, w_norm, xn, xq, n_embd, hc, rows, eps, stream, nullptr);
        return;
    }
    const dim3 blocks((unsigned) (rows * hc));
    if (det_int32) {
        if (xq != nullptr)
            q4_moe_persistent_gr_write_norm_v4_sm75_kernel<true, true><<<blocks, 256, 0, cs(stream)>>>(
                r, fo, sg, moe_acc, prev_inject, w_norm, xn, (QB*) xq, hc, eps);
        else
            q4_moe_persistent_gr_write_norm_v4_sm75_kernel<true, false><<<blocks, 256, 0, cs(stream)>>>(
                r, fo, sg, moe_acc, prev_inject, w_norm, xn, nullptr, hc, eps);
    } else {
        if (xq != nullptr)
            q4_moe_persistent_gr_write_norm_v4_sm75_kernel<false, true><<<blocks, 256, 0, cs(stream)>>>(
                r, fo, sg, moe_acc, prev_inject, w_norm, xn, (QB*) xq, hc, eps);
        else
            q4_moe_persistent_gr_write_norm_v4_sm75_kernel<false, false><<<blocks, 256, 0, cs(stream)>>>(
                r, fo, sg, moe_acc, prev_inject, w_norm, xn, nullptr, hc, eps);
    }
    launched("q4_moe_persistent_gr_write_norm_quant");
}

// Shale v0.5 D2-4: Fused SharedExp Dual-Plane Q8_0 SoA gate+up GEMV + SwiGLU clamp + Q8_1 quantization.
// Grid: n_out / 8 (64 CTAs = 1 full wave on 68 SMs for n_out=512), Block: 256 (8 warps = 1 warp/row).
// Reads x ONCE for both gate & up, reduces in warp registers (0 SMEM), last CTA of each 4-CTA group quantizes Q8_1.
template <int NCOLS>
__global__ void __launch_bounds__(256, 2)
q4_shexp_q8_soa_swiglu_q8_1_kernel(const uint8_t* __restrict__ wg_soa, const uint8_t* __restrict__ wu_soa,
                                   const QB* __restrict__ x, float* __restrict__ h_scratch,
                                   QB* __restrict__ out_q8, unsigned* __restrict__ q8_cnt,
                                   int n_in, int n_out, float limit) {
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw   = lane >> 4;
    const int sub  = lane & 15;
    const int kb_in = sub >> 1;
    const int hblk  = sub & 1;
    const int row  = (int) blockIdx.x * 8 + warp;
    const int n_sb = n_in >> 8;
    const int n_q8 = n_in >> 5;

    const uint4* wg_qs4  = reinterpret_cast<const uint4*>(wg_soa + (size_t) row * (size_t) n_in);
    const uint16_t* wg_d = reinterpret_cast<const uint16_t*>(wg_soa + (size_t) n_out * (size_t) n_in) + (size_t) row * (size_t) n_q8;
    const uint4* wu_qs4  = reinterpret_cast<const uint4*>(wu_soa + (size_t) row * (size_t) n_in);
    const uint16_t* wu_d = reinterpret_cast<const uint16_t*>(wu_soa + (size_t) n_out * (size_t) n_in) + (size_t) row * (size_t) n_q8;

    float acc_g[NCOLS], acc_u[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    // SHALE_V08_TP2_PHASE3_STEP3A: Dual-buffered 9KB SMEM int4 broadcast for SharedExp (NCOLS>=4, 8x fewer global x loads, 1 sync/2sb)
    if constexpr (NCOLS >= 4) {
        __shared__ int4  s_shx[2][NCOLS][32];
        __shared__ float s_shd[2][NCOLS][16];
        const bool ld_x  = (tid < NCOLS * 32);
        const int  lm    = tid >> 5;
        const int  lsub  = tid & 31;
        const int  lkb   = lsub >> 1;
        const int  lhbk  = lsub & 1;
        const bool ld_d  = (tid < NCOLS * 16);
        const int  dm    = tid >> 4;
        const int  dkb   = tid & 15;
        const int  n_pairs = n_sb >> 1;
#pragma unroll 1
        for (int sbi = 0; sbi < n_pairs; ++sbi) {
            const int buf = sbi & 1;
            const int sb_base = sbi << 1;
            const int sb = sb_base + hw;
            const uint4 wg     = __ldcs(wg_qs4 + sb * 16 + sub);
            const uint16_t dgb = __ldcs(wg_d + sb * 8 + kb_in);
            const uint4 wu     = __ldcs(wu_qs4 + sb * 16 + sub);
            const uint16_t dub = __ldcs(wu_d + sb * 8 + kb_in);
            if (ld_x) {
                const QB* xb = x + (size_t) lm * (size_t) n_q8 + (size_t) (sb_base * 8 + lkb);
                const int* qp = reinterpret_cast<const int*>(xb->qs) + lhbk * 4;
                s_shx[buf][lm][lsub] = make_int4(__ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3));
            }
            if (ld_d) {
                const QB* xb = x + (size_t) dm * (size_t) n_q8 + (size_t) (sb_base * 8 + dkb);
                s_shd[buf][dm][dkb] = __low2float(__ldg(&xb->ds));
            }
            const float dwg = __half2float(*reinterpret_cast<const half*>(&dgb));
            const float dwu = __half2float(*reinterpret_cast<const half*>(&dub));
            __syncthreads();
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xv = s_shx[buf][m][(hw << 4) + sub];
                const float dx = s_shd[buf][m][(hw << 3) + kb_in];
                int dpg = 0, dpu = 0;
                dpg = STRATA_DP4A((int) wg.x, xv.x, dpg);
                dpg = STRATA_DP4A((int) wg.y, xv.y, dpg);
                dpg = STRATA_DP4A((int) wg.z, xv.z, dpg);
                dpg = STRATA_DP4A((int) wg.w, xv.w, dpg);
                dpu = STRATA_DP4A((int) wu.x, xv.x, dpu);
                dpu = STRATA_DP4A((int) wu.y, xv.y, dpu);
                dpu = STRATA_DP4A((int) wu.z, xv.z, dpu);
                dpu = STRATA_DP4A((int) wu.w, xv.w, dpu);
                acc_g[m] = fmaf(dwg * dx, __int2float_rn(dpg), acc_g[m]);
                acc_u[m] = fmaf(dwu * dx, __int2float_rn(dpu), acc_u[m]);
            }
        }
        if (n_sb & 1) {
            const int sb = n_sb - 1;
            if (hw == 0) {
                const uint4 wg = __ldcs(wg_qs4 + sb * 16 + sub);
                const uint16_t dgb = __ldcs(wg_d + sb * 8 + kb_in);
                const float dwg = __half2float(*reinterpret_cast<const half*>(&dgb));
                const uint4 wu = __ldcs(wu_qs4 + sb * 16 + sub);
                const uint16_t dub = __ldcs(wu_d + sb * 8 + kb_in);
                const float dwu = __half2float(*reinterpret_cast<const half*>(&dub));
                const int qb = sb * 8 + kb_in;
#pragma unroll
                for (int m = 0; m < NCOLS; ++m) {
                    const QB* xb = x + (size_t) m * (size_t) n_q8 + qb;
                    const int* qp = reinterpret_cast<const int*>(xb->qs) + hblk * 4;
                    const int x0 = __ldg(qp + 0), x1 = __ldg(qp + 1), x2 = __ldg(qp + 2), x3 = __ldg(qp + 3);
                    const float dx = __low2float(__ldg(&xb->ds));
                    int dpg = 0, dpu = 0;
                    dpg = STRATA_DP4A((int) wg.x, x0, dpg); dpg = STRATA_DP4A((int) wg.y, x1, dpg);
                    dpg = STRATA_DP4A((int) wg.z, x2, dpg); dpg = STRATA_DP4A((int) wg.w, x3, dpg);
                    dpu = STRATA_DP4A((int) wu.x, x0, dpu); dpu = STRATA_DP4A((int) wu.y, x1, dpu);
                    dpu = STRATA_DP4A((int) wu.z, x2, dpu); dpu = STRATA_DP4A((int) wu.w, x3, dpu);
                    acc_g[m] = fmaf(dwg * dx, __int2float_rn(dpg), acc_g[m]);
                    acc_u[m] = fmaf(dwu * dx, __int2float_rn(dpu), acc_u[m]);
                }
            }
        }
    } else {
#pragma unroll 1
    for (int sb = hw; sb < n_sb; sb += 2) {
        const uint4 wg = __ldcs(wg_qs4 + sb * 16 + sub);
        const uint16_t dgb = __ldcs(wg_d + sb * 8 + kb_in);
        const float dwg = __half2float(*reinterpret_cast<const half*>(&dgb));
        const uint4 wu = __ldcs(wu_qs4 + sb * 16 + sub);
        const uint16_t dub = __ldcs(wu_d + sb * 8 + kb_in);
        const float dwu = __half2float(*reinterpret_cast<const half*>(&dub));
        const int qb = sb * 8 + kb_in;
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            const QB* xb = x + (size_t) m * (size_t) n_q8 + qb;
            const int* qp = reinterpret_cast<const int*>(xb->qs) + hblk * 4;
            const int x0 = __ldg(qp + 0);
            const int x1 = __ldg(qp + 1);
            const int x2 = __ldg(qp + 2);
            const int x3 = __ldg(qp + 3);
            const float dx = __low2float(__ldg(&xb->ds));
            int dpg = 0, dpu = 0;
            dpg = STRATA_DP4A((int) wg.x, x0, dpg);
            dpg = STRATA_DP4A((int) wg.y, x1, dpg);
            dpg = STRATA_DP4A((int) wg.z, x2, dpg);
            dpg = STRATA_DP4A((int) wg.w, x3, dpg);
            dpu = STRATA_DP4A((int) wu.x, x0, dpu);
            dpu = STRATA_DP4A((int) wu.y, x1, dpu);
            dpu = STRATA_DP4A((int) wu.z, x2, dpu);
            dpu = STRATA_DP4A((int) wu.w, x3, dpu);
            acc_g[m] = fmaf(dwg * dx, __int2float_rn(dpg), acc_g[m]);
            acc_u[m] = fmaf(dwu * dx, __int2float_rn(dpu), acc_u[m]);
        }
    }
    }

#pragma unroll
    for (int m = 0; m < NCOLS; ++m) {
        float gv = acc_g[m];
        float uv = acc_u[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gv += __shfl_xor_sync(0xffffffffu, gv, off);
            uv += __shfl_xor_sync(0xffffffffu, uv, off);
        }
        if (lane == 0) {
            const float gc = fminf(gv, limit);
            const float uc = fminf(fmaxf(uv, -limit), limit);
            h_scratch[(size_t) m * (size_t) n_out + (size_t) row] = (gc / (1.0f + expf(-gc))) * uc;
        }
    }

    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        const int grp = (int) blockIdx.x >> 2;
        unsigned* const cnt = q8_cnt + grp;
        const unsigned prev = atomicAdd(cnt, 1u);
        is_last = (prev == 3u) ? 1 : 0;
        if (is_last) atomicExch(cnt, 0u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    const int g0 = ((int) blockIdx.x & ~3) << 3;
    if (warp < NCOLS) {
        const float hv = *reinterpret_cast<const volatile float*>(
            h_scratch + (size_t) warp * (size_t) n_out + (size_t) (g0 + lane));
        q8_put(out_q8 + (size_t) warp * (size_t) (n_out >> 5), g0 + lane, hv);
    }
}

template <int NCOLS>
static void launch_shexp_q8_soa_m(const void* wg, const void* wu, const void* x, float* h_scratch,
                                  void* out_q8, unsigned* q8_cnt, int n_in, int n_out, float limit, cudaStream_t s) {
    static bool init_l1 = false;
    if (!init_l1) {
        (void) cudaFuncSetAttribute(q4_shexp_q8_soa_swiglu_q8_1_kernel<NCOLS>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 0);
        init_l1 = true;
    }
    q4_shexp_q8_soa_swiglu_q8_1_kernel<NCOLS><<<(unsigned) (n_out >> 3), 256, 0, s>>>(
        static_cast<const uint8_t*>(wg), static_cast<const uint8_t*>(wu),
        static_cast<const QB*>(x), h_scratch, static_cast<QB*>(out_q8), q8_cnt, n_in, n_out, limit);
}

// SHALE_V08_TP2_PHASE4C_PEAK: True Single-Read M16 Fused SharedExp Dual-Plane Q8_0 SoA + SwiGLU + Q8_1 (9.2KB SMEM, 0 spill!)
// Reads sh_gate & sh_up weights ONCE for all 9..16 tokens (cuts 40-layer SharedExp launches & weight reads in half!).
__global__ void __launch_bounds__(256, 3)
q4_shexp_q8_soa_swiglu_q8_1_m16_kernel(const uint8_t* __restrict__ wg_soa, const uint8_t* __restrict__ wu_soa,
                                       const QB* __restrict__ x, float* __restrict__ h_scratch,
                                       QB* __restrict__ out_q8, unsigned* __restrict__ q8_cnt,
                                       int n_in, int n_out, int rows, float limit) {
    __shared__ int4  s_x[2][16][16];   // 8,192 B ping-pong
    __shared__ float s_dx[2][16][8];   // 1,024 B ping-pong

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int hw    = lane >> 4;       // 0 = gate, 1 = up
    const int sub   = lane & 15;       // 16 x 16B = 256 weights/sb
    const int kb_in = sub >> 1;
    const int row   = (int) blockIdx.x * 8 + warp;
    const int n_sb  = n_in >> 8;
    const int n_q8  = n_in >> 5;

    const uint8_t* w_soa = hw ? wu_soa : wg_soa;
    const uint4* w_qs4   = reinterpret_cast<const uint4*>(w_soa + (size_t) row * (size_t) n_in);
    const uint16_t* w_d  = reinterpret_cast<const uint16_t*>(w_soa + (size_t) n_out * (size_t) n_in) + (size_t) row * (size_t) n_q8;

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int lm   = tid >> 4;
    const int lsub = tid & 15;
    const int lkb  = lsub >> 1;
    const int lhbk = lsub & 1;
    const int dm   = tid >> 3;
    const int dkb  = tid & 7;

#pragma unroll 1
    for (int sb = 0; sb < n_sb; ++sb) {
        const int buf = sb & 1;
        if (lm < rows) {
            const QB* xb = x + (size_t) lm * (size_t) n_q8 + (size_t) (sb * 8 + lkb);
            const int* qp = reinterpret_cast<const int*>(xb->qs) + lhbk * 4;
            s_x[buf][lm][lsub] = make_int4(__ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3));
        }
        if (tid < 128 && dm < rows) {
            const QB* xb = x + (size_t) dm * (size_t) n_q8 + (size_t) (sb * 8 + dkb);
            s_dx[buf][dm][dkb] = __low2float(__ldg(&xb->ds));
        }
        const uint4 wv    = __ldcs(w_qs4 + sb * 16 + sub);
        const uint16_t db = __ldcs(w_d + sb * 8 + kb_in);
        const float dw    = __half2float(*reinterpret_cast<const half*>(&db));
        __syncthreads();

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int4 xv  = s_x[buf][m][sub];
            const float dx = s_dx[buf][m][kb_in];
            int dp = 0;
            dp = __dp4a(int(wv.x), xv.x, dp);
            dp = __dp4a(int(wv.y), xv.y, dp);
            dp = __dp4a(int(wv.z), xv.z, dp);
            dp = __dp4a(int(wv.w), xv.w, dp);
            acc0[m] = fmaf(dw * dx, __int2float_rn(dp), acc0[m]);
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (8 + m < rows) {
                const int4 xv  = s_x[buf][8 + m][sub];
                const float dx = s_dx[buf][8 + m][kb_in];
                int dp = 0;
                dp = __dp4a(int(wv.x), xv.x, dp);
                dp = __dp4a(int(wv.y), xv.y, dp);
                dp = __dp4a(int(wv.z), xv.z, dp);
                dp = __dp4a(int(wv.w), xv.w, dp);
                acc1[m] = fmaf(dw * dx, __int2float_rn(dp), acc1[m]);
            }
        }
    }

    auto emit_tok = [&](int tk, float val_half) {
        float v = val_half;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 16);
        const float other = __shfl_xor_sync(0xffffffffu, v, 16);
        if (lane == 0) {
            float g = v;
            float u = other;
            if (limit > 0.0f) {
                g = fminf(g, limit);
                u = fmaxf(-limit, fminf(u, limit));
            }
            h_scratch[(size_t) tk * (size_t) n_out + row] = g * q4_sigmoid(g) * u;
        }
    };

#pragma unroll
    for (int m = 0; m < 8; ++m) emit_tok(m, acc0[m]);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (8 + m < rows) emit_tok(8 + m, acc1[m]);
    }

    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        const int grp = (int) blockIdx.x >> 2;
        unsigned* const cnt = q8_cnt + grp;
        const unsigned prev = atomicAdd(cnt, 1u);
        is_last = (prev == 3u) ? 1 : 0;
        if (is_last) atomicExch(cnt, 0u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    const int g0 = ((int) blockIdx.x & ~3) << 3;
    for (int tk = warp; tk < rows; tk += 8) {
        const float hv = *reinterpret_cast<const volatile float*>(
            h_scratch + (size_t) tk * (size_t) n_out + (size_t) (g0 + lane));
        q8_put(out_q8 + (size_t) tk * (size_t) (n_out >> 5), g0 + lane, hv);
    }
}

bool q4_shexp_q8_soa_swiglu_q8_1(const void* w_gate_soa, const void* w_up_soa, const void* x_q8_1,
                                 float* h_scratch, void* out_q8_1, unsigned* q8_cnt,
                                 int n_in, int n_out, int rows, float limit, void* stream) {
#if !defined(__HIPCC__)
    if (!w_gate_soa || !w_up_soa || !x_q8_1 || !h_scratch || !out_q8_1 || !q8_cnt) return false;
    // SHALE_V08_TP2_PHASE4B_W16: 2-chunk fused SharedExp for rows=9..16 (0 extra regs, 0 spill)
    if (rows < 1 || rows > 16 || (n_in % 512) != 0 || (n_out % 32) != 0 || n_out > 2048) return false;
    // SHALE_V08_TP2_PHASE4C_PEAK: single-read M16 SharedExp (STRATA_SHEXP_M16=1 default, =0 2x8 chunk A/B)
    if (rows > 8) {
        static const bool shexp_m16_on = [] {
            const char* v = std::getenv("STRATA_SHEXP_M16");
            return !(v && v[0] != '\0' && std::atoi(v) == 0);
        }();
        if (shexp_m16_on) {
            static bool init_shm16 = false;
            if (!init_shm16) {
                (void) cudaFuncSetAttribute(q4_shexp_q8_soa_swiglu_q8_1_m16_kernel,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                init_shm16 = true;
            }
            q4_shexp_q8_soa_swiglu_q8_1_m16_kernel<<<(unsigned) (n_out >> 3), 256, 0, cs(stream)>>>(
                static_cast<const uint8_t*>(w_gate_soa), static_cast<const uint8_t*>(w_up_soa),
                static_cast<const QB*>(x_q8_1), h_scratch, static_cast<QB*>(out_q8_1), q8_cnt,
                n_in, n_out, rows, limit);
            launched("q4_shexp_q8_soa_swiglu_q8_1_m16");
            return true;
        }
        const size_t x_tok_qb = (size_t) (n_in >> 5);
        const size_t o_tok_qb = (size_t) (n_out >> 5);
        if (!q4_shexp_q8_soa_swiglu_q8_1(w_gate_soa, w_up_soa, x_q8_1, h_scratch, out_q8_1, q8_cnt, n_in, n_out, 8, limit, stream))
            return false;
        return q4_shexp_q8_soa_swiglu_q8_1(
            w_gate_soa, w_up_soa,
            reinterpret_cast<const QB*>(x_q8_1) + 8u * x_tok_qb,
            h_scratch + 8u * (size_t) n_out,
            reinterpret_cast<QB*>(out_q8_1) + 8u * o_tok_qb,
            q8_cnt, n_in, n_out, rows - 8, limit, stream);
    }
    cudaStream_t s = cs(stream);
    switch (rows) {
    case 1: launch_shexp_q8_soa_m<1>(w_gate_soa, w_up_soa, x_q8_1, h_scratch, out_q8_1, q8_cnt, n_in, n_out, limit, s); break;
    case 2: launch_shexp_q8_soa_m<2>(w_gate_soa, w_up_soa, x_q8_1, h_scratch, out_q8_1, q8_cnt, n_in, n_out, limit, s); break;
    case 3: launch_shexp_q8_soa_m<3>(w_gate_soa, w_up_soa, x_q8_1, h_scratch, out_q8_1, q8_cnt, n_in, n_out, limit, s); break;
    case 4: launch_shexp_q8_soa_m<4>(w_gate_soa, w_up_soa, x_q8_1, h_scratch, out_q8_1, q8_cnt, n_in, n_out, limit, s); break;
    case 5: launch_shexp_q8_soa_m<5>(w_gate_soa, w_up_soa, x_q8_1, h_scratch, out_q8_1, q8_cnt, n_in, n_out, limit, s); break;
    case 6: launch_shexp_q8_soa_m<6>(w_gate_soa, w_up_soa, x_q8_1, h_scratch, out_q8_1, q8_cnt, n_in, n_out, limit, s); break;
    case 7: launch_shexp_q8_soa_m<7>(w_gate_soa, w_up_soa, x_q8_1, h_scratch, out_q8_1, q8_cnt, n_in, n_out, limit, s); break;
    case 8: launch_shexp_q8_soa_m<8>(w_gate_soa, w_up_soa, x_q8_1, h_scratch, out_q8_1, q8_cnt, n_in, n_out, limit, s); break;
    default: return false;
    }
    launched("q4_shexp_q8_soa_swiglu_q8_1");
    return true;
#else
    (void) w_gate_soa; (void) w_up_soa; (void) x_q8_1; (void) h_scratch; (void) out_q8_1; (void) q8_cnt;
    (void) n_in; (void) n_out; (void) rows; (void) limit; (void) stream;
    return false;
#endif
}

void q4_moe_persistent_gr_write(float* r, const float* fo, const float* sg, const void* moe_acc,
                                const float* inject, float* tap_out, int64_t tap_stride,
                                int n_embd, int hc, int rows, bool det_int32, void* stream) {
    if (rows <= 0) return;
    const dim3 blocks(grid_div(n_embd >> 2, 64), rows);
    if (det_int32) {
        if (tap_out != nullptr)
            q4_moe_persistent_gr_write_v4_sm75_kernel<true, true><<<blocks, 64, 0, cs(stream)>>>(
                r, fo, sg, moe_acc, inject, tap_out, tap_stride, n_embd, hc);
        else
            q4_moe_persistent_gr_write_v4_sm75_kernel<true, false><<<blocks, 64, 0, cs(stream)>>>(
                r, fo, sg, moe_acc, inject, (float*) nullptr, int64_t(0), n_embd, hc);
    } else {
        if (tap_out != nullptr)
            q4_moe_persistent_gr_write_v4_sm75_kernel<false, true><<<blocks, 64, 0, cs(stream)>>>(
                r, fo, sg, moe_acc, inject, tap_out, tap_stride, n_embd, hc);
        else
            q4_moe_persistent_gr_write_v4_sm75_kernel<false, false><<<blocks, 64, 0, cs(stream)>>>(
                r, fo, sg, moe_acc, inject, (float*) nullptr, int64_t(0), n_embd, hc);
    }
    launched("q4_moe_persistent_gr_write");
}

void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0) return;
    const int d_inner = n_head * head_dim;
    if (d_inner % 32 != 0) throw std::invalid_argument("q4_mul_sigmoid_q8_1: requires n_head * head_dim % 32 == 0");
    launch_pdl(q4_mul_sigmoid_q8_1_kernel, dim3(grid_div(d_inner, 256), rows), dim3(256), 0, cs(stream),
               att, qg, (QB*) q8, head_dim, n_head);
    launched("q4_mul_sigmoid_q8_1");
}

template <bool WRITE_ATT>
__global__ void __launch_bounds__(256)
q4_mul_sigmoid_f16_v4_kernel(float* __restrict__ att, const float* __restrict__ qg,
                             __half* __restrict__ out_f16, int head_dim, int n_head) {
    const int h   = (int) blockIdx.x;
    const int t   = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int d_inner = n_head * head_dim;
    const int h4 = head_dim >> 2;
    const size_t att_base4 = ((size_t) t * (size_t) d_inner + (size_t) h * (size_t) head_dim) >> 2;
    const size_t qg_base4  = (((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * head_dim) + (size_t) head_dim) >> 2;
    float4* const a4       = reinterpret_cast<float4*>(att) + att_base4;
    const float4* const g4 = reinterpret_cast<const float4*>(qg) + qg_base4;
    uint2* const f16_4     = reinterpret_cast<uint2*>(out_f16) + att_base4;

    for (int j4 = tid; j4 < h4; j4 += (int) blockDim.x) {
        const float4 av = __ldg(a4 + j4);
        const float4 gv = __ldg(g4 + j4);
        float4 o;
        o.x = av.x * q4_sigmoid(gv.x);
        o.y = av.y * q4_sigmoid(gv.y);
        o.z = av.z * q4_sigmoid(gv.z);
        o.w = av.w * q4_sigmoid(gv.w);
        if constexpr (WRITE_ATT) a4[j4] = o;
        const __half2 h01 = __float22half2_rn(make_float2(o.x, o.y));
        const __half2 h23 = __float22half2_rn(make_float2(o.z, o.w));
        f16_4[j4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                               *reinterpret_cast<const uint32_t*>(&h23));
    }
}

void q4_mul_sigmoid_i8m(float* att, const float* qg, void* out_i8m, int head_dim, int n_head, int rows,
                        bool write_att, void* stream) {
    if (rows <= 0) return;
    if ((head_dim % 32) != 0) throw std::invalid_argument("q4_mul_sigmoid_i8m: requires head_dim % 32 == 0");
    const int h4 = head_dim >> 2;
    const int threads = (h4 <= 256 && (h4 % 8) == 0) ? h4 : 256;
    const dim3 grid((unsigned) n_head, (unsigned) rows, 1u);
    if (write_att) {
        q4_mul_sigmoid_i8m_v4_kernel<true><<<grid, threads, 0, cs(stream)>>>(att, qg, out_i8m, head_dim, n_head, rows);
    } else {
        q4_mul_sigmoid_i8m_v4_kernel<false><<<grid, threads, 0, cs(stream)>>>(att, qg, out_i8m, head_dim, n_head, rows);
    }
    launched("q4_mul_sigmoid_i8m");
}

void q4_mul_sigmoid_f16(float* att, const float* qg, void* out_f16, int head_dim, int n_head, int rows,
                        bool write_att, void* stream) {
    if (rows <= 0) return;
    if ((head_dim % 4) != 0) throw std::invalid_argument("q4_mul_sigmoid_f16: requires head_dim % 4 == 0");
    const int h4 = head_dim >> 2;
    const int threads = (h4 <= 256) ? h4 : 256;
    const dim3 grid((unsigned) n_head, (unsigned) rows, 1u);
    if (write_att) {
        q4_mul_sigmoid_f16_v4_kernel<true><<<grid, threads, 0, cs(stream)>>>(
            att, qg, reinterpret_cast<__half*>(out_f16), head_dim, n_head);
    } else {
        q4_mul_sigmoid_f16_v4_kernel<false><<<grid, threads, 0, cs(stream)>>>(
            att, qg, reinterpret_cast<__half*>(out_f16), head_dim, n_head);
    }
    launched("q4_mul_sigmoid_f16");
}

// ---- Shale v0.6 512K: Batch-Coalesced Cold KV Dedup + PCIe Burst Gather + Remap ----

int q4_pf_512k_v06_mask() {
#if defined(STRATA_USE_HIP)
    return 0;
#else
    static const int mask = [] {
        const char* v = std::getenv("STRATA_PF_512K_V06");
        if (v == nullptr || v[0] == '\0') return 15;
        const int x = std::atoi(v);
        return x <= 0 ? 0 : x;
    }();
    return mask;
#endif
}

#if !defined(STRATA_USE_HIP)
__global__ void __launch_bounds__(256)
q4_qsa_cold_mark_kernel(const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ sel_count,
                        int32_t* __restrict__ blk_map, int sel_cap, int hot_lo, int idx_block) {
    const int row = (int) blockIdx.x;
    const int cnt = sel_count[row];
    const int32_t* ids = sel_ids + (size_t) row * (size_t) sel_cap;
    for (int i = (int) threadIdx.x; i < cnt; i += 256) {
        const int c = ids[i];
        if (c >= hot_lo) break;
        if (c >= 0) {
            const int b = (idx_block == 4) ? (c >> 2) : (c / idx_block);
            if (blk_map[b] == 0) blk_map[b] = 1;
        }
    }
}

__global__ void __launch_bounds__(256)
q4_qsa_cold_scan_p1_kernel(const int32_t* __restrict__ blk_map, int n_cold_blocks,
                           int32_t* __restrict__ cta_sums) {
    __shared__ int s_warp[8];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b0 = (int) blockIdx.x * 1024 + (tid << 2);
    int sum = 0;
    if (b0 + 3 < n_cold_blocks) {
        const int4 v = *reinterpret_cast<const int4*>(blk_map + b0);
        sum = (v.x != 0) + (v.y != 0) + (v.z != 0) + (v.w != 0);
    } else {
        if (b0 + 0 < n_cold_blocks) sum += (blk_map[b0 + 0] != 0);
        if (b0 + 1 < n_cold_blocks) sum += (blk_map[b0 + 1] != 0);
        if (b0 + 2 < n_cold_blocks) sum += (blk_map[b0 + 2] != 0);
        if (b0 + 3 < n_cold_blocks) sum += (blk_map[b0 + 3] != 0);
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int w = (lane < 8) ? s_warp[lane] : 0;
        w += __shfl_xor_sync(0xffffffffu, w, 4);
        w += __shfl_xor_sync(0xffffffffu, w, 2);
        w += __shfl_xor_sync(0xffffffffu, w, 1);
        if (lane == 0) cta_sums[blockIdx.x] = w;
    }
}

__global__ void __launch_bounds__(256)
q4_qsa_cold_scan_p2_kernel(int32_t* __restrict__ blk_map, int n_cold_blocks,
                           const int32_t* __restrict__ cta_sums, int n_tiles,
                           int32_t* __restrict__ blk_list, int cap_blocks,
                           int32_t* __restrict__ d_total_u) {
    __shared__ int s_warp[8];
    __shared__ int s_cta_base;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp == 0) {
        int pref = 0;
        int tot = 0;
        for (int i = lane; i < n_tiles; i += 32) {
            const int c = cta_sums[i];
            tot += c;
            if (i < (int) blockIdx.x) pref += c;
        }
        pref += __shfl_xor_sync(0xffffffffu, pref, 16);
        pref += __shfl_xor_sync(0xffffffffu, pref, 8);
        pref += __shfl_xor_sync(0xffffffffu, pref, 4);
        pref += __shfl_xor_sync(0xffffffffu, pref, 2);
        pref += __shfl_xor_sync(0xffffffffu, pref, 1);
        if (lane == 0) s_cta_base = pref;
        if (blockIdx.x == 0) {
            tot += __shfl_xor_sync(0xffffffffu, tot, 16);
            tot += __shfl_xor_sync(0xffffffffu, tot, 8);
            tot += __shfl_xor_sync(0xffffffffu, tot, 4);
            tot += __shfl_xor_sync(0xffffffffu, tot, 2);
            tot += __shfl_xor_sync(0xffffffffu, tot, 1);
            if (lane == 0) *d_total_u = tot;
        }
    }
    __syncthreads();

    const int b0 = (int) blockIdx.x * 1024 + (tid << 2);
    int f0 = 0, f1 = 0, f2 = 0, f3 = 0;
    if (b0 + 3 < n_cold_blocks) {
        const int4 v = *reinterpret_cast<const int4*>(blk_map + b0);
        f0 = (v.x != 0); f1 = (v.y != 0); f2 = (v.z != 0); f3 = (v.w != 0);
    } else {
        if (b0 + 0 < n_cold_blocks) f0 = (blk_map[b0 + 0] != 0);
        if (b0 + 1 < n_cold_blocks) f1 = (blk_map[b0 + 1] != 0);
        if (b0 + 2 < n_cold_blocks) f2 = (blk_map[b0 + 2] != 0);
        if (b0 + 3 < n_cold_blocks) f3 = (blk_map[b0 + 3] != 0);
    }
    const int t_sum = f0 + f1 + f2 + f3;
    int w_inc = t_sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, w_inc, d);
        if (lane >= d) w_inc += v;
    }
    const int w_exc = w_inc - t_sum;
    if (lane == 31) s_warp[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        const int x = (lane < 8) ? s_warp[lane] : 0;
        int xi = x;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, xi, d);
            if (lane >= d) xi += v;
        }
        if (lane < 8) s_warp[lane] = xi - x;
    }
    __syncthreads();

    int slot = s_cta_base + s_warp[warp] + w_exc;
    if (f0) { blk_map[b0 + 0] = slot; if (slot < cap_blocks) blk_list[slot] = b0 + 0; ++slot; }
    if (f1) { blk_map[b0 + 1] = slot; if (slot < cap_blocks) blk_list[slot] = b0 + 1; ++slot; }
    if (f2) { blk_map[b0 + 2] = slot; if (slot < cap_blocks) blk_list[slot] = b0 + 2; ++slot; }
    if (f3) { blk_map[b0 + 3] = slot; if (slot < cap_blocks) blk_list[slot] = b0 + 3; ++slot; }
}

// Wave C2B: Warp-per-block (8 blocks/CTA) 128-bit uint4 coalesced PCIe UVA burst gather (zero idle lanes, STACK=0).
__global__ void __launch_bounds__(256)
q4_qsa_cold_gather_uva_kernel(const int32_t* __restrict__ blk_list, int n_blocks,
                              const int8_t* __restrict__ h_kc, const uint16_t* __restrict__ h_ks,
                              const int8_t* __restrict__ h_vc, const uint16_t* __restrict__ h_vs,
                              int8_t* __restrict__ dst_kc, uint16_t* __restrict__ dst_ks,
                              int8_t* __restrict__ dst_vc, uint16_t* __restrict__ dst_vs,
                              int k_cs, int k_ss, int v_cs, int v_ss, int idx_block, int hot_lo) {
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = (int) blockIdx.x * 8 + warp;
    if (slot >= n_blocks) return;
    const int orig_blk = blk_list[slot];
    const int r_src0 = orig_blk * idx_block;
    const int r_dst0 = slot * idx_block;
    const int n_rows = min(idx_block, hot_lo - r_src0);
    if (n_rows <= 0) return;

    const int n_kc_b = n_rows * k_cs;
    const int n_vc_b = n_rows * v_cs;
    const int n_ksc  = n_rows * k_ss;
    const int n_vsc  = n_rows * v_ss;

    const int8_t*   sk  = h_kc   + (size_t) r_src0 * (size_t) k_cs;
    int8_t*         dk  = dst_kc + (size_t) r_dst0 * (size_t) k_cs;
    const int8_t*   sv  = h_vc   + (size_t) r_src0 * (size_t) v_cs;
    int8_t*         dv  = dst_vc + (size_t) r_dst0 * (size_t) v_cs;
    const uint16_t* sks = h_ks   + (size_t) r_src0 * (size_t) k_ss;
    uint16_t*       dks = dst_ks + (size_t) r_dst0 * (size_t) k_ss;
    const uint16_t* svs = h_vs   + (size_t) r_src0 * (size_t) v_ss;
    uint16_t*       dvs = dst_vs + (size_t) r_dst0 * (size_t) v_ss;

    const uintptr_t ptr_bits = (uintptr_t) sk | (uintptr_t) dk | (uintptr_t) sv | (uintptr_t) dv |
                               (uintptr_t) sks | (uintptr_t) dks | (uintptr_t) svs | (uintptr_t) dvs;
    if ((ptr_bits & 15u) == 0u && ((n_kc_b | n_vc_b) & 15) == 0 && ((n_ksc | n_vsc) & 7) == 0) {
        const int n_ku4  = n_kc_b >> 4;
        const int n_vu4  = n_vc_b >> 4;
        const int n_ksu4 = n_ksc >> 3;
        const int n_vsu4 = n_vsc >> 3;
        const uint4* sk4  = reinterpret_cast<const uint4*>(sk);
        uint4*       dk4  = reinterpret_cast<uint4*>(dk);
        const uint4* sv4  = reinterpret_cast<const uint4*>(sv);
        uint4*       dv4  = reinterpret_cast<uint4*>(dv);
        const uint4* sks4 = reinterpret_cast<const uint4*>(sks);
        uint4*       dks4 = reinterpret_cast<uint4*>(dks);
        const uint4* svs4 = reinterpret_cast<const uint4*>(svs);
        uint4*       dvs4 = reinterpret_cast<uint4*>(dvs);

        for (int i = lane; i < n_ku4; i += 32) dk4[i] = __ldg(sk4 + i);
        for (int i = lane; i < n_vu4; i += 32) dv4[i] = __ldg(sv4 + i);
        for (int i = lane; i < n_ksu4; i += 32) dks4[i] = __ldg(sks4 + i);
        for (int i = lane; i < n_vsu4; i += 32) dvs4[i] = __ldg(svs4 + i);
        return;
    }

    const int n_ku4 = n_kc_b >> 4;
    for (int i = lane; i < n_ku4; i += 32) {
        reinterpret_cast<uint4*>(dk)[i] = __ldg(reinterpret_cast<const uint4*>(sk) + i);
    }
    for (int b = (n_ku4 << 4) + lane; b < n_kc_b; b += 32) dk[b] = __ldg(sk + b);

    const int n_vu4 = n_vc_b >> 4;
    for (int i = lane; i < n_vu4; i += 32) {
        reinterpret_cast<uint4*>(dv)[i] = __ldg(reinterpret_cast<const uint4*>(sv) + i);
    }
    for (int b = (n_vu4 << 4) + lane; b < n_vc_b; b += 32) dv[b] = __ldg(sv + b);

    const int n_ksu4 = n_ksc >> 3;
    for (int i = lane; i < n_ksu4; i += 32) {
        reinterpret_cast<uint4*>(dks)[i] = __ldg(reinterpret_cast<const uint4*>(sks) + i);
    }
    for (int s = (n_ksu4 << 3) + lane; s < n_ksc; s += 32) dks[s] = __ldg(sks + s);

    const int n_vsu4 = n_vsc >> 3;
    for (int i = lane; i < n_vsu4; i += 32) {
        reinterpret_cast<uint4*>(dvs)[i] = __ldg(reinterpret_cast<const uint4*>(svs) + i);
    }
    for (int s = (n_vsu4 << 3) + lane; s < n_vsc; s += 32) dvs[s] = __ldg(svs + s);
}

__global__ void __launch_bounds__(256)
q4_qsa_cold_remap_kernel(int32_t* __restrict__ sel_ids, const int32_t* __restrict__ sel_count,
                         const int32_t* __restrict__ blk_map, int sel_cap, int hot_lo, int idx_block) {
    const int row = (int) blockIdx.x;
    const int cnt = sel_count[row];
    int32_t* ids = sel_ids + (size_t) row * (size_t) sel_cap;
    for (int i = (int) threadIdx.x; i < cnt; i += 256) {
        const int c = ids[i];
        if (c >= hot_lo) break;
        if (c >= 0) {
            const int b = (idx_block == 4) ? (c >> 2) : (c / idx_block);
            const int lane = (idx_block == 4) ? (c & 3) : (c - b * idx_block);
            ids[i] = blk_map[b] * idx_block + lane;
        }
    }
}

void q4_qsa_cold_dedup(const int32_t* sel_ids, const int32_t* sel_count, int sel_cap, int rows,
                       int hot_lo, int idx_block,
                       int32_t* blk_map, int32_t* blk_list, int cap_blocks,
                       int32_t* cta_sums, int32_t* d_total_u, void* stream) {
    if (rows <= 0 || hot_lo <= 0 || idx_block <= 0) {
        cudaMemsetAsync(d_total_u, 0, sizeof(int32_t), cs(stream));
        launched("q4_qsa_cold_dedup");
        return;
    }
    const int n_cold_blocks = (hot_lo + idx_block - 1) / idx_block;
    const int n_tiles = (n_cold_blocks + 1023) / 1024;
    cudaMemsetAsync(blk_map, 0, (size_t) n_cold_blocks * sizeof(int32_t), cs(stream));
    q4_qsa_cold_mark_kernel<<<(unsigned) rows, 256, 0, cs(stream)>>>(
        sel_ids, sel_count, blk_map, sel_cap, hot_lo, idx_block);
    q4_qsa_cold_scan_p1_kernel<<<(unsigned) n_tiles, 256, 0, cs(stream)>>>(
        blk_map, n_cold_blocks, cta_sums);
    q4_qsa_cold_scan_p2_kernel<<<(unsigned) n_tiles, 256, 0, cs(stream)>>>(
        blk_map, n_cold_blocks, cta_sums, n_tiles, blk_list, cap_blocks, d_total_u);
    launched("q4_qsa_cold_dedup");
}

void q4_qsa_cold_gather_remap(int32_t* sel_ids, const int32_t* sel_count, int sel_cap, int rows,
                              int hot_lo, int idx_block,
                              const int32_t* blk_map, const int32_t* blk_list, int n_blocks,
                              const int8_t* h_kc, const uint16_t* h_ks, const int8_t* h_vc, const uint16_t* h_vs,
                              int8_t* dst_kc, uint16_t* dst_ks, int8_t* dst_vc, uint16_t* dst_vs,
                              int kv_stride, int sc_stride, void* stream,
                              int v_kv_stride, int v_sc_stride) {
    if (rows <= 0 || n_blocks <= 0) return;
    const int v_cs = (v_kv_stride > 0) ? v_kv_stride : kv_stride;
    const int v_ss = (v_sc_stride > 0) ? v_sc_stride : sc_stride;
    const unsigned gather_ctas = (unsigned) ((n_blocks + 7) / 8);
    q4_qsa_cold_gather_uva_kernel<<<gather_ctas, 256, 0, cs(stream)>>>(
        blk_list, n_blocks, h_kc, h_ks, h_vc, h_vs, dst_kc, dst_ks, dst_vc, dst_vs,
        kv_stride, sc_stride, v_cs, v_ss, idx_block, hot_lo);
    q4_qsa_cold_remap_kernel<<<(unsigned) rows, 256, 0, cs(stream)>>>(
        sel_ids, sel_count, blk_map, sel_cap, hot_lo, idx_block);
    launched("q4_qsa_cold_gather_remap");
}

// ---- Shale v0.6 512K Decode: 0-Extra-VRAM Per-Layer GPU Cross-Step Cold Block Cache ----

int q4_dec_512k_v06_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_DEC_512K_V06");
        if (v == nullptr || v[0] == '\0') return 3;
        const int x = std::atoi(v);
        return x <= 0 ? 0 : x;
    }();
    return mask;
}

static constexpr int kDecCacheMaxMissRefs = 4096;

__global__ void __launch_bounds__(256)
q4_qsa_dec_cache_lookup_kernel(int32_t* __restrict__ sel_ids, const int32_t* __restrict__ sel_count,
                               int sel_cap, int rows, int top_blocks, int idx_block,
                               long long pos, const long long* __restrict__ at, int hot_margin, int ring,
                               int32_t* __restrict__ dec_tags, uint32_t* __restrict__ dec_rr,
                               int n_sets, int ways, int layer_slot_base,
                               int32_t* __restrict__ miss_blk, int32_t* __restrict__ miss_slot,
                               int miss_cap, int32_t* __restrict__ d_n_miss) {
    extern __shared__ int32_t s_tags[];   // n_sets * ways int32 (<= 256 * 16 = 16 KiB)
    __shared__ uint32_t s_rr[256];
    __shared__ uint32_t s_pin[256];
    __shared__ int32_t  s_head[256];
    __shared__ int32_t  s_mref_b[kDecCacheMaxMissRefs];
    __shared__ uint16_t s_mref_pos[kDecCacheMaxMissRefs];
    __shared__ int16_t  s_mref_next[kDecCacheMaxMissRefs];
    __shared__ int32_t  s_max_bi[16];
    __shared__ int      s_mref_cnt;
    __shared__ int      s_n_uniq_miss;

    const int tid = (int) threadIdx.x;
    const long long cur_pos = at ? *at : pos;
    const long long lo = cur_pos + (long long) hot_margin - (long long) ring;
    const int hot_lo = (lo > 0) ? (int) lo : 0;
    const int hot_blk_lo = (idx_block == 4) ? (hot_lo >> 2) : (hot_lo / idx_block);
    if (hot_blk_lo <= 0) {
        if (tid == 0) *d_n_miss = 0;
        return;
    }

    const int total_tags = n_sets * ways;
    for (int i = tid; i < total_tags; i += 256) s_tags[i] = __ldg(dec_tags + i);
    if (tid < n_sets) {
        s_rr[tid] = __ldg(dec_rr + tid);
        s_pin[tid] = 0u;
        s_head[tid] = -1;
    }
    if (tid < rows && tid < 16) {
        const int sc = sel_count[tid];
        s_max_bi[tid] = (idx_block == 4) ? (sc >> 2) : (sc / idx_block);
    }
    if (tid == 0) {
        s_mref_cnt = 0;
        s_n_uniq_miss = 0;
    }
    __syncthreads();

    const uint32_t set_mask = (uint32_t) (n_sets - 1);
    const int total_blks = rows * top_blocks;
    const bool tb_pow2 = (top_blocks & (top_blocks - 1)) == 0;
    const int tb_shift = tb_pow2 ? (__ffs(top_blocks) - 1) : 0;
    const int tb_mask  = top_blocks - 1;

    // Phase 1: Parallel lock-free hit probe, in-place remap & per-set linked-list miss bucketing.
    for (int idx = tid; idx < total_blks; idx += 256) {
        const int qi = tb_pow2 ? (idx >> tb_shift) : (idx / top_blocks);
        const int bi = tb_pow2 ? (idx & tb_mask) : (idx - qi * top_blocks);
        if (bi >= s_max_bi[qi]) continue;
        int32_t* const dst = sel_ids + (size_t) qi * (size_t) sel_cap + bi * idx_block;
        const int c0 = dst[0];
        if (c0 < 0 || c0 >= hot_lo) continue;
        const int b = (idx_block == 4) ? (c0 >> 2) : (c0 / idx_block);
        if (b >= hot_blk_lo) continue;

        const uint32_t s = ((uint32_t) b ^ ((uint32_t) b >> 8)) & set_mask;
        const int32_t* const stags = s_tags + (int) s * ways;
        int hit_w = -1;
        for (int w = 0; w < ways; ++w) {
            if (stags[w] == b) { hit_w = w; break; }
        }
        if (hit_w >= 0) {
            atomicOr(&s_pin[s], 1u << hit_w);
            const int base_row = (layer_slot_base + (int) s * ways + hit_w) * idx_block;
            if (idx_block == 4) {
                dst[0] = 0x40000000 | (base_row + 0);
                dst[1] = 0x40000000 | (base_row + 1);
                dst[2] = 0x40000000 | (base_row + 2);
                dst[3] = 0x40000000 | (base_row + 3);
            } else {
                for (int lane = 0; lane < idx_block; ++lane) {
                    dst[lane] = 0x40000000 | (base_row + lane);
                }
            }
        } else {
            const int m = atomicAdd(&s_mref_cnt, 1);
            if (m < kDecCacheMaxMissRefs) {
                s_mref_b[m] = b;
                s_mref_pos[m] = (uint16_t) ((qi << 10) | bi);
                const int prev = atomicExch(&s_head[s], m);
                s_mref_next[m] = (int16_t) prev;
            }
        }
    }
    __syncthreads();

    // Phase 2: O(misses_in_set) bucketed walk — thread `tid` walks only its own set's miss chain!
    if (tid < n_sets) {
        int k = s_head[tid];
        if (k >= 0) {
            int32_t* const my_tags = s_tags + tid * ways;
            uint32_t pin = s_pin[tid];
            int rr = (int) s_rr[tid];
            for (; k >= 0; k = (int) s_mref_next[k]) {
                const int b = s_mref_b[k];
                int hit_w = -1;
                for (int w = 0; w < ways; ++w) {
                    if (my_tags[w] == b) { hit_w = w; break; }
                }
                if (hit_w < 0) {
                    int vic = -1;
                    for (int j = 0; j < ways; ++j) {
                        int cand = rr + j;
                        if (cand >= ways) cand -= ways;
                        if (my_tags[cand] < 0) { vic = cand; break; }
                    }
                    if (vic < 0) {
                        for (int j = 0; j < ways; ++j) {
                            int cand = rr + j;
                            if (cand >= ways) cand -= ways;
                            if ((pin & (1u << cand)) == 0u) { vic = cand; break; }
                        }
                    }
                    if (vic >= 0) {
                        const int mi = atomicAdd(&s_n_uniq_miss, 1);
                        if (mi < miss_cap) {
                            my_tags[vic] = b;
                            hit_w = vic;
                            rr = (vic + 1 < ways) ? (vic + 1) : 0;
                            miss_blk[mi]  = b;
                            miss_slot[mi] = layer_slot_base + tid * ways + vic;
                        }
                    }
                }
                if (hit_w >= 0) {
                    pin |= (1u << hit_w);
                    const uint16_t loc = s_mref_pos[k];
                    const int qi = (int) (loc >> 10);
                    const int bi = (int) (loc & 1023u);
                    int32_t* const dst = sel_ids + (size_t) qi * (size_t) sel_cap + bi * idx_block;
                    const int base_row = (layer_slot_base + tid * ways + hit_w) * idx_block;
                    if (idx_block == 4) {
                        dst[0] = 0x40000000 | (base_row + 0);
                        dst[1] = 0x40000000 | (base_row + 1);
                        dst[2] = 0x40000000 | (base_row + 2);
                        dst[3] = 0x40000000 | (base_row + 3);
                    } else {
                        for (int lane = 0; lane < idx_block; ++lane) {
                            dst[lane] = 0x40000000 | (base_row + lane);
                        }
                    }
                }
            }
            s_rr[tid] = (uint32_t) rr;
        }
    }
    __syncthreads();

    const int n_miss = min(s_n_uniq_miss, miss_cap);
    if (n_miss > 0) {
        for (int i = tid; i < total_tags; i += 256) dec_tags[i] = s_tags[i];
        if (tid < n_sets) dec_rr[tid] = s_rr[tid];
    }
    if (tid == 0) *d_n_miss = n_miss;
}

__global__ void __launch_bounds__(256)
q4_qsa_dec_cache_fill_kernel(const int32_t* __restrict__ d_n_miss,
                             const int32_t* __restrict__ miss_blk,
                             const int32_t* __restrict__ miss_slot,
                             const int8_t* __restrict__ h_kc, const uint16_t* __restrict__ h_ks,
                             const int8_t* __restrict__ h_vc, const uint16_t* __restrict__ h_vs,
                             int8_t* __restrict__ dst_kc, uint16_t* __restrict__ dst_ks,
                             int8_t* __restrict__ dst_vc, uint16_t* __restrict__ dst_vs,
                             int k_cs, int k_ss, int v_cs, int v_ss, int idx_block) {
    const int n_miss = *d_n_miss;
    if (n_miss <= 0) return;

    const int tid = (int) threadIdx.x;
    const bool is_v = (tid >= 128);
    const int ltid = tid & 127;
    const int kv_stride = is_v ? v_cs : k_cs;
    const int sc_stride = is_v ? v_ss : k_ss;
    const int n_u4 = (idx_block * kv_stride) >> 4;
    const int n_sc = idx_block * sc_stride;

    for (int mi = (int) blockIdx.x; mi < n_miss; mi += (int) gridDim.x) {
        const int r_src0 = miss_blk[mi] * idx_block;
        const int r_dst0 = miss_slot[mi] * idx_block;
        const int8_t*   src_c = (is_v ? h_vc   : h_kc)   + (size_t) r_src0 * (size_t) kv_stride;
        int8_t*         dst_c = (is_v ? dst_vc : dst_kc) + (size_t) r_dst0 * (size_t) kv_stride;
        const uint16_t* src_s = (is_v ? h_vs   : h_ks)   + (size_t) r_src0 * (size_t) sc_stride;
        uint16_t*       dst_s = (is_v ? dst_vs : dst_ks) + (size_t) r_dst0 * (size_t) sc_stride;

        const uint4* sc4 = reinterpret_cast<const uint4*>(src_c);
        uint4*       dc4 = reinterpret_cast<uint4*>(dst_c);
        for (int i = ltid; i < n_u4; i += 128) {
            dc4[i] = __ldg(sc4 + i);
        }
        if ((n_sc & 7) == 0 && (sc_stride & 7) == 0) {
            const int n_su4 = n_sc >> 3;
            const uint4* ss4 = reinterpret_cast<const uint4*>(src_s);
            uint4*       ds4 = reinterpret_cast<uint4*>(dst_s);
            for (int i = ltid; i < n_su4; i += 128) {
                ds4[i] = __ldg(ss4 + i);
            }
        } else {
            for (int i = ltid; i < n_sc; i += 128) {
                dst_s[i] = __ldg(src_s + i);
            }
        }
    }
}

int q4_qsa_dec_cache_max_ways() {
#if defined(STRATA_USE_HIP)
    return 8;
#else
    static const int max_w = [] {
        cudaFuncSetAttribute(q4_qsa_dec_cache_lookup_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (cudaFuncSetAttribute(q4_qsa_dec_cache_lookup_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 24576) == cudaSuccess) {
            return 16;
        }
        (void) cudaGetLastError();
        return 8;
    }();
    return max_w;
#endif
}

void q4_qsa_dec_cache_lookup_fill(int32_t* sel_ids, const int32_t* sel_count, int sel_cap, int rows,
                                  int top_blocks, int idx_block,
                                  int64_t pos, const long long* at, int hot_margin, int ring,
                                  int32_t* dec_tags, uint32_t* dec_rr, int n_sets, int ways, int layer_slot_base,
                                  int32_t* miss_blk, int32_t* miss_slot, int miss_cap, int32_t* d_n_miss,
                                  const int8_t* h_kc, const uint16_t* h_ks, const int8_t* h_vc, const uint16_t* h_vs,
                                  int8_t* dst_kc, uint16_t* dst_ks, int8_t* dst_vc, uint16_t* dst_vs,
                                  int kv_stride, int sc_stride, void* stream,
                                  int v_kv_stride, int v_sc_stride) {
    if (rows <= 0 || top_blocks <= 0 || idx_block <= 0 || n_sets <= 0 || ways <= 0) return;
    const int v_cs = (v_kv_stride > 0) ? v_kv_stride : kv_stride;
    const int v_ss = (v_sc_stride > 0) ? v_sc_stride : sc_stride;
    const size_t tags_smem = (size_t) n_sets * (size_t) ways * sizeof(int32_t);
    q4_qsa_dec_cache_lookup_kernel<<<1, 256, tags_smem, cs(stream)>>>(
        sel_ids, sel_count, sel_cap, rows, top_blocks, idx_block,
        (long long) pos, at, std::max(16, hot_margin), ring,
        dec_tags, dec_rr, n_sets, ways, layer_slot_base,
        miss_blk, miss_slot, miss_cap, d_n_miss);
    q4_qsa_dec_cache_fill_kernel<<<68, 256, 0, cs(stream)>>>(
        d_n_miss, miss_blk, miss_slot,
        h_kc, h_ks, h_vc, h_vs, dst_kc, dst_ks, dst_vc, dst_vs,
        kv_stride, sc_stride, v_cs, v_ss, idx_block);
    launched("q4_qsa_dec_cache_lookup_fill");
}
#endif

}  // namespace strata::poly
