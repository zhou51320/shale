// src/poly/qwen4_kernels.hpp - CUDA/HIP kernels for Qwen4 (general.architecture == "qwen4exp").
//
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build the same sources.
// Every decode kernel reads positions from `at` on the device when given so layers stay CUDA Graph capturable.
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// ---- 1. Fused Gated Residual (Hyper-Connection, arbitrary n_embd, hc, hc_lr) ----

/// Per-stream RMSNorm over [rows, hc, n_embd] with weights w_norm [hc * n_embd].
/// When xq != nullptr (requires n_embd % 32 == 0), also quantizes xn to Q8_1 blocks in the same launch.
/// When i8m_xq != nullptr (requires xq == nullptr, n_embd == 2048), fuses 0-ULP i8m planar quantization directly.
void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream, void* i8m_xq = nullptr);

/// Residual scatter write in place on r [rows, hc * n_embd]:
///   r[t, c, d] += block_out[t, d] * (2.0f * sigmoid(inject[t, c] / hc)).
void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream);

/// Fused residual write of the previous sub-layer + per-stream RMSNorm of the next sub-layer + optional Q8_1/i8m quant.
/// Updates r in place, writes xn [rows, hc * n_embd], and optionally quantizes xn into xq (Q8_1) or i8m_xq (i8m planar).
void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream, void* i8m_xq = nullptr);

/// Splits merged down+inject projection output [rows, hc_lr + hc] into:
///   lo[t, k]     = silu(in[t, k] / hc),   k in [0, hc_lr)
///   inject[t, c] = in[t, hc_lr + c],      c in [0, hc)
/// When lo_xq != nullptr (requires hc_lr % 32 == 0), also quantizes lo to Q8_1 blocks in the same launch.
/// When lo_i8m != nullptr (requires lo_xq == nullptr, hc_lr % 32 == 0), also quantizes lo to planar i8m (0-ULP).
/// When lo_i8m != nullptr, lo may be nullptr to skip writing unused FP32 lo.
void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream, void* lo_i8m = nullptr);

/// In-place silu(lo / hc) over [rows, hc_lr], with optional fused Q8_1 (lo_xq) or planar i8m (lo_i8m) quantization.
void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream, void* lo_i8m = nullptr);

/// Returns true if the active CUDA device supports sm_75+ fused GR up + gate_mean + i8m kernel.
bool q4_gr_up_gate_mean_i8m_sm75_supported();

/// M11: Fused optional residual write + per-stream RMSNorm writing FP16 xn_f16 [rows, 4, 2048] directly (half DRAM
/// write, zero i8m quant) + L1-resident 4-row inject dot product partials [rows, 4, 4] from Q8_0 SoA or BF16.
void q4_gr_norm_f16_inj4(float* r, const float* block_out, const float* prev_inject,
                         const float* w_norm, void* xn_f16,
                         const void* w_down_inject_q8_soa, int total_n_out, int hc_lr,
                         float* inj_part, int n_embd, int hc, int rows, float eps, void* stream,
                         bool block_out_is_f16 = false, bool w_is_bf16 = false);

/// M11: Coalesced FP16 dequantization of rows [row_start, row_start + n_rows) from a Q8_0 Dual-Plane SoA matrix.
void q4_q8_soa_dequant_rows_f16(const void* w_soa, int n_in, int total_n_out, int row_start, int n_rows,
                                uint16_t* dst_f16, void* stream);

/// M11: SiLU(lo / hc) -> planar i8m (no FP32 write-back) + deterministic 4-stream reduction of inj_part -> inject.
void q4_gr_silu_i8m_inj4(const float* lo, const float* inj_part, void* lo_i8m, float* inject,
                         int hc_lr, int hc, int rows, void* stream);

/// Shale v0.7 Phase 4 Opt2: SiLU(lo / hc) -> FP16 lo_f16 + deterministic 4-stream reduction of inj_part -> inject.
void q4_gr_silu_f16_inj4(const float* lo, const float* inj_part, void* lo_f16, float* inject,
                         int hc_lr, int hc, int rows, void* stream);

/// Turing sm_75+ fused prompt-path GR up (Q8_0 dual-plane SOA=2, K=256) + gated stream mean (hc=4) + optional 0-ULP
/// planar i8m quantization of mixed + optional FP16 copy of mixed (for BF16->FP16 Tensor Core cache).
/// Eliminates the entire [rows, hc * n_embd] FP32 gr_gate_ DRAM round-trip. When xn_is_f16 is true, reads FP16 xn.
bool q4_gr_up_gate_mean_i8m_sm75(const void* w_up, const void* lo_i8m, const void* xn,
                                 float* mixed, void* mixed_i8m,
                                 int n_embd, int hc, int hc_lr, int rows, void* stream,
                                 void* mixed_f16 = nullptr, bool xn_is_f16 = false,
                                 bool write_f32 = true);

/// Gated stream mean over [rows, hc, n_embd]:
///   mixed[t, d] = (1 / hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d]).
/// When mixed_xq != nullptr (requires n_embd % 32 == 0), also quantizes mixed to Q8_1 blocks in the same launch.
/// When mixed_i8m != nullptr (requires mixed_xq == nullptr, n_embd == 2048, hc == 4), fuses 0-ULP i8m quantization.
void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream, void* mixed_i8m = nullptr,
                           bool vec4_sm75 = false, bool xn_is_f16 = false,
                           void* mixed_f16 = nullptr, bool write_f32 = true, bool gate_is_f16 = false);

// ---- 2. PLE N-gram Engram (blk.1) ----

/// Fused PLE gating and pre-conv normalization over [rows, hc, n_embd]:
///   1) grouped RMSNorm on ple_k (w_norm_key) and hidden r (w_norm_query)
///   2) per-stream dot s = dot(k, q) / sqrt(n_embd), gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
///   3) gated[t, c, d] = ple_v[t, d] * gate[t, c]
///   4) conv_in = grouped RMSNorm(gated, w_norm_conv)
void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream);

/// Dilated causal depthwise conv1d (kernel=conv_k, dilation=dil, hist=(conv_k-1)*dil) + SiLU + residual add:
///   hidden += gated + silu(conv1d(conv_in, hist, w_conv)),
/// and advances hist [D, hist_len] (oldest-first per channel). Supports window snapshots via snap / stride / snaps.
void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, float* snap = nullptr, size_t stride = 0, unsigned snaps = 0);

/// Multi-sequence variant of q4_ple_conv_res for Engine::step().
void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream);

// ---- 3. QSA Indexer & Sparse GQA Attention ----

/// Stores raw indexer keys [rows, idx_dim] into the 32-row ring idx_raw_ring [32, idx_dim], and for every position
/// completing a block of idx_block tokens computes:
///   pooled[b] = IMRoPE(RMSNorm(mean(raw[4b..4b+3]), w_k_norm, eps), first_member_pos).
/// When `at` is non-null, reads {pos, turn} from device `at` (CUDA Graph capturable).
/// When `block_axes` is non-null (image prompts), uses block_axes[t*3 + axis] for token t completing a block.
void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at = nullptr, const int32_t* block_axes = nullptr);

/// Multi-sequence variant of q4_idx_store_pool for Engine::step() (up to 32 rows across sequences).
struct Q4IdxSeqs {
    static constexpr int kMax = 32;
    float* raw_ring[kMax] = {};
    float* pool[kMax] = {};
};
void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream);

/// Scores complete pooled blocks b in [0, max_blocks) for `rows` queries idx_q [rows, idx_heads, idx_dim]:
///   score[t, b] = (b < (p+1)/idx_block) ? (1/sqrt(idx_dim)) * sum_h relu(dot(idx_q[t, h], idx_pool[b])) : -inf.
void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Exact radix top-k selection of top_blocks complete blocks (ascending block index tie-breaking, emitted in
/// ascending order) + incomplete tail positions (p+1)%idx_block -> sel_ids [rows, sel_cap] and sel_count [rows].
/// When (p+1)/idx_block <= top_blocks, emits 0..p directly.
/// Optional preallocated zero-initialized workspace `ws` (size q4_qsa_topk_ws_bytes(max_rows)) enables
/// multi-CTA parallel top-k for rows <= 8 (Shale v0.3.5, STRATA_QSA_INDEX_OPT=1).
size_t q4_qsa_topk_ws_bytes(int max_rows);
void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                 const long long* at = nullptr, void* ws = nullptr);

/// Sparse GQA attention over sel_ids [rows, sel_cap] (sel_count [rows] valid cells per token).
/// Supports FP16 caches (keys/vals) or Q8_0 caches (kq8/vq8 with codes != nullptr; also used by Q4_0 via Q8 unpack).
/// Uses split-K chunked decode + merge when rows <= 16 and part_buf fits, else single-pass batched online softmax.
/// `ring` > 0 indexes cache rows modulo `ring`; when kq8.h_codes/vq8.h_codes are set with power-of-2 `ring`,
/// performs hybrid hot-ring (VRAM) + cold-host (UVA) reads using `pos`/`at`/`hot_margin` without host sync.
void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                   int64_t pos = 0, const long long* at = nullptr, int hot_margin = 16,
                   void* q8_out = nullptr, const float* gate_qg = nullptr, bool* q8_fused_done = nullptr,
                   bool is_rk4v4 = false);
/// P3 QSA-PA: q8_0 -> per-kvh contiguous FP16 pool dequant (cells [0,ncells)) and steps scatter.
void q4_qsa_pa_dequant(const int8_t* codes, const uint16_t* scales, uint16_t* pool, int n_kv, int dim, int ncells, void* stream);
void q4_qsa_pa_steps(const int32_t* counts, int32_t* steps, int n, void* stream);
/// For tests: false makes q4_qsa_attend() take the general batch kernel for eight query heads a KV head too, the
/// code the eight-head instance stands in for, so the two can be compared bit for bit (default true).
void q4_qsa_attend_g8(bool on);
void q4_qsa_score_tiled(bool on);   // the tiled prompt kernel (default) or the warp-per-block one, for tests

// ---- 4. MTP (blk.40) Input Fusion ----

/// Builds eh_proj input [rows * hc, 2 * n_embd] from token embeddings e [rows, n_embd] and trunk residual
/// h [rows, hc * n_embd]: row (t * hc + c) = [rms_norm(e[t], w_enorm) | rms_norm(h[t, c], w_hnorm[c])].
void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream);

/// Splits a row-major [rows, na + nb] matrix into contiguous [rows, na] (out_a) and [rows, nb] (out_b).
void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream);

// ---- 5. Fused GDN Decode (conv4+SiLU+L2+gates, register state update, strided sigmoid output+Q8_1) ----

/// Shale v0.5 D3: GDN zero-snapshot ping-pong + lightweight replay switch (env STRATA_GDN_V05, default 1 on sm_75, 0 = off).
bool q4_gdn_v05_enabled();

/// Shale v0.5 D4: host-GPU bubble & graph overhead control mask (env STRATA_D4_V05, default 15 on CUDA, 0 = off).
/// bit0(1): single-graph indirect GDN ping-pong bank swap (reclaims ~150 MiB VRAM + 28 ms capture)
/// bit1(2): 1x embed float4 broadcast + fused at_ copy + zero-memcpy gpu_sample tail
/// bit2(4): first-layer-first whole graph split (hides PLE lookup + 39-layer GraphLaunch behind Layer 0)
/// bit3(8): cudaDeviceScheduleSpin low-latency sync when cpu_share == 0
int q4_d4_v05_mask();

/// Shale v0.5 D4-1: stream-ordered 1-int device write (0-spill, compute-engine safe).
void q4_set_i32(int* dst, int val, void* stream);

/// Shale v0.5 D4-1: Single-graph indirect ping-pong fused GDN decode (reads bank from *d_bank).
void q4_gdn_decode_fused_pp_ind(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                float* past, float* qkv_log, float* alpha_log, float* beta_log,
                                const float* dt, const float* a, float* s_bank0, float* s_bank1,
                                const int* d_bank, bool windowed_swap,
                                const float* o_norm, float* out, void* out_xq, int s_dim, int v_heads,
                                int k_heads, int rows, float eps, void* stream, float* snap_past,
                                size_t past_stride, unsigned snaps_past);

/// Shale v0.5 D3: Zero-snapshot ping-pong fused GDN decode (reads s_in, writes s_out, zero state snapshots).
void q4_gdn_decode_fused_pp(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            float* past, float* qkv_log, float* alpha_log, float* beta_log,
                            const float* dt, const float* a, const float* s_in, float* s_out,
                            const float* o_norm, float* out, void* out_xq, int s_dim, int v_heads,
                            int k_heads, int rows, float eps, void* stream, float* snap_past,
                            size_t past_stride, unsigned snaps_past);

/// Shale v0.5 D3: Single-launch all-layer 0-ULP GDN state replay for partial speculative acceptance (1 <= n_replay < win).
void q4_gdn_replay_all_layers(const float* qkv_log, const float* alpha_log, const float* beta_log,
                              float* const* s_ptrs, int n_gdn, int max_win, int s_dim, int v_heads,
                              int k_heads, int n_replay, void* stream);

/// Shale v0.5 D3: Single-launch vectorized restore of tiny conv states (ple_hist + 30x B.past) from small_snap.
void q4_restore_small_snap(float* const* dst_ptrs, const float* src_snap,
                           size_t ple_n, size_t past_n, int n_gdn, void* stream);

/// Shale v0.5 D3: Single-launch vectorized copy of all GDN state matrices between ping-pong banks.
void q4_gdn_copy_bank(float* const* dst_ptrs, float* const* src_ptrs,
                      int n_gdn, size_t s_n, void* stream);

/// Fused Qwen4 GDN decode path for merged qkv_gate [rows, conv_dim + d_inner] and beta_alpha [rows, 2 * v_heads]:
/// replaces 2x q4_split_2d + conv4_silu + gdn_norm + gdn_gates + gdn_state + gdn_out + Q8_1 quant (8 launches -> 3).
/// When out_xq != nullptr (requires d_inner % 32 == 0), writes Q8_1 blocks of `out` into out_xq for B.wo.
void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, float* snap_past = nullptr, float* snap_state = nullptr,
                         size_t stride = 0, unsigned snaps = 0);

#if defined(STRATA_GPU_METAL)
/// Fused shared-expert scalar gate + in-place scale: for each row t in [0, rows), computes
/// s = sigmoid(dot(w_gate, xn[t])) and scales fo[t, :] *= s in one launch.
void q4_shexp_gate_mul(const float* w_gate, const float* xn, float* fo, int n_embd, int rows, void* stream);

/// Fused GR up-projection + sigmoid gate + hc-stream mean + optional Q8_1 quantization on Metal:
/// replaces lin(w_up, gr_lo, gr_gate, rows, q_up) + q4_gr_gate_mean_quant(gr_xn, gr_gate, out, out_xq, ...).
/// Supported for hc == 4, hc_lr == 256, rows in 1..8, n_embd % 32 == 0, w_type in {Q6_K (14), Q8_0 (8), Q4_K (12)}.
/// Returns true if launched, false to fall back to separate lin + q4_gr_gate_mean_quant.
bool q4_gr_up_gate_mean_quant(const void* w_up, int w_type, const void* lo_q8, const float* gr_xn,
                              float* out, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream);
#else
// ---- 6. CUDA/HIP Fused MoE & GR Acceleration Kernels ----

/// Fused SwiGLU clamp + Q8_1 quantization directly into q8 (separate gate [rows, n] and up [rows, n]; n % 32 == 0).
/// Bitwise identical to swiglu_clamp(gate, up, h, rows * n, limit) followed by native_quantize_q8_1(h, q8, rows * n, 1).
void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream);

/// Fused GR down(+inject) GEMV + split + SiLU(/hc) + optional Q8_1 quantization of lo (rows in 1..8).
/// Supports Q8_0 (type=8), Q6_K (type=14, hc_dim % 256 == 0), and BF16 (type=30, hc_dim % 8 == 0).
/// Returns false (nothing launched) if the weight type or geometry is outside the fused fast path.
/// When lo_xq != nullptr, q8_cnt must point to >= (hc_lr / 32) zero-initialized uint32 counters (self-resetting).
bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream,
                           float* part_scratch = nullptr, bool w_soa = false);

/// Fused GR up GEMV + sigmoid gate + stream mean + optional Q8_1 quantization of mixed (rows in 1..8).
/// Eliminates the [rows, hc * n_embd] gr_gate_ DRAM round-trip and separate gate_mean launch.
/// Uses 4 columns per block (n_embd / 4 blocks) to saturate high-SM GPUs (RTX 4090/5090).
/// Supports Q6_K (type=14, hc_lr % 256 == 0), Q8_0 (type=8, hc_lr % 32 == 0), and BF16 (type=30, hc_lr % 8 == 0).
/// When mixed_xq != nullptr, q8_cnt must point to >= (n_embd / 32) zero-initialized uint32 counters (self-resetting).
/// Returns false (nothing launched) if the weight type or geometry is outside the fused fast path.
bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int n_embd, int hc, int hc_lr, int rows, void* stream, bool w_soa = false);

/// Fused MoE combine + GR tail write + optional DFlash2 HC mean tap:
///   1) fo_i = fo[t, i] * sigmoid(sg[t]) + sum_k (w[t,k] * down_scale[ids[t,k]]) * d[t,k,i]
///   2) r[t, c, i] = fmaf(fo_i, 2 * sigmoid(inject[t, c] / hc), r[t, c, i])  for c = 0..hc-1
///   3) if tap_out != nullptr: tap_out[t * tap_stride + i] = mean_c r[t, c, i]
/// Bit-for-bit identical to mul_sigmoid + expert_weights + moe_sum + q4_gr_write (+ tap_hc_mean).
void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream);

/// Shale v0.5 D2: control mask for GR/SharedExp kernel fusion (env STRATA_GR_V05, default 15 = all on, 0 = off).
/// bit0(1): fused single-kernel Q8_0 SoA TC GR Down (eliminates gr_down_tc_epilogue + covers M=1..8)
/// bit1(2): fused deferred MoE persistent GR write + next-layer GR RMSNorm+Q8_1
/// bit2(4): multi-CTA float4 vectorized GR gate_mean + Q8_1 (fixes grid=1 bottleneck in MTP/Q4_K GR)
/// bit3(8): fused SharedExp Q8_0 SoA gate+up+SwiGLU+Q8_1 (eliminates standalone swiglu_clamp_q8_1)
int q4_gr_v05_mask();

/// Shale v0.5 D6-B: control mask for under-saturated sm_75 decode kernels (env STRATA_D6B_V05, default 7, 0 = off).
/// bit0(1): fused K+V warp-per-block store_q8_uva_ring_kv
/// bit1(2): high-occupancy Split-KV for fdec_int8tc (multi_dense & 1tile)
/// bit2(4): fused fdec_int8tc_reduce + sigmoid gate + Q8_1 quantization
int q4_d6b_v05_mask();

/// Shale v0.5 D2-2: fused persistent MoE finalize + shared expert gate + GR write + next-layer GR RMSNorm (+ Q8_1).
void q4_moe_persistent_gr_write_norm_quant(float* r, const float* fo, const float* sg, const void* moe_acc,
                                           const float* prev_inject, const float* w_norm, float* xn, void* xq,
                                           int n_embd, int hc, int rows, float eps, bool det_int32, void* stream);

/// Shale v0.5 D2-4: fused SharedExp Dual-Plane Q8_0 SoA gate+up GEMV + SwiGLU clamp + Q8_1 quantization.
bool q4_shexp_q8_soa_swiglu_q8_1(const void* w_gate_soa, const void* w_up_soa, const void* x_q8_1,
                                 float* h_scratch, void* out_q8_1, unsigned* q8_cnt,
                                 int n_in, int n_out, int rows, float limit, void* stream);

/// Shale v0.3: fused persistent MoE reduction finalize (DET_INT32 * 2^-20 or FP32) + shared expert gate + GR tail write.
/// Eliminates the standalone DET_INT32 finalize launch and cuts MoE read traffic by 8x vs q4_moe_combine_gr_write!
void q4_moe_persistent_gr_write(float* r, const float* fo, const float* sg, const void* moe_acc,
                                const float* inject, float* tap_out, int64_t tap_stride,
                                int n_embd, int hc, int rows, bool det_int32, void* stream);

/// Fused attention output gate (att * sigmoid(qg + head_dim)) + Q8_1 quantization directly into q8 for B.wo.
/// Bitwise identical to mul_sigmoid(att, qg + head_dim, head_dim, rows * n_head, 2 * head_dim, false) followed by
/// native_quantize_q8_1(att, q8, n_head * head_dim, rows).
void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream);

/// Fused prompt-path attention output gate (att * sigmoid(qg + head_dim)) + 0-ULP planar i8m quantization (128-bit float4).
/// Bitwise identical to mul_sigmoid + i8m_quantize4_kernel; optionally skips writing unused FP32 att when write_att == false.
void q4_mul_sigmoid_i8m(float* att, const float* qg, void* out_i8m, int head_dim, int n_head, int rows,
                        bool write_att, void* stream);

/// M10 bit2: Fused prompt-path attention output gate + FP16 output directly into xh_f16 buffer (128-bit float4).
void q4_mul_sigmoid_f16(float* att, const float* qg, void* out_f16, int head_dim, int n_head, int rows,
                        bool write_att, void* stream);

/// Shale v0.6 / v0.7 512K-1M long-context prefill & decode control mask (env STRATA_PF_512K_V06, default 15 on CUDA, 0 = off).
/// bit0(1): 2048-batch QSA full-wave launch + coalesced cold-block UVA dedup/staging into shared VRAM pool.
/// bit1(2): FP16 B.idx_pool storage (256 B/block; active when bit2=0).
/// bit2(4): Split-Plane INT8 B.idx_pool storage (128 B int8 + 2 B fp16 scale = 130 B/block; saves 315 MiB vs FP16 @ 1M).
/// bit3(8): Non-negative FP16 score_ (uint16_t; doubles 1M q_chunk 64->128 for T_MULT=4 & halves score bandwidth).
int q4_pf_512k_v06_mask();

/// Shale v0.6 512K bit1: FP16 variants of QSA indexer pool store & score (0-ULP on sm_75 FP16-TC prefill).
struct Q4IdxSeqsF16 {
    static constexpr int kMax = Q4IdxSeqs::kMax;
    float* raw_ring[kMax] = {};
    uint16_t* pool[kMax] = {};
};
void q4_idx_store_pool_f16(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, uint16_t* idx_pool_f16,
                           int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                           int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                           const long long* at = nullptr, const int32_t* block_axes = nullptr);
void q4_idx_store_pool_seqs_f16(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqsF16& seqs,
                                const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                                int sections, int rows, float eps, void* stream);
void q4_qsa_score_f16(const float* idx_q, const uint16_t* idx_pool_f16, float* score, int score_stride,
                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Wave C1 bit2(4): Split-Plane INT8 QSA indexer pool store & score (128 B int8 + 2 B fp16 scale per block).
struct Q4IdxSeqsI8 {
    static constexpr int kMax = Q4IdxSeqs::kMax;
    float* raw_ring[kMax] = {};
    int8_t* pool_q[kMax] = {};
    uint16_t* pool_s[kMax] = {};
};
void q4_idx_store_pool_i8(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring,
                          int8_t* idx_pool_q, uint16_t* idx_pool_s,
                          int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                          int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                          const long long* at = nullptr, const int32_t* block_axes = nullptr);
void q4_idx_store_pool_seqs_i8(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqsI8& seqs,
                               const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                               int sections, int rows, float eps, void* stream);
void q4_qsa_score_i8(const float* idx_q, const int8_t* idx_pool_q, const uint16_t* idx_pool_s,
                     float* score, int score_stride,
                     int max_blocks, int idx_heads, int idx_dim, int idx_block,
                     int64_t pos, int rows, void* stream, const long long* at = nullptr);
void q4_idx_quant_q_i8(const float* idx_q, int8_t* q_i8, float* q_scale,
                       int idx_heads, int idx_dim, int rows, void* stream);
void q4_qsa_score_i8_preq(const int8_t* q_i8, const float* q_scale,
                          const int8_t* idx_pool_q, const uint16_t* idx_pool_s,
                          float* score, int score_stride,
                          int max_blocks, int idx_heads, int idx_dim, int idx_block,
                          int64_t pos, int rows, void* stream, const long long* at = nullptr);
void q4_qsa_score_i8_preq_f16out(const int8_t* q_i8, const float* q_scale,
                                 const int8_t* idx_pool_q, const uint16_t* idx_pool_s,
                                 uint16_t* score, int score_stride,
                                 int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                 int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Wave C1 bit3(8): Non-negative FP16 score_ output variants (0x0000..0x7BFF valid, 0xFFFF masked) + 16-bit exact Top-K.
void q4_qsa_score_f16out(const float* idx_q, const float* idx_pool, uint16_t* score, int score_stride,
                         int max_blocks, int idx_heads, int idx_dim, int idx_block,
                         int64_t pos, int rows, void* stream, const long long* at = nullptr);
void q4_qsa_score_f16_f16out(const float* idx_q, const uint16_t* idx_pool_f16, uint16_t* score, int score_stride,
                             int max_blocks, int idx_heads, int idx_dim, int idx_block,
                             int64_t pos, int rows, void* stream, const long long* at = nullptr);
void q4_qsa_score_i8_f16out(const float* idx_q, const int8_t* idx_pool_q, const uint16_t* idx_pool_s,
                            uint16_t* score, int score_stride,
                            int max_blocks, int idx_heads, int idx_dim, int idx_block,
                            int64_t pos, int rows, void* stream, const long long* at = nullptr);
void q4_qsa_topk_f16(const uint16_t* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                     int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                     const long long* at = nullptr, void* ws = nullptr);

/// Shale v0.6 512K: Mark active cold blocks [0, hot_lo) across `rows` tokens, compute exclusive block prefix sum
/// into `blk_map`, compact unique block indices into `blk_list[0..min(U, cap_blocks))`, and write total U to `*d_total_u`.
void q4_qsa_cold_dedup(const int32_t* sel_ids, const int32_t* sel_count, int sel_cap, int rows,
                       int hot_lo, int idx_block,
                       int32_t* blk_map, int32_t* blk_list, int cap_blocks,
                       int32_t* cta_sums, int32_t* d_total_u, void* stream);

/// Shale v0.6 512K: Coalesced PCIe burst gather of `n_blocks` unique cold Q8_0 / rk4v4 KV blocks into shared VRAM stage
/// and strictly order-preserving in-place remap of cold cell IDs (< hot_lo) in `sel_ids`.
/// When `v_kv_stride` / `v_sc_stride` are 0, V reuses `kv_stride` / `sc_stride` (Q8_0); pass independent strides for rk4v4.
void q4_qsa_cold_gather_remap(int32_t* sel_ids, const int32_t* sel_count, int sel_cap, int rows,
                              int hot_lo, int idx_block,
                              const int32_t* blk_map, const int32_t* blk_list, int n_blocks,
                              const int8_t* h_kc, const uint16_t* h_ks, const int8_t* h_vc, const uint16_t* h_vs,
                              int8_t* dst_kc, uint16_t* dst_ks, int8_t* dst_vc, uint16_t* dst_vs,
                              int kv_stride, int sc_stride, void* stream,
                              int v_kv_stride = 0, int v_sc_stride = 0);

/// Shale v0.6 512K long-context decode control mask (env STRATA_DEC_512K_V06, default 3 on CUDA, 0 = off).
/// bit0(1): 0-extra-VRAM per-layer GPU cross-step cold-block cache (CUDA-Graph safe, 0-ULP).
/// bit1(2): 15-bit focused-range QSA Top-K p12 binning + vectorized fallback (eliminates 512K cand_cnt overflow).
int q4_dec_512k_v06_mask();

/// Shale v0.6 512K Decode: Returns maximum ways supported by q4_qsa_dec_cache_lookup_kernel on the active device
/// (16 on sm_75+ with 64 KiB dynamic SMEM, 8 fallback). Configures dynamic SMEM attribute outside graph capture.
int q4_qsa_dec_cache_max_ways();

/// Shale v0.6 512K Decode: GPU-resident set-associative cold-block lookup, miss fill (coalesced PCIe burst),
/// and in-place 0x40000000-flagged remap of `sel_ids`. Fixed-grid, zero CPU sync, 100% CUDA Graph capturable.
/// When `v_kv_stride` / `v_sc_stride` are 0, V reuses `kv_stride` / `sc_stride` (Q8_0); pass independent strides for rk4v4.
void q4_qsa_dec_cache_lookup_fill(int32_t* sel_ids, const int32_t* sel_count, int sel_cap, int rows,
                                  int top_blocks, int idx_block,
                                  int64_t pos, const long long* at, int hot_margin, int ring,
                                  int32_t* dec_tags, uint32_t* dec_rr, int n_sets, int ways, int layer_slot_base,
                                  int32_t* miss_blk, int32_t* miss_slot, int miss_cap, int32_t* d_n_miss,
                                  const int8_t* h_kc, const uint16_t* h_ks, const int8_t* h_vc, const uint16_t* h_vs,
                                  int8_t* dst_kc, uint16_t* dst_ks, int8_t* dst_vc, uint16_t* dst_vs,
                                  int kv_stride, int sc_stride, void* stream,
                                  int v_kv_stride = 0, int v_sc_stride = 0);
#endif

}  // namespace strata::poly
