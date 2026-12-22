// src/poly/fattn_q8_sm75.hpp - Shale v0.3 Architecture 4B:
//   sm_75 (Turing) Native mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 Fused Q8_0 FlashAttention
//   - Direct HBM Split-SoA Q8_0 reads (zero FP16 KV temporary buffer, zero O(N^2) score buffer)
//   - Load-time zero-I2F unpack (0x6400 magic bias + XOR 0x80808080 + PRMT + HADD2 + hoisted HMUL2)
//   - Generic over head_dim in {64, 128, 256}, gqa_ratio in {1, 2, 4, 8}, custom Kvq8::rs/ss & ring
//   - Dual-mode: Dense causal/whole multi-chunk prefill + QSA sparse block-indexed prefill (rows > 16)
//   - Guarded by STRATA_FATTN_Q8_SM75=1 (default ON on sm_75; set 0 for exact fallback)
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Runtime switch: true by default unless STRATA_FATTN_Q8_SM75=0.
bool fattn_q8_sm75_enabled();

/// True when the active CUDA device is Turing sm_75 (cc 7.5) and STRATA_FATTN_Q8_SM75 != 0.
bool fattn_q8_sm75_available();

/// Dense Q8_0 FlashAttention for dim in {64, 128, 256}, gqa_ratio in {1, 2, 4, 8}.
/// Evaluates `n` query rows starting at logical cache position `pos` against keys [0, pos + n)
/// (or full [0, pos + n) non-causal when `whole == true`), supporting `ring` wrap-around and
/// optional natural-log `ml_out` (for streamed piece merging).
/// Returns false (without launching any kernel) if geometry or env does not qualify.
bool fattn_q8_dense_sm75(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                         float* out, int dim, int n_head, int kv_heads, float scale,
                         void* stream, bool whole = false, float* ml_out = nullptr, int ring = 0);

/// QSA Sparse Q8_0 FlashAttention for rows > 16, dim in {64, 128, 256}, gqa_ratio in {1..8}.
/// Consumes per-token selected cell indices `sel_ids[qi * sel_cap + 0..sel_count[qi]-1]`.
/// When kq8.h_codes/vq8.h_codes are set with a power-of-2 `ring`, reads hot rows (>= hot_lo) from VRAM ring
/// and cold rows (< hot_lo) directly via coalesced 128-bit UVA loads from pinned host RAM.
/// Returns false (without launching any kernel) if geometry or env does not qualify.
bool fattn_q8_qsa_sm75(const float* q, Kvq8 kq8, Kvq8 vq8,
                       const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                       float* out, int dim, int n_head, int kv_heads, int rows, float scale,
                       int ring, void* stream,
                       int64_t pos = 0, const long long* at = nullptr, int hot_margin = 16,
                       float* scratch_buf = nullptr, size_t scratch_floats = 0);

/// Shale v0.8 Dense `rk4v4` 4-bit KV FlashAttention for dim == 256, gqa_ratio in {1, 2, 4, 8}.
/// Expects `q` already transformed by `q_fwht256_inplace`. Allows independent K (G64) and V (G32) scale strides.
bool fattn_rk4v4_dense_sm75(const float* q, Kvq8 kq, Kvq8 vq, int64_t pos, int n,
                            float* out, int dim, int n_head, int kv_heads, float scale,
                            void* stream, bool whole = false, float* ml_out = nullptr, int ring = 0);

/// Shale v0.8 QSA Sparse `rk4v4` 4-bit KV FlashAttention for rows > 16, dim == 256, gqa_ratio in {1..8}.
/// Supports block-union (M14 dual-KV SMEM + general union) and fallback sparse QSA with hybrid UVA.
bool fattn_rk4v4_qsa_sm75(const float* q, Kvq8 kq, Kvq8 vq,
                          const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                          float* out, int dim, int n_head, int kv_heads, int rows, float scale,
                          int ring, void* stream,
                          int64_t pos = 0, const long long* at = nullptr, int hot_margin = 16,
                          float* scratch_buf = nullptr, size_t scratch_floats = 0);

}  // namespace strata::poly
