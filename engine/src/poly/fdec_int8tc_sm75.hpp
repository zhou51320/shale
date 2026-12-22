// src/poly/fdec_int8tc_sm75.hpp - Shale v0.3 Architecture 4:
//   sm_75 (Turing) Native mma.sync.aligned.m8n8k16.{s8,u8}.s8.s32 + ldmatrix Q8_0 Flash-Decode
//   - Generic over head_dim in {64, 128, 256}, gqa_ratio in {1, 2, 4, 8}, M in {1..8} (dense) / {1..16} (QSA sparse)
//   - Zero extra VRAM (reuses fixed-address score_ scratch <= 8 MiB, Whole-Trunk CUDA Graph compatible)
//   - Guarded by STRATA_FDEC_INT8TC=1 (default ON on sm_75; set 0 for exact fallback to attend() / q4_qsa_attend())
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Runtime switch: true by default on sm_75 unless STRATA_FDEC_INT8TC=0.
bool fdec_int8tc_enabled();

/// True when the active CUDA device is Turing sm_75 (cc 7.5) and STRATA_FDEC_INT8TC != 0.
bool fdec_int8tc_available();

/// Dense Q8_0 Flash-Decode for M in {1..8}, dim in {64, 128, 256}, gqa_ratio in {1, 2, 4, 8}.
/// Supports dynamic device position `at` (Whole-Trunk CUDA Graph), `whole` (non-causal piece),
/// optional `ring` wrap-around, and optional `ml_out` (for streamed piece merging).
/// Returns false (without launching any kernel) if geometry/scratch/env does not qualify.
bool fdec_q8_int8tc_sm75(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                         const long long* at, int room, float* out,
                         int dim, int n_head, int kv_heads, float scale,
                         float* scratch, size_t scratch_floats, void* stream,
                         bool whole = false, float* ml_out = nullptr, int ring = 0,
                         void* q8_out = nullptr, const float* gate_qg = nullptr,
                         int window = 0);

/// QSA Sparse Q8_0 Flash-Decode for rows in {1..16}, dim in {64, 128, 256}, gqa_ratio in {1, 2, 4, 8}.
/// Reads per-token selected cell list `sel_ids[qi * sel_cap + 0..sel_count[qi]-1]` directly on-device
/// (Whole-Trunk CUDA Graph compatible, zero host sync).
/// When kq8.h_codes/vq8.h_codes are set with a power-of-2 `ring`, reads hot rows (>= hot_lo) from VRAM ring
/// and cold rows (< hot_lo) directly via coalesced 128-bit UVA loads from pinned host RAM.
/// Returns false (without launching any kernel) if geometry/scratch/env does not qualify.
bool fdec_qsa_q8_int8tc_sm75(const float* q, Kvq8 kq8, Kvq8 vq8,
                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                             float* out, float* scratch, size_t scratch_floats,
                             int dim, int n_head, int kv_heads, int rows, float scale,
                             int ring, void* stream,
                             int64_t pos = 0, const long long* at = nullptr, int hot_margin = 16,
                             void* q8_out = nullptr, const float* gate_qg = nullptr);

/// Shale v0.8 Dense `rk4v4` 4-bit KV Flash-Decode for any n >= 1, dim == 256, gqa_ratio in {1, 2, 4, 8}.
/// Expects `q` already transformed by `q_fwht256_inplace`. Allows independent K (G64) and V (G32) scale strides.
bool fdec_rk4v4_int8tc_sm75(const float* q, Kvq8 kq, Kvq8 vq, int64_t pos, int n,
                            const long long* at, int room, float* out,
                            int dim, int n_head, int kv_heads, float scale,
                            float* scratch, size_t scratch_floats, void* stream,
                            bool whole = false, float* ml_out = nullptr, int ring = 0,
                            void* q8_out = nullptr, const float* gate_qg = nullptr,
                            int window = 0);

/// Shale v0.8 QSA Sparse `rk4v4` 4-bit KV Flash-Decode for rows in {1..16}, dim == 256, gqa_ratio in {1, 2, 4, 8}.
/// Supports hybrid hot-ring (VRAM) + cold-host (UVA) + GPU cold-block cache (`c_codes`/`c_scales`).
bool fdec_qsa_rk4v4_int8tc_sm75(const float* q, Kvq8 kq, Kvq8 vq,
                                const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                float* out, float* scratch, size_t scratch_floats,
                                int dim, int n_head, int kv_heads, int rows, float scale,
                                int ring, void* stream,
                                int64_t pos = 0, const long long* at = nullptr, int hot_margin = 16,
                                void* q8_out = nullptr, const float* gate_qg = nullptr);

}  // namespace strata::poly
