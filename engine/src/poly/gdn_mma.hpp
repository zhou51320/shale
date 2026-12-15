// Opt-in CUDA GDN prefill; the stock gdn_step API and snapshot path stay unchanged.
#pragma once
#include "strata/kernels/gdn_mma.hpp"
namespace strata::poly {
using kernels::gdn_mma_available;
// False with inputs untouched when the shape, device or snapshot contract is unsupported.
bool gdn_mma_step(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* state,
                  const float* z, const float* norm, float* out, int dim, int heads, int key_heads, int rows,
                  float norm_eps, void* stream, bool snapshots = false);
bool gdn_mma_step_sigmoid(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* state,
                          const float* z, const float* norm, float* out, int dim, int heads, int key_heads, int rows,
                          float norm_eps, void* stream, bool snapshots = false, void* out_i8m = nullptr,
                          bool write_fp32_out = true, int z_row_stride = 0,
                          const float* conv_x = nullptr, float* conv_state = nullptr,
                          const float* conv_w = nullptr, int conv_in_stride = 0, void* out_f16 = nullptr,
                          bool qkv_gate_is_f16 = false, bool out_v4_f16 = false, bool qkv_out_f16 = false);
}
