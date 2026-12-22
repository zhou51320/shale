// src/kernels/cuda/iq3_soa_moe.cu - Shale v0.3 Architecture 1+2:
//   1. GPU streaming Tile-Local Slice-First True SoA repack (0 B padding) for IQ3_S (21) & IQ3_XXS (18)
//   2. S=8 LPT Slice-Fused Persistent MoE Megakernel (<21,21>, <18,21>, <21,18>, <18,18>) with FP32 & 100% deterministic DET_INT32
//   3. Unfused SoA MmvqIds & MmvqSlots fallback kernels (for STRATA_MOE_PERSISTENT=0, mixed-family layers, and prompt tails)
// All kernels strictly satisfy STACK == 0 && LOCAL == 0 and SMEM <= 32 KiB on sm_75.
#include "strata/kernels/iq3_soa_moe.hpp"

#define STRATA_Q81_FASTMATH_DIV
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>

namespace strata::kernels {

bool iq3_soa_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_IQ3_SOA");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool iq2_soa_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_IQ2_SOA");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool kq_soa_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_KQ_SOA");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool moe_persistent_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MOE_PERSISTENT");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool moe_det_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MOE_DET");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

namespace {

constexpr int kDModel  = 2048;
constexpr int kDFf     = 512;
constexpr int kDownOut = 2048;
constexpr int kNbGU    = kDModel / 256;  // 8
constexpr int kNbDown  = kDFf / 256;     // 2

struct alignas(4) Q81Blk {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Blk) == 36);

// ============================================================================
// Device Helpers: Zero-Branch SWAR & DP4A for IQ3_S (21) and IQ3_XXS (18)
// ============================================================================
__device__ __forceinline__ int soa_dp4a(int a, int b, int c) { return STRATA_DP4A(a, b, c); }

__device__ __forceinline__ uint32_t bfe_u32(uint32_t val, uint32_t pos, uint32_t len) {
#if !defined(__HIPCC__)
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(val), "r"(pos), "r"(len));
    return out;
#else
    return (val >> pos) & ((1u << len) - 1u);
#endif
}

// Branchless SWAR sign negation for 4 non-zero uint8 magnitudes packed in grid4.
// Both iq3s_grid[512] (bytes in {1,3,5,7,9,11,13,15}) and iq3xxs_grid[256] (bytes in {4..62}) contain
// ZERO 0x00 bytes, guaranteeing (grid4 ^ mask) + s_exp has strictly zero inter-byte carry!
__device__ __forceinline__ int swar_sign4(uint32_t grid4, uint32_t nib) {
    const uint32_t s_exp = (nib * 0x00204081u) & 0x01010101u;
    const uint32_t mask  = s_exp * 0xFFu;
    return (int) ((grid4 ^ mask) + s_exp);
}

// Zero-carry SWAR sign negation for IQ2 grids (iq2xxs_grid, iq2xs_grid, iq2s_grid CONTAIN 0x00 bytes!).
// Using __vsub4(grid4 ^ mask, mask) gives exact two's-complement negation per byte with zero inter-byte carry even for 0x00.
__device__ __forceinline__ int swar_sign4_vsub(uint32_t grid4, uint32_t nib) {
    const uint32_t s_exp = (nib * 0x00204081u) & 0x01010101u;
    const uint32_t mask  = s_exp * 0xFFu;
    return (int) __vsub4(grid4 ^ mask, mask);
}

// Pure-ALU parity expansion of ksigns_iq2xs[idx7] (exact for all 0..127: bit 7 = popc(idx7) & 1).
// Returns 8 sign bits: low nibble for first 4 weights, high nibble for second 4 weights.
__device__ __forceinline__ uint32_t iq3xxs_signs8(uint32_t idx7) {
    return idx7 | ((uint32_t) (__popc(idx7) & 1) << 7);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int subblock_sum32_q8(const int (&xv)[8]) {
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = soa_dp4a(0x01010101, xv[j], s);
    return s;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float swiglu_clamp_val(float g, float u, float limit) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    return (g / (1.0f + expf(-g))) * u;
}

// ---- IQ3_S (T=21) subblock dots ----
__device__ __forceinline__ int subblock_dp4a_iq3s_m1(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t sgn32, uint32_t qh8,
    const uint32_t* __restrict__ s_grid, const int (&xv)[8]) {
    int s = 0;
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh, uint32_t qsh) {
        const uint32_t g0 = s_grid[(qw & 0xFFu)        | ((qh8 << qsh)       & 0x100u)];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)  | ((qh8 << (qsh - 1)) & 0x100u)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)  | ((qh8 << (qsh - 2)) & 0x100u)];
        const uint32_t g3 = s_grid[(qw >> 24)          | ((qh8 << (qsh - 3)) & 0x100u)];
        s = soa_dp4a(swar_sign4(g0, bfe_u32(sgn32, sh +  0, 4)), xv[base_j + 0], s);
        s = soa_dp4a(swar_sign4(g1, bfe_u32(sgn32, sh +  4, 4)), xv[base_j + 1], s);
        s = soa_dp4a(swar_sign4(g2, bfe_u32(sgn32, sh +  8, 4)), xv[base_j + 2], s);
        s = soa_dp4a(swar_sign4(g3, bfe_u32(sgn32, sh + 12, 4)), xv[base_j + 3], s);
    };
    step4(qs_lo, 0,  0, 8);
    step4(qs_hi, 4, 16, 4);
    return s;
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq3s_gu_smem(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t sgn32, uint32_t qh8,
    const uint32_t* __restrict__ s_grid, const int* __restrict__ s_xq, int lane, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh, uint32_t qsh) {
        const uint32_t g0 = s_grid[(qw & 0xFFu)        | ((qh8 << qsh)       & 0x100u)];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)  | ((qh8 << (qsh - 1)) & 0x100u)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)  | ((qh8 << (qsh - 2)) & 0x100u)];
        const uint32_t g3 = s_grid[(qw >> 24)          | ((qh8 << (qsh - 3)) & 0x100u)];
        const int w0 = swar_sign4(g0, bfe_u32(sgn32, sh +  0, 4));
        const int w1 = swar_sign4(g1, bfe_u32(sgn32, sh +  4, 4));
        const int w2 = swar_sign4(g2, bfe_u32(sgn32, sh +  8, 4));
        const int w3 = swar_sign4(g3, bfe_u32(sgn32, sh + 12, 4));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            sumi[t] = soa_dp4a(w0, base[(base_j + 0) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w1, base[(base_j + 1) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w2, base[(base_j + 2) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w3, base[(base_j + 3) * 32], sumi[t]);
        }
    };
    step4(qs_lo, 0,  0, 8);
    step4(qs_hi, 4, 16, 4);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq3s_u4(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t sgn32, uint32_t qh8,
    const uint32_t* __restrict__ s_grid, const int4* __restrict__ s_xq4,
    int sb_idx, int sb_stride_u4, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int u4_off, uint32_t sh, uint32_t qsh) {
        const uint32_t g0 = s_grid[(qw & 0xFFu)        | ((qh8 << qsh)       & 0x100u)];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)  | ((qh8 << (qsh - 1)) & 0x100u)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)  | ((qh8 << (qsh - 2)) & 0x100u)];
        const uint32_t g3 = s_grid[(qw >> 24)          | ((qh8 << (qsh - 3)) & 0x100u)];
        const int w0 = swar_sign4(g0, bfe_u32(sgn32, sh +  0, 4));
        const int w1 = swar_sign4(g1, bfe_u32(sgn32, sh +  4, 4));
        const int w2 = swar_sign4(g2, bfe_u32(sgn32, sh +  8, 4));
        const int w3 = swar_sign4(g3, bfe_u32(sgn32, sh + 12, 4));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            sumi[t] = soa_dp4a(w0, xv.x, sumi[t]);
            sumi[t] = soa_dp4a(w1, xv.y, sumi[t]);
            sumi[t] = soa_dp4a(w2, xv.z, sumi[t]);
            sumi[t] = soa_dp4a(w3, xv.w, sumi[t]);
        }
    };
    step4(qs_lo, 0,  0, 8);
    step4(qs_hi, 1, 16, 4);
}

// ---- IQ3_XXS (T=18) subblock dots (256-entry SMEM grid + pure-ALU parity signs) ----
__device__ __forceinline__ int subblock_dp4a_iq3xxs_m1(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t aux32,
    const uint32_t* __restrict__ s_grid, const int (&xv)[8]) {
    int s = 0;
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh7) {
        const uint32_t g0 = s_grid[qw & 0xFFu];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)];
        const uint32_t g3 = s_grid[qw >> 24];
        const uint32_t sg0 = iq3xxs_signs8(bfe_u32(aux32, sh7, 7));
        const uint32_t sg1 = iq3xxs_signs8(bfe_u32(aux32, sh7 + 7, 7));
        s = soa_dp4a(swar_sign4(g0, sg0 & 0xFu), xv[base_j + 0], s);
        s = soa_dp4a(swar_sign4(g1, sg0 >> 4),   xv[base_j + 1], s);
        s = soa_dp4a(swar_sign4(g2, sg1 & 0xFu), xv[base_j + 2], s);
        s = soa_dp4a(swar_sign4(g3, sg1 >> 4),   xv[base_j + 3], s);
    };
    step4(qs_lo, 0,  0);
    step4(qs_hi, 4, 14);
    return s;
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq3xxs_gu_smem(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t aux32,
    const uint32_t* __restrict__ s_grid, const int* __restrict__ s_xq, int lane, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh7) {
        const uint32_t g0 = s_grid[qw & 0xFFu];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)];
        const uint32_t g3 = s_grid[qw >> 24];
        const uint32_t sg0 = iq3xxs_signs8(bfe_u32(aux32, sh7, 7));
        const uint32_t sg1 = iq3xxs_signs8(bfe_u32(aux32, sh7 + 7, 7));
        const int w0 = swar_sign4(g0, sg0 & 0xFu);
        const int w1 = swar_sign4(g1, sg0 >> 4);
        const int w2 = swar_sign4(g2, sg1 & 0xFu);
        const int w3 = swar_sign4(g3, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            sumi[t] = soa_dp4a(w0, base[(base_j + 0) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w1, base[(base_j + 1) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w2, base[(base_j + 2) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w3, base[(base_j + 3) * 32], sumi[t]);
        }
    };
    step4(qs_lo, 0,  0);
    step4(qs_hi, 4, 14);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq3xxs_u4(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t aux32,
    const uint32_t* __restrict__ s_grid, const int4* __restrict__ s_xq4,
    int sb_idx, int sb_stride_u4, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int u4_off, uint32_t sh7) {
        const uint32_t g0 = s_grid[qw & 0xFFu];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)];
        const uint32_t g3 = s_grid[qw >> 24];
        const uint32_t sg0 = iq3xxs_signs8(bfe_u32(aux32, sh7, 7));
        const uint32_t sg1 = iq3xxs_signs8(bfe_u32(aux32, sh7 + 7, 7));
        const int w0 = swar_sign4(g0, sg0 & 0xFu);
        const int w1 = swar_sign4(g1, sg0 >> 4);
        const int w2 = swar_sign4(g2, sg1 & 0xFu);
        const int w3 = swar_sign4(g3, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            sumi[t] = soa_dp4a(w0, xv.x, sumi[t]);
            sumi[t] = soa_dp4a(w1, xv.y, sumi[t]);
            sumi[t] = soa_dp4a(w2, xv.z, sumi[t]);
            sumi[t] = soa_dp4a(w3, xv.w, sumi[t]);
        }
    };
    step4(qs_lo, 0,  0);
    step4(qs_hi, 1, 14);
}

// ---- IQ2_XXS (T=16), IQ2_XS (T=17), IQ2_S (T=22) subblock dots (ZERO-CARRY swar_sign4_vsub) ----
__device__ __forceinline__ int subblock_dp4a_iq2xxs_m1(
    uint32_t idx4, uint32_t aux32, const uint2* __restrict__ s_grid2, const int (&xv)[8]) {
    int s = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 g = s_grid2[bfe_u32(idx4, 8 * l, 8)];
        const uint32_t sg8 = iq3xxs_signs8(bfe_u32(aux32, 7 * l, 7));
        s = soa_dp4a(swar_sign4_vsub(g.x, sg8 & 0xFu), xv[2 * l + 0], s);
        s = soa_dp4a(swar_sign4_vsub(g.y, sg8 >> 4),   xv[2 * l + 1], s);
    }
    return s;
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq2xxs_gu_smem(
    uint32_t idx4, uint32_t aux32, const uint2* __restrict__ s_grid2,
    const int* __restrict__ s_xq, int lane, int (&sumi)[M]) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 g = s_grid2[bfe_u32(idx4, 8 * l, 8)];
        const uint32_t sg8 = iq3xxs_signs8(bfe_u32(aux32, 7 * l, 7));
        const int w0 = swar_sign4_vsub(g.x, sg8 & 0xFu);
        const int w1 = swar_sign4_vsub(g.y, sg8 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            sumi[t] = soa_dp4a(w0, base[(2 * l + 0) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w1, base[(2 * l + 1) * 32], sumi[t]);
        }
    }
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq2xxs_u4(
    uint32_t idx4, uint32_t aux32, const uint2* __restrict__ s_grid2,
    const int4* __restrict__ s_xq4, int sb_idx, int sb_stride_u4, int (&sumi)[M]) {
    auto step2 = [&](int l_start, int u4_off) {
        const uint2 g0 = s_grid2[bfe_u32(idx4, 8 * (l_start + 0), 8)];
        const uint2 g1 = s_grid2[bfe_u32(idx4, 8 * (l_start + 1), 8)];
        const uint32_t sg0 = iq3xxs_signs8(bfe_u32(aux32, 7 * (l_start + 0), 7));
        const uint32_t sg1 = iq3xxs_signs8(bfe_u32(aux32, 7 * (l_start + 1), 7));
        const int w0 = swar_sign4_vsub(g0.x, sg0 & 0xFu);
        const int w1 = swar_sign4_vsub(g0.y, sg0 >> 4);
        const int w2 = swar_sign4_vsub(g1.x, sg1 & 0xFu);
        const int w3 = swar_sign4_vsub(g1.y, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            sumi[t] = soa_dp4a(w0, xv.x, sumi[t]);
            sumi[t] = soa_dp4a(w1, xv.y, sumi[t]);
            sumi[t] = soa_dp4a(w2, xv.z, sumi[t]);
            sumi[t] = soa_dp4a(w3, xv.w, sumi[t]);
        }
    };
    step2(0, 0);
    step2(2, 1);
}

__device__ __forceinline__ void subblock_dp4a_iq2xs_m1(
    uint32_t qs_lo, uint32_t qs_hi, const uint2* __restrict__ s_grid2,
    const int (&xv)[8], int& s_lo, int& s_hi) {
    auto half_step = [&](uint32_t qw, int base_j) -> int {
        int s = 0;
        const uint32_t c0 = qw & 0xFFFFu;
        const uint32_t c1 = qw >> 16;
        const uint2 g0 = s_grid2[c0 & 0x1FFu];
        const uint2 g1 = s_grid2[c1 & 0x1FFu];
        const uint32_t sg0 = iq3xxs_signs8(c0 >> 9);
        const uint32_t sg1 = iq3xxs_signs8(c1 >> 9);
        s = soa_dp4a(swar_sign4_vsub(g0.x, sg0 & 0xFu), xv[base_j + 0], s);
        s = soa_dp4a(swar_sign4_vsub(g0.y, sg0 >> 4),   xv[base_j + 1], s);
        s = soa_dp4a(swar_sign4_vsub(g1.x, sg1 & 0xFu), xv[base_j + 2], s);
        s = soa_dp4a(swar_sign4_vsub(g1.y, sg1 >> 4),   xv[base_j + 3], s);
        return s;
    };
    s_lo = half_step(qs_lo, 0);
    s_hi = half_step(qs_hi, 4);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq2xs_gu_smem(
    uint32_t qs_lo, uint32_t qs_hi, const uint2* __restrict__ s_grid2,
    const int* __restrict__ s_xq, int lane, int (&s_lo)[M], int (&s_hi)[M]) {
    auto half_step = [&](uint32_t qw, int base_j, int (&dst)[M]) {
        const uint32_t c0 = qw & 0xFFFFu;
        const uint32_t c1 = qw >> 16;
        const uint2 g0 = s_grid2[c0 & 0x1FFu];
        const uint2 g1 = s_grid2[c1 & 0x1FFu];
        const uint32_t sg0 = iq3xxs_signs8(c0 >> 9);
        const uint32_t sg1 = iq3xxs_signs8(c1 >> 9);
        const int w0 = swar_sign4_vsub(g0.x, sg0 & 0xFu);
        const int w1 = swar_sign4_vsub(g0.y, sg0 >> 4);
        const int w2 = swar_sign4_vsub(g1.x, sg1 & 0xFu);
        const int w3 = swar_sign4_vsub(g1.y, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            dst[t] = soa_dp4a(w0, base[(base_j + 0) * 32], dst[t]);
            dst[t] = soa_dp4a(w1, base[(base_j + 1) * 32], dst[t]);
            dst[t] = soa_dp4a(w2, base[(base_j + 2) * 32], dst[t]);
            dst[t] = soa_dp4a(w3, base[(base_j + 3) * 32], dst[t]);
        }
    };
    half_step(qs_lo, 0, s_lo);
    half_step(qs_hi, 4, s_hi);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq2xs_u4(
    uint32_t qs_lo, uint32_t qs_hi, const uint2* __restrict__ s_grid2,
    const int4* __restrict__ s_xq4, int sb_idx, int sb_stride_u4, int (&s_lo)[M], int (&s_hi)[M]) {
    auto half_step = [&](uint32_t qw, int u4_off, int (&dst)[M]) {
        const uint32_t c0 = qw & 0xFFFFu;
        const uint32_t c1 = qw >> 16;
        const uint2 g0 = s_grid2[c0 & 0x1FFu];
        const uint2 g1 = s_grid2[c1 & 0x1FFu];
        const uint32_t sg0 = iq3xxs_signs8(c0 >> 9);
        const uint32_t sg1 = iq3xxs_signs8(c1 >> 9);
        const int w0 = swar_sign4_vsub(g0.x, sg0 & 0xFu);
        const int w1 = swar_sign4_vsub(g0.y, sg0 >> 4);
        const int w2 = swar_sign4_vsub(g1.x, sg1 & 0xFu);
        const int w3 = swar_sign4_vsub(g1.y, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            dst[t] = soa_dp4a(w0, xv.x, dst[t]);
            dst[t] = soa_dp4a(w1, xv.y, dst[t]);
            dst[t] = soa_dp4a(w2, xv.z, dst[t]);
            dst[t] = soa_dp4a(w3, xv.w, dst[t]);
        }
    };
    half_step(qs_lo, 0, s_lo);
    half_step(qs_hi, 1, s_hi);
}

__device__ __forceinline__ void subblock_dp4a_iq2s_m1(
    uint32_t qs32, uint32_t sgn32, uint32_t qh8, const uint2* __restrict__ s_grid2,
    const int (&xv)[8], int& s_lo, int& s_hi) {
    auto half_step = [&](int l_start, int base_j) -> int {
        int s = 0;
        const uint32_t idx0 = bfe_u32(qs32, 8 * (l_start + 0), 8) | ((qh8 << (8 - 2 * (l_start + 0))) & 0x300u);
        const uint32_t idx1 = bfe_u32(qs32, 8 * (l_start + 1), 8) | ((qh8 << (8 - 2 * (l_start + 1))) & 0x300u);
        const uint2 g0 = s_grid2[idx0];
        const uint2 g1 = s_grid2[idx1];
        const uint32_t sg0 = bfe_u32(sgn32, 8 * (l_start + 0), 8);
        const uint32_t sg1 = bfe_u32(sgn32, 8 * (l_start + 1), 8);
        s = soa_dp4a(swar_sign4_vsub(g0.x, sg0 & 0xFu), xv[base_j + 0], s);
        s = soa_dp4a(swar_sign4_vsub(g0.y, sg0 >> 4),   xv[base_j + 1], s);
        s = soa_dp4a(swar_sign4_vsub(g1.x, sg1 & 0xFu), xv[base_j + 2], s);
        s = soa_dp4a(swar_sign4_vsub(g1.y, sg1 >> 4),   xv[base_j + 3], s);
        return s;
    };
    s_lo = half_step(0, 0);
    s_hi = half_step(2, 4);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq2s_gu_smem(
    uint32_t qs32, uint32_t sgn32, uint32_t qh8, const uint2* __restrict__ s_grid2,
    const int* __restrict__ s_xq, int lane, int (&s_lo)[M], int (&s_hi)[M]) {
    auto half_step = [&](int l_start, int base_j, int (&dst)[M]) {
        const uint32_t idx0 = bfe_u32(qs32, 8 * (l_start + 0), 8) | ((qh8 << (8 - 2 * (l_start + 0))) & 0x300u);
        const uint32_t idx1 = bfe_u32(qs32, 8 * (l_start + 1), 8) | ((qh8 << (8 - 2 * (l_start + 1))) & 0x300u);
        const uint2 g0 = s_grid2[idx0];
        const uint2 g1 = s_grid2[idx1];
        const uint32_t sg0 = bfe_u32(sgn32, 8 * (l_start + 0), 8);
        const uint32_t sg1 = bfe_u32(sgn32, 8 * (l_start + 1), 8);
        const int w0 = swar_sign4_vsub(g0.x, sg0 & 0xFu);
        const int w1 = swar_sign4_vsub(g0.y, sg0 >> 4);
        const int w2 = swar_sign4_vsub(g1.x, sg1 & 0xFu);
        const int w3 = swar_sign4_vsub(g1.y, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            dst[t] = soa_dp4a(w0, base[(base_j + 0) * 32], dst[t]);
            dst[t] = soa_dp4a(w1, base[(base_j + 1) * 32], dst[t]);
            dst[t] = soa_dp4a(w2, base[(base_j + 2) * 32], dst[t]);
            dst[t] = soa_dp4a(w3, base[(base_j + 3) * 32], dst[t]);
        }
    };
    half_step(0, 0, s_lo);
    half_step(2, 4, s_hi);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq2s_u4(
    uint32_t qs32, uint32_t sgn32, uint32_t qh8, const uint2* __restrict__ s_grid2,
    const int4* __restrict__ s_xq4, int sb_idx, int sb_stride_u4, int (&s_lo)[M], int (&s_hi)[M]) {
    auto half_step = [&](int l_start, int u4_off, int (&dst)[M]) {
        const uint32_t idx0 = bfe_u32(qs32, 8 * (l_start + 0), 8) | ((qh8 << (8 - 2 * (l_start + 0))) & 0x300u);
        const uint32_t idx1 = bfe_u32(qs32, 8 * (l_start + 1), 8) | ((qh8 << (8 - 2 * (l_start + 1))) & 0x300u);
        const uint2 g0 = s_grid2[idx0];
        const uint2 g1 = s_grid2[idx1];
        const uint32_t sg0 = bfe_u32(sgn32, 8 * (l_start + 0), 8);
        const uint32_t sg1 = bfe_u32(sgn32, 8 * (l_start + 1), 8);
        const int w0 = swar_sign4_vsub(g0.x, sg0 & 0xFu);
        const int w1 = swar_sign4_vsub(g0.y, sg0 >> 4);
        const int w2 = swar_sign4_vsub(g1.x, sg1 & 0xFu);
        const int w3 = swar_sign4_vsub(g1.y, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            dst[t] = soa_dp4a(w0, xv.x, dst[t]);
            dst[t] = soa_dp4a(w1, xv.y, dst[t]);
            dst[t] = soa_dp4a(w2, xv.z, dst[t]);
            dst[t] = soa_dp4a(w3, xv.w, dst[t]);
        }
    };
    half_step(0, 0, s_lo);
    half_step(2, 1, s_hi);
}

// ---- Q3_K (T=11) subblock dots (0 SMEM codebook, pure-ALU 4-way interleaved + inverted hmask) ----
__device__ __forceinline__ void subblock_dp4a_q3k_m1(
    uint32_t q_lo, uint32_t q_hi, uint32_t nhm, const int (&xv)[8], int& s_lo, int& s_hi) {
    auto unpack = [](uint32_t qw, uint32_t qsh, uint32_t hm_val) -> int {
        const uint32_t vl = ((qw >> qsh) & 0x03030303u) | 0x80808080u;
        return (int) ((vl - hm_val) ^ 0x80808080u);
    };
    int a0 = 0;
    a0 = soa_dp4a(unpack(q_lo, 0, (nhm << 2) & 0x04040404u), xv[0], a0);
    a0 = soa_dp4a(unpack(q_lo, 2, (nhm << 1) & 0x04040404u), xv[1], a0);
    a0 = soa_dp4a(unpack(q_lo, 4,  nhm       & 0x04040404u), xv[2], a0);
    a0 = soa_dp4a(unpack(q_lo, 6, (nhm >> 1) & 0x04040404u), xv[3], a0);
    int a1 = 0;
    a1 = soa_dp4a(unpack(q_hi, 0, (nhm >> 2) & 0x04040404u), xv[4], a1);
    a1 = soa_dp4a(unpack(q_hi, 2, (nhm >> 3) & 0x04040404u), xv[5], a1);
    a1 = soa_dp4a(unpack(q_hi, 4, (nhm >> 4) & 0x04040404u), xv[6], a1);
    a1 = soa_dp4a(unpack(q_hi, 6, (nhm >> 5) & 0x04040404u), xv[7], a1);
    s_lo = a0;
    s_hi = a1;
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_q3k_gu_smem(
    uint32_t q_lo, uint32_t q_hi, uint32_t nhm,
    const int* __restrict__ s_xq, int lane, int (&s_lo)[M], int (&s_hi)[M]) {
    auto half_step = [&](uint32_t qw, int base_j, int hm_base, int (&dst)[M]) {
        const uint32_t h0 = (hm_base == 0) ? ((nhm << 2) & 0x04040404u) : ((nhm >> 2) & 0x04040404u);
        const uint32_t h1 = (hm_base == 0) ? ((nhm << 1) & 0x04040404u) : ((nhm >> 3) & 0x04040404u);
        const uint32_t h2 = (hm_base == 0) ? ( nhm       & 0x04040404u) : ((nhm >> 4) & 0x04040404u);
        const uint32_t h3 = (hm_base == 0) ? ((nhm >> 1) & 0x04040404u) : ((nhm >> 5) & 0x04040404u);
        const int w0 = (int) ((((qw & 0x03030303u)        | 0x80808080u) - h0) ^ 0x80808080u);
        const int w1 = (int) (((((qw >> 2) & 0x03030303u) | 0x80808080u) - h1) ^ 0x80808080u);
        const int w2 = (int) (((((qw >> 4) & 0x03030303u) | 0x80808080u) - h2) ^ 0x80808080u);
        const int w3 = (int) (((((qw >> 6) & 0x03030303u) | 0x80808080u) - h3) ^ 0x80808080u);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            dst[t] = soa_dp4a(w0, base[(base_j + 0) * 32], dst[t]);
            dst[t] = soa_dp4a(w1, base[(base_j + 1) * 32], dst[t]);
            dst[t] = soa_dp4a(w2, base[(base_j + 2) * 32], dst[t]);
            dst[t] = soa_dp4a(w3, base[(base_j + 3) * 32], dst[t]);
        }
    };
    half_step(q_lo, 0, 0, s_lo);
    half_step(q_hi, 4, 4, s_hi);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_q3k_u4(
    uint32_t q_lo, uint32_t q_hi, uint32_t nhm,
    const int4* __restrict__ s_xq4, int sb_idx, int sb_stride_u4, int (&s_lo)[M], int (&s_hi)[M]) {
    auto half_step = [&](uint32_t qw, int u4_off, int hm_base, int (&dst)[M]) {
        const uint32_t h0 = (hm_base == 0) ? ((nhm << 2) & 0x04040404u) : ((nhm >> 2) & 0x04040404u);
        const uint32_t h1 = (hm_base == 0) ? ((nhm << 1) & 0x04040404u) : ((nhm >> 3) & 0x04040404u);
        const uint32_t h2 = (hm_base == 0) ? ( nhm       & 0x04040404u) : ((nhm >> 4) & 0x04040404u);
        const uint32_t h3 = (hm_base == 0) ? ((nhm >> 1) & 0x04040404u) : ((nhm >> 5) & 0x04040404u);
        const int w0 = (int) ((((qw & 0x03030303u)        | 0x80808080u) - h0) ^ 0x80808080u);
        const int w1 = (int) (((((qw >> 2) & 0x03030303u) | 0x80808080u) - h1) ^ 0x80808080u);
        const int w2 = (int) (((((qw >> 4) & 0x03030303u) | 0x80808080u) - h2) ^ 0x80808080u);
        const int w3 = (int) (((((qw >> 6) & 0x03030303u) | 0x80808080u) - h3) ^ 0x80808080u);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            dst[t] = soa_dp4a(w0, xv.x, dst[t]);
            dst[t] = soa_dp4a(w1, xv.y, dst[t]);
            dst[t] = soa_dp4a(w2, xv.z, dst[t]);
            dst[t] = soa_dp4a(w3, xv.w, dst[t]);
        }
    };
    half_step(q_lo, 0, 0, s_lo);
    half_step(q_hi, 1, 4, s_hi);
}

// ---- Q4_K (T=12) subblock dots (1 LDG.128 per 32 weights, 0 SMEM codebook, direct nibble dp4a) ----
__device__ __forceinline__ int subblock_dp4a_q4k_m1(uint4 qv, const int (&xv)[8]) {
    int s = 0;
    s = soa_dp4a((int) (qv.x & 0x0F0F0F0Fu),        xv[0], s);
    s = soa_dp4a((int) ((qv.x >> 4) & 0x0F0F0F0Fu), xv[1], s);
    s = soa_dp4a((int) (qv.y & 0x0F0F0F0Fu),        xv[2], s);
    s = soa_dp4a((int) ((qv.y >> 4) & 0x0F0F0F0Fu), xv[3], s);
    s = soa_dp4a((int) (qv.z & 0x0F0F0F0Fu),        xv[4], s);
    s = soa_dp4a((int) ((qv.z >> 4) & 0x0F0F0F0Fu), xv[5], s);
    s = soa_dp4a((int) (qv.w & 0x0F0F0F0Fu),        xv[6], s);
    s = soa_dp4a((int) ((qv.w >> 4) & 0x0F0F0F0Fu), xv[7], s);
    return s;
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_q4k_gu_smem(
    uint4 qv, const int* __restrict__ s_xq, int lane, int (&sumi)[M]) {
    auto step2 = [&](uint32_t u0, uint32_t u1, int base_j) {
        const int w0 = (int) (u0 & 0x0F0F0F0Fu);
        const int w1 = (int) ((u0 >> 4) & 0x0F0F0F0Fu);
        const int w2 = (int) (u1 & 0x0F0F0F0Fu);
        const int w3 = (int) ((u1 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            sumi[t] = soa_dp4a(w0, base[(base_j + 0) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w1, base[(base_j + 1) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w2, base[(base_j + 2) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w3, base[(base_j + 3) * 32], sumi[t]);
        }
    };
    step2(qv.x, qv.y, 0);
    step2(qv.z, qv.w, 4);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_q4k_u4(
    uint4 qv, const int4* __restrict__ s_xq4, int sb_idx, int sb_stride_u4, int (&sumi)[M]) {
    auto step2 = [&](uint32_t u0, uint32_t u1, int u4_off) {
        const int w0 = (int) (u0 & 0x0F0F0F0Fu);
        const int w1 = (int) ((u0 >> 4) & 0x0F0F0F0Fu);
        const int w2 = (int) (u1 & 0x0F0F0F0Fu);
        const int w3 = (int) ((u1 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            sumi[t] = soa_dp4a(w0, xv.x, sumi[t]);
            sumi[t] = soa_dp4a(w1, xv.y, sumi[t]);
            sumi[t] = soa_dp4a(w2, xv.z, sumi[t]);
            sumi[t] = soa_dp4a(w3, xv.w, sumi[t]);
        }
    };
    step2(qv.x, qv.y, 0);
    step2(qv.z, qv.w, 1);
}

// ---- Q5_K (T=13) subblock dots (1 LDG.128 qs + 1 u32 qh per 32 weights, 0 SMEM codebook, pure-ALU 5-bit dp4a) ----
__device__ __forceinline__ int subblock_dp4a_q5k_m1(uint4 qv, uint32_t qh, const int (&xv)[8]) {
    int s = 0;
    s = soa_dp4a((int) ((qv.x & 0x0F0F0F0Fu)        | ((qh << 4) & 0x10101010u)), xv[0], s);
    s = soa_dp4a((int) (((qv.x >> 4) & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u)), xv[1], s);
    s = soa_dp4a((int) ((qv.y & 0x0F0F0F0Fu)        | ((qh << 2) & 0x10101010u)), xv[2], s);
    s = soa_dp4a((int) (((qv.y >> 4) & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u)), xv[3], s);
    s = soa_dp4a((int) ((qv.z & 0x0F0F0F0Fu)        | ( qh       & 0x10101010u)), xv[4], s);
    s = soa_dp4a((int) (((qv.z >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u)), xv[5], s);
    s = soa_dp4a((int) ((qv.w & 0x0F0F0F0Fu)        | ((qh >> 2) & 0x10101010u)), xv[6], s);
    s = soa_dp4a((int) (((qv.w >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u)), xv[7], s);
    return s;
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_q5k_gu_smem(
    uint4 qv, uint32_t qh, const int* __restrict__ s_xq, int lane, int (&sumi)[M]) {
    auto step2 = [&](uint32_t u0, uint32_t u1, int base_j, uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3) {
        const int w0 = (int) ((u0 & 0x0F0F0F0Fu)        | h0);
        const int w1 = (int) (((u0 >> 4) & 0x0F0F0F0Fu) | h1);
        const int w2 = (int) ((u1 & 0x0F0F0F0Fu)        | h2);
        const int w3 = (int) (((u1 >> 4) & 0x0F0F0F0Fu) | h3);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            sumi[t] = soa_dp4a(w0, base[(base_j + 0) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w1, base[(base_j + 1) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w2, base[(base_j + 2) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w3, base[(base_j + 3) * 32], sumi[t]);
        }
    };
    step2(qv.x, qv.y, 0, (qh << 4) & 0x10101010u, (qh << 3) & 0x10101010u, (qh << 2) & 0x10101010u, (qh << 1) & 0x10101010u);
    step2(qv.z, qv.w, 4,  qh       & 0x10101010u, (qh >> 1) & 0x10101010u, (qh >> 2) & 0x10101010u, (qh >> 3) & 0x10101010u);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_q5k_u4(
    uint4 qv, uint32_t qh, const int4* __restrict__ s_xq4, int sb_idx, int sb_stride_u4, int (&sumi)[M]) {
    auto step2 = [&](uint32_t u0, uint32_t u1, int u4_off, uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3) {
        const int w0 = (int) ((u0 & 0x0F0F0F0Fu)        | h0);
        const int w1 = (int) (((u0 >> 4) & 0x0F0F0F0Fu) | h1);
        const int w2 = (int) ((u1 & 0x0F0F0F0Fu)        | h2);
        const int w3 = (int) (((u1 >> 4) & 0x0F0F0F0Fu) | h3);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            sumi[t] = soa_dp4a(w0, xv.x, sumi[t]);
            sumi[t] = soa_dp4a(w1, xv.y, sumi[t]);
            sumi[t] = soa_dp4a(w2, xv.z, sumi[t]);
            sumi[t] = soa_dp4a(w3, xv.w, sumi[t]);
        }
    };
    step2(qv.x, qv.y, 0, (qh << 4) & 0x10101010u, (qh << 3) & 0x10101010u, (qh << 2) & 0x10101010u, (qh << 1) & 0x10101010u);
    step2(qv.z, qv.w, 1,  qh       & 0x10101010u, (qh >> 1) & 0x10101010u, (qh >> 2) & 0x10101010u, (qh >> 3) & 0x10101010u);
}

// ---- Unified Traits & Shared Evaluators across T in {11 (Q3_K), 12 (Q4_K), 13 (Q5_K), 21 (IQ3_S), 18 (IQ3_XXS), 16/17/22 (IQ2)} ----
template <int T> struct SoaTraits;
template <> struct SoaTraits<21> {
    using GuTile = GateUpSoaTile16_IQ3S;
    using DnTile = DownSlice8Tile64_IQ3S;
    using ScaleT = uint16_t;
    static constexpr size_t kBlkBytes = 110u;
    static constexpr int kGridWords = 512;
    static constexpr bool kHasGrid = true;
    __device__ __forceinline__ static const uint4* grid_src4() { return reinterpret_cast<const uint4*>(iq3s_grid); }
};
template <> struct SoaTraits<18> {
    using GuTile = GateUpSoaTile16_IQ3XXS;
    using DnTile = DownSlice8Tile64_IQ3XXS;
    using ScaleT = uint16_t;
    static constexpr size_t kBlkBytes = 98u;
    static constexpr int kGridWords = 256;
    static constexpr bool kHasGrid = true;
    __device__ __forceinline__ static const uint4* grid_src4() { return reinterpret_cast<const uint4*>(iq3xxs_grid); }
};
template <> struct SoaTraits<16> {
    using GuTile = GateUpSoaTile16_IQ2XXS;
    using DnTile = DownSlice8Tile64_IQ2XXS;
    using ScaleT = uint16_t;
    static constexpr size_t kBlkBytes = 66u;
    static constexpr int kGridWords = 512;
    static constexpr bool kHasGrid = true;
    __device__ __forceinline__ static const uint4* grid_src4() { return reinterpret_cast<const uint4*>(iq2xxs_grid); }
};
template <> struct SoaTraits<17> {
    using GuTile = GateUpSoaTile16_IQ2XS;
    using DnTile = DownSlice8Tile64_IQ2XS;
    using ScaleT = uint16_t;
    static constexpr size_t kBlkBytes = 74u;
    static constexpr int kGridWords = 1024;
    static constexpr bool kHasGrid = true;
    __device__ __forceinline__ static const uint4* grid_src4() { return reinterpret_cast<const uint4*>(iq2xs_grid); }
};
template <> struct SoaTraits<22> {
    using GuTile = GateUpSoaTile16_IQ2S;
    using DnTile = DownSlice8Tile64_IQ2S;
    using ScaleT = uint16_t;
    static constexpr size_t kBlkBytes = 82u;
    static constexpr int kGridWords = 2048;
    static constexpr bool kHasGrid = true;
    __device__ __forceinline__ static const uint4* grid_src4() { return reinterpret_cast<const uint4*>(iq2s_grid); }
};
template <> struct SoaTraits<11> {
    using GuTile = GateUpSoaTile16_Q3K;
    using DnTile = DownSlice8Tile64_Q3K;
    using ScaleT = uint16_t;
    static constexpr size_t kBlkBytes = 110u;
    static constexpr int kGridWords = 4;
    static constexpr bool kHasGrid = false;
    __device__ __forceinline__ static const uint4* grid_src4() { return nullptr; }
};
template <> struct SoaTraits<12> {
    using GuTile = GateUpSoaTile16_Q4K;
    using DnTile = DownSlice8Tile64_Q4K;
    using ScaleT = uint32_t;
    static constexpr size_t kBlkBytes = 144u;
    static constexpr int kGridWords = 4;
    static constexpr bool kHasGrid = false;
    __device__ __forceinline__ static const uint4* grid_src4() { return nullptr; }
};
// ---- SHALE_V082_Q6K_Q80_SOA_MOE_V3: Q6_K (T=14) & Q8_0 (T=8) pure-ALU 0-SMEM-codebook dp4a helpers ----
__device__ __forceinline__ int q6k_sub32(uint32_t v) {
    return (int) (((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

__device__ __forceinline__ void subblock_dp4a_q6k_m1(
    uint4 ql, uint2 qh, const int (&xv)[8], int& s_lo, int& s_hi) {
    int lo = 0, hi = 0;
    lo = soa_dp4a(q6k_sub32((ql.x & 0x0F0F0F0Fu)        | ((qh.x << 4) & 0x30303030u)), xv[0], lo);
    lo = soa_dp4a(q6k_sub32(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh.x << 2) & 0x30303030u)), xv[1], lo);
    lo = soa_dp4a(q6k_sub32((ql.y & 0x0F0F0F0Fu)        | ( qh.x       & 0x30303030u)), xv[2], lo);
    lo = soa_dp4a(q6k_sub32(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh.x >> 2) & 0x30303030u)), xv[3], lo);
    hi = soa_dp4a(q6k_sub32((ql.z & 0x0F0F0F0Fu)        | ((qh.y << 4) & 0x30303030u)), xv[4], hi);
    hi = soa_dp4a(q6k_sub32(((ql.z >> 4) & 0x0F0F0F0Fu) | ((qh.y << 2) & 0x30303030u)), xv[5], hi);
    hi = soa_dp4a(q6k_sub32((ql.w & 0x0F0F0F0Fu)        | ( qh.y       & 0x30303030u)), xv[6], hi);
    hi = soa_dp4a(q6k_sub32(((ql.w >> 4) & 0x0F0F0F0Fu) | ((qh.y >> 2) & 0x30303030u)), xv[7], hi);
    s_lo = lo; s_hi = hi;
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_q6k_gu_smem(
    uint4 ql, uint2 qh, const int* __restrict__ s_xq, int lane, int (&s_lo)[M], int (&s_hi)[M]) {
    auto step2 = [&](uint32_t u0, uint32_t u1, uint32_t h, int base_j, int (&dst)[M]) {
        const int w0 = q6k_sub32((u0 & 0x0F0F0F0Fu)        | ((h << 4) & 0x30303030u));
        const int w1 = q6k_sub32(((u0 >> 4) & 0x0F0F0F0Fu) | ((h << 2) & 0x30303030u));
        const int w2 = q6k_sub32((u1 & 0x0F0F0F0Fu)        | ( h       & 0x30303030u));
        const int w3 = q6k_sub32(((u1 >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            dst[t] = soa_dp4a(w0, base[(base_j + 0) * 32], dst[t]);
            dst[t] = soa_dp4a(w1, base[(base_j + 1) * 32], dst[t]);
            dst[t] = soa_dp4a(w2, base[(base_j + 2) * 32], dst[t]);
            dst[t] = soa_dp4a(w3, base[(base_j + 3) * 32], dst[t]);
        }
    };
    step2(ql.x, ql.y, qh.x, 0, s_lo);
    step2(ql.z, ql.w, qh.y, 4, s_hi);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_q6k_u4(
    uint4 ql, uint2 qh, const int4* __restrict__ s_xq4, int sb_idx, int sb_stride_u4,
    int (&s_lo)[M], int (&s_hi)[M]) {
    auto step2 = [&](uint32_t u0, uint32_t u1, uint32_t h, int u4_off, int (&dst)[M]) {
        const int w0 = q6k_sub32((u0 & 0x0F0F0F0Fu)        | ((h << 4) & 0x30303030u));
        const int w1 = q6k_sub32(((u0 >> 4) & 0x0F0F0F0Fu) | ((h << 2) & 0x30303030u));
        const int w2 = q6k_sub32((u1 & 0x0F0F0F0Fu)        | ( h       & 0x30303030u));
        const int w3 = q6k_sub32(((u1 >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            dst[t] = soa_dp4a(w0, xv.x, dst[t]);
            dst[t] = soa_dp4a(w1, xv.y, dst[t]);
            dst[t] = soa_dp4a(w2, xv.z, dst[t]);
            dst[t] = soa_dp4a(w3, xv.w, dst[t]);
        }
    };
    step2(ql.x, ql.y, qh.x, 0, s_lo);
    step2(ql.z, ql.w, qh.y, 1, s_hi);
}

__device__ __forceinline__ int subblock_dp4a_q8_m1(uint4 q0, uint4 q1, const int (&xv)[8]) {
    int s = 0;
    s = soa_dp4a((int) q0.x, xv[0], s);
    s = soa_dp4a((int) q0.y, xv[1], s);
    s = soa_dp4a((int) q0.z, xv[2], s);
    s = soa_dp4a((int) q0.w, xv[3], s);
    s = soa_dp4a((int) q1.x, xv[4], s);
    s = soa_dp4a((int) q1.y, xv[5], s);
    s = soa_dp4a((int) q1.z, xv[6], s);
    s = soa_dp4a((int) q1.w, xv[7], s);
    return s;
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_q8_half_gu_smem(
    uint4 q4, const int* __restrict__ s_xq, int lane, int j_off, int (&sumi)[M]) {
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const int* base = s_xq + t * 512 + lane;
        sumi[t] = soa_dp4a((int) q4.x, base[(j_off + 0) * 32], sumi[t]);
        sumi[t] = soa_dp4a((int) q4.y, base[(j_off + 1) * 32], sumi[t]);
        sumi[t] = soa_dp4a((int) q4.z, base[(j_off + 2) * 32], sumi[t]);
        sumi[t] = soa_dp4a((int) q4.w, base[(j_off + 3) * 32], sumi[t]);
    }
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_q8_half_u4(
    uint4 q4, const int4* __restrict__ s_xq4, int sb_idx, int u4_off, int sb_stride_u4, int (&sumi)[M]) {
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
        sumi[t] = soa_dp4a((int) q4.x, xv.x, sumi[t]);
        sumi[t] = soa_dp4a((int) q4.y, xv.y, sumi[t]);
        sumi[t] = soa_dp4a((int) q4.z, xv.z, sumi[t]);
        sumi[t] = soa_dp4a((int) q4.w, xv.w, sumi[t]);
    }
}

template <> struct SoaTraits<13> {
    using GuTile = GateUpSoaTile16_Q5K;
    using DnTile = DownSlice8Tile64_Q5K;
    using ScaleT = uint32_t;
    static constexpr size_t kBlkBytes = 176u;
    static constexpr int kGridWords = 4;
    static constexpr bool kHasGrid = false;
    __device__ __forceinline__ static const uint4* grid_src4() { return nullptr; }
};
template <> struct SoaTraits<14> {
    using GuTile = GateUpSoaTile16_Q6K;
    using DnTile = DownSlice8Tile64_Q6K;
    using ScaleT = uint16_t;
    static constexpr size_t kBlkBytes = 210u;
    static constexpr int kGridWords = 4;
    static constexpr bool kHasGrid = false;
    __device__ __forceinline__ static const uint4* grid_src4() { return nullptr; }
};
template <> struct SoaTraits<8> {
    using GuTile = GateUpSoaTile16_Q8_0;
    using DnTile = DownSlice8Tile64_Q8_0;
    using ScaleT = uint32_t;
    static constexpr size_t kBlkBytes = 272u;
    static constexpr int kGridWords = 4;
    static constexpr bool kHasGrid = false;
    __device__ __forceinline__ static const uint4* grid_src4() { return nullptr; }
};

// ---- SHALE_V082_IQ4XS_SOA_MOE_V1: IQ4_XS (T=23) pure-ALU 0-SMEM-codebook __byte_perm + dp4a helpers ----
// Codebook: {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
__device__ __forceinline__ void soa_iq4nl_table16(uint32_t q4, int& lo, int& hi) {
    constexpr uint32_t t0 = 0xBFAD9881u;
    constexpr uint32_t t1 = 0xF6EADDCFu;
    constexpr uint32_t t2 = 0x26190D01u;
    constexpr uint32_t t3 = 0x71594535u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0 = __byte_perm(t0, t1, q4);
    const uint32_t h0 = __byte_perm(t2, t3, q4);
    const uint32_t m0 = __byte_perm(l0, h0, sel);
    const uint32_t l1 = __byte_perm(t0, t1, q4 >> 16);
    const uint32_t h1 = __byte_perm(t2, t3, q4 >> 16);
    const uint32_t m1 = __byte_perm(l1, h1, sel >> 16);
    lo = (int) __byte_perm(m0, m1, 0x6420);
    hi = (int) __byte_perm(m0, m1, 0x7531);
}

__device__ __forceinline__ int subblock_dp4a_iq4xs_m1(uint4 qv, const int (&xv)[8]) {
    int s = 0, w0, w1;
    soa_iq4nl_table16(qv.x, w0, w1); s = soa_dp4a(w0, xv[0], s); s = soa_dp4a(w1, xv[4], s);
    soa_iq4nl_table16(qv.y, w0, w1); s = soa_dp4a(w0, xv[1], s); s = soa_dp4a(w1, xv[5], s);
    soa_iq4nl_table16(qv.z, w0, w1); s = soa_dp4a(w0, xv[2], s); s = soa_dp4a(w1, xv[6], s);
    soa_iq4nl_table16(qv.w, w0, w1); s = soa_dp4a(w0, xv[3], s); s = soa_dp4a(w1, xv[7], s);
    return s;
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq4xs_gu_smem(
    uint4 qv, const int* __restrict__ s_xq, int lane, int (&sumi)[M]) {
    auto step1 = [&](uint32_t q4, int j) {
        int wl, wh;
        soa_iq4nl_table16(q4, wl, wh);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            sumi[t] = soa_dp4a(wl, base[j * 32], sumi[t]);
            sumi[t] = soa_dp4a(wh, base[(j + 4) * 32], sumi[t]);
        }
    };
    step1(qv.x, 0); step1(qv.y, 1); step1(qv.z, 2); step1(qv.w, 3);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq4xs_u4(
    uint4 qv, const int4* __restrict__ s_xq4, int sb_idx, int sb_stride_u4, int (&sumi)[M]) {
    const int* __restrict__ s_xq = reinterpret_cast<const int*>(s_xq4);
    const int stride_i = sb_stride_u4 << 2;
    const int base_off = sb_idx << 3;
    auto step1 = [&](uint32_t q4, int j) {
        int wl, wh;
        soa_iq4nl_table16(q4, wl, wh);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* p = s_xq + t * stride_i + base_off;
            sumi[t] = soa_dp4a(wl, p[j], sumi[t]);
            sumi[t] = soa_dp4a(wh, p[j + 4], sumi[t]);
        }
    };
    step1(qv.x, 0); step1(qv.y, 1); step1(qv.z, 2); step1(qv.w, 3);
}

template <> struct SoaTraits<23> {
    using GuTile = GateUpSoaTile16_IQ4XS;
    using DnTile = DownSlice8Tile64_IQ4XS;
    using ScaleT = uint32_t;
    static constexpr size_t kBlkBytes = 136u;
    static constexpr int kGridWords = 4;
    static constexpr bool kHasGrid = false;
    __device__ __forceinline__ static const uint4* grid_src4() { return nullptr; }
};
__host__ __device__ inline constexpr bool soa_has_min(int ty) { return ty == 12 || ty == 13; }

template <int T>
__device__ __forceinline__ void soa_load_grid128(uint32_t* __restrict__ s_grid, int tid) {
    if constexpr (!SoaTraits<T>::kHasGrid) {
        (void) s_grid; (void) tid;
        return;
    } else {
        constexpr int kVec4 = SoaTraits<T>::kGridWords / 4;
        const uint4* src = SoaTraits<T>::grid_src4();
        uint4* dst = reinterpret_cast<uint4*>(s_grid);
        if constexpr (kVec4 <= 128) {
            if (tid < kVec4) dst[tid] = __ldg(src + tid);
        } else {
            for (int i = tid; i < kVec4; i += 128) dst[i] = __ldg(src + i);
        }
    }
}

template <int T>
__device__ __forceinline__ float gu_pair_m1(
    const typename SoaTraits<T>::GuTile* Tile, int lr, int lane, int sb,
    const uint32_t* __restrict__ s_grid,
    const int (&rx0)[8], const int (&rx1)[8], float rdx0, float rdx1,
    float rsx0 = 0.0f, float rsx1 = 0.0f) {
    const int ti = lr * 32 + lane;
    if constexpr (T == 12 || T == 13) {
        const uint32_t dmv = (lane < 8) ? __ldcs(Tile->dm + lr * 8 + lane) : 0u;
        const uint32_t dm_sb = (uint32_t) __shfl_sync(0xffffffffu, (int) dmv, sb);
        const float d_sb    = __half2float(__ushort_as_half((uint16_t) (dm_sb & 0xFFFFu)));
        const float dmin_sb = __half2float(__ushort_as_half((uint16_t) (dm_sb >> 16)));
        const uint4 qv0 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_ev) + ti);
        const uint4 qv1 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_od) + ti);
        const uint32_t sc24 = (uint32_t) __ldcs(Tile->sc_lo + ti) | ((uint32_t) __ldcs(Tile->sc_hi + ti) << 16);
        int s0, s1;
        if constexpr (T == 12) {
            s0 = subblock_dp4a_q4k_m1(qv0, rx0);
            s1 = subblock_dp4a_q4k_m1(qv1, rx1);
        } else {
            const uint2 qhv = __ldcs(reinterpret_cast<const uint2*>(Tile->qh) + ti);
            s0 = subblock_dp4a_q5k_m1(qv0, qhv.x, rx0);
            s1 = subblock_dp4a_q5k_m1(qv1, qhv.y, rx1);
        }
        const int sc0 = (int) (sc24 & 63u),        m0 = (int) ((sc24 >> 6) & 63u);
        const int sc1 = (int) ((sc24 >> 12) & 63u), m1 = (int) ((sc24 >> 18) & 63u);
        const float sum_d = rdx0 * (float) (s0 * sc0) + rdx1 * (float) (s1 * sc1);
        const float sum_m = rsx0 * (float) m0 + rsx1 * (float) m1;
        return d_sb * sum_d - dmin_sb * sum_m;
    } else if constexpr (T == 14) {
        const uint16_t dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
        const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
        const uint32_t sc32 = __ldcs(Tile->scales + ti);
        const uint4 ql0 = __ldcs(reinterpret_cast<const uint4*>(Tile->ql_ev) + ti);
        const uint2 qh0 = __ldcs(reinterpret_cast<const uint2*>(Tile->qh_ev) + ti);
        int s0_lo, s0_hi, s1_lo, s1_hi;
        subblock_dp4a_q6k_m1(ql0, qh0, rx0, s0_lo, s0_hi);
        const uint4 ql1 = __ldcs(reinterpret_cast<const uint4*>(Tile->ql_od) + ti);
        const uint2 qh1 = __ldcs(reinterpret_cast<const uint2*>(Tile->qh_od) + ti);
        subblock_dp4a_q6k_m1(ql1, qh1, rx1, s1_lo, s1_hi);
        const int sc00 = (int) (int8_t) (sc32 & 0xFFu);
        const int sc01 = (int) (int8_t) ((sc32 >> 8) & 0xFFu);
        const int sc10 = (int) (int8_t) ((sc32 >> 16) & 0xFFu);
        const int sc11 = (int) (int8_t) ((sc32 >> 24) & 0xFFu);
        return d_sb * (rdx0 * (float) (s0_lo * sc00 + s0_hi * sc01) +
                       rdx1 * (float) (s1_lo * sc10 + s1_hi * sc11));
    } else if constexpr (T == 8) {
        const uint32_t d2 = __ldcs(Tile->d2 + ti);
        const float d0 = __half2float(__ushort_as_half((uint16_t) (d2 & 0xFFFFu)));
        const float d1 = __half2float(__ushort_as_half((uint16_t) (d2 >> 16)));
        const uint4 q00 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_ev0) + ti);
        const uint4 q01 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_ev1) + ti);
        const int s0 = subblock_dp4a_q8_m1(q00, q01, rx0);
        const uint4 q10 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_od0) + ti);
        const uint4 q11 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_od1) + ti);
        const int s1 = subblock_dp4a_q8_m1(q10, q11, rx1);
        return d0 * rdx0 * (float) s0 + d1 * rdx1 * (float) s1;
    } else if constexpr (T == 23) {
        const uint32_t dshv = (lane < 8) ? __ldcs(Tile->d_sh + lr * 8 + lane) : 0u;
        const uint32_t d_sh = (uint32_t) __shfl_sync(0xffffffffu, (int) dshv, sb);
        const float d_sb = __half2float(__ushort_as_half((uint16_t) (d_sh & 0xFFFFu)));
        const uint32_t sc_l = (uint32_t) __ldcs(Tile->scales_l + ti);
        const uint32_t sh4  = (d_sh >> (16 + 4 * (lane & 3))) & 0xFu;
        const int ls0 = (int) ((sc_l & 0xFu) | ((sh4 & 3u) << 4)) - 32;
        const int ls1 = (int) ((sc_l >> 4)   | ((sh4 & 0xCu) << 2)) - 32;
        const uint4 q0 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_ev) + ti);
        const int s0 = subblock_dp4a_iq4xs_m1(q0, rx0);
        const uint4 q1 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_od) + ti);
        const int s1 = subblock_dp4a_iq4xs_m1(q1, rx1);
        return d_sb * (rdx0 * (float) (s0 * ls0) + rdx1 * (float) (s1 * ls1));
    } else if constexpr (T == 11) {
        const uint16_t dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
        const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
        const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + ti);
        const uint2 hv = __ldcs(reinterpret_cast<const uint2*>(Tile->hm) + ti);
        const uint32_t sc24 = (uint32_t) __ldcs(Tile->sc_lo + ti) | ((uint32_t) __ldcs(Tile->sc_hi + ti) << 16);
        int s0_lo, s0_hi, s1_lo, s1_hi;
        subblock_dp4a_q3k_m1(qv.x, qv.y, hv.x, rx0, s0_lo, s0_hi);
        subblock_dp4a_q3k_m1(qv.z, qv.w, hv.y, rx1, s1_lo, s1_hi);
        const int sc00 = (int) (sc24 & 63u) - 32;
        const int sc01 = (int) ((sc24 >> 6) & 63u) - 32;
        const int sc10 = (int) ((sc24 >> 12) & 63u) - 32;
        const int sc11 = (int) ((sc24 >> 18) & 63u) - 32;
        return d_sb * (rdx0 * (float) (s0_lo * sc00 + s0_hi * sc01) +
                       rdx1 * (float) (s1_lo * sc10 + s1_hi * sc11));
    } else {
        const uint16_t dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
        const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
        if constexpr (T == 21) {
            const uint4    qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + ti);
            const uint2    sv = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + ti);
            const uint16_t qh = __ldcs(Tile->qh     + ti);
            const uint8_t  sc = __ldcs(Tile->scales + ti);
            const int s0 = subblock_dp4a_iq3s_m1(qv.x, qv.y, sv.x, qh & 0xFFu, s_grid, rx0);
            const int s1 = subblock_dp4a_iq3s_m1(qv.z, qv.w, sv.y, qh >> 8,    s_grid, rx1);
            return d_sb * ((float)(1 + 2 * (int)(sc & 0xFu)) * rdx0 * (float) s0 +
                           (float)(1 + 2 * (int)(sc >> 4))   * rdx1 * (float) s1);
        } else if constexpr (T == 18) {
            const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + ti);
            const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(Tile->ss) + ti);
            const int s0 = subblock_dp4a_iq3xxs_m1(qv.x, qv.y, sv.x, s_grid, rx0);
            const int s1 = subblock_dp4a_iq3xxs_m1(qv.z, qv.w, sv.y, s_grid, rx1);
            return d_sb * 0.25f * ((float)(1 + 2 * (int)(sv.x >> 28)) * rdx0 * (float) s0 +
                                   (float)(1 + 2 * (int)(sv.y >> 28)) * rdx1 * (float) s1);
        } else if constexpr (T == 16) {
            const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + ti);
            const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
            const int s0 = subblock_dp4a_iq2xxs_m1(qv.x, qv.y, g2, rx0);
            const int s1 = subblock_dp4a_iq2xxs_m1(qv.z, qv.w, g2, rx1);
            const int q0 = (s0 * ((int)(qv.y >> 27) | 1)) / 8;
            const int q1 = (s1 * ((int)(qv.w >> 27) | 1)) / 8;
            return d_sb * (rdx0 * (float) q0 + rdx1 * (float) q1);
        } else if constexpr (T == 17) {
            const uint4    qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + ti);
            const uint16_t sc16 = __ldcs(Tile->scales + ti);
            const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
            int s0_lo = 0, s0_hi = 0, s1_lo = 0, s1_hi = 0;
            subblock_dp4a_iq2xs_m1(qv.x, qv.y, g2, rx0, s0_lo, s0_hi);
            subblock_dp4a_iq2xs_m1(qv.z, qv.w, g2, rx1, s1_lo, s1_hi);
            const int sc0 = (int)(sc16 & 0xFFu), sc1 = (int)(sc16 >> 8);
            const int q0 = (s0_lo * (sc0 & 0xF) + s0_hi * (sc0 >> 4) + (s0_lo + s0_hi) / 2) / 4;
            const int q1 = (s1_lo * (sc1 & 0xF) + s1_hi * (sc1 >> 4) + (s1_lo + s1_hi) / 2) / 4;
            return d_sb * (rdx0 * (float) q0 + rdx1 * (float) q1);
        } else {
            const uint2    qs2  = __ldcs(reinterpret_cast<const uint2*>(Tile->qs) + ti);
            const uint2    sg2  = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + ti);
            const uint16_t qh16 = __ldcs(Tile->qh     + ti);
            const uint16_t sc16 = __ldcs(Tile->scales + ti);
            const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
            int s0_lo = 0, s0_hi = 0, s1_lo = 0, s1_hi = 0;
            subblock_dp4a_iq2s_m1(qs2.x, sg2.x, qh16 & 0xFFu, g2, rx0, s0_lo, s0_hi);
            subblock_dp4a_iq2s_m1(qs2.y, sg2.y, qh16 >> 8,    g2, rx1, s1_lo, s1_hi);
            const int sc0 = (int)(sc16 & 0xFFu), sc1 = (int)(sc16 >> 8);
            const int q0 = (s0_lo * (sc0 & 0xF) + s0_hi * (sc0 >> 4) + (s0_lo + s0_hi) / 2) / 4;
            const int q1 = (s1_lo * (sc1 & 0xF) + s1_hi * (sc1 >> 4) + (s1_lo + s1_hi) / 2) / 4;
            return d_sb * (rdx0 * (float) q0 + rdx1 * (float) q1);
        }
    }
}

// SHALE_V08_TP2_PHASE3_STEP3B: Fused Single-SMEM-Read Q4_K (T=12) Gate+Up helper (2x fewer SMEM loads, 0 intermediate s_h_buf roundtrip, 0 spill)
template <int M>
__device__ __forceinline__ void subblock_dp4a_q4k_gu_smem_pair(
    uint4 qg, uint4 qu, const int* __restrict__ s_xq, int lane,
    int (&sumg)[M], int (&sumu)[M]) {
    auto step2 = [&](uint32_t g0, uint32_t g1, uint32_t u0, uint32_t u1, int base_j) {
        const int wg0 = (int) (g0 & 0x0F0F0F0Fu);
        const int wg1 = (int) ((g0 >> 4) & 0x0F0F0F0Fu);
        const int wg2 = (int) (g1 & 0x0F0F0F0Fu);
        const int wg3 = (int) ((g1 >> 4) & 0x0F0F0F0Fu);
        const int wu0 = (int) (u0 & 0x0F0F0F0Fu);
        const int wu1 = (int) ((u0 >> 4) & 0x0F0F0F0Fu);
        const int wu2 = (int) (u1 & 0x0F0F0F0Fu);
        const int wu3 = (int) ((u1 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            const int x0 = base[(base_j + 0) * 32];
            const int x1 = base[(base_j + 1) * 32];
            const int x2 = base[(base_j + 2) * 32];
            const int x3 = base[(base_j + 3) * 32];
            sumg[t] = soa_dp4a(wg0, x0, sumg[t]);
            sumu[t] = soa_dp4a(wu0, x0, sumu[t]);
            sumg[t] = soa_dp4a(wg1, x1, sumg[t]);
            sumu[t] = soa_dp4a(wu1, x1, sumu[t]);
            sumg[t] = soa_dp4a(wg2, x2, sumg[t]);
            sumu[t] = soa_dp4a(wu2, x2, sumu[t]);
            sumg[t] = soa_dp4a(wg3, x3, sumg[t]);
            sumu[t] = soa_dp4a(wu3, x3, sumu[t]);
        }
    };
    step2(qg.x, qg.y, qu.x, qu.y, 0);
    step2(qg.z, qg.w, qu.z, qu.w, 4);
}

template <int M>
__device__ __forceinline__ void gu_pair_smem_fused_q4k(
    const GateUpSoaTile16_Q4K* Tg, const GateUpSoaTile16_Q4K* Tu, int lr, int lane, int sb, int b0, int b1,
    const int* __restrict__ s_xq, const float* __restrict__ s_dx, int dx_stride,
    const float* __restrict__ s_sx, float (&out_g)[M], float (&out_u)[M]) {
    const int ti = lr * 32 + lane;
    const uint32_t dmv_g = (lane < 8) ? __ldcs(Tg->dm + lr * 8 + lane) : 0u;
    const uint32_t dmv_u = (lane < 8) ? __ldcs(Tu->dm + lr * 8 + lane) : 0u;
    const uint4 qg0 = __ldcs(reinterpret_cast<const uint4*>(Tg->qs_ev) + ti);
    const uint4 qu0 = __ldcs(reinterpret_cast<const uint4*>(Tu->qs_ev) + ti);
    const uint32_t scg = (uint32_t) __ldcs(Tg->sc_lo + ti) | ((uint32_t) __ldcs(Tg->sc_hi + ti) << 16);
    const uint32_t scu = (uint32_t) __ldcs(Tu->sc_lo + ti) | ((uint32_t) __ldcs(Tu->sc_hi + ti) << 16);

    const uint32_t dm_g = (uint32_t) __shfl_sync(0xffffffffu, (int) dmv_g, sb);
    const uint32_t dm_u = (uint32_t) __shfl_sync(0xffffffffu, (int) dmv_u, sb);
    const float d_g    = __half2float(__ushort_as_half((uint16_t) (dm_g & 0xFFFFu)));
    const float dmin_g = __half2float(__ushort_as_half((uint16_t) (dm_g >> 16)));
    const float d_u    = __half2float(__ushort_as_half((uint16_t) (dm_u & 0xFFFFu)));
    const float dmin_u = __half2float(__ushort_as_half((uint16_t) (dm_u >> 16)));

    int sg0[M] = {}, su0[M] = {};
    subblock_dp4a_q4k_gu_smem_pair<M>(qg0, qu0, s_xq, lane, sg0, su0);

    const uint4 qg1 = __ldcs(reinterpret_cast<const uint4*>(Tg->qs_od) + ti);
    const uint4 qu1 = __ldcs(reinterpret_cast<const uint4*>(Tu->qs_od) + ti);
    int sg1[M] = {}, su1[M] = {};
    subblock_dp4a_q4k_gu_smem_pair<M>(qg1, qu1, s_xq + 256, lane, sg1, su1);

    const float dwg0 = d_g * (float) (scg & 63u),        mwg0 = dmin_g * (float) ((scg >> 6) & 63u);
    const float dwg1 = d_g * (float) ((scg >> 12) & 63u), mwg1 = dmin_g * (float) ((scg >> 18) & 63u);
    const float dwu0 = d_u * (float) (scu & 63u),        mwu0 = dmin_u * (float) ((scu >> 6) & 63u);
    const float dwu1 = d_u * (float) ((scu >> 12) & 63u), mwu1 = dmin_u * (float) ((scu >> 18) & 63u);

#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float dx0 = s_dx[t * dx_stride + b0];
        const float dx1 = s_dx[t * dx_stride + b1];
        const float sx0 = s_sx[t * dx_stride + b0];
        const float sx1 = s_sx[t * dx_stride + b1];
        out_g[t] = fmaf(dwg0 * dx0, (float) sg0[t], -mwg0 * sx0) + fmaf(dwg1 * dx1, (float) sg1[t], -mwg1 * sx1);
        out_u[t] = fmaf(dwu0 * dx0, (float) su0[t], -mwu0 * sx0) + fmaf(dwu1 * dx1, (float) su1[t], -mwu1 * sx1);
    }
}

// SHALE_V082_Q6K_Q80_SOA_MOE_V3: Single-SMEM-Read Fused Gate+Up for Q5_K (T=13, 32/40 layers of v4_q6k!)
template <int M>
__device__ __forceinline__ void subblock_dp4a_q5k_gu_smem_pair(
    uint4 qg, uint32_t qhg, uint4 qu, uint32_t qhu, const int* __restrict__ s_xq, int lane,
    int (&sumg)[M], int (&sumu)[M]) {
    auto step2 = [&](uint32_t g0, uint32_t g1, uint32_t u0, uint32_t u1, int base_j,
                     uint32_t hg0, uint32_t hg1, uint32_t hg2, uint32_t hg3,
                     uint32_t hu0, uint32_t hu1, uint32_t hu2, uint32_t hu3) {
        const int wg0 = (int) ((g0 & 0x0F0F0F0Fu)        | hg0);
        const int wg1 = (int) (((g0 >> 4) & 0x0F0F0F0Fu) | hg1);
        const int wg2 = (int) ((g1 & 0x0F0F0F0Fu)        | hg2);
        const int wg3 = (int) (((g1 >> 4) & 0x0F0F0F0Fu) | hg3);
        const int wu0 = (int) ((u0 & 0x0F0F0F0Fu)        | hu0);
        const int wu1 = (int) (((u0 >> 4) & 0x0F0F0F0Fu) | hu1);
        const int wu2 = (int) ((u1 & 0x0F0F0F0Fu)        | hu2);
        const int wu3 = (int) (((u1 >> 4) & 0x0F0F0F0Fu) | hu3);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            const int x0 = base[(base_j + 0) * 32];
            const int x1 = base[(base_j + 1) * 32];
            const int x2 = base[(base_j + 2) * 32];
            const int x3 = base[(base_j + 3) * 32];
            sumg[t] = soa_dp4a(wg0, x0, sumg[t]);
            sumu[t] = soa_dp4a(wu0, x0, sumu[t]);
            sumg[t] = soa_dp4a(wg1, x1, sumg[t]);
            sumu[t] = soa_dp4a(wu1, x1, sumu[t]);
            sumg[t] = soa_dp4a(wg2, x2, sumg[t]);
            sumu[t] = soa_dp4a(wu2, x2, sumu[t]);
            sumg[t] = soa_dp4a(wg3, x3, sumg[t]);
            sumu[t] = soa_dp4a(wu3, x3, sumu[t]);
        }
    };
    step2(qg.x, qg.y, qu.x, qu.y, 0,
          (qhg << 4) & 0x10101010u, (qhg << 3) & 0x10101010u, (qhg << 2) & 0x10101010u, (qhg << 1) & 0x10101010u,
          (qhu << 4) & 0x10101010u, (qhu << 3) & 0x10101010u, (qhu << 2) & 0x10101010u, (qhu << 1) & 0x10101010u);
    step2(qg.z, qg.w, qu.z, qu.w, 4,
           qhg       & 0x10101010u, (qhg >> 1) & 0x10101010u, (qhg >> 2) & 0x10101010u, (qhg >> 3) & 0x10101010u,
           qhu       & 0x10101010u, (qhu >> 1) & 0x10101010u, (qhu >> 2) & 0x10101010u, (qhu >> 3) & 0x10101010u);
}

template <int M>
__device__ __forceinline__ void gu_pair_smem_fused_q5k(
    const GateUpSoaTile16_Q5K* Tg, const GateUpSoaTile16_Q5K* Tu, int lr, int lane, int sb, int b0, int b1,
    const int* __restrict__ s_xq, const float* __restrict__ s_dx, int dx_stride,
    const float* __restrict__ s_sx, float (&out_g)[M], float (&out_u)[M]) {
    const int ti = lr * 32 + lane;
    const uint32_t dmv_g = (lane < 8) ? __ldcs(Tg->dm + lr * 8 + lane) : 0u;
    const uint32_t dmv_u = (lane < 8) ? __ldcs(Tu->dm + lr * 8 + lane) : 0u;
    const uint4 qg0 = __ldcs(reinterpret_cast<const uint4*>(Tg->qs_ev) + ti);
    const uint4 qu0 = __ldcs(reinterpret_cast<const uint4*>(Tu->qs_ev) + ti);
    const uint2 qhg = __ldcs(reinterpret_cast<const uint2*>(Tg->qh) + ti);
    const uint2 qhu = __ldcs(reinterpret_cast<const uint2*>(Tu->qh) + ti);
    const uint32_t scg = (uint32_t) __ldcs(Tg->sc_lo + ti) | ((uint32_t) __ldcs(Tg->sc_hi + ti) << 16);
    const uint32_t scu = (uint32_t) __ldcs(Tu->sc_lo + ti) | ((uint32_t) __ldcs(Tu->sc_hi + ti) << 16);

    const uint32_t dm_g = (uint32_t) __shfl_sync(0xffffffffu, (int) dmv_g, sb);
    const uint32_t dm_u = (uint32_t) __shfl_sync(0xffffffffu, (int) dmv_u, sb);
    const float d_g    = __half2float(__ushort_as_half((uint16_t) (dm_g & 0xFFFFu)));
    const float dmin_g = __half2float(__ushort_as_half((uint16_t) (dm_g >> 16)));
    const float d_u    = __half2float(__ushort_as_half((uint16_t) (dm_u & 0xFFFFu)));
    const float dmin_u = __half2float(__ushort_as_half((uint16_t) (dm_u >> 16)));

    int sg[M] = {}, su[M] = {};
    subblock_dp4a_q5k_gu_smem_pair<M>(qg0, qhg.x, qu0, qhu.x, s_xq, lane, sg, su);
    const float dwg0 = d_g * (float) (scg & 63u), mwg0 = dmin_g * (float) ((scg >> 6) & 63u);
    const float dwu0 = d_u * (float) (scu & 63u), mwu0 = dmin_u * (float) ((scu >> 6) & 63u);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float dx0 = s_dx[t * dx_stride + b0];
        const float sx0 = s_sx[t * dx_stride + b0];
        out_g[t] = fmaf(dwg0 * dx0, (float) sg[t], -mwg0 * sx0);
        out_u[t] = fmaf(dwu0 * dx0, (float) su[t], -mwu0 * sx0);
        sg[t] = 0; su[t] = 0;
    }

    const uint4 qg1 = __ldcs(reinterpret_cast<const uint4*>(Tg->qs_od) + ti);
    const uint4 qu1 = __ldcs(reinterpret_cast<const uint4*>(Tu->qs_od) + ti);
    subblock_dp4a_q5k_gu_smem_pair<M>(qg1, qhg.y, qu1, qhu.y, s_xq + 256, lane, sg, su);
    const float dwg1 = d_g * (float) ((scg >> 12) & 63u), mwg1 = dmin_g * (float) ((scg >> 18) & 63u);
    const float dwu1 = d_u * (float) ((scu >> 12) & 63u), mwu1 = dmin_u * (float) ((scu >> 18) & 63u);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float dx1 = s_dx[t * dx_stride + b1];
        const float sx1 = s_sx[t * dx_stride + b1];
        out_g[t] += fmaf(dwg1 * dx1, (float) sg[t], -mwg1 * sx1);
        out_u[t] += fmaf(dwu1 * dx1, (float) su[t], -mwu1 * sx1);
    }
}

// SHALE_V082_Q6K_Q80_SOA_MOE_V3: Single-SMEM-Read Quarter-Block Fused Gate+Up for Q6_K (T=14, 100% bit-exact, ultra-low reg, 0-spill!)
template <int M>
__device__ __forceinline__ void subblock_dp4a_q6k_q16_gu_smem_pair(
    uint32_t g0, uint32_t g1, uint32_t hg, uint32_t u0, uint32_t u1, uint32_t hu,
    const int* __restrict__ s_xq, int lane, int base_j, int (&sumg)[M], int (&sumu)[M]) {
    const int wg0 = q6k_sub32((g0 & 0x0F0F0F0Fu)        | ((hg << 4) & 0x30303030u));
    const int wg1 = q6k_sub32(((g0 >> 4) & 0x0F0F0F0Fu) | ((hg << 2) & 0x30303030u));
    const int wg2 = q6k_sub32((g1 & 0x0F0F0F0Fu)        | ( hg       & 0x30303030u));
    const int wg3 = q6k_sub32(((g1 >> 4) & 0x0F0F0F0Fu) | ((hg >> 2) & 0x30303030u));
    const int wu0 = q6k_sub32((u0 & 0x0F0F0F0Fu)        | ((hu << 4) & 0x30303030u));
    const int wu1 = q6k_sub32(((u0 >> 4) & 0x0F0F0F0Fu) | ((hu << 2) & 0x30303030u));
    const int wu2 = q6k_sub32((u1 & 0x0F0F0F0Fu)        | ( hu       & 0x30303030u));
    const int wu3 = q6k_sub32(((u1 >> 4) & 0x0F0F0F0Fu) | ((hu >> 2) & 0x30303030u));
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const int* base = s_xq + t * 512 + lane;
        const int x0 = base[(base_j + 0) * 32];
        const int x1 = base[(base_j + 1) * 32];
        const int x2 = base[(base_j + 2) * 32];
        const int x3 = base[(base_j + 3) * 32];
        sumg[t] = soa_dp4a(wg0, x0, sumg[t]);
        sumu[t] = soa_dp4a(wu0, x0, sumu[t]);
        sumg[t] = soa_dp4a(wg1, x1, sumg[t]);
        sumu[t] = soa_dp4a(wu1, x1, sumu[t]);
        sumg[t] = soa_dp4a(wg2, x2, sumg[t]);
        sumu[t] = soa_dp4a(wu2, x2, sumu[t]);
        sumg[t] = soa_dp4a(wg3, x3, sumg[t]);
        sumu[t] = soa_dp4a(wu3, x3, sumu[t]);
    }
}

template <int M>
__device__ __forceinline__ void gu_pair_smem_fused_q6k(
    const GateUpSoaTile16_Q6K* Tg, const GateUpSoaTile16_Q6K* Tu, int lr, int lane, int sb, int b0, int b1,
    const int* __restrict__ s_xq, const float* __restrict__ s_dx, int dx_stride,
    float (&out_g)[M], float (&out_u)[M]) {
    const int ti = lr * 32 + lane;
    const uint16_t dv_g = (lane < 8) ? __ldcs(Tg->d + lr * 8 + lane) : 0;
    const uint16_t dv_u = (lane < 8) ? __ldcs(Tu->d + lr * 8 + lane) : 0;
    const uint32_t scg = __ldcs(Tg->scales + ti);
    const uint32_t scu = __ldcs(Tu->scales + ti);
    const float d_g = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv_g, sb)));
    const float d_u = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv_u, sb)));

    {
        const uint4 qlg0 = __ldcs(reinterpret_cast<const uint4*>(Tg->ql_ev) + ti);
        const uint2 qhg0 = __ldcs(reinterpret_cast<const uint2*>(Tg->qh_ev) + ti);
        const uint4 qlu0 = __ldcs(reinterpret_cast<const uint4*>(Tu->ql_ev) + ti);
        const uint2 qhu0 = __ldcs(reinterpret_cast<const uint2*>(Tu->qh_ev) + ti);
        int sg[M] = {}, su[M] = {}, ag[M], au[M];
        subblock_dp4a_q6k_q16_gu_smem_pair<M>(qlg0.x, qlg0.y, qhg0.x, qlu0.x, qlu0.y, qhu0.x, s_xq, lane, 0, sg, su);
        const int scg00 = (int) (int8_t) (scg & 0xFFu), scu00 = (int) (int8_t) (scu & 0xFFu);
#pragma unroll
        for (int t = 0; t < M; ++t) { ag[t] = sg[t] * scg00; au[t] = su[t] * scu00; sg[t] = 0; su[t] = 0; }
        subblock_dp4a_q6k_q16_gu_smem_pair<M>(qlg0.z, qlg0.w, qhg0.y, qlu0.z, qlu0.w, qhu0.y, s_xq, lane, 4, sg, su);
        const int scg01 = (int) (int8_t) ((scg >> 8) & 0xFFu), scu01 = (int) (int8_t) ((scu >> 8) & 0xFFu);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float dx0 = s_dx[t * dx_stride + b0];
            out_g[t] = dx0 * (float) (ag[t] + sg[t] * scg01);
            out_u[t] = dx0 * (float) (au[t] + su[t] * scu01);
        }
    }
    {
        const uint4 qlg1 = __ldcs(reinterpret_cast<const uint4*>(Tg->ql_od) + ti);
        const uint2 qhg1 = __ldcs(reinterpret_cast<const uint2*>(Tg->qh_od) + ti);
        const uint4 qlu1 = __ldcs(reinterpret_cast<const uint4*>(Tu->ql_od) + ti);
        const uint2 qhu1 = __ldcs(reinterpret_cast<const uint2*>(Tu->qh_od) + ti);
        int sg[M] = {}, su[M] = {}, ag[M], au[M];
        subblock_dp4a_q6k_q16_gu_smem_pair<M>(qlg1.x, qlg1.y, qhg1.x, qlu1.x, qlu1.y, qhu1.x, s_xq + 256, lane, 0, sg, su);
        const int scg10 = (int) (int8_t) ((scg >> 16) & 0xFFu), scu10 = (int) (int8_t) ((scu >> 16) & 0xFFu);
#pragma unroll
        for (int t = 0; t < M; ++t) { ag[t] = sg[t] * scg10; au[t] = su[t] * scu10; sg[t] = 0; su[t] = 0; }
        subblock_dp4a_q6k_q16_gu_smem_pair<M>(qlg1.z, qlg1.w, qhg1.y, qlu1.z, qlu1.w, qhu1.y, s_xq + 256, lane, 4, sg, su);
        const int scg11 = (int) (int8_t) ((scg >> 24) & 0xFFu), scu11 = (int) (int8_t) ((scu >> 24) & 0xFFu);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float dx1 = s_dx[t * dx_stride + b1];
            out_g[t] = d_g * (out_g[t] + dx1 * (float) (ag[t] + sg[t] * scg11));
            out_u[t] = d_u * (out_u[t] + dx1 * (float) (au[t] + su[t] * scu11));
        }
    }
}

// SHALE_V082_IQ4XS_SOA_MOE_V1: Single-SMEM-Read Fused Gate+Up for IQ4_XS (T=23, 32/40 layers of GSQ-RCO-Q4_K_S!)
template <int M>
__device__ __forceinline__ void subblock_dp4a_iq4xs_gu_smem_pair(
    uint4 qg, uint4 qu, const int* __restrict__ s_xq, int lane, int (&sumg)[M], int (&sumu)[M]) {
    auto step1 = [&](uint32_t g4, uint32_t u4, int j) {
        int wgl, wgh, wul, wuh;
        soa_iq4nl_table16(g4, wgl, wgh);
        soa_iq4nl_table16(u4, wul, wuh);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            const int xl = base[j * 32];
            const int xh = base[(j + 4) * 32];
            sumg[t] = soa_dp4a(wgl, xl, sumg[t]);
            sumu[t] = soa_dp4a(wul, xl, sumu[t]);
            sumg[t] = soa_dp4a(wgh, xh, sumg[t]);
            sumu[t] = soa_dp4a(wuh, xh, sumu[t]);
        }
    };
    step1(qg.x, qu.x, 0); step1(qg.y, qu.y, 1); step1(qg.z, qu.z, 2); step1(qg.w, qu.w, 3);
}

template <int M>
__device__ __forceinline__ void gu_pair_smem_fused_iq4xs(
    const GateUpSoaTile16_IQ4XS* Tg, const GateUpSoaTile16_IQ4XS* Tu, int lr, int lane, int sb, int b0, int b1,
    const int* __restrict__ s_xq, const float* __restrict__ s_dx, int dx_stride,
    float (&out_g)[M], float (&out_u)[M]) {
    const int ti = lr * 32 + lane;
    const uint32_t dshv_g = (lane < 8) ? __ldcs(Tg->d_sh + lr * 8 + lane) : 0u;
    const uint32_t dshv_u = (lane < 8) ? __ldcs(Tu->d_sh + lr * 8 + lane) : 0u;
    const uint4 qg0 = __ldcs(reinterpret_cast<const uint4*>(Tg->qs_ev) + ti);
    const uint4 qu0 = __ldcs(reinterpret_cast<const uint4*>(Tu->qs_ev) + ti);
    const uint32_t scl_g = (uint32_t) __ldcs(Tg->scales_l + ti);
    const uint32_t scl_u = (uint32_t) __ldcs(Tu->scales_l + ti);

    const uint32_t dsh_g = (uint32_t) __shfl_sync(0xffffffffu, (int) dshv_g, sb);
    const uint32_t dsh_u = (uint32_t) __shfl_sync(0xffffffffu, (int) dshv_u, sb);
    const float d_g = __half2float(__ushort_as_half((uint16_t) (dsh_g & 0xFFFFu)));
    const float d_u = __half2float(__ushort_as_half((uint16_t) (dsh_u & 0xFFFFu)));
    const int pair_sh = 16 + 4 * (lane & 3);
    const uint32_t sh4_g = (dsh_g >> pair_sh) & 0xFu;
    const uint32_t sh4_u = (dsh_u >> pair_sh) & 0xFu;

    int sg[M] = {}, su[M] = {};
    subblock_dp4a_iq4xs_gu_smem_pair<M>(qg0, qu0, s_xq, lane, sg, su);
    const float dg0 = d_g * (float) ((int) ((scl_g & 0xFu) | ((sh4_g & 3u) << 4)) - 32);
    const float du0 = d_u * (float) ((int) ((scl_u & 0xFu) | ((sh4_u & 3u) << 4)) - 32);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float dx0 = s_dx[t * dx_stride + b0];
        out_g[t] = dg0 * dx0 * (float) sg[t];
        out_u[t] = du0 * dx0 * (float) su[t];
        sg[t] = 0; su[t] = 0;
    }

    const uint4 qg1 = __ldcs(reinterpret_cast<const uint4*>(Tg->qs_od) + ti);
    const uint4 qu1 = __ldcs(reinterpret_cast<const uint4*>(Tu->qs_od) + ti);
    subblock_dp4a_iq4xs_gu_smem_pair<M>(qg1, qu1, s_xq + 256, lane, sg, su);
    const float dg1 = d_g * (float) ((int) ((scl_g >> 4) | ((sh4_g & 0xCu) << 2)) - 32);
    const float du1 = d_u * (float) ((int) ((scl_u >> 4) | ((sh4_u & 0xCu) << 2)) - 32);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float dx1 = s_dx[t * dx_stride + b1];
        out_g[t] = fmaf(dg1 * dx1, (float) sg[t], out_g[t]);
        out_u[t] = fmaf(du1 * dx1, (float) su[t], out_u[t]);
    }
}

template <int T, int M>
__device__ __forceinline__ void gu_pair_smem(
    const typename SoaTraits<T>::GuTile* Tile, int lr, int lane, int sb, int b0, int b1,
    const uint32_t* __restrict__ s_grid, const int* __restrict__ s_xq, const float* __restrict__ s_dx,
    int dx_stride, float (&out)[M], const float* __restrict__ s_sx = nullptr) {
    const int ti = lr * 32 + lane;
    if constexpr (T == 12 || T == 13) {
        const uint32_t dmv = (lane < 8) ? __ldcs(Tile->dm + lr * 8 + lane) : 0u;
        const uint32_t dm_sb = (uint32_t) __shfl_sync(0xffffffffu, (int) dmv, sb);
        const float d_sb    = __half2float(__ushort_as_half((uint16_t) (dm_sb & 0xFFFFu)));
        const float dmin_sb = __half2float(__ushort_as_half((uint16_t) (dm_sb >> 16)));
        const uint4 qv0 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_ev) + ti);
        const uint4 qv1 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_od) + ti);
        const uint32_t sc24 = (uint32_t) __ldcs(Tile->sc_lo + ti) | ((uint32_t) __ldcs(Tile->sc_hi + ti) << 16);
        const float dw0 = d_sb * (float) (sc24 & 63u);
        const float mw0 = dmin_sb * (float) ((sc24 >> 6) & 63u);
        const float dw1 = d_sb * (float) ((sc24 >> 12) & 63u);
        const float mw1 = dmin_sb * (float) ((sc24 >> 18) & 63u);
        if constexpr (T == 12) {
            int s0[M] = {}, s1[M] = {};
            subblock_dp4a_q4k_gu_smem<M>(qv0, s_xq,       lane, s0);
            subblock_dp4a_q4k_gu_smem<M>(qv1, s_xq + 256, lane, s1);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = (dw0 * s_dx[t * dx_stride + b0] * (float) s0[t] - mw0 * s_sx[t * dx_stride + b0]) +
                         (dw1 * s_dx[t * dx_stride + b1] * (float) s1[t] - mw1 * s_sx[t * dx_stride + b1]);
            }
        } else {
            const uint2 qhv = __ldcs(reinterpret_cast<const uint2*>(Tile->qh) + ti);
            int s[M] = {};
            subblock_dp4a_q5k_gu_smem<M>(qv0, qhv.x, s_xq, lane, s);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = dw0 * s_dx[t * dx_stride + b0] * (float) s[t] - mw0 * s_sx[t * dx_stride + b0];
                s[t] = 0;
            }
            subblock_dp4a_q5k_gu_smem<M>(qv1, qhv.y, s_xq + 256, lane, s);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] += dw1 * s_dx[t * dx_stride + b1] * (float) s[t] - mw1 * s_sx[t * dx_stride + b1];
            }
        }
        return;
    } else if constexpr (T == 14) {
        const uint16_t dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
        const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
        const uint32_t sc32 = __ldcs(Tile->scales + ti);
        const int sc00 = (int) (int8_t) (sc32 & 0xFFu);
        const int sc01 = (int) (int8_t) ((sc32 >> 8) & 0xFFu);
        int s_lo[M] = {}, s_hi[M] = {};
        {
            const uint4 ql0 = __ldcs(reinterpret_cast<const uint4*>(Tile->ql_ev) + ti);
            const uint2 qh0 = __ldcs(reinterpret_cast<const uint2*>(Tile->qh_ev) + ti);
            subblock_dp4a_q6k_gu_smem<M>(ql0, qh0, s_xq, lane, s_lo, s_hi);
        }
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = s_dx[t * dx_stride + b0] * (float) (s_lo[t] * sc00 + s_hi[t] * sc01);
            s_lo[t] = 0; s_hi[t] = 0;
        }
        const int sc10 = (int) (int8_t) ((sc32 >> 16) & 0xFFu);
        const int sc11 = (int) (int8_t) ((sc32 >> 24) & 0xFFu);
        {
            const uint4 ql1 = __ldcs(reinterpret_cast<const uint4*>(Tile->ql_od) + ti);
            const uint2 qh1 = __ldcs(reinterpret_cast<const uint2*>(Tile->qh_od) + ti);
            subblock_dp4a_q6k_gu_smem<M>(ql1, qh1, s_xq + 256, lane, s_lo, s_hi);
        }
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = d_sb * (out[t] + s_dx[t * dx_stride + b1] * (float) (s_lo[t] * sc10 + s_hi[t] * sc11));
        }
        return;
    } else if constexpr (T == 8) {
        const uint32_t d2 = __ldcs(Tile->d2 + ti);
        int s[M] = {};
        subblock_dp4a_q8_half_gu_smem<M>(__ldcs(reinterpret_cast<const uint4*>(Tile->qs_ev0) + ti), s_xq, lane, 0, s);
        subblock_dp4a_q8_half_gu_smem<M>(__ldcs(reinterpret_cast<const uint4*>(Tile->qs_ev1) + ti), s_xq, lane, 4, s);
        const float d0 = __half2float(__ushort_as_half((uint16_t) (d2 & 0xFFFFu)));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = d0 * s_dx[t * dx_stride + b0] * (float) s[t];
            s[t] = 0;
        }
        subblock_dp4a_q8_half_gu_smem<M>(__ldcs(reinterpret_cast<const uint4*>(Tile->qs_od0) + ti), s_xq + 256, lane, 0, s);
        subblock_dp4a_q8_half_gu_smem<M>(__ldcs(reinterpret_cast<const uint4*>(Tile->qs_od1) + ti), s_xq + 256, lane, 4, s);
        const float d1 = __half2float(__ushort_as_half((uint16_t) (d2 >> 16)));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] += d1 * s_dx[t * dx_stride + b1] * (float) s[t];
        }
        return;
    } else if constexpr (T == 23) {
        const uint32_t dshv = (lane < 8) ? __ldcs(Tile->d_sh + lr * 8 + lane) : 0u;
        const uint32_t d_sh = (uint32_t) __shfl_sync(0xffffffffu, (int) dshv, sb);
        const float d_sb = __half2float(__ushort_as_half((uint16_t) (d_sh & 0xFFFFu)));
        const uint32_t sc_l = (uint32_t) __ldcs(Tile->scales_l + ti);
        const uint32_t sh4  = (d_sh >> (16 + 4 * (lane & 3))) & 0xFu;
        const int ls0 = (int) ((sc_l & 0xFu) | ((sh4 & 3u) << 4)) - 32;
        const int ls1 = (int) ((sc_l >> 4)   | ((sh4 & 0xCu) << 2)) - 32;
        const float d0 = d_sb * (float) ls0;
        const float d1 = d_sb * (float) ls1;
        int s[M] = {};
        {
            const uint4 q0 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_ev) + ti);
            subblock_dp4a_iq4xs_gu_smem<M>(q0, s_xq, lane, s);
        }
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = d0 * s_dx[t * dx_stride + b0] * (float) s[t];
            s[t] = 0;
        }
        {
            const uint4 q1 = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_od) + ti);
            subblock_dp4a_iq4xs_gu_smem<M>(q1, s_xq + 256, lane, s);
        }
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = fmaf(d1 * s_dx[t * dx_stride + b1], (float) s[t], out[t]);
        }
        return;
    } else if constexpr (T == 11) {
        const uint16_t dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
        const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
        const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + ti);
        const uint2 hv = __ldcs(reinterpret_cast<const uint2*>(Tile->hm) + ti);
        const uint32_t sc24 = (uint32_t) __ldcs(Tile->sc_lo + ti) | ((uint32_t) __ldcs(Tile->sc_hi + ti) << 16);
        int s0_lo[M] = {}, s0_hi[M] = {}, s1_lo[M] = {}, s1_hi[M] = {};
        subblock_dp4a_q3k_gu_smem<M>(qv.x, qv.y, hv.x, s_xq,       lane, s0_lo, s0_hi);
        subblock_dp4a_q3k_gu_smem<M>(qv.z, qv.w, hv.y, s_xq + 256, lane, s1_lo, s1_hi);
        const int sc00 = (int) (sc24 & 63u) - 32;
        const int sc01 = (int) ((sc24 >> 6) & 63u) - 32;
        const int sc10 = (int) ((sc24 >> 12) & 63u) - 32;
        const int sc11 = (int) ((sc24 >> 18) & 63u) - 32;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = d_sb * (s_dx[t * dx_stride + b0] * (float) (s0_lo[t] * sc00 + s0_hi[t] * sc01) +
                             s_dx[t * dx_stride + b1] * (float) (s1_lo[t] * sc10 + s1_hi[t] * sc11));
        }
        return;
    } else {
        const uint16_t dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
        const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
        if constexpr (T == 21 || T == 18 || T == 16) {
            const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + ti);
            float dw0, dw1;
            int s0[M] = {}, s1[M] = {};
            if constexpr (T == 21) {
                const uint2    sv = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + ti);
                const uint16_t qh = __ldcs(Tile->qh     + ti);
                const uint8_t  sc = __ldcs(Tile->scales + ti);
                dw0 = d_sb * (float)(1 + 2 * (int)(sc & 0xFu));
                dw1 = d_sb * (float)(1 + 2 * (int)(sc >> 4));
                subblock_dp4a_iq3s_gu_smem<M>(qv.x, qv.y, sv.x, qh & 0xFFu, s_grid, s_xq, lane, s0);
                subblock_dp4a_iq3s_gu_smem<M>(qv.z, qv.w, sv.y, qh >> 8,    s_grid, s_xq + 256, lane, s1);
            } else if constexpr (T == 18) {
                const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(Tile->ss) + ti);
                dw0 = d_sb * 0.25f * (float)(1 + 2 * (int)(sv.x >> 28));
                dw1 = d_sb * 0.25f * (float)(1 + 2 * (int)(sv.y >> 28));
                subblock_dp4a_iq3xxs_gu_smem<M>(qv.x, qv.y, sv.x, s_grid, s_xq, lane, s0);
                subblock_dp4a_iq3xxs_gu_smem<M>(qv.z, qv.w, sv.y, s_grid, s_xq + 256, lane, s1);
            } else {
                const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
                const int ls0 = (int)(qv.y >> 27) | 1;
                const int ls1 = (int)(qv.w >> 27) | 1;
                subblock_dp4a_iq2xxs_gu_smem<M>(qv.x, qv.y, g2, s_xq, lane, s0);
                subblock_dp4a_iq2xxs_gu_smem<M>(qv.z, qv.w, g2, s_xq + 256, lane, s1);
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    out[t] = d_sb * (s_dx[t * dx_stride + b0] * (float)((s0[t] * ls0) / 8) +
                                     s_dx[t * dx_stride + b1] * (float)((s1[t] * ls1) / 8));
                }
                return;
            }
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = dw0 * s_dx[t * dx_stride + b0] * (float) s0[t] + dw1 * s_dx[t * dx_stride + b1] * (float) s1[t];
            }
        } else {
            const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
            int s0_lo[M] = {}, s0_hi[M] = {}, s1_lo[M] = {}, s1_hi[M] = {};
            uint16_t sc16;
            if constexpr (T == 17) {
                const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + ti);
                sc16 = __ldcs(Tile->scales + ti);
                subblock_dp4a_iq2xs_gu_smem<M>(qv.x, qv.y, g2, s_xq, lane, s0_lo, s0_hi);
                subblock_dp4a_iq2xs_gu_smem<M>(qv.z, qv.w, g2, s_xq + 256, lane, s1_lo, s1_hi);
            } else {
                const uint2    qs2  = __ldcs(reinterpret_cast<const uint2*>(Tile->qs) + ti);
                const uint2    sg2  = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + ti);
                const uint16_t qh16 = __ldcs(Tile->qh     + ti);
                sc16 = __ldcs(Tile->scales + ti);
                subblock_dp4a_iq2s_gu_smem<M>(qs2.x, sg2.x, qh16 & 0xFFu, g2, s_xq, lane, s0_lo, s0_hi);
                subblock_dp4a_iq2s_gu_smem<M>(qs2.y, sg2.y, qh16 >> 8,    g2, s_xq + 256, lane, s1_lo, s1_hi);
            }
            const int sc0 = (int)(sc16 & 0xFFu), sc1 = (int)(sc16 >> 8);
            const int ls00 = sc0 & 0xF, ls01 = sc0 >> 4, ls10 = sc1 & 0xF, ls11 = sc1 >> 4;
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const int q0 = (s0_lo[t] * ls00 + s0_hi[t] * ls01 + (s0_lo[t] + s0_hi[t]) / 2) / 4;
                const int q1 = (s1_lo[t] * ls10 + s1_hi[t] * ls11 + (s1_lo[t] + s1_hi[t]) / 2) / 4;
                out[t] = d_sb * (s_dx[t * dx_stride + b0] * (float) q0 + s_dx[t * dx_stride + b1] * (float) q1);
            }
        }
    }
}

template <int T> struct DnRaw {
    uint4    qv;
    uint2    sv;
    uint16_t qh;
    uint16_t sc;
    uint16_t dv;
};
template <> struct DnRaw<11> {
    uint4    qv;
    uint2    hm;
    uint32_t sc24;
    uint16_t dv;
};
template <> struct DnRaw<12> {
    uint4    qv0;
    uint4    qv1;
    uint32_t sc24;
    uint32_t dmv;
};
template <> struct DnRaw<13> {
    uint4    qv0;
    uint4    qv1;
    uint2    qh;
    uint32_t sc24;
    uint32_t dmv;
};
// SHALE_V082_Q6K_Q80_SOA_MOE_V3: True 2-stage pipeline for Q6_K Down (ev+sc32+dv prefetched in load_dn_raw, od overlapped in eval_dn_raw!)
template <> struct DnRaw<14> {
    const DownSlice8Tile64_Q6K* tile;
    int      lr64;
    uint4    ql0;
    uint2    qh0;
    uint32_t sc32;
    uint16_t dv;
};
template <> struct DnRaw<8> {
    const DownSlice8Tile64_Q8_0* tile;
    int      lr64;
    uint32_t d2;
};
// SHALE_V082_IQ4XS_SOA_MOE_V1: Ultra-compact 9-reg DnRaw<23> (smaller than Q4_K's 10 regs!) for full 2-stage Down prefetch at 0-spill!
template <> struct DnRaw<23> {
    uint4    qv0;
    uint4    qv1;
    uint32_t sc_d;  // [15:0]=fp16 d, [21:16]=ls_ev (0..63), [29:24]=ls_od (0..63)
};

template <int T>
__device__ __forceinline__ DnRaw<T> load_dn_raw_with_d(
    const typename SoaTraits<T>::DnTile* Tile, int lr64, typename SoaTraits<T>::ScaleT dv, int q_pair = 0) {
    DnRaw<T> r{};
    if constexpr (T == 23) {
        const uint32_t sc_l = (uint32_t) __ldcs(Tile->scales_l + lr64);
        const uint32_t sh4  = (dv >> (16 + 4 * q_pair)) & 0xFu;
        const uint32_t ls0  = (sc_l & 0xFu) | ((sh4 & 3u) << 4);
        const uint32_t ls1  = (sc_l >> 4)   | ((sh4 & 0xCu) << 2);
        r.sc_d = (dv & 0xFFFFu) | (ls0 << 16) | (ls1 << 24);
        r.qv0  = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_ev) + lr64);
        r.qv1  = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_od) + lr64);
    } else if constexpr (T == 14) {
        (void) q_pair;
        r.tile = Tile;
        r.lr64 = lr64;
        r.ql0  = __ldcs(reinterpret_cast<const uint4*>(Tile->ql_ev) + lr64);
        r.qh0  = __ldcs(reinterpret_cast<const uint2*>(Tile->qh_ev) + lr64);
        r.sc32 = __ldcs(Tile->scales + lr64);
        r.dv   = dv;
    } else if constexpr (T == 8) {
        (void) dv;
        r.tile = Tile;
        r.lr64 = lr64;
        r.d2   = __ldcs(Tile->d2 + lr64);
    } else if constexpr (T == 12) {
        r.dmv  = dv;
        r.qv0  = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_ev) + lr64);
        r.qv1  = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_od) + lr64);
        r.sc24 = (uint32_t) __ldcs(Tile->sc_lo + lr64) | ((uint32_t) __ldcs(Tile->sc_hi + lr64) << 16);
    } else if constexpr (T == 13) {
        r.dmv  = dv;
        r.qv0  = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_ev) + lr64);
        r.qv1  = __ldcs(reinterpret_cast<const uint4*>(Tile->qs_od) + lr64);
        r.qh   = __ldcs(reinterpret_cast<const uint2*>(Tile->qh) + lr64);
        r.sc24 = (uint32_t) __ldcs(Tile->sc_lo + lr64) | ((uint32_t) __ldcs(Tile->sc_hi + lr64) << 16);
    } else if constexpr (T == 11) {
        r.dv   = dv;
        r.qv   = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr64);
        r.hm   = __ldcs(reinterpret_cast<const uint2*>(Tile->hm) + lr64);
        r.sc24 = (uint32_t) __ldcs(Tile->sc_lo + lr64) | ((uint32_t) __ldcs(Tile->sc_hi + lr64) << 16);
    } else if constexpr (T == 21) {
        r.dv = dv;
        r.qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr64);
        r.sv = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + lr64);
        r.qh = __ldcs(Tile->qh     + lr64);
        r.sc = __ldcs(Tile->scales + lr64);
    } else if constexpr (T == 18) {
        r.dv = dv;
        r.qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr64);
        r.sv = __ldcs(reinterpret_cast<const uint2*>(Tile->ss) + lr64);
    } else if constexpr (T == 16) {
        r.dv = dv;
        r.qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr64);
    } else if constexpr (T == 17) {
        r.dv = dv;
        r.qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr64);
        r.sc = __ldcs(Tile->scales + lr64);
    } else {
        r.dv = dv;
        r.sv = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + lr64);
        const uint2 qs2 = __ldcs(reinterpret_cast<const uint2*>(Tile->qs) + lr64);
        r.qv.x = qs2.x;
        r.qv.y = qs2.y;
        r.qh = __ldcs(Tile->qh     + lr64);
        r.sc = __ldcs(Tile->scales + lr64);
    }
    return r;
}

template <int T>
__device__ __forceinline__ DnRaw<T> load_dn_raw(
    const typename SoaTraits<T>::DnTile* Tile, int lr64, const typename SoaTraits<T>::ScaleT* d_ptr, int d_off, int q_pair = 0) {
    if constexpr (T == 8) {
        (void) d_ptr; (void) d_off; (void) q_pair;
        return load_dn_raw_with_d<8>(Tile, lr64, 0u, 0);
    } else {
        return load_dn_raw_with_d<T>(Tile, lr64, __ldcs(d_ptr + d_off), q_pair);
    }
}

template <int T, int M>
__device__ __forceinline__ void eval_dn_raw(
    const DnRaw<T>& r, const uint32_t* __restrict__ s_grid,
    const int4* __restrict__ s_xq4, const float* __restrict__ s_dx,
    int b0, int b1, int sb_stride_u4, int dx_stride, float (&out)[M],
    const float* __restrict__ s_sx = nullptr) {
    if constexpr (T == 23) {
        const float d_sb = __half2float(__ushort_as_half((uint16_t) (r.sc_d & 0xFFFFu)));
        const float d0 = d_sb * (float) ((int) ((r.sc_d >> 16) & 63u) - 32);
        const float d1 = d_sb * (float) ((int) ((r.sc_d >> 24) & 63u) - 32);
        int s[M] = {};
        subblock_dp4a_iq4xs_u4<M>(r.qv0, s_xq4, b0, sb_stride_u4, s);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = d0 * s_dx[t * dx_stride + b0] * (float) s[t];
            s[t] = 0;
        }
        subblock_dp4a_iq4xs_u4<M>(r.qv1, s_xq4, b1, sb_stride_u4, s);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = fmaf(d1 * s_dx[t * dx_stride + b1], (float) s[t], out[t]);
        }
        return;
    } else if constexpr (T == 14) {
        const float d_sb = __half2float(__ushort_as_half(r.dv));
        const int sc00 = (int) (int8_t) (r.sc32 & 0xFFu);
        const int sc01 = (int) (int8_t) ((r.sc32 >> 8) & 0xFFu);
        int s_lo[M] = {}, s_hi[M] = {};
        if constexpr (M <= 2) {
            // Overlap od GDDR6 loads with ev DP4A compute for M=1..2!
            const uint4 ql1 = __ldcs(reinterpret_cast<const uint4*>(r.tile->ql_od) + r.lr64);
            const uint2 qh1 = __ldcs(reinterpret_cast<const uint2*>(r.tile->qh_od) + r.lr64);
            subblock_dp4a_q6k_u4<M>(r.ql0, r.qh0, s_xq4, b0, sb_stride_u4, s_lo, s_hi);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = s_dx[t * dx_stride + b0] * (float) (s_lo[t] * sc00 + s_hi[t] * sc01);
                s_lo[t] = 0; s_hi[t] = 0;
            }
            const int sc10 = (int) (int8_t) ((r.sc32 >> 16) & 0xFFu);
            const int sc11 = (int) (int8_t) ((r.sc32 >> 24) & 0xFFu);
            subblock_dp4a_q6k_u4<M>(ql1, qh1, s_xq4, b1, sb_stride_u4, s_lo, s_hi);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = d_sb * (out[t] + s_dx[t * dx_stride + b1] * (float) (s_lo[t] * sc10 + s_hi[t] * sc11));
            }
        } else {
            subblock_dp4a_q6k_u4<M>(r.ql0, r.qh0, s_xq4, b0, sb_stride_u4, s_lo, s_hi);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = s_dx[t * dx_stride + b0] * (float) (s_lo[t] * sc00 + s_hi[t] * sc01);
                s_lo[t] = 0; s_hi[t] = 0;
            }
            const uint4 ql1 = __ldcs(reinterpret_cast<const uint4*>(r.tile->ql_od) + r.lr64);
            const uint2 qh1 = __ldcs(reinterpret_cast<const uint2*>(r.tile->qh_od) + r.lr64);
            const int sc10 = (int) (int8_t) ((r.sc32 >> 16) & 0xFFu);
            const int sc11 = (int) (int8_t) ((r.sc32 >> 24) & 0xFFu);
            subblock_dp4a_q6k_u4<M>(ql1, qh1, s_xq4, b1, sb_stride_u4, s_lo, s_hi);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = d_sb * (out[t] + s_dx[t * dx_stride + b1] * (float) (s_lo[t] * sc10 + s_hi[t] * sc11));
            }
        }
        return;
    } else if constexpr (T == 8) {
#pragma unroll
        for (int t = 0; t < M; ++t) out[t] = 0.0f;
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const int sb_h = half ? b1 : b0;
            const float dh = __half2float(__ushort_as_half((uint16_t) (half ? (r.d2 >> 16) : (r.d2 & 0xFFFFu))));
            int s[M] = {};
            subblock_dp4a_q8_half_u4<M>(__ldcs(reinterpret_cast<const uint4*>(half ? r.tile->qs_od0 : r.tile->qs_ev0) + r.lr64), s_xq4, sb_h, 0, sb_stride_u4, s);
            subblock_dp4a_q8_half_u4<M>(__ldcs(reinterpret_cast<const uint4*>(half ? r.tile->qs_od1 : r.tile->qs_ev1) + r.lr64), s_xq4, sb_h, 1, sb_stride_u4, s);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = fmaf(dh * s_dx[t * dx_stride + sb_h], (float) s[t], out[t]);
            }
        }
        return;
    } else if constexpr (T == 12) {
        const float d_sb    = __half2float(__ushort_as_half((uint16_t) (r.dmv & 0xFFFFu)));
        const float dmin_sb = __half2float(__ushort_as_half((uint16_t) (r.dmv >> 16)));
        int s0[M] = {}, s1[M] = {};
        subblock_dp4a_q4k_u4<M>(r.qv0, s_xq4, b0, sb_stride_u4, s0);
        subblock_dp4a_q4k_u4<M>(r.qv1, s_xq4, b1, sb_stride_u4, s1);
        const float dw0 = d_sb * (float) (r.sc24 & 63u);
        const float mw0 = dmin_sb * (float) ((r.sc24 >> 6) & 63u);
        const float dw1 = d_sb * (float) ((r.sc24 >> 12) & 63u);
        const float mw1 = dmin_sb * (float) ((r.sc24 >> 18) & 63u);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = (dw0 * s_dx[t * dx_stride + b0] * (float) s0[t] - mw0 * s_sx[t * dx_stride + b0]) +
                     (dw1 * s_dx[t * dx_stride + b1] * (float) s1[t] - mw1 * s_sx[t * dx_stride + b1]);
        }
        return;
    } else if constexpr (T == 13) {
        const float d_sb    = __half2float(__ushort_as_half((uint16_t) (r.dmv & 0xFFFFu)));
        const float dmin_sb = __half2float(__ushort_as_half((uint16_t) (r.dmv >> 16)));
        int s[M] = {};
        subblock_dp4a_q5k_u4<M>(r.qv0, r.qh.x, s_xq4, b0, sb_stride_u4, s);
        const float dw0 = d_sb * (float) (r.sc24 & 63u);
        const float mw0 = dmin_sb * (float) ((r.sc24 >> 6) & 63u);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = dw0 * s_dx[t * dx_stride + b0] * (float) s[t] - mw0 * s_sx[t * dx_stride + b0];
            s[t] = 0;
        }
        subblock_dp4a_q5k_u4<M>(r.qv1, r.qh.y, s_xq4, b1, sb_stride_u4, s);
        const float dw1 = d_sb * (float) ((r.sc24 >> 12) & 63u);
        const float mw1 = dmin_sb * (float) ((r.sc24 >> 18) & 63u);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] += dw1 * s_dx[t * dx_stride + b1] * (float) s[t] - mw1 * s_sx[t * dx_stride + b1];
        }
        return;
    } else if constexpr (T == 11) {
        const float d_sb = __half2float(__ushort_as_half(r.dv));
        const int sc00 = (int) (r.sc24 & 63u) - 32;
        const int sc01 = (int) ((r.sc24 >> 6) & 63u) - 32;
        int s_lo[M] = {}, s_hi[M] = {};
        subblock_dp4a_q3k_u4<M>(r.qv.x, r.qv.y, r.hm.x, s_xq4, b0, sb_stride_u4, s_lo, s_hi);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = s_dx[t * dx_stride + b0] * (float) (s_lo[t] * sc00 + s_hi[t] * sc01);
            s_lo[t] = 0;
            s_hi[t] = 0;
        }
        const int sc10 = (int) ((r.sc24 >> 12) & 63u) - 32;
        const int sc11 = (int) ((r.sc24 >> 18) & 63u) - 32;
        subblock_dp4a_q3k_u4<M>(r.qv.z, r.qv.w, r.hm.y, s_xq4, b1, sb_stride_u4, s_lo, s_hi);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = d_sb * (out[t] + s_dx[t * dx_stride + b1] * (float) (s_lo[t] * sc10 + s_hi[t] * sc11));
        }
        return;
    } else {
        const float d_sb = __half2float(__ushort_as_half(r.dv));
        if constexpr (T == 21 || T == 18 || T == 16) {
            float dw0, dw1;
            int s0[M] = {}, s1[M] = {};
            if constexpr (T == 21) {
                const uint8_t sc = (uint8_t) r.sc;
                dw0 = d_sb * (float)(1 + 2 * (int)(sc & 0xFu));
                dw1 = d_sb * (float)(1 + 2 * (int)(sc >> 4));
                subblock_dp4a_iq3s_u4<M>(r.qv.x, r.qv.y, r.sv.x, r.qh & 0xFFu, s_grid, s_xq4, b0, sb_stride_u4, s0);
                subblock_dp4a_iq3s_u4<M>(r.qv.z, r.qv.w, r.sv.y, r.qh >> 8,    s_grid, s_xq4, b1, sb_stride_u4, s1);
            } else if constexpr (T == 18) {
                dw0 = d_sb * 0.25f * (float)(1 + 2 * (int)(r.sv.x >> 28));
                dw1 = d_sb * 0.25f * (float)(1 + 2 * (int)(r.sv.y >> 28));
                subblock_dp4a_iq3xxs_u4<M>(r.qv.x, r.qv.y, r.sv.x, s_grid, s_xq4, b0, sb_stride_u4, s0);
                subblock_dp4a_iq3xxs_u4<M>(r.qv.z, r.qv.w, r.sv.y, s_grid, s_xq4, b1, sb_stride_u4, s1);
            } else {
                const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
                const int ls0 = (int)(r.qv.y >> 27) | 1;
                const int ls1 = (int)(r.qv.w >> 27) | 1;
                subblock_dp4a_iq2xxs_u4<M>(r.qv.x, r.qv.y, g2, s_xq4, b0, sb_stride_u4, s0);
                subblock_dp4a_iq2xxs_u4<M>(r.qv.z, r.qv.w, g2, s_xq4, b1, sb_stride_u4, s1);
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    out[t] = d_sb * (s_dx[t * dx_stride + b0] * (float)((s0[t] * ls0) / 8) +
                                     s_dx[t * dx_stride + b1] * (float)((s1[t] * ls1) / 8));
                }
                return;
            }
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = dw0 * s_dx[t * dx_stride + b0] * (float) s0[t] + dw1 * s_dx[t * dx_stride + b1] * (float) s1[t];
            }
        } else {
            const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
            int s0_lo[M] = {}, s0_hi[M] = {}, s1_lo[M] = {}, s1_hi[M] = {};
            if constexpr (T == 17) {
                subblock_dp4a_iq2xs_u4<M>(r.qv.x, r.qv.y, g2, s_xq4, b0, sb_stride_u4, s0_lo, s0_hi);
                subblock_dp4a_iq2xs_u4<M>(r.qv.z, r.qv.w, g2, s_xq4, b1, sb_stride_u4, s1_lo, s1_hi);
            } else {
                subblock_dp4a_iq2s_u4<M>(r.qv.x, r.sv.x, r.qh & 0xFFu, g2, s_xq4, b0, sb_stride_u4, s0_lo, s0_hi);
                subblock_dp4a_iq2s_u4<M>(r.qv.y, r.sv.y, r.qh >> 8,    g2, s_xq4, b1, sb_stride_u4, s1_lo, s1_hi);
            }
            const int sc0 = (int)(r.sc & 0xFFu), sc1 = (int)(r.sc >> 8);
            const int ls00 = sc0 & 0xF, ls01 = sc0 >> 4, ls10 = sc1 & 0xF, ls11 = sc1 >> 4;
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const int q0 = (s0_lo[t] * ls00 + s0_hi[t] * ls01 + (s0_lo[t] + s0_hi[t]) / 2) / 4;
                const int q1 = (s1_lo[t] * ls10 + s1_hi[t] * ls11 + (s1_lo[t] + s1_hi[t]) / 2) / 4;
                out[t] = d_sb * (s_dx[t * dx_stride + b0] * (float) q0 + s_dx[t * dx_stride + b1] * (float) q1);
            }
        }
    }
}

// K-quant AoS -> SoA pair packing helpers (shared by repack_gate_up_soa_kernel & repack_down_soa_kernel)
__device__ __forceinline__ void repack_q3k_pair(
    const uint8_t* blk, int pair, uint4& out_qs, uint2& out_hm, uint16_t& out_sc_lo, uint8_t& out_sc_hi) {
    const uint8_t* hmask = blk;
    const uint8_t* qs_base = blk + 32;
    const uint8_t* sc_b = blk + 96;
    auto get_k3_sc = [&](int isc) -> uint32_t {
        const uint32_t lo = (sc_b[isc & 7] >> (4 * (isc >> 3))) & 0xFu;
        const uint32_t hi = ((sc_b[8 + (isc & 3)] >> (2 * (isc >> 2))) & 3u) << 4;
        return lo | hi;
    };
    const int ib0 = 2 * pair, ib1 = ib0 + 1;
    const uint32_t sc24 = get_k3_sc(2 * ib0) | (get_k3_sc(2 * ib0 + 1) << 6) |
                          (get_k3_sc(2 * ib1) << 12) | (get_k3_sc(2 * ib1 + 1) << 18);
    out_sc_lo = (uint16_t) (sc24 & 0xFFFFu);
    out_sc_hi = (uint8_t) (sc24 >> 16);
    auto pack_sb = [&](int ib, uint32_t& q_lo, uint32_t& q_hi, uint32_t& nhm) {
        const uint8_t* qsrc = qs_base + 32 * (ib >> 2);
        const int qsh = 2 * (ib & 3);
        q_lo = 0; q_hi = 0; nhm = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b_lo = 0, b_hi = 0, b_nhm = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i0 = 4 * k + j;
                const int i1 = 16 + 4 * k + j;
                b_lo  |= ((uint32_t) ((qsrc[i0] >> qsh) & 3u)) << (2 * k);
                b_hi  |= ((uint32_t) ((qsrc[i1] >> qsh) & 3u)) << (2 * k);
                b_nhm |= (((uint32_t) (hmask[i0] >> ib) & 1u) ^ 1u) << k;
                b_nhm |= (((uint32_t) (hmask[i1] >> ib) & 1u) ^ 1u) << (4 + k);
            }
            q_lo |= b_lo << (8 * j);
            q_hi |= b_hi << (8 * j);
            nhm  |= b_nhm << (8 * j);
        }
    };
    uint32_t q_lo0, q_hi0, nhm0, q_lo1, q_hi1, nhm1;
    pack_sb(ib0, q_lo0, q_hi0, nhm0);
    pack_sb(ib1, q_lo1, q_hi1, nhm1);
    out_qs = make_uint4(q_lo0, q_hi0, q_lo1, q_hi1);
    out_hm = make_uint2(nhm0, nhm1);
}

__device__ __forceinline__ void repack_q4k_pair(
    const uint8_t* blk, int pair, uint4& out_q0, uint4& out_q1, uint16_t& out_sc_lo, uint8_t& out_sc_hi) {
    const uint8_t* sc_b = blk + 4;
    auto get_k4 = [&](int ib, uint32_t& sc, uint32_t& m) {
        if (ib < 4) {
            sc = sc_b[ib] & 63u;
            m  = sc_b[ib + 4] & 63u;
        } else {
            sc = (sc_b[ib + 4] & 15u) | ((sc_b[ib - 4] >> 6) << 4);
            m  = (sc_b[ib + 4] >> 4)  | ((sc_b[ib] >> 6) << 4);
        }
    };
    uint32_t sc0, m0, sc1, m1;
    get_k4(2 * pair,     sc0, m0);
    get_k4(2 * pair + 1, sc1, m1);
    const uint32_t sc24 = sc0 | (m0 << 6) | (sc1 << 12) | (m1 << 18);
    out_sc_lo = (uint16_t) (sc24 & 0xFFFFu);
    out_sc_hi = (uint8_t) (sc24 >> 16);
    const uint8_t* qsrc = blk + 16 + pair * 32;
    uint32_t u0[4], u1[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t a = qsrc[8 * g + j];
            const uint8_t b = qsrc[8 * g + 4 + j];
            w0 |= ((uint32_t) ((a & 0x0Fu) | ((b & 0x0Fu) << 4))) << (8 * j);
            w1 |= ((uint32_t) ((a >> 4)    | ((b >> 4)    << 4))) << (8 * j);
        }
        u0[g] = w0;
        u1[g] = w1;
    }
    out_q0 = make_uint4(u0[0], u0[1], u0[2], u0[3]);
    out_q1 = make_uint4(u1[0], u1[1], u1[2], u1[3]);
}

__device__ __forceinline__ void repack_q5k_pair(
    const uint8_t* blk, int pair, uint4& out_q0, uint4& out_q1, uint2& out_qh, uint16_t& out_sc_lo, uint8_t& out_sc_hi) {
    const uint8_t* sc_b = blk + 4;
    auto get_k4 = [&](int ib, uint32_t& sc, uint32_t& m) {
        if (ib < 4) {
            sc = sc_b[ib] & 63u;
            m  = sc_b[ib + 4] & 63u;
        } else {
            sc = (sc_b[ib + 4] & 15u) | ((sc_b[ib - 4] >> 6) << 4);
            m  = (sc_b[ib + 4] >> 4)  | ((sc_b[ib] >> 6) << 4);
        }
    };
    const int ib0 = 2 * pair, ib1 = ib0 + 1;
    uint32_t sc0, m0, sc1, m1;
    get_k4(ib0, sc0, m0);
    get_k4(ib1, sc1, m1);
    const uint32_t sc24 = sc0 | (m0 << 6) | (sc1 << 12) | (m1 << 18);
    out_sc_lo = (uint16_t) (sc24 & 0xFFFFu);
    out_sc_hi = (uint8_t) (sc24 >> 16);

    const uint8_t* qh_b = blk + 16;
    const uint8_t* qsrc = blk + 48 + pair * 32;
    uint32_t u0[4], u1[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t a = qsrc[8 * g + j];
            const uint8_t b = qsrc[8 * g + 4 + j];
            w0 |= ((uint32_t) ((a & 0x0Fu) | ((b & 0x0Fu) << 4))) << (8 * j);
            w1 |= ((uint32_t) ((a >> 4)    | ((b >> 4)    << 4))) << (8 * j);
        }
        u0[g] = w0;
        u1[g] = w1;
    }
    out_q0 = make_uint4(u0[0], u0[1], u0[2], u0[3]);
    out_q1 = make_uint4(u1[0], u1[1], u1[2], u1[3]);

    uint32_t h0 = 0, h1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t bh0 = 0, bh1 = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint8_t qhb = qh_b[4 * g + j];
            bh0 |= ((uint32_t) ((qhb >> ib0) & 1u)) << g;
            bh1 |= ((uint32_t) ((qhb >> ib1) & 1u)) << g;
        }
        h0 |= bh0 << (8 * j);
        h1 |= bh1 << (8 * j);
    }
    out_qh = make_uint2(h0, h1);
}

__device__ __forceinline__ uint8_t read_q6k_u6_raw(const uint8_t* blk, int idx) {
    const int h = idx >> 7;
    const int rem = idx & 127;
    const int qgrp = rem >> 5;
    const int l = rem & 31;
    const uint8_t* ql = blk + 64 * h;
    const uint8_t* qh = blk + 128 + 32 * h;
    const uint8_t lb = ql[((qgrp & 1) ? 32 : 0) + l];
    const uint8_t lo = (qgrp >= 2) ? (lb >> 4) : (lb & 0x0Fu);
    const uint8_t hi = (qh[l] >> (2 * qgrp)) & 3u;
    return uint8_t(lo | (hi << 4));
}

__device__ __forceinline__ void repack_q6k_pair(
    const uint8_t* blk, int pair, uint4& out_ql0, uint4& out_ql1,
    uint2& out_qh0, uint2& out_qh1, uint32_t& out_sc32) {
    auto pack_sb = [&](int ib, uint4& ql_out, uint2& qh_out) {
        const int base = ib * 32;
        uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        uint32_t h0 = 0, h1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t q00 = read_q6k_u6_raw(blk, base +  0 + i);
            const uint8_t q04 = read_q6k_u6_raw(blk, base +  4 + i);
            const uint8_t q08 = read_q6k_u6_raw(blk, base +  8 + i);
            const uint8_t q12 = read_q6k_u6_raw(blk, base + 12 + i);
            const uint8_t q16 = read_q6k_u6_raw(blk, base + 16 + i);
            const uint8_t q20 = read_q6k_u6_raw(blk, base + 20 + i);
            const uint8_t q24 = read_q6k_u6_raw(blk, base + 24 + i);
            const uint8_t q28 = read_q6k_u6_raw(blk, base + 28 + i);
            u0 |= uint32_t((q00 & 0x0Fu) | ((q04 & 0x0Fu) << 4)) << (8 * i);
            u1 |= uint32_t((q08 & 0x0Fu) | ((q12 & 0x0Fu) << 4)) << (8 * i);
            u2 |= uint32_t((q16 & 0x0Fu) | ((q20 & 0x0Fu) << 4)) << (8 * i);
            u3 |= uint32_t((q24 & 0x0Fu) | ((q28 & 0x0Fu) << 4)) << (8 * i);
            const uint8_t b0 = ((q00 >> 4) & 3u) | (((q04 >> 4) & 3u) << 2)
                             | (((q08 >> 4) & 3u) << 4) | (((q12 >> 4) & 3u) << 6);
            const uint8_t b1 = ((q16 >> 4) & 3u) | (((q20 >> 4) & 3u) << 2)
                             | (((q24 >> 4) & 3u) << 4) | (((q28 >> 4) & 3u) << 6);
            h0 |= uint32_t(b0) << (8 * i);
            h1 |= uint32_t(b1) << (8 * i);
        }
        ql_out = make_uint4(u0, u1, u2, u3);
        qh_out = make_uint2(h0, h1);
    };
    pack_sb(2 * pair,     out_ql0, out_qh0);
    pack_sb(2 * pair + 1, out_ql1, out_qh1);
    const uint8_t* scp = blk + 192 + pair * 4;
    out_sc32 = (uint32_t) scp[0] | ((uint32_t) scp[1] << 8)
             | ((uint32_t) scp[2] << 16) | ((uint32_t) scp[3] << 24);
}

__device__ __forceinline__ void repack_q8_pair(
    const uint8_t* blk, int pair, uint4& q00, uint4& q01, uint4& q10, uint4& q11, uint32_t& out_d2) {
    auto ld32 = [](const uint8_t* p) -> uint32_t {
        return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    };
    const uint8_t* b0 = blk + (2 * pair) * 34;
    const uint8_t* b1 = blk + (2 * pair + 1) * 34;
    const uint16_t d0 = (uint16_t) b0[0] | ((uint16_t) b0[1] << 8);
    const uint16_t d1 = (uint16_t) b1[0] | ((uint16_t) b1[1] << 8);
    out_d2 = (uint32_t) d0 | ((uint32_t) d1 << 16);
    q00 = make_uint4(ld32(b0 +  2), ld32(b0 +  6), ld32(b0 + 10), ld32(b0 + 14));
    q01 = make_uint4(ld32(b0 + 18), ld32(b0 + 22), ld32(b0 + 26), ld32(b0 + 30));
    q10 = make_uint4(ld32(b1 +  2), ld32(b1 +  6), ld32(b1 + 10), ld32(b1 + 14));
    q11 = make_uint4(ld32(b1 + 18), ld32(b1 + 22), ld32(b1 + 26), ld32(b1 + 30));
}

__device__ __forceinline__ void repack_iq4xs_pair(
    const uint8_t* blk, int pair, uint4& q0, uint4& q1, uint8_t& out_scl) {
    // IQ4_XS block (136 B, 4-byte aligned): d(2) + scales_h(2) + scales_l[4](4) + qs[128](128)
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk + 8 + (2 * pair) * 16);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk + 8 + (2 * pair + 1) * 16);
    q0 = make_uint4(p0[0], p0[1], p0[2], p0[3]);
    q1 = make_uint4(p1[0], p1[1], p1[2], p1[3]);
    out_scl = blk[4 + pair];
}

// ============================================================================
// 1. GPU Streaming Tile-Local SoA Repack Kernels (0 B padding, 0 B stack)
// ============================================================================
// SHALE_V08_TP2_PHASE2A
template <int T>
__global__ void __launch_bounds__(256) repack_gate_up_soa_kernel(
    const uint8_t* __restrict__ src_gate,
    const uint8_t* __restrict__ src_up,
    uint8_t* __restrict__ dst_base,
    size_t dst_stride,
    int n_experts,
    int n_ff) {
    static_assert(moe_soa_type_any(T));
    constexpr size_t kBlkBytes = SoaTraits<T>::kBlkBytes;
    constexpr size_t kExpRowBytes = kNbGU * kBlkBytes;
    const size_t kExpMatBytes = (size_t) n_ff * kExpRowBytes;
    using TileT = typename SoaTraits<T>::GuTile;

    // Grid: (64 tiles/expert, n_experts), Block: 256 threads (16 rows x 16 pairs -> 32 lanes per row, 2 elems/thread)
    const int tile_idx = (int) blockIdx.x;  // 0..63
    const int e = (int) blockIdx.y;
    if (e >= n_experts) return;

    const int s8    = tile_idx >> 3;        // 0..7
    const int in_s8 = tile_idx & 7;         // 0..3 Gate, 4..7 Up
    const bool is_up = (in_s8 >= 4);
    const int r0 = s8 * 64 + (in_s8 & 3) * 16;

    const uint8_t* src_mat = (is_up ? src_up : src_gate) + (size_t) e * kExpMatBytes;
    TileT* dst = reinterpret_cast<TileT*>(dst_base + (size_t) e * dst_stride) + tile_idx;

    auto ld_u32_unaligned = [](const uint8_t* p) -> uint32_t {
        return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    };

    const int tid = (int) threadIdx.x;  // 0..255
    // Each thread handles 2 (lr, lane) entries: idx = tid and tid + 256 out of 512 (16 rows x 32 lanes)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx  = tid + pass * 256;
        const int lr   = idx >> 5;       // 0..15
        const int lane = idx & 31;       // 0..31
        const int sb   = lane >> 2;      // 0..7 superblock
        const int pair = lane & 3;       // 0..3 pair of 32-weight subblocks
        const uint8_t* blk = src_mat + (size_t) (r0 + lr) * kExpRowBytes + (size_t) sb * kBlkBytes;

        if constexpr (T == 11) {
            uint4 qv; uint2 hv; uint16_t slo; uint8_t shi;
            repack_q3k_pair(blk, pair, qv, hv, slo, shi);
            reinterpret_cast<uint4*>(dst->qs)[idx] = qv;
            reinterpret_cast<uint2*>(dst->hm)[idx] = hv;
            dst->sc_lo[idx] = slo;
            dst->sc_hi[idx] = shi;
            if (pair == 0) dst->d[lr * 8 + sb] = (uint16_t) blk[108] | ((uint16_t) blk[109] << 8);
        } else if constexpr (T == 12) {
            uint4 q0, q1; uint16_t slo; uint8_t shi;
            repack_q4k_pair(blk, pair, q0, q1, slo, shi);
            reinterpret_cast<uint4*>(dst->qs_ev)[idx] = q0;
            reinterpret_cast<uint4*>(dst->qs_od)[idx] = q1;
            dst->sc_lo[idx] = slo;
            dst->sc_hi[idx] = shi;
            if (pair == 0) dst->dm[lr * 8 + sb] = ld_u32_unaligned(blk);
        } else if constexpr (T == 13) {
            uint4 q0, q1; uint2 qhv; uint16_t slo; uint8_t shi;
            repack_q5k_pair(blk, pair, q0, q1, qhv, slo, shi);
            reinterpret_cast<uint4*>(dst->qs_ev)[idx] = q0;
            reinterpret_cast<uint4*>(dst->qs_od)[idx] = q1;
            reinterpret_cast<uint2*>(dst->qh)[idx]    = qhv;
            dst->sc_lo[idx] = slo;
            dst->sc_hi[idx] = shi;
            if (pair == 0) dst->dm[lr * 8 + sb] = ld_u32_unaligned(blk);
        } else if constexpr (T == 14) {
            uint4 ql0, ql1; uint2 qh0, qh1; uint32_t sc32;
            repack_q6k_pair(blk, pair, ql0, ql1, qh0, qh1, sc32);
            reinterpret_cast<uint4*>(dst->ql_ev)[idx] = ql0;
            reinterpret_cast<uint4*>(dst->ql_od)[idx] = ql1;
            reinterpret_cast<uint2*>(dst->qh_ev)[idx] = qh0;
            reinterpret_cast<uint2*>(dst->qh_od)[idx] = qh1;
            dst->scales[idx] = sc32;
            if (pair == 0) dst->d[lr * 8 + sb] = (uint16_t) blk[208] | ((uint16_t) blk[209] << 8);
        } else if constexpr (T == 8) {
            uint4 q00, q01, q10, q11; uint32_t d2;
            repack_q8_pair(blk, pair, q00, q01, q10, q11, d2);
            reinterpret_cast<uint4*>(dst->qs_ev0)[idx] = q00;
            reinterpret_cast<uint4*>(dst->qs_ev1)[idx] = q01;
            reinterpret_cast<uint4*>(dst->qs_od0)[idx] = q10;
            reinterpret_cast<uint4*>(dst->qs_od1)[idx] = q11;
            dst->d2[idx] = d2;
        } else if constexpr (T == 23) {
            uint4 q0, q1; uint8_t scl;
            repack_iq4xs_pair(blk, pair, q0, q1, scl);
            reinterpret_cast<uint4*>(dst->qs_ev)[idx] = q0;
            reinterpret_cast<uint4*>(dst->qs_od)[idx] = q1;
            dst->scales_l[idx] = scl;
            if (pair == 0) dst->d_sh[lr * 8 + sb] = ld_u32_unaligned(blk);
        } else {
            if constexpr (T == 21 || T == 18 || T == 16 || T == 17) {
                const uint8_t* qs_p = blk + 2 + pair * 16;
                reinterpret_cast<uint4*>(dst->qs)[idx] = make_uint4(
                    ld_u32_unaligned(qs_p + 0), ld_u32_unaligned(qs_p + 4),
                    ld_u32_unaligned(qs_p + 8), ld_u32_unaligned(qs_p + 12));
            }

            if constexpr (T == 21) {
                const uint8_t* sg_p = blk + 74 + pair * 8;
                reinterpret_cast<uint2*>(dst->signs)[idx] = make_uint2(ld_u32_unaligned(sg_p), ld_u32_unaligned(sg_p + 4));
                const uint8_t* qh_p = blk + 66 + pair * 2;
                dst->qh[idx] = (uint16_t) qh_p[0] | ((uint16_t) qh_p[1] << 8);
                dst->scales[idx] = blk[106 + pair];
            } else if constexpr (T == 18) {
                const uint8_t* ss_p = blk + 66 + pair * 8;
                reinterpret_cast<uint2*>(dst->ss)[idx] = make_uint2(ld_u32_unaligned(ss_p), ld_u32_unaligned(ss_p + 4));
            } else if constexpr (T == 17) {
                const uint8_t* sc_p = blk + 66 + pair * 2;
                dst->scales[idx] = (uint16_t) sc_p[0] | ((uint16_t) sc_p[1] << 8);
            } else if constexpr (T == 22) {
                const uint8_t* qs_p = blk + 2 + pair * 8;
                const uint8_t* sg_p = blk + 34 + pair * 8;
                const uint8_t* qh_p = blk + 66 + pair * 2;
                const uint8_t* sc_p = blk + 74 + pair * 2;
                reinterpret_cast<uint2*>(dst->qs)[idx]    = make_uint2(ld_u32_unaligned(qs_p), ld_u32_unaligned(qs_p + 4));
                reinterpret_cast<uint2*>(dst->signs)[idx] = make_uint2(ld_u32_unaligned(sg_p), ld_u32_unaligned(sg_p + 4));
                dst->qh[idx]     = (uint16_t) qh_p[0] | ((uint16_t) qh_p[1] << 8);
                dst->scales[idx] = (uint16_t) sc_p[0] | ((uint16_t) sc_p[1] << 8);
            }
            if (pair == 0) {
                dst->d[lr * 8 + sb] = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
            }
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256) repack_down_soa_kernel(
    const uint8_t* __restrict__ src_down,
    uint8_t* __restrict__ dst_base,
    size_t dst_stride,
    int n_experts,
    int n_ff) {
    static_assert(moe_soa_type_any(T));
    constexpr size_t kBlkBytes = SoaTraits<T>::kBlkBytes;
    const int n_sb = n_ff >> 8;
    const int n_slices = n_sb << 2;
    const size_t kExpRowBytes = (size_t) n_sb * kBlkBytes;
    const size_t kExpMatBytes = (size_t) kDownOut * kExpRowBytes;
    using TileT = typename SoaTraits<T>::DnTile;

    // Grid: (32 row-tiles of 64 rows, n_experts), Block: 256 threads (64 rows x 4 quarters)
    const int t64 = (int) blockIdx.x;  // 0..31
    const int e   = (int) blockIdx.y;
    if (e >= n_experts) return;

    const int tid = (int) threadIdx.x;
    const int lr  = tid & 63;          // 0..63
    const int q   = tid >> 6;          // 0..3 quarter within superblock
    const int row = t64 * 64 + lr;

    const uint8_t* src_mat = src_down + (size_t) e * kExpMatBytes;
    uint8_t* dst_exp = dst_base + (size_t) e * dst_stride;
    using ScaleT = typename SoaTraits<T>::ScaleT;
    TileT* dst_slices = reinterpret_cast<TileT*>(dst_exp);
    ScaleT* dst_d = reinterpret_cast<ScaleT*>(dst_slices + n_slices * 32);

    auto ld_u32_unaligned = [](const uint8_t* p) -> uint32_t {
        return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    };

    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = src_mat + (size_t) row * kExpRowBytes + (size_t) sb * kBlkBytes;
        const int s8 = sb * 4 + q;
        TileT& dst = dst_slices[s8 * 32 + t64];

        if constexpr (T == 11) {
            uint4 qv; uint2 hv; uint16_t slo; uint8_t shi;
            repack_q3k_pair(blk, q, qv, hv, slo, shi);
            reinterpret_cast<uint4*>(dst.qs)[lr] = qv;
            reinterpret_cast<uint2*>(dst.hm)[lr] = hv;
            dst.sc_lo[lr] = slo;
            dst.sc_hi[lr] = shi;
            if (q == 0) dst_d[sb * kDownOut + row] = (uint16_t) blk[108] | ((uint16_t) blk[109] << 8);
        } else if constexpr (T == 12) {
            uint4 q0, q1; uint16_t slo; uint8_t shi;
            repack_q4k_pair(blk, q, q0, q1, slo, shi);
            reinterpret_cast<uint4*>(dst.qs_ev)[lr] = q0;
            reinterpret_cast<uint4*>(dst.qs_od)[lr] = q1;
            dst.sc_lo[lr] = slo;
            dst.sc_hi[lr] = shi;
            if (q == 0) dst_d[sb * kDownOut + row] = ld_u32_unaligned(blk);
        } else if constexpr (T == 13) {
            uint4 q0, q1; uint2 qhv; uint16_t slo; uint8_t shi;
            repack_q5k_pair(blk, q, q0, q1, qhv, slo, shi);
            reinterpret_cast<uint4*>(dst.qs_ev)[lr] = q0;
            reinterpret_cast<uint4*>(dst.qs_od)[lr] = q1;
            reinterpret_cast<uint2*>(dst.qh)[lr]    = qhv;
            dst.sc_lo[lr] = slo;
            dst.sc_hi[lr] = shi;
            if (q == 0) dst_d[sb * kDownOut + row] = ld_u32_unaligned(blk);
        } else if constexpr (T == 14) {
            uint4 ql0, ql1; uint2 qh0, qh1; uint32_t sc32;
            repack_q6k_pair(blk, q, ql0, ql1, qh0, qh1, sc32);
            reinterpret_cast<uint4*>(dst.ql_ev)[lr] = ql0;
            reinterpret_cast<uint4*>(dst.ql_od)[lr] = ql1;
            reinterpret_cast<uint2*>(dst.qh_ev)[lr] = qh0;
            reinterpret_cast<uint2*>(dst.qh_od)[lr] = qh1;
            dst.scales[lr] = sc32;
            if (q == 0) dst_d[sb * kDownOut + row] = (uint16_t) blk[208] | ((uint16_t) blk[209] << 8);
        } else if constexpr (T == 8) {
            uint4 q00, q01, q10, q11; uint32_t d2;
            repack_q8_pair(blk, q, q00, q01, q10, q11, d2);
            reinterpret_cast<uint4*>(dst.qs_ev0)[lr] = q00;
            reinterpret_cast<uint4*>(dst.qs_ev1)[lr] = q01;
            reinterpret_cast<uint4*>(dst.qs_od0)[lr] = q10;
            reinterpret_cast<uint4*>(dst.qs_od1)[lr] = q11;
            dst.d2[lr] = d2;
        } else if constexpr (T == 23) {
            uint4 q0, q1; uint8_t scl;
            repack_iq4xs_pair(blk, q, q0, q1, scl);
            reinterpret_cast<uint4*>(dst.qs_ev)[lr] = q0;
            reinterpret_cast<uint4*>(dst.qs_od)[lr] = q1;
            dst.scales_l[lr] = scl;
            if (q == 0) dst_d[sb * kDownOut + row] = ld_u32_unaligned(blk);
        } else {
            if constexpr (T == 21 || T == 18 || T == 16 || T == 17) {
                const uint8_t* qs_p = blk + 2 + q * 16;
                reinterpret_cast<uint4*>(dst.qs)[lr] = make_uint4(
                    ld_u32_unaligned(qs_p + 0), ld_u32_unaligned(qs_p + 4),
                    ld_u32_unaligned(qs_p + 8), ld_u32_unaligned(qs_p + 12));
            }

            if constexpr (T == 21) {
                const uint8_t* sg_p = blk + 74 + q * 8;
                reinterpret_cast<uint2*>(dst.signs)[lr] = make_uint2(ld_u32_unaligned(sg_p), ld_u32_unaligned(sg_p + 4));
                const uint8_t* qh_p = blk + 66 + q * 2;
                dst.qh[lr] = (uint16_t) qh_p[0] | ((uint16_t) qh_p[1] << 8);
                dst.scales[lr] = blk[106 + q];
            } else if constexpr (T == 18) {
                const uint8_t* ss_p = blk + 66 + q * 8;
                reinterpret_cast<uint2*>(dst.ss)[lr] = make_uint2(ld_u32_unaligned(ss_p), ld_u32_unaligned(ss_p + 4));
            } else if constexpr (T == 17) {
                const uint8_t* sc_p = blk + 66 + q * 2;
                dst.scales[lr] = (uint16_t) sc_p[0] | ((uint16_t) sc_p[1] << 8);
            } else if constexpr (T == 22) {
                const uint8_t* qs_p = blk + 2 + q * 8;
                const uint8_t* sg_p = blk + 34 + q * 8;
                const uint8_t* qh_p = blk + 66 + q * 2;
                const uint8_t* sc_p = blk + 74 + q * 2;
                reinterpret_cast<uint2*>(dst.qs)[lr]    = make_uint2(ld_u32_unaligned(qs_p), ld_u32_unaligned(qs_p + 4));
                reinterpret_cast<uint2*>(dst.signs)[lr] = make_uint2(ld_u32_unaligned(sg_p), ld_u32_unaligned(sg_p + 4));
                dst.qh[lr]     = (uint16_t) qh_p[0] | ((uint16_t) qh_p[1] << 8);
                dst.scales[lr] = (uint16_t) sc_p[0] | ((uint16_t) sc_p[1] << 8);
            }
            if (q == 0) {
                dst_d[sb * kDownOut + row] = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
            }
        }
    }
}

// ============================================================================
// 2. S=8 LPT Slice-Fused Persistent MoE Megakernel (<GU_T, DN_T, DET_INT32>)
//    - 77..80 regs, 11.6..13.6 KiB SMEM (<= 32 KiB, carveout=100 -> 64 KiB), 0 B STACK, 0 B LOCAL!
//    - Codebook loaded ONCE per CTA!
//    - h_q8 locked strictly in SMEM (zero global intermediate writes/reads!)
//    - Slice-rotated Phase-2 iteration kills 8-way L2 atomic lockstep!
// ============================================================================
template <int GU_T, int DN_T, bool DET_INT32>
__global__ void __launch_bounds__(128, 6) persistent_slice_fused_moe_s8_kernel(
    const void* const* __restrict__ table,
    size_t down_offset,
    const MoeLptGroups* __restrict__ grp,
    const float* __restrict__ wts,
    const Q81Blk* __restrict__ x_tok,
    float clamp_limit,
    int n_used,
    int n_slices,
    float* __restrict__ out_f32,
    int32_t* __restrict__ out_i32,
    int is_grp128 = 0) { // SHALE_V08_TP2_PHASE4B_W16
    static_assert(moe_soa_type_any(GU_T) && moe_soa_type_any(DN_T));
    constexpr bool kSameFmt = (GU_T == DN_T);
    constexpr int  kGridGu  = SoaTraits<GU_T>::kGridWords;
    constexpr int  kGridDn  = kSameFmt ? 4 : SoaTraits<DN_T>::kGridWords;
    constexpr int  kSliceSb = 2;  // S = 8 -> 64 rows = 2 subblocks of 32

    using GuTileT  = typename SoaTraits<GU_T>::GuTile;
    using DnTileT  = typename SoaTraits<DN_T>::DnTile;
    using DnScaleT = typename SoaTraits<DN_T>::ScaleT;

    // SMEM: 11.3..20.3 KiB (<= 32 KiB, carveout=100 -> 64 KiB), 0 B STACK, 0 B LOCAL!
    __shared__ uint32_t s_grid_gu[kGridGu];
    __shared__ uint32_t s_grid_dn[kGridDn];
    __shared__ int      s_xq[4 * 512];                   // 8,192 B bank-free x for m=2..4
    __shared__ float    s_dx[4 * 64];                    // 1,024 B
    __shared__ float    s_sx[soa_has_min(GU_T) ? (4 * 64) : 1]; // 1,024 B for Q4_K/Q5_K min term (4 B otherwise)
    __shared__ float    s_h_buf[4][kSliceSb][32];        // 1,024 B
    __shared__ alignas(16) int4 s_hq4[4 * kSliceSb * 2]; //   256 B (locked-in-SMEM h_q8!)
    __shared__ float    s_hd[4 * kSliceSb];              //    32 B
    __shared__ float    s_hsx[soa_has_min(DN_T) ? (4 * kSliceSb) : 1]; // 32 B for Q4_K/Q5_K down min term
    __shared__ int      s_task;

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;

    // Stage codebook(s) ONCE per persistent CTA!
    soa_load_grid128<GU_T>(s_grid_gu, tid);
    if constexpr (!kSameFmt) {
        soa_load_grid128<DN_T>(s_grid_dn, tid);
    }
    __syncthreads();

    const uint32_t* s_gu_grid = s_grid_gu;
    const uint32_t* s_dn_grid = kSameFmt ? s_grid_gu : s_grid_dn;

    const auto* grp128 = reinterpret_cast<const MoeLptGroups128*>(grp);
    auto get_slot = [&](int g, int t) -> int {
        return is_grp128 ? (int) grp128->slot[g][t] : (int) grp->slot[g][t];
    };
    const int U = is_grp128 ? grp128->count : grp->count;
    const int sl_shift = (n_slices == 4) ? 2 : 3;
    const int total_tasks = U * n_slices;
    const int sb = lane >> 2;
    const int b0 = lane * 2;
    const int b1 = b0 + 1;

    auto quant_to_hq4 = [&](int t, int sb_loc) {
        const float h = s_h_buf[t][sb_loc][lane];
        const float amax = warp_max(fabsf(h));
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t qi = q8_1_quant(h, d, amax);
        const uint32_t qb  = (uint32_t) qi & 0xFFu;
        const uint32_t b_1 = __shfl_down_sync(0xffffffffu, qb, 1);
        const uint32_t b_2 = __shfl_down_sync(0xffffffffu, qb, 2);
        const uint32_t b_3 = __shfl_down_sync(0xffffffffu, qb, 3);
        const int packed = (int) (qb | (b_1 << 8) | (b_2 << 16) | (b_3 << 24));
        if ((lane & 3) == 0) {
            reinterpret_cast<int*>(s_hq4)[(t * kSliceSb + sb_loc) * 8 + (lane >> 2)] = packed;
        }
        const float d_f16 = __half2float(__float2half(d));
        if constexpr (soa_has_min(DN_T)) {
            const int sum_q = warp_sum_i32((int) qi);
            if (lane == 0) s_hsx[t * kSliceSb + sb_loc] = d_f16 * (float) sum_q;
        }
        if (lane == 0) s_hd[t * kSliceSb + sb_loc] = d_f16;
    };

    int* work_ctr_ptr = is_grp128 ? const_cast<int*>(&grp128->work_ctr) : const_cast<int*>(&grp->work_ctr);

    while (true) {
        if (tid == 0) s_task = atomicAdd(work_ctr_ptr, 1);
        __syncthreads();
        const int task = s_task;
        if (task >= total_tasks) break;

        const int g_idx = task >> sl_shift;
        const int sl    = task & (n_slices - 1);
        const int cur_e = is_grp128 ? grp128->expert[g_idx] : grp->expert[g_idx];
        const int cur_m = is_grp128 ? (int) grp128->n[g_idx] : (int) grp->n[g_idx];

        const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(table[cur_e]);
        const GuTileT* gu_tiles = reinterpret_cast<const GuTileT*>(exp_base);
        const DnTileT* dn_base  = reinterpret_cast<const DnTileT*>(exp_base + down_offset) + sl * 32;
        const DnScaleT* dn_d_all = reinterpret_cast<const DnScaleT*>(reinterpret_cast<const DnTileT*>(exp_base + down_offset) + n_slices * 32);
        const DnScaleT* d_ptr   = dn_d_all + (sl >> 2) * kDownOut;
        const int it_shift = sl * 2;

        auto run_slice = [&](auto m_tag) {
            constexpr int M_TOK = decltype(m_tag)::value;
            const int active_m = (M_TOK == 4) ? cur_m : M_TOK;
            if constexpr (M_TOK == 1) {
                const int slot0 = get_slot(g_idx, 0);
                const int tok0  = slot0 / n_used;
                const Q81Blk* xe = x_tok + (size_t) tok0 * 64u;
                const float rdx0 = __low2float(__ldg(&xe[b0].ds));
                const float rdx1 = __low2float(__ldg(&xe[b1].ds));
                int rx0[8], rx1[8];
                const int* p0 = reinterpret_cast<const int*>(xe[b0].qs);
                const int* p1 = reinterpret_cast<const int*>(xe[b1].qs);
#pragma unroll
                for (int j = 0; j < 8; ++j) { rx0[j] = __ldg(p0 + j); rx1[j] = __ldg(p1 + j); }
                float rsx0 = 0.0f, rsx1 = 0.0f;
                if constexpr (soa_has_min(GU_T)) {
                    rsx0 = rdx0 * (float) subblock_sum32_q8(rx0);
                    rsx1 = rdx1 * (float) subblock_sum32_q8(rx1);
                }

                const GuTileT* Tg = gu_tiles + sl * 8 + warp;
                const GuTileT* Tu = Tg + 4;
#pragma unroll 1
                for (int lr = 0; lr < 16; ++lr) {
                    const float gval = warp_sum(gu_pair_m1<GU_T>(Tg, lr, lane, sb, s_gu_grid, rx0, rx1, rdx0, rdx1, rsx0, rsx1));
                    const float uval = warp_sum(gu_pair_m1<GU_T>(Tu, lr, lane, sb, s_gu_grid, rx0, rx1, rdx0, rdx1, rsx0, rsx1));
                    if (lane == 0) {
                        s_h_buf[0][warp >> 1][(warp & 1) * 16 + lr] = swiglu_clamp_val(gval, uval, clamp_limit);
                    }
                }
            } else {
                for (int idx = tid; idx < active_m * 64; idx += 128) {
                    const int t = idx >> 6;
                    const int b = idx & 63;
                    const int l = b >> 1;
                    const int h = b & 1;
                    const int tok_t = get_slot(g_idx, t) / n_used;
                    const Q81Blk& blk = x_tok[(size_t) tok_t * 64u + b];
                    const float d_val = __low2float(__ldg(&blk.ds));
                    s_dx[idx] = d_val;
                    const int* p = reinterpret_cast<const int*>(blk.qs);
                    int qsum = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int v = __ldg(p + j);
                        s_xq[(t * 2 + h) * 256 + j * 32 + l] = v;
                        if constexpr (soa_has_min(GU_T)) qsum = soa_dp4a(0x01010101, v, qsum);
                    }
                    if constexpr (soa_has_min(GU_T)) s_sx[idx] = d_val * (float) qsum;
                }
                __syncthreads();

                const GuTileT* Tg = gu_tiles + sl * 8 + warp;
                const GuTileT* Tu = Tg + 4;
                auto do_gu_pass = [&](const GuTileT* T, int lr, bool is_up) {
                    float acc[M_TOK];
                    gu_pair_smem<GU_T, M_TOK>(T, lr, lane, sb, b0, b1, s_gu_grid, s_xq, s_dx, 64, acc,
                                              soa_has_min(GU_T) ? s_sx : nullptr);
#pragma unroll
                    for (int t = 0; t < M_TOK; ++t) {
                        if (M_TOK < 4 || t < active_m) {
                            const float val = warp_sum(acc[t]);
                            if (lane == 0) {
                                float& dst_h = s_h_buf[t][warp >> 1][(warp & 1) * 16 + lr];
                                dst_h = is_up ? swiglu_clamp_val(dst_h, val, clamp_limit) : val;
                            }
                        }
                    }
                };
                if constexpr (GU_T == 12 || GU_T == 13 || GU_T == 14 || GU_T == 23) {
#pragma unroll 1
                    for (int lr = 0; lr < 16; ++lr) {
                        float ag[M_TOK], au[M_TOK];
                        if constexpr (GU_T == 12)
                            gu_pair_smem_fused_q4k<M_TOK>(Tg, Tu, lr, lane, sb, b0, b1, s_xq, s_dx, 64, s_sx, ag, au);
                        else if constexpr (GU_T == 13)
                            gu_pair_smem_fused_q5k<M_TOK>(Tg, Tu, lr, lane, sb, b0, b1, s_xq, s_dx, 64, s_sx, ag, au);
                        else if constexpr (GU_T == 14)
                            gu_pair_smem_fused_q6k<M_TOK>(Tg, Tu, lr, lane, sb, b0, b1, s_xq, s_dx, 64, ag, au);
                        else
                            gu_pair_smem_fused_iq4xs<M_TOK>(Tg, Tu, lr, lane, sb, b0, b1, s_xq, s_dx, 64, ag, au);
#pragma unroll
                        for (int t = 0; t < M_TOK; ++t) {
                            if (M_TOK < 4 || t < active_m) {
                                const float gv = warp_sum(ag[t]);
                                const float uv = warp_sum(au[t]);
                                if (lane == 0) {
                                    s_h_buf[t][warp >> 1][(warp & 1) * 16 + lr] = swiglu_clamp_val(gv, uv, clamp_limit);
                                }
                            }
                        }
                    }
                } else {
#pragma unroll 1
                    for (int lr = 0; lr < 16; ++lr) {
                        do_gu_pass(Tg, lr, false);
                        do_gu_pass(Tu, lr, true);
                    }
                }
            }

            // Phase 1b: In-SMEM Q8_1 quantization (h_q8 stays in SMEM!)
            __syncthreads();
            if (warp < 2) {
#pragma unroll
                for (int t = 0; t < M_TOK; ++t) {
                    if (M_TOK < 4 || t < active_m) quant_to_hq4(t, warp);
                }
            }
            __syncthreads();

            // Phase 2: Down slice -> weighted atomicAdd directly to L2-resident out (slice-rotated!)
            int   tok_r[M_TOK];
            float rw_r[M_TOK];
#pragma unroll
            for (int t = 0; t < M_TOK; ++t) {
                if (M_TOK < 4 || t < active_m) {
                    const int slot_t = get_slot(g_idx, t);
                    tok_r[t] = slot_t / n_used;
                    rw_r[t]  = wts[slot_t];
                } else {
                    tok_r[t] = 0;
                    rw_r[t]  = 0.f;
                }
            }

            const int lr64 = (warp & 1) * 32 + lane;
            const int w_hi = warp >> 1;

            if constexpr (M_TOK == 1) {
                // Branchless 2-stage software pipeline across it_raw = 0..14 + epilogue 15!
                int it0   = it_shift & 15;
                int t64_0 = it0 * 2 + w_hi;
                int row_0 = t64_0 * 64 + lr64;
                DnRaw<DN_T> cur = load_dn_raw<DN_T>(dn_base + t64_0, lr64, d_ptr, row_0, sl & 3);

                auto emit_dn = [&](int row_out, const DnRaw<DN_T>& raw) {
                    float acc[1];
                    eval_dn_raw<DN_T, 1>(raw, s_dn_grid, s_hq4, s_hd, 0, 1, kSliceSb * 2, kSliceSb, acc,
                                         soa_has_min(DN_T) ? s_hsx : nullptr);
                    const float val = rw_r[0] * acc[0];
                    if constexpr (DET_INT32) atomicAdd(out_i32 + (size_t) tok_r[0] * kDownOut + row_out, __float2int_rn(val * kMoeDetFixScale));
                    else                     atomicAdd(out_f32 + (size_t) tok_r[0] * kDownOut + row_out, val);
                };

#pragma unroll 1
                for (int it_raw = 0; it_raw < 15; ++it_raw) {
                    const int it1   = (it_raw + 1 + it_shift) & 15;
                    const int t64_1 = it1 * 2 + w_hi;
                    const int row_1 = t64_1 * 64 + lr64;
                    const DnRaw<DN_T> nxt = load_dn_raw<DN_T>(dn_base + t64_1, lr64, d_ptr, row_1, sl & 3);
                    emit_dn(row_0, cur);
                    row_0 = row_1;
                    cur   = nxt;
                }
                emit_dn(row_0, cur);
            } else if constexpr (M_TOK == 2) {
                int it0   = it_shift & 15;
                int t64_0 = it0 * 2 + w_hi;
                int row_0 = t64_0 * 64 + lr64;
                DnRaw<DN_T> cur = load_dn_raw<DN_T>(dn_base + t64_0, lr64, d_ptr, row_0, sl & 3);
                auto emit_dn2 = [&](int row_out, const DnRaw<DN_T>& raw) {
                    float acc[2];
                    eval_dn_raw<DN_T, 2>(raw, s_dn_grid, s_hq4, s_hd, 0, 1, kSliceSb * 2, kSliceSb, acc,
                                         soa_has_min(DN_T) ? s_hsx : nullptr);
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const float val = rw_r[t] * acc[t];
                        if constexpr (DET_INT32) atomicAdd(out_i32 + (size_t) tok_r[t] * kDownOut + row_out, __float2int_rn(val * kMoeDetFixScale));
                        else                     atomicAdd(out_f32 + (size_t) tok_r[t] * kDownOut + row_out, val);
                    }
                };
#pragma unroll 1
                for (int it_raw = 0; it_raw < 15; ++it_raw) {
                    const int it1   = (it_raw + 1 + it_shift) & 15;
                    const int t64_1 = it1 * 2 + w_hi;
                    const int row_1 = t64_1 * 64 + lr64;
                    const DnRaw<DN_T> nxt = load_dn_raw<DN_T>(dn_base + t64_1, lr64, d_ptr, row_1, sl & 3);
                    emit_dn2(row_0, cur);
                    row_0 = row_1;
                    cur   = nxt;
                }
                emit_dn2(row_0, cur);
            } else {
#pragma unroll 1
                for (int it_raw = 0; it_raw < 16; ++it_raw) {
                    const int it   = (it_raw + it_shift) & 15;
                    const int t64  = it * 2 + w_hi;
                    const int row  = t64 * 64 + lr64;
                    const DnRaw<DN_T> raw = load_dn_raw<DN_T>(dn_base + t64, lr64, d_ptr, row, sl & 3);
                    float acc[M_TOK];
                    eval_dn_raw<DN_T, M_TOK>(raw, s_dn_grid, s_hq4, s_hd, 0, 1, kSliceSb * 2, kSliceSb, acc,
                                             soa_has_min(DN_T) ? s_hsx : nullptr);
#pragma unroll
                    for (int t = 0; t < M_TOK; ++t) {
                        if (M_TOK < 4 || t < active_m) {
                            const float val = rw_r[t] * acc[t];
                            if constexpr (DET_INT32) atomicAdd(out_i32 + (size_t) tok_r[t] * kDownOut + row, __float2int_rn(val * kMoeDetFixScale));
                            else                     atomicAdd(out_f32 + (size_t) tok_r[t] * kDownOut + row, val);
                        }
                    }
                }
            }
            __syncthreads();
        };

        if      (cur_m == 1) run_slice(std::integral_constant<int, 1>{});
        else if (cur_m == 2) run_slice(std::integral_constant<int, 2>{});
        else                 run_slice(std::integral_constant<int, 4>{});
    }
}

// ============================================================================
// 3. Unfused Tile-Local SoA MmvqIds Kernels (for STRATA_MOE_PERSISTENT=0 & mixed-family layers)
//    All kernels 0 B STACK, 0 B LOCAL, <= 12 KiB SMEM!
// ============================================================================
template <int T>
__global__ void __launch_bounds__(128, 4) soa_mmvq_ids_gate_up_kernel(MmvqIds ids, int rr, int n_ff) {
    static_assert(moe_soa_type_any(T));
    using TileT = typename SoaTraits<T>::GuTile;
    constexpr int kGridN = SoaTraits<T>::kGridWords;

    __shared__ uint32_t s_grid[kGridN];
    __shared__ int      s_xq[4 * 512];   // 8 KiB
    __shared__ float    s_dx[4 * 64];    // 1 KiB
    __shared__ float    s_sx[soa_has_min(T) ? (4 * 64) : 1];

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;

    soa_load_grid128<T>(s_grid, tid);
    __syncthreads();

    const MoeLptGroups* grp = reinterpret_cast<const MoeLptGroups*>(ids.group_buf);
    const int U = grp ? grp->count : rr;
    const int tiles_per_exp = (n_ff >> 6) * 8;
    const int tile_shift = (n_ff == 256) ? 5 : 6;
    const int total_tiles = U * tiles_per_exp;
    const int t_begin = (int) (((int64_t) blockIdx.x * total_tiles) / gridDim.x);
    const int t_end   = (int) (((int64_t) (blockIdx.x + 1) * total_tiles) / gridDim.x);
    const int sb = lane >> 2;
    const int b0 = lane * 2;
    const int b1 = b0 + 1;

    int prev_g = -1, cur_m = 0, cur_e = 0;
    int rx0[8], rx1[8];
    float rdx0 = 0.f, rdx1 = 0.f;
    float rsx0 = 0.f, rsx1 = 0.f;

    for (int ti = t_begin; ti < t_end; ++ti) {
        const int g_idx = ti >> tile_shift;
        const int loc_t = ti & (tiles_per_exp - 1);
        const int s8    = loc_t >> 3;
        const int in_s8 = loc_t & 7;
        const bool is_up = (in_s8 >= 4);
        const int row_base = (is_up ? n_ff : 0) + s8 * 64 + (in_s8 & 3) * 16;

        if (g_idx != prev_g) {
            prev_g = g_idx;
            cur_e = grp ? grp->expert[g_idx] : ids.ids[g_idx];
            cur_m = grp ? (int) grp->n[g_idx] : 1;
            if (cur_m == 1) {
                const int slot0 = grp ? (int) grp->slot[g_idx][0] : g_idx;
                const int x_idx = slot0 / ids.x_every;
                const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(
                    reinterpret_cast<const uint8_t*>(ids.x) + (size_t) x_idx * ids.x_stride);
                rdx0 = __low2float(__ldg(&xe[b0].ds));
                rdx1 = __low2float(__ldg(&xe[b1].ds));
                const int* p0 = reinterpret_cast<const int*>(xe[b0].qs);
                const int* p1 = reinterpret_cast<const int*>(xe[b1].qs);
#pragma unroll
                for (int j = 0; j < 8; ++j) { rx0[j] = __ldg(p0 + j); rx1[j] = __ldg(p1 + j); }
                if constexpr (soa_has_min(T)) {
                    rsx0 = rdx0 * (float) subblock_sum32_q8(rx0);
                    rsx1 = rdx1 * (float) subblock_sum32_q8(rx1);
                }
            }
        }

        const TileT* Tile = reinterpret_cast<const TileT*>(
            reinterpret_cast<const uint8_t*>(ids.table[cur_e]) + ids.offset) + loc_t;

        if (cur_m == 1) {
            const int slot0 = grp ? (int) grp->slot[g_idx][0] : g_idx;
            float* y_dst = ids.y + (size_t) slot0 * ids.y_stride + row_base;
#pragma unroll 1
            for (int it = 0; it < 4; ++it) {
                const int lr = it * 4 + warp;
                const float acc = warp_sum(gu_pair_m1<T>(Tile, lr, lane, sb, s_grid, rx0, rx1, rdx0, rdx1, rsx0, rsx1));
                if (lane == 0) y_dst[lr] = acc;
            }
        } else {
            // Process cur_m (up to 8 if un-LPT grouped!) in chunks of <= 4
            for (int t0 = 0; t0 < cur_m; t0 += 4) {
                const int n_loc = min(4, cur_m - t0);
                __syncthreads();
                for (int idx = tid; idx < n_loc * 64; idx += 128) {
                    const int t = idx >> 6;
                    const int b = idx & 63;
                    const int l = b >> 1;
                    const int h = b & 1;
                    const int slot_t = (int) grp->slot[g_idx][t0 + t];
                    const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(
                        reinterpret_cast<const uint8_t*>(ids.x) + (size_t) (slot_t / ids.x_every) * ids.x_stride);
                    const float d_val = __low2float(__ldg(&xe[b].ds));
                    s_dx[idx] = d_val;
                    const int* p = reinterpret_cast<const int*>(xe[b].qs);
                    int qsum = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int v = __ldg(p + j);
                        s_xq[(t * 2 + h) * 256 + j * 32 + l] = v;
                        if constexpr (soa_has_min(T)) qsum = soa_dp4a(0x01010101, v, qsum);
                    }
                    if constexpr (soa_has_min(T)) s_sx[idx] = d_val * (float) qsum;
                }
                __syncthreads();
#pragma unroll 1
                for (int it = 0; it < 4; ++it) {
                    const int lr = it * 4 + warp;
                    float acc4[4];
                    gu_pair_smem<T, 4>(Tile, lr, lane, sb, b0, b1, s_grid, s_xq, s_dx, 64, acc4,
                                       soa_has_min(T) ? s_sx : nullptr);
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < n_loc) {
                            const float acc = warp_sum(acc4[t]);
                            if (lane == 0) {
                                const int slot_t = (int) grp->slot[g_idx][t0 + t];
                                ids.y[(size_t) slot_t * ids.y_stride + row_base + lr] = acc;
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int T>
__global__ void __launch_bounds__(128, 4) soa_mmvq_ids_down_kernel(MmvqIds ids, int rr, int n_ff) {
    static_assert(moe_soa_type_any(T));
    using TileT  = typename SoaTraits<T>::DnTile;
    using ScaleT = typename SoaTraits<T>::ScaleT;
    constexpr int kGridN = SoaTraits<T>::kGridWords;

    __shared__ uint32_t s_grid[kGridN];
    __shared__ alignas(16) int4 s_xq4[4 * 16 * 2];  // 2 KiB
    __shared__ float            s_dx[4 * 16];       // 256 B
    __shared__ float            s_sx[soa_has_min(T) ? (4 * 16) : 1];

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;

    soa_load_grid128<T>(s_grid, tid);
    __syncthreads();

    const MoeLptGroups* grp = reinterpret_cast<const MoeLptGroups*>(ids.group_buf);
    const int U = grp ? grp->count : rr;
    const int total_chunks = U * 16;  // 16 chunks of 128 rows = 2048 rows
    const int c_begin = (int) (((int64_t) blockIdx.x * total_chunks) / gridDim.x);
    const int c_end   = (int) (((int64_t) (blockIdx.x + 1) * total_chunks) / gridDim.x);

    auto load_x_block = [&](int idx, const Q81Blk* xe, int b) {
        const float d_val = __low2float(__ldg(&xe[b].ds));
        s_dx[idx] = d_val;
        const int* p = reinterpret_cast<const int*>(xe[b].qs);
        const int4 v0 = make_int4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
        const int4 v1 = make_int4(__ldg(p + 4), __ldg(p + 5), __ldg(p + 6), __ldg(p + 7));
        s_xq4[idx * 2 + 0] = v0;
        s_xq4[idx * 2 + 1] = v1;
        if constexpr (soa_has_min(T)) {
            int qsum = 0;
            qsum = soa_dp4a(0x01010101, v0.x, qsum);
            qsum = soa_dp4a(0x01010101, v0.y, qsum);
            qsum = soa_dp4a(0x01010101, v0.z, qsum);
            qsum = soa_dp4a(0x01010101, v0.w, qsum);
            qsum = soa_dp4a(0x01010101, v1.x, qsum);
            qsum = soa_dp4a(0x01010101, v1.y, qsum);
            qsum = soa_dp4a(0x01010101, v1.z, qsum);
            qsum = soa_dp4a(0x01010101, v1.w, qsum);
            s_sx[idx] = d_val * (float) qsum;
        }
    };

    const int n_slices = n_ff >> 6;
    const int n_q8 = n_ff >> 5;
    const int q8_shift = (n_q8 == 8) ? 3 : 4;
    int prev_g = -1, cur_e = 0, cur_m = 0;
    for (int ch = c_begin; ch < c_end; ++ch) {
        const int g_idx = ch >> 4;
        const int t64   = (ch & 15) * 2 + (warp >> 1);
        const int lr64  = (warp & 1) * 32 + lane;
        const int row   = t64 * 64 + lr64;

        if (g_idx != prev_g) {
            prev_g = g_idx;
            cur_e = grp ? grp->expert[g_idx] : ids.ids[g_idx];
            cur_m = grp ? (int) grp->n[g_idx] : 1;
            if (cur_m <= 4) {
                __syncthreads();
                for (int idx = tid; idx < cur_m * n_q8; idx += 128) {
                    const int t = idx >> q8_shift;
                    const int b = idx & (n_q8 - 1);
                    const int slot_t = grp ? (int) grp->slot[g_idx][t] : g_idx;
                    const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(
                        reinterpret_cast<const uint8_t*>(ids.x) + (size_t) (slot_t / ids.x_every) * ids.x_stride);
                    load_x_block(idx, xe, b);
                }
                __syncthreads();
            }
        }

        const TileT* dn_slices = reinterpret_cast<const TileT*>(
            reinterpret_cast<const uint8_t*>(ids.table[cur_e]) + ids.offset);
        ScaleT dv0 = 0, dv1 = 0;
        if constexpr (T != 8) {
            const ScaleT* dn_d = reinterpret_cast<const ScaleT*>(dn_slices + n_slices * 32);
            dv0 = __ldcs(dn_d + row);
            dv1 = (n_slices > 4) ? __ldcs(dn_d + kDownOut + row) : dv0;
        }

        if (cur_m == 1) {
            float acc = 0.f;
#pragma unroll 1
            for (int s8 = 0; s8 < n_slices; ++s8) {
                const DnRaw<T> raw = load_dn_raw_with_d<T>(dn_slices + s8 * 32 + t64, lr64, (s8 < 4) ? dv0 : dv1, s8 & 3);
                float out1[1];
                const int b0 = s8 * 2, b1 = b0 + 1;
                eval_dn_raw<T, 1>(raw, s_grid, s_xq4, s_dx, b0, b1, n_q8 * 2, n_q8, out1, soa_has_min(T) ? s_sx : nullptr);
                acc += out1[0];
            }
            const int slot0 = grp ? (int) grp->slot[g_idx][0] : g_idx;
            ids.y[(size_t) slot0 * ids.y_stride + row] = acc;
        } else {
            for (int t0 = 0; t0 < cur_m; t0 += 4) {
                const int n_loc = min(4, cur_m - t0);
                if (cur_m > 4) {
                    __syncthreads();
                    for (int idx = tid; idx < n_loc * n_q8; idx += 128) {
                        const int t = idx >> q8_shift;
                        const int b = idx & (n_q8 - 1);
                        const int slot_t = (int) grp->slot[g_idx][t0 + t];
                        const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(
                            reinterpret_cast<const uint8_t*>(ids.x) + (size_t) (slot_t / ids.x_every) * ids.x_stride);
                        load_x_block(idx, xe, b);
                    }
                    __syncthreads();
                }
                float acc[4] = {};
#pragma unroll 1
                for (int s8 = 0; s8 < n_slices; ++s8) {
                    const DnRaw<T> raw = load_dn_raw_with_d<T>(dn_slices + s8 * 32 + t64, lr64, (s8 < 4) ? dv0 : dv1, s8 & 3);
                    float out4[4];
                    const int b0 = s8 * 2, b1 = b0 + 1;
                    eval_dn_raw<T, 4>(raw, s_grid, s_xq4, s_dx, b0, b1, n_q8 * 2, n_q8, out4, soa_has_min(T) ? s_sx : nullptr);
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < n_loc) acc[t] += out4[t];
                    }
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_loc) {
                        const int slot_t = (int) grp->slot[g_idx][t0 + t];
                        ids.y[(size_t) slot_t * ids.y_stride + row] = acc[t];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Host-Routed MmvqSlots SoA Fallback Kernels (prompt tail 9 <= n < kStageRows)
// ============================================================================
template <int T>
__global__ void __launch_bounds__(128, 4) soa_mmvq_slots_gate_up_kernel(MmvqSlots slots, int count, int n_ff) {
    static_assert(moe_soa_type_any(T));
    using TileT = typename SoaTraits<T>::GuTile;
    constexpr int kGridN = SoaTraits<T>::kGridWords;
    __shared__ uint32_t s_grid[kGridN];

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    soa_load_grid128<T>(s_grid, tid);
    __syncthreads();

    const int j = (int) blockIdx.y;
    if (j >= count) return;
    const int loc_t = (int) blockIdx.x;
    const int s8    = loc_t >> 3;
    const int in_s8 = loc_t & 7;
    const bool is_up = (in_s8 >= 4);
    const int row_base = (is_up ? n_ff : 0) + s8 * 64 + (in_s8 & 3) * 16;

    const int sb = lane >> 2;
    const int b0 = lane * 2, b1 = b0 + 1;
    const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(slots.x[j]);
    const float rdx0 = __low2float(__ldg(&xe[b0].ds));
    const float rdx1 = __low2float(__ldg(&xe[b1].ds));
    int rx0[8], rx1[8];
    const int* p0 = reinterpret_cast<const int*>(xe[b0].qs);
    const int* p1 = reinterpret_cast<const int*>(xe[b1].qs);
#pragma unroll
    for (int k = 0; k < 8; ++k) { rx0[k] = __ldg(p0 + k); rx1[k] = __ldg(p1 + k); }
    float rsx0 = 0.0f, rsx1 = 0.0f;
    if constexpr (soa_has_min(T)) {
        rsx0 = rdx0 * (float) subblock_sum32_q8(rx0);
        rsx1 = rdx1 * (float) subblock_sum32_q8(rx1);
    }

    const TileT* Tile = reinterpret_cast<const TileT*>(slots.w[j]) + loc_t;
    float* y_dst = slots.y[j] + row_base;
#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        const int lr = it * 4 + warp;
        const float acc = warp_sum(gu_pair_m1<T>(Tile, lr, lane, sb, s_grid, rx0, rx1, rdx0, rdx1, rsx0, rsx1));
        if (lane == 0) y_dst[lr] = acc;
    }
}

template <int T>
__global__ void __launch_bounds__(128, 4) soa_mmvq_slots_down_kernel(MmvqSlots slots, int count, int n_ff) {
    static_assert(moe_soa_type_any(T));
    using TileT  = typename SoaTraits<T>::DnTile;
    using ScaleT = typename SoaTraits<T>::ScaleT;
    constexpr int kGridN = SoaTraits<T>::kGridWords;

    __shared__ uint32_t s_grid[kGridN];
    __shared__ alignas(16) int4 s_xq4[16 * 2];
    __shared__ float            s_dx[16];
    __shared__ float            s_sx[soa_has_min(T) ? 16 : 1];

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    soa_load_grid128<T>(s_grid, tid);
    const int j = (int) blockIdx.y;
    if (j >= count) return;
    const int n_slices = n_ff >> 6;
    const int n_q8 = n_ff >> 5;
    if (tid < n_q8) {
        const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(slots.x[j]);
        const float d_val = __low2float(__ldg(&xe[tid].ds));
        s_dx[tid] = d_val;
        const int* p = reinterpret_cast<const int*>(xe[tid].qs);
        const int4 v0 = make_int4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
        const int4 v1 = make_int4(__ldg(p + 4), __ldg(p + 5), __ldg(p + 6), __ldg(p + 7));
        s_xq4[tid * 2 + 0] = v0;
        s_xq4[tid * 2 + 1] = v1;
        if constexpr (soa_has_min(T)) {
            int qsum = 0;
            qsum = soa_dp4a(0x01010101, v0.x, qsum);
            qsum = soa_dp4a(0x01010101, v0.y, qsum);
            qsum = soa_dp4a(0x01010101, v0.z, qsum);
            qsum = soa_dp4a(0x01010101, v0.w, qsum);
            qsum = soa_dp4a(0x01010101, v1.x, qsum);
            qsum = soa_dp4a(0x01010101, v1.y, qsum);
            qsum = soa_dp4a(0x01010101, v1.z, qsum);
            qsum = soa_dp4a(0x01010101, v1.w, qsum);
            s_sx[tid] = d_val * (float) qsum;
        }
    }
    __syncthreads();

    const int t64  = (int) blockIdx.x * 2 + (warp >> 1);
    const int lr64 = (warp & 1) * 32 + lane;
    const int row  = t64 * 64 + lr64;

    const TileT* dn_slices = reinterpret_cast<const TileT*>(slots.w[j]);
    ScaleT dv0 = 0, dv1 = 0;
    if constexpr (T != 8) {
        const ScaleT* dn_d = reinterpret_cast<const ScaleT*>(dn_slices + n_slices * 32);
        dv0 = __ldcs(dn_d + row);
        dv1 = (n_slices > 4) ? __ldcs(dn_d + kDownOut + row) : dv0;
    }
    float acc = 0.f;
#pragma unroll 1
    for (int s8 = 0; s8 < n_slices; ++s8) {
        const DnRaw<T> raw = load_dn_raw_with_d<T>(dn_slices + s8 * 32 + t64, lr64, (s8 < 4) ? dv0 : dv1, s8 & 3);
        float out1[1];
        const int b0 = s8 * 2, b1 = b0 + 1;
        eval_dn_raw<T, 1>(raw, s_grid, s_xq4, s_dx, b0, b1, n_q8 * 2, n_q8, out1, soa_has_min(T) ? s_sx : nullptr);
        acc += out1[0];
    }
    slots.y[j][row] = acc;
}

// SHALE_V08_TP2_PHASE2C: 64-CTA 2-Way Sub-Slice Persistent MoE for TP=2 (n_ff=256, n_slices=4, M=1..2)
// Doubles SM utilization on 68-SM sm_75 from 32 CTAs (47%) -> 64 CTAs (94%), 0 spill, DET_INT32 bit-deterministic.
template <int T> struct DnRawSub {
    uint2    qv;
    uint32_t sv;
    uint32_t aux;
    uint16_t dv;
};
template <> struct DnRawSub<12> {
    uint4    qv;
    uint32_t sc12;
    uint32_t dmv;
};
template <> struct DnRawSub<13> {
    uint4    qv;
    uint32_t qh;
    uint32_t sc12;
    uint32_t dmv;
};
// SHALE_V082_Q6K_Q80_SOA_MOE_V3: Full-subblock prefetched DnRawSub<14/8> for TP=2 64-CTA s4_split2 M=1..2 true 2-stage pipeline!
template <> struct DnRawSub<14> {
    uint4    ql;
    uint2    qh;
    uint16_t sc16;
    uint16_t dv;
};
template <> struct DnRawSub<8> {
    uint4    q0;
    uint4    q1;
    uint16_t dw;
};
// SHALE_V082_IQ4XS_SOA_MOE_V1: Ultra-compact 5-reg DnRawSub<23> for TP=2 64-CTA s4_split2 M=1..2 true 2-stage pipeline!
template <> struct DnRawSub<23> {
    uint4    qv;
    uint32_t sc_d;  // [15:0]=fp16 d, [21:16]=ls (0..63)
};

template <int T>
__device__ __forceinline__ DnRawSub<T> load_dn_raw_sub(
    const typename SoaTraits<T>::DnTile* Tile, int lr64,
    const typename SoaTraits<T>::ScaleT* d_ptr, int d_off, int sub, int q_pair = 0) {
    DnRawSub<T> r{};
    if constexpr (T == 23) {
        const uint32_t d_sh = __ldcs(d_ptr + d_off);
        const uint32_t sc_l = (uint32_t) __ldcs(Tile->scales_l + lr64);
        const uint32_t sh4  = (d_sh >> (16 + 4 * q_pair)) & 0xFu;
        const uint32_t ls   = sub ? ((sc_l >> 4) | ((sh4 & 0xCu) << 2))
                                  : ((sc_l & 0xFu) | ((sh4 & 3u) << 4));
        r.sc_d = (d_sh & 0xFFFFu) | (ls << 16);
        r.qv   = __ldcs(reinterpret_cast<const uint4*>(sub ? Tile->qs_od : Tile->qs_ev) + lr64);
    } else if constexpr (T == 8) {
        (void) q_pair;
        (void) d_ptr; (void) d_off;
        const uint32_t d2 = __ldcs(Tile->d2 + lr64);
        r.dw = (uint16_t) (sub ? (d2 >> 16) : (d2 & 0xFFFFu));
        r.q0 = __ldcs(reinterpret_cast<const uint4*>(sub ? Tile->qs_od0 : Tile->qs_ev0) + lr64);
        r.q1 = __ldcs(reinterpret_cast<const uint4*>(sub ? Tile->qs_od1 : Tile->qs_ev1) + lr64);
    } else if constexpr (T == 14) {
        r.dv   = __ldcs(d_ptr + d_off);
        const uint32_t sc32 = __ldcs(Tile->scales + lr64);
        r.sc16 = (uint16_t) (sub ? (sc32 >> 16) : (sc32 & 0xFFFFu));
        r.ql   = __ldcs(reinterpret_cast<const uint4*>(sub ? Tile->ql_od : Tile->ql_ev) + lr64);
        r.qh   = __ldcs(reinterpret_cast<const uint2*>(sub ? Tile->qh_od : Tile->qh_ev) + lr64);
    } else if constexpr (T == 12) {
        const auto dv = __ldcs(d_ptr + d_off);
        r.dmv = dv;
        r.qv  = __ldcs(reinterpret_cast<const uint4*>(sub ? Tile->qs_od : Tile->qs_ev) + lr64);
        const uint32_t sc24 = (uint32_t) __ldcs(Tile->sc_lo + lr64) | ((uint32_t) __ldcs(Tile->sc_hi + lr64) << 16);
        r.sc12 = (sc24 >> (12 * sub)) & 0xFFFu;
    } else if constexpr (T == 13) {
        const auto dv = __ldcs(d_ptr + d_off);
        r.dmv = dv;
        r.qv  = __ldcs(reinterpret_cast<const uint4*>(sub ? Tile->qs_od : Tile->qs_ev) + lr64);
        r.qh  = __ldcs(Tile->qh + lr64 * 2 + sub);
        const uint32_t sc24 = (uint32_t) __ldcs(Tile->sc_lo + lr64) | ((uint32_t) __ldcs(Tile->sc_hi + lr64) << 16);
        r.sc12 = (sc24 >> (12 * sub)) & 0xFFFu;
    } else if constexpr (T == 11) {
        r.dv  = __ldcs(d_ptr + d_off);
        r.qv  = __ldcs(reinterpret_cast<const uint2*>(Tile->qs) + lr64 * 2 + sub);
        r.sv  = __ldcs(Tile->hm + lr64 * 2 + sub);
        const uint32_t sc24 = (uint32_t) __ldcs(Tile->sc_lo + lr64) | ((uint32_t) __ldcs(Tile->sc_hi + lr64) << 16);
        r.aux = (sc24 >> (12 * sub)) & 0xFFFu;
    } else if constexpr (T == 21) {
        r.dv  = __ldcs(d_ptr + d_off);
        r.qv  = __ldcs(reinterpret_cast<const uint2*>(Tile->qs) + lr64 * 2 + sub);
        r.sv  = __ldcs(Tile->signs + lr64 * 2 + sub);
        const uint32_t qh = (uint32_t) ((__ldcs(Tile->qh + lr64) >> (8 * sub)) & 0xFFu);
        const uint32_t sc = (uint32_t) ((__ldcs(Tile->scales + lr64) >> (4 * sub)) & 0xFu);
        r.aux = qh | (sc << 8);
    } else if constexpr (T == 18) {
        r.dv  = __ldcs(d_ptr + d_off);
        r.qv  = __ldcs(reinterpret_cast<const uint2*>(Tile->qs) + lr64 * 2 + sub);
        r.sv  = __ldcs(Tile->ss + lr64 * 2 + sub);
    } else if constexpr (T == 16) {
        r.dv  = __ldcs(d_ptr + d_off);
        r.qv  = __ldcs(reinterpret_cast<const uint2*>(Tile->qs) + lr64 * 2 + sub);
    } else if constexpr (T == 17) {
        r.dv  = __ldcs(d_ptr + d_off);
        r.qv  = __ldcs(reinterpret_cast<const uint2*>(Tile->qs) + lr64 * 2 + sub);
        r.aux = (uint32_t) ((__ldcs(Tile->scales + lr64) >> (8 * sub)) & 0xFFu);
    } else {
        r.dv  = __ldcs(d_ptr + d_off);
        r.qv.x = __ldcs(Tile->qs + lr64 * 2 + sub);
        r.sv   = __ldcs(Tile->signs + lr64 * 2 + sub);
        const uint32_t qh = (uint32_t) ((__ldcs(Tile->qh + lr64) >> (8 * sub)) & 0xFFu);
        const uint32_t sc = (uint32_t) ((__ldcs(Tile->scales + lr64) >> (8 * sub)) & 0xFFu);
        r.aux = qh | (sc << 8);
    }
    return r;
}

template <int T, int M>
__device__ __forceinline__ void eval_dn_raw_sub(
    const DnRawSub<T>& r, const uint32_t* __restrict__ s_grid,
    const int4* __restrict__ s_xq4, const float* __restrict__ s_dx,
    int sb_stride_u4, int dx_stride, float (&out)[M],
    const float* __restrict__ s_sx = nullptr) {
    if constexpr (T == 23) {
        const float d_sb = __half2float(__ushort_as_half((uint16_t) (r.sc_d & 0xFFFFu)));
        const int ls = (int) ((r.sc_d >> 16) & 63u) - 32;
        int s0[M] = {};
        subblock_dp4a_iq4xs_u4<M>(r.qv, s_xq4, 0, sb_stride_u4, s0);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = d_sb * s_dx[t * dx_stride] * (float) (s0[t] * ls);
        }
    } else if constexpr (T == 14) {
        const float d_sb = __half2float(__ushort_as_half(r.dv));
        const int sc_lo = (int) (int8_t) (r.sc16 & 0xFFu);
        const int sc_hi = (int) (int8_t) ((r.sc16 >> 8) & 0xFFu);
        int s_lo[M] = {}, s_hi[M] = {};
        subblock_dp4a_q6k_u4<M>(r.ql, r.qh, s_xq4, 0, sb_stride_u4, s_lo, s_hi);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = d_sb * s_dx[t * dx_stride] * (float) (s_lo[t] * sc_lo + s_hi[t] * sc_hi);
        }
    } else if constexpr (T == 8) {
        const float dw = __half2float(__ushort_as_half(r.dw));
        int s0[M] = {};
        subblock_dp4a_q8_half_u4<M>(r.q0, s_xq4, 0, 0, sb_stride_u4, s0);
        subblock_dp4a_q8_half_u4<M>(r.q1, s_xq4, 0, 1, sb_stride_u4, s0);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = dw * s_dx[t * dx_stride] * (float) s0[t];
        }
    } else if constexpr (T == 12) {
        const float d_sb    = __half2float(__ushort_as_half((uint16_t) (r.dmv & 0xFFFFu)));
        const float dmin_sb = __half2float(__ushort_as_half((uint16_t) (r.dmv >> 16)));
        int s0[M] = {};
        subblock_dp4a_q4k_u4<M>(r.qv, s_xq4, 0, sb_stride_u4, s0);
        const float dw = d_sb * (float) (r.sc12 & 63u);
        const float mw = dmin_sb * (float) ((r.sc12 >> 6) & 63u);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = dw * s_dx[t * dx_stride] * (float) s0[t] - mw * s_sx[t * dx_stride];
        }
    } else if constexpr (T == 13) {
        const float d_sb    = __half2float(__ushort_as_half((uint16_t) (r.dmv & 0xFFFFu)));
        const float dmin_sb = __half2float(__ushort_as_half((uint16_t) (r.dmv >> 16)));
        int s0[M] = {};
        subblock_dp4a_q5k_u4<M>(r.qv, r.qh, s_xq4, 0, sb_stride_u4, s0);
        const float dw = d_sb * (float) (r.sc12 & 63u);
        const float mw = dmin_sb * (float) ((r.sc12 >> 6) & 63u);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = dw * s_dx[t * dx_stride] * (float) s0[t] - mw * s_sx[t * dx_stride];
        }
    } else if constexpr (T == 11) {
        const float d_sb = __half2float(__ushort_as_half(r.dv));
        const int sc_lo = (int) (r.aux & 63u) - 32;
        const int sc_hi = (int) ((r.aux >> 6) & 63u) - 32;
        int s_lo[M] = {}, s_hi[M] = {};
        subblock_dp4a_q3k_u4<M>(r.qv.x, r.qv.y, r.sv, s_xq4, 0, sb_stride_u4, s_lo, s_hi);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = d_sb * s_dx[t * dx_stride] * (float) (s_lo[t] * sc_lo + s_hi[t] * sc_hi);
        }
    } else {
        const float d_sb = __half2float(__ushort_as_half(r.dv));
        if constexpr (T == 21 || T == 18 || T == 16) {
            int s0[M] = {};
            if constexpr (T == 21) {
                const float dw = d_sb * (float) (1 + 2 * (int) ((r.aux >> 8) & 0xFu));
                subblock_dp4a_iq3s_u4<M>(r.qv.x, r.qv.y, r.sv, r.aux & 0xFFu, s_grid, s_xq4, 0, sb_stride_u4, s0);
#pragma unroll
                for (int t = 0; t < M; ++t) out[t] = dw * s_dx[t * dx_stride] * (float) s0[t];
            } else if constexpr (T == 18) {
                const float dw = d_sb * 0.25f * (float) (1 + 2 * (int) (r.sv >> 28));
                subblock_dp4a_iq3xxs_u4<M>(r.qv.x, r.qv.y, r.sv, s_grid, s_xq4, 0, sb_stride_u4, s0);
#pragma unroll
                for (int t = 0; t < M; ++t) out[t] = dw * s_dx[t * dx_stride] * (float) s0[t];
            } else {
                const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
                const int ls = (int) (r.qv.y >> 27) | 1;
                subblock_dp4a_iq2xxs_u4<M>(r.qv.x, r.qv.y, g2, s_xq4, 0, sb_stride_u4, s0);
#pragma unroll
                for (int t = 0; t < M; ++t) out[t] = d_sb * s_dx[t * dx_stride] * (float) ((s0[t] * ls) / 8);
            }
        } else {
            const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
            int s_lo[M] = {}, s_hi[M] = {};
            int sc = 0;
            if constexpr (T == 17) {
                subblock_dp4a_iq2xs_u4<M>(r.qv.x, r.qv.y, g2, s_xq4, 0, sb_stride_u4, s_lo, s_hi);
                sc = (int) (r.aux & 0xFFu);
            } else {
                subblock_dp4a_iq2s_u4<M>(r.qv.x, r.sv, r.aux & 0xFFu, g2, s_xq4, 0, sb_stride_u4, s_lo, s_hi);
                sc = (int) ((r.aux >> 8) & 0xFFu);
            }
            const int ls0 = sc & 0xF, ls1 = sc >> 4;
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const int q0 = (s_lo[t] * ls0 + s_hi[t] * ls1 + (s_lo[t] + s_hi[t]) / 2) / 4;
                out[t] = d_sb * s_dx[t * dx_stride] * (float) q0;
            }
        }
    }
}

template <int GU_T, int DN_T, bool DET_INT32>
__global__ void __launch_bounds__(128, 6) persistent_slice_fused_moe_s4_split2_kernel(
    const void* const* __restrict__ table,
    size_t down_offset,
    const MoeLptGroups* __restrict__ grp,
    const float* __restrict__ wts,
    const Q81Blk* __restrict__ x_tok,
    float clamp_limit,
    int n_used,
    float* __restrict__ out_f32,
    int32_t* __restrict__ out_i32) {
    static_assert(moe_soa_type_any(GU_T) && moe_soa_type_any(DN_T));
    constexpr bool kSameFmt = (GU_T == DN_T);
    constexpr int  kGridGu  = SoaTraits<GU_T>::kGridWords;
    constexpr int  kGridDn  = kSameFmt ? 4 : SoaTraits<DN_T>::kGridWords;

    using GuTileT  = typename SoaTraits<GU_T>::GuTile;
    using DnTileT  = typename SoaTraits<DN_T>::DnTile;
    using DnScaleT = typename SoaTraits<DN_T>::ScaleT;

    __shared__ uint32_t s_grid_gu[kGridGu];
    __shared__ uint32_t s_grid_dn[kGridDn];
    __shared__ int      s_xq[2 * 512];
    __shared__ float    s_dx[2 * 64];
    __shared__ float    s_sx[soa_has_min(GU_T) ? (2 * 64) : 1];
    __shared__ float    s_h_buf[2][32];
    __shared__ alignas(16) int4 s_hq4[2 * 2];
    __shared__ float    s_hd[2];
    __shared__ float    s_hsx[soa_has_min(DN_T) ? 2 : 1];
    __shared__ int      s_task;

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;

    soa_load_grid128<GU_T>(s_grid_gu, tid);
    if constexpr (!kSameFmt) soa_load_grid128<DN_T>(s_grid_dn, tid);
    __syncthreads();

    const uint32_t* s_gu_grid = s_grid_gu;
    const uint32_t* s_dn_grid = kSameFmt ? s_grid_gu : s_grid_dn;

    const int U = grp->count;
    const int total_tasks = U * 8;   // 4 slices x 2 sub-slices = 8 tasks/expert (64 CTAs @ M=1!)
    const int sb = lane >> 2;
    const int b0 = lane * 2;
    const int b1 = b0 + 1;

    auto quant_to_hq4 = [&](int t) {
        const float h = s_h_buf[t][lane];
        const float amax = warp_max(fabsf(h));
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t qi = q8_1_quant(h, d, amax);
        const uint32_t qb  = (uint32_t) qi & 0xFFu;
        const uint32_t b_1 = __shfl_down_sync(0xffffffffu, qb, 1);
        const uint32_t b_2 = __shfl_down_sync(0xffffffffu, qb, 2);
        const uint32_t b_3 = __shfl_down_sync(0xffffffffu, qb, 3);
        const int packed = (int) (qb | (b_1 << 8) | (b_2 << 16) | (b_3 << 24));
        if ((lane & 3) == 0) reinterpret_cast<int*>(s_hq4)[t * 8 + (lane >> 2)] = packed;
        const float d_f16 = __half2float(__float2half(d));
        if constexpr (soa_has_min(DN_T)) {
            const int sum_q = warp_sum_i32((int) qi);
            if (lane == 0) s_hsx[t] = d_f16 * (float) sum_q;
        }
        if (lane == 0) s_hd[t] = d_f16;
    };

    int* work_ctr_ptr = const_cast<int*>(&grp->work_ctr);

    while (true) {
        if (tid == 0) s_task = atomicAdd(work_ctr_ptr, 1);
        __syncthreads();
        const int task = s_task;
        if (task >= total_tasks) break;

        const int g_idx = task >> 3;
        const int sl    = (task >> 1) & 3;
        const int sub   = task & 1;
        const int cur_e = grp->expert[g_idx];
        const int cur_m = (int) grp->n[g_idx];

        const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(table[cur_e]);
        const GuTileT* gu_tiles = reinterpret_cast<const GuTileT*>(exp_base);
        const DnTileT* dn_base  = reinterpret_cast<const DnTileT*>(exp_base + down_offset) + sl * 32;
        const DnScaleT* d_ptr   = reinterpret_cast<const DnScaleT*>(reinterpret_cast<const DnTileT*>(exp_base + down_offset) + 4 * 32);
        const int it_shift = sl * 2 + sub;

        const int w_tile = sub * 2 + (warp >> 1);
        const int lr0    = (warp & 1) * 8;
        const GuTileT* Tg = gu_tiles + sl * 8 + w_tile;
        const GuTileT* Tu = Tg + 4;

        auto run_sub = [&](auto m_tag) {
            constexpr int M_TOK = decltype(m_tag)::value;
            if constexpr (M_TOK == 1) {
                const int slot0 = (int) grp->slot[g_idx][0];
                const int tok0  = slot0 / n_used;
                const Q81Blk* xe = x_tok + (size_t) tok0 * 64u;
                const float rdx0 = __low2float(__ldg(&xe[b0].ds));
                const float rdx1 = __low2float(__ldg(&xe[b1].ds));
                int rx0[8], rx1[8];
                const int* p0 = reinterpret_cast<const int*>(xe[b0].qs);
                const int* p1 = reinterpret_cast<const int*>(xe[b1].qs);
#pragma unroll
                for (int j = 0; j < 8; ++j) { rx0[j] = __ldg(p0 + j); rx1[j] = __ldg(p1 + j); }
                float rsx0 = 0.0f, rsx1 = 0.0f;
                if constexpr (soa_has_min(GU_T)) {
                    rsx0 = rdx0 * (float) subblock_sum32_q8(rx0);
                    rsx1 = rdx1 * (float) subblock_sum32_q8(rx1);
                }
#pragma unroll 1
                for (int j = 0; j < 8; ++j) {
                    const int lr = lr0 + j;
                    const float gval = warp_sum(gu_pair_m1<GU_T>(Tg, lr, lane, sb, s_gu_grid, rx0, rx1, rdx0, rdx1, rsx0, rsx1));
                    const float uval = warp_sum(gu_pair_m1<GU_T>(Tu, lr, lane, sb, s_gu_grid, rx0, rx1, rdx0, rdx1, rsx0, rsx1));
                    if (lane == 0) s_h_buf[0][(warp >> 1) * 16 + lr] = swiglu_clamp_val(gval, uval, clamp_limit);
                }
            } else {
                for (int idx = tid; idx < 2 * 64; idx += 128) {
                    const int t = idx >> 6;
                    const int b = idx & 63;
                    const int l = b >> 1;
                    const int h = b & 1;
                    const int tok_t = (int) grp->slot[g_idx][t] / n_used;
                    const Q81Blk& blk = x_tok[(size_t) tok_t * 64u + b];
                    const float d_val = __low2float(__ldg(&blk.ds));
                    s_dx[idx] = d_val;
                    const int* p = reinterpret_cast<const int*>(blk.qs);
                    int qsum = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int v = __ldg(p + j);
                        s_xq[(t * 2 + h) * 256 + j * 32 + l] = v;
                        if constexpr (soa_has_min(GU_T)) qsum = soa_dp4a(0x01010101, v, qsum);
                    }
                    if constexpr (soa_has_min(GU_T)) s_sx[idx] = d_val * (float) qsum;
                }
                __syncthreads();
                auto do_gu = [&](const GuTileT* T, int lr, bool is_up) {
                    float acc[2];
                    gu_pair_smem<GU_T, 2>(T, lr, lane, sb, b0, b1, s_gu_grid, s_xq, s_dx, 64, acc,
                                          soa_has_min(GU_T) ? s_sx : nullptr);
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const float val = warp_sum(acc[t]);
                        if (lane == 0) {
                            float& dst_h = s_h_buf[t][(warp >> 1) * 16 + lr];
                            dst_h = is_up ? swiglu_clamp_val(dst_h, val, clamp_limit) : val;
                        }
                    }
                };
                if constexpr (GU_T == 12 || GU_T == 13 || GU_T == 14 || GU_T == 23) {
#pragma unroll 1
                    for (int j = 0; j < 8; ++j) {
                        const int lr = lr0 + j;
                        float ag[2], au[2];
                        if constexpr (GU_T == 12)
                            gu_pair_smem_fused_q4k<2>(Tg, Tu, lr, lane, sb, b0, b1, s_xq, s_dx, 64, s_sx, ag, au);
                        else if constexpr (GU_T == 13)
                            gu_pair_smem_fused_q5k<2>(Tg, Tu, lr, lane, sb, b0, b1, s_xq, s_dx, 64, s_sx, ag, au);
                        else if constexpr (GU_T == 14)
                            gu_pair_smem_fused_q6k<2>(Tg, Tu, lr, lane, sb, b0, b1, s_xq, s_dx, 64, ag, au);
                        else
                            gu_pair_smem_fused_iq4xs<2>(Tg, Tu, lr, lane, sb, b0, b1, s_xq, s_dx, 64, ag, au);
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            const float gv = warp_sum(ag[t]);
                            const float uv = warp_sum(au[t]);
                            if (lane == 0) s_h_buf[t][(warp >> 1) * 16 + lr] = swiglu_clamp_val(gv, uv, clamp_limit);
                        }
                    }
                } else {
#pragma unroll 1
                    for (int j = 0; j < 8; ++j) {
                        const int lr = lr0 + j;
                        do_gu(Tg, lr, false);
                        do_gu(Tu, lr, true);
                    }
                }
            }

            __syncthreads();
            if (warp == 0) {
#pragma unroll
                for (int t = 0; t < M_TOK; ++t) quant_to_hq4(t);
            }
            __syncthreads();

            int   tok_r[M_TOK];
            float rw_r[M_TOK];
#pragma unroll
            for (int t = 0; t < M_TOK; ++t) {
                const int slot_t = (int) grp->slot[g_idx][t];
                tok_r[t] = slot_t / n_used;
                rw_r[t]  = wts[slot_t];
            }

            const int lr64 = (warp & 1) * 32 + lane;
            const int w_hi = warp >> 1;

            if constexpr (M_TOK == 1) {
                int it0   = it_shift & 15;
                int t64_0 = it0 * 2 + w_hi;
                int row_0 = t64_0 * 64 + lr64;
                DnRawSub<DN_T> cur = load_dn_raw_sub<DN_T>(dn_base + t64_0, lr64, d_ptr, row_0, sub, sl & 3);
                auto emit_dn = [&](int row_out, const DnRawSub<DN_T>& raw) {
                    float acc[1];
                    eval_dn_raw_sub<DN_T, 1>(raw, s_dn_grid, s_hq4, s_hd, 2, 1, acc,
                                             soa_has_min(DN_T) ? s_hsx : nullptr);
                    const float val = rw_r[0] * acc[0];
                    if constexpr (DET_INT32) atomicAdd(out_i32 + (size_t) tok_r[0] * kDownOut + row_out, __float2int_rn(val * kMoeDetFixScale));
                    else                     atomicAdd(out_f32 + (size_t) tok_r[0] * kDownOut + row_out, val);
                };
#pragma unroll 1
                for (int it_raw = 0; it_raw < 15; ++it_raw) {
                    const int it1   = (it_raw + 1 + it_shift) & 15;
                    const int t64_1 = it1 * 2 + w_hi;
                    const int row_1 = t64_1 * 64 + lr64;
                    const DnRawSub<DN_T> nxt = load_dn_raw_sub<DN_T>(dn_base + t64_1, lr64, d_ptr, row_1, sub, sl & 3);
                    emit_dn(row_0, cur);
                    row_0 = row_1;
                    cur   = nxt;
                }
                emit_dn(row_0, cur);
            } else {
#pragma unroll 1
                for (int it_raw = 0; it_raw < 16; ++it_raw) {
                    const int it  = (it_raw + it_shift) & 15;
                    const int t64 = it * 2 + w_hi;
                    const int row = t64 * 64 + lr64;
                    const DnRawSub<DN_T> raw = load_dn_raw_sub<DN_T>(dn_base + t64, lr64, d_ptr, row, sub, sl & 3);
                    float acc[2];
                    eval_dn_raw_sub<DN_T, 2>(raw, s_dn_grid, s_hq4, s_hd, 2, 1, acc,
                                             soa_has_min(DN_T) ? s_hsx : nullptr);
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const float val = rw_r[t] * acc[t];
                        if constexpr (DET_INT32) atomicAdd(out_i32 + (size_t) tok_r[t] * kDownOut + row, __float2int_rn(val * kMoeDetFixScale));
                        else                     atomicAdd(out_f32 + (size_t) tok_r[t] * kDownOut + row, val);
                    }
                }
            }
            __syncthreads();
        };

        if (cur_m == 1) run_sub(std::integral_constant<int, 1>{});
        else            run_sub(std::integral_constant<int, 2>{});
    }
}

template <int GU_T, int DN_T, bool DET_INT32>
void launch_persistent_s8(const void* const* table, size_t down_offset, const MoeLptGroups* grp,
                          const float* wts, const Q81Blk* xq, float clamp_limit, int n_tokens, int n_used,
                          int n_ff, void* out_buf, cudaStream_t st) {
    static const int cta_mode = [] {
        const char* v = std::getenv("STRATA_MOE_CTA_V06");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
        return 1;
    }();
    static int cached_sms[64] = {};
    int sm_count = 68;
#if !defined(__HIPCC__)
    static bool carveout_set[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        if (cached_sms[dev] <= 0) {
            int nsm = 68;
            if (cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && nsm > 0)
                cached_sms[dev] = nsm;
            else
                cached_sms[dev] = 68;
        }
        sm_count = cached_sms[dev];
        if (!carveout_set[dev]) {
            (void) cudaFuncSetAttribute(persistent_slice_fused_moe_s8_kernel<GU_T, DN_T, DET_INT32>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(persistent_slice_fused_moe_s4_split2_kernel<GU_T, DN_T, DET_INT32>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            carveout_set[dev] = true;
        }
    }
#endif
    // Shale v0.6 universal SM-aware persistent CTA sizing (STRATA_MOE_CTA_V06=1 default; =0 reverts to v0.5):
    //   M=1       -> min(sm_count, n_used*8)  (1 CTA/SM)
    //   M=2..6    -> 2 * sm_count             (2 CTAs/SM: eliminates 4-CTA/SM L2/DRAM/atomic thrashing cliff at M=5..6)
    //   M=7..8    -> 3 * sm_count             (3 CTAs/SM: avoids 4-CTA/SM cliff while hiding latency at large U)
    const int n_slices = n_ff >> 6;
    static const bool moe64_on = [] {
        const char* v = std::getenv("STRATA_TP2_MOE64");
        return !(v != nullptr && v[0] != '\0' && std::atoi(v) == 0);
    }();
    if (moe64_on && n_slices == 4 && n_tokens <= 2) {
        const int n_ctas64 = (n_tokens <= 1) ? std::min(sm_count, n_used * 8) : std::min(2 * sm_count, n_tokens * n_used * 8);
        persistent_slice_fused_moe_s4_split2_kernel<GU_T, DN_T, DET_INT32><<<n_ctas64, dim3(32, 4), 0, st>>>(
            table, down_offset, grp, wts, xq, clamp_limit, n_used,
            DET_INT32 ? nullptr : reinterpret_cast<float*>(out_buf),
            DET_INT32 ? reinterpret_cast<int32_t*>(out_buf) : nullptr);
        return;
    }
    // SHALE_V08_TP2_PHASE2E_COMBO1: zero-recompile TP=2 persistent MoE CTA sweep knob (n_slices==4 only, --tp 1 untouched)
    // SHALE_V08_TP2_PHASE2E_TURBO: default 1.5*sm_count (102 on 68-SM) for TP=2 n_slices==4 M>=3 (proven 748.1 tok/s!)
    static const int tp2_moe_ctas_ov = [] {
        const char* v = std::getenv("STRATA_TP2_MOE_CTAS");
        return (v != nullptr && v[0] != '\0') ? std::max(0, std::atoi(v)) : -1;
    }();
    static const int tp2_moe_ctas_m4_ov = [] {
        const char* v = std::getenv("STRATA_TP2_MOE_CTAS_M4");
        return (v != nullptr && v[0] != '\0') ? std::max(0, std::atoi(v)) : -1;
    }();
    int n_ctas;
    if (n_slices == 4 && n_tokens >= 3 && n_tokens <= 5 && tp2_moe_ctas_m4_ov > 0) {
        n_ctas = tp2_moe_ctas_m4_ov;
    } else if (n_slices == 4 && n_tokens >= 2 && tp2_moe_ctas_ov > 0) {
        n_ctas = tp2_moe_ctas_ov;
    } else if (n_slices == 4 && n_tokens >= 3 && tp2_moe_ctas_ov < 0) {
        n_ctas = std::max(sm_count, (3 * sm_count) / 2);
    } else if (cta_mode == 0) {
        n_ctas = (n_tokens <= 1) ? std::min(64, n_used * n_slices) : (n_tokens <= 4) ? 136 : 272;
    } else if (cta_mode == 2) {
        n_ctas = (n_tokens <= 1) ? std::min(sm_count, n_used * n_slices) : (2 * sm_count);
    } else {
        n_ctas = (n_tokens <= 1) ? std::min(sm_count, n_used * n_slices)
               : (n_tokens <= 6) ? (2 * sm_count) : (3 * sm_count);
    }
    const int is_grp128 = (n_tokens > 8 || n_tokens * n_used > 64) ? 1 : 0;
    persistent_slice_fused_moe_s8_kernel<GU_T, DN_T, DET_INT32><<<n_ctas, dim3(32, 4), 0, st>>>(
        table, down_offset, grp, wts, xq, clamp_limit, n_used, n_slices,
        DET_INT32 ? nullptr : reinterpret_cast<float*>(out_buf),
        DET_INT32 ? reinterpret_cast<int32_t*>(out_buf) : nullptr, is_grp128);
}

}  // namespace

void repack_iq3_gate_up_soa_gpu(int ty, const void* src_gate_aos, const void* src_up_aos, void* dst_soa,
                                size_t dst_stride, int n_experts, void* stream, int n_ff) {
    if (n_experts <= 0) return;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned)((n_ff >> 6) * 8), (unsigned) n_experts);
    const uint8_t* sg = reinterpret_cast<const uint8_t*>(src_gate_aos);
    const uint8_t* su = reinterpret_cast<const uint8_t*>(src_up_aos);
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst_soa);
    switch (ty) {
        case 21: repack_gate_up_soa_kernel<21><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts, n_ff); break;
        case 18: repack_gate_up_soa_kernel<18><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts, n_ff); break;
        case 16: repack_gate_up_soa_kernel<16><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts, n_ff); break;
        case 17: repack_gate_up_soa_kernel<17><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts, n_ff); break;
        case 22: repack_gate_up_soa_kernel<22><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts, n_ff); break;
        case 11: repack_gate_up_soa_kernel<11><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts, n_ff); break;
        case 12: repack_gate_up_soa_kernel<12><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts, n_ff); break;
        case 13: repack_gate_up_soa_kernel<13><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts, n_ff); break;
        case 14: repack_gate_up_soa_kernel<14><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts, n_ff); break;
        case 8:  repack_gate_up_soa_kernel<8> <<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts, n_ff); break;
        case 23: repack_gate_up_soa_kernel<23><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts, n_ff); break;
        default: break;
    }
}

void repack_iq3_down_soa_gpu(int ty, const void* src_down_aos, void* dst_soa, size_t dst_stride,
                             int n_experts, void* stream, int n_ff) {
    if (n_experts <= 0) return;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid(32, (unsigned) n_experts);
    const uint8_t* sd = reinterpret_cast<const uint8_t*>(src_down_aos);
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst_soa);
    switch (ty) {
        case 21: repack_down_soa_kernel<21><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts, n_ff); break;
        case 18: repack_down_soa_kernel<18><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts, n_ff); break;
        case 16: repack_down_soa_kernel<16><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts, n_ff); break;
        case 17: repack_down_soa_kernel<17><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts, n_ff); break;
        case 22: repack_down_soa_kernel<22><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts, n_ff); break;
        case 11: repack_down_soa_kernel<11><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts, n_ff); break;
        case 12: repack_down_soa_kernel<12><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts, n_ff); break;
        case 13: repack_down_soa_kernel<13><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts, n_ff); break;
        case 14: repack_down_soa_kernel<14><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts, n_ff); break;
        case 8:  repack_down_soa_kernel<8> <<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts, n_ff); break;
        case 23: repack_down_soa_kernel<23><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts, n_ff); break;
        default: break;
    }
}

bool moe_persistent_iq3_soa(int gu_ty, int dn_ty, const void* const* table, size_t down_offset,
                            const void* grp_lpt, const float* wts, const void* xq, float clamp_limit,
                            int n_tokens, int n_used, int n_embd, int n_ff,
                            void* out_buf, bool det_int32, void* stream) {
    if (!iq3_soa_dims_supported(n_embd, n_ff) || !moe_soa_type_supported(gu_ty) || !moe_soa_type_supported(dn_ty) ||
        /* SHALE_V08_TP2_PHASE4B_W16 */ !grp_lpt || !out_buf || n_tokens < 1 || n_tokens > 16 || n_tokens * n_used > 128) {
        return false;
    }
    const auto* grp = reinterpret_cast<const MoeLptGroups*>(grp_lpt);
    const auto* x   = reinterpret_cast<const Q81Blk*>(xq);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);

    auto dispatch_dn_iq = [&](auto gu_tag, auto det_tag) -> bool {
        constexpr int GU = decltype(gu_tag)::value;
        constexpr bool D = decltype(det_tag)::value;
        switch (dn_ty) {
            case 16: launch_persistent_s8<GU, 16, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 17: launch_persistent_s8<GU, 17, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 18: launch_persistent_s8<GU, 18, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 21: launch_persistent_s8<GU, 21, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 22: launch_persistent_s8<GU, 22, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            default: return false;
        }
        return cudaGetLastError() == cudaSuccess;
    };
    auto dispatch_dn_kq = [&](auto gu_tag, auto det_tag) -> bool {
        constexpr int GU = decltype(gu_tag)::value;
        constexpr bool D = decltype(det_tag)::value;
        switch (dn_ty) {
            case 11: launch_persistent_s8<GU, 11, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 12: launch_persistent_s8<GU, 12, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 13: launch_persistent_s8<GU, 13, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 14: launch_persistent_s8<GU, 14, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 8:  launch_persistent_s8<GU, 8,  D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 23: launch_persistent_s8<GU, 23, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            default: return false;
        }
        return cudaGetLastError() == cudaSuccess;
    };
    auto dispatch_dn_iq4xs = [&](auto gu_tag, auto det_tag) -> bool {
        constexpr int GU = decltype(gu_tag)::value;
        constexpr bool D = decltype(det_tag)::value;
        switch (dn_ty) {
            case 11: launch_persistent_s8<GU, 11, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 12: launch_persistent_s8<GU, 12, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 13: launch_persistent_s8<GU, 13, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 23: launch_persistent_s8<GU, 23, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            default: return false;
        }
        return cudaGetLastError() == cudaSuccess;
    };
    auto dispatch_dn_hi = [&](auto gu_tag, auto det_tag) -> bool {
        constexpr int GU = decltype(gu_tag)::value;
        constexpr bool D = decltype(det_tag)::value;
        switch (dn_ty) {
            case 13: launch_persistent_s8<GU, 13, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 14: launch_persistent_s8<GU, 14, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            case 8:  launch_persistent_s8<GU, 8,  D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, n_ff, out_buf, st); break;
            default: return false;
        }
        return cudaGetLastError() == cudaSuccess;
    };
    auto launch_pair = [&](auto det_tag) -> bool {
        switch (gu_ty) {
            case 16: return dispatch_dn_iq(std::integral_constant<int, 16>{}, det_tag);
            case 17: return dispatch_dn_iq(std::integral_constant<int, 17>{}, det_tag);
            case 18: return dispatch_dn_iq(std::integral_constant<int, 18>{}, det_tag);
            case 21: return dispatch_dn_iq(std::integral_constant<int, 21>{}, det_tag);
            case 22: return dispatch_dn_iq(std::integral_constant<int, 22>{}, det_tag);
            case 11: return dispatch_dn_kq(std::integral_constant<int, 11>{}, det_tag);
            case 12: return dispatch_dn_kq(std::integral_constant<int, 12>{}, det_tag);
            case 13: return dispatch_dn_kq(std::integral_constant<int, 13>{}, det_tag);
            case 14: return dispatch_dn_hi(std::integral_constant<int, 14>{}, det_tag);
            case 8:  return dispatch_dn_hi(std::integral_constant<int, 8>{},  det_tag);
            case 23: return dispatch_dn_iq4xs(std::integral_constant<int, 23>{}, det_tag);
            default: return false;
        }
    };
    return det_int32 ? launch_pair(std::true_type{}) : launch_pair(std::false_type{});
}

bool moe_soa_mmvq_ids_gate_up(int ty, const MmvqIds& ids, int rr, int n_in, int n_out, void* stream) {
    const int n_ff = n_out >> 1;
    if (!moe_soa_type_supported(ty) || !iq3_soa_dims_supported(n_in, n_ff) || (n_out & 1) || rr <= 0) return false;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_ctas = (rr <= 8) ? 136 : 204;
    switch (ty) {
        case 21: soa_mmvq_ids_gate_up_kernel<21><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_ff); break;
        case 18: soa_mmvq_ids_gate_up_kernel<18><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_ff); break;
        case 16: soa_mmvq_ids_gate_up_kernel<16><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_ff); break;
        case 17: soa_mmvq_ids_gate_up_kernel<17><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_ff); break;
        case 22: soa_mmvq_ids_gate_up_kernel<22><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_ff); break;
        case 11: soa_mmvq_ids_gate_up_kernel<11><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_ff); break;
        case 12: soa_mmvq_ids_gate_up_kernel<12><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_ff); break;
        case 13: soa_mmvq_ids_gate_up_kernel<13><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_ff); break;
        case 14: soa_mmvq_ids_gate_up_kernel<14><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_ff); break;
        case 8:  soa_mmvq_ids_gate_up_kernel<8> <<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_ff); break;
        case 23: soa_mmvq_ids_gate_up_kernel<23><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_ff); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool moe_soa_mmvq_ids_down(int ty, const MmvqIds& ids, int rr, int n_in, int n_out, void* stream) {
    if (!moe_soa_type_supported(ty) || !iq3_soa_dims_supported(n_out, n_in) || rr <= 0) return false;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_ctas = (rr <= 8) ? 136 : 272;
    switch (ty) {
        case 21: soa_mmvq_ids_down_kernel<21><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_in); break;
        case 18: soa_mmvq_ids_down_kernel<18><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_in); break;
        case 16: soa_mmvq_ids_down_kernel<16><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_in); break;
        case 17: soa_mmvq_ids_down_kernel<17><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_in); break;
        case 22: soa_mmvq_ids_down_kernel<22><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_in); break;
        case 11: soa_mmvq_ids_down_kernel<11><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_in); break;
        case 12: soa_mmvq_ids_down_kernel<12><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_in); break;
        case 13: soa_mmvq_ids_down_kernel<13><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_in); break;
        case 14: soa_mmvq_ids_down_kernel<14><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_in); break;
        case 8:  soa_mmvq_ids_down_kernel<8> <<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_in); break;
        case 23: soa_mmvq_ids_down_kernel<23><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr, n_in); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool moe_soa_mmvq_slots(int ty, const MmvqSlots& slots, int count, int n_in, int n_out, bool is_down, void* stream) {
    if (!moe_soa_type_supported(ty) || count <= 0) return false;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (!is_down) {
        const int n_ff = n_out >> 1;
        if (!iq3_soa_dims_supported(n_in, n_ff) || (n_out & 1)) return false;
        const dim3 grid((unsigned)((n_ff >> 6) * 8), (unsigned) count);
        switch (ty) {
            case 21: soa_mmvq_slots_gate_up_kernel<21><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_ff); break;
            case 18: soa_mmvq_slots_gate_up_kernel<18><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_ff); break;
            case 16: soa_mmvq_slots_gate_up_kernel<16><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_ff); break;
            case 17: soa_mmvq_slots_gate_up_kernel<17><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_ff); break;
            case 22: soa_mmvq_slots_gate_up_kernel<22><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_ff); break;
            case 11: soa_mmvq_slots_gate_up_kernel<11><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_ff); break;
            case 12: soa_mmvq_slots_gate_up_kernel<12><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_ff); break;
            case 13: soa_mmvq_slots_gate_up_kernel<13><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_ff); break;
            case 14: soa_mmvq_slots_gate_up_kernel<14><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_ff); break;
            case 8:  soa_mmvq_slots_gate_up_kernel<8> <<<grid, dim3(32, 4), 0, st>>>(slots, count, n_ff); break;
            case 23: soa_mmvq_slots_gate_up_kernel<23><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_ff); break;
            default: return false;
        }
    } else {
        if (!iq3_soa_dims_supported(n_out, n_in)) return false;
        const dim3 grid(16, (unsigned) count);
        switch (ty) {
            case 21: soa_mmvq_slots_down_kernel<21><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_in); break;
            case 18: soa_mmvq_slots_down_kernel<18><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_in); break;
            case 16: soa_mmvq_slots_down_kernel<16><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_in); break;
            case 17: soa_mmvq_slots_down_kernel<17><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_in); break;
            case 22: soa_mmvq_slots_down_kernel<22><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_in); break;
            case 11: soa_mmvq_slots_down_kernel<11><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_in); break;
            case 12: soa_mmvq_slots_down_kernel<12><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_in); break;
            case 13: soa_mmvq_slots_down_kernel<13><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_in); break;
            case 14: soa_mmvq_slots_down_kernel<14><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_in); break;
            case 8:  soa_mmvq_slots_down_kernel<8> <<<grid, dim3(32, 4), 0, st>>>(slots, count, n_in); break;
            case 23: soa_mmvq_slots_down_kernel<23><<<grid, dim3(32, 4), 0, st>>>(slots, count, n_in); break;
            default: return false;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int T, typename TileT>
__device__ __forceinline__ float soa_dequant_elem(
    const TileT* Tile, int ti, float d_w, float dmin_w, int half, int in32) {
    if constexpr (T == 11) {
        const uint2 q2 = reinterpret_cast<const uint2*>(Tile->qs)[ti * 2 + half];
        const uint32_t nhm = Tile->hm[ti * 2 + half];
        const uint32_t sc24 = (uint32_t) Tile->sc_lo[ti] | ((uint32_t) Tile->sc_hi[ti] << 16);
        const uint32_t p12 = (sc24 >> (12 * half)) & 0xFFFu;
        const int sc = (int) ((in32 >= 16) ? ((p12 >> 6) & 63u) : (p12 & 63u)) - 32;
        const int k_all = in32 >> 2, j = in32 & 3;
        const uint32_t qw = (k_all < 4) ? q2.x : q2.y;
        const int lo = (int) ((qw >> (8 * j + 2 * (k_all & 3))) & 3u);
        const int nhi = (int) ((nhm >> (8 * j + k_all)) & 1u);
        return d_w * (float) sc * (float) (lo - 4 * nhi);
    } else if constexpr (T == 12 || T == 13) {
        const uint4 qv = reinterpret_cast<const uint4*>(half ? Tile->qs_od : Tile->qs_ev)[ti];
        const uint32_t sc24 = (uint32_t) Tile->sc_lo[ti] | ((uint32_t) Tile->sc_hi[ti] << 16);
        const uint32_t p12 = (sc24 >> (12 * half)) & 0xFFFu;
        const int sc = (int) (p12 & 63u);
        const int m  = (int) ((p12 >> 6) & 63u);
        const int g = in32 >> 3, rem8 = in32 & 7, j = rem8 & 3;
        const uint32_t ug = (g == 0) ? qv.x : (g == 1) ? qv.y : (g == 2) ? qv.z : qv.w;
        int qval = (int) ((ug >> (8 * j + ((rem8 >= 4) ? 4 : 0))) & 0xFu);
        if constexpr (T == 13) {
            const uint32_t qh_w = Tile->qh[ti * 2 + half];
            qval |= (int) (((qh_w >> (8 * j + (in32 >> 2))) & 1u) << 4);
        }
        return d_w * (float) sc * (float) qval - dmin_w * (float) m;
    } else if constexpr (T == 14) {
        const uint4 ql = reinterpret_cast<const uint4*>(half ? Tile->ql_od : Tile->ql_ev)[ti];
        const uint2 qh = reinterpret_cast<const uint2*>(half ? Tile->qh_od : Tile->qh_ev)[ti];
        const uint32_t sc32 = Tile->scales[ti];
        const uint32_t sc16 = half ? (sc32 >> 16) : (sc32 & 0xFFFFu);
        const int sc = (int) (int8_t) ((in32 >= 16) ? ((sc16 >> 8) & 0xFFu) : (sc16 & 0xFFu));
        const int g = in32 >> 3, rem8 = in32 & 7, j = rem8 & 3;
        const uint32_t ug = (g == 0) ? ql.x : (g == 1) ? ql.y : (g == 2) ? ql.z : ql.w;
        const int lo = (int) ((ug >> (8 * j + ((rem8 >= 4) ? 4 : 0))) & 0xFu);
        const uint32_t hw = (in32 < 16) ? qh.x : qh.y;
        const int q4_idx = (in32 & 15) >> 2;
        const int hi = (int) ((hw >> (8 * j + 2 * q4_idx)) & 3u);
        return d_w * (float) sc * (float) ((lo | (hi << 4)) - 32);
    } else if constexpr (T == 8) {
        const uint32_t d2 = Tile->d2[ti];
        const float dw = __half2float(__ushort_as_half((uint16_t) (half ? (d2 >> 16) : (d2 & 0xFFFFu))));
        const uint4 qv = reinterpret_cast<const uint4*>(half ? ((in32 < 16) ? Tile->qs_od0 : Tile->qs_od1)
                                                             : ((in32 < 16) ? Tile->qs_ev0 : Tile->qs_ev1))[ti];
        const int k4 = (in32 & 15) >> 2, j = in32 & 3;
        const uint32_t w = (k4 == 0) ? qv.x : (k4 == 1) ? qv.y : (k4 == 2) ? qv.z : qv.w;
        return dw * (float) (int8_t) ((w >> (8 * j)) & 0xFFu);
    } else if constexpr (T == 23) {
        static constexpr int8_t kIq4Nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        const uint4 qv = reinterpret_cast<const uint4*>(half ? Tile->qs_od : Tile->qs_ev)[ti];
        const int b_idx = in32 & 15, k4 = b_idx >> 2, j = b_idx & 3;
        const uint32_t w = (k4 == 0) ? qv.x : (k4 == 1) ? qv.y : (k4 == 2) ? qv.z : qv.w;
        const uint8_t b = (uint8_t) ((w >> (8 * j)) & 0xFFu);
        const int nib = (in32 >= 16) ? (b >> 4) : (b & 0xFu);
        return d_w * (float) kIq4Nl[nib];
    }
    uint32_t q_byte = 0, s_bit = 0;
    float scale = 0.f;
    if constexpr (T == 21) {
        const int l = in32 >> 2, k = in32 & 3;
        const uint8_t* qs8 = reinterpret_cast<const uint8_t*>(Tile->qs) + ti * 16 + half * 8;
        const uint8_t qh = (uint8_t) ((Tile->qh[ti] >> (8 * half)) & 0xFFu);
        const uint32_t gidx = (uint32_t) qs8[l] | (((uint32_t) (qh >> l) & 1u) << 8);
        q_byte = (iq3s_grid[gidx] >> (8 * k)) & 0xFFu;
        s_bit = (Tile->signs[ti * 2 + half] >> in32) & 1u;
        const uint8_t sc = Tile->scales[ti];
        scale = d_w * (float) (1 + 2 * (half ? (sc >> 4) : (sc & 0xFu)));
    } else if constexpr (T == 18) {
        const int l = in32 >> 2, k = in32 & 3;
        const uint8_t* qs8 = reinterpret_cast<const uint8_t*>(Tile->qs) + ti * 16 + half * 8;
        q_byte = (iq3xxs_grid[qs8[l]] >> (8 * k)) & 0xFFu;
        const uint32_t aux = Tile->ss[ti * 2 + half];
        const uint32_t sg8 = iq3xxs_signs8((aux >> (7 * (l >> 1))) & 127u);
        s_bit = (sg8 >> ((l & 1) * 4 + k)) & 1u;
        scale = d_w * 0.25f * (float) (1 + 2 * (aux >> 28));
    } else if constexpr (T == 16) {
        const int il = in32 >> 3, k8 = in32 & 7;
        const uint2 q2 = reinterpret_cast<const uint2*>(Tile->qs)[ti * 2 + half];
        const uint32_t gidx = (q2.x >> (8 * il)) & 0xFFu;
        q_byte = (uint32_t) ((iq2xxs_grid[gidx] >> (8 * k8)) & 0xFFu);
        const uint32_t sg8 = iq3xxs_signs8((q2.y >> (7 * il)) & 127u);
        s_bit = (sg8 >> k8) & 1u;
        scale = d_w * 0.125f * (float) (1 + 2 * (int) (q2.y >> 28));
    } else if constexpr (T == 17) {
        const int il = in32 >> 3, k8 = in32 & 7, lo16 = in32 >> 4;
        const uint2 q2 = reinterpret_cast<const uint2*>(Tile->qs)[ti * 2 + half];
        const uint32_t c = (((il >> 1) ? q2.y : q2.x) >> (16 * (il & 1))) & 0xFFFFu;
        q_byte = (uint32_t) ((iq2xs_grid[c & 0x1FFu] >> (8 * k8)) & 0xFFu);
        const uint32_t sg8 = iq3xxs_signs8(c >> 9);
        s_bit = (sg8 >> k8) & 1u;
        const uint8_t sc = (uint8_t) ((Tile->scales[ti] >> (8 * half)) & 0xFFu);
        scale = d_w * 0.125f * (float) (1 + 2 * (lo16 ? (sc >> 4) : (sc & 0xFu)));
    } else if constexpr (T == 22) {
        const int il = in32 >> 3, k8 = in32 & 7, lo16 = in32 >> 4;
        const uint32_t qs32 = Tile->qs[ti * 2 + half];
        const uint32_t sg32 = Tile->signs[ti * 2 + half];
        const uint8_t qh8 = (uint8_t) ((Tile->qh[ti] >> (8 * half)) & 0xFFu);
        const uint8_t sc  = (uint8_t) ((Tile->scales[ti] >> (8 * half)) & 0xFFu);
        const uint32_t gidx = ((qs32 >> (8 * il)) & 0xFFu) | (((uint32_t) qh8 << (8 - 2 * il)) & 0x300u);
        q_byte = (uint32_t) ((iq2s_grid[gidx] >> (8 * k8)) & 0xFFu);
        s_bit = ((sg32 >> (8 * il)) >> k8) & 1u;
        scale = d_w * 0.125f * (float) (1 + 2 * (lo16 ? (sc >> 4) : (sc & 0xFu)));
    }
    return scale * (float) q_byte * (s_bit ? -1.0f : 1.0f);
}

template <int T, int SOA_MODE>
__global__ void __launch_bounds__(256) iq3_soa_dequant_f16_kernel(
    const uint8_t* __restrict__ w_soa, __half* __restrict__ dst_f16, int64_t n_values) {
    static_assert(moe_soa_type_any(T) && (SOA_MODE == 1 || SOA_MODE == 2));
    constexpr int K = (SOA_MODE == 1) ? kDModel : kDFf;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_values) return;
    const int row  = (int) (idx / K);
    const int col  = (int) (idx % K);
    const int S_   = col >> 8;
    const int ib   = (col >> 5) & 7;
    const int in32 = col & 31;
    const int half = ib & 1;

    float v;
    if constexpr (SOA_MODE == 1) {
        using TileT = typename SoaTraits<T>::GuTile;
        const int is_up = (row >= kDFf) ? 1 : 0;
        const int r_ff  = row & 511;
        const int tile_idx = (r_ff >> 6) * 8 + is_up * 4 + ((r_ff >> 4) & 3);
        const int lr   = r_ff & 15;
        const int lane = S_ * 4 + (ib >> 1);
        const TileT* Tile = reinterpret_cast<const TileT*>(w_soa) + tile_idx;
        float d_w = 0.0f, dmin_w = 0.0f;
        if constexpr (soa_has_min(T)) {
            const uint32_t dmv = Tile->dm[lr * 8 + S_];
            d_w    = __half2float(__ushort_as_half((uint16_t) (dmv & 0xFFFFu)));
            dmin_w = __half2float(__ushort_as_half((uint16_t) (dmv >> 16)));
        } else if constexpr (T == 23) {
            const uint32_t d_sh = Tile->d_sh[lr * 8 + S_];
            const uint32_t sc_l = (uint32_t) Tile->scales_l[lr * 32 + lane];
            const uint32_t sh4  = (d_sh >> (16 + 4 * (lane & 3))) & 0xFu;
            const int ls = half ? ((int) ((sc_l >> 4) | ((sh4 & 0xCu) << 2)) - 32)
                                : ((int) ((sc_l & 0xFu) | ((sh4 & 3u) << 4)) - 32);
            d_w = __half2float(__ushort_as_half((uint16_t) (d_sh & 0xFFFFu))) * (float) ls;
        } else if constexpr (T != 8) {
            d_w = __half2float(__ushort_as_half(Tile->d[lr * 8 + S_]));
        }
        v = soa_dequant_elem<T>(Tile, lr * 32 + lane, d_w, dmin_w, half, in32);
    } else {
        using TileT  = typename SoaTraits<T>::DnTile;
        using ScaleT = typename SoaTraits<T>::ScaleT;
        const int s8   = S_ * 4 + (ib >> 1);
        const int t64  = row >> 6;
        const int lr64 = row & 63;
        const TileT* dn_slices = reinterpret_cast<const TileT*>(w_soa);
        const ScaleT* dn_d = reinterpret_cast<const ScaleT*>(dn_slices + 8 * 32);
        const TileT* Tile = dn_slices + s8 * 32 + t64;
        float d_w = 0.0f, dmin_w = 0.0f;
        if constexpr (soa_has_min(T)) {
            const uint32_t dmv = dn_d[S_ * kDownOut + row];
            d_w    = __half2float(__ushort_as_half((uint16_t) (dmv & 0xFFFFu)));
            dmin_w = __half2float(__ushort_as_half((uint16_t) (dmv >> 16)));
        } else if constexpr (T == 23) {
            const uint32_t d_sh = dn_d[S_ * kDownOut + row];
            const uint32_t sc_l = (uint32_t) Tile->scales_l[lr64];
            const uint32_t sh4  = (d_sh >> (16 + 4 * (s8 & 3))) & 0xFu;
            const int ls = half ? ((int) ((sc_l >> 4) | ((sh4 & 0xCu) << 2)) - 32)
                                : ((int) ((sc_l & 0xFu) | ((sh4 & 3u) << 4)) - 32);
            d_w = __half2float(__ushort_as_half((uint16_t) (d_sh & 0xFFFFu))) * (float) ls;
        } else if constexpr (T != 8) {
            d_w = __half2float(__ushort_as_half(dn_d[S_ * kDownOut + row]));
        }
        v = soa_dequant_elem<T>(Tile, lr64, d_w, dmin_w, half, in32);
    }
    dst_f16[idx] = __float2half(v);
}

bool iq3_soa_dequant_f16(int ty, const void* w_soa, int soa_mode, int64_t n_values, uint16_t* dst_f16, void* stream) {
    if (!moe_soa_type_supported(ty) || (soa_mode != 1 && soa_mode != 2) || n_values <= 0) return false;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const unsigned blocks = (unsigned) ((n_values + 255) / 256);
    const uint8_t* w = reinterpret_cast<const uint8_t*>(w_soa);
    __half* dst = reinterpret_cast<__half*>(dst_f16);
    auto launch = [&](auto m_tag) -> bool {
        constexpr int M = decltype(m_tag)::value;
        switch (ty) {
            case 21: iq3_soa_dequant_f16_kernel<21, M><<<blocks, 256, 0, st>>>(w, dst, n_values); break;
            case 18: iq3_soa_dequant_f16_kernel<18, M><<<blocks, 256, 0, st>>>(w, dst, n_values); break;
            case 16: iq3_soa_dequant_f16_kernel<16, M><<<blocks, 256, 0, st>>>(w, dst, n_values); break;
            case 17: iq3_soa_dequant_f16_kernel<17, M><<<blocks, 256, 0, st>>>(w, dst, n_values); break;
            case 22: iq3_soa_dequant_f16_kernel<22, M><<<blocks, 256, 0, st>>>(w, dst, n_values); break;
            case 11: iq3_soa_dequant_f16_kernel<11, M><<<blocks, 256, 0, st>>>(w, dst, n_values); break;
            case 12: iq3_soa_dequant_f16_kernel<12, M><<<blocks, 256, 0, st>>>(w, dst, n_values); break;
            case 13: iq3_soa_dequant_f16_kernel<13, M><<<blocks, 256, 0, st>>>(w, dst, n_values); break;
            case 14: iq3_soa_dequant_f16_kernel<14, M><<<blocks, 256, 0, st>>>(w, dst, n_values); break;
            case 8:  iq3_soa_dequant_f16_kernel<8,  M><<<blocks, 256, 0, st>>>(w, dst, n_values); break;
            case 23: iq3_soa_dequant_f16_kernel<23, M><<<blocks, 256, 0, st>>>(w, dst, n_values); break;
            default: return false;
        }
        return true;
    };
    if (!(soa_mode == 1 ? launch(std::integral_constant<int, 1>{}) : launch(std::integral_constant<int, 2>{}))) return false;
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels
