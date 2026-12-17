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

// ---- Unified Traits & Shared Evaluators across T in {21 (IQ3_S), 18 (IQ3_XXS), 16 (IQ2_XXS), 17 (IQ2_XS), 22 (IQ2_S)} ----
template <int T> struct SoaTraits;
template <> struct SoaTraits<21> {
    using GuTile = GateUpSoaTile16_IQ3S;
    using DnTile = DownSlice8Tile64_IQ3S;
    static constexpr size_t kBlkBytes = 110u;
    static constexpr int kGridWords = 512;
    __device__ __forceinline__ static const uint4* grid_src4() { return reinterpret_cast<const uint4*>(iq3s_grid); }
};
template <> struct SoaTraits<18> {
    using GuTile = GateUpSoaTile16_IQ3XXS;
    using DnTile = DownSlice8Tile64_IQ3XXS;
    static constexpr size_t kBlkBytes = 98u;
    static constexpr int kGridWords = 256;
    __device__ __forceinline__ static const uint4* grid_src4() { return reinterpret_cast<const uint4*>(iq3xxs_grid); }
};
template <> struct SoaTraits<16> {
    using GuTile = GateUpSoaTile16_IQ2XXS;
    using DnTile = DownSlice8Tile64_IQ2XXS;
    static constexpr size_t kBlkBytes = 66u;
    static constexpr int kGridWords = 512;
    __device__ __forceinline__ static const uint4* grid_src4() { return reinterpret_cast<const uint4*>(iq2xxs_grid); }
};
template <> struct SoaTraits<17> {
    using GuTile = GateUpSoaTile16_IQ2XS;
    using DnTile = DownSlice8Tile64_IQ2XS;
    static constexpr size_t kBlkBytes = 74u;
    static constexpr int kGridWords = 1024;
    __device__ __forceinline__ static const uint4* grid_src4() { return reinterpret_cast<const uint4*>(iq2xs_grid); }
};
template <> struct SoaTraits<22> {
    using GuTile = GateUpSoaTile16_IQ2S;
    using DnTile = DownSlice8Tile64_IQ2S;
    static constexpr size_t kBlkBytes = 82u;
    static constexpr int kGridWords = 2048;
    __device__ __forceinline__ static const uint4* grid_src4() { return reinterpret_cast<const uint4*>(iq2s_grid); }
};

template <int T>
__device__ __forceinline__ void soa_load_grid128(uint32_t* __restrict__ s_grid, int tid) {
    constexpr int kVec4 = SoaTraits<T>::kGridWords / 4;
    const uint4* src = SoaTraits<T>::grid_src4();
    uint4* dst = reinterpret_cast<uint4*>(s_grid);
    if constexpr (kVec4 <= 128) {
        if (tid < kVec4) dst[tid] = __ldg(src + tid);
    } else {
        for (int i = tid; i < kVec4; i += 128) dst[i] = __ldg(src + i);
    }
}

template <int T>
__device__ __forceinline__ float gu_pair_m1(
    const typename SoaTraits<T>::GuTile* Tile, int lr, int lane, int sb,
    const uint32_t* __restrict__ s_grid,
    const int (&rx0)[8], const int (&rx1)[8], float rdx0, float rdx1) {
    const uint16_t dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
    const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
    const int ti = lr * 32 + lane;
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

template <int T, int M>
__device__ __forceinline__ void gu_pair_smem(
    const typename SoaTraits<T>::GuTile* Tile, int lr, int lane, int sb, int b0, int b1,
    const uint32_t* __restrict__ s_grid, const int* __restrict__ s_xq, const float* __restrict__ s_dx,
    int dx_stride, float (&out)[M]) {
    const uint16_t dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
    const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
    const int ti = lr * 32 + lane;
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

template <int T> struct DnRaw {
    uint4    qv;
    uint2    sv;
    uint16_t qh;
    uint16_t sc;
    uint16_t dv;
};

template <int T>
__device__ __forceinline__ DnRaw<T> load_dn_raw_with_d(
    const typename SoaTraits<T>::DnTile* Tile, int lr64, uint16_t dv) {
    DnRaw<T> r{};
    r.dv = dv;
    if constexpr (T == 21) {
        r.qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr64);
        r.sv = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + lr64);
        r.qh = __ldcs(Tile->qh     + lr64);
        r.sc = __ldcs(Tile->scales + lr64);
    } else if constexpr (T == 18) {
        r.qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr64);
        r.sv = __ldcs(reinterpret_cast<const uint2*>(Tile->ss) + lr64);
    } else if constexpr (T == 16) {
        r.qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr64);
    } else if constexpr (T == 17) {
        r.qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr64);
        r.sc = __ldcs(Tile->scales + lr64);
    } else {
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
    const typename SoaTraits<T>::DnTile* Tile, int lr64, const uint16_t* d_ptr, int d_off) {
    return load_dn_raw_with_d<T>(Tile, lr64, __ldcs(d_ptr + d_off));
}

template <int T, int M>
__device__ __forceinline__ void eval_dn_raw(
    const DnRaw<T>& r, const uint32_t* __restrict__ s_grid,
    const int4* __restrict__ s_xq4, const float* __restrict__ s_dx,
    int b0, int b1, int sb_stride_u4, int dx_stride, float (&out)[M]) {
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

// ============================================================================
// 1. GPU Streaming Tile-Local SoA Repack Kernels (0 B padding, 0 B stack)
// ============================================================================
template <int T>
__global__ void __launch_bounds__(256) repack_gate_up_soa_kernel(
    const uint8_t* __restrict__ src_gate,
    const uint8_t* __restrict__ src_up,
    uint8_t* __restrict__ dst_base,
    size_t dst_stride,
    int n_experts) {
    static_assert(moe_soa_type_any(T));
    constexpr size_t kBlkBytes = SoaTraits<T>::kBlkBytes;
    constexpr size_t kExpRowBytes = kNbGU * kBlkBytes;
    constexpr size_t kExpMatBytes = kDFf * kExpRowBytes;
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

template <int T>
__global__ void __launch_bounds__(256) repack_down_soa_kernel(
    const uint8_t* __restrict__ src_down,
    uint8_t* __restrict__ dst_base,
    size_t dst_stride,
    int n_experts) {
    static_assert(moe_soa_type_any(T));
    constexpr size_t kBlkBytes = SoaTraits<T>::kBlkBytes;
    constexpr size_t kExpRowBytes = kNbDown * kBlkBytes;
    constexpr size_t kExpMatBytes = kDownOut * kExpRowBytes;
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
    TileT* dst_slices = reinterpret_cast<TileT*>(dst_exp);
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst_slices + 8 * 32);

    auto ld_u32_unaligned = [](const uint8_t* p) -> uint32_t {
        return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    };

#pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
        const uint8_t* blk = src_mat + (size_t) row * kExpRowBytes + (size_t) sb * kBlkBytes;
        const int s8 = sb * 4 + q;
        TileT& dst = dst_slices[s8 * 32 + t64];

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
    float* __restrict__ out_f32,
    int32_t* __restrict__ out_i32) {
    static_assert(moe_soa_type_any(GU_T) && moe_soa_type_any(DN_T));
    constexpr bool kSameFmt = (GU_T == DN_T);
    constexpr int  kGridGu  = SoaTraits<GU_T>::kGridWords;
    constexpr int  kGridDn  = kSameFmt ? 4 : SoaTraits<DN_T>::kGridWords;
    constexpr int  kSliceSb = 2;  // S = 8 -> 64 rows = 2 subblocks of 32

    using GuTileT = typename SoaTraits<GU_T>::GuTile;
    using DnTileT = typename SoaTraits<DN_T>::DnTile;

    // SMEM: 11.6..20.3 KiB (<= 32 KiB, carveout=100 -> 64 KiB), 0 B STACK, 0 B LOCAL!
    __shared__ uint32_t s_grid_gu[kGridGu];
    __shared__ uint32_t s_grid_dn[kGridDn];
    __shared__ int      s_xq[4 * 512];                   // 8,192 B bank-free x for m=2..4
    __shared__ float    s_dx[4 * 64];                    // 1,024 B
    __shared__ float    s_h_buf[4][kSliceSb][32];        // 1,024 B
    __shared__ alignas(16) int4 s_hq4[4 * kSliceSb * 2]; //   256 B (locked-in-SMEM h_q8!)
    __shared__ float    s_hd[4 * kSliceSb];              //    32 B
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

    const int U = grp->count;
    const int total_tasks = U * 8;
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
        if (lane == 0) s_hd[t * kSliceSb + sb_loc] = __half2float(__float2half(d));
    };

    int* work_ctr_ptr = const_cast<int*>(&grp->work_ctr);

    while (true) {
        if (tid == 0) s_task = atomicAdd(work_ctr_ptr, 1);
        __syncthreads();
        const int task = s_task;
        if (task >= total_tasks) break;

        const int g_idx = task >> 3;
        const int sl    = task & 7;
        const int cur_e = grp->expert[g_idx];
        const int cur_m = (int) grp->n[g_idx];

        const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(table[cur_e]);
        const GuTileT* gu_tiles = reinterpret_cast<const GuTileT*>(exp_base);
        const DnTileT* dn_base  = reinterpret_cast<const DnTileT*>(exp_base + down_offset) + sl * 32;
        const uint16_t* dn_d_all = reinterpret_cast<const uint16_t*>(reinterpret_cast<const DnTileT*>(exp_base + down_offset) + 8 * 32);
        const uint16_t* d_ptr   = dn_d_all + (sl >> 2) * kDownOut;
        const int it_shift = sl * 2;

        auto run_slice = [&](auto m_tag) {
            constexpr int M_TOK = decltype(m_tag)::value;
            const int active_m = (M_TOK == 4) ? cur_m : M_TOK;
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

                const GuTileT* Tg = gu_tiles + sl * 8 + warp;
                const GuTileT* Tu = Tg + 4;
#pragma unroll 1
                for (int lr = 0; lr < 16; ++lr) {
                    const float gval = warp_sum(gu_pair_m1<GU_T>(Tg, lr, lane, sb, s_gu_grid, rx0, rx1, rdx0, rdx1));
                    const float uval = warp_sum(gu_pair_m1<GU_T>(Tu, lr, lane, sb, s_gu_grid, rx0, rx1, rdx0, rdx1));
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
                    const int tok_t = (int) grp->slot[g_idx][t] / n_used;
                    const Q81Blk& blk = x_tok[(size_t) tok_t * 64u + b];
                    s_dx[idx] = __low2float(__ldg(&blk.ds));
                    const int* p = reinterpret_cast<const int*>(blk.qs);
#pragma unroll
                    for (int j = 0; j < 8; ++j) s_xq[(t * 2 + h) * 256 + j * 32 + l] = __ldg(p + j);
                }
                __syncthreads();

                const GuTileT* Tg = gu_tiles + sl * 8 + warp;
                const GuTileT* Tu = Tg + 4;
                auto do_gu_pass = [&](const GuTileT* T, int lr, bool is_up) {
                    float acc[M_TOK];
                    gu_pair_smem<GU_T, M_TOK>(T, lr, lane, sb, b0, b1, s_gu_grid, s_xq, s_dx, 64, acc);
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
#pragma unroll 1
                for (int lr = 0; lr < 16; ++lr) {
                    do_gu_pass(Tg, lr, false);
                    do_gu_pass(Tu, lr, true);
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
                    const int slot_t = (int) grp->slot[g_idx][t];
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
                DnRaw<DN_T> cur = load_dn_raw<DN_T>(dn_base + t64_0, lr64, d_ptr, row_0);

                auto emit_dn = [&](int row_out, const DnRaw<DN_T>& raw) {
                    float acc[1];
                    eval_dn_raw<DN_T, 1>(raw, s_dn_grid, s_hq4, s_hd, 0, 1, kSliceSb * 2, kSliceSb, acc);
                    const float val = rw_r[0] * acc[0];
                    if constexpr (DET_INT32) atomicAdd(out_i32 + (size_t) tok_r[0] * kDownOut + row_out, __float2int_rn(val * kMoeDetFixScale));
                    else                     atomicAdd(out_f32 + (size_t) tok_r[0] * kDownOut + row_out, val);
                };

#pragma unroll 1
                for (int it_raw = 0; it_raw < 15; ++it_raw) {
                    const int it1   = (it_raw + 1 + it_shift) & 15;
                    const int t64_1 = it1 * 2 + w_hi;
                    const int row_1 = t64_1 * 64 + lr64;
                    const DnRaw<DN_T> nxt = load_dn_raw<DN_T>(dn_base + t64_1, lr64, d_ptr, row_1);
                    emit_dn(row_0, cur);
                    row_0 = row_1;
                    cur   = nxt;
                }
                emit_dn(row_0, cur);
            } else {
#pragma unroll 1
                for (int it_raw = 0; it_raw < 16; ++it_raw) {
                    const int it   = (it_raw + it_shift) & 15;
                    const int t64  = it * 2 + w_hi;
                    const int row  = t64 * 64 + lr64;
                    const DnRaw<DN_T> raw = load_dn_raw<DN_T>(dn_base + t64, lr64, d_ptr, row);
                    float acc[M_TOK];
                    eval_dn_raw<DN_T, M_TOK>(raw, s_dn_grid, s_hq4, s_hd, 0, 1, kSliceSb * 2, kSliceSb, acc);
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
__global__ void __launch_bounds__(128, 4) soa_mmvq_ids_gate_up_kernel(MmvqIds ids, int rr) {
    static_assert(moe_soa_type_any(T));
    using TileT = typename SoaTraits<T>::GuTile;
    constexpr int kGridN = SoaTraits<T>::kGridWords;

    __shared__ uint32_t s_grid[kGridN];
    __shared__ int      s_xq[4 * 512];   // 8 KiB
    __shared__ float    s_dx[4 * 64];    // 1 KiB

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;

    soa_load_grid128<T>(s_grid, tid);
    __syncthreads();

    const MoeLptGroups* grp = reinterpret_cast<const MoeLptGroups*>(ids.group_buf);
    const int U = grp ? grp->count : rr;
    const int total_tiles = U * 64;
    const int t_begin = (int) (((int64_t) blockIdx.x * total_tiles) / gridDim.x);
    const int t_end   = (int) (((int64_t) (blockIdx.x + 1) * total_tiles) / gridDim.x);
    const int sb = lane >> 2;
    const int b0 = lane * 2;
    const int b1 = b0 + 1;

    int prev_g = -1, cur_m = 0, cur_e = 0;
    int rx0[8], rx1[8];
    float rdx0 = 0.f, rdx1 = 0.f;

    for (int ti = t_begin; ti < t_end; ++ti) {
        const int g_idx = ti >> 6;
        const int loc_t = ti & 63;
        const int s8    = loc_t >> 3;
        const int in_s8 = loc_t & 7;
        const bool is_up = (in_s8 >= 4);
        const int row_base = (is_up ? kDFf : 0) + s8 * 64 + (in_s8 & 3) * 16;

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
                const float acc = warp_sum(gu_pair_m1<T>(Tile, lr, lane, sb, s_grid, rx0, rx1, rdx0, rdx1));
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
                    s_dx[idx] = __low2float(__ldg(&xe[b].ds));
                    const int* p = reinterpret_cast<const int*>(xe[b].qs);
#pragma unroll
                    for (int j = 0; j < 8; ++j) s_xq[(t * 2 + h) * 256 + j * 32 + l] = __ldg(p + j);
                }
                __syncthreads();
#pragma unroll 1
                for (int it = 0; it < 4; ++it) {
                    const int lr = it * 4 + warp;
                    float acc4[4];
                    gu_pair_smem<T, 4>(Tile, lr, lane, sb, b0, b1, s_grid, s_xq, s_dx, 64, acc4);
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
__global__ void __launch_bounds__(128, 4) soa_mmvq_ids_down_kernel(MmvqIds ids, int rr) {
    static_assert(moe_soa_type_any(T));
    using TileT = typename SoaTraits<T>::DnTile;
    constexpr int kGridN = SoaTraits<T>::kGridWords;

    __shared__ uint32_t s_grid[kGridN];
    __shared__ alignas(16) int4 s_xq4[4 * 16 * 2];  // 2 KiB
    __shared__ float            s_dx[4 * 16];       // 256 B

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
                for (int idx = tid; idx < cur_m * 16; idx += 128) {
                    const int t = idx >> 4;
                    const int b = idx & 15;
                    const int slot_t = grp ? (int) grp->slot[g_idx][t] : g_idx;
                    const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(
                        reinterpret_cast<const uint8_t*>(ids.x) + (size_t) (slot_t / ids.x_every) * ids.x_stride);
                    s_dx[idx] = __low2float(__ldg(&xe[b].ds));
                    const int* p = reinterpret_cast<const int*>(xe[b].qs);
                    s_xq4[idx * 2 + 0] = make_int4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
                    s_xq4[idx * 2 + 1] = make_int4(__ldg(p + 4), __ldg(p + 5), __ldg(p + 6), __ldg(p + 7));
                }
                __syncthreads();
            }
        }

        const TileT* dn_slices = reinterpret_cast<const TileT*>(
            reinterpret_cast<const uint8_t*>(ids.table[cur_e]) + ids.offset);
        const uint16_t* dn_d = reinterpret_cast<const uint16_t*>(dn_slices + 8 * 32);
        const uint16_t dv0 = __ldcs(dn_d + row);
        const uint16_t dv1 = __ldcs(dn_d + kDownOut + row);

        if (cur_m == 1) {
            float acc = 0.f;
#pragma unroll 1
            for (int s8 = 0; s8 < 8; ++s8) {
                const DnRaw<T> raw = load_dn_raw_with_d<T>(dn_slices + s8 * 32 + t64, lr64, (s8 < 4) ? dv0 : dv1);
                float out1[1];
                const int b0 = s8 * 2, b1 = b0 + 1;
                eval_dn_raw<T, 1>(raw, s_grid, s_xq4, s_dx, b0, b1, 32, 16, out1);
                acc += out1[0];
            }
            const int slot0 = grp ? (int) grp->slot[g_idx][0] : g_idx;
            ids.y[(size_t) slot0 * ids.y_stride + row] = acc;
        } else {
            for (int t0 = 0; t0 < cur_m; t0 += 4) {
                const int n_loc = min(4, cur_m - t0);
                if (cur_m > 4) {
                    __syncthreads();
                    for (int idx = tid; idx < n_loc * 16; idx += 128) {
                        const int t = idx >> 4;
                        const int b = idx & 15;
                        const int slot_t = (int) grp->slot[g_idx][t0 + t];
                        const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(
                            reinterpret_cast<const uint8_t*>(ids.x) + (size_t) (slot_t / ids.x_every) * ids.x_stride);
                        s_dx[idx] = __low2float(__ldg(&xe[b].ds));
                        const int* p = reinterpret_cast<const int*>(xe[b].qs);
                        s_xq4[idx * 2 + 0] = make_int4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
                        s_xq4[idx * 2 + 1] = make_int4(__ldg(p + 4), __ldg(p + 5), __ldg(p + 6), __ldg(p + 7));
                    }
                    __syncthreads();
                }
                float acc[4] = {};
#pragma unroll 1
                for (int s8 = 0; s8 < 8; ++s8) {
                    const DnRaw<T> raw = load_dn_raw_with_d<T>(dn_slices + s8 * 32 + t64, lr64, (s8 < 4) ? dv0 : dv1);
                    float out4[4];
                    const int b0 = s8 * 2, b1 = b0 + 1;
                    eval_dn_raw<T, 4>(raw, s_grid, s_xq4, s_dx, b0, b1, 32, 16, out4);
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
__global__ void __launch_bounds__(128, 4) soa_mmvq_slots_gate_up_kernel(MmvqSlots slots, int count) {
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
    const int loc_t = (int) blockIdx.x;  // 0..63
    const int s8    = loc_t >> 3;
    const int in_s8 = loc_t & 7;
    const bool is_up = (in_s8 >= 4);
    const int row_base = (is_up ? kDFf : 0) + s8 * 64 + (in_s8 & 3) * 16;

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

    const TileT* Tile = reinterpret_cast<const TileT*>(slots.w[j]) + loc_t;
    float* y_dst = slots.y[j] + row_base;
#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        const int lr = it * 4 + warp;
        const float acc = warp_sum(gu_pair_m1<T>(Tile, lr, lane, sb, s_grid, rx0, rx1, rdx0, rdx1));
        if (lane == 0) y_dst[lr] = acc;
    }
}

template <int T>
__global__ void __launch_bounds__(128, 4) soa_mmvq_slots_down_kernel(MmvqSlots slots, int count) {
    static_assert(moe_soa_type_any(T));
    using TileT = typename SoaTraits<T>::DnTile;
    constexpr int kGridN = SoaTraits<T>::kGridWords;

    __shared__ uint32_t s_grid[kGridN];
    __shared__ alignas(16) int4 s_xq4[16 * 2];
    __shared__ float            s_dx[16];

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    soa_load_grid128<T>(s_grid, tid);
    const int j = (int) blockIdx.y;
    if (j >= count) return;
    if (tid < 16) {
        const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(slots.x[j]);
        s_dx[tid] = __low2float(__ldg(&xe[tid].ds));
        const int* p = reinterpret_cast<const int*>(xe[tid].qs);
        s_xq4[tid * 2 + 0] = make_int4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
        s_xq4[tid * 2 + 1] = make_int4(__ldg(p + 4), __ldg(p + 5), __ldg(p + 6), __ldg(p + 7));
    }
    __syncthreads();

    const int t64  = (int) blockIdx.x * 2 + (warp >> 1);
    const int lr64 = (warp & 1) * 32 + lane;
    const int row  = t64 * 64 + lr64;

    const TileT* dn_slices = reinterpret_cast<const TileT*>(slots.w[j]);
    const uint16_t* dn_d = reinterpret_cast<const uint16_t*>(dn_slices + 8 * 32);
    const uint16_t dv0 = __ldcs(dn_d + row);
    const uint16_t dv1 = __ldcs(dn_d + kDownOut + row);
    float acc = 0.f;
#pragma unroll 1
    for (int s8 = 0; s8 < 8; ++s8) {
        const DnRaw<T> raw = load_dn_raw_with_d<T>(dn_slices + s8 * 32 + t64, lr64, (s8 < 4) ? dv0 : dv1);
        float out1[1];
        const int b0 = s8 * 2, b1 = b0 + 1;
        eval_dn_raw<T, 1>(raw, s_grid, s_xq4, s_dx, b0, b1, 32, 16, out1);
        acc += out1[0];
    }
    slots.y[j][row] = acc;
}

template <int GU_T, int DN_T, bool DET_INT32>
void launch_persistent_s8(const void* const* table, size_t down_offset, const MoeLptGroups* grp,
                          const float* wts, const Q81Blk* xq, float clamp_limit, int n_tokens, int n_used,
                          void* out_buf, cudaStream_t st) {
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
            carveout_set[dev] = true;
        }
    }
#endif
    // Shale v0.6 universal SM-aware persistent CTA sizing (STRATA_MOE_CTA_V06=1 default; =0 reverts to v0.5):
    //   M=1       -> min(sm_count, n_used*8)  (1 CTA/SM)
    //   M=2..6    -> 2 * sm_count             (2 CTAs/SM: eliminates 4-CTA/SM L2/DRAM/atomic thrashing cliff at M=5..6)
    //   M=7..8    -> 3 * sm_count             (3 CTAs/SM: avoids 4-CTA/SM cliff while hiding latency at large U)
    int n_ctas;
    if (cta_mode == 0) {
        n_ctas = (n_tokens <= 1) ? std::min(64, n_used * 8) : (n_tokens <= 4) ? 136 : 272;
    } else if (cta_mode == 2) {
        n_ctas = (n_tokens <= 1) ? std::min(sm_count, n_used * 8) : (2 * sm_count);
    } else {
        n_ctas = (n_tokens <= 1) ? std::min(sm_count, n_used * 8)
               : (n_tokens <= 6) ? (2 * sm_count) : (3 * sm_count);
    }
    persistent_slice_fused_moe_s8_kernel<GU_T, DN_T, DET_INT32><<<n_ctas, dim3(32, 4), 0, st>>>(
        table, down_offset, grp, wts, xq, clamp_limit, n_used,
        DET_INT32 ? nullptr : reinterpret_cast<float*>(out_buf),
        DET_INT32 ? reinterpret_cast<int32_t*>(out_buf) : nullptr);
}

}  // namespace

void repack_iq3_gate_up_soa_gpu(int ty, const void* src_gate_aos, const void* src_up_aos, void* dst_soa,
                                size_t dst_stride, int n_experts, void* stream) {
    if (n_experts <= 0) return;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid(64, (unsigned) n_experts);
    const uint8_t* sg = reinterpret_cast<const uint8_t*>(src_gate_aos);
    const uint8_t* su = reinterpret_cast<const uint8_t*>(src_up_aos);
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst_soa);
    switch (ty) {
        case 21: repack_gate_up_soa_kernel<21><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts); break;
        case 18: repack_gate_up_soa_kernel<18><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts); break;
        case 16: repack_gate_up_soa_kernel<16><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts); break;
        case 17: repack_gate_up_soa_kernel<17><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts); break;
        case 22: repack_gate_up_soa_kernel<22><<<grid, 256, 0, st>>>(sg, su, dst, dst_stride, n_experts); break;
        default: break;
    }
}

void repack_iq3_down_soa_gpu(int ty, const void* src_down_aos, void* dst_soa, size_t dst_stride,
                             int n_experts, void* stream) {
    if (n_experts <= 0) return;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid(32, (unsigned) n_experts);
    const uint8_t* sd = reinterpret_cast<const uint8_t*>(src_down_aos);
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst_soa);
    switch (ty) {
        case 21: repack_down_soa_kernel<21><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts); break;
        case 18: repack_down_soa_kernel<18><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts); break;
        case 16: repack_down_soa_kernel<16><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts); break;
        case 17: repack_down_soa_kernel<17><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts); break;
        case 22: repack_down_soa_kernel<22><<<grid, 256, 0, st>>>(sd, dst, dst_stride, n_experts); break;
        default: break;
    }
}

bool moe_persistent_iq3_soa(int gu_ty, int dn_ty, const void* const* table, size_t down_offset,
                            const void* grp_lpt, const float* wts, const void* xq, float clamp_limit,
                            int n_tokens, int n_used, int n_embd, int n_ff,
                            void* out_buf, bool det_int32, void* stream) {
    if (!iq3_soa_dims_supported(n_embd, n_ff) || !moe_soa_type_supported(gu_ty) || !moe_soa_type_supported(dn_ty) ||
        !grp_lpt || !out_buf || n_tokens < 1 || n_tokens > 8 || n_tokens * n_used > 64) {
        return false;
    }
    const auto* grp = reinterpret_cast<const MoeLptGroups*>(grp_lpt);
    const auto* x   = reinterpret_cast<const Q81Blk*>(xq);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);

    auto dispatch_dn = [&](auto gu_tag, auto det_tag) -> bool {
        constexpr int GU = decltype(gu_tag)::value;
        constexpr bool D = decltype(det_tag)::value;
        switch (dn_ty) {
            case 16: launch_persistent_s8<GU, 16, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st); break;
            case 17: launch_persistent_s8<GU, 17, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st); break;
            case 18: launch_persistent_s8<GU, 18, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st); break;
            case 21: launch_persistent_s8<GU, 21, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st); break;
            case 22: launch_persistent_s8<GU, 22, D>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st); break;
            default: return false;
        }
        return cudaGetLastError() == cudaSuccess;
    };
    auto launch_pair = [&](auto det_tag) -> bool {
        switch (gu_ty) {
            case 16: return dispatch_dn(std::integral_constant<int, 16>{}, det_tag);
            case 17: return dispatch_dn(std::integral_constant<int, 17>{}, det_tag);
            case 18: return dispatch_dn(std::integral_constant<int, 18>{}, det_tag);
            case 21: return dispatch_dn(std::integral_constant<int, 21>{}, det_tag);
            case 22: return dispatch_dn(std::integral_constant<int, 22>{}, det_tag);
            default: return false;
        }
    };
    return det_int32 ? launch_pair(std::true_type{}) : launch_pair(std::false_type{});
}

bool moe_soa_mmvq_ids_gate_up(int ty, const MmvqIds& ids, int rr, int n_in, int n_out, void* stream) {
    if (!moe_soa_type_supported(ty) || n_in != kDModel || n_out != 2 * kDFf || rr <= 0) return false;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_ctas = (rr <= 8) ? 136 : 204;
    switch (ty) {
        case 21: soa_mmvq_ids_gate_up_kernel<21><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr); break;
        case 18: soa_mmvq_ids_gate_up_kernel<18><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr); break;
        case 16: soa_mmvq_ids_gate_up_kernel<16><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr); break;
        case 17: soa_mmvq_ids_gate_up_kernel<17><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr); break;
        case 22: soa_mmvq_ids_gate_up_kernel<22><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool moe_soa_mmvq_ids_down(int ty, const MmvqIds& ids, int rr, int n_in, int n_out, void* stream) {
    if (!moe_soa_type_supported(ty) || n_in != kDFf || n_out != kDownOut || rr <= 0) return false;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_ctas = (rr <= 8) ? 136 : 272;
    switch (ty) {
        case 21: soa_mmvq_ids_down_kernel<21><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr); break;
        case 18: soa_mmvq_ids_down_kernel<18><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr); break;
        case 16: soa_mmvq_ids_down_kernel<16><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr); break;
        case 17: soa_mmvq_ids_down_kernel<17><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr); break;
        case 22: soa_mmvq_ids_down_kernel<22><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool moe_soa_mmvq_slots(int ty, const MmvqSlots& slots, int count, int n_in, int n_out, bool is_down, void* stream) {
    if (!moe_soa_type_supported(ty) || count <= 0) return false;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (!is_down) {
        if (n_in != kDModel || n_out != 2 * kDFf) return false;
        const dim3 grid(64, (unsigned) count);
        switch (ty) {
            case 21: soa_mmvq_slots_gate_up_kernel<21><<<grid, dim3(32, 4), 0, st>>>(slots, count); break;
            case 18: soa_mmvq_slots_gate_up_kernel<18><<<grid, dim3(32, 4), 0, st>>>(slots, count); break;
            case 16: soa_mmvq_slots_gate_up_kernel<16><<<grid, dim3(32, 4), 0, st>>>(slots, count); break;
            case 17: soa_mmvq_slots_gate_up_kernel<17><<<grid, dim3(32, 4), 0, st>>>(slots, count); break;
            case 22: soa_mmvq_slots_gate_up_kernel<22><<<grid, dim3(32, 4), 0, st>>>(slots, count); break;
            default: return false;
        }
    } else {
        if (n_in != kDFf || n_out != kDownOut) return false;
        const dim3 grid(16, (unsigned) count);
        switch (ty) {
            case 21: soa_mmvq_slots_down_kernel<21><<<grid, dim3(32, 4), 0, st>>>(slots, count); break;
            case 18: soa_mmvq_slots_down_kernel<18><<<grid, dim3(32, 4), 0, st>>>(slots, count); break;
            case 16: soa_mmvq_slots_down_kernel<16><<<grid, dim3(32, 4), 0, st>>>(slots, count); break;
            case 17: soa_mmvq_slots_down_kernel<17><<<grid, dim3(32, 4), 0, st>>>(slots, count); break;
            case 22: soa_mmvq_slots_down_kernel<22><<<grid, dim3(32, 4), 0, st>>>(slots, count); break;
            default: return false;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int T, typename TileT>
__device__ __forceinline__ float soa_dequant_elem(
    const TileT* Tile, int ti, float d_w, int half, int in32) {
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
    } else {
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
        const float d_w = __half2float(__ushort_as_half(Tile->d[lr * 8 + S_]));
        v = soa_dequant_elem<T>(Tile, lr * 32 + lane, d_w, half, in32);
    } else {
        using TileT = typename SoaTraits<T>::DnTile;
        const int s8   = S_ * 4 + (ib >> 1);
        const int t64  = row >> 6;
        const int lr64 = row & 63;
        const TileT* dn_slices = reinterpret_cast<const TileT*>(w_soa);
        const uint16_t* dn_d = reinterpret_cast<const uint16_t*>(dn_slices + 8 * 32);
        const TileT* Tile = dn_slices + s8 * 32 + t64;
        const float d_w = __half2float(__ushort_as_half(dn_d[S_ * kDownOut + row]));
        v = soa_dequant_elem<T>(Tile, lr64, d_w, half, in32);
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
            default: return false;
        }
        return true;
    };
    if (!(soa_mode == 1 ? launch(std::integral_constant<int, 1>{}) : launch(std::integral_constant<int, 2>{}))) return false;
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels
