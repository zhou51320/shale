// src/kernels/cuda/dense_soa_sm75.cu - Shale v0.3 Architecture 5A:
//   Zero-padding R_TILE=32 Tile-Local True SoA for dense K-quant & IQ4_XS projections
//   (Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23) + Full-Vocab Q6_K LM Head.
//   Strict invariants: STACK == 0 && LOCAL == 0 && LDL == 0 && STL == 0, 0 B weight padding,
//   100% generic over matrix shapes (n_out % 32 == 0, n_in % 256 == 0).

#include "strata/kernels/dense_soa_sm75.hpp"
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 B");

struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "Q4KBlock must be 144 B");

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(Q5KBlock) == 176, "Q5KBlock must be 176 B");

struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};
static_assert(sizeof(Q6KBlock) == 210, "Q6KBlock must be 210 B");

struct IQ4XSBlock {
    half     d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
static_assert(sizeof(IQ4XSBlock) == 136, "IQ4XSBlock must be 136 B");

// IQ4_NL codebook packed into 4 uint32 registers (0 SMEM/constant traffic):
// {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
__device__ __forceinline__ void iq4nl_table16(uint32_t q4, uint32_t& lo, uint32_t& hi) {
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
    lo = __byte_perm(m0, m1, 0x6420);
    hi = __byte_perm(m0, m1, 0x7531);
}

// ============================================================================
// 1. ZERO-STACK GPU STREAMING REPACK KERNELS (AoS -> Tile32 SoA, 0 B padding)
// ============================================================================

__device__ __forceinline__ uint8_t read_q6k_u6(const Q6KBlock& b, int idx) {
    const int h = idx >> 7;
    const int rem = idx & 127;
    const int qgrp = rem >> 5;
    const int l = rem & 31;
    const uint8_t* ql = b.ql + 64 * h;
    const uint8_t* qh = b.qh + 32 * h;
    const uint8_t lb = ql[((qgrp & 1) ? 32 : 0) + l];
    const uint8_t lo = (qgrp >= 2) ? (lb >> 4) : (lb & 0x0Fu);
    const uint8_t hi = (qh[l] >> (2 * qgrp)) & 3u;
    return uint8_t(lo | (hi << 4));
}

__global__ void __launch_bounds__(32) repack_q6k_to_soa32_kernel(
    const Q6KBlock* __restrict__ src, Q6KSoATile32* __restrict__ dst, int n_sb) {
    const int rt   = blockIdx.x;
    const int sb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int row  = rt * 32 + lane;

    const Q6KBlock& b = src[size_t(row) * n_sb + sb];
    Q6KSoATile32& tile = dst[size_t(rt) * n_sb + sb];

#pragma unroll 1
    for (int kc = 0; kc < 8; ++kc) {
        const int base = kc * 32;
        uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        uint32_t h0 = 0, h1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t q00 = read_q6k_u6(b, base +  0 + i);
            const uint8_t q04 = read_q6k_u6(b, base +  4 + i);
            const uint8_t q08 = read_q6k_u6(b, base +  8 + i);
            const uint8_t q12 = read_q6k_u6(b, base + 12 + i);
            const uint8_t q16 = read_q6k_u6(b, base + 16 + i);
            const uint8_t q20 = read_q6k_u6(b, base + 20 + i);
            const uint8_t q24 = read_q6k_u6(b, base + 24 + i);
            const uint8_t q28 = read_q6k_u6(b, base + 28 + i);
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
        tile.ql[kc][lane] = make_uint4(u0, u1, u2, u3);
        tile.qh[kc][lane] = make_uint2(h0, h1);
    }

    uint32_t scw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        scw[i] = uint32_t(uint8_t(b.scales[4 * i + 0]))
               | (uint32_t(uint8_t(b.scales[4 * i + 1])) << 8)
               | (uint32_t(uint8_t(b.scales[4 * i + 2])) << 16)
               | (uint32_t(uint8_t(b.scales[4 * i + 3])) << 24);
    }
    tile.sc[lane] = make_uint4(scw[0], scw[1], scw[2], scw[3]);
    tile.d[lane]  = *reinterpret_cast<const uint16_t*>(&b.d);
}

__global__ void __launch_bounds__(32) repack_q5k_to_soa32_kernel(
    const Q5KBlock* __restrict__ src, Q5KSoATile32* __restrict__ dst, int n_sb) {
    const int rt   = blockIdx.x;
    const int sb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int row  = rt * 32 + lane;

    const Q5KBlock& b = src[size_t(row) * n_sb + sb];
    Q5KSoATile32& tile = dst[size_t(rt) * n_sb + sb];

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(&b);
    tile.dm_sc[lane] = make_uint4(hdr[0], hdr[1], hdr[2], hdr[3]);

#pragma unroll 1
    for (int kc = 0; kc < 8; ++kc) {
        const uint8_t* qs32 = b.qs + 32 * (kc >> 1);
        const int hi_sh = (kc & 1) ? 4 : 0;
        uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        uint32_t qh_w = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t n00 = (qs32[ 0 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n04 = (qs32[ 4 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n08 = (qs32[ 8 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n12 = (qs32[12 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n16 = (qs32[16 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n20 = (qs32[20 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n24 = (qs32[24 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n28 = (qs32[28 + i] >> hi_sh) & 0x0Fu;
            u0 |= uint32_t(n00 | (n04 << 4)) << (8 * i);
            u1 |= uint32_t(n08 | (n12 << 4)) << (8 * i);
            u2 |= uint32_t(n16 | (n20 << 4)) << (8 * i);
            u3 |= uint32_t(n24 | (n28 << 4)) << (8 * i);

            uint8_t hb = 0;
            hb |= (((b.qh[ 0 + i] >> kc) & 1u) << 0);
            hb |= (((b.qh[ 4 + i] >> kc) & 1u) << 1);
            hb |= (((b.qh[ 8 + i] >> kc) & 1u) << 2);
            hb |= (((b.qh[12 + i] >> kc) & 1u) << 3);
            hb |= (((b.qh[16 + i] >> kc) & 1u) << 4);
            hb |= (((b.qh[20 + i] >> kc) & 1u) << 5);
            hb |= (((b.qh[24 + i] >> kc) & 1u) << 6);
            hb |= (((b.qh[28 + i] >> kc) & 1u) << 7);
            qh_w |= uint32_t(hb) << (8 * i);
        }
        tile.qs[kc][lane] = make_uint4(u0, u1, u2, u3);
        tile.qh[kc][lane] = qh_w;
    }
}

__global__ void __launch_bounds__(32) repack_q4k_to_soa32_kernel(
    const Q4KBlock* __restrict__ src, Q4KSoATile32* __restrict__ dst, int n_sb) {
    const int rt   = blockIdx.x;
    const int sb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int row  = rt * 32 + lane;

    const Q4KBlock& b = src[size_t(row) * n_sb + sb];
    Q4KSoATile32& tile = dst[size_t(rt) * n_sb + sb];

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(&b);
    tile.dm_sc[lane] = make_uint4(hdr[0], hdr[1], hdr[2], hdr[3]);

#pragma unroll 1
    for (int kc = 0; kc < 8; ++kc) {
        const uint8_t* qs32 = b.qs + 32 * (kc >> 1);
        const int hi_sh = (kc & 1) ? 4 : 0;
        uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t n00 = (qs32[ 0 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n04 = (qs32[ 4 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n08 = (qs32[ 8 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n12 = (qs32[12 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n16 = (qs32[16 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n20 = (qs32[20 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n24 = (qs32[24 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n28 = (qs32[28 + i] >> hi_sh) & 0x0Fu;
            u0 |= uint32_t(n00 | (n04 << 4)) << (8 * i);
            u1 |= uint32_t(n08 | (n12 << 4)) << (8 * i);
            u2 |= uint32_t(n16 | (n20 << 4)) << (8 * i);
            u3 |= uint32_t(n24 | (n28 << 4)) << (8 * i);
        }
        tile.qs[kc][lane] = make_uint4(u0, u1, u2, u3);
    }
}

__global__ void __launch_bounds__(32) repack_iq4xs_to_soa32_kernel(
    const IQ4XSBlock* __restrict__ src, IQ4XSSoATile32* __restrict__ dst, int n_sb) {
    const int rt   = blockIdx.x;
    const int sb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int row  = rt * 32 + lane;

    const IQ4XSBlock& b = src[size_t(row) * n_sb + sb];
    IQ4XSSoATile32& tile = dst[size_t(rt) * n_sb + sb];

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(&b);
    tile.d_sc[lane] = make_uint2(hdr[0], hdr[1]);

    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(b.qs);
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        tile.qs[kc][lane] = make_uint4(q32[kc * 4 + 0], q32[kc * 4 + 1], q32[kc * 4 + 2], q32[kc * 4 + 3]);
    }
}

// ============================================================================
// 2. FORMAT-GENERIC DEVICE SUBBLOCK EVALUATOR (Q4_K / Q5_K / Q6_K / IQ4_XS)
//    All loads use __ldcs (LDG.E.EF.128 / 64 / 32) on 16B/64B aligned planes.
// ============================================================================

template<int TY> struct SoaTileOf;
template<> struct SoaTileOf<14> { using Type = Q6KSoATile32; };
template<> struct SoaTileOf<13> { using Type = Q5KSoATile32; };
template<> struct SoaTileOf<12> { using Type = Q4KSoATile32; };
template<> struct SoaTileOf<23> { using Type = IQ4XSSoATile32; };

__device__ __forceinline__ void k4_scale_min(const uint4& dm_sc, int kc, int& sc_out, int& mn_out) {
    auto sb_byte = [&](int j) -> uint32_t {
        const uint32_t w = (j < 4) ? dm_sc.y : ((j < 8) ? dm_sc.z : dm_sc.w);
        return (w >> (8 * (j & 3))) & 0xFFu;
    };
    if (kc < 4) {
        sc_out = int(sb_byte(kc) & 63u);
        mn_out = int(sb_byte(kc + 4) & 63u);
    } else {
        sc_out = int((sb_byte(kc + 4) & 15u) | ((sb_byte(kc - 4) >> 6) << 4));
        mn_out = int((sb_byte(kc + 4) >> 4) | ((sb_byte(kc) >> 6) << 4));
    }
}

// Evaluate one full superblock (8 kc chunks = 256 K) for `lane` (1 row) across NCOLS activation columns.
// SMEM x layout: sx_qs[qb_local][m][2], sx_d8[qb_local][m], sx_s16[qb_local*2 + {0,1}][m] (stores raw sum(x[0..15])).
template<int TY, int NCOLS, int QB_STRIDE, bool LOW_REG = false>
__device__ __forceinline__ void eval_superblock_dp4a(
    const typename SoaTileOf<TY>::Type* __restrict__ T,
    int lane, int qb_base,
    const int4  (&sx_qs)[QB_STRIDE][NCOLS][2],
    const float (&sx_d8)[QB_STRIDE][NCOLS],
    const int   (&sx_s16)[QB_STRIDE * 2][NCOLS],
    float (&acc)[NCOLS]) {

    if constexpr (TY == 14) {
        // Q6_K: w = d * sc * (q - 32), q in [0..63]
        const uint4 sc_vec = __ldcs(&T->sc[lane]);
        const uint16_t d_bits = __ldcs(&T->d[lane]);
        const float dw = __half2float(*reinterpret_cast<const half*>(&d_bits));

        float sb_acc[LOW_REG ? 1 : NCOLS];
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) sb_acc[m] = 0.0f;
        }

        uint4 ql_cur = __ldcs(&T->ql[0][lane]);
        uint2 qh_cur = __ldcs(&T->qh[0][lane]);

#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 ql_nxt;
            uint2 qh_nxt;
            if (kc + 1 < 8) {
                ql_nxt = __ldcs(&T->ql[kc + 1][lane]);
                qh_nxt = __ldcs(&T->qh[kc + 1][lane]);
            }
            const int qb = qb_base + kc;
            const uint32_t scw = (kc < 2) ? sc_vec.x : ((kc < 4) ? sc_vec.y : ((kc < 6) ? sc_vec.z : sc_vec.w));
            const int sh = (kc & 1) ? 16 : 0;
            const int sc0 = int(int8_t((scw >> (sh + 0)) & 0xFFu));
            const int sc1 = int(int8_t((scw >> (sh + 8)) & 0xFFu));

            const uint32_t u0 = ql_cur.x, u1 = ql_cur.y, u2 = ql_cur.z, u3 = ql_cur.w;
            const uint32_t h0 = qh_cur.x, h1 = qh_cur.y;
            const int q0 = int((u0 & 0x0f0f0f0fu) | ((h0 << 4) & 0x30303030u));
            const int q1 = int(((u0 >> 4) & 0x0f0f0f0fu) | ((h0 << 2) & 0x30303030u));
            const int q2 = int((u1 & 0x0f0f0f0fu) | (h0 & 0x30303030u));
            const int q3 = int(((u1 >> 4) & 0x0f0f0f0fu) | ((h0 >> 2) & 0x30303030u));
            const int q4 = int((u2 & 0x0f0f0f0fu) | ((h1 << 4) & 0x30303030u));
            const int q5 = int(((u2 >> 4) & 0x0f0f0f0fu) | ((h1 << 2) & 0x30303030u));
            const int q6 = int((u3 & 0x0f0f0f0fu) | (h1 & 0x30303030u));
            const int q7 = int(((u3 >> 4) & 0x0f0f0f0fu) | ((h1 >> 2) & 0x30303030u));

#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[qb][m][0];
                const int4 xhi = sx_qs[qb][m][1];
                int d0 = -32 * sx_s16[qb * 2 + 0][m];
                d0 = STRATA_DP4A(q0, xlo.x, d0); d0 = STRATA_DP4A(q1, xlo.y, d0);
                d0 = STRATA_DP4A(q2, xlo.z, d0); d0 = STRATA_DP4A(q3, xlo.w, d0);
                int d1 = -32 * sx_s16[qb * 2 + 1][m];
                d1 = STRATA_DP4A(q4, xhi.x, d1); d1 = STRATA_DP4A(q5, xhi.y, d1);
                d1 = STRATA_DP4A(q6, xhi.z, d1); d1 = STRATA_DP4A(q7, xhi.w, d1);
                if constexpr (LOW_REG) {
                    acc[m] = fmaf(dw * sx_d8[qb][m], __int2float_rn(d0 * sc0 + d1 * sc1), acc[m]);
                } else {
                    sb_acc[m] += sx_d8[qb][m] * __int2float_rn(d0 * sc0 + d1 * sc1);
                }
            }
            if (kc + 1 < 8) { ql_cur = ql_nxt; qh_cur = qh_nxt; }
        }
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) acc[m] += dw * sb_acc[m];
        }

    } else if constexpr (TY == 13 || TY == 12) {
        // Q5_K / Q4_K: w = d * sc * q - dmin * mn, q in [0..31] or [0..15]
        const uint4 dm_sc = __ldcs(&T->dm_sc[lane]);
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_sc.x));

        float sb_d[LOW_REG ? 1 : NCOLS], sb_m[LOW_REG ? 1 : NCOLS];
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) { sb_d[m] = 0.0f; sb_m[m] = 0.0f; }
        }

        uint4 qs_cur = __ldcs(&T->qs[0][lane]);
        uint32_t qh_cur = 0;
        if constexpr (TY == 13) qh_cur = __ldcs(&T->qh[0][lane]);

#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 qs_nxt;
            uint32_t qh_nxt = 0;
            if (kc + 1 < 8) {
                qs_nxt = __ldcs(&T->qs[kc + 1][lane]);
                if constexpr (TY == 13) qh_nxt = __ldcs(&T->qh[kc + 1][lane]);
            }
            const int qb = qb_base + kc;
            int sc = 0, mn = 0;
            k4_scale_min(dm_sc, kc, sc, mn);

            const uint32_t u0 = qs_cur.x, u1 = qs_cur.y, u2 = qs_cur.z, u3 = qs_cur.w;
            int q0 = int(u0 & 0x0f0f0f0fu);
            int q1 = int((u0 >> 4) & 0x0f0f0f0fu);
            int q2 = int(u1 & 0x0f0f0f0fu);
            int q3 = int((u1 >> 4) & 0x0f0f0f0fu);
            int q4 = int(u2 & 0x0f0f0f0fu);
            int q5 = int((u2 >> 4) & 0x0f0f0f0fu);
            int q6 = int(u3 & 0x0f0f0f0fu);
            int q7 = int((u3 >> 4) & 0x0f0f0f0fu);
            if constexpr (TY == 13) {
                q0 |= int(((qh_cur >> 0) & 0x01010101u) << 4);
                q1 |= int(((qh_cur >> 1) & 0x01010101u) << 4);
                q2 |= int(((qh_cur >> 2) & 0x01010101u) << 4);
                q3 |= int(((qh_cur >> 3) & 0x01010101u) << 4);
                q4 |= int(((qh_cur >> 4) & 0x01010101u) << 4);
                q5 |= int(((qh_cur >> 5) & 0x01010101u) << 4);
                q6 |= int(((qh_cur >> 6) & 0x01010101u) << 4);
                q7 |= int(((qh_cur >> 7) & 0x01010101u) << 4);
            }

#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[qb][m][0];
                const int4 xhi = sx_qs[qb][m][1];
                int dot = 0;
                dot = STRATA_DP4A(q0, xlo.x, dot); dot = STRATA_DP4A(q1, xlo.y, dot);
                dot = STRATA_DP4A(q2, xlo.z, dot); dot = STRATA_DP4A(q3, xlo.w, dot);
                dot = STRATA_DP4A(q4, xhi.x, dot); dot = STRATA_DP4A(q5, xhi.y, dot);
                dot = STRATA_DP4A(q6, xhi.z, dot); dot = STRATA_DP4A(q7, xhi.w, dot);
                const float d8 = sx_d8[qb][m];
                const int s32 = sx_s16[qb * 2 + 0][m] + sx_s16[qb * 2 + 1][m];
                if constexpr (LOW_REG) {
                    acc[m] = fmaf(dmf.x * d8, __int2float_rn(dot * sc),
                                  fmaf(-dmf.y * d8, __int2float_rn(s32 * mn), acc[m]));
                } else {
                    sb_d[m] += d8 * __int2float_rn(dot * sc);
                    sb_m[m] += d8 * __int2float_rn(s32 * mn);
                }
            }
            if (kc + 1 < 8) {
                qs_cur = qs_nxt;
                if constexpr (TY == 13) qh_cur = qh_nxt;
            }
        }
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) acc[m] += fmaf(dmf.x, sb_d[m], -dmf.y * sb_m[m]);
        }

    } else {
        // IQ4_XS (23): w = d * (ls - 32) * kvalues_iq4nl[nib]
        const uint2 d_sc = __ldcs(&T->d_sc[lane]);
        const uint16_t d_bits = uint16_t(d_sc.x & 0xFFFFu);
        const float dw = __half2float(*reinterpret_cast<const half*>(&d_bits));
        const uint32_t sc_h = d_sc.x >> 16;
        const uint32_t sc_l = d_sc.y;

        float sb_acc[LOW_REG ? 1 : NCOLS];
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) sb_acc[m] = 0.0f;
        }

        uint4 qs_cur = __ldcs(&T->qs[0][lane]);

#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 qs_nxt;
            if (kc + 1 < 8) qs_nxt = __ldcs(&T->qs[kc + 1][lane]);
            const int qb = qb_base + kc;
            const int ls = int(((sc_l >> (4 * (kc & 1) + 8 * (kc >> 1))) & 15u) | (((sc_h >> (2 * kc)) & 3u) << 4)) - 32;

            uint32_t q0, q1, q2, q3, q4, q5, q6, q7;
            iq4nl_table16(qs_cur.x, q0, q4);
            iq4nl_table16(qs_cur.y, q1, q5);
            iq4nl_table16(qs_cur.z, q2, q6);
            iq4nl_table16(qs_cur.w, q3, q7);

#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[qb][m][0];
                const int4 xhi = sx_qs[qb][m][1];
                int dot = 0;
                dot = STRATA_DP4A(int(q0), xlo.x, dot); dot = STRATA_DP4A(int(q1), xlo.y, dot);
                dot = STRATA_DP4A(int(q2), xlo.z, dot); dot = STRATA_DP4A(int(q3), xlo.w, dot);
                dot = STRATA_DP4A(int(q4), xhi.x, dot); dot = STRATA_DP4A(int(q5), xhi.y, dot);
                dot = STRATA_DP4A(int(q6), xhi.z, dot); dot = STRATA_DP4A(int(q7), xhi.w, dot);
                if constexpr (LOW_REG) {
                    acc[m] = fmaf(dw * sx_d8[qb][m], __int2float_rn(dot * ls), acc[m]);
                } else {
                    sb_acc[m] += sx_d8[qb][m] * __int2float_rn(dot * ls);
                }
            }
            if (kc + 1 < 8) qs_cur = qs_nxt;
        }
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) acc[m] += dw * sb_acc[m];
        }
    }
}

// Helper: cooperatively load [qb0, qb0 + n_load) Q8_1 blocks across NCOLS into SMEM
template<int TY, int NCOLS, int QB_STRIDE>
__device__ __forceinline__ void load_q81_smem(
    const Q81Block* __restrict__ x, int n_q8, int qb0, int n_load, int tid, int nthreads,
    int4  (&sx_qs)[QB_STRIDE][NCOLS][2],
    float (&sx_d8)[QB_STRIDE][NCOLS],
    int   (&sx_s16)[QB_STRIDE * 2][NCOLS]) {
    const int total = NCOLS * n_load;
    for (int idx = tid; idx < total; idx += nthreads) {
        const int m  = idx / n_load;
        const int lq = idx % n_load;
        const Q81Block* xb = x + size_t(m) * n_q8 + qb0 + lq;
        const int* qp = reinterpret_cast<const int*>(xb->qs);
        const int4 qlo = make_int4(qp[0], qp[1], qp[2], qp[3]);
        const int4 qhi = make_int4(qp[4], qp[5], qp[6], qp[7]);
        sx_qs[lq][m][0] = qlo;
        sx_qs[lq][m][1] = qhi;
        sx_d8[lq][m] = __low2float(xb->ds);
        if constexpr (TY != 23) {
            int s0 = 0, s1 = 0;
            s0 = STRATA_DP4A(0x01010101, qlo.x, s0); s0 = STRATA_DP4A(0x01010101, qlo.y, s0);
            s0 = STRATA_DP4A(0x01010101, qlo.z, s0); s0 = STRATA_DP4A(0x01010101, qlo.w, s0);
            s1 = STRATA_DP4A(0x01010101, qhi.x, s1); s1 = STRATA_DP4A(0x01010101, qhi.y, s1);
            s1 = STRATA_DP4A(0x01010101, qhi.z, s1); s1 = STRATA_DP4A(0x01010101, qhi.w, s1);
            sx_s16[lq * 2 + 0][m] = s0;
            sx_s16[lq * 2 + 1][m] = s1;
        }
    }
}

// ============================================================================
// 3. DECODE KERNEL FAMILY A: Full-K SMEM64 SoA-DP4A (n_sb <= 8, 0 inner syncs!)
// ============================================================================
template<int TY, int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_dp4a_smem64_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int MAX_QB = 64; // up to K = 2048
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int rt      = blockIdx.x * 4 + warp_id;
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[MAX_QB][NCOLS][2];
    __shared__ float sx_d8[MAX_QB][NCOLS];
    __shared__ int   sx_s16[MAX_QB * 2][NCOLS];

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, threadIdx.x, 128, sx_qs, sx_d8, sx_s16);
    __syncthreads();
    if (row >= n_out) return;

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const auto* tile_base = tiles + size_t(rt) * n_sb;
    for (int sb = 0; sb < n_sb; ++sb) {
        eval_superblock_dp4a<TY, NCOLS, MAX_QB>(tile_base + sb, lane, sb * 8, sx_qs, sx_d8, sx_s16, acc);
    }
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) y[size_t(m) * n_out + row] = acc[m];
}

// ============================================================================
// 4. DECODE KERNEL FAMILY B: Staged 1-SB SoA-DP4A (arbitrary K > 2048)
// ============================================================================
template<int TY, int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_dp4a_staged_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int rt      = blockIdx.x * 4 + warp_id;
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[8][NCOLS][2];
    __shared__ float sx_d8[8][NCOLS];
    __shared__ int   sx_s16[16][NCOLS];

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const bool valid = (row < n_out);
    const auto* tile_base = tiles + size_t(rt) * n_sb;

    for (int sb = 0; sb < n_sb; ++sb) {
        load_q81_smem<TY, NCOLS, 8>(x, n_q8, sb * 8, 8, threadIdx.x, 128, sx_qs, sx_d8, sx_s16);
        __syncthreads();
        if (valid) {
            eval_superblock_dp4a<TY, NCOLS, 8>(tile_base + sb, lane, 0, sx_qs, sx_d8, sx_s16, acc);
        }
        __syncthreads();
    }
    if (valid) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) y[size_t(m) * n_out + row] = acc[m];
    }
}

// ============================================================================
// 5. DECODE KERNEL FAMILY C: Deterministic 8-Warp Split-K CTA (small n_out / large K)
//    1 CTA = 8 warps (256 threads) = 1 tile of 32 rows; warps split n_sb superblocks,
//    zero atomicAdd, zero cudaMemset, 100% bitwise deterministic & CUDA Graph safe!
// ============================================================================
template<int TY, int NCOLS>
__launch_bounds__(256, 2)
__global__ void dense_soa_dp4a_splitk8w_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int rt      = blockIdx.x;
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[WARPS][8][NCOLS][2];
    __shared__ float sx_d8[WARPS][8][NCOLS];
    __shared__ int   sx_s16[WARPS][16][NCOLS];
    __shared__ float partial[WARPS - 1][NCOLS][32];

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const auto* tile_base = tiles + size_t(rt) * n_sb;
    for (int sb = warp_id; sb < n_sb; sb += WARPS) {
        load_q81_smem<TY, NCOLS, 8>(x, n_q8, sb * 8, 8, lane, 32, sx_qs[warp_id], sx_d8[warp_id], sx_s16[warp_id]);
        __syncwarp();
        if (row < n_out) {
            eval_superblock_dp4a<TY, NCOLS, 8>(tile_base + sb, lane, 0, sx_qs[warp_id], sx_d8[warp_id], sx_s16[warp_id], acc);
        }
        __syncwarp();
    }

    if (warp_id > 0) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) partial[warp_id - 1][m][lane] = acc[m];
    }
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) v += partial[w][m][lane];
            y[size_t(m) * n_out + row] = v;
        }
    }
}

// ============================================================================
// 5B. DECODE KERNEL FAMILY C2: Deterministic 4-Warp Split-K CTA (medium n_out, 68-SM wave-tail fix)
//     1 CTA = 4 warps (128 threads) = 1 tile of 32 rows; warps split n_sb (4..8) superblocks,
//     sharing full-K SMEM64 activation load. Eliminates 68-SM wave-tail waste on n_tiles in [128, 768]
//     (e.g., 12288x2048 grid 96 -> 384 CTAs; 8192x2048 grid 64 -> 256 CTAs).
//     Zero atomicAdd, 100% bitwise deterministic & CUDA Graph safe!
// ============================================================================
template<int TY, int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_dp4a_splitk4w_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int WARPS  = 4;
    constexpr int MAX_QB = 64; // up to K = 2048 (n_sb <= 8)
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int rt      = int(blockIdx.x);
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[MAX_QB][NCOLS][2];
    __shared__ float sx_d8[MAX_QB][NCOLS];
    __shared__ int   sx_s16[MAX_QB * 2][NCOLS];
    __shared__ float partial[WARPS - 1][NCOLS][32];

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 128, sx_qs, sx_d8, sx_s16);
    __syncthreads();

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    if (row < n_out) {
        const auto* tile_base = tiles + size_t(rt) * n_sb;
        for (int sb = warp_id; sb < n_sb; sb += WARPS) {
            eval_superblock_dp4a<TY, NCOLS, MAX_QB>(tile_base + sb, lane, sb * 8, sx_qs, sx_d8, sx_s16, acc);
        }
        if (warp_id > 0) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) partial[warp_id - 1][m][lane] = acc[m];
        }
    }
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) v += partial[w][m][lane];
            y[size_t(m) * n_out + row] = v;
        }
    }
}

// ============================================================================
// 5C. DECODE KERNEL FAMILY C3 (Shale v0.5 D1):
//     - Low-register SMEM64 DP4A (eliminates sb_d/sb_m/sb_acc register bloat for M=6..8)
//     - Deterministic 2-Warp Split-K CTA (1 CTA = 2 tiles x 2 warps, grid = n_tiles/2,
//       fills 68-SM waves on 12288x2048 & 8192x2048 at M=4..5, zero extra syncs!)
//     - Deterministic 16-Warp Full-X Split-K CTA (blk=512 = 16 warps/SM, 1 SB/warp,
//       for 2048x4096 Q5_K/Q4_K at M=1..6!)
// ============================================================================
template<int TY, int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_dp4a_smem64_lowreg_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int MAX_QB = 64;
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int rt      = int(blockIdx.x) * 4 + warp_id;
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[MAX_QB][NCOLS][2];
    __shared__ float sx_d8[MAX_QB][NCOLS];
    __shared__ int   sx_s16[MAX_QB * 2][NCOLS];

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 128, sx_qs, sx_d8, sx_s16);
    __syncthreads();
    if (row >= n_out) return;

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const auto* tile_base = tiles + size_t(rt) * n_sb;
    for (int sb = 0; sb < n_sb; ++sb) {
        eval_superblock_dp4a<TY, NCOLS, MAX_QB, true>(tile_base + sb, lane, sb * 8, sx_qs, sx_d8, sx_s16, acc);
    }
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) y[size_t(m) * n_out + row] = acc[m];
}

template<int TY, int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_dp4a_splitk2w_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int MAX_QB = 64;
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int sub_t   = warp_id >> 1;
    const int sub_w   = warp_id & 1;
    const int rt      = int(blockIdx.x) * 2 + sub_t;
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[MAX_QB][NCOLS][2];
    __shared__ float sx_d8[MAX_QB][NCOLS];
    __shared__ int   sx_s16[MAX_QB * 2][NCOLS];
    __shared__ float partial[2][NCOLS][32];

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 128, sx_qs, sx_d8, sx_s16);
    __syncthreads();

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    if (row < n_out) {
        const auto* tile_base = tiles + size_t(rt) * n_sb;
        for (int sb = sub_w; sb < n_sb; sb += 2) {
            eval_superblock_dp4a<TY, NCOLS, MAX_QB, (NCOLS >= 6)>(tile_base + sb, lane, sb * 8, sx_qs, sx_d8, sx_s16, acc);
        }
        if (sub_w == 1) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) partial[sub_t][m][lane] = acc[m];
        }
    }
    __syncthreads();
    if (sub_w == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) y[size_t(m) * n_out + row] = acc[m] + partial[sub_t][m][lane];
    }
}

template<int TY, int NCOLS>
__launch_bounds__(512, 1)
__global__ void dense_soa_dp4a_splitk16w_fullx_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int WARPS  = 16;
    constexpr int MAX_QB = 128; // up to K = 4096 (n_sb <= 16)
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int rt      = int(blockIdx.x);
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ union {
        struct {
            int4  sx_qs[MAX_QB][NCOLS][2];
            float sx_d8[MAX_QB][NCOLS];
            int   sx_s16[MAX_QB * 2][NCOLS];
        } c;
        float partial[WARPS - 1][NCOLS][32];
    } sm;

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 512, sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16);
    __syncthreads();

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    if (row < n_out) {
        const auto* tile_base = tiles + size_t(rt) * n_sb;
        for (int sb = warp_id; sb < n_sb; sb += WARPS) {
            eval_superblock_dp4a<TY, NCOLS, MAX_QB, false>(tile_base + sb, lane, sb * 8, sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16, acc);
        }
    }
    __syncthreads();
    if (warp_id > 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) sm.partial[warp_id - 1][m][lane] = acc[m];
    }
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) v += sm.partial[w][m][lane];
            y[size_t(m) * n_out + row] = v;
        }
    }
}

// ============================================================================
// 6. DECODE KERNEL FAMILY D: Persistent SMEM64 Turing IMMA.8816 for Q6_K (M=3..8)
//    Proven 491.5 GB/s (848.8 us) on 248,320 x 2048 LM Head, REG=86, STACK=0!
// ============================================================================
__device__ __forceinline__ void imma_m8n8k16_s8(int& d0, int& d1, int a, int b, int c0, int c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a), "r"(b), "r"(c0), "r"(c1)
    );
#else
    (void) a; (void) b; d0 = c0; d1 = c1;
#endif
}

template<int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_q6k_imma8816_persist_kernel(
    const Q6KSoATile32* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int WARPS = 4;
    constexpr int MAX_SB = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;
    const int n_tiles = (n_out + 31) >> 5;

    __shared__ int    sb_b[MAX_SB * 16][32];
    __shared__ float  sb_d8[MAX_SB * 8][8];
    __shared__ int    sb_s16[MAX_SB * 16][8];
    __shared__ int    sw_a[WARPS][32][5];
    __shared__ int8_t sw_sc[WARPS][32][16];
    __shared__ float  sw_dw[WARPS][32];

    const int total_q8 = 8 * n_q8;
    for (int idx = threadIdx.x; idx < total_q8; idx += WARPS * 32) {
        const int col = idx / n_q8;
        const int qb  = idx % n_q8;
        if (col < NCOLS) {
            const Q81Block* xb = x + size_t(col) * n_q8 + qb;
            const int* qp = reinterpret_cast<const int*>(xb->qs);
            const int q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            const int q4 = qp[4], q5 = qp[5], q6 = qp[6], q7 = qp[7];
            sb_b[qb * 2 + 0][col * 4 + 0] = q0; sb_b[qb * 2 + 0][col * 4 + 1] = q1;
            sb_b[qb * 2 + 0][col * 4 + 2] = q2; sb_b[qb * 2 + 0][col * 4 + 3] = q3;
            sb_b[qb * 2 + 1][col * 4 + 0] = q4; sb_b[qb * 2 + 1][col * 4 + 1] = q5;
            sb_b[qb * 2 + 1][col * 4 + 2] = q6; sb_b[qb * 2 + 1][col * 4 + 3] = q7;
            sb_d8[qb][col] = __low2float(xb->ds);
            int s0 = 0, s1 = 0;
            s0 = STRATA_DP4A(0x01010101, q0, s0); s0 = STRATA_DP4A(0x01010101, q1, s0);
            s0 = STRATA_DP4A(0x01010101, q2, s0); s0 = STRATA_DP4A(0x01010101, q3, s0);
            s1 = STRATA_DP4A(0x01010101, q4, s1); s1 = STRATA_DP4A(0x01010101, q5, s1);
            s1 = STRATA_DP4A(0x01010101, q6, s1); s1 = STRATA_DP4A(0x01010101, q7, s1);
            sb_s16[qb * 2 + 0][col] = -32 * s0;
            sb_s16[qb * 2 + 1][col] = -32 * s1;
        } else {
            sb_b[qb * 2 + 0][col * 4 + 0] = 0; sb_b[qb * 2 + 0][col * 4 + 1] = 0;
            sb_b[qb * 2 + 0][col * 4 + 2] = 0; sb_b[qb * 2 + 0][col * 4 + 3] = 0;
            sb_b[qb * 2 + 1][col * 4 + 0] = 0; sb_b[qb * 2 + 1][col * 4 + 1] = 0;
            sb_b[qb * 2 + 1][col * 4 + 2] = 0; sb_b[qb * 2 + 1][col * 4 + 3] = 0;
            sb_d8[qb][col] = 0.0f;
            sb_s16[qb * 2 + 0][col] = 0;
            sb_s16[qb * 2 + 1][col] = 0;
        }
    }
    __syncthreads();

    const int r_in8 = lane >> 2;
    const int k4    = lane & 3;
    const int col0  = (lane & 3) * 2;
    const int col1  = col0 + 1;
    const int total_warps = int(gridDim.x) * WARPS;

    for (int rt = int(blockIdx.x) * WARPS + warp_id; rt < n_tiles; rt += total_warps) {
        const int row0 = rt * 32;
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        const Q6KSoATile32* tile_base = tiles + size_t(rt) * n_sb;

        for (int sb = 0; sb < n_sb; ++sb) {
            const Q6KSoATile32* T = tile_base + sb;
            *reinterpret_cast<uint4*>(sw_sc[warp_id][lane]) = __ldcs(&T->sc[lane]);
            const uint16_t db = __ldcs(&T->d[lane]);
            sw_dw[warp_id][lane] = __half2float(*reinterpret_cast<const half*>(&db));
            __syncwarp();

            float sb0[4] = {0.f, 0.f, 0.f, 0.f};
            float sb1[4] = {0.f, 0.f, 0.f, 0.f};
            uint4 ql_cur = __ldcs(&T->ql[0][lane]);
            uint2 qh_cur = __ldcs(&T->qh[0][lane]);

#pragma unroll 1
            for (int kc = 0; kc < 8; ++kc) {
                uint4 ql_nxt;
                uint2 qh_nxt;
                if (kc + 1 < 8) {
                    ql_nxt = __ldcs(&T->ql[kc + 1][lane]);
                    qh_nxt = __ldcs(&T->qh[kc + 1][lane]);
                }
                const int qb = sb * 8 + kc;
                const float d8_c0 = sb_d8[qb][col0];
                const float d8_c1 = sb_d8[qb][col1];
                const int s16_lo_c0 = sb_s16[qb * 2 + 0][col0];
                const int s16_lo_c1 = sb_s16[qb * 2 + 0][col1];
                const int s16_hi_c0 = sb_s16[qb * 2 + 1][col0];
                const int s16_hi_c1 = sb_s16[qb * 2 + 1][col1];
                const int b_lo = sb_b[qb * 2 + 0][lane];
                const int b_hi = sb_b[qb * 2 + 1][lane];

                const uint32_t u0 = ql_cur.x, u1 = ql_cur.y, u2 = ql_cur.z, u3 = ql_cur.w;
                const uint32_t h0 = qh_cur.x, h1 = qh_cur.y;

                sw_a[warp_id][lane][0] = int((u0 & 0x0f0f0f0fu) | ((h0 << 4) & 0x30303030u));
                sw_a[warp_id][lane][1] = int(((u0 >> 4) & 0x0f0f0f0fu) | ((h0 << 2) & 0x30303030u));
                sw_a[warp_id][lane][2] = int((u1 & 0x0f0f0f0fu) | (h0 & 0x30303030u));
                sw_a[warp_id][lane][3] = int(((u1 >> 4) & 0x0f0f0f0fu) | ((h0 >> 2) & 0x30303030u));
                __syncwarp();

                int dot_lo0[4], dot_lo1[4];
#pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int a = sw_a[warp_id][rg * 8 + r_in8][k4];
                    imma_m8n8k16_s8(dot_lo0[rg], dot_lo1[rg], a, b_lo, s16_lo_c0, s16_lo_c1);
                }
                __syncwarp();

                sw_a[warp_id][lane][0] = int((u2 & 0x0f0f0f0fu) | ((h1 << 4) & 0x30303030u));
                sw_a[warp_id][lane][1] = int(((u2 >> 4) & 0x0f0f0f0fu) | ((h1 << 2) & 0x30303030u));
                sw_a[warp_id][lane][2] = int((u3 & 0x0f0f0f0fu) | (h1 & 0x30303030u));
                sw_a[warp_id][lane][3] = int(((u3 >> 4) & 0x0f0f0f0fu) | ((h1 >> 2) & 0x30303030u));
                __syncwarp();

#pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int a = sw_a[warp_id][rg * 8 + r_in8][k4];
                    int dot_hi0, dot_hi1;
                    imma_m8n8k16_s8(dot_hi0, dot_hi1, a, b_hi, s16_hi_c0, s16_hi_c1);
                    const int sc0 = int(sw_sc[warp_id][rg * 8 + r_in8][kc * 2 + 0]);
                    const int sc1 = int(sw_sc[warp_id][rg * 8 + r_in8][kc * 2 + 1]);
                    sb0[rg] += d8_c0 * __int2float_rn(dot_lo0[rg] * sc0 + dot_hi0 * sc1);
                    sb1[rg] += d8_c1 * __int2float_rn(dot_lo1[rg] * sc0 + dot_hi1 * sc1);
                }
                __syncwarp();

                if (kc + 1 < 8) { ql_cur = ql_nxt; qh_cur = qh_nxt; }
            }
#pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const float dw = sw_dw[warp_id][rg * 8 + r_in8];
                acc0[rg] += dw * sb0[rg];
                acc1[rg] += dw * sb1[rg];
            }
            __syncwarp();
        }
#pragma unroll
        for (int rg = 0; rg < 4; ++rg) {
            const int r = row0 + rg * 8 + r_in8;
            if (r < n_out) {
                if (col0 < NCOLS) y[size_t(col0) * n_out + r] = acc0[rg];
                if (col1 < NCOLS) y[size_t(col1) * n_out + r] = acc1[rg];
            }
        }
    }
}

// ============================================================================
// 7. FALLBACK FP16 DEQUANT FROM TILE32 SoA (for BLAS fallback if ever invoked)
// ============================================================================
__device__ __forceinline__ uint4 pack8_f32_to_u4(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7) {
    const __half2 h0 = __float22half2_rn(make_float2(f0, f1));
    const __half2 h1 = __float22half2_rn(make_float2(f2, f3));
    const __half2 h2 = __float22half2_rn(make_float2(f4, f5));
    const __half2 h3 = __float22half2_rn(make_float2(f6, f7));
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3));
}

template<int TY>
__global__ void __launch_bounds__(256) dense_soa32_dequant_f16_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    int n_in, int n_out, uint16_t* __restrict__ dst_f16) {
    const int n_sb = n_in >> 8;
    const size_t total_blks = size_t(n_out) * size_t(n_sb) * 8u;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blks) return;

    // Coalesce across lane=0..31 within each Tile32 (32 consecutive uint4 loads = 512 B) + 128-bit uint4 stores (64 B/thread).
    const int lane   = int(idx & 31u);
    const size_t tkc = idx >> 5;
    const int kc     = int(tkc & 7u);
    const size_t tsb = tkc >> 3;
    const int sb     = int(tsb % size_t(n_sb));
    const int rt     = int(tsb / size_t(n_sb));
    const int row    = (rt << 5) + lane;

    const auto& T = tiles[size_t(rt) * n_sb + sb];
    uint4* const out4 = reinterpret_cast<uint4*>(
        reinterpret_cast<half*>(dst_f16) + size_t(row) * size_t(n_in) + size_t(sb) * 256u + size_t(kc) * 32u);

    if constexpr (TY == 14) {
        const uint4 sc_vec = __ldg(&T.sc[lane]);
        const uint32_t scw = (kc < 2) ? sc_vec.x : ((kc < 4) ? sc_vec.y : ((kc < 6) ? sc_vec.z : sc_vec.w));
        const int sh = (kc & 1) ? 16 : 0;
        const uint16_t d_bits = __ldg(&T.d[lane]);
        const float d = __half2float(*reinterpret_cast<const half*>(&d_bits));
        const float s0 = d * float(int8_t((scw >> (sh + 0)) & 0xFFu));
        const float s1 = d * float(int8_t((scw >> (sh + 8)) & 0xFFu));
        const uint4 ql = __ldg(&T.ql[kc][lane]);
        const uint2 qh = __ldg(&T.qh[kc][lane]);
        const uint32_t u[4] = { ql.x, ql.y, ql.z, ql.w };
        const uint32_t h[2] = { qh.x, qh.y };
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t uw  = u[p];
            const uint32_t hw  = h[p >> 1];
            const int hsh      = 4 * (p & 1);
            const uint32_t qv0 = (uw & 0x0f0f0f0fu) | (((hw >> hsh) & 0x03030303u) << 4);
            const uint32_t qv1 = ((uw >> 4) & 0x0f0f0f0fu) | (((hw >> (hsh + 2)) & 0x03030303u) << 4);
            const float sf     = (p < 2) ? s0 : s1;
            out4[p] = pack8_f32_to_u4(
                sf * float(int((qv0 >>  0) & 0xFFu) - 32), sf * float(int((qv0 >>  8) & 0xFFu) - 32),
                sf * float(int((qv0 >> 16) & 0xFFu) - 32), sf * float(int((qv0 >> 24) & 0xFFu) - 32),
                sf * float(int((qv1 >>  0) & 0xFFu) - 32), sf * float(int((qv1 >>  8) & 0xFFu) - 32),
                sf * float(int((qv1 >> 16) & 0xFFu) - 32), sf * float(int((qv1 >> 24) & 0xFFu) - 32));
        }
    } else if constexpr (TY == 13 || TY == 12) {
        const uint4 dm_sc = __ldg(&T.dm_sc[lane]);
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_sc.x));
        int sc = 0, mn = 0;
        k4_scale_min(dm_sc, kc, sc, mn);
        const float sf = dmf.x * float(sc);
        const float mf = dmf.y * float(mn);
        const uint4 qs = __ldg(&T.qs[kc][lane]);
        const uint32_t u[4] = { qs.x, qs.y, qs.z, qs.w };
        uint32_t qh_w = 0;
        if constexpr (TY == 13) qh_w = __ldg(&T.qh[kc][lane]);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t uw = u[p];
            uint32_t qv0 = uw & 0x0f0f0f0fu;
            uint32_t qv1 = (uw >> 4) & 0x0f0f0f0fu;
            if constexpr (TY == 13) {
                qv0 |= (((qh_w >> (2 * p))     & 0x01010101u) << 4);
                qv1 |= (((qh_w >> (2 * p + 1)) & 0x01010101u) << 4);
            }
            out4[p] = pack8_f32_to_u4(
                fmaf(sf, float((qv0 >>  0) & 0xFFu), -mf), fmaf(sf, float((qv0 >>  8) & 0xFFu), -mf),
                fmaf(sf, float((qv0 >> 16) & 0xFFu), -mf), fmaf(sf, float((qv0 >> 24) & 0xFFu), -mf),
                fmaf(sf, float((qv1 >>  0) & 0xFFu), -mf), fmaf(sf, float((qv1 >>  8) & 0xFFu), -mf),
                fmaf(sf, float((qv1 >> 16) & 0xFFu), -mf), fmaf(sf, float((qv1 >> 24) & 0xFFu), -mf));
        }
    } else {
        const uint2 d_sc = __ldg(&T.d_sc[lane]);
        const uint16_t d_bits = uint16_t(d_sc.x & 0xFFFFu);
        const float dw = __half2float(*reinterpret_cast<const half*>(&d_bits));
        const uint32_t sc_h = d_sc.x >> 16;
        const uint32_t sc_l = d_sc.y;
        const int ls = int(((sc_l >> (4 * (kc & 1) + 8 * (kc >> 1))) & 15u) | (((sc_h >> (2 * kc)) & 3u) << 4)) - 32;
        const float sf = dw * float(ls);
        const uint4 qs = __ldg(&T.qs[kc][lane]);
        uint32_t qv[8];
        iq4nl_table16(qs.x, qv[0], qv[4]);
        iq4nl_table16(qs.y, qv[1], qv[5]);
        iq4nl_table16(qs.z, qv[2], qv[6]);
        iq4nl_table16(qs.w, qv[3], qv[7]);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t qv0 = qv[2 * p];
            const uint32_t qv1 = qv[2 * p + 1];
            out4[p] = pack8_f32_to_u4(
                sf * float(int8_t((qv0 >>  0) & 0xFFu)), sf * float(int8_t((qv0 >>  8) & 0xFFu)),
                sf * float(int8_t((qv0 >> 16) & 0xFFu)), sf * float(int8_t((qv0 >> 24) & 0xFFu)),
                sf * float(int8_t((qv1 >>  0) & 0xFFu)), sf * float(int8_t((qv1 >>  8) & 0xFFu)),
                sf * float(int8_t((qv1 >> 16) & 0xFFu)), sf * float(int8_t((qv1 >> 24) & 0xFFu)));
        }
    }
}

// ============================================================================
// 8. LAUNCH DISPATCHERS (carveout=100 cached once per kernel)
// ============================================================================

static bool dense_v05_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DENSE_V05");
        if (v && v[0] != '\0') return std::atoi(v) != 0;
        return true;
    }();
    return on;
}

template<int TY, int NCOLS>
void launch_dense_soa_typed_m(const void* w_soa, const Q81Block* x, float* y,
                              int n_in, int n_out, cudaStream_t st) {
    using TileT = typename SoaTileOf<TY>::Type;
    const auto* tiles = static_cast<const TileT*>(w_soa);
    const int n_sb = n_in >> 8;
    const int n_tiles = n_out >> 5;
    const bool v05 = dense_v05_enabled();

    // Small-n_out / large-K (e.g. ssm_out/attn_output 2048x4096): deterministic 8-warp Split-K CTA
    if (n_tiles < 128 && n_sb >= 8) {
        if constexpr (TY == 12 && NCOLS <= 3) {
            if (v05 && n_tiles >= 32 && n_sb <= 16) {
                static bool init_sk16 = false;
                if (!init_sk16) {
                    (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk16w_fullx_kernel<TY, NCOLS>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    init_sk16 = true;
                }
                dense_soa_dp4a_splitk16w_fullx_kernel<TY, NCOLS><<<unsigned(n_tiles), 512, 0, st>>>(tiles, x, y, n_in, n_out);
                return;
            }
        }
        static bool init_sk = false;
        if (!init_sk) {
            (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk8w_kernel<TY, NCOLS>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            init_sk = true;
        }
        dense_soa_dp4a_splitk8w_kernel<TY, NCOLS><<<unsigned(n_tiles), 256, 0, st>>>(tiles, x, y, n_in, n_out);
        return;
    }

    // Large-n_out Q6_K M=3..8 (e.g. LM Head): Persistent IMMA.8816 hits ~491.5 GB/s across all M=3..8!
    if constexpr (TY == 14 && NCOLS >= 3) {
        static const bool imma_allm = [] {
            const char* v = std::getenv("STRATA_Q6K_IMMA_ALLM");
            if (v && v[0] != '\0') return std::atoi(v) != 0;
            return true;
        }();
        if (n_sb <= 8 && n_tiles >= 1024 && (NCOLS == 4 || imma_allm)) {
            static int persist_ctas = 0;
            if (persist_ctas == 0) {
                int sms = 68;
                int dev = 0;
                if (cudaGetDevice(&dev) == cudaSuccess)
                    (void) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
                (void) cudaFuncSetAttribute(dense_soa_q6k_imma8816_persist_kernel<NCOLS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                persist_ctas = sms * 2;
            }
            const unsigned grid = unsigned(std::min(persist_ctas, (n_tiles + 3) / 4));
            dense_soa_q6k_imma8816_persist_kernel<NCOLS><<<grid, 128, 0, st>>>(tiles, x, y, n_in, n_out);
            return;
        }
    }

    // Shale v0.5 D1: 2-Warp Split-K CTA (grid = n_tiles/2 = 192 for 12288x2048) fills 68-SM waves
    // cleanly at M=3..7 for all types (-2.5% to -14.1%), plus M=8 for IQ4_XS (-5.1%).
    if constexpr ((NCOLS >= 3 && NCOLS <= 7) || (TY == 23 && NCOLS == 8)) {
        if (v05 && n_sb >= 4 && n_sb <= 8 && (n_tiles & 1) == 0 && n_tiles > 256 && n_tiles <= 384) {
            static bool init_sk2 = false;
            if (!init_sk2) {
                (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk2w_kernel<TY, NCOLS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                init_sk2 = true;
            }
            dense_soa_dp4a_splitk2w_kernel<TY, NCOLS><<<unsigned(n_tiles >> 1), 128, 0, st>>>(tiles, x, y, n_in, n_out);
            return;
        }
    }

    // Medium-n_out / full-K (e.g. 8192x2048 at M=1..7, 12288x2048 at M=1..2): 4-warp Split-K eliminates
    // 68-SM under-occupancy / wave tail.
    if (n_sb >= 4 && n_sb <= 8 &&
        ((n_tiles >= 128 && n_tiles <= 256 && NCOLS <= 7) || (n_tiles > 256 && n_tiles <= 384 && NCOLS <= 2))) {
        static const bool splitk4_on = [] {
            const char* v = std::getenv("STRATA_DENSE_SPLITK4");
            if (v && v[0] != '\0') return std::atoi(v) != 0;
            return true;
        }();
        if (splitk4_on) {
            static bool init_sk4 = false;
            if (!init_sk4) {
                (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk4w_kernel<TY, NCOLS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                init_sk4 = true;
            }
            dense_soa_dp4a_splitk4w_kernel<TY, NCOLS><<<unsigned(n_tiles), 128, 0, st>>>(tiles, x, y, n_in, n_out);
            return;
        }
    }

    // Full-K SMEM64 SoA-DP4A (n_sb <= 8, zero inner syncs!)
    if (n_sb <= 8) {
        static bool init_s64 = false;
        if (!init_s64) {
            (void) cudaFuncSetAttribute(dense_soa_dp4a_smem64_kernel<TY, NCOLS>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            init_s64 = true;
        }
        const unsigned grid = unsigned((n_tiles + 3) / 4);
        dense_soa_dp4a_smem64_kernel<TY, NCOLS><<<grid, 128, 0, st>>>(tiles, x, y, n_in, n_out);
        return;
    }

    // Generic arbitrary K > 2048: staged 1-sb SoA-DP4A
    const unsigned grid = unsigned((n_tiles + 3) / 4);
    dense_soa_dp4a_staged_kernel<TY, NCOLS><<<grid, 128, 0, st>>>(tiles, x, y, n_in, n_out);
}

template<int TY>
void launch_dense_soa_typed(const void* w_soa, const Q81Block* x, float* y,
                            int n_in, int n_out, int ncols, cudaStream_t st) {
    switch (ncols) {
        case 1: launch_dense_soa_typed_m<TY, 1>(w_soa, x, y, n_in, n_out, st); break;
        case 2: launch_dense_soa_typed_m<TY, 2>(w_soa, x, y, n_in, n_out, st); break;
        case 3: launch_dense_soa_typed_m<TY, 3>(w_soa, x, y, n_in, n_out, st); break;
        case 4: launch_dense_soa_typed_m<TY, 4>(w_soa, x, y, n_in, n_out, st); break;
        case 5: launch_dense_soa_typed_m<TY, 5>(w_soa, x, y, n_in, n_out, st); break;
        case 6: launch_dense_soa_typed_m<TY, 6>(w_soa, x, y, n_in, n_out, st); break;
        case 7: launch_dense_soa_typed_m<TY, 7>(w_soa, x, y, n_in, n_out, st); break;
        case 8: launch_dense_soa_typed_m<TY, 8>(w_soa, x, y, n_in, n_out, st); break;
        default: break;
    }
}

}  // namespace

bool dense_soa_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DENSE_SOA");
        if (v && v[0] != '\0') return std::atoi(v) != 0;
        int dev = 0, maj = 0, mnr = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            return maj > 7 || (maj == 7 && mnr >= 5);
        }
        return false;
    }();
    return on;
}

bool dense_soa32_repack_inplace(int ty, void* d_weights, int n_in, int n_out,
                                void* d_scratch, size_t scratch_bytes, void* stream) {
    if (!dense_soa32_dims_supported(ty, n_in, n_out) || !d_weights || !d_scratch) return false;
    const size_t blk_b = dense_soa32_block_bytes(ty);
    const int n_sb = n_in >> 8;
    const size_t tile_bytes = 32u * size_t(n_sb) * blk_b;
    if (scratch_bytes < tile_bytes) return false;

    const int n_tiles = n_out >> 5;
    const int chunk_tiles = int(std::min<size_t>(size_t(n_tiles), scratch_bytes / tile_bytes));
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(d_weights);

    for (int t0 = 0; t0 < n_tiles; t0 += chunk_tiles) {
        const int nt = std::min(chunk_tiles, n_tiles - t0);
        const size_t off = size_t(t0) * tile_bytes;
        const size_t len = size_t(nt) * tile_bytes;
        const dim3 grid{static_cast<unsigned>(nt), static_cast<unsigned>(n_sb), 1u};
        switch (ty) {
            case 14:
                repack_q6k_to_soa32_kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const Q6KBlock*>(base + off),
                    reinterpret_cast<Q6KSoATile32*>(d_scratch), n_sb);
                break;
            case 13:
                repack_q5k_to_soa32_kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const Q5KBlock*>(base + off),
                    reinterpret_cast<Q5KSoATile32*>(d_scratch), n_sb);
                break;
            case 12:
                repack_q4k_to_soa32_kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const Q4KBlock*>(base + off),
                    reinterpret_cast<Q4KSoATile32*>(d_scratch), n_sb);
                break;
            case 23:
                repack_iq4xs_to_soa32_kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const IQ4XSBlock*>(base + off),
                    reinterpret_cast<IQ4XSSoATile32*>(d_scratch), n_sb);
                break;
            default:
                return false;
        }
        if (cudaMemcpyAsync(base + off, d_scratch, len, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool dense_soa32_mmvq(int ty, const void* w_soa, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    if (!dense_soa32_dims_supported(ty, n_in, n_out) || ncols < 1 || ncols > 8 || !w_soa || !x_q8_1 || !y)
        return false;
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (ty) {
        case 14: launch_dense_soa_typed<14>(w_soa, x, y, n_in, n_out, ncols, st); return true;
        case 13: launch_dense_soa_typed<13>(w_soa, x, y, n_in, n_out, ncols, st); return true;
        case 12: launch_dense_soa_typed<12>(w_soa, x, y, n_in, n_out, ncols, st); return true;
        case 23: launch_dense_soa_typed<23>(w_soa, x, y, n_in, n_out, ncols, st); return true;
        default: return false;
    }
}

bool dense_soa32_dequant_f16(int ty, const void* w_soa, int n_in, int n_out,
                             uint16_t* dst_f16, void* stream) {
    if (!dense_soa32_dims_supported(ty, n_in, n_out) || !w_soa || !dst_f16) return false;
    const int n_sb = n_in >> 8;
    const size_t total_blks = size_t(n_out) * size_t(n_sb) * 8u;
    const unsigned grid = unsigned((total_blks + 255u) / 256u);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (ty) {
        case 14:
            dense_soa32_dequant_f16_kernel<14><<<grid, 256, 0, st>>>(
                static_cast<const Q6KSoATile32*>(w_soa), n_in, n_out, dst_f16);
            return true;
        case 13:
            dense_soa32_dequant_f16_kernel<13><<<grid, 256, 0, st>>>(
                static_cast<const Q5KSoATile32*>(w_soa), n_in, n_out, dst_f16);
            return true;
        case 12:
            dense_soa32_dequant_f16_kernel<12><<<grid, 256, 0, st>>>(
                static_cast<const Q4KSoATile32*>(w_soa), n_in, n_out, dst_f16);
            return true;
        case 23:
            dense_soa32_dequant_f16_kernel<23><<<grid, 256, 0, st>>>(
                static_cast<const IQ4XSSoATile32*>(w_soa), n_in, n_out, dst_f16);
            return true;
        default:
            return false;
    }
}

// ============================================================================
// 9. ARCH 5C: UNIVERSAL 0 B-PADDING DUAL-PLANE SoA FOR Q8_0 (ty == 8)
//    Plane 0: int8_t qs[n_out][n_in]  (256B aligned per row, LDG.E.EF.128)
//    Plane 1: uint16_t d[n_out][n_in/32] (16B aligned per row)
// ============================================================================
namespace {

struct Q80BlockAoS {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(Q80BlockAoS) == 34, "Q80BlockAoS must be 34 B");

__global__ void __launch_bounds__(32) repack_q8_0_to_dualplane_kernel(
    const Q80BlockAoS* __restrict__ src,
    int8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_d,
    int n_in) {
    const int row  = int(blockIdx.x);
    const int sb   = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int n_q8 = n_in >> 5;
    const Q80BlockAoS* sbase = src + size_t(row) * size_t(n_q8) + size_t(sb) * 8u;
    int8_t* qrow = dst_qs + size_t(row) * size_t(n_in) + size_t(sb) * 256u;
    uint16_t* drow = dst_d + size_t(row) * size_t(n_q8) + size_t(sb) * 8u;
#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
        const Q80BlockAoS& blk = sbase[b];
        qrow[b * 32 + lane] = blk.qs[lane];
        if (lane == 0) drow[b] = blk.d;
    }
}

// Zero-SMEM, Zero-Barrier L1-Broadcast Dual-Plane Q8_0 MMVQ (8 rows/CTA, 16 lanes/row, LDG.E.EF.128).
// On sm_75 (64 KiB L1 with carveout=0), x_q8_1 (<= 18 KiB at K=4096, M=4) stays 100% resident in L1 while
// all 8 CTAs/SM (32 warps/SM) stream weights unsynchronized with zero __syncthreads() barrier stalls!
template<int NCOLS, bool PAIR>
__launch_bounds__(128, 4)
__global__ void dense_q8_soa_dp4a_l1_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int tiles1) {
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int hw      = lane >> 4;
    const int sub     = lane & 15;
    const int kb_in   = sub >> 1;
    const int hblk    = sub & 1;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= tiles1);
    const uint8_t* w = is_second ? w2 : w1;
    float* y         = is_second ? y2 : y1;
    const int n_out  = is_second ? n_out2 : n_out1;
    const int bx     = is_second ? (int(blockIdx.x) - tiles1) : int(blockIdx.x);
    const int row    = bx * 8 + warp_id * 2 + hw;
    if (row >= n_out) return;

    const uint4* qs_row4  = reinterpret_cast<const uint4*>(w + size_t(row) * size_t(n_in));
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w + size_t(n_out) * size_t(n_in)) + size_t(row) * size_t(n_q8);

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    for (int sb = 0; sb < n_sb; ++sb) {
        const uint4 wv = __ldcs(qs_row4 + sb * 16 + sub);
        const uint16_t db = __ldcs(d_row + sb * 8 + kb_in);
        const float dw = __half2float(*reinterpret_cast<const half*>(&db));
        const int qb = sb * 8 + kb_in;
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            const Q81Block* xb = x + size_t(m) * n_q8 + qb;
            const int* qp = reinterpret_cast<const int*>(xb->qs) + hblk * 4;
            const int x0 = __ldg(qp + 0);
            const int x1 = __ldg(qp + 1);
            const int x2 = __ldg(qp + 2);
            const int x3 = __ldg(qp + 3);
            const float dx = __low2float(__ldg(&xb->ds));
            int dp = 0;
            dp = STRATA_DP4A(int(wv.x), x0, dp);
            dp = STRATA_DP4A(int(wv.y), x1, dp);
            dp = STRATA_DP4A(int(wv.z), x2, dp);
            dp = STRATA_DP4A(int(wv.w), x3, dp);
            acc[m] = fmaf(dw * dx, __int2float_rn(dp), acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < NCOLS; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 16);
        if (sub == 0) y[size_t(m) * size_t(n_out) + row] = v;
    }
}

// Shale v0.5 D1-B: Zero-SMEM L1 Direct IMMA.8816 for Dual-Plane Q8_0 SoA at M=7..8 (+15.5%..+15.7%).
template<int NCOLS, bool PAIR, int W_PER_BLK>
__launch_bounds__(W_PER_BLK * 32, 4)
__global__ void dense_q8_soa_imma_l1_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const Q81Block* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int tiles1) {
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int r_in8   = lane >> 2;
    const int k4      = lane & 3;
    const int col0    = k4 * 2;
    const int col1    = col0 + 1;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= tiles1);
    const uint8_t* w = is_second ? w2 : w1;
    float* y         = is_second ? y2 : y1;
    const int n_out  = is_second ? n_out2 : n_out1;
    const int bx     = is_second ? (int(blockIdx.x) - tiles1) : int(blockIdx.x);
    const int row0   = (bx * W_PER_BLK + warp_id) * 8;
    const int row    = row0 + r_in8;
    if (row0 >= n_out) return;
    const int row_safe = (row < n_out) ? row : (n_out - 1);

    const int* qs_row = reinterpret_cast<const int*>(w + size_t(row_safe) * size_t(n_in));
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w + size_t(n_out) * size_t(n_in)) + size_t(row_safe) * size_t(n_q8);

    const int b_col = r_in8;
    const bool b_valid = (b_col < NCOLS);
    const Q81Block* xb_base = b_valid ? (x + size_t(b_col) * n_q8) : x;

    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
    for (int qb = 0; qb < n_q8; ++qb) {
        const int a_lo = __ldcs(qs_row + qb * 8 + k4);
        const int a_hi = __ldcs(qs_row + qb * 8 + 4 + k4);
        const uint16_t db = __ldcs(d_row + qb);
        const float dw = __half2float(*reinterpret_cast<const half*>(&db));
        int b_lo = 0, b_hi = 0;
        float dx_b = 0.0f;
        if (b_valid) {
            const Q81Block* xb = xb_base + qb;
            const int* qp = reinterpret_cast<const int*>(xb->qs);
            b_lo = __ldg(qp + k4);
            b_hi = __ldg(qp + 4 + k4);
            dx_b = __low2float(__ldg(&xb->ds));
        }
        const float dx0 = __shfl_sync(0xffffffffu, dx_b, col0 * 4);
        const float dx1 = __shfl_sync(0xffffffffu, dx_b, col1 * 4);
        int d0 = 0, d1 = 0;
        imma_m8n8k16_s8(d0, d1, a_lo, b_lo, 0, 0);
        imma_m8n8k16_s8(d0, d1, a_hi, b_hi, d0, d1);
        acc0 = fmaf(dw * dx0, __int2float_rn(d0), acc0);
        acc1 = fmaf(dw * dx1, __int2float_rn(d1), acc1);
    }
    if (row < n_out) {
        if (col0 < NCOLS) y[size_t(col0) * size_t(n_out) + row] = acc0;
        if (col1 < NCOLS) y[size_t(col1) * size_t(n_out) + row] = acc1;
    }
}

template<int NCOLS, bool PAIR, int K_WARPS>
__launch_bounds__(K_WARPS * 32, 4)
__global__ void dense_q8_soa_imma_sk_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const Q81Block* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int tiles1) {
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int r_in8   = lane >> 2;
    const int k4      = lane & 3;
    const int col0    = k4 * 2;
    const int col1    = col0 + 1;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= tiles1);
    const uint8_t* w = is_second ? w2 : w1;
    float* y         = is_second ? y2 : y1;
    const int n_out  = is_second ? n_out2 : n_out1;
    const int bx     = is_second ? (int(blockIdx.x) - tiles1) : int(blockIdx.x);
    const int row0   = bx * 8;
    const int row    = row0 + r_in8;
    if (row0 >= n_out) return;
    const int row_safe = (row < n_out) ? row : (n_out - 1);

    const int* qs_row = reinterpret_cast<const int*>(w + size_t(row_safe) * size_t(n_in));
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w + size_t(n_out) * size_t(n_in)) + size_t(row_safe) * size_t(n_q8);

    const int b_col = r_in8;
    const bool b_valid = (b_col < NCOLS);
    const Q81Block* xb_base = b_valid ? (x + size_t(b_col) * n_q8) : x;

    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
    for (int qb = warp_id; qb < n_q8; qb += K_WARPS) {
        const int a_lo = __ldcs(qs_row + qb * 8 + k4);
        const int a_hi = __ldcs(qs_row + qb * 8 + 4 + k4);
        const uint16_t db = __ldcs(d_row + qb);
        const float dw = __half2float(*reinterpret_cast<const half*>(&db));
        int b_lo = 0, b_hi = 0;
        float dx_b = 0.0f;
        if (b_valid) {
            const Q81Block* xb = xb_base + qb;
            const int* qp = reinterpret_cast<const int*>(xb->qs);
            b_lo = __ldg(qp + k4);
            b_hi = __ldg(qp + 4 + k4);
            dx_b = __low2float(__ldg(&xb->ds));
        }
        const float dx0 = __shfl_sync(0xffffffffu, dx_b, col0 * 4);
        const float dx1 = __shfl_sync(0xffffffffu, dx_b, col1 * 4);
        int d0 = 0, d1 = 0;
        imma_m8n8k16_s8(d0, d1, a_lo, b_lo, 0, 0);
        imma_m8n8k16_s8(d0, d1, a_hi, b_hi, d0, d1);
        acc0 = fmaf(dw * dx0, __int2float_rn(d0), acc0);
        acc1 = fmaf(dw * dx1, __int2float_rn(d1), acc1);
    }
    __shared__ float s_part[K_WARPS][8][8];
    if (col0 < NCOLS) s_part[warp_id][r_in8][col0] = acc0;
    if (col1 < NCOLS) s_part[warp_id][r_in8][col1] = acc1;
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
        if (col0 < NCOLS) {
            float v = acc0;
#pragma unroll
            for (int w = 1; w < K_WARPS; ++w) v += s_part[w][r_in8][col0];
            y[size_t(col0) * size_t(n_out) + row] = v;
        }
        if (col1 < NCOLS) {
            float v = acc1;
#pragma unroll
            for (int w = 1; w < K_WARPS; ++w) v += s_part[w][r_in8][col1];
            y[size_t(col1) * size_t(n_out) + row] = v;
        }
    }
}

__global__ void __launch_bounds__(256) dense_q8_soa_dequant_f16_kernel(
    const uint8_t* __restrict__ w_soa, int n_in, int n_out, uint16_t* __restrict__ dst_f16) {
    const int n_q8 = n_in >> 5;
    const size_t total = size_t(n_out) * size_t(n_q8);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    // 128-bit coalesced LDG (2 x uint4) + 128-bit coalesced STG (4 x uint4 = 64 B/thread).
    const uint4* const qp = reinterpret_cast<const uint4*>(w_soa + idx * 32u);
    const uint4 q0 = __ldg(qp);
    const uint4 q1 = __ldg(qp + 1);
    const uint16_t db = __ldg(reinterpret_cast<const uint16_t*>(w_soa + size_t(n_out) * size_t(n_in)) + idx);
    const float dw = __half2float(*reinterpret_cast<const half*>(&db));
    uint4* const out4 = reinterpret_cast<uint4*>(reinterpret_cast<half*>(dst_f16) + idx * 32u);
    auto emit = [&](uint32_t a, uint32_t b) -> uint4 {
        return pack8_f32_to_u4(
            dw * float(int8_t((a >>  0) & 0xFFu)), dw * float(int8_t((a >>  8) & 0xFFu)),
            dw * float(int8_t((a >> 16) & 0xFFu)), dw * float(int8_t((a >> 24) & 0xFFu)),
            dw * float(int8_t((b >>  0) & 0xFFu)), dw * float(int8_t((b >>  8) & 0xFFu)),
            dw * float(int8_t((b >> 16) & 0xFFu)), dw * float(int8_t((b >> 24) & 0xFFu)));
    };
    out4[0] = emit(q0.x, q0.y);
    out4[1] = emit(q0.z, q0.w);
    out4[2] = emit(q1.x, q1.y);
    out4[3] = emit(q1.z, q1.w);
}

template<int NCOLS, bool PAIR>
void launch_q8_soa_m(const void* w1, const void* w2, const Q81Block* x,
                     float* y1, float* y2, int n_in, int n_out1, int n_out2, cudaStream_t st) {
    const int tiles1 = (n_out1 + 7) >> 3;
    const int tiles2 = PAIR ? ((n_out2 + 7) >> 3) : 0;
    const unsigned grid = unsigned(tiles1 + tiles2);
    const auto* p1 = static_cast<const uint8_t*>(w1);
    const auto* p2 = static_cast<const uint8_t*>(w2);
    // Zero-SMEM L1-broadcast kernel wins across all K (512..4096) and M=1..8: 0 barriers, 64 KiB L1, high occupancy!
    static bool init_l1 = false;
    if (!init_l1) {
        (void) cudaFuncSetAttribute(dense_q8_soa_dp4a_l1_kernel<NCOLS, PAIR>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 0);
        init_l1 = true;
    }
    dense_q8_soa_dp4a_l1_kernel<NCOLS, PAIR><<<grid, 128, 0, st>>>(
        p1, p2, x, y1, y2, n_in, n_out1, n_out2, tiles1);
}

template<bool PAIR>
void launch_q8_soa(const void* w1, const void* w2, const Q81Block* x,
                   float* y1, float* y2, int n_in, int n_out1, int n_out2, int ncols, cudaStream_t st) {
    switch (ncols) {
        case 1: launch_q8_soa_m<1, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 2: launch_q8_soa_m<2, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 3: launch_q8_soa_m<3, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 4: launch_q8_soa_m<4, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 5: launch_q8_soa_m<5, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 6: launch_q8_soa_m<6, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 7: launch_q8_soa_m<7, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 8: launch_q8_soa_m<8, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        default: break;
    }
}

}  // namespace

bool q8_dense_soa_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8_DENSE_SOA");
        if (v && v[0] != '\0') return std::atoi(v) != 0;
        int dev = 0, maj = 0, mnr = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            return maj > 7 || (maj == 7 && mnr >= 5);
        }
        return false;
    }();
    return on;
}

bool q8_dense_soa_repack_inplace(void* d_weights, int n_in, int n_out,
                                 void* d_scratch, size_t scratch_bytes, void* stream) {
    if (!q8_dense_soa_dims_supported(8, n_in, n_out) || !d_weights || !d_scratch) return false;
    const size_t qs_bytes = size_t(n_out) * size_t(n_in);
    const size_t d_bytes  = size_t(n_out) * size_t(n_in >> 5) * 2u;
    const size_t total_bytes = qs_bytes + d_bytes;
    if (total_bytes > scratch_bytes) return false;
    const int n_sb = n_in >> 8;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid{static_cast<unsigned>(n_out), static_cast<unsigned>(n_sb), 1u};
    auto* dst_qs = static_cast<int8_t*>(d_scratch);
    auto* dst_d  = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(d_scratch) + qs_bytes);
    repack_q8_0_to_dualplane_kernel<<<grid, 32, 0, st>>>(
        static_cast<const Q80BlockAoS*>(d_weights), dst_qs, dst_d, n_in);
    if (cudaMemcpyAsync(d_weights, d_scratch, total_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
        return false;
    return cudaGetLastError() == cudaSuccess;
}

bool dense_q8_soa_mmvq(const void* w_soa, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    if (!q8_dense_soa_dims_supported(8, n_in, n_out) || ncols < 1 || ncols > 8 || !w_soa || !x_q8_1 || !y)
        return false;
    launch_q8_soa<false>(w_soa, nullptr, static_cast<const Q81Block*>(x_q8_1), y, nullptr,
                         n_in, n_out, 0, ncols, static_cast<cudaStream_t>(stream));
    return true;
}

bool dense_q8_soa_mmvq_pair(const void* w1_soa, const void* w2_soa, const void* x_q8_1,
                            float* y1, float* y2, int n_in, int n_out1, int n_out2,
                            int ncols, void* stream) {
    if (!q8_dense_soa_dims_supported(8, n_in, n_out1) || !q8_dense_soa_dims_supported(8, n_in, n_out2) ||
        ncols < 1 || ncols > 8 || !w1_soa || !w2_soa || !x_q8_1 || !y1 || !y2)
        return false;
    launch_q8_soa<true>(w1_soa, w2_soa, static_cast<const Q81Block*>(x_q8_1), y1, y2,
                        n_in, n_out1, n_out2, ncols, static_cast<cudaStream_t>(stream));
    return true;
}

bool dense_q8_soa_dequant_f16(const void* w_soa, int n_in, int n_out,
                              uint16_t* dst_f16, void* stream) {
    if (!q8_dense_soa_dims_supported(8, n_in, n_out) || !w_soa || !dst_f16) return false;
    const size_t total = size_t(n_out) * size_t(n_in >> 5);
    const unsigned grid = unsigned((total + 255u) / 256u);
    dense_q8_soa_dequant_f16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(w_soa), n_in, n_out, dst_f16);
    return true;
}

}  // namespace strata::kernels
