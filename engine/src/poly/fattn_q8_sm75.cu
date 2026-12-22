// src/poly/fattn_q8_sm75.cu - Shale v0.3 Architecture 4B:
//   sm_75 (Turing) Native mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 Fused Q8_0 FlashAttention
//   - Zero global FP16 KV temporary buffer, zero O(N^2) score buffer
//   - Zero-I2F int8->fp16 unpack via IEEE-754 0x6400 magic bias + XOR 0x80808080 + PRMT + HADD2 + hoisted HMUL2
//   - Dual-mode standalone template kernels (Dense Q-in-Reg Br=128 + QSA Sparse 4-warp Q-in-Reg)
//   - Strictly zero STACK, zero LOCAL, zero LDL, zero STL, zero I2F!
#include "fattn_q8_sm75.hpp"

#if !defined(GGML_USE_HIP) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace strata::poly {

bool fattn_q8_sm75_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_FATTN_Q8_SM75");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

namespace {

constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2   = 0.6931471805599453f;

struct FattnDenseParams {
    const float* Q;
    const int8_t* Kc;
    const uint16_t* Ks;
    const int8_t* Vc;
    const uint16_t* Vs;
    float* O;
    float* ml_out;
    size_t k_kv_stride;
    size_t k_sc_stride;
    size_t v_kv_stride;
    size_t v_sc_stride;
    int q_start_pos;
    int N_q;
    int N_kv;
    int n_head;
    int kv_heads;
    float scale_log2e;
    int ring_mask;
    bool whole;
};

__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
#endif
}

__device__ __forceinline__ void ldmatrix_x2_b16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#endif
}

// Zero-I2F unpack of 4 signed int8 in uint32_t w -> two __half2 scaled by hoisted Q8_0 block scale sc2.
// Proof: u = w ^ 0x80808080 = x + 128; 0x6400 | u = 1024.0h + (x + 128) = 1152.0h + x;
// adding -1152.0h (0xE480) yields exact (half)x for all x in [-128, 127], then HMUL2 by sc2.
__device__ __forceinline__ void unpack_i8x4_scaled_f16x2(
    uint32_t w, __half2 sc2, __half2& out01, __half2& out23) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t raw01 = __byte_perm(u, 0x6400u, 0x5150);
    const uint32_t raw23 = __byte_perm(u, 0x6400u, 0x5352);
    const uint32_t neg1152_bits = 0xE480E480u;
    const __half2 neg1152 = *reinterpret_cast<const __half2*>(&neg1152_bits);
    const __half2 h01 = __hadd2(*reinterpret_cast<const __half2*>(&raw01), neg1152);
    const __half2 h23 = __hadd2(*reinterpret_cast<const __half2*>(&raw23), neg1152);
    out01 = __hmul2(h01, sc2);
    out23 = __hmul2(h23, sc2);
}

__device__ __forceinline__ uint32_t pack_f2_to_h2(float a, float b) {
    __half2 h = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Zero-I2F branchless unpack of 4 packed 4-bit rk4v4 K indices -> two __half2 scaled by G64 k_scale.
// Uses exact IEEE-754 FP16 encodings of L[8] = {0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326}.
__device__ __forceinline__ void unpack_rk4_k_4_scaled_f16x2(
    uint32_t p16, __half2 sc2, __half2& out01, __half2& out23) {
    constexpr uint32_t kLo0 = 0x8A41361Cu;  // {0x1C, 0x36, 0x41, 0x8A}
    constexpr uint32_t kLo1 = 0x77237906u;  // {0x06, 0x79, 0x23, 0x77}
    constexpr uint32_t kHi0 = 0x3B393630u;  // {0x30, 0x36, 0x39, 0x3B}
    constexpr uint32_t kHi1 = 0x41403E3Du;  // {0x3D, 0x3E, 0x40, 0x41}
    const uint32_t sel = p16 & 0x7777u;
    const uint32_t lo4 = __byte_perm(kLo0, kLo1, sel);
    const uint32_t hi4 = __byte_perm(kHi0, kHi1, sel);
    uint32_t h01 = __byte_perm(lo4, hi4, 0x5140u);
    uint32_t h23 = __byte_perm(lo4, hi4, 0x7362u);
    h01 ^= ((p16 & 0x0008u) << 12) | ((p16 & 0x0080u) << 24);
    h23 ^= ((p16 & 0x0800u) << 4)  | ((p16 & 0x8000u) << 16);
    out01 = __hmul2(*reinterpret_cast<const __half2*>(&h01), sc2);
    out23 = __hmul2(*reinterpret_cast<const __half2*>(&h23), sc2);
}

// Zero-I2F branchless unpack of 4 packed 4-bit rk4v4 V nibbles (q + 8) -> two __half2 scaled by G32 v_scale.
// Proof: 0x6400 | n = 1024.0h + n; adding -1032.0h (0xE408) gives exact (half)(n - 8).
__device__ __forceinline__ void unpack_rk4_v_4_scaled_f16x2(
    uint32_t p16, __half2 sc2, __half2& out01, __half2& out23) {
    const uint32_t raw01 = ((p16 & 0x000Fu) | ((p16 & 0x00F0u) << 12)) | 0x64006400u;
    const uint32_t raw23 = (((p16 & 0x0F00u) >> 8) | ((p16 & 0xF000u) << 4)) | 0x64006400u;
    const uint32_t neg1032_bits = 0xE408E408u;
    const __half2 neg1032 = *reinterpret_cast<const __half2*>(&neg1032_bits);
    out01 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&raw01), neg1032), sc2);
    out23 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&raw23), neg1032), sc2);
}

template <bool IS_K>
__device__ __forceinline__ uint4 unpack_rk4_u32_to_f16_u4(uint32_t w, __half2 sc2) {
    __half2 ha, hb, hc, hd;
    if constexpr (IS_K) {
        unpack_rk4_k_4_scaled_f16x2(w & 0xFFFFu, sc2, ha, hb);
        unpack_rk4_k_4_scaled_f16x2(w >> 16,     sc2, hc, hd);
    } else {
        unpack_rk4_v_4_scaled_f16x2(w & 0xFFFFu, sc2, ha, hb);
        unpack_rk4_v_4_scaled_f16x2(w >> 16,     sc2, hc, hd);
    }
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
        *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
}

template <int D, int Bc, int NT, bool RK4V4 = false, bool IS_K = true>
__device__ __forceinline__ void load_q8_dense_tile_to_f16_smem(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    size_t kv_stride, size_t sc_stride, int kv_h, int ring_mask,
    int k0, int N_kv, __half* __restrict__ s_dst, int tid) {
    if constexpr (RK4V4) {
        constexpr int N_U4  = D / 32;  // 16B = 32 packed 4-bit values
        constexpr int TOTAL = Bc * N_U4;
        for (int idx = tid; idx < TOTAL; idx += NT) {
            const int kl   = idx / N_U4;
            const int d32  = idx % N_U4;
            const int gk   = k0 + kl;
            const int c8_0 = (d32 * 4 + 0) ^ (kl & 7);
            const int c8_1 = (d32 * 4 + 1) ^ (kl & 7);
            const int c8_2 = (d32 * 4 + 2) ^ (kl & 7);
            const int c8_3 = (d32 * 4 + 3) ^ (kl & 7);
            uint4* dst0 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_0 * 8);
            uint4* dst1 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_1 * 8);
            uint4* dst2 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_2 * 8);
            uint4* dst3 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_3 * 8);
            if (gk < N_kv) {
                const int row = ring_mask ? (gk & ring_mask) : gk;
                const uint4 v = *reinterpret_cast<const uint4*>(
                    codes + (size_t) row * kv_stride + (size_t) kv_h * (D / 2) + d32 * 16);
                const size_t s_col = IS_K ? ((size_t) kv_h * (D / 64) + (size_t) (d32 >> 1))
                                          : ((size_t) kv_h * (D / 32) + (size_t) d32);
                const __half2 sc2 = __half2half2(__ushort_as_half(scales[(size_t) row * sc_stride + s_col]));
                *dst0 = unpack_rk4_u32_to_f16_u4<IS_K>(v.x, sc2);
                *dst1 = unpack_rk4_u32_to_f16_u4<IS_K>(v.y, sc2);
                *dst2 = unpack_rk4_u32_to_f16_u4<IS_K>(v.z, sc2);
                *dst3 = unpack_rk4_u32_to_f16_u4<IS_K>(v.w, sc2);
            } else {
                *dst0 = make_uint4(0, 0, 0, 0);
                *dst1 = make_uint4(0, 0, 0, 0);
                *dst2 = make_uint4(0, 0, 0, 0);
                *dst3 = make_uint4(0, 0, 0, 0);
            }
        }
    } else {
        constexpr int SB    = D / 32;
        constexpr int N_U4  = D / 16;
        constexpr int TOTAL = Bc * N_U4;
        for (int idx = tid; idx < TOTAL; idx += NT) {
            const int kl   = idx / N_U4;
            const int d16  = idx % N_U4;
            const int gk   = k0 + kl;
            const int c8_0 = (d16 * 2 + 0) ^ (kl & 7);
            const int c8_1 = (d16 * 2 + 1) ^ (kl & 7);
            uint4* dst0 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_0 * 8);
            uint4* dst1 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_1 * 8);
            if (gk < N_kv) {
                const int row = ring_mask ? (gk & ring_mask) : gk;
                const uint4 v = *reinterpret_cast<const uint4*>(
                    codes + (size_t) row * kv_stride + (size_t) kv_h * D + d16 * 16);
                const __half sc = __ushort_as_half(
                    scales[(size_t) row * sc_stride + (size_t) kv_h * SB + (d16 >> 1)]);
                const __half2 sc2 = __half2half2(sc);
                __half2 ha, hb, hc, hd;
                unpack_i8x4_scaled_f16x2(v.x, sc2, ha, hb);
                unpack_i8x4_scaled_f16x2(v.y, sc2, hc, hd);
                *dst0 = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                    *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
                unpack_i8x4_scaled_f16x2(v.z, sc2, ha, hb);
                unpack_i8x4_scaled_f16x2(v.w, sc2, hc, hd);
                *dst1 = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                    *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
            } else {
                *dst0 = make_uint4(0, 0, 0, 0);
                *dst1 = make_uint4(0, 0, 0, 0);
            }
        }
    }
}

struct FattnQsaParams {
    const float* Q;
    const int8_t* Kc;
    const uint16_t* Ks;
    const int8_t* Vc;
    const uint16_t* Vs;
    const int8_t* hKc;
    const uint16_t* hKs;
    const int8_t* hVc;
    const uint16_t* hVs;
    size_t k_kv_stride;
    size_t k_sc_stride;
    size_t v_kv_stride;
    size_t v_sc_stride;
    size_t h_k_kv_stride;
    size_t h_k_sc_stride;
    size_t h_v_kv_stride;
    size_t h_v_sc_stride;
    const int32_t* sel_ids;
    const int32_t* sel_count;
    float* out;
    long long pos;
    const long long* at;
    int sel_cap;
    int n_head;
    int kv_heads;
    int G;
    float scale_log2e;
    int ring_mask;
    int hot_margin;
};

template <int D, int Bc, int NT, bool HYBRID_UVA = false, bool RK4V4 = false, bool IS_K = true>
__device__ __forceinline__ void load_q8_sparse_tile_to_f16_smem(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    size_t kv_stride, size_t sc_stride,
    const int8_t* __restrict__ h_codes, const uint16_t* __restrict__ h_scales,
    size_t h_kv_stride, size_t h_sc_stride,
    int kv_h, int ring_mask, int hot_lo,
    const int* __restrict__ s_cell, __half* __restrict__ s_dst, int tid) {
    if constexpr (RK4V4) {
        constexpr int N_U4  = D / 32;
        constexpr int TOTAL = Bc * N_U4;
        for (int idx = tid; idx < TOTAL; idx += NT) {
            const int kl   = idx / N_U4;
            const int d32  = idx % N_U4;
            const int row  = s_cell[kl];
            const int c8_0 = (d32 * 4 + 0) ^ (kl & 7);
            const int c8_1 = (d32 * 4 + 1) ^ (kl & 7);
            const int c8_2 = (d32 * 4 + 2) ^ (kl & 7);
            const int c8_3 = (d32 * 4 + 3) ^ (kl & 7);
            uint4* dst0 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_0 * 8);
            uint4* dst1 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_1 * 8);
            uint4* dst2 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_2 * 8);
            uint4* dst3 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_3 * 8);
            if (row >= 0) {
                uint4 v;
                uint16_t sc_bits;
                const size_t c_col = (size_t) kv_h * (D / 2) + (size_t) d32 * 16u;
                const size_t s_col = IS_K ? ((size_t) kv_h * (D / 64) + (size_t) (d32 >> 1))
                                          : ((size_t) kv_h * (D / 32) + (size_t) d32);
                if constexpr (HYBRID_UVA) {
                    if (row >= hot_lo) {
                        const int rr = row & ring_mask;
                        v = *reinterpret_cast<const uint4*>(codes + (size_t) rr * kv_stride + c_col);
                        sc_bits = scales[(size_t) rr * sc_stride + s_col];
                    } else {
                        v = *reinterpret_cast<const uint4*>(h_codes + (size_t) row * h_kv_stride + c_col);
                        sc_bits = h_scales[(size_t) row * h_sc_stride + s_col];
                    }
                } else {
                    v = *reinterpret_cast<const uint4*>(codes + (size_t) row * kv_stride + c_col);
                    sc_bits = scales[(size_t) row * sc_stride + s_col];
                }
                const __half2 sc2 = __half2half2(__ushort_as_half(sc_bits));
                *dst0 = unpack_rk4_u32_to_f16_u4<IS_K>(v.x, sc2);
                *dst1 = unpack_rk4_u32_to_f16_u4<IS_K>(v.y, sc2);
                *dst2 = unpack_rk4_u32_to_f16_u4<IS_K>(v.z, sc2);
                *dst3 = unpack_rk4_u32_to_f16_u4<IS_K>(v.w, sc2);
            } else {
                *dst0 = make_uint4(0, 0, 0, 0);
                *dst1 = make_uint4(0, 0, 0, 0);
                *dst2 = make_uint4(0, 0, 0, 0);
                *dst3 = make_uint4(0, 0, 0, 0);
            }
        }
    } else {
        constexpr int SB    = D / 32;
        constexpr int N_U4  = D / 16;
        constexpr int TOTAL = Bc * N_U4;
        for (int idx = tid; idx < TOTAL; idx += NT) {
            const int kl   = idx / N_U4;
            const int d16  = idx % N_U4;
            const int row  = s_cell[kl];
            const int c8_0 = (d16 * 2 + 0) ^ (kl & 7);
            const int c8_1 = (d16 * 2 + 1) ^ (kl & 7);
            uint4* dst0 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_0 * 8);
            uint4* dst1 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_1 * 8);
            if (row >= 0) {
                uint4 v;
                uint16_t sc_bits;
                if constexpr (HYBRID_UVA) {
                    if (row >= hot_lo) {
                        const int rr = row & ring_mask;
                        v = *reinterpret_cast<const uint4*>(
                            codes + (size_t) rr * kv_stride + (size_t) kv_h * D + d16 * 16);
                        sc_bits = scales[(size_t) rr * sc_stride + (size_t) kv_h * SB + (d16 >> 1)];
                    } else {
                        v = *reinterpret_cast<const uint4*>(
                            h_codes + (size_t) row * h_kv_stride + (size_t) kv_h * D + d16 * 16);
                        sc_bits = h_scales[(size_t) row * h_sc_stride + (size_t) kv_h * SB + (d16 >> 1)];
                    }
                } else {
                    v = *reinterpret_cast<const uint4*>(
                        codes + (size_t) row * kv_stride + (size_t) kv_h * D + d16 * 16);
                    sc_bits = scales[(size_t) row * sc_stride + (size_t) kv_h * SB + (d16 >> 1)];
                }
                const __half sc = __ushort_as_half(sc_bits);
                const __half2 sc2 = __half2half2(sc);
                __half2 ha, hb, hc, hd;
                unpack_i8x4_scaled_f16x2(v.x, sc2, ha, hb);
                unpack_i8x4_scaled_f16x2(v.y, sc2, hc, hd);
                *dst0 = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                    *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
                unpack_i8x4_scaled_f16x2(v.z, sc2, ha, hb);
                unpack_i8x4_scaled_f16x2(v.w, sc2, hc, hd);
                *dst1 = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                    *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
            } else {
                *dst0 = make_uint4(0, 0, 0, 0);
                *dst1 = make_uint4(0, 0, 0, 0);
            }
        }
    }
}

__device__ __forceinline__ float fast_exp2f(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

template <int D, int Bc, int NT, bool HYBRID_UVA = false, bool RK4V4 = false, bool IS_K = true>
__device__ __forceinline__ void load_q8_sparse_tile_ldg_to_f16_smem(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    size_t kv_stride, size_t sc_stride,
    const int8_t* __restrict__ h_codes, const uint16_t* __restrict__ h_scales,
    size_t h_kv_stride, size_t h_sc_stride,
    int kv_h, int ring_mask, int hot_lo,
    const int* __restrict__ s_cell, __half* __restrict__ s_dst, int tid) {
    if constexpr (RK4V4) {
        constexpr int N_U4  = D / 32;
        constexpr int STEP  = NT / N_U4;
        constexpr int SHIFT = (N_U4 == 8) ? 3 : ((N_U4 == 4) ? 2 : 1);
        const int d32 = tid & (N_U4 - 1);
        const int kl0 = tid >> SHIFT;
        const size_t c_col = (size_t) kv_h * (D / 2) + (size_t) d32 * 16u;
        const size_t s_col = IS_K ? ((size_t) kv_h * (D / 64) + (size_t) (d32 >> 1))
                                  : ((size_t) kv_h * (D / 32) + (size_t) d32);
#pragma unroll
        for (int kl = kl0; kl < Bc; kl += STEP) {
            const int row  = s_cell[kl];
            const int c8_0 = (d32 * 4 + 0) ^ (kl & 7);
            const int c8_1 = (d32 * 4 + 1) ^ (kl & 7);
            const int c8_2 = (d32 * 4 + 2) ^ (kl & 7);
            const int c8_3 = (d32 * 4 + 3) ^ (kl & 7);
            uint4* dst0 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_0 * 8);
            uint4* dst1 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_1 * 8);
            uint4* dst2 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_2 * 8);
            uint4* dst3 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_3 * 8);
            if (row >= 0) {
                uint4 v;
                uint16_t sc_bits;
                if constexpr (HYBRID_UVA) {
                    if (row >= hot_lo) {
                        const int rr = row & ring_mask;
                        v = __ldg(reinterpret_cast<const uint4*>(codes + (size_t) rr * kv_stride + c_col));
                        sc_bits = __ldg(scales + (size_t) rr * sc_stride + s_col);
                    } else {
                        v = __ldg(reinterpret_cast<const uint4*>(h_codes + (size_t) row * h_kv_stride + c_col));
                        sc_bits = __ldg(h_scales + (size_t) row * h_sc_stride + s_col);
                    }
                } else {
                    v = __ldg(reinterpret_cast<const uint4*>(codes + (size_t) row * kv_stride + c_col));
                    sc_bits = __ldg(scales + (size_t) row * sc_stride + s_col);
                }
                const __half2 sc2 = __half2half2(__ushort_as_half(sc_bits));
                *dst0 = unpack_rk4_u32_to_f16_u4<IS_K>(v.x, sc2);
                *dst1 = unpack_rk4_u32_to_f16_u4<IS_K>(v.y, sc2);
                *dst2 = unpack_rk4_u32_to_f16_u4<IS_K>(v.z, sc2);
                *dst3 = unpack_rk4_u32_to_f16_u4<IS_K>(v.w, sc2);
            } else {
                *dst0 = make_uint4(0, 0, 0, 0);
                *dst1 = make_uint4(0, 0, 0, 0);
                *dst2 = make_uint4(0, 0, 0, 0);
                *dst3 = make_uint4(0, 0, 0, 0);
            }
        }
    } else {
        constexpr int SB    = D / 32;
        constexpr int N_U4  = D / 16;
        constexpr int STEP  = NT / N_U4;
        const int d16  = tid & (N_U4 - 1);
        const int kl0  = tid >> 4;
        const size_t c_col = (size_t) kv_h * D + (size_t) d16 * 16u;
        const size_t s_col = (size_t) kv_h * SB + (size_t) (d16 >> 1);
#pragma unroll
        for (int kl = kl0; kl < Bc; kl += STEP) {
            const int row  = s_cell[kl];
            const int c8_0 = (d16 * 2 + 0) ^ (kl & 7);
            const int c8_1 = (d16 * 2 + 1) ^ (kl & 7);
            uint4* dst0 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_0 * 8);
            uint4* dst1 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_1 * 8);
            if (row >= 0) {
                uint4 v;
                uint16_t sc_bits;
                if constexpr (HYBRID_UVA) {
                    if (row >= hot_lo) {
                        const int rr = row & ring_mask;
                        v = __ldg(reinterpret_cast<const uint4*>(codes + (size_t) rr * kv_stride + c_col));
                        sc_bits = __ldg(scales + (size_t) rr * sc_stride + s_col);
                    } else {
                        v = __ldg(reinterpret_cast<const uint4*>(h_codes + (size_t) row * h_kv_stride + c_col));
                        sc_bits = __ldg(h_scales + (size_t) row * h_sc_stride + s_col);
                    }
                } else {
                    v = __ldg(reinterpret_cast<const uint4*>(codes + (size_t) row * kv_stride + c_col));
                    sc_bits = __ldg(scales + (size_t) row * sc_stride + s_col);
                }
                const __half2 sc2 = __half2half2(__ushort_as_half(sc_bits));
                __half2 ha, hb, hc, hd;
                unpack_i8x4_scaled_f16x2(v.x, sc2, ha, hb);
                unpack_i8x4_scaled_f16x2(v.y, sc2, hc, hd);
                *dst0 = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                    *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
                unpack_i8x4_scaled_f16x2(v.z, sc2, ha, hb);
                unpack_i8x4_scaled_f16x2(v.w, sc2, hc, hd);
                *dst1 = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                    *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
            } else {
                *dst0 = make_uint4(0, 0, 0, 0);
                *dst1 = make_uint4(0, 0, 0, 0);
            }
        }
    }
}

template <int D, int Bc, int NT, bool HYBRID_UVA = false, bool RK4V4 = false>
__device__ __forceinline__ void load_q8_sparse_kv_dual_to_f16_smem(
    const int8_t* __restrict__ k_codes, const uint16_t* __restrict__ k_scales,
    const int8_t* __restrict__ v_codes, const uint16_t* __restrict__ v_scales,
    size_t k_kv_stride, size_t k_sc_stride, size_t v_kv_stride, size_t v_sc_stride,
    const int8_t* __restrict__ hk_codes, const uint16_t* __restrict__ hk_scales,
    const int8_t* __restrict__ hv_codes, const uint16_t* __restrict__ hv_scales,
    size_t h_k_kv_stride, size_t h_k_sc_stride, size_t h_v_kv_stride, size_t h_v_sc_stride,
    int kv_h, int ring_mask, int hot_lo,
    const int* __restrict__ s_cell, __half* __restrict__ s_K, __half* __restrict__ s_V, int tid) {
    if constexpr (RK4V4) {
        constexpr int N_U4  = D / 32;
        constexpr int STEP  = NT / N_U4;
        constexpr int SHIFT = (N_U4 == 8) ? 3 : ((N_U4 == 4) ? 2 : 1);
        const int d32 = tid & (N_U4 - 1);
        const int kl0 = tid >> SHIFT;
        const size_t c_col  = (size_t) kv_h * (D / 2) + (size_t) d32 * 16u;
        const size_t ks_col = (size_t) kv_h * (D / 64) + (size_t) (d32 >> 1);
        const size_t vs_col = (size_t) kv_h * (D / 32) + (size_t) d32;
#pragma unroll
        for (int kl = kl0; kl < Bc; kl += STEP) {
            const int row  = s_cell[kl];
            const int c8_0 = (d32 * 4 + 0) ^ (kl & 7);
            const int c8_1 = (d32 * 4 + 1) ^ (kl & 7);
            const int c8_2 = (d32 * 4 + 2) ^ (kl & 7);
            const int c8_3 = (d32 * 4 + 3) ^ (kl & 7);
            const int off0 = kl * D + c8_0 * 8;
            const int off1 = kl * D + c8_1 * 8;
            const int off2 = kl * D + c8_2 * 8;
            const int off3 = kl * D + c8_3 * 8;
            if (row >= 0) {
                uint4 kv, vv;
                uint16_t ks_bits, vs_bits;
                if constexpr (HYBRID_UVA) {
                    if (row >= hot_lo) {
                        const size_t rr = (size_t) (row & ring_mask);
                        kv = __ldg(reinterpret_cast<const uint4*>(k_codes + rr * k_kv_stride + c_col));
                        vv = __ldg(reinterpret_cast<const uint4*>(v_codes + rr * v_kv_stride + c_col));
                        ks_bits = __ldg(k_scales + rr * k_sc_stride + ks_col);
                        vs_bits = __ldg(v_scales + rr * v_sc_stride + vs_col);
                    } else {
                        const size_t rr = (size_t) row;
                        kv = __ldg(reinterpret_cast<const uint4*>(hk_codes + rr * h_k_kv_stride + c_col));
                        vv = __ldg(reinterpret_cast<const uint4*>(hv_codes + rr * h_v_kv_stride + c_col));
                        ks_bits = __ldg(hk_scales + rr * h_k_sc_stride + ks_col);
                        vs_bits = __ldg(hv_scales + rr * h_v_sc_stride + vs_col);
                    }
                } else {
                    const size_t rr = (size_t) row;
                    kv = __ldg(reinterpret_cast<const uint4*>(k_codes + rr * k_kv_stride + c_col));
                    vv = __ldg(reinterpret_cast<const uint4*>(v_codes + rr * v_kv_stride + c_col));
                    ks_bits = __ldg(k_scales + rr * k_sc_stride + ks_col);
                    vs_bits = __ldg(v_scales + rr * v_sc_stride + vs_col);
                }
                {
                    const __half2 sc2 = __half2half2(__ushort_as_half(ks_bits));
                    *reinterpret_cast<uint4*>(s_K + off0) = unpack_rk4_u32_to_f16_u4<true>(kv.x, sc2);
                    *reinterpret_cast<uint4*>(s_K + off1) = unpack_rk4_u32_to_f16_u4<true>(kv.y, sc2);
                    *reinterpret_cast<uint4*>(s_K + off2) = unpack_rk4_u32_to_f16_u4<true>(kv.z, sc2);
                    *reinterpret_cast<uint4*>(s_K + off3) = unpack_rk4_u32_to_f16_u4<true>(kv.w, sc2);
                }
                {
                    const __half2 sc2 = __half2half2(__ushort_as_half(vs_bits));
                    *reinterpret_cast<uint4*>(s_V + off0) = unpack_rk4_u32_to_f16_u4<false>(vv.x, sc2);
                    *reinterpret_cast<uint4*>(s_V + off1) = unpack_rk4_u32_to_f16_u4<false>(vv.y, sc2);
                    *reinterpret_cast<uint4*>(s_V + off2) = unpack_rk4_u32_to_f16_u4<false>(vv.z, sc2);
                    *reinterpret_cast<uint4*>(s_V + off3) = unpack_rk4_u32_to_f16_u4<false>(vv.w, sc2);
                }
            } else {
                *reinterpret_cast<uint4*>(s_K + off0) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s_K + off1) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s_K + off2) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s_K + off3) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s_V + off0) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s_V + off1) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s_V + off2) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s_V + off3) = make_uint4(0, 0, 0, 0);
            }
        }
    } else {
        constexpr int SB   = D / 32;
        constexpr int N_U4 = D / 16;
        constexpr int STEP = NT / N_U4;
        const int d16 = tid & (N_U4 - 1);
        const int kl0 = tid >> 4;
        const size_t c_col = (size_t) kv_h * D + (size_t) d16 * 16u;
        const size_t s_col = (size_t) kv_h * SB + (size_t) (d16 >> 1);
#pragma unroll
        for (int kl = kl0; kl < Bc; kl += STEP) {
            const int row  = s_cell[kl];
            const int c8_0 = (d16 * 2 + 0) ^ (kl & 7);
            const int c8_1 = (d16 * 2 + 1) ^ (kl & 7);
            const int off0 = kl * D + c8_0 * 8;
            const int off1 = kl * D + c8_1 * 8;
            if (row >= 0) {
                uint4 kv, vv;
                uint16_t ks_bits, vs_bits;
                if constexpr (HYBRID_UVA) {
                    if (row >= hot_lo) {
                        const size_t rr = (size_t) (row & ring_mask);
                        kv = __ldg(reinterpret_cast<const uint4*>(k_codes + rr * k_kv_stride + c_col));
                        vv = __ldg(reinterpret_cast<const uint4*>(v_codes + rr * v_kv_stride + c_col));
                        ks_bits = __ldg(k_scales + rr * k_sc_stride + s_col);
                        vs_bits = __ldg(v_scales + rr * v_sc_stride + s_col);
                    } else {
                        const size_t rr = (size_t) row;
                        kv = __ldg(reinterpret_cast<const uint4*>(hk_codes + rr * h_k_kv_stride + c_col));
                        vv = __ldg(reinterpret_cast<const uint4*>(hv_codes + rr * h_v_kv_stride + c_col));
                        ks_bits = __ldg(hk_scales + rr * h_k_sc_stride + s_col);
                        vs_bits = __ldg(hv_scales + rr * h_v_sc_stride + s_col);
                    }
                } else {
                    const size_t rr = (size_t) row;
                    kv = __ldg(reinterpret_cast<const uint4*>(k_codes + rr * k_kv_stride + c_col));
                    vv = __ldg(reinterpret_cast<const uint4*>(v_codes + rr * v_kv_stride + c_col));
                    ks_bits = __ldg(k_scales + rr * k_sc_stride + s_col);
                    vs_bits = __ldg(v_scales + rr * v_sc_stride + s_col);
                }
                {
                    const __half2 sc2 = __half2half2(__ushort_as_half(ks_bits));
                    __half2 ha, hb, hc, hd;
                    unpack_i8x4_scaled_f16x2(kv.x, sc2, ha, hb);
                    unpack_i8x4_scaled_f16x2(kv.y, sc2, hc, hd);
                    *reinterpret_cast<uint4*>(s_K + off0) = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                        *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
                    unpack_i8x4_scaled_f16x2(kv.z, sc2, ha, hb);
                    unpack_i8x4_scaled_f16x2(kv.w, sc2, hc, hd);
                    *reinterpret_cast<uint4*>(s_K + off1) = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                        *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
                }
                {
                    const __half2 sc2 = __half2half2(__ushort_as_half(vs_bits));
                    __half2 ha, hb, hc, hd;
                    unpack_i8x4_scaled_f16x2(vv.x, sc2, ha, hb);
                    unpack_i8x4_scaled_f16x2(vv.y, sc2, hc, hd);
                    *reinterpret_cast<uint4*>(s_V + off0) = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                        *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
                    unpack_i8x4_scaled_f16x2(vv.z, sc2, ha, hb);
                    unpack_i8x4_scaled_f16x2(vv.w, sc2, hc, hd);
                    *reinterpret_cast<uint4*>(s_V + off1) = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                        *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
                }
            } else {
                *reinterpret_cast<uint4*>(s_K + off0) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s_K + off1) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s_V + off0) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s_V + off1) = make_uint4(0, 0, 0, 0);
            }
        }
    }
}

// ============================================================================
// Kernel A: Dense Q8_0 Q-in-Registers FlashAttention (Br=128, 8 warps = 256 threads)
//   - D=256, Bc=32: 16 KiB SMEM, 0 STACK, 0 LOCAL, 0 LDL, 0 STL, 0 I2F
//   - D=128, Bc=64: 16 KiB SMEM, 0 STACK, 0 LOCAL, 0 LDL, 0 STL, 0 I2F
//   - D=64,  Bc=64:  8 KiB SMEM, 0 STACK, 0 LOCAL, 0 LDL, 0 STL, 0 I2F
// ============================================================================
template <int D, int GQA, int Bc, bool RK4V4 = false>
__global__ void __launch_bounds__(256, 1)
fattn_q8_fp16tc_dense_sm75_kernel(FattnDenseParams p) {
    static_assert(D == 64 || D == 128 || D == 256);
    static_assert(Bc == 32 || Bc == 64);
    constexpr int Br          = 128;
    constexpr int NT          = 256;
    constexpr int C16         = D / 16;    // 4, 8, or 16
    constexpr int DT          = D / 8;     // 8, 16, or 32
    constexpr int DT4         = DT / 4;    // 2, 4, or 8
    constexpr int NC          = Bc / 8;    // 4 or 8
    constexpr int NC2         = NC / 2;    // 2 or 4
    constexpr int TOK_PER_CTA = Br / GQA;  // 16..128

    extern __shared__ uint8_t smem_raw[];
    __half* s_KV = reinterpret_cast<__half*>(smem_raw);  // [Bc * D] half (<= 16 KiB)

    const int tid  = threadIdx.x;

    // LPT reverse wave scheduling: longest causal rows first -> eliminates tail wave
    const int bx     = (gridDim.x - 1) - blockIdx.x;
    const int kv_h   = blockIdx.y;
    const int q_tok0 = bx * TOK_PER_CTA;
    if (q_tok0 >= p.N_q) return;

    const int max_q_tok = min(p.N_q - 1, q_tok0 + TOK_PER_CTA - 1);
    const int max_k     = p.whole ? (p.N_kv - 1) : min(p.N_kv - 1, p.q_start_pos + max_q_tok);

    if (max_k < 0) {
        const int w_r0     = (tid >> 5) * 16;
        const int g        = (tid & 31) >> 2;
        const int t        = tid & 3;
        const int r_hi     = w_r0 + g;
        const int r_lo     = r_hi + 8;
        const int q_tok_hi = q_tok0 + (r_hi / GQA);
        const int q_tok_lo = q_tok0 + (r_lo / GQA);
        if (q_tok_hi < p.N_q) {
            const int hd_hi = kv_h * GQA + (r_hi % GQA);
            float* dst_hi = p.O + ((size_t) q_tok_hi * p.n_head + hd_hi) * D;
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                dst_hi[dt * 8 + 2 * t + 0] = 0.0f;
                dst_hi[dt * 8 + 2 * t + 1] = 0.0f;
            }
            if (p.ml_out && t == 0) {
                const size_t hidx = (size_t) q_tok_hi * p.n_head + hd_hi;
                p.ml_out[hidx * 2 + 0] = -INFINITY;
                p.ml_out[hidx * 2 + 1] = 0.0f;
            }
        }
        if (q_tok_lo < p.N_q) {
            const int hd_lo = kv_h * GQA + (r_lo % GQA);
            float* dst_lo = p.O + ((size_t) q_tok_lo * p.n_head + hd_lo) * D;
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                dst_lo[dt * 8 + 2 * t + 0] = 0.0f;
                dst_lo[dt * 8 + 2 * t + 1] = 0.0f;
            }
            if (p.ml_out && t == 0) {
                const size_t hidx = (size_t) q_tok_lo * p.n_head + hd_lo;
                p.ml_out[hidx * 2 + 0] = -INFINITY;
                p.ml_out[hidx * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    // 1. Load Q[128, D] ONCE into per-warp registers q_reg[C16][4] via s_KV staging + ldmatrix.x4
    uint32_t q_reg[C16][4];
    constexpr int Q_PASSES       = Br / Bc;  // 4 (Bc=32) or 2 (Bc=64)
    constexpr int WARPS_PER_PASS = Bc / 16;  // 2 or 4
    for (int pass = 0; pass < Q_PASSES; ++pass) {
        const int r_base = pass * Bc;
        constexpr int CHUNKS = (Bc * D) / 4;
        for (int idx = tid; idx < CHUNKS; idx += NT) {
            const int rl  = (idx * 4) / D;
            const int d0  = (idx * 4) % D;
            const int r   = r_base + rl;
            const int tok = q_tok0 + (r / GQA);
            const int hd  = kv_h * GQA + (r % GQA);
            float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok < p.N_q) {
                qv = *reinterpret_cast<const float4*>(p.Q + ((size_t) tok * p.n_head + hd) * D + d0);
            }
            const int c8_swz = (d0 >> 3) ^ (rl & 7);
            __half2* dst = reinterpret_cast<__half2*>(s_KV + rl * D + c8_swz * 8 + (d0 & 4));
            dst[0] = __float22half2_rn(make_float2(qv.x, qv.y));
            dst[1] = __float22half2_rn(make_float2(qv.z, qv.w));
        }
        __syncthreads();
        const int warp = tid >> 5;
        if (warp >= pass * WARPS_PER_PASS && warp < (pass + 1) * WARPS_PER_PASS) {
            const int rl0    = (warp - pass * WARPS_PER_PASS) * 16;
            const int ld_r   = tid & 15;
            const int ld_sub = (tid & 31) >> 4;
#pragma unroll
            for (int c16 = 0; c16 < C16; ++c16) {
                const int qc8 = (c16 * 2 + ld_sub) ^ (ld_r & 7);
                ldmatrix_x4_b16(q_reg[c16][0], q_reg[c16][1], q_reg[c16][2], q_reg[c16][3],
                                s_KV + (rl0 + ld_r) * D + qc8 * 8);
            }
        }
        __syncthreads();
    }

    float m_hi = -INFINITY, m_lo = -INFINITY;
    float l_hi = 0.0f,      l_lo = 0.0f;
    float o_acc[DT][4];
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int min_q_end = p.whole ? p.N_kv : min(p.N_kv, p.q_start_pos + q_tok0 + 1);

    for (int k0 = 0; k0 <= max_k; k0 += Bc) {
        // ---- Phase 1: Cooperative Zero-I2F Q8_0 / rk4v4 -> FP16 Unpack of K[Bc, D] into s_KV ----
        load_q8_dense_tile_to_f16_smem<D, Bc, NT, RK4V4, true>(
            p.Kc, p.Ks, p.k_kv_stride, p.k_sc_stride, kv_h, p.ring_mask, k0, p.N_kv, s_KV, tid);
        __syncthreads();

        // ---- Phase 2: Pure Back-to-Back LDSM.M88.4(K) + HMMA.1688.F32.F16 ----
        float s_acc[NC][4];
#pragma unroll
        for (int nt = 0; nt < NC; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        {
            const int ld_r   = tid & 15;
            const int ld_sub = (tid & 31) >> 4;
#pragma unroll
            for (int c16 = 0; c16 < C16; ++c16) {
                const uint32_t qa0 = q_reg[c16][0], qa1 = q_reg[c16][1];
                const uint32_t qb0 = q_reg[c16][2], qb1 = q_reg[c16][3];
#pragma unroll
                for (int nt2 = 0; nt2 < NC2; ++nt2) {
                    uint32_t k00, k10, k01, k11;
                    const int kr  = nt2 * 16 + ld_r;
                    const int kc8 = (c16 * 2 + ld_sub) ^ (kr & 7);
                    ldmatrix_x4_b16(k00, k10, k01, k11, s_KV + kr * D + kc8 * 8);

                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 0][0], s_acc[nt2 * 2 + 0][1],
                                        s_acc[nt2 * 2 + 0][2], s_acc[nt2 * 2 + 0][3], qa0, qa1, k00);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], qa0, qa1, k10);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 0][0], s_acc[nt2 * 2 + 0][1],
                                        s_acc[nt2 * 2 + 0][2], s_acc[nt2 * 2 + 0][3], qb0, qb1, k01);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], qb0, qb1, k11);
                }
            }
        }

        // ---- Phase 3: Online FP32 Softmax -> Pack P in Registers ----
        const bool need_mask = (k0 + Bc > min_q_end);
        const int t          = tid & 3;
        int q_end_hi = p.N_kv, q_end_lo = p.N_kv;
        if (need_mask && !p.whole) {
            const int r_hi = (tid >> 5) * 16 + ((tid & 31) >> 2);
            q_end_hi = min(p.N_kv, p.q_start_pos + q_tok0 + (r_hi / GQA) + 1);
            q_end_lo = min(p.N_kv, p.q_start_pos + q_tok0 + ((r_hi + 8) / GQA) + 1);
        }
        float m_hi_loc = -INFINITY, m_lo_loc = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < NC; ++nt) {
            if (need_mask) {
                const int gk0 = k0 + nt * 8 + 2 * t + 0;
                const int gk1 = gk0 + 1;
                s_acc[nt][0] = (gk0 < q_end_hi) ? (s_acc[nt][0] * p.scale_log2e) : -INFINITY;
                s_acc[nt][1] = (gk1 < q_end_hi) ? (s_acc[nt][1] * p.scale_log2e) : -INFINITY;
                s_acc[nt][2] = (gk0 < q_end_lo) ? (s_acc[nt][2] * p.scale_log2e) : -INFINITY;
                s_acc[nt][3] = (gk1 < q_end_lo) ? (s_acc[nt][3] * p.scale_log2e) : -INFINITY;
            } else {
                s_acc[nt][0] *= p.scale_log2e;
                s_acc[nt][1] *= p.scale_log2e;
                s_acc[nt][2] *= p.scale_log2e;
                s_acc[nt][3] *= p.scale_log2e;
            }
            m_hi_loc = fmaxf(m_hi_loc, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            m_lo_loc = fmaxf(m_lo_loc, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 1));
        m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 2));
        m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 1));
        m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 2));

        const float m_hi_new = fmaxf(m_hi, m_hi_loc);
        const float m_lo_new = fmaxf(m_lo, m_lo_loc);
        const float a_hi = (m_hi > -1e30f && m_hi_new > -1e30f) ? exp2f(m_hi - m_hi_new) : 0.0f;
        const float a_lo = (m_lo > -1e30f && m_lo_new > -1e30f) ? exp2f(m_lo - m_lo_new) : 0.0f;

        float l_hi_loc = 0.0f, l_lo_loc = 0.0f;
        uint32_t p_reg[NC][2];
#pragma unroll
        for (int nt = 0; nt < NC; ++nt) {
            const float p0 = (m_hi_new > -1e30f) ? exp2f(s_acc[nt][0] - m_hi_new) : 0.0f;
            const float p1 = (m_hi_new > -1e30f) ? exp2f(s_acc[nt][1] - m_hi_new) : 0.0f;
            const float p2 = (m_lo_new > -1e30f) ? exp2f(s_acc[nt][2] - m_lo_new) : 0.0f;
            const float p3 = (m_lo_new > -1e30f) ? exp2f(s_acc[nt][3] - m_lo_new) : 0.0f;
            l_hi_loc += p0 + p1;
            l_lo_loc += p2 + p3;
            p_reg[nt][0] = pack_f2_to_h2(p0, p1);
            p_reg[nt][1] = pack_f2_to_h2(p2, p3);
        }
        l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 1);
        l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 2);
        l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 1);
        l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 2);

        l_hi = l_hi * a_hi + l_hi_loc;
        l_lo = l_lo * a_lo + l_lo_loc;
        m_hi = m_hi_new;
        m_lo = m_lo_new;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            o_acc[dt][0] *= a_hi; o_acc[dt][1] *= a_hi;
            o_acc[dt][2] *= a_lo; o_acc[dt][3] *= a_lo;
        }

        // ---- Phase 4: Reuse s_KV Union for Zero-I2F Q8_0 / rk4v4 -> FP16 Unpack of V[Bc, D] ----
        __syncthreads();
        load_q8_dense_tile_to_f16_smem<D, Bc, NT, RK4V4, false>(
            p.Vc, p.Vs, p.v_kv_stride, p.v_sc_stride, kv_h, p.ring_mask, k0, p.N_kv, s_KV, tid);
        __syncthreads();

        // ---- Phase 5: Hardware Transpose LDSM.MT88.4(V^T) + HMMA.1688.F32.F16 ----
        {
            const int vt_r = tid & 7;
            const int vt_m = (tid & 31) >> 3;
#pragma unroll
            for (int ks = 0; ks < NC; ++ks) {
                const uint32_t pa0 = p_reg[ks][0];
                const uint32_t pa1 = p_reg[ks][1];
                const int vr = ks * 8 + vt_r;
#pragma unroll
                for (int d4 = 0; d4 < DT4; ++d4) {
                    uint32_t v0, v1, v2, v3;
                    const int vc8 = (d4 * 4 + vt_m) ^ (vr & 7);
                    ldmatrix_x4_trans_b16(v0, v1, v2, v3, s_KV + vr * D + vc8 * 8);

                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 0][0], o_acc[d4 * 4 + 0][1],
                                        o_acc[d4 * 4 + 0][2], o_acc[d4 * 4 + 0][3], pa0, pa1, v0);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 1][0], o_acc[d4 * 4 + 1][1],
                                        o_acc[d4 * 4 + 1][2], o_acc[d4 * 4 + 1][3], pa0, pa1, v1);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 2][0], o_acc[d4 * 4 + 2][1],
                                        o_acc[d4 * 4 + 2][2], o_acc[d4 * 4 + 2][3], pa0, pa1, v2);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 3][0], o_acc[d4 * 4 + 3][1],
                                        o_acc[d4 * 4 + 3][2], o_acc[d4 * 4 + 3][3], pa0, pa1, v3);
                }
            }
        }
        __syncthreads();
    }

    // ---- Phase 6: Epilogue Normalization & Optional Natural-Log ml_out ----
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const int ep_r_hi     = (tid >> 5) * 16 + ((tid & 31) >> 2);
    const int ep_r_lo     = ep_r_hi + 8;
    const int t           = tid & 3;
    const int ep_q_tok0   = ((int) gridDim.x - 1 - (int) blockIdx.x) * TOK_PER_CTA;
    const int ep_q_tok_hi = ep_q_tok0 + (ep_r_hi / GQA);
    const int ep_q_tok_lo = ep_q_tok0 + (ep_r_lo / GQA);
    if (ep_q_tok_hi < p.N_q) {
        const int hd_hi = kv_h * GQA + (ep_r_hi % GQA);
        float* dst_hi = p.O + ((size_t) ep_q_tok_hi * p.n_head + hd_hi) * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst_hi[dt * 8 + 2 * t + 0] = o_acc[dt][0] * inv_hi;
            dst_hi[dt * 8 + 2 * t + 1] = o_acc[dt][1] * inv_hi;
        }
        if (p.ml_out && t == 0) {
            const size_t hidx = (size_t) ep_q_tok_hi * p.n_head + hd_hi;
            p.ml_out[hidx * 2 + 0] = (m_hi > -1e30f) ? (m_hi * kLn2) : -INFINITY;
            p.ml_out[hidx * 2 + 1] = l_hi;
        }
    }
    if (ep_q_tok_lo < p.N_q) {
        const int hd_lo = kv_h * GQA + (ep_r_lo % GQA);
        float* dst_lo = p.O + ((size_t) ep_q_tok_lo * p.n_head + hd_lo) * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst_lo[dt * 8 + 2 * t + 0] = o_acc[dt][2] * inv_lo;
            dst_lo[dt * 8 + 2 * t + 1] = o_acc[dt][3] * inv_lo;
        }
        if (p.ml_out && t == 0) {
            const size_t hidx = (size_t) ep_q_tok_lo * p.n_head + hd_lo;
            p.ml_out[hidx * 2 + 0] = (m_lo > -1e30f) ? (m_lo * kLn2) : -INFINITY;
            p.ml_out[hidx * 2 + 1] = l_lo;
        }
    }
}

// ============================================================================
// Kernel B: QSA Sparse Q8_0 FlashAttention (rows > 16, G in [1..8], D in {64, 128, 256})
//   - Grid: (rows, kv_heads), Block: 128 threads (4 warps x 8 keys = Bc=32 keys/step)
//   - Q[8, D] staged in registers q_reg[C16][2] via ldmatrix.x2 (only top 8 rows active)
//   - Zero-I2F load of K/V into 16 KiB s_KV, LDSM.M88.2 / LDSM.MT88.4 + HMMA.1688.F32.F16
//   - 4-warp online merge in 2 halves of D/2 inside s_KV -> 0 extra HBM workspace!
// ============================================================================
template <int D, bool HYBRID_UVA = false, bool RK4V4 = false>
__global__ void __launch_bounds__(128, (D == 256) ? 2 : 3)
fattn_q8_fp16tc_qsa_sm75_kernel(FattnQsaParams p) {
    static_assert(D == 64 || D == 128 || D == 256);
    constexpr int Bc  = 32;
    constexpr int NT  = 128;
    constexpr int C16 = D / 16;  // 4, 8, or 16
    constexpr int DT  = D / 8;   // 8, 16, or 32
    constexpr int DT4 = DT / 4;  // 2, 4, or 8

    extern __shared__ uint8_t smem_raw[];
    __half* s_KV = reinterpret_cast<__half*>(smem_raw);  // [32 * D] half (<= 16 KiB)
    __shared__ int   s_cell[Bc];
    __shared__ float s_wm[4][8];
    __shared__ float s_wl[4][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7 (query head index within G)
    const int t    = lane & 3;   // 0..3

    const int qi    = blockIdx.x;
    const int kv_h  = blockIdx.y;
    const int n_ids = p.sel_count[qi];

    // 1. Load Q[G, D] (padded to 8 rows) into XOR-swizzled s_KV, then stage into q_reg[C16][2]
    constexpr int Q_CHUNKS = (8 * D) / 4;
    for (int idx = tid; idx < Q_CHUNKS; idx += NT) {
        const int r  = (idx * 4) / D;
        const int d0 = (idx * 4) % D;
        float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < p.G) {
            qv = *reinterpret_cast<const float4*>(p.Q + ((size_t) qi * p.n_head + (size_t) kv_h * p.G + r) * D + d0);
        }
        const int c8_swz = (d0 >> 3) ^ r;
        __half2* dst = reinterpret_cast<__half2*>(s_KV + r * D + c8_swz * 8 + (d0 & 4));
        dst[0] = __float22half2_rn(make_float2(qv.x, qv.y));
        dst[1] = __float22half2_rn(make_float2(qv.z, qv.w));
    }
    __syncthreads();

    uint32_t q_reg[C16][2];
    const int q_ld_r   = lane & 7;
    const int q_ld_sub = (lane >> 3) & 1;
#pragma unroll
    for (int c16 = 0; c16 < C16; ++c16) {
        const int qc8 = (c16 * 2 + q_ld_sub) ^ q_ld_r;
        ldmatrix_x2_b16(q_reg[c16][0], q_reg[c16][1], s_KV + q_ld_r * D + qc8 * 8);
    }
    __syncthreads();

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float o_acc[DT][2];
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) { o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; }

    const int vt_r = lane & 7;
    const int vt_m = lane >> 3;
    int hot_lo = 0;
    if constexpr (HYBRID_UVA) {
        const long long cur_pos = p.at ? *p.at : p.pos;
        const long long lo = cur_pos + (long long) p.hot_margin - (long long) (p.ring_mask + 1);
        hot_lo = (lo > 0) ? (int) lo : 0;
    }

    for (int c0 = 0; c0 < n_ids; c0 += Bc) {
        if (tid < Bc) {
            const int c = c0 + tid;
            int cell = (c < n_ids) ? p.sel_ids[(size_t) qi * p.sel_cap + c] : -1;
            if constexpr (!HYBRID_UVA) {
                if (cell >= 0 && p.ring_mask) cell &= p.ring_mask;
            }
            s_cell[tid] = cell;
        }
        __syncthreads();

        // Phase 1: Zero-I2F Q8_0 / rk4v4 -> FP16 Unpack of K[Bc=32, D]
        load_q8_sparse_tile_to_f16_smem<D, Bc, NT, HYBRID_UVA, RK4V4, true>(
            p.Kc, p.Ks, p.k_kv_stride, p.k_sc_stride, p.hKc, p.hKs, p.h_k_kv_stride, p.h_k_sc_stride,
            kv_h, p.ring_mask, hot_lo, s_cell, s_KV, tid);
        __syncthreads();

        const int w_k0 = warp * 8;
        const bool active = (c0 + w_k0 < n_ids);
        uint32_t pa0 = 0u;

        if (active) {
            // Phase 2: QK^T (8 keys for this warp via LDSM.x2 + HMMA.1688.F32.F16)
            float s0 = 0.0f, s1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
#pragma unroll
            for (int c16 = 0; c16 < C16; ++c16) {
                uint32_t k0, k1;
                const int kr  = w_k0 + q_ld_r;
                const int kc8 = (c16 * 2 + q_ld_sub) ^ (kr & 7);
                ldmatrix_x2_b16(k0, k1, s_KV + kr * D + kc8 * 8);
                mma_m16n8k8_f32_f16(s0, s1, z2, z3, q_reg[c16][0], 0u, k0);
                mma_m16n8k8_f32_f16(s0, s1, z2, z3, q_reg[c16][1], 0u, k1);
            }

            // Phase 3: Online FP32 Softmax (per-warp local!)
            const int gk0 = c0 + w_k0 + 2 * t;
            s0 = (gk0 + 0 < n_ids) ? (s0 * p.scale_log2e) : -INFINITY;
            s1 = (gk0 + 1 < n_ids) ? (s1 * p.scale_log2e) : -INFINITY;
            float m_loc = fmaxf(s0, s1);
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 2));
            const float m_new = fmaxf(m_acc, m_loc);
            if (m_new > -1e30f) {
                const float alpha = (m_acc > -1e30f) ? exp2f(m_acc - m_new) : 0.0f;
                const float p0 = exp2f(s0 - m_new);
                const float p1 = exp2f(s1 - m_new);
                float l_loc = p0 + p1;
                l_loc += __shfl_xor_sync(0xffffffffu, l_loc, 1);
                l_loc += __shfl_xor_sync(0xffffffffu, l_loc, 2);
                l_acc = l_acc * alpha + l_loc;
                m_acc = m_new;
                pa0 = pack_f2_to_h2(p0, p1);
#pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                }
            }
        }

        // Phase 4: Zero-I2F Q8_0 / rk4v4 -> FP16 Unpack of V[Bc=32, D]
        __syncthreads();
        load_q8_sparse_tile_to_f16_smem<D, Bc, NT, HYBRID_UVA, RK4V4, false>(
            p.Vc, p.Vs, p.v_kv_stride, p.v_sc_stride, p.hVc, p.hVs, p.h_v_kv_stride, p.h_v_sc_stride,
            kv_h, p.ring_mask, hot_lo, s_cell, s_KV, tid);
        __syncthreads();

        // Phase 5: Hardware Transpose LDSM.MT88.4(V^T) + HMMA.1688.F32.F16
        if (active) {
            const int vr = w_k0 + vt_r;
#pragma unroll
            for (int d4 = 0; d4 < DT4; ++d4) {
                uint32_t v0, v1, v2, v3;
                const int vc8 = (d4 * 4 + vt_m) ^ (vr & 7);
                ldmatrix_x4_trans_b16(v0, v1, v2, v3, s_KV + vr * D + vc8 * 8);
                float z2 = 0.0f, z3 = 0.0f;
                mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 0][0], o_acc[d4 * 4 + 0][1], z2, z3, pa0, 0u, v0);
                mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 1][0], o_acc[d4 * 4 + 1][1], z2, z3, pa0, 0u, v1);
                mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 2][0], o_acc[d4 * 4 + 2][1], z2, z3, pa0, 0u, v2);
                mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 3][0], o_acc[d4 * 4 + 3][1], z2, z3, pa0, 0u, v3);
            }
        }
        __syncthreads();
    }

    // 4-warp online merge in 2 halves of D/2 inside s_KV (exact fit: 4 * 8 * (D/2) * 4B = 16,384 B for D=256!)
    if (t == 0) { s_wm[warp][g] = m_acc; s_wl[warp][g] = l_acc; }
    __syncthreads();

    float* s_o = reinterpret_cast<float*>(s_KV);
    const float m_tot   = fmaxf(fmaxf(s_wm[0][g], s_wm[1][g]), fmaxf(s_wm[2][g], s_wm[3][g]));
    const float w_scale = (m_acc > -1e30f && m_tot > -1e30f) ? exp2f(m_acc - m_tot) : 0.0f;

    float l_tot = 0.0f;
    if (m_tot > -1e30f) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_wm[w][g] > -1e30f) l_tot += s_wl[w][g] * exp2f(s_wm[w][g] - m_tot);
        }
    }
    const float inv_l = (l_tot > 0.f) ? (1.0f / l_tot) : 0.0f;

    constexpr int HALF_D  = D / 2;
    constexpr int HALF_DT = DT / 2;
    float* out_base = (g < p.G) ? (p.out + ((size_t) qi * p.n_head + (size_t) kv_h * p.G + g) * D) : nullptr;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float* s_half = s_o + warp * (8 * HALF_D);
#pragma unroll
        for (int dt = 0; dt < HALF_DT; ++dt) {
            const int d_off = dt * 8 + 2 * t;
            s_half[g * HALF_D + d_off + 0] = o_acc[half * HALF_DT + dt][0] * w_scale;
            s_half[g * HALF_D + d_off + 1] = o_acc[half * HALF_DT + dt][1] * w_scale;
        }
        __syncthreads();
        if (warp == 0 && out_base != nullptr) {
#pragma unroll
            for (int dt = 0; dt < HALF_DT; ++dt) {
                const int d_off = dt * 8 + 2 * t;
                const float v0 = (s_o[0 * 8 * HALF_D + g * HALF_D + d_off + 0] +
                                  s_o[1 * 8 * HALF_D + g * HALF_D + d_off + 0]) +
                                 (s_o[2 * 8 * HALF_D + g * HALF_D + d_off + 0] +
                                  s_o[3 * 8 * HALF_D + g * HALF_D + d_off + 0]);
                const float v1 = (s_o[0 * 8 * HALF_D + g * HALF_D + d_off + 1] +
                                  s_o[1 * 8 * HALF_D + g * HALF_D + d_off + 1]) +
                                 (s_o[2 * 8 * HALF_D + g * HALF_D + d_off + 1] +
                                  s_o[3 * 8 * HALF_D + g * HALF_D + d_off + 1]);
                out_base[half * HALF_D + d_off + 0] = v0 * inv_l;
                out_base[half * HALF_D + d_off + 1] = v1 * inv_l;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel C (Shale v0.4 Milestone 1): Multi-Token Block-Union QSA FlashAttention
//   - Groups T_GRP in {8, 16} consecutive query tokens into one CTA (Br = T_GRP * GQA)
//   - 1-warp-per-group exact k-way merge with 32-cell & 4-cell contiguous-run fast paths
//     into existing dead score_ scratch (0 extra VRAM, sub-sliced so overflow is impossible)
//   - Full 16-row HMMA.1688.F32.F16 utilization (zero wasted half-tiles) + 6x-10x fewer
//     Q8_0 KV HBM/L2 loads + uniform per-warp empty-tile skipping (0 wasted HMMA)
//   - Guarded by STRATA_PF_QSA_UNION (default 1 => T_GRP=16; 8 => T_GRP=8; 0 => off)
// ============================================================================
int qsa_union_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_PF_QSA_UNION");
        if (v == nullptr || v[0] == '\0') return 8;
        const int x = std::atoi(v);
        if (x <= 0) return 0;
        if (x == 4) return 4;
        if (x == 16) return 16;
        return 8;
    }();
    return mode;
}

int fattn_m14_opt_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_PF_M14_OPT");
        if (v == nullptr || v[0] == '\0') return 7;   // bit0=moe_dx_f16, bit1=moe_gu_f16, bit2=qsa_union_m14_dual_kv
        const int x = std::atoi(v);
        return x <= 0 ? 0 : x;
    }();
    return mask;
}

template <int T_GRP>
__global__ void __launch_bounds__(256, 4)
qsa_build_union_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                       const int32_t* __restrict__ sel_count, int rows,
                       int32_t* __restrict__ u_cells, uint16_t* __restrict__ u_masks,
                       int32_t* __restrict__ u_counts, int u_cap) {
    static_assert(T_GRP == 4 || T_GRP == 8 || T_GRP == 16);
    using MaskT = typename std::conditional<(T_GRP <= 8), uint8_t, uint16_t>::type;
    constexpr int WIN       = (T_GRP <= 8) ? 16384 : 8192;  // 16 KiB SMEM => 4 CTAs/SM on sm_75
    constexpr int kBmBytes  = WIN * (int) sizeof(MaskT);
    constexpr int N_WARPS   = 8;

    __shared__ __align__(16) MaskT s_bm[WIN];
    __shared__ int s_n[T_GRP];
    __shared__ int s_p0[T_GRP];
    __shared__ int s_p1[T_GRP];
    __shared__ int s_woff[N_WARPS];
    __shared__ int s_w0;
    __shared__ int s_wlen;
    __shared__ int s_maxc;
    __shared__ int s_out_base;

    const int g    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g0   = g * T_GRP;

    // 1. Load token lengths & global max cell across the group (Warp-0 only)
    if (warp == 0) {
        int n_t = 0;
        int last_c = -1;
        if (lane < T_GRP) {
            n_t = (g0 + lane < rows) ? sel_count[g0 + lane] : 0;
            s_n[lane]  = n_t;
            s_p0[lane] = 0;
            if (n_t > 0) last_c = sel_ids[(size_t) (g0 + lane) * sel_cap + (n_t - 1)];
        }
        int mx = last_c;
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        if constexpr (T_GRP > 8) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        if (lane == 0) {
            s_maxc     = mx;
            s_out_base = 0;
        }
    }
    __syncthreads();

    int32_t*  out_cells = u_cells + (size_t) g * u_cap;
    uint16_t* out_masks = u_masks + (size_t) g * u_cap;
    const int maxc = s_maxc;

    while (true) {
        // 2. Warp-0 picks next active window [w0, w0 + wlen) skipping empty gaps & sets per-token [p0, p1)
        if (warp == 0) {
            int cur_c = 0x7fffffff;
            int p0 = 0, n_t = 0;
            const int32_t* base = nullptr;
            if (lane < T_GRP) {
                p0  = s_p0[lane];
                n_t = s_n[lane];
                if (p0 < n_t) {
                    base  = sel_ids + (size_t) (g0 + lane) * sel_cap;
                    cur_c = base[p0];
                }
            }
            int mn = cur_c;
            mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
            mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
            mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 4));
            if constexpr (T_GRP > 8) mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 8));
            mn = __shfl_sync(0xffffffffu, mn, 0);

            if (mn == 0x7fffffff) {
                if (lane == 0) s_w0 = -1;
            } else {
                const int w0   = mn & ~3;
                const int wend = min(w0 + WIN, maxc + 1);
                if (lane == 0) {
                    s_w0   = w0;
                    s_wlen = wend - w0;
                }
                if (lane < T_GRP) {
                    int p1 = p0;
                    if (p0 < n_t && cur_c < wend) {
                        if (base[n_t - 1] < wend) {
                            p1 = n_t;  // O(1) fast path: hits 100% for <= 16K context
                        } else {
                            int l = p0, r = n_t;
                            while (l < r) {
                                const int mid = (l + r) >> 1;
                                if (base[mid] < wend) l = mid + 1;
                                else r = mid;
                            }
                            p1 = l;
                        }
                    }
                    s_p1[lane] = p1;
                }
            }
        }
        __syncthreads();

        const int w0 = s_w0;
        if (w0 < 0) break;
        const int wlen = s_wlen;

        // 3. Vectorized 128-bit zero-clear of active SMEM bitmap region
        const int clear_u4 = (wlen * (int) sizeof(MaskT) + 15) >> 4;
        uint4* bm_u4 = reinterpret_cast<uint4*>(s_bm);
        for (int i = tid; i < clear_u4; i += 256) {
            bm_u4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // 4. Atomics-free, 100% coalesced per-token scatter (unique cells per token => zero race!)
        for (int t = 0; t < T_GRP; ++t) {
            const int p0 = s_p0[t];
            const int p1 = s_p1[t];
            if (p0 < p1) {
                const int32_t* base = sel_ids + (size_t) (g0 + t) * sel_cap;
                const MaskT bit = (MaskT) (1u << t);
                for (int i = p0 + tid; i < p1; i += 256) {
                    s_bm[base[i] - w0] |= bit;
                }
                __syncthreads();
            }
        }

        // Advance cursors for next window (if any)
        if (tid < T_GRP) s_p0[tid] = s_p1[tid];

        // 5. Pass 1: 8-warp contiguous slice count using 32-bit packed SMEM loads
        const int slice = (((wlen + N_WARPS - 1) / N_WARPS) + 3) & ~3;
        const int ws    = warp * slice;
        const int we    = min(ws + slice, wlen);
        int local_cnt   = 0;

        if (ws < we) {
            constexpr int kPerWord = (int) (4 / sizeof(MaskT));
            const int w_words_start = ws / kPerWord;
            const int w_words_full  = we / kPerWord;
            const uint32_t* bm_u32  = reinterpret_cast<const uint32_t*>(s_bm);
            for (int wi = w_words_start + lane; wi < w_words_full; wi += 32) {
                const uint32_t word = bm_u32[wi];
                if (word != 0u) {
                    if constexpr (T_GRP <= 8) {
                        local_cnt += ((word & 0x000000ffu) != 0u)
                                   + ((word & 0x0000ff00u) != 0u)
                                   + ((word & 0x00ff0000u) != 0u)
                                   + ((word & 0xff000000u) != 0u);
                    } else {
                        local_cnt += ((word & 0x0000ffffu) != 0u)
                                   + ((word & 0xffff0000u) != 0u);
                    }
                }
            }
            const int tail_start = w_words_full * kPerWord;
            if (tail_start + lane < we) {
                local_cnt += (s_bm[tail_start + lane] != 0);
            }
        }
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, 16);
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, 8);
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, 4);
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, 2);
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, 1);
        if (lane == 0) s_woff[warp] = local_cnt;
        __syncthreads();

        // 6. Warp-0 exclusive prefix sum over 8 warps
        const int base_out = s_out_base;
        if (warp == 0) {
            const int c = (lane < N_WARPS) ? s_woff[lane] : 0;
            int inc = c;
#pragma unroll
            for (int d = 1; d < N_WARPS; d <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, inc, d);
                if (lane >= d) inc += v;
            }
            if (lane < N_WARPS) s_woff[lane] = base_out + (inc - c);
            if (lane == N_WARPS - 1) s_out_base = base_out + inc;
        }
        __syncthreads();

        // 7. Pass 2: 8-warp coalesced ascending emit with 1-inst empty-32 skip
        if (ws < we && local_cnt > 0) {
            int dst_cur = s_woff[warp];
            const uint32_t lt_mask = (1u << lane) - 1u;
            for (int b = ws; b < we; b += 32) {
                const int idx = b + lane;
                const MaskT m = (idx < we) ? s_bm[idx] : (MaskT) 0;
                const uint32_t hit = __ballot_sync(0xffffffffu, m != 0);
                if (hit == 0u) continue;
                if (m != 0) {
                    const int dst = dst_cur + __popc(hit & lt_mask);
                    out_cells[dst] = w0 + idx;
                    out_masks[dst] = (uint16_t) m;
                }
                dst_cur += __popc(hit);
            }
        }
        __syncthreads();
    }

    if (tid == 0) u_counts[g] = s_out_base;
    (void) kBmBytes;
}

struct FattnQsaUnionParams {
    const float* Q;
    const int8_t* Kc;
    const uint16_t* Ks;
    const int8_t* Vc;
    const uint16_t* Vs;
    const int8_t* hKc;
    const uint16_t* hKs;
    const int8_t* hVc;
    const uint16_t* hVs;
    size_t k_kv_stride;
    size_t k_sc_stride;
    size_t v_kv_stride;
    size_t v_sc_stride;
    size_t h_k_kv_stride;
    size_t h_k_sc_stride;
    size_t h_v_kv_stride;
    size_t h_v_sc_stride;
    const int32_t* u_cells;
    const uint16_t* u_masks;
    const int32_t* u_counts;
    float* out;
    long long pos;
    const long long* at;
    int u_cap;
    int N_q;
    int n_head;
    int kv_heads;
    float scale_log2e;
    int ring_mask;
    int hot_margin;
};

template <int D, int GQA, int BR, int Bc, bool HYBRID_UVA = false, bool RK4V4 = false>
__global__ void __launch_bounds__((BR / 16) * 32, 1)
fattn_q8_fp16tc_qsa_union_sm75_kernel(FattnQsaUnionParams p) {
    static_assert(D == 64 || D == 128 || D == 256);
    static_assert(GQA == 4 || GQA == 8);
    static_assert(BR == 64 || BR == 128);
    static_assert(Bc == 32 || Bc == 64);
    static_assert(BR >= Bc);
    constexpr int NT          = (BR / 16) * 32;  // 128 (BR=64) or 256 (BR=128)
    constexpr int TOK_PER_CTA = BR / GQA;        // 8 or 16
    constexpr int TOK_PER_WARP = 16 / GQA;       // 2 (GQA=8) or 4 (GQA=4)
    constexpr int C16         = D / 16;
    constexpr int NC          = Bc / 8;
    constexpr int NC2         = NC / 2;
    constexpr int DT          = D / 8;
    constexpr int DT4         = DT / 4;

    extern __shared__ uint8_t smem_raw[];
    __half* s_KV = reinterpret_cast<__half*>(smem_raw);
    __shared__ int      s_cell[Bc];
    __shared__ uint16_t s_mask[Bc];
    __shared__ uint32_t s_tile_or;

    const int tid    = threadIdx.x;
    const int grp    = blockIdx.x;
    const int kv_h   = blockIdx.y;
    const int q_tok0 = grp * TOK_PER_CTA;
    const int n_union = p.u_counts[grp];

    // 1. Load Q[BR, D] ONCE into per-warp registers q_reg[C16][4] via s_KV staging + ldmatrix.x4
    uint32_t q_reg[C16][4];
    constexpr int Q_PASSES       = BR / Bc;
    constexpr int WARPS_PER_PASS = Bc / 16;
    for (int pass = 0; pass < Q_PASSES; ++pass) {
        const int r_base = pass * Bc;
        constexpr int CHUNKS = (Bc * D) / 4;
        for (int idx = tid; idx < CHUNKS; idx += NT) {
            const int rl  = (idx * 4) / D;
            const int d0  = (idx * 4) % D;
            const int r   = r_base + rl;
            const int tok = q_tok0 + (r / GQA);
            const int hd  = kv_h * GQA + (r % GQA);
            float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok < p.N_q) {
                qv = *reinterpret_cast<const float4*>(p.Q + ((size_t) tok * p.n_head + hd) * D + d0);
            }
            const int c8_swz = (d0 >> 3) ^ (rl & 7);
            __half2* dst = reinterpret_cast<__half2*>(s_KV + rl * D + c8_swz * 8 + (d0 & 4));
            dst[0] = __float22half2_rn(make_float2(qv.x, qv.y));
            dst[1] = __float22half2_rn(make_float2(qv.z, qv.w));
        }
        __syncthreads();
        const int warp = tid >> 5;
        if (warp >= pass * WARPS_PER_PASS && warp < (pass + 1) * WARPS_PER_PASS) {
            const int rl0    = (warp - pass * WARPS_PER_PASS) * 16;
            const int ld_r   = tid & 15;
            const int ld_sub = (tid & 31) >> 4;
#pragma unroll
            for (int c16 = 0; c16 < C16; ++c16) {
                const int qc8 = (c16 * 2 + ld_sub) ^ (ld_r & 7);
                ldmatrix_x4_b16(q_reg[c16][0], q_reg[c16][1], q_reg[c16][2], q_reg[c16][3],
                                s_KV + (rl0 + ld_r) * D + qc8 * 8);
            }
        }
        __syncthreads();
    }

    float m_hi = -INFINITY, m_lo = -INFINITY;
    float l_hi = 0.0f,      l_lo = 0.0f;
    float o_acc[DT][4];
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    int hot_lo = 0;
    if constexpr (HYBRID_UVA) {
        const long long cur_pos = p.at ? *p.at : p.pos;
        const long long lo = cur_pos + (long long) p.hot_margin - (long long) (p.ring_mask + 1);
        hot_lo = (lo > 0) ? (int) lo : 0;
    }

    const int32_t*  g_cells = p.u_cells + (size_t) grp * p.u_cap;
    const uint16_t* g_masks = p.u_masks + (size_t) grp * p.u_cap;

    const int warp = tid >> 5;
    const uint32_t w_bits = (((1u << TOK_PER_WARP) - 1u) << (warp * TOK_PER_WARP));
    const int r_hi = warp * 16 + ((tid & 31) >> 2);
    const int r_lo = r_hi + 8;
    const uint32_t bit_hi = 1u << (r_hi / GQA);
    const uint32_t bit_lo = 1u << (r_lo / GQA);
    const int t = tid & 3;

    for (int c0 = 0; c0 < n_union; c0 += Bc) {
        if (tid < 32) {
            uint32_t m_or = 0u;
#pragma unroll
            for (int s = 0; s < Bc; s += 32) {
                const int kl = s + tid;
                const int c  = c0 + kl;
                int cell = -1;
                uint16_t msk = 0u;
                if (c < n_union) {
                    cell = g_cells[c];
                    msk  = g_masks[c];
                    if constexpr (!HYBRID_UVA) {
                        if (cell >= 0 && p.ring_mask) cell &= p.ring_mask;
                    }
                }
                s_cell[kl] = cell;
                s_mask[kl] = msk;
                m_or |= (uint32_t) msk;
            }
            m_or |= __shfl_xor_sync(0xffffffffu, m_or, 16);
            m_or |= __shfl_xor_sync(0xffffffffu, m_or, 8);
            m_or |= __shfl_xor_sync(0xffffffffu, m_or, 4);
            m_or |= __shfl_xor_sync(0xffffffffu, m_or, 2);
            m_or |= __shfl_xor_sync(0xffffffffu, m_or, 1);
            if (tid == 0) s_tile_or = m_or;
        }
        __syncthreads();

        // Phase 1: Cooperative Zero-I2F Q8_0 / rk4v4 -> FP16 Unpack of K[Bc, D]
        load_q8_sparse_tile_to_f16_smem<D, Bc, NT, HYBRID_UVA, RK4V4, true>(
            p.Kc, p.Ks, p.k_kv_stride, p.k_sc_stride, p.hKc, p.hKs, p.h_k_kv_stride, p.h_k_sc_stride,
            kv_h, p.ring_mask, hot_lo, s_cell, s_KV, tid);
        __syncthreads();

        const bool warp_active = ((s_tile_or & w_bits) != 0u);
        uint32_t p_reg[NC][2];

        if (warp_active) {
            // Phase 2: Full 16-row HMMA.1688.F32.F16 QK^T
            float s_acc[NC][4];
#pragma unroll
            for (int nt = 0; nt < NC; ++nt) {
                s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
                s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
            }
            const int ld_r   = tid & 15;
            const int ld_sub = (tid & 31) >> 4;
#pragma unroll
            for (int c16 = 0; c16 < C16; ++c16) {
                const uint32_t qa0 = q_reg[c16][0], qa1 = q_reg[c16][1];
                const uint32_t qb0 = q_reg[c16][2], qb1 = q_reg[c16][3];
#pragma unroll
                for (int nt2 = 0; nt2 < NC2; ++nt2) {
                    uint32_t k00, k10, k01, k11;
                    const int kr  = nt2 * 16 + ld_r;
                    const int kc8 = (c16 * 2 + ld_sub) ^ (kr & 7);
                    ldmatrix_x4_b16(k00, k10, k01, k11, s_KV + kr * D + kc8 * 8);

                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 0][0], s_acc[nt2 * 2 + 0][1],
                                        s_acc[nt2 * 2 + 0][2], s_acc[nt2 * 2 + 0][3], qa0, qa1, k00);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], qa0, qa1, k10);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 0][0], s_acc[nt2 * 2 + 0][1],
                                        s_acc[nt2 * 2 + 0][2], s_acc[nt2 * 2 + 0][3], qb0, qb1, k01);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], qb0, qb1, k11);
                }
            }

            // Phase 3: Exact Per-Token Masked Online FP32 Softmax
            float m_hi_loc = -INFINITY, m_lo_loc = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NC; ++nt) {
                const uint32_t m0 = (uint32_t) s_mask[nt * 8 + 2 * t + 0];
                const uint32_t m1 = (uint32_t) s_mask[nt * 8 + 2 * t + 1];
                s_acc[nt][0] = (m0 & bit_hi) ? (s_acc[nt][0] * p.scale_log2e) : -INFINITY;
                s_acc[nt][1] = (m1 & bit_hi) ? (s_acc[nt][1] * p.scale_log2e) : -INFINITY;
                s_acc[nt][2] = (m0 & bit_lo) ? (s_acc[nt][2] * p.scale_log2e) : -INFINITY;
                s_acc[nt][3] = (m1 & bit_lo) ? (s_acc[nt][3] * p.scale_log2e) : -INFINITY;
                m_hi_loc = fmaxf(m_hi_loc, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                m_lo_loc = fmaxf(m_lo_loc, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 1));
            m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 2));
            m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 1));
            m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 2));

            const float m_hi_new = fmaxf(m_hi, m_hi_loc);
            const float m_lo_new = fmaxf(m_lo, m_lo_loc);
            const float a_hi = (m_hi > -1e30f && m_hi_new > -1e30f) ? exp2f(m_hi - m_hi_new) : 0.0f;
            const float a_lo = (m_lo > -1e30f && m_lo_new > -1e30f) ? exp2f(m_lo - m_lo_new) : 0.0f;

            float l_hi_loc = 0.0f, l_lo_loc = 0.0f;
#pragma unroll
            for (int nt = 0; nt < NC; ++nt) {
                const float p0 = (m_hi_new > -1e30f) ? exp2f(s_acc[nt][0] - m_hi_new) : 0.0f;
                const float p1 = (m_hi_new > -1e30f) ? exp2f(s_acc[nt][1] - m_hi_new) : 0.0f;
                const float p2 = (m_lo_new > -1e30f) ? exp2f(s_acc[nt][2] - m_lo_new) : 0.0f;
                const float p3 = (m_lo_new > -1e30f) ? exp2f(s_acc[nt][3] - m_lo_new) : 0.0f;
                l_hi_loc += p0 + p1;
                l_lo_loc += p2 + p3;
                p_reg[nt][0] = pack_f2_to_h2(p0, p1);
                p_reg[nt][1] = pack_f2_to_h2(p2, p3);
            }
            l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 1);
            l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 2);
            l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 1);
            l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 2);

            l_hi = l_hi * a_hi + l_hi_loc;
            l_lo = l_lo * a_lo + l_lo_loc;
            m_hi = m_hi_new;
            m_lo = m_lo_new;
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                o_acc[dt][0] *= a_hi; o_acc[dt][1] *= a_hi;
                o_acc[dt][2] *= a_lo; o_acc[dt][3] *= a_lo;
            }
        }

        // Phase 4: Cooperative Zero-I2F Q8_0 / rk4v4 -> FP16 Unpack of V[Bc, D]
        __syncthreads();
        load_q8_sparse_tile_to_f16_smem<D, Bc, NT, HYBRID_UVA, RK4V4, false>(
            p.Vc, p.Vs, p.v_kv_stride, p.v_sc_stride, p.hVc, p.hVs, p.h_v_kv_stride, p.h_v_sc_stride,
            kv_h, p.ring_mask, hot_lo, s_cell, s_KV, tid);
        __syncthreads();

        // Phase 5: Hardware Transpose LDSM.MT88.4(V^T) + Full 16-row HMMA.1688.F32.F16
        if (warp_active) {
            const int vt_r = tid & 7;
            const int vt_m = (tid & 31) >> 3;
#pragma unroll
            for (int ks = 0; ks < NC; ++ks) {
                const uint32_t pa0 = p_reg[ks][0];
                const uint32_t pa1 = p_reg[ks][1];
                const int vr = ks * 8 + vt_r;
#pragma unroll
                for (int d4 = 0; d4 < DT4; ++d4) {
                    uint32_t v0, v1, v2, v3;
                    const int vc8 = (d4 * 4 + vt_m) ^ (vr & 7);
                    ldmatrix_x4_trans_b16(v0, v1, v2, v3, s_KV + vr * D + vc8 * 8);

                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 0][0], o_acc[d4 * 4 + 0][1],
                                        o_acc[d4 * 4 + 0][2], o_acc[d4 * 4 + 0][3], pa0, pa1, v0);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 1][0], o_acc[d4 * 4 + 1][1],
                                        o_acc[d4 * 4 + 1][2], o_acc[d4 * 4 + 1][3], pa0, pa1, v1);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 2][0], o_acc[d4 * 4 + 2][1],
                                        o_acc[d4 * 4 + 2][2], o_acc[d4 * 4 + 2][3], pa0, pa1, v2);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 3][0], o_acc[d4 * 4 + 3][1],
                                        o_acc[d4 * 4 + 3][2], o_acc[d4 * 4 + 3][3], pa0, pa1, v3);
                }
            }
        }
        __syncthreads();
    }

    // Phase 6: Epilogue Normalization (Direct register write, zero SMEM merge)
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const int ep_q_tok_hi = q_tok0 + (r_hi / GQA);
    const int ep_q_tok_lo = q_tok0 + (r_lo / GQA);
    if (ep_q_tok_hi < p.N_q) {
        const int hd_hi = kv_h * GQA + (r_hi % GQA);
        float* dst_hi = p.out + ((size_t) ep_q_tok_hi * p.n_head + hd_hi) * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst_hi[dt * 8 + 2 * t + 0] = o_acc[dt][0] * inv_hi;
            dst_hi[dt * 8 + 2 * t + 1] = o_acc[dt][1] * inv_hi;
        }
    }
    if (ep_q_tok_lo < p.N_q) {
        const int hd_lo = kv_h * GQA + (r_lo % GQA);
        float* dst_lo = p.out + ((size_t) ep_q_tok_lo * p.n_head + hd_lo) * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst_lo[dt * 8 + 2 * t + 0] = o_acc[dt][2] * inv_lo;
            dst_lo[dt * 8 + 2 * t + 1] = o_acc[dt][3] * inv_lo;
        }
    }
}

// M14 bit2/bit3: Turing sm_75 optimized QSA Union FlashAttention.
//   - Double-buffered s_cell/s_mask metadata (eliminates metadata barrier)
//   - Skip 0-ULP o_acc rescale when m_loc <= m (skips 128 FMULs on >85% of tiles)
//   - Per-half active check + hardware ex2.approx.ftz.f32 in Phase 3 online softmax
//   - __ldg coalesced Q8_0 unpack + float2 STG.64 epilogue
//   - DUAL_KV_SMEM=true (Bc=16): separates s_K[8 KiB] + s_V[8 KiB] = 16 KiB (still 2 CTAs/SM),
//     fusing K+V load into one pass and running QK^T -> Softmax -> PV with ZERO sync between them (2 syncs/tile).
// SHALE_V08_TP2_PHASE2D_PF10K_P1: Turing sm_75 full-rate 2x HMMA.1688.F16 helper (107.6 TFLOPS vs 53.8 TFLOPS FP32-acc)
__device__ __forceinline__ void mma_m16n8k8_f16_f16_p2d(
    uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(b0));
#else
    (void) d0; (void) d1; (void) a0; (void) a1; (void) b0;
#endif
}

template <int D, int GQA, int BR, int Bc, bool HYBRID_UVA = false, bool DUAL_KV_SMEM = false, bool RK4V4 = false>
__global__ void __launch_bounds__((BR / 16) * 32, 1)
fattn_q8_fp16tc_qsa_union_m14_sm75_kernel(FattnQsaUnionParams p) {
    static_assert(D == 256 && GQA == 8 && (BR == 32 || BR == 64));
    static_assert(Bc == 16 || Bc == 32);
    static_assert(!DUAL_KV_SMEM || Bc == 16);
    constexpr int NT           = (BR / 16) * 32;  // 128
    constexpr int TOK_PER_CTA  = BR / GQA;        // 8
    constexpr int TOK_PER_WARP = 16 / GQA;        // 2
    constexpr int C16          = D / 16;          // 16
    constexpr int NC           = Bc / 8;          // 2 (Bc=16) or 4 (Bc=32)
    constexpr int NC2          = NC / 2;          // 1 (Bc=16) or 2 (Bc=32)
    constexpr int DT           = D / 8;           // 32
    constexpr int DT4          = DT / 4;          // 8

    // SHALE_V08_TP2_PHASE2D_FATTN_0SPILL: park tail Q slices in SMEM to clear 255-reg spill (keeps 2 CTAs/SM <= 32 KiB SMEM)
    // SHALE_V08_TP2_PHASE2D_FATTN_0SPILL_V2: +4 regs freed on BR=64 DUAL_KV_SMEM (total SMEM 30,928 B <= 32 KiB, 2 CTAs/SM)
    constexpr int Q_REG_C16   = (BR == 32) ? 8 : (DUAL_KV_SMEM ? 9 : 10);
    constexpr int Q_SPILL_C16 = C16 - Q_REG_C16;
    extern __shared__ uint8_t smem_raw[];
    __half* s_K = reinterpret_cast<__half*>(smem_raw);
    __half* s_V = DUAL_KV_SMEM ? (s_K + Bc * D) : s_K;
    __shared__ int      s_cell[2][Bc];
    __shared__ uint16_t s_mask[2][Bc];
    __shared__ uint32_t s_tile_or[2];
    __shared__ uint4    s_qspill[Q_SPILL_C16][NT];

    const int tid     = threadIdx.x;
    const int grp     = blockIdx.x;
    const int kv_h    = blockIdx.y;
    const int q_tok0  = grp * TOK_PER_CTA;
    const int n_union = p.u_counts[grp];

    // 1. Load Q[64, 256] ONCE: first Q_REG_C16 slices in regs, tail Q_SPILL_C16 slices in s_qspill
    uint32_t q_reg[Q_REG_C16][4];
    constexpr int Q_STAGE_R      = 32;  // 16 KiB staging always available (s_K for Bc=32, s_K+s_V for Bc=16)
    constexpr int Q_PASSES       = BR / Q_STAGE_R;
    constexpr int WARPS_PER_PASS = Q_STAGE_R / 16;
    for (int pass = 0; pass < Q_PASSES; ++pass) {
        const int r_base = pass * Q_STAGE_R;
        constexpr int CHUNKS = (Q_STAGE_R * D) / 4;
        for (int idx = tid; idx < CHUNKS; idx += NT) {
            const int rl  = (idx * 4) / D;
            const int d0  = (idx * 4) % D;
            const int r   = r_base + rl;
            const int tok = q_tok0 + (r / GQA);
            const int hd  = kv_h * GQA + (r % GQA);
            float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok < p.N_q) {
                qv = __ldg(reinterpret_cast<const float4*>(p.Q + ((size_t) tok * p.n_head + hd) * D + d0));
            }
            const int c8_swz = (d0 >> 3) ^ (rl & 7);
            __half2* dst = reinterpret_cast<__half2*>(s_K + rl * D + c8_swz * 8 + (d0 & 4));
            dst[0] = __float22half2_rn(make_float2(qv.x, qv.y));
            dst[1] = __float22half2_rn(make_float2(qv.z, qv.w));
        }
        __syncthreads();
        const int warp = tid >> 5;
        if (warp >= pass * WARPS_PER_PASS && warp < (pass + 1) * WARPS_PER_PASS) {
            const int rl0    = (warp - pass * WARPS_PER_PASS) * 16;
            const int ld_r   = tid & 15;
            const int ld_sub = (tid & 31) >> 4;
#pragma unroll
            for (int c16 = 0; c16 < Q_REG_C16; ++c16) {
                const int qc8 = (c16 * 2 + ld_sub) ^ (ld_r & 7);
                ldmatrix_x4_b16(q_reg[c16][0], q_reg[c16][1], q_reg[c16][2], q_reg[c16][3],
                                s_K + (rl0 + ld_r) * D + qc8 * 8);
            }
#pragma unroll
            for (int c16 = Q_REG_C16; c16 < C16; ++c16) {
                uint32_t q0, q1, q2, q3;
                const int qc8 = (c16 * 2 + ld_sub) ^ (ld_r & 7);
                ldmatrix_x4_b16(q0, q1, q2, q3, s_K + (rl0 + ld_r) * D + qc8 * 8);
                s_qspill[c16 - Q_REG_C16][tid] = make_uint4(q0, q1, q2, q3);
            }
        }
        __syncthreads();
    }

    float m_hi = -INFINITY, m_lo = -INFINITY;
    float l_hi = 0.0f,      l_lo = 0.0f;
    float o_acc[DT][4];
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    int hot_lo = 0;
    if constexpr (HYBRID_UVA) {
        const long long cur_pos = p.at ? *p.at : p.pos;
        const long long lo = cur_pos + (long long) p.hot_margin - (long long) (p.ring_mask + 1);
        hot_lo = (lo > 0) ? (int) lo : 0;
    }

    const int warp = tid >> 5;
    const int t = tid & 3;

    auto load_meta = [&](int c_base, int slot) {
        if (tid < 32) {
            const int32_t*  g_cells = p.u_cells + (size_t) blockIdx.x * p.u_cap;
            const uint16_t* g_masks = p.u_masks + (size_t) blockIdx.x * p.u_cap;
            uint32_t m_or = 0u;
            if (tid < Bc) {
                const int c = c_base + tid;
                int cell = -1;
                uint16_t msk = 0u;
                if (c < n_union) {
                    cell = __ldg(g_cells + c);
                    msk  = __ldg(g_masks + c);
                    if constexpr (!HYBRID_UVA) {
                        if (cell >= 0 && p.ring_mask) cell &= p.ring_mask;
                    }
                }
                s_cell[slot][tid] = cell;
                s_mask[slot][tid] = msk;
                m_or = (uint32_t) msk;
            }
            m_or |= __shfl_xor_sync(0xffffffffu, m_or, 16);
            m_or |= __shfl_xor_sync(0xffffffffu, m_or, 8);
            m_or |= __shfl_xor_sync(0xffffffffu, m_or, 4);
            m_or |= __shfl_xor_sync(0xffffffffu, m_or, 2);
            m_or |= __shfl_xor_sync(0xffffffffu, m_or, 1);
            if (tid == 0) s_tile_or[slot] = m_or;
        }
    };

    int slot = 0;
    if (n_union > 0) {
        load_meta(0, 0);
        __syncthreads();
    }

    for (int c0 = 0; c0 < n_union; c0 += Bc) {
        const int next_c = c0 + Bc;
        const int next_slot = slot ^ 1;

        if constexpr (DUAL_KV_SMEM) {
            load_q8_sparse_kv_dual_to_f16_smem<D, Bc, NT, HYBRID_UVA, RK4V4>(
                p.Kc, p.Ks, p.Vc, p.Vs, p.k_kv_stride, p.k_sc_stride, p.v_kv_stride, p.v_sc_stride,
                p.hKc, p.hKs, p.hVc, p.hVs, p.h_k_kv_stride, p.h_k_sc_stride, p.h_v_kv_stride, p.h_v_sc_stride,
                kv_h, p.ring_mask, hot_lo, s_cell[slot], s_K, s_V, tid);
            if (next_c < n_union) load_meta(next_c, next_slot);
            __syncthreads();
        } else {
            load_q8_sparse_tile_ldg_to_f16_smem<D, Bc, NT, HYBRID_UVA, RK4V4, true>(
                p.Kc, p.Ks, p.k_kv_stride, p.k_sc_stride, p.hKc, p.hKs, p.h_k_kv_stride, p.h_k_sc_stride,
                kv_h, p.ring_mask, hot_lo, s_cell[slot], s_K, tid);
            __syncthreads();
        }

        const uint32_t w_bits_loc = (((1u << TOK_PER_WARP) - 1u) << (warp * TOK_PER_WARP));
        const bool warp_active = ((s_tile_or[slot] & w_bits_loc) != 0u);
        uint32_t p_reg[NC][2];

        if (warp_active) {
            uint32_t s_h2[NC][2];
#pragma unroll
            for (int nt = 0; nt < NC; ++nt) {
                s_h2[nt][0] = 0u;
                s_h2[nt][1] = 0u;
            }
            const int ld_r   = tid & 15;
            const int ld_sub = (tid & 31) >> 4;
            auto qk_c16 = [&](int c16, uint32_t qa0, uint32_t qa1, uint32_t qb0, uint32_t qb1) {
#pragma unroll
                for (int nt2 = 0; nt2 < NC2; ++nt2) {
                    uint32_t k00, k10, k01, k11;
                    const int kr  = nt2 * 16 + ld_r;
                    const int kc8 = (c16 * 2 + ld_sub) ^ (kr & 7);
                    ldmatrix_x4_b16(k00, k10, k01, k11, s_K + kr * D + kc8 * 8);

                    mma_m16n8k8_f16_f16_p2d(s_h2[nt2 * 2 + 0][0], s_h2[nt2 * 2 + 0][1], qa0, qa1, k00);
                    mma_m16n8k8_f16_f16_p2d(s_h2[nt2 * 2 + 1][0], s_h2[nt2 * 2 + 1][1], qa0, qa1, k10);
                    mma_m16n8k8_f16_f16_p2d(s_h2[nt2 * 2 + 0][0], s_h2[nt2 * 2 + 0][1], qb0, qb1, k01);
                    mma_m16n8k8_f16_f16_p2d(s_h2[nt2 * 2 + 1][0], s_h2[nt2 * 2 + 1][1], qb0, qb1, k11);
                }
            };
#pragma unroll
            for (int c16 = 0; c16 < Q_REG_C16; ++c16) {
                qk_c16(c16, q_reg[c16][0], q_reg[c16][1], q_reg[c16][2], q_reg[c16][3]);
            }
#pragma unroll
            for (int c16 = Q_REG_C16; c16 < C16; ++c16) {
                const uint4 qs = s_qspill[c16 - Q_REG_C16][tid];
                qk_c16(c16, qs.x, qs.y, qs.z, qs.w);
            }
            float s_acc[NC][4];
#pragma unroll
            for (int nt = 0; nt < NC; ++nt) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][0]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][1]));
                s_acc[nt][0] = f01.x; s_acc[nt][1] = f01.y;
                s_acc[nt][2] = f23.x; s_acc[nt][3] = f23.y;
            }

            const uint32_t bit_hi = 1u << (warp * 2);
            const uint32_t bit_lo = bit_hi << 1;
            float m_hi_loc = -INFINITY, m_lo_loc = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NC; ++nt) {
                const uint32_t m0 = (uint32_t) s_mask[slot][nt * 8 + 2 * t + 0];
                const uint32_t m1 = (uint32_t) s_mask[slot][nt * 8 + 2 * t + 1];
                s_acc[nt][0] = (m0 & bit_hi) ? (s_acc[nt][0] * p.scale_log2e) : -INFINITY;
                s_acc[nt][1] = (m1 & bit_hi) ? (s_acc[nt][1] * p.scale_log2e) : -INFINITY;
                s_acc[nt][2] = (m0 & bit_lo) ? (s_acc[nt][2] * p.scale_log2e) : -INFINITY;
                s_acc[nt][3] = (m1 & bit_lo) ? (s_acc[nt][3] * p.scale_log2e) : -INFINITY;
                m_hi_loc = fmaxf(m_hi_loc, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                m_lo_loc = fmaxf(m_lo_loc, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 1));
            m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 2));
            m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 1));
            m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 2));

            const bool hi_act = (m_hi_loc > -1e30f);
            const bool lo_act = (m_lo_loc > -1e30f);
            if (hi_act && m_hi_loc > m_hi) {
                const float a_hi = (m_hi > -1e30f) ? fast_exp2f(m_hi - m_hi_loc) : 0.0f;
                m_hi = m_hi_loc;
                l_hi *= a_hi;
#pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    o_acc[dt][0] *= a_hi;
                    o_acc[dt][1] *= a_hi;
                }
            }
            if (lo_act && m_lo_loc > m_lo) {
                const float a_lo = (m_lo > -1e30f) ? fast_exp2f(m_lo - m_lo_loc) : 0.0f;
                m_lo = m_lo_loc;
                l_lo *= a_lo;
#pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    o_acc[dt][2] *= a_lo;
                    o_acc[dt][3] *= a_lo;
                }
            }

            float l_hi_loc = 0.0f, l_lo_loc = 0.0f;
#pragma unroll
            for (int nt = 0; nt < NC; ++nt) {
                const float p0 = hi_act ? fast_exp2f(s_acc[nt][0] - m_hi) : 0.0f;
                const float p1 = hi_act ? fast_exp2f(s_acc[nt][1] - m_hi) : 0.0f;
                const float p2 = lo_act ? fast_exp2f(s_acc[nt][2] - m_lo) : 0.0f;
                const float p3 = lo_act ? fast_exp2f(s_acc[nt][3] - m_lo) : 0.0f;
                l_hi_loc += p0 + p1;
                l_lo_loc += p2 + p3;
                p_reg[nt][0] = pack_f2_to_h2(p0, p1);
                p_reg[nt][1] = pack_f2_to_h2(p2, p3);
            }
            l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 1);
            l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 2);
            l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 1);
            l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 2);
            l_hi += l_hi_loc;
            l_lo += l_lo_loc;
        }

        if constexpr (!DUAL_KV_SMEM) {
            __syncthreads();
            load_q8_sparse_tile_ldg_to_f16_smem<D, Bc, NT, HYBRID_UVA, RK4V4, false>(
                p.Vc, p.Vs, p.v_kv_stride, p.v_sc_stride, p.hVc, p.hVs, p.h_v_kv_stride, p.h_v_sc_stride,
                kv_h, p.ring_mask, hot_lo, s_cell[slot], s_V, tid);
            if (next_c < n_union) load_meta(next_c, next_slot);
            __syncthreads();
        }

        if (warp_active) {
            const int vt_r = tid & 7;
            const int vt_m = (tid & 31) >> 3;
#pragma unroll
            for (int d4 = 0; d4 < DT4; ++d4) {
                uint32_t pv0_0 = 0u, pv0_1 = 0u;
                uint32_t pv1_0 = 0u, pv1_1 = 0u;
                uint32_t pv2_0 = 0u, pv2_1 = 0u;
                uint32_t pv3_0 = 0u, pv3_1 = 0u;
#pragma unroll
                for (int ks = 0; ks < NC; ++ks) {
                    const uint32_t pa0 = p_reg[ks][0];
                    const uint32_t pa1 = p_reg[ks][1];
                    const int vr = ks * 8 + vt_r;
                    uint32_t v0, v1, v2, v3;
                    const int vc8 = (d4 * 4 + vt_m) ^ (vr & 7);
                    ldmatrix_x4_trans_b16(v0, v1, v2, v3, s_V + vr * D + vc8 * 8);

                    mma_m16n8k8_f16_f16_p2d(pv0_0, pv0_1, pa0, pa1, v0);
                    mma_m16n8k8_f16_f16_p2d(pv1_0, pv1_1, pa0, pa1, v1);
                    mma_m16n8k8_f16_f16_p2d(pv2_0, pv2_1, pa0, pa1, v2);
                    mma_m16n8k8_f16_f16_p2d(pv3_0, pv3_1, pa0, pa1, v3);
                }
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&pv0_0));
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&pv0_1));
                o_acc[d4 * 4 + 0][0] += a0.x; o_acc[d4 * 4 + 0][1] += a0.y;
                o_acc[d4 * 4 + 0][2] += b0.x; o_acc[d4 * 4 + 0][3] += b0.y;
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&pv1_0));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&pv1_1));
                o_acc[d4 * 4 + 1][0] += a1.x; o_acc[d4 * 4 + 1][1] += a1.y;
                o_acc[d4 * 4 + 1][2] += b1.x; o_acc[d4 * 4 + 1][3] += b1.y;
                const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&pv2_0));
                const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&pv2_1));
                o_acc[d4 * 4 + 2][0] += a2.x; o_acc[d4 * 4 + 2][1] += a2.y;
                o_acc[d4 * 4 + 2][2] += b2.x; o_acc[d4 * 4 + 2][3] += b2.y;
                const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&pv3_0));
                const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&pv3_1));
                o_acc[d4 * 4 + 3][0] += a3.x; o_acc[d4 * 4 + 3][1] += a3.y;
                o_acc[d4 * 4 + 3][2] += b3.x; o_acc[d4 * 4 + 3][3] += b3.y;
            }
        }
        __syncthreads();
        slot = next_slot;
    }

    // Phase 6: Vectorized float2 (64-bit) Epilogue Normalization
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const int ep_q_tok0 = (int) blockIdx.x * TOK_PER_CTA;
    const int r_hi = warp * 16 + ((tid & 31) >> 2);
    const int r_lo = r_hi + 8;
    const int ep_q_tok_hi = ep_q_tok0 + (r_hi / GQA);
    const int ep_q_tok_lo = ep_q_tok0 + (r_lo / GQA);
    if (ep_q_tok_hi < p.N_q) {
        const int hd_hi = kv_h * GQA + (r_hi % GQA);
        float2* dst_hi = reinterpret_cast<float2*>(p.out + ((size_t) ep_q_tok_hi * p.n_head + hd_hi) * D);
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst_hi[dt * 4 + t] = make_float2(o_acc[dt][0] * inv_hi, o_acc[dt][1] * inv_hi);
        }
    }
    if (ep_q_tok_lo < p.N_q) {
        const int hd_lo = kv_h * GQA + (r_lo % GQA);
        float2* dst_lo = reinterpret_cast<float2*>(p.out + ((size_t) ep_q_tok_lo * p.n_head + hd_lo) * D);
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst_lo[dt * 4 + t] = make_float2(o_acc[dt][2] * inv_lo, o_acc[dt][3] * inv_lo);
        }
    }
}

void configure_fattn_attrs_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto cfg = [](auto fn, int smem_b) {
            if (smem_b > 0) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_b);
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 1, 32>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 2, 32>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 4, 32>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 8, 32>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 1, 64>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 2, 64>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 4, 64>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 8, 64>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<64,  1, 64>,  8192);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<64,  2, 64>,  8192);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<64,  4, 64>,  8192);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<64,  8, 64>,  8192);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<256, false>, 16384);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<128, false>,  8192);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<64,  false>,  4096);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<256, true>,  16384);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<128, true>,   8192);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<64,  true>,   4096);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 8, 128, 32, false>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 8,  64, 32, false>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 4,  64, 32, false>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 8, 128, 32, true>,  16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 8,  64, 32, true>,  16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 4,  64, 32, true>,  16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<128, 8, 128, 64, false>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<128, 4,  64, 64, false>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<128, 8, 128, 64, true>,  16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<128, 4,  64, 64, true>,  16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<64,  8, 128, 64, false>,  8192);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<64,  4,  64, 64, false>,  8192);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<64,  8, 128, 64, true>,   8192);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<64,  4,  64, 64, true>,   8192);
        cfg(fattn_q8_fp16tc_qsa_union_m14_sm75_kernel<256, 8, 64, 16, false, true, false>,  16384);
        cfg(fattn_q8_fp16tc_qsa_union_m14_sm75_kernel<256, 8, 64, 16, true,  true, false>,  16384);
        cfg(fattn_q8_fp16tc_qsa_union_m14_sm75_kernel<256, 8, 32, 16, false, true, false>,  16384);
        cfg(fattn_q8_fp16tc_qsa_union_m14_sm75_kernel<256, 8, 32, 16, true,  true, false>,  16384);
        // Shale v0.8 rk4v4 (D=256) FlashAttention kernels
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 1, 32, true>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 2, 32, true>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 4, 32, true>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 8, 32, true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<256, false, true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<256, true,  true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 8, 128, 32, false, true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 8,  64, 32, false, true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 4,  64, 32, false, true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 8, 128, 32, true,  true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 8,  64, 32, true,  true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_sm75_kernel<256, 4,  64, 32, true,  true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_m14_sm75_kernel<256, 8, 64, 16, false, true, true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_m14_sm75_kernel<256, 8, 64, 16, true,  true, true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_m14_sm75_kernel<256, 8, 32, 16, false, true, true>, 16384);
        cfg(fattn_q8_fp16tc_qsa_union_m14_sm75_kernel<256, 8, 32, 16, true,  true, true>, 16384);
        cudaGetLastError();
    });
}

template <int D, int GQA, int Bc, bool RK4V4 = false>
void launch_dense_gqa(const FattnDenseParams& p, cudaStream_t s) {
    constexpr int Br = 128;
    constexpr int TOK_PER_CTA = Br / GQA;
    const dim3 grid((p.N_q + TOK_PER_CTA - 1) / TOK_PER_CTA, p.kv_heads);
    const size_t smem = (size_t) Bc * D * sizeof(__half);
    fattn_q8_fp16tc_dense_sm75_kernel<D, GQA, Bc, RK4V4><<<grid, 256, smem, s>>>(p);
}

template <int D, int Bc, bool RK4V4 = false>
bool dispatch_dense_gqa(int G, const FattnDenseParams& p, cudaStream_t s) {
    switch (G) {
        case 1: launch_dense_gqa<D, 1, Bc, RK4V4>(p, s); break;
        case 2: launch_dense_gqa<D, 2, Bc, RK4V4>(p, s); break;
        case 4: launch_dense_gqa<D, 4, Bc, RK4V4>(p, s); break;
        case 8: launch_dense_gqa<D, 8, Bc, RK4V4>(p, s); break;
        default: return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fattn_%s_dense_sm75: %s\n", RK4V4 ? "rk4v4" : "q8", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int D, int GQA, int BR, int Bc, bool RK4V4 = false>
bool launch_qsa_union_cfg(const float* q, Kvq8 kq8, Kvq8 vq8,
                          const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                          float* out, int n_head, int kv_heads, int rows,
                          float scale, int ring_mask, cudaStream_t s,
                          int64_t pos, const long long* at, int hot_margin,
                          float* scratch_buf, size_t scratch_floats) {
    constexpr int T_GRP = BR / GQA;
    constexpr int NT    = (BR / 16) * 32;
    const int u_cap = ((T_GRP * sel_cap) + 3) & ~3;  // multiple of 4 => 16B aligned for both int32 & uint16
    const size_t per_group_floats = 1 + (size_t) u_cap + (size_t) (u_cap / 2);
    if (!scratch_buf || scratch_floats <= 4 + per_group_floats) return false;
    const int max_slice_groups = (int) std::min<size_t>((scratch_floats - 4) / per_group_floats, (size_t) ((rows + T_GRP - 1) / T_GRP));
    if (max_slice_groups < 1) return false;

    const size_t k_kv_stride   = kq8.rs   ? kq8.rs   : (RK4V4 ? (size_t) kv_heads * (D / 2)  : (size_t) kv_heads * D);
    const size_t k_sc_stride   = kq8.ss   ? kq8.ss   : (RK4V4 ? (size_t) kv_heads * (D / 64) : (k_kv_stride >> 5));
    const size_t v_kv_stride   = vq8.rs   ? vq8.rs   : (RK4V4 ? (size_t) kv_heads * (D / 2)  : (size_t) kv_heads * D);
    const size_t v_sc_stride   = vq8.ss   ? vq8.ss   : (RK4V4 ? (size_t) kv_heads * (D / 32) : (v_kv_stride >> 5));
    const size_t h_k_kv_stride = kq8.h_rs ? kq8.h_rs : (RK4V4 ? (size_t) kv_heads * (D / 2)  : (size_t) kv_heads * D);
    const size_t h_k_sc_stride = kq8.h_ss ? kq8.h_ss : (RK4V4 ? (size_t) kv_heads * (D / 64) : (h_k_kv_stride >> 5));
    const size_t h_v_kv_stride = vq8.h_rs ? vq8.h_rs : (RK4V4 ? (size_t) kv_heads * (D / 2)  : (size_t) kv_heads * D);
    const size_t h_v_sc_stride = vq8.h_ss ? vq8.h_ss : (RK4V4 ? (size_t) kv_heads * (D / 32) : (h_v_kv_stride >> 5));
    const size_t smem        = (size_t) Bc * D * sizeof(__half);
    const bool hybrid_uva    = (kq8.h_codes && kq8.h_scales && vq8.h_codes && vq8.h_scales && ring_mask > 0);
    const int slice_step_rows = max_slice_groups * T_GRP;

    for (int r0 = 0; r0 < rows; r0 += slice_step_rows) {
        const int slice_rows   = std::min(slice_step_rows, rows - r0);
        const int slice_groups = (slice_rows + T_GRP - 1) / T_GRP;
        const size_t counts_f  = (size_t) ((slice_groups + 3) & ~3);
        int32_t*  u_counts = reinterpret_cast<int32_t*>(scratch_buf);
        int32_t*  u_cells  = reinterpret_cast<int32_t*>(scratch_buf + counts_f);
        uint16_t* u_masks  = reinterpret_cast<uint16_t*>(u_cells + (size_t) slice_groups * u_cap);

        qsa_build_union_kernel<T_GRP><<<slice_groups, 256, 0, s>>>(
            sel_ids + (size_t) r0 * sel_cap, sel_cap, sel_count + r0, slice_rows,
            u_cells, u_masks, u_counts, u_cap);

        const FattnQsaUnionParams p{
            q + (size_t) r0 * n_head * D,
            kq8.codes, kq8.scales, vq8.codes, vq8.scales,
            kq8.h_codes, kq8.h_scales, vq8.h_codes, vq8.h_scales,
            k_kv_stride, k_sc_stride, v_kv_stride, v_sc_stride,
            h_k_kv_stride, h_k_sc_stride, h_v_kv_stride, h_v_sc_stride,
            u_cells, u_masks, u_counts,
            out + (size_t) r0 * n_head * D,
            (long long) pos, at, u_cap, slice_rows, n_head, kv_heads,
            scale * kLog2E, ring_mask, std::max(16, hot_margin)
        };
        if constexpr (D == 256 && GQA == 8 && (BR == 32 || BR == 64) && Bc == 32) {
            if (fattn_m14_opt_mask() & 4) {
                if (hybrid_uva)
                    fattn_q8_fp16tc_qsa_union_m14_sm75_kernel<256, 8, BR, 16, true, true, RK4V4><<<dim3(slice_groups, kv_heads), NT, 16384, s>>>(p);
                else
                    fattn_q8_fp16tc_qsa_union_m14_sm75_kernel<256, 8, BR, 16, false, true, RK4V4><<<dim3(slice_groups, kv_heads), NT, 16384, s>>>(p);
                continue;
            }
        }
        if constexpr (BR >= 64) {
            if (hybrid_uva)
                fattn_q8_fp16tc_qsa_union_sm75_kernel<D, GQA, BR, Bc, true, RK4V4><<<dim3(slice_groups, kv_heads), NT, smem, s>>>(p);
            else
                fattn_q8_fp16tc_qsa_union_sm75_kernel<D, GQA, BR, Bc, false, RK4V4><<<dim3(slice_groups, kv_heads), NT, smem, s>>>(p);
        } else {
            return false;
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fattn_%s_qsa_union_sm75: %s\n", RK4V4 ? "rk4v4" : "q8", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int D, bool RK4V4 = false>
bool launch_qsa_dim(const float* q, Kvq8 kq8, Kvq8 vq8,
                    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                    float* out, int n_head, int kv_heads, int G, int rows,
                    float scale, int ring_mask, cudaStream_t s,
                    int64_t pos, const long long* at, int hot_margin,
                    float* scratch_buf, size_t scratch_floats) {
    const int u_mode = qsa_union_mode();
    if (u_mode != 0 && scratch_buf != nullptr && scratch_floats > 0) {
        constexpr int Bc = (D == 256) ? 32 : 64;
        if (G == 8) {
            if (u_mode == 4 && D == 256 && (fattn_m14_opt_mask() & 4)) {
                if (launch_qsa_union_cfg<256, 8, 32, 32, RK4V4>(q, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_head, kv_heads,
                                                                rows, scale, ring_mask, s, pos, at, hot_margin, scratch_buf, scratch_floats))
                    return true;
            }
            if (u_mode == 8 && D == 256) {
                if (launch_qsa_union_cfg<256, 8, 64, 32, RK4V4>(q, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_head, kv_heads,
                                                                rows, scale, ring_mask, s, pos, at, hot_margin, scratch_buf, scratch_floats))
                    return true;
            }
            if (launch_qsa_union_cfg<D, 8, 128, Bc, RK4V4>(q, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_head, kv_heads,
                                                           rows, scale, ring_mask, s, pos, at, hot_margin, scratch_buf, scratch_floats))
                return true;
        } else if (G == 4) {
            if (launch_qsa_union_cfg<D, 4, 64, Bc, RK4V4>(q, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_head, kv_heads,
                                                          rows, scale, ring_mask, s, pos, at, hot_margin, scratch_buf, scratch_floats))
                return true;
        }
    }
    const size_t k_kv_stride   = kq8.rs   ? kq8.rs   : (RK4V4 ? (size_t) kv_heads * (D / 2)  : (size_t) kv_heads * D);
    const size_t k_sc_stride   = kq8.ss   ? kq8.ss   : (RK4V4 ? (size_t) kv_heads * (D / 64) : (k_kv_stride >> 5));
    const size_t v_kv_stride   = vq8.rs   ? vq8.rs   : (RK4V4 ? (size_t) kv_heads * (D / 2)  : (size_t) kv_heads * D);
    const size_t v_sc_stride   = vq8.ss   ? vq8.ss   : (RK4V4 ? (size_t) kv_heads * (D / 32) : (v_kv_stride >> 5));
    const size_t h_k_kv_stride = kq8.h_rs ? kq8.h_rs : (RK4V4 ? (size_t) kv_heads * (D / 2)  : (size_t) kv_heads * D);
    const size_t h_k_sc_stride = kq8.h_ss ? kq8.h_ss : (RK4V4 ? (size_t) kv_heads * (D / 64) : (h_k_kv_stride >> 5));
    const size_t h_v_kv_stride = vq8.h_rs ? vq8.h_rs : (RK4V4 ? (size_t) kv_heads * (D / 2)  : (size_t) kv_heads * D);
    const size_t h_v_sc_stride = vq8.h_ss ? vq8.h_ss : (RK4V4 ? (size_t) kv_heads * (D / 32) : (h_v_kv_stride >> 5));
    const size_t smem = (size_t) 32 * D * sizeof(__half);
    const bool hybrid_uva = (kq8.h_codes && kq8.h_scales && vq8.h_codes && vq8.h_scales && ring_mask > 0);
    const FattnQsaParams p{
        q, kq8.codes, kq8.scales, vq8.codes, vq8.scales,
        kq8.h_codes, kq8.h_scales, vq8.h_codes, vq8.h_scales,
        k_kv_stride, k_sc_stride, v_kv_stride, v_sc_stride,
        h_k_kv_stride, h_k_sc_stride, h_v_kv_stride, h_v_sc_stride,
        sel_ids, sel_count, out, (long long) pos, at,
        sel_cap, n_head, kv_heads, G, scale * kLog2E, ring_mask, std::max(16, hot_margin)
    };
    if (hybrid_uva)
        fattn_q8_fp16tc_qsa_sm75_kernel<D, true, RK4V4><<<dim3(rows, kv_heads), 128, smem, s>>>(p);
    else
        fattn_q8_fp16tc_qsa_sm75_kernel<D, false, RK4V4><<<dim3(rows, kv_heads), 128, smem, s>>>(p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fattn_%s_qsa_sm75: %s\n", RK4V4 ? "rk4v4" : "q8", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace

bool fattn_q8_sm75_available() {
    if (!fattn_q8_sm75_enabled()) return false;
    static int cached[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (cached[dev] < 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            maj == 7 && min == 5) {
            cached[dev] = 1;
            configure_fattn_attrs_once();
        } else {
            cached[dev] = 0;
        }
    }
    return cached[dev] == 1;
}

bool fattn_q8_dense_sm75(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                         float* out, int dim, int n_head, int kv_heads, float scale,
                         void* stream, bool whole, float* ml_out, int ring) {
    if (!fattn_q8_sm75_available()) return false;
    if (!q || !kq8.codes || !kq8.scales || !vq8.codes || !vq8.scales || !out) return false;
    if (n < 16 || pos + n <= 0 || kv_heads <= 0 || n_head <= 0 || (n_head % kv_heads) != 0) return false;
    if (kq8.rs != vq8.rs || kq8.ss != vq8.ss) return false;
    if (ring > 0 && (ring & (ring - 1)) != 0) return false;
    const int ring_mask = (ring > 0) ? (ring - 1) : 0;
    const int G = n_head / kv_heads;
    if (G != 1 && G != 2 && G != 4 && G != 8) return false;

    const size_t kv_stride = kq8.rs ? kq8.rs : (size_t) kv_heads * dim;
    const size_t sc_stride = kq8.ss ? kq8.ss : (kv_stride >> 5);
    const FattnDenseParams p{
        q, kq8.codes, kq8.scales, vq8.codes, vq8.scales, out, ml_out,
        kv_stride, sc_stride, kv_stride, sc_stride, (int) pos, n, (int) (pos + n),
        n_head, kv_heads, scale * kLog2E, ring_mask, whole
    };
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (dim) {
        case 64:  return dispatch_dense_gqa<64,  64>(G, p, s);
        case 128: return dispatch_dense_gqa<128, 64>(G, p, s);
        case 256: return dispatch_dense_gqa<256, 32>(G, p, s);
        default:  return false;
    }
}

bool fattn_q8_qsa_sm75(const float* q, Kvq8 kq8, Kvq8 vq8,
                       const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                       float* out, int dim, int n_head, int kv_heads, int rows, float scale,
                       int ring, void* stream,
                       int64_t pos, const long long* at, int hot_margin,
                       float* scratch_buf, size_t scratch_floats) {
    if (!fattn_q8_sm75_available()) return false;
    if (!q || !kq8.codes || !kq8.scales || !vq8.codes || !vq8.scales || !sel_ids || !sel_count || !out) return false;
    if (rows <= 16 || sel_cap <= 0 || kv_heads <= 0 || n_head <= 0 || (n_head % kv_heads) != 0) return false;
    if (kq8.rs != vq8.rs || kq8.ss != vq8.ss) return false;
    if (ring > 0 && (ring & (ring - 1)) != 0) return false;
    const int ring_mask = (ring > 0) ? (ring - 1) : 0;
    const int G = n_head / kv_heads;
    if (G < 1 || G > 8) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (dim) {
        case 64:  return launch_qsa_dim<64> (q, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_head, kv_heads, G, rows, scale, ring_mask, s, pos, at, hot_margin, scratch_buf, scratch_floats);
        case 128: return launch_qsa_dim<128>(q, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_head, kv_heads, G, rows, scale, ring_mask, s, pos, at, hot_margin, scratch_buf, scratch_floats);
        case 256: return launch_qsa_dim<256>(q, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_head, kv_heads, G, rows, scale, ring_mask, s, pos, at, hot_margin, scratch_buf, scratch_floats);
        default:  return false;
    }
}

bool fattn_rk4v4_dense_sm75(const float* q, Kvq8 kq, Kvq8 vq, int64_t pos, int n,
                            float* out, int dim, int n_head, int kv_heads, float scale,
                            void* stream, bool whole, float* ml_out, int ring) {
    if (!fattn_q8_sm75_available()) return false;
    if (dim != 256) return false;
    if (!q || !kq.codes || !kq.scales || !vq.codes || !vq.scales || !out) return false;
    if (n < 1 || pos + n <= 0 || kv_heads <= 0 || n_head <= 0 || (n_head % kv_heads) != 0) return false;
    if (ring > 0 && (ring & (ring - 1)) != 0) return false;
    const int ring_mask = (ring > 0) ? (ring - 1) : 0;
    const int G = n_head / kv_heads;
    if (G != 1 && G != 2 && G != 4 && G != 8) return false;

    const size_t k_kv_stride = kq.rs ? kq.rs : (size_t) kv_heads * 128u;
    const size_t k_sc_stride = kq.ss ? kq.ss : (size_t) kv_heads * 4u;
    const size_t v_kv_stride = vq.rs ? vq.rs : (size_t) kv_heads * 128u;
    const size_t v_sc_stride = vq.ss ? vq.ss : (size_t) kv_heads * 8u;
    const FattnDenseParams p{
        q, kq.codes, kq.scales, vq.codes, vq.scales, out, ml_out,
        k_kv_stride, k_sc_stride, v_kv_stride, v_sc_stride, (int) pos, n, (int) (pos + n),
        n_head, kv_heads, scale * kLog2E, ring_mask, whole
    };
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    return dispatch_dense_gqa<256, 32, true>(G, p, s);
}

bool fattn_rk4v4_qsa_sm75(const float* q, Kvq8 kq, Kvq8 vq,
                          const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                          float* out, int dim, int n_head, int kv_heads, int rows, float scale,
                          int ring, void* stream,
                          int64_t pos, const long long* at, int hot_margin,
                          float* scratch_buf, size_t scratch_floats) {
    if (!fattn_q8_sm75_available()) return false;
    if (dim != 256) return false;
    if (!q || !kq.codes || !kq.scales || !vq.codes || !vq.scales || !sel_ids || !sel_count || !out) return false;
    if (rows <= 0 || sel_cap <= 0 || kv_heads <= 0 || n_head <= 0 || (n_head % kv_heads) != 0) return false;
    if (ring > 0 && (ring & (ring - 1)) != 0) return false;
    const int ring_mask = (ring > 0) ? (ring - 1) : 0;
    const int G = n_head / kv_heads;
    if (G < 1 || G > 8) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    return launch_qsa_dim<256, true>(q, kq, vq, sel_ids, sel_cap, sel_count, out, n_head, kv_heads, G, rows,
                                     scale, ring_mask, s, pos, at, hot_margin, scratch_buf, scratch_floats);
}

}  // namespace strata::poly

#else  // HIP / Metal

namespace strata::poly {
bool fattn_q8_sm75_enabled() { return false; }
bool fattn_q8_sm75_available() { return false; }
bool fattn_q8_dense_sm75(const float*, Kvq8, Kvq8, int64_t, int, float*, int, int, int, float,
                         void*, bool, float*, int) { return false; }
bool fattn_q8_qsa_sm75(const float*, Kvq8, Kvq8, const int32_t*, int, const int32_t*,
                       float*, int, int, int, int, float, int, void*,
                       int64_t, const long long*, int, float*, size_t) { return false; }
bool fattn_rk4v4_dense_sm75(const float*, Kvq8, Kvq8, int64_t, int, float*, int, int, int, float,
                            void*, bool, float*, int) { return false; }
bool fattn_rk4v4_qsa_sm75(const float*, Kvq8, Kvq8, const int32_t*, int, const int32_t*,
                          float*, int, int, int, int, float, int, void*,
                          int64_t, const long long*, int, float*, size_t) { return false; }
}  // namespace strata::poly

#endif
