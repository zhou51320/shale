// src/poly/draft_head_q4.cuh - CUDA & AMD HIP kernels for opt-in 4-bit (Q4_0) draft LM head & vocab remapping.
//
// Included once inside src/poly/kernels.cu (already compiled into strata-poly, poly_qwen4_test, poly_dflash2_test,
// and poly_regression_test; zero edits to CMake or upstream Strata core).
//
// Layout of planar Q4_0 draft head (`dst_q4`, `nb = n_in / 32`):
//   - codes  [0 .. align256(n_rows * n_in / 2)):  16 bytes (uint4) per 32-element block, standard ggml Q4_0 nibble
//     order (byte i low nibble = q[i], high nibble = q[i + 16], unsigned 0..15 representing (q - 8) * d).
//   - scales [codes_bytes .. +align256(n_rows * nb * 2)):  uint16_t IEEE FP16 scale bits per 32-element block.
//
// Activation scratch (`act_buf`, for up to `max_cols` columns):
//   - xq        [max_cols][n_in] int8_t
//   - xd        [max_cols][nb]   float
//   - xsum_neg8 [max_cols][nb]   int32_t  (-8 * sum_{k=0..31} xq[c][b*32+k])
//
// Precomputing `xsum_neg8` once in activation quantization eliminates all xsum dp4a ops from the inner loop over
// 106K..248K vocabulary rows, while transposing shared-memory `s_xq[NC][8][64]` gives 0 shared-memory bank conflicts.
#pragma once

#include "draft_head_q4.hpp"

#include <cstdlib>
#include <cstring>

namespace strata::poly {
namespace {

inline size_t dhq4_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline cudaStream_t dhq4_cs(void* s) { return static_cast<cudaStream_t>(s); }

inline void dhq4_launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__constant__ int8_t kDhq4Iq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

template <typename T>
__device__ __forceinline__ T dhq4_ldg(const T* p) {
#if defined(__HIPCC__)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float dhq4_f16_bytes(const uint8_t* p) {
    const uint16_t bits = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float dhq4_bf16f(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ void dhq4_k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ int dhq4_warp_sum_i32(int x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ float dhq4_warp_sum_f32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ float dhq4_warp_max_f32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, 32));
    return x;
}

__device__ __forceinline__ float dhq4_block_max_f32(float x, float* part) {
    x = dhq4_warp_max_f32(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = part[0];
        const int nw = (int) (blockDim.x >> 5);
        for (int w = 1; w < nw; ++w) m = fmaxf(m, part[w]);
        part[0] = m;
    }
    __syncthreads();
    return part[0];
}

__device__ __forceinline__ float dhq4_block_sum_f32(float x, float* part) {
    x = dhq4_warp_sum_f32(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = part[0];
        const int nw = (int) (blockDim.x >> 5);
        for (int w = 1; w < nw; ++w) s += part[w];
        part[0] = s;
    }
    __syncthreads();
    return part[0];
}

// Dequantize one 32-element block `b` of row `src_r` from any supported GGUF format into `v[32]`.
__device__ __forceinline__ void dhq4_dequant_block32(const uint8_t* __restrict__ src, uint32_t src_type, int n_in,
                                                     int64_t src_r, int b, float (&v)[32]) {
    const int nb = n_in >> 5;
    if (src_type == 0u) {   // F32
        const float* p = reinterpret_cast<const float*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = p[i];
    } else if (src_type == 1u) {   // F16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = __half2float(__ushort_as_half(p[i]));
    } else if (src_type == 30u) {   // BF16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = dhq4_bf16f(p[i]);
    } else if (src_type == 6u) {   // Q5_0: 22 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 22u;
        const float d = dhq4_f16_bytes(blk);
        const uint32_t qh = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) | ((uint32_t) blk[4] << 16) |
                            ((uint32_t) blk[5] << 24);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[6 + j];
            const int lo = (byte & 15) | (int) (((qh >> j) & 1u) << 4);
            const int hi = (byte >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
            v[j] = d * (float) (lo - 16);
            v[j + 16] = d * (float) (hi - 16);
        }
    } else if (src_type == 8u) {   // Q8_0: 34 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 34u;
        const float d = dhq4_f16_bytes(blk);
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = d * (float) (int8_t) blk[2 + i];
    } else if (src_type == 12u) {   // Q4_K: 144 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 144u;
        const float d = dhq4_f16_bytes(blk);
        const float dmin = dhq4_f16_bytes(blk + 2);
        uint8_t s0, m0;
        dhq4_k4_scale_min(sb, blk + 4, s0, m0);
        const float sc = d * (float) s0;
        const float mn = dmin * (float) m0;
        const uint8_t* qs = blk + 16 + 32 * (sb >> 1);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = (sb & 1) ? (qs[l] >> 4) : (qs[l] & 15);
            v[l] = sc * (float) qv - mn;
        }
    } else if (src_type == 13u) {   // Q5_K: 176 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 176u;
        const float d = dhq4_f16_bytes(blk);
        const float dmin = dhq4_f16_bytes(blk + 2);
        uint8_t s0, m0;
        dhq4_k4_scale_min(sb, blk + 4, s0, m0);
        const float sc = d * (float) s0;
        const float mn = dmin * (float) m0;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + 32 * (sb >> 1);
        const uint8_t hmask = (uint8_t) (1u << sb);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = ((sb & 1) ? (qs[l] >> 4) : (qs[l] & 15)) + ((qh[l] & hmask) ? 16 : 0);
            v[l] = sc * (float) qv - mn;
        }
    } else if (src_type == 14u) {   // Q6_K: 210 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 210u;
        const float d = dhq4_f16_bytes(blk + 208);
        const int half = sb >> 2, q_grp = sb & 3;
        const uint8_t* ql = blk + half * 64;
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int lo = (q_grp & 1) ? ql[l + 32] : ql[l];
            const int q = ((q_grp & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * q_grp)) & 3) << 4);
            v[l] = d * (float) sc[(l >> 4) + 2 * q_grp] * (float) (q - 32);
        }
    } else if (src_type == 20u) {   // IQ4_NL: 18 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 18u;
        const float d = dhq4_f16_bytes(blk);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[2 + j];
            v[j] = d * (float) kDhq4Iq4Nl[byte & 15];
            v[j + 16] = d * (float) kDhq4Iq4Nl[byte >> 4];
        }
    } else if (src_type == 23u) {   // IQ4_XS: 136 B / 256
        const int ib = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 136u;
        const float d = dhq4_f16_bytes(blk);
        const uint16_t sh = (uint16_t) blk[2] | ((uint16_t) blk[3] << 8);
        const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* qs = blk + 8 + ib * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            v[j] = dl * (float) kDhq4Iq4Nl[byte & 15];
            v[j + 16] = dl * (float) kDhq4Iq4Nl[byte >> 4];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = 0.0f;
    }
}

// One thread per 32-element output block: gathers `vocab_dev[out_r]` (or `out_r`), dequantizes, and packs planar Q4_0.
__global__ void dhq4_pack_kernel(const uint8_t* __restrict__ src, uint32_t src_type, int n_in, int64_t src_rows,
                                 const int32_t* __restrict__ vocab_dev, int64_t out_rows,
                                 uint4* __restrict__ codes_u4, uint16_t* __restrict__ scales) {
    const int nb = n_in >> 5;
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= out_rows * nb) return;
    const int64_t out_r = bi / nb;
    const int b = (int) (bi % nb);
    const int64_t src_r = vocab_dev ? (int64_t) vocab_dev[out_r] : out_r;
    if (src_r < 0 || src_r >= src_rows) {
        codes_u4[bi] = make_uint4(0u, 0u, 0u, 0u);
        scales[bi] = 0u;
        return;
    }

    if (src_type == 2u) {   // Already Q4_0: exact lossless repack into planar (codes, scales)
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 18u;
        scales[bi] = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const uint8_t* q = blk + 2;
        uint32_t w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int o = k * 4;
            w[k] = (uint32_t) q[o] | ((uint32_t) q[o + 1] << 8) | ((uint32_t) q[o + 2] << 16) |
                   ((uint32_t) q[o + 3] << 24);
        }
        codes_u4[bi] = make_uint4(w[0], w[1], w[2], w[3]);
        return;
    }

    float v[32];
    dhq4_dequant_block32(src, src_type, n_in, src_r, b, v);

    // ggml quantize_row_q4_0_ref: d = mx / -8.0f where |mx| = max |v_i|; q = clamp(floor(v / d + 8.5), 0, 15)
    float amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float a = fabsf(v[i]);
        if (a > amax) {
            amax = a;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    scales[bi] = __half_as_ushort(__float2half(d));

    uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q0 = (int) (v[i] * inv + 8.5f);
        int q1 = (int) (v[i + 16] * inv + 8.5f);
        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
        const uint32_t byte = (uint32_t) (q0 | (q1 << 4));
        w[i >> 2] |= byte << ((i & 3) * 8);
    }
    codes_u4[bi] = make_uint4(w[0], w[1], w[2], w[3]);
}

// Quantizes x[ncols][n_in] into planar int8 xq, float xd, and precomputed int32 xsum_neg8 = -8 * sum(xq_block).
// Grid: dim3((nb + 7) / 8, ncols), Block: 256 (8 warps, 1 warp per 32-element block).
__global__ void __launch_bounds__(256) dhq4_quant_act_kernel(const float* __restrict__ x, int n_in,
                                                             int8_t* __restrict__ xq, float* __restrict__ xd,
                                                             int32_t* __restrict__ xsum_neg8) {
    const int nb = n_in >> 5;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int col = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (blk >= nb) return;

    const float v = x[(size_t) col * n_in + (size_t) blk * 32u + lane];
    const float amax = dhq4_warp_max_f32(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    xq[(size_t) col * n_in + (size_t) blk * 32u + lane] = (int8_t) q;
    const int qsum = dhq4_warp_sum_i32(q);
    if (lane == 0) {
        xd[(size_t) col * nb + blk] = d;
        xsum_neg8[(size_t) col * nb + blk] = -8 * qsum;
    }
}

__device__ __forceinline__ int dhq4_dp4a_block(const uint4 w, const int32_t (&x)[8], int init_sum) {
    int s = init_sum;
    s = STRATA_DP4A((int) (w.x & 0x0F0F0F0Fu), x[0], s);
    s = STRATA_DP4A((int) (w.y & 0x0F0F0F0Fu), x[1], s);
    s = STRATA_DP4A((int) (w.z & 0x0F0F0F0Fu), x[2], s);
    s = STRATA_DP4A((int) (w.w & 0x0F0F0F0Fu), x[3], s);
    s = STRATA_DP4A((int) ((w.x >> 4) & 0x0F0F0F0Fu), x[4], s);
    s = STRATA_DP4A((int) ((w.y >> 4) & 0x0F0F0F0Fu), x[5], s);
    s = STRATA_DP4A((int) ((w.z >> 4) & 0x0F0F0F0Fu), x[6], s);
    s = STRATA_DP4A((int) ((w.w >> 4) & 0x0F0F0F0Fu), x[7], s);
    return s;
}

// Specialized fast single-column GEMV for n_in == 2048 (embedded MTP): entire quantized x fits in lane registers
// (20 regs/lane), 8 warps/CTA, 4 pipelined rows per warp for full HBM saturation.
__global__ void __launch_bounds__(256) dhq4_gemv_k2048_c1_kernel(const uint4* __restrict__ codes_u4,
                                                                 const uint16_t* __restrict__ scales,
                                                                 const int32_t* __restrict__ xq_i32,
                                                                 const float* __restrict__ xd,
                                                                 const int32_t* __restrict__ xsum_neg8,
                                                                 int64_t n_rows, float scale,
                                                                 float* __restrict__ y) {
    constexpr int kNb = 64;
    constexpr int kRowsPerWarp = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row0 = ((int64_t) blockIdx.x * 8 + warp) * kRowsPerWarp;
    if (row0 >= n_rows) return;

    int32_t x0[8], x1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        x0[k] = xq_i32[(size_t) lane * 8 + k];
        x1[k] = xq_i32[(size_t) (lane + 32) * 8 + k];
    }
    const float xd0 = xd[lane];
    const float xd1 = xd[lane + 32];
    const int32_t xs0 = xsum_neg8[lane];
    const int32_t xs1 = xsum_neg8[lane + 32];

    uint4 w0[kRowsPerWarp], w1[kRowsPerWarp];
    uint16_t h0[kRowsPerWarp], h1[kRowsPerWarp];
#pragma unroll
    for (int u = 0; u < kRowsPerWarp; ++u) {
        const int64_t r = min(row0 + u, n_rows - 1);
        w0[u] = dhq4_ldg(codes_u4 + (size_t) r * kNb + lane);
        w1[u] = dhq4_ldg(codes_u4 + (size_t) r * kNb + 32 + lane);
        h0[u] = dhq4_ldg(scales + (size_t) r * kNb + lane);
        h1[u] = dhq4_ldg(scales + (size_t) r * kNb + 32 + lane);
    }
#pragma unroll
    for (int u = 0; u < kRowsPerWarp; ++u) {
        const int64_t r = row0 + u;
        if (r >= n_rows) break;
        const int s0 = dhq4_dp4a_block(w0[u], x0, xs0);
        const int s1 = dhq4_dp4a_block(w1[u], x1, xs1);
        const float d0 = __half2float(__ushort_as_half(h0[u])) * xd0;
        const float d1 = __half2float(__ushort_as_half(h1[u])) * xd1;
        float acc = fmaf(d0, (float) s0, d1 * (float) s1);
        acc = dhq4_warp_sum_f32(acc);
        if (lane == 0) y[r] = acc * scale;
    }
}

// Multi-column planar Q4_0 GEMV for NC in 1..8, arbitrary n_in % 32 == 0, arbitrary n_rows > 0.
// Shared memory layout `s_xq[NC][8][64]` gives zero bank conflicts across 32 lanes; K is tiled in 64-block (2048)
// chunks (a single tile for Qwen4 N=2048). 8 warps/CTA, 4 rows/warp = 32 rows/CTA amortizing smem staging 32x.
template <int NC>
__global__ void __launch_bounds__(256) dhq4_gemv_nc_kernel(const uint4* __restrict__ codes_u4,
                                                           const uint16_t* __restrict__ scales,
                                                           const int32_t* __restrict__ xq_i32,
                                                           const float* __restrict__ xd,
                                                           const int32_t* __restrict__ xsum_neg8,
                                                           int n_in, int64_t n_rows, float scale,
                                                           float* __restrict__ y) {
    constexpr int kTileBlks = 64;
    constexpr int kRowsPerWarp = 4;
    __shared__ int32_t s_xq[NC][8][kTileBlks];
    __shared__ float s_xd[NC][kTileBlks];
    __shared__ int32_t s_xs[NC][kTileBlks];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_in >> 5;
    const int n_in_i32 = n_in >> 2;
    const int64_t row0 = ((int64_t) blockIdx.x * 8 + warp) * kRowsPerWarp;

    float acc[kRowsPerWarp][NC];
#pragma unroll
    for (int u = 0; u < kRowsPerWarp; ++u)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[u][c] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += kTileBlks) {
        const int tile_nb = min(kTileBlks, nb - b0);
        const int tot_words = NC * tile_nb * 8;
        for (int i = tid; i < tot_words; i += 256) {
            const int w = i & 7;
            const int rem = i >> 3;
            const int tb = rem % tile_nb;
            const int c = rem / tile_nb;
            s_xq[c][w][tb] = xq_i32[(size_t) c * n_in_i32 + (size_t) (b0 + tb) * 8 + w];
        }
        const int tot_blks = NC * tile_nb;
        for (int i = tid; i < tot_blks; i += 256) {
            const int tb = i % tile_nb;
            const int c = i / tile_nb;
            s_xd[c][tb] = xd[(size_t) c * nb + (b0 + tb)];
            s_xs[c][tb] = xsum_neg8[(size_t) c * nb + (b0 + tb)];
        }
        __syncthreads();

        if (row0 < n_rows) {
#pragma unroll
            for (int u = 0; u < kRowsPerWarp; ++u) {
                const int64_t r = row0 + u;
                if (r >= n_rows) break;
                for (int tb = lane; tb < tile_nb; tb += 32) {
                    const size_t idx = (size_t) r * nb + (size_t) (b0 + tb);
                    const uint4 w = dhq4_ldg(codes_u4 + idx);
                    const float dw = __half2float(__ushort_as_half(dhq4_ldg(scales + idx)));
                    const int lo0 = (int) (w.x & 0x0F0F0F0Fu);
                    const int lo1 = (int) (w.y & 0x0F0F0F0Fu);
                    const int lo2 = (int) (w.z & 0x0F0F0F0Fu);
                    const int lo3 = (int) (w.w & 0x0F0F0F0Fu);
                    const int hi0 = (int) ((w.x >> 4) & 0x0F0F0F0Fu);
                    const int hi1 = (int) ((w.y >> 4) & 0x0F0F0F0Fu);
                    const int hi2 = (int) ((w.z >> 4) & 0x0F0F0F0Fu);
                    const int hi3 = (int) ((w.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int s = s_xs[c][tb];
                        s = STRATA_DP4A(lo0, s_xq[c][0][tb], s);
                        s = STRATA_DP4A(lo1, s_xq[c][1][tb], s);
                        s = STRATA_DP4A(lo2, s_xq[c][2][tb], s);
                        s = STRATA_DP4A(lo3, s_xq[c][3][tb], s);
                        s = STRATA_DP4A(hi0, s_xq[c][4][tb], s);
                        s = STRATA_DP4A(hi1, s_xq[c][5][tb], s);
                        s = STRATA_DP4A(hi2, s_xq[c][6][tb], s);
                        s = STRATA_DP4A(hi3, s_xq[c][7][tb], s);
                        acc[u][c] = fmaf(dw * s_xd[c][tb], (float) s, acc[u][c]);
                    }
                }
            }
        }
        if (b0 + kTileBlks < nb) __syncthreads();
    }

    if (row0 < n_rows) {
#pragma unroll
        for (int u = 0; u < kRowsPerWarp; ++u) {
            const int64_t r = row0 + u;
            if (r >= n_rows) break;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float s = dhq4_warp_sum_f32(acc[u][c]);
                if (lane == 0) y[(size_t) c * n_rows + r] = s * scale;
            }
        }
    }
}

__global__ void dhq4_gather_rows_kernel(const uint8_t* __restrict__ src, int64_t row_bytes,
                                        const int32_t* __restrict__ vocab_dev, int64_t out_rows,
                                        uint8_t* __restrict__ dst) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= out_rows) return;
    const uint8_t* s = src + (size_t) vocab_dev[r] * (size_t) row_bytes;
    uint8_t* d = dst + (size_t) r * (size_t) row_bytes;
    for (int64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) d[i] = s[i];
}

__global__ void dhq4_likeliest_remap_kernel(const float* __restrict__ x, int n, const int32_t* __restrict__ vocab_dev,
                                            Likeliest* __restrict__ out) {
    __shared__ float part[32];
    __shared__ int first[32];
    const int n4 = ((uintptr_t) x & 15) == 0 ? n / 4 : 0;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    float m = -INFINITY;
#pragma unroll 4
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int i = 4 * n4 + threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, x[i]);
    m = dhq4_block_max_f32(m, part);
    int at = n;
    float sum = 0.0f;
    const auto one = [&](float v, int i) {
        if (v == m) at = min(at, i);
        if (v > m - 20.0f) sum += expf(v - m);
    };
#pragma unroll 4
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        one(v.x, 4 * i);
        one(v.y, 4 * i + 1);
        one(v.z, 4 * i + 2);
        one(v.w, 4 * i + 3);
    }
    for (int i = 4 * n4 + threadIdx.x; i < n; i += blockDim.x) one(x[i], i);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) at = min(at, __shfl_xor_sync(0xffffffffu, at, o, 32));
    if ((threadIdx.x & 31) == 0) first[threadIdx.x >> 5] = at;
    sum = dhq4_block_sum_f32(sum, part);
    if (threadIdx.x != 0) return;
    for (int k = 1; k < int(blockDim.x) / 32; ++k) at = min(at, first[k]);
    const int idx = at < n ? at : 0;
    out->token = vocab_dev ? vocab_dev[idx] : idx;
    out->prob = sum > 0.0f ? (1.0f / sum) : 0.0f;
}

// ---- Zero-Extra-VRAM Split-2/2 Fused Draft Head (Stage 1: hi2 coarse scan -> Stage 2: exact lo2 + softmax) ----

constexpr int kDhq4Split22Ctas = 68;
constexpr int kDhq4SpecBuf = 2048;

struct Dhq4Split22Ctrl {
    uint32_t max_ord;
    uint32_t done_cnt;
    uint32_t cand_cnt;
    float exact_max;
    float exact_sum;
    int32_t exact_idx;
    float part_max[kDhq4Split22Ctas];
    float part_sum[kDhq4Split22Ctas];
    int32_t part_idx[kDhq4Split22Ctas];
    float cand_val[kDhq4SpecBuf];
    int32_t cand_id[kDhq4SpecBuf];
};

__device__ __forceinline__ uint32_t dhq4_f32_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

// Canonicalizes -0.0f -> +0.0f so radix ordering matches IEEE `==` tie-breaking in `dhq4_cand_better`.
__device__ __forceinline__ uint32_t dhq4_f32_to_ordered_u32_canon(float f) {
    return dhq4_f32_to_ordered_u32(f == 0.0f ? 0.0f : f);
}

__device__ __forceinline__ float dhq4_ordered_u32_to_f32(uint32_t u) {
    const uint32_t f = u ^ ((u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu);
    return __uint_as_float(f);
}

__device__ __forceinline__ int dhq4_split22_dp4a_block(const uint2 w, const int32_t (&x)[8]) {
    int s = 0;
    s = STRATA_DP4A((int) (w.x & 0x03030303u), x[0], s);
    s = STRATA_DP4A((int) ((w.x >> 2) & 0x03030303u), x[1], s);
    s = STRATA_DP4A((int) ((w.x >> 4) & 0x03030303u), x[2], s);
    s = STRATA_DP4A((int) ((w.x >> 6) & 0x03030303u), x[3], s);
    s = STRATA_DP4A((int) (w.y & 0x03030303u), x[4], s);
    s = STRATA_DP4A((int) ((w.y >> 2) & 0x03030303u), x[5], s);
    s = STRATA_DP4A((int) ((w.y >> 4) & 0x03030303u), x[6], s);
    s = STRATA_DP4A((int) ((w.y >> 6) & 0x03030303u), x[7], s);
    return s;
}

__device__ __forceinline__ void dhq4_lse_merge(float& m, int32_t& idx, float& s, float m2, int32_t idx2, float s2) {
    if (s2 <= 0.0f) return;
    if (s <= 0.0f) {
        m = m2;
        idx = idx2;
        s = s2;
        return;
    }
    const bool take2 = (m2 > m) || (m2 == m && idx2 < idx);
    const float nm = take2 ? m2 : m;
    const int32_t ni = take2 ? idx2 : idx;
    const float ns = (m == nm ? s : s * __expf(m - nm)) + (m2 == nm ? s2 : s2 * __expf(m2 - nm));
    m = nm;
    idx = ni;
    s = ns;
}

// One thread per 32-element output block: packs planar Split-2/2 (hi2, scales, lo2).
__global__ void __launch_bounds__(256) dhq4_split22_pack_kernel(
    const uint8_t* __restrict__ src, uint32_t src_type, int n_in, int64_t src_rows,
    const int32_t* __restrict__ vocab_dev, int64_t out_rows, uint2* __restrict__ hi2, uint16_t* __restrict__ scales,
    uint2* __restrict__ lo2) {
    const int nb = n_in >> 5;
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= out_rows * nb) return;
    const int64_t out_r = bi / nb;
    const int b = (int) (bi % nb);
    const int64_t src_r = vocab_dev ? (int64_t) vocab_dev[out_r] : out_r;
    if (src_r < 0 || src_r >= src_rows) {
        hi2[bi] = make_uint2(0u, 0u);
        lo2[bi] = make_uint2(0u, 0u);
        scales[bi] = 0u;
        return;
    }

    uint32_t hx = 0u, hy = 0u, lx = 0u, ly = 0u;
    if (src_type == 2u) {   // Q4_0: exact lossless Split-2/2 repack without float dequantization
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 18u;
        scales[bi] = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const uint8_t* qb = blk + 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int sh = 2 * j;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint8_t byte = qb[j * 4 + l];
                const uint32_t q0 = (uint32_t) (byte & 15u);
                const uint32_t q1 = (uint32_t) (byte >> 4);
                hx |= (q0 >> 2) << (l * 8 + sh);
                lx |= (q0 & 3u) << (l * 8 + sh);
                hy |= (q1 >> 2) << (l * 8 + sh);
                ly |= (q1 & 3u) << (l * 8 + sh);
            }
        }
    } else {
        float v[32];
        dhq4_dequant_block32(src, src_type, n_in, src_r, b, v);
        float amax = 0.0f, mx = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float a = fabsf(v[i]);
            if (a > amax) {
                amax = a;
                mx = v[i];
            }
        }
        const float d = mx / -8.0f;
        const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
        scales[bi] = __half_as_ushort(__float2half(d));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int sh = 2 * j;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = j * 4 + l;
                int q0 = (int) (v[i] * inv + 8.5f);
                int q1 = (int) (v[i + 16] * inv + 8.5f);
                q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                hx |= ((uint32_t) q0 >> 2) << (l * 8 + sh);
                lx |= ((uint32_t) q0 & 3u) << (l * 8 + sh);
                hy |= ((uint32_t) q1 >> 2) << (l * 8 + sh);
                ly |= ((uint32_t) q1 & 3u) << (l * 8 + sh);
            }
        }
    }
    hi2[bi] = make_uint2(hx, hy);
    lo2[bi] = make_uint2(lx, ly);
}

// Quantize x[n_in] into planar int8 xq, float xd, raw int32 xsum, and reset control block for graph safety.
__global__ void __launch_bounds__(256) dhq4_quant_act_split22_kernel(
    const float* __restrict__ x, int n_in, int8_t* __restrict__ xq, float* __restrict__ xd,
    int32_t* __restrict__ xsum_raw, Dhq4Split22Ctrl* __restrict__ ctrl) {
    const int nb = n_in >> 5;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctrl->max_ord = 0x007FFFFFu;   // -INFINITY in monotonic ordered u32
        ctrl->done_cnt = 0u;
        ctrl->cand_cnt = 0u;
    }
    if (blk >= nb) return;

    const float v = x[(size_t) blk * 32u + lane];
    const float amax = dhq4_warp_max_f32(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    xq[(size_t) blk * 32u + lane] = (int8_t) q;
    const int qsum = dhq4_warp_sum_i32(q);
    if (lane == 0) {
        xd[blk] = d;
        xsum_raw[blk] = qsum;
    }
}

// Stage 1: Coarse 2-bit scan (`hi2`) reading half the code bytes via LDG.E.128 when (nb & 1) == 0.
// Zero SMEM bank conflicts via odd inner strides [32][17] and [32][5]. Generic over n_in % 32 == 0, n_rows > 0.
__global__ void __launch_bounds__(256) dhq4_split22_stage1_kernel(
    const uint2* __restrict__ hi2, const uint16_t* __restrict__ scales, const int32_t* __restrict__ xq_i32,
    const float* __restrict__ xd, const int32_t* __restrict__ xsum_raw, int n_in, int64_t n_rows, float scale,
    float* __restrict__ y_scratch, Dhq4Split22Ctrl* __restrict__ ctrl) {
    constexpr int kTileBlks = 64;
    constexpr int kRowsPerWarp = 4;
    __shared__ int32_t s_xq[32][17];
    __shared__ float s_xd[32][3];    // [pair][0]=xd0, [1]=xd1
    __shared__ int32_t s_xs[32][3];  // [pair][0]=xs0, [1]=xs1
    __shared__ float s_wmax[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_in >> 5;
    const int64_t row0 = ((int64_t) blockIdx.x * 8 + warp) * kRowsPerWarp;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int u = 0; u < kRowsPerWarp; ++u) acc[u] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += kTileBlks) {
        const int tile_nb = min(kTileBlks, nb - b0);
        // Load tile of up to 64 blocks = 32 pairs into bank-conflict-free SMEM
        for (int i = tid; i < 32 * 16; i += 256) {
            const int p = i >> 4;
            const int w = i & 15;   // 0..7 -> block 2*p, 8..15 -> block 2*p+1
            const int b = b0 + (p * 2 + (w >> 3));
            s_xq[p][w] = (b < nb) ? xq_i32[(size_t) b * 8u + (w & 7)] : 0;
        }
        if (tid < 64) {
            const int p = tid >> 1;
            const int q = tid & 1;
            const int b = b0 + tid;
            s_xd[p][q] = (b < nb) ? xd[b] : 0.0f;
            s_xs[p][q] = (b < nb) ? xsum_raw[b] : 0;
        }
        __syncthreads();

        if (row0 < n_rows) {
            if ((nb & 1) == 0 && (tile_nb == 64 || ((tile_nb & 1) == 0))) {
                const int n_pairs = tile_nb >> 1;
                if (lane < n_pairs) {
                    const uint4* w_ptr[kRowsPerWarp];
                    const uint32_t* s_ptr[kRowsPerWarp];
#pragma unroll
                    for (int u = 0; u < kRowsPerWarp; ++u) {
                        const int64_t r = min(row0 + u, n_rows - 1);
                        const size_t base = (size_t) r * nb + (size_t) b0;
                        w_ptr[u] = reinterpret_cast<const uint4*>(hi2 + base);
                        s_ptr[u] = reinterpret_cast<const uint32_t*>(scales + base);
                    }
                    int32_t x0[8], x1[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        x0[k] = s_xq[lane][k];
                        x1[k] = s_xq[lane][8 + k];
                    }
                    const float xd0 = s_xd[lane][0], xd1 = s_xd[lane][1];
                    const float xs0 = -6.5f * (float) s_xs[lane][0];
                    const float xs1 = -6.5f * (float) s_xs[lane][1];

                    uint4 wv[kRowsPerWarp];
                    uint32_t sv[kRowsPerWarp];
#pragma unroll
                    for (int u = 0; u < kRowsPerWarp; ++u) {
                        wv[u] = dhq4_ldg(w_ptr[u] + lane);
                        sv[u] = dhq4_ldg(s_ptr[u] + lane);
                    }
#pragma unroll
                    for (int u = 0; u < kRowsPerWarp; ++u) {
                        if (row0 + u >= n_rows) break;
                        const int dhi0 = dhq4_split22_dp4a_block(make_uint2(wv[u].x, wv[u].y), x0);
                        const int dhi1 = dhq4_split22_dp4a_block(make_uint2(wv[u].z, wv[u].w), x1);
                        const float dw0 = __half2float(__ushort_as_half((uint16_t) (sv[u] & 0xFFFFu))) * xd0;
                        const float dw1 = __half2float(__ushort_as_half((uint16_t) (sv[u] >> 16))) * xd1;
                        acc[u] = fmaf(dw0, fmaf(4.0f, (float) dhi0, xs0),
                                      fmaf(dw1, fmaf(4.0f, (float) dhi1, xs1), acc[u]));
                    }
                }
            } else {
                for (int tb = lane; tb < tile_nb; tb += 32) {
                    const int p = tb >> 1, q = tb & 1, woff = q * 8;
                    int32_t x[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) x[k] = s_xq[p][woff + k];
                    const float xd_b = s_xd[p][q];
                    const float xs_b = -6.5f * (float) s_xs[p][q];
#pragma unroll
                    for (int u = 0; u < kRowsPerWarp; ++u) {
                        const int64_t r = row0 + u;
                        if (r >= n_rows) break;
                        const size_t idx = (size_t) r * nb + (size_t) (b0 + tb);
                        const uint2 w = dhq4_ldg(hi2 + idx);
                        const float dw = __half2float(__ushort_as_half(dhq4_ldg(scales + idx))) * xd_b;
                        const int dhi = dhq4_split22_dp4a_block(w, x);
                        acc[u] = fmaf(dw, fmaf(4.0f, (float) dhi, xs_b), acc[u]);
                    }
                }
            }
        }
        if (b0 + kTileBlks < nb) __syncthreads();
    }

    float wmax = -INFINITY;
    if (row0 < n_rows) {
#pragma unroll
        for (int u = 0; u < kRowsPerWarp; ++u) {
            const int64_t r = row0 + u;
            if (r >= n_rows) break;
            const float sum = dhq4_warp_sum_f32(acc[u]) * scale;
            if (lane == 0) {
                y_scratch[r] = sum;
                wmax = fmaxf(wmax, sum);
            }
        }
    }
    if (lane == 0) s_wmax[warp] = wmax;
    __syncthreads();
    if (tid == 0) {
        float cmax = s_wmax[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) cmax = fmaxf(cmax, s_wmax[w]);
        if (cmax > -1e37f) atomicMax(&ctrl->max_ord, dhq4_f32_to_ordered_u32(cmax));
    }
}

// Stage 2: 68-CTA online log-sum-exp over surviving candidates (`lo2` exact refinement) + tail `[max-26, max-14)`.
// When `d_spec != nullptr && d_spec->temperature > 0.0f`, also collects exact candidates within `g_max_a - 12.0f`
// into `ctrl->cand_{val,id}` for graph-safe T > 0 sparse speculative rejection sampling.
// SHALE_V08_TP2_PHASE2F_STEP2: optional out_lse[2]={gm, gs} for exact Dual-GPU 40K+40K CPU log-sum-exp merge (0 spill, Graph-safe)
__global__ void __launch_bounds__(256) dhq4_split22_stage2_likeliest_kernel(
    const uint2* __restrict__ lo2, const uint16_t* __restrict__ scales, const int32_t* __restrict__ xq_i32,
    const float* __restrict__ xd, const int32_t* __restrict__ xsum_raw, const float* __restrict__ y_scratch,
    int n_in, int64_t n_rows, float scale, Dhq4Split22Ctrl* __restrict__ ctrl, Likeliest* __restrict__ out_guess,
    const kernels::DraftSpecParams* __restrict__ d_spec, float* __restrict__ out_lse = nullptr) {
    constexpr float kExactMargin = 14.0f;
    constexpr float kTailMargin = 26.0f;
    constexpr float kSpecMargin = 12.0f;

    __shared__ float s_m[8];
    __shared__ float s_s[8];
    __shared__ int32_t s_idx[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_in >> 5;
    const float g_max_a = dhq4_ordered_u32_to_f32(ctrl->max_ord);
    const float exact_thr = g_max_a - kExactMargin;
    const float tail_thr = g_max_a - kTailMargin;
    const float spec_thr = g_max_a - kSpecMargin;
    const bool collect_spec = (d_spec != nullptr && d_spec->temperature > 0.0f);

    float loc_m = -INFINITY, loc_s = 0.0f;
    int32_t loc_idx = 0;

    const int64_t warp_stride = (int64_t) kDhq4Split22Ctas * 8 * 32;
    for (int64_t base = ((int64_t) blockIdx.x * 8 + warp) * 32; base < n_rows; base += warp_stride) {
        const int64_t r = base + lane;
        const float ya = (r < n_rows) ? y_scratch[r] : -INFINITY;
        const bool is_exact = (r < n_rows) && (ya >= exact_thr);
        if ((r < n_rows) && !is_exact && (ya >= tail_thr)) {
            dhq4_lse_merge(loc_m, loc_idx, loc_s, ya, (int32_t) r, 1.0f);
        }
        uint32_t mask = __ballot_sync(0xffffffffu, is_exact);
        while (mask) {
            const int bit = __ffs(mask) - 1;
            mask &= mask - 1u;
            const int64_t rr = base + bit;
            float sum_b = 0.0f;
            for (int b = lane; b < nb; b += 32) {
                const size_t idx = (size_t) rr * nb + (size_t) b;
                const uint2 w = dhq4_ldg(lo2 + idx);
                const float dw = __half2float(__ushort_as_half(dhq4_ldg(scales + idx)));
                int32_t x[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) x[k] = dhq4_ldg(xq_i32 + (size_t) b * 8u + k);
                const int dlo = dhq4_split22_dp4a_block(w, x);
                const float diff = (float) dlo - 1.5f * (float) dhq4_ldg(xsum_raw + b);
                sum_b = fmaf(dw * dhq4_ldg(xd + b), diff, sum_b);
            }
            sum_b = dhq4_warp_sum_f32(sum_b);
            if (lane == bit) {
                const float y_exact = ya + sum_b * scale;
                dhq4_lse_merge(loc_m, loc_idx, loc_s, y_exact, (int32_t) rr, 1.0f);
                if (collect_spec && y_exact >= spec_thr) {
                    const uint32_t cpos = atomicAdd(&ctrl->cand_cnt, 1u);
                    if (cpos < (uint32_t) kDhq4SpecBuf) {
                        ctrl->cand_val[cpos] = y_exact;
                        ctrl->cand_id[cpos] = (int32_t) rr;
                    }
                }
            }
        }
    }

    // Intra-warp merge across 32 lanes
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float pm = __shfl_xor_sync(0xffffffffu, loc_m, off, 32);
        const float ps = __shfl_xor_sync(0xffffffffu, loc_s, off, 32);
        const int32_t pi = __shfl_xor_sync(0xffffffffu, loc_idx, off, 32);
        if ((lane & off) == 0) dhq4_lse_merge(loc_m, loc_idx, loc_s, pm, pi, ps);
    }
    if (lane == 0) {
        s_m[warp] = loc_m;
        s_s[warp] = loc_s;
        s_idx[warp] = loc_idx;
    }
    __syncthreads();

    if (tid == 0) {
        float cm = s_m[0], cs = s_s[0];
        int32_t ci = s_idx[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) dhq4_lse_merge(cm, ci, cs, s_m[w], s_idx[w], s_s[w]);
        ctrl->part_max[blockIdx.x] = cm;
        ctrl->part_sum[blockIdx.x] = cs;
        ctrl->part_idx[blockIdx.x] = ci;
        __threadfence();
        const uint32_t prev = atomicAdd(&ctrl->done_cnt, 1u);
        if (prev == (uint32_t) (kDhq4Split22Ctas - 1)) {
            float gm = ctrl->part_max[0], gs = ctrl->part_sum[0];
            int32_t gi = ctrl->part_idx[0];
            for (int k = 1; k < kDhq4Split22Ctas; ++k) {
                dhq4_lse_merge(gm, gi, gs, ctrl->part_max[k], ctrl->part_idx[k], ctrl->part_sum[k]);
            }
            ctrl->exact_max = gm;
            ctrl->exact_idx = gi;
            ctrl->exact_sum = gs;
            out_guess->token = gi;
            out_guess->prob = gs > 0.0f ? (1.0f / gs) : 0.0f;
            if (out_lse) {
                out_lse[0] = gm;
                out_lse[1] = gs;
            }
        }
    }
}

__device__ __forceinline__ bool dhq4_cand_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Stage 3 (1 block, < 4 us when T > 0; immediate early-return when T <= 0):
// Selects top-64 exact draft candidates in SMEM, applies top_k -> top_p -> min_p -> cap(64) -> temperature -> softmax,
// samples draft token d ~ q_sparse, stores real-vocab q_sparse in `d_slots[d_spec->slot]`, and updates `*out_guess`.
// When `fast_early != 0` (`STRATA_DHQ4_FINALIZE_FAST=1`, default):
//   - Confident 1-hot steps (`top1_raw >= 0.90f`) early-exit in O(1) (~2.7 us, 0-ULP bitwise identical).
//   - Non-1-hot steps (`top_k <= 64 || top_p >= 1.0f`) replace the 2048-element Bitonic Sort + serial FP64 exp loop
//     with exact 4-pass Turing MATCH.ANY radix Top-64 selection + 2-barrier warp-shuffle 64-element Bitonic Sort +
//     parallel FP64 exp reduction. Setting `STRATA_DHQ4_FINALIZE_FAST=0` strictly reverts to the original full sort.
__global__ void __launch_bounds__(256) dhq4_split22_spec_finalize_kernel(
    const Dhq4Split22Ctrl* __restrict__ ctrl, const kernels::DraftSpecParams* __restrict__ d_spec,
    const int32_t* __restrict__ vocab_dev, kernels::DraftDistSlot* __restrict__ d_slots,
    Likeliest* __restrict__ out_guess, int fast_early) {
    if (!d_spec || d_spec->temperature <= 0.0f || !d_slots) return;
    const int slot = d_spec->slot;
    if (slot < 0 || slot >= kernels::kSpecMaxSlots) return;

    const int tid = int(threadIdx.x);
    uint32_t raw_cnt = ctrl->cand_cnt;
    int cnt = (raw_cnt > (uint32_t) kDhq4SpecBuf) ? kDhq4SpecBuf : int(raw_cnt);

    if (cnt <= 0) {
        if (tid == 0) {
            const int32_t cid = ctrl->exact_idx;
            const int32_t rid = vocab_dev ? vocab_dev[cid] : cid;
            kernels::DraftDistSlot& ds = d_slots[slot];
            ds.draft_id = rid;
            ds.draft_prob = 1.0f;
            ds.count = 1;
            ds.id[0] = rid;
            ds.prob[0] = 1.0f;
            out_guess->token = cid;
            out_guess->prob = 0.95f;
        }
        return;
    }

    const float top1_raw = (ctrl->exact_sum > 0.0f) ? (1.0f / ctrl->exact_sum) : 1.0f;
    if (fast_early && top1_raw >= 0.90f) {
        if (tid == 0) {
            const int32_t cid = ctrl->exact_idx;
            const int32_t rid = vocab_dev ? vocab_dev[cid] : cid;
            kernels::DraftDistSlot& ds = d_slots[slot];
            ds.draft_id = rid;
            ds.draft_prob = 1.0f;
            ds.count = 1;
            ds.id[0] = rid;
            ds.prob[0] = 1.0f;
            out_guess->token = cid;
            out_guess->prob = top1_raw;
        }
        return;
    }

    __shared__ float s_val[kDhq4SpecBuf];
    __shared__ int32_t s_id[kDhq4SpecBuf];

#if !defined(__HIPCC__)
    const int top_k_cfg = d_spec->top_k;
    const float top_p_cfg = d_spec->top_p;
    if (fast_early && (top_k_cfg <= kernels::kSpecMaxCand || top_p_cfg >= 1.0f)) {
        __shared__ uint32_t s_hist[256];
        __shared__ uint32_t s_wsum[8];
        __shared__ float s_top_val[kernels::kSpecMaxCand];
        __shared__ int32_t s_top_id[kernels::kSpecMaxCand];
        __shared__ double s_exp[kernels::kSpecMaxCand];
        __shared__ float s_p_f32[kernels::kSpecMaxCand];
        __shared__ double s_wsum_d[8];
        __shared__ uint32_t s_pivot_bin;
        __shared__ int s_pivot_above;
        __shared__ int s_pivot_cnt;
        __shared__ uint32_t s_top_cnt;
        __shared__ float s_max_l;
        __shared__ int s_cnt_after;
        __shared__ int s_final_keep;
        __shared__ int s_need_tail;
        __shared__ double s_top64_sum;
        __shared__ double s_tail_sum;

        const int warp = tid >> 5;
        const int lane = tid & 31;
        int top_n = (cnt < kernels::kSpecMaxCand) ? cnt : kernels::kSpecMaxCand;

        if (cnt <= kernels::kSpecMaxCand) {
            if (tid < cnt) {
                s_top_val[tid] = ctrl->cand_val[tid];
                s_top_id[tid] = ctrl->cand_id[tid];
            }
            __syncthreads();
        } else {
            // Load candidates once into SMEM (each thread owns its stride i = tid + 256*k)
            for (int i = tid; i < cnt; i += 256) {
                s_val[i] = ctrl->cand_val[i];
                s_id[i] = ctrl->cand_id[i];
            }
            const int lim_loop = (cnt + 255) & ~255;

            // Exact 4-pass descending radix select on ordered float bits for rank-64 threshold
            uint32_t prefix = 0u;
            uint32_t mask = 0u;
            int rem = kernels::kSpecMaxCand;
            bool exact_no_ties = false;

            for (int shift = 24; shift >= 0; shift -= 8) {
                s_hist[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < lim_loop; i += 256) {
                    bool active = false;
                    uint32_t bin = 0u;
                    if (i < cnt) {
                        const uint32_t o = dhq4_f32_to_ordered_u32_canon(s_val[i]);
                        if ((o & mask) == prefix) {
                            active = true;
                            bin = (o >> shift) & 255u;
                        }
                    }
                    const uint32_t amask = __ballot_sync(0xffffffffu, active);
                    if (active) {
                        const uint32_t mm = __match_any_sync(amask, bin);
                        if (lane == (__ffs(mm) - 1)) atomicAdd(&s_hist[bin], (uint32_t) __popc(mm));
                    }
                }
                __syncthreads();

                const uint32_t h = s_hist[255 - tid];
                uint32_t wsum = h;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t prev = __shfl_up_sync(0xffffffffu, wsum, off, 32);
                    if (lane >= off) wsum += prev;
                }
                if (lane == 31) s_wsum[warp] = wsum;
                __syncthreads();
                if (tid == 0) {
                    uint32_t acc = 0u;
                    for (int w = 0; w < 8; ++w) {
                        const uint32_t c = s_wsum[w];
                        s_wsum[w] = acc;
                        acc += c;
                    }
                }
                __syncthreads();
                const uint32_t inc = s_wsum[warp] + wsum;
                const uint32_t exc = inc - h;
                if (exc < (uint32_t) rem && inc >= (uint32_t) rem) {
                    s_pivot_bin = (uint32_t) (255 - tid);
                    s_pivot_above = (int) exc;
                    s_pivot_cnt = (int) h;
                }
                __syncthreads();

                prefix |= (s_pivot_bin << shift);
                mask |= (255u << shift);
                rem -= s_pivot_above;
                if (rem == s_pivot_cnt) {
                    exact_no_ties = true;
                    break;
                }
            }

            const uint32_t thr_ord = prefix;
            uint32_t id_prefix = 0u;
            bool id_exact = false;
            if (!exact_no_ties) {
                // Rare boundary float tie: exact 4-pass radix select on (~id) so smaller token IDs win
                uint32_t id_mask = 0u;
                int id_rem = rem;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    s_hist[tid] = 0u;
                    __syncthreads();
                    for (int i = tid; i < lim_loop; i += 256) {
                        bool active = false;
                        uint32_t bin = 0u;
                        if (i < cnt && dhq4_f32_to_ordered_u32_canon(s_val[i]) == thr_ord) {
                            const uint32_t id_key = 0xFFFFFFFFu ^ (uint32_t) s_id[i];
                            if ((id_key & id_mask) == id_prefix) {
                                active = true;
                                bin = (id_key >> shift) & 255u;
                            }
                        }
                        const uint32_t amask = __ballot_sync(0xffffffffu, active);
                        if (active) {
                            const uint32_t mm = __match_any_sync(amask, bin);
                            if (lane == (__ffs(mm) - 1)) atomicAdd(&s_hist[bin], (uint32_t) __popc(mm));
                        }
                    }
                    __syncthreads();

                    const uint32_t h = s_hist[255 - tid];
                    uint32_t wsum = h;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const uint32_t prev = __shfl_up_sync(0xffffffffu, wsum, off, 32);
                        if (lane >= off) wsum += prev;
                    }
                    if (lane == 31) s_wsum[warp] = wsum;
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t acc = 0u;
                        for (int w = 0; w < 8; ++w) {
                            const uint32_t c = s_wsum[w];
                            s_wsum[w] = acc;
                            acc += c;
                        }
                    }
                    __syncthreads();
                    const uint32_t inc = s_wsum[warp] + wsum;
                    const uint32_t exc = inc - h;
                    if (exc < (uint32_t) id_rem && inc >= (uint32_t) id_rem) {
                        s_pivot_bin = (uint32_t) (255 - tid);
                        s_pivot_above = (int) exc;
                        s_pivot_cnt = (int) h;
                    }
                    __syncthreads();

                    id_prefix |= (s_pivot_bin << shift);
                    id_mask |= (255u << shift);
                    id_rem -= s_pivot_above;
                    if (id_rem == s_pivot_cnt) {
                        id_exact = true;
                        break;
                    }
                }
            }

            // Collect exact Top-64 into s_top_{val,id}, marking consumed entries via s_id[i] = -1
            if (tid == 0) s_top_cnt = 0u;
            __syncthreads();
            for (int i = tid; i < cnt; i += 256) {
                const uint32_t o = dhq4_f32_to_ordered_u32_canon(s_val[i]);
                bool take = false;
                if (exact_no_ties) {
                    take = (o >= thr_ord);
                } else if (o > thr_ord) {
                    take = true;
                } else if (o == thr_ord) {
                    const uint32_t id_key = 0xFFFFFFFFu ^ (uint32_t) s_id[i];
                    take = id_exact ? (id_key >= id_prefix) : (id_key > id_prefix);
                }
                if (take) {
                    const uint32_t pos = atomicAdd(&s_top_cnt, 1u);
                    if (pos < (uint32_t) kernels::kSpecMaxCand) {
                        s_top_val[pos] = s_val[i];
                        s_top_id[pos] = s_id[i];
                        s_id[i] = -1;
                    }
                }
            }
            __syncthreads();
            if (!exact_no_ties && !id_exact && s_top_cnt < (uint32_t) kernels::kSpecMaxCand) {
                for (int i = tid; i < cnt; i += 256) {
                    if (s_id[i] >= 0 && dhq4_f32_to_ordered_u32_canon(s_val[i]) == thr_ord) {
                        const uint32_t id_key = 0xFFFFFFFFu ^ (uint32_t) s_id[i];
                        if (id_key == id_prefix) {
                            const uint32_t pos = atomicAdd(&s_top_cnt, 1u);
                            if (pos < (uint32_t) kernels::kSpecMaxCand) {
                                s_top_val[pos] = s_val[i];
                                s_top_id[pos] = s_id[i];
                                s_id[i] = -1;
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Exact 64-element warp-shuffle Bitonic Sort on warps 0..1 (only 2 __syncthreads() total!)
        float bv = -3.402823466e+38f;
        int32_t bi = INT32_MAX;
        if (tid < kernels::kSpecMaxCand) {
            if (tid < top_n) {
                bv = s_top_val[tid];
                bi = s_top_id[tid];
            }
            for (int k = 2; k <= 32; k <<= 1) {
                const bool dir = ((tid & k) == 0);
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const float pv = __shfl_xor_sync(0xffffffffu, bv, j, 32);
                    const int32_t pid = __shfl_xor_sync(0xffffffffu, bi, j, 32);
                    const bool want_better = (dir == ((tid & j) == 0));
                    const bool p_better = dhq4_cand_better(pv, pid, bv, bi);
                    const bool t_better = dhq4_cand_better(bv, bi, pv, pid);
                    if ((want_better && p_better) || (!want_better && t_better)) {
                        bv = pv;
                        bi = pid;
                    }
                }
            }
            s_top_val[tid] = bv;
            s_top_id[tid] = bi;
        }
        __syncthreads();

        if (tid < kernels::kSpecMaxCand) {
            // k = 64, j = 32 across warp 0 and warp 1
            const float pv32 = s_top_val[tid ^ 32];
            const int32_t pid32 = s_top_id[tid ^ 32];
            const bool wb32 = ((tid & 32) == 0);
            if ((wb32 && dhq4_cand_better(pv32, pid32, bv, bi)) ||
                (!wb32 && dhq4_cand_better(bv, bi, pv32, pid32))) {
                bv = pv32;
                bi = pid32;
            }
            // k = 64, j = 16, 8, 4, 2, 1 purely inside each warp
            for (int j = 16; j > 0; j >>= 1) {
                const float pv = __shfl_xor_sync(0xffffffffu, bv, j, 32);
                const int32_t pid = __shfl_xor_sync(0xffffffffu, bi, j, 32);
                const bool want_better = ((tid & j) == 0);
                const bool p_better = dhq4_cand_better(pv, pid, bv, bi);
                const bool t_better = dhq4_cand_better(bv, bi, pv, pid);
                if ((want_better && p_better) || (!want_better && t_better)) {
                    bv = pv;
                    bi = pid;
                }
            }
            s_top_val[tid] = bv;
            s_top_id[tid] = bi;
        }
        __syncthreads();

        if (tid == 0) {
            int c_eff = cnt;
            if (ctrl->exact_max > s_top_val[0] ||
                (ctrl->exact_max == s_top_val[0] && ctrl->exact_idx != s_top_id[0])) {
                const int lim = (c_eff < kernels::kSpecMaxCand) ? c_eff : (kernels::kSpecMaxCand - 1);
                for (int i = lim; i > 0; --i) {
                    s_top_val[i] = s_top_val[i - 1];
                    s_top_id[i] = s_top_id[i - 1];
                }
                s_top_val[0] = ctrl->exact_max;
                s_top_id[0] = ctrl->exact_idx;
                if (c_eff < kDhq4SpecBuf) ++c_eff;
            }
            s_cnt_after = c_eff;
            s_max_l = s_top_val[0];
            s_tail_sum = 0.0;
        }
        __syncthreads();

        const int cnt_eff = s_cnt_after;
        const float max_l = s_max_l;
        const int top_eff = (cnt_eff < kernels::kSpecMaxCand) ? cnt_eff : kernels::kSpecMaxCand;

        // Parallel FP64 exp for top-64; skip 2048-elem tail exp whenever exact upper bound proves cand_sum <= exact_sum
        if (top_p_cfg < 1.0f && cnt_eff > 1) {
            if (tid < top_eff) {
                s_exp[tid] = exp(double(s_top_val[tid] - max_l));
            }
            __syncthreads();
            if (tid == 0) {
                const int keep0 = (top_k_cfg > 0 && top_k_cfg < cnt_eff) ? top_k_cfg : cnt_eff;
                const int lim0 = (keep0 < top_eff) ? keep0 : top_eff;
                double tsum = 0.0;
                for (int i = 0; i < lim0; ++i) tsum += s_exp[i];
                s_top64_sum = tsum;
                int need = 0;
                if (top_k_cfg == 0 && cnt > kernels::kSpecMaxCand) {
                    const double ub =
                        tsum + double(cnt - kernels::kSpecMaxCand) * s_exp[kernels::kSpecMaxCand - 1] * (1.0 + 1e-12);
                    if (ub > double(ctrl->exact_sum)) need = 1;
                }
                s_need_tail = need;
            }
            __syncthreads();
            if (s_need_tail) {
                double loc_tail = 0.0;
                for (int i = tid; i < cnt; i += 256) {
                    if (s_id[i] >= 0) loc_tail += exp(double(s_val[i] - max_l));
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) loc_tail += __shfl_xor_sync(0xffffffffu, loc_tail, off, 32);
                if (lane == 0) s_wsum_d[warp] = loc_tail;
                __syncthreads();
                if (tid == 0) {
                    double ts = 0.0;
                    for (int w = 0; w < 8; ++w) ts += s_wsum_d[w];
                    s_tail_sum = ts;
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            int keep = (top_k_cfg > 0 && top_k_cfg < cnt_eff) ? top_k_cfg : cnt_eff;
            const int lim_top = (keep < top_eff) ? keep : top_eff;

            if (top_p_cfg < 1.0f && keep > 1) {
                double cand_sum = s_top64_sum;
                if (s_need_tail) cand_sum += s_tail_sum;
                const double denom = (top_k_cfg == 0) ? fmax(double(ctrl->exact_sum), cand_sum) : cand_sum;
                if (denom > 0.0) {
                    double cum = 0.0;
                    int new_keep = lim_top;
                    for (int i = 0; i < lim_top; ++i) {
                        cum += s_exp[i] / denom;
                        if (cum >= double(top_p_cfg)) {
                            new_keep = i + 1;
                            break;
                        }
                    }
                    keep = new_keep;
                }
            }

            if (keep > top_eff) keep = top_eff;

            const float min_p = d_spec->min_p;
            if (min_p > 0.0f && keep > 1) {
                const float floor_l = max_l + logf(min_p);
                int new_keep = 1;
                while (new_keep < keep && s_top_val[new_keep] >= floor_l) ++new_keep;
                keep = new_keep;
            }
            s_final_keep = keep;
        }
        __syncthreads();

        const int keep = s_final_keep;
        const float temperature = d_spec->temperature;
        const float inv_t = 1.0f / temperature;
        if (tid < keep) {
            s_p_f32[tid] = float(exp(double((s_top_val[tid] - max_l) * inv_t)));
        }
        __syncthreads();

        if (tid == 0) {
            double sum_p = 0.0;
            for (int i = 0; i < keep; ++i) sum_p += double(s_p_f32[i]);
            const double inv_sum_p = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
            for (int i = 0; i < keep; ++i) s_p_f32[i] = float(double(s_p_f32[i]) * inv_sum_p);

            const double target = double(d_spec->u);
            double acc = 0.0;
            int chosen = keep - 1;
            for (int i = 0; i < keep; ++i) {
                acc += double(s_p_f32[i]);
                if (acc >= target) {
                    chosen = i;
                    break;
                }
            }

            kernels::DraftDistSlot& ds = d_slots[slot];
            const int32_t chosen_compact = s_top_id[chosen];
            const int32_t chosen_real = vocab_dev ? vocab_dev[chosen_compact] : chosen_compact;
            ds.draft_id = chosen_real;
            ds.draft_prob = s_p_f32[chosen];
            ds.count = keep;
            for (int i = 0; i < keep; ++i) {
                const int32_t ci = s_top_id[i];
                ds.id[i] = vocab_dev ? vocab_dev[ci] : ci;
                ds.prob[i] = s_p_f32[i];
            }

            out_guess->token = chosen_compact;
            const float ratio = (s_p_f32[0] > 0.0f) ? fminf(1.0f, s_p_f32[chosen] / s_p_f32[0]) : 1.0f;
            out_guess->prob = (chosen == 0) ? top1_raw : (top1_raw * powf(ratio, temperature));
        }
        return;
    }
#endif

    int pad = 1;
    while (pad < cnt) pad <<= 1;

    for (int i = tid; i < pad; i += 256) {
        if (i < cnt) {
            s_val[i] = ctrl->cand_val[i];
            s_id[i] = ctrl->cand_id[i];
        } else {
            s_val[i] = -3.402823466e+38f;
            s_id[i] = INT32_MAX;
        }
    }
    __syncthreads();

    for (int k = 2; k <= pad; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < pad; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const float va = s_val[i], vb = s_val[ixj];
                    const int32_t ia = s_id[i], ib = s_id[ixj];
                    const bool asc = ((i & k) == 0);
                    const bool b_better = dhq4_cand_better(vb, ib, va, ia);
                    if ((asc && b_better) || (!asc && !b_better && (va != vb || ia != ib))) {
                        s_val[i] = vb;
                        s_id[i] = ib;
                        s_val[ixj] = va;
                        s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        // Guarantee true Stage-2 argmax is present even if cand_cnt overflowed kDhq4SpecBuf.
        if (ctrl->exact_max > s_val[0] || (ctrl->exact_max == s_val[0] && ctrl->exact_idx != s_id[0])) {
            const int lim = (cnt < kernels::kSpecMaxCand) ? cnt : (kernels::kSpecMaxCand - 1);
            for (int i = lim; i > 0; --i) {
                s_val[i] = s_val[i - 1];
                s_id[i] = s_id[i - 1];
            }
            s_val[0] = ctrl->exact_max;
            s_id[0] = ctrl->exact_idx;
            if (cnt < kDhq4SpecBuf) ++cnt;
        }

        const int top_k = d_spec->top_k;
        const float top_p = d_spec->top_p;
        const float min_p = d_spec->min_p;
        const float temperature = d_spec->temperature;

        // When draft is already very confident (top1_raw >= 0.90), use 1-hot q = {id[0]: 1.0} (still 100% lossless
        // under Leviathan rejection sampling!) to avoid noisy Q4_0 tail misfires breaking long code streaks.
        int keep = (top1_raw >= 0.90f) ? 1 : ((top_k > 0 && top_k < cnt) ? top_k : cnt);
        const float max_l = s_val[0];

        if (top_p < 1.0f && keep > 1) {
            double cand_sum = 0.0;
            for (int i = 0; i < keep; ++i) cand_sum += exp(double(s_val[i] - max_l));
            double denom = (top_k == 0) ? fmax(double(ctrl->exact_sum), cand_sum) : cand_sum;
            if (denom > 0.0) {
                double cum = 0.0;
                int new_keep = keep;
                for (int i = 0; i < keep; ++i) {
                    cum += exp(double(s_val[i] - max_l)) / denom;
                    if (cum >= double(top_p)) {
                        new_keep = i + 1;
                        break;
                    }
                }
                keep = new_keep;
            }
        }

        if (min_p > 0.0f && keep > 1) {
            const float floor_l = max_l + logf(min_p);
            int new_keep = 1;
            while (new_keep < keep && s_val[new_keep] >= floor_l) ++new_keep;
            keep = new_keep;
        }

        if (keep > kernels::kSpecMaxCand) keep = kernels::kSpecMaxCand;

        const float inv_t = 1.0f / temperature;
        double sum_p = 0.0;
        for (int i = 0; i < keep; ++i) {
            const float p = float(exp(double((s_val[i] - max_l) * inv_t)));
            s_val[i] = p;
            sum_p += double(p);
        }
        const double inv_sum_p = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
        for (int i = 0; i < keep; ++i) s_val[i] = float(double(s_val[i]) * inv_sum_p);

        const double target = double(d_spec->u);
        double acc = 0.0;
        int chosen = keep - 1;
        for (int i = 0; i < keep; ++i) {
            acc += double(s_val[i]);
            if (acc >= target) {
                chosen = i;
                break;
            }
        }

        kernels::DraftDistSlot& ds = d_slots[slot];
        const int32_t chosen_compact = s_id[chosen];
        const int32_t chosen_real = vocab_dev ? vocab_dev[chosen_compact] : chosen_compact;
        ds.draft_id = chosen_real;
        ds.draft_prob = s_val[chosen];
        ds.count = keep;
        for (int i = 0; i < keep; ++i) {
            const int32_t ci = s_id[i];
            ds.id[i] = vocab_dev ? vocab_dev[ci] : ci;
            ds.prob[i] = s_val[i];
        }

        out_guess->token = chosen_compact;
        // True untempered draft probability of the chosen token (identical to 1/exact_sum when chosen==0).
        const float ratio = (s_val[0] > 0.0f) ? fminf(1.0f, s_val[chosen] / s_val[0]) : 1.0f;
        out_guess->prob = (chosen == 0) ? top1_raw : (top1_raw * powf(ratio, temperature));
    }
}

}  // namespace

size_t q4_draft_head_bytes(int n_in, int64_t n_rows) {
    if (n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0)
        throw std::invalid_argument("q4_draft_head_bytes: n_in must be a positive multiple of 32 and n_rows > 0");
    const size_t codes_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 2));
    const size_t scales_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 32) * sizeof(uint16_t));
    return codes_bytes + scales_bytes;
}

size_t q4_draft_head_act_bytes(int n_in, int max_cols) {
    if (n_in <= 0 || (n_in % 32) != 0 || max_cols <= 0)
        throw std::invalid_argument("q4_draft_head_act_bytes: n_in must be a positive multiple of 32 and max_cols > 0");
    const size_t nb = (size_t) (n_in / 32);
    const size_t xq_bytes = dhq4_align256((size_t) max_cols * (size_t) n_in);
    const size_t xd_bytes = dhq4_align256((size_t) max_cols * nb * sizeof(float));
    const size_t xs_bytes = dhq4_align256((size_t) max_cols * nb * sizeof(int32_t));
    return xq_bytes + xd_bytes + xs_bytes;
}

void q4_draft_head_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                        const int32_t* vocab_dev, int64_t out_rows, void* dst_q4, void* stream) {
    if (!head_src || !dst_q4 || n_in <= 0 || src_rows <= 0 || out_rows <= 0)
        throw std::invalid_argument("q4_draft_head_pack: invalid pointer or shape");
    if (!q4_draft_head_type_supported(src_type))
        throw std::invalid_argument("q4_draft_head_pack: unsupported GGUF type " + std::to_string(src_type));
    const int align = q4_draft_head_type_align(src_type);
    if ((n_in % align) != 0)
        throw std::invalid_argument("q4_draft_head_pack: n_in=" + std::to_string(n_in) + " must be a multiple of " +
                                    std::to_string(align) + " for GGUF type " + std::to_string(src_type));
    if (!vocab_dev && out_rows > src_rows)
        throw std::invalid_argument("q4_draft_head_pack: out_rows exceeds src_rows");

    const size_t codes_bytes = dhq4_align256((size_t) out_rows * (size_t) (n_in / 2));
    uint4* codes_u4 = reinterpret_cast<uint4*>(dst_q4);
    uint16_t* scales = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dst_q4) + codes_bytes);
    const int64_t total_blks = out_rows * (int64_t) (n_in / 32);
    const unsigned grid = (unsigned) ((total_blks + 255) / 256);
    dhq4_pack_kernel<<<grid, 256, 0, dhq4_cs(stream)>>>(static_cast<const uint8_t*>(head_src), src_type, n_in, src_rows,
                                                        vocab_dev, out_rows, codes_u4, scales);
    dhq4_launched("q4_draft_head_pack");
}

void q4_draft_head_gemv(const void* q4_head, const float* x, void* act_buf, float* y, int n_in, int64_t n_rows,
                        int ncols, float scale, void* stream) {
    if (!q4_head || !x || !act_buf || !y || n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0 || ncols <= 0)
        throw std::invalid_argument("q4_draft_head_gemv: invalid pointer or shape");

    const int nb = n_in / 32;
    const size_t codes_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 2));
    const uint4* codes_u4 = reinterpret_cast<const uint4*>(q4_head);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(q4_head) + codes_bytes);

    int col0 = 0;
    while (col0 < ncols) {
        const int nc = std::min(8, ncols - col0);
        const size_t xq_bytes = dhq4_align256((size_t) nc * (size_t) n_in);
        const size_t xd_bytes = dhq4_align256((size_t) nc * (size_t) nb * sizeof(float));
        uint8_t* ab = static_cast<uint8_t*>(act_buf);
        int8_t* xq = reinterpret_cast<int8_t*>(ab);
        float* xd = reinterpret_cast<float*>(ab + xq_bytes);
        int32_t* xs = reinterpret_cast<int32_t*>(ab + xq_bytes + xd_bytes);

        const float* x_sub = x + (size_t) col0 * (size_t) n_in;
        float* y_sub = y + (size_t) col0 * (size_t) n_rows;

        dhq4_quant_act_kernel<<<dim3((unsigned) ((nb + 7) / 8), (unsigned) nc), 256, 0, dhq4_cs(stream)>>>(
            x_sub, n_in, xq, xd, xs);
        dhq4_launched("q4_draft_head_quant_act");

        const unsigned grid = (unsigned) ((n_rows + 31) / 32);
        const int32_t* xq_i32 = reinterpret_cast<const int32_t*>(xq);
        if (nc == 1 && n_in == 2048) {
            dhq4_gemv_k2048_c1_kernel<<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_rows,
                                                                         scale, y_sub);
        } else {
            switch (nc) {
            case 1:
                dhq4_gemv_nc_kernel<1><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 2:
                dhq4_gemv_nc_kernel<2><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 3:
                dhq4_gemv_nc_kernel<3><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 4:
                dhq4_gemv_nc_kernel<4><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 5:
                dhq4_gemv_nc_kernel<5><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 6:
                dhq4_gemv_nc_kernel<6><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 7:
                dhq4_gemv_nc_kernel<7><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            default:
                dhq4_gemv_nc_kernel<8><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            }
        }
        dhq4_launched("q4_draft_head_gemv");
        col0 += nc;
    }
}

void q4_draft_head_gather_rows(const void* src, int64_t row_bytes, const int32_t* vocab_dev, int64_t out_rows,
                               void* dst, void* stream) {
    if (!src || !vocab_dev || !dst || row_bytes <= 0 || out_rows <= 0)
        throw std::invalid_argument("q4_draft_head_gather_rows: invalid pointer or shape");
    dhq4_gather_rows_kernel<<<(unsigned) out_rows, 256, 0, dhq4_cs(stream)>>>(static_cast<const uint8_t*>(src),
                                                                              row_bytes, vocab_dev, out_rows,
                                                                              static_cast<uint8_t*>(dst));
    dhq4_launched("q4_draft_head_gather_rows");
}

void q4_likeliest_remap(const float* logits, int n, const int32_t* vocab_dev, Likeliest* out, void* stream) {
    if (!logits || !out || n <= 0)
        throw std::invalid_argument("q4_likeliest_remap: invalid pointer or n");
    dhq4_likeliest_remap_kernel<<<1, 1024, 0, dhq4_cs(stream)>>>(logits, n, vocab_dev, out);
    dhq4_launched("q4_likeliest_remap");
}

bool q4_draft_head_opt_enabled() {
#if defined(STRATA_USE_HIP)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DRAFT_HEAD_OPT");
        return !(v != nullptr && (v[0] == '0' || v[0] == 'n' || v[0] == 'N'));
    }();
    return on;
#endif
}

size_t q4_draft_head_split22_bytes(int n_in, int64_t n_rows) {
    if (n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0)
        throw std::invalid_argument("q4_draft_head_split22_bytes: n_in must be a positive multiple of 32 and n_rows > 0");
    const size_t plane_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 4));
    const size_t scales_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 32) * sizeof(uint16_t));
    return plane_bytes + scales_bytes + plane_bytes;
}

size_t q4_draft_head_split22_act_bytes(int n_in) {
    if (n_in <= 0 || (n_in % 32) != 0)
        throw std::invalid_argument("q4_draft_head_split22_act_bytes: n_in must be a positive multiple of 32");
    const size_t nb = (size_t) (n_in / 32);
    const size_t xq_bytes = dhq4_align256((size_t) n_in);
    const size_t xd_bytes = dhq4_align256(nb * sizeof(float));
    const size_t xs_bytes = dhq4_align256(nb * sizeof(int32_t));
    const size_t ctrl_bytes = dhq4_align256(sizeof(Dhq4Split22Ctrl));
    return xq_bytes + xd_bytes + xs_bytes + ctrl_bytes;
}

void q4_draft_head_split22_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                                const int32_t* vocab_dev, int64_t out_rows, void* dst_split22, void* stream) {
    if (!head_src || !dst_split22 || n_in <= 0 || src_rows <= 0 || out_rows <= 0)
        throw std::invalid_argument("q4_draft_head_split22_pack: invalid pointer or shape");
    if (!q4_draft_head_type_supported(src_type))
        throw std::invalid_argument("q4_draft_head_split22_pack: unsupported GGUF type " + std::to_string(src_type));
    const int align = q4_draft_head_type_align(src_type);
    if ((n_in % align) != 0)
        throw std::invalid_argument("q4_draft_head_split22_pack: n_in must be a multiple of align");
    if (!vocab_dev && out_rows > src_rows)
        throw std::invalid_argument("q4_draft_head_split22_pack: out_rows exceeds src_rows");

    const size_t plane_bytes = dhq4_align256((size_t) out_rows * (size_t) (n_in / 4));
    const size_t scales_bytes = dhq4_align256((size_t) out_rows * (size_t) (n_in / 32) * sizeof(uint16_t));
    uint8_t* base = static_cast<uint8_t*>(dst_split22);
    uint2* hi2 = reinterpret_cast<uint2*>(base);
    uint16_t* scales = reinterpret_cast<uint16_t*>(base + plane_bytes);
    uint2* lo2 = reinterpret_cast<uint2*>(base + plane_bytes + scales_bytes);
    const int64_t total_blks = out_rows * (int64_t) (n_in / 32);
    const unsigned grid = (unsigned) ((total_blks + 255) / 256);
    dhq4_split22_pack_kernel<<<grid, 256, 0, dhq4_cs(stream)>>>(
        static_cast<const uint8_t*>(head_src), src_type, n_in, src_rows, vocab_dev, out_rows, hi2, scales, lo2);
    dhq4_launched("q4_draft_head_split22_pack");
}

void q4_draft_head_split22_pick(const void* split22_head, const float* x, void* act_buf, float* y_scratch, int n_in,
                                int64_t n_rows, float scale, Likeliest* out_guess, void* stream,
                                const kernels::DraftSpecParams* d_spec, const int32_t* vocab_dev,
                                kernels::DraftDistSlot* d_slots) {
    if (!split22_head || !x || !act_buf || !y_scratch || !out_guess || n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0)
        throw std::invalid_argument("q4_draft_head_split22_pick: invalid pointer or shape");

    const int nb = n_in / 32;
    const size_t plane_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 4));
    const size_t scales_bytes = dhq4_align256((size_t) n_rows * (size_t) nb * sizeof(uint16_t));
    const uint8_t* wbase = static_cast<const uint8_t*>(split22_head);
    const uint2* hi2 = reinterpret_cast<const uint2*>(wbase);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(wbase + plane_bytes);
    const uint2* lo2 = reinterpret_cast<const uint2*>(wbase + plane_bytes + scales_bytes);

    const size_t xq_bytes = dhq4_align256((size_t) n_in);
    const size_t xd_bytes = dhq4_align256((size_t) nb * sizeof(float));
    const size_t xs_bytes = dhq4_align256((size_t) nb * sizeof(int32_t));
    uint8_t* ab = static_cast<uint8_t*>(act_buf);
    int8_t* xq = reinterpret_cast<int8_t*>(ab);
    float* xd = reinterpret_cast<float*>(ab + xq_bytes);
    int32_t* xs = reinterpret_cast<int32_t*>(ab + xq_bytes + xd_bytes);
    Dhq4Split22Ctrl* ctrl = reinterpret_cast<Dhq4Split22Ctrl*>(ab + xq_bytes + xd_bytes + xs_bytes);

    dhq4_quant_act_split22_kernel<<<(unsigned) ((nb + 7) / 8), 256, 0, dhq4_cs(stream)>>>(x, n_in, xq, xd, xs, ctrl);
    dhq4_launched("q4_draft_head_split22_quant");

    const unsigned grid = (unsigned) ((n_rows + 31) / 32);
    const int32_t* xq_i32 = reinterpret_cast<const int32_t*>(xq);
    dhq4_split22_stage1_kernel<<<grid, 256, 0, dhq4_cs(stream)>>>(
        hi2, scales, xq_i32, xd, xs, n_in, n_rows, scale, y_scratch, ctrl);
    dhq4_launched("q4_draft_head_split22_stage1");

    dhq4_split22_stage2_likeliest_kernel<<<kDhq4Split22Ctas, 256, 0, dhq4_cs(stream)>>>(
        lo2, scales, xq_i32, xd, xs, y_scratch, n_in, n_rows, scale, ctrl, out_guess, d_spec);
    dhq4_launched("q4_draft_head_split22_stage2");

    if (d_spec && d_slots) {
        static const int finalize_fast = [] {
            const char* v = std::getenv("STRATA_DHQ4_FINALIZE_FAST");
            return (v != nullptr && (v[0] == '0' || v[0] == 'n' || v[0] == 'N')) ? 0 : 1;
        }();
        dhq4_split22_spec_finalize_kernel<<<1, 256, 0, dhq4_cs(stream)>>>(
            ctrl, d_spec, vocab_dev, d_slots, out_guess, finalize_fast);
        dhq4_launched("q4_draft_head_split22_spec_finalize");
    }
}

void q4_draft_head_split22_pick_lse(const void* split22_head, const float* x, void* act_buf, float* y_scratch,
                                    int n_in, int64_t n_rows, float scale, Likeliest* out_guess, void* stream,
                                    const kernels::DraftSpecParams* d_spec, const int32_t* vocab_dev,
                                    kernels::DraftDistSlot* d_slots, float* out_lse) {
    if (!split22_head || !x || !act_buf || !y_scratch || !out_guess || n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0)
        throw std::invalid_argument("q4_draft_head_split22_pick_lse: invalid pointer or shape");
    const int nb = n_in / 32;
    const size_t plane_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 4));
    const size_t scales_bytes = dhq4_align256((size_t) n_rows * (size_t) nb * sizeof(uint16_t));
    const uint8_t* wbase = static_cast<const uint8_t*>(split22_head);
    const uint2* hi2 = reinterpret_cast<const uint2*>(wbase);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(wbase + plane_bytes);
    const uint2* lo2 = reinterpret_cast<const uint2*>(wbase + plane_bytes + scales_bytes);
    const size_t xq_bytes = dhq4_align256((size_t) n_in);
    const size_t xd_bytes = dhq4_align256((size_t) nb * sizeof(float));
    const size_t xs_bytes = dhq4_align256((size_t) nb * sizeof(int32_t));
    uint8_t* ab = static_cast<uint8_t*>(act_buf);
    int8_t* xq = reinterpret_cast<int8_t*>(ab);
    float* xd = reinterpret_cast<float*>(ab + xq_bytes);
    int32_t* xs = reinterpret_cast<int32_t*>(ab + xq_bytes + xd_bytes);
    Dhq4Split22Ctrl* ctrl = reinterpret_cast<Dhq4Split22Ctrl*>(ab + xq_bytes + xd_bytes + xs_bytes);
    dhq4_quant_act_split22_kernel<<<(unsigned) ((nb + 7) / 8), 256, 0, dhq4_cs(stream)>>>(x, n_in, xq, xd, xs, ctrl);
    dhq4_launched("q4_draft_head_split22_quant");
    const unsigned grid = (unsigned) ((n_rows + 31) / 32);
    const int32_t* xq_i32 = reinterpret_cast<const int32_t*>(xq);
    dhq4_split22_stage1_kernel<<<grid, 256, 0, dhq4_cs(stream)>>>(
        hi2, scales, xq_i32, xd, xs, n_in, n_rows, scale, y_scratch, ctrl);
    dhq4_launched("q4_draft_head_split22_stage1");
    dhq4_split22_stage2_likeliest_kernel<<<kDhq4Split22Ctas, 256, 0, dhq4_cs(stream)>>>(
        lo2, scales, xq_i32, xd, xs, y_scratch, n_in, n_rows, scale, ctrl, out_guess, d_spec, out_lse);
    dhq4_launched("q4_draft_head_split22_stage2");
    if (d_spec && d_slots) {
        static const int finalize_fast = [] {
            const char* v = std::getenv("STRATA_DHQ4_FINALIZE_FAST");
            return (v != nullptr && (v[0] == '0' || v[0] == 'n' || v[0] == 'N')) ? 0 : 1;
        }();
        dhq4_split22_spec_finalize_kernel<<<1, 256, 0, dhq4_cs(stream)>>>(
            ctrl, d_spec, vocab_dev, d_slots, out_guess, finalize_fast);
        dhq4_launched("q4_draft_head_split22_spec_finalize");
    }
}

}  // namespace strata::poly
