// Adapted from ggml-org/llama.cpp 7182ef71e6d5dd0c8ea76486fac134fcd25025d4.
// Original GDN MMA kernel: PR #29353. MIT; see third_party/ggml/LICENSE.
#include "gdn_mma.cuh"
#include "strata/kernels/gdn_mma.hpp"
#include <cmath>
#include <cstddef>
#include <limits>
#include "gdn_mma_helpers.cuh"

#include <climits>
#include <cstdlib>
#include <mutex>
#include <stdexcept>

namespace {
constexpr int D = 128;
#if !defined(__HIPCC__) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_SM75_MMA_AVAILABLE))
// Volta and Turing (sm_75) have no BF16: the hi/lo residual pairs are carried in FP16 halves instead (11+11
// mantissa bits, more than BF16's 8+8, inside FP16's narrower exponent range; this kernel's operands stay
// well within it). mma_pack is the 2-wide packed type the FP16 tensor-core fragments are read as.
using bf16     = __half;
using mma_pack = half2;
#else
using bf16      = nv_bfloat16;
using mma_pack  = nv_bfloat162;
#endif

#if !defined(__HIPCC__) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_SM75_MMA_AVAILABLE))
// The kernel body reads a residual pair back through the BF16 intrinsic; give the same call the FP16
// meaning for the __half elements the Volta/Turing arm stores (this overload hides the BF16 one in the TU).
static __device__ __forceinline__ float __bfloat162float(__half h) { return __half2float(h); }
#endif

template <int R, int C> struct matrix {
    bf16 hi[R * C], lo[R * C];

    static __device__ __forceinline__ int index(int r, int c) {
#if defined(GGML_USE_HIP) || (!defined(__HIPCC__) && defined(VOLTA_MMA_AVAILABLE))
        return r * C + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#elif !defined(__HIPCC__) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_SM75_MMA_AVAILABLE))
        const int   i                    = index(r, c);
        const auto  h                    = __float22half2_rn(x);
        const float2 rounded             = __half22float2(h);
        *reinterpret_cast<__half2 *>(hi + i) = h;
        *reinterpret_cast<__half2 *>(lo + i) =
            __float22half2_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
#if !defined(__HIPCC__) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_SM75_MMA_AVAILABLE))
        const int   i = index(r, c);
        const __half h = __float2half_rn(x);
        hi[i]          = h;
        lo[i]          = __float2half_rn(x - __half2float(h));
#else
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
#endif
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

// sm_75 holds one block/SM for this kernel: the V=32 slice (38,016 B) fits one SM's 64 KiB, the whole-head tile
// (shared<16,128> = 93,312 B) does not. Enforce the slice path's footprint at compile time.
static_assert(sizeof(shared<16, 32>) <= 65536, "sm_75 GDN MMA: the V=32 slice must fit one SM's 64 KiB");

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || \
    (!defined(__HIPCC__) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_SM75_MMA_AVAILABLE)))
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, DATA_LAYOUT_I_MAJOR_MIRRORED>;
using b_tile = a_tile;
#elif !defined(__HIPCC__) && defined(VOLTA_MMA_AVAILABLE)
// Volta arm: the pinned helpers only know ldmatrix (sm_75+) and wmma, so this tile layer is local.
// A warp runs four independent m8n8k4 products, one per quad-pair (lanes 4q..4q+3 and 16+4q..16+4q+3;
// thread j = (lane & 3) + 4 * (lane >> 4) within the pair). acc is a logical 16x16 of four quad-pair
// 8x8 quadrants: pair q owns rows 8*(q >> 1)..+8 and columns 8*(q & 1)..+8, and register l of a thread
// sits at the row/column of the V100-measured mapping documented in qsa_prompt_attn.cu. Operand
// fragments are the per-thread slices: one A row / one B column of 16 k-halves each (k 0..1, 2..3 as
// f16x2 pairs per 4-k step, as in the qsa Volta scorer).
struct vfrag {
    static constexpr int ne = 8;      // __half2 registers: 16 halves, 4 m8n8k4 k-steps of 4
    __half2              x[ne]      = {};
};
struct vfrag_a : vfrag { static constexpr bool IS_A = true;  };
struct vfrag_b : vfrag { static constexpr bool IS_A = false; };
struct vtile {
    static constexpr int ne = 8;      // floats per thread: its quad-pair's 8x8 quadrant fragment
    float                x[ne]      = {};
    static __device__ __forceinline__ int get_i(const int l) {
        const int lane = threadIdx.x & 31, pair = (lane >> 2) & 3;
        return 8 * (pair >> 1) + (lane & 1) + 4 * (lane >> 4) + 2 * ((l >> 1) & 1);
    }
    static __device__ __forceinline__ int get_j(const int l) {
        const int lane = threadIdx.x & 31, pair = (lane >> 2) & 3;
        return 8 * (pair & 1) + (lane & 2) + 4 * (l >> 2) + (l & 1);
    }
};
using acc    = vtile;
using a_tile = vfrag_a;
using b_tile = vfrag_b;
// m8n8k4 row.col: A is the thread's row fragment, B its column fragment; D the quad-pair's 8x8.
__device__ __forceinline__ void mma(acc & d, const a_tile & a, const b_tile & b) {
    // mma.sync.aligned needs every lane of the warp arrived. On Volta's independent thread
    // scheduling a warp is not guaranteed reconverged after lane-divergent code (the q/k prefetch
    // reads, the forward substitution), and the products follow both; re-align explicitly.
    __syncwarp();
    const int * ai = reinterpret_cast<const int *>(a.x);
    const int * bi = reinterpret_cast<const int *>(b.x);
#pragma unroll
    for (int s = 0; s < a_tile::ne / 2; ++s) {
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                     : "+f"(d.x[0]), "+f"(d.x[1]), "+f"(d.x[2]), "+f"(d.x[3]),
                       "+f"(d.x[4]), "+f"(d.x[5]), "+f"(d.x[6]), "+f"(d.x[7])
                     : "r"(ai[2 * s]), "r"(ai[2 * s + 1]), "r"(bi[2 * s]), "r"(bi[2 * s + 1]));
    }
}
#elif !defined(__HIPCC__) && defined(TURING_SM75_MMA_AVAILABLE)
// Turing (sm_75): Ampere-style ldmatrix loads and 16x8 warp layout, but FP16 (half2) fragments and the
// two-step m16n8k8 product in gdn_mma_tiles.cuh. Never Volta's m8n8k4, never nv_bfloat16.
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, half2>;
using b_tile = tile<8, 8, half2>;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#elif !defined(__HIPCC__) && defined(VOLTA_MMA_AVAILABLE)
    // Plain row-major smem and a per-thread fragment gather: quad-pair q takes the A rows / B columns of
    // its own quadrant (A strides 8 rows, B strides 8 columns of the 16x16 tile), thread j of the pair
    // carrying row/column base+j. Along k, the plain load takes 4 consecutive halves of a matrix row and
    // the transposed load 4 halves down a matrix column. Bank conflicts are left as they fall (HIP arm
    // precedent); only the low/high residual half is selected by `low`, as before.
    const int lane = threadIdx.x & 31;
    const int pair = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);
    const int base = row + 8 * (tile_t::IS_A ? (pair >> 1) : (pair & 1)) + jj;
#pragma unroll
    for (int s = 0; s < tile_t::ne / 2; ++s) {
        const int k0 = col + 4 * s;
        __half     h0, h1, h2, h3;
        if constexpr (TRANS) {
            h0 = data[m.index(k0, base)];
            h1 = data[m.index(k0 + 1, base)];
            h2 = data[m.index(k0 + 2, base)];
            h3 = data[m.index(k0 + 3, base)];
        } else {
            h0 = data[m.index(base, k0)];
            h1 = data[m.index(base, k0 + 1)];
            h2 = data[m.index(base, k0 + 2)];
            h3 = data[m.index(base, k0 + 3)];
        }
        t.x[2 * s]         = __halves2half2(h0, h1);
        t.x[2 * s + 1]     = __halves2half2(h2, h3);
    }
#else
    const auto * packed = reinterpret_cast<const mma_pack *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3))

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
template <int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || \
    (!defined(__HIPCC__) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_SM75_MMA_AVAILABLE)))
    static_assert(ggml_cuda_get_physical_warp_size() == 32, "GDN MMA requires 32-lane warps");
    constexpr int WARPS = 8;
#if defined(GGML_USE_HIP) || (!defined(__HIPCC__) && defined(VOLTA_MMA_AVAILABLE))
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &                                         s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int                                      lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int                                      slice = blockIdx.x % (D / V);
    const int                                      h     = (blockIdx.x / (D / V)) % a.H;
    const int                                      seq   = blockIdx.x / ((D / V) * a.H);
    const int                                      v0    = slice * V;
    const int64_t                                  soff  = ((int64_t) seq * a.H + h) * D * D;
    const int64_t                                  qoff  = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t                                  voff  = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t                                  goff  = seq * a.sb3 + h * a.sb1;
    float *                                        out   = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int                                  STATE_TILES = (D / 16) * (V / N);
    constexpr int                                  PER_WARP    = STATE_TILES / WARPS;
    static_assert(STATE_TILES % WARPS == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * WARPS, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        t += warp;
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * lane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4         next_q, next_k;
    if constexpr (PREFETCH) {
        read_qk(0, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / 8; ++j) {
            const int t = warp + 8 * j, d = 4 * lane;
            float4    q, k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + 8 * j, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += 32) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const float previous = __shfl_up_sync(0xffffffff, g, offset, 32);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = __shfl_sync(0xffffffff, g, 31, 32);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + WARPS - 1) / WARPS];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : WARPS)) {
                const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
                acc       qs, ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int   t = r + acc::get_i(i), v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / WARPS].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : WARPS)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += WARPS) {
            float x[(C + 31) / 32];
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                const int col = lane + 32 * j;
                x[j]          = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffff, x[pivot / 32], pivot % 32, 32);
#pragma unroll
                for (int j = 0; j < (C + 31) / 32; ++j) {
                    const int col = lane + 32 * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                if (lane + 32 * j < C) {
                    s.inverse.store(row, lane + 32 * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += WARPS) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += WARPS) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i), v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / WARPS].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += 256) {
            const int   t = i / V, v = i % V, j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3))
}

// The kernel above matches the inspected upstream source except for two preprocessor gate extensions that
// admit the Volta arm (recorded in gdn_mma_provenance.json). The tile layer it compiles against is local.

// Shale v0.4 Milestone 3: Turing sm_75 dedicated 2-CTA/SM GDN MMA kernel (0-ULP identical math to gdn_single<16,32,1>).
// 1. Splits D=128 state staging into two D=64 halves (state_half<64,32> = 8,192 B vs 16,384 B) -> total SMEM drops
//    from 38,016 B to 29,952 B (<= 32 KiB) with 64 KiB carveout, unlocking 2 CTAs/SM = 1 single wave on 68 SMs!
// 2. Balances Phase 1 across all 8 warps (warps 0..3 Gram+P || warps 4..7 Q/K*S[0:64]) and completely hides
//    forward-substitution latency behind Sub-phase 1B (warps 0..3 inverse || warps 4..7 Q/K*S[64:128]+delta).
// 3. Uses 32-bit .shared.b16 ldmatrix, fuses Q/K*state_half (2x fewer state LDSM.T), hoists delta LDSM.T outside
//    the 4-tile state update loop (4x fewer delta LDSM.T), precomputes exp_prefix/exp_to_end, and vectorizes V/out/delta.
#if !defined(__HIPCC__) && defined(TURING_SM75_MMA_AVAILABLE)
struct alignas(128) shared_sm75_16_32 {
    matrix<16, D>  q, k;
    matrix<16, 16> p, inverse;
    matrix<16, 32> delta;
    union {
        matrix<64, 32> state_half;
        matrix<16, 32> solved;
    } scratch;
    float lower[16 * 16];
    float prefix[16];
    float beta[16];
    float exp_prefix[16];
    float exp_to_end[16];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * 16 + c; }
};
static_assert(sizeof(shared_sm75_16_32) <= 32768, "sm_75 2-CTA/SM GDN MMA requires <= 32 KiB SMEM");

// M13 bit2: Single-plane FP16 SMEM matrix (11-bit mantissa > single-plane BF16's 8-bit) with full FP32 register state.
// Cuts SMEM from 30 KiB to 19.8 KiB (fitting full D=128 state without split staging) and cuts TC MMA ops 3x (3 -> 1).
template <int R, int C> struct matrix_f16 {
    bf16 hi[R * C];

    static __device__ __forceinline__ int index(int r, int c) {
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        *reinterpret_cast<__half2 *>(hi + index(r, c)) = __float22half2_rn(x);
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        hi[index(r, c)] = __float2half_rn(x);
    }
};

struct alignas(128) shared_sm75_16_32_f16 {
    matrix_f16<16, D>  q, k;
    matrix_f16<16, 16> p, inverse;
    matrix_f16<16, 32> delta;
    union {
        matrix_f16<D, 32>  state;
        matrix_f16<16, 32> solved;
    } scratch;
    float lower[16 * 16];
    float prefix[16];
    float beta[16];
    float exp_prefix[16];
    float exp_to_end[16];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * 16 + c; }
};
static_assert(sizeof(shared_sm75_16_32_f16) <= 32768, "sm_75 2-CTA/SM F16 GDN MMA requires <= 32 KiB SMEM");

// M15 bit0: C=32 single-plane FP16 SMEM layout (31,232 B <= 32 KiB -> preserves 2 CTAs/SM, 1 wave on 68 SMs).
struct alignas(128) shared_sm75_32_32_f16 {
    matrix_f16<32, D>  q, k;
    matrix_f16<32, 32> p, inverse, delta;
    union {
        matrix_f16<64, 32> state_half;
        matrix_f16<32, 32> solved;
    } scratch;
    float lower[32 * 32];
    float prefix[32];
    float beta[32];
    float exp_prefix[32];
    float exp_to_end[32];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * 32 + c; }
};
static_assert(sizeof(shared_sm75_32_32_f16) <= 32768, "sm_75 2-CTA/SM C=32 F16 GDN MMA requires <= 32 KiB SMEM");

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load_sm75_f16(const matrix_f16<R, C> & m, int row, int col) {
    tile_t t;
    const auto * packed = reinterpret_cast<const half2 *>(m.hi);
    constexpr int stride = C / 2;
    int * xi = reinterpret_cast<int *>(t.x);
    if constexpr (TRANS) {
        const int offset    = col * stride + row / 2;
        const int i         = threadIdx.x & 15;
        const int j         = (tile_t::I == 16) ? ((threadIdx.x >> 4) * 4) : 0;
        const int offset_ij = swizzle<stride, half2>(offset + i * stride + j, i);
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(packed + offset_ij));
        if constexpr (tile_t::I == 16) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(xi[0]), "=r"(xi[2]), "=r"(xi[1]), "=r"(xi[3])
                         : "r"(addr));
        } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(xi[0]), "=r"(xi[1])
                         : "r"(addr));
        }
    } else {
        const int offset    = row * stride + col / 2;
        const int i         = threadIdx.x % tile_t::I;
        const int j         = ((threadIdx.x / tile_t::I) * (tile_t::J / 2)) % tile_t::J;
        const int offset_ij = swizzle<stride, half2>(offset + i * stride + j, i);
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(packed + offset_ij));
        if constexpr (tile_t::I == 16) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3])
                         : "r"(addr));
        } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(xi[0]), "=r"(xi[1])
                         : "r"(addr));
        }
    }
    return t;
}

template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product_sm75_f16(acc & c, const matrix_f16<AR, AC> & a, const matrix_f16<BR, BC> & b,
                                                 int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load_sm75_f16<a_tile, TA>(a, row, k);
        const auto bh = load_sm75_f16<b_tile, TB>(b, col, k);
        mma(c, ah, bh);
    }
}

template <int K>
__device__ __forceinline__ void product_dual_sm75_f16(acc & qs, acc & ks,
                                                      const matrix_f16<16, D> & q, const matrix_f16<16, D> & kmat,
                                                      const matrix_f16<D, 32> & st, int col, int k_off) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto bh = load_sm75_f16<b_tile, true>(st, col, k_off + k);
        const auto qh = load_sm75_f16<a_tile, false>(q, 0, k_off + k);
        mma(qs, qh, bh);
        const auto kh = load_sm75_f16<a_tile, false>(kmat, 0, k_off + k);
        mma(ks, kh, bh);
    }
}

template <int K, int AR>
__device__ __forceinline__ void product_dual_sm75_f16_half(acc & qs, acc & ks,
                                                           const matrix_f16<AR, D> & q, const matrix_f16<AR, D> & kmat,
                                                           const matrix_f16<64, 32> & state_half,
                                                           int row, int col, int k_off) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto bh = load_sm75_f16<b_tile, true>(state_half, col, k);
        const auto qh = load_sm75_f16<a_tile, false>(q, row, k_off + k);
        mma(qs, qh, bh);
        const auto kh = load_sm75_f16<a_tile, false>(kmat, row, k_off + k);
        mma(ks, kh, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store_f16(matrix_f16<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
}

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load_sm75(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t t;
    const auto * packed = reinterpret_cast<const half2 *>(low ? m.lo : m.hi);
    constexpr int stride = C / 2;
    int * xi = reinterpret_cast<int *>(t.x);
    if constexpr (TRANS) {
        const int offset    = col * stride + row / 2;
        const int i         = threadIdx.x & 15;
        const int j         = (tile_t::I == 16) ? ((threadIdx.x >> 4) * 4) : 0;
        const int offset_ij = swizzle<stride, half2>(offset + i * stride + j, i);
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(packed + offset_ij));
        if constexpr (tile_t::I == 16) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(xi[0]), "=r"(xi[2]), "=r"(xi[1]), "=r"(xi[3])
                         : "r"(addr));
        } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(xi[0]), "=r"(xi[1])
                         : "r"(addr));
        }
    } else {
        const int offset    = row * stride + col / 2;
        const int i         = threadIdx.x % tile_t::I;
        const int j         = ((threadIdx.x / tile_t::I) * (tile_t::J / 2)) % tile_t::J;
        const int offset_ij = swizzle<stride, half2>(offset + i * stride + j, i);
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(packed + offset_ij));
        if constexpr (tile_t::I == 16) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3])
                         : "r"(addr));
        } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(xi[0]), "=r"(xi[1])
                         : "r"(addr));
        }
    }
    return t;
}

template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product_sm75(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b,
                                             int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load_sm75<a_tile, TA>(a, row, k, false);
        const auto bh = load_sm75<b_tile, TB>(b, col, k, false);
        {
            const auto al = load_sm75<a_tile, TA>(a, row, k, true);
            mma(c, al, bh);
        }
        {
            const auto bl = load_sm75<b_tile, TB>(b, col, k, true);
            mma(c, ah, bl);
        }
        mma(c, ah, bh);
    }
}

template <int K>
__device__ __forceinline__ void product_dual_sm75(acc & qs, acc & ks,
                                                  const matrix<16, D> & q, const matrix<16, D> & kmat,
                                                  const matrix<64, 32> & state_half, int col, int k_off) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto bh = load_sm75<b_tile, true>(state_half, col, k, false);
        const auto bl = load_sm75<b_tile, true>(state_half, col, k, true);
        {
            const auto qh = load_sm75<a_tile, false>(q, 0, k_off + k, false);
            {
                const auto ql = load_sm75<a_tile, false>(q, 0, k_off + k, true);
                mma(qs, ql, bh);
            }
            mma(qs, qh, bl);
            mma(qs, qh, bh);
        }
        {
            const auto kh = load_sm75<a_tile, false>(kmat, 0, k_off + k, false);
            {
                const auto kl = load_sm75<a_tile, false>(kmat, 0, k_off + k, true);
                mma(ks, kl, bh);
            }
            mma(ks, kh, bl);
            mma(ks, kh, bh);
        }
    }
}
#endif

template <bool FAST_EXP_IO = false>
static __global__ __launch_bounds__(256, 2) void gdn_single_sm75_2cta(ggml_cuda_gdn_mma_args a) {
#if !defined(__HIPCC__) && defined(TURING_SM75_MMA_AVAILABLE)
    constexpr int C = 16, V = 32, WARPS = 8, N = 8, PER_WARP = 4;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &        s     = *reinterpret_cast<shared_sm75_16_32 *>(bytes);
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     tid   = warp * 32 + lane;
    const int     slice = blockIdx.x & 3;
    const int     h     = (blockIdx.x >> 2) % a.H;
    const int     seq   = blockIdx.x / (4 * a.H);
    const int     v0    = slice * V;
    const int64_t soff  = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff  = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff  = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff  = seq * a.sb3 + h * a.sb1;
    float *       out   = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    const int     c_w   = (warp & 3) * N;

    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int r = ((warp + j * WARPS) >> 2) * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c_w + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }

    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        t += warp;
        q = k = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * lane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };

    float4 next_q, next_k;
    read_qk(0, next_q, next_k);

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
        // Load chunk Q/K into SMEM (rows 0..7 from prefetch, rows 8..15 now)
        {
            const int d = 4 * lane;
            s.q.store2(warp, d,     make_float2(next_q.x * a.scale, next_q.y * a.scale));
            s.q.store2(warp, d + 2, make_float2(next_q.z * a.scale, next_q.w * a.scale));
            s.k.store2(warp, d,     make_float2(next_k.x, next_k.y));
            s.k.store2(warp, d + 2, make_float2(next_k.z, next_k.w));
            float4 q1, k1;
            read_qk(t0 + 8, q1, k1);
            s.q.store2(warp + 8, d,     make_float2(q1.x * a.scale, q1.y * a.scale));
            s.q.store2(warp + 8, d + 2, make_float2(q1.z * a.scale, q1.w * a.scale));
            s.k.store2(warp + 8, d,     make_float2(k1.x, k1.y));
            s.k.store2(warp + 8, d + 2, make_float2(k1.z, k1.w));
        }
        // Warp 0: FP32 prefix scan + precompute exp_prefix and exp_to_end
        if (warp == 0) {
            float       g    = (lane < valid) ? a.g[goff + (t0 + lane) * a.sb2] : 0.f;
            const float beta = (lane < valid) ? a.beta[goff + (t0 + lane) * a.sb2] : 0.f;
#pragma unroll
            for (int offset = 1; offset < 16; offset <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, g, offset, 32);
                if (lane >= offset) g += prev;
            }
            const float g_last = __shfl_sync(0xffffffffu, g, valid - 1, 32);
            if (lane < C) {
                s.prefix[lane]     = g;
                s.beta[lane]       = beta;
                s.exp_prefix[lane] = expf(g);
                s.exp_to_end[lane] = expf(g_last - g);
            }
        }
        // Stage first half of state (rows 0..63) into state_half
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = ((warp + j * WARPS) >> 2) * 16;
            store(s.scratch.state_half, state[j], r, c_w);
        }
        __syncthreads();

        if (t0 + C < a.n_tokens) {
            read_qk(t0 + C, next_q, next_k);
        }

        // Sub-phase 1A (100% balanced across all 8 warps):
        //   Warps 0..3: K*K^T (warps 0..1) and Q*K^T (warps 2..3), full D=128 (8 k-steps each)
        //   Warps 4..7: Q*S[0:64] + K*S[0:64] fused (4+4 = 8 k-steps each)
        acc qs, ks;
        if (warp < 4) {
            const bool gram = warp < 2;
            const int  cc0  = (warp & 1) * N;
            acc x;
            if (gram) product_sm75<D>(x, s.k, s.k, 0, cc0);
            else      product_sm75<D>(x, s.q, s.k, 0, cc0);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = acc::get_i(i), cc = cc0 + acc::get_j(i);
                const float v  = (rr < valid && cc <= rr)
                                     ? (FAST_EXP_IO ? (x.x[i] * __expf(s.prefix[rr] - s.prefix[cc]))
                                                    : (x.x[i] * expf(s.prefix[rr] - s.prefix[cc])))
                                     : 0.f;
                if (gram) {
                    if (cc < rr) s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        } else {
            product_dual_sm75<64>(qs, ks, s.q, s.k, s.scratch.state_half, c_w, 0);
        }
        __syncthreads();

        // Stage second half of state (rows 64..127) into state_half[0..63]
#pragma unroll
        for (int j = 2; j < 4; ++j) {
            const int r_local = (((warp + j * WARPS) >> 2) - 4) * 16;
            store(s.scratch.state_half, state[j], r_local, c_w);
        }
        __syncthreads();

        // Sub-phase 1B (100% overlapped):
        //   Warps 0..3: Forward substitution inverse = (I + A)^-1 (4 rows per warp)
        //   Warps 4..7: Finish Q*S[64:128] + K*S[64:128], store delta (store2), save base_output
        acc base_output;
        if (warp < 4) {
#pragma unroll
            for (int row = warp; row < C; row += 4) {
                float x = (lane == row) ? 1.f : ((lane < row) ? -s.lower[s.lower_index(row, lane)] : 0.f);
                for (int pivot = row - 1; pivot > 0; --pivot) {
                    const float xp = __shfl_sync(0xffffffffu, x, pivot, 32);
                    if (lane < pivot) x -= xp * s.lower[s.lower_index(pivot, lane)];
                }
                if (lane < C) s.inverse.store(row, lane, x);
            }
        } else {
            product_dual_sm75<64>(qs, ks, s.q, s.k, s.scratch.state_half, c_w, 64);
#pragma unroll
            for (int i = 0; i < acc::ne; i += 2) {
                const int   t     = acc::get_i(i);
                const int   v     = c_w + acc::get_j(i);
                const float decay = s.exp_prefix[t];
                const float bt    = s.beta[t];
                float v0_val = 0.f, v1_val = 0.f;
                if (t < valid) {
                    const float * vp = a.v + voff + (t0 + t) * a.sv2 + v;
                    if (((uintptr_t) vp & 7) == 0) {
                        const float2 vv2 = FAST_EXP_IO ? __ldg(reinterpret_cast<const float2 *>(vp))
                                                       : *reinterpret_cast<const float2 *>(vp);
                        v0_val = vv2.x;
                        v1_val = vv2.y;
                    } else {
                        v0_val = FAST_EXP_IO ? __ldg(vp)     : vp[0];
                        v1_val = FAST_EXP_IO ? __ldg(vp + 1) : vp[1];
                    }
                }
                s.delta.store2(t, v, make_float2(bt * (v0_val - decay * ks.x[i]),
                                                 bt * (v1_val - decay * ks.x[i + 1])));
                base_output.x[i]     = decay * qs.x[i];
                base_output.x[i + 1] = decay * qs.x[i + 1];
            }
        }
        __syncthreads();

        // Phase 2: solved = inverse * delta (reuses scratch.solved now that state_half is dead)
        if (warp < 4) {
            acc x;
            product_sm75<C, false, true>(x, s.inverse, s.delta, 0, c_w);
            store(s.scratch.solved, x, 0, c_w);
        }
        __syncthreads();

        // Phase 3: out = base_output + P * solved (warps 4..7) + scale solved -> delta (all 8 warps)
        if (warp >= 4) {
            acc x;
            product_sm75<C, false, true>(x, s.p, s.scratch.solved, 0, c_w);
#pragma unroll
            for (int i = 0; i < acc::ne; i += 2) {
                const int t = acc::get_i(i);
                if (t < valid) {
                    const int v = c_w + acc::get_j(i);
                    float * dst_p = out + (t0 + t) * a.H * D + v;
                    const float o0 = base_output.x[i]     + x.x[i];
                    const float o1 = base_output.x[i + 1] + x.x[i + 1];
                    if (((uintptr_t) dst_p & 7) == 0) {
                        if constexpr (FAST_EXP_IO) {
                            __stcs(reinterpret_cast<float2 *>(dst_p), make_float2(o0, o1));
                        } else {
                            *reinterpret_cast<float2 *>(dst_p) = make_float2(o0, o1);
                        }
                    } else {
                        dst_p[0] = o0;
                        dst_p[1] = o1;
                    }
                }
            }
        }
#pragma unroll
        for (int i = tid; i < C * V; i += 256) {
            const int   t = i >> 5, v = i & 31, j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * s.exp_to_end[t]);
        }
        __syncthreads();

        // Phase 4: S = decay(chunk) * S + K^T * delta_scaled (hoist delta B fragment once for all 4 tiles!)
        const float decay = s.exp_prefix[valid - 1];
        const auto  bh_d  = load_sm75<b_tile, true>(s.delta, c_w, 0, false);
        const auto  bl_d  = load_sm75<b_tile, true>(s.delta, c_w, 0, true);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int r = ((warp + j * WARPS) >> 2) * 16;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            const auto ah = load_sm75<a_tile, true>(s.k, r, 0, false);
            {
                const auto al = load_sm75<a_tile, true>(s.k, r, 0, true);
                mma(state[j], al, bh_d);
            }
            mma(state[j], ah, bl_d);
            mma(state[j], ah, bh_d);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int r = ((warp + j * WARPS) >> 2) * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c_w + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif
}

// M13 bit2 / M15 bit1: Single-plane FP16 Tensor Core GDN kernel (C=16, optional FP16 QKV input).
template <bool QKV_F16 = false>
static __global__ __launch_bounds__(256, 2) void gdn_single_sm75_2cta_f16(ggml_cuda_gdn_mma_args a) {
#if !defined(__HIPCC__) && defined(TURING_SM75_MMA_AVAILABLE)
    constexpr int C = 16, V = 32, WARPS = 8, N = 8, PER_WARP = 4;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &        s     = *reinterpret_cast<shared_sm75_16_32_f16 *>(bytes);
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     tid   = warp * 32 + lane;
    const int     slice = blockIdx.x & 3;
    const int     h     = (blockIdx.x >> 2) % a.H;
    const int     seq   = blockIdx.x / (4 * a.H);
    const int     v0    = slice * V;
    const int64_t soff  = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff  = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff  = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff  = seq * a.sb3 + h * a.sb1;
    float *       out   = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    const int     c_w   = (warp & 3) * N;

    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int r = ((warp + j * WARPS) >> 2) * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c_w + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }

    auto load_qk_row = [&](int64_t t_base, int r_local) {
        const int64_t t = t_base + r_local;
        const int d = 4 * lane;
        if constexpr (QKV_F16) {
            uint2 qh = make_uint2(0u, 0u), kh = make_uint2(0u, 0u);
            if (t < a.n_tokens) {
                const int64_t off = qoff + t * a.sq2 + d;
                qh = __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const __half *>(a.q) + off));
                kh = __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const __half *>(a.k) + off));
            }
            if (a.scale == 1.f) {
                *reinterpret_cast<uint32_t *>(s.q.hi + s.q.index(r_local, d))     = qh.x;
                *reinterpret_cast<uint32_t *>(s.q.hi + s.q.index(r_local, d + 2)) = qh.y;
            } else {
                const float2 q01 = __half22float2(*reinterpret_cast<const __half2 *>(&qh.x));
                const float2 q23 = __half22float2(*reinterpret_cast<const __half2 *>(&qh.y));
                s.q.store2(r_local, d,     make_float2(q01.x * a.scale, q01.y * a.scale));
                s.q.store2(r_local, d + 2, make_float2(q23.x * a.scale, q23.y * a.scale));
            }
            *reinterpret_cast<uint32_t *>(s.k.hi + s.k.index(r_local, d))     = kh.x;
            *reinterpret_cast<uint32_t *>(s.k.hi + s.k.index(r_local, d + 2)) = kh.y;
        } else {
            float4 qv = make_float4(0.f, 0.f, 0.f, 0.f), kv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < a.n_tokens) {
                const int64_t off = qoff + t * a.sq2 + d;
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    qv = __ldg(reinterpret_cast<const float4 *>(a.q + off));
                    kv = __ldg(reinterpret_cast<const float4 *>(a.k + off));
                } else {
                    qv = make_float4(__ldg(a.q + off), __ldg(a.q + off + 1), __ldg(a.q + off + 2), __ldg(a.q + off + 3));
                    kv = make_float4(__ldg(a.k + off), __ldg(a.k + off + 1), __ldg(a.k + off + 2), __ldg(a.k + off + 3));
                }
            }
            s.q.store2(r_local, d,     make_float2(qv.x * a.scale, qv.y * a.scale));
            s.q.store2(r_local, d + 2, make_float2(qv.z * a.scale, qv.w * a.scale));
            s.k.store2(r_local, d,     make_float2(kv.x, kv.y));
            s.k.store2(r_local, d + 2, make_float2(kv.z, kv.w));
        }
    };

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
        load_qk_row(t0, warp);
        load_qk_row(t0, warp + 8);
        if (warp == 0) {
            float       g    = (lane < valid) ? a.g[goff + (t0 + lane) * a.sb2] : 0.f;
            const float beta = (lane < valid) ? a.beta[goff + (t0 + lane) * a.sb2] : 0.f;
#pragma unroll
            for (int offset = 1; offset < 16; offset <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, g, offset, 32);
                if (lane >= offset) g += prev;
            }
            const float g_last = __shfl_sync(0xffffffffu, g, valid - 1, 32);
            if (lane < C) {
                s.prefix[lane]     = g;
                s.beta[lane]       = beta;
                s.exp_prefix[lane] = expf(g);
                s.exp_to_end[lane] = expf(g_last - g);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int r = ((warp + j * WARPS) >> 2) * 16;
            store_f16(s.scratch.state, state[j], r, c_w);
        }
        __syncthreads();

        acc qs, ks;
        if (warp < 4) {
            const bool gram = warp < 2;
            const int  cc0  = (warp & 1) * N;
            acc x;
            if (gram) product_sm75_f16<D>(x, s.k, s.k, 0, cc0);
            else      product_sm75_f16<D>(x, s.q, s.k, 0, cc0);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = acc::get_i(i), cc = cc0 + acc::get_j(i);
                const float v  = (rr < valid && cc <= rr) ? x.x[i] * __expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        } else {
            product_dual_sm75_f16<64>(qs, ks, s.q, s.k, s.scratch.state, c_w, 0);
        }
        __syncthreads();

        acc base_output;
        if (warp < 4) {
#pragma unroll
            for (int row = warp; row < C; row += 4) {
                float x = (lane == row) ? 1.f : ((lane < row) ? -s.lower[s.lower_index(row, lane)] : 0.f);
                for (int pivot = row - 1; pivot > 0; --pivot) {
                    const float xp = __shfl_sync(0xffffffffu, x, pivot, 32);
                    if (lane < pivot) x -= xp * s.lower[s.lower_index(pivot, lane)];
                }
                if (lane < C) s.inverse.store(row, lane, x);
            }
        } else {
            product_dual_sm75_f16<64>(qs, ks, s.q, s.k, s.scratch.state, c_w, 64);
#pragma unroll
            for (int i = 0; i < acc::ne; i += 2) {
                const int   t     = acc::get_i(i);
                const int   v     = c_w + acc::get_j(i);
                const float decay = s.exp_prefix[t];
                const float bt    = s.beta[t];
                float v0_val = 0.f, v1_val = 0.f;
                if (t < valid) {
                    if constexpr (QKV_F16) {
                        const __half * vp = reinterpret_cast<const __half *>(a.v) + voff + (t0 + t) * a.sv2 + v;
                        const uint32_t vh = __ldg(reinterpret_cast<const uint32_t *>(vp));
                        const float2 vv2  = __half22float2(*reinterpret_cast<const __half2 *>(&vh));
                        v0_val = vv2.x;
                        v1_val = vv2.y;
                    } else {
                        const float * vp = a.v + voff + (t0 + t) * a.sv2 + v;
                        if (((uintptr_t) vp & 7) == 0) {
                            const float2 vv2 = __ldg(reinterpret_cast<const float2 *>(vp));
                            v0_val = vv2.x;
                            v1_val = vv2.y;
                        } else {
                            v0_val = __ldg(vp);
                            v1_val = __ldg(vp + 1);
                        }
                    }
                }
                s.delta.store2(t, v, make_float2(bt * (v0_val - decay * ks.x[i]),
                                                 bt * (v1_val - decay * ks.x[i + 1])));
                base_output.x[i]     = decay * qs.x[i];
                base_output.x[i + 1] = decay * qs.x[i + 1];
            }
        }
        __syncthreads();

        if (warp < 4) {
            acc x;
            product_sm75_f16<C, false, true>(x, s.inverse, s.delta, 0, c_w);
            store_f16(s.scratch.solved, x, 0, c_w);
        }
        __syncthreads();

        if (warp >= 4) {
            acc x;
            product_sm75_f16<C, false, true>(x, s.p, s.scratch.solved, 0, c_w);
#pragma unroll
            for (int i = 0; i < acc::ne; i += 2) {
                const int t = acc::get_i(i);
                if (t < valid) {
                    const int v = c_w + acc::get_j(i);
                    float * dst_p = out + (t0 + t) * a.H * D + v;
                    const float o0 = base_output.x[i]     + x.x[i];
                    const float o1 = base_output.x[i + 1] + x.x[i + 1];
                    if (((uintptr_t) dst_p & 7) == 0) {
                        __stcs(reinterpret_cast<float2 *>(dst_p), make_float2(o0, o1));
                    } else {
                        dst_p[0] = o0;
                        dst_p[1] = o1;
                    }
                }
            }
        }
#pragma unroll
        for (int i = tid; i < C * V; i += 256) {
            const int   t = i >> 5, v = i & 31, j = s.scratch.solved.index(t, v);
            const float x = __half2float(s.scratch.solved.hi[j]);
            s.delta.store(t, v, x * s.exp_to_end[t]);
        }
        __syncthreads();

        const float decay = s.exp_prefix[valid - 1];
        const auto  bh_d  = load_sm75_f16<b_tile, true>(s.delta, c_w, 0);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int r = ((warp + j * WARPS) >> 2) * 16;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            const auto ah = load_sm75_f16<a_tile, true>(s.k, r, 0);
            mma(state[j], ah, bh_d);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int r = ((warp + j * WARPS) >> 2) * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c_w + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif
}

// M15 bit0: C=32 single-plane FP16 Tensor Core GDN kernel (31,232 B <= 32 KiB -> 2 CTAs/SM, 2x fewer chunk iterations,
// 100% 8-warp utilization in Phase 2/3/4, full FP32 register state, optional FP16 QKV input).
template <bool QKV_F16 = false>
static __global__ __launch_bounds__(256, 2) void gdn_single_sm75_2cta_f16_c32(ggml_cuda_gdn_mma_args a) {
#if !defined(__HIPCC__) && defined(TURING_SM75_MMA_AVAILABLE)
    constexpr int C = 32, V = 32, WARPS = 8, N = 8, PER_WARP = 4;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &        s     = *reinterpret_cast<shared_sm75_32_32_f16 *>(bytes);
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     tid   = warp * 32 + lane;
    const int     slice = blockIdx.x & 3;
    const int     h     = (blockIdx.x >> 2) % a.H;
    const int     seq   = blockIdx.x / (4 * a.H);
    const int     v0    = slice * V;
    const int64_t soff  = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff  = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff  = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff  = seq * a.sb3 + h * a.sb1;
    float *       out   = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    const int     r_t   = (warp >> 2) * 16;   // 0 (warps 0..3) or 16 (warps 4..7)
    const int     c_w   = (warp & 3) * N;     // 0, 8, 16, 24

    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int r = ((warp + j * WARPS) >> 2) * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c_w + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }

    auto load_qk_row = [&](int64_t t_base, int r_local) {
        const int64_t t = t_base + r_local;
        const int d = 4 * lane;
        if constexpr (QKV_F16) {
            uint2 qh = make_uint2(0u, 0u), kh = make_uint2(0u, 0u);
            if (t < a.n_tokens) {
                const int64_t off = qoff + t * a.sq2 + d;
                qh = __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const __half *>(a.q) + off));
                kh = __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const __half *>(a.k) + off));
            }
            if (a.scale == 1.f) {
                *reinterpret_cast<uint32_t *>(s.q.hi + s.q.index(r_local, d))     = qh.x;
                *reinterpret_cast<uint32_t *>(s.q.hi + s.q.index(r_local, d + 2)) = qh.y;
            } else {
                const float2 q01 = __half22float2(*reinterpret_cast<const __half2 *>(&qh.x));
                const float2 q23 = __half22float2(*reinterpret_cast<const __half2 *>(&qh.y));
                s.q.store2(r_local, d,     make_float2(q01.x * a.scale, q01.y * a.scale));
                s.q.store2(r_local, d + 2, make_float2(q23.x * a.scale, q23.y * a.scale));
            }
            *reinterpret_cast<uint32_t *>(s.k.hi + s.k.index(r_local, d))     = kh.x;
            *reinterpret_cast<uint32_t *>(s.k.hi + s.k.index(r_local, d + 2)) = kh.y;
        } else {
            float4 qv = make_float4(0.f, 0.f, 0.f, 0.f), kv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < a.n_tokens) {
                const int64_t off = qoff + t * a.sq2 + d;
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    qv = __ldg(reinterpret_cast<const float4 *>(a.q + off));
                    kv = __ldg(reinterpret_cast<const float4 *>(a.k + off));
                } else {
                    qv = make_float4(__ldg(a.q + off), __ldg(a.q + off + 1), __ldg(a.q + off + 2), __ldg(a.q + off + 3));
                    kv = make_float4(__ldg(a.k + off), __ldg(a.k + off + 1), __ldg(a.k + off + 2), __ldg(a.k + off + 3));
                }
            }
            s.q.store2(r_local, d,     make_float2(qv.x * a.scale, qv.y * a.scale));
            s.q.store2(r_local, d + 2, make_float2(qv.z * a.scale, qv.w * a.scale));
            s.k.store2(r_local, d,     make_float2(kv.x, kv.y));
            s.k.store2(r_local, d + 2, make_float2(kv.z, kv.w));
        }
    };

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            load_qk_row(t0, warp + m * 8);
        }
        if (warp == 0) {
            float       g    = (lane < valid) ? a.g[goff + (t0 + lane) * a.sb2] : 0.f;
            const float beta = (lane < valid) ? a.beta[goff + (t0 + lane) * a.sb2] : 0.f;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, g, offset, 32);
                if (lane >= offset) g += prev;
            }
            const float g_last = __shfl_sync(0xffffffffu, g, valid - 1, 32);
            s.prefix[lane]     = g;
            s.beta[lane]       = beta;
            s.exp_prefix[lane] = expf(g);
            s.exp_to_end[lane] = expf(g_last - g);
        }
        // Stage state half 0 (rows 0..63)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = ((warp + j * WARPS) >> 2) * 16;
            store_f16(s.scratch.state_half, state[j], r, c_w);
        }
        __syncthreads();

        // Sub-phase 1A (100% 8-warp balanced):
        //   All 8 warps: Q*S[0:64] + K*S[0:64] (1 tile/warp)
        //   Warps 0..5:  All 6 lower-triangular tiles of K*K^T -> s.lower
        //   Warps 6..7:  First 2 active tiles of Q*K^T -> s.p + zero 2 upper-triangular tiles of s.p
        acc qs, ks;
        product_dual_sm75_f16_half<64>(qs, ks, s.q, s.k, s.scratch.state_half, r_t, c_w, 0);
        if (warp < 6) {
            const int rr0 = (warp < 2) ? 0 : 16;
            const int cc0 = (warp < 2) ? (warp * 8) : ((warp - 2) * 8);
            acc x;
            product_sm75_f16<D>(x, s.k, s.k, rr0, cc0);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int rr = rr0 + acc::get_i(i), cc = cc0 + acc::get_j(i);
                if (cc < rr) {
                    const float v = (rr < valid) ? x.x[i] * __expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                    s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                }
            }
        } else {
            const int cc0 = (warp - 6) * 8;
            acc x;
            product_sm75_f16<D>(x, s.q, s.k, 0, cc0);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = acc::get_i(i), cc = cc0 + acc::get_j(i);
                const float v  = (rr < valid && cc <= rr) ? x.x[i] * __expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                s.p.store(rr, cc, v);
            }
            const int zc0 = (warp - 4) * 8;
#pragma unroll
            for (int i = 0; i < acc::ne; i += 2) {
                s.p.store2(acc::get_i(i), zc0 + acc::get_j(i), make_float2(0.f, 0.f));
            }
        }
        __syncthreads();

        // Stage state half 1 (rows 64..127)
#pragma unroll
        for (int j = 2; j < 4; ++j) {
            const int r_local = (((warp + j * WARPS) >> 2) - 4) * 16;
            store_f16(s.scratch.state_half, state[j], r_local, c_w);
        }
        __syncthreads();

        // Sub-phase 1B:
        //   All 8 warps: Finish Q*S[64:128] + K*S[64:128], load V, write s.delta, save base_output
        //   Warps 0..3:  Remaining 4 lower-triangular tiles of Q*K^T (rows 16..31) -> s.p
        //   All 8 warps: Forward substitution inverse = (I + A)^-1 (4 rows/warp, 32 lanes = full C=32)
        product_dual_sm75_f16_half<64>(qs, ks, s.q, s.k, s.scratch.state_half, r_t, c_w, 64);
        acc base_output;
#pragma unroll
        for (int i = 0; i < acc::ne; i += 2) {
            const int   t     = r_t + acc::get_i(i);
            const int   v     = c_w + acc::get_j(i);
            const float decay = s.exp_prefix[t];
            const float bt    = s.beta[t];
            float v0_val = 0.f, v1_val = 0.f;
            if (t < valid) {
                if constexpr (QKV_F16) {
                    const __half * vp = reinterpret_cast<const __half *>(a.v) + voff + (t0 + t) * a.sv2 + v;
                    const uint32_t vh = __ldg(reinterpret_cast<const uint32_t *>(vp));
                    const float2 vv2  = __half22float2(*reinterpret_cast<const __half2 *>(&vh));
                    v0_val = vv2.x;
                    v1_val = vv2.y;
                } else {
                    const float * vp = a.v + voff + (t0 + t) * a.sv2 + v;
                    if (((uintptr_t) vp & 7) == 0) {
                        const float2 vv2 = __ldg(reinterpret_cast<const float2 *>(vp));
                        v0_val = vv2.x;
                        v1_val = vv2.y;
                    } else {
                        v0_val = __ldg(vp);
                        v1_val = __ldg(vp + 1);
                    }
                }
            }
            s.delta.store2(t, v, make_float2(bt * (v0_val - decay * ks.x[i]),
                                             bt * (v1_val - decay * ks.x[i + 1])));
            base_output.x[i]     = decay * qs.x[i];
            base_output.x[i + 1] = decay * qs.x[i + 1];
        }
        if (warp < 4) {
            const int cc0 = warp * 8;
            acc x;
            product_sm75_f16<D>(x, s.q, s.k, 16, cc0);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = 16 + acc::get_i(i), cc = cc0 + acc::get_j(i);
                const float v  = (rr < valid && cc <= rr) ? x.x[i] * __expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                s.p.store(rr, cc, v);
            }
        }
#pragma unroll
        for (int row = warp; row < C; row += 8) {
            float x = (lane == row) ? 1.f : ((lane < row) ? -s.lower[s.lower_index(row, lane)] : 0.f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffffu, x, pivot, 32);
                if (lane < pivot) x -= xp * s.lower[s.lower_index(pivot, lane)];
            }
            s.inverse.store(row, lane, x);
        }
        __syncthreads();

        // Phase 2: solved = inverse * delta (ALL 8 warps active!)
        {
            acc x;
            product_sm75_f16<C, false, true>(x, s.inverse, s.delta, r_t, c_w);
            store_f16(s.scratch.solved, x, r_t, c_w);
        }
        __syncthreads();

        // Phase 3: out = base_output + P * solved (ALL 8 warps active!) + scale solved -> delta
        {
            acc x;
            product_sm75_f16<C, false, true>(x, s.p, s.scratch.solved, r_t, c_w);
#pragma unroll
            for (int i = 0; i < acc::ne; i += 2) {
                const int t = r_t + acc::get_i(i);
                if (t < valid) {
                    const int v = c_w + acc::get_j(i);
                    float * dst_p = out + (t0 + t) * a.H * D + v;
                    const float o0 = base_output.x[i]     + x.x[i];
                    const float o1 = base_output.x[i + 1] + x.x[i + 1];
                    if (((uintptr_t) dst_p & 7) == 0) {
                        __stcs(reinterpret_cast<float2 *>(dst_p), make_float2(o0, o1));
                    } else {
                        dst_p[0] = o0;
                        dst_p[1] = o1;
                    }
                }
            }
        }
#pragma unroll
        for (int i = tid; i < C * V; i += 256) {
            const int   t = i >> 5, v = i & 31, j = s.scratch.solved.index(t, v);
            const float x = __half2float(s.scratch.solved.hi[j]);
            s.delta.store(t, v, x * s.exp_to_end[t]);
        }
        __syncthreads();

        // Phase 4: S = decay(chunk) * S + K^T * delta_scaled (K=32, hoist both B fragments, full FP32 register state)
        const float decay = s.exp_prefix[valid - 1];
        const auto  bh_d0 = load_sm75_f16<b_tile, true>(s.delta, c_w, 0);
        const auto  bh_d1 = load_sm75_f16<b_tile, true>(s.delta, c_w, 16);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int r = ((warp + j * WARPS) >> 2) * 16;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            const auto ah0 = load_sm75_f16<a_tile, true>(s.k, r, 0);
            mma(state[j], ah0, bh_d0);
            const auto ah1 = load_sm75_f16<a_tile, true>(s.k, r, 16);
            mma(state[j], ah1, bh_d1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int r = ((warp + j * WARPS) >> 2) * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c_w + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif
}

struct DeviceInfo {
    int major = 0, minor = 0, multiprocessors = 0;
    size_t shared_bytes = 0;
    bool valid = false;
};
const DeviceInfo& device_info(int device) {
    static DeviceInfo info[GGML_CUDA_MAX_DEVICES];
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    std::call_once(once[device], [device] {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) { (void) cudaGetLastError(); return; }
        info[device] = {prop.major, prop.minor, prop.multiProcessorCount,
                        size_t(prop.sharedMemPerBlockOptin), true};
    });
    return info[device];
}
template<int C, int V, int B = 1> bool prepare_kernel(size_t available) {
    if (sizeof(shared<C, V>) > available) return false;
    const auto error = cudaFuncSetAttribute(gdn_single<C, V, B>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             int(sizeof(shared<C, V>)));
    if (error != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return true;
}
#if !defined(__HIPCC__)
constexpr size_t kSm75Gdn2CtaBytes       = (16 * D * 2 + 16 * 16 * 2 + 16 * 32 + 64 * 32) * 4 + (16 * 16 + 16 * 4) * 4;
constexpr size_t kSm75Gdn2CtaF16Bytes    = (16 * D * 2 + 16 * 16 * 2 + 16 * 32 + D * 32) * 2 + (16 * 16 + 16 * 4) * 4;
constexpr size_t kSm75Gdn2CtaF16C32Bytes = (32 * D * 2 + 32 * 32 * 3 + 64 * 32) * 2 + (32 * 32 + 32 * 4) * 4;
int gdn_m13_opt_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_PF_M13_OPT");
        if (v == nullptr || v[0] == '\0') return 15;
        const int x = std::atoi(v);
        return x <= 0 ? 0 : x;
    }();
    return mask;
}
int gdn_m15_opt_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_PF_M15_OPT");
        if (v == nullptr || v[0] == '\0') return 14;   // default bit1|bit2|bit3 (bit0=gdn_c32 opt-in)
        const int x = std::atoi(v);
        return x <= 0 ? 0 : x;
    }();
    return mask;
}
bool gdn_mma_sm75_2cta_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_GDN_SM75");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}
bool gdn_mma_sm75_2cta_ready[GGML_CUDA_MAX_DEVICES] = {};
bool prepare_sm75_2cta(int device, size_t available) {
    if (kSm75Gdn2CtaF16C32Bytes > available) return false;
    auto cfg = [](auto fn, size_t b) -> bool {
        const auto e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(b));
        if (e != cudaSuccess) { (void) cudaGetLastError(); return false; }
        (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    };
    if (!cfg(gdn_single_sm75_2cta<false>, kSm75Gdn2CtaBytes) ||
        !cfg(gdn_single_sm75_2cta<true>, kSm75Gdn2CtaBytes) ||
        !cfg(gdn_single_sm75_2cta_f16<false>, kSm75Gdn2CtaF16Bytes) ||
        !cfg(gdn_single_sm75_2cta_f16<true>, kSm75Gdn2CtaF16Bytes) ||
        !cfg(gdn_single_sm75_2cta_f16_c32<false>, kSm75Gdn2CtaF16C32Bytes) ||
        !cfg(gdn_single_sm75_2cta_f16_c32<true>, kSm75Gdn2CtaF16C32Bytes)) {
        return false;
    }
    gdn_mma_sm75_2cta_ready[device] = true;
    return true;
}
#endif
// The sm_75 FP16 tensor-core arm is opt-in: STRATA_GDN_MMA_TURING=1 turns it on. Left unset/0 the whole GDN MMA
// path reports unavailable on sm_75 and every caller falls back to the stock scalar recurrence, so Ampere/Ada/
// Blackwell behaviour (and the Tier-A prefill SHA on this card) are untouched by default.
bool gdn_mma_turing_opted_in() {
    static const bool opted = [] {
        const char* value = std::getenv("STRATA_GDN_MMA_TURING");
        return value && *value && std::atoi(value) == 1;
    }();
    return opted;
}
} // namespace
namespace strata::kernels {
GdnMmaPath gdn_mma_device_path(int device, int heads) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return GdnMmaPath::unavailable;
    const auto& info = device_info(device);
    if (!info.valid || !gdn_mma_arch(info.major, info.minor)) return GdnMmaPath::unavailable;
    const bool turing = info.major == 7 && info.minor == 5;
    // sm_75 keeps the FP16 arm off unless explicitly opted in, so the default prefill path is unchanged.
    if (turing && !gdn_mma_turing_opted_in()) return GdnMmaPath::unavailable;
    GdnMmaPath path = gdn_mma_schedule(info.multiprocessors, heads);
    // sm_75 holds one block/SM for upstream shared<16,32> (38,016 B), or two blocks/SM for gdn_single_sm75_2cta
    // (29,952 B <= 32 KiB, gated by STRATA_PF_GDN_SM75, default ON). Both route through slice32_one_block.
    if (turing) path = GdnMmaPath::slice32_one_block;
    return path;
}
bool gdn_mma_prepare(int device, GdnMmaPath path) {
    if (path == GdnMmaPath::unavailable || gdn_mma_device_path(device, 32) == GdnMmaPath::unavailable) return false;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != device) return false;
    static std::once_flag once[GGML_CUDA_MAX_DEVICES][4];
    static bool available[GGML_CUDA_MAX_DEVICES][4] = {};
    const int index = int(path);
    if (index < 1 || index > 3) return false;
    std::call_once(once[device][index], [=] {
        const auto& info = device_info(device);
        const size_t bytes = info.shared_bytes;
        switch (path) {
            case GdnMmaPath::whole_head: available[device][index] = prepare_kernel<16,128>(bytes); break;
            case GdnMmaPath::slice32_one_block:
#if !defined(__HIPCC__)
                if (info.major == 7 && info.minor == 5 && gdn_mma_sm75_2cta_enabled()) {
                    available[device][index] = prepare_sm75_2cta(device, bytes);
                    break;
                }
#endif
                available[device][index] = prepare_kernel<16,32,1>(bytes);
                break;
            case GdnMmaPath::slice32_two_blocks: available[device][index] = prepare_kernel<16,32,2>(bytes); break;
            default: break;
        }
    });
    return available[device][index];
}
bool gdn_mma_available(int dim, int heads, int key_heads) {
    if (!gdn_mma_shape(dim, heads, key_heads, 64, false)) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return gdn_mma_prepare(device, gdn_mma_device_path(device, heads));
}
bool gdn_mma_supports_qkv_f16(int dim, int heads, int key_heads) {
#if defined(__HIPCC__)
    (void) dim; (void) heads; (void) key_heads;
    return false;
#else
    if (!gdn_mma_available(dim, heads, key_heads)) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= GGML_CUDA_MAX_DEVICES) return false;
    return gdn_mma_device_path(device, heads) == GdnMmaPath::slice32_one_block && gdn_mma_sm75_2cta_ready[device];
#endif
}
bool gdn_mma_supported(const GdnMmaArgs& a) {
    if (!gdn_mma_shape(a.dim, a.heads, a.key_heads, a.rows, false) ||
        !a.q || !a.k || !a.v || !a.log_decay || !a.beta || !a.state || !a.output || !a.state_out ||
        !std::isfinite(a.query_scale)) return false;
    // Bound every row address in elements and bytes before launching. Allocations
    // remain caller-owned; this checks the descriptor, not device memory extents.
    const auto fits = [&](int64_t pitch, int64_t width) {
        constexpr int64_t limit = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float);
        return pitch >= width && pitch <= (limit - width) / (a.rows - 1);
    };
    return fits(a.qk_row_stride, int64_t(a.key_heads)*a.dim) &&
           fits(a.v_row_stride, int64_t(a.heads)*a.dim) && fits(a.gate_row_stride, a.heads);
}
bool gdn_mma_try(const GdnMmaArgs& a, void* stream) {
    if (!gdn_mma_supported(a)) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) throw std::runtime_error("GDN MMA: current CUDA device unavailable");
    const auto path = gdn_mma_device_path(device, a.heads);
    if (!gdn_mma_prepare(device, path)) return false;
    if (a.qkv_is_f16) {
#if defined(__HIPCC__)
        return false;
#else
        if (path != GdnMmaPath::slice32_one_block || device < 0 || device >= GGML_CUDA_MAX_DEVICES ||
            !gdn_mma_sm75_2cta_ready[device]) {
            return false;
        }
#endif
    }
    ggml_cuda_gdn_mma_args raw{};
    raw.q=a.q; raw.k=a.k; raw.v=a.v; raw.g=a.log_decay; raw.beta=a.beta;
    raw.state=a.state; raw.state_out=a.state_out; raw.dst=a.output;
    raw.H=a.heads; raw.H_k=a.key_heads; raw.n_tokens=a.rows;
    raw.n_seqs=raw.rq3=1;
    raw.sq1=raw.sv1=a.dim;
    raw.sq2=a.qk_row_stride; raw.sv2=a.v_row_stride;
    raw.sb1=1; raw.sb2=a.gate_row_stride; raw.scale=a.query_scale; raw.eligible=true;
    raw.qkv_is_f16=a.qkv_is_f16;
    gdn_mma_launch(raw, path, static_cast<cudaStream_t>(stream));
    return true;
}
void gdn_mma_launch(const ggml_cuda_gdn_mma_args& a, GdnMmaPath path, cudaStream_t stream) {
    switch (path) {
        case GdnMmaPath::slice32_one_block: {
#if !defined(__HIPCC__)
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < GGML_CUDA_MAX_DEVICES &&
                gdn_mma_sm75_2cta_ready[dev]) {
                const int m13 = gdn_m13_opt_mask();
                const int m15 = gdn_m15_opt_mask();
                if ((m13 & 4) || a.qkv_is_f16) {
                    if (m15 & 1) {
                        if (a.qkv_is_f16)
                            gdn_single_sm75_2cta_f16_c32<true><<<a.H * a.n_seqs * 4, dim3(32, 8), kSm75Gdn2CtaF16C32Bytes, stream>>>(a);
                        else
                            gdn_single_sm75_2cta_f16_c32<false><<<a.H * a.n_seqs * 4, dim3(32, 8), kSm75Gdn2CtaF16C32Bytes, stream>>>(a);
                    } else {
                        if (a.qkv_is_f16)
                            gdn_single_sm75_2cta_f16<true><<<a.H * a.n_seqs * 4, dim3(32, 8), kSm75Gdn2CtaF16Bytes, stream>>>(a);
                        else
                            gdn_single_sm75_2cta_f16<false><<<a.H * a.n_seqs * 4, dim3(32, 8), kSm75Gdn2CtaF16Bytes, stream>>>(a);
                    }
                } else if (m13 & 2) {
                    gdn_single_sm75_2cta<true><<<a.H * a.n_seqs * 4, dim3(32, 8), kSm75Gdn2CtaBytes, stream>>>(a);
                } else {
                    gdn_single_sm75_2cta<false><<<a.H * a.n_seqs * 4, dim3(32, 8), kSm75Gdn2CtaBytes, stream>>>(a);
                }
                break;
            }
#endif
            if (a.qkv_is_f16) throw std::invalid_argument("GDN MMA: qkv_is_f16 requires sm_75 2-CTA kernel");
            gdn_single<16,32,1><<<a.H*a.n_seqs*4,dim3(32,8),sizeof(shared<16,32>),stream>>>(a);
            break;
        }
        case GdnMmaPath::slice32_two_blocks:
            gdn_single<16,32,2><<<a.H*a.n_seqs*4,dim3(32,8),sizeof(shared<16,32>),stream>>>(a); break;
        case GdnMmaPath::whole_head:
            gdn_single<16,128><<<a.H*a.n_seqs,dim3(32,8),sizeof(shared<16,128>),stream>>>(a); break;
        default: throw std::invalid_argument("GDN MMA: launch without a prepared schedule");
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace strata::kernels
