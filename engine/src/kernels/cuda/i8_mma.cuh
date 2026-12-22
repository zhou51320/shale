// src/kernels/cuda/i8_mma.cuh - a group of quantized matrices times rows of int8 activations on the int8 tensor cores
// (gemm_iq_i8_grouped, declared in include/strata/kernels/iq_kernels.hpp), for a matrix of any size.  Included once by
// i8_mma.cu inside its anonymous namespace, after i8_expert.cuh: a weight sub-block is decoded by that file's
// i8_load / i8_pack / i8_convert (32 values as 8 words of int8, their integer scales and float base), or read by the
// loaders here and decoded by i8_pack / i8_convert, Q3_K, Q2_K, IQ1_S, MXFP4 and NVFP4 by the decoders here.  CUDA, Ampere and newer: mma.sync
// m16n8k32 and m16n8k16 with s8 operands; Turing when asked (gemm_iq_i8_turing()), by m8n8k16.  HIP: RDNA3 / RDNA4 by
// v_wmma_i32_16x16x16_iu8 (I8M_WMMA), RDNA2 by the signed dot4 (I8M_DOT4), the same sums.
//
// A block: WR = 64 weight rows of one matrix x up to 16 NJ of its activation rows (blockIdx.y walks a matrix's rows
// in such chunks).  K goes in stages of 256 values; a type of 32-value blocks (MXFP4's too; NVFP4 and Q2_0: 64) may end inside the last one
// (gemm_iq_i8_takes()).  Per stage every thread decodes 8 WR / NT sub-blocks of one weight row (NT threads, 256 or
// 512: i8m_threads()) into shared memory, the stage's activations are copied beside them, and a warp multiplies 16
// weight rows with its tiles of 8 activation rows: one MMA per 32 values, or per 16 for a type with a scale per 16.
// A tile takes most of the shared memory a multiprocessor has, so a block waits alone for what it reads from the
// card's memory: a thread issues all of a stage's reads together, into registers, and the next stage's before it
// multiplies this one, so the wait is behind the products.  (Read and stored one piece after the other, the reads
// were more than half of a launch's time: the experts of Qwen3.6 UD-Q3_K_M, 256 of 64 rows each, took 20-30% longer.)
// An MMA's int32 sums become floats at once, sum * (the weight sub-block's scale) * (the activation block's scale),
// and are added to the thread's FP32 sums; a type with a minimum per sub-block adds min * (the activation block's
// scale times the sum of its codes).  A value's sum is its own, stage after stage, so it does not depend on the
// launch its row is in.
//
// The activations (gemm_iq_i8_quantize): [rows][K] int8 codes, then [rows][K / 32] float scales, then [rows][K / 32]
// floats scale * (sum of the block's codes).  A block of 32 values: scale = max|x| / 127, code = round(x / scale).
constexpr int I8M_NT = 256;
constexpr int I8M_LD = 68;   // words of a shared row of codes: 64 + 4, so the 8 rows a warp reads at once lie in 8 banks

#define STRATA_I8M_TYPES(X) X(2) X(6) X(7) X(8) X(10) X(11) X(12) X(13) X(14) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(29) X(19) X(39) X(40) X(42)
__host__ __device__ constexpr bool i8m_type(int t) { return t == 10 || t == 11 || t == 19 || t == 39 || t == 40 || i8_block_bytes(t) != 0; }
__host__ __device__ constexpr bool i8m_two(int t) { return t == 10 || t == 11 || t == 40 || i8_two_scales(t); }   // a scale per 16 values
__host__ __device__ constexpr bool i8m_min16(int t) { return t == 10; }   // and a minimum per 16 values (Q2_K)

// Bytes of a weight row's stage (256 values) as stored.  The block copies a stage's rows as they are, coalesced, into
// shared memory with cp.async while the stage before is multiplied, and decodes them from there (RAW).  Read row by row
// by each thread, their 4-byte pieces took a quarter of a launch to issue: the 32 lanes of a load are in 8 rows.  A row's
// stage keeps its place in a 16-byte piece (a Q6_K one may start 2 bytes in), so the loaders read it as they would read
// the card's memory: the copy is of the 16-byte pieces that hold it, and a row's slot has one piece more than the bytes
// (RW, the words of a slot), but for a type whose stages are whole pieces (Q8_0, Q4_K, ...: the host sees that the rows
// are too).
__host__ __device__ constexpr int i8m_raw_bytes(int t) {
    return t == 2 || t == 20 ? 144 : t == 6 ? 176 : t == 7 ? 192 : t == 8 ? 272 : t == 10 ? 84 : t == 11 ? 110 : t == 12 ? 144
         : t == 13 ? 176 : t == 14 ? 210 : t == 16 ? 66 : t == 17 ? 74 : t == 18 ? 98 : t == 21 ? 110 : t == 22 ? 82
         : t == 23 ? 136 : t == 29 ? 56 : t == 42 ? 72 : 0;
}
// The types read so: those of whole pieces, and Q6_K.  On an RTX PRO 6000 the others' experts of 2,048 values a row were
// slower so (Q3_K 617 -> 660 us, IQ3_XXS 513 -> 547, Q2_K 806 -> 820) though those of 512 were faster.
__host__ __device__ constexpr bool i8m_raw_type(int t) { return i8m_raw_bytes(t) != 0 && (i8m_raw_bytes(t) % 16 == 0 || t == 14); }

// Threads of a block: 512 for the widest tile, 16 warps on a multiprocessor where 8 left the products waiting on their
// operands, but for Q4_K and Q5_K (RTX PRO 6000, 2,048 rows: Q3_K experts 620 -> 578 us, IQ4_XS 293 -> 246, Q8_0 [2048
// -> 8192] 309 -> 297; Q4_K [2048 -> 6144] 265 -> 280, Q5_K experts 357 -> 370); 256 otherwise.
// (HIP: 256, 8 waves, for every tile: i8m_wmma below.  RX 9070 XT, Inkling 2 Mini's experts: 512 for the widest
// tile was no faster)
__host__ __device__ constexpr int i8m_threads(int t, int nj, int wr = 64, bool sm75_compact = false) {
#if defined(__HIPCC__)
    return (void) t, (void) nj, (void) wr, (void) sm75_compact, 256;
#else
    return wr == 128 || (nj == 8 && (sm75_compact || (t != 12 && t != 13))) ? 512 : 256;
#endif
}
// Weight rows of a block: 128 for IQ3_XXS in the widest tile, each activation row it reads going into twice the
// products (RTX PRO 6000, Qwen3.6's experts' gate|up, 2,048 rows: 472 -> 401 us); 64 otherwise (Q4_K [2048 -> 6144]
// 253 -> 298, Q3_K experts 579 -> 711, Q8_0 [2048 -> 2048] 82 -> 106 with 128).  The block of 128 has 512 threads,
// each warp two tiles of 16 weight rows.
// (HIP: 64, the only block its products are written for)
__host__ __device__ constexpr int i8m_rows(int t, int nj) {
#if defined(__HIPCC__)
    return (void) t, (void) nj, 64;
#else
    return nj == 8 && t == 18 ? 128 : 64;
#endif
}
// Tiles of 16 weight rows a warp multiplies: two for Q8_0, Q4_K and Q5_K in the widest tile (RTX PRO 6000, 2,048 rows:
// Q4_K [2048 -> 6144] 265 -> 253 us, LFM2.5's Q4_K experts 647 -> 632, Q8_0 [2048 -> 8192] 297 -> 287), one otherwise
// (Q3_K experts 578 -> 642, IQ3_XXS 473 -> 498, Q6_K 345 -> 363 with two).
__host__ __device__ constexpr int i8m_tiles_a(int t, int nj, int wr = 64, bool sm75_compact = false) {
    if (sm75_compact && nj == 8 && wr == 64) {
        return 1;   // NA=1 for T=12/13 at 512th guarantees STACK==0 on sm_75
    }
    return wr == 128 || (nj == 8 && (t == 8 || t == 12 || t == 13)) ? 2 : 1;
}

#if !defined(__HIPCC__)
__device__ uint2 g_i8m_sg256[256];
__device__ uint2 g_i8m_sg128[128];

__global__ void i8m_init_sg_kernel() {
    const int tid = threadIdx.x;
    if (tid < 256) {
        const uint32_t b = (uint32_t) tid;
        uint32_t mlo = 0, mhi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mlo |= ((b >> k) & 1u) ? (0xFFu << (8 * k)) : 0u;
            mhi |= ((b >> (4 + k)) & 1u) ? (0xFFu << (8 * k)) : 0u;
        }
        g_i8m_sg256[tid] = make_uint2(mlo, mhi);
    }
    if (tid < 128) {
        const uint32_t b = (uint32_t) tid;
        const uint32_t sb = b | (((uint32_t) __popc(b) & 1u) << 7);
        uint32_t mlo = 0, mhi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mlo |= ((sb >> k) & 1u) ? (0xFFu << (8 * k)) : 0u;
            mhi |= ((sb >> (4 + k)) & 1u) ? (0xFFu << (8 * k)) : 0u;
        }
        g_i8m_sg128[tid] = make_uint2(mlo, mhi);
    }
}

// Compact active-tile task list for grouped MoE prefill: eliminates empty CTAs when max_rows >> avg_rows.
// Packs (expert_idx << 14) | chunk_idx into tasks[1..tasks[0]].
__global__ void __launch_bounds__(256)
i8m_build_tasks_kernel(const int32_t* __restrict__ bounds, int n_mats, int mt,
                       uint32_t* __restrict__ tasks, int max_tasks) {
    __shared__ int s_warp[8];
    __shared__ int s_base;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) s_base = 0;
    __syncthreads();

    for (int e0 = 0; e0 < n_mats; e0 += 256) {
        const int e   = e0 + tid;
        const int cnt = (e < n_mats) ? max(0, bounds[e + 1] - bounds[e]) : 0;
        const int nt  = (cnt > 0) ? ((cnt + mt - 1) / mt) : 0;

        int inc = nt;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, d);
            if (lane >= d) inc += v;
        }
        if (lane == 31) s_warp[warp] = inc;
        __syncthreads();

        if (warp == 0) {
            const int wc = (lane < 8) ? s_warp[lane] : 0;
            int winc = wc;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, winc, d);
                if (lane >= d) winc += v;
            }
            if (lane < 8) s_warp[lane] = winc - wc;
        }
        __syncthreads();

        const int my_off = s_base + s_warp[warp] + (inc - nt);
        for (int c = 0; c < nt; ++c) {
            const int pos = my_off + c;
            if (pos < max_tasks) tasks[1 + pos] = ((uint32_t) e << 14) | (uint32_t) c;
        }
        __syncthreads();
        if (tid == 255) s_base = my_off + nt;
        __syncthreads();
    }
    if (tid == 0) tasks[0] = (uint32_t) min(s_base, max_tasks);
}
#endif

template <int T, int NJ, int WR, bool RAW = false, bool SM75_COMPACT = false>
struct I8mSmem {
    static constexpr int MT = 16 * NJ;                                           // activation rows of a tile
    static constexpr bool kCompactSign = SM75_COMPACT && NJ == 2 && i8_sign_type(T);
    static constexpr bool kCompactGrid = SM75_COMPACT && NJ == 2 && T == 17;
    static constexpr int GW = (!kCompactGrid && !i8_gg_type(T) && i8_grid_words(T) > 4) ? (i8_grid_words(T) + 3) / 4 * 4 : 0;
    static constexpr int SG = (!kCompactSign && i8_sign_type(T)) ? 512 : 0;
    static constexpr int NS = i8m_two(T) ? 16 : 8;                               // scales of a weight row a stage
    static constexpr int MN = i8_min_type(T) ? 1 : 0;
    // A type with a minimum per 32 values keeps {scale, minimum} of a sub-block together (PK): those of two sub-blocks
    // are one 16-byte read
    static constexpr bool PK = MN && !i8m_two(T);
    static constexpr int LDS = PK ? (SM75_COMPACT ? 2 * NS : 2 * NS + 4) : NS + 1, LDB = 9;
    static constexpr int M16 = i8m_min16(T) ? 1 : 0, LDM = 17;                   // Q2_K: [WR][LDM] minimums, one per 16 values
    // The activation rows' scales of a stage, by 32-value block: the rows in pairs, {d of the even row, d of the odd one}
    // and for a type with a minimum {scale * sum of both}, so that a thread reads the two rows of its products at once.
    // Q2_K: by 16 values, {scale * sum of the 16 codes} of the pair (S16 floats a group of 16).
    static constexpr int XQ = MN ? 4 : 2;
    static constexpr int XSTR = MT / 2 * XQ + 4;                                 // floats a block: +4 spreads the blocks over the banks
    static constexpr int S16 = MT + 4;
    static constexpr int o_sg = GW, o_w = o_sg + SG, o_x = o_w + WR * I8M_LD, o_ws = o_x + MT * I8M_LD, o_wm = o_ws + WR * LDS,
                         o_xq = (o_wm + (MN && !PK) * WR * LDB + M16 * WR * LDM + 3) / 4 * 4, o_x16 = o_xq + 8 * XSTR,
                         o_id = o_x16 + M16 * 16 * S16, o_raw = (o_id + (SM75_COMPACT ? 0 : MT) + 3) / 4 * 4,
                         RW = !RAW ? 0 : i8m_raw_bytes(T) % 16 == 0 ? i8m_raw_bytes(T) / 4 : ((i8m_raw_bytes(T) + 15) / 16 + 1) * 4,
                         total = o_raw + WR * RW;
    static constexpr size_t bytes = (size_t) total * 4;
};

#if !defined(__HIPCC__)   // (CUDA's MMA, ldmatrix and cp.async; HIP has i8m_wmma below)
// (not volatile: a product has no effect but its sums, and the compiler may then move it among the others)
// Turing (sm_75) has the int8 MMA only as m8n8k16: an m16n8k32 is four of them and an m16n8k16 two, on the same
// operand registers (a0 / a1 the fragment's rows g and g + 8, a2 / a3 its next 16 values; b0 / b1 likewise).  The
// sums are integers, so they are the same as Ampere's to the bit.
__device__ __forceinline__ void i8m_mma8(int& c0, int& c1, uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1)
        : "r"(a), "r"(b));
#endif
}
__device__ __forceinline__ void i8m_mma32(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    i8m_mma8(c[0], c[1], a0, b0);
    i8m_mma8(c[0], c[1], a2, b1);
    i8m_mma8(c[2], c[3], a1, b0);
    i8m_mma8(c[2], c[3], a3, b1);
#endif
}
__device__ __forceinline__ void i8m_mma16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
#else
    i8m_mma8(c[0], c[1], a0, b0);
    i8m_mma8(c[2], c[3], a1, b0);
#endif
}
// Four 8 x 16-byte pieces of shared memory, a lane's 16 bytes at p (lanes 8 m to 8 m + 7: the rows of piece m): word
// (lane & 3) of row (lane >> 2) of each piece, which is an MMA's operand as the tensor cores take it.  One instruction
// for what took four 32-bit reads.
__device__ __forceinline__ void i8m_ldsm4(uint32_t (&r)[4], const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t) __cvta_generic_to_shared(p)));
#endif
}
__device__ __forceinline__ void i8m_ldsm2(uint32_t (&r)[2], const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"((uint32_t) __cvta_generic_to_shared(p)));
#endif
}

#endif

// cp.async: 16 bytes from the card's memory into shared memory, the first n of them read and the rest zeros, without
// registers.  i8m_cp_wait: this thread's copies have landed.
__device__ __forceinline__ void i8m_cp16n(void* s, const void* g, int n) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    (void) s, (void) g, (void) n;   // (HIP: never called, RAW is CUDA's)
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((uint32_t) __cvta_generic_to_shared(s)), "l"(g), "r"(n));
#endif
}
__device__ __forceinline__ void i8m_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void i8m_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

// HIP: the products on RDNA3's and RDNA4's int8 matrix cores, v_wmma_i32_16x16x16_iu8 (wave32), 16 activation rows
// (the A operand, the rows of the result) x 16 weight rows (B, its columns) x 16 values a step.  A lane gives row
// (lane % 16) of A and of B: on RDNA3 (gfx11) all 16 values, lanes 16-31 the same as lanes 0-15; on RDNA4 (gfx12) the
// 8 values 8 (lane / 16) to 8 (lane / 16) + 7.  A lane holds column (lane % 16) of the result, rows 2 i + lane / 16
// (gfx11) or 8 (lane / 16) + i (gfx12), i = 0..7 (include/strata/kernels/hip_unsloth_wmma.hpp has the same layouts).
// The sums are integers, so the order of the values inside a step is free: on gfx12 a lane takes the 16 bytes
// 16 (lane / 16) .. + 15 of a 32-value block at once, the first 8 for one step and the other 8 for the next.
// A pass for another AMD card compiles the kernel empty (the host asks i8m_card() first).
#if defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
                           defined(__gfx1150__) || defined(__gfx1151__))
#define I8M_WMMA 11
#elif defined(__HIPCC__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define I8M_WMMA 12
#else
#define I8M_WMMA 0
#endif
// RDNA2 (gfx1030-gfx1036): no matrix cores, the products on the signed dot4 (v_dot4_i32_i8, __dp4a) instead, the same
// integer sums.  -DSTRATA_I8M_DOT4_ON_WMMA builds that body for an RDNA3 / RDNA4 pass too (v_dot4_i32_iu8), so that
// it can be checked and timed on a card here (poly_mmq_paths_test's dumps): a test build only.
#if defined(STRATA_I8M_DOT4_ON_WMMA) && I8M_WMMA
#undef I8M_WMMA
#define I8M_WMMA 0
#define I8M_DOT4 1
#elif defined(__HIPCC__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
                             defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__))
#define I8M_DOT4 1
#else
#define I8M_DOT4 0
#endif
#define I8M_HIP (I8M_WMMA || I8M_DOT4)   // a HIP pass with a body of the kernel (its LDS layout, its reads)
#if I8M_WMMA
typedef int i8m_v8 __attribute__((ext_vector_type(8)));
#if I8M_WMMA == 12
typedef int i8m_frag __attribute__((ext_vector_type(2)));
#else
typedef int i8m_frag __attribute__((ext_vector_type(4)));
#endif
__device__ __forceinline__ i8m_v8 i8m_wmma(i8m_frag a, i8m_frag b, i8m_v8 c) {
#if I8M_WMMA == 12
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#endif
}
// the operand of 16 values at p (a row of s_w or s_x: byte 16 q of a stage, a 16-value part)
__device__ __forceinline__ i8m_frag i8m_frag16(const uint32_t* p, int hi) {
#if I8M_WMMA == 12
    const uint2 v = *(const uint2*) (p + 2 * hi);
    return i8m_frag{(int) v.x, (int) v.y};
#else
    (void) hi;
    const uint4 v = *(const uint4*) p;
    return i8m_frag{(int) v.x, (int) v.y, (int) v.z, (int) v.w};
#endif
}
// the operands of a 32-value block at p (byte 32 kb of a stage): two steps whose sums together are the block's
__device__ __forceinline__ void i8m_frag32(const uint32_t* p, int hi, i8m_frag& f0, i8m_frag& f1) {
#if I8M_WMMA == 12
    const uint4 v = *(const uint4*) (p + 4 * hi);
    f0 = i8m_frag{(int) v.x, (int) v.y};
    f1 = i8m_frag{(int) v.z, (int) v.w};
#else
    (void) hi;
    f0 = i8m_frag16(p, 0);
    f1 = i8m_frag16(p + 4, 0);
#endif
}
#endif
// A block's barrier.  HIP: over LDS only (what the stage loop shares), so that the next stage's reads of the card's
// memory, issued before the products, are not waited for at the barrier (a __syncthreads() is a fence over all memory).
__device__ __forceinline__ void i8m_bar() {
#if I8M_WMMA == 12
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif I8M_WMMA == 11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));   // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}
// HIP: where activation row m of a tile's scales is kept, so that a lane's 8 rows of a result (above) are 8 floats in
// a row: gfx12 rows 8 h .. 8 h + 7 as they are; gfx11 rows h, h + 2, ..., h + 14 at 8 h .. 8 h + 7
__host__ __device__ constexpr int i8m_xpos(int m) {
#if I8M_WMMA == 11
    return (m & ~15) | ((m & 1) << 3) | ((m >> 1) & 7);
#else
    return m;
#endif
}

// N 32-bit words from p, which is 2-byte aligned: the aligned words that hold them, joined by a funnel shift (N + 1
// reads where p is not 4-byte aligned, N where it is; the last a 16-bit read, so that nothing past the run is read).
// i8_ld32 reads a word as two 16-bit halves, 2 N reads for a run.
template <int N>
__device__ __forceinline__ void i8m_ldrun(I8P p, uint32_t (&out)[N]) {
    const uint32_t sh = (uint32_t) ((uintptr_t) p & 3u) * 8u;
    I8P const b = p - (sh >> 3);
    uint32_t w[N + 1];
#pragma unroll
    for (int k = 0; k < N; ++k) w[k] = i8_ldw(b + 4 * k);
    w[N] = sh ? i8_ld16(b + 4 * N) : 0u;
#pragma unroll
    for (int k = 0; k < N; ++k) out[k] = __funnelshift_r(w[k], w[k + 1], sh);
}

// The loaders of the 2-byte aligned K-quant and Q8_0 blocks and of IQ4_XS (4-byte aligned) for this kernel, by runs of
// whole words: the words i8_load reads for the sub-block, in its order (i8_pack and i8_convert take them as they are).
// Q8_0: block ib of stage S (34 bytes: d, 32 code bytes); Q6_K: super-block S (210 bytes: ql 128, qh 64, 16 int8 scales,
// d); IQ4_XS: super-block S (136 bytes: d, scales_h, scales_l 4, 128 code bytes).
__device__ __forceinline__ void i8m_q8_load(I8P row, int S, int ib, uint32_t (&r)[9]) {
    I8P b = row + (size_t) S * 272 + 34 * ib;
    uint32_t q[8];
    i8m_ldrun<8>(b + 2, q);
#pragma unroll
    for (int k = 0; k < 8; ++k) r[k] = q[k];
    r[8] = i8_ld16(b);
}
__device__ __forceinline__ void i8m_q8_soa_load(const uint8_t* mat, int row, int n_out, int K, int S, int ib, uint32_t (&r)[9]) {
    const uint4* qp = reinterpret_cast<const uint4*>(mat + (size_t) row * (size_t) K + (size_t) S * 256u + (size_t) ib * 32u);
    const uint4 q0 = qp[0], q1 = qp[1];
    r[0] = q0.x; r[1] = q0.y; r[2] = q0.z; r[3] = q0.w;
    r[4] = q1.x; r[5] = q1.y; r[6] = q1.z; r[7] = q1.w;
    const uint16_t* dp = reinterpret_cast<const uint16_t*>(mat + (size_t) n_out * (size_t) K);
    r[8] = dp[(size_t) row * (size_t) (K >> 5) + (size_t) S * 8u + (size_t) ib];
}
__device__ __forceinline__ void i8m_q6k_load(I8P row, int S, int ib, uint32_t (&r)[18]) {
    I8P b = row + (size_t) S * 210;
    const int h = ib >> 2, k4 = ib & 3;
    uint32_t lo[8], hi[8];
    i8m_ldrun<8>(b + 64 * h + 32 * (k4 & 1), lo);
    i8m_ldrun<8>(b + 128 + 32 * h, hi);
#pragma unroll
    for (int k = 0; k < 8; ++k) { r[k] = lo[k]; r[8 + k] = hi[k]; }
    r[16] = i8_ld16(b + 192 + 2 * ib);
    r[17] = i8_ld16(b + 208);
}
__device__ __forceinline__ void i8m_iq4xs_load(I8P row, int S, int ib, uint32_t (&r)[6]) {
    I8P b = row + (size_t) S * 136;
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] = i8_ldw(b + 8 + 16 * ib + 4 * k);
    r[4] = i8_ldw(b);
    r[5] = i8_ldw(b + 4);
}

// Q3_K (block_q3_K, 110 bytes: hmask 32, qs 64, 12 scale bytes, d), sub-block ib (0..7) of super-block sb of the row:
// value l (0..31) = (the 2 bits of qs[32 (ib >> 2) + l] at 2 (ib & 3)) + 4 (bit ib of hmask[l]) - 4, times d and the
// 6-bit scale of its half less 32.  Scale 4 a + c has its low 4 bits in nibble (a >> 1) of scales[4 (a & 1) + c] and
// its high 2 bits at 2 a of scales[8 + c] (dq_q3_k above reads the same bits).  The words as they are read: 8 of
// qs, 8 of hmask, the 12 scale bytes, d.
constexpr int I8M_Q3K_RAW = 20;
__device__ __forceinline__ void i8m_q3k_load(I8P row, int sb, int ib, uint32_t (&r)[I8M_Q3K_RAW]) {
    I8P b = row + (size_t) sb * 110;
    uint32_t qs[8], hm[8], sc[3];
    i8m_ldrun<8>(b + 32 + 32 * (ib >> 2), qs);
    i8m_ldrun<8>(b, hm);
    i8m_ldrun<3>(b + 96, sc);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        r[k] = qs[k];
        r[8 + k] = hm[k];
    }
    r[16] = sc[0];
    r[17] = sc[1];
    r[18] = sc[2];
    r[19] = i8_ld16(b + 108);
}
__device__ __forceinline__ void i8m_q3k_convert(const uint32_t (&r)[I8M_Q3K_RAW], int ib, uint32_t (&q)[8], float& f0, float& f1) {
    const int sh = 2 * (ib & 3);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t lo = (r[k] >> sh) & 0x03030303u, hi = ((r[8 + k] >> ib) & 0x01010101u) << 2;
        q[k] = (((lo | hi) | 0x80808080u) - 0x04040404u) ^ 0x80808080u;   // 0..7 less 4 in each byte, no borrow between bytes
    }
    const int a = ib >> 1, c = 2 * (ib & 1);
    const uint32_t lw = ((a & 1) ? r[17] : r[16]) >> (4 * (a >> 1));
    const int u0 = (int) (((lw >> (8 * c)) & 15u) | (((r[18] >> (8 * c + 2 * a)) & 3u) << 4));
    const int u1 = (int) (((lw >> (8 * c + 8)) & 15u) | (((r[18] >> (8 * c + 8 + 2 * a)) & 3u) << 4));
    const float d = i8_half(r[19]);
    f0 = d * (float) (u0 - 32);
    f1 = d * (float) (u1 - 32);
}
// Q2_K (block_q2_K, 84 bytes: 16 scale bytes, qs 64, d, dmin), sub-block ib (0..7) of super-block sb: value l (0..31) =
// the 2 bits of qs[32 (ib >> 2) + l] at 2 (ib & 3), times d * (scale byte 2 ib + l / 16 & 15), less dmin * (its >> 4).
// The words as they are read: 8 of qs, the sub-block's two scale bytes, d and dmin.
constexpr int I8M_Q2K_RAW = 10;
__device__ __forceinline__ void i8m_q2k_load(I8P row, int sb, int ib, uint32_t (&r)[I8M_Q2K_RAW]) {
    I8P b = row + (size_t) sb * 84;
    I8P qs = b + 16 + 32 * (ib >> 2);
#pragma unroll
    for (int k = 0; k < 8; ++k) r[k] = i8_ldw(qs + 4 * k);
    r[8] = i8_ld16(b + 2 * ib);
    r[9] = i8_ldw(b + 80);
}
__device__ __forceinline__ void i8m_q2k_convert(const uint32_t (&r)[I8M_Q2K_RAW], int ib, uint32_t (&q)[8], float& f0, float& f1,
                                                float& m0, float& m1) {
    const int sh = 2 * (ib & 3);
#pragma unroll
    for (int k = 0; k < 8; ++k) q[k] = (r[k] >> sh) & 0x03030303u;
    const float d = i8_half(r[9]), dmin = i8_half(r[9] >> 16);
    f0 = d * (float) (r[8] & 15u);
    f1 = d * (float) ((r[8] >> 8) & 15u);
    m0 = -dmin * (float) ((r[8] >> 4) & 15u);
    m1 = -dmin * (float) ((r[8] >> 12) & 15u);
}
// IQ1_S (block_iq1_s, 50 bytes: d, qs 32, qh 8 16-bit words), sub-block ib (0..7) of super-block sb: 32 values in 4
// groups of 8.  Group l's grid entry is iq1s_grid_gpu[qs[4 ib + l] | (bits 3 l .. 3 l + 2 of qh[ib]) << 8], 8 nibbles of
// 0..2 (value g - 1), and the sub-block's value is d (2 s + 1) (g - 1 +- 1/8), s = bits 12-14 of qh[ib], the 1/8 negative
// where bit 15 is set (IQ1S_DELTA).  As IQ1_M's (i8_expert.cuh) the delta goes into the int8 code: 8 (g - 1) +- 1, with a
// float scale d (2 s + 1) / 8, one a sub-block.  The words as they are read: qs's 4 bytes, qh[ib], d.
constexpr int I8M_IQ1S_RAW = 3;
__device__ __forceinline__ void i8m_iq1s_load(I8P row, int sb, int ib, uint32_t (&r)[I8M_IQ1S_RAW]) {
    I8P b = row + (size_t) sb * 50;
    r[0] = i8_ld32(b + 2 + 4 * ib);   // (2-byte aligned)
    r[1] = i8_ld16(b + 34 + 2 * ib);
    r[2] = i8_ld16(b);
}
__device__ __forceinline__ void i8m_iq1s_convert(const uint32_t (&r)[I8M_IQ1S_RAW], const uint32_t* grid, uint32_t (&q)[8], float& f0) {
    const uint32_t qh = r[1];
    // per byte 8 g + 121 (+1/8) or 8 g + 119 (-1/8), g 0..2: no carry between bytes; less 128 by the top bit's flip
    const uint32_t K = (qh & 0x8000u) ? 0x77777777u : 0x79797979u;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t e = grid[((r[0] >> (8 * l)) & 255u) | (((qh >> (3 * l)) & 7u) << 8)];
        q[2 * l] = (((e & 0x0F0F0F0Fu) << 3) + K) ^ 0x80808080u;           // values 8 l .. 8 l + 3: the low nibbles
        q[2 * l + 1] = ((((e >> 4) & 0x0F0F0F0Fu) << 3) + K) ^ 0x80808080u;  // 8 l + 4 .. 8 l + 7: the high ones
    }
    f0 = i8_half(r[2]) * 0.125f * (float) (2u * ((qh >> 12) & 7u) + 1u);
}
// MXFP4 (block_mxfp4, 17 bytes: an E8M0 exponent e, then 16 code bytes, byte j holding value j in its low nibble and
// value j + 16 in its high one), block 8 S + ib of the row.  A code is an E2M1 value doubled (kvalues_mxfp4: 0, 1, 2,
// 3, 4, 6, 8, 12 and their negatives), so a weight is exact as an int8 code times 2^(e - 128), the E8M0 scale halved,
// one float a block.  A block may start at any byte: the aligned words that hold it are read, the last only up to the
// block's end (nothing past a matrix is read), and joined.  The words as they are read: the 4 code words, then e.
constexpr int I8M_MXFP4_RAW = 5;
__device__ __forceinline__ void i8m_mxfp4_load(I8P row, int S, int ib, uint32_t (&r)[I8M_MXFP4_RAW]) {
    I8P b = row + (size_t) (8 * S + ib) * 17;
    const uint32_t o = (uint32_t) ((uintptr_t) b & 3u);
    I8P a = b - o;
    uint32_t w[5];
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = i8_ldw(a + 4 * k);
    // bytes 16 .. o + 16 of the aligned run: the block's last o + 1
    w[4] = o == 3 ? i8_ldw(a + 16) : o == 2 ? i8_ld16(a + 16) | (i8_ld8(a + 18) << 16) : o == 1 ? i8_ld16(a + 16) : i8_ld8(a + 16);
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] = __funnelshift_rc(w[k], w[k + 1], 8u * (o + 1u));   // (o = 3: the word after, w[k + 1])
    r[4] = (w[0] >> (8u * o)) & 255u;
}
__device__ __forceinline__ void i8m_mxfp4_convert(const uint32_t (&r)[I8M_MXFP4_RAW], const uint32_t (&kv)[4], uint32_t (&q)[8], float& f0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) i8_table16(r[k], kv, q[k], q[4 + k]);   // values 4 k .. 4 k + 3, and 16 more
    const uint32_t e = r[4];
    f0 = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1u) << 23);   // 2^(e - 128), as ggml's E8M0 halved (e 0 and 1 subnormal)
}
// NVFP4 (64 values a block, 36 bytes: 4 UE4M3 scales, then 32 code bytes), sub-block ib (0..7) of stage S of the row:
// half (ib & 1) of block 4 S + ib / 2, its 16-value parts 2 (ib & 1) and 2 (ib & 1) + 1.  Part p keeps its codes in
// bytes 8 p .. 8 p + 7: byte j holds value j (low nibble) and value j + 8 (high).  A code is an E2M1 value doubled
// (0, 1, 2, 3, 4, 6, 8, 12 and their negatives: kvalues_fp4), and the part's scale is its UE4M3 halved, so a weight is
// exact as int8 code times a float scale a 16 values.  The words as they are read: the half's 4 code words, the scales.
constexpr int I8M_NV4_RAW = 5;
__device__ __forceinline__ void i8m_nvfp4_load(I8P row, int S, int ib, uint32_t (&r)[I8M_NV4_RAW]) {
    I8P b = row + (size_t) (4 * S + (ib >> 1)) * 36;
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] = i8_ldw(b + 4 + 16 * (ib & 1) + 4 * k);
    r[4] = i8_ldw(b);
}
// UE4M3 halved, as iq_kernels.cu's ue4m3_to_f32_half (the decode kernels' and ggml's value; 0 and 0x7F give 0)
__device__ __forceinline__ float i8m_ue4m3_half(uint32_t x) {
    x &= 0x7Fu;
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xF, man = x & 0x7;
    return exp == 0 ? (float) man * 0.0009765625f : __uint_as_float(((exp + 119u) << 23) | (man << 20));
}
__device__ __forceinline__ void i8m_nvfp4_convert(const uint32_t (&r)[I8M_NV4_RAW], int ib, const uint32_t (&kv)[4], uint32_t (&q)[8],
                                                  float& f0, float& f1) {
    // per 16-value part: words 0 and 1 hold values 0-3 / 8-11 and 4-7 / 12-15 in their low / high nibbles
    i8_table16(r[0], kv, q[0], q[2]);
    i8_table16(r[1], kv, q[1], q[3]);
    i8_table16(r[2], kv, q[4], q[6]);
    i8_table16(r[3], kv, q[5], q[7]);
    const uint32_t sh = 16u * (uint32_t) (ib & 1);
    f0 = i8m_ue4m3_half(r[4] >> sh);
    f1 = i8m_ue4m3_half(r[4] >> (sh + 8));
}
template <int T> constexpr int I8M_RAW = T == 11 ? I8M_Q3K_RAW : T == 10 ? I8M_Q2K_RAW : T == 19 ? I8M_IQ1S_RAW : T == 39 ? I8M_MXFP4_RAW : T == 40 ? I8M_NV4_RAW : I8NR<T>;   // words a thread reads for a sub-block
// The sub-blocks of a stage a thread decodes, of its weight row (RT threads a row, 8 / RT sub-blocks each): r0, r0 + RT,
// ..., so that the threads of a row read their sub-blocks side by side; for Q3_K, Q6_K and IQ4_XS two that share most of
// what they read (Q3_K's code and high-bit words and scales, Q6_K's high bits and low bits: 0 and 2, 1 and 3, ...;
// IQ4_XS's scales), which is then read once: on an RTX 5090 their experts' products took 7-28% less time.  (Q4_K, Q5_K,
// Q8_0 and the i-quants were 2-6% slower so.)
template <int T, int RT>
__device__ __forceinline__ int i8m_sub(int r0, int part) {
    constexpr int PER = 8 / RT;
    if constexpr (T == 14 && PER == 2) return (r0 >> 1) * 4 + (r0 & 1) + 2 * part;
    if constexpr (T == 11 || T == 14 || T == 23) return PER * r0 + part;
    return r0 + RT * part;
}

// One block a row, a warp a block of 32 values at a time.
__global__ void __launch_bounds__(I8M_NT) i8m_quantize_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, long long ld,
                                                             int K, long long rows, uint32_t* __restrict__ q, float* __restrict__ d,
                                                             float* __restrict__ ds) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float* src = x + (ids ? (long long) ids[row] : row) * ld;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K / 32;
    for (int b = warp; b < nb; b += I8M_NT / 32) {
        const float v = src[b * 32 + lane];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d_inv = 127.0f / amax;
        const int code = amax == 0.0f ? 0 : (int) roundf(v * d_inv);
        int sum = code;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        uint32_t w = (uint32_t) (code & 255) << (8 * (lane & 3));
        w |= __shfl_xor_sync(0xffffffffu, w, 1);
        w |= __shfl_xor_sync(0xffffffffu, w, 2);
        if ((lane & 3) == 0) q[(row * K + b * 32) / 4 + (lane >> 2)] = w;
        if (lane == 0) {
            const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            d[row * nb + b] = scale;
            ds[row * nb + b] = scale * (float) sum;
        }
    }
}

// The same numbers four values a thread (a float4: rows of whole float4s, 16-byte aligned), so that a block of 32 is
// 8 threads: three shuffles for its largest value and three for its codes' sum, where the kernel above takes five and
// five and two more to pack its codes, a warp a block at a time.
__global__ void __launch_bounds__(I8M_NT) i8m_quantize4_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, long long ld,
                                                              int K, long long rows, uint32_t* __restrict__ q, float* __restrict__ d,
                                                              float* __restrict__ ds) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float4* src = (const float4*) (x + (ids ? (long long) ids[row] : row) * ld);
    const int n4 = K / 4, nb = K / 32;
    for (int i0 = 0; i0 < n4; i0 += I8M_NT) {   // (every lane of a warp goes round together: the shuffles need them all)
        const int i = i0 + threadIdx.x;
        const bool in = i < n4;
        const float4 v = in ? src[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d_inv = 127.0f / amax;
        const int c0 = amax == 0.0f ? 0 : (int) roundf(v.x * d_inv), c1 = amax == 0.0f ? 0 : (int) roundf(v.y * d_inv),
                  c2 = amax == 0.0f ? 0 : (int) roundf(v.z * d_inv), c3 = amax == 0.0f ? 0 : (int) roundf(v.w * d_inv);
        int sum = c0 + c1 + c2 + c3;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (!in) continue;
        q[(row * K) / 4 + i] = (uint32_t) (c0 & 255) | ((uint32_t) (c1 & 255) << 8) | ((uint32_t) (c2 & 255) << 16) |
                               ((uint32_t) (c3 & 255) << 24);
        if ((threadIdx.x & 7) == 0) {
            const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            d[row * nb + i / 8] = scale;
            ds[row * nb + i / 8] = scale * (float) sum;
        }
    }
}

// Tile-Local Slice-First True SoA loader for Prefill int8 TC path (T in {21, 18, 16, 17, 22}; SOA_MODE=1 GateUp, 2 Down).
// Produces bit-identical wraw[] to i8_load<T>() on AoS, with 4B/8B aligned global loads!
__host__ __device__ constexpr bool i8_iq_soa_type(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22; }

// SHALE_V08_TP2_PHASE2A
template <int T, int SOA_MODE>
__device__ __forceinline__ void i8_load_soa(const uint8_t* mat, int row, int S_, int ib, int n_out, int K, uint32_t (&r)[I8NR<T>]) {
    static_assert(i8_iq_soa_type(T) && (SOA_MODE == 1 || SOA_MODE == 2));
    const int half = ib & 1;
    if constexpr (SOA_MODE == 1) {
        using TileT = typename std::conditional<T == 21, strata::kernels::GateUpSoaTile16_IQ3S,
                      typename std::conditional<T == 18, strata::kernels::GateUpSoaTile16_IQ3XXS,
                      typename std::conditional<T == 16, strata::kernels::GateUpSoaTile16_IQ2XXS,
                      typename std::conditional<T == 17, strata::kernels::GateUpSoaTile16_IQ2XS,
                                                         strata::kernels::GateUpSoaTile16_IQ2S>::type>::type>::type>::type;
        const int n_ff  = n_out >> 1;
        const int is_up = (row >= n_ff) ? 1 : 0;
        const int r_ff  = row - (is_up ? n_ff : 0);
        const int tile_idx = (r_ff >> 6) * 8 + is_up * 4 + ((r_ff >> 4) & 3);
        const int lr    = r_ff & 15;
        const int lane  = S_ * 4 + (ib >> 1);
        const int ti    = lr * 32 + lane;
        const TileT* Tile = reinterpret_cast<const TileT*>(mat) + tile_idx;
        if constexpr (T == 21) {
            const uint2 qv2 = reinterpret_cast<const uint2*>(Tile->qs)[ti * 2 + half];
            r[0] = qv2.x;
            r[1] = qv2.y;
            r[2] = Tile->signs[ti * 2 + half];
            r[3] = Tile->d[lr * 8 + S_];
            r[4] = (Tile->qh[ti] >> (8 * half)) & 0xFFu;
            r[5] = Tile->scales[ti];
        } else if constexpr (T == 18) {
            const uint2 qv2 = reinterpret_cast<const uint2*>(Tile->qs)[ti * 2 + half];
            r[0] = qv2.x;
            r[1] = qv2.y;
            r[2] = Tile->ss[ti * 2 + half];
            r[3] = Tile->d[lr * 8 + S_];
        } else if constexpr (T == 16) {
            const uint2 qv2 = reinterpret_cast<const uint2*>(Tile->qs)[ti * 2 + half];
            r[0] = qv2.x;
            r[1] = qv2.y;
            r[2] = Tile->d[lr * 8 + S_];
        } else if constexpr (T == 17) {
            const uint2 qv2 = reinterpret_cast<const uint2*>(Tile->qs)[ti * 2 + half];
            r[0] = qv2.x;
            r[1] = qv2.y;
            r[2] = Tile->d[lr * 8 + S_];
            r[3] = (Tile->scales[ti] >> (8 * half)) & 0xFFu;
        } else {
            r[0] = Tile->qs[ti * 2 + half];
            r[1] = Tile->signs[ti * 2 + half];
            r[2] = Tile->d[lr * 8 + S_];
            r[3] = (Tile->qh[ti] >> (8 * half)) & 0xFFu;
            r[4] = (Tile->scales[ti] >> (8 * half)) & 0xFFu;
        }
    } else {
        using TileT = typename std::conditional<T == 21, strata::kernels::DownSlice8Tile64_IQ3S,
                      typename std::conditional<T == 18, strata::kernels::DownSlice8Tile64_IQ3XXS,
                      typename std::conditional<T == 16, strata::kernels::DownSlice8Tile64_IQ2XXS,
                      typename std::conditional<T == 17, strata::kernels::DownSlice8Tile64_IQ2XS,
                                                         strata::kernels::DownSlice8Tile64_IQ2S>::type>::type>::type>::type;
        const int s8   = S_ * 4 + (ib >> 1);
        const int t64  = row >> 6;
        const int lr64 = row & 63;
        const TileT* dn_slices = reinterpret_cast<const TileT*>(mat);
        const uint16_t* dn_d   = reinterpret_cast<const uint16_t*>(dn_slices + (K >> 6) * 32);
        const TileT* Tile = dn_slices + s8 * 32 + t64;
        if constexpr (T == 21) {
            const uint2 qv2 = reinterpret_cast<const uint2*>(Tile->qs)[lr64 * 2 + half];
            r[0] = qv2.x;
            r[1] = qv2.y;
            r[2] = Tile->signs[lr64 * 2 + half];
            r[3] = dn_d[S_ * n_out + row];
            r[4] = (Tile->qh[lr64] >> (8 * half)) & 0xFFu;
            r[5] = Tile->scales[lr64];
        } else if constexpr (T == 18) {
            const uint2 qv2 = reinterpret_cast<const uint2*>(Tile->qs)[lr64 * 2 + half];
            r[0] = qv2.x;
            r[1] = qv2.y;
            r[2] = Tile->ss[lr64 * 2 + half];
            r[3] = dn_d[S_ * n_out + row];
        } else if constexpr (T == 16) {
            const uint2 qv2 = reinterpret_cast<const uint2*>(Tile->qs)[lr64 * 2 + half];
            r[0] = qv2.x;
            r[1] = qv2.y;
            r[2] = dn_d[S_ * n_out + row];
        } else if constexpr (T == 17) {
            const uint2 qv2 = reinterpret_cast<const uint2*>(Tile->qs)[lr64 * 2 + half];
            r[0] = qv2.x;
            r[1] = qv2.y;
            r[2] = dn_d[S_ * n_out + row];
            r[3] = (Tile->scales[lr64] >> (8 * half)) & 0xFFu;
        } else {
            r[0] = Tile->qs[lr64 * 2 + half];
            r[1] = Tile->signs[lr64 * 2 + half];
            r[2] = dn_d[S_ * n_out + row];
            r[3] = (Tile->qh[lr64] >> (8 * half)) & 0xFFu;
            r[4] = (Tile->scales[lr64] >> (8 * half)) & 0xFFu;
        }
    }
}

// Shale v0.7: Tile-Local Slice-First True SoA loader & converter for K-Quant MoE Prefill (Q3_K=11: 5 u32, Q4_K=12: 6 u32, Q5_K=13: 7 u32).
// Cuts Q3_K raw words 20 -> 5 (4x), Q4_K 12 -> 6 (2x), Q5_K 20 -> 7 (~3x), unlocking full fetch/multiply pipeline overlap at STACK=0!
template <int T, int SOA_MODE>
__device__ __forceinline__ void i8_load_kq_soa(const uint8_t* mat, int row, int S_, int ib, int n_out, int K, uint32_t* r) {
    static_assert(strata::kernels::kq_soa_type_supported(T) && (SOA_MODE == 1 || SOA_MODE == 2));
    const int half = ib & 1;
    if constexpr (SOA_MODE == 1) {
        using TileT = typename std::conditional<T == 11, strata::kernels::GateUpSoaTile16_Q3K,
                      typename std::conditional<T == 12, strata::kernels::GateUpSoaTile16_Q4K,
                      typename std::conditional<T == 13, strata::kernels::GateUpSoaTile16_Q5K,
                      typename std::conditional<T == 14, strata::kernels::GateUpSoaTile16_Q6K,
                      typename std::conditional<T == 23, strata::kernels::GateUpSoaTile16_IQ4XS,
                                                         strata::kernels::GateUpSoaTile16_Q8_0>::type>::type>::type>::type>::type;
        const int n_ff     = n_out >> 1;
        const int is_up    = (row >= n_ff) ? 1 : 0;
        const int r_ff     = row - (is_up ? n_ff : 0);
        const int tile_idx = (r_ff >> 6) * 8 + is_up * 4 + ((r_ff >> 4) & 3);
        const int lr       = r_ff & 15;
        const int lane     = S_ * 4 + (ib >> 1);
        const int ti       = lr * 32 + lane;
        const TileT* Tile  = reinterpret_cast<const TileT*>(mat) + tile_idx;
        if constexpr (T == 11) {
            const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(Tile->qs) + (ti * 2 + half));
            r[0] = q2.x;
            r[1] = q2.y;
            r[2] = __ldg(Tile->hm + (ti * 2 + half));
            const uint32_t sc24 = (uint32_t) __ldg(Tile->sc_lo + ti) | ((uint32_t) __ldg(Tile->sc_hi + ti) << 16);
            r[3] = (sc24 >> (12 * half)) & 0xFFFu;
            r[4] = __ldg(Tile->d + (lr * 8 + S_));
        } else if constexpr (T == 14) {
            /* SHALE_V082_Q6K_Q80_SOA_MOE_V3: Q6_K GateUp SoA -> 7 u32s (sc16 | (d16 << 16) packed in r[6] -> strictly 0-spill!) */
            const uint4 ql = __ldg(reinterpret_cast<const uint4*>(half ? Tile->ql_od : Tile->ql_ev) + ti);
            const uint2 qh = __ldg(reinterpret_cast<const uint2*>(half ? Tile->qh_od : Tile->qh_ev) + ti);
            const uint32_t sc32 = __ldg(Tile->scales + ti);
            const uint32_t sc16 = half ? (sc32 >> 16) : (sc32 & 0xFFFFu);
            const uint32_t d16  = (uint32_t) __ldg(Tile->d + (lr * 8 + S_));
            r[0] = ql.x; r[1] = ql.y; r[2] = ql.z; r[3] = ql.w;
            r[4] = qh.x; r[5] = qh.y;
            r[6] = sc16 | (d16 << 16);
        } else if constexpr (T == 8) {
            /* SHALE_V082_Q6K_Q80_SOA_MOE_V3: Q8_0 GateUp SoA -> 9 u32s */
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(half ? Tile->qs_od0 : Tile->qs_ev0) + ti);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(half ? Tile->qs_od1 : Tile->qs_ev1) + ti);
            const uint32_t d2 = __ldg(Tile->d2 + ti);
            r[0] = q0.x; r[1] = q0.y; r[2] = q0.z; r[3] = q0.w;
            r[4] = q1.x; r[5] = q1.y; r[6] = q1.z; r[7] = q1.w;
            r[8] = half ? (d2 >> 16) : (d2 & 0xFFFFu);
        } else if constexpr (T == 23) {
            /* SHALE_V082_IQ4XS_SOA_MOE_V1: IQ4_XS GateUp SoA -> 5 u32s (strictly 0-spill!) */
            const uint4 qs = __ldg(reinterpret_cast<const uint4*>(half ? Tile->qs_od : Tile->qs_ev) + ti);
            const uint32_t d_sh = __ldg(Tile->d_sh + (lr * 8 + S_));
            const uint32_t sc_l = (uint32_t) __ldg(Tile->scales_l + ti);
            const uint32_t sh4  = (d_sh >> (16 + 4 * (ib >> 1))) & 0xFu;
            const uint32_t ls   = half ? ((sc_l >> 4) | ((sh4 & 0xCu) << 2))
                                       : ((sc_l & 0xFu) | ((sh4 & 3u) << 4));
            r[0] = qs.x; r[1] = qs.y; r[2] = qs.z; r[3] = qs.w;
            r[4] = (d_sh & 0xFFFFu) | (ls << 16);
        } else {
            const uint4 qv = reinterpret_cast<const uint4*>(half ? Tile->qs_od : Tile->qs_ev)[ti];
            r[0] = qv.x; r[1] = qv.y; r[2] = qv.z; r[3] = qv.w;
            r[4] = Tile->dm[lr * 8 + S_];
            const uint32_t sc24 = (uint32_t) Tile->sc_lo[ti] | ((uint32_t) Tile->sc_hi[ti] << 16);
            r[5] = (sc24 >> (12 * half)) & 0xFFFu;
            if constexpr (T == 13) r[6] = Tile->qh[ti * 2 + half];
        }
    } else {
        using TileT = typename std::conditional<T == 11, strata::kernels::DownSlice8Tile64_Q3K,
                      typename std::conditional<T == 12, strata::kernels::DownSlice8Tile64_Q4K,
                      typename std::conditional<T == 13, strata::kernels::DownSlice8Tile64_Q5K,
                      typename std::conditional<T == 14, strata::kernels::DownSlice8Tile64_Q6K,
                      typename std::conditional<T == 23, strata::kernels::DownSlice8Tile64_IQ4XS,
                                                         strata::kernels::DownSlice8Tile64_Q8_0>::type>::type>::type>::type>::type;
        const int s8   = S_ * 4 + (ib >> 1);
        const int t64  = row >> 6;
        const int lr64 = row & 63;
        const TileT* dn_slices = reinterpret_cast<const TileT*>(mat);
        const TileT* Tile      = dn_slices + s8 * 32 + t64;
        if constexpr (T == 11) {
            const uint16_t* dn_d = reinterpret_cast<const uint16_t*>(dn_slices + (K >> 6) * 32);
            const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(Tile->qs) + (lr64 * 2 + half));
            r[0] = q2.x;
            r[1] = q2.y;
            r[2] = __ldg(Tile->hm + (lr64 * 2 + half));
            const uint32_t sc24 = (uint32_t) __ldg(Tile->sc_lo + lr64) | ((uint32_t) __ldg(Tile->sc_hi + lr64) << 16);
            r[3] = (sc24 >> (12 * half)) & 0xFFFu;
            r[4] = __ldg(dn_d + (S_ * n_out + row));
        } else if constexpr (T == 14) {
            const uint16_t* dn_d = reinterpret_cast<const uint16_t*>(dn_slices + (K >> 6) * 32);
            const uint4 ql = __ldg(reinterpret_cast<const uint4*>(half ? Tile->ql_od : Tile->ql_ev) + lr64);
            const uint2 qh = __ldg(reinterpret_cast<const uint2*>(half ? Tile->qh_od : Tile->qh_ev) + lr64);
            const uint32_t sc32 = __ldg(Tile->scales + lr64);
            const uint32_t sc16 = half ? (sc32 >> 16) : (sc32 & 0xFFFFu);
            const uint32_t d16  = (uint32_t) __ldg(dn_d + (S_ * n_out + row));
            r[0] = ql.x; r[1] = ql.y; r[2] = ql.z; r[3] = ql.w;
            r[4] = qh.x; r[5] = qh.y;
            r[6] = sc16 | (d16 << 16);
        } else if constexpr (T == 8) {
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(half ? Tile->qs_od0 : Tile->qs_ev0) + lr64);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(half ? Tile->qs_od1 : Tile->qs_ev1) + lr64);
            const uint32_t d2 = __ldg(Tile->d2 + lr64);
            r[0] = q0.x; r[1] = q0.y; r[2] = q0.z; r[3] = q0.w;
            r[4] = q1.x; r[5] = q1.y; r[6] = q1.z; r[7] = q1.w;
            r[8] = half ? (d2 >> 16) : (d2 & 0xFFFFu);
        } else if constexpr (T == 23) {
            const uint32_t* dn_d = reinterpret_cast<const uint32_t*>(dn_slices + (K >> 6) * 32);
            const uint4 qs = __ldg(reinterpret_cast<const uint4*>(half ? Tile->qs_od : Tile->qs_ev) + lr64);
            const uint32_t d_sh = __ldg(dn_d + (S_ * n_out + row));
            const uint32_t sc_l = (uint32_t) __ldg(Tile->scales_l + lr64);
            const uint32_t sh4  = (d_sh >> (16 + 4 * (ib >> 1))) & 0xFu;
            const uint32_t ls   = half ? ((sc_l >> 4) | ((sh4 & 0xCu) << 2))
                                       : ((sc_l & 0xFu) | ((sh4 & 3u) << 4));
            r[0] = qs.x; r[1] = qs.y; r[2] = qs.z; r[3] = qs.w;
            r[4] = (d_sh & 0xFFFFu) | (ls << 16);
        } else {
            const uint32_t* dn_dm = reinterpret_cast<const uint32_t*>(dn_slices + (K >> 6) * 32);
            const uint4 qv = reinterpret_cast<const uint4*>(half ? Tile->qs_od : Tile->qs_ev)[lr64];
            r[0] = qv.x; r[1] = qv.y; r[2] = qv.z; r[3] = qv.w;
            r[4] = dn_dm[S_ * n_out + row];
            const uint32_t sc24 = (uint32_t) Tile->sc_lo[lr64] | ((uint32_t) Tile->sc_hi[lr64] << 16);
            r[5] = (sc24 >> (12 * half)) & 0xFFFu;
            if constexpr (T == 13) r[6] = Tile->qh[lr64 * 2 + half];
        }
    }
}

template <int T>
__device__ __forceinline__ void i8_convert_kq_soa(const uint32_t* r, uint32_t (&q)[8],
                                                  float& f0, float& f1, float& mn) {
    static_assert(strata::kernels::kq_soa_type_supported(T));
    if constexpr (T == 11) {
        // Wave 1 P1-B: 0-ULP bit-identical 4-op Q3_K unpack (q2 in {0..3}, nhm in {0,1} => nhm=1 gives q2-4 = 0xFC|q2).
        const uint32_t q_lo = r[0], q_hi = r[1], nhm = r[2];
        q[0] = (q_lo & 0x03030303u)        | ((nhm        & 0x01010101u) * 0xFCu);
        q[1] = ((q_lo >> 2) & 0x03030303u) | (((nhm >> 1) & 0x01010101u) * 0xFCu);
        q[2] = ((q_lo >> 4) & 0x03030303u) | (((nhm >> 2) & 0x01010101u) * 0xFCu);
        q[3] = ((q_lo >> 6) & 0x03030303u) | (((nhm >> 3) & 0x01010101u) * 0xFCu);
        q[4] = (q_hi & 0x03030303u)        | (((nhm >> 4) & 0x01010101u) * 0xFCu);
        q[5] = ((q_hi >> 2) & 0x03030303u) | (((nhm >> 5) & 0x01010101u) * 0xFCu);
        q[6] = ((q_hi >> 4) & 0x03030303u) | (((nhm >> 6) & 0x01010101u) * 0xFCu);
        q[7] = ((q_hi >> 6) & 0x03030303u) | (((nhm >> 7) & 0x01010101u) * 0xFCu);
        const float d = i8_half(r[4]);
        f0 = d * (float) ((int) (r[3] & 63u) - 32);
        f1 = d * (float) ((int) ((r[3] >> 6) & 63u) - 32);
    } else if constexpr (T == 14) {
        const uint32_t u0 = r[0], u1 = r[1], u2 = r[2], u3 = r[3], h0 = r[4], h1 = r[5];
        auto sub32 = [](uint32_t v) -> uint32_t { return (((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u); };
        q[0] = sub32((u0 & 0x0f0f0f0fu) | ((h0 << 4) & 0x30303030u));
        q[1] = sub32(((u0 >> 4) & 0x0f0f0f0fu) | ((h0 << 2) & 0x30303030u));
        q[2] = sub32((u1 & 0x0f0f0f0fu) | (h0 & 0x30303030u));
        q[3] = sub32(((u1 >> 4) & 0x0f0f0f0fu) | ((h0 >> 2) & 0x30303030u));
        q[4] = sub32((u2 & 0x0f0f0f0fu) | ((h1 << 4) & 0x30303030u));
        q[5] = sub32(((u2 >> 4) & 0x0f0f0f0fu) | ((h1 << 2) & 0x30303030u));
        q[6] = sub32((u3 & 0x0f0f0f0fu) | (h1 & 0x30303030u));
        q[7] = sub32(((u3 >> 4) & 0x0f0f0f0fu) | ((h1 >> 2) & 0x30303030u));
        const float d = i8_half(r[6] >> 16);
        f0 = d * (float) (int8_t) (r[6] & 255u);
        f1 = d * (float) (int8_t) ((r[6] >> 8) & 255u);
    } else if constexpr (T == 8) {
        q[0] = r[0]; q[1] = r[1]; q[2] = r[2]; q[3] = r[3];
        q[4] = r[4]; q[5] = r[5]; q[6] = r[6]; q[7] = r[7];
        f0 = f1 = i8_half(r[8]);
    } else if constexpr (T == 23) {
        auto lut16 = [](uint32_t q4, uint32_t& lo, uint32_t& hi) {
            constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
            const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
            const uint32_t m0 = __byte_perm(__byte_perm(t0, t1, q4), __byte_perm(t2, t3, q4), sel);
            const uint32_t m1 = __byte_perm(__byte_perm(t0, t1, q4 >> 16), __byte_perm(t2, t3, q4 >> 16), sel >> 16);
            lo = __byte_perm(m0, m1, 0x6420);
            hi = __byte_perm(m0, m1, 0x7531);
        };
        lut16(r[0], q[0], q[4]);
        lut16(r[1], q[1], q[5]);
        lut16(r[2], q[2], q[6]);
        lut16(r[3], q[3], q[7]);
        f0 = f1 = i8_half(r[4]) * (float) ((int) (r[4] >> 16) - 32);
    } else {
        if constexpr (T == 13) {
            const uint32_t qh = r[6];
            q[0] = (r[0] & 0x0f0f0f0fu)        | ((qh << 4) & 0x10101010u);
            q[1] = ((r[0] >> 4) & 0x0f0f0f0fu) | ((qh << 3) & 0x10101010u);
            q[2] = (r[1] & 0x0f0f0f0fu)        | ((qh << 2) & 0x10101010u);
            q[3] = ((r[1] >> 4) & 0x0f0f0f0fu) | ((qh << 1) & 0x10101010u);
            q[4] = (r[2] & 0x0f0f0f0fu)        | ( qh       & 0x10101010u);
            q[5] = ((r[2] >> 4) & 0x0f0f0f0fu) | ((qh >> 1) & 0x10101010u);
            q[6] = (r[3] & 0x0f0f0f0fu)        | ((qh >> 2) & 0x10101010u);
            q[7] = ((r[3] >> 4) & 0x0f0f0f0fu) | ((qh >> 3) & 0x10101010u);
        } else {
            q[0] = r[0] & 0x0f0f0f0fu;
            q[1] = (r[0] >> 4) & 0x0f0f0f0fu;
            q[2] = r[1] & 0x0f0f0f0fu;
            q[3] = (r[1] >> 4) & 0x0f0f0f0fu;
            q[4] = r[2] & 0x0f0f0f0fu;
            q[5] = (r[2] >> 4) & 0x0f0f0f0fu;
            q[6] = r[3] & 0x0f0f0f0fu;
            q[7] = (r[3] >> 4) & 0x0f0f0f0fu;
        }
        f0 = f1 = i8_half(r[4]) * (float) (r[5] & 63u);
        mn = -i8_half(r[4] >> 16) * (float) ((r[5] >> 6) & 63u);
    }
}

// Tile-Local R_TILE=32 True SoA loader & converter for Prefill int8 TC path (Arch 5A: T in {12, 13, 14, 23}, SOA_MODE=3).
template <int T>
__device__ __forceinline__ void i8_load_dense_soa32(const uint8_t* mat, int row, int S_, int ib, int K, uint32_t (&r)[I8NR<T>]) {
    static_assert(strata::kernels::dense_soa32_kquant_type(T));
    const int n_sb = K >> 8;
    const int rt   = row >> 5;
    const int lr   = row & 31;
    if constexpr (T == 14) {
        const auto& tile = reinterpret_cast<const strata::kernels::Q6KSoATile32*>(mat)[(size_t) rt * (size_t) n_sb + (size_t) S_];
        const uint4 ql = tile.ql[ib][lr];
        const uint2 qh = tile.qh[ib][lr];
        const uint4 sc = tile.sc[lr];
        const uint32_t scw = (ib < 2) ? sc.x : ((ib < 4) ? sc.y : ((ib < 6) ? sc.z : sc.w));
        r[0] = ql.x; r[1] = ql.y; r[2] = ql.z; r[3] = ql.w;
        r[4] = qh.x; r[5] = qh.y;
        r[6] = (ib & 1) ? (scw >> 16) : (scw & 0xFFFFu);
        r[7] = tile.d[lr];
    } else if constexpr (T == 13 || T == 12) {
        using TileT = typename std::conditional<T == 13, strata::kernels::Q5KSoATile32, strata::kernels::Q4KSoATile32>::type;
        const auto& tile = reinterpret_cast<const TileT*>(mat)[(size_t) rt * (size_t) n_sb + (size_t) S_];
        const uint4 qs = tile.qs[ib][lr];
        const uint4 dm_sc = tile.dm_sc[lr];
        auto sb = [&](int j) -> uint32_t {
            const int jw = j >> 2;
            return ((jw == 0 ? dm_sc.y : jw == 1 ? dm_sc.z : dm_sc.w) >> (8 * (j & 3))) & 255u;
        };
        uint32_t sc, m;
        if (ib < 4) { sc = sb(ib) & 63u; m = sb(ib + 4) & 63u; }
        else { sc = (sb(ib + 4) & 15u) | ((sb(ib - 4) >> 6) << 4); m = (sb(ib + 4) >> 4) | ((sb(ib) >> 6) << 4); }
        r[0] = qs.x; r[1] = qs.y; r[2] = qs.z; r[3] = qs.w;
        r[4] = dm_sc.x;
        r[5] = sc | (m << 8);
        if constexpr (T == 13) r[6] = tile.qh[ib][lr];
    } else {
        const auto& tile = reinterpret_cast<const strata::kernels::IQ4XSSoATile32*>(mat)[(size_t) rt * (size_t) n_sb + (size_t) S_];
        const uint4 qs = tile.qs[ib][lr];
        const uint2 d_sc = tile.d_sc[lr];
        r[0] = qs.x; r[1] = qs.y; r[2] = qs.z; r[3] = qs.w;
        r[4] = d_sc.x; r[5] = d_sc.y;
    }
}

template <int T>
__device__ __forceinline__ void i8_convert_dense_soa32(const uint32_t (&r)[I8NR<T>], int ib, const uint32_t (&kv)[4],
                                                       uint32_t (&q)[8], float& f0, float& f1, float& mn) {
    static_assert(strata::kernels::dense_soa32_kquant_type(T));
    if constexpr (T == 14) {
        const uint32_t u0 = r[0], u1 = r[1], u2 = r[2], u3 = r[3], h0 = r[4], h1 = r[5];
        auto sub32 = [](uint32_t v) -> uint32_t {
            return (((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        };
        q[0] = sub32((u0 & 0x0f0f0f0fu) | ((h0 << 4) & 0x30303030u));
        q[1] = sub32(((u0 >> 4) & 0x0f0f0f0fu) | ((h0 << 2) & 0x30303030u));
        q[2] = sub32((u1 & 0x0f0f0f0fu) | (h0 & 0x30303030u));
        q[3] = sub32(((u1 >> 4) & 0x0f0f0f0fu) | ((h0 >> 2) & 0x30303030u));
        q[4] = sub32((u2 & 0x0f0f0f0fu) | ((h1 << 4) & 0x30303030u));
        q[5] = sub32(((u2 >> 4) & 0x0f0f0f0fu) | ((h1 << 2) & 0x30303030u));
        q[6] = sub32((u3 & 0x0f0f0f0fu) | (h1 & 0x30303030u));
        q[7] = sub32(((u3 >> 4) & 0x0f0f0f0fu) | ((h1 >> 2) & 0x30303030u));
        const float d = i8_half(r[7]);
        f0 = d * (float) (int8_t) (r[6] & 255u);
        f1 = d * (float) (int8_t) ((r[6] >> 8) & 255u);
    } else if constexpr (T == 13 || T == 12) {
        const uint32_t u0 = r[0], u1 = r[1], u2 = r[2], u3 = r[3];
        q[0] = u0 & 0x0f0f0f0fu;
        q[1] = (u0 >> 4) & 0x0f0f0f0fu;
        q[2] = u1 & 0x0f0f0f0fu;
        q[3] = (u1 >> 4) & 0x0f0f0f0fu;
        q[4] = u2 & 0x0f0f0f0fu;
        q[5] = (u2 >> 4) & 0x0f0f0f0fu;
        q[6] = u3 & 0x0f0f0f0fu;
        q[7] = (u3 >> 4) & 0x0f0f0f0fu;
        if constexpr (T == 13) {
            const uint32_t qh = r[6];
#pragma unroll
            for (int g = 0; g < 8; ++g) q[g] |= (((qh >> g) & 0x01010101u) << 4);
        }
        const uint32_t sc = r[5] & 255u;
        const uint32_t m  = (r[5] >> 8) & 255u;
        f0 = f1 = i8_half(r[4]) * (float) sc;
        mn = -i8_half(r[4] >> 16) * (float) m;
    } else {
        i8_table16(r[0], kv, q[0], q[4]);
        i8_table16(r[1], kv, q[1], q[5]);
        i8_table16(r[2], kv, q[2], q[6]);
        i8_table16(r[3], kv, q[3], q[7]);
        const uint32_t ls = ((r[5] >> (4 * (ib & 1) + 8 * (ib >> 1))) & 15u) | (((r[4] >> (16 + 2 * ib)) & 3u) << 4);
        f0 = f1 = i8_half(r[4]) * (float) ((int) ls - 32);
    }
}

template <int T, int NJ, int WR, bool RAW, bool SM75_COMPACT = false, int SOA_MODE = 0>
__global__ void __launch_bounds__(i8m_threads(T, NJ, WR, SM75_COMPACT)) i8m_kernel(const uint8_t* __restrict__ W, size_t mat_bytes, size_t row_bytes,
                                                                  int n_out, int K,
                                                    const uint8_t* __restrict__ X, const float* __restrict__ XD,
                                                    const float* __restrict__ XS, const int32_t* __restrict__ bounds, int ch_per_e,
                                                    const int32_t* __restrict__ ids, const int32_t* __restrict__ from,
                                                    const long long* __restrict__ at, float* __restrict__ Y, long long ldy,
                                                    const uint32_t* __restrict__ tasks = nullptr) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750) || I8M_HIP   // (a pass for an older card compiles this empty: the host asks i8m_arch_kernel / i8m_card first)
    using SM = I8mSmem<T, NJ, WR, RAW, SM75_COMPACT>;
    constexpr int MT = SM::MT, LDS = SM::LDS, LDB = SM::LDB, XQ = SM::XQ, XSTR = SM::XSTR;
    // NT threads.  A warp multiplies NA tiles of 16 weight rows (two where the activation rows are many: each piece of
    // them read out of shared memory goes into two products) with NJW tiles of 8 activation rows; RG warps side by
    // side down the weight rows, CG across the activation rows.
    constexpr int NT = i8m_threads(T, NJ, WR, SM75_COMPACT), NA = i8m_tiles_a(T, NJ, WR, SM75_COMPACT), RG = WR / (16 * NA), CG = NT / 32 / RG;
    constexpr int NJW = 2 * NJ / CG, NX = MT * 16 / NT;
    (void) NJW;
    constexpr int RT = NT / WR;   // threads of a weight row: each decodes 8 / RT of its 8 sub-blocks a stage
    constexpr bool TWO = i8m_two(T), HAS_MIN = i8_min_type(T), MIN16 = i8m_min16(T);
    constexpr int LDM = SM::LDM, S16 = SM::S16;
    extern __shared__ uint4 i8m_dyn[];
    uint32_t* const smem = (uint32_t*) i8m_dyn;
    uint32_t* const s_grid = smem;
    uint32_t* const s_sg = smem + SM::o_sg;
    uint32_t* const s_w = smem + SM::o_w;                    // [WR][I8M_LD]: a stage of the weight rows' codes
    uint32_t* const s_x = smem + SM::o_x;                    // [MT][I8M_LD]: a stage of the activation rows' codes
    float* const s_ws = (float*) (smem + SM::o_ws);          // [WR][LDS]: scale of (weight row, sub-block or half of one)
    float* const s_wm = (float*) (smem + SM::o_wm);          // [WR][LDB]: minimum of (weight row, sub-block)
    float* const s_xq = (float*) (smem + SM::o_xq);          // [8][XSTR]: the activation rows' scales (I8mSmem)
    float* const s_m16 = s_wm + SM::MN * WR * LDB;           // Q2_K: [WR][LDM]: minimum of (weight row, 16 values)
    float* const s_x16 = (float*) (smem + SM::o_x16);        // Q2_K: [16][S16]: scale * sum of 16 codes, by activation row
    int* const s_id = (int*) (smem + SM::o_id);              // [MT]: the row of Y, -1 past the last
    uint32_t* const s_raw = smem + SM::o_raw;                // RAW: [WR][RW]: a stage of the weight rows as stored

    int e, ch;
    if (tasks) {
        if (blockIdx.y >= tasks[0]) return;
        const uint32_t tk = tasks[1 + blockIdx.y];
        e  = (int) (tk >> 14);
        ch = (int) (tk & 0x3fffu);
    } else {
        e  = blockIdx.y / ch_per_e;
        ch = blockIdx.y % ch_per_e;
    }
    const int c0 = bounds[e] + ch * MT, r1 = bounds[e + 1];
    if (c0 >= r1) return;
    const int ntok = min(MT, r1 - c0);
    const int n0 = blockIdx.x * WR;
    const int tid = threadIdx.x;
    const uint8_t* const mat = W + (at ? (size_t) at[e] : (size_t) e * mat_bytes);   // matrix e

    const uint32_t* grid_rd = i8_grid_src<T>();
    if constexpr (SM::GW > 0) {
        for (int i = tid; i < i8_grid_words(T); i += NT) s_grid[i] = grid_rd[i];
        grid_rd = s_grid;
    }
    const uint2* sg_rd = (const uint2*) s_sg;
#if !defined(__HIPCC__)
    if constexpr (SM::kCompactSign) {
        sg_rd = (T == 21 || T == 22) ? g_i8m_sg256 : g_i8m_sg128;
    } else
#endif
    if (i8_sign_type(T) && tid < 256) {   // entry tid: 8 sign bits (the ksigns types: 7 bits and their parity) as byte masks
        const uint32_t b = (uint32_t) tid;
        uint32_t sb = b;
        if constexpr (T != 21 && T != 22) sb = (b & 127u) | (((uint32_t) __popc(b & 127u) & 1u) << 7);
        uint32_t mlo = 0, mhi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mlo |= ((sb >> k) & 1u) ? (0xFFu << (8 * k)) : 0u;
            mhi |= ((sb >> (4 + k)) & 1u) ? (0xFFu << (8 * k)) : 0u;
        }
        *(uint2*) (s_sg + 2 * b) = make_uint2(mlo, mhi);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    } else if constexpr (T == 2) {   // Q4_0: a nibble less 8, IQ4_NL's blocks otherwise
        kv[0] = 0xFBFAF9F8u; kv[1] = 0xFFFEFDFCu; kv[2] = 0x03020100u; kv[3] = 0x07060504u;
    } else if constexpr (T == 39 || T == 40) {   // MXFP4 (kvalues_mxfp4) and NVFP4 (kvalues_fp4): 0 1 2 3 4 6 8 12, then 0 -1 -2 -3 -4 -6 -8 -12
        kv[0] = 0x03020100u; kv[1] = 0x0C080604u; kv[2] = 0xFDFEFF00u; kv[3] = 0xF4F8FAFCu;
    }
    if constexpr (!SM75_COMPACT) {
        if (tid < MT) s_id[tid] = tid < ntok ? (ids ? ids[c0 + tid] : c0 + tid) : -1;
    }

    // this thread's weight sub-blocks: row wr of the tile, its sub-blocks r0, r0 + RT, ... of a stage's 8
    const int wr = tid / RT, r0 = tid % RT;
    const bool w_in = n0 + wr < n_out;
    I8P const blob = I8_GPTR(mat + (size_t) n0 * row_bytes);
    const uint32_t row_off = (uint32_t) ((size_t) wr * row_bytes);
#if !I8M_HIP   // (HIP: its own tiles, below)
    // its tensor-core tiles: weight rows i0 + 16 a + g and 8 more, activation rows j0 + g as columns, j0 = 8 (CG n + jp)
    const int warp = tid >> 5, g = (tid & 31) >> 2, tg = tid & 3;
    const int i0 = (warp % RG) * 16 * NA, jp = warp / RG;
    const float* const sa = s_ws + (i0 + g) * LDS;
    const float* const sm = s_wm + (i0 + g) * LDB;

    float acc[NA][NJW][4];
#pragma unroll
    for (int a = 0; a < NA; ++a)
#pragma unroll
        for (int n = 0; n < NJW; ++n)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[a][n][l] = 0.0f;
#endif

    // A stage as it is read: this thread's sub-blocks of its weight row, its 16-byte pieces of the activation rows
    // and its activation scales.
    constexpr int PER = 8 / RT, NSC = (MT * 8 + NT - 1) / NT;
    uint32_t wraw[PER][I8M_RAW<T>];
    uint4 xr[NX];   // piece n: activation row (NT / 16) n + tid / 16
    float xdr[NSC], xsr[NSC];
    float x16[MIN16 ? NX : 1];   // Q2_K: the scale of the 32-value block of this thread's 16 codes of each row
    // the rows of X this thread reads: the launch's row, or the one `from` gives for it
    int xrow[NX], srow[NSC];
#pragma unroll
    for (int n = 0; n < NX; ++n) {
        const int tok = NT / 16 * n + (tid >> 4);
        xrow[n] = tok < ntok ? (from ? from[c0 + tok] : c0 + tok) : 0;
    }
#pragma unroll
    for (int c = 0; c < NSC; ++c) {
        const int i = tid + c * NT, tok = i >> 3;
        srow[c] = i < MT * 8 && tok < ntok ? (from ? from[c0 + tok] : c0 + tok) : 0;
    }
    // A row of 32-value blocks may end inside its last stage (Gemma 4 26B's down: 704 values): the sub-blocks past
    // its end are not read, and go in as zeros, codes and scales, so they add nothing.
    const auto here = [&](int S, int ib) { return S * 256 + ib * 32 < K; };
    const auto fetch = [&](int S) {
        if constexpr (RAW) {   // the pieces of each row's stage, 16 bytes at a time: consecutive threads, consecutive pieces
            constexpr int RB = i8m_raw_bytes(T), NP = SM::RW / 4;
            if constexpr (RB % 16 == 0) {
                const uint8_t* const src = mat + (size_t) n0 * row_bytes + (size_t) S * RB;
                for (int i = tid; i < WR * NP; i += NT) {
                    const int r = i / NP, c = i - r * NP;
                    const bool ok = n0 + r < n_out;
                    i8m_cp16n(s_raw + r * SM::RW + 4 * c, ok ? src + (size_t) r * row_bytes + 16 * c : W, ok ? 16 : 0);
                }
                i8m_cp_commit();
            } else {
                const uint8_t* const end = mat + (size_t) n_out * row_bytes;   // (a piece past it is read only up to it)
                for (int i = tid; i < WR * NP; i += NT) {
                    const int r = i / NP, c = i - r * NP;
                    const uint8_t* const at = mat + (size_t) (n0 + r) * row_bytes + (size_t) S * RB;
                    const uint8_t* const pc = (const uint8_t*) ((uintptr_t) at & ~(uintptr_t) 15) + 16 * c;
                    const bool ok = n0 + r < n_out && pc < at + RB;
                    i8m_cp16n(s_raw + r * SM::RW + 4 * c, ok ? pc : W, !ok ? 0 : end - pc < 16 ? (int) (end - pc) : 16);
                }
                i8m_cp_commit();
            }
        } else if (I8M_HIP || w_in) {
#pragma unroll
            for (int part = 0; part < PER; ++part) {
#if I8M_HIP
                // HIP: every read is made, of a place inside the matrix where the sub-block is not there (put() then
                // stores zeros for it), so that no read sits in a branch: the compiler can then count the reads in
                // flight and does not wait for all of them (the activations' too) before the next
                const bool ok = w_in && here(S, i8m_sub<T, RT>(r0, part));
                const int ib = ok ? i8m_sub<T, RT>(r0, part) : 0;
                const int S_ = ok ? S : 0;
                const uint32_t row_off_ = w_in ? row_off : 0u;
#else
                const int ib = i8m_sub<T, RT>(r0, part);
                if (!here(S, ib)) continue;
                const int S_ = S;
                const uint32_t row_off_ = row_off;
#endif
                if constexpr ((SOA_MODE == 1 || SOA_MODE == 2) && i8_iq_soa_type(T)) i8_load_soa<T, SOA_MODE>(mat, n0 + wr, S_, ib, n_out, K, wraw[part]);
                else if constexpr ((SOA_MODE == 1 || SOA_MODE == 2) && strata::kernels::kq_soa_type_supported(T)) i8_load_kq_soa<T, SOA_MODE>(mat, n0 + wr, S_, ib, n_out, K, wraw[part]);
                else if constexpr (SOA_MODE == 3 && strata::kernels::dense_soa32_kquant_type(T)) i8_load_dense_soa32<T>(mat, n0 + wr, S_, ib, K, wraw[part]);
                else if constexpr (T == 11) i8m_q3k_load(blob + row_off_, S_, ib, wraw[part]);
                else if constexpr (T == 10) i8m_q2k_load(blob + row_off_, S_, ib, wraw[part]);
                else if constexpr (SOA_MODE == 4 && T == 8) i8m_q8_soa_load(mat, n0 + wr, n_out, K, S_, ib, wraw[part]);
                else if constexpr (T == 8) i8m_q8_load(blob + row_off_, S_, ib, wraw[part]);
                else if constexpr (T == 14) i8m_q6k_load(blob + row_off_, S_, ib, wraw[part]);
                else if constexpr (T == 23) i8m_iq4xs_load(blob + row_off_, S_, ib, wraw[part]);
                else if constexpr (T == 19) i8m_iq1s_load(blob + row_off_, S_, ib, wraw[part]);
                else if constexpr (T == 39) i8m_mxfp4_load(blob + row_off_, S_, ib, wraw[part]);
                else if constexpr (T == 40) i8m_nvfp4_load(blob + row_off_, S_, ib, wraw[part]);
                else i8_load<T>(blob, i8_offs<T>(row_off_, ib & 3), 2 * S_ + (ib >> 2), wraw[part]);
            }
        }
#if I8M_HIP   // (HIP: no read in a branch, as above; put() zeros what is not there)
#pragma unroll
        for (int n = 0; n < NX; ++n) {
            const int tok = NT / 16 * n + (tid >> 4), col = S * 256 + (tid & 15) * 16;
            const bool ok = tok < ntok && col < K;   // (xrow[n] is 0 past ntok)
            xr[n] = *(const uint4*) (X + (size_t) xrow[n] * K + (size_t) (ok ? col : 0));
            if constexpr (MIN16) x16[n] = XD[(size_t) xrow[n] * (K / 32) + (ok ? (size_t) S * 8 + ((tid & 15) >> 1) : 0)];
        }
#pragma unroll
        for (int c = 0; c < NSC; ++c) {
            const int i = tid + c * NT, tok = i >> 3;
            const bool ok = i < MT * 8 && tok < ntok && here(S, i & 7);
            const size_t at = ok ? (size_t) srow[c] * (K / 32) + (size_t) S * 8 + (i & 7) : 0;
            xdr[c] = XD[at];
            if constexpr (HAS_MIN) xsr[c] = XS[at];
        }
#else
#pragma unroll
        for (int n = 0; n < NX; ++n) {   // 16 bytes of activation row (NT / 16) n + tid / 16
            const int tok = NT / 16 * n + (tid >> 4);
            xr[n] = make_uint4(0, 0, 0, 0);
            if (tok < ntok && S * 256 + (tid & 15) * 16 < K)
                xr[n] = *(const uint4*) (X + (size_t) xrow[n] * K + (size_t) S * 256 + (tid & 15) * 16);
            if constexpr (MIN16) x16[n] = tok < ntok ? XD[(size_t) xrow[n] * (K / 32) + (size_t) S * 8 + ((tid & 15) >> 1)] : 0.0f;
        }
#pragma unroll
        for (int c = 0; c < NSC; ++c) {
            const int i = tid + c * NT, tok = i >> 3;
            const size_t at = (size_t) srow[c] * (K / 32) + (size_t) S * 8 + (i & 7);
            xdr[c] = xsr[c] = 0.0f;
            if (i < MT * 8 && tok < ntok && here(S, i & 7)) {
                xdr[c] = XD[at];
                if constexpr (HAS_MIN) xsr[c] = XS[at];
            }
        }
#endif
    };
    const auto put = [&](int S) {
        if constexpr (RAW) {   // this thread's sub-blocks out of the raw stage, read as fetch() reads the card's memory
            const uintptr_t at = (uintptr_t) (mat + (size_t) (n0 + wr) * row_bytes + (size_t) S * i8m_raw_bytes(T));
            I8P const rb = I8_GPTR((const uint8_t*) (s_raw + wr * SM::RW) + (at & 15) - (size_t) S * i8m_raw_bytes(T));
#pragma unroll
            for (int part = 0; part < PER; ++part) {
                const int ib = i8m_sub<T, RT>(r0, part);
                if (!w_in) continue;
                if constexpr (T == 11) i8m_q3k_load(rb, S, ib, wraw[part]);
                else if constexpr (T == 10) i8m_q2k_load(rb, S, ib, wraw[part]);
                else if constexpr (T == 8) i8m_q8_load(rb, S, ib, wraw[part]);
                else if constexpr (T == 14) i8m_q6k_load(rb, S, ib, wraw[part]);
                else if constexpr (T == 23) i8m_iq4xs_load(rb, S, ib, wraw[part]);
                else i8_load<T>(rb, i8_offs<T>(0, ib & 3), 2 * S + (ib >> 2), wraw[part]);
            }
        }
#pragma unroll
        for (int part = 0; part < PER; ++part) {
            const int ib = i8m_sub<T, RT>(r0, part);
            uint32_t q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float f0 = 0.0f, f1 = 0.0f, mn = 0.0f, mn1 = 0.0f;
            if (w_in && here(S, ib)) {
                if constexpr ((SOA_MODE == 1 || SOA_MODE == 2) && strata::kernels::kq_soa_type_supported(T)) {
                    i8_convert_kq_soa<T>(wraw[part], q, f0, f1, mn);
                } else if constexpr (SOA_MODE == 3 && strata::kernels::dense_soa32_kquant_type(T)) {
                    i8_convert_dense_soa32<T>(wraw[part], ib, kv, q, f0, f1, mn);
                } else if constexpr (T == 11) {
                    i8m_q3k_convert(wraw[part], ib, q, f0, f1);
                } else if constexpr (T == 10) {
                    i8m_q2k_convert(wraw[part], ib, q, f0, f1, mn, mn1);
                } else if constexpr (T == 19) {
                    i8m_iq1s_convert(wraw[part], grid_rd, q, f0);
                } else if constexpr (T == 39) {
                    i8m_mxfp4_convert(wraw[part], kv, q, f0);
                } else if constexpr (T == 40) {
                    i8m_nvfp4_convert(wraw[part], ib, kv, q, f0, f1);
                } else {
                    uint32_t w[I8NW<T>];
                    int m0, m1;
                    float base;
                    i8_pack<T>(wraw[part], ib, w);
                    i8_convert<T>(w, grid_rd, sg_rd, kv, q, m0, m1, base, ib, &mn);
                    f0 = base * (float) m0;
                    f1 = base * (float) m1;
                }
            }
            uint4* dst = (uint4*) (s_w + wr * I8M_LD + ib * 8);
            dst[0] = make_uint4(q[0], q[1], q[2], q[3]);
            dst[1] = make_uint4(q[4], q[5], q[6], q[7]);
            if constexpr (TWO) {
                s_ws[wr * LDS + 2 * ib] = f0;
                s_ws[wr * LDS + 2 * ib + 1] = f1;
            } else {
                s_ws[wr * LDS + (SM::PK ? 2 * ib : ib)] = f0;
            }
            if constexpr (SM::PK) s_ws[wr * LDS + 2 * ib + 1] = mn;
            else if constexpr (HAS_MIN) s_wm[wr * LDB + ib] = mn;
            if constexpr (MIN16) {
                s_m16[wr * LDM + 2 * ib] = mn;
                s_m16[wr * LDM + 2 * ib + 1] = mn1;
            }
        }
#pragma unroll
        for (int n = 0; n < NX; ++n) {
#if I8M_HIP   // (fetch() read something in place of what is not there)
            {
                const int tok = NT / 16 * n + (tid >> 4);
                if (!(tok < ntok && S * 256 + (tid & 15) * 16 < K)) {
                    xr[n] = make_uint4(0, 0, 0, 0);
                    if constexpr (MIN16) x16[n] = 0.0f;
                }
            }
#endif
            *(uint4*) (s_x + (NT / 16 * n + (tid >> 4)) * I8M_LD + (tid & 15) * 4) = xr[n];
            if constexpr (MIN16) {   // the sum of the thread's 16 codes, times their block's scale
                const int sum = __dp4a((int) xr[n].w, 0x01010101, __dp4a((int) xr[n].z, 0x01010101,
                                       __dp4a((int) xr[n].y, 0x01010101, __dp4a((int) xr[n].x, 0x01010101, 0))));
#if I8M_HIP
                s_x16[(tid & 15) * S16 + i8m_xpos(NT / 16 * n + (tid >> 4))] = x16[n] * (float) sum;
#else
                s_x16[(tid & 15) * S16 + NT / 16 * n + (tid >> 4)] = x16[n] * (float) sum;
#endif
            }
        }
#pragma unroll
        for (int c = 0; c < NSC; ++c) {
            const int i = tid + c * NT;
            if (i < MT * 8) {
                const int tok = i >> 3;
#if I8M_HIP   // HIP: by block, [MT] scales then (a type with a minimum) [MT] scale * sum, a row at i8m_xpos()
                const bool ok = tok < ntok && here(S, i & 7);
                float* const p = s_xq + (i & 7) * XSTR + i8m_xpos(tok);
                p[0] = ok ? xdr[c] : 0.0f;
                if constexpr (HAS_MIN) p[MT] = ok ? xsr[c] : 0.0f;
#else
                float* const p = s_xq + (i & 7) * XSTR + (tok >> 1) * XQ + (tok & 1);
                p[0] = xdr[c];
                if constexpr (HAS_MIN) p[2] = xsr[c];
#endif
            }
        }
    };

#if I8M_WMMA
    // HIP (i8m_wmma above).  The block's 8 waves: WN side by side down the 4 tiles of 16 weight rows, TN tiles each,
    // and WM across the activation rows' NJ tiles of 16, TM each, tile wm + WM u (u = 0..TM - 1: the waves in front
    // take the first tiles of a block with fewer rows).  A product as CUDA's above, term for term: per 32-value block
    // (per 16 values for a type with a scale per 16) its integer sum, sum * (weight scale * activation scale) added to
    // the float sum, then the minimum's term, the blocks in their order; so the bits are CUDA's.
    static_assert((NT == 256 || NT == 512) && WR == 64, "the HIP products are written for 8 or 16 waves and 64 weight rows");
    constexpr int NW = NT / 32, WN = NJ >= 4 && NW == 8 ? 2 : 4, TN = 4 / WN, WM = NJ < NW / WN ? NJ : NW / WN, TM = NJ / WM;
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4, wave = tid >> 5;
    const int wn = wave % WN, wm = wave / WN;
    float acc[TM][TN][8];
#pragma unroll
    for (int u = 0; u < TM; ++u)
#pragma unroll
        for (int t = 0; t < TN; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[u][t][i] = 0.0f;
    const uint32_t* const b_row = s_w + (16 * wn * TN + l16) * I8M_LD;   // this lane's weight row of tile t: + 16 t rows
    // FULL: every tile of the wave has rows (the common case), so no tile's test sits among the products
    const auto products = [&](auto full) {
        constexpr bool FULL = decltype(full)::value;
        if constexpr (TWO) {
#pragma unroll 2
            for (int q = 0; q < 16; ++q) {   // a 16-value part: one step
                i8m_frag B[TN];
                float w[TN], m16[TN];
#pragma unroll
                for (int t = 0; t < TN; ++t) {
                    const int row = 16 * (wn * TN + t) + l16;
                    B[t] = i8m_frag16(b_row + 16 * t * I8M_LD + 4 * q, hi);
                    w[t] = s_ws[row * LDS + q];
                    m16[t] = 0.0f;
                    if constexpr (MIN16) m16[t] = s_m16[row * LDM + q];
                }
#pragma unroll
                for (int u = 0; u < TM; ++u) {
                    const int m0 = 16 * (wm + WM * u);
                    if (!FULL && m0 >= ntok) break;
                    const i8m_frag A = i8m_frag16(s_x + (m0 + l16) * I8M_LD + 4 * q, hi);
                    const float4* const xp = (const float4*) (s_xq + (q >> 1) * XSTR + m0 + 8 * hi);
                    const float4 xa = xp[0], xb = xp[1];
                    const float x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    float sm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    if constexpr (MIN16) {
                        const float4* const sp = (const float4*) (s_x16 + q * S16 + m0 + 8 * hi);
                        const float4 sa4 = sp[0], sb4 = sp[1];
                        sm[0] = sa4.x; sm[1] = sa4.y; sm[2] = sa4.z; sm[3] = sa4.w;
                        sm[4] = sb4.x; sm[5] = sb4.y; sm[6] = sb4.z; sm[7] = sb4.w;
                    }
#pragma unroll
                    for (int t = 0; t < TN; ++t) {
                        const i8m_v8 c = i8m_wmma(A, B[t], i8m_v8{0, 0, 0, 0, 0, 0, 0, 0});
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[u][t][i] = fmaf((float) c[i], w[t] * x[i], acc[u][t][i]);
                            if constexpr (MIN16) acc[u][t][i] = fmaf(m16[t], sm[i], acc[u][t][i]);
                        }
                    }
                }
            }
        } else {
#pragma unroll 2
            for (int kb = 0; kb < 8; ++kb) {   // a 32-value block: two steps
                i8m_frag B0[TN], B1[TN];
                float w[TN], mn[TN];
#pragma unroll
                for (int t = 0; t < TN; ++t) {
                    const int row = 16 * (wn * TN + t) + l16;
                    i8m_frag32(b_row + 16 * t * I8M_LD + 8 * kb, hi, B0[t], B1[t]);
                    mn[t] = 0.0f;
                    if constexpr (SM::PK) {
                        const float2 v = *(const float2*) (s_ws + row * LDS + 2 * kb);
                        w[t] = v.x;
                        mn[t] = v.y;
                    } else {
                        w[t] = s_ws[row * LDS + kb];
                        if constexpr (HAS_MIN) mn[t] = s_wm[row * LDB + kb];
                    }
                }
#pragma unroll
                for (int u = 0; u < TM; ++u) {
                    const int m0 = 16 * (wm + WM * u);
                    if (!FULL && m0 >= ntok) break;
                    i8m_frag A0, A1;
                    i8m_frag32(s_x + (m0 + l16) * I8M_LD + 8 * kb, hi, A0, A1);
                    const float4* const xp = (const float4*) (s_xq + kb * XSTR + m0 + 8 * hi);
                    const float4 xa = xp[0], xb = xp[1];
                    const float x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    float sm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    if constexpr (HAS_MIN) {
                        const float4* const sp = (const float4*) (s_xq + kb * XSTR + MT + m0 + 8 * hi);
                        const float4 sa4 = sp[0], sb4 = sp[1];
                        sm[0] = sa4.x; sm[1] = sa4.y; sm[2] = sa4.z; sm[3] = sa4.w;
                        sm[4] = sb4.x; sm[5] = sb4.y; sm[6] = sb4.z; sm[7] = sb4.w;
                    }
#pragma unroll
                    for (int t = 0; t < TN; ++t) {
                        i8m_v8 c = i8m_wmma(A0, B0[t], i8m_v8{0, 0, 0, 0, 0, 0, 0, 0});
                        c = i8m_wmma(A1, B1[t], c);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[u][t][i] = fmaf((float) c[i], w[t] * x[i], acc[u][t][i]);
                            if constexpr (HAS_MIN) acc[u][t][i] = fmaf(mn[t], sm[i], acc[u][t][i]);
                        }
                    }
                }
            }
        }
    };
    const auto multiply = [&]() {
        if (wm >= WM) return;
        if (16 * (wm + WM * (TM - 1)) < ntok) products(std::true_type{});
        else products(std::false_type{});
    };
    (void) LDB; (void) XQ; (void) LDM; (void) S16;

    const int stages = (K + 255) / 256;
    fetch(0);
    for (int S = 0; S < stages; ++S) {
        i8m_bar();   // the stage before is multiplied (and the tables are written)
        put(S);
        i8m_bar();
        if (S + 1 < stages) fetch(S + 1);   // read while this stage is multiplied
        multiply();
    }
    if (wm >= WM) return;
#pragma unroll
    for (int u = 0; u < TM; ++u) {
        const int m0 = 16 * (wm + WM * u);
        if (m0 >= ntok) break;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if I8M_WMMA == 12
            const int m = m0 + 8 * hi + i;
#else
            const int m = m0 + 2 * i + hi;
#endif
            const int id = s_id[m];
            if (id < 0) continue;
            float* const out = Y + (size_t) id * (size_t) ldy;
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                const int n = n0 + 16 * (wn * TN + t) + l16;
                if (n < n_out) out[n] = acc[u][t][i];
            }
        }
    }
#elif I8M_DOT4
    // HIP without matrix cores (RDNA2): the products on the signed dot4, __dp4a (v_dot4_i32_i8).  Thread tid takes the
    // weight rows wg + 16 i (i = 0..3, wg = tid % 16) and the activation rows ag + 16 j (ag = tid / 16, j < MT / 16): a
    // block's 4 x 8 weight words and 8 activation words a row go from LDS into registers once and into 4 x MT / 16
    // products.  A product as CUDA's and the WMMA bodies', term for term: per 32-value block (per 16 values for a type
    // with a scale per 16) its integer sum, exact in any order, then sum * (weight scale * activation scale) added to
    // the float sum, then the minimum's term, the blocks in their order; so the bits are the same.
    static_assert(NT == 256 && WR == 64, "the dot4 products are written for 256 threads and 64 weight rows");
    constexpr int TJ = MT / 16;   // activation rows a thread
    const int wg = tid & 15, ag = tid >> 4;
    float acc[4][TJ];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TJ; ++j) acc[i][j] = 0.0f;
    const auto dot8 = [](const uint4& xa, const uint4& xb, const uint4& wa, const uint4& wb) {
        int c = __dp4a((int) xa.w, (int) wa.w, __dp4a((int) xa.z, (int) wa.z, __dp4a((int) xa.y, (int) wa.y, __dp4a((int) xa.x, (int) wa.x, 0))));
        return __dp4a((int) xb.w, (int) wb.w, __dp4a((int) xb.z, (int) wb.z, __dp4a((int) xb.y, (int) wb.y, __dp4a((int) xb.x, (int) wb.x, c))));
    };
    const auto multiply = [&]() {
        if constexpr (TWO) {
#pragma unroll 2
            for (int q = 0; q < 16; ++q) {   // a 16-value part
                uint4 wq[4];
                float w[4], m16[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = wg + 16 * i;
                    wq[i] = *(const uint4*) (s_w + r * I8M_LD + 4 * q);
                    w[i] = s_ws[r * LDS + q];
                    m16[i] = 0.0f;
                    if constexpr (MIN16) m16[i] = s_m16[r * LDM + q];
                }
#pragma unroll
                for (int j = 0; j < TJ; ++j) {
                    const int m = ag + 16 * j;
                    if (m >= ntok) break;
                    const uint4 xq = *(const uint4*) (s_x + m * I8M_LD + 4 * q);
                    const float xs = s_xq[(q >> 1) * XSTR + m];
                    float sm = 0.0f;
                    if constexpr (MIN16) sm = s_x16[q * S16 + m];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int c = __dp4a((int) xq.w, (int) wq[i].w, __dp4a((int) xq.z, (int) wq[i].z,
                                      __dp4a((int) xq.y, (int) wq[i].y, __dp4a((int) xq.x, (int) wq[i].x, 0))));
                        acc[i][j] = fmaf((float) c, w[i] * xs, acc[i][j]);
                        if constexpr (MIN16) acc[i][j] = fmaf(m16[i], sm, acc[i][j]);
                    }
                }
            }
        } else {
#pragma unroll 1
            for (int kb = 0; kb < 8; ++kb) {   // a 32-value block
                uint4 wa[4], wb[4];
                float w[4], mn[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = wg + 16 * i;
                    wa[i] = *(const uint4*) (s_w + r * I8M_LD + 8 * kb);
                    wb[i] = *(const uint4*) (s_w + r * I8M_LD + 8 * kb + 4);
                    mn[i] = 0.0f;
                    if constexpr (SM::PK) {
                        const float2 v = *(const float2*) (s_ws + r * LDS + 2 * kb);
                        w[i] = v.x;
                        mn[i] = v.y;
                    } else {
                        w[i] = s_ws[r * LDS + kb];
                        if constexpr (HAS_MIN) mn[i] = s_wm[r * LDB + kb];
                    }
                }
#pragma unroll
                for (int j = 0; j < TJ; ++j) {
                    const int m = ag + 16 * j;
                    if (m >= ntok) break;
                    const uint4 xa = *(const uint4*) (s_x + m * I8M_LD + 8 * kb), xb = *(const uint4*) (s_x + m * I8M_LD + 8 * kb + 4);
                    const float xs = s_xq[kb * XSTR + m];
                    float sm = 0.0f;
                    if constexpr (HAS_MIN) sm = s_xq[kb * XSTR + MT + m];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc[i][j] = fmaf((float) dot8(xa, xb, wa[i], wb[i]), w[i] * xs, acc[i][j]);
                        if constexpr (HAS_MIN) acc[i][j] = fmaf(mn[i], sm, acc[i][j]);
                    }
                }
            }
        }
    };
    (void) LDB; (void) XQ; (void) LDM; (void) S16;

    const int stages = (K + 255) / 256;
    fetch(0);
    for (int S = 0; S < stages; ++S) {
        i8m_bar();   // the stage before is multiplied (and the tables are written)
        put(S);
        i8m_bar();
        if (S + 1 < stages) fetch(S + 1);   // read while this stage is multiplied
        multiply();
    }
#pragma unroll
    for (int j = 0; j < TJ; ++j) {
        const int m = ag + 16 * j;
        if (m >= ntok) break;
        const int id = s_id[m];
        if (id < 0) continue;
        float* const out = Y + (size_t) id * (size_t) ldy;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int n = n0 + wg + 16 * i;
            if (n < n_out) out[n] = acc[i][j];
        }
    }
#else
    // The products of a stage.  A warp's operands come out of shared memory by ldmatrix, four 8 x 16-byte pieces an
    // instruction: its two tiles of 16 weight rows (NA = 2) for two 32-value blocks, and an 8-row tile of activations
    // for the same two, which then goes into the products of both weight tiles; a thread's two activation rows' scales
    // are one 8- or 16-byte read.  Each sum takes its terms in the order of the blocks, so a product does not depend
    // on how its launch is cut.
    const int lane = tid & 31;
    const uint32_t* const a_row = s_w + (i0 + ((lane >> 3) & 1) * 8 + (lane & 7)) * I8M_LD + (lane >> 4) * 4;
    const uint32_t* const b_row = s_x + (8 * jp + (lane & 7)) * I8M_LD + (lane >> 4) * 8 + ((lane >> 3) & 1) * 4;
    const auto scales = [&](int kb, int j0, float& x0, float& x1, float& s0, float& s1) {
        const float* const p = s_xq + kb * XSTR + (j0 / 2 + tg) * XQ;
        if constexpr (HAS_MIN) {
            const float4 v = *(const float4*) p;
            x0 = v.x; x1 = v.y; s0 = v.z; s1 = v.w;
        } else {
            const float2 v = *(const float2*) p;
            x0 = v.x; x1 = v.y; s0 = s1 = 0.0f;
        }
    };
    const auto multiply = [&]() {
        if constexpr (TWO) {
#pragma unroll
            for (int kq = 0; kq < 16; kq += 4) {
                uint32_t A[2][NA][4];   // [kq / 2 pair][tile]: {a0, a1} of kq, kq + 1 (or kq + 2, kq + 3)
                float w0[4][NA], w1[4][NA], m0[4][NA], m1[4][NA];
#pragma unroll
                for (int a = 0; a < NA; ++a) {
                    i8m_ldsm4(A[0][a], a_row + 16 * a * I8M_LD + kq * 4);
                    i8m_ldsm4(A[1][a], a_row + 16 * a * I8M_LD + (kq + 2) * 4);
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        w0[h][a] = sa[16 * a * LDS + kq + h];
                        w1[h][a] = sa[(16 * a + 8) * LDS + kq + h];
                        m0[h][a] = m1[h][a] = 0.0f;
                        if constexpr (MIN16) {
                            m0[h][a] = s_m16[(i0 + 16 * a + g) * LDM + kq + h];
                            m1[h][a] = s_m16[(i0 + 16 * a + g + 8) * LDM + kq + h];
                        }
                    }
                }
#pragma unroll
                for (int n = 0; n < NJW; ++n) {
                    const int j0 = 8 * (CG * n + jp);
                    if (j0 >= ntok) break;
                    uint32_t B[4];   // b0 of kq .. kq + 3
                    i8m_ldsm4(B, b_row + 8 * CG * n * I8M_LD + kq * 4);
                    float x0[2], x1[2], s0, s1;
                    scales(kq >> 1, j0, x0[0], x1[0], s0, s1);
                    scales((kq >> 1) + 1, j0, x0[1], x1[1], s0, s1);
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float2 sm16 = make_float2(0.0f, 0.0f);
                        if constexpr (MIN16) sm16 = *(const float2*) (s_x16 + (kq + h) * S16 + j0 + 2 * tg);
#pragma unroll
                        for (int a = 0; a < NA; ++a) {
                            int c[4] = {0, 0, 0, 0};
                            i8m_mma16(c, A[h >> 1][a][2 * (h & 1)], A[h >> 1][a][2 * (h & 1) + 1], B[h]);
                            const float xa = x0[h >> 1], xb = x1[h >> 1];
                            acc[a][n][0] = fmaf((float) c[0], w0[h][a] * xa, acc[a][n][0]);
                            acc[a][n][1] = fmaf((float) c[1], w0[h][a] * xb, acc[a][n][1]);
                            acc[a][n][2] = fmaf((float) c[2], w1[h][a] * xa, acc[a][n][2]);
                            acc[a][n][3] = fmaf((float) c[3], w1[h][a] * xb, acc[a][n][3]);
                            if constexpr (MIN16) {
                                acc[a][n][0] = fmaf(m0[h][a], sm16.x, acc[a][n][0]);
                                acc[a][n][1] = fmaf(m0[h][a], sm16.y, acc[a][n][1]);
                                acc[a][n][2] = fmaf(m1[h][a], sm16.x, acc[a][n][2]);
                                acc[a][n][3] = fmaf(m1[h][a], sm16.y, acc[a][n][3]);
                            }
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int kb = 0; kb < 8; kb += 2) {
                uint32_t A[2][NA][4];   // [block kb + h][tile]: a0 .. a3
                float w0[2][NA], w1[2][NA], m0[2][NA], m1[2][NA];
                if constexpr (SM::PK) {
#pragma unroll
                    for (int a = 0; a < NA; ++a) {
                        const float4 v0 = *(const float4*) (sa + 16 * a * LDS + 2 * kb);
                        const float4 v1 = *(const float4*) (sa + (16 * a + 8) * LDS + 2 * kb);
                        w0[0][a] = v0.x; m0[0][a] = v0.y; w0[1][a] = v0.z; m0[1][a] = v0.w;
                        w1[0][a] = v1.x; m1[0][a] = v1.y; w1[1][a] = v1.z; m1[1][a] = v1.w;
                    }
                }
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int a = 0; a < NA; ++a) {
                        i8m_ldsm4(A[h][a], a_row + 16 * a * I8M_LD + (kb + h) * 8);
                        if constexpr (!SM::PK) {
                            m0[h][a] = m1[h][a] = 0.0f;
                            w0[h][a] = sa[16 * a * LDS + kb + h];
                            w1[h][a] = sa[(16 * a + 8) * LDS + kb + h];
                            if constexpr (HAS_MIN) {
                                m0[h][a] = sm[16 * a * LDB + kb + h];
                                m1[h][a] = sm[(16 * a + 8) * LDB + kb + h];
                            }
                        }
                    }
#pragma unroll
                for (int n = 0; n < NJW; ++n) {
                    const int j0 = 8 * (CG * n + jp);
                    if (j0 >= ntok) break;
                    uint32_t B[4];   // b0, b1 of block kb, then of kb + 1
                    i8m_ldsm4(B, b_row + 8 * CG * n * I8M_LD + kb * 8);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float x0, x1, s0, s1;
                        scales(kb + h, j0, x0, x1, s0, s1);
#pragma unroll
                        for (int a = 0; a < NA; ++a) {
                            int c[4] = {0, 0, 0, 0};
                            i8m_mma32(c, A[h][a][0], A[h][a][1], A[h][a][2], A[h][a][3], B[2 * h], B[2 * h + 1]);
                            acc[a][n][0] = fmaf((float) c[0], w0[h][a] * x0, acc[a][n][0]);
                            acc[a][n][1] = fmaf((float) c[1], w0[h][a] * x1, acc[a][n][1]);
                            acc[a][n][2] = fmaf((float) c[2], w1[h][a] * x0, acc[a][n][2]);
                            acc[a][n][3] = fmaf((float) c[3], w1[h][a] * x1, acc[a][n][3]);
                            if constexpr (HAS_MIN) {
                                acc[a][n][0] = fmaf(m0[h][a], s0, acc[a][n][0]);
                                acc[a][n][1] = fmaf(m0[h][a], s1, acc[a][n][1]);
                                acc[a][n][2] = fmaf(m1[h][a], s0, acc[a][n][2]);
                                acc[a][n][3] = fmaf(m1[h][a], s1, acc[a][n][3]);
                            }
                        }
                    }
                }
            }
        }
    };

    const int stages = (K + 255) / 256;
    fetch(0);
    for (int S = 0; S < stages; ++S) {
        if constexpr (RAW) i8m_cp_wait();   // this thread's pieces of the raw stage (fetch() after put() reads it: one copy)
        __syncthreads();   // the stage before is multiplied (and the tables are written)
        put(S);
        __syncthreads();
        if (S + 1 < stages) fetch(S + 1);   // read while this stage is multiplied
        multiply();
    }

    // a thread holds weight rows i0 + 16 a + g and 8 more for activation rows j0 + 2 tg and j0 + 2 tg + 1
#pragma unroll
    for (int n = 0; n < NJW; ++n) {
        const int j0 = 8 * (CG * n + jp);
        if (j0 >= ntok) break;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int col = j0 + 2 * tg + l;
            const int id = SM75_COMPACT ? (col < ntok ? (ids ? ids[c0 + col] : c0 + col) : -1) : s_id[col];
            if (id < 0) continue;
            float* out = Y + (size_t) id * (size_t) ldy;
#pragma unroll
            for (int a = 0; a < NA; ++a) {
                const int ia = n0 + i0 + 16 * a + g;
                if (ia < n_out) out[ia] = acc[a][n][l];
                if (ia + 8 < n_out) out[ia + 8] = acc[a][n][2 + l];
            }
        }
    }
#endif   // I8M_WMMA / I8M_DOT4
#endif
}

#if !defined(__HIPCC__)
// the architecture the code running on this card was compiled for (a build may hold no pass for the card's own)
__global__ void i8m_arch_kernel(int* out) {
#if defined(__CUDA_ARCH__)
    *out = __CUDA_ARCH__;
#else
    *out = 0;
#endif
}

#endif

struct I8mCard {
    bool read = false, on = false;
    int arch = 0;                       // the architecture of the code it runs (i8m_arch_kernel)
    size_t shared = 0, shared_sm = 0;   // a block's most, a multiprocessor's
};

// gemm_iq_i8_turing(): the kernel also where it is off by default, which a model asks for: Turing's code (sm_75).  On
// HIP (RDNA3 / RDNA4) it is on by default, and --no-prompt-int8 turns it off
#if defined(__HIPCC__)
std::atomic<bool> i8m_turing{true};
#else
// STRATA_PF_I8MMA_TURING=1 enables the int8 prompt kernel on Turing (sm_75, m8n8k16), where it is off by default.
// Read at static init so i8m_card() (which caches `on` per device) sees it; unset keeps the original off behaviour.
std::atomic<bool> i8m_turing{ [] {
    const char* v = std::getenv("STRATA_PF_I8MMA_TURING");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}() };
#endif

// the current card: int8 tensor cores in the code it runs (Ampere's, or Turing's when asked), and the shared memory
// it gives a block
I8mCard i8m_card() {
    static I8mCard known[64];
    static std::mutex mu;
    static const bool off = [] { const char* v = std::getenv("STRATA_PF_I8MMA"); return v != nullptr && v[0] == '0'; }();
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return I8mCard{};
    std::lock_guard<std::mutex> lock(mu);
#if defined(__HIPCC__)
    // HIP: RDNA3's and RDNA4's matrix cores (i8m_wmma), arch 1100 or 1200, and RDNA2's dot4 (I8M_DOT4), arch 1030; any
    // other AMD card has no pass of the kernel
    if (!known[dev].read) {
        I8mCard c;
        c.read = true;
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            c.arch = gfx_arch_is_gfx12_wmma(p.gcnArchName) ? 1200 : gfx_arch_is_gfx11_wmma(p.gcnArchName) ? 1100
                   : gfx_arch_is_rdna2(p.gcnArchName) ? 1030 : 0;
            c.shared = (size_t) p.sharedMemPerBlock;
            c.shared_sm = (size_t) p.maxSharedMemoryPerMultiProcessor;
        }
        known[dev] = c;
    }
    I8mCard c = known[dev];
    c.on = c.arch != 0 && i8m_turing.load(std::memory_order_relaxed);
    return c;
#else
    if (!known[dev].read) {
        I8mCard c;
        c.read = true;
        int v = 0, *d_arch = nullptr, arch = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess) c.shared = (size_t) v;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess) c.shared_sm = (size_t) v;
        if (cudaMalloc(&d_arch, sizeof(int)) == cudaSuccess) {
            i8m_arch_kernel<<<1, 1>>>(d_arch);
            i8m_init_sg_kernel<<<1, 256>>>();
            if (cudaMemcpy(&arch, d_arch, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) arch = 0;
            cudaFree(d_arch);
        }
        (void) cudaGetLastError();
        c.arch = arch;
        known[dev] = c;
    }
    I8mCard c = known[dev];
    c.on = c.arch >= 800 || (c.arch >= 750 && i8m_turing.load(std::memory_order_relaxed));
    return c;
#endif
}

#if !defined(__HIPCC__)
int i8m_m2a_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_PF_I8M_M2A");
        if (v == nullptr || v[0] == '\0') return 4;   // default: bit2=moe_tasks (net positive); bit0/bit1 off on sm_75
        const int x = std::atoi(v);
        if (x < 0) return 0;
        return x;
    }();
    return mask;
}

// Shale v0.4 Milestone 2-B/2-C: Turing sm_75 dedicated K_STAGE=128 (4 sub-blocks) 2/3-CTA/SM zero-spill tensor-core kernel.
// Eliminates the 64 KiB SMEM 1-CTA/SM bottleneck by halving K_STAGE (256 -> 128) and replacing +4-word row padding
// with 0-padding 3-bit XOR swizzling (I8M128_LD = 32 words = 128 B, 0 bank conflict for STS.128 and ldmatrix.x4/.x2).
// Single-kb multiply() with ldmatrix.x2 for B + SMEM s_from cuts peak live registers by ~20 regs -> STACK=0, LDL=0, STL=0
// across all NJ=8/NJ=4/NJ=2 types while preserving exact 0-ULP accumulation order and 2-3 CTAs/SM on sm_75!
//
// STRATA_PF_I8M_K128 bitmask (default 61 = bit0|bit2|bit3|bit4|bit5; set =0 to revert to K_STAGE=256 i8m_kernel):
//   bit 0 (1):  Dense K-quants SOA=3 & generic AoS SOA=0 (Q4_K/Q5_K/Q6_K/IQ4_XS, NJ=8)
//   bit 1 (2):  Dense Q8_0 big-N (opt-in; off by default as K256 already saturates 68 SMs)
//   bit 2 (4):  MoE IQ3/IQ2 NJ=8 SOA=1/2 (IQ3_S/IQ3_XXS/IQ2_XXS) + compact task table
//   bit 3 (8):  Dense Q8_0 SOA=4 small-N wave-tail breaker (n_mats==1 && n_out<=512 -> NJ=4 MT=64, 18.8 KiB SMEM)
//   bit 4 (16): MoE IQ2_XS/IQ2_S NJ=8 SOA=1/2 (T=17/22, GW=0 -> 31,552 B <= 32 KiB, 2 CTAs/SM)
//   bit 5 (32): MoE small-expert NJ=2 SOA=1/2 (T=16/17/18/21/22 -> 17.1-18.1 KiB with s_sg in SMEM, 3 CTAs/SM)
//   bit 6 (64): Experimental AoS MoE K-quants (Q3_K/Q4_K/Q5_K) NJ=2/4/8 + OUT_F16 (opt-in; off by default until SoA)
int i8m_k128_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_PF_I8M_K128");
        if (v == nullptr || v[0] == '\0') return 61;
        const int x = std::atoi(v);
        return x <= 0 ? 0 : x;
    }();
    return mask;
}

// Shale v0.4 M12 bitmask (default 15):
//   bit 0 (1): MoE NJ=4 (MT=64) tile + {32, 64} bucketing (merges >64 into single NJ=8 launch)
//   bit 1 (2): Zero-VRAM compact active-expert by_at dispatch (reuses cb in tab_)
//   bit 2 (4): SMEM big-grid table for IQ2_XS (NJ=2/4), IQ2_S (NJ=4), IQ1_M (NJ=4) with zero occupancy loss
//   bit 3 (8): Upgrade IQ1_M (T=29, SOA_MODE=0) from legacy 61 KiB 1-CTA/SM i8m_kernel to 2/3-CTA/SM i8m_k128_kernel
int i8m_m12_opt_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_PF_M12_OPT");
        if (v == nullptr || v[0] == '\0') return 15;
        const int x = std::atoi(v);
        return x <= 0 ? 0 : x;
    }();
    return mask;
}

template <int T, int NJ, bool SMEM_BIG_GRID = false>
struct I8mSmem128 {
    static_assert(NJ == 2 || NJ == 4 || NJ == 8);
    static constexpr int WR   = 64;
    static constexpr int MT   = 16 * NJ;
    static constexpr int LD   = 32;   // 128 bytes/row, 0 padding, 3-bit XOR swizzled on 16B chunks
    static constexpr bool kBigGrid = SMEM_BIG_GRID && i8_gg_type(T) && ((NJ == 4) || (NJ == 2 && i8_grid_words(T) <= 1024));
    static constexpr int GW   = ((!i8_gg_type(T) || kBigGrid) && i8_grid_words(T) > 4) ? ((i8_grid_words(T) + 3) / 4 * 4) : 0;
    static constexpr int SG   = i8_sign_type(T) ? 512 : 0;
    static constexpr bool TWO = i8m_two(T);
    static constexpr bool MN  = i8_min_type(T);
    static constexpr bool PK  = MN && !TWO;
    // Bank-conflict-free LDS strides for 4 sub-blocks/stage (PK uses 10 = 8B aligned for float2 & 0-conflict across g=0..7)
    static constexpr int LDS    = TWO ? 9 : (PK ? 10 : 4);
    static constexpr int XQ     = MN ? 4 : 2;
    static constexpr int XSTR   = (MT / 2) * XQ + 4;
    static constexpr int o_sg   = GW;
    static constexpr int o_w    = o_sg + SG;
    static constexpr int o_x    = o_w + WR * LD;
    static constexpr int o_ws   = o_x + MT * LD;
    static constexpr int o_xq   = ((o_ws + WR * LDS) + 3) / 4 * 4;
    static constexpr int o_from = o_xq + 4 * XSTR;
    static constexpr int total  = o_from + MT;
    static constexpr size_t bytes = (size_t) total * 4;
};

template <int T, int NJ, int SOA_MODE, bool SMEM_BIG_GRID = false, bool OUT_F16 = false>
__global__ void __launch_bounds__(256, (NJ == 2 ? 3 : 2))
i8m_k128_kernel(const uint8_t* __restrict__ W, size_t mat_bytes, size_t row_bytes,
                int n_out, int K,
                const uint8_t* __restrict__ X, const float* __restrict__ XD,
                const float* __restrict__ XS, const int32_t* __restrict__ bounds, int ch_per_e,
                const int32_t* __restrict__ ids, const int32_t* __restrict__ from,
                const long long* __restrict__ at, float* __restrict__ Y, long long ldy,
                const uint32_t* __restrict__ tasks = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using SM = I8mSmem128<T, NJ, SMEM_BIG_GRID>;
    static_assert(SM::bytes <= 32768, "I8mSmem128 must fit <= 32 KiB for 2 CTAs/SM on sm_75");
    static_assert(!i8m_min16(T), "Q2_K MIN16 uses K_STAGE=256 fallback");
    constexpr int WR   = 64;
    constexpr int MT   = SM::MT;
    constexpr int LD   = SM::LD;
    constexpr int LDS  = SM::LDS;
    constexpr int XQ   = SM::XQ;
    constexpr int XSTR = SM::XSTR;
    constexpr int NT   = 256;
    constexpr int NA   = 2;
    constexpr int CG   = 4;               // (NT / 32) / RG = 8 / 2 (RG = WR / (16 * NA) = 2)
    constexpr int NJW  = (2 * NJ) / CG;   // 4 (NJ=8), 2 (NJ=4), or 1 (NJ=2)
    constexpr int NX   = MT / 32;         // 4 (NJ=8), 2 (NJ=4), or 1 (NJ=2) uint4 loads/thread
    constexpr int NSC  = (MT * 4 + NT - 1) / NT;   // 2 (NJ=8) or 1 (NJ=4, NJ=2) scale loads/thread
    constexpr bool TWO     = SM::TWO;
    constexpr bool HAS_MIN = SM::MN;
    constexpr bool PK      = SM::PK;

    extern __shared__ uint4 i8m128_dyn[];
    uint32_t* const smem   = (uint32_t*) i8m128_dyn;
    uint32_t* const s_grid = smem;
    uint32_t* const s_sg   = smem + SM::o_sg;
    uint32_t* const s_w    = smem + SM::o_w;
    uint32_t* const s_x    = smem + SM::o_x;
    float* const    s_ws   = (float*) (smem + SM::o_ws);
    float* const    s_xq   = (float*) (smem + SM::o_xq);
    int* const      s_from = (int*) (smem + SM::o_from);

    int e, ch;
    if (tasks) {
        if (blockIdx.y >= tasks[0]) return;
        const uint32_t tk = tasks[1 + blockIdx.y];
        e  = (int) (tk >> 14);
        ch = (int) (tk & 0x3fffu);
    } else {
        e  = blockIdx.y / ch_per_e;
        ch = blockIdx.y % ch_per_e;
    }
    const int c0 = bounds[e] + ch * MT;
    const int r1 = bounds[e + 1];
    if (c0 >= r1) return;
    const int ntok = min(MT, r1 - c0);
    const int n0   = blockIdx.x * WR;
    const int tid  = threadIdx.x;
    const uint8_t* const mat = W + (at ? (size_t) at[e] : (size_t) e * mat_bytes);

    const uint32_t* grid_rd = i8_grid_src<T>();
    if constexpr (SM::GW > 0) {
        for (int i = tid; i < i8_grid_words(T); i += NT) s_grid[i] = grid_rd[i];
        grid_rd = s_grid;
    }
    if constexpr (i8_sign_type(T)) {
        const uint32_t b = (uint32_t) tid;
        uint32_t sb = b;
        if constexpr (T != 21 && T != 22) sb = (b & 127u) | (((uint32_t) __popc(b & 127u) & 1u) << 7);
        uint32_t mlo = 0, mhi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mlo |= ((sb >> k) & 1u) ? (0xFFu << (8 * k)) : 0u;
            mhi |= ((sb >> (4 + k)) & 1u) ? (0xFFu << (8 * k)) : 0u;
        }
        *(uint2*) (s_sg + 2 * b) = make_uint2(mlo, mhi);
    }
    if (from && tid < MT) {
        s_from[tid] = (tid < ntok) ? from[c0 + tid] : 0;
    }

    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr ((T == 20 || T == 23) && !((SOA_MODE == 1 || SOA_MODE == 2) && strata::kernels::kq_soa_type_supported(T))) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }

    // 4 threads per weight row (PER=1 sub-block per thread per K_STAGE=128)
    const int wr = tid >> 2;
    const int r0 = tid & 3;
    const bool w_in = (n0 + wr) < n_out;
    I8P const blob = I8_GPTR(mat + (size_t) n0 * row_bytes);
    const uint32_t row_off = (uint32_t) ((size_t) wr * row_bytes);

    // Warp tensor-core geometry: NA=2, RG=2, CG=4
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tg   = lane & 3;
    const int l7   = lane & 7;
    const int i0   = (warp & 1) * 32;
    const int jp   = warp >> 1;
    const float* const sa = s_ws + (i0 + g) * LDS;

    float acc[NA][NJW][4];
#pragma unroll
    for (int a = 0; a < NA; ++a)
#pragma unroll
        for (int n = 0; n < NJW; ++n)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[a][n][l] = 0.0f;

    // Staging registers (PER=1 weight sub-block + NX activation uint4s + NSC activation scales)
    // K-Quant MoE True SoA (SOA_MODE=1/2, T=11/12/13) packs raw subblock into just 5/6/7 u32s -> full pipeline overlap & STACK=0!
    constexpr bool kKqMoeSoa = (SOA_MODE == 1 || SOA_MODE == 2) && strata::kernels::kq_soa_type_supported(T);
    constexpr int  kRawN     = kKqMoeSoa ? ((T == 11 || T == 23) ? 5 : (T == 12 ? 6 : ((T == 13 || T == 14) ? 7 : 9))) : I8M_RAW<T>;
    constexpr bool kDeferW   = ((!kKqMoeSoa) && ((I8M_RAW<T> >= 16) || (T == 12 && NJ == 8 && OUT_F16))) || (kKqMoeSoa && (T == 8 || T == 23) && NJ == 8);
    uint32_t wraw[kDeferW ? 1 : kRawN];
    uint4 xr[NX];
    float xdr[NSC];
    float xsr[HAS_MIN ? NSC : 1];

    const int xc  = tid & 7;
    const int xr0 = tid >> 3;
    const int kb_x_stride = K >> 5;

    const auto fetch_w = [&](int hs, uint32_t (&wr_buf)[kRawN]) {
        const int S_ = hs >> 1;
        const int ib = ((hs & 1) << 2) + r0;
        if (w_in) {
            if constexpr (kKqMoeSoa) {
                i8_load_kq_soa<T, SOA_MODE>(mat, n0 + wr, S_, ib, n_out, K, wr_buf);
            } else if constexpr ((SOA_MODE == 1 || SOA_MODE == 2) && i8_iq_soa_type(T)) {
                i8_load_soa<T, SOA_MODE>(mat, n0 + wr, S_, ib, n_out, K, wr_buf);
            } else if constexpr (SOA_MODE == 3 && strata::kernels::dense_soa32_kquant_type(T)) {
                i8_load_dense_soa32<T>(mat, n0 + wr, S_, ib, K, wr_buf);
            } else if constexpr (SOA_MODE == 4 && T == 8) {
                i8m_q8_soa_load(mat, n0 + wr, n_out, K, S_, ib, wr_buf);
            } else if constexpr (T == 8) {
                i8m_q8_load(blob + row_off, S_, ib, wr_buf);
            } else if constexpr (T == 11) {
                i8m_q3k_load(blob + row_off, S_, ib, wr_buf);
            } else if constexpr (T == 14) {
                i8m_q6k_load(blob + row_off, S_, ib, wr_buf);
            } else if constexpr (T == 23) {
                i8m_iq4xs_load(blob + row_off, S_, ib, wr_buf);
            } else {
                i8_load<T>(blob, i8_offs<T>(row_off, ib & 3), 2 * S_ + (ib >> 2), wr_buf);
            }
        }
    };

    const auto fetch = [&](int hs) {
        if constexpr (!kDeferW) {
            fetch_w(hs, wraw);
        }
        const size_t x_k_off = (size_t) hs * 128u + (size_t) xc * 16u;
#pragma unroll
        for (int n = 0; n < NX; ++n) {
            const int tok = 32 * n + xr0;
            if (tok < ntok) {
                const int rx = from ? s_from[tok] : (c0 + tok);
                xr[n] = *(const uint4*) (X + (size_t) rx * (size_t) K + x_k_off);
            } else {
                xr[n] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const size_t s_k_off = (size_t) hs * 4u + (size_t) (tid & 3);
#pragma unroll
        for (int c = 0; c < NSC; ++c) {
            const int tok = (tid + c * NT) >> 2;
            if (tok < ntok) {
                const int rs = from ? s_from[tok] : (c0 + tok);
                const size_t at_s = (size_t) rs * (size_t) kb_x_stride + s_k_off;
                xdr[c] = XD[at_s];
                if constexpr (HAS_MIN) xsr[c] = XS[at_s];
            } else {
                xdr[c] = 0.0f;
                if constexpr (HAS_MIN) xsr[c] = 0.0f;
            }
        }
    };

    const auto put = [&](int hs) {
#pragma unroll
        for (int n = 0; n < NX; ++n) {
            const int r = 32 * n + xr0;
            *(uint4*) (s_x + r * LD + ((xc ^ (r & 7)) << 2)) = xr[n];
        }
#pragma unroll
        for (int c = 0; c < NSC; ++c) {
            const int i = tid + c * NT;
            if (i < MT * 4) {
                const int tok = i >> 2;
                const int kb_loc = i & 3;
                float* const p = s_xq + kb_loc * XSTR + (tok >> 1) * XQ + (tok & 1);
                p[0] = xdr[c];
                if constexpr (HAS_MIN) p[2] = xsr[c];
            }
        }
        const int ib = ((hs & 1) << 2) + r0;
        uint32_t q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float f0 = 0.0f, f1 = 0.0f, mn = 0.0f;
        auto decode_from = [&](const uint32_t (&wr_buf)[kRawN]) {
            if constexpr (kKqMoeSoa) {
                i8_convert_kq_soa<T>(wr_buf, q, f0, f1, mn);
            } else if constexpr (SOA_MODE == 3 && strata::kernels::dense_soa32_kquant_type(T)) {
                i8_convert_dense_soa32<T>(wr_buf, ib, kv, q, f0, f1, mn);
            } else if constexpr (T == 11) {
                i8m_q3k_convert(wr_buf, ib, q, f0, f1);
            } else {
                uint32_t w[I8NW<T>];
                int m0, m1;
                float base;
                i8_pack<T>(wr_buf, ib, w);
                i8_convert<T>(w, grid_rd, (const uint2*) s_sg, kv, q, m0, m1, base, ib, &mn);
                f0 = base * (float) m0;
                f1 = base * (float) m1;
            }
        };
        if (w_in) {
            if constexpr (kDeferW) {
                uint32_t wraw_loc[kRawN];
                fetch_w(hs, wraw_loc);
                decode_from(wraw_loc);
            } else {
                decode_from(wraw);
            }
        }
        const int wr7 = wr & 7;
        *(uint4*) (s_w + wr * LD + (((2 * r0)     ^ wr7) << 2)) = make_uint4(q[0], q[1], q[2], q[3]);
        *(uint4*) (s_w + wr * LD + (((2 * r0 + 1) ^ wr7) << 2)) = make_uint4(q[4], q[5], q[6], q[7]);
        if constexpr (TWO) {
            s_ws[wr * LDS + 2 * r0]     = f0;
            s_ws[wr * LDS + 2 * r0 + 1] = f1;
        } else if constexpr (PK) {
            s_ws[wr * LDS + 2 * r0]     = f0;
            s_ws[wr * LDS + 2 * r0 + 1] = mn;
        } else {
            s_ws[wr * LDS + r0]         = f0;
        }
    };

    const int a_row_base = (i0 + ((lane >> 3) & 1) * 8 + l7) * LD;
    const int b_row_base = (8 * jp + l7) * LD;
    const int a_c_base   = lane >> 4;
    const int b_c2_base  = (lane >> 3) & 1;

    const auto scales = [&](int kb_loc, int j0, float& x0, float& x1, float& s0, float& s1) {
        const float* const p = s_xq + kb_loc * XSTR + (j0 / 2 + tg) * XQ;
        if constexpr (HAS_MIN) {
            const float4 v = *(const float4*) p;
            x0 = v.x; x1 = v.y; s0 = v.z; s1 = v.w;
        } else {
            const float2 v = *(const float2*) p;
            x0 = v.x; x1 = v.y; s0 = s1 = 0.0f;
        }
    };

    const auto multiply = [&]() {
        if constexpr (TWO) {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t A[NA][4];
                float w0[2][NA], w1[2][NA];
                const int c_off = ((2 * kb + a_c_base) ^ l7) << 2;
#pragma unroll
                for (int a = 0; a < NA; ++a) {
                    i8m_ldsm4(A[a], s_w + a_row_base + 16 * a * LD + c_off);
                    w0[0][a] = sa[16 * a * LDS + 2 * kb];
                    w0[1][a] = sa[16 * a * LDS + 2 * kb + 1];
                    w1[0][a] = sa[(16 * a + 8) * LDS + 2 * kb];
                    w1[1][a] = sa[(16 * a + 8) * LDS + 2 * kb + 1];
                }
                const int bc_off = ((2 * kb + b_c2_base) ^ l7) << 2;
#pragma unroll
                for (int n = 0; n < NJW; ++n) {
                    const int j0 = 8 * (CG * n + jp);
                    if (j0 >= ntok) break;
                    uint32_t B[2];
                    i8m_ldsm2(B, s_x + b_row_base + 8 * CG * n * LD + bc_off);
                    float xa, xb, s0, s1;
                    scales(kb, j0, xa, xb, s0, s1);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#pragma unroll
                        for (int a = 0; a < NA; ++a) {
                            int c[4] = {0, 0, 0, 0};
                            i8m_mma16(c, A[a][2 * h], A[a][2 * h + 1], B[h]);
                            acc[a][n][0] = fmaf((float) c[0], w0[h][a] * xa, acc[a][n][0]);
                            acc[a][n][1] = fmaf((float) c[1], w0[h][a] * xb, acc[a][n][1]);
                            acc[a][n][2] = fmaf((float) c[2], w1[h][a] * xa, acc[a][n][2]);
                            acc[a][n][3] = fmaf((float) c[3], w1[h][a] * xb, acc[a][n][3]);
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t A[NA][4];
                float w0[NA], w1[NA], m0[NA], m1[NA];
                const int c_off = ((2 * kb + a_c_base) ^ l7) << 2;
#pragma unroll
                for (int a = 0; a < NA; ++a) {
                    i8m_ldsm4(A[a], s_w + a_row_base + 16 * a * LD + c_off);
                    if constexpr (PK) {
                        const float2 v0 = *(const float2*) (sa + 16 * a * LDS + 2 * kb);
                        const float2 v1 = *(const float2*) (sa + (16 * a + 8) * LDS + 2 * kb);
                        w0[a] = v0.x; m0[a] = v0.y;
                        w1[a] = v1.x; m1[a] = v1.y;
                    } else {
                        w0[a] = sa[16 * a * LDS + kb];
                        w1[a] = sa[(16 * a + 8) * LDS + kb];
                        m0[a] = m1[a] = 0.0f;
                    }
                }
                const int bc_off = ((2 * kb + b_c2_base) ^ l7) << 2;
#pragma unroll
                for (int n = 0; n < NJW; ++n) {
                    const int j0 = 8 * (CG * n + jp);
                    if (j0 >= ntok) break;
                    uint32_t B[2];
                    i8m_ldsm2(B, s_x + b_row_base + 8 * CG * n * LD + bc_off);
                    float x0, x1, s0, s1;
                    scales(kb, j0, x0, x1, s0, s1);
#pragma unroll
                    for (int a = 0; a < NA; ++a) {
                        int c[4] = {0, 0, 0, 0};
                        i8m_mma32(c, A[a][0], A[a][1], A[a][2], A[a][3], B[0], B[1]);
                        acc[a][n][0] = fmaf((float) c[0], w0[a] * x0, acc[a][n][0]);
                        acc[a][n][1] = fmaf((float) c[1], w0[a] * x1, acc[a][n][1]);
                        acc[a][n][2] = fmaf((float) c[2], w1[a] * x0, acc[a][n][2]);
                        acc[a][n][3] = fmaf((float) c[3], w1[a] * x1, acc[a][n][3]);
                        if constexpr (HAS_MIN) {
                            acc[a][n][0] = fmaf(m0[a], s0, acc[a][n][0]);
                            acc[a][n][1] = fmaf(m0[a], s1, acc[a][n][1]);
                            acc[a][n][2] = fmaf(m1[a], s0, acc[a][n][2]);
                            acc[a][n][3] = fmaf(m1[a], s1, acc[a][n][3]);
                        }
                    }
                }
            }
        }
    };

    const int hstages = K >> 7;
    if (from) __syncthreads();
    fetch(0);
    for (int hs = 0; hs < hstages; ++hs) {
        if (hs > 0 || ((SM::GW > 0 || i8_sign_type(T)) && !from)) __syncthreads();
        put(hs);
        __syncthreads();
        if (hs + 1 < hstages) fetch(hs + 1);
        multiply();
    }

    if constexpr (OUT_F16) {
        __half* const Yh = reinterpret_cast<__half*>(Y);
        if (n0 + WR <= n_out && (ldy & 7) == 0 && ((((uintptr_t) Yh) & 15u) == 0u)) {
            static_assert(SM::bytes >= (size_t) MT * 72u * sizeof(__half) + (size_t) MT * sizeof(int),
                          "SMEM too small for coalesced FP16 epilogue");
            __syncthreads();
            __half* const s_out = reinterpret_cast<__half*>(smem);
            int* const    s_ids = reinterpret_cast<int*>(s_out + (size_t) MT * 72u);
            if (tid < MT) {
                s_ids[tid] = (tid < ntok) ? (ids ? ids[c0 + tid] : c0 + tid) : -1;
            }
#pragma unroll
            for (int n = 0; n < NJW; ++n) {
                const int j0 = 8 * (CG * n + jp);
                if (j0 >= ntok) break;
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const int col = j0 + 2 * tg + l;
                    if (col < ntok) {
                        __half* const row_s = s_out + col * 72;
#pragma unroll
                        for (int a = 0; a < NA; ++a) {
                            const int ia_l = i0 + 16 * a + g;
                            row_s[ia_l]     = __float2half_rn(acc[a][n][l]);
                            row_s[ia_l + 8] = __float2half_rn(acc[a][n][2 + l]);
                        }
                    }
                }
            }
            __syncthreads();
            const int c8 = tid & 7;
            const int r_base = tid >> 3;
            const size_t col_off = (size_t) n0 + (size_t) (c8 << 3);
#pragma unroll
            for (int r = r_base; r < MT; r += 32) {
                if (r < ntok) {
                    const int id = s_ids[r];
                    if (id >= 0) {
                        const uint4 v = *reinterpret_cast<const uint4*>(s_out + r * 72 + (c8 << 3));
                        uint4* const dst = reinterpret_cast<uint4*>(Yh + (size_t) id * (size_t) ldy + col_off);
                        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                                     :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
                    }
                }
            }
        } else {
#pragma unroll
            for (int n = 0; n < NJW; ++n) {
                const int j0 = 8 * (CG * n + jp);
                if (j0 >= ntok) break;
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const int col = j0 + 2 * tg + l;
                    const int id = (col < ntok) ? (ids ? ids[c0 + col] : c0 + col) : -1;
                    if (id < 0) continue;
                    __half* out = Yh + (size_t) id * (size_t) ldy;
#pragma unroll
                    for (int a = 0; a < NA; ++a) {
                        const int ia = n0 + i0 + 16 * a + g;
                        if (ia < n_out) out[ia] = __float2half_rn(acc[a][n][l]);
                        if (ia + 8 < n_out) out[ia + 8] = __float2half_rn(acc[a][n][2 + l]);
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int n = 0; n < NJW; ++n) {
            const int j0 = 8 * (CG * n + jp);
            if (j0 >= ntok) break;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int col = j0 + 2 * tg + l;
                const int id = (col < ntok) ? (ids ? ids[c0 + col] : c0 + col) : -1;
                if (id < 0) continue;
                float* out = Y + (size_t) id * (size_t) ldy;
#pragma unroll
                for (int a = 0; a < NA; ++a) {
                    const int ia = n0 + i0 + 16 * a + g;
                    if (ia < n_out) out[ia] = acc[a][n][l];
                    if (ia + 8 < n_out) out[ia + 8] = acc[a][n][2 + l];
                }
            }
        }
    }
#endif
}

template <int T, int NJ, int SOA_MODE, bool SMEM_BIG_GRID = false, bool OUT_F16 = false>
bool i8m_k128_launch(int dev, dim3 grid, cudaStream_t s, const uint8_t* W, size_t mat_bytes, size_t row_bytes,
                     int n_out, int K, const uint8_t* X, const float* XD, const float* XS, const int32_t* bounds,
                     int ch, const int32_t* ids, const int32_t* from, const long long* at, float* Y, long long ldy,
                     const uint32_t* tasks = nullptr) {
    constexpr size_t bytes = I8mSmem128<T, NJ, SMEM_BIG_GRID>::bytes;
    static bool attr[64];
    if (!attr[dev]) {
        (void) cudaFuncSetAttribute(i8m_k128_kernel<T, NJ, SOA_MODE, SMEM_BIG_GRID, OUT_F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes);
        (void) cudaFuncSetAttribute(i8m_k128_kernel<T, NJ, SOA_MODE, SMEM_BIG_GRID, OUT_F16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        attr[dev] = true;
    }
    i8m_k128_kernel<T, NJ, SOA_MODE, SMEM_BIG_GRID, OUT_F16><<<grid, 256, bytes, s>>>(W, mat_bytes, row_bytes, n_out, K, X, XD, XS, bounds, ch,
                                                                                      ids, from, at, Y, ldy, tasks);
    return cudaGetLastError() == cudaSuccess;
}

uint32_t* i8m_task_buf(int dev, size_t need_u32, cudaStream_t s) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return nullptr;
    static std::mutex mu;
    static uint32_t* ptrs[64] = {};
    static size_t caps[64] = {};
    std::lock_guard<std::mutex> lock(mu);
    if (caps[dev] < need_u32) {
        size_t alloc_u32 = need_u32 < 16384 ? 16384 : need_u32;
        uint32_t* np = nullptr;
        if (cudaMalloc(&np, alloc_u32 * sizeof(uint32_t)) != cudaSuccess) return nullptr;
        if (ptrs[dev]) cudaFree(ptrs[dev]);
        ptrs[dev] = np;
        caps[dev] = alloc_u32;
    }
    return ptrs[dev];
}
#endif

template <int T, int NJ, int WR, bool RAW, bool SM75_COMPACT = false, int SOA_MODE = 0>
bool i8m_launch(int dev, dim3 grid, cudaStream_t s, const uint8_t* W, size_t mat_bytes, size_t row_bytes, int n_out, int K,
                const uint8_t* X, const float* XD, const float* XS, const int32_t* bounds, int ch, const int32_t* ids,
                const int32_t* from, const long long* at, float* Y, long long ldy, const uint32_t* tasks = nullptr) {
    constexpr size_t bytes = I8mSmem<T, NJ, WR, RAW, SM75_COMPACT>::bytes;
    static bool attr[64];   // the attribute belongs to a card (see gemm_iq_f16_grouped)
    if (!attr[dev]) {
        (void) cudaFuncSetAttribute(i8m_kernel<T, NJ, WR, RAW, SM75_COMPACT, SOA_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes);
#if !defined(__HIPCC__)
        if constexpr (bytes <= 32768) {
            (void) cudaFuncSetAttribute(i8m_kernel<T, NJ, WR, RAW, SM75_COMPACT, SOA_MODE>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
#endif
        attr[dev] = true;
    }
    i8m_kernel<T, NJ, WR, RAW, SM75_COMPACT, SOA_MODE><<<grid, i8m_threads(T, NJ, WR, SM75_COMPACT), bytes, s>>>(W, mat_bytes, row_bytes, n_out, K, X, XD, XS, bounds, ch,
                                                                       ids, from, at, Y, ldy, tasks);
    return cudaGetLastError() == cudaSuccess;
}

// 64 weight rows a block: 128 measured slower on an RTX PRO 6000 (a dense Q8_0 [2048 -> 8192] times 2,048 rows 0.61 ms
// against 0.46, the experts no faster), so only 64 is built
#if defined(__HIPCC__)
#define STRATA_I8M_TILES(X) X(1, 64) X(2, 64) X(4, 64) X(8, 64)   // (HIP: i8m_rows())
#else
#define STRATA_I8M_TILES(X) X(1, 64) X(2, 64) X(4, 64) X(8, 64) X(8, 128)
#endif

template <int T>
size_t i8m_tile_bytes(int nj, int wr, bool raw) {
#define STRATA_I8M_SIZE(NJ_, WR_) \
    if (nj == NJ_ && wr == WR_) return raw ? I8mSmem<T, NJ_, WR_, true>::bytes : I8mSmem<T, NJ_, WR_>::bytes;
    STRATA_I8M_TILES(STRATA_I8M_SIZE)
#undef STRATA_I8M_SIZE
    return (size_t) -1;
}

// the tile as wide in activation rows as the launch's rows need, of what the card has the shared memory for
template <int T, int SOA_MODE = 0>
bool i8m_launch_type(const I8mCard& card, int dev, cudaStream_t s, const uint8_t* W, size_t mat_bytes, size_t row_bytes, int n_out, int K,
                     const uint8_t* X, const float* XD, const float* XS, const int32_t* bounds, int n_mats, int max_rows,
                     const int32_t* ids, const int32_t* from, const long long* at, float* Y, long long ldy,
                     int64_t total_rows = 0, bool out_f16 = false) {
    int nj = max_rows <= 16 ? 1 : max_rows <= 32 ? 2 : max_rows <= 64 ? 4 : 8;
    const int wr = (SOA_MODE == 0 && i8m_rows(T, nj) == 128 && n_out >= 128 && i8m_tile_bytes<T>(8, 128, false) <= card.shared) ? 128 : 64;
    // The raw stage: whole stages, no piece before the matrices' start, rows of whole pieces for a type read so; and as
    // many blocks a multiprocessor as without it (its shared memory took Qwen3.6's experts, 64 rows of activations, from
    // two blocks to one: 6% slower).  (The blocks a multiprocessor by shared memory, 1 KB of it the system's a block.)
    static const bool raw_on = [] { const char* v = std::getenv("STRATA_I8M_RAW"); return v == nullptr || v[0] != '0'; }();
    static const bool pf_sm75_compact = [] {
        const char* v = std::getenv("STRATA_PF_SM75_COMPACT");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
#if !defined(__HIPCC__)
    const int m2a = (card.arch == 750) ? i8m_m2a_mask() : 0;
    const int m12 = (card.arch == 750) ? i8m_m12_opt_mask() : 0;
    const int k128 = (card.arch == 750 && (K % 256) == 0 && wr == 64) ? i8m_k128_mask() : 0;
    /* SHALE_V082_Q6K_Q80_SOA_MOE_V3: unlock full-speed 2-CTA/SM kK128Moe8 INT8 TC prefill for Q6_K (14) & Q8_0 (8) */
    constexpr bool kK128Moe8_Promote = (SOA_MODE == 1 || SOA_MODE == 2) && (T == 8 || T == 11 || T == 12 || T == 13 || T == 14 || T == 16 || T == 18 || T == 21 || T == 23);
    if ((out_f16 || (kK128Moe8_Promote && (k128 & 32))) && nj == 1) nj = 2;
    if ((k128 != 0 || out_f16) && card.arch == 750 && (K % 256) == 0 && wr == 64 && (nj == 8 || nj == 4 || nj == 2)) {
        auto launch_k128_with_tasks = [&](auto nj_tag, auto bg_tag, auto f16_tag) -> bool {
            constexpr int KNJ = decltype(nj_tag)::value;
            constexpr bool KBG = decltype(bg_tag)::value;
            constexpr bool KF16 = decltype(f16_tag)::value;
            constexpr int KMT = 16 * KNJ;
            const long long kch = (max_rows + KMT - 1) / KMT;
            long long kgy = (long long) n_mats * kch;
            const uint32_t* ktasks = nullptr;
            if ((m2a & 4) && n_mats > 1 && kch > 1 && total_rows > 0 && n_mats <= 16384 && kch <= 16383) {
                const long long upper_tiles = (from != nullptr && (m12 & 2)) ? kgy : ((total_rows / KMT) + n_mats);
                const bool want_tasks = (upper_tiles < kgy) || (from != nullptr && (m12 & 2));
                if (want_tasks && upper_tiles <= 65535) {
                    uint32_t* d_tasks = i8m_task_buf(dev, (size_t) (upper_tiles + 1), s);
                    if (d_tasks != nullptr) {
                        i8m_build_tasks_kernel<<<1, 256, 0, s>>>(bounds, n_mats, KMT, d_tasks, (int) upper_tiles);
                        ktasks = d_tasks;
                        kgy = upper_tiles;
                    }
                }
            }
            if (kgy > 65535) return false;
            const dim3 kgrid((unsigned) ((n_out + 63) / 64), (unsigned) kgy);
            return i8m_k128_launch<T, KNJ, SOA_MODE, KBG, KF16>(dev, kgrid, s, W, mat_bytes, row_bytes, n_out, K, X, XD, XS,
                                                                bounds, (int) kch, ids, from, at, Y, ldy, ktasks);
        };
        auto launch_moe_k128 = [&](auto nj_tag, auto bg_tag) -> bool {
            return out_f16 ? launch_k128_with_tasks(nj_tag, bg_tag, std::true_type{})
                           : launch_k128_with_tasks(nj_tag, bg_tag, std::false_type{});
        };
        constexpr bool kK128DenseK = (SOA_MODE == 3 || SOA_MODE == 0) && (T == 12 || T == 13 || T == 14 || T == 23);
        constexpr bool kK128MoeK   = (SOA_MODE == 0) && (T == 11 || T == 12 || T == 13);
        constexpr bool kK128Q8     = (SOA_MODE == 4 || SOA_MODE == 0) && T == 8;
        constexpr bool kK128Moe8   = (SOA_MODE == 1 || SOA_MODE == 2) && (T == 8 || T == 11 || T == 12 || T == 13 || T == 14 || T == 16 || T == 18 || T == 21 || T == 23);
        constexpr bool kK128MoeGG  = (SOA_MODE == 1 || SOA_MODE == 2) && (T == 17 || T == 22);
        constexpr bool kK128Iq1m   = (SOA_MODE == 0) && (T == 29);
        if constexpr (kK128MoeK) {
            if (out_f16 || (k128 & 64)) {
                if (nj == 8 && launch_moe_k128(std::integral_constant<int, 8>{}, std::false_type{})) return true;
                if (nj == 4 && (out_f16 || (m12 & 1)) && launch_moe_k128(std::integral_constant<int, 4>{}, std::false_type{})) return true;
                if (nj == 2 && launch_moe_k128(std::integral_constant<int, 2>{}, std::false_type{})) return true;
            }
            if constexpr (T == 12 || T == 13) {
                if (!out_f16 && nj == 8 && (k128 & 1) && launch_k128_with_tasks(std::integral_constant<int, 8>{}, std::false_type{}, std::false_type{})) return true;
            }
        } else if constexpr (kK128DenseK) {
            if (!out_f16 && nj == 8 && (k128 & 1) && launch_k128_with_tasks(std::integral_constant<int, 8>{}, std::false_type{}, std::false_type{})) return true;
        } else if constexpr (kK128Q8) {
            if (!out_f16 && nj == 8 && (k128 & 8) && n_mats == 1 && n_out <= 512 && max_rows >= 256) {
                if (launch_k128_with_tasks(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{})) return true;
            }
            if (!out_f16 && nj == 8 && (k128 & 2) && launch_k128_with_tasks(std::integral_constant<int, 8>{}, std::false_type{}, std::false_type{})) return true;
        } else if constexpr (kK128Moe8) {
            if (nj == 8 && (out_f16 || (k128 & 4)) && launch_moe_k128(std::integral_constant<int, 8>{}, std::false_type{})) return true;
            if (nj == 4 && (out_f16 || ((m12 & 1) && (k128 & 4))) && launch_moe_k128(std::integral_constant<int, 4>{}, std::false_type{})) return true;
            if (nj == 2 && (out_f16 || (k128 & 32)) && launch_moe_k128(std::integral_constant<int, 2>{}, std::false_type{})) return true;
        } else if constexpr (kK128MoeGG) {
            if (nj == 8 && (out_f16 || (k128 & 16)) && launch_moe_k128(std::integral_constant<int, 8>{}, std::false_type{})) return true;
            if (nj == 4 && (out_f16 || ((m12 & 1) && (k128 & 16)))) {
                if ((m12 & 4) ? launch_moe_k128(std::integral_constant<int, 4>{}, std::true_type{})
                              : launch_moe_k128(std::integral_constant<int, 4>{}, std::false_type{})) return true;
            }
            if (nj == 2 && (out_f16 || (k128 & 32))) {
                if (((m12 & 4) && T == 17) ? launch_moe_k128(std::integral_constant<int, 2>{}, std::true_type{})
                                           : launch_moe_k128(std::integral_constant<int, 2>{}, std::false_type{})) return true;
            }
        } else if constexpr (kK128Iq1m) {
            if (out_f16 || (m12 & 8)) {
                if (nj == 8 && launch_moe_k128(std::integral_constant<int, 8>{}, std::false_type{})) return true;
                if (nj == 4 && (out_f16 || (m12 & 1))) {
                    if ((m12 & 4) ? launch_moe_k128(std::integral_constant<int, 4>{}, std::true_type{})
                                  : launch_moe_k128(std::integral_constant<int, 4>{}, std::false_type{})) return true;
                }
                if (nj == 2 && launch_moe_k128(std::integral_constant<int, 2>{}, std::false_type{})) return true;
            }
        }
    }
    if (out_f16) return false;
    // Shale v0.4 M2-A (bit 0): Break Turing sm_75 small-N wave-tail stalls (e.g., Q8_0 grid=(5,16)=80 CTAs leaving
    // 56/68 SMs idle on wave 2). Switching to NJ=2 (MT=32, <=32 KiB SMEM) unlocks 2 CTAs/SM & 4x gridY while small
    // weight matrices (n_out <= 512) stay 100% resident in L2.
    if ((m2a & 1) && n_mats == 1 && nj == 8 && wr == 64 && max_rows >= 256) {
        const long long gx = (n_out + 63) / 64;
        const long long ch8 = (max_rows + 127) / 128;
        if (gx <= 8 && (gx * ch8) <= 128 && i8m_tile_bytes<T>(2, 64, false) <= 32768) {
            nj = 2;
        }
    }
#endif
    // Shale v0.2 Turing sm_75 compact SMEM unlock (default ON; set STRATA_PF_SM75_COMPACT=0 to disable):
    // drops T=12 (Q4_K) / T=13 (Q5_K) NJ=8 from 66,176 B -> 64,640 B (<= 65,536 B) with 512 threads & NA=1 (STACK==0).
    constexpr bool kCanCompact = (T == 12 || T == 13);
    if constexpr (kCanCompact) {
        if (pf_sm75_compact && card.arch == 750 && nj == 8 && wr == 64 &&
            I8mSmem<T, 8, 64, false, true>::bytes <= card.shared) {
            const long long ch = (max_rows + 127) / 128, gy = (long long) n_mats * ch;
            if (gy <= 65535) {
                const dim3 grid((unsigned) ((n_out + 63) / 64), (unsigned) gy);
                return i8m_launch<T, 8, 64, false, true, SOA_MODE>(dev, grid, s, W, mat_bytes, row_bytes, n_out, K, X, XD, XS,
                                                         bounds, (int) ch, ids, from, at, Y, ldy);
            }
        }
    }
    const auto per_sm = [&](size_t b) { return card.shared_sm / (b + 1024); };
    // (Turing has no cp.async to copy it with, nor has HIP)
#if defined(__HIPCC__)
    constexpr bool kRaw = false;
#else
    constexpr bool kRaw = (SOA_MODE == 0) && i8m_raw_type(T);
#endif
    const bool raw = (SOA_MODE == 0) && kRaw && raw_on && card.arch >= 800 && i8m_raw_type(T) && K % 256 == 0 && (uintptr_t) W % 16 == 0 &&
                     (i8m_raw_bytes(T) % 16 != 0 || (row_bytes % 16 == 0 && mat_bytes % 16 == 0)) &&
                     i8m_tile_bytes<T>(nj, wr, true) <= card.shared &&
                     per_sm(i8m_tile_bytes<T>(nj, wr, true)) >= per_sm(i8m_tile_bytes<T>(nj, wr, false));
    while (nj > 1 && i8m_tile_bytes<T>(nj, wr, raw) > card.shared) nj /= 2;
    if (i8m_tile_bytes<T>(nj, wr, raw) > card.shared) return false;
    const int mt = 16 * nj;
    const long long ch = (max_rows + mt - 1) / mt;
    long long gy = (long long) n_mats * ch;
    const uint32_t* tasks = nullptr;
#if !defined(__HIPCC__)
    // Shale v0.4 M2-A (bit 2): Compact active-tile task table for grouped MoE prefill.
    // Mathematical upper bound on active tiles: floor(total_rows / mt) + n_mats (zero host sync!).
    if ((m2a & 4) && n_mats > 1 && ch > 1 && total_rows > 0 && n_mats <= 16384 && ch <= 16383) {
        const long long upper_tiles = (total_rows / mt) + n_mats;
        if (upper_tiles < gy && upper_tiles <= 65535) {
            uint32_t* d_tasks = i8m_task_buf(dev, (size_t) (upper_tiles + 1), s);
            if (d_tasks != nullptr) {
                i8m_build_tasks_kernel<<<1, 256, 0, s>>>(bounds, n_mats, mt, d_tasks, (int) upper_tiles);
                tasks = d_tasks;
                gy = upper_tiles;
            }
        }
    }
#endif
    // More blocks than the grid's y side holds (65,535): the matrices in runs of launches.  A row's product does not
    // depend on its launch, and the bounds are rows of the whole xq, so each run takes its matrices' bounds and places.
    if (gy > 65535) {
        const int per = (int) (65535 / ch);
        for (int m0 = 0; m0 < n_mats; m0 += per)
            if (!i8m_launch_type<T, SOA_MODE>(card, dev, s, at ? W : W + (size_t) m0 * mat_bytes, mat_bytes, row_bytes, n_out, K, X, XD, XS,
                                    bounds + m0, n_mats - m0 < per ? n_mats - m0 : per, max_rows, ids, from, at ? at + m0 : nullptr, Y, ldy, total_rows))
                return false;
        return true;
    }
    const dim3 grid((unsigned) ((n_out + wr - 1) / wr), (unsigned) gy);
#if !defined(__HIPCC__)
    // Shale v0.4 M2-A (bit 1): Slim NJ=2 SMEM to <= 32,768 B on Turing sm_75 to double occupancy (1 -> 2 CTAs/SM).
    constexpr bool kCanCompactNj2 = (T == 12 || T == 13 || T == 16 || T == 17 || T == 21 || T == 22);
    if constexpr (kCanCompactNj2) {
        if ((m2a & 2) && nj == 2 && wr == 64 && !raw && I8mSmem<T, 2, 64, false, true>::bytes <= 32768) {
            return i8m_launch<T, 2, 64, false, true, SOA_MODE>(dev, grid, s, W, mat_bytes, row_bytes, n_out, K, X, XD, XS,
                                                               bounds, (int) ch, ids, from, at, Y, ldy, tasks);
        }
    }
#endif
#define STRATA_I8M_GO(NJ_, WR_) \
    if constexpr (SOA_MODE == 0 || WR_ == 64) { \
        if (nj == NJ_ && wr == WR_) \
            return raw ? i8m_launch<T, NJ_, WR_, kRaw, false, SOA_MODE>(dev, grid, s, W, mat_bytes, row_bytes, n_out, K, X, XD, XS, \
                                                                         bounds, (int) ch, ids, from, at, Y, ldy, tasks) \
                       : i8m_launch<T, NJ_, WR_, false, false, SOA_MODE>(dev, grid, s, W, mat_bytes, row_bytes, n_out, K, X, XD, XS, bounds, (int) ch, \
                                                        ids, from, at, Y, ldy, tasks); \
    }
    STRATA_I8M_TILES(STRATA_I8M_GO)
#undef STRATA_I8M_GO
    return false;
}
