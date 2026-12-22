// include/strata/kernels/iq3_soa_moe.hpp - Shale v0.3 Architecture 1+2:
// Tile-Local Slice-First True SoA (0 B padding) for IQ3_S (21) & IQ3_XXS (18)
// + S=8 LPT Slice-Fused Persistent MoE Megakernel (FP32 / 100% bit-deterministic DET_INT32)
// + SoA Unfused MmvqIds / MmvqSlots fallbacks.
#pragma once

#include "strata/kernels/native_mmvq.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// Runtime switches (all default ON; set STRATA_IQ3_SOA=0 for 100% C15 AoS 0-ULP fallback):
//   STRATA_IQ3_SOA=1        : GPU streaming Tile-Local SoA repack for IQ3_S & IQ3_XXS MoE weights
//   STRATA_IQ2_SOA=1        : GPU streaming Tile-Local SoA repack for IQ2_XXS/XS/S MoE weights
//   STRATA_KQ_SOA=1         : Shale v0.7 GPU streaming Tile-Local SoA repack for Q3_K (11), Q4_K (12) & Q5_K (13) MoE weights
//   STRATA_MOE_PERSISTENT=1 : S=8 LPT Slice-Fused Persistent MoE megakernel (0 -> SoA Unfused)
//   STRATA_MOE_DET=1        : Fixed-point int32 atomicAdd deterministic reduction (0 -> FP32 atomicAdd)
bool iq3_soa_enabled();
bool iq2_soa_enabled();
bool kq_soa_enabled();
bool moe_persistent_enabled();
bool moe_det_enabled();

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_SOA_HD __host__ __device__
#else
#define STRATA_SOA_HD
#endif

STRATA_SOA_HD inline constexpr bool iq3_soa_type_supported(int ty) { return ty == 21 || ty == 18; }
STRATA_SOA_HD inline constexpr bool iq2_soa_type_supported(int ty) { return ty == 16 || ty == 17 || ty == 22; }
/* SHALE_V082_Q6K_Q80_SOA_MOE_V3: Q6_K (14) + Q8_0 (8) 0-pad 0-spill persistent SoA MoE */
/* SHALE_V082_IQ4XS_SOA_MOE_V1: IQ4_XS (23) 0-pad 0-spill persistent SoA MoE */
STRATA_SOA_HD inline constexpr bool kq_soa_type_supported(int ty)  { return ty == 8 || ty == 11 || ty == 12 || ty == 13 || ty == 14 || ty == 23; }
inline bool moe_soa_type_supported(int ty) {
    return (iq3_soa_enabled() && iq3_soa_type_supported(ty)) ||
           (iq2_soa_enabled() && iq2_soa_type_supported(ty)) ||
           (kq_soa_enabled()  && kq_soa_type_supported(ty));
}
STRATA_SOA_HD inline constexpr bool moe_soa_type_any(int ty) {
    return ty == 21 || ty == 18 || ty == 16 || ty == 17 || ty == 22 || ty == 8 || ty == 11 || ty == 12 || ty == 13 || ty == 14 || ty == 23;
}
// SHALE_V08_TP2_PHASE2A
STRATA_SOA_HD inline constexpr bool iq3_soa_dims_supported(int n_embd, int n_ff) { return n_embd == 2048 && (n_ff == 512 || n_ff == 256); }

// Exact fixed-point scale for 100% bit-deterministic DET_INT32 MoE reduction:
// 2^20 gives +/- 2048 dynamic range and 9.5e-7 precision (rel_rms ~ 1.0e-7 vs CPU FP64 ref).
constexpr float kMoeDetFixScale = 1048576.0f;
constexpr float kMoeDetInvScale = 1.0f / 1048576.0f;

// Extended RouteIdsGroups layout (840 B <= kMmvqIdsGroupBytes = 1024 B):
// Prefix fields [count, expert, n, slot] are 100% binary-compatible with iq_kernels.cu::IdsGroups!
// work_ctr sits at offset 836 for zero-alloc persistent dynamic work-stealing.
struct MoeLptGroups {
    int32_t count;
    int32_t expert[64];
    uint8_t n[64];
    uint8_t slot[64][8];
    int32_t work_ctr;
};
static_assert(sizeof(MoeLptGroups) <= kMmvqIdsGroupBytes, "MoeLptGroups must fit kMmvqIdsGroupBytes");

// SHALE_V08_TP2_PHASE4B_W16: 128-slot unified LPT group table for W=9..16 (1,160 B <= 2,048 B)
struct MoeLptGroups128 {
    int32_t count;
    int32_t expert[128];
    uint8_t n[128];
    uint8_t slot[128][4];
    int32_t work_ctr;
};
static_assert(sizeof(MoeLptGroups128) <= kMmvqIdsGroupBytes, "MoeLptGroups128 must fit kMmvqIdsGroupBytes");

// ============================================================================
// Tile-Local Slice-First True SoA Layouts (EXACTLY 0 B PADDING, 16 B aligned!)
// For Qwen4-35B-A3B MoE geometry: n_embd = 2048 (8 superblocks), n_ff = 512 (2 superblocks), S = 8 slices.
// ============================================================================

// IQ3_S (type 21, 110 B / 256 weights):
//   Gate+Up per expert = 64 x GateUpSoaTile16_IQ3S (8 slices x [4 Gate tiles, 4 Up tiles]) = 901,120 B
//   Down    per expert = 256 x DownSlice8Tile64_IQ3S (8 slices x 32 tiles of 64 rows) + uint16_t d[2 * 2048] = 450,560 B
struct alignas(16) GateUpSoaTile16_IQ3S {
    uint32_t qs[16 * 32 * 4];     // 8,192 B (16 rows x 32 lanes x uint4)
    uint32_t signs[16 * 32 * 2];  // 4,096 B (16 rows x 32 lanes x uint2)
    uint16_t qh[16 * 32];         // 1,024 B (16 rows x 32 lanes x uint16)
    uint8_t  scales[16 * 32];     //   512 B (16 rows x 32 lanes x uint8)
    uint16_t d[16 * 8];           //   256 B (16 rows x 8 superblocks x fp16)
};
static_assert(sizeof(GateUpSoaTile16_IQ3S) == 16 * 8 * 110, "IQ3_S GateUp tile must have 0 B padding");

struct alignas(16) DownSlice8Tile64_IQ3S {
    uint32_t qs[64 * 4];          // 1,024 B (64 rows x uint4 = 2 subblocks of 32 weights)
    uint32_t signs[64 * 2];       //   512 B (64 rows x uint2)
    uint16_t qh[64];              //   128 B (64 rows x uint16)
    uint8_t  scales[64];          //    64 B (64 rows x uint8)
};
static_assert(sizeof(DownSlice8Tile64_IQ3S) == 1728, "IQ3_S Down tile must be 1728 B");
static_assert(8 * 32 * sizeof(DownSlice8Tile64_IQ3S) + 2 * 2048 * 2 == 2048 * 2 * 110,
              "IQ3_S Down expert must have 0 B padding");

// IQ3_XXS (type 18, 98 B / 256 weights):
//   Gate+Up per expert = 64 x GateUpSoaTile16_IQ3XXS (8 slices x [4 Gate tiles, 4 Up tiles]) = 802,816 B
//   Down    per expert = 256 x DownSlice8Tile64_IQ3XXS + uint16_t d[2 * 2048] = 401,408 B
struct alignas(16) GateUpSoaTile16_IQ3XXS {
    uint32_t qs[16 * 32 * 4];     // 8,192 B (16 rows x 32 lanes x uint4)
    uint32_t ss[16 * 32 * 2];     // 4,096 B (16 rows x 32 lanes x uint2: 2 subblocks' packed signs+4b scale)
    uint16_t d[16 * 8];           //   256 B (16 rows x 8 superblocks x fp16)
};
static_assert(sizeof(GateUpSoaTile16_IQ3XXS) == 16 * 8 * 98, "IQ3_XXS GateUp tile must have 0 B padding");

struct alignas(16) DownSlice8Tile64_IQ3XXS {
    uint32_t qs[64 * 4];          // 1,024 B (64 rows x uint4)
    uint32_t ss[64 * 2];          //   512 B (64 rows x uint2)
};
static_assert(sizeof(DownSlice8Tile64_IQ3XXS) == 1536, "IQ3_XXS Down tile must be 1536 B");
static_assert(8 * 32 * sizeof(DownSlice8Tile64_IQ3XXS) + 2 * 2048 * 2 == 2048 * 2 * 98,
              "IQ3_XXS Down expert must have 0 B padding");

// IQ2_XXS (type 16, 66 B / 256 weights):
//   Gate+Up per expert = 64 x GateUpSoaTile16_IQ2XXS = 540,672 B
//   Down    per expert = 256 x DownSlice8Tile64_IQ2XXS + uint16_t d[2 * 2048] = 270,336 B
struct alignas(16) GateUpSoaTile16_IQ2XXS {
    uint32_t qs[16 * 32 * 4];     // 8,192 B (16 rows x 32 lanes x uint4: {idx4_0, aux32_0, idx4_1, aux32_1})
    uint16_t d[16 * 8];           //   256 B (16 rows x 8 superblocks x fp16)
};
static_assert(sizeof(GateUpSoaTile16_IQ2XXS) == 16 * 8 * 66, "IQ2_XXS GateUp tile must have 0 B padding");

struct alignas(16) DownSlice8Tile64_IQ2XXS {
    uint32_t qs[64 * 4];          // 1,024 B (64 rows x uint4: {idx4_0, aux32_0, idx4_1, aux32_1})
};
static_assert(sizeof(DownSlice8Tile64_IQ2XXS) == 1024, "IQ2_XXS Down tile must be 1024 B");
static_assert(8 * 32 * sizeof(DownSlice8Tile64_IQ2XXS) + 2 * 2048 * 2 == 2048 * 2 * 66,
              "IQ2_XXS Down expert must have 0 B padding");

// IQ2_XS (type 17, 74 B / 256 weights):
//   Gate+Up per expert = 64 x GateUpSoaTile16_IQ2XS = 606,208 B
//   Down    per expert = 256 x DownSlice8Tile64_IQ2XS + uint16_t d[2 * 2048] = 303,104 B
struct alignas(16) GateUpSoaTile16_IQ2XS {
    uint32_t qs[16 * 32 * 4];     // 8,192 B (16 rows x 32 lanes x uint4: 8 x uint16 {9b grid | 7b sign})
    uint16_t scales[16 * 32];     // 1,024 B (16 rows x 32 lanes x uint16: sc_even | (sc_odd << 8))
    uint16_t d[16 * 8];           //   256 B (16 rows x 8 superblocks x fp16)
};
static_assert(sizeof(GateUpSoaTile16_IQ2XS) == 16 * 8 * 74, "IQ2_XS GateUp tile must have 0 B padding");

struct alignas(16) DownSlice8Tile64_IQ2XS {
    uint32_t qs[64 * 4];          // 1,024 B (64 rows x uint4)
    uint16_t scales[64];          //   128 B (64 rows x uint16: sc_even | (sc_odd << 8))
};
static_assert(sizeof(DownSlice8Tile64_IQ2XS) == 1152, "IQ2_XS Down tile must be 1152 B");
static_assert(8 * 32 * sizeof(DownSlice8Tile64_IQ2XS) + 2 * 2048 * 2 == 2048 * 2 * 74,
              "IQ2_XS Down expert must have 0 B padding");

// IQ2_S (type 22, 82 B / 256 weights):
//   Gate+Up per expert = 64 x GateUpSoaTile16_IQ2S = 671,744 B
//   Down    per expert = 256 x DownSlice8Tile64_IQ2S + uint16_t d[2 * 2048] = 335,872 B
struct alignas(16) GateUpSoaTile16_IQ2S {
    uint32_t qs[16 * 32 * 2];     // 4,096 B (16 rows x 32 lanes x uint2: 8 x 8b low grid indices)
    uint32_t signs[16 * 32 * 2];  // 4,096 B (16 rows x 32 lanes x uint2: 8 x direct 8b sign bytes)
    uint16_t qh[16 * 32];         // 1,024 B (16 rows x 32 lanes x uint16: qh_even | (qh_odd << 8))
    uint16_t scales[16 * 32];     // 1,024 B (16 rows x 32 lanes x uint16: sc_even | (sc_odd << 8))
    uint16_t d[16 * 8];           //   256 B (16 rows x 8 superblocks x fp16)
};
static_assert(sizeof(GateUpSoaTile16_IQ2S) == 16 * 8 * 82, "IQ2_S GateUp tile must have 0 B padding");

struct alignas(16) DownSlice8Tile64_IQ2S {
    uint32_t qs[64 * 2];          //   512 B (64 rows x uint2)
    uint32_t signs[64 * 2];       //   512 B (64 rows x uint2)
    uint16_t qh[64];              //   128 B (64 rows x uint16)
    uint16_t scales[64];          //   128 B (64 rows x uint16)
};
static_assert(sizeof(DownSlice8Tile64_IQ2S) == 1280, "IQ2_S Down tile must be 1280 B");
static_assert(8 * 32 * sizeof(DownSlice8Tile64_IQ2S) + 2 * 2048 * 2 == 2048 * 2 * 82,
              "IQ2_S Down expert must have 0 B padding");

// Shale v0.7 K-Quant Zero-Padding True SoA Layouts:
// Q3_K (type 11, 110 B / 256 weights):
//   Gate+Up per expert = 64 x GateUpSoaTile16_Q3K = 901,120 B
//   Down    per expert = 256 x DownSlice8Tile64_Q3K + uint16_t d[2 * 2048] = 450,560 B
struct alignas(16) GateUpSoaTile16_Q3K {
    uint32_t qs[16 * 32 * 4];     // 8,192 B (16 rows x 32 lanes x uint4: {q_lo0, q_hi0, q_lo1, q_hi1})
    uint32_t hm[16 * 32 * 2];     // 4,096 B (16 rows x 32 lanes x uint2: inverted high bits {nhm0, nhm1})
    uint16_t sc_lo[16 * 32];      // 1,024 B (16 rows x 32 lanes x low 16b of 24b {u00, u01, u10, u11})
    uint8_t  sc_hi[16 * 32];      //   512 B (16 rows x 32 lanes x high 8b)
    uint16_t d[16 * 8];           //   256 B (16 rows x 8 superblocks x fp16)
};
static_assert(sizeof(GateUpSoaTile16_Q3K) == 16 * 8 * 110, "Q3_K GateUp tile must have 0 B padding");

struct alignas(16) DownSlice8Tile64_Q3K {
    uint32_t qs[64 * 4];          // 1,024 B (64 rows x uint4)
    uint32_t hm[64 * 2];          //   512 B (64 rows x uint2)
    uint16_t sc_lo[64];           //   128 B
    uint8_t  sc_hi[64];           //    64 B
};
static_assert(sizeof(DownSlice8Tile64_Q3K) == 1728, "Q3_K Down tile must be 1728 B");
static_assert(8 * 32 * sizeof(DownSlice8Tile64_Q3K) + 2 * 2048 * 2 == 2048 * 2 * 110,
              "Q3_K Down expert must have 0 B padding");

// Q4_K (type 12, 144 B / 256 weights):
//   Gate+Up per expert = 64 x GateUpSoaTile16_Q4K = 1,179,648 B
//   Down    per expert = 256 x DownSlice8Tile64_Q4K + uint32_t dm[2 * 2048] = 589,824 B
struct alignas(16) GateUpSoaTile16_Q4K {
    uint32_t qs_ev[16 * 32 * 4];  // 8,192 B (16 rows x 32 lanes x uint4 for even subblock ib=2*pair)
    uint32_t qs_od[16 * 32 * 4];  // 8,192 B (16 rows x 32 lanes x uint4 for odd  subblock ib=2*pair+1)
    uint16_t sc_lo[16 * 32];      // 1,024 B (16 rows x 32 lanes x low 16b of 24b {sc0, m0, sc1, m1})
    uint8_t  sc_hi[16 * 32];      //   512 B (16 rows x 32 lanes x high 8b)
    uint32_t dm[16 * 8];          //   512 B (16 rows x 8 superblocks x half2{d, dmin})
};
static_assert(sizeof(GateUpSoaTile16_Q4K) == 16 * 8 * 144, "Q4_K GateUp tile must have 0 B padding");

struct alignas(16) DownSlice8Tile64_Q4K {
    uint32_t qs_ev[64 * 4];       // 1,024 B (64 rows x uint4 for even subblock)
    uint32_t qs_od[64 * 4];       // 1,024 B (64 rows x uint4 for odd  subblock)
    uint16_t sc_lo[64];           //   128 B
    uint8_t  sc_hi[64];           //    64 B
};
static_assert(sizeof(DownSlice8Tile64_Q4K) == 2240, "Q4_K Down tile must be 2240 B");
static_assert(8 * 32 * sizeof(DownSlice8Tile64_Q4K) + 2 * 2048 * 4 == 2048 * 2 * 144,
              "Q4_K Down expert must have 0 B padding");

// Q5_K (type 13, 176 B / 256 weights):
//   Gate+Up per expert = 64 x GateUpSoaTile16_Q5K = 1,441,792 B
//   Down    per expert = 256 x DownSlice8Tile64_Q5K + uint32_t dm[2 * 2048] = 720,896 B
struct alignas(16) GateUpSoaTile16_Q5K {
    uint32_t qs_ev[16 * 32 * 4];  // 8,192 B (16 rows x 32 lanes x uint4 for even subblock ib=2*pair)
    uint32_t qs_od[16 * 32 * 4];  // 8,192 B (16 rows x 32 lanes x uint4 for odd  subblock ib=2*pair+1)
    uint32_t qh[16 * 32 * 2];     // 4,096 B (16 rows x 32 lanes x uint2: 8-way byte-interleaved high bits {qh_ev, qh_od})
    uint16_t sc_lo[16 * 32];      // 1,024 B (16 rows x 32 lanes x low 16b of 24b {sc0, m0, sc1, m1})
    uint8_t  sc_hi[16 * 32];      //   512 B (16 rows x 32 lanes x high 8b)
    uint32_t dm[16 * 8];          //   512 B (16 rows x 8 superblocks x half2{d, dmin})
};
static_assert(sizeof(GateUpSoaTile16_Q5K) == 16 * 8 * 176, "Q5_K GateUp tile must have 0 B padding");

struct alignas(16) DownSlice8Tile64_Q5K {
    uint32_t qs_ev[64 * 4];       // 1,024 B (64 rows x uint4 for even subblock)
    uint32_t qs_od[64 * 4];       // 1,024 B (64 rows x uint4 for odd  subblock)
    uint32_t qh[64 * 2];          //   512 B (64 rows x uint2: {qh_ev, qh_od})
    uint16_t sc_lo[64];           //   128 B
    uint8_t  sc_hi[64];           //    64 B
};
static_assert(sizeof(DownSlice8Tile64_Q5K) == 2752, "Q5_K Down tile must be 2752 B");
static_assert(8 * 32 * sizeof(DownSlice8Tile64_Q5K) + 2 * 2048 * 4 == 2048 * 2 * 176,
              "Q5_K Down expert must have 0 B padding");

// SHALE_V082_Q6K_Q80_SOA_MOE_V3: Q6_K (type 14, 210 B / 256 weights) Zero-Padding True SoA Layouts:
//   Gate+Up per expert = 64 x GateUpSoaTile16_Q6K = 1,720,320 B (TP=2 n_ff=256: 32 tiles = 860,160 B)
//   Down    per expert = 256 x DownSlice8Tile64_Q6K + uint16_t d[2 * 2048] = 860,160 B (TP=2: 128 tiles + 2048*2 = 430,080 B)
struct alignas(16) GateUpSoaTile16_Q6K {
    uint32_t ql_ev[16 * 32 * 4];  // 8,192 B (16 rows x 32 lanes x uint4 low-4b for even subblock)
    uint32_t ql_od[16 * 32 * 4];  // 8,192 B (16 rows x 32 lanes x uint4 low-4b for odd  subblock)
    uint32_t qh_ev[16 * 32 * 2];  // 4,096 B (16 rows x 32 lanes x uint2 high-2b for even subblock)
    uint32_t qh_od[16 * 32 * 2];  // 4,096 B (16 rows x 32 lanes x uint2 high-2b for odd  subblock)
    uint32_t scales[16 * 32];     // 2,048 B (16 rows x 32 lanes x 4 x int8_t scales: ev_lo, ev_hi, od_lo, od_hi)
    uint16_t d[16 * 8];           //   256 B (16 rows x 8 superblocks x fp16)
};
static_assert(sizeof(GateUpSoaTile16_Q6K) == 16 * 8 * 210, "Q6_K GateUp tile must have 0 B padding");

struct alignas(16) DownSlice8Tile64_Q6K {
    uint32_t ql_ev[64 * 4];       // 1,024 B (64 rows x uint4 for even subblock)
    uint32_t ql_od[64 * 4];       // 1,024 B (64 rows x uint4 for odd  subblock)
    uint32_t qh_ev[64 * 2];       //   512 B (64 rows x uint2 for even subblock)
    uint32_t qh_od[64 * 2];       //   512 B (64 rows x uint2 for odd  subblock)
    uint32_t scales[64];          //   256 B (64 rows x 4 x int8_t scales)
};
static_assert(sizeof(DownSlice8Tile64_Q6K) == 3328, "Q6_K Down tile must be 3328 B");
static_assert(8 * 32 * sizeof(DownSlice8Tile64_Q6K) + 2 * 2048 * 2 == 2048 * 2 * 210,
              "Q6_K Down expert must have 0 B padding");

// SHALE_V082_Q6K_Q80_SOA_MOE_V3: Q8_0 (type 8, 34 B / 32 weights -> 272 B / 256 weights) Zero-Padding True SoA Layouts:
//   Stores per-pair half2{d_ev, d_od} inline inside each tile (zero tail d[] array for Down!).
struct alignas(16) GateUpSoaTile16_Q8_0 {
    uint32_t qs_ev0[16 * 32 * 4]; // 8,192 B (even block weights 0..15)
    uint32_t qs_ev1[16 * 32 * 4]; // 8,192 B (even block weights 16..31)
    uint32_t qs_od0[16 * 32 * 4]; // 8,192 B (odd  block weights 0..15)
    uint32_t qs_od1[16 * 32 * 4]; // 8,192 B (odd  block weights 16..31)
    uint32_t d2[16 * 32];         // 2,048 B (half2{d_ev, d_od} per (lr, lane))
};
static_assert(sizeof(GateUpSoaTile16_Q8_0) == 16 * 8 * 272, "Q8_0 GateUp tile must have 0 B padding");

struct alignas(16) DownSlice8Tile64_Q8_0 {
    uint32_t qs_ev0[64 * 4];      // 1,024 B (even block weights 0..15)
    uint32_t qs_ev1[64 * 4];      // 1,024 B (even block weights 16..31)
    uint32_t qs_od0[64 * 4];      // 1,024 B (odd  block weights 0..15)
    uint32_t qs_od1[64 * 4];      // 1,024 B (odd  block weights 16..31)
    uint32_t d2[64];              //   256 B (half2{d_ev, d_od} inline)
};
static_assert(sizeof(DownSlice8Tile64_Q8_0) == 4352, "Q8_0 Down tile must be 4352 B");
static_assert(8 * 32 * sizeof(DownSlice8Tile64_Q8_0) == 2048 * 2 * 272,
              "Q8_0 Down expert must have 0 B padding");

// SHALE_V082_IQ4XS_SOA_MOE_V1: IQ4_XS (type 23, 136 B / 256 weights) Zero-Padding True SoA Layouts:
//   Gate+Up per expert = 64 x GateUpSoaTile16_IQ4XS = 1,114,112 B (TP=2 n_ff=256: 32 tiles = 557,056 B)
//   Down    per expert = 256 x DownSlice8Tile64_IQ4XS + uint32_t d_sh[2 * 2048] = 557,056 B (TP=2: 128 tiles + 2048*4 = 278,528 B)
struct alignas(16) GateUpSoaTile16_IQ4XS {
    uint32_t qs_ev[16 * 32 * 4];  // 8,192 B (16 rows x 32 lanes x uint4 even subblock)
    uint32_t qs_od[16 * 32 * 4];  // 8,192 B (16 rows x 32 lanes x uint4 odd  subblock)
    uint8_t  scales_l[16 * 32];   //   512 B (16 rows x 32 lanes x 1B: lo4=ev, hi4=od)
    uint32_t d_sh[16 * 8];        //   512 B (16 rows x 8 superblocks x {fp16 d, uint16 scales_h})
};
static_assert(sizeof(GateUpSoaTile16_IQ4XS) == 16 * 8 * 136, "IQ4_XS GateUp tile must have 0 B padding");

struct alignas(16) DownSlice8Tile64_IQ4XS {
    uint32_t qs_ev[64 * 4];       // 1,024 B (64 rows x uint4 even subblock)
    uint32_t qs_od[64 * 4];       // 1,024 B (64 rows x uint4 odd  subblock)
    uint8_t  scales_l[64];        //    64 B (64 rows x 1B: lo4=ev, hi4=od)
};
static_assert(sizeof(DownSlice8Tile64_IQ4XS) == 2112, "IQ4_XS Down tile must be 2112 B");
static_assert(8 * 32 * sizeof(DownSlice8Tile64_IQ4XS) + 2 * 2048 * 4 == 2048 * 2 * 136,
              "IQ4_XS Down expert must have 0 B padding");

// GPU streaming Tile-Local SoA repack (operates on a single expert or small contiguous batch <= 128 MiB scratch).
// src_gate_aos: [n_experts, n_ff, n_embd] AoS; src_up_aos: [n_experts, n_ff, n_embd] AoS -> dst_soa (strided by dst_stride).
void repack_iq3_gate_up_soa_gpu(int ty, const void* src_gate_aos, const void* src_up_aos, void* dst_soa,
                                size_t dst_stride, int n_experts, void* stream, int n_ff = 512);
void repack_iq3_down_soa_gpu(int ty, const void* src_down_aos, void* dst_soa, size_t dst_stride,
                             int n_experts, void* stream, int n_ff = 512);

// S=8 LPT Slice-Fused Persistent MoE megakernel (covers <21,21>, <18,21>, <21,18>, <18,18>).
// Reads xq (n_tokens x 64 block_q8_1), table[expert] (GateUp SoA at +0, Down SoA at +down_offset),
// grp_lpt (MoeLptGroups with work_ctr==0 and LPT-ordered groups of m<=4), wts (n_tokens x n_used),
// and atomically accumulates weighted Down outputs directly into out_buf (int32_t* if det_int32 else float*).
bool moe_persistent_iq3_soa(int gu_ty, int dn_ty, const void* const* table, size_t down_offset,
                            const void* grp_lpt, const float* wts, const void* xq, float clamp_limit,
                            int n_tokens, int n_used, int n_embd, int n_ff,
                            void* out_buf, bool det_int32, void* stream);

// Unfused Tile-Local SoA MmvqIds kernels (for STRATA_MOE_PERSISTENT=0 and mixed-family layers 0,1,3,4,22).
bool moe_soa_mmvq_ids_gate_up(int ty, const MmvqIds& ids, int rr, int n_in, int n_out, void* stream);
bool moe_soa_mmvq_ids_down(int ty, const MmvqIds& ids, int rr, int n_in, int n_out, void* stream);

// Host-routed MmvqSlots SoA fallback (for prompt tail 9 <= n < kStageRows when card_moe is not used).
bool moe_soa_mmvq_slots(int ty, const MmvqSlots& slots, int count, int n_in, int n_out, bool is_down, void* stream);

// FP16 dequant fallback for Tile-Local SoA (used only if STRATA_PF_I8MMA_TURING=0 falls back to cuBLAS).
bool iq3_soa_dequant_f16(int ty, const void* w_soa, int soa_mode, int64_t n_values, uint16_t* dst_f16, void* stream);

}  // namespace strata::kernels
