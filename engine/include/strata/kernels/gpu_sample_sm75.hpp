#pragma once
// include/strata/kernels/gpu_sample_sm75.hpp - Shale v0.3 Architecture 5B:
//   Generic GPU-side T > 0 full-vocabulary sampling (repeat/freq/present penalty + top-k + top-p +
//   min-p + temperature + exact CDF draw) eliminating the multi-megabyte PCIe D2H logits transfer
//   and host-side 248K vocabulary scan. Returns <= 32 B (int32_t sampled[n_rows]) to host.

#include <cstdint>

namespace strata::kernels {

/// Shale v0.3.4: Sparse normalized draft distribution for lossless GPU speculative rejection sampling (T > 0).
/// Stores top-S (S <= 64) real target vocabulary IDs and normalized probabilities q(x) summing to 1.0,
/// plus the sampled draft token `draft_id` and its probability `draft_prob = q(draft_id)`.
// SHALE_V081_TP2_GPU_SAMPLE: W=1..16 GPU sampling + TP=2 sharded Top-128 export & host exact merge
constexpr int kSpecMaxCand      = 64;
constexpr int kSpecMaxSlots     = 15;  // SHALE_V082_TP2_MAX_SPEED: W=16 MTP full 15-slot lossless Leviathan spec_reject
constexpr int kGpuSampleMaxPen  = 4096;
constexpr int kGpuSampleMaxRows = 16;
constexpr int kTp2ExportCand    = 128;

/// Per-row exported top-K sorted candidates from one TP=2 vocab shard (1,044 B/row; ~8.3 KiB for W=8).
struct Tp2RowExport {
    int32_t count    = 0;        // valid sorted candidates (<= kTp2ExportCand), or -1 if fallback required
    int32_t cand_cnt = 0;        // total candidates passing filter before truncation
    float   max_val  = -3.4e38f; // exact shard row max
    float   cutoff   = 3.4e38f;  // upper bound on any unexported logit in this shard (-FLT_MAX if complete)
    float   sum_exp  = 0.0f;     // full-shard sum(exp(v - max_val)) when need_full_sum != 0
    float   val[kTp2ExportCand];
    int32_t id[kTp2ExportCand];
};

struct DraftDistSlot {
    int32_t draft_id   = -1;
    float   draft_prob = 0.0f;
    int32_t count      = 0;
    int32_t id[kSpecMaxCand];
    float   prob[kSpecMaxCand];
};

/// 24-byte control packet copied H2D inside the 1-Step MTP CUDA Graph before each draft step.
/// When `temperature <= 0.0f`, draft head executes exact 0-ULP greedy argmax (zero overhead).
struct DraftSpecParams {
    float   temperature = 0.0f;
    float   top_p       = 1.0f;
    float   min_p       = 0.0f;
    int32_t top_k       = 0;
    float   u           = 0.0f;
    int32_t slot        = 0;
};

/// 288-byte per-verify-round sampler packet (W=1..16) copied inside the Verify-Tail CUDA Graph.
struct GpuSampleExecParams {
    float   temperature     = 1.0f;
    float   top_p           = 1.0f;
    float   min_p           = 0.0f;
    int32_t top_k           = 0;
    int32_t n_draft_slots   = 0;
    int32_t need_full_sum   = 0;
    int32_t n_pen           = 0;
    float   penalty_repeat  = 1.0f;
    float   penalty_freq    = 0.0f;
    float   penalty_present = 0.0f;
    float   u[kGpuSampleMaxRows]            = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                                               0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float   u_acc[kGpuSampleMaxRows]        = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                                               0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int32_t win_add[kGpuSampleMaxRows - 1]  = {-1, -1, -1, -1, -1, -1, -1, -1,
                                               -1, -1, -1, -1, -1, -1, -1};
    int32_t win_drop[kGpuSampleMaxRows - 1] = {-1, -1, -1, -1, -1, -1, -1, -1,
                                               -1, -1, -1, -1, -1, -1, -1};
};

struct GpuSampleState {
    bool ready = false;
    int max_rows = 0;
    float*               d_blk_max     = nullptr;  // [max_rows, 64]
    float*               d_cand_val    = nullptr;  // [max_rows, 2048]
    int32_t*             d_cand_id     = nullptr;  // [max_rows, 2048]
    int32_t*             d_cand_cnt    = nullptr;  // [max_rows]
    int32_t*             d_hist        = nullptr;  // [max_rows, 64]
    float*               d_sum_exp     = nullptr;  // [max_rows]
    int32_t*             d_sampled     = nullptr;  // [max_rows]
    int32_t*             h_sampled     = nullptr;  // pinned [max_rows]
    int32_t*             d_pen_ids     = nullptr;  // [2048] legacy non-graph path
    int32_t*             d_pen_cnt     = nullptr;  // [2048] legacy non-graph path
    int32_t*             h_pen_ids     = nullptr;  // mapped pinned [kGpuSampleMaxPen] (0 B VRAM)
    int32_t*             h_pen_cnt     = nullptr;  // mapped pinned [kGpuSampleMaxPen] (0 B VRAM)
    DraftDistSlot*       d_draft_slots = nullptr;  // [kSpecMaxSlots] (~4.3 KiB)
    DraftSpecParams*     d_draft_spec  = nullptr;  // [1] (24 B)
    DraftSpecParams*     h_draft_spec  = nullptr;  // pinned [1] (24 B)
    GpuSampleExecParams* d_exec_params = nullptr;  // [1] (288 B)
    GpuSampleExecParams* h_exec_params = nullptr;  // mapped pinned [1] (288 B)
    Tp2RowExport*        d_tp2_export  = nullptr;  // [max_rows] (TP=2 only)
    Tp2RowExport*        h_tp2_export  = nullptr;  // pinned [max_rows] (TP=2 only)
    DraftDistSlot*       h_draft_slots = nullptr;  // pinned [kSpecMaxSlots] (TP=2 Rank 0 D2H mirror)
};

struct GpuSampleParams {
    float temperature     = 1.0f;
    float top_p           = 1.0f;
    float min_p           = 0.0f;
    int   top_k           = 0;
    float penalty_repeat  = 1.0f;
    float penalty_freq    = 0.0f;
    float penalty_present = 0.0f;
    float u[kGpuSampleMaxRows]            = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                                             0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float u_acc[kGpuSampleMaxRows]        = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                                             0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int32_t win_add[kGpuSampleMaxRows - 1]  = {-1, -1, -1, -1, -1, -1, -1, -1,
                                               -1, -1, -1, -1, -1, -1, -1};
    int32_t win_drop[kGpuSampleMaxRows - 1] = {-1, -1, -1, -1, -1, -1, -1, -1,
                                               -1, -1, -1, -1, -1, -1, -1};
    const DraftDistSlot* draft_slots = nullptr;
    int   n_draft_slots   = 0;
    const int32_t* pen_ids = nullptr;
    const int32_t* pen_cnt = nullptr;
    int   n_pen           = 0;
};

/// STRATA_GPU_SAMPLE=1 (default ON on CUDA; set =0 to stay on original D2H logits + CPU Sampler::pick).
bool gpu_sample_enabled();

/// STRATA_SPEC_REJECT=1 (default ON on CUDA; set =0 to disable lossless T > 0 speculative rejection sampling).
bool spec_reject_enabled();

/// STRATA_GPU_PENALTY_V05=1 (default ON on CUDA; set =0 to revert to legacy non-graphed penalty fallback).
bool gpu_penalty_v05_enabled();

/// STRATA_TP2_GPU_SAMPLE=1 (default ON on CUDA; set =0 to revert TP=2 T > 0 sampling to legacy CPU path).
bool tp2_gpu_sample_enabled();

/// STRATA_TP2_TOPK32_1PASS=1 (default ON on CUDA; set =0 to revert TP=2 top_k<=32 fast path to Top-128).
bool tp2_topk32_1pass_enabled();

/// Allocate tiny (~150-300 KiB) reusable workspace for GPU T > 0 sampling (max_rows <= kGpuSampleMaxRows).
bool gpu_sample_sm75_init(GpuSampleState* st, int max_rows, bool tp2_mode = false);

/// Free workspace.
void gpu_sample_sm75_free(GpuSampleState* st);

/// Run 2-pass GPU sampling over logits [n_rows, n_vocab] (row-major FP32) and copy ONLY n_rows * 4 B
/// (<= 32 B) to st->h_sampled. Any row with a degenerate flat distribution sets h_sampled[r] = -1
/// so the caller can seamlessly fall back to D2H + CPU Sampler::pick for that row.
bool gpu_sample_sm75_launch(GpuSampleState* st, float* d_logits, int n_vocab, int n_rows,
                            const GpuSampleParams& params, void* stream);

/// Populate pinned `st->h_exec_params` before launching a captured Verify-Tail CUDA Graph.
void gpu_sample_sm75_set_exec_params(GpuSampleState* st, const GpuSampleParams& params);

/// Graph-capturable GPU sampling (optional exact sliding-window penalty pass when with_penalty=true):
/// executes the optional penalty pass + 5 sampling kernels reading dynamic parameters from `h_exec_params` / `d_exec_params`,
/// and copies `d_sampled -> h_sampled`.
bool gpu_sample_sm75_launch_graphed(GpuSampleState* st, float* d_logits, int n_vocab, int n_rows, void* stream,
                                    bool with_penalty = false);

/// TP=2 graph-capturable shard pass: optional local sliding-window penalty + filter/refilter +
/// 0-spill top-128 export D2H (~8.3 KiB/card for W=8). Rank 0 optionally copies d_draft_slots -> h_draft_slots.
bool gpu_sample_sm75_launch_tp2_graphed(GpuSampleState* st, float* d_logits, int n_vocab_local, int n_rows,
                                        void* stream, bool with_penalty = false, int vocab_lo = 0,
                                        bool copy_draft_slots = false);

/// TP=2 1-pass exact Top-32 graph-capturable fast path (1 <= top_k <= 32, n_vocab_local <= 131072).
bool gpu_sample_sm75_launch_tp2_topk32_graphed(GpuSampleState* st, float* d_logits, int n_vocab_local, int n_rows,
                                               void* stream, bool with_penalty = false, int vocab_lo = 0,
                                               bool copy_draft_slots = false);

/// TP=2 non-graphed shard pass (used for eval(n=1) or when tail graph is disabled).
bool gpu_sample_sm75_launch_tp2(GpuSampleState* st, float* d_logits, int n_vocab_local, int n_rows,
                                const GpuSampleParams& params, void* stream, int vocab_lo = 0,
                                bool copy_draft_slots = false);

/// Master-side microsecond-scale exact merge of Rank 0 & Rank 1 Top-128 exports + top_k/top_p/min_p/temperature
/// + lossless Leviathan speculative rejection sampling. Writes out_tokens[r] = chosen_id or -1 on per-row fallback.
/// Returns the number of rows requiring single-row D2H fallback (0 in >99.9% of rounds).
int gpu_sample_tp2_merge_host(const Tp2RowExport* exp0, const Tp2RowExport* exp1,
                              int lv0, int lv1, int n_rows,
                              const GpuSampleParams& params,
                              const DraftDistSlot* h_draft_slots,
                              int32_t* out_tokens);

}  // namespace strata::kernels
