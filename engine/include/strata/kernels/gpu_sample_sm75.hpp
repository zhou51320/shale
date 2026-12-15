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
constexpr int kSpecMaxCand      = 64;
constexpr int kSpecMaxSlots     = 8;
constexpr int kGpuSampleMaxPen  = 4096;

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

/// 160-byte per-verify-round sampler packet copied H2D inside the Verify-Tail CUDA Graph.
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
    float   u[8]            = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float   u_acc[8]        = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int32_t win_add[7]      = {-1, -1, -1, -1, -1, -1, -1};
    int32_t win_drop[7]     = {-1, -1, -1, -1, -1, -1, -1};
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
    GpuSampleExecParams* d_exec_params = nullptr;  // [1] (160 B)
    GpuSampleExecParams* h_exec_params = nullptr;  // mapped pinned [1] (160 B)
};

struct GpuSampleParams {
    float temperature     = 1.0f;
    float top_p           = 1.0f;
    float min_p           = 0.0f;
    int   top_k           = 0;
    float penalty_repeat  = 1.0f;
    float penalty_freq    = 0.0f;
    float penalty_present = 0.0f;
    float u[8]            = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float u_acc[8]        = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int32_t win_add[7]    = {-1, -1, -1, -1, -1, -1, -1};
    int32_t win_drop[7]   = {-1, -1, -1, -1, -1, -1, -1};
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

/// Allocate tiny (~150 KiB) reusable workspace for GPU T > 0 sampling (max_rows <= 8).
bool gpu_sample_sm75_init(GpuSampleState* st, int max_rows);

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

}  // namespace strata::kernels
