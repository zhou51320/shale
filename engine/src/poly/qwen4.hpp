// src/poly/qwen4.hpp - Qwen4 MoE (llama.cpp architecture "qwen4exp").
//
// Hyper-connections (hc parallel residual streams, default 4) with gated residual read/write around every token mixer
// and MoE FFN, and a final output_hc_* mixer in place of output_norm.  Hybrid layers: 3/4 Gated Delta Net (sigmoid
// output gate) + 1/4 Query-Sparse Attention (QSA, block-4 mean-pooled indexer selecting top-512 blocks + tail).
// Optional Per-Layer Embedding (PLE) n-gram engram on blk.1 (table stays mmap'd on host; lookup + H2D prefetched in
// begin_step() before blk.0).  Optional 1-layer 4-stream MTP draft block (blk.40) reading raw trunk residual.
#pragma once

#include "basinkv.hpp"
#include "dflash2_poly.hpp"
#include "engine.hpp"
#include "gdn_mma_control.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace strata::poly {

class Qwen4 final : public Engine {
public:
    ~Qwen4() override;
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    bool sees() const override { return true; }

protected:
    using Engine::draft_rows;

    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void check_draft_block() override;
    void load_drafter() override;
    void load_block_drafter() override;
    bool own_blocks() const override { return df2_ != nullptr; }
    int draft_block_cap() const override { return df2_ ? std::min(opt_.window, df2_->block_size()) : opt_.window; }
    void guess_block(int32_t token) override;
    void on_eval_done(int64_t pos0, int n) override;
    void on_read_done(int64_t pos0, int n) override;
    void on_keep(int64_t pos0, int n) override;
    void on_keep_replay(bool active) override;
    bool gdn_pingpong_enabled() const override;
    bool on_keep_fast(int n, int win) override;
    bool keep_bank_copy(void** dst_dev, const void** src_host) const override;
    void clear_keep_bank_pending() override;
    void flush_keep_bank_pending() override;
    void on_state_barrier() override;
    void on_reset() override;
    void set_df2_active(bool on) override;
    bool has_dflash2() const override { return df2_ != nullptr; }
    // SHALE_V08_TP2_PHASE2A
    bool output_is_sliced_at_runtime() const override {
        if (tp2()) return false;
        return (has_dflash2() && !df2_->uses_own_head()) ||
               (!draft_head_q4_ && draft_ && opt_.window > 1 && !draft_head_.p && draft_rows() < n_vocab_);
    }
    bool supports_spec_reject() const override {
        /* SHALE_V082_TP2_MAX_SPEED: DFlash2 has full 80K head on Rank 0; TP=2 MTP uses Rank-0 full 80K head (mtp_head_q4_full_) */
        return gpu_sample_.ready && kernels::spec_reject_enabled() &&
               ((df2_ != nullptr && df2_active_) ||
                (mtp_head_q4_ != nullptr && mtp_head_split22_ &&
                 (!tp2() || !tp_draft_head_split_ || mtp_head_q4_full_ != nullptr)));
    }
    void on_keep_truncate(int64_t new_pos, int kept, int win) override;
    void on_after_keep(int64_t new_pos) override;
    bool can_record(int n) const override;
    bool layer_fixed_for_whole(int il, int n) const override;
    bool whole_graphs_only() const override;
    bool router_rows_to_host(int n) const override;
    void on_before_capture() override;
    void on_end_capture() override;
    void on_graph_launch() override;
    bool has_output_norm() const override { return false; }
    int draft_h_floats() const override { return hc_dim_; }
    bool draft_h_from_residual() const override { return true; }
    void draft_rows(const int32_t* tokens, int first, int n) override;
    bool draft_rows_graph_ok(int first, int n) override;
    void draft_step(int32_t token, int i) override;
    bool draft_step_picks(int32_t token, int i, Likeliest* out) override;
    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return !full_snaps_; }
    bool whole_pdl() const override { return true; }
    bool router_bf16() const override { return true; }
    bool plain_router() const override { return ahead_slots_ > 0; }
    void router_scores(const Layer& L, int n) override;
    int guess_vocab() const override { return 131072; }
    size_t extra_bytes() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    bool can_async_state_snap() const override { return true; }
    void save_extra_layer(int il, int64_t pos, uint8_t* dst) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void alloc_caches() override;
    void assign_scratch() override;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    bool scratch_layouts() const override { return true; }
#endif
    int widest() const override;
    int streams() const override { return hc_; }
    void reset_call() override;
    void begin_step(const int32_t* tokens, int n) override;
    bool defer_begin_step_after_first(int n) const override;
    void on_after_first_part(const int32_t* tokens, int n) override;
    void on_loaded() override;
    void on_after_whole_pass() override;
    void on_copy_seq(int from, int to) override;
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void prefetch_layer(int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    bool route_card_group(int il, int n, int32_t* ids, float* w, void* group_buf) override;
    bool route_card_group_lpt(int il, int n, int32_t* ids, float* w, void* group_buf, void* zero_out,
                              int n_embd) override;
    // SHALE_V08_TP2_PHASE1B
    bool moe_sum_later(int n) const override {
#if defined(STRATA_GPU_METAL)
        (void) n;
        return false;
#else
        // SHALE_V08_TP2_PHASE4B_FIX: unlock 128-slot persistent LPT MoE fusion for W=9..16 (saves ~65-75ms!)
        if (!bell_ && !rows_of_ && !opt_.dump && n >= 1 && n <= 16) {
            if (whole_rec_) return true;
            return uva_qsa_enabled() && decode_graph_sm75() && all_cached() && card_slots_ready() &&
                   all_moe_ids_supported_ && n * n_used_ <= card_rows();
        }
        return false;
#endif
    }
    void moe_shared(const Layer& L, int il, int n) override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }
    bool reads_by_layer() const override { return false; }
    bool rows_snaps() const override { return true; }
    int64_t turn(int64_t row) const override;
    void shift_rows(ptrdiff_t by) override;

private:
    static constexpr int kPleRing = 32;
    // Shale v0.8 TP=2 full unsharded head dimensions (for GGUF slicing)
    int full_n_head_ = 0, full_n_kv_ = 0, full_k_heads_ = 0, full_v_heads_ = 0;
    int full_d_inner_ = 0, full_conv_dim_ = 0;
    bool tp_hc_split_now_ = false;
    // SHALE_V08_TP2_PHASE2F_STEP1
    // SHALE_V08_TP2_PHASE2I_STEP1
    bool tp_hc_r_sharded_ = false;
    bool gr_deferred_fo_f16_ = false;
    // SHALE_V08_TP2_PHASE2I_STEP2
    void* tp_gr_mixed_f16_dst_ = nullptr;
    bool tp_gr_skip_f32_ = false;
    bool tp_gr_canon_f32_ = false;
    bool tp_gr_mixed_f16_written_ = false;
    static constexpr int kIdxRawRing = 32;
    static constexpr int kKvStageRows = 8192;
    static constexpr int kDf2Ring = DFlash2Drafter::kRing;
    static constexpr int kDf2StageRows = 64;

    struct GrWeights {
        Dev norm;
        Dev down_inject;   ///< merged [hc_dim, hc_lr + hc] when present
        Dev down;          ///< split [hc_dim, hc_lr]
        Dev up;            ///< [hc_lr, hc_dim]
        Dev inject;        ///< split [hc_dim, hc] (null on output_hc / nextn.hc_head)
    };

    struct Block {
        bool gdn = false;
        bool has_ple = false;
        int idx_block = 0;         ///< compress ratio (4) for QSA layers, 0 for dense/GDN
        size_t extra_off = 0;      ///< byte offset in extra_bytes() for incomplete raw indexer tail

        GrWeights hc_attn, hc_ffn;
        Dev wo;
        Dev sh_gate_inp;

        // Gated Delta Net
        Dev wqkv_gate;             ///< merged [n_embd, conv_dim + d_inner] when present
        Dev wqkv, wz;              ///< split fallback
        Dev beta_alpha;            ///< merged [n_embd, 2 * v_heads] (beta FIRST, alpha SECOND)
        Dev alpha, beta;           ///< split fallback
        Dev conv, dt, a, o_norm;
        float* past = nullptr;     ///< 3 * conv_dim in state_
        float* s = nullptr;        ///< v_heads * s_dim * s_dim in state_
        float* s_alt = nullptr;    ///< Shale v0.5 D3: ping-pong secondary bank
        int gdn_idx = -1;          ///< 0..n_gdn_-1 index for D3 replay logs

        // PLE (blk.1)
        Dev ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
        float* ple_hist = nullptr; ///< ple_hist_len * hc_dim in state_

        // QSA / full attention
        Dev wq, wk, wv, q_norm, k_norm;
        Dev idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;
        float* idx_raw_ring = nullptr;   ///< seq_alloc: 32 * idx_dim floats
        void*  idx_pool = nullptr;       ///< kv_alloc/seq_alloc: INT8 codes (128 B/blk), FP16 (256 B/blk), or FP32 (512 B/blk)
        uint16_t* idx_pool_s = nullptr;  ///< Wave C1: FP16 per-block scale plane (2 B/blk) when idx_pool_i8_ is enabled
        uint16_t* keys = nullptr;
        uint16_t* vals = nullptr;
        int8_t*   k_codes = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t*   v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        block_q4_0* k_q4 = nullptr;
        block_q4_0* v_q4 = nullptr;

        // --kv-resident pinned host copies (+ UVA device pointers for Shale v0.3.1 hybrid hot/cold ring QSA)
        uint16_t*   h_keys = nullptr;
        uint16_t*   h_vals = nullptr;
        int8_t*     h_k_codes = nullptr;
        uint16_t*   h_k_scales = nullptr;
        int8_t*     h_v_codes = nullptr;
        uint16_t*   h_v_scales = nullptr;
        int8_t*     d_h_k_codes = nullptr;
        uint16_t*   d_h_k_scales = nullptr;
        int8_t*     d_h_v_codes = nullptr;
        uint16_t*   d_h_v_scales = nullptr;
        block_q4_0* h_k_q4 = nullptr;
        block_q4_0* h_v_q4 = nullptr;
        int next_attn = -1;
        int basin_layer = -1;
        int cold_cache_layer = -1; ///< Shale v0.6 512K Decode: partition index [0..n_uva_qsa) inside cold_k_codes_
        int64_t h_kv_synced = 0;   ///< rows [0..h_kv_synced) already mirrored to h_* host KV buffers
        bool ring_wrapped = false; ///< true once store_ring() has written past kv_ring()
    };

    struct KvStage {
        uint16_t*   keys = nullptr;
        uint16_t*   vals = nullptr;
        int8_t*     k_codes = nullptr;
        uint16_t*   k_scales = nullptr;
        int8_t*     v_codes = nullptr;
        uint16_t*   v_scales = nullptr;
        block_q4_0* k_q4 = nullptr;
        block_q4_0* v_q4 = nullptr;
    };

    bool basinkv_on() const { return opt_.basinkv; }
    int kv_ring() const { return opt_.kv_resident > 0 && opt_.kv_resident < opt_.max_context ? opt_.kv_resident : 0; }
    int kv_stage_rows() const {
        const int r = kv_ring();
        return r > 0 ? (r < kKvStageRows ? r : kKvStageRows) : 0;
    }
    bool codes_read() const { return opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kQ4_0; }
    bool is_rk4v4() const { return opt_.kv_format == KvFmt::kRk4v4; }
    int mtp_kv_ring() const;
    int layer_kv_ring(int il) const;
    int block_kv_ring(const Block& B) const;
    int qsa_top_blocks(int idx_block) const { return idx_block > 0 ? idx_top_k_ / idx_block : 0; }
    int qsa_dense_limit(int idx_block) const { return idx_block > 0 ? (qsa_top_blocks(idx_block) + 1) * idx_block - 1 : 0; }

    GrWeights load_gr(int il, const char* prefix, bool need_inject);
    Dev load_hc_norm(const TensorInfo* t, const std::string& name);
    void gr_read(const GrWeights& w, const float* r_in, float* out_mixed, void* out_xq, float* out_inj, int n,
                 bool need_mixed_i8m = true, bool skip_mixed_f32 = false);
    void gr_read_after_write(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                             float* out_mixed, void* out_xq, float* out_inj, int n, bool need_mixed_i8m = true,
                             bool skip_mixed_f32 = false, bool block_out_is_f16 = false);
    void gr_finish(const GrWeights& w, bool q_first, float* out_mixed, void* out_xq, float* out_inj, int n,
                   const void* first_i8m = nullptr, bool xn_is_f16 = false, bool need_mixed_i8m = true,
                   bool skip_mixed_f32 = false);

    void prepare_ple(const int32_t* tokens, int n, bool async_stream, bool direct_metal = false);
    void ple(Block& B, int n);
    void gdn(Block& B, int n);
    void attn(Block& B, int il, int64_t pos, int n);
    void attn_rows(Block& B, int il, int n);
    void attn_store(Block& B, int64_t pos, int n, bool kv_proj_done = false);
    void idx_store_pool(Block& B, int64_t pos, int n);
    bool lin_mixed(const Dev* const* ws, float* const* ys, int count, int n);
    void start_ple_warmer();
    void stop_ple_warmer();
    void store_ring(Block& B, int64_t pos, int n, const float* ks, const float* vs);
    void attn_run_stream(Block& B, int il, int64_t pos, int n);
    void attn_stream_dense(Block& B, int il, int64_t pos, int n, const float* q, float* out);
    void attn_stream_qsa(Block& B, int il, int64_t pos, int n, const float* q, float* out,
                         const float* idx_q = nullptr, const void* idx_pool = nullptr);
    void attn_basinkv(Block& B, int il, int64_t pos, int n);
    void attn_basinkv_exact(Block& B, int64_t pos, int n, const float* q, float* out);
    void attn_piece(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                    bool whole, float* out, float* ml_out, bool fd);
    void start_kv_stage_dma(const Block& B, int buf, int64_t row0, int m, bool wait_store = false);
    bool hot_ring_direct(const Block& B, int64_t pos, int n) const;
    static bool uva_qsa_enabled();
    bool uva_qsa_direct(const Block& B) const;
    static int mtp_kv_window();
    bool is_mtp_block(const Block& B) const;
    bool mtp_ring_window_active(const Block& B) const;
    void flush_block_to_host(Block& B, int64_t upto);
    void sync_hot_ring(int64_t pos);
    void turn_of(int64_t row, int32_t* thw) const;
    const int32_t* turns(int64_t pos, int n, int64_t* first);
    const int32_t* block_turns(int64_t pos, int n, int idx_block);
    void draft_input_q4(const int32_t* tokens, int64_t row, const float* h, int n, bool synced_metal = false);
    void flush_df2_pending();
    void upload_df2_ring(int64_t pos0, int64_t n);
    bool fuse_sh_gate(const Layer& L, int il, int n) const;

    std::vector<Block> blocks_;
    std::vector<bool> rec_layers_;
    std::vector<int> compress_ratios_;
    GrWeights out_hc_;
    GrWeights d_hc_head_;

    // Hyper-connection geometry
    int hc_ = 4, hc_lr_ = 256, hc_dim_ = 0;

    // Attention & QSA indexer geometry
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    // opt-in Q4_0 draft LM head (STRATA_DRAFT_HEAD_Q4, default 1; =0 keeps the native head)
    void* mtp_head_q4_ = nullptr;
    void* mtp_head_q4_act_ = nullptr;
    int32_t* mtp_dvocab_ = nullptr;
    int mtp_head_rows_ = 0;
    void* mtp_head_q4_full_ = nullptr;     // TP=2 Rank-0 full 80K Q4 Split-2/2 head for T>0 lossless spec_reject
    int32_t* mtp_dvocab_full_ = nullptr;   // TP=2 Rank-0 full 80K vocab map
    int mtp_full_rows_ = 0;
    bool draft_head_q4_ = false;
    bool mtp_head_split22_ = false;
    float theta_scale_ = 0.f, attn_scale_ = 0.f;
    int sections_ = 1;
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0;
    int qsa_sel_cap_ = 0;

    // GDN geometry
    int s_dim_ = 0, k_heads_ = 0, v_heads_ = 0, d_inner_ = 0, conv_dim_ = 0;
    int n_gdn_ = 0, n_attn_ = 0, n_qsa_ = 0;
    size_t kv_rs_ = 0;
    size_t extra_bytes_ = 0;
    size_t ple_extra_off_ = 0;
    GdnMmaControl gdn_mma_;
    int chunk_ = 1;

    // PLE geometry & host mmap table
    bool has_ple_ = false;
    int ple_layer_ = -1;
    int ple_ngram_ = 3, ple_per_gram_ = 8, ple_n_heads_ = 0, ple_head_dim_ = 0, ple_dim_ = 0;
    int ple_conv_k_ = 4, ple_dil_ = 3, ple_hist_len_ = 9;
    int32_t ple_eos_ = 0, ple_img_ = 0;
    std::vector<uint64_t> ple_mult_, ple_offsets_, ple_vocab_sizes_;
    const uint8_t* ple_table_ = nullptr;
    uint32_t ple_type_ = 0;
    size_t ple_row_bytes_ = 0;
    uint64_t ple_table_rows_ = 0;
    std::vector<std::array<int32_t, kPleRing>> ple_ring_;
    std::vector<int64_t> ple_idx_;
    float* h_ple_emb_ = nullptr;   ///< pinned [rows_, ple_dim_]
    void* ple_stream_ = nullptr;
    void* ev_ple_ = nullptr;
    void* ev_ple_used_ = nullptr;
    int ple_prepared_rows_ = 0;
    bool ple_inflight_ = false;
    bool ple_wait_needed_ = false;
    bool ple_used_pending_ = false;
    bool gr_deferred_write_ = false;
    bool gr_deferred_moe_persistent_ = false;
    bool gr_deferred_moe_det_ = false;
    std::atomic<bool> ple_warm_stop_{false};
    std::thread ple_warmer_;
    int prev_b6_rows_ = -1;

    // Image rotary axes
    int32_t* axes_ = nullptr;
    int32_t* blk_axes_ = nullptr;
    std::vector<int32_t> h_axes_, h_blk_axes_;
    int64_t axes_pos_ = -1;
    int axes_n_ = 0;
    uint64_t axes_set_ = 0;

    // Device scratch
    float *gr_xn_ = nullptr, *gr_lo_inj_ = nullptr, *gr_lo_ = nullptr, *gr_gate_ = nullptr;
    float *gr_inj_attn_ = nullptr, *gr_inj_ffn_ = nullptr;
    unsigned* gr_q8_cnt_ = nullptr;
    void* gr_lo_q8_ = nullptr;
    float *ple_emb_ = nullptr, *ple_k_ = nullptr, *ple_v_ = nullptr, *ple_gated_ = nullptr, *ple_conv_in_ = nullptr;
    float *qkv_gate_ = nullptr, *proj_ = nullptr, *qkv_ = nullptr, *z_ = nullptr;
    float *beta_alpha_ = nullptr, *alpha_ = nullptr, *beta_ = nullptr, *gated_ = nullptr;
    float *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr;
    float *idx_qraw_ = nullptr, *idx_q_ = nullptr, *idx_kraw_ = nullptr;
    int32_t *qsa_sel_ids_ = nullptr, *qsa_sel_count_ = nullptr;
    void* qsa_topk_ws_ = nullptr;
    // P3 QSA-PA: single FP16 pool scratch reused across all QSA layers (STRATA_POLY_QSA_PA)
    uint16_t *qsa_pa_k_ = nullptr, *qsa_pa_v_ = nullptr;
    int32_t *qsa_pa_page_ = nullptr, *qsa_pa_steps_ = nullptr;
    int qsa_pa_cells_ = 0;
    float *score_ = nullptr, *awork_ = nullptr, *q8w_ = nullptr, *sg_ = nullptr;
    size_t score_floats_ = 0, work_halves_ = 0;
    bool fattn_ = false, fdec_ = false;
    bool want_ao_f16_ = false, ao_is_f16_ = false;
    int64_t fdec_from_ = 0;

    // --kv-resident streaming state
    KvStage kv_stage_[2];
    void* kv_stream_ = nullptr;
    void* kv_ev_[2] = {nullptr, nullptr};
    void* kv_use_ev_[2] = {nullptr, nullptr};
    void* kv_store_ev_ = nullptr;
    int prefetched_il_ = -1;
    int prefetched_m_ = 0;
    float* part_out_ = nullptr;
    float* part_ml_ = nullptr;
    block_q4_0* q4_stage_k_ = nullptr;
    block_q4_0* q4_stage_v_ = nullptr;
    int q4_stage_srows_ = 0;
    int32_t* h_sel_ids_ = nullptr;
    int32_t* h_sel_count_ = nullptr;
    void* h_qsa_k_ = nullptr;
    void* h_qsa_v_ = nullptr;
    void* h_qsa_ks_ = nullptr;
    void* h_qsa_vs_ = nullptr;

    // Shale v0.6 / Wave C1 512K-1M: Split-Plane INT8 / FP16 idx_pool + Non-negative FP16 score_ (STRATA_PF_512K_V06)
    bool idx_pool_f16_ = false;
    bool idx_pool_i8_ = false;
    bool score_f16_ = false;
    size_t idx_pool_block_bytes() const {
        if (idx_pool_i8_) return (size_t) idx_dim_ + sizeof(uint16_t);
        return (size_t) idx_dim_ * (idx_pool_f16_ ? sizeof(uint16_t) : sizeof(float));
    }

    int8_t* cold_k_codes_ = nullptr;
    uint16_t* cold_k_scales_ = nullptr;
    int8_t* cold_v_codes_ = nullptr;
    uint16_t* cold_v_scales_ = nullptr;
    int32_t* cold_blk_map_ = nullptr;
    int32_t* cold_blk_list_ = nullptr;
    int32_t* cold_cta_sums_ = nullptr;
    int32_t* cold_total_u_ = nullptr;
    int32_t* h_cold_u_ = nullptr;
    int cold_stage_cap_rows_ = 0;
    int cold_blk_map_cap_ = 0;

    // Shale v0.6 512K Decode: 0-extra-VRAM per-layer GPU cross-step cold-block cache (aliases cold_stage + cold_blk_map_)
    bool dec_cold_cache_ready_ = false;
    bool dec_cold_cache_needs_clear_ = true;
    int64_t dec_cache_max_pos_ = 0;
    int dec_cache_sets_ = 0;
    int dec_cache_ways_ = 0;
    int dec_cache_layer_slots_ = 0;
    int dec_cache_tags_n_ = 0;
    int dec_cache_rr_n_ = 0;
    int32_t* dec_cache_tags_ = nullptr;
    uint32_t* dec_cache_rr_ = nullptr;
    int32_t* dec_cache_miss_blk_ = nullptr;
    int32_t* dec_cache_miss_slot_ = nullptr;
    void maybe_clear_dec_cold_cache(int64_t cur_pos);

    // Opt-in BasinKV sparse KV-cache offload & lookahead prefetch (--basinkv)
    std::unique_ptr<BasinKvPool> basinkv_;
    uint16_t* basin_stage_k_ = nullptr;
    uint16_t* basin_stage_v_ = nullptr;
    int basin_stage_rows_ = 0;
    bool in_keep_replay_ = false;

    // Optional external DFlash2 speculative block drafter (--draft-model / --dflash2)
    // SHALE_V08_TP2_PHASE2D
    std::unique_ptr<DFlash2Drafter> df2_;
    void* df2_tp2_head_ = nullptr;  ///< unsharded raw output.weight owned when TP=2 DFlash2 uses full/prefix head
    std::vector<int> df2_tap_slot_;       ///< legacy mode 0: layer_tail hc_mean(r_) tap slot on il == tap_layer
    std::vector<int> df2_head_tap_slot_;  ///< default mode 1: layer_head gr_read(hc_attn) xn_ tap slot on il == tap_layer + 1
    int df2_tap_mode_ = 1;                ///< STRATA_DF2_TAP_MODE: 1 = gr_read(hc_attn) at il+1 (default), 0 = hc_mean(r_) at il
    float* h_df2_ring_ = nullptr;
    float* d_df2_stage_ = nullptr;
    float* d_df2_backup_ = nullptr;
    void* ev_df2_tap_ = nullptr;
    int64_t df2_pending_pos0_ = 0;
    int df2_pending_n_ = 0;
    int df2_row_off_ = 0;
    bool df2_in_replay_ = false;
    bool df2_ring_dirty_ = false;
    bool df2_active_ = true;   ///< set_df2_active(): off skips the tap/drafter setup, the plain forward
    bool df2_kv_foreign_ = false;
    int64_t df2_kv_max_pos_ = 0;
    int64_t df2_ring_lo_ = 0;
    int64_t df2_ring_hi_ = 0;
    bool full_snaps_ = false;
    bool all_moe_ids_supported_ = false;

    // Shale v0.5 D3: GDN Zero-Snapshot Ping-Pong + Lightweight 0-ULP Replay (STRATA_GDN_V05)
    bool gdn_pp_active_ = false;
    int gdn_active_bank_ = 0;
    int gdn_pp_max_win_ = 0;
    size_t small_snap_ple_n_ = 0;
    size_t small_snap_stride_ = 0;
    float* gdn_s_alt_ = nullptr;
    float* gdn_small_snap_ = nullptr;
    float* gdn_qkv_log_ = nullptr;
    float* gdn_alpha_log_ = nullptr;
    float* gdn_beta_log_ = nullptr;
    float** d_gdn_s_ptrs_[2] = {nullptr, nullptr};
    float** d_small_dst_ptrs_ = nullptr;
    int* d_gdn_bank_ = nullptr;
    int* h_gdn_bank_ = nullptr;
    bool gdn_bank_pending_ = false;
};

}  // namespace strata::poly
