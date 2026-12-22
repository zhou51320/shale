// include/strata/spec/suffix_drafter.hpp - plan v0.3 P6 + Wave A3: zero-latency 1M two-level suffix-cursor drafter.
//
// Proposes the tokens that followed an earlier occurrence of the sequence's current suffix: when the output quotes
// its input (edits, refactors, repeated code, tool-call echoes) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model weights, 0 B GPU VRAM, and costs microseconds even at 1M context.
//
// Wave A3 Index (Flat Linked-Hash 6-gram + 3-gram + O(1) Cursor Continuation):
//   - Fixed compact hash heads (`head6_` + `head3_`, 1<<20 buckets at long context) with uint16_t epoch stamps for
//     O(1) zero-fill reset (<1 us) and incremental LCP prefix sync (`sync_history()`, <10 us on multi-turn resume).
//   - Flat per-token predecessor chains (`prev6_` / `prev3_`, allocated only as tokens are pushed: ~24 MiB total at 1M
//     tokens vs. 96-128 MiB for the legacy 4-way open-addressing table).
//   - Lookup order: O(1) active cursor continuation -> 6-gram chain (max 24 probes) -> 3-gram chain (max 32 probes).
//   - Exact `truncate()` unlinking guarantees chains never reference out-of-bounds or future tokens.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 4;   // retained for API compatibility
    static constexpr uint32_t kInvalid = 0xFFFFFFFFu;
    static constexpr int kMaxProbe6 = 24;
    static constexpr int kMaxProbe3 = 32;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    /// O(1) epoch-stamped clear (no table fill).
    void reset();
    /// Truncate history to `new_len` with exact hash-chain unlinking (never leaves stale nodes >= new_len).
    void truncate(size_t new_len);
    /// Incremental prefix sync: keeps the longest common prefix with `tokens[0..n)` and appends only the delta.
    void sync_history(const int32_t* tokens, size_t n);

    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// --lookup-chain: as propose(), for the history followed by `extra` (the draft head's proposal for the next
    /// tokens), so the lookup continues where those drafts end. The history itself is unchanged; the extra tokens are
    /// only part of the suffix being matched and may be read back as part of a periodic continuation.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    /// Toggle O(1) active edit cursor continuation (default on; set false for STRATA_SUFFIX_CURSOR=0 A/B).
    void set_cursor_enabled(bool on);
    bool cursor_enabled() const { return cursor_enabled_; }
    /// True if the last propose() hit the active O(1) cursor continuation.
    bool last_cursor_hit() const { return last_cursor_hit_; }

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    void bump_epoch();
    void push_one(int32_t token);
    int propose_impl(int max_k, int32_t* out, bool allow_cursor);

    int min_match_, max_match_;
    std::vector<int32_t> hist_;
    std::vector<uint32_t> prev3_;
    std::vector<uint32_t> prev6_;
    std::vector<uint32_t> head3_;
    std::vector<uint32_t> head6_;
    std::vector<uint16_t> epoch3_;
    std::vector<uint16_t> epoch6_;
    size_t mask_ = 0;
    uint16_t epoch_ = 1;
    uint32_t cursor_ = kInvalid;
    int cursor_match_ = 0;
    int cursor_age_ = 0;
    bool cursor_enabled_ = true;
    bool last_cursor_hit_ = false;
    int last_match_ = 0;
};

}  // namespace strata::spec
