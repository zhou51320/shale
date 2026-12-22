// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>

namespace strata::spec {

namespace {
inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

inline uint32_t hash3_at(const int32_t* h, size_t end, size_t mask) {
    uint64_t x = (uint32_t) h[end - 2] * 0x9E3779B97F4A7C15ull;
    x ^= (uint32_t) h[end - 1] * 0xBF58476D1CE4E5B9ull;
    x ^= (uint32_t) h[end]     * 0x94D049BB133111EBull;
    return (uint32_t) (mix64(x) & mask);
}

inline uint32_t hash6_at(const int32_t* h, size_t end, size_t mask) {
    uint64_t x = (uint32_t) h[end - 5] * 0x9E3779B97F4A7C15ull;
    x ^= (uint32_t) h[end - 4] * 0xBF58476D1CE4E5B9ull;
    x ^= (uint32_t) h[end - 3] * 0x94D049BB133111EBull;
    x = mix64(x);
    x ^= (uint32_t) h[end - 2] * 0x517CC1B727220A95ull;
    x ^= (uint32_t) h[end - 1] * 0x2545F4914F6CDD1Dull;
    x ^= (uint32_t) h[end]     * 0x9E3779B97F4A7C15ull;
    return (uint32_t) (mix64(x) & mask);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(std::max(3, min_match), max_match)) {
    // Full 1<<20 buckets for real inference contexts (>= 64K), scaled down for tiny unit-test instances.
    constexpr size_t kMaxBuckets = size_t(1) << 20;
    size_t cap = size_t(1) << 10;
    if (capacity_tokens >= (size_t(1) << 16)) {
        cap = kMaxBuckets;
    } else {
        const size_t target = std::min(kMaxBuckets, capacity_tokens * 2);
        while (cap < target) cap <<= 1;
    }
    head3_.assign(cap, kInvalid);
    head6_.assign(cap, kInvalid);
    epoch3_.assign(cap, uint16_t(0));
    epoch6_.assign(cap, uint16_t(0));
    mask_ = cap - 1;
    epoch_ = 1;
    const size_t init_res = std::min<size_t>(capacity_tokens, 4096);
    hist_.reserve(init_res);
    prev3_.reserve(init_res);
    prev6_.reserve(init_res);
}

void SuffixDrafter::bump_epoch() {
    ++epoch_;
    if (epoch_ == 0) {
        std::fill(epoch3_.begin(), epoch3_.end(), uint16_t(0));
        std::fill(epoch6_.begin(), epoch6_.end(), uint16_t(0));
        epoch_ = 1;
    }
}

void SuffixDrafter::reset() {
    hist_.clear();
    prev3_.clear();
    prev6_.clear();
    bump_epoch();
    cursor_ = kInvalid;
    cursor_match_ = 0;
    cursor_age_ = 0;
    last_match_ = 0;
    last_cursor_hit_ = false;
}

void SuffixDrafter::set_cursor_enabled(bool on) {
    cursor_enabled_ = on;
    if (!on) {
        cursor_ = kInvalid;
        cursor_match_ = 0;
        cursor_age_ = 0;
        last_cursor_hit_ = false;
    }
}

void SuffixDrafter::truncate(size_t new_len) {
    const size_t old_len = hist_.size();
    if (new_len >= old_len) return;
    cursor_ = kInvalid;
    cursor_match_ = 0;
    cursor_age_ = 0;
    last_match_ = 0;
    last_cursor_hit_ = false;
    if (new_len == 0) {
        reset();
        return;
    }
    const size_t removed = old_len - new_len;
    if (removed <= new_len) {
        // Exact reverse unlink in O(removed): every index > new_len-1 was pushed in strictly ascending order,
        // so walking backwards restores every touched bucket head to its exact pre-push predecessor.
        const int32_t* h = hist_.data();
        for (size_t end = old_len; end-- > new_len;) {
            if (end >= (size_t) kInvalid) continue;
            if (end >= 5) {
                const uint32_t b6 = hash6_at(h, end, mask_);
                if (epoch6_[b6] == epoch_ && head6_[b6] == (uint32_t) end) head6_[b6] = prev6_[end];
            }
            if (end >= 2) {
                const uint32_t b3 = hash3_at(h, end, mask_);
                if (epoch3_[b3] == epoch_ && head3_[b3] == (uint32_t) end) head3_[b3] = prev3_[end];
            }
        }
        hist_.resize(new_len);
        prev3_.resize(new_len);
        prev6_.resize(new_len);
    } else {
        // Cheaper to O(1) bump epoch and re-index the small kept prefix in O(new_len).
        bump_epoch();
        hist_.resize(new_len);
        prev3_.assign(new_len, kInvalid);
        prev6_.assign(new_len, kInvalid);
        const int32_t* h = hist_.data();
        for (size_t end = 2; end < new_len && end < (size_t) kInvalid; ++end) {
            const uint32_t b3 = hash3_at(h, end, mask_);
            prev3_[end] = (epoch3_[b3] == epoch_) ? head3_[b3] : kInvalid;
            head3_[b3] = (uint32_t) end;
            epoch3_[b3] = epoch_;
            if (end >= 5) {
                const uint32_t b6 = hash6_at(h, end, mask_);
                prev6_[end] = (epoch6_[b6] == epoch_) ? head6_[b6] : kInvalid;
                head6_[b6] = (uint32_t) end;
                epoch6_[b6] = epoch_;
            }
        }
    }
}

void SuffixDrafter::sync_history(const int32_t* tokens, size_t n) {
    size_t lcp = 0;
    const size_t lim = std::min(hist_.size(), n);
    const int32_t* h = hist_.data();
    while (lcp < lim && h[lcp] == tokens[lcp]) ++lcp;
    if (lcp < hist_.size()) {
        truncate(lcp);
    } else {
        cursor_ = kInvalid;
        cursor_match_ = 0;
        cursor_age_ = 0;
        last_match_ = 0;
        last_cursor_hit_ = false;
    }
    if (n > lcp) append(tokens + lcp, n - lcp);
}

void SuffixDrafter::push_one(int32_t token) {
    const size_t end = hist_.size();
    if (cursor_enabled_ && cursor_ != kInvalid) {
        if ((size_t) cursor_ + 1 < end && hist_[(size_t) cursor_ + 1] == token) {
            ++cursor_;
            ++cursor_age_;
            if (cursor_match_ < max_match_) ++cursor_match_;
        } else {
            cursor_ = kInvalid;
            cursor_match_ = 0;
            cursor_age_ = 0;
        }
    }
    hist_.push_back(token);
    prev3_.push_back(kInvalid);
    prev6_.push_back(kInvalid);
    if (end >= (size_t) kInvalid) return;

    const int32_t* h = hist_.data();
    if (end >= 2) {
        const uint32_t b3 = hash3_at(h, end, mask_);
        prev3_[end] = (epoch3_[b3] == epoch_) ? head3_[b3] : kInvalid;
        head3_[b3] = (uint32_t) end;
        epoch3_[b3] = epoch_;
    }
    if (end >= 5) {
        const uint32_t b6 = hash6_at(h, end, mask_);
        prev6_[end] = (epoch6_[b6] == epoch_) ? head6_[b6] : kInvalid;
        head6_[b6] = (uint32_t) end;
        epoch6_[b6] = epoch_;
    }
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    if (n == 0) return;
    if (n > 1) {
        const size_t want = hist_.size() + n;
        if (want > hist_.capacity()) {
            hist_.reserve(want);
            prev3_.reserve(want);
            prev6_.reserve(want);
        }
    }
    for (size_t i = 0; i < n; ++i) push_one(tokens[i]);
}

int SuffixDrafter::propose_impl(int max_k, int32_t* out, bool allow_cursor) {
    last_match_ = 0;
    last_cursor_hit_ = false;
    const size_t n = hist_.size();
    if (n <= (size_t) min_match_ || max_k <= 0) {
        if (allow_cursor) {
            cursor_ = kInvalid;
            cursor_match_ = 0;
            cursor_age_ = 0;
        }
        return 0;
    }
    const size_t cur = n - 1;
    const int32_t* h = hist_.data();

    // 1. O(1) active cursor continuation: zero hashing, zero pointer chasing on verbatim code/doc copies.
    if (allow_cursor && cursor_enabled_ && cursor_ != kInvalid && cursor_age_ > 0 &&
        (size_t) cursor_ < cur && cursor_match_ >= min_match_) {
        last_match_ = cursor_match_;
        last_cursor_hit_ = true;
        int k = 0;
        for (size_t q = (size_t) cursor_ + 1; q <= cur && k < max_k; ++q) out[k++] = h[q];
        return k;
    }

    const size_t indexed_len = prev3_.size();
    size_t best_end = 0;
    int best_len = 0;

    // 2. Primary 6-gram flat linked-hash probe (near-zero collisions even at 1M context, max 24 probes).
    if (cur >= 6 && indexed_len > 5) {
        const uint32_t b6 = hash6_at(h, cur, mask_);
        if (epoch6_[b6] == epoch_) {
            uint32_t p = head6_[b6];
            while (p != kInvalid && (size_t) p >= cur) {
                p = ((size_t) p < indexed_len) ? prev6_[p] : kInvalid;
            }
            for (int probes = 0; p != kInvalid && probes < kMaxProbe6; ++probes) {
                if ((size_t) p >= indexed_len) break;
                if (p >= 5 &&
                    h[p]     == h[cur]     && h[p - 1] == h[cur - 1] &&
                    h[p - 2] == h[cur - 2] && h[p - 3] == h[cur - 3] &&
                    h[p - 4] == h[cur - 4] && h[p - 5] == h[cur - 5]) {
                    int len = 6;
                    const int lim = std::min(max_match_, (int) p + 1);
                    while (len < lim && h[p - len] == h[cur - len]) ++len;
                    if (len > best_len) {
                        best_len = len;
                        best_end = p;
                        if (best_len >= max_match_) break;
                    }
                }
                const uint32_t nxt = prev6_[p];
                if (nxt >= p) break;
                p = nxt;
            }
        }
    }

    // 3. Fallback 3-gram flat linked-hash probe (compatible with --lookup 3..5, max 32 probes).
    if (best_len < min_match_ && min_match_ < 6 && indexed_len > 2) {
        const uint32_t b3 = hash3_at(h, cur, mask_);
        if (epoch3_[b3] == epoch_) {
            uint32_t p = head3_[b3];
            while (p != kInvalid && (size_t) p >= cur) {
                p = ((size_t) p < indexed_len) ? prev3_[p] : kInvalid;
            }
            for (int probes = 0; p != kInvalid && probes < kMaxProbe3; ++probes) {
                if ((size_t) p >= indexed_len) break;
                if (p >= 2 &&
                    h[p] == h[cur] && h[p - 1] == h[cur - 1] && h[p - 2] == h[cur - 2]) {
                    int len = 3;
                    const int lim = std::min(max_match_, (int) p + 1);
                    while (len < lim && h[p - len] == h[cur - len]) ++len;
                    if (len > best_len) {
                        best_len = len;
                        best_end = p;
                        if (best_len >= max_match_) break;
                    }
                }
                const uint32_t nxt = prev3_[p];
                if (nxt >= p) break;
                p = nxt;
            }
        }
    }

    if (best_len < min_match_) {
        if (allow_cursor) {
            cursor_ = kInvalid;
            cursor_match_ = 0;
            cursor_age_ = 0;
        }
        return 0;
    }

    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = h[q];
    if (allow_cursor && cursor_enabled_ && best_end < (size_t) kInvalid) {
        cursor_ = (uint32_t) best_end;
        cursor_match_ = best_len;
        cursor_age_ = 0;
    }
    return k;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    return propose_impl(max_k, out, /*allow_cursor=*/true);
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's n-grams only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose_impl(max_k, out, /*allow_cursor=*/false);
    hist_.resize(n0);
    return k;
}

}  // namespace strata::spec
