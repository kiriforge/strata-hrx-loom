#pragma once
// Clean-room Dual-Table SuffixDrafter for DFlash-2 hybrid speculative decoding.
// Zero extra VRAM, zero GPU kernels.
// - Table A: prompt 4-grams
// - Table B: generated 4-grams (higher priority) + generated 3-grams (fast-lock)
// - Locked O(1) continuation cursor for multi-block verbatim copies
// - Miss-cooldown hysteresis to prevent noisy 3-gram false positives on prose

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace strata::dflash {

struct SuffixProposal {
  std::vector<int32_t> ids; // ids[0] = anchor_tok, ids[1..width-1] = suffix continuation
  int match_len = 0;        // backward match length in tokens
  int cont_len = 0;         // total continuation tokens available after match
  int draft_len = 0;        // proposed continuation length (width - 1 when valid)
  int tentative_cursor = -1;
  int width = 0;            // bucket width in {0, 1, 2, 4, 8, 16, 32, 64}
  bool from_cursor = false;
  bool from_gen = false;

  bool has_draft() const noexcept {
    return width >= 2 && static_cast<int>(ids.size()) == width;
  }
  explicit operator bool() const noexcept { return has_draft(); }
};

class SuffixDrafter {
public:
  static constexpr int kMinMatch = 4;
  static constexpr int kMaxOcc = 16;
  static constexpr int kMaxOcc3 = 12;
  static constexpr int kMaxWidth = 64;
  static constexpr int kMaxDraft = kMaxWidth - 1;

  void reset(const std::vector<int32_t>& prompt) {
    hist_.clear();
    hist_.reserve(prompt.size() + 2048);
    prompt_index4_.clear();
    gen_index4_.clear();
    gen_index3_.clear();
    gen_start_ = static_cast<int>(prompt.size());
    cursor_pos_ = -1;
    cursor_locked_ = false;
    miss_cooldown_ = 0;
    for (int32_t t : prompt) push_one(t, /*is_gen=*/false);
  }

  void reset(const std::vector<int32_t>& prompt, int32_t first_tok) {
    reset(prompt);
    push_one(first_tok, /*is_gen=*/true);
  }

  void reset_cursor() noexcept {
    cursor_pos_ = -1;
    cursor_locked_ = false;
  }

  void note_suffix_outcome(int accepted_drafts) noexcept {
    if (accepted_drafts >= 1) {
      miss_cooldown_ = 0;
    } else {
      miss_cooldown_ = 2;
    }
  }

  void tick_dflash_round() noexcept {
    if (miss_cooldown_ > 0) --miss_cooldown_;
  }

  size_t history_size() const noexcept { return hist_.size(); }
  int cursor_pos() const noexcept { return cursor_pos_; }
  bool cursor_locked() const noexcept { return cursor_locked_; }
  int miss_cooldown() const noexcept { return miss_cooldown_; }

  static int adaptive_width(int avail_total, int max_width) noexcept {
    const int lim = std::min(std::min(avail_total, max_width), kMaxWidth);
    if (lim >= 64) return 64;
    if (lim >= 32) return 32;
    if (lim >= 16) return 16;
    if (lim >= 8)  return 8;
    if (lim >= 4)  return 4;
    if (lim >= 2)  return 2;
    if (lim >= 1)  return 1;
    return 0;
  }

  // Strictly read-only suffix lookup using hist_.back() as anchor.
  // When exact_width=true, returns exact clamped width (up to min(1 + cont_len, max_width, kMaxWidth))
  // instead of rounding down to a power-of-two bucket.
  SuffixProposal peek(int max_width = kMaxWidth, bool exact_width = false) const {
    SuffixProposal prop;
    const int n = static_cast<int>(hist_.size());
    if (n <= 0 || max_width <= 0) return prop;

    const int32_t anchor_tok = hist_[static_cast<size_t>(n - 1)];
    if (max_width == 1) {
      prop.ids.push_back(anchor_tok);
      prop.width = 1;
      return prop;
    }

    int best_end = -1;
    int best_len = 0;
    int best_cont = 0;
    bool from_cur = false;
    bool from_gen = false;
    if (!find_best_match(max_width, best_end, best_len, best_cont, from_cur, from_gen)) {
      return prop;
    }

    const int w = exact_width ? std::min(std::min(1 + best_cont, max_width), kMaxWidth)
                              : adaptive_width(1 + best_cont, max_width);
    if (w < 2) return prop;

    prop.match_len = best_len;
    prop.cont_len = best_cont;
    prop.draft_len = w - 1;
    prop.tentative_cursor = best_end;
    prop.width = w;
    prop.from_cursor = from_cur;
    prop.from_gen = from_gen;
    prop.ids.resize(static_cast<size_t>(w));
    prop.ids[0] = anchor_tok;
    for (int i = 1; i < w; ++i) {
      prop.ids[static_cast<size_t>(i)] = hist_[static_cast<size_t>(best_end + i)];
    }
    return prop;
  }

  SuffixProposal peek(int32_t anchor_tok, int max_width, bool exact_width = false) const {
    if (hist_.empty() || hist_.back() != anchor_tok) return SuffixProposal{};
    return peek(max_width, exact_width);
  }

  SuffixProposal peek_exact(int max_width = kMaxWidth) const {
    return peek(max_width, /*exact_width=*/true);
  }

  SuffixProposal peek_exact(int32_t anchor_tok, int max_width) const {
    return peek(anchor_tok, max_width, /*exact_width=*/true);
  }

  // Commit newly verified tokens into Table B and update continuation cursor.
  void commit(int n_committed, const int32_t* committed_ids, int next_cursor = -1) {
    if (committed_ids && n_committed > 0) {
      for (int i = 0; i < n_committed; ++i) {
        push_one(committed_ids[i], /*is_gen=*/true);
      }
    }
    const int n = static_cast<int>(hist_.size());
    if (next_cursor >= 0 && next_cursor < n - 1 &&
        hist_[static_cast<size_t>(next_cursor)] == hist_[static_cast<size_t>(n - 1)]) {
      cursor_pos_ = next_cursor;
      cursor_locked_ = true;
    } else {
      cursor_pos_ = -1;
      cursor_locked_ = false;
    }
  }

private:
  void scan_occs(const std::vector<int>& occs, int n, int min_m, int min_cont, int cap_draft,
                 bool is_gen_table, int& best_end, int& best_len, int& best_cont,
                 int& best_score, bool& best_from_gen) const {
    for (int idx = static_cast<int>(occs.size()) - 1; idx >= 0; --idx) {
      const int end_p = occs[static_cast<size_t>(idx)];
      if (end_p >= n - 1) continue;
      const int avail_cont = (n - 1) - end_p;
      if (avail_cont < min_cont) continue;
      int mlen = 0;
      while (mlen < 64 && end_p - mlen >= 0 && n - 1 - mlen >= 0 &&
             hist_[static_cast<size_t>(end_p - mlen)] == hist_[static_cast<size_t>(n - 1 - mlen)]) {
        ++mlen;
      }
      if (mlen < min_m) continue;
      const int eff_d = std::min(avail_cont, cap_draft);
      const int score = mlen * 256 + (is_gen_table ? 128 : 0) + eff_d;
      if (score > best_score) {
        best_score = score;
        best_len = mlen;
        best_end = end_p;
        best_cont = avail_cont;
        best_from_gen = is_gen_table;
      }
    }
  }

  bool find_best_match(int max_width, int& best_end, int& best_len, int& best_cont,
                       bool& from_cur, bool& from_gen) const {
    const int n = static_cast<int>(hist_.size());
    if (n < 4 || max_width < 2) return false;
    const int32_t anchor_tok = hist_[static_cast<size_t>(n - 1)];

    // 1) Locked O(1) cursor (bypasses cooldown).
    // If remaining continuation shrinks below kMinMatch, still probe Table A/B below
    // so a longer match can take over while keeping the cursor match as fallback.
    bool has_cur_fallback = false;
    int cur_end = -1;
    int cur_len = 0;
    int cur_cont = 0;
    bool cur_gen = false;
    if (cursor_locked_ && cursor_pos_ >= 0 && cursor_pos_ < n - 1 &&
        hist_[static_cast<size_t>(cursor_pos_)] == anchor_tok) {
      const int avail_cont = (n - 1) - cursor_pos_;
      if (avail_cont >= 1) {
        int mlen = 0;
        while (mlen < 64 && cursor_pos_ - mlen >= 0 && n - 1 - mlen >= 0 &&
               hist_[static_cast<size_t>(cursor_pos_ - mlen)] == hist_[static_cast<size_t>(n - 1 - mlen)]) {
          ++mlen;
        }
        if (avail_cont >= kMinMatch) {
          best_end = cursor_pos_;
          best_len = std::max(mlen, kMinMatch);
          best_cont = avail_cont;
          from_cur = true;
          from_gen = (cursor_pos_ >= gen_start_);
          return true;
        }
        has_cur_fallback = true;
        cur_end = cursor_pos_;
        cur_len = std::max(mlen, kMinMatch);
        cur_cont = avail_cont;
        cur_gen = (cursor_pos_ >= gen_start_);
      }
    }

    const int cap_draft = std::min(std::max(0, max_width - 1), kMaxDraft);
    int local_end = -1;
    int local_len = 0;
    int local_cont = 0;
    int local_score = -1;
    bool local_gen = false;

    // 2) Dual-Table 4-gram search: Table B (gen) > Table A (prompt).
    if (n >= kMinMatch + 1) {
      const uint64_t key4 = gram4_key(hist_[static_cast<size_t>(n - 4)],
                                      hist_[static_cast<size_t>(n - 3)],
                                      hist_[static_cast<size_t>(n - 2)],
                                      hist_[static_cast<size_t>(n - 1)]);
      auto it_g4 = gen_index4_.find(key4);
      if (it_g4 != gen_index4_.end()) {
        scan_occs(it_g4->second, n, kMinMatch, kMinMatch, cap_draft, true,
                  local_end, local_len, local_cont, local_score, local_gen);
      }
      auto it_p4 = prompt_index4_.find(key4);
      if (it_p4 != prompt_index4_.end()) {
        scan_occs(it_p4->second, n, kMinMatch, kMinMatch, cap_draft, false,
                  local_end, local_len, local_cont, local_score, local_gen);
      }
    }

    // 3) Table B 3-gram fast-lock when no 4-gram hit and not in cooldown.
    if (local_end < 0 && miss_cooldown_ == 0 && (n - gen_start_) >= 8 && n >= 4) {
      const uint64_t key3 = gram3_key(hist_[static_cast<size_t>(n - 3)],
                                      hist_[static_cast<size_t>(n - 2)],
                                      hist_[static_cast<size_t>(n - 1)]);
      auto it_g3 = gen_index3_.find(key3);
      if (it_g3 != gen_index3_.end()) {
        scan_occs(it_g3->second, n, 3, 7, cap_draft, true,
                  local_end, local_len, local_cont, local_score, local_gen);
      }
    }

    const bool table_ok = (local_end >= 0) && !(miss_cooldown_ > 0 && local_len < 5);
    if (table_ok && (!has_cur_fallback || local_cont > cur_cont)) {
      best_end = local_end;
      best_len = local_len;
      best_cont = local_cont;
      from_cur = false;
      from_gen = local_gen;
      return true;
    }
    if (has_cur_fallback) {
      best_end = cur_end;
      best_len = cur_len;
      best_cont = cur_cont;
      from_cur = true;
      from_gen = cur_gen;
      return true;
    }
    return false;
  }

  static uint64_t gram3_key(int32_t a, int32_t b, int32_t c) noexcept {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL);
    h = (h * 0x94d049bb133111ebULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(c));
    return h ^ (h >> 32);
  }

  static uint64_t gram4_key(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL);
    h = (h * 0x94d049bb133111ebULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(c));
    h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(d));
    return h ^ (h >> 32);
  }

  void push_one(int32_t t, bool is_gen) {
    const int pos = static_cast<int>(hist_.size());
    hist_.push_back(t);
    if (pos >= 3) {
      const uint64_t key4 = gram4_key(hist_[static_cast<size_t>(pos - 3)],
                                      hist_[static_cast<size_t>(pos - 2)],
                                      hist_[static_cast<size_t>(pos - 1)],
                                      hist_[static_cast<size_t>(pos)]);
      auto& v = is_gen ? gen_index4_[key4] : prompt_index4_[key4];
      if (static_cast<int>(v.size()) >= kMaxOcc) v.erase(v.begin());
      v.push_back(pos);
    }
    if (is_gen && pos >= 2 && pos >= gen_start_ + 2) {
      const uint64_t key3 = gram3_key(hist_[static_cast<size_t>(pos - 2)],
                                      hist_[static_cast<size_t>(pos - 1)],
                                      hist_[static_cast<size_t>(pos)]);
      auto& v3 = gen_index3_[key3];
      if (static_cast<int>(v3.size()) >= kMaxOcc3) v3.erase(v3.begin());
      v3.push_back(pos);
    }
  }

  std::vector<int32_t> hist_;
  std::unordered_map<uint64_t, std::vector<int>> prompt_index4_;
  std::unordered_map<uint64_t, std::vector<int>> gen_index4_;
  std::unordered_map<uint64_t, std::vector<int>> gen_index3_;
  int gen_start_ = 0;
  int cursor_pos_ = -1;
  bool cursor_locked_ = false;
  int miss_cooldown_ = 0;
};

} // namespace strata::dflash
