#pragma once
// Clean-room Dual-Table SuffixDrafter + optional online SAM Decoding
// (Suffix Automaton O(1) amortized longest-match) for DFlash-2 hybrid
// speculative decoding. Zero extra VRAM, zero GPU kernels.
// - Table A: prompt 4-grams
// - Table B: generated 4-grams (higher priority) + generated 3-grams (fast-lock)
// - Online SAM (STRATA_HRX_SUFFIX_SAM, default 1): flat-vector automaton
//   tracking arbitrary-length matches past kMaxOcc=16 and the 64-tok cap
// - Locked O(1) continuation cursor for multi-block verbatim copies
// - Miss-cooldown hysteresis to prevent noisy 3-gram false positives on prose

#include <algorithm>
#include <cstdint>
#include <cstdlib>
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
  bool from_sam = false;

  bool has_draft() const noexcept {
    return width >= 2 && static_cast<int>(ids.size()) == width;
  }
  explicit operator bool() const noexcept { return has_draft(); }
};

class SuffixDrafter {
public:
  static constexpr int kMinMatch = 4;
  static constexpr int kSamMinMatch = 3;
  static constexpr int kMaxOcc = 16;
  static constexpr int kMaxOcc3 = 12;
  static constexpr int kMaxWidth = 64;
  static constexpr int kMaxDraft = kMaxWidth - 1;
  static constexpr int kMaxSamTokens = 65536;
  static constexpr int kMaxSamStates = kMaxSamTokens * 2;
  static constexpr int kMaxSamEdges = kMaxSamTokens * 3 + 16;
  static constexpr int kSamLinkWalkLimit = 16;
  static constexpr size_t kSamInitTransCap = 1024;

  SuffixDrafter() : sam_enabled_(read_env_sam_enabled()) {}

  void set_sam_enabled(bool enabled) noexcept { sam_enabled_ = enabled; }
  bool sam_enabled() const noexcept { return sam_enabled_; }
  bool sam_active() const noexcept { return sam_active_; }
  size_t sam_state_count() const noexcept { return sam_nodes_.size(); }
  int sam_last_match_len() const noexcept { return sam_best_len_; }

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
    reset_sam(prompt.size() + 2048);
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
    bool from_sam = false;
    if (!find_best_match(max_width, best_end, best_len, best_cont, from_cur, from_gen, from_sam)) {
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
    prop.from_sam = from_sam;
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
  struct SamEdge {
    int32_t tok = 0;
    int32_t to = -1;
    int32_t next = -1;
  };

  struct SamNode {
    int32_t len = 0;
    int32_t link = -1;
    int32_t first_pos = -1;
    int32_t gen_first_pos = -1;
    int32_t head_edge = -1;
  };

  struct SamTransEntry {
    uint64_t key = 0;
    int32_t edge = -1; // -1 means empty slot
  };

  static bool read_env_sam_enabled() noexcept {
    const char* v = std::getenv("STRATA_HRX_SUFFIX_SAM");
    if (!v || !v[0]) return true;
    // Accept explicit falsey strings to disable SAM for A/B testing.
    if (v[0] == '0' && v[1] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
      for (int i = 0;; ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
        if (ca == '\0') return true;
      }
    };
    if (eq_ci(v, "false") || eq_ci(v, "off") || eq_ci(v, "no")) return false;
    return true;
  }

  static uint64_t make_edge_key(int32_t state, int32_t tok) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(state)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(tok));
  }

  static uint64_t mix_edge_key(uint64_t k) noexcept {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
  }

  void clear_sam_cache() noexcept {
    sam_cur_pos_ = -1;
    sam_best_end_ = -1;
    sam_best_len_ = 0;
    sam_best_cont_ = 0;
    sam_best_from_gen_ = false;
    sam_best3_end_ = -1;
    sam_best3_cont_ = 0;
    sam_best3_from_gen_ = false;
  }

  void reset_sam(size_t est_tokens) {
    sam_nodes_.clear();
    sam_edges_.clear();
    sam_trans_count_ = 0;
    sam_last_ = 0;
    sam_match_state_ = 0;
    sam_match_len_ = 0;
    clear_sam_cache();

    if (!sam_enabled_) {
      sam_active_ = false;
      sam_trans_.clear();
      return;
    }

    sam_active_ = true;
    const size_t capped_tok = std::min(est_tokens, static_cast<size_t>(kMaxSamTokens));
    const size_t want_states = std::min(static_cast<size_t>(kMaxSamStates), capped_tok * 2 + 16);
    const size_t want_edges = std::min(static_cast<size_t>(kMaxSamEdges), capped_tok * 3 + 16);
    if (sam_nodes_.capacity() < want_states) sam_nodes_.reserve(want_states);
    if (sam_edges_.capacity() < want_edges) sam_edges_.reserve(want_edges);
    sam_nodes_.push_back(SamNode{0, -1, -1, -1, -1});

    size_t want_cap = kSamInitTransCap;
    const size_t min_trans = std::min(static_cast<size_t>(1) << 20, capped_tok * 4 + 16);
    while (want_cap < min_trans) want_cap <<= 1;
    if (sam_trans_.size() == want_cap) {
      std::fill(sam_trans_.begin(), sam_trans_.end(), SamTransEntry{});
    } else if (sam_trans_.size() < want_cap) {
      sam_trans_.assign(want_cap, SamTransEntry{});
    } else {
      std::fill(sam_trans_.begin(), sam_trans_.end(), SamTransEntry{});
    }
  }

  void rehash_sam_trans(size_t new_cap) {
    std::vector<SamTransEntry> nt(new_cap);
    const size_t mask = new_cap - 1;
    for (const auto& entry : sam_trans_) {
      if (entry.edge == -1) continue;
      size_t idx = static_cast<size_t>(mix_edge_key(entry.key)) & mask;
      while (nt[idx].edge != -1) {
        idx = (idx + 1) & mask;
      }
      nt[idx] = entry;
    }
    sam_trans_.swap(nt);
  }

  int32_t find_edge_idx(int32_t state, int32_t tok) const noexcept {
    if (sam_trans_.empty()) return -1;
    const uint64_t key = make_edge_key(state, tok);
    const size_t mask = sam_trans_.size() - 1;
    size_t idx = static_cast<size_t>(mix_edge_key(key)) & mask;
    for (;;) {
      const auto& entry = sam_trans_[idx];
      if (entry.edge == -1) return -1;
      if (entry.key == key) return entry.edge;
      idx = (idx + 1) & mask;
    }
  }

  bool set_edge(int32_t state, int32_t tok, int32_t to) {
    const uint64_t key = make_edge_key(state, tok);
    if (sam_trans_.empty()) {
      sam_trans_.assign(kSamInitTransCap, SamTransEntry{});
    }
    size_t mask = sam_trans_.size() - 1;
    size_t idx = static_cast<size_t>(mix_edge_key(key)) & mask;
    for (;;) {
      auto& entry = sam_trans_[idx];
      if (entry.edge == -1) break;
      if (entry.key == key) {
        sam_edges_[static_cast<size_t>(entry.edge)].to = to;
        return true;
      }
      idx = (idx + 1) & mask;
    }

    if (static_cast<int>(sam_edges_.size()) >= kMaxSamEdges) {
      return false;
    }
    if ((sam_trans_count_ + 1) * 2 >= sam_trans_.size()) {
      rehash_sam_trans(sam_trans_.size() * 2);
      mask = sam_trans_.size() - 1;
      idx = static_cast<size_t>(mix_edge_key(key)) & mask;
      while (sam_trans_[idx].edge != -1) {
        idx = (idx + 1) & mask;
      }
    }

    const int32_t edge_idx = static_cast<int32_t>(sam_edges_.size());
    sam_edges_.push_back(SamEdge{tok, to, sam_nodes_[static_cast<size_t>(state)].head_edge});
    sam_nodes_[static_cast<size_t>(state)].head_edge = edge_idx;
    sam_trans_[idx] = SamTransEntry{key, edge_idx};
    ++sam_trans_count_;
    return true;
  }

  void advance_sam_match(int32_t tok) noexcept {
    int32_t s = sam_match_state_;
    while (s > 0 && find_edge_idx(s, tok) == -1) {
      s = sam_nodes_[static_cast<size_t>(s)].link;
    }
    if (s != sam_match_state_) {
      sam_match_len_ = (s >= 0) ? sam_nodes_[static_cast<size_t>(s)].len : 0;
    }
    const int32_t e_idx = (s >= 0) ? find_edge_idx(s, tok) : -1;
    if (e_idx != -1) {
      sam_match_state_ = sam_edges_[static_cast<size_t>(e_idx)].to;
      ++sam_match_len_;
    } else {
      sam_match_state_ = 0;
      sam_match_len_ = 0;
    }
  }

  // Snapshot the best strictly-past match BEFORE extend_sam mutates nodes for `pos`.
  void update_sam_cache_before_extend(int32_t pos) noexcept {
    clear_sam_cache();
    sam_cur_pos_ = pos;
    if (sam_match_state_ <= 0 || sam_match_len_ < kSamMinMatch) return;

    int32_t s = sam_match_state_;
    for (int steps = 0; s > 0 && steps < kSamLinkWalkLimit; ++steps) {
      const auto& node = sam_nodes_[static_cast<size_t>(s)];
      const int32_t eff_len = (steps == 0) ? sam_match_len_ : node.len;
      if (eff_len < kSamMinMatch) break;

      const int32_t fpos = node.first_pos;
      const int32_t gpos = node.gen_first_pos;
      if (eff_len >= kMinMatch) {
        const int32_t g_cont = (gpos >= 0 && gpos < pos) ? (pos - gpos) : 0;
        const int32_t f_cont = (fpos >= 0 && fpos < pos) ? (pos - fpos) : 0;
        if (g_cont >= kMinMatch) {
          sam_best_end_ = gpos;
          sam_best_len_ = eff_len;
          sam_best_cont_ = g_cont;
          sam_best_from_gen_ = true;
          return;
        }
        if (f_cont >= kMinMatch) {
          sam_best_end_ = fpos;
          sam_best_len_ = eff_len;
          sam_best_cont_ = f_cont;
          sam_best_from_gen_ = (fpos >= gen_start_);
          return;
        }
      } else if (eff_len == kSamMinMatch && sam_best3_end_ < 0) {
        const int32_t g_cont = (gpos >= 0 && gpos < pos) ? (pos - gpos) : 0;
        if (g_cont >= 7) {
          sam_best3_end_ = gpos;
          sam_best3_cont_ = g_cont;
          sam_best3_from_gen_ = true;
        }
      }
      s = node.link;
    }
  }

  void extend_sam(int32_t tok, int32_t pos, bool is_gen) {
    if (static_cast<int>(sam_nodes_.size()) + 2 > kMaxSamStates ||
        static_cast<int>(sam_edges_.size()) + 1 > kMaxSamEdges) {
      sam_active_ = false;
      clear_sam_cache();
      return;
    }

    const int32_t cur = static_cast<int32_t>(sam_nodes_.size());
    sam_nodes_.push_back(SamNode{
        sam_nodes_[static_cast<size_t>(sam_last_)].len + 1,
        0,
        pos,
        -1,
        -1,
    });

    int32_t p = sam_last_;
    while (p != -1 && find_edge_idx(p, tok) == -1) {
      if (!set_edge(p, tok, cur)) {
        sam_active_ = false;
        clear_sam_cache();
        return;
      }
      p = sam_nodes_[static_cast<size_t>(p)].link;
    }

    if (p == -1) {
      sam_nodes_[static_cast<size_t>(cur)].link = 0;
    } else {
      const int32_t e_idx = find_edge_idx(p, tok);
      const int32_t q = sam_edges_[static_cast<size_t>(e_idx)].to;
      if (sam_nodes_[static_cast<size_t>(p)].len + 1 == sam_nodes_[static_cast<size_t>(q)].len) {
        sam_nodes_[static_cast<size_t>(cur)].link = q;
      } else {
        const int32_t clone = static_cast<int32_t>(sam_nodes_.size());
        const int32_t q_len = sam_nodes_[static_cast<size_t>(p)].len + 1;
        const int32_t q_link = sam_nodes_[static_cast<size_t>(q)].link;
        const int32_t q_fpos = sam_nodes_[static_cast<size_t>(q)].first_pos;
        const int32_t q_gpos = sam_nodes_[static_cast<size_t>(q)].gen_first_pos;
        const int32_t q_head = sam_nodes_[static_cast<size_t>(q)].head_edge;
        sam_nodes_.push_back(SamNode{q_len, q_link, q_fpos, q_gpos, -1});

        // Index-based copy is safe across sam_edges_ growth.
        for (int32_t e = q_head; e != -1; e = sam_edges_[static_cast<size_t>(e)].next) {
          const int32_t etok = sam_edges_[static_cast<size_t>(e)].tok;
          const int32_t eto = sam_edges_[static_cast<size_t>(e)].to;
          if (!set_edge(clone, etok, eto)) {
            sam_active_ = false;
            clear_sam_cache();
            return;
          }
        }

        while (p != -1) {
          const int32_t pe = find_edge_idx(p, tok);
          if (pe == -1 || sam_edges_[static_cast<size_t>(pe)].to != q) break;
          sam_edges_[static_cast<size_t>(pe)].to = clone;
          p = sam_nodes_[static_cast<size_t>(p)].link;
        }

        sam_nodes_[static_cast<size_t>(q)].link = clone;
        sam_nodes_[static_cast<size_t>(cur)].link = clone;

        // Keep online matching cursor valid across node split.
        if (sam_match_state_ == q && sam_match_len_ <= q_len) {
          sam_match_state_ = clone;
        }
      }
    }

    sam_last_ = cur;
    if (is_gen) {
      // Each node's gen_first_pos is assigned at most once => O(1) amortized.
      for (int32_t v = cur; v > 0 && sam_nodes_[static_cast<size_t>(v)].gen_first_pos < 0;
           v = sam_nodes_[static_cast<size_t>(v)].link) {
        sam_nodes_[static_cast<size_t>(v)].gen_first_pos = pos;
      }
    }
  }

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
                       bool& from_cur, bool& from_gen, bool& from_sam) const {
    const int n = static_cast<int>(hist_.size());
    if (n < 4 || max_width < 2) return false;
    const int32_t anchor_tok = hist_[static_cast<size_t>(n - 1)];

    // 1) Locked O(1) cursor (bypasses cooldown).
    // If remaining continuation shrinks below kMinMatch, still probe Table A/B & SAM below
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
          from_sam = false;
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

    // 4) Online SAM longest-match candidate (O(1) cached before extend_sam).
    // Wins whenever Table A/B missed (or was cooldown-suppressed), or when SAM
    // finds a strictly longer match (e.g. >64 tokens or evicted by kMaxOcc=16).
    int cand_end = local_end;
    int cand_len = local_len;
    int cand_cont = local_cont;
    bool cand_gen = local_gen;
    bool cand_sam = false;
    bool cand_ok = table_ok;

    if (sam_enabled_ && sam_active_ && sam_cur_pos_ == n - 1) {
      int s_end = -1;
      int s_len = 0;
      int s_cont = 0;
      bool s_gen = false;
      if (sam_best_end_ >= 0 && sam_best_len_ >= kMinMatch) {
        s_end = sam_best_end_;
        s_len = sam_best_len_;
        s_cont = sam_best_cont_;
        s_gen = sam_best_from_gen_;
      } else if (sam_best3_end_ >= 0 && miss_cooldown_ == 0 && (n - gen_start_) >= 8) {
        s_end = sam_best3_end_;
        s_len = kSamMinMatch;
        s_cont = sam_best3_cont_;
        s_gen = sam_best3_from_gen_;
      }
      const bool sam_ok = (s_end >= 0) && (s_end < n - 1) && !(miss_cooldown_ > 0 && s_len < 5);
      if (sam_ok && (!cand_ok || s_len > cand_len)) {
        cand_end = s_end;
        cand_len = s_len;
        cand_cont = s_cont;
        cand_gen = s_gen;
        cand_sam = true;
        cand_ok = true;
      }
    }

    if (cand_ok && (!has_cur_fallback || cand_cont > cur_cont)) {
      best_end = cand_end;
      best_len = cand_len;
      best_cont = cand_cont;
      from_cur = false;
      from_gen = cand_gen;
      from_sam = cand_sam;
      return true;
    }
    if (has_cur_fallback) {
      best_end = cur_end;
      best_len = cur_len;
      best_cont = cur_cont;
      from_cur = true;
      from_gen = cur_gen;
      from_sam = false;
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
    if (sam_enabled_ && sam_active_) {
      if (pos >= kMaxSamTokens) {
        sam_active_ = false;
        clear_sam_cache();
      } else {
        advance_sam_match(t);
        update_sam_cache_before_extend(pos);
        extend_sam(t, pos, is_gen);
      }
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

  // Online Suffix Automaton state (zero VRAM, flat vector pool).
  bool sam_enabled_ = true;
  bool sam_active_ = false;
  std::vector<SamNode> sam_nodes_;
  std::vector<SamEdge> sam_edges_;
  std::vector<SamTransEntry> sam_trans_;
  size_t sam_trans_count_ = 0;
  int32_t sam_last_ = 0;
  int32_t sam_match_state_ = 0;
  int32_t sam_match_len_ = 0;
  int32_t sam_cur_pos_ = -1;
  int32_t sam_best_end_ = -1;
  int32_t sam_best_len_ = 0;
  int32_t sam_best_cont_ = 0;
  bool sam_best_from_gen_ = false;
  int32_t sam_best3_end_ = -1;
  int32_t sam_best3_cont_ = 0;
  bool sam_best3_from_gen_ = false;
};

} // namespace strata::dflash
