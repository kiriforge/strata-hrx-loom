#pragma once

#include "draft_vocab_map.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace strata::spec {

// ---------------------------------------------------------------------------
// Environment variable parsing helpers (safe against empty/invalid/overflow).
// ---------------------------------------------------------------------------

inline bool parse_env_bool(const char* name, bool default_val) {
  if (!name || name[0] == '\0') return default_val;
  const char* raw = std::getenv(name);
  if (!raw || raw[0] == '\0') return default_val;
  std::string s(raw);
  // Trim leading/trailing ASCII whitespace.
  while (!s.empty() && std::isspace((unsigned char)s.front())) s.erase(s.begin());
  while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
  if (s.empty()) return default_val;
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
  if (s == "1" || s == "true" || s == "on" || s == "yes") return true;
  if (s == "0" || s == "false" || s == "off" || s == "no") return false;
  return default_val;
}

inline int parse_env_int(const char* name, int default_val, int min_val, int max_val) {
  if (min_val > max_val) std::swap(min_val, max_val);
  auto clamp_v = [&](int v) { return std::min(std::max(v, min_val), max_val); };
  if (!name || name[0] == '\0') return clamp_v(default_val);
  const char* raw = std::getenv(name);
  if (!raw || raw[0] == '\0') return clamp_v(default_val);
  char* endp = nullptr;
  long long v = std::strtoll(raw, &endp, 10);
  if (endp == raw) return clamp_v(default_val);
  while (endp && *endp != '\0' && std::isspace((unsigned char)*endp)) ++endp;
  if (endp && *endp != '\0') return clamp_v(default_val);
  if (v < (long long)min_val) return min_val;
  if (v > (long long)max_val) return max_val;
  return (int)v;
}

inline uint32_t parse_env_u32(const char* name, uint32_t default_val, uint32_t min_val, uint32_t max_val) {
  if (min_val > max_val) std::swap(min_val, max_val);
  auto clamp_v = [&](uint32_t v) { return std::min(std::max(v, min_val), max_val); };
  if (!name || name[0] == '\0') return clamp_v(default_val);
  const char* raw = std::getenv(name);
  if (!raw || raw[0] == '\0') return clamp_v(default_val);
  const char* p = raw;
  while (*p != '\0' && std::isspace((unsigned char)*p)) ++p;
  if (*p == '\0' || *p == '-') return clamp_v(default_val);
  char* endp = nullptr;
  unsigned long long v = std::strtoull(p, &endp, 10);
  if (endp == p) return clamp_v(default_val);
  while (endp && *endp != '\0' && std::isspace((unsigned char)*endp)) ++endp;
  if (endp && *endp != '\0') return clamp_v(default_val);
  if (v < (unsigned long long)min_val) return min_val;
  if (v > (unsigned long long)max_val) return max_val;
  return (uint32_t)v;
}

inline float parse_env_float(const char* name, float default_val, float min_val, float max_val) {
  if (min_val > max_val) std::swap(min_val, max_val);
  auto clamp_v = [&](float v) {
    if (!std::isfinite(v)) return std::min(std::max(default_val, min_val), max_val);
    return std::min(std::max(v, min_val), max_val);
  };
  if (!name || name[0] == '\0') return clamp_v(default_val);
  const char* raw = std::getenv(name);
  if (!raw || raw[0] == '\0') return clamp_v(default_val);
  char* endp = nullptr;
  float v = std::strtof(raw, &endp);
  if (endp == raw) return clamp_v(default_val);
  while (endp && *endp != '\0' && std::isspace((unsigned char)*endp)) ++endp;
  if (endp && *endp != '\0') return clamp_v(default_val);
  return clamp_v(v);
}

inline std::string parse_env_string(const char* name, const std::string& default_val) {
  if (!name || name[0] == '\0') return default_val;
  const char* raw = std::getenv(name);
  if (!raw || raw[0] == '\0') return default_val;
  return std::string(raw);
}

// ---------------------------------------------------------------------------
// DraftConfidence: per-round draft confidence summary for DSpark-style
// confidence-scheduled drafting.
// ---------------------------------------------------------------------------

struct DraftConfidence {
  float top1_p = 0.0f;           // [0, 1] top-1 draft token probability
  float top1_top2_margin = 0.0f; // [0, 1] p(top1) - p(top2) margin
  float cum_survival = 1.0f;     // [0, 1] cumulative acceptance survival along branch
  float entropy = 0.0f;          // >= 0   predictive entropy (nats)
  int suggested_nodes = 0;       // optional node hint (<= 0 means unspecified)
  int suggested_depth = 0;       // optional depth hint (<= 0 means unspecified)
};

// ---------------------------------------------------------------------------
// AdaptiveTreeBudget: dynamic (max_nodes, max_depth) controller for DFlash2.
//
// Default behavior is disabled (enabled = false), always returning the full
// configured budget clamped to caller-supplied hard caps.
// When enabled:
//   - Tracks EMA of acceptance count (n_acc) and acceptance rate (n_acc / n_draft).
//   - High acceptance immediately restores full tier (16 nodes by default).
//   - Sustained low acceptance shrinks tier stepwise (16 -> 8 -> 4) with hysteresis.
//   - Periodic probe_interval temporarily restores full tier every N rounds while
//     in a reduced tier; if acceptance recovers it stays full, else returns to the
//     previous reduced tier.
// ---------------------------------------------------------------------------

class AdaptiveTreeBudget {
 public:
  static constexpr int kNumTiers = 3;
  static constexpr int kMaxNodeCap = 16;
  static constexpr int kMaxDepthCap = 15;

  struct Config {
    bool enabled = false;
    std::array<int, kNumTiers> node_tiers = {4, 8, 16};
    std::array<int, kNumTiers> depth_tiers = {3, 6, 15};
    float ema_alpha = 0.25f;
    float shrink_thresh_accept = 1.6f;
    float shrink_thresh_rate = 0.22f;
    float recover_thresh_accept = 2.6f;
    float recover_thresh_rate = 0.38f;
    int shrink_patience = 3;
    int recover_patience = 1;
    int probe_interval = 16;
    int warmup_rounds = 2;
    // DSpark-style confidence-scheduled drafting (opt-in, default disabled).
    bool conf_enabled = false;
    float conf_surv_min = 0.04f;
    float conf_margin_min = 0.15f;
    float conf_stop_surv = 0.04f;
    float conf_high_top1_p = 0.80f;
    float conf_high_margin = 0.45f;

    static Config from_env() {
      Config c;
      c.enabled = parse_env_bool("STRATA_HRX_ADAPT_TREE", c.enabled);
      c.node_tiers[0] = parse_env_int("STRATA_HRX_ADAPT_TREE_N0", c.node_tiers[0], 1, kMaxNodeCap);
      c.node_tiers[1] = parse_env_int("STRATA_HRX_ADAPT_TREE_N1", c.node_tiers[1], 1, kMaxNodeCap);
      c.node_tiers[2] = parse_env_int("STRATA_HRX_ADAPT_TREE_N2", c.node_tiers[2], 1, kMaxNodeCap);
      c.depth_tiers[0] = parse_env_int("STRATA_HRX_ADAPT_TREE_D0", c.depth_tiers[0], 0, kMaxDepthCap);
      c.depth_tiers[1] = parse_env_int("STRATA_HRX_ADAPT_TREE_D1", c.depth_tiers[1], 0, kMaxDepthCap);
      c.depth_tiers[2] = parse_env_int("STRATA_HRX_ADAPT_TREE_D2", c.depth_tiers[2], 0, kMaxDepthCap);
      c.ema_alpha = parse_env_float("STRATA_HRX_ADAPT_TREE_ALPHA", c.ema_alpha, 0.01f, 1.0f);
      c.shrink_thresh_accept =
          parse_env_float("STRATA_HRX_ADAPT_TREE_SHRINK_ACC", c.shrink_thresh_accept, 0.0f, (float)kMaxNodeCap);
      c.shrink_thresh_rate =
          parse_env_float("STRATA_HRX_ADAPT_TREE_SHRINK_RATE", c.shrink_thresh_rate, 0.0f, 1.0f);
      c.recover_thresh_accept =
          parse_env_float("STRATA_HRX_ADAPT_TREE_RECOVER_ACC", c.recover_thresh_accept, 0.0f, (float)kMaxNodeCap);
      c.recover_thresh_rate =
          parse_env_float("STRATA_HRX_ADAPT_TREE_RECOVER_RATE", c.recover_thresh_rate, 0.0f, 1.0f);
      c.shrink_patience = parse_env_int("STRATA_HRX_ADAPT_TREE_SHRINK_PATIENCE", c.shrink_patience, 1, 1000);
      c.recover_patience = parse_env_int("STRATA_HRX_ADAPT_TREE_RECOVER_PATIENCE", c.recover_patience, 1, 1000);
      c.probe_interval = parse_env_int("STRATA_HRX_ADAPT_TREE_PROBE_INTERVAL", c.probe_interval, 0, 10000);
      c.warmup_rounds = parse_env_int("STRATA_HRX_ADAPT_TREE_WARMUP", c.warmup_rounds, 0, 1000);
      c.conf_enabled = parse_env_bool("STRATA_HRX_ADAPT_TREE_CONF", c.conf_enabled);
      c.conf_surv_min =
          parse_env_float("STRATA_HRX_ADAPT_TREE_SURV_MIN", c.conf_surv_min, 0.0f, 1.0f);
      c.conf_margin_min =
          parse_env_float("STRATA_HRX_ADAPT_TREE_MARGIN_MIN", c.conf_margin_min, 0.0f, 1.0f);
      c.conf_stop_surv =
          parse_env_float("STRATA_HRX_ADAPT_TREE_STOP_SURV", c.conf_stop_surv, 0.0f, 1.0f);
      return c;
    }
  };

  struct Budget {
    int max_nodes = kMaxNodeCap;
    int max_depth = kMaxDepthCap;
    int tier_idx = kNumTiers - 1;
    bool is_probe = false;
  };

  AdaptiveTreeBudget() : cfg_(sanitize_config(Config{})) { reset(); }
  explicit AdaptiveTreeBudget(const Config& cfg) : cfg_(sanitize_config(cfg)) {
    reset();
  }

  void configure(const Config& cfg) {
    cfg_ = sanitize_config(cfg);
    reset();
  }

  void reset() {
    tier_idx_ = kNumTiers - 1;
    probe_return_tier_ = kNumTiers - 1;
    probe_active_ = false;
    ema_initialized_ = false;
    ema_accept_ = 0.0f;
    ema_rate_ = 0.0f;
    low_streak_ = 0;
    high_streak_ = 0;
    rounds_since_probe_ = 0;
    total_rounds_ = 0;
    probe_count_ = 0;
    shrink_count_ = 0;
    recover_count_ = 0;
    conf_shrink_count_ = 0;
    last_conf_ = DraftConfidence{};
    last_conf_valid_ = false;
  }

  Budget current_budget(int hard_max_nodes = kMaxNodeCap, int hard_max_depth = kMaxDepthCap) const {
    const int n_cap = std::max(0, std::min(hard_max_nodes, kMaxNodeCap));
    const int d_cap = std::max(0, std::min(hard_max_depth, kMaxDepthCap));
    const int idx = (!cfg_.enabled || probe_active_) ? (kNumTiers - 1) : tier_idx_;
    Budget b;
    b.max_nodes = std::min(cfg_.node_tiers[(size_t)idx], n_cap);
    b.max_depth = std::min(cfg_.depth_tiers[(size_t)idx], d_cap);
    b.tier_idx = idx;
    b.is_probe = cfg_.enabled && probe_active_;
    return b;
  }

  // DSpark-style confidence-scheduled budget.
  // Keeps the EMA-derived tier as baseline/hard cap, shrinks immediately on low
  // confidence, and temporarily promotes by +1 tier on high confidence
  // (top1_p >= conf_high_top1_p && margin >= conf_high_margin).
  Budget current_budget_with_conf(int hard_max_nodes,
                                  int hard_max_depth,
                                  const DraftConfidence& conf) const {
    Budget base = current_budget(hard_max_nodes, hard_max_depth);
    if (!cfg_.enabled || !cfg_.conf_enabled || probe_active_ || !has_confidence_signal(conf)) {
      return base;
    }
    const DraftConfidence sc = sanitize_confidence(conf);
    const int n_cap = std::max(0, std::min(hard_max_nodes, kMaxNodeCap));
    const int d_cap = std::max(0, std::min(hard_max_depth, kMaxDepthCap));

    const bool hard_stop = (sc.cum_survival < cfg_.conf_stop_surv);
    const bool is_low_conf = hard_stop || (sc.cum_survival < cfg_.conf_surv_min) ||
                             (sc.top1_top2_margin < cfg_.conf_margin_min);
    const bool is_high_conf = !is_low_conf && (sc.top1_p >= cfg_.conf_high_top1_p) &&
                              (sc.top1_top2_margin >= cfg_.conf_high_margin);

    int eff_tier = base.tier_idx;
    if (hard_stop) {
      eff_tier = 0;
    } else if (is_low_conf) {
      eff_tier = std::max(base.tier_idx - 1, 0);
    } else if (is_high_conf) {
      eff_tier = std::min(base.tier_idx + 1, kNumTiers - 1);
    }

    Budget out;
    out.max_nodes = std::min(cfg_.node_tiers[(size_t)eff_tier], n_cap);
    out.max_depth = std::min(cfg_.depth_tiers[(size_t)eff_tier], d_cap);
    out.tier_idx = eff_tier;
    out.is_probe = base.is_probe;

    if (sc.suggested_nodes > 0) {
      out.max_nodes = std::min(out.max_nodes, sc.suggested_nodes);
    }
    if (sc.suggested_depth > 0) {
      out.max_depth = std::min(out.max_depth, sc.suggested_depth);
    }
    out.max_nodes = std::max(0, std::min(out.max_nodes, n_cap));
    out.max_depth = std::max(0, std::min(out.max_depth, d_cap));
    return out;
  }

  void observe_with_conf(int n_acc, int n_draft, const DraftConfidence& conf) {
    const int prev_tier = tier_idx_;
    const bool was_probe = probe_active_;
    observe(n_acc, n_draft);
    if (!cfg_.enabled || !cfg_.conf_enabled || n_draft <= 0) return;
    if (was_probe || probe_active_ || total_rounds_ <= cfg_.warmup_rounds) return;
    if (!has_confidence_signal(conf)) return;

    last_conf_ = sanitize_confidence(conf);
    last_conf_valid_ = true;

    const bool hard_stop = (last_conf_.cum_survival < cfg_.conf_stop_surv);
    const bool is_low_conf = hard_stop || (last_conf_.cum_survival < cfg_.conf_surv_min) ||
                             (last_conf_.top1_top2_margin < cfg_.conf_margin_min);
    if (is_low_conf && tier_idx_ > 0 && ema_rate_ < cfg_.recover_thresh_rate) {
      const int target_tier = hard_stop ? 0 : std::max(prev_tier - 1, 0);
      if (target_tier < tier_idx_) {
        const bool was_full = (tier_idx_ == kNumTiers - 1);
        tier_idx_ = target_tier;
        low_streak_ = 0;
        high_streak_ = 0;
        ++shrink_count_;
        ++conf_shrink_count_;
        if (was_full) rounds_since_probe_ = 0;
      }
    }
  }

  void observe(int n_acc, int n_draft) {
    if (!cfg_.enabled || n_draft <= 0) return;
    const int clamped_acc = std::min(std::max(n_acc, 0), n_draft);
    const float acc_f = (float)clamped_acc;
    const float rate_f = acc_f / (float)n_draft;

    if (!ema_initialized_) {
      ema_accept_ = acc_f;
      ema_rate_ = rate_f;
      ema_initialized_ = true;
    } else {
      const float a = cfg_.ema_alpha;
      ema_accept_ = a * acc_f + (1.0f - a) * ema_accept_;
      ema_rate_ = a * rate_f + (1.0f - a) * ema_rate_;
    }

    ++total_rounds_;

    const bool is_high =
        (ema_rate_ >= cfg_.recover_thresh_rate) || (ema_accept_ >= cfg_.recover_thresh_accept);

    if (probe_active_) {
      probe_active_ = false;
      rounds_since_probe_ = 0;
      low_streak_ = 0;
      high_streak_ = 0;
      if (is_high) {
        tier_idx_ = kNumTiers - 1;
        ++recover_count_;
      } else {
        tier_idx_ = probe_return_tier_;
      }
      return;
    }

    if (total_rounds_ <= cfg_.warmup_rounds) {
      tier_idx_ = kNumTiers - 1;
      return;
    }

    // In reduced tiers, absolute accepted length is naturally capped by draft count,
    // so rate alone governs further shrinking below tier 1.
    const bool is_low = (tier_idx_ == kNumTiers - 1)
                            ? ((ema_rate_ < cfg_.shrink_thresh_rate) ||
                               (ema_accept_ < cfg_.shrink_thresh_accept))
                            : (ema_rate_ < cfg_.shrink_thresh_rate);

    if (tier_idx_ < kNumTiers - 1) {
      ++rounds_since_probe_;
    }

    if (is_high) {
      ++high_streak_;
      low_streak_ = 0;
      if (tier_idx_ < kNumTiers - 1 && high_streak_ >= cfg_.recover_patience) {
        tier_idx_ = kNumTiers - 1;
        high_streak_ = 0;
        rounds_since_probe_ = 0;
        ++recover_count_;
      }
    } else if (is_low) {
      ++low_streak_;
      high_streak_ = 0;
      if (tier_idx_ > 0 && low_streak_ >= cfg_.shrink_patience) {
        const bool was_full = (tier_idx_ == kNumTiers - 1);
        --tier_idx_;
        low_streak_ = 0;
        ++shrink_count_;
        if (was_full) rounds_since_probe_ = 0;
      }
    } else {
      // Deadband: hold current tier and clear opposing streaks.
      low_streak_ = 0;
      high_streak_ = 0;
    }

    if (tier_idx_ < kNumTiers - 1 && cfg_.probe_interval > 0 &&
        rounds_since_probe_ >= cfg_.probe_interval) {
      probe_active_ = true;
      probe_return_tier_ = tier_idx_;
      ++probe_count_;
    }
  }

  bool enabled() const { return cfg_.enabled; }
  const Config& config() const { return cfg_; }
  int tier_index() const { return tier_idx_; }
  bool is_probe_pending() const { return cfg_.enabled && probe_active_; }
  bool ema_initialized() const { return ema_initialized_; }
  float ema_accept() const { return ema_accept_; }
  float ema_rate() const { return ema_rate_; }
  int total_rounds() const { return total_rounds_; }
  int probe_count() const { return probe_count_; }
  int shrink_count() const { return shrink_count_; }
  int recover_count() const { return recover_count_; }
  int conf_shrink_count() const { return conf_shrink_count_; }
  bool has_last_confidence() const { return last_conf_valid_; }
  const DraftConfidence& last_confidence() const { return last_conf_; }

 private:
  static float clamp01_or(float v, float fallback) {
    if (!std::isfinite(v)) return fallback;
    return std::min(std::max(v, 0.0f), 1.0f);
  }

  static bool has_confidence_signal(const DraftConfidence& c) {
    return (c.top1_p != 0.0f) || (c.top1_top2_margin != 0.0f) || (c.cum_survival != 1.0f) ||
           (c.entropy != 0.0f) || (c.suggested_nodes > 0) || (c.suggested_depth > 0);
  }

  static DraftConfidence sanitize_confidence(const DraftConfidence& c) {
    DraftConfidence out;
    out.top1_p = clamp01_or(c.top1_p, 0.0f);
    out.top1_top2_margin = clamp01_or(c.top1_top2_margin, 0.0f);
    out.cum_survival = clamp01_or(c.cum_survival, 0.0f);
    out.entropy = std::isfinite(c.entropy) ? std::max(c.entropy, 0.0f) : 0.0f;
    out.suggested_nodes = (c.suggested_nodes > 0) ? std::min(c.suggested_nodes, kMaxNodeCap) : 0;
    out.suggested_depth = (c.suggested_depth > 0) ? std::min(c.suggested_depth, kMaxDepthCap) : 0;
    return out;
  }

  static Config sanitize_config(Config c) {
    for (int i = 0; i < kNumTiers; ++i) {
      c.node_tiers[(size_t)i] = std::min(std::max(c.node_tiers[(size_t)i], 1), kMaxNodeCap);
      c.depth_tiers[(size_t)i] = std::min(std::max(c.depth_tiers[(size_t)i], 0), kMaxDepthCap);
    }
    std::sort(c.node_tiers.begin(), c.node_tiers.end());
    std::sort(c.depth_tiers.begin(), c.depth_tiers.end());

    if (!std::isfinite(c.ema_alpha)) c.ema_alpha = 0.25f;
    c.ema_alpha = std::min(std::max(c.ema_alpha, 0.01f), 1.0f);

    if (!std::isfinite(c.shrink_thresh_accept)) c.shrink_thresh_accept = 1.6f;
    if (!std::isfinite(c.recover_thresh_accept)) c.recover_thresh_accept = 2.6f;
    c.shrink_thresh_accept = std::min(std::max(c.shrink_thresh_accept, 0.0f), (float)kMaxNodeCap);
    c.recover_thresh_accept = std::min(std::max(c.recover_thresh_accept, 0.0f), (float)kMaxNodeCap);
    if (c.recover_thresh_accept < c.shrink_thresh_accept) {
      c.recover_thresh_accept = c.shrink_thresh_accept;
    }

    if (!std::isfinite(c.shrink_thresh_rate)) c.shrink_thresh_rate = 0.22f;
    if (!std::isfinite(c.recover_thresh_rate)) c.recover_thresh_rate = 0.38f;
    c.shrink_thresh_rate = std::min(std::max(c.shrink_thresh_rate, 0.0f), 1.0f);
    c.recover_thresh_rate = std::min(std::max(c.recover_thresh_rate, 0.0f), 1.0f);
    if (c.recover_thresh_rate < c.shrink_thresh_rate) {
      c.recover_thresh_rate = c.shrink_thresh_rate;
    }

    c.shrink_patience = std::max(1, c.shrink_patience);
    c.recover_patience = std::max(1, c.recover_patience);
    c.probe_interval = std::max(0, c.probe_interval);
    c.warmup_rounds = std::max(0, c.warmup_rounds);

    c.conf_surv_min = clamp01_or(c.conf_surv_min, 0.04f);
    c.conf_margin_min = clamp01_or(c.conf_margin_min, 0.15f);
    c.conf_stop_surv = clamp01_or(c.conf_stop_surv, 0.04f);
    c.conf_high_top1_p = clamp01_or(c.conf_high_top1_p, 0.80f);
    c.conf_high_margin = clamp01_or(c.conf_high_margin, 0.45f);
    return c;
  }

  Config cfg_;
  int tier_idx_ = kNumTiers - 1;
  int probe_return_tier_ = kNumTiers - 1;
  bool probe_active_ = false;
  bool ema_initialized_ = false;
  float ema_accept_ = 0.0f;
  float ema_rate_ = 0.0f;
  int low_streak_ = 0;
  int high_streak_ = 0;
  int rounds_since_probe_ = 0;
  int total_rounds_ = 0;
  int probe_count_ = 0;
  int shrink_count_ = 0;
  int recover_count_ = 0;
  int conf_shrink_count_ = 0;
  DraftConfidence last_conf_{};
  bool last_conf_valid_ = false;
};

// ---------------------------------------------------------------------------
// AdaptiveDraftDepth: dynamic draft_k (1..3 by default) controller for Qwen4 MTP.
// ---------------------------------------------------------------------------

class AdaptiveDraftDepth {
 public:
  static constexpr int kDefaultMinK = 1;
  static constexpr int kDefaultMaxK = 3;
  static constexpr int kHardLimitK = 8;
  static constexpr int kMaxMtp = 4;

  struct Config {
    bool enabled = false;
    int min_k = kDefaultMinK;
    int max_k = kDefaultMaxK;
    float ema_alpha = 0.25f;
    float shrink_thresh_rate = 0.25f;
    float recover_thresh_rate = 0.50f;
    int shrink_patience = 3;
    int recover_patience = 2;
    int probe_interval = 16;
    int warmup_rounds = 2;
    // AMTP-style positional survival / cost-ratio parameters (no retraining).
    float c_verify_ratio_normal = 1.15f;
    float c_draft_step_normal = 0.12f;
    float c_verify_ratio_gtt_hyb = 1.45f;
    float c_draft_step_gtt_hyb = 0.20f;
    float stop_surv = 0.04f;
    float stop_margin = 0.15f;

    static Config from_env() {
      Config c;
      c.enabled = parse_env_bool("STRATA_HRX_ADAPT_MTP", c.enabled);
      c.min_k = parse_env_int("STRATA_HRX_ADAPT_MTP_MIN_K", c.min_k, 1, kHardLimitK);
      c.max_k = parse_env_int("STRATA_HRX_ADAPT_MTP_MAX_K", c.max_k, 1, kHardLimitK);
      c.ema_alpha = parse_env_float("STRATA_HRX_ADAPT_MTP_ALPHA", c.ema_alpha, 0.01f, 1.0f);
      c.shrink_thresh_rate =
          parse_env_float("STRATA_HRX_ADAPT_MTP_SHRINK_RATE", c.shrink_thresh_rate, 0.0f, 1.0f);
      c.recover_thresh_rate =
          parse_env_float("STRATA_HRX_ADAPT_MTP_RECOVER_RATE", c.recover_thresh_rate, 0.0f, 1.0f);
      c.shrink_patience = parse_env_int("STRATA_HRX_ADAPT_MTP_SHRINK_PATIENCE", c.shrink_patience, 1, 1000);
      c.recover_patience = parse_env_int("STRATA_HRX_ADAPT_MTP_RECOVER_PATIENCE", c.recover_patience, 1, 1000);
      c.probe_interval = parse_env_int("STRATA_HRX_ADAPT_MTP_PROBE_INTERVAL", c.probe_interval, 0, 10000);
      c.warmup_rounds = parse_env_int("STRATA_HRX_ADAPT_MTP_WARMUP", c.warmup_rounds, 0, 1000);
      c.c_verify_ratio_normal =
          parse_env_float("STRATA_HRX_ADAPT_MTP_CV_NORMAL", c.c_verify_ratio_normal, 0.1f, 64.0f);
      c.c_draft_step_normal =
          parse_env_float("STRATA_HRX_ADAPT_MTP_CSTEP_NORMAL", c.c_draft_step_normal, 0.0f, 16.0f);
      c.c_verify_ratio_gtt_hyb =
          parse_env_float("STRATA_HRX_ADAPT_MTP_CV_GTT_HYB", c.c_verify_ratio_gtt_hyb, 0.1f, 64.0f);
      c.c_draft_step_gtt_hyb =
          parse_env_float("STRATA_HRX_ADAPT_MTP_CSTEP_GTT_HYB", c.c_draft_step_gtt_hyb, 0.0f, 16.0f);
      c.stop_surv = parse_env_float("STRATA_HRX_ADAPT_MTP_STOP_SURV", c.stop_surv, 0.0f, 1.0f);
      c.stop_margin = parse_env_float("STRATA_HRX_ADAPT_MTP_STOP_MARGIN", c.stop_margin, 0.0f, 1.0f);
      return c;
    }
  };

  AdaptiveDraftDepth() : cfg_(sanitize_config(Config{})) { reset(); }
  explicit AdaptiveDraftDepth(const Config& cfg) : cfg_(sanitize_config(cfg)) {
    reset();
  }

  void configure(const Config& cfg) {
    cfg_ = sanitize_config(cfg);
    reset();
  }

  void reset() {
    draft_k_ = cfg_.max_k;
    probe_return_k_ = cfg_.max_k;
    probe_active_ = false;
    ema_initialized_ = false;
    ema_rate_ = 0.0f;
    ema_accept_ = 0.0f;
    low_streak_ = 0;
    high_streak_ = 0;
    rounds_since_probe_ = 0;
    total_rounds_ = 0;
    probe_count_ = 0;
    shrink_count_ = 0;
    recover_count_ = 0;
    pos_acc_ema_ = {0.70f, 0.55f, 0.40f, 0.30f};
    pos_ema_initialized_ = {false, false, false, false};
  }

  int current_draft_k(int hard_max_k = -1) const {
    int k = (!cfg_.enabled || probe_active_) ? cfg_.max_k : draft_k_;
    if (hard_max_k == 0) return 0;
    if (hard_max_k > 0) k = std::min(k, hard_max_k);
    return k;
  }

  // Explicitly update conditional acceptance EMA for a single draft depth (0..kMaxMtp-1).
  void observe_position(int depth, bool accepted) {
    if (depth < 0 || depth >= kMaxMtp) return;
    const float sample = accepted ? 1.0f : 0.0f;
    const size_t idx = (size_t)depth;
    if (!pos_ema_initialized_[idx]) {
      pos_acc_ema_[idx] = sample;
      pos_ema_initialized_[idx] = true;
    } else {
      const float a = cfg_.ema_alpha;
      pos_acc_ema_[idx] = a * sample + (1.0f - a) * pos_acc_ema_[idx];
    }
  }

  // Relative expected throughput (tokens / t1_cost) when drafting `depth` tokens.
  float expected_tps_ratio(int depth, float c_verify_over_t1, float c_draft_step = 0.0f) const {
    const int k = std::min(std::max(depth, 0), kMaxMtp);
    if (k == 0) return 1.0f;
    float survival = 1.0f;
    float expected_tokens = 1.0f;
    for (int d = 0; d < k; ++d) {
      survival *= std::min(std::max(pos_acc_ema_[(size_t)d], 0.0f), 1.0f);
      expected_tokens += survival;
    }
    const float safe_cv = std::isfinite(c_verify_over_t1) ? std::max(c_verify_over_t1, 0.1f) : 1.0f;
    const float safe_step = std::isfinite(c_draft_step) ? std::max(c_draft_step, 0.0f) : 0.0f;
    const float cost = safe_cv + (float)k * safe_step;
    return expected_tokens / cost;
  }

  float expected_tps_ratio(int depth, bool gtt_hyb_active) const {
    const float cv = gtt_hyb_active ? cfg_.c_verify_ratio_gtt_hyb : cfg_.c_verify_ratio_normal;
    const float step = gtt_hyb_active ? cfg_.c_draft_step_gtt_hyb : cfg_.c_draft_step_normal;
    return expected_tps_ratio(depth, cv, step);
  }

  // Choose draft length in [0, min(cfg_.max_k, kMaxMtp)] maximizing expected tokens/sec.
  int best_depth_for_cost(float c_verify_over_t1, float c_draft_step = 0.0f) const {
    const int max_d = std::min(cfg_.max_k, kMaxMtp);
    int best_k = 0;
    float best_tps = 1.0f; // baseline k=0 (no speculative draft)
    for (int k = 1; k <= max_d; ++k) {
      const float tps = expected_tps_ratio(k, c_verify_over_t1, c_draft_step);
      if (tps > best_tps) {
        best_tps = tps;
        best_k = k;
      }
    }
    return best_k;
  }

  int best_depth(bool gtt_hyb_active) const {
    const float cv = gtt_hyb_active ? cfg_.c_verify_ratio_gtt_hyb : cfg_.c_verify_ratio_normal;
    const float step = gtt_hyb_active ? cfg_.c_draft_step_gtt_hyb : cfg_.c_draft_step_normal;
    return best_depth_for_cost(cv, step);
  }

  // AMTP-style online early-stop decision before drafting token at `depth` (0-indexed).
  bool should_continue_draft(int depth,
                             float p1,
                             float margin,
                             float cum_survival,
                             bool gtt_hyb_active) const {
    const int max_d = std::min(cfg_.max_k, kMaxMtp);
    if (depth < 0 || depth >= max_d) return false;
    if (!std::isfinite(p1) || !std::isfinite(margin) || !std::isfinite(cum_survival)) return false;

    const float cp1 = std::min(std::max(p1, 0.0f), 1.0f);
    const float cmargin = std::min(std::max(margin, 0.0f), 1.0f);
    const float csurv = std::min(std::max(cum_survival, 0.0f), 1.0f);

    if (csurv < cfg_.stop_surv || cmargin < cfg_.stop_margin) return false;

    const float step_cost = gtt_hyb_active ? cfg_.c_draft_step_gtt_hyb : cfg_.c_draft_step_normal;
    const float marginal_gain = csurv * cp1;
    return marginal_gain >= step_cost;
  }

  void observe(int n_acc, int n_draft) {
    if (!cfg_.enabled || n_draft <= 0) return;
    const int clamped_acc = std::min(std::max(n_acc, 0), n_draft);
    const float acc_f = (float)clamped_acc;
    const float rate_f = acc_f / (float)n_draft;

    // Update censored positional acceptance EMAs for reached depths only.
    const int observed_positions = std::min(std::min(clamped_acc + 1, n_draft), kMaxMtp);
    for (int d = 0; d < observed_positions; ++d) {
      observe_position(d, d < clamped_acc);
    }

    if (!ema_initialized_) {
      ema_accept_ = acc_f;
      ema_rate_ = rate_f;
      ema_initialized_ = true;
    } else {
      const float a = cfg_.ema_alpha;
      ema_accept_ = a * acc_f + (1.0f - a) * ema_accept_;
      ema_rate_ = a * rate_f + (1.0f - a) * ema_rate_;
    }

    ++total_rounds_;

    const bool is_high = (ema_rate_ >= cfg_.recover_thresh_rate);
    const bool is_low = (ema_rate_ < cfg_.shrink_thresh_rate);

    if (probe_active_) {
      probe_active_ = false;
      rounds_since_probe_ = 0;
      low_streak_ = 0;
      high_streak_ = 0;
      if (is_high) {
        draft_k_ = cfg_.max_k;
        ++recover_count_;
      } else {
        draft_k_ = probe_return_k_;
      }
      return;
    }

    if (total_rounds_ <= cfg_.warmup_rounds) {
      draft_k_ = cfg_.max_k;
      return;
    }

    if (draft_k_ < cfg_.max_k) {
      ++rounds_since_probe_;
    }

    if (is_high) {
      ++high_streak_;
      low_streak_ = 0;
      if (draft_k_ < cfg_.max_k && high_streak_ >= cfg_.recover_patience) {
        draft_k_ = cfg_.max_k;
        high_streak_ = 0;
        rounds_since_probe_ = 0;
        ++recover_count_;
      }
    } else if (is_low) {
      ++low_streak_;
      high_streak_ = 0;
      if (draft_k_ > cfg_.min_k && low_streak_ >= cfg_.shrink_patience) {
        const bool was_max = (draft_k_ == cfg_.max_k);
        --draft_k_;
        low_streak_ = 0;
        ++shrink_count_;
        if (was_max) rounds_since_probe_ = 0;
      }
    } else {
      low_streak_ = 0;
      high_streak_ = 0;
    }

    if (draft_k_ < cfg_.max_k && cfg_.probe_interval > 0 &&
        rounds_since_probe_ >= cfg_.probe_interval) {
      probe_active_ = true;
      probe_return_k_ = draft_k_;
      ++probe_count_;
    }
  }

  bool enabled() const { return cfg_.enabled; }
  const Config& config() const { return cfg_; }
  int draft_k() const { return draft_k_; }
  bool is_probe_pending() const { return cfg_.enabled && probe_active_; }
  bool ema_initialized() const { return ema_initialized_; }
  float ema_accept() const { return ema_accept_; }
  float ema_rate() const { return ema_rate_; }
  int total_rounds() const { return total_rounds_; }
  int probe_count() const { return probe_count_; }
  int shrink_count() const { return shrink_count_; }
  int recover_count() const { return recover_count_; }
  float pos_acc_ema(int depth) const {
    if (depth < 0 || depth >= kMaxMtp) return 0.0f;
    return pos_acc_ema_[(size_t)depth];
  }
  bool pos_ema_initialized(int depth) const {
    if (depth < 0 || depth >= kMaxMtp) return false;
    return pos_ema_initialized_[(size_t)depth];
  }

 private:
  static Config sanitize_config(Config c) {
    c.min_k = std::min(std::max(c.min_k, 1), kHardLimitK);
    c.max_k = std::min(std::max(c.max_k, 1), kHardLimitK);
    if (c.min_k > c.max_k) std::swap(c.min_k, c.max_k);

    if (!std::isfinite(c.ema_alpha)) c.ema_alpha = 0.25f;
    c.ema_alpha = std::min(std::max(c.ema_alpha, 0.01f), 1.0f);

    if (!std::isfinite(c.shrink_thresh_rate)) c.shrink_thresh_rate = 0.25f;
    if (!std::isfinite(c.recover_thresh_rate)) c.recover_thresh_rate = 0.50f;
    c.shrink_thresh_rate = std::min(std::max(c.shrink_thresh_rate, 0.0f), 1.0f);
    c.recover_thresh_rate = std::min(std::max(c.recover_thresh_rate, 0.0f), 1.0f);
    if (c.recover_thresh_rate < c.shrink_thresh_rate) {
      c.recover_thresh_rate = c.shrink_thresh_rate;
    }

    c.shrink_patience = std::max(1, c.shrink_patience);
    c.recover_patience = std::max(1, c.recover_patience);
    c.probe_interval = std::max(0, c.probe_interval);
    c.warmup_rounds = std::max(0, c.warmup_rounds);

    if (!std::isfinite(c.c_verify_ratio_normal)) c.c_verify_ratio_normal = 1.15f;
    c.c_verify_ratio_normal = std::min(std::max(c.c_verify_ratio_normal, 0.1f), 64.0f);
    if (!std::isfinite(c.c_draft_step_normal)) c.c_draft_step_normal = 0.12f;
    c.c_draft_step_normal = std::min(std::max(c.c_draft_step_normal, 0.0f), 16.0f);
    if (!std::isfinite(c.c_verify_ratio_gtt_hyb)) c.c_verify_ratio_gtt_hyb = 1.45f;
    c.c_verify_ratio_gtt_hyb = std::min(std::max(c.c_verify_ratio_gtt_hyb, 0.1f), 64.0f);
    if (!std::isfinite(c.c_draft_step_gtt_hyb)) c.c_draft_step_gtt_hyb = 0.20f;
    c.c_draft_step_gtt_hyb = std::min(std::max(c.c_draft_step_gtt_hyb, 0.0f), 16.0f);
    if (!std::isfinite(c.stop_surv)) c.stop_surv = 0.04f;
    c.stop_surv = std::min(std::max(c.stop_surv, 0.0f), 1.0f);
    if (!std::isfinite(c.stop_margin)) c.stop_margin = 0.15f;
    c.stop_margin = std::min(std::max(c.stop_margin, 0.0f), 1.0f);
    return c;
  }

  Config cfg_;
  int draft_k_ = kDefaultMaxK;
  int probe_return_k_ = kDefaultMaxK;
  bool probe_active_ = false;
  bool ema_initialized_ = false;
  float ema_rate_ = 0.0f;
  float ema_accept_ = 0.0f;
  int low_streak_ = 0;
  int high_streak_ = 0;
  int rounds_since_probe_ = 0;
  int total_rounds_ = 0;
  int probe_count_ = 0;
  int shrink_count_ = 0;
  int recover_count_ = 0;
  std::array<float, kMaxMtp> pos_acc_ema_ = {0.70f, 0.55f, 0.40f, 0.30f};
  std::array<bool, kMaxMtp> pos_ema_initialized_ = {false, false, false, false};
};

// ---------------------------------------------------------------------------
// TwoTierVocabIndex: 2-tier draft_vocab shortlist sharing ONE b_draft_lm_head.
//
// Invariant:
//   tier1 IDs occupy ordered_ids_[0 .. tier1_size_ - 1]
//   tier2 IDs occupy ordered_ids_[0 .. tier2_size_ - 1]
// So tier1 is strictly a prefix of tier2: a single packed GPU buffer of
// tier2_size_ rows serves both tiers with 0 B extra VRAM.
//
// Reuses strata::dv::{decode_gpt2_piece_utf8, utf8_codepoints, is_special_piece,
// pack_rows_from_buf} directly without duplicating decoding/classification code.
// ---------------------------------------------------------------------------

class TwoTierVocabIndex {
 public:
  static constexpr uint32_t kDefaultTier1Size = 28672u;
  static constexpr uint32_t kDefaultTier2Size = 65536u;

  struct Config {
    uint32_t tier1_size = kDefaultTier1Size;
    uint32_t tier2_size = kDefaultTier2Size;
    std::string mode = "bilingual"; // "bilingual" | "prefix"
    bool sort_within_tier = true;   // Sort [0, tier1) and [tier1, tier2) independently.

    static Config from_env() {
      Config c;
      c.tier1_size = parse_env_u32("STRATA_HRX_DV_TIER1", c.tier1_size, 1u, 1000000u);
      c.tier2_size = parse_env_u32("STRATA_HRX_DV_TIER2", c.tier2_size, 1u, 1000000u);
      c.mode = parse_env_string("STRATA_HRX_DV_MODE", c.mode);
      c.sort_within_tier = parse_env_bool("STRATA_HRX_DV_SORT_TIER", c.sort_within_tier);
      return c;
    }
  };

  void clear() {
    vocab_size_ = 0;
    tier1_size_ = 0;
    tier2_size_ = 0;
    ordered_ids_.clear();
    tok_to_short_.clear();
  }

  bool build(const std::vector<std::string>& vocab, const Config& cfg, std::string& out_err) {
    clear();
    out_err.clear();

    const size_t V = vocab.size();
    if (V == 0) {
      out_err = "vocab is empty";
      return false;
    }
    if (V > (size_t)std::numeric_limits<int32_t>::max()) {
      out_err = "vocab exceeds int32_t capacity";
      return false;
    }
    if (cfg.tier2_size == 0) {
      out_err = "tier2_size must be > 0";
      return false;
    }
    if (cfg.mode != "bilingual" && cfg.mode != "prefix") {
      out_err = "unknown two-tier draft vocab mode: " + cfg.mode + " (expected bilingual|prefix)";
      return false;
    }

    const uint32_t t2 = std::min<uint32_t>(cfg.tier2_size, (uint32_t)V);
    const uint32_t t1 = (cfg.tier1_size == 0) ? t2 : std::min<uint32_t>(cfg.tier1_size, t2);

    ordered_ids_.reserve(t2);

    if (cfg.mode == "prefix") {
      for (uint32_t id = 0; id < t2; ++id) {
        ordered_ids_.push_back((int32_t)id);
      }
    } else {
      // Classify once using strata::dv helpers directly.
      std::vector<int32_t> b_spec, b_kana, b_asc, b_cjk, b_rest;
      b_spec.reserve(512);
      b_kana.reserve(std::min<size_t>(V, 8192));
      b_asc.reserve(std::min<size_t>(V, t2));
      b_cjk.reserve(std::min<size_t>(V, 16384));

      for (size_t id = 0; id < V; ++id) {
        const std::string& raw = vocab[id];
        if (id < 256 || strata::dv::is_special_piece(raw)) {
          b_spec.push_back((int32_t)id);
          continue;
        }
        std::string dec = strata::dv::decode_gpt2_piece_utf8(raw);
        bool has_kana = false, has_cjk = false, all_asc = false;
        size_t ncp = strata::dv::utf8_codepoints(dec, has_kana, has_cjk, all_asc);
        if (has_kana) {
          b_kana.push_back((int32_t)id);
        } else if (all_asc) {
          b_asc.push_back((int32_t)id);
        } else if (has_cjk) {
          if (ncp <= 2) b_cjk.push_back((int32_t)id);
          else b_rest.push_back((int32_t)id);
        } else {
          b_rest.push_back((int32_t)id);
        }
      }

      std::vector<uint8_t> chosen(V, 0);
      auto take_up_to = [&](const std::vector<int32_t>& src, size_t target_total, size_t cap) {
        size_t added = 0;
        for (int32_t id : src) {
          if (ordered_ids_.size() >= target_total || added >= cap) break;
          if (!chosen[(size_t)id]) {
            chosen[(size_t)id] = 1;
            ordered_ids_.push_back(id);
            ++added;
          }
        }
      };

      // Stage 1: fill prefix [0 .. t1) with balanced multilingual priorities.
      const size_t t1_sz = (size_t)t1;
      take_up_to(b_spec, t1_sz, SIZE_MAX);
      take_up_to(b_kana, t1_sz, std::min<size_t>(b_kana.size(), t1_sz / 8u));
      const size_t cjk_b1 = std::min<size_t>(b_cjk.size(), t1_sz / 6u);
      const size_t asc_b1 = (t1_sz > ordered_ids_.size() + cjk_b1)
                                ? (t1_sz - ordered_ids_.size() - cjk_b1)
                                : 0;
      take_up_to(b_asc, t1_sz, asc_b1);
      take_up_to(b_cjk, t1_sz, cjk_b1);
      take_up_to(b_asc, t1_sz, SIZE_MAX);
      take_up_to(b_cjk, t1_sz, SIZE_MAX);
      take_up_to(b_rest, t1_sz, SIZE_MAX);

      // Stage 2: append remaining IDs for [t1 .. t2) without disturbing prefix [0 .. t1).
      const size_t t2_sz = (size_t)t2;
      if (ordered_ids_.size() < t2_sz) {
        const size_t rem = t2_sz - ordered_ids_.size();
        take_up_to(b_spec, t2_sz, SIZE_MAX);
        take_up_to(b_kana, t2_sz, std::min<size_t>(b_kana.size(), rem / 8u));
        const size_t cjk_b2 = std::min<size_t>(b_cjk.size(), rem / 6u);
        const size_t asc_b2 = (t2_sz > ordered_ids_.size() + cjk_b2)
                                  ? (t2_sz - ordered_ids_.size() - cjk_b2)
                                  : 0;
        take_up_to(b_asc, t2_sz, asc_b2);
        take_up_to(b_cjk, t2_sz, cjk_b2);
        take_up_to(b_asc, t2_sz, SIZE_MAX);
        take_up_to(b_cjk, t2_sz, SIZE_MAX);
        take_up_to(b_rest, t2_sz, SIZE_MAX);
      }
    }

    if (ordered_ids_.empty()) {
      out_err = "failed to select any draft vocab IDs";
      return false;
    }

    tier2_size_ = (uint32_t)ordered_ids_.size();
    tier1_size_ = std::min(t1, tier2_size_);
    vocab_size_ = (uint32_t)V;

    if (cfg.sort_within_tier) {
      std::sort(ordered_ids_.begin(), ordered_ids_.begin() + (ptrdiff_t)tier1_size_);
      std::sort(ordered_ids_.begin() + (ptrdiff_t)tier1_size_, ordered_ids_.end());
    }

    // Build O(1) reverse lookup table covering all tier2 positions.
    tok_to_short_.assign(V, -1);
    for (uint32_t i = 0; i < tier2_size_; ++i) {
      tok_to_short_[(size_t)ordered_ids_[i]] = (int32_t)i;
    }
    return true;
  }

  bool empty() const { return ordered_ids_.empty(); }
  uint32_t vocab_size() const { return vocab_size_; }
  uint32_t tier1_size() const { return tier1_size_; }
  uint32_t tier2_size() const { return tier2_size_; }

  uint32_t tier_size(int tier) const {
    if (tier == 1) return tier1_size_;
    if (tier == 2) return tier2_size_;
    return 0u;
  }

  const std::vector<int32_t>& ids() const { return ordered_ids_; }

  std::vector<int32_t> tier1_ids() const {
    return std::vector<int32_t>(ordered_ids_.begin(), ordered_ids_.begin() + (ptrdiff_t)tier1_size_);
  }

  const std::vector<int32_t>& tier2_ids() const { return ordered_ids_; }

  int32_t to_token_id(int32_t short_id, int tier = 2) const {
    const uint32_t limit = tier_size(tier);
    if (limit == 0 || short_id < 0 || (uint32_t)short_id >= limit) return -1;
    return ordered_ids_[(size_t)short_id];
  }

  int32_t to_short_id(int32_t token_id, int tier = 2) const {
    const uint32_t limit = tier_size(tier);
    if (limit == 0 || token_id < 0 || (uint32_t)token_id >= vocab_size_) return -1;
    const int32_t idx = tok_to_short_[(size_t)token_id];
    if (idx < 0 || (uint32_t)idx >= limit) return -1;
    return idx;
  }

  bool contains(int32_t token_id, int tier = 2) const {
    return to_short_id(token_id, tier) >= 0;
  }

  // Pack rows for the single shared b_draft_lm_head buffer (tier1 = prefix rows).
  void pack_lm_head(const uint8_t* src,
                    uint64_t row_bytes,
                    uint64_t total_rows,
                    std::vector<uint8_t>& out) const {
    strata::dv::pack_rows_from_buf(src, row_bytes, total_rows, ordered_ids_, out);
  }

  // Verify prefix, uniqueness, bounds, and bidirectional mapping invariants.
  bool verify_prefix_invariant() const {
    if (tier1_size_ > tier2_size_) return false;
    if ((size_t)tier2_size_ != ordered_ids_.size()) return false;
    if (tok_to_short_.size() != (size_t)vocab_size_) return false;
    std::vector<uint8_t> seen(vocab_size_, 0);
    for (uint32_t i = 0; i < tier2_size_; ++i) {
      int32_t tok = ordered_ids_[i];
      if (tok < 0 || (uint32_t)tok >= vocab_size_) return false;
      if (seen[(size_t)tok]) return false;
      seen[(size_t)tok] = 1;
      if (to_token_id((int32_t)i, 2) != tok) return false;
      if (to_short_id(tok, 2) != (int32_t)i) return false;
      if (i < tier1_size_) {
        if (to_token_id((int32_t)i, 1) != tok) return false;
        if (to_short_id(tok, 1) != (int32_t)i) return false;
      } else {
        if (to_token_id((int32_t)i, 1) != -1) return false;
        if (to_short_id(tok, 1) != -1) return false;
      }
    }
    return true;
  }

 private:
  uint32_t vocab_size_ = 0;
  uint32_t tier1_size_ = 0;
  uint32_t tier2_size_ = 0;
  std::vector<int32_t> ordered_ids_;
  std::vector<int32_t> tok_to_short_;
};

} // namespace strata::spec
