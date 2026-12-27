#pragma once

// Pure C++20 zero-heap-after-init Segmented LRU (SLRU) cache controller for MoE experts.
// Manages (layer, expert_id) -> fixed VRAM slot_id mappings in strict O(1) time with:
//   - Two segments: Probation (default 35%) + Protected (65%) for 1-hit scan resistance.
//   - Optional outer-layer priority (front/back layers) in global pool mode via bounded
//     O(1) eviction/demotion bypass so cold inner-layer scans do not displace outer layers.
//   - Optional per-layer partitioned quotas with helper compute_outer_layer_quotas().
//   - Zero heap allocations after construction (intrusive doubly-linked lists + hash chains).
//   - Exact statistics: hits, misses, probation/protected hits, promotions, demotions,
//     evictions, and outer-layer hit/miss/eviction counters.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace strata::moe {

enum class Segment : uint8_t {
  Free = 0,
  Probation = 1,
  Protected = 2,
};

enum class PartitionMode : uint8_t {
  Global = 0,    // All layers share one SLRU pool.
  PerLayer = 1,  // Each layer owns an independent fixed-size SLRU slot range.
};

struct ExpertKey {
  int32_t layer = -1;
  int32_t expert_id = -1;

  constexpr bool valid() const noexcept { return layer >= 0 && expert_id >= 0; }
  constexpr bool operator==(const ExpertKey& o) const noexcept {
    return layer == o.layer && expert_id == o.expert_id;
  }
  constexpr bool operator!=(const ExpertKey& o) const noexcept { return !(*this == o); }
};

struct SlotInfo {
  int32_t slot_id = -1;
  ExpertKey key{};
  Segment segment = Segment::Free;
  bool is_outer = false;
};

struct AccessResult {
  int32_t slot_id = -1;
  bool hit = false;
  bool evicted = false;
  bool promoted = false;
  bool demoted = false;
  Segment segment = Segment::Free;
  ExpertKey evicted_key{};
};

struct EvictResult {
  int32_t slot_id = -1;
  ExpertKey evicted_key{};
  Segment previous_segment = Segment::Free;
};

struct CacheStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t probation_hits = 0;
  uint64_t protected_hits = 0;
  uint64_t admissions = 0;
  uint64_t promotions = 0;
  uint64_t demotions = 0;
  uint64_t evictions = 0;
  uint64_t outer_hits = 0;
  uint64_t outer_misses = 0;
  uint64_t outer_evictions = 0;

  constexpr uint64_t total_lookups() const noexcept { return hits + misses; }
  double hit_rate() const noexcept {
    const uint64_t total = hits + misses;
    return (total > 0) ? (static_cast<double>(hits) / static_cast<double>(total)) : 0.0;
  }
  double outer_hit_rate() const noexcept {
    const uint64_t total = outer_hits + outer_misses;
    return (total > 0) ? (static_cast<double>(outer_hits) / static_cast<double>(total)) : 0.0;
  }
};

struct LayerStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t promotions = 0;
  uint64_t evictions = 0;

  double hit_rate() const noexcept {
    const uint64_t total = hits + misses;
    return (total > 0) ? (static_cast<double>(hits) / static_cast<double>(total)) : 0.0;
  }
};

struct SlruConfig {
  // Global pool capacity (used when mode == PartitionMode::Global).
  int32_t capacity = 0;
  // Fraction of slots assigned to the Probation segment (default 35%).
  float probation_ratio = 0.35f;

  // Partition mode: single global pool vs fixed per-layer quotas.
  PartitionMode mode = PartitionMode::Global;
  // Total layer count (used for outer-layer detection and optional per-layer stats).
  int32_t num_layers = 0;
  // Per-layer slot capacities (used when mode == PartitionMode::PerLayer).
  // If empty in PerLayer mode, `capacity` is split using compute_outer_layer_quotas().
  std::vector<int32_t> per_layer_capacities{};

  // Outer-layer priority settings (front layers [0, outer_front_layers) and
  // back layers [num_layers - outer_back_layers, num_layers)).
  int32_t outer_front_layers = 0;
  int32_t outer_back_layers = 0;
  // Weight multiplier when auto-generating per-layer quotas in PerLayer mode.
  float outer_quota_weight = 2.0f;
  // Bounded constant-time scan depth from LRU tail to prefer evicting/demoting
  // inner-layer experts before outer-layer experts in Global mode (0 disables).
  int32_t outer_evict_bypass_limit = 8;

  // Enable per-layer statistics array (pre-allocated in constructor; capped safely).
  bool track_per_layer_stats = true;

  static SlruConfig make_global(int32_t capacity, float probation_ratio = 0.35f,
                                int32_t num_layers = 0, int32_t outer_front = 0,
                                int32_t outer_back = 0, int32_t outer_bypass_limit = 8) {
    SlruConfig c;
    c.mode = PartitionMode::Global;
    c.capacity = capacity;
    c.probation_ratio = probation_ratio;
    c.num_layers = num_layers;
    c.outer_front_layers = outer_front;
    c.outer_back_layers = outer_back;
    c.outer_evict_bypass_limit = outer_bypass_limit;
    return c;
  }

  static SlruConfig make_per_layer(std::vector<int32_t> quotas, float probation_ratio = 0.35f,
                                   int32_t outer_front = 0, int32_t outer_back = 0) {
    SlruConfig c;
    c.mode = PartitionMode::PerLayer;
    c.num_layers = static_cast<int32_t>(quotas.size());
    c.per_layer_capacities = std::move(quotas);
    c.probation_ratio = probation_ratio;
    c.outer_front_layers = outer_front;
    c.outer_back_layers = outer_back;
    c.outer_evict_bypass_limit = 0; // Independent partitions already isolate layers.
    return c;
  }
};

// Compute per-layer VRAM slot quotas summing strictly to `total_slots`,
// giving outer layers (first `outer_front` and last `outer_back`) weight `outer_weight`
// relative to inner layers (weight 1.0) using the largest-remainder method.
inline std::vector<int32_t> compute_outer_layer_quotas(int32_t num_layers, int32_t total_slots,
                                                       int32_t outer_front, int32_t outer_back,
                                                       float outer_weight = 2.0f,
                                                       int32_t min_per_layer = 0) {
  if (num_layers <= 0) return {};
  std::vector<int32_t> quotas(static_cast<size_t>(num_layers), 0);
  if (total_slots <= 0) return quotas;

  const int32_t front = std::max<int32_t>(0, outer_front);
  const int32_t back = std::max<int32_t>(0, outer_back);
  const double w_outer =
      (std::isfinite(outer_weight) && outer_weight > 0.0f) ? static_cast<double>(outer_weight) : 1.0;
  const int32_t clamped_min =
      std::max<int32_t>(0, std::min<int32_t>(min_per_layer, total_slots / num_layers));

  int32_t remaining = total_slots;
  if (clamped_min > 0) {
    for (int32_t& q : quotas) q = clamped_min;
    remaining -= clamped_min * num_layers;
  }
  if (remaining <= 0) return quotas;

  std::vector<uint8_t> is_outer(static_cast<size_t>(num_layers), 0);
  double weight_sum = 0.0;
  for (int32_t l = 0; l < num_layers; ++l) {
    const bool outer = (l < front) || (l >= num_layers - back);
    is_outer[static_cast<size_t>(l)] = outer ? 1 : 0;
    weight_sum += outer ? w_outer : 1.0;
  }
  if (weight_sum <= 0.0) return quotas;

  struct Remainder {
    int32_t layer;
    double frac;
    uint8_t outer;
  };
  std::vector<Remainder> rems;
  rems.reserve(static_cast<size_t>(num_layers));
  int32_t assigned = 0;
  for (int32_t l = 0; l < num_layers; ++l) {
    const double w = is_outer[static_cast<size_t>(l)] ? w_outer : 1.0;
    const double exact = (w / weight_sum) * static_cast<double>(remaining);
    const int32_t fl = static_cast<int32_t>(std::floor(exact));
    quotas[static_cast<size_t>(l)] += fl;
    assigned += fl;
    rems.push_back({l, exact - static_cast<double>(fl), is_outer[static_cast<size_t>(l)]});
  }

  int32_t leftover = remaining - assigned;
  std::stable_sort(rems.begin(), rems.end(), [](const Remainder& a, const Remainder& b) {
    if (std::fabs(a.frac - b.frac) > 1e-12) return a.frac > b.frac;
    if (a.outer != b.outer) return a.outer > b.outer;
    return a.layer < b.layer;
  });
  for (int32_t i = 0; i < leftover && i < num_layers; ++i) {
    quotas[static_cast<size_t>(rems[static_cast<size_t>(i)].layer)] += 1;
  }
  return quotas;
}

class SlruMoeCache {
 public:
  static constexpr int32_t kInvalidIdx = -1;
  static constexpr int32_t kMaxAutoStatsLayers = 1024;
  static constexpr int32_t kMaxBypassLimit = 64;

  explicit SlruMoeCache(const SlruConfig& raw_cfg = {}) { init(raw_cfg); }

  // Non-copyable / movable-default is clean; copy is also safe since all state is POD vectors.
  SlruMoeCache(const SlruMoeCache&) = default;
  SlruMoeCache& operator=(const SlruMoeCache&) = default;
  SlruMoeCache(SlruMoeCache&&) noexcept = default;
  SlruMoeCache& operator=(SlruMoeCache&&) noexcept = default;

  // (Re)initialize storage. This is the only place heap allocations occur.
  void init(const SlruConfig& raw_cfg) {
    cfg_ = sanitize_config(raw_cfg);

    slots_.clear();
    buckets_.clear();
    pools_.clear();
    layer_stats_.clear();
    stats_ = {};
    total_capacity_ = 0;
    bucket_mask_ = 0;

    if (cfg_.mode == PartitionMode::PerLayer) {
      const int32_t nl = static_cast<int32_t>(cfg_.per_layer_capacities.size());
      pools_.resize(static_cast<size_t>(nl));
      for (int32_t l = 0; l < nl; ++l) {
        const int32_t cap = std::max<int32_t>(0, cfg_.per_layer_capacities[static_cast<size_t>(l)]);
        pools_[static_cast<size_t>(l)] = make_pool(total_capacity_, cap, cfg_.probation_ratio);
        total_capacity_ += cap;
      }
    } else {
      const int32_t cap = std::max<int32_t>(0, cfg_.capacity);
      pools_.resize(1);
      pools_[0] = make_pool(0, cap, cfg_.probation_ratio);
      total_capacity_ = cap;
    }

    slots_.resize(static_cast<size_t>(total_capacity_));
    if (total_capacity_ > 0) {
      // Load factor <= 0.5 with power-of-two table size for fast bitmask indexing.
      size_t nb = 1;
      const size_t min_nb = static_cast<size_t>(total_capacity_) * 2u;
      while (nb < min_nb) nb <<= 1u;
      buckets_.assign(nb, kInvalidIdx);
      bucket_mask_ = nb - 1u;
    }

    if (cfg_.track_per_layer_stats && cfg_.num_layers > 0 && cfg_.num_layers <= kMaxAutoStatsLayers) {
      layer_stats_.resize(static_cast<size_t>(cfg_.num_layers));
    }

    reset_lists();
  }

  // Clear all entries and reset statistics with zero heap allocations.
  void reset() noexcept {
    stats_ = {};
    for (auto& ls : layer_stats_) ls = {};
    std::fill(buckets_.begin(), buckets_.end(), kInvalidIdx);
    reset_lists();
  }

  // Clear only statistics while keeping cached entries intact.
  void reset_stats() noexcept {
    stats_ = {};
    for (auto& ls : layer_stats_) ls = {};
  }

  const SlruConfig& config() const noexcept { return cfg_; }
  int32_t capacity() const noexcept { return total_capacity_; }
  int32_t pool_count() const noexcept { return static_cast<int32_t>(pools_.size()); }
  bool empty() const noexcept { return size() == 0; }

  int32_t size() const noexcept {
    int32_t n = 0;
    for (const auto& p : pools_) n += p.probation.count + p.protected_list.count;
    return n;
  }

  int32_t probation_capacity(int32_t pool_idx = 0) const noexcept {
    if (pool_idx < 0 || static_cast<size_t>(pool_idx) >= pools_.size()) return 0;
    return pools_[static_cast<size_t>(pool_idx)].probation_cap;
  }

  int32_t protected_capacity(int32_t pool_idx = 0) const noexcept {
    if (pool_idx < 0 || static_cast<size_t>(pool_idx) >= pools_.size()) return 0;
    return pools_[static_cast<size_t>(pool_idx)].protected_cap;
  }

  int32_t probation_size(int32_t pool_idx = 0) const noexcept {
    if (pool_idx < 0 || static_cast<size_t>(pool_idx) >= pools_.size()) return 0;
    return pools_[static_cast<size_t>(pool_idx)].probation.count;
  }

  int32_t protected_size(int32_t pool_idx = 0) const noexcept {
    if (pool_idx < 0 || static_cast<size_t>(pool_idx) >= pools_.size()) return 0;
    return pools_[static_cast<size_t>(pool_idx)].protected_list.count;
  }

  int32_t free_size(int32_t pool_idx = 0) const noexcept {
    if (pool_idx < 0 || static_cast<size_t>(pool_idx) >= pools_.size()) return 0;
    return pools_[static_cast<size_t>(pool_idx)].free_list.count;
  }

  // First global slot_id assigned to a layer (useful in PerLayer mode).
  int32_t layer_slot_offset(int32_t layer) const noexcept {
    if (cfg_.mode != PartitionMode::PerLayer) return 0;
    if (layer < 0 || static_cast<size_t>(layer) >= pools_.size()) return -1;
    return pools_[static_cast<size_t>(layer)].slot_offset;
  }

  int32_t layer_capacity(int32_t layer) const noexcept {
    if (cfg_.mode != PartitionMode::PerLayer) return total_capacity_;
    if (layer < 0 || static_cast<size_t>(layer) >= pools_.size()) return 0;
    return pools_[static_cast<size_t>(layer)].capacity;
  }

  bool is_outer_layer(int32_t layer) const noexcept {
    if (layer < 0) return false;
    if (cfg_.outer_front_layers > 0 && layer < cfg_.outer_front_layers) return true;
    if (cfg_.outer_back_layers > 0 && cfg_.num_layers > 0 &&
        layer >= cfg_.num_layers - cfg_.outer_back_layers) {
      return true;
    }
    return false;
  }

  // O(1) read-only lookup. Does NOT alter LRU ordering or statistics.
  std::optional<int32_t> lookup(int32_t layer, int32_t expert_id) const noexcept {
    const int32_t idx = find_slot(ExpertKey{layer, expert_id});
    if (idx == kInvalidIdx) return std::nullopt;
    return idx;
  }

  // O(1) read-only lookup returning slot metadata.
  std::optional<SlotInfo> inspect(int32_t layer, int32_t expert_id) const noexcept {
    const int32_t idx = find_slot(ExpertKey{layer, expert_id});
    if (idx == kInvalidIdx) return std::nullopt;
    const auto& s = slots_[static_cast<size_t>(idx)];
    return SlotInfo{idx, s.key, s.segment, is_outer_layer(s.key.layer)};
  }

  // O(1) read-only inspection of a slot by slot_id.
  std::optional<SlotInfo> slot_info(int32_t slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= total_capacity_) return std::nullopt;
    const auto& s = slots_[static_cast<size_t>(slot_id)];
    return SlotInfo{slot_id, s.key, s.segment, is_outer_layer(s.key.layer)};
  }

  // O(1) access-on-hit: updates statistics and promotes Probation -> Protected (or moves
  // Protected MRU). Returns slot_id on hit, std::nullopt on miss.
  std::optional<int32_t> touch(int32_t layer, int32_t expert_id) noexcept {
    const ExpertKey key{layer, expert_id};
    if (!key.valid() || total_capacity_ <= 0) {
      record_miss(layer);
      return std::nullopt;
    }
    const int32_t idx = find_slot(key);
    if (idx == kInvalidIdx) {
      record_miss(layer);
      return std::nullopt;
    }
    const int32_t p_idx = pool_index_for_layer(layer);
    if (p_idx == kInvalidIdx) {
      record_miss(layer);
      return std::nullopt;
    }
    bool promoted = false;
    bool demoted = false;
    on_hit_update(pools_[static_cast<size_t>(p_idx)], idx, promoted, demoted);
    return idx;
  }

  // O(1) admission after a cache miss (intended to be paired with touch()).
  // - If `key` is already resident, updates its LRU position without double-counting misses.
  // - Otherwise allocates a free slot or evicts a victim (Probation LRU first, with bounded
  //   outer-layer bypass in Global mode) and inserts `key` into Probation MRU (or Protected
  //   MRU only if probation_cap == 0).
  AccessResult admit(int32_t layer, int32_t expert_id) noexcept {
    AccessResult out;
    const ExpertKey key{layer, expert_id};
    if (!key.valid() || total_capacity_ <= 0) return out;
    const int32_t p_idx = pool_index_for_layer(layer);
    if (p_idx == kInvalidIdx) return out;
    Pool& pool = pools_[static_cast<size_t>(p_idx)];
    if (pool.capacity <= 0) return out;

    const int32_t existing = find_slot(key);
    if (existing != kInvalidIdx) {
      bool promoted = false;
      bool demoted = false;
      on_hit_update(pool, existing, promoted, demoted);
      out.slot_id = existing;
      out.hit = true;
      out.promoted = promoted;
      out.demoted = demoted;
      out.segment = slots_[static_cast<size_t>(existing)].segment;
      return out;
    }

    int32_t target_idx = kInvalidIdx;
    if (pool.free_list.count > 0) {
      target_idx = pop_back(pool.free_list);
    } else {
      const int32_t victim = select_evict_candidate(pool);
      if (victim == kInvalidIdx) return out;
      out.evicted = true;
      out.evicted_key = slots_[static_cast<size_t>(victim)].key;
      remove_from_segment(pool, victim);
      hash_erase(victim);
      record_eviction(out.evicted_key.layer);
      target_idx = victim;
    }

    SlotNode& node = slots_[static_cast<size_t>(target_idx)];
    node.key = key;
    if (pool.probation_cap > 0) {
      node.segment = Segment::Probation;
      push_front(pool.probation, target_idx);
    } else {
      node.segment = Segment::Protected;
      push_front(pool.protected_list, target_idx);
    }
    hash_insert(target_idx);
    stats_.admissions++;

    out.slot_id = target_idx;
    out.hit = false;
    out.segment = node.segment;
    return out;
  }

  // O(1) single-call access combining touch() and admit() with exact hit/miss accounting.
  AccessResult access(int32_t layer, int32_t expert_id) noexcept {
    const ExpertKey key{layer, expert_id};
    if (!key.valid() || total_capacity_ <= 0) {
      record_miss(layer);
      return {};
    }
    const int32_t p_idx = pool_index_for_layer(layer);
    if (p_idx == kInvalidIdx || pools_[static_cast<size_t>(p_idx)].capacity <= 0) {
      record_miss(layer);
      return {};
    }
    const int32_t existing = find_slot(key);
    if (existing != kInvalidIdx) {
      AccessResult out;
      on_hit_update(pools_[static_cast<size_t>(p_idx)], existing, out.promoted, out.demoted);
      out.slot_id = existing;
      out.hit = true;
      out.segment = slots_[static_cast<size_t>(existing)].segment;
      return out;
    }
    record_miss(layer);
    return admit(layer, expert_id);
  }

  // O(1) pin a resident slot so it cannot be evicted or demoted while active in a step.
  // Reference-counted (uint8_t) with overflow guard; returns false for invalid/free/saturated slots.
  bool pin_slot(int32_t slot_id) noexcept {
    if (slot_id < 0 || slot_id >= total_capacity_) return false;
    SlotNode& node = slots_[static_cast<size_t>(slot_id)];
    if (node.segment == Segment::Free) return false;
    if (node.pin_count == std::numeric_limits<uint8_t>::max()) return false;
    ++node.pin_count;
    return true;
  }

  // O(1) unpin a previously pinned slot; returns false if out of range or pin_count is already 0.
  bool unpin_slot(int32_t slot_id) noexcept {
    if (slot_id < 0 || slot_id >= total_capacity_) return false;
    SlotNode& node = slots_[static_cast<size_t>(slot_id)];
    if (node.pin_count == 0) return false;
    --node.pin_count;
    return true;
  }

  // O(1) query whether a slot is currently pinned.
  bool is_pinned(int32_t slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= total_capacity_) return false;
    return slots_[static_cast<size_t>(slot_id)].pin_count > 0;
  }

  // O(1) explicit eviction of one victim slot back to the Free list.
  // In PerLayer mode, `layer_for_pool` selects which layer's partition to evict from.
  std::optional<EvictResult> evict(int32_t layer_for_pool = 0) noexcept {
    if (total_capacity_ <= 0) return std::nullopt;
    const int32_t p_idx =
        (cfg_.mode == PartitionMode::PerLayer) ? pool_index_for_layer(layer_for_pool) : 0;
    if (p_idx == kInvalidIdx) return std::nullopt;
    Pool& pool = pools_[static_cast<size_t>(p_idx)];
    const int32_t victim = select_evict_candidate(pool);
    if (victim == kInvalidIdx) return std::nullopt;

    SlotNode& node = slots_[static_cast<size_t>(victim)];
    const EvictResult res{victim, node.key, node.segment};
    remove_from_segment(pool, victim);
    hash_erase(victim);
    node.key = ExpertKey{};
    node.segment = Segment::Free;
    node.pin_count = 0;
    push_front(pool.free_list, victim);
    record_eviction(res.evicted_key.layer);
    return res;
  }

  // O(1) invalidate a specific resident expert, returning its freed slot_id if present.
  std::optional<int32_t> invalidate(int32_t layer, int32_t expert_id) noexcept {
    const int32_t idx = find_slot(ExpertKey{layer, expert_id});
    if (idx == kInvalidIdx) return std::nullopt;
    const int32_t p_idx = pool_index_for_layer(layer);
    if (p_idx == kInvalidIdx) return std::nullopt;
    Pool& pool = pools_[static_cast<size_t>(p_idx)];
    SlotNode& node = slots_[static_cast<size_t>(idx)];
    remove_from_segment(pool, idx);
    hash_erase(idx);
    node.key = ExpertKey{};
    node.segment = Segment::Free;
    node.pin_count = 0;
    push_front(pool.free_list, idx);
    return idx;
  }

  const CacheStats& stats() const noexcept { return stats_; }

  std::optional<LayerStats> layer_stats(int32_t layer) const noexcept {
    if (layer < 0 || static_cast<size_t>(layer) >= layer_stats_.size()) return std::nullopt;
    return layer_stats_[static_cast<size_t>(layer)];
  }

  void print_stats(FILE* fp = stdout, const char* tag = "SLRU-MOE") const {
    if (!fp) return;
    std::fprintf(
        fp,
        "[%s] mode=%s cap=%d used=%d (prob=%d prot=%d) "
        "lookups=%llu hit=%.2f%% (prob=%llu prot=%llu) "
        "outer_hit=%.2f%% admit=%llu promote=%llu demote=%llu evict=%llu (outer=%llu)\n",
        tag ? tag : "SLRU-MOE",
        (cfg_.mode == PartitionMode::PerLayer) ? "per_layer" : "global",
        total_capacity_, size(), total_probation_size(), total_protected_size(),
        static_cast<unsigned long long>(stats_.total_lookups()), stats_.hit_rate() * 100.0,
        static_cast<unsigned long long>(stats_.probation_hits),
        static_cast<unsigned long long>(stats_.protected_hits), stats_.outer_hit_rate() * 100.0,
        static_cast<unsigned long long>(stats_.admissions),
        static_cast<unsigned long long>(stats_.promotions),
        static_cast<unsigned long long>(stats_.demotions),
        static_cast<unsigned long long>(stats_.evictions),
        static_cast<unsigned long long>(stats_.outer_evictions));
  }

  // Structural invariant checker for unit testing and debug verification.
  bool verify_invariants() const noexcept {
    if (static_cast<int32_t>(slots_.size()) != total_capacity_) return false;
    int32_t active_total = 0;

    for (size_t pi = 0; pi < pools_.size(); ++pi) {
      const Pool& pool = pools_[pi];
      if (pool.probation.count + pool.protected_list.count + pool.free_list.count != pool.capacity) {
        return false;
      }
      if (pool.protected_list.count > pool.protected_cap) return false;
      if (!verify_list(pool.free_list, Segment::Free, pool.slot_offset, pool.capacity)) return false;
      if (!verify_list(pool.probation, Segment::Probation, pool.slot_offset, pool.capacity)) {
        return false;
      }
      if (!verify_list(pool.protected_list, Segment::Protected, pool.slot_offset, pool.capacity)) {
        return false;
      }
      active_total += pool.probation.count + pool.protected_list.count;
    }

    // Verify hash table counts and bidirectional chain consistency.
    int32_t hash_entries = 0;
    for (size_t b = 0; b < buckets_.size(); ++b) {
      int32_t prev = kInvalidIdx;
      int32_t cur = buckets_[b];
      int32_t steps = 0;
      while (cur != kInvalidIdx) {
        if (++steps > total_capacity_) return false;
        if (cur < 0 || cur >= total_capacity_) return false;
        const SlotNode& n = slots_[static_cast<size_t>(cur)];
        if (n.hash_prev != prev) return false;
        if (n.segment == Segment::Free || !n.key.valid()) return false;
        if (bucket_index(n.key) != b) return false;
        if (find_slot(n.key) != cur) return false;
        prev = cur;
        cur = n.hash_next;
        ++hash_entries;
      }
    }
    if (hash_entries != active_total) return false;

    for (int32_t i = 0; i < total_capacity_; ++i) {
      const SlotNode& n = slots_[static_cast<size_t>(i)];
      if (n.segment == Segment::Free) {
        if (n.hash_prev != kInvalidIdx || n.hash_next != kInvalidIdx || n.pin_count != 0) {
          return false;
        }
      } else {
        if (find_slot(n.key) != i) return false;
      }
    }
    return true;
  }

 private:
  struct SlotNode {
    ExpertKey key{};
    Segment segment = Segment::Free;
    uint8_t pin_count = 0;
    int32_t prev = kInvalidIdx;
    int32_t next = kInvalidIdx;
    int32_t hash_prev = kInvalidIdx;
    int32_t hash_next = kInvalidIdx;
  };

  struct List {
    int32_t head = kInvalidIdx; // MRU
    int32_t tail = kInvalidIdx; // LRU
    int32_t count = 0;
  };

  struct Pool {
    int32_t slot_offset = 0;
    int32_t capacity = 0;
    int32_t probation_cap = 0;
    int32_t protected_cap = 0;
    List free_list{};
    List probation{};
    List protected_list{};
  };

  static SlruConfig sanitize_config(const SlruConfig& in) {
    SlruConfig c = in;
    if (!std::isfinite(c.probation_ratio)) {
      c.probation_ratio = 0.35f;
    } else {
      c.probation_ratio = std::max(0.0f, std::min(1.0f, c.probation_ratio));
    }
    c.capacity = std::max<int32_t>(0, c.capacity);
    c.num_layers = std::max<int32_t>(0, c.num_layers);
    c.outer_front_layers = std::max<int32_t>(0, c.outer_front_layers);
    c.outer_back_layers = std::max<int32_t>(0, c.outer_back_layers);
    if (!std::isfinite(c.outer_quota_weight) || c.outer_quota_weight <= 0.0f) {
      c.outer_quota_weight = 1.0f;
    }
    c.outer_evict_bypass_limit =
        std::max<int32_t>(0, std::min<int32_t>(kMaxBypassLimit, c.outer_evict_bypass_limit));

    if (c.mode == PartitionMode::PerLayer) {
      if (c.per_layer_capacities.empty() && c.num_layers > 0 && c.capacity > 0) {
        c.per_layer_capacities = compute_outer_layer_quotas(
            c.num_layers, c.capacity, c.outer_front_layers, c.outer_back_layers,
            c.outer_quota_weight);
      } else {
        for (int32_t& q : c.per_layer_capacities) q = std::max<int32_t>(0, q);
        if (c.num_layers == 0) {
          c.num_layers = static_cast<int32_t>(c.per_layer_capacities.size());
        }
      }
    }
    return c;
  }

  static Pool make_pool(int32_t offset, int32_t cap, float prob_ratio) noexcept {
    Pool p;
    p.slot_offset = offset;
    p.capacity = cap;
    if (cap <= 0) {
      p.probation_cap = 0;
      p.protected_cap = 0;
    } else if (cap == 1) {
      p.probation_cap = (prob_ratio <= 0.0f) ? 0 : 1;
      p.protected_cap = cap - p.probation_cap;
    } else if (prob_ratio <= 0.0f) {
      p.probation_cap = 0;
      p.protected_cap = cap;
    } else if (prob_ratio >= 1.0f) {
      p.probation_cap = cap;
      p.protected_cap = 0;
    } else {
      int32_t pc = static_cast<int32_t>(std::lround(static_cast<double>(cap) * prob_ratio));
      pc = std::max<int32_t>(1, std::min<int32_t>(cap - 1, pc));
      p.probation_cap = pc;
      p.protected_cap = cap - pc;
    }
    return p;
  }

  void reset_lists() noexcept {
    for (auto& pool : pools_) {
      pool.free_list = {};
      pool.probation = {};
      pool.protected_list = {};
      for (int32_t i = pool.capacity - 1; i >= 0; --i) {
        const int32_t slot_id = pool.slot_offset + i;
        SlotNode& n = slots_[static_cast<size_t>(slot_id)];
        n = SlotNode{};
        push_front(pool.free_list, slot_id);
      }
    }
  }

  int32_t total_probation_size() const noexcept {
    int32_t n = 0;
    for (const auto& p : pools_) n += p.probation.count;
    return n;
  }

  int32_t total_protected_size() const noexcept {
    int32_t n = 0;
    for (const auto& p : pools_) n += p.protected_list.count;
    return n;
  }

  int32_t pool_index_for_layer(int32_t layer) const noexcept {
    if (pools_.empty()) return kInvalidIdx;
    if (cfg_.mode == PartitionMode::PerLayer) {
      if (layer < 0 || static_cast<size_t>(layer) >= pools_.size()) return kInvalidIdx;
      return layer;
    }
    return 0;
  }

  static uint64_t mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  size_t bucket_index(const ExpertKey& key) const noexcept {
    const uint64_t packed =
        (static_cast<uint64_t>(static_cast<uint32_t>(key.layer)) << 32u) |
        static_cast<uint64_t>(static_cast<uint32_t>(key.expert_id));
    return static_cast<size_t>(mix64(packed)) & bucket_mask_;
  }

  int32_t find_slot(const ExpertKey& key) const noexcept {
    if (!key.valid() || buckets_.empty()) return kInvalidIdx;
    int32_t cur = buckets_[bucket_index(key)];
    while (cur != kInvalidIdx) {
      const SlotNode& n = slots_[static_cast<size_t>(cur)];
      if (n.key == key) return cur;
      cur = n.hash_next;
    }
    return kInvalidIdx;
  }

  void hash_insert(int32_t idx) noexcept {
    SlotNode& n = slots_[static_cast<size_t>(idx)];
    const size_t b = bucket_index(n.key);
    const int32_t old_head = buckets_[b];
    n.hash_prev = kInvalidIdx;
    n.hash_next = old_head;
    if (old_head != kInvalidIdx) {
      slots_[static_cast<size_t>(old_head)].hash_prev = idx;
    }
    buckets_[b] = idx;
  }

  void hash_erase(int32_t idx) noexcept {
    SlotNode& n = slots_[static_cast<size_t>(idx)];
    const size_t b = bucket_index(n.key);
    if (n.hash_prev != kInvalidIdx) {
      slots_[static_cast<size_t>(n.hash_prev)].hash_next = n.hash_next;
    } else {
      buckets_[b] = n.hash_next;
    }
    if (n.hash_next != kInvalidIdx) {
      slots_[static_cast<size_t>(n.hash_next)].hash_prev = n.hash_prev;
    }
    n.hash_prev = kInvalidIdx;
    n.hash_next = kInvalidIdx;
  }

  void push_front(List& lst, int32_t idx) noexcept {
    SlotNode& n = slots_[static_cast<size_t>(idx)];
    n.prev = kInvalidIdx;
    n.next = lst.head;
    if (lst.head != kInvalidIdx) {
      slots_[static_cast<size_t>(lst.head)].prev = idx;
    } else {
      lst.tail = idx;
    }
    lst.head = idx;
    lst.count++;
  }

  void remove_node(List& lst, int32_t idx) noexcept {
    SlotNode& n = slots_[static_cast<size_t>(idx)];
    if (n.prev != kInvalidIdx) {
      slots_[static_cast<size_t>(n.prev)].next = n.next;
    } else {
      lst.head = n.next;
    }
    if (n.next != kInvalidIdx) {
      slots_[static_cast<size_t>(n.next)].prev = n.prev;
    } else {
      lst.tail = n.prev;
    }
    n.prev = kInvalidIdx;
    n.next = kInvalidIdx;
    lst.count--;
  }

  int32_t pop_back(List& lst) noexcept {
    const int32_t idx = lst.tail;
    if (idx != kInvalidIdx) remove_node(lst, idx);
    return idx;
  }

  void remove_from_segment(Pool& pool, int32_t idx) noexcept {
    const Segment seg = slots_[static_cast<size_t>(idx)].segment;
    if (seg == Segment::Probation) {
      remove_node(pool.probation, idx);
    } else if (seg == Segment::Protected) {
      remove_node(pool.protected_list, idx);
    }
  }

  // Select LRU tail victim, skipping pinned slots and using bounded O(1) outer-layer bypass in
  // Global mode. Returns kInvalidIdx if every node in `lst` is pinned.
  int32_t pick_tail_prefer_inner(const List& lst) const noexcept {
    if (lst.tail == kInvalidIdx) return kInvalidIdx;
    const int32_t bypass = (cfg_.mode == PartitionMode::Global) ? cfg_.outer_evict_bypass_limit : 0;
    int32_t first_unpinned = kInvalidIdx;
    int32_t outer_skipped = 0;
    int32_t cur = lst.tail;
    while (cur != kInvalidIdx) {
      const SlotNode& n = slots_[static_cast<size_t>(cur)];
      if (n.pin_count == 0) {
        if (first_unpinned == kInvalidIdx) first_unpinned = cur;
        if (bypass <= 0 || !is_outer_layer(n.key.layer)) {
          return cur;
        }
        ++outer_skipped;
        if (outer_skipped >= bypass) {
          return first_unpinned;
        }
      }
      cur = n.prev;
    }
    return first_unpinned;
  }

  int32_t select_evict_candidate(const Pool& pool) const noexcept {
    if (pool.probation.count > 0) {
      const int32_t victim = pick_tail_prefer_inner(pool.probation);
      if (victim != kInvalidIdx) return victim;
    }
    if (pool.protected_list.count > 0) {
      return pick_tail_prefer_inner(pool.protected_list);
    }
    return kInvalidIdx;
  }

  void on_hit_update(Pool& pool, int32_t idx, bool& out_promoted, bool& out_demoted) noexcept {
    out_promoted = false;
    out_demoted = false;
    SlotNode& n = slots_[static_cast<size_t>(idx)];
    const int32_t layer = n.key.layer;

    stats_.hits++;
    if (is_outer_layer(layer)) stats_.outer_hits++;
    if (layer >= 0 && static_cast<size_t>(layer) < layer_stats_.size()) {
      layer_stats_[static_cast<size_t>(layer)].hits++;
    }

    if (n.segment == Segment::Protected) {
      stats_.protected_hits++;
      if (pool.protected_list.head != idx) {
        remove_node(pool.protected_list, idx);
        push_front(pool.protected_list, idx);
      }
      return;
    }

    // Segment::Probation hit -> promote to Protected if protected_cap > 0.
    stats_.probation_hits++;
    if (pool.protected_cap <= 0) {
      if (pool.probation.head != idx) {
        remove_node(pool.probation, idx);
        push_front(pool.probation, idx);
      }
      return;
    }

    if (pool.protected_list.count >= pool.protected_cap) {
      const int32_t dem = pick_tail_prefer_inner(pool.protected_list);
      if (dem == kInvalidIdx) {
        // Every Protected slot is pinned; keep hit slot at Probation MRU to preserve capacity.
        if (pool.probation.head != idx) {
          remove_node(pool.probation, idx);
          push_front(pool.probation, idx);
        }
        return;
      }
      remove_node(pool.probation, idx);
      remove_node(pool.protected_list, dem);
      slots_[static_cast<size_t>(dem)].segment = Segment::Probation;
      push_front(pool.probation, dem);
      stats_.demotions++;
      out_demoted = true;
    } else {
      remove_node(pool.probation, idx);
    }
    n.segment = Segment::Protected;
    push_front(pool.protected_list, idx);
    stats_.promotions++;
    if (layer >= 0 && static_cast<size_t>(layer) < layer_stats_.size()) {
      layer_stats_[static_cast<size_t>(layer)].promotions++;
    }
    out_promoted = true;
  }

  void record_miss(int32_t layer) noexcept {
    stats_.misses++;
    if (is_outer_layer(layer)) stats_.outer_misses++;
    if (layer >= 0 && static_cast<size_t>(layer) < layer_stats_.size()) {
      layer_stats_[static_cast<size_t>(layer)].misses++;
    }
  }

  void record_eviction(int32_t layer) noexcept {
    stats_.evictions++;
    if (is_outer_layer(layer)) stats_.outer_evictions++;
    if (layer >= 0 && static_cast<size_t>(layer) < layer_stats_.size()) {
      layer_stats_[static_cast<size_t>(layer)].evictions++;
    }
  }

  bool verify_list(const List& lst, Segment expected_seg, int32_t offset,
                   int32_t cap) const noexcept {
    if (lst.count == 0) return lst.head == kInvalidIdx && lst.tail == kInvalidIdx;
    int32_t prev = kInvalidIdx;
    int32_t cur = lst.head;
    int32_t seen = 0;
    while (cur != kInvalidIdx) {
      if (cur < offset || cur >= offset + cap) return false;
      const SlotNode& n = slots_[static_cast<size_t>(cur)];
      if (n.segment != expected_seg || n.prev != prev) return false;
      prev = cur;
      cur = n.next;
      if (++seen > cap) return false;
    }
    return prev == lst.tail && seen == lst.count;
  }

  SlruConfig cfg_{};
  int32_t total_capacity_ = 0;
  size_t bucket_mask_ = 0;
  std::vector<SlotNode> slots_{};
  std::vector<int32_t> buckets_{};
  std::vector<Pool> pools_{};
  std::vector<LayerStats> layer_stats_{};
  CacheStats stats_{};
};

} // namespace strata::moe
