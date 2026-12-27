// Offline CPU unit test for strata::moe::SlruMoeCache and compute_outer_layer_quotas.
// Requires NO GPU, NO GGUF, NO HAL runtime.
// Build & run:
//   clang++ -std=c++20 -O2 -Wall -Wextra -I. tests/test_slru_moe_cache.cpp -o test_slru_moe_cache

#include "../slru_moe_cache.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <numeric>
#include <vector>

// Global operator new counter to verify zero heap allocations after cache init.
namespace {
thread_local bool g_track_allocs = false;
thread_local uint64_t g_alloc_count = 0;
} // namespace

void* operator new(std::size_t size) {
  if (g_track_allocs) ++g_alloc_count;
  void* p = std::malloc(size == 0 ? 1 : size);
  if (!p) throw std::bad_alloc();
  return p;
}

void operator delete(void* ptr) noexcept {
  std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
  std::free(ptr);
}

#define MOE_CHECK(cond)                                                                    \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::fprintf(stderr, "MOE_CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__);   \
      std::abort();                                                                        \
    }                                                                                      \
  } while (0)

namespace {

static void test_zero_and_tiny_capacities() {
  using namespace strata::moe;

  // Capacity 0: completely safe no-op cache.
  SlruMoeCache empty(SlruConfig::make_global(0));
  MOE_CHECK(empty.capacity() == 0);
  MOE_CHECK(!empty.lookup(0, 0).has_value());
  MOE_CHECK(!empty.touch(0, 0).has_value());
  auto ar0 = empty.access(0, 0);
  MOE_CHECK(ar0.slot_id == -1 && !ar0.hit && !ar0.evicted);
  MOE_CHECK(!empty.evict().has_value());
  MOE_CHECK(empty.stats().misses == 2 && empty.stats().hits == 0);
  MOE_CHECK(empty.verify_invariants());

  // Capacity 1: degenerates to 1-slot probation cache.
  SlruMoeCache one(SlruConfig::make_global(1, 0.35f));
  MOE_CHECK(one.probation_capacity() == 1 && one.protected_capacity() == 0);
  auto r1 = one.access(0, 10);
  MOE_CHECK(r1.slot_id == 0 && !r1.hit && !r1.evicted && r1.segment == Segment::Probation);
  auto r2 = one.access(0, 10);
  MOE_CHECK(r2.slot_id == 0 && r2.hit && !r2.promoted && r2.segment == Segment::Probation);
  auto r3 = one.access(0, 11);
  MOE_CHECK(r3.slot_id == 0 && !r3.hit && r3.evicted && r3.evicted_key == (ExpertKey{0, 10}));
  MOE_CHECK(one.verify_invariants());

  // Capacity 2 with default 35% probation -> 1 probation + 1 protected.
  SlruMoeCache two(SlruConfig::make_global(2, 0.35f));
  MOE_CHECK(two.probation_capacity() == 1 && two.protected_capacity() == 1);
  MOE_CHECK(two.verify_invariants());

  // Invalid config sanitization (NaN ratio, negative capacity, invalid keys).
  SlruConfig bad;
  bad.capacity = 10;
  bad.probation_ratio = std::numeric_limits<float>::quiet_NaN();
  bad.outer_quota_weight = -3.0f;
  bad.outer_evict_bypass_limit = 9999;
  SlruMoeCache san(bad);
  MOE_CHECK(std::fabs(san.config().probation_ratio - 0.35f) < 1e-6f);
  // Note: float 0.35f is 0.349999994..., so lround(10 * 0.35f) == 3.
  MOE_CHECK(san.probation_capacity() == 3 && san.protected_capacity() == 7);
  MOE_CHECK(san.config().outer_evict_bypass_limit == SlruMoeCache::kMaxBypassLimit);
  MOE_CHECK(!san.lookup(-1, 0).has_value());
  MOE_CHECK(!san.lookup(0, -5).has_value());
  MOE_CHECK(san.access(-1, 3).slot_id == -1);
  MOE_CHECK(san.verify_invariants());

  // Default 35% split check on 100 slots.
  SlruMoeCache c100(SlruConfig::make_global(100));
  MOE_CHECK(c100.probation_capacity() == 35 && c100.protected_capacity() == 65);

  std::printf("[PASS] test_zero_and_tiny_capacities\n");
}

static void test_basic_slru_lifecycle_and_evict_invalidate() {
  using namespace strata::moe;

  // 10 slots, 40% probation -> 4 probation, 6 protected.
  SlruMoeCache cache(SlruConfig::make_global(10, 0.4f));
  MOE_CHECK(cache.probation_capacity() == 4 && cache.protected_capacity() == 6);

  // lookup() is read-only and must not affect stats or segment.
  MOE_CHECK(!cache.lookup(0, 1).has_value());
  MOE_CHECK(cache.stats().total_lookups() == 0);

  // Two-step touch() + admit() must count miss exactly once.
  MOE_CHECK(!cache.touch(0, 1).has_value());
  MOE_CHECK(cache.stats().misses == 1);
  auto a1 = cache.admit(0, 1);
  MOE_CHECK(a1.slot_id >= 0 && !a1.hit && !a1.evicted && a1.segment == Segment::Probation);
  MOE_CHECK(cache.stats().misses == 1 && cache.stats().admissions == 1);

  // Read-only lookup does not promote.
  MOE_CHECK(cache.lookup(0, 1) == a1.slot_id);
  MOE_CHECK(cache.inspect(0, 1)->segment == Segment::Probation);
  MOE_CHECK(cache.stats().promotions == 0);

  // Second touch promotes Probation -> Protected.
  auto h1 = cache.touch(0, 1);
  MOE_CHECK(h1 == a1.slot_id);
  MOE_CHECK(cache.inspect(0, 1)->segment == Segment::Protected);
  MOE_CHECK(cache.stats().hits == 1 && cache.stats().probation_hits == 1);
  MOE_CHECK(cache.stats().promotions == 1 && cache.stats().demotions == 0);

  // Third touch hits inside Protected.
  MOE_CHECK(cache.touch(0, 1) == a1.slot_id);
  MOE_CHECK(cache.stats().hits == 2 && cache.stats().protected_hits == 1);

  // Calling admit() on an already-resident expert does not double-insert or inflate admissions.
  auto dup = cache.admit(0, 1);
  MOE_CHECK(dup.hit && dup.slot_id == a1.slot_id && cache.stats().admissions == 1);
  MOE_CHECK(cache.size() == 1);

  // Explicit invalidate frees the slot.
  auto freed = cache.invalidate(0, 1);
  MOE_CHECK(freed == a1.slot_id);
  MOE_CHECK(!cache.lookup(0, 1).has_value());
  MOE_CHECK(cache.size() == 0 && cache.free_size() == 10);
  MOE_CHECK(cache.verify_invariants());

  // Explicit evict on empty cache returns nullopt; on populated cache evicts LRU probation.
  MOE_CHECK(!cache.evict().has_value());
  cache.access(0, 10);
  cache.access(0, 11);
  auto ev = cache.evict();
  MOE_CHECK(ev.has_value() && ev->evicted_key == (ExpertKey{0, 10}));
  MOE_CHECK(ev->previous_segment == Segment::Probation);
  MOE_CHECK(cache.stats().evictions == 1 && cache.size() == 1);
  MOE_CHECK(cache.verify_invariants());

  // reset() clears everything without losing capacity.
  cache.reset();
  MOE_CHECK(cache.size() == 0 && cache.free_size() == 10 && cache.capacity() == 10);
  MOE_CHECK(cache.stats().total_lookups() == 0 && cache.stats().evictions == 0);
  MOE_CHECK(cache.verify_invariants());

  std::printf("[PASS] test_basic_slru_lifecycle_and_evict_invalidate\n");
}

static void test_scan_resistance() {
  using namespace strata::moe;

  // 20 slots, 35% probation -> 7 probation, 13 protected.
  SlruMoeCache cache(SlruConfig::make_global(20, 0.35f, 40));

  // Warm 10 hot experts (layer 10, experts 0..9) and touch each twice so all live in Protected.
  for (int32_t e = 0; e < 10; ++e) {
    auto r1 = cache.access(10, e);
    MOE_CHECK(!r1.hit && r1.segment == Segment::Probation);
    auto r2 = cache.access(10, e);
    MOE_CHECK(r2.hit && r2.promoted && r2.segment == Segment::Protected);
  }
  MOE_CHECK(cache.protected_size() == 10 && cache.probation_size() == 0);

  // Stream a massive 1-hit cold scan of 200 distinct experts (even from outer layer 0!).
  for (int32_t i = 0; i < 200; ++i) {
    auto r = cache.access(0, 1000 + i);
    MOE_CHECK(!r.hit && r.segment == Segment::Probation);
  }

  // Every single hot Protected expert MUST still be resident and hit immediately!
  for (int32_t e = 0; e < 10; ++e) {
    auto info = cache.inspect(10, e);
    MOE_CHECK(info.has_value() && info->segment == Segment::Protected);
    auto h = cache.touch(10, e);
    MOE_CHECK(h.has_value() && h == info->slot_id);
  }
  MOE_CHECK(cache.protected_size() == 10 && cache.probation_size() == 10);
  MOE_CHECK(cache.verify_invariants());

  std::printf("[PASS] test_scan_resistance\n");
}

static void test_promotion_demotion_balance() {
  using namespace strata::moe;

  // 6 slots, probation=2, protected=4.
  SlruMoeCache cache(SlruConfig::make_global(6, 0.35f));
  MOE_CHECK(cache.probation_capacity() == 2 && cache.protected_capacity() == 4);

  // Promote 4 experts (0..3) into Protected so it is full.
  for (int32_t e = 0; e < 4; ++e) {
    cache.access(5, e);
    cache.access(5, e);
  }
  MOE_CHECK(cache.protected_size() == 4 && cache.probation_size() == 0);
  MOE_CHECK(cache.stats().demotions == 0);

  // Admit expert 4 (in Probation) and promote it -> Protected LRU (expert 0) must demote to Probation.
  cache.access(5, 4);
  auto promo = cache.access(5, 4);
  MOE_CHECK(promo.hit && promo.promoted && promo.demoted);
  MOE_CHECK(cache.protected_size() == 4 && cache.probation_size() == 1);
  MOE_CHECK(cache.stats().demotions == 1);
  MOE_CHECK(cache.inspect(5, 0)->segment == Segment::Probation);
  MOE_CHECK(cache.inspect(5, 4)->segment == Segment::Protected);
  MOE_CHECK(cache.verify_invariants());

  std::printf("[PASS] test_promotion_demotion_balance\n");
}

static void test_outer_layer_priority_global() {
  using namespace strata::moe;

  // 40 layers, front 4 (0..3) and back 4 (36..39) are outer layers.
  // 4 slots, 50% -> 2 probation, 2 protected, bypass limit = 4.
  SlruMoeCache cache(SlruConfig::make_global(4, 0.5f, 40, 4, 4, 4));
  MOE_CHECK(cache.is_outer_layer(0) && cache.is_outer_layer(3));
  MOE_CHECK(!cache.is_outer_layer(4) && !cache.is_outer_layer(35));
  MOE_CHECK(cache.is_outer_layer(36) && cache.is_outer_layer(39));

  // Admit outer layer 0 expert (oldest, LRU tail) then inner layer 15 expert (newer).
  cache.access(0, 1);
  cache.access(15, 2);
  cache.access(15, 3);
  cache.access(15, 4);
  // All 4 slots full in Probation; oldest is (0, 1) which is an outer layer.
  // Admit one more inner layer expert: bypass MUST evict inner (15, 2), keeping outer (0, 1)!
  auto ev_res = cache.access(20, 5);
  MOE_CHECK(ev_res.evicted && ev_res.evicted_key == (ExpertKey{15, 2}));
  MOE_CHECK(cache.lookup(0, 1).has_value());
  MOE_CHECK(cache.stats().outer_evictions == 0);
  MOE_CHECK(cache.verify_invariants());

  // Also test Protected demotion preference: outer layer stays Protected over inner layer.
  cache.reset();
  cache.access(39, 10); // outer back layer
  cache.access(39, 10); // promote -> Protected LRU
  cache.access(12, 20); // inner layer
  cache.access(12, 20); // promote -> Protected MRU
  MOE_CHECK(cache.protected_size() == 2);

  // Promote a 3rd expert (18, 30): inner (12, 20) should be demoted instead of outer (39, 10).
  cache.access(18, 30);
  auto pr = cache.access(18, 30);
  MOE_CHECK(pr.promoted && pr.demoted);
  MOE_CHECK(cache.inspect(39, 10)->segment == Segment::Protected);
  MOE_CHECK(cache.inspect(12, 20)->segment == Segment::Probation);
  MOE_CHECK(cache.verify_invariants());

  std::printf("[PASS] test_outer_layer_priority_global\n");
}

static void test_per_layer_quotas_and_isolation() {
  using namespace strata::moe;

  // Test compute_outer_layer_quotas invariants on 40 layers, 256 slots, outer 4+4, weight 2.0.
  auto quotas = compute_outer_layer_quotas(40, 256, 4, 4, 2.0f, 2);
  MOE_CHECK(quotas.size() == 40);
  int32_t sum = std::accumulate(quotas.begin(), quotas.end(), 0);
  MOE_CHECK(sum == 256);
  for (int32_t l = 0; l < 40; ++l) {
    MOE_CHECK(quotas[static_cast<size_t>(l)] >= 2);
  }
  // Outer layers must receive strictly more slots than inner layers.
  MOE_CHECK(quotas[0] > quotas[20]);
  MOE_CHECK(quotas[39] > quotas[20]);

  // Verify PerLayer cache mode isolates eviction between layers and maps global slot IDs cleanly.
  std::vector<int32_t> q = {4, 2, 0, 4}; // layer 2 disabled (0 slots)
  SlruMoeCache cache(SlruConfig::make_per_layer(q, 0.35f, 1, 1));
  MOE_CHECK(cache.capacity() == 10);
  MOE_CHECK(cache.layer_slot_offset(0) == 0 && cache.layer_capacity(0) == 4);
  MOE_CHECK(cache.layer_slot_offset(1) == 4 && cache.layer_capacity(1) == 2);
  MOE_CHECK(cache.layer_slot_offset(2) == 6 && cache.layer_capacity(2) == 0);
  MOE_CHECK(cache.layer_slot_offset(3) == 6 && cache.layer_capacity(3) == 4);

  // Layer 2 has 0 slots -> safe miss/no-op.
  MOE_CHECK(cache.access(2, 0).slot_id == -1);

  // Fill layer 0 (4 slots) and flood layer 1 (2 slots) with 50 experts.
  for (int32_t e = 0; e < 4; ++e) {
    auto r = cache.access(0, e);
    MOE_CHECK(r.slot_id >= 0 && r.slot_id < 4);
  }
  for (int32_t e = 0; e < 50; ++e) {
    auto r = cache.access(1, e);
    MOE_CHECK(r.slot_id >= 4 && r.slot_id < 6);
  }

  // Layer 0 experts must be completely untouched by layer 1 thrashing!
  for (int32_t e = 0; e < 4; ++e) {
    MOE_CHECK(cache.lookup(0, e).has_value());
  }
  // Explicit evict on layer 1 only touches layer 1.
  auto ev1 = cache.evict(1);
  MOE_CHECK(ev1.has_value() && ev1->evicted_key.layer == 1);
  MOE_CHECK(cache.free_size(1) == 1 && cache.free_size(0) == 0);
  MOE_CHECK(cache.verify_invariants());

  // Per-layer stats check.
  auto ls0 = cache.layer_stats(0);
  auto ls1 = cache.layer_stats(1);
  MOE_CHECK(ls0.has_value() && ls0->misses == 4);
  MOE_CHECK(ls1.has_value() && ls1->misses == 50 && ls1->evictions == 49);

  std::printf("[PASS] test_per_layer_quotas_and_isolation\n");
}

static void test_zero_heap_alloc_and_randomized_invariants() {
  using namespace strata::moe;

  // Global mode with 128 slots, 40 layers, outer 4+4.
  SlruMoeCache cache(SlruConfig::make_global(128, 0.35f, 40, 4, 4, 8));

  // Verify zero heap allocations across 100,000 mixed hot-path operations.
  uint64_t rng = 0x123456789abcdef0ULL;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return static_cast<uint32_t>(rng);
  };

  g_alloc_count = 0;
  g_track_allocs = true;

  for (int i = 0; i < 100000; ++i) {
    const int32_t layer = static_cast<int32_t>(next_u32() % 40u);
    // Skewed workload: 70% hot set (experts 0..7), 30% cold tail (experts 8..255).
    const uint32_t p = next_u32() % 100u;
    const int32_t exp = (p < 70u) ? static_cast<int32_t>(next_u32() % 8u)
                                  : static_cast<int32_t>(8u + (next_u32() % 248u));
    const uint32_t op = next_u32() % 20u;
    if (op == 0) {
      (void)cache.invalidate(layer, exp);
    } else if (op == 1) {
      (void)cache.evict();
    } else if (op == 2) {
      (void)cache.lookup(layer, exp);
    } else if (op == 3) {
      if (!cache.touch(layer, exp).has_value()) {
        (void)cache.admit(layer, exp);
      }
    } else {
      (void)cache.access(layer, exp);
    }

    if ((i & 4095) == 0) {
      MOE_CHECK(cache.verify_invariants());
    }
  }
  cache.reset();

  g_track_allocs = false;
  MOE_CHECK(g_alloc_count == 0);
  MOE_CHECK(cache.verify_invariants());

  // Re-run a clean Zipf-like skewed pass to confirm reasonable stats accounting.
  for (int i = 0; i < 4000; ++i) {
    const int32_t layer = static_cast<int32_t>(i % 4); // outer layers
    const int32_t exp = (i % 5 == 0) ? (100 + i) : (i % 8);
    (void)cache.access(layer, exp);
  }
  const auto& st = cache.stats();
  MOE_CHECK(st.total_lookups() == 4000);
  MOE_CHECK(st.outer_hits + st.outer_misses == 4000);
  MOE_CHECK(st.hit_rate() > 0.70);
  MOE_CHECK(st.promotions > 0 && st.evictions > 0);
  MOE_CHECK(cache.verify_invariants());

  // Exercise print_stats (stdout check skipped to keep test output concise; write to tmpfile or null-safe).
  cache.print_stats(nullptr);

  std::printf("[PASS] test_zero_heap_alloc_and_randomized_invariants (hit=%.1f%%)\n",
              st.hit_rate() * 100.0);
}

} // namespace

int main() {
  test_zero_and_tiny_capacities();
  test_basic_slru_lifecycle_and_evict_invalidate();
  test_scan_resistance();
  test_promotion_demotion_balance();
  test_outer_layer_priority_global();
  test_per_layer_quotas_and_isolation();
  test_zero_heap_alloc_and_randomized_invariants();
  std::printf("ALL slru_moe_cache tests PASSED!\n");
  return 0;
}
