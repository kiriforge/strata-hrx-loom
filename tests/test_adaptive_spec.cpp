// Offline CPU unit test for strata::spec::{AdaptiveTreeBudget, AdaptiveDraftDepth, TwoTierVocabIndex}
// and environment parsing helpers. Requires NO GPU, NO GGUF, NO HAL runtime.

#include "../adaptive_spec_controller.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

#define SPEC_CHECK(cond)                                                                      \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::fprintf(stderr, "SPEC_CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__);     \
      std::abort();                                                                           \
    }                                                                                         \
  } while (0)

namespace {

static void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
  SPEC_CHECK(_putenv_s(name, value ? value : "") == 0);
#else
  if (value) {
    SPEC_CHECK(setenv(name, value, 1) == 0);
  } else {
    SPEC_CHECK(unsetenv(name) == 0);
  }
#endif
}

static void clear_env_var(const char* name) {
  set_env_var(name, nullptr);
}

static void test_env_helpers() {
  using namespace strata::spec;

  clear_env_var("STRATA_TEST_BOOL");
  SPEC_CHECK(parse_env_bool("STRATA_TEST_BOOL", false) == false);
  SPEC_CHECK(parse_env_bool("STRATA_TEST_BOOL", true) == true);
  set_env_var("STRATA_TEST_BOOL", "1");
  SPEC_CHECK(parse_env_bool("STRATA_TEST_BOOL", false) == true);
  set_env_var("STRATA_TEST_BOOL", "TRUE");
  SPEC_CHECK(parse_env_bool("STRATA_TEST_BOOL", false) == true);
  set_env_var("STRATA_TEST_BOOL", "  on ");
  SPEC_CHECK(parse_env_bool("STRATA_TEST_BOOL", false) == true);
  set_env_var("STRATA_TEST_BOOL", "off");
  SPEC_CHECK(parse_env_bool("STRATA_TEST_BOOL", true) == false);
  set_env_var("STRATA_TEST_BOOL", "0");
  SPEC_CHECK(parse_env_bool("STRATA_TEST_BOOL", true) == false);
  set_env_var("STRATA_TEST_BOOL", "maybe");
  SPEC_CHECK(parse_env_bool("STRATA_TEST_BOOL", true) == true);
  SPEC_CHECK(parse_env_bool("STRATA_TEST_BOOL", false) == false);
  clear_env_var("STRATA_TEST_BOOL");

  set_env_var("STRATA_TEST_INT", "12");
  SPEC_CHECK(parse_env_int("STRATA_TEST_INT", 5, 1, 16) == 12);
  set_env_var("STRATA_TEST_INT", "999");
  SPEC_CHECK(parse_env_int("STRATA_TEST_INT", 5, 1, 16) == 16);
  set_env_var("STRATA_TEST_INT", "-5");
  SPEC_CHECK(parse_env_int("STRATA_TEST_INT", 5, 1, 16) == 1);
  set_env_var("STRATA_TEST_INT", "12abc");
  SPEC_CHECK(parse_env_int("STRATA_TEST_INT", 5, 1, 16) == 5);
  clear_env_var("STRATA_TEST_INT");

  set_env_var("STRATA_TEST_U32", "28672");
  SPEC_CHECK(parse_env_u32("STRATA_TEST_U32", 1, 1, 65536) == 28672u);
  set_env_var("STRATA_TEST_U32", "-1");
  SPEC_CHECK(parse_env_u32("STRATA_TEST_U32", 77, 1, 65536) == 77u);
  set_env_var("STRATA_TEST_U32", "9999999999");
  SPEC_CHECK(parse_env_u32("STRATA_TEST_U32", 77, 1, 65536) == 65536u);
  clear_env_var("STRATA_TEST_U32");

  set_env_var("STRATA_TEST_FLOAT", "0.35");
  SPEC_CHECK(std::fabs(parse_env_float("STRATA_TEST_FLOAT", 0.1f, 0.0f, 1.0f) - 0.35f) < 1e-6f);
  set_env_var("STRATA_TEST_FLOAT", "nan");
  SPEC_CHECK(std::fabs(parse_env_float("STRATA_TEST_FLOAT", 0.2f, 0.0f, 1.0f) - 0.2f) < 1e-6f);
  set_env_var("STRATA_TEST_FLOAT", "inf");
  SPEC_CHECK(std::fabs(parse_env_float("STRATA_TEST_FLOAT", 0.2f, 0.0f, 1.0f) - 0.2f) < 1e-6f);
  set_env_var("STRATA_TEST_FLOAT", "2.5");
  SPEC_CHECK(std::fabs(parse_env_float("STRATA_TEST_FLOAT", 0.2f, 0.0f, 1.0f) - 1.0f) < 1e-6f);
  set_env_var("STRATA_TEST_FLOAT", "bad");
  SPEC_CHECK(std::fabs(parse_env_float("STRATA_TEST_FLOAT", 0.4f, 0.0f, 1.0f) - 0.4f) < 1e-6f);
  clear_env_var("STRATA_TEST_FLOAT");

  std::printf("[PASS] test_env_helpers\n");
}

static void test_adaptive_tree_disabled_and_bounds() {
  using strata::spec::AdaptiveTreeBudget;

  // Default config must be disabled and always return full 16/15 budget.
  AdaptiveTreeBudget ctrl;
  SPEC_CHECK(!ctrl.enabled());
  for (int i = 0; i < 20; ++i) {
    ctrl.observe(0, 15);
    auto b = ctrl.current_budget();
    SPEC_CHECK(b.max_nodes == 16 && b.max_depth == 15 && b.tier_idx == 2 && !b.is_probe);
  }
  SPEC_CHECK(ctrl.total_rounds() == 0);

  // Hard caps clamp returned budget cleanly, including zero/negative caps.
  auto b_cap = ctrl.current_budget(10, 4);
  SPEC_CHECK(b_cap.max_nodes == 10 && b_cap.max_depth == 4);
  auto b_zero = ctrl.current_budget(0, -3);
  SPEC_CHECK(b_zero.max_nodes == 0 && b_zero.max_depth == 0);

  // Invalid config values are sanitized (NaN, unsorted tiers, out-of-range, inverted thresholds).
  AdaptiveTreeBudget::Config bad;
  bad.enabled = true;
  bad.node_tiers = {99, 2, 0};
  bad.depth_tiers = {20, -1, 5};
  bad.ema_alpha = std::numeric_limits<float>::quiet_NaN();
  bad.shrink_thresh_accept = 5.0f;
  bad.recover_thresh_accept = 2.0f; // inverted
  bad.shrink_thresh_rate = 0.7f;
  bad.recover_thresh_rate = 0.2f;   // inverted
  bad.shrink_patience = 0;
  bad.recover_patience = -2;
  bad.probe_interval = -5;
  bad.warmup_rounds = -1;

  AdaptiveTreeBudget sanitized(bad);
  const auto& sc = sanitized.config();
  SPEC_CHECK(sc.node_tiers[0] == 1 && sc.node_tiers[1] == 2 && sc.node_tiers[2] == 16);
  SPEC_CHECK(sc.depth_tiers[0] == 0 && sc.depth_tiers[1] == 5 && sc.depth_tiers[2] == 15);
  SPEC_CHECK(sc.ema_alpha >= 0.01f && sc.ema_alpha <= 1.0f);
  SPEC_CHECK(sc.recover_thresh_accept >= sc.shrink_thresh_accept);
  SPEC_CHECK(sc.recover_thresh_rate >= sc.shrink_thresh_rate);
  SPEC_CHECK(sc.shrink_patience == 1 && sc.recover_patience == 1);
  SPEC_CHECK(sc.probe_interval == 0 && sc.warmup_rounds == 0);

  // Non-positive n_draft is ignored; out-of-range n_acc is clamped.
  sanitized.observe(5, 0);
  sanitized.observe(5, -4);
  SPEC_CHECK(!sanitized.ema_initialized());
  sanitized.observe(999, 10);
  SPEC_CHECK(sanitized.ema_initialized());
  SPEC_CHECK(std::fabs(sanitized.ema_accept() - 10.0f) < 1e-5f);
  SPEC_CHECK(std::fabs(sanitized.ema_rate() - 1.0f) < 1e-5f);
  sanitized.observe(-5, 10);
  SPEC_CHECK(sanitized.ema_accept() >= 0.0f && sanitized.ema_rate() >= 0.0f);

  std::printf("[PASS] test_adaptive_tree_disabled_and_bounds\n");
}

static void test_adaptive_tree_hysteresis_and_probe() {
  using strata::spec::AdaptiveTreeBudget;

  AdaptiveTreeBudget::Config cfg;
  cfg.enabled = true;
  cfg.node_tiers = {4, 8, 16};
  cfg.depth_tiers = {3, 6, 15};
  cfg.ema_alpha = 0.5f;
  cfg.shrink_thresh_accept = 1.6f;
  cfg.shrink_thresh_rate = 0.22f;
  cfg.recover_thresh_accept = 2.6f;
  cfg.recover_thresh_rate = 0.38f;
  cfg.shrink_patience = 3;
  cfg.recover_patience = 1;
  cfg.probe_interval = 4;
  cfg.warmup_rounds = 1;

  AdaptiveTreeBudget ctrl(cfg);

  // Warmup round 1: stays full even on low accept.
  ctrl.observe(0, 15);
  SPEC_CHECK(ctrl.current_budget().max_nodes == 16);
  SPEC_CHECK(ctrl.tier_index() == 2);

  // 2 low rounds -> still tier 2 (hysteresis patience=3).
  ctrl.observe(0, 15);
  ctrl.observe(0, 15);
  SPEC_CHECK(ctrl.current_budget().max_nodes == 16);

  // 3rd low round -> shrink 16 -> 8.
  ctrl.observe(0, 15);
  auto b8 = ctrl.current_budget();
  SPEC_CHECK(b8.max_nodes == 8 && b8.max_depth == 6 && b8.tier_idx == 1 && !b8.is_probe);
  SPEC_CHECK(ctrl.shrink_count() == 1);

  // Deadband test: moderate rate [0.22, 0.38) holds tier 1 and resets low streak.
  {
    AdaptiveTreeBudget::Config db_cfg = cfg;
    db_cfg.ema_alpha = 1.0f; // instant EMA for deterministic deadband transition
    db_cfg.probe_interval = 0;
    AdaptiveTreeBudget db(db_cfg);
    db.observe(0, 15); // warmup
    for (int i = 0; i < 3; ++i) db.observe(0, 15); // shrink 16 -> 8
    SPEC_CHECK(db.tier_index() == 1);
    db.observe(0, 7); // low streak 1
    db.observe(0, 7); // low streak 2
    db.observe(2, 7); // deadband (0.286) -> holds tier 1, resets low streak
    SPEC_CHECK(db.tier_index() == 1);
    db.observe(0, 7); // low streak 1 (must NOT shrink yet)
    db.observe(0, 7); // low streak 2 (must NOT shrink yet)
    SPEC_CHECK(db.tier_index() == 1);
    db.observe(0, 7); // low streak 3 -> shrink 8 -> 4
    SPEC_CHECK(db.tier_index() == 0);
  }

  // Full shrink & probe sequence from a clean state.
  ctrl.reset();
  ctrl.observe(0, 15); // warmup
  for (int i = 0; i < 3; ++i) ctrl.observe(0, 15); // shrink 16 -> 8 (rounds_since_probe = 0)
  SPEC_CHECK(ctrl.tier_index() == 1);

  // Next 3 low rounds: shrink 8 -> 4 at round +3 (rounds_since_probe = 3).
  ctrl.observe(0, 7);
  ctrl.observe(0, 7);
  ctrl.observe(0, 7);
  auto b4 = ctrl.current_budget();
  SPEC_CHECK(b4.max_nodes == 4 && b4.max_depth == 3 && b4.tier_idx == 0 && !b4.is_probe);
  SPEC_CHECK(ctrl.shrink_count() == 2);

  // One more low round reaches probe_interval=4 -> pending probe jumps to 16!
  ctrl.observe(0, 3);
  auto bp = ctrl.current_budget();
  SPEC_CHECK(bp.max_nodes == 16 && bp.max_depth == 15 && bp.tier_idx == 2 && bp.is_probe);
  SPEC_CHECK(ctrl.is_probe_pending());
  SPEC_CHECK(ctrl.probe_count() == 1);

  // Failed probe returns to previous reduced tier (4).
  ctrl.observe(0, 15);
  auto back = ctrl.current_budget();
  SPEC_CHECK(back.max_nodes == 4 && back.max_depth == 3 && back.tier_idx == 0 && !back.is_probe);

  // Advance probe_interval=4 rounds to trigger next probe, then succeed -> stay at 16!
  ctrl.observe(0, 3);
  ctrl.observe(0, 3);
  ctrl.observe(0, 3);
  SPEC_CHECK(!ctrl.is_probe_pending());
  ctrl.observe(0, 3);
  SPEC_CHECK(ctrl.is_probe_pending());
  SPEC_CHECK(ctrl.probe_count() == 2);

  // Successful probe stays full immediately.
  ctrl.observe(10, 15);
  auto stay = ctrl.current_budget();
  SPEC_CHECK(stay.max_nodes == 16 && stay.max_depth == 15 && stay.tier_idx == 2 && !stay.is_probe);
  SPEC_CHECK(ctrl.recover_count() == 1);

  // Direct high-acceptance recovery from tier 0 (without waiting for probe).
  ctrl.reset();
  ctrl.observe(0, 15);
  for (int i = 0; i < 6; ++i) ctrl.observe(0, 15);
  SPEC_CHECK(ctrl.tier_index() == 0);
  // High acceptance -> immediate full 16 recovery (recover_patience=1).
  ctrl.observe(3, 3);
  ctrl.observe(3, 3);
  auto imm = ctrl.current_budget();
  SPEC_CHECK(imm.max_nodes == 16 && imm.tier_idx == 2 && !imm.is_probe);

  // Verify from_env() integration.
  set_env_var("STRATA_HRX_ADAPT_TREE", "1");
  set_env_var("STRATA_HRX_ADAPT_TREE_PROBE_INTERVAL", "9");
  set_env_var("STRATA_HRX_ADAPT_TREE_N0", "3");
  auto ecfg = AdaptiveTreeBudget::Config::from_env();
  SPEC_CHECK(ecfg.enabled && ecfg.probe_interval == 9 && ecfg.node_tiers[0] == 3);
  clear_env_var("STRATA_HRX_ADAPT_TREE");
  clear_env_var("STRATA_HRX_ADAPT_TREE_PROBE_INTERVAL");
  clear_env_var("STRATA_HRX_ADAPT_TREE_N0");

  std::printf("[PASS] test_adaptive_tree_hysteresis_and_probe\n");
}

static void test_adaptive_draft_depth() {
  using strata::spec::AdaptiveDraftDepth;

  // Disabled default always returns max_k (3).
  AdaptiveDraftDepth off;
  SPEC_CHECK(!off.enabled());
  off.observe(0, 3);
  SPEC_CHECK(off.current_draft_k() == 3);
  SPEC_CHECK(off.current_draft_k(2) == 2);
  SPEC_CHECK(off.current_draft_k(0) == 0);

  // Enabled: hysteresis 3 -> 2 -> 1, failed probe -> 1, successful probe -> 3.
  AdaptiveDraftDepth::Config cfg;
  cfg.enabled = true;
  cfg.min_k = 1;
  cfg.max_k = 3;
  cfg.ema_alpha = 0.5f;
  cfg.shrink_thresh_rate = 0.25f;
  cfg.recover_thresh_rate = 0.50f;
  cfg.shrink_patience = 2;
  cfg.recover_patience = 2;
  cfg.probe_interval = 3;
  cfg.warmup_rounds = 1;

  AdaptiveDraftDepth ctrl(cfg);
  ctrl.observe(0, 3); // warmup
  SPEC_CHECK(ctrl.current_draft_k() == 3);

  ctrl.observe(0, 3); // low streak 1
  SPEC_CHECK(ctrl.current_draft_k() == 3);
  ctrl.observe(0, 3); // low streak 2 -> shrink 3 -> 2
  SPEC_CHECK(ctrl.current_draft_k() == 2);
  SPEC_CHECK(ctrl.shrink_count() == 1);

  ctrl.observe(0, 2); // rounds_since_probe=1, low streak 1
  SPEC_CHECK(ctrl.current_draft_k() == 2);
  ctrl.observe(0, 2); // rounds_since_probe=2, low streak 2 -> shrink 2 -> 1
  SPEC_CHECK(ctrl.current_draft_k() == 1);
  SPEC_CHECK(ctrl.shrink_count() == 2);

  // One more round hits probe_interval=3 -> pending probe to 3.
  ctrl.observe(0, 1);
  SPEC_CHECK(ctrl.is_probe_pending());
  SPEC_CHECK(ctrl.current_draft_k() == 3);
  SPEC_CHECK(ctrl.probe_count() == 1);

  // Failed probe drops back to 1.
  ctrl.observe(0, 3);
  SPEC_CHECK(!ctrl.is_probe_pending());
  SPEC_CHECK(ctrl.current_draft_k() == 1);

  // Trigger next probe and succeed -> stays at 3.
  ctrl.observe(0, 1);
  ctrl.observe(0, 1);
  ctrl.observe(0, 1);
  SPEC_CHECK(ctrl.is_probe_pending());
  ctrl.observe(3, 3);
  SPEC_CHECK(!ctrl.is_probe_pending());
  SPEC_CHECK(ctrl.current_draft_k() == 3);
  SPEC_CHECK(ctrl.recover_count() == 1);

  // Invalid bounds (swapped min/max, NaN alpha, etc.) are sanitized.
  AdaptiveDraftDepth::Config bad;
  bad.enabled = true;
  bad.min_k = 5;
  bad.max_k = 2;
  bad.ema_alpha = -1.0f;
  bad.shrink_thresh_rate = 0.8f;
  bad.recover_thresh_rate = 0.3f;
  AdaptiveDraftDepth san(bad);
  SPEC_CHECK(san.config().min_k == 2 && san.config().max_k == 5);
  SPEC_CHECK(san.config().recover_thresh_rate >= san.config().shrink_thresh_rate);
  SPEC_CHECK(san.current_draft_k() == 5);

  std::printf("[PASS] test_adaptive_draft_depth\n");
}

static void test_two_tier_vocab_index() {
  using strata::spec::TwoTierVocabIndex;

  // Build synthetic multilingual vocab covering special, byte, ASCII, JP kana, JP punct, CJK, and other UTF-8.
  std::vector<std::string> vocab;
  vocab.reserve(1200);
  for (int i = 0; i < 256; ++i) {
    vocab.push_back("b" + std::to_string(i));
  }
  vocab.push_back("<|im_start|>");    // 256 special
  vocab.push_back("<|im_end|>");      // 257 special
  vocab.push_back("<eos>");            // 258 special

  std::vector<int32_t> kana_ids;
  const char* kana_samples[] = {"あ", "い", "う", "え", "お", "カ", "キ", "ク", "。", "、", "ー", "（"};
  for (int i = 0; i < 120; ++i) {
    kana_ids.push_back((int32_t)vocab.size());
    vocab.push_back(kana_samples[i % 12]);
  }

  std::vector<int32_t> cjk_short_ids;
  const char* cjk_samples[] = {"日", "本", "語", "東京", "開発", "高速"};
  for (int i = 0; i < 180; ++i) {
    cjk_short_ids.push_back((int32_t)vocab.size());
    vocab.push_back(cjk_samples[i % 6]);
  }

  std::vector<int32_t> cjk_long_ids;
  for (int i = 0; i < 40; ++i) {
    cjk_long_ids.push_back((int32_t)vocab.size());
    vocab.push_back("日本語長語彙");
  }

  std::vector<int32_t> ascii_ids;
  for (int i = 0; i < 500; ++i) {
    ascii_ids.push_back((int32_t)vocab.size());
    // Include GPT-2 space prefix U+0120 (0xC4 0xA0) for some pieces to exercise decode_gpt2_piece_utf8.
    if (i % 3 == 0) vocab.push_back(std::string("\xC4\xA0") + "tok" + std::to_string(i));
    else vocab.push_back("w" + std::to_string(i));
  }

  std::vector<int32_t> rest_ids;
  for (int i = 0; i < 100; ++i) {
    rest_ids.push_back((int32_t)vocab.size());
    vocab.push_back("café");
  }

  // Invalid inputs rejected cleanly.
  TwoTierVocabIndex idx;
  std::string err;
  std::vector<std::string> empty_vocab;
  TwoTierVocabIndex::Config cfg;
  SPEC_CHECK(!idx.build(empty_vocab, cfg, err) && !err.empty());
  cfg.tier2_size = 0;
  SPEC_CHECK(!idx.build(vocab, cfg, err) && !err.empty());
  cfg.tier2_size = 800;
  cfg.mode = "unknown";
  SPEC_CHECK(!idx.build(vocab, cfg, err) && !err.empty());

  // Bilingual 2-tier build.
  cfg.mode = "bilingual";
  cfg.tier1_size = 480;
  cfg.tier2_size = 900;
  cfg.sort_within_tier = true;
  SPEC_CHECK(idx.build(vocab, cfg, err));
  SPEC_CHECK(idx.tier1_size() == 480u);
  SPEC_CHECK(idx.tier2_size() == 900u);
  SPEC_CHECK(idx.verify_prefix_invariant());

  // Tier1 must be the exact prefix of tier2.
  auto t1 = idx.tier1_ids();
  const auto& t2 = idx.tier2_ids();
  SPEC_CHECK(t1.size() == 480u && t2.size() == 900u);
  for (size_t i = 0; i < t1.size(); ++i) {
    SPEC_CHECK(t1[i] == t2[i]);
  }
  // Check intra-tier sorting when enabled.
  for (size_t i = 1; i < t1.size(); ++i) SPEC_CHECK(t1[i - 1] < t1[i]);
  for (size_t i = t1.size() + 1; i < t2.size(); ++i) SPEC_CHECK(t2[i - 1] < t2[i]);

  // Special tokens and byte tokens must reside in tier1.
  for (int32_t sp : {0, 10, 255, 256, 257, 258}) {
    SPEC_CHECK(idx.contains(sp, 1));
    SPEC_CHECK(idx.contains(sp, 2));
    int32_t sid1 = idx.to_short_id(sp, 1);
    int32_t sid2 = idx.to_short_id(sp, 2);
    SPEC_CHECK(sid1 >= 0 && sid1 == sid2);
    SPEC_CHECK(idx.to_token_id(sid1, 1) == sp);
    SPEC_CHECK(idx.to_token_id(sid2, 2) == sp);
  }

  // Multilingual coverage: JP kana, short CJK, and ASCII tokens all represented in tier1 and tier2.
  int kana_t1 = 0, cjk_t1 = 0, asc_t1 = 0;
  for (int32_t id : kana_ids) if (idx.contains(id, 1)) ++kana_t1;
  for (int32_t id : cjk_short_ids) if (idx.contains(id, 1)) ++cjk_t1;
  for (int32_t id : ascii_ids) if (idx.contains(id, 1)) ++asc_t1;
  SPEC_CHECK(kana_t1 > 0 && cjk_t1 > 0 && asc_t1 > 0);

  // Full bijection check for every ID in vocab.
  std::unordered_set<int32_t> seen_t2(t2.begin(), t2.end());
  for (int32_t tok = 0; tok < (int32_t)vocab.size(); ++tok) {
    int32_t s2 = idx.to_short_id(tok, 2);
    if (seen_t2.count(tok)) {
      SPEC_CHECK(s2 >= 0 && idx.to_token_id(s2, 2) == tok);
      if ((uint32_t)s2 < idx.tier1_size()) {
        SPEC_CHECK(idx.to_short_id(tok, 1) == s2);
        SPEC_CHECK(idx.to_token_id(s2, 1) == tok);
      } else {
        SPEC_CHECK(idx.to_short_id(tok, 1) == -1);
      }
    } else {
      SPEC_CHECK(s2 == -1 && idx.to_short_id(tok, 1) == -1);
    }
  }

  // Invalid lookup arguments.
  SPEC_CHECK(idx.to_token_id(-1, 1) == -1);
  SPEC_CHECK(idx.to_token_id(480, 1) == -1);
  SPEC_CHECK(idx.to_token_id(900, 2) == -1);
  SPEC_CHECK(idx.to_token_id(0, 3) == -1);
  SPEC_CHECK(idx.to_short_id(-1, 2) == -1);
  SPEC_CHECK(idx.to_short_id((int32_t)vocab.size(), 2) == -1);
  SPEC_CHECK(idx.to_short_id(0, 0) == -1);

  // Shared single-buffer LM head packing: row i equals src[ordered_ids[i]].
  constexpr uint64_t kRowBytes = 16;
  std::vector<uint8_t> src(vocab.size() * kRowBytes);
  for (size_t r = 0; r < vocab.size(); ++r) {
    std::memset(src.data() + r * kRowBytes, (int)(r & 0xFFu), kRowBytes);
    uint32_t tag = (uint32_t)r;
    std::memcpy(src.data() + r * kRowBytes, &tag, sizeof(tag));
  }
  std::vector<uint8_t> packed;
  idx.pack_lm_head(src.data(), kRowBytes, vocab.size(), packed);
  SPEC_CHECK(packed.size() == (size_t)idx.tier2_size() * kRowBytes);
  for (uint32_t i = 0; i < idx.tier2_size(); ++i) {
    int32_t orig = idx.to_token_id((int32_t)i, 2);
    SPEC_CHECK(std::memcmp(packed.data() + i * kRowBytes,
                           src.data() + (size_t)orig * kRowBytes,
                           kRowBytes) == 0);
  }

  // Prefix mode + tier1 > tier2 clamp boundary + tier2 > vocab clamp boundary.
  TwoTierVocabIndex::Config pcfg;
  pcfg.mode = "prefix";
  pcfg.tier1_size = 5000;
  pcfg.tier2_size = 300;
  SPEC_CHECK(idx.build(vocab, pcfg, err));
  SPEC_CHECK(idx.tier1_size() == 300u && idx.tier2_size() == 300u);
  SPEC_CHECK(idx.verify_prefix_invariant());
  for (int32_t i = 0; i < 300; ++i) {
    SPEC_CHECK(idx.to_token_id(i, 1) == i && idx.to_short_id(i, 2) == i);
  }

  // tier2 larger than vocab clamps to vocab.size().
  pcfg.tier1_size = 100;
  pcfg.tier2_size = 999999;
  SPEC_CHECK(idx.build(vocab, pcfg, err));
  SPEC_CHECK(idx.tier1_size() == 100u && idx.tier2_size() == (uint32_t)vocab.size());
  SPEC_CHECK(idx.verify_prefix_invariant());

  std::printf("[PASS] test_two_tier_vocab_index\n");
}

} // namespace

int main() {
  test_env_helpers();
  test_adaptive_tree_disabled_and_bounds();
  test_adaptive_tree_hysteresis_and_probe();
  test_adaptive_draft_depth();
  test_two_tier_vocab_index();
  std::printf("ALL adaptive_spec tests PASSED!\n");
  return 0;
}
