// Offline unit test for SpeculativeGate, SuffixDrafter, JSON unescaping,
// and overflow-safe bounds arithmetic. Requires NO GPU, NO GGUF, NO HAL runtime.

#include "../hrx_inst_prefetch.h"
#include "../speculative_gate.hpp"
#include "../dense_transformer.hpp"
#include "../vision_mmproj.hpp"
#include "../dflash_drafter.hpp"
#include "../kv_prefix_cache.hpp"
#include "../hrx_kernel_cache.h"
#include "../stream_text_filter.hpp"
#include "../suffix_drafter.hpp"
#include "../repack_r4.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#define HRX_CHECK(cond)                                                                      \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      std::fprintf(stderr, "HRX_CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__);     \
      std::abort();                                                                          \
    }                                                                                        \
  } while (0)

static inline std::filesystem::path make_unique_test_temp_dir(const char* prefix) {
  static std::atomic<uint64_t> g_seq{0};
  const uint64_t seq = g_seq.fetch_add(1, std::memory_order_relaxed);
  const auto ns = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
#ifdef _WIN32
  const unsigned long pid = (unsigned long)_getpid();
#else
  const unsigned long pid = (unsigned long)getpid();
#endif
  return std::filesystem::temp_directory_path() /
         (std::string(prefix) + "_" + std::to_string(pid) + "_" + std::to_string(seq) + "_" + std::to_string(ns));
}

// Offline stub for compilers (e.g. GCC) that keep out-of-line references from
// resolve_prefill_chunk(nullptr, ...) when hrx_hal_runtime.c is not linked.
extern "C" int hrx_hal_query_vram_info(hrx_hal_runtime_t* /*rt*/,
                                       uint64_t* out_total, uint64_t* out_avail,
                                       char* /*err_buf*/, size_t /*err_cap*/) {
  if (out_total) *out_total = 0;
  if (out_avail) *out_avail = 0;
  return -1;
}

// Scripted device for the queued decode step: the borrowed host ranges are only read when the caller waits.
struct hrx_hal_cmdbuf_t { int unused; };
namespace {
struct FakeIo {
  std::vector<hrx_hal_host_write_t> writes;
  void* dst = nullptr;
  bool in_flight = false, fail_submit = false;
  int submits = 0, waits = 0;
  std::vector<float> x;
  int32_t pos = -1;
} g_io;
}  // namespace
extern "C" int hrx_hal_cmdbuf_submit_io(hrx_hal_runtime_t*, hrx_hal_cmdbuf_t*, const hrx_hal_host_write_t* writes,
                                        size_t write_count, hrx_hal_buffer_t*, void* read_dst, size_t read_size,
                                        char* err_buf, size_t err_cap) {
  assert(!g_io.in_flight && read_size == sizeof(int32_t));
  ++g_io.submits;
  if (g_io.fail_submit) {
    std::snprintf(err_buf, err_cap, "scripted failure");
    return -1;
  }
  g_io.writes.assign(writes, writes + write_count);
  g_io.dst = read_dst;
  g_io.in_flight = true;
  return 0;
}
extern "C" int hrx_hal_cmdbuf_wait_io(hrx_hal_runtime_t*, hrx_hal_cmdbuf_t*, double* out_total_us, char*, size_t) {
  assert(g_io.in_flight);
  g_io.in_flight = false;
  ++g_io.waits;
  g_io.x.resize(g_io.writes.front().byte_size / sizeof(float));
  std::memcpy(g_io.x.data(), g_io.writes.front().src, g_io.writes.front().byte_size);
  std::memcpy(&g_io.pos, g_io.writes.back().src, sizeof(g_io.pos));
  const int32_t id = g_io.pos + 1000;
  std::memcpy(g_io.dst, &id, sizeof(id));
  if (out_total_us) *out_total_us = 42.0;
  return 0;
}
// Referenced by the engine's one-by-one path and destructor; the tests never get there with a live object.
extern "C" int hrx_hal_buffer_upload(hrx_hal_runtime_t*, hrx_hal_buffer_t*, const void*, size_t, char*, size_t) { return -1; }
extern "C" int hrx_hal_buffer_download(hrx_hal_runtime_t*, hrx_hal_buffer_t*, void*, size_t, char*, size_t) { return -1; }
extern "C" int hrx_hal_cmdbuf_execute(hrx_hal_runtime_t*, hrx_hal_cmdbuf_t*, double*, char*, size_t) { return -1; }
extern "C" void hrx_hal_cmdbuf_destroy(hrx_hal_cmdbuf_t*) {}
extern "C" void hrx_hal_buffer_destroy(hrx_hal_buffer_t*) {}
extern "C" void hrx_hal_kernel_destroy(hrx_hal_kernel_t*) {}
extern "C" void hrx_hal_sem_destroy(hrx_hal_sem_t*) {}

namespace {

static std::string ref_json_unescape(const std::string& src, size_t& i) {
  auto append_utf8 = [](std::string& out, uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) cp = 0xFFFDu;
    if (cp < 0x80u) out.push_back((char)cp);
    else if (cp < 0x800u) {
      out.push_back((char)(0xC0u | (cp >> 6)));
      out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
      out.push_back((char)(0xE0u | (cp >> 12)));
      out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back((char)(0xF0u | (cp >> 18)));
      out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
  };
  auto parse_hex4 = [&](size_t pos, uint32_t& val) -> bool {
    if (pos + 4 > src.size()) return false;
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      unsigned char ch = (unsigned char)src[pos + (size_t)k];
      uint32_t d = 0;
      if (ch >= '0' && ch <= '9') d = (uint32_t)(ch - '0');
      else if (ch >= 'a' && ch <= 'f') d = (uint32_t)(ch - 'a' + 10);
      else if (ch >= 'A' && ch <= 'F') d = (uint32_t)(ch - 'A' + 10);
      else return false;
      v = (v << 4) | d;
    }
    val = v;
    return true;
  };
  std::string out;
  if (i < src.size() && src[i] == '"') i++;
  while (i < src.size()) {
    char c = src[i++];
    if (c == '"') break;
    if (c == '\\' && i < src.size()) {
      char e = src[i++];
      if (e == '"') out.push_back('"');
      else if (e == '\\') out.push_back('\\');
      else if (e == '/') out.push_back('/');
      else if (e == 'b') out.push_back('\b');
      else if (e == 'f') out.push_back('\f');
      else if (e == 'n') out.push_back('\n');
      else if (e == 'r') out.push_back('\r');
      else if (e == 't') out.push_back('\t');
      else if (e == 'u') {
        uint32_t cp = 0;
        if (parse_hex4(i, cp)) {
          i += 4;
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            uint32_t lo = 0;
            if (i + 6 <= src.size() && src[i] == '\\' && src[i + 1] == 'u' &&
                parse_hex4(i + 2, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
              i += 6;
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
            } else {
              cp = 0xFFFDu;
            }
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
          }
          append_utf8(out, cp);
        } else {
          for (int k = 0; k < 4 && i < src.size() && src[i] != '"'; ++k) i++;
          append_utf8(out, 0xFFFDu);
        }
      }
    } else {
      out.push_back(c);
    }
  }
  return out;
}

static void test_gate_eos_truncation_mid_batch() {
  constexpr int32_t kEos = 999;
  int committed = -1;
  bool full_accept_called = false;

  strata::gate::VerifyBatchConfig cfg;
  cfg.draft_k = 3;
  cfg.max_tokens = 16;
  cfg.exact_kv_sync = true;

  strata::gate::SpeculativeGateHooks hooks;
  hooks.draft_step = [](int32_t, int32_t, int depth) -> int32_t {
    // Draft proposes [11, 999(EOS), 13]
    static const int32_t d[3] = {11, kEos, 13};
    return d[depth];
  };
  hooks.verify_batch = [](const std::vector<int32_t>&, int32_t, std::vector<int32_t>& preds, double& ms) {
    // All drafts match target predictions: preds = [11, 999(EOS), 13, 14]
    preds = {11, kEos, 13, 14};
    ms = 0.01;
  };
  hooks.commit_accepted = [&](int n_acc, int32_t, double& ms) {
    committed = n_acc;
    ms = 0.01;
  };
  hooks.on_full_accept = [&](int32_t, int32_t) { full_accept_called = true; };
  hooks.is_eos = [](int32_t tok) { return tok == kEos; };

  strata::gate::SpeculativeGate gate(cfg, std::move(hooks));
  auto step = gate.step_once(/*cur_tok=*/10, /*cur_pos=*/5, /*rem_tokens=*/10);
  // Must stop at preds[1]==EOS -> commit ONLY [10, 11] (n_acc=2), NOT EOS or 13/14!
  assert(step.n_acc == 2);
  assert(committed == 2);
  assert(!full_accept_called);
  std::printf("[PASS] test_gate_eos_truncation_mid_batch\n");
}

static void test_gate_eos_first_pred() {
  constexpr int32_t kEos = 999;
  int committed = -1;
  bool full_accept_called = false;

  strata::gate::VerifyBatchConfig cfg;
  cfg.draft_k = 3;
  cfg.max_tokens = 16;
  cfg.exact_kv_sync = true;

  strata::gate::SpeculativeGateHooks hooks;
  hooks.draft_step = [](int32_t, int32_t, int depth) -> int32_t {
    static const int32_t d[3] = {kEos, 12, 13};
    return d[depth];
  };
  hooks.verify_batch = [](const std::vector<int32_t>&, int32_t, std::vector<int32_t>& preds, double& ms) {
    preds = {kEos, 12, 13, 14};
    ms = 0.01;
  };
  hooks.commit_accepted = [&](int n_acc, int32_t, double& ms) {
    committed = n_acc;
    ms = 0.01;
  };
  hooks.on_full_accept = [&](int32_t, int32_t) { full_accept_called = true; };
  hooks.is_eos = [](int32_t tok) { return tok == kEos; };

  strata::gate::SpeculativeGate gate(cfg, std::move(hooks));
  auto step = gate.step_once(10, 5, 10);
  assert(step.n_acc == 1);
  assert(committed == 1);
  assert(!full_accept_called);
  std::printf("[PASS] test_gate_eos_first_pred\n");
}

static void test_gate_rem_tokens_truncation() {
  int committed = -1;
  bool full_accept_called = false;
  std::vector<int32_t> emitted;

  strata::gate::VerifyBatchConfig cfg;
  cfg.draft_k = 3;
  cfg.max_tokens = 3; // prefill emits 1, then step_once has rem_tokens=2
  cfg.exact_kv_sync = true;

  strata::gate::SpeculativeGateHooks hooks;
  hooks.draft_step = [](int32_t, int32_t, int depth) -> int32_t {
    return 100 + depth;
  };
  hooks.verify_batch = [](const std::vector<int32_t>&, int32_t, std::vector<int32_t>& preds, double& ms) {
    preds = {100, 101, 102, 103};
    ms = 0.01;
  };
  hooks.commit_accepted = [&](int n_acc, int32_t, double& ms) {
    committed = n_acc;
    ms = 0.01;
  };
  hooks.on_full_accept = [&](int32_t, int32_t) { full_accept_called = true; };
  hooks.on_emit = [&](int32_t t) { emitted.push_back(t); };
  hooks.is_eos = [](int32_t) { return false; };

  strata::gate::SpeculativeGate gate(cfg, std::move(hooks));
  std::vector<int32_t> out_ids;
  auto stats = gate.run_loop(50, 0, out_ids);
  assert(stats.tokens_emitted == 3);
  assert(out_ids.size() == 3);
  assert(out_ids[0] == 50 && out_ids[1] == 100 && out_ids[2] == 101);
  assert(committed == 2);
  assert(!full_accept_called);
  std::printf("[PASS] test_gate_rem_tokens_truncation\n");
}

static void test_gate_full_accept_normal() {
  int committed = -1;
  bool full_accept_called = false;

  strata::gate::VerifyBatchConfig cfg;
  cfg.draft_k = 3;
  cfg.max_tokens = 16;
  cfg.exact_kv_sync = true;

  strata::gate::SpeculativeGateHooks hooks;
  hooks.draft_step = [](int32_t, int32_t, int depth) -> int32_t {
    return 20 + depth;
  };
  hooks.verify_batch = [](const std::vector<int32_t>&, int32_t, std::vector<int32_t>& preds, double& ms) {
    preds = {20, 21, 22, 23};
    ms = 0.01;
  };
  hooks.commit_accepted = [&](int n_acc, int32_t, double& ms) {
    committed = n_acc;
    ms = 0.01;
  };
  hooks.on_full_accept = [&](int32_t, int32_t) { full_accept_called = true; };
  hooks.is_eos = [](int32_t) { return false; };

  strata::gate::SpeculativeGate gate(cfg, std::move(hooks));
  auto step = gate.step_once(19, 0, 10);
  assert(step.n_acc == 4);
  assert(committed == 4);
  assert(full_accept_called);
  std::printf("[PASS] test_gate_full_accept_normal\n");
}

static void test_suffix_drafter() {
  strata::gate::SuffixDrafter sd(3, 12, 64);
  sd.seed({1, 2, 3, 4, 5, 6, 7, 1, 2, 3});
  std::vector<int32_t> out;
  bool ok = sd.propose(3, out);
  assert(ok);
  assert(out.size() == 3 && out[0] == 4 && out[1] == 5 && out[2] == 6);
  sd.reset();
  assert(!sd.propose(3, out));
  std::printf("[PASS] test_suffix_drafter\n");
}

static void test_json_unescape() {
  size_t i = 0;
  assert(ref_json_unescape("\"a\\nb\\tc\\bd\\f\"", i) == std::string("a\nb\tc\bd\f"));
  i = 0;
  assert(ref_json_unescape("\"\\uD83D\\uDE00\"", i) == std::string("\xF0\x9F\x98\x80")); // 😀
  i = 0;
  assert(ref_json_unescape("\"\\uD83D\"", i) == std::string("\xEF\xBF\xBD")); // lone high
  i = 0;
  assert(ref_json_unescape("\"\\uDE00\"", i) == std::string("\xEF\xBF\xBD")); // lone low
  i = 0;
  assert(ref_json_unescape("\"\\u123Z\"", i) == std::string("\xEF\xBF\xBD")); // invalid hex
  i = 0;
  assert(ref_json_unescape("\"\\u65E5\\u672C\\u8A9E\"", i) == std::string("\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E")); // 日本語
  std::printf("[PASS] test_json_unescape\n");
}

}  // namespace

static void test_sentencepiece_and_dense_cfg() {
  using strata::dt::DenseConfig;
  using strata::dt::SentencePieceTokenizer;

  // Test SentencePiece encoding/decoding (Gemma-style special tokens + score merge + byte fallback)
  std::vector<std::string> vocab = {
      "<pad>", "<eos>", "<bos>", "<start_of_turn>", "<end_of_turn>",
      "h", "e", "l", "o", "he", "ll", "hello", "\xE2\x96\x81", "\xE2\x96\x81world",
      "<0xF0>", "<0x9F>", "<0x98>", "<0x80>",
      "\xE2\x96\x81hello", "user", "\n", "w", "o", "r", "d"
  };
  std::vector<int32_t> ttypes(vocab.size(), 1);
  ttypes[1] = 3; ttypes[2] = 3; ttypes[3] = 3; ttypes[4] = 3;
  std::vector<float> scores(vocab.size(), -10.0f);
  scores[9] = -2.0f;   // he
  scores[10] = -2.5f;  // ll
  scores[11] = -0.5f;  // hello
  scores[13] = -0.4f;  // ▁world
  scores[18] = -0.3f;  // ▁hello

  SentencePieceTokenizer sp;
  sp.build(vocab, ttypes, scores, /*bos=*/2, /*eos=*/1, /*add_bos=*/true, /*add_space_prefix=*/false);
  auto ids = sp.encode("<start_of_turn>user\nhello world<end_of_turn>");
  assert(!ids.empty() && ids[0] == 2); // auto BOS
  assert(ids[1] == 3); // <start_of_turn>
  assert(ids.back() == 4); // <end_of_turn>
  // Decode checks
  assert(SentencePieceTokenizer::decode_token("\xE2\x96\x81world") == " world");
  assert(SentencePieceTokenizer::decode_token("<0x41>") == "A");
  // Byte fallback check for emoji
  auto b_ids = sp.encode("\xF0\x9F\x98\x80", /*allow_bos=*/false);
  assert(b_ids.size() == 4 && b_ids[0] == 14 && b_ids[3] == 17);

  // Verify add_space_prefix applies to the first plain text segment even after a leading special token.
  // With {"▁", "h", "e", ...} and no intermediate "▁h", "▁" (id=12) is prepended before "hello" (id=11).
  SentencePieceTokenizer sp_pfx;
  sp_pfx.build(vocab, ttypes, scores, /*bos=*/2, /*eos=*/1, /*add_bos=*/true, /*add_space_prefix=*/true);
  auto pfx_ids = sp_pfx.encode("<start_of_turn>hello");
  // Note: "o" appears twice in vocab (indices 8 and 22), so token_to_id["o"] resolves to 22.
  assert(pfx_ids.size() == 6 && pfx_ids[0] == 2 && pfx_ids[1] == 3 &&
         pfx_ids[2] == 12 && pfx_ids[3] == 9 && pfx_ids[4] == 10 && pfx_ids[5] == 22); // <bos> <start_of_turn> ▁ he ll o
  // Also confirm full merge when intermediate token exists.
  std::vector<std::string> vocab2 = {"<pad>", "<eos>", "<bos>", "<start_of_turn>", "\xE2\x96\x81", "a", "\xE2\x96\x81" "a"};
  std::vector<int32_t> ttypes2 = {1, 3, 3, 3, 1, 1, 1};
  std::vector<float> scores2 = {-10, 0, 0, 0, -5, -5, -0.1f};
  SentencePieceTokenizer sp_pfx2;
  sp_pfx2.build(vocab2, ttypes2, scores2, /*bos=*/2, /*eos=*/1, /*add_bos=*/true, /*add_space_prefix=*/true);
  auto pfx_ids2 = sp_pfx2.encode("<start_of_turn>a");
  assert(pfx_ids2.size() == 3 && pfx_ids2[0] == 2 && pfx_ids2[1] == 3 && pfx_ids2[2] == 6); // ▁a

  // Test Gemma 3 27B & 4B config logic
  DenseConfig g27;
  g27.arch = "gemma3";
  g27.n_layer = 62;
  g27.n_embd = 5376;
  g27.n_head = 32;
  g27.head_dim = 128;
  g27.swa_window = 1024;
  g27.rope_scaling_factor = 8.0f;
  assert(g27.is_geglu());
  assert(g27.use_rope_neox());
  assert(std::abs(g27.attn_scale() - (1.0f / std::sqrt(168.0f))) < 1e-6f);
  assert(!g27.layer_is_global(0) && g27.layer_swa_window(0) == 1024);
  assert(g27.layer_is_global(5) && g27.layer_swa_window(5) == 0);
  assert(std::abs(g27.embed_scale() - std::sqrt(5376.0f)) < 1e-3f);
  assert(std::abs(g27.effective_rope_scale() - 8.0f) < 1e-6f);
  g27.rope_scaling_type = "linear";
  assert(std::abs(g27.effective_rope_scale() - 8.0f) < 1e-6f);

  DenseConfig l3;
  l3.arch = "llama";
  l3.rope_scaling_type = "llama3";
  l3.rope_scaling_factor = 8.0f;
  assert(std::abs(l3.effective_rope_scale() - 1.0f) < 1e-6f);

  DenseConfig g4;
  g4.arch = "gemma3";
  g4.n_embd = 2560;
  g4.head_dim = 256;
  assert(std::abs(g4.attn_scale() - (1.0f / std::sqrt(256.0f))) < 1e-6f);

  std::printf("[PASS] test_sentencepiece_and_dense_cfg\n");
}

static void test_decode_quant_row_f32() {
  using strata::dt::decode_quant_row_f32;
  using strata::dt::dt_row_bytes;

  // Row byte sizing checks (matches UD-IQ4_XS Q5_K & Uncensored-ja-IQ3_XXS IQ3_S for cols=2048)
  uint64_t rb = 0;
  assert(dt_row_bytes(13, 2048, rb) && rb == 8ULL * 176ULL); // Q5_K = 1408 B
  assert(dt_row_bytes(21, 2048, rb) && rb == 8ULL * 110ULL); // IQ3_S = 880 B
  assert(dt_row_bytes(18, 2048, rb) && rb == 8ULL * 98ULL);  // IQ3_XXS = 784 B
  assert(dt_row_bytes(22, 2048, rb) && rb == 8ULL * 82ULL);  // IQ2_S = 656 B
  assert(dt_row_bytes(12, 2048, rb) && rb == 8ULL * 144ULL); // Q4_K = 1152 B
  assert(dt_row_bytes(23, 2048, rb) && rb == 8ULL * 136ULL); // IQ4_XS = 1088 B
  assert(dt_row_bytes(20, 2048, rb) && rb == 64ULL * 18ULL); // IQ4_NL = 1152 B
  assert(dt_row_bytes(14, 2048, rb) && rb == 8ULL * 210ULL); // Q6_K = 1680 B
  assert(dt_row_bytes(8, 2048, rb) && rb == 64ULL * 34ULL);  // Q8_0 = 2176 B
  assert(!dt_row_bytes(13, 200, rb)); // unaligned cols rejected
  assert(!dt_row_bytes(999, 256, rb)); // unknown type rejected
  assert(dt_row_bytes(10, 256, rb) && rb == 84);  // Q2_K
  assert(dt_row_bytes(16, 256, rb) && rb == 66);  // IQ2_XXS
  assert(dt_row_bytes(17, 256, rb) && rb == 74);  // IQ2_XS
  assert(dt_row_bytes(39, 32, rb) && rb == 17);   // MXFP4

  std::vector<float> out(256, 0.0f);
  constexpr uint16_t kFp16One = 0x3C00u;

  // Q2_K: d=1.0, dmin=1.0, sc[0]=0x12 (sc=2,m=1), qs[0]=0x03 -> elem0=2*3-1=5.0, elem16=0
  {
    std::vector<uint8_t> blk(84, 0);
    blk[0] = 0x12;
    blk[16] = 0x03;
    std::memcpy(blk.data() + 80, &kFp16One, 2);
    std::memcpy(blk.data() + 82, &kFp16One, 2);
    assert(!decode_quant_row_f32(10, blk.data(), 83, 256, out.data()));
    assert(decode_quant_row_f32(10, blk.data(), blk.size(), 256, out.data()));
    assert(std::abs(out[0] - 5.0f) < 1e-5f);
    assert(std::abs(out[16] - 0.0f) < 1e-5f);
  }
  // IQ2_XXS / IQ2_XS bounds & exact first-grid checks
  {
    std::vector<uint8_t> blk(66, 0);
    std::memcpy(blk.data(), &kFp16One, 2);
    assert(!decode_quant_row_f32(16, blk.data(), 65, 256, out.data()));
    assert(decode_quant_row_f32(16, blk.data(), blk.size(), 256, out.data()));
    float expected0 = 0.125f * (float)(int8_t)(kIq2xxsGridU32[0] & 0xFFu);
    assert(std::abs(out[0] - expected0) < 1e-5f);
  }
  {
    std::vector<uint8_t> blk(74, 0);
    std::memcpy(blk.data(), &kFp16One, 2);
    assert(!decode_quant_row_f32(17, blk.data(), 73, 256, out.data()));
    assert(decode_quant_row_f32(17, blk.data(), blk.size(), 256, out.data()));
    float expected0 = 0.125f * (float)(int8_t)(kIq2xsGridU32[0] & 0xFFu);
    assert(std::abs(out[0] - expected0) < 1e-5f);
  }

  // Q5_K: d=1.0, dmin=0.0, scales[0]=1, qh[0]=1 (+16), ql[0]=3 -> (3+16)*1 = 19.0; out[32] = 0
  {
    std::vector<uint8_t> blk(176, 0);
    std::memcpy(blk.data(), &kFp16One, 2);
    blk[4] = 1; // sc[0]=1
    blk[16] = 1; // qh bit 0 -> +16 for elem 0
    blk[48] = 3; // ql low nibble = 3 for elem 0
    assert(!decode_quant_row_f32(13, blk.data(), 175, 256, out.data())); // bounds check
    assert(decode_quant_row_f32(13, blk.data(), blk.size(), 256, out.data()));
    assert(std::abs(out[0] - 19.0f) < 1e-5f);
    assert(std::abs(out[32] - 0.0f) < 1e-5f);
  }
  // Q4_K: d=1.0, dmin=1.0, sc[0]=2, m[0]=1, ql[0]=0x54 -> elem0=2*4-1=7.0, elem32=0
  {
    std::vector<uint8_t> blk(144, 0);
    std::memcpy(blk.data(), &kFp16One, 2);
    std::memcpy(blk.data() + 2, &kFp16One, 2);
    blk[4] = 2; // sc[0]=2
    blk[8] = 1; // m[0]=1
    blk[16] = 0x54; // lo=4
    assert(decode_quant_row_f32(12, blk.data(), blk.size(), 256, out.data()));
    assert(std::abs(out[0] - 7.0f) < 1e-5f);
  }
  // IQ3_S: d=1.0, sc=0 -> scale=1.0, qs[0]=0 -> kIq3sGridU32[0]=0x01010101, signs[0]=0x05 -> [-1,+1,-1,+1]
  {
    std::vector<uint8_t> blk(110, 0);
    std::memcpy(blk.data(), &kFp16One, 2);
    blk[74] = 0x05;
    assert(decode_quant_row_f32(21, blk.data(), blk.size(), 256, out.data()));
    assert(std::abs(out[0] - (-1.0f)) < 1e-5f);
    assert(std::abs(out[1] - 1.0f) < 1e-5f);
    assert(std::abs(out[2] - (-1.0f)) < 1e-5f);
    assert(std::abs(out[3] - 1.0f) < 1e-5f);
  }
  // IQ3_XXS: d=1.0 -> d*0.25=0.25, aux=0 -> scale=0.25, grid[0]=0x04040404 -> elem0..7 = 1.0
  {
    std::vector<uint8_t> blk(98, 0);
    std::memcpy(blk.data(), &kFp16One, 2);
    assert(decode_quant_row_f32(18, blk.data(), blk.size(), 256, out.data()));
    assert(std::abs(out[0] - 1.0f) < 1e-5f);
    assert(std::abs(out[7] - 1.0f) < 1e-5f);
    // aux with bit0=1 (sf=1, parity=1 -> bit7=1): elem0=-1.0, elem7=-1.0
    uint32_t aux = 1u;
    std::memcpy(blk.data() + 66, &aux, 4);
    assert(decode_quant_row_f32(18, blk.data(), blk.size(), 256, out.data()));
    assert(std::abs(out[0] - (-1.0f)) < 1e-5f);
    assert(std::abs(out[7] - (-1.0f)) < 1e-5f);
  }
  // IQ2_S: d=1.0 -> d*0.125=0.125, sc=0 -> scale=0.125, grid[0] decoded matches kIq2sGridU32[0..1]
  {
    std::vector<uint8_t> blk(82, 0);
    std::memcpy(blk.data(), &kFp16One, 2);
    blk[34] = 0x01; // negate elem 0
    assert(decode_quant_row_f32(22, blk.data(), blk.size(), 256, out.data()));
    float e0 = -(float)(int8_t)(kIq2sGridU32[0] & 0xFFu) * 0.125f;
    float e1 = (float)(int8_t)((kIq2sGridU32[0] >> 8) & 0xFFu) * 0.125f;
    assert(std::abs(out[0] - e0) < 1e-5f);
    assert(std::abs(out[1] - e1) < 1e-5f);
  }
  // IQ4_XS: d=1.0, scales_l=0x01 (ls=33 -> dl=1.0), qs[0]=0x80 -> elem0=-127, elem16=+1
  {
    std::vector<uint8_t> blk(136, 0);
    std::memcpy(blk.data(), &kFp16One, 2);
    blk[4] = 0x01; // scales_l=1, scales_h=2 -> ls = 1 | (2 << 4) = 33 -> dl = 1.0
    uint16_t sh = 2u;
    std::memcpy(blk.data() + 2, &sh, 2);
    blk[8] = 0x80;
    assert(decode_quant_row_f32(23, blk.data(), blk.size(), 256, out.data()));
    assert(std::abs(out[0] - (-127.0f)) < 1e-5f);
    assert(std::abs(out[16] - 1.0f) < 1e-5f);
  }
  // IQ4_NL: d=1.0, qs[0]=0x80 -> elem0=-127, elem16=+1
  {
    std::vector<uint8_t> blk(18, 0);
    std::memcpy(blk.data(), &kFp16One, 2);
    blk[2] = 0x80;
    assert(decode_quant_row_f32(20, blk.data(), blk.size(), 32, out.data()));
    assert(std::abs(out[0] - (-127.0f)) < 1e-5f);
    assert(std::abs(out[16] - 1.0f) < 1e-5f);
  }

  std::printf("[PASS] test_decode_quant_row_f32\n");
}

static void test_prefill_chunk_policy() {
  using strata::dt::resolve_prefill_chunk;
  assert(resolve_prefill_chunk(nullptr, 1, 256, false) == 1);     // explicit legacy sequential fallback
  assert(resolve_prefill_chunk(nullptr, 0, 256, false) == 256);   // Qwen4 default
  assert(resolve_prefill_chunk(nullptr, 0, 128, false) == 128);   // Dense default
  assert(resolve_prefill_chunk(nullptr, 0, 256, true) == 64);     // offloaded auto-clamp
  assert(resolve_prefill_chunk(nullptr, 0, 128, true) == 64);     // offloaded Dense auto-clamp
  assert(resolve_prefill_chunk(nullptr, 128, 256, false) == 128);  // explicit override
  assert(resolve_prefill_chunk(nullptr, 2048, 256, false) == 2048); // explicit 2048 allowed when VRAM query unavailable
  assert(resolve_prefill_chunk(nullptr, 0, 512, false, 230000) == 512 && resolve_prefill_chunk(nullptr, 64, 512, false, 230000) == 64);  // workspace size alone changes nothing
  assert(resolve_prefill_chunk(nullptr, 4096, 256, false) == 2048); // upper bound clamp
  std::printf("[PASS] test_prefill_chunk_policy\n");
}

static void test_kv_cache_helpers() {
  using namespace strata::dt;
  KvType kvt = KV_F32;
  assert(parse_kv_type("f32", kvt) && kvt == KV_F32);
  assert(parse_kv_type("F16", kvt) && kvt == KV_F16);
  assert(parse_kv_type("q8_0", kvt) && kvt == KV_Q8_0);
  assert(parse_kv_type("fp8", kvt) && kvt == KV_FP8);
  assert(parse_kv_type("q4rot", kvt) && kvt == KV_Q4ROT);
  assert(kv_row_bytes(KV_Q4ROT, 1024) == 32 * 18);
  assert(kv_type_supports_head_dim(KV_Q4ROT, 128));
  assert(kv_type_supports_head_dim(KV_Q4ROT, 256));
  assert(kv_type_supports_head_dim(KV_Q4ROT, 512));
  assert(!kv_type_supports_head_dim(KV_Q4ROT, 64));
  assert(!parse_kv_type("fp4", kvt));

  KvOffloadMode kvm = KV_OFFLOAD_AUTO;
  assert(parse_kv_offload_mode("auto", kvm) && kvm == KV_OFFLOAD_AUTO);
  assert(parse_kv_offload_mode("VRAM", kvm) && kvm == KV_OFFLOAD_VRAM);
  assert(parse_kv_offload_mode("gtt", kvm) && kvm == KV_OFFLOAD_GTT);
  assert(!parse_kv_offload_mode("cpu", kvm));

  assert(kv_row_bytes(KV_F32, 1024) == 4096);
  assert(kv_row_bytes(KV_F16, 1024) == 2048);
  assert(kv_row_bytes(KV_Q8_0, 1024) == 32 * 34);
  assert(kv_row_bytes(KV_Q8_0, 100) == 0); // non-multiple of 32

  assert(next_pow2_u32(1) == 1);
  assert(next_pow2_u32(2560) == 4096);
  assert(next_pow2_u32(4096) == 4096);
  assert(compute_kv_cap(32768, 0, 512) == 32768);    // global layer
  assert(compute_kv_cap(32768, 2048, 512) == 2560);  // SWA ring: window + chunk
  assert(compute_kv_cap(32768, 2048, 128) == 2560);  // rewind margin 512
  assert(compute_kv_cap(32768, 2048, 1000) == 3072); // 3048 -> multiple of 64
  assert(compute_kv_cap(2048, 2048, 512) == 2048);   // clamped to max_seq
  assert(compute_kv_cap(4096, 1024, 512) == 1536);
  assert(compute_kv_cap(32768, 2048, 512, false, 4096) == 4096);  // STRATA_HRX_SWA_CAP
  assert(compute_kv_cap(32768, 2048, 512, false, 100) == 2112);   // never below the window
  assert(compute_kv_cap(32768, 2048, 512, true) == 4096);         // F32 cache: power of two as before
  // Cutting a cache of |written| rows back to a common prefix.
  assert(kv_rollback_len(2000, 777, 2560, 2048) == 777);    // ring has not wrapped
  assert(kv_rollback_len(3500, 3400, 2560, 2048) == 3392);  // multiple of 64
  assert(kv_rollback_len(3500, 3000, 2560, 2048) == 0);     // the window before row 2944 is partly overwritten
  assert(kv_rollback_len(2600, 2047, 2560, 2048) == 0);     // shorter than the window
  assert(kv_rollback_len(9000, 5000, 32768, 0) == 5000);    // global layer
  // Global layers stay in VRAM longest; 0 bytes = shares another layer's cache.
  {
    const std::vector<uint64_t> b = {10, 40, 10, 0, 40};
    const std::vector<bool> g = {false, true, false, false, true};
    using E = DenseTransformerEngine;
    assert(E::plan_kv_vram(b, g, 100) == std::vector<bool>({true, true, true, true, true}));
    assert(E::plan_kv_vram(b, g, 90) == std::vector<bool>({true, true, false, true, true}));
    assert(E::plan_kv_vram(b, g, 0) == std::vector<bool>({false, false, false, true, false}));
  }
  std::printf("[PASS] test_kv_cache_helpers\n");
}

static void test_dflash2_selector_and_accept() {
  using namespace strata::dflash;
  // Helper: float -> bf16 (round-to-nearest-even simplified truncation for exact small ints)
  auto f32_to_bf16 = [](float v) -> uint16_t {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return (uint16_t)(u >> 16);
  };
  constexpr uint32_t B = 4, K = 3, R = 2, V = 6;
  // prev[tok] = [tok+1, 1], next[tok] = [1, tok==3 ? 10 : 0]
  std::vector<uint16_t> prev_bf16(V * R, 0), next_bf16(V * R, 0);
  for (uint32_t t = 0; t < V; ++t) {
    prev_bf16[t * R + 0] = f32_to_bf16((float)(t + 1));
    prev_bf16[t * R + 1] = f32_to_bf16(1.0f);
    next_bf16[t * R + 0] = f32_to_bf16(1.0f);
    next_bf16[t * R + 1] = f32_to_bf16(t == 3 ? 10.0f : 0.0f);
  }
  // pos 0 unused; pos 1..3 candidates
  int32_t cand_ids[B * K] = {
    0, 0, 0,
    1, 2, 3,
    4, 3, 5,
    0, 1, 2
  };
  float unary_vals[B * K] = {
    0.0f, 0.0f, 0.0f,
    5.0f, 6.0f, 0.0f,   // at pos=1: tok=3 gets pairwise +10*gate[1][1] -> beats tok=2
    2.0f, 1.0f, 2.0f,   // at pos=2: tok=3 gets pairwise +10*gate[2][1] -> beats tok=4/5
    0.5f, 0.5f, 0.5f    // at pos=3: exact tie -> first-index (0) wins!
  };
  float gates[B * R] = {
    0.0f, 0.0f,
    1.0f, 1.0f,
    1.0f, 1.0f,
    1.0f, 0.0f
  };
  std::vector<int32_t> draft;
  select_dflash2_path_greedy(/*anchor=*/0, cand_ids, unary_vals, gates,
                             prev_bf16.data(), next_bf16.data(),
                             B, K, R, V, /*softcap_post=*/false, 20.0f, draft);
  assert(draft.size() == 3);
  assert(draft[0] == 3);
  assert(draft[1] == 3);
  assert(draft[2] == 0);

  // Verify accept logic
  int32_t verify_preds[4] = {3, 3, 4, 5}; // matches first 2 drafts, diverges at index 2 -> bonus=4
  int32_t bonus = -1;
  int n_acc = compute_dflash_accept(draft.data(), (int)draft.size(), verify_preds, bonus);
  assert(n_acc == 2 && bonus == 4);

  // All accepted case
  int32_t verify_all[4] = {3, 3, 0, 5};
  n_acc = compute_dflash_accept(draft.data(), (int)draft.size(), verify_all, bonus);
  assert(n_acc == 3 && bonus == 5);

  // Zero accepted case
  int32_t verify_none[4] = {1, 3, 0, 5};
  n_acc = compute_dflash_accept(draft.data(), (int)draft.size(), verify_none, bonus);
  assert(n_acc == 0 && bonus == 1);

  // WMMA 16xN fallback boundary guards (type 12=Q4_K k-quant, type 30=BF16, type 1=F16, type 8=Q8_0)
  using strata::dt::DenseTransformerEngine;
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(16, 12, 6656, 19968, 16)) == "_16x16");
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(16, 30, 6656, 256, 16)) == "_16x16");
  // Non-multiple of 256 cols on BF16 -> falls back from 16x16 to 16x32
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(16, 30, 640, 256, 16)) == "_16x32");
  // Non-multiple of 128 cols on F16 -> falls back to 16x64
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(16, 1, 576, 256, 16)) == "_16x64");
  // Non-multiple of 16 max_m -> falls back from 16x16 to 16x32
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(16, 12, 6656, 256, 12)) == "_16x32");
  // Explicit 32 / 64 overrides
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(32, 12, 6656, 256, 16)) == "_16x32");
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(64, 12, 6656, 256, 16)) == "_16x64");
  // Register-direct 16x16_opt dispatch (upper 6 types: 12, 13, 18, 21, 22, 30)
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(16, 21, 6656, 19968, 16, true)) == "_16x16_opt");
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(16, 12, 6656, 202048, 16, true)) == "_16x16_opt");
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(16, 30, 6656, 1664, 16, true)) == "_16x16_opt");
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(16, 1, 6656, 1664, 16, true)) == "_16x16");
  assert(std::string(DenseTransformerEngine::select_wmma_16xn_suffix_for_req(16, 21, 6656, 19968, 16, false)) == "_16x16");
  // INT8 WMMA 128x64 prefill type guard (all 7 quantized types, requires M>=64)
  assert(DenseTransformerEngine::is_wmma_i8_128x64_type(8, 6656, 19968, 512));
  assert(DenseTransformerEngine::is_wmma_i8_128x64_type(12, 6656, 19968, 512));
  assert(DenseTransformerEngine::is_wmma_i8_128x64_type(14, 2560, 10240, 2048));
  assert(DenseTransformerEngine::is_wmma_i8_128x64_type(21, 6656, 19968, 512));
  assert(!DenseTransformerEngine::is_wmma_i8_128x64_type(12, 6656, 19968, 16));
  assert(!DenseTransformerEngine::is_wmma_i8_128x64_type(30, 6656, 1664, 512));
  // INT8 WMMA 128x128 / 128x64 suffix dispatch (all 7 quantized types, fallback guards)
  for (uint32_t t : {8u, 12u, 13u, 14u, 18u, 21u, 22u}) {
    assert(std::string(DenseTransformerEngine::select_pf_wmma_i8_suffix(t, 2048, 10240, 512, true)) == "_128x128");
    assert(std::string(DenseTransformerEngine::select_pf_wmma_i8_suffix(t, 2048, 10240, 512, false)) == "_128x64");
    assert(std::string(DenseTransformerEngine::select_pf_wmma_i8_suffix(t, 2048, 10240, 64, true)) == "_128x64");
    assert(std::string(DenseTransformerEngine::select_pf_wmma_i8_suffix(t, 2048, 10240, 16, true)) == "_16x16");
  }
  assert(std::string(DenseTransformerEngine::select_pf_wmma_i8_suffix(8, 2016, 10240, 512, true)) == "_128x64"); // odd bpr32=63
  // Fine-grained per-tensor VRAM/GTT planner (attention first, smallest FFN tail packing)
  {
    std::vector<uint64_t> sz = {32, 8, 8, 24, 16, 100, 100, 60};
    std::vector<uint8_t> is_attn = {1, 1, 1, 1, 1, 0, 0, 0};
    auto p_all = strata::dt::plan_tensor_vram_gtt(sz, is_attn, 1000);
    for (bool b : p_all) assert(b);
    auto p_zero = strata::dt::plan_tensor_vram_gtt(sz, is_attn, 0);
    for (bool b : p_zero) assert(!b);
    // avail=160: all 5 attn (88) fit, plus smallest FFN (60 -> total 148); two 100s spill to GTT
    auto p_mid = strata::dt::plan_tensor_vram_gtt(sz, is_attn, 160);
    assert(p_mid[0] && p_mid[1] && p_mid[2] && p_mid[3] && p_mid[4]);
    assert(!p_mid[5] && !p_mid[6] && p_mid[7]);
  }
  std::printf("[PASS] test_dflash2_selector_and_accept\n");
}

static void test_dflash_suffix_and_repack_r4() {
  // 1) Dual-Table SuffixDrafter: Table A prompt 4-gram + Table B gen priority + locked cursor + cooldown
  {
    strata::dflash::SuffixDrafter sd;
    std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    sd.reset(prompt);
    // Repeat 4-gram [10,20,30,40] -> should predict [50,60,70,...]
    int32_t c1[] = {10, 20, 30, 40};
    sd.commit(4, c1, -1);
    auto p1 = sd.peek(40, 16);
    assert(p1.has_draft());
    assert(!p1.from_gen);
    assert(p1.ids[0] == 40 && p1.ids[1] == 50 && p1.ids[2] == 60 && p1.ids[3] == 70);
    // Cursor lock continuation: commit verified drafts [50,60,70] + bonus [80]
    int next_cur = p1.tentative_cursor + 4;
    int32_t c2[] = {50, 60, 70, 80};
    sd.commit(4, c2, next_cur);
    auto p2 = sd.peek(80, 16);
    assert(p2.has_draft() && p2.from_cursor);
    assert(p2.ids[0] == 80 && p2.ids[1] == 90 && p2.ids[2] == 100);
    // Miss cooldown suppresses noisy 3-gram/4-gram, allows tick-down
    sd.note_suffix_outcome(0);
    assert(sd.miss_cooldown() == 2);
    sd.tick_dflash_round();
    assert(sd.miss_cooldown() == 1);
    sd.note_suffix_outcome(2);
    assert(sd.miss_cooldown() == 0);
  }

  // 2) RP_Q4_IQ3S (136 B / 256w) lossless round-trip bit-exact equality vs decode_quant_row_f32
  {
    constexpr size_t nblk = 4;
    constexpr size_t cols = nblk * 256;
    std::vector<uint8_t> raw(nblk * strata::repack::kIq3sSrcBlockBytes);
    uint32_t rng = 0x12345678u + 21u * 1337u;
    for (size_t i = 0; i < raw.size(); ++i) {
      rng = rng * 1664525u + 1013904223u;
      raw[i] = (uint8_t)(rng >> 24);
    }
    const uint16_t d_f16s[nblk] = {0x3C00u, 0x3800u, 0x3400u, 0x3E00u}; // 1.0, 0.5, 0.25, 1.5
    for (size_t b = 0; b < nblk; ++b) {
      std::memcpy(raw.data() + b * strata::repack::kIq3sSrcBlockBytes, &d_f16s[b], 2);
    }
    std::vector<uint8_t> rp;
    assert(strata::repack::repack_iq3s_to_rp136_parallel(raw.data(), nblk, rp, 2));
    assert(rp.size() == nblk * sizeof(strata::repack::RepackIq3sBlock));
    std::vector<float> ref(cols, 0.0f), got(cols, 0.0f);
    assert(strata::dt::decode_quant_row_f32(21u, raw.data(), raw.size(), (uint32_t)cols, ref.data()));
    assert(strata::repack::dequant_rp_iq3s_row_f32(rp.data(), cols, got.data()));
    for (size_t i = 0; i < cols; ++i) {
      assert(ref[i] == got[i]);
    }
  }
  // w1 Split-K auto selection bounds (rows, cols, m_cap)
  assert(strata::dt::DenseTransformerEngine::select_w1_split_k(19968, 6656, 16) == 1);
  assert(strata::dt::DenseTransformerEngine::select_w1_split_k(6656, 6656, 16) == 4);
  assert(strata::dt::DenseTransformerEngine::select_w1_split_k(512, 6656, 16) == 8);
  assert(strata::dt::DenseTransformerEngine::select_w1_split_k(512, 1024, 16) == 2); // bpr=4 caps sk to 2
  assert(strata::dt::DenseTransformerEngine::select_w1_split_k(2048, 6656, 512) == 1);
  // Round 7: 16x64_opt / fused gate-up selectors (pure static, env-independent)
  {
    using E = strata::dt::DenseTransformerEngine;
    assert(std::string(E::select_wmma_16x64_opt(12, 6656, 19968, 16, true)) == "_16x64_opt");
    assert(std::string(E::select_wmma_16x64_opt(21, 6656, 6656, 16, true)) == "_16x64_opt");
    assert(E::select_wmma_16x64_opt(21, 6656, 6656, 16, false) == nullptr);   // toggle off
    assert(E::select_wmma_16x64_opt(21, 6656, 6656, 32, true) == nullptr);    // M != 16
    assert(E::select_wmma_16x64_opt(21, 6656, 2600, 16, true) == nullptr);    // rows % 64 != 0
    assert(E::select_wmma_16x64_opt(30, 6656, 6656, 16, true) == nullptr);    // bf16 not covered
    assert(E::select_wmma_16x64_opt(14, 6656, 6656, 16, true) == nullptr);    // q6_k not covered
    assert(std::string(E::select_wmma_16x64_opt(21, 6656, 6656, 16, true, true)) == "_16x64_opt"); // rp_iq3s
    assert(E::select_wmma_16x64_opt(12, 6656, 6656, 16, true, true) == nullptr);
    // Decode fused gate+up
    assert(std::string(E::select_ffn_gu_sym(12, 12, false, false, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_q4_k_dp4a");
    assert(std::string(E::select_ffn_gu_sym(21, 21, false, false, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_iq3_s_dp4a");
    assert(std::string(E::select_ffn_gu_sym(18, 18, false, false, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_iq3_xxs_dp4a");
    assert(std::string(E::select_ffn_gu_sym(22, 22, false, false, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_iq2_s_dp4a");
    assert(std::string(E::select_ffn_gu_sym(21, 21, true, true, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_rp_iq3s_dp4a");
    assert(E::select_ffn_gu_sym(21, 21, true, false, 6656, 6656, 19968, 19968, true) == nullptr);   // mixed rp
    assert(E::select_ffn_gu_sym(12, 21, false, false, 6656, 6656, 19968, 19968, true) == nullptr);  // type mismatch
    assert(E::select_ffn_gu_sym(14, 14, false, false, 6656, 6656, 19968, 19968, true) == nullptr);  // q6_k
    assert(E::select_ffn_gu_sym(12, 12, false, false, 6656, 6656, 19968, 19968, false) == nullptr); // toggle off
    // Verify fused gate+up (M=16 only)
    assert(std::string(E::select_vf_gu_sym(12, 12, false, false, 6656, 6656, 19968, 19968, 16, true)) == "wmma_gemm_gu_q4_k_16x16_opt_act");
    assert(std::string(E::select_vf_gu_sym(21, 21, false, false, 6656, 6656, 19968, 19968, 16, true)) == "wmma_gemm_gu_iq3_s_16x16_opt_act");
    assert(std::string(E::select_vf_gu_sym(21, 21, true, true, 6656, 6656, 19968, 19968, 16, true)) == "wmma_gemm_gu_rp_iq3s_16x16_opt_act");
    assert(E::select_vf_gu_sym(18, 18, false, false, 6656, 6656, 19968, 19968, 16, true) == nullptr);
    assert(E::select_vf_gu_sym(12, 12, false, false, 6656, 6656, 19968, 19968, 512, true) == nullptr);
    assert(E::select_vf_gu_sym(12, 12, false, false, 6656, 6656, 19968, 19968, 16, false) == nullptr);
    // Auto-disable VF_GU_FUSED when GTT/staging offload is active (unless explicitly forced)
    assert(E::resolve_vf_gu_fused(/*has_offload=*/false, -1) == true);
    assert(E::resolve_vf_gu_fused(/*has_offload=*/true, -1) == false);
    assert(E::resolve_vf_gu_fused(/*has_offload=*/true, 1) == true);
    assert(E::resolve_vf_gu_fused(/*has_offload=*/false, 0) == false);
    // Round 8: Decode fused gate+up+act -> direct Q8_1 (requires rows % 32 == 0)
    assert(std::string(E::select_ffn_gu_q8_sym(12, 12, false, false, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_q4_k_q8_1");
    assert(std::string(E::select_ffn_gu_q8_sym(21, 21, false, false, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_iq3_s_q8_1");
    assert(std::string(E::select_ffn_gu_q8_sym(18, 18, false, false, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_iq3_xxs_q8_1");
    assert(std::string(E::select_ffn_gu_q8_sym(22, 22, false, false, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_iq2_s_q8_1");
    assert(std::string(E::select_ffn_gu_q8_sym(21, 21, true, true, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_rp_iq3s_q8_1");
    assert(E::select_ffn_gu_q8_sym(12, 12, false, false, 6656, 6656, 19952, 19952, true) == nullptr); // rows % 32 != 0
    assert(E::select_ffn_gu_q8_sym(21, 21, true, false, 6656, 6656, 19968, 19968, true) == nullptr);  // mixed rp
    assert(E::select_ffn_gu_q8_sym(12, 21, false, false, 6656, 6656, 19968, 19968, true) == nullptr); // type mismatch
    assert(E::select_ffn_gu_q8_sym(12, 12, false, false, 6656, 6656, 19968, 19968, false) == nullptr);
  }
  // Round 9: RP_Q3_IQ2S (108 B) and RP_Q4_IQ3XXS (136 B) bit-exact round-trip + priority + selectors
  {
    // 1) RP_Q3_IQ2S (108 B / 256w)
    constexpr size_t nblk = 8;
    constexpr size_t cols = nblk * 256;
    std::vector<uint8_t> raw(nblk * strata::repack::kIq2sSrcBlockBytes);
    uint32_t rng = 0x51A2B3C4u;
    for (size_t i = 0; i < raw.size(); ++i) {
      rng = rng * 1664525u + 1013904223u;
      raw[i] = (uint8_t)(rng >> 24);
    }
    const uint16_t d_f16s[nblk] = {0x3C00u, 0x3800u, 0x3400u, 0x3E00u, 0x3000u, 0x3A00u, 0x3600u, 0x4000u};
    for (size_t b = 0; b < nblk; ++b) {
      std::memcpy(raw.data() + b * strata::repack::kIq2sSrcBlockBytes, &d_f16s[b], 2);
    }
    std::vector<uint8_t> rp;
    assert(strata::repack::repack_iq2s_to_rp108_parallel(raw.data(), nblk, rp, 2));
    assert(rp.size() == nblk * sizeof(strata::repack::RepackIq2sBlock));
    assert(sizeof(strata::repack::RepackIq2sBlock) == 108);
    std::vector<float> ref(cols, 0.0f), got(cols, 0.0f);
    assert(strata::dt::decode_quant_row_f32(22u, raw.data(), raw.size(), (uint32_t)cols, ref.data()));
    assert(strata::repack::dequant_rp_iq2s_row_f32(rp.data(), cols, got.data()));
    for (size_t i = 0; i < cols; ++i) {
      assert(ref[i] == got[i]);
    }
  }
  {
    // 2) RP_Q4_IQ3XXS (136 B / 256w)
    constexpr size_t nblk = 8;
    constexpr size_t cols = nblk * 256;
    std::vector<uint8_t> raw(nblk * strata::repack::kIq3xxsSrcBlockBytes);
    uint32_t rng = 0x7F3D19E5u;
    for (size_t i = 0; i < raw.size(); ++i) {
      rng = rng * 1664525u + 1013904223u;
      raw[i] = (uint8_t)(rng >> 24);
    }
    const uint16_t d_f16s[nblk] = {0x3C00u, 0x3800u, 0x3400u, 0x3E00u, 0x3000u, 0x3A00u, 0x3600u, 0x4000u};
    for (size_t b = 0; b < nblk; ++b) {
      std::memcpy(raw.data() + b * strata::repack::kIq3xxsSrcBlockBytes, &d_f16s[b], 2);
    }
    std::vector<uint8_t> rp;
    assert(strata::repack::repack_iq3xxs_to_rp136_parallel(raw.data(), nblk, rp, 2));
    assert(rp.size() == nblk * sizeof(strata::repack::RepackIq3xxsBlock));
    assert(sizeof(strata::repack::RepackIq3xxsBlock) == 136);
    std::vector<float> ref(cols, 0.0f), got(cols, 0.0f);
    assert(strata::dt::decode_quant_row_f32(18u, raw.data(), raw.size(), (uint32_t)cols, ref.data()));
    assert(strata::repack::dequant_rp_iq3xxs_row_f32(rp.data(), cols, got.data()));
    for (size_t i = 0; i < cols; ++i) {
      assert(ref[i] == got[i]);
    }
  }
  {
    // 3) Priority order (IQ2_S -> IQ3_XXS -> IQ3_S) + STRATA_HRX_REPACK_TYPES parser
    assert(strata::repack::repack_type_priority(22u) < strata::repack::repack_type_priority(18u));
    assert(strata::repack::repack_type_priority(18u) < strata::repack::repack_type_priority(21u));
    assert(strata::repack::parse_repack_type_mask(nullptr) == 0x7u);
    assert(strata::repack::parse_repack_type_mask("all") == 0x7u);
    assert(strata::repack::parse_repack_type_mask("0") == 0x0u);
    assert(strata::repack::parse_repack_type_mask("21") == 0x4u);
    assert(strata::repack::parse_repack_type_mask("22") == 0x1u);
    assert(strata::repack::parse_repack_type_mask("22,18") == 0x3u);
    assert(strata::repack::is_repack_type_allowed(0x3u, 22u));
    assert(strata::repack::is_repack_type_allowed(0x3u, 18u));
    assert(!strata::repack::is_repack_type_allowed(0x3u, 21u));

    // 4) Selectors for rp_iq2s and rp_iq3xxs
    using E = strata::dt::DenseTransformerEngine;
    assert(std::string(E::select_ffn_gu_sym(22, 22, true, true, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_rp_iq2s_dp4a");
    assert(std::string(E::select_ffn_gu_sym(18, 18, true, true, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_rp_iq3xxs_dp4a");
    assert(std::string(E::select_ffn_gu_q8_sym(22, 22, true, true, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_rp_iq2s_q8_1");
    assert(std::string(E::select_ffn_gu_q8_sym(18, 18, true, true, 6656, 6656, 19968, 19968, true)) == "gemv_gu_act_rp_iq3xxs_q8_1");
    assert(E::select_ffn_gu_q8_sym(22, 22, true, false, 6656, 6656, 19968, 19968, true) == nullptr);
    assert(std::string(E::select_vf_gu_sym(22, 22, true, true, 6656, 6656, 19968, 19968, 16, true)) == "wmma_gemm_gu_rp_iq2s_16x16_opt_act");
    assert(std::string(E::select_vf_gu_sym(18, 18, true, true, 6656, 6656, 19968, 19968, 16, true)) == "wmma_gemm_gu_rp_iq3xxs_16x16_opt_act");
    assert(E::select_vf_gu_sym(22, 22, true, true, 6656, 6656, 19968, 19968, 512, true) == nullptr);
    assert(E::select_wmma_16x64_opt(22, 6656, 6656, 16, true, true) == nullptr);
    assert(E::select_wmma_16x64_opt(18, 6656, 6656, 16, true, true) == nullptr);
  }
  std::printf("[PASS] test_dflash_suffix_and_repack_r4\n");
}

static void test_kv_prefix_cache_and_fp8() {
  using namespace strata::cache;
  namespace fs = std::filesystem;

  // 1) Multi-slot LRU eviction + longest prefix match
  PrefixFingerprint env{};
  init_fingerprint_magic(env);
  env.model_size_bytes = 123456789ULL;
  env.model_name_hash = fnv64_str("test.gguf");
  env.arch_hash = fnv64_str("gemma3");
  env.n_layer = 4;
  env.n_kv = 2;
  env.head_dim = 128;
  env.kv_type = 2;
  env.max_seq = 4096;
  env.layer_caps_hash = 0xCAFEBABE12345678ULL;

  KvPrefixCache cache;
  cache.configure(/*max_slots=*/2, "", env);
  std::vector<int32_t> tA = {1, 2, 3};
  std::vector<int32_t> tB = {10, 20, 30};
  std::vector<int32_t> tC = {1, 2, 3, 4, 5};
  cache.store_slot(tA, "A", std::vector<uint8_t>(16, 0xAA), false);
  cache.store_slot(tB, "B", std::vector<uint8_t>(16, 0xBB), false);
  assert(cache.slot_count() == 2);

  // Access A to refresh its LRU timestamp; then storing C must evict B, keeping A and C.
  int sidx = -1;
  bool dhit = false;
  const PrefixSlot* hA = cache.find_longest_prefix({1, 2, 3, 99}, sidx, dhit);
  assert(hA && !dhit && hA->token_ids == tA && sidx == 0);
  cache.store_slot(tC, "C", std::vector<uint8_t>(24, 0xCC), false);
  assert(cache.slot_count() == 2);
  // B was evicted
  assert(cache.find_longest_prefix({10, 20, 30, 40}, sidx, dhit) == nullptr);
  // Longest match among A([1,2,3]) and C([1,2,3,4,5]) for query [1,2,3,4,5,6] must be C
  const PrefixSlot* hC = cache.find_longest_prefix({1, 2, 3, 4, 5, 6}, sidx, dhit);
  assert(hC && !dhit && hC->token_ids == tC);
  // Exact-equal query [1,2,3,4,5] cannot reuse C (needs >=1 suffix token), falls back to A
  const PrefixSlot* hExact = cache.find_longest_prefix({1, 2, 3, 4, 5}, sidx, dhit);
  assert(hExact && !dhit && hExact->token_ids == tA);

  // 2) Atomic disk persistence round-trip + fingerprint mismatch + corruption rejection
  fs::path tmp_dir = make_unique_test_temp_dir("hrx_kv_prefix_cache_test");
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  {
    KvPrefixCache writer;
    writer.configure(2, tmp_dir.string(), env);
    std::vector<uint8_t> blob = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    assert(writer.store_slot(tC, "C", std::move(blob), /*persist_to_disk=*/true) >= 0);
  }
  {
    // Valid reload
    KvPrefixCache reader;
    reader.configure(2, tmp_dir.string(), env);
    const PrefixSlot* h = reader.find_longest_prefix({1, 2, 3, 4, 5, 6}, sidx, dhit);
    assert(h && dhit && h->from_disk && h->token_ids == tC && h->kv_blob.size() == 12);
    assert(h->kv_blob[0] == 1 && h->kv_blob[11] == 12);
    // Second query hits RAM (disk_hit == false)
    const PrefixSlot* h2 = reader.find_longest_prefix({1, 2, 3, 4, 5, 7}, sidx, dhit);
    assert(h2 && !dhit && h2->token_ids == tC);
  }
  {
    // Fingerprint mismatch (different model_size_bytes / kv_type / layer_caps_hash) must reject
    PrefixFingerprint bad_env = env;
    bad_env.model_size_bytes += 1;
    KvPrefixCache reader_bad1;
    reader_bad1.configure(2, tmp_dir.string(), bad_env);
    assert(reader_bad1.find_longest_prefix({1, 2, 3, 4, 5, 6}, sidx, dhit) == nullptr);

    bad_env = env;
    bad_env.kv_type = 1;
    KvPrefixCache reader_bad2;
    reader_bad2.configure(2, tmp_dir.string(), bad_env);
    assert(reader_bad2.find_longest_prefix({1, 2, 3, 4, 5, 6}, sidx, dhit) == nullptr);

    bad_env = env;
    bad_env.layer_caps_hash ^= 1ULL;
    KvPrefixCache reader_bad3;
    reader_bad3.configure(2, tmp_dir.string(), bad_env);
    assert(reader_bad3.find_longest_prefix({1, 2, 3, 4, 5, 6}, sidx, dhit) == nullptr);
  }
  {
    // Corrupt 1 byte of blob -> FNV64 mismatch must reject
    fs::path entry_path;
    for (const auto& ent : fs::directory_iterator(tmp_dir, ec)) {
      if (ent.path().extension() == ".hrxkv") { entry_path = ent.path(); break; }
    }
    assert(!entry_path.empty());
    std::vector<uint8_t> raw;
    {
      std::ifstream ifs(entry_path, std::ios::binary);
      raw.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    }
    assert(raw.size() > sizeof(PrefixFingerprint) + 4);
    raw.back() ^= 0x01u;
    {
      std::ofstream ofs(entry_path, std::ios::binary | std::ios::trunc);
      ofs.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize)raw.size());
    }
    KvPrefixCache reader_corrupt;
    reader_corrupt.configure(2, tmp_dir.string(), env);
    assert(reader_corrupt.find_longest_prefix({1, 2, 3, 4, 5, 6}, sidx, dhit) == nullptr);

    // Truncated file must reject
    {
      std::ofstream ofs(entry_path, std::ios::binary | std::ios::trunc);
      ofs.write(reinterpret_cast<const char*>(raw.data()), 16);
    }
    KvPrefixCache reader_trunc;
    reader_trunc.configure(2, tmp_dir.string(), env);
    assert(reader_trunc.find_longest_prefix({1, 2, 3, 4, 5, 6}, sidx, dhit) == nullptr);
  }
  fs::remove_all(tmp_dir, ec);

  // 2b) LCP partial prefix reuse (RAM hit + disk reload + min_prefix threshold + overflow guard)
  {
    fs::path lcp_dir = make_unique_test_temp_dir("hrx_kv_prefix_lcp_test");
    fs::remove_all(lcp_dir, ec);
    std::vector<int32_t> sys_a(20);
    for (int i = 0; i < 20; ++i) sys_a[i] = 100 + i;
    std::vector<int32_t> p_q1 = sys_a;
    p_q1.insert(p_q1.end(), {901, 902, 903, 904, 905});
    std::vector<int32_t> p_q3 = sys_a;
    p_q3.insert(p_q3.end(), {801, 802, 803, 804, 805, 806});
    std::vector<int32_t> p_short = {100, 101, 102, 103, 777};

    {
      KvPrefixCache lcp_cache;
      lcp_cache.configure(4, lcp_dir.string(), env);
      assert(lcp_cache.store_slot(p_q1, "sys_a+Q1", std::vector<uint8_t>(200, 0x5A), true) == 0);
      size_t lcp_len = 0;
      const PrefixSlot* h_ram = lcp_cache.find_longest_common_prefix(p_q3, sidx, lcp_len, dhit, 16);
      assert(h_ram && !dhit && sidx == 0 && lcp_len == 20 && h_ram->token_ids == p_q1);
      // Below min_prefix_tokens (4 < 16) must miss
      assert(lcp_cache.find_longest_common_prefix(p_short, sidx, lcp_len, dhit, 16) == nullptr);
      // Identical prompt capped at pids.size() - 1
      const PrefixSlot* h_same = lcp_cache.find_longest_common_prefix(p_q1, sidx, lcp_len, dhit, 16);
      assert(h_same && !dhit && lcp_len == p_q1.size() - 1);
    }
    {
      KvPrefixCache lcp_reader;
      lcp_reader.configure(4, lcp_dir.string(), env);
      size_t lcp_len = 0;
      const PrefixSlot* h_disk = lcp_reader.find_longest_common_prefix(p_q3, sidx, lcp_len, dhit, 16);
      assert(h_disk && dhit && h_disk->from_disk && lcp_len == 20 && h_disk->token_ids == p_q1);
      assert(h_disk->kv_blob.size() == 200 && h_disk->kv_blob[0] == 0x5A);
    }
    {
      // Truncated file with wrapped uint64_t blob_bytes must reject safely
      fs::path entry_path;
      for (const auto& ent : fs::directory_iterator(lcp_dir, ec)) {
        if (ent.path().extension() == ".hrxkv") { entry_path = ent.path(); break; }
      }
      assert(!entry_path.empty());
      std::vector<uint8_t> raw;
      {
        std::ifstream ifs(entry_path, std::ios::binary);
        raw.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
      }
      raw.resize(sizeof(PrefixFingerprint) + 8);
      PrefixFingerprint fp{};
      std::memcpy(&fp, raw.data(), sizeof(fp));
      uint64_t tok_bytes = (uint64_t)fp.valid_tokens * sizeof(int32_t);
      fp.blob_bytes = (uint64_t)raw.size() - (sizeof(PrefixFingerprint) + tok_bytes);
      std::memcpy(raw.data(), &fp, sizeof(fp));
      {
        std::ofstream ofs(entry_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize)raw.size());
      }
      KvPrefixCache lcp_ovf;
      lcp_ovf.configure(4, lcp_dir.string(), env);
      size_t lcp_len = 0;
      assert(lcp_ovf.find_longest_common_prefix(p_q3, sidx, lcp_len, dhit, 16) == nullptr);
    }
    fs::remove_all(lcp_dir, ec);
  }

  // 3) Round 10 FP8 WMMA selector boundary checks
  using E = strata::dt::DenseTransformerEngine;
  assert(E::is_wmma_fp8_ok(12, 6656, 19968, 512));
  assert(E::is_wmma_fp8_ok(21, 6656, 19968, 128));
  assert(E::is_wmma_fp8_ok(18, 6656, 6656, 512));
  assert(!E::is_wmma_fp8_ok(12, 6656, 19968, 16));   // M=16 verify stays FP16
  assert(!E::is_wmma_fp8_ok(12, 6656, 19968, 64));   // M<128 rejected
  assert(!E::is_wmma_fp8_ok(14, 6656, 19968, 512));  // Q6_K unsupported
  assert(!E::is_wmma_fp8_ok(22, 6656, 19968, 512));  // IQ2_S unsupported
  assert(!E::is_wmma_fp8_ok(8, 6656, 19968, 512));   // Q8_0 unsupported
  assert(!E::is_wmma_fp8_ok(12, 640, 19968, 512));   // cols % 256 != 0
  assert(!E::is_wmma_fp8_ok(12, 6656, 32, 512));     // rows < 64
  std::printf("[PASS] test_kv_prefix_cache_and_fp8\n");
}

static void test_repack_gu_atomic_pairing_and_priority() {
  using E = strata::dt::DenseTransformerEngine;
  namespace rp = strata::repack;

  // 1) Verify-ROI priority ordering: IQ3_S gu pair < IQ2_S < single IQ3_S < IQ3_XXS < other
  assert(E::repack_group_priority(true, rp::kIq3sTypeId) == 0);
  assert(E::repack_group_priority(false, rp::kIq2sTypeId) == 1);
  assert(E::repack_group_priority(true, rp::kIq2sTypeId) == 1);
  assert(E::repack_group_priority(false, rp::kIq3sTypeId) == 2);
  assert(E::repack_group_priority(false, rp::kIq3xxsTypeId) == 3);
  assert(E::repack_group_priority(true, rp::kIq3xxsTypeId) == 3);
  assert(E::repack_group_priority(false, 12u) == 4);

  // 2) Gate+Up atomic pairing guard (type + 2D dims must match)
  const std::vector<uint64_t> d_gu{4096, 12288};
  const std::vector<uint64_t> d_other{4096, 14336};
  const std::vector<uint64_t> d_1d{4096};
  assert(E::repack_can_pair_gu(rp::kIq3sTypeId, d_gu, rp::kIq3sTypeId, d_gu));
  assert(!E::repack_can_pair_gu(rp::kIq3sTypeId, d_gu, rp::kIq3xxsTypeId, d_gu));
  assert(!E::repack_can_pair_gu(rp::kIq3sTypeId, d_gu, rp::kIq3sTypeId, d_other));
  assert(!E::repack_can_pair_gu(rp::kIq3sTypeId, d_1d, rp::kIq3sTypeId, d_1d));

  // 3) Atomic budget invariant: when remaining budget covers only 1 half of a gu pair,
  //    the pair is skipped as a unit (never half-repacked -> rp_g == rp_u preserved),
  //    while smaller single tensors that fit can still be accepted.
  struct SimGroup {
    bool is_gu_pair;
    uint32_t type;
    uint64_t total_delta;
    uint64_t sort_bytes;
    bool accepted = false;
  };
  std::vector<SimGroup> groups = {
    {false, rp::kIq3xxsTypeId, 4, 200},
    {false, rp::kIq3sTypeId,   6, 100},
    {true,  rp::kIq3sTypeId,  16, 300}, // pair #1 (fits)
    {true,  rp::kIq3sTypeId,  16, 280}, // pair #2 (does NOT fit in remaining 10 -> must skip atomically)
    {false, rp::kIq2sTypeId,   8, 150}, // fits in remaining 10
  };
  std::stable_sort(groups.begin(), groups.end(), [](const SimGroup& a, const SimGroup& b) {
    int pa = E::repack_group_priority(a.is_gu_pair, a.type);
    int pb = E::repack_group_priority(b.is_gu_pair, b.type);
    if (pa != pb) return pa < pb;
    return a.sort_bytes > b.sort_bytes;
  });
  assert(groups[0].is_gu_pair && groups[0].sort_bytes == 300);
  assert(groups[1].is_gu_pair && groups[1].sort_bytes == 280);
  assert(groups[2].type == rp::kIq2sTypeId);
  assert(!groups[3].is_gu_pair && groups[3].type == rp::kIq3sTypeId);
  assert(groups[4].type == rp::kIq3xxsTypeId);

  uint64_t budget = 26;
  uint64_t used = 0;
  for (auto& g : groups) {
    if (used + g.total_delta <= budget) {
      used += g.total_delta;
      g.accepted = true;
    }
  }
  assert(groups[0].accepted);  // pair #1: +16 (used=16)
  assert(!groups[1].accepted); // pair #2: +16 > 26 -> skipped atomically!
  assert(groups[2].accepted);  // IQ2_S:   +8  (used=24)
  assert(!groups[3].accepted); // IQ3_S:   +6  > 26
  assert(!groups[4].accepted); // IQ3_XXS: +4  > 26
  assert(used == 24);
  std::printf("[PASS] test_repack_gu_atomic_pairing_and_priority\n");
}

static void test_quant_ext_q4_0_q3_k_iq4_nl() {
  using strata::dt::decode_quant_row_f32;
  using strata::dt::dt_row_bytes;
  using strata::dt::dt_type_block_bytes;
  using strata::dt::dt_type_block_elems;
  using ::kValuesIq4nlI8;

  // 1) Block geometry & row-byte checks
  assert(dt_type_block_elems(2) == 32 && dt_type_block_bytes(2) == 18);     // Q4_0
  assert(dt_type_block_elems(11) == 256 && dt_type_block_bytes(11) == 110); // Q3_K
  assert(dt_type_block_elems(20) == 32 && dt_type_block_bytes(20) == 18);   // IQ4_NL

  uint64_t rb = 0;
  assert(dt_row_bytes(2, 2048, rb) && rb == 64ULL * 18ULL);
  assert(dt_row_bytes(11, 2048, rb) && rb == 8ULL * 110ULL);
  assert(dt_row_bytes(20, 2048, rb) && rb == 64ULL * 18ULL);
  assert(!dt_row_bytes(2, 30, rb));
  assert(!dt_row_bytes(11, 128, rb));

  constexpr uint16_t kFp16Half = 0x3800u; // 0.5f
  constexpr uint16_t kFp16One  = 0x3C00u; // 1.0f

  // 2) Q4_0: d=0.5, all 16 nibble values in lo (0..15) and reverse in hi (15..0)
  {
    std::vector<uint8_t> blk(18, 0);
    std::memcpy(blk.data(), &kFp16Half, 2);
    for (int j = 0; j < 16; ++j) {
      blk[2 + j] = (uint8_t)((j & 0xF) | (((15 - j) & 0xF) << 4));
    }
    std::vector<float> out(32, 0.0f);
    assert(!decode_quant_row_f32(2, blk.data(), 17, 32, out.data()));
    assert(decode_quant_row_f32(2, blk.data(), blk.size(), 32, out.data()));
    for (int j = 0; j < 16; ++j) {
      float exp_lo = 0.5f * (float)(j - 8);
      float exp_hi = 0.5f * (float)((15 - j) - 8);
      assert(std::abs(out[j] - exp_lo) < 1e-6f);
      assert(std::abs(out[j + 16] - exp_hi) < 1e-6f);
    }
  }

  // 3) IQ4_NL: d=1.0, verify all 16 LUT entries across lo & hi halves
  {
    std::vector<uint8_t> blk(18, 0);
    std::memcpy(blk.data(), &kFp16One, 2);
    for (int j = 0; j < 16; ++j) {
      blk[2 + j] = (uint8_t)((j & 0xF) | (((15 - j) & 0xF) << 4));
    }
    std::vector<float> out(32, 0.0f);
    assert(decode_quant_row_f32(20, blk.data(), blk.size(), 32, out.data()));
    for (int j = 0; j < 16; ++j) {
      assert(std::abs(out[j] - (float)kValuesIq4nlI8[j]) < 1e-6f);
      assert(std::abs(out[j + 16] - (float)kValuesIq4nlI8[15 - j]) < 1e-6f);
    }
  }

  // 4) Q3_K: full 256-elem block with distinct 6-bit scales (covering sb<8, sb>=8, all hi2 bit lanes,
  //    negative & positive scales) and mixed qs + hmask bits, verified against GGML reference unpack.
  {
    std::vector<uint8_t> blk(110, 0);
    for (int i = 0; i < 32; ++i) blk[i] = (uint8_t)((i * 37 + 11) & 0xFF);       // hmask[32]
    for (int i = 0; i < 64; ++i) blk[32 + i] = (uint8_t)((i * 53 + 7) & 0xFF);   // qs[64]
    for (int i = 0; i < 12; ++i) blk[96 + i] = (uint8_t)((i * 29 + 3) & 0xFF);   // scales[12]
    std::memcpy(blk.data() + 108, &kFp16Half, 2);                                // d = 0.5f

    std::vector<float> out(256, 0.0f);
    assert(!decode_quant_row_f32(11, blk.data(), 109, 256, out.data()));
    assert(decode_quant_row_f32(11, blk.data(), blk.size(), 256, out.data()));

    // Reference GGML dequantize_row_q3_K (aux[4] bit-packing)
    uint32_t aux[4] = {0, 0, 0, 0};
    std::memcpy(aux, blk.data() + 96, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
    aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
    aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
    int8_t ref_sc[16];
    std::memcpy(ref_sc, aux, 16);

    const uint8_t* q = blk.data() + 32;
    const uint8_t* hm = blk.data();
    uint8_t m = 1;
    int is = 0;
    int idx = 0;
    for (int n = 0; n < 256; n += 128) {
      int shift = 0;
      for (int j = 0; j < 4; ++j) {
        float dl0 = 0.5f * (float)(ref_sc[is++] - 32);
        for (int l = 0; l < 16; ++l) {
          int qv = (int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
          assert(std::abs(out[idx++] - dl0 * (float)qv) < 1e-5f);
        }
        float dl1 = 0.5f * (float)(ref_sc[is++] - 32);
        for (int l = 0; l < 16; ++l) {
          int qv = (int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
          assert(std::abs(out[idx++] - dl1 * (float)qv) < 1e-5f);
        }
        shift += 2;
        m <<= 1;
      }
      q += 32;
    }
    assert(idx == 256);
  }

  std::printf("[PASS] test_quant_ext_q4_0_q3_k_iq4_nl\n");
}

static void test_mistral3_granite_arch_and_yarn_rope() {
  using strata::dt::DenseConfig;
  using strata::dt::is_dense_arch;

  assert(is_dense_arch("mistral3"));
  assert(is_dense_arch("granite"));

  {
    DenseConfig g;
    g.arch = "granite";
    g.n_embd = 4096;
    g.head_dim = 128;
    g.embedding_scale = 12.0f;
    g.residual_scale = 0.22f;
    g.attention_scale = 0.0078125f;
    g.logit_scale = 1.0f / 16.0f;
    assert(g.is_granite());
    assert(!g.use_rope_neox());
    assert(!g.is_geglu());
    assert(std::abs(g.embed_scale() - 12.0f) < 1e-6f);
    assert(std::abs(g.attn_scale() - 0.0078125f) < 1e-7f);
    assert(std::abs(g.residual_scale - 0.22f) < 1e-6f);
    assert(std::abs(g.logit_scale - 0.0625f) < 1e-6f);
  }

  {
    DenseConfig m;
    m.arch = "mistral3";
    m.head_dim = 128;
    m.rope_freq_base = 1000000.0f;
    m.rope_scaling_type = "yarn";
    m.rope_scaling_factor = 16.0f;
    m.rope_orig_ctx_len = 16384;
    assert(m.is_mistral3());
    assert(!m.use_rope_neox());
    assert(std::abs(m.effective_rope_scale() - 16.0f) < 1e-6f);

    std::vector<float> cs;
    DenseConfig::compute_rope_cos_sin(cs, 8, 128, 1000000.0f, 16.0f, "yarn", 16384);
    assert(cs.size() == 8ULL * 64ULL * 2ULL);
    const double mscale = 0.1 * std::log(16.0) + 1.0;
    const int pos = 5;
    float c0 = cs[((size_t)pos * 64 + 0) * 2 + 0];
    float s0 = cs[((size_t)pos * 64 + 0) * 2 + 1];
    assert(std::abs((double)c0 - std::cos((double)pos) * mscale) < 1e-5);
    assert(std::abs((double)s0 - std::sin((double)pos) * mscale) < 1e-5);
    assert(std::abs((double)c0 * c0 + (double)s0 * s0 - mscale * mscale) < 1e-4);

    double freq_lo = std::pow(1000000.0, -126.0 / 128.0);
    double ang_lo = ((double)pos / 16.0) * freq_lo;
    float c63 = cs[((size_t)pos * 64 + 63) * 2 + 0];
    float s63 = cs[((size_t)pos * 64 + 63) * 2 + 1];
    assert(std::abs((double)c63 - std::cos(ang_lo) * mscale) < 1e-5);
    assert(std::abs((double)s63 - std::sin(ang_lo) * mscale) < 1e-5);

    std::vector<float> cs_lin;
    DenseConfig::compute_rope_cos_sin(cs_lin, 4, 128, 10000.0f, 2.0f, "linear", 0);
    float cl = cs_lin[(3ULL * 64 + 0) * 2 + 0];
    float sl = cs_lin[(3ULL * 64 + 0) * 2 + 1];
    assert(std::abs((double)cl * cl + (double)sl * sl - 1.0) < 1e-5);
  }

  std::printf("[PASS] test_mistral3_granite_arch_and_yarn_rope\n");
}

static void test_phi3_olmo2_split_and_config() {
  using strata::dt::DenseConfig;
  using strata::dt::DenseTensorDesc;
  using strata::dt::is_dense_arch;
  using strata::dt::dt_row_bytes;

  assert(is_dense_arch("phi3"));
  assert(is_dense_arch("olmo2"));

  // 1. Phi-3 / Phi-4 fused QKV + fused Gate/Up zero-copy virtual tmeta split
  {
    DenseConfig p;
    p.arch = "phi3";
    p.n_layer = 2;
    p.n_embd = 3072;
    p.n_ff = 8192;
    p.n_head = 32;
    p.n_head_kv = 8;
    p.head_dim = 96;
    p.q_dim = 3072;
    p.kv_dim = 768;
    assert(p.is_phi3());
    assert(p.use_rope_neox());
    assert(p.layer_rope_mode(0) == 1);

    uint64_t rb_q4k = 0;
    assert(dt_row_bytes(12, p.n_embd, rb_q4k)); // Q4_K (type 12)
    assert(rb_q4k == (3072ULL / 256ULL) * 144ULL);

    std::unordered_map<std::string, DenseTensorDesc> tm;
    for (uint32_t l = 0; l < p.n_layer; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      DenseTensorDesc qkv;
      qkv.name = pfx + "attn_qkv.weight";
      qkv.dims = {p.n_embd, (uint64_t)p.q_dim + 2ULL * p.kv_dim};
      qkv.type = 12;
      qkv.offset = 100000ULL + l * 50000000ULL;
      qkv.nbytes = qkv.dims[1] * rb_q4k;
      tm[qkv.name] = qkv;

      DenseTensorDesc qkv_b;
      qkv_b.name = pfx + "attn_qkv.bias";
      qkv_b.dims = {(uint64_t)p.q_dim + 2ULL * p.kv_dim};
      qkv_b.type = 0;
      qkv_b.offset = 2000ULL + l * 65536ULL;
      qkv_b.nbytes = qkv_b.dims[0] * 4ULL;
      tm[qkv_b.name] = qkv_b;

      DenseTensorDesc fup;
      fup.name = pfx + "ffn_up.weight";
      fup.dims = {p.n_embd, 2ULL * p.n_ff};
      fup.type = 12;
      fup.offset = 20000000ULL + l * 50000000ULL;
      fup.nbytes = fup.dims[1] * rb_q4k;
      tm[fup.name] = fup;
    }

    DenseConfig::split_fused_qkv_and_ffn_tmeta(p, tm);

    const auto& tq0 = tm.at("blk.0.attn_q.weight");
    const auto& tk0 = tm.at("blk.0.attn_k.weight");
    const auto& tv0 = tm.at("blk.0.attn_v.weight");
    assert(tq0.dims[0] == 3072 && tq0.dims[1] == 3072 && tq0.offset == 100000ULL && tq0.nbytes == 3072ULL * rb_q4k);
    assert(tk0.dims[0] == 3072 && tk0.dims[1] == 768  && tk0.offset == 100000ULL + 3072ULL * rb_q4k && tk0.nbytes == 768ULL * rb_q4k);
    assert(tv0.dims[0] == 3072 && tv0.dims[1] == 768  && tv0.offset == 100000ULL + 3840ULL * rb_q4k && tv0.nbytes == 768ULL * rb_q4k);

    const auto& bq0 = tm.at("blk.0.attn_q.bias");
    const auto& bk0 = tm.at("blk.0.attn_k.bias");
    const auto& bv0 = tm.at("blk.0.attn_v.bias");
    assert(bq0.dims[0] == 3072 && bq0.offset == 2000ULL);
    assert(bk0.dims[0] == 768  && bk0.offset == 2000ULL + 3072ULL * 4ULL);
    assert(bv0.dims[0] == 768  && bv0.offset == 2000ULL + 3840ULL * 4ULL);

    const auto& tg1 = tm.at("blk.1.ffn_gate.weight");
    const auto& tu1 = tm.at("blk.1.ffn_up.weight");
    assert(tg1.dims[0] == 3072 && tg1.dims[1] == 8192 && tg1.offset == 70000000ULL && tg1.nbytes == 8192ULL * rb_q4k);
    assert(tu1.dims[0] == 3072 && tu1.dims[1] == 8192 && tu1.offset == 70000000ULL + 8192ULL * rb_q4k && tu1.nbytes == 8192ULL * rb_q4k);

    // 2. LongRoPE per-dimension factor scaling
    std::vector<float> fac(48, 1.0f);
    fac[0] = 2.0f;
    fac[47] = 8.0f;
    std::vector<float> cs;
    DenseConfig::compute_rope_cos_sin(cs, 6, 96, 10000.0f, 1.0f, "longrope", 4096, fac.data());
    assert(cs.size() == 6ULL * 48ULL * 2ULL);
    double ang0 = 4.0 * (1.0 / 2.0);
    assert(std::abs((double)cs[(4ULL * 48 + 0) * 2 + 0] - std::cos(ang0)) < 1e-5);
    assert(std::abs((double)cs[(4ULL * 48 + 0) * 2 + 1] - std::sin(ang0)) < 1e-5);
    double ang47 = 4.0 * (std::pow(10000.0, -94.0 / 96.0) / 8.0);
    assert(std::abs((double)cs[(4ULL * 48 + 47) * 2 + 0] - std::cos(ang47)) < 1e-5);
    assert(std::abs((double)cs[(4ULL * 48 + 47) * 2 + 1] - std::sin(ang47)) < 1e-5);
  }

  // 3. OLMo-2 config flags (Normal RoPE + Post-Norm-only arch flag)
  {
    DenseConfig o;
    o.arch = "olmo2";
    o.n_embd = 4096;
    o.head_dim = 128;
    assert(o.is_olmo2());
    assert(!o.use_rope_neox());
    assert(o.layer_rope_mode(0) == 0);
    assert(!o.is_geglu());
  }

  std::printf("[PASS] test_phi3_olmo2_split_and_config\n");
}

static void test_gemma4_core_config_and_prope() {
  using strata::dt::DenseConfig;

  assert(strata::dt::is_dense_arch("gemma4"));
  DenseConfig g;
  g.arch = "gemma4";
  g.n_layer = 12;
  g.n_embd = 4096;
  g.n_ff = 16384;
  g.n_head = 16;
  g.n_head_kv = 8;
  g.head_dim = 512;
  g.head_dim_swa = 256;
  g.swa_window = 512;
  g.shared_kv_layers = 4; // layers 8,9,10,11 share KV from non-shared layers 0..7
  g.rope_freq_base = 1000000.0f;
  g.rope_freq_base_swa = 10000.0f;
  g.rope_dim_count = 128; // p=0.25 proportional partial RoPE on Global (512)
  g.rope_dim_count_swa = 256;
  // Pattern: 5 SWA + 1 Global repeating (layers 5 and 11 are Global)
  g.n_head_kv_per_layer = {8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2};
  g.q_dim = g.n_head * g.head_dim;
  g.kv_dim = g.n_head_kv * g.head_dim;

  // 1. Core flags & attn_scale == 1.0f
  assert(g.is_gemma4());
  assert(g.is_gemma());
  assert(g.is_geglu());
  assert(g.use_rope_neox());
  assert(g.use_v_norm());
  assert(std::abs(g.attn_scale() - 1.0f) < 1e-6f);
  assert(std::abs(g.embed_scale() - 64.0f) < 1e-5f);

  // 2. Dual head_dim + per-layer n_head_kv + SWA/Global cadence
  assert(!g.layer_is_global(0));
  assert(g.layer_is_global(5));
  assert(!g.layer_is_global(10));
  assert(g.layer_is_global(11));
  assert(g.layer_head_dim(0) == 256 && g.layer_n_head_kv(0) == 8);
  assert(g.layer_head_dim(5) == 512 && g.layer_n_head_kv(5) == 2);
  assert(g.layer_q_dim(0) == 16 * 256 && g.layer_kv_dim(0) == 8 * 256);
  assert(g.layer_q_dim(5) == 16 * 512 && g.layer_kv_dim(5) == 2 * 512);
  assert(g.max_head_dim() == 512);
  assert(g.max_q_dim() == 16 * 512);
  assert(g.layer_swa_window(0) == 512 && g.layer_swa_window(5) == 0);

  // 3. Shared KV donor resolution (layers 8..10 SWA -> donor 7; layer 11 Global -> donor 5)
  assert(g.layer_kv_donor(0) == -1);
  assert(g.layer_kv_donor(7) == -1);
  assert(g.layer_kv_donor(8) == 7);
  assert(g.layer_kv_donor(10) == 7);
  assert(g.layer_kv_donor(11) == 5);

  // 4. Proportional Partial RoPE (p-RoPE): rotated i < 64 use base^(-2i/512); i >= 64 are identity (1,0)
  std::vector<float> cs;
  DenseConfig::compute_rope_cos_sin(cs, 8, 512, 1000000.0f, 1.0f, "", 0, nullptr, 128);
  assert(cs.size() == 8ULL * 256ULL * 2ULL);
  double freq10 = std::pow(1000000.0, -2.0 * 10.0 / 512.0);
  double ang10 = 5.0 * freq10;
  assert(std::abs((double)cs[(5ULL * 256 + 10) * 2 + 0] - std::cos(ang10)) < 1e-5);
  assert(std::abs((double)cs[(5ULL * 256 + 10) * 2 + 1] - std::sin(ang10)) < 1e-5);
  // Unrotated half (i=64 and i=255) must be exact identity
  assert(std::abs(cs[(5ULL * 256 + 64) * 2 + 0] - 1.0f) < 1e-6f);
  assert(std::abs(cs[(5ULL * 256 + 64) * 2 + 1] - 0.0f) < 1e-6f);
  assert(std::abs(cs[(5ULL * 256 + 255) * 2 + 0] - 1.0f) < 1e-6f);
  assert(std::abs(cs[(5ULL * 256 + 255) * 2 + 1] - 0.0f) < 1e-6f);

  std::printf("[PASS] test_gemma4_core_config_and_prope\n");
}

static void test_gemma4_ple_math_and_config() {
  using strata::dt::DenseConfig;

  // Verify exact PLE input preparation math:
  // out[i] = (tok_ple[i] + RMSNorm(proj[i] / sqrt(n_embd), eps) * norm_w[i]) / sqrt(2)
  constexpr uint32_t kPleDim = 32;
  constexpr uint32_t kEmbd = 256; // sqrt(256) = 16.0
  float proj[kPleDim];
  float tok[kPleDim];
  float nw[kPleDim];
  float out[kPleDim];
  for (uint32_t i = 0; i < kPleDim; ++i) {
    proj[i] = 16.0f * (i % 2 == 0 ? 1.0f : -1.0f); // after /16 -> +/-1.0, mean(v^2)=1.0
    tok[i] = 2.0f;
    nw[i] = 1.5f;
  }
  DenseConfig::compute_ple_prep_ref(proj, tok, nw, kPleDim, kEmbd, 1e-6f, out);
  // For even i: v=+1.0, inv_rms ~= 1.0, pn = +1.5, out = (2.0 + 1.5) / sqrt(2)
  // For odd i:  v=-1.0, inv_rms ~= 1.0, pn = -1.5, out = (2.0 - 1.5) / sqrt(2)
  double exp_even = (2.0 + 1.5 / std::sqrt(1.0 + 1e-6)) / std::sqrt(2.0);
  double exp_odd  = (2.0 - 1.5 / std::sqrt(1.0 + 1e-6)) / std::sqrt(2.0);
  assert(std::abs((double)out[0] - exp_even) < 1e-5);
  assert(std::abs((double)out[1] - exp_odd) < 1e-5);
  assert(std::abs((double)out[30] - exp_even) < 1e-5);
  assert(std::abs((double)out[31] - exp_odd) < 1e-5);

  std::printf("[PASS] test_gemma4_ple_math_and_config\n");
}

static void test_dflash_zero_vram_steal_planner() {
  using strata::dflash::DFlashVramMode;
  using strata::dflash::parse_dflash_vram_mode;
  using strata::dflash::compute_dflash_spare_vram;
  using strata::dflash::plan_dflash_placement;

  DFlashVramMode m = DFlashVramMode::RESERVE;
  assert(parse_dflash_vram_mode("zero_steal", m) && m == DFlashVramMode::ZERO_STEAL);
  assert(parse_dflash_vram_mode("ZERO-STEAL", m) && m == DFlashVramMode::ZERO_STEAL);
  assert(parse_dflash_vram_mode("auto", m) && m == DFlashVramMode::ZERO_STEAL);
  assert(parse_dflash_vram_mode("GTT", m) && m == DFlashVramMode::GTT);
  assert(parse_dflash_vram_mode("reserve", m) && m == DFlashVramMode::RESERVE);
  assert(!parse_dflash_vram_mode("invalid_mode", m));

  constexpr uint64_t kMiB = 1024ULL * 1024ULL;
  constexpr uint64_t kGiB = 1024ULL * kMiB;

  // Target consumes 100% (or more) of budget -> zero VRAM steal
  assert(compute_dflash_spare_vram(14ULL * kGiB, 14ULL * kGiB, DFlashVramMode::ZERO_STEAL) == 0ULL);
  assert(compute_dflash_spare_vram(14ULL * kGiB, 15ULL * kGiB, DFlashVramMode::ZERO_STEAL) == 0ULL);
  // Target leaves 2 GiB spare -> drafter capped at exactly 2 GiB
  assert(compute_dflash_spare_vram(14ULL * kGiB, 12ULL * kGiB, DFlashVramMode::ZERO_STEAL) == 2ULL * kGiB);
  // Forced GTT mode -> always 0 VRAM
  assert(compute_dflash_spare_vram(14ULL * kGiB, 4ULL * kGiB, DFlashVramMode::GTT) == 0ULL);
  // Legacy reserve mode -> unbounded cap (target already subtracted reserve)
  assert(compute_dflash_spare_vram(12ULL * kGiB, 12ULL * kGiB, DFlashVramMode::RESERVE) == UINT64_MAX);

  const uint64_t scratch = 96ULL * kMiB;
  const uint64_t kv = 40ULL * kMiB;
  const std::vector<uint64_t> weights = {100ULL * kMiB, 100ULL * kMiB, 64ULL * kMiB};

  // Case A: 0 spare VRAM (full-VRAM 27B-32B target) -> 100% GTT, 0 bytes VRAM stolen
  auto p0 = plan_dflash_placement(scratch, kv, weights, 0ULL);
  assert(!p0.scratch_in_vram && !p0.kv_in_vram);
  assert(p0.weight_in_vram.size() == 3 && p0.weight_in_vram[0] == 0 && p0.weight_in_vram[1] == 0 && p0.weight_in_vram[2] == 0);
  assert(p0.planned_vram_bytes == 0ULL);
  assert(p0.planned_gtt_bytes == scratch + kv + 264ULL * kMiB);

  // Case B: 150 MiB spare -> scratch (96) + KV (40) fit in VRAM; weights spill to GTT
  auto p1 = plan_dflash_placement(scratch, kv, weights, 150ULL * kMiB);
  assert(p1.scratch_in_vram && p1.kv_in_vram);
  assert(p1.weight_in_vram[0] == 0 && p1.weight_in_vram[1] == 0 && p1.weight_in_vram[2] == 0);
  assert(p1.planned_vram_bytes == 136ULL * kMiB);
  assert(p1.planned_vram_bytes <= 150ULL * kMiB);

  // Case C: 250 MiB spare -> scratch + KV + weight[0] in VRAM; weight[1] spills; weight[2] spills (236+64 > 250)
  auto p2 = plan_dflash_placement(scratch, kv, weights, 250ULL * kMiB);
  assert(p2.scratch_in_vram && p2.kv_in_vram);
  assert(p2.weight_in_vram[0] == 1 && p2.weight_in_vram[1] == 0 && p2.weight_in_vram[2] == 0);
  assert(p2.planned_vram_bytes == 236ULL * kMiB);
  assert(p2.planned_vram_bytes <= 250ULL * kMiB);

  // Case D: 310 MiB spare -> scratch + KV + weight[0] (236) + weight[2] (64) = 300 MiB in VRAM, weight[1] (100) spills
  auto p3 = plan_dflash_placement(scratch, kv, weights, 310ULL * kMiB);
  assert(p3.scratch_in_vram && p3.kv_in_vram);
  assert(p3.weight_in_vram[0] == 1 && p3.weight_in_vram[1] == 0 && p3.weight_in_vram[2] == 1);
  assert(p3.planned_vram_bytes == 300ULL * kMiB);
  assert(p3.planned_gtt_bytes == 100ULL * kMiB);

  // Case E: Ample spare (1 GiB) & unbounded (UINT64_MAX) -> 100% VRAM, 0 GTT
  const uint64_t ample_caps[2] = {1ULL * kGiB, UINT64_MAX};
  for (uint64_t cap : ample_caps) {
    auto pa = plan_dflash_placement(scratch, kv, weights, cap);
    assert(pa.scratch_in_vram && pa.kv_in_vram);
    assert(pa.weight_in_vram[0] == 1 && pa.weight_in_vram[1] == 1 && pa.weight_in_vram[2] == 1);
    assert(pa.planned_vram_bytes == scratch + kv + 264ULL * kMiB);
    assert(pa.planned_gtt_bytes == 0ULL);
  }

  std::printf("[PASS] test_dflash_zero_vram_steal_planner\n");
}

// 21. v0.3.0 Phase 4a: Qwen3-MoE config & router top-k reference math
static void test_qwen3moe_config_and_router_topk() {
  assert(strata::dt::is_dense_arch("qwen3moe"));

  strata::dt::DenseConfig cfg;
  cfg.arch = "qwen3moe";
  cfg.n_layer = 48;
  cfg.n_embd = 2048;
  cfg.n_ff = 6144;
  cfg.n_expert = 128;
  cfg.n_expert_used = 8;
  cfg.n_ff_exp = 768;
  cfg.norm_top_k_prob = true;
  assert(cfg.is_qwen3moe());
  assert(cfg.is_moe());
  assert(cfg.use_rope_neox());
  assert(cfg.layer_rope_mode(0) == 1);
  assert(cfg.eff_moe_ff() == 768);

  // Router top-k reference test (dim=4, n_exp=6, k_used=2)
  const float x[4] = {1.0f, -0.5f, 0.25f, 2.0f};
  // Expert logits: e0=1.0, e1=2.0, e2=-1.0, e3=2.0 (tie with e1 -> lower idx e1 first), e4=0.0, e5=3.0
  const float w[6 * 4] = {
      1.0f, 0.0f, 0.0f, 0.0f,   // e0: 1.0
      0.0f, 0.0f, 0.0f, 1.0f,   // e1: 2.0
     -1.0f, 0.0f, 0.0f, 0.0f,   // e2: -1.0
      0.0f, 0.0f, 0.0f, 1.0f,   // e3: 2.0
      0.0f, 0.0f, 0.0f, 0.0f,   // e4: 0.0
      1.0f, 0.0f, 0.0f, 1.0f    // e5: 3.0
  };
  std::vector<int32_t> ids;
  std::vector<float> wts;
  strata::dt::DenseConfig::compute_moe_router_topk_ref(x, w, 4, 6, 2, true, ids, wts);
  assert(ids.size() == 2 && wts.size() == 2);
  assert(ids[0] == 5 && ids[1] == 1); // e5 (3.0) then e1 (2.0, beats e3 by lower index)
  float sum_norm = wts[0] + wts[1];
  assert(std::fabs(sum_norm - 1.0f) < 1e-5f);
  // Ratio should equal exp(3.0) / exp(2.0) = e
  assert(std::fabs((wts[0] / wts[1]) - std::exp(1.0f)) < 1e-5f);

  std::vector<int32_t> ids_raw;
  std::vector<float> wts_raw;
  strata::dt::DenseConfig::compute_moe_router_topk_ref(x, w, 4, 6, 2, false, ids_raw, wts_raw);
  assert(ids_raw[0] == 5 && ids_raw[1] == 1);
  assert(wts_raw[0] + wts_raw[1] < 0.99f && wts_raw[0] > wts_raw[1]);

  std::printf("[PASS] test_qwen3moe_config_and_router_topk\n");
}

static void test_gpt_oss_config_router_and_swiglu_oai() {
  assert(strata::dt::is_dense_arch("gpt-oss"));
  strata::dt::DenseConfig cfg;
  cfg.arch = "gpt-oss";
  cfg.n_layer = 4;
  cfg.n_embd = 256;
  cfg.n_head = 4;
  cfg.n_head_kv = 2;
  cfg.head_dim = 64;
  cfg.swa_window = 128;
  cfg.n_expert = 8;
  cfg.n_expert_used = 2;
  cfg.n_ff_exp = 128;
  assert(cfg.is_gpt_oss());
  assert(cfg.is_moe());
  assert(cfg.use_rope_neox());
  assert(cfg.layer_rope_mode(0) == 1);
  assert(cfg.softmax_after_topk());
  assert(cfg.use_swiglu_oai());
  // Alternating SWA: even layers SWA (window=128), odd layers global (window=0)
  assert(!cfg.layer_is_global(0) && cfg.layer_swa_window(0) == 128);
  assert(cfg.layer_is_global(1) && cfg.layer_swa_window(1) == 0);
  assert(!cfg.layer_is_global(2) && cfg.layer_swa_window(2) == 128);
  assert(cfg.layer_is_global(3) && cfg.layer_swa_window(3) == 0);

  // Router with bias + softmax-after-top-k (dim=4, n_exp=4, k_used=2)
  const float x[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  const float w[4 * 4] = {
      0.5f, 0.0f, 0.0f, 0.0f,  // e0 dot=0.5
      1.0f, 0.0f, 0.0f, 0.0f,  // e1 dot=1.0
     -0.5f, 0.0f, 0.0f, 0.0f,  // e2 dot=-0.5
      0.0f, 0.0f, 0.0f, 0.0f   // e3 dot=0.0
  };
  // Bias shifts e3 to 2.5 (rank 0) and e0 to 1.5 (rank 1)
  const float b[4] = {1.0f, 0.0f, 0.0f, 2.5f};
  std::vector<int32_t> ids;
  std::vector<float> wts;
  strata::dt::DenseConfig::compute_moe_router_topk_bias_ref(x, w, b, 4, 4, 2, true, true, ids, wts);
  assert(ids.size() == 2 && wts.size() == 2);
  assert(ids[0] == 3 && ids[1] == 0);
  float wsum = wts[0] + wts[1];
  assert(std::fabs(wsum - 1.0f) < 1e-5f);
  // Softmax over top-k logits (2.5, 1.5) -> w0/w1 = exp(1.0)
  assert(std::fabs((wts[0] / wts[1]) - std::exp(1.0f)) < 1e-5f);

  // swiglu_oai reference math & clamping check
  float y_mid = strata::dt::DenseConfig::swiglu_oai_ref(1.0f, 0.5f);
  float exp_mid = (1.0f / (1.0f + std::exp(-1.702f))) * 1.5f;
  assert(std::fabs(y_mid - exp_mid) < 1e-5f);
  // Clamp g > 7.0 -> 7.0, u > 7.0 -> 7.0 (u+1 = 8.0), u < -7.0 -> -7.0 (u+1 = -6.0)
  float y_hi = strata::dt::DenseConfig::swiglu_oai_ref(12.0f, 15.0f);
  float exp_hi = 7.0f * (1.0f / (1.0f + std::exp(-1.702f * 7.0f))) * 8.0f;
  assert(std::fabs(y_hi - exp_hi) < 1e-4f);
  float y_lo = strata::dt::DenseConfig::swiglu_oai_ref(2.0f, -20.0f);
  float exp_lo = 2.0f * (1.0f / (1.0f + std::exp(-1.702f * 2.0f))) * (-6.0f);
  assert(std::fabs(y_lo - exp_lo) < 1e-4f);

  std::printf("[PASS] test_gpt_oss_config_router_and_swiglu_oai\n");
}

static void test_vision_mmproj_config_and_patchify() {
  strata::vision::VisionConfig vc;
  vc.image_size = 32;
  vc.patch_size = 16;
  vc.n_embd = 64;
  vc.n_ff = 128;
  vc.n_layer = 2;
  vc.n_head = 4;
  vc.head_dim = 16;
  vc.proj_dim = 128;
  vc.has_class_embd = true;
  vc.image_mean = {0.5f, 0.5f, 0.5f};
  vc.image_std  = {0.5f, 0.5f, 0.5f};

  assert(vc.grid_size() == 2);
  assert(vc.num_patches() == 4);
  assert(vc.num_tokens() == 5);
  assert(vc.patch_dim() == 3 * 16 * 16);

  // Build in-memory 4x4 P6 PPM with known RGB pattern and verify parse + bilinear resize + patchify
  std::string hdr = "P6\n4 4\n255\n";
  std::vector<uint8_t> ppm(hdr.begin(), hdr.end());
  for (int y = 0; y < 4; ++y) {
    for (int x = 0; x < 4; ++x) {
      ppm.push_back(255);  // R -> (1.0 - 0.5)/0.5 = +1.0
      ppm.push_back(0);    // G -> (0.0 - 0.5)/0.5 = -1.0
      ppm.push_back(128);  // B -> (~0.502 - 0.5)/0.5 = ~+0.00392
    }
  }
  strata::vision::ImageRGB img;
  std::string err;
  assert(strata::vision::parse_ppm_p6_bytes(ppm.data(), ppm.size(), img, err));
  assert(img.width == 4 && img.height == 4 && img.rgb.size() == 48);

  std::vector<float> patches;
  strata::vision::patchify_rgb_f32(img, vc, patches);
  assert(patches.size() == static_cast<size_t>(vc.num_patches()) * vc.patch_dim());
  // Check patch 0 channel planes [c, dy, dx]
  const size_t plane = 16 * 16;
  assert(std::fabs(patches[0] - 1.0f) < 1e-4f);              // R
  assert(std::fabs(patches[plane] - (-1.0f)) < 1e-4f);       // G
  assert(std::fabs(patches[2 * plane] - ((128.0f / 255.0f - 0.5f) / 0.5f)) < 1e-3f);  // B

  // LayerNorm & GELU-tanh reference checks
  float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  float w[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float y[4] = {};
  strata::vision::layernorm_ref(x, w, b, y, 4, 1e-5f);
  assert(std::fabs(y[0] + y[3]) < 1e-5f);
  assert(std::fabs(y[1] + y[2]) < 1e-5f);
  assert(y[3] > 1.3f && y[3] < 1.4f);

  float g0 = strata::vision::gelu_tanh_ref(0.0f);
  float g1 = strata::vision::gelu_tanh_ref(1.0f);
  assert(std::fabs(g0) < 1e-6f);
  assert(std::fabs(g1 - 0.841192f) < 1e-4f);

  std::printf("[PASS] test_vision_mmproj_config_and_patchify\n");
}

static void test_vision_quick_gelu_and_spatial_merge() {
  strata::vision::VisionConfig vc;
  vc.image_size = 32;
  vc.patch_size = 8;
  vc.n_embd = 64;
  vc.has_class_embd = true;
  vc.use_gelu = false;
  vc.spatial_merge_size = 2;
  assert(vc.grid_size() == 4);
  assert(vc.num_patches() == 16);
  assert(vc.num_tokens() == 17);
  assert(vc.merged_tokens() == 4);
  assert(vc.proj_in_dim() == 256);

  assert(std::fabs(strata::vision::quick_gelu_ref(0.0f)) < 1e-6f);
  float q1 = strata::vision::quick_gelu_ref(1.0f);
  assert(std::fabs(q1 - (1.0f / (1.0f + std::exp(-1.702f)))) < 1e-5f);
  float qn = strata::vision::quick_gelu_ref(-2.0f);
  assert(std::fabs(qn - (-2.0f / (1.0f + std::exp(3.404f)))) < 1e-5f);

  std::vector<float> in(17 * 2, 0.0f);
  in[0] = -99.0f; in[1] = -99.0f;
  for (uint32_t y = 0; y < 4; ++y) {
    for (uint32_t x = 0; x < 4; ++x) {
      size_t tok = 1 + y * 4 + x;
      in[tok * 2 + 0] = static_cast<float>(y * 10 + x);
      in[tok * 2 + 1] = static_cast<float>(100 + y * 10 + x);
    }
  }
  std::vector<float> out(4 * 8, 0.0f);
  strata::vision::spatial_merge_2x2_ref(in.data(), out.data(), 4, 2, 1);
  assert(out[0] == 0.0f && out[1] == 100.0f);
  assert(out[2] == 1.0f && out[3] == 101.0f);
  assert(out[4] == 10.0f && out[5] == 110.0f);
  assert(out[6] == 11.0f && out[7] == 111.0f);
  assert(out[3 * 8 + 0] == 22.0f && out[3 * 8 + 6] == 33.0f && out[3 * 8 + 7] == 133.0f);

  std::printf("[PASS] test_vision_quick_gelu_and_spatial_merge\n");
}

static void test_vision_rmsnorm_and_swiglu() {
  strata::vision::VisionConfig vc;
  vc.image_size = 32;
  vc.patch_size = 8;
  vc.n_embd = 64;
  vc.n_ff = 128;
  vc.use_rmsnorm = true;
  vc.use_swiglu = true;
  vc.spatial_merge_size = 2;
  assert(vc.use_rmsnorm && vc.use_swiglu);
  assert(vc.merged_tokens() == 4 && vc.proj_in_dim() == 256);

  // RMSNorm check: x = [3, 4], rms = sqrt((9+16)/2) = sqrt(12.5)
  float x[2] = {3.0f, 4.0f};
  float w[2] = {2.0f, 0.5f};
  float y[2] = {};
  strata::vision::rmsnorm_ref(x, w, y, 2, 1e-6f);
  double inv = 1.0 / std::sqrt(12.5 + 1e-6);
  assert(std::fabs(y[0] - static_cast<float>(3.0 * inv * 2.0)) < 1e-5f);
  assert(std::fabs(y[1] - static_cast<float>(4.0 * inv * 0.5)) < 1e-5f);

  // SwiGLU check: gate=0 -> 0, gate=2, up=3 -> (2/(1+exp(-2))) * 3
  assert(std::fabs(strata::vision::swiglu_ref(0.0f, 5.0f)) < 1e-6f);
  float s2 = strata::vision::swiglu_ref(2.0f, 3.0f);
  float exp_s2 = (2.0f / (1.0f + std::exp(-2.0f))) * 3.0f;
  assert(std::fabs(s2 - exp_s2) < 1e-5f);
  float sn = strata::vision::swiglu_ref(-1.5f, 2.0f);
  float exp_sn = (-1.5f / (1.0f + std::exp(1.5f))) * 2.0f;
  assert(std::fabs(sn - exp_sn) < 1e-5f);

  std::printf("[PASS] test_vision_rmsnorm_and_swiglu\n");
}

static void test_vision_2d_rope_and_base64_image() {
  strata::vision::VisionConfig vc;
  vc.image_size = 32;
  vc.patch_size = 8;
  vc.n_embd = 64;
  vc.n_head = 4;
  vc.head_dim = 16;
  vc.has_class_embd = true;
  vc.use_2d_rope = true;
  vc.rope_theta = 10000.0f;

  std::vector<float> rcos, rsin;
  strata::vision::build_rope_2d_tables(vc, rcos, rsin);
  assert(rcos.size() == static_cast<size_t>(vc.num_tokens()) * 8u);
  // Token 0 (CLS) and Token 1 (py=0, px=0) must be identity (cos=1, sin=0)
  for (size_t k = 0; k < 8; ++k) {
    assert(std::fabs(rcos[k] - 1.0f) < 1e-6f && std::fabs(rsin[k]) < 1e-6f);
    assert(std::fabs(rcos[8 + k] - 1.0f) < 1e-6f && std::fabs(rsin[8 + k]) < 1e-6f);
  }
  // Token 1 + 1*4 + 2 = 7 has py=1, px=2 -> row angle k=0 is 1.0, col angle k=0 (slot 4) is 2.0
  assert(std::fabs(rcos[7 * 8 + 0] - std::cos(1.0f)) < 1e-5f);
  assert(std::fabs(rsin[7 * 8 + 0] - std::sin(1.0f)) < 1e-5f);
  assert(std::fabs(rcos[7 * 8 + 4] - std::cos(2.0f)) < 1e-5f);
  assert(std::fabs(rsin[7 * 8 + 4] - std::sin(2.0f)) < 1e-5f);

  // Verify apply_rope_2d_ref preserves L2 norm per head
  std::vector<float> x(static_cast<size_t>(vc.num_tokens()) * vc.n_embd, 0.0f);
  for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.25f;
  double norm_before = 0.0;
  for (float v : x) norm_before += static_cast<double>(v) * v;
  strata::vision::apply_rope_2d_ref(x.data(), rcos.data(), rsin.data(), vc.num_tokens(), vc.n_head, vc.head_dim);
  double norm_after = 0.0;
  for (float v : x) norm_after += static_cast<double>(v) * v;
  assert(std::fabs(norm_before - norm_after) < 1e-3);

  // Verify base64 data URI loader with a 2x2 P6 PPM ("P6\n2 2\n255\n" + 12 bytes = 23 bytes)
  // Base64 of "P6\n2 2\n255\n" + RGB(255,0,0, 0,255,0, 0,0,255, 128,128,128):
  const std::string raw_ppm = std::string("P6\n2 2\n255\n") +
      std::string({char(255), char(0), char(0), char(0), char(255), char(0),
                   char(0), char(0), char(255), char(128), char(128), char(128)});
  static const char b64t[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string b64;
  for (size_t i = 0; i < raw_ppm.size(); i += 3) {
    uint32_t v = (static_cast<uint8_t>(raw_ppm[i]) << 16) |
                 ((i + 1 < raw_ppm.size() ? static_cast<uint8_t>(raw_ppm[i + 1]) : 0u) << 8) |
                 (i + 2 < raw_ppm.size() ? static_cast<uint8_t>(raw_ppm[i + 2]) : 0u);
    b64.push_back(b64t[(v >> 18) & 63]);
    b64.push_back(b64t[(v >> 12) & 63]);
    b64.push_back(i + 1 < raw_ppm.size() ? b64t[(v >> 6) & 63] : '=');
    b64.push_back(i + 2 < raw_ppm.size() ? b64t[v & 63] : '=');
  }
  strata::vision::ImageRGB img;
  std::string err;
  assert(strata::vision::load_image_file("data:image/x-portable-pixmap;base64," + b64, img, err));
  assert(img.width == 2 && img.height == 2 && img.rgb.size() == 12);
  assert(img.rgb[0] == 255 && img.rgb[4] == 255 && img.rgb[8] == 255 && img.rgb[9] == 128);

  std::printf("[PASS] test_vision_2d_rope_and_base64_image\n");
}

static void test_vision_embed_cache_and_multi_image() {
  strata::vision::VisionEmbedCache cache(2);
  std::vector<float> e1 = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> e2 = {5.0f, 6.0f, 7.0f, 8.0f};
  std::vector<float> e3 = {9.0f, 10.0f, 11.0f, 12.0f};
  uint64_t k1 = strata::vision::VisionEmbedCache::make_key("mm.gguf", "data:image/bmp;base64,AAA");
  uint64_t k2 = strata::vision::VisionEmbedCache::make_key("mm.gguf", "data:image/bmp;base64,BBB");
  uint64_t k3 = strata::vision::VisionEmbedCache::make_key("mm.gguf", "data:image/bmp;base64,CCC");
  assert(k1 != k2 && k2 != k3);

  cache.put(k1, e1, 2, 2);
  cache.put(k2, e2, 2, 2);
  // Touch k1 so k2 becomes LRU
  std::vector<float> out;
  uint32_t nt = 0, ld = 0;
  assert(cache.get(k1, out, nt, ld) && nt == 2 && ld == 2 && out == e1);
  // Insert k3 -> evicts k2, keeps k1 and k3
  cache.put(k3, e3, 2, 2);
  assert(!cache.get(k2, out, nt, ld));
  assert(cache.get(k1, out, nt, ld) && out == e1);
  assert(cache.get(k3, out, nt, ld) && out == e3);

  // JSON "images" array parsing (including data URI with comma)
  std::vector<std::string> imgs;
  std::string line = "{\"prompt\":\"compare\",\"images\":[\"img0.ppm\",\"data:image/bmp;base64,Qk0=\"]}";
  assert(strata::vision::parse_json_str_array(line, "images", imgs));
  assert(imgs.size() == 2 && imgs[0] == "img0.ppm" && imgs[1] == "data:image/bmp;base64,Qk0=");

  std::printf("[PASS] test_vision_embed_cache_and_multi_image\n");
}

static void test_vision_marker_interleave() {
  std::vector<std::string> segs;
  assert(strata::vision::split_prompt_image_markers("no image here", segs) == 0);
  assert(segs.size() == 1 && segs[0] == "no image here");

  assert(strata::vision::split_prompt_image_markers("A <image> B <|image_pad|> C <start_of_image>", segs) == 3);
  assert(segs.size() == 4 && segs[0] == "A " && segs[1] == " B " && segs[2] == " C " && segs[3].empty());

  // Interleave 3 text segments (1 tok each, dim=2) with 2 images (2 toks & 1 tok)
  std::vector<std::vector<float>> tsegs = {{1.0f, 1.0f}, {2.0f, 2.0f}, {3.0f, 3.0f}};
  std::vector<float> vis = {10.0f, 11.0f, 12.0f, 13.0f, 20.0f, 21.0f};
  std::vector<uint32_t> per_img = {2u, 1u};
  std::vector<float> comb;
  size_t ntok = strata::vision::interleave_multimodal_embeddings(tsegs, vis, per_img, 2, comb);
  assert(ntok == 6 && comb.size() == 12);
  // Expected order: seg0(1,1), img0(10,11,12,13), seg1(2,2), img1(20,21), seg2(3,3)
  assert(comb[0] == 1.0f && comb[2] == 10.0f && comb[4] == 12.0f && comb[6] == 2.0f && comb[8] == 20.0f && comb[10] == 3.0f);

  std::printf("[PASS] test_vision_marker_interleave\n");
}

static void test_vision_png_decoder() {
  // 2x2 RGBA PNG (row0=None, row1=Sub, zlib level=9)
  // Pixels: (12,34,56), (200,150,100), (77,88,99), (255,0,128)
  static const uint8_t kPng2x2[] = { 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x06, 0x00, 0x00, 0x00, 0x72, 0xb6, 0x0d, 0x24, 0x00, 0x00, 0x00, 0x1b, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0xe0, 0x51, 0xb2, 0xf8, 0x7f, 0x62, 0x5a, 0xca, 0x7f, 0x46, 0xdf, 0x88, 0xe4, 0xff, 0x9b, 0x56, 0xc8, 0x32, 0x00, 0x00, 0x44, 0xca, 0x07, 0xa6, 0x6f, 0x19, 0xf8, 0xe5, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82 };
  strata::vision::ImageRGB img;
  std::string err;
  assert(strata::vision::parse_png_bytes(kPng2x2, sizeof(kPng2x2), img, err));
  assert(img.width == 2 && img.height == 2 && img.rgb.size() == 12);
  assert(img.rgb[0] == 12 && img.rgb[1] == 34 && img.rgb[2] == 56);
  assert(img.rgb[3] == 200 && img.rgb[4] == 150 && img.rgb[5] == 100);
  assert(img.rgb[6] == 77 && img.rgb[7] == 88 && img.rgb[8] == 99);
  assert(img.rgb[9] == 255 && img.rgb[10] == 0 && img.rgb[11] == 128);

  // Also test data:image/png;base64,... end-to-end via load_image_file
  const std::string uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAG0lEQVR42mPgUbL4f2Jayn9G34jk/5tWyDIAAETKB6ZvGfjlAAAAAElFTkSuQmCC";
  strata::vision::ImageRGB img2;
  assert(strata::vision::load_image_file(uri, img2, err));
  assert(img2.width == 2 && img2.height == 2 && img2.rgb == img.rgb);

  // Invalid PNG magic must fail cleanly
  static const uint8_t kBad[] = { 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07 };
  strata::vision::ImageRGB bad_img;
  assert(!strata::vision::parse_png_bytes(kBad, sizeof(kBad), bad_img, err));

  std::printf("[PASS] test_vision_png_decoder\n");
}

static void test_vision_jpeg_decoder_and_smart_resize() {
  // 8x8 Baseline JPEG (4:4:4, left half ~(220,40,60), right half ~(30,180,210))
  static const uint8_t kJpg8x8[] = { 0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x04, 0x03, 0x03, 0x03, 0x03, 0x03, 0x02, 0x02, 0x03, 0x04, 0x03, 0x03, 0x04, 0x04, 0x04, 0x04, 0x04, 0x02, 0x03, 0x05, 0x05, 0x04, 0x04, 0x05, 0x04, 0x04, 0x04, 0x04, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x02, 0x04, 0x03, 0x02, 0x03, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03, 0x01, 0x11, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xc4, 0x00, 0x1f, 0x01, 0x00, 0x03, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x11, 0x00, 0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0xf2, 0xbf, 0xd9, 0x8f, 0xfe, 0x67, 0x7f, 0xfb, 0x86, 0xff, 0x00, 0xee, 0x42, 0xbf, 0x50, 0xfa, 0x12, 0xff, 0x00, 0xcd, 0x4d, 0xff, 0x00, 0x72, 0x5f, 0xfb, 0xb6, 0x7d, 0x67, 0xfa, 0x4a, 0xdf, 0xf3, 0x65, 0xbf, 0xee, 0xe3, 0xff, 0x00, 0xde, 0x09, 0xff, 0xd9 };
  strata::vision::ImageRGB img;
  std::string err;
  assert(strata::vision::parse_jpeg_bytes(kJpg8x8, sizeof(kJpg8x8), img, err));
  assert(img.width == 8 && img.height == 8 && img.rgb.size() == 8 * 8 * 3);
  // Check interior left pixel (1,4) and interior right pixel (6,4)
  size_t lidx = (4 * 8 + 1) * 3;
  size_t ridx = (4 * 8 + 6) * 3;
  assert(std::abs(int(img.rgb[lidx + 0]) - 220) <= 12 &&
         std::abs(int(img.rgb[lidx + 1]) - 40)  <= 12 &&
         std::abs(int(img.rgb[lidx + 2]) - 60)  <= 12);
  assert(std::abs(int(img.rgb[ridx + 0]) - 30)  <= 12 &&
         std::abs(int(img.rgb[ridx + 1]) - 180) <= 12 &&
         std::abs(int(img.rgb[ridx + 2]) - 210) <= 12);

  // Test data:image/jpeg;base64,... via load_image_file
  const std::string uri = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAEBAQEBAQEBAQEBAQEBAQIBAQEBAQIBAQECAgICAgICAgIDAwQDAwMDAwICAwQDAwQEBAQEAgMFBQQEBQQEBAT/2wBDAQEBAQEBAQIBAQIEAwIDBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAT/wAARCAAIAAgDAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDyv9mP/md/+4b/AO5Cv1D6Ev8AzU3/AHJf+7Z9Z/pK3/Nlv+7j/wDeCf/Z";
  strata::vision::ImageRGB img2;
  assert(strata::vision::load_image_file(uri, img2, err));
  assert(img2.width == 8 && img2.height == 8 && img2.rgb == img.rgb);

  // Reject invalid magic and progressive SOF2 cleanly
  static const uint8_t kBad[] = { 0x00, 0x01, 0x02, 0x03 };
  strata::vision::ImageRGB bad;
  assert(!strata::vision::parse_jpeg_bytes(kBad, sizeof(kBad), bad, err));
  static const uint8_t kSof2[] = { 0xFF, 0xD8, 0xFF, 0xC2, 0x00, 0x02, 0xFF, 0xD9 };
  assert(!strata::vision::parse_jpeg_bytes(kSof2, sizeof(kSof2), bad, err));

  // Smart aspect-preserving resize aligned to factor=28 (Qwen2.5-VL)
  uint32_t ow = 0, oh = 0;
  strata::vision::smart_resize_dims(1920, 1080, 28, 28 * 28 * 4, 28 * 28 * 1280, ow, oh);
  assert(ow % 28 == 0 && oh % 28 == 0 && uint64_t(ow) * oh <= 28u * 28u * 1280u && ow > oh);
  strata::vision::smart_resize_dims(1080, 1920, 28, 28 * 28 * 4, 28 * 28 * 1280, ow, oh);
  assert(ow % 28 == 0 && oh % 28 == 0 && uint64_t(ow) * oh <= 28u * 28u * 1280u && oh > ow);
  strata::vision::smart_resize_dims(10, 10, 28, 28 * 28 * 4, 28 * 28 * 1280, ow, oh);
  assert(ow % 28 == 0 && oh % 28 == 0 && uint64_t(ow) * oh >= 28u * 28u * 4u);

  std::printf("[PASS] test_vision_jpeg_decoder_and_smart_resize\n");
}

static void test_vision_dynamic_res_and_openai_content() {
  // 1) OpenAI-compatible multimodal content array parsing
  const std::string line =
      "{\"cmd\":\"generate\",\"content\":["
      "{\"type\":\"text\",\"text\":\"Compare \\\"A\\\":\\n\"},"
      "{\"type\":\"image_url\",\"image_url\":{\"url\":\"img0.png\"}},"
      "{\"type\":\"text\",\"text\":\" vs \"},"
      "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,/9j/4AAQ\"}}"
      "],\"max_tokens\":4}";
  std::string prompt;
  std::vector<std::string> imgs;
  assert(strata::vision::parse_openai_content_array(line, prompt, imgs));
  assert(prompt == "Compare \"A\":\n<image> vs <image>");
  assert(imgs.size() == 2 && imgs[0] == "img0.png" && imgs[1] == "data:image/jpeg;base64,/9j/4AAQ");

  // Non-content request returns false cleanly
  std::string p2;
  std::vector<std::string> i2;
  assert(!strata::vision::parse_openai_content_array("{\"cmd\":\"generate\",\"prompt\":\"hi\"}", p2, i2));

  // 2) Non-square patchify_rgb_grid_f32 + build_rope_2d_tables_grid (48x32, patch=8 -> grid_w=6, grid_h=4)
  strata::vision::VisionConfig vc;
  vc.patch_size = 8;
  vc.image_size = 32;
  vc.n_embd = 32;
  vc.n_head = 4;
  vc.head_dim = 8;
  vc.has_class_embd = false;
  vc.use_2d_rope = true;
  vc.rope_theta = 10000.0f;
  strata::vision::ImageRGB rect;
  rect.width = 48; rect.height = 32;
  rect.rgb.assign(48u * 32u * 3u, 128u);
  std::vector<float> patches;
  strata::vision::patchify_rgb_grid_f32(rect, vc, 48, 32, patches);
  assert(patches.size() == 24u * vc.patch_dim());

  std::vector<float> rcos, rsin;
  strata::vision::build_rope_2d_tables_grid(vc, 6, 4, rcos, rsin);
  assert(rcos.size() == 24u * 4u && rsin.size() == 24u * 4u);
  // Token (py=0, px=5) -> index 5: y-angle=0 (cos=1, sin=0), x-angle=5 (sin != 0)
  assert(std::fabs(rcos[5 * 4 + 0] - 1.0f) < 1e-6f && std::fabs(rsin[5 * 4 + 0]) < 1e-6f);
  assert(std::fabs(rsin[5 * 4 + 2]) > 0.1f);
  // Token (py=3, px=0) -> index 18: y-angle=3 (sin != 0), x-angle=0 (cos=1, sin=0)
  assert(std::fabs(rsin[18 * 4 + 0]) > 0.1f);
  assert(std::fabs(rcos[18 * 4 + 2] - 1.0f) < 1e-6f && std::fabs(rsin[18 * 4 + 2]) < 1e-6f);

  std::printf("[PASS] test_vision_dynamic_res_and_openai_content\n");
}

static void test_vision_pos_embd_interp_2d() {
  // Base 2x2 grid + CLS token (dim=2):
  // CLS=(9,9), (0,0)=(0,0), (0,1)=(2,0), (1,0)=(0,4), (1,1)=(2,4)
  std::vector<float> src = {
    9.0f, 9.0f,
    0.0f, 0.0f,  2.0f, 0.0f,
    0.0f, 4.0f,  2.0f, 4.0f
  };
  // Identity 2x2 -> 2x2 with CLS
  std::vector<float> id_out;
  strata::vision::interpolate_pos_embd_2d(src.data(), 2, 2, 2, 2, true, id_out);
  assert(id_out == src);

  // Non-square upsample 2x2 -> 3x3 with CLS: center (1,1) must be exact midpoint (1.0, 2.0)
  std::vector<float> up_out;
  strata::vision::interpolate_pos_embd_2d(src.data(), 2, 3, 3, 2, true, up_out);
  assert(up_out.size() == (1u + 9u) * 2u);
  assert(up_out[0] == 9.0f && up_out[1] == 9.0f); // CLS preserved
  // Corner (0,0) -> idx 1
  assert(std::fabs(up_out[1 * 2 + 0] - 0.0f) < 1e-5f && std::fabs(up_out[1 * 2 + 1] - 0.0f) < 1e-5f);
  // Center (y=1,x=1) -> idx 1 + 4 = 5
  assert(std::fabs(up_out[5 * 2 + 0] - 1.0f) < 1e-5f && std::fabs(up_out[5 * 2 + 1] - 2.0f) < 1e-5f);
  // Corner (y=2,x=2) -> idx 1 + 8 = 9
  assert(std::fabs(up_out[9 * 2 + 0] - 2.0f) < 1e-5f && std::fabs(up_out[9 * 2 + 1] - 4.0f) < 1e-5f);

  // Non-square without CLS: 2x2 -> 6x4
  std::vector<float> rect_out;
  strata::vision::interpolate_pos_embd_2d(src.data() + 2, 2, 6, 4, 2, false, rect_out);
  assert(rect_out.size() == 24u * 2u);
  assert(std::fabs(rect_out[0] - 0.0f) < 1e-5f && std::fabs(rect_out[23 * 2 + 0] - 2.0f) < 1e-5f);

  std::printf("[PASS] test_vision_pos_embd_interp_2d\n");
}

static void test_vision_mmproj_bf16_q40_q4k_q6k_dequant() {
  // 1) TensorInfo::nbytes() for BF16(30), Q4_0(2), Q4_K(12), Q5_K(13), Q6_K(14)
  auto mk_ti = [](uint32_t t, uint64_t n) {
    strata::vision::GgufTensorInfo ti;
    ti.type = t; ti.dims = {n};
    return ti;
  };
  assert(mk_ti(30, 256).nbytes() == 512);
  assert(mk_ti(2, 256).nbytes() == 8 * 18);
  assert(mk_ti(12, 256).nbytes() == 144);
  assert(mk_ti(13, 256).nbytes() == 176);
  assert(mk_ti(14, 256).nbytes() == 210);

  // 2) BF16 exact conversion: 1.5f (0x3FC0), -2.25f (0xC010), 0.0f (0x0000)
  uint16_t bf[3] = {0x3FC0u, 0xC010u, 0x0000u};
  std::vector<float> out;
  assert(strata::vision::dequant_vision_tensor_to_f32(reinterpret_cast<const uint8_t*>(bf), 30, 3, out));
  assert(out.size() == 3 && out[0] == 1.5f && out[1] == -2.25f && out[2] == 0.0f);

  // 3) Q4_0 block (d=1.0 in f16 = 0x3C00; byte 0 = 0x9A -> lo=10 -> +2.0, hi=9 -> +1.0)
  uint8_t q40[18] = {};
  q40[0] = 0x00; q40[1] = 0x3C; // d = 1.0f
  q40[2] = 0x9A;                // lo=10 (10-8=+2), hi=9 (9-8=+1)
  assert(strata::vision::dequant_vision_tensor_to_f32(q40, 2, 32, out));
  assert(out.size() == 32 && std::fabs(out[0] - 2.0f) < 1e-5f && std::fabs(out[16] - 1.0f) < 1e-5f);

  // 4) Q4_K block (d=1.0, dmin=0.5, sc[0]=2, m[0]=1, qs[0]=0x03 -> elem0 = 1.0*2*3 - 0.5*1 = 5.5)
  uint8_t q4k[144] = {};
  q4k[0] = 0x00; q4k[1] = 0x3C; // d = 1.0
  q4k[2] = 0x00; q4k[3] = 0x38; // dmin = 0.5
  q4k[4] = 2;                   // sc0 = 2
  q4k[8] = 1;                   // m0 = 1
  q4k[16] = 0x03;               // lo nibble = 3
  assert(strata::vision::dequant_vision_tensor_to_f32(q4k, 12, 256, out));
  assert(out.size() == 256 && std::fabs(out[0] - 5.5f) < 1e-5f);

  // 5) Q6_K block (d=0.5 in f16=0x3800, sc[0]=2, ql[0]=0x05, qh[0]=0x02 -> q1=(5|(2<<4))-32=5 -> 0.5*2*5=5.0)
  uint8_t q6k[210] = {};
  q6k[0] = 0x05;
  q6k[128] = 0x02;
  q6k[192] = 2;
  q6k[208] = 0x00; q6k[209] = 0x38; // d = 0.5
  assert(strata::vision::dequant_vision_tensor_to_f32(q6k, 14, 256, out));
  assert(out.size() == 256 && std::fabs(out[0] - 5.0f) < 1e-5f);

  std::printf("[PASS] test_vision_mmproj_bf16_q40_q4k_q6k_dequant\n");
}

static void test_vision_png16_and_file_uri() {
  // 2x2 16-bit RGBA PNG (row0=None, row1=Sub with bpp=8)
  static const uint8_t kPng16[] = { 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x10, 0x06, 0x00, 0x00, 0x00, 0x22, 0x26, 0xd1, 0x67, 0x00, 0x00, 0x00, 0x2b, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0xe0, 0x62, 0x14, 0x61, 0x92, 0x63, 0xfe, 0xff, 0xff, 0x12, 0xcb, 0x02, 0xd6, 0x3c, 0xb6, 0xff, 0xff, 0x19, 0xdd, 0xd8, 0x03, 0x38, 0xa2, 0x38, 0xff, 0xff, 0xdf, 0xc2, 0xbc, 0x95, 0x59, 0x83, 0x99, 0x81, 0x01, 0x00, 0xba, 0x97, 0x0a, 0xcf, 0xcf, 0xc5, 0x24, 0x27, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82 };
  strata::vision::ImageRGB img;
  std::string err;
  assert(strata::vision::parse_png_bytes(kPng16, sizeof(kPng16), img, err));
  assert(img.width == 2 && img.height == 2 && img.rgb.size() == 12);
  assert(img.rgb[0] == 10 && img.rgb[1] == 20 && img.rgb[2] == 30);
  assert(img.rgb[3] == 210 && img.rgb[4] == 160 && img.rgb[5] == 110);
  assert(img.rgb[6] == 70 && img.rgb[7] == 80 && img.rgb[8] == 90);
  assert(img.rgb[9] == 250 && img.rgb[10] == 5 && img.rgb[11] == 130);

  // file:// URI normalization (Windows drive, POSIX path, %20 space, passthrough)
  assert(strata::vision::normalize_image_file_uri("file:///" "X:/samples/test%20dir/a.png") == "X:/samples/test dir/a.png");
  assert(strata::vision::normalize_image_file_uri("file:///tmp/b.jpg") == "/tmp/b.jpg");
  assert(strata::vision::normalize_image_file_uri("data:image/png;base64,AA==") == "data:image/png;base64,AA==");

  std::printf("[PASS] test_vision_png16_and_file_uri\n");
}

static void test_vision_exif_orientation_and_pct_uri() {
  // Little-Endian TIFF EXIF APP1 payload with Orientation = 6 (90 deg CW)
  const uint8_t app1_le[] = {
    'E','x','i','f',0,0,
    'I','I', 0x2A,0x00, 0x08,0x00,0x00,0x00,
    0x01,0x00,
    0x12,0x01, 0x03,0x00, 0x01,0x00,0x00,0x00, 0x06,0x00,0x00,0x00
  };
  assert(strata::vision::parse_exif_orientation(app1_le, sizeof(app1_le)) == 6);

  // Big-Endian TIFF EXIF APP1 payload with Orientation = 8 (270 deg CW)
  const uint8_t app1_be[] = {
    'E','x','i','f',0,0,
    'M','M', 0x00,0x2A, 0x00,0x00,0x00,0x08,
    0x00,0x01,
    0x01,0x12, 0x00,0x03, 0x00,0x00,0x00,0x01, 0x00,0x08,0x00,0x00
  };
  assert(strata::vision::parse_exif_orientation(app1_be, sizeof(app1_be)) == 8);

  // Non-EXIF payload defaults to 1
  const uint8_t not_exif[] = {'J','F','I','F',0,1,1,0,0,1,0,1,0,0};
  assert(strata::vision::parse_exif_orientation(not_exif, sizeof(not_exif)) == 1);

  // Apply Orientation 6 (90 deg CW) to a 3x2 RGB image -> becomes 2x3
  // Row 0: [1,2,3] [4,5,6] [7,8,9]
  // Row 1: [10,11,12] [13,14,15] [16,17,18]
  // After 90 deg CW: top-left (0,0) gets old (0,1)=[10,11,12], top-right (1,0) gets old (0,0)=[1,2,3]
  strata::vision::ImageRGB img6;
  img6.width = 3; img6.height = 2;
  img6.rgb = {1,2,3, 4,5,6, 7,8,9, 10,11,12, 13,14,15, 16,17,18};
  strata::vision::apply_exif_orientation(img6, 6);
  assert(img6.width == 2 && img6.height == 3);
  assert(img6.rgb[0] == 10 && img6.rgb[3] == 1 && img6.rgb[15] == 7);

  // Apply Orientation 8 (270 deg CW) to img6 (now 2x3) -> restores exact original 3x2!
  strata::vision::apply_exif_orientation(img6, 8);
  assert(img6.width == 3 && img6.height == 2);
  assert(img6.rgb[0] == 1 && img6.rgb[6] == 7 && img6.rgb[15] == 16);

  // Apply Orientation 3 (180 deg)
  strata::vision::apply_exif_orientation(img6, 3);
  assert(img6.width == 3 && img6.height == 2 && img6.rgb[0] == 16 && img6.rgb[15] == 1);

  // General %XX percent-decoding + file://localhost/
  assert(strata::vision::normalize_image_file_uri("file://localhost/C:/dir%201/img%232.png") == "C:/dir 1/img#2.png");
  assert(strata::vision::normalize_image_file_uri("file:///tmp/%E6%97%A5.png") == "/tmp/\xE6\x97\xA5.png");
  std::printf("[PASS] test_vision_exif_orientation_and_pct_uri\n");
}

static void test_long_ctx_kv_split_policy() {
  // Short context preserves v0.3.0 baseline (4 for <64 heads, 2 for >=64 heads)
  assert(strata::dt::default_decode_kv_split(32, 4096) == 4);
  assert(strata::dt::default_decode_kv_split(64, 4096) == 2);
  // Mid context (8K) doubles split count to keep KV sweeps cache-hot
  assert(strata::dt::default_decode_kv_split(32, 8192) == 8);
  assert(strata::dt::default_decode_kv_split(64, 8192) == 4);
  // Long context (16K/32K+) scales to 16 (8 for >=64 heads) for MALL / Infinity Cache locality
  assert(strata::dt::default_decode_kv_split(32, 16384) == 16);
  assert(strata::dt::default_decode_kv_split(32, 32768) == 16);
  assert(strata::dt::default_decode_kv_split(64, 16384) == 8);
  std::printf("[PASS] test_long_ctx_kv_split_policy\n");
}

static void test_quant_ext_q4_1_q5_0_q5_1() {
  uint64_t rb = 0;
  // Q4_1 (type 3): 20 bytes / 32 elems, d=0.5 (0x3800), m=-1.0 (0xBC00)
  assert(strata::dt::dt_row_bytes(3, 32, rb) && rb == 20);
  uint8_t b_q41[20] = {};
  uint16_t d_half = 0x3800; // 0.5
  uint16_t m_half = 0xBC00; // -1.0
  std::memcpy(b_q41, &d_half, 2);
  std::memcpy(b_q41 + 2, &m_half, 2);
  for (int j = 0; j < 16; ++j) b_q41[4 + j] = (uint8_t)((j & 0xF) | (((15 - j) & 0xF) << 4));
  float out[32] = {};
  assert(strata::dt::decode_quant_row_f32(3, b_q41, sizeof(b_q41), 32, out));
  for (int j = 0; j < 16; ++j) {
    assert(std::fabs(out[j] - (0.5f * (float)j - 1.0f)) < 1e-5f);
    assert(std::fabs(out[j + 16] - (0.5f * (float)(15 - j) - 1.0f)) < 1e-5f);
  }

  // Q5_0 (type 6): 22 bytes / 32 elems, d=0.5 (0x3800), qh=0xAAAA5555
  assert(strata::dt::dt_row_bytes(6, 32, rb) && rb == 22);
  uint8_t b_q50[22] = {};
  uint32_t qh = 0xAAAA5555u;
  std::memcpy(b_q50, &d_half, 2);
  std::memcpy(b_q50 + 2, &qh, 4);
  for (int j = 0; j < 16; ++j) b_q50[6 + j] = (uint8_t)((j & 0xF) | (((15 - j) & 0xF) << 4));
  assert(strata::dt::decode_quant_row_f32(6, b_q50, sizeof(b_q50), 32, out));
  for (int j = 0; j < 16; ++j) {
    int x0 = (j | (int)(((qh >> j) & 1u) << 4)) - 16;
    int x1 = ((15 - j) | (int)(((qh >> (j + 16)) & 1u) << 4)) - 16;
    assert(std::fabs(out[j] - 0.5f * (float)x0) < 1e-5f);
    assert(std::fabs(out[j + 16] - 0.5f * (float)x1) < 1e-5f);
  }

  // Q5_1 (type 7): 24 bytes / 32 elems, d=0.5 (0x3800), m=-1.0 (0xBC00), qh=0xAAAA5555
  assert(strata::dt::dt_row_bytes(7, 32, rb) && rb == 24);
  uint8_t b_q51[24] = {};
  std::memcpy(b_q51, &d_half, 2);
  std::memcpy(b_q51 + 2, &m_half, 2);
  std::memcpy(b_q51 + 4, &qh, 4);
  for (int j = 0; j < 16; ++j) b_q51[8 + j] = (uint8_t)((j & 0xF) | (((15 - j) & 0xF) << 4));
  assert(strata::dt::decode_quant_row_f32(7, b_q51, sizeof(b_q51), 32, out));
  for (int j = 0; j < 16; ++j) {
    uint32_t x0 = (uint32_t)j | (((qh >> j) & 1u) << 4);
    uint32_t x1 = (uint32_t)(15 - j) | (((qh >> (j + 16)) & 1u) << 4);
    assert(std::fabs(out[j] - (0.5f * (float)x0 - 1.0f)) < 1e-5f);
    assert(std::fabs(out[j + 16] - (0.5f * (float)x1 - 1.0f)) < 1e-5f);
  }
  std::printf("[PASS] test_quant_ext_q4_1_q5_0_q5_1\n");
}

static void test_q4_1_q5_0_q5_1_swar_dp4a_equivalence() {
  // Verify carry-free SWAR high-bit scatter ((nib * 0x02040810) & 0x10101010) for all 16 nibble values
  for (uint32_t nib = 0; nib < 16; ++nib) {
    uint32_t swar = (nib * 0x02040810u) & 0x10101010u;
    uint32_t ref = (((nib >> 0) & 1u) << 4) | (((nib >> 1) & 1u) << 12) |
                   (((nib >> 2) & 1u) << 20) | (((nib >> 3) & 1u) << 28);
    assert(swar == ref);
  }
  // Verify Q5_0 zero-carry SWAR subtraction ((u5 + 0x70707070) ^ 0x80808080) matches (int8_t)(u5 - 16)
  for (uint32_t u = 0; u < 32; ++u) {
    uint32_t u4 = u | (u << 8) | (u << 16) | (u << 24);
    uint32_t s4 = (u4 + 0x70707070u) ^ 0x80808080u;
    int8_t b0 = (int8_t)(s4 & 0xFFu);
    int8_t b3 = (int8_t)((s4 >> 24) & 0xFFu);
    assert(b0 == (int8_t)((int)u - 16) && b3 == (int8_t)((int)u - 16));
  }
  // Verify Q4_1 / Q5_0 / Q5_1 DP4A formula (d * qd * idot + m * qs) matches CPU dequant dot product
  int8_t q8[32];
  float qd = 0.0625f; // exact power of 2
  float qs = 0.0f;
  for (int i = 0; i < 32; ++i) {
    q8[i] = (int8_t)((i * 7) % 25 - 12);
    qs += qd * (float)q8[i];
  }
  uint16_t d_half = 0x3800; // 0.5
  uint16_t m_half = 0xBC00; // -1.0
  uint32_t qh = 0xCA5396F1u;
  uint8_t b_q41[20] = {}, b_q50[22] = {}, b_q51[24] = {};
  std::memcpy(b_q41, &d_half, 2); std::memcpy(b_q41 + 2, &m_half, 2);
  std::memcpy(b_q50, &d_half, 2); std::memcpy(b_q50 + 2, &qh, 4);
  std::memcpy(b_q51, &d_half, 2); std::memcpy(b_q51 + 2, &m_half, 2); std::memcpy(b_q51 + 4, &qh, 4);
  for (int j = 0; j < 16; ++j) {
    uint8_t byte_v = (uint8_t)(((j * 3 + 1) & 0xF) | (((j * 5 + 2) & 0xF) << 4));
    b_q41[4 + j] = b_q50[6 + j] = b_q51[8 + j] = byte_v;
  }
  auto check_dp4a = [&](uint32_t type, const uint8_t* blk, size_t blen, bool has_m, bool has_qh) {
    float w_ref[32] = {};
    assert(strata::dt::decode_quant_row_f32(type, blk, blen, 32, w_ref));
    float ref_dot = 0.0f;
    for (int i = 0; i < 32; ++i) ref_dot += w_ref[i] * (qd * (float)q8[i]);
    const uint8_t* qs_ptr = blk + (has_m ? 4 : 2) + (has_qh ? 4 : 0);
    int32_t idot = 0;
    for (int k = 0; k < 4; ++k) {
      uint32_t raw = 0;
      std::memcpy(&raw, qs_ptr + k * 4, 4);
      uint32_t lo_u = raw & 0x0F0F0F0Fu;
      uint32_t hi_u = (raw >> 4) & 0x0F0F0F0Fu;
      if (has_qh) {
        lo_u |= (((qh >> (k * 4)) & 0xFu) * 0x02040810u) & 0x10101010u;
        hi_u |= (((qh >> (16 + k * 4)) & 0xFu) * 0x02040810u) & 0x10101010u;
      }
      uint32_t lo_s = (!has_m && has_qh) ? ((lo_u + 0x70707070u) ^ 0x80808080u) : lo_u;
      uint32_t hi_s = (!has_m && has_qh) ? ((hi_u + 0x70707070u) ^ 0x80808080u) : hi_u;
      for (int b = 0; b < 4; ++b) {
        int8_t wl = (int8_t)((lo_s >> (b * 8)) & 0xFFu);
        int8_t wh = (int8_t)((hi_s >> (b * 8)) & 0xFFu);
        idot += (int32_t)wl * (int32_t)q8[k * 4 + b];
        idot += (int32_t)wh * (int32_t)q8[16 + k * 4 + b];
      }
    }
    float gpu_dot = 0.5f * qd * (float)idot + (has_m ? (-1.0f * qs) : 0.0f);
    assert(std::fabs(gpu_dot - ref_dot) < 1e-4f);
  };
  check_dp4a(3, b_q41, sizeof(b_q41), true, false);
  check_dp4a(6, b_q50, sizeof(b_q50), false, true);
  check_dp4a(7, b_q51, sizeof(b_q51), true, true);
  std::printf("[PASS] test_q4_1_q5_0_q5_1_swar_dp4a_equivalence\n");
}

static void test_quant_kv_q4_0_foundation() {
  using namespace strata::dt;
  KvType kvt = KV_F32;
  assert(parse_kv_type("q4_0", kvt) && kvt == KV_Q4_0);
  assert(parse_kv_type("Q4", kvt) && kvt == KV_Q4_0);
  assert(std::string(kv_type_name(KV_Q4_0)) == "q4_0");
  assert(kv_row_bytes(KV_Q4_0, 128) == 72);
  assert(kv_row_bytes(KV_Q4_0, 1024) == 576);
  assert(kv_row_bytes(KV_Q4_0, 100) == 0);
  assert(kv_type_has_gpu_kernels(KV_F16));
  assert(kv_type_has_gpu_kernels(KV_Q8_0));
  assert(kv_type_has_gpu_kernels(KV_Q4_0));

  // Zero-block exactness
  std::vector<float> zeros(64, 0.0f), zeros_out(64, 1.0f);
  std::vector<uint8_t> zbuf(kv_row_bytes(KV_Q4_0, 64), 0xFF);
  assert(quantize_kv_q4_0_row(zeros.data(), 64, zbuf.data()));
  assert(dequantize_kv_q4_0_row(zbuf.data(), 64, zeros_out.data()));
  for (float v : zeros_out) assert(v == 0.0f);

  // Realistic 128-dim K/V vector round-trip & GGML Q4_0 decode_quant_row_f32 bit-exact match
  constexpr uint32_t D = 128;
  std::vector<float> x(D), y(D), y_ggml(D);
  for (uint32_t i = 0; i < D; ++i) {
    x[i] = std::sin((float)i * 0.37f) * 1.8f + std::cos((float)i * 0.13f) * 0.6f;
  }
  std::vector<uint8_t> qbuf(kv_row_bytes(KV_Q4_0, D));
  assert(quantize_kv_q4_0_row(x.data(), D, qbuf.data()));
  assert(dequantize_kv_q4_0_row(qbuf.data(), D, y.data()));
  assert(decode_quant_row_f32(2, qbuf.data(), qbuf.size(), D, y_ggml.data()));
  double dot = 0.0, nx = 0.0, ny = 0.0;
  for (uint32_t i = 0; i < D; ++i) {
    assert(y[i] == y_ggml[i]);
    dot += (double)x[i] * (double)y[i];
    nx += (double)x[i] * (double)x[i];
    ny += (double)y[i] * (double)y[i];
  }
  double cos_sim = dot / (std::sqrt(nx) * std::sqrt(ny));
  assert(cos_sim >= 0.990);
  std::printf("[PASS] test_quant_kv_q4_0_foundation (cos=%.6f, row_1024=%zuB vs f16=2048B)\n",
              cos_sim, kv_row_bytes(KV_Q4_0, 1024));
}

static void test_read_ahead_target() {
  using E = strata::dt::DenseTransformerEngine;
  const std::string norm = "dn_fused_postnorm_res_prenorm_q8_1", attn = "dt_gqa_attn_f16kv_split", comb = "dt_gqa_split_combine_gated_q8_1";
  const std::vector<std::string> syms = {"gemv_k", "gemv_v", "gemv_q", "dt_qknorm_rope_kv_write_f16", attn, "gemv_gate", comb, "gemv_o",
                                         norm, "gemv_gu_act_x", "gemv_d", norm, "gemv_k", "gemv_v", "gemv_q", "dt_x", norm, "dt_argmax"};
  const std::vector<uint64_t> bytes = {1, 1, 15, 0, 0, 15, 0, 15, 0, 57, 75, 0, 1, 1, 15, 0, 0, 0};
  std::vector<bool> chained(syms.size(), false);
  chained[10] = true;  // down reads what gate+up wrote
  const size_t none = syms.size();
  auto t = [&](size_t i) { return E::read_ahead_target(syms, bytes, chained, i); };
  assert(t(4) == 7);    // attention: the weights behind the combine, not the gate that runs next to it
  assert(t(8) == 9);    // norm: gate+up, although the down weights behind it are larger
  assert(t(11) == 14);  // norm: the largest of the K / V / Q run
  assert(t(16) == none && t(0) == none && t(6) == none && t(17) == none);
  assert(E::read_ahead_target({attn, "gemv_gate"}, {0, 15}, {false, false}, 0) == 2);  // no combine
  assert(E::read_ahead_target({norm, "gemv_a"}, {0, 0}, {false, false}, 0) == 2);      // not a known weight
  std::printf("[PASS] test_read_ahead_target\n");
}

static void test_inst_prefetch_descriptor() {
  // Minimal ELF64: null, .dynsym, .dynstr, .rodata (three 64-byte descriptors), .text; kernels of 4708, 128 and 100000 bytes.
  auto put = [](std::vector<uint8_t>& b, size_t at, uint64_t v, int n) {
    if (b.size() < at + (size_t)n) b.resize(at + (size_t)n);
    for (int i = 0; i < n; ++i) b[at + (size_t)i] = (uint8_t)(v >> (8 * i));
  };
  const std::string str = std::string("\0big\0big.kd\0one\0one.kd\0huge\0huge.kd\0", 36);
  const size_t kStr = 64, kSym = 128, kRo = 320, kSh = 576;
  std::vector<uint8_t> e(kSh + 5 * 64, 0);
  const uint8_t id[6] = {0x7f, 'E', 'L', 'F', 2, 1};
  std::memcpy(e.data(), id, 6);
  put(e, 40, kSh, 8); put(e, 58, 64, 2); put(e, 60, 5, 2);
  std::memcpy(e.data() + kStr, str.data(), str.size());
  auto sym = [&](int i, size_t name, int type, int sec, uint64_t value, uint64_t size) {
    const size_t o = kSym + (size_t)i * 24;
    put(e, o, name, 4); e[o + 4] = (uint8_t)(16 | type); put(e, o + 6, (uint64_t)sec, 2); put(e, o + 8, value, 8); put(e, o + 16, size, 8);
  };
  sym(1, 1, 2, 4, 0x1000, 4708);   sym(2, 5, 1, 3, 0x640, 64);
  sym(3, 12, 2, 4, 0x3000, 128);   sym(4, 16, 1, 3, 0x680, 64);
  sym(5, 23, 2, 4, 0x4000, 100000); sym(6, 28, 1, 3, 0x6c0, 64);
  auto sec = [&](int i, uint64_t type, uint64_t addr, uint64_t off, uint64_t size, uint64_t link) {
    const size_t o = kSh + (size_t)i * 64;
    put(e, o + 4, type, 4); put(e, o + 16, addr, 8); put(e, o + 24, off, 8); put(e, o + 32, size, 8); put(e, o + 40, link, 4);
  };
  sec(1, 11, 0, kSym, 7 * 24, 2); sec(2, 3, 0, kStr, str.size(), 0); sec(3, 1, 0x640, kRo, 192, 0); sec(4, 1, 0x1000, 0, 0, 0);
  auto r3 = [&](const std::vector<uint8_t>& b, int k) { return (uint32_t)hrx_ip_rd(b.data() + kRo + (size_t)k * 64 + 44, 4); };
  put(e, kRo + 44, 0x20002u, 4);  // unrelated RSRC3 bits must survive
  std::vector<uint8_t> a = e;
  assert(hrx_hsaco_set_inst_prefetch(a.data(), a.size(), 255) == 3);
  assert(r3(a, 0) == (0x20002u | (37u << 4)) && r3(a, 1) == (1u << 4) && r3(a, 2) == (255u << 4));
  std::vector<uint8_t> d = a;
  for (int k = 0; k < 3; ++k) put(d, kRo + (size_t)k * 64 + 44, r3(e, k), 4);
  assert(d == e);  // nothing else changed
  assert(hrx_hsaco_set_inst_prefetch(a.data(), a.size(), 255) == 0);  // existing values are kept
  a = e;
  assert(hrx_hsaco_set_inst_prefetch(a.data(), a.size(), 8) == 3 && r3(a, 0) == (0x20002u | (8u << 4)));
  a = e;
  assert(hrx_hsaco_set_inst_prefetch(a.data(), a.size(), 0) == 0 && a == e);
  // Damaged input: never out of bounds, whatever the length or the byte that is wrong.
  for (size_t n = 0; n < e.size(); ++n) { std::vector<uint8_t> t(e.begin(), e.begin() + (std::ptrdiff_t)n); hrx_hsaco_set_inst_prefetch(t.data(), t.size(), 255); }
  for (size_t i = 0; i < e.size(); ++i) for (int v : {0xff, 0x80, 0x01}) { a = e; a[i] = (uint8_t)(a[i] ^ v); hrx_hsaco_set_inst_prefetch(a.data(), a.size(), 255); }
  std::printf("[PASS] test_inst_prefetch_descriptor\n");
}

static void test_fast_gemv_selection() {
  using E = strata::dt::DenseTransformerEngine;
  auto pick = [](uint32_t type, uint64_t cols, uint64_t rows, bool gu, bool enable = true, const char* skip = "") {
    const auto* f = E::select_fast_gemv(type, cols, rows, gu, enable, skip);
    return std::string(f ? f->sym : "");
  };
  // Shapes measured to be faster
  assert(pick(12, 6656, 256, false).empty());
  assert(pick(12, 6656, 4096, false).empty());
  assert(pick(12, 4096, 6656, false).empty());
  assert(pick(12, 19968, 6656, false).empty());
  assert(pick(21, 6656, 4096, false) == "gemv_iq3_s_dp4a_2row_pipe");
  assert(pick(21, 4096, 6656, false) == "gemv_iq3_s_dp4a_2row_x2");
  assert(pick(21, 19968, 6656, false) == "gemv_iq3_s_dp4a_pipe2");
  assert(pick(18, 6656, 4096, false) == "gemv_iq3_xxs_dp4a_2row_x2");
  assert(pick(21, 6656, 19968, true) == "gemv_gu_act_iq3_s_q8_1_pipe");
  assert(pick(22, 6656, 19968, true) == "gemv_gu_act_iq2_s_q8_1_2row_x2");
  assert(pick(18, 6656, 19968, true) == "gemv_gu_act_iq3_xxs_q8_1_pipe");
  assert(pick(12, 6656, 19968, true) == "gemv_gu_act_q4_k_q8_1_pipe");
  assert(pick(12, 1536, 6144, true) == "gemv_gu_act_q4_k_q8_1_pipe");
  // LM head: not in kFastGemvs after Q4_K moved to 2-row generic path
  assert(pick(12, 6656, 202048, false).empty() && pick(12, 6656, 202047, false).empty());
  assert(std::string(E::select_fast_gemv(12, 6656, 19968, true, true)->mod) == "dense_decode_q4k_gu_gfx12.loom");
  // Everything else keeps the existing kernel
  assert(pick(21, 6656, 4096, false, false).empty());  // disabled / not gfx12 / repacked
  assert(pick(12, 6656, 257, false).empty());          // odd row count
  assert(pick(12, 6656, 128, false).empty());          // below the measured range
  assert(pick(12, 6600, 4096, false).empty());         // cols % 256 != 0
  assert(pick(12, 4096, 4096, false).empty());         // other models
  assert(pick(21, 2560, 10240, true).empty());
  assert(pick(14, 6656, 4096, false).empty());         // Q6_K
  // STRATA_HRX_FAST_GEMV_SKIP: exact names only, a skipped shape falls back to the existing kernel
  assert(pick(21, 19968, 6656, false, true, "gemv_iq3_s_dp4a_pipe2").empty());
  assert(pick(21, 4096, 6656, false, true, "gemv_iq3_s_dp4a_pipe2, gemv_iq3_s_dp4a_2row_x2").empty());
  assert(pick(21, 6656, 4096, false, true, "gemv_iq3_s_dp4a") == "gemv_iq3_s_dp4a_2row_pipe");  // no substring match
  assert(E::fast_gemv_unknown_skip("gemv_iq3_s_dp4a_pipe2,, gemv_typo ,") == "gemv_typo");
  // The output must stay the last binding of a "gemv_*" kernel (barrier planner) and the config must name every @fg.* value
  const std::string c = E::fast_gemv_cfg(19968, 6656, 1);
  assert(c.find("@fg.rows = 19968 ") != std::string::npos && c.find("@fg.bpr = 26 ") != std::string::npos &&
         c.find("@fg.wg = 256 ") != std::string::npos && c.find("@fg.act = 1 ") != std::string::npos);
}

int main() {
  test_gate_eos_truncation_mid_batch();
  test_gate_eos_first_pred();
  test_gate_rem_tokens_truncation();
  test_gate_full_accept_normal();
  test_suffix_drafter();
  test_json_unescape();
  test_sentencepiece_and_dense_cfg();
  test_decode_quant_row_f32();
  test_prefill_chunk_policy();
  test_kv_cache_helpers();
  test_dflash2_selector_and_accept();
  test_dflash_suffix_and_repack_r4();
  test_kv_prefix_cache_and_fp8();
  test_repack_gu_atomic_pairing_and_priority();
  test_quant_ext_q4_0_q3_k_iq4_nl();
  test_mistral3_granite_arch_and_yarn_rope();
  test_phi3_olmo2_split_and_config();
  test_gemma4_core_config_and_prope();
  test_gemma4_ple_math_and_config();
  test_dflash_zero_vram_steal_planner();
  test_qwen3moe_config_and_router_topk();
  test_gpt_oss_config_router_and_swiglu_oai();
  test_vision_mmproj_config_and_patchify();
  test_vision_quick_gelu_and_spatial_merge();
  test_vision_rmsnorm_and_swiglu();
  test_vision_2d_rope_and_base64_image();
  test_vision_embed_cache_and_multi_image();
  test_vision_marker_interleave();
  test_vision_png_decoder();
  test_vision_jpeg_decoder_and_smart_resize();
  test_vision_dynamic_res_and_openai_content();
  test_vision_pos_embd_interp_2d();
  test_vision_mmproj_bf16_q40_q4k_q6k_dequant();
  test_vision_png16_and_file_uri();
  test_vision_exif_orientation_and_pct_uri();
  test_long_ctx_kv_split_policy();
  test_quant_ext_q4_1_q5_0_q5_1();
  test_q4_1_q5_0_q5_1_swar_dp4a_equivalence();
  test_quant_kv_q4_0_foundation();
  test_fast_gemv_selection();
  test_inst_prefetch_descriptor();
  test_read_ahead_target();
  {
    assert(strata::dt::kv_type_supports_head_dim(strata::dt::KV_Q4_0, 64));
    assert(strata::dt::kv_type_supports_head_dim(strata::dt::KV_Q4_0, 128));
    assert(strata::dt::kv_type_supports_head_dim(strata::dt::KV_Q4_0, 256));
    assert(!strata::dt::kv_type_supports_head_dim(strata::dt::KV_Q4_0, 80));
    assert(!strata::dt::kv_type_supports_head_dim(strata::dt::KV_Q4_0, 48));
    assert(!strata::dt::kv_type_supports_head_dim(strata::dt::KV_Q8_0, 80));
    assert(strata::dt::kv_type_supports_head_dim(strata::dt::KV_F16, 80));
    assert(strata::dt::kv_type_supports_head_dim(strata::dt::KV_F32, 80));
    assert(strata::dt::kv_type_supports_head_dim(strata::dt::KV_FP8, 80));
    assert(strata::dt::kv_type_supports_head_dim(strata::dt::KV_FP8, 512));
    {
      strata::dt::KvType kvt = strata::dt::KV_F32;
      assert(strata::dt::parse_kv_type("fp8", kvt) && kvt == strata::dt::KV_FP8);
      assert(strata::dt::parse_kv_type("e4m3fn", kvt) && kvt == strata::dt::KV_FP8);
      assert(strata::dt::parse_kv_type("F8", kvt) && kvt == strata::dt::KV_FP8);
      assert(std::string(strata::dt::kv_type_name(strata::dt::KV_FP8)) == "fp8");
      assert(strata::dt::kv_row_bytes(strata::dt::KV_FP8, 128) == 128);
      assert(strata::dt::kv_row_bytes(strata::dt::KV_FP8, 1024) == 1024);
      assert(strata::dt::kv_type_has_gpu_kernels(strata::dt::KV_FP8));
      // PrefixFingerprint rejects mixing KV_FP8 (4) with KV_F16 (1) or KV_Q8_0 (2)
      strata::cache::PrefixFingerprint fp_fp8{}, fp_f16{};
      strata::cache::init_fingerprint_magic(fp_fp8);
      strata::cache::init_fingerprint_magic(fp_f16);
      fp_fp8.kv_type = (uint32_t)strata::dt::KV_FP8;
      fp_f16.kv_type = (uint32_t)strata::dt::KV_F16;
      assert(strata::cache::fingerprint_matches_env(fp_fp8, fp_fp8));
      assert(!strata::cache::fingerprint_matches_env(fp_fp8, fp_f16));
    }
    std::printf("[PASS] test_kv_type_head_dim_alignment\n");
  }
  {
    strata::vision::ImageRGB img;
    std::string err;
    // PPM 64-bit overflow PoC (w*h*3 wraps mod 2^64 to 3134)
    std::string ppm_hdr = "P6 3002532750 2047909283 255\n";
    std::vector<uint8_t> ppm_buf(ppm_hdr.begin(), ppm_hdr.end());
    ppm_buf.resize(ppm_buf.size() + 4096, 0);
    assert(!strata::vision::load_image_from_memory(ppm_buf.data(), ppm_buf.size(), img, err));
    // BMP INT32_MIN height
    std::vector<uint8_t> bmp_buf(64, 0);
    bmp_buf[0] = 'B'; bmp_buf[1] = 'M'; bmp_buf[10] = 54; bmp_buf[18] = 4;
    bmp_buf[25] = 0x80; /* INT32_MIN */ bmp_buf[28] = 24;
    assert(!strata::vision::parse_bmp_bytes(bmp_buf.data(), bmp_buf.size(), img, err));
    // JPEG 65535x65535 SOF0 bomb
    const uint8_t jpg_bomb[] = {0xFF,0xD8, 0xFF,0xC0, 0x00,0x11, 0x08, 0xFF,0xFF, 0xFF,0xFF, 0x03,
                                1,0x11,0, 2,0x11,0, 3,0x11,0, 0xFF,0xD9};
    assert(!strata::vision::parse_jpeg_bytes(jpg_bomb, sizeof(jpg_bomb), img, err));
    // UNC path rejection
    assert(!strata::vision::load_image_file("\\\\evil-host\\share\\a.png", img, err));
    std::printf("[PASS] test_vision_image_decoder_security_limits\n");
  }
  {
    // UTF-8 3-byte Japanese ("あ" = E3 81 82) and 4-byte emoji ("🚀" = F0 9F 9A 80) split across tokens
    strata::stream::StreamTextFilter f({});
    std::string out;
    assert(f.push(std::string("\xE3\x81", 2), out) && out.empty());
    assert(f.push(std::string("\x82", 1), out) && out == "\xE3\x81\x82");
    assert(f.push(std::string("\xF0", 1), out) && out.empty());
    assert(f.push(std::string("\x9F\x9A", 2), out) && out.empty());
    assert(f.push(std::string("\x80!", 2), out) && out == "\xF0\x9F\x9A\x80!");
    assert(f.flush().empty());

    // Mid-token stop sequence & cross-token stop prefix holdback (no prefix leak)
    strata::stream::StreamTextFilter fs({"STOP", "</s>"});
    assert(fs.push("hello</", out) && out == "hello");
    assert(!fs.push("s>trailing", out) && out.empty());
    assert(fs.stopped());
    assert(fs.flush().empty());

    strata::stream::StreamTextFilter fs2({"STOP"});
    assert(!fs2.push("abcSTOPdef", out) && out == "abc");
    assert(fs2.stopped());

    // Partial stop prefix flushed on normal EOS
    strata::stream::StreamTextFilter fs3({"</s>"});
    assert(fs3.push("end</", out) && out == "end");
    assert(fs3.flush() == "</");
    std::printf("[PASS] test_stream_text_filter_utf8_and_stops\n");
  }
  {
    // SpeculativeGate K=0 (draft_k=0) with exact_kv_sync=true must not read drafts[-1]
    strata::gate::VerifyBatchConfig gcfg;
    gcfg.draft_k = 0;
    gcfg.max_tokens = 2;
    gcfg.exact_kv_sync = true;
    int full_accept_calls = 0;
    strata::gate::SpeculativeGateHooks hooks;
    hooks.draft_step = [](int32_t, int32_t, int) -> int32_t { return 99; };
    hooks.verify_batch = [](const std::vector<int32_t>& toks, int32_t, std::vector<int32_t>& preds, double& ms) {
      preds.assign(toks.size(), 42);
      ms = 0.0;
    };
    hooks.commit_accepted = [](int, int32_t, double& ms) { ms = 0.0; };
    hooks.on_full_accept = [&](int32_t, int32_t) { full_accept_calls++; };
    strata::gate::SpeculativeGate gate(gcfg, std::move(hooks));
    auto res = gate.step_once(7, 0);
    assert(res.drafts.empty() && res.n_acc == 1 && res.next_tok == 42);
    assert(full_accept_calls == 0);
    std::printf("[PASS] test_speculative_gate_zero_draft_k_guard\n");
  }
  {
    // Kernel disk cache key determinism/sensitivity, disable flags, atomic write/read, and corruption rejection
    assert(hrx_kcache_is_disabled_val("0") && hrx_kcache_is_disabled_val("off") &&
           hrx_kcache_is_disabled_val("NONE") && hrx_kcache_is_disabled_val("false"));
    assert(!hrx_kcache_is_disabled_val("/tmp/strata_kcache") && !hrx_kcache_is_disabled_val(""));

    const uint8_t src_a[] = "kernel.def @foo() {}";
    const uint8_t src_b[] = "kernel.def @foo() { }";
    char k1[33] = {}, k2[33] = {}, k3[33] = {}, k4[33] = {}, k5[33] = {};
    hrx_kcache_make_key("0.1.0", "amdgpu-gfx1201", "foo", "cfg=1", src_a, sizeof(src_a) - 1, k1, sizeof(k1));
    hrx_kcache_make_key("0.1.0", "amdgpu-gfx1201", "@foo", "cfg=1", src_a, sizeof(src_a) - 1, k2, sizeof(k2));
    hrx_kcache_make_key("0.1.0", "amdgpu-gfx1201", "foo", "cfg=2", src_a, sizeof(src_a) - 1, k3, sizeof(k3));
    hrx_kcache_make_key("0.1.0", "amdgpu-gfx1151", "foo", "cfg=1", src_a, sizeof(src_a) - 1, k4, sizeof(k4));
    hrx_kcache_make_key("0.1.0", "amdgpu-gfx1201", "foo", "cfg=1", src_b, sizeof(src_b) - 1, k5, sizeof(k5));
    assert(std::string(k1).size() == 32);
    assert(std::string(k1) == std::string(k2));
    assert(std::string(k1) != std::string(k3));
    assert(std::string(k1) != std::string(k4));
    assert(std::string(k1) != std::string(k5));

    std::filesystem::path kdir = make_unique_test_temp_dir("strata_test_kcache_p16");
    std::error_code kec;
    std::filesystem::remove_all(kdir, kec);
    char kpath[1088] = {};
    assert(hrx_kcache_build_path(kdir.string().c_str(), k1, kpath, sizeof(kpath)) == 0);
    const uint8_t payload[] = {0x7F, 'E', 'L', 'F', 0x02, 0x01, 0x01, 0x40, 0xAB, 0xCD, 0xEF, 0x99};
    assert(hrx_kcache_write_atomic(kdir.string().c_str(), kpath, 64, 4, 2, payload, sizeof(payload)) == 0);

    uint32_t gx = 0, gy = 0, gz = 0;
    uint8_t* out_buf = nullptr;
    size_t out_sz = 0;
    assert(hrx_kcache_read(kpath, &gx, &gy, &gz, &out_buf, &out_sz) == 0);
    assert(gx == 64 && gy == 4 && gz == 2 && out_sz == sizeof(payload));
    assert(out_buf && std::memcmp(out_buf, payload, sizeof(payload)) == 0);
    std::free(out_buf);
    out_buf = nullptr;

    // Flip 1 byte in payload -> FNV-1a integrity check must reject
    {
      std::fstream f(kpath, std::ios::in | std::ios::out | std::ios::binary);
      assert(f.is_open());
      f.seekp(HRX_KCACHE_HEADER_BYTES + 2);
      char bad = 0x00;
      f.write(&bad, 1);
      f.flush();
    }
    assert(hrx_kcache_read(kpath, &gx, &gy, &gz, &out_buf, &out_sz) != 0);
    assert(out_buf == nullptr);

    std::filesystem::remove_all(kdir, kec);
    std::printf("[PASS] test_kernel_disk_cache\n");
  }
  {
    // p15 P2 regression: disk prefix cache LRU cap eviction preserves keep_path and non-.hrxkv files
    namespace fs = std::filesystem;
    fs::path d = make_unique_test_temp_dir("strata_test_kv_disk_lru_p17");
    std::error_code ec;
    fs::remove_all(d, ec);
    fs::create_directories(d, ec);
    assert(!ec);

    auto write_sized = [&](const fs::path& p, size_t n, std::chrono::seconds age_offset) {
      std::ofstream ofs(p, std::ios::binary);
      assert(ofs.is_open());
      std::string buf(n, 'x');
      ofs.write(buf.data(), (std::streamsize)buf.size());
      ofs.close();
      auto now_ft = fs::file_time_type::clock::now();
      fs::last_write_time(p, now_ft - age_offset, ec);
      assert(!ec);
    };

    fs::path oldest = d / "a_oldest.hrxkv";
    fs::path middle = d / "b_middle.hrxkv";
    fs::path newest = d / "c_newest.hrxkv";
    fs::path other  = d / "notes.txt";
    write_sized(oldest, 1024, std::chrono::seconds(300));
    write_sized(middle, 1024, std::chrono::seconds(200));
    write_sized(newest, 1024, std::chrono::seconds(10));
    write_sized(other,  4096, std::chrono::seconds(400));

    // Cap at 2100 B: oldest (1024 B) must be evicted; middle + newest (2048 B) and notes.txt must stay
    size_t evicted = strata::cache::KvPrefixCache::prune_disk_cache_dir(d, 2100, newest);
    assert(evicted == 1);
    assert(!fs::exists(oldest));
    assert(fs::exists(middle));
    assert(fs::exists(newest));
    assert(fs::exists(other));

    // Cap at 500 B with keep_path = newest: middle evicted, newest kept even though > 500 B
    size_t evicted2 = strata::cache::KvPrefixCache::prune_disk_cache_dir(d, 500, newest);
    assert(evicted2 == 1);
    assert(!fs::exists(middle));
    assert(fs::exists(newest));
    assert(fs::exists(other));

    fs::remove_all(d, ec);
    std::printf("[PASS] test_kv_prefix_disk_lru_cap\n");
  }
  {
    // p17: truncated/mismatched KV prefix blob & corrupted disk entry must fail cleanly without partial state
    namespace fs = std::filesystem;
    fs::path d = make_unique_test_temp_dir("strata_test_kv_corrupt_p17");
    std::error_code ec;
    fs::remove_all(d, ec);
    fs::create_directories(d, ec);
    assert(!ec);

    strata::cache::PrefixFingerprint env{};
    strata::cache::init_fingerprint_magic(env);
    env.model_size_bytes = 123456;
    env.model_name_hash = strata::cache::fnv64_str("test_model.gguf");
    env.arch_hash = strata::cache::fnv64_str("llama");
    env.n_layer = 2;
    env.n_kv = 2;
    env.head_dim = 64;
    env.kv_type = 0;
    env.max_seq = 128;
    env.layer_caps_hash = 999;

    std::vector<int32_t> toks = {1, 2, 3, 4};
    std::vector<uint8_t> blob(64, 0x5A);
    strata::cache::PrefixFingerprint fp = env;
    fp.valid_tokens = (uint32_t)toks.size();
    fp.tokens_hash = strata::cache::fnv64_i32_vec(toks);
    fp.blob_bytes = (uint64_t)blob.size();
    fp.blob_fnv64 = strata::cache::fnv64_bytes(blob.data(), blob.size());
    std::string written_path;
    assert(strata::cache::KvPrefixCache::write_entry_atomic(d.string(), fp, toks, blob, &written_path));
    assert(!written_path.empty());

    // Valid read must succeed first
    strata::cache::PrefixSlot ok_slot;
    std::vector<int32_t> query = {1, 2, 3, 4, 5};
    assert(strata::cache::KvPrefixCache::read_entry_verified(written_path, env, query, ok_slot));
    assert(ok_slot.kv_blob == blob);

    // Truncate file by 4 bytes -> read_entry_verified must reject cleanly
    {
      auto sz = fs::file_size(written_path, ec);
      assert(!ec && sz > 4);
      fs::resize_file(written_path, sz - 4, ec);
      assert(!ec);
    }
    strata::cache::PrefixSlot out_slot;
    assert(!strata::cache::KvPrefixCache::read_entry_verified(written_path, env, query, out_slot));

    fs::remove_all(d, ec);
    std::printf("[PASS] test_kv_prefix_corrupt_entry_rejection\n");
  }
  {
    // p18: LongRoPE mscale, partial-RoPE rope_factors_len, YaRN uniform mscale on unrotated dims & clamp guard
    using strata::dt::DenseConfig;
    DenseConfig lr;
    lr.rope_scaling_type = "longrope";
    lr.rope_scaling_factor = 32.0f;
    assert(std::abs(lr.effective_rope_scale() - 32.0f) < 1e-6f);

    // LongRoPE with partial rotation (head_dim=96, rot_dim=64 -> rot_pairs=32) and scale=32, orig_ctx=4096
    std::vector<float> fac(32, 1.0f);
    fac[0] = 2.0f;
    fac[31] = 4.0f;
    std::vector<float> cs;
    DenseConfig::compute_rope_cos_sin(cs, 6, 96, 10000.0f, 32.0f, "longrope", 4096, fac.data(), 64, 32);
    const double lr_mscale = std::sqrt(1.0 + std::log(32.0) / std::log(4096.0));
    const double ang0 = 4.0 * (1.0 / 2.0);
    assert(std::abs((double)cs[(4ULL * 48 + 0) * 2 + 0] - std::cos(ang0) * lr_mscale) < 1e-5);
    assert(std::abs((double)cs[(4ULL * 48 + 0) * 2 + 1] - std::sin(ang0) * lr_mscale) < 1e-5);
    // Unrotated pair i=32..47 must pass through unchanged as (1, 0) without mscale distortion
    assert(std::abs((double)cs[(4ULL * 48 + 32) * 2 + 0] - 1.0) < 1e-6);
    assert(std::abs((double)cs[(4ULL * 48 + 32) * 2 + 1]) < 1e-6);

    // YaRN with partial rotation (head_dim=128, rot_dim=64) + small orig_ctx clamp guard (no NaN/Inf)
    std::vector<float> cs_y;
    DenseConfig::compute_rope_cos_sin(cs_y, 4, 128, 1000000.0f, 8.0f, "yarn", 32, nullptr, 64);
    for (float v : cs_y) assert(std::isfinite(v));
    assert(std::abs((double)cs_y[(2ULL * 64 + 32) * 2 + 0] - 1.0) < 1e-6);
    assert(std::abs((double)cs_y[(2ULL * 64 + 32) * 2 + 1]) < 1e-6);

    // p21 (P1-2): LongRoPE without rope.scaling.type (factors-only) + explicit attn_factor override
    std::vector<float> cs_af;
    DenseConfig::compute_rope_cos_sin(cs_af, 4, 96, 10000.0f, 1.0f, "", 4096, fac.data(), 64, 32, 1.25f, 131072, false);
    // Prefix partial RoPE (proportional=false) uses rot_dim=64 in frequency denominator: pair 1 freq = 10000^(-2/64)
    const double phi_freq1 = std::pow(10000.0, -2.0 / 64.0);
    const double phi_ang1 = 3.0 * phi_freq1;
    assert(std::abs((double)cs_af[(3ULL * 48 + 1) * 2 + 0] - std::cos(phi_ang1) * 1.25) < 1e-5);
    assert(std::abs((double)cs_af[(3ULL * 48 + 1) * 2 + 1] - std::sin(phi_ang1) * 1.25) < 1e-5);
    assert(std::abs((double)cs_af[(3ULL * 48 + 32) * 2 + 0] - 1.0) < 1e-6);

    // p21 (P1-2): LongRoPE factors-only without attn_factor derives mscale from model_ctx_len / orig_ctx_len
    std::vector<float> cs_mctx;
    DenseConfig::compute_rope_cos_sin(cs_mctx, 4, 96, 10000.0f, 1.0f, "", 4096, fac.data(), 96, 32, 0.0f, 131072, false);
    const double expect_mscale = std::sqrt(1.0 + std::log(131072.0 / 4096.0) / std::log(4096.0));
    assert(std::abs((double)cs_mctx[(2ULL * 48 + 0) * 2 + 0] - std::cos(2.0 * 0.5) * expect_mscale) < 1e-5);

    // p21 (P1-3): layer_rope_stride separates Gemma 4 proportional (hd/2) from Phi prefix partial (rot_dim/2)
    DenseConfig phi_cfg;
    phi_cfg.arch = "phi3";
    phi_cfg.head_dim = 128;
    phi_cfg.rope_dim_count = 96;
    assert(phi_cfg.layer_rope_stride(0) == 48);
    DenseConfig g4_cfg;
    g4_cfg.arch = "gemma4";
    g4_cfg.head_dim = 512;
    g4_cfg.rope_dim_count = 128;
    assert(g4_cfg.layer_rope_stride(0) == 256);

    // Llama 3.1+ rope_freqs.weight: freq / factor with attn_factor=1.0 (no LongRoPE mscale boost)
    std::vector<float> l3_fac(64, 1.0f);
    l3_fac[0] = 1.0f;
    l3_fac[10] = 8.0f;
    std::vector<float> cs_l3;
    DenseConfig::compute_rope_cos_sin(cs_l3, 8, 128, 500000.0f, 32.0f, "llama3", 8192, l3_fac.data(), 128, 64, 1.0f, 131072, true);
    const double l3_f10 = std::pow(500000.0, -2.0 * 10.0 / 128.0) / 8.0;
    assert(std::abs((double)cs_l3[(5ULL * 64 + 10) * 2 + 0] - std::cos(5.0 * l3_f10)) < 1e-5);
    assert(std::abs((double)cs_l3[(5ULL * 64 + 10) * 2 + 1] - std::sin(5.0 * l3_f10)) < 1e-5);
    assert(std::abs((double)cs_l3[(5ULL * 64 + 0) * 2 + 0] - std::cos(5.0)) < 1e-5);

    std::printf("[PASS] test_longrope_yarn_partial_rope_fixes\n");
  }
  {
    // p21 (P1-1 / P2-1): HRXKC002 header integrity (grid corruption rejected) & file fingerprint
    namespace fs = std::filesystem;
    fs::path d = make_unique_test_temp_dir("strata_test_kcache_p21");
    std::error_code ec;
    fs::create_directories(d, ec);
    // Verify stale .tmp cleanup and max-byte LRU pruning (P2-2/3)
    {
      std::ofstream(d / "fresh.hrxkc.123.tmp", std::ios::binary) << "tmp";
      HRX_CHECK(hrx_kcache_cleanup_stale_tmp(d.string().c_str()) == 0);
      HRX_CHECK(fs::exists(d / "fresh.hrxkc.123.tmp"));
      std::ofstream(d / "stale.hrxkc.456.tmp", std::ios::binary) << "old";
      fs::last_write_time(d / "stale.hrxkc.456.tmp",
                          fs::file_time_type::clock::now() - std::chrono::minutes(10), ec);
      HRX_CHECK(!ec);
      HRX_CHECK(hrx_kcache_cleanup_stale_tmp(d.string().c_str()) == 1);
      HRX_CHECK(!fs::exists(d / "stale.hrxkc.456.tmp"));
      HRX_CHECK(fs::exists(d / "fresh.hrxkc.123.tmp"));
      fs::remove(d / "fresh.hrxkc.123.tmp", ec);
      std::ofstream(d / "a.hrxkc", std::ios::binary) << std::string(100, 'a');
      std::ofstream(d / "b.hrxkc", std::ios::binary) << std::string(100, 'b');
      std::ofstream(d / "c.hrxkc", std::ios::binary) << std::string(100, 'c');
      int pruned = hrx_kcache_prune_dir(d.string().c_str(), 210);
      HRX_CHECK(pruned == 1);
      uint64_t rem = 0;
      for (const auto& ent : fs::directory_iterator(d, ec)) {
        if (ent.path().extension() == ".hrxkc") rem += (uint64_t)ent.file_size(ec);
      }
      HRX_CHECK(rem <= 210);
      fs::remove_all(d, ec);
      fs::create_directories(d, ec);
    }
    fs::remove_all(d, ec);
    fs::create_directories(d, ec);
    assert(!ec);

    char key[33] = {};
    const uint8_t src[] = "kernel @demo {}";
    hrx_kcache_make_key("0.3.0|kcache-v2|loomc=100:1", "gfx1201", "@demo", "cfg", src, sizeof(src) - 1, key, sizeof(key));
    char kpath[1088] = {};
    assert(hrx_kcache_build_path(d.string().c_str(), key, kpath, sizeof(kpath)) == 0);
    const uint8_t payload[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    assert(hrx_kcache_write_atomic(d.string().c_str(), kpath, 64, 1, 1, payload, sizeof(payload)) == 0);

    // Zero grid rejected on write
    assert(hrx_kcache_write_atomic(d.string().c_str(), kpath, 0, 1, 1, payload, sizeof(payload)) != 0);

    // Corrupting gx byte in header (offset 8) must fail checksum validation
    {
      std::fstream f(kpath, std::ios::in | std::ios::out | std::ios::binary);
      assert(f.is_open());
      f.seekp(8);
      char bad = 12;
      f.write(&bad, 1);
      f.close();
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    uint8_t* out_buf = nullptr;
    size_t out_sz = 0;
    assert(hrx_kcache_read(kpath, &gx, &gy, &gz, &out_buf, &out_sz) != 0);
    assert(out_buf == nullptr);

    char fp[64] = {};
    hrx_kcache_file_fingerprint(kpath, fp, sizeof(fp));
    assert(std::string(fp).find(':') != std::string::npos);

    fs::remove_all(d, ec);
    std::printf("[PASS] test_kcache_v2_header_integrity_and_fingerprint\n");
  }
  {
    // Fast decode norm only for uniform trip counts that fit workgroup memory; never for a vocab-sized dim.
    using Eng = strata::dt::DenseTransformerEngine;
    for (uint32_t d : {256u, 2560u, 5376u, 6656u, 8192u}) assert(Eng::use_fast_fused_norm(d, true));
    for (uint32_t d : {0u, 128u, 1152u, 6688u, 8448u, 202048u}) assert(!Eng::use_fast_fused_norm(d, true));
    assert(!Eng::use_fast_fused_norm(6656u, false));
    using std::string;
    const string plain = "dense_decode_norm.loom", g12 = "dense_decode_norm_gfx12.loom";
    assert(Eng::fast_norm_module(true, nullptr, nullptr) == g12 && Eng::fast_norm_module(true, "", "") == g12);
    assert(Eng::fast_norm_module(false, nullptr, nullptr) == plain && Eng::fast_norm_module(false, "2", nullptr) == plain);
    assert(Eng::fast_norm_module(true, nullptr, "0") == plain && Eng::fast_norm_module(true, nullptr, "32") == g12);
    assert(Eng::fast_norm_module(true, "1", nullptr) == plain && Eng::fast_norm_module(true, "2", "0") == g12);
    // Fast split attention: gfx12, F16 KV, 128-wide heads, at least 16 slots; by default only with the KV cache in VRAM.
    assert(Eng::use_fast_split_attn(true, true, 128, 4096, true, nullptr) && Eng::use_fast_split_attn(true, true, 128, 16, true, ""));
    assert(!Eng::use_fast_split_attn(true, true, 128, 4096, false, nullptr) && Eng::use_fast_split_attn(true, true, 128, 4096, false, "1"));
    assert(!Eng::use_fast_split_attn(true, true, 128, 4096, true, "0") && !Eng::use_fast_split_attn(false, true, 128, 4096, true, "1"));
    assert(!Eng::use_fast_split_attn(true, false, 128, 4096, true, "1") && !Eng::use_fast_split_attn(true, true, 64, 4096, true, "1"));
    assert(!Eng::use_fast_split_attn(true, true, 128, 15, true, "1"));
    std::printf("[PASS] test_fast_fused_norm_selection\n");
  }
  {
    // Embedding rows (cache hit / miss / off) equal a plain fseek + fread + decode + norm of the same file, and the
    // queued step hands exactly those bytes and the position to the device while the caller does other work.
    using namespace strata::dt;
    namespace fs = std::filesystem;
    const uint32_t E = 6656, rows = 2100, pad = 96;
    for (uint32_t type : {12u, 14u}) {
      uint64_t rb = 0;
      assert(dt_row_bytes(type, E, rb));
      std::vector<uint8_t> file((size_t)(pad + rb * rows));
      uint32_t s = 12345u + type;
      for (auto& b : file) { s = s * 1664525u + 1013904223u; b = (uint8_t)(s >> 24); }
      const size_t bb = dt_type_block_bytes(type), dpos = (type == 14u) ? 208 : 0;
      for (size_t o = pad; o < file.size(); o += bb) {  // finite scales
        file[o + dpos + 1] = 0x14;
        if (type == 12u) file[o + 3] = 0x15;
      }
      fs::path p = make_unique_test_temp_dir(("strata_test_embed_p27_" + std::to_string(type)).c_str());
      FILE* w = std::fopen(p.string().c_str(), "wb");
      assert(w && std::fwrite(file.data(), 1, file.size(), w) == file.size());
      std::fclose(w);
      FILE* fp = std::fopen(p.string().c_str(), "rb");
      assert(fp);
      for (int cache : {1, 0}) {
        DenseTransformerEngine eng;
        eng.cfg.arch = "muse-glimmer";
        eng.cfg.n_embd = E;
        eng.cfg.rms_eps = 1e-5f;
        eng.model_fp = fp;
        eng.model_file_size = file.size();
        eng.data_offset = 32;
        eng.embed_cache_env = cache;
        DenseTensorDesc td;
        td.dims = {E, rows};
        td.type = type;
        td.offset = pad - 32;
        td.nbytes = rb * rows;
        eng.tmeta["token_embd.weight"] = td;
        auto ref = [&](int32_t tok, bool norm) {
          std::vector<float> r(E);
          assert(decode_quant_row_f32(type, file.data() + pad + (size_t)tok * rb, (size_t)rb, E, r.data()));
          if (norm) {
            double ss = 0.0;
            for (float v : r) ss += (double)v * (double)v;
            float inv = (float)(1.0 / std::sqrt(ss / (double)E + (double)eng.cfg.rms_eps));
            for (float& v : r) v *= inv;
          }
          return r;
        };
        auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
          return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        std::vector<float> row;
        // 1029 collides with 5 in the direct-mapped cache; the repeats are hits.
        for (int32_t tok : {5, 5, 1029, 5, 0, 2099, 2099}) {
          for (bool norm : {true, false, true}) {
            eng.read_embed_row_raw(tok, row, norm);
            assert(same(row, ref(tok, norm)));
          }
        }

        assert(!eng.forward_token_begin(5, 0));  // no recorded graph: caller falls back to forward_token
        hrx_hal_cmdbuf_t cmd{};
        eng.full_cmd = &cmd;
        assert(!eng.forward_token_begin(-1, 0) && !eng.forward_token_begin((int32_t)rows, 0));
        g_io = FakeIo{};
        int32_t pos = 7;
        for (int32_t tok : {5, 1029, 1029, 2099}) {
          assert(eng.forward_token_begin(tok, pos) && g_io.in_flight);
          double us = 0.0;
          assert(eng.forward_token_finish(&us) == pos + 1000 && us == 42.0);
          assert(!g_io.in_flight && g_io.pos == pos && same(g_io.x, ref(tok, true)));
          ++pos;
        }
        assert(eng.forward_token(3, 20) == 1020 && same(g_io.x, ref(3, true)));
        assert(g_io.submits == 5 && g_io.waits == 5);
        eng.forward_token_abandon();  // nothing queued: no-op
        assert(g_io.waits == 5 && eng.forward_token_begin(4, 21));
        eng.forward_token_abandon();
        assert(!g_io.in_flight && g_io.waits == 6);
        g_io.fail_submit = true;  // reported by forward_token_finish, not here
        assert(eng.forward_token_begin(4, 22) && eng.io_submit_failed && !g_io.in_flight);
        eng.full_cmd = nullptr;
      }
      std::fclose(fp);
      std::error_code ec;
      fs::remove(p, ec);
    }
    std::printf("[PASS] test_embed_row_and_queued_decode_step\n");
  }
  {
    assert(strata::dt::is_dense_arch("qwen2vl"));
    strata::dt::DenseConfig qvl;
    qvl.arch = "qwen2vl";
    assert(qvl.use_rope_neox());
    assert(qvl.layer_rope_mode(0) == 1);
    assert(strata::dt::resolve_split_second_shard_name("Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf") ==
           "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf");
    assert(strata::dt::resolve_split_second_shard_name("model-00001-of-00003.gguf") ==
           "model-00002-of-00003.gguf");
    assert(strata::dt::resolve_split_second_shard_name("model-00001-of-00001.gguf").empty());
    assert(strata::dt::resolve_split_second_shard_name("model-00002-of-00002.gguf").empty());
    assert(strata::dt::resolve_split_second_shard_name("model.gguf").empty());
    assert(strata::dt::resolve_split_second_shard_name("model-00001-of-abcde.gguf").empty());
    std::printf("[PASS] test_qwen2vl_and_split_shard_helper\n");
  }
  std::printf("ALL OFFLINE CORE TESTS PASSED\n");
  return 0;
}
