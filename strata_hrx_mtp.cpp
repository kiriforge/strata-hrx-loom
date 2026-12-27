// Phase 8: Full End-to-End Windows Native HRX-Loom Engine for Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL.gguf
// Directly reads GGUF + PLE ngram-Q8_0.gguf with zero format conversion.
// Executes all 40 layers (HC + PLE blk.1 + 30 GDN + 10 QSA + 40 MoE Top-8 + Shared Q8_0 + Q6_K LM Head)
// in a single pre-recorded reusable HRX HAL command buffer per token.

#include "hrx_hal_runtime.h"
#include "speculative_gate.hpp"
#include "dense_transformer.hpp"
#include "vision_mmproj.hpp"
#include "dflash_drafter.hpp"
#include "adaptive_spec_controller.hpp"
#include "slru_moe_cache.hpp"
#include "suffix_drafter.hpp"
#include "draft_vocab_map.hpp"
#include "mtp_shortlist.hpp"
#include "stream_text_filter.hpp"
#include "repack_r4.hpp"
#include "ggml_quant_tables_all.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <io.h>
#include <windows.h>
#include <shellapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#define HRX_PREFETCH_T0(ptr) _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0)
#elif defined(__GNUC__) || defined(__clang__)
#define HRX_PREFETCH_T0(ptr) __builtin_prefetch((ptr), 0, 3)
#else
#define HRX_PREFETCH_T0(ptr) ((void)(ptr))
#endif

#ifndef STRATA_HRX_VERSION
#define STRATA_HRX_VERSION "0.3.1"
#endif

namespace {

static int hrx_fseek64(FILE* fp, int64_t offset, int origin) {
#ifdef _WIN32
  return _fseeki64(fp, offset, origin);
#else
  return fseeko(fp, (off_t)offset, origin);
#endif
}

static int64_t hrx_ftell64(FILE* fp) {
#ifdef _WIN32
  return (int64_t)_ftelli64(fp);
#else
  return (int64_t)ftello(fp);
#endif
}

#ifdef _WIN32
static std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return {};
  int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
  if (n <= 0) return {};
  std::wstring w((size_t)n, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
  return w;
}

static std::string wide_to_utf8(const wchar_t* ws) {
  if (!ws || ws[0] == L'\0') return {};
  int n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
  if (n <= 1) return {};
  std::string out((size_t)(n - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), n - 1, nullptr, nullptr);
  return out;
}

static std::vector<std::string> get_utf8_args(int argc, char** argv) {
  int wargc = 0;
  LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
  std::vector<std::string> args;
  if (wargv && wargc > 0) {
    args.reserve((size_t)wargc);
    for (int i = 0; i < wargc; ++i) args.push_back(wide_to_utf8(wargv[i]));
    LocalFree(wargv);
  } else {
    args.reserve((size_t)argc);
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
  }
  return args;
}
#else
static std::vector<std::string> get_utf8_args(int argc, char** argv) {
  std::vector<std::string> args;
  args.reserve((size_t)argc);
  for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
  return args;
}
#endif

static FILE* hrx_fopen_utf8(const std::string& path, const char* mode) {
#ifdef _WIN32
  std::wstring wp = utf8_to_wide(path);
  std::wstring wm = utf8_to_wide(mode);
  if (wp.empty() || wm.empty()) return nullptr;
  return _wfopen(wp.c_str(), wm.c_str());
#else
  return std::fopen(path.c_str(), mode);
#endif
}

static bool read_utf8_text_file(const std::string& path, std::string& out) {
  FILE* fp = hrx_fopen_utf8(path, "rb");
  if (!fp) return false;
  if (hrx_fseek64(fp, 0, SEEK_END) != 0) { std::fclose(fp); return false; }
  int64_t sz = hrx_ftell64(fp);
  if (sz < 0 || sz > (int64_t)(16 * 1024 * 1024)) { std::fclose(fp); return false; }
  if (hrx_fseek64(fp, 0, SEEK_SET) != 0) { std::fclose(fp); return false; }
  out.resize((size_t)sz);
  if (sz > 0 && std::fread(out.data(), 1, (size_t)sz, fp) != (size_t)sz) {
    std::fclose(fp);
    return false;
  }
  std::fclose(fp);
  // Strip optional UTF-8 BOM
  if (out.size() >= 3 && (unsigned char)out[0] == 0xEF &&
      (unsigned char)out[1] == 0xBB && (unsigned char)out[2] == 0xBF) {
    out.erase(0, 3);
  }
  return true;
}

static bool is_ngram_auto_str(const std::string& s) {
  if (s.empty()) return true;
  if (s.size() != 4) return false;
  return std::tolower((unsigned char)s[0]) == 'a' &&
         std::tolower((unsigned char)s[1]) == 'u' &&
         std::tolower((unsigned char)s[2]) == 't' &&
         std::tolower((unsigned char)s[3]) == 'o';
}

static bool mul_u64_overflow(uint64_t a, uint64_t b, uint64_t& out) {
  if (a != 0 && b > UINT64_MAX / a) return true;
  out = a * b;
  return false;
}

static bool add_u64_overflow(uint64_t a, uint64_t b, uint64_t& out) {
  if (b > UINT64_MAX - a) return true;
  out = a + b;
  return false;
}

static std::string json_unescape_str(const std::string& src, size_t& i) {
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
              cp = 0xFFFDu; // Lone high surrogate
            }
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu; // Lone low surrogate
          }
          append_utf8(out, cp);
        } else {
          // Consume up to 4 malformed hex chars without eating the closing quote.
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

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static float fp16_to_f32(uint16_t h) {
  uint32_t s = (uint32_t)(h >> 15) << 31;
  uint32_t e = (h >> 10) & 31u;
  uint32_t m = h & 1023u;
  uint32_t f;
  if (e == 0) {
    if (m == 0) f = s;
    else {
      e = 1;
      while ((m & 1024u) == 0) { m <<= 1; e--; }
      m &= 1023u;
      f = s | ((e + 112u) << 23) | (m << 13);
    }
  } else if (e == 31) {
    f = s | 0x7f800000u | (m << 13);
  } else {
    f = s | ((e + 112u) << 23) | (m << 13);
  }
  float out;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

// GGML type IDs
enum GgmlType : uint32_t {
  GGML_F32 = 0,
  GGML_F16 = 1,
  GGML_Q4_0 = 2,
  GGML_Q4_1 = 3,
  GGML_Q5_0 = 6,
  GGML_Q5_1 = 7,
  GGML_Q8_0 = 8,
  GGML_Q2_K = 10,
  GGML_Q3_K = 11,
  GGML_Q4_K = 12,
  GGML_Q5_K = 13,
  GGML_Q6_K = 14,
  GGML_IQ2_XXS = 16,
  GGML_IQ2_XS = 17,
  GGML_IQ3_XXS = 18,
  GGML_IQ1_S = 19,
  GGML_IQ4_NL = 20,
  GGML_IQ3_S = 21,
  GGML_IQ2_S = 22,
  GGML_IQ4_XS = 23,
  GGML_IQ1_M = 29,
  GGML_BF16 = 30,
  GGML_MXFP4 = 39,
};

static const char* ggml_type_name(uint32_t t) {
  switch (t) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 6: return "Q5_0";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 9: return "Q8_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 15: return "Q8_K";
    case 16: return "IQ2_XXS";
    case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS";
    case 19: return "IQ1_S";
    case 20: return "IQ4_NL";
    case 21: return "IQ3_S";
    case 22: return "IQ2_S";
    case 23: return "IQ4_XS";
    case 29: return "IQ1_M";
    case 30: return "BF16";
    case 39: return "MXFP4";
    default: return "UNKNOWN";
  }
}

static size_t ggml_type_block_elems(uint32_t t) {
  switch (t) {
    case GGML_F32: case GGML_F16: case GGML_BF16: return 1;
    case GGML_Q4_0: case GGML_Q4_1: case GGML_Q5_0: case GGML_Q5_1: case GGML_Q8_0: case GGML_IQ4_NL: case GGML_MXFP4: return 32;
    case GGML_Q2_K: case GGML_Q3_K: case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
    case GGML_IQ2_XXS: case GGML_IQ2_XS: case GGML_IQ3_XXS:
    case GGML_IQ1_S: case GGML_IQ1_M: case GGML_IQ3_S: case GGML_IQ2_S: case GGML_IQ4_XS: return 256;
    default: return 0;
  }
}

static size_t ggml_type_block_bytes(uint32_t t) {
  switch (t) {
    case GGML_F32: return 4;
    case GGML_F16: case GGML_BF16: return 2;
    case GGML_Q4_0: return 18;
    case GGML_Q4_1: return 20;
    case GGML_Q5_0: return 22;
    case GGML_Q5_1: return 24;
    case GGML_Q8_0: return 34;
    case GGML_IQ4_NL: return 18;
    case GGML_Q2_K: return 84;
    case GGML_Q3_K: return 110;
    case GGML_Q4_K: return 144;
    case GGML_Q5_K: return 176;
    case GGML_Q6_K: return 210;
    case GGML_IQ2_XXS: return 66;
    case GGML_IQ2_XS: return 74;
    case GGML_IQ3_XXS: return 98;
    case GGML_IQ1_S: return 50;
    case GGML_IQ1_M: return 56;
    case GGML_IQ3_S: return 110;
    case GGML_IQ2_S: return 82;
    case GGML_IQ4_XS: return 136;
    case GGML_MXFP4: return 17;
    default: return 0;
  }
}

struct GgufTensorInfo {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t type = 0;
  uint64_t offset = 0;
  uint64_t nbytes = 0;
};

struct GgufFile {
  FILE* fp = nullptr;
  uint64_t file_size = 0;
  uint64_t data_offset = 0;
  uint64_t alignment = 32;
  std::unordered_map<std::string, GgufTensorInfo> tensors;
  std::vector<std::string> vocab;
  std::unordered_map<std::string, int32_t> token_to_id;
  std::vector<int32_t> token_types;
  std::unordered_map<std::string, int32_t> merge_ranks;
  std::vector<std::pair<std::string, int32_t>> special_tokens;
  uint64_t ple_mult[3] = {0, 0, 0};
  uint64_t ple_offsets[16] = {};
  uint64_t ple_vocab[16] = {};
  int32_t ple_eos = 248044;
  int32_t tok_eos = 248046;
  int32_t tok_im_end = -1;
  int32_t tok_im_start = -1;
  std::string arch;
  uint32_t meta_n_layer = 0;
  uint32_t meta_n_embd = 0;
  uint32_t meta_n_ff = 0;
  std::vector<uint32_t> meta_n_ff_per_layer;
  uint32_t meta_n_head = 0;
  uint32_t meta_n_head_kv = 0;
  std::vector<uint32_t> meta_n_head_kv_per_layer;
  uint32_t meta_key_len = 0;
  uint32_t meta_key_len_swa = 0;
  uint32_t meta_val_len = 0;
  uint32_t meta_shared_kv_layers = 0;
  float meta_rope_freq_base_swa = 0.0f;
  uint32_t meta_rope_dim_count = 0;
  uint32_t meta_rope_dim_count_swa = 0;
  uint32_t meta_ple_dim = 0;
  uint32_t meta_n_expert = 0;
  uint32_t meta_n_expert_used = 0;
  uint32_t meta_n_ff_exp = 0;
  int meta_norm_top_k_prob = -1;
  uint32_t meta_ctx_len = 0;
  uint32_t meta_swa_window = 0;
  float meta_rms_eps = 1e-5f;
  float meta_rope_freq_base = 10000.0f;
  float meta_rope_scaling_factor = 1.0f;
  std::string meta_rope_scaling_type;
  float meta_attn_softcap = 0.0f;
  float meta_final_softcap = 0.0f;
  float meta_query_pre_attn_scalar = 0.0f;
  float meta_logit_scale = 0.0f;
  float meta_embedding_scale = 0.0f;
  float meta_residual_scale = 0.0f;
  float meta_attention_scale = 0.0f;
  uint32_t meta_rope_orig_ctx_len = 0;
  float meta_rope_attn_factor = 0.0f;
  std::vector<uint8_t> meta_swa_pattern;
  std::string tok_model;
  std::string tok_pre;
  std::vector<float> tok_scores;
  int32_t tok_bos = -1;
  bool tok_add_bos = false;
  bool tok_add_space_prefix = false;
  int32_t tok_end_of_turn = -1;
  int32_t tok_eot_id = -1;
  int32_t tok_eot = -1;
  int32_t tok_eom = -1;
  strata::dt::SentencePieceTokenizer sp_tok;

  ~GgufFile() { if (fp) std::fclose(fp); }

  template <typename T>
  bool read_pod(T& v) { return std::fread(&v, sizeof(T), 1, fp) == 1; }

  bool read_str(std::string& s) {
    uint64_t len = 0;
    if (!read_pod(len)) return false;
    if (len > 64ULL * 1024 * 1024) return false;
    s.resize((size_t)len);
    if (len > 0 && std::fread(s.data(), 1, (size_t)len, fp) != (size_t)len) return false;
    return true;
  }

  bool skip_val(uint32_t vt) {
    switch (vt) {
      case 0: case 1: case 7: return hrx_fseek64(fp, 1, SEEK_CUR) == 0;
      case 2: case 3: return hrx_fseek64(fp, 2, SEEK_CUR) == 0;
      case 4: case 5: case 6: return hrx_fseek64(fp, 4, SEEK_CUR) == 0;
      case 10: case 11: case 12: return hrx_fseek64(fp, 8, SEEK_CUR) == 0;
      case 8: { std::string tmp; return read_str(tmp); }
      case 9: {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!read_pod(et) || !read_pod(cnt)) return false;
        if (cnt > 16ULL * 1024 * 1024) return false;
        if (et == 8) {
          for (uint64_t i = 0; i < cnt; ++i) { std::string tmp; if (!read_str(tmp)) return false; }
          return true;
        }
        size_t sz = (et == 0 || et == 1 || et == 7) ? 1 : (et == 2 || et == 3) ? 2 : (et == 4 || et == 5 || et == 6) ? 4 : 8;
        uint64_t skip_bytes = 0;
        if (mul_u64_overflow((uint64_t)sz, cnt, skip_bytes) || skip_bytes > (uint64_t)INT64_MAX) return false;
        return hrx_fseek64(fp, (int64_t)skip_bytes, SEEK_CUR) == 0;
      }
      default: return false;
    }
  }

  bool read_u64_array(uint64_t* dst, size_t expected) {
    uint32_t et = 0; uint64_t cnt = 0;
    if (!read_pod(et) || !read_pod(cnt)) return false;
    if (cnt > 16ULL * 1024 * 1024) return false;
    for (uint64_t i = 0; i < cnt; ++i) {
      uint64_t val = 0;
      if (et == 10) { if (!read_pod(val)) return false; }
      else if (et == 11) { int64_t sv = 0; if (!read_pod(sv)) return false; val = (uint64_t)sv; }
      else if (et == 4) { uint32_t uv = 0; if (!read_pod(uv)) return false; val = uv; }
      else if (et == 5) { int32_t sv = 0; if (!read_pod(sv)) return false; val = (uint64_t)sv; }
      else return false;
      if (i < expected) dst[i] = val;
    }
    return true;
  }

  bool open(const std::string& path, bool load_vocab) {
    fp = hrx_fopen_utf8(path, "rb");
    if (!fp) return false;
    if (hrx_fseek64(fp, 0, SEEK_END) != 0) return false;
    int64_t fsz = hrx_ftell64(fp);
    if (fsz <= 0) return false;
    file_size = (uint64_t)fsz;
    if (hrx_fseek64(fp, 0, SEEK_SET) != 0) return false;
    char magic[4];
    uint32_t ver = 0;
    uint64_t nt = 0, nkv = 0;
    if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) return false;
    if (!read_pod(ver) || !read_pod(nt) || !read_pod(nkv)) return false;
    if (nt > 1000000ULL || nkv > 1000000ULL) return false;
    for (uint64_t i = 0; i < nkv; ++i) {
      std::string k;
      uint32_t vt = 0;
      if (!read_str(k) || !read_pod(vt)) return false;
      if (k == "general.alignment" && (vt == 4 || vt == 10)) {
        if (vt == 4) { uint32_t a = 32; if (!read_pod(a)) return false; alignment = a; }
        else { if (!read_pod(alignment)) return false; }
        if (alignment == 0) return false;
      } else if (k == "qwen4exp.ple.layer_multipliers" && vt == 9) {
        if (!read_u64_array(ple_mult, 3)) return false;
      } else if (k == "qwen4exp.ple.head_offsets" && vt == 9) {
        if (!read_u64_array(ple_offsets, 16)) return false;
      } else if (k == "qwen4exp.ple.head_vocab_sizes" && vt == 9) {
        if (!read_u64_array(ple_vocab, 16)) return false;
      } else if (k == "qwen4exp.ple.eos_token_id" && (vt == 4 || vt == 5)) {
        if (!read_pod(ple_eos)) return false;
      } else if (k == "tokenizer.ggml.eos_token_id" && (vt == 4 || vt == 5)) {
        if (!read_pod(tok_eos)) return false;
      } else if (k == "tokenizer.ggml.bos_token_id" && (vt == 4 || vt == 5)) {
        if (!read_pod(tok_bos)) return false;
      } else if (k == "tokenizer.ggml.add_bos_token" && vt == 7) {
        uint8_t b = 0; if (!read_pod(b)) return false; tok_add_bos = (b != 0);
      } else if (k == "tokenizer.ggml.add_space_prefix" && vt == 7) {
        uint8_t b = 0; if (!read_pod(b)) return false; tok_add_space_prefix = (b != 0);
      } else if (k == "tokenizer.ggml.model" && vt == 8) {
        if (!read_str(tok_model)) return false;
      } else if (k == "tokenizer.ggml.pre" && vt == 8) {
        if (!read_str(tok_pre)) return false;
      } else if (k == "tokenizer.ggml.eot_token_id" && (vt == 4 || vt == 5)) {
        if (!read_pod(tok_eot)) return false;
      } else if (k == "general.architecture" && vt == 8) {
        if (!read_str(arch)) return false;
      } else if (k.size() > 12 && k.compare(k.size() - 12, 12, ".block_count") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_n_layer)) return false;
      } else if (k.size() > 17 && k.compare(k.size() - 17, 17, ".embedding_length") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_n_embd)) return false;
      } else if (k.size() > 20 && k.compare(k.size() - 20, 20, ".feed_forward_length") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_n_ff)) return false;
      } else if (k.size() > 20 && k.compare(k.size() - 20, 20, ".feed_forward_length") == 0 && vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!read_pod(et) || !read_pod(cnt) || cnt > 4096) return false;
        meta_n_ff_per_layer.resize((size_t)cnt, 0);
        uint32_t max_ff = 0;
        for (uint64_t j = 0; j < cnt; ++j) {
          if (et == 4 || et == 5) {
            uint32_t v = 0; if (!read_pod(v)) return false;
            meta_n_ff_per_layer[(size_t)j] = v;
            if (v > max_ff) max_ff = v;
          } else {
            return false;
          }
        }
        if (max_ff > 0) meta_n_ff = max_ff;
      } else if (k.size() > 21 && k.compare(k.size() - 21, 21, ".attention.head_count") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_n_head)) return false;
      } else if (k.size() > 24 && k.compare(k.size() - 24, 24, ".attention.head_count_kv") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_n_head_kv)) return false;
      } else if (k.size() > 24 && k.compare(k.size() - 24, 24, ".attention.head_count_kv") == 0 && vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!read_pod(et) || !read_pod(cnt) || cnt > 4096) return false;
        meta_n_head_kv_per_layer.resize((size_t)cnt, 0);
        uint32_t max_kv = 0;
        for (uint64_t j = 0; j < cnt; ++j) {
          if (et == 4 || et == 5) {
            uint32_t v = 0; if (!read_pod(v)) return false;
            meta_n_head_kv_per_layer[(size_t)j] = v;
            if (v > max_kv) max_kv = v;
          } else {
            return false;
          }
        }
        if (max_kv > 0) meta_n_head_kv = max_kv;
      } else if (k.size() > 25 && k.compare(k.size() - 25, 25, ".attention.key_length_swa") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_key_len_swa)) return false;
      } else if (k.size() > 27 && k.compare(k.size() - 27, 27, ".attention.shared_kv_layers") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_shared_kv_layers)) return false;
      } else if (k.size() > 21 && k.compare(k.size() - 21, 21, ".attention.key_length") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_key_len)) return false;
      } else if (k.size() > 23 && k.compare(k.size() - 23, 23, ".attention.value_length") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_val_len)) return false;
      } else if (k.size() > 25 && k.compare(k.size() - 25, 25, ".attention.sliding_window") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_swa_window)) return false;
      } else if (k.size() > 33 && k.compare(k.size() - 33, 33, ".attention.sliding_window_pattern") == 0 && vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!read_pod(et) || !read_pod(cnt) || cnt > 4096) return false;
        meta_swa_pattern.resize((size_t)cnt, 0);
        for (uint64_t j = 0; j < cnt; ++j) {
          if (et == 7 || et == 0 || et == 1) {
            uint8_t b = 0; if (!read_pod(b)) return false;
            meta_swa_pattern[(size_t)j] = (b != 0) ? 1 : 0;
          } else if (et == 4 || et == 5) {
            uint32_t u = 0; if (!read_pod(u)) return false;
            meta_swa_pattern[(size_t)j] = (u != 0) ? 1 : 0;
          } else {
            return false;
          }
        }
      } else if (k.size() > 12 && k.compare(k.size() - 12, 12, ".logit_scale") == 0 && vt == 6) {
        if (!read_pod(meta_logit_scale)) return false;
      } else if (k.size() > 16 && k.compare(k.size() - 16, 16, ".embedding_scale") == 0 && vt == 6) {
        if (!read_pod(meta_embedding_scale)) return false;
      } else if (k.size() > 15 && k.compare(k.size() - 15, 15, ".residual_scale") == 0 && vt == 6) {
        if (!read_pod(meta_residual_scale)) return false;
      } else if (k.size() > 16 && k.compare(k.size() - 16, 16, ".attention.scale") == 0 && vt == 6) {
        if (!read_pod(meta_attention_scale)) return false;
      } else if (k.size() > 37 && k.compare(k.size() - 37, 37, ".rope.scaling.original_context_length") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_rope_orig_ctx_len)) return false;
      } else if (k.size() > 33 && k.compare(k.size() - 33, 33, ".attention.layer_norm_rms_epsilon") == 0 && vt == 6) {
        if (!read_pod(meta_rms_eps)) return false;
      } else if (k.size() > 19 && k.compare(k.size() - 19, 19, ".rope.freq_base_swa") == 0 && vt == 6) {
        if (!read_pod(meta_rope_freq_base_swa)) return false;
      } else if (k.size() > 25 && k.compare(k.size() - 25, 25, ".rope.dimension_count_swa") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_rope_dim_count_swa)) return false;
      } else if (k.size() > 21 && k.compare(k.size() - 21, 21, ".rope.dimension_count") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_rope_dim_count)) return false;
      } else if (k.size() > 33 && k.compare(k.size() - 33, 33, ".embedding_length_per_layer_input") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_ple_dim)) return false;
      } else if (k.size() > 15 && k.compare(k.size() - 15, 15, ".rope.freq_base") == 0 && vt == 6) {
        if (!read_pod(meta_rope_freq_base)) return false;
      } else if (k.size() > 18 && k.compare(k.size() - 18, 18, ".rope.scaling.type") == 0 && vt == 8) {
        if (!read_str(meta_rope_scaling_type)) return false;
      } else if (k.size() > 20 && k.compare(k.size() - 20, 20, ".rope.scaling.factor") == 0 && vt == 6) {
        if (!read_pod(meta_rope_scaling_factor)) return false;
      } else if (k.size() > 25 && k.compare(k.size() - 25, 25, ".rope.scaling.attn_factor") == 0 && vt == 6) {
        if (!read_pod(meta_rope_attn_factor)) return false;
      } else if (k.size() > 23 && k.compare(k.size() - 23, 23, ".attn_logit_softcapping") == 0 && vt == 6) {
        if (!read_pod(meta_attn_softcap)) return false;
      } else if (k.size() > 24 && k.compare(k.size() - 24, 24, ".final_logit_softcapping") == 0 && vt == 6) {
        if (!read_pod(meta_final_softcap)) return false;
      } else if (k.size() > 22 && k.compare(k.size() - 22, 22, ".query_pre_attn_scalar") == 0 && vt == 6) {
        if (!read_pod(meta_query_pre_attn_scalar)) return false;
      } else if (k.size() > 13 && k.compare(k.size() - 13, 13, ".expert_count") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_n_expert)) return false;
      } else if (k.size() > 18 && k.compare(k.size() - 18, 18, ".expert_used_count") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_n_expert_used)) return false;
      } else if (k.size() > 27 && k.compare(k.size() - 27, 27, ".expert_feed_forward_length") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_n_ff_exp)) return false;
      } else if (k.size() > 16 && k.compare(k.size() - 16, 16, ".norm_top_k_prob") == 0 && (vt == 7 || vt == 4 || vt == 5)) {
        if (vt == 7) {
          uint8_t b = 0;
          if (!read_pod(b)) return false;
          meta_norm_top_k_prob = b ? 1 : 0;
        } else {
          uint32_t v = 0;
          if (!read_pod(v)) return false;
          meta_norm_top_k_prob = v ? 1 : 0;
        }
      } else if (k.size() > 15 && k.compare(k.size() - 15, 15, ".context_length") == 0 && (vt == 4 || vt == 5)) {
        if (!read_pod(meta_ctx_len)) return false;
      } else if (load_vocab && k == "tokenizer.ggml.scores" && vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!read_pod(et) || !read_pod(cnt) || cnt > 4ULL * 1024 * 1024) return false;
        if (et == 6) {
          tok_scores.resize((size_t)cnt);
          for (uint64_t j = 0; j < cnt; ++j) {
            if (!read_pod(tok_scores[(size_t)j])) return false;
          }
        } else {
          size_t sz = (et == 0 || et == 1 || et == 7) ? 1 : (et == 2 || et == 3) ? 2 : (et == 4 || et == 5) ? 4 : 8;
          uint64_t skip_bytes = 0;
          if (mul_u64_overflow((uint64_t)sz, cnt, skip_bytes) || skip_bytes > (uint64_t)INT64_MAX) return false;
          if (hrx_fseek64(fp, (int64_t)skip_bytes, SEEK_CUR) != 0) return false;
        }
      } else if (load_vocab && k == "tokenizer.ggml.tokens" && vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!read_pod(et) || !read_pod(cnt) || et != 8 || cnt > 4ULL * 1024 * 1024) return false;
        vocab.resize((size_t)cnt);
        token_to_id.reserve((size_t)cnt);
        for (uint64_t j = 0; j < cnt; ++j) {
          if (!read_str(vocab[(size_t)j])) return false;
          token_to_id[vocab[(size_t)j]] = (int32_t)j;
        }
        auto it_end = token_to_id.find("<|im_end|>");
        if (it_end != token_to_id.end()) tok_im_end = it_end->second;
        auto it_st = token_to_id.find("<|im_start|>");
        if (it_st != token_to_id.end()) tok_im_start = it_st->second;
        auto it_eot = token_to_id.find("<end_of_turn>");
        if (it_eot != token_to_id.end()) tok_end_of_turn = it_eot->second;
        auto it_leot = token_to_id.find("<|eot_id|>");
        if (it_leot != token_to_id.end()) tok_eot_id = it_leot->second;
        auto it_meot = token_to_id.find("<|eot|>");
        if (it_meot != token_to_id.end() && tok_eot < 0) tok_eot = it_meot->second;
        auto it_meom = token_to_id.find("<|eom|>");
        if (it_meom != token_to_id.end()) tok_eom = it_meom->second;
      } else if (load_vocab && k == "tokenizer.ggml.token_type" && vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!read_pod(et) || !read_pod(cnt) || cnt > 4ULL * 1024 * 1024) return false;
        if (et == 5 || et == 4) {
          token_types.resize((size_t)cnt);
          for (uint64_t j = 0; j < cnt; ++j) {
            int32_t tv = 0;
            if (!read_pod(tv)) return false;
            token_types[(size_t)j] = tv;
          }
        } else {
          size_t sz = (et == 0 || et == 1 || et == 7) ? 1 : (et == 2 || et == 3) ? 2 : 8;
          uint64_t skip_bytes = 0;
          if (mul_u64_overflow((uint64_t)sz, cnt, skip_bytes) || skip_bytes > (uint64_t)INT64_MAX) return false;
          if (hrx_fseek64(fp, (int64_t)skip_bytes, SEEK_CUR) != 0) return false;
        }
      } else if (load_vocab && k == "tokenizer.ggml.merges" && vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!read_pod(et) || !read_pod(cnt) || et != 8 || cnt > 8ULL * 1024 * 1024) return false;
        merge_ranks.reserve((size_t)cnt);
        for (uint64_t j = 0; j < cnt; ++j) {
          std::string ms;
          if (!read_str(ms)) return false;
          merge_ranks[std::move(ms)] = (int32_t)j;
        }
      } else {
        if (!skip_val(vt)) return false;
      }
    }
    if (alignment == 0) return false;
    for (uint64_t i = 0; i < nt; ++i) {
      GgufTensorInfo ti;
      uint32_t nd = 0;
      if (!read_str(ti.name) || !read_pod(nd) || nd > 8) return false;
      ti.dims.resize(nd);
      uint64_t nelems = 1;
      for (uint32_t d = 0; d < nd; ++d) {
        if (!read_pod(ti.dims[d])) return false;
        if (mul_u64_overflow(nelems, ti.dims[d], nelems)) return false;
      }
      if (!read_pod(ti.type) || !read_pod(ti.offset)) return false;
      size_t be = ggml_type_block_elems(ti.type);
      size_t bb = ggml_type_block_bytes(ti.type);
      if (be > 0) {
        uint64_t nblk = nelems / be;
        if (mul_u64_overflow(nblk, (uint64_t)bb, ti.nbytes)) return false;
      } else {
        ti.nbytes = 0;
      }
      tensors[ti.name] = std::move(ti);
    }
    int64_t cur = hrx_ftell64(fp);
    if (cur < 0) return false;
    uint64_t aligned = 0;
    if (add_u64_overflow((uint64_t)cur, alignment - 1, aligned)) return false;
    data_offset = (aligned / alignment) * alignment;
    if (data_offset > file_size) return false;
    for (const auto& kv : tensors) {
      const auto& ti = kv.second;
      uint64_t t_start = 0, t_end = 0;
      if (add_u64_overflow(data_offset, ti.offset, t_start) ||
          add_u64_overflow(t_start, ti.nbytes, t_end) ||
          t_end > file_size) {
        std::fprintf(stderr, "FATAL GGUF tensor out of bounds: %s (off=%llu size=%llu file=%llu)\n",
                     ti.name.c_str(), (unsigned long long)t_start,
                     (unsigned long long)ti.nbytes, (unsigned long long)file_size);
        return false;
      }
    }
    if (load_vocab && !vocab.empty()) {
      // Collect control/special tokens for exact pre-split matching (longest first)
      for (size_t i = 0; i < vocab.size(); ++i) {
        const std::string& tok = vocab[i];
        bool is_spec = (i < token_types.size() && (token_types[i] == 3 || token_types[i] == 4));
        if (!is_spec && tok.size() >= 4 && tok.front() == '<' && tok.back() == '>' &&
            (tok[1] == '|' || tok == "<think>" || tok == "</think>")) {
          is_spec = true;
        }
        if (is_spec && !tok.empty()) special_tokens.emplace_back(tok, (int32_t)i);
      }
      std::sort(special_tokens.begin(), special_tokens.end(),
                [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
      if (tok_model == "llama") {
        sp_tok.build(vocab, token_types, tok_scores, tok_bos, tok_eos, tok_add_bos, tok_add_space_prefix);
      }
    }
    return true;
  }

  bool is_stop_token(int32_t tok) const {
    if (tok == tok_eos) return true;
    if (tok_im_end >= 0 && tok == tok_im_end) return true;
    if (tok_end_of_turn >= 0 && tok == tok_end_of_turn) return true;
    if (tok_eot_id >= 0 && tok == tok_eot_id) return true;
    if (tok_eot >= 0 && tok == tok_eot) return true;
    return false;
  }

  // GPT-2 byte-level BPE or SentencePiece encoder matching GGUF tokenizer metadata
  std::vector<int32_t> encode_text(const std::string& text, bool allow_bos = true) const {
    if (tok_model == "llama" && sp_tok.initialized) {
      return sp_tok.encode(text, allow_bos);
    }
    static bool b2u_init = false;
    static std::string b2u[256];
    if (!b2u_init) {
      std::vector<int> bs;
      for (int i = 33; i <= 126; ++i) bs.push_back(i);
      for (int i = 161; i <= 172; ++i) bs.push_back(i);
      for (int i = 174; i <= 255; ++i) bs.push_back(i);
      std::vector<int> cs = bs;
      int n = 0;
      for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
          bs.push_back(b);
          cs.push_back(256 + n);
          n++;
        }
      }
      for (size_t i = 0; i < bs.size(); ++i) {
        uint32_t cp = (uint32_t)cs[i];
        std::string u;
        if (cp < 0x80) u.push_back((char)cp);
        else { u.push_back((char)(0xC0 | (cp >> 6))); u.push_back((char)(0x80 | (cp & 0x3F))); }
        b2u[(uint8_t)bs[i]] = std::move(u);
      }
      b2u_init = true;
    }
    auto encode_bpe_chunk = [&](const std::string& chunk, std::vector<int32_t>& out) {
      if (chunk.empty()) return;
      std::vector<std::string> syms;
      syms.reserve(chunk.size());
      for (unsigned char c : chunk) syms.push_back(b2u[c]);
      if (syms.size() > 1) {
        auto pair_rank = [&](size_t idx) -> int32_t {
          if (idx + 1 >= syms.size()) return INT32_MAX;
          std::string key;
          key.reserve(syms[idx].size() + 1 + syms[idx + 1].size());
          key.append(syms[idx]);
          key.push_back(' ');
          key.append(syms[idx + 1]);
          auto it = merge_ranks.find(key);
          return (it != merge_ranks.end()) ? it->second : INT32_MAX;
        };
        std::vector<int32_t> ranks(syms.size() - 1);
        for (size_t i = 0; i + 1 < syms.size(); ++i) ranks[i] = pair_rank(i);
        while (syms.size() > 1) {
          int32_t best_rank = INT32_MAX;
          size_t best_pos = syms.size();
          for (size_t i = 0; i < ranks.size(); ++i) {
            if (ranks[i] < best_rank) {
              best_rank = ranks[i];
              best_pos = i;
            }
          }
          if (best_pos == syms.size()) break;
          syms[best_pos].append(syms[best_pos + 1]);
          syms.erase(syms.begin() + (ptrdiff_t)best_pos + 1);
          ranks.erase(ranks.begin() + (ptrdiff_t)best_pos);
          if (best_pos > 0) ranks[best_pos - 1] = pair_rank(best_pos - 1);
          if (best_pos < ranks.size()) ranks[best_pos] = pair_rank(best_pos);
        }
      }
      for (const auto& s : syms) {
        auto it = token_to_id.find(s);
        if (it != token_to_id.end()) out.push_back(it->second);
        else {
          // Byte-level fallback
          for (unsigned char c : s) {
            std::string one(1, (char)c);
            auto it2 = token_to_id.find(one);
            if (it2 != token_to_id.end()) out.push_back(it2->second);
          }
        }
      }
    };
    auto utf8_cp_len = [](const std::string& s, size_t idx) -> size_t {
      unsigned char c = (unsigned char)s[idx];
      if (c < 0x80u) return 1;
      if ((c & 0xE0u) == 0xC0u && idx + 1 < s.size()) return 2;
      if ((c & 0xF0u) == 0xE0u && idx + 2 < s.size()) return 3;
      if ((c & 0xF8u) == 0xF0u && idx + 3 < s.size()) return 4;
      return 1;
    };
    auto utf8_decode_cp = [&](const std::string& s, size_t idx, size_t& out_len) -> uint32_t {
      unsigned char c = (unsigned char)s[idx];
      if (c < 0x80u) { out_len = 1; return c; }
      if ((c & 0xE0u) == 0xC0u && idx + 1 < s.size()) {
        out_len = 2;
        return ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)((unsigned char)s[idx + 1] & 0x3Fu);
      }
      if ((c & 0xF0u) == 0xE0u && idx + 2 < s.size()) {
        out_len = 3;
        return ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)((unsigned char)s[idx + 1] & 0x3Fu) << 6) |
               (uint32_t)((unsigned char)s[idx + 2] & 0x3Fu);
      }
      if ((c & 0xF8u) == 0xF0u && idx + 3 < s.size()) {
        out_len = 4;
        return ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)((unsigned char)s[idx + 1] & 0x3Fu) << 12) |
               ((uint32_t)((unsigned char)s[idx + 2] & 0x3Fu) << 6) | (uint32_t)((unsigned char)s[idx + 3] & 0x3Fu);
      }
      out_len = 1;
      return c;
    };
    auto cp_is_ws = [](uint32_t cp) {
      return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f' ||
             cp == 0x00A0u || cp == 0x3000u;
    };
    auto cp_is_nl = [](uint32_t cp) { return cp == '\r' || cp == '\n'; };
    auto cp_is_num = [](uint32_t cp) { return cp >= '0' && cp <= '9'; };
    auto cp_is_letter = [](uint32_t cp) {
      if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
      if (cp < 0x80u) return false;
      // Latin-1 / Extended / Greek / Cyrillic letters
      if ((cp >= 0x00C0u && cp <= 0x02AFu && cp != 0x00D7u && cp != 0x00F7u) ||
          (cp >= 0x0370u && cp <= 0x052Fu)) return true;
      // Common CJK/Hiragana/Katakana/Hangul word blocks, excluding CJK punctuation
      if ((cp >= 0x3001u && cp <= 0x303Fu) || (cp >= 0xFF01u && cp <= 0xFF0Fu) ||
          (cp >= 0xFF1Au && cp <= 0xFF20u) || (cp >= 0xFF3Bu && cp <= 0xFF40u) ||
          (cp >= 0xFF5Bu && cp <= 0xFF65u)) return false;
      return cp >= 0x3040u;
    };
    auto encode_plain_inkling2 = [&](const std::string& seg, std::vector<int32_t>& out) {
      // GPT-4o / o200k-style UTF-8 pre-tokenizer for tokenizer.ggml.pre == "inkling2".
      constexpr size_t kMaxChunkBytes = 1024;
      auto match_contraction = [&](size_t idx) -> size_t {
        if (idx >= seg.size() || seg[idx] != '\'') return 0;
        auto lc = [](unsigned char ch) { return (ch >= 'A' && ch <= 'Z') ? (unsigned char)(ch + 32) : ch; };
        if (idx + 2 < seg.size()) {
          unsigned char c1 = lc((unsigned char)seg[idx + 1]);
          unsigned char c2 = lc((unsigned char)seg[idx + 2]);
          if ((c1 == 'l' && c2 == 'l') || (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e')) return 3;
        }
        if (idx + 1 < seg.size()) {
          unsigned char c1 = lc((unsigned char)seg[idx + 1]);
          if (c1 == 's' || c1 == 'd' || c1 == 'm' || c1 == 't') return 2;
        }
        return 0;
      };
      size_t i = 0, n = seg.size();
      while (i < n) {
        if (size_t clen = match_contraction(i)) {
          encode_bpe_chunk(seg.substr(i, clen), out);
          i += clen;
          continue;
        }
        size_t len0 = 0;
        uint32_t cp0 = utf8_decode_cp(seg, i, len0);
        // Rule 1: Optional non-ws/letter/num prefix + letter run
        if (cp_is_letter(cp0)) {
          size_t j = i + len0;
          while (j < n && (j - i) < kMaxChunkBytes) {
            size_t lj = 0;
            uint32_t cpj = utf8_decode_cp(seg, j, lj);
            if (!cp_is_letter(cpj)) break;
            j += lj;
          }
          encode_bpe_chunk(seg.substr(i, j - i), out);
          i = j;
          continue;
        }
        if (!cp_is_nl(cp0) && !cp_is_num(cp0) && i + len0 < n) {
          size_t len1 = 0;
          uint32_t cp1 = utf8_decode_cp(seg, i + len0, len1);
          if (cp_is_letter(cp1) && !cp_is_ws(cp0)) {
            size_t j = i + len0 + len1;
            while (j < n && (j - i) < kMaxChunkBytes) {
              size_t lj = 0;
              uint32_t cpj = utf8_decode_cp(seg, j, lj);
              if (!cp_is_letter(cpj)) break;
              j += lj;
            }
            encode_bpe_chunk(seg.substr(i, j - i), out);
            i = j;
            continue;
          }
          if (cp0 == ' ' && cp_is_letter(cp1)) {
            size_t j = i + len0 + len1;
            while (j < n && (j - i) < kMaxChunkBytes) {
              size_t lj = 0;
              uint32_t cpj = utf8_decode_cp(seg, j, lj);
              if (!cp_is_letter(cpj)) break;
              j += lj;
            }
            encode_bpe_chunk(seg.substr(i, j - i), out);
            i = j;
            continue;
          }
        }
        // Rule 2: Numbers in chunks of 1..3 digits
        if (cp_is_num(cp0)) {
          size_t j = i + len0;
          int dcnt = 1;
          while (j < n && dcnt < 3) {
            size_t lj = 0;
            uint32_t cpj = utf8_decode_cp(seg, j, lj);
            if (!cp_is_num(cpj)) break;
            j += lj;
            dcnt++;
          }
          encode_bpe_chunk(seg.substr(i, j - i), out);
          i = j;
          continue;
        }
        // Rule 3: Whitespace / newlines
        if (cp_is_ws(cp0)) {
          size_t j = i + len0;
          size_t last_nl = cp_is_nl(cp0) ? j : std::string::npos;
          while (j < n && (j - i) < kMaxChunkBytes) {
            size_t lj = 0;
            uint32_t cpj = utf8_decode_cp(seg, j, lj);
            if (!cp_is_ws(cpj)) break;
            j += lj;
            if (cp_is_nl(cpj)) last_nl = j;
          }
          if (last_nl != std::string::npos) {
            encode_bpe_chunk(seg.substr(i, last_nl - i), out);
            i = last_nl;
          } else if (j < n && j > i + len0) {
            // Keep final single space attached to the following word/punct token.
            encode_bpe_chunk(seg.substr(i, j - i - 1), out);
            i = j - 1;
          } else {
            encode_bpe_chunk(seg.substr(i, j - i), out);
            i = j;
          }
          continue;
        }
        // Rule 4: Punctuation/symbol run (+ optional trailing newlines)
        size_t j = i + len0;
        while (j < n && (j - i) < kMaxChunkBytes) {
          size_t lj = 0;
          uint32_t cpj = utf8_decode_cp(seg, j, lj);
          if (cp_is_ws(cpj) || cp_is_letter(cpj) || cp_is_num(cpj)) break;
          j += lj;
        }
        while (j < n && (j - i) < kMaxChunkBytes) {
          size_t lj = 0;
          uint32_t cpj = utf8_decode_cp(seg, j, lj);
          if (!cp_is_nl(cpj)) break;
          j += lj;
        }
        encode_bpe_chunk(seg.substr(i, j - i), out);
        i = j;
      }
    };
    auto encode_plain = [&](const std::string& seg, std::vector<int32_t>& out) {
      if (tok_pre == "inkling2") {
        encode_plain_inkling2(seg, out);
        return;
      }
      // Lightweight GPT-2/Qwen pre-split with UTF-8 safe chunk bound to avoid O(M^2) stalls on huge runs
      // while preserving normal Japanese/CJK phrase merges across long sentences.
      constexpr size_t kMaxChunkBytes = 1024;
      size_t i = 0, n = seg.size();
      while (i < n) {
        unsigned char c = (unsigned char)seg[i];
        if (c == '\r' || c == '\n') {
          size_t j = i;
          while (j < n && (seg[j] == '\r' || seg[j] == '\n') && (j - i) < kMaxChunkBytes) j++;
          encode_bpe_chunk(seg.substr(i, j - i), out);
          i = j;
        } else if (c == ' ') {
          size_t j = i + 1;
          if (j < n && seg[j] != ' ' && seg[j] != '\n' && seg[j] != '\r') {
            bool is_alnum = std::isalnum((unsigned char)seg[j]) || ((unsigned char)seg[j] >= 0x80);
            while (j < n && seg[j] != ' ' && seg[j] != '\n' && seg[j] != '\r') {
              bool nxt = std::isalnum((unsigned char)seg[j]) || ((unsigned char)seg[j] >= 0x80);
              if (nxt != is_alnum) break;
              size_t step = utf8_cp_len(seg, j);
              if ((j - i) + step > kMaxChunkBytes && j > i + 1) break;
              j += step;
            }
          } else {
            while (j < n && seg[j] == ' ' && (j - i) < kMaxChunkBytes) j++;
          }
          encode_bpe_chunk(seg.substr(i, j - i), out);
          i = j;
        } else {
          bool is_alnum = std::isalnum(c) || (c >= 0x80);
          size_t j = i + utf8_cp_len(seg, i);
          while (j < n && seg[j] != ' ' && seg[j] != '\n' && seg[j] != '\r') {
            bool nxt = std::isalnum((unsigned char)seg[j]) || ((unsigned char)seg[j] >= 0x80);
            if (nxt != is_alnum) break;
            size_t step = utf8_cp_len(seg, j);
            if ((j - i) + step > kMaxChunkBytes && j > i) break;
            j += step;
          }
          encode_bpe_chunk(seg.substr(i, j - i), out);
          i = j;
        }
      }
    };
    // Index first bytes of special tokens so normal text scans in O(1) via find_first_of.
    std::string sp_first_bytes;
    for (const auto& sp : special_tokens) {
      if (!sp.first.empty() && sp_first_bytes.find(sp.first[0]) == std::string::npos) {
        sp_first_bytes.push_back(sp.first[0]);
      }
    }
    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos < text.size()) {
      if (sp_first_bytes.empty()) {
        encode_plain(text.substr(pos), out);
        break;
      }
      size_t cand = text.find_first_of(sp_first_bytes, pos);
      size_t best_at = std::string::npos;
      size_t best_len = 0;
      int32_t best_id = -1;
      while (cand != std::string::npos) {
        for (const auto& sp : special_tokens) {
          if (sp.first[0] == text[cand] &&
              cand + sp.first.size() <= text.size() &&
              text.compare(cand, sp.first.size(), sp.first) == 0) {
            best_at = cand;
            best_len = sp.first.size();
            best_id = sp.second;
            break; // special_tokens is sorted longest-first
          }
        }
        if (best_at != std::string::npos) break;
        cand = text.find_first_of(sp_first_bytes, cand + 1);
      }
      if (best_at == std::string::npos) {
        encode_plain(text.substr(pos), out);
        break;
      }
      if (best_at > pos) encode_plain(text.substr(pos, best_at - pos), out);
      out.push_back(best_id);
      pos = best_at + best_len;
    }
    if (allow_bos && tok_add_bos && tok_bos >= 0) {
      if (out.empty() || out[0] != tok_bos) {
        out.insert(out.begin(), tok_bos);
      }
    }
    return out;
  }
};

// GPT-2 byte-level BPE decoder for clean readable token printing
static std::string decode_gpt2_token(const std::string& raw) {
  static bool init = false;
  static int16_t u2b[324];
  if (!init) {
    std::fill_n(u2b, 324, (int16_t)-1);
    std::vector<int> bs;
    for (int i = 33; i <= 126; ++i) bs.push_back(i);
    for (int i = 161; i <= 172; ++i) bs.push_back(i);
    for (int i = 174; i <= 255; ++i) bs.push_back(i);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
        bs.push_back(b);
        cs.push_back(256 + n);
        n++;
      }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
      if (cs[i] >= 0 && cs[i] < 324) u2b[cs[i]] = (int16_t)bs[i];
    }
    init = true;
  }
  std::string out;
  out.reserve(raw.size());
  size_t i = 0;
  while (i < raw.size()) {
    uint8_t c = (uint8_t)raw[i];
    uint32_t cp = 0;
    size_t adv = 1;
    if (c < 0x80) { cp = c; adv = 1; }
    else if ((c & 0xE0) == 0xC0 && i + 1 < raw.size()) {
      cp = ((uint32_t)(c & 0x1F) << 6) | ((uint8_t)raw[i + 1] & 0x3F);
      adv = 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < raw.size()) {
      cp = ((uint32_t)(c & 0x0F) << 12) | (((uint32_t)(uint8_t)raw[i + 1] & 0x3F) << 6) | ((uint8_t)raw[i + 2] & 0x3F);
      adv = 3;
    } else {
      out.push_back((char)c);
      i++;
      continue;
    }
    if (cp < 324 && u2b[cp] >= 0) out.push_back((char)u2b[cp]);
    else out.append(raw, i, adv);
    i += adv;
  }
  return out;
}

static std::string json_escape(const std::string& s) {
  std::string o;
  size_t i = 0, n = s.size();
  while (i < n) {
    unsigned char c = (unsigned char)s[i];
    if (c == '\"') { o += "\\\""; i++; }
    else if (c == '\\') { o += "\\\\"; i++; }
    else if (c == '\n') { o += "\\n"; i++; }
    else if (c == '\r') { o += "\\r"; i++; }
    else if (c == '\t') { o += "\\t"; i++; }
    else if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); o += buf; i++; }
    else if (c < 0x80) { o.push_back((char)c); i++; }
    else {
      // Validate UTF-8 multibyte sequence; replace truncated/invalid bytes safely for strict JSON consumers.
      size_t len = 0;
      if (c >= 0xC2 && c <= 0xDF) len = 2;
      else if (c >= 0xE0 && c <= 0xEF) len = 3;
      else if (c >= 0xF0 && c <= 0xF4) len = 4;
      bool valid = (len > 0 && i + len <= n);
      for (size_t k = 1; valid && k < len; ++k) {
        if (((unsigned char)s[i + k] & 0xC0) != 0x80) valid = false;
      }
      if (valid && len == 3) {
        unsigned char c1 = (unsigned char)s[i + 1];
        if ((c == 0xE0 && c1 < 0xA0) || (c == 0xED && c1 >= 0xA0)) valid = false;
      } else if (valid && len == 4) {
        unsigned char c1 = (unsigned char)s[i + 1];
        if ((c == 0xF0 && c1 < 0x90) || (c == 0xF4 && c1 > 0x8F)) valid = false;
      }
      if (valid) { o.append(s, i, len); i += len; }
      else { o += "\xEF\xBF\xBD"; i++; }
    }
  }
  return o;
}

struct Engine {
  hrx_hal_runtime_t* rt = nullptr;
  std::unordered_map<std::string, hrx_hal_kernel_t*> kernels;
  std::vector<hrx_hal_buffer_t*> owned_buffers;
  std::unordered_map<std::string, hrx_hal_buffer_t*> weights;
  std::unordered_map<std::string, GgufTensorInfo> wmeta;
  hrx_hal_cmdbuf_t* step_cmd = nullptr;
  hrx_hal_cmdbuf_t* step_topk_cmd = nullptr;
  hrx_hal_cmdbuf_t* verify_t4_cmd = nullptr;
  hrx_hal_cmdbuf_t* commit_t4_cmd = nullptr;
  hrx_hal_cmdbuf_t* commit_t4_full_cmd = nullptr;
  hrx_hal_cmdbuf_t* commit_t4_draft0_cmd = nullptr;
  hrx_hal_cmdbuf_t* draft_cmd = nullptr;
  hrx_hal_cmdbuf_t* copy_r_to_h_cmd = nullptr;
  hrx_hal_cmdbuf_t* copy_r_slice_to_h_cmd = nullptr;
  bool pf_d0_valid = false;
  int32_t pf_d0_in_tok = -1;
  int32_t pf_d0_pos = -1;
  int32_t pf_d0_out_tok = -1;
  static constexpr int kGpuTopkGroups = 64;
  static constexpr int kGpuTopkMaxK = 128;
  struct TopKPair { float val; int32_t id; };
  static_assert(sizeof(TopKPair) == 8, "TopKPair must be 8 bytes");
  hrx_hal_buffer_t* b_topk_s1_val = nullptr; // [64 * 128] f32
  hrx_hal_buffer_t* b_topk_s1_idx = nullptr; // [64 * 128] i32
  hrx_hal_buffer_t* b_topk_out = nullptr;    // [128 * 2] i32 (packed TopKPair)
  hrx_hal_buffer_t* b_topk_k = nullptr;      // [1] i32 (runtime k_eff)
  std::array<TopKPair, kGpuTopkMaxK> io_topk_out{};
  int32_t uploaded_topk_k = 0;
  std::vector<float> sample_logits_buf;
  std::vector<int32_t> sample_idx_buf;
  std::vector<std::pair<float, int32_t>> sample_cand_buf;
  std::vector<double> sample_w_buf;
  bool load_mtp = false;
  bool use_mtp3 = false;
  bool mtp_exact_kv = false;
  bool mtp_hnorm_pooled = false;
  int draft_vocab = 0; // 0 = full vocab; >0 = fast draft LM head (target always verifies full vocab!)
  std::string draft_vocab_mode = "prefix"; // "prefix" | "bilingual"
  std::string draft_vocab_file;
  std::vector<int32_t> draft_vocab_map;
  hrx_hal_buffer_t* b_draft_lm_head = nullptr;
  bool use_mtp_shortlist = false;
  hrx_hal_buffer_t* b_msl_signs = nullptr;
  hrx_hal_buffer_t* b_msl_rscale = nullptr;
  hrx_hal_buffer_t* b_msl_xq = nullptr;
  hrx_hal_buffer_t* b_msl_xsum = nullptr;
  hrx_hal_buffer_t* b_msl_blk_scores = nullptr;
  hrx_hal_buffer_t* b_msl_selected = nullptr;
  hrx_hal_buffer_t* b_msl_arg_val = nullptr;
  hrx_hal_buffer_t* b_msl_arg_idx = nullptr;
  strata::spec::TwoTierVocabIndex two_tier_dv;
  bool use_two_tier_dv = false;
  int active_dv_tier = 2;
  hrx_hal_cmdbuf_t* draft_cmd_t1 = nullptr;
  std::vector<hrx_hal_dispatch_desc_t> draft_descs_t1;
  int max_seq = 4096;  // Dynamic KV cache / RoPE capacity (--max-seq / STRATA_HRX_MAX_SEQ)
  hrx_hal_buffer_t* b_n_acc = nullptr;        // [1] i32 (1..4)
  hrx_hal_buffer_t* b_const_3 = nullptr;      // [1] i32 (=3)
  hrx_hal_buffer_t* b_pred4 = nullptr;        // [4] i32
  hrx_hal_buffer_t* b_draft_id = nullptr;     // [1] i32
  hrx_hal_buffer_t* b_emb_1 = nullptr;        // [2048] f32
  struct EmbCacheSlot {
    int32_t tok = -1;
    alignas(32) float emb[2048];
  };
  std::array<EmbCacheSlot, 8> emb_cache{};
  size_t emb_cache_next = 0;
  hrx_hal_buffer_t* b_R_mtp_h = nullptr;      // [4*2048] f32
  hrx_hal_buffer_t* b_qsa_kcache_40 = nullptr;
  hrx_hal_buffer_t* b_qsa_vcache_40 = nullptr;
  // T=4 scratch buffers
  hrx_hal_buffer_t* b_emb_t4 = nullptr;       // [4, 2048] f32
  hrx_hal_buffer_t* b_R_t4 = nullptr;         // [4, 8192] f32
  hrx_hal_buffer_t* b_xn_t4 = nullptr;        // [4, 8192] f32
  hrx_hal_buffer_t* b_hc_v_t4 = nullptr;      // [4, 260] f32
  hrx_hal_buffer_t* b_hc_lo_t4 = nullptr;     // [4, 256] f32
  hrx_hal_buffer_t* b_hc_inj_t4 = nullptr;    // [4, 4] f32
  hrx_hal_buffer_t* b_hc_up_t4 = nullptr;     // [4, 8192] f32
  hrx_hal_buffer_t* b_mixed_t4 = nullptr;     // [4, 2048] f32
  hrx_hal_buffer_t* b_q8_mixed_t4 = nullptr;  // 4 * 64 * 36 B
  hrx_hal_buffer_t* b_q8_4096_t4 = nullptr;   // 4 * 128 * 36 B
  hrx_hal_buffer_t* b_q8_xn_t4 = nullptr;     // 4 * 256 * 36 B
  hrx_hal_buffer_t* b_q8_hclo_t4 = nullptr;   // 4 * 8 * 36 B
  hrx_hal_buffer_t* b_q8_sh_t4 = nullptr;     // 4 * 16 * 36 B
  hrx_hal_buffer_t* b_block_out_t4 = nullptr; // [4, 2048] f32
  hrx_hal_buffer_t* b_ple_emb_t4 = nullptr;   // [4, 2048] f32
  hrx_hal_buffer_t* b_ple_key_t4 = nullptr;   // [4, 8192] f32
  hrx_hal_buffer_t* b_ple_val_t4 = nullptr;   // [4, 2048] f32
  hrx_hal_buffer_t* b_ple_gated_t4 = nullptr; // [4, 8192] f32
  hrx_hal_buffer_t* b_ple_norm_t4 = nullptr;  // [4, 8192] f32
  hrx_hal_buffer_t* b_qkv_gate_t4[40] = {};   // per-GDN-layer saved [4, 12288] f32 for commit
  hrx_hal_buffer_t* b_qkv_conv_t4[40] = {};   // per-GDN-layer saved [4, 8192] f32 for commit
  hrx_hal_buffer_t* b_ba_t4[40] = {};         // per-GDN-layer saved [4, 64] f32 for commit
  hrx_hal_buffer_t* b_gdn_y_t4 = nullptr;     // [4, 4096] f32
  hrx_hal_buffer_t* b_q_full_t4 = nullptr;    // [4, 8192] f32
  hrx_hal_buffer_t* b_k_raw_t4 = nullptr;     // [4, 512] f32
  hrx_hal_buffer_t* b_v_raw_t4 = nullptr;     // [4, 512] f32
  hrx_hal_buffer_t* b_q_rot_t4 = nullptr;     // [4, 4096] f32
  hrx_hal_buffer_t* b_qsa_y_t4 = nullptr;     // [4, 4096] f32
  hrx_hal_buffer_t* b_router_logits_t4 = nullptr; // [4, 256] f32
  hrx_hal_buffer_t* b_topk_ids_t4 = nullptr;      // [4, 8] i32
  hrx_hal_buffer_t* b_topk_w_t4 = nullptr;        // [4, 8] f32
  hrx_hal_buffer_t* b_shexp_gate_t4 = nullptr;    // [4] f32
  hrx_hal_buffer_t* b_moe_inter_t4 = nullptr;     // [4, 4096] f32
  hrx_hal_buffer_t* b_sh_inter_t4 = nullptr;      // [4, 512] f32
  hrx_hal_buffer_t* b_sh_out_t4 = nullptr;        // [4, 2048] f32
  hrx_hal_buffer_t* b_logits_t4 = nullptr;        // [4, 248320] f32
  hrx_hal_buffer_t* b_arg_val_t4 = nullptr;       // [4, 256] f32
  hrx_hal_buffer_t* b_arg_idx_t4 = nullptr;       // [4, 256] i32
  bool use_reusable_cmd = false;
  bool use_dp4a = false;
  bool use_dp4a_all = false;
  bool use_fuse_v2 = false;
  bool use_fuse_v3 = false;
  bool use_bcast_norm_t4 = true;

  std::string kernel_dir;
  double total_jit_ms = 0.0;
  double total_upload_ms = 0.0;
  size_t total_vram_bytes = 0;
  int jit_count = 0;

  // v1.2 batch prefill controls
  int prefill_chunk = 256;
  bool use_pf_wmma = false;
  bool profile_pf = false;
  bool profile_pf_ops = false;
  bool pf_ops_profiled = false;
  // v1.1 VRAM budget & MoE offload policy
  uint64_t vram_budget_bytes = 0; // 0 = no limit (keep everything in VRAM)
  std::string offload_policy = "auto"; // auto | gtt | staging | none
  uint64_t offloaded_gtt_bytes = 0;
  uint64_t offloaded_staging_bytes = 0;
  int n_moe_vram = 0, n_moe_gtt = 0, n_moe_staging = 0;
  enum MoeLoc : int { MOE_VRAM = 0, MOE_GTT = 1, MOE_STAGING = 2 };
  MoeLoc moe_loc[41] = {};
  struct HostMoeLayer {
    std::vector<uint8_t> gate, up, down;
    uint64_t n_exp = 0;
    uint64_t exp_bytes_gu = 0, exp_bytes_dn = 0;
    uint32_t gu_type = 0, dn_type = 0;
  };
  HostMoeLayer moe_host[41];
  hrx_hal_buffer_t* b_moe_stg_gate[41] = {};
  hrx_hal_buffer_t* b_moe_stg_up[41] = {};
  hrx_hal_buffer_t* b_moe_stg_down[41] = {};
  hrx_hal_buffer_t* b_topk_ids_0_7 = nullptr;
  // Zero-sync GPU hybrid VRAM cache for MOE_GTT K-quant layers (slot_map[256] >= 0 -> VRAM slot, < 0 -> GTT)
  hrx_hal_buffer_t* b_hyb_gate_v[41] = {};
  hrx_hal_buffer_t* b_hyb_up_v[41] = {};
  hrx_hal_buffer_t* b_hyb_down_v[41] = {};
  hrx_hal_buffer_t* b_hyb_slot_map[41] = {};
  hrx_hal_buffer_t* b_hyb_hit_cnt[41] = {};
  int32_t hyb_slot_map_h[41][256] = {};
  int32_t hyb_prev_cnt[41][256] = {};
  float hyb_ema[41][256] = {};
  int32_t hyb_cap[41] = {};
  bool use_gtt_hyb = false;
  bool use_hyb_ema = false;
  float hyb_ema_decay = 0.8f;
  float hyb_hyst_ratio = 1.25f;
  int hyb_promote_every = 0;
  uint64_t hyb_last_promote_step = 0;
  uint64_t hyb_step_count = 0;
  uint64_t hyb_promoted_total = 0;
  std::vector<int> hyb_promote_steps;
  strata::moe::SlruMoeCache moe_slru_cache;
  bool use_moe_slru = false;
  int stg_layer_to_pool[41] = {};
  int moe_slru_cap[41] = {};
  uint64_t moe_slru_dma_uploads = 0;
  uint64_t moe_slru_dma_skips = 0;
  struct DispatchItem {
    hrx_hal_kernel_t* kernel = nullptr;
    std::vector<hrx_hal_buffer_t*> bufs;
  };
  struct MoeStgStep {
    int layer = -1;
    hrx_hal_cmdbuf_t* pre_cmd = nullptr;
    hrx_hal_cmdbuf_t* moe_cmd = nullptr;
    std::vector<DispatchItem> pre_items, moe_items;
    std::vector<hrx_hal_dispatch_desc_t> pre_descs, moe_descs;
  };
  std::vector<MoeStgStep> moe_stg_steps;
  hrx_hal_cmdbuf_t* moe_tail_cmd = nullptr;
  std::vector<DispatchItem> moe_tail_items;
  std::vector<DispatchItem> draft_items_t1;
  std::vector<hrx_hal_dispatch_desc_t> moe_tail_descs;
  bool use_moe_staging = false;

  // Quant LUT GPU buffers
  hrx_hal_buffer_t* b_iq3s_grid = nullptr;
  hrx_hal_buffer_t* b_iq2s_grid = nullptr;
  hrx_hal_buffer_t* b_iq2xs_grid = nullptr;
  hrx_hal_buffer_t* b_iq2xxs_grid = nullptr;
  hrx_hal_buffer_t* b_iq3xxs_grid = nullptr;
  hrx_hal_buffer_t* b_iq1s_grid = nullptr;
  hrx_hal_buffer_t* b_iq4nl_lut = nullptr;
  hrx_hal_buffer_t* b_iq4xs_pair = nullptr;

  // Activation & scratch GPU buffers
  hrx_hal_buffer_t* b_R = nullptr;           // [4, 2048] f32
  hrx_hal_buffer_t* b_xn = nullptr;          // [4, 2048] f32
  hrx_hal_buffer_t* b_hc_v = nullptr;        // [260] f32
  hrx_hal_buffer_t* b_hc_lo = nullptr;       // [256] f32
  hrx_hal_buffer_t* b_hc_inj = nullptr;      // [4] f32
  hrx_hal_buffer_t* b_hc_up = nullptr;       // [4, 2048] f32
  hrx_hal_buffer_t* b_mixed = nullptr;       // [2048] f32
  hrx_hal_buffer_t* b_q8_mixed = nullptr;    // [2048/32 * 36] bytes
  hrx_hal_buffer_t* b_q8_4096 = nullptr;     // [4096/32 * 36] bytes
  hrx_hal_buffer_t* b_q8_xn = nullptr;       // [8192/32 * 36] bytes
  hrx_hal_buffer_t* b_q8_hclo = nullptr;     // [256/32 * 36] bytes
  hrx_hal_buffer_t* b_q8_sh = nullptr;       // [512/32 * 36] bytes
  hrx_hal_buffer_t* b_block_out = nullptr;   // [2048] f32
  // PLE
  hrx_hal_buffer_t* b_ple_emb = nullptr;     // [2048] f32
  hrx_hal_buffer_t* b_ple_key = nullptr;     // [8192] f32
  hrx_hal_buffer_t* b_ple_val = nullptr;     // [2048] f32
  hrx_hal_buffer_t* b_ple_gated = nullptr;   // [8192] f32
  hrx_hal_buffer_t* b_ple_norm = nullptr;    // [8192] f32
  hrx_hal_buffer_t* b_ple_hist = nullptr;    // [8192, 9] f32
  // GDN scratch
  hrx_hal_buffer_t* b_qkv_gate = nullptr;    // [12288] f32
  hrx_hal_buffer_t* b_qkv_conv = nullptr;    // [8192] f32
  hrx_hal_buffer_t* b_ba = nullptr;          // [64] f32
  hrx_hal_buffer_t* b_gdn_y = nullptr;       // [4096] f32
  // QSA scratch
  hrx_hal_buffer_t* b_q_full = nullptr;      // [8192] f32
  hrx_hal_buffer_t* b_k_raw = nullptr;       // [512] f32
  hrx_hal_buffer_t* b_v_raw = nullptr;       // [512] f32
  hrx_hal_buffer_t* b_q_rot = nullptr;       // [4096] f32
  hrx_hal_buffer_t* b_qsa_y = nullptr;       // [4096] f32
  hrx_hal_buffer_t* b_qsa_part = nullptr;    // [16, kv_split, 258] f32
  int qsa_q4rot_split = 0;                   // STRATA_HRX_QSA_Q4ROT_SPLIT
  hrx_hal_buffer_t* b_cos_sin = nullptr;     // [2048, 32, 2] f32
  hrx_hal_buffer_t* b_pos = nullptr;         // [1] i32
  // MoE scratch
  hrx_hal_buffer_t* b_router_logits = nullptr; // [256] f32
  hrx_hal_buffer_t* b_router_cta_ctr = nullptr; // [1] i32 (self-clearing Last-CTA counter)
  hrx_hal_buffer_t* b_topk_ids = nullptr;      // [8] i32
  hrx_hal_buffer_t* b_topk_w = nullptr;        // [8] f32
  hrx_hal_buffer_t* b_shexp_gate = nullptr;    // [1] f32
  hrx_hal_buffer_t* b_moe_inter = nullptr;     // [8, 512] f32
  hrx_hal_buffer_t* b_moe_out = nullptr;       // [2048] f32
  hrx_hal_buffer_t* b_sh_inter = nullptr;      // [512] f32
  // LM head & argmax
  hrx_hal_buffer_t* b_logits = nullptr;        // [248320] f32
  hrx_hal_buffer_t* b_arg_val = nullptr;       // [256] f32
  hrx_hal_buffer_t* b_arg_idx = nullptr;       // [256] i32
  hrx_hal_buffer_t* b_out_id = nullptr;        // [1] i32

  // Per-layer recurrent states
  hrx_hal_buffer_t* b_gdn_state[40] = {};      // [32, 128, 128] f32
  hrx_hal_buffer_t* b_gdn_conv_st[40] = {};    // [8192, 3] f32
  hrx_hal_buffer_t* b_qsa_kcache[40] = {};     // [max_seq, 2, 256] (kv_type)
  hrx_hal_buffer_t* b_qsa_vcache[40] = {};     // [max_seq, 2, 256] (kv_type)
  strata::dt::KvType kv_type = strata::dt::KV_F32;
  strata::dt::KvOffloadMode kv_offload_mode = strata::dt::KV_OFFLOAD_AUTO;
  size_t qsa_kv_half_bytes = 0;
  uint64_t qsa_kv_vram_bytes = 0;
  uint64_t qsa_kv_gtt_bytes = 0;
  int qsa_kv_layers_vram = 0;
  int qsa_kv_layers_gtt = 0;

  const char* qsa_kv_suf() const {
    if (kv_type == strata::dt::KV_F16) return "_f16kv";
    if (kv_type == strata::dt::KV_Q8_0) return "_q8kv";
    if (kv_type == strata::dt::KV_Q4ROT) return "_q4rot";
    return "";
  }
  const char* qsa_kv_suf_f32() const {
    if (kv_type == strata::dt::KV_F16) return "_f16kv";
    if (kv_type == strata::dt::KV_Q8_0) return "_q8kv";
    if (kv_type == strata::dt::KV_Q4ROT) return "_q4rot";
    return "_f32";
  }
  const char* qsa_kv_mod(const char* def_mod) const {
    return (kv_type == strata::dt::KV_Q4ROT) ? "qwen4_kv_q4rot.loom" : def_mod;
  }

  std::unordered_map<hrx_hal_kernel_t*, std::string> kernel_sym;
  // Dispatch list storage (buffers arrays must stay alive)
  std::vector<DispatchItem> step_items, step_topk_items;
  std::vector<DispatchItem> verify_items, commit_items, commit_full_items, commit_draft0_items, draft_items, copy_r_items, copy_rs_items;
  std::vector<hrx_hal_dispatch_desc_t> verify_descs, commit_descs, commit_full_descs, commit_draft0_descs, draft_descs, copy_r_descs, copy_rs_descs;
  std::vector<hrx_hal_dispatch_desc_t> step_descs, step_topk_descs;

  // v1.2 Qwen4 Batch Prefill lazy buffers & command buffers
  bool pf_initialized = false;
  int pf_max_m = 0;
  hrx_hal_buffer_t* pf_R = nullptr;
  hrx_hal_buffer_t* pf_xn = nullptr;
  hrx_hal_buffer_t* pf_q8_xn = nullptr;
  hrx_hal_buffer_t* pf_hc_v = nullptr;
  hrx_hal_buffer_t* pf_hc_lo = nullptr;
  hrx_hal_buffer_t* pf_q8_hclo = nullptr;
  hrx_hal_buffer_t* pf_hc_inj = nullptr;
  hrx_hal_buffer_t* pf_hc_up = nullptr;
  hrx_hal_buffer_t* pf_mixed = nullptr;
  hrx_hal_buffer_t* pf_q8_mixed = nullptr;
  hrx_hal_buffer_t* pf_block_out = nullptr;
  hrx_hal_buffer_t* pf_ple_emb = nullptr;
  hrx_hal_buffer_t* pf_ple_key = nullptr;
  hrx_hal_buffer_t* pf_ple_val = nullptr;
  hrx_hal_buffer_t* pf_ple_gated = nullptr;
  hrx_hal_buffer_t* pf_ple_norm = nullptr;
  hrx_hal_buffer_t* pf_qkv_gate = nullptr;
  hrx_hal_buffer_t* pf_qkv_conv = nullptr;
  hrx_hal_buffer_t* pf_ba = nullptr;
  hrx_hal_buffer_t* pf_gdn_y = nullptr;
  hrx_hal_buffer_t* pf_q8_4096 = nullptr;
  hrx_hal_buffer_t* pf_q_full = nullptr;
  hrx_hal_buffer_t* pf_k_raw = nullptr;
  hrx_hal_buffer_t* pf_v_raw = nullptr;
  hrx_hal_buffer_t* pf_q_rot = nullptr;
  hrx_hal_buffer_t* pf_qsa_y = nullptr;
  hrx_hal_buffer_t* pf_router_logits = nullptr;
  hrx_hal_buffer_t* pf_topk_ids = nullptr;
  hrx_hal_buffer_t* pf_topk_w = nullptr;
  hrx_hal_buffer_t* pf_shexp_gate = nullptr;
  hrx_hal_buffer_t* pf_exp_offsets = nullptr;
  hrx_hal_buffer_t* pf_moe_part_cnt = nullptr;
  hrx_hal_buffer_t* pf_exp_tok_idx = nullptr;
  hrx_hal_buffer_t* pf_exp_tok_w = nullptr;
  hrx_hal_buffer_t* pf_tok_pair_pos = nullptr;
  hrx_hal_buffer_t* pf_inter_f32 = nullptr;
  hrx_hal_buffer_t* pf_inter_q8 = nullptr;
  hrx_hal_buffer_t* pf_down_pair_out = nullptr;
  hrx_hal_buffer_t* pf_sh_g = nullptr;
  hrx_hal_buffer_t* pf_sh_u = nullptr;
  hrx_hal_buffer_t* pf_sh_q8 = nullptr;
  hrx_hal_buffer_t* pf_sh_out = nullptr;
  hrx_hal_buffer_t* pf_mixed_f16 = nullptr;
  hrx_hal_buffer_t* pf_4096_f16 = nullptr;
  hrx_hal_buffer_t* pf_xn_f16 = nullptr;
  hrx_hal_buffer_t* pf_hclo_f16 = nullptr;
  hrx_hal_buffer_t* pf_sh_f16 = nullptr;
  hrx_hal_buffer_t* pf_inter_f16 = nullptr;
  bool pf_moe_fp8 = false;
  hrx_hal_buffer_t* b_exp_amax_g[40] = {};
  hrx_hal_buffer_t* b_exp_amax_u[40] = {};
  hrx_hal_buffer_t* b_exp_amax_d[40] = {};
  hrx_hal_buffer_t* pf_mixed_f8 = nullptr;
  hrx_hal_buffer_t* pf_mixed_f8_scale = nullptr;
  hrx_hal_buffer_t* pf_inter_f8 = nullptr;
  hrx_hal_buffer_t* pf_inter_f8_scale = nullptr;
  hrx_hal_buffer_t* b_amax_meta_gu = nullptr;
  hrx_hal_buffer_t* b_amax_meta_dn = nullptr;
  hrx_hal_buffer_t* pf_emb = nullptr;
  hrx_hal_buffer_t* pf_R_mtp = nullptr;
  hrx_hal_buffer_t* pf_mtp_e_q8 = nullptr;
  hrx_hal_buffer_t* pf_mtp_h_q8 = nullptr;
  hrx_hal_buffer_t* pf_meta = nullptr;
  hrx_hal_cmdbuf_t* pf_cmd = nullptr;
  hrx_hal_cmdbuf_t* pf_mtp_kv_cmd = nullptr;
  hrx_hal_cmdbuf_t* pf_head_cmd = nullptr;
  std::vector<DispatchItem> pf_items, pf_mtp_kv_items, pf_head_items;
  std::vector<hrx_hal_dispatch_desc_t> pf_descs, pf_mtp_kv_descs, pf_head_descs;

  ~Engine() {
    close_mmap();
    if (step_cmd) hrx_hal_cmdbuf_destroy(step_cmd);
    if (step_topk_cmd) hrx_hal_cmdbuf_destroy(step_topk_cmd);
    for (auto& st : moe_stg_steps) {
      if (st.pre_cmd) hrx_hal_cmdbuf_destroy(st.pre_cmd);
      if (st.moe_cmd) hrx_hal_cmdbuf_destroy(st.moe_cmd);
    }
    if (moe_tail_cmd) hrx_hal_cmdbuf_destroy(moe_tail_cmd);
    if (verify_t4_cmd) hrx_hal_cmdbuf_destroy(verify_t4_cmd);
    if (commit_t4_cmd) hrx_hal_cmdbuf_destroy(commit_t4_cmd);
    if (commit_t4_full_cmd) hrx_hal_cmdbuf_destroy(commit_t4_full_cmd);
    if (commit_t4_draft0_cmd) hrx_hal_cmdbuf_destroy(commit_t4_draft0_cmd);
    if (draft_cmd) hrx_hal_cmdbuf_destroy(draft_cmd);
    if (draft_cmd_t1) hrx_hal_cmdbuf_destroy(draft_cmd_t1);
    if (copy_r_to_h_cmd) hrx_hal_cmdbuf_destroy(copy_r_to_h_cmd);
    if (copy_r_slice_to_h_cmd) hrx_hal_cmdbuf_destroy(copy_r_slice_to_h_cmd);
    if (pf_cmd) hrx_hal_cmdbuf_destroy(pf_cmd);
    if (pf_mtp_kv_cmd) hrx_hal_cmdbuf_destroy(pf_mtp_kv_cmd);
    if (pf_head_cmd) hrx_hal_cmdbuf_destroy(pf_head_cmd);
    for (auto& kv : kernels) hrx_hal_kernel_destroy(kv.second);
    for (auto* b : owned_buffers) hrx_hal_buffer_destroy(b);
    if (rt) hrx_hal_runtime_destroy(rt);
  }

  hrx_hal_buffer_t* alloc_buf(size_t bytes, bool zero_init = false) {
    char err[512] = {};
    hrx_hal_buffer_t* b = nullptr;
    if (hrx_hal_buffer_create(rt, bytes, &b, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL alloc_buf(%zu): %s\n", bytes, err);
      std::exit(1);
    }
    owned_buffers.push_back(b);
    total_vram_bytes += bytes;
    if (zero_init) zero_buf(b, bytes);
    return b;
  }

  void zero_buf(hrx_hal_buffer_t* b, size_t bytes) {
    static std::vector<uint8_t> zeros(4 * 1024 * 1024, 0);
    char err[512] = {};
    size_t off = 0;
    while (off < bytes) {
      size_t chunk = std::min(bytes - off, zeros.size());
      if (hrx_hal_buffer_upload_slice(rt, b, off, zeros.data(), chunk, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL zero_buf: %s\n", err);
        std::exit(1);
      }
      off += chunk;
    }
  }

  hrx_hal_buffer_t* upload_new(const void* data, size_t bytes) {
    hrx_hal_buffer_t* b = alloc_buf(bytes, false);
    char err[512] = {};
    if (hrx_hal_buffer_upload(rt, b, data, bytes, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL upload_new: %s\n", err);
      std::exit(1);
    }
    return b;
  }

  hrx_hal_kernel_t* get_kernel(const std::string& loom_name,
                               const std::string& cfg,
                               const std::string& sym) {
    std::string eff_cfg = cfg;
    if (loom_name == "qwen4_layer_ops.loom" && eff_cfg.find("q4.qsa_max_seq") == std::string::npos) {
      eff_cfg += "config.def @q4.qsa_max_seq = " + std::to_string(max_seq) + " : index\n";
    } else if (loom_name == "qwen4_layer_ops_fast.loom" && eff_cfg.find("qf.qsa_max_seq") == std::string::npos) {
      eff_cfg += "config.def @qf.qsa_max_seq = " + std::to_string(max_seq) + " : index\n";
    } else if (loom_name == "qwen4_layer_ops_t4.loom" && eff_cfg.find("qt.qsa_max_seq") == std::string::npos) {
      eff_cfg += "config.def @qt.qsa_max_seq = " + std::to_string(max_seq) + " : index\n";
    } else if (loom_name == "moe_experts_kquant.loom" && eff_cfg.find("mk.pad_gx") == std::string::npos) {
      const char* epg = std::getenv("STRATA_HRX_PAD_GX");
      if (epg && std::atoi(epg) != 0) eff_cfg += "config.def @mk.pad_gx = 1 : index\n";
    }
    std::string key = loom_name + "|" + sym + "|" + eff_cfg;
    auto it = kernels.find(key);
    if (it != kernels.end()) return it->second;
    std::string path = kernel_dir + "/" + loom_name;
    hrx_hal_kernel_t* k = nullptr;
    double pms = 0, cms = 0, lms = 0;
    size_t hbytes = 0;
    char err[1024] = {};
    if (hrx_hal_kernel_jit(rt, path.c_str(), eff_cfg.c_str(), sym.c_str(), &k, &pms, &cms, &lms, &hbytes, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL JIT %s @%s cfg=[%s]: %s\n", loom_name.c_str(), sym.c_str(), eff_cfg.c_str(), err);
      std::exit(1);
    }
    total_jit_ms += (pms + cms + lms);
    jit_count++;
    kernels[key] = k;
    kernel_sym[k] = sym;
    return k;
  }

  void push(std::vector<DispatchItem>& list, hrx_hal_kernel_t* k, std::initializer_list<hrx_hal_buffer_t*> bs) {
    DispatchItem it;
    it.kernel = k;
    it.bufs.assign(bs.begin(), bs.end());
    list.push_back(std::move(it));
  }

  // Emit dense GEMV for any supported GGUF tensor type
  void emit_dense_gemv(std::vector<DispatchItem>& list, const std::string& tname,
                       hrx_hal_buffer_t* x, hrx_hal_buffer_t* y,
                       hrx_hal_buffer_t* q8_scratch_for_x = nullptr,
                       bool x_already_q8 = false) {
    const auto& ti = wmeta.at(tname);
    hrx_hal_buffer_t* wb = weights.at(tname);
    uint64_t cols = ti.dims[0];
    uint64_t rows = ti.dims[1];
    std::ostringstream cfg;
    if (use_dp4a_all) {
      auto ensure_q8 = [&]() -> hrx_hal_buffer_t* {
        if (!x_already_q8 && q8_scratch_for_x != nullptr) {
          std::ostringstream qcfg;
          qcfg << "config.def @dg.cols = " << cols << " : index\n";
          push(list, get_kernel("dense_gemvs.loom", qcfg.str(), "quantize_f32_to_q8_1"), {x, q8_scratch_for_x});
        }
        return q8_scratch_for_x;
      };
      if (ti.type == GGML_F32) {
        cfg << "config.def @dp.rows = " << rows << " : index\n"
            << "config.def @dp.cols = " << cols << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), "gemv_f32_vec4"), {wb, x, y});
        return;
      } else if (ti.type == GGML_BF16) {
        cfg << "config.def @dp.rows = " << rows << " : index\n"
            << "config.def @dp.cols = " << cols << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), "gemv_bf16_vec4"), {wb, x, y});
        return;
      } else if (ti.type == GGML_F16) {
        cfg << "config.def @dp.rows = " << rows << " : index\n"
            << "config.def @dp.cols = " << cols << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), "gemv_f16_vec4"), {wb, x, y});
        return;
      } else if (ti.type == GGML_Q8_0 && q8_scratch_for_x != nullptr) {
        ensure_q8();
        cfg << "config.def @dp.rows = " << rows << " : index\n"
            << "config.def @dp.bpr = " << (cols / 32) << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), "gemv_q8_0_dp4a"), {wb, q8_scratch_for_x, y});
        return;
      } else if (ti.type == GGML_Q6_K && q8_scratch_for_x != nullptr) {
        ensure_q8();
        const char* eq6 = std::getenv("STRATA_HRX_Q6K_2ROW");
        bool use_q6_2r = (hrx_hal_runtime_is_gfx12(rt) != 0) && (!eq6 || std::string(eq6) != "0") &&
                         (rows % 2) == 0 && (cols % 256) == 0;
        if (use_q6_2r) {
          cfg << "config.def @dm.rows = " << rows << " : index\n"
              << "config.def @dm.bpr256 = " << (cols / 256) << " : index\n"
              << "config.def @dm.wg = 256 : index\n";
          push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg.str(), "gemv_q6_k_dp4a_2row_gfx12"), {wb, q8_scratch_for_x, y});
        } else {
          cfg << "config.def @dp.rows = " << rows << " : index\n"
              << "config.def @dp.bpr = " << (cols / 256) << " : index\n";
          push(list, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), "gemv_q6_k_dp4a"), {wb, q8_scratch_for_x, y});
        }
        return;
      } else if (ti.type == GGML_Q5_K && q8_scratch_for_x != nullptr) {
        ensure_q8();
        const char* eq5 = std::getenv("STRATA_HRX_Q5K_2ROW");
        bool use_q5_2r = (hrx_hal_runtime_is_gfx12(rt) != 0) && (!eq5 || std::string(eq5) != "0") &&
                         (rows % 2) == 0 && (cols % 256) == 0;
        if (use_q5_2r) {
          cfg << "config.def @dm.rows = " << rows << " : index\n"
              << "config.def @dm.bpr256 = " << (cols / 256) << " : index\n"
              << "config.def @dm.wg = 256 : index\n";
          push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg.str(), "gemv_q5_k_dp4a_2row_gfx12"), {wb, q8_scratch_for_x, y});
        } else {
          cfg << "config.def @dp.rows = " << rows << " : index\n"
              << "config.def @dp.bpr = " << (cols / 256) << " : index\n";
          push(list, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), "gemv_q5_k_dp4a"), {wb, q8_scratch_for_x, y});
        }
        return;
      } else if (ti.type == GGML_Q4_K && q8_scratch_for_x != nullptr) {
        ensure_q8();
        const char* eq4 = std::getenv("STRATA_HRX_Q4K_2ROW");
        bool use_q4_2r = (hrx_hal_runtime_is_gfx12(rt) != 0) && (!eq4 || std::string(eq4) != "0") &&
                         (rows % 2) == 0 && (cols % 256) == 0;
        if (use_q4_2r) {
          cfg << "config.def @dm.rows = " << rows << " : index\n"
              << "config.def @dm.bpr256 = " << (cols / 256) << " : index\n"
              << "config.def @dm.wg = 256 : index\n";
          push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg.str(), "gemv_q4_k_dp4a_2row_gfx12"), {wb, q8_scratch_for_x, y});
        } else {
          cfg << "config.def @dp.rows = " << rows << " : index\n"
              << "config.def @dp.bpr = " << (cols / 256) << " : index\n";
          push(list, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), "gemv_q4_k_dp4a"), {wb, q8_scratch_for_x, y});
        }
        return;
      } else if (ti.type == GGML_IQ4_XS && q8_scratch_for_x != nullptr) {
        ensure_q8();
        if (use_fuse_v2) {
          cfg << "config.def @dp.rows = " << rows << " : index\n"
              << "config.def @dp.bpr = " << (cols / 256) << " : index\n";
          push(list, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), "gemv_iq4_xs_dp4a_lds"), {wb, b_iq4xs_pair, q8_scratch_for_x, y});
        } else {
          cfg << "config.def @dg.rows = " << rows << " : index\n"
              << "config.def @dg.bpr = " << (cols / 256) << " : index\n";
          push(list, get_kernel("dense_gemvs.loom", cfg.str(), "gemv_iq4_xs_dp4a"), {wb, b_iq4xs_pair, q8_scratch_for_x, y});
        }
        return;
      } else if (ti.type == GGML_IQ3_XXS || ti.type == GGML_IQ3_S || ti.type == GGML_IQ2_S) {
        hrx_hal_buffer_t* q8b = ensure_q8();
        if (!q8b) {
          if (cols == 2048) q8b = b_q8_mixed;
          else if (cols == 4096) q8b = b_q8_4096;
          else if (cols == 8192) q8b = b_q8_xn;
          else if (cols == 256) q8b = b_q8_hclo;
          else if (cols == 512) q8b = b_q8_sh;
          if (!q8b) {
            std::fprintf(stderr, "FATAL emit_dense_gemv no q8 scratch for %s (type=%s, cols=%llu)\n",
                         tname.c_str(), ggml_type_name(ti.type), (unsigned long long)cols);
            std::exit(1);
          }
          std::ostringstream qcfg;
          qcfg << "config.def @dg.cols = " << cols << " : index\n";
          push(list, get_kernel("dense_gemvs.loom", qcfg.str(), "quantize_f32_to_q8_1"), {x, q8b});
        }
        const char* sym = (ti.type == GGML_IQ3_XXS) ? "gemv_iq3_xxs_dp4a"
                        : (ti.type == GGML_IQ3_S)   ? "gemv_iq3_s_dp4a"
                                                    : "gemv_iq2_s_dp4a";
        cfg << "config.def @diq.rows = " << rows << " : index\n"
            << "config.def @diq.bpr = " << (cols / 256) << " : index\n";
        push(list, get_kernel("dense_gemvs_iq.loom", cfg.str(), sym), {wb, iq_grid_buf(ti.type), q8b, y});
        return;
      } else if (ti.type == GGML_Q2_K || ti.type == GGML_IQ2_XXS || ti.type == GGML_IQ2_XS) {
        hrx_hal_buffer_t* q8b = ensure_q8();
        if (!q8b) {
          if (cols == 2048) q8b = b_q8_mixed;
          else if (cols == 4096) q8b = b_q8_4096;
          else if (cols == 8192) q8b = b_q8_xn;
          else if (cols == 256) q8b = b_q8_hclo;
          else if (cols == 512) q8b = b_q8_sh;
          if (!q8b) {
            std::fprintf(stderr, "FATAL emit_dense_gemv no q8 scratch for %s (type=%s, cols=%llu)\n",
                         tname.c_str(), ggml_type_name(ti.type), (unsigned long long)cols);
            std::exit(1);
          }
          std::ostringstream qcfg;
          qcfg << "config.def @dg.cols = " << cols << " : index\n";
          push(list, get_kernel("dense_gemvs.loom", qcfg.str(), "quantize_f32_to_q8_1"), {x, q8b});
        }
        cfg << "config.def @dq2.rows = " << rows << " : index\n"
            << "config.def @dq2.bpr = " << (cols / 256) << " : index\n"
            << "config.def @dq2.wg = 256 : index\n";
        if (ti.type == GGML_Q2_K) {
          push(list, get_kernel("dense_gemvs_q2.loom", cfg.str(), "gemv_q2_k_dp4a"), {wb, q8b, y});
        } else {
          const char* sym = (ti.type == GGML_IQ2_XXS) ? "gemv_iq2_xxs_dp4a" : "gemv_iq2_xs_dp4a";
          push(list, get_kernel("dense_gemvs_q2.loom", cfg.str(), sym), {wb, iq_grid_buf(ti.type), q8b, y});
        }
        return;
      }
    }
    if (ti.type == GGML_F32) {
      cfg << "config.def @dg.rows = " << rows << " : index\n"
          << "config.def @dg.cols = " << cols << " : index\n";
      push(list, get_kernel("dense_gemvs.loom", cfg.str(), "gemv_f32"), {wb, x, y});
    } else if (ti.type == GGML_BF16) {
      cfg << "config.def @dg.rows = " << rows << " : index\n"
          << "config.def @dg.cols = " << cols << " : index\n";
      push(list, get_kernel("dense_gemvs.loom", cfg.str(), "gemv_bf16"), {wb, x, y});
    } else if (ti.type == GGML_Q8_0) {
      cfg << "config.def @dg.rows = " << rows << " : index\n"
          << "config.def @dg.bpr = " << (cols / 32) << " : index\n";
      push(list, get_kernel("dense_gemvs.loom", cfg.str(), "gemv_q8_0"), {wb, x, y});
    } else if (ti.type == GGML_Q4_K) {
      cfg << "config.def @dg.rows = " << rows << " : index\n"
          << "config.def @dg.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("dense_gemvs.loom", cfg.str(), "gemv_q4_k"), {wb, x, y});
    } else if (ti.type == GGML_Q5_K) {
      cfg << "config.def @dg.rows = " << rows << " : index\n"
          << "config.def @dg.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("dense_gemvs.loom", cfg.str(), "gemv_q5_k"), {wb, x, y});
    } else if (ti.type == GGML_Q6_K) {
      cfg << "config.def @dg.rows = " << rows << " : index\n"
          << "config.def @dg.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("dense_gemvs.loom", cfg.str(), "gemv_q6_k"), {wb, x, y});
    } else if (ti.type == GGML_IQ4_XS) {
      if (use_dp4a && q8_scratch_for_x != nullptr) {
        std::ostringstream qcfg;
        qcfg << "config.def @dg.cols = " << cols << " : index\n";
        push(list, get_kernel("dense_gemvs.loom", qcfg.str(), "quantize_f32_to_q8_1"), {x, q8_scratch_for_x});
        cfg << "config.def @dg.rows = " << rows << " : index\n"
            << "config.def @dg.bpr = " << (cols / 256) << " : index\n";
        push(list, get_kernel("dense_gemvs.loom", cfg.str(), "gemv_iq4_xs_dp4a"), {wb, b_iq4xs_pair, q8_scratch_for_x, y});
      } else {
        cfg << "config.def @dg.rows = " << rows << " : index\n"
            << "config.def @dg.bpr = " << (cols / 256) << " : index\n";
        push(list, get_kernel("dense_gemvs.loom", cfg.str(), "gemv_iq4_xs"), {wb, b_iq4nl_lut, x, y});
      }
    } else {
      std::fprintf(stderr, "FATAL unsupported dense type %s (id=%u) for %s\n",
                   ggml_type_name(ti.type), ti.type, tname.c_str());
      std::exit(1);
    }
  }

  static bool is_kquant_moe(uint32_t t) {
    return t == GGML_IQ4_XS || t == GGML_Q4_K || t == GGML_Q5_K;
  }

  static bool is_mf8_iq_type(uint32_t t) {
    return t == GGML_IQ2_XS || t == GGML_IQ2_S || t == GGML_IQ3_XXS || t == GGML_IQ3_S;
  }

  hrx_hal_buffer_t* moe_aux_buf(uint32_t t) {
    if (t == GGML_IQ4_XS) return b_iq4xs_pair;
    if (t == GGML_Q4_K || t == GGML_Q5_K) return nullptr;
    return iq_grid_buf(t);
  }

  hrx_hal_buffer_t* iq_grid_buf(uint32_t t) {
    switch (t) {
      case GGML_IQ3_S: return b_iq3s_grid;
      case GGML_IQ2_S: return b_iq2s_grid;
      case GGML_IQ2_XS: return b_iq2xs_grid;
      case GGML_IQ2_XXS: return b_iq2xxs_grid;
      case GGML_IQ3_XXS: return b_iq3xxs_grid;
      case GGML_IQ1_S: case GGML_IQ1_M: return b_iq1s_grid;
      default:
        std::fprintf(stderr, "FATAL unknown IQ type %s (id=%u)\n", ggml_type_name(t), t);
        std::exit(1);
    }
  }

  std::string iq_suffix(uint32_t t) {
    switch (t) {
      case GGML_IQ3_S: return "iq3_s";
      case GGML_IQ2_S: return "iq2_s";
      case GGML_IQ2_XS: return "iq2_xs";
      case GGML_IQ2_XXS: return "iq2_xxs";
      case GGML_IQ3_XXS: return "iq3_xxs";
      case GGML_IQ1_S: return "iq1_s";
      case GGML_IQ1_M: return "iq1_m";
      case GGML_IQ4_XS: return "iq4_xs";
      case GGML_Q4_K: return "q4_k";
      case GGML_Q5_K: return "q5_k";
      default:
        std::fprintf(stderr, "FATAL unknown IQ suffix %s (id=%u)\n", ggml_type_name(t), t);
        std::exit(1);
    }
  }

  void push_moe_gu(std::vector<DispatchItem>& list, uint32_t gu_type, bool t4,
                   hrx_hal_buffer_t* wg, hrx_hal_buffer_t* wu,
                   hrx_hal_buffer_t* topk_ids, hrx_hal_buffer_t* q8_in, hrx_hal_buffer_t* out_inter) {
    if (is_kquant_moe(gu_type)) {
      std::string sfx = iq_suffix(gu_type);
      std::string sym = t4 ? ("fused_moe_gu_swiglu_" + sfx + "_dp4a_t4")
                           : ((gu_type == GGML_Q4_K) ? "fused_moe_gu_swiglu_q4_k_dp4a_v2"
                                                     : ("fused_moe_gu_swiglu_" + sfx + "_dp4a"));
      auto* k = get_kernel("moe_experts_kquant.loom", "", sym);
      if (gu_type == GGML_IQ4_XS) {
        push(list, k, {wg, wu, b_iq4xs_pair, topk_ids, q8_in, out_inter});
      } else {
        push(list, k, {wg, wu, topk_ids, q8_in, out_inter});
      }
      return;
    }
    const char* loom = t4 ? "moe_experts_t4.loom" : "moe_experts_dp4a.loom";
    const char* epair = std::getenv("STRATA_HRX_MOE_T4_PAIR");
    const bool use_t4_pair = t4 && epair && std::string(epair) == "1" &&
                             (gu_type == GGML_IQ3_S || gu_type == GGML_IQ2_XS);
    std::string sym = "fused_moe_gu_swiglu_" + iq_suffix(gu_type) +
                      (use_t4_pair ? "_dp4a_t4_pair" : (t4 ? "_dp4a_t4" : "_dp4a"));
    push(list, get_kernel(loom, "", sym), {wg, wu, iq_grid_buf(gu_type), topk_ids, q8_in, out_inter});
  }

  void push_moe_dn_addsh(std::vector<DispatchItem>& list, uint32_t dn_type, bool t4,
                         hrx_hal_buffer_t* wd, hrx_hal_buffer_t* topk_ids, hrx_hal_buffer_t* topk_w,
                         hrx_hal_buffer_t* q8_inter, hrx_hal_buffer_t* sh_out, hrx_hal_buffer_t* out_y) {
    if (is_kquant_moe(dn_type)) {
      std::string sfx = iq_suffix(dn_type);
      std::string sym = "fused_moe_down_combine_addsh_" + sfx + (t4 ? "_dp4a_t4" : "_dp4a");
      auto* k = get_kernel("moe_experts_kquant.loom", "", sym);
      if (dn_type == GGML_IQ4_XS) {
        push(list, k, {wd, b_iq4xs_pair, topk_ids, topk_w, q8_inter, sh_out, out_y});
      } else {
        push(list, k, {wd, topk_ids, topk_w, q8_inter, sh_out, out_y});
      }
      return;
    }
    const char* loom = t4 ? "moe_experts_t4.loom" : "moe_experts_dp4a.loom";
    const char* epair = std::getenv("STRATA_HRX_MOE_T4_PAIR");
    const bool use_t4_pair = t4 && epair && std::string(epair) == "1" &&
                             (dn_type == GGML_IQ3_S || dn_type == GGML_IQ2_XS);
    std::string sym = "fused_moe_down_combine_addsh_" + iq_suffix(dn_type) +
                      (use_t4_pair ? "_dp4a_t4_pair" : (t4 ? "_dp4a_t4" : "_dp4a"));
    push(list, get_kernel(loom, "", sym), {wd, iq_grid_buf(dn_type), topk_ids, topk_w, q8_inter, sh_out, out_y});
  }

  void push_moe_gu_hyb(std::vector<DispatchItem>& list, uint32_t gu_type,
                       hrx_hal_buffer_t* wg_gtt, hrx_hal_buffer_t* wu_gtt,
                       hrx_hal_buffer_t* wg_v, hrx_hal_buffer_t* wu_v,
                       hrx_hal_buffer_t* slot_map, hrx_hal_buffer_t* topk_ids,
                       hrx_hal_buffer_t* q8_in, hrx_hal_buffer_t* out_inter,
                       hrx_hal_buffer_t* hit_cnt = nullptr, bool t4 = false) {
    std::string sym = "fused_moe_gu_swiglu_" + iq_suffix(gu_type) +
                      (t4 ? "_dp4a_t4_hyb_cnt" : (hit_cnt ? "_dp4a_hyb_cnt" : "_dp4a_hyb"));
    auto* k = get_kernel("moe_experts_kquant.loom", "", sym);
    if (gu_type == GGML_IQ4_XS) {
      if (hit_cnt) push(list, k, {wg_gtt, wu_gtt, wg_v, wu_v, b_iq4xs_pair, slot_map, hit_cnt, topk_ids, q8_in, out_inter});
      else         push(list, k, {wg_gtt, wu_gtt, wg_v, wu_v, b_iq4xs_pair, slot_map, topk_ids, q8_in, out_inter});
    } else {
      if (hit_cnt) push(list, k, {wg_gtt, wu_gtt, wg_v, wu_v, slot_map, hit_cnt, topk_ids, q8_in, out_inter});
      else         push(list, k, {wg_gtt, wu_gtt, wg_v, wu_v, slot_map, topk_ids, q8_in, out_inter});
    }
  }

  void push_moe_dn_addsh_hyb(std::vector<DispatchItem>& list, uint32_t dn_type,
                             hrx_hal_buffer_t* wd_gtt, hrx_hal_buffer_t* wd_v,
                             hrx_hal_buffer_t* slot_map, hrx_hal_buffer_t* topk_ids,
                             hrx_hal_buffer_t* topk_w, hrx_hal_buffer_t* q8_inter,
                             hrx_hal_buffer_t* sh_out, hrx_hal_buffer_t* out_y,
                             bool t4 = false) {
    std::string sym = "fused_moe_down_combine_addsh_" + iq_suffix(dn_type) +
                      (t4 ? "_dp4a_t4_hyb" : "_dp4a_hyb");
    auto* k = get_kernel("moe_experts_kquant.loom", "", sym);
    if (dn_type == GGML_IQ4_XS) {
      push(list, k, {wd_gtt, wd_v, b_iq4xs_pair, slot_map, topk_ids, topk_w, q8_inter, sh_out, out_y});
    } else {
      push(list, k, {wd_gtt, wd_v, slot_map, topk_ids, topk_w, q8_inter, sh_out, out_y});
    }
  }

  void init_luts_and_scratch() {
    b_iq3s_grid = upload_new(kIq3sGridU32, sizeof(kIq3sGridU32));
    b_iq2s_grid = upload_new(kIq2sGridU32, sizeof(kIq2sGridU32));
    b_iq2xs_grid = upload_new(kIq2xsGridU32, sizeof(kIq2xsGridU32));
    b_iq2xxs_grid = upload_new(kIq2xxsGridU32, sizeof(kIq2xxsGridU32));
    b_iq3xxs_grid = upload_new(kIq3xxsGridU32, sizeof(kIq3xxsGridU32));
    b_iq1s_grid = upload_new(kIq1sGridI8, sizeof(kIq1sGridI8));
    b_iq4nl_lut = upload_new(kValuesIq4nlI8, sizeof(kValuesIq4nlI8));
    // Build 512-byte pair LUT for manito-spark IQ4_XS DP4A
    uint16_t pair_lut[256];
    for (int hi = 0; hi < 16; ++hi) {
      for (int lo = 0; lo < 16; ++lo) {
        uint8_t a = (uint8_t)kValuesIq4nlI8[lo];
        uint8_t b = (uint8_t)kValuesIq4nlI8[hi];
        pair_lut[lo | (hi << 4)] = (uint16_t)a | ((uint16_t)b << 8);
      }
    }
    b_iq4xs_pair = upload_new(pair_lut, sizeof(pair_lut));

    b_R = alloc_buf(4 * 2048 * 4, true);
    b_xn = alloc_buf(4 * 2048 * 4, false);
    b_hc_v = alloc_buf(260 * 4, false);
    b_hc_lo = alloc_buf(256 * 4, false);
    b_hc_inj = alloc_buf(4 * 4, false);
    b_hc_up = alloc_buf(4 * 2048 * 4, false);
    b_mixed = alloc_buf(2048 * 4, false);
    b_q8_mixed = alloc_buf((2048 / 32) * 36, false);
    b_q8_4096 = alloc_buf((4096 / 32) * 36, false);
    b_q8_xn = alloc_buf((8192 / 32) * 36, false);
    b_q8_hclo = alloc_buf((256 / 32) * 36, false);
    b_q8_sh = alloc_buf((512 / 32) * 36, false);
    b_block_out = alloc_buf(2048 * 4, false);

    b_ple_emb = alloc_buf(2048 * 4, true);
    b_ple_key = alloc_buf(8192 * 4, false);
    b_ple_val = alloc_buf(2048 * 4, false);
    b_ple_gated = alloc_buf(8192 * 4, false);
    b_ple_norm = alloc_buf(8192 * 4, false);
    b_ple_hist = alloc_buf(8192 * 9 * 4, true);

    b_qkv_gate = alloc_buf(12288 * 4, false);
    b_qkv_conv = alloc_buf(8192 * 4, false);
    b_ba = alloc_buf(64 * 4, false);
    b_gdn_y = alloc_buf(4096 * 4, false);

    b_q_full = alloc_buf(8192 * 4, false);
    b_k_raw = alloc_buf(512 * 4, false);
    b_v_raw = alloc_buf(512 * 4, false);
    b_q_rot = alloc_buf(4096 * 4, false);
    b_qsa_y = alloc_buf(4096 * 4, false);
    if (const char* es = std::getenv("STRATA_HRX_QSA_Q4ROT_SPLIT")) {
      int sp = std::atoi(es);
      if (sp > 0 && hrx_hal_runtime_is_gfx12(rt) != 0) qsa_q4rot_split = sp;
    } else if (kv_type == strata::dt::KV_Q4ROT && hrx_hal_runtime_is_gfx12(rt) != 0) {
      qsa_q4rot_split = (max_seq >= 16384) ? 16 : 8;
    }
    if (kv_type == strata::dt::KV_Q4ROT && qsa_q4rot_split > 0) {
      const size_t part_bytes = (size_t)16 * (size_t)qsa_q4rot_split * (size_t)(256 + 2) * sizeof(float);
      b_qsa_part = alloc_buf(part_bytes, false);
    }

    // Precompute exact float64 NEOX partial RoPE cos/sin table [max_seq][32][2], freq_base = 1e7, n_rot = 64
    std::vector<float> cs((size_t)max_seq * 32 * 2);
    for (int pos = 0; pos < max_seq; ++pos) {
      for (int i = 0; i < 32; ++i) {
        double freq = std::pow(10000000.0, -2.0 * (double)i / 64.0);
        double ang = (double)pos * freq;
        cs[((size_t)pos * 32 + i) * 2 + 0] = (float)std::cos(ang);
        cs[((size_t)pos * 32 + i) * 2 + 1] = (float)std::sin(ang);
      }
    }
    b_cos_sin = upload_new(cs.data(), cs.size() * sizeof(float));
    b_pos = alloc_buf(4, true);

    b_router_logits = alloc_buf(256 * 4, false);
    { int32_t z0 = 0; b_router_cta_ctr = upload_new(&z0, sizeof(z0)); }
    b_topk_ids = alloc_buf(8 * 4, false);
    b_topk_w = alloc_buf(8 * 4, false);
    b_shexp_gate = alloc_buf(4, false);
    b_moe_inter = alloc_buf(8 * 512 * 4, false);
    b_moe_out = alloc_buf(2048 * 4, false);
    b_sh_inter = alloc_buf(512 * 4, false);

    b_logits = alloc_buf(248320 * 4, false);
    b_arg_val = alloc_buf(256 * 4, false);
    b_arg_idx = alloc_buf(256 * 4, false);
    b_out_id = alloc_buf(4, false);

    for (int l = 0; l < 40; ++l) {
      if (l % 4 != 3) {
        b_gdn_state[l] = alloc_buf((size_t)32 * 128 * 128 * 4, true);
        b_gdn_conv_st[l] = alloc_buf((size_t)8192 * 3 * 4, true);
      }
    }
  }

  void reset_states() {
    pf_d0_valid = false;
    zero_buf(b_ple_hist, 8192 * 9 * 4);
    size_t kv_zbytes = (qsa_kv_half_bytes > 0) ? qsa_kv_half_bytes : ((size_t)max_seq * 2 * 256 * 4);
    if (b_qsa_kcache_40) zero_buf(b_qsa_kcache_40, kv_zbytes);
    if (b_qsa_vcache_40) zero_buf(b_qsa_vcache_40, kv_zbytes);
    for (int l = 0; l < 40; ++l) {
      if (l % 4 != 3) {
        zero_buf(b_gdn_state[l], (size_t)32 * 128 * 128 * 4);
        zero_buf(b_gdn_conv_st[l], (size_t)8192 * 3 * 4);
      }
    }
  }

  void load_weights(GgufFile& gguf) {
    // Verify required base tensors exist before allocating VRAM.
    static const char* kRequired[] = {
        "token_embd.weight", "output.weight",
        "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"
    };
    for (const char* req : kRequired) {
      if (gguf.tensors.find(req) == gguf.tensors.end()) {
        std::fprintf(stderr, "FATAL missing required GGUF tensor: %s\n", req);
        std::exit(1);
      }
    }
    double t0 = now_ms();
    const size_t kChunk = 64ULL * 1024 * 1024;
    std::vector<uint8_t> staging(kChunk);
    char err[512] = {};
    size_t loaded_tensors = 0;
    size_t loaded_bytes = 0;

    auto upload_tensor_to = [&](const GgufTensorInfo& ti, hrx_hal_buffer_t* b) {
      uint64_t file_pos = gguf.data_offset + ti.offset;
      if (hrx_fseek64(gguf.fp, (int64_t)file_pos, SEEK_SET) != 0) {
        std::fprintf(stderr, "FATAL seek failed for %s\n", ti.name.c_str());
        std::exit(1);
      }
      uint64_t rem = ti.nbytes;
      uint64_t off = 0;
      while (rem > 0) {
        size_t n = (size_t)std::min<uint64_t>(rem, kChunk);
        if (std::fread(staging.data(), 1, n, gguf.fp) != n) {
          std::fprintf(stderr, "FATAL fread failed for %s\n", ti.name.c_str());
          std::exit(1);
        }
        if (hrx_hal_buffer_upload_slice(rt, b, (size_t)off, staging.data(), n, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL upload_slice %s: %s\n", ti.name.c_str(), err);
          std::exit(1);
        }
        off += n;
        rem -= n;
      }
    };
    auto read_tensor_host = [&](const GgufTensorInfo& ti, std::vector<uint8_t>& out) {
      out.resize((size_t)ti.nbytes);
      uint64_t file_pos = gguf.data_offset + ti.offset;
      if (hrx_fseek64(gguf.fp, (int64_t)file_pos, SEEK_SET) != 0 ||
          (ti.nbytes > 0 && std::fread(out.data(), 1, (size_t)ti.nbytes, gguf.fp) != (size_t)ti.nbytes)) {
        std::fprintf(stderr, "FATAL host fread failed for %s\n", ti.name.c_str());
        std::exit(1);
      }
    };
    auto alloc_vram_try = [&](size_t bytes) -> hrx_hal_buffer_t* {
      hrx_hal_buffer_t* b = nullptr;
      if (hrx_hal_buffer_create(rt, bytes, &b, err, sizeof(err)) != 0) return nullptr;
      owned_buffers.push_back(b);
      total_vram_bytes += bytes;
      return b;
    };
    auto drop_buf = [&](hrx_hal_buffer_t*& b, size_t bytes, bool is_vram) {
      if (!b) return;
      auto it = std::find(owned_buffers.begin(), owned_buffers.end(), b);
      if (it != owned_buffers.end()) owned_buffers.erase(it);
      hrx_hal_buffer_destroy(b);
      if (is_vram) total_vram_bytes -= std::min(total_vram_bytes, bytes);
      else offloaded_gtt_bytes -= std::min(offloaded_gtt_bytes, bytes);
      b = nullptr;
    };
    auto alloc_gtt_try = [&](size_t bytes) -> hrx_hal_buffer_t* {
      hrx_hal_buffer_t* b = nullptr;
      if (hrx_hal_buffer_create_spill(rt, bytes, &b, err, sizeof(err)) != 0) return nullptr;
      owned_buffers.push_back(b);
      offloaded_gtt_bytes += bytes;
      return b;
    };

    // Pass 1: Load all always-resident small weights (skip PLE, indexer, token_embd, and routed MoE exps).
    for (const auto& kv : gguf.tensors) {
      const auto& ti = kv.second;
      if (!load_mtp && ti.name.rfind("blk.40.", 0) == 0) continue;
      if (ti.name.find(".indexer.") != std::string::npos) continue;
      if (ti.name == "per_layer_token_embd.weight") continue; // Single-file PLE stays on host
      if (ti.name == "token_embd.weight") {
        wmeta[ti.name] = ti;
        continue;
      }
      if (ti.name.find("ffn_gate_exps.weight") != std::string::npos ||
          ti.name.find("ffn_up_exps.weight") != std::string::npos ||
          ti.name.find("ffn_down_exps.weight") != std::string::npos) {
        wmeta[ti.name] = ti;
        continue;
      }
      hrx_hal_buffer_t* b = alloc_buf(ti.nbytes, false);
      upload_tensor_to(ti, b);
      weights[ti.name] = b;
      wmeta[ti.name] = ti;
      loaded_tensors++;
      loaded_bytes += ti.nbytes;
    }

    // Pass 1.5: Allocate Full-Attention (QSA) KV caches (10 main layers + optional blk.40 MTP)
    // BEFORE routed MoE experts so --kv-offload auto evicts KV to GTT before any MoE weights.
    if (kv_type == strata::dt::KV_Q4_0 || kv_type == strata::dt::KV_FP8) {
      std::fprintf(stderr, "FATAL --kv-type %s is not supported for qwen4 (QSA) models (use f32|f16|q8_0|q4rot)\n",
                   strata::dt::kv_type_name(kv_type));
      std::exit(1);
    }
    qsa_kv_half_bytes = (size_t)max_seq * 2ULL * strata::dt::kv_row_bytes(kv_type, 256);
    std::vector<int> qsa_layers;
    for (int l = 0; l < 40; ++l) {
      if (l % 4 == 3) qsa_layers.push_back(l);
    }
    bool need_mtp_kv = (load_mtp && use_mtp3);
    if (need_mtp_kv) qsa_layers.push_back(40);
    uint64_t all_moe_bytes = 0;
    int max_l = load_mtp ? 41 : 40;
    for (int l = 0; l < max_l; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      auto ig = wmeta.find(pfx + "ffn_gate_exps.weight");
      auto iu = wmeta.find(pfx + "ffn_up_exps.weight");
      auto id = wmeta.find(pfx + "ffn_down_exps.weight");
      if (ig != wmeta.end() && iu != wmeta.end() && id != wmeta.end()) {
        all_moe_bytes += ig->second.nbytes + iu->second.nbytes + id->second.nbytes;
      }
    }
    uint64_t total_kv_bytes = (uint64_t)qsa_layers.size() * (uint64_t)qsa_kv_half_bytes * 2ULL;
    std::unordered_map<int, bool> qsa_to_gtt;
    for (int ql : qsa_layers) qsa_to_gtt[ql] = (kv_offload_mode == strata::dt::KV_OFFLOAD_GTT);
    if (kv_offload_mode == strata::dt::KV_OFFLOAD_AUTO && offload_policy != "none" && vram_budget_bytes > 0) {
      uint64_t needed = (uint64_t)total_vram_bytes + all_moe_bytes + total_kv_bytes;
      if (needed > vram_budget_bytes) {
        uint64_t deficit = needed - vram_budget_bytes;
        uint64_t saved = 0;
        for (int i = (int)qsa_layers.size() - 1; i >= 0 && saved < deficit; --i) {
          qsa_to_gtt[qsa_layers[(size_t)i]] = true;
          saved += (uint64_t)qsa_kv_half_bytes * 2ULL;
        }
      }
    }
    qsa_kv_vram_bytes = 0;
    qsa_kv_gtt_bytes = 0;
    qsa_kv_layers_vram = 0;
    qsa_kv_layers_gtt = 0;
    for (int ql : qsa_layers) {
      hrx_hal_buffer_t* bk = nullptr;
      hrx_hal_buffer_t* bv = nullptr;
      bool placed_gtt = false;
      if (qsa_to_gtt[ql]) {
        bk = alloc_gtt_try(qsa_kv_half_bytes);
        bv = bk ? alloc_gtt_try(qsa_kv_half_bytes) : nullptr;
        if (bk && bv) {
          placed_gtt = true;
        } else {
          drop_buf(bk, qsa_kv_half_bytes, false);
          drop_buf(bv, qsa_kv_half_bytes, false);
        }
      }
      if (!bk || !bv) {
        bk = alloc_buf(qsa_kv_half_bytes, ql == 40);
        bv = alloc_buf(qsa_kv_half_bytes, ql == 40);
      }
      if (ql == 40) {
        b_qsa_kcache_40 = bk;
        b_qsa_vcache_40 = bv;
      } else {
        b_qsa_kcache[ql] = bk;
        b_qsa_vcache[ql] = bv;
      }
      if (placed_gtt) {
        qsa_kv_gtt_bytes += (uint64_t)qsa_kv_half_bytes * 2ULL;
        qsa_kv_layers_gtt++;
      } else {
        qsa_kv_vram_bytes += (uint64_t)qsa_kv_half_bytes * 2ULL;
        qsa_kv_layers_vram++;
      }
    }
    std::printf("[KV-Q4] type=%s offload=%s max_seq=%d vram_mib=%.1f gtt_mib=%.1f (vram_layers=%d gtt_layers=%d)\n",
                strata::dt::kv_type_name(kv_type), strata::dt::kv_offload_name(kv_offload_mode), max_seq,
                qsa_kv_vram_bytes / (1024.0 * 1024.0), qsa_kv_gtt_bytes / (1024.0 * 1024.0),
                qsa_kv_layers_vram, qsa_kv_layers_gtt);

    // Pass 2: Place routed MoE experts per layer (VRAM -> GTT spill -> 8-expert DMA staging).
    // Note: blk.40 MTP KV is already allocated (VRAM or GTT) in Pass 1.5, so no double-reserve needed.
    uint64_t mtp_kv_reserve = 0ULL;
    uint64_t max_stg_gu = 0, max_stg_dn = 0;
    // Auto-select optimal full-VRAM MoE layer count V* when GTT-HYB is enabled and STRATA_HRX_VRAM_MOE_CAP is unset.
    int auto_vram_moe_cap = -1;
    {
      const char* ec_env = std::getenv("STRATA_HRX_VRAM_MOE_CAP");
      const char* eh_env = std::getenv("STRATA_HRX_GTT_HYB_SLOTS");
      const bool hyb_auto_on = (!eh_env || std::string(eh_env) != "0");
      if ((!ec_env || !*ec_env) && hyb_auto_on && offload_policy != "none" && vram_budget_bytes > 0) {
        std::vector<uint64_t> lb;
        std::vector<bool> kq_ok;
        for (int l = 0; l < std::min(max_l, 40); ++l) {
          std::string pfx = "blk." + std::to_string(l) + ".";
          auto ig = wmeta.find(pfx + "ffn_gate_exps.weight");
          auto iu = wmeta.find(pfx + "ffn_up_exps.weight");
          auto id = wmeta.find(pfx + "ffn_down_exps.weight");
          if (ig == wmeta.end() || iu == wmeta.end() || id == wmeta.end()) continue;
          lb.push_back(ig->second.nbytes + iu->second.nbytes + id->second.nbytes);
          kq_ok.push_back(is_kquant_moe(ig->second.type) && is_kquant_moe(id->second.type));
        }
        const int n_tot = (int)lb.size();
        const uint64_t b_moe = (vram_budget_bytes > (uint64_t)total_vram_bytes + mtp_kv_reserve)
                                   ? (vram_budget_bytes - (uint64_t)total_vram_bytes - mtp_kv_reserve)
                                   : 0ULL;
        std::vector<uint64_t> pref((size_t)n_tot + 1, 0ULL);
        for (int i = 0; i < n_tot; ++i) pref[(size_t)i + 1] = pref[(size_t)i] + lb[(size_t)i];
        if (n_tot > 0 && pref[(size_t)n_tot] > b_moe) {
          int v_max = 0;
          while (v_max < n_tot && pref[(size_t)v_max + 1] <= b_moe) v_max++;
          bool all_tail_kq = true;
          for (int i = v_max; i < n_tot; ++i) if (!kq_ok[(size_t)i]) all_tail_kq = false;
          if (all_tail_kq && v_max > 0) {
            int best_v = v_max;
            double best_cost = 1e30;
            int best_s = 0;
            double best_h = 0.0;
            const double alpha = 0.08;
            const double c_hyb = 0.015;
            for (int v = std::max(0, v_max - 8); v <= v_max; ++v) {
              const int n_gtt = n_tot - v;
              const uint64_t tail_bytes = pref[(size_t)n_tot] - pref[(size_t)v];
              const double avg_eb = (double)tail_bytes / ((double)n_gtt * 256.0);
              const double rem = (double)(b_moe - pref[(size_t)v]) * 0.9;
              int s = (avg_eb > 0.0) ? (int)std::min(255.0, std::floor(rem / ((double)n_gtt * avg_eb))) : 0;
              double h = (s > 0) ? std::pow((double)s / 256.0, 0.28) : 0.0;
              double cost = (double)n_gtt * ((1.0 - h) + alpha * h + (s > 0 ? c_hyb : 0.0)) + (double)v * alpha;
              if (cost < best_cost) {
                best_cost = cost;
                best_v = v;
                best_s = s;
                best_h = h;
              }
            }
            if (best_v < v_max && best_s >= 16) {
              auto_vram_moe_cap = best_v;
              std::printf("[GTT-HYB] auto-cap V*=%d/%d (max_fit=%d) -> %d hyb layers, ~%d slots/layer (est hit=%.1f%%)\n",
                          best_v, n_tot, v_max, n_tot - best_v, best_s, best_h * 100.0);
            }
          }
        }
      }
    }
    for (int l = 0; l < max_l; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      auto ig = wmeta.find(pfx + "ffn_gate_exps.weight");
      auto iu = wmeta.find(pfx + "ffn_up_exps.weight");
      auto id = wmeta.find(pfx + "ffn_down_exps.weight");
      if (ig == wmeta.end() || iu == wmeta.end() || id == wmeta.end()) continue;
      const auto& tg = ig->second;
      const auto& tu = iu->second;
      const auto& td = id->second;
      uint64_t layer_bytes = tg.nbytes + tu.nbytes + td.nbytes;
      int vram_moe_cap = auto_vram_moe_cap;
      if (const char* ec = std::getenv("STRATA_HRX_VRAM_MOE_CAP")) {
        if (*ec) vram_moe_cap = std::max(0, std::atoi(ec));
      }
      bool fits_budget = ((vram_moe_cap < 0) || (n_moe_vram < vram_moe_cap)) &&
                         ((offload_policy == "none") ||
                          (vram_budget_bytes == 0) ||
                          ((uint64_t)total_vram_bytes + mtp_kv_reserve + layer_bytes <= vram_budget_bytes));
      if (fits_budget) {
        hrx_hal_buffer_t* bg = alloc_vram_try((size_t)tg.nbytes);
        hrx_hal_buffer_t* bu = bg ? alloc_vram_try((size_t)tu.nbytes) : nullptr;
        hrx_hal_buffer_t* bd = bu ? alloc_vram_try((size_t)td.nbytes) : nullptr;
        if (bg && bu && bd) {
          upload_tensor_to(tg, bg);
          upload_tensor_to(tu, bu);
          upload_tensor_to(td, bd);
          weights[tg.name] = bg;
          weights[tu.name] = bu;
          weights[td.name] = bd;
          moe_loc[l] = MOE_VRAM;
          loaded_tensors += 3;
          loaded_bytes += layer_bytes;
          n_moe_vram++;
          continue;
        }
        drop_buf(bg, (size_t)tg.nbytes, true);
        drop_buf(bu, (size_t)tu.nbytes, true);
        drop_buf(bd, (size_t)td.nbytes, true);
        fits_budget = false;
      }

      if (offload_policy == "auto" || offload_policy == "gtt") {
        hrx_hal_buffer_t* bg = alloc_gtt_try((size_t)tg.nbytes);
        hrx_hal_buffer_t* bu = bg ? alloc_gtt_try((size_t)tu.nbytes) : nullptr;
        hrx_hal_buffer_t* bd = bu ? alloc_gtt_try((size_t)td.nbytes) : nullptr;
        if (bg && bu && bd) {
          upload_tensor_to(tg, bg);
          upload_tensor_to(tu, bu);
          upload_tensor_to(td, bd);
          weights[tg.name] = bg;
          weights[tu.name] = bu;
          weights[td.name] = bd;
          moe_loc[l] = MOE_GTT;
          loaded_tensors += 3;
          loaded_bytes += layer_bytes;
          n_moe_gtt++;
          continue;
        }
        drop_buf(bg, (size_t)tg.nbytes, false);
        drop_buf(bu, (size_t)tu.nbytes, false);
        drop_buf(bd, (size_t)td.nbytes, false);
      }

      // Fallback: host RAM + 8-expert GPU DMA staging
      auto& mh = moe_host[l];
      read_tensor_host(tg, mh.gate);
      read_tensor_host(tu, mh.up);
      read_tensor_host(td, mh.down);
      uint64_t n_exp = (tg.dims.size() >= 3 && tg.dims[2] > 0) ? tg.dims[2] : 256;
      mh.n_exp = n_exp;
      mh.exp_bytes_gu = tg.nbytes / n_exp;
      mh.exp_bytes_dn = td.nbytes / n_exp;
      mh.gu_type = tg.type;
      mh.dn_type = td.type;
      max_stg_gu = std::max(max_stg_gu, mh.exp_bytes_gu * 8);
      max_stg_dn = std::max(max_stg_dn, mh.exp_bytes_dn * 8);
      moe_loc[l] = MOE_STAGING;
      offloaded_staging_bytes += layer_bytes;
      n_moe_staging++;
    }

    if (n_moe_staging > 0) {
      for (int i = 0; i < 41; ++i) { stg_layer_to_pool[i] = -1; moe_slru_cap[i] = 8; }
      std::vector<int> stg_exec_layers;
      for (int l = 0; l < 40; ++l) {
        if (moe_loc[l] == MOE_STAGING) stg_exec_layers.push_back(l);
      }
      int req_slru_slots = 0;
      bool slru_auto = true;
      if (const char* es = std::getenv("STRATA_HRX_SLRU_SLOTS")) {
        if (*es) {
          if (std::string(es) == "auto") {
            slru_auto = true;
          } else {
            slru_auto = false;
            req_slru_slots = std::max(0, std::atoi(es));
          }
        }
      }
      if (slru_auto && !stg_exec_layers.empty() && vram_budget_bytes > 0) {
        uint64_t min_bytes = 0;
        uint64_t sum_exp_bytes = 0;
        for (int l : stg_exec_layers) {
          const uint64_t eb = moe_host[l].exp_bytes_gu * 2ULL + moe_host[l].exp_bytes_dn;
          min_bytes += eb * 8ULL;
          sum_exp_bytes += eb;
        }
        const uint64_t avg_eb = sum_exp_bytes / (uint64_t)stg_exec_layers.size();
        const uint64_t used_base = (uint64_t)total_vram_bytes + min_bytes;
        if (avg_eb > 0 && vram_budget_bytes > used_base) {
          const uint64_t avail = vram_budget_bytes - used_base;
          const uint64_t cap_bytes = std::min<uint64_t>(avail * 9ULL / 10ULL, 1024ULL * 1024ULL * 1024ULL);
          const uint64_t extra = cap_bytes / avg_eb;
          if (extra > 0) {
            const uint64_t max_possible = (uint64_t)stg_exec_layers.size() * 256ULL;
            req_slru_slots = (int)std::min<uint64_t>((uint64_t)stg_exec_layers.size() * 8ULL + extra, max_possible);
          }
        }
      }
      if (req_slru_slots > 0 && !stg_exec_layers.empty()) {
        const int32_t n_stg = (int32_t)stg_exec_layers.size();
        const int32_t total_slots = std::max<int32_t>(req_slru_slots, n_stg * 8);
        const int32_t outer_front = std::min<int32_t>(2, n_stg);
        const int32_t outer_back = std::min<int32_t>(2, std::max<int32_t>(0, n_stg - outer_front));
        auto quotas = strata::moe::compute_outer_layer_quotas(n_stg, total_slots, outer_front, outer_back, 2.0f, 8);
        if ((int32_t)quotas.size() == n_stg) {
          strata::moe::SlruConfig sc;
          sc.mode = strata::moe::PartitionMode::PerLayer;
          sc.num_layers = n_stg;
          sc.per_layer_capacities = quotas;
          sc.probation_ratio = 0.35f;
          sc.outer_front_layers = outer_front;
          sc.outer_back_layers = outer_back;
          moe_slru_cache.init(sc);
          if (moe_slru_cache.capacity() >= n_stg * 8) {
            use_moe_slru = true;
            for (int i = 0; i < n_stg; ++i) {
              int l = stg_exec_layers[(size_t)i];
              stg_layer_to_pool[l] = i;
              moe_slru_cap[l] = quotas[(size_t)i];
            }
            std::printf("[SLRU-MOE] enabled PerLayer%s layers=%d total_slots=%d (outer=%d+%d)\n",
                        slru_auto ? " (auto)" : "", n_stg, total_slots, outer_front, outer_back);
          }
        }
      }
      for (int l = 0; l < 41; ++l) {
        if (moe_loc[l] != MOE_STAGING) continue;
        const auto& mh = moe_host[l];
        size_t cap = (size_t)std::max(8, moe_slru_cap[l]);
        if (use_moe_slru || l < 40) {
          b_moe_stg_gate[l] = alloc_buf(cap * (size_t)mh.exp_bytes_gu, false);
          b_moe_stg_up[l] = alloc_buf(cap * (size_t)mh.exp_bytes_gu, false);
          b_moe_stg_down[l] = alloc_buf(cap * (size_t)mh.exp_bytes_dn, false);
        }
      }
      int32_t ids07[8] = {0, 1, 2, 3, 4, 5, 6, 7};
      b_topk_ids_0_7 = upload_new(ids07, sizeof(ids07));
      use_moe_staging = true;
    }

    // Optional zero-sync GPU hybrid VRAM cache for MOE_GTT K-quant layers (Phase 1: copy_slice + slot_map[256], default auto)
    const char* eh = std::getenv("STRATA_HRX_GTT_HYB_SLOTS");
    std::string hyb_spec = (eh && *eh) ? std::string(eh) : std::string("auto");
    if (n_moe_gtt > 0 && n_moe_staging == 0 && hyb_spec != "0") {
      std::vector<int> hyb_layers;
      uint64_t sum_eb = 0;
      for (int l = 0; l < 40; ++l) {
        if (moe_loc[l] != MOE_GTT) continue;
        std::string pfx = "blk." + std::to_string(l) + ".";
        const auto& tg = wmeta.at(pfx + "ffn_gate_exps.weight");
        const auto& td = wmeta.at(pfx + "ffn_down_exps.weight");
        uint64_t n_exp = (tg.dims.size() >= 3 && tg.dims[2] > 0) ? tg.dims[2] : 256;
        if (n_exp == 256 && is_kquant_moe(tg.type) && is_kquant_moe(td.type)) {
          hyb_layers.push_back(l);
          sum_eb += (tg.nbytes / 256ULL) * 2ULL + (td.nbytes / 256ULL);
        }
      }
      if (!hyb_layers.empty()) {
        uint64_t avg_eb = sum_eb / (uint64_t)hyb_layers.size();
        int total_slots = 0;
        if (hyb_spec == "auto") {
          if (vram_budget_bytes > (uint64_t)total_vram_bytes && avg_eb > 0) {
            uint64_t avail = vram_budget_bytes - (uint64_t)total_vram_bytes;
            uint64_t cap_b = avail * 9ULL / 10ULL;
            total_slots = (int)std::min<uint64_t>(cap_b / avg_eb, (uint64_t)hyb_layers.size() * 255ULL);
          }
        } else {
          total_slots = std::max(0, std::atoi(hyb_spec.c_str()));
        }
        const int per_layer = total_slots / (int)hyb_layers.size();
        if (per_layer >= 1) {
          int fill_pct = 100;
          if (const char* ep = std::getenv("STRATA_HRX_GTT_HYB_PCT")) {
            if (*ep) fill_pct = std::max(0, std::min(100, std::atoi(ep)));
          }
          uint64_t hyb_bytes = 0;
          int n_hyb = 0;
          char herr[512] = {};
          for (int idx = 0; idx < (int)hyb_layers.size(); ++idx) {
            int l = hyb_layers[(size_t)idx];
            int slots = per_layer + (idx < (total_slots % (int)hyb_layers.size()) ? 1 : 0);
            slots = std::min(slots, 255);
            std::string pfx = "blk." + std::to_string(l) + ".";
            const auto& tg = wmeta.at(pfx + "ffn_gate_exps.weight");
            const auto& td = wmeta.at(pfx + "ffn_down_exps.weight");
            size_t egu = (size_t)(tg.nbytes / 256ULL);
            size_t edn = (size_t)(td.nbytes / 256ULL);
            hrx_hal_buffer_t* bgv = alloc_vram_try((size_t)slots * egu);
            hrx_hal_buffer_t* buv = bgv ? alloc_vram_try((size_t)slots * egu) : nullptr;
            hrx_hal_buffer_t* bdv = buv ? alloc_vram_try((size_t)slots * edn) : nullptr;
            if (!bgv || !buv || !bdv) {
              drop_buf(bgv, (size_t)slots * egu, true);
              drop_buf(buv, (size_t)slots * egu, true);
              drop_buf(bdv, (size_t)slots * edn, true);
              continue;
            }
            int32_t smap[256];
            for (int e = 0; e < 256; ++e) smap[e] = -1;
            int n_fill = (slots * fill_pct) / 100;
            for (int s = 0; s < n_fill; ++s) {
              size_t off_gu = (size_t)s * egu;
              size_t off_dn = (size_t)s * edn;
              if (hrx_hal_buffer_copy_slice(rt, bgv, off_gu, weights.at(tg.name), off_gu, egu, herr, sizeof(herr)) != 0 ||
                  hrx_hal_buffer_copy_slice(rt, buv, off_gu, weights.at(pfx + "ffn_up_exps.weight"), off_gu, egu, herr, sizeof(herr)) != 0 ||
                  hrx_hal_buffer_copy_slice(rt, bdv, off_dn, weights.at(td.name), off_dn, edn, herr, sizeof(herr)) != 0) {
                std::fprintf(stderr, "FATAL [GTT-HYB] copy_slice layer %d slot %d: %s\n", l, s, herr);
                std::exit(1);
              }
              smap[s] = s;
            }
            b_hyb_gate_v[l] = bgv;
            b_hyb_up_v[l] = buv;
            b_hyb_down_v[l] = bdv;
            b_hyb_slot_map[l] = upload_new(smap, sizeof(smap));
            std::memcpy(hyb_slot_map_h[l], smap, sizeof(smap));
            int32_t hzero[256] = {};
            b_hyb_hit_cnt[l] = upload_new(hzero, sizeof(hzero));
            hyb_cap[l] = slots;
            hyb_bytes += (uint64_t)slots * (egu * 2ULL + edn);
            n_hyb++;
          }
          if (n_hyb > 0) {
            use_gtt_hyb = true;
            hyb_promote_steps.clear();
            hyb_promote_every = 64;
            hyb_last_promote_step = 0;
            use_hyb_ema = true;
            hyb_ema_decay = 0.8f;
            hyb_hyst_ratio = 1.25f;
            const char* epa = std::getenv("STRATA_HRX_GTT_HYB_PROMOTE_AT");
            std::string ps = (epa && *epa) ? std::string(epa) : std::string("16,48");
            if (ps != "0" && ps != "off") {
              size_t pos = 0;
              while (pos < ps.size()) {
                size_t comma = ps.find(',', pos);
                std::string tok = ps.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                int v = std::atoi(tok.c_str());
                if (v > 0) hyb_promote_steps.push_back(v);
                if (comma == std::string::npos) break;
                pos = comma + 1;
              }
            }
            if (const char* epe = std::getenv("STRATA_HRX_GTT_HYB_PROMOTE_EVERY")) {
              if (*epe) hyb_promote_every = std::max(0, std::atoi(epe));
            }
            if (const char* eem = std::getenv("STRATA_HRX_GTT_HYB_EMA")) {
              use_hyb_ema = (std::atoi(eem) != 0);
            }
            if (const char* edc = std::getenv("STRATA_HRX_GTT_HYB_EMA_DECAY")) {
              if (*edc) hyb_ema_decay = std::max(0.05f, std::min(0.999f, (float)std::atof(edc)));
            }
            if (const char* ehr = std::getenv("STRATA_HRX_GTT_HYB_HYST_RATIO")) {
              if (*ehr) hyb_hyst_ratio = std::max(1.0f, (float)std::atof(ehr));
            }
            std::printf("[GTT-HYB] enabled layers=%d total_slots=%d fill=%d%% (%.1f MiB VRAM, promote_at=%s, every=%d, ema=%d, decay=%.2f, hyst=%.2f)\n",
                        n_hyb, total_slots, fill_pct, hyb_bytes / (1024.0 * 1024.0), ps.c_str(),
                        hyb_promote_every, use_hyb_ema ? 1 : 0, hyb_ema_decay, hyb_hyst_ratio);
          }
        }
      }
    }

    total_upload_ms = now_ms() - t0;
    std::printf("[LOAD] %zu tensors (%.3f GiB) uploaded in %.2f s (%.2f GiB/s) | Total VRAM %.3f GiB\n",
                loaded_tensors, loaded_bytes / (1024.0 * 1024.0 * 1024.0),
                total_upload_ms / 1000.0,
                total_upload_ms > 0.0 ? (loaded_bytes / (1024.0 * 1024.0 * 1024.0)) / (total_upload_ms / 1000.0) : 0.0,
                total_vram_bytes / (1024.0 * 1024.0 * 1024.0));
    std::printf("[VRAM] budget=%.3f GiB, vram_resident=%.3f GiB, offloaded=%.3f GiB "
                "(gtt=%.3f GiB [%d layers], staging=%.3f GiB [%d layers], vram_moe=%d/%d)\n",
                vram_budget_bytes / (1024.0 * 1024.0 * 1024.0),
                total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                (offloaded_gtt_bytes + offloaded_staging_bytes) / (1024.0 * 1024.0 * 1024.0),
                offloaded_gtt_bytes / (1024.0 * 1024.0 * 1024.0), n_moe_gtt,
                offloaded_staging_bytes / (1024.0 * 1024.0 * 1024.0), n_moe_staging,
                n_moe_vram, max_l);
  }

  void build_layer_dispatches(std::vector<DispatchItem>& list, int l,
                              std::vector<DispatchItem>* moe_out_list = nullptr) {
    std::string pfx = "blk." + std::to_string(l) + ".";
    auto* k_hc_norm = get_kernel("qwen4_layer_ops.loom", "", "hc_rmsnorm_f32");
    auto* k_hc_down_sp = get_kernel("qwen4_layer_ops.loom", "", "hc_down_silu_split_f32");
    auto* k_hc_mix = get_kernel("qwen4_layer_ops.loom", "", "hc_mix_f32");
    auto* k_hc_write = get_kernel("qwen4_layer_ops.loom", "", "hc_write_f32");

    if (use_dp4a_all) {
      auto* k_hc_wr_norm = get_kernel("qwen4_layer_ops_fast.loom", "", use_fuse_v2 ? "fused_hc_write_rmsnorm_q8_1_f32" : "fused_hc_write_rmsnorm_f32");
      auto* k_hc_norm_q8 = use_fuse_v2 ? get_kernel("qwen4_layer_ops_fast.loom", "", "hc_rmsnorm_q8_1_f32") : nullptr;
      auto* k_hc_mix_q8 = get_kernel("qwen4_layer_ops_fast.loom", "", "fused_hc_mix_q8_1_f32");
      auto* k_q8_down = get_kernel("dense_gemvs_dp4a.loom", "config.def @dp.bpr = 256 : index\n", use_fuse_v3 ? "fused_hc_down_silu_split_q8_dp4a_260wg" : "fused_hc_down_silu_split_q8_dp4a");
      auto* k_q8_hcup = (use_fuse_v2 && !use_fuse_v3) ? get_kernel("dense_gemvs_dp4a.loom", "config.def @dp.rows = 8192 : index\nconfig.def @dp.bpr = 8 : index\n", "gemv_q8_0_f32_direct") : nullptr;
      auto* k_hc_up_mix = use_fuse_v3 ? get_kernel("qwen4_layer_ops_fast.loom", "", "fused_hc_up_mix_q8_1_f32") : nullptr;
      const bool allow_hc_up_q6k = use_fuse_v3 && (!std::getenv("STRATA_HRX_HC_UP_Q6K_FUSE") || std::string(std::getenv("STRATA_HRX_HC_UP_Q6K_FUSE")) != "0");
      auto* k_hc_up_mix_q6k = allow_hc_up_q6k
                                  ? get_kernel("qwen4_layer_ops_fast.loom", "", "fused_hc_up_mix_q6k_q8_1_f32")
                                  : nullptr;
      auto* k_qxn = get_kernel("dense_gemvs.loom", "config.def @dg.cols = 8192 : index\n", "quantize_f32_to_q8_1");
      auto* k_qlo = get_kernel("dense_gemvs.loom", "config.def @dg.cols = 256 : index\n", "quantize_f32_to_q8_1");
      auto* k_qsh = get_kernel("dense_gemvs.loom", "config.def @dg.cols = 512 : index\n", "quantize_f32_to_q8_1");
      auto* k_q4k = get_kernel("dense_gemvs.loom", "config.def @dg.cols = 4096 : index\n", "quantize_f32_to_q8_1");

      // 1. PLE on blk.1 before hc_attn
      if (l == 1) {
        push(list, k_hc_write, {b_R, b_block_out, b_hc_inj});
        emit_dense_gemv(list, pfx + "ple_key.weight", b_ple_emb, b_ple_key);
        emit_dense_gemv(list, pfx + "ple_value.weight", b_ple_emb, b_ple_val);
        auto* k_ple_gb = get_kernel("qwen4_layer_ops.loom", "", "ple_gate_bcast_f32");
        push(list, k_ple_gb, {b_R, b_ple_key, b_ple_val, weights.at(pfx + "ple_norm_key.weight"),
                              weights.at(pfx + "ple_norm_query.weight"), b_ple_gated});
        push(list, k_hc_norm, {b_ple_gated, weights.at(pfx + "ple_norm_conv.weight"), b_ple_norm});
        auto* k_ple_conv = (wmeta.at(pfx + "ple_conv1d.weight").type == GGML_F16)
                               ? get_kernel("qwen4_layer_ops_fast.loom", "", "ple_conv_add_update_f16_f32")
                               : get_kernel("qwen4_layer_ops.loom", "", "ple_conv_add_update_f32");
        push(list, k_ple_conv, {b_R, b_ple_gated, b_ple_norm, weights.at(pfx + "ple_conv1d.weight"), b_ple_hist});
        if (use_fuse_v2) {
          push(list, k_hc_norm_q8, {b_R, weights.at(pfx + "hc_attn_norm.weight"), b_xn, b_q8_xn});
        } else {
          push(list, k_hc_norm, {b_R, weights.at(pfx + "hc_attn_norm.weight"), b_xn});
        }
      } else if (l == 0) {
        if (use_fuse_v2) {
          push(list, k_hc_norm_q8, {b_R, weights.at(pfx + "hc_attn_norm.weight"), b_xn, b_q8_xn});
        } else {
          push(list, k_hc_norm, {b_R, weights.at(pfx + "hc_attn_norm.weight"), b_xn});
        }
      } else {
        // Fused prev FFN hc_write + this layer hc_attn_norm (+ Q8_1 in fuse_v2)!
        if (use_fuse_v2) {
          push(list, k_hc_wr_norm, {b_R, b_block_out, b_hc_inj, weights.at(pfx + "hc_attn_norm.weight"), b_xn, b_q8_xn});
        } else {
          push(list, k_hc_wr_norm, {b_R, b_block_out, b_hc_inj, weights.at(pfx + "hc_attn_norm.weight"), b_xn});
        }
      }

      // 2. HC Read (Attn/GDN) — fused down_silu_split & fused up+mix+q8_1 (with non-Q8_0 fallback for UD/IQ models!)
      if (!use_fuse_v2) push(list, k_qxn, {b_xn, b_q8_xn});
      if (wmeta.at(pfx + "hc_attn_down_inject.weight").type == GGML_Q8_0) {
        push(list, k_q8_down, {weights.at(pfx + "hc_attn_down_inject.weight"), b_q8_xn, b_hc_lo, b_hc_inj});
      } else {
        emit_dense_gemv(list, pfx + "hc_attn_down_inject.weight", b_xn, b_hc_v, b_q8_xn, true);
        push(list, k_hc_down_sp, {b_hc_v, b_hc_lo, b_hc_inj});
      }
      const auto& t_attn_up = wmeta.at(pfx + "hc_attn_up.weight");
      bool attn_up_q8 = (t_attn_up.type == GGML_Q8_0);
      bool attn_up_q6k = (t_attn_up.type == GGML_Q6_K && t_attn_up.dims[0] == 256);
      if (use_fuse_v3 && attn_up_q8) {
        push(list, k_hc_up_mix, {weights.at(pfx + "hc_attn_up.weight"), b_hc_lo, b_xn, b_mixed, b_q8_mixed});
      } else if (k_hc_up_mix_q6k && attn_up_q6k) {
        push(list, k_hc_up_mix_q6k, {weights.at(pfx + "hc_attn_up.weight"), b_hc_lo, b_xn, b_mixed, b_q8_mixed});
      } else if (use_fuse_v2 && attn_up_q8) {
        push(list, k_q8_hcup, {weights.at(pfx + "hc_attn_up.weight"), b_hc_lo, b_hc_up});
        push(list, k_hc_mix_q8, {b_xn, b_hc_up, b_mixed, b_q8_mixed});
      } else {
        push(list, k_qlo, {b_hc_lo, b_q8_hclo});
        emit_dense_gemv(list, pfx + "hc_attn_up.weight", b_hc_lo, b_hc_up, b_q8_hclo, true);
        push(list, k_hc_mix_q8, {b_xn, b_hc_up, b_mixed, b_q8_mixed});
      }

      // 3. Mixer (QSA or GDN) — b_q8_mixed already quantized! Parallel independent projections!
      if (l % 4 == 3) {
        emit_dense_gemv(list, pfx + "attn_q.weight", b_mixed, b_q_full, b_q8_mixed, true);
        emit_dense_gemv(list, pfx + "attn_k.weight", b_mixed, b_k_raw, b_q8_mixed, true);
        emit_dense_gemv(list, pfx + "attn_v.weight", b_mixed, b_v_raw, b_q8_mixed, true);
        auto* k_qsa_prep = get_kernel(qsa_kv_mod("qwen4_layer_ops.loom"), "", std::string("qsa_prep_rope_kv") + qsa_kv_suf_f32());
        push(list, k_qsa_prep, {b_q_full, b_k_raw, b_v_raw,
                                weights.at(pfx + "attn_q_norm.weight"),
                                weights.at(pfx + "attn_k_norm.weight"),
                                b_cos_sin, b_pos, b_q_rot, b_qsa_kcache[l], b_qsa_vcache[l]});
        auto is_q_t = [](uint32_t t) { return t != GGML_F32 && t != GGML_F16 && t != GGML_BF16; };
        if (use_fuse_v2 && is_q_t(wmeta.at(pfx + "attn_output.weight").type)) {
          if (kv_type == strata::dt::KV_Q4ROT && qsa_q4rot_split > 0 && b_qsa_part && hrx_hal_runtime_is_gfx12(rt) != 0) {
            std::ostringstream scfg;
            scfg << "config.def @qfs.qsa_max_seq = " << max_seq << " : index\n"
                 << "config.def @qfs.kv_split = " << qsa_q4rot_split << " : index\n";
            auto* k_qsa_sp = get_kernel("qwen4_kv_q4rot.loom", scfg.str(), "qsa_attn_q4rot_split");
            auto* k_qsa_cb = get_kernel("qwen4_kv_q4rot.loom", scfg.str(), "qsa_split_combine_gate_q8_1_q4rot");
            push(list, k_qsa_sp, {b_q_rot, b_qsa_kcache[l], b_qsa_vcache[l], b_pos, b_qsa_part});
            push(list, k_qsa_cb, {b_qsa_part, b_q_full, b_q8_4096});
            emit_dense_gemv(list, pfx + "attn_output.weight", b_qsa_y, b_block_out, b_q8_4096, true);
          } else {
            auto* k_qsa_attn_q8 = get_kernel(qsa_kv_mod("qwen4_layer_ops_fast.loom"), "", std::string("qsa_decode_attn_gate_q8_1") + qsa_kv_suf_f32());
            push(list, k_qsa_attn_q8, {b_q_rot, b_q_full, b_qsa_kcache[l], b_qsa_vcache[l], b_pos, b_qsa_y, b_q8_4096});
            emit_dense_gemv(list, pfx + "attn_output.weight", b_qsa_y, b_block_out, b_q8_4096, true);
          }
        } else {
          auto* k_qsa_attn = get_kernel(qsa_kv_mod("qwen4_layer_ops.loom"), "", std::string("qsa_decode_attn_gate") + qsa_kv_suf_f32());
          push(list, k_qsa_attn, {b_q_rot, b_q_full, b_qsa_kcache[l], b_qsa_vcache[l], b_pos, b_qsa_y});
          emit_dense_gemv(list, pfx + "attn_output.weight", b_qsa_y, b_block_out, b_q8_4096, false);
        }
      } else {
        emit_dense_gemv(list, pfx + "attn_qkv_gate.weight", b_mixed, b_qkv_gate, b_q8_mixed, true);
        emit_dense_gemv(list, pfx + "ssm_beta_alpha.weight", b_mixed, b_ba, b_q8_mixed, true);
        auto is_q_t = [](uint32_t t) { return t != GGML_F32 && t != GGML_F16 && t != GGML_BF16; };
        const bool gdn_q8_ok = use_fuse_v2 && hrx_hal_runtime_is_gfx12(rt) != 0 &&
                               is_q_t(wmeta.at(pfx + "ssm_out.weight").type);
        const char* gdn_f_env = std::getenv("STRATA_HRX_GDN_FUSED");
        const int gdn_f_mode = !gdn_q8_ok ? 0 : ((gdn_f_env && *gdn_f_env) ? std::atoi(gdn_f_env) : 2);
        if (gdn_f_mode == 2) {
          auto* k_gdn_3 = get_kernel("qwen4_gdn_fused_gfx12.loom", "", "fused_gdn_conv_delta_norm_gate_q8_1_f32");
          push(list, k_gdn_3, {b_gdn_state[l], b_qkv_gate, weights.at(pfx + "ssm_conv1d.weight"),
                               b_gdn_conv_st[l], b_ba, weights.at(pfx + "ssm_dt.bias"),
                               weights.at(pfx + "ssm_a"), weights.at(pfx + "ssm_norm.weight"), b_q8_4096});
          emit_dense_gemv(list, pfx + "ssm_out.weight", b_gdn_y, b_block_out, b_q8_4096, true);
        } else if (gdn_f_mode == 1) {
          auto* k_gdn_cl2 = get_kernel("qwen4_layer_ops_fast.loom", "", "fused_gdn_conv_l2norm_f32");
          push(list, k_gdn_cl2, {b_qkv_gate, weights.at(pfx + "ssm_conv1d.weight"), b_gdn_conv_st[l], b_qkv_conv});
          auto* k_gdn_2 = get_kernel("qwen4_gdn_fused_gfx12.loom", "", "fused_gdn_delta_out_norm_gate_q8_1_f32");
          push(list, k_gdn_2, {b_gdn_state[l], b_qkv_conv, b_qkv_gate, b_ba,
                               weights.at(pfx + "ssm_dt.bias"), weights.at(pfx + "ssm_a"),
                               weights.at(pfx + "ssm_norm.weight"), b_q8_4096});
          emit_dense_gemv(list, pfx + "ssm_out.weight", b_gdn_y, b_block_out, b_q8_4096, true);
        } else {
          auto* k_gdn_cl2 = get_kernel("qwen4_layer_ops_fast.loom", "", "fused_gdn_conv_l2norm_f32");
          push(list, k_gdn_cl2, {b_qkv_gate, weights.at(pfx + "ssm_conv1d.weight"), b_gdn_conv_st[l], b_qkv_conv});
          auto* k_gdn_d = get_kernel("qwen4_layer_ops_fast.loom", "", use_fuse_v2 ? "gdn_delta_tile8_reg_f32" : "gdn_delta_tile4_f32");
          push(list, k_gdn_d, {b_gdn_state[l], b_qkv_conv, b_ba,
                               weights.at(pfx + "ssm_dt.bias"), weights.at(pfx + "ssm_a"), b_gdn_y});
          if (use_fuse_v2 && is_q_t(wmeta.at(pfx + "ssm_out.weight").type)) {
            auto* k_gdn_on_q8 = get_kernel("qwen4_layer_ops_fast.loom", "", "gdn_out_norm_gate_q8_1_f32");
            push(list, k_gdn_on_q8, {b_qkv_gate, weights.at(pfx + "ssm_norm.weight"), b_gdn_y, b_q8_4096});
            emit_dense_gemv(list, pfx + "ssm_out.weight", b_gdn_y, b_block_out, b_q8_4096, true);
          } else {
            auto* k_gdn_on = get_kernel("qwen4_layer_ops_fast.loom", "", "gdn_out_norm_gate_f32");
            push(list, k_gdn_on, {b_qkv_gate, weights.at(pfx + "ssm_norm.weight"), b_gdn_y});
            emit_dense_gemv(list, pfx + "ssm_out.weight", b_gdn_y, b_block_out, b_q8_4096, false);
          }
        }
      }

      // 4+5. Fused HC Write (Attn/GDN) + HC Norm (FFN) -> HC Read (FFN)
      if (use_fuse_v2) {
        push(list, k_hc_wr_norm, {b_R, b_block_out, b_hc_inj, weights.at(pfx + "hc_ffn_norm.weight"), b_xn, b_q8_xn});
      } else {
        push(list, k_hc_wr_norm, {b_R, b_block_out, b_hc_inj, weights.at(pfx + "hc_ffn_norm.weight"), b_xn});
        push(list, k_qxn, {b_xn, b_q8_xn});
      }
      if (wmeta.at(pfx + "hc_ffn_down_inject.weight").type == GGML_Q8_0) {
        push(list, k_q8_down, {weights.at(pfx + "hc_ffn_down_inject.weight"), b_q8_xn, b_hc_lo, b_hc_inj});
      } else {
        emit_dense_gemv(list, pfx + "hc_ffn_down_inject.weight", b_xn, b_hc_v, b_q8_xn, true);
        push(list, k_hc_down_sp, {b_hc_v, b_hc_lo, b_hc_inj});
      }
      const auto& t_ffn_up = wmeta.at(pfx + "hc_ffn_up.weight");
      bool ffn_up_q8 = (t_ffn_up.type == GGML_Q8_0);
      bool ffn_up_q6k = (t_ffn_up.type == GGML_Q6_K && t_ffn_up.dims[0] == 256);
      if (use_fuse_v3 && ffn_up_q8) {
        push(list, k_hc_up_mix, {weights.at(pfx + "hc_ffn_up.weight"), b_hc_lo, b_xn, b_mixed, b_q8_mixed});
      } else if (k_hc_up_mix_q6k && ffn_up_q6k) {
        push(list, k_hc_up_mix_q6k, {weights.at(pfx + "hc_ffn_up.weight"), b_hc_lo, b_xn, b_mixed, b_q8_mixed});
      } else if (use_fuse_v2 && ffn_up_q8) {
        push(list, k_q8_hcup, {weights.at(pfx + "hc_ffn_up.weight"), b_hc_lo, b_hc_up});
        push(list, k_hc_mix_q8, {b_xn, b_hc_up, b_mixed, b_q8_mixed});
      } else {
        push(list, k_qlo, {b_hc_lo, b_q8_hclo});
        emit_dense_gemv(list, pfx + "hc_ffn_up.weight", b_hc_lo, b_hc_up, b_q8_hclo, true);
        push(list, k_hc_mix_q8, {b_xn, b_hc_up, b_mixed, b_q8_mixed});
      }

      // 6. MoE Router + Shared Gate + Routed Top-8 DP4A + Shared Expert (Q8_0/Q5_K/Q4_K fused or generic fallback!)
      const uint32_t sh_g_t = wmeta.at(pfx + "ffn_gate_shexp.weight").type;
      const uint32_t sh_u_t = wmeta.at(pfx + "ffn_up_shexp.weight").type;
      const uint32_t sh_d_t = wmeta.at(pfx + "ffn_down_shexp.weight").type;
      bool shexp_q8 = (sh_g_t == GGML_Q8_0 && sh_u_t == GGML_Q8_0 && sh_d_t == GGML_Q8_0);
      const bool allow_shexp_kq = (!std::getenv("STRATA_HRX_SHEXP_KQ_FUSE") || std::string(std::getenv("STRATA_HRX_SHEXP_KQ_FUSE")) != "0");
      bool shexp_q5k = allow_shexp_kq && use_fuse_v3 && (sh_g_t == GGML_Q5_K && sh_u_t == GGML_Q5_K && sh_d_t == GGML_Q5_K);
      bool shexp_q4k = allow_shexp_kq && use_fuse_v3 && (sh_g_t == GGML_Q4_K && sh_u_t == GGML_Q4_K && sh_d_t == GGML_Q4_K);
      bool shexp_kq_fused = (shexp_q5k || shexp_q4k);
      const char* shexp_kq_suf = shexp_q5k ? "q5_k" : "q4_k";
      const bool allow_shexp_iq = (!std::getenv("STRATA_HRX_SHEXP_IQ_FUSE") || std::string(std::getenv("STRATA_HRX_SHEXP_IQ_FUSE")) != "0");
      bool shexp_iq3xxs = allow_shexp_iq && use_fuse_v3 &&
                          (sh_g_t == GGML_IQ3_XXS && sh_u_t == GGML_IQ3_XXS && sh_d_t == GGML_IQ3_XXS);
      auto emit_shexp_gu = [&]() {
        if (shexp_q8) {
          auto* k_sh_gu = get_kernel("dense_gemvs_dp4a.loom", "", "fused_shared_gu_swiglu_q8_dp4a");
          push(list, k_sh_gu, {weights.at(pfx + "ffn_gate_shexp.weight"),
                               weights.at(pfx + "ffn_up_shexp.weight"), b_q8_mixed, b_sh_inter});
        } else if (shexp_kq_fused) {
          auto* k_sh_gu = get_kernel("qwen4_shexp_kquant.loom", "",
                                     std::string("fused_shared_gu_swiglu_") + shexp_kq_suf + "_dp4a");
          push(list, k_sh_gu, {weights.at(pfx + "ffn_gate_shexp.weight"),
                               weights.at(pfx + "ffn_up_shexp.weight"), b_q8_mixed, b_sh_inter});
        } else if (shexp_iq3xxs) {
          auto* k_sh_gu = get_kernel("qwen4_shexp_iq.loom", "", "fused_shared_gu_swiglu_iq3_xxs_dp4a");
          push(list, k_sh_gu, {weights.at(pfx + "ffn_gate_shexp.weight"),
                               weights.at(pfx + "ffn_up_shexp.weight"), b_iq3xxs_grid, b_q8_mixed, b_sh_inter});
        } else {
          emit_dense_gemv(list, pfx + "ffn_gate_shexp.weight", b_mixed, b_ple_val, b_q8_mixed, true);
          emit_dense_gemv(list, pfx + "ffn_up_shexp.weight", b_mixed, b_moe_out, b_q8_mixed, true);
          push(list, get_kernel("qwen4_layer_ops_fast.loom", "", "swiglu_f32_512"), {b_ple_val, b_moe_out, b_sh_inter});
        }
      };
      const auto& t_router_w = wmeta.at(pfx + "ffn_gate_inp.weight");
      const bool use_fused_router_mwg = use_fuse_v2 && (t_router_w.type == GGML_F32) && (t_router_w.dims[0] == 2048) &&
                                        (t_router_w.dims[1] == 256) &&
                                        (!std::getenv("STRATA_HRX_FUSED_ROUTER_MWG") || std::string(std::getenv("STRATA_HRX_FUSED_ROUTER_MWG")) != "0");
      const bool use_fused_router = !use_fused_router_mwg && use_fuse_v2 && (t_router_w.type == GGML_F32) && (t_router_w.dims[0] == 2048) &&
                                    (t_router_w.dims[1] == 256) &&
                                    (std::getenv("STRATA_HRX_FUSED_ROUTER") && std::string(std::getenv("STRATA_HRX_FUSED_ROUTER")) == "1");
      if (use_fused_router_mwg) {
        auto* k_fr = get_kernel("qwen4_layer_ops_fast.loom", "", "fused_router_gemv_topk8_shexp_mwg_f32");
        push(list, k_fr, {weights.at(pfx + "ffn_gate_inp.weight"),
                          weights.at(pfx + "ffn_gate_inp_shexp.weight"),
                          b_mixed, b_topk_ids, b_topk_w, b_shexp_gate,
                          b_router_logits, b_router_cta_ctr});
        emit_shexp_gu();
      } else if (use_fused_router) {
        auto* k_fr = get_kernel("qwen4_layer_ops_fast.loom", "", "fused_router_gemv_topk8_shexp_f32");
        push(list, k_fr, {weights.at(pfx + "ffn_gate_inp.weight"),
                          weights.at(pfx + "ffn_gate_inp_shexp.weight"),
                          b_mixed, b_topk_ids, b_topk_w, b_shexp_gate});
        emit_shexp_gu();
      } else {
        emit_dense_gemv(list, pfx + "ffn_gate_inp.weight", b_mixed, b_router_logits, b_q8_mixed, true);
        emit_shexp_gu();
        const bool use_router_warp = use_fuse_v2 && hrx_hal_runtime_is_gfx12(rt) != 0 &&
                                     (!std::getenv("STRATA_HRX_ROUTER_WARP") || std::string(std::getenv("STRATA_HRX_ROUTER_WARP")) != "0");
        auto* k_router = use_router_warp
                             ? get_kernel("qwen4_layer_ops_fast.loom", "", "router_topk8_shexp_warp_f32")
                             : get_kernel("qwen4_layer_ops.loom", "", "router_topk8_shexp_f32");
        push(list, k_router, {b_router_logits, weights.at(pfx + "ffn_gate_inp_shexp.weight"),
                              b_mixed, b_topk_ids, b_topk_w, b_shexp_gate});
      }
      if (!use_fuse_v2 && shexp_q8) push(list, k_qsh, {b_sh_inter, b_q8_sh});

      uint32_t gu_type = wmeta.at(pfx + "ffn_gate_exps.weight").type;
      uint32_t dn_type = wmeta.at(pfx + "ffn_down_exps.weight").type;
      bool stg = (moe_loc[l] == MOE_STAGING);
      std::vector<DispatchItem>& ml = (stg && moe_out_list) ? *moe_out_list : list;
      hrx_hal_buffer_t* wg = stg ? b_moe_stg_gate[l] : weights.at(pfx + "ffn_gate_exps.weight");
      hrx_hal_buffer_t* wu = stg ? b_moe_stg_up[l] : weights.at(pfx + "ffn_up_exps.weight");
      hrx_hal_buffer_t* wd = stg ? b_moe_stg_down[l] : weights.at(pfx + "ffn_down_exps.weight");
      hrx_hal_buffer_t* kids = stg ? b_topk_ids_0_7 : b_topk_ids;
      const bool use_moe_gu_q8 = use_fuse_v3 && (hrx_hal_runtime_is_gfx12(rt) != 0) &&
                                 (gu_type == GGML_IQ2_XS || gu_type == GGML_IQ2_S) &&
                                 (!std::getenv("STRATA_HRX_MOE_GU_Q8") || std::string(std::getenv("STRATA_HRX_MOE_GU_Q8")) != "0");
      const bool use_hyb_gu = !stg && (moe_loc[l] == MOE_GTT) && b_hyb_slot_map[l] && is_kquant_moe(gu_type);
      const bool use_hyb_dn = !stg && (moe_loc[l] == MOE_GTT) && b_hyb_slot_map[l] && is_kquant_moe(dn_type);
      if (use_hyb_gu) {
        push_moe_gu_hyb(ml, gu_type, wg, wu, b_hyb_gate_v[l], b_hyb_up_v[l],
                        b_hyb_slot_map[l], kids, b_q8_mixed, b_moe_inter, b_hyb_hit_cnt[l]);
      } else if (use_moe_gu_q8) {
        std::string sym = "fused_moe_gu_swiglu_" + iq_suffix(gu_type) + "_dp4a_q8_1";
        push(ml, get_kernel("moe_experts_q8_gfx12.loom", "", sym),
             {wg, wu, iq_grid_buf(gu_type), kids, b_q8_mixed, b_q8_4096});
      } else {
        push_moe_gu(ml, gu_type, false, wg, wu, kids, b_q8_mixed, b_moe_inter);
      }
      auto emit_dn_sel = [&](hrx_hal_buffer_t* sh_buf, hrx_hal_buffer_t* out_buf) {
        if (use_hyb_dn) {
          push_moe_dn_addsh_hyb(ml, dn_type, wd, b_hyb_down_v[l], b_hyb_slot_map[l],
                                kids, b_topk_w, b_q8_4096, sh_buf, out_buf);
        } else {
          push_moe_dn_addsh(ml, dn_type, false, wd, kids, b_topk_w, b_q8_4096, sh_buf, out_buf);
        }
      };
      if (use_fuse_v3 && shexp_q8) {
        auto* k_sh_dn_out = get_kernel("dense_gemvs_dp4a.loom", "", "fused_shared_down_q8_f32_out");
        push(ml, k_sh_dn_out, {weights.at(pfx + "ffn_down_shexp.weight"),
                               b_sh_inter, b_shexp_gate, b_hc_up});
        if (!use_moe_gu_q8 || use_hyb_gu) push(ml, k_q4k, {b_moe_inter, b_q8_4096});
        emit_dn_sel(b_hc_up, b_block_out);
      } else if (shexp_kq_fused) {
        auto* k_sh_dn_out = get_kernel("qwen4_shexp_kquant.loom", "",
                                       std::string("fused_shared_down_") + shexp_kq_suf + "_f32_out");
        push(ml, k_sh_dn_out, {weights.at(pfx + "ffn_down_shexp.weight"),
                               b_sh_inter, b_shexp_gate, b_hc_up});
        if (!use_moe_gu_q8 || use_hyb_gu) push(ml, k_q4k, {b_moe_inter, b_q8_4096});
        emit_dn_sel(b_hc_up, b_block_out);
      } else if (shexp_iq3xxs) {
        auto* k_sh_dn_out = get_kernel("qwen4_shexp_iq.loom", "", "fused_shared_down_iq3_xxs_f32_out");
        push(ml, k_sh_dn_out, {weights.at(pfx + "ffn_down_shexp.weight"),
                               b_iq3xxs_grid, b_sh_inter, b_shexp_gate, b_hc_up});
        if (!use_moe_gu_q8 || use_hyb_gu) push(ml, k_q4k, {b_moe_inter, b_q8_4096});
        emit_dn_sel(b_hc_up, b_block_out);
      } else if (!shexp_q8) {
        push(ml, k_qsh, {b_sh_inter, b_q8_sh});
        emit_dense_gemv(ml, pfx + "ffn_down_shexp.weight", b_sh_inter, b_ple_val, b_q8_sh, true);
        push(ml, get_kernel("qwen4_layer_ops_fast.loom", "", "scale_vec2048_f32"), {b_ple_val, b_shexp_gate, b_hc_up});
        if (!use_moe_gu_q8 || use_hyb_gu) push(ml, k_q4k, {b_moe_inter, b_q8_4096});
        emit_dn_sel(b_hc_up, b_block_out);
      } else if (is_kquant_moe(dn_type)) {
        auto* k_sh_dn_out = get_kernel("dense_gemvs_dp4a.loom", "", "fused_shared_down_q8_f32_out");
        push(ml, k_sh_dn_out, {weights.at(pfx + "ffn_down_shexp.weight"),
                               b_sh_inter, b_shexp_gate, b_hc_up});
        if (!use_moe_gu_q8 || use_hyb_gu) push(ml, k_q4k, {b_moe_inter, b_q8_4096});
        emit_dn_sel(b_hc_up, b_block_out);
      } else {
        if (!use_moe_gu_q8) push(ml, k_q4k, {b_moe_inter, b_q8_4096});
        auto* k_moe_dn = get_kernel("moe_experts_dp4a.loom", "", "fused_moe_down_combine_" + iq_suffix(dn_type) + "_dp4a");
        push(ml, k_moe_dn, {wd, iq_grid_buf(dn_type), kids, b_topk_w, b_q8_4096, b_moe_out});
        if (use_fuse_v2) {
          auto* k_sh_dn_f32 = get_kernel("dense_gemvs_dp4a.loom", "", "fused_shared_down_add_q8_f32_direct");
          push(ml, k_sh_dn_f32, {weights.at(pfx + "ffn_down_shexp.weight"),
                                 b_sh_inter, b_moe_out, b_shexp_gate, b_block_out});
        } else {
          auto* k_sh_dn = get_kernel("dense_gemvs_dp4a.loom", "", "fused_shared_down_add_q8_dp4a");
          push(ml, k_sh_dn, {weights.at(pfx + "ffn_down_shexp.weight"),
                             b_q8_sh, b_moe_out, b_shexp_gate, b_block_out});
        }
      }
      // Note: final hc_write for this layer is fused into next layer's hc_attn_norm (or blk.1/output)!
      return;
    }

    // 1. PLE on blk.1 before hc_attn
    if (l == 1) {
      emit_dense_gemv(list, pfx + "ple_key.weight", b_ple_emb, b_ple_key);
      emit_dense_gemv(list, pfx + "ple_value.weight", b_ple_emb, b_ple_val);
      auto* k_ple_gb = get_kernel("qwen4_layer_ops.loom", "", "ple_gate_bcast_f32");
      push(list, k_ple_gb, {b_R, b_ple_key, b_ple_val, weights.at(pfx + "ple_norm_key.weight"),
                            weights.at(pfx + "ple_norm_query.weight"), b_ple_gated});
      push(list, k_hc_norm, {b_ple_gated, weights.at(pfx + "ple_norm_conv.weight"), b_ple_norm});
      auto* k_ple_conv = get_kernel("qwen4_layer_ops.loom", "", "ple_conv_add_update_f32");
      push(list, k_ple_conv, {b_R, b_ple_gated, b_ple_norm, weights.at(pfx + "ple_conv1d.weight"), b_ple_hist});
    }

    // 2. HyperConnection Read (Attn/GDN)
    push(list, k_hc_norm, {b_R, weights.at(pfx + "hc_attn_norm.weight"), b_xn});
    emit_dense_gemv(list, pfx + "hc_attn_down_inject.weight", b_xn, b_hc_v);
    push(list, k_hc_down_sp, {b_hc_v, b_hc_lo, b_hc_inj});
    emit_dense_gemv(list, pfx + "hc_attn_up.weight", b_hc_lo, b_hc_up);
    push(list, k_hc_mix, {b_xn, b_hc_up, b_mixed});

    // 3. Mixer (QSA if l%4==3 else GDN)
    if (l % 4 == 3) {
      emit_dense_gemv(list, pfx + "attn_q.weight", b_mixed, b_q_full, b_q8_mixed);
      emit_dense_gemv(list, pfx + "attn_k.weight", b_mixed, b_k_raw);
      emit_dense_gemv(list, pfx + "attn_v.weight", b_mixed, b_v_raw);
      auto* k_qsa_prep = get_kernel(qsa_kv_mod("qwen4_layer_ops.loom"), "", std::string("qsa_prep_rope_kv") + qsa_kv_suf_f32());
      push(list, k_qsa_prep, {b_q_full, b_k_raw, b_v_raw,
                              weights.at(pfx + "attn_q_norm.weight"),
                              weights.at(pfx + "attn_k_norm.weight"),
                              b_cos_sin, b_pos, b_q_rot, b_qsa_kcache[l], b_qsa_vcache[l]});
      auto* k_qsa_attn = get_kernel(qsa_kv_mod("qwen4_layer_ops.loom"), "", std::string("qsa_decode_attn_gate") + qsa_kv_suf_f32());
      push(list, k_qsa_attn, {b_q_rot, b_q_full, b_qsa_kcache[l], b_qsa_vcache[l], b_pos, b_qsa_y});
      emit_dense_gemv(list, pfx + "attn_output.weight", b_qsa_y, b_block_out, b_q8_4096);
    } else {
      emit_dense_gemv(list, pfx + "attn_qkv_gate.weight", b_mixed, b_qkv_gate, b_q8_mixed);
      emit_dense_gemv(list, pfx + "ssm_beta_alpha.weight", b_mixed, b_ba);
      auto* k_gdn_conv = get_kernel("qwen4_layer_ops.loom", "", "gdn_conv_silu_f32");
      push(list, k_gdn_conv, {b_qkv_gate, weights.at(pfx + "ssm_conv1d.weight"), b_gdn_conv_st[l], b_qkv_conv});
      auto* k_gdn_l2 = get_kernel("qwen4_layer_ops.loom", "", "gdn_qk_l2norm_f32");
      push(list, k_gdn_l2, {b_qkv_conv});
      auto* k_gdn_step = get_kernel("qwen4_layer_ops.loom", "", "gdn_step_out_norm_f32");
      push(list, k_gdn_step, {b_gdn_state[l], b_qkv_conv, b_qkv_gate, b_ba,
                              weights.at(pfx + "ssm_dt.bias"),
                              weights.at(pfx + "ssm_a"),
                              weights.at(pfx + "ssm_norm.weight"), b_gdn_y});
      emit_dense_gemv(list, pfx + "ssm_out.weight", b_gdn_y, b_block_out, b_q8_4096);
    }

    // 4. HyperConnection Write (Attn/GDN)
    push(list, k_hc_write, {b_R, b_block_out, b_hc_inj});

    // 5. HyperConnection Read (MoE FFN)
    push(list, k_hc_norm, {b_R, weights.at(pfx + "hc_ffn_norm.weight"), b_xn});
    emit_dense_gemv(list, pfx + "hc_ffn_down_inject.weight", b_xn, b_hc_v);
    push(list, k_hc_down_sp, {b_hc_v, b_hc_lo, b_hc_inj});
    emit_dense_gemv(list, pfx + "hc_ffn_up.weight", b_hc_lo, b_hc_up);
    push(list, k_hc_mix, {b_xn, b_hc_up, b_mixed});

    // 6. MoE Router + Shared Gate + Routed Top-8 + Shared Expert + Combine
    emit_dense_gemv(list, pfx + "ffn_gate_inp.weight", b_mixed, b_router_logits);
    auto* k_router = get_kernel("qwen4_layer_ops.loom", "", "router_topk8_shexp_f32");
    push(list, k_router, {b_router_logits, weights.at(pfx + "ffn_gate_inp_shexp.weight"),
                          b_mixed, b_topk_ids, b_topk_w, b_shexp_gate});

    uint32_t gu_type = wmeta.at(pfx + "ffn_gate_exps.weight").type;
    uint32_t dn_type = wmeta.at(pfx + "ffn_down_exps.weight").type;
    auto* k_moe_gu = get_kernel("moe_experts.loom", "", "fused_moe_gu_swiglu_" + iq_suffix(gu_type));
    push(list, k_moe_gu, {weights.at(pfx + "ffn_gate_exps.weight"),
                          weights.at(pfx + "ffn_up_exps.weight"),
                          iq_grid_buf(gu_type), b_topk_ids, b_mixed, b_moe_inter});
    auto* k_moe_dn = get_kernel("moe_experts.loom", "", "fused_moe_down_combine_" + iq_suffix(dn_type));
    push(list, k_moe_dn, {weights.at(pfx + "ffn_down_exps.weight"),
                          iq_grid_buf(dn_type), b_topk_ids, b_topk_w, b_moe_inter, b_moe_out});

    auto* k_sh_gu = get_kernel("dense_gemvs.loom", "", "fused_shared_gu_swiglu_q8");
    push(list, k_sh_gu, {weights.at(pfx + "ffn_gate_shexp.weight"),
                         weights.at(pfx + "ffn_up_shexp.weight"), b_mixed, b_sh_inter});
    auto* k_sh_dn = get_kernel("dense_gemvs.loom", "", "fused_shared_down_add_q8");
    push(list, k_sh_dn, {weights.at(pfx + "ffn_down_shexp.weight"),
                         b_sh_inter, b_moe_out, b_shexp_gate, b_block_out});

    // 7. HyperConnection Write (MoE FFN)
    push(list, k_hc_write, {b_R, b_block_out, b_hc_inj});
  }

  void build_full_graph(double& out_record_us) {
    if (use_moe_staging) {
      // Segmented T=1 graph for 8-expert DMA staging fallback on offloaded layers.
      auto make_cb = [&](std::vector<DispatchItem>& items, std::vector<hrx_hal_dispatch_desc_t>& descs, const char* label) -> hrx_hal_cmdbuf_t* {
        descs.resize(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
          descs[i] = {items[i].kernel, items[i].bufs.data(), items[i].bufs.size(), 0, 0, 0, 1};
        }
        double ru = 0.0;
        char err[512] = {};
        hrx_hal_cmdbuf_t* cb = nullptr;
        if (hrx_hal_cmdbuf_create(rt, descs.data(), descs.size(), 1, &cb, &ru, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL staging cmdbuf %s: %s\n", label, err);
          std::exit(1);
        }
        out_record_us += ru;
        return cb;
      };
      moe_stg_steps.clear();
      moe_stg_steps.reserve((size_t)n_moe_staging);
      std::vector<DispatchItem> cur;
      for (int l = 0; l < 40; ++l) {
        if (moe_loc[l] == MOE_STAGING) {
          MoeStgStep st;
          st.layer = l;
          build_layer_dispatches(cur, l, &st.moe_items);
          st.pre_items = std::move(cur);
          cur.clear();
          st.pre_cmd = make_cb(st.pre_items, st.pre_descs, "MOE-PRE");
          st.moe_cmd = make_cb(st.moe_items, st.moe_descs, "MOE-EXEC");
          moe_stg_steps.push_back(std::move(st));
        } else {
          build_layer_dispatches(cur, l);
        }
      }
      if (use_dp4a_all) {
        auto* k_hc_wr_norm = get_kernel("qwen4_layer_ops_fast.loom", "",
            use_fuse_v2 ? "fused_hc_write_rmsnorm_q8_1_f32" : "fused_hc_write_rmsnorm_f32");
        auto* k_hc_down_only = get_kernel("qwen4_layer_ops.loom", "", "hc_down_silu_only_f32");
        auto* k_hc_mix_q8 = get_kernel("qwen4_layer_ops_fast.loom", "", "fused_hc_mix_q8_1_f32");
        if (use_fuse_v2) {
          push(cur, k_hc_wr_norm, {b_R, b_block_out, b_hc_inj, weights.at("output_hc_norm.weight"), b_xn, b_q8_xn});
        } else {
          push(cur, k_hc_wr_norm, {b_R, b_block_out, b_hc_inj, weights.at("output_hc_norm.weight"), b_xn});
        }
        emit_dense_gemv(cur, "output_hc_down.weight", b_xn, b_hc_v, b_q8_xn, use_fuse_v2);
        push(cur, k_hc_down_only, {b_hc_v, b_hc_lo});
        emit_dense_gemv(cur, "output_hc_up.weight", b_hc_lo, b_hc_up, b_q8_hclo, false);
        push(cur, k_hc_mix_q8, {b_xn, b_hc_up, b_mixed, b_q8_mixed});
        emit_dense_gemv(cur, "output.weight", b_mixed, b_logits, b_q8_mixed, true);
      } else {
        auto* k_hc_norm = get_kernel("qwen4_layer_ops.loom", "", "hc_rmsnorm_f32");
        auto* k_hc_down_only = get_kernel("qwen4_layer_ops.loom", "", "hc_down_silu_only_f32");
        auto* k_hc_mix = get_kernel("qwen4_layer_ops.loom", "", "hc_mix_f32");
        push(cur, k_hc_norm, {b_R, weights.at("output_hc_norm.weight"), b_xn});
        emit_dense_gemv(cur, "output_hc_down.weight", b_xn, b_hc_v);
        push(cur, k_hc_down_only, {b_hc_v, b_hc_lo});
        emit_dense_gemv(cur, "output_hc_up.weight", b_hc_lo, b_hc_up);
        push(cur, k_hc_mix, {b_xn, b_hc_up, b_mixed});
        emit_dense_gemv(cur, "output.weight", b_mixed, b_logits);
      }
      push(cur, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage1_f32"), {b_logits, b_arg_val, b_arg_idx});
      push(cur, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage2_f32"), {b_arg_val, b_arg_idx, b_out_id});
      moe_tail_items = std::move(cur);
      moe_tail_cmd = make_cb(moe_tail_items, moe_tail_descs, "MOE-TAIL");
      use_reusable_cmd = true;
      std::printf("[GRAPH] Segmented MoE-Staging graph: %zu staged layers | JIT: %d kernels (%.2f s) | Record: %.2f ms\n",
                  moe_stg_steps.size(), jit_count, total_jit_ms / 1000.0, out_record_us / 1000.0);
      return;
    }

    step_items.clear();
    for (int l = 0; l < 40; ++l) build_layer_dispatches(step_items, l);

    // Final output HC Read (no inject) + LM Head Q6_K + 2-stage Argmax
    auto* k_hc_norm = get_kernel("qwen4_layer_ops.loom", "", "hc_rmsnorm_f32");
    auto* k_hc_down_only = get_kernel("qwen4_layer_ops.loom", "", "hc_down_silu_only_f32");
    auto* k_hc_mix = get_kernel("qwen4_layer_ops.loom", "", "hc_mix_f32");
    if (use_dp4a_all) {
      auto* k_hc_wr_norm = get_kernel("qwen4_layer_ops_fast.loom", "",
          use_fuse_v2 ? "fused_hc_write_rmsnorm_q8_1_f32" : "fused_hc_write_rmsnorm_f32");
      auto* k_hc_mix_q8 = get_kernel("qwen4_layer_ops_fast.loom", "", "fused_hc_mix_q8_1_f32");
      if (use_fuse_v2) {
        push(step_items, k_hc_wr_norm, {b_R, b_block_out, b_hc_inj, weights.at("output_hc_norm.weight"), b_xn, b_q8_xn});
      } else {
        push(step_items, k_hc_wr_norm, {b_R, b_block_out, b_hc_inj, weights.at("output_hc_norm.weight"), b_xn});
      }
      emit_dense_gemv(step_items, "output_hc_down.weight", b_xn, b_hc_v, b_q8_xn, use_fuse_v2);
      push(step_items, k_hc_down_only, {b_hc_v, b_hc_lo});
      emit_dense_gemv(step_items, "output_hc_up.weight", b_hc_lo, b_hc_up, b_q8_hclo, false);
      push(step_items, k_hc_mix_q8, {b_xn, b_hc_up, b_mixed, b_q8_mixed});
      emit_dense_gemv(step_items, "output.weight", b_mixed, b_logits, b_q8_mixed, true);
    } else {
      push(step_items, k_hc_norm, {b_R, weights.at("output_hc_norm.weight"), b_xn});
      emit_dense_gemv(step_items, "output_hc_down.weight", b_xn, b_hc_v);
      push(step_items, k_hc_down_only, {b_hc_v, b_hc_lo});
      emit_dense_gemv(step_items, "output_hc_up.weight", b_hc_lo, b_hc_up);
      push(step_items, k_hc_mix, {b_xn, b_hc_up, b_mixed});
      emit_dense_gemv(step_items, "output.weight", b_mixed, b_logits);
    }
    auto* k_arg1 = get_kernel("qwen4_layer_ops.loom", "", "argmax_stage1_f32");
    auto* k_arg2 = get_kernel("qwen4_layer_ops.loom", "", "argmax_stage2_f32");
    push(step_items, k_arg1, {b_logits, b_arg_val, b_arg_idx});
    push(step_items, k_arg2, {b_arg_val, b_arg_idx, b_out_id});

    step_descs.resize(step_items.size());
    // Automatic minimal barrier insertion via exact buffer RAW/WAW hazard tracking.
    // Note: weights/LUTs/cos_sin/pos are read-only during GPU step execution.
    auto is_writable = [&](hrx_hal_buffer_t* b) -> bool {
      if (b == b_R || b == b_xn || b == b_hc_v || b == b_hc_lo || b == b_hc_inj || b == b_hc_up ||
          b == b_mixed || b == b_q8_mixed || b == b_q8_4096 || b == b_q8_xn || b == b_q8_hclo || b == b_q8_sh || b == b_block_out ||
          b == b_ple_key || b == b_ple_val || b == b_ple_gated || b == b_ple_norm || b == b_ple_hist ||
          b == b_qkv_gate || b == b_qkv_conv || b == b_ba || b == b_gdn_y ||
          b == b_q_full || b == b_k_raw || b == b_v_raw || b == b_q_rot || b == b_qsa_y || b == b_qsa_part ||
          b == b_router_logits || b == b_router_cta_ctr || b == b_topk_ids || b == b_topk_w || b == b_shexp_gate ||
          b == b_moe_inter || b == b_moe_out || b == b_sh_inter ||
          b == b_logits || b == b_arg_val || b == b_arg_idx || b == b_out_id ||
          b == b_topk_s1_val || b == b_topk_s1_idx || b == b_topk_out) return true;
      for (int l = 0; l < 40; ++l) {
        if (b == b_gdn_state[l] || b == b_gdn_conv_st[l] || b == b_qsa_kcache[l] || b == b_qsa_vcache[l]) return true;
      }
      return false;
    };
    auto get_writes = [&](const DispatchItem& it) -> std::vector<hrx_hal_buffer_t*> {
      const std::string& sym = kernel_sym[it.kernel];
      if (sym == "hc_down_silu_split_f32") return {it.bufs[1], it.bufs[2]};
      if (sym == "fused_hc_down_silu_split_q8_dp4a" || sym == "fused_hc_down_silu_split_q8_dp4a_wg128" || sym == "fused_hc_down_silu_split_q8_dp4a_260wg") return {it.bufs[2], it.bufs[3]};
      if (sym == "fused_hc_write_rmsnorm_f32") return {it.bufs[0], it.bufs[4]};
      if (sym == "fused_hc_write_rmsnorm_q8_1_f32") return {it.bufs[0], it.bufs[4], it.bufs[5]};
      if (sym == "hc_rmsnorm_q8_1_f32") return {it.bufs[2], it.bufs[3]};
      if (sym == "fused_hc_mix_q8_1_f32") return {it.bufs[2], it.bufs[3]};
      if (sym == "fused_hc_up_mix_q8_1_f32" || sym.rfind("fused_hc_up_mix_q6k_q8_1_f32", 0) == 0) return {it.bufs[3], it.bufs[4]};
      if (sym == "ple_conv_add_update_f32" || sym == "ple_conv_add_update_f16_f32") return {it.bufs[0], it.bufs[4]};
      if (sym == "gdn_conv_silu_f32" || sym == "fused_gdn_conv_l2norm_f32") return {it.bufs[2], it.bufs[3]};
      if (sym == "gdn_qk_l2norm_f32") return {it.bufs[0]};
      if (sym == "gdn_step_out_norm_f32") return {it.bufs[0], it.bufs[7]};
      if (sym == "fused_gdn_delta_out_norm_gate_q8_1_f32") return {it.bufs[0], it.bufs[7]};
      if (sym == "fused_gdn_conv_delta_norm_gate_q8_1_f32") return {it.bufs[0], it.bufs[3], it.bufs[8]};
      if (sym == "gdn_delta_tile4_f32" || sym == "gdn_delta_tile8_reg_f32") return {it.bufs[0], it.bufs[5]};
      if (sym == "gdn_out_norm_gate_f32") return {it.bufs[2]};
      if (sym == "gdn_out_norm_gate_q8_1_f32") return {it.bufs[2], it.bufs[3]};
      if (sym.rfind("qsa_prep_rope_kv", 0) == 0) return {it.bufs[7], it.bufs[8], it.bufs[9]};
      if (sym.rfind("qsa_decode_attn_gate_q8_1", 0) == 0) return {it.bufs[5], it.bufs[6]};
      if (sym == "fused_router_gemv_topk8_shexp_mwg_f32") return {it.bufs[3], it.bufs[4], it.bufs[5], it.bufs[6], it.bufs[7]};
      if (sym == "router_topk8_shexp_f32" || sym == "router_topk8_shexp_warp_f32" || sym == "fused_router_gemv_topk8_shexp_f32") return {it.bufs[3], it.bufs[4], it.bufs[5]};
      if (sym == "argmax_stage1_f32") return {it.bufs[1], it.bufs[2]};
      if (sym == "dk_topk_stage1_f32") return {it.bufs[1], it.bufs[2]};
      if (sym == "dk_topk_stage2_f32") return {it.bufs[2]};
      if (sym == "hc_write_f32") return {it.bufs[0]};
      if (sym == "mtp_eh_norm_per_hc_f32" || sym == "mtp_eh_norm_pooled_f32") return {it.bufs[4], it.bufs[5]};
      // All other kernels write only their last buffer argument
      if (!it.bufs.empty()) return {it.bufs.back()};
      return {};
    };
    std::vector<hrx_hal_buffer_t*> dirty;
    size_t n_barriers = 0;
    for (size_t i = 0; i < step_items.size(); ++i) {
      step_descs[i].kernel = step_items[i].kernel;
      step_descs[i].buffers = step_items[i].bufs.data();
      step_descs[i].buffer_count = step_items[i].bufs.size();
      step_descs[i].grid_x = 0;
      step_descs[i].grid_y = 0;
      step_descs[i].grid_z = 0;
      step_descs[i].barrier_after = 0;
    }
    // Full RAW / WAW / WAR hazard tracking across dispatches since last barrier.
    std::vector<hrx_hal_buffer_t*> read_since_bar;
    for (size_t i = 0; i < step_items.size(); ++i) {
      bool hazard = false;
      auto ws = get_writes(step_items[i]);
      for (auto* b : step_items[i].bufs) {
        if (!is_writable(b)) continue;
        if (std::find(dirty.begin(), dirty.end(), b) != dirty.end()) {
          hazard = true;
          break;
        }
      }
      if (!hazard) {
        for (auto* w : ws) {
          if (!is_writable(w)) continue;
          if (std::find(read_since_bar.begin(), read_since_bar.end(), w) != read_since_bar.end()) {
            hazard = true;
            break;
          }
        }
      }
      if (hazard && i > 0) {
        step_descs[i - 1].barrier_after = 1;
        n_barriers++;
        dirty.clear();
        read_since_bar.clear();
      }
      for (auto* b : step_items[i].bufs) {
        if (is_writable(b)) read_since_bar.push_back(b);
      }
      for (auto* w : ws) dirty.push_back(w);
    }

    int bmode = 2; // minimal hazard-tracked barriers
    if (const char* env_bm = std::getenv("STRATA_HRX_BARRIER_MODE")) bmode = std::atoi(env_bm);
    char err[512] = {};
    if (hrx_hal_cmdbuf_create(rt, step_descs.data(), step_descs.size(), bmode, &step_cmd, &out_record_us, err, sizeof(err)) == 0) {
      use_reusable_cmd = true;
      std::printf("[GRAPH] %zu dispatches (%zu barriers, mode=%d) | JIT: %d kernels (%.2f s) | Record: %.2f ms\n",
                  step_descs.size(), (bmode == 1 ? step_descs.size() - 1 : (bmode == 0 ? 0 : n_barriers)), bmode,
                  jit_count, total_jit_ms / 1000.0, out_record_us / 1000.0);
    } else {
      use_reusable_cmd = false;
      std::printf("[GRAPH] Reusable cmdbuf unsupported (%s), falling back to per-step ONE_SHOT cmdbuf | %zu dispatches | JIT: %d kernels (%.2f s)\n",
                  err, step_descs.size(), jit_count, total_jit_ms / 1000.0);
    }
  }


  void init_mtp_buffers() {
    b_n_acc = alloc_buf(4, true);
    b_const_3 = alloc_buf(4, false);
    {
      char err[512] = {};
      int32_t three = 3;
      if (hrx_hal_buffer_upload(rt, b_const_3, &three, sizeof(three), err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL upload b_const_3: %s\n", err);
        std::exit(1);
      }
    }
    b_pred4 = alloc_buf(16, false);
    b_draft_id = alloc_buf(4, false);
    b_emb_1 = alloc_buf(2048 * 4, false);
    b_R_mtp_h = alloc_buf(8192 * 4, true);
    if (!b_qsa_kcache_40) b_qsa_kcache_40 = alloc_buf((qsa_kv_half_bytes > 0) ? qsa_kv_half_bytes : (size_t)max_seq * 2 * 256 * 4, true);
    if (!b_qsa_vcache_40) b_qsa_vcache_40 = alloc_buf((qsa_kv_half_bytes > 0) ? qsa_kv_half_bytes : (size_t)max_seq * 2 * 256 * 4, true);
    b_emb_t4 = alloc_buf(4 * 2048 * 4, false);
    b_R_t4 = alloc_buf(4 * 8192 * 4, true);
    b_xn_t4 = alloc_buf(4 * 8192 * 4, false);
    b_hc_v_t4 = alloc_buf(4 * 260 * 4, false);
    b_hc_lo_t4 = alloc_buf(4 * 256 * 4, false);
    b_hc_inj_t4 = alloc_buf(4 * 4 * 4, false);
    b_hc_up_t4 = alloc_buf(4 * 8192 * 4, false);
    b_mixed_t4 = alloc_buf(4 * 2048 * 4, false);
    b_q8_mixed_t4 = alloc_buf(4 * 64 * 36, false);
    b_q8_4096_t4 = alloc_buf(4 * 128 * 36, false);
    b_q8_xn_t4 = alloc_buf(4 * 256 * 36, false);
    b_q8_hclo_t4 = alloc_buf(4 * 8 * 36, false);
    b_q8_sh_t4 = alloc_buf(4 * 16 * 36, false);
    b_block_out_t4 = alloc_buf(4 * 2048 * 4, false);
    b_ple_emb_t4 = alloc_buf(4 * 2048 * 4, false);
    b_ple_key_t4 = alloc_buf(4 * 8192 * 4, false);
    b_ple_val_t4 = alloc_buf(4 * 2048 * 4, false);
    b_ple_gated_t4 = alloc_buf(4 * 8192 * 4, false);
    b_ple_norm_t4 = alloc_buf(4 * 8192 * 4, false);
    for (int l = 0; l < 40; ++l) {
      if (l % 4 != 3) {
        b_qkv_gate_t4[l] = alloc_buf(4 * 12288 * 4, false);
        b_qkv_conv_t4[l] = alloc_buf(4 * 8192 * 4, false);
        b_ba_t4[l] = alloc_buf(4 * 64 * 4, false);
      }
    }
    b_gdn_y_t4 = alloc_buf(4 * 4096 * 4, false);
    b_q_full_t4 = alloc_buf(4 * 8192 * 4, false);
    b_k_raw_t4 = alloc_buf(4 * 512 * 4, false);
    b_v_raw_t4 = alloc_buf(4 * 512 * 4, false);
    b_q_rot_t4 = alloc_buf(4 * 4096 * 4, false);
    b_qsa_y_t4 = alloc_buf(4 * 4096 * 4, false);
    b_router_logits_t4 = alloc_buf(4 * 256 * 4, false);
    b_topk_ids_t4 = alloc_buf(4 * 8 * 4, false);
    b_topk_w_t4 = alloc_buf(4 * 8 * 4, false);
    b_shexp_gate_t4 = alloc_buf(4 * 4, false);
    b_moe_inter_t4 = alloc_buf(4 * 4096 * 4, false);
    b_sh_inter_t4 = alloc_buf(4 * 512 * 4, false);
    b_sh_out_t4 = alloc_buf(4 * 2048 * 4, false);
    b_arg_val_t4 = alloc_buf(4 * 256 * 4, false);
    b_arg_idx_t4 = alloc_buf(4 * 256 * 4, false);
  }

  void emit_dense_t4(std::vector<DispatchItem>& list, const std::string& tname,
                     hrx_hal_buffer_t* x, hrx_hal_buffer_t* y,
                     hrx_hal_buffer_t* q8_scratch = nullptr, bool x_already_q8 = false) {
    const auto& ti = wmeta.at(tname);
    hrx_hal_buffer_t* wb = weights.at(tname);
    uint64_t cols = ti.dims[0], rows = ti.dims[1];
    std::ostringstream cfg;
    auto ensure_q8 = [&]() {
      if (!x_already_q8) {
        if (!q8_scratch) {
          if (cols == 2048) q8_scratch = b_q8_mixed_t4;
          else if (cols == 4096) q8_scratch = b_q8_4096_t4;
          else if (cols == 8192) q8_scratch = b_q8_xn_t4;
          else if (cols == 256) q8_scratch = b_q8_hclo_t4;
          else if (cols == 512) q8_scratch = b_q8_sh_t4;
        }
        if (!q8_scratch) {
          std::fprintf(stderr, "FATAL emit_dense_t4 missing q8_scratch for %s (type=%s, id=%u, cols=%llu)\n",
                       tname.c_str(), ggml_type_name(ti.type), ti.type, (unsigned long long)cols);
          std::exit(1);
        }
        std::ostringstream qc; qc << "config.def @t4.cols = " << cols << " : index\n";
        push(list, get_kernel("dense_gemvs_t4.loom", qc.str(), "quantize_f32_to_q8_1_t4"), {x, q8_scratch});
      }
    };
    if (ti.type == GGML_F32) {
      cfg << "config.def @t4.rows = " << rows << " : index\nconfig.def @t4.cols = " << cols << " : index\n";
      push(list, get_kernel("dense_gemvs_t4.loom", cfg.str(), "gemv_f32_vec4_t4"), {wb, x, y});
    } else if (ti.type == GGML_BF16) {
      cfg << "config.def @t4.rows = " << rows << " : index\nconfig.def @t4.cols = " << cols << " : index\n";
      push(list, get_kernel("dense_gemvs_t4.loom", cfg.str(), "gemv_bf16_vec4_t4"), {wb, x, y});
    } else if (ti.type == GGML_F16) {
      cfg << "config.def @t4.rows = " << rows << " : index\nconfig.def @t4.cols = " << cols << " : index\n";
      push(list, get_kernel("dense_gemvs_t4.loom", cfg.str(), "gemv_f16_vec4_t4"), {wb, x, y});
    } else if (ti.type == GGML_Q8_0) {
      ensure_q8();
      cfg << "config.def @t4.rows = " << rows << " : index\nconfig.def @t4.bpr = " << (cols / 32) << " : index\n";
      push(list, get_kernel("dense_gemvs_t4.loom", cfg.str(), "gemv_q8_0_dp4a_t4"), {wb, q8_scratch, y});
    } else if (ti.type == GGML_Q6_K) {
      ensure_q8();
      cfg << "config.def @t4.rows = " << rows << " : index\nconfig.def @t4.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("dense_gemvs_t4.loom", cfg.str(), "gemv_q6_k_dp4a_t4"), {wb, q8_scratch, y});
    } else if (ti.type == GGML_Q5_K) {
      ensure_q8();
      cfg << "config.def @t4.rows = " << rows << " : index\nconfig.def @t4.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("dense_gemvs_t4.loom", cfg.str(), "gemv_q5_k_dp4a_t4"), {wb, q8_scratch, y});
    } else if (ti.type == GGML_Q4_K) {
      ensure_q8();
      cfg << "config.def @t4.rows = " << rows << " : index\nconfig.def @t4.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("dense_gemvs_t4.loom", cfg.str(), "gemv_q4_k_dp4a_t4"), {wb, q8_scratch, y});
    } else if (ti.type == GGML_IQ4_XS) {
      ensure_q8();
      cfg << "config.def @t4.rows = " << rows << " : index\nconfig.def @t4.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("dense_gemvs_t4.loom", cfg.str(), "gemv_iq4_xs_dp4a_lds_t4"), {wb, b_iq4xs_pair, q8_scratch, y});
    } else if (ti.type == GGML_IQ3_XXS || ti.type == GGML_IQ3_S || ti.type == GGML_IQ2_S) {
      ensure_q8();
      const char* sym = (ti.type == GGML_IQ3_XXS) ? "gemv_iq3_xxs_dp4a_t4"
                      : (ti.type == GGML_IQ3_S)   ? "gemv_iq3_s_dp4a_t4"
                                                  : "gemv_iq2_s_dp4a_t4";
      cfg << "config.def @diq.rows = " << rows << " : index\nconfig.def @diq.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("dense_gemvs_iq.loom", cfg.str(), sym), {wb, iq_grid_buf(ti.type), q8_scratch, y});
    } else {
      std::fprintf(stderr, "FATAL unsupported T=4 dense type %s (id=%u) for %s\n", ggml_type_name(ti.type), ti.type, tname.c_str());
      std::exit(1);
    }
  }

  hrx_hal_cmdbuf_t* compile_graph_minbar(std::vector<DispatchItem>& items, std::vector<hrx_hal_dispatch_desc_t>& descs, const char* label, double& rec_us) {
    descs.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      descs[i] = {items[i].kernel, items[i].bufs.data(), items[i].bufs.size(), 0, 0, 0, 0};
    }
    auto is_ro = [&](hrx_hal_buffer_t* b) -> bool {
      if (b == b_iq3s_grid || b == b_iq2s_grid || b == b_iq2xs_grid || b == b_iq2xxs_grid ||
          b == b_iq3xxs_grid || b == b_iq1s_grid || b == b_iq4nl_lut || b == b_iq4xs_pair ||
          b == b_cos_sin || b == b_pos || b == b_n_acc || b == b_const_3 || b == b_ple_emb || b == b_ple_emb_t4 || b == b_emb_1 || b == b_emb_t4 || b == b_topk_k) return true;
      for (const auto& kv : weights) if (kv.second == b) return true;
      for (int l = 0; l < 40; ++l) {
        if (b == b_hyb_gate_v[l] || b == b_hyb_up_v[l] || b == b_hyb_down_v[l] || b == b_hyb_slot_map[l]) return true;
      }
      return false;
    };
    auto get_ws = [&](const DispatchItem& it) -> std::vector<hrx_hal_buffer_t*> {
      const std::string& sym = kernel_sym[it.kernel];
      if (sym.find("hc_write_rmsnorm_q8_1") != std::string::npos) return {it.bufs[0], it.bufs[4], it.bufs[5]};
      if (sym == "broadcast_hc_rmsnorm_q8_1_t4") return {it.bufs[2], it.bufs[3], it.bufs[4]};
      if (sym.find("hc_rmsnorm_q8_1") != std::string::npos) return {it.bufs[2], it.bufs[3]};
      if (sym.find("hc_down_silu_split") != std::string::npos) return {it.bufs[it.bufs.size()-2], it.bufs.back()};
      if (sym.find("hc_mix_q8_1") != std::string::npos) return {it.bufs[2], it.bufs[3]};
      if (sym == "fused_hc_up_mix_q6k_q8_1_t4" || sym == "fused_hc_up_mix_q8_1_t4") return {it.bufs[3], it.bufs[4]};
      if (sym == "ple_conv_verify_bf16_t4" || sym == "ple_conv_verify_f16_t4") return {it.bufs[0]};
      if (sym == "ple_conv_add_update_f32" || sym == "ple_conv_add_update_f16_f32") return {it.bufs[0], it.bufs[4]};
      if (sym == "mtp_sl_wht_quant_x") return {it.bufs[1], it.bufs[2]};
      if (sym == "mtp_sl_score_blocks") return {it.bufs[4]};
      if (sym == "mtp_sl_select_topk_blocks") return {it.bufs[1]};
      if (sym == "mtp_sl_gemv_selected_q6k_argmax" || sym == "mtp_sl_gemv_selected_q5k_argmax") return {it.bufs[3], it.bufs[4]};
      if (sym == "fused_gdn_conv_l2norm_verify_t4") return {it.bufs[3]};
      if (sym == "gdn_delta_commit_t4_f32") return {it.bufs[0]};
      if (sym == "gdn_delta_verify_t4_f32") return {it.bufs[5]};
      if (sym.find("gdn_out_norm_gate_q8_1") != std::string::npos) return {it.bufs[2], it.bufs[3]};
      if (sym.find("qsa_prep_rope_kv") != std::string::npos) return {it.bufs[7], it.bufs[8], it.bufs[9]};
      if (sym.find("qsa_decode_attn_gate_q8_1") != std::string::npos) return {it.bufs[5], it.bufs[6]};
      if (sym == "fused_router_gemv_topk8_shexp_mwg_f32") return {it.bufs[3], it.bufs[4], it.bufs[5], it.bufs[6], it.bufs[7]};
      if (sym.find("router_topk8_shexp") != std::string::npos || sym == "fused_router_gemv_topk8_shexp_f32") return {it.bufs[3], it.bufs[4], it.bufs[5]};
      if (sym.find("argmax_stage1") != std::string::npos) return {it.bufs[1], it.bufs[2]};
      if (sym == "dk_topk_stage1_f32") return {it.bufs[1], it.bufs[2]};
      if (sym == "dk_topk_stage2_f32") return {it.bufs[2]};
      if (sym == "gemv_q6_k_dp4a_argmax_s1_t4" || sym == "gemv_q5_k_dp4a_argmax_s1_t4") return {it.bufs[2], it.bufs[3]};
      if (sym == "hc_write_f32") return {it.bufs[0]};
      if (sym == "mtp_eh_norm_per_hc_f32" || sym == "mtp_eh_norm_pooled_f32") return {it.bufs[4], it.bufs[5]};
      if (sym == "moe_hyb_count_topk") return {it.bufs[1]};
      if (sym == "fused_moe_gu_swiglu_iq4_xs_dp4a_hyb_cnt" ||
          sym == "fused_moe_gu_swiglu_iq4_xs_dp4a_t4_hyb_cnt") return {it.bufs[6], it.bufs.back()};
      if (sym == "fused_moe_gu_swiglu_q4_k_dp4a_hyb_cnt" || sym == "fused_moe_gu_swiglu_q5_k_dp4a_hyb_cnt" ||
          sym == "fused_moe_gu_swiglu_q4_k_dp4a_t4_hyb_cnt" || sym == "fused_moe_gu_swiglu_q5_k_dp4a_t4_hyb_cnt") return {it.bufs[5], it.bufs.back()};
      if (!it.bufs.empty()) return {it.bufs.back()};
      return {};
    };
    std::vector<hrx_hal_buffer_t*> dirty;
    std::vector<hrx_hal_buffer_t*> read_since_bar;
    size_t n_bar = 0;
    for (size_t i = 0; i < items.size(); ++i) {
      bool hz = false;
      auto ws = get_ws(items[i]);
      // RAW / WAW check
      for (auto* b : items[i].bufs) {
        if (is_ro(b)) continue;
        if (std::find(dirty.begin(), dirty.end(), b) != dirty.end()) { hz = true; break; }
      }
      // WAR check (safe for in-place/copy_R_f32 updates)
      if (!hz) {
        for (auto* w : ws) {
          if (is_ro(w)) continue;
          if (std::find(read_since_bar.begin(), read_since_bar.end(), w) != read_since_bar.end()) { hz = true; break; }
        }
      }
      if (hz && i > 0) { descs[i - 1].barrier_after = 1; n_bar++; dirty.clear(); read_since_bar.clear(); }
      for (auto* b : items[i].bufs) {
        if (!is_ro(b)) read_since_bar.push_back(b);
      }
      for (auto* w : ws) dirty.push_back(w);
    }
    int bmode = 2;
    if (const char* eb = std::getenv("STRATA_HRX_BARRIER_MODE")) bmode = std::atoi(eb);
    hrx_hal_cmdbuf_t* cb = nullptr;
    char err[512] = {};
    if (hrx_hal_cmdbuf_create(rt, descs.data(), descs.size(), bmode, &cb, &rec_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL cmdbuf %s: %s\n", label, err);
      std::exit(1);
    }
    std::printf("[GRAPH %s] %zu dispatches (%zu barriers) | Record: %.2f ms\n", label, descs.size(), n_bar, rec_us / 1000.0);
    return cb;
  }

  void build_mtp_graphs() {
    init_mtp_buffers();
    auto* k_wr_norm_t4 = get_kernel("qwen4_layer_ops_t4.loom", "", "fused_hc_write_rmsnorm_q8_1_t4");
    use_bcast_norm_t4 = (std::getenv("STRATA_HRX_BCAST_NORM_T4") &&
                         std::string(std::getenv("STRATA_HRX_BCAST_NORM_T4")) == "1");
    auto* k_bcast_norm_q8_t4 = use_bcast_norm_t4
                                   ? get_kernel("qwen4_layer_ops_t4.loom", "", "broadcast_hc_rmsnorm_q8_1_t4")
                                   : nullptr;
    auto* k_norm_q8_t4 = get_kernel("qwen4_layer_ops_t4.loom", "", "hc_rmsnorm_q8_1_t4");
    auto* k_mix_q8_t4 = get_kernel("qwen4_layer_ops_t4.loom", "", "fused_hc_mix_q8_1_t4");
    const bool allow_hc_up_q6k_t4 =
        (hrx_hal_runtime_is_gfx12(rt) != 0) &&
        (!std::getenv("STRATA_HRX_HC_UP_Q6K_T4") || std::string(std::getenv("STRATA_HRX_HC_UP_Q6K_T4")) != "0");
    auto* k_hc_up_mix_q6k_t4 = allow_hc_up_q6k_t4
                                   ? get_kernel("qwen4_layer_ops_t4.loom", "", "fused_hc_up_mix_q6k_q8_1_t4")
                                   : nullptr;
    const bool allow_hc_up_q8_t4 =
        (!std::getenv("STRATA_HRX_HC_UP_Q8_T4") || std::string(std::getenv("STRATA_HRX_HC_UP_Q8_T4")) != "0");
    auto* k_hc_up_mix_q8_t4 = allow_hc_up_q8_t4
                                  ? get_kernel("qwen4_layer_ops_t4.loom", "", "fused_hc_up_mix_q8_1_t4")
                                  : nullptr;
    auto* k_hc_dn_t4 = get_kernel("dense_gemvs_t4.loom", "config.def @t4.bpr = 256 : index\n", "fused_hc_down_silu_split_q8_dp4a_t4");
    auto* k_qlo_t4 = get_kernel("dense_gemvs_t4.loom", "config.def @t4.cols = 256 : index\n", "quantize_f32_to_q8_1_t4");
    auto* k_q4k_t4 = get_kernel("dense_gemvs_t4.loom", "config.def @t4.cols = 4096 : index\n", "quantize_f32_to_q8_1_t4");
    auto* k_qsh_t4 = get_kernel("dense_gemvs_t4.loom", "config.def @t4.cols = 512 : index\n", "quantize_f32_to_q8_1_t4");
    auto* k_sh_gu_t4 = get_kernel("dense_gemvs_t4.loom", "", "fused_shared_gu_swiglu_q8_dp4a_t4");
    auto* k_sh_dn_t4 = get_kernel("dense_gemvs_t4.loom", "", "fused_shared_down_q8_f32_out_t4");
    auto* k_router_t4 = get_kernel("qwen4_layer_ops_t4.loom", "", "router_topk8_shexp_t4");
    auto* k_gdn_cl2_v = get_kernel("qwen4_layer_ops_t4.loom", "", "fused_gdn_conv_l2norm_verify_t4");
    auto* k_gdn_dv_t4 = get_kernel("qwen4_layer_ops_t4.loom", "", "gdn_delta_verify_t4_f32");
    auto* k_gdn_on_t4 = get_kernel("qwen4_layer_ops_t4.loom", "", "gdn_out_norm_gate_q8_1_t4");
    auto* k_qsa_prep_t4 = get_kernel(qsa_kv_mod("qwen4_layer_ops_t4.loom"), "", std::string("qsa_prep_rope_kv_t4") + qsa_kv_suf());
    auto* k_qsa_attn_t4 = get_kernel(qsa_kv_mod("qwen4_layer_ops_t4.loom"), "", std::string("qsa_decode_attn_gate_q8_1_t4") + qsa_kv_suf());
    auto* k_swiglu512_t4 = get_kernel("qwen4_layer_ops_t4.loom", "", "swiglu_t4_512");
    auto* k_scale2048_t4 = get_kernel("qwen4_layer_ops_t4.loom", "", "scale_vec2048_t4");
    auto* k_copy_r = get_kernel("qwen4_layer_ops_t4.loom", "", "copy_R_f32");
    auto* k_copy_rs = get_kernel("qwen4_layer_ops_t4.loom", "", "copy_R_slice_f32");

    // 1. Target T=4 Verify Graph (READ-ONLY recurrent states! 1x weight read -> 4 token logits)
    verify_items.clear();
    for (int l = 0; l < 40; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      if (l == 1) {
        // Apply blk.0 final hc_write into b_R_t4 before PLE (norm output overwritten right after PLE)
        push(verify_items, k_wr_norm_t4, {b_R_t4, b_block_out_t4, b_hc_inj_t4, weights.at("blk.0.hc_ffn_norm.weight"), b_xn_t4, b_q8_xn_t4});
        emit_dense_t4(verify_items, pfx + "ple_key.weight", b_ple_emb_t4, b_ple_key_t4);
        emit_dense_t4(verify_items, pfx + "ple_value.weight", b_ple_emb_t4, b_ple_val_t4);
        push(verify_items, get_kernel("qwen4_layer_ops_t4.loom", "", "ple_gate_bcast_t4"),
             {b_R_t4, b_ple_key_t4, b_ple_val_t4, weights.at(pfx + "ple_norm_key.weight"), weights.at(pfx + "ple_norm_query.weight"), b_ple_gated_t4});
        push(verify_items, k_norm_q8_t4, {b_ple_gated_t4, weights.at(pfx + "ple_norm_conv.weight"), b_ple_norm_t4, b_q8_xn_t4});
        bool ple_f16 = (wmeta.at(pfx + "ple_conv1d.weight").type == GGML_F16);
        push(verify_items, get_kernel("qwen4_layer_ops_t4.loom", "", ple_f16 ? "ple_conv_verify_f16_t4" : "ple_conv_verify_bf16_t4"),
             {b_R_t4, b_ple_gated_t4, b_ple_norm_t4, weights.at(pfx + "ple_conv1d.weight"), b_ple_hist});
        push(verify_items, k_norm_q8_t4, {b_R_t4, weights.at(pfx + "hc_attn_norm.weight"), b_xn_t4, b_q8_xn_t4});
      } else if (l == 0) {
        if (k_bcast_norm_q8_t4) {
          push(verify_items, k_bcast_norm_q8_t4, {b_emb_t4, weights.at(pfx + "hc_attn_norm.weight"), b_R_t4, b_xn_t4, b_q8_xn_t4});
        } else {
          push(verify_items, k_norm_q8_t4, {b_R_t4, weights.at(pfx + "hc_attn_norm.weight"), b_xn_t4, b_q8_xn_t4});
        }
      } else {
        push(verify_items, k_wr_norm_t4, {b_R_t4, b_block_out_t4, b_hc_inj_t4, weights.at(pfx + "hc_attn_norm.weight"), b_xn_t4, b_q8_xn_t4});
      }
      if (wmeta.at(pfx + "hc_attn_down_inject.weight").type != GGML_Q8_0) {
        std::fprintf(stderr, "FATAL T=4 verify requires Q8_0 for %s (got %s)\n",
                     (pfx + "hc_attn_down_inject.weight").c_str(),
                     ggml_type_name(wmeta.at(pfx + "hc_attn_down_inject.weight").type));
        std::exit(1);
      }
      push(verify_items, k_hc_dn_t4, {weights.at(pfx + "hc_attn_down_inject.weight"), b_q8_xn_t4, b_hc_lo_t4, b_hc_inj_t4});
      if (k_hc_up_mix_q6k_t4 && wmeta.at(pfx + "hc_attn_up.weight").type == GGML_Q6_K &&
          wmeta.at(pfx + "hc_attn_up.weight").dims[0] == 256) {
        push(verify_items, k_hc_up_mix_q6k_t4,
             {weights.at(pfx + "hc_attn_up.weight"), b_hc_lo_t4, b_xn_t4, b_mixed_t4, b_q8_mixed_t4});
      } else if (k_hc_up_mix_q8_t4 && wmeta.at(pfx + "hc_attn_up.weight").type == GGML_Q8_0 &&
                 wmeta.at(pfx + "hc_attn_up.weight").dims[0] == 256) {
        push(verify_items, k_hc_up_mix_q8_t4,
             {weights.at(pfx + "hc_attn_up.weight"), b_hc_lo_t4, b_xn_t4, b_mixed_t4, b_q8_mixed_t4});
      } else {
        push(verify_items, k_qlo_t4, {b_hc_lo_t4, b_q8_hclo_t4});
        emit_dense_t4(verify_items, pfx + "hc_attn_up.weight", b_hc_lo_t4, b_hc_up_t4, b_q8_hclo_t4, true);
        push(verify_items, k_mix_q8_t4, {b_xn_t4, b_hc_up_t4, b_mixed_t4, b_q8_mixed_t4});
      }
      if (l % 4 == 3) {
        emit_dense_t4(verify_items, pfx + "attn_q.weight", b_mixed_t4, b_q_full_t4, b_q8_mixed_t4, true);
        emit_dense_t4(verify_items, pfx + "attn_k.weight", b_mixed_t4, b_k_raw_t4, b_q8_mixed_t4, true);
        emit_dense_t4(verify_items, pfx + "attn_v.weight", b_mixed_t4, b_v_raw_t4, b_q8_mixed_t4, true);
        push(verify_items, k_qsa_prep_t4, {b_q_full_t4, b_k_raw_t4, b_v_raw_t4,
                                           weights.at(pfx + "attn_q_norm.weight"), weights.at(pfx + "attn_k_norm.weight"),
                                           b_cos_sin, b_pos, b_q_rot_t4, b_qsa_kcache[l], b_qsa_vcache[l]});
        push(verify_items, k_qsa_attn_t4, {b_q_rot_t4, b_q_full_t4, b_qsa_kcache[l], b_qsa_vcache[l], b_pos, b_qsa_y_t4, b_q8_4096_t4});
        emit_dense_t4(verify_items, pfx + "attn_output.weight", b_qsa_y_t4, b_block_out_t4, b_q8_4096_t4, true);
      } else {
        emit_dense_t4(verify_items, pfx + "attn_qkv_gate.weight", b_mixed_t4, b_qkv_gate_t4[l], b_q8_mixed_t4, true);
        emit_dense_t4(verify_items, pfx + "ssm_beta_alpha.weight", b_mixed_t4, b_ba_t4[l], b_q8_mixed_t4, true);
        push(verify_items, k_gdn_cl2_v, {b_qkv_gate_t4[l], weights.at(pfx + "ssm_conv1d.weight"), b_gdn_conv_st[l], b_qkv_conv_t4[l]});
        push(verify_items, k_gdn_dv_t4, {b_gdn_state[l], b_qkv_conv_t4[l], b_ba_t4[l], weights.at(pfx + "ssm_dt.bias"), weights.at(pfx + "ssm_a"), b_gdn_y_t4});
        push(verify_items, k_gdn_on_t4, {b_qkv_gate_t4[l], weights.at(pfx + "ssm_norm.weight"), b_gdn_y_t4, b_q8_4096_t4});
        emit_dense_t4(verify_items, pfx + "ssm_out.weight", b_gdn_y_t4, b_block_out_t4, b_q8_4096_t4, true);
      }
      push(verify_items, k_wr_norm_t4, {b_R_t4, b_block_out_t4, b_hc_inj_t4, weights.at(pfx + "hc_ffn_norm.weight"), b_xn_t4, b_q8_xn_t4});
      if (wmeta.at(pfx + "hc_ffn_down_inject.weight").type != GGML_Q8_0) {
        std::fprintf(stderr, "FATAL T=4 verify requires Q8_0 for %s (got %s)\n",
                     (pfx + "hc_ffn_down_inject.weight").c_str(),
                     ggml_type_name(wmeta.at(pfx + "hc_ffn_down_inject.weight").type));
        std::exit(1);
      }
      push(verify_items, k_hc_dn_t4, {weights.at(pfx + "hc_ffn_down_inject.weight"), b_q8_xn_t4, b_hc_lo_t4, b_hc_inj_t4});
      if (k_hc_up_mix_q6k_t4 && wmeta.at(pfx + "hc_ffn_up.weight").type == GGML_Q6_K &&
          wmeta.at(pfx + "hc_ffn_up.weight").dims[0] == 256) {
        push(verify_items, k_hc_up_mix_q6k_t4,
             {weights.at(pfx + "hc_ffn_up.weight"), b_hc_lo_t4, b_xn_t4, b_mixed_t4, b_q8_mixed_t4});
      } else if (k_hc_up_mix_q8_t4 && wmeta.at(pfx + "hc_ffn_up.weight").type == GGML_Q8_0 &&
                 wmeta.at(pfx + "hc_ffn_up.weight").dims[0] == 256) {
        push(verify_items, k_hc_up_mix_q8_t4,
             {weights.at(pfx + "hc_ffn_up.weight"), b_hc_lo_t4, b_xn_t4, b_mixed_t4, b_q8_mixed_t4});
      } else {
        push(verify_items, k_qlo_t4, {b_hc_lo_t4, b_q8_hclo_t4});
        emit_dense_t4(verify_items, pfx + "hc_ffn_up.weight", b_hc_lo_t4, b_hc_up_t4, b_q8_hclo_t4, true);
        push(verify_items, k_mix_q8_t4, {b_xn_t4, b_hc_up_t4, b_mixed_t4, b_q8_mixed_t4});
      }

      const uint32_t sh_g_t = wmeta.at(pfx + "ffn_gate_shexp.weight").type;
      const uint32_t sh_u_t = wmeta.at(pfx + "ffn_up_shexp.weight").type;
      const uint32_t sh_d_t = wmeta.at(pfx + "ffn_down_shexp.weight").type;
      bool shexp_q8 = (sh_g_t == GGML_Q8_0 && sh_u_t == GGML_Q8_0 && sh_d_t == GGML_Q8_0);
      const bool allow_shexp_kq_t4 =
          (!std::getenv("STRATA_HRX_SHEXP_KQ_FUSE") || std::string(std::getenv("STRATA_HRX_SHEXP_KQ_FUSE")) != "0");
      bool shexp_q5k = allow_shexp_kq_t4 && (sh_g_t == GGML_Q5_K && sh_u_t == GGML_Q5_K && sh_d_t == GGML_Q5_K);
      bool shexp_q4k = allow_shexp_kq_t4 && (sh_g_t == GGML_Q4_K && sh_u_t == GGML_Q4_K && sh_d_t == GGML_Q4_K);
      bool shexp_kq_fused = (shexp_q5k || shexp_q4k);
      const char* shexp_kq_suf = shexp_q5k ? "q5_k" : "q4_k";
      const bool allow_shexp_iq_t4 =
          (!std::getenv("STRATA_HRX_SHEXP_IQ_FUSE") || std::string(std::getenv("STRATA_HRX_SHEXP_IQ_FUSE")) != "0");
      bool shexp_iq3xxs = allow_shexp_iq_t4 &&
                          (sh_g_t == GGML_IQ3_XXS && sh_u_t == GGML_IQ3_XXS && sh_d_t == GGML_IQ3_XXS);
      emit_dense_t4(verify_items, pfx + "ffn_gate_inp.weight", b_mixed_t4, b_router_logits_t4, b_q8_mixed_t4, true);
      if (shexp_q8) {
        push(verify_items, k_sh_gu_t4, {weights.at(pfx + "ffn_gate_shexp.weight"), weights.at(pfx + "ffn_up_shexp.weight"), b_q8_mixed_t4, b_sh_inter_t4});
      } else if (shexp_kq_fused) {
        auto* k_sh_gu_kq_t4 = get_kernel("qwen4_shexp_kquant_t4.loom", "",
                                         std::string("fused_shared_gu_swiglu_") + shexp_kq_suf + "_dp4a_t4");
        push(verify_items, k_sh_gu_kq_t4, {weights.at(pfx + "ffn_gate_shexp.weight"), weights.at(pfx + "ffn_up_shexp.weight"), b_q8_mixed_t4, b_sh_inter_t4});
      } else if (shexp_iq3xxs) {
        auto* k_sh_gu_iq_t4 = get_kernel("qwen4_shexp_iq_t4.loom", "",
                                         "fused_shared_gu_swiglu_iq3_xxs_dp4a_t4");
        push(verify_items, k_sh_gu_iq_t4, {weights.at(pfx + "ffn_gate_shexp.weight"), weights.at(pfx + "ffn_up_shexp.weight"), b_iq3xxs_grid, b_q8_mixed_t4, b_sh_inter_t4});
      } else {
        // Generic non-Q8_0 shared expert fallback (e.g., JP-UD-IQ2_S Q5_K)
        emit_dense_t4(verify_items, pfx + "ffn_gate_shexp.weight", b_mixed_t4, b_ple_val_t4, b_q8_mixed_t4, true);
        emit_dense_t4(verify_items, pfx + "ffn_up_shexp.weight", b_mixed_t4, b_block_out_t4, b_q8_mixed_t4, true);
        push(verify_items, k_swiglu512_t4, {b_ple_val_t4, b_block_out_t4, b_sh_inter_t4});
      }
      push(verify_items, k_router_t4, {b_router_logits_t4, weights.at(pfx + "ffn_gate_inp_shexp.weight"), b_mixed_t4, b_topk_ids_t4, b_topk_w_t4, b_shexp_gate_t4});
      uint32_t gu_type = wmeta.at(pfx + "ffn_gate_exps.weight").type;
      uint32_t dn_type = wmeta.at(pfx + "ffn_down_exps.weight").type;
      const bool use_hyb_gu_t4 =
          (moe_loc[l] == MOE_GTT) && b_hyb_slot_map[l] && b_hyb_hit_cnt[l] && is_kquant_moe(gu_type);
      const bool use_hyb_dn_t4 =
          (moe_loc[l] == MOE_GTT) && b_hyb_slot_map[l] && is_kquant_moe(dn_type);
      const bool allow_moe_gu_q8_t4 =
          (!std::getenv("STRATA_HRX_MOE_GU_Q8") || std::string(std::getenv("STRATA_HRX_MOE_GU_Q8")) != "0") &&
          (!std::getenv("STRATA_HRX_MOE_GU_Q8_T4") || std::string(std::getenv("STRATA_HRX_MOE_GU_Q8_T4")) != "0");
      const char* epair_gu = std::getenv("STRATA_HRX_MOE_T4_PAIR");
      const bool force_gu_pair = epair_gu && std::string(epair_gu) == "1" &&
                                 (gu_type == GGML_IQ3_S || gu_type == GGML_IQ2_XS);
      const bool use_moe_gu_q8_t4 =
          !use_hyb_gu_t4 && !force_gu_pair && allow_moe_gu_q8_t4 &&
          (gu_type == GGML_IQ2_XS || gu_type == GGML_IQ2_S || gu_type == GGML_Q4_K);
      if (use_hyb_gu_t4) {
        push_moe_gu_hyb(verify_items, gu_type,
                        weights.at(pfx + "ffn_gate_exps.weight"), weights.at(pfx + "ffn_up_exps.weight"),
                        b_hyb_gate_v[l], b_hyb_up_v[l], b_hyb_slot_map[l],
                        b_topk_ids_t4, b_q8_mixed_t4, b_moe_inter_t4, b_hyb_hit_cnt[l], /*t4=*/true);
      } else if (use_moe_gu_q8_t4) {
        std::string sym = "fused_moe_gu_swiglu_" + iq_suffix(gu_type) + "_dp4a_q8_1_t4";
        auto* k = get_kernel("moe_experts_t4.loom", "", sym);
        if (gu_type == GGML_Q4_K) {
          push(verify_items, k,
               {weights.at(pfx + "ffn_gate_exps.weight"), weights.at(pfx + "ffn_up_exps.weight"),
                b_topk_ids_t4, b_q8_mixed_t4, b_q8_4096_t4});
        } else {
          push(verify_items, k,
               {weights.at(pfx + "ffn_gate_exps.weight"), weights.at(pfx + "ffn_up_exps.weight"),
                iq_grid_buf(gu_type), b_topk_ids_t4, b_q8_mixed_t4, b_q8_4096_t4});
        }
      } else {
        push_moe_gu(verify_items, gu_type, true,
                    weights.at(pfx + "ffn_gate_exps.weight"), weights.at(pfx + "ffn_up_exps.weight"),
                    b_topk_ids_t4, b_q8_mixed_t4, b_moe_inter_t4);
      }
      if (shexp_q8) {
        push(verify_items, k_sh_dn_t4, {weights.at(pfx + "ffn_down_shexp.weight"), b_sh_inter_t4, b_shexp_gate_t4, b_sh_out_t4});
      } else if (shexp_kq_fused) {
        auto* k_sh_dn_kq_t4 = get_kernel("qwen4_shexp_kquant_t4.loom", "",
                                         std::string("fused_shared_down_") + shexp_kq_suf + "_f32_out_t4");
        push(verify_items, k_sh_dn_kq_t4, {weights.at(pfx + "ffn_down_shexp.weight"), b_sh_inter_t4, b_shexp_gate_t4, b_sh_out_t4});
      } else if (shexp_iq3xxs) {
        auto* k_sh_dn_iq_t4 = get_kernel("qwen4_shexp_iq_t4.loom", "",
                                         "fused_shared_down_iq3_xxs_f32_out_t4");
        push(verify_items, k_sh_dn_iq_t4, {weights.at(pfx + "ffn_down_shexp.weight"), b_iq3xxs_grid, b_sh_inter_t4, b_shexp_gate_t4, b_sh_out_t4});
      } else {
        push(verify_items, k_qsh_t4, {b_sh_inter_t4, b_q8_sh_t4});
        emit_dense_t4(verify_items, pfx + "ffn_down_shexp.weight", b_sh_inter_t4, b_ple_val_t4, b_q8_sh_t4, true);
        push(verify_items, k_scale2048_t4, {b_ple_val_t4, b_shexp_gate_t4, b_sh_out_t4});
      }
      if (!use_moe_gu_q8_t4) {
        push(verify_items, k_q4k_t4, {b_moe_inter_t4, b_q8_4096_t4});
      }
      if (use_hyb_dn_t4) {
        push_moe_dn_addsh_hyb(verify_items, dn_type,
                              weights.at(pfx + "ffn_down_exps.weight"), b_hyb_down_v[l],
                              b_hyb_slot_map[l], b_topk_ids_t4, b_topk_w_t4,
                              b_q8_4096_t4, b_sh_out_t4, b_block_out_t4, /*t4=*/true);
      } else {
        push_moe_dn_addsh(verify_items, dn_type, true,
                          weights.at(pfx + "ffn_down_exps.weight"),
                          b_topk_ids_t4, b_topk_w_t4, b_q8_4096_t4, b_sh_out_t4, b_block_out_t4);
      }
    }
    // Output HC + LM Head T=4 (output.weight 417 MB read ONCE for all 4 tokens)
    const char* eof = std::getenv("STRATA_HRX_OUTPUT_FUSE");
    const bool allow_output_fuse = (!eof || std::string(eof) != "0") && (hrx_hal_runtime_is_gfx12(rt) != 0);
    const bool out_hc_up_q6k = k_hc_up_mix_q6k_t4 && wmeta.at("output_hc_up.weight").type == GGML_Q6_K &&
                               wmeta.at("output_hc_up.weight").dims[0] == 256;
    const bool out_hc_up_q8 = !out_hc_up_q6k && k_hc_up_mix_q8_t4 && wmeta.at("output_hc_up.weight").type == GGML_Q8_0 &&
                              wmeta.at("output_hc_up.weight").dims[0] == 256;
    const bool out_hc_up_f32_in = out_hc_up_q6k || out_hc_up_q8 ||
                                  wmeta.at("output_hc_up.weight").type == GGML_BF16 ||
                                  wmeta.at("output_hc_up.weight").type == GGML_F32 ||
                                  wmeta.at("output_hc_up.weight").type == GGML_F16;
    push(verify_items, k_wr_norm_t4, {b_R_t4, b_block_out_t4, b_hc_inj_t4, weights.at("output_hc_norm.weight"), b_xn_t4, b_q8_xn_t4});
    const auto& out_hcd_ti = wmeta.at("output_hc_down.weight");
    if (allow_output_fuse && out_hc_up_f32_in && out_hcd_ti.type == GGML_Q8_0 &&
        out_hcd_ti.dims[0] == 8192 && out_hcd_ti.dims[1] == 256) {
      auto* k_out_hc_dn_t4 = get_kernel("qwen4_output_fused.loom",
                                        "config.def @of.bpr = 256 : index\n",
                                        "fused_hc_down_silu_only_q8_dp4a_t4");
      push(verify_items, k_out_hc_dn_t4,
           {weights.at("output_hc_down.weight"), b_q8_xn_t4, b_hc_lo_t4});
    } else {
      emit_dense_t4(verify_items, "output_hc_down.weight", b_xn_t4, b_hc_v_t4, b_q8_xn_t4, true);
      push(verify_items, get_kernel("qwen4_layer_ops_t4.loom", "", "hc_down_silu_only_t4"), {b_hc_v_t4, b_hc_lo_t4});
    }
    if (out_hc_up_q6k) {
      push(verify_items, k_hc_up_mix_q6k_t4,
           {weights.at("output_hc_up.weight"), b_hc_lo_t4, b_xn_t4, b_mixed_t4, b_q8_mixed_t4});
    } else if (out_hc_up_q8) {
      push(verify_items, k_hc_up_mix_q8_t4,
           {weights.at("output_hc_up.weight"), b_hc_lo_t4, b_xn_t4, b_mixed_t4, b_q8_mixed_t4});
    } else {
      if (!out_hc_up_f32_in) {
        push(verify_items, k_qlo_t4, {b_hc_lo_t4, b_q8_hclo_t4});
      }
      emit_dense_t4(verify_items, "output_hc_up.weight", b_hc_lo_t4, b_hc_up_t4, b_q8_hclo_t4, true);
      push(verify_items, k_mix_q8_t4, {b_xn_t4, b_hc_up_t4, b_mixed_t4, b_q8_mixed_t4});
    }
    const auto& out_ti = wmeta.at("output.weight");
    if (allow_output_fuse && (out_ti.type == GGML_Q6_K || out_ti.type == GGML_Q5_K) &&
        (out_ti.dims[0] % 256) == 0) {
      std::ostringstream ocfg;
      ocfg << "config.def @of.rows = " << out_ti.dims[1] << " : index\n"
           << "config.def @of.bpr = " << (out_ti.dims[0] / 256) << " : index\n";
      const char* asym = (out_ti.type == GGML_Q6_K) ? "gemv_q6_k_dp4a_argmax_s1_t4"
                                                    : "gemv_q5_k_dp4a_argmax_s1_t4";
      push(verify_items, get_kernel("qwen4_output_fused.loom", ocfg.str(), asym),
           {weights.at("output.weight"), b_q8_mixed_t4, b_arg_val_t4, b_arg_idx_t4});
    } else {
      if (!b_logits_t4) b_logits_t4 = alloc_buf(4 * 248320 * 4, false);
      emit_dense_t4(verify_items, "output.weight", b_mixed_t4, b_logits_t4, b_q8_mixed_t4, true);
      push(verify_items, get_kernel("qwen4_layer_ops_t4.loom", "", "argmax_stage1_t4"), {b_logits_t4, b_arg_val_t4, b_arg_idx_t4});
    }
    push(verify_items, get_kernel("qwen4_layer_ops_t4.loom", "", "argmax_stage2_t4"), {b_arg_val_t4, b_arg_idx_t4, b_pred4});
    double rv = 0, rc = 0, rd = 0, rcr = 0, rcrs = 0;
    verify_t4_cmd = compile_graph_minbar(verify_items, verify_descs, "VERIFY-T4", rv);

    // 2. Exact n_acc Commit Graph (Zero snapshot copies)
    commit_items.clear();
    push(commit_items, get_kernel("qwen4_layer_ops_t4.loom", "", "ple_conv_commit_t4"), {b_ple_norm_t4, b_n_acc, b_ple_hist});
    auto* k_cc = get_kernel("qwen4_layer_ops_t4.loom", "", "gdn_conv_commit_t4");
    auto* k_dc = get_kernel("qwen4_layer_ops_t4.loom", "", "gdn_delta_commit_t4_f32");
    for (int l = 0; l < 40; ++l) {
      if (l % 4 != 3) {
        push(commit_items, k_cc, {b_qkv_gate_t4[l], b_n_acc, b_gdn_conv_st[l]});
        push(commit_items, k_dc, {b_gdn_state[l], b_qkv_conv_t4[l], b_ba_t4[l],
                                  weights.at("blk." + std::to_string(l) + ".ssm_dt.bias"),
                                  weights.at("blk." + std::to_string(l) + ".ssm_a"), b_n_acc});
      }
    }
    commit_full_items = commit_items;
    push(commit_items, k_copy_rs, {b_R_t4, b_n_acc, b_R_mtp_h});
    commit_t4_cmd = compile_graph_minbar(commit_items, commit_descs, "COMMIT-T4", rc);

    // 3. Helper copy graphs for prefill & exact drafter KV sync
    copy_r_items.clear();
    push(copy_r_items, k_copy_r, {b_R, b_R_mtp_h});
    copy_r_to_h_cmd = compile_graph_minbar(copy_r_items, copy_r_descs, "COPY-R2H", rcr);

    copy_rs_items.clear();
    push(copy_rs_items, k_copy_rs, {b_R_t4, b_n_acc, b_R_mtp_h});
    copy_r_slice_to_h_cmd = compile_graph_minbar(copy_rs_items, copy_rs_descs, "COPY-RSLICE2H", rcrs);

    // 4. blk.40 MTP Drafter Graph (1 QSA layer + Q4_K MoE + nextn head)
    draft_items.clear();
    std::string p40 = "blk.40.";
    auto* k_q8k_1 = get_kernel("dense_gemvs.loom", "config.def @dg.cols = 8192 : index\n", "quantize_f32_to_q8_1");
    auto* k_q2k_1 = get_kernel("dense_gemvs.loom", "config.def @dg.cols = 2048 : index\n", "quantize_f32_to_q8_1");
    auto* k_q4k_1 = get_kernel("dense_gemvs.loom", "config.def @dg.cols = 4096 : index\n", "quantize_f32_to_q8_1");
    auto* k_q512_1 = get_kernel("dense_gemvs.loom", "config.def @dg.cols = 512 : index\n", "quantize_f32_to_q8_1");
    // Exact Qwen4 MTP input: R[c] = fc_embedding(enorm(e)) + fc_hidden(hnorm(R_last[c])) per HC stream!
    // Supports Strata v0.2.37-style --mtp-hnorm pooled|stream (one RMS over 8192 vs per-stream 2048).
    const char* eh_norm_sym = mtp_hnorm_pooled ? "mtp_eh_norm_pooled_f32" : "mtp_eh_norm_per_hc_f32";
    push(draft_items, get_kernel("qwen4_layer_ops_t4.loom", "", eh_norm_sym),
         {b_emb_1, b_R_mtp_h, weights.at(p40 + "nextn.enorm.weight"), weights.at(p40 + "nextn.hnorm.weight"), b_ple_val, b_qkv_conv});
    push(draft_items, k_q2k_1, {b_ple_val, b_q8_mixed});
    push(draft_items, k_q8k_1, {b_qkv_conv, b_q8_xn});
    push(draft_items, get_kernel("mtp_q4k_moe.loom", "", "mtp_eh_proj_per_hc_q4_k_dp4a"),
         {weights.at(p40 + "nextn.eh_proj.weight"), b_q8_mixed, b_q8_xn, b_R});
    auto* k_hcn = get_kernel("qwen4_layer_ops.loom", "", "hc_rmsnorm_f32");
    auto* k_hcds = get_kernel("qwen4_layer_ops.loom", "", "hc_down_silu_split_f32");
    auto* k_hcm = get_kernel("qwen4_layer_ops.loom", "", "hc_mix_f32");
    auto* k_hcw = get_kernel("qwen4_layer_ops.loom", "", "hc_write_f32");
    push(draft_items, k_hcn, {b_R, weights.at(p40 + "hc_attn_norm.weight"), b_xn});
    emit_dense_gemv(draft_items, p40 + "hc_attn_down_inject.weight", b_xn, b_hc_v, b_q8_xn, false);
    push(draft_items, k_hcds, {b_hc_v, b_hc_lo, b_hc_inj});
    emit_dense_gemv(draft_items, p40 + "hc_attn_up.weight", b_hc_lo, b_hc_up, b_q8_hclo, false);
    push(draft_items, k_hcm, {b_xn, b_hc_up, b_mixed});
    emit_dense_gemv(draft_items, p40 + "attn_q.weight", b_mixed, b_q_full, b_q8_mixed, false);
    emit_dense_gemv(draft_items, p40 + "attn_k.weight", b_mixed, b_k_raw, b_q8_mixed, true);
    emit_dense_gemv(draft_items, p40 + "attn_v.weight", b_mixed, b_v_raw, b_q8_mixed, true);
    push(draft_items, get_kernel(qsa_kv_mod("qwen4_layer_ops.loom"), "", std::string("qsa_prep_rope_kv") + qsa_kv_suf_f32()),
         {b_q_full, b_k_raw, b_v_raw, weights.at(p40 + "attn_q_norm.weight"), weights.at(p40 + "attn_k_norm.weight"),
          b_cos_sin, b_pos, b_q_rot, b_qsa_kcache_40, b_qsa_vcache_40});
    {
      const char* emff = std::getenv("STRATA_HRX_MTP_FULL_FUSE");
      if (!emff || std::string(emff) != "0") {
        push(commit_full_items, k_copy_rs, {b_R_t4, b_const_3, b_R_mtp_h});
        for (const auto& it : draft_items) commit_full_items.push_back(it);
        push(commit_full_items, k_copy_rs, {b_R_t4, b_n_acc, b_R_mtp_h});
        double rcf = 0.0;
        commit_t4_full_cmd = compile_graph_minbar(commit_full_items, commit_full_descs, "COMMIT-T4-FULL", rcf);
      }
    }
    push(draft_items, get_kernel(qsa_kv_mod("qwen4_layer_ops.loom"), "", std::string("qsa_decode_attn_gate") + qsa_kv_suf_f32()),
         {b_q_rot, b_q_full, b_qsa_kcache_40, b_qsa_vcache_40, b_pos, b_qsa_y});
    emit_dense_gemv(draft_items, p40 + "attn_output.weight", b_qsa_y, b_block_out, b_q8_4096, false);
    push(draft_items, k_hcw, {b_R, b_block_out, b_hc_inj});
    push(draft_items, k_hcn, {b_R, weights.at(p40 + "hc_ffn_norm.weight"), b_xn});
    emit_dense_gemv(draft_items, p40 + "hc_ffn_down_inject.weight", b_xn, b_hc_v, b_q8_xn, false);
    push(draft_items, k_hcds, {b_hc_v, b_hc_lo, b_hc_inj});
    emit_dense_gemv(draft_items, p40 + "hc_ffn_up.weight", b_hc_lo, b_hc_up, b_q8_hclo, false);
    push(draft_items, k_hcm, {b_xn, b_hc_up, b_mixed});
    emit_dense_gemv(draft_items, p40 + "ffn_gate_inp.weight", b_mixed, b_router_logits, b_q8_mixed, true);
    push(draft_items, get_kernel("qwen4_layer_ops.loom", "", "router_topk8_shexp_f32"),
         {b_router_logits, weights.at(p40 + "ffn_gate_inp_shexp.weight"), b_mixed, b_topk_ids, b_topk_w, b_shexp_gate});
    push(draft_items, k_q2k_1, {b_mixed, b_q8_mixed});
    uint32_t gu40_type = wmeta.at(p40 + "ffn_gate_exps.weight").type;
    uint32_t dn40_type = wmeta.at(p40 + "ffn_down_exps.weight").type;
    const uint32_t sh40_g_t = wmeta.at(p40 + "ffn_gate_shexp.weight").type;
    const uint32_t sh40_u_t = wmeta.at(p40 + "ffn_up_shexp.weight").type;
    const uint32_t sh40_d_t = wmeta.at(p40 + "ffn_down_shexp.weight").type;
    const bool allow_shexp40_kq = (!std::getenv("STRATA_HRX_SHEXP_KQ_FUSE") || std::string(std::getenv("STRATA_HRX_SHEXP_KQ_FUSE")) != "0");
    const bool sh40_q8 = allow_shexp40_kq && (sh40_g_t == GGML_Q8_0 && sh40_u_t == GGML_Q8_0 && sh40_d_t == GGML_Q8_0);
    const bool sh40_q5k = allow_shexp40_kq && (sh40_g_t == GGML_Q5_K && sh40_u_t == GGML_Q5_K && sh40_d_t == GGML_Q5_K);
    const bool sh40_q4k = allow_shexp40_kq && (sh40_g_t == GGML_Q4_K && sh40_u_t == GGML_Q4_K && sh40_d_t == GGML_Q4_K);
    auto emit_shexp40_fused = [&]() {
      if (sh40_q8) {
        push(draft_items, get_kernel("dense_gemvs_dp4a.loom", "", "fused_shared_gu_swiglu_q8_dp4a"),
             {weights.at(p40 + "ffn_gate_shexp.weight"), weights.at(p40 + "ffn_up_shexp.weight"), b_q8_mixed, b_sh_inter});
        push(draft_items, get_kernel("dense_gemvs_dp4a.loom", "", "fused_shared_down_q8_f32_out"),
             {weights.at(p40 + "ffn_down_shexp.weight"), b_sh_inter, b_shexp_gate, b_hc_up});
      } else if (sh40_q5k || sh40_q4k) {
        const char* suf = sh40_q5k ? "q5_k" : "q4_k";
        push(draft_items, get_kernel("qwen4_shexp_kquant.loom", "", std::string("fused_shared_gu_swiglu_") + suf + "_dp4a"),
             {weights.at(p40 + "ffn_gate_shexp.weight"), weights.at(p40 + "ffn_up_shexp.weight"), b_q8_mixed, b_sh_inter});
        push(draft_items, get_kernel("qwen4_shexp_kquant.loom", "", std::string("fused_shared_down_") + suf + "_f32_out"),
             {weights.at(p40 + "ffn_down_shexp.weight"), b_sh_inter, b_shexp_gate, b_hc_up});
      } else {
        emit_dense_gemv(draft_items, p40 + "ffn_gate_shexp.weight", b_mixed, b_ple_val, b_q8_mixed, true);
        emit_dense_gemv(draft_items, p40 + "ffn_up_shexp.weight", b_mixed, b_block_out, b_q8_mixed, true);
        push(draft_items, get_kernel("qwen4_layer_ops_fast.loom", "", "swiglu_f32_512"), {b_ple_val, b_block_out, b_sh_inter});
        push(draft_items, k_q512_1, {b_sh_inter, b_q8_sh});
        emit_dense_gemv(draft_items, p40 + "ffn_down_shexp.weight", b_sh_inter, b_ple_val, b_q8_sh, true);
        push(draft_items, get_kernel("qwen4_layer_ops_fast.loom", "", "scale_vec2048_f32"), {b_ple_val, b_shexp_gate, b_hc_up});
      }
    };
    if (gu40_type == GGML_Q4_K && dn40_type == GGML_Q4_K) {
      push(draft_items, get_kernel("mtp_q4k_moe.loom", "", "fused_moe_gu_swiglu_q4_k_dp4a"),
           {weights.at(p40 + "ffn_gate_exps.weight"), weights.at(p40 + "ffn_up_exps.weight"), b_topk_ids, b_q8_mixed, b_moe_inter});
      push(draft_items, k_q4k_1, {b_moe_inter, b_q8_4096});
      push(draft_items, get_kernel("mtp_q4k_moe.loom", "", "fused_moe_down_combine_q4_k_dp4a"),
           {weights.at(p40 + "ffn_down_exps.weight"), b_topk_ids, b_topk_w, b_q8_4096, b_moe_out});
      emit_shexp40_fused();
      push(draft_items, k_hcw, {b_R, b_moe_out, b_hc_inj});
      push(draft_items, k_hcw, {b_R, b_hc_up, b_hc_inj});
    } else {
      push_moe_gu(draft_items, gu40_type, false,
                  weights.at(p40 + "ffn_gate_exps.weight"), weights.at(p40 + "ffn_up_exps.weight"),
                  b_topk_ids, b_q8_mixed, b_moe_inter);
      emit_shexp40_fused();
      push(draft_items, k_q4k_1, {b_moe_inter, b_q8_4096});
      push_moe_dn_addsh(draft_items, dn40_type, false,
                        weights.at(p40 + "ffn_down_exps.weight"),
                        b_topk_ids, b_topk_w, b_q8_4096, b_hc_up, b_moe_out);
      push(draft_items, k_hcw, {b_R, b_moe_out, b_hc_inj});
    }
    // Save blk.40 hidden state R -> b_R_mtp_h in parallel with nextn head
    push(draft_items, k_copy_r, {b_R, b_R_mtp_h});
    // NextN head (optional BPE-prefix fast draft vocab: zero extra VRAM, target still verifies FULL vocab!)
    push(draft_items, k_hcn, {b_R, weights.at(p40 + "nextn.hc_head_norm.weight"), b_xn});
    emit_dense_gemv(draft_items, p40 + "nextn.hc_head_down.weight", b_xn, b_hc_v, b_q8_xn, false);
    push(draft_items, get_kernel("qwen4_layer_ops.loom", "", "hc_down_silu_only_f32"), {b_hc_v, b_hc_lo});
    emit_dense_gemv(draft_items, p40 + "nextn.hc_head_up.weight", b_hc_lo, b_hc_up, b_q8_hclo, false);
    push(draft_items, k_hcm, {b_xn, b_hc_up, b_mixed});
    if (draft_vocab > 0 && draft_vocab < (int)wmeta.at("output.weight").dims[1]) {
      const auto& oti = wmeta.at("output.weight");
      uint64_t dv = draft_vocab_map.empty() ? (uint64_t)draft_vocab : (uint64_t)draft_vocab_map.size();
      uint64_t cols = oti.dims[0];
      hrx_hal_buffer_t* lm_w = b_draft_lm_head ? b_draft_lm_head : weights.at("output.weight");
      std::ostringstream q2; q2 << "config.def @dg.cols = " << cols << " : index\n";
      push(draft_items, get_kernel("dense_gemvs.loom", q2.str(), "quantize_f32_to_q8_1"), {b_mixed, b_q8_mixed});
      std::ostringstream cfg;
      cfg << "config.def @dp.rows = " << dv << " : index\nconfig.def @dp.bpr = " << (cols / 256) << " : index\n";
      const char* dsym = (oti.type == GGML_Q6_K) ? "gemv_q6_k_dp4a"
                       : (oti.type == GGML_Q5_K) ? "gemv_q5_k_dp4a"
                       : (oti.type == GGML_Q4_K) ? "gemv_q4_k_dp4a"
                       : nullptr;
      if (dsym) {
        if (use_two_tier_dv && two_tier_dv.tier1_size() > 0 && two_tier_dv.tier1_size() < dv) {
          draft_items_t1 = draft_items;
          const uint64_t dv1 = (uint64_t)two_tier_dv.tier1_size();
          std::ostringstream cfg1;
          cfg1 << "config.def @dp.rows = " << dv1 << " : index\nconfig.def @dp.bpr = " << (cols / 256) << " : index\n";
          push(draft_items_t1, get_kernel("dense_gemvs_dp4a.loom", cfg1.str(), dsym), {lm_w, b_q8_mixed, b_logits});
          std::ostringstream acfg1; acfg1 << "config.def @q4.vocab = " << dv1 << " : index\n";
          push(draft_items_t1, get_kernel("qwen4_layer_ops.loom", acfg1.str(), "argmax_stage1_f32"), {b_logits, b_arg_val, b_arg_idx});
          push(draft_items_t1, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage2_f32"), {b_arg_val, b_arg_idx, b_draft_id});
          double rd1 = 0;
          draft_cmd_t1 = compile_graph_minbar(draft_items_t1, draft_descs_t1, "DRAFT-BLK40-T1", rd1);
        }
        push(draft_items, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), dsym), {lm_w, b_q8_mixed, b_logits});
        std::ostringstream acfg; acfg << "config.def @q4.vocab = " << dv << " : index\n";
        push(draft_items, get_kernel("qwen4_layer_ops.loom", acfg.str(), "argmax_stage1_f32"), {b_logits, b_arg_val, b_arg_idx});
        push(draft_items, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage2_f32"), {b_arg_val, b_arg_idx, b_draft_id});
      } else {
        emit_dense_gemv(draft_items, "output.weight", b_mixed, b_logits, b_q8_mixed, true);
        push(draft_items, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage1_f32"), {b_logits, b_arg_val, b_arg_idx});
        push(draft_items, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage2_f32"), {b_arg_val, b_arg_idx, b_draft_id});
      }
    } else if (use_mtp_shortlist && b_msl_signs && b_msl_rscale && b_msl_xq && b_msl_xsum &&
               b_msl_blk_scores && b_msl_selected && b_msl_arg_val && b_msl_arg_idx) {
      const auto& oti = wmeta.at("output.weight");
      const uint64_t cols = oti.dims[0];
      const uint64_t vocab = oti.dims[1];
      std::ostringstream mcfg;
      mcfg << "config.def @msl.vocab = " << vocab << " : index\n"
           << "config.def @msl.dim = " << cols << " : index\n"
           << "config.def @msl.blk = " << strata::msl::kDefaultBlk << " : index\n"
           << "config.def @msl.topk_blks = " << strata::msl::kDefaultTopkBlks << " : index\n"
           << "config.def @msl.bpr256 = " << (cols / 256) << " : index\n";
      std::ostringstream q2; q2 << "config.def @dg.cols = " << cols << " : index\n";
      const char* ssym = (oti.type == GGML_Q6_K) ? "mtp_sl_gemv_selected_q6k_argmax"
                                                 : "mtp_sl_gemv_selected_q5k_argmax";
      push(draft_items, get_kernel("qwen4_mtp_shortlist_gfx12.loom", mcfg.str(), "mtp_sl_wht_quant_x"),
           {b_mixed, b_msl_xq, b_msl_xsum});
      push(draft_items, get_kernel("qwen4_mtp_shortlist_gfx12.loom", mcfg.str(), "mtp_sl_score_blocks"),
           {b_msl_signs, b_msl_rscale, b_msl_xq, b_msl_xsum, b_msl_blk_scores});
      push(draft_items, get_kernel("qwen4_mtp_shortlist_gfx12.loom", mcfg.str(), "mtp_sl_select_topk_blocks"),
           {b_msl_blk_scores, b_msl_selected});
      push(draft_items, get_kernel("dense_gemvs.loom", q2.str(), "quantize_f32_to_q8_1"),
           {b_mixed, b_q8_mixed});
      push(draft_items, get_kernel("qwen4_mtp_shortlist_gfx12.loom", mcfg.str(), ssym),
           {weights.at("output.weight"), b_q8_mixed, b_msl_selected, b_msl_arg_val, b_msl_arg_idx});
      std::ostringstream a2cfg;
      a2cfg << "config.def @q4.wg256 = " << strata::msl::kDefaultTopkBlks << " : index\n";
      push(draft_items, get_kernel("qwen4_layer_ops.loom", a2cfg.str(), "argmax_stage2_f32"),
           {b_msl_arg_val, b_msl_arg_idx, b_draft_id});
    } else {
      emit_dense_gemv(draft_items, "output.weight", b_mixed, b_logits, b_q8_mixed, false);
      push(draft_items, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage1_f32"), {b_logits, b_arg_val, b_arg_idx});
      push(draft_items, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage2_f32"), {b_arg_val, b_arg_idx, b_draft_id});
    }
    draft_cmd = compile_graph_minbar(draft_items, draft_descs, "DRAFT-BLK40", rd);
    {
      const char* empf = std::getenv("STRATA_HRX_MTP_PARTIAL_FUSE");
      if (!empf || std::string(empf) != "0") {
        commit_draft0_items = commit_items;
        for (const auto& it : draft_items) commit_draft0_items.push_back(it);
        double rcd = 0.0;
        commit_t4_draft0_cmd = compile_graph_minbar(commit_draft0_items, commit_draft0_descs, "COMMIT-T4-DRAFT0", rcd);
      }
    }
  }

  void read_embed_row(GgufFile& model, int32_t tok, float emb_f32[2048]) {
    const auto& emb_ti = wmeta.at("token_embd.weight");
    uint64_t emb_row_bytes = 0;
    if (!strata::dt::dt_row_bytes(emb_ti.type, 2048, emb_row_bytes)) {
      std::fprintf(stderr, "FATAL unsupported token_embd type %s (id=%u)\n",
                   ggml_type_name(emb_ti.type), emb_ti.type);
      std::exit(1);
    }
    if (tok < 0 || (emb_ti.dims.size() >= 2 && (uint64_t)tok >= emb_ti.dims[1])) {
      std::fprintf(stderr, "FATAL token id %d out of embedding bounds\n", tok);
      std::exit(1);
    }
    uint64_t row_off = 0, emb_pos = 0, emb_end = 0;
    if (mul_u64_overflow((uint64_t)tok, emb_row_bytes, row_off) ||
        add_u64_overflow(model.data_offset + emb_ti.offset, row_off, emb_pos) ||
        add_u64_overflow(emb_pos, emb_row_bytes, emb_end) ||
        emb_end > model.file_size ||
        (emb_ti.dims.size() >= 2 && row_off + emb_row_bytes > emb_ti.nbytes)) {
      std::fprintf(stderr, "FATAL token_embd out of bounds for tok=%d (type=%s, row_bytes=%llu)\n",
                   tok, ggml_type_name(emb_ti.type), (unsigned long long)emb_row_bytes);
      std::exit(1);
    }
    uint8_t emb_raw[2048 * 4];
    if (emb_row_bytes > sizeof(emb_raw)) {
      std::fprintf(stderr, "FATAL token_embd row_bytes %llu exceeds buffer\n", (unsigned long long)emb_row_bytes);
      std::exit(1);
    }
    const uint8_t* ep = nullptr;
    if (model_mmap) {
      ep = model_mmap + emb_pos;
    } else {
      if (hrx_fseek64(model.fp, (int64_t)emb_pos, SEEK_SET) != 0 ||
          std::fread(emb_raw, 1, (size_t)emb_row_bytes, model.fp) != (size_t)emb_row_bytes) {
        std::fprintf(stderr, "FATAL embedding fread failed for tok=%d\n", tok);
        std::exit(1);
      }
      ep = emb_raw;
    }
    if (!strata::dt::decode_quant_row_f32(emb_ti.type, ep, (size_t)emb_row_bytes, 2048, emb_f32)) {
      std::fprintf(stderr, "FATAL failed decoding token_embd type %s (id=%u)\n",
                   ggml_type_name(emb_ti.type), emb_ti.type);
      std::exit(1);
    }
  }

  // Batch-decode embeddings (single stream, broadcast to 4 HC on GPU) and 16-head PLE rows.
  void prepare_chunk_inputs(GgufFile& model, GgufFile& ngram, uint64_t ngram_data_off,
                            const int32_t* tokens, size_t count, int32_t prev_io[2],
                            std::vector<float>& h_emb_out, std::vector<float>& h_ple_out) {
    h_emb_out.resize(count * 2048);
    h_ple_out.resize(count * 2048);
    for (size_t t = 0; t < count; ++t) {
      read_embed_row(model, tokens[t], h_emb_out.data() + t * 2048);
      compute_ple_row(model, ngram, ngram_data_off, tokens[t], prev_io, h_ple_out.data() + t * 2048);
    }
  }

  // ============================================================================
  // v1.2 Qwen4 40-layer Chunked Batch Prefill
  // ============================================================================
  std::string base_pq_cfg() const {
    std::ostringstream os;
    os << "config.def @pq.m = " << pf_max_m << " : index\n"
       << "config.def @pq.qsa_max_seq = " << max_seq << " : index\n";
    return os.str();
  }

  std::string base_pfm_cfg() const {
    std::ostringstream os;
    os << "config.def @pfm.max_m = " << pf_max_m << " : index\n";
    return os.str();
  }

  static bool is_wmma_q4_type(uint32_t t) {
    return t == GGML_F16 || t == GGML_BF16 || t == GGML_Q8_0 ||
           t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K || t == GGML_IQ4_XS;
  }

  void emit_pf_q4_gemm(std::vector<DispatchItem>& list, const std::string& tname,
                       hrx_hal_buffer_t* x_f32, hrx_hal_buffer_t* y,
                       hrx_hal_buffer_t* q8_buf, bool already_q8,
                       hrx_hal_buffer_t* x_f16 = nullptr, bool already_f16 = false) {
    const auto& ti = wmeta.at(tname);
    hrx_hal_buffer_t* wb = weights.at(tname);
    uint64_t cols = ti.dims[0], rows = ti.dims[1];
    if (use_pf_wmma && x_f16 != nullptr && (cols % 64) == 0 && is_wmma_q4_type(ti.type)) {
      if (!already_f16) {
        std::ostringstream fc;
        fc << "config.def @pq.m = " << pf_max_m << " : index\n"
           << "config.def @pq.f16_cols = " << cols << " : index\n";
        push(list, get_kernel("prefill_qwen4_ops.loom", fc.str(), "pq_f32_to_f16_batch"), {x_f32, x_f16, pf_meta});
      }
      uint64_t bpr32 = std::max<uint64_t>(1, cols / 32);
      uint64_t bpr256 = std::max<uint64_t>(1, cols / 256);
      uint64_t m_tiles128 = ((uint64_t)pf_max_m + 127) / 128;
      uint64_t n_tiles128 = (rows + 127) / 128;
      bool use_128 = (pf_max_m >= 128 && rows >= 128 && (m_tiles128 * n_tiles128) >= 128);
      std::ostringstream wc;
      wc << "config.def @wd.rows = " << rows << " : index\n"
         << "config.def @wd.cols = " << cols << " : index\n"
         << "config.def @wd.bpr32 = " << bpr32 << " : index\n"
         << "config.def @wd.bpr256 = " << bpr256 << " : index\n"
         << "config.def @wd.max_m = " << pf_max_m << " : index\n"
         << "config.def @wd.wg = 256 : index\n";
      if (ti.type == GGML_F16) {
        const char* sym = use_128 ? "wmma_gemm_f16_128x128" : "wmma_gemm_f16_64x64";
        push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), sym), {wb, x_f16, y, pf_meta});
      } else if (ti.type == GGML_BF16) {
        const char* sym = use_128 ? "wmma_gemm_bf16_128x128" : "wmma_gemm_bf16_64x64";
        push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), sym), {wb, x_f16, y, pf_meta});
      } else if (ti.type == GGML_Q8_0) {
        const char* sym = use_128 ? "wmma_gemm_q8_0_128x128" : "wmma_gemm_q8_0_64x64";
        push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), sym), {wb, x_f16, y, pf_meta});
      } else if (ti.type == GGML_Q4_K) {
        const char* sym = use_128 ? "wmma_gemm_q4_k_128x128" : "wmma_gemm_q4_k_64x64";
        push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), sym), {wb, x_f16, y, pf_meta});
      } else if (ti.type == GGML_Q5_K) {
        const char* sym = use_128 ? "wmma_gemm_q5_k_128x128" : "wmma_gemm_q5_k_64x64";
        push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), sym), {wb, x_f16, y, pf_meta});
      } else if (ti.type == GGML_Q6_K) {
        const char* sym = use_128 ? "wmma_gemm_q6_k_128x128" : "wmma_gemm_q6_k_64x64";
        push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), sym), {wb, x_f16, y, pf_meta});
      } else if (ti.type == GGML_IQ4_XS) {
        const char* sym = use_128 ? "wmma_gemm_iq4_xs_128x128" : "wmma_gemm_iq4_xs_64x64";
        push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), sym), {wb, b_iq4xs_pair, x_f16, y, pf_meta});
      }
      return;
    }
    std::ostringstream c;
    c << "config.def @pfd.rows = " << rows << " : index\n"
      << "config.def @pfd.cols = " << cols << " : index\n"
      << "config.def @pfd.max_m = " << pf_max_m << " : index\n"
      << "config.def @pfd.wg = 256 : index\n";
    auto ensure_q8 = [&]() {
      if (!already_q8) {
        std::ostringstream qc;
        qc << "config.def @pfd.cols = " << cols << " : index\n"
           << "config.def @pfd.max_m = " << pf_max_m << " : index\n"
           << "config.def @pfd.wg = 256 : index\n";
        push(list, get_kernel("prefill_dense_dp4a.loom", qc.str(), "pf_quantize_f32_to_q8_1_batch"),
             {x_f32, q8_buf, pf_meta});
      }
    };
    if (ti.type == GGML_F32) {
      c << "config.def @pfd.bpr = " << (cols / 32) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), "pf_gemm_f32_batch"), {wb, x_f32, y, pf_meta});
    } else if (ti.type == GGML_F16) {
      c << "config.def @pfd.bpr = " << (cols / 32) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), "pf_gemm_f16_batch"), {wb, x_f32, y, pf_meta});
    } else if (ti.type == GGML_BF16) {
      c << "config.def @pfd.bpr = " << (cols / 32) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), "pf_gemm_bf16_batch"), {wb, x_f32, y, pf_meta});
    } else if (ti.type == GGML_Q8_0) {
      ensure_q8();
      c << "config.def @pfd.bpr = " << (cols / 32) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), "pf_gemm_q8_0_dp4a"), {wb, q8_buf, y, pf_meta});
    } else if (ti.type == GGML_Q4_K) {
      ensure_q8();
      c << "config.def @pfd.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), "pf_gemm_q4_k_dp4a"), {wb, q8_buf, y, pf_meta});
    } else if (ti.type == GGML_Q5_K) {
      ensure_q8();
      c << "config.def @pfd.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), "pf_gemm_q5_k_dp4a"), {wb, q8_buf, y, pf_meta});
    } else if (ti.type == GGML_Q6_K) {
      ensure_q8();
      c << "config.def @pfd.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), "pf_gemm_q6_k_dp4a"), {wb, q8_buf, y, pf_meta});
    } else if (ti.type == GGML_IQ4_XS) {
      ensure_q8();
      c << "config.def @pfd.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), "pf_gemm_iq4_xs_dp4a"), {wb, b_iq4xs_pair, q8_buf, y, pf_meta});
    } else if (ti.type == GGML_IQ3_XXS || ti.type == GGML_IQ3_S || ti.type == GGML_IQ2_S) {
      ensure_q8();
      const char* sym = (ti.type == GGML_IQ3_XXS) ? "pf_gemm_iq3_xxs_dp4a"
                      : (ti.type == GGML_IQ3_S)   ? "pf_gemm_iq3_s_dp4a"
                                                  : "pf_gemm_iq2_s_dp4a";
      c << "config.def @pfd.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), sym), {wb, iq_grid_buf(ti.type), q8_buf, y, pf_meta});
    } else if (ti.type == GGML_Q2_K || ti.type == GGML_IQ2_XXS || ti.type == GGML_IQ2_XS) {
      ensure_q8();
      std::ostringstream dq2;
      dq2 << "config.def @dq2.rows = " << rows << " : index\n"
          << "config.def @dq2.bpr = " << (cols / 256) << " : index\n"
          << "config.def @dq2.max_m = " << pf_max_m << " : index\n"
          << "config.def @dq2.wg = 256 : index\n";
      if (ti.type == GGML_Q2_K) {
        push(list, get_kernel("dense_gemvs_q2.loom", dq2.str(), "pf_gemm_q2_k_dp4a"), {wb, q8_buf, y, pf_meta});
      } else {
        const char* sym = (ti.type == GGML_IQ2_XXS) ? "pf_gemm_iq2_xxs_dp4a" : "pf_gemm_iq2_xs_dp4a";
        push(list, get_kernel("dense_gemvs_q2.loom", dq2.str(), sym), {wb, iq_grid_buf(ti.type), q8_buf, y, pf_meta});
      }
    } else {
      std::fprintf(stderr, "FATAL [PF] unsupported dense type %s (id=%u) for %s\n",
                   ggml_type_name(ti.type), ti.type, tname.c_str());
      std::exit(1);
    }
  }

  std::string base_wm_cfg() const {
    std::ostringstream os;
    os << "config.def @wm.max_m = " << pf_max_m << " : index\n";
    return os.str();
  }

  std::string base_mf8_cfg() const {
    std::ostringstream os;
    os << "config.def @mf8.n_exp = 256 : index\n"
       << "config.def @mf8.gu_rows = 512 : index\n"
       << "config.def @mf8.gu_bpr = 8 : index\n"
       << "config.def @mf8.dn_rows = 2048 : index\n"
       << "config.def @mf8.dn_bpr = 2 : index\n"
       << "config.def @mf8.max_m = " << pf_max_m << " : index\n"
       << "config.def @mf8.topk = 8 : index\n"
       << "config.def @mf8.wg = 256 : index\n";
    return os.str();
  }

  void push_pf_moe_gu(std::vector<DispatchItem>& list, uint32_t gu_type,
                      hrx_hal_buffer_t* wg, hrx_hal_buffer_t* wu) {
    if (use_pf_wmma) {
      std::string wc = base_wm_cfg();
      std::string sym = "wm_moe_gu_swiglu_" + iq_suffix(gu_type);
      auto* k = get_kernel("prefill_wmma_moe_gfx12.loom", wc, sym);
      if (gu_type == GGML_Q4_K || gu_type == GGML_Q5_K) {
        push(list, k, {wg, wu, pf_exp_offsets, pf_exp_tok_idx, pf_mixed_f16, pf_inter_f16});
      } else if (gu_type == GGML_IQ4_XS) {
        push(list, k, {wg, wu, b_iq4xs_pair, pf_exp_offsets, pf_exp_tok_idx, pf_mixed_f16, pf_inter_f16});
      } else {
        push(list, k, {wg, wu, iq_grid_buf(gu_type), pf_exp_offsets, pf_exp_tok_idx, pf_mixed_f16, pf_inter_f16});
      }
      return;
    }
    std::string mc = base_pfm_cfg();
    std::string sym = "pf_moe_gu_swiglu_" + iq_suffix(gu_type);
    auto* k = get_kernel("prefill_moe_grouped.loom", mc, sym);
    if (gu_type == GGML_Q4_K || gu_type == GGML_Q5_K) {
      push(list, k, {wg, wu, pf_exp_offsets, pf_exp_tok_idx, pf_q8_mixed, pf_inter_f32});
    } else if (gu_type == GGML_IQ4_XS) {
      push(list, k, {wg, wu, b_iq4xs_pair, pf_exp_offsets, pf_exp_tok_idx, pf_q8_mixed, pf_inter_f32});
    } else {
      push(list, k, {wg, wu, iq_grid_buf(gu_type), pf_exp_offsets, pf_exp_tok_idx, pf_q8_mixed, pf_inter_f32});
    }
  }

  void push_pf_moe_down(std::vector<DispatchItem>& list, uint32_t dn_type, hrx_hal_buffer_t* wd) {
    if (use_pf_wmma) {
      std::string wc = base_wm_cfg();
      std::string sym = "wm_moe_down_" + iq_suffix(dn_type);
      auto* k = get_kernel("prefill_wmma_moe_gfx12.loom", wc, sym);
      if (dn_type == GGML_Q4_K || dn_type == GGML_Q5_K) {
        push(list, k, {wd, pf_exp_offsets, pf_inter_f16, pf_down_pair_out});
      } else if (dn_type == GGML_IQ4_XS) {
        push(list, k, {wd, b_iq4xs_pair, pf_exp_offsets, pf_inter_f16, pf_down_pair_out});
      } else {
        push(list, k, {wd, iq_grid_buf(dn_type), pf_exp_offsets, pf_inter_f16, pf_down_pair_out});
      }
      return;
    }
    std::string mc = base_pfm_cfg();
    std::string sym = "pf_moe_down_" + iq_suffix(dn_type);
    auto* k = get_kernel("prefill_moe_grouped.loom", mc, sym);
    if (dn_type == GGML_Q4_K || dn_type == GGML_Q5_K) {
      push(list, k, {wd, pf_exp_offsets, pf_inter_q8, pf_down_pair_out});
    } else if (dn_type == GGML_IQ4_XS) {
      push(list, k, {wd, b_iq4xs_pair, pf_exp_offsets, pf_inter_q8, pf_down_pair_out});
    } else {
      push(list, k, {wd, iq_grid_buf(dn_type), pf_exp_offsets, pf_inter_q8, pf_down_pair_out});
    }
  }

  hrx_hal_cmdbuf_t* compile_pf_minbar(std::vector<DispatchItem>& items,
                                      std::vector<hrx_hal_dispatch_desc_t>& descs,
                                      const char* label, double& rec_us) {
    descs.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      descs[i] = {items[i].kernel, items[i].bufs.data(), items[i].bufs.size(), 0, 0, 0, 0};
    }
    auto is_ro = [&](hrx_hal_buffer_t* b) -> bool {
      if (b == b_iq3s_grid || b == b_iq2s_grid || b == b_iq2xs_grid || b == b_iq2xxs_grid ||
          b == b_iq3xxs_grid || b == b_iq1s_grid || b == b_iq4nl_lut || b == b_iq4xs_pair ||
          b == b_cos_sin || b == b_pos || b == pf_meta || b == pf_ple_emb || b == pf_emb ||
          b == b_amax_meta_gu || b == b_amax_meta_dn) return true;
      for (const auto& kv : weights) if (kv.second == b) return true;
      for (int l = 0; l < 40; ++l) {
        if (b == b_hyb_gate_v[l] || b == b_hyb_up_v[l] || b == b_hyb_down_v[l] || b == b_hyb_slot_map[l] ||
            b == b_exp_amax_g[l] || b == b_exp_amax_u[l] || b == b_exp_amax_d[l]) return true;
      }
      return false;
    };
    auto get_ws = [&](const DispatchItem& it) -> std::vector<hrx_hal_buffer_t*> {
      const std::string& sym = kernel_sym[it.kernel];
      if (sym == "pq_broadcast_emb_to_hc" || sym == "pq_extract_last_R") return {it.bufs[1]};
      if (sym == "pq_hc_rmsnorm_q8_1" || sym == "pq_hc_mix_q8_1") return {it.bufs[2], it.bufs[3]};
      if (sym == "pq_hc_rmsnorm_f32") return {it.bufs[2]};
      if (sym == "pq_fused_hc_write_rmsnorm_q8_1") return {it.bufs[0], it.bufs[4], it.bufs[5]};
      if (sym == "pq_hc_down_silu_split") return {it.bufs[1], it.bufs[2], it.bufs[3]};
      if (sym == "pq_hc_write") return {it.bufs[0]};
      if (sym == "pq_ple_gate_bcast") return {it.bufs[5]};
      if (sym == "pq_ple_conv_add_bf16" || sym == "pq_ple_conv_add_f16") return {it.bufs[0], it.bufs[4]};
      if (sym == "pq_gdn_conv_silu") return {it.bufs[3]};
      if (sym == "pq_gdn_conv_state_save") return {it.bufs[1]};
      if (sym == "pq_gdn_qk_l2norm") return {it.bufs[0]};
      if (sym == "pq_gdn_chunk_scan" || sym == "wmma_gdn_chunk_scan_gfx12") return {it.bufs[0], it.bufs[5]};
      if (sym == "pq_gdn_out_norm_gate_q8_1") return {it.bufs[2], it.bufs[3]};
      if (sym.rfind("pq_qsa_prep_rope_kv", 0) == 0) return {it.bufs[6], it.bufs[7], it.bufs[8]};
      if (sym.rfind("pq_qsa_prefill_causal_q8_1", 0) == 0) return {it.bufs[4], it.bufs[5]};
      if (sym == "pq_router_topk8_shexp") return {it.bufs[3], it.bufs[4], it.bufs[5]};
      if (sym == "pq_moe_group_tokens") return {it.bufs[2], it.bufs[3], it.bufs[4], it.bufs[5]};
      if (sym == "pq_moe_group_hist") return {it.bufs[1]};
      if (sym == "pq_moe_group_scan_scatter") return {it.bufs[3], it.bufs[4], it.bufs[5], it.bufs[6]};
      if (sym == "pq_shared_swiglu_q8_1") return {it.bufs[1], it.bufs[2]};
      if (sym == "pq_fused_hc_up_mix_q8_1_batch") return {it.bufs[3], it.bufs[4]};
      if (sym == "pq_shared_down_q8_f32_direct_batch") return {it.bufs[2]};
      if (sym == "pq_f32_to_f16_batch" || sym == "wmma_f32_to_f16_batch") return {it.bufs[1]};
      if (sym == "pq_gdn_out_norm_gate_f16") return {it.bufs[2], it.bufs[3]};
      if (sym.rfind("pq_qsa_prefill_causal_f16", 0) == 0 || sym.rfind("wmma_fa2_qsa_causal_f16", 0) == 0) return {it.bufs[4]};
      if (sym == "pq_hc_rmsnorm_f16") return {it.bufs[2], it.bufs[3]};
      if (sym == "pq_fused_hc_write_rmsnorm_f16") return {it.bufs[0], it.bufs[4], it.bufs[5]};
      if (sym == "pq_hc_down_silu_split_f16") return {it.bufs[1], it.bufs[2]};
      if (sym == "pq_hc_mix_f16") return {it.bufs[2], it.bufs[3]};
      if (sym == "pq_shared_swiglu_f16") return {it.bufs[2]};
      if (sym == "mf8_x_f16_to_f8_kpos" || sym == "mf8_inter_f16_to_f8_kpos") {
        return {it.bufs[1], it.bufs[2]};
      }
      if ((sym.rfind("mf8_moe_gu_swiglu_", 0) == 0 || sym.rfind("mf8_moe_down_", 0) == 0) &&
          it.bufs.size() >= 2) {
        return {it.bufs[it.bufs.size() - 2]};
      }
      if (sym.rfind("wm_moe_gu_swiglu_", 0) == 0 || sym.rfind("pf_moe_gu_swiglu_", 0) == 0 ||
          sym.rfind("wm_moe_down_", 0) == 0 || sym.rfind("pf_moe_down_", 0) == 0) {
        return {it.bufs.back()};
      }
      if (sym == "pq_mtp_eh_norm_per_hc") return {it.bufs[5], it.bufs[6]};
      if (sym == "pq_mtp_eh_proj_per_hc_q4_k") return {it.bufs[3]};
      if (sym.rfind("pq_qsa_kv_only_rope_write", 0) == 0) return {it.bufs[4], it.bufs[5]};
      if (sym == "pq_moe_reduce_add_shared") return {it.bufs[5]};
      if (sym == "pq_moe_add_shared") return {it.bufs[0]};
      if (sym == "pf_quantize_f32_to_q8_1_batch") return {it.bufs[1]};
      if (sym == "pf_quantize_inter_q8_1") return {it.bufs[2]};
      if ((sym.rfind("pf_gemm_", 0) == 0 || sym.rfind("wmma_gemm_", 0) == 0) && it.bufs.size() >= 2) {
        return {it.bufs[it.bufs.size() - 2]};
      }
      // Head helper T=1 kernels
      if (sym == "hc_rmsnorm_q8_1_f32" || sym == "fused_hc_mix_q8_1_f32") return {it.bufs[2], it.bufs[3]};
      if (sym == "argmax_stage1_f32") return {it.bufs[1], it.bufs[2]};
      if (!it.bufs.empty()) return {it.bufs.back()};
      return {};
    };
    std::vector<hrx_hal_buffer_t*> dirty, read_since_bar;
    size_t n_bar = 0;
    for (size_t i = 0; i < items.size(); ++i) {
      bool hz = false;
      auto ws = get_ws(items[i]);
      for (auto* b : items[i].bufs) {
        if (is_ro(b)) continue;
        if (std::find(dirty.begin(), dirty.end(), b) != dirty.end()) { hz = true; break; }
      }
      if (!hz) {
        for (auto* w : ws) {
          if (is_ro(w)) continue;
          if (std::find(read_since_bar.begin(), read_since_bar.end(), w) != read_since_bar.end()) { hz = true; break; }
        }
      }
      if (hz && i > 0) { descs[i - 1].barrier_after = 1; n_bar++; dirty.clear(); read_since_bar.clear(); }
      for (auto* b : items[i].bufs) { if (!is_ro(b)) read_since_bar.push_back(b); }
      for (auto* w : ws) dirty.push_back(w);
    }
    int bmode = 2;
    if (const char* eb = std::getenv("STRATA_HRX_BARRIER_MODE")) bmode = std::atoi(eb);
    hrx_hal_cmdbuf_t* cb = nullptr;
    char err[512] = {};
    if (hrx_hal_cmdbuf_create(rt, descs.data(), descs.size(), bmode, &cb, &rec_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [PF] cmdbuf %s: %s\n", label, err);
      std::exit(1);
    }
    std::printf("[GRAPH %s] %zu dispatches (%zu barriers, M=%d) | Record: %.2f ms\n",
                label, descs.size(), n_bar, pf_max_m, rec_us / 1000.0);
    return cb;
  }

  uint64_t calc_qwen4_pf_workspace_bytes_per_tok(bool wmma, bool with_mtp) const {
    // Per-token workspace sizing matching ensure_qwen4_prefill_init() (MP = M * 8)
    uint64_t b = 0;
    b += 8192 * 4;      // pf_R
    b += 8192 * 4;      // pf_xn
    b += 256 * 36;      // pf_q8_xn
    b += 260 * 4;       // pf_hc_v
    b += 256 * 4;       // pf_hc_lo
    b += 8 * 36;        // pf_q8_hclo
    b += 4 * 4;         // pf_hc_inj
    b += 8192 * 4;      // pf_hc_up
    b += 2048 * 4;      // pf_mixed
    b += 64 * 36;       // pf_q8_mixed
    b += 2048 * 4;      // pf_block_out
    b += 2048 * 4;      // pf_ple_emb
    b += 8192 * 4;      // pf_ple_key
    b += 2048 * 4;      // pf_ple_val
    b += 8192 * 4;      // pf_ple_gated
    b += 8192 * 4;      // pf_ple_norm
    b += 12288 * 4;     // pf_qkv_gate
    b += 8192 * 4;      // pf_qkv_conv
    b += 64 * 4;        // pf_ba
    b += 4096 * 4;      // pf_gdn_y
    b += 128 * 36;      // pf_q8_4096
    b += 8192 * 4;      // pf_q_full
    b += 512 * 4;       // pf_k_raw
    b += 512 * 4;       // pf_v_raw
    b += 4096 * 4;      // pf_q_rot
    b += 4096 * 4;      // pf_qsa_y
    b += 256 * 4;       // pf_router_logits
    b += 8 * 4;         // pf_topk_ids
    b += 8 * 4;         // pf_topk_w
    b += 4;             // pf_shexp_gate
    b += 8 * 4;         // pf_exp_tok_idx
    b += 8 * 4;         // pf_exp_tok_w
    b += 8 * 4;         // pf_tok_pair_pos
    if (!wmma) {
      b += 8 * 512 * 4; // pf_inter_f32
      b += 8 * 16 * 36; // pf_inter_q8
    }
    b += 8 * 2048 * 4;  // pf_down_pair_out
    b += 512 * 4;       // pf_sh_g
    b += 512 * 4;       // pf_sh_u
    b += 16 * 36;       // pf_sh_q8
    b += 2048 * 4;      // pf_sh_out
    if (wmma) {
      b += 2048 * 2;    // pf_mixed_f16
      b += 4096 * 2;    // pf_4096_f16
      b += 8192 * 2;    // pf_xn_f16
      b += 256 * 2;     // pf_hclo_f16
      b += 512 * 2;     // pf_sh_f16
      b += 8 * 512 * 2; // pf_inter_f16
      const char* em = std::getenv("STRATA_HRX_PF_MOE_FP8");
      if (!em || !*em || std::atoi(em) != 0) {
        b += 2048 + 4;      // pf_mixed_f8, pf_mixed_f8_scale
        b += 8 * (512 + 4); // pf_inter_f8, pf_inter_f8_scale
      }
    }
    if (with_mtp) {
      b += 2048 * 4;    // pf_emb
      b += 8192 * 4;    // pf_R_mtp
      b += 64 * 36;     // pf_mtp_e_q8
      b += 4 * 64 * 36; // pf_mtp_h_q8
    }
    // Amortize fixed buffers (pf_exp_offsets, pf_moe_part_cnt, pf_meta) at minimum batch M=16.
    b += (257 * 4 + 16 * 256 * 4 + 4 * 4 + 15) / 16;
    return b;
  }

  void ensure_qwen4_prefill_init() {
    if (pf_initialized) return;
    pf_max_m = std::max(1, std::min(prefill_chunk, 2048));
    size_t M = (size_t)pf_max_m;
    size_t MP = M * 8;
    pf_R = alloc_buf(M * 8192 * 4, false);
    pf_xn = alloc_buf(M * 8192 * 4, false);
    pf_q8_xn = alloc_buf(M * 256 * 36, false);
    pf_hc_v = alloc_buf(M * 260 * 4, false);
    pf_hc_lo = alloc_buf(M * 256 * 4, false);
    pf_q8_hclo = alloc_buf(M * 8 * 36, false);
    pf_hc_inj = alloc_buf(M * 4 * 4, false);
    pf_hc_up = alloc_buf(M * 8192 * 4, false);
    pf_mixed = alloc_buf(M * 2048 * 4, false);
    pf_q8_mixed = alloc_buf(M * 64 * 36, false);
    pf_block_out = alloc_buf(M * 2048 * 4, false);
    pf_ple_emb = alloc_buf(M * 2048 * 4, false);
    pf_ple_key = alloc_buf(M * 8192 * 4, false);
    pf_ple_val = alloc_buf(M * 2048 * 4, false);
    pf_ple_gated = alloc_buf(M * 8192 * 4, false);
    pf_ple_norm = alloc_buf(M * 8192 * 4, false);
    pf_qkv_gate = alloc_buf(M * 12288 * 4, false);
    pf_qkv_conv = alloc_buf(M * 8192 * 4, false);
    pf_ba = alloc_buf(M * 64 * 4, false);
    pf_gdn_y = alloc_buf(M * 4096 * 4, false);
    pf_q8_4096 = alloc_buf(M * 128 * 36, false);
    pf_q_full = alloc_buf(M * 8192 * 4, false);
    pf_k_raw = alloc_buf(M * 512 * 4, false);
    pf_v_raw = alloc_buf(M * 512 * 4, false);
    pf_q_rot = alloc_buf(M * 4096 * 4, false);
    pf_qsa_y = alloc_buf(M * 4096 * 4, false);
    pf_router_logits = alloc_buf(M * 256 * 4, false);
    pf_topk_ids = alloc_buf(M * 8 * 4, false);
    pf_topk_w = alloc_buf(M * 8 * 4, false);
    pf_shexp_gate = alloc_buf(M * 4, false);
    pf_exp_offsets = alloc_buf(257 * 4, false);
    pf_moe_part_cnt = alloc_buf(16 * 256 * 4, false);
    pf_exp_tok_idx = alloc_buf(MP * 4, false);
    pf_exp_tok_w = alloc_buf(MP * 4, false);
    pf_tok_pair_pos = alloc_buf(MP * 4, false);
    if (!use_pf_wmma) {
      pf_inter_f32 = alloc_buf(MP * 512 * 4, false);
      pf_inter_q8 = alloc_buf(MP * 16 * 36, false);
    }
    pf_down_pair_out = alloc_buf(MP * 2048 * 4, false);
    pf_sh_g = alloc_buf(M * 512 * 4, false);
    pf_sh_u = alloc_buf(M * 512 * 4, false);
    pf_sh_q8 = alloc_buf(M * 16 * 36, false);
    pf_sh_out = alloc_buf(M * 2048 * 4, false);
    if (use_pf_wmma) {
      pf_mixed_f16 = alloc_buf(M * 2048 * 2, false);
      pf_4096_f16 = alloc_buf(M * 4096 * 2, false);
      pf_xn_f16 = alloc_buf(M * 8192 * 2, false);
      pf_hclo_f16 = alloc_buf(M * 256 * 2, false);
      pf_sh_f16 = alloc_buf(M * 512 * 2, false);
      pf_inter_f16 = alloc_buf(MP * 512 * 2, false);
    }
    const char* ef8 = std::getenv("STRATA_HRX_PF_MOE_FP8");
    pf_moe_fp8 = use_pf_wmma && (hrx_hal_runtime_is_gfx12(rt) != 0) && (!ef8 || !*ef8 || std::atoi(ef8) != 0);
    if (pf_moe_fp8) {
      pf_mixed_f8 = alloc_buf(M * 2048, false);
      pf_mixed_f8_scale = alloc_buf(M * 4, false);
      pf_inter_f8 = alloc_buf(MP * 512, false);
      pf_inter_f8_scale = alloc_buf(MP * 4, false);
      int32_t amax_gu[4] = {512, 8, 0, 0};
      int32_t amax_dn[4] = {2048, 2, 0, 0};
      b_amax_meta_gu = upload_new(amax_gu, sizeof(amax_gu));
      b_amax_meta_dn = upload_new(amax_dn, sizeof(amax_dn));

      std::string mf8_cfg = base_mf8_cfg();
      std::vector<DispatchItem> amax_items;
      std::vector<hrx_hal_dispatch_desc_t> amax_descs;
      auto try_push_amax = [&](const std::string& tname, hrx_hal_buffer_t*& dst,
                               hrx_hal_buffer_t* meta_buf) -> bool {
        auto wm_it = wmeta.find(tname);
        auto w_it = weights.find(tname);
        if (wm_it == wmeta.end() || w_it == weights.end() || !w_it->second) return false;
        uint32_t ty = wm_it->second.type;
        if (!is_mf8_iq_type(ty)) return false;
        dst = alloc_buf(256 * sizeof(float), false);
        auto* k = get_kernel("prefill_moe_fp8_iq_gfx12.loom", mf8_cfg,
                             "mf8_compute_exp_amax_" + iq_suffix(ty));
        push(amax_items, k, {w_it->second, iq_grid_buf(ty), dst, meta_buf});
        return true;
      };
      int n_amax_g = 0, n_amax_u = 0, n_amax_d = 0;
      for (int l = 0; l < 40; ++l) {
        const bool hybrid_active = (b_hyb_gate_v[l] != nullptr) ||
                                   (b_hyb_up_v[l] != nullptr) ||
                                   (b_hyb_down_v[l] != nullptr);
        if (hybrid_active || moe_loc[l] == MOE_STAGING) continue;
        std::string pfx = "blk." + std::to_string(l) + ".";
        if (try_push_amax(pfx + "ffn_gate_exps.weight", b_exp_amax_g[l], b_amax_meta_gu)) n_amax_g++;
        if (try_push_amax(pfx + "ffn_up_exps.weight", b_exp_amax_u[l], b_amax_meta_gu)) n_amax_u++;
        if (try_push_amax(pfx + "ffn_down_exps.weight", b_exp_amax_d[l], b_amax_meta_dn)) n_amax_d++;
      }
      if (!amax_items.empty()) {
        amax_descs.resize(amax_items.size());
        for (size_t i = 0; i < amax_items.size(); ++i) {
          amax_descs[i] = {amax_items[i].kernel, amax_items[i].bufs.data(),
                           amax_items[i].bufs.size(), 0, 0, 0, 0};
        }
        char aerr[512] = {};
        hrx_hal_cmdbuf_t* amax_cb = nullptr;
        double amax_rec_us = 0.0, amax_exec_us = 0.0;
        if (hrx_hal_cmdbuf_create(rt, amax_descs.data(), amax_descs.size(), 1,
                                  &amax_cb, &amax_rec_us, aerr, sizeof(aerr)) != 0) {
          std::fprintf(stderr, "FATAL [PF-MOE-FP8] amax cmdbuf create: %s\n", aerr);
          std::exit(1);
        }
        if (hrx_hal_cmdbuf_execute(rt, amax_cb, &amax_exec_us, aerr, sizeof(aerr)) != 0) {
          hrx_hal_cmdbuf_destroy(amax_cb);
          std::fprintf(stderr, "FATAL [PF-MOE-FP8] amax cmdbuf exec: %s\n", aerr);
          std::exit(1);
        }
        hrx_hal_cmdbuf_destroy(amax_cb);
        std::printf("[PF-MOE-FP8] computed exp_amax (g=%d, u=%d, d=%d) | rec=%.2f ms, exec=%.2f ms\n",
                    n_amax_g, n_amax_u, n_amax_d, amax_rec_us / 1000.0, amax_exec_us / 1000.0);
      } else {
        std::printf("[PF-MOE-FP8] enabled, no eligible IQ2/IQ3 MoE tensors found; falling back to WMMA.\n");
      }
    }
    pf_emb = alloc_buf(M * 2048 * 4, false);
    if (load_mtp && use_mtp3) {
      pf_R_mtp = alloc_buf(M * 8192 * 4, false);
      pf_mtp_e_q8 = alloc_buf(M * 64 * 36, false);
      pf_mtp_h_q8 = alloc_buf(M * 4 * 64 * 36, false);
    }
    pf_meta = alloc_buf(4 * 4, true);

    std::string pq = base_pq_cfg();
    std::string pm = base_pfm_cfg();
    std::string pq_f2048 = pq + "config.def @pq.f16_cols = 2048 : index\n";
    auto* k_hc_norm_q8 = get_kernel("prefill_qwen4_ops.loom", pq, "pq_hc_rmsnorm_q8_1");
    auto* k_hc_norm_f32 = get_kernel("prefill_qwen4_ops.loom", pq, "pq_hc_rmsnorm_f32");
    auto* k_hc_norm_f16 = use_pf_wmma ? get_kernel("prefill_qwen4_ops.loom", pq, "pq_hc_rmsnorm_f16") : nullptr;
    auto* k_hc_wr_norm = get_kernel("prefill_qwen4_ops.loom", pq, "pq_fused_hc_write_rmsnorm_q8_1");
    auto* k_hc_wr_norm_f16 = use_pf_wmma ? get_kernel("prefill_qwen4_ops.loom", pq, "pq_fused_hc_write_rmsnorm_f16") : nullptr;
    auto* k_hc_down_sp = get_kernel("prefill_qwen4_ops.loom", pq, "pq_hc_down_silu_split");
    auto* k_hc_down_sp_f16 = use_pf_wmma ? get_kernel("prefill_qwen4_ops.loom", pq, "pq_hc_down_silu_split_f16") : nullptr;
    auto* k_hc_mix_q8 = get_kernel("prefill_qwen4_ops.loom", pq, "pq_hc_mix_q8_1");
    auto* k_hc_mix_f16 = use_pf_wmma ? get_kernel("prefill_qwen4_ops.loom", pq, "pq_hc_mix_f16") : nullptr;
    auto* k_hc_up_mix = get_kernel("prefill_qwen4_ops.loom", pq, "pq_fused_hc_up_mix_q8_1_batch");
    auto* k_sh_dn_dir = get_kernel("prefill_qwen4_ops.loom", pq, "pq_shared_down_q8_f32_direct_batch");
    auto* k_hc_write = get_kernel("prefill_qwen4_ops.loom", pq, "pq_hc_write");
    auto* k_gdn_conv = get_kernel("prefill_qwen4_ops.loom", pq, "pq_gdn_conv_silu");
    auto* k_gdn_conv_save = get_kernel("prefill_qwen4_ops.loom", pq, "pq_gdn_conv_state_save");
    auto* k_gdn_l2 = get_kernel("prefill_qwen4_ops.loom", pq, "pq_gdn_qk_l2norm");
    auto* k_gdn_scan = get_kernel("prefill_qwen4_ops.loom", pq, "pq_gdn_chunk_scan");
    if (use_pf_wmma && hrx_hal_runtime_is_gfx12(rt) != 0 &&
        std::getenv("STRATA_HRX_WMMA_GDN") && std::string(std::getenv("STRATA_HRX_WMMA_GDN")) == "1") {
      std::ostringstream wgdn;
      wgdn << "config.def @wgdn.hk = 16 : index\n"
           << "config.def @wgdn.hv = 32 : index\n"
           << "config.def @wgdn.s = 128 : index\n"
           << "config.def @wgdn.m = " << pf_max_m << " : index\n";
      k_gdn_scan = get_kernel("prefill_wmma_attn_gfx12.loom", wgdn.str(), "wmma_gdn_chunk_scan_gfx12");
    }
    auto* k_gdn_on_q8 = get_kernel("prefill_qwen4_ops.loom", pq, "pq_gdn_out_norm_gate_q8_1");
    auto* k_gdn_on_f16 = use_pf_wmma ? get_kernel("prefill_qwen4_ops.loom", pq, "pq_gdn_out_norm_gate_f16") : nullptr;
    auto* k_qsa_prep = get_kernel(qsa_kv_mod("prefill_qwen4_ops.loom"), pq, std::string("pq_qsa_prep_rope_kv") + qsa_kv_suf());
    auto* k_qsa_attn = get_kernel(qsa_kv_mod("prefill_qwen4_ops.loom"), pq, std::string("pq_qsa_prefill_causal_q8_1") + qsa_kv_suf());
    hrx_hal_kernel_t* k_qsa_attn_f16 = nullptr;
    if (use_pf_wmma) {
      if (hrx_hal_runtime_is_gfx12(rt) != 0 &&
          (kv_type == strata::dt::KV_F32 || kv_type == strata::dt::KV_F16 || kv_type == strata::dt::KV_Q8_0 ||
           (kv_type == strata::dt::KV_Q4ROT && (!std::getenv("STRATA_HRX_QSA_WMMA_Q4ROT") || std::string(std::getenv("STRATA_HRX_QSA_WMMA_Q4ROT")) != "0")))) {
        std::ostringstream wa_qsa;
        wa_qsa << "config.def @wa.n_head = 16 : index\n"
               << "config.def @wa.n_kv = 2 : index\n"
               << "config.def @wa.head_dim = 256 : index\n"
               << "config.def @wa.max_seq = " << max_seq << " : index\n"
               << "config.def @wa.max_m = " << pf_max_m << " : index\n";
        const char* qsa_mod = (kv_type == strata::dt::KV_Q4ROT) ? "prefill_wmma_qsa_hd256_q4rot_gfx12.loom"
                                                                : "prefill_wmma_attn_gfx12.loom";
        const char* qsa_sym = (kv_type == strata::dt::KV_Q4ROT) ? "wmma_fa2_qsa_causal_f16_q4rot"
                            : (kv_type == strata::dt::KV_F16)   ? "wmma_fa2_qsa_causal_f16_f16kv"
                            : (kv_type == strata::dt::KV_Q8_0)  ? "wmma_fa2_qsa_causal_f16_q8kv"
                                                                : "wmma_fa2_qsa_causal_f16";
        k_qsa_attn_f16 = get_kernel(qsa_mod, wa_qsa.str(), qsa_sym);
      } else {
        k_qsa_attn_f16 = get_kernel(qsa_kv_mod("prefill_qwen4_ops.loom"), pq, std::string("pq_qsa_prefill_causal_f16") + qsa_kv_suf());
      }
    }
    auto* k_f2h_2048 = use_pf_wmma ? get_kernel("prefill_qwen4_ops.loom", pq_f2048, "pq_f32_to_f16_batch") : nullptr;
    auto* k_router = get_kernel("prefill_qwen4_ops.loom", pq, "pq_router_topk8_shexp");
    auto* k_group_hist = get_kernel("prefill_qwen4_ops.loom", pq, "pq_moe_group_hist");
    auto* k_group_scan = get_kernel("prefill_qwen4_ops.loom", pq, "pq_moe_group_scan_scatter");
    auto* k_q_inter = use_pf_wmma ? nullptr : get_kernel("prefill_moe_grouped.loom", pm, "pf_quantize_inter_q8_1");
    auto* k_sh_act = get_kernel("prefill_qwen4_ops.loom", pq, "pq_shared_swiglu_q8_1");
    auto* k_sh_act_f16 = use_pf_wmma ? get_kernel("prefill_qwen4_ops.loom", pq, "pq_shared_swiglu_f16") : nullptr;
    auto* k_reduce_sh = get_kernel("prefill_qwen4_ops.loom", pq, "pq_moe_reduce_add_shared");
    std::string mf8_cfg = pf_moe_fp8 ? base_mf8_cfg() : "";
    hrx_hal_kernel_t* k_mf8_x_q = nullptr;
    hrx_hal_kernel_t* k_mf8_inter_q = nullptr;

    pf_items.clear();
    push(pf_items, get_kernel("prefill_qwen4_ops.loom", pq, "pq_broadcast_emb_to_hc"), {pf_emb, pf_R, pf_meta});
    for (int l = 0; l < 40; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      if (l == 1) {
        push(pf_items, k_hc_write, {pf_R, pf_block_out, pf_hc_inj, pf_meta});
        if (use_pf_wmma) push(pf_items, k_f2h_2048, {pf_ple_emb, pf_mixed_f16, pf_meta});
        emit_pf_q4_gemm(pf_items, pfx + "ple_key.weight", pf_ple_emb, pf_ple_key, pf_q8_mixed, false, pf_mixed_f16, use_pf_wmma);
        emit_pf_q4_gemm(pf_items, pfx + "ple_value.weight", pf_ple_emb, pf_ple_val, pf_q8_mixed, true, pf_mixed_f16, use_pf_wmma);
        push(pf_items, get_kernel("prefill_qwen4_ops.loom", pq, "pq_ple_gate_bcast"),
             {pf_R, pf_ple_key, pf_ple_val, weights.at(pfx + "ple_norm_key.weight"),
              weights.at(pfx + "ple_norm_query.weight"), pf_ple_gated, pf_meta});
        push(pf_items, k_hc_norm_f32, {pf_ple_gated, weights.at(pfx + "ple_norm_conv.weight"), pf_ple_norm, pf_meta});
        const char* conv_sym = (wmeta.at(pfx + "ple_conv1d.weight").type == GGML_F16)
                                   ? "pq_ple_conv_add_f16" : "pq_ple_conv_add_bf16";
        push(pf_items, get_kernel("prefill_qwen4_ops.loom", pq, conv_sym),
             {pf_R, pf_ple_gated, pf_ple_norm, weights.at(pfx + "ple_conv1d.weight"), b_ple_hist, pf_meta});
        if (use_pf_wmma) {
          push(pf_items, k_hc_norm_f16, {pf_R, weights.at(pfx + "hc_attn_norm.weight"), pf_xn, pf_xn_f16, pf_meta});
        } else {
          push(pf_items, k_hc_norm_q8, {pf_R, weights.at(pfx + "hc_attn_norm.weight"), pf_xn, pf_q8_xn, pf_meta});
        }
      } else if (l == 0) {
        if (use_pf_wmma) {
          push(pf_items, k_hc_norm_f16, {pf_R, weights.at(pfx + "hc_attn_norm.weight"), pf_xn, pf_xn_f16, pf_meta});
        } else {
          push(pf_items, k_hc_norm_q8, {pf_R, weights.at(pfx + "hc_attn_norm.weight"), pf_xn, pf_q8_xn, pf_meta});
        }
      } else {
        if (use_pf_wmma) {
          push(pf_items, k_hc_wr_norm_f16, {pf_R, pf_block_out, pf_hc_inj, weights.at(pfx + "hc_attn_norm.weight"), pf_xn, pf_xn_f16, pf_meta});
        } else {
          push(pf_items, k_hc_wr_norm, {pf_R, pf_block_out, pf_hc_inj, weights.at(pfx + "hc_attn_norm.weight"), pf_xn, pf_q8_xn, pf_meta});
        }
      }
      // HC Read (Attn/GDN) — WMMA direct F16 fusion eliminates redundant Q8_1, f2h, and F32 hc_up decode!
      bool attn_dn_w = use_pf_wmma && is_wmma_q4_type(wmeta.at(pfx + "hc_attn_down_inject.weight").type);
      emit_pf_q4_gemm(pf_items, pfx + "hc_attn_down_inject.weight", pf_xn, pf_hc_v, pf_q8_xn, !use_pf_wmma, pf_xn_f16, attn_dn_w);
      bool attn_up_w = use_pf_wmma && is_wmma_q4_type(wmeta.at(pfx + "hc_attn_up.weight").type);
      if (attn_up_w) {
        push(pf_items, k_hc_down_sp_f16, {pf_hc_v, pf_hclo_f16, pf_hc_inj, pf_meta});
        emit_pf_q4_gemm(pf_items, pfx + "hc_attn_up.weight", pf_hc_lo, pf_hc_up, pf_q8_hclo, false, pf_hclo_f16, true);
        push(pf_items, k_hc_mix_f16, {pf_xn, pf_hc_up, pf_mixed, pf_mixed_f16, pf_meta});
      } else {
        push(pf_items, k_hc_down_sp, {pf_hc_v, pf_hc_lo, pf_q8_hclo, pf_hc_inj, pf_meta});
        if (wmeta.at(pfx + "hc_attn_up.weight").type == GGML_Q8_0) {
          push(pf_items, k_hc_up_mix, {weights.at(pfx + "hc_attn_up.weight"), pf_hc_lo, pf_xn, pf_mixed, pf_q8_mixed, pf_meta});
        } else {
          emit_pf_q4_gemm(pf_items, pfx + "hc_attn_up.weight", pf_hc_lo, pf_hc_up, pf_q8_hclo, true);
          push(pf_items, k_hc_mix_q8, {pf_xn, pf_hc_up, pf_mixed, pf_q8_mixed, pf_meta});
        }
        if (use_pf_wmma) push(pf_items, k_f2h_2048, {pf_mixed, pf_mixed_f16, pf_meta});
      }
      // Mixer
      if (l % 4 == 3) {
        emit_pf_q4_gemm(pf_items, pfx + "attn_q.weight", pf_mixed, pf_q_full, pf_q8_mixed, true, pf_mixed_f16, use_pf_wmma);
        emit_pf_q4_gemm(pf_items, pfx + "attn_k.weight", pf_mixed, pf_k_raw, pf_q8_mixed, true, pf_mixed_f16, use_pf_wmma);
        emit_pf_q4_gemm(pf_items, pfx + "attn_v.weight", pf_mixed, pf_v_raw, pf_q8_mixed, true, pf_mixed_f16, use_pf_wmma);
        push(pf_items, k_qsa_prep, {pf_q_full, pf_k_raw, pf_v_raw,
                                    weights.at(pfx + "attn_q_norm.weight"),
                                    weights.at(pfx + "attn_k_norm.weight"),
                                    b_cos_sin, pf_q_rot, b_qsa_kcache[l], b_qsa_vcache[l], pf_meta});
        bool out_w = use_pf_wmma && is_wmma_q4_type(wmeta.at(pfx + "attn_output.weight").type);
        if (out_w) {
          push(pf_items, k_qsa_attn_f16, {pf_q_rot, pf_q_full, b_qsa_kcache[l], b_qsa_vcache[l], pf_4096_f16, pf_meta});
          emit_pf_q4_gemm(pf_items, pfx + "attn_output.weight", pf_qsa_y, pf_block_out, pf_q8_4096, true, pf_4096_f16, true);
        } else {
          push(pf_items, k_qsa_attn, {pf_q_rot, pf_q_full, b_qsa_kcache[l], b_qsa_vcache[l], pf_qsa_y, pf_q8_4096, pf_meta});
          emit_pf_q4_gemm(pf_items, pfx + "attn_output.weight", pf_qsa_y, pf_block_out, pf_q8_4096, true);
        }
      } else {
        emit_pf_q4_gemm(pf_items, pfx + "attn_qkv_gate.weight", pf_mixed, pf_qkv_gate, pf_q8_mixed, true, pf_mixed_f16, use_pf_wmma);
        emit_pf_q4_gemm(pf_items, pfx + "ssm_beta_alpha.weight", pf_mixed, pf_ba, pf_q8_mixed, true, pf_mixed_f16, use_pf_wmma);
        push(pf_items, k_gdn_conv, {pf_qkv_gate, b_gdn_conv_st[l], weights.at(pfx + "ssm_conv1d.weight"), pf_qkv_conv, pf_meta});
        push(pf_items, k_gdn_conv_save, {pf_qkv_gate, b_gdn_conv_st[l], pf_meta});
        push(pf_items, k_gdn_l2, {pf_qkv_conv, pf_meta});
        push(pf_items, k_gdn_scan, {b_gdn_state[l], pf_qkv_conv, pf_ba,
                                    weights.at(pfx + "ssm_dt.bias"), weights.at(pfx + "ssm_a"), pf_gdn_y, pf_meta});
        bool ssm_w = use_pf_wmma && is_wmma_q4_type(wmeta.at(pfx + "ssm_out.weight").type);
        if (ssm_w) {
          push(pf_items, k_gdn_on_f16, {pf_qkv_gate, weights.at(pfx + "ssm_norm.weight"), pf_gdn_y, pf_4096_f16, pf_meta});
          emit_pf_q4_gemm(pf_items, pfx + "ssm_out.weight", pf_gdn_y, pf_block_out, pf_q8_4096, true, pf_4096_f16, true);
        } else {
          push(pf_items, k_gdn_on_q8, {pf_qkv_gate, weights.at(pfx + "ssm_norm.weight"), pf_gdn_y, pf_q8_4096, pf_meta});
          emit_pf_q4_gemm(pf_items, pfx + "ssm_out.weight", pf_gdn_y, pf_block_out, pf_q8_4096, true);
        }
      }
      // Fused HC Write + FFN Norm + HC Read (FFN)
      if (use_pf_wmma) {
        push(pf_items, k_hc_wr_norm_f16, {pf_R, pf_block_out, pf_hc_inj, weights.at(pfx + "hc_ffn_norm.weight"), pf_xn, pf_xn_f16, pf_meta});
      } else {
        push(pf_items, k_hc_wr_norm, {pf_R, pf_block_out, pf_hc_inj, weights.at(pfx + "hc_ffn_norm.weight"), pf_xn, pf_q8_xn, pf_meta});
      }
      bool ffn_dn_w = use_pf_wmma && is_wmma_q4_type(wmeta.at(pfx + "hc_ffn_down_inject.weight").type);
      emit_pf_q4_gemm(pf_items, pfx + "hc_ffn_down_inject.weight", pf_xn, pf_hc_v, pf_q8_xn, !use_pf_wmma, pf_xn_f16, ffn_dn_w);
      bool ffn_up_w = use_pf_wmma && is_wmma_q4_type(wmeta.at(pfx + "hc_ffn_up.weight").type);
      if (ffn_up_w) {
        push(pf_items, k_hc_down_sp_f16, {pf_hc_v, pf_hclo_f16, pf_hc_inj, pf_meta});
        emit_pf_q4_gemm(pf_items, pfx + "hc_ffn_up.weight", pf_hc_lo, pf_hc_up, pf_q8_hclo, false, pf_hclo_f16, true);
        push(pf_items, k_hc_mix_f16, {pf_xn, pf_hc_up, pf_mixed, pf_mixed_f16, pf_meta});
      } else {
        push(pf_items, k_hc_down_sp, {pf_hc_v, pf_hc_lo, pf_q8_hclo, pf_hc_inj, pf_meta});
        if (wmeta.at(pfx + "hc_ffn_up.weight").type == GGML_Q8_0) {
          push(pf_items, k_hc_up_mix, {weights.at(pfx + "hc_ffn_up.weight"), pf_hc_lo, pf_xn, pf_mixed, pf_q8_mixed, pf_meta});
        } else {
          emit_pf_q4_gemm(pf_items, pfx + "hc_ffn_up.weight", pf_hc_lo, pf_hc_up, pf_q8_hclo, true);
          push(pf_items, k_hc_mix_q8, {pf_xn, pf_hc_up, pf_mixed, pf_q8_mixed, pf_meta});
        }
        if (use_pf_wmma) push(pf_items, k_f2h_2048, {pf_mixed, pf_mixed_f16, pf_meta});
      }
      // Shared Expert gate/up are independent of router/group/MoE; schedule ahead for barrier parallelism.
      emit_pf_q4_gemm(pf_items, pfx + "ffn_gate_shexp.weight", pf_mixed, pf_sh_g, pf_q8_mixed, true, pf_mixed_f16, use_pf_wmma);
      emit_pf_q4_gemm(pf_items, pfx + "ffn_up_shexp.weight", pf_mixed, pf_sh_u, pf_q8_mixed, true, pf_mixed_f16, use_pf_wmma);
      // Router + 1-WG GPU Grouping + Grouped MoE (WMMA or DP4A) + Shared Expert + Atomic-free Reduce
      emit_pf_q4_gemm(pf_items, pfx + "ffn_gate_inp.weight", pf_mixed, pf_router_logits, pf_q8_mixed, true, pf_mixed_f16, use_pf_wmma);
      push(pf_items, k_router, {pf_router_logits, weights.at(pfx + "ffn_gate_inp_shexp.weight"),
                                pf_mixed, pf_topk_ids, pf_topk_w, pf_shexp_gate, pf_meta});
      push(pf_items, k_group_hist, {pf_topk_ids, pf_moe_part_cnt, pf_meta});
      push(pf_items, k_group_scan, {pf_topk_ids, pf_topk_w, pf_moe_part_cnt, pf_exp_offsets,
                                    pf_exp_tok_idx, pf_exp_tok_w, pf_tok_pair_pos, pf_meta});
      uint32_t gu_type = wmeta.at(pfx + "ffn_gate_exps.weight").type;
      uint32_t dn_type = wmeta.at(pfx + "ffn_down_exps.weight").type;
      bool gu_ok = pf_moe_fp8 && is_mf8_iq_type(gu_type) &&
                   gu_type == wmeta.at(pfx + "ffn_up_exps.weight").type &&
                   b_exp_amax_g[l] && b_exp_amax_u[l];
      bool dn_ok = pf_moe_fp8 && is_mf8_iq_type(dn_type) && b_exp_amax_d[l];
      if (gu_ok) {
        if (!k_mf8_x_q) k_mf8_x_q = get_kernel("prefill_moe_fp8_iq_gfx12.loom", mf8_cfg, "mf8_x_f16_to_f8_kpos");
        auto* k_mf8_gu = get_kernel("prefill_moe_fp8_iq_gfx12.loom", mf8_cfg,
                                    "mf8_moe_gu_swiglu_" + iq_suffix(gu_type));
        push(pf_items, k_mf8_x_q, {pf_mixed_f16, pf_mixed_f8, pf_mixed_f8_scale, pf_meta});
        push(pf_items, k_mf8_gu, {weights.at(pfx + "ffn_gate_exps.weight"),
                                  weights.at(pfx + "ffn_up_exps.weight"),
                                  b_exp_amax_g[l], b_exp_amax_u[l],
                                  iq_grid_buf(gu_type), pf_exp_offsets, pf_exp_tok_idx,
                                  pf_mixed_f8, pf_mixed_f8_scale, pf_inter_f16, pf_meta});
      } else {
        push_pf_moe_gu(pf_items, gu_type, weights.at(pfx + "ffn_gate_exps.weight"), weights.at(pfx + "ffn_up_exps.weight"));
      }
      if (!use_pf_wmma) push(pf_items, k_q_inter, {pf_inter_f32, pf_exp_offsets, pf_inter_q8});
      if (dn_ok) {
        if (!k_mf8_inter_q) k_mf8_inter_q = get_kernel("prefill_moe_fp8_iq_gfx12.loom", mf8_cfg, "mf8_inter_f16_to_f8_kpos");
        auto* k_mf8_dn = get_kernel("prefill_moe_fp8_iq_gfx12.loom", mf8_cfg,
                                    "mf8_moe_down_" + iq_suffix(dn_type));
        push(pf_items, k_mf8_inter_q, {pf_inter_f16, pf_inter_f8, pf_inter_f8_scale, pf_meta});
        push(pf_items, k_mf8_dn, {weights.at(pfx + "ffn_down_exps.weight"),
                                  b_exp_amax_d[l], iq_grid_buf(dn_type),
                                  pf_exp_offsets, pf_inter_f8, pf_inter_f8_scale,
                                  pf_down_pair_out, pf_meta});
      } else {
        push_pf_moe_down(pf_items, dn_type, weights.at(pfx + "ffn_down_exps.weight"));
      }
      bool sh_dn_w = use_pf_wmma && is_wmma_q4_type(wmeta.at(pfx + "ffn_down_shexp.weight").type);
      if (sh_dn_w) {
        push(pf_items, k_sh_act_f16, {pf_sh_g, pf_sh_u, pf_sh_f16, pf_meta});
        emit_pf_q4_gemm(pf_items, pfx + "ffn_down_shexp.weight", pf_sh_u, pf_sh_out, pf_sh_q8, false, pf_sh_f16, true);
      } else {
        push(pf_items, k_sh_act, {pf_sh_g, pf_sh_u, pf_sh_q8, pf_meta});
        if (wmeta.at(pfx + "ffn_down_shexp.weight").type == GGML_Q8_0) {
          push(pf_items, k_sh_dn_dir, {weights.at(pfx + "ffn_down_shexp.weight"), pf_sh_u, pf_sh_out, pf_meta});
        } else {
          emit_pf_q4_gemm(pf_items, pfx + "ffn_down_shexp.weight", pf_sh_u, pf_sh_out, pf_sh_q8, true);
        }
      }
      push(pf_items, k_reduce_sh, {pf_down_pair_out, pf_tok_pair_pos, pf_topk_w, pf_sh_out, pf_shexp_gate, pf_block_out, pf_meta});
      if (l == 39) {
        push(pf_items, k_hc_write, {pf_R, pf_block_out, pf_hc_inj, pf_meta});
      }
    }
    double r1 = 0.0, r2 = 0.0, r_mtp = 0.0;
    pf_cmd = compile_pf_minbar(pf_items, pf_descs, use_pf_wmma ? "PF-QWEN4-40L-WMMA" : "PF-QWEN4-40L-DP4A", r1);

    // Lightweight blk.40 K/V cache sync batch graph (no Q/attn/MoE/LM-head — <1 ms for 512 tok!)
    if (load_mtp && use_mtp3) {
      std::string p40 = "blk.40.";
      pf_mtp_kv_items.clear();
      push(pf_mtp_kv_items, get_kernel("prefill_qwen4_ops.loom", pq, "pq_mtp_eh_norm_per_hc"),
           {pf_emb, pf_R, b_R_mtp_h, weights.at(p40 + "nextn.enorm.weight"),
            weights.at(p40 + "nextn.hnorm.weight"), pf_mtp_e_q8, pf_mtp_h_q8, pf_meta});
      push(pf_mtp_kv_items, get_kernel("prefill_qwen4_ops.loom", pq, "pq_mtp_eh_proj_per_hc_q4_k"),
           {weights.at(p40 + "nextn.eh_proj.weight"), pf_mtp_e_q8, pf_mtp_h_q8, pf_R_mtp, pf_meta});
      if (use_pf_wmma) {
        push(pf_mtp_kv_items, k_hc_norm_f16, {pf_R_mtp, weights.at(p40 + "hc_attn_norm.weight"), pf_xn, pf_xn_f16, pf_meta});
      } else {
        push(pf_mtp_kv_items, k_hc_norm_q8, {pf_R_mtp, weights.at(p40 + "hc_attn_norm.weight"), pf_xn, pf_q8_xn, pf_meta});
      }
      bool p40_dn_w = use_pf_wmma && is_wmma_q4_type(wmeta.at(p40 + "hc_attn_down_inject.weight").type);
      emit_pf_q4_gemm(pf_mtp_kv_items, p40 + "hc_attn_down_inject.weight", pf_xn, pf_hc_v, pf_q8_xn, !use_pf_wmma, pf_xn_f16, p40_dn_w);
      bool p40_up_w = use_pf_wmma && is_wmma_q4_type(wmeta.at(p40 + "hc_attn_up.weight").type);
      if (p40_up_w) {
        push(pf_mtp_kv_items, k_hc_down_sp_f16, {pf_hc_v, pf_hclo_f16, pf_hc_inj, pf_meta});
        emit_pf_q4_gemm(pf_mtp_kv_items, p40 + "hc_attn_up.weight", pf_hc_lo, pf_hc_up, pf_q8_hclo, false, pf_hclo_f16, true);
        push(pf_mtp_kv_items, k_hc_mix_f16, {pf_xn, pf_hc_up, pf_mixed, pf_mixed_f16, pf_meta});
      } else {
        push(pf_mtp_kv_items, k_hc_down_sp, {pf_hc_v, pf_hc_lo, pf_q8_hclo, pf_hc_inj, pf_meta});
        if (wmeta.at(p40 + "hc_attn_up.weight").type == GGML_Q8_0) {
          push(pf_mtp_kv_items, k_hc_up_mix, {weights.at(p40 + "hc_attn_up.weight"), pf_hc_lo, pf_xn, pf_mixed, pf_q8_mixed, pf_meta});
        } else {
          emit_pf_q4_gemm(pf_mtp_kv_items, p40 + "hc_attn_up.weight", pf_hc_lo, pf_hc_up, pf_q8_hclo, true);
          push(pf_mtp_kv_items, k_hc_mix_q8, {pf_xn, pf_hc_up, pf_mixed, pf_q8_mixed, pf_meta});
        }
        if (use_pf_wmma) push(pf_mtp_kv_items, k_f2h_2048, {pf_mixed, pf_mixed_f16, pf_meta});
      }
      emit_pf_q4_gemm(pf_mtp_kv_items, p40 + "attn_k.weight", pf_mixed, pf_k_raw, pf_q8_mixed, true, pf_mixed_f16, use_pf_wmma);
      emit_pf_q4_gemm(pf_mtp_kv_items, p40 + "attn_v.weight", pf_mixed, pf_v_raw, pf_q8_mixed, true, pf_mixed_f16, use_pf_wmma);
      push(pf_mtp_kv_items, get_kernel(qsa_kv_mod("prefill_qwen4_ops.loom"), pq, std::string("pq_qsa_kv_only_rope_write") + qsa_kv_suf()),
           {pf_k_raw, pf_v_raw, weights.at(p40 + "attn_k_norm.weight"), b_cos_sin,
            b_qsa_kcache_40, b_qsa_vcache_40, pf_meta});
      push(pf_mtp_kv_items, get_kernel("prefill_qwen4_ops.loom", pq, "pq_extract_last_R"),
           {pf_R, b_R_mtp_h, pf_meta});
      pf_mtp_kv_cmd = compile_pf_minbar(pf_mtp_kv_items, pf_mtp_kv_descs, "PF-BLK40-KV", r_mtp);
    }

    // Final-token-only extract last R -> output HC -> LM head -> argmax
    pf_head_items.clear();
    push(pf_head_items, get_kernel("prefill_qwen4_ops.loom", pq, "pq_extract_last_R"), {pf_R, b_R, pf_meta});
    auto* k_hc_norm1 = get_kernel("qwen4_layer_ops_fast.loom", "", "hc_rmsnorm_q8_1_f32");
    auto* k_hc_down_only = get_kernel("qwen4_layer_ops.loom", "", "hc_down_silu_only_f32");
    auto* k_qlo1 = get_kernel("dense_gemvs.loom", "config.def @dg.cols = 256 : index\n", "quantize_f32_to_q8_1");
    auto* k_hc_mix1 = get_kernel("qwen4_layer_ops_fast.loom", "", "fused_hc_mix_q8_1_f32");
    push(pf_head_items, k_hc_norm1, {b_R, weights.at("output_hc_norm.weight"), b_xn, b_q8_xn});
    emit_dense_gemv(pf_head_items, "output_hc_down.weight", b_xn, b_hc_v, b_q8_xn, true);
    push(pf_head_items, k_hc_down_only, {b_hc_v, b_hc_lo});
    push(pf_head_items, k_qlo1, {b_hc_lo, b_q8_hclo});
    emit_dense_gemv(pf_head_items, "output_hc_up.weight", b_hc_lo, b_hc_up, b_q8_hclo, true);
    push(pf_head_items, k_hc_mix1, {b_xn, b_hc_up, b_mixed, b_q8_mixed});
    emit_dense_gemv(pf_head_items, "output.weight", b_mixed, b_logits, b_q8_mixed, true);
    push(pf_head_items, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage1_f32"), {b_logits, b_arg_val, b_arg_idx});
    push(pf_head_items, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage2_f32"), {b_arg_val, b_arg_idx, b_out_id});
    pf_head_cmd = compile_pf_minbar(pf_head_items, pf_head_descs, "PF-HEAD", r2);
    pf_initialized = true;
  }

  int32_t prefill_tokens_batch(GgufFile& model, GgufFile& ngram, uint64_t ngram_data_off,
                               const int32_t* tokens, size_t count, int32_t start_pos,
                               int32_t prev_io[2], double* out_gpu_us = nullptr, bool sync_mtp_kv = false,
                               double* out_mtp_kv_us = nullptr) {
    ensure_qwen4_prefill_init();
    char err[512] = {};
    double gpu_us_total = 0.0;
    double mtp_kv_us_total = 0.0;
    std::vector<float> h_ple, h_emb;
    size_t off = 0;
    int chunk_idx = 0;
    while (off < count) {
      size_t chunk = std::min<size_t>((size_t)pf_max_m, count - off);
      prepare_chunk_inputs(model, ngram, ngram_data_off, tokens + off, chunk, prev_io, h_emb, h_ple);
      if (hrx_hal_buffer_upload_slice(rt, pf_emb, 0, h_emb.data(), h_emb.size() * sizeof(float), err, sizeof(err)) != 0 ||
          hrx_hal_buffer_upload_slice(rt, pf_ple_emb, 0, h_ple.data(), h_ple.size() * sizeof(float), err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [PF] chunk DMA upload: %s\n", err);
        std::exit(1);
      }
      int32_t meta[4] = {(int32_t)chunk, start_pos + (int32_t)off, max_seq, mtp_hnorm_pooled ? 1 : 0};
      if (hrx_hal_buffer_upload(rt, pf_meta, meta, sizeof(meta), err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [PF] meta upload: %s\n", err);
        std::exit(1);
      }
      double cu = 0.0;
      if (hrx_hal_cmdbuf_execute(rt, pf_cmd, &cu, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [PF] pf_cmd exec (chunk=%d, M=%zu): %s\n", chunk_idx, chunk, err);
        std::exit(1);
      }
      double mu = 0.0;
      if (sync_mtp_kv && pf_mtp_kv_cmd) {
        if (hrx_hal_cmdbuf_execute(rt, pf_mtp_kv_cmd, &mu, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [PF] pf_mtp_kv_cmd exec: %s\n", err);
          std::exit(1);
        }
      }
      if (profile_pf) {
        std::printf("  [PROFILE-PF] chunk=%d pos=%d..%d (M=%zu) gpu=%.2f ms (mtp_kv=%.2f ms, %.1f tok/s)\n",
                    chunk_idx, meta[1], meta[1] + (int32_t)chunk - 1, chunk, cu / 1000.0, mu / 1000.0,
                    cu > 0.0 ? (1e6 * chunk / cu) : 0.0);
      }
      gpu_us_total += cu + mu;
      mtp_kv_us_total += mu;
      off += chunk;
      chunk_idx++;
    }
    if (profile_pf_ops && !pf_ops_profiled && pf_cmd && !pf_descs.empty()) {
      pf_ops_profiled = true;
      std::unordered_map<std::string, std::vector<hrx_hal_dispatch_desc_t>> groups;
      for (const auto& d : pf_descs) {
        auto dd = d;
        dd.barrier_after = 0;
        groups[kernel_sym[d.kernel]].push_back(dd);
      }
      struct Row { std::string sym; size_t cnt; double p50_ms; double min_ms; };
      std::vector<Row> rows;
      for (auto& kv : groups) {
        hrx_hal_cmdbuf_t* cb = nullptr;
        double rec = 0.0;
        if (hrx_hal_cmdbuf_create(rt, kv.second.data(), kv.second.size(), 1, &cb, &rec, err, sizeof(err)) != 0) continue;
        for (int w = 0; w < 1; ++w) { double eu = 0.0; hrx_hal_cmdbuf_execute(rt, cb, &eu, err, sizeof(err)); }
        std::vector<double> ts;
        for (int r = 0; r < 3; ++r) {
          double eu = 0.0;
          if (hrx_hal_cmdbuf_execute(rt, cb, &eu, err, sizeof(err)) == 0) ts.push_back(eu / 1000.0);
        }
        hrx_hal_cmdbuf_destroy(cb);
        if (!ts.empty()) {
          std::sort(ts.begin(), ts.end());
          rows.push_back({kv.first, kv.second.size(), ts[ts.size() / 2], ts[0]});
        }
      }
      std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.p50_ms > b.p50_ms; });
      double sum_ms = 0.0;
      for (const auto& r : rows) sum_ms += r.p50_ms;
      std::printf("\n=== [PROFILE-PF-OPS] QWEN4 (last chunk, M=%d, 1w+3r, barrier_mode=1) ===\n", pf_max_m);
      for (const auto& r : rows) {
        double pct = sum_ms > 0.0 ? (100.0 * r.p50_ms / sum_ms) : 0.0;
        std::printf("  %-38s  cnt=%3zu  p50=%7.3f ms (%5.1f%%)  min=%7.3f ms\n",
                    r.sym.c_str(), r.cnt, r.p50_ms, pct, r.min_ms);
      }
      std::printf("  %-38s  SUM=%7.3f ms\n", "TOTAL(isolated sums)", sum_ms);
      std::fflush(stdout);
    }
    double hu = 0.0;
    if (hrx_hal_cmdbuf_execute(rt, pf_head_cmd, &hu, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [PF] pf_head_cmd exec: %s\n", err);
      std::exit(1);
    }
    if (profile_pf) {
      std::printf("  [PROFILE-PF] head (1 tok LM+argmax) gpu=%.2f ms\n", hu / 1000.0);
    }
    gpu_us_total += hu;
    if (out_gpu_us) *out_gpu_us = gpu_us_total;
    if (out_mtp_kv_us) *out_mtp_kv_us = mtp_kv_us_total;
    int32_t out_id = -1;
    if (hrx_hal_buffer_download(rt, b_out_id, &out_id, sizeof(out_id), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL prefill download b_out_id: %s\n", err);
      std::exit(1);
    }
    return out_id;
  }

  void compute_ple_row(GgufFile& model, GgufFile& ngram, uint64_t ngram_data_off,
                       int32_t tok, int32_t prev_io[2], float ple_emb[2048]) {
    int32_t hist3[3] = {prev_io[0], prev_io[1], tok};
    int64_t sh[3];
    for (int s = 0; s < 3; ++s) {
      bool ok = true;
      for (int q = 2 - s; q < 2; ++q) {
        if (hist3[q] == model.ple_eos) { ok = false; break; }
      }
      sh[s] = ok ? (int64_t)hist3[2 - s] : (int64_t)model.ple_eos;
    }
    uint32_t rows16[16];
    for (int g = 2; g <= 3; ++g) {
      uint64_t mixed = (uint64_t)sh[0] * model.ple_mult[0];
      for (int k = 1; k < g; ++k) mixed ^= (uint64_t)sh[k] * model.ple_mult[k];
      for (int hh = 0; hh < 8; ++hh) {
        int head = (g - 2) * 8 + hh;
        if (model.ple_vocab[head] == 0) {
          std::fprintf(stderr, "FATAL PLE head %d has zero vocab size\n", head);
          std::exit(1);
        }
        rows16[head] = (uint32_t)(mixed % model.ple_vocab[head] + model.ple_offsets[head]);
      }
    }
    const uint64_t row_bytes = (ngram_type == GGML_IQ4_NL) ? 72ULL : 136ULL;
    uint64_t fpos16[16];
    for (int h = 0; h < 16; ++h) {
      uint64_t fpos = ngram_data_off + (uint64_t)rows16[h] * row_bytes;
      uint64_t fend = 0;
      if (add_u64_overflow(fpos, row_bytes, fend) || fend > ngram.file_size) {
        std::fprintf(stderr, "FATAL PLE row out of ngram bounds (head=%d row=%u)\n", h, rows16[h]);
        std::exit(1);
      }
      fpos16[h] = fpos;
      if (ngram_mmap) {
        HRX_PREFETCH_T0(ngram_mmap + fpos);
        if (row_bytes > 64) HRX_PREFETCH_T0(ngram_mmap + fpos + 64);
      }
    }
    uint8_t row_buf[136];
    for (int h = 0; h < 16; ++h) {
      uint64_t fpos = fpos16[h];
      const uint8_t* src = nullptr;
      if (ngram_mmap) {
        src = ngram_mmap + fpos;
      } else {
        if (hrx_fseek64(ngram.fp, (int64_t)fpos, SEEK_SET) != 0 ||
            std::fread(row_buf, 1, (size_t)row_bytes, ngram.fp) != (size_t)row_bytes) {
          std::fprintf(stderr, "FATAL PLE fread failed (head=%d row=%u)\n", h, rows16[h]);
          std::exit(1);
        }
        src = row_buf;
      }
      float* dst = ple_emb + h * 128;
      if (ngram_type == GGML_IQ4_NL) {
        for (int b = 0; b < 4; ++b) {
          uint16_t dh = 0; std::memcpy(&dh, src + b * 18, 2);
          float d = fp16_to_f32(dh);
          const uint8_t* qs = src + b * 18 + 2;
          for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            dst[b * 32 + j] = d * (float)kValuesIq4nlI8[q & 15];
            dst[b * 32 + j + 16] = d * (float)kValuesIq4nlI8[q >> 4];
          }
        }
      } else {
        for (int b = 0; b < 4; ++b) {
          uint16_t dh = 0; std::memcpy(&dh, src + b * 34, 2);
          float d = fp16_to_f32(dh);
          const int8_t* qs = (const int8_t*)(src + b * 34 + 2);
          for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * (float)qs[j];
        }
      }
    }
    prev_io[0] = prev_io[1];
    prev_io[1] = tok;
  }

  void copy_r_to_mtp_h() {
    char err[512] = {};
    double gpu_us = 0.0;
    if (hrx_hal_cmdbuf_execute(rt, copy_r_to_h_cmd, &gpu_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL copy_r_to_h: %s\n", err);
      std::exit(1);
    }
  }

  void copy_r_slice_to_mtp_h(int32_t one_based_idx) {
    char err[512] = {};
    double gpu_us = 0.0;
    hrx_hal_host_write_t w = {b_n_acc, &one_based_idx, sizeof(one_based_idx)};
    if (hrx_hal_cmdbuf_execute_io(rt, copy_r_slice_to_h_cmd, &w, 1,
                                  nullptr, nullptr, 0, &gpu_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL copy_r_slice_to_h execute_io: %s\n", err);
      std::exit(1);
    }
  }

  void note_hyb_steps(uint64_t delta) {
    if (!use_gtt_hyb || delta == 0) return;
    const uint64_t prev_step = hyb_step_count;
    hyb_step_count += delta;
    bool do_promote = false;
    for (int ps : hyb_promote_steps) {
      if ((uint64_t)ps > prev_step && (uint64_t)ps <= hyb_step_count) {
        do_promote = true;
        break;
      }
    }
    if (!do_promote && hyb_promote_every > 0 &&
        (hyb_step_count - hyb_last_promote_step) >= (uint64_t)hyb_promote_every) {
      do_promote = true;
    }
    if (do_promote) {
      hyb_last_promote_step = hyb_step_count;
      promote_hot_gtt_experts();
    }
  }

  void promote_hot_gtt_experts() {
    char herr[512] = {};
    int32_t cnt[256];
    std::vector<hrx_hal_copy_slice_t> batch_copies;
    std::vector<int> changed_layers;
    for (int l = 0; l < 40; ++l) {
      if (!b_hyb_slot_map[l] || !b_hyb_hit_cnt[l] || hyb_cap[l] <= 0) continue;
      if (hrx_hal_buffer_download(rt, b_hyb_hit_cnt[l], cnt, sizeof(cnt), herr, sizeof(herr)) != 0) continue;
      const int cap = hyb_cap[l];
      std::string pfx = "blk." + std::to_string(l) + ".";
      const auto& tg = wmeta.at(pfx + "ffn_gate_exps.weight");
      const auto& td = wmeta.at(pfx + "ffn_down_exps.weight");
      const size_t egu = (size_t)(tg.nbytes / 256ULL);
      const size_t edn = (size_t)(td.nbytes / 256ULL);
      hrx_hal_buffer_t* wg = weights.at(tg.name);
      hrx_hal_buffer_t* wu = weights.at(pfx + "ffn_up_exps.weight");
      hrx_hal_buffer_t* wd = weights.at(td.name);
      bool changed = false;

      if (use_hyb_ema) {
        for (int e = 0; e < 256; ++e) {
          int32_t delta = cnt[e] - hyb_prev_cnt[l][e];
          if (delta < 0) delta = 0;
          hyb_prev_cnt[l][e] = cnt[e];
          hyb_ema[l][e] = hyb_ema[l][e] * hyb_ema_decay + (float)delta;
        }
        std::vector<uint8_t> slot_used((size_t)cap, 0);
        std::vector<int> res_exps;
        std::vector<int> cand_exps;
        res_exps.reserve((size_t)cap);
        cand_exps.reserve(256);
        for (int e = 0; e < 256; ++e) {
          int s = hyb_slot_map_h[l][e];
          if (s >= 0 && s < cap) {
            slot_used[(size_t)s] = 1;
            res_exps.push_back(e);
          } else if (hyb_ema[l][e] > 0.0f) {
            cand_exps.push_back(e);
          }
        }
        std::vector<int> free_slots;
        for (int s = 0; s < cap; ++s) {
          if (!slot_used[(size_t)s]) free_slots.push_back(s);
        }
        std::sort(cand_exps.begin(), cand_exps.end(), [&](int a, int b) {
          if (hyb_ema[l][a] != hyb_ema[l][b]) return hyb_ema[l][a] > hyb_ema[l][b];
          return a < b;
        });
        std::sort(res_exps.begin(), res_exps.end(), [&](int a, int b) {
          if (hyb_ema[l][a] != hyb_ema[l][b]) return hyb_ema[l][a] < hyb_ema[l][b];
          return a > b;
        });
        size_t ci = 0;
        while (ci < cand_exps.size() && !free_slots.empty()) {
          int e = cand_exps[ci++];
          int dst_s = free_slots.back();
          free_slots.pop_back();
          batch_copies.push_back({b_hyb_gate_v[l], (size_t)dst_s * egu, wg, (size_t)e * egu, egu});
          batch_copies.push_back({b_hyb_up_v[l],   (size_t)dst_s * egu, wu, (size_t)e * egu, egu});
          batch_copies.push_back({b_hyb_down_v[l], (size_t)dst_s * edn, wd, (size_t)e * edn, edn});
          hyb_slot_map_h[l][e] = dst_s;
          hyb_promoted_total++;
          changed = true;
        }
        size_t ri = 0;
        while (ci < cand_exps.size() && ri < res_exps.size()) {
          int cand_e = cand_exps[ci++];
          int evict_e = res_exps[ri++];
          if (hyb_ema[l][cand_e] <= hyb_ema[l][evict_e] * hyb_hyst_ratio) break;
          int dst_s = hyb_slot_map_h[l][evict_e];
          if (dst_s < 0 || dst_s >= cap) continue;
          hyb_slot_map_h[l][evict_e] = -1;
          batch_copies.push_back({b_hyb_gate_v[l], (size_t)dst_s * egu, wg, (size_t)cand_e * egu, egu});
          batch_copies.push_back({b_hyb_up_v[l],   (size_t)dst_s * egu, wu, (size_t)cand_e * egu, egu});
          batch_copies.push_back({b_hyb_down_v[l], (size_t)dst_s * edn, wd, (size_t)cand_e * edn, edn});
          hyb_slot_map_h[l][cand_e] = dst_s;
          hyb_promoted_total++;
          changed = true;
        }
      } else {
        std::array<int, 256> order{};
        for (int i = 0; i < 256; ++i) order[(size_t)i] = i;
        std::partial_sort(order.begin(), order.begin() + cap, order.end(),
                          [&](int a, int b) {
                            if (cnt[a] != cnt[b]) return cnt[a] > cnt[b];
                            return a < b;
                          });
        uint8_t want[256] = {};
        for (int i = 0; i < cap; ++i) {
          if (cnt[order[(size_t)i]] > 0) want[order[(size_t)i]] = 1;
        }
        std::vector<int> free_slots;
        std::vector<uint8_t> slot_used((size_t)cap, 0);
        for (int e = 0; e < 256; ++e) {
          int s = hyb_slot_map_h[l][e];
          if (s >= 0 && s < cap) {
            if (want[e]) {
              slot_used[(size_t)s] = 1;
            } else {
              free_slots.push_back(s);
              hyb_slot_map_h[l][e] = -1;
            }
          }
        }
        for (int s = 0; s < cap; ++s) {
          if (!slot_used[(size_t)s] && std::find(free_slots.begin(), free_slots.end(), s) == free_slots.end()) {
            free_slots.push_back(s);
          }
        }
        for (int i = 0; i < cap; ++i) {
          int e = order[(size_t)i];
          if (!want[e] || hyb_slot_map_h[l][e] >= 0 || free_slots.empty()) continue;
          int dst_s = free_slots.back();
          free_slots.pop_back();
          batch_copies.push_back({b_hyb_gate_v[l], (size_t)dst_s * egu, wg, (size_t)e * egu, egu});
          batch_copies.push_back({b_hyb_up_v[l],   (size_t)dst_s * egu, wu, (size_t)e * egu, egu});
          batch_copies.push_back({b_hyb_down_v[l], (size_t)dst_s * edn, wd, (size_t)e * edn, edn});
          hyb_slot_map_h[l][e] = dst_s;
          hyb_promoted_total++;
          changed = true;
        }
      }
      if (changed) changed_layers.push_back(l);
    }
    if (!batch_copies.empty()) {
      if (hrx_hal_buffer_copy_slices_batch(rt, batch_copies.data(), batch_copies.size(), herr, sizeof(herr)) != 0) {
        std::fprintf(stderr, "FATAL [GTT-HYB] promote batch copy: %s\n", herr);
        std::exit(1);
      }
    }
    for (int l : changed_layers) {
      if (hrx_hal_buffer_upload(rt, b_hyb_slot_map[l], hyb_slot_map_h[l], sizeof(hyb_slot_map_h[l]), herr, sizeof(herr)) != 0) {
        std::fprintf(stderr, "FATAL [GTT-HYB] upload slot_map layer %d: %s\n", l, herr);
        std::exit(1);
      }
    }
  }

  void report_gtt_hyb_stats() const {
    if (!use_gtt_hyb) return;
    char herr[512] = {};
    uint64_t total_hits = 0, total_refs = 0;
    int32_t cnt[256];
    for (int l = 0; l < 40; ++l) {
      if (!b_hyb_slot_map[l] || !b_hyb_hit_cnt[l]) continue;
      if (hrx_hal_buffer_download(rt, b_hyb_hit_cnt[l], cnt, sizeof(cnt), herr, sizeof(herr)) != 0) continue;
      for (int e = 0; e < 256; ++e) {
        total_refs += (uint64_t)std::max(0, cnt[e]);
        if (hyb_slot_map_h[l][e] >= 0) total_hits += (uint64_t)std::max(0, cnt[e]);
      }
    }
    std::printf("[GTT-HYB] final_hot_hit=%.1f%% (%llu/%llu) | promoted=%llu\n",
                total_refs ? (100.0 * total_hits / total_refs) : 0.0,
                (unsigned long long)total_hits, (unsigned long long)total_refs,
                (unsigned long long)hyb_promoted_total);
  }

  void init_draft_vocab_map(const std::vector<std::string>& vocab, FILE* log_fp,
                            uint64_t model_data_offset = 0, uint64_t model_file_size = 0) {
    draft_vocab_map.clear();
    two_tier_dv.clear();
    use_two_tier_dv = false;
    active_dv_tier = 2;
    if (b_draft_lm_head) { hrx_hal_buffer_destroy(b_draft_lm_head); b_draft_lm_head = nullptr; }
    use_mtp_shortlist = false;
    auto destroy_buf_if = [](hrx_hal_buffer_t*& b) {
      if (b) { hrx_hal_buffer_destroy(b); b = nullptr; }
    };
    destroy_buf_if(b_msl_signs);
    destroy_buf_if(b_msl_rscale);
    destroy_buf_if(b_msl_xq);
    destroy_buf_if(b_msl_xsum);
    destroy_buf_if(b_msl_blk_scores);
    destroy_buf_if(b_msl_selected);
    destroy_buf_if(b_msl_arg_val);
    destroy_buf_if(b_msl_arg_idx);
    const char* emsl = std::getenv("STRATA_HRX_MTP_SHORTLIST");
    const bool want_msl = emsl && std::string(emsl) == "1" && (hrx_hal_runtime_is_gfx12(rt) != 0);
    const char* et1 = std::getenv("STRATA_HRX_DV_TIER1");
    const uint32_t req_t1 = (et1 && *et1) ? (uint32_t)std::max(0, std::atoi(et1)) : 0u;
    if (want_msl && use_mtp3 && draft_vocab <= 0 && draft_vocab_file.empty() && req_t1 == 0) {
      auto oit = wmeta.find("output.weight");
      if (oit != wmeta.end() && weights.find("output.weight") != weights.end()) {
        const auto& oti = oit->second;
        if (oti.dims.size() >= 2 && oti.dims[0] == strata::msl::kDim &&
            (oti.type == GGML_Q6_K || oti.type == GGML_Q5_K)) {
          uint64_t rb = 0;
          if (strata::dt::dt_row_bytes(oti.type, oti.dims[0], rb) && rb > 0) {
            const uint64_t full_bytes = oti.dims[1] * rb;
            char err[512] = {};
            std::vector<uint8_t> full_buf;
            const uint8_t* src_ptr = nullptr;
            uint64_t mmap_pos = 0, mmap_end = 0;
            const bool can_use_mmap =
                model_mmap != nullptr && model_file_size > 0 && full_bytes <= oti.nbytes &&
                !add_u64_overflow(model_data_offset, oti.offset, mmap_pos) &&
                !add_u64_overflow(mmap_pos, full_bytes, mmap_end) && mmap_end <= model_file_size;
            if (can_use_mmap) {
              src_ptr = model_mmap + mmap_pos;
            } else {
              full_buf.resize((size_t)full_bytes);
              if (hrx_hal_buffer_download(rt, weights.at("output.weight"), full_buf.data(), (size_t)full_bytes, err, sizeof(err)) != 0) {
                std::fprintf(stderr, "FATAL [MTP-SL] download output.weight: %s\n", err);
                std::exit(1);
              }
              src_ptr = full_buf.data();
            }
            strata::msl::ShortlistIndex sl;
            auto t0 = std::chrono::steady_clock::now();
            if (strata::msl::build_shortlist_index(src_ptr, oti.type, (uint32_t)oti.dims[0], (uint32_t)oti.dims[1], sl)) {
              const size_t signs_bytes = sl.signs.size() * sizeof(uint32_t);
              const size_t rscale_bytes = sl.row_scale.size() * sizeof(float);
              const uint64_t n_blk = (oti.dims[1] + strata::msl::kDefaultBlk - 1) / strata::msl::kDefaultBlk;
              b_msl_signs = alloc_buf(signs_bytes, true);
              b_msl_rscale = alloc_buf(rscale_bytes, true);
              b_msl_xq = alloc_buf(512 * sizeof(uint32_t), false);
              b_msl_xsum = alloc_buf(sizeof(int32_t), false);
              b_msl_blk_scores = alloc_buf(n_blk * sizeof(float), false);
              b_msl_selected = alloc_buf(strata::msl::kDefaultTopkBlks * sizeof(int32_t), false);
              b_msl_arg_val = alloc_buf(strata::msl::kDefaultTopkBlks * sizeof(float), false);
              b_msl_arg_idx = alloc_buf(strata::msl::kDefaultTopkBlks * sizeof(int32_t), false);
              if (hrx_hal_buffer_upload(rt, b_msl_signs, sl.signs.data(), signs_bytes, err, sizeof(err)) != 0 ||
                  hrx_hal_buffer_upload(rt, b_msl_rscale, sl.row_scale.data(), rscale_bytes, err, sizeof(err)) != 0) {
                std::fprintf(stderr, "FATAL [MTP-SL] upload shortlist index: %s\n", err);
                std::exit(1);
              }
              use_mtp_shortlist = true;
              const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
              if (log_fp) {
                std::fprintf(log_fp, "[MTP-SL] enabled vocab=%llu blk=%u topk=%u (+%.1f MiB VRAM, build=%.0f ms)\n",
                             (unsigned long long)oti.dims[1], strata::msl::kDefaultBlk, strata::msl::kDefaultTopkBlks,
                             (signs_bytes + rscale_bytes) / (1024.0 * 1024.0), ms);
              }
            }
          }
        }
      }
      return;
    }
    if (!use_mtp3 || (draft_vocab <= 0 && draft_vocab_file.empty() && req_t1 == 0)) return;
    auto oit = wmeta.find("output.weight");
    if (oit == wmeta.end() || weights.find("output.weight") == weights.end()) return;
    const auto& oti = oit->second;
    if (oti.dims.size() < 2) return;
    if (req_t1 > 0 && draft_vocab_file.empty()) {
      strata::spec::TwoTierVocabIndex::Config tc;
      tc.tier1_size = req_t1;
      const char* et2 = std::getenv("STRATA_HRX_DV_TIER2");
      tc.tier2_size = (et2 && *et2) ? (uint32_t)std::max(0, std::atoi(et2))
                                    : ((draft_vocab > 0) ? (uint32_t)draft_vocab : strata::spec::TwoTierVocabIndex::kDefaultTier2Size);
      tc.mode = draft_vocab_mode;
      if (const char* em = std::getenv("STRATA_HRX_DV_MODE")) { if (*em) tc.mode = em; }
      std::string derr;
      if (!two_tier_dv.build(vocab, tc, derr)) {
        std::fprintf(stderr, "FATAL [DRAFT-VOCAB-2T] %s\n", derr.c_str());
        std::exit(1);
      }
      if (two_tier_dv.tier2_size() > 0 && two_tier_dv.tier2_size() < oti.dims[1]) {
        use_two_tier_dv = true;
        active_dv_tier = 1;
        if (const char* ea = std::getenv("STRATA_HRX_DV_ACTIVE_TIER")) {
          if (std::atoi(ea) == 2) active_dv_tier = 2;
        }
        size_t packed_bytes = 0;
        if (tc.mode != "prefix") {
          uint64_t rb = 0;
          if (!strata::dt::dt_row_bytes(oti.type, oti.dims[0], rb) || rb == 0) {
            std::fprintf(stderr, "[WARN] [DRAFT-VOCAB-2T] unsupported output.weight type %u for packing; disabling.\n", oti.type);
            use_two_tier_dv = false;
            two_tier_dv.clear();
            return;
          }
          uint64_t full_bytes = oti.dims[1] * rb;
          char err[512] = {};
          std::vector<uint8_t> full_buf;
          const uint8_t* src_ptr = nullptr;
          uint64_t mmap_pos = 0, mmap_end = 0;
          const bool can_use_mmap =
              model_mmap != nullptr && model_file_size > 0 && full_bytes <= oti.nbytes &&
              !add_u64_overflow(model_data_offset, oti.offset, mmap_pos) &&
              !add_u64_overflow(mmap_pos, full_bytes, mmap_end) && mmap_end <= model_file_size;
          if (can_use_mmap) {
            src_ptr = model_mmap + mmap_pos;
          } else {
            full_buf.resize((size_t)full_bytes);
            if (hrx_hal_buffer_download(rt, weights.at("output.weight"), full_buf.data(), (size_t)full_bytes, err, sizeof(err)) != 0) {
              std::fprintf(stderr, "FATAL [DRAFT-VOCAB-2T] download output.weight: %s\n", err);
              std::exit(1);
            }
            src_ptr = full_buf.data();
          }
          std::vector<uint8_t> packed;
          two_tier_dv.pack_lm_head(src_ptr, rb, oti.dims[1], packed);
          packed_bytes = packed.size();
          b_draft_lm_head = alloc_buf(packed.size(), true);
          if (hrx_hal_buffer_upload(rt, b_draft_lm_head, packed.data(), packed.size(), err, sizeof(err)) != 0) {
            std::fprintf(stderr, "FATAL [DRAFT-VOCAB-2T] upload b_draft_lm_head: %s\n", err);
            std::exit(1);
          }
          draft_vocab_map = two_tier_dv.tier2_ids();
        }
        draft_vocab = (int)two_tier_dv.tier2_size();
        if (log_fp) {
          std::fprintf(log_fp, "[MTP] two_tier_dv mode=%s tier1=%u tier2=%u/%llu active=%d (+%.1f MiB VRAM)\n",
                       tc.mode.c_str(), two_tier_dv.tier1_size(), two_tier_dv.tier2_size(),
                       (unsigned long long)oti.dims[1], active_dv_tier, packed_bytes / (1024.0 * 1024.0));
        }
        return;
      }
      two_tier_dv.clear();
    }
    if (draft_vocab <= 0 && draft_vocab_file.empty()) return;
    if (draft_vocab_mode == "prefix" && draft_vocab_file.empty()) return;
    std::string derr;
    std::vector<int32_t> id_map;
    uint32_t req = (draft_vocab > 0) ? (uint32_t)draft_vocab : 0u;
    if (!strata::dv::build_draft_vocab_id_map(vocab, req, draft_vocab_mode, draft_vocab_file, id_map, derr)) {
      std::fprintf(stderr, "FATAL [DRAFT-VOCAB] %s\n", derr.c_str());
      std::exit(1);
    }
    if (id_map.empty() || id_map.size() >= oti.dims[1]) return;
    uint64_t rb = 0;
    if (!strata::dt::dt_row_bytes(oti.type, oti.dims[0], rb) || rb == 0) {
      std::fprintf(stderr, "[WARN] [DRAFT-VOCAB] unsupported output.weight type %u for packing; using prefix.\n", oti.type);
      return;
    }
    uint64_t full_bytes = oti.dims[1] * rb;
    char err[512] = {};
    std::vector<uint8_t> full_buf;
    const uint8_t* src_ptr = nullptr;
    uint64_t mmap_pos = 0, mmap_end = 0;
    const bool can_use_mmap =
        model_mmap != nullptr && model_file_size > 0 && full_bytes <= oti.nbytes &&
        !add_u64_overflow(model_data_offset, oti.offset, mmap_pos) &&
        !add_u64_overflow(mmap_pos, full_bytes, mmap_end) && mmap_end <= model_file_size;
    if (can_use_mmap) {
      src_ptr = model_mmap + mmap_pos;
    } else {
      full_buf.resize((size_t)full_bytes);
      if (hrx_hal_buffer_download(rt, weights.at("output.weight"), full_buf.data(), (size_t)full_bytes, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DRAFT-VOCAB] download output.weight: %s\n", err);
        std::exit(1);
      }
      src_ptr = full_buf.data();
    }
    std::vector<uint8_t> packed;
    strata::dv::pack_rows_from_buf(src_ptr, rb, oti.dims[1], id_map, packed);
    b_draft_lm_head = alloc_buf(packed.size(), true);
    if (hrx_hal_buffer_upload(rt, b_draft_lm_head, packed.data(), packed.size(), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DRAFT-VOCAB] upload b_draft_lm_head: %s\n", err);
      std::exit(1);
    }
    draft_vocab_map = std::move(id_map);
    draft_vocab = (int)draft_vocab_map.size();
    if (log_fp) {
      std::fprintf(log_fp, "[MTP] draft_vocab_map mode=%s size=%zu/%llu (+%.1f MiB VRAM)\n",
                   !draft_vocab_file.empty() ? "file" : draft_vocab_mode.c_str(),
                   draft_vocab_map.size(), (unsigned long long)oti.dims[1],
                   packed.size() / (1024.0 * 1024.0));
    }
  }

  const float* get_embed_row_cached(GgufFile& model, int32_t tok) {
    for (const auto& s : emb_cache) {
      if (s.tok == tok) return s.emb;
    }
    EmbCacheSlot& dst = emb_cache[emb_cache_next & (emb_cache.size() - 1)];
    emb_cache_next++;
    dst.tok = -1;
    read_embed_row(model, tok, dst.emb);
    dst.tok = tok;
    return dst.emb;
  }

  void compute_ple_rows_t4(GgufFile& model, GgufFile& ngram, uint64_t ngram_data_off,
                           const int32_t tokens[4], const int32_t prev_base[2], float ple_out[4 * 2048]) {
    if (!ngram_mmap) {
      int32_t tmp_prev[2] = {prev_base[0], prev_base[1]};
      for (int t = 0; t < 4; ++t) {
        compute_ple_row(model, ngram, ngram_data_off, tokens[t], tmp_prev, ple_out + (size_t)t * 2048);
      }
      return;
    }
    const uint64_t row_bytes = (ngram_type == GGML_IQ4_NL) ? 72ULL : 136ULL;
    const uint8_t* ptrs[64];
    int32_t tmp_prev[2] = {prev_base[0], prev_base[1]};
    for (int t = 0; t < 4; ++t) {
      int32_t hist3[3] = {tmp_prev[0], tmp_prev[1], tokens[t]};
      int64_t sh[3];
      for (int s = 0; s < 3; ++s) {
        bool ok = true;
        for (int q = 2 - s; q < 2; ++q) {
          if (hist3[q] == model.ple_eos) { ok = false; break; }
        }
        sh[s] = ok ? (int64_t)hist3[2 - s] : (int64_t)model.ple_eos;
      }
      for (int g = 2; g <= 3; ++g) {
        uint64_t mixed = (uint64_t)sh[0] * model.ple_mult[0];
        for (int k = 1; k < g; ++k) mixed ^= (uint64_t)sh[k] * model.ple_mult[k];
        for (int hh = 0; hh < 8; ++hh) {
          int head = (g - 2) * 8 + hh;
          if (model.ple_vocab[head] == 0) {
            std::fprintf(stderr, "FATAL PLE head %d has zero vocab size\n", head);
            std::exit(1);
          }
          uint32_t row = (uint32_t)(mixed % model.ple_vocab[head] + model.ple_offsets[head]);
          uint64_t fpos = ngram_data_off + (uint64_t)row * row_bytes;
          uint64_t fend = 0;
          if (add_u64_overflow(fpos, row_bytes, fend) || fend > ngram.file_size) {
            std::fprintf(stderr, "FATAL PLE row out of ngram bounds (head=%d row=%u)\n", head, row);
            std::exit(1);
          }
          const uint8_t* p = ngram_mmap + fpos;
          ptrs[t * 16 + head] = p;
          HRX_PREFETCH_T0(p);
          if (row_bytes > 64) HRX_PREFETCH_T0(p + 64);
          if (row_bytes > 128) HRX_PREFETCH_T0(p + 128);
          HRX_PREFETCH_T0(p + row_bytes - 1);
        }
      }
      tmp_prev[0] = tmp_prev[1];
      tmp_prev[1] = tokens[t];
    }
    for (int i = 0; i < 64; ++i) {
      const uint8_t* src = ptrs[i];
      float* dst = ple_out + (size_t)i * 128;
      if (ngram_type == GGML_IQ4_NL) {
        for (int b = 0; b < 4; ++b) {
          uint16_t dh = 0; std::memcpy(&dh, src + b * 18, 2);
          float d = fp16_to_f32(dh);
          const uint8_t* qs = src + b * 18 + 2;
          for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            dst[b * 32 + j] = d * (float)kValuesIq4nlI8[q & 15];
            dst[b * 32 + j + 16] = d * (float)kValuesIq4nlI8[q >> 4];
          }
        }
      } else {
        for (int b = 0; b < 4; ++b) {
          uint16_t dh = 0; std::memcpy(&dh, src + b * 34, 2);
          float d = fp16_to_f32(dh);
          const int8_t* qs = (const int8_t*)(src + b * 34 + 2);
          for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * (float)qs[j];
        }
      }
    }
  }

  int32_t draft_mtp_one(GgufFile& model, int32_t tok, int32_t pos, double* out_gpu_us = nullptr) {
    char err[512] = {};
    const float* emb_ptr = get_embed_row_cached(model, tok);
    hrx_hal_host_write_t writes[2] = {
        {b_emb_1, emb_ptr, 2048 * sizeof(float)},
        {b_pos, &pos, sizeof(pos)},
    };
    int32_t did = -1;
    double io_us = 0.0;
    hrx_hal_cmdbuf_t* dcb = (use_two_tier_dv && active_dv_tier == 1 && draft_cmd_t1) ? draft_cmd_t1 : draft_cmd;
    if (hrx_hal_cmdbuf_execute_io(rt, dcb, writes, 2,
                                  b_draft_id, &did, sizeof(did),
                                  &io_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL draft_mtp_one execute_io: %s\n", err);
      std::exit(1);
    }
    if (!draft_vocab_map.empty() && did >= 0 && (size_t)did < draft_vocab_map.size()) {
      did = draft_vocab_map[(size_t)did];
    }
    if (out_gpu_us) *out_gpu_us = io_us;
    return did;
  }

  void verify_t4_batch(GgufFile& model, GgufFile& ngram, uint64_t ngram_data_off,
                       const std::vector<int32_t>& tokens, int32_t pos, const int32_t prev_base[2],
                       std::vector<int32_t>& preds_out, double& out_gpu_us) {
    char err[512] = {};
    static std::vector<float> emb_t4(4 * 2048);
    static std::vector<float> r_t4(4 * 8192);
    static std::vector<float> ple_t4(4 * 2048);
    if (use_bcast_norm_t4) {
      for (int t = 0; t < 4; ++t) {
        const float* emb_ptr = get_embed_row_cached(model, tokens[t]);
        std::memcpy(emb_t4.data() + (size_t)t * 2048, emb_ptr, 2048 * sizeof(float));
      }
    } else {
      for (int t = 0; t < 4; ++t) {
        const float* emb_ptr = get_embed_row_cached(model, tokens[t]);
        float* rdst = r_t4.data() + (size_t)t * 8192;
        for (int c = 0; c < 4; ++c) std::memcpy(rdst + c * 2048, emb_ptr, 2048 * sizeof(float));
      }
    }
    compute_ple_rows_t4(model, ngram, ngram_data_off, tokens.data(), prev_base, ple_t4.data());
    hrx_hal_host_write_t writes[3] = {
        use_bcast_norm_t4
            ? hrx_hal_host_write_t{b_emb_t4, emb_t4.data(), emb_t4.size() * sizeof(float)}
            : hrx_hal_host_write_t{b_R_t4, r_t4.data(), r_t4.size() * sizeof(float)},
        {b_ple_emb_t4, ple_t4.data(), ple_t4.size() * sizeof(float)},
        {b_pos, &pos, sizeof(pos)},
    };
    preds_out.resize(4);
    if (hrx_hal_cmdbuf_execute_io(rt, verify_t4_cmd, writes, 3,
                                  b_pred4, preds_out.data(), 4 * sizeof(int32_t),
                                  &out_gpu_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL verify_t4_batch execute_io: %s\n", err);
      std::exit(1);
    }
  }

  void commit_t4_full(GgufFile& model, int32_t last_draft_tok, int32_t pos_after_last_draft, double& out_gpu_us) {
    pf_d0_valid = false;
    char err[512] = {};
    int32_t n_acc = 4;
    const float* emb_ptr = get_embed_row_cached(model, last_draft_tok);
    hrx_hal_host_write_t writes[3] = {
        {b_n_acc, &n_acc, sizeof(n_acc)},
        {b_emb_1, emb_ptr, 2048 * sizeof(float)},
        {b_pos, &pos_after_last_draft, sizeof(pos_after_last_draft)},
    };
    if (hrx_hal_cmdbuf_execute_io(rt, commit_t4_full_cmd, writes, 3,
                                  nullptr, nullptr, 0, &out_gpu_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL commit_t4_full execute_io: %s\n", err);
      std::exit(1);
    }
  }

  void commit_t4_and_draft0(GgufFile& model, int32_t n_acc, int32_t next_tok, int32_t next_pos, double& out_gpu_us) {
    pf_d0_valid = false;
    char err[512] = {};
    const float* emb_ptr = get_embed_row_cached(model, next_tok);
    hrx_hal_host_write_t writes[3] = {
        {b_n_acc, &n_acc, sizeof(n_acc)},
        {b_emb_1, emb_ptr, 2048 * sizeof(float)},
        {b_pos, &next_pos, sizeof(next_pos)},
    };
    int32_t did = -1;
    if (hrx_hal_cmdbuf_execute_io(rt, commit_t4_draft0_cmd, writes, 3,
                                  b_draft_id, &did, sizeof(did),
                                  &out_gpu_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL commit_t4_and_draft0 execute_io: %s\n", err);
      std::exit(1);
    }
    if (!draft_vocab_map.empty() && did >= 0 && (size_t)did < draft_vocab_map.size()) {
      did = draft_vocab_map[(size_t)did];
    }
    pf_d0_valid = true;
    pf_d0_in_tok = next_tok;
    pf_d0_pos = next_pos;
    pf_d0_out_tok = did;
  }

  void commit_t4_exact(int32_t n_acc, double& out_gpu_us) {
    pf_d0_valid = false;
    char err[512] = {};
    hrx_hal_host_write_t w = {b_n_acc, &n_acc, sizeof(n_acc)};
    if (hrx_hal_cmdbuf_execute_io(rt, commit_t4_cmd, &w, 1,
                                  nullptr, nullptr, 0, &out_gpu_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL commit_t4_exact execute_io: %s\n", err);
      std::exit(1);
    }
  }

  // Host-side zero-copy mmap PLE (Q8_0 or IQ4_NL auto-detected!) + token_embd read & upload
  const uint8_t* model_mmap = nullptr;
  const uint8_t* ngram_mmap = nullptr;
  uint32_t ngram_type = GGML_Q8_0;
#ifdef _WIN32
  HANDLE h_mfile = INVALID_HANDLE_VALUE, h_mmap = nullptr;
  HANDLE h_nfile = INVALID_HANDLE_VALUE, h_nmap = nullptr;
  void init_mmap(const std::string& mp, const std::string& np, uint64_t ngram_file_size = 0) {
    // Auto-enable ngram mmap when ngram fits comfortably within 45% of physical RAM
    // (explicit STRATA_HRX_MMAP=0/1 always takes precedence).
    const char* em = std::getenv("STRATA_HRX_MMAP");
    int mode = -1;
    if (em && em[0] != '\0') mode = (std::string(em) == "1") ? 1 : 0;
    uint64_t phys_ram = 0ULL;
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) phys_ram = (uint64_t)ms.ullTotalPhys;
    bool auto_on = (phys_ram > 0ULL && ngram_file_size > 0ULL &&
                    ngram_file_size <= (phys_ram * 45ULL) / 100ULL);
    bool do_ngram = (mode == 1) || (mode == -1 && auto_on);
    bool do_model = (mode == 1) || (mode == -1 && auto_on);
    if (!do_ngram && !do_model) {
      std::printf("[IO] direct fread mode (ngram type=%s, id=%u, size=%.2f GiB, ram=%.2f GiB)\n",
                  ggml_type_name(ngram_type), ngram_type,
                  (double)ngram_file_size / (1024.0 * 1024.0 * 1024.0),
                  (double)phys_ram / (1024.0 * 1024.0 * 1024.0));
      return;
    }
    if (do_model) {
      std::wstring wmp = utf8_to_wide(mp);
      h_mfile = CreateFileW(wmp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
      if (h_mfile != INVALID_HANDLE_VALUE) {
        h_mmap = CreateFileMappingW(h_mfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (h_mmap) model_mmap = (const uint8_t*)MapViewOfFile(h_mmap, FILE_MAP_READ, 0, 0, 0);
      }
    }
    if (do_ngram) {
      std::wstring wnp = utf8_to_wide(np);
      h_nfile = CreateFileW(wnp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
      if (h_nfile != INVALID_HANDLE_VALUE) {
        h_nmap = CreateFileMappingW(h_nfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (h_nmap) ngram_mmap = (const uint8_t*)MapViewOfFile(h_nmap, FILE_MAP_READ, 0, 0, 0);
      }
    }
    std::printf("[MMAP] model=%s, ngram=%s (type=%s, id=%u, mode=%s, ngram=%.2f GiB, ram=%.2f GiB)\n",
                model_mmap ? "OK" : "FALLBACK", ngram_mmap ? "OK" : "FALLBACK",
                ggml_type_name(ngram_type), ngram_type,
                (mode == -1) ? "auto" : "env",
                (double)ngram_file_size / (1024.0 * 1024.0 * 1024.0),
                (double)phys_ram / (1024.0 * 1024.0 * 1024.0));
  }
  void close_mmap() {
    if (model_mmap) { UnmapViewOfFile(model_mmap); model_mmap = nullptr; }
    if (h_mmap) { CloseHandle(h_mmap); h_mmap = nullptr; }
    if (h_mfile != INVALID_HANDLE_VALUE) { CloseHandle(h_mfile); h_mfile = INVALID_HANDLE_VALUE; }
    if (ngram_mmap) { UnmapViewOfFile(ngram_mmap); ngram_mmap = nullptr; }
    if (h_nmap) { CloseHandle(h_nmap); h_nmap = nullptr; }
    if (h_nfile != INVALID_HANDLE_VALUE) { CloseHandle(h_nfile); h_nfile = INVALID_HANDLE_VALUE; }
  }
#else
  int fd_mfile = -1, fd_nfile = -1;
  size_t model_mmap_sz = 0, ngram_mmap_sz = 0;
  static const uint8_t* posix_mmap_ro(const std::string& path, int& out_fd, size_t& out_sz) {
    out_fd = -1;
    out_sz = 0;
    if (path.empty()) return nullptr;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      return nullptr;
    }
    size_t sz = (size_t)st.st_size;
    void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
      ::close(fd);
      return nullptr;
    }
    (void)::madvise(ptr, sz, MADV_RANDOM);
    out_fd = fd;
    out_sz = sz;
    return (const uint8_t*)ptr;
  }
  void init_mmap(const std::string& mp, const std::string& np, uint64_t ngram_file_size = 0) {
    // Auto-enable ngram mmap when ngram fits comfortably within 45% of physical RAM
    // (explicit STRATA_HRX_MMAP=0/1 always takes precedence).
    const char* em = std::getenv("STRATA_HRX_MMAP");
    int mode = -1;
    if (em && em[0] != '\0') mode = (std::string(em) == "1") ? 1 : 0;
    uint64_t phys_ram = 0ULL;
    long pages = ::sysconf(_SC_PHYS_PAGES);
    long psize = ::sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) phys_ram = (uint64_t)pages * (uint64_t)psize;
    bool auto_on = (phys_ram > 0ULL && ngram_file_size > 0ULL &&
                    ngram_file_size <= (phys_ram * 45ULL) / 100ULL);
    bool do_mmap = (mode == 1) || (mode == -1 && auto_on);
    if (!do_mmap) {
      std::printf("[IO] direct fread mode (ngram type=%s, id=%u, size=%.2f GiB, ram=%.2f GiB)\n",
                  ggml_type_name(ngram_type), ngram_type,
                  (double)ngram_file_size / (1024.0 * 1024.0 * 1024.0),
                  (double)phys_ram / (1024.0 * 1024.0 * 1024.0));
      return;
    }
    model_mmap = posix_mmap_ro(mp, fd_mfile, model_mmap_sz);
    ngram_mmap = posix_mmap_ro(np, fd_nfile, ngram_mmap_sz);
    std::printf("[MMAP] model=%s, ngram=%s (type=%s, id=%u, mode=%s, posix madvise=RANDOM)\n",
                model_mmap ? "OK" : "FALLBACK", ngram_mmap ? "OK" : "FALLBACK",
                ggml_type_name(ngram_type), ngram_type,
                (mode == -1) ? "auto" : "env");
  }
  void close_mmap() {
    if (model_mmap) {
      (void)::madvise((void*)model_mmap, model_mmap_sz, MADV_DONTNEED);
      ::munmap((void*)model_mmap, model_mmap_sz);
      model_mmap = nullptr;
      model_mmap_sz = 0;
    }
    if (fd_mfile >= 0) { ::close(fd_mfile); fd_mfile = -1; }
    if (ngram_mmap) {
      (void)::madvise((void*)ngram_mmap, ngram_mmap_sz, MADV_DONTNEED);
      ::munmap((void*)ngram_mmap, ngram_mmap_sz);
      ngram_mmap = nullptr;
      ngram_mmap_sz = 0;
    }
    if (fd_nfile >= 0) { ::close(fd_nfile); fd_nfile = -1; }
  }
#endif

  void prepare_token_inputs(GgufFile& model, GgufFile& ngram, uint64_t ngram_data_off,
                            int32_t tok, int32_t prev[2], float r_host[4 * 2048], float ple_emb[2048]) {
    // 1. Read token_embd[tok] via unified multi-type decoder and broadcast to R[4, 2048]
    float emb_f32[2048];
    read_embed_row(model, tok, emb_f32);
    for (int d = 0; d < 2048; ++d) {
      float v = emb_f32[d];
      r_host[0 * 2048 + d] = v;
      r_host[1 * 2048 + d] = v;
      r_host[2 * 2048 + d] = v;
      r_host[3 * 2048 + d] = v;
    }

    // 2. Compute PLE 16 ngram rows (exact PleHash::rows semantics) & dequant Q8_0 (136 B) or IQ4_NL (72 B)!
    int32_t hist3[3] = {prev[0], prev[1], tok};
    int64_t sh[3];
    for (int s = 0; s < 3; ++s) {
      bool ok = true;
      for (int q = 2 - s; q < 2; ++q) {
        if (hist3[q] == model.ple_eos) { ok = false; break; }
      }
      sh[s] = ok ? (int64_t)hist3[2 - s] : (int64_t)model.ple_eos;
    }
    uint32_t rows16[16];
    for (int g = 2; g <= 3; ++g) {
      uint64_t mixed = (uint64_t)sh[0] * model.ple_mult[0];
      for (int k = 1; k < g; ++k) mixed ^= (uint64_t)sh[k] * model.ple_mult[k];
      for (int hh = 0; hh < 8; ++hh) {
        int head = (g - 2) * 8 + hh;
        if (model.ple_vocab[head] == 0) {
          std::fprintf(stderr, "FATAL PLE head %d has zero vocab size\n", head);
          std::exit(1);
        }
        rows16[head] = (uint32_t)(mixed % model.ple_vocab[head] + model.ple_offsets[head]);
      }
    }
    const uint64_t row_bytes = (ngram_type == GGML_IQ4_NL) ? 72ULL : 136ULL;
    uint8_t row_buf[136];
    for (int h = 0; h < 16; ++h) {
      uint64_t fpos = ngram_data_off + (uint64_t)rows16[h] * row_bytes;
      uint64_t fend = 0;
      if (add_u64_overflow(fpos, row_bytes, fend) || fend > ngram.file_size) {
        std::fprintf(stderr, "FATAL PLE row out of ngram bounds (head=%d row=%u)\n", h, rows16[h]);
        std::exit(1);
      }
      const uint8_t* src = nullptr;
      if (ngram_mmap) {
        src = ngram_mmap + fpos;
      } else {
        if (hrx_fseek64(ngram.fp, (int64_t)fpos, SEEK_SET) != 0 ||
            std::fread(row_buf, 1, (size_t)row_bytes, ngram.fp) != (size_t)row_bytes) {
          std::fprintf(stderr, "FATAL PLE fread failed (head=%d row=%u)\n", h, rows16[h]);
          std::exit(1);
        }
        src = row_buf;
      }
      float* dst = ple_emb + h * 128;
      if (ngram_type == GGML_IQ4_NL) {
        for (int b = 0; b < 4; ++b) {
          uint16_t dh = 0;
          std::memcpy(&dh, src + b * 18, 2);
          float d = fp16_to_f32(dh);
          const uint8_t* qs = src + b * 18 + 2;
          for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            dst[b * 32 + j] = d * (float)kValuesIq4nlI8[q & 15];
            dst[b * 32 + j + 16] = d * (float)kValuesIq4nlI8[q >> 4];
          }
        }
      } else {
        for (int b = 0; b < 4; ++b) {
          uint16_t dh = 0;
          std::memcpy(&dh, src + b * 34, 2);
          float d = fp16_to_f32(dh);
          const int8_t* qs = (const int8_t*)(src + b * 34 + 2);
          for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * (float)qs[j];
        }
      }
    }
    prev[0] = prev[1];
    prev[1] = tok;
  }

  bool can_use_gpu_topk(int vocab_size, int top_k) const {
    const char* etk = std::getenv("STRATA_HRX_GPU_TOPK");
    if (!etk || std::atoi(etk) == 0) return false;
    auto oit = wmeta.find("output.weight");
    if (oit == wmeta.end() || oit->second.dims.size() < 2) return false;
    const int out_v = (int)oit->second.dims[1];
    return step_cmd && use_reusable_cmd && !use_moe_staging &&
           step_items.size() >= 2 &&
           kernel_sym.find(step_items[step_items.size() - 2].kernel) != kernel_sym.end() &&
           kernel_sym.at(step_items[step_items.size() - 2].kernel) == "argmax_stage1_f32" &&
           kernel_sym.find(step_items[step_items.size() - 1].kernel) != kernel_sym.end() &&
           kernel_sym.at(step_items[step_items.size() - 1].kernel) == "argmax_stage2_f32" &&
           top_k > 0 && top_k <= kGpuTopkMaxK && top_k < vocab_size &&
           top_k < out_v && vocab_size <= out_v;
  }

  void ensure_step_topk_cmd() {
    if (step_topk_cmd || !step_cmd || !use_reusable_cmd || use_moe_staging || step_items.size() < 2) return;
    if (!b_topk_s1_val) {
      b_topk_s1_val = alloc_buf((size_t)kGpuTopkGroups * (size_t)kGpuTopkMaxK * 4ULL, false);
      b_topk_s1_idx = alloc_buf((size_t)kGpuTopkGroups * (size_t)kGpuTopkMaxK * 4ULL, false);
      b_topk_out = alloc_buf((size_t)kGpuTopkMaxK * sizeof(TopKPair), false);
      b_topk_k = alloc_buf(4, true);
      uploaded_topk_k = 0;
    }
    const uint64_t out_v = wmeta.at("output.weight").dims[1];
    step_topk_items.assign(step_items.begin(), step_items.end() - 2);
    std::ostringstream tkc;
    tkc << "config.def @dk.vocab = " << out_v << " : index\n"
        << "config.def @dk.groups = " << kGpuTopkGroups << " : index\n"
        << "config.def @dk.max_k = " << kGpuTopkMaxK << " : index\n";
    push(step_topk_items, get_kernel("dense_decode_topk_gfx12.loom", tkc.str(), "dk_topk_stage1_f32"),
         {b_logits, b_topk_s1_val, b_topk_s1_idx, b_topk_k});
    push(step_topk_items, get_kernel("dense_decode_topk_gfx12.loom", tkc.str(), "dk_topk_stage2_f32"),
         {b_topk_s1_val, b_topk_s1_idx, b_topk_out, b_topk_k});
    double rtk = 0.0;
    step_topk_cmd = compile_graph_minbar(step_topk_items, step_topk_descs, "STEP-TOPK", rtk);
  }

  int32_t forward_token_topk(GgufFile& model, GgufFile& ngram, uint64_t ngram_data_off,
                             int32_t tok, int32_t pos, int32_t prev[2],
                             int vocab_size, float temperature, float top_p, int top_k,
                             std::mt19937_64& rng,
                             double* out_host_us = nullptr, double* out_gpu_us = nullptr) {
    ensure_step_topk_cmd();
    if (!step_topk_cmd || !can_use_gpu_topk(vocab_size, top_k)) {
      int32_t out_id = forward_token(model, ngram, ngram_data_off, tok, pos, prev, out_host_us, out_gpu_us, false);
      if (temperature > 0.0f) return sample_from_last_logits(vocab_size, temperature, top_p, top_k, rng);
      return out_id;
    }
    char err[512] = {};
    double th0 = now_ms();
    if (uploaded_topk_k != top_k) {
      int32_t kv = top_k;
      if (hrx_hal_buffer_upload(rt, b_topk_k, &kv, sizeof(kv), err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL forward_token_topk upload b_topk_k: %s\n", err);
        std::exit(1);
      }
      uploaded_topk_k = top_k;
    }
    float r_host[4 * 2048];
    float ple_emb[2048];
    prepare_token_inputs(model, ngram, ngram_data_off, tok, prev, r_host, ple_emb);
    hrx_hal_host_write_t writes[3] = {
        {b_R, r_host, sizeof(r_host)},
        {b_ple_emb, ple_emb, sizeof(ple_emb)},
        {b_pos, &pos, sizeof(pos)},
    };
    double io_us = 0.0;
    if (hrx_hal_cmdbuf_execute_io(rt, step_topk_cmd, writes, 3,
                                  b_topk_out, io_topk_out.data(),
                                  (size_t)top_k * sizeof(TopKPair),
                                  &io_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL forward_token_topk execute_io: %s\n", err);
      std::exit(1);
    }
    note_hyb_steps(1);
    double th1 = now_ms();
    double cpu_us = (th1 - th0) * 1000.0 - io_us;
    if (out_host_us) *out_host_us = (cpu_us > 0.0) ? cpu_us : 0.0;
    if (out_gpu_us) *out_gpu_us = io_us;

    const int v_lim = std::max(1, std::min(vocab_size, 248320));
    auto& cand = sample_cand_buf;
    cand.clear();
    int32_t fallback_id = 0;
    for (int i = 0; i < top_k; ++i) {
      const TopKPair& p = io_topk_out[(size_t)i];
      if (p.id < 0 || p.id >= v_lim || !std::isfinite(p.val)) break;
      if (cand.empty()) fallback_id = p.id;
      cand.emplace_back(p.val, p.id);
    }
    return sample_from_sorted_cand(cand, fallback_id, temperature, top_p, rng);
  }

  int32_t forward_token(GgufFile& model, GgufFile& ngram, uint64_t ngram_data_off,
                        int32_t tok, int32_t pos, int32_t prev[2],
                        double* out_host_us, double* out_gpu_us, bool debug_layers = false) {
    char err[512] = {};
    double th0 = now_ms();

    float r_host[4 * 2048];
    float ple_emb[2048];
    prepare_token_inputs(model, ngram, ngram_data_off, tok, prev, r_host, ple_emb);

    // 3. Fast path: upload R/ple_emb/pos + execute step_cmd + download b_out_id in ONE submission.
    if (!debug_layers && !use_moe_staging && use_reusable_cmd) {
      hrx_hal_host_write_t writes[3] = {
          {b_R, r_host, sizeof(r_host)},
          {b_ple_emb, ple_emb, sizeof(ple_emb)},
          {b_pos, &pos, sizeof(pos)},
      };
      int32_t out_id = -1;
      double io_us = 0.0;
      if (hrx_hal_cmdbuf_execute_io(rt, step_cmd, writes, 3,
                                    b_out_id, &out_id, sizeof(out_id),
                                    &io_us, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL forward_token execute_io: %s\n", err);
        std::exit(1);
      }
      note_hyb_steps(1);
      double th1 = now_ms();
      double cpu_us = (th1 - th0) * 1000.0 - io_us;
      if (out_host_us) *out_host_us = (cpu_us > 0.0) ? cpu_us : 0.0;
      if (out_gpu_us) *out_gpu_us = io_us;
      return out_id;
    }

    // Fallback: Upload R, ple_emb, pos separately
    if (hrx_hal_buffer_upload(rt, b_R, r_host, sizeof(r_host), err, sizeof(err)) != 0 ||
        hrx_hal_buffer_upload(rt, b_ple_emb, ple_emb, sizeof(ple_emb), err, sizeof(err)) != 0 ||
        hrx_hal_buffer_upload(rt, b_pos, &pos, sizeof(pos), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL forward_token upload R/ple/pos: %s\n", err);
      std::exit(1);
    }
    double th1 = now_ms();
    if (out_host_us) *out_host_us = (th1 - th0) * 1000.0;

    // 4. Execute GPU 40-layer command buffer
    double gpu_us = 0.0;
    if (debug_layers) {
      // Run layer-by-layer and dump R L2 norm for debugging
      std::vector<float> rtmp(8192);
      for (int l = 0; l < 40; ++l) {
        std::vector<DispatchItem> li;
        build_layer_dispatches(li, l);
        std::vector<hrx_hal_dispatch_desc_t> ld(li.size());
        for (size_t i = 0; i < li.size(); ++i) {
          ld[i] = {li[i].kernel, li[i].bufs.data(), li[i].bufs.size(), 0, 0, 0, 0};
        }
        double ru = 0, eu = 0;
        if (hrx_hal_run_command_buffer(rt, ld.data(), ld.size(), 1, &ru, &eu, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL debug layer %d: %s\n", l, err);
          std::exit(1);
        }
        gpu_us += eu;
        if (l == 0 || l == 1 || l == 3 || l == 10 || l == 39) {
          if (hrx_hal_buffer_download(rt, b_R, rtmp.data(), 8192 * 4, err, sizeof(err)) != 0) {
            std::fprintf(stderr, "FATAL debug download b_R layer %d: %s\n", l, err);
            std::exit(1);
          }
          double l2 = 0; int nans = 0;
          for (float v : rtmp) { if (!std::isfinite(v)) nans++; else l2 += (double)v * v; }
          std::printf("  [DBG pos=%d blk.%02d] R_l2=%.4f nans=%d r0=%.4f\n", pos, l, std::sqrt(l2), nans, rtmp[0]);
        }
      }
      // Run final head
      std::vector<DispatchItem> fi;
      auto* k_hc_norm = get_kernel("qwen4_layer_ops.loom", "", "hc_rmsnorm_f32");
      auto* k_hc_down_only = get_kernel("qwen4_layer_ops.loom", "", "hc_down_silu_only_f32");
      auto* k_hc_mix = get_kernel("qwen4_layer_ops.loom", "", "hc_mix_f32");
      push(fi, k_hc_norm, {b_R, weights.at("output_hc_norm.weight"), b_xn});
      emit_dense_gemv(fi, "output_hc_down.weight", b_xn, b_hc_v);
      push(fi, k_hc_down_only, {b_hc_v, b_hc_lo});
      emit_dense_gemv(fi, "output_hc_up.weight", b_hc_lo, b_hc_up);
      push(fi, k_hc_mix, {b_xn, b_hc_up, b_mixed});
      emit_dense_gemv(fi, "output.weight", b_mixed, b_logits);
      push(fi, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage1_f32"), {b_logits, b_arg_val, b_arg_idx});
      push(fi, get_kernel("qwen4_layer_ops.loom", "", "argmax_stage2_f32"), {b_arg_val, b_arg_idx, b_out_id});
      std::vector<hrx_hal_dispatch_desc_t> fd(fi.size());
      for (size_t i = 0; i < fi.size(); ++i) fd[i] = {fi[i].kernel, fi[i].bufs.data(), fi[i].bufs.size(), 0, 0, 0, 0};
      double ru = 0, eu = 0;
      hrx_hal_run_command_buffer(rt, fd.data(), fd.size(), 1, &ru, &eu, err, sizeof(err));
      gpu_us += eu;
    } else if (use_moe_staging) {
      int32_t topk_h[8] = {};
      double u = 0.0;
      for (auto& st : moe_stg_steps) {
        if (hrx_hal_cmdbuf_execute(rt, st.pre_cmd, &u, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL moe pre_cmd layer %d: %s\n", st.layer, err);
          std::exit(1);
        }
        gpu_us += u;
        if (hrx_hal_buffer_download(rt, b_topk_ids, topk_h, sizeof(topk_h), err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL topk download layer %d: %s\n", st.layer, err);
          std::exit(1);
        }
        const auto& mh = moe_host[st.layer];
        int32_t max_e = (mh.n_exp > 0) ? (int32_t)(mh.n_exp - 1) : 0;
        const int pl = use_moe_slru ? stg_layer_to_pool[st.layer] : -1;
        if (pl >= 0) {
          int32_t eids[8] = {};
          int32_t uniq_eid[8] = {};
          int32_t uniq_slot[8] = {};
          int n_uniq = 0;
          for (int e = 0; e < 8; ++e) {
            int32_t eid = std::max(0, std::min(max_e, topk_h[e]));
            eids[e] = eid;
            bool seen = false;
            for (int u = 0; u < n_uniq; ++u) {
              if (uniq_eid[u] == eid) { seen = true; break; }
            }
            if (!seen) { uniq_eid[n_uniq] = eid; uniq_slot[n_uniq] = -1; n_uniq++; }
          }
          // Pass 1: touch all unique experts and pin hits so admit() cannot self-evict them.
          for (int u = 0; u < n_uniq; ++u) {
            auto hit_slot = moe_slru_cache.touch(pl, uniq_eid[u]);
            if (hit_slot.has_value()) {
              uniq_slot[u] = *hit_slot;
              moe_slru_cache.pin_slot(*hit_slot);
              moe_slru_dma_skips++;
            }
          }
          const int32_t base_off = moe_slru_cache.layer_slot_offset(pl);
          // Pass 2: admit misses, pin, and DMA only missed experts.
          for (int u = 0; u < n_uniq; ++u) {
            if (uniq_slot[u] >= 0) continue;
            auto ar = moe_slru_cache.admit(pl, uniq_eid[u]);
            if (ar.slot_id < 0) {
              std::fprintf(stderr, "FATAL moe SLRU admit failed layer %d eid %d\n", st.layer, uniq_eid[u]);
              std::exit(1);
            }
            uniq_slot[u] = ar.slot_id;
            moe_slru_cache.pin_slot(ar.slot_id);
            const size_t lslot = (size_t)(ar.slot_id - base_off);
            const size_t eid = (size_t)uniq_eid[u];
            if (hrx_hal_buffer_upload_slice(rt, b_moe_stg_gate[st.layer], lslot * mh.exp_bytes_gu,
                                            mh.gate.data() + eid * mh.exp_bytes_gu, mh.exp_bytes_gu, err, sizeof(err)) != 0 ||
                hrx_hal_buffer_upload_slice(rt, b_moe_stg_up[st.layer], lslot * mh.exp_bytes_gu,
                                            mh.up.data() + eid * mh.exp_bytes_gu, mh.exp_bytes_gu, err, sizeof(err)) != 0 ||
                hrx_hal_buffer_upload_slice(rt, b_moe_stg_down[st.layer], lslot * mh.exp_bytes_dn,
                                            mh.down.data() + eid * mh.exp_bytes_dn, mh.exp_bytes_dn, err, sizeof(err)) != 0) {
              std::fprintf(stderr, "FATAL moe SLRU upload layer %d eid=%zu lslot=%zu: %s\n", st.layer, eid, lslot, err);
              std::exit(1);
            }
            moe_slru_dma_uploads++;
          }
          int32_t slot_ids_stg[8] = {};
          for (int e = 0; e < 8; ++e) {
            for (int u = 0; u < n_uniq; ++u) {
              if (uniq_eid[u] == eids[e]) { slot_ids_stg[e] = uniq_slot[u] - base_off; break; }
            }
          }
          if (hrx_hal_buffer_upload(rt, b_topk_ids_0_7, slot_ids_stg, sizeof(slot_ids_stg), err, sizeof(err)) != 0) {
            std::fprintf(stderr, "FATAL moe SLRU upload slot_ids layer %d: %s\n", st.layer, err);
            std::exit(1);
          }
          if (hrx_hal_cmdbuf_execute(rt, st.moe_cmd, &u, err, sizeof(err)) != 0) {
            std::fprintf(stderr, "FATAL moe_cmd layer %d: %s\n", st.layer, err);
            std::exit(1);
          }
          for (int u = 0; u < n_uniq; ++u) moe_slru_cache.unpin_slot(uniq_slot[u]);
          gpu_us += u;
          continue;
        }
        for (int e = 0; e < 8; ++e) {
          int32_t eid = std::max(0, std::min(max_e, topk_h[e]));
          if (hrx_hal_buffer_upload_slice(rt, b_moe_stg_gate[st.layer], (size_t)e * mh.exp_bytes_gu,
                                          mh.gate.data() + (size_t)eid * mh.exp_bytes_gu, mh.exp_bytes_gu, err, sizeof(err)) != 0 ||
              hrx_hal_buffer_upload_slice(rt, b_moe_stg_up[st.layer], (size_t)e * mh.exp_bytes_gu,
                                          mh.up.data() + (size_t)eid * mh.exp_bytes_gu, mh.exp_bytes_gu, err, sizeof(err)) != 0 ||
              hrx_hal_buffer_upload_slice(rt, b_moe_stg_down[st.layer], (size_t)e * mh.exp_bytes_dn,
                                          mh.down.data() + (size_t)eid * mh.exp_bytes_dn, mh.exp_bytes_dn, err, sizeof(err)) != 0) {
            std::fprintf(stderr, "FATAL moe staging upload layer %d expert %d (eid=%d): %s\n", st.layer, e, eid, err);
            std::exit(1);
          }
        }
        if (hrx_hal_cmdbuf_execute(rt, st.moe_cmd, &u, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL moe_cmd layer %d: %s\n", st.layer, err);
          std::exit(1);
        }
        gpu_us += u;
      }
      if (hrx_hal_cmdbuf_execute(rt, moe_tail_cmd, &u, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL moe_tail_cmd: %s\n", err);
        std::exit(1);
      }
      gpu_us += u;
    } else if (use_reusable_cmd) {
      if (hrx_hal_cmdbuf_execute(rt, step_cmd, &gpu_us, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL cmdbuf_execute: %s\n", err);
        std::exit(1);
      }
    } else {
      double rec_us = 0.0;
      if (hrx_hal_run_command_buffer(rt, step_descs.data(), step_descs.size(), 1, &rec_us, &gpu_us, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL run_cmdbuf: %s\n", err);
        std::exit(1);
      }
    }
    if (out_gpu_us) *out_gpu_us = gpu_us;

    note_hyb_steps(1);

    int32_t out_id = -1;
    if (hrx_hal_buffer_download(rt, b_out_id, &out_id, sizeof(out_id), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL forward_token download b_out_id: %s\n", err);
      std::exit(1);
    }
    return out_id;
  }

  int32_t sample_from_sorted_cand(const std::vector<std::pair<float, int32_t>>& cand,
                                  int32_t fallback_id, float temperature, float top_p,
                                  std::mt19937_64& rng) {
    if (cand.empty()) return fallback_id;
    float eff_top_p = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    double inv_t = 1.0 / (double)temperature;
    double top_l = (double)cand[0].first;
    auto& weights = sample_w_buf;
    weights.resize(cand.size());
    double sum_w = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
      double w = std::exp(((double)cand[i].first - top_l) * inv_t);
      weights[i] = w;
      sum_w += w;
    }
    if (!(sum_w > 0.0) || !std::isfinite(sum_w)) return fallback_id;

    size_t keep = cand.size();
    if (eff_top_p < 1.0f) {
      double cum = 0.0;
      for (size_t i = 0; i < cand.size(); ++i) {
        cum += weights[i] / sum_w;
        if (cum >= (double)eff_top_p) {
          keep = i + 1;
          break;
        }
      }
    }
    double kept_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) kept_sum += weights[i];
    if (!(kept_sum > 0.0)) return cand[0].second;

    std::uniform_real_distribution<double> dist(0.0, kept_sum);
    double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
      acc += weights[i];
      if (r <= acc) return cand[i].second;
    }
    return cand[keep - 1].second;
  }

  // Host-side top_k / top_p (nucleus) sampling from b_logits (used when temperature > 0 on T=1 path).
  int32_t sample_from_last_logits(int vocab_size, float temperature, float top_p, int top_k,
                                  std::mt19937_64& rng) {
    char err[512] = {};
    int v = std::max(1, std::min(vocab_size, 248320));
    auto& logits = sample_logits_buf;
    logits.resize((size_t)v);
    if (hrx_hal_buffer_download(rt, b_logits, logits.data(), logits.size() * sizeof(float), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL sample_from_last_logits download: %s\n", err);
      std::exit(1);
    }
    if (temperature <= 0.0f) {
      int32_t best_id = 0;
      float best_val = -1e38f;
      for (int i = 0; i < v; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > best_val) {
          best_val = logits[i];
          best_id = i;
        }
      }
      return best_id;
    }

    float max_logit = -1e38f;
    int32_t argmax_id = -1;
    for (int i = 0; i < v; ++i) {
      float val = logits[i];
      if (std::isfinite(val) && val > max_logit) {
        max_logit = val;
        argmax_id = i;
      }
    }
    if (argmax_id < 0) return 0;

    auto& cand = sample_cand_buf;
    cand.clear();
    if (top_k > 0 && top_k < v) {
      auto& idx = sample_idx_buf;
      idx.resize((size_t)v);
      for (int i = 0; i < v; ++i) idx[(size_t)i] = i;
      auto cmp = [&](int32_t a, int32_t b) {
        float la = std::isfinite(logits[a]) ? logits[a] : -1e38f;
        float lb = std::isfinite(logits[b]) ? logits[b] : -1e38f;
        return la > lb;
      };
      std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), cmp);
      cand.reserve((size_t)top_k);
      for (int i = 0; i < top_k; ++i) {
        int32_t id = idx[(size_t)i];
        if (std::isfinite(logits[id])) cand.emplace_back(logits[id], id);
      }
    } else {
      // Discard numerically negligible logits (< 1e-7 relative weight after temperature scaling)
      float cutoff = max_logit - 16.12f * temperature;
      cand.reserve(256);
      for (int i = 0; i < v; ++i) {
        float val = logits[i];
        if (std::isfinite(val) && val >= cutoff) cand.emplace_back(val, i);
      }
      std::sort(cand.begin(), cand.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
    }
    return sample_from_sorted_cand(cand, argmax_id, temperature, top_p, rng);
  }
};

static std::string resolve_kernel_dir() {
  namespace fs = std::filesystem;
  auto has_kernels = [](const fs::path& d) {
    std::error_code ec;
    return fs::is_directory(d, ec) && fs::is_regular_file(d / "qwen4_layer_ops.loom", ec);
  };
  if (const char* env_kd = std::getenv("STRATA_HRX_KERNEL_DIR")) {
    if (env_kd[0] != '\0') {
      fs::path p(env_kd);
      if (has_kernels(p)) return p.string();
    }
  }
  fs::path exe_dir;
#ifdef _WIN32
  char buf[MAX_PATH * 4] = {};
  DWORD len = GetModuleFileNameA(nullptr, buf, (DWORD)sizeof(buf));
  if (len > 0 && len < sizeof(buf)) exe_dir = fs::path(std::string(buf, len)).parent_path();
#else
  std::error_code ec;
  fs::path self = fs::read_symlink("/proc/self/exe", ec);
  if (!ec) exe_dir = self.parent_path();
#endif
  if (!exe_dir.empty()) {
    if (has_kernels(exe_dir / "kernels")) return (exe_dir / "kernels").string();
    if (has_kernels(exe_dir.parent_path() / "kernels")) return (exe_dir.parent_path() / "kernels").string();
  }
  if (has_kernels(fs::path("kernels"))) return fs::absolute("kernels").string();
  return {};
}

static std::string detect_amdgpu_device_uri() {
  auto run_cmd_capture = [](const std::string& cmd) -> std::string {
#ifdef _WIN32
    FILE* p = _popen(cmd.c_str(), "r");
#else
    FILE* p = popen(cmd.c_str(), "r");
#endif
    if (!p) return {};
    std::string out;
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), p)) out += buf;
#ifdef _WIN32
    int rc = _pclose(p);
#else
    int rc = pclose(p);
#endif
    return (rc == 0) ? out : std::string{};
  };

  auto extract_first_gpu_uri = [](const std::string& json) -> std::string {
    // Parse first endpoint "id": "<32 hex>" from `amdf-info --engine=gpu --format=json`.
    size_t ep_pos = json.find("\"endpoints\"");
    size_t search_from = (ep_pos != std::string::npos) ? ep_pos : 0;
    size_t id_pos = json.find("\"id\"", search_from);
    if (id_pos != std::string::npos) {
      size_t col = json.find(':', id_pos + 4);
      if (col != std::string::npos) {
        size_t q1 = json.find('"', col + 1);
        if (q1 != std::string::npos) {
          size_t q2 = json.find('"', q1 + 1);
          if (q2 != std::string::npos && q2 > q1 + 1) {
            std::string id = json.substr(q1 + 1, q2 - q1 - 1);
            if (id.size() >= 16) return "amdgpu://id/" + id;
          }
        }
      }
    }
    return {};
  };

  std::vector<std::string> candidates;
  if (const char* loom_bin = std::getenv("STRATA_HRX_LOOM_BIN_DIR")) {
    if (loom_bin[0] != '\0') {
      namespace fs = std::filesystem;
      fs::path bdir(loom_bin);
#ifdef _WIN32
      fs::path exe = bdir / "amdf-info.exe";
#else
      fs::path exe = bdir / "amdf-info";
#endif
      std::error_code ec;
      if (fs::is_regular_file(exe, ec)) {
        std::string es = exe.string();
        bool safe_path = (es.find_first_of("\"&|;`$<>()\r\n") == std::string::npos);
        if (safe_path) {
          candidates.push_back("\"" + es + "\" --engine=gpu --format=json");
        }
      }
    }
  }
  candidates.push_back("amdf-info --engine=gpu --format=json");
  for (const auto& cmd : candidates) {
    std::string out = run_cmd_capture(cmd);
    if (!out.empty()) {
      std::string uri = extract_first_gpu_uri(out);
      if (!uri.empty()) return uri;
    }
  }
  return {};
}

static std::string apply_amdgpu_uri_options(const std::string& uri) {
  if (uri.rfind("amdgpu://", 0) != 0) return uri;
  if (uri.find("completion_spin_ns=") != std::string::npos) return uri;
  std::string spin_str;
  if (const char* es = std::getenv("STRATA_HRX_COMPLETION_SPIN_NS")) {
    if (es[0] != '\0') {
      char* endp = nullptr;
      unsigned long long v = std::strtoull(es, &endp, 10);
      if (endp && *endp == '\0') {
        if (v == 0ULL) return uri;
        spin_str = std::to_string(v);
      }
    }
  } else {
#ifdef __linux__
    // Active short spin-wait (0.5 ms) avoids Linux futex/IRQ wakeup jitter on T=1 decode & short prompts
    // while keeping idle CPU at 0% (and device release on --auto-unload drops usage completely).
    spin_str = "500000";
#endif
  }
  if (spin_str.empty()) return uri;
  const char sep = (uri.find('?') == std::string::npos) ? '?' : '&';
  return uri + sep + "completion_spin_ns=" + spin_str;
}

#ifdef __linux__
static bool query_linux_sysfs_vram(uint64_t& out_tot, uint64_t& out_avail) {
  namespace fs = std::filesystem;
  out_tot = 0;
  out_avail = 0;
  std::error_code ec;
  fs::path drm_root("/sys/class/drm");
  if (!fs::is_directory(drm_root, ec)) return false;
  uint64_t best_tot = 0, best_avail = 0;
  auto read_u64 = [](const fs::path& p, uint64_t& val) -> bool {
    std::ifstream ifs(p);
    if (!ifs.is_open()) return false;
    ifs >> val;
    return !ifs.fail();
  };
  for (const auto& entry : fs::directory_iterator(drm_root, ec)) {
    std::string name = entry.path().filename().string();
    if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
    fs::path dev = entry.path() / "device";
    std::ifstream vfs(dev / "vendor");
    std::string vendor;
    if (vfs.is_open()) vfs >> vendor;
    if (vendor != "0x1002") continue;
    uint64_t tot = 0, used = 0;
    if (read_u64(dev / "mem_info_vram_total", tot) && tot > 0 &&
        read_u64(dev / "mem_info_vram_used", used)) {
      uint64_t avail = (tot > used) ? (tot - used) : 0;
      if (tot > best_tot) {
        best_tot = tot;
        best_avail = avail;
      }
    }
  }
  if (best_tot > 0 && best_avail > 0) {
    out_tot = best_tot;
    out_avail = best_avail;
    return true;
  }
  return false;
}
#endif

static uint64_t resolve_vram_budget_bytes(hrx_hal_runtime_t* rt, int budget_mb, FILE* log_fp) {
  if (budget_mb > 0) return (uint64_t)budget_mb * 1024ULL * 1024ULL;
  uint64_t tot = 0, avail = 0;
  char err[256] = {};
  const char* src_tag = "HAL";
  bool ok = (hrx_hal_query_vram_info(rt, &tot, &avail, err, sizeof(err)) == 0 && avail > 0);
#ifdef __linux__
  if (!ok && query_linux_sysfs_vram(tot, avail)) {
    ok = true;
    src_tag = "Linux sysfs";
  }
#endif
  if (ok) {
    uint64_t other_used = 0;
    const bool has_other = (hrx_hal_last_vram_other_used(&other_used) != 0);
#ifdef __linux__
    // Linux KFD has no WDDM display-manager reserve: tighten default margin (384 MiB on >=12 GiB).
    uint64_t margin_mb = (avail >= 12ULL * 1024ULL * 1024ULL * 1024ULL) ? 384ULL : 512ULL;
#else
    // On Windows, when PDH already subtracted other processes' Dedicated VRAM,
    // use 384 MiB for residual WDDM/driver reserve to avoid double-subtracting.
    uint64_t margin_mb = has_other
        ? ((avail >= 12ULL * 1024ULL * 1024ULL * 1024ULL) ? 384ULL : 512ULL)
        : ((avail >= 12ULL * 1024ULL * 1024ULL * 1024ULL) ? 768ULL : 1024ULL);
#endif
    if (const char* em = std::getenv("STRATA_HRX_VRAM_MARGIN_MB")) {
      int v = std::atoi(em);
      if (v >= 128 && v <= 8192) margin_mb = (uint64_t)v;
    }
    const uint64_t kMargin = margin_mb * 1024ULL * 1024ULL;
    uint64_t b = (avail > kMargin) ? (avail - kMargin) : (avail / 2);
    if (log_fp) {
      if (has_other) {
        std::fprintf(log_fp,
                     "[VRAM] %s+DXGI+PDH observed total=%.3f GiB, avail=%.3f GiB (other_procs=%.3f GiB, margin=%llu MiB) -> auto budget=%.3f GiB\n",
                     src_tag, tot / (1024.0 * 1024.0 * 1024.0), avail / (1024.0 * 1024.0 * 1024.0),
                     other_used / (1024.0 * 1024.0 * 1024.0),
                     (unsigned long long)margin_mb, b / (1024.0 * 1024.0 * 1024.0));
      } else {
        std::fprintf(log_fp, "[VRAM] %s observed total=%.3f GiB, avail=%.3f GiB (margin=%llu MiB) -> auto budget=%.3f GiB\n",
                     src_tag, tot / (1024.0 * 1024.0 * 1024.0), avail / (1024.0 * 1024.0 * 1024.0),
                     (unsigned long long)margin_mb, b / (1024.0 * 1024.0 * 1024.0));
      }
    }
    return b;
  }
  uint64_t fallback = 13800ULL * 1024ULL * 1024ULL;
  if (log_fp) {
    std::fprintf(log_fp, "[VRAM] HAL memory query unavailable; using fallback auto budget=%.3f GiB\n",
                 fallback / (1024.0 * 1024.0 * 1024.0));
  }
  return fallback;
}

static bool resolve_use_pf_wmma(hrx_hal_runtime_t* rt, const std::string& mode, FILE* log_fp) {
  char tk[256] = {};
  hrx_hal_runtime_target_key(rt, tk, sizeof(tk));
  bool is_g12 = (hrx_hal_runtime_is_gfx12(rt) != 0);
  bool on = false;
  if (mode == "on") {
    if (!is_g12) {
      std::fprintf(stderr,
                   "[WARN] --prefill-wmma on requested on non-gfx12 target '%s'; falling back to portable DP4A batch.\n",
                   tk[0] ? tk : "unknown");
      on = false;
    } else {
      on = true;
    }
  } else if (mode == "off") {
    on = false;
  } else {
    on = is_g12; // "auto"
  }
  if (log_fp) {
    std::fprintf(log_fp, "[PREFILL] target_key='%s' gfx12=%d wmma_mode=%s -> use_pf_wmma=%s\n",
                 tk[0] ? tk : "unknown", is_g12 ? 1 : 0, mode.c_str(), on ? "ON" : "OFF");
  }
  return on;
}

static int run_dense_transformer(GgufFile& model,
                                 const std::string& model_path,
                                 const std::string& device_uri,
                                 const std::string& kernel_dir,
                                 int max_seq,
                                 int vram_budget_mb,
                                 const std::string& offload_policy,
                                 int prefill_chunk_req,
                                 const std::string& prefill_wmma_mode,
                                 int bench_pp,
                                 int bench_pp_iters,
                                 bool profile_pf,
                                 bool profile_pf_ops,
                                 bool serve_stdio,
                                 FILE* json_fp,
                                 FILE* log_fp,
                                 const std::string& prompt_text,
                                 const std::vector<int32_t>& prompt_ids_in,
                                 bool has_prompt_ids,
                                 int max_tokens,
                                 float temperature,
                                 float top_p,
                                 int top_k,
                                 int64_t seed,
                                 const std::string& json_out,
                                 const std::string& kv_type_str,
                                 const std::string& kv_offload_str,
                                 const std::string& dflash_path,
                                 int dflash_block,
                                 const std::string& dflash_vram_mode_str,
                                 const std::string& suffix_mode,
                                 const std::string& iq_repack_mode,
                                 int prefix_slots,
                                 const std::string& prefix_cache_dir,
                                 const std::string& dump_logits_path,
                                 const std::string& mmproj_path,
                                 const std::vector<std::string>& image_paths,
                                 const std::string& dump_vision_embd_path,
                                 uint32_t image_max_pixels) {
  hrx_hal_runtime_t* rt = nullptr;
  char err[512] = {};
  if (hrx_hal_runtime_create(device_uri.c_str(), &rt, err, sizeof(err)) != 0) {
    std::fprintf(stderr, "FATAL [DT] runtime_create: %s\n", err);
    return 1;
  }

  strata::dt::DenseConfig dc;
  dc.arch = model.arch;
  dc.n_layer = model.meta_n_layer;
  dc.n_embd = model.meta_n_embd;
  dc.n_ff = model.meta_n_ff;
  dc.n_ff_per_layer = model.meta_n_ff_per_layer;
  dc.n_head = model.meta_n_head;
  dc.n_head_kv = model.meta_n_head_kv > 0 ? model.meta_n_head_kv : model.meta_n_head;
  dc.n_head_kv_per_layer = model.meta_n_head_kv_per_layer;
  dc.head_dim = model.meta_key_len > 0 ? model.meta_key_len : (dc.n_head > 0 ? dc.n_embd / dc.n_head : 0);
  dc.head_dim_swa = model.meta_key_len_swa;
  dc.shared_kv_layers = model.meta_shared_kv_layers;
  dc.rope_freq_base_swa = model.meta_rope_freq_base_swa;
  dc.rope_dim_count = model.meta_rope_dim_count;
  dc.rope_dim_count_swa = model.meta_rope_dim_count_swa;
  dc.ple_dim = model.meta_ple_dim;
  dc.n_expert = model.meta_n_expert;
  dc.n_expert_used = model.meta_n_expert_used;
  dc.n_ff_exp = model.meta_n_ff_exp;
  dc.norm_top_k_prob = (model.meta_norm_top_k_prob >= 0) ? (model.meta_norm_top_k_prob != 0) : true;
  if (dc.n_ff == 0 && dc.is_moe()) dc.n_ff = dc.eff_moe_ff();
  dc.q_dim = dc.n_head * dc.head_dim;
  dc.kv_dim = dc.n_head_kv * dc.head_dim;
  dc.vocab_size = (uint32_t)model.vocab.size();
  dc.max_seq = max_seq;
  dc.rms_eps = model.meta_rms_eps > 0.0f ? model.meta_rms_eps : 1e-5f;
  dc.post_norm_eps = (model.arch == "muse-glimmer") ? 1e-8f : 0.0f;
  // Granite GGUF stores logit_scale as a divisor (e.g. 16.0 -> multiply logits by 1/16).
  if (model.arch == "granite" && model.meta_logit_scale > 0.0f) {
    dc.logit_scale = 1.0f / model.meta_logit_scale;
  } else {
    dc.logit_scale = model.meta_logit_scale > 0.0f ? model.meta_logit_scale : 1.0f;
  }
  dc.embedding_scale = model.meta_embedding_scale > 0.0f ? model.meta_embedding_scale : 0.0f;
  dc.residual_scale = model.meta_residual_scale > 0.0f ? model.meta_residual_scale : 1.0f;
  dc.attention_scale = model.meta_attention_scale > 0.0f ? model.meta_attention_scale : 0.0f;
  dc.rope_freq_base = model.meta_rope_freq_base > 0.0f ? model.meta_rope_freq_base : 10000.0f;
  dc.rope_scaling_type = model.meta_rope_scaling_type;
  dc.rope_scaling_factor = model.meta_rope_scaling_factor > 0.0f ? model.meta_rope_scaling_factor : 1.0f;
  dc.rope_attn_factor = model.meta_rope_attn_factor > 0.0f ? model.meta_rope_attn_factor : 0.0f;
  dc.model_ctx_len = model.meta_ctx_len;
  dc.rope_orig_ctx_len = model.meta_rope_orig_ctx_len > 0 ? model.meta_rope_orig_ctx_len : model.meta_ctx_len;
  dc.swa_window = (int)model.meta_swa_window;
  dc.swa_pattern = model.meta_swa_pattern;
  dc.attn_softcap = model.meta_attn_softcap;
  dc.final_softcap = model.meta_final_softcap;
  dc.query_pre_attn_scalar = model.meta_query_pre_attn_scalar;

  if (dc.n_layer == 0 || dc.n_embd == 0 || dc.n_ff == 0 || dc.n_head == 0 || dc.n_head_kv == 0 || dc.head_dim == 0 || dc.vocab_size == 0) {
    std::fprintf(stderr, "FATAL [DT] incomplete GGUF metadata for arch=%s (L=%u D=%u FF=%u H=%u KV=%u HD=%u V=%u)\n",
                 dc.arch.c_str(), dc.n_layer, dc.n_embd, dc.n_ff, dc.n_head, dc.n_head_kv, dc.head_dim, dc.vocab_size);
    hrx_hal_runtime_destroy(rt);
    return 1;
  }
  bool bad_layer_shape = false;
  for (uint32_t l = 0; l < dc.n_layer; ++l) {
    uint32_t l_nkv = dc.layer_n_head_kv((int)l);
    uint32_t l_hd = dc.layer_head_dim((int)l);
    if (l_nkv == 0 || (dc.n_head % l_nkv) != 0 || l_hd == 0 || (l_hd % 2) != 0 || ((dc.n_head * l_hd) % 32) != 0) {
      bad_layer_shape = true;
      break;
    }
  }
  if (bad_layer_shape || (dc.n_embd % 32) != 0 || (dc.n_ff % 32) != 0) {
    std::fprintf(stderr, "FATAL [DT] unsupported shape alignment for arch=%s (n_head=%u, n_kv=%u, head_dim=%u, head_dim_swa=%u, n_embd=%u, q_dim=%u, n_ff=%u)\n",
                 dc.arch.c_str(), dc.n_head, dc.n_head_kv, dc.head_dim, dc.head_dim_swa, dc.n_embd, dc.q_dim, dc.n_ff);
    hrx_hal_runtime_destroy(rt);
    return 1;
  }
  if (dc.ple_dim > 0 && (dc.ple_dim % 32) != 0) {
    std::fprintf(stderr, "FATAL [DT] unsupported gemma4 ple_dim=%u (must be multiple of 32)\n", dc.ple_dim);
    hrx_hal_runtime_destroy(rt);
    return 1;
  }
  if (dc.is_moe()) {
    if (dc.n_expert > 512 || dc.n_expert_used > dc.n_expert || dc.eff_moe_ff() == 0 || (dc.eff_moe_ff() % 32) != 0) {
      std::fprintf(stderr, "FATAL [DT] unsupported MoE shape for arch=%s (n_expert=%u, n_expert_used=%u, n_ff_exp=%u)\n",
                   dc.arch.c_str(), dc.n_expert, dc.n_expert_used, dc.eff_moe_ff());
      hrx_hal_runtime_destroy(rt);
      return 1;
    }
  }

  std::unordered_map<std::string, strata::dt::DenseTensorDesc> dmeta;
  for (const auto& kv : model.tensors) {
    dmeta[kv.first] = {kv.second.name, kv.second.dims, kv.second.type, kv.second.offset, kv.second.nbytes};
  }
  uint64_t budget_bytes = resolve_vram_budget_bytes(rt, vram_budget_mb, log_fp);
  const uint64_t total_vram_budget_bytes = budget_bytes;
  // Zero-VRAM-Steal DFlash policy (default: zero_steal gives 100% of VRAM budget to target model).
  // Only legacy --dflash-vram-mode reserve subtracts drafter headroom from target budget upfront.
  const bool want_dflash = !dflash_path.empty();
  strata::dflash::DFlashVramMode df_vram_mode = strata::dflash::DFlashVramMode::ZERO_STEAL;
  if (!dflash_vram_mode_str.empty() &&
      !strata::dflash::parse_dflash_vram_mode(dflash_vram_mode_str, df_vram_mode)) {
    std::fprintf(stderr, "FATAL [DFLASH2] invalid --dflash-vram-mode '%s' (expected zero_steal|gtt|reserve)\n",
                 dflash_vram_mode_str.c_str());
    hrx_hal_runtime_destroy(rt);
    return 1;
  }
  if (want_dflash && vram_budget_mb == 0 && df_vram_mode == strata::dflash::DFlashVramMode::RESERVE) {
    strata::dt::KvType est_kvt = strata::dt::KV_F32;
    if (!kv_type_str.empty()) strata::dt::parse_kv_type(kv_type_str, est_kvt);
    uint64_t df_reserve = strata::dflash::estimate_dflash_vram_bytes(dflash_path, est_kvt, dflash_block, (uint64_t)dc.max_seq);
    const bool is_dynamic = (df_reserve > 0ULL);
    if (!is_dynamic) df_reserve = 1850ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMinTargetBudget = 1024ULL * 1024ULL * 1024ULL;
    uint64_t adj = (budget_bytes > df_reserve + kMinTargetBudget)
                       ? (budget_bytes - df_reserve)
                       : budget_bytes;
    if (log_fp) {
      std::fprintf(log_fp, "[DFLASH2] reserving %.2f GiB VRAM for drafter (%s, target budget %.3f -> %.3f GiB)\n",
                   df_reserve / (1024.0 * 1024.0 * 1024.0), is_dynamic ? "dynamic" : "fallback",
                   budget_bytes / (1024.0 * 1024.0 * 1024.0),
                   adj / (1024.0 * 1024.0 * 1024.0));
    }
    budget_bytes = adj;
  }

  std::fprintf(log_fp,
               "[DT] arch=%s, n_layer=%u, n_embd=%u, n_ff=%u, n_head=%u, n_kv=%u, head_dim=%u, vocab=%u, "
               "eps=%g, post_eps=%g, logit_scale=%.6f, softcap=%.1f, rope_base=%.1f, rope_scale=%.2f, swa=%d (pat=%zu), attn_scale=%.6f, max_seq=%d, tok_model=%s, tok_pre=%s\n",
               dc.arch.c_str(), dc.n_layer, dc.n_embd, dc.n_ff, dc.n_head, dc.n_head_kv, dc.head_dim, dc.vocab_size,
               dc.rms_eps, dc.eff_post_norm_eps(), dc.logit_scale, dc.final_softcap,
               dc.rope_freq_base, dc.rope_scaling_factor, dc.swa_window, dc.swa_pattern.size(), dc.attn_scale(),
               dc.max_seq, model.tok_model.empty() ? "gpt2" : model.tok_model.c_str(),
               model.tok_pre.empty() ? "default" : model.tok_pre.c_str());

  int rc = 0;
  struct HalRuntimeGuard {
    hrx_hal_runtime_t* rt = nullptr;
    ~HalRuntimeGuard() { if (rt) hrx_hal_runtime_destroy(rt); }
  } rt_guard{rt};
  {
    strata::dt::DenseTransformerEngine eng;
    if (!kv_type_str.empty()) {
      strata::dt::KvType kvt = strata::dt::KV_F32;
      if (!strata::dt::parse_kv_type(kv_type_str, kvt)) {
        std::fprintf(stderr, "FATAL [DT] invalid --kv-type '%s' (expected f32|f16|q8_0|q4_0|fp8|q4rot)\n", kv_type_str.c_str());
        return 1;
      }
      eng.kv_type = kvt;
    }
    if (!kv_offload_str.empty()) {
      strata::dt::KvOffloadMode kvm = strata::dt::KV_OFFLOAD_AUTO;
      if (!strata::dt::parse_kv_offload_mode(kv_offload_str, kvm)) {
        std::fprintf(stderr, "FATAL [DT] invalid --kv-offload '%s' (expected auto|vram|gtt)\n", kv_offload_str.c_str());
        return 1;
      }
      eng.kv_offload_mode = kvm;
    }
    int def_kv_hint = (!dc.is_moe() && dc.n_embd <= 2048 && resolve_use_pf_wmma(rt, prefill_wmma_mode, nullptr)) ? 2048 : 512;
    if (bench_pp > 0 && prefill_chunk_req <= 0 && def_kv_hint > bench_pp) def_kv_hint = std::max(16, bench_pp);
    eng.kv_chunk_hint = (prefill_chunk_req > 0) ? prefill_chunk_req : def_kv_hint;
    eng.kv_use_free_vram = vram_budget_mb == 0 && !want_dflash && mmproj_path.empty();
    if (prefill_chunk_req > 0) eng.kv_reserve_chunk = prefill_chunk_req;
    eng.use_pf_wmma = resolve_use_pf_wmma(rt, prefill_wmma_mode, nullptr);  // sizes the workspace the KV placement leaves room for
    bool may_use_wmma = (prefill_wmma_mode != "off") && (hrx_hal_runtime_is_gfx12(rt) != 0);
    if (eng.kv_type == strata::dt::KV_F32 && !may_use_wmma) {
      eng.kv_allow_swa_ring = false;
    }
    try {
      eng.init(rt, kernel_dir, dc, dmeta, model.fp, model.file_size, model.data_offset, budget_bytes, offload_policy, log_fp);
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "FATAL [DT] exception during eng.init (arch=%s, budget=%.3f GiB): %s\n",
                   dc.arch.c_str(), budget_bytes / (1024.0 * 1024.0 * 1024.0), ex.what());
      return 1;
    }
    int dt_offloaded = (int)(eng.n_layers_gtt + eng.n_layers_staging);
    bool is_dt_offloaded = dt_offloaded > 0;
    eng.use_pf_wmma = resolve_use_pf_wmma(rt, prefill_wmma_mode, log_fp);
    int def_dt_chunk = 128;
    if (eng.use_pf_wmma && !is_dt_offloaded) {
      def_dt_chunk = (!dc.is_moe() && dc.n_embd <= 2048) ? 2048 : 512;
    }
    if (bench_pp > 0 && prefill_chunk_req <= 0 && def_dt_chunk > bench_pp) {
      def_dt_chunk = std::max(16, bench_pp);
    }
    const uint64_t pf_ws_per_tok = eng.calc_pf_workspace_bytes_per_tok(/*with_dflash=*/want_dflash && bench_pp == 0, 5);
    eng.prefill_chunk = strata::dt::resolve_prefill_chunk(rt, prefill_chunk_req, def_dt_chunk, is_dt_offloaded, pf_ws_per_tok);
    bool keep_wmma_for_dflash = (want_dflash && bench_pp == 0 && hrx_hal_runtime_is_gfx12(rt) != 0);
    if (!keep_wmma_for_dflash &&
        prefill_wmma_mode == "auto" && eng.use_pf_wmma && dt_offloaded >= 8 && eng.prefill_chunk <= 64) {
      if (log_fp) {
        std::fprintf(log_fp,
                     "[PREFILL] GTT/staging offload %d layers (>=8) with chunk=%d (<=64); selecting DP4A batch over WMMA for higher throughput.\n",
                     dt_offloaded, eng.prefill_chunk);
      }
      eng.use_pf_wmma = false;
    } else if (keep_wmma_for_dflash && eng.use_pf_wmma && dt_offloaded >= 8 && log_fp) {
      std::fprintf(log_fp,
                   "[DFLASH2] keeping gfx12 WMMA prefill ON despite %d offloaded layers (chunk=%d) to amortize GTT reads across M=16 verify.\n",
                   dt_offloaded, eng.prefill_chunk);
    }
    if (eng.kv_type == strata::dt::KV_F32 && !eng.use_pf_wmma && eng.kv_swa_ring_cap > 0) {
      std::fprintf(stderr,
                   "FATAL [DT] --kv-type f32 with DP4A (non-WMMA) prefill does not support SWA ring buffer. "
                   "Use --kv-type f16 (default) or --kv-type q8_0 or --prefill-wmma on.\n");
      return 1;
    }
    eng.profile_pf = profile_pf;
    eng.profile_pf_ops = profile_pf_ops;
    std::fprintf(log_fp, "[DT] prefill_chunk=%d (requested=%d, wmma=%s, profile_pf=%d)\n",
                 eng.prefill_chunk, prefill_chunk_req, eng.use_pf_wmma ? "ON" : "OFF", profile_pf ? 1 : 0);

    // Optional DFlash-2 block-diffusion speculative drafter
    std::unique_ptr<strata::dflash::DFlashDrafter> drafter;
    bool dflash_active = false;
    if (want_dflash && bench_pp == 0) {
      if (!eng.use_pf_wmma || hrx_hal_runtime_is_gfx12(rt) == 0) {
        std::fprintf(stderr, "[WARN] [DFLASH2] requires gfx12 WMMA prefill; falling back to standard decode.\n");
      } else {
        drafter = std::make_unique<strata::dflash::DFlashDrafter>();
        const uint64_t df_vram_cap = strata::dflash::compute_dflash_spare_vram(
            total_vram_budget_bytes, eng.total_vram_bytes, df_vram_mode);
        if (log_fp) {
          char cap_buf[48];
          if (df_vram_cap == UINT64_MAX) std::snprintf(cap_buf, sizeof(cap_buf), "unbounded");
          else std::snprintf(cap_buf, sizeof(cap_buf), "%.1f MiB", df_vram_cap / (1024.0 * 1024.0));
          std::fprintf(log_fp,
                       "[DFLASH2] vram_mode=%s: target_budget=%.2f GiB target_vram=%.2f GiB drafter_cap=%s\n",
                       strata::dflash::dflash_vram_mode_name(df_vram_mode),
                       total_vram_budget_bytes / (1024.0 * 1024.0 * 1024.0),
                       eng.total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                       cap_buf);
        }
        if (!drafter->load(rt, kernel_dir, dflash_path, dc, eng.kv_type, dflash_block, (uint64_t)dc.max_seq, log_fp, df_vram_cap, &model.vocab)) {
          return 1;
        }
        eng.enable_dflash_hooks(drafter->cfg.target_layers, (int)drafter->cfg.block_size, log_fp);
        dflash_active = true;
      }
    }
    // Round 13b: Repack IQ tensors in-place using post-DFlash spare VRAM strictly BEFORE
    // drafter->ensure_graphs() and eng.build_graphs() so PF-DENSE-FULL, VF-DFLASH-T16, and
    // FULL-DENSE all record against the repacked buffers and RP_Q4 kernels (and before pf_ws alloc).
    // auto: only with DFlash. The wider RP layout pays off in batched verify; for T=1 decode the raw IQ kernels are faster
    // because they read ~6% fewer bytes per token (IQ3_XXS 30B: 39.6 -> 43.0 tok/s on RX 9070 XT). 1 forces it.
    const bool repack_wanted = iq_repack_mode != "auto" || dflash_active;
    eng.repack_iq_to_r4(repack_wanted ? iq_repack_mode : std::string("off"), model.fp, model.data_offset, log_fp);
    if (dflash_active) {
      drafter->ensure_graphs(eng, log_fp);
    }
    eng.build_graphs(log_fp);

    auto decode_piece = [&](int32_t tok) -> std::string {
      if (tok < 0 || (size_t)tok >= model.vocab.size()) return "";
      const std::string& raw = model.vocab[(size_t)tok];
      if (model.tok_model == "llama") return strata::dt::SentencePieceTokenizer::decode_token(raw);
      return decode_gpt2_token(raw);
    };

    if (serve_stdio) {
      eng.nonfatal_io_errors = true;
      auto json_find_key = [](const std::string& line, const std::string& key) -> size_t {
        int depth = 0;
        size_t i = 0, n = line.size();
        while (i < n) {
          char c = line[i];
          if (c == '{' || c == '[') { depth++; i++; }
          else if (c == '}' || c == ']') { depth--; i++; }
          else if (c == '"') {
            size_t start = i + 1;
            i++;
            while (i < n) {
              if (line[i] == '\\' && i + 1 < n) { i += 2; continue; }
              if (line[i] == '"') break;
              i++;
            }
            size_t end = i;
            if (i < n) i++;
            if (depth == 1 && end - start == key.size() && line.compare(start, key.size(), key) == 0) {
              size_t p = i;
              while (p < n && (line[p] == ' ' || line[p] == '\t' || line[p] == '\r' || line[p] == '\n')) p++;
              if (p < n && line[p] == ':') return p + 1;
            }
          } else {
            i++;
          }
        }
        return std::string::npos;
      };
      auto skip_ws = [](const std::string& s, size_t& p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) p++;
      };
      auto json_get_str = [&](const std::string& line, const std::string& key, std::string& out) -> bool {
        size_t p = json_find_key(line, key);
        if (p == std::string::npos) return false;
        skip_ws(line, p);
        if (p >= line.size() || line[p] != '"') return false;
        out = json_unescape_str(line, p);
        return true;
      };
      auto json_get_i64 = [&](const std::string& line, const std::string& key, int64_t def_val) -> int64_t {
        size_t p = json_find_key(line, key);
        if (p == std::string::npos) return def_val;
        skip_ws(line, p);
        if (p >= line.size() || line[p] == 'n') return def_val;
        errno = 0; char* endptr = nullptr;
        long long v = std::strtoll(line.c_str() + p, &endptr, 10);
        return (endptr != line.c_str() + p && errno != ERANGE) ? (int64_t)v : def_val;
      };
      auto json_get_int = [&](const std::string& line, const std::string& key, int def_val) -> int {
        int64_t v = json_get_i64(line, key, (int64_t)def_val);
        return (v >= INT_MIN && v <= INT_MAX) ? (int)v : def_val;
      };
      auto json_get_double = [&](const std::string& line, const std::string& key, double def_val) -> double {
        size_t p = json_find_key(line, key);
        if (p == std::string::npos) return def_val;
        skip_ws(line, p);
        if (p >= line.size() || line[p] == 'n') return def_val;
        errno = 0; char* endptr = nullptr;
        double v = std::strtod(line.c_str() + p, &endptr);
        return (endptr != line.c_str() + p && errno != ERANGE && std::isfinite(v)) ? v : def_val;
      };
      auto json_get_str_array = [&](const std::string& line, const std::string& key) -> std::vector<std::string> {
        std::vector<std::string> res;
        size_t p = json_find_key(line, key);
        if (p == std::string::npos) return res;
        skip_ws(line, p);
        if (p >= line.size() || line[p] != '[') return res;
        p++;
        while (p < line.size()) {
          while (p < line.size() && (line[p] == ' ' || line[p] == '\t' || line[p] == '\r' || line[p] == '\n' || line[p] == ',')) p++;
          if (p >= line.size() || line[p] == ']') break;
          if (line[p] == '"') res.push_back(json_unescape_str(line, p));
          else break;
        }
        return res;
      };

      std::fprintf(json_fp,
                   "{\"event\":\"ready\",\"arch\":\"%s\",\"model\":\"%s\",\"vram_gib\":%.3f,\"mtp_k\":0,\"draft_vocab\":0,\"max_seq\":%d,\"tok_eos\":%d,\"im_end\":%d}\n",
                   json_escape(dc.arch).c_str(),
                   json_escape(model_path).c_str(),
                   eng.resident_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                   dc.max_seq, model.tok_eos, model.tok_im_end);
      std::fflush(json_fp);

      std::vector<int32_t> cache_tokens;
      std::string cache_text;
      bool cache_valid = false;
      int active_gpu_slot = -1;
      const bool use_multi_prefix = (prefix_slots >= 2) || !prefix_cache_dir.empty();
      strata::cache::KvPrefixCache kv_cache;
      if (use_multi_prefix) {
        strata::cache::PrefixFingerprint env_fp{};
        strata::cache::init_fingerprint_magic(env_fp);
        std::error_code fsec;
        uint64_t msz = std::filesystem::file_size(std::filesystem::path(model_path), fsec);
        env_fp.model_size_bytes = fsec ? 0ULL : msz;
        uint64_t name_h = strata::cache::fnv64_str(std::filesystem::path(model_path).filename().string());
        std::error_code mtec;
        auto mtime = std::filesystem::last_write_time(std::filesystem::path(model_path), mtec);
        if (!mtec) {
          auto mt_ticks = static_cast<uint64_t>(mtime.time_since_epoch().count());
          name_h = strata::cache::fnv64_bytes(&mt_ticks, sizeof(mt_ticks), name_h);
        }
        env_fp.model_name_hash = name_h;
        env_fp.arch_hash = strata::cache::fnv64_str(dc.arch);
        env_fp.n_layer = dc.n_layer;
        env_fp.n_kv = dc.n_head_kv;
        env_fp.head_dim = dc.head_dim;
        env_fp.kv_type = (uint32_t)eng.kv_type;
        env_fp.max_seq = (uint32_t)dc.max_seq;
        env_fp.layer_caps_hash = eng.compute_layer_caps_hash();
        kv_cache.configure(prefix_slots, prefix_cache_dir, env_fp);
      }
      constexpr size_t kMaxLineBytes = 16ULL * 1024 * 1024;
      std::string line;
      auto read_line = [&](std::string& dst, bool& too_long) -> bool {
        dst.clear(); too_long = false;
        int ch = 0; bool any = false;
        while ((ch = std::fgetc(stdin)) != EOF) {
          any = true;
          if (ch == '\n') break;
          if (dst.size() < kMaxLineBytes) dst.push_back((char)ch);
          else too_long = true;
        }
        if (!dst.empty() && dst.back() == '\r') dst.pop_back();
        return any;
      };
      strata::vision::VisionMmprojEngine serve_vis;
      strata::vision::VisionEmbedCache serve_vis_cache(8);
      bool serve_vis_ready = false;
      if (!mmproj_path.empty()) {
        std::string verr;
        if (serve_vis.load_metadata(mmproj_path, verr)) {
          serve_vis_ready = true;
          if (log_fp) std::fprintf(log_fp, "[VISION] serve-stdio mmproj metadata loaded (0 B VRAM): %s\n", mmproj_path.c_str());
        } else {
          std::fprintf(stderr, "[WARN] [VISION] serve-stdio mmproj load failed: %s\n", verr.c_str());
        }
      }
      bool too_long = false;
      while (read_line(line, too_long)) {
        try {
        if (too_long) {
          std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"request line exceeds 16 MiB\"}\n");
          std::fflush(json_fp);
          continue;
        }
        if (line.empty()) continue;
        std::string cmd;
        if (!json_get_str(line, "cmd", cmd)) {
          std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"missing cmd\"}\n");
          std::fflush(json_fp);
          continue;
        }
        if (cmd == "quit") {
          std::fprintf(json_fp, "{\"event\":\"bye\"}\n");
          std::fflush(json_fp);
          break;
        }
        if (cmd == "health") {
          std::fprintf(json_fp, "{\"event\":\"health\",\"status\":\"ok\",\"arch\":\"%s\"}\n", json_escape(dc.arch).c_str());
          std::fflush(json_fp);
          continue;
        }
        if (cmd != "generate") {
          std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"unknown cmd\"}\n");
          std::fflush(json_fp);
          continue;
        }
        std::string rp;
        std::vector<std::string> req_images;
        if (!strata::vision::parse_openai_content_array(line, rp, req_images)) {
          json_get_str(line, "prompt", rp);
          if (!strata::vision::parse_json_str_array(line, "images", req_images)) {
            std::string req_image;
            if (!json_get_str(line, "image", req_image)) {
              json_get_str(line, "image_path", req_image);
            }
            if (!req_image.empty()) req_images.push_back(std::move(req_image));
          }
        }
        uint32_t req_img_max_px = static_cast<uint32_t>(std::max(0, json_get_int(line, "image_max_pixels", static_cast<int>(image_max_pixels))));
        int req_max = std::max(1, std::min(dc.max_seq - 8, json_get_int(line, "max_tokens", 256)));
        float req_temp = (float)json_get_double(line, "temperature", json_get_double(line, "temp", (double)temperature));
        float req_top_p = (float)json_get_double(line, "top_p", (double)top_p);
        int req_top_k = json_get_int(line, "top_k", top_k);
        int64_t req_seed = json_get_i64(line, "seed", seed);
        auto stops = json_get_str_array(line, "stop");

        std::vector<int32_t> pids;
        bool reused_raw = false;
        if (cache_valid && !cache_tokens.empty() && !cache_text.empty() &&
            (int)cache_tokens.size() < dc.max_seq - 8 &&
            rp.size() > cache_text.size() &&
            rp.compare(0, cache_text.size(), cache_text) == 0) {
          char suf0 = rp[cache_text.size()];
          char tail = cache_text.back();
          if (suf0 == '<' || suf0 == '\n' || suf0 == '\r' || suf0 == ' ' || tail == '\n' || tail == '\r') {
            std::string suf = rp.substr(cache_text.size());
            std::vector<int32_t> sids = (model.tok_model == "llama" && model.sp_tok.initialized)
                                            ? model.sp_tok.encode(suf, /*allow_bos=*/false)
                                            : model.encode_text(suf, /*allow_bos=*/false);
            if (!sids.empty()) {
              pids = cache_tokens;
              pids.insert(pids.end(), sids.begin(), sids.end());
              reused_raw = true;
            }
          }
        }
        if (!reused_raw) {
          pids = model.encode_text(rp);
          if (pids.empty()) pids.push_back(model.tok_bos >= 0 ? model.tok_bos : 0);
        }
        if ((int)pids.size() >= dc.max_seq - 8) {
          std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"prompt exceeds max_seq=%d\"}\n", dc.max_seq);
          std::fflush(json_fp);
          continue;
        }
        int avail_max = std::min(req_max, (dc.max_seq - 4) - (int)pids.size());
        std::mt19937_64 rng;
        if (req_temp > 0.0f) {
          uint64_t s = (req_seed >= 0) ? (uint64_t)req_seed
                                       : ((uint64_t)std::random_device{}() ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());
          rng.seed(s);
        }

        constexpr size_t kMinLcpTokens = 16;
        bool gpu_exact_hit = cache_valid && !cache_tokens.empty() &&
                             pids.size() > cache_tokens.size() &&
                             (reused_raw || std::equal(cache_tokens.begin(), cache_tokens.end(), pids.begin()));
        bool cache_hit = gpu_exact_hit;
        size_t prefix_cached = gpu_exact_hit ? cache_tokens.size() : 0;
        int prefix_slot = gpu_exact_hit ? active_gpu_slot : -1;
        int prefix_disk_hit = 0;

        // In-place GPU KV rollback to the common prefix; a wrapped SWA ring allows it as long as the window before it survives.
        size_t gpu_lcp = 0;
        if (!gpu_exact_hit && !dflash_active && cache_valid && !cache_tokens.empty() &&
            pids.size() >= 2) {
          size_t cand_lcp = eng.kv_keep_len((size_t)eng.kv_written, std::min(strata::cache::longest_common_prefix_len(cache_tokens, pids),
                                                                            pids.size() - 1));
          if (cand_lcp >= kMinLcpTokens) {
            gpu_lcp = cand_lcp;
          }
        }

        if (!gpu_exact_hit && use_multi_prefix && !dflash_active) {
          int slot_idx = -1;
          size_t lcp_len = 0;
          bool disk_hit = false;
          // Only overwrite resident GPU KV if a RAM/disk slot provides a strictly longer LCP.
          const size_t min_needed = std::max(kMinLcpTokens, gpu_lcp + 1);
          const auto* hit = kv_cache.find_longest_common_prefix(pids, slot_idx, lcp_len, disk_hit, min_needed);
          if (hit) {
            const size_t keep = eng.kv_keep_len(hit->token_ids.size(), lcp_len);
            if (lcp_len < hit->token_ids.size()) lcp_len = keep;
            if (lcp_len < min_needed) hit = nullptr;
          }
          if (hit) {
            if (eng.import_kv_prefix_partial(hit->kv_blob,
                                             (uint32_t)hit->token_ids.size(),
                                             (uint32_t)lcp_len)) {
              cache_tokens.assign(hit->token_ids.begin(), hit->token_ids.begin() + (std::ptrdiff_t)lcp_len);
              cache_text = (lcp_len == hit->token_ids.size()) ? hit->raw_text : std::string();
              cache_valid = true;
              cache_hit = true;
              prefix_cached = lcp_len;
              prefix_slot = slot_idx;
              active_gpu_slot = slot_idx;
              prefix_disk_hit = disk_hit ? 1 : 0;
            } else {
              // Partial H2D write may have dirtied early layers; never fall back to resident GPU KV.
              gpu_lcp = 0;
              cache_valid = false;
              active_gpu_slot = -1;
              eng.reset_states();
            }
          }
        }
        if (!cache_hit && gpu_lcp >= kMinLcpTokens) {
          // Reuse resident GPU KV prefix [0, gpu_lcp) in place with zero H2D transfer.
          cache_tokens.resize(gpu_lcp);
          cache_text.clear();
          cache_valid = true;
          cache_hit = true;
          prefix_cached = gpu_lcp;
          prefix_slot = active_gpu_slot;
          prefix_disk_hit = 0;
        }
        if (!cache_hit) {
          eng.reset_states();
          cache_tokens.clear();
          cache_text.clear();
          cache_valid = false;
          active_gpu_slot = -1;
        }

        int32_t next_tok = 0;
        double t0 = now_ms();
        size_t serve_pf_tokens = pids.size();
        size_t rem_pp = pids.size() - prefix_cached;
        bool use_df_req = (dflash_active && req_temp <= 0.0f && req_images.empty());
        uint32_t done_vis_toks = 0;
        uint32_t done_vis_hits = 0;
        double done_vis_ms = 0.0;
        if (!req_images.empty()) {
          if (!serve_vis_ready) {
            std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"--mmproj required for image requests\"}\n");
            std::fflush(json_fp);
            continue;
          }
          eng.reset_states();
          cache_tokens.clear();
          cache_text.clear();
          cache_valid = false;
          active_gpu_slot = -1;
          prefix_cached = 0;
          std::vector<float> vis_embeds;
          std::vector<uint32_t> per_img_toks;
          uint32_t vis_n_tok = 0, vis_dim = 0;
          double vis_gpu_us = 0.0;
          double tv0 = now_ms();
          if (!serve_vis.encode_images_streaming(rt, kernel_dir, req_images, vis_embeds, vis_n_tok, vis_dim, &vis_gpu_us, log_fp, &serve_vis_cache, &done_vis_hits, &per_img_toks, req_img_max_px) ||
              vis_dim != dc.n_embd) {
            std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"vision streaming encode failed or dim mismatch\"}\n");
            std::fflush(json_fp);
            continue;
          }
          done_vis_ms = now_ms() - tv0;
          done_vis_toks = vis_n_tok;

          std::vector<float> combined;
          std::vector<std::string> m_segs;
          if (strata::vision::split_prompt_image_markers(rp, m_segs) > 0) {
            std::vector<std::vector<float>> seg_embs(m_segs.size());
            for (size_t si = 0; si < m_segs.size(); ++si) {
              if (m_segs[si].empty() && si > 0) continue;
              auto sids = model.encode_text(m_segs[si], /*allow_bos=*/(si == 0));
              if (si == 0 && sids.empty()) sids.push_back(model.tok_bos >= 0 ? model.tok_bos : 0);
              seg_embs[si].resize(sids.size() * (size_t)dc.n_embd, 0.0f);
              for (size_t k = 0; k < sids.size(); ++k) {
                eng.embed_token_to_f32(sids[k], seg_embs[si].data() + k * (size_t)dc.n_embd);
              }
            }
            serve_pf_tokens = strata::vision::interleave_multimodal_embeddings(seg_embs, vis_embeds, per_img_toks, dc.n_embd, combined);
          } else {
            serve_pf_tokens = pids.size() + (size_t)vis_n_tok;
            combined.assign(serve_pf_tokens * (size_t)dc.n_embd, 0.0f);
            size_t dst_tok = 0;
            if (!pids.empty()) {
              eng.embed_token_to_f32(pids[0], combined.data() + dst_tok * (size_t)dc.n_embd);
              ++dst_tok;
            }
            if (vis_n_tok > 0) {
              std::memcpy(combined.data() + dst_tok * (size_t)dc.n_embd, vis_embeds.data(), vis_embeds.size() * sizeof(float));
              dst_tok += (size_t)vis_n_tok;
            }
            for (size_t pi = 1; pi < pids.size(); ++pi) {
              eng.embed_token_to_f32(pids[pi], combined.data() + dst_tok * (size_t)dc.n_embd);
              ++dst_tok;
            }
          }
          if ((int)serve_pf_tokens >= dc.max_seq - 8) {
            std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"multimodal prompt exceeds max_seq=%d\"}\n", dc.max_seq);
            std::fflush(json_fp);
            continue;
          }
          avail_max = std::min(req_max, (dc.max_seq - 4) - (int)serve_pf_tokens);
          next_tok = eng.prefill_embeddings(combined.data(), serve_pf_tokens, 0, nullptr, log_fp);
          if (req_temp > 0.0f) next_tok = eng.sample_last_logits(req_temp, req_top_p, req_top_k, rng);
        } else if (use_df_req) {
          auto df_cb = [&](hrx_hal_buffer_t*, int ch, int32_t sp) {
            drafter->inject_context_pf(ch, sp, nullptr);
          };
          next_tok = eng.prefill_tokens(pids.data() + prefix_cached, rem_pp, (int32_t)prefix_cached, nullptr, log_fp, df_cb);
          for (size_t i = prefix_cached; i < pids.size(); ++i) cache_tokens.push_back(pids[i]);
          if (req_temp > 0.0f) next_tok = eng.sample_last_logits(req_temp, req_top_p, req_top_k, rng);
          cache_text = rp;
          cache_valid = true;
        } else if (rem_pp >= 2 && eng.prefill_chunk > 1) {
          next_tok = eng.prefill_tokens(pids.data() + prefix_cached, rem_pp, (int32_t)prefix_cached, nullptr, log_fp);
          for (size_t i = prefix_cached; i < pids.size(); ++i) cache_tokens.push_back(pids[i]);
          if (req_temp > 0.0f) next_tok = eng.sample_last_logits(req_temp, req_top_p, req_top_k, rng);
          cache_text = rp;
          cache_valid = true;
        } else {
          for (size_t i = prefix_cached; i < pids.size(); ++i) {
            next_tok = eng.forward_token(pids[i], (int32_t)i, nullptr);
            if (next_tok < 0 && !eng.last_io_error.empty()) {
              std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"%s\"}\n", json_escape(eng.last_io_error).c_str());
              std::fflush(json_fp);
              cache_valid = false;
              break;
            }
            cache_tokens.push_back(pids[i]);
          }
          if (next_tok < 0 && !eng.last_io_error.empty()) continue;
          if (req_temp > 0.0f) next_tok = eng.sample_last_logits(req_temp, req_top_p, req_top_k, rng);
          cache_text = rp;
          cache_valid = true;
        }
        if (req_images.empty() && use_multi_prefix && !dflash_active && rem_pp >= 1 && !cache_tokens.empty()) {
          std::vector<uint8_t> pf_blob;
          if (eng.export_kv_prefix(pf_blob, (uint32_t)cache_tokens.size())) {
            bool persist = (!prefix_cache_dir.empty() && (prefix_cached == 0 || rem_pp >= 16));
            int stored_slot = kv_cache.store_slot(cache_tokens, rp, std::move(pf_blob), persist);
            if (stored_slot >= 0) active_gpu_slot = stored_slot;
          }
        }
        double ttft_ms = now_ms() - t0;

        std::string accum;
        bool hit_stop = false, hit_custom_stop = false;
        int emitted = 0;
        int df_rounds = 0, df_total_acc = 0, df_total_drafted = 0, df_suffix_hits = 0;
        double td0 = now_ms();
        int32_t ct = next_tok;
        int32_t cp = (int32_t)serve_pf_tokens;
        const bool use_df_suffix = (suffix_mode == "1") || (suffix_mode == "auto" && use_df_req);
        strata::dflash::SuffixDrafter df_suffix;
        if (use_df_suffix) {
          df_suffix.reset(cache_tokens, next_tok);
        }
        strata::stream::StreamTextFilter stream_filter(stops);
        auto flush_stream_tail = [&]() {
          std::string tail = stream_filter.flush();
          if (!tail.empty()) {
            std::fprintf(json_fp, "{\"event\":\"token\",\"id\":-1,\"text\":\"%s\"}\n",
                         json_escape(tail).c_str());
            std::fflush(json_fp);
          }
        };
        auto emit_one = [&](int32_t tok) -> bool {
          if (model.is_stop_token(tok)) { hit_stop = true; return false; }
          std::string piece = decode_piece(tok);
          accum += piece;
          std::string safe_out;
          if (!stream_filter.push(piece, safe_out)) {
            if (!safe_out.empty()) {
              std::fprintf(json_fp, "{\"event\":\"token\",\"id\":%d,\"text\":\"%s\"}\n",
                           tok, json_escape(safe_out).c_str());
              std::fflush(json_fp);
            }
            hit_stop = true; hit_custom_stop = true; return false;
          }
          emitted++;
          if (!safe_out.empty()) {
            std::fprintf(json_fp, "{\"event\":\"token\",\"id\":%d,\"text\":\"%s\"}\n",
                         tok, json_escape(safe_out).c_str());
            std::fflush(json_fp);
          }
          return true;
        };
        if (use_df_req) {
          strata::spec::AdaptiveTreeBudget tree_ctrl(strata::spec::AdaptiveTreeBudget::Config::from_env());
          std::vector<int32_t> draft_toks, verify_toks, verify_preds;
          std::vector<int32_t> acc_nodes, acc_toks, committed;
          while (emitted < avail_max && !hit_stop) {
            if (!emit_one(ct)) break;
            int rem = avail_max - emitted;
            if (rem <= 0 || cp + 1 >= dc.max_seq - 4) break;
            int B = (int)drafter->cfg.block_size;
            int max_v = std::min(B, (dc.max_seq - 4) - cp);
            max_v = std::min(max_v, rem + 1);
            if (max_v <= 1) {
              drafter->flush_pending_inject(nullptr);
              int32_t fed = ct;
              ct = eng.forward_token(fed, cp++, nullptr);
              cache_tokens.push_back(fed);
              cache_text += decode_piece(fed);
              break;
            }
            strata::dflash::SuffixProposal sprop;
            bool used_suffix = false;
            if (use_df_suffix) {
              sprop = df_suffix.peek_exact(ct, max_v);
              if (sprop.has_draft()) {
                draft_toks.assign(sprop.ids.begin() + 1, sprop.ids.end());
                used_suffix = true;
                df_suffix_hits++;
              }
            }
            int n_draft = 0;
            int32_t bonus_tok = 0;
            int n_acc = 0;
            acc_nodes.clear();
            acc_toks.clear();
            if (eng.is_verify_tree_enabled()) {
              strata::dflash::DFlashTree tree;
              if (!used_suffix) {
                int max_tree_nodes = std::min(eng.verify_max_m(), (dc.max_seq - 4) - cp);
                auto tb = tree_ctrl.current_budget(max_tree_nodes, max_v - 1);
                drafter->draft_tree_block(ct, cp, tb.max_nodes, tb.max_depth, eng, tree, nullptr);
              } else {
                drafter->flush_pending_inject(nullptr);
                int nd = std::min<int>((int)draft_toks.size(), max_v - 1);
                strata::dflash::make_dflash_chain_tree(ct, draft_toks.data(), nd, tree);
              }
              n_draft = std::max(0, tree.count - 1);
              eng.verify_tree_dflash(tree.tokens, tree.depth, tree.mask, tree.count, cp, verify_preds, nullptr, log_fp);
              n_acc = strata::dflash::verify_dflash2_tree_greedy(tree, verify_preds.data(), acc_nodes, acc_toks, bonus_tok);
            } else {
              if (!used_suffix) {
                drafter->draft_block(ct, cp, eng, draft_toks, nullptr);
              } else {
                drafter->flush_pending_inject(nullptr);
              }
              n_draft = std::min<int>((int)draft_toks.size(), max_v - 1);
              verify_toks.clear();
              verify_toks.reserve((size_t)(1 + n_draft));
              verify_toks.push_back(ct);
              for (int i = 0; i < n_draft; ++i) verify_toks.push_back(draft_toks[(size_t)i]);
              eng.verify_block_dflash(verify_toks.data(), 1 + n_draft, cp, verify_preds, nullptr, log_fp);
              n_acc = strata::dflash::compute_dflash_accept(draft_toks.data(), n_draft, verify_preds.data(), bonus_tok);
              acc_toks.assign(draft_toks.begin(), draft_toks.begin() + n_acc);
            }
            df_rounds++;
            df_total_acc += n_acc;
            df_total_drafted += n_draft;
            if (!used_suffix && eng.is_verify_tree_enabled()) {
              tree_ctrl.observe(n_acc, n_draft);
            }
            if (use_df_suffix) {
              int next_cur = (used_suffix && n_acc >= 4) ? (sprop.tentative_cursor + n_acc + 1) : -1;
              committed.clear();
              committed.reserve((size_t)(n_acc + 1));
              for (int i = 0; i < n_acc; ++i) committed.push_back(acc_toks[(size_t)i]);
              committed.push_back(bonus_tok);
              df_suffix.commit((int)committed.size(), committed.data(), next_cur);
              if (used_suffix) df_suffix.note_suffix_outcome(n_acc);
              else df_suffix.tick_dflash_round();
            }
            cache_tokens.push_back(ct);
            cache_text += decode_piece(ct);
            int emitted_drafts = 0;
            bool stopped_mid = false;
            for (int i = 0; i < n_acc; ++i) {
              int32_t dt = acc_toks[(size_t)i];
              if (!emit_one(dt)) { stopped_mid = true; break; }
              cache_tokens.push_back(dt);
              cache_text += decode_piece(dt);
              emitted_drafts++;
              if (emitted >= avail_max) { stopped_mid = true; break; }
            }
            int n_commit = 1 + emitted_drafts;
            if (eng.is_verify_tree_enabled()) {
              eng.compact_tree_state(acc_nodes.data(), n_commit, cp, nullptr);
            }
            drafter->defer_inject_context_ver(n_commit, cp, nullptr);
            cp += n_commit;
            ct = bonus_tok;
            if (stopped_mid) break;
          }
          drafter->flush_pending_inject(nullptr);
          if (hit_custom_stop) cache_valid = false;
        } else {
          for (int s = 0; s < avail_max; ++s) {
            if (model.is_stop_token(ct)) { hit_stop = true; break; }
            std::string piece = decode_piece(ct);
            accum += piece;
            std::string safe_out;
            if (!stream_filter.push(piece, safe_out)) {
              if (!safe_out.empty()) {
                std::fprintf(json_fp, "{\"event\":\"token\",\"id\":%d,\"text\":\"%s\"}\n",
                             ct, json_escape(safe_out).c_str());
                std::fflush(json_fp);
              }
              hit_stop = true; hit_custom_stop = true; break;
            }
            emitted++;
            // Every stop condition (stop token, custom stop string, token limit) is settled here, so the next step
            // can be queued first and the event is formatted and written while the GPU works.
            const int32_t fed = ct;
            const bool last = (s + 1 == avail_max);
            const bool use_gpu_tk = (!last && req_temp > 0.0f && eng.can_use_gpu_topk(req_top_k));
            const bool queued = !last && (use_gpu_tk ? eng.forward_token_topk_begin(fed, cp, req_top_k)
                                                     : eng.forward_token_begin(fed, cp));
            if (!safe_out.empty()) {
              std::fprintf(json_fp, "{\"event\":\"token\",\"id\":%d,\"text\":\"%s\"}\n",
                           fed, json_escape(safe_out).c_str());
              std::fflush(json_fp);
            }
            if (last) break;
            if (queued && use_gpu_tk) {
              ct = eng.forward_token_topk_finish(req_temp, req_top_p, rng, nullptr);
            } else {
              ct = queued ? eng.forward_token_finish(nullptr) : eng.forward_token(fed, cp, nullptr);
              if (ct >= 0 && req_temp > 0.0f) ct = eng.sample_last_logits(req_temp, req_top_p, req_top_k, rng);
            }
            if (ct < 0 && !eng.last_io_error.empty()) {
              std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"%s\"}\n", json_escape(eng.last_io_error).c_str());
              std::fflush(json_fp);
              cache_valid = false;
              hit_stop = true;
              break;
            }
            cp++;
            cache_tokens.push_back(fed);
            cache_text += piece;
          }
          if (dflash_active) cache_valid = false; // keep DFlash KV strictly synced
        }
        flush_stream_tail();
        cache_valid = cache_valid && ((int)cache_tokens.size() < dc.max_seq - 8);
        // The text up to a custom stop string does not end at a token boundary: keep the KV cache for a match by tokens only.
        if (hit_custom_stop) cache_text.clear();
        if (!cache_valid) {
          cache_text.clear();
          active_gpu_slot = -1;
        } else if (use_multi_prefix && !dflash_active && emitted > 0 && !cache_tokens.empty()) {
          std::vector<uint8_t> turn_blob;
          if (eng.export_kv_prefix(turn_blob, (uint32_t)cache_tokens.size())) {
            int turn_slot = kv_cache.store_slot(cache_tokens, cache_text, std::move(turn_blob), /*persist_to_disk=*/false);
            if (turn_slot >= 0) active_gpu_slot = turn_slot;
          }
        }
        double decode_ms = now_ms() - td0;
        double tps = decode_ms > 0.0 ? (1000.0 * emitted / decode_ms) : 0.0;
        double acc_rate = df_total_drafted > 0 ? (100.0 * df_total_acc / df_total_drafted) : 0.0;
        const char* stop_reason = hit_custom_stop ? "stop" : (hit_stop ? "eos" : "length");
        std::fprintf(json_fp,
                     "{\"event\":\"done\",\"prompt_tokens\":%zu,\"generated_tokens\":%d,\"prefix_cached\":%zu,\"prefix_slot\":%d,\"prefix_disk_hit\":%d,\"vision_images\":%zu,\"vision_tokens\":%u,\"vision_cache_hits\":%u,\"vision_ms\":%.2f,\"ttft_ms\":%.2f,\"decode_ms\":%.2f,\"tps\":%.2f,\"accept_rate\":%.2f,\"dflash_rounds\":%d,\"suffix_hits\":%d,\"finish_reason\":\"%s\",\"stop_reason\":\"%s\"}\n",
                     serve_pf_tokens, emitted, prefix_cached, prefix_slot, prefix_disk_hit, req_images.size(), done_vis_toks, done_vis_hits, done_vis_ms, ttft_ms, decode_ms, tps, acc_rate, df_rounds, df_suffix_hits,
                     hit_stop ? "stop" : "length", stop_reason);
        std::fflush(json_fp);
        } catch (const std::exception& ex) {
          eng.forward_token_abandon();
          cache_valid = false;
          cache_tokens.clear();
          cache_text.clear();
          active_gpu_slot = -1;
          eng.reset_states();
          std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"internal error: %s\"}\n", json_escape(ex.what()).c_str());
          std::fflush(json_fp);
        }
      }
    } else {
      std::vector<int32_t> pids = (!prompt_text.empty() && !has_prompt_ids)
                                      ? model.encode_text(prompt_text) : prompt_ids_in;
      if (pids.empty()) pids.push_back(model.tok_bos >= 0 ? model.tok_bos : 0);
      if (bench_pp > 0) {
        std::vector<int32_t> seed_ids = pids;
        pids.clear();
        pids.reserve((size_t)bench_pp);
        while ((int)pids.size() < bench_pp) {
          for (int32_t id : seed_ids) {
            if ((int)pids.size() >= bench_pp) break;
            pids.push_back(id);
          }
        }
      }
      if ((int)pids.size() >= dc.max_seq - 8) {
        std::fprintf(stderr, "FATAL [DT] prompt length (%zu) exceeds max_seq - 8 (%d)\n", pids.size(), dc.max_seq - 8);
        rc = 1;
      } else {
        int lim = (bench_pp > 0) ? 0 : std::min(max_tokens, (dc.max_seq - 4) - (int)pids.size());
        std::mt19937_64 rng;
        if (temperature > 0.0f) {
          uint64_t s = (seed >= 0) ? (uint64_t)seed
                                   : ((uint64_t)std::random_device{}() ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());
          rng.seed(s);
        }
        if (bench_pp == 0) {
          std::printf("\n[PROMPT] (%zu tokens):", pids.size());
          for (int32_t id : pids) std::printf("%s", decode_piece(id).c_str());
          std::printf("\n");
        }
        double pp_ms = 0.0, pp_gpu_us = 0.0;
        int32_t next_tok = 0;
        size_t pf_total_tokens = pids.size();
        if (bench_pp > 0) {
          bool saved_prof_ops = eng.profile_pf_ops;
          eng.profile_pf_ops = false;
          const char* dt_stage = "start";
          try {
            if (pids.size() >= 2 && eng.prefill_chunk > 1) {
              // Pre-JIT / record prefill graphs outside measured timer so --bench-pp reports steady-state speed.
              dt_stage = "ensure_prefill_init";
              eng.ensure_prefill_init(log_fp);
              dt_stage = "reset_states_pre_cold";
              eng.reset_states();
            }
            dt_stage = "cold_prefill";
            double tc0 = now_ms();
            double cold_gpu_us = 0.0;
            next_tok = eng.prefill_tokens(pids.data(), pids.size(), 0, &cold_gpu_us, log_fp);
            double cold_ms = now_ms() - tc0;
            double cold_gpu_ms = cold_gpu_us / 1000.0;
            int n_warm = (bench_pp_iters > 0) ? bench_pp_iters : 0;
            if (n_warm > 0 && pids.size() >= 2 && eng.prefill_chunk > 1) {
              // Extra unmeasured warmup so short pp512 runs reach full GPU boost clock before median sampling.
              dt_stage = "warmup_prefill";
              eng.reset_states();
              next_tok = eng.prefill_tokens(pids.data(), pids.size(), 0, nullptr, log_fp);
              std::vector<double> w_e2e, w_gpu;
              w_e2e.reserve((size_t)n_warm);
              w_gpu.reserve((size_t)n_warm);
              for (int it = 0; it < n_warm; ++it) {
                dt_stage = "warm_iter";
                eng.reset_states();
                if (it + 1 == n_warm) eng.profile_pf_ops = saved_prof_ops;
                double tw0 = now_ms();
                double gu = 0.0;
                next_tok = eng.prefill_tokens(pids.data(), pids.size(), 0, &gu, log_fp);
                w_e2e.push_back(now_ms() - tw0);
                w_gpu.push_back(gu);
              }
              std::sort(w_e2e.begin(), w_e2e.end());
              std::sort(w_gpu.begin(), w_gpu.end());
              pp_ms = w_e2e[w_e2e.size() / 2];
              pp_gpu_us = w_gpu[w_gpu.size() / 2];
            } else {
              eng.profile_pf_ops = saved_prof_ops;
              pp_ms = cold_ms;
              pp_gpu_us = cold_gpu_us;
            }
            double pp_gpu_ms = pp_gpu_us / 1000.0;
            double pp_tps = pp_ms > 0.0 ? (1000.0 * pids.size() / pp_ms) : 0.0;
            double pp_gpu_tps = pp_gpu_ms > 0.0 ? (1000.0 * pids.size() / pp_gpu_ms) : 0.0;
            std::printf("[BENCH-PP] pp=%zu chunk=%d prefill_ms=%.2f pp_tps=%.2f (gpu_ms=%.2f gpu_tps=%.2f) cold_ms=%.2f cold_gpu_ms=%.2f iters=%d\n",
                        pids.size(), eng.prefill_chunk, pp_ms, pp_tps, pp_gpu_ms, pp_gpu_tps, cold_ms, cold_gpu_ms, n_warm);
          } catch (const std::exception& ex) {
            std::fprintf(stderr, "FATAL [DT] exception at stage=%s (chunk=%d, vram_layers=%d, gtt_layers=%d, stg_layers=%d, jit=%d): %s\n",
                         dt_stage, eng.prefill_chunk, eng.n_layers_vram, eng.n_layers_gtt, eng.n_layers_staging, eng.jit_count, ex.what());
            return 1;
          }
        } else if (!mmproj_path.empty() && !image_paths.empty()) {
          strata::vision::VisionMmprojEngine vis;
          std::string verr;
          if (!vis.load_metadata(mmproj_path, verr)) {
            std::fprintf(stderr, "FATAL [VISION] %s\n", verr.c_str());
            return 1;
          }
          std::vector<float> vis_embeds;
          std::vector<uint32_t> per_img_toks;
          uint32_t vis_n_tok = 0, vis_dim = 0;
          double vis_gpu_us = 0.0;
          double tv0 = now_ms();
          if (!vis.encode_images_streaming(rt, kernel_dir, image_paths, vis_embeds, vis_n_tok, vis_dim, &vis_gpu_us, log_fp, nullptr, nullptr, &per_img_toks, image_max_pixels)) {
            return 1;
          }
          double vis_ms = now_ms() - tv0;
          if (vis_dim != dc.n_embd) {
            std::fprintf(stderr, "FATAL [VISION] projector dim %u != LLM n_embd %u\n", vis_dim, dc.n_embd);
            return 1;
          }
          std::printf("[VISION] encoded %zu image(s) -> %u image tokens x %u dim (%.2f ms wall, %.2f ms GPU, 0 B VRAM retained)\n",
                      image_paths.size(), vis_n_tok, vis_dim, vis_ms, vis_gpu_us / 1000.0);
          if (!dump_vision_embd_path.empty()) {
            FILE* vfp = std::fopen(dump_vision_embd_path.c_str(), "wb");
            if (vfp) {
              std::fwrite(&vis_n_tok, sizeof(uint32_t), 1, vfp);
              std::fwrite(&vis_dim, sizeof(uint32_t), 1, vfp);
              std::fwrite(vis_embeds.data(), sizeof(float), vis_embeds.size(), vfp);
              std::fclose(vfp);
            }
          }
          std::vector<float> combined;
          std::vector<std::string> m_segs;
          if (!has_prompt_ids && !prompt_text.empty() && strata::vision::split_prompt_image_markers(prompt_text, m_segs) > 0) {
            std::vector<std::vector<float>> seg_embs(m_segs.size());
            for (size_t si = 0; si < m_segs.size(); ++si) {
              if (m_segs[si].empty() && si > 0) continue;
              auto sids = model.encode_text(m_segs[si], /*allow_bos=*/(si == 0));
              if (si == 0 && sids.empty()) sids.push_back(model.tok_bos >= 0 ? model.tok_bos : 0);
              seg_embs[si].resize(sids.size() * (size_t)dc.n_embd, 0.0f);
              for (size_t k = 0; k < sids.size(); ++k) {
                eng.embed_token_to_f32(sids[k], seg_embs[si].data() + k * (size_t)dc.n_embd);
              }
            }
            pf_total_tokens = strata::vision::interleave_multimodal_embeddings(seg_embs, vis_embeds, per_img_toks, dc.n_embd, combined);
          } else {
            pf_total_tokens = pids.size() + (size_t)vis_n_tok;
            combined.assign(pf_total_tokens * (size_t)dc.n_embd, 0.0f);
            size_t dst_tok = 0;
            if (!pids.empty()) {
              eng.embed_token_to_f32(pids[0], combined.data() + dst_tok * (size_t)dc.n_embd);
              ++dst_tok;
            }
            if (vis_n_tok > 0) {
              std::memcpy(combined.data() + dst_tok * (size_t)dc.n_embd,
                          vis_embeds.data(),
                          vis_embeds.size() * sizeof(float));
              dst_tok += (size_t)vis_n_tok;
            }
            for (size_t pi = 1; pi < pids.size(); ++pi) {
              eng.embed_token_to_f32(pids[pi], combined.data() + dst_tok * (size_t)dc.n_embd);
              ++dst_tok;
            }
          }
          double t0 = now_ms();
          next_tok = eng.prefill_embeddings(combined.data(), pf_total_tokens, 0, &pp_gpu_us, log_fp);
          if (temperature > 0.0f) next_tok = eng.sample_last_logits(temperature, top_p, top_k, rng);
          pp_ms = now_ms() - t0;
        } else {
          double t0 = now_ms();
          if (dflash_active && temperature <= 0.0f) {
            auto df_cb = [&](hrx_hal_buffer_t*, int ch, int32_t sp) {
              drafter->inject_context_pf(ch, sp, nullptr);
            };
            next_tok = eng.prefill_tokens(pids.data(), pids.size(), 0, &pp_gpu_us, log_fp, df_cb);
          } else {
            next_tok = eng.prefill_tokens(pids.data(), pids.size(), 0, &pp_gpu_us, log_fp);
          }
          if (temperature > 0.0f) next_tok = eng.sample_last_logits(temperature, top_p, top_k, rng);
          pp_ms = now_ms() - t0;
        }
        double pp_gpu_ms = pp_gpu_us / 1000.0;
        double pp_tps = pp_ms > 0.0 ? (1000.0 * pf_total_tokens / pp_ms) : 0.0;
        double pp_gpu_tps = pp_gpu_ms > 0.0 ? (1000.0 * pf_total_tokens / pp_gpu_ms) : 0.0;

        std::vector<float> dumped_logits;
        uint32_t dumped_steps = 0;
        auto capture_dump_logits = [&]() {
          if (dump_logits_path.empty() || dc.vocab_size == 0) return;
          size_t off = dumped_logits.size();
          dumped_logits.resize(off + (size_t)dc.vocab_size, 0.0f);
          char derr[512] = {};
          if (hrx_hal_buffer_download(rt, eng.b_logits, dumped_logits.data() + off,
                                      (size_t)dc.vocab_size * sizeof(float), derr, sizeof(derr)) == 0) {
            ++dumped_steps;
          } else {
            dumped_logits.resize(off);
            std::fprintf(stderr, "[WARN] --dump-logits download failed: %s\n", derr);
          }
        };
        capture_dump_logits();

        struct DtTopEntry { int32_t id; float logit; float logprob; std::string raw; };
        std::vector<DtTopEntry> dt_top5;
        if (!json_out.empty() && dc.vocab_size > 0) {
          std::vector<float> logits((size_t)dc.vocab_size);
          char lerr[512] = {};
          if (hrx_hal_buffer_download(rt, eng.b_logits, logits.data(), logits.size() * sizeof(float), lerr, sizeof(lerr)) == 0) {
            float mx = -1e30f;
            for (float v : logits) if (std::isfinite(v) && v > mx) mx = v;
            double sum_exp = 0.0;
            for (float v : logits) if (std::isfinite(v)) sum_exp += std::exp((double)(v - mx));
            double lse = (sum_exp > 0.0) ? ((double)mx + std::log(sum_exp)) : (double)mx;
            size_t k5 = std::min<size_t>(5, logits.size());
            std::vector<int32_t> idx(logits.size());
            for (size_t i = 0; i < logits.size(); ++i) idx[i] = (int32_t)i;
            std::partial_sort(idx.begin(), idx.begin() + (ptrdiff_t)k5, idx.end(),
                              [&](int32_t a, int32_t b) {
                                float la = std::isfinite(logits[(size_t)a]) ? logits[(size_t)a] : -1e30f;
                                float lb = std::isfinite(logits[(size_t)b]) ? logits[(size_t)b] : -1e30f;
                                return la > lb;
                              });
            for (size_t k = 0; k < k5; ++k) {
              int32_t id = idx[k];
              float lv = logits[(size_t)id];
              float lp = (float)((double)lv - lse);
              std::string raw = (id >= 0 && (size_t)id < model.vocab.size()) ? model.vocab[(size_t)id] : "?";
              dt_top5.push_back({id, lv, lp, raw});
            }
          }
        }

        std::printf("\n[GENERATE %d tokens (arch=%s, temp=%.3f)]:\n", lim, dc.arch.c_str(), temperature);
        std::string gen_text;
        std::vector<int32_t> gen_ids;
        double gpu_sum_ms = 0.0;
        int gpu_steps = 0;
        int df_rounds = 0;
        int df_total_acc = 0;
        int df_total_drafted = 0;
        int df_suffix_hits = 0;
        int df_tree_branch_hits = 0;
        double df_draft_ms = 0.0, df_verify_ms = 0.0, df_inject_ms = 0.0, df_compact_ms = 0.0;
        double df_draft_gpu_ms = 0.0, df_verify_gpu_ms = 0.0, df_inject_gpu_ms = 0.0, df_compact_gpu_ms = 0.0;
        const bool use_df_suffix = (suffix_mode == "1") || (suffix_mode == "auto" && dflash_active);
        strata::dflash::SuffixDrafter df_suffix;
        if (use_df_suffix) {
          df_suffix.reset(pids, next_tok);
        }
        double tg0 = now_ms();
        int32_t ct = next_tok;
        int32_t cp = (int32_t)pf_total_tokens;
        if (dflash_active && temperature <= 0.0f && lim > 0) {
          strata::spec::AdaptiveTreeBudget tree_ctrl(strata::spec::AdaptiveTreeBudget::Config::from_env());
          std::vector<int32_t> draft_toks, verify_toks, verify_preds;
          std::vector<int32_t> acc_nodes, acc_toks, committed;
          while ((int)gen_ids.size() < lim) {
            gen_ids.push_back(ct);
            std::string piece = decode_piece(ct);
            gen_text += piece;
            std::printf("%s", piece.c_str());
            std::fflush(stdout);
            if (model.is_stop_token(ct) || (int)gen_ids.size() >= lim) break;

            int rem = lim - (int)gen_ids.size();
            int B = (int)drafter->cfg.block_size;
            int max_v = std::min(B, (dc.max_seq - 4) - cp);
            max_v = std::min(max_v, rem + 1);
            if (max_v <= 1) {
              double ti_f = now_ms(), i_f_us = 0.0;
              drafter->flush_pending_inject(&i_f_us);
              if (i_f_us > 0.0) { df_inject_ms += (now_ms() - ti_f); df_inject_gpu_ms += i_f_us / 1000.0; }
              double gu = 0.0;
              ct = eng.forward_token(ct, cp++, &gu);
              gpu_sum_ms += gu / 1000.0;
              gpu_steps++;
              continue;
            }
            strata::dflash::SuffixProposal sprop;
            bool used_suffix = false;
            double td_s = now_ms();
            double d_us = 0.0;
            if (use_df_suffix) {
              sprop = df_suffix.peek_exact(ct, max_v);
              if (sprop.has_draft()) {
                draft_toks.assign(sprop.ids.begin() + 1, sprop.ids.end());
                used_suffix = true;
                df_suffix_hits++;
              }
            }
            int n_draft = 0;
            int32_t bonus_tok = 0;
            int n_acc = 0;
            acc_nodes.clear();
            acc_toks.clear();
            if (eng.is_verify_tree_enabled()) {
              strata::dflash::DFlashTree tree;
              if (!used_suffix) {
                int max_tree_nodes = std::min(eng.verify_max_m(), (dc.max_seq - 4) - cp);
                auto tb = tree_ctrl.current_budget(max_tree_nodes, max_v - 1);
                drafter->draft_tree_block(ct, cp, tb.max_nodes, tb.max_depth, eng, tree, &d_us);
                df_draft_ms += (now_ms() - td_s);
                df_draft_gpu_ms += d_us / 1000.0;
              } else {
                double ti_f = now_ms(), i_f_us = 0.0;
                drafter->flush_pending_inject(&i_f_us);
                if (i_f_us > 0.0) { df_inject_ms += (now_ms() - ti_f); df_inject_gpu_ms += i_f_us / 1000.0; }
                int nd = std::min<int>((int)draft_toks.size(), max_v - 1);
                strata::dflash::make_dflash_chain_tree(ct, draft_toks.data(), nd, tree);
              }
              n_draft = std::max(0, tree.count - 1);
              double tv_s = now_ms();
              double v_us = 0.0;
              eng.verify_tree_dflash(tree.tokens, tree.depth, tree.mask, tree.count, cp, verify_preds, &v_us, log_fp);
              df_verify_ms += (now_ms() - tv_s);
              df_verify_gpu_ms += v_us / 1000.0;
              gpu_sum_ms += v_us / 1000.0;
              gpu_steps++;
              n_acc = strata::dflash::verify_dflash2_tree_greedy(tree, verify_preds.data(), acc_nodes, acc_toks, bonus_tok);
            } else {
              if (!used_suffix) {
                drafter->draft_block(ct, cp, eng, draft_toks, &d_us);
                df_draft_ms += (now_ms() - td_s);
                df_draft_gpu_ms += d_us / 1000.0;
              } else {
                double ti_f = now_ms(), i_f_us = 0.0;
                drafter->flush_pending_inject(&i_f_us);
                if (i_f_us > 0.0) { df_inject_ms += (now_ms() - ti_f); df_inject_gpu_ms += i_f_us / 1000.0; }
              }

              n_draft = std::min<int>((int)draft_toks.size(), max_v - 1);
              verify_toks.clear();
              verify_toks.reserve((size_t)(1 + n_draft));
              verify_toks.push_back(ct);
              for (int i = 0; i < n_draft; ++i) verify_toks.push_back(draft_toks[(size_t)i]);

              double tv_s = now_ms();
              double v_us = 0.0;
              eng.verify_block_dflash(verify_toks.data(), 1 + n_draft, cp, verify_preds, &v_us, log_fp);
              df_verify_ms += (now_ms() - tv_s);
              df_verify_gpu_ms += v_us / 1000.0;
              gpu_sum_ms += v_us / 1000.0;
              gpu_steps++;

              n_acc = strata::dflash::compute_dflash_accept(draft_toks.data(), n_draft, verify_preds.data(), bonus_tok);
              acc_toks.assign(draft_toks.begin(), draft_toks.begin() + n_acc);
            }
            int n_commit = n_acc + 1;

            if (eng.is_verify_tree_enabled()) {
              double tc_s = now_ms(), c_us = 0.0;
              if (eng.compact_tree_state(acc_nodes.data(), n_commit, cp, &c_us)) {
                df_tree_branch_hits++;
                df_compact_ms += (now_ms() - tc_s);
                df_compact_gpu_ms += c_us / 1000.0;
              }
            }

            double ti_s = now_ms();
            double i_us = 0.0;
            drafter->defer_inject_context_ver(n_commit, cp, &i_us);
            if (i_us > 0.0) {
              df_inject_ms += (now_ms() - ti_s);
              df_inject_gpu_ms += i_us / 1000.0;
            }

            df_rounds++;
            df_total_acc += n_acc;
            df_total_drafted += n_draft;
            if (!used_suffix && eng.is_verify_tree_enabled()) {
              tree_ctrl.observe(n_acc, n_draft);
            }
            if (use_df_suffix) {
              int next_cur = (used_suffix && n_acc >= 4) ? (sprop.tentative_cursor + n_acc + 1) : -1;
              committed.clear();
              committed.reserve((size_t)(n_acc + 1));
              for (int i = 0; i < n_acc; ++i) committed.push_back(acc_toks[(size_t)i]);
              committed.push_back(bonus_tok);
              df_suffix.commit((int)committed.size(), committed.data(), next_cur);
              if (used_suffix) df_suffix.note_suffix_outcome(n_acc);
              else df_suffix.tick_dflash_round();
            }

            bool stop_hit = false;
            for (int i = 0; i < n_acc; ++i) {
              int32_t dt = acc_toks[(size_t)i];
              gen_ids.push_back(dt);
              std::string dp = decode_piece(dt);
              gen_text += dp;
              std::printf("%s", dp.c_str());
              std::fflush(stdout);
              if (model.is_stop_token(dt) || (int)gen_ids.size() >= lim) { stop_hit = true; break; }
            }
            cp += n_commit;
            ct = bonus_tok;
            if (stop_hit) break;
          }
          drafter->discard_pending_inject();
        } else {
          for (int s = 0; s < lim; ++s) {
            gen_ids.push_back(ct);
            // Queue the next step first: the text is decoded and written while the GPU works.
            const bool last = model.is_stop_token(ct) || s + 1 == lim;
            const bool use_gpu_tk = (!last && temperature > 0.0f && eng.can_use_gpu_topk(top_k));
            const bool queued = !last && (use_gpu_tk ? eng.forward_token_topk_begin(ct, cp, top_k)
                                                     : eng.forward_token_begin(ct, cp));
            std::string piece = decode_piece(ct);
            gen_text += piece;
            std::printf("%s", piece.c_str());
            std::fflush(stdout);
            if (last) break;
            double gu = 0.0;
            if (queued && use_gpu_tk) {
              ct = eng.forward_token_topk_finish(temperature, top_p, rng, &gu);
            } else {
              ct = queued ? eng.forward_token_finish(&gu) : eng.forward_token(ct, cp, &gu);
              if (temperature > 0.0f) ct = eng.sample_last_logits(temperature, top_p, top_k, rng);
            }
            cp++;
            capture_dump_logits();
            gpu_sum_ms += gu / 1000.0;
            gpu_steps++;
          }
        }
        double tg_ms = now_ms() - tg0;
        // The first token comes from the prefill: |tg_ms| covers the decode steps behind the other N-1.
        double e2e_tps = (tg_ms > 0.0 && gen_ids.size() > 1) ? (1000.0 * (double)(gen_ids.size() - 1) / tg_ms) : 0.0;
        double mean_gpu_ms = gpu_steps > 0 ? (gpu_sum_ms / gpu_steps) : 0.0;
        double gpu_only_tps = mean_gpu_ms > 0.0 ? (1000.0 / mean_gpu_ms) : e2e_tps;
        double df_mean_acc = df_rounds > 0 ? ((double)(df_total_acc + df_rounds) / (double)df_rounds) : 0.0;
        double df_acc_rate = df_total_drafted > 0 ? (100.0 * df_total_acc / df_total_drafted) : 0.0;
        if (df_rounds > 0) {
          if (eng.is_verify_tree_enabled()) {
            std::printf("\n[DFLASH2] rounds=%d total_gen=%zu mean_accept=%.2f accept_rate=%.2f%% suffix_hits=%d/%d "
                        "tree=1(M=%d) branch_hits=%d/%d compact_ms=%.2f(gpu=%.2f) "
                        "draft_ms=%.2f(gpu=%.2f) verify_ms=%.2f(gpu=%.2f) inject_ms=%.2f(gpu=%.2f) e2e_tps=%.2f\n",
                        df_rounds, gen_ids.size(), df_mean_acc, df_acc_rate, df_suffix_hits, df_rounds,
                        eng.verify_max_m(), df_tree_branch_hits, df_rounds, df_compact_ms, df_compact_gpu_ms,
                        df_draft_ms, df_draft_gpu_ms, df_verify_ms, df_verify_gpu_ms,
                        df_inject_ms, df_inject_gpu_ms, e2e_tps);
          } else {
            std::printf("\n[DFLASH2] rounds=%d total_gen=%zu mean_accept=%.2f accept_rate=%.2f%% suffix_hits=%d/%d "
                        "draft_ms=%.2f(gpu=%.2f) verify_ms=%.2f(gpu=%.2f) inject_ms=%.2f(gpu=%.2f) e2e_tps=%.2f\n",
                        df_rounds, gen_ids.size(), df_mean_acc, df_acc_rate, df_suffix_hits, df_rounds,
                        df_draft_ms, df_draft_gpu_ms, df_verify_ms, df_verify_gpu_ms,
                        df_inject_ms, df_inject_gpu_ms, e2e_tps);
          }
        }
        size_t disp_per_tok = eng.full_items.size();
        if (disp_per_tok == 0) {
          disp_per_tok = eng.prefix_items.size() + eng.head_items.size();
          for (const auto& lv : eng.staging_layer_items) disp_per_tok += lv.size();
        }
        if (!dump_logits_path.empty() && dumped_steps > 0) {
          FILE* dfp = std::fopen(dump_logits_path.c_str(), "wb");
          if (dfp) {
            const uint32_t hdr[3] = {0x53544C47u, dc.vocab_size, dumped_steps}; // "STLG"
            std::fwrite(hdr, sizeof(uint32_t), 3, dfp);
            std::fwrite(dumped_logits.data(), sizeof(float), dumped_logits.size(), dfp);
            std::fclose(dfp);
            std::printf("\n[DUMP-LOGITS] wrote %u steps x %u vocab to %s\n",
                        dumped_steps, dc.vocab_size, dump_logits_path.c_str());
          } else {
            std::fprintf(stderr, "[WARN] --dump-logits failed to open %s for writing\n", dump_logits_path.c_str());
          }
        }
        std::printf("\n\n=== DENSE TRANSFORMER SUMMARY ===\n");
        std::printf("  Arch              : %s\n", dc.arch.c_str());
        std::printf("  Prompt (%zu tok)  : %.2f ms (%.2f tok/s)\n", pids.size(), pp_ms, pp_ms > 0 ? 1000.0 * pids.size() / pp_ms : 0.0);
        std::printf("  Decode (%zu tok)  : %.2f ms | E2E = %.2f tok/s | GPU-only = %.2f tok/s (%.2f ms/tok)\n",
                    gen_ids.size(), tg_ms, e2e_tps, gpu_only_tps, mean_gpu_ms);
        if (!json_out.empty()) {
          char tk_buf[256] = {};
          hrx_hal_runtime_target_key(rt, tk_buf, sizeof(tk_buf));
          const char* env_spin = std::getenv("STRATA_HRX_COMPLETION_SPIN_NS");
          const double eff_bw_gbs = (mean_gpu_ms > 0.0)
                                        ? ((double)eng.resident_vram_bytes / (mean_gpu_ms * 1.0e6))
                                        : 0.0;
          std::ofstream jf(json_out);
          jf << "{\n  \"schema\": \"strata-hrx-telemetry-v1\",\n"
             << "  \"target_key\": \"" << json_escape(tk_buf) << "\",\n"
             << "  \"completion_spin_ns\": " << ((env_spin && env_spin[0]) ? env_spin : "0") << ",\n"
             << "  \"kv_offload\": \"" << strata::dt::kv_offload_name(eng.kv_offload_mode) << "\",\n"
             << "  \"effective_bw_gbs\": " << std::fixed << std::setprecision(2) << eff_bw_gbs << ",\n"
             << "  \"arch\": \"" << json_escape(dc.arch) << "\",\n"
             << "  \"model\": \"" << json_escape(model_path) << "\",\n"
             << "  \"max_seq\": " << dc.max_seq << ",\n"
             << "  \"prompt_tokens\": " << pids.size() << ",\n"
             << "  \"prefill_chunk\": " << eng.prefill_chunk << ",\n"
             << "  \"pp_tokens\": " << pids.size() << ",\n"
             << "  \"pp_ms\": " << std::fixed << std::setprecision(2) << pp_ms << ",\n"
             << "  \"pp_tps\": " << pp_tps << ",\n"
             << "  \"pp_gpu_ms\": " << pp_gpu_ms << ",\n"
             << "  \"pp_gpu_tps\": " << pp_gpu_tps << ",\n"
             << "  \"decode_steps\": " << gen_ids.size() << ",\n"
             << "  \"prompt_ms\": " << std::fixed << std::setprecision(2) << pp_ms << ",\n"
             << "  \"decode_total_ms\": " << tg_ms << ",\n"
             << "  \"e2e_tps\": " << e2e_tps << ",\n"
             << "  \"gpu_only_tps\": " << gpu_only_tps << ",\n"
             << "  \"mean_gpu_ms\": " << mean_gpu_ms << ",\n"
             << "  \"dispatches_per_token\": " << disp_per_tok << ",\n"
             << "  \"resident_vram_bytes\": " << eng.resident_vram_bytes << ",\n"
             << "  \"vram_gib\": " << std::setprecision(3) << (eng.resident_vram_bytes / (1024.0 * 1024.0 * 1024.0)) << ",\n"
             << "  \"kv_type\": \"" << strata::dt::kv_type_name(eng.kv_type) << "\",\n"
             << "  \"kv_swa_ring\": " << eng.kv_swa_ring_cap << ",\n"
             << "  \"kv_vram_mib\": " << std::fixed << std::setprecision(1) << (eng.kv_vram_bytes / (1024.0 * 1024.0)) << ",\n"
             << "  \"kv_gtt_mib\": " << (eng.kv_gtt_bytes / (1024.0 * 1024.0)) << ",\n"
             << "  \"dflash_enabled\": " << (dflash_active ? "true" : "false") << ",\n"
             << "  \"dflash_rounds\": " << df_rounds << ",\n"
             << "  \"dflash_mean_accept\": " << std::setprecision(2) << df_mean_acc << ",\n"
             << "  \"dflash_accept_rate\": " << df_acc_rate << ",\n"
             << "  \"dflash_draft_ms\": " << df_draft_ms << ",\n"
             << "  \"dflash_verify_ms\": " << df_verify_ms << ",\n"
             << "  \"dflash_inject_ms\": " << df_inject_ms << ",\n"
             << "  \"oracle_top5\": [";
          for (size_t i = 0; i < dt_top5.size(); ++i) {
            if (i > 0) jf << ", ";
            jf << "{\"id\": " << dt_top5[i].id
               << ", \"logit\": " << std::fixed << std::setprecision(4) << dt_top5[i].logit
               << ", \"logprob\": " << dt_top5[i].logprob
               << ", \"raw\": \"" << json_escape(dt_top5[i].raw) << "\"}";
          }
          jf << "],\n"
             << "  \"generated_ids\": [";
          for (size_t i = 0; i < gen_ids.size(); ++i) {
            if (i > 0) jf << ", ";
            jf << gen_ids[i];
          }
          jf << "],\n"
             << "  \"generated_text\": \"" << json_escape(gen_text) << "\"\n}\n";
        }
      }
    }
  }
  return rc;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
#endif
  std::vector<std::string> args = get_utf8_args(argc, argv);
  std::string device_uri;
  std::string model_path;
  std::string ngram_path;
  std::string json_out;
  std::string dump_logits_path;
  std::string mmproj_path;
  std::vector<std::string> image_paths;
  std::string dump_vision_embd_path;
  uint32_t image_max_pixels = 0;
  std::string prompt_text;
  std::string prompt_file;
  std::vector<int32_t> prompt_ids = {760, 6511, 314, 6124, 369}; // "The capital of Japan is"
  bool has_prompt_ids = false;
  bool serve_stdio = false;
  int max_tokens = 32;
  int max_seq = 4096;
  int vram_budget_mb = 0;
  int prefill_chunk = 0; // 0 = auto (512/256 for Qwen4, 256/128 for Dense); 1 = legacy T=1 sequential prefill
  std::string prefill_wmma_mode = "auto"; // auto | on | off
  int bench_pp = 0;
  int bench_pp_iters = 5; // cold + extra warmup + N warm median runs
  bool profile_pf = false;
  bool profile_pf_ops = false;
  std::string offload_policy = "auto";
  std::string kv_type_str = "f16";
  std::string kv_offload_str = "auto";
  std::string dflash_path;
  int dflash_block = 0;
  std::string dflash_vram_mode_str = "zero_steal";
  std::string suffix_mode = "auto";
  std::string iq_repack_mode = "auto";
  int prefix_slots = 1;
  std::string prefix_cache_dir;
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  int64_t seed = -1;
  bool use_dp4a = false;
  bool use_dp4a_all = false;
  bool use_fuse_v2 = false;
  bool use_fuse_v3 = false;
  bool debug_layers = false;
  int mtp_k = 0;
  int draft_vocab = 0;
  std::string draft_vocab_mode = "prefix";
  std::string draft_vocab_file;
  bool mtp_exact_kv = false;
  bool mtp_hnorm_pooled = false;
  bool use_suffix = true;
  bool bench_synth = false;
  bool check_oracle = true;

  if (const char* env_dev = std::getenv("STRATA_HRX_DEVICE")) {
    if (env_dev[0] != '\0') device_uri = env_dev;
  }
  if (const char* env_model = std::getenv("STRATA_HRX_MODEL")) {
    if (env_model[0] != '\0') model_path = env_model;
  }
  if (const char* env_ngram = std::getenv("STRATA_HRX_NGRAM")) {
    if (env_ngram[0] != '\0') ngram_path = env_ngram;
  }
  if (const char* env_ms = std::getenv("STRATA_HRX_MAX_SEQ")) {
    if (env_ms[0] != '\0') max_seq = std::atoi(env_ms);
  }
  if (const char* env_vb = std::getenv("STRATA_HRX_VRAM_BUDGET_MB")) {
    if (env_vb[0] != '\0') vram_budget_mb = std::atoi(env_vb);
  }
  if (const char* env_of = std::getenv("STRATA_HRX_OFFLOAD")) {
    if (env_of[0] != '\0') offload_policy = env_of;
  }
  if (const char* env_kvt = std::getenv("STRATA_HRX_KV_TYPE")) {
    if (env_kvt[0] != '\0') kv_type_str = env_kvt;
  }
  if (const char* env_kvo = std::getenv("STRATA_HRX_KV_OFFLOAD")) {
    if (env_kvo[0] != '\0') kv_offload_str = env_kvo;
  }
  if (const char* env_df = std::getenv("STRATA_HRX_DFLASH")) {
    if (env_df[0] != '\0') dflash_path = env_df;
  }
  if (const char* env_dfb = std::getenv("STRATA_HRX_DFLASH_BLOCK")) {
    if (env_dfb[0] != '\0') dflash_block = std::atoi(env_dfb);
  }
  if (const char* env_dfvm = std::getenv("STRATA_HRX_DFLASH_VRAM_MODE")) {
    if (env_dfvm[0] != '\0') dflash_vram_mode_str = env_dfvm;
  }
  if (const char* env_suf = std::getenv("STRATA_HRX_SUFFIX")) {
    if (env_suf[0] != '\0') suffix_mode = env_suf;
  }
  if (const char* env_rp = std::getenv("STRATA_HRX_IQ_REPACK")) {
    if (env_rp[0] != '\0') iq_repack_mode = env_rp;
  }
  if (const char* env_ps = std::getenv("STRATA_HRX_PREFIX_SLOTS")) {
    if (env_ps[0] != '\0') prefix_slots = std::max(1, std::atoi(env_ps));
  }
  if (const char* env_pcd = std::getenv("STRATA_HRX_PREFIX_CACHE_DIR")) {
    if (env_pcd[0] != '\0') prefix_cache_dir = env_pcd;
  }
  if (const char* env_pc = std::getenv("STRATA_HRX_PREFILL_CHUNK")) {
    if (env_pc[0] != '\0') prefill_chunk = std::atoi(env_pc);
  }
  if (const char* env_pw = std::getenv("STRATA_HRX_PREFILL_WMMA")) {
    if (env_pw[0] != '\0') prefill_wmma_mode = env_pw;
  }
  if (const char* env_bpi = std::getenv("STRATA_HRX_BENCH_PP_ITERS")) {
    bench_pp_iters = std::atoi(env_bpi);
    if (bench_pp_iters < 0) bench_pp_iters = 0;
  }
  if (const char* env_ppf = std::getenv("STRATA_HRX_PROFILE_PF")) {
    std::string sv(env_ppf);
    if (sv == "1") profile_pf = true;
    else if (sv == "2") { profile_pf = true; profile_pf_ops = true; }
  }
  if (const char* env_tj = std::getenv("STRATA_HRX_TELEMETRY_JSON")) {
    if (env_tj[0] != '\0') json_out = env_tj;
  }
  if (const char* env_dp4a = std::getenv("STRATA_HRX_DP4A")) {
    if (std::string(env_dp4a) == "1") use_dp4a = true;
  }
  if (const char* env_all = std::getenv("STRATA_HRX_DP4A_ALL")) {
    if (std::string(env_all) == "1") use_dp4a_all = true;
  }
  if (const char* env_f2 = std::getenv("STRATA_HRX_FUSE_V2")) {
    if (std::string(env_f2) == "1") { use_dp4a = true; use_dp4a_all = true; use_fuse_v2 = true; }
  }
  if (const char* env_f3 = std::getenv("STRATA_HRX_FUSE_V3")) {
    if (std::string(env_f3) == "1") { use_dp4a = true; use_dp4a_all = true; use_fuse_v2 = true; use_fuse_v3 = true; }
  }
  if (const char* em = std::getenv("STRATA_HRX_MTP")) mtp_k = std::atoi(em);
  if (const char* ek = std::getenv("STRATA_HRX_MTP_EXACT_KV")) { if (std::string(ek) == "1") mtp_exact_kv = true; }
  if (const char* eh = std::getenv("STRATA_HRX_MTP_HNORM")) { if (std::string(eh) == "pooled") mtp_hnorm_pooled = true; }
  if (const char* es = std::getenv("STRATA_HRX_SUFFIX")) { if (std::string(es) == "0") use_suffix = false; }
  if (const char* edv = std::getenv("STRATA_HRX_DRAFT_VOCAB")) draft_vocab = std::atoi(edv);
  if (const char* edvm = std::getenv("STRATA_HRX_DRAFT_VOCAB_MODE")) { if (edvm[0] != '\0') draft_vocab_mode = edvm; }
  if (const char* edvf = std::getenv("STRATA_HRX_DRAFT_VOCAB_FILE")) { if (edvf[0] != '\0') draft_vocab_file = edvf; }

  for (size_t i = 1; i < args.size(); ++i) {
    const std::string& a = args[i];
    if (a == "--help" || a == "-h") {
      std::printf(
          "Strata HRX-Loom E2E Engine (version " STRATA_HRX_VERSION ")\n"
          "Usage: strata_hrx_mtp [options]\n"
          "  --device <uri>          HAL device URI (env: STRATA_HRX_DEVICE, auto-detected via amdf-info if omitted)\n"
          "  --model <path.gguf>     Main GGUF shard 1 (required, env: STRATA_HRX_MODEL)\n"
          "  --ngram <path.gguf>     PLE ngram/engram GGUF (env: STRATA_HRX_NGRAM, 'auto' or omitted to auto-detect)\n"
          "  --prompt <text>         UTF-8 text prompt (encoded with built-in GGUF BPE tokenizer)\n"
          "  --prompt-file <path>    Read UTF-8 text prompt from file\n"
          "  --prompt-ids <i,j,...>  Comma-separated input token IDs\n"
          "  --serve-stdio           Keep model resident in VRAM and serve JSON-lines requests on stdin/stdout\n"
          "  --max-tokens <N>        Maximum generated tokens (default: 32)\n"
          "  --max-seq <N>           KV cache / RoPE capacity (default: 4096, range: 256..65536, env: STRATA_HRX_MAX_SEQ)\n"
          "  --prefill-chunk <N>     Batch prefill chunk size (0=auto, 1=legacy T=1 seq, env: STRATA_HRX_PREFILL_CHUNK)\n"
          "  --prefill-wmma <mode>   RDNA4 WMMA prefill mode: auto|on|off (default: auto, env: STRATA_HRX_PREFILL_WMMA)\n"
          "  --bench-pp <N>          Run pure prefill benchmark on N tokens (1 cold + warm median) and print [BENCH-PP]\n"
          "  --bench-pp-iters <N>    Warm median iterations for --bench-pp (default: 5, env: STRATA_HRX_BENCH_PP_ITERS)\n"
          "  --vram-budget-mb <N>    VRAM budget in MiB (0 = auto from HAL free VRAM with OS margin, env: STRATA_HRX_VRAM_BUDGET_MB)\n"
          "  --offload <mode>        Weight offload policy: auto|gtt|staging|none (default: auto, env: STRATA_HRX_OFFLOAD)\n"
          "  --kv-type <type>        Dense KV cache type: f32|f16|q8_0|q4_0|fp8|q4rot (env: STRATA_HRX_KV_TYPE)\n"
          "  --kv-offload <mode>     Dense KV cache placement: auto|vram|gtt (default: auto, env: STRATA_HRX_KV_OFFLOAD)\n"
          "  --dflash <path.gguf>    DFlash-2 block-diffusion drafter GGUF (env: STRATA_HRX_DFLASH)\n"
          "  --dflash-block <N>      Override DFlash-2 block size (default: GGUF dflash.block_size, env: STRATA_HRX_DFLASH_BLOCK)\n"
          "  --dflash-vram-mode <m>  DFlash-2 VRAM policy: zero_steal|gtt|reserve (default: zero_steal, env: STRATA_HRX_DFLASH_VRAM_MODE)\n"
          "  --temp <F>              Sampling temperature (<=0: greedy GPU argmax/MTP; >0: T=1 nucleus sampling)\n"
          "  --temperature <F>       Alias for --temp\n"
          "  --top-p <F>             Nucleus sampling cumulative probability (default: 1.0)\n"
          "  --top-k <K>             Top-K sampling cutoff (0 = disabled, default: 0)\n"
          "  --seed <N>              RNG seed for sampling (-1 = random, default: -1)\n"
          "  --dp4a | --dp4a-all | --dp4a-max | --dp4a-ultra | --no-dp4a\n"
          "  --mtp <0|3>             Enable reusable SpeculativeGate MTP (3 = blk.40 + T=4 verify-commit)\n"
          "  --draft-vocab <K>       Fast BPE-prefix draft LM head vocab size (0=full; target always verifies full vocab)\n"
          "  --draft-vocab-mode <m>  Draft vocab selection mode: prefix|bilingual (env: STRATA_HRX_DRAFT_VOCAB_MODE)\n"
          "  --draft-vocab-file <f>  Load draft vocab token IDs from file (env: STRATA_HRX_DRAFT_VOCAB_FILE)\n"
          "  --mtp-hnorm <mode>      MTP hidden RMSNorm scope: stream|pooled (default: stream; pooled matches Strata v0.2.37)\n"
          "  --suffix / --no-suffix  Zero-VRAM prompt/history SuffixDrafter hybrid cascade (default: on)\n"
          "  --exact-kv              Sync blk.40 KV cache strictly on full-accept steps\n"
          "  --bench-synth           Run steady-state high-acceptance tg128 benchmark after decode\n"
          "  --iq-repack <mode>      IQ expert weight repack mode (env: STRATA_HRX_IQ_REPACK)\n"
          "  --prefix-slots <N>      Number of KV prefix cache slots (default: 4)\n"
          "  --prefix-cache-dir <d>  Directory for persistent KV prefix cache\n"
          "  --debug-layers          Print per-layer debug diagnostics\n"
          "  --no-oracle             Skip top-5 logit download after prompt\n"
          "  --json-out <file.json>  Save structured metrics & token IDs for verify_gate.py\n"
          "  --telemetry-json <file> Alias of --json-out (env: STRATA_HRX_TELEMETRY_JSON)\n"
          "  --dump-logits <file>    Dump raw FP32 logits (prefill + decode steps) for synthetic GPU verification\n"
          "  --mmproj <file.gguf>    Multimodal vision projector GGUF (Zero-VRAM-Steal AMD streaming ViT, 0 B permanent VRAM)\n"
          "  --image <file|data-uri> Input image (JPEG/PNG/PPM/BMP/RGB or data:...;base64,); repeatable for multi-image\n"
          "  --image-max-pixels <N>  Dynamic aspect-ratio max pixels for 2D-RoPE ViTs (0=fixed image_size)\n"
          "  --dump-vision-embd <f>  Dump encoded FP32 vision embeddings [n_tok, dim] to binary file\n"
          "  --version               Print version and exit\n"
          "Env toggles: STRATA_HRX_KERNEL_DIR STRATA_HRX_LOOM_BIN_DIR STRATA_HRX_COMPLETION_SPIN_NS STRATA_HRX_VRAM_MARGIN_MB STRATA_HRX_BARRIER_SCOPE=1 STRATA_HRX_BARRIER_MODE=2 STRATA_HRX_MMAP=1 STRATA_HRX_PROFILE=1 STRATA_HRX_PROFILE_T4=1\n");
      return 0;
    } else if (a == "--version") {
      std::printf("strata_hrx_mtp " STRATA_HRX_VERSION " (HRX-Loom portable 3-target gfx1201/gfx11-generic/gfx942)\n");
      return 0;
    } else if (a == "--device" && i + 1 < args.size()) device_uri = args[++i];
    else if (a == "--model" && i + 1 < args.size()) model_path = args[++i];
    else if (a == "--ngram" && i + 1 < args.size()) ngram_path = args[++i];
    else if (a == "--max-tokens" && i + 1 < args.size()) max_tokens = std::atoi(args[++i].c_str());
    else if (a == "--max-seq" && i + 1 < args.size()) max_seq = std::atoi(args[++i].c_str());
    else if (a == "--prefill-chunk" && i + 1 < args.size()) prefill_chunk = std::atoi(args[++i].c_str());
    else if (a == "--prefill-wmma" && i + 1 < args.size()) prefill_wmma_mode = args[++i];
    else if (a == "--bench-pp" && i + 1 < args.size()) bench_pp = std::atoi(args[++i].c_str());
    else if (a == "--bench-pp-iters" && i + 1 < args.size()) bench_pp_iters = std::max(0, std::atoi(args[++i].c_str()));
    else if (a == "--vram-budget-mb" && i + 1 < args.size()) vram_budget_mb = std::atoi(args[++i].c_str());
    else if (a == "--offload" && i + 1 < args.size()) offload_policy = args[++i];
    else if (a == "--kv-type" && i + 1 < args.size()) kv_type_str = args[++i];
    else if (a == "--kv-offload" && i + 1 < args.size()) kv_offload_str = args[++i];
    else if (a == "--dflash" && i + 1 < args.size()) dflash_path = args[++i];
    else if (a == "--dflash-block" && i + 1 < args.size()) dflash_block = std::atoi(args[++i].c_str());
    else if (a == "--dflash-vram-mode" && i + 1 < args.size()) dflash_vram_mode_str = args[++i];
    else if ((a == "--temp" || a == "--temperature") && i + 1 < args.size()) temperature = (float)std::atof(args[++i].c_str());
    else if (a == "--top-p" && i + 1 < args.size()) top_p = (float)std::atof(args[++i].c_str());
    else if (a == "--top-k" && i + 1 < args.size()) top_k = std::atoi(args[++i].c_str());
    else if (a == "--seed" && i + 1 < args.size()) seed = std::atoll(args[++i].c_str());
    else if ((a == "--json-out" || a == "--telemetry-json") && i + 1 < args.size()) json_out = args[++i];
    else if (a == "--dump-logits" && i + 1 < args.size()) dump_logits_path = args[++i];
    else if (a == "--mmproj" && i + 1 < args.size()) mmproj_path = args[++i];
    else if (a == "--image" && i + 1 < args.size()) image_paths.push_back(args[++i]);
    else if (a == "--image-max-pixels" && i + 1 < args.size()) image_max_pixels = (uint32_t)std::max(0, std::atoi(args[++i].c_str()));
    else if (a == "--dump-vision-embd" && i + 1 < args.size()) dump_vision_embd_path = args[++i];
    else if (a == "--dp4a") use_dp4a = true;
    else if (a == "--dp4a-all") { use_dp4a = true; use_dp4a_all = true; }
    else if (a == "--dp4a-max") { use_dp4a = true; use_dp4a_all = true; use_fuse_v2 = true; }
    else if (a == "--dp4a-ultra") { use_dp4a = true; use_dp4a_all = true; use_fuse_v2 = true; use_fuse_v3 = true; }
    else if (a == "--no-dp4a") { use_dp4a = false; use_dp4a_all = false; use_fuse_v2 = false; use_fuse_v3 = false; }
    else if (a == "--debug-layers") debug_layers = true;
    else if (a == "--mtp" && i + 1 < args.size()) mtp_k = std::atoi(args[++i].c_str());
    else if (a == "--draft-vocab" && i + 1 < args.size()) draft_vocab = std::atoi(args[++i].c_str());
    else if (a == "--draft-vocab-mode" && i + 1 < args.size()) draft_vocab_mode = args[++i];
    else if (a == "--draft-vocab-file" && i + 1 < args.size()) draft_vocab_file = args[++i];
    else if (a == "--mtp-hnorm" && i + 1 < args.size()) { std::string hm = args[++i]; mtp_hnorm_pooled = (hm == "pooled"); }
    else if (a == "--suffix") {
      if (i + 1 < args.size()) {
        const std::string& nx = args[i + 1];
        if (nx == "auto" || nx == "0" || nx == "1" || nx == "on" || nx == "off") {
          ++i;
          suffix_mode = (nx == "on") ? "1" : ((nx == "off") ? "0" : nx);
          use_suffix = (suffix_mode != "0");
          continue;
        }
      }
      use_suffix = true;
      suffix_mode = "1";
    }
    else if (a == "--no-suffix") { use_suffix = false; suffix_mode = "0"; }
    else if (a == "--iq-repack" && i + 1 < args.size()) iq_repack_mode = args[++i];
    else if (a == "--prefix-slots" && i + 1 < args.size()) prefix_slots = std::max(1, std::atoi(args[++i].c_str()));
    else if (a == "--prefix-cache-dir" && i + 1 < args.size()) prefix_cache_dir = args[++i];
    else if (a == "--exact-kv") mtp_exact_kv = true;
    else if (a == "--bench-synth") bench_synth = true;
    else if (a == "--no-oracle") check_oracle = false;
    else if (a == "--serve-stdio") { serve_stdio = true; check_oracle = false; }
    else if (a == "--prompt" && i + 1 < args.size()) prompt_text = args[++i];
    else if (a == "--prompt-file" && i + 1 < args.size()) prompt_file = args[++i];
    else if (a == "--prompt-ids" && i + 1 < args.size()) {
      has_prompt_ids = true;
      prompt_ids.clear();
      std::stringstream ss(args[++i]);
      std::string item;
      while (std::getline(ss, item, ',')) {
        if (!item.empty()) prompt_ids.push_back(std::atoi(item.c_str()));
      }
    } else if (a == "--device" || a == "--model" || a == "--ngram" || a == "--max-tokens" ||
               a == "--max-seq" || a == "--prefill-chunk" || a == "--prefill-wmma" ||
               a == "--bench-pp" || a == "--bench-pp-iters" || a == "--vram-budget-mb" ||
               a == "--offload" || a == "--kv-type" || a == "--kv-offload" ||
               a == "--dflash" || a == "--dflash-block" || a == "--dflash-vram-mode" ||
               a == "--temp" || a == "--temperature" || a == "--top-p" || a == "--top-k" ||
               a == "--seed" || a == "--json-out" || a == "--telemetry-json" || a == "--dump-logits" ||
               a == "--mmproj" || a == "--image" || a == "--image-max-pixels" ||
               a == "--dump-vision-embd" || a == "--mtp" || a == "--draft-vocab" ||
               a == "--mtp-hnorm" || a == "--iq-repack" || a == "--prefix-slots" ||
               a == "--prefix-cache-dir" || a == "--prompt" || a == "--prompt-file" ||
               a == "--prompt-ids") {
      std::fprintf(stderr, "[WARN] missing value for argument: %s\n", a.c_str());
    } else {
      std::fprintf(stderr, "[WARN] unknown argument (ignored): %s\n", a.c_str());
    }
  }
  if (!prompt_file.empty()) {
    if (!read_utf8_text_file(prompt_file, prompt_text)) {
      std::fprintf(stderr, "FATAL failed to read --prompt-file: %s\n", prompt_file.c_str());
      return 1;
    }
  }

  if (max_seq < 256 || max_seq > 65536) {
    std::fprintf(stderr, "FATAL --max-seq must be in range 256..65536 (got %d)\n", max_seq);
    return 1;
  }
  if (model_path.empty()) {
    std::fprintf(stderr,
                 "FATAL --model <path.gguf> is required (or set STRATA_HRX_MODEL environment variable).\n"
                 "Run with --help for usage information.\n");
    return 1;
  }
  {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(std::filesystem::path(std::u8string(model_path.begin(), model_path.end())), ec)) {
      std::fprintf(stderr, "FATAL model file not found: %s\n", model_path.c_str());
      return 1;
    }
  }
  std::string kernel_dir = resolve_kernel_dir();
  if (kernel_dir.empty()) {
    std::fprintf(stderr,
                 "FATAL could not locate kernels/ directory containing qwen4_layer_ops.loom.\n"
                 "Place kernels/ next to the executable (or its parent directory), or set STRATA_HRX_KERNEL_DIR.\n");
    return 1;
  }
  if (device_uri.empty()) {
    device_uri = detect_amdgpu_device_uri();
    if (device_uri.empty()) {
      std::fprintf(stderr,
                   "FATAL --device <uri> was not specified and auto-detection via amdf-info failed.\n"
                   "Specify --device amdgpu://id/<32-hex> (or set STRATA_HRX_DEVICE), or ensure amdf-info is on PATH / STRATA_HRX_LOOM_BIN_DIR.\n");
      return 1;
    }
  }
  device_uri = apply_amdgpu_uri_options(device_uri);

  // In --serve-stdio mode, redirect engine startup logs to stderr so stdout stays pure JSON-lines
  FILE* json_fp = stdout;
  FILE* log_fp = serve_stdio ? stderr : stdout;
  if (serve_stdio) {
    std::fflush(stdout);
#ifdef _WIN32
    int saved_fd = _dup(1);
    _dup2(2, 1);
    if (saved_fd >= 0) json_fp = _fdopen(saved_fd, "w");
#else
    int saved_fd = dup(1);
    dup2(2, 1);
    if (saved_fd >= 0) json_fp = fdopen(saved_fd, "w");
#endif
    if (!json_fp) {
      std::fprintf(stderr, "FATAL failed to duplicate stdout for --serve-stdio\n");
      return 1;
    }
  }

  GgufFile model;
  if (!model.open(model_path, true)) {
    std::fprintf(stderr, "FATAL failed to open model GGUF: %s\n", model_path.c_str());
    return 1;
  }

  // Branch to generic Dense Transformer engine for gemma2/gemma3/llama/qwen2/qwen3/mistral.
  if (strata::dt::is_dense_arch(model.arch)) {
    int rc = run_dense_transformer(model, model_path, device_uri, kernel_dir, max_seq,
                                   vram_budget_mb, offload_policy, prefill_chunk, prefill_wmma_mode, bench_pp, bench_pp_iters, profile_pf, profile_pf_ops,
                                   serve_stdio, json_fp, log_fp,
                                   prompt_text, prompt_ids, has_prompt_ids, max_tokens,
                                   temperature, top_p, top_k, seed, json_out,
                                   kv_type_str, kv_offload_str, dflash_path, dflash_block, dflash_vram_mode_str,
                                   suffix_mode, iq_repack_mode,
                                   prefix_slots, prefix_cache_dir, dump_logits_path,
                                   mmproj_path, image_paths, dump_vision_embd_path, image_max_pixels);
    if (serve_stdio && json_fp && json_fp != stdout) std::fclose(json_fp);
    return rc;
  }

  // Qwen4exp path: auto-discover external ngram/engram GGUF or fall back to single-file embedded PLE.
  bool embedded_ple = false;
  if (is_ngram_auto_str(ngram_path)) {
    namespace fs = std::filesystem;
    std::vector<fs::path> search_dirs;
    fs::path mp(std::u8string(model_path.begin(), model_path.end()));
    search_dirs.push_back(mp.parent_path());
    search_dirs.push_back(mp.parent_path() / "ngram");
    search_dirs.push_back(mp.parent_path().parent_path());
    search_dirs.push_back(mp.parent_path().parent_path() / "ngram");
    bool is_ud = (mp.filename().string().find("UD-") != std::string::npos);
    std::string preferred = is_ud ? "engram-IQ4_NL" : "ngram-Q8_0";
    std::string fallback_pat = is_ud ? "ngram-Q8_0" : "engram-IQ4_NL";
    auto try_find = [&](const std::string& pat) -> std::string {
      for (const auto& dir : search_dirs) {
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) continue;
        for (const auto& ent : fs::directory_iterator(dir, ec)) {
          if (!ent.is_regular_file(ec)) continue;
          auto u8fn = ent.path().filename().u8string();
          std::string fn(u8fn.begin(), u8fn.end());
          if (fn.find(pat) != std::string::npos && ent.path().extension() == ".gguf") {
            auto u8p = ent.path().u8string();
            return std::string(u8p.begin(), u8p.end());
          }
        }
      }
      return {};
    };
    ngram_path = try_find(preferred);
    if (ngram_path.empty()) ngram_path = try_find(fallback_pat);
    if (ngram_path.empty()) {
      auto u8fn = mp.filename().u8string();
      std::string second_fn = strata::dt::resolve_split_second_shard_name(std::string(u8fn.begin(), u8fn.end()));
      if (!second_fn.empty()) {
        fs::path cand = mp.parent_path() / fs::path(std::u8string(second_fn.begin(), second_fn.end()));
        std::error_code ec;
        if (fs::is_regular_file(cand, ec)) {
          auto u8p = cand.u8string();
          ngram_path = std::string(u8p.begin(), u8p.end());
        }
      }
    }
    if (ngram_path.empty()) {
      if (model.tensors.find("per_layer_token_embd.weight") != model.tensors.end()) {
        ngram_path = model_path;
        embedded_ple = true;
      } else {
        std::fprintf(stderr, "FATAL --ngram not provided and no ngram/engram GGUF or embedded PLE found near %s\n", model_path.c_str());
        return 1;
      }
    }
  } else if (ngram_path == model_path) {
    embedded_ple = true;
  }

  std::fprintf(log_fp, "=== Strata HRX-Loom Multi-Model E2E Engine (v" STRATA_HRX_VERSION ") ===\n");
  std::fprintf(log_fp, "  Model  : %s\n  Ngram  : %s%s\n  Device : %s\n  Kernels: %s\n  MaxSeq : %d\n  Mode   : %s\n",
              model_path.c_str(), ngram_path.c_str(), embedded_ple ? " (embedded single-file PLE)" : "",
              device_uri.c_str(), kernel_dir.c_str(), max_seq,
              use_fuse_v3 ? "DP4A-ULTRA (Fuse V3: 734 disp / 641 bar + hc_up+mix+Q8_1 + moe_dn+sh_add overlap!)"
                          : (use_fuse_v2 ? "DP4A-MAX (Fuse V2: -240 quantize/barriers + GDN 1-pass 256-WG + IQ4_XS LDS)"
                                         : (use_dp4a_all ? "DP4A-ALL (All Dense + All 6 MoE DP4A + GDN 128-WG + HC Fused + MinBarrier)"
                                                         : (use_dp4a ? "DP4A-IQ4 (Phase 8)" : "FP32 reference"))));

  GgufFile ngram;
  if (!ngram.open(ngram_path, false)) {
    std::fprintf(stderr, "FATAL failed to open ngram GGUF: %s\n", ngram_path.c_str());
    return 1;
  }
  std::fprintf(log_fp,
               "[GGUF] arch=%s, n_layer=%u, n_embd=%u, n_head=%u, n_head_kv=%u, n_expert=%u, n_expert_used=%u, ctx_len=%u\n",
               model.arch.empty() ? "unknown" : model.arch.c_str(),
               model.meta_n_layer, model.meta_n_embd,
               model.meta_n_head, model.meta_n_head_kv,
               model.meta_n_expert, model.meta_n_expert_used,
               model.meta_ctx_len);
  if ((model.meta_n_layer != 40 && model.meta_n_layer != 41) || model.meta_n_embd != 2048) {
    std::fprintf(stderr,
                 "FATAL unsupported model architecture/shape: arch=%s n_layer=%u n_embd=%u "
                 "(currently requires n_layer==40 or 41 (with MTP blk.40) && n_embd==2048 for Qwen4-35B-A3B).\n",
                 model.arch.empty() ? "unknown" : model.arch.c_str(),
                 model.meta_n_layer, model.meta_n_embd);
    return 1;
  }
  if (!prompt_text.empty() && !has_prompt_ids) {
    prompt_ids = model.encode_text(prompt_text);
    if (prompt_ids.empty()) {
      std::fprintf(stderr, "FATAL encoded prompt is empty\n");
      return 1;
    }
  }
  auto nit = ngram.tensors.find("per_layer_token_embd.weight");
  if (nit == ngram.tensors.end()) {
    std::fprintf(stderr, "FATAL per_layer_token_embd.weight not found in ngram GGUF\n");
    return 1;
  }
  uint64_t ngram_data_off = ngram.data_offset + nit->second.offset;
  std::fprintf(log_fp, "[GGUF] vocab=%zu, merges=%zu, ple_eos=%d, tok_eos=%d, im_end=%d, ngram_data_off=%llu\n",
              model.vocab.size(), model.merge_ranks.size(), model.ple_eos, model.tok_eos, model.tok_im_end, (unsigned long long)ngram_data_off);

  Engine eng;
  eng.kernel_dir = kernel_dir;
  eng.max_seq = max_seq;
  eng.use_dp4a = use_dp4a;
  eng.use_dp4a_all = use_dp4a_all;
  eng.use_fuse_v2 = use_fuse_v2;
  eng.use_fuse_v3 = use_fuse_v3;
  if (mtp_k > 0) {
    if (mtp_k != 3) { std::fprintf(stderr, "FATAL currently only --mtp 3 (T=4) is wired; got %d\n", mtp_k); return 1; }
    auto eh_it = model.tensors.find("blk.40.nextn.eh_proj.weight");
    auto ge_it = model.tensors.find("blk.40.ffn_gate_exps.weight");
    auto ue_it = model.tensors.find("blk.40.ffn_up_exps.weight");
    auto de_it = model.tensors.find("blk.40.ffn_down_exps.weight");
    if (eh_it == model.tensors.end() || ge_it == model.tensors.end() ||
        ue_it == model.tensors.end() || de_it == model.tensors.end()) {
      std::fprintf(stderr, "[WARN] blk.40 MTP weights incomplete in GGUF; safely falling back to T=1 decode.\n");
      mtp_k = 0;
    } else if (eh_it->second.type != GGML_Q4_K) {
      std::fprintf(stderr,
                   "[WARN] blk.40.nextn.eh_proj.weight type %s (id=%u) is not Q4_K (only Q4_K eh_proj kernel is currently wired); safely falling back to T=1 decode.\n",
                   ggml_type_name(eh_it->second.type), eh_it->second.type);
      mtp_k = 0;
    } else {
      bool hc_down_non_q8 = false;
      for (int l = 0; l < 40; ++l) {
        std::string pfx = "blk." + std::to_string(l) + ".";
        auto ia = model.tensors.find(pfx + "hc_attn_down_inject.weight");
        auto ifn = model.tensors.find(pfx + "hc_ffn_down_inject.weight");
        if ((ia != model.tensors.end() && ia->second.type != GGML_Q8_0) ||
            (ifn != model.tensors.end() && ifn->second.type != GGML_Q8_0)) {
          hc_down_non_q8 = true;
          break;
        }
      }
      if (hc_down_non_q8) {
        std::fprintf(stderr,
                     "[WARN] non-Q8_0 hc_*_down_inject.weight detected (T=4 fused kernel requires Q8_0); safely falling back to T=1 decode.\n");
        mtp_k = 0;
      } else {
        eng.load_mtp = true; eng.use_mtp3 = true; eng.mtp_exact_kv = mtp_exact_kv; eng.mtp_hnorm_pooled = mtp_hnorm_pooled; eng.draft_vocab = draft_vocab; eng.draft_vocab_mode = draft_vocab_mode; eng.draft_vocab_file = draft_vocab_file;
        if (!eng.use_dp4a_all) { eng.use_dp4a = eng.use_dp4a_all = eng.use_fuse_v2 = eng.use_fuse_v3 = true; }
      }
    }
  }
  eng.ngram_type = nit->second.type;
  if (eng.ngram_type != GGML_Q8_0 && eng.ngram_type != GGML_IQ4_NL) {
    std::fprintf(stderr, "FATAL unsupported PLE ngram tensor type %s (id=%u); expected Q8_0 or IQ4_NL\n",
                 ggml_type_name(eng.ngram_type), eng.ngram_type);
    return 1;
  }
  if (!eng.use_dp4a_all) {
    bool need_dp4a_all = false;
    for (const auto& kv : model.tensors) {
      const auto& ti = kv.second;
      if ((ti.name.find("_exps.weight") != std::string::npos && Engine::is_kquant_moe(ti.type)) ||
          ti.type == GGML_Q2_K || ti.type == GGML_IQ2_XXS || ti.type == GGML_IQ2_XS ||
          ti.type == GGML_IQ3_XXS || ti.type == GGML_IQ3_S || ti.type == GGML_IQ2_S) {
        need_dp4a_all = true;
        break;
      }
    }
    if (need_dp4a_all) {
      std::fprintf(stderr, "[WARN] K-quant MoE or IQ dense weights detected; auto-enabling --dp4a-all (dp4a-ultra) path.\n");
      eng.use_dp4a = eng.use_dp4a_all = eng.use_fuse_v2 = eng.use_fuse_v3 = true;
    }
  }
  eng.init_mmap(model_path, ngram_path, ngram.file_size);
  char err[512] = {};
  if (hrx_hal_runtime_create(device_uri.c_str(), &eng.rt, err, sizeof(err)) != 0) {
    std::fprintf(stderr, "FATAL runtime_create: %s\n", err);
    return 1;
  }

  // Query free VRAM BEFORE allocating LUTs, GDN states, and KV caches so total_vram_bytes isn't double-subtracted.
  if (!kv_type_str.empty()) {
    strata::dt::KvType kvt = strata::dt::KV_F32;
    if (!strata::dt::parse_kv_type(kv_type_str, kvt)) {
      std::fprintf(stderr, "FATAL invalid --kv-type '%s' (expected f32|f16|q8_0|q4_0|fp8|q4rot)\n", kv_type_str.c_str());
      return 1;
    }
    if (kvt == strata::dt::KV_Q4_0 || kvt == strata::dt::KV_FP8) {
      std::fprintf(stderr, "FATAL --kv-type %s is not supported for qwen4 (QSA) models (use f32|f16|q8_0|q4rot)\n",
                   strata::dt::kv_type_name(kvt));
      return 1;
    }
    eng.kv_type = kvt;
  }
  if (!kv_offload_str.empty()) {
    strata::dt::KvOffloadMode kvm = strata::dt::KV_OFFLOAD_AUTO;
    if (!strata::dt::parse_kv_offload_mode(kv_offload_str, kvm)) {
      std::fprintf(stderr, "FATAL invalid --kv-offload '%s' (expected auto|vram|gtt)\n", kv_offload_str.c_str());
      return 1;
    }
    eng.kv_offload_mode = kvm;
  }
  eng.offload_policy = offload_policy;
  if (offload_policy != "none") {
    eng.vram_budget_bytes = resolve_vram_budget_bytes(eng.rt, vram_budget_mb, log_fp);
  }
  eng.init_luts_and_scratch();
  eng.load_weights(model);
  eng.init_draft_vocab_map(model.vocab, log_fp, model.data_offset, model.file_size);
  int q4_offloaded = (int)(eng.n_moe_gtt + eng.n_moe_staging);
  bool is_q4_offloaded = q4_offloaded > 0;
  eng.use_pf_wmma = resolve_use_pf_wmma(eng.rt, prefill_wmma_mode, log_fp);
  int def_q4_chunk = (eng.use_pf_wmma && !is_q4_offloaded) ? 1024 : 256;
  const uint64_t q4_ws_per_tok = eng.calc_qwen4_pf_workspace_bytes_per_tok(eng.use_pf_wmma, eng.load_mtp && eng.use_mtp3);
  eng.prefill_chunk = strata::dt::resolve_prefill_chunk(eng.rt, prefill_chunk, def_q4_chunk, is_q4_offloaded, q4_ws_per_tok);
  if (prefill_wmma_mode == "auto" && eng.use_pf_wmma && q4_offloaded >= 8 && eng.prefill_chunk <= 64) {
    if (log_fp) {
      std::fprintf(log_fp,
                   "[PREFILL] GTT/staging offload %d layers (>=8) with chunk=%d (<=64); selecting DP4A batch over WMMA for higher throughput.\n",
                   q4_offloaded, eng.prefill_chunk);
    }
    eng.use_pf_wmma = false;
  }
  eng.profile_pf = profile_pf;
  eng.profile_pf_ops = profile_pf_ops;
  uint64_t q4_tot_v = 0, q4_avail_v = 0;
  char q4_verr[128] = {};
  if (hrx_hal_query_vram_info(eng.rt, &q4_tot_v, &q4_avail_v, q4_verr, sizeof(q4_verr)) != 0) q4_avail_v = 0;
  const uint64_t q4_ws_final = eng.calc_qwen4_pf_workspace_bytes_per_tok(eng.use_pf_wmma, eng.load_mtp && eng.use_mtp3);
  std::fprintf(log_fp, "[PREFILL] prefill_chunk=%d (requested=%d, wmma=%s, mtp=%d, avail_mib=%.1f, ws_mib=%.1f, profile_pf=%d)\n",
               eng.prefill_chunk, prefill_chunk, eng.use_pf_wmma ? "ON" : "OFF",
               eng.use_mtp3 ? mtp_k : 0, q4_avail_v / (1024.0 * 1024.0),
               ((double)eng.prefill_chunk * (double)q4_ws_final) / (1024.0 * 1024.0),
               profile_pf ? 1 : 0);
  if (eng.use_moe_staging && !eng.use_dp4a_all) {
    std::fprintf(stderr, "[WARN] MoE DMA staging offload is active; auto-enabling --dp4a-all (dp4a-ultra) path.\n");
    eng.use_dp4a = eng.use_dp4a_all = eng.use_fuse_v2 = eng.use_fuse_v3 = true;
  }
  if (eng.use_moe_staging && eng.use_mtp3) {
    std::fprintf(stderr, "[WARN] MoE DMA staging offload is active; switching MTP=3 to T=1 staged decode for OOM-safe execution.\n");
    eng.use_mtp3 = false;
  }
  double record_us = 0.0;
  eng.build_full_graph(record_us);
  if (eng.use_mtp3) eng.build_mtp_graphs();

  if (const char* env_prof = std::getenv("STRATA_HRX_PROFILE")) {
    if (std::string(env_prof) == "1") {
      // Run 5 warmup + 30 measured executions per kernel symbol (all its dispatches bundled)
      std::unordered_map<std::string, std::vector<hrx_hal_dispatch_desc_t>> groups;
      for (size_t i = 0; i < eng.step_descs.size(); ++i) {
        groups[eng.kernel_sym[eng.step_descs[i].kernel]].push_back(eng.step_descs[i]);
      }
      struct Row { std::string sym; size_t cnt; double p50_ms; double min_ms; };
      std::vector<Row> rows;
      for (auto& kv : groups) {
        hrx_hal_cmdbuf_t* cb = nullptr;
        double rec = 0;
        if (hrx_hal_cmdbuf_create(eng.rt, kv.second.data(), kv.second.size(), 1, &cb, &rec, err, sizeof(err)) != 0) continue;
        for (int w = 0; w < 5; ++w) { double eu = 0; hrx_hal_cmdbuf_execute(eng.rt, cb, &eu, err, sizeof(err)); }
        std::vector<double> ts;
        for (int r = 0; r < 30; ++r) { double eu = 0; hrx_hal_cmdbuf_execute(eng.rt, cb, &eu, err, sizeof(err)); ts.push_back(eu / 1000.0); }
        hrx_hal_cmdbuf_destroy(cb);
        std::sort(ts.begin(), ts.end());
        rows.push_back({kv.first, kv.second.size(), ts[ts.size() / 2], ts[0]});
      }
      std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.p50_ms > b.p50_ms; });
      double sum_ms = 0;
      std::printf("\n=== REAL-WEIGHT PER-KERNEL PROFILE (30 iters, barriers=1) ===\n");
      for (const auto& r : rows) {
        sum_ms += r.p50_ms;
        std::printf("  %-34s  cnt=%3zu  p50=%6.3f ms  min=%6.3f ms  per_call=%6.2f us\n",
                    r.sym.c_str(), r.cnt, r.p50_ms, r.min_ms, (r.p50_ms * 1000.0) / r.cnt);
      }
      std::printf("  %-34s  cnt=%3zu  sum=%6.3f ms\n", "SUM_OF_GROUPS", eng.step_descs.size(), sum_ms);

      // Compare full graph with barriers=1 vs barriers=0 (pure barrier overhead probe)
      for (int bflag = 1; bflag >= 0; --bflag) {
        hrx_hal_cmdbuf_t* cb = nullptr;
        double rec = 0;
        if (hrx_hal_cmdbuf_create(eng.rt, eng.step_descs.data(), eng.step_descs.size(), bflag, &cb, &rec, err, sizeof(err)) != 0) continue;
        for (int w = 0; w < 5; ++w) { double eu = 0; hrx_hal_cmdbuf_execute(eng.rt, cb, &eu, err, sizeof(err)); }
        std::vector<double> ts;
        for (int r = 0; r < 30; ++r) { double eu = 0; hrx_hal_cmdbuf_execute(eng.rt, cb, &eu, err, sizeof(err)); ts.push_back(eu / 1000.0); }
        hrx_hal_cmdbuf_destroy(cb);
        std::sort(ts.begin(), ts.end());
        std::printf("  [FULL GRAPH barriers=%d] p50=%.3f ms (%.2f tok/s) | min=%.3f ms (%.2f tok/s)\n",
                    bflag, ts[ts.size() / 2], 1000.0 / ts[ts.size() / 2], ts[0], 1000.0 / ts[0]);
      }
      return 0;
    }
  }

  if (eng.use_mtp3) {
    if (const char* ep4 = std::getenv("STRATA_HRX_PROFILE_T4")) {
      if (std::string(ep4) == "1") {
        auto prof_graph = [&](const char* label, const std::vector<hrx_hal_dispatch_desc_t>& descs, hrx_hal_cmdbuf_t* full_cb) {
          std::unordered_map<std::string, std::vector<hrx_hal_dispatch_desc_t>> groups;
          for (const auto& d : descs) groups[eng.kernel_sym[d.kernel]].push_back(d);
          struct Row { std::string sym; size_t cnt; double p50_ms; double min_ms; };
          std::vector<Row> rows;
          for (auto& kv : groups) {
            hrx_hal_cmdbuf_t* cb = nullptr; double rec = 0;
            if (hrx_hal_cmdbuf_create(eng.rt, kv.second.data(), kv.second.size(), 1, &cb, &rec, err, sizeof(err)) != 0) continue;
            for (int w = 0; w < 3; ++w) { double eu = 0; hrx_hal_cmdbuf_execute(eng.rt, cb, &eu, err, sizeof(err)); }
            std::vector<double> ts;
            for (int r = 0; r < 15; ++r) { double eu = 0; hrx_hal_cmdbuf_execute(eng.rt, cb, &eu, err, sizeof(err)); ts.push_back(eu / 1000.0); }
            hrx_hal_cmdbuf_destroy(cb);
            std::sort(ts.begin(), ts.end());
            rows.push_back({kv.first, kv.second.size(), ts[ts.size()/2], ts[0]});
          }
          std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b){ return a.p50_ms > b.p50_ms; });
          std::printf("\n=== %s PER-KERNEL PROFILE (15 iters) ===\n", label);
          double sum_ms = 0;
          for (const auto& r : rows) {
            sum_ms += r.p50_ms;
            std::printf("  %-38s cnt=%3zu  p50=%6.3f ms  min=%6.3f ms\n", r.sym.c_str(), r.cnt, r.p50_ms, r.min_ms);
          }
          std::vector<double> fts;
          for (int w = 0; w < 3; ++w) { double eu = 0; hrx_hal_cmdbuf_execute(eng.rt, full_cb, &eu, err, sizeof(err)); }
          for (int r = 0; r < 20; ++r) { double eu = 0; hrx_hal_cmdbuf_execute(eng.rt, full_cb, &eu, err, sizeof(err)); fts.push_back(eu / 1000.0); }
          std::sort(fts.begin(), fts.end());
          std::printf("  [FULL %s] p50=%.3f ms | min=%.3f ms | sum_groups=%.3f ms\n", label, fts[fts.size()/2], fts[0], sum_ms);
        };
        prof_graph("VERIFY-T4", eng.verify_descs, eng.verify_t4_cmd);
        prof_graph("DRAFT-BLK40", eng.draft_descs, eng.draft_cmd);
        prof_graph("COMMIT-T4", eng.commit_descs, eng.commit_t4_cmd);
        return 0;
      }
    }
  }

  if (serve_stdio) {
    auto json_unescape = [](const std::string& src, size_t& i) -> std::string {
      return json_unescape_str(src, i);
    };
    // Top-level JSON key finder (skips string literal contents so prompt text cannot collide with keys).
    auto json_find_key = [](const std::string& line, const std::string& key) -> size_t {
      int depth = 0;
      size_t i = 0, n = line.size();
      while (i < n) {
        char c = line[i];
        if (c == '{' || c == '[') { depth++; i++; }
        else if (c == '}' || c == ']') { depth--; i++; }
        else if (c == '"') {
          size_t start = i + 1;
          i++;
          while (i < n) {
            if (line[i] == '\\' && i + 1 < n) { i += 2; continue; }
            if (line[i] == '"') break;
            i++;
          }
          size_t end = i;
          if (i < n) i++;
          if (depth == 1 && end - start == key.size() && line.compare(start, key.size(), key) == 0) {
            size_t p = i;
            while (p < n && (line[p] == ' ' || line[p] == '\t' || line[p] == '\r' || line[p] == '\n')) p++;
            if (p < n && line[p] == ':') return p + 1;
          }
        } else {
          i++;
        }
      }
      return std::string::npos;
    };
    auto skip_ws = [](const std::string& s, size_t& p) {
      while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) p++;
    };
    auto json_get_str = [&](const std::string& line, const std::string& key, std::string& out) -> bool {
      size_t p = json_find_key(line, key);
      if (p == std::string::npos) return false;
      skip_ws(line, p);
      if (p >= line.size() || line[p] != '"') return false;
      out = json_unescape(line, p);
      return true;
    };
    auto json_get_i64 = [&](const std::string& line, const std::string& key, int64_t def_val) -> int64_t {
      size_t p = json_find_key(line, key);
      if (p == std::string::npos) return def_val;
      skip_ws(line, p);
      if (p >= line.size() || line[p] == 'n') return def_val; // null
      errno = 0;
      char* endptr = nullptr;
      long long val = std::strtoll(line.c_str() + p, &endptr, 10);
      if (endptr == line.c_str() + p || errno == ERANGE) return def_val;
      return (int64_t)val;
    };
    auto json_get_int = [&](const std::string& line, const std::string& key, int def_val) -> int {
      int64_t v = json_get_i64(line, key, (int64_t)def_val);
      if (v < (int64_t)INT_MIN || v > (int64_t)INT_MAX) return def_val;
      return (int)v;
    };
    auto json_get_double = [&](const std::string& line, const std::string& key, double def_val) -> double {
      size_t p = json_find_key(line, key);
      if (p == std::string::npos) return def_val;
      skip_ws(line, p);
      if (p >= line.size() || line[p] == 'n') return def_val; // null
      errno = 0;
      char* endptr = nullptr;
      double val = std::strtod(line.c_str() + p, &endptr);
      return (endptr != line.c_str() + p && errno != ERANGE && std::isfinite(val)) ? val : def_val;
    };
    auto json_get_str_array = [&](const std::string& line, const std::string& key) -> std::vector<std::string> {
      std::vector<std::string> res;
      size_t p = json_find_key(line, key);
      if (p == std::string::npos) return res;
      skip_ws(line, p);
      if (p >= line.size() || line[p] != '[') return res;
      p++;
      while (p < line.size()) {
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t' || line[p] == '\r' || line[p] == '\n' || line[p] == ',')) p++;
        if (p >= line.size() || line[p] == ']') break;
        if (line[p] == '"') res.push_back(json_unescape(line, p));
        else break;
      }
      return res;
    };

    const int vocab_size = (int)eng.wmeta.at("output.weight").dims[1];
    std::vector<int32_t> cache_tokens;
    std::string cache_text;
    int32_t cache_prev[2] = {model.ple_eos, model.ple_eos};
    bool cache_valid = false;
    bool cache_mtp_synced = false;

    std::fprintf(json_fp,
                 "{\"event\":\"ready\",\"arch\":\"%s\",\"model\":\"%s\",\"vram_gib\":%.3f,\"mtp_k\":%d,\"draft_vocab\":%d,\"max_seq\":%d,\"tok_eos\":%d,\"im_end\":%d}\n",
                 json_escape(model.arch.empty() ? "qwen4exp" : model.arch).c_str(),
                 json_escape(model_path).c_str(),
                 eng.total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                 eng.use_mtp3 ? mtp_k : 0, draft_vocab, eng.max_seq, model.tok_eos, model.tok_im_end);
    std::fflush(json_fp);

    constexpr size_t kMaxLineBytes = 16ULL * 1024 * 1024;
    std::string line;
    auto read_bounded_line = [&](std::string& dst, bool& too_long) -> bool {
      dst.clear();
      too_long = false;
      int ch = 0;
      bool got_any = false;
      while ((ch = std::fgetc(stdin)) != EOF) {
        got_any = true;
        if (ch == '\n') break;
        if (dst.size() < kMaxLineBytes) {
          dst.push_back((char)ch);
        } else {
          too_long = true;
        }
      }
      if (!dst.empty() && dst.back() == '\r') dst.pop_back();
      return got_any;
    };

    bool line_too_long = false;
    while (read_bounded_line(line, line_too_long)) {
      try {
      if (line_too_long) {
        std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"request line exceeds 16 MiB\"}\n");
        std::fflush(json_fp);
        continue;
      }
      if (line.empty()) continue;
      std::string cmd;
      if (!json_get_str(line, "cmd", cmd)) {
        std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"missing cmd\"}\n");
        std::fflush(json_fp);
        continue;
      }
      if (cmd == "quit") {
        std::fprintf(json_fp, "{\"event\":\"bye\"}\n");
        std::fflush(json_fp);
        break;
      }
      if (cmd == "health") {
        std::fprintf(json_fp, "{\"event\":\"health\",\"status\":\"ok\",\"arch\":\"%s\"}\n",
                     json_escape(model.arch.empty() ? "qwen4exp" : model.arch).c_str());
        std::fflush(json_fp);
        continue;
      }
      if (cmd != "generate") {
        std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"unknown cmd\"}\n");
        std::fflush(json_fp);
        continue;
      }

      std::string rp;
      json_get_str(line, "prompt", rp);
      int req_max = std::max(1, std::min(eng.max_seq - 8, json_get_int(line, "max_tokens", 256)));
      float req_temp = (float)json_get_double(line, "temperature",
                        json_get_double(line, "temp", (double)temperature));
      float req_top_p = (float)json_get_double(line, "top_p", (double)top_p);
      int req_top_k = json_get_int(line, "top_k", top_k);
      int64_t req_seed = json_get_i64(line, "seed", seed);
      auto stops = json_get_str_array(line, "stop");
      bool req_use_mtp = eng.use_mtp3 && (req_temp <= 0.0f);

      // Prefer raw committed text prefix reuse to avoid re-BPE boundary drift on long <think> / CJK turns.
      std::vector<int32_t> pids;
      bool reused_raw_prefix = false;
      if (cache_valid &&
          (!req_use_mtp || cache_mtp_synced) &&
          !cache_tokens.empty() &&
          !cache_text.empty() &&
          (int)cache_tokens.size() < eng.max_seq - 8 &&
          rp.size() > cache_text.size() &&
          rp.compare(0, cache_text.size(), cache_text) == 0) {
        char suf0 = rp[cache_text.size()];
        char tail = cache_text.back();
        if (suf0 == '<' || suf0 == '\n' || suf0 == '\r' || suf0 == ' ' ||
            tail == '\n' || tail == '\r') {
          std::string suf = rp.substr(cache_text.size());
          std::vector<int32_t> suf_ids = model.encode_text(suf, /*allow_bos=*/false);
          if (!suf_ids.empty()) {
            pids = cache_tokens;
            pids.insert(pids.end(), suf_ids.begin(), suf_ids.end());
            reused_raw_prefix = true;
          }
        }
      }
      if (!reused_raw_prefix) {
        pids = model.encode_text(rp);
        if (pids.empty()) pids.push_back(model.ple_eos);
      }
      if ((int)pids.size() >= eng.max_seq - 8) {
        std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"prompt exceeds max_seq=%d\"}\n", eng.max_seq);
        std::fflush(json_fp);
        continue;
      }
      int avail_max = std::min(req_max, (eng.max_seq - 4) - (int)pids.size());

      std::mt19937_64 req_rng;
      if (req_temp > 0.0f) {
        uint64_t s = (req_seed >= 0) ? (uint64_t)req_seed
                                     : ((uint64_t)std::random_device{}() ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());
        req_rng.seed(s);
      }

      // Exact Prefix Cache check against actually-committed GPU state tokens (`cache_tokens`).
      bool cache_hit = cache_valid &&
                       !cache_tokens.empty() &&
                       (int)cache_tokens.size() < eng.max_seq - 8 &&
                       (int)pids.size() < eng.max_seq - 8 &&
                       pids.size() > cache_tokens.size() &&
                       (!req_use_mtp || cache_mtp_synced) &&
                       (reused_raw_prefix ||
                        std::equal(cache_tokens.begin(), cache_tokens.end(), pids.begin()));
      size_t prefix_cached = 0;
      size_t prefill_start = 0;
      int32_t rprev[2] = {model.ple_eos, model.ple_eos};
      if (cache_hit) {
        prefix_cached = cache_tokens.size();
        prefill_start = prefix_cached;
        rprev[0] = cache_prev[0];
        rprev[1] = cache_prev[1];
      } else {
        eng.reset_states();
        cache_tokens.clear();
        cache_text.clear();
        cache_prev[0] = model.ple_eos;
        cache_prev[1] = model.ple_eos;
        cache_valid = false;
        cache_mtp_synced = false;
      }

      int32_t rnext = -1;
      double t_req0 = now_ms();
      size_t rem_pp = pids.size() - prefill_start;
      if (rem_pp >= 8 && !eng.use_moe_staging && eng.use_dp4a_all && eng.prefill_chunk > 1) {
        rnext = eng.prefill_tokens_batch(model, ngram, ngram_data_off,
                                         pids.data() + prefill_start, rem_pp,
                                         (int32_t)prefill_start, rprev, nullptr, req_use_mtp);
        if (req_use_mtp && !eng.pf_mtp_kv_cmd) eng.copy_r_to_mtp_h();
        for (size_t i = prefill_start; i < pids.size(); ++i) cache_tokens.push_back(pids[i]);
      } else {
        for (size_t i = prefill_start; i < pids.size(); ++i) {
          if (req_use_mtp && i >= 1) eng.draft_mtp_one(model, pids[i], (int32_t)i, nullptr);
          rnext = eng.forward_token(model, ngram, ngram_data_off, pids[i], (int32_t)i, rprev, nullptr, nullptr, false);
          if (req_use_mtp) eng.copy_r_to_mtp_h();
          cache_tokens.push_back(pids[i]);
        }
      }
      if (req_temp > 0.0f) {
        rnext = eng.sample_from_last_logits(vocab_size, req_temp, req_top_p, req_top_k, req_rng);
      }
      cache_text = rp;
      cache_prev[0] = rprev[0];
      cache_prev[1] = rprev[1];
      cache_valid = true;
      cache_mtp_synced = req_use_mtp;
      double ttft_ms = now_ms() - t_req0;

      std::string accum;
      bool hit_stop = false;
      bool hit_custom_stop = false;
      int emitted = 0;
      double accept_rate = 0.0;
      double t_dec0 = now_ms();

      auto is_stop_tok = [&](int32_t tok) -> bool {
        return tok == model.tok_eos || (model.tok_im_end >= 0 && tok == model.tok_im_end);
      };

      strata::stream::StreamTextFilter stream_filter(stops);
      auto emit_piece = [&](int32_t tok) -> bool {
        if (is_stop_tok(tok)) {
          hit_stop = true;
          return true;
        }
        std::string piece = (tok >= 0 && (size_t)tok < model.vocab.size())
                                ? decode_gpt2_token(model.vocab[tok]) : "";
        accum += piece;
        std::string safe_out;
        if (!stream_filter.push(piece, safe_out)) {
          if (!safe_out.empty()) {
            std::fprintf(json_fp, "{\"event\":\"token\",\"id\":%d,\"text\":\"%s\"}\n",
                         tok, json_escape(safe_out).c_str());
            std::fflush(json_fp);
          }
          hit_stop = true;
          hit_custom_stop = true;
          return true;
        }
        emitted++;
        if (!safe_out.empty()) {
          std::fprintf(json_fp, "{\"event\":\"token\",\"id\":%d,\"text\":\"%s\"}\n",
                       tok, json_escape(safe_out).c_str());
          std::fflush(json_fp);
        }
        return false;
      };

      if (req_use_mtp) {
        eng.pf_d0_valid = false;
        strata::gate::VerifyBatchConfig gcfg;
        gcfg.draft_k = mtp_k;
        gcfg.max_tokens = avail_max;
        gcfg.exact_kv_sync = mtp_exact_kv;
        std::vector<int32_t> cur_batch, last_preds, gids;
        strata::dflash::SuffixDrafter suffix;
        strata::dflash::SuffixProposal sprop;
        bool used_suffix = false;
        if (use_suffix) suffix.reset(pids, rnext);
        strata::gate::SpeculativeGateHooks hooks;
        if (use_suffix) {
          hooks.draft_batch = [&](int32_t cur_tok, int32_t, int k, std::vector<int32_t>& bd) {
            used_suffix = false;
            sprop = suffix.peek_exact(cur_tok, k + 1);
            if (sprop.has_draft() && sprop.draft_len >= k) {
              bd.assign(sprop.ids.begin() + 1, sprop.ids.begin() + 1 + k);
              used_suffix = true;
              eng.pf_d0_valid = false;
              return true;
            }
            return false;
          };
        }
        hooks.draft_step = [&](int32_t d_in, int32_t pos, int depth) {
          if (depth == 0 && eng.pf_d0_valid) {
            eng.pf_d0_valid = false;
            if (eng.pf_d0_in_tok == d_in && eng.pf_d0_pos == pos) return eng.pf_d0_out_tok;
          }
          eng.pf_d0_valid = false;
          return eng.draft_mtp_one(model, d_in, pos, nullptr);
        };
        hooks.verify_batch = [&](const std::vector<int32_t>& tokens, int32_t pos, std::vector<int32_t>& preds_out, double& ms) {
          cur_batch = tokens; double gus = 0.0;
          eng.verify_t4_batch(model, ngram, ngram_data_off, tokens, pos, rprev, preds_out, gus);
          last_preds = preds_out;
          ms = gus / 1000.0;
        };
        hooks.commit_accepted = [&](int n_acc, int32_t pos, double& ms) {
          for (int i = 0; i < n_acc; ++i) {
            int32_t ctok = cur_batch[i];
            rprev[0] = rprev[1];
            rprev[1] = ctok;
            cache_tokens.push_back(ctok);
            if (ctok >= 0 && (size_t)ctok < model.vocab.size()) {
              cache_text += decode_gpt2_token(model.vocab[(size_t)ctok]);
            }
          }
          eng.note_hyb_steps((uint64_t)n_acc);
          if (use_suffix && n_acc > 0 && (int)last_preds.size() >= n_acc) {
            int next_cur = (used_suffix && n_acc >= 2) ? (sprop.tentative_cursor + n_acc) : -1;
            suffix.commit(n_acc, last_preds.data(), next_cur);
            if (used_suffix) suffix.note_suffix_outcome(n_acc - 1);
            else suffix.tick_dflash_round();
          }
          const int32_t next_tok = (n_acc > 0 && (int)last_preds.size() >= n_acc) ? last_preds[(size_t)(n_acc - 1)] : -1;
          double gus = 0.0;
          if (eng.commit_t4_full_cmd && n_acc == 4 && mtp_exact_kv && mtp_k == 3 && cur_batch.size() == 4) {
            eng.commit_t4_full(model, cur_batch[3], pos + 3, gus);
          } else if (eng.commit_t4_draft0_cmd && mtp_k == 3 && n_acc >= 1 && n_acc <= 3 &&
                     next_tok >= 0 && !is_stop_tok(next_tok) &&
                     !(eng.use_two_tier_dv && eng.active_dv_tier == 1) &&
                     (pos + n_acc) < eng.max_seq && (emitted + n_acc) < avail_max) {
            eng.commit_t4_and_draft0(model, (int32_t)n_acc, next_tok, pos + n_acc, gus);
          } else {
            eng.commit_t4_exact((int32_t)n_acc, gus);
          }
          ms = gus / 1000.0;
        };
        hooks.on_full_accept = [&](int32_t last_draft_tok, int32_t pos_after_last_draft) {
          if (eng.commit_t4_full_cmd && mtp_k == 3 && cur_batch.size() == 4) return;
          eng.copy_r_slice_to_mtp_h(3);
          eng.draft_mtp_one(model, last_draft_tok, pos_after_last_draft, nullptr);
          eng.copy_r_slice_to_mtp_h(4);
        };
        hooks.on_emit = [&](int32_t tok) { emit_piece(tok); };
        hooks.is_eos = [&](int32_t tok) { return is_stop_tok(tok) || hit_stop; };
        strata::gate::SpeculativeGate gate(gcfg, std::move(hooks));
        auto gst = gate.run_loop(rnext, (int32_t)pids.size(), gids);
        accept_rate = gst.accept_rate();
      } else {
        int32_t ct = rnext;
        int32_t cp = (int32_t)pids.size();
        for (int s = 0; s < avail_max; ++s) {
          if (emit_piece(ct)) break;
          if (s + 1 == avail_max) break;
          int32_t fed = ct;
          if (req_temp > 0.0f && eng.can_use_gpu_topk(vocab_size, req_top_k)) {
            ct = eng.forward_token_topk(model, ngram, ngram_data_off, fed, cp++, rprev,
                                        vocab_size, req_temp, req_top_p, req_top_k, req_rng, nullptr, nullptr);
          } else {
            ct = eng.forward_token(model, ngram, ngram_data_off, fed, cp++, rprev, nullptr, nullptr, false);
            if (req_temp > 0.0f) {
              ct = eng.sample_from_last_logits(vocab_size, req_temp, req_top_p, req_top_k, req_rng);
            }
          }
          cache_tokens.push_back(fed);
          if (fed >= 0 && (size_t)fed < model.vocab.size()) {
            cache_text += decode_gpt2_token(model.vocab[(size_t)fed]);
          }
        }
      }
      {
        std::string tail = stream_filter.flush();
        if (!tail.empty()) {
          std::fprintf(json_fp, "{\"event\":\"token\",\"id\":-1,\"text\":\"%s\"}\n",
                       json_escape(tail).c_str());
          std::fflush(json_fp);
        }
      }
      cache_prev[0] = rprev[0];
      cache_prev[1] = rprev[1];
      // Invalidate cache on custom stop string truncation since committed tokens may diverge from emitted text.
      cache_valid = !hit_custom_stop && ((int)cache_tokens.size() < eng.max_seq - 8);
      if (!cache_valid) cache_text.clear();
      cache_mtp_synced = cache_valid && req_use_mtp;
      double decode_ms = now_ms() - t_dec0;
      double tps = decode_ms > 0.0 ? (1000.0 * emitted / decode_ms) : 0.0;
      const char* stop_reason = hit_custom_stop ? "stop" : (hit_stop ? "eos" : "length");
      std::fprintf(json_fp,
                   "{\"event\":\"done\",\"prompt_tokens\":%zu,\"generated_tokens\":%d,\"prefix_cached\":%zu,\"ttft_ms\":%.2f,\"decode_ms\":%.2f,\"tps\":%.2f,\"accept_rate\":%.1f,\"finish_reason\":\"%s\",\"stop_reason\":\"%s\"}\n",
                   pids.size(), emitted, prefix_cached, ttft_ms, decode_ms, tps, accept_rate,
                   hit_stop ? "stop" : "length", stop_reason);
      std::fflush(json_fp);
      } catch (const std::exception& ex) {
        cache_valid = false;
        cache_text.clear();
        cache_tokens.clear();
        cache_mtp_synced = false;
        std::fprintf(json_fp, "{\"event\":\"error\",\"message\":\"internal error: %s\"}\n", json_escape(ex.what()).c_str());
        std::fflush(json_fp);
      }
    }
    if (serve_stdio && json_fp && json_fp != stdout) {
      std::fclose(json_fp);
      json_fp = nullptr;
    }
    return 0;
  }

  // Optional --bench-pp <N>: expand prompt_ids to exact length N tokens
  if (bench_pp > 0) {
    if (prompt_ids.empty()) prompt_ids.push_back(model.ple_eos);
    std::vector<int32_t> seed_ids = prompt_ids;
    prompt_ids.clear();
    prompt_ids.reserve((size_t)bench_pp);
    while ((int)prompt_ids.size() < bench_pp) {
      for (int32_t id : seed_ids) {
        if ((int)prompt_ids.size() >= bench_pp) break;
        prompt_ids.push_back(id);
      }
    }
  }
  // CLI bounds check against dynamic max_seq
  if ((int)prompt_ids.size() >= eng.max_seq - 8) {
    std::fprintf(stderr, "FATAL prompt length (%zu) exceeds max_seq - 8 (%d)\n",
                 prompt_ids.size(), eng.max_seq - 8);
    return 1;
  }
  if (bench_pp > 0) {
    max_tokens = 0;
  } else {
    int max_avail_cli = (eng.max_seq - 4) - (int)prompt_ids.size();
    if (max_tokens > max_avail_cli) {
      std::fprintf(stderr, "[WARN] clamping --max-tokens from %d to %d (max_seq=%d, prompt=%zu)\n",
                   max_tokens, max_avail_cli, eng.max_seq, prompt_ids.size());
      max_tokens = max_avail_cli;
    }
  }
  const int cli_vocab_size = (int)eng.wmeta.at("output.weight").dims[1];
  const bool cli_use_mtp = eng.use_mtp3 && (temperature <= 0.0f);
  if (eng.use_mtp3 && temperature > 0.0f) {
    std::fprintf(stderr, "[WARN] temperature=%.3f > 0 disables MTP=3 speculative decode; using T=1 host-side nucleus sampling.\n",
                 temperature);
  }
  std::mt19937_64 cli_rng;
  if (temperature > 0.0f) {
    uint64_t s = (seed >= 0) ? (uint64_t)seed
                             : ((uint64_t)std::random_device{}() ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());
    cli_rng.seed(s);
  }

  // Run prompt tokens
  int32_t prev[2] = {model.ple_eos, model.ple_eos};
  int32_t next_tok = -1;
  if (bench_pp == 0) {
    std::printf("\n[PROMPT] (%zu tokens):", prompt_ids.size());
    for (int32_t id : prompt_ids) {
      std::string piece = (id >= 0 && (size_t)id < model.vocab.size()) ? decode_gpt2_token(model.vocab[id]) : "?";
      std::printf("%s", piece.c_str());
    }
    std::printf("\n");
  }

  double pp_ms = 0.0, pp_gpu_us = 0.0, pp_mtp_kv_us = 0.0;
  if (bench_pp > 0 && prompt_ids.size() >= 8 && !eng.use_moe_staging && eng.use_dp4a_all && eng.prefill_chunk > 1) {
    // Pre-JIT & record batch prefill graph outside timing window so --bench-pp reports steady-state speed.
    bool saved_prof_ops = eng.profile_pf_ops;
    eng.profile_pf_ops = false;
    eng.ensure_qwen4_prefill_init();
    eng.reset_states();
    prev[0] = model.ple_eos; prev[1] = model.ple_eos;
    double tc0 = now_ms();
    double cold_gpu_us = 0.0, cold_mtp_us = 0.0;
    next_tok = eng.prefill_tokens_batch(model, ngram, ngram_data_off,
                                        prompt_ids.data(), prompt_ids.size(),
                                        0, prev, &cold_gpu_us, cli_use_mtp, &cold_mtp_us);
    if (cli_use_mtp && !eng.pf_mtp_kv_cmd) eng.copy_r_to_mtp_h();
    double cold_ms = now_ms() - tc0;
    double cold_gpu_ms = cold_gpu_us / 1000.0;
    int n_warm = (bench_pp_iters > 0) ? bench_pp_iters : 0;
    if (n_warm > 0) {
      // Extra unmeasured warmup so short pp512 runs reach full GPU boost clock before median sampling.
      eng.reset_states();
      prev[0] = model.ple_eos; prev[1] = model.ple_eos;
      next_tok = eng.prefill_tokens_batch(model, ngram, ngram_data_off,
                                          prompt_ids.data(), prompt_ids.size(),
                                          0, prev, nullptr, cli_use_mtp, nullptr);
      if (cli_use_mtp && !eng.pf_mtp_kv_cmd) eng.copy_r_to_mtp_h();
      std::vector<double> w_e2e, w_gpu, w_mk;
      w_e2e.reserve((size_t)n_warm);
      w_gpu.reserve((size_t)n_warm);
      w_mk.reserve((size_t)n_warm);
      for (int it = 0; it < n_warm; ++it) {
        eng.reset_states();
        prev[0] = model.ple_eos; prev[1] = model.ple_eos;
        if (it + 1 == n_warm) eng.profile_pf_ops = saved_prof_ops;
        double tw0 = now_ms();
        double gu = 0.0, mk = 0.0;
        next_tok = eng.prefill_tokens_batch(model, ngram, ngram_data_off,
                                            prompt_ids.data(), prompt_ids.size(),
                                            0, prev, &gu, cli_use_mtp, &mk);
        if (cli_use_mtp && !eng.pf_mtp_kv_cmd) eng.copy_r_to_mtp_h();
        w_e2e.push_back(now_ms() - tw0);
        w_gpu.push_back(gu);
        w_mk.push_back(mk);
      }
      std::sort(w_e2e.begin(), w_e2e.end());
      std::sort(w_gpu.begin(), w_gpu.end());
      std::sort(w_mk.begin(), w_mk.end());
      pp_ms = w_e2e[w_e2e.size() / 2];
      pp_gpu_us = w_gpu[w_gpu.size() / 2];
      pp_mtp_kv_us = w_mk[w_mk.size() / 2];
    } else {
      eng.profile_pf_ops = saved_prof_ops;
      pp_ms = cold_ms;
      pp_gpu_us = cold_gpu_us;
      pp_mtp_kv_us = cold_mtp_us;
    }
    double pp_gpu_ms = pp_gpu_us / 1000.0;
    double pp_tps = pp_ms > 0.0 ? (1000.0 * prompt_ids.size() / pp_ms) : 0.0;
    double pp_gpu_tps = pp_gpu_ms > 0.0 ? (1000.0 * prompt_ids.size() / pp_gpu_ms) : 0.0;
    std::printf("[BENCH-PP] pp=%zu chunk=%d prefill_ms=%.2f pp_tps=%.2f (gpu_ms=%.2f gpu_tps=%.2f mtp_kv_ms=%.2f) cold_ms=%.2f cold_gpu_ms=%.2f iters=%d\n",
                prompt_ids.size(), eng.prefill_chunk, pp_ms, pp_tps, pp_gpu_ms, pp_gpu_tps,
                pp_mtp_kv_us / 1000.0, cold_ms, cold_gpu_ms, n_warm);
  } else {
    double pp_t0 = now_ms();
    if (prompt_ids.size() >= 8 && !eng.use_moe_staging && eng.use_dp4a_all && eng.prefill_chunk > 1) {
      next_tok = eng.prefill_tokens_batch(model, ngram, ngram_data_off,
                                          prompt_ids.data(), prompt_ids.size(),
                                          0, prev, &pp_gpu_us, cli_use_mtp, &pp_mtp_kv_us);
      if (cli_use_mtp && !eng.pf_mtp_kv_cmd) eng.copy_r_to_mtp_h();
    } else {
      for (size_t i = 0; i < prompt_ids.size(); ++i) {
        double hus = 0, gus = 0;
        bool dbg = debug_layers && (i == 0 || i + 1 == prompt_ids.size());
        if (cli_use_mtp && i >= 1) {
          eng.draft_mtp_one(model, prompt_ids[i], (int32_t)i, nullptr);
        }
        next_tok = eng.forward_token(model, ngram, ngram_data_off, prompt_ids[i], (int32_t)i, prev, &hus, &gus, dbg);
        pp_gpu_us += gus;
        if (cli_use_mtp) eng.copy_r_to_mtp_h();
      }
    }
    pp_ms = now_ms() - pp_t0;
    double pp_gpu_ms = pp_gpu_us / 1000.0;
    double pp_tps = pp_ms > 0.0 ? (1000.0 * prompt_ids.size() / pp_ms) : 0.0;
    double pp_gpu_tps = pp_gpu_ms > 0.0 ? (1000.0 * prompt_ids.size() / pp_gpu_ms) : 0.0;
    if (bench_pp > 0) {
      std::printf("[BENCH-PP] pp=%zu chunk=%d prefill_ms=%.2f pp_tps=%.2f (gpu_ms=%.2f gpu_tps=%.2f)\n",
                  prompt_ids.size(), eng.prefill_chunk, pp_ms, pp_tps, pp_gpu_ms, pp_gpu_tps);
    }
  }
  double pp_gpu_ms = pp_gpu_us / 1000.0;
  double pp_tps = pp_ms > 0.0 ? (1000.0 * prompt_ids.size() / pp_ms) : 0.0;
  double pp_gpu_tps = pp_gpu_ms > 0.0 ? (1000.0 * prompt_ids.size() / pp_gpu_ms) : 0.0;
  if (temperature > 0.0f && bench_pp == 0) {
    next_tok = eng.sample_from_last_logits(cli_vocab_size, temperature, top_p, top_k, cli_rng);
  }

  // Check top-5 logits right after prompt against RustingStrata oracle
  struct TopEntry { int32_t id; float logit; float logprob; std::string raw; };
  std::vector<TopEntry> top5;
  if (check_oracle) {
    std::vector<float> logits(248320);
    if (hrx_hal_buffer_download(eng.rt, eng.b_logits, logits.data(), logits.size() * 4, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL oracle download b_logits: %s\n", err);
      std::exit(1);
    }
    float mx = -1e30f;
    for (float v : logits) if (v > mx) mx = v;
    double sum_exp = 0.0;
    for (float v : logits) sum_exp += std::exp((double)(v - mx));
    double lse = (double)mx + std::log(sum_exp);
    std::vector<int32_t> idx(248320);
    for (int32_t i = 0; i < 248320; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
      // Check `next_tok` (no change to weights/state): just log top-5 from b_logits right after prefill.
      std::printf("[ORACLE CHECK @ pos %zu] argmax=%d | Top-5:\n", prompt_ids.size() - 1, next_tok);
    for (int k = 0; k < 5; ++k) {
      int32_t id = idx[k];
      float lp = (float)((double)logits[id] - lse);
      std::string raw = (id >= 0 && (size_t)id < model.vocab.size()) ? model.vocab[id] : "?";
      top5.push_back({id, logits[id], lp, raw});
      std::printf("  #%d: id=%6d  logit=%8.4f  logprob=%8.4f  tok='%s'\n",
                  k + 1, id, logits[id], lp, raw.c_str());
    }
  }

  // Autoregressive greedy decode loop (T=1 OR reusable SpeculativeGate MTP=3)
  std::vector<int32_t> gen_ids;
  std::string gen_text;
  std::vector<double> gpu_times_us;
  std::vector<double> host_times_us;
  std::vector<double> step_wall_ms;
  strata::gate::GateStats gate_stats;
  double tg_ms = 0.0;
  double mean_gpu_ms = 0.0, mean_host_ms = 0.0, p50_wall_ms = 0.0;
  double e2e_tps = 0.0, gpu_only_tps = 0.0;

  int32_t cur_tok = next_tok;
  int32_t cur_pos = (int32_t)prompt_ids.size();

  if (bench_pp > 0) {
    // Pure prefill benchmark skips autoregressive decode loop.
  } else if (cli_use_mtp) {
    eng.pf_d0_valid = false;
    strata::gate::VerifyBatchConfig gcfg;
    gcfg.draft_k = mtp_k;
    gcfg.max_tokens = max_tokens;
    gcfg.exact_kv_sync = mtp_exact_kv;

    std::vector<int32_t> cur_batch, last_preds;
    strata::dflash::SuffixDrafter suffix;
    strata::dflash::SuffixProposal sprop;
    bool used_suffix = false;
    if (use_suffix) suffix.reset(prompt_ids, cur_tok);
    int suffix_hits = 0;
    strata::gate::SpeculativeGateHooks hooks;
    if (use_suffix) {
      hooks.draft_batch = [&](int32_t ct, int32_t, int k, std::vector<int32_t>& bd) {
        used_suffix = false;
        sprop = suffix.peek_exact(ct, k + 1);
        if (sprop.has_draft() && sprop.draft_len >= k) {
          bd.assign(sprop.ids.begin() + 1, sprop.ids.begin() + 1 + k);
          used_suffix = true;
          eng.pf_d0_valid = false;
          suffix_hits++;
          return true;
        }
        return false;
      };
    }
    hooks.draft_step = [&](int32_t d_in, int32_t pos, int depth) -> int32_t {
      if (depth == 0 && eng.pf_d0_valid) {
        eng.pf_d0_valid = false;
        if (eng.pf_d0_in_tok == d_in && eng.pf_d0_pos == pos) return eng.pf_d0_out_tok;
      }
      eng.pf_d0_valid = false;
      return eng.draft_mtp_one(model, d_in, pos, nullptr);
    };
    hooks.verify_batch = [&](const std::vector<int32_t>& tokens, int32_t pos, std::vector<int32_t>& preds_out, double& out_verify_gpu_ms) {
      cur_batch = tokens;
      double gus = 0.0;
      eng.verify_t4_batch(model, ngram, ngram_data_off, tokens, pos, prev, preds_out, gus);
      last_preds = preds_out;
      out_verify_gpu_ms = gus / 1000.0;
    };
    hooks.commit_accepted = [&](int n_acc, int32_t pos, double& out_commit_gpu_ms) {
      // Advance PLE history prev[2] strictly by accepted tokens only!
      for (int i = 0; i < n_acc; ++i) {
        prev[0] = prev[1];
        prev[1] = cur_batch[i];
      }
      eng.note_hyb_steps((uint64_t)n_acc);
      if (use_suffix && n_acc > 0 && (int)last_preds.size() >= n_acc) {
        int next_cur = (used_suffix && n_acc >= 2) ? (sprop.tentative_cursor + n_acc) : -1;
        suffix.commit(n_acc, last_preds.data(), next_cur);
        if (used_suffix) suffix.note_suffix_outcome(n_acc - 1);
        else suffix.tick_dflash_round();
      }
      const int32_t next_t = (n_acc > 0 && (int)last_preds.size() >= n_acc) ? last_preds[(size_t)(n_acc - 1)] : -1;
      const bool next_is_stop = (next_t == model.tok_eos || (model.tok_im_end >= 0 && next_t == model.tok_im_end));
      double gus = 0.0;
      if (eng.commit_t4_full_cmd && n_acc == 4 && mtp_exact_kv && mtp_k == 3 && cur_batch.size() == 4) {
        eng.commit_t4_full(model, cur_batch[3], pos + 3, gus);
      } else if (eng.commit_t4_draft0_cmd && mtp_k == 3 && n_acc >= 1 && n_acc <= 3 &&
                 next_t >= 0 && !next_is_stop &&
                 !(eng.use_two_tier_dv && eng.active_dv_tier == 1) &&
                 (pos + n_acc) < eng.max_seq && ((int)gen_ids.size() + n_acc) < max_tokens) {
        eng.commit_t4_and_draft0(model, (int32_t)n_acc, next_t, pos + n_acc, gus);
      } else {
        eng.commit_t4_exact((int32_t)n_acc, gus);
      }
      out_commit_gpu_ms = gus / 1000.0;
    };
    hooks.on_full_accept = [&](int32_t last_draft_tok, int32_t pos_after_last_draft) {
      if (eng.commit_t4_full_cmd && mtp_k == 3 && cur_batch.size() == 4) return;
      // Keep blk.40 KV cache 100% continuous after full 4-token accept
      eng.copy_r_slice_to_mtp_h(3);
      eng.draft_mtp_one(model, last_draft_tok, pos_after_last_draft, nullptr);
      eng.copy_r_slice_to_mtp_h(4);
    };
    hooks.on_emit = [&](int32_t tok) {
      std::string piece = (tok >= 0 && (size_t)tok < model.vocab.size())
                              ? decode_gpt2_token(model.vocab[tok]) : "?";
      gen_text += piece;
      std::printf("%s", piece.c_str());
      std::fflush(stdout);
    };
    hooks.is_eos = [&](int32_t tok) {
      return tok == model.tok_eos || (model.tok_im_end >= 0 && tok == model.tok_im_end);
    };

    std::printf("\n[GENERATE %d tokens (MTP=%d %s%s, exact_kv=%s, greedy temp=0)]:\n",
                max_tokens, mtp_k, mtp_hnorm_pooled ? "pooled" : "stream",
                use_suffix ? "+Suffix" : "", mtp_exact_kv ? "ON" : "OFF");
    strata::gate::SpeculativeGate gate(gcfg, std::move(hooks));
    gate_stats = gate.run_loop(cur_tok, cur_pos, gen_ids);
    tg_ms = gate_stats.total_wall_ms;
    e2e_tps = gate_stats.e2e_tps();
    gpu_only_tps = gate_stats.verify_tps();
    mean_gpu_ms = gate_stats.steps > 0 ? (gate_stats.verify_ms / gate_stats.steps) : 0.0;
    mean_host_ms = gate_stats.steps > 0 ? (gate_stats.host_ms / gate_stats.steps) : 0.0;
    p50_wall_ms = gate_stats.tokens_emitted > 0 ? (tg_ms / gate_stats.tokens_emitted) : 0.0;
    std::printf("\n\n=== E2E MTP=%d SPECULATIVE GATE SUMMARY ===\n", mtp_k);
    std::printf("  Prompt (%zu tok)   : %.2f ms (%.2f tok/s)\n", prompt_ids.size(), pp_ms, 1000.0 * prompt_ids.size() / pp_ms);
    std::printf("  Decode (%d tok)   : %.2f ms total | E2E = %.2f tok/s (%.2f ms/tok)\n",
                gate_stats.tokens_emitted, tg_ms, e2e_tps, p50_wall_ms);
    std::printf("  Accept rate       : %d/%d (%.1f%%) | Mean accept len = %.2f tok/step (%d steps, full=%d, suffix_hits=%d)\n",
                gate_stats.drafts_accepted, gate_stats.drafts_proposed, gate_stats.accept_rate(),
                gate_stats.mean_accept_len(), gate_stats.steps, gate_stats.full_accept_steps, suffix_hits);
    std::printf("  Step breakdown    : draft(x%d)=%.2f ms | verify_t4=%.2f ms (%.2f tok/s) | commit=%.2f ms | host=%.2f ms\n",
                mtp_k,
                gate_stats.steps > 0 ? gate_stats.draft_ms / gate_stats.steps : 0.0,
                mean_gpu_ms, gpu_only_tps,
                gate_stats.steps > 0 ? gate_stats.commit_ms / gate_stats.steps : 0.0,
                mean_host_ms);
  } else {
    if (temperature > 0.0f) {
      std::printf("\n[GENERATE %d tokens (sampling temp=%.3f, top_p=%.3f, top_k=%d, seed=%lld)]:\n",
                  max_tokens, temperature, top_p, top_k, (long long)seed);
    } else {
      std::printf("\n[GENERATE %d tokens (greedy temp=0)]:\n", max_tokens);
    }
    double tg_t0 = now_ms();
    for (int step = 0; step < max_tokens; ++step) {
      gen_ids.push_back(cur_tok);
      std::string piece = (cur_tok >= 0 && (size_t)cur_tok < model.vocab.size())
                              ? decode_gpt2_token(model.vocab[cur_tok]) : "?";
      gen_text += piece;
      std::printf("%s", piece.c_str());
      std::fflush(stdout);
      if (cur_tok == model.tok_eos || (model.tok_im_end >= 0 && cur_tok == model.tok_im_end) || step + 1 == max_tokens) break;
      double st0 = now_ms();
      double hus = 0, gus = 0;
      if (temperature > 0.0f && eng.can_use_gpu_topk(cli_vocab_size, top_k)) {
        cur_tok = eng.forward_token_topk(model, ngram, ngram_data_off, cur_tok, cur_pos++, prev,
                                         cli_vocab_size, temperature, top_p, top_k, cli_rng, &hus, &gus);
      } else {
        cur_tok = eng.forward_token(model, ngram, ngram_data_off, cur_tok, cur_pos++, prev, &hus, &gus, false);
        if (temperature > 0.0f) {
          cur_tok = eng.sample_from_last_logits(cli_vocab_size, temperature, top_p, top_k, cli_rng);
        }
      }
      double st1 = now_ms();
      host_times_us.push_back(hus);
      gpu_times_us.push_back(gus);
      step_wall_ms.push_back(st1 - st0);
    }
    tg_ms = now_ms() - tg_t0;
    std::printf("\n\n");
    if (!gpu_times_us.empty()) {
      for (double v : gpu_times_us) mean_gpu_ms += v / 1000.0;
      mean_gpu_ms /= gpu_times_us.size();
      for (double v : host_times_us) mean_host_ms += v / 1000.0;
      mean_host_ms /= host_times_us.size();
      auto sw = step_wall_ms;
      std::sort(sw.begin(), sw.end());
      p50_wall_ms = sw[sw.size() / 2];
    }
    e2e_tps = (!step_wall_ms.empty()) ? (1000.0 * step_wall_ms.size() / tg_ms) : 0.0;
    gpu_only_tps = (mean_gpu_ms > 0.0) ? (1000.0 / mean_gpu_ms) : 0.0;
    std::printf("=== E2E PERFORMANCE SUMMARY ===\n");
    std::printf("  Prompt (%zu tok)   : %.2f ms (%.2f tok/s)\n", prompt_ids.size(), pp_ms, 1000.0 * prompt_ids.size() / pp_ms);
    std::printf("  Decode (%zu steps) : %.2f ms total | E2E = %.2f tok/s (p50 %.2f ms/tok)\n",
                step_wall_ms.size(), tg_ms, e2e_tps, p50_wall_ms);
    std::printf("  Breakdown/tok     : GPU cmdbuf = %.2f ms (%.2f tok/s) | Host PLE+Upload = %.2f ms\n",
                mean_gpu_ms, gpu_only_tps, mean_host_ms);
    std::printf("  Reusable cmdbuf   : %s (dispatches=%zu, record=%.2f ms)\n",
                eng.use_reusable_cmd ? "YES" : "NO (ONE_SHOT)", eng.step_descs.size(), record_us / 1000.0);
  }

  // Optional synthetic high-acceptance steady-state benchmark matching RustingStrata tg128 comparison
  double synth_e2e_tps = 0.0;
  double synth_accept_rate = 0.0;
  if (cli_use_mtp && bench_synth) {
    eng.reset_states();
    std::vector<int32_t> sp;
    const size_t max_synth_prompt = (eng.max_seq > 136) ? (size_t)(eng.max_seq - 136) : 1;
    for (int r = 0; r < 16 && sp.size() < max_synth_prompt; ++r) {
      for (int32_t id : prompt_ids) {
        if (sp.size() >= max_synth_prompt) break;
        sp.push_back(id);
      }
    }
    if (sp.empty()) sp.push_back(model.ple_eos);
    int32_t sprev[2] = {model.ple_eos, model.ple_eos};
    int32_t snext = -1;
    for (size_t i = 0; i < sp.size(); ++i) {
      if (i >= 1) eng.draft_mtp_one(model, sp[i], (int32_t)i, nullptr);
      snext = eng.forward_token(model, ngram, ngram_data_off, sp[i], (int32_t)i, sprev, nullptr, nullptr, false);
      eng.copy_r_to_mtp_h();
    }
    eng.pf_d0_valid = false;
    strata::gate::VerifyBatchConfig scfg;
    scfg.draft_k = mtp_k;
    scfg.max_tokens = 128;
    scfg.exact_kv_sync = mtp_exact_kv;
    std::vector<int32_t> sbatch, slast_preds, sids;
    strata::dflash::SuffixDrafter ssuffix;
    strata::dflash::SuffixProposal ssprop;
    bool sused_suffix = false;
    if (use_suffix) ssuffix.reset(sp, snext);
    int ssuffix_hits = 0;
    strata::gate::SpeculativeGateHooks shooks;
    if (use_suffix) {
      shooks.draft_batch = [&](int32_t ct, int32_t, int k, std::vector<int32_t>& bd) {
        sused_suffix = false;
        ssprop = ssuffix.peek_exact(ct, k + 1);
        if (ssprop.has_draft() && ssprop.draft_len >= k) {
          bd.assign(ssprop.ids.begin() + 1, ssprop.ids.begin() + 1 + k);
          sused_suffix = true;
          eng.pf_d0_valid = false;
          ssuffix_hits++;
          return true;
        }
        return false;
      };
    }
    shooks.draft_step = [&](int32_t d_in, int32_t pos, int depth) {
      if (depth == 0 && eng.pf_d0_valid) {
        eng.pf_d0_valid = false;
        if (eng.pf_d0_in_tok == d_in && eng.pf_d0_pos == pos) return eng.pf_d0_out_tok;
      }
      eng.pf_d0_valid = false;
      return eng.draft_mtp_one(model, d_in, pos, nullptr);
    };
    shooks.verify_batch = [&](const std::vector<int32_t>& tokens, int32_t pos, std::vector<int32_t>& preds_out, double& ms) {
      sbatch = tokens; double gus = 0;
      eng.verify_t4_batch(model, ngram, ngram_data_off, tokens, pos, sprev, preds_out, gus);
      slast_preds = preds_out;
      ms = gus / 1000.0;
    };
    shooks.commit_accepted = [&](int n_acc, int32_t pos, double& ms) {
      for (int i = 0; i < n_acc; ++i) { sprev[0] = sprev[1]; sprev[1] = sbatch[i]; }
      eng.note_hyb_steps((uint64_t)n_acc);
      if (use_suffix && n_acc > 0 && (int)slast_preds.size() >= n_acc) {
        int next_cur = (sused_suffix && n_acc >= 2) ? (ssprop.tentative_cursor + n_acc) : -1;
        ssuffix.commit(n_acc, slast_preds.data(), next_cur);
        if (sused_suffix) ssuffix.note_suffix_outcome(n_acc - 1);
        else ssuffix.tick_dflash_round();
      }
      const int32_t next_t = (n_acc > 0 && (int)slast_preds.size() >= n_acc) ? slast_preds[(size_t)(n_acc - 1)] : -1;
      const bool next_is_stop = (next_t == model.tok_eos || (model.tok_im_end >= 0 && next_t == model.tok_im_end));
      double gus = 0;
      if (eng.commit_t4_full_cmd && n_acc == 4 && mtp_exact_kv && mtp_k == 3 && sbatch.size() == 4) {
        eng.commit_t4_full(model, sbatch[3], pos + 3, gus);
      } else if (eng.commit_t4_draft0_cmd && mtp_k == 3 && n_acc >= 1 && n_acc <= 3 &&
                 next_t >= 0 && !next_is_stop &&
                 !(eng.use_two_tier_dv && eng.active_dv_tier == 1) &&
                 (pos + n_acc) < eng.max_seq && ((int)sids.size() + n_acc) < 128) {
        eng.commit_t4_and_draft0(model, (int32_t)n_acc, next_t, pos + n_acc, gus);
      } else {
        eng.commit_t4_exact((int32_t)n_acc, gus);
      }
      ms = gus / 1000.0;
    };
    shooks.on_full_accept = [&](int32_t last_d, int32_t pos_after) {
      if (eng.commit_t4_full_cmd && mtp_k == 3 && sbatch.size() == 4) return;
      eng.copy_r_slice_to_mtp_h(3);
      eng.draft_mtp_one(model, last_d, pos_after, nullptr);
      eng.copy_r_slice_to_mtp_h(4);
    };
    strata::gate::SpeculativeGate sgate(scfg, std::move(shooks));
    auto ss = sgate.run_loop(snext, (int32_t)sp.size(), sids);
    synth_e2e_tps = ss.e2e_tps();
    synth_accept_rate = ss.accept_rate();
    std::printf("\n[SYNTH BENCH tg128] E2E = %.2f tok/s | Accept = %d/%d (%.1f%%) | mean_len=%.2f | suffix_hits=%d | draft=%.2fms verify=%.2fms commit=%.2fms\n",
                synth_e2e_tps, ss.drafts_accepted, ss.drafts_proposed, synth_accept_rate, ss.mean_accept_len(), ssuffix_hits,
                ss.steps > 0 ? ss.draft_ms / ss.steps : 0.0,
                ss.steps > 0 ? ss.verify_ms / ss.steps : 0.0,
                ss.steps > 0 ? ss.commit_ms / ss.steps : 0.0);
  }

  if (!json_out.empty()) {
    char tk_buf[256] = {};
    hrx_hal_runtime_target_key(eng.rt, tk_buf, sizeof(tk_buf));
    const char* env_spin = std::getenv("STRATA_HRX_COMPLETION_SPIN_NS");
    const double eff_bw_gbs = (mean_gpu_ms > 0.0)
                                  ? ((double)eng.total_vram_bytes / (mean_gpu_ms * 1.0e6))
                                  : 0.0;
    std::ofstream jf(json_out);
    jf << "{\n";
    jf << "  \"schema\": \"strata-hrx-telemetry-v1\",\n";
    jf << "  \"target_key\": \"" << json_escape(tk_buf) << "\",\n";
    jf << "  \"completion_spin_ns\": " << ((env_spin && env_spin[0]) ? env_spin : "0") << ",\n";
    jf << "  \"kv_type\": \"" << strata::dt::kv_type_name(eng.kv_type) << "\",\n";
    jf << "  \"kv_offload\": \"" << strata::dt::kv_offload_name(eng.kv_offload_mode) << "\",\n";
    jf << "  \"effective_bw_gbs\": " << std::fixed << std::setprecision(2) << eff_bw_gbs << ",\n";
    jf << "  \"model\": \"" << json_escape(model_path) << "\",\n";
    jf << "  \"dp4a\": " << (use_dp4a ? "true" : "false") << ",\n";
    jf << "  \"dp4a_all\": " << (use_dp4a_all ? "true" : "false") << ",\n";
    jf << "  \"fuse_v2\": " << (use_fuse_v2 ? "true" : "false") << ",\n";
    jf << "  \"fuse_v3\": " << (use_fuse_v3 ? "true" : "false") << ",\n";
    jf << "  \"mtp_k\": " << (cli_use_mtp ? mtp_k : 0) << ",\n";
    jf << "  \"max_seq\": " << eng.max_seq << ",\n";
    jf << "  \"temperature\": " << std::fixed << std::setprecision(3) << temperature << ",\n";
    jf << "  \"top_p\": " << top_p << ",\n";
    jf << "  \"top_k\": " << top_k << ",\n";
    jf << "  \"seed\": " << seed << ",\n";
    jf << "  \"mtp_exact_kv\": " << (mtp_exact_kv ? "true" : "false") << ",\n";
    jf << "  \"drafts_proposed\": " << gate_stats.drafts_proposed << ",\n";
    jf << "  \"drafts_accepted\": " << gate_stats.drafts_accepted << ",\n";
    jf << "  \"accept_rate\": " << std::fixed << std::setprecision(2) << gate_stats.accept_rate() << ",\n";
    jf << "  \"mean_accept_len\": " << std::setprecision(3) << gate_stats.mean_accept_len() << ",\n";
    jf << "  \"mtp_steps\": " << gate_stats.steps << ",\n";
    jf << "  \"mtp_draft_ms\": " << std::setprecision(3) << (gate_stats.steps > 0 ? gate_stats.draft_ms / gate_stats.steps : 0.0) << ",\n";
    jf << "  \"mtp_verify_ms\": " << (gate_stats.steps > 0 ? gate_stats.verify_ms / gate_stats.steps : 0.0) << ",\n";
    jf << "  \"mtp_commit_ms\": " << (gate_stats.steps > 0 ? gate_stats.commit_ms / gate_stats.steps : 0.0) << ",\n";
    jf << "  \"synth_e2e_tps\": " << std::setprecision(2) << synth_e2e_tps << ",\n";
    jf << "  \"synth_accept_rate\": " << std::setprecision(2) << synth_accept_rate << ",\n";
    jf << "  \"reusable_cmdbuf\": " << (eng.use_reusable_cmd ? "true" : "false") << ",\n";
    jf << "  \"dispatches_per_token\": " << eng.step_descs.size() << ",\n";
    jf << "  \"jit_kernels\": " << eng.jit_count << ",\n";
    jf << "  \"jit_ms\": " << std::fixed << std::setprecision(2) << eng.total_jit_ms << ",\n";
    jf << "  \"load_ms\": " << eng.total_upload_ms << ",\n";
    jf << "  \"vram_gib\": " << std::setprecision(3) << (eng.total_vram_bytes / (1024.0 * 1024.0 * 1024.0)) << ",\n";
    jf << "  \"cmdbuf_record_ms\": " << std::setprecision(3) << (record_us / 1000.0) << ",\n";
    jf << "  \"prompt_tokens\": " << prompt_ids.size() << ",\n";
    jf << "  \"prefill_chunk\": " << eng.prefill_chunk << ",\n";
    jf << "  \"pp_tokens\": " << prompt_ids.size() << ",\n";
    jf << "  \"pp_ms\": " << std::setprecision(2) << pp_ms << ",\n";
    jf << "  \"pp_tps\": " << pp_tps << ",\n";
    jf << "  \"pp_gpu_ms\": " << pp_gpu_ms << ",\n";
    jf << "  \"pp_gpu_tps\": " << pp_gpu_tps << ",\n";
    jf << "  \"prompt_ms\": " << std::setprecision(2) << pp_ms << ",\n";
    jf << "  \"decode_steps\": " << (cli_use_mtp ? (size_t)gate_stats.tokens_emitted : step_wall_ms.size()) << ",\n";
    jf << "  \"decode_total_ms\": " << tg_ms << ",\n";
    jf << "  \"e2e_tps\": " << std::setprecision(2) << e2e_tps << ",\n";
    jf << "  \"p50_wall_ms\": " << p50_wall_ms << ",\n";
    jf << "  \"mean_gpu_ms\": " << mean_gpu_ms << ",\n";
    jf << "  \"gpu_only_tps\": " << gpu_only_tps << ",\n";
    jf << "  \"mean_host_ple_upload_ms\": " << mean_host_ms << ",\n";
    jf << "  \"generated_text\": \"" << json_escape(gen_text) << "\",\n";
    jf << "  \"generated_ids\": [";
    for (size_t i = 0; i < gen_ids.size(); ++i) jf << (i ? ", " : "") << gen_ids[i];
    jf << "],\n";
    jf << "  \"oracle_top5\": [\n";
    for (size_t i = 0; i < top5.size(); ++i) {
      jf << "    {\"id\": " << top5[i].id << ", \"logit\": " << std::setprecision(4) << top5[i].logit
         << ", \"logprob\": " << top5[i].logprob << ", \"raw\": \"" << json_escape(top5[i].raw) << "\"}"
         << (i + 1 < top5.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    std::printf("[SAVED] %s\n", json_out.c_str());
  }
  if (eng.use_moe_slru) {
    const auto st = eng.moe_slru_cache.stats();
    const uint64_t tot = eng.moe_slru_dma_uploads + eng.moe_slru_dma_skips;
    std::printf("[SLRU-MOE] hit_rate=%.1f%% (hits=%llu misses=%llu evict=%llu) | dma_skip=%llu/%llu (%.1f%%)\n",
                st.hit_rate() * 100.0, (unsigned long long)st.hits, (unsigned long long)st.misses,
                (unsigned long long)st.evictions, (unsigned long long)eng.moe_slru_dma_skips,
                (unsigned long long)tot, tot ? (100.0 * eng.moe_slru_dma_skips / tot) : 0.0);
  }
  eng.report_gtt_hyb_stats();

  return 0;
}
