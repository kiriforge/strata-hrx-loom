// Phase 8: Full End-to-End Windows Native HRX-Loom Engine for Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL.gguf
// Directly reads GGUF + PLE ngram-Q8_0.gguf with zero format conversion.
// Executes all 40 layers (HC + PLE blk.1 + 30 GDN + 10 QSA + 40 MoE Top-8 + Shared Q8_0 + Q6_K LM Head)
// in a single pre-recorded reusable HRX HAL command buffer per token.

#include "hrx_hal_runtime.h"
#include "ggml_quant_tables_all.h"

#include <algorithm>
#include <array>
#include <chrono>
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
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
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

static std::string resolve_kernel_dir_e2e() {
  namespace fs = std::filesystem;
  auto has_kernels = [](const fs::path& d) {
    std::error_code ec;
    return fs::is_directory(d, ec) && fs::is_regular_file(d / "qwen4_layer_ops.loom", ec);
  };
  if (const char* env_kd = std::getenv("STRATA_HRX_KERNEL_DIR")) {
    if (env_kd[0] != '\0' && has_kernels(fs::path(env_kd))) return fs::path(env_kd).string();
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

static std::string detect_amdgpu_device_uri_e2e() {
  auto run_cmd = [](const std::string& cmd) -> std::string {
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
  std::vector<std::string> cmds;
  if (const char* lb = std::getenv("STRATA_HRX_LOOM_BIN_DIR")) {
    if (lb[0] != '\0') {
#ifdef _WIN32
      std::filesystem::path exe = std::filesystem::path(lb) / "amdf-info.exe";
#else
      std::filesystem::path exe = std::filesystem::path(lb) / "amdf-info";
#endif
      std::error_code ec;
      if (std::filesystem::is_regular_file(exe, ec)) {
        cmds.push_back("\"" + exe.string() + "\" --engine=gpu --format=json");
      }
    }
  }
  cmds.push_back("amdf-info --engine=gpu --format=json");
  for (const auto& cmd : cmds) {
    std::string json = run_cmd(cmd);
    size_t ep = json.find("\"endpoints\"");
    size_t idp = json.find("\"id\"", ep == std::string::npos ? 0 : ep);
    if (idp != std::string::npos) {
      size_t col = json.find(':', idp + 4);
      size_t q1 = (col != std::string::npos) ? json.find('"', col + 1) : std::string::npos;
      size_t q2 = (q1 != std::string::npos) ? json.find('"', q1 + 1) : std::string::npos;
      if (q2 != std::string::npos && q2 > q1 + 16) {
        return "amdgpu://id/" + json.substr(q1 + 1, q2 - q1 - 1);
      }
    }
  }
  return {};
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

static float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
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
};

static size_t ggml_type_block_elems(uint32_t t) {
  switch (t) {
    case GGML_F32: case GGML_F16: case GGML_BF16: return 1;
    case GGML_Q4_0: case GGML_Q4_1: case GGML_Q5_0: case GGML_Q5_1: case GGML_Q8_0: case GGML_IQ4_NL: return 32;
    case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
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
  uint64_t data_offset = 0;
  uint64_t alignment = 32;
  std::unordered_map<std::string, GgufTensorInfo> tensors;
  std::vector<std::string> vocab;
  uint64_t ple_mult[3] = {0, 0, 0};
  uint64_t ple_offsets[16] = {};
  uint64_t ple_vocab[16] = {};
  int32_t ple_eos = 248044;
  int32_t tok_eos = 248046;

  ~GgufFile() { if (fp) std::fclose(fp); }

  template <typename T>
  bool read_pod(T& v) { return std::fread(&v, sizeof(T), 1, fp) == 1; }

  bool read_str(std::string& s) {
    uint64_t len = 0;
    if (!read_pod(len)) return false;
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
        if (et == 8) {
          for (uint64_t i = 0; i < cnt; ++i) { std::string tmp; if (!read_str(tmp)) return false; }
          return true;
        }
        size_t sz = (et == 0 || et == 1 || et == 7) ? 1 : (et == 2 || et == 3) ? 2 : (et == 4 || et == 5 || et == 6) ? 4 : 8;
        return hrx_fseek64(fp, (int64_t)(sz * cnt), SEEK_CUR) == 0;
      }
      default: return false;
    }
  }

  bool read_u64_array(uint64_t* dst, size_t expected) {
    uint32_t et = 0; uint64_t cnt = 0;
    if (!read_pod(et) || !read_pod(cnt)) return false;
    for (uint64_t i = 0; i < cnt; ++i) {
      uint64_t val = 0;
      if (et == 10) { read_pod(val); }
      else if (et == 11) { int64_t sv = 0; read_pod(sv); val = (uint64_t)sv; }
      else if (et == 4) { uint32_t uv = 0; read_pod(uv); val = uv; }
      else if (et == 5) { int32_t sv = 0; read_pod(sv); val = (uint64_t)sv; }
      else return false;
      if (i < expected) dst[i] = val;
    }
    return true;
  }

  bool open(const std::string& path, bool load_vocab) {
    fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    char magic[4];
    uint32_t ver = 0;
    uint64_t nt = 0, nkv = 0;
    if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) return false;
    if (!read_pod(ver) || !read_pod(nt) || !read_pod(nkv)) return false;
    for (uint64_t i = 0; i < nkv; ++i) {
      std::string k;
      uint32_t vt = 0;
      if (!read_str(k) || !read_pod(vt)) return false;
      if (k == "general.alignment" && (vt == 4 || vt == 10)) {
        if (vt == 4) { uint32_t a = 32; read_pod(a); alignment = a; }
        else { read_pod(alignment); }
      } else if (k == "qwen4exp.ple.layer_multipliers" && vt == 9) {
        if (!read_u64_array(ple_mult, 3)) return false;
      } else if (k == "qwen4exp.ple.head_offsets" && vt == 9) {
        if (!read_u64_array(ple_offsets, 16)) return false;
      } else if (k == "qwen4exp.ple.head_vocab_sizes" && vt == 9) {
        if (!read_u64_array(ple_vocab, 16)) return false;
      } else if (k == "qwen4exp.ple.eos_token_id" && (vt == 4 || vt == 5)) {
        read_pod(ple_eos);
      } else if (k == "tokenizer.ggml.eos_token_id" && (vt == 4 || vt == 5)) {
        read_pod(tok_eos);
      } else if (load_vocab && k == "tokenizer.ggml.tokens" && vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!read_pod(et) || !read_pod(cnt) || et != 8) return false;
        vocab.resize((size_t)cnt);
        for (uint64_t j = 0; j < cnt; ++j) {
          if (!read_str(vocab[(size_t)j])) return false;
        }
      } else {
        if (!skip_val(vt)) return false;
      }
    }
    for (uint64_t i = 0; i < nt; ++i) {
      GgufTensorInfo ti;
      uint32_t nd = 0;
      if (!read_str(ti.name) || !read_pod(nd)) return false;
      ti.dims.resize(nd);
      uint64_t nelems = 1;
      for (uint32_t d = 0; d < nd; ++d) {
        if (!read_pod(ti.dims[d])) return false;
        nelems *= ti.dims[d];
      }
      if (!read_pod(ti.type) || !read_pod(ti.offset)) return false;
      size_t be = ggml_type_block_elems(ti.type);
      size_t bb = ggml_type_block_bytes(ti.type);
      ti.nbytes = (be > 0) ? (nelems / be) * bb : 0;
      tensors[ti.name] = std::move(ti);
    }
    int64_t cur = hrx_ftell64(fp);
    data_offset = ((uint64_t)cur + alignment - 1) / alignment * alignment;
    return true;
  }
};

// GPT-2 byte-level BPE decoder for clean readable token printing
static std::string decode_gpt2_token(const std::string& raw) {
  static bool init = false;
  static std::unordered_map<uint32_t, uint8_t> u2b;
  if (!init) {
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
    for (size_t i = 0; i < bs.size(); ++i) u2b[(uint32_t)cs[i]] = (uint8_t)bs[i];
    init = true;
  }
  std::string out;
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
    auto it = u2b.find(cp);
    if (it != u2b.end()) out.push_back((char)it->second);
    else out.append(raw, i, adv);
    i += adv;
  }
  return out;
}

static std::string json_escape(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c == '\"') o += "\\\"";
    else if (c == '\\') o += "\\\\";
    else if (c == '\n') o += "\\n";
    else if (c == '\r') o += "\\r";
    else if (c == '\t') o += "\\t";
    else if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); o += buf; }
    else o.push_back((char)c);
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
  bool use_reusable_cmd = false;
  bool use_dp4a = false;
  bool use_dp4a_all = false;
  bool use_fuse_v2 = false;
  bool use_fuse_v3 = false;

  std::string kernel_dir;
  double total_jit_ms = 0.0;
  double total_upload_ms = 0.0;
  size_t total_vram_bytes = 0;
  int jit_count = 0;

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
  hrx_hal_buffer_t* b_cos_sin = nullptr;     // [2048, 32, 2] f32
  hrx_hal_buffer_t* b_pos = nullptr;         // [1] i32
  // MoE scratch
  hrx_hal_buffer_t* b_router_logits = nullptr; // [256] f32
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
  hrx_hal_buffer_t* b_qsa_kcache[40] = {};     // [2048, 2, 256] f32
  hrx_hal_buffer_t* b_qsa_vcache[40] = {};     // [2048, 2, 256] f32

  std::unordered_map<hrx_hal_kernel_t*, std::string> kernel_sym;
  // Dispatch list storage (buffers arrays must stay alive)
  struct DispatchItem {
    hrx_hal_kernel_t* kernel = nullptr;
    std::vector<hrx_hal_buffer_t*> bufs;
  };
  std::vector<DispatchItem> step_items;
  std::vector<hrx_hal_dispatch_desc_t> step_descs;

  ~Engine() {
    close_mmap();
    if (step_cmd) hrx_hal_cmdbuf_destroy(step_cmd);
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
    std::string key = loom_name + "|" + sym + "|" + cfg;
    auto it = kernels.find(key);
    if (it != kernels.end()) return it->second;
    std::string path = kernel_dir + "/" + loom_name;
    hrx_hal_kernel_t* k = nullptr;
    double pms = 0, cms = 0, lms = 0;
    size_t hbytes = 0;
    char err[1024] = {};
    if (hrx_hal_kernel_jit(rt, path.c_str(), cfg.c_str(), sym.c_str(), &k, &pms, &cms, &lms, &hbytes, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL JIT %s @%s cfg=[%s]: %s\n", loom_name.c_str(), sym.c_str(), cfg.c_str(), err);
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
        cfg << "config.def @dp.rows = " << rows << " : index\n"
            << "config.def @dp.bpr = " << (cols / 256) << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), "gemv_q6_k_dp4a"), {wb, q8_scratch_for_x, y});
        return;
      } else if (ti.type == GGML_Q5_K && q8_scratch_for_x != nullptr) {
        ensure_q8();
        cfg << "config.def @dp.rows = " << rows << " : index\n"
            << "config.def @dp.bpr = " << (cols / 256) << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), "gemv_q5_k_dp4a"), {wb, q8_scratch_for_x, y});
        return;
      } else if (ti.type == GGML_Q4_K && q8_scratch_for_x != nullptr) {
        ensure_q8();
        cfg << "config.def @dp.rows = " << rows << " : index\n"
            << "config.def @dp.bpr = " << (cols / 256) << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", cfg.str(), "gemv_q4_k_dp4a"), {wb, q8_scratch_for_x, y});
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
      std::fprintf(stderr, "FATAL unsupported dense type %u for %s\n", ti.type, tname.c_str());
      std::exit(1);
    }
  }

  hrx_hal_buffer_t* iq_grid_buf(uint32_t t) {
    switch (t) {
      case GGML_IQ3_S: return b_iq3s_grid;
      case GGML_IQ2_S: return b_iq2s_grid;
      case GGML_IQ2_XS: return b_iq2xs_grid;
      case GGML_IQ2_XXS: return b_iq2xxs_grid;
      case GGML_IQ3_XXS: return b_iq3xxs_grid;
      case GGML_IQ1_S: case GGML_IQ1_M: return b_iq1s_grid;
      default: std::fprintf(stderr, "FATAL unknown IQ type %u\n", t); std::exit(1);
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
      default: std::fprintf(stderr, "FATAL unknown IQ suffix %u\n", t); std::exit(1);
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

    // Precompute exact float64 NEOX partial RoPE cos/sin table [2048][32][2], freq_base = 1e7, n_rot = 64
    std::vector<float> cs(2048 * 32 * 2);
    for (int pos = 0; pos < 2048; ++pos) {
      for (int i = 0; i < 32; ++i) {
        double freq = std::pow(10000000.0, -2.0 * (double)i / 64.0);
        double ang = (double)pos * freq;
        cs[(pos * 32 + i) * 2 + 0] = (float)std::cos(ang);
        cs[(pos * 32 + i) * 2 + 1] = (float)std::sin(ang);
      }
    }
    b_cos_sin = upload_new(cs.data(), cs.size() * sizeof(float));
    b_pos = alloc_buf(4, true);

    b_router_logits = alloc_buf(256 * 4, false);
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
      if (l % 4 == 3) {
        b_qsa_kcache[l] = alloc_buf((size_t)2048 * 2 * 256 * 4, false);
        b_qsa_vcache[l] = alloc_buf((size_t)2048 * 2 * 256 * 4, false);
      } else {
        b_gdn_state[l] = alloc_buf((size_t)32 * 128 * 128 * 4, true);
        b_gdn_conv_st[l] = alloc_buf((size_t)8192 * 3 * 4, true);
      }
    }
  }

  void reset_states() {
    zero_buf(b_ple_hist, 8192 * 9 * 4);
    for (int l = 0; l < 40; ++l) {
      if (l % 4 != 3) {
        zero_buf(b_gdn_state[l], (size_t)32 * 128 * 128 * 4);
        zero_buf(b_gdn_conv_st[l], (size_t)8192 * 3 * 4);
      }
    }
  }

  void load_weights(GgufFile& gguf) {
    double t0 = now_ms();
    const size_t kChunk = 64ULL * 1024 * 1024;
    std::vector<uint8_t> staging(kChunk);
    char err[512] = {};
    size_t loaded_tensors = 0;
    size_t loaded_bytes = 0;
    for (const auto& kv : gguf.tensors) {
      const auto& ti = kv.second;
      // Skip blk.40 (MTP drafter), indexer.* (unused for seq<=2048), token_embd (read on demand from host)
      if (ti.name.rfind("blk.40.", 0) == 0) continue;
      if (ti.name.find(".indexer.") != std::string::npos) continue;
      if (ti.name == "token_embd.weight") {
        wmeta[ti.name] = ti;
        continue;
      }
      hrx_hal_buffer_t* b = alloc_buf(ti.nbytes, false);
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
      weights[ti.name] = b;
      wmeta[ti.name] = ti;
      loaded_tensors++;
      loaded_bytes += ti.nbytes;
    }
    total_upload_ms = now_ms() - t0;
    std::printf("[LOAD] %zu tensors (%.3f GiB) uploaded to VRAM in %.2f s (%.2f GiB/s) | Total VRAM %.3f GiB\n",
                loaded_tensors, loaded_bytes / (1024.0 * 1024.0 * 1024.0),
                total_upload_ms / 1000.0,
                (loaded_bytes / (1024.0 * 1024.0 * 1024.0)) / (total_upload_ms / 1000.0),
                total_vram_bytes / (1024.0 * 1024.0 * 1024.0));
  }

  void build_layer_dispatches(std::vector<DispatchItem>& list, int l) {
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

      // 2. HC Read (Attn/GDN) — fused down_silu_split & fused up+mix+q8_1 (with non-Q8_0 fallback for UD models!)
      if (!use_fuse_v2) push(list, k_qxn, {b_xn, b_q8_xn});
      push(list, k_q8_down, {weights.at(pfx + "hc_attn_down_inject.weight"), b_q8_xn, b_hc_lo, b_hc_inj});
      bool attn_up_q8 = (wmeta.at(pfx + "hc_attn_up.weight").type == GGML_Q8_0);
      if (use_fuse_v3 && attn_up_q8) {
        push(list, k_hc_up_mix, {weights.at(pfx + "hc_attn_up.weight"), b_hc_lo, b_xn, b_mixed, b_q8_mixed});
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
        emit_dense_gemv(list, pfx + "attn_k.weight", b_mixed, b_k_raw);
        emit_dense_gemv(list, pfx + "attn_v.weight", b_mixed, b_v_raw);
        auto* k_qsa_prep = get_kernel("qwen4_layer_ops.loom", "", "qsa_prep_rope_kv_f32");
        push(list, k_qsa_prep, {b_q_full, b_k_raw, b_v_raw,
                                weights.at(pfx + "attn_q_norm.weight"),
                                weights.at(pfx + "attn_k_norm.weight"),
                                b_cos_sin, b_pos, b_q_rot, b_qsa_kcache[l], b_qsa_vcache[l]});
        if (use_fuse_v2) {
          auto* k_qsa_attn_q8 = get_kernel("qwen4_layer_ops_fast.loom", "", "qsa_decode_attn_gate_q8_1_f32");
          push(list, k_qsa_attn_q8, {b_q_rot, b_q_full, b_qsa_kcache[l], b_qsa_vcache[l], b_pos, b_qsa_y, b_q8_4096});
          emit_dense_gemv(list, pfx + "attn_output.weight", b_qsa_y, b_block_out, b_q8_4096, true);
        } else {
          auto* k_qsa_attn = get_kernel("qwen4_layer_ops.loom", "", "qsa_decode_attn_gate_f32");
          push(list, k_qsa_attn, {b_q_rot, b_q_full, b_qsa_kcache[l], b_qsa_vcache[l], b_pos, b_qsa_y});
          emit_dense_gemv(list, pfx + "attn_output.weight", b_qsa_y, b_block_out, b_q8_4096, false);
        }
      } else {
        emit_dense_gemv(list, pfx + "attn_qkv_gate.weight", b_mixed, b_qkv_gate, b_q8_mixed, true);
        emit_dense_gemv(list, pfx + "ssm_beta_alpha.weight", b_mixed, b_ba);
        auto* k_gdn_cl2 = get_kernel("qwen4_layer_ops_fast.loom", "", "fused_gdn_conv_l2norm_f32");
        push(list, k_gdn_cl2, {b_qkv_gate, weights.at(pfx + "ssm_conv1d.weight"), b_gdn_conv_st[l], b_qkv_conv});
        auto* k_gdn_d = get_kernel("qwen4_layer_ops_fast.loom", "", use_fuse_v2 ? "gdn_delta_tile8_reg_f32" : "gdn_delta_tile4_f32");
        push(list, k_gdn_d, {b_gdn_state[l], b_qkv_conv, b_ba,
                             weights.at(pfx + "ssm_dt.bias"), weights.at(pfx + "ssm_a"), b_gdn_y});
        if (use_fuse_v2) {
          auto* k_gdn_on_q8 = get_kernel("qwen4_layer_ops_fast.loom", "", "gdn_out_norm_gate_q8_1_f32");
          push(list, k_gdn_on_q8, {b_qkv_gate, weights.at(pfx + "ssm_norm.weight"), b_gdn_y, b_q8_4096});
          emit_dense_gemv(list, pfx + "ssm_out.weight", b_gdn_y, b_block_out, b_q8_4096, true);
        } else {
          auto* k_gdn_on = get_kernel("qwen4_layer_ops_fast.loom", "", "gdn_out_norm_gate_f32");
          push(list, k_gdn_on, {b_qkv_gate, weights.at(pfx + "ssm_norm.weight"), b_gdn_y});
          emit_dense_gemv(list, pfx + "ssm_out.weight", b_gdn_y, b_block_out, b_q8_4096, false);
        }
      }

      // 4+5. Fused HC Write (Attn/GDN) + HC Norm (FFN) -> HC Read (FFN)
      if (use_fuse_v2) {
        push(list, k_hc_wr_norm, {b_R, b_block_out, b_hc_inj, weights.at(pfx + "hc_ffn_norm.weight"), b_xn, b_q8_xn});
      } else {
        push(list, k_hc_wr_norm, {b_R, b_block_out, b_hc_inj, weights.at(pfx + "hc_ffn_norm.weight"), b_xn});
        push(list, k_qxn, {b_xn, b_q8_xn});
      }
      push(list, k_q8_down, {weights.at(pfx + "hc_ffn_down_inject.weight"), b_q8_xn, b_hc_lo, b_hc_inj});
      bool ffn_up_q8 = (wmeta.at(pfx + "hc_ffn_up.weight").type == GGML_Q8_0);
      if (use_fuse_v3 && ffn_up_q8) {
        push(list, k_hc_up_mix, {weights.at(pfx + "hc_ffn_up.weight"), b_hc_lo, b_xn, b_mixed, b_q8_mixed});
      } else if (use_fuse_v2 && ffn_up_q8) {
        push(list, k_q8_hcup, {weights.at(pfx + "hc_ffn_up.weight"), b_hc_lo, b_hc_up});
        push(list, k_hc_mix_q8, {b_xn, b_hc_up, b_mixed, b_q8_mixed});
      } else {
        push(list, k_qlo, {b_hc_lo, b_q8_hclo});
        emit_dense_gemv(list, pfx + "hc_ffn_up.weight", b_hc_lo, b_hc_up, b_q8_hclo, true);
        push(list, k_hc_mix_q8, {b_xn, b_hc_up, b_mixed, b_q8_mixed});
      }

      // 6. MoE Router + Shared Gate + Routed Top-8 DP4A + Shared Expert (Q8_0 fused or generic fallback!)
      bool shexp_q8 = (wmeta.at(pfx + "ffn_gate_shexp.weight").type == GGML_Q8_0 &&
                       wmeta.at(pfx + "ffn_up_shexp.weight").type == GGML_Q8_0 &&
                       wmeta.at(pfx + "ffn_down_shexp.weight").type == GGML_Q8_0);
      emit_dense_gemv(list, pfx + "ffn_gate_inp.weight", b_mixed, b_router_logits);
      if (shexp_q8) {
        auto* k_sh_gu = get_kernel("dense_gemvs_dp4a.loom", "", "fused_shared_gu_swiglu_q8_dp4a");
        push(list, k_sh_gu, {weights.at(pfx + "ffn_gate_shexp.weight"),
                             weights.at(pfx + "ffn_up_shexp.weight"), b_q8_mixed, b_sh_inter});
      } else {
        emit_dense_gemv(list, pfx + "ffn_gate_shexp.weight", b_mixed, b_ple_val, b_q8_mixed, true);
        emit_dense_gemv(list, pfx + "ffn_up_shexp.weight", b_mixed, b_moe_out, b_q8_mixed, true);
        push(list, get_kernel("qwen4_layer_ops_fast.loom", "", "swiglu_f32_512"), {b_ple_val, b_moe_out, b_sh_inter});
      }
      auto* k_router = get_kernel("qwen4_layer_ops.loom", "", "router_topk8_shexp_f32");
      push(list, k_router, {b_router_logits, weights.at(pfx + "ffn_gate_inp_shexp.weight"),
                            b_mixed, b_topk_ids, b_topk_w, b_shexp_gate});
      if (!use_fuse_v2 && shexp_q8) push(list, k_qsh, {b_sh_inter, b_q8_sh});

      uint32_t gu_type = wmeta.at(pfx + "ffn_gate_exps.weight").type;
      uint32_t dn_type = wmeta.at(pfx + "ffn_down_exps.weight").type;
      auto* k_moe_gu = get_kernel("moe_experts_dp4a.loom", "", "fused_moe_gu_swiglu_" + iq_suffix(gu_type) + "_dp4a");
      push(list, k_moe_gu, {weights.at(pfx + "ffn_gate_exps.weight"),
                            weights.at(pfx + "ffn_up_exps.weight"),
                            iq_grid_buf(gu_type), b_topk_ids, b_q8_mixed, b_moe_inter});
      if (use_fuse_v3 && shexp_q8) {
        // Overlap shared_down (writing into idle b_hc_up) with moe_gu!
        auto* k_sh_dn_out = get_kernel("dense_gemvs_dp4a.loom", "", "fused_shared_down_q8_f32_out");
        push(list, k_sh_dn_out, {weights.at(pfx + "ffn_down_shexp.weight"),
                                 b_sh_inter, b_shexp_gate, b_hc_up});
        push(list, k_q4k, {b_moe_inter, b_q8_4096});
        auto* k_moe_dn_sh = get_kernel("moe_experts_dp4a.loom", "", "fused_moe_down_combine_addsh_" + iq_suffix(dn_type) + "_dp4a");
        push(list, k_moe_dn_sh, {weights.at(pfx + "ffn_down_exps.weight"),
                                 iq_grid_buf(dn_type), b_topk_ids, b_topk_w, b_q8_4096, b_hc_up, b_block_out});
      } else if (!shexp_q8) {
        // Generic non-Q8_0 shared expert down (JP-UD-IQ2_S Q5_K!)
        push(list, k_qsh, {b_sh_inter, b_q8_sh});
        emit_dense_gemv(list, pfx + "ffn_down_shexp.weight", b_sh_inter, b_ple_val, b_q8_sh, true);
        push(list, get_kernel("qwen4_layer_ops_fast.loom", "", "scale_vec2048_f32"), {b_ple_val, b_shexp_gate, b_hc_up});
        push(list, k_q4k, {b_moe_inter, b_q8_4096});
        auto* k_moe_dn_sh = get_kernel("moe_experts_dp4a.loom", "", "fused_moe_down_combine_addsh_" + iq_suffix(dn_type) + "_dp4a");
        push(list, k_moe_dn_sh, {weights.at(pfx + "ffn_down_exps.weight"),
                                 iq_grid_buf(dn_type), b_topk_ids, b_topk_w, b_q8_4096, b_hc_up, b_block_out});
      } else {
        push(list, k_q4k, {b_moe_inter, b_q8_4096});
        auto* k_moe_dn = get_kernel("moe_experts_dp4a.loom", "", "fused_moe_down_combine_" + iq_suffix(dn_type) + "_dp4a");
        push(list, k_moe_dn, {weights.at(pfx + "ffn_down_exps.weight"),
                              iq_grid_buf(dn_type), b_topk_ids, b_topk_w, b_q8_4096, b_moe_out});
        if (use_fuse_v2) {
          auto* k_sh_dn_f32 = get_kernel("dense_gemvs_dp4a.loom", "", "fused_shared_down_add_q8_f32_direct");
          push(list, k_sh_dn_f32, {weights.at(pfx + "ffn_down_shexp.weight"),
                                   b_sh_inter, b_moe_out, b_shexp_gate, b_block_out});
        } else {
          auto* k_sh_dn = get_kernel("dense_gemvs_dp4a.loom", "", "fused_shared_down_add_q8_dp4a");
          push(list, k_sh_dn, {weights.at(pfx + "ffn_down_shexp.weight"),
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
      auto* k_qsa_prep = get_kernel("qwen4_layer_ops.loom", "", "qsa_prep_rope_kv_f32");
      push(list, k_qsa_prep, {b_q_full, b_k_raw, b_v_raw,
                              weights.at(pfx + "attn_q_norm.weight"),
                              weights.at(pfx + "attn_k_norm.weight"),
                              b_cos_sin, b_pos, b_q_rot, b_qsa_kcache[l], b_qsa_vcache[l]});
      auto* k_qsa_attn = get_kernel("qwen4_layer_ops.loom", "", "qsa_decode_attn_gate_f32");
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
    step_items.clear();
    for (int l = 0; l < 40; ++l) build_layer_dispatches(step_items, l);

    // Final output HC Read (no inject) + LM Head Q6_K + 2-stage Argmax
    auto* k_hc_norm = get_kernel("qwen4_layer_ops.loom", "", "hc_rmsnorm_f32");
    auto* k_hc_down_only = get_kernel("qwen4_layer_ops.loom", "", "hc_down_silu_only_f32");
    auto* k_hc_mix = get_kernel("qwen4_layer_ops.loom", "", "hc_mix_f32");
    if (use_dp4a_all) {
      auto* k_hc_wr_norm = get_kernel("qwen4_layer_ops_fast.loom", "", "fused_hc_write_rmsnorm_f32");
      auto* k_hc_mix_q8 = get_kernel("qwen4_layer_ops_fast.loom", "", "fused_hc_mix_q8_1_f32");
      push(step_items, k_hc_wr_norm, {b_R, b_block_out, b_hc_inj, weights.at("output_hc_norm.weight"), b_xn});
      emit_dense_gemv(step_items, "output_hc_down.weight", b_xn, b_hc_v);
      push(step_items, k_hc_down_only, {b_hc_v, b_hc_lo});
      emit_dense_gemv(step_items, "output_hc_up.weight", b_hc_lo, b_hc_up);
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
          b == b_q_full || b == b_k_raw || b == b_v_raw || b == b_q_rot || b == b_qsa_y ||
          b == b_router_logits || b == b_topk_ids || b == b_topk_w || b == b_shexp_gate ||
          b == b_moe_inter || b == b_moe_out || b == b_sh_inter ||
          b == b_logits || b == b_arg_val || b == b_arg_idx || b == b_out_id) return true;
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
      if (sym == "fused_hc_up_mix_q8_1_f32") return {it.bufs[3], it.bufs[4]};
      if (sym == "ple_conv_add_update_f32" || sym == "ple_conv_add_update_f16_f32") return {it.bufs[0], it.bufs[4]};
      if (sym == "gdn_conv_silu_f32" || sym == "fused_gdn_conv_l2norm_f32") return {it.bufs[2], it.bufs[3]};
      if (sym == "gdn_qk_l2norm_f32") return {it.bufs[0]};
      if (sym == "gdn_step_out_norm_f32") return {it.bufs[0], it.bufs[7]};
      if (sym == "gdn_delta_tile4_f32" || sym == "gdn_delta_tile8_reg_f32") return {it.bufs[0], it.bufs[5]};
      if (sym == "gdn_out_norm_gate_f32") return {it.bufs[2]};
      if (sym == "gdn_out_norm_gate_q8_1_f32") return {it.bufs[2], it.bufs[3]};
      if (sym == "qsa_prep_rope_kv_f32") return {it.bufs[7], it.bufs[8], it.bufs[9]};
      if (sym == "qsa_decode_attn_gate_q8_1_f32") return {it.bufs[5], it.bufs[6]};
      if (sym == "router_topk8_shexp_f32" || sym == "router_topk8_shexp_warp_f32") return {it.bufs[3], it.bufs[4], it.bufs[5]};
      if (sym == "argmax_stage1_f32") return {it.bufs[1], it.bufs[2]};
      if (sym == "hc_write_f32") return {it.bufs[0]};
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
    // Conservative check: if dispatch i reads OR writes any buffer written since last barrier, place barrier after i-1.
    for (size_t i = 0; i < step_items.size(); ++i) {
      bool hazard = false;
      for (auto* b : step_items[i].bufs) {
        if (!is_writable(b)) continue;
        if (std::find(dirty.begin(), dirty.end(), b) != dirty.end()) {
          hazard = true;
          break;
        }
      }
      if (hazard && i > 0) {
        step_descs[i - 1].barrier_after = 1;
        n_barriers++;
        dirty.clear();
      }
      auto ws = get_writes(step_items[i]);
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

  // Host-side zero-copy mmap PLE (Q8_0 or IQ4_NL auto-detected!) + token_embd read & upload
  const uint8_t* model_mmap = nullptr;
  const uint8_t* ngram_mmap = nullptr;
  uint32_t ngram_type = GGML_Q8_0;
#ifdef _WIN32
  HANDLE h_mfile = INVALID_HANDLE_VALUE, h_mmap = nullptr;
  HANDLE h_nfile = INVALID_HANDLE_VALUE, h_nmap = nullptr;
  void init_mmap(const std::string& mp, const std::string& np) {
    // Opt-in via STRATA_HRX_MMAP=1 (default off: 20 GiB ngram mmap thrashes 32 GiB RAM working set!)
    const char* em = std::getenv("STRATA_HRX_MMAP");
    if (!em || std::string(em) != "1") {
      std::printf("[IO] direct fread mode (ngram type=%u)\n", ngram_type);
      return;
    }
    h_mfile = CreateFileA(mp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h_mfile != INVALID_HANDLE_VALUE) {
      h_mmap = CreateFileMappingA(h_mfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
      if (h_mmap) model_mmap = (const uint8_t*)MapViewOfFile(h_mmap, FILE_MAP_READ, 0, 0, 0);
    }
    h_nfile = CreateFileA(np.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h_nfile != INVALID_HANDLE_VALUE) {
      h_nmap = CreateFileMappingA(h_nfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
      if (h_nmap) ngram_mmap = (const uint8_t*)MapViewOfFile(h_nmap, FILE_MAP_READ, 0, 0, 0);
    }
    std::printf("[MMAP] model=%s, ngram=%s (type=%u)\n", model_mmap ? "OK" : "FALLBACK", ngram_mmap ? "OK" : "FALLBACK", ngram_type);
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
  void init_mmap(const std::string&, const std::string&) {}
  void close_mmap() {}
#endif

  int32_t forward_token(GgufFile& model, GgufFile& ngram, uint64_t ngram_data_off,
                        int32_t tok, int32_t pos, int32_t prev[2],
                        double* out_host_us, double* out_gpu_us, bool debug_layers = false) {
    char err[512] = {};
    double th0 = now_ms();

    // 1. Read token_embd[tok] (auto-detect BF16 / F16 / IQ4_NL / Q8_0!) and broadcast to R[4, 2048]
    const auto& emb_ti = wmeta.at("token_embd.weight");
    float emb_f32[2048];
    uint64_t emb_row_bytes = (emb_ti.type == GGML_IQ4_NL) ? (64ULL * 18ULL)
                           : (emb_ti.type == GGML_Q8_0) ? (64ULL * 34ULL)
                           : (2048ULL * 2ULL);
    uint64_t emb_pos = model.data_offset + emb_ti.offset + (uint64_t)tok * emb_row_bytes;
    uint8_t emb_raw[2048 * 2];
    const uint8_t* ep = nullptr;
    if (model_mmap) {
      ep = model_mmap + emb_pos;
    } else {
      hrx_fseek64(model.fp, (int64_t)emb_pos, SEEK_SET);
      std::fread(emb_raw, 1, (size_t)emb_row_bytes, model.fp);
      ep = emb_raw;
    }
    if (emb_ti.type == GGML_IQ4_NL) {
      for (int b = 0; b < 64; ++b) {
        uint16_t dh = 0; std::memcpy(&dh, ep + b * 18, 2);
        float d = fp16_to_f32(dh);
        const uint8_t* qs = ep + b * 18 + 2;
        for (int j = 0; j < 16; ++j) {
          uint8_t q = qs[j];
          emb_f32[b * 32 + j] = d * (float)kValuesIq4nlI8[q & 15];
          emb_f32[b * 32 + j + 16] = d * (float)kValuesIq4nlI8[q >> 4];
        }
      }
    } else if (emb_ti.type == GGML_Q8_0) {
      for (int b = 0; b < 64; ++b) {
        uint16_t dh = 0; std::memcpy(&dh, ep + b * 34, 2);
        float d = fp16_to_f32(dh);
        const int8_t* qs = (const int8_t*)(ep + b * 34 + 2);
        for (int j = 0; j < 32; ++j) emb_f32[b * 32 + j] = d * (float)qs[j];
      }
    } else if (emb_ti.type == GGML_F16) {
      for (int d = 0; d < 2048; ++d) {
        uint16_t h = 0; std::memcpy(&h, ep + d * 2, 2);
        emb_f32[d] = fp16_to_f32(h);
      }
    } else {
      for (int d = 0; d < 2048; ++d) {
        uint16_t b = 0; std::memcpy(&b, ep + d * 2, 2);
        emb_f32[d] = bf16_to_f32(b);
      }
    }
    float r_host[4 * 2048];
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
        rows16[head] = (uint32_t)(mixed % model.ple_vocab[head] + model.ple_offsets[head]);
      }
    }
    float ple_emb[2048];
    const uint64_t row_bytes = (ngram_type == GGML_IQ4_NL) ? 72ULL : 136ULL;
    uint8_t row_buf[136];
    for (int h = 0; h < 16; ++h) {
      uint64_t fpos = ngram_data_off + (uint64_t)rows16[h] * row_bytes;
      const uint8_t* src = nullptr;
      if (ngram_mmap) {
        src = ngram_mmap + fpos;
      } else {
        hrx_fseek64(ngram.fp, (int64_t)fpos, SEEK_SET);
        std::fread(row_buf, 1, (size_t)row_bytes, ngram.fp);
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

    // 3. Upload R, ple_emb, pos
    hrx_hal_buffer_upload(rt, b_R, r_host, sizeof(r_host), err, sizeof(err));
    hrx_hal_buffer_upload(rt, b_ple_emb, ple_emb, sizeof(ple_emb), err, sizeof(err));
    hrx_hal_buffer_upload(rt, b_pos, &pos, sizeof(pos), err, sizeof(err));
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
          hrx_hal_buffer_download(rt, b_R, rtmp.data(), 8192 * 4, err, sizeof(err));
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

    int32_t out_id = -1;
    hrx_hal_buffer_download(rt, b_out_id, &out_id, sizeof(out_id), err, sizeof(err));
    return out_id;
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string device_uri;
  std::string model_path;
  std::string ngram_path;
  std::string json_out;
  std::vector<int32_t> prompt_ids = {760, 6511, 314, 6124, 369}; // "The capital of Japan is"
  int max_tokens = 32;
  bool use_dp4a = false;
  bool use_dp4a_all = false;
  bool use_fuse_v2 = false;
  bool use_fuse_v3 = false;
  bool debug_layers = false;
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

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--device" && i + 1 < argc) device_uri = argv[++i];
    else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--ngram" && i + 1 < argc) ngram_path = argv[++i];
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
    else if (a == "--dp4a") use_dp4a = true;
    else if (a == "--dp4a-all") { use_dp4a = true; use_dp4a_all = true; }
    else if (a == "--dp4a-max") { use_dp4a = true; use_dp4a_all = true; use_fuse_v2 = true; }
    else if (a == "--dp4a-ultra") { use_dp4a = true; use_dp4a_all = true; use_fuse_v2 = true; use_fuse_v3 = true; }
    else if (a == "--no-dp4a") { use_dp4a = false; use_dp4a_all = false; use_fuse_v2 = false; use_fuse_v3 = false; }
    else if (a == "--debug-layers") debug_layers = true;
    else if (a == "--prompt-ids" && i + 1 < argc) {
      prompt_ids.clear();
      std::stringstream ss(argv[++i]);
      std::string item;
      while (std::getline(ss, item, ',')) {
        if (!item.empty()) prompt_ids.push_back(std::atoi(item.c_str()));
      }
    }
  }

  if (model_path.empty()) {
    std::fprintf(stderr, "FATAL --model <path.gguf> is required (or set STRATA_HRX_MODEL).\n");
    return 1;
  }
  auto is_ngram_auto = [](const std::string& s) -> bool {
    if (s.empty()) return true;
    if (s.size() != 4) return false;
    return (s[0] == 'a' || s[0] == 'A') && (s[1] == 'u' || s[1] == 'U') &&
           (s[2] == 't' || s[2] == 'T') && (s[3] == 'o' || s[3] == 'O');
  };
  if (is_ngram_auto(ngram_path)) {
    namespace fs = std::filesystem;
    fs::path mp(model_path);
    std::vector<fs::path> dirs = {
        mp.parent_path(),
        mp.parent_path() / "ngram",
        mp.parent_path().parent_path(),
        mp.parent_path().parent_path() / "ngram",
    };
    bool is_ud = (mp.filename().string().find("UD-") != std::string::npos);
    std::string pref = is_ud ? "engram-IQ4_NL" : "ngram-Q8_0";
    std::string fb = is_ud ? "ngram-Q8_0" : "engram-IQ4_NL";
    auto try_find = [&](const std::string& pat) -> std::string {
      for (const auto& d : dirs) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        for (const auto& ent : fs::directory_iterator(d, ec)) {
          if (!ent.is_regular_file(ec)) continue;
          if (ent.path().extension() == ".gguf" && ent.path().filename().string().find(pat) != std::string::npos) {
            return ent.path().string();
          }
        }
      }
      return {};
    };
    ngram_path = try_find(pref);
    if (ngram_path.empty()) ngram_path = try_find(fb);
    if (ngram_path.empty()) {
      std::fprintf(stderr, "FATAL --ngram not provided and no ngram/engram GGUF found near %s\n", model_path.c_str());
      return 1;
    }
  }
  std::string kernel_dir = resolve_kernel_dir_e2e();
  if (kernel_dir.empty()) {
    std::fprintf(stderr, "FATAL could not locate kernels/ directory (set STRATA_HRX_KERNEL_DIR).\n");
    return 1;
  }
  if (device_uri.empty()) {
    device_uri = detect_amdgpu_device_uri_e2e();
    if (device_uri.empty()) {
      std::fprintf(stderr, "FATAL --device was not specified and amdf-info auto-detection failed (set STRATA_HRX_DEVICE).\n");
      return 1;
    }
  }

  std::printf("=== Phase 9 (Legacy T=1): Strata HRX-Loom Full 40-Layer E2E Engine ===\n");
  std::printf("  Model : %s\n  Ngram : %s\n  Mode  : %s\n",
              model_path.c_str(), ngram_path.c_str(),
              use_fuse_v3 ? "DP4A-ULTRA (Fuse V3: 734 disp / 641 bar + hc_up+mix+Q8_1 + moe_dn+sh_add overlap!)"
                          : (use_fuse_v2 ? "DP4A-MAX (Fuse V2: -240 quantize/barriers + GDN 1-pass 256-WG + IQ4_XS LDS)"
                                         : (use_dp4a_all ? "DP4A-ALL (All Dense + All 6 MoE DP4A + GDN 128-WG + HC Fused + MinBarrier)"
                                                         : (use_dp4a ? "DP4A-IQ4 (Phase 8)" : "FP32 reference"))));

  GgufFile model, ngram;
  if (!model.open(model_path, true)) {
    std::fprintf(stderr, "FATAL failed to open model GGUF\n");
    return 1;
  }
  if (!ngram.open(ngram_path, false)) {
    std::fprintf(stderr, "FATAL failed to open ngram GGUF\n");
    return 1;
  }
  auto nit = ngram.tensors.find("per_layer_token_embd.weight");
  if (nit == ngram.tensors.end()) {
    std::fprintf(stderr, "FATAL per_layer_token_embd.weight not found in ngram GGUF\n");
    return 1;
  }
  uint64_t ngram_data_off = ngram.data_offset + nit->second.offset;
  std::printf("[GGUF] vocab=%zu, ple_eos=%d, tok_eos=%d, ngram_data_off=%llu\n",
              model.vocab.size(), model.ple_eos, model.tok_eos, (unsigned long long)ngram_data_off);

  Engine eng;
  eng.kernel_dir = kernel_dir;
  eng.use_dp4a = use_dp4a;
  eng.use_dp4a_all = use_dp4a_all;
  eng.use_fuse_v2 = use_fuse_v2;
  eng.use_fuse_v3 = use_fuse_v3;
  eng.ngram_type = nit->second.type;
  eng.init_mmap(model_path, ngram_path);
  char err[512] = {};
  if (hrx_hal_runtime_create(device_uri.c_str(), &eng.rt, err, sizeof(err)) != 0) {
    std::fprintf(stderr, "FATAL runtime_create: %s\n", err);
    return 1;
  }

  eng.init_luts_and_scratch();
  eng.load_weights(model);
  double record_us = 0.0;
  eng.build_full_graph(record_us);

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

  // Run prompt tokens
  int32_t prev[2] = {model.ple_eos, model.ple_eos};
  int32_t next_tok = -1;
  std::printf("\n[PROMPT] (%zu tokens):", prompt_ids.size());
  for (int32_t id : prompt_ids) {
    std::string piece = (id >= 0 && (size_t)id < model.vocab.size()) ? decode_gpt2_token(model.vocab[id]) : "?";
    std::printf("%s", piece.c_str());
  }
  std::printf("\n");

  double pp_t0 = now_ms();
  for (size_t i = 0; i < prompt_ids.size(); ++i) {
    double hus = 0, gus = 0;
    bool dbg = debug_layers && (i == 0 || i + 1 == prompt_ids.size());
    next_tok = eng.forward_token(model, ngram, ngram_data_off, prompt_ids[i], (int32_t)i, prev, &hus, &gus, dbg);
  }
  double pp_ms = now_ms() - pp_t0;

  // Check top-5 logits right after prompt against RustingStrata oracle
  struct TopEntry { int32_t id; float logit; float logprob; std::string raw; };
  std::vector<TopEntry> top5;
  if (check_oracle) {
    std::vector<float> logits(248320);
    hrx_hal_buffer_download(eng.rt, eng.b_logits, logits.data(), logits.size() * 4, err, sizeof(err));
    float mx = -1e30f;
    for (float v : logits) if (v > mx) mx = v;
    double sum_exp = 0.0;
    for (float v : logits) sum_exp += std::exp((double)(v - mx));
    double lse = (double)mx + std::log(sum_exp);
    std::vector<int32_t> idx(248320);
    for (int32_t i = 0; i < 248320; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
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

  // Autoregressive greedy decode loop
  std::vector<int32_t> gen_ids;
  std::string gen_text;
  std::vector<double> gpu_times_us;
  std::vector<double> host_times_us;
  std::vector<double> step_wall_ms;

  int32_t cur_tok = next_tok;
  int32_t cur_pos = (int32_t)prompt_ids.size();
  std::printf("\n[GENERATE %d tokens (greedy temp=0)]:\n", max_tokens);
  double tg_t0 = now_ms();
  for (int step = 0; step < max_tokens; ++step) {
    gen_ids.push_back(cur_tok);
    std::string piece = (cur_tok >= 0 && (size_t)cur_tok < model.vocab.size())
                            ? decode_gpt2_token(model.vocab[cur_tok]) : "?";
    gen_text += piece;
    std::printf("%s", piece.c_str());
    std::fflush(stdout);
    if (cur_tok == model.tok_eos || step + 1 == max_tokens) break;
    double st0 = now_ms();
    double hus = 0, gus = 0;
    cur_tok = eng.forward_token(model, ngram, ngram_data_off, cur_tok, cur_pos++, prev, &hus, &gus, false);
    double st1 = now_ms();
    host_times_us.push_back(hus);
    gpu_times_us.push_back(gus);
    step_wall_ms.push_back(st1 - st0);
  }
  double tg_ms = now_ms() - tg_t0;
  std::printf("\n\n");

  double mean_gpu_ms = 0.0, mean_host_ms = 0.0, p50_wall_ms = 0.0;
  if (!gpu_times_us.empty()) {
    for (double v : gpu_times_us) mean_gpu_ms += v / 1000.0;
    mean_gpu_ms /= gpu_times_us.size();
    for (double v : host_times_us) mean_host_ms += v / 1000.0;
    mean_host_ms /= host_times_us.size();
    auto sw = step_wall_ms;
    std::sort(sw.begin(), sw.end());
    p50_wall_ms = sw[sw.size() / 2];
  }
  double e2e_tps = (!step_wall_ms.empty()) ? (1000.0 * step_wall_ms.size() / tg_ms) : 0.0;
  double gpu_only_tps = (mean_gpu_ms > 0.0) ? (1000.0 / mean_gpu_ms) : 0.0;

  std::printf("=== E2E PERFORMANCE SUMMARY ===\n");
  std::printf("  Prompt (%zu tok)   : %.2f ms (%.2f tok/s)\n", prompt_ids.size(), pp_ms, 1000.0 * prompt_ids.size() / pp_ms);
  std::printf("  Decode (%zu steps) : %.2f ms total | E2E = %.2f tok/s (p50 %.2f ms/tok)\n",
              step_wall_ms.size(), tg_ms, e2e_tps, p50_wall_ms);
  std::printf("  Breakdown/tok     : GPU cmdbuf = %.2f ms (%.2f tok/s) | Host PLE+Upload = %.2f ms\n",
              mean_gpu_ms, gpu_only_tps, mean_host_ms);
  std::printf("  Reusable cmdbuf   : %s (dispatches=%zu, record=%.2f ms)\n",
              eng.use_reusable_cmd ? "YES" : "NO (ONE_SHOT)", eng.step_descs.size(), record_us / 1000.0);

  if (!json_out.empty()) {
    std::ofstream jf(json_out);
    jf << "{\n";
    jf << "  \"model\": \"" << json_escape(model_path) << "\",\n";
    jf << "  \"dp4a\": " << (use_dp4a ? "true" : "false") << ",\n";
    jf << "  \"dp4a_all\": " << (use_dp4a_all ? "true" : "false") << ",\n";
    jf << "  \"fuse_v2\": " << (use_fuse_v2 ? "true" : "false") << ",\n";
    jf << "  \"fuse_v3\": " << (use_fuse_v3 ? "true" : "false") << ",\n";
    jf << "  \"reusable_cmdbuf\": " << (eng.use_reusable_cmd ? "true" : "false") << ",\n";
    jf << "  \"dispatches_per_token\": " << eng.step_descs.size() << ",\n";
    jf << "  \"jit_kernels\": " << eng.jit_count << ",\n";
    jf << "  \"jit_ms\": " << std::fixed << std::setprecision(2) << eng.total_jit_ms << ",\n";
    jf << "  \"load_ms\": " << eng.total_upload_ms << ",\n";
    jf << "  \"vram_gib\": " << std::setprecision(3) << (eng.total_vram_bytes / (1024.0 * 1024.0 * 1024.0)) << ",\n";
    jf << "  \"cmdbuf_record_ms\": " << std::setprecision(3) << (record_us / 1000.0) << ",\n";
    jf << "  \"prompt_tokens\": " << prompt_ids.size() << ",\n";
    jf << "  \"prompt_ms\": " << std::setprecision(2) << pp_ms << ",\n";
    jf << "  \"decode_steps\": " << step_wall_ms.size() << ",\n";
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

  return 0;
}
