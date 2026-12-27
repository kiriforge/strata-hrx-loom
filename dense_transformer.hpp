#pragma once
// Generic Dense Transformer Engine for HRX-Loom (v1.1)
// Supports: gemma3, gemma2, gemma, llama, qwen2, qwen3, mistral
// Portability:
//   - Zero hardcoded paths, device UUIDs, or wave widths.
//   - Reuses dense_gemvs.loom / dense_gemvs_dp4a.loom for Q4_K / Q5_K / Q6_K / Q8_0 / F16 / BF16 / F32 / IQ4_XS.
//   - Uses dense_transformer_ops.loom parameterized via config.def (@dt.*).
//   - Automatic VRAM budget tracking with GTT shared-pool spill and 1-layer DMA staging fallback.

#include "hrx_hal_runtime.h"
#include "ggml_quant_tables_all.h"
#include "kv_prefix_cache.hpp"
#include "repack_r4.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <io.h>
#include <windows.h>
#endif

namespace strata::dt {

inline bool is_dense_arch(const std::string& arch) {
  return arch == "gemma4" || arch == "gemma3" || arch == "gemma2" || arch == "gemma" ||
         arch == "llama" || arch == "qwen2" || arch == "qwen2vl" || arch == "qwen3" || arch == "qwen3moe" ||
         arch == "mistral" || arch == "mistral3" || arch == "granite" ||
         arch == "phi3" || arch == "olmo2" || arch == "gpt-oss" ||
         arch == "muse-glimmer";
}

// Pure helper: maps "*-00001-of-NNNNN.gguf" (NNNNN >= 2) to "*-00002-of-NNNNN.gguf".
// Returns empty string if filename does not match a split first-shard pattern.
inline std::string resolve_split_second_shard_name(const std::string& filename) {
  static const std::string kTag = "-00001-of-";
  static const std::string kExt = ".gguf";
  const size_t suffix_len = kTag.size() + 5 + kExt.size();
  if (filename.size() < suffix_len) return {};
  const size_t pos = filename.size() - suffix_len;
  if (filename.compare(pos, kTag.size(), kTag) != 0) return {};
  if (filename.compare(filename.size() - kExt.size(), kExt.size(), kExt) != 0) return {};
  const size_t total_pos = pos + kTag.size();
  int total = 0;
  for (size_t i = 0; i < 5; ++i) {
    char c = filename[total_pos + i];
    if (c < '0' || c > '9') return {};
    total = total * 10 + (c - '0');
  }
  if (total < 2) return {};
  std::string out = filename;
  out[pos + 5] = '2';
  return out;
}

enum KvType : int {
  KV_F32 = 0,
  KV_F16 = 1,
  KV_Q8_0 = 2,
  KV_Q4_0 = 3,
  KV_FP8 = 4,
  KV_Q4ROT = 5
};

enum KvOffloadMode : int {
  KV_OFFLOAD_AUTO = 0,
  KV_OFFLOAD_VRAM = 1,
  KV_OFFLOAD_GTT = 2
};

inline bool parse_kv_type(const std::string& s, KvType& out) {
  std::string lo;
  lo.reserve(s.size());
  for (char c : s) lo.push_back((char)((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
  if (lo == "f32" || lo == "fp32") { out = KV_F32; return true; }
  if (lo == "f16" || lo == "fp16") { out = KV_F16; return true; }
  if (lo == "q8_0" || lo == "q8") { out = KV_Q8_0; return true; }
  if (lo == "q4_0" || lo == "q4") { out = KV_Q4_0; return true; }
  if (lo == "q4rot" || lo == "q4_0_rot" || lo == "q4r") { out = KV_Q4ROT; return true; }
  if (lo == "fp8" || lo == "f8" || lo == "e4m3" || lo == "e4m3fn") { out = KV_FP8; return true; }
  return false;
}

inline const char* kv_type_name(KvType t) {
  switch (t) {
    case KV_F32: return "f32";
    case KV_F16: return "f16";
    case KV_Q8_0: return "q8_0";
    case KV_Q4_0: return "q4_0";
    case KV_Q4ROT: return "q4rot";
    case KV_FP8: return "fp8";
    default: return "unknown";
  }
}

inline bool parse_kv_offload_mode(const std::string& s, KvOffloadMode& out) {
  std::string lo;
  lo.reserve(s.size());
  for (char c : s) lo.push_back((char)((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
  if (lo == "auto") { out = KV_OFFLOAD_AUTO; return true; }
  if (lo == "vram") { out = KV_OFFLOAD_VRAM; return true; }
  if (lo == "gtt") { out = KV_OFFLOAD_GTT; return true; }
  return false;
}

inline const char* kv_offload_name(KvOffloadMode m) {
  switch (m) {
    case KV_OFFLOAD_AUTO: return "auto";
    case KV_OFFLOAD_VRAM: return "vram";
    case KV_OFFLOAD_GTT: return "gtt";
    default: return "unknown";
  }
}

inline size_t kv_fp8_row_pad_bytes() {
  const char* s = std::getenv("STRATA_HRX_KV_FP8_PAD_BYTES");
  if (!s || !*s) return 0ULL;
  long long v = std::atoll(s);
  return (v > 0) ? (size_t)v : 0ULL;
}

inline size_t kv_row_bytes(KvType t, uint32_t kv_dim) {
  switch (t) {
    case KV_F32: return (size_t)kv_dim * 4ULL;
    case KV_F16: return (size_t)kv_dim * 2ULL;
    case KV_Q8_0: return ((kv_dim % 32u) == 0u) ? ((size_t)kv_dim / 32ULL) * 34ULL : 0ULL;
    case KV_Q4_0: return ((kv_dim % 32u) == 0u) ? ((size_t)kv_dim / 32ULL) * 18ULL : 0ULL;
    case KV_Q4ROT: return ((kv_dim % 32u) == 0u) ? ((size_t)kv_dim / 32ULL) * 18ULL : 0ULL;
    case KV_FP8: return (size_t)kv_dim + kv_fp8_row_pad_bytes();
    default: return 0ULL;
  }
}

inline bool kv_type_has_gpu_kernels(KvType t) {
  return t == KV_F32 || t == KV_F16 || t == KV_Q8_0 || t == KV_Q4_0 || t == KV_FP8 || t == KV_Q4ROT;
}

inline bool kv_type_supports_head_dim(KvType t, uint32_t head_dim) {
  if (head_dim == 0u) return false;
  if (t == KV_Q4ROT) return (head_dim % 128u) == 0u;
  if (t == KV_Q8_0 || t == KV_Q4_0) return (head_dim % 32u) == 0u;
  return t == KV_F32 || t == KV_F16 || t == KV_FP8;
}

inline uint32_t next_pow2_u32(uint32_t v) {
  if (v <= 1u) return 1u;
  if (v > 0x80000000u) return 0x80000000u;
  v--;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  return v + 1u;
}

// Rows an SWA ring keeps: window + max(prefill chunk, rewind margin), rounded up to 64 (every kernel indexes it with a
// plain remainder). |pow2| keeps the previous rounding to a power of two. |swa_cap| > 0 overrides the row count.
inline int compute_kv_cap(int max_seq, int swa_window, int prefill_chunk_hint, bool pow2 = false, int swa_cap = 0) {
  if (max_seq <= 0) return 0;
  if (swa_window <= 0) return max_seq;
  const int kRewindMargin = pow2 ? 256 : 512;
  uint64_t need = (uint64_t)swa_window + (uint64_t)std::max(prefill_chunk_hint, kRewindMargin);
  if (!pow2 && swa_cap > 0) need = (uint64_t)std::max(swa_cap, swa_window + 64);
  if (need >= (uint64_t)max_seq) return max_seq;
  uint64_t cap = pow2 ? (uint64_t)next_pow2_u32((uint32_t)need) : (need + 63ULL) / 64ULL * 64ULL;
  return (int)std::min<uint64_t>((uint64_t)max_seq, cap);
}

// First token that still has to be computed when a KV cache with |written| rows is cut back to a common prefix of |lcp| tokens;
// 0 = nothing reusable. A ring of |cap| rows holds the last |cap| written ones, and row |lcp| needs the |window| rows before it.
inline size_t kv_rollback_len(size_t written, size_t lcp, size_t cap, size_t window) {
  if (written <= cap) return lcp;
  const size_t l = lcp / 64 * 64;
  return (l >= window && l <= written && cap >= window && written - l <= cap - window) ? l : 0;
}

inline uint64_t estimate_pf_workspace_bytes(const uint32_t n_embd, const uint32_t q_dim,
                                            const uint32_t kv_dim, const uint32_t n_ff,
                                            int chunk_hint) {
  uint64_t m = (uint64_t)std::max(chunk_hint, 128);
  uint64_t per_tok = (uint64_t)n_embd * 6ULL + (uint64_t)q_dim * 10ULL +
                     (uint64_t)kv_dim * 8ULL + (uint64_t)n_ff * 6ULL;
  uint64_t est = m * per_tok + (128ULL * 1024ULL * 1024ULL);
  return est;
}

// Plan per-tensor VRAM vs GTT placement for a layer that does not fit completely in VRAM.
// Priority: attention matrices first (smaller, latency-sensitive), then remaining matrices
// in ascending byte size to pack leftover VRAM with minimal tail waste.
inline std::vector<bool> plan_tensor_vram_gtt(const std::vector<uint64_t>& sizes,
                                              const std::vector<uint8_t>& is_attn,
                                              uint64_t avail_vram_bytes) {
  std::vector<bool> put_vram(sizes.size(), false);
  std::vector<size_t> order(sizes.size());
  for (size_t i = 0; i < sizes.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    bool aa = (a < is_attn.size() && is_attn[a] != 0);
    bool ab = (b < is_attn.size() && is_attn[b] != 0);
    if (aa != ab) return aa;
    return sizes[a] < sizes[b];
  });
  uint64_t rem = avail_vram_bytes;
  for (size_t idx : order) {
    if (sizes[idx] <= rem) {
      put_vram[idx] = true;
      rem -= sizes[idx];
    }
  }
  return put_vram;
}

inline int dt_fseek64(FILE* fp, int64_t off, int origin) {
#ifdef _WIN32
  return _fseeki64(fp, off, origin);
#else
  return fseeko(fp, (off_t)off, origin);
#endif
}

// Positioned read of n bytes: one pread instead of lseek + buffered reads. The FILE position is unspecified afterwards.
inline bool dt_read_at(FILE* fp, uint64_t off, void* dst, size_t n) {
#ifdef _WIN32
  return dt_fseek64(fp, (int64_t)off, SEEK_SET) == 0 && std::fread(dst, 1, n, fp) == n;
#else
  const int fd = fileno(fp);
  size_t done = 0;
  while (done < n) {
    const ssize_t r = ::pread(fd, (char*)dst + done, n - done, (off_t)(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    done += (size_t)r;
  }
  return true;
#endif
}

inline float dt_fp16_to_f32(uint16_t h) {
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

inline uint16_t dt_f32_to_fp16(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;
  if (((bits >> 23) & 0xFFu) == 0xFFu) {
    return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant |= 0x00800000u;
    uint32_t shift = (uint32_t)(14 - exp);
    uint32_t half_bit = 1u << (shift - 1u);
    return (uint16_t)(sign | ((mant + half_bit) >> shift));
  }
  if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
  uint32_t rounded = (mant + 0x00001000u) >> 13;
  if (rounded >= 0x0400u) { rounded = 0; exp += 1; }
  if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
  return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded & 0x03FFu));
}

inline bool quantize_kv_q4_0_row(const float* src, uint32_t kv_dim, uint8_t* dst) {
  if (!src || !dst || kv_dim == 0 || (kv_dim % 32u) != 0u) return false;
  const size_t nblk = (size_t)kv_dim / 32ULL;
  for (size_t b = 0; b < nblk; ++b) {
    const float* x = src + b * 32ULL;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      float ax = std::fabs(x[i]);
      if (ax > amax) amax = ax;
    }
    const float d_f32 = amax / 7.0f;
    const uint16_t dh = dt_f32_to_fp16(d_f32);
    const float d = dt_fp16_to_f32(dh);
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    uint8_t* blk = dst + b * 18ULL;
    std::memcpy(blk, &dh, 2);
    uint8_t* qs = blk + 2;
    for (int j = 0; j < 16; ++j) {
      int q0 = (int)std::lround(x[j] * inv_d) + 8;
      int q1 = (int)std::lround(x[j + 16] * inv_d) + 8;
      if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
      if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
      qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
  }
  return true;
}

inline bool dequantize_kv_q4_0_row(const uint8_t* src, uint32_t kv_dim, float* dst) {
  if (!src || !dst || kv_dim == 0 || (kv_dim % 32u) != 0u) return false;
  const size_t nblk = (size_t)kv_dim / 32ULL;
  for (size_t b = 0; b < nblk; ++b) {
    const uint8_t* blk = src + b * 18ULL;
    uint16_t dh = 0;
    std::memcpy(&dh, blk, 2);
    const float d = dt_fp16_to_f32(dh);
    const uint8_t* qs = blk + 2;
    float* out = dst + b * 32ULL;
    for (int j = 0; j < 16; ++j) {
      const uint8_t q = qs[j];
      out[j] = d * (float)((int)(q & 0x0Fu) - 8);
      out[j + 16] = d * (float)((int)(q >> 4) - 8);
    }
  }
  return true;
}

inline float dt_bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint32_t f32_to_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

inline int default_decode_kv_split(uint32_t n_head, int max_seq) {
  // Scale KV split count with context length so each split's KV sweep stays hot in
  // 64 MB Infinity Cache (gfx1201) / 32 MB MALL (gfx1151) while saturating CUs.
  if (max_seq >= 16384) return (n_head >= 64) ? 8 : 16;
  if (max_seq >= 8192)  return (n_head >= 64) ? 4 : 8;
  return (n_head >= 64) ? 2 : 4;
}

inline size_t dt_type_block_elems(uint32_t t) {
  switch (t) {
    case 0: case 1: case 30: return 1;            // F32, F16, BF16
    case 2: case 3: case 6: case 7: case 8: case 20: case 39: return 32; // Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4
    case 10: case 11: case 12: case 13: case 14:           // Q2_K, Q3_K, Q4_K, Q5_K, Q6_K
    case 16: case 17: case 18: case 21: case 22: case 23: return 256; // IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS
    default: return 0;
  }
}

inline size_t dt_type_block_bytes(uint32_t t) {
  switch (t) {
    case 0: return 4;   // F32
    case 1: case 30: return 2; // F16, BF16
    case 2: return 18;  // Q4_0
    case 3: return 20;  // Q4_1
    case 6: return 22;  // Q5_0
    case 7: return 24;  // Q5_1
    case 8: return 34;  // Q8_0
    case 20: return 18; // IQ4_NL
    case 10: return 84;  // Q2_K
    case 11: return 110; // Q3_K
    case 12: return 144; // Q4_K
    case 13: return 176; // Q5_K
    case 14: return 210; // Q6_K
    case 16: return 66;  // IQ2_XXS
    case 17: return 74;  // IQ2_XS
    case 18: return 98;  // IQ3_XXS
    case 21: return 110; // IQ3_S
    case 22: return 82;  // IQ2_S
    case 23: return 136; // IQ4_XS
    case 39: return 17;  // MXFP4
    default: return 0;
  }
}

inline bool dt_row_bytes(uint32_t type, uint64_t cols, uint64_t& out_bytes) {
  size_t be = dt_type_block_elems(type);
  size_t bb = dt_type_block_bytes(type);
  if (be == 0 || bb == 0 || (cols % be) != 0) return false;
  uint64_t nblk = cols / be;
  if (bb > 0 && nblk > (std::numeric_limits<uint64_t>::max)() / bb) return false;
  out_bytes = nblk * bb;
  return true;
}

inline void dt_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

inline uint8_t dt_parity_sign8(uint32_t field7) {
  uint32_t f = field7 & 0x7Fu;
  uint32_t p = f ^ (f >> 4);
  p ^= (p >> 2);
  p ^= (p >> 1);
  return (uint8_t)(f | ((p & 1u) << 7));
}

// Generic single-row CPU dequantizer matching GGML & HRX-Loom GPU kernels.
// Supports: F32(0), F16(1), BF16(30), Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14),
//           IQ3_XXS(18), IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23).
inline bool decode_quant_row_f32(uint32_t type, const uint8_t* src, size_t src_len,
                                 uint32_t cols, float* out) {
  uint64_t need = 0;
  if (!dt_row_bytes(type, cols, need) || need > src_len) return false;
  if (type == 0) { // F32
    std::memcpy(out, src, (size_t)cols * 4);
    return true;
  }
  if (type == 1) { // F16
    for (uint32_t i = 0; i < cols; ++i) {
      uint16_t h = 0; std::memcpy(&h, src + i * 2, 2);
      out[i] = dt_fp16_to_f32(h);
    }
    return true;
  }
  if (type == 30) { // BF16
    for (uint32_t i = 0; i < cols; ++i) {
      uint16_t b = 0; std::memcpy(&b, src + i * 2, 2);
      out[i] = dt_bf16_to_f32(b);
    }
    return true;
  }
  if (type == 2) { // Q4_0 (18 B / 32)
    size_t nblk = cols / 32;
    for (size_t b = 0; b < nblk; ++b) {
      uint16_t dh = 0; std::memcpy(&dh, src + b * 18, 2);
      float d = dt_fp16_to_f32(dh);
      const uint8_t* qs = src + b * 18 + 2;
      for (int j = 0; j < 16; ++j) {
        uint8_t q = qs[j];
        out[b * 32 + j]      = d * (float)((int)(q & 0xF) - 8);
        out[b * 32 + j + 16] = d * (float)((int)(q >> 4)  - 8);
      }
    }
    return true;
  }
  if (type == 3) { // Q4_1 (20 B / 32: fp16 d, fp16 m, uint8 qs[16])
    size_t nblk = cols / 32;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 20;
      uint16_t dh = 0, mh = 0;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&mh, blk + 2, 2);
      float d = dt_fp16_to_f32(dh);
      float m = dt_fp16_to_f32(mh);
      const uint8_t* qs = blk + 4;
      for (int j = 0; j < 16; ++j) {
        uint8_t q = qs[j];
        out[b * 32 + j]      = d * (float)(q & 0xFu) + m;
        out[b * 32 + j + 16] = d * (float)(q >> 4)   + m;
      }
    }
    return true;
  }
  if (type == 6) { // Q5_0 (22 B / 32: fp16 d, uint32 qh, uint8 qs[16])
    size_t nblk = cols / 32;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 22;
      uint16_t dh = 0;
      uint32_t qh = 0;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&qh, blk + 2, 4);
      float d = dt_fp16_to_f32(dh);
      const uint8_t* qs = blk + 6;
      for (int j = 0; j < 16; ++j) {
        uint8_t q = qs[j];
        uint32_t xh0 = ((qh >> j) & 1u) << 4;
        uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
        int x0 = (int)((q & 0xFu) | xh0) - 16;
        int x1 = (int)((q >> 4)   | xh1) - 16;
        out[b * 32 + j]      = d * (float)x0;
        out[b * 32 + j + 16] = d * (float)x1;
      }
    }
    return true;
  }
  if (type == 7) { // Q5_1 (24 B / 32: fp16 d, fp16 m, uint32 qh, uint8 qs[16])
    size_t nblk = cols / 32;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 24;
      uint16_t dh = 0, mh = 0;
      uint32_t qh = 0;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&mh, blk + 2, 2);
      std::memcpy(&qh, blk + 4, 4);
      float d = dt_fp16_to_f32(dh);
      float m = dt_fp16_to_f32(mh);
      const uint8_t* qs = blk + 8;
      for (int j = 0; j < 16; ++j) {
        uint8_t q = qs[j];
        uint32_t xh0 = ((qh >> j) & 1u) << 4;
        uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
        uint32_t x0 = (q & 0xFu) | xh0;
        uint32_t x1 = (q >> 4)   | xh1;
        out[b * 32 + j]      = d * (float)x0 + m;
        out[b * 32 + j + 16] = d * (float)x1 + m;
      }
    }
    return true;
  }
  if (type == 11) { // Q3_K (110 B / 256)
    size_t nblk = cols / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 110;
      const uint8_t* hm = blk;
      const uint8_t* qs = blk + 32;
      const uint8_t* sc = blk + 96;
      uint16_t dh = 0; std::memcpy(&dh, blk + 108, 2);
      float d_all = dt_fp16_to_f32(dh);
      float* y = out + b * 256;
      for (int sb = 0; sb < 16; ++sb) {
        uint32_t lo4 = (sb < 8) ? (sc[sb] & 0xFu) : ((sc[sb - 8] >> 4) & 0xFu);
        uint32_t hi2 = ((sc[8 + (sb & 3)] >> (2 * (sb >> 2))) & 0x3u) << 4;
        float dl = d_all * (float)((int)(lo4 | hi2) - 32);
        int half = sb >> 3;
        int j4 = (sb & 7) >> 1;
        int lo_hi = sb & 1;
        int qsh = j4 * 2;
        int hsh = half * 4 + j4;
        const uint8_t* qp = qs + half * 32 + lo_hi * 16;
        const uint8_t* hp = hm + lo_hi * 16;
        for (int i = 0; i < 16; ++i) {
          int q2 = (qp[i] >> qsh) & 3;
          int h1 = (hp[i] >> hsh) & 1;
          y[sb * 16 + i] = dl * (float)((q2 | (h1 << 2)) - 4);
        }
      }
    }
    return true;
  }
  if (type == 8) { // Q8_0 (34 B / 32)
    size_t nblk = cols / 32;
    for (size_t b = 0; b < nblk; ++b) {
      uint16_t dh = 0; std::memcpy(&dh, src + b * 34, 2);
      float d = dt_fp16_to_f32(dh);
      const int8_t* qs = (const int8_t*)(src + b * 34 + 2);
      for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float)qs[j];
    }
    return true;
  }
  if (type == 20) { // IQ4_NL (18 B / 32)
    size_t nblk = cols / 32;
    for (size_t b = 0; b < nblk; ++b) {
      uint16_t dh = 0; std::memcpy(&dh, src + b * 18, 2);
      float d = dt_fp16_to_f32(dh);
      const uint8_t* qs = src + b * 18 + 2;
      for (int j = 0; j < 16; ++j) {
        uint8_t q = qs[j];
        out[b * 32 + j] = d * (float)kValuesIq4nlI8[q & 0xF];
        out[b * 32 + j + 16] = d * (float)kValuesIq4nlI8[q >> 4];
      }
    }
    return true;
  }
  if (type == 12) { // Q4_K (144 B / 256)
    size_t nblk = cols / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 144;
      uint16_t dh = 0, dmh = 0;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&dmh, blk + 2, 2);
      float d = dt_fp16_to_f32(dh);
      float dmin = dt_fp16_to_f32(dmh);
      const uint8_t* sc_ptr = blk + 4;
      const uint8_t* qs = blk + 16;
      float* y = out + b * 256;
      int is = 0;
      for (int j = 0; j < 256; j += 64) {
        uint8_t sc1, m1, sc2, m2;
        dt_get_scale_min_k4(is + 0, sc_ptr, sc1, m1);
        float d1 = d * (float)sc1, mm1 = dmin * (float)m1;
        dt_get_scale_min_k4(is + 1, sc_ptr, sc2, m2);
        float d2 = d * (float)sc2, mm2 = dmin * (float)m2;
        for (int l = 0; l < 32; ++l) y[j + l] = d1 * (float)(qs[l] & 0xF) - mm1;
        for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (float)(qs[l] >> 4) - mm2;
        qs += 32;
        is += 2;
      }
    }
    return true;
  }
  if (type == 13) { // Q5_K (176 B / 256)
    size_t nblk = cols / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 176;
      uint16_t dh = 0, dmh = 0;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&dmh, blk + 2, 2);
      float d = dt_fp16_to_f32(dh);
      float dmin = dt_fp16_to_f32(dmh);
      const uint8_t* sc_ptr = blk + 4;
      const uint8_t* qh = blk + 16;
      const uint8_t* ql = blk + 48;
      float* y = out + b * 256;
      int is = 0;
      uint8_t u1 = 1, u2 = 2;
      for (int j = 0; j < 256; j += 64) {
        uint8_t sc1, m1, sc2, m2;
        dt_get_scale_min_k4(is + 0, sc_ptr, sc1, m1);
        float d1 = d * (float)sc1, mm1 = dmin * (float)m1;
        dt_get_scale_min_k4(is + 1, sc_ptr, sc2, m2);
        float d2 = d * (float)sc2, mm2 = dmin * (float)m2;
        for (int l = 0; l < 32; ++l) {
          y[j + l] = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mm1;
        }
        for (int l = 0; l < 32; ++l) {
          y[j + 32 + l] = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - mm2;
        }
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
      }
    }
    return true;
  }
  if (type == 10) { // Q2_K (84 B / 256)
    size_t nblk = cols / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 84;
      const uint8_t* sc = blk;
      const uint8_t* q = blk + 16;
      uint16_t d_u = 0, dm_u = 0;
      std::memcpy(&d_u, blk + 80, 2);
      std::memcpy(&dm_u, blk + 82, 2);
      float d = dt_fp16_to_f32(d_u);
      float dm = dt_fp16_to_f32(dm_u);
      float* y = out + b * 256;
      int is = 0;
      for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
          uint8_t s0 = sc[is++];
          float dl = d * (float)(s0 & 0xF), ml = dm * (float)(s0 >> 4);
          for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
          uint8_t s1 = sc[is++];
          dl = d * (float)(s1 & 0xF); ml = dm * (float)(s1 >> 4);
          for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
          shift += 2;
        }
        q += 32;
      }
    }
    return true;
  }
  if (type == 16) { // IQ2_XXS (66 B / 256)
    size_t nblk = cols / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 66;
      uint16_t d_u = 0; std::memcpy(&d_u, blk, 2);
      float d = dt_fp16_to_f32(d_u);
      const uint8_t* qs = blk + 2;
      float* y = out + b * 256;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t q_idx = 0, aux = 0;
        std::memcpy(&q_idx, qs + ib32 * 8, 4);
        std::memcpy(&aux, qs + ib32 * 8 + 4, 4);
        float db = d * 0.125f * (float)(2 * (int)(aux >> 28) + 1);
        for (int l = 0; l < 4; ++l) {
          uint32_t gi = (q_idx >> (8 * l)) & 0xFFu;
          uint32_t s7 = (aux >> (7 * l)) & 0x7Fu;
          uint32_t p = s7 ^ (s7 >> 4); p ^= (p >> 2); p ^= (p >> 1);
          uint32_t s8 = s7 | ((p & 1u) << 7);
          for (int k = 0; k < 2; ++k) {
            uint32_t gw = kIq2xxsGridU32[gi * 2 + k];
            for (int c = 0; c < 4; ++c) {
              int8_t v = (int8_t)((gw >> (8 * c)) & 0xFFu);
              if ((s8 >> (k * 4 + c)) & 1u) v = (int8_t)-v;
              *y++ = db * (float)v;
            }
          }
        }
      }
    }
    return true;
  }
  if (type == 17) { // IQ2_XS (74 B / 256)
    size_t nblk = cols / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 74;
      uint16_t d_u = 0; std::memcpy(&d_u, blk, 2);
      float d = dt_fp16_to_f32(d_u);
      const uint8_t* sc = blk + 66;
      float* y = out + b * 256;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        float db0 = d * 0.125f * (float)(2 * (int)(sc[ib32] & 0xF) + 1);
        float db1 = d * 0.125f * (float)(2 * (int)(sc[ib32] >> 4) + 1);
        for (int l = 0; l < 4; ++l) {
          uint16_t q = 0;
          std::memcpy(&q, blk + 2 + (ib32 * 4 + l) * 2, 2);
          uint32_t gi = q & 511u;
          uint32_t s7 = q >> 9;
          uint32_t p = s7 ^ (s7 >> 4); p ^= (p >> 2); p ^= (p >> 1);
          uint32_t s8 = s7 | ((p & 1u) << 7);
          float db = (l < 2) ? db0 : db1;
          for (int k = 0; k < 2; ++k) {
            uint32_t gw = kIq2xsGridU32[gi * 2 + k];
            for (int c = 0; c < 4; ++c) {
              int8_t v = (int8_t)((gw >> (8 * c)) & 0xFFu);
              if ((s8 >> (k * 4 + c)) & 1u) v = (int8_t)-v;
              *y++ = db * (float)v;
            }
          }
        }
      }
    }
    return true;
  }
  if (type == 14) { // Q6_K (210 B / 256)
    size_t nblk = cols / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 210;
      const uint8_t* ql = blk;
      const uint8_t* qh = blk + 128;
      const int8_t* sc = (const int8_t*)(blk + 192);
      uint16_t dh = 0; std::memcpy(&dh, blk + 208, 2);
      float d = dt_fp16_to_f32(dh);
      float* y = out + b * 256;
      for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
          int is = l / 16;
          int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
          int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
          int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
          int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
          y[l + 0] = d * sc[is + 0] * q1;
          y[l + 32] = d * sc[is + 2] * q2;
          y[l + 64] = d * sc[is + 4] * q3;
          y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
      }
    }
    return true;
  }
  if (type == 23) { // IQ4_XS (136 B / 256)
    size_t nblk = cols / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 136;
      uint16_t dh = 0, sh = 0;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&sh, blk + 2, 2);
      float d = dt_fp16_to_f32(dh);
      const uint8_t* sl = blk + 4;
      const uint8_t* qs = blk + 8;
      float* y = out + b * 256;
      for (int ib = 0; ib < 8; ++ib) {
        int ls = (int)((sl[ib / 2] >> (4 * (ib & 1))) & 0xF) | (int)(((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const uint8_t* qb = qs + ib * 16;
        for (int j = 0; j < 16; ++j) {
          uint8_t q = qb[j];
          y[ib * 32 + j] = dl * (float)kValuesIq4nlI8[q & 0xF];
          y[ib * 32 + j + 16] = dl * (float)kValuesIq4nlI8[q >> 4];
        }
      }
    }
    return true;
  }
  if (type == 21) { // IQ3_S (110 B / 256)
    size_t nblk = cols / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 110;
      uint16_t dh = 0; std::memcpy(&dh, blk, 2);
      float d = dt_fp16_to_f32(dh);
      const uint8_t* qs = blk + 2;
      const uint8_t* qh = blk + 66;
      const uint8_t* sg = blk + 74;
      const uint8_t* sc = blk + 106;
      float* y = out + b * 256;
      for (int grp = 0; grp < 8; ++grp) {
        int sc_nib = (sc[grp / 2] >> (4 * (grp & 1))) & 0xF;
        float scale = d * (float)(1 + 2 * sc_nib);
        uint8_t qhb = qh[grp];
        for (int half = 0; half < 2; ++half) {
          int word = grp * 2 + half;
          for (int k = 0; k < 4; ++k) {
            uint32_t lo = qs[word * 4 + k];
            uint32_t hi = (uint32_t)((qhb >> (half * 4 + k)) & 1u) << 8;
            uint32_t gw = kIq3sGridU32[lo | hi];
            uint8_t sgn = (uint8_t)((sg[word * 2 + (k / 2)] >> ((k & 1) * 4)) & 0xFu);
            float* dst = y + grp * 32 + half * 16 + k * 4;
            for (int m = 0; m < 4; ++m) {
              float mag = (float)(int8_t)((gw >> (8 * m)) & 0xFFu);
              dst[m] = ((sgn >> m) & 1u) ? (-scale * mag) : (scale * mag);
            }
          }
        }
      }
    }
    return true;
  }
  if (type == 18) { // IQ3_XXS (98 B / 256)
    size_t nblk = cols / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 98;
      uint16_t dh = 0; std::memcpy(&dh, blk, 2);
      float d = dt_fp16_to_f32(dh) * 0.25f;
      const uint8_t* qs = blk + 2;
      const uint8_t* ss = blk + 66;
      float* y = out + b * 256;
      for (int grp = 0; grp < 8; ++grp) {
        uint32_t aux = 0;
        std::memcpy(&aux, ss + grp * 4, 4);
        float scale = d * (float)(1 + 2 * (int)(aux >> 28));
        for (int l = 0; l < 4; ++l) {
          uint8_t sg8 = dt_parity_sign8(aux >> (7 * l));
          uint32_t gw0 = kIq3xxsGridU32[qs[grp * 8 + l * 2 + 0]];
          uint32_t gw1 = kIq3xxsGridU32[qs[grp * 8 + l * 2 + 1]];
          float* dst = y + grp * 32 + l * 8;
          for (int m = 0; m < 4; ++m) {
            float mag0 = (float)(int8_t)((gw0 >> (8 * m)) & 0xFFu);
            float mag1 = (float)(int8_t)((gw1 >> (8 * m)) & 0xFFu);
            dst[m + 0] = ((sg8 >> (m + 0)) & 1u) ? (-scale * mag0) : (scale * mag0);
            dst[m + 4] = ((sg8 >> (m + 4)) & 1u) ? (-scale * mag1) : (scale * mag1);
          }
        }
      }
    }
    return true;
  }
  if (type == 22) { // IQ2_S (82 B / 256)
    size_t nblk = cols / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = src + b * 82;
      uint16_t dh = 0; std::memcpy(&dh, blk, 2);
      float d = dt_fp16_to_f32(dh) * 0.125f;
      const uint8_t* qs = blk + 2;
      const uint8_t* sg = blk + 34;
      const uint8_t* qh = blk + 66;
      const uint8_t* sc = blk + 74;
      float* y = out + b * 256;
      for (int grp = 0; grp < 8; ++grp) {
        uint8_t qhb = qh[grp];
        for (int half = 0; half < 2; ++half) {
          int sc_nib = (sc[grp] >> (4 * half)) & 0xF;
          float scale = d * (float)(1 + 2 * sc_nib);
          for (int mm = 0; mm < 2; ++mm) {
            int l = half * 2 + mm;
            int sub = grp * 4 + l;
            uint32_t hi = (uint32_t)((qhb >> (2 * l)) & 3u) << 8;
            uint32_t gi = (uint32_t)qs[sub] | hi;
            uint32_t gw0 = kIq2sGridU32[gi * 2 + 0];
            uint32_t gw1 = kIq2sGridU32[gi * 2 + 1];
            uint8_t sgn = sg[sub];
            float* dst = y + grp * 32 + l * 8;
            for (int m = 0; m < 4; ++m) {
              float mag0 = (float)(int8_t)((gw0 >> (8 * m)) & 0xFFu);
              float mag1 = (float)(int8_t)((gw1 >> (8 * m)) & 0xFFu);
              dst[m + 0] = ((sgn >> (m + 0)) & 1u) ? (-scale * mag0) : (scale * mag0);
              dst[m + 4] = ((sgn >> (m + 4)) & 1u) ? (-scale * mag1) : (scale * mag1);
            }
          }
        }
      }
    }
    return true;
  }
  return false;
}

inline uint64_t pf_ws_margin_bytes(bool chunk_requested) {
  uint64_t mib = chunk_requested ? 128ULL : 192ULL;
  if (const char* em = std::getenv("STRATA_HRX_PF_WS_MARGIN_MIB")) {
    int m = std::atoi(em);
    if (m >= 64 && m <= 2048) mib = (uint64_t)m;
  }
  return mib * 1024ULL * 1024ULL;
}

inline int resolve_prefill_chunk(hrx_hal_runtime_t* rt, int requested, int default_chunk, bool is_offloaded,
                                 uint64_t per_tok_ws_bytes = 0) {
  if (requested == 1) return 1; // Explicit T=1 sequential fallback for A/B parity
  int c = (requested > 0) ? requested : default_chunk;
  if (c < 1) c = 1;
  if (c > 1 && c < 16) c = 16; // WMMA 16x16 & DP4A batch prefill minimum
  if (c > 2048) c = 2048;
  if (is_offloaded && requested <= 0 && c > 64) c = 64;
  if (rt) {
    uint64_t tot = 0, avail = 0;
    char err[256] = {};
    if (hrx_hal_query_vram_info(rt, &tot, &avail, err, sizeof(err)) == 0 && avail > 0) {
      bool use_ws_calc = (per_tok_ws_bytes > 0);
      if (const char* ew = std::getenv("STRATA_HRX_PF_CHUNK_AUTO_WS")) {
        if (std::string(ew) == "0") use_ws_calc = false;
      }
      if (use_ws_calc) {
        // Actual workspace sizing with configurable safety margin (default 192 MiB; 128 MiB when user sets --prefill-chunk).
        const uint64_t margin = pf_ws_margin_bytes(requested > 0);
        const uint64_t usable = (avail > margin) ? (avail - margin) : 0ULL;
        if (requested > 0) {
          // Respect explicit --prefill-chunk unless workspace exceeds live headroom.
          if ((uint64_t)c * per_tok_ws_bytes > usable) {
            int fit = 16;
            for (int cand : {2048, 1024, 512, 256, 128, 64, 32, 16}) {
              if (cand <= c && (uint64_t)cand * per_tok_ws_bytes <= usable) { fit = cand; break; }
            }
            c = std::min(c, fit);
          }
        } else {
          int fit = 16;
          for (int cand : {2048, 1024, 512, 256, 128, 64, 32, 16}) {
            if (cand <= c && (uint64_t)cand * per_tok_ws_bytes <= usable) { fit = cand; break; }
          }
          c = fit;
        }
        return c;
      }
      constexpr uint64_t k384MiB = 384ULL * 1024ULL * 1024ULL;
      constexpr uint64_t k512MiB = 512ULL * 1024ULL * 1024ULL;
      constexpr uint64_t k768MiB = 768ULL * 1024ULL * 1024ULL;
      constexpr uint64_t k1152MiB = 1152ULL * 1024ULL * 1024ULL;
      constexpr uint64_t k1408MiB = 1408ULL * 1024ULL * 1024ULL;
      constexpr uint64_t k1536MiB = 1536ULL * 1024ULL * 1024ULL;
      if (requested > 0) {
        // Respect explicit user --prefill-chunk unless free VRAM is critically low (<384 MiB)
        // or chunk=2048 lacks headroom (<1536 MiB; Qwen4 M=2048 workspace is ~1,143 MiB).
        if (avail < k384MiB && c > 64) c = 64;
        else if (avail < k1536MiB && c > 1024) c = 1024;
      } else {
        // Qwen4 WMMA+MTP workspace: M=512 ~286 MiB, M=1024 ~571 MiB. Keep comfortable headroom.
        if (avail < k512MiB && c > 64) c = 64;
        else if (avail < k768MiB && c > 128) c = 128;
        else if (avail < k1152MiB && c > 256) c = 256;
        else if (avail < k1408MiB && c > 512) c = 512;
      }
    }
  }
  return c;
}

// ============================================================================
// SentencePiece Unigram/Score-merge Tokenizer (for tokenizer.ggml.model == "llama")
// ============================================================================
struct SentencePieceTokenizer {
  std::vector<std::string> vocab;
  std::vector<float> scores;
  std::vector<int32_t> token_types;
  std::unordered_map<std::string, int32_t> token_to_id;
  std::vector<std::pair<std::string, int32_t>> special_tokens;
  std::string special_first_bytes;
  int32_t bos_id = 1;
  int32_t eos_id = 2;
  int32_t byte_ids[256];
  bool add_bos = true;
  bool add_space_prefix = false;
  bool initialized = false;

  SentencePieceTokenizer() {
    for (int i = 0; i < 256; ++i) byte_ids[i] = -1;
  }

  void build(const std::vector<std::string>& v,
             const std::vector<int32_t>& tt,
             const std::vector<float>& sc,
             int32_t bos,
             int32_t eos,
             bool opt_add_bos,
             bool opt_add_space_prefix) {
    vocab = v;
    token_types = tt;
    scores = sc;
    bos_id = bos;
    eos_id = eos;
    add_bos = opt_add_bos;
    add_space_prefix = opt_add_space_prefix;
    token_to_id.clear();
    token_to_id.reserve(vocab.size());
    special_tokens.clear();
    special_first_bytes.clear();
    for (int i = 0; i < 256; ++i) byte_ids[i] = -1;

    for (size_t i = 0; i < vocab.size(); ++i) {
      const std::string& tok = vocab[i];
      token_to_id[tok] = (int32_t)i;
      // Map <0xXX> byte tokens (token_type == 6 or exact 6-char hex pattern)
      if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
        auto hex_val = [](char c) -> int {
          if (c >= '0' && c <= '9') return c - '0';
          if (c >= 'A' && c <= 'F') return c - 'A' + 10;
          if (c >= 'a' && c <= 'f') return c - 'a' + 10;
          return -1;
        };
        int hi = hex_val(tok[3]);
        int lo = hex_val(tok[4]);
        if (hi >= 0 && lo >= 0) byte_ids[(hi << 4) | lo] = (int32_t)i;
      }
      bool is_spec = (i < token_types.size() && (token_types[i] == 3 || token_types[i] == 4));
      if (!is_spec &&
          (tok == "<start_of_turn>" || tok == "<end_of_turn>" ||
           tok == "<bos>" || tok == "<eos>" ||
           tok == "<|eot_id|>" || tok == "<|start_header_id|>" ||
           tok == "<|end_header_id|>" || tok == "<|im_start|>" || tok == "<|im_end|>")) {
        is_spec = true;
      }
      if (is_spec && !tok.empty()) special_tokens.emplace_back(tok, (int32_t)i);
    }
    std::sort(special_tokens.begin(), special_tokens.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    for (const auto& sp : special_tokens) {
      if (!sp.first.empty() && special_first_bytes.find(sp.first[0]) == std::string::npos) {
        special_first_bytes.push_back(sp.first[0]);
      }
    }
    initialized = true;
  }

  float score_of(int32_t id) const {
    if (id >= 0 && (size_t)id < scores.size()) return scores[(size_t)id];
    return -1e30f;
  }

  static size_t utf8_len(const std::string& s, size_t i) {
    unsigned char c = (unsigned char)s[i];
    if (c < 0x80u) return 1;
    if ((c & 0xE0u) == 0xC0u && i + 1 < s.size()) return 2;
    if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) return 3;
    if ((c & 0xF8u) == 0xF0u && i + 3 < s.size()) return 4;
    return 1;
  }

  void encode_segment(const std::string& raw, bool prepend_space, std::vector<int32_t>& out) const {
    if (raw.empty()) return;
    // Escape spaces as U+2581 ('▁' = \xE2\x96\x81)
    static constexpr const char* kSp = "\xE2\x96\x81";
    std::string text;
    text.reserve(raw.size() + 16);
    if (prepend_space && raw[0] != ' ') text.append(kSp);
    for (char c : raw) {
      if (c == ' ') text.append(kSp);
      else text.push_back(c);
    }

    // Split into UTF-8 codepoint symbols linked list
    struct Sym {
      std::string s;
      int prev;
      int next;
      bool alive;
    };
    std::vector<Sym> syms;
    syms.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
      size_t len = utf8_len(text, i);
      int idx = (int)syms.size();
      syms.push_back({text.substr(i, len), idx - 1, -1, true});
      if (idx > 0) syms[(size_t)(idx - 1)].next = idx;
      i += len;
    }
    if (syms.empty()) return;

    struct Cand {
      float score;
      int left;
      int right;
      size_t len;
      bool operator<(const Cand& o) const {
        if (score != o.score) return score < o.score;
        return left > o.left;
      }
    };
    std::priority_queue<Cand> pq;
    auto try_push = [&](int l, int r) {
      if (l < 0 || r < 0 || !syms[(size_t)l].alive || !syms[(size_t)r].alive) return;
      std::string merged;
      merged.reserve(syms[(size_t)l].s.size() + syms[(size_t)r].s.size());
      merged.append(syms[(size_t)l].s);
      merged.append(syms[(size_t)r].s);
      auto it = token_to_id.find(merged);
      if (it != token_to_id.end()) {
        pq.push({score_of(it->second), l, r, merged.size()});
      }
    };

    for (int k = 0; k + 1 < (int)syms.size(); ++k) try_push(k, k + 1);
    while (!pq.empty()) {
      Cand c = pq.top();
      pq.pop();
      Sym& L = syms[(size_t)c.left];
      Sym& R = syms[(size_t)c.right];
      if (!L.alive || !R.alive || L.next != c.right) continue;
      if (L.s.size() + R.s.size() != c.len) continue;
      L.s.append(R.s);
      R.alive = false;
      L.next = R.next;
      if (L.next >= 0) syms[(size_t)L.next].prev = c.left;
      if (L.prev >= 0) try_push(L.prev, c.left);
      if (L.next >= 0) try_push(c.left, L.next);
    }

    int cur = 0;
    while (cur >= 0) {
      const std::string& tok = syms[(size_t)cur].s;
      auto it = token_to_id.find(tok);
      if (it != token_to_id.end()) {
        out.push_back(it->second);
      } else {
        for (unsigned char b : tok) {
          if (byte_ids[b] >= 0) out.push_back(byte_ids[b]);
        }
      }
      cur = syms[(size_t)cur].next;
    }
  }

  std::vector<int32_t> encode(const std::string& text, bool allow_bos = true) const {
    std::vector<int32_t> out;
    bool encoded_any_text = false;
    size_t pos = 0;
    while (pos < text.size()) {
      size_t best_at = std::string::npos;
      size_t best_len = 0;
      int32_t best_id = -1;
      if (!special_first_bytes.empty()) {
        size_t cand = text.find_first_of(special_first_bytes, pos);
        while (cand != std::string::npos) {
          for (const auto& sp : special_tokens) {
            if (sp.first[0] == text[cand] &&
                cand + sp.first.size() <= text.size() &&
                text.compare(cand, sp.first.size(), sp.first) == 0) {
              best_at = cand;
              best_len = sp.first.size();
              best_id = sp.second;
              break;
            }
          }
          if (best_at != std::string::npos) break;
          cand = text.find_first_of(special_first_bytes, cand + 1);
        }
      }
      if (best_at == std::string::npos) {
        encode_segment(text.substr(pos), !encoded_any_text && add_space_prefix, out);
        encoded_any_text = true;
        break;
      }
      if (best_at > pos) {
        encode_segment(text.substr(pos, best_at - pos), !encoded_any_text && add_space_prefix, out);
        encoded_any_text = true;
      }
      out.push_back(best_id);
      pos = best_at + best_len;
    }
    if (allow_bos && add_bos && bos_id >= 0) {
      if (out.empty() || out[0] != bos_id) {
        out.insert(out.begin(), bos_id);
      }
    }
    return out;
  }

  static std::string decode_token(const std::string& raw) {
    // Byte token <0xXX>
    if (raw.size() == 6 && raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>') {
      auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
      };
      int hi = hex_val(raw[3]);
      int lo = hex_val(raw[4]);
      if (hi >= 0 && lo >= 0) return std::string(1, (char)((hi << 4) | lo));
    }
    // Replace U+2581 ('▁' = \xE2\x96\x81) with ASCII space ' '
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
      if (i + 3 <= raw.size() &&
          (unsigned char)raw[i] == 0xE2u &&
          (unsigned char)raw[i + 1] == 0x96u &&
          (unsigned char)raw[i + 2] == 0x81u) {
        out.push_back(' ');
        i += 3;
      } else {
        out.push_back(raw[i++]);
      }
    }
    return out;
  }
};

// ============================================================================
// Dense Transformer Configuration & Engine
// ============================================================================
struct DenseTensorDesc {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t type = 0;
  uint64_t offset = 0;
  uint64_t nbytes = 0;
};

struct DenseConfig {
  std::string arch;
  uint32_t n_layer = 0;
  uint32_t n_embd = 0;
  uint32_t n_ff = 0;
  std::vector<uint32_t> n_ff_per_layer;
  uint32_t n_head = 0;
  uint32_t n_head_kv = 0;
  std::vector<uint32_t> n_head_kv_per_layer;
  uint32_t head_dim = 0;
  uint32_t head_dim_swa = 0;
  uint32_t shared_kv_layers = 0;
  float rope_freq_base_swa = 0.0f;
  uint32_t rope_dim_count = 0;
  uint32_t rope_dim_count_swa = 0;
  uint32_t ple_dim = 0;
  uint32_t q_dim = 0;
  uint32_t kv_dim = 0;
  uint32_t vocab_size = 0;
  int max_seq = 4096;
  float rms_eps = 1e-5f;
  float post_norm_eps = 0.0f; // 0 = use rms_eps (muse-glimmer sets 1e-8)
  float logit_scale = 1.0f;
  float embedding_scale = 0.0f;  // 0 = arch default (gemma: sqrt(n_embd), others: 1.0); granite sets explicit >0
  float residual_scale = 1.0f;   // granite scales residual additions: x += residual_scale * delta
  float attention_scale = 0.0f;  // explicit direct attention scale (granite.attention.scale)
  float rope_freq_base = 10000.0f;
  std::string rope_scaling_type;
  float rope_scaling_factor = 1.0f;
  float rope_attn_factor = 0.0f;
  uint32_t model_ctx_len = 0;
  uint32_t rope_orig_ctx_len = 0;
  int swa_window = 0;
  std::vector<uint8_t> swa_pattern; // optional per-layer bool (1 = SWA, 0 = global)
  float attn_softcap = 0.0f;
  float final_softcap = 0.0f;
  float query_pre_attn_scalar = 0.0f;

  bool is_gemma4() const { return arch == "gemma4"; }
  bool is_gemma3() const { return arch == "gemma3"; }
  bool is_gemma2() const { return arch == "gemma2"; }
  bool is_gemma() const { return arch == "gemma" || arch == "gemma2" || arch == "gemma3" || arch == "gemma4"; }
  bool is_mistral3() const { return arch == "mistral3"; }
  bool is_granite() const { return arch == "granite"; }
  bool is_phi3() const { return arch == "phi3"; }
  bool is_olmo2() const { return arch == "olmo2"; }
  bool is_muse_glimmer() const { return arch == "muse-glimmer"; }
  bool is_geglu() const { return is_gemma(); }
  bool use_v_norm() const { return is_gemma4(); }
  uint32_t layer_head_dim(int l) const {
    if (is_gemma4() && head_dim_swa > 0 && !layer_is_global(l)) return head_dim_swa;
    return head_dim;
  }
  uint32_t layer_n_head_kv(int l) const {
    if (l >= 0 && (size_t)l < n_head_kv_per_layer.size() && n_head_kv_per_layer[(size_t)l] > 0) {
      return n_head_kv_per_layer[(size_t)l];
    }
    return n_head_kv;
  }
  uint32_t layer_n_ff(int l) const {
    if (l >= 0 && (size_t)l < n_ff_per_layer.size() && n_ff_per_layer[(size_t)l] > 0) {
      return n_ff_per_layer[(size_t)l];
    }
    return n_ff;
  }
  uint32_t layer_q_dim(int l) const { return n_head * layer_head_dim(l); }
  uint32_t layer_kv_dim(int l) const { return layer_n_head_kv(l) * layer_head_dim(l); }
  uint32_t max_head_dim() const { return std::max(head_dim, head_dim_swa); }
  uint32_t max_q_dim() const { return n_head * max_head_dim(); }
  uint32_t max_kv_dim() const {
    uint32_t m = kv_dim;
    for (uint32_t l = 0; l < n_layer; ++l) m = std::max(m, layer_kv_dim((int)l));
    return m > 0 ? m : (n_head_kv * max_head_dim());
  }
  int layer_kv_donor(int l) const {
    if (shared_kv_layers == 0 || shared_kv_layers >= n_layer) return -1;
    int first_shared = (int)(n_layer - shared_kv_layers);
    if (l < first_shared) return -1;
    bool want_global = layer_is_global(l);
    for (int d = first_shared - 1; d >= 0; --d) {
      if (layer_is_global(d) == want_global) return d;
    }
    return -1;
  }
  // v0.3.0 Phase 4a: Generic MoE configuration (Qwen3-MoE & Tier 2 MoE Core)
  uint32_t n_expert = 0;
  uint32_t n_expert_used = 0;
  uint32_t n_ff_exp = 0;
  bool norm_top_k_prob = true;
  bool is_qwen3moe() const { return arch == "qwen3moe"; }
  bool is_gpt_oss() const { return arch == "gpt-oss"; }
  bool is_moe() const { return n_expert > 0 && n_expert_used > 0; }
  bool softmax_after_topk() const { return is_gpt_oss(); }
  bool use_swiglu_oai() const { return is_gpt_oss(); }
  uint32_t eff_moe_ff() const { return n_ff_exp > 0 ? n_ff_exp : n_ff; }
  static float swiglu_oai_ref(float g, float u) {
    float gc = (g > 7.0f) ? 7.0f : g;
    float uc = (u > 7.0f) ? 7.0f : ((u < -7.0f) ? -7.0f : u);
    float sig = 1.0f / (1.0f + std::exp(-1.702f * gc));
    return gc * sig * (uc + 1.0f);
  }
  static void compute_moe_router_topk_bias_ref(const float* x, const float* w_router,
                                               const float* b_router,
                                               uint32_t dim, uint32_t n_exp, uint32_t k_used,
                                               bool norm_topk, bool sm_after_topk,
                                               std::vector<int32_t>& out_ids,
                                               std::vector<float>& out_wts) {
    out_ids.assign(k_used, 0);
    out_wts.assign(k_used, 0.0f);
    if (n_exp == 0 || k_used == 0 || dim == 0) return;
    std::vector<float> logits(n_exp, 0.0f);
    float mx = -1.0e30f;
    for (uint32_t e = 0; e < n_exp; ++e) {
      float s = b_router ? b_router[e] : 0.0f;
      const float* row = w_router + (size_t)e * (size_t)dim;
      for (uint32_t i = 0; i < dim; ++i) s += x[i] * row[i];
      logits[e] = s;
      if (s > mx) mx = s;
    }
    if (sm_after_topk) {
      float tmx = -1.0e30f;
      for (uint32_t k = 0; k < k_used; ++k) {
        int32_t bi = 0;
        float bv = -1.0e30f;
        for (uint32_t e = 0; e < n_exp; ++e) {
          if (logits[e] > bv) { bv = logits[e]; bi = (int32_t)e; }
        }
        out_ids[k] = bi;
        out_wts[k] = bv;
        if (bv > tmx) tmx = bv;
        logits[(size_t)bi] = -1.0e30f;
      }
      float esum = 0.0f;
      for (uint32_t k = 0; k < k_used; ++k) {
        out_wts[k] = std::exp(out_wts[k] - tmx);
        esum += out_wts[k];
      }
      float inv = esum > 0.0f ? (1.0f / esum) : 0.0f;
      for (uint32_t k = 0; k < k_used; ++k) out_wts[k] *= inv;
      return;
    }
    float esum = 0.0f;
    for (uint32_t e = 0; e < n_exp; ++e) {
      logits[e] = std::exp(logits[e] - mx);
      esum += logits[e];
    }
    float inv = esum > 0.0f ? (1.0f / esum) : 0.0f;
    for (uint32_t e = 0; e < n_exp; ++e) logits[e] *= inv;
    float wsum = 0.0f;
    for (uint32_t k = 0; k < k_used; ++k) {
      int32_t bi = 0;
      float bv = -1.0e30f;
      for (uint32_t e = 0; e < n_exp; ++e) {
        if (logits[e] > bv) { bv = logits[e]; bi = (int32_t)e; }
      }
      out_ids[k] = bi;
      out_wts[k] = bv;
      wsum += bv;
      logits[(size_t)bi] = -1.0e30f;
    }
    if (norm_topk && wsum > 0.0f) {
      float inv_w = 1.0f / wsum;
      for (uint32_t k = 0; k < k_used; ++k) out_wts[k] *= inv_w;
    }
  }
  static void compute_moe_router_topk_ref(const float* x, const float* w_router,
                                          uint32_t dim, uint32_t n_exp, uint32_t k_used,
                                          bool norm_topk,
                                          std::vector<int32_t>& out_ids,
                                          std::vector<float>& out_wts) {
    out_ids.assign(k_used, 0);
    out_wts.assign(k_used, 0.0f);
    if (n_exp == 0 || k_used == 0 || dim == 0) return;
    std::vector<float> logits(n_exp, 0.0f);
    float mx = -1.0e30f;
    for (uint32_t e = 0; e < n_exp; ++e) {
      float s = 0.0f;
      const float* row = w_router + (size_t)e * (size_t)dim;
      for (uint32_t i = 0; i < dim; ++i) s += x[i] * row[i];
      logits[e] = s;
      if (s > mx) mx = s;
    }
    float esum = 0.0f;
    for (uint32_t e = 0; e < n_exp; ++e) {
      logits[e] = std::exp(logits[e] - mx);
      esum += logits[e];
    }
    float inv = esum > 0.0f ? (1.0f / esum) : 0.0f;
    for (uint32_t e = 0; e < n_exp; ++e) logits[e] *= inv;
    float wsum = 0.0f;
    for (uint32_t k = 0; k < k_used; ++k) {
      int32_t bi = 0;
      float bv = -1.0e30f;
      for (uint32_t e = 0; e < n_exp; ++e) {
        if (logits[e] > bv) { bv = logits[e]; bi = (int32_t)e; }
      }
      out_ids[k] = bi;
      out_wts[k] = bv;
      wsum += bv;
      logits[(size_t)bi] = -1.0e30f;
    }
    if (norm_topk && wsum > 0.0f) {
      float inv_w = 1.0f / wsum;
      for (uint32_t k = 0; k < k_used; ++k) out_wts[k] *= inv_w;
    }
  }

  bool use_unit_embed_norm() const { return is_muse_glimmer(); }
  float eff_post_norm_eps() const { return post_norm_eps > 0.0f ? post_norm_eps : rms_eps; }
  bool use_rope_neox() const { return is_gemma() || arch == "qwen2" || arch == "qwen2vl" || arch == "qwen3" || arch == "qwen3moe" || arch == "gpt-oss" || arch == "phi3"; }
  // Matches kernel rope_mode contract: 0 = Normal adjacent (2i,2i+1), 1 = NeoX half-split, 2 = NoPE
  int layer_rope_mode(int l) const {
    if (is_muse_glimmer()) return layer_is_global(l) ? 2 : 0;
    return use_rope_neox() ? 1 : 0;
  }
  float embed_scale() const {
    if (embedding_scale > 0.0f) return embedding_scale;
    return is_gemma() ? std::sqrt((float)n_embd) : 1.0f;
  }

  float effective_rope_scale() const {
    if (rope_scaling_factor <= 0.0f) return 1.0f;
    if (rope_scaling_type == "linear" || rope_scaling_type == "yarn" || rope_scaling_type == "longrope") {
      return rope_scaling_factor;
    }
    if (rope_scaling_type.empty() && is_gemma3() && rope_scaling_factor > 1.0f) return rope_scaling_factor;
    return 1.0f;
  }

  float attn_scale() const {
    if (attention_scale > 0.0f) return attention_scale;
    if (is_gemma4()) return 1.0f;
    if (query_pre_attn_scalar > 0.0f) return 1.0f / std::sqrt(query_pre_attn_scalar);
    if (is_gemma3() && n_embd == 5376) return 1.0f / std::sqrt(168.0f);
    return 1.0f / std::sqrt((float)(head_dim > 0 ? head_dim : 1));
  }

  uint32_t layer_rope_stride(int l) const {
    uint32_t hd = layer_head_dim(l);
    if (is_gemma4()) return hd / 2;
    if (rope_dim_count > 0 && rope_dim_count < hd) return rope_dim_count / 2;
    return hd / 2;
  }

  static void compute_rope_cos_sin(std::vector<float>& out, int max_seq_len, uint32_t head_dim_val,
                                   float base, float scale, const std::string& scaling_type = "",
                                   uint32_t orig_ctx_len = 0, const float* rope_factors = nullptr,
                                   uint32_t rot_dim = 0, uint32_t rope_factors_len = 0,
                                   float attn_factor = 0.0f, uint32_t model_ctx_len_val = 0,
                                   bool proportional_partial_rope = true) {
    uint32_t hd2 = head_dim_val / 2;
    const bool is_partial = (rot_dim > 0 && rot_dim < head_dim_val);
    uint32_t rot_pairs = is_partial ? (rot_dim / 2) : hd2;
    const double freq_denom = (is_partial && !proportional_partial_rope && rot_pairs > 0)
        ? (double)(rot_pairs * 2)
        : (double)head_dim_val;
    out.resize((size_t)max_seq_len * hd2 * 2);
    const bool is_yarn = (!rope_factors && scaling_type == "yarn" && scale > 1.0f);
    const bool is_longrope = (scaling_type == "longrope") || (rope_factors != nullptr);
    const double max_pair_idx = (double)(rot_pairs > 0 ? rot_pairs - 1 : 0);
    double yarn_low = 0.0;
    double yarn_high = max_pair_idx;
    double mscale = 1.0;
    if (attn_factor > 0.0f) {
      mscale = (double)attn_factor;
    } else if (is_yarn) {
      constexpr double kTwoPi = 6.28318530717958647692;
      double n_ctx_orig = (orig_ctx_len > 0) ? (double)orig_ctx_len : (double)max_seq_len;
      if (base > 1.0f && n_ctx_orig > 0.0) {
        double log_base = std::log((double)base);
        auto corr_dim = [&](double n_rot) -> double {
          return freq_denom * std::log(n_ctx_orig / (n_rot * kTwoPi)) / (2.0 * log_base);
        };
        yarn_low = std::clamp(std::floor(corr_dim(32.0)), 0.0, max_pair_idx);
        yarn_high = std::clamp(std::ceil(corr_dim(1.0)), yarn_low, max_pair_idx);
      }
      mscale = 0.1 * std::log((double)scale) + 1.0;
    } else if (is_longrope && orig_ctx_len > 1) {
      double lr_scale = 1.0;
      if (scale > 1.0f) {
        lr_scale = (double)scale;
      } else if (model_ctx_len_val > orig_ctx_len) {
        lr_scale = (double)model_ctx_len_val / (double)orig_ctx_len;
      } else if (max_seq_len > (int)orig_ctx_len) {
        lr_scale = (double)max_seq_len / (double)orig_ctx_len;
      }
      if (lr_scale > 1.0) {
        mscale = std::sqrt(1.0 + std::log(lr_scale) / std::log((double)orig_ctx_len));
      }
    }
    const uint32_t fac_limit = (rope_factors != nullptr)
        ? (rope_factors_len > 0 ? rope_factors_len : rot_pairs)
        : 0u;
    for (int pos = 0; pos < max_seq_len; ++pos) {
      for (uint32_t i = 0; i < hd2; ++i) {
        if (i >= rot_pairs) {
          out[((size_t)pos * hd2 + i) * 2 + 0] = 1.0f;
          out[((size_t)pos * hd2 + i) * 2 + 1] = 0.0f;
          continue;
        }
        double freq = std::pow((double)base, -2.0 * (double)i / freq_denom);
        double ang = 0.0;
        if (rope_factors != nullptr && i < fac_limit) {
          double fac = (rope_factors[i] > 0.0f) ? (double)rope_factors[i] : 1.0;
          ang = (double)pos * (freq / fac);
        } else if (is_yarn) {
          double denom = std::max(0.001, yarn_high - yarn_low);
          double y = ((double)i - yarn_low) / denom;
          double ramp = y < 0.0 ? 0.0 : (y > 1.0 ? 1.0 : y);
          double extrap_mix = 1.0 - ramp;
          double eff_freq = freq * ((1.0 - extrap_mix) / (double)scale + extrap_mix);
          ang = (double)pos * eff_freq;
        } else {
          double p = (double)pos / (double)(scale > 0.0f ? scale : 1.0f);
          ang = p * freq;
        }
        out[((size_t)pos * hd2 + i) * 2 + 0] = (float)(std::cos(ang) * mscale);
        out[((size_t)pos * hd2 + i) * 2 + 1] = (float)(std::sin(ang) * mscale);
      }
    }
  }

  // Zero-copy virtual tensor split for Phi-3 / Phi-4 fused attn_qkv and ffn_up(gate+up) GGUF tensors.
  static void split_fused_qkv_and_ffn_tmeta(const DenseConfig& cfg,
                                            std::unordered_map<std::string, DenseTensorDesc>& tmeta) {
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      if (tmeta.find(pfx + "attn_q.weight") == tmeta.end()) {
        auto it = tmeta.find(pfx + "attn_qkv.weight");
        if (it != tmeta.end() && it->second.dims.size() >= 2 &&
            it->second.dims[0] == cfg.n_embd &&
            it->second.dims[1] == (uint64_t)cfg.q_dim + 2ULL * (uint64_t)cfg.kv_dim) {
          uint64_t rb = 0;
          if (dt_row_bytes(it->second.type, cfg.n_embd, rb)) {
            DenseTensorDesc orig = it->second;
            auto make_slice = [&](const std::string& nm, uint64_t row_off, uint64_t rows) {
              DenseTensorDesc d;
              d.name = nm;
              d.dims = {cfg.n_embd, rows};
              d.type = orig.type;
              d.offset = orig.offset + row_off * rb;
              d.nbytes = rows * rb;
              tmeta[nm] = std::move(d);
            };
            make_slice(pfx + "attn_q.weight", 0, cfg.q_dim);
            make_slice(pfx + "attn_k.weight", cfg.q_dim, cfg.kv_dim);
            make_slice(pfx + "attn_v.weight", (uint64_t)cfg.q_dim + cfg.kv_dim, cfg.kv_dim);
          }
        }
      }
      if (tmeta.find(pfx + "attn_q.bias") == tmeta.end()) {
        auto it = tmeta.find(pfx + "attn_qkv.bias");
        if (it != tmeta.end() && !it->second.dims.empty() &&
            it->second.dims[0] == (uint64_t)cfg.q_dim + 2ULL * (uint64_t)cfg.kv_dim &&
            it->second.type == 0) {
          DenseTensorDesc orig = it->second;
          auto make_bias = [&](const std::string& nm, uint64_t elem_off, uint64_t elems) {
            DenseTensorDesc d;
            d.name = nm;
            d.dims = {elems};
            d.type = orig.type;
            d.offset = orig.offset + elem_off * 4ULL;
            d.nbytes = elems * 4ULL;
            tmeta[nm] = std::move(d);
          };
          make_bias(pfx + "attn_q.bias", 0, cfg.q_dim);
          make_bias(pfx + "attn_k.bias", cfg.q_dim, cfg.kv_dim);
          make_bias(pfx + "attn_v.bias", (uint64_t)cfg.q_dim + cfg.kv_dim, cfg.kv_dim);
        }
      }
      if (tmeta.find(pfx + "ffn_gate.weight") == tmeta.end()) {
        auto it = tmeta.find(pfx + "ffn_up.weight");
        if (it != tmeta.end() && it->second.dims.size() >= 2 &&
            it->second.dims[0] == cfg.n_embd &&
            it->second.dims[1] == 2ULL * (uint64_t)cfg.n_ff) {
          uint64_t rb = 0;
          if (dt_row_bytes(it->second.type, cfg.n_embd, rb)) {
            DenseTensorDesc orig = it->second;
            DenseTensorDesc dg;
            dg.name = pfx + "ffn_gate.weight";
            dg.dims = {cfg.n_embd, cfg.n_ff};
            dg.type = orig.type;
            dg.offset = orig.offset;
            dg.nbytes = (uint64_t)cfg.n_ff * rb;
            DenseTensorDesc du;
            du.name = pfx + "ffn_up.weight";
            du.dims = {cfg.n_embd, cfg.n_ff};
            du.type = orig.type;
            du.offset = orig.offset + (uint64_t)cfg.n_ff * rb;
            du.nbytes = (uint64_t)cfg.n_ff * rb;
            tmeta[dg.name] = std::move(dg);
            tmeta[du.name] = std::move(du);
          }
        }
      }
    }
  }

  bool layer_is_global(int l) const {
    if (l >= 0 && (size_t)l < swa_pattern.size()) return swa_pattern[(size_t)l] == 0;
    if (is_muse_glimmer()) return (l % 4) == 3;
    if (is_gemma4()) return ((l + 1) % 6) == 0 || (n_layer > 0 && l == (int)n_layer - 1);
    if (is_gemma3()) return ((l + 1) % 6) == 0;
    if (is_gemma2()) return (l % 2) == 1;
    if (is_gpt_oss() && swa_window > 0) return (l % 2) == 1;
    return true;
  }

  // Exact FP32 reference for Gemma 4 PLE input preparation:
  // out[i] = (tok_ple[i] + RMSNorm(proj[i] / sqrt(n_embd), eps) * norm_w[i]) / sqrt(2)
  static void compute_ple_prep_ref(const float* proj, const float* tok_ple, const float* norm_w,
                                   uint32_t ple_dim_val, uint32_t n_embd_val, float eps, float* out) {
    double inv_embd = 1.0 / std::sqrt((double)(n_embd_val > 0 ? n_embd_val : 1));
    double inv_s2 = 1.0 / std::sqrt(2.0);
    double ss = 0.0;
    for (uint32_t i = 0; i < ple_dim_val; ++i) {
      double v = (double)proj[i] * inv_embd;
      ss += v * v;
    }
    double inv_rms = 1.0 / std::sqrt(ss / (double)(ple_dim_val > 0 ? ple_dim_val : 1) + (double)eps);
    for (uint32_t i = 0; i < ple_dim_val; ++i) {
      double pn = ((double)proj[i] * inv_embd) * inv_rms * (double)norm_w[i];
      out[i] = (float)(((double)tok_ple[i] + pn) * inv_s2);
    }
  }

  int layer_swa_window(int l) const {
    if (swa_window <= 0) return 0;
    if (is_gemma4() || is_gemma3() || is_gemma2() || is_muse_glimmer() || is_gpt_oss() || !swa_pattern.empty()) {
      return layer_is_global(l) ? 0 : swa_window;
    }
    return swa_window;
  }
};

struct DenseTransformerEngine {
  hrx_hal_runtime_t* rt = nullptr;
  std::string kernel_dir;
  DenseConfig cfg;
  FILE* model_fp = nullptr;
  uint64_t model_file_size = 0;
  uint64_t data_offset = 0;
  std::unordered_map<std::string, DenseTensorDesc> tmeta;
  std::unordered_map<std::string, hrx_hal_kernel_t*> kernels;
  std::unordered_map<hrx_hal_kernel_t*, std::string> kernel_sym;
  std::vector<hrx_hal_buffer_t*> owned_buffers;

  // Offload policy: "auto" | "gtt" | "staging" | "none"
  std::string offload_policy = "auto";
  KvType kv_type = KV_F32; // runtime kernel wiring updates default to KV_F16 when kernels land
  KvOffloadMode kv_offload_mode = KV_OFFLOAD_AUTO;
  bool kv_allow_swa_ring = true;
  bool kv_use_free_vram = false;  // place the KV cache by the VRAM that is really free (automatic budget, no drafter / vision model)
  int kv_reserve_chunk = 256;     // prefill chunk whose workspace that placement leaves room for
  int kv_written = 0;             // rows written since the last reset, not reduced by cutting the cache back
  int kv_chunk_hint = 512;
  uint64_t kv_vram_bytes = 0;
  uint64_t kv_gtt_bytes = 0;
  int kv_layers_vram = 0;
  int kv_layers_gtt = 0;
  int kv_swa_ring_cap = 0;
  std::vector<int> layer_kv_cap;
  std::vector<int> layer_kv_loc; // 0 = VRAM, 1 = GTT
  int prefill_chunk = 128;
  bool use_pf_wmma = false;
  bool profile_pf = false;
  bool profile_pf_ops = false;
  bool pf_ops_profiled = false;
  uint64_t vram_budget_bytes = 0;
  uint64_t total_vram_bytes = 0;
  uint64_t resident_vram_bytes = 0;
  uint64_t offloaded_gtt_bytes = 0;
  uint64_t offloaded_staging_bytes = 0;
  int n_layers_vram = 0;
  int n_layers_gtt = 0;
  int n_layers_partial_gtt = 0;
  int n_layers_staging = 0;
  int n_tensors_vram = 0;
  int n_tensors_gtt = 0;
  double total_jit_ms = 0.0;
  double total_upload_ms = 0.0;
  int jit_count = 0;

  // Tied embedding support
  bool tied_output = false;
  std::string lm_head_name = "output.weight";

  // Weight storage per layer
  enum WeightLoc { LOC_VRAM = 0, LOC_GTT = 1, LOC_STAGING = 2 };
  struct LayerWeights {
    WeightLoc loc = LOC_VRAM;
    hrx_hal_buffer_t* attn_norm = nullptr;
    hrx_hal_buffer_t* post_attn_norm = nullptr;
    hrx_hal_buffer_t* ffn_norm = nullptr;
    hrx_hal_buffer_t* post_ffn_norm = nullptr;
    hrx_hal_buffer_t* q_norm = nullptr;
    hrx_hal_buffer_t* k_norm = nullptr;
    hrx_hal_buffer_t* layer_output_scale = nullptr;
    hrx_hal_buffer_t* ple_inp_gate = nullptr;
    hrx_hal_buffer_t* ple_proj = nullptr;
    hrx_hal_buffer_t* ple_post_norm = nullptr;
    bool qk_norm_whole = false;
    bool k_eq_v = false;
    int kv_donor = -1;
    bool is_moe = false;
    hrx_hal_buffer_t* w_router = nullptr;
    hrx_hal_buffer_t* b_router = nullptr;
    hrx_hal_buffer_t* bg_exps = nullptr;
    hrx_hal_buffer_t* bu_exps = nullptr;
    hrx_hal_buffer_t* bd_exps = nullptr;
    hrx_hal_buffer_t* bq = nullptr;
    hrx_hal_buffer_t* bk = nullptr;
    hrx_hal_buffer_t* bv = nullptr;
    hrx_hal_buffer_t* bo = nullptr;
    hrx_hal_buffer_t* attn_sinks = nullptr;
    // Matrix buffers (resident in VRAM or GTT; nullptr if LOC_STAGING)
    hrx_hal_buffer_t* wq = nullptr;
    hrx_hal_buffer_t* wk = nullptr;
    hrx_hal_buffer_t* wv = nullptr;
    hrx_hal_buffer_t* wo = nullptr;
    hrx_hal_buffer_t* wgate = nullptr; // optional attn_gate.weight (muse-glimmer)
    hrx_hal_buffer_t* wg = nullptr;
    hrx_hal_buffer_t* wu = nullptr;
    hrx_hal_buffer_t* wd = nullptr;
    // Bitmask for in-place RP_Q4_IQ3S (136 B / 256w) repacked tensors:
    // bit0=q, bit1=k, bit2=v, bit3=o, bit4=gate, bit5=g, bit6=u, bit7=d
    uint8_t rp_mask = 0;
    // Host backing for LOC_STAGING (file-backed offset read or RAM cache)
    bool has_host_ram = false;
    std::vector<uint8_t> hq, hk, hv, ho, hgate, hg, hu, hd;
    hrx_hal_buffer_t* kcache = nullptr;
    hrx_hal_buffer_t* vcache = nullptr;
  };
  std::vector<LayerWeights> layers;
  hrx_hal_buffer_t* b_output_norm = nullptr;
  hrx_hal_buffer_t* b_lm_head = nullptr;
  std::vector<uint8_t> h_embed_row_buf;
  // Decode step in flight between forward_token_begin and forward_token_finish. The GPU borrows this host memory
  // (and the embed cache slot of the token) until the wait.
  std::vector<float> io_emb;
  std::vector<float> io_ple;
  int32_t io_pos = 0;
  int32_t io_out_id = 0;
  static constexpr int kGpuTopkGroups = 64;
  static constexpr int kGpuTopkMaxK = 128;
  struct TopKPair { float val; int32_t id; };
  static_assert(sizeof(TopKPair) == 8, "TopKPair must be 8 bytes");
  std::array<TopKPair, kGpuTopkMaxK> io_topk_out{};
  int32_t io_topk_k = 0;
  int32_t uploaded_topk_k = 0;
  bool io_in_flight = false;
  bool io_in_flight_topk = false;
  bool io_submit_failed = false;
  bool nonfatal_io_errors = false;
  std::string last_io_error;
  uint64_t embed_ra_off = 0;  // token_embd bytes already covered by embed_readahead_step
  char io_err[512] = {};

  // Reusable 1- or 2-slot staging buffers (only allocated if n_layers_staging > 0)
  struct StagingSlot {
    hrx_hal_buffer_t* q = nullptr;
    hrx_hal_buffer_t* k = nullptr;
    hrx_hal_buffer_t* v = nullptr;
    hrx_hal_buffer_t* o = nullptr;
    hrx_hal_buffer_t* gate = nullptr;
    hrx_hal_buffer_t* g = nullptr;
    hrx_hal_buffer_t* u = nullptr;
    hrx_hal_buffer_t* d = nullptr;
  };
  StagingSlot stg_slots[2];
  int n_stg_slots = 1;
  hrx_hal_sem_t* stg_up_sem = nullptr;
  hrx_hal_sem_t* stg_ex_sem = nullptr;
  uint64_t stg_up_val = 0;
  uint64_t stg_ex_val = 0;
  bool stg_queue_logged = false;
  hrx_hal_buffer_t* stg_q = nullptr;
  hrx_hal_buffer_t* stg_k = nullptr;
  hrx_hal_buffer_t* stg_v = nullptr;
  hrx_hal_buffer_t* stg_o = nullptr;
  hrx_hal_buffer_t* stg_gate = nullptr;
  hrx_hal_buffer_t* stg_g = nullptr;
  hrx_hal_buffer_t* stg_u = nullptr;
  hrx_hal_buffer_t* stg_d = nullptr;
  bool has_attn_gate = false;

  // Activation & scratch buffers
  hrx_hal_buffer_t* b_x = nullptr;          // [n_embd] f32
  hrx_hal_buffer_t* b_xn = nullptr;         // [n_embd] f32
  hrx_hal_buffer_t* b_q8_embd = nullptr;    // [n_embd/32 * 36]
  hrx_hal_buffer_t* b_q8_qdim = nullptr;    // [q_dim/32 * 36]
  hrx_hal_buffer_t* b_q8_ff = nullptr;      // [n_ff/32 * 36]
  hrx_hal_buffer_t* b_q = nullptr;          // [q_dim] f32
  hrx_hal_buffer_t* b_k = nullptr;          // [kv_dim] f32
  hrx_hal_buffer_t* b_v = nullptr;          // [kv_dim] f32
  hrx_hal_buffer_t* b_attn_out = nullptr;   // [q_dim] f32
  hrx_hal_buffer_t* b_attn_gate = nullptr;  // [q_dim] f32 (muse-glimmer)
  hrx_hal_buffer_t* b_proj_out = nullptr;   // [n_embd] f32
  hrx_hal_buffer_t* b_ff_gate = nullptr;    // [n_ff] f32
  hrx_hal_buffer_t* b_ff_up = nullptr;      // [n_ff] f32
  hrx_hal_buffer_t* b_logits = nullptr;     // [vocab_size] f32
  hrx_hal_buffer_t* b_arg_val = nullptr;    // [256] f32
  hrx_hal_buffer_t* b_arg_idx = nullptr;    // [256] i32
  hrx_hal_buffer_t* b_out_id = nullptr;     // [1] i32
  hrx_hal_buffer_t* b_pos = nullptr;        // [1] i32
  // Lazy GPU Top-K buffers (allocated only on first temp>0, 0<top_k<=128 step)
  hrx_hal_buffer_t* b_topk_s1_val = nullptr; // [64 * 128] f32
  hrx_hal_buffer_t* b_topk_s1_idx = nullptr; // [64 * 128] i32
  hrx_hal_buffer_t* b_topk_out = nullptr;    // [128 * 2] i32 (packed TopKPair)
  hrx_hal_buffer_t* b_topk_k = nullptr;      // [1] i32 (runtime k_eff)
  // Reusable host buffers for CPU sampling fallback (eliminates 1.6 MB/tok heap churn when top_k==0 or fallback)
  std::vector<float> sample_logits_buf;
  std::vector<int32_t> sample_idx_buf;
  std::vector<std::pair<float, int32_t>> sample_cand_buf;
  std::vector<double> sample_w_buf;
  hrx_hal_buffer_t* b_cos_sin_global = nullptr;
  hrx_hal_buffer_t* b_cos_sin_swa = nullptr;
  hrx_hal_buffer_t* b_params_norm = nullptr;
  hrx_hal_buffer_t* b_params_post_norm = nullptr;
  hrx_hal_buffer_t* b_params_post_pre_norm = nullptr;
  hrx_hal_buffer_t* b_params_attn_global = nullptr;
  hrx_hal_buffer_t* b_params_attn_swa = nullptr;
  hrx_hal_buffer_t* b_params_qknorm_on = nullptr;
  hrx_hal_buffer_t* b_params_qknorm_off = nullptr;
  hrx_hal_buffer_t* b_params_qknorm_on_normal = nullptr;
  hrx_hal_buffer_t* b_params_qknorm_on_nope = nullptr;
  hrx_hal_buffer_t* b_params_qknorm_off_normal = nullptr;
  std::vector<hrx_hal_buffer_t*> layer_qk_flags5;
  std::vector<hrx_hal_buffer_t*> layer_attn_params4;
  hrx_hal_buffer_t* b_params_softcap_final = nullptr;
  hrx_hal_buffer_t* b_params_logit_scale_softcap = nullptr;
  hrx_hal_buffer_t* b_params_res_scale = nullptr;
  hrx_hal_buffer_t* b_kv_discard = nullptr;
  // Gemma 4 Per-Layer Embeddings (PLE) state (active only when cfg.ple_dim > 0 and PLE tensors exist)
  bool has_ple = false;
  bool pf_ple_q5k_mode = false;
  const uint8_t* ple_mmap_base = nullptr;
  const uint8_t* ple_mmap_data = nullptr;
  size_t ple_mmap_len = 0;
  uint64_t ple_row_bytes = 0;
#ifdef _WIN32
  void* ple_mmap_obj = nullptr;
#endif
  std::vector<uint8_t> h_ple_raw_buf;
  std::vector<float> h_ple_chunk_buf;
  hrx_hal_buffer_t* b_ple_model_proj = nullptr;
  hrx_hal_buffer_t* b_ple_proj_norm = nullptr;
  hrx_hal_buffer_t* b_params_ple = nullptr;
  hrx_hal_buffer_t* b_ple_tok = nullptr;      // [n_layer * ple_dim] f32
  hrx_hal_buffer_t* b_ple_proj = nullptr;     // [n_layer * ple_dim] f32
  hrx_hal_buffer_t* b_ple_in = nullptr;       // [n_layer * ple_dim] f32
  hrx_hal_buffer_t* b_ple_gate = nullptr;     // [ple_dim] f32
  hrx_hal_buffer_t* b_ple_q8 = nullptr;       // [ple_dim/32 * 36]
  std::vector<hrx_hal_buffer_t*> layer_ple_idx; // [1] i32 per layer
  hrx_hal_buffer_t* pf_ple_tok = nullptr;
  hrx_hal_buffer_t* pf_ple_proj = nullptr;
  hrx_hal_buffer_t* pf_ple_in = nullptr;
  hrx_hal_buffer_t* pf_ple_gate = nullptr;
  hrx_hal_buffer_t* pf_ple_q8 = nullptr;
  hrx_hal_buffer_t* vf_ple_tok = nullptr;
  hrx_hal_buffer_t* vf_ple_proj = nullptr;
  hrx_hal_buffer_t* vf_ple_in = nullptr;
  hrx_hal_buffer_t* vf_ple_gate = nullptr;
  hrx_hal_buffer_t* vf_ple_q8 = nullptr;

  // v0.3.0 Phase 4a: Generic MoE scratch buffers (Decode + Prefill + Verify)
  bool has_moe = false;
  bool has_attn_sinks = false;
  hrx_hal_buffer_t* b_moe_zero_router = nullptr;
  hrx_hal_buffer_t* b_moe_zero_exp_ff = nullptr;
  hrx_hal_buffer_t* b_moe_ids = nullptr;
  hrx_hal_buffer_t* b_moe_wts = nullptr;
  hrx_hal_buffer_t* b_moe_gate = nullptr;
  hrx_hal_buffer_t* b_moe_up = nullptr;
  hrx_hal_buffer_t* b_moe_inter = nullptr;
  hrx_hal_buffer_t* b_moe_q8 = nullptr;
  hrx_hal_buffer_t* b_moe_meta_1 = nullptr;
  hrx_hal_buffer_t* b_moe_router_cta_ctr = nullptr;
  hrx_hal_buffer_t* b_moe_dn_cta_ctr = nullptr;
  hrx_hal_buffer_t* b_moe_dn_ss_part = nullptr;
  hrx_hal_buffer_t* pf_moe_ids = nullptr;
  hrx_hal_buffer_t* pf_moe_wts = nullptr;
  hrx_hal_buffer_t* pf_moe_gate = nullptr;
  hrx_hal_buffer_t* pf_moe_up = nullptr;
  hrx_hal_buffer_t* pf_moe_inter = nullptr;
  hrx_hal_buffer_t* pf_moe_q8 = nullptr;
  hrx_hal_buffer_t* pf_moe_sorted_slots = nullptr;
  hrx_hal_buffer_t* pf_moe_tile_e = nullptr;
  hrx_hal_buffer_t* pf_moe_tile_s = nullptr;
  hrx_hal_buffer_t* pf_moe_tile_len = nullptr;
  hrx_hal_buffer_t* pf_moe_tile_count = nullptr;
  hrx_hal_buffer_t* pf_moe_down_tmp = nullptr;
  int pf_moe_max_tiles = 0;
  hrx_hal_buffer_t* vf_moe_ids = nullptr;
  hrx_hal_buffer_t* vf_moe_wts = nullptr;
  hrx_hal_buffer_t* vf_moe_gate = nullptr;
  hrx_hal_buffer_t* vf_moe_up = nullptr;
  hrx_hal_buffer_t* vf_moe_inter = nullptr;
  hrx_hal_buffer_t* vf_moe_q8 = nullptr;

  bool layer_is_moe_meta(uint32_t l) const {
    std::string pfx = "blk." + std::to_string(l) + ".";
    return tmeta.find(pfx + "ffn_gate_exps.weight") != tmeta.end();
  }
  void layer_ffn_names(uint32_t l, std::string& g, std::string& u, std::string& d) const {
    std::string pfx = "blk." + std::to_string(l) + ".";
    if (layer_is_moe_meta(l)) {
      g = pfx + "ffn_gate_exps.weight";
      u = pfx + "ffn_up_exps.weight";
      d = pfx + "ffn_down_exps.weight";
    } else {
      g = pfx + "ffn_gate.weight";
      u = pfx + "ffn_up.weight";
      d = pfx + "ffn_down.weight";
    }
  }

  // Quant LUT (IQ4_XS always allocated; IQ3/IQ2 grids lazily allocated when needed)
  hrx_hal_buffer_t* b_iq4xs_pair = nullptr;
  hrx_hal_buffer_t* b_iq2xxs_grid = nullptr;
  hrx_hal_buffer_t* b_iq2xs_grid = nullptr;
  hrx_hal_buffer_t* b_iq3xxs_grid = nullptr;
  hrx_hal_buffer_t* b_iq3s_grid = nullptr;
  hrx_hal_buffer_t* b_iq2s_grid = nullptr;

  struct DispatchItem {
    hrx_hal_kernel_t* kernel = nullptr;
    std::vector<hrx_hal_buffer_t*> bufs;
    uint32_t grid_z = 0;
    bool force_bar = false;  // extra barrier behind this dispatch (STRATA_HRX_DECODE_ORDER)
  };
  hrx_hal_cmdbuf_t* full_cmd = nullptr;
  std::vector<DispatchItem> full_items;
  std::vector<hrx_hal_dispatch_desc_t> full_descs;
  hrx_hal_cmdbuf_t* full_topk_cmd = nullptr;
  std::vector<DispatchItem> full_topk_items;
  std::vector<hrx_hal_dispatch_desc_t> full_topk_descs;

  // Per-layer fallback cmdbufs when staging is active
  hrx_hal_cmdbuf_t* resident_prefix_cmd = nullptr;
  std::vector<DispatchItem> prefix_items;
  std::vector<hrx_hal_dispatch_desc_t> prefix_descs;
  std::vector<hrx_hal_cmdbuf_t*> staging_layer_cmds;
  std::vector<hrx_hal_cmdbuf_t*> staging_layer_cmds_s1;
  std::vector<std::vector<DispatchItem>> staging_layer_items;
  std::vector<std::vector<hrx_hal_dispatch_desc_t>> staging_layer_descs;
  hrx_hal_cmdbuf_t* head_cmd = nullptr;
  std::vector<DispatchItem> head_items;
  std::vector<hrx_hal_dispatch_desc_t> head_descs;

  // v1.2 Batch Prefill lazy buffers & command buffers
  bool pf_initialized = false;
  bool pf_use_i8 = false;
  bool pf_use_fp8 = false;
  int pf_stream_unpack = 0;
  int pf_max_m = 0;
  hrx_hal_buffer_t* pf_x = nullptr;
  hrx_hal_buffer_t* pf_xn = nullptr;
  hrx_hal_buffer_t* pf_q8_embd = nullptr;
  hrx_hal_buffer_t* pf_q8_qdim = nullptr;
  hrx_hal_buffer_t* pf_q8_ff = nullptr;
  hrx_hal_buffer_t* pf_q = nullptr;
  hrx_hal_buffer_t* pf_k = nullptr;
  hrx_hal_buffer_t* pf_v = nullptr;
  hrx_hal_buffer_t* pf_attn_out = nullptr;
  hrx_hal_buffer_t* pf_attn_gate = nullptr;
  hrx_hal_buffer_t* pf_proj_out = nullptr;
  hrx_hal_buffer_t* pf_ff_gate = nullptr;
  hrx_hal_buffer_t* pf_ff_up = nullptr;
  hrx_hal_buffer_t* pf_x_f16 = nullptr;
  hrx_hal_buffer_t* pf_qdim_f16 = nullptr;
  hrx_hal_buffer_t* pf_ff_f16 = nullptr;
  hrx_hal_buffer_t* pf_x_f8 = nullptr;
  hrx_hal_buffer_t* pf_qdim_f8 = nullptr;
  hrx_hal_buffer_t* pf_ff_f8 = nullptr;
  hrx_hal_buffer_t* pf_x_scale = nullptr;
  hrx_hal_buffer_t* pf_x_sum32 = nullptr;
  hrx_hal_buffer_t* pf_w_unpack = nullptr;
  hrx_hal_buffer_t* pf_w_scale = nullptr;
  hrx_hal_buffer_t* pf_meta = nullptr;
  hrx_hal_cmdbuf_t* pf_full_cmd = nullptr;
  std::vector<DispatchItem> pf_full_items;
  std::vector<hrx_hal_dispatch_desc_t> pf_full_descs;
  hrx_hal_cmdbuf_t* pf_full_cmd_f16 = nullptr;
  std::vector<DispatchItem> pf_full_items_f16;
  std::vector<hrx_hal_dispatch_desc_t> pf_full_descs_f16;
  hrx_hal_cmdbuf_t* pf_prefix_cmd = nullptr;
  std::vector<DispatchItem> pf_prefix_items;
  std::vector<hrx_hal_dispatch_desc_t> pf_prefix_descs;
  std::vector<hrx_hal_cmdbuf_t*> pf_staging_layer_cmds;
  std::vector<hrx_hal_cmdbuf_t*> pf_staging_layer_cmds_s1;
  std::vector<std::vector<DispatchItem>> pf_staging_layer_items;
  std::vector<std::vector<hrx_hal_dispatch_desc_t>> pf_staging_layer_descs;
  hrx_hal_cmdbuf_t* pf_head_cmd = nullptr;
  std::vector<DispatchItem> pf_head_items;
  std::vector<hrx_hal_dispatch_desc_t> pf_head_descs;

  // DFlash-2 target feature capture hooks & T=16 parallel verify graph
  bool df_enabled = false;
  int df_block_size = 0;
  int vf_verify_m = 0;
  std::vector<int32_t> df_target_layers;
  std::unordered_map<int, int> df_layer_to_tap;
  int df_pf_feats_cap_m = 0;
  hrx_hal_buffer_t* df_pf_feats_f16 = nullptr;
  hrx_hal_buffer_t* df_ver_feats_f16 = nullptr;
  std::vector<hrx_hal_buffer_t*> df_pack_meta_pf;
  std::vector<hrx_hal_buffer_t*> df_pack_meta_ver;

  bool vf_initialized = false;
  bool vf_ops_profiled = false;
  bool vf_use_dp4a = false;
  bool vf_use_i8 = false;
  hrx_hal_buffer_t* vf_x = nullptr;
  hrx_hal_buffer_t* vf_xn = nullptr;
  hrx_hal_buffer_t* vf_q8_embd = nullptr;
  hrx_hal_buffer_t* vf_q8_qdim = nullptr;
  hrx_hal_buffer_t* vf_q8_ff = nullptr;
  hrx_hal_buffer_t* vf_attn_out = nullptr;
  hrx_hal_buffer_t* vf_x_f16 = nullptr;
  hrx_hal_buffer_t* vf_q = nullptr;
  hrx_hal_buffer_t* vf_k = nullptr;
  hrx_hal_buffer_t* vf_v = nullptr;
  hrx_hal_buffer_t* vf_attn_gate = nullptr;
  hrx_hal_buffer_t* vf_qdim_f16 = nullptr;
  hrx_hal_buffer_t* vf_proj_out = nullptr;
  hrx_hal_buffer_t* vf_ff_gate = nullptr;
  hrx_hal_buffer_t* vf_ff_up = nullptr;
  hrx_hal_buffer_t* vf_ff_f16 = nullptr;
  hrx_hal_buffer_t* vf_logits = nullptr;
  hrx_hal_buffer_t* vf_out_ids = nullptr;
  hrx_hal_buffer_t* vf_meta = nullptr;
  hrx_hal_buffer_t* vf_fa_part_o = nullptr;   // [ns][M][nh][hd] f32 (Verify FA2 Split-KV)
  hrx_hal_buffer_t* vf_fa_part_ml = nullptr;  // [ns][M][nh][2] f32
  int vf_fa_kv_split = 1;
  hrx_hal_buffer_t* b_kv_part = nullptr;      // [nh][ns][hd+2] f32 (Decode GQA Split-KV)
  hrx_hal_buffer_t* b_read_ahead_sink = nullptr;  // never read
  int dec_kv_split = 1;
  hrx_hal_buffer_t* vf_splitk_buf = nullptr;
  std::unordered_map<uint64_t, hrx_hal_buffer_t*> vf_w1_meta_map;
  struct W1MetaEntry { int32_t sk; int32_t rows; hrx_hal_buffer_t* buf; };
  std::vector<W1MetaEntry> vf_w1_meta_list;
  int n_r4_repacked = 0;
  int n_r4_eligible = 0;
  int n_r4_iq2s = 0;
  int n_r4_iq3xxs = 0;
  int n_r4_iq3s = 0;
  uint64_t r4_vram_bytes = 0;
  std::vector<float> vf_h_flat_buf;
  std::vector<float> vf_row_buf;
  int vf_last_meta_m_actual = -1;
  // Direct-mapped O(1) decoded token_embd row cache (Round 10b Phase 1A)
  static constexpr size_t EMBED_CACHE_SLOTS = 1024;
  struct EmbedCacheEntry { int32_t tok = -1; uint8_t norm_flag = 0; bool valid = false; };
  std::vector<EmbedCacheEntry> embed_cache_meta;
  std::vector<float> embed_cache_data;
  int embed_cache_env = -1; // -1=uninit, 0=off, 1=on
  hrx_hal_cmdbuf_t* vf_cmd = nullptr;
  std::vector<DispatchItem> vf_items;
  std::vector<hrx_hal_dispatch_desc_t> vf_descs;
  // Staged verify fallback (if n_layers_staging > 0)
  hrx_hal_cmdbuf_t* vf_prefix_cmd = nullptr;
  std::vector<DispatchItem> vf_prefix_items;
  std::vector<hrx_hal_dispatch_desc_t> vf_prefix_descs;
  std::vector<hrx_hal_cmdbuf_t*> vf_staging_cmds;
  std::vector<hrx_hal_cmdbuf_t*> vf_staging_cmds_s1;
  std::vector<std::vector<DispatchItem>> vf_staging_items;
  std::vector<std::vector<hrx_hal_dispatch_desc_t>> vf_staging_descs;
  hrx_hal_cmdbuf_t* vf_head_cmd = nullptr;
  std::vector<DispatchItem> vf_head_items;
  std::vector<hrx_hal_dispatch_desc_t> vf_head_descs;
  // r10d: M=16 DFlash-2 Tree Speculative Decoding state
  bool vf_tree_enabled = false;
  hrx_hal_buffer_t* vf_tree_info = nullptr;          // 64xi32: [depth[0..31], mask[0..31]]
  hrx_hal_buffer_t* vf_tree_compact_meta = nullptr;  // 36xi32: [n_commit, base_pos, 0, 0, src_node[0..31]]
  hrx_hal_cmdbuf_t* vf_tree_compact_cmd = nullptr;
  std::vector<DispatchItem> vf_tree_compact_items;
  std::vector<hrx_hal_dispatch_desc_t> vf_tree_compact_descs;

  ~DenseTransformerEngine() {
    if (full_cmd) hrx_hal_cmdbuf_destroy(full_cmd);
    if (full_topk_cmd) hrx_hal_cmdbuf_destroy(full_topk_cmd);
    if (resident_prefix_cmd) hrx_hal_cmdbuf_destroy(resident_prefix_cmd);
    for (auto* c : staging_layer_cmds) if (c) hrx_hal_cmdbuf_destroy(c);
    for (auto* c : staging_layer_cmds_s1) if (c) hrx_hal_cmdbuf_destroy(c);
    if (head_cmd) hrx_hal_cmdbuf_destroy(head_cmd);
    if (pf_full_cmd) hrx_hal_cmdbuf_destroy(pf_full_cmd);
    if (pf_full_cmd_f16) hrx_hal_cmdbuf_destroy(pf_full_cmd_f16);
    if (pf_prefix_cmd) hrx_hal_cmdbuf_destroy(pf_prefix_cmd);
    for (auto* c : pf_staging_layer_cmds) if (c) hrx_hal_cmdbuf_destroy(c);
    for (auto* c : pf_staging_layer_cmds_s1) if (c) hrx_hal_cmdbuf_destroy(c);
    if (pf_head_cmd) hrx_hal_cmdbuf_destroy(pf_head_cmd);
    if (vf_cmd) hrx_hal_cmdbuf_destroy(vf_cmd);
    if (vf_prefix_cmd) hrx_hal_cmdbuf_destroy(vf_prefix_cmd);
    for (auto* c : vf_staging_cmds) if (c) hrx_hal_cmdbuf_destroy(c);
    for (auto* c : vf_staging_cmds_s1) if (c) hrx_hal_cmdbuf_destroy(c);
    if (stg_up_sem) hrx_hal_sem_destroy(stg_up_sem);
    if (stg_ex_sem) hrx_hal_sem_destroy(stg_ex_sem);
    if (vf_head_cmd) hrx_hal_cmdbuf_destroy(vf_head_cmd);
    if (vf_tree_compact_cmd) hrx_hal_cmdbuf_destroy(vf_tree_compact_cmd);
    for (auto& kv : kernels) hrx_hal_kernel_destroy(kv.second);
    for (auto* b : owned_buffers) hrx_hal_buffer_destroy(b);
    if (ple_mmap_base) {
#ifdef _WIN32
      UnmapViewOfFile(ple_mmap_base);
      if (ple_mmap_obj) CloseHandle((HANDLE)ple_mmap_obj);
      ple_mmap_obj = nullptr;
#else
      munmap((void*)ple_mmap_base, ple_mmap_len);
#endif
      ple_mmap_base = nullptr;
      ple_mmap_data = nullptr;
      ple_mmap_len = 0;
    }
  }

  hrx_hal_buffer_t* alloc_vram(size_t bytes, bool zero_init = false, bool allow_fail = false) {
    char err[512] = {};
    hrx_hal_buffer_t* b = nullptr;
    if (hrx_hal_buffer_create(rt, bytes, &b, err, sizeof(err)) != 0) {
      if (allow_fail) return nullptr;
      std::fprintf(stderr, "FATAL [DT] alloc_vram(%zu): %s\n", bytes, err);
      std::exit(1);
    }
    owned_buffers.push_back(b);
    total_vram_bytes += bytes;
    resident_vram_bytes += bytes;
    if (zero_init) zero_buf(b, bytes);
    return b;
  }

  hrx_hal_buffer_t* alloc_gtt(size_t bytes) {
    char err[512] = {};
    hrx_hal_buffer_t* b = nullptr;
    if (hrx_hal_buffer_create_spill(rt, bytes, &b, err, sizeof(err)) != 0) {
      return nullptr;
    }
    owned_buffers.push_back(b);
    offloaded_gtt_bytes += bytes;
    return b;
  }

  void drop_buf(hrx_hal_buffer_t*& b, size_t bytes, bool is_vram) {
    if (!b) return;
    auto it = std::find(owned_buffers.begin(), owned_buffers.end(), b);
    if (it != owned_buffers.end()) owned_buffers.erase(it);
    hrx_hal_buffer_destroy(b);
    if (is_vram) {
      total_vram_bytes -= std::min<uint64_t>(total_vram_bytes, bytes);
      resident_vram_bytes -= std::min<uint64_t>(resident_vram_bytes, bytes);
    } else {
      offloaded_gtt_bytes -= std::min<uint64_t>(offloaded_gtt_bytes, bytes);
    }
    b = nullptr;
  }

  void zero_buf(hrx_hal_buffer_t* b, size_t bytes) {
    static std::vector<uint8_t> zeros(4 * 1024 * 1024, 0);
    char err[512] = {};
    size_t off = 0;
    while (off < bytes) {
      size_t chunk = std::min(bytes - off, zeros.size());
      if (hrx_hal_buffer_upload_slice(rt, b, off, zeros.data(), chunk, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DT] zero_buf: %s\n", err);
        std::exit(1);
      }
      off += chunk;
    }
  }

  hrx_hal_buffer_t* upload_new_vram(const void* data, size_t bytes) {
    hrx_hal_buffer_t* b = alloc_vram(bytes, false);
    char err[512] = {};
    if (hrx_hal_buffer_upload(rt, b, data, bytes, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT] upload_new_vram: %s\n", err);
      std::exit(1);
    }
    return b;
  }

  bool read_tensor_bytes(const DenseTensorDesc& ti, std::vector<uint8_t>& out) {
    try {
      out.resize((size_t)ti.nbytes);
    } catch (const std::bad_alloc&) {
      std::fprintf(stderr, "FATAL [DT] host OOM (bad_alloc) allocating %.2f MiB for %s\n",
                   ti.nbytes / (1024.0 * 1024.0), ti.name.c_str());
      return false;
    }
    uint64_t pos = data_offset + ti.offset;
    if (dt_fseek64(model_fp, (int64_t)pos, SEEK_SET) != 0) return false;
    return ti.nbytes == 0 || std::fread(out.data(), 1, (size_t)ti.nbytes, model_fp) == (size_t)ti.nbytes;
  }

  bool upload_tensor_to_buf(const DenseTensorDesc& ti, hrx_hal_buffer_t* b, std::vector<uint8_t>& staging_chunk) {
    char err[512] = {};
    uint64_t pos = data_offset + ti.offset;
    if (dt_fseek64(model_fp, (int64_t)pos, SEEK_SET) != 0) return false;
    uint64_t rem = ti.nbytes;
    uint64_t off = 0;
    while (rem > 0) {
      size_t n = (size_t)std::min<uint64_t>(rem, staging_chunk.size());
      if (std::fread(staging_chunk.data(), 1, n, model_fp) != n) return false;
      if (hrx_hal_buffer_upload_slice(rt, b, (size_t)off, staging_chunk.data(), n, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DT] upload_slice %s: %s\n", ti.name.c_str(), err);
        return false;
      }
      off += n;
      rem -= n;
    }
    return true;
  }

  // A weight that could not be read or uploaded completely must not be used.
  void upload_or_exit(const DenseTensorDesc& ti, hrx_hal_buffer_t* b, std::vector<uint8_t>& staging_chunk) {
    if (upload_tensor_to_buf(ti, b, staging_chunk)) return;
    std::fprintf(stderr, "FATAL [DT] failed reading or uploading %s (%llu bytes); is the GGUF file complete?\n", ti.name.c_str(), (unsigned long long)ti.nbytes);
    std::exit(1);
  }

  hrx_hal_kernel_t* get_kernel(const std::string& loom_name, const std::string& cfg_txt, const std::string& sym) {
    std::string eff_cfg = cfg_txt;
    if (loom_name == "dense_moe_fast_gfx12.loom" && eff_cfg.find("dm.pad_gx") == std::string::npos &&
        env_flag("STRATA_HRX_PAD_GX", false)) {
      eff_cfg += "config.def @dm.pad_gx = 1 : index\n";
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
      std::fprintf(stderr, "FATAL [DT] JIT %s @%s cfg=[%s]: %s\n", loom_name.c_str(), sym.c_str(), eff_cfg.c_str(), err);
      std::exit(1);
    }
    total_jit_ms += (pms + cms + lms);
    jit_count++;
    kernels[key] = k;
    kernel_sym[k] = sym;
    return k;
  }

  std::string base_dt_cfg(uint32_t dim_override = 0, uint32_t ff_override = 0,
                          uint32_t n_kv_override = 0, uint32_t hd_override = 0) const {
    uint32_t d = dim_override ? dim_override : cfg.n_embd;
    uint32_t f = ff_override ? ff_override : cfg.n_ff;
    uint32_t nkv = n_kv_override ? n_kv_override : cfg.n_head_kv;
    uint32_t hd = hd_override ? hd_override : cfg.head_dim;
    std::ostringstream os;
    os << "config.def @dt.dim = " << d << " : index\n"
       << "config.def @dt.ff_dim = " << f << " : index\n"
       << "config.def @dt.n_head = " << cfg.n_head << " : index\n"
       << "config.def @dt.n_kv = " << nkv << " : index\n"
       << "config.def @dt.head_dim = " << hd << " : index\n"
       << "config.def @dt.max_seq = " << cfg.max_seq << " : index\n"
       << "config.def @dt.vocab = " << cfg.vocab_size << " : index\n"
       << "config.def @dt.wg = 256 : index\n";
    return os.str();
  }
  std::string base_dt_cfg_for_layer(uint32_t l) const {
    return base_dt_cfg(0, 0, cfg.layer_n_head_kv((int)l), cfg.layer_head_dim((int)l));
  }

  void push(std::vector<DispatchItem>& list, hrx_hal_kernel_t* k, std::initializer_list<hrx_hal_buffer_t*> bs) {
    DispatchItem it;
    it.kernel = k;
    it.bufs.assign(bs.begin(), bs.end());
    list.push_back(std::move(it));
  }

  void push_gz(std::vector<DispatchItem>& list, hrx_hal_kernel_t* k,
               std::initializer_list<hrx_hal_buffer_t*> bs, uint32_t gz) {
    DispatchItem it;
    it.kernel = k;
    it.bufs.assign(bs.begin(), bs.end());
    it.grid_z = gz;
    list.push_back(std::move(it));
  }

  void emit_gemv_q8(std::vector<DispatchItem>& list, const DenseTensorDesc& ti,
                    hrx_hal_buffer_t* wb, hrx_hal_buffer_t* x_q8, hrx_hal_buffer_t* y,
                    hrx_hal_buffer_t* x_f32, bool is_rp = false, bool allow_fast = true) {
    uint64_t cols = ti.dims[0];
    uint64_t rows = ti.dims[1];
    std::ostringstream c;
    const FastGemv* fast = select_fast_gemv(ti.type, cols, rows, /*gu=*/false, allow_fast && !is_rp && fast_gemv_enabled(), fast_gemv_skip());
    if (ti.type == 0) { // F32
      c << "config.def @dp.rows = " << rows << " : index\nconfig.def @dp.cols = " << cols << " : index\n";
      push(list, get_kernel("dense_gemvs_dp4a.loom", c.str(), "gemv_f32_vec4"), {wb, x_f32, y});
    } else if (ti.type == 1) { // F16
      c << "config.def @dp.rows = " << rows << " : index\nconfig.def @dp.cols = " << cols << " : index\n";
      push(list, get_kernel("dense_gemvs_dp4a.loom", c.str(), "gemv_f16_vec4"), {wb, x_f32, y});
    } else if (ti.type == 30) { // BF16
      c << "config.def @dp.rows = " << rows << " : index\nconfig.def @dp.cols = " << cols << " : index\n";
      push(list, get_kernel("dense_gemvs_dp4a.loom", c.str(), "gemv_bf16_vec4"), {wb, x_f32, y});
    } else if (ti.type == 2 || ti.type == 3 || ti.type == 6 || ti.type == 7) { // Q4_0, Q4_1, Q5_0, Q5_1
      if (ti.type == 6 && (hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_Q5_0_2ROW", false) && (rows % 2) == 0 && (cols % 32) == 0) {
        std::ostringstream dmq50;
        dmq50 << "config.def @dm.rows = " << rows << " : index\n"
              << "config.def @dm.bpr32 = " << (cols / 32) << " : index\n"
              << "config.def @dm.wg = 256 : index\n";
        push(list, get_kernel("dense_moe_fast_gfx12.loom", dmq50.str(), "gemv_q5_0_dp4a_2row_gfx12"), {wb, x_q8, y});
      } else {
        c << "config.def @qe.rows = " << rows << " : index\n"
          << "config.def @qe.bpr = " << (cols / 32) << " : index\n"
          << "config.def @qe.wg = 256 : index\n";
        const char* sym = (ti.type == 2) ? "gemv_q4_0_dp4a"
                        : (ti.type == 3) ? "gemv_q4_1_dp4a"
                        : (ti.type == 6) ? "gemv_q5_0_dp4a"
                                         : "gemv_q5_1_dp4a";
        push(list, get_kernel("dense_quant_ext.loom", c.str(), sym), {wb, x_q8, y});
      }
    } else if (ti.type == 20) { // IQ4_NL
      c << "config.def @qe.rows = " << rows << " : index\n"
        << "config.def @qe.bpr = " << (cols / 32) << " : index\n"
        << "config.def @qe.wg = 256 : index\n";
      push(list, get_kernel("dense_quant_ext.loom", c.str(), "gemv_iq4_nl_dp4a"), {wb, b_iq4xs_pair, x_q8, y});
    } else if (ti.type == 11) { // Q3_K
      c << "config.def @qe.rows = " << rows << " : index\n"
        << "config.def @qe.bpr = " << (cols / 256) << " : index\n"
        << "config.def @qe.wg = 256 : index\n";
      push(list, get_kernel("dense_quant_ext.loom", c.str(), "gemv_q3_k_dp4a"), {wb, x_q8, y});
    } else if (ti.type == 10) { // Q2_K
      c << "config.def @dq2.rows = " << rows << " : index\n"
        << "config.def @dq2.bpr = " << (cols / 256) << " : index\n"
        << "config.def @dq2.wg = 256 : index\n";
      push(list, get_kernel("dense_gemvs_q2.loom", c.str(), "gemv_q2_k_dp4a"), {wb, x_q8, y});
    } else if (ti.type == 16 || ti.type == 17) { // IQ2_XXS, IQ2_XS
      hrx_hal_buffer_t* grid = nullptr;
      const char* sym = nullptr;
      if (ti.type == 16) {
        if (!b_iq2xxs_grid) b_iq2xxs_grid = upload_new_vram(kIq2xxsGridU32, sizeof(kIq2xxsGridU32));
        grid = b_iq2xxs_grid; sym = "gemv_iq2_xxs_dp4a";
        if ((hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_FAST_MOE", true)) {
          if (fast_gemv_enabled() && (rows % 2) == 0 && (cols % 256) == 0) {
            const bool use_4row = env_flag("STRATA_HRX_IQ2XXS_4ROW", true) && (rows % 4) == 0 && (cols / 256) >= 26;
            const char* sym_i2 = use_4row ? "gemv_iq2_xxs_dp4a_4row_gfx12" : "gemv_iq2_xxs_dp4a_2row_gfx12";
            push(list, get_kernel("dense_iq2xxs_fast_gfx12.loom", fast_gemv_cfg(rows, cols),
                                  sym_i2), {wb, grid, x_q8, y});
            return;
          }
          std::ostringstream dmx;
          dmx << "config.def @dm.rows = " << rows << " : index\n"
              << "config.def @dm.bpr256 = " << (cols / 256) << " : index\n"
              << "config.def @dm.wg = 256 : index\n";
          push(list, get_kernel("dense_moe_fast_gfx12.loom", dmx.str(), "gemv_iq2_xxs_dp4a_gfx12"), {wb, grid, x_q8, y});
          return;
        }
      } else {
        if (!b_iq2xs_grid) b_iq2xs_grid = upload_new_vram(kIq2xsGridU32, sizeof(kIq2xsGridU32));
        grid = b_iq2xs_grid; sym = "gemv_iq2_xs_dp4a";
        if ((hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_FAST_MOE", true)) {
          std::ostringstream dmx;
          dmx << "config.def @dm.rows = " << rows << " : index\n"
              << "config.def @dm.bpr256 = " << (cols / 256) << " : index\n"
              << "config.def @dm.wg = 256 : index\n";
          push(list, get_kernel("dense_moe_fast_gfx12.loom", dmx.str(), "gemv_iq2_xs_dp4a_gfx12"), {wb, grid, x_q8, y});
          return;
        }
      }
      c << "config.def @dq2.rows = " << rows << " : index\n"
        << "config.def @dq2.bpr = " << (cols / 256) << " : index\n"
        << "config.def @dq2.wg = 256 : index\n";
      push(list, get_kernel("dense_gemvs_q2.loom", c.str(), sym), {wb, grid, x_q8, y});
    } else if (ti.type == 8) { // Q8_0
      if ((hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_Q8_0_2ROW", false) && (rows % 2) == 0 && (cols % 32) == 0) {
        std::ostringstream dmq8;
        dmq8 << "config.def @dm.rows = " << rows << " : index\n"
             << "config.def @dm.bpr32 = " << (cols / 32) << " : index\n"
             << "config.def @dm.wg = 256 : index\n";
        push(list, get_kernel("dense_moe_fast_gfx12.loom", dmq8.str(), "gemv_q8_0_dp4a_2row_gfx12"), {wb, x_q8, y});
      } else {
        c << "config.def @dp.rows = " << rows << " : index\nconfig.def @dp.bpr = " << (cols / 32) << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", c.str(), "gemv_q8_0_dp4a"), {wb, x_q8, y});
      }
    } else if (ti.type == 12) { // Q4_K
      if (fast) {
        push(list, get_kernel(fast->mod, fast_gemv_cfg(rows, cols), fast->sym), {wb, x_q8, y});
      } else if ((hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_Q4K_2ROW", true) && (rows % 2) == 0 && (cols % 256) == 0) {
        std::ostringstream dmq4;
        dmq4 << "config.def @dm.rows = " << rows << " : index\n"
             << "config.def @dm.bpr256 = " << (cols / 256) << " : index\n"
             << "config.def @dm.wg = 256 : index\n";
        const char* ekp = std::getenv("STRATA_HRX_KQ_PIPE2");
        const int kp = (ekp && *ekp) ? std::atoi(ekp) : 0;
        if (kp >= 1) {
          const bool use4 = ((kp == 2 && rows >= 32768) || kp >= 3) && (rows % 4) == 0;
          push(list, get_kernel("dense_decode_kq_pipe_gfx12.loom", dmq4.str(),
                                use4 ? "gemv_q4_k_dp4a_4row_pipe2" : "gemv_q4_k_dp4a_2row_pipe2"),
               {wb, x_q8, y});
        } else {
          push(list, get_kernel("dense_moe_fast_gfx12.loom", dmq4.str(), "gemv_q4_k_dp4a_2row_gfx12"), {wb, x_q8, y});
        }
      } else {
        c << "config.def @dp.rows = " << rows << " : index\nconfig.def @dp.bpr = " << (cols / 256) << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", c.str(), "gemv_q4_k_dp4a"), {wb, x_q8, y});
      }
    } else if (ti.type == 13) { // Q5_K
      if ((hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_Q5K_2ROW", true) && (rows % 2) == 0 && (cols % 256) == 0) {
        std::ostringstream dmq5;
        dmq5 << "config.def @dm.rows = " << rows << " : index\n"
             << "config.def @dm.bpr256 = " << (cols / 256) << " : index\n"
             << "config.def @dm.wg = 256 : index\n";
        push(list, get_kernel("dense_moe_fast_gfx12.loom", dmq5.str(), "gemv_q5_k_dp4a_2row_gfx12"), {wb, x_q8, y});
      } else {
        c << "config.def @dp.rows = " << rows << " : index\nconfig.def @dp.bpr = " << (cols / 256) << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", c.str(), "gemv_q5_k_dp4a"), {wb, x_q8, y});
      }
    } else if (ti.type == 14) { // Q6_K
      if ((hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_FAST_MOE", true) && (rows % 2) == 0) {
        std::ostringstream dmq6;
        dmq6 << "config.def @dm.rows = " << rows << " : index\n"
             << "config.def @dm.bpr256 = " << (cols / 256) << " : index\n"
             << "config.def @dm.wg = 256 : index\n";
        const char* ekp = std::getenv("STRATA_HRX_KQ_PIPE2");
        const int kp = (ekp && *ekp) ? std::atoi(ekp) : 0;
        if (kp >= 1 && (cols % 256) == 0) {
          const bool use4 = ((kp == 2 && rows >= 32768) || kp >= 3) && (rows % 4) == 0;
          push(list, get_kernel("dense_decode_kq_pipe_gfx12.loom", dmq6.str(),
                                use4 ? "gemv_q6_k_dp4a_4row_pipe2" : "gemv_q6_k_dp4a_2row_pipe2"),
               {wb, x_q8, y});
        } else {
          push(list, get_kernel("dense_moe_fast_gfx12.loom", dmq6.str(), "gemv_q6_k_dp4a_2row_gfx12"), {wb, x_q8, y});
        }
      } else {
        c << "config.def @dp.rows = " << rows << " : index\nconfig.def @dp.bpr = " << (cols / 256) << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", c.str(), "gemv_q6_k_dp4a"), {wb, x_q8, y});
      }
    } else if (ti.type == 23) { // IQ4_XS
      if ((hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_IQ4XS_2ROW", false) && (rows % 2) == 0 && (cols % 256) == 0) {
        std::ostringstream dmi4;
        dmi4 << "config.def @dm.rows = " << rows << " : index\n"
             << "config.def @dm.bpr256 = " << (cols / 256) << " : index\n"
             << "config.def @dm.wg = 256 : index\n";
        push(list, get_kernel("dense_moe_fast_gfx12.loom", dmi4.str(), "gemv_iq4_xs_dp4a_2row_gfx12"), {wb, b_iq4xs_pair, x_q8, y});
      } else {
        c << "config.def @dp.rows = " << rows << " : index\nconfig.def @dp.bpr = " << (cols / 256) << " : index\n";
        push(list, get_kernel("dense_gemvs_dp4a.loom", c.str(), "gemv_iq4_xs_dp4a_lds"), {wb, b_iq4xs_pair, x_q8, y});
      }
    } else if (ti.type == 18 || ti.type == 21 || ti.type == 22) { // IQ3_XXS, IQ3_S, IQ2_S
      if (is_rp && (ti.type == repack::kIq3sTypeId || ti.type == repack::kIq2sTypeId || ti.type == repack::kIq3xxsTypeId)) {
        c << "config.def @r4.rows = " << rows << " : index\n"
          << "config.def @r4.bpr = " << (cols / 256) << " : index\n"
          << "config.def @r4.wg = 256 : index\n";
        if (ti.type == repack::kIq2sTypeId) {
          push(list, get_kernel("repack_vperm_gfx12.loom", c.str(), "gemv_rp_iq2s_dp4a"), {wb, x_q8, y});
        } else if (ti.type == repack::kIq3xxsTypeId) {
          push(list, get_kernel("repack_vperm_gfx12.loom", c.str(), "gemv_rp_iq3xxs_dp4a"), {wb, x_q8, y});
        } else {
          push(list, get_kernel("repack_r4_ops.loom", c.str(), "gemv_rp_iq3s_dp4a"), {wb, x_q8, y});
        }
        return;
      }
      hrx_hal_buffer_t* grid = nullptr;
      const char* sym = nullptr;
      if (ti.type == 18) {
        if (!b_iq3xxs_grid) b_iq3xxs_grid = upload_new_vram(kIq3xxsGridU32, sizeof(kIq3xxsGridU32));
        grid = b_iq3xxs_grid; sym = "gemv_iq3_xxs_dp4a";
      } else if (ti.type == 21) {
        if (!b_iq3s_grid) b_iq3s_grid = upload_new_vram(kIq3sGridU32, sizeof(kIq3sGridU32));
        grid = b_iq3s_grid; sym = "gemv_iq3_s_dp4a";
      } else {
        if (!b_iq2s_grid) b_iq2s_grid = upload_new_vram(kIq2sGridU32, sizeof(kIq2sGridU32));
        grid = b_iq2s_grid; sym = "gemv_iq2_s_dp4a";
      }
      c << "config.def @diq.rows = " << rows << " : index\nconfig.def @diq.bpr = " << (cols / 256) << " : index\n";
      if (fast) push(list, get_kernel(fast->mod, fast_gemv_cfg(rows, cols), fast->sym), {wb, grid, x_q8, y});
      else push(list, get_kernel("dense_gemvs_iq.loom", c.str(), sym), {wb, grid, x_q8, y});
    } else {
      std::fprintf(stderr, "FATAL [DT] unsupported dense tensor type %u for %s\n", ti.type, ti.name.c_str());
      std::exit(1);
    }
  }

  void build_rope_table(std::vector<float>& out, float base, float scale,
                        const std::string& scaling_type = "", uint32_t orig_ctx_len = 0,
                        const float* rope_factors = nullptr,
                        uint32_t hd_override = 0, uint32_t rot_dim = 0,
                        uint32_t rope_factors_len = 0,
                        float attn_factor = 0.0f, uint32_t model_ctx_len_val = 0,
                        bool proportional_partial_rope = true) const {
    uint32_t hd = hd_override ? hd_override : cfg.head_dim;
    DenseConfig::compute_rope_cos_sin(out, cfg.max_seq, hd, base, scale, scaling_type, orig_ctx_len,
                                      rope_factors, rot_dim, rope_factors_len,
                                      attn_factor, model_ctx_len_val, proportional_partial_rope);
  }

  void init(hrx_hal_runtime_t* runtime,
            const std::string& kdir,
            const DenseConfig& c,
            const std::unordered_map<std::string, DenseTensorDesc>& tensors,
            FILE* fp,
            uint64_t fsz,
            uint64_t doff,
            uint64_t budget_bytes,
            const std::string& offload_mode,
            FILE* log_fp) {
    rt = runtime;
    kernel_dir = kdir;
    cfg = c;
    tmeta = tensors;
    DenseConfig::split_fused_qkv_and_ffn_tmeta(cfg, tmeta);
    model_fp = fp;
    model_file_size = fsz;
    data_offset = doff;
    vram_budget_bytes = budget_bytes;
    offload_policy = offload_mode;

    // Detect tied embedding
    if (tmeta.find("output.weight") == tmeta.end()) {
      if (tmeta.find("token_embd.weight") == tmeta.end()) {
        std::fprintf(stderr, "FATAL [DT] neither output.weight nor token_embd.weight found\n");
        std::exit(1);
      }
      tied_output = true;
      lm_head_name = "token_embd.weight";
    } else {
      tied_output = false;
      lm_head_name = "output.weight";
    }

    // Build IQ4_XS pair LUT
    uint16_t pair_lut[256];
    for (int hi = 0; hi < 16; ++hi) {
      for (int lo = 0; lo < 16; ++lo) {
        pair_lut[lo | (hi << 4)] = (uint16_t)(uint8_t)kValuesIq4nlI8[lo] |
                                   ((uint16_t)(uint8_t)kValuesIq4nlI8[hi] << 8);
      }
    }
    b_iq4xs_pair = upload_new_vram(pair_lut, sizeof(pair_lut));

    // Allocate scratch buffers
    b_x = alloc_vram((size_t)cfg.n_embd * 4, false);
    b_xn = alloc_vram((size_t)cfg.n_embd * 4, false);
    b_q8_embd = alloc_vram(((size_t)cfg.n_embd / 32) * 36, false);
    uint32_t m_qdim = cfg.max_q_dim();
    uint32_t m_kvdim = cfg.max_kv_dim();
    uint32_t m_hd = cfg.max_head_dim();
    b_q8_qdim = alloc_vram(((size_t)m_qdim / 32) * 36, false);
    b_q8_ff = alloc_vram(((size_t)cfg.n_ff / 32) * 36, false);
    b_q = alloc_vram((size_t)m_qdim * 4, false);
    b_k = alloc_vram((size_t)m_kvdim * 4, false);
    b_v = alloc_vram((size_t)m_kvdim * 4, false);
    if (cfg.shared_kv_layers > 0) {
      b_kv_discard = alloc_vram(std::max<size_t>((size_t)m_kvdim * 4ULL, 256ULL), false);
    }
    has_attn_gate = (tmeta.find("blk.0.attn_gate.weight") != tmeta.end());
    has_ple = (cfg.is_gemma4() && cfg.ple_dim > 0 &&
               tmeta.find("per_layer_token_embd.weight") != tmeta.end() &&
               tmeta.find("per_layer_model_proj.weight") != tmeta.end() &&
               tmeta.find("per_layer_proj_norm.weight") != tmeta.end());
    if (has_ple) {
      size_t ple_tot = (size_t)cfg.n_layer * (size_t)cfg.ple_dim;
      b_ple_tok = alloc_vram(ple_tot * 4ULL, true);
      b_ple_proj = alloc_vram(ple_tot * 4ULL, false);
      b_ple_in = alloc_vram(ple_tot * 4ULL, false);
      b_ple_gate = alloc_vram((size_t)cfg.ple_dim * 4ULL, false);
      b_ple_q8 = alloc_vram(((size_t)cfg.ple_dim / 32ULL) * 36ULL, false);
      float pple[4] = {cfg.rms_eps, 1.0f / std::sqrt((float)cfg.n_embd), 0.7071067811865475f, 0.0f};
      b_params_ple = upload_new_vram(pple, sizeof(pple));
      layer_ple_idx.resize(cfg.n_layer, nullptr);
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        int32_t li = (int32_t)l;
        layer_ple_idx[l] = upload_new_vram(&li, sizeof(li));
      }
      if (log_fp) std::fprintf(log_fp, "[DT] gemma4 PLE active: ple_dim=%u (host row lookup + GPU gate/proj)\n", cfg.ple_dim);
      const auto& t_ple_emb = tmeta.at("per_layer_token_embd.weight");
      size_t ple_tot_elems = (size_t)cfg.n_layer * (size_t)cfg.ple_dim;
      if (dt_row_bytes(t_ple_emb.type, ple_tot_elems, ple_row_bytes)) {
        uint64_t ple_file_off = data_offset + t_ple_emb.offset;
        uint64_t ple_end_off = ple_file_off + t_ple_emb.nbytes;
#ifdef _WIN32
        SYSTEM_INFO si; GetSystemInfo(&si);
        uint64_t gran = (uint64_t)(si.dwAllocationGranularity ? si.dwAllocationGranularity : 65536u);
        uint64_t map_off = (ple_file_off / gran) * gran;
        size_t map_len = (size_t)(ple_end_off - map_off);
        HANDLE fh = (HANDLE)_get_osfhandle(_fileno(model_fp));
        if (fh != INVALID_HANDLE_VALUE && map_len > 0 && ple_end_off <= model_file_size) {
          HANDLE hm = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
          if (hm) {
            void* p = MapViewOfFile(hm, FILE_MAP_READ, (DWORD)(map_off >> 32), (DWORD)(map_off & 0xFFFFFFFFULL), map_len);
            if (p) {
              ple_mmap_obj = (void*)hm;
              ple_mmap_base = (const uint8_t*)p;
              ple_mmap_data = ple_mmap_base + (size_t)(ple_file_off - map_off);
              ple_mmap_len = map_len;
            } else {
              CloseHandle(hm);
            }
          }
        }
#else
        uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
        uint64_t map_off = (ple_file_off / page) * page;
        size_t map_len = (size_t)(ple_end_off - map_off);
        if (map_len > 0 && ple_end_off <= model_file_size) {
          void* p = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fileno(model_fp), (off_t)map_off);
          if (p != MAP_FAILED) {
            ple_mmap_base = (const uint8_t*)p;
            ple_mmap_data = ple_mmap_base + (size_t)(ple_file_off - map_off);
            ple_mmap_len = map_len;
          }
        }
#endif
        pf_ple_q5k_mode = (t_ple_emb.type == 13 && cfg.ple_dim == 256 && env_flag("STRATA_HRX_PLE_Q5K", true));
        if (log_fp) {
          std::fprintf(log_fp, "[DT] gemma4 PLE accel: mmap=%d pf_q5k_fused=%d row_bytes=%llu\n",
                       ple_mmap_data ? 1 : 0, pf_ple_q5k_mode ? 1 : 0, (unsigned long long)ple_row_bytes);
        }
      }
    }
    b_attn_out = alloc_vram((size_t)m_qdim * 4, false);
    if (has_attn_gate) b_attn_gate = alloc_vram((size_t)m_qdim * 4, false);
    b_proj_out = alloc_vram((size_t)cfg.n_embd * 4, false);
    b_ff_gate = alloc_vram((size_t)cfg.n_ff * 4, false);
    b_ff_up = alloc_vram((size_t)cfg.n_ff * 4, false);
    has_moe = cfg.is_moe();
    if (!has_moe) {
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        if (layer_is_moe_meta(l)) { has_moe = true; break; }
      }
    }
    if (has_moe) {
      uint32_t k_used = std::max<uint32_t>(1u, cfg.n_expert_used);
      uint32_t m_ff = cfg.eff_moe_ff();
      b_moe_ids = alloc_vram((size_t)k_used * 4ULL, false);
      b_moe_wts = alloc_vram((size_t)k_used * 4ULL, false);
      b_moe_gate = alloc_vram((size_t)k_used * (size_t)m_ff * 4ULL, false);
      b_moe_up = alloc_vram((size_t)k_used * (size_t)m_ff * 4ULL, false);
      b_moe_inter = alloc_vram((size_t)k_used * (size_t)m_ff * 4ULL, false);
      b_moe_q8 = alloc_vram((size_t)k_used * ((size_t)m_ff / 32ULL) * 36ULL, false);
      int32_t m1[4] = {1, 0, 0, 0};
      b_moe_meta_1 = upload_new_vram(m1, sizeof(m1));
      int32_t z_ctr = 0;
      b_moe_router_cta_ctr = upload_new_vram(&z_ctr, sizeof(z_ctr));
      b_moe_dn_cta_ctr = upload_new_vram(&z_ctr, sizeof(z_ctr));
      size_t dn_gx_max = std::max<size_t>(1u, ((size_t)cfg.n_embd + 3u) / 4u);
      b_moe_dn_ss_part = alloc_vram(dn_gx_max * sizeof(float), false);
      std::vector<float> z_router(std::max<uint32_t>(1u, cfg.n_expert), 0.0f);
      b_moe_zero_router = upload_new_vram(z_router.data(), z_router.size() * sizeof(float));
      if (log_fp) {
        std::fprintf(log_fp, "[DT] MoE active: n_expert=%u n_expert_used=%u n_ff_exp=%u norm_top_k_prob=%d\n",
                     cfg.n_expert, cfg.n_expert_used, m_ff, cfg.norm_top_k_prob ? 1 : 0);
      }
    }
    b_logits = alloc_vram((size_t)cfg.vocab_size * 4, false);
    b_arg_val = alloc_vram(256 * 4, false);
    b_arg_idx = alloc_vram(256 * 4, false);
    b_out_id = alloc_vram(4, false);
    b_pos = alloc_vram(4, true);
    dec_kv_split = (kv_type == KV_F16 || kv_type == KV_Q8_0 || kv_type == KV_Q4_0 || kv_type == KV_FP8 || kv_type == KV_Q4ROT) ? decode_kv_split_for(cfg.n_head, cfg.max_seq) : 1;
    if (dec_kv_split > 1) {
      b_kv_part = alloc_vram((size_t)cfg.n_head * (size_t)dec_kv_split * ((size_t)m_hd + 2ULL) * 4ULL, false);
    }
    if (log_fp) {
      std::fprintf(log_fp, "[DT] decode opt: kv_split=%d ffn_gu_fused=%d gqa_q8=%d gu_q8=%d fast_gemv=%d skip=[%s]\n",
                   dec_kv_split, use_ffn_gu_fused() ? 1 : 0,
                   use_gqa_combine_q8() ? 1 : 0, use_ffn_gu_q8() ? 1 : 0, fast_gemv_enabled() ? 1 : 0, fast_gemv_skip().c_str());
      const std::string unknown = fast_gemv_unknown_skip(fast_gemv_skip());
      if (!unknown.empty()) std::fprintf(log_fp, "[DT] WARNING: STRATA_HRX_FAST_GEMV_SKIP has unknown kernel names: %s\n", unknown.c_str());
    }

    // Precompute RoPE tables (Global + SWA if Gemma 2/3, plus optional LongRoPE factors for Phi-3/Phi-4)
    float eff_rope_scale = cfg.effective_rope_scale();
    std::vector<float> rope_factors_buf;
    const float* rope_factors_ptr = nullptr;
    {
      const bool prefer_long = (cfg.rope_orig_ctx_len > 0 && (uint32_t)cfg.max_seq > cfg.rope_orig_ctx_len);
      const char* cand[2] = {
          prefer_long ? "rope_factors_long.weight" : "rope_factors_short.weight",
          prefer_long ? "rope_factors_short.weight" : "rope_factors_long.weight"
      };
      const uint32_t expected_rot_pairs =
          (cfg.rope_dim_count > 0 && cfg.rope_dim_count < cfg.head_dim) ? (cfg.rope_dim_count / 2) : (cfg.head_dim / 2);
      for (const char* cname : cand) {
        auto it = tmeta.find(cname);
        if (it != tmeta.end() && !it->second.dims.empty() &&
            (it->second.dims[0] == expected_rot_pairs || it->second.dims[0] == cfg.head_dim / 2)) {
          uint32_t n_fac = (uint32_t)it->second.dims[0];
          std::vector<uint8_t> raw;
          if (read_tensor_bytes(it->second, raw)) {
            rope_factors_buf.resize(n_fac);
            if (decode_quant_row_f32(it->second.type, raw.data(), raw.size(), n_fac, rope_factors_buf.data())) {
              rope_factors_ptr = rope_factors_buf.data();
              if (log_fp) std::fprintf(log_fp, "[DT] LongRoPE active: loaded %s (%u freqs)\n", cname, n_fac);
              break;
            }
          }
        }
      }
    }
    bool rope_freqs_loaded = false;
    if (rope_factors_ptr == nullptr) {
      auto it = tmeta.find("rope_freqs.weight");
      if (it != tmeta.end() && !it->second.dims.empty()) {
        const uint32_t expected_rot_pairs =
            (cfg.rope_dim_count > 0 && cfg.rope_dim_count < cfg.head_dim) ? (cfg.rope_dim_count / 2) : (cfg.head_dim / 2);
        if (it->second.dims[0] == expected_rot_pairs || it->second.dims[0] == cfg.head_dim / 2) {
          uint32_t n_fac = (uint32_t)it->second.dims[0];
          std::vector<uint8_t> raw;
          if (read_tensor_bytes(it->second, raw)) {
            rope_factors_buf.resize(n_fac);
            if (decode_quant_row_f32(it->second.type, raw.data(), raw.size(), n_fac, rope_factors_buf.data())) {
              rope_factors_ptr = rope_factors_buf.data();
              rope_freqs_loaded = true;
              if (log_fp) std::fprintf(log_fp, "[DT] Llama 3.1+ rope_freqs.weight active (%u freqs)\n", n_fac);
            }
          }
        }
        if (!rope_freqs_loaded) {
          std::fprintf(stderr, "WARN [DT] failed to load rope_freqs.weight (dims[0]=%llu, expected=%u); using unscaled RoPE\n",
                       (unsigned long long)it->second.dims[0], expected_rot_pairs);
        }
      }
    }
    if (!cfg.rope_scaling_type.empty() && cfg.rope_scaling_type != "linear" && cfg.rope_scaling_type != "none" &&
        cfg.rope_scaling_type != "yarn" && cfg.rope_scaling_type != "longrope" && !rope_freqs_loaded) {
      if (log_fp) {
        std::fprintf(log_fp, "[WARN] [DT] non-linear rope.scaling.type='%s' (factor=%.2f); skipping linear scaling division.\n",
                     cfg.rope_scaling_type.c_str(), cfg.rope_scaling_factor);
      }
    }
    if (cfg.rope_scaling_type == "longrope" && rope_factors_ptr == nullptr) {
      std::fprintf(stderr, "WARN [DT] rope.scaling.type=longrope but no rope_factors tensor found; falling back to linear scaling\n");
    }
    std::vector<float> cs_g, cs_s;
    const bool prop_partial_g = cfg.is_gemma4();
    const float eff_attn_factor = (rope_freqs_loaded && cfg.rope_attn_factor <= 0.0f) ? 1.0f : cfg.rope_attn_factor;
    build_rope_table(cs_g, cfg.rope_freq_base, eff_rope_scale, cfg.rope_scaling_type, cfg.rope_orig_ctx_len, rope_factors_ptr,
                     cfg.head_dim, cfg.rope_dim_count, (uint32_t)rope_factors_buf.size(),
                     eff_attn_factor, cfg.model_ctx_len, prop_partial_g);
    b_cos_sin_global = upload_new_vram(cs_g.data(), cs_g.size() * sizeof(float));
    if (cfg.is_gemma4()) {
      uint32_t swa_hd = cfg.head_dim_swa > 0 ? cfg.head_dim_swa : cfg.head_dim;
      float swa_base = cfg.rope_freq_base_swa > 0.0f ? cfg.rope_freq_base_swa : 10000.0f;
      build_rope_table(cs_s, swa_base, 1.0f, "", 0, nullptr, swa_hd, cfg.rope_dim_count_swa);
      b_cos_sin_swa = upload_new_vram(cs_s.data(), cs_s.size() * sizeof(float));
    } else if (cfg.is_gemma3() || cfg.is_gemma2()) {
      build_rope_table(cs_s, 10000.0f, 1.0f);
      b_cos_sin_swa = upload_new_vram(cs_s.data(), cs_s.size() * sizeof(float));
    } else {
      b_cos_sin_swa = b_cos_sin_global;
    }

    // Parameter small buffers (matches @kernels dense_transformer_ops.loom contract)
    // norm params: [eps, 0, 0, 0]
    float pn[4] = {cfg.rms_eps, cfg.rms_eps, 0.0f, 0.0f};
    b_params_norm = upload_new_vram(pn, sizeof(pn));
    float ppn[4] = {cfg.eff_post_norm_eps(), cfg.eff_post_norm_eps(), 0.0f, 0.0f};
    b_params_post_norm = upload_new_vram(ppn, sizeof(ppn));
    float ppnp[4] = {cfg.eff_post_norm_eps(), cfg.rms_eps, 0.0f, 0.0f};
    b_params_post_pre_norm = upload_new_vram(ppnp, sizeof(ppnp));

    auto make_attn_params = [&](int swa_win) {
      float pa[4] = {};
      pa[0] = cfg.attn_scale();
      pa[1] = cfg.attn_softcap;
      uint32_t sw = (uint32_t)(swa_win > 0 ? swa_win : 0);
      std::memcpy(&pa[2], &sw, 4);
      return upload_new_vram(pa, sizeof(pa));
    };
    b_params_attn_global = make_attn_params(0);
    b_params_attn_swa = make_attn_params(cfg.swa_window);

    const uint32_t global_r_stride = cfg.layer_rope_stride(0);
    auto make_qk_flags = [&](int use_qk, int rope_mode) {
      uint32_t fl[4] = {
          (uint32_t)use_qk,
          (uint32_t)rope_mode,
          f32_to_bits(cfg.rms_eps),
          global_r_stride
      };
      return upload_new_vram(fl, sizeof(fl));
    };
    b_params_qknorm_on = make_qk_flags(1, cfg.use_rope_neox() ? 1 : 0);
    b_params_qknorm_off = make_qk_flags(0, cfg.use_rope_neox() ? 1 : 0);
    // For rope_mode-aware kernels: 0=Normal(2i,2i+1), 1=NeoX half-split, 2=NoPE
    b_params_qknorm_on_normal = make_qk_flags(1, 0);
    b_params_qknorm_on_nope = make_qk_flags(1, 2);
    b_params_qknorm_off_normal = make_qk_flags(0, 0);

    float psf[4] = {cfg.final_softcap, 0.0f, 0.0f, 0.0f};
    b_params_softcap_final = upload_new_vram(psf, sizeof(psf));
    float pls[4] = {cfg.logit_scale, cfg.final_softcap, 0.0f, 0.0f};
    b_params_logit_scale_softcap = upload_new_vram(pls, sizeof(pls));
    float prs[4] = {cfg.residual_scale, cfg.rms_eps, 0.0f, 0.0f};
    b_params_res_scale = upload_new_vram(prs, sizeof(prs));

    // Load always-resident small weights (output_norm, per-layer norms, KV caches, LM head)
    double t0 = now_ms();
    std::vector<uint8_t> chunk(64ULL * 1024 * 1024);

    auto upload_small_required = [&](const std::string& name) -> hrx_hal_buffer_t* {
      auto it = tmeta.find(name);
      if (it == tmeta.end()) {
        std::fprintf(stderr, "FATAL [DT] missing tensor: %s\n", name.c_str());
        std::exit(1);
      }
      hrx_hal_buffer_t* b = alloc_vram((size_t)it->second.nbytes, false);
      if (!upload_tensor_to_buf(it->second, b, chunk)) {
        std::fprintf(stderr, "FATAL [DT] failed reading %s\n", name.c_str());
        std::exit(1);
      }
      return b;
    };
    auto upload_small_opt = [&](const std::string& name) -> hrx_hal_buffer_t* {
      auto it = tmeta.find(name);
      if (it == tmeta.end()) return nullptr;
      hrx_hal_buffer_t* b = alloc_vram((size_t)it->second.nbytes, false);
      if (!upload_tensor_to_buf(it->second, b, chunk)) {
        std::fprintf(stderr, "FATAL [DT] failed reading %s\n", name.c_str());
        std::exit(1);
      }
      return b;
    };
    auto upload_small_f32_opt = [&](const std::string& name, uint32_t n_rows, uint32_t cols) -> hrx_hal_buffer_t* {
      auto it = tmeta.find(name);
      if (it == tmeta.end()) return nullptr;
      const auto& tm = it->second;
      if (tm.type == 0) return upload_small_opt(name);
      std::vector<uint8_t> raw_t;
      if (!read_tensor_bytes(tm, raw_t)) {
        std::fprintf(stderr, "FATAL [DT] failed reading %s\n", name.c_str());
        std::exit(1);
      }
      uint32_t nr = std::max<uint32_t>(1u, n_rows);
      size_t row_bytes = raw_t.size() / nr;
      std::vector<float> f32((size_t)nr * (size_t)cols, 0.0f);
      for (uint32_t r = 0; r < nr; ++r) {
        if (!decode_quant_row_f32(tm.type, raw_t.data() + (size_t)r * row_bytes, row_bytes,
                                  cols, f32.data() + (size_t)r * (size_t)cols)) {
          std::fprintf(stderr, "FATAL [DT] unsupported small tensor type=%u for %s\n", tm.type, name.c_str());
          std::exit(1);
        }
      }
      return upload_new_vram(f32.data(), f32.size() * sizeof(float));
    };

    b_output_norm = upload_small_required("output_norm.weight");
    b_lm_head = upload_small_required(lm_head_name);
    if (has_ple) {
      b_ple_model_proj = upload_small_required("per_layer_model_proj.weight");
      b_ple_proj_norm = upload_small_required("per_layer_proj_norm.weight");
    }

    // Pre-compute per-layer matrix sizes for KV-first GTT eviction planning
    uint64_t max_q = 0, max_k = 0, max_v = 0, max_o = 0, max_gate = 0, max_g = 0, max_u = 0, max_d = 0;
    uint64_t all_layers_bytes = 0;
    uint64_t small_norms_bytes = 0;
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      auto add_opt_sz = [&](const std::string& nm) {
        auto it = tmeta.find(nm);
        if (it != tmeta.end()) small_norms_bytes += it->second.nbytes;
      };
      add_opt_sz(pfx + "attn_norm.weight");
      add_opt_sz(pfx + "post_attention_norm.weight");
      add_opt_sz(pfx + "ffn_norm.weight");
      add_opt_sz(pfx + "post_ffw_norm.weight");
      add_opt_sz(pfx + "attn_q_norm.weight");
      add_opt_sz(pfx + "attn_k_norm.weight");
      add_opt_sz(pfx + "attn_q.bias");
      add_opt_sz(pfx + "attn_k.bias");
      add_opt_sz(pfx + "attn_v.bias");
      add_opt_sz(pfx + "attn_output.bias");
      add_opt_sz(pfx + "attn_sinks.weight");
      add_opt_sz(pfx + "layer_output_scale.weight");
      add_opt_sz(pfx + "ffn_gate_inp.weight");
      add_opt_sz(pfx + "ffn_gate_inp.bias");
      add_opt_sz(pfx + "ffn_gate_exps.bias");
      add_opt_sz(pfx + "ffn_up_exps.bias");
      add_opt_sz(pfx + "ffn_down_exps.bias");

      const auto& tq = tmeta.at(pfx + "attn_q.weight");
      auto itk = tmeta.find(pfx + "attn_k.weight");
      auto itv = tmeta.find(pfx + "attn_v.weight");
      uint64_t kb = (itk != tmeta.end()) ? itk->second.nbytes : 0ULL;
      uint64_t vb = (itv != tmeta.end()) ? itv->second.nbytes : 0ULL;
      const auto& to = tmeta.at(pfx + "attn_output.weight");
      std::string fg_nm, fu_nm, fd_nm;
      layer_ffn_names(l, fg_nm, fu_nm, fd_nm);
      const auto& tg = tmeta.at(fg_nm);
      const auto& tu = tmeta.at(fu_nm);
      const auto& td = tmeta.at(fd_nm);
      uint64_t gate_b = 0;
      if (has_attn_gate) {
        gate_b = tmeta.at(pfx + "attn_gate.weight").nbytes;
        max_gate = std::max(max_gate, gate_b);
      }
      all_layers_bytes += tq.nbytes + kb + vb + to.nbytes + gate_b + tg.nbytes + tu.nbytes + td.nbytes;
      max_q = std::max(max_q, tq.nbytes);
      max_k = std::max(max_k, kb);
      max_v = std::max(max_v, vb);
      max_o = std::max(max_o, to.nbytes);
      max_g = std::max(max_g, tg.nbytes);
      max_u = std::max(max_u, tu.nbytes);
      max_d = std::max(max_d, td.nbytes);
    }

    // Plan KV cache layout: SWA ring buffer capacity + KV-first GTT offload (per-layer kv_dim + shared KV)
    layer_kv_cap.assign(cfg.n_layer, cfg.max_seq);
    layer_kv_loc.assign(cfg.n_layer, LOC_VRAM);
    std::vector<uint64_t> layer_kv_bytes(cfg.n_layer, 0);
    std::vector<size_t> layer_row_b(cfg.n_layer, 0);
    uint64_t total_kv_bytes = 0;
    kv_swa_ring_cap = 0;
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      int donor = cfg.layer_kv_donor((int)l);
      if (donor >= 0) {
        layer_kv_cap[l] = layer_kv_cap[(size_t)donor];
        layer_row_b[l] = layer_row_b[(size_t)donor];
        layer_kv_bytes[l] = 0;
        continue;
      }
      uint32_t l_hd = cfg.layer_head_dim((int)l);
      uint32_t l_kvdim = cfg.layer_kv_dim((int)l);
      if (!kv_type_supports_head_dim(kv_type, l_hd)) {
        std::fprintf(stderr, "FATAL [DT] kv_type=%s requires head_dim multiple of %u (layer %u head_dim=%u)\n",
                     kv_type_name(kv_type), (kv_type == KV_Q4ROT) ? 128u : 32u, l, l_hd);
        std::exit(1);
      }
      if (kv_type != KV_F32 && l_hd > 512 && hrx_hal_runtime_is_gfx12(rt) != 0) {
        std::fprintf(stderr, "FATAL [DT] kv_type=%s on Wave32 currently supports head_dim<=512 (layer %u head_dim=%u; use --kv-type f32)\n", kv_type_name(kv_type), l, l_hd);
        std::exit(1);
      }
      size_t rb = kv_row_bytes(layer_kv_type(l), l_kvdim);
      if (rb == 0) {
        std::fprintf(stderr, "FATAL [DT] invalid kv_type=%s for layer %u kv_dim=%u\n", kv_type_name(kv_type), l, l_kvdim);
        std::exit(1);
      }
      layer_row_b[l] = rb;
      int swa_w = cfg.layer_swa_window((int)l);
      const char* cap_env = std::getenv("STRATA_HRX_SWA_CAP");
      int cap = kv_allow_swa_ring ? compute_kv_cap(cfg.max_seq, swa_w, kv_chunk_hint, /*pow2=*/false, cap_env ? std::atoi(cap_env) : 0) : cfg.max_seq;
      layer_kv_cap[l] = cap;
      if (swa_w > 0 && cap < cfg.max_seq) {
        kv_swa_ring_cap = (kv_swa_ring_cap == 0) ? cap : std::min(kv_swa_ring_cap, cap);
      }
      uint64_t lb = (uint64_t)cap * (uint64_t)rb * 2ULL; // K + V
      layer_kv_bytes[l] = lb;
      total_kv_bytes += lb;
    }

    kv_vram_bytes = 0;
    kv_gtt_bytes = 0;
    kv_layers_vram = 0;
    kv_layers_gtt = 0;

    layers.resize(cfg.n_layer);
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      auto& lw = layers[l];
      lw.attn_norm = cfg.is_olmo2() ? upload_small_opt(pfx + "attn_norm.weight") : upload_small_required(pfx + "attn_norm.weight");
      lw.post_attn_norm = upload_small_opt(pfx + "post_attention_norm.weight");
      lw.ffn_norm = (cfg.is_olmo2() || cfg.is_gpt_oss()) ? upload_small_opt(pfx + "ffn_norm.weight") : upload_small_required(pfx + "ffn_norm.weight");
      if (cfg.is_gpt_oss() && !lw.ffn_norm && lw.post_attn_norm) {
        lw.ffn_norm = lw.post_attn_norm;
        lw.post_attn_norm = nullptr;
      }
      lw.post_ffn_norm = upload_small_opt(pfx + "post_ffw_norm.weight");
      lw.q_norm = upload_small_opt(pfx + "attn_q_norm.weight");
      lw.k_norm = upload_small_opt(pfx + "attn_k_norm.weight");
      lw.layer_output_scale = upload_small_opt(pfx + "layer_output_scale.weight");
      if (has_ple) {
        lw.ple_inp_gate = upload_small_opt(pfx + "inp_gate.weight");
        lw.ple_proj = upload_small_opt(pfx + "proj.weight");
        lw.ple_post_norm = upload_small_opt(pfx + "post_norm.weight");
      }
      lw.kv_donor = cfg.layer_kv_donor((int)l);
      lw.k_eq_v = (lw.kv_donor < 0 && tmeta.find(pfx + "attn_v.weight") == tmeta.end());
      uint32_t l_hd = cfg.layer_head_dim((int)l);
      uint32_t l_qdim = cfg.layer_q_dim((int)l);
      if (lw.q_norm && lw.k_norm) {
        const auto& tqn = tmeta.at(pfx + "attn_q_norm.weight");
        if (!tqn.dims.empty() && tqn.dims[0] == l_qdim && l_qdim != l_hd) {
          lw.qk_norm_whole = true;
        }
      }
      lw.bq = upload_small_f32_opt(pfx + "attn_q.bias", 1u, l_qdim);
      lw.bk = upload_small_f32_opt(pfx + "attn_k.bias", 1u, cfg.layer_kv_dim((int)l));
      lw.bv = upload_small_f32_opt(pfx + "attn_v.bias", 1u, cfg.layer_kv_dim((int)l));
      lw.bo = upload_small_f32_opt(pfx + "attn_output.bias", 1u, cfg.n_embd);
      lw.attn_sinks = upload_small_f32_opt(pfx + "attn_sinks.weight", 1u, cfg.n_head);
      if (lw.attn_sinks) {
        has_attn_sinks = true;
        if (kv_type == KV_Q4_0 || kv_type == KV_FP8 || kv_type == KV_Q4ROT) {
          std::fprintf(stderr, "FATAL [DT] --kv-type %s is not supported with attn_sinks models (use f32|f16|q8_0)\n", kv_type_name(kv_type));
          std::exit(1);
        }
      }
      lw.is_moe = layer_is_moe_meta(l);
      if (lw.is_moe) {
        std::string rname = pfx + "ffn_gate_inp.weight";
        const auto& tr = tmeta.at(rname);
        if (tr.type == 0) {
          lw.w_router = upload_small_required(rname);
        } else {
          std::vector<uint8_t> raw_r;
          if (!read_tensor_bytes(tr, raw_r)) {
            std::fprintf(stderr, "FATAL [DT] failed reading %s\n", rname.c_str());
            std::exit(1);
          }
          uint32_t ne = cfg.n_expert;
          size_t row_bytes = raw_r.size() / std::max<uint32_t>(1u, ne);
          std::vector<float> rf32((size_t)ne * (size_t)cfg.n_embd, 0.0f);
          for (uint32_t e = 0; e < ne; ++e) {
            if (!decode_quant_row_f32(tr.type, raw_r.data() + (size_t)e * row_bytes, row_bytes,
                                      cfg.n_embd, rf32.data() + (size_t)e * (size_t)cfg.n_embd)) {
              std::fprintf(stderr, "FATAL [DT] unsupported router quant type=%u for %s\n", tr.type, rname.c_str());
              std::exit(1);
            }
          }
          lw.w_router = upload_new_vram(rf32.data(), rf32.size() * sizeof(float));
        }
        uint32_t m_ff = cfg.eff_moe_ff();
        lw.b_router = upload_small_f32_opt(pfx + "ffn_gate_inp.bias", 1u, cfg.n_expert);
        lw.bg_exps = upload_small_f32_opt(pfx + "ffn_gate_exps.bias", cfg.n_expert, m_ff);
        lw.bu_exps = upload_small_f32_opt(pfx + "ffn_up_exps.bias", cfg.n_expert, m_ff);
        lw.bd_exps = upload_small_f32_opt(pfx + "ffn_down_exps.bias", cfg.n_expert, cfg.n_embd);
        if (cfg.use_swiglu_oai() && (!lw.bg_exps || !lw.bu_exps) && !b_moe_zero_exp_ff) {
          std::vector<float> z_ef((size_t)cfg.n_expert * (size_t)m_ff, 0.0f);
          b_moe_zero_exp_ff = upload_new_vram(z_ef.data(), z_ef.size() * sizeof(float));
        }
      }
    }
    // Build per-layer KV-ring aware flags5 and attn params4 buffers
    layer_qk_flags5.resize(cfg.n_layer, nullptr);
    layer_attn_params4.resize(cfg.n_layer, nullptr);
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      bool has_qk = (layers[l].q_norm != nullptr &&
                     (layers[l].k_norm != nullptr || layers[l].kv_donor >= 0) &&
                     !layers[l].qk_norm_whole);
      int rope_mode = cfg.layer_rope_mode((int)l);
      int swa_w = cfg.layer_swa_window((int)l);
      int kcap = layer_kv_cap[l];
      int wr_kcap = (layers[l].kv_donor >= 0) ? 1 : kcap;
      int32_t fl5[5] = {
          (has_qk ? 1 : 0) | ((layers[l].kv_donor < 0 && layers[l].k_eq_v) ? 2 : 0) |
              ((layers[l].kv_donor < 0 && (layers[l].k_eq_v || cfg.use_v_norm())) ? 4 : 0),
          rope_mode,
          (int32_t)f32_to_bits(cfg.rms_eps),
          (int32_t)cfg.layer_rope_stride((int)l),
          wr_kcap
      };
      layer_qk_flags5[l] = upload_new_vram(fl5, sizeof(fl5));
      float pa4[4] = {};
      pa4[0] = cfg.attn_scale();
      pa4[1] = cfg.attn_softcap;
      uint32_t sw_bits = (uint32_t)(swa_w > 0 ? swa_w : 0);
      uint32_t kc_bits = (uint32_t)(kcap > 0 ? kcap : cfg.max_seq);
      std::memcpy(&pa4[2], &sw_bits, 4);
      std::memcpy(&pa4[3], &kc_bits, 4);
      layer_attn_params4[l] = upload_new_vram(pa4, sizeof(pa4));
    }
    // Now place per-layer matrix weights (7 or 8 with attn_gate) according to VRAM budget & offload policy
    // With --kv-offload vram the KV cache is allocated behind the weights as well, so its share is set aside here.
    const uint64_t weight_budget_bytes = (kv_offload_mode == KV_OFFLOAD_VRAM && vram_budget_bytes > total_kv_bytes) ? vram_budget_bytes - total_kv_bytes : vram_budget_bytes;
    uint64_t stg_total_bytes = max_q + max_k + max_v + max_o + max_gate + max_g + max_u + max_d;
    uint64_t stg_reserve_bytes = (offload_policy == "staging" &&
                                  resident_vram_bytes + all_layers_bytes > weight_budget_bytes)
                                     ? stg_total_bytes
                                     : 0;

    auto find_opt_td = [&](const std::string& nm) -> const DenseTensorDesc* {
      auto it = tmeta.find(nm);
      return (it != tmeta.end()) ? &it->second : nullptr;
    };
    auto drop_layer_mats = [&](LayerWeights& lw, uint32_t l, bool is_vram) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      drop_buf(lw.wq, (size_t)tmeta.at(pfx + "attn_q.weight").nbytes, is_vram);
      if (auto* d = find_opt_td(pfx + "attn_k.weight")) drop_buf(lw.wk, (size_t)d->nbytes, is_vram);
      if (auto* d = find_opt_td(pfx + "attn_v.weight")) drop_buf(lw.wv, (size_t)d->nbytes, is_vram);
      drop_buf(lw.wo, (size_t)tmeta.at(pfx + "attn_output.weight").nbytes, is_vram);
      if (has_attn_gate) drop_buf(lw.wgate, (size_t)tmeta.at(pfx + "attn_gate.weight").nbytes, is_vram);
      std::string fg_nm, fu_nm, fd_nm;
      layer_ffn_names(l, fg_nm, fu_nm, fd_nm);
      drop_buf(lw.wg, (size_t)tmeta.at(fg_nm).nbytes, is_vram);
      drop_buf(lw.wu, (size_t)tmeta.at(fu_nm).nbytes, is_vram);
      drop_buf(lw.wd, (size_t)tmeta.at(fd_nm).nbytes, is_vram);
    };

    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      const auto& tq = tmeta.at(pfx + "attn_q.weight");
      const DenseTensorDesc* tk = (layers[l].kv_donor < 0) ? find_opt_td(pfx + "attn_k.weight") : nullptr;
      const DenseTensorDesc* tv = (layers[l].kv_donor < 0 && !layers[l].k_eq_v) ? find_opt_td(pfx + "attn_v.weight") : nullptr;
      const auto& to = tmeta.at(pfx + "attn_output.weight");
      const DenseTensorDesc* tgate = has_attn_gate ? &tmeta.at(pfx + "attn_gate.weight") : nullptr;
      std::string fg_nm, fu_nm, fd_nm;
      layer_ffn_names(l, fg_nm, fu_nm, fd_nm);
      const auto& tg = tmeta.at(fg_nm);
      const auto& tu = tmeta.at(fu_nm);
      const auto& td = tmeta.at(fd_nm);
      uint64_t layer_bytes = tq.nbytes + (tk ? tk->nbytes : 0) + (tv ? tv->nbytes : 0) + to.nbytes +
                             (tgate ? tgate->nbytes : 0) + tg.nbytes + tu.nbytes + td.nbytes;

      auto& lw = layers[l];
      bool fits_vram = (offload_policy == "none") ||
                       (resident_vram_bytes + stg_reserve_bytes + layer_bytes <= weight_budget_bytes);

      if (fits_vram) {
        bool allow_fail = (offload_policy != "none");
        lw.wq = alloc_vram((size_t)tq.nbytes, false, allow_fail);
        lw.wk = (lw.wq && tk) ? alloc_vram((size_t)tk->nbytes, false, allow_fail) : nullptr;
        bool k_ok = !tk || (lw.wk != nullptr);
        lw.wv = (lw.wq && k_ok && tv) ? alloc_vram((size_t)tv->nbytes, false, allow_fail) : nullptr;
        bool v_ok = !tv || (lw.wv != nullptr);
        lw.wo = (lw.wq && k_ok && v_ok) ? alloc_vram((size_t)to.nbytes, false, allow_fail) : nullptr;
        lw.wgate = (lw.wo && tgate) ? alloc_vram((size_t)tgate->nbytes, false, allow_fail) : nullptr;
        bool gate_ok = !tgate || (lw.wgate != nullptr);
        lw.wg = (lw.wo && gate_ok) ? alloc_vram((size_t)tg.nbytes, false, allow_fail) : nullptr;
        lw.wu = lw.wg ? alloc_vram((size_t)tu.nbytes, false, allow_fail) : nullptr;
        lw.wd = lw.wu ? alloc_vram((size_t)td.nbytes, false, allow_fail) : nullptr;
        if (lw.wq && k_ok && v_ok && lw.wo && gate_ok && lw.wg && lw.wu && lw.wd) {
          lw.loc = LOC_VRAM;
          upload_or_exit(tq, lw.wq, chunk);
          if (tk) upload_or_exit(*tk, lw.wk, chunk);
          if (tv) upload_or_exit(*tv, lw.wv, chunk);
          upload_or_exit(to, lw.wo, chunk);
          if (tgate) upload_or_exit(*tgate, lw.wgate, chunk);
          upload_or_exit(tg, lw.wg, chunk);
          upload_or_exit(tu, lw.wu, chunk);
          upload_or_exit(td, lw.wd, chunk);
          n_layers_vram++;
          n_tensors_vram += 5 + (tk ? 1 : 0) + (tv ? 1 : 0) + (tgate ? 1 : 0);
          continue;
        }
        drop_layer_mats(lw, l, true);
        fits_vram = false;
      }

      bool try_gtt = (offload_policy == "auto" || offload_policy == "gtt");
      if (try_gtt) {
        // Fine-grained per-tensor VRAM/GTT placement to eliminate tail VRAM waste.
        struct MatSlot {
          const DenseTensorDesc* desc;
          hrx_hal_buffer_t** dst;
          uint8_t is_attn;
        };
        std::vector<MatSlot> slots;
        slots.push_back({&tq, &lw.wq, 1});
        if (tk) slots.push_back({tk, &lw.wk, 1});
        if (tv) slots.push_back({tv, &lw.wv, 1});
        slots.push_back({&to, &lw.wo, 1});
        if (tgate) slots.push_back({tgate, &lw.wgate, 1});
        slots.push_back({&tg, &lw.wg, 0});
        slots.push_back({&tu, &lw.wu, 0});
        slots.push_back({&td, &lw.wd, 0});

        std::vector<uint64_t> m_sizes(slots.size());
        std::vector<uint8_t> m_attn(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
          m_sizes[i] = slots[i].desc->nbytes;
          m_attn[i] = slots[i].is_attn;
        }
        uint64_t used = resident_vram_bytes + stg_reserve_bytes;
        uint64_t avail_for_layer = (offload_policy == "auto" && weight_budget_bytes > used)
                                       ? (weight_budget_bytes - used)
                                       : 0ULL;
        std::vector<bool> want_vram = plan_tensor_vram_gtt(m_sizes, m_attn, avail_for_layer);
        std::vector<bool> got_vram(slots.size(), false);
        bool all_ok = true;
        int l_vram = 0, l_gtt = 0;
        for (size_t i = 0; i < slots.size(); ++i) {
          hrx_hal_buffer_t* b = nullptr;
          if (want_vram[i]) {
            b = alloc_vram((size_t)m_sizes[i], false, /*allow_fail=*/true);
            if (b) {
              got_vram[i] = true;
              l_vram++;
            }
          }
          if (!b) {
            b = alloc_gtt((size_t)m_sizes[i]);
            if (b) {
              got_vram[i] = false;
              l_gtt++;
            } else {
              all_ok = false;
              break;
            }
          }
          *(slots[i].dst) = b;
        }
        if (all_ok) {
          lw.loc = (l_gtt == 0) ? LOC_VRAM : LOC_GTT;
          for (size_t i = 0; i < slots.size(); ++i) {
            upload_or_exit(*slots[i].desc, *(slots[i].dst), chunk);
          }
          if (l_gtt == 0) {
            n_layers_vram++;
          } else {
            n_layers_gtt++;
            if (l_vram > 0) n_layers_partial_gtt++;
          }
          n_tensors_vram += l_vram;
          n_tensors_gtt += l_gtt;
          continue;
        }
        for (size_t i = 0; i < slots.size(); ++i) {
          drop_buf(*(slots[i].dst), (size_t)m_sizes[i], got_vram[i]);
        }
      }

      // Fallback: host RAM + 1-layer reusable DMA staging
      lw.loc = LOC_STAGING;
      lw.has_host_ram = read_tensor_bytes(tq, lw.hq) && (!tk || read_tensor_bytes(*tk, lw.hk)) &&
                        (!tv || read_tensor_bytes(*tv, lw.hv)) && read_tensor_bytes(to, lw.ho) &&
                        (!tgate || read_tensor_bytes(*tgate, lw.hgate)) &&
                        read_tensor_bytes(tg, lw.hg) && read_tensor_bytes(tu, lw.hu) &&
                        read_tensor_bytes(td, lw.hd);
      if (!lw.has_host_ram) {
        std::fprintf(stderr, "FATAL [DT] failed caching host staging weights for layer %u\n", l);
        std::exit(1);
      }
      offloaded_staging_bytes += layer_bytes;
      n_layers_staging++;
      stg_reserve_bytes = stg_total_bytes;
    }

    if (n_layers_staging > 0) {
      int req_slots = hrx_hal_runtime_has_distinct_transfer_queue(rt) ? 2 : 1;
      if (const char* es = std::getenv("STRATA_HRX_STG_SLOTS")) {
        int v = std::atoi(es);
        if (v == 1 || v == 2) req_slots = v;
      }
      if (n_layers_staging < 2) req_slots = 1;
      uint64_t need_stg_bytes = stg_total_bytes * (uint64_t)req_slots;
      // Ensure reusable staging buffers fit within weight_budget_bytes by evicting tail VRAM layers if needed.
      for (int ev = (int)cfg.n_layer - 1;
           ev >= 0 && offload_policy != "none" && resident_vram_bytes + need_stg_bytes > weight_budget_bytes;
           --ev) {
        auto& elw = layers[(uint32_t)ev];
        if (elw.loc != LOC_VRAM) continue;
        std::string epfx = "blk." + std::to_string(ev) + ".";
        const auto& eq = tmeta.at(epfx + "attn_q.weight");
        const DenseTensorDesc* ek = (elw.kv_donor < 0) ? find_opt_td(epfx + "attn_k.weight") : nullptr;
        const DenseTensorDesc* ev_t = (elw.kv_donor < 0 && !elw.k_eq_v) ? find_opt_td(epfx + "attn_v.weight") : nullptr;
        const auto& eo = tmeta.at(epfx + "attn_output.weight");
        const DenseTensorDesc* egate = has_attn_gate ? &tmeta.at(epfx + "attn_gate.weight") : nullptr;
        std::string efg_nm, efu_nm, efd_nm;
        layer_ffn_names((uint32_t)ev, efg_nm, efu_nm, efd_nm);
        const auto& eg = tmeta.at(efg_nm);
        const auto& eu = tmeta.at(efu_nm);
        const auto& ed = tmeta.at(efd_nm);
        uint64_t el_bytes = eq.nbytes + (ek ? ek->nbytes : 0) + (ev_t ? ev_t->nbytes : 0) + eo.nbytes +
                            (egate ? egate->nbytes : 0) + eg.nbytes + eu.nbytes + ed.nbytes;
        drop_layer_mats(elw, (uint32_t)ev, true);
        n_layers_vram--;
        n_tensors_vram -= (5 + (ek ? 1 : 0) + (ev_t ? 1 : 0) + (egate ? 1 : 0));
        elw.loc = LOC_STAGING;
        elw.has_host_ram = read_tensor_bytes(eq, elw.hq) && (!ek || read_tensor_bytes(*ek, elw.hk)) &&
                           (!ev_t || read_tensor_bytes(*ev_t, elw.hv)) && read_tensor_bytes(eo, elw.ho) &&
                           (!egate || read_tensor_bytes(*egate, elw.hgate)) &&
                           read_tensor_bytes(eg, elw.hg) && read_tensor_bytes(eu, elw.hu) &&
                           read_tensor_bytes(ed, elw.hd);
        if (!elw.has_host_ram) {
          std::fprintf(stderr, "FATAL [DT] failed evicting layer %d to host staging for staging buffer reserve\n", ev);
          std::exit(1);
        }
        offloaded_staging_bytes += el_bytes;
        n_layers_staging++;
      }
      auto alloc_slot = [&](StagingSlot& sl, bool allow_fail) -> bool {
        sl.q = alloc_vram((size_t)max_q, false, allow_fail); if (!sl.q) return false;
        if (max_k > 0) { sl.k = alloc_vram((size_t)max_k, false, allow_fail); if (!sl.k) return false; }
        if (max_v > 0) { sl.v = alloc_vram((size_t)max_v, false, allow_fail); if (!sl.v) return false; }
        sl.o = alloc_vram((size_t)max_o, false, allow_fail); if (!sl.o) return false;
        if (has_attn_gate) { sl.gate = alloc_vram((size_t)max_gate, false, allow_fail); if (!sl.gate) return false; }
        sl.g = alloc_vram((size_t)max_g, false, allow_fail); if (!sl.g) return false;
        sl.u = alloc_vram((size_t)max_u, false, allow_fail); if (!sl.u) return false;
        sl.d = alloc_vram((size_t)max_d, false, allow_fail); if (!sl.d) return false;
        return true;
      };
      alloc_slot(stg_slots[0], false);
      n_stg_slots = 1;
      if (req_slots == 2 && resident_vram_bytes + stg_total_bytes <= weight_budget_bytes) {
        if (alloc_slot(stg_slots[1], true)) {
          n_stg_slots = 2;
        }
      }
      stg_q = stg_slots[0].q; stg_k = stg_slots[0].k; stg_v = stg_slots[0].v; stg_o = stg_slots[0].o;
      stg_gate = stg_slots[0].gate; stg_g = stg_slots[0].g; stg_u = stg_slots[0].u; stg_d = stg_slots[0].d;
      if (log_fp) {
        std::fprintf(log_fp, "[STG] slots=%d (%.1f MiB/slot, distinct_transfer_queue=%d)\n",
                     n_stg_slots, stg_total_bytes / (1024.0 * 1024.0),
                     hrx_hal_runtime_has_distinct_transfer_queue(rt));
      }
    }

    place_kv_caches(layer_kv_bytes, layer_row_b);
    if (log_fp) {
      std::fprintf(log_fp,
                   "[KV] type=%s offload=%s swa_ring=%s global_cap=%d vram_mib=%.1f gtt_mib=%.1f (vram_layers=%d gtt_layers=%d)\n",
                   kv_type_name(kv_type), kv_offload_name(kv_offload_mode),
                   kv_swa_ring_cap > 0 ? std::to_string(kv_swa_ring_cap).c_str() : "off",
                   cfg.max_seq,
                   kv_vram_bytes / (1024.0 * 1024.0),
                   kv_gtt_bytes / (1024.0 * 1024.0),
                   kv_layers_vram, kv_layers_gtt);
    }

    total_upload_ms = now_ms() - t0;
    std::fprintf(log_fp,
                 "[VRAM] arch=%s budget=%.3f GiB, vram_resident=%.3f GiB, offloaded=%.3f GiB "
                 "(gtt=%.3f GiB [%d layers, partial=%d], staging=%.3f GiB [%d layers], "
                 "vram_layers=%d/%u, tensors=%d/%d vram, tied=%s)\n",
                 cfg.arch.c_str(),
                 vram_budget_bytes / (1024.0 * 1024.0 * 1024.0),
                 resident_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                 (offloaded_gtt_bytes + offloaded_staging_bytes) / (1024.0 * 1024.0 * 1024.0),
                 offloaded_gtt_bytes / (1024.0 * 1024.0 * 1024.0), n_layers_gtt, n_layers_partial_gtt,
                 offloaded_staging_bytes / (1024.0 * 1024.0 * 1024.0), n_layers_staging,
                 n_layers_vram, cfg.n_layer,
                 n_tensors_vram, n_tensors_vram + n_tensors_gtt,
                 tied_output ? "YES" : "NO");
  }

  // Which layers keep their KV cache in VRAM when only |room| bytes are left: global layers first (their cache grows with the
  // context and is read in full), then SWA layers, each in layer order. Layers with 0 bytes share another layer's cache.
  static std::vector<bool> plan_kv_vram(const std::vector<uint64_t>& bytes, const std::vector<bool>& global, uint64_t room) {
    std::vector<bool> in(bytes.size(), true);
    for (bool pass : {true, false}) {
      for (size_t l = 0; l < bytes.size(); ++l) {
        if (global[l] != pass || bytes[l] == 0) continue;
        in[l] = bytes[l] <= room;
        if (in[l]) room -= bytes[l];
      }
    }
    return in;
  }

  // Bytes the KV cache may take in VRAM now that every weight is placed. With |kv_use_free_vram| this is what the device really
  // has left, minus a prefill workspace and the margin resolve_prefill_chunk keeps; otherwise what is left of the budget.
  uint64_t kv_vram_room() const {
    if (kv_use_free_vram) {
      uint64_t tot = 0, avail = 0;
      char err[256] = {};
      if (hrx_hal_query_vram_info(rt, &tot, &avail, err, sizeof(err)) == 0 && avail > 0) {
        const uint64_t reserve = (uint64_t)kv_reserve_chunk * calc_pf_workspace_bytes_per_tok() + pf_ws_margin_bytes(false);
        return avail > reserve ? avail - reserve : 0;
      }
    }
    const uint64_t used = resident_vram_bytes + estimate_pf_workspace_bytes(cfg.n_embd, cfg.max_q_dim(), cfg.max_kv_dim(), cfg.n_ff, kv_chunk_hint);
    return vram_budget_bytes > used ? vram_budget_bytes - used : 0;
  }

  void place_kv_caches(const std::vector<uint64_t>& layer_kv_bytes, const std::vector<size_t>& layer_row_b) {
    if (kv_offload_mode == KV_OFFLOAD_GTT) {
      layer_kv_loc.assign(cfg.n_layer, LOC_GTT);
    } else if (kv_offload_mode == KV_OFFLOAD_AUTO) {
      std::vector<bool> global(cfg.n_layer);
      for (uint32_t l = 0; l < cfg.n_layer; ++l) global[l] = cfg.layer_is_global((int)l);
      const std::vector<bool> in = plan_kv_vram(layer_kv_bytes, global, kv_vram_room());
      for (uint32_t l = 0; l < cfg.n_layer; ++l) layer_kv_loc[l] = in[l] ? LOC_VRAM : LOC_GTT;
    }
    kv_vram_bytes = kv_gtt_bytes = 0;
    kv_layers_vram = kv_layers_gtt = 0;
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      auto& lw = layers[l];
      if (lw.kv_donor >= 0) {
        lw.kcache = layers[(size_t)lw.kv_donor].kcache;
        lw.vcache = layers[(size_t)lw.kv_donor].vcache;
        layer_kv_loc[l] = layer_kv_loc[(size_t)lw.kv_donor];
        continue;
      }
      const size_t half = (size_t)layer_kv_cap[l] * layer_row_b[l];
      auto take = [&](bool vram) {
        lw.kcache = vram ? alloc_vram(half, false, /*allow_fail=*/true) : alloc_gtt(half);
        lw.vcache = !lw.kcache ? nullptr : vram ? alloc_vram(half, false, /*allow_fail=*/true) : alloc_gtt(half);
        if (lw.kcache && lw.vcache) {
          layer_kv_loc[l] = vram ? LOC_VRAM : LOC_GTT;
          (vram ? kv_vram_bytes : kv_gtt_bytes) += (uint64_t)half * 2ULL;
          (vram ? kv_layers_vram : kv_layers_gtt)++;
          return true;
        }
        if (lw.kcache) drop_buf(lw.kcache, half, vram);
        return false;
      };
      const bool vram = layer_kv_loc[l] == LOC_VRAM;
      if (!take(vram) && !take(!vram)) {
        std::fprintf(stderr, "FATAL [DT] KV cache allocation failed (layer %u, %zu bytes)\n", l, half * 2);
        std::exit(1);
      }
    }
  }

  // In-place lossless repack of VRAM-resident IQ2_S (22->108B), IQ3_XXS (18->136B), IQ3_S (21->136B).
  // Non-gfx12 targets repack IQ3_S only (v_perm_b32 kernels are gfx12-specific).
  // Transactionally allocates new buffer before dropping old; only delta bytes increase net VRAM.
  static constexpr int repack_group_priority(bool is_gu_pair, uint32_t type) noexcept {
    if (is_gu_pair && type == repack::kIq3sTypeId) return 0;
    if (type == repack::kIq2sTypeId) return 1;
    if (type == repack::kIq3sTypeId) return 2;
    if (type == repack::kIq3xxsTypeId) return 3;
    return 4;
  }

  static bool repack_can_pair_gu(uint32_t g_type, const std::vector<uint64_t>& g_dims,
                                 uint32_t u_type, const std::vector<uint64_t>& u_dims) noexcept {
    return g_type == u_type && g_dims.size() >= 2 && g_dims == u_dims;
  }

  void repack_iq_to_r4(const std::string& mode, FILE* gguf_fp, uint64_t data_offset, FILE* log_fp) {
    if (mode == "0" || mode == "off") return;
    if (!gguf_fp || n_layers_gtt > 0 || n_layers_staging > 0) return;
    const bool is_g12 = (hrx_hal_runtime_is_gfx12(rt) != 0);
    const uint32_t type_mask = repack::parse_repack_type_mask(std::getenv("STRATA_HRX_REPACK_TYPES"));
    if (type_mask == 0u) return;
    // Round 13b: enable DFlash-aware budget by default in auto/1 mode on gfx12 full-VRAM models.
    // Runs strictly before drafter->ensure_graphs() & eng.build_graphs() so pf_ws is not double-counted
    // and all graphs (PF-DENSE-FULL, VF-DFLASH-T16, FULL-DENSE) see repacked buffers.
    const bool default_allow_dflash = (mode == "auto" || mode == "1") && is_g12 &&
                                      (n_layers_gtt == 0 && n_layers_staging == 0);
    const bool allow_dflash = env_flag("STRATA_HRX_REPACK_ALLOW_DFLASH", default_allow_dflash) &&
                              (n_layers_gtt == 0 && n_layers_staging == 0);
    double t0 = now_ms();
    struct Cand {
      LayerWeights* lw;
      uint8_t bit;
      const DenseTensorDesc* desc;
      hrx_hal_buffer_t** slot;
      size_t n_blocks;
      uint64_t orig_bytes;
      uint64_t rp_bytes;
      uint64_t delta_bytes;
    };
    struct CandGroup {
      std::vector<Cand> items;
      uint64_t total_delta = 0;
      uint64_t sort_bytes = 0;
      uint32_t type = 0;
      bool is_gu_pair = false;
    };
    auto make_cand = [&](LayerWeights& lw, uint8_t bit, const DenseTensorDesc& td, hrx_hal_buffer_t** slot, Cand& out) -> bool {
      if (!slot || !(*slot) || (lw.rp_mask & bit) != 0) return false;
      if (!repack::is_repack_type_allowed(type_mask, td.type)) return false;
      if (!is_g12 && td.type != repack::kIq3sTypeId) return false;
      if (td.dims.size() < 2 || (td.dims[0] % 256) != 0) return false;
      size_t nblk = ((size_t)td.dims[0] / 256ULL) * (size_t)td.dims[1];
      uint64_t orig_bs = 0, rp_bs = 0;
      if (td.type == repack::kIq2sTypeId) {
        orig_bs = repack::kIq2sSrcBlockBytes;
        rp_bs = repack::kIq2sRpBlockBytes;
      } else if (td.type == repack::kIq3xxsTypeId) {
        orig_bs = repack::kIq3xxsSrcBlockBytes;
        rp_bs = repack::kIq3xxsRpBlockBytes;
      } else if (td.type == repack::kIq3sTypeId) {
        orig_bs = repack::kIq3sSrcBlockBytes;
        rp_bs = repack::kIq3sRpBlockBytes;
      } else {
        return false;
      }
      uint64_t rpb = (uint64_t)nblk * rp_bs;
      uint64_t origb = (uint64_t)nblk * orig_bs;
      if (origb == 0 || origb != td.nbytes) return false;
      out = {&lw, bit, &td, slot, nblk, origb, rpb, rpb - origb};
      return true;
    };
    std::vector<CandGroup> groups;
    int eligible_tensors = 0;
    auto push_single = [&](const Cand& c) {
      CandGroup g;
      g.items.push_back(c);
      g.total_delta = c.delta_bytes;
      g.sort_bytes = c.desc->nbytes;
      g.type = c.desc->type;
      g.is_gu_pair = false;
      groups.push_back(std::move(g));
      eligible_tensors++;
    };
    auto maybe_add_single = [&](LayerWeights& lw, uint8_t bit, const DenseTensorDesc& td, hrx_hal_buffer_t** slot) {
      Cand c{};
      if (make_cand(lw, bit, td, slot, c)) push_single(c);
    };
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      auto& lw = layers[l];
      if (lw.loc != LOC_VRAM) continue;
      std::string pfx = "blk." + std::to_string(l) + ".";
      maybe_add_single(lw, 1u << 0, tmeta.at(pfx + "attn_q.weight"), &lw.wq);
      if (lw.wk && tmeta.find(pfx + "attn_k.weight") != tmeta.end()) maybe_add_single(lw, 1u << 1, tmeta.at(pfx + "attn_k.weight"), &lw.wk);
      if (lw.wv && tmeta.find(pfx + "attn_v.weight") != tmeta.end()) maybe_add_single(lw, 1u << 2, tmeta.at(pfx + "attn_v.weight"), &lw.wv);
      maybe_add_single(lw, 1u << 3, tmeta.at(pfx + "attn_output.weight"), &lw.wo);
      if (has_attn_gate && lw.wgate) maybe_add_single(lw, 1u << 4, tmeta.at(pfx + "attn_gate.weight"), &lw.wgate);
      // Round 13a/13b: pair matching ffn_gate + ffn_up atomically so rp_g == rp_u is preserved for fused verify kernels.
      if (!lw.is_moe) {
        Cand cg{}, cu{};
        bool has_g = make_cand(lw, 1u << 5, tmeta.at(pfx + "ffn_gate.weight"), &lw.wg, cg);
        bool has_u = make_cand(lw, 1u << 6, tmeta.at(pfx + "ffn_up.weight"), &lw.wu, cu);
        if (has_g && has_u && repack_can_pair_gu(cg.desc->type, cg.desc->dims, cu.desc->type, cu.desc->dims)) {
          CandGroup grp;
          grp.items.push_back(cg);
          grp.items.push_back(cu);
          grp.total_delta = cg.delta_bytes + cu.delta_bytes;
          grp.sort_bytes = cg.desc->nbytes + cu.desc->nbytes;
          grp.type = cg.desc->type;
          grp.is_gu_pair = true;
          groups.push_back(std::move(grp));
          eligible_tensors += 2;
        } else {
          if (has_g) push_single(cg);
          if (has_u) push_single(cu);
        }
        maybe_add_single(lw, 1u << 7, tmeta.at(pfx + "ffn_down.weight"), &lw.wd);
      }
    }
    n_r4_eligible = eligible_tensors;
    if (groups.empty()) return;

    // Round 13a/13b Verify-ROI priority:
    //   0: fused IQ3_S gate+up pairs (highest verify ms/MiB ROI; eliminates 512-entry LDS LUT + halves global loads)
    //   1: IQ2_S tensors (largest first)
    //   2: single IQ3_S tensors (largest first)
    //   3: IQ3_XXS tensors (largest first)
    std::stable_sort(groups.begin(), groups.end(), [](const CandGroup& a, const CandGroup& b) {
      int pa = repack_group_priority(a.is_gu_pair, a.type);
      int pb = repack_group_priority(b.is_gu_pair, b.type);
      if (pa != pb) return pa < pb;
      return a.sort_bytes > b.sort_bytes;
    });

    // Budget against live VRAM headroom while keeping prefill_chunk=512 workspace intact.
    // Note: pf_ws already includes +128 MiB cushion; in allow_dflash mode keep pf_ws + 128 MiB live reserve
    // (total 256 MiB above raw prefill buffers) and hard_limit = q_tot - 2 GiB.
    int pf_hint = (prefill_chunk > 0) ? std::max(prefill_chunk, 512) : 512;
    uint64_t pf_ws = estimate_pf_workspace_bytes(cfg.n_embd, cfg.max_q_dim(), cfg.max_kv_dim(), cfg.n_ff, pf_hint);
    uint64_t margin = pf_ws + (1024ULL * 1024ULL * 1024ULL);
    uint64_t max_delta_cap = (mode == "1") ? (1024ULL * 1024ULL * 1024ULL) : (768ULL * 1024ULL * 1024ULL);
    if (const char* ecap = std::getenv("STRATA_HRX_REPACK_MAX_MIB")) {
      int mib = std::atoi(ecap);
      if (mib >= 0) max_delta_cap = (uint64_t)mib * 1024ULL * 1024ULL;
    }
    uint64_t q_tot = 0, q_free = 0;
    char q_err[128] = {};
    const bool has_q = (hrx_hal_query_vram_info(rt, &q_tot, &q_free, q_err, sizeof(q_err)) == 0);
    const uint64_t kReserve2G = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    // Keep enough live VRAM headroom after repack + prefill workspace so Windows WDDM
    // does not silently evict newly-repacked RP_Q4 buffers into GTT (observed cliff at
    // ~0.60 GiB free on RX 9070 XT 16 GiB with DFlash2, causing 2.27x verify slowdown).
    uint64_t live_cushion_mib = 576ULL;
    if (const char* ec = std::getenv("STRATA_HRX_REPACK_CUSHION_MIB")) {
      int v = std::atoi(ec);
      if (v >= 0) live_cushion_mib = (uint64_t)v;
    }
    const uint64_t kLiveCushion = live_cushion_mib * 1024ULL * 1024ULL;
    uint64_t hard_limit = vram_budget_bytes;
    uint64_t avail = 0;
    if (allow_dflash && has_q && q_tot > kReserve2G) {
      hard_limit = q_tot - kReserve2G;
      avail = (hard_limit > resident_vram_bytes + pf_ws) ? (hard_limit - resident_vram_bytes - pf_ws) : 0ULL;
      if (q_free > 0) {
        uint64_t live_reserve = pf_ws + kLiveCushion;
        uint64_t live_avail = (q_free > live_reserve) ? (q_free - live_reserve) : 0ULL;
        avail = std::min(avail, live_avail);
      }
    } else {
      avail = (vram_budget_bytes > resident_vram_bytes + margin)
                  ? (vram_budget_bytes - resident_vram_bytes - margin)
                  : 0ULL;
      if (has_q && q_free > 0) {
        uint64_t live_avail = (q_free > margin) ? (q_free - margin) : 0ULL;
        avail = std::min(avail, live_avail);
      }
    }
    avail = std::min(avail, max_delta_cap);
    const uint64_t init_avail = avail;

    std::vector<uint8_t> raw_buf, rp_buf;
    repack::RepackThreadPool rp_pool;
    char err[512] = {};
    int n_gu_pairs_repacked = 0;
    for (const auto& grp : groups) {
      if (grp.total_delta > avail) continue;
      if (resident_vram_bytes + grp.total_delta + pf_ws > hard_limit) continue;
      // Transactionally allocate & upload all items in the group before committing so gu pairs stay atomic.
      std::vector<hrx_hal_buffer_t*> new_bufs;
      new_bufs.reserve(grp.items.size());
      bool grp_ok = true;
      bool alloc_failed = false;
      for (const auto& c : grp.items) {
        hrx_hal_buffer_t* nb = alloc_vram((size_t)c.rp_bytes, false, /*allow_fail=*/true);
        if (!nb) {
          grp_ok = false;
          alloc_failed = true;
          break;
        }
        new_bufs.push_back(nb);
        raw_buf.resize((size_t)c.desc->nbytes);
        uint64_t fpos = data_offset + c.desc->offset;
        if (dt_fseek64(gguf_fp, (int64_t)fpos, SEEK_SET) != 0 ||
            std::fread(raw_buf.data(), 1, (size_t)c.desc->nbytes, gguf_fp) != (size_t)c.desc->nbytes) {
          grp_ok = false;
          alloc_failed = true;
          break;
        }
        bool rp_ok = false;
        if (c.desc->type == repack::kIq2sTypeId) {
          rp_ok = repack::repack_iq2s_to_rp108_parallel(raw_buf.data(), c.n_blocks, rp_buf, 0, &rp_pool);
        } else if (c.desc->type == repack::kIq3xxsTypeId) {
          rp_ok = repack::repack_iq3xxs_to_rp136_parallel(raw_buf.data(), c.n_blocks, rp_buf, 0, &rp_pool);
        } else if (c.desc->type == repack::kIq3sTypeId) {
          rp_ok = repack::repack_iq3s_to_rp136_parallel(raw_buf.data(), c.n_blocks, rp_buf, 0, &rp_pool);
        }
        if (!rp_ok) {
          grp_ok = false;
          break;
        }
        const size_t kChunk = 64ULL * 1024ULL * 1024ULL;
        size_t off = 0, rem = rp_buf.size();
        bool up_ok = true;
        while (rem > 0) {
          size_t n = std::min(rem, kChunk);
          if (hrx_hal_buffer_upload_slice(rt, nb, off, rp_buf.data() + off, n, err, sizeof(err)) != 0) {
            up_ok = false;
            break;
          }
          off += n; rem -= n;
        }
        if (!up_ok) {
          grp_ok = false;
          alloc_failed = true;
          break;
        }
      }
      if (!grp_ok) {
        for (size_t k = 0; k < new_bufs.size(); ++k) {
          drop_buf(new_bufs[k], (size_t)grp.items[k].rp_bytes, true);
        }
        if (alloc_failed) break;
        continue;
      }
      for (size_t k = 0; k < grp.items.size(); ++k) {
        const auto& c = grp.items[k];
        hrx_hal_buffer_t* old_b = *(c.slot);
        *(c.slot) = new_bufs[k];
        c.lw->rp_mask |= c.bit;
        drop_buf(old_b, (size_t)c.orig_bytes, true);
        r4_vram_bytes += c.delta_bytes;
        n_r4_repacked++;
        if (c.desc->type == repack::kIq2sTypeId) n_r4_iq2s++;
        else if (c.desc->type == repack::kIq3xxsTypeId) n_r4_iq3xxs++;
        else if (c.desc->type == repack::kIq3sTypeId) n_r4_iq3s++;
      }
      avail -= grp.total_delta;
      if (grp.is_gu_pair) n_gu_pairs_repacked++;
    }
    if (log_fp) {
      constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
      std::fprintf(log_fp,
                   "[REPACK-R4] mode=%s fmt=vperm/RP_Q4 repacked=%d/%d (gu_pairs=%d iq2s=%d iq3xxs=%d iq3s=%d, +%.3f/%.3f GiB delta, q_tot=%.3f q_free=%.3f res=%.3f pf_ws=%.3f hard=%.3f, %.0f ms)\n",
                   mode.c_str(), n_r4_repacked, n_r4_eligible, n_gu_pairs_repacked,
                   n_r4_iq2s, n_r4_iq3xxs, n_r4_iq3s,
                   r4_vram_bytes / kGiB, init_avail / kGiB,
                   q_tot / kGiB, q_free / kGiB, resident_vram_bytes / kGiB,
                   pf_ws / kGiB, hard_limit / kGiB, now_ms() - t0);
    }
  }

  static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
  }

  // STRATA_HRX_SWA_KV_Q8=1: SWA layers keep an 8-bit KV cache while global layers stay F16 (default off; changes the output).
  bool swa_kv_q8() const { return kv_type == KV_F16 && env_flag("STRATA_HRX_SWA_KV_Q8", false); }
  bool q4rot_global_only() const { return kv_type == KV_Q4ROT && env_flag("STRATA_HRX_Q4ROT_GLOBAL_ONLY", false); }
  KvType layer_kv_type(uint32_t l) const {
    if (q4rot_global_only() && cfg.layer_swa_window((int)l) > 0 && cfg.layer_head_dim((int)l) % 32 == 0) {
      return env_flag("STRATA_HRX_Q4ROT_SWA_F16", false) ? KV_F16 : KV_Q8_0;
    }
    return swa_kv_q8() && cfg.layer_swa_window((int)l) > 0 && cfg.layer_head_dim((int)l) % 32 == 0 ? KV_Q8_0 : kv_type;
  }

  void reset_states() {
    // KV cache is overwritten monotonically at pos; zeroing is optional for determinism.
    kv_written = 0;
    int32_t z = 0;
    char err[256] = {};
    if (hrx_hal_buffer_upload(rt, b_pos, &z, sizeof(z), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT] reset_states upload b_pos: %s\n", err);
      std::exit(1);
    }
  }

  uint64_t compute_layer_caps_hash() const noexcept {
    uint64_t h = strata::cache::fnv64_int_vec(layer_kv_cap);
    auto mix_u64 = [&](uint64_t v) noexcept {
      h ^= v; h *= 1099511628211ULL;
    };
    auto f32_bits = [](float f) noexcept -> uint32_t {
      uint32_t u = 0; std::memcpy(&u, &f, sizeof(u)); return u;
    };
    mix_u64(3ULL); // fingerprint config-hash generation v3 (v0.3.0 RoPE/rms_eps/softcap fixes)
    mix_u64((uint64_t)cfg.n_embd);
    mix_u64((uint64_t)cfg.n_ff);
    mix_u64((uint64_t)cfg.n_head);
    mix_u64((uint64_t)cfg.vocab_size);
    mix_u64((uint64_t)cfg.head_dim_swa);
    mix_u64((uint64_t)cfg.shared_kv_layers);
    mix_u64((uint64_t)cfg.rope_dim_count);
    mix_u64((uint64_t)cfg.rope_dim_count_swa);
    mix_u64((uint64_t)f32_bits(cfg.rope_freq_base));
    mix_u64((uint64_t)f32_bits(cfg.rope_freq_base_swa));
    mix_u64((uint64_t)f32_bits(cfg.rope_scaling_factor));
    mix_u64((uint64_t)f32_bits(cfg.rope_attn_factor));
    mix_u64((uint64_t)cfg.rope_orig_ctx_len);
    mix_u64(strata::cache::fnv64_str(cfg.rope_scaling_type));
    mix_u64((uint64_t)(uint32_t)cfg.swa_window);
    mix_u64((uint64_t)f32_bits(cfg.rms_eps));
    mix_u64((uint64_t)f32_bits(cfg.post_norm_eps));
    mix_u64((uint64_t)f32_bits(cfg.attn_softcap));
    mix_u64((uint64_t)f32_bits(cfg.query_pre_attn_scalar));
    if (swa_kv_q8()) mix_u64(0x5138ULL);
    return h;
  }

  // Minimum KV capacity across all layers (equals swa_window when SWA layers exist, else max_seq).
  // Any prefix with valid_tokens <= min_layer_kv_cap() is guaranteed free of SWA ring wrap-around.
  uint32_t min_layer_kv_cap() const noexcept {
    if (layer_kv_cap.empty()) return 0u;
    int mn = layer_kv_cap[0];
    for (int cap : layer_kv_cap) {
      if (cap < mn) mn = cap;
    }
    return (mn > 0) ? (uint32_t)mn : 0u;
  }

  // Tokens of a common prefix of |lcp| that can be kept when |written| rows were written (see kv_rollback_len).
  size_t kv_keep_len(size_t written, size_t lcp) const {
    size_t keep = lcp;
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      keep = std::min(keep, kv_rollback_len(written, lcp, (size_t)layer_kv_cap[l], (size_t)std::max(0, cfg.layer_swa_window((int)l))));
    }
    return keep;
  }

  size_t kv_prefix_bytes(uint32_t valid_tokens) const noexcept {
    if (valid_tokens == 0) return 0;
    size_t total = 0;
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      if (l < layers.size() && layers[l].kv_donor >= 0) continue;
      size_t row_b = kv_row_bytes(layer_kv_type(l), cfg.layer_kv_dim((int)l));
      if (row_b == 0) return 0;
      total += 2ULL * std::min<size_t>(valid_tokens, (size_t)layer_kv_cap[l]) * row_b;
    }
    return total;
  }

  // Export KV cache rows [0, valid_tokens) across all non-shared layers into a contiguous blob. A wrapped SWA ring is stored as
  // it is (its |cap| rows). Returns false if valid_tokens==0 or a ring no longer holds the last rows of that prefix.
  bool export_kv_prefix(std::vector<uint8_t>& out, uint32_t valid_tokens) const {
    if (valid_tokens == 0 || layers.size() != cfg.n_layer || layer_kv_cap.size() != cfg.n_layer) return false;
    size_t total_b = kv_prefix_bytes(valid_tokens);
    if (total_b == 0) return false;
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      if (layers[l].kv_donor >= 0) continue;
      if (kv_written > layer_kv_cap[l] && kv_written > (int)valid_tokens) return false;
      if (!layers[l].kcache || !layers[l].vcache) return false;
    }
    out.resize(total_b);
    char err[256] = {};
    size_t off = 0;
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      if (layers[l].kv_donor >= 0) continue;
      size_t half_b = std::min<size_t>(valid_tokens, (size_t)layer_kv_cap[l]) * kv_row_bytes(layer_kv_type(l), cfg.layer_kv_dim((int)l));
      if (hrx_hal_buffer_download(rt, layers[l].kcache, out.data() + off, half_b, err, sizeof(err)) != 0) {
        out.clear();
        return false;
      }
      off += half_b;
      if (hrx_hal_buffer_download(rt, layers[l].vcache, out.data() + off, half_b, err, sizeof(err)) != 0) {
        out.clear();
        return false;
      }
      off += half_b;
    }
    return true;
  }

  // Restore KV cache rows [0, restore_tokens) across all non-shared layers from a blob that stores
  // [0, stored_valid_tokens) per layer (supports LCP partial prefix reuse without format changes).
  bool import_kv_prefix_partial(const std::vector<uint8_t>& in,
                                uint32_t stored_valid_tokens,
                                uint32_t restore_tokens) {
    if (stored_valid_tokens == 0 || restore_tokens == 0 || restore_tokens > stored_valid_tokens) return false;
    if (layers.size() != cfg.n_layer || layer_kv_cap.size() != cfg.n_layer) return false;
    size_t total_b = kv_prefix_bytes(stored_valid_tokens);
    if (total_b == 0 || in.size() != total_b) return false;
    if (kv_keep_len(stored_valid_tokens, restore_tokens) != restore_tokens && restore_tokens != stored_valid_tokens) return false;
    bool wrapped = false;
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      if (layers[l].kv_donor >= 0) continue;
      wrapped |= layer_kv_cap[l] < (int)stored_valid_tokens;
      if (!layers[l].kcache || !layers[l].vcache) return false;
    }
    char err[256] = {};
    size_t off = 0;
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      if (layers[l].kv_donor >= 0) continue;
      size_t rb = kv_row_bytes(layer_kv_type(l), cfg.layer_kv_dim((int)l));
      const size_t cap = (size_t)layer_kv_cap[l];
      size_t stored_half_b = std::min<size_t>(stored_valid_tokens, cap) * rb;
      size_t restore_half_b = stored_valid_tokens > cap ? stored_half_b : (size_t)restore_tokens * rb;
      if (hrx_hal_buffer_upload_slice(rt, layers[l].kcache, 0, in.data() + off, restore_half_b, err, sizeof(err)) != 0) {
        return false;
      }
      off += stored_half_b;
      if (hrx_hal_buffer_upload_slice(rt, layers[l].vcache, 0, in.data() + off, restore_half_b, err, sizeof(err)) != 0) {
        return false;
      }
      off += stored_half_b;
    }
    kv_written = (int)(wrapped ? stored_valid_tokens : restore_tokens);
    return true;
  }

  // Restore KV cache rows [0, valid_tokens) across all layers from a previously exported blob.
  bool import_kv_prefix(const std::vector<uint8_t>& in, uint32_t valid_tokens) {
    return import_kv_prefix_partial(in, valid_tokens, valid_tokens);
  }

  // Decoded token_embd row. Points into the embed cache, or into |scratch| when the cache is off; valid until the next call.
  const float* embed_row_ptr(int32_t tok, std::vector<float>& scratch, bool apply_unit_norm_and_scale) {
    const auto& ti = tmeta.at("token_embd.weight");
    if (tok < 0 || (ti.dims.size() >= 2 && (uint64_t)tok >= ti.dims[1])) {
      std::fprintf(stderr, "FATAL [DT] token id %d out of embedding bounds\n", tok);
      std::exit(1);
    }
    if (embed_cache_env < 0) {
      embed_cache_env = 1;
      if (const char* ec = std::getenv("STRATA_HRX_EMBED_CACHE")) {
        if (std::string(ec) == "0") embed_cache_env = 0;
      }
    }
    size_t cache_slot = 0;
    const uint8_t nf = apply_unit_norm_and_scale ? 1u : 0u;
    if (embed_cache_env > 0 && cfg.n_embd > 0) {
      const size_t need = EMBED_CACHE_SLOTS * (size_t)cfg.n_embd;
      if (embed_cache_data.size() != need) {
        embed_cache_meta.assign(EMBED_CACHE_SLOTS, EmbedCacheEntry{});
        embed_cache_data.resize(need);
      }
      uint64_t h = (uint64_t)(uint32_t)tok * 2654435761ULL ^ (nf ? 0x9e3779b97f4a7c15ULL : 0ULL);
      cache_slot = (size_t)(h & (EMBED_CACHE_SLOTS - 1));
      const auto& ce = embed_cache_meta[cache_slot];
      if (ce.valid && ce.tok == tok && ce.norm_flag == nf) {
        return embed_cache_data.data() + cache_slot * (size_t)cfg.n_embd;
      }
    }
    float* row = nullptr;
    if (embed_cache_env > 0 && cfg.n_embd > 0) {
      row = embed_cache_data.data() + cache_slot * (size_t)cfg.n_embd;
      embed_cache_meta[cache_slot].valid = false;
    } else {
      scratch.resize(cfg.n_embd);
      row = scratch.data();
    }
    uint64_t row_bytes = 0;
    if (!dt_row_bytes(ti.type, cfg.n_embd, row_bytes) ||
        (ti.dims.size() >= 2 && row_bytes * ti.dims[1] > ti.nbytes)) {
      std::fprintf(stderr, "FATAL [DT] invalid token_embd layout type=%u cols=%u\n", ti.type, cfg.n_embd);
      std::exit(1);
    }
    h_embed_row_buf.resize((size_t)row_bytes);
    uint64_t base_off = data_offset + ti.offset;
    uint64_t row_off = (uint64_t)tok * row_bytes;
    if (base_off > model_file_size || row_off > model_file_size - base_off ||
        row_bytes > model_file_size - base_off - row_off) {
      std::fprintf(stderr, "FATAL [DT] token_embd out of file bounds for tok=%d\n", tok);
      std::exit(1);
    }
    uint64_t fpos = base_off + row_off;
    if (!dt_read_at(model_fp, fpos, h_embed_row_buf.data(), (size_t)row_bytes)) {
      std::fprintf(stderr, "FATAL [DT] token_embd fread failed for tok=%d\n", tok);
      std::exit(1);
    }
    if (!decode_quant_row_f32(ti.type, h_embed_row_buf.data(), h_embed_row_buf.size(), cfg.n_embd, row)) {
      std::fprintf(stderr, "FATAL [DT] unsupported token_embd type %u\n", ti.type);
      std::exit(1);
    }

    if (apply_unit_norm_and_scale) {
      if (cfg.use_unit_embed_norm()) {
        // Kept serial: the accumulation order decides the last bits of the sum.
        double ss = 0.0;
        for (uint32_t i = 0; i < cfg.n_embd; ++i) ss += (double)row[i] * (double)row[i];
        float inv = (float)(1.0 / std::sqrt(ss / (double)cfg.n_embd + (double)cfg.rms_eps));
        for (uint32_t i = 0; i < cfg.n_embd; ++i) row[i] *= inv;
      }
      float es = cfg.embed_scale();
      if (es != 1.0f) {
        for (uint32_t i = 0; i < cfg.n_embd; ++i) row[i] *= es;
      }
    }
    if (embed_cache_env > 0 && cfg.n_embd > 0) embed_cache_meta[cache_slot] = {tok, nf, true};
    return row;
  }

  void read_embed_row_raw(int32_t tok, std::vector<float>& out, bool apply_unit_norm_and_scale) {
    const float* row = embed_row_ptr(tok, out, apply_unit_norm_and_scale);
    if (row != out.data()) out.assign(row, row + cfg.n_embd);
  }

  // Nothing reads token_embd at load time when the model has its own output.weight, so the first use of a token would
  // wait for the disk. Called while the GPU works: asks the OS to cache the next 8 MiB of the table (one pass, hint only).
  // STRATA_HRX_EMBED_READAHEAD: 1 = on (default) / 0 = off.
  void embed_readahead_step() {
#ifdef POSIX_FADV_WILLNEED
    static const bool on = env_flag("STRATA_HRX_EMBED_READAHEAD", true);
    const auto& ti = tmeta.at("token_embd.weight");
    if (!on || embed_ra_off >= ti.nbytes) return;
    const uint64_t end = std::min<uint64_t>(embed_ra_off + (8ULL << 20), ti.nbytes);
    // Linux reads at most one readahead window (128 KiB by default) per call.
    for (; embed_ra_off < end; embed_ra_off += 128ULL << 10) {
      (void)::posix_fadvise(fileno(model_fp), (off_t)(data_offset + ti.offset + embed_ra_off),
                            (off_t)std::min<uint64_t>(128ULL << 10, end - embed_ra_off), POSIX_FADV_WILLNEED);
    }
#endif
  }

  void read_embed_row(int32_t tok, std::vector<float>& out) {
    read_embed_row_raw(tok, out, true);
  }

  void embed_token_to_f32(int32_t tok, float* dst) {
    std::vector<float> row;
    read_embed_row(tok, row);
    std::memcpy(dst, row.data(), (size_t)cfg.n_embd * sizeof(float));
  }

  void prepare_chunk_embeds_raw(const int32_t* tokens, size_t count, std::vector<float>& out_flat) {
    out_flat.resize(count * (size_t)cfg.n_embd);
    std::vector<float> row;
    for (size_t t = 0; t < count; ++t) {
      read_embed_row_raw(tokens[t], row, false);
      std::memcpy(out_flat.data() + t * (size_t)cfg.n_embd, row.data(), (size_t)cfg.n_embd * sizeof(float));
    }
  }

  void prepare_chunk_embeds(const int32_t* tokens, size_t count, std::vector<float>& out_flat) {
    out_flat.resize(count * (size_t)cfg.n_embd);
    std::vector<float> row;
    for (size_t t = 0; t < count; ++t) {
      read_embed_row(tokens[t], row);
      std::memcpy(out_flat.data() + t * (size_t)cfg.n_embd, row.data(), (size_t)cfg.n_embd * sizeof(float));
    }
  }

  void read_ple_embed_row(int32_t tok, std::vector<float>& out) {
    size_t ple_tot = (size_t)cfg.n_layer * (size_t)cfg.ple_dim;
    out.resize(ple_tot);
    const auto& ti = tmeta.at("per_layer_token_embd.weight");
    if (tok < 0 || (ti.dims.size() >= 2 && (uint64_t)tok >= ti.dims[1])) {
      std::fprintf(stderr, "FATAL [DT-PLE] token id %d out of per_layer_token_embd bounds\n", tok);
      std::exit(1);
    }
    uint64_t rb = ple_row_bytes;
    if (rb == 0 && !dt_row_bytes(ti.type, ple_tot, rb)) {
      std::fprintf(stderr, "FATAL [DT-PLE] unsupported per_layer_token_embd type %u\n", ti.type);
      std::exit(1);
    }
    const uint8_t* src_ptr = nullptr;
    if (ple_mmap_data) {
      src_ptr = ple_mmap_data + (uint64_t)tok * rb;
    } else {
      std::vector<uint8_t>& raw = h_embed_row_buf;
      raw.resize((size_t)rb);
      uint64_t off = data_offset + ti.offset + (uint64_t)tok * rb;
      if (!dt_read_at(model_fp, off, raw.data(), raw.size())) {
        std::fprintf(stderr, "FATAL [DT-PLE] failed reading per_layer_token_embd row %d\n", tok);
        std::exit(1);
      }
      src_ptr = raw.data();
    }
    if (!decode_quant_row_f32(ti.type, src_ptr, (size_t)rb, ple_tot, out.data())) {
      std::fprintf(stderr, "FATAL [DT-PLE] failed decoding per_layer_token_embd row %d\n", tok);
      std::exit(1);
    }
    float sc = std::sqrt((float)cfg.ple_dim);
    for (size_t i = 0; i < ple_tot; ++i) out[i] *= sc;
  }

  void prepare_chunk_ple_embeds_q5k(const int32_t* tokens, size_t count, std::vector<uint8_t>& out_raw) {
    const auto& ti = tmeta.at("per_layer_token_embd.weight");
    const size_t rb = (size_t)cfg.n_layer * 176ULL;
    out_raw.resize(count * rb);
    for (size_t t = 0; t < count; ++t) {
      int32_t tok = tokens[t];
      if (tok < 0 || (ti.dims.size() >= 2 && (uint64_t)tok >= ti.dims[1])) {
        std::fprintf(stderr, "FATAL [DT-PLE] token id %d out of per_layer_token_embd bounds\n", tok);
        std::exit(1);
      }
      uint8_t* dst = out_raw.data() + t * rb;
      if (ple_mmap_data) {
        std::memcpy(dst, ple_mmap_data + (uint64_t)tok * rb, rb);
      } else {
        uint64_t off = data_offset + ti.offset + (uint64_t)tok * rb;
        if (!dt_read_at(model_fp, off, dst, rb)) {
          std::fprintf(stderr, "FATAL [DT-PLE] failed reading per_layer_token_embd row %d\n", tok);
          std::exit(1);
        }
      }
    }
  }

  void prepare_chunk_ple_embeds(const int32_t* tokens, size_t count, std::vector<float>& out_flat) {
    size_t ple_tot = (size_t)cfg.n_layer * (size_t)cfg.ple_dim;
    out_flat.resize(count * ple_tot);
    const auto& ti = tmeta.at("per_layer_token_embd.weight");
    uint64_t rb = ple_row_bytes;
    if (rb == 0 && !dt_row_bytes(ti.type, ple_tot, rb)) {
      std::fprintf(stderr, "FATAL [DT-PLE] unsupported per_layer_token_embd type %u\n", ti.type);
      std::exit(1);
    }
    const float sc = std::sqrt((float)cfg.ple_dim);
    for (size_t t = 0; t < count; ++t) {
      int32_t tok = tokens[t];
      if (tok < 0 || (ti.dims.size() >= 2 && (uint64_t)tok >= ti.dims[1])) {
        std::fprintf(stderr, "FATAL [DT-PLE] token id %d out of per_layer_token_embd bounds\n", tok);
        std::exit(1);
      }
      const uint8_t* src_ptr = nullptr;
      if (ple_mmap_data) {
        src_ptr = ple_mmap_data + (uint64_t)tok * rb;
      } else {
        h_embed_row_buf.resize((size_t)rb);
        uint64_t off = data_offset + ti.offset + (uint64_t)tok * rb;
        if (!dt_read_at(model_fp, off, h_embed_row_buf.data(), (size_t)rb)) {
          std::fprintf(stderr, "FATAL [DT-PLE] failed reading per_layer_token_embd row %d\n", tok);
          std::exit(1);
        }
        src_ptr = h_embed_row_buf.data();
      }
      float* dst = out_flat.data() + t * ple_tot;
      if (!decode_quant_row_f32(ti.type, src_ptr, (size_t)rb, ple_tot, dst)) {
        std::fprintf(stderr, "FATAL [DT-PLE] failed decoding per_layer_token_embd row %d\n", tok);
        std::exit(1);
      }
      for (size_t i = 0; i < ple_tot; ++i) dst[i] *= sc;
    }
  }

  static bool is_quant_type(uint32_t t) { return t != 0 && t != 1 && t != 30; }

  hrx_hal_buffer_t* qk_flags_for_layer(uint32_t l, bool has_qk) const {
    if (cfg.is_muse_glimmer()) {
      int rm = cfg.layer_rope_mode((int)l); // 0=Normal, 2=NoPE
      if (rm == 2) return has_qk ? b_params_qknorm_on_nope : b_params_qknorm_off_normal;
      return has_qk ? b_params_qknorm_on_normal : b_params_qknorm_off_normal;
    }
    return has_qk ? b_params_qknorm_on : b_params_qknorm_off;
  }

  static const char* moe_proj_sym(uint32_t type) {
    switch (type) {
      case 12: return "dm_moe_proj_q4_k";
      case 14: return "dm_moe_proj_q6_k";
      case 8:  return "dm_moe_proj_q8_0";
      case 2:  return "dm_moe_proj_q4_0";
      case 16: return "dm_moe_proj_iq2_xxs";
      case 17: return "dm_moe_proj_iq2_xs";
      case 18: return "dm_moe_proj_iq3_xxs";
      case 21: return "dm_moe_proj_iq3_s";
      case 22: return "dm_moe_proj_iq2_s";
      case 23: return "dm_moe_proj_iq4_xs";
      case 39: return "dm_moe_proj_mxfp4";
      case 1:  return "dm_moe_proj_f16";
      case 0:  return "dm_moe_proj_f32";
      default: return nullptr;
    }
  }
  static const char* moe_down_sym(uint32_t type) {
    switch (type) {
      case 12: return "dm_moe_down_combine_q4_k";
      case 14: return "dm_moe_down_combine_q6_k";
      case 8:  return "dm_moe_down_combine_q8_0";
      case 2:  return "dm_moe_down_combine_q4_0";
      case 16: return "dm_moe_down_combine_iq2_xxs";
      case 17: return "dm_moe_down_combine_iq2_xs";
      case 18: return "dm_moe_down_combine_iq3_xxs";
      case 21: return "dm_moe_down_combine_iq3_s";
      case 22: return "dm_moe_down_combine_iq2_s";
      case 23: return "dm_moe_down_combine_iq4_xs";
      case 39: return "dm_moe_down_combine_mxfp4";
      case 1:  return "dm_moe_down_combine_f16";
      case 0:  return "dm_moe_down_combine_f32";
      default: return nullptr;
    }
  }
  std::string base_dm_cfg(uint32_t dim, uint32_t rows, int max_m) const {
    std::ostringstream mc;
    mc << "config.def @dm.dim = " << dim << " : index\n"
       << "config.def @dm.rows = " << rows << " : index\n"
       << "config.def @dm.bpr32 = " << std::max<uint32_t>(1u, dim / 32u) << " : index\n"
       << "config.def @dm.bpr256 = " << std::max<uint32_t>(1u, dim / 256u) << " : index\n"
       << "config.def @dm.n_exp = " << cfg.n_expert << " : index\n"
       << "config.def @dm.k_used = " << cfg.n_expert_used << " : index\n"
       << "config.def @dm.max_m = " << max_m << " : index\n"
       << "config.def @dm.norm_topk = " << (cfg.norm_top_k_prob ? 1 : 0) << " : index\n"
       << "config.def @dm.softmax_after_topk = " << (cfg.softmax_after_topk() ? 1 : 0) << " : index\n"
       << "config.def @dm.wg = 128 : index\n";
    return mc.str();
  }
  std::string base_dm_sinks_cfg(uint32_t l, int max_m) const {
    std::ostringstream sc;
    sc << "config.def @dm.n_head = " << cfg.n_head << " : index\n"
       << "config.def @dm.n_kv = " << cfg.layer_n_head_kv((int)l) << " : index\n"
       << "config.def @dm.head_dim = " << cfg.layer_head_dim((int)l) << " : index\n"
       << "config.def @dm.max_m = " << max_m << " : index\n";
    return sc.str();
  }
  void emit_gqa_sinks_decode(std::vector<DispatchItem>& list, uint32_t l,
                             hrx_hal_buffer_t* q_buf, hrx_hal_buffer_t* kc_buf, hrx_hal_buffer_t* vc_buf,
                             hrx_hal_buffer_t* out_buf, hrx_hal_buffer_t* sinks_buf,
                             hrx_hal_buffer_t* pos_buf, hrx_hal_buffer_t* pa_buf) {
    if (kv_type == KV_Q4_0 || kv_type == KV_Q4ROT) {
      std::fprintf(stderr, "FATAL [DT] --kv-type %s is not supported with attn_sinks decode\n", kv_type_name(kv_type));
      std::exit(1);
    }
    const char* sym = (layer_kv_type(l) == KV_F16) ? "dm_gqa_decode_sinks_f16kv"
                    : (layer_kv_type(l) == KV_Q8_0) ? "dm_gqa_decode_sinks_q8kv"
                    : "dm_gqa_decode_sinks_f32kv";
    push(list, get_kernel("dense_moe_ops.loom", base_dm_sinks_cfg(l, 1), sym),
         {q_buf, kc_buf, vc_buf, out_buf, sinks_buf, pos_buf, pa_buf});
  }
  void emit_gqa_sinks_prefill(std::vector<DispatchItem>& list, uint32_t l,
                              hrx_hal_buffer_t* q_buf, hrx_hal_buffer_t* kc_buf, hrx_hal_buffer_t* vc_buf,
                              hrx_hal_buffer_t* out_buf, hrx_hal_buffer_t* sinks_buf,
                              hrx_hal_buffer_t* pa_buf, hrx_hal_buffer_t* meta_buf, int max_m) {
    if (kv_type == KV_Q4_0 || kv_type == KV_Q4ROT) {
      std::fprintf(stderr, "FATAL [DT] --kv-type %s is not supported with attn_sinks prefill\n", kv_type_name(kv_type));
      std::exit(1);
    }
    if (hrx_hal_runtime_is_gfx12(rt) != 0 && cfg.layer_head_dim((int)l) == 64 && layer_kv_type(l) == KV_F16 &&
        env_flag("STRATA_HRX_PF_SINKS_FA2", true)) {
      std::ostringstream ac;
      ac << "config.def @wa.n_head = " << cfg.n_head << " : index\n"
         << "config.def @wa.n_kv = " << cfg.layer_n_head_kv((int)l) << " : index\n"
         << "config.def @wa.head_dim = " << cfg.layer_head_dim((int)l) << " : index\n"
         << "config.def @wa.max_seq = " << cfg.max_seq << " : index\n"
         << "config.def @wa.max_m = " << max_m << " : index\n";
      push(list, get_kernel("prefill_wmma_attn_hd64_gfx12.loom", ac.str(), "wmma_fa2_gqa_sinks_hd64_f16kv"),
           {q_buf, kc_buf, vc_buf, out_buf, sinks_buf, pa_buf, meta_buf});
      return;
    }
    const char* sym = (layer_kv_type(l) == KV_F16) ? "dm_gqa_prefill_sinks_f16kv"
                    : (layer_kv_type(l) == KV_Q8_0) ? "dm_gqa_prefill_sinks_q8kv"
                    : "dm_gqa_prefill_sinks_f32kv";
    push(list, get_kernel("dense_moe_ops.loom", base_dm_sinks_cfg(l, max_m), sym),
         {q_buf, kc_buf, vc_buf, out_buf, sinks_buf, pa_buf, meta_buf});
  }
  static const char* moe_down_res_prenorm_sym(uint32_t type) {
    switch (type) {
      case 39: return "dm_moe_down_combine_mxfp4_bias_res_prenorm_q8_1";
      case 16: return "dm_moe_down_combine_iq2_xxs_res_prenorm_q8_1";
      case 17: return "dm_moe_down_combine_iq2_xs_res_prenorm_q8_1";
      case 18: return "dm_moe_down_combine_iq3_xxs_res_prenorm_q8_1";
      case 21: return "dm_moe_down_combine_iq3_s_res_prenorm_q8_1";
      case 23: return "dm_moe_down_combine_iq4_xs_res_prenorm_q8_1";
      default: return nullptr;
    }
  }
  bool can_fuse_moe_down_res_prenorm(uint32_t l, int max_m) const {
    if (max_m != 1 || hrx_hal_runtime_is_gfx12(rt) == 0) return false;
    if (!env_flag("STRATA_HRX_FAST_MOE", true) || !env_flag("STRATA_HRX_FUSE_MOE_DOWN_NORM", false)) return false;
    if (!b_moe_dn_cta_ctr || !b_moe_dn_ss_part || !b_params_res_scale) return false;
    if ((cfg.n_embd % 32) != 0 || cfg.n_embd > 8192) return false;
    const auto& lw = layers[l];
    if (!lw.is_moe || lw.post_ffn_norm != nullptr || lw.layer_output_scale != nullptr) return false;
    if (has_ple && lw.ple_inp_gate && lw.ple_proj) return false;
    std::string fg_nm, fu_nm, fd_nm;
    layer_ffn_names(l, fg_nm, fu_nm, fd_nm);
    const auto& td = tmeta.at(fd_nm);
    if (!moe_down_res_prenorm_sym(td.type)) return false;
    if (td.type == 39 && lw.bd_exps == nullptr) return false;
    if (td.type == 23 && b_iq4xs_pair == nullptr) return false;
    if (l + 1 < cfg.n_layer) {
      return can_fuse_res_prenorm_decode_ffn(l);
    }
    return b_output_norm != nullptr && is_quant_type(tmeta.at(lm_head_name).type);
  }
  void emit_moe_ffn(std::vector<DispatchItem>& list, uint32_t l,
                    hrx_hal_buffer_t* wg, hrx_hal_buffer_t* wu, hrx_hal_buffer_t* wd,
                    hrx_hal_buffer_t* x_norm, hrx_hal_buffer_t* x_q8,
                    hrx_hal_buffer_t* moe_ids, hrx_hal_buffer_t* moe_wts,
                    hrx_hal_buffer_t* moe_gate, hrx_hal_buffer_t* moe_up,
                    hrx_hal_buffer_t* moe_inter, hrx_hal_buffer_t* moe_q8,
                    hrx_hal_buffer_t* proj_out, hrx_hal_buffer_t* meta_buf, int max_m,
                    hrx_hal_buffer_t* fuse_res_x = nullptr,
                    hrx_hal_buffer_t* fuse_next_w = nullptr,
                    hrx_hal_buffer_t* fuse_q8_out = nullptr,
                    bool* out_fused_res_prenorm = nullptr) {
    if (out_fused_res_prenorm) *out_fused_res_prenorm = false;
    const auto& lw = layers[l];
    std::string fg_nm, fu_nm, fd_nm;
    layer_ffn_names(l, fg_nm, fu_nm, fd_nm);
    const auto& tg = tmeta.at(fg_nm);
    const auto& tu = tmeta.at(fu_nm);
    const auto& td = tmeta.at(fd_nm);
    const char* sg = moe_proj_sym(tg.type);
    const char* su = moe_proj_sym(tu.type);
    const char* sd = moe_down_sym(td.type);
    if (!sg || !su || !sd) {
      std::fprintf(stderr, "FATAL [DT-MoE] unsupported expert quant type (L=%u gate=%u up=%u down=%u)\n",
                   l, tg.type, tu.type, td.type);
      std::exit(1);
    }
    uint32_t m_ff = cfg.eff_moe_ff();
    std::string cfg_gu = base_dm_cfg(cfg.n_embd, m_ff, max_m);
    std::string cfg_dn = base_dm_cfg(m_ff, cfg.n_embd, max_m);
    const bool use_fast_moe = (hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_FAST_MOE", true);
    const bool use_split_router = use_fast_moe && (cfg.n_embd % 4 == 0) && (cfg.n_expert <= 512) &&
                                  ((uint64_t)cfg.n_expert_used * m_ff >= cfg.n_expert) &&
                                  env_flag("STRATA_HRX_SPLIT_ROUTER", true);
    const bool use_router_mwg64 = env_flag("STRATA_HRX_ROUTER_MWG64", false);
    const bool use_fused_router_mwg = use_split_router && (max_m == 1) && b_moe_router_cta_ctr &&
                                      (env_flag("STRATA_HRX_FUSED_ROUTER_MWG", false) || use_router_mwg64);
    if (use_fused_router_mwg) {
      if (lw.b_router || cfg.softmax_after_topk()) {
        const char* rsym = use_router_mwg64 ? "dm_router_fused_bias_mwg64_f32" : "dm_router_fused_bias_mwg_f32";
        push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg_gu, rsym),
             {x_norm, lw.w_router, lw.b_router ? lw.b_router : b_moe_zero_router,
              moe_ids, moe_wts, moe_gate, b_moe_router_cta_ctr, meta_buf});
      } else {
        const char* rsym = use_router_mwg64 ? "dm_router_fused_mwg64_f32" : "dm_router_fused_mwg_f32";
        push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg_gu, rsym),
             {x_norm, lw.w_router, moe_ids, moe_wts, moe_gate, b_moe_router_cta_ctr, meta_buf});
      }
    } else if (use_split_router) {
      const bool use_router_gemm = (max_m >= 16) && (cfg.n_embd % 4 == 0) && env_flag("STRATA_HRX_ROUTER_GEMM", true);
      const bool use_router_bt32_bias = use_router_gemm && (lw.b_router || cfg.softmax_after_topk()) &&
                                        env_flag("STRATA_HRX_ROUTER_BT32_BIAS", false);
      if ((lw.b_router || cfg.softmax_after_topk()) && !use_router_bt32_bias) {
        push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg_gu, "dm_router_gemv_bias_f32"),
             {x_norm, lw.w_router, lw.b_router ? lw.b_router : b_moe_zero_router, moe_gate, meta_buf});
      } else if (use_router_gemm) {
        push(list, get_kernel("prefill_moe_group_fast_gfx12.loom", cfg_gu, "dm_router_gemm_f32_bt32"),
             {x_norm, lw.w_router, moe_gate, meta_buf});
      } else {
        push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg_gu, "dm_router_gemv_f32"),
             {x_norm, lw.w_router, moe_gate, meta_buf});
      }
      if (use_router_bt32_bias && lw.b_router) {
        push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg_gu, "dm_router_select_topk_bias"),
             {moe_gate, lw.b_router, moe_ids, moe_wts, meta_buf});
      } else {
        push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg_gu, "dm_router_select_topk"),
             {moe_gate, moe_ids, moe_wts, meta_buf});
      }
    } else {
      const char* router_mod = (use_fast_moe && (cfg.n_embd % 4 == 0) && (cfg.n_expert <= 512))
                                   ? "dense_moe_fast_gfx12.loom"
                                   : "dense_moe_ops.loom";
      if (lw.b_router || cfg.softmax_after_topk()) {
        push(list, get_kernel(router_mod, cfg_gu, "dm_router_topk_bias_f32"),
             {x_norm, lw.w_router, lw.b_router ? lw.b_router : b_moe_zero_router, moe_ids, moe_wts, meta_buf});
      } else {
        push(list, get_kernel(router_mod, cfg_gu, "dm_router_topk_f32"),
             {x_norm, lw.w_router, moe_ids, moe_wts, meta_buf});
      }
    }
    auto ensure_moe_grid = [&](uint32_t type) -> hrx_hal_buffer_t* {
      if (type == 16) {
        if (!b_iq2xxs_grid) b_iq2xxs_grid = upload_new_vram(kIq2xxsGridU32, sizeof(kIq2xxsGridU32));
        return b_iq2xxs_grid;
      }
      if (type == 17) {
        if (!b_iq2xs_grid) b_iq2xs_grid = upload_new_vram(kIq2xsGridU32, sizeof(kIq2xsGridU32));
        return b_iq2xs_grid;
      }
      if (type == 18) {
        if (!b_iq3xxs_grid) b_iq3xxs_grid = upload_new_vram(kIq3xxsGridU32, sizeof(kIq3xxsGridU32));
        return b_iq3xxs_grid;
      }
      if (type == 21) {
        if (!b_iq3s_grid) b_iq3s_grid = upload_new_vram(kIq3sGridU32, sizeof(kIq3sGridU32));
        return b_iq3s_grid;
      }
      if (type == 22) {
        if (!b_iq2s_grid) b_iq2s_grid = upload_new_vram(kIq2sGridU32, sizeof(kIq2sGridU32));
        return b_iq2s_grid;
      }
      if (type == 23) {
        return b_iq4xs_pair;
      }
      return nullptr;
    };
    auto moe_mod = [&](uint32_t type) -> const char* {
      if (use_fast_moe && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 23 || type == 39)) {
        return "dense_moe_fast_gfx12.loom";
      }
      return "dense_moe_ops.loom";
    };
    auto fast_iq4xs = [&](uint32_t) -> bool {
      return false;
    };
    auto pm_suf = [&](uint32_t type) -> const char* {
      switch (type) {
        case 39: return "mxfp4";
        case 23: return "iq4_xs";
        case 16: return "iq2_xxs";
        case 18: return "iq3_xxs";
        case 17: return "iq2_xs";
        case 21: return "iq3_s";
        case 22: return "iq2_s";
        default: return nullptr;
      }
    };
    const char* pmg = pm_suf(tg.type);
    const char* pmu = pm_suf(tu.type);
    const char* pmd = pm_suf(td.type);
    const bool use_pf_grouped = use_fast_moe && (max_m >= 16) && (moe_ids == pf_moe_ids) &&
                                pf_moe_sorted_slots && pf_moe_down_tmp && (pf_moe_max_tiles > 0) &&
                                (cfg.n_expert <= 512) && (cfg.n_expert_used <= 16) &&
                                (pmg || pmu || pmd) &&
                                env_flag("STRATA_HRX_PF_MOE_GROUPED", true);
    auto pmw_proj_suf = [&](uint32_t type) -> const char* {
      return (type == 16) ? "iq2_xxs" : (type == 17) ? "iq2_xs" : (type == 22) ? "iq2_s" : (type == 39) ? "mxfp4" : nullptr;
    };
    auto pmw_down_suf = [&](uint32_t type) -> const char* {
      return (type == 18) ? "iq3_xxs" : (type == 23) ? "iq4_xs" : (type == 21) ? "iq3_s" : (type == 39) ? "mxfp4" : nullptr;
    };
    const char* pwmg = pmw_proj_suf(tg.type);
    const char* pwmu = pmw_proj_suf(tu.type);
    const char* pwmd = pmw_down_suf(td.type);
    const bool pmw_all_mxfp4 = (tg.type == 39 && tu.type == 39 && td.type == 39);
    const bool pmw_dims_ok = pmw_all_mxfp4 ? ((cfg.n_embd % 32 == 0) && (m_ff % 32 == 0))
                                           : ((cfg.n_embd % 256 == 0) && (m_ff % 256 == 0));
    const int max_tiles_bt16 = (max_m * (int)cfg.n_expert_used + 15) / 16 + (int)cfg.n_expert;
    int mxfp4_bt = 16;
    if (pmw_all_mxfp4 && hrx_hal_runtime_is_gfx12(rt) != 0 && max_m >= 32 && pmw_dims_ok) {
      mxfp4_bt = env_flag("STRATA_HRX_MOE_MXFP4_FP8", true) ? 32 : ((max_m >= 1024) ? 64 : 32);
      if (const char* eb = std::getenv("STRATA_HRX_MXFP4_BT")) {
        int v = std::atoi(eb);
        if (v == 16 || v == 32 || v == 64) mxfp4_bt = v;
      }
    }
    const bool use_mxfp4_bt_fast = (mxfp4_bt == 32 || mxfp4_bt == 64);
    const int max_tiles_bt = use_mxfp4_bt_fast
                                 ? ((max_m * (int)cfg.n_expert_used + mxfp4_bt - 1) / mxfp4_bt + (int)cfg.n_expert)
                                 : max_tiles_bt16;
    const bool use_pf_grouped_wmma = use_pf_grouped && pwmg && pwmu && pwmd &&
                                     pmw_dims_ok &&
                                     (max_tiles_bt <= pf_moe_max_tiles) &&
                                     env_flag("STRATA_HRX_PF_MOE_WMMA", true);
    auto make_pm_cfg = [&](uint32_t dim, uint32_t rows, int mt = -1) {
      if (mt <= 0) mt = pf_moe_max_tiles;
      std::ostringstream s;
      s << "config.def @pm.dim = " << dim << " : index\n"
        << "config.def @pm.rows = " << rows << " : index\n"
        << "config.def @pm.bpr32 = " << (dim / 32) << " : index\n"
        << "config.def @pm.bpr256 = " << (dim / 256) << " : index\n"
        << "config.def @pm.n_exp = " << cfg.n_expert << " : index\n"
        << "config.def @pm.k_used = " << cfg.n_expert_used << " : index\n"
        << "config.def @pm.max_m = " << max_m << " : index\n"
        << "config.def @pm.max_tiles = " << mt << " : index\n";
      return s.str();
    };
    if (use_pf_grouped_wmma) {
      if (use_mxfp4_bt_fast) {
        std::string gsym = (mxfp4_bt == 64) ? "dm_moe_group_tokens_bt64_fast" : "dm_moe_group_tokens_bt32_fast";
        push(list, get_kernel("prefill_moe_mxfp4_bt32_gfx12.loom", make_pm_cfg(cfg.n_embd, m_ff, max_tiles_bt), gsym),
             {moe_ids, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, meta_buf});
      } else if (env_flag("STRATA_HRX_GROUP_FAST", true)) {
        push(list, get_kernel("prefill_moe_group_fast_gfx12.loom", make_pm_cfg(cfg.n_embd, m_ff, max_tiles_bt16), "dm_moe_group_tokens_bt16_fast"),
             {moe_ids, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, meta_buf});
      } else {
        push(list, get_kernel("prefill_moe_wmma_gfx12.loom", make_pm_cfg(cfg.n_embd, m_ff, max_tiles_bt16), "dm_moe_group_tokens_bt16"),
             {moe_ids, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, meta_buf});
      }
    } else if (use_pf_grouped) {
      push(list, get_kernel("prefill_moe_grouped_gfx12.loom", make_pm_cfg(cfg.n_embd, m_ff), "dm_moe_group_tokens"),
           {moe_ids, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, meta_buf});
    }
    const char* swiglu_mod = use_fast_moe ? "dense_moe_fast_gfx12.loom" : "dense_moe_ops.loom";
    const bool use_swiglu_q8_only = use_fast_moe && is_quant_type(td.type) &&
                                    env_flag("STRATA_HRX_MOE_SWIGLU_Q8_ONLY", true);
    const bool use_mxfp4_gu_fuse = use_pf_grouped_wmma && use_mxfp4_bt_fast &&
                                   env_flag("STRATA_HRX_MOE_MXFP4_FP8", true) &&
                                   mxfp4_bt == 32 && cfg.use_swiglu_oai() &&
                                   use_swiglu_q8_only &&
                                   env_flag("STRATA_HRX_MOE_GU_SWIGLU_FUSE", false);
    if (use_mxfp4_gu_fuse) {
      hrx_hal_buffer_t* gb = lw.bg_exps ? lw.bg_exps : b_moe_zero_exp_ff;
      hrx_hal_buffer_t* ub = lw.bu_exps ? lw.bu_exps : b_moe_zero_exp_ff;
      std::string pcfg = make_pm_cfg(cfg.n_embd, m_ff, max_tiles_bt);
      push(list, get_kernel("prefill_moe_mxfp4_fp8_gfx12.loom", pcfg, "pm_wmma_gu_swiglu_oai_mxfp4_fp8_bt32"),
           {wg, wu, gb, ub, x_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s,
            pf_moe_tile_len, pf_moe_tile_count, moe_q8});
    } else {
    if (use_pf_grouped_wmma) {
      if (use_mxfp4_bt_fast) {
        const bool use_mxfp4_fp8 = env_flag("STRATA_HRX_MOE_MXFP4_FP8", true);
        const char* mod = use_mxfp4_fp8 ? "prefill_moe_mxfp4_fp8_gfx12.loom" : "prefill_moe_mxfp4_bt32_gfx12.loom";
        std::string psym = use_mxfp4_fp8 ? ((mxfp4_bt == 64) ? "pm_wmma_proj_mxfp4_fp8_bt64" : "pm_wmma_proj_mxfp4_fp8_bt32")
                                         : ((mxfp4_bt == 64) ? "pm_wmma_proj_mxfp4_bt64" : "pm_wmma_proj_mxfp4_bt32");
        std::string pcfg = make_pm_cfg(cfg.n_embd, m_ff, max_tiles_bt);
        push(list, get_kernel(mod, pcfg, psym),
             {wg, x_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, moe_gate});
      } else {
        std::string psym = std::string("pm_wmma_proj_") + pwmg;
        std::string pcfg = make_pm_cfg(cfg.n_embd, m_ff, max_tiles_bt16);
        if (auto* gg = ensure_moe_grid(tg.type)) {
          push(list, get_kernel("prefill_moe_wmma_gfx12.loom", pcfg, psym),
               {wg, gg, x_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, moe_gate});
        } else {
          push(list, get_kernel("prefill_moe_wmma_gfx12.loom", pcfg, psym),
               {wg, x_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, moe_gate});
        }
      }
    } else if (use_pf_grouped && pmg) {
      std::string psym = std::string("pm_proj_") + pmg;
      std::string pcfg = make_pm_cfg(cfg.n_embd, m_ff);
      if (auto* gg = ensure_moe_grid(tg.type)) {
        push(list, get_kernel("prefill_moe_grouped_gfx12.loom", pcfg, psym),
             {wg, gg, x_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, moe_gate});
      } else {
        push(list, get_kernel("prefill_moe_grouped_gfx12.loom", pcfg, psym),
             {wg, x_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, moe_gate});
      }
    } else if (auto* gg = fast_iq4xs(tg.type) ? nullptr : ensure_moe_grid(tg.type)) {
      push(list, get_kernel(moe_mod(tg.type), cfg_gu, sg),
           {wg, gg, x_q8, moe_ids, moe_gate, meta_buf});
    } else {
      push(list, get_kernel(moe_mod(tg.type), cfg_gu, sg),
           {wg, is_quant_type(tg.type) ? x_q8 : x_norm, moe_ids, moe_gate, meta_buf});
    }
    if (use_pf_grouped_wmma) {
      if (use_mxfp4_bt_fast) {
        const bool use_mxfp4_fp8 = env_flag("STRATA_HRX_MOE_MXFP4_FP8", true);
        const char* mod = use_mxfp4_fp8 ? "prefill_moe_mxfp4_fp8_gfx12.loom" : "prefill_moe_mxfp4_bt32_gfx12.loom";
        std::string psym = use_mxfp4_fp8 ? ((mxfp4_bt == 64) ? "pm_wmma_proj_mxfp4_fp8_bt64" : "pm_wmma_proj_mxfp4_fp8_bt32")
                                         : ((mxfp4_bt == 64) ? "pm_wmma_proj_mxfp4_bt64" : "pm_wmma_proj_mxfp4_bt32");
        std::string pcfg = make_pm_cfg(cfg.n_embd, m_ff, max_tiles_bt);
        push(list, get_kernel(mod, pcfg, psym),
             {wu, x_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, moe_up});
      } else {
        std::string psym = std::string("pm_wmma_proj_") + pwmu;
        std::string pcfg = make_pm_cfg(cfg.n_embd, m_ff, max_tiles_bt16);
        if (auto* gu = ensure_moe_grid(tu.type)) {
          push(list, get_kernel("prefill_moe_wmma_gfx12.loom", pcfg, psym),
               {wu, gu, x_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, moe_up});
        } else {
          push(list, get_kernel("prefill_moe_wmma_gfx12.loom", pcfg, psym),
               {wu, x_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, moe_up});
        }
      }
    } else if (use_pf_grouped && pmu) {
      std::string psym = std::string("pm_proj_") + pmu;
      std::string pcfg = make_pm_cfg(cfg.n_embd, m_ff);
      if (auto* gu = ensure_moe_grid(tu.type)) {
        push(list, get_kernel("prefill_moe_grouped_gfx12.loom", pcfg, psym),
             {wu, gu, x_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, moe_up});
      } else {
        push(list, get_kernel("prefill_moe_grouped_gfx12.loom", pcfg, psym),
             {wu, x_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, moe_up});
      }
    } else if (auto* gu = fast_iq4xs(tu.type) ? nullptr : ensure_moe_grid(tu.type)) {
      push(list, get_kernel(moe_mod(tu.type), cfg_gu, su),
           {wu, gu, x_q8, moe_ids, moe_up, meta_buf});
    } else {
      push(list, get_kernel(moe_mod(tu.type), cfg_gu, su),
           {wu, is_quant_type(tu.type) ? x_q8 : x_norm, moe_ids, moe_up, meta_buf});
    }
    if (cfg.use_swiglu_oai()) {
      hrx_hal_buffer_t* gb = lw.bg_exps ? lw.bg_exps : b_moe_zero_exp_ff;
      hrx_hal_buffer_t* ub = lw.bu_exps ? lw.bu_exps : b_moe_zero_exp_ff;
      if (use_swiglu_q8_only) {
        push(list, get_kernel(swiglu_mod, cfg_gu, "dm_moe_swiglu_oai_bias_q8_1_only"),
             {moe_gate, moe_up, gb, ub, moe_ids, moe_q8, meta_buf});
      } else {
        push(list, get_kernel(swiglu_mod, cfg_gu, "dm_moe_swiglu_oai_bias_q8_1"),
             {moe_gate, moe_up, gb, ub, moe_ids, moe_inter, moe_q8, meta_buf});
      }
    } else {
      if (use_swiglu_q8_only) {
        push(list, get_kernel(swiglu_mod, cfg_gu, "dm_moe_swiglu_q8_1_only"),
             {moe_gate, moe_up, moe_q8, meta_buf});
      } else {
        push(list, get_kernel(swiglu_mod, cfg_gu, "dm_moe_swiglu_q8_1"),
             {moe_gate, moe_up, moe_inter, moe_q8, meta_buf});
      }
    }
    }
    bool fused_down_res_prenorm = false;
    if (use_pf_grouped_wmma) {
      if (use_mxfp4_bt_fast) {
        const bool use_mxfp4_fp8 = env_flag("STRATA_HRX_MOE_MXFP4_FP8", true);
        const char* mod = use_mxfp4_fp8 ? "prefill_moe_mxfp4_fp8_gfx12.loom" : "prefill_moe_mxfp4_bt32_gfx12.loom";
        std::string psym = use_mxfp4_fp8 ? ((mxfp4_bt == 64) ? "pm_wmma_down_mxfp4_fp8_bt64" : "pm_wmma_down_mxfp4_fp8_bt32")
                                         : ((mxfp4_bt == 64) ? "pm_wmma_down_mxfp4_bt64" : "pm_wmma_down_mxfp4_bt32");
        std::string pcfg = make_pm_cfg(m_ff, cfg.n_embd, max_tiles_bt);
        push(list, get_kernel(mod, pcfg, psym),
             {wd, moe_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, pf_moe_down_tmp});
        push(list, get_kernel("prefill_moe_grouped_gfx12.loom", pcfg, "dm_moe_combine_f32"),
             {pf_moe_down_tmp, moe_wts, proj_out, meta_buf});
      } else {
        std::string psym = std::string("pm_wmma_down_") + pwmd;
        std::string pcfg = make_pm_cfg(m_ff, cfg.n_embd, max_tiles_bt16);
        if (auto* gd = ensure_moe_grid(td.type)) {
          push(list, get_kernel("prefill_moe_wmma_gfx12.loom", pcfg, psym),
               {wd, gd, moe_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, pf_moe_down_tmp});
        } else {
          push(list, get_kernel("prefill_moe_wmma_gfx12.loom", pcfg, psym),
               {wd, moe_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, pf_moe_down_tmp});
        }
        push(list, get_kernel("prefill_moe_grouped_gfx12.loom", pcfg, "dm_moe_combine_f32"),
             {pf_moe_down_tmp, moe_wts, proj_out, meta_buf});
      }
    } else if (use_pf_grouped && pmd) {
      std::string psym = std::string("pm_down_") + pmd;
      std::string pcfg = make_pm_cfg(m_ff, cfg.n_embd);
      if (auto* gd = ensure_moe_grid(td.type)) {
        push(list, get_kernel("prefill_moe_grouped_gfx12.loom", pcfg, psym),
             {wd, gd, moe_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, pf_moe_down_tmp});
      } else {
        push(list, get_kernel("prefill_moe_grouped_gfx12.loom", pcfg, psym),
             {wd, moe_q8, pf_moe_sorted_slots, pf_moe_tile_e, pf_moe_tile_s, pf_moe_tile_len, pf_moe_tile_count, pf_moe_down_tmp});
      }
      push(list, get_kernel("prefill_moe_grouped_gfx12.loom", pcfg, "dm_moe_combine_f32"),
           {pf_moe_down_tmp, moe_wts, proj_out, meta_buf});
    } else if (fuse_res_x && fuse_next_w && fuse_q8_out && can_fuse_moe_down_res_prenorm(l, max_m)) {
      const char* dn_fuse_sym = moe_down_res_prenorm_sym(td.type);
      if (td.type == 39) {
        push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg_dn, dn_fuse_sym),
             {wd, moe_q8, moe_ids, moe_wts, lw.bd_exps, fuse_res_x, fuse_next_w, fuse_q8_out,
              b_params_res_scale, b_moe_dn_ss_part, b_moe_dn_cta_ctr, meta_buf});
      } else {
        hrx_hal_buffer_t* gd = ensure_moe_grid(td.type);
        push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg_dn, dn_fuse_sym),
             {wd, gd, moe_q8, moe_ids, moe_wts, fuse_res_x, fuse_next_w, fuse_q8_out,
              b_params_res_scale, b_moe_dn_ss_part, b_moe_dn_cta_ctr, meta_buf});
      }
      fused_down_res_prenorm = true;
      if (out_fused_res_prenorm) *out_fused_res_prenorm = true;
    } else if (use_fast_moe && lw.bd_exps && td.type == 39 && env_flag("STRATA_HRX_FUSE_MOE_DOWN_BIAS", true)) {
      push(list, get_kernel("dense_moe_fast_gfx12.loom", cfg_dn, "dm_moe_down_combine_mxfp4_bias"),
           {wd, moe_q8, moe_ids, moe_wts, lw.bd_exps, proj_out, meta_buf});
    } else if (auto* gd = fast_iq4xs(td.type) ? nullptr : ensure_moe_grid(td.type)) {
      push(list, get_kernel(moe_mod(td.type), cfg_dn, sd),
           {wd, gd, moe_q8, moe_ids, moe_wts, proj_out, meta_buf});
    } else {
      push(list, get_kernel(moe_mod(td.type), cfg_dn, sd),
           {wd, is_quant_type(td.type) ? moe_q8 : moe_inter, moe_ids, moe_wts, proj_out, meta_buf});
    }
    if (!fused_down_res_prenorm && lw.bd_exps &&
        !(use_fast_moe && td.type == 39 && env_flag("STRATA_HRX_FUSE_MOE_DOWN_BIAS", true) &&
          !(use_pf_grouped_wmma || (use_pf_grouped && pmd)))) {
      push(list, get_kernel("dense_moe_ops.loom", cfg_dn, "dm_moe_add_down_bias_f32"),
           {proj_out, lw.bd_exps, moe_ids, moe_wts, meta_buf});
    }
  }

  bool can_fuse_post_pre_decode_attn(uint32_t l) const {
    if (layers[l].is_moe || !layers[l].post_attn_norm || !layers[l].ffn_norm) return false;
    std::string pfx = "blk." + std::to_string(l) + ".";
    return is_quant_type(tmeta.at(pfx + "ffn_gate.weight").type) &&
           is_quant_type(tmeta.at(pfx + "ffn_up.weight").type);
  }

  bool can_fuse_post_pre_decode_ffn(uint32_t l) const {
    if (l + 1 >= cfg.n_layer || !layers[l].post_ffn_norm || !layers[l + 1].attn_norm) return false;
    if (layers[l].layer_output_scale != nullptr || layers[l].ple_inp_gate != nullptr) return false;
    std::string npfx = "blk." + std::to_string(l + 1) + ".";
    auto itk = tmeta.find(npfx + "attn_k.weight");
    auto itv = tmeta.find(npfx + "attn_v.weight");
    return is_quant_type(tmeta.at(npfx + "attn_q.weight").type) &&
           (itk == tmeta.end() || is_quant_type(itk->second.type)) &&
           (itv == tmeta.end() || is_quant_type(itv->second.type)) &&
           (!has_attn_gate || is_quant_type(tmeta.at(npfx + "attn_gate.weight").type));
  }

  bool can_fuse_res_prenorm_decode_attn(uint32_t l) const {
    if (layers[l].is_moe || layers[l].post_attn_norm || !layers[l].ffn_norm || (cfg.n_embd % 32) != 0) return false;
    std::string pfx = "blk." + std::to_string(l) + ".";
    return is_quant_type(tmeta.at(pfx + "ffn_gate.weight").type) &&
           is_quant_type(tmeta.at(pfx + "ffn_up.weight").type);
  }

  bool can_fuse_res_prenorm_f32_decode_attn(uint32_t l) const {
    return layers[l].is_moe && !layers[l].post_attn_norm && layers[l].ffn_norm &&
           (hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_FAST_NORM", true) &&
           env_flag("STRATA_HRX_MOE_NORM_FUSE", true) &&
           cfg.n_embd >= 256 && cfg.n_embd <= 8192 && (cfg.n_embd % 32) == 0;
  }

  bool can_fuse_res_prenorm_decode_ffn(uint32_t l) const {
    if (l + 1 >= cfg.n_layer || layers[l].post_ffn_norm || !layers[l + 1].attn_norm || (cfg.n_embd % 32) != 0) return false;
    if (layers[l].layer_output_scale != nullptr || layers[l].ple_inp_gate != nullptr) return false;
    std::string npfx = "blk." + std::to_string(l + 1) + ".";
    auto itk = tmeta.find(npfx + "attn_k.weight");
    auto itv = tmeta.find(npfx + "attn_v.weight");
    return is_quant_type(tmeta.at(npfx + "attn_q.weight").type) &&
           (itk == tmeta.end() || is_quant_type(itk->second.type)) &&
           (itv == tmeta.end() || is_quant_type(itv->second.type)) &&
           (!has_attn_gate || is_quant_type(tmeta.at(npfx + "attn_gate.weight").type));
  }

  bool can_fuse_post_q8_decode_attn(uint32_t l) const {
    if (layers[l].is_moe || !layers[l].post_attn_norm || layers[l].ffn_norm || (cfg.n_embd % 32) != 0) return false;
    std::string pfx = "blk." + std::to_string(l) + ".";
    return is_quant_type(tmeta.at(pfx + "ffn_gate.weight").type) &&
           is_quant_type(tmeta.at(pfx + "ffn_up.weight").type);
  }

  bool can_fuse_post_q8_decode_ffn_next(uint32_t l) const {
    if (l + 1 >= cfg.n_layer || !layers[l].post_ffn_norm || layers[l + 1].attn_norm || (cfg.n_embd % 32) != 0) return false;
    if (layers[l].layer_output_scale != nullptr || layers[l].ple_inp_gate != nullptr) return false;
    std::string npfx = "blk." + std::to_string(l + 1) + ".";
    auto itk = tmeta.find(npfx + "attn_k.weight");
    auto itv = tmeta.find(npfx + "attn_v.weight");
    return is_quant_type(tmeta.at(npfx + "attn_q.weight").type) &&
           (itk == tmeta.end() || is_quant_type(itk->second.type)) &&
           (itv == tmeta.end() || is_quant_type(itv->second.type)) &&
           (!has_attn_gate || is_quant_type(tmeta.at(npfx + "attn_gate.weight").type));
  }

  bool can_fuse_res_rn_scale_prenorm_decode_ffn(uint32_t l) const {
    if (hrx_hal_runtime_is_gfx12(rt) == 0 || !env_flag("STRATA_HRX_FAST_NORM", true)) return false;
    if (cfg.n_embd < 256 || (cfg.n_embd % 256) != 0 || cfg.n_embd > 8192) return false;
    const auto& lw = layers[l];
    bool has_layer_ple = (has_ple && lw.ple_inp_gate && lw.ple_proj);
    if (!has_layer_ple || !lw.ple_post_norm || !lw.layer_output_scale) return false;
    if (l + 1 < cfg.n_layer) {
      if (!layers[l + 1].attn_norm) return false;
      std::string npfx = "blk." + std::to_string(l + 1) + ".";
      auto itk = tmeta.find(npfx + "attn_k.weight");
      auto itv = tmeta.find(npfx + "attn_v.weight");
      return is_quant_type(tmeta.at(npfx + "attn_q.weight").type) &&
             (itk == tmeta.end() || is_quant_type(itk->second.type)) &&
             (itv == tmeta.end() || is_quant_type(itv->second.type)) &&
             (!has_attn_gate || is_quant_type(tmeta.at(npfx + "attn_gate.weight").type));
    }
    return b_output_norm != nullptr && is_quant_type(tmeta.at(lm_head_name).type);
  }

  void emit_layer(std::vector<DispatchItem>& list, uint32_t l,
                  hrx_hal_buffer_t* wq, hrx_hal_buffer_t* wk, hrx_hal_buffer_t* wv,
                  hrx_hal_buffer_t* wo, hrx_hal_buffer_t* wg, hrx_hal_buffer_t* wu,
                  hrx_hal_buffer_t* wd, hrx_hal_buffer_t* wgate = nullptr) {
    std::string pfx = "blk." + std::to_string(l) + ".";
    auto& lw = layers[l];
    uint32_t l_hd = cfg.layer_head_dim((int)l);
    uint32_t l_nkv = cfg.layer_n_head_kv((int)l);
    uint32_t l_qdim = cfg.layer_q_dim((int)l);
    uint32_t l_kvdim = cfg.layer_kv_dim((int)l);
    std::string dc = base_dt_cfg_for_layer(l);
    auto* k_norm_q8 = fast_rmsnorm_q8_kernel(dc);
    const KvType l_kvt = layer_kv_type(l);
    const size_t fp8_pad = (l_kvt == KV_FP8) ? kv_fp8_row_pad_bytes() : 0ULL;
    std::string dc_kv = (fp8_pad > 0)
        ? (dc + "config.def @dt.kv_row_pad = " + std::to_string(fp8_pad) + " : index\n") : dc;
    const char* kv_wr_mod = (l_kvt == KV_FP8) ? "dense_kv_fp8.loom"
                          : (l_kvt == KV_Q4ROT) ? "dense_kv_q4rot.loom"
                          : "dense_transformer_ops.loom";
    const char* kv_wr_sym = (l_kvt == KV_F16) ? "dt_qknorm_rope_kv_write_f16"
                          : (l_kvt == KV_Q8_0) ? "dt_qknorm_rope_kv_write_q8_0"
                          : (l_kvt == KV_Q4_0) ? "dt_qknorm_rope_kv_write_q4_0"
                          : (l_kvt == KV_Q4ROT) ? "q4rot_qknorm_rope_write"
                          : (l_kvt == KV_FP8) ? "fp8kv_qknorm_rope_write"
                          : "dt_qknorm_rope_kv_write_f32_ring";
    const char* gqa_sym = (l_kvt == KV_F16) ? "dt_gqa_attn_f16kv"
                        : (l_kvt == KV_Q8_0) ? "dt_gqa_attn_q8kv"
                        : (l_kvt == KV_Q4_0) ? "dt_gqa_attn_q4kv"
                        : (l_kvt == KV_Q4ROT) ? "q4rot_gqa_attn"
                        : (l_kvt == KV_FP8) ? "fp8kv_gqa_attn"
                        : "dt_gqa_attn_f32kv_ring";
    auto* k_qknorm_rope = get_kernel(kv_wr_mod, dc_kv, kv_wr_sym);
    auto* k_gqa = get_kernel(kv_wr_mod, dc_kv, gqa_sym);
    auto* k_q_qdim = get_kernel("dense_gemvs.loom", "config.def @dg.cols = " + std::to_string(l_qdim) + " : index\n", "quantize_f32_to_q8_1");
    auto* k_res_add = get_kernel("dense_transformer_ops.loom", dc, "dt_residual_add_f32");
    hrx_hal_kernel_t* k_res_add_scaled = nullptr;
    if (cfg.residual_scale != 1.0f) {
      std::string ac = "config.def @ae.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @ae.wg = 256 : index\n";
      k_res_add_scaled = get_kernel("dense_arch_ext.loom", ac, "dt_residual_scaled_add_f32");
    }
    auto* k_res_rn = get_kernel("dense_transformer_ops.loom", dc, "dt_residual_rmsnorm_add_f32");
    auto* k_act_q8 = get_kernel("dense_transformer_ops.loom", dc, cfg.is_geglu() ? "dt_geglu_q8_1" : "dt_swiglu_q8_1");
    bool prev_fused_prenorm = (l > 0 && (can_fuse_post_pre_decode_ffn(l - 1) ||
                                         can_fuse_res_prenorm_decode_ffn(l - 1) ||
                                         can_fuse_post_q8_decode_ffn_next(l - 1) ||
                                         can_fuse_res_rn_scale_prenorm_decode_ffn(l - 1) ||
                                         can_fuse_moe_down_res_prenorm(l - 1, 1)));
    std::string pe_embd_cfg = "config.def @pe.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @pe.wg = 256 : index\n";

    // 0. Gemma 4 PLE input preparation at layer 0 (before layer 0 modifies b_x)
    bool l0_norm_q8_emitted = false;
    if (l == 0 && has_ple) {
      const bool ple_proj_quant = is_quant_type(tmeta.at("per_layer_model_proj.weight").type);
      std::ostringstream pc_ple;
      pc_ple << "config.def @ple.n_layer = " << cfg.n_layer << " : index\n"
             << "config.def @ple.dim = " << cfg.ple_dim << " : index\n"
             << "config.def @ple.wg = 256 : index\n";
      if (ple_proj_quant) {
        auto* k_q_embd = get_kernel("dense_gemvs.loom", "config.def @dg.cols = " + std::to_string(cfg.n_embd) + " : index\n", "quantize_f32_to_q8_1");
        push(list, k_q_embd, {b_x, b_q8_embd});
        emit_gemv_q8(list, tmeta.at("per_layer_model_proj.weight"), b_ple_model_proj, b_q8_embd, b_ple_proj, b_x, false);
        if (!prev_fused_prenorm && lw.attn_norm) {
          push(list, k_norm_q8, {b_x, lw.attn_norm, b_xn, b_q8_embd, b_params_norm});
          l0_norm_q8_emitted = true;
        }
      } else {
        if (!prev_fused_prenorm && lw.attn_norm) {
          push(list, k_norm_q8, {b_x, lw.attn_norm, b_xn, b_q8_embd, b_params_norm});
          l0_norm_q8_emitted = true;
        }
        emit_gemv_q8(list, tmeta.at("per_layer_model_proj.weight"), b_ple_model_proj, b_q8_embd, b_ple_proj, b_x, false);
      }
      push(list, get_kernel("gemma4_ple.loom", pc_ple.str(), "dt_ple_prep_f32"),
           {b_ple_proj, b_ple_tok, b_ple_proj_norm, b_ple_in, b_params_ple});
    }

    // 1. Pre-attn RMSNorm + Q8_1 (or direct Q8_1 quantize for Post-Norm-only OLMo-2)
    hrx_hal_buffer_t* x_attn_f32 = lw.attn_norm ? b_xn : b_x;
    if (!prev_fused_prenorm && !l0_norm_q8_emitted) {
      if (lw.attn_norm) {
        push(list, k_norm_q8, {b_x, lw.attn_norm, b_xn, b_q8_embd, b_params_norm});
      } else {
        auto* k_q_embd = get_kernel("dense_gemvs.loom", "config.def @dg.cols = " + std::to_string(cfg.n_embd) + " : index\n", "quantize_f32_to_q8_1");
        push(list, k_q_embd, {b_x, b_q8_embd});
      }
    }
    // 2. Q / K / V (/ optional attn_gate) projections (+ optional QKV biases for Qwen2/Qwen2.5/gpt-oss)
    const bool fuse_qkv_bias = (lw.bq && lw.bk && lw.bv && !lw.k_eq_v && lw.kv_donor < 0 &&
                                !lw.qk_norm_whole && l_kvt == KV_F16 &&
                                env_flag("STRATA_HRX_FUSE_QKV_BIAS", true));
    emit_gemv_q8(list, tmeta.at(pfx + "attn_q.weight"), wq, b_q8_embd, b_q, x_attn_f32, (wq == lw.wq) && ((lw.rp_mask & (1u << 0)) != 0));
    if (lw.bq && !fuse_qkv_bias) {
      std::string bc = "config.def @dt.bias_len = " + std::to_string(l_qdim) + " : index\n";
      push(list, get_kernel("dense_transformer_ops.loom", bc, "dt_add_bias_f32"), {b_q, lw.bq});
    }
    if (lw.kv_donor < 0) {
      emit_gemv_q8(list, tmeta.at(pfx + "attn_k.weight"), wk, b_q8_embd, b_k, x_attn_f32, (wk == lw.wk) && ((lw.rp_mask & (1u << 1)) != 0));
      if (lw.bk && !fuse_qkv_bias) {
        std::string bc = "config.def @dt.bias_len = " + std::to_string(l_kvdim) + " : index\n";
        push(list, get_kernel("dense_transformer_ops.loom", bc, "dt_add_bias_f32"), {b_k, lw.bk});
      }
      if (!lw.k_eq_v) {
        emit_gemv_q8(list, tmeta.at(pfx + "attn_v.weight"), wv, b_q8_embd, b_v, x_attn_f32, (wv == lw.wv) && ((lw.rp_mask & (1u << 2)) != 0));
        if (lw.bv && !fuse_qkv_bias) {
          std::string bc = "config.def @dt.bias_len = " + std::to_string(l_kvdim) + " : index\n";
          push(list, get_kernel("dense_transformer_ops.loom", bc, "dt_add_bias_f32"), {b_v, lw.bv});
        }
      }
      if ((lw.k_eq_v || cfg.use_v_norm()) &&
          !(l_kvt == KV_F16 && env_flag("STRATA_HRX_FUSE_VNORM", true))) {
        std::ostringstream vc;
        vc << "config.def @ae.n_kv = " << l_nkv << " : index\n"
           << "config.def @ae.head_dim = " << l_hd << " : index\n"
           << "config.def @ae.wg = 256 : index\n";
        push(list, get_kernel("dense_arch_ext.loom", vc.str(), "dt_vnorm_f32"),
             {lw.k_eq_v ? b_k : b_v, b_v, b_params_norm});
      }
    }
    // 3. Optional QK-Norm (whole-vector for OLMo-2 or per-head fused) + RoPE + KV Cache write
    // Schedule attn_gate alongside qknorm_rope so Q/K/V unblock attention prep while gate overlaps.
    if (lw.qk_norm_whole) {
      if (l_qdim == l_kvdim && lw.kv_donor < 0 && env_flag("STRATA_HRX_QK_NORM_FUSE", true)) {
        std::string ac_q = "config.def @ae.dim = " + std::to_string(l_qdim) + " : index\nconfig.def @ae.wg = 256 : index\n";
        push(list, get_kernel("dense_arch_ext.loom", ac_q, "dt_rmsnorm_qk_inplace_f32"),
             {b_q, b_k, lw.q_norm, lw.k_norm, b_params_norm});
      } else {
        std::string ac_q = "config.def @ae.dim = " + std::to_string(l_qdim) + " : index\nconfig.def @ae.wg = 256 : index\n";
        std::string ac_k = "config.def @ae.dim = " + std::to_string(l_kvdim) + " : index\nconfig.def @ae.wg = 256 : index\n";
        push(list, get_kernel("dense_arch_ext.loom", ac_q, "dt_rmsnorm_inplace_f32"), {b_q, lw.q_norm, b_params_norm});
        push(list, get_kernel("dense_arch_ext.loom", ac_k, "dt_rmsnorm_inplace_f32"), {b_k, lw.k_norm, b_params_norm});
      }
    }
    bool has_qk = (lw.q_norm != nullptr && (lw.k_norm != nullptr || lw.kv_donor >= 0) && !lw.qk_norm_whole);
    hrx_hal_buffer_t* qn_fb = lw.attn_norm ? lw.attn_norm : b_output_norm;
    hrx_hal_buffer_t* qn = has_qk ? lw.q_norm : qn_fb;
    hrx_hal_buffer_t* kn = has_qk ? (lw.k_norm ? lw.k_norm : lw.q_norm) : qn_fb;
    hrx_hal_buffer_t* cs_buf = cfg.layer_is_global((int)l) ? b_cos_sin_global : b_cos_sin_swa;
    hrx_hal_buffer_t* kc_wr = (lw.kv_donor >= 0) ? b_kv_discard : lw.kcache;
    hrx_hal_buffer_t* vc_wr = (lw.kv_donor >= 0) ? b_kv_discard : lw.vcache;
    if (fuse_qkv_bias) {
      push(list, get_kernel("dense_transformer_ops.loom", dc, "dt_qknorm_rope_kv_write_f16_bias"),
           {b_q, b_k, b_v, qn, kn, cs_buf, kc_wr, vc_wr, b_pos,
            layer_qk_flags5[l], lw.bq, lw.bk, lw.bv});
    } else {
      push(list, k_qknorm_rope, {b_q, b_k, b_v, qn, kn, cs_buf, kc_wr, vc_wr, b_pos,
                                 layer_qk_flags5[l]});
    }
    if (wgate) {
      emit_gemv_q8(list, tmeta.at(pfx + "attn_gate.weight"), wgate, b_q8_embd, b_attn_gate, x_attn_f32, (wgate == lw.wgate) && ((lw.rp_mask & (1u << 4)) != 0));
    }
    // 4+5. GQA Decode Attention (+ optional fused Combine + [sigmoid(gate)] + Q8_1) -> O projection
    bool gqa_fused_q8 = false;
    const int fused_gqa_max_seq = [&]() {
      const char* e = std::getenv("STRATA_HRX_FUSED_GQA_MAX_SEQ");
      return (e && *e) ? std::atoi(e) : 2048;
    }();
    const bool use_fused_gqa_q8 =
        !lw.attn_sinks && (hrx_hal_runtime_is_gfx12(rt) != 0) &&
        (layer_kv_type(l) == KV_F16) && (layer_kv_loc[l] == LOC_VRAM) &&
        use_gqa_combine_q8() &&
        (fused_gqa_max_seq <= 0 || layer_kv_cap[l] <= fused_gqa_max_seq) &&
        (l_hd == 128 || ((l_hd == 256 || l_hd == 512) && env_flag("STRATA_HRX_FUSED_GQA_HD256", true))) &&
        ((uint32_t)layer_kv_cap[l] >= 24) &&
        is_quant_type(tmeta.at(pfx + "attn_output.weight").type) &&
        env_flag("STRATA_HRX_FUSED_GQA_Q8", true);
    if (use_fused_gqa_q8) {
      std::string ac = "config.def @dt.n_head = " + std::to_string(cfg.n_head) + " : index\nconfig.def @dt.n_kv = " + std::to_string(l_nkv) +
                       " : index\nconfig.def @dt.head_dim = " + std::to_string(l_hd) + " : index\nconfig.def @dt.max_seq = " + std::to_string(cfg.max_seq) +
                       " : index\nconfig.def @dt.kv_split = " + std::to_string(std::max(1, dec_kv_split)) + " : index\n";
      if (wgate) {
        push(list, get_kernel("dense_decode_attn_gfx12.loom", ac, "dt_gqa_attn_f16kv_gated_q8_1"),
             {b_q, lw.kcache, lw.vcache, b_attn_gate, b_q8_qdim, b_pos, layer_attn_params4[l]});
      } else {
        push(list, get_kernel("dense_decode_attn_gfx12.loom", ac, "dt_gqa_attn_f16kv_q8_1"),
             {b_q, lw.kcache, lw.vcache, b_q8_qdim, b_pos, layer_attn_params4[l]});
      }
      gqa_fused_q8 = true;
    } else if (lw.attn_sinks) {
      if ((hrx_hal_runtime_is_gfx12(rt) != 0) && (layer_kv_type(l) == KV_F16) && (l_hd == 64) &&
          !wgate && is_quant_type(tmeta.at(pfx + "attn_output.weight").type) &&
          env_flag("STRATA_HRX_FUSED_SINKS_Q8", true)) {
        std::string ac = "config.def @dt.n_head = " + std::to_string(cfg.n_head) + " : index\nconfig.def @dt.n_kv = " + std::to_string(l_nkv) +
                         " : index\nconfig.def @dt.head_dim = " + std::to_string(l_hd) + " : index\nconfig.def @dt.max_seq = " + std::to_string(cfg.max_seq) +
                         " : index\nconfig.def @dt.kv_split = 1 : index\n";
        push(list, get_kernel("dense_decode_attn_hd64_gfx12.loom", ac, "dm_gqa_decode_sinks_f16kv_q8_1_hd64"),
             {b_q, lw.kcache, lw.vcache, b_q8_qdim, lw.attn_sinks, b_pos, layer_attn_params4[l]});
        gqa_fused_q8 = true;
      } else {
        emit_gqa_sinks_decode(list, l, b_q, lw.kcache, lw.vcache, b_attn_out, lw.attn_sinks, b_pos, layer_attn_params4[l]);
      }
    } else if (dec_kv_split > 1 && b_kv_part && (layer_kv_type(l) == KV_F16 || layer_kv_type(l) == KV_Q8_0 || layer_kv_type(l) == KV_Q4_0 || layer_kv_type(l) == KV_FP8 || layer_kv_type(l) == KV_Q4ROT)) {
      std::string dcs = dc_kv + "config.def @dt.kv_split = " + std::to_string(dec_kv_split) + " : index\n";
      const char* sp_mod = (layer_kv_type(l) == KV_FP8) ? "dense_kv_fp8.loom"
                         : (layer_kv_type(l) == KV_Q4ROT) ? "dense_kv_q4rot.loom"
                         : "dense_transformer_ops.loom";
      const bool fast_q4rot_split =
          (layer_kv_type(l) == KV_Q4ROT) && (l_hd == 128) &&
          ((uint32_t)layer_kv_cap[l] >= 16) && (cfg.max_seq >= 16) &&
          (hrx_hal_runtime_is_gfx12(rt) != 0) &&
          env_flag("STRATA_HRX_Q4ROT_FAST_SPLIT", true);
      const bool use_q4rot_qt2 =
          fast_q4rot_split && (l_nkv > 0) && ((cfg.n_head % l_nkv) == 0) &&
          (((cfg.n_head / l_nkv) % 2) == 0) &&
          env_flag("STRATA_HRX_Q4ROT_QT2", true);
      const char* sp_sym = (layer_kv_type(l) == KV_F16) ? "dt_gqa_attn_f16kv_split"
                         : (layer_kv_type(l) == KV_Q8_0) ? "dt_gqa_attn_q8kv_split"
                         : (layer_kv_type(l) == KV_FP8) ? "fp8kv_gqa_attn_split"
                         : (layer_kv_type(l) == KV_Q4ROT)
                               ? (use_q4rot_qt2 ? "q4rot_gqa_attn_split_fast_hd128_qt2"
                                  : (fast_q4rot_split ? "q4rot_gqa_attn_split_fast_hd128" : "q4rot_gqa_attn_split"))
                         : "dt_gqa_attn_q4kv_split";
      const bool fast_attn_hd64_fp8 = (fp8_pad == 0) &&
          (hrx_hal_runtime_is_gfx12(rt) != 0) && (layer_kv_type(l) == KV_FP8) && (l_hd == 64) &&
          ((uint32_t)layer_kv_cap[l] >= 16) &&
          (std::getenv("STRATA_HRX_FAST_ATTN") && *std::getenv("STRATA_HRX_FAST_ATTN")
               ? std::atoi(std::getenv("STRATA_HRX_FAST_ATTN")) != 0
               : (layer_kv_loc[l] == LOC_VRAM));
      const bool fast_attn = (fp8_pad == 0) && !fast_attn_hd64_fp8 &&
                             use_fast_split_attn(hrx_hal_runtime_is_gfx12(rt) != 0,
                                                 layer_kv_type(l) == KV_F16 || layer_kv_type(l) == KV_Q8_0 || layer_kv_type(l) == KV_FP8,
                                                 l_hd, (uint32_t)layer_kv_cap[l],
                                                 layer_kv_loc[l] == LOC_VRAM, std::getenv("STRATA_HRX_FAST_ATTN"));
      const int gqa_qtile_env = [&]() {
        const char* eq = std::getenv("STRATA_HRX_GQA_QTILE");
        return (eq && *eq) ? std::atoi(eq) : 2;
      }();
      const bool use_qt2 = fast_attn && (l_hd == 128) && (l_nkv > 0) && ((cfg.n_head % l_nkv) == 0) &&
                           (((cfg.n_head / l_nkv) % 2) == 0) && (gqa_qtile_env == 2);
      const bool use_kv_nt = use_qt2 && env_flag("STRATA_HRX_KV_NT", false);
      const char* fast_sym = !use_qt2 ? sp_sym
                           : (layer_kv_type(l) == KV_F16) ? (use_kv_nt ? "dt_gqa_attn_f16kv_split_qt2_nt" : "dt_gqa_attn_f16kv_split_qt2")
                           : (layer_kv_type(l) == KV_Q8_0) ? "dt_gqa_attn_q8kv_split_qt2"
                           : (use_kv_nt ? "fp8kv_gqa_attn_split_qt2_nt" : "fp8kv_gqa_attn_split_qt2");
      std::string ac = "config.def @dt.n_head = " + std::to_string(cfg.n_head) + " : index\nconfig.def @dt.n_kv = " + std::to_string(l_nkv) +
                       " : index\nconfig.def @dt.head_dim = " + std::to_string(l_hd) + " : index\nconfig.def @dt.max_seq = " + std::to_string(cfg.max_seq) +
                       " : index\nconfig.def @dt.kv_split = " + std::to_string(dec_kv_split) + " : index\n";
      push(list, fast_attn_hd64_fp8
                     ? get_kernel("dense_decode_attn_hd64_gfx12.loom", ac, "fp8kv_gqa_attn_split_hd64")
                     : (fast_attn ? get_kernel("dense_decode_attn_gfx12.loom", ac, fast_sym)
                                  : get_kernel(sp_mod, dcs, sp_sym)),
           {b_q, lw.kcache, lw.vcache, b_kv_part, b_pos, layer_attn_params4[l]});
      const char* cb_mod = (layer_kv_type(l) == KV_Q4ROT) ? "dense_kv_q4rot.loom" : "dense_transformer_ops.loom";
      const char* cb_gated_sym = (layer_kv_type(l) == KV_Q4ROT) ? "q4rot_split_combine_gated_q8_1" : "dt_gqa_split_combine_gated_q8_1";
      const char* cb_q8_sym = (layer_kv_type(l) == KV_Q4ROT) ? "q4rot_split_combine_q8_1" : "dt_gqa_split_combine_q8_1";
      const char* cb_sym = (layer_kv_type(l) == KV_Q4ROT) ? "q4rot_split_combine" : "dt_gqa_split_combine";
      if (use_gqa_combine_q8() && (l_hd % 32) == 0 &&
          is_quant_type(tmeta.at(pfx + "attn_output.weight").type)) {
        if (wgate) {
          push(list, get_kernel(cb_mod, dcs, cb_gated_sym),
               {b_kv_part, b_attn_gate, b_q8_qdim});
        } else {
          push(list, get_kernel(cb_mod, dcs, cb_q8_sym),
               {b_kv_part, b_q8_qdim});
        }
        gqa_fused_q8 = true;
      } else {
        push(list, get_kernel(cb_mod, dcs, cb_sym), {b_kv_part, b_attn_out});
      }
    } else {
      push(list, k_gqa, {b_q, lw.kcache, lw.vcache, b_attn_out, b_pos, layer_attn_params4[l]});
    }
    if (!gqa_fused_q8) {
      if (wgate) {
        push(list, get_kernel("dense_transformer_ops.loom", dc, "dt_gated_attn_to_q8_1"),
             {b_attn_out, b_attn_gate, b_q8_qdim});
      } else {
        push(list, k_q_qdim, {b_attn_out, b_q8_qdim});
      }
    }
    emit_gemv_q8(list, tmeta.at(pfx + "attn_output.weight"), wo, b_q8_qdim, b_proj_out, b_attn_out, (wo == lw.wo) && ((lw.rp_mask & (1u << 3)) != 0));
    const bool fuse_bo_res_prenorm = lw.bo &&
                                     !can_fuse_post_pre_decode_attn(l) &&
                                     !can_fuse_res_prenorm_decode_attn(l) &&
                                     can_fuse_res_prenorm_f32_decode_attn(l);
    if (lw.bo && !fuse_bo_res_prenorm) {
      std::string bc = "config.def @dt.bias_len = " + std::to_string(cfg.n_embd) + " : index\n";
      push(list, get_kernel("dense_transformer_ops.loom", bc, "dt_add_bias_f32"), {b_proj_out, lw.bo});
    }
    // 6+7. Residual (+ optional fused Post-Attn RMSNorm + Pre-FFN RMSNorm + Q8_1)
    if (can_fuse_post_pre_decode_attn(l)) {
      push(list, fused_post_pre_norm_kernel(dc),
           {b_x, b_proj_out, lw.post_attn_norm, lw.ffn_norm, b_q8_embd, b_params_post_pre_norm});
    } else if (can_fuse_res_prenorm_decode_attn(l)) {
      push(list, fast_res_prenorm_kernel(pe_embd_cfg),
           {b_x, b_proj_out, lw.ffn_norm, b_q8_embd, b_params_res_scale});
    } else if (can_fuse_res_prenorm_f32_decode_attn(l)) {
      std::string nc = "config.def @dn.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @dn.wg = 256 : index\n";
      if (fuse_bo_res_prenorm) {
        push(list, get_kernel("dense_decode_norm_gfx12.loom", nc, "dn_res_scaled_prenorm_f32_q8_1_tail_bias"),
             {b_x, b_proj_out, lw.bo, lw.ffn_norm, b_xn, b_q8_embd, b_params_res_scale});
      } else {
        const char* sym = ((cfg.n_embd % 256) == 0) ? "dn_res_scaled_prenorm_f32_q8_1" : "dn_res_scaled_prenorm_f32_q8_1_tail";
        push(list, get_kernel("dense_decode_norm_gfx12.loom", nc, sym),
             {b_x, b_proj_out, lw.ffn_norm, b_xn, b_q8_embd, b_params_res_scale});
      }
    } else if (can_fuse_post_q8_decode_attn(l)) {
      if (hrx_hal_runtime_is_gfx12(rt) != 0 && env_flag("STRATA_HRX_FAST_NORM", true)) {
        std::string nc = "config.def @dn.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @dn.wg = 256 : index\n";
        push(list, get_kernel("dense_decode_norm_gfx12.loom", nc, "dn_postnorm_res_q8_1"),
             {b_x, b_proj_out, lw.post_attn_norm, b_q8_embd, b_params_post_norm});
      } else {
        push(list, get_kernel("dense_perf_ext.loom", pe_embd_cfg, "dt_postnorm_res_q8_1"),
             {b_x, b_proj_out, lw.post_attn_norm, b_q8_embd, b_params_post_norm});
      }
    } else {
      if (lw.post_attn_norm) {
        push(list, k_res_rn, {b_x, b_proj_out, lw.post_attn_norm, b_params_post_norm});
      } else if (k_res_add_scaled) {
        push(list, k_res_add_scaled, {b_x, b_proj_out, b_params_res_scale});
      } else {
        push(list, k_res_add, {b_x, b_proj_out});
      }
      if (lw.ffn_norm) {
        push(list, k_norm_q8, {b_x, lw.ffn_norm, b_xn, b_q8_embd, b_params_norm});
      } else {
        auto* k_q_embd = get_kernel("dense_gemvs.loom", "config.def @dg.cols = " + std::to_string(cfg.n_embd) + " : index\n", "quantize_f32_to_q8_1");
        push(list, k_q_embd, {b_x, b_q8_embd});
      }
    }
    // 8. FFN gate & up -> GeGLU/SwiGLU + Q8_1 -> down (or MoE Router + Expert FFN)
    bool fused_moe_down_norm = false;
    if (lw.is_moe) {
      hrx_hal_buffer_t* x_ffn_f32 = lw.ffn_norm ? b_xn : b_x;
      hrx_hal_buffer_t* next_w = (l + 1 < cfg.n_layer) ? layers[l + 1].attn_norm : b_output_norm;
      const bool try_fuse_dn = can_fuse_moe_down_res_prenorm(l, 1);
      emit_moe_ffn(list, l, wg, wu, wd, x_ffn_f32, b_q8_embd,
                   b_moe_ids, b_moe_wts, b_moe_gate, b_moe_up, b_moe_inter, b_moe_q8,
                   b_proj_out, b_moe_meta_1, 1,
                   try_fuse_dn ? b_x : nullptr,
                   try_fuse_dn ? next_w : nullptr,
                   try_fuse_dn ? b_q8_embd : nullptr,
                   &fused_moe_down_norm);
    } else {
      const auto& tgd = tmeta.at(pfx + "ffn_gate.weight");
      const auto& tud = tmeta.at(pfx + "ffn_up.weight");
      bool rp_g = (wg == lw.wg) && ((lw.rp_mask & (1u << 5)) != 0);
      bool rp_u = (wu == lw.wu) && ((lw.rp_mask & (1u << 6)) != 0);
      const char* gu_q8_sym = select_ffn_gu_q8_sym(tgd.type, tud.type, rp_g, rp_u, tgd.dims[0], tud.dims[0],
                                                   tgd.dims[1], tud.dims[1],
                                                   use_ffn_gu_q8() && is_quant_type(tmeta.at(pfx + "ffn_down.weight").type));
      const char* gu_sym = gu_q8_sym ? gu_q8_sym
                                     : select_ffn_gu_sym(tgd.type, tud.type, rp_g, rp_u, tgd.dims[0], tud.dims[0],
                                                         tgd.dims[1], tud.dims[1], use_ffn_gu_fused());
      if (gu_sym && tgd.dims[1] == cfg.layer_n_ff((int)l)) {
        std::ostringstream gc;
        gc << "config.def @gu.rows = " << tgd.dims[1] << " : index\n"
           << "config.def @gu.bpr = " << (tgd.dims[0] / 256) << " : index\n"
           << "config.def @gu.wg = 256 : index\n"
           << "config.def @gu.act = " << (cfg.is_geglu() ? 1 : 0) << " : index\n";
        hrx_hal_buffer_t* grid = nullptr;
        if (!rp_g && tgd.type == 21) {
          if (!b_iq3s_grid) b_iq3s_grid = upload_new_vram(kIq3sGridU32, sizeof(kIq3sGridU32));
          grid = b_iq3s_grid;
        } else if (!rp_g && tgd.type == 18) {
          if (!b_iq3xxs_grid) b_iq3xxs_grid = upload_new_vram(kIq3xxsGridU32, sizeof(kIq3xxsGridU32));
          grid = b_iq3xxs_grid;
        } else if (!rp_g && tgd.type == 22) {
          if (!b_iq2s_grid) b_iq2s_grid = upload_new_vram(kIq2sGridU32, sizeof(kIq2sGridU32));
          grid = b_iq2s_grid;
        } else if (!rp_g && tgd.type == 16) {
          if (!b_iq2xxs_grid) b_iq2xxs_grid = upload_new_vram(kIq2xxsGridU32, sizeof(kIq2xxsGridU32));
          grid = b_iq2xxs_grid;
        } else if (!rp_g && tgd.type == 17) {
          if (!b_iq2xs_grid) b_iq2xs_grid = upload_new_vram(kIq2xsGridU32, sizeof(kIq2xsGridU32));
          grid = b_iq2xs_grid;
        } else if (!rp_g && tgd.type == 20) {
          grid = b_iq4xs_pair;
        }
        const char* gu_mod = (rp_g && (tgd.type == repack::kIq2sTypeId || tgd.type == repack::kIq3xxsTypeId))
                                 ? "repack_vperm_gfx12.loom"
                                 : ((!rp_g && (tgd.type == 2 || tgd.type == 20 || tgd.type == 11))
                                        ? "dense_perf_ext.loom"
                                        : ((!rp_g && (tgd.type == 10 || tgd.type == 16 || tgd.type == 17))
                                               ? "dense_gemvs_q2.loom"
                                               : "dense_ffn_fused.loom"));
        const FastGemv* fast_gu = select_fast_gemv(tgd.type, tgd.dims[0], tgd.dims[1], /*gu=*/true,
                                                   gu_q8_sym && !rp_g && fast_gemv_enabled() &&
                                                   (tgd.type != 12 || use_fast_q4k_gu()), fast_gemv_skip());
        const bool use_iq2_g12 = !rp_g && (tgd.type == 16 || tgd.type == 17) && gu_q8_sym &&
                                 (hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_FAST_MOE", true);
        hrx_hal_kernel_t* k_gu = nullptr;
        if (use_iq2_g12) {
          if (tgd.type == 16 && fast_gemv_enabled() && (tgd.dims[1] % 32) == 0 && (tgd.dims[0] % 256) == 0) {
            const bool use_gu_2row = env_flag("STRATA_HRX_IQ2XXS_GU_2ROW", true);
            const char* sym_gu = use_gu_2row ? "gemv_gu_act_iq2_xxs_q8_1_2row_gfx12" : "gemv_gu_act_iq2_xxs_q8_1_pipe_gfx12";
            k_gu = get_kernel("dense_iq2xxs_fast_gfx12.loom",
                              fast_gemv_cfg(tgd.dims[1], tgd.dims[0], cfg.is_geglu() ? 1 : 0),
                              sym_gu);
          } else {
            int i2wg = 256;
            if (const char* ew = std::getenv("STRATA_HRX_IQ2XS_GU_WG")) i2wg = (std::atoi(ew) == 512) ? 512 : 256;
            std::ostringstream dmc;
            dmc << "config.def @dm.rows = " << tgd.dims[1] << " : index\n"
                << "config.def @dm.bpr256 = " << (tgd.dims[0] / 256) << " : index\n"
                << "config.def @dm.wg = " << i2wg << " : index\n"
                << "config.def @dm.norm_topk = " << (cfg.is_geglu() ? 1 : 0) << " : index\n";
            const char* sym_g12 = (tgd.type == 16) ? "gemv_gu_act_iq2_xxs_q8_1_gfx12" : "gemv_gu_act_iq2_xs_q8_1_gfx12";
            k_gu = get_kernel("dense_moe_fast_gfx12.loom", dmc.str(), sym_g12);
          }
        } else {
          k_gu = fast_gu ? get_kernel(fast_gu->mod,
                                      fast_gemv_cfg(tgd.dims[1], tgd.dims[0], cfg.is_geglu() ? 1 : 0), fast_gu->sym)
                         : get_kernel(gu_mod, gc.str(), gu_sym);
        }
        hrx_hal_buffer_t* gu_out = gu_q8_sym ? b_q8_ff : b_ff_gate;
        if (grid) push(list, k_gu, {wg, wu, grid, b_q8_embd, gu_out});
        else push(list, k_gu, {wg, wu, b_q8_embd, gu_out});
        if (!gu_q8_sym) {
          auto* k_q_ff = get_kernel("dense_gemvs.loom", "config.def @dg.cols = " + std::to_string(cfg.layer_n_ff((int)l)) + " : index\n", "quantize_f32_to_q8_1");
          push(list, k_q_ff, {b_ff_gate, b_q8_ff});
        }
      } else {
        hrx_hal_buffer_t* x_ffn_f32 = lw.ffn_norm ? b_xn : b_x;
        emit_gemv_q8(list, tgd, wg, b_q8_embd, b_ff_gate, x_ffn_f32, rp_g);
        emit_gemv_q8(list, tud, wu, b_q8_embd, b_ff_up, x_ffn_f32, rp_u);
        auto* k_act_l = (cfg.layer_n_ff((int)l) == cfg.n_ff)
            ? k_act_q8
            : get_kernel("dense_transformer_ops.loom", base_dt_cfg(0, cfg.layer_n_ff((int)l)), cfg.is_geglu() ? "dt_geglu_q8_1" : "dt_swiglu_q8_1");
        push(list, k_act_l, {b_ff_gate, b_ff_up, b_q8_ff});
      }
      emit_gemv_q8(list, tmeta.at(pfx + "ffn_down.weight"), wd, b_q8_ff, b_proj_out, b_ff_gate, (wd == lw.wd) && ((lw.rp_mask & (1u << 7)) != 0));
    }
    // 9. Residual (+ optional fused Post-FFN RMSNorm / Scaled Residual + next Pre-Attn RMSNorm / Q8_1 / Layer Scale)
    bool has_layer_ple = (has_ple && lw.ple_inp_gate && lw.ple_proj);
    const bool ple_inp_f32_fused =
        has_layer_ple &&
        (tmeta.at(pfx + "inp_gate.weight").type == 0) &&
        !is_quant_type(tmeta.at(pfx + "proj.weight").type) &&
        ((cfg.n_embd % 4) == 0) && env_flag("STRATA_HRX_PLE_FUSE", true);
    const bool ple_res_rn_fused =
        ple_inp_f32_fused && lw.post_ffn_norm && can_fuse_res_rn_scale_prenorm_decode_ffn(l) &&
        env_flag("STRATA_HRX_PLE_RN_FUSE", true);
    bool fused_ple_in_q8 = false;
    bool fused_layer_scale = false;
    if (fused_moe_down_norm) {
      // Already fused: residual add + RMSNorm + Q8_1 in dm_moe_down_combine_*_res_prenorm_q8_1.
    } else if (can_fuse_post_pre_decode_ffn(l)) {
      push(list, fused_post_pre_norm_kernel(dc),
           {b_x, b_proj_out, lw.post_ffn_norm, layers[l + 1].attn_norm, b_q8_embd, b_params_post_pre_norm});
    } else if (can_fuse_res_prenorm_decode_ffn(l)) {
      push(list, fast_res_prenorm_kernel(pe_embd_cfg),
           {b_x, b_proj_out, layers[l + 1].attn_norm, b_q8_embd, b_params_res_scale});
    } else if (can_fuse_post_q8_decode_ffn_next(l)) {
      if (hrx_hal_runtime_is_gfx12(rt) != 0 && env_flag("STRATA_HRX_FAST_NORM", true)) {
        std::string nc = "config.def @dn.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @dn.wg = 256 : index\n";
        push(list, get_kernel("dense_decode_norm_gfx12.loom", nc, "dn_postnorm_res_q8_1"),
             {b_x, b_proj_out, lw.post_ffn_norm, b_q8_embd, b_params_post_norm});
      } else {
        push(list, get_kernel("dense_perf_ext.loom", pe_embd_cfg, "dt_postnorm_res_q8_1"),
             {b_x, b_proj_out, lw.post_ffn_norm, b_q8_embd, b_params_post_norm});
      }
    } else if (ple_res_rn_fused) {
      // Deferred into dt_ple_res_rn_inp_gate_act_f32 below (saves 1 dispatch + 1 barrier per layer).
    } else if (has_layer_ple && lw.post_ffn_norm && (cfg.n_embd % 32) == 0 &&
               is_quant_type(tmeta.at(pfx + "inp_gate.weight").type)) {
      if (hrx_hal_runtime_is_gfx12(rt) != 0 && env_flag("STRATA_HRX_FAST_NORM", true)) {
        std::string nc = "config.def @dn.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @dn.wg = 256 : index\n";
        push(list, get_kernel("dense_decode_norm_gfx12.loom", nc, "dn_postnorm_res_q8_1"),
             {b_x, b_proj_out, lw.post_ffn_norm, b_q8_embd, b_params_post_norm});
      } else {
        push(list, get_kernel("dense_perf_ext.loom", pe_embd_cfg, "dt_postnorm_res_q8_1"),
             {b_x, b_proj_out, lw.post_ffn_norm, b_q8_embd, b_params_post_norm});
      }
      fused_ple_in_q8 = true;
    } else if (!has_layer_ple && lw.post_ffn_norm && lw.layer_output_scale) {
      push(list, get_kernel("dense_perf_ext.loom", pe_embd_cfg, "dt_res_rn_scale_f32"),
           {b_x, b_proj_out, lw.post_ffn_norm, lw.layer_output_scale, b_params_post_norm});
      fused_layer_scale = true;
    } else if (lw.post_ffn_norm) {
      push(list, k_res_rn, {b_x, b_proj_out, lw.post_ffn_norm, b_params_post_norm});
    } else if (k_res_add_scaled) {
      push(list, k_res_add_scaled, {b_x, b_proj_out, b_params_res_scale});
    } else {
      push(list, k_res_add, {b_x, b_proj_out});
    }
    if (has_layer_ple) {
      if (ple_res_rn_fused) {
        int ple_wg = 256;
        if (const char* ew = std::getenv("STRATA_HRX_PLE_WG")) {
          int v = std::atoi(ew);
          if (v == 64 || v == 128 || v == 256) ple_wg = v;
        }
        std::ostringstream pc_ple;
        pc_ple << "config.def @ple.n_layer = " << cfg.n_layer << " : index\n"
               << "config.def @ple.dim = " << cfg.ple_dim << " : index\n"
               << "config.def @ple.embd = " << cfg.n_embd << " : index\n"
               << "config.def @ple.wg = " << ple_wg << " : index\n";
        push(list, get_kernel("gemma4_ple.loom", pc_ple.str(), "dt_ple_res_rn_inp_gate_act_f32"),
             {lw.ple_inp_gate, b_x, b_proj_out, lw.post_ffn_norm, b_ple_in, layer_ple_idx[l],
              b_params_post_norm, b_xn, b_ple_gate});
      } else if (ple_inp_f32_fused) {
        std::ostringstream pc_ple;
        pc_ple << "config.def @ple.n_layer = " << cfg.n_layer << " : index\n"
               << "config.def @ple.dim = " << cfg.ple_dim << " : index\n"
               << "config.def @ple.embd = " << cfg.n_embd << " : index\n"
               << "config.def @ple.wg = 256 : index\n";
        push(list, get_kernel("gemma4_ple.loom", pc_ple.str(), "dt_ple_inp_gate_act_f32"),
             {lw.ple_inp_gate, b_x, b_ple_in, layer_ple_idx[l], b_ple_gate});
      } else {
        if (!fused_ple_in_q8 && is_quant_type(tmeta.at(pfx + "inp_gate.weight").type)) {
          auto* k_q_embd = get_kernel("dense_gemvs.loom", "config.def @dg.cols = " + std::to_string(cfg.n_embd) + " : index\n", "quantize_f32_to_q8_1");
          push(list, k_q_embd, {b_x, b_q8_embd});
        }
        emit_gemv_q8(list, tmeta.at(pfx + "inp_gate.weight"), lw.ple_inp_gate, b_q8_embd, b_ple_gate, b_x, false);
        if ((cfg.ple_dim % 32) == 0 && is_quant_type(tmeta.at(pfx + "proj.weight").type)) {
          std::ostringstream pe_ple;
          pe_ple << "config.def @pe.n_layer = " << cfg.n_layer << " : index\n"
                 << "config.def @pe.dim = " << cfg.ple_dim << " : index\n"
                 << "config.def @pe.wg = 256 : index\n";
          push(list, get_kernel("dense_perf_ext.loom", pe_ple.str(), "dt_ple_gate_act_q8_1"),
               {b_ple_gate, b_ple_in, layer_ple_idx[l], b_ple_q8});
        } else {
          std::ostringstream pc_ple;
          pc_ple << "config.def @ple.n_layer = " << cfg.n_layer << " : index\n"
                 << "config.def @ple.dim = " << cfg.ple_dim << " : index\n"
                 << "config.def @ple.wg = 256 : index\n";
          push(list, get_kernel("gemma4_ple.loom", pc_ple.str(), "dt_ple_gate_act_f32"),
               {b_ple_gate, b_ple_in, layer_ple_idx[l]});
          if (is_quant_type(tmeta.at(pfx + "proj.weight").type)) {
            auto* k_q_ple = get_kernel("dense_gemvs.loom", "config.def @dg.cols = " + std::to_string(cfg.ple_dim) + " : index\n", "quantize_f32_to_q8_1");
            push(list, k_q_ple, {b_ple_gate, b_ple_q8});
          }
        }
      }
      emit_gemv_q8(list, tmeta.at(pfx + "proj.weight"), lw.ple_proj, b_ple_q8, b_proj_out, b_ple_gate, false);
      if (ple_res_rn_fused) {
        hrx_hal_buffer_t* next_w = (l + 1 < cfg.n_layer) ? layers[l + 1].attn_norm : b_output_norm;
        std::string dn_cfg = "config.def @dn.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @dn.wg = 256 : index\n";
        push(list, get_kernel("dense_decode_norm_gfx12.loom", dn_cfg, "dn_res_rn_scale_prenorm_q8_1_src"),
             {b_xn, b_x, b_proj_out, lw.ple_post_norm, lw.layer_output_scale, next_w, b_q8_embd, b_params_post_pre_norm});
        fused_layer_scale = true;
      } else if (can_fuse_res_rn_scale_prenorm_decode_ffn(l)) {
        hrx_hal_buffer_t* next_w = (l + 1 < cfg.n_layer) ? layers[l + 1].attn_norm : b_output_norm;
        std::string dn_cfg = "config.def @dn.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @dn.wg = 256 : index\n";
        push(list, get_kernel("dense_decode_norm_gfx12.loom", dn_cfg, "dn_res_rn_scale_prenorm_q8_1"),
             {b_x, b_proj_out, lw.ple_post_norm, lw.layer_output_scale, next_w, b_q8_embd, b_params_post_pre_norm});
        fused_layer_scale = true;
      } else if (lw.ple_post_norm && lw.layer_output_scale) {
        push(list, get_kernel("dense_perf_ext.loom", pe_embd_cfg, "dt_res_rn_scale_f32"),
             {b_x, b_proj_out, lw.ple_post_norm, lw.layer_output_scale, b_params_post_norm});
        fused_layer_scale = true;
      } else if (lw.ple_post_norm) {
        push(list, k_res_rn, {b_x, b_proj_out, lw.ple_post_norm, b_params_post_norm});
      } else {
        push(list, k_res_add, {b_x, b_proj_out});
      }
    }
    if (lw.layer_output_scale && !fused_layer_scale) {
      std::string sc = "config.def @ae.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @ae.wg = 256 : index\n";
      push(list, get_kernel("dense_arch_ext.loom", sc, "dt_scale_inplace_f32"), {b_x, lw.layer_output_scale});
    }
  }

  void emit_head(std::vector<DispatchItem>& list, bool skip_norm_q8 = false) {
    std::string dc = base_dt_cfg();
    if (!skip_norm_q8) {
      auto* k_norm_q8 = fast_rmsnorm_q8_kernel(dc);
      push(list, k_norm_q8, {b_x, b_output_norm, b_xn, b_q8_embd, b_params_norm});
    }
    emit_gemv_q8(list, tmeta.at(lm_head_name), b_lm_head, b_q8_embd, b_logits, b_xn, false, /*allow_fast=*/use_fast_lm_head());  // also used by prefill
    if (cfg.logit_scale != 1.0f) {
      std::string vc = base_dt_cfg(cfg.vocab_size, cfg.n_ff);
      push(list, get_kernel("dense_transformer_ops.loom", vc, "dt_logit_scale_softcap"), {b_logits, b_params_logit_scale_softcap});
    } else if (cfg.final_softcap > 0.0f) {
      std::string vc = base_dt_cfg(cfg.vocab_size, cfg.n_ff);
      push(list, get_kernel("dense_transformer_ops.loom", vc, "dt_softcap_f32"), {b_logits, b_params_softcap_final});
    }
    push(list, get_kernel("dense_transformer_ops.loom", dc, "dt_argmax_stage1_f32"), {b_logits, b_arg_val, b_arg_idx});
    push(list, get_kernel("dense_transformer_ops.loom", dc, "dt_argmax_stage2_f32"), {b_arg_val, b_arg_idx, b_out_id});
  }

  static bool use_gpu_topk() { return env_flag("STRATA_HRX_GPU_TOPK", true); }

  bool can_use_gpu_topk(int top_k) const {
    return use_gpu_topk() && full_cmd && use_chain_io() && n_layers_staging == 0 &&
           top_k > 0 && top_k <= kGpuTopkMaxK && (uint32_t)top_k < cfg.vocab_size;
  }

  void emit_head_topk(std::vector<DispatchItem>& list, bool skip_norm_q8 = false) {
    std::string dc = base_dt_cfg();
    if (!skip_norm_q8) {
      auto* k_norm_q8 = fast_rmsnorm_q8_kernel(dc);
      push(list, k_norm_q8, {b_x, b_output_norm, b_xn, b_q8_embd, b_params_norm});
    }
    emit_gemv_q8(list, tmeta.at(lm_head_name), b_lm_head, b_q8_embd, b_logits, b_xn, false, /*allow_fast=*/use_fast_lm_head());
    if (cfg.logit_scale != 1.0f) {
      std::string vc = base_dt_cfg(cfg.vocab_size, cfg.n_ff);
      push(list, get_kernel("dense_transformer_ops.loom", vc, "dt_logit_scale_softcap"), {b_logits, b_params_logit_scale_softcap});
    } else if (cfg.final_softcap > 0.0f) {
      std::string vc = base_dt_cfg(cfg.vocab_size, cfg.n_ff);
      push(list, get_kernel("dense_transformer_ops.loom", vc, "dt_softcap_f32"), {b_logits, b_params_softcap_final});
    }
    std::ostringstream tkc;
    tkc << "config.def @dk.vocab = " << cfg.vocab_size << " : index\n"
        << "config.def @dk.groups = " << kGpuTopkGroups << " : index\n"
        << "config.def @dk.max_k = " << kGpuTopkMaxK << " : index\n";
    push(list, get_kernel("dense_decode_topk_gfx12.loom", tkc.str(), "dk_topk_stage1_f32"),
         {b_logits, b_topk_s1_val, b_topk_s1_idx, b_topk_k});
    push(list, get_kernel("dense_decode_topk_gfx12.loom", tkc.str(), "dk_topk_stage2_f32"),
         {b_topk_s1_val, b_topk_s1_idx, b_topk_out, b_topk_k});
  }

  void ensure_full_topk_cmd(FILE* log_fp = nullptr) {
    if (full_topk_cmd || !full_cmd || n_layers_staging != 0) return;
    if (!b_topk_s1_val) {
      b_topk_s1_val = alloc_vram((size_t)kGpuTopkGroups * (size_t)kGpuTopkMaxK * 4ULL, false);
      b_topk_s1_idx = alloc_vram((size_t)kGpuTopkGroups * (size_t)kGpuTopkMaxK * 4ULL, false);
      b_topk_out = alloc_vram((size_t)kGpuTopkMaxK * sizeof(TopKPair), false);
      b_topk_k = alloc_vram(4, true);
      uploaded_topk_k = 0;
    }
    full_topk_items.clear();
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      auto& lw = layers[l];
      emit_layer(full_topk_items, l, lw.wq, lw.wk, lw.wv, lw.wo, lw.wg, lw.wu, lw.wd,
                 has_attn_gate ? lw.wgate : nullptr);
    }
    emit_head_topk(full_topk_items, cfg.n_layer > 0 &&
                                        (can_fuse_res_rn_scale_prenorm_decode_ffn(cfg.n_layer - 1) ||
                                         can_fuse_moe_down_res_prenorm(cfg.n_layer - 1, 1)));
    full_topk_cmd = compile_decode_minbar(full_topk_items, full_topk_descs, "FULL-DENSE-TOPK", log_fp);
  }

  // STRATA_HRX_DECODE_ORDER="K V Q | qkn | gate attn": order of the six dispatches in front of the attention combine in
  // every layer ('|' = extra barrier). Only the order changes: a layer is left alone unless it has exactly these six and
  // the new order keeps every pair that shares a written buffer in sequence; needed barriers are still added afterwards.
  // Default: with the KV cache in system memory, attention waits on PCIe while VRAM idles, so the gate weights are read next
  // to it (-0.1 ms/token on a 30B Q4_K; an IQ3 with its KV cache in VRAM lost 0.6 ms). "off" keeps the built order.
  const char* decode_order_spec() const {
    if (const char* e = std::getenv("STRATA_HRX_DECODE_ORDER"); e && *e) return std::strcmp(e, "off") == 0 ? nullptr : e;
    return kv_layers_gtt > 0 ? "K V Q | qkn | attn gate" : nullptr;
  }
  template <class WriteSet>
  int apply_decode_order(std::vector<DispatchItem>& items, const char* spec, WriteSet&& get_ws) {
    static const char* const kRole[6] = {"Q", "K", "V", "qkn", "gate", "attn"};
    std::vector<std::pair<int, bool>> want;  // role, barrier behind it
    std::istringstream is(spec);
    std::string tok;
    while (is >> tok) {
      if (tok == "|") { if (!want.empty()) want.back().second = true; continue; }
      int r = (int)(std::find(kRole, kRole + 6, tok) - kRole);
      for (const auto& w : want) if (w.first == r) r = 6;
      if (r == 6) return -1;
      want.push_back({r, false});
    }
    if (want.size() != 6) return -1;
    auto role = [&](const DispatchItem& it) -> int {
      const std::string& sym = kernel_sym[it.kernel];
      if (sym.rfind("dt_qknorm_rope_kv_write_", 0) == 0 || sym == "fp8kv_qknorm_rope_write") return 3;
      if (sym.rfind("dt_gqa_attn_", 0) == 0 || sym.rfind("fp8kv_gqa_attn", 0) == 0) return 5;
      if (sym.rfind("gemv_", 0) != 0 || it.bufs.empty()) return -1;
      hrx_hal_buffer_t* y = it.bufs.back();
      return y == b_q ? 0 : y == b_k ? 1 : y == b_v ? 2 : (b_attn_gate && y == b_attn_gate) ? 4 : -1;
    };
    // By default only layers whose KV cache is read over PCIe, and not with an IQ gate: that one is limited by the ALUs and
    // slows down next to the attention.
    const char* forced = std::getenv("STRATA_HRX_DECODE_ORDER");
    auto wanted = [&](const DispatchItem& attn, const DispatchItem& gate) {
      if (forced && *forced) return true;
      if (kernel_sym[gate.kernel].find("_iq") != std::string::npos) return false;
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        if (layer_kv_loc[l] == LOC_GTT && std::find(attn.bufs.begin(), attn.bufs.end(), layers[l].kcache) != attn.bufs.end()) return true;
      }
      return false;
    };
    auto conflict = [&](const DispatchItem& a, const DispatchItem& b) {
      for (auto* w : get_ws(a)) if (std::find(b.bufs.begin(), b.bufs.end(), w) != b.bufs.end()) return true;
      for (auto* w : get_ws(b)) if (std::find(a.bufs.begin(), a.bufs.end(), w) != a.bufs.end()) return true;
      return false;
    };
    int n_done = 0;
    for (size_t i = 0; i + 6 <= items.size(); ++i) {
      int at[6] = {-1, -1, -1, -1, -1, -1};
      bool ok = true;
      for (int j = 0; j < 6 && ok; ++j) {
        int r = role(items[i + j]);
        ok = r >= 0 && at[r] < 0;
        if (ok) at[r] = j;
      }
      for (int a = 0; a < 6 && ok; ++a) {
        for (int b = a + 1; b < 6 && ok; ++b) {
          int x = at[want[a].first], y = at[want[b].first];
          ok = x < y || !conflict(items[i + x], items[i + y]);
        }
      }
      if (!ok || !wanted(items[i + at[5]], items[i + at[4]])) continue;
      std::vector<DispatchItem> seg;
      for (const auto& w : want) {
        seg.push_back(items[i + at[w.first]]);
        seg.back().force_bar = w.second;
      }
      std::move(seg.begin(), seg.end(), items.begin() + (std::ptrdiff_t)i);
      n_done++;
      i += 5;
    }
    return n_done;
  }

  // STRATA_HRX_READ_AHEAD: KiB of the next large weight tensor to pull into L2 behind each small kernel of the decode graph
  // (default 1024, 0 = off; gfx12 with every weight in VRAM only).
  // Gemma-4 PLE models run 139 extra ra_touch dispatches on tiny tensors where RA=0 beats RA=1024 (289.4 vs 285.2 t/s).
  int read_ahead_kib() const {
    if (hrx_hal_runtime_is_gfx12(rt) == 0 || n_layers_gtt > 0 || n_layers_staging > 0) return 0;
    const char* e = std::getenv("STRATA_HRX_READ_AHEAD");
    if (e && *e) return std::clamp(std::atoi(e), 0, 8192);
    return 1024;
  }

  // Index of the weight kernel behind the small kernel at |i| whose start a read-ahead can cover: the
  // largest one of the run of gemv_* items after a fused norm, or after the attention combine that follows a split attention.
  // The run ends at an item that consumes the output of the one before it (|chained|): that one has to wait for a barrier.
  // Returns items.size() if there is none.
  static size_t read_ahead_target(const std::vector<std::string>& syms, const std::vector<uint64_t>& weight_bytes,
                                  const std::vector<bool>& chained, size_t i) {
    const size_t n = syms.size();
    auto is = [&](size_t k, const char* p) { return k < n && syms[k].rfind(p, 0) == 0; };
    size_t j = i + 1;
    if (is(i, "dt_gqa_attn_f16kv_q8_1") || is(i, "dt_gqa_attn_f16kv_gated_q8_1") ||
        is(i, "dm_gqa_decode_sinks_f16kv_q8_1_hd64")) {
      // 1-WG fused GQA+Q8_1: no split_combine follows; target attn_output directly.
    } else if (is(i, "dt_gqa_attn_") || is(i, "q4rot_gqa_attn_") || is(i, "fp8kv_gqa_attn_")) {
      while (j < n && !is(j, "dt_gqa_split_combine") && !is(j, "q4rot_split_combine")) ++j;
      ++j;
    } else if (!is(i, "dn_fused_postnorm_res_prenorm_q8_1") && !is(i, "dt_fused_postnorm_res_prenorm_q8_1") &&
               !is(i, "dn_res_rn_scale_prenorm_q8_1") && !is(i, "dn_res_scaled_prenorm_")) {
      return n;
    }
    size_t best = n;
    for (const size_t j0 = j; (is(j, "gemv_") || is(j, "dm_router_")) && (j == j0 || !chained[j]); ++j)
      if (weight_bytes[j] && (best == n || weight_bytes[j] > weight_bytes[best])) best = j;
    return best;
  }

  int insert_read_ahead(std::vector<DispatchItem>& items) {
    constexpr uint64_t kChunkKib = 256;  // one workgroup of @ra_touch
    const uint64_t min_bytes = has_ple ? (4ULL << 20) : 0ULL;
    const int kib = read_ahead_kib();
    const bool ra_moe = has_moe && (hrx_hal_runtime_is_gfx12(rt) != 0) &&
                        (n_layers_gtt == 0) && (n_layers_staging == 0) &&
                        env_flag("STRATA_HRX_RA_MOE", false);
    if (kib < (int)kChunkKib && !ra_moe) return 0;
    std::unordered_map<hrx_hal_buffer_t*, uint64_t> bytes;
    std::unordered_map<hrx_hal_buffer_t*, uint64_t> down_exp_bytes;
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      const LayerWeights& lw = layers[l];
      const std::pair<hrx_hal_buffer_t*, const char*> ws[] = {
          {lw.wq, "attn_q"}, {lw.wk, "attn_k"}, {lw.wv, "attn_v"}, {lw.wo, "attn_output"},
          {lw.wgate, "attn_gate"}, {lw.wg, "ffn_gate"}, {lw.wu, "ffn_up"}, {lw.wd, "ffn_down"},
          {lw.w_router, "ffn_gate_inp"}};
      for (const auto& w : ws) {
        auto it = tmeta.find("blk." + std::to_string(l) + "." + w.second + ".weight");
        if (w.first && it != tmeta.end()) bytes[w.first] = it->second.nbytes;
      }
      if (ra_moe && lw.is_moe && lw.wd && cfg.n_expert > 0) {
        auto it = tmeta.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
        if (it != tmeta.end() && it->second.nbytes >= cfg.n_expert) {
          down_exp_bytes[lw.wd] = it->second.nbytes / (uint64_t)cfg.n_expert;
        }
      }
    }
    std::vector<std::string> syms;
    std::vector<uint64_t> wb;  // first weight tensor of the item, 0 = not a known weight
    std::vector<bool> chained;
    hrx_hal_buffer_t* prev_out = nullptr;
    for (const auto& it : items) {
      syms.push_back(kernel_sym[it.kernel]);
      chained.push_back(prev_out && std::find(it.bufs.begin(), it.bufs.end(), prev_out) != it.bufs.end());
      prev_out = it.bufs.empty() ? nullptr : it.bufs.back();
      const size_t widx = (syms.back().rfind("dm_router_", 0) == 0 && it.bufs.size() >= 2) ? 1 : 0;
      auto b0 = (it.bufs.size() <= widx) ? bytes.end() : bytes.find(it.bufs[widx]);
      wb.push_back(b0 == bytes.end() ? 0 : b0->second);
    }
    std::vector<DispatchItem> out;
    int n_added = 0;
    for (size_t i = 0; i < items.size(); ++i) {
      const size_t t = (kib >= (int)kChunkKib) ? read_ahead_target(syms, wb, chained, i) : items.size();
      std::vector<hrx_hal_buffer_t*> from;
      if (t < items.size() && wb[t] >= min_bytes) {
        const size_t widx = (syms[t].rfind("dm_router_", 0) == 0 && items[t].bufs.size() >= 2) ? 1 : 0;
        from.push_back(items[t].bufs[widx]);
        if (syms[t].rfind("gemv_gu_", 0) == 0 && bytes.count(items[t].bufs[1])) from.push_back(items[t].bufs[1]);  // gate and up
      }
      const std::string cur_sym = syms[i];
      out.push_back(std::move(items[i]));
      const bool bar = out.back().force_bar;
      const size_t at = out.size() - 1;
      for (hrx_hal_buffer_t* w : from) {
        const uint64_t wgs = std::min<uint64_t>((uint64_t)kib / kChunkKib / from.size(), bytes[w] / (kChunkKib << 10));
        if (!wgs) continue;
        if (!b_read_ahead_sink) b_read_ahead_sink = alloc_vram(1024, false);
        push(out, get_kernel("dense_read_ahead_gfx12.loom", "config.def @ra.wgs = " + std::to_string(wgs) + " : index\n", "ra_touch"),
             {w, b_read_ahead_sink});
        ++n_added;
      }
      if (ra_moe && b_moe_ids && cfg.n_expert_used > 0 && cfg.n_expert > 0 &&
          cur_sym.rfind("dm_moe_swiglu_", 0) == 0 &&
          i + 1 < items.size() && syms[i + 1].rfind("dm_moe_down_combine_", 0) == 0 &&
          !items[i + 1].bufs.empty()) {
        hrx_hal_buffer_t* wd = items[i + 1].bufs[0];
        auto dit = down_exp_bytes.find(wd);
        if (dit != down_exp_bytes.end() && dit->second >= 4) {
          if (!b_read_ahead_sink) b_read_ahead_sink = alloc_vram(1024, false);
          std::ostringstream rc;
          rc << "config.def @ra.k_used = " << cfg.n_expert_used << " : index\n"
             << "config.def @ra.n_exp = " << cfg.n_expert << " : index\n"
             << "config.def @ra.exp_bytes = " << dit->second << " : index\n"
             << "config.def @ra.wgs_per_exp = 1 : index\n";
          push(out, get_kernel("dense_read_ahead_gfx12.loom", rc.str(), "ra_touch_moe"),
               {wd, b_moe_ids, b_read_ahead_sink});
          ++n_added;
        }
      }
      if (bar && out.size() - 1 > at) { out[at].force_bar = false; out.back().force_bar = true; }
      // (items[t] is still intact: t > i)
    }
    items = std::move(out);
    return n_added;
  }

  hrx_hal_cmdbuf_t* compile_decode_minbar(std::vector<DispatchItem>& items, std::vector<hrx_hal_dispatch_desc_t>& descs, const char* label, FILE* log_fp) {
    std::unordered_set<hrx_hal_buffer_t*> mut_bufs;
    auto add_mut = [&](hrx_hal_buffer_t* b) { if (b) mut_bufs.insert(b); };
    add_mut(b_x); add_mut(b_xn); add_mut(b_q8_embd); add_mut(b_q8_qdim); add_mut(b_q8_ff);
    add_mut(b_q); add_mut(b_k); add_mut(b_v); add_mut(b_kv_discard); add_mut(b_attn_out); add_mut(b_attn_gate);
    add_mut(b_ple_proj); add_mut(b_ple_in); add_mut(b_ple_gate); add_mut(b_ple_q8);
    add_mut(b_moe_ids); add_mut(b_moe_wts); add_mut(b_moe_gate); add_mut(b_moe_up);
    add_mut(b_moe_inter); add_mut(b_moe_q8); add_mut(b_moe_router_cta_ctr);
    add_mut(b_moe_dn_cta_ctr); add_mut(b_moe_dn_ss_part);
    add_mut(b_proj_out); add_mut(b_ff_gate); add_mut(b_ff_up); add_mut(b_logits);
    add_mut(b_arg_val); add_mut(b_arg_idx); add_mut(b_out_id);
    add_mut(b_topk_s1_val); add_mut(b_topk_s1_idx); add_mut(b_topk_out);
    add_mut(b_kv_part);
    for (const auto& lw : layers) { add_mut(lw.kcache); add_mut(lw.vcache); }
    auto is_mut = [&](hrx_hal_buffer_t* b) { return mut_bufs.find(b) != mut_bufs.end(); };
    auto get_ws = [&](const DispatchItem& it) -> std::vector<hrx_hal_buffer_t*> {
      const std::string& sym = kernel_sym[it.kernel];
      if (sym == "dt_rmsnorm_q8_1" || sym == "dn_rmsnorm_q8_1" || sym == "dn_rmsnorm_q8_1_tail") return {it.bufs[2], it.bufs[3]};
      if (sym == "dt_rmsnorm_inplace_f32") return {it.bufs[0]};
      if (sym == "dt_rmsnorm_qk_inplace_f32") return {it.bufs[0], it.bufs[1]};
      if (sym == "dt_rmsnorm_unit_f32") return {it.bufs[1]};
      if (sym == "dt_add_bias_f32") return {it.bufs[0]};
      if (sym == "dt_qknorm_rope_kv_write_f32" || sym == "dt_qknorm_rope_kv_write_f32_ring" ||
          sym == "dt_qknorm_rope_kv_write_f16" || sym == "dt_qknorm_rope_kv_write_f16_bias" ||
          sym == "dt_qknorm_rope_kv_write_q8_0" ||
          sym == "dt_qknorm_rope_kv_write_q4_0" || sym == "fp8kv_qknorm_rope_write" ||
          sym == "q4rot_qknorm_rope_write")
        return {it.bufs[0], it.bufs[1], it.bufs[6], it.bufs[7]};
      if (sym == "dt_gqa_decode_attn_f32" || sym == "dt_gqa_attn_f32kv_ring" ||
          sym == "dt_gqa_attn_f16kv" || sym == "dt_gqa_attn_q8kv" ||
          sym == "dt_gqa_attn_q4kv" || sym == "fp8kv_gqa_attn" ||
          sym == "q4rot_gqa_attn")
        return {it.bufs[3]};
      if (sym == "dt_gqa_attn_f16kv_split" || sym == "dt_gqa_attn_q8kv_split" ||
          sym == "dt_gqa_attn_q4kv_split" || sym == "fp8kv_gqa_attn_split" ||
          sym == "fp8kv_gqa_attn_split_hd64" || sym == "q4rot_gqa_attn_split" ||
          sym == "q4rot_gqa_attn_split_fast_hd128" ||
          sym == "q4rot_gqa_attn_split_fast_hd128_qt2" ||
          sym == "dt_gqa_attn_f16kv_split_qt2" || sym == "dt_gqa_attn_f16kv_split_qt2_nt" ||
          sym == "dt_gqa_attn_q8kv_split_qt2" ||
          sym == "fp8kv_gqa_attn_split_qt2" || sym == "fp8kv_gqa_attn_split_qt2_nt") return {it.bufs[3]};
      if (sym == "dt_gqa_attn_f16kv_q8_1") return {it.bufs[3]};
      if (sym == "dt_gqa_attn_f16kv_gated_q8_1") return {it.bufs[4]};
      if (sym == "dt_gqa_split_combine" || sym == "q4rot_split_combine") return {it.bufs[1]};
      if (sym == "dt_gqa_split_combine_q8_1" || sym == "q4rot_split_combine_q8_1") return {it.bufs[1]};
      if (sym == "dt_gqa_split_combine_gated_q8_1" || sym == "q4rot_split_combine_gated_q8_1") return {it.bufs[2]};
      if (sym == "dt_gated_attn_to_q8_1") return {it.bufs[0], it.bufs[2]};
      if (sym == "quantize_f32_to_q8_1") return {it.bufs[1]};
      if (sym == "dt_residual_add_f32" || sym == "dt_residual_scaled_add_f32" || sym == "dt_residual_rmsnorm_add_f32") return {it.bufs[0]};
      if (sym == "dt_fused_postnorm_res_prenorm_q8_1" || sym == "dn_fused_postnorm_res_prenorm_q8_1") return {it.bufs[0], it.bufs[4]};
      if (sym == "dt_res_rn_scale_f32") return {it.bufs[0]};
      if (sym == "dn_res_rn_scale_prenorm_q8_1") return {it.bufs[0], it.bufs[5]};
      if (sym == "dn_res_rn_scale_prenorm_q8_1_src") return {it.bufs[1], it.bufs[6]};
      if (sym == "dt_res_scaled_prenorm_q8_1" || sym == "dn_res_scaled_prenorm_q8_1" ||
          sym == "dn_res_scaled_prenorm_q8_1_tail" || sym == "dt_postnorm_res_q8_1" ||
          sym == "dn_postnorm_res_q8_1") return {it.bufs[0], it.bufs[3]};
      if (sym == "dn_res_scaled_prenorm_f32_q8_1" || sym == "dn_res_scaled_prenorm_f32_q8_1_tail")
        return {it.bufs[0], it.bufs[3], it.bufs[4]};
      if (sym == "dn_res_scaled_prenorm_f32_q8_1_tail_bias")
        return {it.bufs[0], it.bufs[4], it.bufs[5]};
      if (sym == "dt_vnorm_f32") return {it.bufs[1]};
      if (sym == "dt_ple_prep_f32") return {it.bufs[3]};
      if (sym == "dt_ple_gate_act_f32") return {it.bufs[0]};
      if (sym == "dt_ple_gate_act_q8_1") return {it.bufs[3]};
      if (sym == "dt_ple_inp_gate_act_f32") return {it.bufs[4]};
      if (sym == "dt_ple_res_rn_inp_gate_act_f32") return {it.bufs[7], it.bufs[8]};
      if (sym == "dt_geglu_q8_1" || sym == "dt_swiglu_q8_1") return {it.bufs[0], it.bufs[2]};
      if (sym == "dm_router_topk_f32") return {it.bufs[2], it.bufs[3]};
      if (sym == "dm_router_topk_bias_f32") return {it.bufs[3], it.bufs[4]};
      if (sym == "dm_router_gemv_f32" || sym == "dm_router_gemm_f32_bt32") return {it.bufs[2]};
      if (sym == "dm_router_gemv_bias_f32") return {it.bufs[3]};
      if (sym == "dm_router_select_topk") return {it.bufs[1], it.bufs[2]};
      if (sym == "dm_router_select_topk_bias") return {it.bufs[2], it.bufs[3]};
      if (sym == "dm_router_fused_mwg_f32" || sym == "dm_router_fused_mwg64_f32") return {it.bufs[2], it.bufs[3], it.bufs[4], it.bufs[5]};
      if (sym == "dm_router_fused_bias_mwg_f32" || sym == "dm_router_fused_bias_mwg64_f32") return {it.bufs[3], it.bufs[4], it.bufs[5], it.bufs[6]};
      if (sym == "dm_moe_swiglu_q8_1") return {it.bufs[2], it.bufs[3]};
      if (sym == "dm_moe_swiglu_q8_1_only") return {it.bufs[2]};
      if (sym == "dm_moe_swiglu_oai_bias_q8_1") return {it.bufs[5], it.bufs[6]};
      if (sym == "dm_moe_swiglu_oai_bias_q8_1_only") return {it.bufs[5]};
      if (sym == "dm_moe_add_down_bias_f32") return {it.bufs[0]};
      if (sym.rfind("dm_gqa_decode_sinks_", 0) == 0) return {it.bufs[3]};
      if (sym.rfind("dm_moe_proj_", 0) == 0 && it.bufs.size() >= 2) return {it.bufs[it.bufs.size() - 2]};
      if (sym == "ra_touch_moe") return {};
      if (sym == "dm_moe_down_combine_mxfp4_bias_res_prenorm_q8_1" ||
          sym == "dm_moe_down_combine_iq2_xxs_res_prenorm_q8_1" ||
          sym == "dm_moe_down_combine_iq2_xs_res_prenorm_q8_1" ||
          sym == "dm_moe_down_combine_iq3_xxs_res_prenorm_q8_1" ||
          sym == "dm_moe_down_combine_iq3_s_res_prenorm_q8_1" ||
          sym == "dm_moe_down_combine_iq4_xs_res_prenorm_q8_1") {
        return {b_x, b_q8_embd, b_moe_dn_cta_ctr, b_moe_dn_ss_part};
      }
      if (sym.rfind("dm_moe_down_combine_", 0) == 0 && it.bufs.size() >= 2) return {it.bufs[it.bufs.size() - 2]};
      if (sym == "dt_softcap_f32" || sym == "dt_logit_scale_softcap") return {it.bufs[0]};
      if (sym == "dt_argmax_stage1_f32") return {it.bufs[1], it.bufs[2]};
      if (sym == "dt_argmax_stage2_f32") return {it.bufs[2]};
      if (sym == "dk_topk_stage1_f32") return {it.bufs[1], it.bufs[2]};
      if (sym == "dk_topk_stage2_f32") return {it.bufs[2]};
      if (sym.rfind("gemv_", 0) == 0 && !it.bufs.empty()) return {it.bufs.back()};
      std::vector<hrx_hal_buffer_t*> fb;
      for (auto* b : it.bufs) if (is_mut(b)) fb.push_back(b);
      return fb;
    };
    if (const char* eo = decode_order_spec()) {
      int n_ord = apply_decode_order(items, eo, get_ws);
      if (log_fp) std::fprintf(log_fp, "[DT GRAPH %s] decode order '%s': %s (%d layers)\n", label, eo, n_ord < 0 ? "not understood, ignored" : "applied", std::max(0, n_ord));
    }
    if (&items == &full_items) {
      const int n_ra = insert_read_ahead(items);
      if (log_fp && n_ra) std::fprintf(log_fp, "[DT GRAPH %s] read-ahead: %d KiB, %d dispatches\n", label, read_ahead_kib(), n_ra);
    }
    descs.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      descs[i] = {items[i].kernel, items[i].bufs.data(), items[i].bufs.size(), 0, 0, items[i].grid_z, 0};
    }
    std::vector<hrx_hal_buffer_t*> dirty, read_since_bar;
    size_t n_bar = 0;
    for (size_t i = 0; i < items.size(); ++i) {
      bool hz = false;
      auto ws = get_ws(items[i]);
      for (auto* b : items[i].bufs) {
        if (!is_mut(b)) continue;
        if (std::find(dirty.begin(), dirty.end(), b) != dirty.end()) { hz = true; break; }
      }
      if (!hz) {
        for (auto* w : ws) {
          if (!is_mut(w)) continue;
          if (std::find(read_since_bar.begin(), read_since_bar.end(), w) != read_since_bar.end()) { hz = true; break; }
        }
      }
      if (hz && i > 0) { descs[i - 1].barrier_after = 1; n_bar++; dirty.clear(); read_since_bar.clear(); }
      for (auto* b : items[i].bufs) { if (is_mut(b)) read_since_bar.push_back(b); }
      for (auto* w : ws) { if (is_mut(w)) dirty.push_back(w); }
      if (items[i].force_bar && i + 1 < items.size()) { descs[i].barrier_after = 1; n_bar++; dirty.clear(); read_since_bar.clear(); }
    }
    int bmode = 2;
    if (const char* eb = std::getenv("STRATA_HRX_BARRIER_MODE")) bmode = std::atoi(eb);
    double rec_us = 0.0;
    char err[512] = {};
    hrx_hal_cmdbuf_t* cb = nullptr;
    if (hrx_hal_cmdbuf_create(rt, descs.data(), descs.size(), bmode, &cb, &rec_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT] cmdbuf %s: %s\n", label, err);
      std::exit(1);
    }
    if (log_fp) {
      std::fprintf(log_fp, "[DT GRAPH %s] %zu dispatches (%zu barriers, bmode=%d) | Record: %.2f ms\n",
                   label, descs.size(), n_bar, bmode, rec_us / 1000.0);
    }
    return cb;
  }

  hrx_hal_cmdbuf_t* compile_list(std::vector<DispatchItem>& items, std::vector<hrx_hal_dispatch_desc_t>& descs, const char* label, FILE* log_fp) {
    descs.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      descs[i] = {items[i].kernel, items[i].bufs.data(), items[i].bufs.size(), 0, 0, items[i].grid_z, 1};
    }
    double rec_us = 0.0;
    char err[512] = {};
    hrx_hal_cmdbuf_t* cb = nullptr;
    if (hrx_hal_cmdbuf_create(rt, descs.data(), descs.size(), 1, &cb, &rec_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT] cmdbuf %s: %s\n", label, err);
      std::exit(1);
    }
    if (log_fp) {
      std::fprintf(log_fp, "[DT GRAPH %s] %zu dispatches | Record: %.2f ms\n", label, descs.size(), rec_us / 1000.0);
    }
    return cb;
  }

  void build_graphs(FILE* log_fp) {
    if (n_layers_staging == 0) {
      full_items.clear();
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        auto& lw = layers[l];
        emit_layer(full_items, l, lw.wq, lw.wk, lw.wv, lw.wo, lw.wg, lw.wu, lw.wd,
                   has_attn_gate ? lw.wgate : nullptr);
      }
      emit_head(full_items, cfg.n_layer > 0 &&
                                (can_fuse_res_rn_scale_prenorm_decode_ffn(cfg.n_layer - 1) ||
                                 can_fuse_moe_down_res_prenorm(cfg.n_layer - 1, 1)));
      full_cmd = compile_decode_minbar(full_items, full_descs, "FULL-DENSE", log_fp);
      if (env_flag("STRATA_HRX_PROFILE_DT", false) && !full_descs.empty()) {
        std::unordered_map<std::string, std::pair<int, double>> stats;
        std::vector<hrx_hal_dispatch_desc_t> rep17(17);
        for (size_t i = 0; i < full_descs.size(); ++i) {
          double rec = 0.0, ex1 = 0.0, ex17 = 0.0;
          char perr[256] = {};
          hrx_hal_dispatch_desc_t d = full_descs[i];
          d.barrier_after = 1;
          for (int k = 0; k < 17; ++k) rep17[k] = d;
          (void)hrx_hal_run_command_buffer(rt, &d, 1, 1, &rec, &ex1, perr, sizeof(perr));
          (void)hrx_hal_run_command_buffer(rt, &d, 1, 1, &rec, &ex1, perr, sizeof(perr));
          (void)hrx_hal_run_command_buffer(rt, rep17.data(), 17, 1, &rec, &ex17, perr, sizeof(perr));
          double net_us = (ex17 - ex1) / 16.0;
          if (net_us < 0.0) net_us = 0.0;
          auto& st = stats[kernel_sym[full_items[i].kernel]];
          st.first += 1;
          st.second += net_us;
          if (env_flag("STRATA_HRX_PROFILE_DT_LAYERS", false) &&
              kernel_sym[full_items[i].kernel] == "gemv_gu_act_q4_k_q8_1_pipe") {
            std::fprintf(stderr, "  [GU-LAYER] idx=%02d disp=%3zu us=%6.2f\n",
                         st.first - 1, i, net_us);
          }
        }
        std::vector<std::pair<std::string, std::pair<int, double>>> rows(stats.begin(), stats.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
        double tot_us = 0.0;
        for (const auto& r : rows) tot_us += r.second.second;
        std::fprintf(stderr, "[PROF-DT] net_gpu=%.2f ms across %zu dispatches (17-1)/16:\n", tot_us / 1000.0, full_descs.size());
        for (size_t i = 0; i < std::min<size_t>(16, rows.size()); ++i) {
          const auto& r = rows[i];
          std::fprintf(stderr, "  %-36s x%3d : %7.3f ms (%6.2f us/op, %4.1f%%)\n",
                       r.first.c_str(), r.second.first, r.second.second / 1000.0,
                       r.second.second / r.second.first, tot_us > 0 ? 100.0 * r.second.second / tot_us : 0.0);
        }
      }
      return;
    }

    // Split: resident/GTT layers first (single cmdbuf) -> staged layers (1 cmdbuf each, per slot) -> LM head
    prefix_items.clear();
    staging_layer_items.resize(cfg.n_layer);
    staging_layer_descs.resize(cfg.n_layer);
    staging_layer_cmds.assign(cfg.n_layer, nullptr);
    staging_layer_cmds_s1.assign(cfg.n_layer, nullptr);
    bool seen_staging = false;
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      auto& lw = layers[l];
      if (!seen_staging && lw.loc != LOC_STAGING) {
        emit_layer(prefix_items, l, lw.wq, lw.wk, lw.wv, lw.wo, lw.wg, lw.wu, lw.wd,
                   has_attn_gate ? lw.wgate : nullptr);
      } else {
        seen_staging = true;
        if (lw.loc == LOC_STAGING) {
          emit_layer(staging_layer_items[l], l, stg_slots[0].q, stg_slots[0].k, stg_slots[0].v,
                     stg_slots[0].o, stg_slots[0].g, stg_slots[0].u, stg_slots[0].d,
                     has_attn_gate ? stg_slots[0].gate : nullptr);
          staging_layer_cmds[l] = compile_decode_minbar(staging_layer_items[l], staging_layer_descs[l], ("STG-L" + std::to_string(l)).c_str(), nullptr);
          if (n_stg_slots > 1) {
            std::vector<DispatchItem> it1; std::vector<hrx_hal_dispatch_desc_t> d1;
            emit_layer(it1, l, stg_slots[1].q, stg_slots[1].k, stg_slots[1].v,
                       stg_slots[1].o, stg_slots[1].g, stg_slots[1].u, stg_slots[1].d,
                       has_attn_gate ? stg_slots[1].gate : nullptr);
            staging_layer_cmds_s1[l] = compile_decode_minbar(it1, d1, ("STG1-L" + std::to_string(l)).c_str(), nullptr);
          }
        } else {
          emit_layer(staging_layer_items[l], l, lw.wq, lw.wk, lw.wv, lw.wo, lw.wg, lw.wu, lw.wd,
                     has_attn_gate ? lw.wgate : nullptr);
          staging_layer_cmds[l] = compile_decode_minbar(staging_layer_items[l], staging_layer_descs[l], ("STG-L" + std::to_string(l)).c_str(), nullptr);
        }
      }
    }
    if (!prefix_items.empty()) {
      resident_prefix_cmd = compile_decode_minbar(prefix_items, prefix_descs, "PREFIX-RESIDENT", log_fp);
    }
    head_items.clear();
    emit_head(head_items, cfg.n_layer > 0 && can_fuse_moe_down_res_prenorm(cfg.n_layer - 1, 1));
    head_cmd = compile_list(head_items, head_descs, "HEAD", log_fp);
  }

  int32_t sample_from_sorted_cand(const std::vector<std::pair<float, int32_t>>& cand, int32_t fallback_id,
                                  float temperature, float top_p, std::mt19937_64& rng) {
    if (cand.empty()) return fallback_id;
    double inv_t = 1.0 / (double)temperature;
    double top_l = (double)cand[0].first;
    sample_w_buf.resize(cand.size());
    double sum_w = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
      sample_w_buf[i] = std::exp(((double)cand[i].first - top_l) * inv_t);
      sum_w += sample_w_buf[i];
    }
    if (!(sum_w > 0.0) || !std::isfinite(sum_w)) return fallback_id;
    size_t keep = cand.size();
    if (top_p > 0.0f && top_p < 1.0f) {
      double cum = 0.0;
      for (size_t i = 0; i < cand.size(); ++i) {
        cum += sample_w_buf[i] / sum_w;
        if (cum >= (double)top_p) { keep = i + 1; break; }
      }
    }
    double ksum = 0.0;
    for (size_t i = 0; i < keep; ++i) ksum += sample_w_buf[i];
    std::uniform_real_distribution<double> dist(0.0, ksum);
    double r = dist(rng), acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
      acc += sample_w_buf[i];
      if (r <= acc) return cand[i].second;
    }
    return cand[keep - 1].second;
  }

  int32_t sample_last_logits(float temperature, float top_p, int top_k, std::mt19937_64& rng) {
    char err[512] = {};
    int v = (int)cfg.vocab_size;
    sample_logits_buf.resize((size_t)v);
    std::vector<float>& logits = sample_logits_buf;
    if (hrx_hal_buffer_download(rt, b_logits, logits.data(), logits.size() * sizeof(float), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT] sample download: %s\n", err);
      std::exit(1);
    }
    float max_l = -1e38f;
    int32_t argmax_id = 0;
    for (int i = 0; i < v; ++i) {
      if (std::isfinite(logits[i]) && logits[i] > max_l) {
        max_l = logits[i];
        argmax_id = i;
      }
    }
    if (temperature <= 0.0f) return argmax_id;

    auto& cand = sample_cand_buf;
    cand.clear();
    if (top_k > 0 && top_k < v) {
      sample_idx_buf.resize((size_t)v);
      auto& idx = sample_idx_buf;
      for (int i = 0; i < v; ++i) idx[(size_t)i] = i;
      std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int32_t a, int32_t b) {
        float la = std::isfinite(logits[a]) ? logits[a] : -1e38f;
        float lb = std::isfinite(logits[b]) ? logits[b] : -1e38f;
        return (la != lb) ? (la > lb) : (a < b);
      });
      for (int i = 0; i < top_k; ++i) {
        int32_t id = idx[(size_t)i];
        if (std::isfinite(logits[id])) cand.emplace_back(logits[id], id);
      }
    } else {
      float cutoff = max_l - 16.12f * temperature;
      for (int i = 0; i < v; ++i) {
        if (std::isfinite(logits[i]) && logits[i] >= cutoff) cand.emplace_back(logits[i], i);
      }
      std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
      });
    }
    return sample_from_sorted_cand(cand, argmax_id, temperature, top_p, rng);
  }

  // Queue a temp>0 decode step ending in 2-stage GPU Top-K, chaining only k_eff * 8 bytes back via submit_io.
  bool forward_token_topk_begin(int32_t tok, int32_t pos, int top_k) {
    if (!can_use_gpu_topk(top_k)) return false;
    const auto& ti = tmeta.at("token_embd.weight");
    if (tok < 0 || (ti.dims.size() >= 2 && (uint64_t)tok >= ti.dims[1])) return false;
    ensure_full_topk_cmd(nullptr);
    if (!full_topk_cmd) return false;
    if (uploaded_topk_k != top_k) {
      int32_t kv = top_k;
      char err[256] = {};
      if (hrx_hal_buffer_upload(rt, b_topk_k, &kv, sizeof(kv), err, sizeof(err)) != 0) return false;
      uploaded_topk_k = top_k;
    }
    hrx_hal_host_write_t writes[HRX_HAL_MAX_HOST_WRITES];
    size_t n_writes = 0;
    writes[n_writes++] = {b_x, embed_row_ptr(tok, io_emb, true), (size_t)cfg.n_embd * sizeof(float)};
    if (has_ple) {
      read_ple_embed_row(tok, io_ple);
      writes[n_writes++] = {b_ple_tok, io_ple.data(), io_ple.size() * sizeof(float)};
    }
    io_pos = pos;
    kv_written = std::max(kv_written, pos + 1);
    writes[n_writes++] = {b_pos, &io_pos, sizeof(io_pos)};
    io_topk_k = top_k;
    io_submit_failed = hrx_hal_cmdbuf_submit_io(rt, full_topk_cmd, writes, n_writes,
                                                b_topk_out, io_topk_out.data(),
                                                (size_t)top_k * sizeof(TopKPair),
                                                io_err, sizeof(io_err)) != 0;
    io_in_flight = true;
    io_in_flight_topk = true;
    return true;
  }

  int32_t forward_token_topk_finish(float temperature, float top_p, std::mt19937_64& rng, double* out_gpu_us = nullptr) {
    io_in_flight = false;
    io_in_flight_topk = false;
    if (!io_submit_failed) embed_readahead_step();
    double io_us = 0.0;
    if (io_submit_failed || hrx_hal_cmdbuf_wait_io(rt, full_topk_cmd, &io_us, io_err, sizeof(io_err)) != 0) {
      if (nonfatal_io_errors) {
        last_io_error = std::string("forward_token_topk execute_io: ") + io_err;
        return -1;
      }
      std::fprintf(stderr, "FATAL [DT] forward_token_topk execute_io: %s\n", io_err);
      std::exit(1);
    }
    last_io_error.clear();
    if (out_gpu_us) *out_gpu_us = io_us;
    auto& cand = sample_cand_buf;
    cand.clear();
    int32_t fallback_id = 0;
    for (int i = 0; i < io_topk_k; ++i) {
      const TopKPair& p = io_topk_out[(size_t)i];
      if (p.id < 0 || p.id >= (int32_t)cfg.vocab_size || !std::isfinite(p.val)) break;
      if (cand.empty()) fallback_id = p.id;
      cand.emplace_back(p.val, p.id);
    }
    return sample_from_sorted_cand(cand, fallback_id, temperature, top_p, rng);
  }

  // Queue the decode step of |tok| at |pos| without waiting. Returns false, with nothing queued, when the step cannot be
  // chained; the caller then uses forward_token. After true, the next engine call must be forward_token_finish.
  // A failed submission is reported by forward_token_finish so that the caller's output for |tok| still comes first.
  bool forward_token_begin(int32_t tok, int32_t pos) {
    if (!full_cmd || !use_chain_io()) return false;
    const auto& ti = tmeta.at("token_embd.weight");
    if (tok < 0 || (ti.dims.size() >= 2 && (uint64_t)tok >= ti.dims[1])) return false;
    hrx_hal_host_write_t writes[HRX_HAL_MAX_HOST_WRITES];
    size_t n_writes = 0;
    writes[n_writes++] = {b_x, embed_row_ptr(tok, io_emb, true), (size_t)cfg.n_embd * sizeof(float)};
    if (has_ple) {
      read_ple_embed_row(tok, io_ple);
      writes[n_writes++] = {b_ple_tok, io_ple.data(), io_ple.size() * sizeof(float)};
    }
    io_pos = pos;
    kv_written = std::max(kv_written, pos + 1);
    writes[n_writes++] = {b_pos, &io_pos, sizeof(io_pos)};
    io_submit_failed = hrx_hal_cmdbuf_submit_io(rt, full_cmd, writes, n_writes, b_out_id, &io_out_id, sizeof(io_out_id),
                                                io_err, sizeof(io_err)) != 0;
    io_in_flight = true;
    return true;
  }

  // Wait for the step queued by forward_token_begin and return its token id.
  // *out_gpu_us covers submit to end of wait, including the small transfers.
  int32_t forward_token_finish(double* out_gpu_us = nullptr) {
    io_in_flight = false;
    if (!io_submit_failed) embed_readahead_step();
    double io_us = 0.0;
    if (io_submit_failed || hrx_hal_cmdbuf_wait_io(rt, full_cmd, &io_us, io_err, sizeof(io_err)) != 0) {
      if (nonfatal_io_errors) {
        last_io_error = std::string("forward_token execute_io: ") + io_err;
        return -1;
      }
      std::fprintf(stderr, "FATAL [DT] forward_token execute_io: %s\n", io_err);
      std::exit(1);
    }
    last_io_error.clear();
    if (out_gpu_us) *out_gpu_us = io_us;
    return io_out_id;
  }

  // Error paths only: wait for a queued step, if any, and drop its result.
  void forward_token_abandon() {
    if (!io_in_flight) return;
    if (io_in_flight_topk) {
      io_in_flight = false;
      io_in_flight_topk = false;
      double dummy = 0.0;
      if (!io_submit_failed && full_topk_cmd) (void)hrx_hal_cmdbuf_wait_io(rt, full_topk_cmd, &dummy, io_err, sizeof(io_err));
    } else {
      (void)forward_token_finish();
    }
  }

  void ensure_stg_sems() {
    char err[512] = {};
    if (!stg_up_sem && hrx_hal_sem_create(rt, &stg_up_sem, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT] create stg_up_sem: %s\n", err);
      std::exit(1);
    }
    if (!stg_ex_sem && hrx_hal_sem_create(rt, &stg_ex_sem, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT] create stg_ex_sem: %s\n", err);
      std::exit(1);
    }
  }

  size_t fill_stg_writes(uint32_t l, int slot, hrx_hal_host_write_t* w) const {
    const auto& lw = layers[l];
    const auto& sl = stg_slots[slot];
    size_t n = 0;
    w[n++] = {sl.q, lw.hq.data(), lw.hq.size()};
    if (!lw.hk.empty()) w[n++] = {sl.k, lw.hk.data(), lw.hk.size()};
    if (!lw.hv.empty()) w[n++] = {sl.v, lw.hv.data(), lw.hv.size()};
    w[n++] = {sl.o, lw.ho.data(), lw.ho.size()};
    if (has_attn_gate && !lw.hgate.empty()) w[n++] = {sl.gate, lw.hgate.data(), lw.hgate.size()};
    w[n++] = {sl.g, lw.hg.data(), lw.hg.size()};
    w[n++] = {sl.u, lw.hu.data(), lw.hu.size()};
    w[n++] = {sl.d, lw.hd.data(), lw.hd.size()};
    return n;
  }

  double exec_staged_pipeline(hrx_hal_cmdbuf_t* prefix_cmd,
                              const std::vector<hrx_hal_cmdbuf_t*>& cmds_s0,
                              const std::vector<hrx_hal_cmdbuf_t*>& cmds_s1,
                              hrx_hal_cmdbuf_t* final_head_cmd,
                              const char* tag) {
    char err[512] = {};
    const bool use_async = env_flag("STRATA_HRX_STG_ASYNC", true);
    if (!use_async) {
      double gpu_us = 0.0, u = 0.0;
      if (prefix_cmd) {
        if (hrx_hal_cmdbuf_execute(rt, prefix_cmd, &u, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [%s] prefix_cmd exec: %s\n", tag, err);
          std::exit(1);
        }
        gpu_us += u;
      }
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        if (!cmds_s0[l]) continue;
        auto& lw = layers[l];
        if (lw.loc == LOC_STAGING) {
          hrx_hal_host_write_t w[HRX_HAL_MAX_STAGING_WRITES];
          size_t nw = fill_stg_writes(l, 0, w);
          for (size_t i = 0; i < nw; ++i) {
            if (hrx_hal_buffer_upload(rt, w[i].buffer, w[i].src, w[i].byte_size, err, sizeof(err)) != 0) {
              std::fprintf(stderr, "FATAL [%s] staging upload layer %u: %s\n", tag, l, err);
              std::exit(1);
            }
          }
        }
        if (hrx_hal_cmdbuf_execute(rt, cmds_s0[l], &u, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [%s] staging layer %u exec: %s\n", tag, l, err);
          std::exit(1);
        }
        gpu_us += u;
      }
      if (final_head_cmd) {
        if (hrx_hal_cmdbuf_execute(rt, final_head_cmd, &u, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [%s] head_cmd exec: %s\n", tag, err);
          std::exit(1);
        }
        gpu_us += u;
      }
      return gpu_us;
    }

    ensure_stg_sems();
    double t0 = now_ms();
    std::vector<uint32_t> stg_layers;
    stg_layers.reserve((size_t)n_layers_staging);
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      if (cmds_s0[l] && layers[l].loc == LOC_STAGING) stg_layers.push_back(l);
    }
    const int slots = (n_stg_slots > 1 && cmds_s1.size() == cfg.n_layer) ? 2 : 1;
    uint64_t last_ex = 0;
    uint64_t slot_last_ex[2] = {0, 0};
    uint64_t next_up_val = 0;
    size_t stg_idx = 0;
    hrx_hal_host_write_t wbuf[HRX_HAL_MAX_STAGING_WRITES];

    auto submit_upload = [&](size_t idx) -> uint64_t {
      uint32_t l = stg_layers[idx];
      int slot = (int)(idx % (size_t)slots);
      size_t nw = fill_stg_writes(l, slot, wbuf);
      uint64_t sig_u = ++stg_up_val;
      uint64_t w_ex = slot_last_ex[slot];
      if (hrx_hal_queue_upload_batch_async(rt, wbuf, nw,
                                           w_ex ? stg_ex_sem : nullptr, w_ex,
                                           stg_up_sem, sig_u, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [%s] async batch upload layer %u slot %d: %s\n", tag, l, slot, err);
        std::exit(1);
      }
      return sig_u;
    };

    if (prefix_cmd) {
      uint64_t sig_e = ++stg_ex_val;
      if (hrx_hal_cmdbuf_submit_async(rt, prefix_cmd, nullptr, 0, nullptr, 0,
                                      stg_ex_sem, sig_e, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [%s] prefix_cmd async submit: %s\n", tag, err);
        std::exit(1);
      }
      last_ex = sig_e;
    }
    if (!stg_layers.empty()) {
      next_up_val = submit_upload(0);
    }
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      if (!cmds_s0[l]) continue;
      if (layers[l].loc == LOC_STAGING) {
        int slot = (int)(stg_idx % (size_t)slots);
        uint64_t up_wait = next_up_val;
        hrx_hal_cmdbuf_t* cb = (slot == 1 && cmds_s1[l]) ? cmds_s1[l] : cmds_s0[l];
        uint64_t sig_e = ++stg_ex_val;
        if (hrx_hal_cmdbuf_submit_async(rt, cb,
                                        stg_up_sem, up_wait,
                                        last_ex ? stg_ex_sem : nullptr, last_ex,
                                        stg_ex_sem, sig_e, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [%s] layer %u async submit: %s\n", tag, l, err);
          std::exit(1);
        }
        last_ex = sig_e;
        slot_last_ex[slot] = sig_e;
        stg_idx++;
        if (stg_idx < stg_layers.size()) {
          next_up_val = submit_upload(stg_idx);
        }
      } else {
        uint64_t sig_e = ++stg_ex_val;
        if (hrx_hal_cmdbuf_submit_async(rt, cmds_s0[l],
                                        last_ex ? stg_ex_sem : nullptr, last_ex,
                                        nullptr, 0,
                                        stg_ex_sem, sig_e, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [%s] resident layer %u async submit: %s\n", tag, l, err);
          std::exit(1);
        }
        last_ex = sig_e;
      }
    }
    if (final_head_cmd) {
      uint64_t sig_e = ++stg_ex_val;
      if (hrx_hal_cmdbuf_submit_async(rt, final_head_cmd,
                                      last_ex ? stg_ex_sem : nullptr, last_ex,
                                      nullptr, 0,
                                      stg_ex_sem, sig_e, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [%s] head_cmd async submit: %s\n", tag, err);
        std::exit(1);
      }
      last_ex = sig_e;
    }
    if (last_ex > 0 && hrx_hal_sem_wait(stg_ex_sem, last_ex, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [%s] pipeline wait: %s\n", tag, err);
      std::exit(1);
    }
    return (now_ms() - t0) * 1000.0;
  }

  int32_t forward_token(int32_t tok, int32_t pos, double* out_gpu_us = nullptr) {
    kv_written = std::max(kv_written, pos + 1);
    last_io_error.clear();
    if (forward_token_begin(tok, pos)) return forward_token_finish(out_gpu_us);
    char err[512] = {};
    std::vector<float> emb;
    read_embed_row(tok, emb);
    if (hrx_hal_buffer_upload(rt, b_x, emb.data(), emb.size() * sizeof(float), err, sizeof(err)) != 0) {
      if (nonfatal_io_errors) { last_io_error = std::string("forward_token upload b_x: ") + err; return -1; }
      std::fprintf(stderr, "FATAL [DT] forward_token upload b_x: %s\n", err);
      std::exit(1);
    }
    if (has_ple) {
      std::vector<float> ple_row;
      read_ple_embed_row(tok, ple_row);
      if (hrx_hal_buffer_upload(rt, b_ple_tok, ple_row.data(), ple_row.size() * sizeof(float), err, sizeof(err)) != 0) {
        if (nonfatal_io_errors) { last_io_error = std::string("forward_token upload b_ple_tok: ") + err; return -1; }
        std::fprintf(stderr, "FATAL [DT] forward_token upload b_ple_tok: %s\n", err);
        std::exit(1);
      }
    }
    if (hrx_hal_buffer_upload(rt, b_pos, &pos, sizeof(pos), err, sizeof(err)) != 0) {
      if (nonfatal_io_errors) { last_io_error = std::string("forward_token upload b_pos: ") + err; return -1; }
      std::fprintf(stderr, "FATAL [DT] forward_token upload b_pos: %s\n", err);
      std::exit(1);
    }

    double gpu_us = 0.0;
    if (full_cmd) {
      if (hrx_hal_cmdbuf_execute(rt, full_cmd, &gpu_us, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DT] full_cmd exec: %s\n", err);
        std::exit(1);
      }
    } else {
      gpu_us = exec_staged_pipeline(resident_prefix_cmd, staging_layer_cmds, staging_layer_cmds_s1, head_cmd, "DT");
    }
    if (out_gpu_us) *out_gpu_us = gpu_us;

    int32_t out_id = 0;
    if (hrx_hal_buffer_download(rt, b_out_id, &out_id, sizeof(out_id), err, sizeof(err)) != 0) {
      if (nonfatal_io_errors) { last_io_error = std::string("forward_token download b_out_id: ") + err; return -1; }
      std::fprintf(stderr, "FATAL [DT] forward_token download b_out_id: %s\n", err);
      std::exit(1);
    }
    return out_id;
  }

  int32_t forward_embedding(const float* emb, int32_t pos, double* out_gpu_us = nullptr) {
    kv_written = std::max(kv_written, pos + 1);
    char err[512] = {};
    if (hrx_hal_buffer_upload(rt, b_x, emb, (size_t)cfg.n_embd * sizeof(float), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT] forward_embedding upload b_x: %s\n", err);
      std::exit(1);
    }
    if (has_ple) {
      std::vector<float> ple_zero((size_t)cfg.n_layer * (size_t)cfg.ple_dim, 0.0f);
      if (hrx_hal_buffer_upload(rt, b_ple_tok, ple_zero.data(), ple_zero.size() * sizeof(float), err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DT] forward_embedding upload b_ple_tok: %s\n", err);
        std::exit(1);
      }
    }
    if (hrx_hal_buffer_upload(rt, b_pos, &pos, sizeof(pos), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT] forward_embedding upload b_pos: %s\n", err);
      std::exit(1);
    }

    double gpu_us = 0.0;
    if (full_cmd) {
      if (hrx_hal_cmdbuf_execute(rt, full_cmd, &gpu_us, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DT] full_cmd exec (emb): %s\n", err);
        std::exit(1);
      }
    } else {
      gpu_us = exec_staged_pipeline(resident_prefix_cmd, staging_layer_cmds, staging_layer_cmds_s1, head_cmd, "DT-EMB");
    }
    if (out_gpu_us) *out_gpu_us = gpu_us;

    int32_t out_id = 0;
    if (hrx_hal_buffer_download(rt, b_out_id, &out_id, sizeof(out_id), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT] forward_embedding download b_out_id: %s\n", err);
      std::exit(1);
    }
    return out_id;
  }

  // ============================================================================
  // v1.2 Batch Prefill (prefill_dense_ops.loom + prefill_dense_dp4a.loom)
  // ============================================================================
  std::string base_pd_cfg(uint32_t bias_len = 0) const {
    return base_pd_cfg_for_m(pf_max_m, bias_len);
  }

  std::string base_pd_cfg_for_m(int m_cap, uint32_t bias_len = 0,
                                uint32_t n_kv_override = 0, uint32_t hd_override = 0,
                                uint32_t ff_override = 0) const {
    uint32_t bl = bias_len ? bias_len : cfg.n_embd;
    uint32_t nkv = n_kv_override ? n_kv_override : cfg.n_head_kv;
    uint32_t hd = hd_override ? hd_override : cfg.head_dim;
    uint32_t ff = ff_override ? ff_override : cfg.n_ff;
    std::ostringstream os;
    os << "config.def @pd.dim = " << cfg.n_embd << " : index\n"
       << "config.def @pd.ff_dim = " << ff << " : index\n"
       << "config.def @pd.n_head = " << cfg.n_head << " : index\n"
       << "config.def @pd.n_kv = " << nkv << " : index\n"
       << "config.def @pd.head_dim = " << hd << " : index\n"
       << "config.def @pd.max_seq = " << cfg.max_seq << " : index\n"
       << "config.def @pd.wg = 256 : index\n"
       << "config.def @pd.bias_len = " << bl << " : index\n"
       << "config.def @pd.m = " << m_cap << " : index\n";
    return os.str();
  }
  std::string base_pd_cfg_for_layer(int m_cap, uint32_t l, uint32_t bias_len = 0) const {
    return base_pd_cfg_for_m(m_cap, bias_len, cfg.layer_n_head_kv((int)l), cfg.layer_head_dim((int)l), cfg.layer_n_ff((int)l));
  }

  std::string base_df_cfg(int max_m_cap) const {
    std::ostringstream os;
    os << "config.def @df.dim = " << cfg.n_embd << " : index\n"
       << "config.def @df.n_taps = " << (df_target_layers.empty() ? 1 : df_target_layers.size()) << " : index\n"
       << "config.def @df.max_m = " << max_m_cap << " : index\n"
       << "config.def @df.block_size = " << (max_m_cap > 0 ? max_m_cap : (df_block_size > 0 ? df_block_size : 16)) << " : index\n"
       << "config.def @df.conv_kernel = 2 : index\n"
       << "config.def @df.conv_group = 16 : index\n"
       << "config.def @df.n_head = " << cfg.n_head << " : index\n"
       << "config.def @df.n_kv = " << cfg.n_head_kv << " : index\n"
       << "config.def @df.head_dim = " << cfg.head_dim << " : index\n"
       << "config.def @df.max_seq = " << cfg.max_seq << " : index\n"
       << "config.def @df.vocab = " << cfg.vocab_size << " : index\n"
       << "config.def @df.topk = 16 : index\n"
       << "config.def @df.wg = 256 : index\n";
    return os.str();
  }

  struct PfScratch {
    hrx_hal_buffer_t* x = nullptr;
    hrx_hal_buffer_t* xn = nullptr;
    hrx_hal_buffer_t* q8_embd = nullptr;
    hrx_hal_buffer_t* q8_qdim = nullptr;
    hrx_hal_buffer_t* q8_ff = nullptr;
    hrx_hal_buffer_t* q = nullptr;
    hrx_hal_buffer_t* k = nullptr;
    hrx_hal_buffer_t* v = nullptr;
    hrx_hal_buffer_t* attn_out = nullptr;
    hrx_hal_buffer_t* attn_gate = nullptr;
    hrx_hal_buffer_t* proj_out = nullptr;
    hrx_hal_buffer_t* ff_gate = nullptr;
    hrx_hal_buffer_t* ff_up = nullptr;
    hrx_hal_buffer_t* x_f16 = nullptr;
    hrx_hal_buffer_t* qdim_f16 = nullptr;
    hrx_hal_buffer_t* ff_f16 = nullptr;
    hrx_hal_buffer_t* x_f8 = nullptr;
    hrx_hal_buffer_t* qdim_f8 = nullptr;
    hrx_hal_buffer_t* ff_f8 = nullptr;
    hrx_hal_buffer_t* x_scale = nullptr;
    hrx_hal_buffer_t* x_sum32 = nullptr;
    hrx_hal_buffer_t* w_unpack = nullptr;
    hrx_hal_buffer_t* w_scale = nullptr;
    int stream_unpack = 0;
    hrx_hal_buffer_t* ple_tok = nullptr;
    hrx_hal_buffer_t* ple_proj = nullptr;
    hrx_hal_buffer_t* ple_in = nullptr;
    hrx_hal_buffer_t* ple_gate = nullptr;
    hrx_hal_buffer_t* ple_q8 = nullptr;
    hrx_hal_buffer_t* moe_ids = nullptr;
    hrx_hal_buffer_t* moe_wts = nullptr;
    hrx_hal_buffer_t* moe_gate = nullptr;
    hrx_hal_buffer_t* moe_up = nullptr;
    hrx_hal_buffer_t* moe_inter = nullptr;
    hrx_hal_buffer_t* moe_q8 = nullptr;
    hrx_hal_buffer_t* meta = nullptr;
    int max_m = 0;
    bool force_dp4a = false;
    bool force_i8 = false;
    bool force_fp8 = false;
    hrx_hal_buffer_t* df_feats_f16 = nullptr;
    const std::vector<hrx_hal_buffer_t*>* df_pack_meta = nullptr;
    bool allow_w1 = false;
    hrx_hal_buffer_t* splitk_buf = nullptr;
    const std::function<hrx_hal_buffer_t*(int, uint64_t)>* w1_meta_fn = nullptr;
    // Verify FA2 Split-KV (M <= 32): part_o [ns][max_m][nh][hd] f32, part_ml [ns][max_m][nh][2] f32
    int fa_kv_split = 1;
    hrx_hal_buffer_t* fa_part_o = nullptr;
    hrx_hal_buffer_t* fa_part_ml = nullptr;
    bool allow_gu_fused = false;
    hrx_hal_buffer_t* tree_info = nullptr;
  };

  static bool use_dflash_tree_env() {
    if (const char* e = std::getenv("STRATA_HRX_DF_TREE")) {
      return std::string(e) != "0";
    }
    return true;
  }
  static int dflash_tree_m_env(int default_m = 16) {
    if (const char* e = std::getenv("STRATA_HRX_DF_TREE_M")) {
      int v = std::atoi(e);
      if (v == 16 || v == 32) return v;
    }
    return default_m;
  }
  bool is_verify_tree_enabled() const { return vf_tree_enabled; }
  int verify_max_m() const { return vf_verify_m > 0 ? vf_verify_m : df_block_size; }

  std::string base_tree_cfg(int max_m, int kv_split = 1, size_t feat_dim = 0,
                            uint32_t n_kv_override = 0, uint32_t hd_override = 0) const {
    uint32_t nkv = n_kv_override ? n_kv_override : cfg.n_head_kv;
    uint32_t hd = hd_override ? hd_override : cfg.head_dim;
    std::ostringstream tc;
    tc << "config.def @tr.n_head = " << cfg.n_head << " : index\n"
       << "config.def @tr.n_kv = " << nkv << " : index\n"
       << "config.def @tr.head_dim = " << hd << " : index\n"
       << "config.def @tr.max_seq = " << cfg.max_seq << " : index\n"
       << "config.def @tr.max_m = " << max_m << " : index\n"
       << "config.def @tr.kv_split = " << std::max(1, kv_split) << " : index\n";
    if (feat_dim > 0) {
      tc << "config.def @tr.feat_dim = " << feat_dim << " : index\n";
    }
    return tc.str();
  }

  // Emit WMMA FA2 causal (or tree-masked when s.tree_info != nullptr) attention into s.qdim_f16.
  void emit_wmma_fa2_attn(std::vector<DispatchItem>& list, const PfScratch& s, uint32_t l, hrx_hal_buffer_t* pa) {
    auto& lw = layers[l];
    uint32_t l_nkv = cfg.layer_n_head_kv((int)l);
    uint32_t l_hd = cfg.layer_head_dim((int)l);
    bool split_ok = (s.fa_kv_split > 1 && s.fa_part_o && s.fa_part_ml && s.max_m <= 32 &&
                     (layer_kv_type(l) == KV_F16 || layer_kv_type(l) == KV_Q8_0 ||
                      (s.tree_info && layer_kv_type(l) == KV_FP8)));
    if (s.tree_info) {
      std::string tc = base_tree_cfg(s.max_m, split_ok ? s.fa_kv_split : 1, 0, l_nkv, l_hd);
      if (split_ok) {
        const char* sp_mod = (layer_kv_type(l) == KV_FP8) ? "dflash_tree_fp8_gfx12.loom" : "dflash_tree_gfx12.loom";
        const char* sp_sym = (layer_kv_type(l) == KV_FP8) ? "dt_tree_attn_gqa_f16_fp8kv_split"
                           : (layer_kv_type(l) == KV_F16) ? "dt_tree_attn_gqa_f16_f16kv_split"
                                                          : "dt_tree_attn_gqa_f16_q8kv_split";
        push_gz(list, get_kernel(sp_mod, tc, sp_sym),
                {s.q, lw.kcache, lw.vcache, s.fa_part_o, s.fa_part_ml, pa, s.meta, s.tree_info}, (uint32_t)s.fa_kv_split);
        push(list, get_kernel("dflash_tree_gfx12.loom", tc, "dt_tree_attn_split_combine_f16"),
             {s.fa_part_o, s.fa_part_ml, s.qdim_f16, s.meta});
        return;
      }
      const char* fa_mod = (layer_kv_type(l) == KV_FP8) ? "dflash_tree_fp8_gfx12.loom" : "dflash_tree_gfx12.loom";
      const char* fa_sym = (layer_kv_type(l) == KV_FP8) ? "dt_tree_attn_gqa_f16_fp8kv"
                         : (layer_kv_type(l) == KV_F16) ? "dt_tree_attn_gqa_f16_f16kv"
                         : (layer_kv_type(l) == KV_Q8_0) ? "dt_tree_attn_gqa_f16_q8kv"
                         : "dt_tree_attn_gqa_f16_f32kv_ring";
      push(list, get_kernel(fa_mod, tc, fa_sym),
           {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta, s.tree_info});
      return;
    }
    std::ostringstream ac;
    ac << "config.def @wa.n_head = " << cfg.n_head << " : index\n"
       << "config.def @wa.n_kv = " << l_nkv << " : index\n"
       << "config.def @wa.head_dim = " << l_hd << " : index\n"
       << "config.def @wa.max_seq = " << cfg.max_seq << " : index\n"
       << "config.def @wa.max_m = " << s.max_m << " : index\n";
    if (split_ok) {
      ac << "config.def @wa.kv_split = " << s.fa_kv_split << " : index\n";
      const char* sp_sym = (layer_kv_type(l) == KV_F16) ? "wmma_fa2_gqa_causal_f16_f16kv_split"
                                               : "wmma_fa2_gqa_causal_f16_q8kv_split";
      push_gz(list, get_kernel("prefill_wmma_attn_gfx12.loom", ac.str(), sp_sym),
              {s.q, lw.kcache, lw.vcache, s.fa_part_o, s.fa_part_ml, pa, s.meta}, (uint32_t)s.fa_kv_split);
      push(list, get_kernel("prefill_wmma_attn_gfx12.loom", ac.str(), "wa_fa2_split_combine_f16"),
           {s.fa_part_o, s.fa_part_ml, s.qdim_f16, s.meta});
      return;
    }
    if (l_hd == 64 && (layer_kv_type(l) == KV_F16 || layer_kv_type(l) == KV_Q8_0 || layer_kv_type(l) == KV_FP8)) {
      const char* fa64_sym = (layer_kv_type(l) == KV_F16) ? "wmma_fa2_gqa_hd64_f16kv"
                           : (layer_kv_type(l) == KV_Q8_0) ? "wmma_fa2_gqa_hd64_q8kv"
                           : "wmma_fa2_gqa_hd64_fp8kv";
      push(list, get_kernel("prefill_wmma_attn_hd64_gfx12.loom", ac.str(), fa64_sym),
           {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta});
      return;
    }
    if ((l_hd == 256 || l_hd == 512) && layer_kv_type(l) == KV_F16 &&
        l_nkv > 0 && cfg.n_head == 8 * l_nkv &&
        env_flag("STRATA_HRX_FA2_GQA8", false)) {
      const char* g8_sym = (l_hd == 512) ? "wmma_fa2_gqa8_hd512_f16kv" : "wmma_fa2_gqa8_hd256_f16kv";
      push(list, get_kernel("prefill_wmma_attn_gqa8_gfx12.loom", ac.str(), g8_sym),
           {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta});
      return;
    }
    if (l_hd == 512 && (layer_kv_type(l) == KV_F16 || layer_kv_type(l) == KV_Q8_0 || layer_kv_type(l) == KV_FP8 || layer_kv_type(l) == KV_Q4ROT) && env_flag("STRATA_HRX_FA2_HD512", true)) {
      const char* hd512_mod = (layer_kv_type(l) == KV_Q4ROT) ? "prefill_wmma_attn_hd512_q4rot_gfx12.loom" : "prefill_wmma_attn_hd512_gfx12.loom";
      const char* hd512_sym = (layer_kv_type(l) == KV_Q4ROT) ? "wmma_fa2_gqa_hd512_q4rot"
                            : (layer_kv_type(l) == KV_Q8_0) ? "wmma_fa2_gqa_hd512_q8kv"
                            : (layer_kv_type(l) == KV_FP8) ? "wmma_fa2_gqa_hd512_fp8kv"
                            : "wmma_fa2_gqa_hd512_f16kv";
      push(list, get_kernel(hd512_mod, ac.str(), hd512_sym),
           {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta});
      return;
    }
    if (l_hd == 256 && layer_kv_type(l) == KV_Q4ROT && env_flag("STRATA_HRX_FA2_HD256_Q4ROT", true)) {
      push(list, get_kernel("prefill_wmma_attn_hd256_q4rot_gfx12.loom", ac.str(), "wmma_fa2_gqa_hd256_q4rot"),
           {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta});
      return;
    }
    if (l_hd == 128 && layer_kv_type(l) == KV_Q4ROT && env_flag("STRATA_HRX_FA2_HD128_Q4ROT", true)) {
      push(list, get_kernel("prefill_wmma_attn_hd128_q4rot_gfx12.loom", ac.str(), "wmma_fa2_gqa_hd128_q4rot"),
           {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta});
      return;
    }
    if (l_hd == 128 && layer_kv_type(l) == KV_F16 && env_flag("STRATA_HRX_FA2_HD128_TR_1P", false)) {
      const char* etr = std::getenv("STRATA_HRX_FA2_TR_LOAD");
      const int tr_mode = (etr && *etr) ? std::atoi(etr) : 0;
      const char* tr1p_sym = (tr_mode >= 2) ? "wmma_fa2_gqa_f16kv_hd128_transposed_1p_tr_reg"
                           : (tr_mode == 1) ? "wmma_fa2_gqa_f16kv_hd128_transposed_1p_tr"
                                            : "wmma_fa2_gqa_f16kv_hd128_transposed_1p";
      push(list, get_kernel("prefill_wmma_attn_hd128_transposed_gfx12.loom", ac.str(), tr1p_sym),
           {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta});
      return;
    }
    if (l_hd == 128 && layer_kv_type(l) == KV_F16 && env_flag("STRATA_HRX_FA2_HD128_TRANSPOSED", false)) {
      const char* tr_sym = env_flag("STRATA_HRX_FA2_TR_LOAD", false)
                               ? "wmma_fa2_gqa_f16kv_hd128_transposed_tr"
                               : "wmma_fa2_gqa_f16kv_hd128_transposed";
      push(list, get_kernel("prefill_wmma_attn_hd128_transposed_gfx12.loom", ac.str(), tr_sym),
           {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta});
      return;
    }
    if (l_hd == 128 && layer_kv_type(l) == KV_F16 && env_flag("STRATA_HRX_FA2_HD128_FAST", true)) {
      push(list, get_kernel("prefill_wmma_attn_gfx12.loom", ac.str(), "wmma_fa2_gqa_causal_f16_f16kv_hd128"),
           {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta});
      return;
    }
    const char* fa_sym = (layer_kv_type(l) == KV_F16) ? "wmma_fa2_gqa_causal_f16_f16kv"
                       : (layer_kv_type(l) == KV_Q8_0) ? "wmma_fa2_gqa_causal_f16_q8kv"
                       : (layer_kv_type(l) == KV_FP8) ? "wmma_fa2_gqa_causal_f16_fp8kv"
                       : "wmma_fa2_gqa_causal_f16_f32kv_ring";
    push(list, get_kernel("prefill_wmma_attn_gfx12.loom", ac.str(), fa_sym),
         {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta});
  }

  // Verify (M=16) fused gate+up+act -> s.ff_f16. Returns false when not applicable (caller falls back).
  bool emit_vf_gu_fused(std::vector<DispatchItem>& list, const PfScratch& s,
                        const DenseTensorDesc& tg, const DenseTensorDesc& tu,
                        hrx_hal_buffer_t* wg, hrx_hal_buffer_t* wu, bool rp_g, bool rp_u,
                        bool layer_allow = true) {
    if (!s.allow_gu_fused || !layer_allow || hrx_hal_runtime_is_gfx12(rt) == 0) return false;
    const char* sym = select_vf_gu_sym(tg.type, tu.type, rp_g, rp_u, tg.dims[0], tu.dims[0], tg.dims[1], tu.dims[1],
                                       s.max_m, true);
    if (!sym) return false;
    uint64_t cols = tg.dims[0];
    uint64_t rows = tg.dims[1];
    std::ostringstream c;
    c << "config.def @wd.rows = " << rows << " : index\n"
      << "config.def @wd.cols = " << cols << " : index\n"
      << "config.def @wd.bpr32 = " << std::max<uint64_t>(1, cols / 32) << " : index\n"
      << "config.def @wd.bpr256 = " << std::max<uint64_t>(1, cols / 256) << " : index\n"
      << "config.def @wd.max_m = " << s.max_m << " : index\n"
      << "config.def @wd.wg = 256 : index\n"
      << "config.def @wd.act = " << (cfg.is_geglu() ? 1 : 0) << " : index\n";
    const bool use_iq3s_16x16_lut = (s.max_m == 16 && !rp_g && tg.type == 21 && env_flag("STRATA_HRX_IQ3_LUT", true));
    const bool use_q4k_16x16_v2_gu = (s.max_m == 16 && !rp_g && tg.type == 12 && env_flag("STRATA_HRX_Q4K_16X16_V2_GU", true));
    const bool use_iq3s_16x16_fast = (!use_iq3s_16x16_lut && s.max_m == 16 && !rp_g && tg.type == 21 && env_flag("STRATA_HRX_16X16_FAST_IQ3S", false));
    const char* gu_loom = use_iq3s_16x16_lut ? "prefill_wmma_iq3_lut_gfx12.loom"
                                              : (use_q4k_16x16_v2_gu ? "prefill_wmma_q4k_16x16_fast_gfx12.loom"
                                                                     : (use_iq3s_16x16_fast ? "prefill_wmma_16x16_fast_gfx12.loom"
                                                                                            : ((s.max_m == 32 && !rp_g) ? "wmma_32x16_gfx12.loom" : "prefill_wmma_dense_gfx12.loom")));
    if (!rp_g && tg.type == 16 && s.max_m == 16) {
      if (!b_iq2xxs_grid) b_iq2xxs_grid = upload_new_vram(kIq2xxsGridU32, sizeof(kIq2xxsGridU32));
      const bool q2f_gu = env_flag("STRATA_HRX_Q2_GU_SPLIT8", false);
      const bool q2f_pipe = !q2f_gu && env_flag("STRATA_HRX_Q2_GU_PIPE", true);
      const char* q2_mod = (q2f_gu || q2f_pipe) ? "prefill_wmma_q2_16x16_fast_gfx12.loom"
                                              : "prefill_wmma_q2_16x16_gfx12.loom";
      const char* q2_sym = q2f_gu ? "wmma_gemm_gu_iq2_xxs_16x16_fast_act"
                                  : (q2f_pipe ? "wmma_gemm_gu_iq2_xxs_16x16_pipe_act" : sym);
      push(list, get_kernel(q2_mod, c.str(), q2_sym),
           {wg, wu, b_iq2xxs_grid, s.x_f16, s.ff_f16, s.meta});
    } else if (!rp_g && tg.type == 21) {
      if (!b_iq3s_grid) b_iq3s_grid = upload_new_vram(kIq3sGridU32, sizeof(kIq3sGridU32));
      const char* gsym = use_iq3s_16x16_lut ? "wmma_gemm_gu_iq3_s_16x16_lut_act"
                                            : (use_iq3s_16x16_fast ? "wmma_gemm_gu_iq3_s_16x16_fast_act" : sym);
      push(list, get_kernel(gu_loom, c.str(), gsym), {wg, wu, b_iq3s_grid, s.x_f16, s.ff_f16, s.meta});
    } else {
      const char* gsym = use_q4k_16x16_v2_gu ? "wmma_gemm_gu_q4_k_16x16_fast_act" : sym;
      push(list, get_kernel(gu_loom, c.str(), gsym), {wg, wu, s.x_f16, s.ff_f16, s.meta});
    }
    return true;
  }

  static bool is_dp4a_gemm16_type(uint32_t t) {
    return t == 8 || t == 12 || t == 13 || t == 14 || t == 18 || t == 21 || t == 22 || t == 23;
  }

  void emit_pf_gemm_ex(std::vector<DispatchItem>& list, const DenseTensorDesc& ti,
                       hrx_hal_buffer_t* wb, hrx_hal_buffer_t* x_q8, hrx_hal_buffer_t* y,
                       hrx_hal_buffer_t* x_f32, hrx_hal_buffer_t* meta_buf, int m_cap,
                       bool use_gemm16 = false) {
    uint64_t cols = ti.dims[0];
    uint64_t rows = ti.dims[1];
    bool g16 = use_gemm16 && (m_cap <= 16) && is_dp4a_gemm16_type(ti.type);
    const char* pfx = g16 ? "pf_gemm16_" : "pf_gemm_";
    std::ostringstream c;
    c << "config.def @pfd.rows = " << rows << " : index\n"
      << "config.def @pfd.cols = " << cols << " : index\n"
      << "config.def @pfd.max_m = " << m_cap << " : index\n"
      << "config.def @pfd.wg = 256 : index\n";
    if (ti.type == 0) {
      c << "config.def @pfd.bpr = " << (cols / 32) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), "pf_gemm_f32_batch"), {wb, x_f32, y, meta_buf});
    } else if (ti.type == 1) {
      c << "config.def @pfd.bpr = " << (cols / 32) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), "pf_gemm_f16_batch"), {wb, x_f32, y, meta_buf});
    } else if (ti.type == 30) {
      c << "config.def @pfd.bpr = " << (cols / 32) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), "pf_gemm_bf16_batch"), {wb, x_f32, y, meta_buf});
    } else if (ti.type == 2 || ti.type == 3 || ti.type == 6 || ti.type == 7) { // Q4_0, Q4_1, Q5_0, Q5_1
      std::ostringstream qe;
      qe << "config.def @qe.rows = " << rows << " : index\n"
         << "config.def @qe.bpr = " << (cols / 32) << " : index\n"
         << "config.def @qe.max_m = " << m_cap << " : index\n"
         << "config.def @qe.wg = 256 : index\n";
      const char* sym = (ti.type == 2) ? "pf_gemm_q4_0_dp4a"
                      : (ti.type == 3) ? "pf_gemm_q4_1_dp4a"
                      : (ti.type == 6) ? "pf_gemm_q5_0_dp4a"
                                       : "pf_gemm_q5_1_dp4a";
      push(list, get_kernel("dense_quant_ext.loom", qe.str(), sym), {wb, x_q8, y, meta_buf});
    } else if (ti.type == 20) { // IQ4_NL
      std::ostringstream qe;
      qe << "config.def @qe.rows = " << rows << " : index\n"
         << "config.def @qe.bpr = " << (cols / 32) << " : index\n"
         << "config.def @qe.max_m = " << m_cap << " : index\n"
         << "config.def @qe.wg = 256 : index\n";
      push(list, get_kernel("dense_quant_ext.loom", qe.str(), "pf_gemm_iq4_nl_dp4a"), {wb, b_iq4xs_pair, x_q8, y, meta_buf});
    } else if (ti.type == 11) { // Q3_K
      std::ostringstream qe;
      qe << "config.def @qe.rows = " << rows << " : index\n"
         << "config.def @qe.bpr = " << (cols / 256) << " : index\n"
         << "config.def @qe.max_m = " << m_cap << " : index\n"
         << "config.def @qe.wg = 256 : index\n";
      push(list, get_kernel("dense_quant_ext.loom", qe.str(), "pf_gemm_q3_k_dp4a"), {wb, x_q8, y, meta_buf});
    } else if (ti.type == 10) { // Q2_K
      std::ostringstream dq2;
      dq2 << "config.def @dq2.rows = " << rows << " : index\n"
          << "config.def @dq2.bpr = " << (cols / 256) << " : index\n"
          << "config.def @dq2.max_m = " << m_cap << " : index\n"
          << "config.def @dq2.wg = 256 : index\n";
      push(list, get_kernel("dense_gemvs_q2.loom", dq2.str(), "pf_gemm_q2_k_dp4a"), {wb, x_q8, y, meta_buf});
    } else if (ti.type == 16 || ti.type == 17) { // IQ2_XXS, IQ2_XS
      hrx_hal_buffer_t* grid = nullptr;
      const char* sym = nullptr;
      if (ti.type == 16) {
        if (!b_iq2xxs_grid) b_iq2xxs_grid = upload_new_vram(kIq2xxsGridU32, sizeof(kIq2xxsGridU32));
        grid = b_iq2xxs_grid; sym = "pf_gemm_iq2_xxs_dp4a";
      } else {
        if (!b_iq2xs_grid) b_iq2xs_grid = upload_new_vram(kIq2xsGridU32, sizeof(kIq2xsGridU32));
        grid = b_iq2xs_grid; sym = "pf_gemm_iq2_xs_dp4a";
      }
      std::ostringstream dq2;
      dq2 << "config.def @dq2.rows = " << rows << " : index\n"
          << "config.def @dq2.bpr = " << (cols / 256) << " : index\n"
          << "config.def @dq2.max_m = " << m_cap << " : index\n"
          << "config.def @dq2.wg = 256 : index\n";
      push(list, get_kernel("dense_gemvs_q2.loom", dq2.str(), sym), {wb, grid, x_q8, y, meta_buf});
    } else if (ti.type == 8) {
      c << "config.def @pfd.bpr = " << (cols / 32) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), std::string(pfx) + "q8_0_dp4a"), {wb, x_q8, y, meta_buf});
    } else if (ti.type == 12) {
      c << "config.def @pfd.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), std::string(pfx) + "q4_k_dp4a"), {wb, x_q8, y, meta_buf});
    } else if (ti.type == 13) {
      c << "config.def @pfd.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), std::string(pfx) + "q5_k_dp4a"), {wb, x_q8, y, meta_buf});
    } else if (ti.type == 14) {
      c << "config.def @pfd.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), std::string(pfx) + "q6_k_dp4a"), {wb, x_q8, y, meta_buf});
    } else if (ti.type == 23) {
      c << "config.def @pfd.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), std::string(pfx) + "iq4_xs_dp4a"), {wb, b_iq4xs_pair, x_q8, y, meta_buf});
    } else if (ti.type == 18 || ti.type == 21 || ti.type == 22) {
      hrx_hal_buffer_t* grid = nullptr;
      const char* base_sym = nullptr;
      if (ti.type == 18) {
        if (!b_iq3xxs_grid) b_iq3xxs_grid = upload_new_vram(kIq3xxsGridU32, sizeof(kIq3xxsGridU32));
        grid = b_iq3xxs_grid; base_sym = "iq3_xxs_dp4a";
      } else if (ti.type == 21) {
        if (!b_iq3s_grid) b_iq3s_grid = upload_new_vram(kIq3sGridU32, sizeof(kIq3sGridU32));
        grid = b_iq3s_grid; base_sym = "iq3_s_dp4a";
      } else {
        if (!b_iq2s_grid) b_iq2s_grid = upload_new_vram(kIq2sGridU32, sizeof(kIq2sGridU32));
        grid = b_iq2s_grid; base_sym = "iq2_s_dp4a";
      }
      c << "config.def @pfd.bpr = " << (cols / 256) << " : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", c.str(), std::string(pfx) + base_sym), {wb, grid, x_q8, y, meta_buf});
    } else {
      std::fprintf(stderr, "FATAL [DT-PF] unsupported dense tensor type %u for %s\n", ti.type, ti.name.c_str());
      std::exit(1);
    }
  }

  void emit_pf_gemm(std::vector<DispatchItem>& list, const DenseTensorDesc& ti,
                    hrx_hal_buffer_t* wb, hrx_hal_buffer_t* x_q8, hrx_hal_buffer_t* y,
                    hrx_hal_buffer_t* x_f32) {
    emit_pf_gemm_ex(list, ti, wb, x_q8, y, x_f32, pf_meta, pf_max_m);
  }

  static bool is_wmma_dense_type(uint32_t t) {
    return t == 1 || t == 2 || t == 6 || t == 8 || t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 22 || t == 23 || t == 30;
  }

  static int default_wmma_16xn() {
    int req = 16; // default to 16x16 (K-split=8, occ=87-100%, 80.33 tok/s)
    if (const char* e = std::getenv("STRATA_HRX_WMMA_16XN")) {
      int v = std::atoi(e);
      if (v == 16 || v == 32 || v == 64) req = v;
    } else if (const char* e32 = std::getenv("STRATA_HRX_WMMA_16X32")) {
      if (std::string(e32) == "0") req = 64;
    }
    return req;
  }

  static bool use_wmma_16x16_opt() {
    if (const char* e = std::getenv("STRATA_HRX_WMMA_16X16_OPT")) {
      if (std::string(e) == "0") return false;
      if (std::string(e) == "1") return true;
    }
    return true;
  }

  static bool use_wmma_i8() {
    if (const char* e = std::getenv("STRATA_HRX_WMMA_I8")) {
      return std::string(e) == "1";
    }
    return false; // opt-in A/B toggle until parity & speed verified
  }

  static bool is_wmma_i8_16x16_type(uint32_t type, uint64_t cols, uint64_t rows, int m_cap) {
    if (m_cap <= 0 || (m_cap % 16) != 0 || rows < 16) return false;
    if (type == 12 || type == 21) return (cols % 256) == 0; // q4_k, iq3_s
    if (type == 8) return ((cols / 32) % 8) == 0 && (cols % 32) == 0; // q8_0: bpr32 % 8 == 0
    return false;
  }

  static bool use_pf_wmma_i8() {
    if (const char* e = std::getenv("STRATA_HRX_PF_WMMA_I8")) {
      return std::string(e) == "1";
    }
    return false; // opt-in A/B toggle for INT8 WMMA prefill (~195 TOPS)
  }

  static bool use_pf_wmma_fp8() {
    if (const char* e = std::getenv("STRATA_HRX_PF_WMMA_FP8")) {
      return std::string(e) == "1";
    }
    return false; // opt-in A/B toggle for FP8 E4M3 WMMA prefill (RDNA4 gfx12)
  }

  static bool is_wmma_fp8_ok(uint32_t type, uint64_t cols, uint64_t rows, int m_cap) {
    if (m_cap < 128 || rows < 64 || (cols % 256) != 0) return false;
    if (type == 14) {
      return env_flag("STRATA_HRX_PF_WMMA_FP8_FAST", false) &&
             rows >= 128 && ((((uint64_t)m_cap + 127) / 128) * ((rows + 127) / 128)) >= 64;
    }
    return type == 12 || type == 21 || type == 18; // q4_k, iq3_s, iq3_xxs
  }

  void emit_wf_f16_to_f8(std::vector<DispatchItem>& list, uint32_t cols, int m_cap,
                         hrx_hal_buffer_t* x_f16, hrx_hal_buffer_t* x_f8,
                         hrx_hal_buffer_t* x_scale, hrx_hal_buffer_t* x_sum32,
                         hrx_hal_buffer_t* meta_buf) {
    std::ostringstream c;
    c << "config.def @wf.rows = " << cols << " : index\n"
      << "config.def @wf.cols = " << cols << " : index\n"
      << "config.def @wf.bpr32 = " << std::max<uint32_t>(1, cols / 32) << " : index\n"
      << "config.def @wf.bpr256 = " << std::max<uint32_t>(1, cols / 256) << " : index\n"
      << "config.def @wf.max_m = " << m_cap << " : index\n"
      << "config.def @wf.wg = 256 : index\n";
    if (hrx_hal_runtime_is_gfx12(rt) != 0 && (cols % 256) == 0 && env_flag("STRATA_HRX_PF_WMMA_FP8_FAST", false)) {
      push(list, get_kernel("prefill_wmma_fp8_fast_gfx12.loom", c.str(), "wf_quant_f16_to_fp8_fast"),
           {x_f16, x_f8, x_scale, x_sum32, meta_buf});
      return;
    }
    push(list, get_kernel("prefill_wmma_fp8_gfx12.loom", c.str(), "wf_f16_to_f8_batch"),
         {x_f16, x_f8, x_scale, x_sum32, meta_buf});
  }

  void emit_pf_wmma_fp8_gemm(std::vector<DispatchItem>& list, const DenseTensorDesc& ti,
                             hrx_hal_buffer_t* wb, hrx_hal_buffer_t* x_f8,
                             hrx_hal_buffer_t* x_scale, hrx_hal_buffer_t* x_sum32,
                             hrx_hal_buffer_t* y_f32, hrx_hal_buffer_t* meta_buf, int m_cap) {
    uint64_t cols = ti.dims[0];
    uint64_t rows = ti.dims[1];
    uint64_t m_tiles128 = ((uint64_t)m_cap + 127) / 128;
    uint64_t n_tiles128 = (rows + 127) / 128;
    const bool use_128 = (m_cap >= 128 && rows >= 128 && (m_tiles128 * n_tiles128) >= 64);
    const char* suf = use_128 ? "_128x128" : "_64x64";
    std::ostringstream c;
    c << "config.def @wf.rows = " << rows << " : index\n"
      << "config.def @wf.cols = " << cols << " : index\n"
      << "config.def @wf.bpr32 = " << std::max<uint64_t>(1, cols / 32) << " : index\n"
      << "config.def @wf.bpr256 = " << std::max<uint64_t>(1, cols / 256) << " : index\n"
      << "config.def @wf.max_m = " << m_cap << " : index\n"
      << "config.def @wf.wg = 256 : index\n";
    if (ti.type == 12) {
      if (use_128 && hrx_hal_runtime_is_gfx12(rt) != 0 && (cols % 256) == 0 && env_flag("STRATA_HRX_PF_WMMA_FP8_FAST", false)) {
        push(list, get_kernel("prefill_wmma_fp8_fast_gfx12.loom", c.str(), "wmma_fp8_gemm_q4_k_128x128_fast"),
             {wb, x_f8, x_scale, x_sum32, y_f32, meta_buf});
      } else {
        push(list, get_kernel("prefill_wmma_fp8_gfx12.loom", c.str(), std::string("wmma_fp8_gemm_q4_k") + suf),
             {wb, x_f8, x_scale, x_sum32, y_f32, meta_buf});
      }
    } else if (ti.type == 14) {
      push(list, get_kernel("prefill_wmma_q6k_fp8_fast_gfx12.loom", c.str(), "wmma_fp8_gemm_q6_k_128x128_fast"),
           {wb, x_f8, x_scale, x_sum32, y_f32, meta_buf});
    } else if (ti.type == 21) {
      if (!b_iq3s_grid) b_iq3s_grid = upload_new_vram(kIq3sGridU32, sizeof(kIq3sGridU32));
      push(list, get_kernel("prefill_wmma_fp8_gfx12.loom", c.str(), std::string("wmma_fp8_gemm_iq3_s") + suf),
           {wb, b_iq3s_grid, x_f8, x_scale, y_f32, meta_buf});
    } else if (ti.type == 18) {
      if (!b_iq3xxs_grid) b_iq3xxs_grid = upload_new_vram(kIq3xxsGridU32, sizeof(kIq3xxsGridU32));
      push(list, get_kernel("prefill_wmma_fp8_gfx12.loom", c.str(), std::string("wmma_fp8_gemm_iq3_xxs") + suf),
           {wb, b_iq3xxs_grid, x_f8, x_scale, y_f32, meta_buf});
    }
  }

  static bool is_stream_unpack_ok(uint32_t type, uint64_t cols, uint64_t rows, int m_cap) {
    if (m_cap < 128) return false;
    if (type != 12 && type != 14) return false;
    if ((cols % 256) != 0 || (rows % 128) != 0) return false;
    return true;
  }

  void emit_su_f16_to_f8(std::vector<DispatchItem>& list, uint64_t cols, int max_m,
                         hrx_hal_buffer_t* x_f16, hrx_hal_buffer_t* x_f8,
                         hrx_hal_buffer_t* x_scale, hrx_hal_buffer_t* meta_buf) {
    std::ostringstream c;
    c << "config.def @su.rows = 128 : index\n"
      << "config.def @su.cols = " << cols << " : index\n"
      << "config.def @su.bpr32 = " << std::max<uint64_t>(1, cols / 32) << " : index\n"
      << "config.def @su.bpr256 = " << std::max<uint64_t>(1, cols / 256) << " : index\n"
      << "config.def @su.max_m = " << max_m << " : index\n"
      << "config.def @su.wg = 256 : index\n";
    push(list, get_kernel("prefill_wmma_stream_unpack_gfx12.loom", c.str(), "su_quant_f16_to_fp8_nosum"),
         {x_f16, x_f8, x_scale, meta_buf});
  }

  void emit_su_wmma_gemm(std::vector<DispatchItem>& list, const DenseTensorDesc& ti,
                         hrx_hal_buffer_t* wb, hrx_hal_buffer_t* w_unpack, hrx_hal_buffer_t* w_scale,
                         hrx_hal_buffer_t* x_f8, hrx_hal_buffer_t* x_scale,
                         hrx_hal_buffer_t* y_out, hrx_hal_buffer_t* meta_buf,
                         int m_cap, int mode, bool f16out) {
    uint64_t cols = ti.dims[0];
    uint64_t rows = ti.dims[1];
    std::ostringstream c;
    c << "config.def @su.rows = " << rows << " : index\n"
      << "config.def @su.cols = " << cols << " : index\n"
      << "config.def @su.bpr32 = " << std::max<uint64_t>(1, cols / 32) << " : index\n"
      << "config.def @su.bpr256 = " << std::max<uint64_t>(1, cols / 256) << " : index\n"
      << "config.def @su.max_m = " << m_cap << " : index\n"
      << "config.def @su.wg = 256 : index\n";
    const bool is_q6 = (ti.type == 14);
    const bool use_fast_aux = (mode == 1) && env_flag("STRATA_HRX_SU_FAST_AUX", true);
    const char* deq_mod = use_fast_aux ? "prefill_su_fast_aux_gfx12.loom"
                                       : "prefill_wmma_stream_unpack_gfx12.loom";
    const char* deq_sym = (mode >= 2) ? (is_q6 ? "su_dequant_q6_k_to_fp8_b256" : "su_dequant_q4_k_to_fp8_b256")
                        : use_fast_aux ? (is_q6 ? "su_dequant_q6_k_to_fp8_row_1p" : "su_dequant_q4_k_to_fp8_row_1p")
                                       : (is_q6 ? "su_dequant_q6_k_to_fp8_row" : "su_dequant_q4_k_to_fp8_row");
    const bool use_sb = (mode == 1) && env_flag("STRATA_HRX_SU_SB", true);
    const char* gemm_sym = (mode >= 2) ? (f16out ? "wmma_gemm_fp8_128x128_su_b256_f16out" : "wmma_gemm_fp8_128x128_su_b256")
                         : use_sb      ? (f16out ? "wmma_gemm_fp8_128x128_su_sb_f16out" : "wmma_gemm_fp8_128x128_su_sb")
                                       : (f16out ? "wmma_gemm_fp8_128x128_su_f16out" : "wmma_gemm_fp8_128x128_su");
    push(list, get_kernel(deq_mod, c.str(), deq_sym),
         {wb, w_unpack, w_scale, meta_buf});
    push(list, get_kernel("prefill_wmma_stream_unpack_gfx12.loom", c.str(), gemm_sym),
         {w_unpack, w_scale, x_f8, x_scale, y_out, meta_buf});
  }

  static bool allow_pf_i8_128x128() {
    if (const char* et = std::getenv("STRATA_HRX_PF_I8_TILE")) {
      if (std::string(et) == "64") return false;
    }
    return true;
  }

  static const char* select_pf_wmma_i8_suffix(uint32_t type, uint64_t cols, uint64_t rows,
                                              int m_cap, bool allow_128x128) {
    if (m_cap < 64) return "_16x16";
    uint64_t bpr32 = std::max<uint64_t>(1, cols / 32);
    bool type_ok = (type == 12 || type == 13 || type == 14 ||
                    type == 16 || type == 10 ||
                    type == 18 || type == 21 || type == 22 ||
                    (type == 8 && (bpr32 % 2) == 0));
    if (allow_128x128 && m_cap >= 128 && rows >= 128 && type_ok) {
      return "_128x128";
    }
    return "_128x64";
  }

  static bool is_wmma_i8_128x64_type(uint32_t type, uint64_t cols, uint64_t rows, int m_cap) {
    if (m_cap < 64 || rows < 64) return false;
    if (type == 8) return (cols % 32) == 0; // q8_0
    if (type == 12 || type == 13 || type == 14 || type == 16 || type == 18 || type == 21 || type == 22) {
      return (cols % 256) == 0; // q4_k, q5_k, q6_k, iq2_xxs, iq3_xxs, iq3_s, iq2_s
    }
    if (type == 10) {
      return m_cap >= 128 && rows >= 128 && (cols % 256) == 0; // q2_k: 128x128 only
    }
    return false;
  }

  static bool is_wmma_i8_ok(uint32_t type, uint64_t cols, uint64_t rows, int m_cap) {
    if (m_cap <= 16) return is_wmma_i8_16x16_type(type, cols, rows, m_cap);
    return is_wmma_i8_128x64_type(type, cols, rows, m_cap);
  }

  void emit_pf_wmma_i8_gemm(std::vector<DispatchItem>& list, const DenseTensorDesc& ti,
                            hrx_hal_buffer_t* wb, hrx_hal_buffer_t* x_q8, hrx_hal_buffer_t* y_f32,
                            hrx_hal_buffer_t* meta_buf, int m_cap) {
    uint64_t cols = ti.dims[0];
    uint64_t rows = ti.dims[1];
    uint64_t bpr32 = std::max<uint64_t>(1, cols / 32);
    uint64_t bpr256 = std::max<uint64_t>(1, cols / 256);
    bool use_128x64 = (m_cap >= 64);
    const char* suf = select_pf_wmma_i8_suffix(ti.type, cols, rows, m_cap, allow_pf_i8_128x128());
    std::ostringstream c;
    c << "config.def @wi.rows = " << rows << " : index\n"
      << "config.def @wi.cols = " << cols << " : index\n"
      << "config.def @wi.bpr32 = " << bpr32 << " : index\n"
      << "config.def @wi.bpr256 = " << bpr256 << " : index\n"
      << "config.def @wi.max_m = " << m_cap << " : index\n"
      << "config.def @wi.wg = 256 : index\n";
    if (ti.type == 8) {
      push(list, get_kernel("prefill_wmma_i8_gfx12.loom", c.str(), std::string("wmma_i8_gemm_q8_0") + suf),
           {wb, x_q8, y_f32, meta_buf});
    } else if (ti.type == 12) {
      if (std::string(suf) == "_16x16" && env_flag("STRATA_HRX_I8_Q4K_16X16_FAST", false)) {
        push(list, get_kernel("prefill_wmma_i8_q4k_16x16_gfx12.loom", c.str(), "wmma_i8_gemm_q4_k_16x16_fast"),
             {wb, x_q8, y_f32, meta_buf});
      } else if (std::string(suf) == "_128x128" && env_flag("STRATA_HRX_I8_Q4K_FAST", false)) {
        push(list, get_kernel("prefill_wmma_i8_q4k_fast_gfx12.loom", c.str(), "wmma_i8_gemm_q4_k_128x128_shared"),
             {wb, x_q8, y_f32, meta_buf});
      } else {
        push(list, get_kernel("prefill_wmma_i8_gfx12.loom", c.str(), std::string("wmma_i8_gemm_q4_k") + suf),
             {wb, x_q8, y_f32, meta_buf});
      }
    } else if (ti.type == 13 && use_128x64) {
      push(list, get_kernel("prefill_wmma_i8_gfx12.loom", c.str(), std::string("wmma_i8_gemm_q5_k") + suf),
           {wb, x_q8, y_f32, meta_buf});
    } else if (ti.type == 14 && use_128x64) {
      if (std::string(suf) == "_128x128" && env_flag("STRATA_HRX_I8_Q4K_FAST", false)) {
        push(list, get_kernel("prefill_wmma_i8_q4k_fast_gfx12.loom", c.str(), "wmma_i8_gemm_q6_k_128x128_shared"),
             {wb, x_q8, y_f32, meta_buf});
      } else {
        push(list, get_kernel("prefill_wmma_i8_gfx12.loom", c.str(), std::string("wmma_i8_gemm_q6_k") + suf),
             {wb, x_q8, y_f32, meta_buf});
      }
    } else if (ti.type == 16 && use_128x64) {
      if (!b_iq2xxs_grid) b_iq2xxs_grid = upload_new_vram(kIq2xxsGridU32, sizeof(kIq2xxsGridU32));
      push(list, get_kernel("prefill_wmma_i8_q2_gfx12.loom", c.str(), std::string("wmma_i8_gemm_iq2_xxs") + suf),
           {wb, b_iq2xxs_grid, x_q8, y_f32, meta_buf});
    } else if (ti.type == 10 && m_cap >= 128 && rows >= 128) {
      push(list, get_kernel("prefill_wmma_i8_q2_gfx12.loom", c.str(), "wmma_i8_gemm_q2_k_128x128"),
           {wb, x_q8, y_f32, meta_buf});
    } else if (ti.type == 18 && use_128x64) {
      if (!b_iq3xxs_grid) b_iq3xxs_grid = upload_new_vram(kIq3xxsGridU32, sizeof(kIq3xxsGridU32));
      push(list, get_kernel("prefill_wmma_i8_gfx12.loom", c.str(), std::string("wmma_i8_gemm_iq3_xxs") + suf),
           {wb, b_iq3xxs_grid, x_q8, y_f32, meta_buf});
    } else if (ti.type == 21) {
      if (!b_iq3s_grid) b_iq3s_grid = upload_new_vram(kIq3sGridU32, sizeof(kIq3sGridU32));
      push(list, get_kernel("prefill_wmma_i8_gfx12.loom", c.str(), std::string("wmma_i8_gemm_iq3_s") + suf),
           {wb, b_iq3s_grid, x_q8, y_f32, meta_buf});
    } else if (ti.type == 22 && use_128x64) {
      if (!b_iq2s_grid) b_iq2s_grid = upload_new_vram(kIq2sGridU32, sizeof(kIq2sGridU32));
      push(list, get_kernel("prefill_wmma_i8_gfx12.loom", c.str(), std::string("wmma_i8_gemm_iq2_s") + suf),
           {wb, b_iq2s_grid, x_q8, y_f32, meta_buf});
    } else {
      std::fprintf(stderr, "FATAL [DT-WI8] unsupported tensor type %u (m_cap=%d) for %s\n",
                   ti.type, m_cap, ti.name.c_str());
      std::exit(1);
    }
  }

  static bool is_wmma_16x16_opt_type(uint32_t type) {
    // Upper dominant types verified in prefill_wmma_dense_gfx12.loom (#227/#233)
    // plus q2_k(10), iq2_xxs(16), iq2_xs(17) in prefill_wmma_q2_16x16_gfx12.loom.
    return type == 10 || type == 12 || type == 13 || type == 16 || type == 17 ||
           type == 18 || type == 21 || type == 22 || type == 30;
  }

  static const char* select_wmma_16xn_suffix_for_req(int req, uint32_t type, uint64_t cols, uint64_t rows, int m_cap,
                                                     bool enable_16x16_opt = false) {
    bool is_kq = (type == 10 || type == 12 || type == 13 || type == 14 || type == 16 || type == 17 ||
                  type == 18 || type == 21 || type == 22 || type == 23);
    if (req == 16 && (m_cap % 16) == 0 && rows >= 16 && (is_kq || (cols % 256) == 0)) {
      return (enable_16x16_opt && is_wmma_16x16_opt_type(type)) ? "_16x16_opt" : "_16x16";
    }
    if (req <= 32 && rows >= 32 && (is_kq || (cols % 128) == 0)) return "_16x32";
    if (rows >= 64) return "_16x64";
    return nullptr;
  }

  // ---- Round 7 toggles (all opt-out via env; final defaults decided by @verifier A/B) ----
  static int env_choice_int(const char* name, int def_v, std::initializer_list<int> allowed) {
    if (const char* e = std::getenv(name)) {
      if (e[0] != '\0') {
        int v = std::atoi(e);
        for (int a : allowed) if (a == v) return v;
      }
    }
    return def_v;
  }
  static bool env_flag(const char* name, bool def_v) {
    if (const char* e = std::getenv(name)) {
      if (std::string(e) == "0") return false;
      if (std::string(e) == "1") return true;
    }
    return def_v;
  }
  // STRATA_HRX_CHAIN_IO: 1 = submit token upload, decode step and result download as one chain (default) / 0 = one by one.
  static bool use_chain_io() {
    static const bool on = env_flag("STRATA_HRX_CHAIN_IO", true);
    return on;
  }
  // Decode fused Post-Norm residual + Pre-Norm -> Q8_1. dense_decode_norm.loom is bit-identical to the legacy kernel but
  // hides its memory round trips; it needs n_embd % 256 == 0 (workgroup size) and n_embd * 4 B of workgroup memory.
  static bool use_fast_fused_norm(uint32_t n_embd, bool enable) {
    return enable && n_embd >= 256 && n_embd <= 8192 && (n_embd % 256) == 0;
  }
  // STRATA_HRX_FAST_NORM: 0 = generic kernel, 1 = dense_decode_norm.loom, unset / 2 = the gfx12 version where it pays off
  // (it needs instruction prefetch). All three give the same bits.
  static const char* fast_norm_module(bool gfx12, const char* fast_norm, const char* inst_prefetch) {
    const bool no_prefetch = inst_prefetch && *inst_prefetch && std::atoi(inst_prefetch) <= 0;
    const bool plain = !gfx12 || (fast_norm && *fast_norm ? std::string(fast_norm) != "2" : no_prefetch);
    return plain ? "dense_decode_norm.loom" : "dense_decode_norm_gfx12.loom";
  }
  hrx_hal_kernel_t* fused_post_pre_norm_kernel(const std::string& dc) {
    if (use_fast_fused_norm(cfg.n_embd, env_flag("STRATA_HRX_FAST_NORM", true))) {
      std::string nc = "config.def @dn.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @dn.wg = 256 : index\n";
      const char* mod = fast_norm_module(hrx_hal_runtime_is_gfx12(rt) != 0, std::getenv("STRATA_HRX_FAST_NORM"), std::getenv("STRATA_HRX_INST_PREFETCH"));
      return get_kernel(mod, nc, "dn_fused_postnorm_res_prenorm_q8_1");
    }
    return get_kernel("dense_transformer_ops.loom", dc, "dt_fused_postnorm_res_prenorm_q8_1");
  }
  hrx_hal_kernel_t* fast_res_prenorm_kernel(const std::string& pe_cfg) {
    if ((hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_FAST_NORM", true) &&
        cfg.n_embd >= 256 && cfg.n_embd <= 8192 && (cfg.n_embd % 32) == 0) {
      std::string nc = "config.def @dn.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @dn.wg = 256 : index\n";
      const char* sym = ((cfg.n_embd % 256) == 0) ? "dn_res_scaled_prenorm_q8_1" : "dn_res_scaled_prenorm_q8_1_tail";
      return get_kernel("dense_decode_norm_gfx12.loom", nc, sym);
    }
    return get_kernel("dense_perf_ext.loom", pe_cfg, "dt_res_scaled_prenorm_q8_1");
  }
  hrx_hal_kernel_t* fast_rmsnorm_q8_kernel(const std::string& dc) {
    if ((hrx_hal_runtime_is_gfx12(rt) != 0) && env_flag("STRATA_HRX_FAST_NORM", true) &&
        cfg.n_embd >= 256 && cfg.n_embd <= 8192 && (cfg.n_embd % 32) == 0) {
      std::string nc = "config.def @dn.dim = " + std::to_string(cfg.n_embd) + " : index\nconfig.def @dn.wg = 256 : index\n";
      const char* sym = ((cfg.n_embd % 256) == 0) ? "dn_rmsnorm_q8_1" : "dn_rmsnorm_q8_1_tail";
      return get_kernel("dense_decode_norm_gfx12.loom", nc, sym);
    }
    return get_kernel("dense_transformer_ops.loom", dc, "dt_rmsnorm_q8_1");
  }
  // STRATA_HRX_FAST_ATTN: 0 = generic split attention, 1 = dense_decode_attn_gfx12.loom wherever it applies, unset = only with
  // the KV cache in VRAM (with it in system memory PCIe is the limit and nothing is gained). Same bits either way.
  // The kernel is written for 128-wide heads and reloads a slot within the first 16 for masked-out tokens.
  static bool use_fast_split_attn(bool gfx12, bool f16_kv, uint32_t head_dim, uint32_t kv_capacity, bool kv_in_vram, const char* fast_attn) {
    if (!gfx12 || !f16_kv || head_dim != 128 || kv_capacity < 16) return false;
    return fast_attn && *fast_attn ? std::atoi(fast_attn) != 0 : kv_in_vram;
  }
  // STRATA_HRX_DECODE_KV_SPLIT: 0=off / 2 / 4 / 8 / 16 / 32 (auto scales with max_seq for MALL/Infinity Cache).
  static int decode_kv_split_for(uint32_t n_head, int max_seq) {
    int def_v = default_decode_kv_split(n_head, max_seq);
    int v = env_choice_int("STRATA_HRX_DECODE_KV_SPLIT", def_v, {0, 1, 2, 4, 8, 16, 32});
    return (v <= 1) ? 1 : v;
  }
  // STRATA_HRX_VF_KV_SPLIT: 0=off / 2 / 4 / 8 / 16 (default 4). Returns 1 when off.
  static int vf_kv_split() {
    int v = env_choice_int("STRATA_HRX_VF_KV_SPLIT", 4, {0, 1, 2, 4, 8, 16});
    return (v <= 1) ? 1 : v;
  }
  static bool use_ffn_gu_fused() { return env_flag("STRATA_HRX_FFN_GU_FUSED", true); }
  static bool use_gqa_combine_q8() { return env_flag("STRATA_HRX_GQA_COMBINE_Q8", true); }
  static bool use_ffn_gu_q8() { return env_flag("STRATA_HRX_FFN_GU_Q8", true); }
  // STRATA_HRX_FAST_GEMV: 1 = dense_decode_gemv.loom where it applies (default, gfx12 only), 0 = previous kernels.
  bool fast_gemv_enabled() const { return env_flag("STRATA_HRX_FAST_GEMV", true) && hrx_hal_runtime_is_gfx12(rt) != 0; }
  // STRATA_HRX_FAST_Q4K_GU: 1 = dense_decode_q4k_gu_gfx12.loom @gemv_gu_act_q4_k_q8_1_pipe (default), 0 = legacy.
  static bool use_fast_q4k_gu() { return env_flag("STRATA_HRX_FAST_Q4K_GU", true); }
  // STRATA_HRX_FAST_LM_HEAD: 1 = allow fast GEMV on output.weight LM head (default), 0 = legacy allow_fast=false.
  static bool use_fast_lm_head() { return env_flag("STRATA_HRX_FAST_LM_HEAD", true); }
  // STRATA_HRX_FAST_GEMV_SKIP: comma-separated kernel names (exact match) to leave out, for one-by-one A/B runs (default empty).
  static std::string fast_gemv_skip() {
    const char* e = std::getenv("STRATA_HRX_FAST_GEMV_SKIP");
    return e ? e : "";
  }
  static bool use_wmma_16x64() { return env_flag("STRATA_HRX_WMMA_16X64", false); }
  static int vf_gu_fused_env() {
    if (const char* e = std::getenv("STRATA_HRX_VF_GU_FUSED")) {
      if (std::string(e) == "0") return 0;
      if (std::string(e) == "1") return 1;
    }
    return -1; // auto
  }
  static bool resolve_vf_gu_fused(bool has_offload, int env_override) {
    if (env_override == 0) return false;
    if (env_override == 1) return true;
    return !has_offload; // auto: ON on full-VRAM models, OFF when GTT/staging offloaded
  }
  bool use_vf_gu_fused() const {
    return resolve_vf_gu_fused(n_layers_gtt > 0 || n_layers_staging > 0, vf_gu_fused_env());
  }
  // Per-layer auto policy: fuse gate+up+act on all full-VRAM layers even when other layers are GTT-offloaded.
  bool use_vf_gu_fused_for_layer(uint32_t l) const {
    int env = vf_gu_fused_env();
    if (env == 0) return false;
    if (env == 1) return true;
    return (l < layers.size() && layers[l].loc == LOC_VRAM);
  }

  static bool is_wmma_16x64_opt_type(uint32_t type) {
    // q4_k(12), q5_k(13), iq3_xxs(18), iq3_s(21), iq2_s(22) (+ rp_iq3s handled separately)
    return type == 12 || type == 13 || type == 18 || type == 21 || type == 22;
  }
  static const char* select_wmma_16x64_opt(uint32_t type, uint64_t cols, uint64_t rows, int m_cap,
                                           bool enable, bool is_rp = false) {
    if (!enable || m_cap != 16 || rows < 64 || (rows % 64) != 0 || (cols % 256) != 0) return nullptr;
    if (is_rp) return (type == 21) ? "_16x64_opt" : nullptr;
    return is_wmma_16x64_opt_type(type) ? "_16x64_opt" : nullptr;
  }

  // Decode T=1 fused gate+up+act GEMV symbol (dense_ffn_fused.loom or repack_vperm_gfx12.loom). nullptr => unfused fallback.
  static const char* select_ffn_gu_sym(uint32_t tg, uint32_t tu, bool rp_g, bool rp_u,
                                       uint64_t cols_g, uint64_t cols_u, uint64_t rows_g, uint64_t rows_u,
                                       bool enable) {
    if (!enable || tg != tu || cols_g != cols_u || rows_g != rows_u || (cols_g % 256) != 0) return nullptr;
    if (rp_g != rp_u) return nullptr;
    if (rp_g) {
      if (tg == 21) return "gemv_gu_act_rp_iq3s_dp4a";
      if (tg == 22) return "gemv_gu_act_rp_iq2s_dp4a";
      if (tg == 18) return "gemv_gu_act_rp_iq3xxs_dp4a";
      return nullptr;
    }
    if (tg == 12) return "gemv_gu_act_q4_k_dp4a";
    if (tg == 21) return "gemv_gu_act_iq3_s_dp4a";
    if (tg == 18) return "gemv_gu_act_iq3_xxs_dp4a";
    if (tg == 22) return "gemv_gu_act_iq2_s_dp4a";
    return nullptr;
  }

  // Decode T=1 fused gate+up+act -> direct Q8_1 GEMV symbol (dense_ffn_fused.loom or repack_vperm_gfx12.loom). nullptr => fallback.
  static const char* select_ffn_gu_q8_sym(uint32_t tg, uint32_t tu, bool rp_g, bool rp_u,
                                          uint64_t cols_g, uint64_t cols_u, uint64_t rows_g, uint64_t rows_u,
                                          bool enable) {
    if (!enable || tg != tu || cols_g != cols_u || rows_g != rows_u ||
        (cols_g % 256) != 0 || (rows_g % 32) != 0) return nullptr;
    if (rp_g != rp_u) return nullptr;
    if (rp_g) {
      if (tg == 21) return "gemv_gu_act_rp_iq3s_q8_1";
      if (tg == 22) return "gemv_gu_act_rp_iq2s_q8_1";
      if (tg == 18) return "gemv_gu_act_rp_iq3xxs_q8_1";
      return nullptr;
    }
    if (tg == 2) return "gemv_gu_act_q4_0_q8_1";
    if (tg == 10) return "gemv_gu_act_q2_k_q8_1";
    if (tg == 11) return "gemv_gu_act_q3_k_q8_1";
    if (tg == 12) return "gemv_gu_act_q4_k_q8_1";
    if (tg == 16) return "gemv_gu_act_iq2_xxs_q8_1";
    if (tg == 17) return "gemv_gu_act_iq2_xs_q8_1";
    if (tg == 20) return "gemv_gu_act_iq4_nl_q8_1";
    if (tg == 21) return "gemv_gu_act_iq3_s_q8_1";
    if (tg == 18) return "gemv_gu_act_iq3_xxs_q8_1";
    if (tg == 22) return "gemv_gu_act_iq2_s_q8_1";
    return nullptr;
  }

  // Decode T=1 GEMVs with more weight reads in flight (dense_decode_gemv.loom, bit-identical outputs).
  // Only shapes measured to be faster on gfx1201 are listed; nullptr => existing kernel.
  // The first matching row that is not skipped wins, so skipping a kernel falls back to the next row of the same shape, if any.
  struct FastGemv { bool gu; uint32_t type; uint64_t bpr, min_rows, max_rows; const char* sym; const char* mod; };
  static constexpr FastGemv kFastGemvs[] = {
      {false, 21, 26, 4096, 4096, "gemv_iq3_s_dp4a_2row_pipe", "dense_decode_gemv.loom"},
      {false, 21, 16, 6656, 6656, "gemv_iq3_s_dp4a_2row_x2", "dense_decode_gemv.loom"},
      {false, 21, 78, 6656, 6656, "gemv_iq3_s_dp4a_pipe2", "dense_decode_gemv.loom"},
      {false, 18, 26, 4096, 4096, "gemv_iq3_xxs_dp4a_2row_x2", "dense_decode_gemv.loom"},
      {true, 12, 26, 19968, 19968, "gemv_gu_act_q4_k_q8_1_pipe", "dense_decode_q4k_gu_gfx12.loom"},
      {true, 12, 16, 11008, 11008, "gemv_gu_act_q4_k_q8_1_pipe", "dense_decode_q4k_gu_gfx12.loom"},
      {true, 12, 6, 6144, 12288, "gemv_gu_act_q4_k_q8_1_pipe", "dense_decode_q4k_gu_gfx12.loom"},
      {true, 21, 26, 19968, 19968, "gemv_gu_act_iq3_s_q8_1_pipe", "dense_decode_gemv.loom"},
      {true, 22, 26, 19968, 19968, "gemv_gu_act_iq2_s_q8_1_2row_x2", "dense_decode_gemv.loom"},
      {true, 18, 26, 19968, 19968, "gemv_gu_act_iq3_xxs_q8_1_pipe", "dense_decode_gemv.loom"},
  };
  static std::vector<std::string> split_kernel_names(const std::string& list) {
    std::vector<std::string> out;
    std::istringstream is(list);
    for (std::string t; std::getline(is, t, ',');) {
      t.erase(0, t.find_first_not_of(" \t"));
      t.erase(t.find_last_not_of(" \t") + 1);
      if (!t.empty()) out.push_back(t);
    }
    return out;
  }
  static const FastGemv* select_fast_gemv(uint32_t type, uint64_t cols, uint64_t rows, bool gu, bool enable,
                                          const std::string& skip = "") {
    if (!enable || (cols % 256) != 0 || (rows % (gu ? 32 : 2)) != 0) return nullptr;
    const std::vector<std::string> skipped = split_kernel_names(skip);
    for (const FastGemv& r : kFastGemvs) {
      if (r.gu == gu && r.type == type && cols / 256 == r.bpr && rows >= r.min_rows && rows <= r.max_rows &&
          std::find(skipped.begin(), skipped.end(), r.sym) == skipped.end()) return &r;
    }
    return nullptr;
  }
  static std::string fast_gemv_unknown_skip(const std::string& skip) {
    std::string bad;
    for (const std::string& n : split_kernel_names(skip)) {
      if (std::none_of(std::begin(kFastGemvs), std::end(kFastGemvs), [&](const FastGemv& r) { return n == r.sym; })) bad += (bad.empty() ? "" : ",") + n;
    }
    return bad;
  }
  static std::string fast_gemv_cfg(uint64_t rows, uint64_t cols, int act = 0) {
    std::ostringstream os;
    os << "config.def @fg.rows = " << rows << " : index\n"
       << "config.def @fg.bpr = " << (cols / 256) << " : index\n"
       << "config.def @fg.wg = 256 : index\n"
       << "config.def @fg.act = " << act << " : index\n";
    return os.str();
  }

  // Verify (M=16) fused gate+up+act WMMA symbol writing f16 directly to ff_f16. nullptr => unfused.
  static const char* select_vf_gu_sym(uint32_t tg, uint32_t tu, bool rp_g, bool rp_u,
                                      uint64_t cols_g, uint64_t cols_u, uint64_t rows_g, uint64_t rows_u,
                                      int m_cap, bool enable) {
    if (!enable || (m_cap != 16 && m_cap != 32) || tg != tu || cols_g != cols_u || rows_g != rows_u) return nullptr;
    if ((cols_g % 256) != 0 || rows_g < 16 || (rows_g % 16) != 0) return nullptr;
    if (rp_g != rp_u) return nullptr;
    if (m_cap == 32) {
      if (rp_g) return nullptr;
      if (tg == 12) return "wmma_gemm_gu_q4_k_32x16_opt_act";
      if (tg == 21) return "wmma_gemm_gu_iq3_s_32x16_opt_act";
      return nullptr;
    }
    if (rp_g) {
      if (tg == 21) return "wmma_gemm_gu_rp_iq3s_16x16_opt_act";
      if (tg == 22) return "wmma_gemm_gu_rp_iq2s_16x16_opt_act";
      if (tg == 18) return "wmma_gemm_gu_rp_iq3xxs_16x16_opt_act";
      return nullptr;
    }
    if (tg == 12) return "wmma_gemm_gu_q4_k_16x16_opt_act";
    if (tg == 16) return "wmma_gemm_gu_iq2_xxs_16x16_opt_act";
    if (tg == 21) return "wmma_gemm_gu_iq3_s_16x16_opt_act";
    return nullptr;
  }

  static const char* resolve_wmma_16xn_suffix(uint32_t type, uint64_t cols, uint64_t rows, int m_cap) {
    if (default_wmma_16xn() == 16) {
      if (const char* s64 = select_wmma_16x64_opt(type, cols, rows, m_cap, use_wmma_16x64())) return s64;
    }
    return select_wmma_16xn_suffix_for_req(default_wmma_16xn(), type, cols, rows, m_cap, use_wmma_16x16_opt());
  }

  static bool use_wmma_16x16_w1() {
    if (const char* e = std::getenv("STRATA_HRX_WMMA_16X16_W1")) {
      if (std::string(e) == "0") return false;
      if (std::string(e) == "1") return true;
    }
    return false; // default OFF: 16x16_opt (38.13 ms/rd) beats w1 Split-K (48.27 ms/rd)
  }

  static bool is_w1_type(uint32_t type) {
    return type == 12 || type == 13 || type == 18 || type == 21 || type == 22 || type == 30;
  }

  static int select_w1_split_k(uint64_t rows, uint64_t cols, int m_cap) {
    if (m_cap != 16 || (rows % 16) != 0 || rows > 6656) return 1;
    uint64_t bpr = std::max<uint64_t>(1, cols / 256);
    int sk = (rows <= 512) ? 8 : 4;
    if (const char* e = std::getenv("STRATA_HRX_W1_SPLIT_K")) {
      int v = std::atoi(e);
      if (v == 1 || v == 2 || v == 4 || v == 8) sk = v;
    }
    while (sk > 1 && (bpr / (uint64_t)sk) < 2) sk >>= 1;
    return sk;
  }

  void emit_pf_wmma_gemm_for_m(std::vector<DispatchItem>& list, const DenseTensorDesc& ti,
                               hrx_hal_buffer_t* wb, hrx_hal_buffer_t* x_f16, hrx_hal_buffer_t* y_f32,
                               hrx_hal_buffer_t* meta_buf, int m_cap,
                               bool is_rp = false,
                               bool allow_w1 = false,
                               hrx_hal_buffer_t* splitk_buf = nullptr,
                               const std::function<hrx_hal_buffer_t*(int, uint64_t)>* w1_meta_fn = nullptr) {
    uint64_t cols = ti.dims[0];
    uint64_t rows = ti.dims[1];
    uint64_t bpr32 = std::max<uint64_t>(1, cols / 32);
    uint64_t bpr256 = std::max<uint64_t>(1, cols / 256);
    // Only dispatch w1 when Split-K > 1 and rows <= 6656; large N keeps fast 16x16_opt (wg=256).
    int sk = (allow_w1 && use_wmma_16x16_w1() && splitk_buf && w1_meta_fn && m_cap == 16 &&
              rows >= 16 && rows <= 6656 && (cols % 256) == 0 &&
              ((is_rp && ti.type == repack::kIq3sTypeId) || (!is_rp && is_w1_type(ti.type))))
                 ? select_w1_split_k(rows, cols, m_cap)
                 : 1;
    if (sk > 1) {
      hrx_hal_buffer_t* wm = (*w1_meta_fn)(sk, rows);
      std::ostringstream c;
      c << "config.def @wd.rows = " << rows << " : index\n"
        << "config.def @wd.cols = " << cols << " : index\n"
        << "config.def @wd.bpr32 = " << bpr32 << " : index\n"
        << "config.def @wd.bpr256 = " << bpr256 << " : index\n"
        << "config.def @wd.max_m = " << m_cap << " : index\n"
        << "config.def @wd.wg = 256 : index\n"
        << "config.def @wd.split_k = " << sk << " : index\n";
      if (is_rp && ti.type == repack::kIq3sTypeId) {
        push_gz(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), "wmma_gemm_rp_iq3s_16x16_w1"),
                {wb, x_f16, splitk_buf, wm}, (uint32_t)sk);
      } else if (ti.type == 12) {
        push_gz(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), "wmma_gemm_q4_k_16x16_w1"),
                {wb, x_f16, splitk_buf, wm}, (uint32_t)sk);
      } else if (ti.type == 13) {
        push_gz(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), "wmma_gemm_q5_k_16x16_w1"),
                {wb, x_f16, splitk_buf, wm}, (uint32_t)sk);
      } else if (ti.type == 30) {
        push_gz(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), "wmma_gemm_bf16_16x16_w1"),
                {wb, x_f16, splitk_buf, wm}, (uint32_t)sk);
      } else if (ti.type == 18) {
        if (!b_iq3xxs_grid) b_iq3xxs_grid = upload_new_vram(kIq3xxsGridU32, sizeof(kIq3xxsGridU32));
        push_gz(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), "wmma_gemm_iq3_xxs_16x16_w1"),
                {wb, b_iq3xxs_grid, x_f16, splitk_buf, wm}, (uint32_t)sk);
      } else if (ti.type == 21) {
        if (!b_iq3s_grid) b_iq3s_grid = upload_new_vram(kIq3sGridU32, sizeof(kIq3sGridU32));
        push_gz(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), "wmma_gemm_iq3_s_16x16_w1"),
                {wb, b_iq3s_grid, x_f16, splitk_buf, wm}, (uint32_t)sk);
      } else if (ti.type == 22) {
        if (!b_iq2s_grid) b_iq2s_grid = upload_new_vram(kIq2sGridU32, sizeof(kIq2sGridU32));
        push_gz(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), "wmma_gemm_iq2_s_16x16_w1"),
                {wb, b_iq2s_grid, x_f16, splitk_buf, wm}, (uint32_t)sk);
      }
      push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_m(m_cap, (uint32_t)rows), "pd_splitk_reduce_f32"),
           {splitk_buf, y_f32, wm});
      return;
    }
    if (is_rp && (ti.type == repack::kIq3sTypeId || ti.type == repack::kIq2sTypeId || ti.type == repack::kIq3xxsTypeId)) {
      uint64_t m_tiles128 = ((uint64_t)m_cap + 127) / 128;
      uint64_t n_tiles128 = (rows + 127) / 128;
      const char* rp64 = (ti.type == repack::kIq3sTypeId)
                             ? select_wmma_16x64_opt(ti.type, cols, rows, m_cap, use_wmma_16x64(), true)
                             : nullptr;
      const char* rp_suf = (m_cap <= 32) ? (rp64 ? rp64 : "_16x16_opt")
                         : ((m_cap >= 128 && rows >= 128 && (m_tiles128 * n_tiles128) >= 128) ? "_128x128" : "_64x64");
      const char* rp_base = (ti.type == repack::kIq2sTypeId) ? "wmma_gemm_rp_iq2s"
                          : ((ti.type == repack::kIq3xxsTypeId) ? "wmma_gemm_rp_iq3xxs"
                                                                : "wmma_gemm_rp_iq3s");
      std::ostringstream c;
      c << "config.def @wd.rows = " << rows << " : index\n"
        << "config.def @wd.cols = " << cols << " : index\n"
        << "config.def @wd.bpr32 = " << bpr32 << " : index\n"
        << "config.def @wd.bpr256 = " << bpr256 << " : index\n"
        << "config.def @wd.max_m = " << m_cap << " : index\n"
        << "config.def @wd.wg = 256 : index\n";
      push(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), std::string(rp_base) + rp_suf),
           {wb, x_f16, y_f32, meta_buf});
      return;
    }
    uint64_t m_tiles128 = ((uint64_t)m_cap + 127) / 128;
    uint64_t n_tiles128 = (rows + 127) / 128;
    bool use_32x16 = (m_cap == 32 && hrx_hal_runtime_is_gfx12(rt) != 0 && rows >= 16 && (cols % 256) == 0 &&
                      (ti.type == 8 || ti.type == 12 || ti.type == 13 || ti.type == 14 ||
                       ti.type == 18 || ti.type == 21 || ti.type == 22));
    const char* suf16 = (!use_32x16 && m_cap <= 32) ? resolve_wmma_16xn_suffix(ti.type, cols, rows, m_cap) : nullptr;
    const uint64_t min_tiles128 = []() -> uint64_t {
      if (const char* e = std::getenv("STRATA_HRX_PF_128_MIN_TILES")) {
        int v = std::atoi(e);
        if (v >= 8 && v <= 256) return (uint64_t)v;
      }
      return 64ULL;
    }();
    bool use_128 = (!use_32x16 && !suf16 && m_cap >= 128 && rows >= 128 && (m_tiles128 * n_tiles128) >= min_tiles128 &&
                    !(ti.type == 8 && (cols % 256) != 0));
    const char* suf = use_32x16 ? "_32x16_opt" : (suf16 ? suf16 : (use_128 ? "_128x128" : "_64x64"));
    const char* loom_file = use_32x16 ? "wmma_32x16_gfx12.loom" : "prefill_wmma_dense_gfx12.loom";
    std::ostringstream c;
    c << "config.def @wd.rows = " << rows << " : index\n"
      << "config.def @wd.cols = " << cols << " : index\n"
      << "config.def @wd.bpr32 = " << bpr32 << " : index\n"
      << "config.def @wd.bpr256 = " << bpr256 << " : index\n"
      << "config.def @wd.max_m = " << m_cap << " : index\n"
      << "config.def @wd.wg = 256 : index\n";
    if (ti.type == 2) {
      std::string sym = std::string("wmma_gemm_q4_0") + (use_128 ? "_128x128" : "_64x64");
      push(list, get_kernel("prefill_wmma_quant_ext_gfx12.loom", c.str(), sym), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 6) {
      std::string sym = std::string("wmma_gemm_q5_0") + (use_128 ? "_128x128" : "_64x64");
      push(list, get_kernel("prefill_wmma_quant_ext_gfx12.loom", c.str(), sym), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 20) {
      std::string sym = std::string("wmma_gemm_iq4_nl") + (use_128 ? "_128x128" : "_64x64");
      push(list, get_kernel("prefill_wmma_quant_ext_gfx12.loom", c.str(), sym), {wb, b_iq4xs_pair, x_f16, y_f32, meta_buf});
    } else if (ti.type == 11) {
      std::string sym = std::string("wmma_gemm_q3_k") + (use_128 ? "_128x128" : "_64x64");
      push(list, get_kernel("prefill_wmma_quant_ext_gfx12.loom", c.str(), sym), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 10) {
      if (suf16 && std::string(suf16) == "_16x16_opt") {
        const bool q2f = env_flag("STRATA_HRX_Q2_16X16_FAST", true);
        push(list, get_kernel(q2f ? "prefill_wmma_q2_16x16_fast_gfx12.loom" : "prefill_wmma_q2_16x16_gfx12.loom",
                              c.str(), q2f ? "wmma_gemm_q2_k_16x16_fast" : "wmma_gemm_q2_k_16x16_opt"),
             {wb, x_f16, y_f32, meta_buf});
      } else {
        std::string sym = std::string("wmma_gemm_q2_k") + (use_128 ? "_128x128" : "_64x64");
        push(list, get_kernel("prefill_wmma_q2_gfx12.loom", c.str(), sym), {wb, x_f16, y_f32, meta_buf});
      }
    } else if (ti.type == 16) {
      if (!b_iq2xxs_grid) b_iq2xxs_grid = upload_new_vram(kIq2xxsGridU32, sizeof(kIq2xxsGridU32));
      if (suf16 && std::string(suf16) == "_16x16_opt") {
        const bool q2f = env_flag("STRATA_HRX_Q2_16X16_FAST", true);
        push(list, get_kernel(q2f ? "prefill_wmma_q2_16x16_fast_gfx12.loom" : "prefill_wmma_q2_16x16_gfx12.loom",
                              c.str(), q2f ? "wmma_gemm_iq2_xxs_16x16_fast" : "wmma_gemm_iq2_xxs_16x16_opt"),
             {wb, b_iq2xxs_grid, x_f16, y_f32, meta_buf});
      } else {
        std::string sym = std::string("wmma_gemm_iq2_xxs") + (use_128 ? "_128x128" : "_64x64");
        push(list, get_kernel("prefill_wmma_q2_gfx12.loom", c.str(), sym), {wb, b_iq2xxs_grid, x_f16, y_f32, meta_buf});
      }
    } else if (ti.type == 17) {
      if (!b_iq2xs_grid) b_iq2xs_grid = upload_new_vram(kIq2xsGridU32, sizeof(kIq2xsGridU32));
      if (suf16 && std::string(suf16) == "_16x16_opt") {
        push(list, get_kernel("prefill_wmma_q2_16x16_gfx12.loom", c.str(), "wmma_gemm_iq2_xs_16x16_opt"),
             {wb, b_iq2xs_grid, x_f16, y_f32, meta_buf});
      } else {
        std::string sym = std::string("wmma_gemm_iq2_xs") + (use_128 ? "_128x128" : "_64x64");
        push(list, get_kernel("prefill_wmma_q2_gfx12.loom", c.str(), sym), {wb, b_iq2xs_grid, x_f16, y_f32, meta_buf});
      }
    } else if (ti.type == 1) {
      std::string sym = std::string("wmma_gemm_f16") + suf;
      push(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), sym), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 30) {
      std::string sym = std::string("wmma_gemm_bf16") + suf;
      push(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), sym), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 8) {
      if ((cols % 256) != 0 && (cols % 32) == 0 && !use_32x16 && !suf16) {
        const bool q8t_128 = (m_cap >= 128 && rows >= 128 && (m_tiles128 * n_tiles128) >= 64);
        std::string sym = q8t_128 ? "wmma_gemm_q8_0_128x128" : "wmma_gemm_q8_0_64x64";
        push(list, get_kernel("prefill_wmma_q8_tail_gfx12.loom", c.str(), sym), {wb, x_f16, y_f32, meta_buf});
      } else {
        std::string sym = std::string("wmma_gemm_q8_0") + suf;
        push(list, get_kernel(loom_file, c.str(), sym), {wb, x_f16, y_f32, meta_buf});
      }
    } else if (ti.type == 12) {
      if (m_cap <= 16 && suf16 && std::string(suf16) == "_16x16_opt" && env_flag("STRATA_HRX_Q4K_16X16_V2", false)) {
        push(list, get_kernel("prefill_wmma_q4k_16x16_fast_gfx12.loom", c.str(), "wmma_gemm_q4_k_16x16_fast_v2"),
             {wb, x_f16, y_f32, meta_buf});
      } else if (m_cap <= 16 && suf16 && std::string(suf16) == "_16x16_opt" && env_flag("STRATA_HRX_16X16_FAST", true)) {
        push(list, get_kernel("prefill_wmma_16x16_fast_gfx12.loom", c.str(), "wmma_gemm_q4_k_16x16_fast"),
             {wb, x_f16, y_f32, meta_buf});
      } else {
        std::string sym = std::string("wmma_gemm_q4_k") + suf;
        push(list, get_kernel(loom_file, c.str(), sym), {wb, x_f16, y_f32, meta_buf});
      }
    } else if (ti.type == 13) {
      if (m_cap <= 16 && suf16 && std::string(suf16) == "_16x16_opt" && env_flag("STRATA_HRX_Q5K_16X16_FAST", true)) {
        push(list, get_kernel("prefill_wmma_q4k_16x16_fast_gfx12.loom", c.str(), "wmma_gemm_q5_k_16x16_fast"),
             {wb, x_f16, y_f32, meta_buf});
      } else {
        std::string sym = std::string("wmma_gemm_q5_k") + suf;
        push(list, get_kernel(loom_file, c.str(), sym), {wb, x_f16, y_f32, meta_buf});
      }
    } else if (ti.type == 14) {
      std::string sym = std::string("wmma_gemm_q6_k") + suf;
      push(list, get_kernel(loom_file, c.str(), sym), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 18) {
      if (!b_iq3xxs_grid) b_iq3xxs_grid = upload_new_vram(kIq3xxsGridU32, sizeof(kIq3xxsGridU32));
      if (m_cap <= 16 && suf16 && std::string(suf16) == "_16x16_opt" && env_flag("STRATA_HRX_IQ3_LUT", true)) {
        push(list, get_kernel("prefill_wmma_iq3_lut_gfx12.loom", c.str(), "wmma_gemm_iq3_xxs_16x16_lut"),
             {wb, b_iq3xxs_grid, x_f16, y_f32, meta_buf});
      } else {
        std::string sym = std::string("wmma_gemm_iq3_xxs") + suf;
        push(list, get_kernel(loom_file, c.str(), sym), {wb, b_iq3xxs_grid, x_f16, y_f32, meta_buf});
      }
    } else if (ti.type == 21) {
      if (!b_iq3s_grid) b_iq3s_grid = upload_new_vram(kIq3sGridU32, sizeof(kIq3sGridU32));
      if (m_cap <= 16 && suf16 && std::string(suf16) == "_16x16_opt" && env_flag("STRATA_HRX_IQ3_LUT", true)) {
        push(list, get_kernel("prefill_wmma_iq3_lut_gfx12.loom", c.str(), "wmma_gemm_iq3_s_16x16_lut"),
             {wb, b_iq3s_grid, x_f16, y_f32, meta_buf});
      } else if (m_cap <= 16 && suf16 && std::string(suf16) == "_16x16_opt" && env_flag("STRATA_HRX_16X16_FAST_IQ3S", false)) {
        push(list, get_kernel("prefill_wmma_16x16_fast_gfx12.loom", c.str(), "wmma_gemm_iq3_s_16x16_fast"),
             {wb, b_iq3s_grid, x_f16, y_f32, meta_buf});
      } else {
        std::string sym = std::string("wmma_gemm_iq3_s") + suf;
        push(list, get_kernel(loom_file, c.str(), sym), {wb, b_iq3s_grid, x_f16, y_f32, meta_buf});
      }
    } else if (ti.type == 22) {
      if (!b_iq2s_grid) b_iq2s_grid = upload_new_vram(kIq2sGridU32, sizeof(kIq2sGridU32));
      if (m_cap <= 16 && suf16 && std::string(suf16) == "_16x16_opt" && env_flag("STRATA_HRX_IQ3_LUT", true)) {
        push(list, get_kernel("prefill_wmma_iq3_lut_gfx12.loom", c.str(), "wmma_gemm_iq2_s_16x16_lut"),
             {wb, b_iq2s_grid, x_f16, y_f32, meta_buf});
      } else {
        std::string sym = std::string("wmma_gemm_iq2_s") + suf;
        push(list, get_kernel(loom_file, c.str(), sym), {wb, b_iq2s_grid, x_f16, y_f32, meta_buf});
      }
    } else if (ti.type == 23) {
      std::string sym = std::string("wmma_gemm_iq4_xs") + suf;
      push(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), sym), {wb, b_iq4xs_pair, x_f16, y_f32, meta_buf});
    } else {
      std::fprintf(stderr, "FATAL [DT-WMMA] unsupported tensor type %u for %s\n", ti.type, ti.name.c_str());
      std::exit(1);
    }
  }

  void emit_pf_wmma_gemm(std::vector<DispatchItem>& list, const DenseTensorDesc& ti,
                         hrx_hal_buffer_t* wb, hrx_hal_buffer_t* x_f16, hrx_hal_buffer_t* y_f32) {
    emit_pf_wmma_gemm_for_m(list, ti, wb, x_f16, y_f32, pf_meta, pf_max_m);
  }

  bool is_wmma_pf_layer(uint32_t l) const {
    if (!use_pf_wmma) return false;
    bool is_moe = (l < layers.size()) ? layers[l].is_moe : layer_is_moe_meta(l);
    if (cfg.n_embd < 64 || (cfg.n_embd % 64) != 0 ||
        cfg.layer_q_dim((int)l) < 256 || (cfg.layer_q_dim((int)l) % 64) != 0) return false;
    if (!is_moe && (cfg.n_ff < 256 || (cfg.n_ff % 256) != 0)) return false;
    auto wmma_tensor_ok = [](const DenseTensorDesc& td) -> bool {
      if (!is_wmma_dense_type(td.type)) return false;
      // Q5_0 / Q8_0 64x64 step by 64 (and 128x128 is blocked for Q8_0 when cols % 256 != 0).
      if (td.type == 6 || td.type == 8) return (td.dims[0] % 64) == 0;
      return (td.dims[0] % 256) == 0;
    };
    std::string pfx = "blk." + std::to_string(l) + ".";
    auto itk = tmeta.find(pfx + "attn_k.weight");
    auto itv = tmeta.find(pfx + "attn_v.weight");
    bool attn_ok = wmma_tensor_ok(tmeta.at(pfx + "attn_q.weight")) &&
                   (itk == tmeta.end() || wmma_tensor_ok(itk->second)) &&
                   (itv == tmeta.end() || wmma_tensor_ok(itv->second)) &&
                   wmma_tensor_ok(tmeta.at(pfx + "attn_output.weight")) &&
                   (!has_attn_gate || wmma_tensor_ok(tmeta.at(pfx + "attn_gate.weight")));
    if (is_moe) return attn_ok;
    return attn_ok &&
           wmma_tensor_ok(tmeta.at(pfx + "ffn_gate.weight")) &&
           wmma_tensor_ok(tmeta.at(pfx + "ffn_up.weight")) &&
           wmma_tensor_ok(tmeta.at(pfx + "ffn_down.weight"));
  }

  PfScratch make_pf_scratch() const {
    PfScratch s;
    s.x = pf_x; s.xn = pf_xn;
    s.q8_embd = pf_q8_embd; s.q8_qdim = pf_q8_qdim; s.q8_ff = pf_q8_ff;
    s.q = pf_q; s.k = pf_k; s.v = pf_v;
    s.attn_out = pf_attn_out; s.attn_gate = pf_attn_gate;
    s.proj_out = pf_proj_out; s.ff_gate = pf_ff_gate; s.ff_up = pf_ff_up;
    s.x_f16 = pf_x_f16; s.qdim_f16 = pf_qdim_f16; s.ff_f16 = pf_ff_f16;
    s.x_f8 = pf_x_f8; s.qdim_f8 = pf_qdim_f8; s.ff_f8 = pf_ff_f8;
    s.x_scale = pf_x_scale; s.x_sum32 = pf_x_sum32;
    s.w_unpack = pf_w_unpack; s.w_scale = pf_w_scale; s.stream_unpack = pf_stream_unpack;
    s.ple_tok = pf_ple_tok; s.ple_proj = pf_ple_proj; s.ple_in = pf_ple_in;
    s.ple_gate = pf_ple_gate; s.ple_q8 = pf_ple_q8;
    s.moe_ids = pf_moe_ids; s.moe_wts = pf_moe_wts;
    s.moe_gate = pf_moe_gate; s.moe_up = pf_moe_up;
    s.moe_inter = pf_moe_inter; s.moe_q8 = pf_moe_q8;
    s.meta = pf_meta;
    s.max_m = pf_max_m;
    s.force_i8 = pf_use_i8;
    s.force_fp8 = pf_use_fp8;
    s.df_feats_f16 = df_enabled ? df_pf_feats_f16 : nullptr;
    s.df_pack_meta = df_enabled ? &df_pack_meta_pf : nullptr;
    return s;
  }

  void emit_pf_layer_ex(std::vector<DispatchItem>& list, uint32_t l,
                        const PfScratch& s,
                        hrx_hal_buffer_t* wq, hrx_hal_buffer_t* wk, hrx_hal_buffer_t* wv,
                        hrx_hal_buffer_t* wo, hrx_hal_buffer_t* wg, hrx_hal_buffer_t* wu,
                        hrx_hal_buffer_t* wd, hrx_hal_buffer_t* wgate = nullptr) {
    // DFlash-2 target feature extraction hook: capture layer INPUT (before attn_norm)
    if (s.df_feats_f16 && s.df_pack_meta) {
      auto tit = df_layer_to_tap.find((int)l);
      if (tit != df_layer_to_tap.end()) {
        int tap_idx = tit->second;
        push(list, get_kernel("dflash_ops.loom", base_df_cfg(s.max_m), "df_pack_target_feat_f16"),
             {s.x, s.df_feats_f16, (*s.df_pack_meta)[(size_t)tap_idx]});
      }
    }
    std::string pfx = "blk." + std::to_string(l) + ".";
    auto& lw = layers[l];
    uint32_t l_hd = cfg.layer_head_dim((int)l);
    uint32_t l_nkv = cfg.layer_n_head_kv((int)l);
    uint32_t l_qdim = cfg.layer_q_dim((int)l);
    uint32_t l_kvdim = cfg.layer_kv_dim((int)l);
    std::string pc = base_pd_cfg_for_layer(s.max_m, l);
    const auto& tq = tmeta.at(pfx + "attn_q.weight");
    auto itk_l = tmeta.find(pfx + "attn_k.weight");
    auto itv_l = tmeta.find(pfx + "attn_v.weight");
    const DenseTensorDesc* tk = (lw.kv_donor < 0 && itk_l != tmeta.end()) ? &itk_l->second : nullptr;
    const DenseTensorDesc* tv = (lw.kv_donor < 0 && !lw.k_eq_v && itv_l != tmeta.end()) ? &itv_l->second : nullptr;
    const auto& to = tmeta.at(pfx + "attn_output.weight");
    std::string fg_nm, fu_nm, fd_nm;
    layer_ffn_names(l, fg_nm, fu_nm, fd_nm);
    const auto& tg = tmeta.at(fg_nm);
    const auto& tu = tmeta.at(fu_nm);
    const auto& td = tmeta.at(fd_nm);
    bool wmma_layer = (!s.force_dp4a) && is_wmma_pf_layer(l);
    const KvType pf_kvt = layer_kv_type(l);
    const size_t pf_fp8_pad = (pf_kvt == KV_FP8) ? kv_fp8_row_pad_bytes() : 0ULL;
    std::string pc_kv = (pf_fp8_pad > 0)
        ? (pc + "config.def @pd.kv_row_pad = " + std::to_string(pf_fp8_pad) + " : index\n") : pc;
    const char* pf_kv_mod = (pf_kvt == KV_FP8) ? "dense_kv_fp8.loom"
                          : (pf_kvt == KV_Q4ROT) ? "dense_kv_q4rot.loom"
                          : "prefill_dense_ops.loom";
    const char* pf_kv_wr_sym = (pf_kvt == KV_F16) ? "pd_qknorm_rope_kv_write_batch_f16"
                             : (pf_kvt == KV_Q8_0) ? "pd_qknorm_rope_kv_write_batch_q8_0"
                             : (pf_kvt == KV_Q4_0) ? "pd_qknorm_rope_kv_write_batch_q4_0"
                             : (pf_kvt == KV_Q4ROT) ? "q4rot_qknorm_rope_write_batch"
                             : (pf_kvt == KV_FP8) ? "fp8kv_qknorm_rope_write_batch"
                             : "pd_qknorm_rope_kv_write_batch_f32_ring";
    auto* k_qknorm_rope = get_kernel(pf_kv_mod, pc_kv, pf_kv_wr_sym);
    auto emit_pf_vnorm = [&]() {
      if (lw.kv_donor >= 0) return;
      if (lw.k_eq_v || cfg.use_v_norm()) {
        std::ostringstream vc;
        vc << "config.def @ae.n_kv = " << l_nkv << " : index\n"
           << "config.def @ae.head_dim = " << l_hd << " : index\n"
           << "config.def @ae.max_m = " << s.max_m << " : index\n"
           << "config.def @ae.wg = 256 : index\n";
        push(list, get_kernel("dense_arch_ext.loom", vc.str(), "pf_vnorm_batch"),
             {lw.k_eq_v ? s.k : s.v, s.v, b_params_norm, s.meta});
      }
    };
    auto emit_pf_ple_layer = [&]() {
      if (!has_ple || !lw.ple_inp_gate || !lw.ple_proj || !s.ple_in) return;
      const auto& t_ig = tmeta.at(pfx + "inp_gate.weight");
      const auto& t_pr = tmeta.at(pfx + "proj.weight");
      const bool use_ple_wmma = (hrx_hal_runtime_is_gfx12(rt) != 0) &&
                                t_ig.type == 0 && t_pr.type == 0 &&
                                (cfg.n_embd % 64) == 0 && (cfg.ple_dim % 64) == 0 &&
                                env_flag("STRATA_HRX_PLE_WMMA", true);
      if (use_ple_wmma) {
        std::ostringstream wp_in;
        wp_in << "config.def @wp.rows = " << cfg.ple_dim << " : index\n"
              << "config.def @wp.cols = " << cfg.n_embd << " : index\n"
              << "config.def @wp.max_m = " << s.max_m << " : index\n"
              << "config.def @wp.wg = 256 : index\n"
              << "config.def @wp.n_layer = " << cfg.n_layer << " : index\n";
        push(list, get_kernel("prefill_wmma_ple_gfx12.loom", wp_in.str(), "wmma_ple_f32_64x64_gate_act"),
             {lw.ple_inp_gate, s.x, s.ple_in, layer_ple_idx[l], s.ple_gate, s.meta});
        std::ostringstream wp_pr;
        wp_pr << "config.def @wp.rows = " << cfg.n_embd << " : index\n"
              << "config.def @wp.cols = " << cfg.ple_dim << " : index\n"
              << "config.def @wp.max_m = " << s.max_m << " : index\n"
              << "config.def @wp.wg = 256 : index\n"
              << "config.def @wp.n_layer = " << cfg.n_layer << " : index\n";
        push(list, get_kernel("prefill_wmma_ple_gfx12.loom", wp_pr.str(), "wmma_ple_f32_64x64"),
             {lw.ple_proj, s.ple_gate, s.proj_out, s.meta});
      } else {
        std::ostringstream qe;
        qe << "config.def @pfd.cols = " << cfg.n_embd << " : index\n"
           << "config.def @pfd.max_m = " << s.max_m << " : index\n"
           << "config.def @pfd.wg = 256 : index\n";
        push(list, get_kernel("prefill_dense_dp4a.loom", qe.str(), "pf_quantize_f32_to_q8_1_batch"),
             {s.x, s.q8_embd, s.meta});
        emit_pf_gemm_ex(list, t_ig, lw.ple_inp_gate, s.q8_embd, s.ple_gate, s.x, s.meta, s.max_m, false);
        std::ostringstream pc_ple;
        pc_ple << "config.def @ple.n_layer = " << cfg.n_layer << " : index\n"
               << "config.def @ple.dim = " << cfg.ple_dim << " : index\n"
               << "config.def @ple.max_m = " << s.max_m << " : index\n"
               << "config.def @ple.wg = 256 : index\n";
        push(list, get_kernel("gemma4_ple.loom", pc_ple.str(), "pf_ple_gate_act_batch"),
             {s.ple_gate, s.ple_in, layer_ple_idx[l], s.meta});
        std::ostringstream qp;
        qp << "config.def @pfd.cols = " << cfg.ple_dim << " : index\n"
           << "config.def @pfd.max_m = " << s.max_m << " : index\n"
           << "config.def @pfd.wg = 256 : index\n";
        push(list, get_kernel("prefill_dense_dp4a.loom", qp.str(), "pf_quantize_f32_to_q8_1_batch"),
             {s.ple_gate, s.ple_q8, s.meta});
        emit_pf_gemm_ex(list, t_pr, lw.ple_proj, s.ple_q8, s.proj_out, s.ple_gate, s.meta, s.max_m, false);
      }
      if (lw.ple_post_norm) {
        push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_residual_rmsnorm_add_batch"),
             {s.x, s.proj_out, lw.ple_post_norm, b_params_post_norm, s.meta});
      } else {
        push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_residual_add_batch"),
             {s.x, s.proj_out, s.meta});
      }
    };
    auto emit_pf_layer_scale = [&]() {
      emit_pf_ple_layer();
      if (lw.layer_output_scale) {
        std::ostringstream sc;
        sc << "config.def @ae.dim = " << cfg.n_embd << " : index\n"
           << "config.def @ae.max_m = " << s.max_m << " : index\n"
           << "config.def @ae.wg = 256 : index\n";
        push(list, get_kernel("dense_arch_ext.loom", sc.str(), "pf_scale_inplace_batch"),
             {s.x, lw.layer_output_scale, s.meta});
      }
    };
    auto emit_qknorm_rope = [&](hrx_hal_buffer_t* qn, hrx_hal_buffer_t* kn, hrx_hal_buffer_t* cs_buf) {
      hrx_hal_buffer_t* kc_wr = (lw.kv_donor >= 0) ? b_kv_discard : lw.kcache;
      hrx_hal_buffer_t* vc_wr = (lw.kv_donor >= 0) ? b_kv_discard : lw.vcache;
      if (s.tree_info) {
        const char* tr_wr_mod = (layer_kv_type(l) == KV_FP8) ? "dflash_tree_fp8_gfx12.loom" : "dflash_tree_gfx12.loom";
        const char* tr_wr_sym = (layer_kv_type(l) == KV_FP8) ? "dt_tree_qknorm_rope_kv_write_fp8"
                              : (layer_kv_type(l) == KV_F16) ? "dt_tree_qknorm_rope_kv_write_f16"
                              : (layer_kv_type(l) == KV_Q8_0) ? "dt_tree_qknorm_rope_kv_write_q8_0"
                              : "dt_tree_qknorm_rope_kv_write_f32_ring";
        push(list, get_kernel(tr_wr_mod, base_tree_cfg(s.max_m, 1, 0, l_nkv, l_hd), tr_wr_sym),
             {s.q, s.k, s.v, qn, kn, cs_buf, kc_wr, vc_wr, layer_qk_flags5[l], s.meta, s.tree_info});
      } else {
        push(list, k_qknorm_rope, {s.q, s.k, s.v, qn, kn, cs_buf, kc_wr, vc_wr, layer_qk_flags5[l], s.meta});
      }
    };
    auto* k_res_add = get_kernel("prefill_dense_ops.loom", pc, "pd_residual_add_batch");
    hrx_hal_kernel_t* k_res_add_scaled = nullptr;
    if (cfg.residual_scale != 1.0f) {
      std::ostringstream ac;
      ac << "config.def @ae.dim = " << cfg.n_embd << " : index\n"
         << "config.def @ae.max_m = " << s.max_m << " : index\n"
         << "config.def @ae.wg = 256 : index\n";
      k_res_add_scaled = get_kernel("dense_arch_ext.loom", ac.str(), "pf_residual_scaled_add_batch");
    }
    auto emit_pf_res_add = [&]() {
      if (k_res_add_scaled) push(list, k_res_add_scaled, {s.x, s.proj_out, b_params_res_scale, s.meta});
      else push(list, k_res_add, {s.x, s.proj_out, s.meta});
    };
    auto* k_res_rn = get_kernel("prefill_dense_ops.loom", pc, "pd_residual_rmsnorm_add_batch");

    if (l == 0 && has_ple && s.ple_tok && s.ple_proj && s.ple_in) {
      const auto& t_mp = tmeta.at("per_layer_model_proj.weight");
      const bool use_mp_wmma = (hrx_hal_runtime_is_gfx12(rt) != 0) && s.x_f16 &&
                               (t_mp.type == 30 || t_mp.type == 1) &&
                               (t_mp.dims[0] % 64) == 0 && (t_mp.dims[1] % 64) == 0 &&
                               env_flag("STRATA_HRX_PLE_WMMA", true);
      if (use_mp_wmma) {
        std::ostringstream wc;
        wc << "config.def @wd.cols = " << cfg.n_embd << " : index\n"
           << "config.def @wd.max_m = " << s.max_m << " : index\n"
           << "config.def @wd.wg = 256 : index\n";
        push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), "wmma_f32_to_f16_batch"),
             {s.x, s.x_f16, s.meta});
        emit_pf_wmma_gemm_for_m(list, t_mp, b_ple_model_proj, s.x_f16, s.ple_proj, s.meta, s.max_m);
      } else {
        std::ostringstream qe;
        qe << "config.def @pfd.cols = " << cfg.n_embd << " : index\n"
           << "config.def @pfd.max_m = " << s.max_m << " : index\n"
           << "config.def @pfd.wg = 256 : index\n";
        push(list, get_kernel("prefill_dense_dp4a.loom", qe.str(), "pf_quantize_f32_to_q8_1_batch"),
             {s.x, s.q8_embd, s.meta});
        emit_pf_gemm_ex(list, t_mp, b_ple_model_proj, s.q8_embd, s.ple_proj, s.x, s.meta, s.max_m, false);
      }
      std::ostringstream pc_ple;
      pc_ple << "config.def @ple.n_layer = " << cfg.n_layer << " : index\n"
             << "config.def @ple.dim = " << cfg.ple_dim << " : index\n"
             << "config.def @ple.max_m = " << s.max_m << " : index\n"
             << "config.def @ple.wg = 256 : index\n";
      push(list, get_kernel("gemma4_ple.loom", pc_ple.str(),
                            pf_ple_q5k_mode ? "pf_ple_prep_batch_q5k" : "pf_ple_prep_batch"),
           {s.ple_proj, s.ple_tok, b_ple_proj_norm, s.ple_in, b_params_ple, s.meta});
    }

    if (wmma_layer) {
      auto* k_norm_f16 = get_kernel("prefill_dense_ops.loom", pc, "pd_rmsnorm_f16_batch");
      auto* k_post_res_pre_f16 = get_kernel("prefill_dense_ops.loom", pc, "pd_fused_postnorm_res_prenorm_f16");
      const bool act_vec4 = (hrx_hal_runtime_is_gfx12(rt) != 0) && ((cfg.n_ff % 4) == 0);
      auto* k_act_f16 = act_vec4
          ? get_kernel("prefill_act_fast_gfx12.loom", pc, cfg.is_geglu() ? "pd_geglu_f16_batch_vec4" : "pd_swiglu_f16_batch_vec4")
          : get_kernel("prefill_dense_ops.loom", pc, cfg.is_geglu() ? "pd_geglu_f16_batch" : "pd_swiglu_f16_batch");
      if (s.force_i8) {
        auto i8_ok = [&](const DenseTensorDesc& td_) {
          return is_wmma_i8_ok(td_.type, td_.dims[0], td_.dims[1], s.max_m);
        };
        auto layer_attn_needs = [&](uint32_t li, bool& nq8, bool& nf16) {
          std::string lp = "blk." + std::to_string(li) + ".";
          auto ik = tmeta.find(lp + "attn_k.weight");
          auto iv = tmeta.find(lp + "attn_v.weight");
          bool hk = (layers[li].kv_donor < 0 && ik != tmeta.end());
          bool hv = (layers[li].kv_donor < 0 && !layers[li].k_eq_v && iv != tmeta.end());
          bool rq = i8_ok(tmeta.at(lp + "attn_q.weight"));
          bool rk = hk && i8_ok(ik->second);
          bool rv = hv && i8_ok(iv->second);
          bool rg = has_attn_gate && i8_ok(tmeta.at(lp + "attn_gate.weight"));
          nq8 = rq || rk || rv || rg;
          nf16 = !rq || (hk && !rk) || (hv && !rv) || (has_attn_gate && !rg);
        };
        auto layer_ffn_needs = [&](uint32_t li, bool& nq8, bool& nf16) {
          std::string lfg, lfu, lfd;
          layer_ffn_names(li, lfg, lfu, lfd);
          bool rg = i8_ok(tmeta.at(lfg));
          bool ru = i8_ok(tmeta.at(lfu));
          nq8 = rg || ru;
          nf16 = !rg || !ru;
        };
        auto* k_norm_q8 = get_kernel("prefill_dense_ops.loom", pc, "pd_rmsnorm_q8_1_batch");
        auto* k_post_res_pre_q8 = get_kernel("prefill_dense_ops.loom", pc, "pd_fused_postnorm_res_prenorm_q8_1_batch");
        auto* k_act_q8 = get_kernel("prefill_dense_ops.loom", pc, cfg.is_geglu() ? "pd_geglu_q8_1_batch" : "pd_swiglu_q8_1_batch");
        bool cur_aq8 = false, cur_af16 = false;
        layer_attn_needs(l, cur_aq8, cur_af16);
        auto emit_i8_pre_q8 = [&](hrx_hal_buffer_t* nw) {
          if (nw) {
            push(list, k_norm_q8, {s.x, nw, s.xn, s.q8_embd, b_params_norm, s.meta});
          } else {
            std::ostringstream qc;
            qc << "config.def @pfd.cols = " << cfg.n_embd << " : index\n"
               << "config.def @pfd.max_m = " << s.max_m << " : index\n"
               << "config.def @pfd.wg = 256 : index\n";
            push(list, get_kernel("prefill_dense_dp4a.loom", qc.str(), "pf_quantize_f32_to_q8_1_batch"),
                 {s.x, s.q8_embd, s.meta});
          }
        };
        auto emit_i8_pre_f16 = [&](hrx_hal_buffer_t* nw) {
          if (nw) {
            push(list, k_norm_f16, {s.x, nw, s.x_f16, b_params_norm, s.meta});
          } else {
            std::ostringstream wc;
            wc << "config.def @wd.cols = " << cfg.n_embd << " : index\n"
               << "config.def @wd.max_m = " << s.max_m << " : index\n"
               << "config.def @wd.wg = 256 : index\n";
            push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), "wmma_f32_to_f16_batch"),
                 {s.x, s.x_f16, s.meta});
          }
        };
        bool prev_fused = (l > 0 && is_wmma_pf_layer(l - 1) && layers[l - 1].post_ffn_norm != nullptr &&
                           layers[l - 1].layer_output_scale == nullptr && layers[l - 1].ple_inp_gate == nullptr && lw.attn_norm != nullptr);
        if (!prev_fused) {
          if (cur_aq8) emit_i8_pre_q8(lw.attn_norm);
          if (cur_af16) emit_i8_pre_f16(lw.attn_norm);
        }
        auto emit_proj_i8_or_f16 = [&](const DenseTensorDesc& ti, hrx_hal_buffer_t* wb, hrx_hal_buffer_t* y) {
          if (i8_ok(ti)) emit_pf_wmma_i8_gemm(list, ti, wb, s.q8_embd, y, s.meta, s.max_m);
          else emit_pf_wmma_gemm_for_m(list, ti, wb, s.x_f16, y, s.meta, s.max_m);
        };
        emit_proj_i8_or_f16(tq, wq, s.q);
        if (lw.bq) push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, l_qdim), "pd_add_bias_batch"), {s.q, lw.bq, s.meta});
        if (tk) {
          emit_proj_i8_or_f16(*tk, wk, s.k);
          if (lw.bk) push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, l_kvdim), "pd_add_bias_batch"), {s.k, lw.bk, s.meta});
        }
        if (tv) {
          emit_proj_i8_or_f16(*tv, wv, s.v);
          if (lw.bv) push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, l_kvdim), "pd_add_bias_batch"), {s.v, lw.bv, s.meta});
        }
        emit_pf_vnorm();
        if (wgate) emit_proj_i8_or_f16(tmeta.at(pfx + "attn_gate.weight"), wgate, s.attn_gate);

        if (lw.qk_norm_whole) {
          std::ostringstream aq, ak;
          aq << "config.def @ae.dim = " << l_qdim << " : index\nconfig.def @ae.max_m = " << s.max_m << " : index\nconfig.def @ae.wg = 256 : index\n";
          ak << "config.def @ae.dim = " << l_kvdim << " : index\nconfig.def @ae.max_m = " << s.max_m << " : index\nconfig.def @ae.wg = 256 : index\n";
          push(list, get_kernel("dense_arch_ext.loom", aq.str(), "pf_rmsnorm_inplace_batch"), {s.q, lw.q_norm, b_params_norm, s.meta});
          push(list, get_kernel("dense_arch_ext.loom", ak.str(), "pf_rmsnorm_inplace_batch"), {s.k, lw.k_norm, b_params_norm, s.meta});
        }
        bool has_qk = (lw.q_norm != nullptr && (lw.k_norm != nullptr || lw.kv_donor >= 0) && !lw.qk_norm_whole);
        hrx_hal_buffer_t* qn_fb = lw.attn_norm ? lw.attn_norm : b_output_norm;
        hrx_hal_buffer_t* qn = has_qk ? lw.q_norm : qn_fb;
        hrx_hal_buffer_t* kn = has_qk ? (lw.k_norm ? lw.k_norm : lw.q_norm) : qn_fb;
        hrx_hal_buffer_t* cs_buf = cfg.layer_is_global((int)l) ? b_cos_sin_global : b_cos_sin_swa;
        emit_qknorm_rope(qn, kn, cs_buf);
        hrx_hal_buffer_t* pa = layer_attn_params4[l];
        if (i8_ok(to)) {
          if (lw.attn_sinks) {
            emit_gqa_sinks_prefill(list, l, s.q, lw.kcache, lw.vcache, s.attn_out, lw.attn_sinks, pa, s.meta, s.max_m);
            if (wgate) {
              push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_apply_attn_gate_q8_1_batch"),
                   {s.attn_out, s.attn_gate, s.q8_qdim, s.meta});
            } else {
              std::ostringstream qc;
              qc << "config.def @pfd.cols = " << l_qdim << " : index\n"
                 << "config.def @pfd.max_m = " << s.max_m << " : index\n"
                 << "config.def @pfd.wg = 256 : index\n";
              push(list, get_kernel("prefill_dense_dp4a.loom", qc.str(), "pf_quantize_f32_to_q8_1_batch"),
                   {s.attn_out, s.q8_qdim, s.meta});
            }
          } else if (hrx_hal_runtime_is_gfx12(rt) != 0 &&
                     pf_fp8_pad == 0 &&
                     ((((l_hd == 512 && env_flag("STRATA_HRX_FA2_HD512", true)) ||
                        (l_hd == 256 && env_flag("STRATA_HRX_FA2_HD256_Q4ROT", true)) ||
                        (l_hd == 128 && env_flag("STRATA_HRX_FA2_HD128_Q4ROT", true))) && layer_kv_type(l) == KV_Q4ROT) ||
                      ((l_hd == 64 || l_hd == 128 || l_hd == 256 || (l_hd == 512 && (layer_kv_type(l) == KV_F16 || layer_kv_type(l) == KV_Q8_0 || (layer_kv_type(l) == KV_FP8 && pf_fp8_pad == 0)) && env_flag("STRATA_HRX_FA2_HD512", true))) &&
                       layer_kv_type(l) != KV_Q4_0 && layer_kv_type(l) != KV_Q4ROT))) {
            emit_wmma_fa2_attn(list, s, l, pa);
            if (wgate) {
              push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_apply_attn_gate_f16_to_q8_1_batch"),
                   {s.qdim_f16, s.attn_gate, s.q8_qdim, s.meta});
            } else {
              push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_f16_to_q8_1_batch"),
                   {s.qdim_f16, s.q8_qdim, s.meta});
            }
          } else {
            const char* gqa_f32_sym = (layer_kv_type(l) == KV_F16) ? "pd_gqa_prefill_causal_f32_f16kv"
                                  : (layer_kv_type(l) == KV_Q8_0) ? "pd_gqa_prefill_causal_f32_q8kv"
                                  : (layer_kv_type(l) == KV_Q4_0) ? "pd_gqa_prefill_causal_f32_q4kv"
                                  : (layer_kv_type(l) == KV_Q4ROT) ? "q4rot_gqa_prefill_causal_f32"
                                  : (layer_kv_type(l) == KV_FP8) ? "fp8kv_gqa_prefill_causal_f32"
                                  : "pd_gqa_prefill_causal_f32_f32kv_ring";
            push(list, get_kernel(pf_kv_mod, pc_kv, gqa_f32_sym),
                 {s.q, lw.kcache, lw.vcache, s.attn_out, pa, s.meta});
            if (wgate) {
              push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_apply_attn_gate_q8_1_batch"),
                   {s.attn_out, s.attn_gate, s.q8_qdim, s.meta});
            } else {
              std::ostringstream qc;
              qc << "config.def @pfd.cols = " << l_qdim << " : index\n"
                 << "config.def @pfd.max_m = " << s.max_m << " : index\n"
                 << "config.def @pfd.wg = 256 : index\n";
              push(list, get_kernel("prefill_dense_dp4a.loom", qc.str(), "pf_quantize_f32_to_q8_1_batch"),
                   {s.attn_out, s.q8_qdim, s.meta});
            }
          }
          emit_pf_wmma_i8_gemm(list, to, wo, s.q8_qdim, s.proj_out, s.meta, s.max_m);
        } else {
          if (lw.attn_sinks) {
            emit_gqa_sinks_prefill(list, l, s.q, lw.kcache, lw.vcache, s.attn_out, lw.attn_sinks, pa, s.meta, s.max_m);
            std::ostringstream wc;
            wc << "config.def @wd.cols = " << l_qdim << " : index\n"
               << "config.def @wd.max_m = " << s.max_m << " : index\n"
               << "config.def @wd.wg = 256 : index\n";
            push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), "wmma_f32_to_f16_batch"),
                 {s.attn_out, s.qdim_f16, s.meta});
          } else if (pf_fp8_pad == 0 && hrx_hal_runtime_is_gfx12(rt) != 0 &&
                     ((((l_hd == 512 && env_flag("STRATA_HRX_FA2_HD512", true)) ||
                        (l_hd == 256 && env_flag("STRATA_HRX_FA2_HD256_Q4ROT", true)) ||
                        (l_hd == 128 && env_flag("STRATA_HRX_FA2_HD128_Q4ROT", true))) && layer_kv_type(l) == KV_Q4ROT) ||
                      ((l_hd == 64 || l_hd == 128 || l_hd == 256 || (l_hd == 512 && (layer_kv_type(l) == KV_F16 || layer_kv_type(l) == KV_Q8_0 || (layer_kv_type(l) == KV_FP8 && pf_fp8_pad == 0)) && env_flag("STRATA_HRX_FA2_HD512", true))) &&
                       layer_kv_type(l) != KV_Q4_0 && layer_kv_type(l) != KV_Q4ROT))) {
            emit_wmma_fa2_attn(list, s, l, pa);
          } else {
            const char* gqa_f16_sym = (layer_kv_type(l) == KV_F16) ? "pd_gqa_prefill_causal_f16_f16kv"
                                    : (layer_kv_type(l) == KV_Q8_0) ? "pd_gqa_prefill_causal_f16_q8kv"
                                    : (layer_kv_type(l) == KV_Q4_0) ? "pd_gqa_prefill_causal_f16_q4kv"
                                    : (layer_kv_type(l) == KV_Q4ROT) ? "q4rot_gqa_prefill_causal_f16"
                                    : (layer_kv_type(l) == KV_FP8) ? "fp8kv_gqa_prefill_causal_f16"
                                    : "pd_gqa_prefill_causal_f16_f32kv_ring";
            push(list, get_kernel(pf_kv_mod, pc_kv, gqa_f16_sym),
                 {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta});
          }
          if (wgate) {
            push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_apply_attn_gate_f16_batch"),
                 {s.qdim_f16, s.attn_gate, s.meta});
          }
          emit_pf_wmma_gemm_for_m(list, to, wo, s.qdim_f16, s.proj_out, s.meta, s.max_m);
        }
        if (lw.bo) push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, cfg.n_embd), "pd_add_bias_batch"), {s.proj_out, lw.bo, s.meta});

        if (lw.is_moe) {
          if (lw.post_attn_norm) {
            push(list, k_res_rn, {s.x, s.proj_out, lw.post_attn_norm, b_params_post_norm, s.meta});
          } else {
            emit_pf_res_add();
          }
          emit_i8_pre_q8(lw.ffn_norm);
          emit_moe_ffn(list, l, wg, wu, wd, lw.ffn_norm ? s.xn : s.x, s.q8_embd,
                       s.moe_ids, s.moe_wts, s.moe_gate, s.moe_up, s.moe_inter, s.moe_q8,
                       s.proj_out, s.meta, s.max_m);
        } else {
          bool cur_fq8 = false, cur_ff16 = false;
          layer_ffn_needs(l, cur_fq8, cur_ff16);
          if (lw.post_attn_norm && lw.ffn_norm) {
            if (cur_fq8) {
              push(list, k_post_res_pre_q8, {s.x, s.proj_out, lw.post_attn_norm, lw.ffn_norm, s.q8_embd, b_params_post_pre_norm, s.meta});
              if (cur_ff16) push(list, k_norm_f16, {s.x, lw.ffn_norm, s.x_f16, b_params_norm, s.meta});
            } else {
              push(list, k_post_res_pre_f16, {s.x, s.proj_out, lw.post_attn_norm, lw.ffn_norm, s.x_f16, b_params_post_pre_norm, s.meta});
            }
          } else {
            if (lw.post_attn_norm) {
              push(list, k_res_rn, {s.x, s.proj_out, lw.post_attn_norm, b_params_post_norm, s.meta});
            } else {
              emit_pf_res_add();
            }
            if (cur_fq8) emit_i8_pre_q8(lw.ffn_norm);
            if (cur_ff16) emit_i8_pre_f16(lw.ffn_norm);
          }
          emit_proj_i8_or_f16(tg, wg, s.ff_gate);
          emit_proj_i8_or_f16(tu, wu, s.ff_up);
          if (i8_ok(td)) {
            push(list, k_act_q8, {s.ff_gate, s.ff_up, s.q8_ff, s.meta});
            emit_pf_wmma_i8_gemm(list, td, wd, s.q8_ff, s.proj_out, s.meta, s.max_m);
          } else {
            push(list, k_act_f16, {s.ff_gate, s.ff_up, s.ff_f16, s.meta});
            emit_pf_wmma_gemm_for_m(list, td, wd, s.ff_f16, s.proj_out, s.meta, s.max_m);
          }
        }
        bool next_fuse = (l + 1 < cfg.n_layer && is_wmma_pf_layer(l + 1) && lw.post_ffn_norm != nullptr &&
                          lw.layer_output_scale == nullptr && lw.ple_inp_gate == nullptr && layers[l + 1].attn_norm != nullptr);
        if (next_fuse) {
          bool nxt_aq8 = false, nxt_af16 = false;
          layer_attn_needs(l + 1, nxt_aq8, nxt_af16);
          if (nxt_aq8) {
            push(list, k_post_res_pre_q8, {s.x, s.proj_out, lw.post_ffn_norm, layers[l + 1].attn_norm, s.q8_embd, b_params_post_pre_norm, s.meta});
            if (nxt_af16) push(list, k_norm_f16, {s.x, layers[l + 1].attn_norm, s.x_f16, b_params_norm, s.meta});
          } else {
            push(list, k_post_res_pre_f16, {s.x, s.proj_out, lw.post_ffn_norm, layers[l + 1].attn_norm, s.x_f16, b_params_post_pre_norm, s.meta});
          }
        } else if (lw.post_ffn_norm) {
          push(list, k_res_rn, {s.x, s.proj_out, lw.post_ffn_norm, b_params_post_norm, s.meta});
        } else {
          emit_pf_res_add();
        }
        emit_pf_layer_scale();
        return;
      }
      auto emit_f16_pre = [&](hrx_hal_buffer_t* nw) {
        if (nw) {
          push(list, k_norm_f16, {s.x, nw, s.x_f16, b_params_norm, s.meta});
        } else {
          std::ostringstream wc;
          wc << "config.def @wd.cols = " << cfg.n_embd << " : index\n"
             << "config.def @wd.max_m = " << s.max_m << " : index\n"
             << "config.def @wd.wg = 256 : index\n";
          push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), "wmma_f32_to_f16_batch"),
               {s.x, s.x_f16, s.meta});
        }
      };
      bool prev_fused_prenorm = (l > 0 && is_wmma_pf_layer(l - 1) && layers[l - 1].post_ffn_norm != nullptr &&
                                 layers[l - 1].layer_output_scale == nullptr && layers[l - 1].ple_inp_gate == nullptr && lw.attn_norm != nullptr);
      bool next_fuse_prenorm = (l + 1 < cfg.n_layer && is_wmma_pf_layer(l + 1) && lw.post_ffn_norm != nullptr &&
                                lw.layer_output_scale == nullptr && lw.ple_inp_gate == nullptr && layers[l + 1].attn_norm != nullptr);
      bool fp8_layer = (s.force_fp8 && s.max_m >= 128 && s.x_f8 && s.qdim_f8 && s.ff_f8 && s.x_scale && s.x_sum32);
      auto fp8_ok = [&](const DenseTensorDesc& d, bool is_rp) {
        return fp8_layer && !is_rp && is_wmma_fp8_ok(d.type, d.dims[0], d.dims[1], s.max_m);
      };
      bool su_layer = (s.stream_unpack > 0 && s.max_m >= 128 && s.w_unpack && s.w_scale && s.x_f8 && s.qdim_f8 && s.ff_f8 && s.x_scale);
      auto su_ok = [&](const DenseTensorDesc& d, bool is_rp) {
        return su_layer && !is_rp && is_stream_unpack_ok(d.type, d.dims[0], d.dims[1], s.max_m);
      };
      if (!prev_fused_prenorm) {
        emit_f16_pre(lw.attn_norm);
      }
      bool rp_q = (wq == lw.wq) && ((lw.rp_mask & (1u << 0)) != 0);
      bool rp_k = (wk == lw.wk) && ((lw.rp_mask & (1u << 1)) != 0);
      bool rp_v = (wv == lw.wv) && ((lw.rp_mask & (1u << 2)) != 0);
      bool rp_gt = wgate && (wgate == lw.wgate) && ((lw.rp_mask & (1u << 4)) != 0);
      bool qkv_any_su = su_ok(tq, rp_q) || (tk && su_ok(*tk, rp_k)) || (tv && su_ok(*tv, rp_v)) ||
                        (wgate && su_ok(tmeta.at(pfx + "attn_gate.weight"), rp_gt));
      bool qkv_any_fp8 = !qkv_any_su && (fp8_ok(tq, rp_q) || (tk && fp8_ok(*tk, rp_k)) || (tv && fp8_ok(*tv, rp_v)) ||
                         (wgate && fp8_ok(tmeta.at(pfx + "attn_gate.weight"), rp_gt)));
      if (qkv_any_su) emit_su_f16_to_f8(list, cfg.n_embd, s.max_m, s.x_f16, s.x_f8, s.x_scale, s.meta);
      else if (qkv_any_fp8) emit_wf_f16_to_f8(list, cfg.n_embd, s.max_m, s.x_f16, s.x_f8, s.x_scale, s.x_sum32, s.meta);
      if (su_ok(tq, rp_q)) emit_su_wmma_gemm(list, tq, wq, s.w_unpack, s.w_scale, s.x_f8, s.x_scale, s.q, s.meta, s.max_m, s.stream_unpack, false);
      else if (fp8_ok(tq, rp_q)) emit_pf_wmma_fp8_gemm(list, tq, wq, s.x_f8, s.x_scale, s.x_sum32, s.q, s.meta, s.max_m);
      else emit_pf_wmma_gemm_for_m(list, tq, wq, s.x_f16, s.q, s.meta, s.max_m, rp_q, s.allow_w1, s.splitk_buf, s.w1_meta_fn);
      if (lw.bq) push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, l_qdim), "pd_add_bias_batch"), {s.q, lw.bq, s.meta});
      if (tk) {
        if (su_ok(*tk, rp_k)) emit_su_wmma_gemm(list, *tk, wk, s.w_unpack, s.w_scale, s.x_f8, s.x_scale, s.k, s.meta, s.max_m, s.stream_unpack, false);
        else if (fp8_ok(*tk, rp_k)) emit_pf_wmma_fp8_gemm(list, *tk, wk, s.x_f8, s.x_scale, s.x_sum32, s.k, s.meta, s.max_m);
        else emit_pf_wmma_gemm_for_m(list, *tk, wk, s.x_f16, s.k, s.meta, s.max_m, rp_k, s.allow_w1, s.splitk_buf, s.w1_meta_fn);
        if (lw.bk) push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, l_kvdim), "pd_add_bias_batch"), {s.k, lw.bk, s.meta});
      }
      if (tv) {
        if (su_ok(*tv, rp_v)) emit_su_wmma_gemm(list, *tv, wv, s.w_unpack, s.w_scale, s.x_f8, s.x_scale, s.v, s.meta, s.max_m, s.stream_unpack, false);
        else if (fp8_ok(*tv, rp_v)) emit_pf_wmma_fp8_gemm(list, *tv, wv, s.x_f8, s.x_scale, s.x_sum32, s.v, s.meta, s.max_m);
        else emit_pf_wmma_gemm_for_m(list, *tv, wv, s.x_f16, s.v, s.meta, s.max_m, rp_v, s.allow_w1, s.splitk_buf, s.w1_meta_fn);
        if (lw.bv) push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, l_kvdim), "pd_add_bias_batch"), {s.v, lw.bv, s.meta});
      }
      emit_pf_vnorm();
      if (wgate) {
        const auto& tgate = tmeta.at(pfx + "attn_gate.weight");
        if (su_ok(tgate, rp_gt)) emit_su_wmma_gemm(list, tgate, wgate, s.w_unpack, s.w_scale, s.x_f8, s.x_scale, s.attn_gate, s.meta, s.max_m, s.stream_unpack, false);
        else if (fp8_ok(tgate, rp_gt)) emit_pf_wmma_fp8_gemm(list, tgate, wgate, s.x_f8, s.x_scale, s.x_sum32, s.attn_gate, s.meta, s.max_m);
        else emit_pf_wmma_gemm_for_m(list, tgate, wgate, s.x_f16, s.attn_gate, s.meta, s.max_m, rp_gt, s.allow_w1, s.splitk_buf, s.w1_meta_fn);
      }
      if (lw.qk_norm_whole) {
        std::ostringstream aq, ak;
        aq << "config.def @ae.dim = " << l_qdim << " : index\nconfig.def @ae.max_m = " << s.max_m << " : index\nconfig.def @ae.wg = 256 : index\n";
        ak << "config.def @ae.dim = " << l_kvdim << " : index\nconfig.def @ae.max_m = " << s.max_m << " : index\nconfig.def @ae.wg = 256 : index\n";
        push(list, get_kernel("dense_arch_ext.loom", aq.str(), "pf_rmsnorm_inplace_batch"), {s.q, lw.q_norm, b_params_norm, s.meta});
        push(list, get_kernel("dense_arch_ext.loom", ak.str(), "pf_rmsnorm_inplace_batch"), {s.k, lw.k_norm, b_params_norm, s.meta});
      }
      bool has_qk = (lw.q_norm != nullptr && (lw.k_norm != nullptr || lw.kv_donor >= 0) && !lw.qk_norm_whole);
      hrx_hal_buffer_t* qn_fb = lw.attn_norm ? lw.attn_norm : b_output_norm;
      hrx_hal_buffer_t* qn = has_qk ? lw.q_norm : qn_fb;
      hrx_hal_buffer_t* kn = has_qk ? (lw.k_norm ? lw.k_norm : lw.q_norm) : qn_fb;
      hrx_hal_buffer_t* cs_buf = cfg.layer_is_global((int)l) ? b_cos_sin_global : b_cos_sin_swa;
      emit_qknorm_rope(qn, kn, cs_buf);
      hrx_hal_buffer_t* pa = layer_attn_params4[l];
      if (lw.attn_sinks) {
        emit_gqa_sinks_prefill(list, l, s.q, lw.kcache, lw.vcache, s.attn_out, lw.attn_sinks, pa, s.meta, s.max_m);
        std::ostringstream wc;
        wc << "config.def @wd.cols = " << l_qdim << " : index\n"
           << "config.def @wd.max_m = " << s.max_m << " : index\n"
           << "config.def @wd.wg = 256 : index\n";
        push(list, get_kernel("prefill_wmma_dense_gfx12.loom", wc.str(), "wmma_f32_to_f16_batch"),
             {s.attn_out, s.qdim_f16, s.meta});
      } else if (pf_fp8_pad == 0 && hrx_hal_runtime_is_gfx12(rt) != 0 &&
                 ((((l_hd == 512 && env_flag("STRATA_HRX_FA2_HD512", true)) ||
                    (l_hd == 256 && env_flag("STRATA_HRX_FA2_HD256_Q4ROT", true)) ||
                    (l_hd == 128 && env_flag("STRATA_HRX_FA2_HD128_Q4ROT", true))) && layer_kv_type(l) == KV_Q4ROT) ||
                  ((l_hd == 64 || l_hd == 128 || l_hd == 256 || (l_hd == 512 && (layer_kv_type(l) == KV_F16 || layer_kv_type(l) == KV_Q8_0 || (layer_kv_type(l) == KV_FP8 && pf_fp8_pad == 0)) && env_flag("STRATA_HRX_FA2_HD512", true))) &&
                   layer_kv_type(l) != KV_Q4_0 && layer_kv_type(l) != KV_Q4ROT))) {
        emit_wmma_fa2_attn(list, s, l, pa);
      } else {
        const char* gqa_f16_sym = (layer_kv_type(l) == KV_F16) ? "pd_gqa_prefill_causal_f16_f16kv"
                                : (layer_kv_type(l) == KV_Q8_0) ? "pd_gqa_prefill_causal_f16_q8kv"
                                : (layer_kv_type(l) == KV_Q4_0) ? "pd_gqa_prefill_causal_f16_q4kv"
                                : (layer_kv_type(l) == KV_Q4ROT) ? "q4rot_gqa_prefill_causal_f16"
                                : (layer_kv_type(l) == KV_FP8) ? "fp8kv_gqa_prefill_causal_f16"
                                : "pd_gqa_prefill_causal_f16_f32kv_ring";
        push(list, get_kernel(pf_kv_mod, pc_kv, gqa_f16_sym),
             {s.q, lw.kcache, lw.vcache, s.qdim_f16, pa, s.meta});
      }
      if (wgate) {
        push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_apply_attn_gate_f16_batch"),
             {s.qdim_f16, s.attn_gate, s.meta});
      }
      bool rp_o = (wo == lw.wo) && ((lw.rp_mask & (1u << 3)) != 0);
      if (su_ok(to, rp_o)) {
        emit_su_f16_to_f8(list, l_qdim, s.max_m, s.qdim_f16, s.qdim_f8, s.x_scale, s.meta);
        emit_su_wmma_gemm(list, to, wo, s.w_unpack, s.w_scale, s.qdim_f8, s.x_scale, s.proj_out, s.meta, s.max_m, s.stream_unpack, false);
      } else if (fp8_ok(to, rp_o)) {
        emit_wf_f16_to_f8(list, l_qdim, s.max_m, s.qdim_f16, s.qdim_f8, s.x_scale, s.x_sum32, s.meta);
        emit_pf_wmma_fp8_gemm(list, to, wo, s.qdim_f8, s.x_scale, s.x_sum32, s.proj_out, s.meta, s.max_m);
      } else {
        emit_pf_wmma_gemm_for_m(list, to, wo, s.qdim_f16, s.proj_out, s.meta, s.max_m, rp_o, s.allow_w1, s.splitk_buf, s.w1_meta_fn);
      }
      if (lw.bo) push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, cfg.n_embd), "pd_add_bias_batch"), {s.proj_out, lw.bo, s.meta});
      if (lw.is_moe) {
        if (lw.post_attn_norm) {
          push(list, k_res_rn, {s.x, s.proj_out, lw.post_attn_norm, b_params_post_norm, s.meta});
        } else {
          emit_pf_res_add();
        }
        if (lw.ffn_norm) {
          push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_rmsnorm_q8_1_batch"),
               {s.x, lw.ffn_norm, s.xn, s.q8_embd, b_params_norm, s.meta});
        } else {
          std::ostringstream qc;
          qc << "config.def @pfd.cols = " << cfg.n_embd << " : index\n"
             << "config.def @pfd.max_m = " << s.max_m << " : index\n"
             << "config.def @pfd.wg = 256 : index\n";
          push(list, get_kernel("prefill_dense_dp4a.loom", qc.str(), "pf_quantize_f32_to_q8_1_batch"),
               {s.x, s.q8_embd, s.meta});
        }
        emit_moe_ffn(list, l, wg, wu, wd, lw.ffn_norm ? s.xn : s.x, s.q8_embd,
                     s.moe_ids, s.moe_wts, s.moe_gate, s.moe_up, s.moe_inter, s.moe_q8,
                     s.proj_out, s.meta, s.max_m);
      } else {
        if (lw.post_attn_norm && lw.ffn_norm) {
          push(list, k_post_res_pre_f16, {s.x, s.proj_out, lw.post_attn_norm, lw.ffn_norm, s.x_f16, b_params_post_pre_norm, s.meta});
        } else {
          if (lw.post_attn_norm) {
            push(list, k_res_rn, {s.x, s.proj_out, lw.post_attn_norm, b_params_post_norm, s.meta});
          } else {
            emit_pf_res_add();
          }
          emit_f16_pre(lw.ffn_norm);
        }
        bool rp_g16 = (wg == lw.wg) && ((lw.rp_mask & (1u << 5)) != 0);
        bool rp_u16 = (wu == lw.wu) && ((lw.rp_mask & (1u << 6)) != 0);
        bool rp_d = (wd == lw.wd) && ((lw.rp_mask & (1u << 7)) != 0);
        bool fused_geglu_f8 = false;
        if (!emit_vf_gu_fused(list, s, tg, tu, wg, wu, rp_g16, rp_u16, use_vf_gu_fused_for_layer(l))) {
          auto is_f16out_qtype = [](uint32_t t) { return t == 12 || t == 13 || t == 14; };
          const bool pf_fp8_fast_on = env_flag("STRATA_HRX_PF_WMMA_FP8_FAST", false) &&
                                      env_flag("STRATA_HRX_PF_FP8_F16OUT", true);
          auto gu_f16out_su_ok = [&](const DenseTensorDesc& d, bool is_rp) {
            return su_ok(d, is_rp);
          };
          auto gu_f16out_fp8_ok = [&](const DenseTensorDesc& d, bool is_rp) {
            return !su_ok(d, is_rp) && fp8_ok(d, is_rp) && (d.type == 12 || d.type == 14) && pf_fp8_fast_on;
          };
          auto gu_f16out_ok = [&](const DenseTensorDesc& d, bool is_rp) {
            return !is_rp && (gu_f16out_su_ok(d, is_rp) || gu_f16out_fp8_ok(d, is_rp) || (!fp8_ok(d, is_rp) && is_f16out_qtype(d.type)));
          };
          const bool ffn_f16_inter = env_flag("STRATA_HRX_FFN_F16_INTER", true) &&
                                     !s.allow_w1 &&
                                     gu_f16out_ok(tg, rp_g16) && gu_f16out_ok(tu, rp_u16) &&
                                     hrx_hal_runtime_is_gfx12(rt) != 0 &&
                                     s.max_m >= 128 && cfg.layer_n_ff((int)l) >= 128 &&
                                     (cfg.layer_n_ff((int)l) % 8) == 0 && (cfg.n_embd % 256) == 0 &&
                                     ((((uint64_t)s.max_m + 127) / 128) * (((uint64_t)cfg.layer_n_ff((int)l) + 127) / 128)) >= 64;
          if (ffn_f16_inter) {
            if (gu_f16out_su_ok(tg, rp_g16) || gu_f16out_su_ok(tu, rp_u16)) {
              emit_su_f16_to_f8(list, cfg.n_embd, s.max_m, s.x_f16, s.x_f8, s.x_scale, s.meta);
            } else if (gu_f16out_fp8_ok(tg, rp_g16) || gu_f16out_fp8_ok(tu, rp_u16)) {
              emit_wf_f16_to_f8(list, cfg.n_embd, s.max_m, s.x_f16, s.x_f8, s.x_scale, s.x_sum32, s.meta);
            }
            auto emit_f16out_proj = [&](const DenseTensorDesc& d, bool is_rp, hrx_hal_buffer_t* wb, hrx_hal_buffer_t* y_f16) {
              if (gu_f16out_su_ok(d, is_rp)) {
                emit_su_wmma_gemm(list, d, wb, s.w_unpack, s.w_scale, s.x_f8, s.x_scale, y_f16, s.meta, s.max_m, s.stream_unpack, true);
              } else if (gu_f16out_fp8_ok(d, is_rp)) {
                std::ostringstream cf;
                cf << "config.def @wf.rows = " << d.dims[1] << " : index\n"
                   << "config.def @wf.cols = " << d.dims[0] << " : index\n"
                   << "config.def @wf.bpr32 = " << std::max<uint64_t>(1, d.dims[0] / 32) << " : index\n"
                   << "config.def @wf.bpr256 = " << std::max<uint64_t>(1, d.dims[0] / 256) << " : index\n"
                   << "config.def @wf.max_m = " << s.max_m << " : index\n"
                   << "config.def @wf.wg = 256 : index\n";
                const char* fmod = (d.type == 14) ? "prefill_wmma_q6k_fp8_fast_gfx12.loom"
                                                  : "prefill_wmma_fp8_fast_gfx12.loom";
                const char* fsym = (d.type == 14) ? "wmma_fp8_gemm_q6_k_128x128_fast_f16out"
                                                  : "wmma_fp8_gemm_q4_k_128x128_fast_f16out";
                push(list, get_kernel(fmod, cf.str(), fsym),
                     {wb, s.x_f8, s.x_scale, s.x_sum32, y_f16, s.meta});
              } else {
                std::ostringstream cw;
                cw << "config.def @wd.rows = " << d.dims[1] << " : index\n"
                   << "config.def @wd.cols = " << d.dims[0] << " : index\n"
                   << "config.def @wd.bpr32 = " << std::max<uint64_t>(1, d.dims[0] / 32) << " : index\n"
                   << "config.def @wd.bpr256 = " << std::max<uint64_t>(1, d.dims[0] / 256) << " : index\n"
                   << "config.def @wd.max_m = " << s.max_m << " : index\n"
                   << "config.def @wd.wg = 256 : index\n";
                const char* wsym = (d.type == 13) ? "wmma_gemm_q5_k_128x128_f16out"
                                 : (d.type == 14) ? "wmma_gemm_q6_k_128x128_f16out"
                                 : "wmma_gemm_q4_k_128x128_f16out";
                push(list, get_kernel("prefill_wmma_q4k_f16out_gfx12.loom", cw.str(), wsym),
                     {wb, s.x_f16, y_f16, s.meta});
              }
            };
            emit_f16out_proj(tg, rp_g16, wg, s.ff_gate);
            emit_f16out_proj(tu, rp_u16, wu, s.ff_up);
            if (cfg.is_geglu() && su_ok(td, rp_d) && env_flag("STRATA_HRX_SU_FAST_AUX", true)) {
              uint64_t ff_cols = (uint64_t)cfg.layer_n_ff((int)l);
              std::ostringstream cs;
              cs << "config.def @su.rows = 128 : index\n"
                 << "config.def @su.cols = " << ff_cols << " : index\n"
                 << "config.def @su.bpr32 = " << std::max<uint64_t>(1, ff_cols / 32) << " : index\n"
                 << "config.def @su.bpr256 = " << std::max<uint64_t>(1, ff_cols / 256) << " : index\n"
                 << "config.def @su.max_m = " << s.max_m << " : index\n"
                 << "config.def @su.wg = 256 : index\n";
              push(list, get_kernel("prefill_su_fast_aux_gfx12.loom", cs.str(), "su_geglu_f16in_to_fp8_nosum"),
                   {s.ff_gate, s.ff_up, s.ff_f8, s.x_scale, s.meta});
              fused_geglu_f8 = true;
            } else {
              const char* asym = cfg.is_geglu() ? "pd_geglu_f16in_f16out_vec8" : "pd_swiglu_f16in_f16out_vec8";
              push(list, get_kernel("prefill_wmma_q4k_f16out_gfx12.loom", pc, asym),
                   {s.ff_gate, s.ff_up, s.ff_f16, s.meta});
            }
          } else {
            if (fp8_ok(tg, rp_g16) || fp8_ok(tu, rp_u16)) {
              emit_wf_f16_to_f8(list, cfg.n_embd, s.max_m, s.x_f16, s.x_f8, s.x_scale, s.x_sum32, s.meta);
            }
            if (fp8_ok(tg, rp_g16)) emit_pf_wmma_fp8_gemm(list, tg, wg, s.x_f8, s.x_scale, s.x_sum32, s.ff_gate, s.meta, s.max_m);
            else emit_pf_wmma_gemm_for_m(list, tg, wg, s.x_f16, s.ff_gate, s.meta, s.max_m, rp_g16, s.allow_w1, s.splitk_buf, s.w1_meta_fn);
            if (fp8_ok(tu, rp_u16)) emit_pf_wmma_fp8_gemm(list, tu, wu, s.x_f8, s.x_scale, s.x_sum32, s.ff_up, s.meta, s.max_m);
            else emit_pf_wmma_gemm_for_m(list, tu, wu, s.x_f16, s.ff_up, s.meta, s.max_m, rp_u16, s.allow_w1, s.splitk_buf, s.w1_meta_fn);
            push(list, k_act_f16, {s.ff_gate, s.ff_up, s.ff_f16, s.meta});
          }
        }
        if (su_ok(td, rp_d)) {
          if (!fused_geglu_f8) {
            emit_su_f16_to_f8(list, cfg.layer_n_ff((int)l), s.max_m, s.ff_f16, s.ff_f8, s.x_scale, s.meta);
          }
          emit_su_wmma_gemm(list, td, wd, s.w_unpack, s.w_scale, s.ff_f8, s.x_scale, s.proj_out, s.meta, s.max_m, s.stream_unpack, false);
        } else if (fp8_ok(td, rp_d)) {
          emit_wf_f16_to_f8(list, cfg.layer_n_ff((int)l), s.max_m, s.ff_f16, s.ff_f8, s.x_scale, s.x_sum32, s.meta);
          emit_pf_wmma_fp8_gemm(list, td, wd, s.ff_f8, s.x_scale, s.x_sum32, s.proj_out, s.meta, s.max_m);
        } else {
          emit_pf_wmma_gemm_for_m(list, td, wd, s.ff_f16, s.proj_out, s.meta, s.max_m, rp_d, s.allow_w1, s.splitk_buf, s.w1_meta_fn);
        }
      }
      if (next_fuse_prenorm) {
        push(list, k_post_res_pre_f16, {s.x, s.proj_out, lw.post_ffn_norm, layers[l + 1].attn_norm, s.x_f16, b_params_post_pre_norm, s.meta});
      } else if (lw.post_ffn_norm) {
        push(list, k_res_rn, {s.x, s.proj_out, lw.post_ffn_norm, b_params_post_norm, s.meta});
      } else {
        emit_pf_res_add();
      }
      emit_pf_layer_scale();
      return;
    }

    auto* k_norm_q8 = get_kernel("prefill_dense_ops.loom", pc, "pd_rmsnorm_q8_1_batch");
    auto* k_act_q8 = get_kernel("prefill_dense_ops.loom", pc, cfg.is_geglu() ? "pd_geglu_q8_1_batch" : "pd_swiglu_q8_1_batch");
    bool use_g16 = s.force_dp4a && (s.max_m <= 16);
    auto can_fuse_q8_attn_to_ffn = [&]() -> bool {
      if (lw.is_moe || !use_g16 || !lw.post_attn_norm || !lw.ffn_norm) return false;
      return is_dp4a_gemm16_type(tg.type) && is_dp4a_gemm16_type(tu.type);
    };
    auto can_fuse_q8_ffn_to_next = [&](uint32_t layer_idx) -> bool {
      if (!use_g16 || layer_idx + 1 >= cfg.n_layer || !layers[layer_idx].post_ffn_norm || !layers[layer_idx + 1].attn_norm) return false;
      if (layers[layer_idx].layer_output_scale != nullptr || layers[layer_idx].ple_inp_gate != nullptr) return false;
      std::string npfx = "blk." + std::to_string(layer_idx + 1) + ".";
      auto ik = tmeta.find(npfx + "attn_k.weight");
      auto iv = tmeta.find(npfx + "attn_v.weight");
      return is_dp4a_gemm16_type(tmeta.at(npfx + "attn_q.weight").type) &&
             (ik == tmeta.end() || is_dp4a_gemm16_type(ik->second.type)) &&
             (iv == tmeta.end() || is_dp4a_gemm16_type(iv->second.type)) &&
             (!has_attn_gate || is_dp4a_gemm16_type(tmeta.at(npfx + "attn_gate.weight").type));
    };
    bool prev_fused_q8 = (l > 0 && can_fuse_q8_ffn_to_next(l - 1));
    bool fuse_attn_ffn_q8 = can_fuse_q8_attn_to_ffn();
    bool fuse_ffn_next_q8 = can_fuse_q8_ffn_to_next(l);
    hrx_hal_kernel_t* k_post_res_pre_q8 = (fuse_attn_ffn_q8 || fuse_ffn_next_q8)
        ? get_kernel("prefill_dense_ops.loom", pc, "pd_fused_postnorm_res_prenorm_q8_1_batch")
        : nullptr;

    auto emit_dp4a_pre_q8 = [&](hrx_hal_buffer_t* nw) {
      if (nw) {
        push(list, k_norm_q8, {s.x, nw, s.xn, s.q8_embd, b_params_norm, s.meta});
      } else {
        std::ostringstream qc;
        qc << "config.def @pfd.cols = " << cfg.n_embd << " : index\n"
           << "config.def @pfd.max_m = " << s.max_m << " : index\n"
           << "config.def @pfd.wg = 256 : index\n";
        push(list, get_kernel("prefill_dense_dp4a.loom", qc.str(), "pf_quantize_f32_to_q8_1_batch"),
             {s.x, s.q8_embd, s.meta});
      }
    };
    // 1. Pre-attn RMSNorm + Q8_1
    hrx_hal_buffer_t* s_attn_f32 = lw.attn_norm ? s.xn : s.x;
    if (!prev_fused_q8) {
      emit_dp4a_pre_q8(lw.attn_norm);
    }
    // 2. Q / K / V (/ optional attn_gate) projections (+ optional QKV biases)
    emit_pf_gemm_ex(list, tq, wq, s.q8_embd, s.q, s_attn_f32, s.meta, s.max_m, use_g16);
    if (lw.bq) {
      push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, l_qdim), "pd_add_bias_batch"), {s.q, lw.bq, s.meta});
    }
    if (tk) {
      emit_pf_gemm_ex(list, *tk, wk, s.q8_embd, s.k, s_attn_f32, s.meta, s.max_m, use_g16);
      if (lw.bk) {
        push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, l_kvdim), "pd_add_bias_batch"), {s.k, lw.bk, s.meta});
      }
    }
    if (tv) {
      emit_pf_gemm_ex(list, *tv, wv, s.q8_embd, s.v, s_attn_f32, s.meta, s.max_m, use_g16);
      if (lw.bv) {
        push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, l_kvdim), "pd_add_bias_batch"), {s.v, lw.bv, s.meta});
      }
    }
    emit_pf_vnorm();
    if (wgate) {
      emit_pf_gemm_ex(list, tmeta.at(pfx + "attn_gate.weight"), wgate, s.q8_embd, s.attn_gate, s_attn_f32, s.meta, s.max_m, use_g16);
    }
    // 3. Optional QK-Norm (whole-vector or per-head) + RoPE + KV write (ring + F32/F16/Q8_0)
    if (lw.qk_norm_whole) {
      std::ostringstream aq, ak;
      aq << "config.def @ae.dim = " << l_qdim << " : index\nconfig.def @ae.max_m = " << s.max_m << " : index\nconfig.def @ae.wg = 256 : index\n";
      ak << "config.def @ae.dim = " << l_kvdim << " : index\nconfig.def @ae.max_m = " << s.max_m << " : index\nconfig.def @ae.wg = 256 : index\n";
      push(list, get_kernel("dense_arch_ext.loom", aq.str(), "pf_rmsnorm_inplace_batch"), {s.q, lw.q_norm, b_params_norm, s.meta});
      push(list, get_kernel("dense_arch_ext.loom", ak.str(), "pf_rmsnorm_inplace_batch"), {s.k, lw.k_norm, b_params_norm, s.meta});
    }
    bool has_qk = (lw.q_norm != nullptr && (lw.k_norm != nullptr || lw.kv_donor >= 0) && !lw.qk_norm_whole);
    hrx_hal_buffer_t* qn_fb = lw.attn_norm ? lw.attn_norm : b_output_norm;
    hrx_hal_buffer_t* qn = has_qk ? lw.q_norm : qn_fb;
    hrx_hal_buffer_t* kn = has_qk ? (lw.k_norm ? lw.k_norm : lw.q_norm) : qn_fb;
    hrx_hal_buffer_t* cs_buf = cfg.layer_is_global((int)l) ? b_cos_sin_global : b_cos_sin_swa;
    emit_qknorm_rope(qn, kn, cs_buf);
    // 4. Causal GQA (+ optional fused sigmoid(gate)+Q8_1 or Q8_1 quant)
    hrx_hal_buffer_t* pa = layer_attn_params4[l];
    if (lw.attn_sinks) {
      emit_gqa_sinks_prefill(list, l, s.q, lw.kcache, lw.vcache, s.attn_out, lw.attn_sinks, pa, s.meta, s.max_m);
      if (wgate) {
        push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_apply_attn_gate_q8_1_batch"),
             {s.attn_out, s.attn_gate, s.q8_qdim, s.meta});
      } else {
        std::ostringstream qc;
        qc << "config.def @pfd.cols = " << l_qdim << " : index\n"
           << "config.def @pfd.max_m = " << s.max_m << " : index\n"
           << "config.def @pfd.wg = 256 : index\n";
        push(list, get_kernel("prefill_dense_dp4a.loom", qc.str(), "pf_quantize_f32_to_q8_1_batch"),
             {s.attn_out, s.q8_qdim, s.meta});
      }
    } else if (layer_kv_type(l) == KV_F16 || layer_kv_type(l) == KV_Q8_0 || layer_kv_type(l) == KV_Q4_0 || layer_kv_type(l) == KV_FP8 || layer_kv_type(l) == KV_Q4ROT || use_g16 || layer_kv_cap[l] < cfg.max_seq) {
      const char* gqa_f32_sym = (layer_kv_type(l) == KV_F16) ? "pd_gqa_prefill_causal_f32_f16kv"
                            : (layer_kv_type(l) == KV_Q8_0) ? "pd_gqa_prefill_causal_f32_q8kv"
                            : (layer_kv_type(l) == KV_Q4_0) ? "pd_gqa_prefill_causal_f32_q4kv"
                            : (layer_kv_type(l) == KV_Q4ROT) ? "q4rot_gqa_prefill_causal_f32"
                            : (layer_kv_type(l) == KV_FP8) ? "fp8kv_gqa_prefill_causal_f32"
                            : "pd_gqa_prefill_causal_f32_f32kv_ring";
      push(list, get_kernel(pf_kv_mod, pc_kv, gqa_f32_sym),
           {s.q, lw.kcache, lw.vcache, s.attn_out, pa, s.meta});
      if (wgate) {
        push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_apply_attn_gate_q8_1_batch"),
             {s.attn_out, s.attn_gate, s.q8_qdim, s.meta});
      } else {
        std::ostringstream qc;
        qc << "config.def @pfd.cols = " << l_qdim << " : index\n"
           << "config.def @pfd.max_m = " << s.max_m << " : index\n"
           << "config.def @pfd.wg = 256 : index\n";
        push(list, get_kernel("prefill_dense_dp4a.loom", qc.str(), "pf_quantize_f32_to_q8_1_batch"),
             {s.attn_out, s.q8_qdim, s.meta});
      }
    } else if (wgate) {
      push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_gqa_prefill_causal_f32"),
           {s.q, lw.kcache, lw.vcache, s.attn_out, cfg.layer_is_global((int)l) ? b_params_attn_global : b_params_attn_swa, s.meta});
      push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_apply_attn_gate_q8_1_batch"),
           {s.attn_out, s.attn_gate, s.q8_qdim, s.meta});
    } else if ((l_hd % 64) == 0) {
      push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_gqa_prefill_causal_q8_1"),
           {s.q, lw.kcache, lw.vcache, s.attn_out, s.q8_qdim, cfg.layer_is_global((int)l) ? b_params_attn_global : b_params_attn_swa, s.meta});
    } else {
      push(list, get_kernel("prefill_dense_ops.loom", pc, "pd_gqa_prefill_causal_f32"),
           {s.q, lw.kcache, lw.vcache, s.attn_out, cfg.layer_is_global((int)l) ? b_params_attn_global : b_params_attn_swa, s.meta});
      std::ostringstream qc;
      qc << "config.def @pfd.cols = " << l_qdim << " : index\n"
         << "config.def @pfd.max_m = " << s.max_m << " : index\n"
         << "config.def @pfd.wg = 256 : index\n";
      push(list, get_kernel("prefill_dense_dp4a.loom", qc.str(), "pf_quantize_f32_to_q8_1_batch"),
           {s.attn_out, s.q8_qdim, s.meta});
    }
    // 5. O projection
    emit_pf_gemm_ex(list, tmeta.at(pfx + "attn_output.weight"), wo, s.q8_qdim, s.proj_out, s.attn_out, s.meta, s.max_m, use_g16);
    if (lw.bo) push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_layer(s.max_m, l, cfg.n_embd), "pd_add_bias_batch"), {s.proj_out, lw.bo, s.meta});
    // 6+7. Residual (+ optional fused Post-Attn RMSNorm + Pre-FFN RMSNorm + Q8_1)
    if (fuse_attn_ffn_q8) {
      push(list, k_post_res_pre_q8,
           {s.x, s.proj_out, lw.post_attn_norm, lw.ffn_norm, s.q8_embd, b_params_post_pre_norm, s.meta});
    } else {
      if (lw.post_attn_norm) {
        push(list, k_res_rn, {s.x, s.proj_out, lw.post_attn_norm, b_params_post_norm, s.meta});
      } else {
        emit_pf_res_add();
      }
      emit_dp4a_pre_q8(lw.ffn_norm);
    }
    // 8. FFN gate & up -> GeGLU/SwiGLU + Q8_1 -> down (or MoE Router + Expert FFN)
    hrx_hal_buffer_t* s_ffn_f32 = lw.ffn_norm ? s.xn : s.x;
    if (lw.is_moe) {
      emit_moe_ffn(list, l, wg, wu, wd, s_ffn_f32, s.q8_embd,
                   s.moe_ids, s.moe_wts, s.moe_gate, s.moe_up, s.moe_inter, s.moe_q8,
                   s.proj_out, s.meta, s.max_m);
    } else {
      emit_pf_gemm_ex(list, tg, wg, s.q8_embd, s.ff_gate, s_ffn_f32, s.meta, s.max_m, use_g16);
      emit_pf_gemm_ex(list, tu, wu, s.q8_embd, s.ff_up, s_ffn_f32, s.meta, s.max_m, use_g16);
      push(list, k_act_q8, {s.ff_gate, s.ff_up, s.q8_ff, s.meta});
      emit_pf_gemm_ex(list, td, wd, s.q8_ff, s.proj_out, s.ff_gate, s.meta, s.max_m, use_g16);
    }
    // 9. Residual (+ optional fused Post-FFN RMSNorm + next layer Pre-Attn RMSNorm + Q8_1)
    if (fuse_ffn_next_q8) {
      push(list, k_post_res_pre_q8,
           {s.x, s.proj_out, lw.post_ffn_norm, layers[l + 1].attn_norm, s.q8_embd, b_params_post_pre_norm, s.meta});
    } else if (lw.post_ffn_norm) {
      push(list, k_res_rn, {s.x, s.proj_out, lw.post_ffn_norm, b_params_post_norm, s.meta});
    } else {
      emit_pf_res_add();
    }
    emit_pf_layer_scale();
  }

  void emit_pf_layer(std::vector<DispatchItem>& list, uint32_t l,
                     hrx_hal_buffer_t* wq, hrx_hal_buffer_t* wk, hrx_hal_buffer_t* wv,
                     hrx_hal_buffer_t* wo, hrx_hal_buffer_t* wg, hrx_hal_buffer_t* wu,
                     hrx_hal_buffer_t* wd, hrx_hal_buffer_t* wgate = nullptr) {
    emit_pf_layer_ex(list, l, make_pf_scratch(), wq, wk, wv, wo, wg, wu, wd, wgate);
  }

  hrx_hal_cmdbuf_t* compile_pf_minbar(std::vector<DispatchItem>& items,
                                      std::vector<hrx_hal_dispatch_desc_t>& descs,
                                      const char* label, FILE* log_fp, int m_cap_log = -1) {
    descs.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      descs[i] = {items[i].kernel, items[i].bufs.data(), items[i].bufs.size(), 0, 0, items[i].grid_z, 0};
    }
    std::unordered_set<hrx_hal_buffer_t*> mut_bufs;
    auto add_mut = [&](hrx_hal_buffer_t* b) { if (b) mut_bufs.insert(b); };
    add_mut(pf_x); add_mut(pf_xn); add_mut(pf_q8_embd); add_mut(pf_q8_qdim); add_mut(pf_q8_ff);
    add_mut(pf_q); add_mut(pf_k); add_mut(pf_v); add_mut(b_kv_discard); add_mut(pf_attn_out); add_mut(pf_attn_gate); add_mut(pf_proj_out);
    add_mut(pf_ple_proj); add_mut(pf_ple_in); add_mut(pf_ple_gate); add_mut(pf_ple_q8);
    add_mut(vf_ple_proj); add_mut(vf_ple_in); add_mut(vf_ple_gate); add_mut(vf_ple_q8);
    add_mut(pf_moe_ids); add_mut(pf_moe_wts); add_mut(pf_moe_gate); add_mut(pf_moe_up);
    add_mut(pf_moe_inter); add_mut(pf_moe_q8);
    add_mut(pf_moe_sorted_slots); add_mut(pf_moe_tile_e); add_mut(pf_moe_tile_s);
    add_mut(pf_moe_tile_len); add_mut(pf_moe_tile_count); add_mut(pf_moe_down_tmp);
    add_mut(vf_moe_ids); add_mut(vf_moe_wts); add_mut(vf_moe_gate); add_mut(vf_moe_up);
    add_mut(vf_moe_inter); add_mut(vf_moe_q8);
    add_mut(pf_ff_gate); add_mut(pf_ff_up); add_mut(pf_x_f16); add_mut(pf_qdim_f16); add_mut(pf_ff_f16);
    add_mut(pf_x_f8); add_mut(pf_qdim_f8); add_mut(pf_ff_f8); add_mut(pf_x_scale); add_mut(pf_x_sum32);
    add_mut(pf_w_unpack); add_mut(pf_w_scale);
    add_mut(df_pf_feats_f16); add_mut(df_ver_feats_f16);
    add_mut(vf_x); add_mut(vf_xn); add_mut(vf_q8_embd); add_mut(vf_q8_qdim); add_mut(vf_q8_ff);
    add_mut(vf_attn_out); add_mut(vf_x_f16); add_mut(vf_q); add_mut(vf_k); add_mut(vf_v);
    add_mut(vf_attn_gate); add_mut(vf_qdim_f16); add_mut(vf_proj_out);
    add_mut(vf_ff_gate); add_mut(vf_ff_up); add_mut(vf_ff_f16);
    add_mut(vf_logits); add_mut(vf_out_ids); add_mut(vf_splitk_buf);
    add_mut(vf_fa_part_o); add_mut(vf_fa_part_ml);
    add_mut(b_x);
    for (const auto& lw : layers) { add_mut(lw.kcache); add_mut(lw.vcache); }
    auto is_mut = [&](hrx_hal_buffer_t* b) { return mut_bufs.find(b) != mut_bufs.end(); };
    auto get_ws = [&](const DispatchItem& it) -> std::vector<hrx_hal_buffer_t*> {
      const std::string& sym = kernel_sym[it.kernel];
      if (sym == "pd_rmsnorm_f16_batch") return {it.bufs[2]};
      if (sym == "pd_rmsnorm_q8_1_batch") return {it.bufs[2], it.bufs[3]};
      if (sym == "pf_rmsnorm_inplace_batch") return {it.bufs[0]};
      if (sym == "pd_add_bias_batch") return {it.bufs[0]};
      if (sym == "pd_splitk_reduce_f32") return {it.bufs[1]};
      if (sym == "pd_qknorm_rope_kv_write_batch" || sym == "pd_qknorm_rope_kv_write_batch_f32_ring" ||
          sym == "pd_qknorm_rope_kv_write_batch_f16" || sym == "pd_qknorm_rope_kv_write_batch_q8_0" ||
          sym == "pd_qknorm_rope_kv_write_batch_q4_0" || sym == "fp8kv_qknorm_rope_write_batch" ||
          sym == "q4rot_qknorm_rope_write_batch" ||
          sym == "dt_tree_qknorm_rope_kv_write_f32_ring" || sym == "dt_tree_qknorm_rope_kv_write_f16" ||
          sym == "dt_tree_qknorm_rope_kv_write_q8_0" || sym == "dt_tree_qknorm_rope_kv_write_fp8")
        return {it.bufs[0], it.bufs[1], it.bufs[6], it.bufs[7]};
      if (sym == "wmma_fa2_gqa_causal_f16_q8kv_split" || sym == "wmma_fa2_gqa_causal_f16_f16kv_split" ||
          sym == "dt_tree_attn_gqa_f16_q8kv_split" || sym == "dt_tree_attn_gqa_f16_f16kv_split" ||
          sym == "dt_tree_attn_gqa_f16_fp8kv_split")
        return {it.bufs[3], it.bufs[4]};
      if (sym == "wa_fa2_split_combine_f16" || sym == "dt_tree_attn_split_combine_f16") return {it.bufs[2]};
      if (sym == "dt_tree_attn_gqa_f16_f32kv_ring" || sym == "dt_tree_attn_gqa_f16_f16kv" ||
          sym == "dt_tree_attn_gqa_f16_q8kv" || sym == "dt_tree_attn_gqa_f16_fp8kv")
        return {it.bufs[3]};
      if (sym == "dt_tree_compact_kv_q8_0" || sym == "dt_tree_compact_kv_f16" ||
          sym == "dt_tree_compact_kv_f32" || sym == "dt_tree_compact_kv_fp8")
        return {it.bufs[0], it.bufs[1]};
      if (sym == "dt_tree_compact_feats_f16") return {it.bufs[0]};
      if (sym == "wmma_fa2_gqa_causal_f16" || sym == "wmma_fa2_gqa_causal_f16_f32kv_ring" ||
          sym == "wmma_fa2_gqa_causal_f16_f16kv" || sym == "wmma_fa2_gqa_causal_f16_q8kv" ||
          sym == "wmma_fa2_gqa_causal_f16_f16kv_hd128" ||
          sym == "wmma_fa2_gqa_f16kv_hd128_transposed" ||
          sym == "wmma_fa2_gqa_f16kv_hd128_transposed_tr" ||
          sym == "wmma_fa2_gqa_f16kv_hd128_transposed_1p" ||
          sym == "wmma_fa2_gqa_f16kv_hd128_transposed_1p_tr" ||
          sym == "wmma_fa2_gqa_f16kv_hd128_transposed_1p_tr_reg" ||
          sym == "wmma_fa2_gqa_hd512_f16kv" ||
          sym == "wmma_fa2_gqa_hd512_q8kv" ||
          sym == "wmma_fa2_gqa_hd512_fp8kv" ||
          sym == "wmma_fa2_gqa_hd512_q4rot" ||
          sym == "wmma_fa2_gqa_hd256_q4rot" ||
          sym == "wmma_fa2_gqa8_hd256_f16kv" ||
          sym == "wmma_fa2_gqa8_hd512_f16kv" ||
          sym == "wmma_fa2_gqa_hd128_q4rot" ||
          sym == "wmma_fa2_gqa_causal_f16_fp8kv" ||
          sym == "wmma_fa2_gqa_hd64_f16kv" || sym == "wmma_fa2_gqa_hd64_q8kv" ||
          sym == "wmma_fa2_gqa_hd64_fp8kv" || sym == "wmma_fa2_gqa_sinks_hd64_f16kv" ||
          sym == "pd_gqa_prefill_causal_f16" || sym == "pd_gqa_prefill_causal_f16_f32kv_ring" ||
          sym == "pd_gqa_prefill_causal_f16_f16kv" || sym == "pd_gqa_prefill_causal_f16_q8kv" ||
          sym == "pd_gqa_prefill_causal_f16_q4kv" || sym == "fp8kv_gqa_prefill_causal_f16" ||
          sym == "q4rot_gqa_prefill_causal_f16" ||
          sym == "pd_gqa_prefill_causal_f32" || sym == "pd_gqa_prefill_causal_f32_f32kv_ring" ||
          sym == "pd_gqa_prefill_causal_f32_f16kv" || sym == "pd_gqa_prefill_causal_f32_q8kv" ||
          sym == "pd_gqa_prefill_causal_f32_q4kv" || sym == "fp8kv_gqa_prefill_causal_f32" ||
          sym == "q4rot_gqa_prefill_causal_f32")
        return {it.bufs[3]};
      if (sym == "pd_gqa_prefill_causal_q8_1") return {it.bufs[3], it.bufs[4]};
      if (sym == "pd_apply_attn_gate_f16_batch") return {it.bufs[0]};
      if (sym == "pd_apply_attn_gate_q8_1_batch") return {it.bufs[0], it.bufs[2]};
      if (sym == "pd_apply_attn_gate_f16_to_q8_1_batch") return {it.bufs[2]};
      if (sym == "pd_f16_to_q8_1_batch") return {it.bufs[1]};
      if (sym == "pd_geglu_f16_batch" || sym == "pd_swiglu_f16_batch" ||
          sym == "pd_geglu_f16_batch_vec4" || sym == "pd_swiglu_f16_batch_vec4" ||
          sym == "pd_geglu_f16in_f16out_vec8" || sym == "pd_swiglu_f16in_f16out_vec8") return {it.bufs[2]};
      if (sym == "dm_router_topk_f32") return {it.bufs[2], it.bufs[3]};
      if (sym == "dm_router_topk_bias_f32") return {it.bufs[3], it.bufs[4]};
      if (sym == "dm_router_gemv_f32" || sym == "dm_router_gemm_f32_bt32") return {it.bufs[2]};
      if (sym == "dm_router_gemv_bias_f32") return {it.bufs[3]};
      if (sym == "dm_router_select_topk") return {it.bufs[1], it.bufs[2]};
      if (sym == "dm_router_select_topk_bias") return {it.bufs[2], it.bufs[3]};
      if (sym == "dm_router_fused_mwg_f32" || sym == "dm_router_fused_mwg64_f32") return {it.bufs[2], it.bufs[3], it.bufs[4], it.bufs[5]};
      if (sym == "dm_router_fused_bias_mwg_f32" || sym == "dm_router_fused_bias_mwg64_f32") return {it.bufs[3], it.bufs[4], it.bufs[5], it.bufs[6]};
      if (sym == "dm_moe_swiglu_q8_1") return {it.bufs[2], it.bufs[3]};
      if (sym == "dm_moe_swiglu_q8_1_only") return {it.bufs[2]};
      if (sym == "dm_moe_swiglu_oai_bias_q8_1") return {it.bufs[5], it.bufs[6]};
      if (sym == "dm_moe_swiglu_oai_bias_q8_1_only") return {it.bufs[5]};
      if (sym == "dm_moe_add_down_bias_f32") return {it.bufs[0]};
      if (sym == "dm_moe_group_tokens" || sym == "dm_moe_group_tokens_bt16" || sym == "dm_moe_group_tokens_bt16_fast" ||
          sym == "dm_moe_group_tokens_bt32_fast" || sym == "dm_moe_group_tokens_bt64_fast") return {it.bufs[1], it.bufs[2], it.bufs[3], it.bufs[4], it.bufs[5]};
      if (sym == "dm_moe_combine_f32") return {it.bufs[2]};
      if ((sym.rfind("pm_proj_", 0) == 0 || sym.rfind("pm_down_", 0) == 0 ||
           sym.rfind("pm_wmma_proj_", 0) == 0 || sym.rfind("pm_wmma_down_", 0) == 0 ||
           sym == "pm_wmma_gu_swiglu_oai_mxfp4_fp8_bt32") && !it.bufs.empty()) return {it.bufs.back()};
      if (sym.rfind("dm_gqa_prefill_sinks_", 0) == 0) return {it.bufs[3]};
      if (sym.rfind("dm_moe_proj_", 0) == 0 && it.bufs.size() >= 2) return {it.bufs[it.bufs.size() - 2]};
      if (sym == "ra_touch_moe") return {};
      if (sym == "dm_moe_down_combine_mxfp4_bias_res_prenorm_q8_1" ||
          sym == "dm_moe_down_combine_iq2_xxs_res_prenorm_q8_1" ||
          sym == "dm_moe_down_combine_iq2_xs_res_prenorm_q8_1" ||
          sym == "dm_moe_down_combine_iq3_xxs_res_prenorm_q8_1" ||
          sym == "dm_moe_down_combine_iq3_s_res_prenorm_q8_1" ||
          sym == "dm_moe_down_combine_iq4_xs_res_prenorm_q8_1") {
        return {b_x, b_q8_embd, b_moe_dn_cta_ctr, b_moe_dn_ss_part};
      }
      if (sym.rfind("dm_moe_down_combine_", 0) == 0 && it.bufs.size() >= 2) return {it.bufs[it.bufs.size() - 2]};
      if (sym == "pd_geglu_q8_1_batch" || sym == "pd_swiglu_q8_1_batch") return {it.bufs[0], it.bufs[2]};
      if (sym == "pd_residual_add_batch" || sym == "pf_residual_scaled_add_batch" || sym == "pd_residual_rmsnorm_add_batch") return {it.bufs[0]};
      if (sym == "pd_fused_postnorm_res_prenorm_f16" || sym == "pd_fused_postnorm_res_prenorm_q8_1_batch")
        return {it.bufs[0], it.bufs[4]};
      if (sym == "pd_extract_last_row") return {it.bufs[1]};
      if (sym == "df_pack_target_feat" || sym == "df_pack_target_feat_f16") return {it.bufs[1]};
      if (sym == "df_argmax_rows") return {it.bufs[1]};
      if (sym == "pf_quantize_f32_to_q8_1_batch") return {it.bufs[1]};
      if (sym == "wmma_f32_to_f16_batch") return {it.bufs[1]};
      if (sym == "wmma_ple_f32_64x64") return {it.bufs[2]};
      if (sym == "wmma_ple_f32_64x64_gate_act") return {it.bufs[4]};
      if (sym == "wf_f16_to_f8_batch" || sym == "wf_quant_f16_to_fp8_fast") return {it.bufs[1], it.bufs[2], it.bufs[3]};
      if (sym == "su_quant_f16_to_fp8_nosum" ||
          sym == "su_dequant_q4_k_to_fp8_row" || sym == "su_dequant_q6_k_to_fp8_row" ||
          sym == "su_dequant_q4_k_to_fp8_row_1p" || sym == "su_dequant_q6_k_to_fp8_row_1p" ||
          sym == "su_dequant_q4_k_to_fp8_b256" || sym == "su_dequant_q6_k_to_fp8_b256") {
        return {it.bufs[1], it.bufs[2]};
      }
      if (sym == "su_geglu_f16in_to_fp8_nosum") return {it.bufs[2], it.bufs[3]};
      if ((sym.rfind("wmma_gemm_", 0) == 0 || sym.rfind("wmma_i8_gemm_", 0) == 0 ||
           sym.rfind("wmma_fp8_gemm_", 0) == 0 || sym.rfind("pf_gemm_", 0) == 0 ||
           sym.rfind("pf_gemm16_", 0) == 0) && it.bufs.size() >= 2) {
        return {it.bufs[it.bufs.size() - 2]};
      }
      // Fallback: conservatively treat all mutable bindings as written.
      std::vector<hrx_hal_buffer_t*> fb;
      for (auto* b : it.bufs) if (is_mut(b)) fb.push_back(b);
      return fb;
    };
    std::vector<hrx_hal_buffer_t*> dirty, read_since_bar;
    size_t n_bar = 0;
    for (size_t i = 0; i < items.size(); ++i) {
      bool hz = false;
      auto ws = get_ws(items[i]);
      for (auto* b : items[i].bufs) {
        if (!is_mut(b)) continue;
        if (std::find(dirty.begin(), dirty.end(), b) != dirty.end()) { hz = true; break; }
      }
      if (!hz) {
        for (auto* w : ws) {
          if (!is_mut(w)) continue;
          if (std::find(read_since_bar.begin(), read_since_bar.end(), w) != read_since_bar.end()) { hz = true; break; }
        }
      }
      if (hz && i > 0) { descs[i - 1].barrier_after = 1; n_bar++; dirty.clear(); read_since_bar.clear(); }
      for (auto* b : items[i].bufs) { if (is_mut(b)) read_since_bar.push_back(b); }
      for (auto* w : ws) { if (is_mut(w)) dirty.push_back(w); }
    }
    int bmode = 2;
    if (const char* eb = std::getenv("STRATA_HRX_BARRIER_MODE")) bmode = std::atoi(eb);
    double rec_us = 0.0;
    char err[512] = {};
    hrx_hal_cmdbuf_t* cb = nullptr;
    if (hrx_hal_cmdbuf_create(rt, descs.data(), descs.size(), bmode, &cb, &rec_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT] cmdbuf %s: %s\n", label, err);
      std::exit(1);
    }
    if (log_fp) {
      std::fprintf(log_fp, "[DT GRAPH %s] %zu dispatches (%zu barriers, bmode=%d, M=%d) | Record: %.2f ms\n",
                   label, descs.size(), n_bar, bmode, (m_cap_log >= 0 ? m_cap_log : pf_max_m), rec_us / 1000.0);
    }
    return cb;
  }

  void enable_dflash_hooks(const std::vector<int32_t>& target_layers, int block_size, FILE* log_fp) {
    df_enabled = true;
    df_target_layers = target_layers;
    df_block_size = block_size;
    df_layer_to_tap.clear();
    for (size_t i = 0; i < target_layers.size(); ++i) {
      df_layer_to_tap[target_layers[i]] = (int)i;
    }
    if (log_fp) {
      std::fprintf(log_fp, "[DT-DFLASH] enabled target feature hooks (%zu taps, verify_block=%d)\n",
                   target_layers.size(), block_size);
    }
  }

  void ensure_dflash_pf_buffers() {
    if (!df_enabled || df_pf_feats_f16) return;
    df_pf_feats_cap_m = std::max(pf_max_m, df_block_size);
    size_t n_taps = df_target_layers.size();
    df_pf_feats_f16 = alloc_vram((size_t)df_pf_feats_cap_m * n_taps * (size_t)cfg.n_embd * 2ULL, false);
    df_pack_meta_pf.resize(n_taps, nullptr);
    for (size_t i = 0; i < n_taps; ++i) {
      int32_t pm[4] = {0, (int32_t)i, (int32_t)n_taps, 0};
      df_pack_meta_pf[i] = upload_new_vram(pm, sizeof(pm));
    }
  }

  void ensure_verify_init(FILE* log_fp) {
    if (vf_initialized || !df_enabled) return;
    // Default to Wave32 WMMA 16x64 (51.5 ms verify / 7.8 ms draft, mean_accept=3.56, beats llama.cpp 53.6 -> 58.92 tok/s).
    // BM=16 DP4A is slower (100 ms verify due to 960 dot4s/iter ALU bound) and stays opt-in via env for comparison.
    vf_use_dp4a = false;
    if (const char* evd = std::getenv("STRATA_HRX_VERIFY_DP4A")) {
      if (std::string(evd) == "1") vf_use_dp4a = (df_block_size <= 16);
      else if (std::string(evd) == "0") vf_use_dp4a = false;
    }
    if (const char* evm = std::getenv("STRATA_HRX_VF_MODE")) {
      std::string sm(evm);
      if (sm == "wmma") vf_use_dp4a = false;
      else if (sm == "dp4a") vf_use_dp4a = (df_block_size <= 16);
    }
    bool can_tree = use_dflash_tree_env() && !vf_use_dp4a &&
                    (kv_type != KV_Q4_0) &&
                    (hrx_hal_runtime_is_gfx12(rt) != 0) &&
                    (cfg.head_dim == 128 || cfg.head_dim == 256) &&
                    (df_block_size > 1 && df_block_size <= 32);
    int M = (!vf_use_dp4a && hrx_hal_runtime_is_gfx12(rt) != 0)
                ? std::max(16, ((df_block_size + 15) / 16) * 16)
                : df_block_size;
    if (can_tree && df_block_size == 16) {
      M = dflash_tree_m_env(16);
    }
    vf_verify_m = M;
    vf_use_i8 = (!vf_use_dp4a && use_wmma_i8() && M <= 16 && (M % 16) == 0);
    if (log_fp) {
      std::fprintf(log_fp, "[DT-VF] verify mode=%s (M=%d, drafter_B=%d, wmma_32x16=%d, wmma_16xn=%d, opt=%d, i8=%d)\n",
                   vf_use_dp4a ? "BM16-DP4A" : (vf_use_i8 ? "WMMA-I8" : "WMMA"),
                   M, df_block_size, (M == 32 && hrx_hal_runtime_is_gfx12(rt) != 0) ? 1 : 0,
                   default_wmma_16xn(), use_wmma_16x16_opt() ? 1 : 0, vf_use_i8 ? 1 : 0);
    }
    size_t n_taps = df_target_layers.size();
    vf_x = alloc_vram((size_t)M * (size_t)cfg.n_embd * 4ULL, false);
    vf_x_f16 = alloc_vram((size_t)M * (size_t)cfg.n_embd * 2ULL, false);
    bool vf_all_wmma = !vf_use_dp4a;
    if (vf_all_wmma) {
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        if (!is_wmma_pf_layer(l)) { vf_all_wmma = false; break; }
      }
    }
    if (!vf_all_wmma || vf_use_dp4a || vf_use_i8 || has_ple || has_moe || has_attn_sinks) {
      vf_xn = alloc_vram((size_t)M * (size_t)cfg.n_embd * 4ULL, false);
      vf_q8_embd = alloc_vram((size_t)M * ((size_t)cfg.n_embd / 32ULL) * 36ULL, false);
      vf_q8_qdim = alloc_vram((size_t)M * ((size_t)cfg.max_q_dim() / 32ULL) * 36ULL, false);
      vf_q8_ff = alloc_vram((size_t)M * ((size_t)cfg.n_ff / 32ULL) * 36ULL, false);
      vf_attn_out = alloc_vram((size_t)M * (size_t)cfg.max_q_dim() * 4ULL, false);
    }
    vf_q = alloc_vram((size_t)M * (size_t)cfg.max_q_dim() * 4ULL, false);
    vf_k = alloc_vram((size_t)M * (size_t)cfg.max_kv_dim() * 4ULL, false);
    vf_v = alloc_vram((size_t)M * (size_t)cfg.max_kv_dim() * 4ULL, false);
    if (has_attn_gate) vf_attn_gate = alloc_vram((size_t)M * (size_t)cfg.max_q_dim() * 4ULL, false);
    vf_qdim_f16 = alloc_vram((size_t)M * (size_t)cfg.max_q_dim() * 2ULL, false);
    vf_proj_out = alloc_vram((size_t)M * (size_t)cfg.n_embd * 4ULL, false);
    vf_ff_gate = alloc_vram((size_t)M * (size_t)cfg.n_ff * 4ULL, false);
    vf_ff_up = alloc_vram((size_t)M * (size_t)cfg.n_ff * 4ULL, false);
    vf_ff_f16 = alloc_vram((size_t)M * (size_t)cfg.n_ff * 2ULL, false);
    vf_logits = alloc_vram((size_t)M * (size_t)cfg.vocab_size * 4ULL, false);
    vf_out_ids = alloc_vram((size_t)M * 4ULL, false);
    vf_meta = alloc_vram(4 * 4, true);
    bool vf_w1 = (!vf_use_dp4a && !vf_use_i8 && use_wmma_16x16_w1() && M == 16 && hrx_hal_runtime_is_gfx12(rt) != 0);
    if (vf_w1) {
      vf_splitk_buf = alloc_vram(8ULL * (size_t)M * 6656ULL * 4ULL, false);
    }
    vf_fa_kv_split = (!vf_use_dp4a && M <= 32 && hrx_hal_runtime_is_gfx12(rt) != 0 &&
                      (cfg.head_dim == 128 || cfg.head_dim == 256) &&
                      (kv_type == KV_F16 || kv_type == KV_Q8_0))
                         ? vf_kv_split()
                         : 1;
    if (vf_fa_kv_split > 1) {
      vf_fa_part_o = alloc_vram((size_t)vf_fa_kv_split * (size_t)M * (size_t)cfg.n_head * (size_t)cfg.max_head_dim() * 4ULL, false);
      vf_fa_part_ml = alloc_vram((size_t)vf_fa_kv_split * (size_t)M * (size_t)cfg.n_head * 2ULL * 4ULL, false);
    }
    int vf_gu_layers = 0;
    if (!vf_use_dp4a && (M == 16 || M == 32) && hrx_hal_runtime_is_gfx12(rt) != 0) {
      for (uint32_t l = 0; l < cfg.n_layer; ++l) if (use_vf_gu_fused_for_layer(l)) vf_gu_layers++;
    }
    bool vf_gu = (vf_gu_layers > 0);
    vf_tree_enabled = can_tree && (M > 1 && M <= 32);
    if (vf_tree_enabled) {
      vf_tree_info = alloc_vram(64 * 4, true);
      vf_tree_compact_meta = alloc_vram(36 * 4, true);
    }
    if (log_fp) {
      std::fprintf(log_fp, "[DT-VF] opt: fa_kv_split=%d gu_fused=%d(%d/%u) wmma_16x64=%d w1=%d tree=%d\n",
                   vf_fa_kv_split, vf_gu ? 1 : 0, vf_gu_layers, cfg.n_layer, use_wmma_16x64() ? 1 : 0,
                   vf_w1 ? 1 : 0, vf_tree_enabled ? 1 : 0);
    }
    std::function<hrx_hal_buffer_t*(int, uint64_t)> get_vf_w1_meta = [&](int sk, uint64_t rows) -> hrx_hal_buffer_t* {
      uint64_t key = ((uint64_t)(uint32_t)sk << 32) | (rows & 0xFFFFFFFFULL);
      auto it = vf_w1_meta_map.find(key);
      if (it != vf_w1_meta_map.end()) return it->second;
      int32_t init_m[4] = {M, sk, (int32_t)rows, M};
      hrx_hal_buffer_t* b = upload_new_vram(init_m, sizeof(init_m));
      vf_w1_meta_map[key] = b;
      vf_w1_meta_list.push_back({sk, (int32_t)rows, b});
      return b;
    };

    df_ver_feats_f16 = alloc_vram((size_t)M * n_taps * (size_t)cfg.n_embd * 2ULL, false);
    df_pack_meta_ver.resize(n_taps, nullptr);
    for (size_t i = 0; i < n_taps; ++i) {
      int32_t pm[4] = {M, (int32_t)i, (int32_t)n_taps, 0};
      df_pack_meta_ver[i] = upload_new_vram(pm, sizeof(pm));
    }

    PfScratch vs;
    vs.x = vf_x; vs.xn = vf_xn;
    vs.q8_embd = vf_q8_embd; vs.q8_qdim = vf_q8_qdim; vs.q8_ff = vf_q8_ff;
    vs.attn_out = vf_attn_out;
    vs.x_f16 = vf_x_f16;
    vs.q = vf_q; vs.k = vf_k; vs.v = vf_v;
    vs.attn_gate = vf_attn_gate; vs.qdim_f16 = vf_qdim_f16;
    if (has_moe) {
      size_t k_used = std::max<size_t>(1ULL, (size_t)cfg.n_expert_used);
      size_t m_ff = (size_t)cfg.eff_moe_ff();
      vf_moe_ids = alloc_vram((size_t)M * k_used * 4ULL, false);
      vf_moe_wts = alloc_vram((size_t)M * k_used * 4ULL, false);
      vf_moe_gate = alloc_vram((size_t)M * k_used * m_ff * 4ULL, false);
      vf_moe_up = alloc_vram((size_t)M * k_used * m_ff * 4ULL, false);
      vf_moe_inter = alloc_vram((size_t)M * k_used * m_ff * 4ULL, false);
      vf_moe_q8 = alloc_vram((size_t)M * k_used * (m_ff / 32ULL) * 36ULL, false);
    }
    vs.proj_out = vf_proj_out; vs.ff_gate = vf_ff_gate; vs.ff_up = vf_ff_up; vs.ff_f16 = vf_ff_f16;
    vs.moe_ids = vf_moe_ids; vs.moe_wts = vf_moe_wts;
    vs.moe_gate = vf_moe_gate; vs.moe_up = vf_moe_up;
    vs.moe_inter = vf_moe_inter; vs.moe_q8 = vf_moe_q8;
    vs.meta = vf_meta; vs.max_m = M;
    vs.force_dp4a = vf_use_dp4a;
    vs.force_i8 = vf_use_i8;
    vs.allow_w1 = vf_w1;
    vs.splitk_buf = vf_splitk_buf;
    vs.w1_meta_fn = vf_w1 ? &get_vf_w1_meta : nullptr;
    vs.fa_kv_split = vf_fa_kv_split;
    vs.fa_part_o = vf_fa_part_o;
    vs.fa_part_ml = vf_fa_part_ml;
    vs.allow_gu_fused = vf_gu;
    vs.df_feats_f16 = df_ver_feats_f16; vs.df_pack_meta = &df_pack_meta_ver;
    vs.tree_info = vf_tree_enabled ? vf_tree_info : nullptr;

    auto emit_vf_head = [&](std::vector<DispatchItem>& list) {
      const auto& lmt = tmeta.at(lm_head_name);
      if (vf_use_dp4a) {
        push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_m(M), "pd_rmsnorm_q8_1_batch"),
             {vf_x, b_output_norm, vf_xn, vf_q8_embd, b_params_norm, vf_meta});
        emit_pf_gemm_ex(list, lmt, b_lm_head, vf_q8_embd, vf_logits, vf_xn, vf_meta, M, true);
      } else if (vf_use_i8 && is_wmma_i8_16x16_type(lmt.type, lmt.dims[0], lmt.dims[1], M)) {
        push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_m(M), "pd_rmsnorm_q8_1_batch"),
             {vf_x, b_output_norm, vf_xn, vf_q8_embd, b_params_norm, vf_meta});
        emit_pf_wmma_i8_gemm(list, lmt, b_lm_head, vf_q8_embd, vf_logits, vf_meta, M);
      } else {
        push(list, get_kernel("prefill_dense_ops.loom", base_pd_cfg_for_m(M), "pd_rmsnorm_f16_batch"),
             {vf_x, b_output_norm, vf_x_f16, b_params_norm, vf_meta});
        emit_pf_wmma_gemm_for_m(list, lmt, b_lm_head, vf_x_f16, vf_logits, vf_meta, M,
                                false, vf_w1, vf_splitk_buf, vf_w1 ? &get_vf_w1_meta : nullptr);
      }
      // Note: logit_scale (>0) and tanh softcap are strictly monotonic, so argmax is invariant!
      push(list, get_kernel("dflash_ops.loom", base_df_cfg(M), "df_argmax_rows"),
           {vf_logits, vf_out_ids, vf_meta});
    };

    if (n_layers_staging == 0) {
      vf_items.clear();
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        auto& lw = layers[l];
        emit_pf_layer_ex(vf_items, l, vs, lw.wq, lw.wk, lw.wv, lw.wo, lw.wg, lw.wu, lw.wd,
                         has_attn_gate ? lw.wgate : nullptr);
      }
      emit_vf_head(vf_items);
      vf_cmd = compile_pf_minbar(vf_items, vf_descs, "VF-DFLASH-T16", log_fp, M);
    } else {
      vf_prefix_items.clear();
      vf_staging_items.resize(cfg.n_layer);
      vf_staging_descs.resize(cfg.n_layer);
      vf_staging_cmds.assign(cfg.n_layer, nullptr);
      vf_staging_cmds_s1.assign(cfg.n_layer, nullptr);
      bool seen_staging = false;
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        auto& lw = layers[l];
        if (!seen_staging && lw.loc != LOC_STAGING) {
          emit_pf_layer_ex(vf_prefix_items, l, vs, lw.wq, lw.wk, lw.wv, lw.wo, lw.wg, lw.wu, lw.wd,
                           has_attn_gate ? lw.wgate : nullptr);
        } else {
          seen_staging = true;
          if (lw.loc == LOC_STAGING) {
            emit_pf_layer_ex(vf_staging_items[l], l, vs, stg_slots[0].q, stg_slots[0].k, stg_slots[0].v,
                             stg_slots[0].o, stg_slots[0].g, stg_slots[0].u, stg_slots[0].d,
                             has_attn_gate ? stg_slots[0].gate : nullptr);
            vf_staging_cmds[l] = compile_pf_minbar(vf_staging_items[l], vf_staging_descs[l],
                                                   ("VF-STG-L" + std::to_string(l)).c_str(), nullptr);
            if (n_stg_slots > 1) {
              std::vector<DispatchItem> it1; std::vector<hrx_hal_dispatch_desc_t> d1;
              emit_pf_layer_ex(it1, l, vs, stg_slots[1].q, stg_slots[1].k, stg_slots[1].v,
                               stg_slots[1].o, stg_slots[1].g, stg_slots[1].u, stg_slots[1].d,
                               has_attn_gate ? stg_slots[1].gate : nullptr);
              vf_staging_cmds_s1[l] = compile_pf_minbar(it1, d1,
                                                        ("VF-STG1-L" + std::to_string(l)).c_str(), nullptr);
            }
          } else {
            emit_pf_layer_ex(vf_staging_items[l], l, vs, lw.wq, lw.wk, lw.wv, lw.wo, lw.wg, lw.wu, lw.wd,
                             has_attn_gate ? lw.wgate : nullptr);
            vf_staging_cmds[l] = compile_pf_minbar(vf_staging_items[l], vf_staging_descs[l],
                                                   ("VF-STG-L" + std::to_string(l)).c_str(), nullptr);
          }
        }
      }
      if (!vf_prefix_items.empty()) {
        vf_prefix_cmd = compile_pf_minbar(vf_prefix_items, vf_prefix_descs, "VF-PREFIX-RESIDENT", log_fp, M);
      }
      vf_head_items.clear();
      emit_vf_head(vf_head_items);
      vf_head_cmd = compile_pf_minbar(vf_head_items, vf_head_descs, "VF-HEAD", log_fp, M);
    }
    if (vf_tree_enabled) {
      vf_tree_compact_items.clear();
      size_t feat_dim = n_taps * (size_t)cfg.n_embd;
      std::string tc = base_tree_cfg(M, 1, feat_dim);
      const char* cmp_kv_mod = (kv_type == KV_FP8) ? "dflash_tree_fp8_gfx12.loom" : "dflash_tree_gfx12.loom";
      const char* cmp_kv_sym = (kv_type == KV_FP8) ? "dt_tree_compact_kv_fp8"
                             : (kv_type == KV_F16) ? "dt_tree_compact_kv_f16"
                             : (kv_type == KV_Q8_0) ? "dt_tree_compact_kv_q8_0"
                             : "dt_tree_compact_kv_f32";
      auto* k_cmp_kv = get_kernel(cmp_kv_mod, tc, cmp_kv_sym);
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        push(vf_tree_compact_items, k_cmp_kv,
             {layers[l].kcache, layers[l].vcache, layer_qk_flags5[l], vf_tree_compact_meta});
      }
      if (df_ver_feats_f16 && feat_dim > 0) {
        push(vf_tree_compact_items, get_kernel("dflash_tree_gfx12.loom", tc, "dt_tree_compact_feats_f16"),
             {df_ver_feats_f16, vf_tree_compact_meta});
      }
      vf_tree_compact_cmd = compile_pf_minbar(vf_tree_compact_items, vf_tree_compact_descs,
                                              "VF-TREE-COMPACT", log_fp, M);
    }
    vf_initialized = true;
  }

  // Verify a draft block [id_last, draft[0..n_draft-1]] of length m_actual (<= df_block_size)
  // in parallel using Wave32 WMMA 16x64. Captures target layer features into df_ver_feats_f16.
  void verify_block_dflash(const int32_t* tokens, int m_actual, int32_t base_pos,
                           std::vector<int32_t>& out_preds, double* out_gpu_us = nullptr,
                           FILE* log_fp = nullptr) {
    ensure_verify_init(log_fp);
    if (vf_tree_enabled) {
      int32_t depths[32] = {};
      uint32_t masks[32] = {};
      for (int i = 0; i < std::min(m_actual, 32); ++i) {
        depths[i] = i;
        masks[i] = (i == 0) ? 1u : (masks[i - 1] | (1u << (uint32_t)i));
      }
      verify_tree_dflash(tokens, depths, masks, m_actual, base_pos, out_preds, out_gpu_us, log_fp);
      return;
    }
    verify_block_dflash_impl(tokens, m_actual, base_pos, out_preds, out_gpu_us);
  }

  void verify_tree_dflash(const int32_t* tokens, const int32_t* depths, const uint32_t* masks,
                          int m_actual, int32_t base_pos,
                          std::vector<int32_t>& out_preds, double* out_gpu_us = nullptr,
                          FILE* log_fp = nullptr) {
    ensure_verify_init(log_fp);
    int32_t tinfo[64] = {};
    const int32_t* tinfo_ptr = nullptr;
    if (vf_tree_enabled && vf_tree_info) {
      int n = std::min(std::max(0, m_actual), 32);
      for (int i = 0; i < n; ++i) {
        tinfo[i] = depths[i];
        tinfo[32 + i] = (int32_t)masks[i];
      }
      tinfo_ptr = tinfo;
    }
    verify_block_dflash_impl(tokens, m_actual, base_pos, out_preds, out_gpu_us, tinfo_ptr);
  }

  // Compacts accepted tree path nodes a_0 < a_1 < ... < a_{n_commit-1} in-place.
  // Fast path: returns false (0 GPU dispatches) if accepted_nodes[i] == i for all i.
  bool compact_tree_state(const int32_t* accepted_nodes, int n_commit, int32_t base_pos,
                          double* out_gpu_us = nullptr) {
    if (out_gpu_us) *out_gpu_us = 0.0;
    if (!vf_tree_enabled || !vf_tree_compact_cmd || n_commit <= 1) return false;
    bool contiguous = true;
    for (int i = 0; i < n_commit; ++i) {
      if (accepted_nodes[i] != i) { contiguous = false; break; }
    }
    if (contiguous) return false;
    int32_t cmeta[36] = {};
    cmeta[0] = n_commit;
    cmeta[1] = base_pos;
    int n = std::min(n_commit, 32);
    for (int i = 0; i < n; ++i) cmeta[4 + i] = accepted_nodes[i];
    char err[512] = {};
    if (hrx_hal_buffer_upload(rt, vf_tree_compact_meta, cmeta, sizeof(cmeta), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT-VF] upload vf_tree_compact_meta: %s\n", err);
      std::exit(1);
    }
    double gu = 0.0;
    if (hrx_hal_cmdbuf_execute(rt, vf_tree_compact_cmd, &gu, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT-VF] vf_tree_compact_cmd exec: %s\n", err);
      std::exit(1);
    }
    if (out_gpu_us) *out_gpu_us = gu;
    return true;
  }

  void verify_block_dflash_impl(const int32_t* tokens, int m_actual, int32_t base_pos,
                                std::vector<int32_t>& out_preds, double* out_gpu_us,
                                const int32_t* tree_info = nullptr) {
    char err[512] = {};
    vf_h_flat_buf.resize((size_t)m_actual * (size_t)cfg.n_embd);
    for (int t = 0; t < m_actual; ++t) {
      const float* row = embed_row_ptr(tokens[t], vf_row_buf, true);
      std::memcpy(vf_h_flat_buf.data() + (size_t)t * (size_t)cfg.n_embd,
                  row, (size_t)cfg.n_embd * sizeof(float));
    }
    int32_t meta[4] = {m_actual, base_pos, cfg.max_seq, 0};
    double gpu_us = 0.0;
    const bool use_vf_exec_io = env_flag("STRATA_HRX_VF_EXEC_IO", true) &&
                                vf_cmd != nullptr && m_actual == vf_last_meta_m_actual;
    if (use_vf_exec_io) {
      hrx_hal_host_write_t writes[HRX_HAL_MAX_HOST_WRITES];
      size_t n_writes = 0;
      writes[n_writes++] = {vf_x, vf_h_flat_buf.data(), vf_h_flat_buf.size() * sizeof(float)};
      writes[n_writes++] = {vf_meta, meta, sizeof(meta)};
      if (tree_info && vf_tree_enabled && vf_tree_info) {
        writes[n_writes++] = {vf_tree_info, tree_info, 64 * sizeof(int32_t)};
      }
      out_preds.resize((size_t)m_actual);
      if (hrx_hal_cmdbuf_execute_io(rt, vf_cmd, writes, n_writes,
                                    vf_out_ids, out_preds.data(), (size_t)m_actual * sizeof(int32_t),
                                    &gpu_us, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DT-VF] vf_cmd execute_io: %s\n", err);
        std::exit(1);
      }
      if (out_gpu_us) *out_gpu_us = gpu_us;
    } else {
      if (tree_info && vf_tree_enabled && vf_tree_info) {
        if (hrx_hal_buffer_upload(rt, vf_tree_info, tree_info, 64 * sizeof(int32_t), err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [DT-VF] upload vf_tree_info: %s\n", err);
          std::exit(1);
        }
      }
      if (hrx_hal_buffer_upload_slice(rt, vf_x, 0, vf_h_flat_buf.data(), vf_h_flat_buf.size() * sizeof(float), err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DT-VF] upload vf_x: %s\n", err);
        std::exit(1);
      }
      if (hrx_hal_buffer_upload(rt, vf_meta, meta, sizeof(meta), err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DT-VF] upload vf_meta: %s\n", err);
        std::exit(1);
      }
      if (m_actual != vf_last_meta_m_actual) {
        for (const auto& we : vf_w1_meta_list) {
          int32_t wm[4] = {m_actual, we.sk, we.rows, verify_max_m()};
          if (hrx_hal_buffer_upload(rt, we.buf, wm, sizeof(wm), err, sizeof(err)) != 0) {
            std::fprintf(stderr, "FATAL [DT-VF] upload vf_w1_meta: %s\n", err);
            std::exit(1);
          }
        }
        int32_t n_taps = (int32_t)df_target_layers.size();
        for (int32_t i = 0; i < n_taps; ++i) {
          int32_t pm[4] = {m_actual, i, n_taps, 0};
          if (hrx_hal_buffer_upload(rt, df_pack_meta_ver[(size_t)i], pm, sizeof(pm), err, sizeof(err)) != 0) {
            std::fprintf(stderr, "FATAL [DT-VF] upload df_pack_meta_ver[%d]: %s\n", i, err);
            std::exit(1);
          }
        }
        vf_last_meta_m_actual = m_actual;
      }

      if (vf_cmd) {
        if (hrx_hal_cmdbuf_execute(rt, vf_cmd, &gpu_us, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [DT-VF] vf_cmd exec: %s\n", err);
          std::exit(1);
        }
      } else {
        gpu_us = exec_staged_pipeline(vf_prefix_cmd, vf_staging_cmds, vf_staging_cmds_s1, vf_head_cmd, "DT-VF");
      }
      if (out_gpu_us) *out_gpu_us = gpu_us;

      int cap_m = verify_max_m();
      out_preds.resize((size_t)cap_m);
      if (hrx_hal_buffer_download(rt, vf_out_ids, out_preds.data(), (size_t)cap_m * 4ULL, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DT-VF] download vf_out_ids: %s\n", err);
        std::exit(1);
      }
      out_preds.resize((size_t)m_actual);
    }

    if (!vf_ops_profiled && vf_cmd && !vf_descs.empty()) {
      const char* ev = std::getenv("STRATA_HRX_PROFILE_VF");
      if (ev && std::string(ev) == "1") {
        vf_ops_profiled = true;
        std::unordered_map<std::string, std::vector<hrx_hal_dispatch_desc_t>> groups;
        for (const auto& d : vf_descs) {
          std::string sym = kernel_sym[d.kernel];
          // Skip KV-writing kernels to avoid corrupting live KV cache with stale vf_x activations.
          if (sym.find("kv_write") != std::string::npos) continue;
          auto dd = d;
          dd.barrier_after = 0;
          groups[sym].push_back(dd);
        }
        struct Row { std::string sym; size_t cnt; double p50_ms; double min_ms; };
        std::vector<Row> rows;
        for (auto& kv : groups) {
          hrx_hal_cmdbuf_t* cb = nullptr;
          double rec = 0.0;
          if (hrx_hal_cmdbuf_create(rt, kv.second.data(), kv.second.size(), 1, &cb, &rec, err, sizeof(err)) != 0) continue;
          double eu = 0.0; hrx_hal_cmdbuf_execute(rt, cb, &eu, err, sizeof(err));
          std::vector<double> ts;
          for (int r = 0; r < 3; ++r) {
            eu = 0.0;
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
        std::printf("\n=== [PROFILE-VF-OPS] DFLASH VERIFY (M=%d, m_actual=%d, 1w+3r, barrier_mode=1, kv_write skipped) ===\n", verify_max_m(), m_actual);
        for (const auto& r : rows) {
          double pct = sum_ms > 0.0 ? (100.0 * r.p50_ms / sum_ms) : 0.0;
          std::printf("  %-38s  cnt=%3zu  p50=%7.3f ms (%5.1f%%)  min=%7.3f ms\n",
                      r.sym.c_str(), r.cnt, r.p50_ms, pct, r.min_ms);
        }
        std::printf("  %-38s  SUM=%7.3f ms\n", "TOTAL(isolated sums)", sum_ms);
        std::fflush(stdout);
      }
    }
  }

  static bool use_pf_ws_alias() { return env_flag("STRATA_HRX_PF_WS_ALIAS", true); }

  // Exact per-token VRAM workspace bytes allocated by ensure_prefill_init() for current model & prefill mode.
  uint64_t calc_pf_workspace_bytes_per_tok(bool with_dflash = false, uint32_t df_n_taps = 0) const {
    bool pf_all_wmma = use_pf_wmma;
    if (pf_all_wmma) {
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        if (!is_wmma_pf_layer(l)) { pf_all_wmma = false; break; }
      }
    }
    const bool i8 = (use_pf_wmma && use_pf_wmma_i8() && hrx_hal_runtime_is_gfx12(rt) != 0);
    const bool fp8 = (!i8 && use_pf_wmma && use_pf_wmma_fp8() && hrx_hal_runtime_is_gfx12(rt) != 0);
    const bool su = [&]() {
      if (i8 || fp8 || !use_pf_wmma || hrx_hal_runtime_is_gfx12(rt) == 0) return false;
      const char* esu = std::getenv("STRATA_HRX_PF_STREAM_UNPACK");
      int m = (esu && *esu) ? std::atoi(esu) : 1;
      return (m == 1 || m == 2);
    }();
    const bool alias = use_pf_ws_alias();
    const uint64_t embd = cfg.n_embd;
    const uint64_t qdim = cfg.max_q_dim();
    const uint64_t kvdim = cfg.max_kv_dim();
    const uint64_t nff = cfg.n_ff;
    const uint64_t ff_q_dim = std::max<uint64_t>(nff, qdim);
    const uint64_t ff_qe_dim = std::max<uint64_t>({nff, qdim, embd});
    uint64_t b = 0;
    b += embd * 4ULL;       // pf_x
    b += kvdim * 4ULL * 2ULL; // pf_k + pf_v
    if (!pf_all_wmma || i8 || has_ple || has_moe || has_attn_sinks) {
      b += embd * 4ULL;                      // pf_xn
      b += (embd / 32ULL) * 36ULL;           // pf_q8_embd
      b += qdim * 4ULL;                      // pf_attn_out (kept distinct: overlaps pf_q in GQA & pf_attn_gate in gate-apply)
      if (alias) {
        b += (ff_q_dim / 32ULL) * 36ULL;     // pf_q8_ff (aliases pf_q8_qdim)
      } else {
        b += (qdim / 32ULL) * 36ULL;         // pf_q8_qdim
        b += (nff / 32ULL) * 36ULL;          // pf_q8_ff
      }
    }
    if (alias) {
      b += ff_q_dim * 4ULL;                  // pf_ff_gate (aliases pf_q)
      b += ff_qe_dim * 4ULL;                 // pf_ff_up   (aliases pf_attn_gate & pf_proj_out)
    } else {
      b += qdim * 4ULL;                      // pf_q
      if (has_attn_gate) b += qdim * 4ULL;   // pf_attn_gate
      b += embd * 4ULL;                      // pf_proj_out
      b += nff * 4ULL * 2ULL;                // pf_ff_gate + pf_ff_up
    }
    if (use_pf_wmma) {
      b += embd * 2ULL;                      // pf_x_f16
      b += (alias ? ff_q_dim : (qdim + nff)) * 2ULL; // pf_ff_f16 (+ pf_qdim_f16 if unaliased)
      if (fp8 || su) {
        b += embd;                           // pf_x_f8
        b += alias ? ff_q_dim : (qdim + nff); // pf_ff_f8 (+ pf_qdim_f8 if unaliased)
        b += 4ULL;                           // pf_x_scale
        if (fp8) {
          b += std::max<uint64_t>({embd / 32ULL, qdim / 32ULL, nff / 32ULL, 1ULL}) * 4ULL; // pf_x_sum32
        }
      }
    }
    if (has_ple) {
      uint64_t ple_tot = (uint64_t)cfg.n_layer * (uint64_t)cfg.ple_dim;
      b += ple_tot * 4ULL * 3ULL + (uint64_t)cfg.ple_dim * 4ULL + ((uint64_t)cfg.ple_dim / 32ULL) * 36ULL;
    }
    if (has_moe) {
      uint64_t k_used = std::max<uint64_t>(1ULL, (uint64_t)cfg.n_expert_used);
      uint64_t m_ff = (uint64_t)cfg.eff_moe_ff();
      b += k_used * (8ULL + m_ff * 12ULL + (m_ff / 32ULL) * 36ULL);
    }
    if (with_dflash && df_n_taps > 0) b += (uint64_t)df_n_taps * embd * 2ULL; // df_pf_feats_f16
    return b;
  }

  void ensure_prefill_init(FILE* log_fp) {
    if (pf_initialized) return;
    pf_max_m = prefill_chunk;
    if (kv_swa_ring_cap > 0 && cfg.swa_window > 0 && kv_swa_ring_cap < cfg.max_seq) {
      int max_safe_m = std::max(1, kv_swa_ring_cap - cfg.swa_window);
      if (pf_max_m > max_safe_m) {
        pf_max_m = max_safe_m;
      }
    }
    size_t M = (size_t)pf_max_m;
    bool pf_all_wmma = use_pf_wmma;
    if (pf_all_wmma) {
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        if (!is_wmma_pf_layer(l)) { pf_all_wmma = false; break; }
      }
    }
    pf_use_i8 = (use_pf_wmma && use_pf_wmma_i8() && pf_max_m >= 64 && hrx_hal_runtime_is_gfx12(rt) != 0);
    pf_use_fp8 = (!pf_use_i8 && use_pf_wmma && use_pf_wmma_fp8() && pf_max_m >= 128 && hrx_hal_runtime_is_gfx12(rt) != 0);
    pf_stream_unpack = 0;
    if (!pf_use_i8 && !pf_use_fp8 && use_pf_wmma && pf_max_m >= 128 && hrx_hal_runtime_is_gfx12(rt) != 0) {
      const char* esu = std::getenv("STRATA_HRX_PF_STREAM_UNPACK");
      int m = (esu && *esu) ? std::atoi(esu) : 1;
      if (m == 1 || m == 2) pf_stream_unpack = m;
    }
    if (pf_stream_unpack > 0 && log_fp) {
      std::fprintf(log_fp, "[DT-PF] prefill stream_unpack=FP8-%s (M=%d)\n",
                   (pf_stream_unpack == 2) ? "B256" : "ROW", pf_max_m);
    }
    if (pf_use_i8 && log_fp) {
      const char* tile = (allow_pf_i8_128x128() && pf_max_m >= 128) ? "128x128" : "128x64";
      std::fprintf(log_fp, "[DT-PF] prefill mode=WMMA-I8-%s (M=%d)\n", tile, pf_max_m);
    } else if (pf_use_fp8 && log_fp) {
      std::fprintf(log_fp, "[DT-PF] prefill mode=WMMA-FP8-E4M3 (M=%d)\n", pf_max_m);
    }
    const bool pf_alias = use_pf_ws_alias();
    const size_t ff_q_dim = std::max<size_t>((size_t)cfg.n_ff, (size_t)cfg.max_q_dim());
    const size_t ff_qe_dim = std::max<size_t>({(size_t)cfg.n_ff, (size_t)cfg.max_q_dim(), (size_t)cfg.n_embd});
    pf_x = alloc_vram(M * (size_t)cfg.n_embd * 4, false);
    if (!pf_all_wmma || pf_use_i8 || has_ple || has_moe || has_attn_sinks) {
      pf_xn = alloc_vram(M * (size_t)cfg.n_embd * 4, false);
      pf_q8_embd = alloc_vram(M * ((size_t)cfg.n_embd / 32) * 36, false);
      if (pf_alias) {
        // Lifetime safety: pf_q8_qdim is dead after attn_output GEMM (before post-attn residual/FFN norm);
        // pf_q8_ff is written by FFN activation and dead after ffn_down GEMM. compile_pf_minbar tracks hazards by ptr.
        pf_q8_ff = alloc_vram(M * (ff_q_dim / 32) * 36, false);
        pf_q8_qdim = pf_q8_ff;
      } else {
        pf_q8_qdim = alloc_vram(M * ((size_t)cfg.max_q_dim() / 32) * 36, false);
        pf_q8_ff = alloc_vram(M * ((size_t)cfg.n_ff / 32) * 36, false);
      }
      pf_attn_out = alloc_vram(M * (size_t)cfg.max_q_dim() * 4, false);
    }
    pf_k = alloc_vram(M * (size_t)cfg.max_kv_dim() * 4, false);
    pf_v = alloc_vram(M * (size_t)cfg.max_kv_dim() * 4, false);
    if (pf_alias) {
      // Disjoint scratch lifetimes within each layer (verified across WMMA/I8/FP8/DP4A/MoE/PLE):
      //  1) pf_q        : Q-proj -> bias/qknorm/rope -> FA2/GQA (dead before O-proj)
      //     pf_ff_gate  : FFN gate-proj -> act (-> DP4A ffn_down x_f32) (dead after ffn_down)
      //     => pf_q and pf_ff_gate never overlap; owned_buffers holds only the single alloc (no double-free).
      //  2) pf_attn_gate: gate-proj -> pd_apply_attn_gate_* (dead before O-proj)
      //     pf_proj_out : O-proj -> post-attn residual/norm, then ffn_down -> post-ffn residual/norm, then ple_proj
      //     pf_ff_up    : FFN up-proj -> act (dead before ffn_down; unused by MoE/PLE)
      //     => {pf_attn_gate, pf_proj_out, pf_ff_up} are strictly pairwise disjoint; compile_pf_minbar inserts
      //        WAR/WAW barriers by hrx_hal_buffer_t* identity automatically (no extra barriers vs existing RAW edges).
      //  3) pf_k, pf_v, pf_attn_out, pf_x, pf_x_f16 stay unaliased because they overlap Q/gate/O/FFN inputs.
      pf_ff_gate = alloc_vram(M * ff_q_dim * 4, false);
      pf_ff_up = alloc_vram(M * ff_qe_dim * 4, false);
      pf_q = pf_ff_gate;
      if (has_attn_gate) pf_attn_gate = pf_ff_up;
      pf_proj_out = pf_ff_up;
    } else {
      pf_q = alloc_vram(M * (size_t)cfg.max_q_dim() * 4, false);
      if (has_attn_gate) pf_attn_gate = alloc_vram(M * (size_t)cfg.max_q_dim() * 4, false);
      pf_proj_out = alloc_vram(M * (size_t)cfg.n_embd * 4, false);
      pf_ff_gate = alloc_vram(M * (size_t)cfg.n_ff * 4, false);
      pf_ff_up = alloc_vram(M * (size_t)cfg.n_ff * 4, false);
    }
    if (use_pf_wmma) {
      pf_x_f16 = alloc_vram(M * (size_t)cfg.n_embd * 2, false);
      if (pf_alias) {
        // Lifetime safety: pf_qdim_f16 (FA2 -> attn_gate -> O-proj) is dead before FFN; pf_ff_f16 is FFN-only.
        pf_ff_f16 = alloc_vram(M * ff_q_dim * 2, false);
        pf_qdim_f16 = pf_ff_f16;
      } else {
        pf_qdim_f16 = alloc_vram(M * (size_t)cfg.max_q_dim() * 2, false);
        pf_ff_f16 = alloc_vram(M * (size_t)cfg.n_ff * 2, false);
      }
      if (pf_use_fp8 || pf_stream_unpack > 0) {
        pf_x_f8 = alloc_vram(M * (size_t)cfg.n_embd, false);
        if (pf_alias) {
          pf_ff_f8 = alloc_vram(M * ff_q_dim, false);
          pf_qdim_f8 = pf_ff_f8;
        } else {
          pf_qdim_f8 = alloc_vram(M * (size_t)cfg.max_q_dim(), false);
          pf_ff_f8 = alloc_vram(M * (size_t)cfg.n_ff, false);
        }
        pf_x_scale = alloc_vram(M * 4, false);
        if (pf_use_fp8) {
          size_t max_bpr32 = std::max<size_t>({(size_t)cfg.n_embd / 32, (size_t)cfg.max_q_dim() / 32, (size_t)cfg.n_ff / 32, 1ULL});
          pf_x_sum32 = alloc_vram(M * max_bpr32 * 4, false);
        }
      }
      if (pf_stream_unpack > 0) {
        size_t max_elems = 0, max_rows = 0, max_bpr256 = 1;
        auto scan_su = [&](const std::string& nm) {
          auto it = tmeta.find(nm);
          if (it == tmeta.end()) return;
          const auto& d = it->second;
          if (!is_stream_unpack_ok(d.type, d.dims[0], d.dims[1], pf_max_m)) return;
          max_elems = std::max<size_t>(max_elems, (size_t)d.dims[0] * (size_t)d.dims[1]);
          max_rows = std::max<size_t>(max_rows, (size_t)d.dims[1]);
          max_bpr256 = std::max<size_t>(max_bpr256, std::max<size_t>(1, (size_t)d.dims[0] / 256));
        };
        for (uint32_t l = 0; l < cfg.n_layer; ++l) {
          std::string pfx = "blk." + std::to_string(l) + ".";
          scan_su(pfx + "attn_q.weight");
          scan_su(pfx + "attn_k.weight");
          scan_su(pfx + "attn_v.weight");
          scan_su(pfx + "attn_output.weight");
          scan_su(pfx + "attn_gate.weight");
          scan_su(pfx + "ffn_gate.weight");
          scan_su(pfx + "ffn_up.weight");
          scan_su(pfx + "ffn_down.weight");
        }
        if (max_elems > 0) {
          pf_w_unpack = alloc_vram(max_elems, false);
          size_t sc_cnt = max_rows * ((pf_stream_unpack >= 2) ? max_bpr256 : 1ULL);
          pf_w_scale = alloc_vram(sc_cnt * 4ULL, false);
          if (log_fp) {
            std::fprintf(log_fp, "[DT-PF] stream_unpack scratch=%.2f MiB scale=%.1f KiB\n",
                         (double)max_elems / (1024.0 * 1024.0), (double)(sc_cnt * 4ULL) / 1024.0);
          }
        }
      }
    }
    if (log_fp) {
      std::fprintf(log_fp, "[DT-PF] workspace alias=%d M=%d est=%.1f MiB\n",
                   pf_alias ? 1 : 0, pf_max_m, (double)(M * calc_pf_workspace_bytes_per_tok()) / (1024.0 * 1024.0));
    }
    if (has_ple) {
      size_t ple_tot = (size_t)cfg.n_layer * (size_t)cfg.ple_dim;
      size_t ple_tok_bytes = pf_ple_q5k_mode ? (M * (size_t)cfg.n_layer * 176ULL) : (M * ple_tot * 4ULL);
      pf_ple_tok = alloc_vram(ple_tok_bytes, true);
      pf_ple_proj = alloc_vram(M * ple_tot * 4ULL, false);
      pf_ple_in = alloc_vram(M * ple_tot * 4ULL, false);
      pf_ple_gate = alloc_vram(M * (size_t)cfg.ple_dim * 4ULL, false);
      pf_ple_q8 = alloc_vram(M * ((size_t)cfg.ple_dim / 32ULL) * 36ULL, false);
    }
    if (has_moe) {
      size_t k_used = std::max<size_t>(1ULL, (size_t)cfg.n_expert_used);
      size_t m_ff = (size_t)cfg.eff_moe_ff();
      pf_moe_ids = alloc_vram(M * k_used * 4ULL, false);
      pf_moe_wts = alloc_vram(M * k_used * 4ULL, false);
      pf_moe_gate = alloc_vram(M * k_used * m_ff * 4ULL, false);
      pf_moe_up = alloc_vram(M * k_used * m_ff * 4ULL, false);
      pf_moe_inter = alloc_vram(M * k_used * m_ff * 4ULL, false);
      pf_moe_q8 = alloc_vram(M * k_used * (m_ff / 32ULL) * 36ULL, false);
      if (M >= 16 && cfg.n_expert <= 512 && k_used <= 16) {
        size_t max_tiles = (M * k_used + 7ULL) / 8ULL + (size_t)cfg.n_expert;
        pf_moe_max_tiles = (int)max_tiles;
        pf_moe_sorted_slots = alloc_vram(M * k_used * 4ULL, false);
        pf_moe_tile_e = alloc_vram(max_tiles * 4ULL, false);
        pf_moe_tile_s = alloc_vram(max_tiles * 4ULL, false);
        pf_moe_tile_len = alloc_vram(max_tiles * 4ULL, false);
        pf_moe_tile_count = alloc_vram(16ULL, false);
        pf_moe_down_tmp = alloc_vram(M * k_used * (size_t)cfg.n_embd * 4ULL, false);
      }
    }
    pf_meta = alloc_vram(4 * 4, true);
    ensure_dflash_pf_buffers();

    if (n_layers_staging == 0) {
      pf_full_items.clear();
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        auto& lw = layers[l];
        emit_pf_layer(pf_full_items, l, lw.wq, lw.wk, lw.wv, lw.wo, lw.wg, lw.wu, lw.wd,
                      has_attn_gate ? lw.wgate : nullptr);
      }
      pf_full_cmd = compile_pf_minbar(pf_full_items, pf_full_descs, "PF-DENSE-FULL", log_fp);
    } else {
      pf_prefix_items.clear();
      pf_staging_layer_items.resize(cfg.n_layer);
      pf_staging_layer_descs.resize(cfg.n_layer);
      pf_staging_layer_cmds.assign(cfg.n_layer, nullptr);
      pf_staging_layer_cmds_s1.assign(cfg.n_layer, nullptr);
      bool seen_staging = false;
      for (uint32_t l = 0; l < cfg.n_layer; ++l) {
        auto& lw = layers[l];
        if (!seen_staging && lw.loc != LOC_STAGING) {
          emit_pf_layer(pf_prefix_items, l, lw.wq, lw.wk, lw.wv, lw.wo, lw.wg, lw.wu, lw.wd,
                        has_attn_gate ? lw.wgate : nullptr);
        } else {
          seen_staging = true;
          if (lw.loc == LOC_STAGING) {
            emit_pf_layer(pf_staging_layer_items[l], l, stg_slots[0].q, stg_slots[0].k, stg_slots[0].v,
                          stg_slots[0].o, stg_slots[0].g, stg_slots[0].u, stg_slots[0].d,
                          has_attn_gate ? stg_slots[0].gate : nullptr);
            pf_staging_layer_cmds[l] = compile_pf_minbar(pf_staging_layer_items[l], pf_staging_layer_descs[l],
                                                         ("PF-STG-L" + std::to_string(l)).c_str(), nullptr);
            if (n_stg_slots > 1) {
              std::vector<DispatchItem> it1; std::vector<hrx_hal_dispatch_desc_t> d1;
              emit_pf_layer(it1, l, stg_slots[1].q, stg_slots[1].k, stg_slots[1].v,
                            stg_slots[1].o, stg_slots[1].g, stg_slots[1].u, stg_slots[1].d,
                            has_attn_gate ? stg_slots[1].gate : nullptr);
              pf_staging_layer_cmds_s1[l] = compile_pf_minbar(it1, d1,
                                                              ("PF-STG1-L" + std::to_string(l)).c_str(), nullptr);
            }
          } else {
            emit_pf_layer(pf_staging_layer_items[l], l, lw.wq, lw.wk, lw.wv, lw.wo, lw.wg, lw.wu, lw.wd,
                          has_attn_gate ? lw.wgate : nullptr);
            pf_staging_layer_cmds[l] = compile_pf_minbar(pf_staging_layer_items[l], pf_staging_layer_descs[l],
                                                         ("PF-STG-L" + std::to_string(l)).c_str(), nullptr);
          }
        }
      }
      if (!pf_prefix_items.empty()) {
        pf_prefix_cmd = compile_pf_minbar(pf_prefix_items, pf_prefix_descs, "PF-PREFIX-RESIDENT", log_fp);
      }
    }
    pf_head_items.clear();
    push(pf_head_items, get_kernel("prefill_dense_ops.loom", base_pd_cfg(), "pd_extract_last_row"), {pf_x, b_x, pf_meta});
    emit_head(pf_head_items);
    pf_head_cmd = compile_list(pf_head_items, pf_head_descs, "PF-HEAD", log_fp);
    pf_initialized = true;
  }

  static size_t get_su_min_m() {
    static const size_t cached = []() -> size_t {
      const char* e = std::getenv("STRATA_HRX_SU_MIN_M");
      if (!e || !*e) return 128ULL;
      char* endp = nullptr;
      errno = 0;
      long long v = std::strtoll(e, &endp, 10);
      if (errno != 0 || endp == e || *endp != '\0' || v < 0) return 128ULL;
      return (size_t)v;
    }();
    return cached;
  }

  void ensure_pf_full_f16_cmd(FILE* log_fp) {
    if (pf_full_cmd_f16 || !pf_full_cmd || pf_stream_unpack <= 0) return;
    PfScratch s_f16 = make_pf_scratch();
    s_f16.stream_unpack = 0;
    s_f16.force_fp8 = false;
    s_f16.force_i8 = false;
    pf_full_items_f16.clear();
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      auto& lw = layers[l];
      emit_pf_layer_ex(pf_full_items_f16, l, s_f16, lw.wq, lw.wk, lw.wv, lw.wo, lw.wg, lw.wu, lw.wd,
                       has_attn_gate ? lw.wgate : nullptr);
    }
    pf_full_cmd_f16 = compile_pf_minbar(pf_full_items_f16, pf_full_descs_f16, "PF-DENSE-FULL-F16", log_fp);
  }

  hrx_hal_cmdbuf_t* select_pf_cmd_for_chunk(size_t chunk, FILE* log_fp) {
    if (pf_full_cmd && pf_stream_unpack > 0 && chunk < get_su_min_m()) {
      ensure_pf_full_f16_cmd(log_fp);
      if (pf_full_cmd_f16) return pf_full_cmd_f16;
    }
    return pf_full_cmd;
  }

  int32_t prefill_tokens(const int32_t* tokens, size_t count, int32_t start_pos,
                         double* out_gpu_us = nullptr, FILE* log_fp = nullptr,
                         const std::function<void(hrx_hal_buffer_t*, int, int32_t)>& on_df_chunk = nullptr) {
    if (count == 0) return 0;
    kv_written = std::max(kv_written, start_pos + (int32_t)count);
    if ((count < 2 || prefill_chunk <= 1) && !on_df_chunk) {
      double gu_sum = 0.0;
      int32_t next_tok = 0;
      for (size_t i = 0; i < count; ++i) {
        double gu = 0.0;
        next_tok = forward_token(tokens[i], start_pos + (int32_t)i, &gu);
        gu_sum += gu;
      }
      if (out_gpu_us) *out_gpu_us = gu_sum;
      return next_tok;
    }

    ensure_prefill_init(log_fp);
    char err[512] = {};
    double gpu_us_total = 0.0;
    std::vector<float> h_flat;
    hrx_hal_cmdbuf_t* last_pf_cmd = pf_full_cmd;
    size_t last_pf_chunk = (size_t)pf_max_m;
    size_t off = 0;
    while (off < count) {
      size_t chunk = std::min<size_t>((size_t)pf_max_m, count - off);
      prepare_chunk_embeds(tokens + off, chunk, h_flat);
      const void* ple_src = nullptr;
      size_t ple_bytes = 0;
      if (has_ple) {
        if (pf_ple_q5k_mode) {
          prepare_chunk_ple_embeds_q5k(tokens + off, chunk, h_ple_raw_buf);
          ple_src = h_ple_raw_buf.data();
          ple_bytes = h_ple_raw_buf.size();
        } else {
          prepare_chunk_ple_embeds(tokens + off, chunk, h_ple_chunk_buf);
          ple_src = h_ple_chunk_buf.data();
          ple_bytes = h_ple_chunk_buf.size() * sizeof(float);
        }
      }
      int32_t meta[4] = {(int32_t)chunk, start_pos + (int32_t)off, cfg.max_seq, 0};
      hrx_hal_cmdbuf_t* active_pf_cmd = select_pf_cmd_for_chunk(chunk, log_fp);
      last_pf_cmd = active_pf_cmd;
      last_pf_chunk = chunk;
      const bool use_pf_io_multi = (active_pf_cmd != nullptr) && !df_enabled && env_flag("STRATA_HRX_PF_IO_MULTI", true);
      if (use_pf_io_multi) {
        hrx_hal_host_write_t writes[3] = {};
        size_t nw = 0;
        writes[nw++] = {pf_x, h_flat.data(), h_flat.size() * sizeof(float)};
        if (has_ple && ple_src && ple_bytes > 0) {
          writes[nw++] = {pf_ple_tok, ple_src, ple_bytes};
        }
        writes[nw++] = {pf_meta, meta, sizeof(meta)};
        double u = 0.0;
        if (hrx_hal_cmdbuf_execute_io_multi(rt, active_pf_cmd, writes, nw, nullptr, 0, &u, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [DT-PF] pf_full_cmd execute_io_multi: %s\n", err);
          std::exit(1);
        }
        gpu_us_total += u;
      } else {
        if (hrx_hal_buffer_upload_slice(rt, pf_x, 0, h_flat.data(), h_flat.size() * sizeof(float), err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [DT-PF] upload pf_x: %s\n", err);
          std::exit(1);
        }
        if (has_ple && ple_src && ple_bytes > 0) {
          if (hrx_hal_buffer_upload_slice(rt, pf_ple_tok, 0, ple_src, ple_bytes, err, sizeof(err)) != 0) {
            std::fprintf(stderr, "FATAL [DT-PF] upload pf_ple_tok: %s\n", err);
            std::exit(1);
          }
        }
        if (hrx_hal_buffer_upload(rt, pf_meta, meta, sizeof(meta), err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [DT-PF] upload pf_meta: %s\n", err);
          std::exit(1);
        }
        if (df_enabled) {
          int32_t n_taps = (int32_t)df_target_layers.size();
          for (int32_t i = 0; i < n_taps; ++i) {
            int32_t pm[4] = {(int32_t)chunk, i, n_taps, 0};
            if (hrx_hal_buffer_upload(rt, df_pack_meta_pf[(size_t)i], pm, sizeof(pm), err, sizeof(err)) != 0) {
              std::fprintf(stderr, "FATAL [DT-PF] upload df_pack_meta_pf[%d]: %s\n", i, err);
              std::exit(1);
            }
          }
        }
        double u = 0.0;
        if (active_pf_cmd) {
          if (hrx_hal_cmdbuf_execute(rt, active_pf_cmd, &u, err, sizeof(err)) != 0) {
            std::fprintf(stderr, "FATAL [DT-PF] pf_full_cmd exec: %s\n", err);
            std::exit(1);
          }
          gpu_us_total += u;
        } else {
          gpu_us_total += exec_staged_pipeline(pf_prefix_cmd, pf_staging_layer_cmds, pf_staging_layer_cmds_s1, nullptr, "DT-PF");
        }
      }
      if (on_df_chunk && df_pf_feats_f16) {
        on_df_chunk(df_pf_feats_f16, (int)chunk, start_pos + (int32_t)off);
      }
      off += chunk;
    }

    const auto& prof_descs = (last_pf_cmd == pf_full_cmd_f16 && !pf_full_descs_f16.empty())
                                 ? pf_full_descs_f16
                                 : pf_full_descs;
    if (profile_pf_ops && !pf_ops_profiled && last_pf_cmd && !prof_descs.empty()) {
      pf_ops_profiled = true;
      std::unordered_map<std::string, std::vector<hrx_hal_dispatch_desc_t>> groups;
      for (const auto& d : prof_descs) {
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
      std::printf("\n=== [PROFILE-PF-OPS] DENSE (last chunk, M=%zu, %s, 1w+3r, barrier_mode=1) ===\n",
                  last_pf_chunk, (last_pf_cmd == pf_full_cmd_f16) ? "F16" : "DEF");
      for (const auto& r : rows) {
        double pct = sum_ms > 0.0 ? (100.0 * r.p50_ms / sum_ms) : 0.0;
        std::printf("  %-38s  cnt=%3zu  p50=%7.3f ms (%5.1f%%)  min=%7.3f ms\n",
                    r.sym.c_str(), r.cnt, r.p50_ms, pct, r.min_ms);
      }
      std::printf("  %-38s  SUM=%7.3f ms\n", "TOTAL(isolated sums)", sum_ms);
      std::fflush(stdout);
    }

    // Run LM head + optional softcap + argmax ONCE on the final token of the final chunk!
    double hu = 0.0;
    if (hrx_hal_cmdbuf_execute(rt, pf_head_cmd, &hu, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT-PF] pf_head_cmd exec: %s\n", err);
      std::exit(1);
    }
    gpu_us_total += hu;
    if (out_gpu_us) *out_gpu_us = gpu_us_total;

    int32_t out_id = 0;
    if (hrx_hal_buffer_download(rt, b_out_id, &out_id, sizeof(out_id), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT-PF] download b_out_id: %s\n", err);
      std::exit(1);
    }
    return out_id;
  }

  int32_t prefill_embeddings(const float* embeds, size_t count, int32_t start_pos,
                             double* out_gpu_us = nullptr, FILE* log_fp = nullptr) {
    if (count == 0) return 0;
    kv_written = std::max(kv_written, start_pos + (int32_t)count);
    if (count < 2 || prefill_chunk <= 1) {
      double gu_sum = 0.0;
      int32_t next_tok = 0;
      for (size_t i = 0; i < count; ++i) {
        double gu = 0.0;
        next_tok = forward_embedding(embeds + i * (size_t)cfg.n_embd, start_pos + (int32_t)i, &gu);
        gu_sum += gu;
      }
      if (out_gpu_us) *out_gpu_us = gu_sum;
      return next_tok;
    }

    ensure_prefill_init(log_fp);
    char err[512] = {};
    double gpu_us_total = 0.0;
    size_t off = 0;
    while (off < count) {
      size_t chunk = std::min<size_t>((size_t)pf_max_m, count - off);
      if (hrx_hal_buffer_upload_slice(rt, pf_x, 0,
                                      embeds + off * (size_t)cfg.n_embd,
                                      chunk * (size_t)cfg.n_embd * sizeof(float),
                                      err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DT-PF] upload pf_x (emb): %s\n", err);
        std::exit(1);
      }
      if (has_ple) {
        if (pf_ple_q5k_mode) {
          h_ple_raw_buf.assign(chunk * (size_t)cfg.n_layer * 176ULL, 0);
          if (hrx_hal_buffer_upload_slice(rt, pf_ple_tok, 0, h_ple_raw_buf.data(), h_ple_raw_buf.size(), err, sizeof(err)) != 0) {
            std::fprintf(stderr, "FATAL [DT-PF] upload pf_ple_tok (emb q5k): %s\n", err);
            std::exit(1);
          }
        } else {
          h_ple_chunk_buf.assign(chunk * (size_t)cfg.n_layer * (size_t)cfg.ple_dim, 0.0f);
          if (hrx_hal_buffer_upload_slice(rt, pf_ple_tok, 0, h_ple_chunk_buf.data(), h_ple_chunk_buf.size() * sizeof(float), err, sizeof(err)) != 0) {
            std::fprintf(stderr, "FATAL [DT-PF] upload pf_ple_tok (emb): %s\n", err);
            std::exit(1);
          }
        }
      }
      int32_t meta[4] = {(int32_t)chunk, start_pos + (int32_t)off, cfg.max_seq, 0};
      if (hrx_hal_buffer_upload(rt, pf_meta, meta, sizeof(meta), err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DT-PF] upload pf_meta (emb): %s\n", err);
        std::exit(1);
      }
      double u = 0.0;
      hrx_hal_cmdbuf_t* active_pf_cmd = select_pf_cmd_for_chunk(chunk, log_fp);
      if (active_pf_cmd) {
        if (hrx_hal_cmdbuf_execute(rt, active_pf_cmd, &u, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [DT-PF] pf_full_cmd exec (emb): %s\n", err);
          std::exit(1);
        }
        gpu_us_total += u;
      } else {
        gpu_us_total += exec_staged_pipeline(pf_prefix_cmd, pf_staging_layer_cmds, pf_staging_layer_cmds_s1, nullptr, "DT-PF-EMB");
      }
      off += chunk;
    }

    double hu = 0.0;
    if (hrx_hal_cmdbuf_execute(rt, pf_head_cmd, &hu, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT-PF] pf_head_cmd exec (emb): %s\n", err);
      std::exit(1);
    }
    gpu_us_total += hu;
    if (out_gpu_us) *out_gpu_us = gpu_us_total;

    int32_t out_id = 0;
    if (hrx_hal_buffer_download(rt, b_out_id, &out_id, sizeof(out_id), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DT-PF] download b_out_id (emb): %s\n", err);
      std::exit(1);
    }
    return out_id;
  }
};

}  // namespace strata::dt
