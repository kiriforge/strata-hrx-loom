#pragma once
// Strata HRX-Loom v0.3.0 Phase 5: AMD Streaming GPU Vision (mmproj) Engine
// - Parses llama.cpp-compatible multimodal projector (mmproj) GGUF files
// - Zero-dependency image loader (PPM P6, uncompressed 24/32-bit BMP, raw RGB)
//   with bilinear resize, CLIP/SigLIP normalization, and GGUF patchify
// - Zero-VRAM-Steal streaming ViT execution on AMD GPU via kernels/vision_ops.loom:
//   uploads 1 ViT block at a time, runs LayerNorm/GEMM(F32/F16/Q8_0)/Bidir-MHA/GELU,
//   downloads projected [n_tokens, llm_dim] FP32 embeddings, and immediately frees
//   100% of Vision VRAM buffers & kernels before LLM prefill/decode begins.

#include "hrx_hal_runtime.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::vision {

// ============================================================================
// Minimal GGUF Reader for mmproj Files
// ============================================================================
struct GgufTensorInfo {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t type = 0;  // 0=F32, 1=F16, 8=Q8_0
  uint64_t offset = 0;

  uint64_t nelements() const {
    if (dims.empty()) return 0;
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    return n;
  }

  uint64_t nbytes() const {
    uint64_t n = nelements();
    if (type == 0) return n * 4;
    if (type == 1 || type == 30) return n * 2;
    if (type == 2) return (n / 32) * 18;
    if (type == 8) return (n / 32) * 34;
    if (type == 12) return (n / 256) * 144;
    if (type == 13) return (n / 256) * 176;
    if (type == 14) return (n / 256) * 210;
    return 0;
  }
};

struct VisionConfig {
  uint32_t image_size = 336;
  uint32_t patch_size = 14;
  uint32_t n_embd = 0;
  uint32_t n_ff = 0;
  uint32_t n_layer = 0;
  uint32_t n_head = 0;
  uint32_t head_dim = 0;
  uint32_t proj_dim = 0;
  float norm_eps = 1e-5f;
  std::string projector_type = "mlp";
  std::array<float, 3> image_mean = {0.48145466f, 0.4578275f, 0.40821073f};
  std::array<float, 3> image_std  = {0.26862954f, 0.26130258f, 0.27577711f};
  bool has_class_embd = false;
  bool has_pre_ln = false;
  bool has_post_ln = false;
  bool use_gelu = true;           // true = tanh-GELU, false = QuickGELU (OpenAI CLIP)
  bool use_rmsnorm = false;       // true = RMSNorm (Qwen2.5-VL / Qwen3-VL ViT), false = LayerNorm
  bool use_swiglu = false;        // true = SwiGLU FFN (ffn_gate + ffn_up -> swiglu -> ffn_down)
  bool use_2d_rope = false;       // true = 2D Vision RoPE on Q/K (Qwen2.5-VL / Qwen3-VL / Pixtral)
  float rope_theta = 10000.0f;
  uint32_t spatial_merge_size = 1; // 2 = 2x2 pixel-shuffle merge (Qwen2.5-VL / Gemma 3/4 / SigLIP-2)

  uint32_t grid_size() const {
    return (patch_size > 0) ? (image_size / patch_size) : 0;
  }
  uint32_t num_patches() const {
    uint32_t g = grid_size();
    return g * g;
  }
  uint32_t num_tokens() const {
    return num_patches() + (has_class_embd ? 1u : 0u);
  }
  uint32_t patch_dim() const {
    return 3u * patch_size * patch_size;
  }
  uint32_t merged_tokens() const {
    uint32_t g = grid_size();
    if (spatial_merge_size == 2 && g >= 2 && (g % 2u) == 0) {
      return (g / 2u) * (g / 2u);
    }
    return num_tokens();
  }
  uint32_t proj_in_dim() const {
    return (spatial_merge_size == 2) ? (4u * n_embd) : n_embd;
  }
};

inline int seek64(FILE* fp, uint64_t off) {
#ifdef _WIN32
  return _fseeki64(fp, static_cast<int64_t>(off), SEEK_SET);
#else
  return fseeko(fp, static_cast<off_t>(off), SEEK_SET);
#endif
}

inline uint64_t tell64(FILE* fp) {
#ifdef _WIN32
  return static_cast<uint64_t>(_ftelli64(fp));
#else
  return static_cast<uint64_t>(ftello(fp));
#endif
}

template <typename T>
inline bool read_pod(FILE* fp, T& out) {
  return std::fread(&out, sizeof(T), 1, fp) == 1;
}

inline bool read_gguf_str(FILE* fp, std::string& out) {
  uint64_t len = 0;
  if (!read_pod(fp, len)) return false;
  if (len > (1ULL << 26)) return false;
  out.resize(static_cast<size_t>(len));
  if (len > 0 && std::fread(out.data(), 1, static_cast<size_t>(len), fp) != static_cast<size_t>(len)) {
    return false;
  }
  return true;
}

inline bool skip_gguf_val(FILE* fp, uint32_t vtype, int depth = 0) {
  if (depth > 8) return false;
  switch (vtype) {
    case 0: case 1: case 7: { uint8_t v; return read_pod(fp, v); }
    case 2: case 3: { uint16_t v; return read_pod(fp, v); }
    case 4: case 5: case 6: { uint32_t v; return read_pod(fp, v); }
    case 10: case 11: case 12: { uint64_t v; return read_pod(fp, v); }
    case 8: { std::string s; return read_gguf_str(fp, s); }
    case 9: {
      uint32_t elem_t = 0;
      uint64_t n = 0;
      if (!read_pod(fp, elem_t) || !read_pod(fp, n)) return false;
      if (elem_t == 9 && depth >= 7) return false;
      if (n > (1ULL << 26)) return false;
      for (uint64_t i = 0; i < n; ++i) {
        if (!skip_gguf_val(fp, elem_t, depth + 1)) return false;
      }
      return true;
    }
    default: return false;
  }
}

inline bool read_gguf_u32_any(FILE* fp, uint32_t vtype, uint32_t& out) {
  if (vtype == 4) { uint32_t v; if (!read_pod(fp, v)) return false; out = v; return true; }
  if (vtype == 5) { int32_t v; if (!read_pod(fp, v)) return false; out = static_cast<uint32_t>(v); return true; }
  if (vtype == 10) { uint64_t v; if (!read_pod(fp, v)) return false; out = static_cast<uint32_t>(v); return true; }
  if (vtype == 11) { int64_t v; if (!read_pod(fp, v)) return false; out = static_cast<uint32_t>(v); return true; }
  return skip_gguf_val(fp, vtype);
}

inline bool read_gguf_f32_any(FILE* fp, uint32_t vtype, float& out) {
  if (vtype == 6) { float v; if (!read_pod(fp, v)) return false; out = v; return true; }
  if (vtype == 12) { double v; if (!read_pod(fp, v)) return false; out = static_cast<float>(v); return true; }
  return skip_gguf_val(fp, vtype);
}

inline bool read_gguf_f32_array3(FILE* fp, uint32_t vtype, std::array<float, 3>& out) {
  if (vtype != 9) return skip_gguf_val(fp, vtype);
  uint32_t elem_t = 0;
  uint64_t n = 0;
  if (!read_pod(fp, elem_t) || !read_pod(fp, n)) return false;
  for (uint64_t i = 0; i < n; ++i) {
    float v = 0.0f;
    if (elem_t == 6) {
      if (!read_pod(fp, v)) return false;
    } else if (elem_t == 12) {
      double d = 0.0;
      if (!read_pod(fp, d)) return false;
      v = static_cast<float>(d);
    } else {
      if (!skip_gguf_val(fp, elem_t)) return false;
    }
    if (i < 3) out[static_cast<size_t>(i)] = v;
  }
  return true;
}

inline float f16_to_f32(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  uint32_t exp  = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline void vis_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

// Dequantizes GGML vision tensor bytes (F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K) into FP32.
inline bool dequant_vision_tensor_to_f32(const uint8_t* raw, uint32_t type, size_t n_elems, std::vector<float>& out) {
  out.resize(n_elems);
  if (type == 0) {
    std::memcpy(out.data(), raw, n_elems * sizeof(float));
    return true;
  }
  if (type == 1) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(raw);
    for (size_t i = 0; i < n_elems; ++i) out[i] = f16_to_f32(h[i]);
    return true;
  }
  if (type == 30) { // BF16
    const uint16_t* h = reinterpret_cast<const uint16_t*>(raw);
    for (size_t i = 0; i < n_elems; ++i) out[i] = bf16_to_f32(h[i]);
    return true;
  }
  if (type == 2) { // Q4_0 (18 B / 32)
    if (n_elems % 32 != 0) return false;
    size_t nblk = n_elems / 32;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = raw + b * 18;
      uint16_t dh = 0;
      std::memcpy(&dh, blk, 2);
      float d = f16_to_f32(dh);
      float* y = out.data() + b * 32;
      for (int i = 0; i < 16; ++i) {
        uint8_t q = blk[2 + i];
        y[i]      = d * static_cast<float>(static_cast<int>(q & 0xF) - 8);
        y[i + 16] = d * static_cast<float>(static_cast<int>(q >> 4) - 8);
      }
    }
    return true;
  }
  if (type == 8) { // Q8_0 (34 B / 32)
    if (n_elems % 32 != 0) return false;
    size_t nblk = n_elems / 32;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = raw + b * 34;
      uint16_t dh = 0;
      std::memcpy(&dh, blk, 2);
      float d = f16_to_f32(dh);
      const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
      float* y = out.data() + b * 32;
      for (int i = 0; i < 32; ++i) y[i] = d * static_cast<float>(qs[i]);
    }
    return true;
  }
  if (type == 12) { // Q4_K (144 B / 256)
    if (n_elems % 256 != 0) return false;
    size_t nblk = n_elems / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = raw + b * 144;
      uint16_t dh = 0, dmh = 0;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&dmh, blk + 2, 2);
      float d = f16_to_f32(dh);
      float dmin = f16_to_f32(dmh);
      const uint8_t* sc_ptr = blk + 4;
      const uint8_t* qs = blk + 16;
      float* y = out.data() + b * 256;
      int is = 0;
      for (int j = 0; j < 256; j += 64) {
        uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
        vis_get_scale_min_k4(is + 0, sc_ptr, sc1, m1);
        vis_get_scale_min_k4(is + 1, sc_ptr, sc2, m2);
        float d1 = d * static_cast<float>(sc1), mm1 = dmin * static_cast<float>(m1);
        float d2 = d * static_cast<float>(sc2), mm2 = dmin * static_cast<float>(m2);
        for (int l = 0; l < 32; ++l) y[j + l]      = d1 * static_cast<float>(qs[l] & 0xF) - mm1;
        for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * static_cast<float>(qs[l] >> 4) - mm2;
        qs += 32;
        is += 2;
      }
    }
    return true;
  }
  if (type == 13) { // Q5_K (176 B / 256)
    if (n_elems % 256 != 0) return false;
    size_t nblk = n_elems / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = raw + b * 176;
      uint16_t dh = 0, dmh = 0;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&dmh, blk + 2, 2);
      float d = f16_to_f32(dh);
      float dmin = f16_to_f32(dmh);
      const uint8_t* sc_ptr = blk + 4;
      const uint8_t* qh = blk + 16;
      const uint8_t* ql = blk + 48;
      float* y = out.data() + b * 256;
      int is = 0;
      uint8_t u1 = 1, u2 = 2;
      for (int j = 0; j < 256; j += 64) {
        uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
        vis_get_scale_min_k4(is + 0, sc_ptr, sc1, m1);
        vis_get_scale_min_k4(is + 1, sc_ptr, sc2, m2);
        float d1 = d * static_cast<float>(sc1), mm1 = dmin * static_cast<float>(m1);
        float d2 = d * static_cast<float>(sc2), mm2 = dmin * static_cast<float>(m2);
        for (int l = 0; l < 32; ++l) {
          y[j + l]      = d1 * static_cast<float>((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mm1;
          y[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - mm2;
        }
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
      }
    }
    return true;
  }
  if (type == 14) { // Q6_K (210 B / 256)
    if (n_elems % 256 != 0) return false;
    size_t nblk = n_elems / 256;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* blk = raw + b * 210;
      const uint8_t* ql = blk;
      const uint8_t* qh = blk + 128;
      const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
      uint16_t dh = 0;
      std::memcpy(&dh, blk + 208, 2);
      float d = f16_to_f32(dh);
      float* y = out.data() + b * 256;
      for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
          int is = l / 16;
          int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF)  | (((qh[l] >> 0) & 3) << 4)) - 32;
          int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
          int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
          int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
          y[l + 0]  = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
          y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
          y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
          y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        y += 128; ql += 64; qh += 32; sc += 8;
      }
    }
    return true;
  }
  return false;
}

// ============================================================================
// Zero-Dependency Image Loader (PPM P6, 24/32-bit BMP, Raw RGB) & Preprocessor
// ============================================================================
struct ImageRGB {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<uint8_t> rgb;  // H * W * 3, RGB uint8
};

inline bool parse_ppm_p6_bytes(const uint8_t* data, size_t len, ImageRGB& out, std::string& err) {
  if (len < 3 || data[0] != 'P' || data[1] != '6') {
    err = "Not a P6 PPM image";
    return false;
  }
  size_t pos = 2;
  auto next_token = [&](std::string& tok) -> bool {
    tok.clear();
    while (pos < len) {
      uint8_t c = data[pos];
      if (c == '#') {
        while (pos < len && data[pos] != '\n') ++pos;
      } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos;
      } else {
        break;
      }
    }
    while (pos < len) {
      uint8_t c = data[pos];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '#') break;
      tok.push_back(static_cast<char>(c));
      ++pos;
    }
    return !tok.empty();
  };
  std::string sw, sh, smax;
  if (!next_token(sw) || !next_token(sh) || !next_token(smax)) {
    err = "Truncated PPM header";
    return false;
  }
  if (pos >= len) {
    err = "Missing PPM pixel data";
    return false;
  }
  // Skip single whitespace character after maxval
  ++pos;
  constexpr uint64_t kMaxImgDim = 16384ULL;
  constexpr uint64_t kMaxImgPixels = 64ULL * 1024ULL * 1024ULL;
  char* ew = nullptr; char* eh = nullptr; char* em = nullptr;
  unsigned long long wu = std::strtoull(sw.c_str(), &ew, 10);
  unsigned long long hu = std::strtoull(sh.c_str(), &eh, 10);
  unsigned long long mvu = std::strtoull(smax.c_str(), &em, 10);
  if ((ew && *ew != '\0') || (eh && *eh != '\0') || (em && *em != '\0') ||
      wu == 0 || hu == 0 || wu > kMaxImgDim || hu > kMaxImgDim ||
      wu > (kMaxImgPixels / hu) || mvu == 0 || mvu > 255ULL) {
    err = "Unsupported or oversized PPM dimensions/maxval";
    return false;
  }
  uint32_t w = static_cast<uint32_t>(wu);
  uint32_t h = static_cast<uint32_t>(hu);
  size_t need = static_cast<size_t>(wu * hu * 3ULL);
  if (need > len || pos > len - need) {
    err = "Truncated PPM pixel payload";
    return false;
  }
  out.width = w;
  out.height = h;
  out.rgb.assign(data + pos, data + pos + need);
  return true;
}

inline bool parse_bmp_bytes(const uint8_t* data, size_t len, ImageRGB& out, std::string& err) {
  if (len < 54 || data[0] != 'B' || data[1] != 'M') {
    err = "Not a BMP image";
    return false;
  }
  auto rd_u16 = [&](size_t o) -> uint16_t {
    return static_cast<uint16_t>(data[o] | (static_cast<uint16_t>(data[o + 1]) << 8));
  };
  auto rd_u32 = [&](size_t o) -> uint32_t {
    return static_cast<uint32_t>(data[o]) |
           (static_cast<uint32_t>(data[o + 1]) << 8) |
           (static_cast<uint32_t>(data[o + 2]) << 16) |
           (static_cast<uint32_t>(data[o + 3]) << 24);
  };
  uint32_t pix_off = rd_u32(10);
  int32_t w = static_cast<int32_t>(rd_u32(18));
  int32_t h_signed = static_cast<int32_t>(rd_u32(22));
  uint16_t bpp = rd_u16(28);
  uint32_t comp = rd_u32(30);
  if (w <= 0 || h_signed == 0 || h_signed == INT32_MIN || (bpp != 24 && bpp != 32) || (comp != 0 && comp != 3)) {
    err = "Unsupported BMP format (only uncompressed 24/32-bit supported)";
    return false;
  }
  bool top_down = (h_signed < 0);
  uint32_t h = static_cast<uint32_t>(top_down ? -h_signed : h_signed);
  uint32_t uw = static_cast<uint32_t>(w);
  constexpr uint64_t kMaxBmpDim = 16384ULL;
  constexpr uint64_t kMaxBmpPixels = 64ULL * 1024ULL * 1024ULL;
  if (uw > kMaxBmpDim || h > kMaxBmpDim || static_cast<uint64_t>(uw) > (kMaxBmpPixels / static_cast<uint64_t>(h))) {
    err = "BMP image dimensions exceed safe limits (max 16384x16384, 64 MP)";
    return false;
  }
  size_t bpp_bytes = bpp / 8u;
  size_t row_stride = ((static_cast<size_t>(uw) * bpp_bytes) + 3u) & ~static_cast<size_t>(3u);
  size_t payload_bytes = row_stride * static_cast<size_t>(h);
  if (payload_bytes > len || static_cast<size_t>(pix_off) > len - payload_bytes) {
    err = "Truncated BMP pixel payload";
    return false;
  }
  out.width = uw;
  out.height = h;
  out.rgb.resize(static_cast<size_t>(uw) * static_cast<size_t>(h) * 3u);
  for (uint32_t y = 0; y < h; ++y) {
    uint32_t src_y = top_down ? y : (h - 1u - y);
    const uint8_t* src_row = data + pix_off + static_cast<size_t>(src_y) * row_stride;
    uint8_t* dst_row = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(uw) * 3u;
    for (uint32_t x = 0; x < uw; ++x) {
      const uint8_t* sp = src_row + static_cast<size_t>(x) * bpp_bytes;
      dst_row[x * 3u + 0u] = sp[2];  // R
      dst_row[x * 3u + 1u] = sp[1];  // G
      dst_row[x * 3u + 2u] = sp[0];  // B
    }
  }
  return true;
}

inline bool decode_base64(const std::string& b64, std::vector<uint8_t>& out) {
  out.clear();
  out.reserve((b64.size() * 3u) / 4u);
  int val = 0;
  int valb = -8;
  for (unsigned char c : b64) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    if (c == '=') break;
    int d = -1;
    if (c >= 'A' && c <= 'Z') d = c - 'A';
    else if (c >= 'a' && c <= 'z') d = c - 'a' + 26;
    else if (c >= '0' && c <= '9') d = c - '0' + 52;
    else if (c == '+') d = 62;
    else if (c == '/') d = 63;
    else return false;
    val = (val << 6) + d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return !out.empty();
}


// Minimal RFC 1951 DEFLATE decompressor + 8-bit PNG decoder (zero external dependencies).
// Supports non-interlaced 8-bit PNG color types: 0 (Gray), 2 (RGB), 3 (Palette), 4 (GrayA), 6 (RGBA),
// all 5 PNG scanline filters (None/Sub/Up/Average/Paeth), and stored/fixed/dynamic DEFLATE blocks.
namespace detail {

struct BitReader {
  const uint8_t* data = nullptr;
  size_t len = 0;
  size_t byte_pos = 0;
  uint32_t bit_buf = 0;
  int bit_cnt = 0;

  bool ensure(int n) {
    while (bit_cnt < n) {
      if (byte_pos >= len) return false;
      bit_buf |= static_cast<uint32_t>(data[byte_pos++]) << bit_cnt;
      bit_cnt += 8;
    }
    return true;
  }

  bool read_bits(int n, uint32_t& out) {
    if (n == 0) { out = 0; return true; }
    if (!ensure(n)) return false;
    out = bit_buf & ((1u << n) - 1u);
    bit_buf >>= n;
    bit_cnt -= n;
    return true;
  }

  void align_byte() {
    int drop = bit_cnt & 7;
    bit_buf >>= drop;
    bit_cnt -= drop;
  }

  bool read_bytes(uint8_t* dst, size_t n) {
    align_byte();
    while (n > 0 && bit_cnt >= 8) {
      *dst++ = static_cast<uint8_t>(bit_buf & 0xFFu);
      bit_buf >>= 8;
      bit_cnt -= 8;
      --n;
    }
    if (byte_pos + n > len) return false;
    if (n > 0) {
      std::memcpy(dst, data + byte_pos, n);
      byte_pos += n;
    }
    return true;
  }
};

struct HuffTable {
  static constexpr int kMaxBits = 15;
  int count[kMaxBits + 1] = {};
  std::vector<uint16_t> symbols;

  bool build(const uint8_t* lengths, int num_syms) {
    std::memset(count, 0, sizeof(count));
    for (int i = 0; i < num_syms; ++i) {
      if (lengths[i] > kMaxBits) return false;
      count[lengths[i]]++;
    }
    count[0] = 0;
    int offs[kMaxBits + 1] = {};
    int total = 0;
    for (int b = 1; b <= kMaxBits; ++b) {
      offs[b] = total;
      total += count[b];
    }
    symbols.assign(static_cast<size_t>(total), 0);
    for (int i = 0; i < num_syms; ++i) {
      if (lengths[i] != 0) {
        symbols[static_cast<size_t>(offs[lengths[i]]++)] = static_cast<uint16_t>(i);
      }
    }
    return true;
  }

  bool decode(BitReader& br, uint16_t& sym) const {
    int code = 0;
    int first = 0;
    int index = 0;
    for (int len = 1; len <= kMaxBits; ++len) {
      uint32_t bit = 0;
      if (!br.read_bits(1, bit)) return false;
      code = (code << 1) | static_cast<int>(bit);
      int cnt = count[len];
      if (code - cnt < first) {
        sym = symbols[static_cast<size_t>(index + (code - first))];
        return true;
      }
      index += cnt;
      first = (first + cnt) << 1;
    }
    return false;
  }
};

inline bool zlib_inflate(const uint8_t* data, size_t len, std::vector<uint8_t>& out, size_t max_out) {
  if (len < 6) return false;
  uint8_t cmf = data[0], flg = data[1];
  if ((cmf & 0x0Fu) != 8u || (((static_cast<uint32_t>(cmf) << 8) | flg) % 31u) != 0u) return false;
  size_t off = (flg & 0x20u) ? 6u : 2u;
  if (off >= len) return false;

  BitReader br{data + off, len - off, 0, 0, 0};
  out.clear();

  static const uint16_t kLenBase[29] = {
      3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
      35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static const uint8_t kLenExtra[29] = {
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
      3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  static const uint16_t kDistBase[30] = {
      1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
      257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
  static const uint8_t kDistExtra[30] = {
      0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
      7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
  static const uint8_t kClOrder[19] = {
      16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

  uint32_t bfinal = 0;
  do {
    uint32_t btype = 0;
    if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) return false;
    if (btype == 0) {
      uint8_t hdr[4] = {};
      if (!br.read_bytes(hdr, 4)) return false;
      uint16_t blen = static_cast<uint16_t>(hdr[0] | (static_cast<uint16_t>(hdr[1]) << 8));
      uint16_t nlen = static_cast<uint16_t>(hdr[2] | (static_cast<uint16_t>(hdr[3]) << 8));
      if (static_cast<uint16_t>(blen ^ 0xFFFFu) != nlen) return false;
      if (out.size() + blen > max_out) return false;
      size_t cur = out.size();
      out.resize(cur + blen);
      if (blen > 0 && !br.read_bytes(out.data() + cur, blen)) return false;
    } else if (btype == 1 || btype == 2) {
      HuffTable lit_tbl, dist_tbl;
      if (btype == 1) {
        uint8_t ll[288] = {};
        for (int i = 0; i <= 143; ++i) ll[i] = 8;
        for (int i = 144; i <= 255; ++i) ll[i] = 9;
        for (int i = 256; i <= 279; ++i) ll[i] = 7;
        for (int i = 280; i <= 287; ++i) ll[i] = 8;
        uint8_t dl[32];
        std::memset(dl, 5, sizeof(dl));
        if (!lit_tbl.build(ll, 288) || !dist_tbl.build(dl, 32)) return false;
      } else {
        uint32_t hlit = 0, hdist = 0, hclen = 0;
        if (!br.read_bits(5, hlit) || !br.read_bits(5, hdist) || !br.read_bits(4, hclen)) return false;
        int n_lit = static_cast<int>(hlit) + 257;
        int n_dist = static_cast<int>(hdist) + 1;
        int n_cl = static_cast<int>(hclen) + 4;
        if (n_lit > 286 || n_dist > 30) return false;
        uint8_t cl_lens[19] = {};
        for (int i = 0; i < n_cl; ++i) {
          uint32_t v = 0;
          if (!br.read_bits(3, v)) return false;
          cl_lens[kClOrder[i]] = static_cast<uint8_t>(v);
        }
        HuffTable cl_tbl;
        if (!cl_tbl.build(cl_lens, 19)) return false;
        std::vector<uint8_t> all_lens(static_cast<size_t>(n_lit + n_dist), 0);
        int idx = 0;
        while (idx < n_lit + n_dist) {
          uint16_t sym = 0;
          if (!cl_tbl.decode(br, sym)) return false;
          if (sym < 16) {
            all_lens[static_cast<size_t>(idx++)] = static_cast<uint8_t>(sym);
          } else if (sym == 16) {
            if (idx == 0) return false;
            uint32_t rep = 0;
            if (!br.read_bits(2, rep)) return false;
            int cnt = static_cast<int>(rep) + 3;
            uint8_t prev = all_lens[static_cast<size_t>(idx - 1)];
            if (idx + cnt > n_lit + n_dist) return false;
            for (int r = 0; r < cnt; ++r) all_lens[static_cast<size_t>(idx++)] = prev;
          } else if (sym == 17) {
            uint32_t rep = 0;
            if (!br.read_bits(3, rep)) return false;
            int cnt = static_cast<int>(rep) + 3;
            if (idx + cnt > n_lit + n_dist) return false;
            for (int r = 0; r < cnt; ++r) all_lens[static_cast<size_t>(idx++)] = 0;
          } else if (sym == 18) {
            uint32_t rep = 0;
            if (!br.read_bits(7, rep)) return false;
            int cnt = static_cast<int>(rep) + 11;
            if (idx + cnt > n_lit + n_dist) return false;
            for (int r = 0; r < cnt; ++r) all_lens[static_cast<size_t>(idx++)] = 0;
          } else {
            return false;
          }
        }
        if (!lit_tbl.build(all_lens.data(), n_lit) ||
            !dist_tbl.build(all_lens.data() + n_lit, n_dist)) return false;
      }

      for (;;) {
        uint16_t sym = 0;
        if (!lit_tbl.decode(br, sym)) return false;
        if (sym < 256) {
          if (out.size() >= max_out) return false;
          out.push_back(static_cast<uint8_t>(sym));
        } else if (sym == 256) {
          break;
        } else {
          int li = static_cast<int>(sym) - 257;
          if (li < 0 || li >= 29) return false;
          uint32_t lex = 0;
          if (!br.read_bits(kLenExtra[li], lex)) return false;
          size_t mlen = static_cast<size_t>(kLenBase[li]) + lex;
          uint16_t dsym = 0;
          if (!dist_tbl.decode(br, dsym) || dsym >= 30) return false;
          uint32_t dex = 0;
          if (!br.read_bits(kDistExtra[dsym], dex)) return false;
          size_t dist = static_cast<size_t>(kDistBase[dsym]) + dex;
          if (dist == 0 || dist > out.size() || out.size() + mlen > max_out) return false;
          for (size_t k = 0; k < mlen; ++k) {
            out.push_back(out[out.size() - dist]);
          }
        }
      }
    } else {
      return false;
    }
  } while (!bfinal);
  return true;
}

inline uint8_t paeth_pred(int a, int b, int c) {
  int p = a + b - c;
  int pa = std::abs(p - a);
  int pb = std::abs(p - b);
  int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
  if (pb <= pc) return static_cast<uint8_t>(b);
  return static_cast<uint8_t>(c);
}

}  // namespace detail

inline bool parse_png_bytes(const uint8_t* data, size_t len, ImageRGB& out, std::string& err) {
  static const uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  if (len < 33 || std::memcmp(data, kSig, 8) != 0) {
    err = "Not a PNG image";
    return false;
  }
  auto rd_be32 = [&](size_t o) -> uint32_t {
    return (static_cast<uint32_t>(data[o]) << 24) |
           (static_cast<uint32_t>(data[o + 1]) << 16) |
           (static_cast<uint32_t>(data[o + 2]) << 8) |
           static_cast<uint32_t>(data[o + 3]);
  };
  uint32_t w = 0, h = 0;
  uint8_t bit_depth = 0, color_type = 0, comp = 0, flt = 0, interlace = 0;
  bool got_ihdr = false;
  std::vector<uint8_t> idat;
  std::vector<uint8_t> plte;

  size_t pos = 8;
  while (pos + 12 <= len) {
    uint32_t clen = rd_be32(pos);
    const char* ctype = reinterpret_cast<const char*>(data + pos + 4);
    if (pos + 12u + static_cast<size_t>(clen) > len) {
      err = "Truncated PNG chunk";
      return false;
    }
    const uint8_t* cdata = data + pos + 8;
    if (std::memcmp(ctype, "IHDR", 4) == 0 && clen >= 13) {
      w = rd_be32(pos + 8);
      h = rd_be32(pos + 12);
      bit_depth = cdata[8];
      color_type = cdata[9];
      comp = cdata[10];
      flt = cdata[11];
      interlace = cdata[12];
      got_ihdr = true;
    } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
      plte.assign(cdata, cdata + clen);
    } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
      idat.insert(idat.end(), cdata, cdata + clen);
    } else if (std::memcmp(ctype, "IEND", 4) == 0) {
      break;
    }
    pos += 12u + static_cast<size_t>(clen);
  }
  constexpr uint64_t kMaxPngPixels = 64ULL * 1024ULL * 1024ULL;
  if (!got_ihdr || w == 0 || h == 0 || w > 16384 || h > 16384 ||
      static_cast<uint64_t>(w) > (kMaxPngPixels / static_cast<uint64_t>(h)) ||
      (bit_depth != 8 && bit_depth != 16) || comp != 0 || flt != 0 || interlace != 0 ||
      (bit_depth == 16 && color_type == 3)) {
    err = "Unsupported or oversized PNG header (max 16384x16384, 64 MP, non-interlaced 8/16-bit)";
    return false;
  }
  const uint32_t cs = (bit_depth == 16) ? 2u : 1u;
  uint32_t ch = 0;
  if (color_type == 0 || color_type == 3) ch = 1;
  else if (color_type == 4) ch = 2;
  else if (color_type == 2) ch = 3;
  else if (color_type == 6) ch = 4;
  else {
    err = "Unsupported PNG color type";
    return false;
  }
  const uint32_t bpp = ch * cs;
  if (color_type == 3 && plte.size() < 3) {
    err = "PNG palette missing PLTE chunk";
    return false;
  }

  const size_t stride = static_cast<size_t>(w) * bpp;
  const size_t expected_raw = static_cast<size_t>(h) * (stride + 1u);
  std::vector<uint8_t> raw;
  if (!detail::zlib_inflate(idat.data(), idat.size(), raw, expected_raw + 64u) ||
      raw.size() < expected_raw) {
    err = "Failed to inflate PNG IDAT stream";
    return false;
  }

  std::vector<uint8_t> recon(static_cast<size_t>(h) * stride, 0);
  for (uint32_t y = 0; y < h; ++y) {
    const uint8_t* src_row = raw.data() + static_cast<size_t>(y) * (stride + 1u);
    uint8_t ftype = src_row[0];
    const uint8_t* in_p = src_row + 1;
    uint8_t* cur = recon.data() + static_cast<size_t>(y) * stride;
    const uint8_t* prev = (y > 0) ? (recon.data() + static_cast<size_t>(y - 1u) * stride) : nullptr;
    for (size_t i = 0; i < stride; ++i) {
      int a = (i >= bpp) ? cur[i - bpp] : 0;
      int b = prev ? prev[i] : 0;
      int c = (prev && i >= bpp) ? prev[i - bpp] : 0;
      int v = in_p[i];
      if (ftype == 0) cur[i] = static_cast<uint8_t>(v);
      else if (ftype == 1) cur[i] = static_cast<uint8_t>((v + a) & 0xFF);
      else if (ftype == 2) cur[i] = static_cast<uint8_t>((v + b) & 0xFF);
      else if (ftype == 3) cur[i] = static_cast<uint8_t>((v + ((a + b) >> 1)) & 0xFF);
      else if (ftype == 4) cur[i] = static_cast<uint8_t>((v + detail::paeth_pred(a, b, c)) & 0xFF);
      else { err = "Invalid PNG scanline filter"; return false; }
    }
  }

  out.width = w;
  out.height = h;
  out.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
  for (uint32_t y = 0; y < h; ++y) {
    const uint8_t* sp = recon.data() + static_cast<size_t>(y) * stride;
    uint8_t* dp = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
    for (uint32_t x = 0; x < w; ++x) {
      if (color_type == 2) {
        dp[x * 3 + 0] = sp[(x * 3 + 0) * cs];
        dp[x * 3 + 1] = sp[(x * 3 + 1) * cs];
        dp[x * 3 + 2] = sp[(x * 3 + 2) * cs];
      } else if (color_type == 6) {
        dp[x * 3 + 0] = sp[(x * 4 + 0) * cs];
        dp[x * 3 + 1] = sp[(x * 4 + 1) * cs];
        dp[x * 3 + 2] = sp[(x * 4 + 2) * cs];
      } else if (color_type == 0) {
        uint8_t g = sp[x * cs];
        dp[x * 3 + 0] = g; dp[x * 3 + 1] = g; dp[x * 3 + 2] = g;
      } else if (color_type == 4) {
        uint8_t g = sp[(x * 2) * cs];
        dp[x * 3 + 0] = g; dp[x * 3 + 1] = g; dp[x * 3 + 2] = g;
      } else {
        size_t pi = static_cast<size_t>(sp[x]) * 3u;
        if (pi + 2 < plte.size()) {
          dp[x * 3 + 0] = plte[pi + 0];
          dp[x * 3 + 1] = plte[pi + 1];
          dp[x * 3 + 2] = plte[pi + 2];
        } else {
          dp[x * 3 + 0] = dp[x * 3 + 1] = dp[x * 3 + 2] = 0;
        }
      }
    }
  }
  return true;
}


namespace detail {

static constexpr uint8_t kJpegZigZag[64] = {
   0,  1,  8, 16,  9,  2,  3, 10,
  17, 24, 32, 25, 18, 11,  4,  5,
  12, 19, 26, 33, 40, 48, 41, 34,
  27, 20, 13,  6,  7, 14, 21, 28,
  35, 42, 49, 56, 57, 50, 43, 36,
  29, 22, 15, 23, 30, 37, 44, 51,
  58, 59, 52, 45, 38, 31, 39, 46,
  53, 60, 61, 54, 47, 55, 62, 63
};

struct JpegHuff {
  bool valid = false;
  int32_t mincode[17] = {};
  int32_t maxcode[17] = {};
  int32_t valptr[17] = {};
  uint8_t syms[256] = {};

  bool build(const uint8_t counts[16], const uint8_t* values, size_t nvals) {
    if (nvals > 256) return false;
    std::memcpy(syms, values, nvals);
    int32_t code = 0;
    size_t k = 0;
    for (int bits = 1; bits <= 16; ++bits) {
      if (counts[bits - 1] == 0) {
        mincode[bits] = 0;
        maxcode[bits] = -1;
        valptr[bits] = 0;
      } else {
        valptr[bits] = static_cast<int32_t>(k);
        mincode[bits] = code;
        code += counts[bits - 1];
        maxcode[bits] = code - 1;
        k += counts[bits - 1];
        if (k > nvals) return false;
      }
      code <<= 1;
    }
    valid = true;
    return true;
  }
};

struct JpegBits {
  const uint8_t* data = nullptr;
  size_t len = 0;
  size_t pos = 0;
  uint32_t buf = 0;
  int nbits = 0;
  bool eof = false;

  void reset_bits() { buf = 0; nbits = 0; }

  bool next_byte(uint8_t& b) {
    if (pos >= len) { eof = true; return false; }
    b = data[pos++];
    if (b == 0xFF) {
      if (pos >= len) { eof = true; return false; }
      uint8_t nx = data[pos];
      if (nx == 0x00) {
        ++pos; // stuffed 0xFF byte
      } else if (nx >= 0xD0 && nx <= 0xD7) {
        // Restart marker encountered unexpectedly; rewind before 0xFF
        --pos;
        eof = true;
        return false;
      } else {
        // Other marker (e.g. EOI)
        --pos;
        eof = true;
        return false;
      }
    }
    return true;
  }

  bool get_bit(int& bit) {
    if (nbits == 0) {
      uint8_t b = 0;
      if (!next_byte(b)) return false;
      buf = b;
      nbits = 8;
    }
    --nbits;
    bit = static_cast<int>((buf >> nbits) & 1u);
    return true;
  }

  bool get_bits(int n, int32_t& out) {
    out = 0;
    for (int i = 0; i < n; ++i) {
      int b = 0;
      if (!get_bit(b)) return false;
      out = (out << 1) | b;
    }
    return true;
  }

  bool decode_huff(const JpegHuff& h, uint8_t& sym) {
    if (!h.valid) return false;
    int32_t code = 0;
    for (int bits = 1; bits <= 16; ++bits) {
      int b = 0;
      if (!get_bit(b)) return false;
      code = (code << 1) | b;
      if (code <= h.maxcode[bits]) {
        int32_t idx = h.valptr[bits] + (code - h.mincode[bits]);
        if (idx < 0 || idx >= 256) return false;
        sym = h.syms[idx];
        return true;
      }
    }
    return false;
  }

  static int32_t extend_sign(int32_t v, int bits) {
    if (bits <= 0) return 0;
    int32_t vt = 1 << (bits - 1);
    return (v < vt) ? (v - ((1 << bits) - 1)) : v;
  }
};

inline uint8_t jpeg_clamp_u8(float v) {
  int iv = static_cast<int>(std::lround(v));
  if (iv < 0) return 0;
  if (iv > 255) return 255;
  return static_cast<uint8_t>(iv);
}

inline void jpeg_idct_8x8(const int32_t coeff[64], uint8_t out[64]) {
  static float cos_tbl[8][8];
  static bool init = false;
  if (!init) {
    constexpr double kPi = 3.14159265358979323846;
    for (int x = 0; x < 8; ++x) {
      for (int u = 0; u < 8; ++u) {
        double cu = (u == 0) ? 0.7071067811865475 : 1.0;
        cos_tbl[x][u] = static_cast<float>(0.5 * cu * std::cos((2.0 * x + 1.0) * u * kPi / 16.0));
      }
    }
    init = true;
  }
  float tmp[64];
  for (int y = 0; y < 8; ++y) {
    for (int x = 0; x < 8; ++x) {
      float sum = 0.0f;
      for (int u = 0; u < 8; ++u) {
        sum += static_cast<float>(coeff[y * 8 + u]) * cos_tbl[x][u];
      }
      tmp[y * 8 + x] = sum;
    }
  }
  for (int x = 0; x < 8; ++x) {
    for (int y = 0; y < 8; ++y) {
      float sum = 0.0f;
      for (int v = 0; v < 8; ++v) {
        sum += tmp[v * 8 + x] * cos_tbl[y][v];
      }
      out[y * 8 + x] = jpeg_clamp_u8(sum + 128.0f);
    }
  }
}

} // namespace detail

// Zero-dependency Baseline DCT JPEG (SOF0/SOF1) decoder (YCbCr 4:4:4/4:2:2/4:2:0 & Grayscale)
// Parse EXIF Orientation tag (0x0112) from a JPEG APP1 segment payload ("Exif\0\0" + TIFF header).
// Returns 1..8 (1 = normal / absent).
inline uint16_t parse_exif_orientation(const uint8_t* app1, size_t len) {
  if (!app1 || len < 14) return 1;
  if (app1[0] != 'E' || app1[1] != 'x' || app1[2] != 'i' || app1[3] != 'f' || app1[4] != 0 || app1[5] != 0) {
    return 1;
  }
  const uint8_t* tiff = app1 + 6;
  const size_t tlen = len - 6;
  bool le = false;
  if (tiff[0] == 'I' && tiff[1] == 'I') le = true;
  else if (tiff[0] == 'M' && tiff[1] == 'M') le = false;
  else return 1;
  auto rd16 = [&](size_t off) -> uint16_t {
    if (off + 2 > tlen) return 0;
    return le ? static_cast<uint16_t>(tiff[off] | (static_cast<uint16_t>(tiff[off + 1]) << 8))
              : static_cast<uint16_t>((static_cast<uint16_t>(tiff[off]) << 8) | tiff[off + 1]);
  };
  auto rd32 = [&](size_t off) -> uint32_t {
    if (off + 4 > tlen) return 0;
    return le ? (static_cast<uint32_t>(tiff[off]) |
                 (static_cast<uint32_t>(tiff[off + 1]) << 8) |
                 (static_cast<uint32_t>(tiff[off + 2]) << 16) |
                 (static_cast<uint32_t>(tiff[off + 3]) << 24))
              : ((static_cast<uint32_t>(tiff[off]) << 24) |
                 (static_cast<uint32_t>(tiff[off + 1]) << 16) |
                 (static_cast<uint32_t>(tiff[off + 2]) << 8) |
                 static_cast<uint32_t>(tiff[off + 3]));
  };
  if (rd16(2) != 42) return 1;
  uint32_t ifd0 = rd32(4);
  if (ifd0 + 2 > tlen) return 1;
  uint16_t n_entries = rd16(ifd0);
  size_t pos = static_cast<size_t>(ifd0) + 2;
  for (uint16_t i = 0; i < n_entries; ++i) {
    if (pos + 12 > tlen) break;
    uint16_t tag = rd16(pos);
    uint16_t typ = rd16(pos + 2);
    uint32_t cnt = rd32(pos + 4);
    if (tag == 0x0112 && typ == 3 && cnt >= 1) {
      uint16_t val = rd16(pos + 8);
      return (val >= 1 && val <= 8) ? val : 1;
    }
    pos += 12;
  }
  return 1;
}

// Apply EXIF orientation (1..8) in-place to an RGB image so smartphone portrait photos are upright.
inline void apply_exif_orientation(ImageRGB& img, uint16_t orient) {
  if (orient <= 1 || orient > 8 || img.width == 0 || img.height == 0) return;
  const uint32_t W = img.width;
  const uint32_t H = img.height;
  if (img.rgb.size() < static_cast<size_t>(W) * H * 3) return;
  const bool swap_wh = (orient >= 5 && orient <= 8);
  const uint32_t nW = swap_wh ? H : W;
  const uint32_t nH = swap_wh ? W : H;
  std::vector<uint8_t> dst(static_cast<size_t>(nW) * nH * 3);
  for (uint32_t y = 0; y < H; ++y) {
    for (uint32_t x = 0; x < W; ++x) {
      uint32_t nx = x, ny = y;
      switch (orient) {
        case 2: nx = W - 1 - x; ny = y; break;
        case 3: nx = W - 1 - x; ny = H - 1 - y; break;
        case 4: nx = x;         ny = H - 1 - y; break;
        case 5: nx = y;         ny = x; break;
        case 6: nx = H - 1 - y; ny = x; break;
        case 7: nx = H - 1 - y; ny = W - 1 - x; break;
        case 8: nx = y;         ny = W - 1 - x; break;
        default: break;
      }
      const size_t si = (static_cast<size_t>(y) * W + x) * 3;
      const size_t di = (static_cast<size_t>(ny) * nW + nx) * 3;
      dst[di + 0] = img.rgb[si + 0];
      dst[di + 1] = img.rgb[si + 1];
      dst[di + 2] = img.rgb[si + 2];
    }
  }
  img.width = nW;
  img.height = nH;
  img.rgb.swap(dst);
}

inline bool parse_jpeg_bytes(const uint8_t* data, size_t len, ImageRGB& out, std::string& err) {
  if (len < 4 || data[0] != 0xFF || data[1] != 0xD8) {
    err = "Invalid JPEG magic";
    return false;
  }
  auto rd16 = [&](size_t off) -> uint16_t {
    return static_cast<uint16_t>((static_cast<uint16_t>(data[off]) << 8) | data[off + 1]);
  };

  uint16_t qtables[4][64] = {};
  bool qvalid[4] = {};
  detail::JpegHuff dc_huff[4], ac_huff[4];
  uint16_t restart_interval = 0;

  struct Comp {
    uint8_t id = 0;
    uint8_t hs = 1;
    uint8_t vs = 1;
    uint8_t qt = 0;
    uint8_t dc = 0;
    uint8_t ac = 0;
    int32_t dc_pred = 0;
  };
  Comp comps[3];
  int ncomp = 0;
  uint32_t width = 0, height = 0;
  uint8_t max_h = 1, max_v = 1;
  bool has_sof = false;
  uint16_t exif_orient = 1;

  size_t pos = 2;
  while (pos + 1 < len) {
    if (data[pos] != 0xFF) { ++pos; continue; }
    while (pos < len && data[pos] == 0xFF) ++pos;
    if (pos >= len) break;
    uint8_t marker = data[pos++];
    if (marker == 0xD9) break; // EOI
    if (marker == 0x00 || (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01) continue;
    if (pos + 2 > len) { err = "Truncated JPEG marker"; return false; }
    uint16_t mlen = rd16(pos);
    if (mlen < 2 || pos + mlen > len) { err = "Invalid JPEG marker length"; return false; }
    const uint8_t* mdata = data + pos + 2;
    size_t dlen = mlen - 2;
    pos += mlen;

    if (marker == 0xE1) { // APP1 (EXIF orientation)
      uint16_t o = parse_exif_orientation(mdata, dlen);
      if (o > 1 && o <= 8) exif_orient = o;
    } else if (marker == 0xDB) { // DQT
      size_t p = 0;
      while (p < dlen) {
        uint8_t pq = (mdata[p] >> 4) & 0xF;
        uint8_t tq = mdata[p] & 0xF;
        ++p;
        if (tq >= 4 || (pq != 0 && pq != 1)) { err = "Invalid JPEG DQT"; return false; }
        size_t qbytes = (pq == 0) ? 64 : 128;
        if (p + qbytes > dlen) { err = "Truncated JPEG DQT"; return false; }
        for (int i = 0; i < 64; ++i) {
          qtables[tq][i] = (pq == 0) ? mdata[p + i] : static_cast<uint16_t>((static_cast<uint16_t>(mdata[p + 2 * i]) << 8) | mdata[p + 2 * i + 1]);
        }
        qvalid[tq] = true;
        p += qbytes;
      }
    } else if (marker == 0xC4) { // DHT
      size_t p = 0;
      while (p < dlen) {
        if (p + 17 > dlen) { err = "Truncated JPEG DHT"; return false; }
        uint8_t tc = (mdata[p] >> 4) & 0xF;
        uint8_t th = mdata[p] & 0xF;
        ++p;
        if (tc > 1 || th >= 4) { err = "Invalid JPEG DHT id"; return false; }
        uint8_t counts[16];
        size_t total = 0;
        for (int i = 0; i < 16; ++i) { counts[i] = mdata[p++]; total += counts[i]; }
        if (p + total > dlen) { err = "Truncated JPEG DHT symbols"; return false; }
        bool ok = (tc == 0) ? dc_huff[th].build(counts, mdata + p, total)
                            : ac_huff[th].build(counts, mdata + p, total);
        if (!ok) { err = "Failed building JPEG Huffman table"; return false; }
        p += total;
      }
    } else if (marker == 0xDD) { // DRI
      if (dlen < 2) { err = "Invalid JPEG DRI"; return false; }
      restart_interval = static_cast<uint16_t>((static_cast<uint16_t>(mdata[0]) << 8) | mdata[1]);
    } else if (marker == 0xC0 || marker == 0xC1) { // SOF0 / SOF1
      if (dlen < 6) { err = "Truncated JPEG SOF"; return false; }
      uint8_t prec = mdata[0];
      height = (static_cast<uint32_t>(mdata[1]) << 8) | mdata[2];
      width = (static_cast<uint32_t>(mdata[3]) << 8) | mdata[4];
      ncomp = mdata[5];
      constexpr uint64_t kMaxJpegDim = 16384ULL;
      constexpr uint64_t kMaxJpegPixels = 64ULL * 1024ULL * 1024ULL;
      if (prec != 8 || width == 0 || height == 0 || (ncomp != 1 && ncomp != 3) ||
          width > kMaxJpegDim || height > kMaxJpegDim ||
          static_cast<uint64_t>(width) > (kMaxJpegPixels / static_cast<uint64_t>(height))) {
        err = "Unsupported or oversized JPEG (max 16384x16384, 64 MP, 8-bit Grayscale/YCbCr)";
        return false;
      }
      if (dlen < static_cast<size_t>(6 + ncomp * 3)) { err = "Truncated JPEG SOF components"; return false; }
      max_h = 1; max_v = 1;
      for (int c = 0; c < ncomp; ++c) {
        comps[c].id = mdata[6 + c * 3];
        comps[c].hs = (mdata[6 + c * 3 + 1] >> 4) & 0xF;
        comps[c].vs = mdata[6 + c * 3 + 1] & 0xF;
        comps[c].qt = mdata[6 + c * 3 + 2];
        if (comps[c].hs == 0 || comps[c].hs > 2 || comps[c].vs == 0 || comps[c].vs > 2 || comps[c].qt >= 4) {
          err = "Unsupported JPEG sampling factor or DQT id";
          return false;
        }
        if (comps[c].hs > max_h) max_h = comps[c].hs;
        if (comps[c].vs > max_v) max_v = comps[c].vs;
      }
      has_sof = true;
    } else if (marker == 0xC2) {
      err = "Progressive JPEG (SOF2) is not supported by zero-dependency decoder; use Baseline JPEG or PNG";
      return false;
    } else if (marker == 0xDA) { // SOS
      if (!has_sof) { err = "JPEG SOS before SOF"; return false; }
      if (dlen < 1) { err = "Truncated JPEG SOS"; return false; }
      int ns = mdata[0];
      if (ns != ncomp || dlen < static_cast<size_t>(1 + ns * 2 + 3)) {
        err = "Unsupported JPEG multi-scan SOS";
        return false;
      }
      for (int i = 0; i < ns; ++i) {
        uint8_t cid = mdata[1 + i * 2];
        uint8_t td = (mdata[1 + i * 2 + 1] >> 4) & 0xF;
        uint8_t ta = mdata[1 + i * 2 + 1] & 0xF;
        if (td >= 4 || ta >= 4) { err = "Invalid JPEG SOS table id"; return false; }
        bool found = false;
        for (int c = 0; c < ncomp; ++c) {
          if (comps[c].id == cid) { comps[c].dc = td; comps[c].ac = ta; found = true; break; }
        }
        if (!found) { err = "Unknown JPEG component in SOS"; return false; }
      }
      for (int c = 0; c < ncomp; ++c) {
        if (!qvalid[comps[c].qt] || !dc_huff[comps[c].dc].valid || !ac_huff[comps[c].ac].valid) {
          err = "Missing JPEG DQT/DHT table for component";
          return false;
        }
        comps[c].dc_pred = 0;
      }

      const uint32_t mcu_w = static_cast<uint32_t>(max_h) * 8;
      const uint32_t mcu_h = static_cast<uint32_t>(max_v) * 8;
      const uint32_t mcus_x = (width + mcu_w - 1) / mcu_w;
      const uint32_t mcus_y = (height + mcu_h - 1) / mcu_h;

      out.width = width;
      out.height = height;
      out.rgb.assign(static_cast<size_t>(width) * height * 3, 0);

      detail::JpegBits br;
      br.data = data;
      br.len = len;
      br.pos = pos;

      uint32_t mcu_count = 0;
      uint8_t mcu_planes[3][16 * 16]; // max 2x2 blocks per component

      for (uint32_t my = 0; my < mcus_y; ++my) {
        for (uint32_t mx = 0; mx < mcus_x; ++mx) {
          if (restart_interval > 0 && mcu_count > 0 && (mcu_count % restart_interval) == 0) {
            br.reset_bits();
            br.eof = false;
            // Advance to RST0..RST7 marker
            while (br.pos + 1 < br.len) {
              if (br.data[br.pos] == 0xFF && br.data[br.pos + 1] >= 0xD0 && br.data[br.pos + 1] <= 0xD7) {
                br.pos += 2;
                break;
              }
              ++br.pos;
            }
            for (int c = 0; c < ncomp; ++c) comps[c].dc_pred = 0;
          }

          for (int c = 0; c < ncomp; ++c) {
            const int cw = comps[c].hs * 8;
            for (int by = 0; by < comps[c].vs; ++by) {
              for (int bx = 0; bx < comps[c].hs; ++bx) {
                int32_t coeff[64] = {};
                uint8_t s = 0;
                if (!br.decode_huff(dc_huff[comps[c].dc], s)) { err = "JPEG DC decode error"; return false; }
                int32_t diff = 0;
                if (s > 0) {
                  if (s > 15 || !br.get_bits(s, diff)) { err = "JPEG DC bits error"; return false; }
                  diff = detail::JpegBits::extend_sign(diff, s);
                }
                comps[c].dc_pred += diff;
                coeff[0] = comps[c].dc_pred * static_cast<int32_t>(qtables[comps[c].qt][0]);

                int k = 1;
                while (k < 64) {
                  uint8_t rs = 0;
                  if (!br.decode_huff(ac_huff[comps[c].ac], rs)) { err = "JPEG AC decode error"; return false; }
                  if (rs == 0x00) break; // EOB
                  int run = (rs >> 4) & 0xF;
                  int sz = rs & 0xF;
                  if (rs == 0xF0) { k += 16; continue; } // ZRL
                  k += run;
                  if (k >= 64) { err = "JPEG AC run overflow"; return false; }
                  int32_t acv = 0;
                  if (sz > 0) {
                    if (sz > 15 || !br.get_bits(sz, acv)) { err = "JPEG AC bits error"; return false; }
                    acv = detail::JpegBits::extend_sign(acv, sz);
                  }
                  coeff[detail::kJpegZigZag[k]] = acv * static_cast<int32_t>(qtables[comps[c].qt][k]);
                  ++k;
                }

                uint8_t blk[64];
                detail::jpeg_idct_8x8(coeff, blk);
                for (int y = 0; y < 8; ++y) {
                  std::memcpy(mcu_planes[c] + (by * 8 + y) * cw + bx * 8, blk + y * 8, 8);
                }
              }
            }
          }

          // Write MCU pixels to RGB output
          for (uint32_t py = 0; py < mcu_h; ++py) {
            uint32_t iy = my * mcu_h + py;
            if (iy >= height) break;
            for (uint32_t px = 0; px < mcu_w; ++px) {
              uint32_t ix = mx * mcu_w + px;
              if (ix >= width) break;
              size_t oidx = (static_cast<size_t>(iy) * width + ix) * 3;
              if (ncomp == 1) {
                uint8_t yv = mcu_planes[0][py * (comps[0].hs * 8) + px];
                out.rgb[oidx] = yv;
                out.rgb[oidx + 1] = yv;
                out.rgb[oidx + 2] = yv;
              } else {
                uint32_t y_x = (px * comps[0].hs) / max_h;
                uint32_t y_y = (py * comps[0].vs) / max_v;
                uint32_t cb_x = (px * comps[1].hs) / max_h;
                uint32_t cb_y = (py * comps[1].vs) / max_v;
                uint32_t cr_x = (px * comps[2].hs) / max_h;
                uint32_t cr_y = (py * comps[2].vs) / max_v;
                float Y  = static_cast<float>(mcu_planes[0][y_y  * (comps[0].hs * 8) + y_x]);
                float Cb = static_cast<float>(mcu_planes[1][cb_y * (comps[1].hs * 8) + cb_x]) - 128.0f;
                float Cr = static_cast<float>(mcu_planes[2][cr_y * (comps[2].hs * 8) + cr_x]) - 128.0f;
                out.rgb[oidx + 0] = detail::jpeg_clamp_u8(Y + 1.402f * Cr);
                out.rgb[oidx + 1] = detail::jpeg_clamp_u8(Y - 0.344136f * Cb - 0.714136f * Cr);
                out.rgb[oidx + 2] = detail::jpeg_clamp_u8(Y + 1.772f * Cb);
              }
            }
          }
          ++mcu_count;
        }
      }
      if (exif_orient > 1) apply_exif_orientation(out, exif_orient);
      return true;
    }
  }
  err = "JPEG missing SOS scan data";
  return false;
}

// Qwen2.5-VL / Pixtral aspect-ratio preserving smart resize aligned to factor (patch_size * spatial_merge)
inline void smart_resize_dims(uint32_t src_w, uint32_t src_h, uint32_t factor,
                              uint32_t min_pixels, uint32_t max_pixels,
                              uint32_t& out_w, uint32_t& out_h) {
  if (factor == 0) factor = 1;
  if (src_w == 0) src_w = factor;
  if (src_h == 0) src_h = factor;
  auto round_f = [&](double v) -> uint32_t {
    uint32_t r = static_cast<uint32_t>(std::llround(v / static_cast<double>(factor))) * factor;
    return (r < factor) ? factor : r;
  };
  uint32_t w = round_f(static_cast<double>(src_w));
  uint32_t h = round_f(static_cast<double>(src_h));
  uint64_t area = static_cast<uint64_t>(w) * h;
  if (max_pixels > 0 && area > max_pixels) {
    double beta = std::sqrt((static_cast<double>(src_w) * src_h) / static_cast<double>(max_pixels));
    w = static_cast<uint32_t>(std::floor(static_cast<double>(src_w) / (beta * factor))) * factor;
    h = static_cast<uint32_t>(std::floor(static_cast<double>(src_h) / (beta * factor))) * factor;
    if (w < factor) w = factor;
    if (h < factor) h = factor;
    if (static_cast<uint64_t>(w) * h > max_pixels) {
      if (w >= h) {
        uint64_t max_w = (max_pixels / (static_cast<uint64_t>(h) * factor)) * factor;
        w = static_cast<uint32_t>(std::max<uint64_t>(factor, max_w));
      } else {
        uint64_t max_h = (max_pixels / (static_cast<uint64_t>(w) * factor)) * factor;
        h = static_cast<uint32_t>(std::max<uint64_t>(factor, max_h));
      }
    }
  } else if (min_pixels > 0 && area < min_pixels) {
    double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(src_w) * src_h));
    w = static_cast<uint32_t>(std::ceil(static_cast<double>(src_w) * beta / factor)) * factor;
    h = static_cast<uint32_t>(std::ceil(static_cast<double>(src_h) * beta / factor)) * factor;
    if (w < factor) w = factor;
    if (h < factor) h = factor;
  }
  out_w = w;
  out_h = h;
}

inline bool load_image_from_memory(const uint8_t* data, size_t len, ImageRGB& out, std::string& err) {
  if (len >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) {
    return parse_jpeg_bytes(data, len, out, err);
  }
  if (len >= 8 && data[0] == 137 && data[1] == 80 && data[2] == 78 && data[3] == 71) {
    return parse_png_bytes(data, len, out, err);
  }
  if (len >= 2 && data[0] == 'P' && data[1] == '6') {
    return parse_ppm_p6_bytes(data, len, out, err);
  }
  if (len >= 2 && data[0] == 'B' && data[1] == 'M') {
    return parse_bmp_bytes(data, len, out, err);
  }
  // Fallback: raw square RGB (.rgb)
  if (len > 0 && len % 3 == 0) {
    size_t npix = len / 3;
    uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(npix))));
    if (static_cast<size_t>(side) * static_cast<size_t>(side) == npix && side > 0) {
      out.width = side;
      out.height = side;
      out.rgb.assign(data, data + len);
      return true;
    }
  }
  err = "Unsupported image format (use JPEG, 8/16-bit PNG, PPM P6, uncompressed 24/32-bit BMP, or square raw .rgb)";
  return false;
}

inline std::string normalize_image_file_uri(const std::string& path) {
  if (path.rfind("file://", 0) != 0) return path;
  std::string rest = path.substr(7);
  if (rest.rfind("localhost/", 0) == 0) {
    rest = rest.substr(9); // keep leading '/'
  }
  std::string p;
  if (rest.size() >= 3 && rest[0] == '/' &&
      ((rest[1] >= 'A' && rest[1] <= 'Z') || (rest[1] >= 'a' && rest[1] <= 'z')) &&
      rest[2] == ':') {
    p = rest.substr(1);
  } else {
    p = rest;
  }
  auto hex_val = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  };
  std::string out;
  out.reserve(p.size());
  for (size_t i = 0; i < p.size(); ++i) {
    if (p[i] == '%' && i + 2 < p.size()) {
      int hi = hex_val(p[i + 1]);
      int lo = hex_val(p[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>((hi << 4) | lo));
        i += 2;
        continue;
      }
    }
    out.push_back(p[i]);
  }
  return out;
}

inline bool load_image_file(const std::string& path, ImageRGB& out, std::string& err) {
  if (path.rfind("data:", 0) == 0) {
    size_t pos = path.find(";base64,");
    if (pos == std::string::npos) {
      err = "Unsupported data URI (expected ;base64,)";
      return false;
    }
    std::vector<uint8_t> decoded;
    if (!decode_base64(path.substr(pos + 8), decoded)) {
      err = "Failed to decode base64 image data URI";
      return false;
    }
    return load_image_from_memory(decoded.data(), decoded.size(), out, err);
  }
  const std::string norm_path = normalize_image_file_uri(path);
  if (norm_path.size() >= 2 && ((norm_path[0] == '\\' && norm_path[1] == '\\') ||
                                (norm_path[0] == '/' && norm_path[1] == '/'))) {
    err = "UNC/network image paths are not allowed: " + path;
    return false;
  }
  FILE* fp = std::fopen(norm_path.c_str(), "rb");
  if (!fp) {
    err = "Failed to open image file: " + path;
    return false;
  }
  std::fseek(fp, 0, SEEK_END);
  long sz = std::ftell(fp);
  std::fseek(fp, 0, SEEK_SET);
  if (sz <= 0) {
    std::fclose(fp);
    err = "Empty image file: " + path;
    return false;
  }
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  if (std::fread(buf.data(), 1, buf.size(), fp) != buf.size()) {
    std::fclose(fp);
    err = "Failed reading image file: " + path;
    return false;
  }
  std::fclose(fp);
  return load_image_from_memory(buf.data(), buf.size(), out, err);
}

inline ImageRGB resize_bilinear_rgb(const ImageRGB& src, uint32_t dst_w, uint32_t dst_h) {
  if (src.width == dst_w && src.height == dst_h) return src;
  ImageRGB dst;
  dst.width = dst_w;
  dst.height = dst_h;
  dst.rgb.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3u);
  const float sx = static_cast<float>(src.width) / static_cast<float>(dst_w);
  const float sy = static_cast<float>(src.height) / static_cast<float>(dst_h);
  for (uint32_t y = 0; y < dst_h; ++y) {
    float fy = (static_cast<float>(y) + 0.5f) * sy - 0.5f;
    fy = std::clamp(fy, 0.0f, static_cast<float>(src.height - 1u));
    uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
    uint32_t y1 = std::min(y0 + 1u, src.height - 1u);
    float wy = fy - static_cast<float>(y0);
    for (uint32_t x = 0; x < dst_w; ++x) {
      float fx = (static_cast<float>(x) + 0.5f) * sx - 0.5f;
      fx = std::clamp(fx, 0.0f, static_cast<float>(src.width - 1u));
      uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
      uint32_t x1 = std::min(x0 + 1u, src.width - 1u);
      float wx = fx - static_cast<float>(x0);
      for (uint32_t c = 0; c < 3; ++c) {
        float p00 = static_cast<float>(src.rgb[(static_cast<size_t>(y0) * src.width + x0) * 3u + c]);
        float p01 = static_cast<float>(src.rgb[(static_cast<size_t>(y0) * src.width + x1) * 3u + c]);
        float p10 = static_cast<float>(src.rgb[(static_cast<size_t>(y1) * src.width + x0) * 3u + c]);
        float p11 = static_cast<float>(src.rgb[(static_cast<size_t>(y1) * src.width + x1) * 3u + c]);
        float v = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01) +
                  wy * ((1.0f - wx) * p10 + wx * p11);
        int iv = static_cast<int>(std::lround(v));
        dst.rgb[(static_cast<size_t>(y) * dst_w + x) * 3u + c] =
            static_cast<uint8_t>(std::clamp(iv, 0, 255));
      }
    }
  }
  return dst;
}

// Extracts normalized patches in GGUF v.patch_embd.weight layout:
// For patch p = py * grid + px, inner layout is [c, dy, dx] (dx contiguous).
inline void patchify_rgb_grid_f32(const ImageRGB& img, const VisionConfig& cfg,
                                  uint32_t dst_w, uint32_t dst_h,
                                  std::vector<float>& out_patches) {
  ImageRGB resized = resize_bilinear_rgb(img, dst_w, dst_h);
  const uint32_t ps = cfg.patch_size;
  const uint32_t grid_w = dst_w / ps;
  const uint32_t grid_h = dst_h / ps;
  const uint32_t n_patches = grid_w * grid_h;
  const uint32_t pdim = cfg.patch_dim();
  out_patches.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(pdim));

  for (uint32_t py = 0; py < grid_h; ++py) {
    for (uint32_t px = 0; px < grid_w; ++px) {
      const size_t p_idx = static_cast<size_t>(py * grid_w + px);
      float* dst = out_patches.data() + p_idx * static_cast<size_t>(pdim);
      for (uint32_t c = 0; c < 3; ++c) {
        const float mean = cfg.image_mean[c];
        const float inv_std = 1.0f / cfg.image_std[c];
        for (uint32_t dy = 0; dy < ps; ++dy) {
          const uint32_t y = py * ps + dy;
          for (uint32_t dx = 0; dx < ps; ++dx) {
            const uint32_t x = px * ps + dx;
            const float px_val = static_cast<float>(resized.rgb[(static_cast<size_t>(y) * resized.width + x) * 3u + c]) / 255.0f;
            dst[(static_cast<size_t>(c) * ps + dy) * ps + dx] = (px_val - mean) * inv_std;
          }
        }
      }
    }
  }
}

inline void patchify_rgb_f32(const ImageRGB& img, const VisionConfig& cfg, std::vector<float>& out_patches) {
  patchify_rgb_grid_f32(img, cfg, cfg.image_size, cfg.image_size, out_patches);
}

// ============================================================================
// CPU FP32 Reference Helpers (for offline unit verification)
// ============================================================================
inline float gelu_tanh_ref(float x) {
  const float k = 0.7978845608028654f;  // sqrt(2/pi)
  float u = k * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(u));
}

inline float quick_gelu_ref(float x) {
  float u = std::clamp(1.702f * x, -20.0f, 20.0f);
  return x / (1.0f + std::exp(-u));
}

inline void spatial_merge_2x2_ref(const float* in, float* out, uint32_t grid, uint32_t dim, uint32_t cls_skip) {
  const uint32_t og = grid / 2u;
  const uint32_t out_dim = 4u * dim;
  for (uint32_t oy = 0; oy < og; ++oy) {
    for (uint32_t ox = 0; ox < og; ++ox) {
      const size_t ot = static_cast<size_t>(oy * og + ox);
      for (uint32_t sy = 0; sy < 2u; ++sy) {
        for (uint32_t sx = 0; sx < 2u; ++sx) {
          const uint32_t sub = sy * 2u + sx;
          const size_t it = static_cast<size_t>(cls_skip + (oy * 2u + sy) * grid + (ox * 2u + sx));
          std::memcpy(out + ot * out_dim + static_cast<size_t>(sub) * dim,
                      in + it * dim,
                      static_cast<size_t>(dim) * sizeof(float));
        }
      }
    }
  }
}

inline void layernorm_ref(const float* x, const float* w, const float* b, float* out, uint32_t dim, float eps) {
  double sum = 0.0;
  for (uint32_t i = 0; i < dim; ++i) sum += static_cast<double>(x[i]);
  double mean = sum / static_cast<double>(dim);
  double vsum = 0.0;
  for (uint32_t i = 0; i < dim; ++i) {
    double d = static_cast<double>(x[i]) - mean;
    vsum += d * d;
  }
  double inv = 1.0 / std::sqrt(vsum / static_cast<double>(dim) + static_cast<double>(eps));
  for (uint32_t i = 0; i < dim; ++i) {
    double n = (static_cast<double>(x[i]) - mean) * inv;
    double y = n * (w ? static_cast<double>(w[i]) : 1.0) + (b ? static_cast<double>(b[i]) : 0.0);
    out[i] = static_cast<float>(y);
  }
}

inline void rmsnorm_ref(const float* x, const float* w, float* out, uint32_t dim, float eps) {
  double ssq = 0.0;
  for (uint32_t i = 0; i < dim; ++i) {
    double v = static_cast<double>(x[i]);
    ssq += v * v;
  }
  double inv = 1.0 / std::sqrt(ssq / static_cast<double>(dim) + static_cast<double>(eps));
  for (uint32_t i = 0; i < dim; ++i) {
    double y = static_cast<double>(x[i]) * inv * (w ? static_cast<double>(w[i]) : 1.0);
    out[i] = static_cast<float>(y);
  }
}

inline float swiglu_ref(float gate, float up) {
  float u = std::clamp(gate, -20.0f, 20.0f);
  float silu = gate / (1.0f + std::exp(-u));
  return silu * up;
}


// 2D bilinear interpolation of learned vision position embeddings [cls? + base_g*base_g, dim]
// into arbitrary target grid [cls? + dst_w*dst_h, dim] for dynamic-resolution CLIP/SigLIP/SigLIP-2.
inline void interpolate_pos_embd_2d(const float* src,
                                    uint32_t base_g,
                                    uint32_t dst_w,
                                    uint32_t dst_h,
                                    uint32_t dim,
                                    bool has_cls,
                                    std::vector<float>& out) {
  const uint32_t cls_off = has_cls ? 1u : 0u;
  const uint32_t dst_tok = cls_off + dst_w * dst_h;
  out.assign(static_cast<size_t>(dst_tok) * dim, 0.0f);
  if (base_g == 0 || dst_w == 0 || dst_h == 0 || dim == 0) return;
  if (has_cls) {
    std::memcpy(out.data(), src, static_cast<size_t>(dim) * sizeof(float));
  }
  const float* grid_src = src + static_cast<size_t>(cls_off) * dim;
  float* grid_dst = out.data() + static_cast<size_t>(cls_off) * dim;
  if (base_g == dst_w && base_g == dst_h) {
    std::memcpy(grid_dst, grid_src, static_cast<size_t>(dst_w) * dst_h * dim * sizeof(float));
    return;
  }
  const float scale_y = (dst_h > 1) ? static_cast<float>(base_g - 1) / static_cast<float>(dst_h - 1) : 0.0f;
  const float scale_x = (dst_w > 1) ? static_cast<float>(base_g - 1) / static_cast<float>(dst_w - 1) : 0.0f;
  for (uint32_t y = 0; y < dst_h; ++y) {
    float fy = static_cast<float>(y) * scale_y;
    uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
    uint32_t y1 = std::min(y0 + 1u, base_g - 1u);
    float wy = fy - static_cast<float>(y0);
    for (uint32_t x = 0; x < dst_w; ++x) {
      float fx = static_cast<float>(x) * scale_x;
      uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
      uint32_t x1 = std::min(x0 + 1u, base_g - 1u);
      float wx = fx - static_cast<float>(x0);
      const float* p00 = grid_src + static_cast<size_t>(y0 * base_g + x0) * dim;
      const float* p01 = grid_src + static_cast<size_t>(y0 * base_g + x1) * dim;
      const float* p10 = grid_src + static_cast<size_t>(y1 * base_g + x0) * dim;
      const float* p11 = grid_src + static_cast<size_t>(y1 * base_g + x1) * dim;
      float* dst = grid_dst + static_cast<size_t>(y * dst_w + x) * dim;
      const float w00 = (1.0f - wy) * (1.0f - wx);
      const float w01 = (1.0f - wy) * wx;
      const float w10 = wy * (1.0f - wx);
      const float w11 = wy * wx;
      for (uint32_t d = 0; d < dim; ++d) {
        dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
      }
    }
  }
}

inline void build_rope_2d_tables_grid(const VisionConfig& cfg,
                                      uint32_t grid_w, uint32_t grid_h,
                                      std::vector<float>& cos_tbl,
                                      std::vector<float>& sin_tbl) {
  const uint32_t cls_skip = cfg.has_class_embd ? 1u : 0u;
  const uint32_t n_tok = grid_w * grid_h + cls_skip;
  const uint32_t half_hd = cfg.head_dim / 2u;
  const uint32_t qtr_hd = half_hd / 2u;
  cos_tbl.assign(static_cast<size_t>(n_tok) * half_hd, 1.0f);
  sin_tbl.assign(static_cast<size_t>(n_tok) * half_hd, 0.0f);
  if (qtr_hd == 0 || grid_w == 0 || grid_h == 0) return;

  std::vector<double> inv_freq(qtr_hd);
  for (uint32_t k = 0; k < qtr_hd; ++k) {
    inv_freq[k] = 1.0 / std::pow(static_cast<double>(cfg.rope_theta),
                                 static_cast<double>(2u * k) / static_cast<double>(half_hd));
  }
  for (uint32_t t = cls_skip; t < n_tok; ++t) {
    const uint32_t p = t - cls_skip;
    const uint32_t py = p / grid_w;
    const uint32_t px = p % grid_w;
    float* c_row = cos_tbl.data() + static_cast<size_t>(t) * half_hd;
    float* s_row = sin_tbl.data() + static_cast<size_t>(t) * half_hd;
    for (uint32_t k = 0; k < qtr_hd; ++k) {
      const double ay = static_cast<double>(py) * inv_freq[k];
      const double ax = static_cast<double>(px) * inv_freq[k];
      c_row[k] = static_cast<float>(std::cos(ay));
      s_row[k] = static_cast<float>(std::sin(ay));
      c_row[qtr_hd + k] = static_cast<float>(std::cos(ax));
      s_row[qtr_hd + k] = static_cast<float>(std::sin(ax));
    }
  }
}

inline void build_rope_2d_tables(const VisionConfig& cfg,
                                 std::vector<float>& cos_tbl,
                                 std::vector<float>& sin_tbl) {
  const uint32_t g = cfg.grid_size();
  build_rope_2d_tables_grid(cfg, g, g, cos_tbl, sin_tbl);
}

inline void apply_rope_2d_ref(float* x, const float* cos_tbl, const float* sin_tbl,
                              uint32_t n_tok, uint32_t n_head, uint32_t head_dim) {
  const uint32_t half_hd = head_dim / 2u;
  const uint32_t dim = n_head * head_dim;
  for (uint32_t t = 0; t < n_tok; ++t) {
    const float* c_row = cos_tbl + static_cast<size_t>(t) * half_hd;
    const float* s_row = sin_tbl + static_cast<size_t>(t) * half_hd;
    for (uint32_t h = 0; h < n_head; ++h) {
      float* hx = x + static_cast<size_t>(t) * dim + static_cast<size_t>(h) * head_dim;
      for (uint32_t k = 0; k < half_hd; ++k) {
        float x0 = hx[k];
        float x1 = hx[k + half_hd];
        hx[k]           = x0 * c_row[k] - x1 * s_row[k];
        hx[k + half_hd] = x0 * s_row[k] + x1 * c_row[k];
      }
    }
  }
}

// ============================================================================
// Host-RAM Vision Embedding LRU Cache (0 B VRAM) & JSON String Array Parser
// ============================================================================
struct VisionEmbedCache {
  struct Entry {
    uint64_t key = 0;
    uint32_t n_tokens = 0;
    uint32_t llm_dim = 0;
    std::vector<float> embeds;
  };
  size_t max_entries = 8;
  std::vector<Entry> entries;  // back() is most-recently used

  explicit VisionEmbedCache(size_t cap = 8) : max_entries(cap) {}

  static uint64_t fnv1a_bytes(const void* data, size_t len, uint64_t h = 14695981039346656037ULL) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
      h ^= static_cast<uint64_t>(p[i]);
      h *= 1099511628211ULL;
    }
    return h;
  }

  static uint64_t make_key(const std::string& mmproj_path, const std::string& img_ref, uint32_t max_pixels = 0) {
    uint64_t h = fnv1a_bytes(mmproj_path.data(), mmproj_path.size());
    h = fnv1a_bytes("|", 1, h);
    h = fnv1a_bytes(img_ref.data(), img_ref.size(), h);
    h = fnv1a_bytes("|mp=", 4, h);
    h = fnv1a_bytes(&max_pixels, sizeof(max_pixels), h);
    if (img_ref.rfind("data:", 0) != 0) {
      std::string fs_path = normalize_image_file_uri(img_ref);
      FILE* fp = std::fopen(fs_path.c_str(), "rb");
      if (fp) {
        uint64_t total_sz = 0;
        uint8_t buf[4096];
        size_t nr = 0;
        while ((nr = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
          h = fnv1a_bytes(buf, nr, h);
          total_sz += (uint64_t)nr;
        }
        h = fnv1a_bytes(&total_sz, sizeof(total_sz), h);
        std::fclose(fp);
      }
    }
    return h;
  }

  bool get(uint64_t key, std::vector<float>& out_embeds, uint32_t& out_n_tok, uint32_t& out_dim) {
    for (size_t i = 0; i < entries.size(); ++i) {
      if (entries[i].key == key) {
        Entry e = std::move(entries[i]);
        entries.erase(entries.begin() + static_cast<ptrdiff_t>(i));
        out_embeds = e.embeds;
        out_n_tok = e.n_tokens;
        out_dim = e.llm_dim;
        entries.push_back(std::move(e));
        return true;
      }
    }
    return false;
  }

  void put(uint64_t key, const std::vector<float>& embeds, uint32_t n_tok, uint32_t dim) {
    if (max_entries == 0) return;
    for (size_t i = 0; i < entries.size(); ++i) {
      if (entries[i].key == key) {
        entries.erase(entries.begin() + static_cast<ptrdiff_t>(i));
        break;
      }
    }
    if (entries.size() >= max_entries) {
      entries.erase(entries.begin());
    }
    entries.push_back({key, n_tok, dim, embeds});
  }
};

inline bool parse_json_str_array(const std::string& json, const std::string& key, std::vector<std::string>& out) {
  out.clear();
  std::string pat = "\"" + key + "\"";
  size_t pos = json.find(pat);
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + pat.size());
  if (pos == std::string::npos) return false;
  ++pos;
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
  if (pos >= json.size() || json[pos] != '[') return false;
  ++pos;
  while (pos < json.size()) {
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == ',')) ++pos;
    if (pos >= json.size() || json[pos] == ']') break;
    if (json[pos] != '"') return false;
    ++pos;
    std::string item;
    while (pos < json.size() && json[pos] != '"') {
      if (json[pos] == '\\' && pos + 1 < json.size()) {
        ++pos;
        char c = json[pos];
        if (c == 'n') item.push_back('\n');
        else if (c == 'r') item.push_back('\r');
        else if (c == 't') item.push_back('\t');
        else item.push_back(c);
      } else {
        item.push_back(json[pos]);
      }
      ++pos;
    }
    if (pos >= json.size() || json[pos] != '"') return false;
    ++pos;
    if (!item.empty()) out.push_back(std::move(item));
  }
  return !out.empty();
}

// Splits a VLM text prompt around standard image markers (<image>, <|image_pad|>, <start_of_image>).
// Returns the number of markers found (out_segments.size() == n_markers + 1).

// OpenAI-compatible multimodal "content": [{"type":"text","text":"..."},{"type":"image_url","image_url":{"url":"..."}}] parser.
// Interleaves <image> markers into out_prompt at exact part positions and appends image URLs/paths to out_images.
inline bool parse_openai_content_array(const std::string& json_line,
                                       std::string& out_prompt,
                                       std::vector<std::string>& out_images) {
  const std::string key = "\"content\"";
  size_t kpos = json_line.find(key);
  if (kpos == std::string::npos) return false;
  size_t p = kpos + key.size();
  while (p < json_line.size() && (json_line[p] == ' ' || json_line[p] == '\t' || json_line[p] == ':')) ++p;
  if (p >= json_line.size() || json_line[p] != '[') return false;
  ++p;

  auto skip_ws = [&](size_t& i) {
    while (i < json_line.size() && (json_line[i] == ' ' || json_line[i] == '\t' || json_line[i] == '\r' || json_line[i] == '\n')) ++i;
  };
  auto read_str = [&](size_t& i, std::string& s) -> bool {
    skip_ws(i);
    if (i >= json_line.size() || json_line[i] != '"') return false;
    ++i;
    s.clear();
    while (i < json_line.size() && json_line[i] != '"') {
      if (json_line[i] == '\\' && i + 1 < json_line.size()) {
        ++i;
        char c = json_line[i++];
        if (c == 'n') s.push_back('\n');
        else if (c == 'r') s.push_back('\r');
        else if (c == 't') s.push_back('\t');
        else s.push_back(c);
      } else {
        s.push_back(json_line[i++]);
      }
    }
    if (i >= json_line.size() || json_line[i] != '"') return false;
    ++i;
    return true;
  };
  auto find_json_field = [&](const std::string& obj, const std::string& fname, std::string& val) -> bool {
    std::string fk = "\"" + fname + "\"";
    size_t pos = 0;
    while ((pos = obj.find(fk, pos)) != std::string::npos) {
      size_t q = pos + fk.size();
      while (q < obj.size() && (obj[q] == ' ' || obj[q] == '\t')) ++q;
      if (q < obj.size() && obj[q] == ':') {
        ++q;
        while (q < obj.size() && (obj[q] == ' ' || obj[q] == '\t')) ++q;
        if (q < obj.size() && obj[q] == '"') {
          size_t r = q + 1;
          val.clear();
          while (r < obj.size() && obj[r] != '"') {
            if (obj[r] == '\\' && r + 1 < obj.size()) {
              ++r;
              char c = obj[r++];
              if (c == 'n') val.push_back('\n');
              else if (c == 'r') val.push_back('\r');
              else if (c == 't') val.push_back('\t');
              else val.push_back(c);
            } else {
              val.push_back(obj[r++]);
            }
          }
          return (r < obj.size() && obj[r] == '"');
        }
      }
      pos += fk.size();
    }
    return false;
  };

  out_prompt.clear();
  bool any_part = false;
  while (p < json_line.size()) {
    skip_ws(p);
    if (p >= json_line.size() || json_line[p] == ']') break;
    if (json_line[p] == ',') { ++p; continue; }
    if (json_line[p] == '{') {
      size_t start = p;
      int depth = 0;
      bool in_s = false;
      while (p < json_line.size()) {
        char c = json_line[p];
        if (in_s) {
          if (c == '\\' && p + 1 < json_line.size()) { p += 2; continue; }
          if (c == '"') in_s = false;
        } else {
          if (c == '"') in_s = true;
          else if (c == '{') ++depth;
          else if (c == '}') {
            --depth;
            if (depth == 0) { ++p; break; }
          }
        }
        ++p;
      }
      std::string obj = json_line.substr(start, p - start);
      std::string ptype;
      find_json_field(obj, "type", ptype);
      if (ptype == "text") {
        std::string txt;
        if (find_json_field(obj, "text", txt)) {
          out_prompt += txt;
          any_part = true;
        }
      } else if (ptype == "image_url" || ptype == "image") {
        std::string url;
        if (find_json_field(obj, "url", url) || find_json_field(obj, "image_url", url) || find_json_field(obj, "path", url)) {
          if (!url.empty()) {
            out_images.push_back(std::move(url));
            out_prompt += "<image>";
            any_part = true;
          }
        }
      }
    } else if (json_line[p] == '"') {
      std::string txt;
      if (read_str(p, txt)) { out_prompt += txt; any_part = true; }
      else break;
    } else {
      break;
    }
  }
  return any_part;
}

inline size_t split_prompt_image_markers(const std::string& prompt, std::vector<std::string>& out_segments) {
  out_segments.clear();
  static const char* kMarkers[] = {"<image>", "<|image_pad|>", "<start_of_image>"};
  size_t pos = 0;
  size_t n_markers = 0;
  while (pos <= prompt.size()) {
    size_t best_pos = std::string::npos;
    size_t best_len = 0;
    for (const char* m : kMarkers) {
      size_t mlen = std::strlen(m);
      size_t found = prompt.find(m, pos);
      if (found != std::string::npos && (best_pos == std::string::npos || found < best_pos)) {
        best_pos = found;
        best_len = mlen;
      }
    }
    if (best_pos == std::string::npos) {
      out_segments.push_back(prompt.substr(pos));
      break;
    }
    out_segments.push_back(prompt.substr(pos, best_pos - pos));
    pos = best_pos + best_len;
    ++n_markers;
  }
  return n_markers;
}

// Interleaves N+1 text segment embeddings with M image embeddings:
// seg[0], img[0], seg[1], img[1], ..., seg[N], plus any remaining images if M > N.
inline size_t interleave_multimodal_embeddings(const std::vector<std::vector<float>>& text_segs,
                                               const std::vector<float>& vis_embeds,
                                               const std::vector<uint32_t>& per_img_toks,
                                               uint32_t dim,
                                               std::vector<float>& out_combined) {
  out_combined.clear();
  if (dim == 0) return 0;
  size_t total_floats = vis_embeds.size();
  for (const auto& s : text_segs) total_floats += s.size();
  out_combined.reserve(total_floats);

  size_t img_idx = 0;
  size_t vis_off = 0;
  auto append_img = [&](size_t idx) {
    size_t cnt = static_cast<size_t>(per_img_toks[idx]) * static_cast<size_t>(dim);
    if (vis_off + cnt <= vis_embeds.size()) {
      out_combined.insert(out_combined.end(),
                          vis_embeds.begin() + static_cast<ptrdiff_t>(vis_off),
                          vis_embeds.begin() + static_cast<ptrdiff_t>(vis_off + cnt));
      vis_off += cnt;
    }
  };

  for (size_t si = 0; si < text_segs.size(); ++si) {
    if (!text_segs[si].empty()) {
      out_combined.insert(out_combined.end(), text_segs[si].begin(), text_segs[si].end());
    }
    if (si + 1 < text_segs.size() && img_idx < per_img_toks.size()) {
      append_img(img_idx++);
    }
  }
  while (img_idx < per_img_toks.size()) {
    append_img(img_idx++);
  }
  return out_combined.size() / static_cast<size_t>(dim);
}

// ============================================================================
// AMD Streaming GPU Vision Engine (Zero Permanent VRAM Steal)
// ============================================================================
struct VisionMmprojEngine {
  VisionConfig cfg;
  std::string gguf_path;
  uint64_t data_offset = 0;
  std::unordered_map<std::string, GgufTensorInfo> tmeta;

  // Cross-request compiled kernel cache (0 B permanent buffer VRAM retained).
  mutable hrx_hal_runtime_t* kernel_cache_rt_ = nullptr;
  mutable std::unordered_map<std::string, hrx_hal_kernel_t*> kernel_cache_;

  VisionMmprojEngine() = default;
  VisionMmprojEngine(const VisionMmprojEngine&) = delete;
  VisionMmprojEngine& operator=(const VisionMmprojEngine&) = delete;
  VisionMmprojEngine(VisionMmprojEngine&& other) noexcept
      : cfg(other.cfg),
        gguf_path(std::move(other.gguf_path)),
        data_offset(other.data_offset),
        tmeta(std::move(other.tmeta)),
        kernel_cache_rt_(other.kernel_cache_rt_),
        kernel_cache_(std::move(other.kernel_cache_)) {
    other.kernel_cache_rt_ = nullptr;
  }
  VisionMmprojEngine& operator=(VisionMmprojEngine&& other) noexcept {
    if (this != &other) {
      clear_kernel_cache();
      cfg = other.cfg;
      gguf_path = std::move(other.gguf_path);
      data_offset = other.data_offset;
      tmeta = std::move(other.tmeta);
      kernel_cache_rt_ = other.kernel_cache_rt_;
      kernel_cache_ = std::move(other.kernel_cache_);
      other.kernel_cache_rt_ = nullptr;
    }
    return *this;
  }
  ~VisionMmprojEngine() { clear_kernel_cache(); }

  void clear_kernel_cache() const {
    for (auto& kv : kernel_cache_) {
      if (kv.second) hrx_hal_kernel_destroy(kv.second);
    }
    kernel_cache_.clear();
    kernel_cache_rt_ = nullptr;
  }

  bool load_metadata(const std::string& path, std::string& err) {
    gguf_path = path;
    tmeta.clear();
    cfg = VisionConfig{};
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
      err = "Failed to open mmproj GGUF: " + path;
      return false;
    }
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_pod(fp, magic) || magic != 0x46554747u ||
        !read_pod(fp, version) || (version != 2 && version != 3) ||
        !read_pod(fp, n_tensors) || !read_pod(fp, n_kv)) {
      std::fclose(fp);
      err = "Invalid mmproj GGUF header: " + path;
      return false;
    }
    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string k;
      uint32_t vt = 0;
      if (!read_gguf_str(fp, k) || !read_pod(fp, vt)) {
        std::fclose(fp);
        err = "Failed reading mmproj GGUF KV entry";
        return false;
      }
      if (k == "general.alignment") {
        if (!read_gguf_u32_any(fp, vt, alignment)) { std::fclose(fp); return false; }
      } else if (k == "clip.vision.image_size") {
        if (!read_gguf_u32_any(fp, vt, cfg.image_size)) { std::fclose(fp); return false; }
      } else if (k == "clip.vision.patch_size") {
        if (!read_gguf_u32_any(fp, vt, cfg.patch_size)) { std::fclose(fp); return false; }
      } else if (k == "clip.vision.embedding_length") {
        if (!read_gguf_u32_any(fp, vt, cfg.n_embd)) { std::fclose(fp); return false; }
      } else if (k == "clip.vision.feed_forward_length") {
        if (!read_gguf_u32_any(fp, vt, cfg.n_ff)) { std::fclose(fp); return false; }
      } else if (k == "clip.vision.block_count") {
        if (!read_gguf_u32_any(fp, vt, cfg.n_layer)) { std::fclose(fp); return false; }
      } else if (k == "clip.vision.attention.head_count") {
        if (!read_gguf_u32_any(fp, vt, cfg.n_head)) { std::fclose(fp); return false; }
      } else if (k == "clip.vision.projection_dim") {
        if (!read_gguf_u32_any(fp, vt, cfg.proj_dim)) { std::fclose(fp); return false; }
      } else if (k == "clip.vision.attention.layer_norm_epsilon") {
        if (!read_gguf_f32_any(fp, vt, cfg.norm_eps)) { std::fclose(fp); return false; }
      } else if (k == "clip.projector_type" && vt == 8) {
        if (!read_gguf_str(fp, cfg.projector_type)) { std::fclose(fp); return false; }
      } else if (k == "clip.use_gelu" && vt == 7) {
        uint8_t bv = 1;
        if (!read_pod(fp, bv)) { std::fclose(fp); return false; }
        cfg.use_gelu = (bv != 0);
      } else if (k == "clip.vision.use_rmsnorm" && vt == 7) {
        uint8_t bv = 0;
        if (!read_pod(fp, bv)) { std::fclose(fp); return false; }
        cfg.use_rmsnorm = (bv != 0);
      } else if (k == "clip.vision.use_2d_rope" && vt == 7) {
        uint8_t bv = 0;
        if (!read_pod(fp, bv)) { std::fclose(fp); return false; }
        cfg.use_2d_rope = (bv != 0);
      } else if (k == "clip.vision.rope_theta" || k == "clip.vision.rope.freq_base") {
        if (!read_gguf_f32_any(fp, vt, cfg.rope_theta)) { std::fclose(fp); return false; }
      } else if (k == "clip.vision.spatial_merge_size") {
        if (!read_gguf_u32_any(fp, vt, cfg.spatial_merge_size)) { std::fclose(fp); return false; }
      } else if (k == "clip.vision.image_mean") {
        if (!read_gguf_f32_array3(fp, vt, cfg.image_mean)) { std::fclose(fp); return false; }
      } else if (k == "clip.vision.image_std") {
        if (!read_gguf_f32_array3(fp, vt, cfg.image_std)) { std::fclose(fp); return false; }
      } else {
        if (!skip_gguf_val(fp, vt)) { std::fclose(fp); err = "Failed skipping KV: " + k; return false; }
      }
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
      GgufTensorInfo ti;
      uint32_t nd = 0;
      if (!read_gguf_str(fp, ti.name) || !read_pod(fp, nd) || nd > 4u) {
        std::fclose(fp);
        err = "Failed reading mmproj tensor header (or nd > 4)";
        return false;
      }
      ti.dims.resize(nd);
      for (uint32_t d = 0; d < nd; ++d) {
        if (!read_pod(fp, ti.dims[d])) { std::fclose(fp); return false; }
      }
      if (!read_pod(fp, ti.type) || !read_pod(fp, ti.offset)) {
        std::fclose(fp);
        return false;
      }
      tmeta[ti.name] = std::move(ti);
    }
    uint64_t pos = tell64(fp);
    uint64_t align = (alignment > 0) ? static_cast<uint64_t>(alignment) : 32ULL;
    data_offset = ((pos + align - 1ULL) / align) * align;
    seek64(fp, 0);
    uint64_t fsz = 0;
#ifdef _WIN32
    _fseeki64(fp, 0, SEEK_END);
    long long endp = _ftelli64(fp);
    fsz = endp > 0 ? static_cast<uint64_t>(endp) : 0ULL;
#else
    fseeko(fp, 0, SEEK_END);
    off_t endp = ftello(fp);
    fsz = endp > 0 ? static_cast<uint64_t>(endp) : 0ULL;
#endif
    std::fclose(fp);
    for (const auto& kv : tmeta) {
      const auto& ti = kv.second;
      uint64_t nb = ti.nbytes();
      if (data_offset > fsz || ti.offset > fsz - data_offset || nb > fsz - data_offset - ti.offset) {
        err = "mmproj tensor out of file bounds: " + kv.first;
        return false;
      }
    }

    cfg.has_class_embd = (tmeta.find("v.class_embd") != tmeta.end());
    cfg.has_pre_ln = (tmeta.find("v.pre_ln.weight") != tmeta.end());
    cfg.has_post_ln = (tmeta.find("v.post_ln.weight") != tmeta.end());
    if (!cfg.use_rmsnorm &&
        tmeta.find("v.blk.0.ln1.weight") != tmeta.end() &&
        tmeta.find("v.blk.0.ln1.bias") == tmeta.end()) {
      cfg.use_rmsnorm = true;
    }
    cfg.use_swiglu = (tmeta.find("v.blk.0.ffn_gate.weight") != tmeta.end());
    if (!cfg.use_2d_rope &&
        tmeta.find("v.position_embd.weight") == tmeta.end() &&
        (cfg.use_rmsnorm || cfg.use_swiglu)) {
      cfg.use_2d_rope = true;
    }
    if (cfg.n_head > 0 && cfg.n_embd > 0) cfg.head_dim = cfg.n_embd / cfg.n_head;
    if (cfg.spatial_merge_size <= 1 && cfg.n_embd > 0) {
      auto it0 = tmeta.find("mm.0.weight");
      auto itip = tmeta.find("mm.input_projection.weight");
      if (it0 != tmeta.end() && !it0->second.dims.empty() && it0->second.dims[0] == 4ULL * cfg.n_embd) {
        cfg.spatial_merge_size = 2;
      } else if (itip != tmeta.end() && !itip->second.dims.empty() && itip->second.dims[0] == 4ULL * cfg.n_embd) {
        cfg.spatial_merge_size = 2;
      }
    }
    if (cfg.proj_dim == 0) {
      auto it2 = tmeta.find("mm.2.weight");
      auto it0 = tmeta.find("mm.0.weight");
      auto itip = tmeta.find("mm.input_projection.weight");
      if (it2 != tmeta.end() && it2->second.dims.size() >= 2) cfg.proj_dim = static_cast<uint32_t>(it2->second.dims[1]);
      else if (itip != tmeta.end() && itip->second.dims.size() >= 2) cfg.proj_dim = static_cast<uint32_t>(itip->second.dims[1]);
      else if (it0 != tmeta.end() && it0->second.dims.size() >= 2) cfg.proj_dim = static_cast<uint32_t>(it0->second.dims[1]);
      else cfg.proj_dim = cfg.n_embd;
    }
    if (cfg.n_embd == 0 || cfg.n_head == 0 || cfg.patch_size == 0 || cfg.image_size == 0) {
      err = "Incomplete clip.vision.* metadata in mmproj GGUF";
      return false;
    }
    return true;
  }

  bool read_tensor_raw(FILE* fp, const std::string& name, std::vector<uint8_t>& out, uint32_t& out_type) const {
    auto it = tmeta.find(name);
    if (it == tmeta.end()) return false;
    const auto& ti = it->second;
    uint64_t nb = ti.nbytes();
    out.resize(static_cast<size_t>(nb));
    if (seek64(fp, data_offset + ti.offset) != 0) return false;
    if (nb > 0 && std::fread(out.data(), 1, static_cast<size_t>(nb), fp) != static_cast<size_t>(nb)) return false;
    out_type = ti.type;
    return true;
  }

  bool read_tensor_f32(FILE* fp, const std::string& name, std::vector<float>& out) const {
    auto it = tmeta.find(name);
    if (it == tmeta.end()) return false;
    const auto& ti = it->second;
    std::vector<uint8_t> raw;
    uint32_t t = 0;
    if (!read_tensor_raw(fp, name, raw, t)) return false;
    return dequant_vision_tensor_to_f32(raw.data(), t, static_cast<size_t>(ti.nelements()), out);
  }

  // True Zero-VRAM-Steal streaming GPU image encoder.
  // All GPU buffers and compiled vision kernels are destroyed before returning.
  bool encode_image_streaming(hrx_hal_runtime_t* rt,
                              const std::string& kernel_dir,
                              const std::string& image_path,
                              std::vector<float>& out_embeds,
                              uint32_t& out_n_tokens,
                              uint32_t& out_llm_dim,
                              double* out_gpu_us = nullptr,
                              FILE* log_fp = nullptr,
                              uint32_t max_pixels = 0) const {
    std::string img_err;
    ImageRGB img;
    if (!load_image_file(image_path, img, img_err)) {
      std::fprintf(stderr, "FATAL [VISION] %s\n", img_err.c_str());
      return false;
    }

    uint32_t dst_w = cfg.image_size;
    uint32_t dst_h = cfg.image_size;
    if (max_pixels > 0) {
      constexpr uint32_t kMaxImagePixelsCap = 16777216u; // 16MP hard safety cap
      const uint32_t capped_mp = std::min<uint32_t>(max_pixels, kMaxImagePixelsCap);
      const uint32_t factor = cfg.patch_size * std::max<uint32_t>(1u, cfg.spatial_merge_size);
      smart_resize_dims(img.width, img.height, factor, factor * factor, capped_mp, dst_w, dst_h);
    }
    const uint32_t grid_w = dst_w / cfg.patch_size;
    const uint32_t grid_h = dst_h / cfg.patch_size;

    std::vector<float> patches_f32;
    patchify_rgb_grid_f32(img, cfg, dst_w, dst_h, patches_f32);

    FILE* fp = std::fopen(gguf_path.c_str(), "rb");
    if (!fp) {
      std::fprintf(stderr, "FATAL [VISION] cannot reopen mmproj GGUF: %s\n", gguf_path.c_str());
      return false;
    }

    // RAII cleanup ensures ZERO permanent buffer VRAM retention on any exit path.
    // Compiled kernels stay cached on VisionMmprojEngine across images/requests.
    struct ScopedGpu {
      std::vector<hrx_hal_buffer_t*> bufs;
      ~ScopedGpu() {
        for (auto* b : bufs) if (b) hrx_hal_buffer_destroy(b);
      }
      hrx_hal_buffer_t* alloc(hrx_hal_runtime_t* r, size_t bytes) {
        char err[512] = {};
        hrx_hal_buffer_t* b = nullptr;
        size_t sz = std::max<size_t>(bytes, 16u);
        if (hrx_hal_buffer_create(r, sz, &b, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [VISION] buffer_create(%zu): %s\n", sz, err);
          return nullptr;
        }
        bufs.push_back(b);
        return b;
      }
      void free_now(hrx_hal_buffer_t*& b) {
        if (!b) return;
        for (auto& slot : bufs) {
          if (slot == b) { slot = nullptr; break; }
        }
        hrx_hal_buffer_destroy(b);
        b = nullptr;
      }
    } gpu;

    auto env_flag_default = [](const char* name, bool def_val) -> bool {
      const char* v = std::getenv(name);
      if (!v || !*v) return def_val;
      if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
          std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
          std::strcmp(v, "OFF") == 0 || std::strcmp(v, "no") == 0 ||
          std::strcmp(v, "NO") == 0) {
        return false;
      }
      return true;
    };
    const bool vis_wmma_enabled = env_flag_default("STRATA_HRX_VIS_WMMA", true);
    const bool is_gfx12 = (hrx_hal_runtime_is_gfx12(rt) != 0);

    const std::string loom_path = kernel_dir + "/vision_ops.loom";
    const std::string wmma_loom_path = kernel_dir + "/vision_wmma_gfx12.loom";
    auto get_k_from = [&](const std::string& path, const std::string& cfg_txt, const std::string& sym) -> hrx_hal_kernel_t* {
      if (kernel_cache_rt_ != rt) {
        clear_kernel_cache();
        kernel_cache_rt_ = rt;
      }
      std::string key = path + "|" + sym + "|" + cfg_txt;
      auto it = kernel_cache_.find(key);
      if (it != kernel_cache_.end()) return it->second;
      char err[512] = {};
      hrx_hal_kernel_t* k = nullptr;
      double pms = 0, cms = 0, lms = 0;
      size_t hb = 0;
      if (hrx_hal_kernel_jit(rt, path.c_str(), cfg_txt.c_str(), sym.c_str(),
                             &k, &pms, &cms, &lms, &hb, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [VISION] kernel_jit %s: %s\n", sym.c_str(), err);
        return nullptr;
      }
      kernel_cache_[key] = k;
      return k;
    };
    auto get_k = [&](const std::string& cfg_txt, const std::string& sym) -> hrx_hal_kernel_t* {
      return get_k_from(loom_path, cfg_txt, sym);
    };

    auto make_cfg = [&](uint32_t dim, uint32_t rows, uint32_t cols) -> std::string {
      uint32_t bpr32 = std::max<uint32_t>(1u, cols / 32u);
      std::ostringstream os;
      os << "config.def @vis.dim = " << dim << " : index\n"
         << "config.def @vis.rows = " << rows << " : index\n"
         << "config.def @vis.cols = " << cols << " : index\n"
         << "config.def @vis.bpr32 = " << bpr32 << " : index\n"
         << "config.def @vis.n_head = " << cfg.n_head << " : index\n"
         << "config.def @vis.head_dim = " << cfg.head_dim << " : index\n"
         << "config.def @vis.wg = 128 : index\n"
         << "config.def @vis.grid = " << cfg.grid_size() << " : index\n"
         << "config.def @vis.cls_skip = " << (cfg.has_class_embd ? 1u : 0u) << " : index\n";
      return os.str();
    };

    auto make_wmma_cfg = [&](uint32_t rows, uint32_t cols) -> std::string {
      uint32_t bpr32 = std::max<uint32_t>(1u, cols / 32u);
      std::ostringstream os;
      os << "config.def @vw.rows = " << rows << " : index\n"
         << "config.def @vw.cols = " << cols << " : index\n"
         << "config.def @vw.bpr32 = " << bpr32 << " : index\n"
         << "config.def @vw.wg = 256 : index\n";
      return os.str();
    };

    double total_gpu_us = 0.0;
    uint32_t total_submits = 0;

    // Batched per-layer command buffer recorder with simple RAW/WAW/WAR barrier tracking
    // (1 GPU submit per ViT block, independent Q/K/V and gate/up run concurrently).
    struct DispatchItem {
      hrx_hal_kernel_t* kernel = nullptr;
      std::vector<hrx_hal_buffer_t*> args;
      std::vector<hrx_hal_buffer_t*> reads;
      std::vector<hrx_hal_buffer_t*> writes;
      uint32_t gx = 0;
      uint32_t gy = 0;
      uint32_t gz = 0;
    };
    struct LayerBatch {
      std::vector<DispatchItem> items;
      std::vector<DispatchItem> deferred_biases;
      std::vector<hrx_hal_buffer_t*> ephemeral;
      void add_rw(hrx_hal_kernel_t* k,
                  std::initializer_list<hrx_hal_buffer_t*> bs,
                  std::initializer_list<hrx_hal_buffer_t*> rs,
                  std::initializer_list<hrx_hal_buffer_t*> ws,
                  uint32_t gx = 0, uint32_t gy = 0, uint32_t gz = 0) {
        items.push_back({k,
                         std::vector<hrx_hal_buffer_t*>(bs),
                         std::vector<hrx_hal_buffer_t*>(rs),
                         std::vector<hrx_hal_buffer_t*>(ws),
                         gx, gy, gz});
      }
      void defer_bias(hrx_hal_kernel_t* k, hrx_hal_buffer_t* b_out, hrx_hal_buffer_t* b_bias, uint32_t n_tok) {
        deferred_biases.push_back({k, {b_out, b_bias}, {b_out, b_bias}, {b_out}, 0, n_tok, 1});
      }
      void flush_deferred_biases() {
        for (auto& d : deferred_biases) items.push_back(std::move(d));
        deferred_biases.clear();
      }
      void track(hrx_hal_buffer_t* b) {
        if (b) ephemeral.push_back(b);
      }
      void clear_ephemeral(ScopedGpu& g) {
        for (auto* b : ephemeral) g.free_now(b);
        ephemeral.clear();
      }
    };

    auto flush_batch = [&](LayerBatch& lb) -> bool {
      lb.flush_deferred_biases();
      if (lb.items.empty()) {
        lb.clear_ephemeral(gpu);
        return true;
      }
      std::vector<hrx_hal_dispatch_desc_t> descs;
      descs.reserve(lb.items.size());
      std::vector<hrx_hal_buffer_t*> dirty;
      std::vector<hrx_hal_buffer_t*> read_since_bar;
      for (size_t i = 0; i < lb.items.size(); ++i) {
        const auto& it = lb.items[i];
        if (!it.kernel) {
          lb.clear_ephemeral(gpu);
          return false;
        }
        bool hz = false;
        for (auto* r : it.reads) {
          if (std::find(dirty.begin(), dirty.end(), r) != dirty.end()) { hz = true; break; }
        }
        if (!hz) {
          for (auto* w : it.writes) {
            if (std::find(dirty.begin(), dirty.end(), w) != dirty.end() ||
                std::find(read_since_bar.begin(), read_since_bar.end(), w) != read_since_bar.end()) {
              hz = true;
              break;
            }
          }
        }
        if (hz && i > 0) {
          descs[i - 1].barrier_after = 1;
          dirty.clear();
          read_since_bar.clear();
        }
        descs.push_back({it.kernel, it.args.data(), it.args.size(), it.gx, it.gy, it.gz, 0});
        for (auto* r : it.reads) read_since_bar.push_back(r);
        for (auto* w : it.writes) dirty.push_back(w);
      }
      hrx_hal_cmdbuf_t* cb = nullptr;
      double rec_ms = 0.0;
      char err[512] = {};
      if (hrx_hal_cmdbuf_create(rt, descs.data(), descs.size(), 2, &cb, &rec_ms, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [VISION] cmdbuf_create(%zu): %s\n", descs.size(), err);
        lb.clear_ephemeral(gpu);
        return false;
      }
      double gu = 0.0;
      int rc = hrx_hal_cmdbuf_execute(rt, cb, &gu, err, sizeof(err));
      hrx_hal_cmdbuf_destroy(cb);
      lb.clear_ephemeral(gpu);
      lb.items.clear();
      lb.deferred_biases.clear();
      if (rc != 0) {
        std::fprintf(stderr, "FATAL [VISION] cmdbuf_execute: %s\n", err);
        return false;
      }
      total_gpu_us += gu;
      ++total_submits;
      return true;
    };

    auto run_k_rw = [&](hrx_hal_kernel_t* k,
                        std::initializer_list<hrx_hal_buffer_t*> bs,
                        std::initializer_list<hrx_hal_buffer_t*> rs,
                        std::initializer_list<hrx_hal_buffer_t*> ws,
                        uint32_t gx, uint32_t gy, uint32_t gz) -> bool {
      LayerBatch lb;
      lb.add_rw(k, bs, rs, ws, gx, gy, gz);
      return flush_batch(lb);
    };

    auto upload_raw = [&](const void* data, size_t bytes) -> hrx_hal_buffer_t* {
      hrx_hal_buffer_t* b = gpu.alloc(rt, bytes);
      if (!b) return nullptr;
      char err[512] = {};
      if (bytes > 0 && hrx_hal_buffer_upload(rt, b, data, bytes, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [VISION] upload(%zu): %s\n", bytes, err);
        return nullptr;
      }
      return b;
    };

    std::unordered_map<uint32_t, hrx_hal_buffer_t*> n_tok_meta_bufs;
    auto get_n_tok_meta = [&](uint32_t nt) -> hrx_hal_buffer_t* {
      auto it = n_tok_meta_bufs.find(nt);
      if (it != n_tok_meta_bufs.end()) return it->second;
      uint32_t meta[4] = {nt, 0u, 0u, 0u};
      hrx_hal_buffer_t* b = upload_raw(meta, sizeof(meta));
      if (b) n_tok_meta_bufs[nt] = b;
      return b;
    };

    auto gemm_sym_for_type = [](uint32_t t) -> const char* {
      if (t == 0) return "vis_gemm_f32";
      if (t == 1) return "vis_gemm_f16";
      if (t == 8) return "vis_gemm_q8_0";
      return nullptr;
    };

    auto load_weight_for_gpu = [&](const std::string& w_name, std::vector<uint8_t>& out_raw, const char*& out_sym) -> bool {
      uint32_t wtype = 0;
      if (!read_tensor_raw(fp, w_name, out_raw, wtype)) {
        std::fprintf(stderr, "FATAL [VISION] missing weight tensor: %s\n", w_name.c_str());
        return false;
      }
      out_sym = gemm_sym_for_type(wtype);
      if (out_sym) return true;
      // On-the-fly streaming dequantization for BF16 / Q4_0 / Q4_K / Q5_K / Q6_K (0 B permanent VRAM)
      auto it = tmeta.find(w_name);
      if (it == tmeta.end()) return false;
      std::vector<float> f32;
      if (!dequant_vision_tensor_to_f32(out_raw.data(), wtype, static_cast<size_t>(it->second.nelements()), f32)) {
        std::fprintf(stderr, "FATAL [VISION] unsupported weight type %u for %s\n", wtype, w_name.c_str());
        return false;
      }
      out_raw.resize(f32.size() * sizeof(float));
      std::memcpy(out_raw.data(), f32.data(), out_raw.size());
      out_sym = "vis_gemm_f32";
      return true;
    };

    auto enqueue_linear = [&](LayerBatch& lb, const std::string& w_name, const std::string& b_name,
                              hrx_hal_buffer_t* b_in, hrx_hal_buffer_t* b_out,
                              uint32_t n_tok, uint32_t rows, uint32_t cols,
                              bool defer_bias = false) -> bool {
      std::vector<uint8_t> raw;
      const char* sym = nullptr;
      if (!load_weight_for_gpu(w_name, raw, sym)) return false;
      hrx_hal_buffer_t* bw = upload_raw(raw.data(), raw.size());
      if (!bw) return false;
      lb.track(bw);

      const bool try_wmma = vis_wmma_enabled && is_gfx12 && (n_tok >= 16u);
      bool used_wmma = false;
      if (try_wmma && std::strcmp(sym, "vis_gemm_f16") == 0 && (cols % 4u) == 0 && (rows % 4u) == 0) {
        hrx_hal_buffer_t* b_nt = get_n_tok_meta(n_tok);
        hrx_hal_kernel_t* kw = b_nt ? get_k_from(wmma_loom_path, make_wmma_cfg(rows, cols), "vis_gemm_f16_wmma") : nullptr;
        if (kw) {
          lb.add_rw(kw, {bw, b_in, b_out, b_nt}, {bw, b_in, b_nt}, {b_out}, 0, (n_tok + 63u) / 64u, 1);
          used_wmma = true;
        }
      } else if (try_wmma && std::strcmp(sym, "vis_gemm_q8_0") == 0 && (cols % 32u) == 0) {
        hrx_hal_buffer_t* b_nt = get_n_tok_meta(n_tok);
        hrx_hal_kernel_t* kw = b_nt ? get_k_from(wmma_loom_path, make_wmma_cfg(rows, cols), "vis_gemm_q8_0_wmma") : nullptr;
        if (kw) {
          lb.add_rw(kw, {bw, b_in, b_out, b_nt}, {bw, b_in, b_nt}, {b_out}, 0, (n_tok + 15u) / 16u, 1);
          used_wmma = true;
        }
      }
      if (!used_wmma) {
        hrx_hal_kernel_t* kg = get_k(make_cfg(rows, rows, cols), sym);
        if (!kg) return false;
        lb.add_rw(kg, {bw, b_in, b_out}, {bw, b_in}, {b_out}, 0, n_tok, 1);
      }

      if (!b_name.empty() && tmeta.find(b_name) != tmeta.end()) {
        std::vector<float> bf32;
        if (!read_tensor_f32(fp, b_name, bf32)) return false;
        hrx_hal_buffer_t* bb = upload_raw(bf32.data(), bf32.size() * sizeof(float));
        if (!bb) return false;
        lb.track(bb);
        hrx_hal_kernel_t* kb = get_k(make_cfg(rows, rows, cols), "vis_add_bias_f32");
        if (!kb) return false;
        if (defer_bias) lb.defer_bias(kb, b_out, bb, n_tok);
        else lb.add_rw(kb, {b_out, bb}, {b_out, bb}, {b_out}, 0, n_tok, 1);
      }
      return true;
    };

    auto run_linear = [&](const std::string& w_name, const std::string& b_name,
                          hrx_hal_buffer_t* b_in, hrx_hal_buffer_t* b_out,
                          uint32_t n_tok, uint32_t rows, uint32_t cols) -> bool {
      LayerBatch lb;
      if (!enqueue_linear(lb, w_name, b_name, b_in, b_out, n_tok, rows, cols)) {
        lb.clear_ephemeral(gpu);
        return false;
      }
      return flush_batch(lb);
    };

    auto enqueue_norm = [&](LayerBatch& lb, const std::string& w_name, const std::string& b_name,
                            hrx_hal_buffer_t* b_in, hrx_hal_buffer_t* b_out,
                            hrx_hal_buffer_t* b_eps, uint32_t n_tok, uint32_t dim) -> bool {
      std::vector<float> wf;
      if (!read_tensor_f32(fp, w_name, wf)) {
        wf.assign(dim, 1.0f);
      }
      hrx_hal_buffer_t* bw = upload_raw(wf.data(), wf.size() * sizeof(float));
      if (!bw) return false;
      lb.track(bw);
      if (cfg.use_rmsnorm) {
        hrx_hal_kernel_t* krms = get_k(make_cfg(dim, dim, dim), "vis_rmsnorm_f32");
        if (!krms) return false;
        lb.add_rw(krms, {b_in, bw, b_out, b_eps}, {b_in, bw, b_eps}, {b_out}, n_tok, 1, 1);
        return true;
      }
      std::vector<float> bf;
      if (!read_tensor_f32(fp, b_name, bf)) {
        bf.assign(dim, 0.0f);
      }
      hrx_hal_buffer_t* bb = upload_raw(bf.data(), bf.size() * sizeof(float));
      if (!bb) return false;
      lb.track(bb);
      hrx_hal_kernel_t* kln = get_k(make_cfg(dim, dim, dim), "vis_layernorm_f32");
      if (!kln) return false;
      lb.add_rw(kln, {b_in, bw, bb, b_out, b_eps}, {b_in, bw, bb, b_eps}, {b_out}, n_tok, 1, 1);
      return true;
    };

    auto run_ln = [&](const std::string& w_name, const std::string& b_name,
                      hrx_hal_buffer_t* b_in, hrx_hal_buffer_t* b_out,
                      hrx_hal_buffer_t* b_eps, uint32_t n_tok, uint32_t dim) -> bool {
      LayerBatch lb;
      if (!enqueue_norm(lb, w_name, b_name, b_in, b_out, b_eps, n_tok, dim)) {
        lb.clear_ephemeral(gpu);
        return false;
      }
      return flush_batch(lb);
    };

    const uint32_t n_patches = grid_w * grid_h;
    const uint32_t n_tok = n_patches + (cfg.has_class_embd ? 1u : 0u);
    const uint32_t d_vis = cfg.n_embd;
    const uint32_t d_ff  = cfg.n_ff;
    const uint32_t pdim  = cfg.patch_dim();

    float eps_meta[4] = {cfg.norm_eps, 0.0f, 0.0f, 0.0f};
    float scale_meta[4] = {1.0f / std::sqrt(static_cast<float>(cfg.head_dim)), 0.0f, 0.0f, 0.0f};
    std::memcpy(&scale_meta[1], &n_tok, sizeof(uint32_t));
    hrx_hal_buffer_t* b_eps = upload_raw(eps_meta, sizeof(eps_meta));
    hrx_hal_buffer_t* b_scale = upload_raw(scale_meta, sizeof(scale_meta));

    // Step A: Patch embedding -> [n_tok, d_vis]
    hrx_hal_buffer_t* b_patches = upload_raw(patches_f32.data(), patches_f32.size() * sizeof(float));
    hrx_hal_buffer_t* b_patch_out = gpu.alloc(rt, static_cast<size_t>(n_patches) * d_vis * sizeof(float));
    hrx_hal_buffer_t* b_x = gpu.alloc(rt, static_cast<size_t>(n_tok) * d_vis * sizeof(float));
    if (!b_eps || !b_scale || !b_patches || !b_patch_out || !b_x) {
      std::fclose(fp);
      return false;
    }

    if (!run_linear("v.patch_embd.weight", "v.patch_embd.bias",
                    b_patches, b_patch_out, n_patches, d_vis, pdim)) {
      std::fclose(fp);
      return false;
    }
    gpu.free_now(b_patches);

    char cerr[512] = {};
    {
      std::vector<float> patch_emb(static_cast<size_t>(n_patches) * d_vis);
      if (hrx_hal_buffer_download(rt, b_patch_out, patch_emb.data(),
                                  patch_emb.size() * sizeof(float), cerr, sizeof(cerr)) != 0) {
        std::fclose(fp);
        return false;
      }
      size_t dst_off = 0;
      if (cfg.has_class_embd) {
        std::vector<float> cls_f32;
        if (!read_tensor_f32(fp, "v.class_embd", cls_f32)) { std::fclose(fp); return false; }
        if (hrx_hal_buffer_upload_slice(rt, b_x, 0, cls_f32.data(), d_vis * sizeof(float), cerr, sizeof(cerr)) != 0) {
          std::fclose(fp);
          return false;
        }
        dst_off = static_cast<size_t>(d_vis) * sizeof(float);
      }
      if (hrx_hal_buffer_upload_slice(rt, b_x, dst_off, patch_emb.data(),
                                      patch_emb.size() * sizeof(float), cerr, sizeof(cerr)) != 0) {
        std::fclose(fp);
        return false;
      }
    }
    gpu.free_now(b_patch_out);

    // Position embedding (with automatic 2D bilinear interpolation for dynamic non-square grids)
    if (tmeta.find("v.position_embd.weight") != tmeta.end()) {
      std::vector<float> pos_f32;
      if (!read_tensor_f32(fp, "v.position_embd.weight", pos_f32)) { std::fclose(fp); return false; }
      const uint32_t base_g = cfg.grid_size();
      const uint32_t base_tok = base_g * base_g + (cfg.has_class_embd ? 1u : 0u);
      std::vector<float> pos_interp;
      const float* pos_ptr = nullptr;
      if (grid_w == base_g && grid_h == base_g && pos_f32.size() >= static_cast<size_t>(n_tok) * d_vis) {
        pos_ptr = pos_f32.data();
      } else if (base_g > 0 && pos_f32.size() >= static_cast<size_t>(base_tok) * d_vis) {
        interpolate_pos_embd_2d(pos_f32.data(), base_g, grid_w, grid_h, d_vis, cfg.has_class_embd, pos_interp);
        pos_ptr = pos_interp.data();
      }
      if (pos_ptr) {
        hrx_hal_buffer_t* b_pos = upload_raw(pos_ptr, static_cast<size_t>(n_tok) * d_vis * sizeof(float));
        if (!b_pos) { std::fclose(fp); return false; }
        hrx_hal_kernel_t* kadd = get_k(make_cfg(d_vis, d_vis, d_vis), "vis_add_tensor_f32");
        bool ok = run_k_rw(kadd, {b_x, b_pos}, {b_x, b_pos}, {b_x}, 0, n_tok, 1);
        gpu.free_now(b_pos);
        if (!ok) { std::fclose(fp); return false; }
      }
    }

    // Ephemeral ViT activation scratchpads (freed automatically when ScopedGpu exits)
    hrx_hal_buffer_t* b_tmp = gpu.alloc(rt, static_cast<size_t>(n_tok) * d_vis * sizeof(float));
    hrx_hal_buffer_t* b_q   = gpu.alloc(rt, static_cast<size_t>(n_tok) * d_vis * sizeof(float));
    hrx_hal_buffer_t* b_k   = gpu.alloc(rt, static_cast<size_t>(n_tok) * d_vis * sizeof(float));
    hrx_hal_buffer_t* b_v   = gpu.alloc(rt, static_cast<size_t>(n_tok) * d_vis * sizeof(float));
    hrx_hal_buffer_t* b_att = gpu.alloc(rt, static_cast<size_t>(n_tok) * d_vis * sizeof(float));
    hrx_hal_buffer_t* b_ff  = gpu.alloc(rt, static_cast<size_t>(n_tok) * d_ff * sizeof(float));
    hrx_hal_buffer_t* b_ff_gate = cfg.use_swiglu
        ? gpu.alloc(rt, static_cast<size_t>(n_tok) * d_ff * sizeof(float))
        : nullptr;
    if (!b_tmp || !b_q || !b_k || !b_v || !b_att || !b_ff || (cfg.use_swiglu && !b_ff_gate)) {
      std::fclose(fp);
      return false;
    }

    // Optional pre_ln
    if (cfg.has_pre_ln) {
      if (!run_ln("v.pre_ln.weight", "v.pre_ln.bias", b_x, b_tmp, b_eps, n_tok, d_vis)) {
        std::fclose(fp);
        return false;
      }
      std::swap(b_x, b_tmp);
    }

    hrx_hal_kernel_t* k_add_res = get_k(make_cfg(d_vis, d_vis, d_vis), "vis_add_tensor_f32");
    hrx_hal_kernel_t* k_mha     = get_k(make_cfg(d_vis, d_vis, d_vis), "vis_mha_bidir_f32");
    const char* ffn_act_sym = cfg.use_swiglu ? "vis_swiglu_f32"
                                             : (cfg.use_gelu ? "vis_gelu_tanh_f32" : "vis_quick_gelu_f32");
    hrx_hal_kernel_t* k_ffn_act = get_k(make_cfg(d_ff, d_ff, d_vis), ffn_act_sym);
    hrx_hal_kernel_t* k_rope_2d = nullptr;
    hrx_hal_buffer_t* b_rope_cos = nullptr;
    hrx_hal_buffer_t* b_rope_sin = nullptr;
    if (cfg.use_2d_rope && cfg.head_dim >= 4) {
      std::vector<float> rcos, rsin;
      build_rope_2d_tables_grid(cfg, grid_w, grid_h, rcos, rsin);
      b_rope_cos = upload_raw(rcos.data(), rcos.size() * sizeof(float));
      b_rope_sin = upload_raw(rsin.data(), rsin.size() * sizeof(float));
      k_rope_2d = get_k(make_cfg(d_vis, d_vis, d_vis), "vis_rope_2d_f32");
      if (!b_rope_cos || !b_rope_sin || !k_rope_2d) {
        std::fclose(fp);
        return false;
      }
    }

    // Step B: Stream ViT blocks layer-by-layer (1 batched cmdbuf submit per layer;
    // all layer weights freed immediately after that layer executes -> 0 B permanent VRAM).
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      std::string p = "v.blk." + std::to_string(l) + ".";
      LayerBatch lb;
      bool ok = true;
      // Norm 1 (LayerNorm or RMSNorm)
      ok = enqueue_norm(lb, p + "ln1.weight", p + "ln1.bias", b_x, b_tmp, b_eps, n_tok, d_vis);
      // Q, K, V (defer biases so all 3 GEMMs run concurrently before bias barriers)
      if (ok && tmeta.find(p + "attn_q.weight") != tmeta.end()) {
        ok = enqueue_linear(lb, p + "attn_q.weight", p + "attn_q.bias", b_tmp, b_q, n_tok, d_vis, d_vis, true) &&
             enqueue_linear(lb, p + "attn_k.weight", p + "attn_k.bias", b_tmp, b_k, n_tok, d_vis, d_vis, true) &&
             enqueue_linear(lb, p + "attn_v.weight", p + "attn_v.bias", b_tmp, b_v, n_tok, d_vis, d_vis, true);
        if (ok) lb.flush_deferred_biases();
      } else if (ok && tmeta.find(p + "attn_qkv.weight") != tmeta.end()) {
        std::vector<uint8_t> raw;
        const char* sym = nullptr;
        ok = load_weight_for_gpu(p + "attn_qkv.weight", raw, sym);
        if (!ok || !sym || raw.size() % 3 != 0) {
          ok = false;
        } else {
          size_t chunk_b = raw.size() / 3;
          std::vector<float> bqkv;
          bool has_b = read_tensor_f32(fp, p + "attn_qkv.bias", bqkv) && bqkv.size() >= 3u * d_vis;
          hrx_hal_buffer_t* outs[3] = {b_q, b_k, b_v};
          const bool try_wmma = vis_wmma_enabled && is_gfx12 && (n_tok >= 16u);
          hrx_hal_kernel_t* kg = nullptr;
          bool use_wmma_qkv = false;
          uint32_t qkv_gy = n_tok;
          hrx_hal_buffer_t* b_nt = nullptr;
          if (try_wmma && std::strcmp(sym, "vis_gemm_f16") == 0 && (d_vis % 4u) == 0) {
            b_nt = get_n_tok_meta(n_tok);
            kg = b_nt ? get_k_from(wmma_loom_path, make_wmma_cfg(d_vis, d_vis), "vis_gemm_f16_wmma") : nullptr;
            if (kg) { use_wmma_qkv = true; qkv_gy = (n_tok + 63u) / 64u; }
          } else if (try_wmma && std::strcmp(sym, "vis_gemm_q8_0") == 0 && (d_vis % 32u) == 0) {
            b_nt = get_n_tok_meta(n_tok);
            kg = b_nt ? get_k_from(wmma_loom_path, make_wmma_cfg(d_vis, d_vis), "vis_gemm_q8_0_wmma") : nullptr;
            if (kg) { use_wmma_qkv = true; qkv_gy = (n_tok + 15u) / 16u; }
          }
          if (!use_wmma_qkv) {
            kg = get_k(make_cfg(d_vis, d_vis, d_vis), sym);
          }
          hrx_hal_kernel_t* kb = has_b ? get_k(make_cfg(d_vis, d_vis, d_vis), "vis_add_bias_f32") : nullptr;
          for (int qkv_i = 0; qkv_i < 3 && ok; ++qkv_i) {
            hrx_hal_buffer_t* bw = upload_raw(raw.data() + static_cast<size_t>(qkv_i) * chunk_b, chunk_b);
            if (!bw || !kg) { ok = false; break; }
            lb.track(bw);
            if (use_wmma_qkv) {
              lb.add_rw(kg, {bw, b_tmp, outs[qkv_i], b_nt}, {bw, b_tmp, b_nt}, {outs[qkv_i]}, 0, qkv_gy, 1);
            } else {
              lb.add_rw(kg, {bw, b_tmp, outs[qkv_i]}, {bw, b_tmp}, {outs[qkv_i]}, 0, n_tok, 1);
            }
            if (has_b) {
              hrx_hal_buffer_t* bb = upload_raw(bqkv.data() + static_cast<size_t>(qkv_i) * d_vis, d_vis * sizeof(float));
              if (!bb || !kb) { ok = false; break; }
              lb.track(bb);
              lb.defer_bias(kb, outs[qkv_i], bb, n_tok);
            }
          }
          if (ok) lb.flush_deferred_biases();
        }
      } else if (ok) {
        std::fprintf(stderr, "FATAL [VISION] missing attn_q or attn_qkv for layer %u\n", l);
        ok = false;
      }

      // Optional 2D Vision RoPE on Q and K + Bidirectional MHA + Output proj + residual
      if (ok && k_rope_2d && b_rope_cos && b_rope_sin) {
        lb.add_rw(k_rope_2d, {b_q, b_rope_cos, b_rope_sin}, {b_q, b_rope_cos, b_rope_sin}, {b_q}, 0, n_tok, 1);
        lb.add_rw(k_rope_2d, {b_k, b_rope_cos, b_rope_sin}, {b_k, b_rope_cos, b_rope_sin}, {b_k}, 0, n_tok, 1);
      }
      if (ok) {
        lb.add_rw(k_mha, {b_q, b_k, b_v, b_att, b_scale}, {b_q, b_k, b_v, b_scale}, {b_att}, 0, n_tok, 1);
        ok = enqueue_linear(lb, p + "attn_out.weight", p + "attn_out.bias", b_att, b_tmp, n_tok, d_vis, d_vis);
      }
      if (ok) lb.add_rw(k_add_res, {b_x, b_tmp}, {b_x, b_tmp}, {b_x}, 0, n_tok, 1);

      // Norm 2 + FFN (SwiGLU or GELU/QuickGELU) + residual
      if (ok) ok = enqueue_norm(lb, p + "ln2.weight", p + "ln2.bias", b_x, b_tmp, b_eps, n_tok, d_vis);
      if (ok && cfg.use_swiglu) {
        ok = enqueue_linear(lb, p + "ffn_gate.weight", p + "ffn_gate.bias", b_tmp, b_ff_gate, n_tok, d_ff, d_vis, true) &&
             enqueue_linear(lb, p + "ffn_up.weight", p + "ffn_up.bias", b_tmp, b_ff, n_tok, d_ff, d_vis, true);
        if (ok) {
          lb.flush_deferred_biases();
          lb.add_rw(k_ffn_act, {b_ff_gate, b_ff}, {b_ff_gate, b_ff}, {b_ff_gate}, 0, n_tok, 1);
          ok = enqueue_linear(lb, p + "ffn_down.weight", p + "ffn_down.bias", b_ff_gate, b_tmp, n_tok, d_vis, d_ff);
        }
      } else if (ok) {
        ok = enqueue_linear(lb, p + "ffn_up.weight", p + "ffn_up.bias", b_tmp, b_ff, n_tok, d_ff, d_vis);
        if (ok) {
          lb.add_rw(k_ffn_act, {b_ff}, {b_ff}, {b_ff}, 0, n_tok, 1);
          ok = enqueue_linear(lb, p + "ffn_down.weight", p + "ffn_down.bias", b_ff, b_tmp, n_tok, d_vis, d_ff);
        }
      }
      if (ok) lb.add_rw(k_add_res, {b_x, b_tmp}, {b_x, b_tmp}, {b_x}, 0, n_tok, 1);

      if (!ok) {
        lb.clear_ephemeral(gpu);
        std::fclose(fp);
        return false;
      }
      if (!flush_batch(lb)) {
        std::fclose(fp);
        return false;
      }
    }

    // Free ViT scratchpads before projector
    gpu.free_now(b_q);
    gpu.free_now(b_k);
    gpu.free_now(b_v);
    gpu.free_now(b_att);
    gpu.free_now(b_ff);
    gpu.free_now(b_ff_gate);
    gpu.free_now(b_rope_cos);
    gpu.free_now(b_rope_sin);

    // Step C: Post-LN + Multimodal Projector -> [n_tok, proj_dim]
    if (cfg.has_post_ln) {
      if (!run_ln("v.post_ln.weight", "v.post_ln.bias", b_x, b_tmp, b_eps, n_tok, d_vis)) {
        std::fclose(fp);
        return false;
      }
      std::swap(b_x, b_tmp);
    }
    gpu.free_now(b_tmp);

    // Optional 2x2 spatial patch merge (4x token reduction for Qwen2.5-VL / Gemma 3/4 / SigLIP-2)
    hrx_hal_buffer_t* b_proj_in = b_x;
    uint32_t proj_n_tok = n_tok;
    uint32_t proj_in_d = d_vis;
    if (cfg.spatial_merge_size == 2 && grid_w >= 2 && grid_h >= 2 && (grid_w % 2u) == 0 && (grid_h % 2u) == 0) {
      proj_n_tok = (grid_w / 2u) * (grid_h / 2u);
      proj_in_d = 4u * d_vis;
      if (grid_w == grid_h && grid_w == cfg.grid_size()) {
        hrx_hal_buffer_t* b_merged = gpu.alloc(rt, static_cast<size_t>(proj_n_tok) * proj_in_d * sizeof(float));
        if (!b_merged) { std::fclose(fp); return false; }
        hrx_hal_kernel_t* kmerge = get_k(make_cfg(d_vis, proj_in_d, d_vis), "vis_spatial_merge_2x2_f32");
        if (!run_k_rw(kmerge, {b_x, b_merged}, {b_x}, {b_merged}, 0, 0, 0)) { std::fclose(fp); return false; }
        gpu.free_now(b_x);
        b_proj_in = b_merged;
      } else {
        // Non-square dynamic resolution 2x2 spatial merge permutation
        std::vector<float> host_x(static_cast<size_t>(n_tok) * d_vis);
        if (hrx_hal_buffer_download(rt, b_x, host_x.data(), host_x.size() * sizeof(float), cerr, sizeof(cerr)) != 0) {
          std::fclose(fp);
          return false;
        }
        gpu.free_now(b_x);
        const uint32_t cls_skip = cfg.has_class_embd ? 1u : 0u;
        const uint32_t og_w = grid_w / 2u;
        const uint32_t og_h = grid_h / 2u;
        std::vector<float> merged(static_cast<size_t>(proj_n_tok) * proj_in_d, 0.0f);
        for (uint32_t oy = 0; oy < og_h; ++oy) {
          for (uint32_t ox = 0; ox < og_w; ++ox) {
            float* dst = merged.data() + static_cast<size_t>(oy * og_w + ox) * proj_in_d;
            for (uint32_t dy = 0; dy < 2; ++dy) {
              for (uint32_t dx = 0; dx < 2; ++dx) {
                uint32_t it = cls_skip + (oy * 2u + dy) * grid_w + (ox * 2u + dx);
                std::memcpy(dst + static_cast<size_t>(dy * 2u + dx) * d_vis,
                            host_x.data() + static_cast<size_t>(it) * d_vis,
                            static_cast<size_t>(d_vis) * sizeof(float));
              }
            }
          }
        }
        b_proj_in = upload_raw(merged.data(), merged.size() * sizeof(float));
        if (!b_proj_in) { std::fclose(fp); return false; }
      }
    }

    // Optional Gemma 3/4 SigLIP-2 projector RMSNorm (mm.soft_emb_norm.weight)
    if (tmeta.find("mm.soft_emb_norm.weight") != tmeta.end()) {
      std::vector<float> sn_w;
      if (!read_tensor_f32(fp, "mm.soft_emb_norm.weight", sn_w)) { std::fclose(fp); return false; }
      hrx_hal_buffer_t* b_sn_w = upload_raw(sn_w.data(), sn_w.size() * sizeof(float));
      hrx_hal_buffer_t* b_sn_out = gpu.alloc(rt, static_cast<size_t>(proj_n_tok) * proj_in_d * sizeof(float));
      hrx_hal_kernel_t* k_sn = get_k(make_cfg(proj_in_d, proj_in_d, proj_in_d), "vis_rmsnorm_f32");
      bool ok = b_sn_w && b_sn_out && k_sn &&
                run_k_rw(k_sn, {b_proj_in, b_sn_w, b_sn_out, b_eps}, {b_proj_in, b_sn_w, b_eps}, {b_sn_out}, proj_n_tok, 1, 1);
      gpu.free_now(b_sn_w);
      if (!ok) { std::fclose(fp); return false; }
      gpu.free_now(b_proj_in);
      b_proj_in = b_sn_out;
    }

    hrx_hal_buffer_t* b_proj_out = nullptr;
    uint32_t out_dim = cfg.proj_dim;

    if (tmeta.find("mm.0.weight") != tmeta.end() && tmeta.find("mm.2.weight") != tmeta.end()) {
      const uint32_t mid_dim = static_cast<uint32_t>(tmeta.at("mm.0.weight").dims[1]);
      out_dim = static_cast<uint32_t>(tmeta.at("mm.2.weight").dims[1]);
      hrx_hal_buffer_t* b_p0 = gpu.alloc(rt, static_cast<size_t>(proj_n_tok) * mid_dim * sizeof(float));
      b_proj_out = gpu.alloc(rt, static_cast<size_t>(proj_n_tok) * out_dim * sizeof(float));
      if (!b_p0 || !b_proj_out) { std::fclose(fp); return false; }
      if (!run_linear("mm.0.weight", "mm.0.bias", b_proj_in, b_p0, proj_n_tok, mid_dim, proj_in_d)) {
        std::fclose(fp);
        return false;
      }
      hrx_hal_kernel_t* kgelu = get_k(make_cfg(mid_dim, mid_dim, proj_in_d), "vis_gelu_tanh_f32");
      if (!run_k_rw(kgelu, {b_p0}, {b_p0}, {b_p0}, 0, proj_n_tok, 1)) { std::fclose(fp); return false; }
      if (!run_linear("mm.2.weight", "mm.2.bias", b_p0, b_proj_out, proj_n_tok, out_dim, mid_dim)) {
        std::fclose(fp);
        return false;
      }
      gpu.free_now(b_p0);
    } else if (tmeta.find("mm.input_projection.weight") != tmeta.end()) {
      out_dim = static_cast<uint32_t>(tmeta.at("mm.input_projection.weight").dims[1]);
      b_proj_out = gpu.alloc(rt, static_cast<size_t>(proj_n_tok) * out_dim * sizeof(float));
      if (!b_proj_out) { std::fclose(fp); return false; }
      if (!run_linear("mm.input_projection.weight", "mm.input_projection.bias", b_proj_in, b_proj_out, proj_n_tok, out_dim, proj_in_d)) {
        std::fclose(fp);
        return false;
      }
    } else if (tmeta.find("mm.0.weight") != tmeta.end()) {
      out_dim = static_cast<uint32_t>(tmeta.at("mm.0.weight").dims[1]);
      b_proj_out = gpu.alloc(rt, static_cast<size_t>(proj_n_tok) * out_dim * sizeof(float));
      if (!b_proj_out) { std::fclose(fp); return false; }
      if (!run_linear("mm.0.weight", "mm.0.bias", b_proj_in, b_proj_out, proj_n_tok, out_dim, proj_in_d)) {
        std::fclose(fp);
        return false;
      }
    } else {
      // Identity passthrough if no projector tensor
      b_proj_out = b_proj_in;
      out_dim = proj_in_d;
    }

    out_embeds.resize(static_cast<size_t>(proj_n_tok) * out_dim);
    if (hrx_hal_buffer_download(rt, b_proj_out, out_embeds.data(),
                                out_embeds.size() * sizeof(float), cerr, sizeof(cerr)) != 0) {
      std::fprintf(stderr, "FATAL [VISION] download embeddings: %s\n", cerr);
      std::fclose(fp);
      return false;
    }

    std::fclose(fp);
    out_n_tokens = proj_n_tok;
    out_llm_dim = out_dim;
    if (out_gpu_us) *out_gpu_us = total_gpu_us;

    if (log_fp) {
      std::fprintf(log_fp,
                   "[VISION] streaming encode complete: img=%ux%u -> %u tokens x %u dim, layers=%u, submits=%u, gpu=%.2f ms (0 B buffer VRAM retained, cached_kernels=%zu)\n",
                   img.width, img.height, out_n_tokens, out_llm_dim, cfg.n_layer, total_submits, total_gpu_us / 1000.0, kernel_cache_.size());
    }
    return true;  // ~ScopedGpu() frees ALL remaining vision VRAM buffers & kernels here
  }

  // Multi-image streaming encoder with optional host-RAM LRU cache (0 B permanent VRAM).
  bool encode_images_streaming(hrx_hal_runtime_t* rt,
                               const std::string& kernel_dir,
                               const std::vector<std::string>& image_paths,
                               std::vector<float>& out_embeds,
                               uint32_t& out_n_tokens,
                               uint32_t& out_llm_dim,
                               double* out_gpu_us = nullptr,
                               FILE* log_fp = nullptr,
                               VisionEmbedCache* cache = nullptr,
                               uint32_t* out_cache_hits = nullptr,
                               std::vector<uint32_t>* out_per_image_tokens = nullptr,
                               uint32_t max_pixels = 0) const {
    out_embeds.clear();
    if (out_per_image_tokens) out_per_image_tokens->clear();
    out_n_tokens = 0;
    out_llm_dim = 0;
    double sum_gpu_us = 0.0;
    uint32_t hits = 0;
    for (const auto& img_ref : image_paths) {
      std::vector<float> single_emb;
      uint32_t nt = 0, ld = 0;
      uint64_t key = cache ? VisionEmbedCache::make_key(gguf_path, img_ref, max_pixels) : 0;
      if (cache && cache->get(key, single_emb, nt, ld)) {
        ++hits;
      } else {
        double gu = 0.0;
        if (!encode_image_streaming(rt, kernel_dir, img_ref, single_emb, nt, ld, &gu, log_fp, max_pixels)) {
          return false;
        }
        sum_gpu_us += gu;
        if (cache) cache->put(key, single_emb, nt, ld);
      }
      if (out_llm_dim == 0) out_llm_dim = ld;
      else if (out_llm_dim != ld) {
        std::fprintf(stderr, "FATAL [VISION] multi-image dim mismatch (%u vs %u)\n", ld, out_llm_dim);
        return false;
      }
      out_embeds.insert(out_embeds.end(), single_emb.begin(), single_emb.end());
      if (out_per_image_tokens) out_per_image_tokens->push_back(nt);
      out_n_tokens += nt;
    }
    if (out_gpu_us) *out_gpu_us = sum_gpu_us;
    if (out_cache_hits) *out_cache_hits = hits;
    return !image_paths.empty();
  }
};

}  // namespace strata::vision
