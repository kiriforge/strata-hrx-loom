#pragma once
// CPU builder for Qwen4 MTP 1-bit Sign Shortlist index (lossless 248K draft lm_head).
// Matches kernels/qwen4_mtp_shortlist_gfx12.loom bit-packing layout 1:1.
//
// In @mtp_sl_score_blocks:
//   signs layout: [64][vocab] uint32_t  (signs[w * vocab + col])
//   For w in [0, 64), half in {0, 1}, r in [0, 4), q in [0, 4):
//     dim = w * 32 + half * 16 + r * 4 + q
//     bit = q * 8 + half * 4 + r
//   Bit = 1 iff fwht128(row)[dim] >= 0.0f.
//   row_scale[col] = mean(|fwht128(row)|) = (sum |w_rot|) / dim.
//
// Verify step ALWAYS uses full vocab output.weight, so this is strictly lossless.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace strata::msl {

constexpr uint32_t kDim = 2048;
constexpr uint32_t kWordsPerCol = kDim / 32;  // 64
constexpr uint32_t kDefaultBlk = 128;
constexpr uint32_t kDefaultTopkBlks = 128;

constexpr uint32_t kGgmlTypeQ5K = 13;
constexpr uint32_t kGgmlTypeQ6K = 14;

inline float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h >> 15) << 31;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 127 - 14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      out = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

inline uint16_t read_u16_le(const uint8_t* p) {
  return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

// Match GGML get_scale_min_k4 for Q4_K / Q5_K (j in [0, 8)).
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63u;
    m = q[j + 4] & 63u;
  } else {
    d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

// Dequantize one row of Q6_K (n_cols must be multiple of 256).
// Block layout (210 B / 256 elems): ql[128], qh[64], scales[16] (i8), d (f16).
inline void dequant_row_q6_k(const uint8_t* row_ptr, uint32_t n_cols, float* out) {
  const uint32_t nb = n_cols / 256;
  for (uint32_t b = 0; b < nb; ++b) {
    const uint8_t* blk = row_ptr + (size_t)b * 210;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = f16_to_f32(read_u16_le(blk + 208));
    float* y = out + (size_t)b * 256;

    for (int n = 0; n < 256; n += 128) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int8_t q1 = (int8_t)((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
        const int8_t q2 = (int8_t)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
        const int8_t q3 = (int8_t)((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
        const int8_t q4 = (int8_t)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;
        y[l +  0] = d * sc[is + 0] * q1;
        y[l + 32] = d * sc[is + 2] * q2;
        y[l + 64] = d * sc[is + 4] * q3;
        y[l + 96] = d * sc[is + 6] * q4;
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

// Dequantize one row of Q5_K (n_cols must be multiple of 256).
// Block layout (176 B / 256 elems): d (f16), dmin (f16), scales[12], qh[32], qs[128].
inline void dequant_row_q5_k(const uint8_t* row_ptr, uint32_t n_cols, float* out) {
  const uint32_t nb = n_cols / 256;
  for (uint32_t b = 0; b < nb; ++b) {
    const uint8_t* blk = row_ptr + (size_t)b * 176;
    const float d = f16_to_f32(read_u16_le(blk));
    const float dmin = f16_to_f32(read_u16_le(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* ql = blk + 48;
    float* y = out + (size_t)b * 256;

    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
      uint8_t sc, m;
      get_scale_min_k4(is + 0, scales, sc, m);
      const float d1 = d * sc;
      const float m1 = dmin * m;
      get_scale_min_k4(is + 1, scales, sc, m);
      const float d2 = d * sc;
      const float m2 = dmin * m;
      for (int l = 0; l < 32; ++l) {
        y[l] = d1 * ((ql[l] & 0xFu) + ((qh[l] & u1) ? 16.0f : 0.0f)) - m1;
      }
      for (int l = 0; l < 32; ++l) {
        y[l + 32] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16.0f : 0.0f)) - m2;
      }
      y += 64;
      ql += 32;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
  }
}

// Normalized in-place 128-element Fast Walsh-Hadamard Transform.
inline void fwht128_inplace(float* v) {
  for (int h = 1; h < 128; h <<= 1) {
    for (int i = 0; i < 128; i += h * 2) {
      for (int j = i; j < i + h; ++j) {
        const float a = v[j];
        const float b = v[j + h];
        v[j] = a + b;
        v[j + h] = a - b;
      }
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  for (int i = 0; i < 128; ++i) v[i] *= kInvSqrt128;
}

inline void fwht128_blocks(float* v, uint32_t dim) {
  for (uint32_t off = 0; off < dim; off += 128) {
    fwht128_inplace(v + off);
  }
}

// Pack one rotated row (len = kDim) into signs[w * vocab + col] matching @mtp_sl_score_blocks.
inline void pack_signs_col(const float* w_rot, uint32_t col, uint32_t vocab, uint32_t* signs) {
  for (uint32_t w = 0; w < kWordsPerCol; ++w) {
    uint32_t bits = 0;
    const uint32_t base = w * 32;
    for (uint32_t half = 0; half < 2; ++half) {
      for (uint32_t r = 0; r < 4; ++r) {
        for (uint32_t q = 0; q < 4; ++q) {
          const uint32_t d = base + half * 16 + r * 4 + q;
          if (w_rot[d] >= 0.0f) {
            const uint32_t bit = q * 8 + half * 4 + r;
            bits |= (1u << bit);
          }
        }
      }
    }
    signs[(size_t)w * vocab + col] = bits;
  }
}

struct ShortlistIndex {
  uint32_t vocab = 0;
  uint32_t dim = kDim;
  std::vector<uint32_t> signs;    // [64][vocab]
  std::vector<float> row_scale;   // [vocab]
};

// Build shortlist index from raw quantized output.weight (Q6_K or Q5_K, dim=2048).
inline bool build_shortlist_index(const uint8_t* raw_w, uint32_t ggml_type,
                                  uint32_t dim, uint32_t vocab,
                                  ShortlistIndex& out, int n_threads = 0) {
  if (!raw_w || dim != kDim || vocab == 0) return false;
  uint64_t row_bytes = 0;
  if (ggml_type == kGgmlTypeQ6K) row_bytes = (uint64_t)(dim / 256) * 210;
  else if (ggml_type == kGgmlTypeQ5K) row_bytes = (uint64_t)(dim / 256) * 176;
  else return false;

  out.vocab = vocab;
  out.dim = dim;
  out.signs.assign((size_t)kWordsPerCol * vocab, 0u);
  out.row_scale.assign(vocab, 0.0f);

  if (n_threads <= 0) {
    unsigned hw = std::thread::hardware_concurrency();
    n_threads = (int)std::clamp(hw ? hw : 4u, 1u, 16u);
  }
  n_threads = std::min<int>(n_threads, (int)std::max<uint32_t>(1u, vocab));

  auto worker = [&](int tid) {
    std::vector<float> row(dim);
    const uint32_t c_start = (uint32_t)(((uint64_t)vocab * tid) / n_threads);
    const uint32_t c_end = (uint32_t)(((uint64_t)vocab * (tid + 1)) / n_threads);
    for (uint32_t col = c_start; col < c_end; ++col) {
      const uint8_t* rp = raw_w + (size_t)col * row_bytes;
      if (ggml_type == kGgmlTypeQ6K) dequant_row_q6_k(rp, dim, row.data());
      else                           dequant_row_q5_k(rp, dim, row.data());
      fwht128_blocks(row.data(), dim);
      double abs_sum = 0.0;
      for (uint32_t d = 0; d < dim; ++d) abs_sum += std::fabs((double)row[d]);
      out.row_scale[col] = (float)(abs_sum / (double)dim);
      pack_signs_col(row.data(), col, vocab, out.signs.data());
    }
  };

  if (n_threads == 1) {
    worker(0);
  } else {
    std::vector<std::thread> ts;
    ts.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
    for (auto& th : ts) th.join();
  }
  return true;
}

// Reference scorer matching GPU kernels (@mtp_sl_wht_quant_x + @mtp_sl_score_blocks).
inline std::vector<float> ref_score_cols(const ShortlistIndex& idx, const float* x_f32) {
  std::vector<float> xw(x_f32, x_f32 + kDim);
  fwht128_blocks(xw.data(), kDim);
  float peak = 0.0f;
  for (uint32_t d = 0; d < kDim; ++d) {
    float a = std::isfinite(xw[d]) ? std::fabs(xw[d]) : 0.0f;
    peak = std::max(peak, a);
  }
  const float scale = 127.0f / std::max(peak, 1.0e-10f);
  std::vector<int8_t> xq(kDim);
  int32_t xsum = 0;
  for (uint32_t d = 0; d < kDim; ++d) {
    float v = std::isfinite(xw[d]) ? (xw[d] * scale) : 0.0f;
    int32_t q = (int32_t)std::lround(std::clamp(v, -127.0f, 127.0f));
    q = std::clamp(q, -127, 127);
    xq[d] = (int8_t)q;
    xsum += q;
  }
  std::vector<float> scores(idx.vocab, -std::numeric_limits<float>::infinity());
  for (uint32_t col = 0; col < idx.vocab; ++col) {
    int32_t acc = 0;
    for (uint32_t w = 0; w < kWordsPerCol; ++w) {
      const uint32_t bits = idx.signs[(size_t)w * idx.vocab + col];
      const uint32_t base = w * 32;
      for (uint32_t half = 0; half < 2; ++half) {
        for (uint32_t r = 0; r < 4; ++r) {
          const uint32_t mask = (bits >> (half * 4 + r)) & 0x01010101u;
          for (uint32_t q = 0; q < 4; ++q) {
            const uint32_t bval = (mask >> (q * 8)) & 1u;
            acc += (int32_t)bval * (int32_t)xq[base + half * 16 + r * 4 + q];
          }
        }
      }
    }
    scores[col] = (float)(2 * acc - xsum) * idx.row_scale[col];
  }
  return scores;
}

}  // namespace strata::msl
