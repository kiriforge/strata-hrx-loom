#pragma once
// Lossless RP_Q4_IQ3S (136 B / 256 elements, 4B-aligned, zero interleave, zero LUT)
// converter for GGML IQ3_S (type 21).
//
// Layout (RepackIq3sBlock, 136 bytes):
//   offset   0..  3: float d_super (pre-converted FP32 super-block scale)
//   offset   4..  7: uint32_t sc8  (8 x 4-bit sub-block scales n in 0..15; real scale = 2*n+1)
//   offset   8..135: uint8_t qs[128] (8 sub-blocks x 16 bytes)
//     For each sub-block sb=0..7 and i=0..15 (c = (v + 15) / 2 in 0..15):
//       lo4 (qs[sb*16+i] & 0xF) = element i       (0..15)
//       hi4 (qs[sb*16+i] >> 4)  = element 16 + i  (16..31)
//
// Exact LUT-free decoding: val = 2*c - 15 (+-{1,3,5,7,9,11,13,15})

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "ggml_quant_tables_all.h"

namespace strata::repack {

struct RepackIq3sBlock {
  float d_super;
  uint32_t sc8;
  uint8_t qs[128];
};
static_assert(sizeof(RepackIq3sBlock) == 136, "RepackIq3sBlock must be 136 bytes");

constexpr uint32_t kIq3sTypeId = 21u;
constexpr size_t kIq3sSrcBlockBytes = 110u;
constexpr size_t kIq3sRpBlockBytes = sizeof(RepackIq3sBlock); // 136
constexpr size_t kIq3sRpDeltaBytes = kIq3sRpBlockBytes - kIq3sSrcBlockBytes; // +26 B / 256w

inline float rp_fp16_to_f32(uint16_t h) noexcept {
  uint32_t s = (uint32_t)(h >> 15) << 31;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x3FFu;
  uint32_t u = 0;
  if (e == 0) {
    if (m != 0) {
      e = 127 - 15 + 1;
      while ((m & 0x400u) == 0) { m <<= 1; e--; }
      m &= 0x3FFu;
      u = s | (e << 23) | (m << 13);
    } else {
      u = s;
    }
  } else if (e == 31) {
    u = s | (0xFFu << 23) | (m << 13);
  } else {
    u = s | ((e + 127 - 15) << 23) | (m << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint8_t encode_iq3s_val(int8_t mag, bool neg) noexcept {
  int v = neg ? -(int)mag : (int)mag; // {-15,-13,...,-1,1,...,13,15}
  return (uint8_t)((v + 15) / 2);     // 0..15
}

inline int8_t decode_iq3s_code(uint8_t c) noexcept {
  return (int8_t)(2 * (int)c - 15);
}

inline void repack_iq3s_block_to_rp136(const uint8_t* blk, RepackIq3sBlock& dst) noexcept {
  uint16_t dh = 0;
  std::memcpy(&dh, blk, 2);
  dst.d_super = rp_fp16_to_f32(dh);
  const uint8_t* qs = blk + 2;
  const uint8_t* qh = blk + 66;
  const uint8_t* sg = blk + 74;
  const uint8_t* sc = blk + 106;
  uint32_t sc8 = 0u;
  std::memcpy(&sc8, sc, 4);
  dst.sc8 = sc8;

  for (int sb = 0; sb < 8; ++sb) {
    uint8_t qhb = qh[sb];
    uint8_t cbuf[32];
    for (int half = 0; half < 2; ++half) {
      int word = sb * 2 + half;
      for (int k = 0; k < 4; ++k) {
        uint32_t lo = qs[word * 4 + k];
        uint32_t hi = (uint32_t)((qhb >> (half * 4 + k)) & 1u) << 8;
        uint32_t gw = kIq3sGridU32[lo | hi];
        uint8_t sgn = (uint8_t)((sg[word * 2 + (k / 2)] >> ((k & 1) * 4)) & 0xFu);
        int base = half * 16 + k * 4;
        for (int m = 0; m < 4; ++m) {
          int8_t mag = (int8_t)((gw >> (8 * m)) & 0xFFu);
          bool neg = ((sgn >> m) & 1u) != 0;
          cbuf[base + m] = encode_iq3s_val(mag, neg);
        }
      }
    }
    // Q4_K-compatible contiguous packing: lo4 = elem[0..15], hi4 = elem[16..31]
    for (int i = 0; i < 16; ++i) {
      dst.qs[sb * 16 + i] = (uint8_t)((cbuf[i] & 0xFu) | ((cbuf[16 + i] & 0xFu) << 4));
    }
  }
}

inline bool repack_iq3s_to_rp136_parallel(const uint8_t* src, size_t n_blocks,
                                          std::vector<uint8_t>& out, int max_threads = 0) {
  out.resize(n_blocks * sizeof(RepackIq3sBlock));
  if (n_blocks == 0) return true;
  auto* dst = reinterpret_cast<RepackIq3sBlock*>(out.data());
  auto work = [&](size_t b0, size_t b1) {
    for (size_t b = b0; b < b1; ++b) {
      repack_iq3s_block_to_rp136(src + b * kIq3sSrcBlockBytes, dst[b]);
    }
  };
  int nt = max_threads > 0 ? max_threads : (int)std::thread::hardware_concurrency();
  if (nt < 1) nt = 1;
  if (n_blocks < 1024 || nt == 1) {
    work(0, n_blocks);
    return true;
  }
  if ((size_t)nt > n_blocks) nt = (int)n_blocks;
  std::vector<std::thread> ths;
  ths.reserve((size_t)nt);
  size_t chunk = (n_blocks + (size_t)nt - 1) / (size_t)nt;
  for (int t = 0; t < nt; ++t) {
    size_t b0 = (size_t)t * chunk;
    if (b0 >= n_blocks) break;
    size_t b1 = std::min(n_blocks, b0 + chunk);
    ths.emplace_back(work, b0, b1);
  }
  for (auto& th : ths) th.join();
  return true;
}

inline bool dequant_rp_iq3s_row_f32(const uint8_t* src, size_t cols, float* out) noexcept {
  if ((cols % 256) != 0) return false;
  size_t nblk = cols / 256;
  const auto* blocks = reinterpret_cast<const RepackIq3sBlock*>(src);
  for (size_t b = 0; b < nblk; ++b) {
    const auto& blk = blocks[b];
    float* y = out + b * 256;
    for (int sb = 0; sb < 8; ++sb) {
      uint32_t sc_nib = (blk.sc8 >> (4 * sb)) & 0xFu;
      float scale = blk.d_super * (float)(1u + 2u * sc_nib);
      for (int i = 0; i < 16; ++i) {
        uint8_t byte = blk.qs[sb * 16 + i];
        y[sb * 32 + i]      = scale * (float)decode_iq3s_code((uint8_t)(byte & 0xFu));
        y[sb * 32 + 16 + i] = scale * (float)decode_iq3s_code((uint8_t)(byte >> 4));
      }
    }
  }
  return true;
}

} // namespace strata::repack
