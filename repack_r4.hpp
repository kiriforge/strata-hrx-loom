#pragma once
// Lossless RDNA4 repack converters:
//   - RP_Q4_IQ3S   (136 B / 256w, type 21, +26 B delta, zero LUT)
//   - RP_Q3_IQ2S   (108 B / 256w, type 22, +26 B delta, 1-op v_perm_b32 LUT)
//   - RP_Q4_IQ3XXS (136 B / 256w, type 18, +38 B delta, 3-op v_perm_b32 LUT)
//
// RP_Q4_IQ3S layout (RepackIq3sBlock, 136 bytes):
//   offset   0..  3: float d_super (pre-converted FP32 super-block scale)
//   offset   4..  7: uint32_t sc8  (8 x 4-bit sub-block scales n in 0..15; real scale = 2*n+1)
//   offset   8..135: uint8_t qs[128] (8 sub-blocks x 16 bytes)
//     For each sub-block sb=0..7 and i=0..15 (c = (v + 15) / 2 in 0..15):
//       lo4 (qs[sb*16+i] & 0xF) = element i       (0..15)
//       hi4 (qs[sb*16+i] >> 4)  = element 16 + i  (16..31)
//
// RP_Q3_IQ2S layout (RepackIq2sBlock, 108 bytes):
//   offset   0..  3: float d_super (fp16(d) * 0.125f)
//   offset   4.. 11: uint8_t sc[8] (lo4 = s0 [0..15], hi4 = s1 [16..31]; real scale = 2*s+1)
//   offset  12..107: uint8_t qs[96] (8 sub-blocks x 12 bytes = 3 x u32 u0, u1, u2)
//     3-bit code c in 0..5 -> {-43,-25,-8,+8,+25,+43} (0xD5,0xE7,0xF8,0x08,0x19,0x2B)
//     u0 byte j (0..3): bits 0..2 = c[j],    bits 3..5 = c[4+j],  bits 6..7 = c[16+j] & 3
//     u1 byte j (0..3): bits 0..2 = c[8+j],  bits 3..5 = c[12+j], bit 6 = (c[16+j]>>2)&1, bit 7 = (c[20+j]>>2)&1
//     u2 byte j (0..3): bits 0..2 = c[24+j], bits 3..5 = c[28+j], bits 6..7 = c[20+j] & 3
//
// RP_Q4_IQ3XXS layout (RepackIq3xxsBlock, 136 bytes):
//   offset   0..  3: float d_super (fp16(d) * 0.5f)
//   offset   4..  7: uint32_t sc8  (8 x 4-bit scales n in 0..15; real scale = 2*n+1)
//   offset   8..135: uint8_t qs[128] (same nibble packing as RP_Q4_IQ3S)
//     4-bit code c in 0..15 -> {-31,-26,-22,-18,-14,-10,-6,-2,+2,+6,+10,+14,+18,+22,+26,+31}

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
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

struct RepackIq2sBlock {
  float d_super;
  uint8_t sc[8];
  uint8_t qs[96];
};
static_assert(sizeof(RepackIq2sBlock) == 108, "RepackIq2sBlock must be 108 bytes");

constexpr uint32_t kIq2sTypeId = 22u;
constexpr size_t kIq2sSrcBlockBytes = 82u;
constexpr size_t kIq2sRpBlockBytes = sizeof(RepackIq2sBlock); // 108
constexpr size_t kIq2sRpDeltaBytes = kIq2sRpBlockBytes - kIq2sSrcBlockBytes; // +26 B / 256w

struct RepackIq3xxsBlock {
  float d_super;
  uint32_t sc8;
  uint8_t qs[128];
};
static_assert(sizeof(RepackIq3xxsBlock) == 136, "RepackIq3xxsBlock must be 136 bytes");

constexpr uint32_t kIq3xxsTypeId = 18u;
constexpr size_t kIq3xxsSrcBlockBytes = 98u;
constexpr size_t kIq3xxsRpBlockBytes = sizeof(RepackIq3xxsBlock); // 136
constexpr size_t kIq3xxsRpDeltaBytes = kIq3xxsRpBlockBytes - kIq3xxsSrcBlockBytes; // +38 B / 256w

// Repack priority: IQ2_S (22, 1-op v_perm) -> IQ3_XXS (18, 3-op v_perm) -> IQ3_S (21, zero-LUT).
inline int repack_type_priority(uint32_t type) noexcept {
  if (type == kIq2sTypeId) return 0;
  if (type == kIq3xxsTypeId) return 1;
  if (type == kIq3sTypeId) return 2;
  return 99;
}

// Parse STRATA_HRX_REPACK_TYPES (e.g. "all", "21", "22", "22,18", "0").
// Bit 0: IQ2_S(22), Bit 1: IQ3_XXS(18), Bit 2: IQ3_S(21).
inline uint32_t parse_repack_type_mask(const char* env) noexcept {
  if (!env || env[0] == '\0') return 0x7u;
  std::string s(env);
  if (s == "all" || s == "ALL") return 0x7u;
  if (s == "0" || s == "none" || s == "off") return 0u;
  uint32_t mask = 0u;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    if (tok == "22" || tok == "iq2_s" || tok == "IQ2_S") mask |= (1u << 0);
    else if (tok == "18" || tok == "iq3_xxs" || tok == "IQ3_XXS") mask |= (1u << 1);
    else if (tok == "21" || tok == "iq3_s" || tok == "IQ3_S") mask |= (1u << 2);
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return mask;
}

inline bool is_repack_type_allowed(uint32_t mask, uint32_t type) noexcept {
  if (type == kIq2sTypeId) return (mask & (1u << 0)) != 0;
  if (type == kIq3xxsTypeId) return (mask & (1u << 1)) != 0;
  if (type == kIq3sTypeId) return (mask & (1u << 2)) != 0;
  return false;
}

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

// Reusable header-only thread pool for block-range repack workloads.
// Uses (b0, b1) static chunk ranges, zero per-job heap allocation, and keeps
// worker threads alive across tensors to eliminate std::thread create/join overhead.
// Calling thread executes chunk 0 while (nt - 1) workers execute chunks 1..nt-1.
class RepackThreadPool {
 public:
  explicit RepackThreadPool(int num_threads = 0) {
    int total = num_threads > 0 ? num_threads : static_cast<int>(std::thread::hardware_concurrency());
    if (total < 1) total = 1;
    int num_workers = total - 1;
    workers_.reserve(static_cast<size_t>(num_workers));
    try {
      for (int i = 0; i < num_workers; ++i) {
        workers_.emplace_back([this] { worker_loop(); });
      }
    } catch (...) {
      shutdown();
      throw;
    }
  }

  ~RepackThreadPool() noexcept { shutdown(); }

  RepackThreadPool(const RepackThreadPool&) = delete;
  RepackThreadPool& operator=(const RepackThreadPool&) = delete;
  RepackThreadPool(RepackThreadPool&&) = delete;
  RepackThreadPool& operator=(RepackThreadPool&&) = delete;

  int thread_count() const noexcept {
    return static_cast<int>(workers_.size()) + 1;
  }

  template <typename Fn>
  void parallel_for(size_t n_blocks, Fn&& fn, int max_threads = 0) {
    if (n_blocks == 0) return;

    const int pool_threads = thread_count();
    int nt = (max_threads > 0 && max_threads < pool_threads) ? max_threads : pool_threads;
    if (nt < 1) nt = 1;

    // Preserve existing single-thread threshold to avoid wakeup overhead on tiny tensors.
    if (n_blocks < 1024 || nt == 1 || workers_.empty()) {
      fn(0, n_blocks);
      return;
    }
    if (static_cast<size_t>(nt) > n_blocks) nt = static_cast<int>(n_blocks);

    const size_t chunk = (n_blocks + static_cast<size_t>(nt) - 1) / static_cast<size_t>(nt);
    const size_t actual_nt = (n_blocks + chunk - 1) / chunk;
    if (actual_nt <= 1) {
      fn(0, n_blocks);
      return;
    }

    using FnType = std::remove_reference_t<Fn>;
    TaskThunk thunk = [](void* ctx, size_t b0, size_t b1) {
      (*static_cast<FnType*>(ctx))(b0, b1);
    };
    void* ctx = static_cast<void*>(std::addressof(fn));

    // Serialize concurrent submissions on the same pool instance.
    std::lock_guard<std::mutex> call_lk(call_mu_);

    {
      std::lock_guard<std::mutex> lk(mu_);
      job_thunk_ = thunk;
      job_ctx_ = ctx;
      job_n_blocks_ = n_blocks;
      job_chunk_ = chunk;
      job_active_workers_ = actual_nt - 1;
      remaining_workers_ = job_active_workers_;
      next_worker_idx_ = 0;
      job_exception_ = nullptr;
      ++generation_;
    }
    cv_work_.notify_all();

    std::exception_ptr caller_ex;
    try {
      fn(0, std::min(n_blocks, chunk));
    } catch (...) {
      caller_ex = std::current_exception();
    }

    std::exception_ptr rethrow_ex;
    {
      std::unique_lock<std::mutex> lk(mu_);
      if (caller_ex && !job_exception_) {
        job_exception_ = std::move(caller_ex);
      }
      cv_done_.wait(lk, [this] { return remaining_workers_ == 0; });
      job_thunk_ = nullptr;
      job_ctx_ = nullptr;
      rethrow_ex = std::move(job_exception_);
      job_exception_ = nullptr;
    }

    if (rethrow_ex) {
      std::rethrow_exception(rethrow_ex);
    }
  }

 private:
  using TaskThunk = void (*)(void* ctx, size_t b0, size_t b1);

  void shutdown() noexcept {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
    workers_.clear();
  }

  void worker_loop() noexcept {
    uint64_t seen_gen = 0;
    for (;;) {
      TaskThunk thunk = nullptr;
      void* ctx = nullptr;
      size_t b0 = 0;
      size_t b1 = 0;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_work_.wait(lk, [this, seen_gen] { return stop_ || generation_ != seen_gen; });
        if (stop_) return;
        seen_gen = generation_;
        if (next_worker_idx_ >= job_active_workers_) {
          continue;
        }
        const size_t slot = ++next_worker_idx_; // 1..job_active_workers_
        b0 = slot * job_chunk_;
        b1 = std::min(job_n_blocks_, b0 + job_chunk_);
        thunk = job_thunk_;
        ctx = job_ctx_;
      }

      std::exception_ptr captured;
      if (b0 < b1) {
        try {
          thunk(ctx, b0, b1);
        } catch (...) {
          captured = std::current_exception();
        }
      }

      {
        std::lock_guard<std::mutex> lk(mu_);
        if (captured && !job_exception_) {
          job_exception_ = std::move(captured);
        }
        if (--remaining_workers_ == 0) {
          cv_done_.notify_one();
        }
      }
    }
  }

  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;

  uint64_t generation_ = 0;
  bool stop_ = false;
  TaskThunk job_thunk_ = nullptr;
  void* job_ctx_ = nullptr;
  size_t job_n_blocks_ = 0;
  size_t job_chunk_ = 0;
  size_t job_active_workers_ = 0;
  size_t remaining_workers_ = 0;
  size_t next_worker_idx_ = 0;
  std::exception_ptr job_exception_;
};

template <typename Fn>
inline void dispatch_repack_ranges(size_t n_blocks, Fn fn, int max_threads,
                                   RepackThreadPool* pool) {
  if (pool != nullptr) {
    pool->parallel_for(n_blocks, fn, max_threads);
    return;
  }
  int nt = max_threads > 0 ? max_threads : (int)std::thread::hardware_concurrency();
  if (nt < 1) nt = 1;
  if (n_blocks < 1024 || nt == 1) {
    fn(0, n_blocks);
    return;
  }
  if ((size_t)nt > n_blocks) nt = (int)n_blocks;
  std::vector<std::thread> ths;
  ths.reserve((size_t)nt);
  size_t chunk = (n_blocks + (size_t)nt - 1) / (size_t)nt;
  try {
    for (int t = 0; t < nt; ++t) {
      size_t b0 = (size_t)t * chunk;
      if (b0 >= n_blocks) break;
      size_t b1 = std::min(n_blocks, b0 + chunk);
      ths.emplace_back(fn, b0, b1);
    }
  } catch (...) {
    for (auto& th : ths) {
      if (th.joinable()) th.join();
    }
    throw;
  }
  for (auto& th : ths) th.join();
}

inline bool repack_iq3s_to_rp136_parallel(const uint8_t* src, size_t n_blocks,
                                          std::vector<uint8_t>& out, int max_threads = 0,
                                          RepackThreadPool* pool = nullptr) {
  out.resize(n_blocks * sizeof(RepackIq3sBlock));
  if (n_blocks == 0) return true;
  auto* dst = reinterpret_cast<RepackIq3sBlock*>(out.data());
  auto work = [&](size_t b0, size_t b1) {
    for (size_t b = b0; b < b1; ++b) {
      repack_iq3s_block_to_rp136(src + b * kIq3sSrcBlockBytes, dst[b]);
    }
  };
  dispatch_repack_ranges(n_blocks, work, max_threads, pool);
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

inline uint8_t encode_iq2s_val(int8_t mag, bool neg) noexcept {
  int v = neg ? -(int)mag : (int)mag; // {-43,-25,-8,+8,+25,+43}
  if (v <= -34) return 0u;
  if (v <= -16) return 1u;
  if (v < 0)    return 2u;
  if (v <= 16)  return 3u;
  if (v <= 34)  return 4u;
  return 5u;
}

inline int8_t decode_iq2s_code(uint8_t c) noexcept {
  static constexpr int8_t kLut[6] = {-43, -25, -8, 8, 25, 43};
  return (c < 6u) ? kLut[c] : 0;
}

inline uint8_t encode_iq3xxs_val(int8_t mag, bool neg) noexcept {
  // Source magnitudes are even {4,12,20,28,36,44,52,62}; divide by 2 -> {2,6,10,14,18,22,26,31}
  int m = ((int)mag) >> 1;
  int idx = 0; // 0..7 for magnitudes 2..31
  if (m >= 29) idx = 7;
  else if (m >= 24) idx = 6;
  else if (m >= 20) idx = 5;
  else if (m >= 16) idx = 4;
  else if (m >= 12) idx = 3;
  else if (m >= 8)  idx = 2;
  else if (m >= 4)  idx = 1;
  else idx = 0;
  return neg ? (uint8_t)(7 - idx) : (uint8_t)(8 + idx);
}

inline int8_t decode_iq3xxs_code(uint8_t c) noexcept {
  static constexpr int8_t kLut[16] = {
      -31, -26, -22, -18, -14, -10, -6, -2,
        2,   6,  10,  14,  18,  22, 26, 31};
  return kLut[c & 0xFu];
}

inline uint8_t rp_parity_sign8(uint32_t field7) noexcept {
  uint32_t f = field7 & 0x7Fu;
  uint32_t p = f ^ (f >> 4);
  p ^= (p >> 2);
  p ^= (p >> 1);
  return (uint8_t)(f | ((p & 1u) << 7));
}

inline void repack_iq2s_block_to_rp108(const uint8_t* blk, RepackIq2sBlock& dst) noexcept {
  uint16_t dh = 0;
  std::memcpy(&dh, blk, 2);
  dst.d_super = rp_fp16_to_f32(dh) * 0.125f;
  const uint8_t* qs = blk + 2;
  const uint8_t* sg = blk + 34;
  const uint8_t* qh = blk + 66;
  const uint8_t* sc = blk + 74;
  std::memcpy(dst.sc, sc, 8);

  for (int sb = 0; sb < 8; ++sb) {
    uint8_t qhb = qh[sb];
    uint8_t c[32];
    for (int l = 0; l < 4; ++l) {
      int sub = sb * 4 + l;
      uint32_t hi = (uint32_t)((qhb >> (2 * l)) & 3u) << 8;
      uint32_t gi = (uint32_t)qs[sub] | hi;
      uint32_t gw0 = kIq2sGridU32[gi * 2 + 0];
      uint32_t gw1 = kIq2sGridU32[gi * 2 + 1];
      uint8_t sgn = sg[sub];
      int base = l * 8;
      for (int m = 0; m < 4; ++m) {
        c[base + m + 0] = encode_iq2s_val((int8_t)((gw0 >> (8 * m)) & 0xFFu), ((sgn >> (m + 0)) & 1u) != 0);
        c[base + m + 4] = encode_iq2s_val((int8_t)((gw1 >> (8 * m)) & 0xFFu), ((sgn >> (m + 4)) & 1u) != 0);
      }
    }
    uint8_t* out = dst.qs + sb * 12;
    for (int j = 0; j < 4; ++j) {
      out[0 + j] = (uint8_t)((c[j] & 7u) | ((c[4 + j] & 7u) << 3) | ((c[16 + j] & 3u) << 6));
      out[4 + j] = (uint8_t)((c[8 + j] & 7u) | ((c[12 + j] & 7u) << 3) |
                             (((c[16 + j] >> 2) & 1u) << 6) | (((c[20 + j] >> 2) & 1u) << 7));
      out[8 + j] = (uint8_t)((c[24 + j] & 7u) | ((c[28 + j] & 7u) << 3) | ((c[20 + j] & 3u) << 6));
    }
  }
}

inline void repack_iq3xxs_block_to_rp136(const uint8_t* blk, RepackIq3xxsBlock& dst) noexcept {
  uint16_t dh = 0;
  std::memcpy(&dh, blk, 2);
  dst.d_super = rp_fp16_to_f32(dh) * 0.5f;
  const uint8_t* qs = blk + 2;
  const uint8_t* ss = blk + 66;
  uint32_t sc8 = 0u;

  for (int sb = 0; sb < 8; ++sb) {
    uint32_t aux = 0u;
    std::memcpy(&aux, ss + sb * 4, 4);
    sc8 |= ((aux >> 28) & 0xFu) << (4 * sb);
    uint8_t cbuf[32];
    for (int l = 0; l < 4; ++l) {
      uint8_t sg8 = rp_parity_sign8(aux >> (7 * l));
      uint32_t gw0 = kIq3xxsGridU32[qs[sb * 8 + l * 2 + 0]];
      uint32_t gw1 = kIq3xxsGridU32[qs[sb * 8 + l * 2 + 1]];
      int base = l * 8;
      for (int m = 0; m < 4; ++m) {
        cbuf[base + m + 0] = encode_iq3xxs_val((int8_t)((gw0 >> (8 * m)) & 0xFFu), ((sg8 >> (m + 0)) & 1u) != 0);
        cbuf[base + m + 4] = encode_iq3xxs_val((int8_t)((gw1 >> (8 * m)) & 0xFFu), ((sg8 >> (m + 4)) & 1u) != 0);
      }
    }
    for (int i = 0; i < 16; ++i) {
      dst.qs[sb * 16 + i] = (uint8_t)((cbuf[i] & 0xFu) | ((cbuf[16 + i] & 0xFu) << 4));
    }
  }
  dst.sc8 = sc8;
}

template <typename DstBlock, typename Fn>
inline bool repack_blocks_parallel(const uint8_t* src, size_t src_blk_bytes, size_t n_blocks,
                                   std::vector<uint8_t>& out, Fn fn, int max_threads = 0,
                                   RepackThreadPool* pool = nullptr) {
  out.resize(n_blocks * sizeof(DstBlock));
  if (n_blocks == 0) return true;
  auto* dst = reinterpret_cast<DstBlock*>(out.data());
  auto work = [&](size_t b0, size_t b1) {
    for (size_t b = b0; b < b1; ++b) {
      fn(src + b * src_blk_bytes, dst[b]);
    }
  };
  dispatch_repack_ranges(n_blocks, work, max_threads, pool);
  return true;
}

inline bool repack_iq2s_to_rp108_parallel(const uint8_t* src, size_t n_blocks,
                                          std::vector<uint8_t>& out, int max_threads = 0,
                                          RepackThreadPool* pool = nullptr) {
  return repack_blocks_parallel<RepackIq2sBlock>(src, kIq2sSrcBlockBytes, n_blocks, out,
                                                 repack_iq2s_block_to_rp108, max_threads, pool);
}

inline bool repack_iq3xxs_to_rp136_parallel(const uint8_t* src, size_t n_blocks,
                                            std::vector<uint8_t>& out, int max_threads = 0,
                                            RepackThreadPool* pool = nullptr) {
  return repack_blocks_parallel<RepackIq3xxsBlock>(src, kIq3xxsSrcBlockBytes, n_blocks, out,
                                                   repack_iq3xxs_block_to_rp136, max_threads,
                                                   pool);
}

inline bool dequant_rp_iq2s_row_f32(const uint8_t* src, size_t cols, float* out) noexcept {
  if ((cols % 256) != 0) return false;
  size_t nblk = cols / 256;
  const auto* blocks = reinterpret_cast<const RepackIq2sBlock*>(src);
  for (size_t b = 0; b < nblk; ++b) {
    const auto& blk = blocks[b];
    float* y = out + b * 256;
    for (int sb = 0; sb < 8; ++sb) {
      float s0 = blk.d_super * (float)(1u + 2u * (uint32_t)(blk.sc[sb] & 0xFu));
      float s1 = blk.d_super * (float)(1u + 2u * (uint32_t)(blk.sc[sb] >> 4));
      const uint8_t* p = blk.qs + sb * 12;
      for (int j = 0; j < 4; ++j) {
        uint8_t b0 = p[0 + j];
        uint8_t b1 = p[4 + j];
        uint8_t b2 = p[8 + j];
        uint8_t c0 = b0 & 7u;
        uint8_t c4 = (b0 >> 3) & 7u;
        uint8_t c8 = b1 & 7u;
        uint8_t c12 = (b1 >> 3) & 7u;
        uint8_t c16 = (uint8_t)(((b0 >> 6) & 3u) | (((b1 >> 6) & 1u) << 2));
        uint8_t c20 = (uint8_t)(((b2 >> 6) & 3u) | (((b1 >> 7) & 1u) << 2));
        uint8_t c24 = b2 & 7u;
        uint8_t c28 = (b2 >> 3) & 7u;
        float* dst = y + sb * 32;
        dst[0 + j]  = s0 * (float)decode_iq2s_code(c0);
        dst[4 + j]  = s0 * (float)decode_iq2s_code(c4);
        dst[8 + j]  = s0 * (float)decode_iq2s_code(c8);
        dst[12 + j] = s0 * (float)decode_iq2s_code(c12);
        dst[16 + j] = s1 * (float)decode_iq2s_code(c16);
        dst[20 + j] = s1 * (float)decode_iq2s_code(c20);
        dst[24 + j] = s1 * (float)decode_iq2s_code(c24);
        dst[28 + j] = s1 * (float)decode_iq2s_code(c28);
      }
    }
  }
  return true;
}

inline bool dequant_rp_iq3xxs_row_f32(const uint8_t* src, size_t cols, float* out) noexcept {
  if ((cols % 256) != 0) return false;
  size_t nblk = cols / 256;
  const auto* blocks = reinterpret_cast<const RepackIq3xxsBlock*>(src);
  for (size_t b = 0; b < nblk; ++b) {
    const auto& blk = blocks[b];
    float* y = out + b * 256;
    for (int sb = 0; sb < 8; ++sb) {
      uint32_t sc_nib = (blk.sc8 >> (4 * sb)) & 0xFu;
      float scale = blk.d_super * (float)(1u + 2u * sc_nib);
      for (int i = 0; i < 16; ++i) {
        uint8_t byte = blk.qs[sb * 16 + i];
        y[sb * 32 + i]      = scale * (float)decode_iq3xxs_code((uint8_t)(byte & 0xFu));
        y[sb * 32 + 16 + i] = scale * (float)decode_iq3xxs_code((uint8_t)(byte >> 4));
      }
    }
  }
  return true;
}

} // namespace strata::repack
