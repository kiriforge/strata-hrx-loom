#pragma once
// Multi-slot LRU KV Prefix Cache with LCP partial match and optional atomic disk persistence.
// Header-only, portable C++20 (Windows / Linux).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace strata::cache {

inline uint64_t fnv64_bytes(const void* data, size_t n, uint64_t seed = 14695981039346656037ULL) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = seed;
  for (size_t i = 0; i < n; ++i) {
    h ^= (uint64_t)p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

inline uint64_t fnv64_str(const std::string& s) noexcept {
  return fnv64_bytes(s.data(), s.size());
}

inline uint64_t fnv64_i32_vec(const std::vector<int32_t>& v) noexcept {
  return fnv64_bytes(v.data(), v.size() * sizeof(int32_t));
}

inline uint64_t fnv64_u32_vec(const std::vector<uint32_t>& v) noexcept {
  return fnv64_bytes(v.data(), v.size() * sizeof(uint32_t));
}

inline uint64_t fnv64_int_vec(const std::vector<int>& v) noexcept {
  return fnv64_bytes(v.data(), v.size() * sizeof(int));
}

// Compute longest common prefix length between two token sequences.
inline size_t longest_common_prefix_len(const std::vector<int32_t>& a,
                                        const std::vector<int32_t>& b) noexcept {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) {
    ++i;
  }
  return i;
}

#pragma pack(push, 1)
struct PrefixFingerprint {
  char magic[8];            // "HRXKV001"
  uint32_t version;         // 1
  uint32_t n_layer;
  uint32_t n_kv;
  uint32_t head_dim;
  uint32_t kv_type;
  uint32_t max_seq;
  uint32_t valid_tokens;
  uint64_t model_size_bytes;
  uint64_t model_name_hash;
  uint64_t arch_hash;
  uint64_t layer_caps_hash;
  uint64_t tokens_hash;
  uint64_t blob_bytes;
  uint64_t blob_fnv64;
};
#pragma pack(pop)
static_assert(sizeof(PrefixFingerprint) == 92, "PrefixFingerprint size must be 92 bytes");

inline void init_fingerprint_magic(PrefixFingerprint& fp) noexcept {
  std::memcpy(fp.magic, "HRXKV001", 8);
  fp.version = 1u;
}

inline bool fingerprint_magic_ok(const PrefixFingerprint& fp) noexcept {
  return std::memcmp(fp.magic, "HRXKV001", 8) == 0 && fp.version == 1u;
}

inline bool fingerprint_matches_env(const PrefixFingerprint& a, const PrefixFingerprint& b) noexcept {
  return fingerprint_magic_ok(a) && fingerprint_magic_ok(b) &&
         a.model_size_bytes == b.model_size_bytes &&
         a.model_name_hash == b.model_name_hash &&
         a.arch_hash == b.arch_hash &&
         a.n_layer == b.n_layer &&
         a.n_kv == b.n_kv &&
         a.head_dim == b.head_dim &&
         a.kv_type == b.kv_type &&
         a.max_seq == b.max_seq &&
         a.layer_caps_hash == b.layer_caps_hash;
}

inline bool fingerprint_matches_exact(const PrefixFingerprint& a, const PrefixFingerprint& b) noexcept {
  return fingerprint_matches_env(a, b) &&
         a.valid_tokens == b.valid_tokens &&
         a.tokens_hash == b.tokens_hash &&
         a.blob_bytes == b.blob_bytes &&
         a.blob_fnv64 == b.blob_fnv64;
}

struct PrefixSlot {
  std::vector<int32_t> token_ids;
  std::string raw_text;
  std::vector<uint8_t> kv_blob;
  uint64_t last_use_seq = 0;
  bool from_disk = false;
  uint64_t tokens_hash = 0;
  PrefixFingerprint fp{};
};

class KvPrefixCache {
public:
  void configure(int max_slots, const std::string& cache_dir, const PrefixFingerprint& env_fp) {
    max_slots_ = std::max(1, max_slots);
    cache_dir_ = cache_dir;
    env_fp_ = env_fp;
    init_fingerprint_magic(env_fp_);
    slots_.clear();
    seq_counter_ = 0;
  }

  int max_slots() const noexcept { return max_slots_; }
  const std::string& cache_dir() const noexcept { return cache_dir_; }
  size_t slot_count() const noexcept { return slots_.size(); }
  const PrefixSlot& slot_at(size_t idx) const { return slots_.at(idx); }

  // Find longest strict prefix in RAM slots (pids.size() > slot.token_ids.size()).
  // On RAM miss, scans cache_dir (if configured) and verifies full fingerprint + FNV64.
  const PrefixSlot* find_longest_prefix(const std::vector<int32_t>& pids,
                                        int& out_slot_idx,
                                        bool& out_disk_hit) {
    out_slot_idx = -1;
    out_disk_hit = false;
    if (pids.size() < 2) return nullptr;

    int best_ram = -1;
    size_t best_ram_len = 0;
    for (size_t i = 0; i < slots_.size(); ++i) {
      const auto& t = slots_[i].token_ids;
      if (t.empty() || t.size() >= pids.size() || t.size() <= best_ram_len) continue;
      if (std::equal(t.begin(), t.end(), pids.begin())) {
        best_ram = (int)i;
        best_ram_len = t.size();
      }
    }
    if (best_ram >= 0) {
      slots_[(size_t)best_ram].last_use_seq = ++seq_counter_;
      out_slot_idx = best_ram;
      out_disk_hit = false;
      return &slots_[(size_t)best_ram];
    }

    if (cache_dir_.empty()) return nullptr;
    PrefixSlot loaded;
    if (!find_best_on_disk(pids, loaded)) return nullptr;
    loaded.from_disk = true;
    int idx = insert_ram_slot(std::move(loaded));
    out_slot_idx = idx;
    out_disk_hit = true;
    return &slots_[(size_t)idx];
  }

  // Find longest common prefix (LCP) across RAM slots and (if configured) disk cache.
  // Supports partial prefix reuse (e.g. shared system prompt with different user question).
  // Capped at pids.size() - 1 so at least 1 suffix token is always prefilled for next logits.
  const PrefixSlot* find_longest_common_prefix(const std::vector<int32_t>& pids,
                                               int& out_slot_idx,
                                               size_t& out_lcp_len,
                                               bool& out_disk_hit,
                                               size_t min_prefix_tokens = 16) {
    out_slot_idx = -1;
    out_lcp_len = 0;
    out_disk_hit = false;
    if (pids.size() < 2) return nullptr;

    const size_t max_usable = pids.size() - 1;
    const size_t min_req = std::max<size_t>(1, min_prefix_tokens);
    if (max_usable < min_req) return nullptr;

    int best_ram = -1;
    size_t best_ram_lcp = 0;
    for (size_t i = 0; i < slots_.size(); ++i) {
      const auto& t = slots_[i].token_ids;
      if (t.empty()) continue;
      size_t lcp = std::min(longest_common_prefix_len(t, pids), max_usable);
      if (lcp < min_req) continue;
      // Prefer strictly longer LCP; on tie, prefer smaller stored blob (less copy overhead).
      if (lcp > best_ram_lcp ||
          (lcp == best_ram_lcp && best_ram >= 0 && t.size() < slots_[(size_t)best_ram].token_ids.size())) {
        best_ram = (int)i;
        best_ram_lcp = lcp;
      }
    }

    // If RAM already hits the maximum possible length (pids.size() - 1), no need to scan disk.
    if (best_ram >= 0 && (best_ram_lcp == max_usable || cache_dir_.empty())) {
      slots_[(size_t)best_ram].last_use_seq = ++seq_counter_;
      out_slot_idx = best_ram;
      out_lcp_len = best_ram_lcp;
      out_disk_hit = false;
      return &slots_[(size_t)best_ram];
    }

    if (!cache_dir_.empty()) {
      const size_t disk_min_req = (best_ram >= 0) ? (best_ram_lcp + 1) : min_req;
      if (disk_min_req <= max_usable) {
        PrefixSlot loaded;
        size_t disk_lcp = 0;
        if (find_best_lcp_on_disk(pids, disk_min_req, loaded, disk_lcp)) {
          loaded.from_disk = true;
          int idx = insert_ram_slot(std::move(loaded));
          out_slot_idx = idx;
          out_lcp_len = disk_lcp;
          out_disk_hit = true;
          return &slots_[(size_t)idx];
        }
      }
    }

    if (best_ram >= 0) {
      slots_[(size_t)best_ram].last_use_seq = ++seq_counter_;
      out_slot_idx = best_ram;
      out_lcp_len = best_ram_lcp;
      out_disk_hit = false;
      return &slots_[(size_t)best_ram];
    }
    return nullptr;
  }

  // Store/update a prefix snapshot in RAM LRU and optionally persist atomically to disk.
  int store_slot(const std::vector<int32_t>& tokens,
                 const std::string& raw_text,
                 std::vector<uint8_t>&& kv_blob,
                 bool persist_to_disk) {
    if (tokens.empty() || kv_blob.empty()) return -1;
    PrefixFingerprint fp = env_fp_;
    fp.valid_tokens = (uint32_t)tokens.size();
    fp.tokens_hash = fnv64_i32_vec(tokens);
    fp.blob_bytes = (uint64_t)kv_blob.size();
    fp.blob_fnv64 = fnv64_bytes(kv_blob.data(), kv_blob.size());

    if (persist_to_disk && !cache_dir_.empty()) {
      save_to_disk(fp, tokens, kv_blob);
    }

    PrefixSlot slot;
    slot.token_ids = tokens;
    slot.raw_text = raw_text;
    slot.kv_blob = std::move(kv_blob);
    slot.from_disk = false;
    slot.tokens_hash = fp.tokens_hash;
    slot.fp = fp;
    return insert_ram_slot(std::move(slot));
  }

  static bool write_entry_atomic(const std::string& dir,
                                 const PrefixFingerprint& fp,
                                 const std::vector<int32_t>& tokens,
                                 const std::vector<uint8_t>& blob,
                                 std::string* out_path = nullptr) {
    namespace fs = std::filesystem;
    if (dir.empty() || !fingerprint_magic_ok(fp)) return false;
    if (tokens.size() != (size_t)fp.valid_tokens) return false;
    if (blob.size() != (size_t)fp.blob_bytes) return false;

    std::error_code ec;
    fs::create_directories(fs::path(dir), ec);
    if (ec) return false;

    uint64_t env_h = fnv64_bytes(&fp.model_name_hash, sizeof(fp.model_name_hash));
    env_h = fnv64_bytes(&fp.arch_hash, sizeof(fp.arch_hash), env_h);
    env_h = fnv64_bytes(&fp.kv_type, sizeof(fp.kv_type), env_h);
    env_h = fnv64_bytes(&fp.max_seq, sizeof(fp.max_seq), env_h);
    env_h = fnv64_bytes(&fp.layer_caps_hash, sizeof(fp.layer_caps_hash), env_h);
    char fname[128];
    std::snprintf(fname, sizeof(fname), "kv_%08x_%016llx_%u.hrxkv",
                  (unsigned)(env_h & 0xFFFFFFFFu),
                  (unsigned long long)fp.tokens_hash, fp.valid_tokens);
    fs::path final_path = fs::path(dir) / fname;
#ifdef _WIN32
    unsigned long pid_val = (unsigned long)_getpid();
#else
    unsigned long pid_val = (unsigned long)getpid();
#endif
    char tmp_sfx[48];
    std::snprintf(tmp_sfx, sizeof(tmp_sfx), ".%lu.tmp", pid_val);
    fs::path tmp_path = final_path;
    tmp_path += tmp_sfx;

    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(&fp), sizeof(fp));
    ofs.write(reinterpret_cast<const char*>(tokens.data()), (std::streamsize)(tokens.size() * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char*>(blob.data()), (std::streamsize)blob.size());
    ofs.flush();
    bool ok = ofs.good();
    ofs.close();
    if (!ok) {
      fs::remove(tmp_path, ec);
      return false;
    }

    fs::remove(final_path, ec);
    ec.clear();
    fs::rename(tmp_path, final_path, ec);
    if (ec) {
      fs::remove(tmp_path, ec);
      return false;
    }
    // Enforce 4 GiB disk cache cap by evicting oldest .hrxkv entries.
    prune_disk_cache_dir(fs::path(dir), kDefaultMaxDiskCacheBytes, final_path);
    if (out_path) *out_path = final_path.string();
    return true;
  }

  static constexpr uint64_t kDefaultMaxDiskCacheBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;

  static size_t prune_disk_cache_dir(const std::filesystem::path& dir,
                                     uint64_t max_bytes,
                                     const std::filesystem::path& keep_path = {}) {
    namespace fs = std::filesystem;
    struct DiskEntry { fs::path p; uint64_t sz; fs::file_time_type mt; };
    std::vector<DiskEntry> entries;
    uint64_t total_sz = 0;
    size_t removed = 0;
    std::error_code it_ec;
    fs::directory_iterator it(dir, it_ec);
    const fs::directory_iterator end;
    while (!it_ec && it != end) {
      const auto& de = *it;
      std::error_code entry_ec;
      if (de.is_regular_file(entry_ec) && !entry_ec && de.path().extension() == ".hrxkv") {
        uint64_t sz = de.file_size(entry_ec);
        if (!entry_ec) {
          auto mt = de.last_write_time(entry_ec);
          if (!entry_ec) {
            total_sz += sz;
            entries.push_back({de.path(), sz, mt});
          }
        }
      }
      it.increment(it_ec);
    }
    if (total_sz > max_bytes && entries.size() > 1) {
      std::sort(entries.begin(), entries.end(),
                [](const DiskEntry& a, const DiskEntry& b) { return a.mt < b.mt; });
      for (const auto& e : entries) {
        if (total_sz <= max_bytes) break;
        if (!keep_path.empty() && e.p == keep_path) continue;
        std::error_code rm_ec;
        if (fs::remove(e.p, rm_ec) && !rm_ec && total_sz >= e.sz) {
          total_sz -= e.sz;
          removed++;
        }
      }
    }
    return removed;
  }

  static bool read_entry_verified(const std::filesystem::path& path,
                                  const PrefixFingerprint& env_fp,
                                  const std::vector<int32_t>& query_pids,
                                  PrefixSlot& out_slot) {
    size_t lcp = 0;
    if (!read_entry_verified_lcp(path, env_fp, query_pids, /*require_strict_full=*/true, 1, out_slot, lcp)) {
      return false;
    }
    return lcp == out_slot.token_ids.size();
  }

  static bool read_entry_verified_lcp(const std::filesystem::path& path,
                                      const PrefixFingerprint& env_fp,
                                      const std::vector<int32_t>& query_pids,
                                      bool require_strict_full,
                                      size_t min_prefix_tokens,
                                      PrefixSlot& out_slot,
                                      size_t& out_lcp_len) {
    namespace fs = std::filesystem;
    out_lcp_len = 0;
    if (query_pids.size() < 2) return false;
    std::error_code ec;
    uint64_t fsz = fs::file_size(path, ec);
    if (ec || fsz < sizeof(PrefixFingerprint)) return false;

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;

    PrefixFingerprint fp{};
    ifs.read(reinterpret_cast<char*>(&fp), sizeof(fp));
    if (!ifs.good()) return false;
    if (!fingerprint_matches_env(fp, env_fp)) return false;
    if (fp.valid_tokens == 0) return false;
    if (require_strict_full && (size_t)fp.valid_tokens >= query_pids.size()) return false;

    const uint64_t tok_bytes = (uint64_t)fp.valid_tokens * sizeof(int32_t);
    const uint64_t hdr_and_tok = sizeof(PrefixFingerprint) + tok_bytes;
    // Overflow-safe file size check (avoids uint64_t wraparound on corrupted fp.blob_bytes).
    if (fp.blob_bytes == 0 || fsz < hdr_and_tok || fp.blob_bytes != fsz - hdr_and_tok) return false;

    std::vector<int32_t> tokens(fp.valid_tokens);
    ifs.read(reinterpret_cast<char*>(tokens.data()), (std::streamsize)tok_bytes);
    if (!ifs.good()) return false;
    if (fnv64_i32_vec(tokens) != fp.tokens_hash) return false;

    const size_t max_usable = query_pids.size() - 1;
    const size_t lcp = std::min(longest_common_prefix_len(tokens, query_pids), max_usable);
    if (require_strict_full) {
      if (lcp != tokens.size()) return false;
    } else {
      if (lcp < std::max<size_t>(1, min_prefix_tokens)) return false;
    }

    std::vector<uint8_t> blob((size_t)fp.blob_bytes);
    ifs.read(reinterpret_cast<char*>(blob.data()), (std::streamsize)fp.blob_bytes);
    if (!ifs.good()) return false;
    if (fnv64_bytes(blob.data(), blob.size()) != fp.blob_fnv64) return false;

    out_slot.token_ids = std::move(tokens);
    out_slot.raw_text.clear();
    out_slot.kv_blob = std::move(blob);
    out_slot.tokens_hash = fp.tokens_hash;
    out_slot.fp = fp;
    out_slot.from_disk = true;
    std::error_code touch_ec;
    fs::last_write_time(path, fs::file_time_type::clock::now(), touch_ec);
    out_lcp_len = lcp;
    return true;
  }

private:
  int max_slots_ = 1;
  std::string cache_dir_;
  PrefixFingerprint env_fp_{};
  std::vector<PrefixSlot> slots_;
  uint64_t seq_counter_ = 0;

  int insert_ram_slot(PrefixSlot&& slot) {
    slot.last_use_seq = ++seq_counter_;
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (slots_[i].tokens_hash == slot.tokens_hash &&
          slots_[i].token_ids.size() == slot.token_ids.size() &&
          slots_[i].token_ids == slot.token_ids) {
        slots_[i] = std::move(slot);
        return (int)i;
      }
    }
    if ((int)slots_.size() < max_slots_) {
      slots_.push_back(std::move(slot));
      return (int)slots_.size() - 1;
    }
    size_t victim = 0;
    uint64_t min_seq = slots_[0].last_use_seq;
    for (size_t i = 1; i < slots_.size(); ++i) {
      if (slots_[i].last_use_seq < min_seq) {
        min_seq = slots_[i].last_use_seq;
        victim = i;
      }
    }
    slots_[victim] = std::move(slot);
    return (int)victim;
  }

  void save_to_disk(const PrefixFingerprint& fp,
                    const std::vector<int32_t>& tokens,
                    const std::vector<uint8_t>& blob) const {
    write_entry_atomic(cache_dir_, fp, tokens, blob, nullptr);
  }

  bool find_best_on_disk(const std::vector<int32_t>& pids, PrefixSlot& out_slot) const {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir(cache_dir_);
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return false;

    std::vector<std::pair<uint32_t, fs::path>> cands;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
      if (ec) break;
      if (!ent.is_regular_file(ec)) continue;
      if (ent.path().extension() != ".hrxkv") continue;
      std::ifstream ifs(ent.path(), std::ios::binary);
      if (!ifs.is_open()) continue;
      PrefixFingerprint fp{};
      ifs.read(reinterpret_cast<char*>(&fp), sizeof(fp));
      if (!ifs.good() || !fingerprint_matches_env(fp, env_fp_)) continue;
      if (fp.valid_tokens == 0 || (size_t)fp.valid_tokens >= pids.size()) continue;
      cands.emplace_back(fp.valid_tokens, ent.path());
    }
    // Try longest matching prefix candidates first.
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
      return a.first > b.first;
    });
    for (const auto& c : cands) {
      PrefixSlot cand_slot;
      if (read_entry_verified(c.second, env_fp_, pids, cand_slot)) {
        out_slot = std::move(cand_slot);
        return true;
      }
    }
    return false;
  }

  // Two-pass disk LCP search:
  // Pass 1 reads only header + token_ids (few KB) to rank candidates by actual LCP length.
  // Pass 2 reads and FNV64-verifies the full KV blob for the highest-LCP candidate(s) only.
  bool find_best_lcp_on_disk(const std::vector<int32_t>& pids,
                             size_t min_prefix_tokens,
                             PrefixSlot& out_slot,
                             size_t& out_lcp_len) const {
    namespace fs = std::filesystem;
    out_lcp_len = 0;
    if (pids.size() < 2) return false;
    std::error_code ec;
    fs::path dir(cache_dir_);
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return false;

    struct DiskCand {
      size_t lcp_len;
      uint32_t valid_tokens;
      fs::path path;
    };
    const size_t max_usable = pids.size() - 1;
    const size_t min_req = std::max<size_t>(1, min_prefix_tokens);
    std::vector<DiskCand> cands;

    for (const auto& ent : fs::directory_iterator(dir, ec)) {
      if (ec) break;
      if (!ent.is_regular_file(ec)) continue;
      if (ent.path().extension() != ".hrxkv") continue;
      std::error_code sz_ec;
      const uint64_t fsz = fs::file_size(ent.path(), sz_ec);
      if (sz_ec || fsz < sizeof(PrefixFingerprint)) continue;

      std::ifstream ifs(ent.path(), std::ios::binary);
      if (!ifs.is_open()) continue;
      PrefixFingerprint fp{};
      ifs.read(reinterpret_cast<char*>(&fp), sizeof(fp));
      if (!ifs.good() || !fingerprint_matches_env(fp, env_fp_)) continue;
      if (fp.valid_tokens == 0) continue;

      const uint64_t tok_bytes = (uint64_t)fp.valid_tokens * sizeof(int32_t);
      const uint64_t hdr_and_tok = sizeof(PrefixFingerprint) + tok_bytes;
      if (fp.blob_bytes == 0 || fsz < hdr_and_tok || fp.blob_bytes != fsz - hdr_and_tok) continue;

      std::vector<int32_t> tokens(fp.valid_tokens);
      ifs.read(reinterpret_cast<char*>(tokens.data()), (std::streamsize)tok_bytes);
      if (!ifs.good()) continue;
      if (fnv64_i32_vec(tokens) != fp.tokens_hash) continue;

      const size_t lcp = std::min(longest_common_prefix_len(tokens, pids), max_usable);
      if (lcp < min_req) continue;
      cands.push_back(DiskCand{lcp, fp.valid_tokens, ent.path()});
    }

    std::sort(cands.begin(), cands.end(), [](const DiskCand& a, const DiskCand& b) {
      if (a.lcp_len != b.lcp_len) return a.lcp_len > b.lcp_len;
      return a.valid_tokens < b.valid_tokens;
    });

    for (const auto& c : cands) {
      PrefixSlot cand_slot;
      size_t verified_lcp = 0;
      if (read_entry_verified_lcp(c.path, env_fp_, pids, /*require_strict_full=*/false, min_req, cand_slot, verified_lcp)) {
        out_slot = std::move(cand_slot);
        out_lcp_len = verified_lcp;
        return true;
      }
    }
    return false;
  }
};

} // namespace strata::cache
