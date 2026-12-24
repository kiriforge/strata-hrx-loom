#pragma once
// StreamTextFilter: holds back trailing incomplete UTF-8 byte sequences and
// partial stop-sequence prefixes so streaming token output never emits broken
// UTF-8 (U+FFFD) or leaks stop-sequence prefix bytes, and detects stop
// sequences appearing anywhere inside a token (not only at token end).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::stream {

inline size_t utf8_incomplete_tail(const char* data, size_t len) noexcept {
  if (!data || len == 0) return 0;
  const uint8_t last = static_cast<uint8_t>(data[len - 1]);
  if (last < 0x80u) return 0;
  const size_t max_back = std::min<size_t>(len, 3u);
  for (size_t back = 1; back <= max_back; ++back) {
    const uint8_t b = static_cast<uint8_t>(data[len - back]);
    if ((b & 0xC0u) == 0x80u) {
      continue;
    }
    size_t expected = 0;
    if (b >= 0xC2u && b <= 0xDFu) expected = 2;
    else if (b >= 0xE0u && b <= 0xEFu) expected = 3;
    else if (b >= 0xF0u && b <= 0xF4u) expected = 4;
    else return 0;
    return (back < expected) ? back : 0;
  }
  return 0;
}

class StreamTextFilter {
 public:
  explicit StreamTextFilter(const std::vector<std::string>& stops) {
    for (const auto& st : stops) {
      if (!st.empty()) {
        stops_.push_back(st);
        if (st.size() > max_stop_len_) max_stop_len_ = st.size();
      }
    }
  }

  bool push(const std::string& piece, std::string& out_emit) {
    out_emit.clear();
    if (stopped_) return false;
    pending_ += piece;

    if (!stops_.empty()) {
      size_t best_pos = std::string::npos;
      for (const auto& st : stops_) {
        const size_t pos = pending_.find(st);
        if (pos != std::string::npos && pos < best_pos) {
          best_pos = pos;
        }
      }
      if (best_pos != std::string::npos) {
        size_t emit_len = best_pos;
        emit_len -= utf8_incomplete_tail(pending_.data(), emit_len);
        out_emit.assign(pending_.data(), emit_len);
        pending_.clear();
        stopped_ = true;
        return false;
      }
    }

    size_t hold_stop = 0;
    if (!stops_.empty() && max_stop_len_ > 1 && !pending_.empty()) {
      const size_t max_check = std::min(pending_.size(), max_stop_len_ - 1);
      for (size_t k = max_check; k >= 1; --k) {
        const size_t off = pending_.size() - k;
        bool is_prefix = false;
        for (const auto& st : stops_) {
          if (st.size() > k && pending_.compare(off, k, st, 0, k) == 0) {
            is_prefix = true;
            break;
          }
        }
        if (is_prefix) {
          hold_stop = k;
          break;
        }
      }
    }

    const size_t hold_utf8 = utf8_incomplete_tail(pending_.data(), pending_.size());
    const size_t hold = std::max(hold_stop, hold_utf8);
    size_t emit_len = (pending_.size() > hold) ? (pending_.size() - hold) : 0;
    if (emit_len > 0) {
      emit_len -= utf8_incomplete_tail(pending_.data(), emit_len);
    }
    if (emit_len > 0) {
      out_emit.assign(pending_.data(), emit_len);
      pending_.erase(0, emit_len);
    }
    return true;
  }

  std::string flush() {
    if (stopped_ || pending_.empty()) {
      pending_.clear();
      return {};
    }
    std::string out;
    out.swap(pending_);
    return out;
  }

  bool stopped() const noexcept { return stopped_; }

 private:
  std::vector<std::string> stops_;
  size_t max_stop_len_ = 0;
  std::string pending_;
  bool stopped_ = false;
};

} // namespace strata::stream
