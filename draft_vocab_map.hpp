#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace strata::dv {

// Decode GPT-2 byte-level BPE piece to UTF-8 (self-contained, no global state).
inline std::string decode_gpt2_piece_utf8(const std::string& raw) {
  static bool init = false;
  static int16_t cp_to_byte[512];
  if (!init) {
    for (int i = 0; i < 512; ++i) cp_to_byte[i] = -1;
    bool used[256] = {};
    auto mark = [&](int b) {
      used[b] = true;
      cp_to_byte[b] = (int16_t)b;
    };
    for (int b = '!'; b <= '~'; ++b) mark(b);
    for (int b = 0xA1; b <= 0xAC; ++b) mark(b);
    for (int b = 0xAE; b <= 0xFF; ++b) mark(b);
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if (!used[b]) {
        cp_to_byte[256 + n] = (int16_t)b;
        ++n;
      }
    }
    init = true;
  }
  std::string out;
  out.reserve(raw.size());
  size_t i = 0;
  while (i < raw.size()) {
    uint8_t c0 = (uint8_t)raw[i];
    uint32_t cp = 0;
    size_t adv = 1;
    if ((c0 & 0x80u) == 0) {
      cp = c0;
    } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < raw.size()) {
      cp = ((uint32_t)(c0 & 0x1Fu) << 6) | ((uint32_t)((uint8_t)raw[i + 1] & 0x3Fu));
      adv = 2;
    } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < raw.size()) {
      cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
           ((uint32_t)((uint8_t)raw[i + 1] & 0x3Fu) << 6) |
           ((uint32_t)((uint8_t)raw[i + 2] & 0x3Fu));
      adv = 3;
    } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < raw.size()) {
      cp = ((uint32_t)(c0 & 0x07u) << 18) |
           ((uint32_t)((uint8_t)raw[i + 1] & 0x3Fu) << 12) |
           ((uint32_t)((uint8_t)raw[i + 2] & 0x3Fu) << 6) |
           ((uint32_t)((uint8_t)raw[i + 3] & 0x3Fu));
      adv = 4;
    }
    if (cp < 512 && cp_to_byte[cp] >= 0) {
      out.push_back((char)(uint8_t)cp_to_byte[cp]);
    } else {
      out.append(raw, i, adv);
    }
    i += adv;
  }
  return out;
}

inline size_t utf8_codepoints(const std::string& s, bool& has_hira_kata_jp_punct, bool& has_cjk, bool& all_ascii) {
  has_hira_kata_jp_punct = false;
  has_cjk = false;
  all_ascii = true;
  size_t n_cp = 0;
  size_t i = 0;
  while (i < s.size()) {
    uint8_t c0 = (uint8_t)s[i];
    uint32_t cp = 0;
    size_t adv = 1;
    if ((c0 & 0x80u) == 0) {
      cp = c0;
    } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
      cp = ((uint32_t)(c0 & 0x1Fu) << 6) | ((uint32_t)((uint8_t)s[i + 1] & 0x3Fu));
      adv = 2;
      all_ascii = false;
    } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
      cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
           ((uint32_t)((uint8_t)s[i + 1] & 0x3Fu) << 6) |
           ((uint32_t)((uint8_t)s[i + 2] & 0x3Fu));
      adv = 3;
      all_ascii = false;
    } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
      cp = ((uint32_t)(c0 & 0x07u) << 18) |
           ((uint32_t)((uint8_t)s[i + 1] & 0x3Fu) << 12) |
           ((uint32_t)((uint8_t)s[i + 2] & 0x3Fu) << 6) |
           ((uint32_t)((uint8_t)s[i + 3] & 0x3Fu));
      adv = 4;
      all_ascii = false;
    } else {
      all_ascii = false;
    }
    if ((cp >= 0x3000u && cp <= 0x30FFu) || (cp >= 0xFF01u && cp <= 0xFF60u)) {
      has_hira_kata_jp_punct = true;
    } else if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu)) {
      has_cjk = true;
    }
    ++n_cp;
    i += adv;
  }
  return n_cp;
}

inline bool is_special_piece(const std::string& raw) {
  return raw.size() >= 4 && raw[0] == '<' && raw.back() == '>' &&
         (raw.find('|') != std::string::npos || raw == "<s>" || raw == "</s>" || raw == "<bos>" || raw == "<eos>");
}

// Build sorted unique draft token ID subset of size dv (<= vocab.size()).
// mode: "prefix" (returns empty map -> caller uses 0..dv-1 directly without packing),
//       "bilingual" (special + JP kana/punct + short ASCII/code + short CJK + remaining ASCII/code),
//       or file_path non-empty (reads integer IDs, one per line, '#' comments ignored).
inline bool build_draft_vocab_id_map(const std::vector<std::string>& vocab,
                                     uint32_t req_dv,
                                     const std::string& mode,
                                     const std::string& file_path,
                                     std::vector<int32_t>& out_ids,
                                     std::string& out_err) {
  out_ids.clear();
  out_err.clear();
  const size_t V = vocab.size();
  if (V == 0) return false;

  if (!file_path.empty()) {
    std::ifstream fp(file_path);
    if (!fp) {
      out_err = "cannot open draft vocab file: " + file_path;
      return false;
    }
    std::vector<uint8_t> seen(V, 0);
    std::string line;
    while (std::getline(fp, line)) {
      size_t hash = line.find('#');
      if (hash != std::string::npos) line.resize(hash);
      std::istringstream is(line);
      int64_t id = -1;
      if (is >> id) {
        if (id >= 0 && (size_t)id < V && !seen[(size_t)id]) {
          seen[(size_t)id] = 1;
          out_ids.push_back((int32_t)id);
        }
      }
    }
    if (out_ids.empty()) {
      out_err = "draft vocab file yielded 0 valid IDs: " + file_path;
      return false;
    }
    if (req_dv > 0 && out_ids.size() > (size_t)req_dv) {
      out_ids.resize((size_t)req_dv);
    }
    std::sort(out_ids.begin(), out_ids.end());
    return true;
  }

  if (mode.empty() || mode == "prefix") {
    return true; // empty out_ids means legacy prefix 0..dv-1
  }
  if (mode != "bilingual") {
    out_err = "unknown draft vocab mode: " + mode + " (expected prefix|bilingual)";
    return false;
  }

  uint32_t dv = std::min<uint32_t>(req_dv > 0 ? req_dv : 65536u, (uint32_t)V);
  if (dv >= (uint32_t)V) return true; // full vocab

  std::vector<int32_t> b_spec, b_kana, b_asc, b_cjk, b_rest;
  b_spec.reserve(512);
  b_kana.reserve(8192);
  b_asc.reserve(dv);
  b_cjk.reserve(16384);

  for (size_t id = 0; id < V; ++id) {
    const std::string& raw = vocab[id];
    if (id < 256 || is_special_piece(raw)) {
      b_spec.push_back((int32_t)id);
      continue;
    }
    std::string dec = decode_gpt2_piece_utf8(raw);
    bool has_kana = false, has_cjk = false, all_asc = false;
    size_t ncp = utf8_codepoints(dec, has_kana, has_cjk, all_asc);
    (void)ncp;
    if (has_kana) {
      b_kana.push_back((int32_t)id);
    } else if (all_asc) {
      b_asc.push_back((int32_t)id);
    } else if (has_cjk) {
      if (ncp <= 2) b_cjk.push_back((int32_t)id);
      else b_rest.push_back((int32_t)id);
    } else {
      b_rest.push_back((int32_t)id);
    }
  }

  std::vector<uint8_t> chosen(V, 0);
  out_ids.reserve(dv);
  auto take = [&](const std::vector<int32_t>& src, size_t cap) {
    size_t added = 0;
    for (int32_t id : src) {
      if (out_ids.size() >= (size_t)dv || added >= cap) break;
      if (!chosen[(size_t)id]) {
        chosen[(size_t)id] = 1;
        out_ids.push_back(id);
        ++added;
      }
    }
  };

  // Preserve token-ID order inside each bucket (BPE frequency order in Qwen4/Llama).
  take(b_spec, SIZE_MAX);
  take(b_kana, std::min<size_t>(b_kana.size(), (size_t)dv / 8u));
  const size_t cjk_budget = std::min<size_t>(b_cjk.size(), (size_t)dv / 6u);
  const size_t asc_budget = ((size_t)dv > out_ids.size() + cjk_budget)
                                ? ((size_t)dv - out_ids.size() - cjk_budget)
                                : 0;
  take(b_asc, asc_budget);
  take(b_cjk, cjk_budget);
  take(b_asc, SIZE_MAX);
  take(b_cjk, SIZE_MAX);
  take(b_rest, SIZE_MAX);
  std::sort(out_ids.begin(), out_ids.end());
  return !out_ids.empty();
}

inline void pack_rows_from_buf(const uint8_t* src,
                               uint64_t row_bytes,
                               uint64_t total_rows,
                               const std::vector<int32_t>& id_map,
                               std::vector<uint8_t>& out) {
  out.resize((size_t)id_map.size() * (size_t)row_bytes);
  for (size_t i = 0; i < id_map.size(); ++i) {
    uint64_t r = (uint64_t)id_map[i];
    if (r >= total_rows) {
      std::memset(out.data() + i * (size_t)row_bytes, 0, (size_t)row_bytes);
    } else {
      std::memcpy(out.data() + i * (size_t)row_bytes, src + r * (size_t)row_bytes, (size_t)row_bytes);
    }
  }
}

} // namespace strata::dv
