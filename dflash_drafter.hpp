#pragma once
// DFlash-2 Block-Diffusion Speculative Drafter for HRX-Loom (exp/dflash-kv)
// Portability:
//   - Zero hardcoded paths, device UUIDs, or wave widths.
//   - Keeps selector_predecessor / selector_successor BF16 tables in CPU RAM (~206 MiB saved in VRAM).
//   - Shares target model's token_embd and output.weight (LM head) directly.
//   - Reuses dense_transformer.hpp helpers and kernels/dflash_ops.loom + 16x64 WMMA when wired.

#include "dense_transformer.hpp"
#include "draft_vocab_map.hpp"
#include "adaptive_spec_controller.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if (defined(_WIN32) && (defined(_M_X64) || defined(_M_IX86))) || defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#define STRATA_DF_HAS_PREFETCH 1
#else
#define STRATA_DF_HAS_PREFETCH 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::dflash {

struct DFlashConfig {
  std::string arch;
  uint32_t n_layer = 0;
  uint32_t n_embd = 0;
  uint32_t n_ff = 0;
  uint32_t n_head = 0;
  uint32_t n_head_kv = 0;
  uint32_t head_dim = 0;
  uint32_t q_dim = 0;
  uint32_t kv_dim = 0;
  uint32_t vocab_size = 0;
  uint32_t block_size = 16;
  uint32_t conv_kernel_size = 2;
  uint32_t conv_group_size = 16;
  uint32_t selector_rank = 256;
  uint32_t selector_top_k = 16;
  int32_t mask_token_id = -1;
  float rms_eps = 1e-5f;
  float rope_freq_base = 500000.0f;
  float logit_scale = 1.0f;
  float final_softcap = 0.0f;
  bool softcap_post = false;
  int swa_window = 2048;
  std::vector<uint8_t> swa_pattern;
  std::vector<int32_t> target_layers;

  uint32_t conv_n_groups() const {
    return (conv_group_size > 0) ? (n_embd / conv_group_size) : 0;
  }
  uint32_t conv_proj_dim() const {
    return 2u * conv_kernel_size * conv_n_groups();
  }
  uint32_t target_feat_dim() const {
    return (uint32_t)target_layers.size() * n_embd;
  }
  bool layer_is_swa(int l) const {
    if (swa_window <= 0) return false;
    if (l >= 0 && (size_t)l < swa_pattern.size()) return swa_pattern[(size_t)l] != 0;
    return true;
  }
  float attn_scale() const {
    return 1.0f / std::sqrt((float)(head_dim > 0 ? head_dim : 1u));
  }
};

// Greedy Lightweight Path Selector (exact mathematical equivalence to llama_dflash2.cpp +
// llama_speculative.cpp:1789-1837 for greedy decoding).
//
// Because greedy decoding only depends on the single chosen predecessor at each step, we only
// evaluate dot(successor[cand[pos, v]], predecessor[prev_id] * gate[pos]) for the 16 candidates
// at each position pos=1..block_size-1 (240 BF16 dot products of length 256 per round).
//
// Returns the generated draft token IDs (length = block_size - 1).
inline void select_dflash2_path_greedy(
    int32_t anchor_id,
    const int32_t* cand_ids,      // [block_size * top_k]
    const float* unary_vals,      // [block_size * top_k] (logit_scale + optional pre-softcap applied)
    const float* gates,           // [block_size * rank]  (selector_hidden @ hidden)
    const uint16_t* prev_bf16,    // [vocab_size * rank]  (selector_predecessor.weight)
    const uint16_t* next_bf16,    // [vocab_size * rank]  (selector_successor.weight)
    uint32_t block_size,
    uint32_t top_k,
    uint32_t rank,
    uint32_t vocab_size,
    bool softcap_post,
    float final_softcap,
    std::vector<int32_t>& draft_out) {
  draft_out.clear();
  if (block_size <= 1 || top_k == 0 || rank == 0 || vocab_size == 0) return;
  draft_out.reserve((size_t)(block_size - 1));

  constexpr uint32_t kCondStackMax = 512;
  float cond_stack[kCondStackMax];
  std::vector<float> cond_heap;
  float* cond = cond_stack;
  if (rank > kCondStackMax) {
    cond_heap.assign(rank, 0.0f);
    cond = cond_heap.data();
  } else {
    std::fill(cond_stack, cond_stack + rank, 0.0f);
  }
  int32_t prev_tok = anchor_id;

  for (uint32_t pos = 1; pos < block_size; ++pos) {
    if (prev_tok >= 0 && (uint32_t)prev_tok < vocab_size) {
      const uint16_t* prow = prev_bf16 + (size_t)prev_tok * rank;
      const float* grow = gates + (size_t)pos * rank;
      for (uint32_t r = 0; r < rank; ++r) {
        cond[r] = dt::dt_bf16_to_f32(prow[r]) * grow[r];
      }
    } else {
      std::fill(cond, cond + rank, 0.0f);
    }

    const int32_t* crows = cand_ids + (size_t)pos * top_k;
    const float* urows = unary_vals + (size_t)pos * top_k;
    uint32_t best_v = 0;
    float best_score = -1e38f;
    for (uint32_t v = 0; v < top_k; ++v) {
      int32_t cid = crows[v];
      float dot = 0.0f;
      if (cid >= 0 && (uint32_t)cid < vocab_size) {
        const uint16_t* nrow = next_bf16 + (size_t)cid * rank;
        for (uint32_t r = 0; r < rank; ++r) {
          dot += dt::dt_bf16_to_f32(nrow[r]) * cond[r];
        }
      }
      float s = dot + urows[v];
      if (softcap_post && final_softcap > 0.0f) {
        s = final_softcap * std::tanh(s / final_softcap);
      }
      // Strictly '>' matches std::max_element first-index tie-breaking
      if (v == 0 || s > best_score) {
        best_score = s;
        best_v = v;
      }
    }
    int32_t chosen = crows[best_v];
    draft_out.push_back(chosen);
    prev_tok = chosen;
  }
}

// Compute DFlash2 target verification accept length (greedy lossless).
// verify_tokens: [id_last, draft[0..n_draft-1]] (length M = 1 + n_draft)
// verify_preds:  argmax of target model at each position 0..M-1
// Returns n_accept (number of draft tokens accepted, 0..n_draft), and bonus_tok = verify_preds[n_accept].
inline int compute_dflash_accept(
    const int32_t* draft,
    int n_draft,
    const int32_t* verify_preds,
    int32_t& out_bonus_tok) {
  int n_acc = 0;
  for (int i = 0; i < n_draft; ++i) {
    if (verify_preds[i] == draft[i]) {
      n_acc++;
    } else {
      break;
    }
  }
  out_bonus_tok = verify_preds[n_acc];
  return n_acc;
}

// ===========================================================================
// r10d: M=16 Dynamic Tree Speculative Decoding (zero extra GPU drafter compute)
// ===========================================================================
// Invariants guaranteed by build_dflash2_tree_m16 & make_dflash_chain_tree:
//   - count in [1, kMaxNodes (32)], node 0 is always the anchor token at depth 0 (parent[0] = -1, mask[0] = 1).
//   - Topological order: parent[i] < i for every i in [1, count-1].
//   - Any accepted root-to-node path [a_0, a_1, ..., a_{k-1}] therefore satisfies
//     0 = a_0 < a_1 < ... < a_{k-1} < count <= 32, hence a_i >= i for all i,
//     making ascending in-place KV/feature compaction 100% race-free.
struct DFlashTree {
  static constexpr int kMaxNodes = 32;
  int count = 0;
  int32_t tokens[kMaxNodes] = {};
  int32_t parent[kMaxNodes] = {};
  int32_t depth[kMaxNodes] = {};
  uint32_t mask[kMaxNodes] = {};
};

inline void make_dflash_chain_tree(
    int32_t anchor_id,
    const int32_t* draft_toks,
    int n_draft,
    DFlashTree& out) {
  int n = std::min(std::max(0, n_draft), DFlashTree::kMaxNodes - 1);
  out.count = 1 + n;
  out.tokens[0] = anchor_id;
  out.parent[0] = -1;
  out.depth[0] = 0;
  out.mask[0] = 1u;
  for (int i = 0; i < n; ++i) {
    int idx = i + 1;
    out.tokens[idx] = draft_toks[i];
    out.parent[idx] = idx - 1;
    out.depth[idx] = idx;
    out.mask[idx] = out.mask[idx - 1] | (1u << (uint32_t)idx);
  }
}

// Best-first max-cumulative-log-probability tree builder (maximizes E[accepted tokens]
// under the DFlash-2 conditional selector distribution, using at most 15*top_k BF16 dots).
inline void build_dflash2_tree_m16(
    int32_t anchor_id,
    const int32_t* cand_ids,      // [block_size * top_k]
    const float* unary_vals,      // [block_size * top_k]
    const float* gates,           // [block_size * rank]
    const uint16_t* prev_bf16,    // [vocab_size * rank]
    const uint16_t* next_bf16,    // [vocab_size * rank]
    uint32_t block_size,
    uint32_t top_k,
    uint32_t rank,
    uint32_t vocab_size,
    bool softcap_post,
    float final_softcap,
    int max_nodes,
    int max_depth,
    float temp,
    int max_branch,
    DFlashTree& out) {
  out = DFlashTree{};
  out.count = 1;
  out.tokens[0] = anchor_id;
  out.parent[0] = -1;
  out.depth[0] = 0;
  out.mask[0] = 1u;

  int node_cap = std::min(std::max(1, max_nodes), DFlashTree::kMaxNodes);
  int depth_cap = std::min(std::max(0, max_depth), std::min<int>((int)block_size - 1, 15));
  if (node_cap <= 1 || depth_cap <= 0 || top_k == 0 || rank == 0 || vocab_size == 0) return;

  float inv_temp = (temp > 1e-4f) ? (1.0f / temp) : 1.0f;
  int branch_cap = std::min<int>(std::max(1, max_branch), std::min<int>((int)top_k, 16));

  struct FrontierCand {
    float cum_logp;
    int32_t parent;
    int32_t tok;
    int32_t depth;
  };
  static constexpr size_t kMaxFrontier = (size_t)DFlashTree::kMaxNodes * 16u;
  FrontierCand frontier[kMaxFrontier];
  size_t frontier_size = 0;
  float node_cum_logp[DFlashTree::kMaxNodes] = {};
  int node_children[DFlashTree::kMaxNodes] = {};
  node_cum_logp[0] = 0.0f;

  static constexpr uint32_t kStackRank = 512u;
  float cond_stack[kStackRank];
  std::vector<float> cond_heap;
  float* cond = cond_stack;
  if (rank > kStackRank) {
    cond_heap.resize(rank);
    cond = cond_heap.data();
  }

  static constexpr uint32_t kStackTopK = 64u;
  float scores_stack[kStackTopK];
  std::vector<float> scores_heap;
  float* scores = scores_stack;
  if (top_k > kStackTopK) {
    scores_heap.resize(top_k);
    scores = scores_heap.data();
  }

  auto expand_node = [&](int u) {
    int d = out.depth[u];
    if (d >= depth_cap) return;
    uint32_t pos = (uint32_t)(d + 1);
    int32_t prev_tok = out.tokens[u];
    if (prev_tok >= 0 && (uint32_t)prev_tok < vocab_size) {
      const uint16_t* prow = prev_bf16 + (size_t)prev_tok * rank;
      const float* grow = gates + (size_t)pos * rank;
      for (uint32_t r = 0; r < rank; ++r) {
        cond[r] = dt::dt_bf16_to_f32(prow[r]) * grow[r];
      }
    } else {
      std::fill(cond, cond + rank, 0.0f);
    }

    const int32_t* crows = cand_ids + (size_t)pos * top_k;
    const float* urows = unary_vals + (size_t)pos * top_k;
#if STRATA_DF_HAS_PREFETCH
    const size_t row_bytes = (size_t)rank * sizeof(uint16_t);
    const uint32_t pf_init = std::min<uint32_t>(top_k, 16u);
    for (uint32_t pv = 0; pv < pf_init; ++pv) {
      int32_t pcid = crows[pv];
      if (pcid >= 0 && (uint32_t)pcid < vocab_size) {
        const char* p = reinterpret_cast<const char*>(next_bf16 + (size_t)pcid * rank);
        _mm_prefetch(p, _MM_HINT_T0);
        if (row_bytes > 64u) _mm_prefetch(p + 64, _MM_HINT_T0);
      }
    }
#endif
    float max_s = -1e38f;
    for (uint32_t v = 0; v < top_k; ++v) {
#if STRATA_DF_HAS_PREFETCH
      if (v + 16u < top_k) {
        int32_t pcid = crows[v + 16u];
        if (pcid >= 0 && (uint32_t)pcid < vocab_size) {
          const char* p = reinterpret_cast<const char*>(next_bf16 + (size_t)pcid * rank);
          _mm_prefetch(p, _MM_HINT_T0);
          if (row_bytes > 64u) _mm_prefetch(p + 64, _MM_HINT_T0);
        }
      }
#endif
      int32_t cid = crows[v];
      float dot = 0.0f;
      if (cid >= 0 && (uint32_t)cid < vocab_size) {
        const uint16_t* nrow = next_bf16 + (size_t)cid * rank;
#if STRATA_DF_HAS_PREFETCH
        const char* np = reinterpret_cast<const char*>(nrow);
        for (size_t off = 128u; off < row_bytes; off += 64u) {
          _mm_prefetch(np + off, _MM_HINT_T0);
        }
#endif
        for (uint32_t r = 0; r < rank; ++r) {
          dot += dt::dt_bf16_to_f32(nrow[r]) * cond[r];
        }
      }
      float s = dot + urows[v];
      if (softcap_post && final_softcap > 0.0f) {
        s = final_softcap * std::tanh(s / final_softcap);
      }
      s *= inv_temp;
      if (!std::isfinite(s)) s = -1e30f;
      scores[v] = s;
      if (v == 0 || s > max_s) max_s = s;
    }

    float sum_exp = 0.0f;
    for (uint32_t v = 0; v < top_k; ++v) {
      float e = std::exp(scores[v] - max_s);
      if (std::isfinite(e)) sum_exp += e;
    }
    float log_z = max_s + std::log(std::max(sum_exp, 1e-30f));

    int32_t chosen_toks[16];
    float chosen_lp[16];
    int n_chosen = 0;
    for (uint32_t v = 0; v < top_k; ++v) {
      int32_t cid = crows[v];
      float lp = scores[v] - log_z;
      int dup = -1;
      for (int j = 0; j < n_chosen; ++j) {
        if (chosen_toks[j] == cid) { dup = j; break; }
      }
      if (dup >= 0) {
        if (lp > chosen_lp[dup]) chosen_lp[dup] = lp;
        continue;
      }
      if (n_chosen < branch_cap) {
        chosen_toks[n_chosen] = cid;
        chosen_lp[n_chosen] = lp;
        n_chosen++;
      } else {
        int min_j = 0;
        for (int j = 1; j < n_chosen; ++j) {
          if (chosen_lp[j] < chosen_lp[min_j]) min_j = j;
        }
        if (lp > chosen_lp[min_j]) {
          chosen_toks[min_j] = cid;
          chosen_lp[min_j] = lp;
        }
      }
    }
    for (int j = 0; j < n_chosen; ++j) {
      if (frontier_size < kMaxFrontier) {
        frontier[frontier_size++] = {node_cum_logp[u] + chosen_lp[j], (int32_t)u, chosen_toks[j], (int32_t)(d + 1)};
      }
    }
  };

  expand_node(0);

  while (out.count < node_cap && frontier_size > 0) {
    size_t best_i = 0;
    for (size_t i = 1; i < frontier_size; ++i) {
      if (frontier[i].cum_logp > frontier[best_i].cum_logp) best_i = i;
    }
    FrontierCand best = frontier[best_i];
    frontier[best_i] = frontier[--frontier_size];

    if (node_children[best.parent] >= branch_cap) continue;
    int idx = out.count++;
    out.tokens[idx] = best.tok;
    out.parent[idx] = best.parent;
    out.depth[idx] = best.depth;
    out.mask[idx] = out.mask[best.parent] | (1u << (uint32_t)idx);
    node_cum_logp[idx] = best.cum_logp;
    node_children[best.parent]++;
    if (out.count < node_cap) {
      expand_node(idx);
    }
  }

  // enigma-labz draft-tree: reorder the highest-cumulative-logp root-to-leaf path
  // to node indices 0..k while preserving topological order (parent[i] < i) and
  // mask invariants. When verification accepts a prefix of that likeliest path,
  // compact_tree_state() sees accepted_nodes[i] == i and skips the GPU copy.
  static const bool likeliest_first = []() {
    if (const char* el = std::getenv("STRATA_HRX_DF_TREE_LIKELIEST_FIRST")) {
      if (el[0] == '0' && el[1] == '\0') return false;
    }
    return true;
  }();
  if (likeliest_first && out.count > 2) {
    int n = out.count;
    bool on_path[DFlashTree::kMaxNodes] = {};
    int32_t old_to_new[DFlashTree::kMaxNodes];
    int32_t new_to_old[DFlashTree::kMaxNodes];
    for (int i = 0; i < n; ++i) old_to_new[i] = -1;

    int cur = 0;
    int pos_n = 0;
    while (cur >= 0 && cur < n && !on_path[cur]) {
      on_path[cur] = true;
      old_to_new[cur] = pos_n;
      new_to_old[pos_n++] = cur;
      int best_child = -1;
      float best_lp = -1e38f;
      for (int c = cur + 1; c < n; ++c) {
        if (out.parent[c] == cur) {
          if (best_child < 0 || node_cum_logp[c] > best_lp) {
            best_lp = node_cum_logp[c];
            best_child = c;
          }
        }
      }
      cur = best_child;
    }
    for (int i = 0; i < n; ++i) {
      if (!on_path[i]) {
        old_to_new[i] = pos_n;
        new_to_old[pos_n++] = i;
      }
    }

    DFlashTree reordered;
    reordered.count = n;
    for (int ni = 0; ni < n; ++ni) {
      int oi = new_to_old[ni];
      reordered.tokens[ni] = out.tokens[oi];
      reordered.depth[ni] = out.depth[oi];
      if (ni == 0) {
        reordered.parent[0] = -1;
        reordered.mask[0] = 1u;
      } else {
        int np = old_to_new[out.parent[oi]];
        reordered.parent[ni] = np;
        reordered.mask[ni] = reordered.mask[np] | (1u << (uint32_t)ni);
      }
    }
    out = reordered;
  }
}

// Greedy lossless tree verifier (100% bit-exact with greedy single-token decoding).
// Walks from node 0: at node u, checks if any child c has tree.tokens[c] == verify_preds[u].
// Returns n_accept (0..tree.count-1), populates out_accepted_nodes ([0, c1, ..., ck])
// and out_accepted_tokens ([tok(c1), ..., tok(ck)]), and sets out_bonus_tok = verify_preds[last_u].
inline int verify_dflash2_tree_greedy(
    const DFlashTree& tree,
    const int32_t* verify_preds,
    std::vector<int32_t>& out_accepted_nodes,
    std::vector<int32_t>& out_accepted_tokens,
    int32_t& out_bonus_tok) {
  out_accepted_nodes.clear();
  out_accepted_tokens.clear();
  if (tree.count <= 0) {
    out_bonus_tok = 0;
    return 0;
  }
  int u = 0;
  out_accepted_nodes.push_back(0);
  while (true) {
    int32_t pred = verify_preds[u];
    int next_u = -1;
    for (int c = u + 1; c < tree.count; ++c) {
      if (tree.parent[c] == u && tree.tokens[c] == pred) {
        next_u = c;
        break;
      }
    }
    if (next_u < 0) {
      out_bonus_tok = pred;
      break;
    }
    out_accepted_nodes.push_back(next_u);
    out_accepted_tokens.push_back(pred);
    u = next_u;
  }
  return (int)out_accepted_tokens.size();
}

// Minimal self-contained GGUF v3 reader for standalone DFlash drafter models.
struct DFlashGguf {
  FILE* fp = nullptr;
  uint64_t file_size = 0;
  uint64_t data_offset = 0;
  DFlashConfig cfg;
  std::unordered_map<std::string, dt::DenseTensorDesc> tensors;

  ~DFlashGguf() {
    if (fp) {
      std::fclose(fp);
      fp = nullptr;
    }
  }

  static bool read_exact(FILE* f, void* dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, f) == n;
  }
  static bool read_u32(FILE* f, uint32_t& v) { return read_exact(f, &v, 4); }
  static bool read_i32(FILE* f, int32_t& v) { return read_exact(f, &v, 4); }
  static bool read_u64(FILE* f, uint64_t& v) { return read_exact(f, &v, 8); }
  static bool read_f32(FILE* f, float& v) { return read_exact(f, &v, 4); }
  static bool read_str(FILE* f, std::string& out) {
    uint64_t len = 0;
    if (!read_u64(f, len) || len > (64ULL * 1024 * 1024)) return false;
    out.resize((size_t)len);
    return len == 0 || read_exact(f, out.data(), (size_t)len);
  }
  static uint64_t scalar_size(uint32_t t) {
    switch (t) {
      case 0: case 1: case 7: return 1; // u8, i8, bool
      case 2: case 3: return 2;         // u16, i16
      case 4: case 5: case 6: return 4; // u32, i32, f32
      case 10: case 11: case 12: return 8; // u64, i64, f64
      default: return 0;
    }
  }
  static bool skip_val(FILE* f, uint32_t t) {
    if (t == 8) {
      std::string tmp;
      return read_str(f, tmp);
    }
    if (t == 9) {
      uint32_t et = 0;
      uint64_t cnt = 0;
      if (!read_u32(f, et) || !read_u64(f, cnt)) return false;
      if (et == 8) {
        std::string tmp;
        for (uint64_t i = 0; i < cnt; ++i) if (!read_str(f, tmp)) return false;
        return true;
      }
      uint64_t ss = scalar_size(et);
      if (ss == 0) return false;
      return dt::dt_fseek64(f, (int64_t)(cnt * ss), SEEK_CUR) == 0;
    }
    uint64_t ss = scalar_size(t);
    if (ss == 0) return false;
    return dt::dt_fseek64(f, (int64_t)ss, SEEK_CUR) == 0;
  }
  static bool read_num_u32(FILE* f, uint32_t t, uint32_t& out) {
    if (t == 4) return read_u32(f, out);
    if (t == 5) { int32_t v = 0; if (!read_i32(f, v)) return false; out = (uint32_t)v; return true; }
    if (t == 10) { uint64_t v = 0; if (!read_exact(f, &v, 8)) return false; out = (uint32_t)v; return true; }
    if (t == 11) { int64_t v = 0; if (!read_exact(f, &v, 8)) return false; out = (uint32_t)v; return true; }
    return skip_val(f, t);
  }
  static bool read_num_f32(FILE* f, uint32_t t, float& out) {
    if (t == 6) return read_f32(f, out);
    if (t == 12) { double d = 0.0; if (!read_exact(f, &d, 8)) return false; out = (float)d; return true; }
    return skip_val(f, t);
  }
  static uint64_t tensor_nbytes(uint32_t type, const std::vector<uint64_t>& dims) {
    uint64_t ne = 1;
    for (uint64_t d : dims) ne *= d;
    size_t be = dt::dt_type_block_elems(type);
    size_t bb = dt::dt_type_block_bytes(type);
    if (be == 0 || bb == 0) return 0;
    return ((ne + be - 1) / be) * bb;
  }

  bool open(const std::string& path, std::string& err_out) {
#ifdef _WIN32
    std::wstring wp;
    // Use standard UTF-8 path conversion via MultiByteToWideChar if needed
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen > 0) {
      wp.resize((size_t)wlen);
      MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wp.data(), wlen);
      fp = _wfopen(wp.c_str(), L"rb");
    } else {
      fp = std::fopen(path.c_str(), "rb");
    }
#else
    fp = std::fopen(path.c_str(), "rb");
#endif
    if (!fp) {
      err_out = "failed to open DFlash GGUF: " + path;
      return false;
    }
    dt::dt_fseek64(fp, 0, SEEK_END);
#ifdef _WIN32
    file_size = (uint64_t)_ftelli64(fp);
#else
    file_size = (uint64_t)ftello(fp);
#endif
    dt::dt_fseek64(fp, 0, SEEK_SET);

    char magic[4] = {};
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_exact(fp, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !read_u32(fp, ver) || ver < 2 || ver > 3 ||
        !read_u64(fp, n_tensors) || !read_u64(fp, n_kv)) {
      err_out = "invalid GGUF header";
      return false;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string key;
      uint32_t vt = 0;
      if (!read_str(fp, key) || !read_u32(fp, vt)) {
        err_out = "corrupt GGUF KV entry";
        return false;
      }
      if (key == "general.architecture" && vt == 8) {
        read_str(fp, cfg.arch);
      } else if (key == "general.alignment") {
        uint32_t a = 32;
        if (read_num_u32(fp, vt, a) && a > 0) alignment = a;
      } else if (key == "dflash.block_count") {
        read_num_u32(fp, vt, cfg.n_layer);
      } else if (key == "dflash.embedding_length") {
        read_num_u32(fp, vt, cfg.n_embd);
      } else if (key == "dflash.feed_forward_length") {
        read_num_u32(fp, vt, cfg.n_ff);
      } else if (key == "dflash.attention.head_count") {
        read_num_u32(fp, vt, cfg.n_head);
      } else if (key == "dflash.attention.head_count_kv") {
        read_num_u32(fp, vt, cfg.n_head_kv);
      } else if (key == "dflash.attention.key_length") {
        read_num_u32(fp, vt, cfg.head_dim);
      } else if (key == "dflash.block_size") {
        read_num_u32(fp, vt, cfg.block_size);
      } else if (key == "dflash.conv_kernel_size") {
        read_num_u32(fp, vt, cfg.conv_kernel_size);
      } else if (key == "dflash.conv_group_size") {
        read_num_u32(fp, vt, cfg.conv_group_size);
      } else if (key == "dflash.selector_rank") {
        read_num_u32(fp, vt, cfg.selector_rank);
      } else if (key == "dflash.selector_top_k") {
        read_num_u32(fp, vt, cfg.selector_top_k);
      } else if (key == "dflash.attention.sliding_window") {
        uint32_t sw = 0;
        if (read_num_u32(fp, vt, sw)) cfg.swa_window = (int)sw;
      } else if (key == "dflash.attention.layer_norm_rms_epsilon") {
        read_num_f32(fp, vt, cfg.rms_eps);
      } else if (key == "dflash.rope.freq_base") {
        read_num_f32(fp, vt, cfg.rope_freq_base);
      } else if (key == "dflash.logit_scale") {
        read_num_f32(fp, vt, cfg.logit_scale);
      } else if (key == "dflash.final_logit_softcapping") {
        read_num_f32(fp, vt, cfg.final_softcap);
      } else if (key == "dflash.selector.softcap_after_correction" && vt == 7) {
        uint8_t b = 0;
        if (!read_exact(fp, &b, 1)) return false;
        cfg.softcap_post = (b != 0);
      } else if (key == "tokenizer.ggml.mask_token_id") {
        uint32_t mid = 0;
        if (read_num_u32(fp, vt, mid)) cfg.mask_token_id = (int32_t)mid;
      } else if (key == "dflash.target_layers" && vt == 9) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!read_u32(fp, et) || !read_u64(fp, cnt)) return false;
        cfg.target_layers.resize((size_t)cnt, 0);
        for (uint64_t j = 0; j < cnt; ++j) {
          uint32_t v = 0;
          if (!read_num_u32(fp, et, v)) return false;
          cfg.target_layers[(size_t)j] = (int32_t)v;
        }
      } else if (key == "dflash.attention.sliding_window_pattern" && vt == 9) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!read_u32(fp, et) || !read_u64(fp, cnt)) return false;
        cfg.swa_pattern.resize((size_t)cnt, 0);
        for (uint64_t j = 0; j < cnt; ++j) {
          if (et == 7) {
            uint8_t b = 0;
            if (!read_exact(fp, &b, 1)) return false;
            cfg.swa_pattern[(size_t)j] = b ? 1 : 0;
          } else {
            uint32_t v = 0;
            if (!read_num_u32(fp, et, v)) return false;
            cfg.swa_pattern[(size_t)j] = v ? 1 : 0;
          }
        }
      } else {
        if (!skip_val(fp, vt)) {
          err_out = "failed skipping GGUF KV: " + key;
          return false;
        }
      }
    }

    if (cfg.head_dim == 0 && cfg.n_head > 0) cfg.head_dim = cfg.n_embd / cfg.n_head;
    if (cfg.n_head_kv == 0) cfg.n_head_kv = cfg.n_head;
    cfg.q_dim = cfg.n_head * cfg.head_dim;
    cfg.kv_dim = cfg.n_head_kv * cfg.head_dim;

    for (uint64_t i = 0; i < n_tensors; ++i) {
      dt::DenseTensorDesc td;
      uint32_t nd = 0;
      if (!read_str(fp, td.name) || !read_u32(fp, nd) || nd > 4) {
        err_out = "corrupt tensor entry in DFlash GGUF";
        return false;
      }
      td.dims.resize(nd);
      for (uint32_t d = 0; d < nd; ++d) {
        if (!read_u64(fp, td.dims[d])) return false;
      }
      if (!read_u32(fp, td.type) || !read_u64(fp, td.offset)) return false;
      td.nbytes = tensor_nbytes(td.type, td.dims);
      tensors[td.name] = std::move(td);
    }

    auto sp = tensors.find("selector_predecessor.weight");
    if (sp != tensors.end() && sp->second.dims.size() >= 2) {
      cfg.vocab_size = (uint32_t)sp->second.dims[1];
    }

#ifdef _WIN32
    uint64_t cur = (uint64_t)_ftelli64(fp);
#else
    uint64_t cur = (uint64_t)ftello(fp);
#endif
    data_offset = (cur + alignment - 1) & ~(alignment - 1);

    if (cfg.arch != "dflash") {
      err_out = "expected architecture 'dflash', got '" + cfg.arch + "'";
      return false;
    }
    if (cfg.n_layer == 0 || cfg.n_embd == 0 || cfg.block_size < 2 || cfg.target_layers.empty()) {
      err_out = "incomplete DFlash metadata";
      return false;
    }
    return true;
  }

  bool read_tensor_bytes(const std::string& name, std::vector<uint8_t>& out) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) return false;
    const auto& td = it->second;
    out.resize((size_t)td.nbytes);
    uint64_t pos = data_offset + td.offset;
    if (dt::dt_fseek64(fp, (int64_t)pos, SEEK_SET) != 0) return false;
    return td.nbytes == 0 || std::fread(out.data(), 1, (size_t)td.nbytes, fp) == (size_t)td.nbytes;
  }
};

enum class DFlashVramMode : int {
  ZERO_STEAL = 0, // Give 100% of VRAM budget to target; place drafter only in post-target spare VRAM, spilling excess to GTT
  GTT        = 1, // Force all drafter buffers into GTT (0 bytes VRAM)
  RESERVE    = 2  // Legacy: subtract estimated drafter VRAM from target budget upfront
};

inline const char* dflash_vram_mode_name(DFlashVramMode m) {
  switch (m) {
    case DFlashVramMode::ZERO_STEAL: return "zero_steal";
    case DFlashVramMode::GTT:        return "gtt";
    case DFlashVramMode::RESERVE:    return "reserve";
  }
  return "zero_steal";
}

inline bool parse_dflash_vram_mode(const std::string& raw, DFlashVramMode& out) {
  std::string s;
  s.reserve(raw.size());
  for (char c : raw) {
    if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    s.push_back(c);
  }
  if (s == "zero_steal" || s == "zero-steal" || s == "auto" || s == "spare") {
    out = DFlashVramMode::ZERO_STEAL;
    return true;
  }
  if (s == "gtt" || s == "spill" || s == "cpu") {
    out = DFlashVramMode::GTT;
    return true;
  }
  if (s == "reserve" || s == "legacy" || s == "vram") {
    out = DFlashVramMode::RESERVE;
    return true;
  }
  return false;
}

inline uint64_t compute_dflash_spare_vram(uint64_t target_budget_bytes,
                                          uint64_t target_used_vram_bytes,
                                          DFlashVramMode mode) {
  if (mode == DFlashVramMode::GTT) return 0ULL;
  if (mode == DFlashVramMode::RESERVE) return UINT64_MAX;
  return (target_budget_bytes > target_used_vram_bytes)
             ? (target_budget_bytes - target_used_vram_bytes)
             : 0ULL;
}

struct DFlashPlacementPlan {
  bool scratch_in_vram = false;
  bool kv_in_vram = false;
  std::vector<uint8_t> weight_in_vram; // 1 = VRAM, 0 = GTT
  uint64_t planned_vram_bytes = 0;
  uint64_t planned_gtt_bytes = 0;
};

// Priority placement planner for Zero-VRAM-Steal DFlash drafter:
//   1) Runtime scratch + small norms/conv_base/selector_hidden
//   2) Drafter KV cache
//   3) Projection weights (fc + per-layer conv_proj/wq/wk/wv/wo/wg/wu/wd)
// Guarantees planned_vram_bytes <= spare_vram_bytes with zero overflow.
inline DFlashPlacementPlan plan_dflash_placement(uint64_t scratch_and_small_bytes,
                                                 uint64_t kv_bytes,
                                                 const std::vector<uint64_t>& weight_sizes,
                                                 uint64_t spare_vram_bytes) {
  DFlashPlacementPlan plan;
  plan.weight_in_vram.assign(weight_sizes.size(), 0);
  uint64_t rem = spare_vram_bytes;
  auto try_take = [&](uint64_t sz) -> bool {
    if (sz == 0ULL) return (spare_vram_bytes > 0ULL);
    if (rem == UINT64_MAX) {
      plan.planned_vram_bytes += sz;
      return true;
    }
    if (sz <= rem) {
      rem -= sz;
      plan.planned_vram_bytes += sz;
      return true;
    }
    plan.planned_gtt_bytes += sz;
    return false;
  };
  plan.scratch_in_vram = try_take(scratch_and_small_bytes);
  plan.kv_in_vram = try_take(kv_bytes);
  for (size_t i = 0; i < weight_sizes.size(); ++i) {
    plan.weight_in_vram[i] = try_take(weight_sizes[i]) ? 1u : 0u;
  }
  return plan;
}

// Estimate GPU VRAM required by a DFlash-2 drafter GGUF (weights excluding CPU-resident selector tables + KV + scratch).
// Returns 0 if the GGUF header cannot be read (caller should fall back to conservative static reserve).
inline uint64_t estimate_dflash_vram_bytes(const std::string& gguf_path,
                                           dt::KvType kv_type,
                                           int block_override,
                                           uint64_t max_seq,
                                           uint64_t scratch_pad_bytes = 96ULL * 1024ULL * 1024ULL) {
  DFlashGguf g;
  std::string err_s;
  if (!g.open(gguf_path, err_s)) return 0ULL;
  if (block_override > 0) g.cfg.block_size = (uint32_t)block_override;
  uint64_t gpu_bytes = 0ULL;
  for (const auto& kv : g.tensors) {
    if (kv.first == "selector_predecessor.weight" || kv.first == "selector_successor.weight") continue;
    gpu_bytes += kv.second.nbytes;
  }
  int kv_cap = dt::compute_kv_cap((int)max_seq, g.cfg.swa_window, (int)std::max<uint32_t>(g.cfg.block_size * 4u, 256u));
  uint64_t kv_bytes = (uint64_t)g.cfg.n_layer * 2ULL * (uint64_t)kv_cap * (uint64_t)dt::kv_row_bytes(kv_type, g.cfg.kv_dim);
  return gpu_bytes + kv_bytes + scratch_pad_bytes;
}

struct DFlashDrafter {
  hrx_hal_runtime_t* rt = nullptr;
  std::string kernel_dir;
  DFlashGguf gguf;
  DFlashConfig cfg;
  dt::KvType kv_type = dt::KV_F16;
  int kv_cap = 2048;

  // CPU-resident BF16 selector tables (~206 MiB saved from VRAM)
  std::vector<uint16_t> sel_prev_bf16;
  std::vector<uint16_t> sel_next_bf16;
  // Reusable host staging buffers (avoids 15x redundant mask_token_id fread + heap allocs per round)
  std::vector<float> cached_mask_emb;
  std::vector<float> h_dr_emb_buf;
  std::vector<float> h_dr_anchor_buf;
  std::vector<int32_t> h_dr_cands_buf;
  std::vector<float> h_dr_unary_buf;
  std::vector<float> h_dr_gates_buf;

  // GPU weights (VRAM, spilling to GTT if VRAM budget exceeded)
  std::vector<hrx_hal_buffer_t*> owned_bufs;
  uint64_t vram_bytes = 0;
  uint64_t gtt_bytes = 0;
  uint64_t vram_budget_cap = UINT64_MAX;

  hrx_hal_buffer_t* b_fc = nullptr;
  hrx_hal_buffer_t* b_enc_output_norm = nullptr;
  hrx_hal_buffer_t* b_output_norm = nullptr;
  hrx_hal_buffer_t* b_selector_hidden = nullptr;
  hrx_hal_buffer_t* b_draft_lm_head = nullptr;
  std::vector<int32_t> draft_vocab_map;
  strata::spec::TwoTierVocabIndex two_tier_dv;
  bool use_two_tier_dv = false;
  int active_dv_tier = 2;
  const std::vector<std::string>* target_vocab_ptr = nullptr;

  struct Layer {
    hrx_hal_buffer_t* attn_norm = nullptr;
    hrx_hal_buffer_t* ffn_norm = nullptr;
    hrx_hal_buffer_t* q_norm = nullptr;
    hrx_hal_buffer_t* k_norm = nullptr;
    hrx_hal_buffer_t* attn_conv_base = nullptr;
    hrx_hal_buffer_t* attn_conv_proj = nullptr;
    hrx_hal_buffer_t* ffn_conv_base = nullptr;
    hrx_hal_buffer_t* ffn_conv_proj = nullptr;
    hrx_hal_buffer_t* wq = nullptr;
    hrx_hal_buffer_t* wk = nullptr;
    hrx_hal_buffer_t* wv = nullptr;
    hrx_hal_buffer_t* wo = nullptr;
    hrx_hal_buffer_t* wg = nullptr;
    hrx_hal_buffer_t* wu = nullptr;
    hrx_hal_buffer_t* wd = nullptr;
    hrx_hal_buffer_t* kcache = nullptr;
    hrx_hal_buffer_t* vcache = nullptr;
  };
  std::vector<Layer> layers;

  hrx_hal_buffer_t* alloc_gtt_only(size_t bytes) {
    char err[512] = {};
    hrx_hal_buffer_t* b = nullptr;
    if (hrx_hal_buffer_create_spill(rt, bytes, &b, err, sizeof(err)) == 0) {
      owned_bufs.push_back(b);
      gtt_bytes += bytes;
      return b;
    }
    std::fprintf(stderr, "FATAL [DFLASH] GTT spill alloc failed (%zu bytes): %s\n", bytes, err);
    std::exit(1);
  }

  hrx_hal_buffer_t* alloc_pref_vram(size_t bytes, bool& used_gtt) {
    char err[512] = {};
    hrx_hal_buffer_t* b = nullptr;
    const bool within_cap = (vram_budget_cap == UINT64_MAX) ||
                            (vram_bytes <= vram_budget_cap && (uint64_t)bytes <= (vram_budget_cap - vram_bytes));
    if (within_cap && hrx_hal_buffer_create(rt, bytes, &b, err, sizeof(err)) == 0) {
      owned_bufs.push_back(b);
      vram_bytes += bytes;
      used_gtt = false;
      return b;
    }
    if (hrx_hal_buffer_create_spill(rt, bytes, &b, err, sizeof(err)) == 0) {
      owned_bufs.push_back(b);
      gtt_bytes += bytes;
      used_gtt = true;
      return b;
    }
    std::fprintf(stderr, "FATAL [DFLASH] alloc failed (%zu bytes): %s\n", bytes, err);
    std::exit(1);
  }

  static bool quantize_bf16_to_q8_0(const uint8_t* src_bf16, size_t nelems, std::vector<uint8_t>& dst) {
    if (!src_bf16 || nelems == 0 || (nelems % 32u) != 0u) return false;
    const size_t nblk = nelems / 32u;
    dst.resize(nblk * 34u);
    const uint16_t* bf = reinterpret_cast<const uint16_t*>(src_bf16);
    for (size_t b = 0; b < nblk; ++b) {
      float buf[32];
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) {
        float v = dt::dt_bf16_to_f32(bf[b * 32u + (size_t)j]);
        buf[j] = v;
        float av = std::fabs(v);
        if (av > amax) amax = av;
      }
      float d_f32 = amax / 127.0f;
      uint16_t dh = dt::dt_f32_to_fp16(d_f32);
      float d = dt::dt_fp16_to_f32(dh);
      float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
      uint8_t* out = dst.data() + b * 34u;
      std::memcpy(out, &dh, 2);
      int8_t* qs = reinterpret_cast<int8_t*>(out + 2);
      for (int j = 0; j < 32; ++j) {
        int qi = (int)std::lround(buf[j] * inv_d);
        if (qi < -127) qi = -127;
        else if (qi > 127) qi = 127;
        qs[j] = (int8_t)qi;
      }
    }
    return true;
  }

  hrx_hal_buffer_t* upload_conv_proj_maybe_q8(const std::string& name, std::vector<uint8_t>& chunk,
                                              bool force_gtt, bool conv_q8_on) {
    auto it = gguf.tensors.find(name);
    if (!conv_q8_on || it == gguf.tensors.end() || it->second.type != 30 ||
        it->second.dims.size() < 2 || (it->second.dims[0] % 32u) != 0u) {
      return upload_tensor(name, chunk, force_gtt);
    }
    auto& td = it->second;
    std::vector<uint8_t> raw((size_t)td.nbytes);
    uint64_t pos = gguf.data_offset + td.offset;
    if (dt::dt_fseek64(gguf.fp, (int64_t)pos, SEEK_SET) != 0 ||
        std::fread(raw.data(), 1, raw.size(), gguf.fp) != raw.size()) {
      std::fprintf(stderr, "FATAL [DFLASH] read failed for conv_q8: %s\n", name.c_str());
      std::exit(1);
    }
    std::vector<uint8_t> q8;
    if (!quantize_bf16_to_q8_0(raw.data(), raw.size() / 2u, q8)) {
      return upload_tensor(name, chunk, force_gtt);
    }
    hrx_hal_buffer_t* b = nullptr;
    char err[512] = {};
    if (force_gtt && hrx_hal_buffer_create_spill(rt, q8.size(), &b, err, sizeof(err)) == 0) {
      owned_bufs.push_back(b);
      gtt_bytes += q8.size();
    } else {
      bool g = false;
      b = alloc_pref_vram(q8.size(), g);
    }
    if (hrx_hal_buffer_upload(rt, b, q8.data(), q8.size(), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DFLASH] upload failed for conv_q8 %s: %s\n", name.c_str(), err);
      std::exit(1);
    }
    td.type = 8;
    td.nbytes = (uint64_t)q8.size();
    return b;
  }

  hrx_hal_buffer_t* upload_tensor(const std::string& name, std::vector<uint8_t>& chunk, bool force_gtt = false) {
    auto it = gguf.tensors.find(name);
    if (it == gguf.tensors.end()) {
      std::fprintf(stderr, "FATAL [DFLASH] missing tensor: %s\n", name.c_str());
      std::exit(1);
    }
    const auto& td = it->second;
    hrx_hal_buffer_t* b = nullptr;
    char err[512] = {};
    if (force_gtt && hrx_hal_buffer_create_spill(rt, (size_t)td.nbytes, &b, err, sizeof(err)) == 0) {
      owned_bufs.push_back(b);
      gtt_bytes += td.nbytes;
    } else {
      bool g = false;
      b = alloc_pref_vram((size_t)td.nbytes, g);
    }
    uint64_t pos = gguf.data_offset + td.offset;
    if (dt::dt_fseek64(gguf.fp, (int64_t)pos, SEEK_SET) != 0) {
      std::fprintf(stderr, "FATAL [DFLASH] seek failed: %s\n", name.c_str());
      std::exit(1);
    }
    uint64_t rem = td.nbytes, off = 0;
    while (rem > 0) {
      size_t n = (size_t)std::min<uint64_t>(rem, chunk.size());
      if (std::fread(chunk.data(), 1, n, gguf.fp) != n ||
          hrx_hal_buffer_upload_slice(rt, b, (size_t)off, chunk.data(), n, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DFLASH] upload failed: %s\n", name.c_str());
        std::exit(1);
      }
      off += n;
      rem -= n;
    }
    return b;
  }

  bool load(hrx_hal_runtime_t* runtime,
            const std::string& kdir,
            const std::string& gguf_path,
            const dt::DenseConfig& target_cfg,
            dt::KvType kvt,
            int block_override,
            uint64_t max_seq,
            FILE* log_fp,
            uint64_t vram_budget_bytes = UINT64_MAX,
            const std::vector<std::string>* target_vocab = nullptr) {
    target_vocab_ptr = target_vocab;
    if (kvt == dt::KV_Q4_0 || kvt == dt::KV_Q4ROT) {
      std::fprintf(stderr, "FATAL [DFLASH] --kv-type %s is not supported with --dflash (use f32|f16|q8_0|fp8)\n",
                   dt::kv_type_name(kvt));
      return false;
    }
    if (target_cfg.ple_dim > 0) {
      std::fprintf(stderr, "FATAL [DFLASH] Per-Layer Embeddings (PLE, ple_dim=%u) are not supported with --dflash\n", target_cfg.ple_dim);
      return false;
    }
    rt = runtime;
    kernel_dir = kdir;
    kv_type = (kvt == dt::KV_FP8) ? dt::KV_Q8_0 : kvt;
    vram_budget_cap = vram_budget_bytes;

    std::string err_s;
    if (!gguf.open(gguf_path, err_s)) {
      std::fprintf(stderr, "FATAL [DFLASH] %s\n", err_s.c_str());
      return false;
    }
    cfg = gguf.cfg;
    if (block_override > 0) cfg.block_size = (uint32_t)block_override;
    // IMPORTANT: Do NOT inherit target's logit_scale / final_softcap!
    // llama_dflash.cpp:668 reads ONLY the draft model's own GGUF metadata
    // (dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf omits both -> 0.0 / no transform).
    // Inheriting target's logit_scale (0.1961) shrinks unary logits by 5x and destroys acceptance rate.

    // Validate compatibility with target model
    if (cfg.n_embd != target_cfg.n_embd) {
      std::fprintf(stderr, "FATAL [DFLASH] n_embd mismatch (draft=%u, target=%u)\n", cfg.n_embd, target_cfg.n_embd);
      return false;
    }
    if (cfg.vocab_size > 0 && target_cfg.vocab_size > 0 && cfg.vocab_size != target_cfg.vocab_size) {
      std::fprintf(stderr, "FATAL [DFLASH] vocab_size mismatch (draft=%u, target=%u)\n", cfg.vocab_size, target_cfg.vocab_size);
      return false;
    }
    for (int32_t tl : cfg.target_layers) {
      if (tl < 0 || (uint32_t)tl >= target_cfg.n_layer) {
        std::fprintf(stderr, "FATAL [DFLASH] target_layer %d out of range [0..%u)\n", tl, target_cfg.n_layer);
        return false;
      }
    }

    // Load CPU-resident BF16 selector tables (~206 MiB total, zero VRAM cost)
    auto load_bf16_cpu = [&](const std::string& name, std::vector<uint16_t>& dst) -> bool {
      auto it = gguf.tensors.find(name);
      if (it == gguf.tensors.end() || it->second.type != 30) {
        std::fprintf(stderr, "FATAL [DFLASH] missing or non-BF16 selector tensor: %s\n", name.c_str());
        return false;
      }
      size_t n_u16 = (size_t)(it->second.nbytes / 2);
      dst.resize(n_u16);
      uint64_t pos = gguf.data_offset + it->second.offset;
      if (dt::dt_fseek64(gguf.fp, (int64_t)pos, SEEK_SET) != 0 ||
          std::fread(dst.data(), 2, n_u16, gguf.fp) != n_u16) {
        std::fprintf(stderr, "FATAL [DFLASH] failed reading %s\n", name.c_str());
        return false;
      }
      return true;
    };
    if (!load_bf16_cpu("selector_predecessor.weight", sel_prev_bf16) ||
        !load_bf16_cpu("selector_successor.weight", sel_next_bf16)) {
      return false;
    }

    // Plan priority VRAM/GTT placement within post-target spare VRAM cap (Zero-VRAM-Steal)
    kv_cap = dt::compute_kv_cap((int)max_seq, cfg.swa_window, (int)std::max<uint32_t>(cfg.block_size * 4u, 256u));
    size_t kv_half_b = (size_t)kv_cap * dt::kv_row_bytes(kv_type, cfg.kv_dim);
    auto tensor_nbytes = [&](const std::string& name) -> uint64_t {
      auto it = gguf.tensors.find(name);
      return (it != gguf.tensors.end()) ? it->second.nbytes : 0ULL;
    };
    constexpr uint64_t kDraftScratchPad = 96ULL * 1024ULL * 1024ULL;
    uint64_t small_bytes = tensor_nbytes("enc.output_norm.weight") +
                           tensor_nbytes("output_norm.weight") +
                           tensor_nbytes("selector_hidden.weight");
    std::vector<uint64_t> large_weight_sizes;
    large_weight_sizes.reserve(1u + (size_t)cfg.n_layer * 9u);
    const bool df_conv_q8 = dt::DenseTransformerEngine::env_flag("STRATA_HRX_DF_CONV_Q8", true);
    auto conv_proj_nbytes = [&](const std::string& name) -> uint64_t {
      auto it = gguf.tensors.find(name);
      if (it == gguf.tensors.end()) return 0ULL;
      if (df_conv_q8 && it->second.type == 30 && it->second.dims.size() >= 2 && (it->second.dims[0] % 32u) == 0u) {
        return (it->second.nbytes / 64ULL) * 34ULL;
      }
      return it->second.nbytes;
    };
    large_weight_sizes.push_back(tensor_nbytes("fc.weight"));
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      small_bytes += tensor_nbytes(pfx + "attn_norm.weight") +
                     tensor_nbytes(pfx + "ffn_norm.weight") +
                     tensor_nbytes(pfx + "attn_q_norm.weight") +
                     tensor_nbytes(pfx + "attn_k_norm.weight") +
                     tensor_nbytes(pfx + "attn_conv_base") +
                     tensor_nbytes(pfx + "ffn_conv_base");
      large_weight_sizes.push_back(conv_proj_nbytes(pfx + "attn_conv_proj.weight"));
      large_weight_sizes.push_back(conv_proj_nbytes(pfx + "ffn_conv_proj.weight"));
      large_weight_sizes.push_back(tensor_nbytes(pfx + "attn_q.weight"));
      large_weight_sizes.push_back(tensor_nbytes(pfx + "attn_k.weight"));
      large_weight_sizes.push_back(tensor_nbytes(pfx + "attn_v.weight"));
      large_weight_sizes.push_back(tensor_nbytes(pfx + "attn_output.weight"));
      large_weight_sizes.push_back(tensor_nbytes(pfx + "ffn_gate.weight"));
      large_weight_sizes.push_back(tensor_nbytes(pfx + "ffn_up.weight"));
      large_weight_sizes.push_back(tensor_nbytes(pfx + "ffn_down.weight"));
    }
    uint64_t total_kv_bytes = (uint64_t)cfg.n_layer * 2ULL * (uint64_t)kv_half_b;
    DFlashPlacementPlan plan = plan_dflash_placement(
        small_bytes + kDraftScratchPad, total_kv_bytes, large_weight_sizes, vram_budget_cap);
    const bool small_gtt = !plan.scratch_in_vram;
    const bool kv_gtt = !plan.kv_in_vram;
    size_t w_idx = 0;
    auto next_w_gtt = [&]() -> bool {
      bool g = (w_idx < plan.weight_in_vram.size()) ? (plan.weight_in_vram[w_idx] == 0u) : true;
      ++w_idx;
      return g;
    };

    // Upload GPU tensors (5 layers + fc + norms + selector_hidden)
    std::vector<uint8_t> chunk(16ULL * 1024 * 1024);
    b_fc = upload_tensor("fc.weight", chunk, next_w_gtt());
    b_enc_output_norm = upload_tensor("enc.output_norm.weight", chunk, small_gtt);
    b_output_norm = upload_tensor("output_norm.weight", chunk, small_gtt);
    b_selector_hidden = upload_tensor("selector_hidden.weight", chunk, small_gtt);

    layers.resize(cfg.n_layer);
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      auto& lw = layers[l];
      lw.attn_norm = upload_tensor(pfx + "attn_norm.weight", chunk, small_gtt);
      lw.ffn_norm = upload_tensor(pfx + "ffn_norm.weight", chunk, small_gtt);
      lw.q_norm = upload_tensor(pfx + "attn_q_norm.weight", chunk, small_gtt);
      lw.k_norm = upload_tensor(pfx + "attn_k_norm.weight", chunk, small_gtt);
      lw.attn_conv_base = upload_tensor(pfx + "attn_conv_base", chunk, small_gtt);
      lw.attn_conv_proj = upload_conv_proj_maybe_q8(pfx + "attn_conv_proj.weight", chunk, next_w_gtt(), df_conv_q8);
      lw.ffn_conv_base = upload_tensor(pfx + "ffn_conv_base", chunk, small_gtt);
      lw.ffn_conv_proj = upload_conv_proj_maybe_q8(pfx + "ffn_conv_proj.weight", chunk, next_w_gtt(), df_conv_q8);
      lw.wq = upload_tensor(pfx + "attn_q.weight", chunk, next_w_gtt());
      lw.wk = upload_tensor(pfx + "attn_k.weight", chunk, next_w_gtt());
      lw.wv = upload_tensor(pfx + "attn_v.weight", chunk, next_w_gtt());
      lw.wo = upload_tensor(pfx + "attn_output.weight", chunk, next_w_gtt());
      lw.wg = upload_tensor(pfx + "ffn_gate.weight", chunk, next_w_gtt());
      lw.wu = upload_tensor(pfx + "ffn_up.weight", chunk, next_w_gtt());
      lw.wd = upload_tensor(pfx + "ffn_down.weight", chunk, next_w_gtt());
      bool g = false;
      lw.kcache = kv_gtt ? alloc_gtt_only(kv_half_b) : alloc_pref_vram(kv_half_b, g);
      lw.vcache = kv_gtt ? alloc_gtt_only(kv_half_b) : alloc_pref_vram(kv_half_b, g);
    }

    if (log_fp) {
      std::string tl_s;
      for (size_t i = 0; i < cfg.target_layers.size(); ++i) {
        if (i) tl_s += ",";
        tl_s += std::to_string(cfg.target_layers[i]);
      }
      char cap_s[48];
      if (vram_budget_cap == UINT64_MAX) std::snprintf(cap_s, sizeof(cap_s), "unbounded");
      else std::snprintf(cap_s, sizeof(cap_s), "%.1f MiB", vram_budget_cap / (1024.0 * 1024.0));
      std::fprintf(log_fp,
                   "[DFLASH2] loaded L=%u D=%u block=%u top_k=%u rank=%u mask=%d target_layers=[%s] "
                   "kv_type=%s kv_cap=%d gpu_vram=%.1f MiB gpu_gtt=%.1f MiB vram_cap=%s cpu_sel=%.1f MiB softcap_post=%d\n",
                   cfg.n_layer, cfg.n_embd, cfg.block_size, cfg.selector_top_k, cfg.selector_rank,
                   cfg.mask_token_id, tl_s.c_str(), dt::kv_type_name(kv_type), kv_cap,
                   vram_bytes / (1024.0 * 1024.0), gtt_bytes / (1024.0 * 1024.0), cap_s,
                   (sel_prev_bf16.size() + sel_next_bf16.size()) * 2.0 / (1024.0 * 1024.0),
                   cfg.softcap_post ? 1 : 0);
    }
    return true;
  }

  // Runtime GPU graph & scratch buffers (built lazily via build_graphs)
  bool graphs_ready = false;
  bool df_ops_profiled = false;
  int max_seq_cap = 4096;
  int inj_pf_max_m = 0;
  std::unordered_map<std::string, hrx_hal_kernel_t*> kernels;
  std::unordered_map<hrx_hal_kernel_t*, std::string> kernel_sym;

  hrx_hal_buffer_t* b_cos_sin = nullptr;
  hrx_hal_buffer_t* b_params_norm = nullptr;
  hrx_hal_buffer_t* b_inj_flags5 = nullptr;
  hrx_hal_buffer_t* b_blk_flags4 = nullptr;
  std::vector<hrx_hal_buffer_t*> b_attn_params4;

  // Context injection buffers (separate cmdbuf for prefill-chunk vs verify-block B=16)
  hrx_hal_buffer_t* inj_pf_h = nullptr;
  hrx_hal_buffer_t* inj_pf_h_f16 = nullptr;
  hrx_hal_buffer_t* inj_pf_k = nullptr;
  hrx_hal_buffer_t* inj_pf_v = nullptr;
  hrx_hal_buffer_t* inj_pf_meta = nullptr;
  hrx_hal_buffer_t* inj_ver_h = nullptr;
  hrx_hal_buffer_t* inj_ver_h_f16 = nullptr;
  hrx_hal_buffer_t* inj_ver_k = nullptr;
  hrx_hal_buffer_t* inj_ver_v = nullptr;
  hrx_hal_buffer_t* inj_ver_meta = nullptr;

  hrx_hal_cmdbuf_t* inj_pf_cmd = nullptr;
  std::vector<dt::DenseTransformerEngine::DispatchItem> inj_pf_items;
  std::vector<hrx_hal_dispatch_desc_t> inj_pf_descs;

  hrx_hal_cmdbuf_t* inj_ver_cmd = nullptr;
  std::vector<dt::DenseTransformerEngine::DispatchItem> inj_ver_items;
  std::vector<hrx_hal_dispatch_desc_t> inj_ver_descs;

  // Draft block buffers (B = cfg.block_size)
  // dr_x_init holds immutable mask_token_id rows [1..B-1] uploaded once; only row 0 (anchor) is updated per round.
  hrx_hal_buffer_t* dr_x_init = nullptr;
  hrx_hal_buffer_t* dr_x = nullptr;
  hrx_hal_buffer_t* dr_xn = nullptr;
  hrx_hal_buffer_t* dr_q8_embd = nullptr;
  hrx_hal_buffer_t* dr_q8_qdim = nullptr;
  hrx_hal_buffer_t* dr_q8_ff = nullptr;
  hrx_hal_buffer_t* dr_x_f16 = nullptr;
  hrx_hal_buffer_t* dr_dyn = nullptr;
  hrx_hal_buffer_t* dr_conv_f16 = nullptr;
  hrx_hal_buffer_t* dr_conv_f32 = nullptr;
  hrx_hal_buffer_t* dr_q = nullptr;
  hrx_hal_buffer_t* dr_k = nullptr;
  hrx_hal_buffer_t* dr_v = nullptr;
  hrx_hal_buffer_t* dr_qdim_f16 = nullptr;
  hrx_hal_buffer_t* dr_proj_out = nullptr;
  hrx_hal_buffer_t* dr_ff_gate = nullptr;
  hrx_hal_buffer_t* dr_ff_up = nullptr;
  hrx_hal_buffer_t* dr_ff_f16 = nullptr;
  hrx_hal_buffer_t* dr_logits = nullptr;
  hrx_hal_buffer_t* dr_gate = nullptr;
  hrx_hal_buffer_t* dr_cand_ids = nullptr;
  hrx_hal_buffer_t* dr_unary_vals = nullptr;
  hrx_hal_buffer_t* dr_meta = nullptr;
  hrx_hal_buffer_t* dr_conv_meta_s0 = nullptr;
  hrx_hal_buffer_t* dr_conv_meta_s1 = nullptr;

  hrx_hal_cmdbuf_t* draft_cmd = nullptr;
  std::vector<dt::DenseTransformerEngine::DispatchItem> draft_items;
  std::vector<hrx_hal_dispatch_desc_t> draft_descs;
  hrx_hal_cmdbuf_t* draft_cmd_t1 = nullptr;
  std::vector<dt::DenseTransformerEngine::DispatchItem> draft_items_t1;
  std::vector<hrx_hal_dispatch_desc_t> draft_descs_t1;

  // Fused inject_context_ver + draft_block single-submit graph (Round 10b Phase 1A)
  hrx_hal_cmdbuf_t* inj_and_draft_cmd = nullptr;
  std::vector<dt::DenseTransformerEngine::DispatchItem> inj_and_draft_items;
  std::vector<hrx_hal_dispatch_desc_t> inj_and_draft_descs;
  hrx_hal_cmdbuf_t* inj_and_draft_cmd_t1 = nullptr;
  std::vector<dt::DenseTransformerEngine::DispatchItem> inj_and_draft_items_t1;
  std::vector<hrx_hal_dispatch_desc_t> inj_and_draft_descs_t1;
  bool fuse_inj_draft_enabled = true;
  bool io_multi_enabled = true;
  bool has_pending_inj_ver = false;
  int pending_inj_ver_m = 0;
  int32_t pending_inj_ver_pos = 0;
  bool h_dr_emb_mask_ready = false;
  bool tree_env_ready = false;
  float cached_tree_temp = 1.5f;
  int cached_tree_max_branch = 4;

  ~DFlashDrafter() {
    if (inj_pf_cmd) hrx_hal_cmdbuf_destroy(inj_pf_cmd);
    if (inj_ver_cmd) hrx_hal_cmdbuf_destroy(inj_ver_cmd);
    if (draft_cmd) hrx_hal_cmdbuf_destroy(draft_cmd);
    if (draft_cmd_t1) hrx_hal_cmdbuf_destroy(draft_cmd_t1);
    if (inj_and_draft_cmd) hrx_hal_cmdbuf_destroy(inj_and_draft_cmd);
    if (inj_and_draft_cmd_t1) hrx_hal_cmdbuf_destroy(inj_and_draft_cmd_t1);
    for (auto& kv : kernels) hrx_hal_kernel_destroy(kv.second);
    for (auto* b : owned_bufs) hrx_hal_buffer_destroy(b);
  }

  hrx_hal_buffer_t* upload_new_vram(const void* data, size_t bytes) {
    bool g = false;
    hrx_hal_buffer_t* b = alloc_pref_vram(bytes, g);
    char err[512] = {};
    if (hrx_hal_buffer_upload(rt, b, data, bytes, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DFLASH] upload_new_vram: %s\n", err);
      std::exit(1);
    }
    return b;
  }

  hrx_hal_kernel_t* get_kernel(const std::string& loom_name, const std::string& cfg_txt, const std::string& sym) {
    std::string key = loom_name + "|" + sym + "|" + cfg_txt;
    auto it = kernels.find(key);
    if (it != kernels.end()) return it->second;
    std::string path = kernel_dir + "/" + loom_name;
    hrx_hal_kernel_t* k = nullptr;
    double pms = 0, cms = 0, lms = 0;
    size_t hbytes = 0;
    char err[1024] = {};
    if (hrx_hal_kernel_jit(rt, path.c_str(), cfg_txt.c_str(), sym.c_str(), &k, &pms, &cms, &lms, &hbytes, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DFLASH] JIT %s @%s cfg=[%s]: %s\n", loom_name.c_str(), sym.c_str(), cfg_txt.c_str(), err);
      std::exit(1);
    }
    kernels[key] = k;
    kernel_sym[k] = sym;
    return k;
  }

  static void push_item(std::vector<dt::DenseTransformerEngine::DispatchItem>& list,
                        hrx_hal_kernel_t* k,
                        std::initializer_list<hrx_hal_buffer_t*> bs) {
    dt::DenseTransformerEngine::DispatchItem it;
    it.kernel = k;
    it.bufs.assign(bs.begin(), bs.end());
    list.push_back(std::move(it));
  }

  std::string df_cfg(int max_m_val, uint32_t vocab_override = 0) const {
    uint32_t v = (vocab_override > 0) ? vocab_override : cfg.vocab_size;
    std::ostringstream os;
    os << "config.def @df.dim = " << cfg.n_embd << " : index\n"
       << "config.def @df.n_taps = " << cfg.target_layers.size() << " : index\n"
       << "config.def @df.max_m = " << max_m_val << " : index\n"
       << "config.def @df.block_size = " << cfg.block_size << " : index\n"
       << "config.def @df.conv_kernel = " << cfg.conv_kernel_size << " : index\n"
       << "config.def @df.conv_group = " << cfg.conv_group_size << " : index\n"
       << "config.def @df.n_head = " << cfg.n_head << " : index\n"
       << "config.def @df.n_kv = " << cfg.n_head_kv << " : index\n"
       << "config.def @df.head_dim = " << cfg.head_dim << " : index\n"
       << "config.def @df.max_seq = " << max_seq_cap << " : index\n"
       << "config.def @df.vocab = " << v << " : index\n"
       << "config.def @df.topk = " << cfg.selector_top_k << " : index\n"
       << "config.def @df.wg = 256 : index\n";
    return os.str();
  }

  std::string pd_cfg(int max_m_val) const {
    std::ostringstream os;
    os << "config.def @pd.dim = " << cfg.n_embd << " : index\n"
       << "config.def @pd.ff_dim = " << cfg.n_ff << " : index\n"
       << "config.def @pd.n_head = " << cfg.n_head << " : index\n"
       << "config.def @pd.n_kv = " << cfg.n_head_kv << " : index\n"
       << "config.def @pd.head_dim = " << cfg.head_dim << " : index\n"
       << "config.def @pd.max_seq = " << max_seq_cap << " : index\n"
       << "config.def @pd.wg = 256 : index\n"
       << "config.def @pd.bias_len = " << cfg.n_embd << " : index\n"
       << "config.def @pd.m = " << max_m_val << " : index\n";
    return os.str();
  }

  void emit_wmma(std::vector<dt::DenseTransformerEngine::DispatchItem>& list,
                 const dt::DenseTensorDesc& ti,
                 hrx_hal_buffer_t* wb,
                 hrx_hal_buffer_t* x_f16,
                 hrx_hal_buffer_t* y_f32,
                 hrx_hal_buffer_t* meta_buf,
                 int m_cap,
                 dt::DenseTransformerEngine& target_eng) {
    uint64_t cols = ti.dims[0];
    uint64_t rows = ti.dims[1];
    uint64_t bpr32 = std::max<uint64_t>(1, cols / 32);
    uint64_t bpr256 = std::max<uint64_t>(1, cols / 256);
    uint64_t m_tiles128 = ((uint64_t)m_cap + 127) / 128;
    uint64_t n_tiles128 = (rows + 127) / 128;
    const char* suf16 = (m_cap <= 32) ? dt::DenseTransformerEngine::resolve_wmma_16xn_suffix(ti.type, cols, rows, m_cap) : nullptr;
    bool use_128 = (!suf16 && m_cap >= 128 && rows >= 128 && (m_tiles128 * n_tiles128) >= 128);
    const char* suf = suf16 ? suf16 : (use_128 ? "_128x128" : "_64x64");
    // prefill_wmma_dense_gfx12.loom validates all kernels in the module without --root;
    // its 16x16* entries require @wd.max_m >= 16 even when this dispatch picks _16x32 for m_cap < 16.
    const int wmma_max_m = std::max(16, m_cap);
    std::ostringstream c;
    c << "config.def @wd.rows = " << rows << " : index\n"
      << "config.def @wd.cols = " << cols << " : index\n"
      << "config.def @wd.bpr32 = " << bpr32 << " : index\n"
      << "config.def @wd.bpr256 = " << bpr256 << " : index\n"
      << "config.def @wd.max_m = " << wmma_max_m << " : index\n"
      << "config.def @wd.wg = 256 : index\n";
    if (ti.type == 1) {
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), std::string("wmma_gemm_f16") + suf), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 30) {
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), std::string("wmma_gemm_bf16") + suf), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 8) {
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), std::string("wmma_gemm_q8_0") + suf), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 12) {
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), std::string("wmma_gemm_q4_k") + suf), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 13) {
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), std::string("wmma_gemm_q5_k") + suf), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 14) {
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), std::string("wmma_gemm_q6_k") + suf), {wb, x_f16, y_f32, meta_buf});
    } else if (ti.type == 18) {
      if (!target_eng.b_iq3xxs_grid) target_eng.b_iq3xxs_grid = target_eng.upload_new_vram(kIq3xxsGridU32, sizeof(kIq3xxsGridU32));
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), std::string("wmma_gemm_iq3_xxs") + suf), {wb, target_eng.b_iq3xxs_grid, x_f16, y_f32, meta_buf});
    } else if (ti.type == 21) {
      if (!target_eng.b_iq3s_grid) target_eng.b_iq3s_grid = target_eng.upload_new_vram(kIq3sGridU32, sizeof(kIq3sGridU32));
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), std::string("wmma_gemm_iq3_s") + suf), {wb, target_eng.b_iq3s_grid, x_f16, y_f32, meta_buf});
    } else if (ti.type == 22) {
      if (!target_eng.b_iq2s_grid) target_eng.b_iq2s_grid = target_eng.upload_new_vram(kIq2sGridU32, sizeof(kIq2sGridU32));
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), std::string("wmma_gemm_iq2_s") + suf), {wb, target_eng.b_iq2s_grid, x_f16, y_f32, meta_buf});
    } else if (ti.type == 23) {
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), std::string("wmma_gemm_iq4_xs") + suf), {wb, target_eng.b_iq4xs_pair, x_f16, y_f32, meta_buf});
    } else {
      std::fprintf(stderr, "FATAL [DFLASH] unsupported WMMA tensor type %u for %s\n", ti.type, ti.name.c_str());
      std::exit(1);
    }
  }

  bool emit_df_gu_fused(std::vector<dt::DenseTransformerEngine::DispatchItem>& list,
                        const dt::DenseTensorDesc& tg,
                        const dt::DenseTensorDesc& tu,
                        hrx_hal_buffer_t* wg,
                        hrx_hal_buffer_t* wu,
                        hrx_hal_buffer_t* x_f16,
                        hrx_hal_buffer_t* ff_f16,
                        hrx_hal_buffer_t* meta_buf,
                        int m_cap,
                        bool enable,
                        dt::DenseTransformerEngine& target_eng) {
    if (!enable || hrx_hal_runtime_is_gfx12(rt) == 0) return false;
    const char* sym = dt::DenseTransformerEngine::select_vf_gu_sym(
        tg.type, tu.type, false, false, tg.dims[0], tu.dims[0], tg.dims[1], tu.dims[1], m_cap, true);
    if (!sym) return false;
    uint64_t cols = tg.dims[0];
    uint64_t rows = tg.dims[1];
    std::ostringstream c;
    c << "config.def @wd.rows = " << rows << " : index\n"
      << "config.def @wd.cols = " << cols << " : index\n"
      << "config.def @wd.bpr32 = " << std::max<uint64_t>(1, cols / 32) << " : index\n"
      << "config.def @wd.bpr256 = " << std::max<uint64_t>(1, cols / 256) << " : index\n"
      << "config.def @wd.max_m = " << m_cap << " : index\n"
      << "config.def @wd.wg = 256 : index\n"
      << "config.def @wd.act = 0 : index\n";
    if (tg.type == 21) {
      if (!target_eng.b_iq3s_grid) target_eng.b_iq3s_grid = target_eng.upload_new_vram(kIq3sGridU32, sizeof(kIq3sGridU32));
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), sym),
                {wg, wu, target_eng.b_iq3s_grid, x_f16, ff_f16, meta_buf});
    } else {
      push_item(list, get_kernel("prefill_wmma_dense_gfx12.loom", c.str(), sym),
                {wg, wu, x_f16, ff_f16, meta_buf});
    }
    return true;
  }

  hrx_hal_cmdbuf_t* compile_minbar(std::vector<dt::DenseTransformerEngine::DispatchItem>& items,
                                   std::vector<hrx_hal_dispatch_desc_t>& descs,
                                   const char* label,
                                   hrx_hal_buffer_t* src_feats_mut,
                                   FILE* log_fp,
                                   const dt::DenseTransformerEngine* target_eng = nullptr) {
    descs.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      descs[i] = {items[i].kernel, items[i].bufs.data(), items[i].bufs.size(), 0, 0, 0, 0};
    }
    std::unordered_set<hrx_hal_buffer_t*> mut;
    auto add_m = [&](hrx_hal_buffer_t* b) { if (b) mut.insert(b); };
    add_m(src_feats_mut);
    add_m(inj_pf_h); add_m(inj_pf_h_f16); add_m(inj_pf_k); add_m(inj_pf_v);
    add_m(inj_ver_h); add_m(inj_ver_h_f16); add_m(inj_ver_k); add_m(inj_ver_v);
    add_m(dr_x); add_m(dr_xn); add_m(dr_q8_embd); add_m(dr_q8_qdim); add_m(dr_q8_ff); add_m(dr_x_f16);
    add_m(dr_dyn); add_m(dr_conv_f16); add_m(dr_conv_f32);
    add_m(dr_q); add_m(dr_k); add_m(dr_v); add_m(dr_qdim_f16); add_m(dr_proj_out);
    add_m(dr_ff_gate); add_m(dr_ff_up); add_m(dr_ff_f16);
    add_m(dr_logits); add_m(dr_gate); add_m(dr_cand_ids); add_m(dr_unary_vals);
    for (const auto& lw : layers) { add_m(lw.kcache); add_m(lw.vcache); }
    auto is_m = [&](hrx_hal_buffer_t* b) { return mut.find(b) != mut.end(); };
    auto get_ws = [&](const dt::DenseTransformerEngine::DispatchItem& it) -> std::vector<hrx_hal_buffer_t*> {
      std::string sym;
      auto sit = kernel_sym.find(it.kernel);
      if (sit != kernel_sym.end()) {
        sym = sit->second;
      } else if (target_eng) {
        auto tsit = target_eng->kernel_sym.find(it.kernel);
        if (tsit != target_eng->kernel_sym.end()) sym = tsit->second;
      }
      if (sym == "pd_rmsnorm_f16_batch") return {it.bufs[2]};
      if (sym == "pd_rmsnorm_q8_1_batch") return {it.bufs[2], it.bufs[3]};
      if (sym == "df_rmsnorm_q8_1_f16") return {it.bufs[2], it.bufs[3]};
      if (sym == "df_rmsnorm_f32_f16_batch") return {it.bufs[2], it.bufs[3]};
      if (sym == "pd_swiglu_f16_batch") return {it.bufs[2]};
      if (sym == "pd_swiglu_q8_1_batch") return {it.bufs[0], it.bufs[2]};
      if (sym == "pf_quantize_f32_to_q8_1_batch") return {it.bufs[1]};
      if (sym == "pd_residual_add_batch") return {it.bufs[0]};
      if (sym == "pd_residual_add_out_batch") return {it.bufs[2]};
      if (sym == "df_grouped_dyn_conv_f32" || sym == "df_grouped_dyn_conv_f16" || sym == "df_grouped_dyn_conv_q8_1") return {it.bufs[3]};
      if (sym == "df_inject_kv_f32" || sym == "df_inject_kv_f16" || sym == "df_inject_kv_q8_0") return {it.bufs[4], it.bufs[5]};
      if (sym == "df_qknorm_rope_blk") return {it.bufs[0], it.bufs[1]};
      if (sym.rfind("df_noncausal_gqa_f16_", 0) == 0 || sym.rfind("df_noncausal_gqa_q8_1_", 0) == 0) return {it.bufs[5]};
      if (sym == "df_topk16_rows") return {it.bufs[1], it.bufs[2]};
      if ((sym.rfind("wmma_gemm_", 0) == 0 || sym.rfind("wmma_i8_gemm_", 0) == 0 || sym.rfind("pf_gemm16_", 0) == 0 || sym.rfind("pf_gemm_", 0) == 0) && it.bufs.size() >= 2) return {it.bufs[it.bufs.size() - 2]};
      std::vector<hrx_hal_buffer_t*> fb;
      for (auto* b : it.bufs) if (is_m(b)) fb.push_back(b);
      return fb;
    };
    std::vector<hrx_hal_buffer_t*> dirty, read_since_bar;
    size_t n_bar = 0;
    for (size_t i = 0; i < items.size(); ++i) {
      bool hz = false;
      auto ws = get_ws(items[i]);
      for (auto* b : items[i].bufs) {
        if (!is_m(b)) continue;
        if (std::find(dirty.begin(), dirty.end(), b) != dirty.end()) { hz = true; break; }
      }
      if (!hz) {
        for (auto* w : ws) {
          if (!is_m(w)) continue;
          if (std::find(read_since_bar.begin(), read_since_bar.end(), w) != read_since_bar.end()) { hz = true; break; }
        }
      }
      if (hz && i > 0) { descs[i - 1].barrier_after = 1; n_bar++; dirty.clear(); read_since_bar.clear(); }
      for (auto* b : items[i].bufs) { if (is_m(b)) read_since_bar.push_back(b); }
      for (auto* w : ws) { if (is_m(w)) dirty.push_back(w); }
    }
    int bmode = 2;
    if (const char* eb = std::getenv("STRATA_HRX_BARRIER_MODE")) bmode = std::atoi(eb);
    double rec_us = 0.0;
    char err[512] = {};
    hrx_hal_cmdbuf_t* cb = nullptr;
    if (hrx_hal_cmdbuf_create(rt, descs.data(), descs.size(), bmode, &cb, &rec_us, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DFLASH] cmdbuf %s: %s\n", label, err);
      std::exit(1);
    }
    if (log_fp) {
      std::fprintf(log_fp, "[DFLASH GRAPH %s] %zu dispatches (%zu barriers, bmode=%d) | Record: %.2f ms\n",
                   label, descs.size(), n_bar, bmode, rec_us / 1000.0);
    }
    return cb;
  }

  void build_inject_graph(std::vector<dt::DenseTransformerEngine::DispatchItem>& list,
                          hrx_hal_buffer_t* src_feats_f16,
                          hrx_hal_buffer_t* h_buf,
                          hrx_hal_buffer_t* h_f16_buf,
                          hrx_hal_buffer_t* k_buf,
                          hrx_hal_buffer_t* v_buf,
                          hrx_hal_buffer_t* meta_buf,
                          int max_m,
                          dt::DenseTransformerEngine& target_eng) {
    list.clear();
    emit_wmma(list, gguf.tensors.at("fc.weight"), b_fc, src_feats_f16, h_buf, meta_buf, max_m, target_eng);
    push_item(list, get_kernel("prefill_dense_ops.loom", pd_cfg(max_m), "pd_rmsnorm_f16_batch"),
              {h_buf, b_enc_output_norm, h_f16_buf, b_params_norm, meta_buf});
    const char* inj_sym = (kv_type == dt::KV_F16) ? "df_inject_kv_f16"
                        : (kv_type == dt::KV_Q8_0) ? "df_inject_kv_q8_0"
                        : "df_inject_kv_f32";
    auto* k_inj = get_kernel("dflash_ops.loom", df_cfg(max_m), inj_sym);
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      auto& lw = layers[l];
      emit_wmma(list, gguf.tensors.at(pfx + "attn_k.weight"), lw.wk, h_f16_buf, k_buf, meta_buf, max_m, target_eng);
      emit_wmma(list, gguf.tensors.at(pfx + "attn_v.weight"), lw.wv, h_f16_buf, v_buf, meta_buf, max_m, target_eng);
      push_item(list, k_inj, {k_buf, v_buf, lw.k_norm, b_cos_sin, lw.kcache, lw.vcache, b_inj_flags5, meta_buf});
    }
  }

  void ensure_graphs(dt::DenseTransformerEngine& target_eng, FILE* log_fp) {
    if (graphs_ready) return;
    max_seq_cap = target_eng.cfg.max_seq;
    // Build NeoX RoPE table with DFlash's freq_base (500000.0)
    uint32_t hd2 = cfg.head_dim / 2;
    const int rope_rows = max_seq_cap + (int)cfg.block_size;
    std::vector<float> cs((size_t)rope_rows * hd2 * 2);
    for (int pos = 0; pos < rope_rows; ++pos) {
      for (uint32_t i = 0; i < hd2; ++i) {
        double freq = std::pow((double)cfg.rope_freq_base, -2.0 * (double)i / (double)cfg.head_dim);
        double ang = (double)pos * freq;
        cs[((size_t)pos * hd2 + i) * 2 + 0] = (float)std::cos(ang);
        cs[((size_t)pos * hd2 + i) * 2 + 1] = (float)std::sin(ang);
      }
    }
    b_cos_sin = upload_new_vram(cs.data(), cs.size() * sizeof(float));

    float pn[4] = {cfg.rms_eps, cfg.rms_eps, 0.0f, 0.0f};
    b_params_norm = upload_new_vram(pn, sizeof(pn));

    // DFlash2 uses NeoX RoPE (mode=1)
    int32_t fl5[5] = {1, 1, (int32_t)dt::f32_to_bits(cfg.rms_eps), (int32_t)hd2, kv_cap};
    b_inj_flags5 = upload_new_vram(fl5, sizeof(fl5));
    int32_t fl4[4] = {1, 1, (int32_t)dt::f32_to_bits(cfg.rms_eps), (int32_t)hd2};
    b_blk_flags4 = upload_new_vram(fl4, sizeof(fl4));

    b_attn_params4.resize(cfg.n_layer, nullptr);
    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      float pa4[4] = {};
      pa4[0] = cfg.attn_scale();
      pa4[1] = 0.0f; // no attn softcap in DFlash2
      uint32_t sw_bits = (uint32_t)(cfg.layer_is_swa((int)l) ? cfg.swa_window : 0);
      uint32_t kc_bits = (uint32_t)kv_cap;
      std::memcpy(&pa4[2], &sw_bits, 4);
      std::memcpy(&pa4[3], &kc_bits, 4);
      b_attn_params4[l] = upload_new_vram(pa4, sizeof(pa4));
    }

    int B = (int)cfg.block_size;
    bool g = false;
    // Context injection buffers for prefill chunk
    target_eng.ensure_prefill_init(log_fp);
    target_eng.ensure_verify_init(log_fp);
    inj_pf_max_m = target_eng.df_pf_feats_cap_m;
    inj_pf_h = alloc_pref_vram((size_t)inj_pf_max_m * (size_t)cfg.n_embd * 4ULL, g);
    inj_pf_h_f16 = alloc_pref_vram((size_t)inj_pf_max_m * (size_t)cfg.n_embd * 2ULL, g);
    inj_pf_k = alloc_pref_vram((size_t)inj_pf_max_m * (size_t)cfg.kv_dim * 4ULL, g);
    inj_pf_v = alloc_pref_vram((size_t)inj_pf_max_m * (size_t)cfg.kv_dim * 4ULL, g);
    inj_pf_meta = alloc_pref_vram(4 * 4, g);
    build_inject_graph(inj_pf_items, target_eng.df_pf_feats_f16, inj_pf_h, inj_pf_h_f16,
                       inj_pf_k, inj_pf_v, inj_pf_meta, inj_pf_max_m, target_eng);
    inj_pf_cmd = compile_minbar(inj_pf_items, inj_pf_descs, "DF-INJECT-PF", nullptr, log_fp);

    // Context injection buffers for verify block (B=16, Wave32 16x64 WMMA)
    inj_ver_h = alloc_pref_vram((size_t)B * (size_t)cfg.n_embd * 4ULL, g);
    inj_ver_h_f16 = alloc_pref_vram((size_t)B * (size_t)cfg.n_embd * 2ULL, g);
    inj_ver_k = alloc_pref_vram((size_t)B * (size_t)cfg.kv_dim * 4ULL, g);
    inj_ver_v = alloc_pref_vram((size_t)B * (size_t)cfg.kv_dim * 4ULL, g);
    inj_ver_meta = alloc_pref_vram(4 * 4, g);
    build_inject_graph(inj_ver_items, target_eng.df_ver_feats_f16, inj_ver_h, inj_ver_h_f16,
                       inj_ver_k, inj_ver_v, inj_ver_meta, B, target_eng);
    inj_ver_cmd = compile_minbar(inj_ver_items, inj_ver_descs, "DF-INJECT-VER", nullptr, log_fp);

    // Draft block buffers (B=16)
    const size_t total_emb_init = (size_t)B * (size_t)cfg.n_embd;
    if (cached_mask_emb.size() != (size_t)cfg.n_embd && cfg.mask_token_id >= 0) {
      target_eng.read_embed_row_raw(cfg.mask_token_id, cached_mask_emb, false);
    }
    h_dr_emb_buf.assign(total_emb_init, 0.0f);
    if (cached_mask_emb.size() == (size_t)cfg.n_embd) {
      for (int t = 0; t < B; ++t) {
        std::memcpy(h_dr_emb_buf.data() + (size_t)t * (size_t)cfg.n_embd,
                    cached_mask_emb.data(), (size_t)cfg.n_embd * sizeof(float));
      }
    }
    dr_x_init = upload_new_vram(h_dr_emb_buf.data(), total_emb_init * sizeof(float));
    h_dr_emb_mask_ready = true;
    dr_x = alloc_pref_vram((size_t)B * (size_t)cfg.n_embd * 4ULL, g);
    dr_xn = alloc_pref_vram((size_t)B * (size_t)cfg.n_embd * 4ULL, g);
    dr_q8_embd = alloc_pref_vram((size_t)B * ((size_t)cfg.n_embd / 32ULL) * 36ULL, g);
    dr_q8_qdim = alloc_pref_vram((size_t)B * ((size_t)cfg.q_dim / 32ULL) * 36ULL, g);
    dr_q8_ff = alloc_pref_vram((size_t)B * ((size_t)cfg.n_ff / 32ULL) * 36ULL, g);
    dr_x_f16 = alloc_pref_vram((size_t)B * (size_t)cfg.n_embd * 2ULL, g);
    dr_dyn = alloc_pref_vram((size_t)B * (size_t)cfg.conv_proj_dim() * 4ULL, g);
    dr_conv_f16 = alloc_pref_vram((size_t)B * (size_t)cfg.n_embd * 2ULL, g);
    dr_conv_f32 = alloc_pref_vram((size_t)B * (size_t)cfg.n_embd * 4ULL, g);
    dr_q = alloc_pref_vram((size_t)B * (size_t)cfg.q_dim * 4ULL, g);
    dr_k = alloc_pref_vram((size_t)B * (size_t)cfg.kv_dim * 4ULL, g);
    dr_v = alloc_pref_vram((size_t)B * (size_t)cfg.kv_dim * 4ULL, g);
    dr_qdim_f16 = alloc_pref_vram((size_t)B * (size_t)cfg.q_dim * 2ULL, g);
    dr_proj_out = alloc_pref_vram((size_t)B * (size_t)cfg.n_embd * 4ULL, g);
    dr_ff_gate = alloc_pref_vram((size_t)B * (size_t)cfg.n_ff * 4ULL, g);
    dr_ff_up = alloc_pref_vram((size_t)B * (size_t)cfg.n_ff * 4ULL, g);
    dr_ff_f16 = alloc_pref_vram((size_t)B * (size_t)cfg.n_ff * 2ULL, g);
    dr_logits = alloc_pref_vram((size_t)B * (size_t)cfg.vocab_size * 4ULL, g);
    dr_gate = alloc_pref_vram((size_t)B * (size_t)cfg.selector_rank * 4ULL, g);
    dr_cand_ids = alloc_pref_vram((size_t)B * (size_t)cfg.selector_top_k * 4ULL, g);
    dr_unary_vals = alloc_pref_vram((size_t)B * (size_t)cfg.selector_top_k * 4ULL, g);
    dr_meta = alloc_pref_vram(4 * 4, g);
    int32_t cm0[4] = {B, 0, 0, 0};
    int32_t cm1[4] = {B, 1, 0, 0};
    dr_conv_meta_s0 = upload_new_vram(cm0, sizeof(cm0));
    dr_conv_meta_s1 = upload_new_vram(cm1, sizeof(cm1));

    draft_items.clear();
    std::string pbc = pd_cfg(B);
    std::string dbc = df_cfg(B);
    auto* k_norm_q8 = get_kernel("prefill_dense_ops.loom", pbc, "pd_rmsnorm_q8_1_batch");
    auto* k_norm_f16 = get_kernel("prefill_dense_ops.loom", pbc, "pd_rmsnorm_f16_batch");
    auto* k_swiglu_f16 = get_kernel("prefill_dense_ops.loom", pbc, "pd_swiglu_f16_batch");
    auto* k_swiglu_q8 = get_kernel("prefill_dense_ops.loom", pbc, "pd_swiglu_q8_1_batch");
    auto* k_res_add = get_kernel("prefill_dense_ops.loom", pbc, "pd_residual_add_batch");
    auto* k_res_add_out = get_kernel("prefill_dense_ops.loom", pbc, "pd_residual_add_out_batch");
    auto* k_conv_f16 = get_kernel("dflash_ops.loom", dbc, "df_grouped_dyn_conv_f16");
    auto* k_conv_f32 = get_kernel("dflash_ops.loom", dbc, "df_grouped_dyn_conv_f32");
    auto* k_conv_q8 = get_kernel("dflash_ops.loom", dbc, "df_grouped_dyn_conv_q8_1");
    auto* k_norm_q8_f16 = get_kernel("dflash_ops.loom", dbc, "df_rmsnorm_q8_1_f16");
    auto* k_qknorm_blk = get_kernel("dflash_ops.loom", dbc, "df_qknorm_rope_blk");
    bool draft_use_dp4a = false;
    if (const char* edd = std::getenv("STRATA_HRX_DRAFT_DP4A")) {
      if (std::string(edd) == "1") draft_use_dp4a = (B <= 16);
    }
    bool draft_use_i8 = (!draft_use_dp4a && dt::DenseTransformerEngine::use_wmma_i8() && B <= 16 && (B % 16) == 0);
    bool draft_use_q8_pipe = (draft_use_dp4a || draft_use_i8);
    bool use_df_norm_fused = !draft_use_q8_pipe;
    if (const char* enf = std::getenv("STRATA_HRX_DF_NORM_FUSED")) {
      if (std::string(enf) == "0") use_df_norm_fused = false;
    }
    bool use_df_gu_fused = !draft_use_q8_pipe;
    if (const char* egf = std::getenv("STRATA_HRX_DF_GU_FUSED")) {
      if (std::string(egf) == "0") use_df_gu_fused = false;
    }
    hrx_hal_kernel_t* k_norm_f32_f16 = use_df_norm_fused
        ? get_kernel("dflash_fast_ops.loom", pbc, "df_rmsnorm_f32_f16_batch")
        : nullptr;
    int df_gu_fused_layers = 0;
    const char* gqa_sym = (kv_type == dt::KV_F16) ? (draft_use_q8_pipe ? "df_noncausal_gqa_q8_1_f16kv" : "df_noncausal_gqa_f16_f16kv")
                        : (kv_type == dt::KV_Q8_0) ? (draft_use_q8_pipe ? "df_noncausal_gqa_q8_1_q8kv" : "df_noncausal_gqa_f16_q8kv")
                        : (draft_use_q8_pipe ? "df_noncausal_gqa_q8_1_f32kv" : "df_noncausal_gqa_f16_f32kv");
    auto* k_gqa_nc = get_kernel("dflash_ops.loom", dbc, gqa_sym);

    auto emit_df_q8_gemm_to = [&](std::vector<dt::DenseTransformerEngine::DispatchItem>& dst,
                                const dt::DenseTensorDesc& ti, hrx_hal_buffer_t* wb, hrx_hal_buffer_t* xq8,
                                hrx_hal_buffer_t* y, hrx_hal_buffer_t* xf32) {
      if (draft_use_i8 && dt::DenseTransformerEngine::is_wmma_i8_16x16_type(ti.type, ti.dims[0], ti.dims[1], B)) {
        target_eng.emit_pf_wmma_i8_gemm(dst, ti, wb, xq8, y, dr_meta, B);
      } else {
        target_eng.emit_pf_gemm_ex(dst, ti, wb, xq8, y, xf32, dr_meta, B, true);
      }
    };
    auto emit_df_q8_gemm = [&](const dt::DenseTensorDesc& ti, hrx_hal_buffer_t* wb, hrx_hal_buffer_t* xq8, hrx_hal_buffer_t* y, hrx_hal_buffer_t* xf32) {
      emit_df_q8_gemm_to(draft_items, ti, wb, xq8, y, xf32);
    };

    for (uint32_t l = 0; l < cfg.n_layer; ++l) {
      std::string pfx = "blk." + std::to_string(l) + ".";
      auto& lw = layers[l];
      // Attn sub-layer
      hrx_hal_buffer_t* attn_x_in = (l == 0) ? dr_x_init : dr_x;
      if (k_norm_f32_f16) {
        push_item(draft_items, k_norm_f32_f16, {attn_x_in, lw.attn_norm, dr_xn, dr_x_f16, b_params_norm, dr_meta});
      } else {
        push_item(draft_items, k_norm_q8, {attn_x_in, lw.attn_norm, dr_xn, dr_q8_embd, b_params_norm, dr_meta});
        push_item(draft_items, k_norm_f16, {attn_x_in, lw.attn_norm, dr_x_f16, b_params_norm, dr_meta});
      }
      emit_wmma(draft_items, gguf.tensors.at(pfx + "attn_conv_proj.weight"), lw.attn_conv_proj, dr_x_f16, dr_dyn, dr_meta, B, target_eng);
      if (draft_use_q8_pipe) {
        push_item(draft_items, k_conv_q8, {dr_xn, dr_dyn, lw.attn_conv_base, dr_q8_embd, dr_conv_meta_s0});
        emit_df_q8_gemm(gguf.tensors.at(pfx + "attn_q.weight"), lw.wq, dr_q8_embd, dr_q, dr_conv_f32);
        emit_df_q8_gemm(gguf.tensors.at(pfx + "attn_k.weight"), lw.wk, dr_q8_embd, dr_k, dr_conv_f32);
        emit_df_q8_gemm(gguf.tensors.at(pfx + "attn_v.weight"), lw.wv, dr_q8_embd, dr_v, dr_conv_f32);
        push_item(draft_items, k_qknorm_blk, {dr_q, dr_k, lw.q_norm, lw.k_norm, b_cos_sin, b_blk_flags4, dr_meta});
        push_item(draft_items, k_gqa_nc, {dr_q, lw.kcache, lw.vcache, dr_k, dr_v, dr_q8_qdim, b_attn_params4[l], dr_meta});
        emit_df_q8_gemm(gguf.tensors.at(pfx + "attn_output.weight"), lw.wo, dr_q8_qdim, dr_proj_out, dr_conv_f32);
      } else {
        push_item(draft_items, k_conv_f16, {dr_xn, dr_dyn, lw.attn_conv_base, dr_conv_f16, dr_conv_meta_s0});
        emit_wmma(draft_items, gguf.tensors.at(pfx + "attn_q.weight"), lw.wq, dr_conv_f16, dr_q, dr_meta, B, target_eng);
        emit_wmma(draft_items, gguf.tensors.at(pfx + "attn_k.weight"), lw.wk, dr_conv_f16, dr_k, dr_meta, B, target_eng);
        emit_wmma(draft_items, gguf.tensors.at(pfx + "attn_v.weight"), lw.wv, dr_conv_f16, dr_v, dr_meta, B, target_eng);
        push_item(draft_items, k_qknorm_blk, {dr_q, dr_k, lw.q_norm, lw.k_norm, b_cos_sin, b_blk_flags4, dr_meta});
        push_item(draft_items, k_gqa_nc, {dr_q, lw.kcache, lw.vcache, dr_k, dr_v, dr_qdim_f16, b_attn_params4[l], dr_meta});
        emit_wmma(draft_items, gguf.tensors.at(pfx + "attn_output.weight"), lw.wo, dr_qdim_f16, dr_proj_out, dr_meta, B, target_eng);
      }
      push_item(draft_items, k_conv_f32, {dr_proj_out, dr_dyn, lw.attn_conv_base, dr_conv_f32, dr_conv_meta_s1});
      if (l == 0) {
        push_item(draft_items, k_res_add_out, {dr_x_init, dr_conv_f32, dr_x, dr_meta});
      } else {
        push_item(draft_items, k_res_add, {dr_x, dr_conv_f32, dr_meta});
      }

      // FFN sub-layer
      if (k_norm_f32_f16) {
        push_item(draft_items, k_norm_f32_f16, {dr_x, lw.ffn_norm, dr_xn, dr_x_f16, b_params_norm, dr_meta});
      } else {
        push_item(draft_items, k_norm_q8, {dr_x, lw.ffn_norm, dr_xn, dr_q8_embd, b_params_norm, dr_meta});
        push_item(draft_items, k_norm_f16, {dr_x, lw.ffn_norm, dr_x_f16, b_params_norm, dr_meta});
      }
      emit_wmma(draft_items, gguf.tensors.at(pfx + "ffn_conv_proj.weight"), lw.ffn_conv_proj, dr_x_f16, dr_dyn, dr_meta, B, target_eng);
      if (draft_use_q8_pipe) {
        push_item(draft_items, k_conv_q8, {dr_xn, dr_dyn, lw.ffn_conv_base, dr_q8_embd, dr_conv_meta_s0});
        emit_df_q8_gemm(gguf.tensors.at(pfx + "ffn_gate.weight"), lw.wg, dr_q8_embd, dr_ff_gate, dr_conv_f32);
        emit_df_q8_gemm(gguf.tensors.at(pfx + "ffn_up.weight"), lw.wu, dr_q8_embd, dr_ff_up, dr_conv_f32);
        push_item(draft_items, k_swiglu_q8, {dr_ff_gate, dr_ff_up, dr_q8_ff, dr_meta});
        emit_df_q8_gemm(gguf.tensors.at(pfx + "ffn_down.weight"), lw.wd, dr_q8_ff, dr_proj_out, dr_ff_gate);
      } else {
        push_item(draft_items, k_conv_f16, {dr_xn, dr_dyn, lw.ffn_conv_base, dr_conv_f16, dr_conv_meta_s0});
        const auto& tg_df = gguf.tensors.at(pfx + "ffn_gate.weight");
        const auto& tu_df = gguf.tensors.at(pfx + "ffn_up.weight");
        if (emit_df_gu_fused(draft_items, tg_df, tu_df, lw.wg, lw.wu, dr_conv_f16, dr_ff_f16, dr_meta, B, use_df_gu_fused, target_eng)) {
          df_gu_fused_layers++;
        } else {
          emit_wmma(draft_items, tg_df, lw.wg, dr_conv_f16, dr_ff_gate, dr_meta, B, target_eng);
          emit_wmma(draft_items, tu_df, lw.wu, dr_conv_f16, dr_ff_up, dr_meta, B, target_eng);
          push_item(draft_items, k_swiglu_f16, {dr_ff_gate, dr_ff_up, dr_ff_f16, dr_meta});
        }
        emit_wmma(draft_items, gguf.tensors.at(pfx + "ffn_down.weight"), lw.wd, dr_ff_f16, dr_proj_out, dr_meta, B, target_eng);
      }
      push_item(draft_items, k_conv_f32, {dr_proj_out, dr_dyn, lw.ffn_conv_base, dr_conv_f32, dr_conv_meta_s1});
      push_item(draft_items, k_res_add, {dr_x, dr_conv_f32, dr_meta});
    }

    // Final norm + shared LM head + selector_hidden gate + deterministic Top-16
    // Optional draft-only head reduction (STRATA_HRX_DF_DRAFT_VOCAB, default 0 = full vocab).
    // Mode: "prefix" (0 extra VRAM, slice 0..dv-1), or "bilingual" / STRATA_HRX_DF_DRAFT_VOCAB_FILE (packed id_map).
    // Target model always verifies against full vocab, so greedy output remains 100% lossless.
    const auto& lm_ti_full = target_eng.tmeta.at(target_eng.lm_head_name);
    uint32_t lm_vocab = cfg.vocab_size;
    draft_vocab_map.clear();
    two_tier_dv.clear();
    use_two_tier_dv = false;
    active_dv_tier = 2;
    if (b_draft_lm_head) { hrx_hal_buffer_destroy(b_draft_lm_head); b_draft_lm_head = nullptr; }
    std::string dv_mode = "prefix";
    std::string dv_file;
    if (const char* em = std::getenv("STRATA_HRX_DF_DRAFT_VOCAB_MODE")) { if (em[0] != '\0') dv_mode = em; }
    if (const char* ef = std::getenv("STRATA_HRX_DF_DRAFT_VOCAB_FILE")) { if (ef[0] != '\0') dv_file = ef; }
    uint32_t req_dv = 0;
    if (const char* edv = std::getenv("STRATA_HRX_DF_DRAFT_VOCAB")) {
      int req = std::atoi(edv);
      if (req > 0) req_dv = std::min<uint32_t>((uint32_t)req, cfg.vocab_size);
    }
    uint32_t req_t1 = 0;
    if (const char* et1 = std::getenv("STRATA_HRX_DF_DV_TIER1")) {
      int r1 = std::atoi(et1);
      if (r1 > 0) req_t1 = (uint32_t)r1;
    }
    if (req_t1 > 0 && dv_file.empty() && target_vocab_ptr && !target_vocab_ptr->empty()) {
      strata::spec::TwoTierVocabIndex::Config tc;
      tc.tier1_size = req_t1;
      const char* et2 = std::getenv("STRATA_HRX_DF_DV_TIER2");
      tc.tier2_size = (et2 && *et2) ? (uint32_t)std::max(0, std::atoi(et2))
                                    : ((req_dv > 0) ? req_dv : strata::spec::TwoTierVocabIndex::kDefaultTier2Size);
      tc.mode = dv_mode;
      std::string derr;
      if (!two_tier_dv.build(*target_vocab_ptr, tc, derr)) {
        std::fprintf(stderr, "FATAL [DFLASH2] two_tier_dv: %s\n", derr.c_str());
        std::exit(1);
      }
      if (two_tier_dv.tier2_size() >= (uint32_t)cfg.selector_top_k && two_tier_dv.tier2_size() < cfg.vocab_size) {
        use_two_tier_dv = true;
        active_dv_tier = 1;
        if (const char* ea = std::getenv("STRATA_HRX_DF_DV_ACTIVE_TIER")) {
          if (std::atoi(ea) == 2) active_dv_tier = 2;
        }
        if (tc.mode != "prefix") {
          uint64_t rb = 0;
          if (dt::dt_row_bytes(lm_ti_full.type, lm_ti_full.dims[0], rb) && rb > 0) {
            uint64_t full_bytes = lm_ti_full.dims[1] * rb;
            std::vector<uint8_t> full_buf((size_t)full_bytes);
            char err_dv[512] = {};
            if (hrx_hal_buffer_download(rt, target_eng.b_lm_head, full_buf.data(), (size_t)full_bytes, err_dv, sizeof(err_dv)) != 0) {
              std::fprintf(stderr, "FATAL [DFLASH2] download b_lm_head: %s\n", err_dv);
              std::exit(1);
            }
            std::vector<uint8_t> packed;
            two_tier_dv.pack_lm_head(full_buf.data(), rb, lm_ti_full.dims[1], packed);
            b_draft_lm_head = alloc_pref_vram(packed.size(), g);
            if (hrx_hal_buffer_upload(rt, b_draft_lm_head, packed.data(), packed.size(), err_dv, sizeof(err_dv)) != 0) {
              std::fprintf(stderr, "FATAL [DFLASH2] upload b_draft_lm_head: %s\n", err_dv);
              std::exit(1);
            }
            draft_vocab_map = two_tier_dv.tier2_ids();
          }
        }
        lm_vocab = two_tier_dv.tier2_size();
      } else {
        two_tier_dv.clear();
      }
    } else if ((dv_mode != "prefix" || !dv_file.empty()) && target_vocab_ptr && !target_vocab_ptr->empty() &&
               (req_dv > 0 || !dv_file.empty())) {
      std::string derr;
      std::vector<int32_t> id_map;
      if (!strata::dv::build_draft_vocab_id_map(*target_vocab_ptr, req_dv, dv_mode, dv_file, id_map, derr)) {
        std::fprintf(stderr, "FATAL [DFLASH2] draft_vocab_map: %s\n", derr.c_str());
        std::exit(1);
      }
      if (!id_map.empty() && id_map.size() < cfg.vocab_size && id_map.size() >= (size_t)cfg.selector_top_k) {
        uint64_t rb = 0;
        if (dt::dt_row_bytes(lm_ti_full.type, lm_ti_full.dims[0], rb) && rb > 0) {
          uint64_t full_bytes = lm_ti_full.dims[1] * rb;
          std::vector<uint8_t> full_buf((size_t)full_bytes);
          char err_dv[512] = {};
          if (hrx_hal_buffer_download(rt, target_eng.b_lm_head, full_buf.data(), (size_t)full_bytes, err_dv, sizeof(err_dv)) != 0) {
            std::fprintf(stderr, "FATAL [DFLASH2] download b_lm_head: %s\n", err_dv);
            std::exit(1);
          }
          std::vector<uint8_t> packed;
          strata::dv::pack_rows_from_buf(full_buf.data(), rb, lm_ti_full.dims[1], id_map, packed);
          b_draft_lm_head = alloc_pref_vram(packed.size(), g);
          if (hrx_hal_buffer_upload(rt, b_draft_lm_head, packed.data(), packed.size(), err_dv, sizeof(err_dv)) != 0) {
            std::fprintf(stderr, "FATAL [DFLASH2] upload b_draft_lm_head: %s\n", err_dv);
            std::exit(1);
          }
          draft_vocab_map = std::move(id_map);
          lm_vocab = (uint32_t)draft_vocab_map.size();
        }
      }
    } else if (req_dv > 0 && req_dv < cfg.vocab_size && req_dv >= (uint32_t)cfg.selector_top_k) {
      lm_vocab = req_dv;
    }
    hrx_hal_buffer_t* lm_w_buf = b_draft_lm_head ? b_draft_lm_head : target_eng.b_lm_head;
    dt::DenseTensorDesc lm_ti = lm_ti_full;
    lm_ti.dims[1] = (uint64_t)lm_vocab;
    const bool use_q8_lm_head =
        (draft_use_dp4a && dt::DenseTransformerEngine::is_dp4a_gemm16_type(lm_ti.type)) ||
        (draft_use_i8 && dt::DenseTransformerEngine::is_wmma_i8_16x16_type(lm_ti.type, lm_ti.dims[0], lm_ti.dims[1], B));
    auto emit_lm_tail = [&](std::vector<dt::DenseTransformerEngine::DispatchItem>& dst_items, uint32_t vocab_rows) {
      dt::DenseTensorDesc ti = lm_ti_full;
      ti.dims[1] = (uint64_t)vocab_rows;
      if (use_q8_lm_head) {
        push_item(dst_items, k_norm_q8_f16, {dr_x, b_output_norm, dr_q8_embd, dr_x_f16, b_params_norm, dr_meta});
        emit_df_q8_gemm_to(dst_items, ti, lm_w_buf, dr_q8_embd, dr_logits, dr_xn);
      } else {
        push_item(dst_items, k_norm_f16, {dr_x, b_output_norm, dr_x_f16, b_params_norm, dr_meta});
        emit_wmma(dst_items, ti, lm_w_buf, dr_x_f16, dr_logits, dr_meta, B, target_eng);
      }
      emit_wmma(dst_items, gguf.tensors.at("selector_hidden.weight"), b_selector_hidden, dr_x_f16, dr_gate, dr_meta, B, target_eng);
      std::string topk_dbc = (vocab_rows < cfg.vocab_size) ? df_cfg(B, vocab_rows) : dbc;
      push_item(dst_items, get_kernel("dflash_ops.loom", topk_dbc, "df_topk16_rows"), {dr_logits, dr_cand_ids, dr_unary_vals, dr_meta});
    };
    const bool build_t1 = use_two_tier_dv && two_tier_dv.tier1_size() >= (uint32_t)cfg.selector_top_k &&
                          two_tier_dv.tier1_size() < lm_vocab;
    if (build_t1) {
      draft_items_t1 = draft_items;
      emit_lm_tail(draft_items_t1, two_tier_dv.tier1_size());
    }
    emit_lm_tail(draft_items, lm_vocab);
    if (log_fp) {
      std::fprintf(log_fp, "[DFLASH2] opt: norm_fused=%d gu_fused=%d(%d/%u) draft_vocab=%u/%u mode=%s%s\n",
                   k_norm_f32_f16 ? 1 : 0, use_df_gu_fused ? 1 : 0, df_gu_fused_layers, cfg.n_layer,
                   lm_vocab, cfg.vocab_size,
                   !draft_vocab_map.empty() ? (!dv_file.empty() ? "file" : dv_mode.c_str()) : "prefix",
                   build_t1 ? (" [2T t1=" + std::to_string(two_tier_dv.tier1_size()) + " act=" + std::to_string(active_dv_tier) + "]").c_str() : "");
    }
    draft_cmd = compile_minbar(draft_items, draft_descs,
                               draft_use_i8 ? "DF-DRAFT-B16-WMMA-I8" : (draft_use_dp4a ? "DF-DRAFT-B16-DP4A" : "DF-DRAFT-B16"),
                               nullptr, log_fp, &target_eng);
    if (build_t1) {
      draft_cmd_t1 = compile_minbar(draft_items_t1, draft_descs_t1,
                                    draft_use_i8 ? "DF-DRAFT-B16-T1-WMMA-I8" : (draft_use_dp4a ? "DF-DRAFT-B16-T1-DP4A" : "DF-DRAFT-B16-T1"),
                                    nullptr, log_fp, &target_eng);
    }

    io_multi_enabled = dt::DenseTransformerEngine::env_flag("STRATA_HRX_DF_IO_MULTI", true);
    fuse_inj_draft_enabled = true;
    if (const char* ef = std::getenv("STRATA_HRX_DF_FUSE_INJ_DRAFT")) {
      if (std::string(ef) == "0") fuse_inj_draft_enabled = false;
    }
    if (fuse_inj_draft_enabled && !inj_ver_items.empty() && !draft_items.empty()) {
      inj_and_draft_items.clear();
      inj_and_draft_items.reserve(inj_ver_items.size() + draft_items.size());
      inj_and_draft_items.insert(inj_and_draft_items.end(), inj_ver_items.begin(), inj_ver_items.end());
      inj_and_draft_items.insert(inj_and_draft_items.end(), draft_items.begin(), draft_items.end());
      inj_and_draft_cmd = compile_minbar(
          inj_and_draft_items, inj_and_draft_descs,
          draft_use_i8 ? "DF-INJ+DRAFT-B16-WMMA-I8" : (draft_use_dp4a ? "DF-INJ+DRAFT-B16-DP4A" : "DF-INJ+DRAFT-B16"),
          nullptr, log_fp, &target_eng);
      if (build_t1 && !draft_items_t1.empty()) {
        inj_and_draft_items_t1.clear();
        inj_and_draft_items_t1.reserve(inj_ver_items.size() + draft_items_t1.size());
        inj_and_draft_items_t1.insert(inj_and_draft_items_t1.end(), inj_ver_items.begin(), inj_ver_items.end());
        inj_and_draft_items_t1.insert(inj_and_draft_items_t1.end(), draft_items_t1.begin(), draft_items_t1.end());
        inj_and_draft_cmd_t1 = compile_minbar(
            inj_and_draft_items_t1, inj_and_draft_descs_t1,
            draft_use_i8 ? "DF-INJ+DRAFT-B16-T1-WMMA-I8" : (draft_use_dp4a ? "DF-INJ+DRAFT-B16-T1-DP4A" : "DF-INJ+DRAFT-B16-T1"),
            nullptr, log_fp, &target_eng);
      }
    }
    cache_tree_env();
    graphs_ready = true;
  }

  void discard_pending_inject() noexcept {
    has_pending_inj_ver = false;
    pending_inj_ver_m = 0;
    pending_inj_ver_pos = 0;
  }

  void defer_inject_context_ver(int m_actual, int32_t base_pos, double* out_gpu_us = nullptr) {
    if (fuse_inj_draft_enabled && inj_and_draft_cmd) {
      has_pending_inj_ver = true;
      pending_inj_ver_m = m_actual;
      pending_inj_ver_pos = base_pos;
      if (out_gpu_us) *out_gpu_us = 0.0;
    } else {
      inject_context_ver(m_actual, base_pos, out_gpu_us);
    }
  }

  void flush_pending_inject(double* out_gpu_us = nullptr) {
    if (!has_pending_inj_ver) {
      if (out_gpu_us) *out_gpu_us = 0.0;
      return;
    }
    int m = pending_inj_ver_m;
    int32_t pos = pending_inj_ver_pos;
    discard_pending_inject();
    inject_context_ver(m, pos, out_gpu_us);
  }

  void inject_context_pf(int m_actual, int32_t base_pos, double* out_gpu_us = nullptr) {
    discard_pending_inject();
    char err[512] = {};
    int32_t meta[4] = {m_actual, base_pos, max_seq_cap, 0};
    if (hrx_hal_buffer_upload(rt, inj_pf_meta, meta, sizeof(meta), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DFLASH] upload inj_pf_meta: %s\n", err);
      std::exit(1);
    }
    double gu = 0.0;
    if (hrx_hal_cmdbuf_execute(rt, inj_pf_cmd, &gu, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DFLASH] inj_pf_cmd exec: %s\n", err);
      std::exit(1);
    }
    if (out_gpu_us) *out_gpu_us = gu;
  }

  void inject_context_ver(int m_actual, int32_t base_pos, double* out_gpu_us = nullptr) {
    char err[512] = {};
    int32_t meta[4] = {m_actual, base_pos, max_seq_cap, 0};
    if (hrx_hal_buffer_upload(rt, inj_ver_meta, meta, sizeof(meta), err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DFLASH] upload inj_ver_meta: %s\n", err);
      std::exit(1);
    }
    double gu = 0.0;
    if (hrx_hal_cmdbuf_execute(rt, inj_ver_cmd, &gu, err, sizeof(err)) != 0) {
      std::fprintf(stderr, "FATAL [DFLASH] inj_ver_cmd exec: %s\n", err);
      std::exit(1);
    }
    if (out_gpu_us) *out_gpu_us = gu;
  }

  void draft_block(int32_t anchor_id,
                   int32_t base_pos,
                   dt::DenseTransformerEngine& target_eng,
                   std::vector<int32_t>& draft_out,
                   double* out_gpu_us = nullptr) {
    draft_block_gpu(anchor_id, base_pos, target_eng, out_gpu_us);
    run_selector_cpu(anchor_id, h_dr_cands_buf.data(), h_dr_unary_buf.data(), h_dr_gates_buf.data(), draft_out);
  }

  void cache_tree_env() {
    float temp = 1.5f;
    if (const char* et = std::getenv("STRATA_HRX_DF_TREE_TEMP")) {
      float v = std::strtof(et, nullptr);
      if (v > 0.05f && v < 20.0f) temp = v;
    }
    int max_branch = 4;
    if (const char* eb = std::getenv("STRATA_HRX_DF_TREE_MAX_BRANCH")) {
      int v = std::atoi(eb);
      if (v >= 1 && v <= 16) max_branch = v;
    }
    cached_tree_temp = temp;
    cached_tree_max_branch = max_branch;
    tree_env_ready = true;
  }

  void draft_tree_block(int32_t anchor_id,
                        int32_t base_pos,
                        int max_nodes,
                        int max_depth,
                        dt::DenseTransformerEngine& target_eng,
                        DFlashTree& tree_out,
                        double* out_gpu_us = nullptr) {
    draft_block_gpu(anchor_id, base_pos, target_eng, out_gpu_us);
    if (!tree_env_ready) cache_tree_env();
    build_dflash2_tree_m16(
        anchor_id, h_dr_cands_buf.data(), h_dr_unary_buf.data(), h_dr_gates_buf.data(),
        sel_prev_bf16.data(), sel_next_bf16.data(),
        cfg.block_size, cfg.selector_top_k, cfg.selector_rank, cfg.vocab_size,
        cfg.softcap_post, cfg.final_softcap,
        max_nodes, max_depth, cached_tree_temp, cached_tree_max_branch, tree_out);
  }

  void draft_block_gpu(int32_t anchor_id,
                       int32_t base_pos,
                       dt::DenseTransformerEngine& target_eng,
                       double* out_gpu_us = nullptr) {
    char err[512] = {};
    int B = (int)cfg.block_size;

    // IMPORTANT: DFlash2 uses RAW token_embd without unit RMSNorm! (llama_dflash.cpp:519)
    // dr_x_init rows [1..B-1] are pre-filled once in ensure_graphs and stay read-only; upload row 0 only.
    const size_t anchor_bytes = (size_t)cfg.n_embd * 4ULL;
    target_eng.read_embed_row_raw(anchor_id, h_dr_anchor_buf, false);
    int32_t meta[4] = {B, base_pos, max_seq_cap, 0};

    uint32_t K = cfg.selector_top_k;
    uint32_t R = cfg.selector_rank;
    h_dr_cands_buf.resize((size_t)B * K);
    h_dr_unary_buf.resize((size_t)B * K);
    h_dr_gates_buf.resize((size_t)B * R);

    double gu = 0.0;
    hrx_hal_cmdbuf_t* id_cb = (use_two_tier_dv && active_dv_tier == 1 && inj_and_draft_cmd_t1) ? inj_and_draft_cmd_t1 : inj_and_draft_cmd;
    hrx_hal_cmdbuf_t* d_cb = (use_two_tier_dv && active_dv_tier == 1 && draft_cmd_t1) ? draft_cmd_t1 : draft_cmd;
    const bool use_fused = (has_pending_inj_ver && id_cb != nullptr);
    int32_t imeta[4] = {0, 0, 0, 0};
    if (use_fused) {
      imeta[0] = pending_inj_ver_m;
      imeta[1] = pending_inj_ver_pos;
      imeta[2] = max_seq_cap;
      discard_pending_inject();
    } else if (has_pending_inj_ver) {
      flush_pending_inject(nullptr);
    }

    if (io_multi_enabled) {
      hrx_hal_host_write_t writes[3] = {};
      writes[0] = {dr_x_init, h_dr_anchor_buf.data(), anchor_bytes};
      writes[1] = {dr_meta, meta, sizeof(meta)};
      size_t n_writes = 2;
      hrx_hal_cmdbuf_t* exec_cb = d_cb;
      if (use_fused) {
        writes[2] = {inj_ver_meta, imeta, sizeof(imeta)};
        n_writes = 3;
        exec_cb = id_cb;
      }
      hrx_hal_host_read_t reads[3] = {
          {dr_cand_ids, 0, h_dr_cands_buf.data(), h_dr_cands_buf.size() * 4ULL},
          {dr_unary_vals, 0, h_dr_unary_buf.data(), h_dr_unary_buf.size() * 4ULL},
          {dr_gate, 0, h_dr_gates_buf.data(), h_dr_gates_buf.size() * 4ULL},
      };
      if (hrx_hal_cmdbuf_execute_io_multi(rt, exec_cb, writes, n_writes, reads, 3, &gu, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DFLASH] execute_io_multi: %s\n", err);
        std::exit(1);
      }
    } else {
      if (hrx_hal_buffer_upload(rt, dr_x_init, h_dr_anchor_buf.data(), anchor_bytes, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DFLASH] upload dr_x_init: %s\n", err);
        std::exit(1);
      }
      if (hrx_hal_buffer_upload(rt, dr_meta, meta, sizeof(meta), err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DFLASH] upload dr_meta: %s\n", err);
        std::exit(1);
      }
      if (use_fused) {
        if (hrx_hal_buffer_upload(rt, inj_ver_meta, imeta, sizeof(imeta), err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [DFLASH] upload inj_ver_meta (fused): %s\n", err);
          std::exit(1);
        }
        if (hrx_hal_cmdbuf_execute(rt, id_cb, &gu, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [DFLASH] inj_and_draft_cmd exec: %s\n", err);
          std::exit(1);
        }
      } else {
        if (hrx_hal_cmdbuf_execute(rt, d_cb, &gu, err, sizeof(err)) != 0) {
          std::fprintf(stderr, "FATAL [DFLASH] draft_cmd exec: %s\n", err);
          std::exit(1);
        }
      }
      if (hrx_hal_buffer_download(rt, dr_cand_ids, h_dr_cands_buf.data(), h_dr_cands_buf.size() * 4ULL, err, sizeof(err)) != 0 ||
          hrx_hal_buffer_download(rt, dr_unary_vals, h_dr_unary_buf.data(), h_dr_unary_buf.size() * 4ULL, err, sizeof(err)) != 0 ||
          hrx_hal_buffer_download(rt, dr_gate, h_dr_gates_buf.data(), h_dr_gates_buf.size() * 4ULL, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "FATAL [DFLASH] download selector inputs: %s\n", err);
        std::exit(1);
      }
    }
    if (out_gpu_us) *out_gpu_us = gu;
    if (!draft_vocab_map.empty()) {
      for (int32_t& cid : h_dr_cands_buf) {
        if (cid >= 0 && (size_t)cid < draft_vocab_map.size()) {
          cid = draft_vocab_map[(size_t)cid];
        }
      }
    }

    // Apply target output transforms (logit_scale + pre-softcap) strictly on the 256 Top-K values!
    // Valid because logit_scale > 0 and tanh are strictly monotonic, so Top-K identity is exact.
    float ls = cfg.logit_scale;
    float cap = cfg.final_softcap;
    for (float& u : h_dr_unary_buf) {
      if (ls != 1.0f && ls != 0.0f) u *= ls;
      if (cap > 0.0f && !cfg.softcap_post) {
        u = cap * std::tanh(u / cap);
      }
    }

    // Run isolated op profiler AFTER downloading outputs so live selector buffers are never corrupted.
    if (!df_ops_profiled && draft_cmd && !draft_descs.empty()) {
      const char* ed = std::getenv("STRATA_HRX_PROFILE_DF");
      if (ed && std::string(ed) == "1") {
        df_ops_profiled = true;
        std::unordered_map<std::string, std::vector<hrx_hal_dispatch_desc_t>> groups;
        for (size_t i = 0; i < draft_descs.size(); ++i) {
          std::string sym = "unknown";
          auto sit = kernel_sym.find(draft_descs[i].kernel);
          if (sit != kernel_sym.end()) {
            sym = sit->second;
          } else {
            auto tsit = target_eng.kernel_sym.find(draft_descs[i].kernel);
            if (tsit != target_eng.kernel_sym.end()) sym = tsit->second;
          }
          // Skip KV-writing kernels so drafter KV cache is never overwritten during profiling.
          if (sym.find("kv_write") != std::string::npos || sym.find("rope_kv") != std::string::npos) continue;
          auto dd = draft_descs[i];
          dd.barrier_after = 0;
          if (i < draft_items.size()) {
            for (auto* b : draft_items[i].bufs) {
              if (b == dr_logits && sym.find("gemm") != std::string::npos) {
                sym += "(lm_head)";
                break;
              }
              if (b == dr_gate && sym.find("gemm") != std::string::npos) {
                sym += "(sel_gate)";
                break;
              }
              if (b == dr_dyn && sym.find("gemm") != std::string::npos) {
                sym += "(conv_proj)";
                break;
              }
            }
          }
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
        std::printf("\n=== [PROFILE-DF-OPS] DFLASH DRAFT (B=%d, 1w+3r, barrier_mode=1) ===\n", B);
        for (const auto& r : rows) {
          double pct = sum_ms > 0.0 ? (100.0 * r.p50_ms / sum_ms) : 0.0;
          std::printf("  %-44s  cnt=%3zu  p50=%7.3f ms (%5.1f%%)  min=%7.3f ms\n",
                      r.sym.c_str(), r.cnt, r.p50_ms, pct, r.min_ms);
        }
        std::printf("  %-44s  SUM=%7.3f ms\n", "TOTAL(isolated sums)", sum_ms);
        std::fflush(stdout);
      }
    }
  }

  void run_selector_cpu(int32_t anchor_id,
                        const int32_t* cand_ids,
                        const float* unary_vals,
                        const float* gates,
                        std::vector<int32_t>& draft_out) const {
    select_dflash2_path_greedy(
        anchor_id, cand_ids, unary_vals, gates,
        sel_prev_bf16.data(), sel_next_bf16.data(),
        cfg.block_size, cfg.selector_top_k, cfg.selector_rank, cfg.vocab_size,
        cfg.softcap_post, cfg.final_softcap, draft_out);
  }
};

} // namespace strata::dflash
