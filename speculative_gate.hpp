#pragma once
// Generic, target-agnostic Speculative Verification Gate (Reusable & Composable)
// Portability principles:
//   1. No GPU/target-specific constants hardcoded here.
//   2. Pure control-flow boundary: drafter, target verifier, accept policy, and
//      commit hook are injected via callbacks so any backend (HRX-Loom, HIP,
//      CUDA, Vulkan) and any drafter (MTP blk.40, n-gram, recursive multi-stage
//      drafter) can reuse this exact gate.
//   3. Zero-snapshot friendly: verifier must be read-only on recurrent states;
//      commit applies exact n_acc accepted tokens.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <vector>

namespace strata::gate {

struct VerifyBatchConfig {
  int draft_k = 3;         // Number of speculative draft tokens proposed per step
  int max_tokens = 128;    // Maximum tokens to emit
  bool exact_kv_sync = false; // Invoke on_full_accept when n_acc == draft_k + 1
  int batch_size() const { return draft_k + 1; }
};

struct GateStats {
  int steps = 0;
  int drafts_proposed = 0;
  int drafts_accepted = 0;
  int tokens_emitted = 0;
  int full_accept_steps = 0;
  double draft_ms = 0.0;
  double verify_ms = 0.0;
  double commit_ms = 0.0;
  double host_ms = 0.0;
  double total_wall_ms = 0.0;

  double accept_rate() const {
    return drafts_proposed > 0 ? (100.0 * drafts_accepted / drafts_proposed) : 0.0;
  }
  double mean_accept_len() const {
    return steps > 0 ? (double)tokens_emitted / steps : 0.0;
  }
  double e2e_tps() const {
    return total_wall_ms > 0.0 ? (1000.0 * tokens_emitted / total_wall_ms) : 0.0;
  }
  double verify_tps() const {
    return verify_ms > 0.0 ? (1000.0 * tokens_emitted / verify_ms) : 0.0;
  }
};

struct GateStepResult {
  std::vector<int32_t> drafts;
  std::vector<int32_t> preds;
  int n_acc = 1;            // 1 .. batch_size (always accepts at least cur_tok -> pred[0])
  int32_t next_tok = -1;    // preds[n_acc - 1]
  double draft_ms = 0.0;
  double verify_ms = 0.0;
  double commit_ms = 0.0;
};

// Default strict greedy accept policy (token-exact parity with T=1 decoding).
inline int greedy_exact_accept(const std::vector<int32_t>& drafts,
                               const std::vector<int32_t>& preds,
                               int draft_k) {
  int n_acc = 1;
  for (int k = 0; k < draft_k; ++k) {
    if (preds[k] == drafts[k]) {
      n_acc++;
    } else {
      break;
    }
  }
  return n_acc;
}

// Composable hooks for one verification gate stage.
// Because draft_step itself is a callback, stages can be nested recursively
// (e.g., n-gram -> MTP blk.40 -> full 40-layer target).
struct SpeculativeGateHooks {
  // Propose next draft token given current token, sequence position, and depth (0..draft_k-1).
  std::function<int32_t(int32_t cur_tok, int32_t pos, int depth)> draft_step;
  // Optional: propose all K draft tokens at once (e.g. SuffixDrafter / lookup table).
  // Return true if drafts_out[0..draft_k-1] was filled; return false to fall back to draft_step.
  std::function<bool(int32_t cur_tok, int32_t pos, int draft_k, std::vector<int32_t>& drafts_out)> draft_batch;
  // Read-only batched verification of tokens[0..batch_t-1] starting at pos.
  // Writes predicted next tokens into preds_out[0..batch_t-1].
  std::function<void(const std::vector<int32_t>& tokens, int32_t pos, std::vector<int32_t>& preds_out, double& out_verify_gpu_ms)> verify_batch;
  // Commit exact n_acc accepted tokens into recurrent states (zero-snapshot commit).
  std::function<void(int n_acc, int32_t pos, double& out_commit_gpu_ms)> commit_accepted;
  // Optional: override acceptance rule (defaults to greedy_exact_accept).
  std::function<int(const std::vector<int32_t>& drafts, const std::vector<int32_t>& preds, int draft_k)> accept_policy;
  // Optional: called after commit when n_acc == batch_size (for exact drafter KV sync).
  std::function<void(int32_t last_draft_tok, int32_t pos_after_last_draft)> on_full_accept;
  // Optional: called for each accepted emitted token.
  std::function<void(int32_t tok)> on_emit;
  // Optional: EOS check.
  std::function<bool(int32_t tok)> is_eos;
};

class SpeculativeGate {
 public:
  SpeculativeGate(VerifyBatchConfig cfg, SpeculativeGateHooks hooks)
      : cfg_(cfg), hooks_(std::move(hooks)) {
    if (!hooks_.accept_policy) {
      hooks_.accept_policy = greedy_exact_accept;
    }
  }

  static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
  }

  GateStepResult step_once(int32_t cur_tok, int32_t cur_pos, int rem_tokens = 0) {
    const int K = cfg_.draft_k;
    const int T = cfg_.batch_size();
    GateStepResult res;
    res.drafts.resize(K);
    res.preds.resize(T);

    std::vector<int32_t> batch(T);
    batch[0] = cur_tok;

    // 1. Draft K speculative tokens (optional fast batch drafter e.g. SuffixDrafter, else draft_step)
    double td0 = now_ms();
    bool got_batch = false;
    if (hooks_.draft_batch) {
      std::vector<int32_t> bd;
      if (hooks_.draft_batch(cur_tok, cur_pos, K, bd) && (int)bd.size() >= K) {
        for (int k = 0; k < K; ++k) {
          res.drafts[k] = bd[k];
          batch[k + 1] = bd[k];
        }
        got_batch = true;
      }
    }
    if (!got_batch) {
      int32_t d_in = cur_tok;
      for (int k = 0; k < K; ++k) {
        int32_t d_out = hooks_.draft_step(d_in, cur_pos + k, k);
        res.drafts[k] = d_out;
        batch[k + 1] = d_out;
        d_in = d_out;
      }
    }
    res.draft_ms = now_ms() - td0;

    // 2. Read-only target verify gate over [cur_tok, d0, ..., d_{K-1}]
    double v_gpu_ms = 0.0;
    double tv0 = now_ms();
    hooks_.verify_batch(batch, cur_pos, res.preds, v_gpu_ms);
    double tv_wall = now_ms() - tv0;
    res.verify_ms = (v_gpu_ms > 0.0) ? v_gpu_ms : tv_wall;

    // 3. Decide exact accepted count (1 .. T), then truncate before committing past EOS or max_tokens.
    res.n_acc = std::clamp(hooks_.accept_policy(res.drafts, res.preds, K), 1, T);
    for (int k = 0; k < res.n_acc; ++k) {
      const bool hit_eos = (hooks_.is_eos && hooks_.is_eos(res.preds[k]));
      const bool hit_limit = (rem_tokens > 0 && k + 1 >= rem_tokens);
      if (hit_eos || hit_limit) {
        // Keep only [cur_tok, preds[0..k-1]] committed (matching T=1 semantics: EOS itself is not fed back).
        res.n_acc = k + 1;
        break;
      }
    }
    res.next_tok = res.preds[res.n_acc - 1];

    // 4. Exact n_acc state commit (no rollback copies)
    double c_gpu_ms = 0.0;
    double tc0 = now_ms();
    hooks_.commit_accepted(res.n_acc, cur_pos, c_gpu_ms);
    double tc_wall = now_ms() - tc0;
    res.commit_ms = (c_gpu_ms > 0.0) ? c_gpu_ms : tc_wall;

    // 5. Optional exact drafter KV sync on full acceptance
    if (K > 0 && cfg_.exact_kv_sync && res.n_acc == T && hooks_.on_full_accept) {
      hooks_.on_full_accept(res.drafts[K - 1], cur_pos + K);
    }

    return res;
  }

  // Runs the full verify-accept-commit loop starting from initial cur_tok
  // (already produced by prefill, not yet emitted).
  GateStats run_loop(int32_t initial_tok, int32_t start_pos, std::vector<int32_t>& out_ids) {
    GateStats stats;
    int32_t cur_tok = initial_tok;
    int32_t cur_pos = start_pos;
    double t_start = now_ms();

    // Emit the first token produced by prefill to match T=1 loop semantics.
    auto emit_tok = [&](int32_t tok) -> bool {
      out_ids.push_back(tok);
      if (hooks_.on_emit) hooks_.on_emit(tok);
      stats.tokens_emitted++;
      if ((int)out_ids.size() >= cfg_.max_tokens) return true;
      if (hooks_.is_eos && hooks_.is_eos(tok)) return true;
      return false;
    };

    if (emit_tok(cur_tok)) {
      stats.total_wall_ms = now_ms() - t_start;
      return stats;
    }

    while ((int)out_ids.size() < cfg_.max_tokens) {
      const int rem_tokens = cfg_.max_tokens - stats.tokens_emitted;
      double ts0 = now_ms();
      GateStepResult step = step_once(cur_tok, cur_pos, rem_tokens);
      double ts_wall = now_ms() - ts0;

      stats.steps++;
      stats.drafts_proposed += cfg_.draft_k;
      stats.drafts_accepted += (step.n_acc - 1);
      if (step.n_acc == cfg_.batch_size()) stats.full_accept_steps++;
      stats.draft_ms += step.draft_ms;
      stats.verify_ms += step.verify_ms;
      stats.commit_ms += step.commit_ms;
      stats.host_ms += std::max(0.0, ts_wall - (step.draft_ms + step.verify_ms + step.commit_ms));

      // Emit preds[0 .. n_acc - 1]
      bool stop = false;
      for (int i = 0; i < step.n_acc; ++i) {
        if (emit_tok(step.preds[i])) {
          stop = true;
          break;
        }
      }
      cur_tok = step.next_tok;
      cur_pos += step.n_acc;
      if (stop) break;
    }

    stats.total_wall_ms = now_ms() - t_start;
    return stats;
  }

 private:
  VerifyBatchConfig cfg_;
  SpeculativeGateHooks hooks_;
};

// Lightweight prompt/history Suffix Drafter (inspired by Strata v0.2.37 lookup/suffix drafting).
// Target-agnostic, zero VRAM overhead, microsecond CPU lookup:
// searches backward for the longest suffix match of length >= min_match and proposes up to k tokens.
// Falls back cleanly to MTP (or any inner drafter) when no match is found.
class SuffixDrafter {
 public:
  explicit SuffixDrafter(int min_match = 3, int max_match = 12, int max_history = 4096)
      : min_match_(min_match), max_match_(max_match), max_history_(max_history) {}

  void reset() { history_.clear(); }

  void seed(const std::vector<int32_t>& tokens) {
    history_ = tokens;
    if ((int)history_.size() > max_history_) {
      history_.erase(history_.begin(), history_.end() - max_history_);
    }
  }

  void append(int32_t tok) {
    history_.push_back(tok);
    if ((int)history_.size() > max_history_) {
      history_.erase(history_.begin());
    }
  }

  // Returns true and fills `out_drafts[0..k-1]` if a confident suffix continuation exists.
  bool propose(int k, std::vector<int32_t>& out_drafts) const {
    const int n = (int)history_.size();
    if (n < min_match_ + 1 || k <= 0) return false;
    // Search backward from most recent occurrence for the longest matching suffix
    int best_len = 0;
    int best_next = -1;
    const int limit_max = std::min(max_match_, n - 1);
    // Require at least k tokens available after match start, or partial continuation
    for (int pos = n - 2; pos >= 0; --pos) {
      int m = 0;
      while (m < limit_max && pos - m >= 0 && history_[pos - m] == history_[n - 1 - m]) {
        m++;
      }
      if (m >= min_match_ && pos + 1 < n && m > best_len) {
        // Ensure we can propose at least k tokens (wrapping/extending safely via history replay)
        best_len = m;
        best_next = pos + 1;
        if (best_len >= max_match_) break;
      }
    }
    if (best_next < 0) return false;
    out_drafts.resize(k);
    for (int i = 0; i < k; ++i) {
      int idx = best_next + i;
      if (idx >= n) {
        // Repeat from match continuation for cyclic patterns
        int period = n - best_next;
        if (period <= 0) return false;
        idx = best_next + (i % period);
      }
      out_drafts[i] = history_[idx];
    }
    return true;
  }

 private:
  int min_match_;
  int max_match_;
  int max_history_;
  std::vector<int32_t> history_;
};

}  // namespace strata::gate
