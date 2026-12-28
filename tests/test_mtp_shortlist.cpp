#include "mtp_shortlist.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

static void test_fwht_orthonormal() {
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> x(128), y(128);
  for (int i = 0; i < 128; ++i) { x[i] = dist(rng); y[i] = dist(rng); }
  double dot0 = 0.0;
  for (int i = 0; i < 128; ++i) dot0 += (double)x[i] * y[i];
  strata::msl::fwht128_inplace(x.data());
  strata::msl::fwht128_inplace(y.data());
  double dot1 = 0.0;
  for (int i = 0; i < 128; ++i) dot1 += (double)x[i] * y[i];
  assert(std::fabs(dot0 - dot1) < 1e-4);
  strata::msl::fwht128_inplace(x.data());
  // Involution check on norm
  double n1 = 0.0;
  for (int i = 0; i < 128; ++i) n1 += (double)x[i] * x[i];
  assert(n1 > 1.0);
  std::printf("[PASS] test_fwht_orthonormal (dot_err=%.2e)\n", std::fabs(dot0 - dot1));
}

static void test_bit_packing_exact() {
  const uint32_t vocab = 256;
  const uint32_t dim = strata::msl::kDim;
  strata::msl::ShortlistIndex idx;
  idx.vocab = vocab;
  idx.dim = dim;
  idx.signs.assign((size_t)strata::msl::kWordsPerCol * vocab, 0u);
  idx.row_scale.assign(vocab, 1.0f);

  std::mt19937 rng(123);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<std::vector<float>> w_orig(vocab, std::vector<float>(dim));
  std::vector<std::vector<float>> w_rot(vocab, std::vector<float>(dim));
  for (uint32_t c = 0; c < vocab; ++c) {
    for (uint32_t d = 0; d < dim; ++d) w_orig[c][d] = dist(rng);
    w_rot[c] = w_orig[c];
    strata::msl::fwht128_blocks(w_rot[c].data(), dim);
    double abs_sum = 0.0;
    for (uint32_t d = 0; d < dim; ++d) abs_sum += std::fabs((double)w_rot[c][d]);
    idx.row_scale[c] = (float)(abs_sum / (double)dim);
    strata::msl::pack_signs_col(w_rot[c].data(), c, vocab, idx.signs.data());
  }

  // Test that score matches direct sign dot product identically.
  std::vector<float> x(dim);
  for (uint32_t d = 0; d < dim; ++d) x[d] = dist(rng);
  auto scores = strata::msl::ref_score_cols(idx, x.data());

  // Direct calculation without bit packing (same quantization clamping as ref_score_cols)
  std::vector<float> xw = x;
  strata::msl::fwht128_blocks(xw.data(), dim);
  float peak = 0.0f;
  for (uint32_t d = 0; d < dim; ++d) peak = std::max(peak, std::fabs(xw[d]));
  const float scale = 127.0f / std::max(peak, 1.0e-10f);
  std::vector<int8_t> xq(dim);
  for (uint32_t d = 0; d < dim; ++d) {
    const float v = std::isfinite(xw[d]) ? (xw[d] * scale) : 0.0f;
    xq[d] = (int8_t)std::clamp((int32_t)std::lround(std::clamp(v, -127.0f, 127.0f)), -127, 127);
  }

  float max_err = 0.0f;
  uint32_t worst_c = 0;
  float worst_ref = 0.0f, worst_got = 0.0f, worst_sc = 0.0f;
  int32_t worst_rdot = 0;
  for (uint32_t c = 0; c < vocab; ++c) {
    const auto& wr = w_rot[c];
    int32_t ref_dot = 0;
    for (uint32_t d = 0; d < dim; ++d) ref_dot += (wr[d] >= 0.0f ? 1 : -1) * (int32_t)xq[d];
    float ref_sc = (float)ref_dot * idx.row_scale[c];
    float err = std::fabs(ref_sc - scores[c]);
    if (err > max_err) {
      max_err = err;
      worst_c = c;
      worst_ref = ref_sc;
      worst_got = scores[c];
      worst_sc = idx.row_scale[c];
      worst_rdot = ref_dot;
    }
  }
  if (max_err >= 1e-4f) {
    std::fprintf(stderr, "FAIL: c=%u max_err=%.6e ref=%.6f got=%.6f row_scale=%.6f ref_dot=%d\n",
                 worst_c, max_err, worst_ref, worst_got, worst_sc, worst_rdot);
    assert(max_err < 1e-4f);
  }

  // Recall test: pick a random row as x (+ noise), verify top-1 is inside top-8.
  int hit1 = 0, hit8 = 0;
  for (int trial = 0; trial < 32; ++trial) {
    uint32_t target = (uint32_t)(rng() % vocab);
    for (uint32_t d = 0; d < dim; ++d) x[d] = w_orig[target][d] + 0.5f * dist(rng);
    auto sc = strata::msl::ref_score_cols(idx, x.data());
    std::vector<uint32_t> order(vocab);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return sc[a] > sc[b]; });
    if (order[0] == target) ++hit1;
    for (int k = 0; k < 8; ++k) if (order[k] == target) { ++hit8; break; }
  }
  assert(hit8 == 32);
  std::printf("[PASS] test_bit_packing_exact (max_err=%.2e, top1=%d/32, top8=%d/32)\n",
              max_err, hit1, hit8);
}

int main() {
  test_fwht_orthonormal();
  test_bit_packing_exact();
  std::printf("ALL MTP SHORTLIST TESTS PASSED\n");
  return 0;
}
