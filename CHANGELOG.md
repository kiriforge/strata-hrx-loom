# Changelog

All notable changes to Strata HRX-Loom are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.1] - Unreleased

### Added
- Per-layer `feed_forward_length` GGUF array metadata (`meta_n_ff_per_layer` / `DenseConfig::layer_n_ff(l)`), enabling real Gemma 4 models with heterogeneous FFN widths (e.g., `gemma-4-E2B-it`: 15 layers `6144`, 20 layers `12288`).
- `DT-MoE` (`kernels/dense_moe_ops.loom`) DP4A expert kernels for `IQ2_XXS` (`type=16`), `IQ3_XXS` (`type=18`), and `MXFP4` (`type=39`, `17 B / 32`, E8M0 shared exponent + integer `kvalues_mxfp4` table); `GGML_MXFP4 = 39` tensor sizing and `gpt-oss` `post_attention_norm.weight` → `ffn_norm` pre-norm mapping.
- Real-weight RX 9070 XT verification: `gpt-oss-20b-Q4_K_M` (`MXFP4`, `24/24` VRAM `10.507 GiB`, `41.29 E2E / 41.54 GPU tok/s`, ` Tokyo."`), `gemma-4-E2B-it-Q4_K_M` (`f32`/`f16`/`q8_0`/`q4_0` KV, `275.35 E2E / 278.53 GPU tok/s` on `f16` KV, ` Tokyo.<turn|>`), `Ministral-3-3B-Instruct-2512-Q4_K_M` (`mistral3`, `223.27 E2E / 224.05 GPU tok/s`), `Llama-3.2-1B-Instruct-Q4_K_M` (`rope_freqs.weight`, `553.31 tok/s`), `granite-3.3-8b-instruct-Q4_K_M` (`104.33 tok/s`), and `olmo-2-1124-7B-instruct-Q4_K_M` (`120.12 tok/s`).
- Remaining `DT-MoE` gap: `Qwen3-30B-A3B-UD-IQ2_XXS` passes layer 0 (`IQ2_XXS`/`IQ3_XXS`) and still needs `IQ2_XS` (`17`), `IQ3_S` (`21`), `IQ2_S` (`22`), and `IQ4_XS` (`23`) kernels in `dense_moe_ops.loom`.
- `rope_freqs.weight` (Llama 3.1+) frequency divisor loading and application without LongRoPE `mscale` inflation (offline unit test added).
- Wave32 `f16` / `q8_0` / `q4_0` KV decode attention kernels (`@dt_gqa_attn_{f16,q8,q4}kv{,_split}`) extended from 8 to 16 slots/lane to support `head_dim=512` (Gemma 4; compile-verified on `gfx1201`).
- QSA Wave32 WMMA FlashAttention-2 prefill kernels for `f16` and `q8_0` KV (`@wmma_fa2_qsa_causal_f16_f16kv` branchless direct helpers and `@wmma_fa2_qsa_causal_f16_q8kv`).

### Changed
- Unknown CLI arguments and missing flag values now emit `[WARN]` messages to `stderr`; `--help` documents `--iq-repack`, `--prefix-slots`, `--prefix-cache-dir`, and `--debug-layers`.

### Fixed
- Renamed `kernels/dense_read_ahead.loom` (`target(@rdna4_w32)`) to `kernels/dense_read_ahead_gfx12.loom` so `verify_gate.py --compile-only` skips it on non-`gfx12` targets (`101/101 PASS`, `all_passed=True`).
- `compile_pf_minbar` now matches `wmma_fa2_qsa_causal_f16*` by prefix so `BARRIER_MODE=2` tracks the output buffer hazard properly for `f16` / `q8_0` KV QSA WMMA prefill. On RX 9070 XT (`Qwen4-35B-A3B-UD-IQ2_XS`, `--mtp 0`, `pp2048`), `f16` KV improved from `1,979.26` / `2,215.49 tok/s` to `3,506.51` / `4,228.63 tok/s` (E2E **+77.2%**, GPU **1.91×**) with exact `f32` logit parity.

## [0.3.0] - 2026-12-26

Changes since 0.1.0 (0.2.0 has no entry of its own here).

### Added
- Architectures: `mistral3` (YaRN), `granite`, `phi3` (LongRoPE), `olmo2`, `gemma4`, `gpt-oss`, `qwen3moe`, and `qwen2vl` (NeoX RoPE + split-shard `00001-of-NNNNN.gguf` → `00002-of-NNNNN.gguf` `--ngram auto` discovery). `Qwen2.5-VL-7B-Instruct-Q4_K_M` (`qwen2vl` + `mmproj-F16`) and `Phi-4-mini-instruct-Q4_K_M` (`phi3`) are verified with real weights; the other new architectures are verified with small synthetic GGUF files (`vocab=256`, `head_dim=64`) against a Python reference.
- Quantization: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q3_K`.
- Zero-VRAM-steal multimodal vision (`mmproj`): streaming ViT layers for CLIP, SigLIP, SigLIP-2, and Qwen2.5-VL (`F32`/`F16`/`BF16`/`Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`), dynamic non-square resolution (`--image-max-pixels`), multi-image interleaving, host RAM embedding cache (`VisionEmbedCache`), and zero-dependency PNG (8/16-bit), Baseline JPEG (EXIF Orientation 1–8), BMP, PPM P6, `data:`, and `file://` image decoding.
- Zero-dependency OpenAI-compatible multimodal HTTP server (`tools/strata_vlm_server.py`) with `/health`, `/v1/models`, `/v1/chat/completions` (non-streaming & SSE), `/v1/completions`, native chat template auto-detection, optional `--api-key`, and `--allow-remote-images`.
- KV cache types `f16`, `q8_0`, `q4_0` (`--kv-type`) and placement in VRAM or GTT per layer (`--kv-offload`).
- GPU candidate selection for `temperature > 0` with `1 <= top_k <= 128` (`STRATA_HRX_GPU_TOPK`).
- Portable Linux x64 release packaging with cleaned `[$ORIGIN]` `RUNPATH` and verified third-party notices.

### Changed
- gfx12 decode kernels for `Q4_K` FFN gate+up and the LM head, for attention and for the norms.
- Sliding-window layers keep `window + max(prefill chunk, 512)` KV rows instead of the next power of two. The KV cache is placed after the weights, by the VRAM that is really free.
- The KV cache is reused after a custom stop string, and after a sliding-window layer has wrapped as long as the needed window is still in the cache.
- Prefill scratch buffers share memory; the prefill chunk follows the free VRAM.

### Fixed
- `E2E tok/s` of dense models counted the first token, which comes from the prefill. It now counts the `N-1` decode steps, so earlier numbers are too high by `N/(N-1)` (0.8 % for 128 tokens).
- A weight tensor that cannot be read or uploaded completely now stops the program instead of being used.
- A warning is printed when a GGUF contains `rope_freqs.weight` (Llama 3.1+), which is not applied.

### Verification & Notes
- Offline core unit suite (`tests/test_offline_core.cpp`): **53/53 PASS**; synthetic GPU suite (`tools/verify_synth_gguf.py`): **40/40 PASS**; real GGUF VLM smoke (`Qwen2.5-VL-7B-Instruct-Q4_K_M` + `mmproj-F16`): CLI & HTTP server PASS.
- See [docs/V030_RELEASE_NOTES.md](docs/V030_RELEASE_NOTES.md) for Linux A/B benchmarks vs `llama.cpp b13714` (Vulkan/RADV) and known limitations (including `Qwen4-35B-A3B` `pp2048` and Gemma 4 `head_dim=512` requiring `--kv-type f32`).

## [0.1.0] - 2026-12-22

First public release of **Strata HRX-Loom**, a portable, standalone direct-GGUF inference engine for AMD GPUs built on HRX-Loom.

### Added
- **Direct-GGUF execution (no conversion)** for:
  - `qwen4exp` (Qwen4-35B-A3B MoE + PLE + `blk.40` MTP), including single-file embedded PLE detection.
  - `muse-glimmer` (Meta Muse Glimmer 1.5 30B: Gated-GQA, SWA×3+NoPE period with Normal RoPE, `post_norm_eps=1e-8`, unweighted Embedding RMSNorm `1e-5`, `logit_scale` + `softcap=20`, `inkling2` GPT-4o-style pre-tokenizer, `eot`/`eos` stop).
  - Generic Dense Transformers (`gemma3`, `gemma2`, `gemma`, `llama`, `qwen2`, `qwen3`, `mistral`) with SentencePiece/BPE auto-switch, Tied Embedding, QK-Norm, Post-Norm, GeGLU/SwiGLU, QKV Bias, and Linear RoPE scaling.
- **Full quantization coverage**:
  - Dense/shared: `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `F16`, `BF16`, `F32`.
  - Routed MoE: `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`, `IQ4_XS`, `Q4_K`, `Q5_K`.
  - Overflow-safe 12-type CPU `token_embd` row decoder and PLE/Engram `Q8_0` / `IQ4_NL` detection.
- **Speculative decoding**:
  - Reusable, recursive-capable `SpeculativeGate` (`speculative_gate.hpp`) with exact `n_acc` commit and EOS/`max_tokens` truncation before commit.
  - Sparse draft vocabulary (`--draft-vocab K`) and zero-VRAM `SuffixDrafter` hybrid lookahead (`--suffix` / `--no-suffix`).
- **RDNA4 Wave32 WMMA batched prefill & fused kernels** (isolated in `*_gfx12.loom` with automatic DP4A fallback):
  - `prefill_wmma_dense_gfx12.loom` (`64×64×64` + `128×128×32`, 10 quantized/float types, 21 entries).
  - `prefill_wmma_moe_gfx12.loom` (`32×64×64`, all 10 MoE types, IQ LUT LDS preload).
  - `prefill_wmma_attn_gfx12.loom` (Wave32 WMMA FlashAttention-2, 14 KB LDS, register `O`, `occ=75–100%`).
  - 16-WG deterministic GPU MoE token grouping, Qwen4 HC/Shared F16 fusion, Gemma 3 Post+Pre-Norm F16 fusion, and Decode min-barrier scheduling.
- **Automatic VRAM overflow offloading**:
  - `--vram-budget-mb <N>` and `--offload auto|gtt|staging|none` (VRAM → GTT host-shared pool → reusable DMA staging for both MoE and Dense models).
- **Zero-dependency OpenAI-compatible API server (`server.py`)**:
  - Endpoints: `/health`, `/api/unload`, `/v1/models`, `/v1/models/<id>`, `/v1/completions`, `/v1/chat/completions`, and thin Anthropic `POST /v1/messages` adapter.
  - Architecture-aware chat templates (`qwen`, `gemma`, `llama3`, `muse`), streaming/non-streaming `reasoning_content` separation (`<think>` and `muse-glimmer` `to=self`), OpenAI `tools`/`tool_calls`, `reasoning_effort`, `timings`, commit-synchronized Prefix Cache + bounded SHA-256 history LRU, `--alias`, `--auto-unload`, `--api-key`, `--max-body-bytes`, strict validation (`400`/`401`/`404`/`413`/`503`), and crash auto-respawn.
- **Portability & CI**:
  - `--max-seq` (`256..32768`), Windows UTF-8 CLI (`GetCommandLineW`), `--prompt-file`, `--ngram auto`, POSIX/Windows file/stdio wrappers, `CMakeLists.txt` `install()` rules, and zero hardcoded machine paths or GPU UUIDs.
  - Multi-target `verify_gate.py` (`--manifest`, `--compile-only`, `--self-test`, `*_gfx12.loom` target filtering), `tests/test_offline_core.cpp`, and `.github/workflows/ci.yml`.
  - Complete documentation (`README.md`, `README.ja.md`, `CONTRIBUTING.md`, `SECURITY.md`, `THIRD_PARTY_NOTICES.md`, `LICENSE`).

### Verified Highlights (RX 9070 XT 16 GB)
- **Prefill**: `Qwen4 Q2_K_XL` `pp512` `3,347.53 E2E / 3,890.24 GPU tok/s` (`mtp=3`), `pp2048` `3,692.08 E2E / 4,204.57 GPU tok/s` (`mtp=0`); `Gemma 3 4B` `pp512` `7,315.73 / 7,675.27`, `pp2048` `8,822.33 / 9,325.02`.
- **Decode**: `Qwen4 Q2_K_XL` `T=1` `146–153 tok/s`, `MTP=3 + Suffix` `393.85 tok/s` synth / `197.04 tok/s` natural (`225–227 tok/s` warm with `--max-seq 4096`).
- **Muse Glimmer 1.5 30B**: `UD-IQ3_XXS` `pp512 1,314.41`, `pp2048 1,316.15`, `tg64 36.58–36.81 tok/s`; `UD-Q4_K_XL` `pp512 732.95`, `tg64 17.42 tok/s` (1.96× relative to `llama.cpp`).
- **Compile & audit**: 20 `.loom` modules `54/54 PASS` (`skipped 6 arch-specific`), offline tests passing, zero hardcoded paths/UUIDs.
