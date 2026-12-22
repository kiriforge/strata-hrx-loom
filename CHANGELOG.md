# Changelog

All notable changes to Strata HRX-Loom are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
