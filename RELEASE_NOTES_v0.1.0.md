# Strata HRX-Loom v0.1.0

First public release of **Strata HRX-Loom**, a standalone direct-GGUF inference engine for AMD GPUs powered by HRX-Loom (`ROCm/hrx-system`).

## Highlights

- **Direct GGUF execution (no conversion)** across three model families:
  - **Qwen4-35B-A3B (`qwen4exp`)** with PLE/Engram and `blk.40` MTP speculative decoding
  - **Meta Muse Glimmer 1.5 30B (`muse-glimmer`)** with Gated-GQA, SWA×3+NoPE periodicity, `post_norm_eps=1e-8`, unweighted Embedding RMSNorm, `logit_scale` + `softcap=20`, and `inkling2` tokenization
  - **Generic Dense Transformers** (`gemma3`, `gemma2`, `gemma`, `llama`, `qwen2`, `qwen3`, `mistral`)
- **RDNA4 Wave32 WMMA prefill & FlashAttention-2** (isolated in `*_gfx12.loom` with automatic generic DP4A fallback on non-`gfx12` GPUs).
- **Automatic VRAM overflow offloading** (`--offload auto|gtt|staging|none`, `--vram-budget-mb`) plus single-file embedded PLE auto-detection, enabling `15–24 GiB` models to run safely on a 16 GB GPU.
- **Zero-dependency OpenAI-compatible server (`server.py`)** featuring auto chat templates (`qwen`/`gemma`/`llama3`/`muse`), streaming/non-streaming `reasoning_content` separation (`<think>` and `to=self`), OpenAI `tools`/`tool_calls`, `reasoning_effort`, commit-synchronized Prefix Cache, `--alias`, `--auto-unload`, `POST /api/unload`, `--api-key`, `timings`, and a lightweight Anthropic `POST /v1/messages` adapter.

## Benchmark Summary (RX 9070 XT 16 GB, Windows)

> **Metrics**: **`E2E`** (End-to-End) = full throughput including host/tokenization overhead, **`GPU-only`** = GPU execution time only, **`ppN`** = prompt prefill, **`tgN`** = token generation. Other engines are listed as same-GPU performance reference baselines.

| Workload | Strata HRX-Loom E2E / GPU-only | Same-GPU Reference | Relative |
| :--- | ---: | ---: | :--- |
| `Qwen4 Q2_K_XL` `pp512` (`mtp=3`) | **`3,347.53 / 3,890.24 tok/s`** | `RustingStrata v1.8.8`: `2,382.3` | **+40.5% E2E / 1.63× GPU** |
| `Qwen4 Q2_K_XL` `pp2048` (`mtp=0`) | **`3,692.08 / 4,204.57 tok/s`** | `RustingStrata v1.8.8`: `2,990.0` | **+23.5% E2E / 1.41× GPU** |
| `Qwen4 Q2_K_XL` `MTP=3 + Suffix` | **`393.85 synth / 197.04–227.43 nat`** | `Strata v0.2.37`: `211.71 / 146.82` | **1.86× synth** |
| `Gemma 3 4B` `pp512` / `pp2048` | **`7,315.73 (7,675 GPU)` / `8,822.33 (9,325 GPU)`** | `llama.cpp Vulkan`: `7,432.67 / 7,892.03` | **GPU +242.6 tok/s / E2E +11.8%** |
| `Gemma 3 4B` `tg` (JA) | **`142.12 tok/s`** | `llama.cpp Vulkan`: `147.59` | **96.3%, exact text match** |
| `Muse Glimmer 30B UD-IQ3_XXS` `pp512` / `pp2048` | **`1,314.41` / `1,316.15 tok/s`** | `llama.cpp Vulkan`: `1,245.69 / 1,261.42` | **+5.5% / +4.3%** |
| `Muse Glimmer 30B UD-Q4_K_XL` `pp512` / `tg64` | **`732.95` / `17.42 tok/s`** | `llama.cpp Vulkan`: `614.92 / 8.88` | **+19.2% / 1.96×** |

## Verification

- Multi-target compile gate (`verify_gate.py --compile-only`): **54/54 PASS** (17 generic `.loom` × `gfx1201`/`gfx11-generic`/`gfx942` + 3 `*_gfx12.loom` × `gfx1201`; 6 arch-specific skips).
- Offline test suite (`server.py --self-test`, `verify_gate.py --self-test`, `tests/test_offline_core.cpp`) and hygiene guard run in GitHub Actions CI.
- Prefix Cache verified end-to-end (Qwen4 4-turn consecutive HIT: `TTFT 4,298 → 226.6 ms`; Muse Glimmer Turn 2 HIT: `TTFT 3,239 → 109.4 ms`).

## Known Limitations

- Non-linear `rope.scaling.type == "llama3"` is not yet implemented (safely skipped with a warning).
- Qwen4 models with non-`Q4_K` `blk.40.nextn.eh_proj.weight` or non-`Q8_0` `hc_*_down_inject.weight` fall back safely to `T=1` decode.
- Full GPU benchmarks were conducted on Windows + RX 9070 XT (`gfx1201`); Linux CMake build support is included.

## Getting Started

See [README.md](README.md) (English) or [README.ja.md](README.ja.md) (Japanese) for build instructions, CLI reference, API server usage, and verification steps.
