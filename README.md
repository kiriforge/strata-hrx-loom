# Strata HRX-Loom

**English** | [日本語 (README.ja.md)](README.ja.md)

[![Version](https://img.shields.io/badge/version-v0.3.0-blue.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-offline%20%2B%20hygiene-informational.svg)](.github/workflows/ci.yml)

A standalone, high-performance **direct-GGUF inference engine for AMD GPUs** built on [ROCm/hrx-system](THIRD_PARTY_NOTICES.md) (HRX-Loom).
It executes **Qwen4-35B-A3B** (MoE + PLE + MTP), **Meta Muse Glimmer 1.5 30B** (`muse-glimmer`), and **generic Dense Transformers** (`gemma3`, `gemma2`, `gemma`, `llama`, `qwen2`, `qwen3`, `mistral`) **directly from GGUF without conversion**.

- **DFlash-2 `M=16` Dynamic Tree Speculative Decoding** (`kernels/dflash_tree_gfx12.loom`, default ON): breaks **100.71 tok/s** on Muse Glimmer 1.5 30B (`MG1 + DF 16K 256 EN`, **1.40×** vs `Strata v0.2.38`) and **55.90 tok/s** on `MG2 UD-Q4_K_XL` (**8.75×** vs upstream `6.39 tok/s`) with zero extra GPU drafter compute
- **Dynamic DFlash VRAM Budget & Per-Layer `gu_fused`**: `margin=768 MiB` default fits `MG2 Plain 16K` **52/52 layers in VRAM** (`36.55 tok/s`, **2.09×** vs upstream)
- **Persistent KV Prefix Cache with LCP Partial Restore** (`--prefix-slots N`, `--prefix-cache-dir`): RAM & `.hrxkv` disk snapshot Longest Common Prefix reuse (**1.79×** faster TTFT)
- **RDNA4 (`gfx1201`) Wave32 WMMA prefill + FlashAttention-2 + 16-WG GPU MoE grouping**
- **Reusable `SpeculativeGate` + `blk.40` MTP `T=4` zero-snapshot verification + zero-VRAM `SuffixDrafter`**
- **Automatic VRAM overflow offloading** (VRAM → GTT host-shared memory → reusable DMA staging) & **single-file embedded PLE detection**
- **Zero-dependency OpenAI-compatible API server** (`server.py`, Python stdlib only) with `tools`/`tool_calls`, `reasoning_content` separation, Prefix Cache, `--auto-unload`, `POST /api/unload`, and a lightweight Anthropic `POST /v1/messages` adapter
- **Multi-target portability gate** (`verify_gate.py`): 20 `.loom` modules validated across `amdgpu:gfx1201` (Wave32), `amdgpu:gfx11-generic` (Wave32), and `amdgpu:gfx942` (Wave64)

---

## Verified Benchmark Highlights (AMD Radeon RX 9070 XT, 16 GB VRAM)

Unless a table says Linux, the numbers below were measured on Windows with AMD Radeon RX 9070 XT (`gfx1201`, 64 CU, 16 GB VRAM). Numbers from other engines are listed alongside as same-GPU performance reference baselines.

> **Metrics**: **`E2E`** (End-to-End) = full throughput including host/tokenization overhead, **`GPU-only`** = GPU execution time only, **`ppN`** = N-token prompt prefill, **`tgN`** = N-token generation (decode).

### `v0.3.0` Linux A/B Benchmark vs `llama.cpp b13714` (Vulkan/RADV)

- **Environment**: Ubuntu 24.04.5 LTS (Kernel `7.0.0-56-generic`), AMD Ryzen 7 9700X, Radeon RX 9070 XT (`gfx1201`, 16,304 MiB), Mesa `25.2.8`, `hrx-loom 0.3.0`
- **Conditions**: `llama.cpp b13714` (`26d4e0308`) with `-dev Vulkan0 -ngl 999 -ctk f16 -ctv f16 -fa 1 -r 3`; Strata with F16 KV, FA ON, greedy (`--temp 0`), `n=3`. Note: `llama-bench -n 128` uses `n_prompt=0, n_depth=0`, while Strata `tg128` is measured after a 37–40 tok prompt.
- **Effective bandwidth basis**: Computed from 1-step weight bytes excluding `token_embd` (`Muse-Glimmer-1.5-30B Q4_K_XL`: `14.917 GB` / total `15.673 GB`; `IQ3_XXS`: `12.355 GB` / total `13.111 GB`). Percentages are reported against nominal `640 GB/s` and measured 5s sustained ceiling `633.2 GB/s`.

| Model | Backend / Placement | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | Eff. BW (`-token_embd`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` | Strata (`52/52` VRAM, `14.041 GiB`) | `1,335.03` (+41.8%) | `1,288.40` (+38.8%) | `40.08 ± 0.05` (+10.1%) | `597.9 GB/s` (93.4% / 94.4%) |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` | `llama.cpp b13714` (Vulkan) | `941.26 ± 2.55` | `928.55 ± 1.56` | `36.41 ± 0.01` | `543.1 GB/s` (84.9%) |
| `Muse-Glimmer-1.5-30B-UD-IQ3_XXS` | Strata (`52/52` VRAM, `11.655 GiB`) | `1,345.04` (+42.6%) | `1,299.80` (+40.1%) | `45.47 ± 0.03` (+10.3%) | `561.8 GB/s` (87.8% / 88.7%) |
| `Muse-Glimmer-1.5-30B-UD-IQ3_XXS` | `llama.cpp b13714` (Vulkan) | `942.97 ± 1.56` | `927.69 ± 0.71` | `41.24 ± 0.01` | `509.5 GB/s` (79.6%) |
| `Qwen4-35B-A3B-UD-IQ2_XS` (`12.95+11.52 GB`) | Strata `--mtp 0` (`40/40` VRAM, `11.452 GiB`) | `3,246.66` (+17.6%) | `2,130.10` (-27.7%) | `142.56 ± 1.60` E2E (+21.9%) | — |
| `Qwen4-35B-A3B-UD-IQ2_XS` (`12.95+11.52 GB`) | Strata `--mtp 3` (`41/41` VRAM, `11.911 GiB`, accept `45.1%`, `2.37 tok/step`) | `3,089.02` (+11.9%) | `2,092.29` (-29.0%) | `180.30 ± 12.03` avg / `185.55` med (+54.2% / 1.54×, med 1.59×) | — |
| `Qwen4-35B-A3B-UD-IQ2_XS` (`12.95+11.52 GB`) | `llama.cpp b13714` (Vulkan) | `2,759.94 ± 39.73` | `2,946.92 ± 9.70` | `116.93 ± 0.14` | — |
| `Qwen2.5-VL-7B-Instruct-Q4_K_M` (`+mmproj-F16`) | Strata (`28/28` VRAM, `4.292 GiB`) | `4,221.39` (+71.3%) | `3,976.75` (+18.3%) | `118.79 ± 0.17` (+3.1%) | — |
| `Qwen2.5-VL-7B-Instruct-Q4_K_M` (`+mmproj-F16`) | `llama.cpp b13714` (Vulkan) | `2,464.40 ± 559.79` | `3,362.14 ± 4.39` | `115.23 ± 4.09` | — |
| `Phi-4-mini-instruct-Q4_K_M` | Strata (`32/32` VRAM, `2.816 GiB`) | `7,533.94` (+8.1%) | `6,957.43` (+6.9%) | `189.98` (+1.8%) | — |
| `Phi-4-mini-instruct-Q4_K_M` | `llama.cpp b13714` (Vulkan) | `6,970.20 ± 107.70` | `6,507.57 ± 4.41` | `186.54 ± 0.94` | — |

### `v0.3.0` Muse Glimmer 1.5 30B on Linux (plain decode, no speculation)

`--max-seq 4096`, `--dp4a-ultra`, F16 KV cache, prefill `chunk=512`, all weights and the KV cache in VRAM, 128 generated tokens, median of 5 runs.

| Model | Prompt | Prefill | **Decode E2E / GPU-only** |
| :--- | :--- | ---: | ---: |
| `UD-Q4_K_XL` | 34-token prompt | `258.8 tok/s` | **`39.64 / 39.66 tok/s`** |
| `UD-Q4_K_XL` | 2131-token prompt | `1,223.5 tok/s` | **`38.61 / 38.63 tok/s`** |
| `UD-Q4_K_XL` | 34-token prompt, `--temp 0.7 --top-k 40 --top-p 0.95` | `257.9 tok/s` | **`39.23 / 39.46 tok/s`** |
| `UD-IQ3_XXS` | 34-token prompt | `224.1 tok/s` | **`45.42 / 45.44 tok/s`** |
| `UD-IQ3_XXS` | 2131-token prompt | `1,216.2 tok/s` | **`44.04 / 44.06 tok/s`** |
| `UD-IQ3_XXS` | 34-token prompt, `--temp 0.7 --top-k 40 --top-p 0.95` | `222.5 tok/s` | **`44.84 / 45.01 tok/s`** |

If other programs use so much VRAM that the KV cache has to move to system memory (GTT), decoding after the long prompt drops to about 28.3 ms/token (`UD-Q4_K_XL`) and 25.6 ms/token (`UD-IQ3_XXS`), i.e. 35 and 39 tok/s.

> **Older tables**: before `v0.3.0`, `E2E` decode numbers of dense models included the first token, which comes from the prefill. They are too high by `N/(N-1)`: 1.6 % for `tg64`, 0.8 % for 128 tokens.

### 0. `v0.2.0` Muse Glimmer 1.5 30B vs Upstream `Strata v0.2.38` (`--kv-type q8_0 --temp 0`)

| Benchmark | Mode | **Strata HRX-Loom `v0.2.0`** | Upstream `Strata v0.2.38` | vs Upstream |
| :--- | :--- | ---: | ---: | :--- |
| `MG1 4K 128 EN` | Plain | **`40.93 tok/s`** | `40.58 tok/s` | **1.01×** |
| `MG1 4K 128 JA` | Plain | `40.48 tok/s` | **`41.10 tok/s`** | 0.98× |
| `MG2 UD-Q4_K_XL 16K` | Plain (52/52 VRAM) | **`36.55 tok/s`** | `17.52 tok/s` | **2.09×** |
| `MG1 16K 128 EN` | + DFlash-2 `M=16` Tree | **`88.46 tok/s`** | `69.64 tok/s` | **1.27×** |
| `MG1 16K 256 EN` | + DFlash-2 `M=16` Tree | **`100.71 tok/s`** | `72.00 tok/s` | **1.40×** |
| `MG1 16K 128 JA` | + DFlash-2 `M=16` Tree | **`72.44 tok/s`** | `65.73 tok/s` | **1.10×** |
| `MG2 UD-Q4_K_XL 16K 128 EN` | + DFlash-2 `M=16` Tree | **`55.90 tok/s`** | `6.39 tok/s` | **8.75×** |
| `MG2 UD-Q4_K_XL 16K 128 JA` | + DFlash-2 `M=16` Tree | **`49.63 tok/s`** | — | — |
| `MG1 Prefill 512` | WMMA FP16 | **`1,336 tok/s`** | `673 tok/s` | **1.98×** |
| `MG1 Prefill 2048` | WMMA FP16 | **`1,283 tok/s`** | `987 tok/s` | **1.30×** |

### 1. Batched Prefill (RDNA4 Wave32 WMMA + FlashAttention-2, 2w+5r warm median)

| Model / Workload | **Strata HRX-Loom E2E** | **Strata HRX-Loom GPU-only** | Reference (same GPU) | Relative |
| :--- | ---: | ---: | ---: | :--- |
| `Qwen4 Q2_K_XL` `pp512` (`chunk=512, mtp=3`) | **`3,347.53 tok/s`** | **`3,890.24 tok/s`** | `RustingStrata v1.8.8`: `2,382.3` | **E2E +40.5% / GPU 1.63×** |
| `Qwen4 Q2_K_XL` `pp512` (`chunk=512, mtp=0`) | **`3,402.56 tok/s`** | **`3,860.97 tok/s`** | `RustingStrata v1.8.8`: `2,361.4` | **E2E +44.1% / GPU 1.64×** |
| `Qwen4 Q2_K_XL` `pp2048` (`chunk=1024, mtp=3`) | **`3,633.10 tok/s`** | **`4,133.79 tok/s`** | `RustingStrata v1.8.8`: `2,871.6` | **E2E +26.5% / GPU 1.44×** |
| `Qwen4 Q2_K_XL` `pp2048` (`chunk=1024, mtp=0`) | **`3,692.08 tok/s`** | **`4,204.57 tok/s`** | `RustingStrata v1.8.8`: `2,990.0` | **E2E +23.5% / GPU 1.41×** |
| `Gemma 3 4B Q4_K_M` `pp512` (`chunk=512`) | **`7,315.73 tok/s`** | **`7,675.27 tok/s`** | `llama.cpp Vulkan`: `7,432.67` | **GPU-only +242.6 tok/s** |
| `Gemma 3 4B Q4_K_M` `pp2048` (`chunk=1024`) | **`8,618.27 tok/s`** | **`9,073.97 tok/s`** | `llama.cpp Vulkan`: `7,892.03` | **E2E +9.2% / GPU 1.15×** |
| `Gemma 3 4B Q4_K_M` `pp2048` (`chunk=2048`) | **`8,822.33 tok/s`** | **`9,325.02 tok/s`** | `llama.cpp Vulkan`: `7,892.03` | **E2E +11.8% / GPU 1.18×** |
| `Gemma 3 27B Q4_K_M` `pp256` (`GTT 25L, c=64`) | **`202.51 tok/s`** | **`202.98 tok/s`** | — | **6.7× vs initial DP4A** |

### 2. Decode & Speculative Decoding (`Qwen4-35B-A3B`)

| Mode / Engine | Synthetic (`synth`) | Natural (`natural`) | Notes |
| :--- | ---: | ---: | :--- |
| **Strata HRX-Loom (`T=1`)** | — | **`146–153 tok/s`** | Non-speculative baseline across 4 quantizations |
| **Strata HRX-Loom (`MTP=3 + Suffix`)** | **`393.85 tok/s`** | **`197.04 tok/s`** | `draft_vocab=65536`, `SuffixDrafter` full hit on synth |
| **Strata HRX-Loom (`MTP=3`, `--max-seq 4096`)** | **`362.45–363.80 tok/s`** | **`225.45–227.43 tok/s`** | Optimized `moe_experts_t4.loom`, 100% greedy parity |
| `Strata v0.2.37` (reference) | `211.71 tok/s` | `146.82 tok/s` | External baseline |
| `RustingStrata v1.8.8` (reference) | `282.5 tok/s` | — | External baseline |

### 3. Meta Muse Glimmer 1.5 30B (`muse-glimmer`) (Reference: `llama.cpp Vulkan`)

| Model | Metric | **Strata HRX-Loom E2E / GPU-only** | `llama.cpp Vulkan` (ref.) | Relative |
| :--- | :--- | ---: | ---: | :--- |
| `UD-IQ3_XXS` (`12.21 GiB`, 52/52 VRAM) | `pp512` (`chunk=512`) | **`1,314.41 / 1,335.54 tok/s`** | `1,245.69 ± 29.85` | **E2E +5.5% / GPU +7.2%** |
| `UD-IQ3_XXS` (`12.21 GiB`, 52/52 VRAM) | `pp2048` (`chunk=1024`) | **`1,316.15 / 1,333.18 tok/s`** | `1,261.42 ± 0.62` | **E2E +4.3% / GPU +5.7%** |
| `UD-IQ3_XXS` (`12.21 GiB`, 52/52 VRAM) | `tg64` | **`36.58 / 36.31 tok/s`** *(`wmma=off`: `36.81 / 36.57`)* | `38.09 ± 1.70` | 96.0–96.6%, exact EN/JA parity |
| `UD-Q4_K_XL` (`14.60 GiB`, GTT 3L) | `pp512` (`chunk=256`) | **`732.95 / 739.03 tok/s`** | `614.92 ± 0.93` | **E2E +19.2% / GPU +20.2%** |
| `UD-Q4_K_XL` (`14.60 GiB`, GTT 3L) | `tg64` | **`17.42 / 17.23 tok/s`** | `8.88 ± 0.07` | **E2E 1.96×** |

### 4. Large VRAM-Overflow Models (`> 15 GiB` on 16 GB VRAM)

| Model | Size / Type | Placement | Measured Throughput | Notes |
| :--- | :--- | :--- | ---: | :--- |
| `Qwen4 Uncensored-ja-IQ3_XXS` | `24.07 GiB` (1-file PLE) | `12.87 GiB` VRAM (`40/40`) | **JA `96.34` / EN `97.83 tok/s`** | Auto embedded-PLE bypass, zero OOM |
| `Qwen4 GSQ-RCO-IQ3_S` | `15.47 GiB` (boundary MoE) | GTT 4L + `MTP=3` | **`110.82 tok/s`** | `accept=64.6%` |
| `Qwen4 UD-IQ4_XS` | `19.11 GiB` (K-quant MoE) | GTT 13L / `staging` 14L | **GTT `67.37` / `staging` `25.77 tok/s`** | Safe `T=1` fallback for `blk.40 Q5_K` |
| `Gemma 3 4B Q4_K_M` | `2.32 GiB` (Dense) | VRAM (`34/34`) | **JA `142.12` / EN `124.96 tok/s`** | 96.3% of `llama.cpp` JA, exact text match |
| `Gemma 3 27B Q4_K_M` | `15.41 GiB` (Dense) | GTT 25L / `staging` 26L | **GTT `4.26–4.85` / `staging` `3.22 tok/s`** | Zero OOM, EN/JA verified |

> **Note**: Actual throughput depends on quantization mix, prompt length, draft acceptance rate, and `--max-seq`.

---

## Supported Architectures & Quantizations

### Architectures
- **`qwen4exp`**: Qwen4-35B-A3B family (40 layers, or 41 with `blk.40` MTP, `n_embd=2048`), PLE/Engram tables, HyperConnections, GDN + QSA hybrid attention.
- **`muse-glimmer`**: Meta Muse Glimmer 1.5 30B (Gated-GQA, SWA×3+NoPE period with Normal RoPE, `post_norm_eps=1e-8`, unweighted Embedding RMSNorm `1e-5`, `logit_scale` + `softcap=20`, `inkling2` GPT-4o-style pre-tokenizer, `eot`/`eos` stop).
- **Generic Dense Transformers** ([`dense_transformer.hpp`](dense_transformer.hpp)): `gemma3`, `gemma2`, `gemma`, `llama`, `qwen2`, `qwen3`, `mistral` (SentencePiece/BPE auto-switch, Tied Embedding, SWA+Global 5:1 with Linear RoPE scaling, QK-Norm, Post-Attn/FFN Norm, GeGLU/SwiGLU, QKV Bias, Logit Softcap).
- **Added in `v0.3.0`**: `mistral3`, `granite`, `phi3`, `olmo2`, `gemma4`, `gpt-oss`, `qwen3moe`, and `qwen2vl` (plus split-shard `00001-of-NNNNN.gguf` → `00002-of-NNNNN.gguf` auto-discovery for `--ngram auto`). Real GGUF weights verified for `Qwen2.5-VL-7B-Instruct-Q4_K_M` (`qwen2vl` + `mmproj-F16`) and `Phi-4-mini-instruct-Q4_K_M` (`phi3`); the remaining architectures are verified with small synthetic GGUF files (`vocab=256`, `head_dim=64`) against a Python reference ([`tools/verify_synth_gguf.py`](tools/verify_synth_gguf.py)), **not with real model weights**.

### GGUF Quantization Matrix
| Category | Supported Types |
| :--- | :--- |
| Dense / shared weights | `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `F16`, `BF16`, `F32` |
| Routed MoE experts | `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`, `IQ4_XS`, `Q4_K`, `Q5_K` |
| PLE / Engram tables | `Q8_0` (`136 B/row`), `IQ4_NL` (`72 B/row`), auto-detected externally or embedded inside a single GGUF |
| Token embeddings (`token_embd`) | All 12 types above (overflow-safe generic CPU row decoder; Tied Embedding supported) |

---

## Portability Principles

1. **No hardcoded target constants or machine paths**: Shapes, tiles, and workgroup sizes live in `.loom` `config.def` blocks, and wave width uses `target.subgroup.size`. All build/runtime paths are resolved via environment variables or relative to the executable/script.
2. **Strict separation of generic and architecture-specific layers**: Runtime code ([`speculative_gate.hpp`](speculative_gate.hpp), [`hrx_hal_runtime.c`](hrx_hal_runtime.c), [`dense_transformer.hpp`](dense_transformer.hpp)) and 17 generic `.loom` modules target Wave32 (`gfx1201`, `gfx11-generic`) and Wave64 (`gfx942`). RDNA4 Wave32 WMMA kernels are isolated in 3 `*_gfx12.loom` files (`prefill_wmma_dense_gfx12.loom`, `prefill_wmma_moe_gfx12.loom`, `prefill_wmma_attn_gfx12.loom`) with automatic fallback to generic DP4A on non-`gfx12` targets (`54/54 PASS, skipped 6 arch-specific`).
3. **Non-destructive coexistence**: Every optimization and decode/prefill/offload mode is toggled via CLI flags or `STRATA_HRX_*` environment variables.

---

## Linux x64 Portable Release Quickstart (14 MB)

No full ROCm installation is required (Linux `x86_64`, `glibc >= 2.39` / Ubuntu 24.04+, standard kernel `amdgpu`/`KFD` driver only; standard Python 3 only when running the HTTP server).

```bash
tar xzf strata-hrx-loom-v0.3.0-linux-x64.tar.gz
cd strata-hrx-loom-v0.3.0-linux-x64
./strata --model /path/to/model.gguf --prompt "Hello" --max-tokens 128
```

No `LD_LIBRARY_PATH` or `STRATA_HRX_LOOM_BIN_DIR` environment variables are required.

---

## Build Instructions

### Prerequisites
- Clang / LLVM-MinGW (Windows) or Clang / GCC (Linux), C17 / C++20
- CMake 3.20+ and Ninja
- External HRX-Loom runtime & compiler from [ROCm/hrx-system](https://github.com/ROCm/hrx-system), pinned to **Loom v0.3.0** (other versions are untested). It is not bundled: `HRX_SYSTEM_DIR` points at its source tree (headers in `loom/binding/c/include` and `runtime/src`), `HRX_LOOM_BIN_DIR` at the folder with its built binaries (`loomc.dll` / `libloomc.so`, `iree.dll` / `libiree.so`, `loom-compile`)

### Windows (PowerShell)

```powershell
$env:HRX_SYSTEM_DIR   = "<path-to>/hrx-system"
$env:HRX_LOOM_BIN_DIR = "<path-to>/hrx-loom-bin"

cmake -S . -B build -G Ninja
cmake --build build -j 8
cmake --install build --prefix <install-dir>
```

You can also pass `-DHRX_LOOMC_INCLUDE_DIR`, `-DHRX_IREE_INCLUDE_DIR`, `-DHRX_LOOMC_DLL`, and `-DHRX_IREE_DLL` explicitly. The legacy `T=1`-only `strata_hrx_e2e` target is `OFF` by default (`-DSTRATA_HRX_BUILD_LEGACY_E2E=ON` to enable).

### Linux

```bash
export HRX_SYSTEM_DIR=/path/to/hrx-system
export HRX_LOOM_BIN_DIR=/path/to/hrx-loom-bin

cmake -S . -B build -G Ninja
cmake --build build -j "$(nproc)"

export LD_LIBRARY_PATH="$HRX_LOOM_BIN_DIR:$LD_LIBRARY_PATH"
export PATH="$HRX_LOOM_BIN_DIR:$PATH"
```

---

## CLI Usage

```powershell
$env:PATH = "<path-to>/hrx-loom-bin;$env:PATH"

./build/strata_hrx_mtp.exe `
  --model "<path-to>/model-00001-of-00002.gguf" `
  --ngram auto `
  --dp4a-ultra `
  --max-seq 4096 `
  --mtp 3 `
  --draft-vocab 65536 `
  --prefill-wmma auto `
  --offload auto `
  --prompt "Explain speculative decoding in one sentence." `
  --max-tokens 128
```

### Key CLI Flags & Environment Variables

| Flag | Environment Variable | Description |
| :--- | :--- | :--- |
| `--model <path.gguf>` | `STRATA_HRX_MODEL` | Main GGUF file (shard 1) |
| `--ngram <path\|auto>` | `STRATA_HRX_NGRAM` | PLE/Engram GGUF (`auto` searches near model or uses embedded PLE) |
| `--device <uri>` | `STRATA_HRX_DEVICE` | HAL device URI (auto-detected via `amdf-info` if omitted) |
| `--prompt <text>` / `--prompt-file <path>` | — | UTF-8 text prompt (Windows `GetCommandLineW` supported) or file |
| `--max-seq <N>` | `STRATA_HRX_MAX_SEQ` | Context limit (`256..65536`, default `4096`) |
| `--mtp <0\|3>` | — | `0` = `T=1`, `3` = `SpeculativeGate` + `blk.40` MTP speculative decode |
| `--draft-vocab <K>` | — | Sparse draft LM head vocab size (`0` = full vocab, e.g. `65536`) |
| `--mtp-hnorm <stream\|pooled>` | — | MTP hidden RMSNorm mode (default `stream`) |
| `--suffix` / `--no-suffix` | — | Toggle zero-VRAM `SuffixDrafter` hybrid lookahead (default on) |
| `--temperature` / `--temp`, `--top-p`, `--top-k`, `--seed` | — | Host nucleus sampling when `temp > 0` (`<= 0` uses fast GPU argmax/MTP) |
| `--prefill-chunk <N>` | `STRATA_HRX_PREFILL_CHUNK` | Batch prefill chunk (`0` = auto, `1` = sequential `T=1`, `2..2048`) |
| `--prefill-wmma <auto\|on\|off>` | `STRATA_HRX_PREFILL_WMMA` | RDNA4 WMMA prefill toggle (auto-falls back to DP4A on non-`gfx12`) |
| `--bench-pp <N>` / `--bench-pp-iters <K>` | `STRATA_HRX_BENCH_PP_ITERS` | Pure prefill benchmark (cold + warm median, default `K=5`) |
| `--vram-budget-mb <N>` | `STRATA_HRX_VRAM_BUDGET_MB` | VRAM budget in MiB (`0` = auto with safety margin) |
| `--offload <auto\|gtt\|staging\|none>` | `STRATA_HRX_OFFLOAD` | Overflow offloading policy (default `auto`) |
| `--serve-stdio` | — | Resident JSON-lines worker mode (`health` / `generate` / `quit`) |
| `--json-out <file.json>` | — | Output metrics, `generated_ids`, and `oracle_top5` |
| `--version` / `--help` | — | Print version (`0.3.0`) or help |

Additional tuning/debug env vars: `STRATA_HRX_KERNEL_DIR`, `STRATA_HRX_LOOM_BIN_DIR`, `STRATA_HRX_BARRIER_SCOPE=1|0` (default `1`), `STRATA_HRX_INST_PREFETCH=0..255` (gfx12: instruction prefetch limit in 128-byte units, default `255` = whole kernel), `STRATA_HRX_FAST_NORM=0|1|2` (decode norm: generic / fast / gfx12 version, default `2` on gfx12), `STRATA_HRX_PF_WS_ALIAS=0|1` (prefill scratch buffers with disjoint lifetimes share memory, default on), `STRATA_HRX_PF_CHUNK_AUTO_WS=0|1` (size the prefill chunk from the actual workspace and free VRAM, default on), `STRATA_HRX_PF_WS_MARGIN_MIB=64..2048` (VRAM kept free by that sizing, default 192), `STRATA_HRX_GPU_TOPK=0|1` (`temp > 0` with `1 <= top_k <= 128`: select the candidates on the GPU, default on; same tokens for the same seed), `STRATA_HRX_FAST_ATTN=0|1` (gfx12 decode attention with 4 tokens in flight per wave, default on for layers whose KV cache is in VRAM), `STRATA_HRX_SWA_CAP=N` (rows a sliding-window layer keeps, default window + max(prefill chunk, 512) rounded up to 64), `STRATA_HRX_SWA_KV_Q8=0|1` (8-bit KV cache for sliding-window layers only, default off; changes the output), `STRATA_HRX_READ_AHEAD=KiB` (gfx12: next weights read into L2 behind small decode kernels, default `1024`, `0` = off), `STRATA_HRX_BARRIER_MODE=2`, `STRATA_HRX_MMAP=1`, `STRATA_HRX_PROFILE=1`, `STRATA_HRX_PROFILE_T4=1`, `STRATA_HRX_PROFILE_PF=1|2`, `STRATA_HRX_DF_TREE=1|0` (default `1`), `STRATA_HRX_DF_TREE_TEMP` (default `1.0`), `STRATA_HRX_DF_TREE_MAX_BRANCH` (default `4`), `STRATA_HRX_DF_FUSE_INJ_DRAFT=1|0` (default `1`), `STRATA_HRX_EMBED_CACHE=1|0` (default `1`), `STRATA_HRX_VRAM_MARGIN_MB` (default `768` on `>=12 GiB`), `STRATA_HRX_PF_WMMA_FP8=0|1` (experimental opt-in, default `0`), `STRATA_HRX_PF_WMMA_FP8_FAST=0|1` (opt-in, default `0`), `STRATA_HRX_KV_TYPE` (supports `q4rot` for Dense & Qwen4 QSA), `STRATA_HRX_KV_FP8_PAD_BYTES` (opt-in, default `0`), `STRATA_HRX_SLRU_SLOTS=auto|<N>|0` (default `auto`), `STRATA_HRX_DV_TIER1` (opt-in `TwoTierVocabIndex`, default `0`), `STRATA_HRX_FUSED_ROUTER_MWG` (default ON on Qwen4, opt-in default OFF on Dense MoE), `STRATA_HRX_HC_UP_Q8_T4` / `STRATA_HRX_MOE_GU_Q8` / `STRATA_HRX_MOE_GU_Q8_T4` / `STRATA_HRX_SHEXP_KQ_FUSE` / `STRATA_HRX_SHEXP_IQ_FUSE` (default `1`), `STRATA_HRX_FA2_HD128_TRANSPOSED=0|1` / `STRATA_HRX_FA2_HD128_TR_1P=0|1` (opt-in, default `0`).

---

## OpenAI-Compatible API Server (`server.py`)

[`server.py`](server.py) uses **Python standard library only** (zero pip dependencies) and manages a resident `strata_hrx_mtp --serve-stdio` worker.

```powershell
$env:STRATA_HRX_MODEL        = "<path-to>/model-00001-of-00002.gguf"
$env:STRATA_HRX_NGRAM        = "auto"
$env:STRATA_HRX_LOOM_BIN_DIR = "<path-to>/hrx-loom-bin"

python server.py --port 8088 --alias my-local-model --mtp 3 --draft-vocab 65536 --auto-unload 600
```

### Endpoints
| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health status (`status`, `service`, `model`, `arch`, `unloaded`, `max_context`, `waiting`; returns `200` when unloaded, `503` if crashed) |
| `POST` | `/api/unload` | Immediately stop worker subprocess and free VRAM/RAM (`{"status":"ok","unloaded":true}`) |
| `GET` | `/v1/models`, `/v1/models/<id>` | Loaded model metadata (`404` on ID mismatch) |
| `POST` | `/v1/completions` | Text completion (`stream: true/false`) |
| `POST` | `/v1/chat/completions` | Chat completion (`stream: true/false`, auto template, `tools`/`tool_calls`, `reasoning_effort`, `reasoning_content`) |
| `POST` | `/v1/messages` | Lightweight Anthropic Messages API adapter (non-stream & SSE) |

### Server Highlights
- **Auto chat templates**: Detects `qwen` (`<|im_start|>`), `gemma` (`<start_of_turn>` with `system` merge), `llama3` (`<|start_header_id|>`), and `muse` (`<|begin_of_text|><|start|>role<|message|>...<|eot|>`) from engine `ready.arch` (`--chat-template` override available).
- **Reasoning separation**: Splits `<think>...</think>` and `muse-glimmer` `to=self` channels into `reasoning_content` for both JSON and SSE responses (`--raw-think` disables separation).
- **Tool calling & `reasoning_effort`**: Supports OpenAI `tools`/`tool_choice`/`role: "tool"` and extracts `message.tool_calls` (with `finish_reason: "tool_calls"`), plus `reasoning_effort: "off"` fast-answer prefixing on Qwen models.
- **Prefix Cache**: Commit-synchronized raw-text prefix cache (`done.prefix_cached`) + bounded SHA-256 history LRU (`--no-chat-prefix-cache` to disable). Verified 4-turn consecutive HIT on Qwen4 (`TTFT 4,298 → 226.6 ms`, **19.0×**) and Turn 2 HIT on Muse Glimmer (`TTFT 3,239 → 109.4 ms`, **29.6×**).
- **Lifecycle & security**: `--alias` (`STRATA_HRX_ALIAS`), `--auto-unload <sec>` (`STRATA_HRX_AUTO_UNLOAD`) with transparent reload on next request, `--api-key` (`STRATA_HRX_API_KEY`) Bearer auth on `/v1/*`, `--max-body-bytes` (`413`), strict input validation (`400`), crash detection + auto-respawn, and `timings` output (`predicted_per_second`, `prompt_per_second`, `prefix_cached`).

---

## Verification Gate & Offline Tests

```bash
# Offline unit tests (no GPU, models, or loom-compile required)
python -m py_compile server.py verify_gate.py
python server.py --self-test
python verify_gate.py --self-test

# Multi-target Loom compile gate (CPU only, all 20 .loom files)
export STRATA_HRX_LOOM_BIN_DIR=/path/to/hrx-loom-bin
python verify_gate.py --compile-only

# Full manifest-driven verification (compile + logits health + T=1 vs MTP parity + perf)
python verify_gate.py --manifest models.json --max-seq 4096 --mtp 3 --draft-vocab 65536 --out-md results/gate.md
```

`tests/test_offline_core.cpp` validates `SpeculativeGate` truncation, `SuffixDrafter`, JSON unescaping, `SentencePieceTokenizer`, 12-type row decoding, prefill chunk policies, `qwen2vl` routing, and split-shard `00002-of-NNNNN.gguf` auto-detection (run automatically in [CI](.github/workflows/ci.yml)).

Latest `v0.3.0` verification results (RX 9070 XT `gfx1201`):
- Offline unit tests (`tests/test_offline_core.cpp`): **53/53 PASS**
- GPU synthetic regression (`tools/verify_synth_gguf.py`): **40/40 PASS**
- Real GGUF VLM smoke (`Qwen2.5-VL-7B-Instruct-Q4_K_M` + `mmproj-F16`): CLI (`0 B` VRAM retained after ViT encode) and OpenAI-compatible HTTP server (`tools/strata_vlm_server.py` `/v1/chat/completions`, HTTP `200`) passed.

---

## Known Limitations
- **Non-linear RoPE scaling**: `rope_freqs.weight` (Llama 3.1+) is now loaded and applied as frequency divisors without LongRoPE `mscale` inflation. `rope.scaling.type == "llama3"` without `rope_freqs.weight` falls back to unscaled RoPE with a warning (Gemma 3 `linear` scaling is fully supported).
- **Qwen4 automatic `T=1` fallbacks**: Models where `blk.40.nextn.eh_proj.weight` is not `Q4_K` (e.g., `UD-IQ4_XS` with `Q5_K`) or `blk.0..39.hc_*_down_inject.weight` is not `Q8_0` (e.g., `Uncensored-ja-IQ3_XXS`) automatically fall back to `T=1` decode for safety.
- **Prefix Cache branching**: Persistent multi-slot LRU (`--prefix-slots N`, `--prefix-cache-dir`) supports Longest Common Prefix (LCP) partial restore across RAM and `.hrxkv` disk snapshots on Dense models. Once a sliding-window layer has wrapped, a prefix can only be reused while the window before it is still in the cache; otherwise the prompt is processed from the start.
- **Platform verification**: CMake supports Linux and Windows. Real-hardware verification is primarily on RX 9070 XT (`gfx1201`, 16 GB). Strix Halo (`gfx1151`) and other targets are untested on real hardware (community testing welcome).
- **`Qwen4-35B-A3B` `pp2048` prefill**: Currently ~27.7% slower than `llama.cpp` Vulkan on `pp2048` (`2,130.10` vs `2,946.92 tok/s` with `--mtp 0`); targeted for optimization in `v0.3.1+`.
- **Linux portable binary requirement**: Requires `glibc >= 2.39` (Ubuntu 24.04+).
- **Real Gemma 4 models**: `gemma-4-E2B-it-Q4_K_M` (`head_dim=512`, per-layer `feed_forward_length`, `shared_kv_layers=20`, PLE, `rope_freqs.weight`) is now verified on RX 9070 XT with `f32`/`f16`/`q8_0`/`q4_0` KV (`267.83 E2E / 270.54 GPU tok/s` on `f16` KV). Larger Gemma 4 variants (e.g., 26B/31B) remain untested.
- **Chat templates of the `v0.3.0` architectures**: the template is selected automatically from the model, which has not been checked with real weights.
- **Unknown command-line flags** emit a `[WARN]` message to `stderr` and are ignored; check the spelling if an option seems to have no effect.
- **Ryzen systems with an integrated GPU**: automatic selection can pick the wrong device. Pass `--device` (or `STRATA_HRX_DEVICE`) explicitly.
- **Sampling path**: `temperature > 0` samples on the host on the `T=1` path; dense models with `1 <= top_k <= 128` select the candidates on the GPU first (`temperature <= 0` uses fast GPU argmax / MTP=3).

---

## Contributing, Contact & License

- [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · [RELEASE_NOTES_v0.1.0.md](RELEASE_NOTES_v0.1.0.md)
- **Contact**: For bug reports, feature requests, or questions, please open an issue or discussion in this repository. For private inquiries, please reach out via the GitHub profile ([github.com/kiriforge](https://github.com/kiriforge)).
- Licensed under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream credits (`ROCm/hrx-system`, `ggml-org/llama.cpp`, `Niko1221/Strata`, `RustingStudio/RustingStrata`).
