# Strata HRX-Loom `v0.3.0` Release Notes

> **Status**: Release candidate verified on `dev/v0.3.1` (RX 9070 XT `gfx1201`, Linux & Windows).

## Highlights
- **Quantization Extensions**: Added native `Q4_0`, `IQ4_NL`, and `Q3_K` dequantization/GEMV kernels alongside existing `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` support.
- **7 New Model Architectures**: Verified with synthetic GGUF files on AMD Radeon RX 9070 XT (`gfx1201`, WMMA on & off) against FP32 reference implementations (`Cos >= 0.9993`, Top-1 exact match):
  - **Mistral 3** (YaRN RoPE scaling)
  - **IBM Granite** (embedding/residual/logit scaling)
  - **Phi-3** (LongRoPE + fused QKV/gate-up)
  - **OLMo 2** (post-norm + QK-Norm)
  - **Gemma 4** (pRoPE + Per-Layer Embeddings / PLE)
  - **Qwen3-MoE** (Top-K sparse router + expert FFN)
  - **GPT-OSS** (MoE router + OpenAI SwiGLU variant)
  - **Qwen2.5-VL (`qwen2vl`)**: Architecture routing and NeoX RoPE support, plus `--ngram auto` split-shard `00001-of-NNNNN.gguf` → `00002-of-NNNNN.gguf` auto-detection.
- `Qwen2.5-VL-7B-Instruct-Q4_K_M` (`qwen2vl` + `mmproj-F16`) and `Phi-4-mini-instruct-Q4_K_M` (`phi3`) are verified with real GGUF weights. The remaining new architectures are verified with small synthetic GGUF files (`vocab=256`, `head_dim=64`), not with real model weights.
- Real Gemma 4 models (head_dim=512) do not work with the F16 or 8-bit KV cache on RDNA4: use --kv-type f32 (not tested on real weights).
- **Zero-VRAM-Steal Multimodal Vision (`mmproj`)**:
  - Streams ViT layers on AMD GPU without stealing resident LLM KV/weight VRAM, caching projected embeddings in host RAM (`VisionEmbedCache`).
  - Supports **CLIP**, **SigLIP**, **SigLIP-2** (RMSNorm + input projection), and **Qwen2.5-VL** (2D RoPE + SwiGLU + 2×2 spatial merge).
  - Supports `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, and `Q6_K` `mmproj` weights.
  - Supports dynamic non-square resolution (`--image-max-pixels`) with 2D bilinear `pos_embd` interpolation, multi-image `<image>` / `<|image_pad|>` / `<start_of_image>` interleaving, and zero-dependency decoding for **8-bit & 16-bit PNG**, **Baseline JPEG (with EXIF Orientation 1–8 auto-rotation)**, **24/32-bit BMP**, **PPM P6**, `data:image/...;base64,...`, and `file://` URIs (including `%XX` UTF-8 paths).
- **Zero-Dependency OpenAI-Compatible Multimodal HTTP Server (`tools/strata_vlm_server.py`)**:
  - Exposes `GET /health`, `GET /v1/models`, `GET /v1/models/<id>`, `POST /v1/chat/completions` (non-streaming & OpenAI SDK SSE streaming), and `POST /v1/completions`.
  - Auto-detects native chat templates & stop sequences (`chatml`, `gemma`, `mistral`, `llama3`, `generic`), with optional Bearer auth (`--api-key`) and remote `http(s)://` image fetching (`--allow-remote-images`).

## Linux x64 Portable Package (`14 MB`)
No full ROCm installation is required (`x86_64`, `glibc >= 2.39` / Ubuntu 24.04+, standard kernel `amdgpu`/`KFD` driver only; standard Python 3 only when running the HTTP server). Binary `RUNPATH` is `[$ORIGIN]` only with zero build-machine paths embedded.

```bash
tar xzf strata-hrx-loom-v0.3.0-linux-x64.tar.gz
cd strata-hrx-loom-v0.3.0-linux-x64
./strata --model /path/to/model.gguf --prompt "Hello" --max-tokens 128
```

## Verification Matrix (RX 9070 XT `gfx1201`)
- **Offline Core Unit Suite (`tests/test_offline_core.cpp`)**: **53/53 PASS** (includes `qwen2vl` arch routing and split-shard `00002-of-NNNNN.gguf` auto-detection).
- **GPU Verification Suite (`tools/verify_synth_gguf.py --wmma-modes on,off --prefill-chunk 64`)**: **40/40 PASS** across the synthetic GGUF models (WMMA on/off) + dynamic resolution (`48×32` Qwen2.5-VL & SigLIP-2), `--serve-stdio` multi-image cache, and live OpenAI HTTP multimodal server checks.
- **Real GGUF VLM Smoke (`Qwen2.5-VL-7B-Instruct-Q4_K_M` + `mmproj-F16`)**: CLI (`0 B` VRAM retained after ViT encode) and OpenAI-compatible HTTP server (`tools/strata_vlm_server.py` `/v1/chat/completions`, HTTP `200`) passed.

## Linux A/B Benchmark vs `llama.cpp b13714` (Vulkan/RADV)
- **Environment**: Ubuntu 24.04.5 LTS (Kernel `7.0.0-56-generic`), Ryzen 7 9700X, Radeon RX 9070 XT (`gfx1201`, 16,304 MiB), Mesa `25.2.8`, `hrx-loom 0.3.0`
- **Conditions**: `llama.cpp b13714` (`26d4e0308`) `-dev Vulkan0 -ngl 999 -ctk f16 -ctv f16 -fa 1 -r 3` / Strata F16 KV, FA ON, greedy, `n=3` (`llama-bench -n 128` uses `n_prompt=0, n_depth=0`; Strata `tg128` is measured after a 37–40 tok prompt).
- **Effective bandwidth basis**: 1-step weights excluding `token_embd` (`Muse-Glimmer-1.5-30B Q4_K_XL`: `14.917 GB` / total `15.673 GB`; `IQ3_XXS`: `12.355 GB` / total `13.111 GB`). Nominal `640 GB/s`, measured 5s sustained ceiling `633.2 GB/s`.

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

## Known Limitations
- Primary real-hardware verification is on RX 9070 XT (`gfx1201`, 16 GB). Strix Halo (`gfx1151`) and other targets are untested (community testing welcome).
- `Qwen4-35B-A3B` `pp2048` is currently ~27.7% slower than `llama.cpp` Vulkan (planned for `v0.3.1+`).
- The Linux portable binary requires `glibc >= 2.39` (Ubuntu 24.04+).
