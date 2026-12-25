# Strata HRX-Loom `v0.3.0` Release Notes (Draft)

> **Status**: Feature-complete on `feat/v0.3.0-quant-ext` (local staging; publish after `v0.2.1`).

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
- These architectures are verified with small synthetic GGUF files (vocab=256, head_dim=64), not with real model weights.
- Real Gemma 4 models (head_dim=512) do not work with the F16 or 8-bit KV cache on RDNA4: use --kv-type f32 (not tested on real weights).
- **Zero-VRAM-Steal Multimodal Vision (`mmproj`)**:
  - Streams ViT layers on AMD GPU without stealing resident LLM KV/weight VRAM, caching projected embeddings in host RAM (`VisionEmbedCache`).
  - Supports **CLIP**, **SigLIP**, **SigLIP-2** (RMSNorm + input projection), and **Qwen2.5-VL** (2D RoPE + SwiGLU + 2×2 spatial merge).
  - Supports `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, and `Q6_K` `mmproj` weights.
  - Supports dynamic non-square resolution (`--image-max-pixels`) with 2D bilinear `pos_embd` interpolation, multi-image `<image>` / `<|image_pad|>` / `<start_of_image>` interleaving, and zero-dependency decoding for **8-bit & 16-bit PNG**, **Baseline JPEG (with EXIF Orientation 1–8 auto-rotation)**, **24/32-bit BMP**, **PPM P6**, `data:image/...;base64,...`, and `file://` URIs (including `%XX` UTF-8 paths).
- **Zero-Dependency OpenAI-Compatible Multimodal HTTP Server (`tools/strata_vlm_server.py`)**:
  - Exposes `GET /health`, `GET /v1/models`, `GET /v1/models/<id>`, `POST /v1/chat/completions` (non-streaming & OpenAI SDK SSE streaming), and `POST /v1/completions`.
  - Auto-detects native chat templates & stop sequences (`chatml`, `gemma`, `mistral`, `llama3`, `generic`), with optional Bearer auth (`--api-key`) and remote `http(s)://` image fetching (`--allow-remote-images`).

## Verification Matrix (RX 9070 XT `gfx1201`)
- **Offline Core Unit Suite (`test_offline_core`)**: **52/52 PASS** (0 build warnings).
- **GPU Verification Suite (`tools/verify_synth_gguf.py --wmma-modes on,off --prefill-chunk 64`)**: **40/40 PASS** across the synthetic GGUF models (WMMA on/off) + dynamic resolution (`48×32` Qwen2.5-VL & SigLIP-2), `--serve-stdio` multi-image cache, and live OpenAI HTTP multimodal server checks.
