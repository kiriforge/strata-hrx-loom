# Changelog

All notable changes to Strata HRX-Loom are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.1] - Unreleased

### Added
- Per-layer `feed_forward_length` GGUF array metadata (`meta_n_ff_per_layer` / `DenseConfig::layer_n_ff(l)`), enabling real Gemma 4 models with heterogeneous FFN widths (e.g., `gemma-4-E2B-it`: 15 layers `6144`, 20 layers `12288`).
- `DT-MoE` (`kernels/dense_moe_ops.loom`) DP4A expert kernels for `IQ2_XXS` (`16`), `IQ2_XS` (`17`), `IQ3_XXS` (`18`), `IQ3_S` (`21`), `IQ2_S` (`22`), `IQ4_XS` (`23`), and `MXFP4` (`39`, `17 B / 32`, E8M0 shared exponent + integer `kvalues_mxfp4` table); `GGML_MXFP4 = 39` tensor sizing and `gpt-oss` `post_attention_norm.weight` → `ffn_norm` pre-norm mapping.
- Real-weight RX 9070 XT verification (7/7 architectures PASS): `Qwen3-30B-A3B-UD-IQ2_XXS` (`qwen3moe`, `48/48` VRAM `9.671 GiB`, 6 mixed IQ types, `76.47 E2E / 76.84 GPU tok/s`), `gpt-oss-20b-Q4_K_M` (`MXFP4`, `24/24` VRAM `10.507 GiB`, `41.29 E2E / 41.54 GPU tok/s`), `gemma-4-E2B-it-Q4_K_M` (`f32`/`f16`/`q8_0`/`q4_0` KV, `275.35 E2E / 278.53 GPU tok/s` on `f16` KV), `Ministral-3-3B-Instruct-2512-Q4_K_M` (`mistral3`, `223.27 E2E / 224.05 GPU tok/s`), `Llama-3.2-1B-Instruct-Q4_K_M` (`rope_freqs.weight`, `553.31 tok/s`), `granite-3.3-8b-instruct-Q4_K_M` (`104.33 tok/s`), and `olmo-2-1124-7B-instruct-Q4_K_M` (`120.12 tok/s`).
- `rope_freqs.weight` (Llama 3.1+) frequency divisor loading and application without LongRoPE `mscale` inflation (offline unit test added).
- Wave32 `f16` / `q8_0` / `q4_0` KV decode attention kernels (`@dt_gqa_attn_{f16,q8,q4}kv{,_split}`) extended from 8 to 16 slots/lane to support `head_dim=512` (Gemma 4; compile-verified on `gfx1201`).
- QSA Wave32 WMMA FlashAttention-2 prefill kernels for `f16` and `q8_0` KV (`@wmma_fa2_qsa_causal_f16_f16kv` branchless direct helpers and `@wmma_fa2_qsa_causal_f16_q8kv`).
- FWHT-128 rotated `Q4_0` KV cache & FP8 WMMA fast kernels (`b621498`): `kernels/dense_kv_q4rot.loom` and `kernels/prefill_wmma_attn_hd512_q4rot_gfx12.loom` (`--kv-type q4rot`), 16 KiB XOR-swizzled `kernels/prefill_wmma_fp8_fast_gfx12.loom` with `/448` fix (opt-in `STRATA_HRX_PF_WMMA_FP8_FAST=1`, default OFF), and `adaptive_spec_controller.hpp` (unit tests in `tests/test_adaptive_spec.cpp`).
- Qwen4 QSA `--kv-type q4rot`, `TwoTierVocabIndex`, and SLRU MoE cache (`3567a4e`): `kernels/qwen4_kv_q4rot.loom` (`max_seq=8192`: KV VRAM `160.0 → 45.0 MiB`, **-71.9%**, T=1 GPU `162.98 → 165.56 t/s`), `TwoTierVocabIndex` wiring in `strata_hrx_mtp.cpp` (opt-in `STRATA_HRX_DV_TIER1`, default OFF; `Qwen4 MTP=3 t2=65536` `e2e=244.77 t/s`), and `slru_moe_cache.hpp` (`tests/test_slru_moe_cache.cpp`).
- Opt-in Dense MoE MWG fused router, non-power-of-two `KV_FP8` row padding, and transposed `head_dim=128` F16 KV FA2 (`29eb7c7`, `fa878eb`):
  - Dense MoE MWG router (`@dm_router_fused_mwg_f32` / `@dm_router_fused_bias_mwg_f32`, opt-in `STRATA_HRX_FUSED_ROUTER_MWG=1`, default OFF on Dense).
  - Non-power-of-two `KV_FP8` row padding (`STRATA_HRX_KV_FP8_PAD_BYTES`, opt-in, default `0`).
  - Transposed FA2 (`kernels/prefill_wmma_attn_hd128_transposed_gfx12.loom`): 2-pass `S^T=K·Q^T` (`@wmma_fa2_gqa_f16kv_hd128_transposed`, opt-in `STRATA_HRX_FA2_HD128_TRANSPOSED=1`, default OFF) and 1-pass `BC=16` (`@wmma_fa2_gqa_f16kv_hd128_transposed_1p`, opt-in `STRATA_HRX_FA2_HD128_TR_1P=1`, default OFF; `execution_barrier 32→4`, 4-instruction packed `v_cvt_pk_rtz_f16_f32`, `OLMo-2-7B 12k` `1.002×`).

### Changed
- Unknown CLI arguments and missing flag values now emit `[WARN]` messages to `stderr`; `--help` documents `--iq-repack`, `--prefix-slots`, `--prefix-cache-dir`, and `--debug-layers`.
- T=4 Q8 HC/MoE-GU fusions, SwiGLU Q8-only, and FA2 LDS padding/barrier reduction (`3567a4e`, `29eb7c7`): `@fused_hc_up_mix_q8_1_t4` in `kernels/qwen4_layer_ops_t4.loom` (default ON, `STRATA_HRX_HC_UP_Q8_T4`, `exact=True`), `@dm_moe_swiglu[_oai_bias]_q8_1_only` in `kernels/dense_moe_fast_gfx12.loom` (default ON; `gpt-oss-20b pp +2.4% / tg +2.5%`, `Qwen3-30B-A3B pp +0.9% / tg +2.0%`), FA2 `s_lv` (`view<32x68xf32>`) / `w_lv` (`view<16x132xf32>`) LDS padding and `my_tv` `scope(subgroup)` barrier reduction (`kernels/prefill_wmma_attn_gfx12.loom`, `kernels/prefill_wmma_attn_hd512_q4rot_gfx12.loom`), and `GU_Q8_T4 wg=256` in `kernels/moe_experts_t4.loom` (default ON, `STRATA_HRX_MOE_GU_Q8` / `STRATA_HRX_MOE_GU_Q8_T4`, `-40 disp / -40 bar`, GPU `309.83 → 311.66 t/s`).
- Qwen4 Last-CTA MWG fused router and SLRU multi-slot/auto staging (`29eb7c7`, `fa878eb`): `@fused_router_gemv_topk8_shexp_mwg_f32` in `kernels/qwen4_layer_ops_fast.loom` (default ON on Qwen4, `STRATA_HRX_FUSED_ROUTER_MWG`, `734→694 disp / 601→561 bar`, T=1 GPU `162.69 → 167.67 t/s` **+3.1%**, `exact=True`); `SLRU` `pin_slot`/`unpin_slot` + `PerLayer` `MOE_STAGING` (`SLRU=256`: `51.33 → 92.76 t/s` **1.81×**, `exact=True`) and default-enabled `auto` mode (`STRATA_HRX_SLRU_SLOTS=auto|<N>|0`, budget-capped `45.95 → 81.62 t/s` **1.78×**; `SLRU=512`: `107.25 t/s` **2.33×**).
- Qwen4 shared expert fusions (`fa878eb`, `394c71e`, `63c5b0d`):
  - T=1 `Q5_K`/`Q4_K` (`kernels/qwen4_shexp_kquant.loom`, default ON, `STRATA_HRX_SHEXP_KQ_FUSE`): `JP-UD-IQ2_S` `862→702 disp`, GPU `171.12 → 176.40 t/s` **+3.1%**.
  - T=1 `IQ3_XXS` (`kernels/qwen4_shexp_iq.loom`, default ON, `STRATA_HRX_SHEXP_IQ_FUSE`): `Uncensored-ja-IQ3_XXS` `1,136→976 disp`, GPU `169.20 → 175.47 t/s` **+3.7%**, `exact=True`.
  - T=4 `Q5_K`/`Q4_K` (`kernels/qwen4_shexp_kquant_t4.loom`, default ON, `STRATA_HRX_SHEXP_KQ_FUSE`): `JP-UD-IQ2_S MTP=3` `901→741 disp`, GPU `294.89 → 303.77 t/s` **+3.0%**.
  - T=4 `IQ3_XXS` (`kernels/qwen4_shexp_iq_t4.loom`, default ON, `STRATA_HRX_SHEXP_IQ_FUSE`): verified across 3 targets (`6/6` PASS).
  - `blk.40` draft shared expert fusion (default ON): `DRAFT-BLK40` `53→49 disp / 44→41 bar`, `exact=True`.
- **GTT+VRAM Hybrid Phase 1/2/3 (`54b8257` + current)**: zero-sync GPU `slot_map[256]` hybrid VRAM cache for offloaded K-quant MoE layers (`hrx_hal_buffer_copy_slice` / `hrx_hal_buffer_copy_slices_batch`), hot-expert atomic hit counting & promotion (`moe_hyb_count_topk`, `*_hyb_cnt`), automatic `V*` full-VRAM layer cap selection (`2 GiB` cap removed), and T=4 `verify_t4` hybrid kernels (`*_dp4a_t4_hyb_cnt` / `*_dp4a_t4_hyb`, 3-target `18/18` PASS, Occ `100%`). On RX 9070 XT (`Qwen4-35B-A3B-UD-IQ4_XS`), T=1 improved from `75.38 / 86.57` (`GTT only`) to **`102.63–104.96 E2E / 114.42–116.69 GPU t/s`** (`hit=86.8%`, `exact=True`, deterministic); `cap=27` reached `109.72 / 119.68 t/s`, and `MTP=3` reached `99.21 / 111.66 t/s`.
- **FA2 `head_dim=128` `q4rot` prefill**: new `kernels/prefill_wmma_attn_hd128_q4rot_gfx12.loom` (`VGPR=108, LDS=14208, Occ=75%, Spill=0/0`, default ON `STRATA_HRX_FA2_HD128_Q4ROT`). On `OLMo-2-7B q4rot` (2K prefill), ABBA improved `pp 858.1 → 3,776.7 t/s` (**4.40×**), `pp_gpu 896.3 → 4,206.4 t/s` (**4.69×**).
- **Qwen4 GDN 3-stage fusion & QSA `q4rot` Split-KV**:
  - New `kernels/qwen4_gdn_fused_gfx12.loom` (`@fused_gdn_delta_out_norm_gate_q8_1_f32` / `@fused_gdn_conv_delta_norm_gate_q8_1_f32`, default `STRATA_HRX_GDN_FUSED=2`, `-60 disp`, Occ `100%`, Spill `0/0`): `Qwen4-UD-IQ2_XS` T=1 GPU `170.84 → 173.91 t/s` (**+1.8%**, `exact=True`).
  - `@qsa_attn_q4rot_split` + `@qsa_split_combine_gate_q8_1_q4rot` in `kernels/qwen4_kv_q4rot.loom` (default `STRATA_HRX_QSA_Q4ROT_SPLIT=8` for `<16K` / `16` for `>=16K`, Wave32 4-token prefetch, `target.subgroup.size == 32` guarded): `Qwen4-UD-IQ2_XS` short T=1 `173.71 → 182.94 t/s` (**+5.3%**, `e2e +14.0%`, `exact=True`); **8K (`n=8,742`) `22.68 → 163.42 t/s` (7.21×)**.
- **Qwen4 T=4 Output/Argmax fusion & Host-gap reductions**:
  - New `kernels/qwen4_output_fused.loom` (`fused_hc_down_silu_only_q8_dp4a_t4`, `gemv_{q6_k,q5_k}_dp4a_argmax_s1_t4` eliminating `b_logits_t4` 7.58 MiB VRAM round-trip; default ON `STRATA_HRX_OUTPUT_FUSE`): `MTP=3` ABBA `e2e 263.55 → 265.81 (+0.9%)`, `gpu 364.90 → 367.37 (+0.7%)`, `exact=True`.
  - `hrx_hal_runtime.c`: `STRATA_HRX_HAL_FAST_UPLOAD` (default `1`, `dispatch_queue` + hybrid wait for `<=1 MiB` sync IO and `hrx_hal_sem_wait`) and write-only `hrx_hal_cmdbuf_submit_io` (`read_size == 0`). `Qwen4 MTP=3` ABBA `e2e 250.51 → 260.47 (+4.0%)`, `exact=True`.
  - `commit_t4_full_cmd` (4→1 syncs on full accept, `STRATA_HRX_MTP_FULL_FUSE`), 8-slot `emb_cache`, `compute_ple_rows_t4` (`_mm_prefetch`), and `output_hc_{down,up}` DP4A fallback fix.
- **Long-Context `Split-KV` / `GQA Q_TILE=2` / `read-ahead` / Prefill & DFlash2 & Vision**:
  - `dense_transformer.hpp`: `STRATA_HRX_FUSED_GQA_MAX_SEQ=2048` (re-enables Split-KV on long `KV_F16`) and `Q_TILE=2` shared-KV split kernels (`dt_gqa_attn_{f16,q8,fp8}kv_split_qt2`, default `STRATA_HRX_GQA_QTILE=2`, `gqa == 1` `SUBRANGE/023` clamped): `Qwen3-30B-A3B` 8K F16 `108.18 → 154.73 → 160.61 t/s` (**+48.5%**).
  - `q4rot_gqa_attn_split_fast_hd128` in `kernels/dense_kv_q4rot.loom` (default ON `STRATA_HRX_Q4ROT_FAST_SPLIT`, `in-flight 8→64`): `OLMo-2-7B` 8K `q4rot` `87.29 → 89.81 t/s` (**+2.9%**).
  - Fixed `insert_read_ahead` (1-WG fused GQA bug, `dn_res_scaled_prenorm_*`, `w_router`, `has_ple` `>=4 MiB`): `gpt-oss-20b` **`215.65 t/s (+2.3%)`**, `Qwen3-30B-A3B` **`241.79 t/s (+1.6%)`**, `Gemma-4-E2B q4rot` **`296.59 t/s (+1.7%)`** (2-row `Q8_0`/`Q5_0`/`IQ4_XS` kept opt-in default OFF after isolation A/B).
  - Prefill: `prefill_wmma_dense_gfx12.loom` `@wd_store_tile16_w32` `global_store_b128` (26 kernels / 130 call sites, 0 Occ/LDS loss), `prefill_wmma_q4k_f16out_gfx12.loom` K=64 FP16 32 KiB + 16B XOR-swizzle (barriers `16→8/blk`, `OLMo-2-7B 2K pp=3,522.5 / pp_gpu=4,404.4 t/s`), `prefill_moe_mxfp4_fp8_gfx12.loom` `bt64` 2×2 prefetch, `prefill_wmma_fp8_fast_gfx12.loom` subgroup fences `156→88/blk` + Pass 2 `b128/b64` (`OLMo-2-7B 2K pp=3,871.7` vs FP16 `3,845.7`).
  - DFlash2 & Vision: `dflash_tree_{gfx12,fp8_gfx12}.loom` `s_lv` `32x68` + `my_tv` `scope(subgroup)`, `dflash_ops.loom` `vec4` (`gx 26→7`) + `df_topk16_rows` top-4 (`LDS 2176→128 B`), `dflash_drafter.hpp` zero-alloc + `_mm_prefetch` + cached `getenv`, `vision_ops.loom` barriers `-71.4%` (`LDS 1280→8 B`).

### Fixed
- Added missing `b_qsa_part` to `is_writable` in `strata_hrx_mtp.cpp` (fixed RAW barrier omission and non-determinism on QSA `q4rot` Split-KV).
- Fixed `gqa == 1` zero-division `SUBRANGE/023` in `dense_decode_attn_gfx12.loom` (`_qt2`) and Wave64 `SUBRANGE/024` in `dense_kv_q4rot.loom` / `qwen4_kv_q4rot.loom`.
- Renamed `kernels/dense_read_ahead.loom` (`target(@rdna4_w32)`) to `kernels/dense_read_ahead_gfx12.loom` so `verify_gate.py --compile-only` skips it on non-`gfx12` targets (`101/101 PASS`, `all_passed=True`).
- `compile_pf_minbar` now matches `wmma_fa2_qsa_causal_f16*` by prefix so `BARRIER_MODE=2` tracks the output buffer hazard properly for `f16` / `q8_0` KV QSA WMMA prefill. On RX 9070 XT (`Qwen4-35B-A3B-UD-IQ2_XS`, `--mtp 0`, `pp2048`), `f16` KV improved from `1,979.26` / `2,215.49 tok/s` to `3,506.51` / `4,228.63 tok/s` (E2E **+77.2%**, GPU **1.91×**) with exact `f32` logit parity.
- Fixed missing router buffer registration in `dense_transformer.hpp` `get_ws` (`3567a4e`).

- **Wave 9 & Safety Hardening (`858577c`, `347635f`, current)**:
  - **FP8 Streaming Unpack prefill (default ON on `gfx12`)**: `kernels/prefill_wmma_stream_unpack_gfx12.loom` (`su_sb{,_f16out}` `4×4` WMMA `K=128` 2× unrolled static DB, NMajor swizzle, `su_quant_f16_to_fp8_nosum` 1-pass) and `kernels/prefill_su_fast_aux_gfx12.loom` (`STRATA_HRX_PF_STREAM_UNPACK=1`, `STRATA_HRX_SU_SB=1`, `STRATA_HRX_SU_FAST_AUX=1`, `STRATA_HRX_PF_IO_MULTI=1`). Disable lossy FP8 streaming unpack with `STRATA_HRX_PF_STREAM_UNPACK=0`; mutually exclusive with `STRATA_HRX_PF_WMMA_FP8=1` / `STRATA_HRX_PF_WMMA_I8=1`.
  - **Short-prompt lossless F16 auto-fallback (`STRATA_HRX_SU_MIN_M`, default `128`)**: chunks `< STRATA_HRX_SU_MIN_M` automatically dispatch `PF-DENSE-FULL-F16` (`s_f16.stream_unpack = 0, force_fp8 = false, force_i8 = false`) across both `prefill_tokens` (including `--dflash`) and `prefill_embeddings`, preserving short-prompt greedy parity while keeping long-prompt FP8 throughput. Set `STRATA_HRX_SU_MIN_M=0` to disable or `256` to raise the threshold.
  - **Qwen4 nib-style FP8 MoE prefill (default ON on `gfx12`)**: `kernels/prefill_moe_fp8_iq_gfx12.loom` (`STRATA_HRX_PF_MOE_FP8=1`; set `0` to disable) and token-parallel `@pq_gdn_conv_silu` paired with separate `@pq_gdn_conv_state_save` (eliminating cross-WG WAR race on `conv_st`).
  - **Wave 9 decode/prefill polish**: `dn_postnorm_res_q8_1` 1-roundtrip (`dense_decode_norm_gfx12.loom`), `gemv_q6_k_dp4a_4row_pipe2` (`dense_decode_kq_pipe_gfx12.loom`), `pd_qknorm_rope_kv_write_batch_f16` / `pd_residual_rmsnorm_add_batch` / `pd_fused_postnorm_res_prenorm_f16` (`prefill_dense_ops.loom`), `prefill_wmma_ple_gfx12.loom` DB, `prefill_wmma_attn_hd128_transposed_gfx12.loom` `SPLIT_LOOP`, `prefill_moe_wmma_gfx12.loom` `xd_s` `b128`, and opt-in `STRATA_HRX_FA2_GQA8` (default OFF).
  - **Audit fixes**: fixed `dflash_drafter.hpp` `emit_lm_tail` self-move UB that dropped Q8 LM head dispatch; added `IREE_HAL_BUFFER_USAGE_TRANSFER` for `dispatch_queue_has_transfer` pools, monotonic `now_us()`, clamped `STRATA_HRX_POLL_US` / `STRATA_HRX_KCACHE_MAX_MB`, `io_pending` failure preservation, and `hrx_hal_cmdbuf_execute` guards (`hrx_hal_runtime.c`); added mtime-based stale `.tmp` cleanup, per-thread sequence names, and POSIX `O_EXCL|O_NOFOLLOW` (`hrx_kernel_cache.h`); accounted SU workspace VRAM in `calc_pf_workspace_bytes_per_tok()`; moved `mf8_moe_down_*` `index.assume` inside `%a_valid`; resolved portable `loomc`/`iree` paths relative to the executable for cache fingerprinting; added `Threads::Threads`, `LICENSE`, `THIRD_PARTY_NOTICES.md`, and `tools/strata_vlm_server.py` to `CMakeLists.txt` `install()`.
- **Verification & Notes**:
  - Required gates PASS (`92/92` `.loom` files / `939/939` kernels after adding `@pq_gdn_conv_state_save`, 0 spills / 0 `.note` diffs; see audit verification below).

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
