# Strata HRX-Loom `v0.3.1` Release Notes

> **Release**: `v0.3.1` (2026-12-28, built from `dev/v0.3.1` @ `e8f6756` — AMD Radeon RX 9070 XT `gfx1201`, Linux & Windows).

## Highlights
- **No Full ROCm Installation Required (~14 MB Portable Archives)**:
  - **Linux x64 (`14.5 MB` / `13.8 MiB`)**: stock Linux `amdgpu`/`KFD` driver only (`glibc >= 2.39`, Ubuntu 24.04+), `RUNPATH=$ORIGIN`.
  - **Windows x64 (`14.3 MB` / `13.6 MiB`)**: AMD Adrenalin driver + VC++ Redistributable only; bundles `loomc.dll`, `iree.dll`, `amdf-info.exe`, `libc++.dll`, and `libunwind.dll`.
- **Wave 9 & Default-ON RDNA 4 (`gfx1201`) Prefill / Decode Optimizations**:
  - **FP8 Streaming Unpack prefill** (`STRATA_HRX_PF_STREAM_UNPACK=1`, `STRATA_HRX_SU_SB=1`, `STRATA_HRX_SU_FAST_AUX=1`, `STRATA_HRX_PF_IO_MULTI=1`, default ON on `gfx12`): `4×4` WMMA `K=128` 2× unrolled static double-buffered NMajor kernels. Disable lossy FP8 streaming unpack with `STRATA_HRX_PF_STREAM_UNPACK=0`. Mutually exclusive with `STRATA_HRX_PF_WMMA_FP8=1` / `STRATA_HRX_PF_WMMA_I8=1`.
  - **Short-Prompt Lossless F16 Auto-Fallback** (`STRATA_HRX_SU_MIN_M`, default `128`): chunks smaller than `STRATA_HRX_SU_MIN_M` automatically dispatch lossless `PF-DENSE-FULL-F16` across both `prefill_tokens` (including `--dflash`) and `prefill_embeddings`, preserving short-prompt greedy parity while keeping long-prompt FP8 throughput.
  - **Qwen4 `nib`-style FP8 MoE prefill** (`STRATA_HRX_PF_MOE_FP8=1`, default ON on `gfx12`) and split `@pq_gdn_conv_silu` + `@pq_gdn_conv_state_save` (eliminating cross-WG WAR races on `conv_st`).
  - **Decode & KV / Offload Upgrades**: `dn_postnorm_res_q8_1` 1-roundtrip, `gemv_q6_k_dp4a_4row_pipe2`, GTT+VRAM hybrid cache (`GTT-HYB` with zero-sync GPU `slot_map[256]`, `93.8%` hot-expert hit rate on `Qwen4-35B-A3B-UD-IQ4_XS`), FWHT-128 rotated `Q4_0` KV (`--kv-type q4rot`), `FP8` KV, `QSA Split-KV`, `GQA Q_TILE=2`, and `SLRU` multi-slot staging (`STRATA_HRX_SLRU_SLOTS=auto`).
  - **Speculative Decoding & Multimodal**: `DFlash-2` tree speculative decoding, `blk.40` MTP `T=4` zero-snapshot verification, optional `STRATA_HRX_MTP_SHORTLIST=1`, and Zero-VRAM-Steal Vision (`mmproj`) + OpenAI-compatible HTTP server (`tools/strata_vlm_server.py`).
- **Pre-Release Safety, Portability & Hygiene Fixes (`7c5c9eb`, `6496885`)**:
  - Fixed `dflash_drafter.hpp` `emit_lm_tail` self-move UB that dropped Q8 LM head dispatch when `DRAFT_DP4A=1` / `WMMA_I8=1`.
  - Added `IREE_HAL_BUFFER_USAGE_TRANSFER` for `dispatch_queue_has_transfer` pools, monotonic `now_us()`, clamped `STRATA_HRX_POLL_US` / `STRATA_HRX_KCACHE_MAX_MB`, `io_pending` failure preservation, and executable-relative portable `loomc`/`iree` cache fingerprinting (`hrx_hal_runtime.c`).
  - Hardened `hrx_kernel_cache.h` stale `.tmp` cleanup (300 s age check), per-thread sequence names, and POSIX `O_EXCL|O_NOFOLLOW`.
  - Accounted streaming-unpack scratch VRAM in `calc_pf_workspace_bytes_per_tok()`, moved `mf8_moe_down_*` `index.assume` inside `%a_valid`, hardened `vision_mmproj.hpp` GGUF bounds checks, bumped version to `0.3.1` across CMake/`server.py`/CLI, and added `Threads::Threads` + `LICENSE`/`THIRD_PARTY_NOTICES.md`/`tools/strata_vlm_server.py` to CMake `install()`.
  - Updated `THIRD_PARTY_NOTICES.md` with verified Apache-2.0 / MIT attributions and bundled `licenses/9070XT-Qwen4-35B-A3B-EXL3-LICENSE.txt`.

## Verification Gates
- **Register Spill Audit (`tools/check_spills.py --fail-on-spill`)**: **92/92 `.loom` files, 939/939 kernels PASS** (`0` spills/scratch, `0` ELF `.note` mismatches).
- **Multi-Target Compile Gate (`verify_gate.py --compile-only`)**: **168/168 PASS** (`amdgpu:gfx1201`, `amdgpu:gfx11-generic`, `amdgpu:gfx942`).
- **Offline C++ Suites**: **4/4 PASS** (`test_offline_core`, `test_adaptive_spec`, `test_slru_moe_cache`, `test_mtp_shortlist`).
- **Python Self-Tests & Hygiene**: `server.py --self-test` PASS (`0.3.1`), `tools/bench_v031_regression.py --self-test` PASS, `hygiene-guard` pattern check **0 hits**.

## Same-Machine Linux Benchmarks (RX 9070 XT 16 GB, Ubuntu 24.04.5 LTS Native, Zero Spill)
- **Hardware**: Ryzen 7 9700X, Radeon RX 9070 XT (`gfx1201`, 16,304 MiB, 640 GB/s), Ubuntu 24.04.5 LTS, Mesa `25.2.8`, TheRock ROCm `7.14.0a20260612` (user-space).
- **Baselines**: `llama.cpp b13714 (26d4e0308)` ROCm 7.14 (`ROCR_VISIBLE_DEVICES=0 llama-bench -dev ROCm0 -ngl 999 -ctk f16 -ctv f16 -fa 1 -r 3`) and Vulkan/RADV (`-dev Vulkan0 -ngl 999 -ctk f16 -ctv f16 -fa 1 -r 3`).
- **Strata `v0.3.1` (`e8f6756`)**: `--max-seq 4096 --kv-type f16 --temp 0 --no-oracle` (`offloaded=0.000 GiB`, `kv_gtt_mib=0.0` verified on all 7 models; `tg128` is wall-clock E2E tok/s).

| Model | `pp2048` Strata | `pp2048` ROCm 7.14 | `pp2048` Vulkan | `tg128` Strata (E2E) | `tg128` ROCm 7.14 | `tg128` Vulkan |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Muse-Glimmer-1.5-30B-UD-IQ3_XXS` | `1,412.2` | `1,384.7` (+2.0%) | `921.4` (+53.3%) | `45.35 ± 0.19` | `35.66` (+27.2%) | `40.29` (+12.6%) |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` | `1,871.7` | `1,325.9` (+41.2%) | `924.0` (+102.6%) | `39.72 ± 0.08` | `34.27` (+15.9%) | `35.97` (+10.4%) |
| `Qwen4-35B-A3B-UD-IQ2_XS` (`mtp0`) | `4,376.0` | `3,136.2` (+39.5%) | `2,746.2` (+59.3%) | `143.75` (med `143.51`) | `69.76` (+106.1%) | `106.57` (+34.9%) |
| `Qwen4-35B-A3B-UD-IQ2_XS` (`mtp3`, 43.6% acc) | `4,274.0` | `3,136.2` (+36.3%) | `2,746.2` (+55.6%) | `167.52 ± 1.22` | `69.76` (+140.1%) | `106.57` (+57.2%) |
| `gemma-4-E2B-it-Q4_K_M` | `24,090.2` | `14,048.2` (+71.5%) | `13,682.2` (+76.1%) | `267.35 ± 6.81` | `146.76` (+82.2%) | `214.77` (+24.5%) |
| `olmo-2-1124-7B-instruct-Q4_K_M` | `6,582.6` | `3,451.5` (+90.7%) | `3,329.4` (+97.7%) | `129.77 ± 0.11` | `105.29` (+23.3%) | `113.37` (+14.5%) |
| `Qwen2.5-VL-7B-Instruct-Q4_K_M` | `6,219.1` | `4,174.2` (+49.0%) | `3,356.6` (+85.3%) | `127.95 ± 0.39` | `111.90` (+14.3%) | `114.38` (+11.9%) |
| `Phi-4-mini-instruct-Q4_K_M` | `10,567.8` | `8,038.8` (+31.5%) | `6,470.2` (+63.3%) | `216.98 ± 0.21` | `163.02` (+33.1%) | `179.29` (+21.0%) |

*Notes*: `Qwen4-35B-A3B` `tg128` was measured in warm steady-state (Host PLE `0.02–0.08 ms`) after pre-warming the `11.5 GB` split-shard ngram table in OS page cache. `GTT-HYB` (`Qwen4-35B-A3B-UD-IQ4_XS` on 16 GB VRAM) hits `93.8%` hot-expert VRAM hit rate at `111.8 t/s E2E` (`125.3 t/s GPU`). At 8K context on `Qwen3-30B-A3B`, `FP8` KV (`161.3 t/s`) outperforms `F16` KV (`155.8 t/s`) while halving KV footprint.

## Quickstart

**Linux x64** (`glibc >= 2.39`):
```bash
tar xzf strata-hrx-loom-v0.3.1-linux-x64.tar.gz
cd strata-hrx-loom-v0.3.1-linux-x64
./strata --model /path/to/model.gguf --prompt "Hello" --max-tokens 128
```

**Windows x64**:
```powershell
Expand-Archive strata-hrx-loom-v0.3.1-windows-x64.zip -DestinationPath .
cd strata-hrx-loom-v0.3.1-windows-x64
.\strata.bat --model C:\path\to\model.gguf --prompt "Hello" --max-tokens 128
```

## Checksums (`SHA256SUMS.txt`)
- `strata-hrx-loom-v0.3.1-linux-x64.tar.gz`: `2e75a86c49f100e9da7596d059ae0523f8adb52b522b133ee7c2bfd021467421`
- `strata-hrx-loom-v0.3.1-windows-x64.zip`: `9e8e5bf7a45beea43cacab9ac395885caec9091f4bdb3cbcca2804921f76c14b`

## Known Limitations
- Primary real-hardware verification is on AMD Radeon RX 9070 XT (`gfx1201`, 16 GB). Strix Halo (`gfx1151`) and RDNA 3 (`gfx1100`) are untested on real hardware (tester feedback welcome).
- See `docs/V032_ROADMAP.md` for deferred `v0.3.2` items (including clean-room rewrite of `kernels/qwen4_mtp_shortlist_gfx12.loom`).
