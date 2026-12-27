# Strata HRX-Loom v0.3.2 Roadmap / Backlog

Items deferred from `v0.3.1` to keep the release minimal, verified, and clean.

## 1. Clean-Room Rewrite of Ported Shortlist Kernel
- Replace `kernels/qwen4_mtp_shortlist_gfx12.loom` (currently ported from `hibobmaster/9070XT-Qwen4-35B-A3B-EXL3`, Apache-2.0) with an original HRX-Loom implementation written from scratch based on the high-level 1-bit sign shortlist algorithm and `mtp_shortlist.hpp` spec.
- Once replaced and parity/performance-verified on RX 9070 XT (`gfx1201`), remove the ported Apache-2.0 entry from `THIRD_PARTY_NOTICES.md` (or update it to reflect the new status).

## 2. Prefill / DFlash Residual Robustness Items (from v0.3.1 Audit)
- **`--offload staging` + `--prefill-chunk >= 128` short-chunk F16 fallback**: extend `STRATA_HRX_SU_MIN_M` fallback to `pf_prefix_cmd` / `pf_staging_layer_cmds` when `pf_max_m >= 128` (default staging chunk is `64`, unaffected in `v0.3.1`).
- **`--serve-stdio` + `--dflash` `gpu_exact_hit` KV sync tracking**: track `bool df_kv_synced` across turns so switching from `temperature > 0` to `temperature == 0` or passing through `max_v <= 1` `forward_token` triggers full drafter KV re-injection (lossless in `v0.3.1`; affects draft acceptance rate only).
- **Short-chunk fallback on Qwen4 `mf8` FP8 MoE prefill**: verify `n_p < 128` parity across Qwen4 checkpoints and add a `MIN_M` guard if needed.
- **Additional offline regression tests** (`tests/`):
  - `is_stream_unpack_ok()` / `STRATA_HRX_SU_MIN_M` / `calc_pf_workspace_bytes_per_tok()` SU VRAM accounting
  - `STRATA_HRX_GQA_QTILE=2` and `dn_postnorm_res_q8_1` dispatch guards
  - `mtp_shortlist.hpp` `dequant_row_q5_k` / `dequant_row_q6_k` and `build_shortlist_index()` integration test
  - `draft_vocab_map.hpp` boundary cases (`bilingual` / `prefix` / file load / invalid IDs)
  - `SuffixDrafter` SAM reset and capacity-cap fallback

## 3. Repository Hygiene & Documentation Follow-Ups
- Add `.gitattributes` (`* text=auto eol=lf`) and normalize the 17 existing CRLF/mixed files (`vision_mmproj.hpp`, `tests/test_offline_core.cpp`, 15 `kernels/*.loom`) in a dedicated formatting-only commit.
- Full `README.md` / `README.ja.md` synchronization covering Wave 2–9 features, default-ON env toggles, and updated `v0.3.1` Linux + Windows benchmark tables.
