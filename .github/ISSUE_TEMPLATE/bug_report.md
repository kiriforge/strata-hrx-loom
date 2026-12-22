---
name: Bug report
about: Report a crash, numerical mismatch, or unexpected behavior
title: "[Bug]: "
labels: bug
---

## Summary
A clear and concise description of the bug.

## Environment
- OS: (e.g., Windows 11 / Linux kernel version)
- GPU & Driver / Target: (e.g., AMD Radeon RX 9070 XT / `gfx1201`)
- Strata HRX-Loom version: (`strata_hrx_mtp --version`)
- HRX-Loom runtime version:

## Model & Command
- Model architecture / quantization: (e.g., `qwen4exp Q2_K_XL`, `gemma3 Q4_K_M`, `muse-glimmer UD-IQ3_XXS`)
- Exact command (sanitize any local paths):
```text
strata_hrx_mtp --model <model.gguf> --ngram auto ...
```

## Expected Behavior
What you expected to happen.

## Actual Behavior & Logs
Include relevant output, exit code, or `--json-out` fields (`oracle_top5`, `vram_gib`, etc.).

## Checklist
- [ ] Tested with `python server.py --self-test` and `python verify_gate.py --self-test`
- [ ] Removed personal paths, API keys, or local identifiers from logs
