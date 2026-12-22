# Contributing to Strata HRX-Loom

Thank you for contributing! Strata HRX-Loom is designed to be portable, clean, and reproducible across AMD GPU generations.

## Portability Principles

Please keep all pull requests aligned with these three rules:

1. **No hardcoded target constants or machine paths**: Externalize shapes, tile sizes, and workgroup sizes via `config.def` in `.loom` files and use `target.subgroup.size` for wave width. Never commit personal paths, drive letters, API keys, or GPU UUIDs.
2. **Separate generic and architecture-specific layers**: Runtime orchestration (`speculative_gate.hpp`, `hrx_hal_runtime.c`, `dense_transformer.hpp`) and generic `kernels/*.loom` must remain portable across Wave32 (`gfx1201`, `gfx11-generic`) and Wave64 (`gfx942`). Architecture-specific kernels (such as RDNA4 Wave32 WMMA) belong in `*_gfx12.loom` files with automatic fallback.
3. **Non-destructive toggles**: Keep existing fast paths intact and expose new modes via CLI flags or `STRATA_HRX_*` environment variables.

## Local Verification Checklist

Before opening a pull request, run the offline verification suite (no GPU required):

```bash
python -m py_compile server.py verify_gate.py
python server.py --self-test
python verify_gate.py --self-test
```

Build and run the C++ offline core unit tests:

```bash
g++ -std=c++20 -O2 -Wall -Wextra -I. tests/test_offline_core.cpp -o /tmp/test_offline_core
/tmp/test_offline_core
```

If you have `loom-compile` installed, also verify the multi-target compile gate:

```bash
export STRATA_HRX_LOOM_BIN_DIR=/path/to/hrx-loom-bin
python verify_gate.py --compile-only
```

For GPU kernel changes, include before/after measurements and greedy token parity results (0 mismatches) in your pull request description.

## Coding Style

- C17 / C++20 with `-Wall -Wextra -O2` and zero warnings in project files.
- `server.py` and `verify_gate.py` must stay **zero external pip dependencies** (Python standard library only).
- Source code and code comments should remain in English.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
