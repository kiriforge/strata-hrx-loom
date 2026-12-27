#!/usr/bin/env python3
"""Strata HRX-Loom v0.3.1 performance regression benchmark runner.

Runs real-GPU prefill (--bench-pp) and decode (tg128) throughput measurements
using build/strata_hrx_mtp with --json-out, compares kernel disk cache OFF vs
WARM steady-state decode speed, and optionally measures DFlash if a drafter
GGUF is present. Uses only Python stdlib and subprocess.run(..., env=...) so it
is compatible with restricted Linux watcher environments.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


DEFAULT_PROMPT = (
    "Explain the key architectural differences between dense transformers and "
    "Mixture-of-Experts models in detail, focusing on memory bandwidth, "
    "KV cache scaling, and GPU kernel dispatch overhead."
)

PREFERRED_MODELS = (
    "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf",
)


def discover_gguf_models(models_dir: Path) -> list[Path]:
    """Return sorted list of .gguf files under models_dir (up to depth 2)."""
    if not models_dir.is_dir():
        return []
    found: list[Path] = []
    for p in sorted(models_dir.rglob("*.gguf")):
        if p.is_file():
            found.append(p)
    return found


def select_target_and_dflash(
    models: list[Path],
    explicit_model: str | None,
    explicit_dflash: str | None,
    explicit_model_name: str | None = None,
) -> tuple[Path | None, Path | None]:
    """Select target model and optional DFlash drafter GGUF."""
    target: Path | None = Path(explicit_model).expanduser() if explicit_model else None
    dflash: Path | None = Path(explicit_dflash).expanduser() if explicit_dflash else None

    if target is None and explicit_model_name:
        eligible = [
            m for m in models
            if "dflash" not in m.name.lower()
            and "mmproj" not in m.name.lower()
            and "draft" not in m.name.lower()
        ]
        by_name = {m.name: m for m in eligible}
        if explicit_model_name in by_name:
            target = by_name[explicit_model_name]
        else:
            matches = [m for m in eligible if explicit_model_name.lower() in m.name.lower()]
            if len(matches) == 1:
                target = matches[0]
            elif len(matches) > 1:
                names = ", ".join(m.name for m in matches)
                raise ValueError(f"Ambiguous --model-name '{explicit_model_name}'; matches: {names}")
            else:
                avail = ", ".join(m.name for m in eligible) or "(none)"
                raise ValueError(f"No model matching --model-name '{explicit_model_name}'; available: {avail}")

    if target is None:
        by_name = {m.name: m for m in models}
        for pref in PREFERRED_MODELS:
            if pref in by_name:
                target = by_name[pref]
                break
        if target is None:
            candidates = [
                m for m in models
                if "dflash" not in m.name.lower()
                and "mmproj" not in m.name.lower()
                and "draft" not in m.name.lower()
            ]
            if candidates:
                target = candidates[0]

    if dflash is None:
        for m in models:
            lname = m.name.lower()
            if "dflash" in lname and (target is None or m != target):
                dflash = m
                break

    return target, dflash


def parse_bench_pp_line(stdout: str) -> dict[str, Any]:
    """Parse [BENCH-PP] summary line from strata_hrx_mtp stdout."""
    m = re.search(
        r"\[BENCH-PP\]\s+pp=(\d+)\s+chunk=(\d+)\s+prefill_ms=([0-9.]+)\s+"
        r"pp_tps=([0-9.]+)\s+\(gpu_ms=([0-9.]+)\s+gpu_tps=([0-9.]+)",
        stdout,
    )
    if not m:
        return {}
    res: dict[str, Any] = {
        "pp_tokens": int(m.group(1)),
        "prefill_chunk": int(m.group(2)),
        "prefill_ms": float(m.group(3)),
        "pp_tps": float(m.group(4)),
        "pp_gpu_ms": float(m.group(5)),
        "pp_gpu_tps": float(m.group(6)),
    }
    m_cold = re.search(r"cold_ms=([0-9.]+)\s+cold_gpu_ms=([0-9.]+)\s+iters=(\d+)", stdout)
    if m_cold:
        res["cold_ms"] = float(m_cold.group(1))
        res["cold_gpu_ms"] = float(m_cold.group(2))
        res["iters"] = int(m_cold.group(3))
    return res


def summarize_decode_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate median/min/max across multiple decode runs."""
    if not runs:
        return {}

    def _stats(key: str) -> dict[str, float]:
        vals = [float(r[key]) for r in runs if key in r and r[key] is not None]
        if not vals:
            return {}
        return {
            "median": round(statistics.median(vals), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
        }

    out: dict[str, Any] = {
        "runs": len(runs),
        "decode_steps": runs[-1].get("decode_steps", 0),
        "e2e_tps": _stats("e2e_tps"),
        "gpu_only_tps": _stats("gpu_only_tps"),
        "mean_gpu_ms": _stats("mean_gpu_ms"),
        "pp_tps": _stats("pp_tps"),
        "wall_s": _stats("wall_s"),
        "vram_gib": runs[-1].get("vram_gib"),
        "kv_type": runs[-1].get("kv_type"),
        "kv_vram_mib": runs[-1].get("kv_vram_mib"),
        "kv_gtt_mib": runs[-1].get("kv_gtt_mib"),
    }
    if any(r.get("dflash_enabled") for r in runs):
        out["dflash_enabled"] = True
        out["dflash_mean_accept"] = _stats("dflash_mean_accept")
        out["dflash_accept_rate"] = _stats("dflash_accept_rate")
    return out


def build_cmd(
    exe: Path,
    model: Path,
    extra_args: list[str],
    json_path: Path,
) -> list[str]:
    """Build strata_hrx_mtp CLI command line using explicit --model and --json-out."""
    return [str(exe), "--model", str(model), *extra_args, "--json-out", str(json_path)]


def run_single(
    exe: Path,
    model: Path,
    extra_args: list[str],
    env_overrides: dict[str, str] | None = None,
    timeout_s: int = 300,
) -> tuple[int, dict[str, Any], str, str, float]:
    """Run strata_hrx_mtp once and return (rc, parsed_json, stdout, stderr, wall_s)."""
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)

    with tempfile.NamedTemporaryFile(prefix="strata_bench_", suffix=".json", delete=False) as tf:
        json_path = Path(tf.name)

    cmd = build_cmd(exe, model, extra_args, json_path)
    t0 = time.perf_counter()
    try:
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            wall_s = time.perf_counter() - t0
            return 124, {"wall_s": round(wall_s, 3)}, "", f"Timed out after {timeout_s}s", wall_s
        wall_s = time.perf_counter() - t0
        data: dict[str, Any] = {}
        if json_path.is_file() and json_path.stat().st_size > 0:
            try:
                data = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                data = {}
        data["wall_s"] = round(wall_s, 3)
        return proc.returncode, data, proc.stdout, proc.stderr, wall_s
    finally:
        try:
            json_path.unlink(missing_ok=True)
        except OSError:
            pass


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render concise Markdown summary tables for RESULT.md."""
    lines: list[str] = []
    lines.append(f"## Performance Regression Benchmark (`{report.get('git_head', 'unknown')}`)")
    lines.append(f"- Model: `{report.get('model_name', 'N/A')}`")
    lines.append(f"- Flags: `{' '.join(report.get('base_flags', []))}`")
    lines.append(f"- Discovered GGUFs in `{report.get('models_dir', '')}`: {len(report.get('discovered_models', []))}")
    for m in report.get("discovered_models", []):
        lines.append(f"  - `{m}`")
    lines.append("")

    pp = report.get("prefill_bench", {})
    if pp:
        lines.append("### Prefill Throughput (`--bench-pp`)")
        lines.append("| Metric | Value |")
        lines.append("| :--- | ---: |")
        lines.append(f"| Prompt tokens (`pp`) | {pp.get('pp_tokens', 'N/A')} |")
        lines.append(f"| Prefill chunk | {pp.get('prefill_chunk', 'N/A')} |")
        lines.append(f"| Warm E2E Prefill | {pp.get('pp_tps', 'N/A')} tok/s ({pp.get('prefill_ms', 'N/A')} ms) |")
        lines.append(f"| Warm GPU-only Prefill | {pp.get('pp_gpu_tps', 'N/A')} tok/s ({pp.get('pp_gpu_ms', 'N/A')} ms) |")
        if "cold_ms" in pp:
            lines.append(f"| Cold Prefill | {pp.get('cold_ms')} ms (GPU {pp.get('cold_gpu_ms')} ms) |")
        lines.append("")

    dec = report.get("decode_warm_summary", {})
    if dec:
        e2e = dec.get("e2e_tps", {})
        gpu = dec.get("gpu_only_tps", {})
        gms = dec.get("mean_gpu_ms", {})
        wall = dec.get("wall_s", {})
        lines.append(f"### Decode Throughput (`tg{report.get('max_tokens', 128)}`, warm cache, {dec.get('runs', 0)} runs)")
        lines.append("| Metric | Median | Min | Max |")
        lines.append("| :--- | ---: | ---: | ---: |")
        lines.append(f"| E2E Decode (tok/s) | {e2e.get('median', 'N/A')} | {e2e.get('min', 'N/A')} | {e2e.get('max', 'N/A')} |")
        lines.append(f"| GPU-only Decode (tok/s) | {gpu.get('median', 'N/A')} | {gpu.get('min', 'N/A')} | {gpu.get('max', 'N/A')} |")
        lines.append(f"| Mean GPU latency (ms/tok) | {gms.get('median', 'N/A')} | {gms.get('min', 'N/A')} | {gms.get('max', 'N/A')} |")
        lines.append(f"| Process wall time (s) | {wall.get('median', 'N/A')} | {wall.get('min', 'N/A')} | {wall.get('max', 'N/A')} |")
        if dec.get("vram_gib") is not None:
            extra_kv = ""
            if dec.get("kv_type") is not None:
                extra_kv = f", KV: `{dec.get('kv_type')}` (VRAM `{dec.get('kv_vram_mib')}` MiB / GTT `{dec.get('kv_gtt_mib')}` MiB)"
            lines.append(f"- Resident VRAM: `{dec.get('vram_gib')}` GiB, Decode steps: `{dec.get('decode_steps')}`{extra_kv}")
        lines.append("")

    cmp_cache = report.get("cache_off_vs_warm", {})
    if cmp_cache:
        off = cmp_cache.get("cache_off", {})
        warm = cmp_cache.get("cache_warm", {})
        lines.append("### Kernel Disk Cache OFF vs WARM (`tg128`)")
        lines.append("| Condition | Wall time (s) | E2E Decode (tok/s) | GPU-only (tok/s) | Mean GPU (ms/tok) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        lines.append(
            f"| Cache OFF (`STRATA_HRX_KERNEL_CACHE_DIR=off`) | {off.get('wall_s', 'N/A')} | "
            f"{off.get('e2e_tps', 'N/A')} | {off.get('gpu_only_tps', 'N/A')} | {off.get('mean_gpu_ms', 'N/A')} |"
        )
        lines.append(
            f"| Cache WARM (default cache) | {warm.get('wall_s', 'N/A')} | "
            f"{warm.get('e2e_tps', 'N/A')} | {warm.get('gpu_only_tps', 'N/A')} | {warm.get('mean_gpu_ms', 'N/A')} |"
        )
        lines.append("")

    df = report.get("dflash_summary")
    if df:
        lines.append(f"### DFlash Speculative Decode (`{report.get('dflash_name', 'N/A')}`)")
        if df.get("status") == "ok":
            e2e = df.get("e2e_tps", {})
            acc = df.get("dflash_accept_rate", {})
            mlen = df.get("dflash_mean_accept", {})
            lines.append("| Metric | Median | Min | Max |")
            lines.append("| :--- | ---: | ---: | ---: |")
            lines.append(f"| E2E Decode (tok/s) | {e2e.get('median', 'N/A')} | {e2e.get('min', 'N/A')} | {e2e.get('max', 'N/A')} |")
            lines.append(f"| Accept rate (%) | {acc.get('median', 'N/A')} | {acc.get('min', 'N/A')} | {acc.get('max', 'N/A')} |")
            lines.append(f"| Mean accept len | {mlen.get('median', 'N/A')} | {mlen.get('min', 'N/A')} | {mlen.get('max', 'N/A')} |")
        else:
            lines.append(f"- Skipped / incompatible: `{df.get('reason', 'unknown')}`")
        lines.append("")

    return "\n".join(lines)


def run_self_test() -> int:
    """Offline unit test for parsers and summary aggregation (no GPU/model required)."""
    sample_stdout = (
        "[BENCH-PP] pp=512 chunk=128 prefill_ms=142.50 pp_tps=3592.98 "
        "(gpu_ms=138.10 gpu_tps=3707.46) cold_ms=160.00 cold_gpu_ms=155.20 iters=5\n"
    )
    pp = parse_bench_pp_line(sample_stdout)
    assert pp["pp_tokens"] == 512, pp
    assert pp["prefill_chunk"] == 128, pp
    assert abs(pp["pp_tps"] - 3592.98) < 1e-6, pp
    assert pp["iters"] == 5, pp

    runs = [
        {"decode_steps": 128, "e2e_tps": 91.2, "gpu_only_tps": 94.5, "mean_gpu_ms": 10.58, "pp_tps": 1200.0, "wall_s": 5.1, "vram_gib": 12.4},
        {"decode_steps": 128, "e2e_tps": 92.8, "gpu_only_tps": 96.1, "mean_gpu_ms": 10.41, "pp_tps": 1210.0, "wall_s": 4.9, "vram_gib": 12.4},
        {"decode_steps": 128, "e2e_tps": 92.0, "gpu_only_tps": 95.3, "mean_gpu_ms": 10.49, "pp_tps": 1205.0, "wall_s": 5.0, "vram_gib": 12.4},
    ]
    agg = summarize_decode_runs(runs)
    assert agg["e2e_tps"]["median"] == 92.0, agg
    assert agg["gpu_only_tps"]["min"] == 94.5, agg
    assert agg["gpu_only_tps"]["max"] == 96.1, agg

    md = format_markdown_report({
        "git_head": "b30bdd9",
        "model_name": "synthetic.gguf",
        "base_flags": ["--dp4a-ultra", "--max-seq", "4096"],
        "models_dir": "/tmp/models",
        "discovered_models": ["synthetic.gguf"],
        "max_tokens": 128,
        "prefill_bench": pp,
        "decode_warm_summary": agg,
        "cache_off_vs_warm": {"cache_off": runs[0], "cache_warm": runs[1]},
    })
    assert "3592.98" in md and "92.0" in md, md
    exe_p = Path("build/strata_hrx_mtp")
    mdl_p = Path("/models/test.gguf")
    out_p = Path("/tmp/out.json")
    cmd = build_cmd(exe_p, mdl_p, ["--dp4a-ultra"], out_p)
    assert cmd[:3] == [str(exe_p), "--model", str(mdl_p)], cmd
    assert cmd[-2:] == ["--json-out", str(out_p)], cmd
    sel_t, _ = select_target_and_dflash(
        [Path("/m/A-IQ3_XXS.gguf"), Path("/m/B-Q4_K_XL.gguf")],
        None,
        None,
        "Q4_K_XL",
    )
    assert sel_t == Path("/m/B-Q4_K_XL.gguf"), sel_t
    try:
        select_target_and_dflash([Path("/m/A-IQ3_XXS.gguf")], None, None, "NONEXISTENT")
        raise AssertionError("Expected ValueError for unmatched --model-name")
    except ValueError as exc:
        assert "No model matching" in str(exc), exc
    try:
        select_target_and_dflash([Path("/m/A-Q4.gguf"), Path("/m/B-Q4.gguf")], None, None, "Q4")
        raise AssertionError("Expected ValueError for ambiguous --model-name")
    except ValueError as exc:
        assert "Ambiguous" in str(exc), exc
    print("BENCH_V031_REGRESSION SELF-TEST PASS")
    return 0


def get_git_head() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return r.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description="Strata HRX-Loom v0.3.1 performance regression benchmark")
    ap.add_argument("--self-test", action="store_true", help="Run offline parser/report self-test and exit")
    ap.add_argument("--exe", default="build/strata_hrx_mtp", help="Path to strata_hrx_mtp binary")
    ap.add_argument("--models-dir", default=str(Path.home() / "models"), help="Directory containing GGUF models")
    ap.add_argument("--model", default=None, help="Explicit target GGUF model path")
    ap.add_argument("--model-name", default=None, help="Select target GGUF by filename (or substring) inside --models-dir")
    ap.add_argument("--dflash", default=None, help="Explicit DFlash drafter GGUF path")
    ap.add_argument("--max-seq", type=int, default=4096, help="Context capacity (--max-seq)")
    ap.add_argument("--bench-pp", type=int, default=512, help="Prefill benchmark token count")
    ap.add_argument("--bench-pp-iters", type=int, default=5, help="Warm median iterations for --bench-pp")
    ap.add_argument("--max-tokens", type=int, default=128, help="Decode tokens per run (tgN)")
    ap.add_argument("--runs", type=int, default=3, help="Measured warm decode runs")
    ap.add_argument("--report-json", default=None, help="Optional path to write full JSON report")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    exe = Path(args.exe)
    if not exe.is_file():
        print(f"ERROR: executable not found: {exe}", file=sys.stderr)
        return 2

    models_dir = Path(args.models_dir).expanduser()
    discovered = discover_gguf_models(models_dir)
    try:
        target, dflash = select_target_and_dflash(discovered, args.model, args.dflash, args.model_name)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if target is None or not target.is_file():
        print(f"ERROR: no target GGUF model found under {models_dir}", file=sys.stderr)
        return 2

    base_flags = ["--dp4a-ultra", "--max-seq", str(args.max_seq)]
    report: dict[str, Any] = {
        "git_head": get_git_head(),
        "exe": str(exe),
        "models_dir": str(models_dir),
        "discovered_models": [m.name for m in discovered],
        "model_path": str(target),
        "model_name": target.name,
        "dflash_path": str(dflash) if dflash else None,
        "dflash_name": dflash.name if dflash else None,
        "base_flags": base_flags,
        "max_tokens": args.max_tokens,
    }

    # 1. Warmup run (populates default kernel disk cache + stabilizes clocks)
    rc, _, _, err, _ = run_single(
        exe,
        target,
        [*base_flags, "--max-tokens", "16", "--prompt", DEFAULT_PROMPT],
    )
    if rc != 0:
        print(f"ERROR: warmup run failed (rc={rc}):\n{err}", file=sys.stderr)
        return 1

    # 2. Prefill benchmark (--bench-pp)
    rc, pp_json, pp_out, pp_err, pp_wall = run_single(
        exe,
        target,
        [
            *base_flags,
            "--bench-pp", str(args.bench_pp),
            "--bench-pp-iters", str(args.bench_pp_iters),
            "--max-tokens", "1",
        ],
    )
    if rc != 0:
        print(f"ERROR: prefill benchmark failed (rc={rc}):\n{pp_err}", file=sys.stderr)
        return 1
    pp_parsed = parse_bench_pp_line(pp_out)
    if not pp_parsed:
        pp_parsed = {
            "pp_tokens": pp_json.get("pp_tokens", args.bench_pp),
            "prefill_chunk": pp_json.get("prefill_chunk"),
            "prefill_ms": pp_json.get("pp_ms"),
            "pp_tps": pp_json.get("pp_tps"),
            "pp_gpu_ms": pp_json.get("pp_gpu_ms"),
            "pp_gpu_tps": pp_json.get("pp_gpu_tps"),
        }
    pp_parsed["wall_s"] = round(pp_wall, 3)
    report["prefill_bench"] = pp_parsed

    # 3. Measured warm decode runs (tg128 x N)
    warm_runs: list[dict[str, Any]] = []
    for i in range(max(1, args.runs)):
        rc, djson, _, derr, _ = run_single(
            exe,
            target,
            [*base_flags, "--max-tokens", str(args.max_tokens), "--prompt", DEFAULT_PROMPT],
        )
        if rc != 0:
            print(f"ERROR: warm decode run {i + 1} failed (rc={rc}):\n{derr}", file=sys.stderr)
            return 1
        warm_runs.append(djson)
    report["decode_warm_runs"] = warm_runs
    report["decode_warm_summary"] = summarize_decode_runs(warm_runs)

    # 4. Kernel disk cache OFF vs WARM comparison (1 run with cache=off)
    rc, off_json, _, off_err, _ = run_single(
        exe,
        target,
        [*base_flags, "--max-tokens", str(args.max_tokens), "--prompt", DEFAULT_PROMPT],
        env_overrides={"STRATA_HRX_KERNEL_CACHE_DIR": "off"},
    )
    if rc != 0:
        print(f"ERROR: cache-off decode run failed (rc={rc}):\n{off_err}", file=sys.stderr)
        return 1
    report["cache_off_vs_warm"] = {
        "cache_off": off_json,
        "cache_warm": warm_runs[-1],
    }

    # 5. Optional DFlash run if a drafter GGUF was discovered
    if dflash is not None and dflash.is_file():
        df_runs: list[dict[str, Any]] = []
        df_fail_reason = ""
        for _ in range(max(1, args.runs)):
            rc, df_json, _, df_err, _ = run_single(
                exe,
                target,
                [
                    *base_flags,
                    "--dflash", str(dflash),
                    "--max-tokens", str(args.max_tokens),
                    "--prompt", DEFAULT_PROMPT,
                ],
            )
            if rc != 0 or not df_json.get("dflash_enabled"):
                df_fail_reason = (df_err.strip().splitlines()[-1] if df_err.strip() else f"rc={rc}, dflash_enabled={df_json.get('dflash_enabled')}")
                break
            df_runs.append(df_json)
        if df_runs and not df_fail_reason:
            df_sum = summarize_decode_runs(df_runs)
            df_sum["status"] = "ok"
            report["dflash_summary"] = df_sum
        else:
            report["dflash_summary"] = {"status": "skipped", "reason": df_fail_reason}

    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(format_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
