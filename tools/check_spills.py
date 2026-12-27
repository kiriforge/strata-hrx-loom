#!/usr/bin/env python3
"""Audit AMDGPU register spills and resource usage for Loom kernels (CPU-only).

Compiles `.loom` files with `loom-compile --format=amdgpu-hsaco --compile-report=summary`
and extracts per-kernel VGPR, SGPR, LDS (`local_memory_bytes`), scratch/private
(`private_memory_bytes`), allocation spill metrics, and occupancy.

When `llvm-readelf` is available, it also parses `NT_AMDGPU_METADATA` from the
emitted `.hsaco` to cross-check `.vgpr_count`, `.sgpr_count`,
`.group_segment_fixed_size`, and `.private_segment_fixed_size`.

Examples:
  # Audit all kernels/*.loom for gfx1201
  python tools/check_spills.py

  # Audit specific files with an explicit loom bin dir
  python tools/check_spills.py --loom-bin-dir D:\\llm\\engines\\hrx-loom-venv\\Scripts ^
      kernels/prefill_wmma_fp8_gfx12.loom kernels/prefill_wmma_attn_hd512_gfx12.loom

  # Fail CI if any kernel spills or fails to compile, saving JSON report
  python tools/check_spills.py --fail-on-spill --json-out results/spill_audit.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_KERNELS_DIR = REPO_ROOT / "kernels"
LOOM_COMPILE_NAME = "loom-compile.exe" if os.name == "nt" else "loom-compile"
NOTE_FIELD_RE = re.compile(r"^\s{4}\.(\w+):\s*(.+?)\s*$")


def resolve_loom_compile(explicit: str, loom_bin_dir: str) -> str:
    if explicit:
        p = Path(explicit)
        return str(p) if p.is_file() else ""
    candidates: list[Path] = []
    search_dirs: list[str] = []
    if loom_bin_dir:
        search_dirs.append(loom_bin_dir)
    env_dir = os.environ.get("STRATA_HRX_LOOM_BIN_DIR", "")
    if env_dir:
        search_dirs.append(env_dir)
    search_dirs.append(str(Path(sys.executable).resolve().parent))
    for d in search_dirs:
        for name in (LOOM_COMPILE_NAME, "loom-compile", "loom-compile.exe"):
            candidates.append(Path(d) / name)
    for c in candidates:
        if c.is_file():
            return str(c)
    found = shutil.which(LOOM_COMPILE_NAME) or shutil.which("loom-compile")
    return found or ""


def resolve_readelf(explicit: str) -> str:
    if explicit:
        p = Path(explicit)
        return str(p) if p.is_file() else ""
    for name in ("llvm-readelf.exe", "llvm-readelf"):
        found = shutil.which(name)
        if found:
            return found
    return ""


def should_compile_for_target(filename: str, target: str) -> bool:
    if filename.lower().endswith("_gfx12.loom"):
        return "gfx12" in target.lower()
    return True


def collect_loom_files(
    targets: list[str],
    kernels_dir: Path,
    target_arch: str,
    include_arch_mismatch: bool,
) -> tuple[list[Path], list[Path]]:
    raw: list[Path] = []
    if not targets:
        if kernels_dir.is_dir():
            raw = sorted(kernels_dir.glob("*.loom"))
    else:
        for item in targets:
            p = Path(item)
            if not p.is_absolute() and not p.exists():
                cand = REPO_ROOT / item
                if cand.exists():
                    p = cand
            if p.is_dir():
                raw.extend(sorted(p.glob("*.loom")))
            else:
                raw.append(p)

    seen: set[Path] = set()
    selected: list[Path] = []
    skipped: list[Path] = []
    for p in raw:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        if p.exists() and not include_arch_mismatch and not should_compile_for_target(p.name, target_arch):
            skipped.append(p)
            continue
        selected.append(p)
    return selected, skipped


def parse_amdgpu_notes(hsaco_path: str, readelf_bin: str) -> tuple[bool, dict[str, dict[str, int | str]]]:
    """Parse amdhsa.kernels metadata from ELF .note section via llvm-readelf."""
    if not readelf_bin:
        return False, {}
    proc = subprocess.run(
        [readelf_bin, "--notes", hsaco_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return False, {}

    kernels: dict[str, dict[str, int | str]] = {}
    cur: dict[str, int | str] = {}
    in_kernels = False
    found_section = False
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if stripped == "amdhsa.kernels:":
            in_kernels = True
            found_section = True
            continue
        if not in_kernels:
            continue
        if line.startswith("  - "):
            if "name" in cur:
                kernels[str(cur["name"])] = cur
            cur = {}
        m = NOTE_FIELD_RE.match(line)
        if m:
            key, val = m.group(1), m.group(2)
            if key in (
                "vgpr_count",
                "sgpr_count",
                "group_segment_fixed_size",
                "private_segment_fixed_size",
                "wavefront_size",
                "max_flat_workgroup_size",
            ):
                try:
                    cur[key] = int(val, 0)
                except ValueError:
                    cur[key] = val
            elif key == "name":
                cur[key] = val
        elif stripped == "...":
            break
    if "name" in cur:
        kernels[str(cur["name"])] = cur
    return found_section, kernels


def format_rel_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def compile_and_audit_one(
    loom_path: Path,
    idx: int,
    tmp_dir: str,
    loom_compile: str,
    target: str,
    readelf_bin: str,
    verify_notes: bool,
) -> dict[str, Any]:
    rel = format_rel_path(loom_path)
    if not loom_path.is_file():
        return {
            "file": rel,
            "ok": False,
            "ms": 0.0,
            "error": f"File not found: {loom_path}",
            "kernels": [],
            "note_verified": False,
        }

    prefix = os.path.join(tmp_dir, f"{idx:04d}_{loom_path.stem}")
    hsaco = f"{prefix}.hsaco"
    report_path = f"{prefix}.report.json"

    cmd = [
        loom_compile,
        str(loom_path),
        f"--target={target}",
        "--format=amdgpu-hsaco",
        f"--output={hsaco}",
        "--compile-report=summary",
        f"--compile-report-output={report_path}",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return {
            "file": rel,
            "ok": False,
            "ms": round(ms, 1),
            "error": err[:500] if err else f"exit code {proc.returncode}",
            "kernels": [],
            "note_verified": False,
        }

    try:
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    except Exception as exc:  # noqa: BLE001
        return {
            "file": rel,
            "ok": False,
            "ms": round(ms, 1),
            "error": f"Failed to parse compile report JSON: {exc}",
            "kernels": [],
            "note_verified": False,
        }

    note_verified = False
    notes: dict[str, dict[str, int | str]] = {}
    if verify_notes and readelf_bin and os.path.isfile(hsaco):
        note_verified, notes = parse_amdgpu_notes(hsaco, readelf_bin)

    rows = (report.get("entries") or {}).get("rows") or []
    kernels: list[dict[str, Any]] = []
    for r in rows:
        name = str(r.get("function") or "")
        tr = r.get("target_resources") or {}
        vec_final = ((tr.get("vector") or {}).get("final") or {}).get("register_count")
        sca_final = ((tr.get("scalar") or {}).get("final") or {}).get("register_count")
        vec_peak = ((tr.get("vector") or {}).get("scheduled_pressure") or {}).get("peak_live_units")
        lds = r.get("local_memory_bytes")
        priv = r.get("private_memory_bytes")
        spill_count = r.get("allocation_spill_count") or 0
        spill_plan_count = r.get("allocation_spill_plan_count") or 0
        spill_storage_bytes = r.get("allocation_materialized_spill_storage_bytes") or 0
        spill_store_count = r.get("allocation_materialized_spill_store_count") or 0
        spill_store_bytes = r.get("allocation_materialized_spill_store_bytes") or 0
        reload_count = r.get("allocation_materialized_reload_count") or 0
        reload_bytes = r.get("allocation_materialized_reload_bytes") or 0
        occ = tr.get("occupancy_percent")
        resident_waves = tr.get("resident_subgroups_per_simd")
        max_waves = tr.get("max_subgroups_per_simd")
        lim = tr.get("limiting_resource")
        code_bytes = r.get("code_byte_count")
        insn_count = r.get("instruction_count")

        note = notes.get(name) if note_verified else None
        note_diffs: list[str] = []
        scratch_bytes: int | None = priv if isinstance(priv, int) else None
        if note:
            n_vgpr = note.get("vgpr_count")
            n_sgpr = note.get("sgpr_count")
            n_lds = note.get("group_segment_fixed_size")
            n_priv = note.get("private_segment_fixed_size")
            if isinstance(n_priv, int):
                scratch_bytes = max(scratch_bytes or 0, n_priv)
            if isinstance(n_vgpr, int) and vec_final != n_vgpr:
                note_diffs.append(f"vgpr:{vec_final}!={n_vgpr}")
            if isinstance(n_sgpr, int) and sca_final != n_sgpr:
                note_diffs.append(f"sgpr:{sca_final}!={n_sgpr}")
            if isinstance(n_lds, int) and lds != n_lds:
                note_diffs.append(f"lds:{lds}!={n_lds}")
            if isinstance(n_priv, int) and priv != n_priv:
                note_diffs.append(f"scratch:{priv}!={n_priv}")

        has_spill = bool(
            (isinstance(priv, int) and priv > 0)
            or (isinstance(scratch_bytes, int) and scratch_bytes > 0)
            or spill_count > 0
            or spill_storage_bytes > 0
            or spill_store_count > 0
            or reload_count > 0
        )

        kernels.append(
            {
                "file": rel,
                "kernel": name,
                "vgpr": vec_final,
                "vgpr_peak_live": vec_peak,
                "sgpr": sca_final,
                "lds_bytes": lds,
                "private_bytes": priv,
                "scratch_segment_size": note.get("private_segment_fixed_size") if note else priv,
                "spill_count": spill_count,
                "spill_plan_count": spill_plan_count,
                "spill_storage_bytes": spill_storage_bytes,
                "spill_store_count": spill_store_count,
                "spill_store_bytes": spill_store_bytes,
                "reload_count": reload_count,
                "reload_bytes": reload_bytes,
                "has_spill": has_spill,
                "occupancy_percent": occ,
                "resident_waves": resident_waves,
                "max_waves": max_waves,
                "limiting_resource": lim,
                "code_bytes": code_bytes,
                "instruction_count": insn_count,
                "note_diffs": note_diffs,
            }
        )

    return {
        "file": rel,
        "ok": True,
        "ms": round(ms, 1),
        "error": "",
        "kernels": kernels,
        "note_verified": note_verified,
    }


def _num(v: Any) -> int:
    return v if isinstance(v, int) else -1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Audit Loom kernels for AMDGPU register spills and resource usage (CPU-only)."
    )
    ap.add_argument(
        "paths",
        nargs="*",
        help="Optional .loom files or directories (default: kernels/*.loom).",
    )
    ap.add_argument(
        "--kernels-dir",
        type=Path,
        default=DEFAULT_KERNELS_DIR,
        help="Default directory scanned when no positional paths are given (default: kernels).",
    )
    ap.add_argument(
        "--target",
        default="amdgpu:gfx1201",
        help="Compilation target in family:selector form (default: amdgpu:gfx1201).",
    )
    ap.add_argument(
        "--loom-compile",
        default="",
        help="Explicit path to loom-compile(.exe).",
    )
    ap.add_argument(
        "--loom-bin-dir",
        default="",
        help="Directory containing loom-compile(.exe) (overrides STRATA_HRX_LOOM_BIN_DIR).",
    )
    ap.add_argument(
        "--readelf",
        default="",
        help="Explicit path to llvm-readelf(.exe) for AMDGPU .note cross-check.",
    )
    ap.add_argument(
        "--no-verify-notes",
        action="store_true",
        help="Skip ELF .note cross-check even if llvm-readelf is available.",
    )
    ap.add_argument(
        "--include-arch-mismatch",
        action="store_true",
        help="Do not skip *_gfx12.loom files when compiling for non-gfx12 targets.",
    )
    ap.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Parallel compile workers (default: min(8, cpu_count)).",
    )
    ap.add_argument(
        "--warn-vgpr",
        type=int,
        default=128,
        help="Flag kernels with VGPR >= threshold (default: 128).",
    )
    ap.add_argument(
        "--warn-lds",
        type=int,
        default=16384,
        help="Flag kernels with LDS >= threshold bytes (default: 16384).",
    )
    ap.add_argument(
        "--only-spills",
        action="store_true",
        help="Print only kernels with spills/scratch > 0.",
    )
    ap.add_argument(
        "--only-flagged",
        action="store_true",
        help="Print only kernels with spills, high VGPR, high LDS, or note mismatch.",
    )
    ap.add_argument(
        "--sort",
        choices=("file", "vgpr", "lds", "scratch", "occ"),
        default="file",
        help="Row sort order (default: file).",
    )
    ap.add_argument(
        "--json-out",
        default="",
        help="Write full structured JSON report to this path.",
    )
    ap.add_argument(
        "--fail-on-spill",
        action="store_true",
        help="Exit with code 1 if any kernel spills or has scratch_segment_size > 0.",
    )
    ap.add_argument(
        "--fail-on-note-diff",
        action="store_true",
        help="Exit with code 1 if compile-report disagrees with ELF .note metadata.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    loom_compile = resolve_loom_compile(args.loom_compile, args.loom_bin_dir)
    if not loom_compile:
        print(
            f"ERROR: {LOOM_COMPILE_NAME} not found. Pass --loom-compile / --loom-bin-dir, "
            "set STRATA_HRX_LOOM_BIN_DIR, or add it to PATH.",
            file=sys.stderr,
        )
        return 2

    readelf_bin = "" if args.no_verify_notes else resolve_readelf(args.readelf)
    verify_notes = bool(readelf_bin)

    files, skipped = collect_loom_files(
        args.paths, args.kernels_dir, args.target, args.include_arch_mismatch
    )
    if not files:
        print("ERROR: No .loom files matched.", file=sys.stderr)
        return 2

    jobs = max(1, min(args.jobs, len(files)))
    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="loom_spill_audit_") as tmp_dir:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = [
                pool.submit(
                    compile_and_audit_one,
                    lf,
                    i,
                    tmp_dir,
                    loom_compile,
                    args.target,
                    readelf_bin,
                    verify_notes,
                )
                for i, lf in enumerate(files)
            ]
            for fut in futs:
                results.append(fut.result())
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    failed_files = [r for r in results if not r["ok"]]
    all_kernels: list[dict[str, Any]] = []
    for r in results:
        all_kernels.extend(r["kernels"])

    for k in all_kernels:
        flags: list[str] = []
        if k["has_spill"]:
            flags.append("SPILL")
        if isinstance(k["vgpr"], int) and k["vgpr"] >= args.warn_vgpr:
            flags.append(f"VGPR>={args.warn_vgpr}")
        if isinstance(k["lds_bytes"], int) and k["lds_bytes"] >= args.warn_lds:
            flags.append(f"LDS>={args.warn_lds}")
        if k["note_diffs"]:
            flags.append("NOTE_DIFF:" + ",".join(k["note_diffs"]))
        k["flags"] = flags

    spill_kernels = [k for k in all_kernels if k["has_spill"]]
    high_vgpr_kernels = [
        k for k in all_kernels if isinstance(k["vgpr"], int) and k["vgpr"] >= args.warn_vgpr
    ]
    high_lds_kernels = [
        k
        for k in all_kernels
        if isinstance(k["lds_bytes"], int) and k["lds_bytes"] >= args.warn_lds
    ]
    note_diff_kernels = [k for k in all_kernels if k["note_diffs"]]
    note_verified_files = sum(1 for r in results if r["ok"] and r["note_verified"])

    display_rows = list(all_kernels)
    if args.only_spills:
        display_rows = [k for k in display_rows if k["has_spill"]]
    elif args.only_flagged:
        display_rows = [k for k in display_rows if k["flags"]]

    if args.sort == "vgpr":
        display_rows.sort(key=lambda k: (-_num(k["vgpr"]), k["file"], k["kernel"]))
    elif args.sort == "lds":
        display_rows.sort(key=lambda k: (-_num(k["lds_bytes"]), k["file"], k["kernel"]))
    elif args.sort == "scratch":
        display_rows.sort(
            key=lambda k: (
                -_num(k["scratch_segment_size"]),
                -k["spill_count"],
                -_num(k["vgpr"]),
                k["file"],
                k["kernel"],
            )
        )
    elif args.sort == "occ":
        display_rows.sort(
            key=lambda k: (
                _num(k["occupancy_percent"]) if isinstance(k["occupancy_percent"], int) else 999,
                -_num(k["vgpr"]),
                k["file"],
                k["kernel"],
            )
        )

    print(
        f"Target: {args.target} | Compiler: {loom_compile} | "
        f"ELF .note check: {'on (' + str(note_verified_files) + '/' + str(len(files) - len(failed_files)) + ' files)' if verify_notes else 'off'}"
    )
    print(
        f"Files: {len(files)} compiled ({len(failed_files)} failed, {len(skipped)} arch-skipped) | "
        f"Kernels: {len(all_kernels)} | Time: {elapsed_ms:.0f} ms (jobs={jobs})"
    )

    if failed_files:
        print("\n[COMPILE FAILURES]")
        for r in failed_files:
            print(f"  FAIL {r['file']}: {r['error']}")

    if display_rows:
        print(
            f"\n{'File':38s} {'Kernel':44s} {'VGPR':>4s} {'SGPR':>4s} "
            f"{'LDS':>6s} {'Scratch':>7s} {'Spill':>7s} {'Occ':>5s}  Flags"
        )
        print("-" * 136)
        for k in display_rows:
            fname = Path(k["file"]).name
            if len(fname) > 38:
                fname = fname[:35] + "..."
            kname = k["kernel"]
            if len(kname) > 44:
                kname = kname[:41] + "..."
            vgpr_s = str(k["vgpr"]) if k["vgpr"] is not None else "-"
            sgpr_s = str(k["sgpr"]) if k["sgpr"] is not None else "-"
            lds_s = str(k["lds_bytes"]) if k["lds_bytes"] is not None else "-"
            scr_s = str(k["scratch_segment_size"]) if k["scratch_segment_size"] is not None else "-"
            spill_s = f"{k['spill_count']}/{k['spill_plan_count']}"
            occ_s = f"{k['occupancy_percent']}%" if k["occupancy_percent"] is not None else "-"
            flag_s = " ".join(k["flags"])
            print(
                f"{fname:38s} {kname:44s} {vgpr_s:>4s} {sgpr_s:>4s} "
                f"{lds_s:>6s} {scr_s:>7s} {spill_s:>7s} {occ_s:>5s}  {flag_s}"
            )
    else:
        print("\n(No kernels matched the display filter.)")

    print("\nSummary:")
    print(f"  Spills / scratch > 0 : {len(spill_kernels)}")
    print(f"  VGPR >= {args.warn_vgpr:<12d} : {len(high_vgpr_kernels)}")
    print(f"  LDS  >= {args.warn_lds:<12d} : {len(high_lds_kernels)}")
    if verify_notes:
        print(f"  ELF .note mismatches : {len(note_diff_kernels)}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "target": args.target,
            "loom_compile": loom_compile,
            "readelf": readelf_bin or None,
            "elapsed_ms": round(elapsed_ms, 1),
            "warn_vgpr": args.warn_vgpr,
            "warn_lds": args.warn_lds,
            "files_total": len(files),
            "files_failed": len(failed_files),
            "files_skipped": [format_rel_path(p) for p in skipped],
            "kernels_total": len(all_kernels),
            "summary": {
                "spill_count": len(spill_kernels),
                "high_vgpr_count": len(high_vgpr_kernels),
                "high_lds_count": len(high_lds_kernels),
                "note_diff_count": len(note_diff_kernels),
            },
            "file_results": [
                {k: v for k, v in r.items() if k != "kernels"} for r in results
            ],
            "kernels": all_kernels,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  JSON report written  : {out_path}")

    has_error = bool(failed_files)
    if args.fail_on_spill and spill_kernels:
        has_error = True
    if args.fail_on_note_diff and note_diff_kernels:
        has_error = True
    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
