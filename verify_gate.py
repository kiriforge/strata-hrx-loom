#!/usr/bin/env python3
"""
Reusable & Recursive Verification + Quality Gate for Strata HRX-Loom.

Enforces:
  1. Portability Gate: Dual-target Loom compilation (amdgpu:gfx1201 & amdgpu:gfx11-generic).
  2. Engine Parity Gate: Finite logits (no NaN/Inf), Top-5/argmax oracle consistency vs baseline/reference.
  3. Speculative Exactness Gate: Strict token-by-token greedy match (0 mismatch) between T=1 and MTP=K.
  4. Performance Gate: Side-by-side comparison vs optional reference baselines (--mtp 0 and --mtp 3).

Environment variables (all optional; CLI flags override them):
  STRATA_HRX_LOOM_BIN_DIR  Directory containing loom-compile(.exe) and runtime libraries
  STRATA_HRX_MODELS_DIR    Root directory for locating default GGUF models (when --manifest is omitted)
  STRATA_HRX_EXE           Path to strata_hrx_mtp(.exe)
  STRATA_HRX_DEVICE        HAL device URI passed via --device
  STRATA_HRX_RESULTS_DIR   Directory for intermediate and report JSON/MD files
  STRATA_HRX_MAX_SEQ       Optional default for --max-seq

Usage:
  python verify_gate.py --manifest models.json --max-seq 4096 --out-md results/gate_report.md --out-json results/gate_report.json
"""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EXE_NAME = "strata_hrx_mtp.exe" if os.name == "nt" else "strata_hrx_mtp"
LOOM_COMPILE_NAME = "loom-compile.exe" if os.name == "nt" else "loom-compile"

def resolve_default_exe(script_dir: Path = SCRIPT_DIR, env: dict[str, str] | None = None) -> str:
    src = os.environ if env is None else env
    env_exe = src.get("STRATA_HRX_EXE", "")
    if env_exe:
        return env_exe
    for cand in (script_dir / "build" / EXE_NAME, script_dir / EXE_NAME):
        if cand.is_file():
            return str(cand)
    return str(script_dir / "build" / EXE_NAME)


DEFAULT_LOOM_BIN = os.environ.get("STRATA_HRX_LOOM_BIN_DIR", "")
DEFAULT_MODELS_DIR = os.environ.get("STRATA_HRX_MODELS_DIR", "")
DEFAULT_EXE = resolve_default_exe()
DEFAULT_KERNELS = str(SCRIPT_DIR / "kernels")
DEFAULT_DEVICE = os.environ.get("STRATA_HRX_DEVICE", "")
DEFAULT_RESULTS_DIR = os.environ.get("STRATA_HRX_RESULTS_DIR") or str(SCRIPT_DIR / "results")
DEFAULT_OFFLOAD = os.environ.get("STRATA_HRX_OFFLOAD", "")
DEFAULT_PREFILL_WMMA = os.environ.get("STRATA_HRX_PREFILL_WMMA", "")
DEFAULT_TARGETS = ["amdgpu:gfx1201", "amdgpu:gfx11-generic", "amdgpu:gfx942"]


def parse_positive_int_env(name: str, env: dict[str, str] | None = None) -> int | None:
    src = os.environ if env is None else env
    raw = src.get(name, "")
    if raw is None or str(raw).strip() == "":
        return None
    s = str(raw).strip()
    try:
        val = int(s, 10)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a positive integer, got {s!r}") from exc
    if val <= 0:
        raise ValueError(f"Environment variable {name} must be > 0, got {val}")
    return val


def parse_nonneg_int_env(name: str, env: dict[str, str] | None = None) -> int | None:
    src = os.environ if env is None else env
    raw = src.get(name, "")
    if raw is None or str(raw).strip() == "":
        return None
    s = str(raw).strip()
    try:
        val = int(s, 10)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a non-negative integer, got {s!r}") from exc
    if val < 0:
        raise ValueError(f"Environment variable {name} must be >= 0, got {val}")
    return val


def parse_targets(raw: str) -> list[str]:
    targets = [t.strip() for t in raw.split(",") if t.strip()]
    if not targets:
        raise ValueError("--targets must contain at least one target")
    return targets


def _fmt_tps(val) -> str:
    return f"{val:.2f}" if isinstance(val, (int, float)) else "-"


def extract_t1_metrics(data: dict) -> dict:
    top5 = data.get("oracle_top5") or []
    return {
        "e2e_tps": data.get("e2e_tps"),
        "gpu_tps": data.get("gpu_only_tps"),
        "mean_gpu_ms": data.get("mean_gpu_ms"),
        "argmax": top5[0].get("id") if top5 and isinstance(top5[0], dict) else None,
        "vram_gib": data.get("vram_gib"),
        "dispatches": data.get("dispatches_per_token"),
    }


def extract_mtp_metrics(data: dict) -> dict:
    return {
        "e2e_tps": data.get("e2e_tps"),
        "synth_e2e_tps": data.get("synth_e2e_tps", 0.0),
        "accept_rate": data.get("accept_rate", 0.0),
        "synth_accept_rate": data.get("synth_accept_rate", 0.0),
        "mean_accept_len": data.get("mean_accept_len", 0.0),
        "draft_ms": data.get("mtp_draft_ms", 0.0),
        "verify_ms": data.get("mtp_verify_ms", 0.0),
        "commit_ms": data.get("mtp_commit_ms", 0.0),
        "vram_gib": data.get("vram_gib"),
    }


def build_engine_cmd(
    exe: str,
    model: str,
    ngram: str,
    extra_args: list[str],
    json_out: str,
    device: str = "",
    max_seq: int | None = None,
    offload: str = "",
    vram_budget_mb: int | None = None,
    prefill_chunk: int | None = None,
    prefill_wmma: str = "",
) -> list[str]:
    cmd = [exe, "--model", model]
    if ngram:
        norm_ngram = "auto" if str(ngram).lower() == "auto" else ngram
        cmd += ["--ngram", norm_ngram]
    if device:
        cmd += ["--device", device]
    if max_seq is not None:
        cmd += ["--max-seq", str(max_seq)]
    if offload:
        cmd += ["--offload", offload]
    if vram_budget_mb is not None:
        cmd += ["--vram-budget-mb", str(vram_budget_mb)]
    if prefill_chunk is not None:
        cmd += ["--prefill-chunk", str(prefill_chunk)]
    if prefill_wmma:
        cmd += ["--prefill-wmma", prefill_wmma]
    cmd += ["--dp4a-ultra", "--json-out", json_out] + extra_args
    return cmd

# Filename-only default model specs (no machine-specific absolute paths).
# Used only when --manifest is omitted and STRATA_HRX_MODELS_DIR / --models-dir is provided.
DEFAULT_MODEL_SPECS = [
    {
        "name": "GSQ-RCO-Q2_K_XL",
        "model_file": "Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf",
        "ngram_file": "Qwen4-35B-A3B-ngram-Q8_0.gguf",
        "rs_t1": 139.4,
        "rs_mtp3": 283.2,
        "expected_argmax": 1259,
    },
    {
        "name": "GSQ-RCO-IQ2_S",
        "model_file": "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "ngram_file": "Qwen4-35B-A3B-ngram-Q8_0.gguf",
        "rs_t1": 140.8,
        "rs_mtp3": 282.1,
        "expected_argmax": 25358,
    },
    {
        "name": "Swift-IQ3_XXS",
        "model_file": "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "ngram_file": "Qwen4-35B-A3B-ngram-Q8_0.gguf",
        "rs_t1": 131.7,
        "rs_mtp3": 267.6,
        "expected_argmax": None,
    },
    {
        "name": "JP-UD-IQ2_S",
        "model_file": "Qwen4-35B-A3B-JP-UD-IQ2_S-00001-of-00002.gguf",
        "ngram_file": "Qwen4-35B-A3B-engram-IQ4_NL.gguf",
        "rs_t1": 139.6,
        "rs_mtp3": 228.9,
        "expected_argmax": 25358,
    },
]


def resolve_loom_compile(loom_bin_dir: str) -> str:
    if loom_bin_dir:
        candidate = os.path.join(loom_bin_dir, LOOM_COMPILE_NAME)
        if os.path.isfile(candidate):
            return candidate
        alt_name = "loom-compile" if LOOM_COMPILE_NAME.endswith(".exe") else "loom-compile.exe"
        alt_candidate = os.path.join(loom_bin_dir, alt_name)
        if os.path.isfile(alt_candidate):
            return alt_candidate
    found = shutil.which(LOOM_COMPILE_NAME) or shutil.which("loom-compile")
    return found or ""


def find_file_in_dir(root_dir: str, filename: str) -> str:
    if not root_dir or not filename:
        return ""
    direct = os.path.join(root_dir, filename)
    if os.path.isfile(direct):
        return direct
    root = Path(root_dir)
    if not root.is_dir():
        return ""
    for match in root.rglob(filename):
        if match.is_file():
            return str(match)
    return ""


def resolve_manifest_path(raw_path: str, manifest_dir: Path, models_dir: str) -> str:
    if not raw_path:
        return ""
    if raw_path.lower() == "auto":
        return "auto"
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)
    cand_manifest = manifest_dir / p
    if cand_manifest.exists():
        return str(cand_manifest)
    if models_dir:
        cand_models = Path(models_dir) / p
        if cand_models.exists():
            return str(cand_models)
    return str(cand_manifest)


def load_manifest(manifest_path: str, models_dir: str) -> list[dict]:
    mp = Path(manifest_path).resolve()
    if not mp.is_file():
        raise FileNotFoundError(f"Manifest file not found: {mp}")
    with open(mp, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        items = raw.get("models")
        if not isinstance(items, list):
            raise ValueError(f"Manifest JSON object must contain a 'models' list: {mp}")
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Manifest JSON must be a list or an object with 'models': {mp}")

    models = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict) or not item.get("model"):
            raise ValueError(f"Manifest entry #{idx} is missing required 'model' field: {mp}")
        model_path = resolve_manifest_path(str(item["model"]), mp.parent, models_dir)
        raw_ngram = item.get("ngram", "auto")
        ngram_path = resolve_manifest_path(str(raw_ngram), mp.parent, models_dir) if raw_ngram else ""
        default_name = Path(model_path).name.replace("-00001-of-00002.gguf", "").replace(".gguf", "")
        models.append({
            "name": str(item.get("name") or default_name),
            "model": model_path,
            "ngram": ngram_path,
            "rs_t1": item.get("rs_t1"),
            "rs_mtp3": item.get("rs_mtp3"),
            "expected_argmax": item.get("expected_argmax"),
        })
    return models


def discover_models_from_dir(models_dir: str) -> list[dict]:
    if not models_dir:
        return []
    models = []
    for spec in DEFAULT_MODEL_SPECS:
        model_path = find_file_in_dir(models_dir, spec["model_file"])
        if not model_path:
            continue
        ngram_path = find_file_in_dir(models_dir, spec["ngram_file"]) or "auto"
        models.append({
            "name": spec["name"],
            "model": model_path,
            "ngram": ngram_path,
            "rs_t1": spec["rs_t1"],
            "rs_mtp3": spec["rs_mtp3"],
            "expected_argmax": spec["expected_argmax"],
        })
    return models


def should_compile_for_target(filename: str, target: str) -> bool:
    """Arch-specific *_gfx12.loom kernels only apply to gfx12 targets."""
    if filename.lower().endswith("_gfx12.loom"):
        return "gfx12" in target.lower()
    return True


def check_dual_target_compile(kernels_dir: str, targets: list[str], loom_compile: str) -> dict:
    if not loom_compile:
        return {
            "passed": 0,
            "total": 0,
            "skipped_arch_specific": 0,
            "ok": False,
            "items": [{
                "file": "",
                "target": ",".join(targets),
                "ok": False,
                "ms": 0.0,
                "error": (
                    f"{LOOM_COMPILE_NAME} not found. Set STRATA_HRX_LOOM_BIN_DIR, "
                    "pass --loom-bin-dir, or add it to PATH."
                ),
            }],
        }
    loom_files = sorted(glob.glob(os.path.join(kernels_dir, "*.loom")))
    if not loom_files:
        return {
            "passed": 0,
            "total": 0,
            "skipped_arch_specific": 0,
            "ok": False,
            "items": [{
                "file": "",
                "target": ",".join(targets),
                "ok": False,
                "ms": 0.0,
                "error": f"No .loom files found in kernels directory: {kernels_dir}",
            }],
        }
    results = []
    passed = 0
    total = 0
    skipped_arch_specific = 0
    with tempfile.TemporaryDirectory() as tmp:
        for lf in loom_files:
            base = os.path.basename(lf)
            for tgt in targets:
                if not should_compile_for_target(base, tgt):
                    skipped_arch_specific += 1
                    results.append({
                        "file": base,
                        "target": tgt,
                        "ok": True,
                        "skipped": True,
                        "reason": "arch_specific_target_mismatch",
                        "ms": 0.0,
                        "error": "",
                    })
                    continue
                total += 1
                out_hsaco = os.path.join(tmp, f"{base}.{tgt.replace(':', '_')}.hsaco")
                t0 = time.perf_counter()
                proc = subprocess.run(
                    [loom_compile, lf, f"--target={tgt}", "--format=amdgpu-hsaco", f"--output={out_hsaco}"],
                    capture_output=True,
                    text=True,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                ok = proc.returncode == 0
                if ok:
                    passed += 1
                results.append({
                    "file": base,
                    "target": tgt,
                    "ok": ok,
                    "skipped": False,
                    "ms": round(ms, 1),
                    "error": proc.stderr.strip()[:300] if not ok else "",
                })
    return {
        "passed": passed,
        "total": total,
        "skipped_arch_specific": skipped_arch_specific,
        "ok": passed == total,
        "items": results,
    }


def check_logits_health(data: dict, expected_argmax=None) -> tuple[bool, list[str]]:
    errs = []
    top5 = data.get("oracle_top5", [])
    if not top5:
        errs.append("missing oracle_top5")
        return False, errs
    for i, entry in enumerate(top5):
        lg = entry.get("logit", float("nan"))
        lp = entry.get("logprob", float("nan"))
        if not (isinstance(lg, (int, float)) and math.isfinite(lg)):
            errs.append(f"top5[{i}].logit not finite: {lg}")
        if not (isinstance(lp, (int, float)) and math.isfinite(lp)):
            errs.append(f"top5[{i}].logprob not finite: {lp}")
    if expected_argmax is not None and top5[0].get("id") != expected_argmax:
        errs.append(f"argmax mismatch: got {top5[0].get('id')} expected {expected_argmax}")
    return len(errs) == 0, errs


def run_engine(
    exe: str,
    model: str,
    ngram: str,
    extra_args: list[str],
    json_out: str,
    loom_bin_dir: str = "",
    device: str = "",
    max_seq: int | None = None,
    offload: str = "",
    vram_budget_mb: int | None = None,
    prefill_chunk: int | None = None,
    prefill_wmma: str = "",
    env_overrides: dict | None = None,
) -> dict:
    if not os.path.isfile(exe):
        raise FileNotFoundError(
            f"Engine executable not found: {exe}. Build it first or set STRATA_HRX_EXE / --exe."
        )
    if not os.path.isfile(model):
        raise FileNotFoundError(f"Model file not found: {model}")

    env = os.environ.copy()
    if loom_bin_dir:
        env["PATH"] = loom_bin_dir + os.pathsep + env.get("PATH", "")
    env.setdefault("STRATA_HRX_BARRIER_SCOPE", "1")
    if env_overrides:
        env.update(env_overrides)

    cmd = build_engine_cmd(
        exe, model, ngram, extra_args, json_out,
        device=device, max_seq=max_seq, offload=offload, vram_budget_mb=vram_budget_mb,
        prefill_chunk=prefill_chunk, prefill_wmma=prefill_wmma,
    )

    os.makedirs(os.path.dirname(os.path.abspath(json_out)), exist_ok=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Engine failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-1000:]}")
    with open(json_out, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    data["_wall_s"] = round(wall_s, 2)
    return data


def compare_token_sequences(ids_ref: list[int], ids_test: list[int]) -> tuple[bool, int, int]:
    n = min(len(ids_ref), len(ids_test))
    mismatches = 0
    first_bad = -1
    for i in range(n):
        if ids_ref[i] != ids_test[i]:
            mismatches += 1
            if first_bad < 0:
                first_bad = i
    if len(ids_ref) != len(ids_test):
        mismatches += abs(len(ids_ref) - len(ids_test))
        if first_bad < 0:
            first_bad = n
    return mismatches == 0, mismatches, first_bad


def _fmt_baseline(val) -> str:
    return f"{val:.1f}" if isinstance(val, (int, float)) else "-"


def run_self_test() -> int:
    """Offline self-test requiring no GPU, GGUF models, or loom-compile binary."""
    checks = 0

    # 1. check_logits_health
    ok, errs = check_logits_health({"oracle_top5": [{"id": 10, "logit": 1.5, "logprob": -0.2}]}, 10)
    assert ok and not errs, f"expected healthy logits: {errs}"
    ok, errs = check_logits_health({"oracle_top5": [{"id": 10, "logit": float("nan"), "logprob": -0.2}]})
    assert not ok and any("logit" in e for e in errs), f"expected NaN failure: {errs}"
    ok, errs = check_logits_health({"oracle_top5": [{"id": 10, "logit": 1.0, "logprob": float("-inf")}]})
    assert not ok and any("logprob" in e for e in errs), f"expected Inf failure: {errs}"
    ok, errs = check_logits_health({"oracle_top5": [{"id": 99, "logit": 1.0, "logprob": -0.1}]}, 10)
    assert not ok and any("argmax" in e for e in errs), f"expected argmax failure: {errs}"
    ok, errs = check_logits_health({})
    assert not ok and any("missing" in e for e in errs), f"expected missing failure: {errs}"
    checks += 5

    # 2. compare_token_sequences
    assert compare_token_sequences([1, 2, 3], [1, 2, 3]) == (True, 0, -1)
    assert compare_token_sequences([1, 2, 3], [1, 9, 3]) == (False, 1, 1)
    assert compare_token_sequences([1, 2], [1, 2, 3, 4]) == (False, 2, 2)
    checks += 3

    # 3. Manifest resolution (dict/list, relative paths, ngram auto/AUTO, models_dir fallback)
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp).resolve()
        models_dir = td / "models"
        models_dir.mkdir()
        m1 = td / "alpha-00001-of-00002.gguf"
        m1.write_text("dummy", encoding="utf-8")
        m2 = models_dir / "beta.gguf"
        m2.write_text("dummy", encoding="utf-8")

        mf_dict = td / "manifest_dict.json"
        mf_dict.write_text(
            json.dumps({"models": [{"model": m1.name, "ngram": "AUTO"}]}),
            encoding="utf-8",
        )
        loaded_dict = load_manifest(str(mf_dict), str(models_dir))
        assert len(loaded_dict) == 1
        assert loaded_dict[0]["name"] == "alpha"
        assert Path(loaded_dict[0]["model"]).resolve() == m1
        assert loaded_dict[0]["ngram"] == "auto"
        assert loaded_dict[0]["rs_t1"] is None and loaded_dict[0]["rs_mtp3"] is None

        mf_list = td / "manifest_list.json"
        mf_list.write_text(
            json.dumps([{"name": "beta", "model": m2.name, "rs_t1": 120.5, "expected_argmax": 7}]),
            encoding="utf-8",
        )
        loaded_list = load_manifest(str(mf_list), str(models_dir))
        assert len(loaded_list) == 1
        assert loaded_list[0]["name"] == "beta"
        assert Path(loaded_list[0]["model"]).resolve() == m2
        assert loaded_list[0]["ngram"] == "auto"
        assert loaded_list[0]["rs_t1"] == 120.5
        assert loaded_list[0]["expected_argmax"] == 7

        # Invalid missing loom-compile should return FAIL report cleanly without throwing
        cg = check_dual_target_compile(str(td), ["amdgpu:gfx1201"], "")
        assert cg["ok"] is False and cg["total"] == 0

        # resolve_default_exe: env override, build/, same-dir install layout
        inst_dir = td / "bin"
        inst_dir.mkdir()
        inst_exe = inst_dir / EXE_NAME
        inst_exe.write_text("dummy", encoding="utf-8")
        assert Path(resolve_default_exe(inst_dir, {})) == inst_exe
        bld_dir = inst_dir / "build"
        bld_dir.mkdir()
        bld_exe = bld_dir / EXE_NAME
        bld_exe.write_text("dummy", encoding="utf-8")
        assert Path(resolve_default_exe(inst_dir, {})) == bld_exe
        assert resolve_default_exe(inst_dir, {"STRATA_HRX_EXE": "/custom/exe"}) == "/custom/exe"
    checks += 6

    # 4. Environment variable validation
    assert parse_positive_int_env("STRATA_HRX_MAX_SEQ", {}) is None
    assert parse_positive_int_env("STRATA_HRX_MAX_SEQ", {"STRATA_HRX_MAX_SEQ": ""}) is None
    assert parse_positive_int_env("STRATA_HRX_MAX_SEQ", {"STRATA_HRX_MAX_SEQ": "4096"}) == 4096
    for bad in ("abc", "0", "-64", "12.5"):
        try:
            parse_positive_int_env("STRATA_HRX_MAX_SEQ", {"STRATA_HRX_MAX_SEQ": bad})
            raise AssertionError(f"expected ValueError for {bad!r}")
        except ValueError:
            pass
    assert parse_nonneg_int_env("STRATA_HRX_VRAM_BUDGET_MB", {}) is None
    assert parse_nonneg_int_env("STRATA_HRX_VRAM_BUDGET_MB", {"STRATA_HRX_VRAM_BUDGET_MB": "0"}) == 0
    assert parse_nonneg_int_env("STRATA_HRX_VRAM_BUDGET_MB", {"STRATA_HRX_VRAM_BUDGET_MB": "12000"}) == 12000
    try:
        parse_nonneg_int_env("STRATA_HRX_VRAM_BUDGET_MB", {"STRATA_HRX_VRAM_BUDGET_MB": "-1"})
        raise AssertionError("expected ValueError for -1")
    except ValueError:
        pass
    checks += 11

    # 5. Dense JSON schema safety & CLI passthrough (--offload / --vram-budget-mb / --targets)
    dense_min = {"e2e_tps": 124.64, "vram_gib": 3.384}
    m_t1 = extract_t1_metrics(dense_min)
    assert m_t1["e2e_tps"] == 124.64 and m_t1["gpu_tps"] is None and m_t1["mean_gpu_ms"] is None
    assert m_t1["argmax"] is None and m_t1["dispatches"] is None and m_t1["vram_gib"] == 3.384
    assert _fmt_tps(m_t1["gpu_tps"]) == "-" and _fmt_tps(m_t1["e2e_tps"]) == "124.64"
    m_mtp = extract_mtp_metrics(dense_min)
    assert m_mtp["e2e_tps"] == 124.64 and m_mtp["synth_e2e_tps"] == 0.0 and m_mtp["accept_rate"] == 0.0
    cmd = build_engine_cmd(
        "engine.exe", "model.gguf", "AUTO", ["--max-tokens", "32"], "out.json",
        device="local:0", max_seq=4096, offload="staging", vram_budget_mb=0,
        prefill_chunk=256, prefill_wmma="auto",
    )
    assert "--ngram" in cmd and cmd[cmd.index("--ngram") + 1] == "auto"
    assert "--offload" in cmd and cmd[cmd.index("--offload") + 1] == "staging"
    assert "--vram-budget-mb" in cmd and cmd[cmd.index("--vram-budget-mb") + 1] == "0"
    assert "--prefill-chunk" in cmd and cmd[cmd.index("--prefill-chunk") + 1] == "256"
    assert "--prefill-wmma" in cmd and cmd[cmd.index("--prefill-wmma") + 1] == "auto"
    assert parse_nonneg_int_env("STRATA_HRX_PREFILL_CHUNK", {"STRATA_HRX_PREFILL_CHUNK": "0"}) == 0
    try:
        parse_nonneg_int_env("STRATA_HRX_PREFILL_CHUNK", {"STRATA_HRX_PREFILL_CHUNK": "-2"})
        raise AssertionError("expected ValueError for -2")
    except ValueError:
        pass
    assert parse_targets("amdgpu:gfx1201, amdgpu:gfx11-generic ,amdgpu:gfx942") == DEFAULT_TARGETS
    try:
        parse_targets(" , ")
        raise AssertionError("expected ValueError for empty targets")
    except ValueError:
        pass
    checks += 11

    # 6. Arch-specific *_gfx12.loom target filtering
    assert should_compile_for_target("prefill_wmma_dense_gfx12.loom", "amdgpu:gfx1201") is True
    assert should_compile_for_target("prefill_wmma_moe_gfx12.loom", "amdgpu:gfx12-generic") is True
    assert should_compile_for_target("prefill_wmma_attn_gfx12.loom", "amdgpu:gfx1201") is True
    assert should_compile_for_target("prefill_wmma_attn_gfx12.loom", "amdgpu:gfx11-generic") is False
    assert should_compile_for_target("prefill_wmma_attn_gfx12.loom", "amdgpu:gfx942") is False
    assert should_compile_for_target("prefill_wmma_dense_gfx12.loom", "amdgpu:gfx11-generic") is False
    assert should_compile_for_target("prefill_wmma_dense_gfx12.loom", "amdgpu:gfx942") is False
    assert should_compile_for_target("dense_transformer_ops.loom", "amdgpu:gfx11-generic") is True
    assert should_compile_for_target("dense_transformer_ops.loom", "amdgpu:gfx942") is True
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "common.loom").write_text("// ok", encoding="utf-8")
        (td / "wmma_gfx12.loom").write_text("// gfx12", encoding="utf-8")
        calls = []

        def fake_run(cmd_args, capture_output=True, text=True):
            calls.append((os.path.basename(cmd_args[1]), cmd_args[2]))
            return subprocess.CompletedProcess(cmd_args, 0, "", "")

        with patch.object(subprocess, "run", side_effect=fake_run):
            cg = check_dual_target_compile(str(td), DEFAULT_TARGETS, "fake-loom-compile")
        assert cg["ok"] is True and cg["passed"] == 4 and cg["total"] == 4, cg
        assert cg["skipped_arch_specific"] == 2, cg
        assert ("wmma_gfx12.loom", "--target=amdgpu:gfx1201") in calls
        assert ("wmma_gfx12.loom", "--target=amdgpu:gfx11-generic") not in calls
        assert ("wmma_gfx12.loom", "--target=amdgpu:gfx942") not in calls
    checks += 14

    print(f"[SELF-TEST] PASS ({checks} checks, offline)")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Strata HRX-Loom verification and quality gate")
    ap.add_argument("--exe", default=DEFAULT_EXE, help="Path to strata_hrx_mtp executable (env: STRATA_HRX_EXE)")
    ap.add_argument("--kernels-dir", default=DEFAULT_KERNELS, help="Directory containing *.loom kernels")
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS), help="Comma-separated Loom compile targets")
    ap.add_argument("--loom-bin-dir", default=DEFAULT_LOOM_BIN, help="Directory containing loom-compile/DLLs (env: STRATA_HRX_LOOM_BIN_DIR)")
    ap.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="Root directory to locate default models (env: STRATA_HRX_MODELS_DIR)")
    ap.add_argument("--manifest", default="", help="Path to JSON manifest defining models to verify")
    ap.add_argument("--device", default=DEFAULT_DEVICE, help="HAL device URI passed to engine (env: STRATA_HRX_DEVICE)")
    ap.add_argument("--offload", default=DEFAULT_OFFLOAD, choices=["", "auto", "gtt", "staging", "none"], help="VRAM offload mode passthrough (env: STRATA_HRX_OFFLOAD)")
    ap.add_argument("--vram-budget-mb", type=int, default=None, help="VRAM budget in MiB passthrough, 0=auto (env: STRATA_HRX_VRAM_BUDGET_MB)")
    ap.add_argument("--prefill-chunk", type=int, default=None, help="Batch prefill chunk size passthrough, 0=auto (env: STRATA_HRX_PREFILL_CHUNK)")
    ap.add_argument("--prefill-wmma", default=DEFAULT_PREFILL_WMMA, choices=["", "auto", "on", "off"], help="WMMA prefill mode passthrough (env: STRATA_HRX_PREFILL_WMMA)")
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Directory for output JSON logs (env: STRATA_HRX_RESULTS_DIR)")
    ap.add_argument("--models", default="", help="Comma-separated model names filter")
    ap.add_argument("--max-seq", type=int, default=None, help="Context max_seq passthrough to engine (env: STRATA_HRX_MAX_SEQ)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--mtp", type=int, default=3)
    ap.add_argument("--draft-vocab", type=int, default=0)
    ap.add_argument("--exact-kv", action="store_true")
    ap.add_argument("--compile-only", action="store_true", help="Run only Gate 1 kernel compile check (no GPU/models required)")
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--skip-t1", action="store_true")
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--warmup", action="store_true", help="Run a short untimed warmup per model before measuring")
    ap.add_argument("--tag", default="gate")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--prompt-ids", default="")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit self-test (no GPU/models required)")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(run_self_test())

    try:
        targets = parse_targets(args.targets)
        if args.max_seq is None:
            args.max_seq = parse_positive_int_env("STRATA_HRX_MAX_SEQ")
        elif args.max_seq <= 0:
            raise ValueError(f"--max-seq must be > 0, got {args.max_seq}")
        if args.vram_budget_mb is None:
            args.vram_budget_mb = parse_nonneg_int_env("STRATA_HRX_VRAM_BUDGET_MB")
        elif args.vram_budget_mb < 0:
            raise ValueError(f"--vram-budget-mb must be >= 0, got {args.vram_budget_mb}")
        if args.prefill_chunk is None:
            args.prefill_chunk = parse_nonneg_int_env("STRATA_HRX_PREFILL_CHUNK")
        elif args.prefill_chunk < 0:
            raise ValueError(f"--prefill-chunk must be >= 0, got {args.prefill_chunk}")
        if args.prefill_wmma and args.prefill_wmma not in ("auto", "on", "off"):
            raise ValueError(f"STRATA_HRX_PREFILL_WMMA must be auto|on|off, got {args.prefill_wmma!r}")
        if args.offload and args.offload not in ("auto", "gtt", "staging", "none"):
            raise ValueError(f"STRATA_HRX_OFFLOAD must be auto|gtt|staging|none, got {args.offload!r}")
        if args.compile_only and args.skip_compile:
            raise ValueError("--compile-only and --skip-compile cannot be used together")
        if args.max_tokens <= 0:
            raise ValueError(f"--max-tokens must be > 0, got {args.max_tokens}")
        if args.mtp < 0:
            raise ValueError(f"--mtp must be >= 0, got {args.mtp}")
    except ValueError as exc:
        print(f"[GATE] Error: {exc}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.results_dir, exist_ok=True)
    report = {
        "tag": args.tag,
        "exe": args.exe,
        "manifest": args.manifest or None,
        "targets": targets,
        "max_seq": args.max_seq,
        "offload": args.offload or None,
        "vram_budget_mb": args.vram_budget_mb,
        "prefill_chunk": args.prefill_chunk,
        "prefill_wmma": args.prefill_wmma or None,
        "mtp": args.mtp,
        "max_tokens": args.max_tokens,
        "compile_gate": None,
        "models": [],
        "all_passed": True,
    }

    # 1. Portability multi-target compile gate
    if not args.skip_compile:
        loom_compile = resolve_loom_compile(args.loom_bin_dir)
        cg = check_dual_target_compile(args.kernels_dir, targets, loom_compile)
        report["compile_gate"] = cg
        skip_note = f", skipped {cg['skipped_arch_specific']} arch-specific" if cg.get("skipped_arch_specific") else ""
        print(f"[GATE 1: COMPILE] {cg['passed']}/{cg['total']} PASS ({', '.join(targets)}{skip_note})")
        if not cg["ok"]:
            for item in cg["items"]:
                if not item["ok"]:
                    print(f"  FAIL {item['file']} [{item['target']}]: {item['error']}")
            report["all_passed"] = False

    # 2. Multi-model quality + parity + perf gate
    run_model_gate = not args.compile_only and not (args.skip_t1 and args.mtp <= 0)
    selected = []
    if run_model_gate:
        if args.manifest:
            all_models = load_manifest(args.manifest, args.models_dir)
        elif args.models_dir:
            all_models = discover_models_from_dir(args.models_dir)
        else:
            all_models = []
            print(
                "[GATE 2: MODEL] Skipped/FAILED: no --manifest and no STRATA_HRX_MODELS_DIR / --models-dir configured.",
                file=sys.stderr,
            )
            report["all_passed"] = False

        name_filter = {x.strip() for x in args.models.split(",") if x.strip()}
        selected = [m for m in all_models if not name_filter or m["name"] in name_filter]
        if (args.manifest or args.models_dir) and not selected:
            print(
                "[GATE 2: MODEL] No matching models found (check --manifest / --models-dir / --models filter).",
                file=sys.stderr,
            )
            report["all_passed"] = False

    extra_prompt = ["--prompt-ids", args.prompt_ids] if args.prompt_ids else []

    for m in selected:
        print(f"\n=== [GATE 2: MODEL] {m['name']} ===")
        entry = {
            "name": m["name"],
            "rs_t1": m.get("rs_t1"),
            "rs_mtp3": m.get("rs_mtp3"),
            "t1": None,
            "mtp": None,
            "parity_ok": None,
            "parity_mismatches": None,
            "quality_ok": True,
            "quality_errors": [],
            "win_t1": None,
            "win_mtp": None,
        }
        t1_data = None
        if args.warmup:
            jw = os.path.join(args.results_dir, f"{args.tag}_{m['name']}_warmup.json")
            run_engine(
                args.exe, m["model"], m["ngram"], ["--max-tokens", "16", "--no-oracle"], jw,
                loom_bin_dir=args.loom_bin_dir, device=args.device, max_seq=args.max_seq,
                offload=args.offload, vram_budget_mb=args.vram_budget_mb,
                prefill_chunk=args.prefill_chunk, prefill_wmma=args.prefill_wmma,
            )
        if not args.skip_t1:
            j_t1 = os.path.join(args.results_dir, f"{args.tag}_{m['name']}_t1.json")
            t1_data = run_engine(
                args.exe, m["model"], m["ngram"], ["--max-tokens", str(args.max_tokens)] + extra_prompt, j_t1,
                loom_bin_dir=args.loom_bin_dir, device=args.device, max_seq=args.max_seq,
                offload=args.offload, vram_budget_mb=args.vram_budget_mb,
                prefill_chunk=args.prefill_chunk, prefill_wmma=args.prefill_wmma,
            )
            qok, qerrs = check_logits_health(t1_data, m.get("expected_argmax"))
            t1_metrics = extract_t1_metrics(t1_data)
            entry["t1"] = t1_metrics
            if isinstance(m.get("rs_t1"), (int, float)) and isinstance(t1_metrics["e2e_tps"], (int, float)):
                entry["win_t1"] = t1_metrics["e2e_tps"] > m["rs_t1"]
            if not qok:
                entry["quality_ok"] = False
                entry["quality_errors"].extend([f"T1:{e}" for e in qerrs])
            print(
                f"  T=1   : {_fmt_tps(t1_metrics['e2e_tps'])} tok/s (GPU {_fmt_tps(t1_metrics['gpu_tps'])}) "
                f"vs RS {_fmt_baseline(m.get('rs_t1'))} | quality={'PASS' if qok else 'FAIL'}"
            )

        if args.mtp > 0:
            j_mtp = os.path.join(args.results_dir, f"{args.tag}_{m['name']}_mtp{args.mtp}.json")
            m_args = ["--mtp", str(args.mtp), "--max-tokens", str(args.max_tokens)] + extra_prompt
            if args.draft_vocab > 0:
                m_args += ["--draft-vocab", str(args.draft_vocab)]
            if args.exact_kv:
                m_args.append("--exact-kv")
            if not args.no_synth:
                m_args.append("--bench-synth")
            mtp_data = run_engine(
                args.exe, m["model"], m["ngram"], m_args, j_mtp,
                loom_bin_dir=args.loom_bin_dir, device=args.device, max_seq=args.max_seq,
                offload=args.offload, vram_budget_mb=args.vram_budget_mb,
                prefill_chunk=args.prefill_chunk, prefill_wmma=args.prefill_wmma,
            )
            qok, qerrs = check_logits_health(mtp_data, m.get("expected_argmax"))
            if not qok:
                entry["quality_ok"] = False
                entry["quality_errors"].extend([f"MTP:{e}" for e in qerrs])
            mtp_metrics = extract_mtp_metrics(mtp_data)
            entry["mtp"] = mtp_metrics
            e2e_val = mtp_metrics["e2e_tps"] if isinstance(mtp_metrics["e2e_tps"], (int, float)) else 0.0
            synth_val = mtp_metrics["synth_e2e_tps"] if isinstance(mtp_metrics["synth_e2e_tps"], (int, float)) else 0.0
            best_tps = max(e2e_val, synth_val)
            if isinstance(m.get("rs_mtp3"), (int, float)):
                entry["win_mtp"] = best_tps > m["rs_mtp3"]
            if t1_data is not None:
                pok, mm, first_bad = compare_token_sequences(
                    t1_data.get("generated_ids", []),
                    mtp_data.get("generated_ids", []),
                )
                entry["parity_ok"] = pok
                entry["parity_mismatches"] = mm
                entry["parity_first_bad"] = first_bad
                if not pok:
                    entry["quality_ok"] = False
                    entry["quality_errors"].append(f"T1 vs MTP parity mismatch: {mm} diffs (first@{first_bad})")
                print(
                    f"  MTP={args.mtp}: {_fmt_tps(mtp_metrics['e2e_tps'])} tok/s (synth {_fmt_tps(synth_val)}) "
                    f"| accept={mtp_metrics['accept_rate']:.1f}% | parity={'EXACT' if pok else f'FAIL({mm})'} "
                    f"| vs RS {_fmt_baseline(m.get('rs_mtp3'))}"
                )
            else:
                print(
                    f"  MTP={args.mtp}: {_fmt_tps(mtp_metrics['e2e_tps'])} tok/s (synth {_fmt_tps(synth_val)}) "
                    f"| accept={mtp_metrics['accept_rate']:.1f}% | vs RS {_fmt_baseline(m.get('rs_mtp3'))}"
                )

        if not entry["quality_ok"]:
            report["all_passed"] = False
        report["models"].append(entry)

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        lines = [
            f"# HRX-Loom 検証・品質ゲートレポート (`{args.tag}`)",
            "",
            f"- 全体品質ゲート: **{'PASS' if report['all_passed'] else 'FAIL'}**",
        ]
        if args.max_seq is not None:
            lines.append(f"- `max_seq`: `{args.max_seq}`")
        if report["compile_gate"]:
            cg = report["compile_gate"]
            tgt_label = "/".join(t.split(":")[-1] for t in targets)
            skip_md = f" (arch-specific skip: {cg['skipped_arch_specific']})" if cg.get("skipped_arch_specific") else ""
            lines.append(f"- マルチターゲットコンパイルゲート (`{tgt_label}`): **{cg['passed']}/{cg['total']}**{skip_md}")
        lines.extend([
            "",
            "| モデル | HRX T=1 | RS T=1 | 勝敗(T=1) | HRX MTP3 | HRX Synth | 受容率 | RS MTP3 | 勝敗(MTP3) | パリティ | 品質 |",
            "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
        ])
        for e in report["models"]:
            t1s = _fmt_tps(e["t1"]["e2e_tps"]) if e["t1"] else "-"
            wt1 = "WIN" if e["win_t1"] else ("LOSE" if e["win_t1"] is False else "-")
            mt = _fmt_tps(e["mtp"]["e2e_tps"]) if e["mtp"] else "-"
            sy = _fmt_tps(e["mtp"]["synth_e2e_tps"]) if e["mtp"] else "-"
            ac = f"{e['mtp']['accept_rate']:.1f}%" if e["mtp"] else "-"
            wm = "WIN" if e["win_mtp"] else ("LOSE" if e["win_mtp"] is False else "-")
            pa = "EXACT" if e["parity_ok"] else ("FAIL" if e["parity_ok"] is False else "-")
            qu = "PASS" if e["quality_ok"] else "FAIL"
            lines.append(
                f"| {e['name']} | {t1s} | {_fmt_baseline(e.get('rs_t1'))} | {wt1} | "
                f"{mt} | {sy} | {ac} | {_fmt_baseline(e.get('rs_mtp3'))} | {wm} | {pa} | {qu} |"
            )
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    print(f"\n[GATE SUMMARY] all_passed={report['all_passed']}")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
