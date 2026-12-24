#!/usr/bin/env python3
"""
Strata HRX-Loom v0.3.0 Phase 2d: Synthetic GGUF Real-GPU Verification Harness.

Generates 6 lightweight (~1-2 MB) synthetic GGUF v3 models covering all v0.3.0
quantization and architecture extensions, runs an exact FP32 Python reference
forward pass, and (when --exe is given) executes strata_hrx_mtp.exe on the GPU
with --dump-logits to verify cosine similarity, max abs error, and Top-1 match
across both batch prefill (step 0) and T=1 decode (step 1).

Models:
  1. synth_q40_iq4nl_q3k : llama arch with mixed Q4_0 / IQ4_NL / Q3_K weights (Phase 1a)
  2. synth_mistral3_yarn : mistral3 arch with YaRN RoPE scaling (Phase 2a)
  3. synth_granite       : granite arch with embed/attn/residual/logit scales (Phase 2a)
  4. synth_phi3_longrope : phi3 arch with fused attn_qkv & ffn_up(gate+up) + LongRoPE (Phase 2b)
  5. synth_olmo2         : olmo2 arch with Post-Norm-only + Whole-Vector QK-Norm (Phase 2b)
  6. synth_gemma4_ple    : gemma4 arch with dual head_dim, per-layer n_kv, p-RoPE,
                           V-Norm, k_eq_v, Shared KV, layer_output_scale, PLE (Phase 2c-1 + 2c-2)
"""

import argparse
import math
import os
import struct
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np

# GGUF v3 constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_F32 = 0
GGML_F16 = 1
GGML_BF16 = 30
GGML_Q4_0 = 2
GGML_Q4_1 = 3
GGML_Q5_0 = 6
GGML_Q5_1 = 7
GGML_Q8_0 = 8
GGML_Q3_K = 11
GGML_IQ4_NL = 20

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

DUMP_MAGIC = 0x53544C47  # "STLG"


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pad_to(buf: bytearray, align: int = GGUF_ALIGN) -> None:
    rem = len(buf) % align
    if rem != 0:
        buf.extend(b"\x00" * (align - rem))


def make_f32_tensor(rng: np.random.Generator, shape: Tuple[int, ...], scale: float = 0.1,
                    bias: float = 0.0) -> Tuple[int, bytes, np.ndarray]:
    arr = (rng.standard_normal(shape).astype(np.float32) * scale + bias).astype(np.float32)
    return GGML_F32, arr.tobytes(), arr


def make_q8_0_tensor(rng: np.random.Generator, rows: int, cols: int, scale: float = 0.04) -> Tuple[int, bytes, np.ndarray]:
    assert cols % 32 == 0
    nblk = cols // 32
    d_fp16 = (rng.uniform(0.5, 1.0, size=(rows, nblk)) * (scale / 64.0)).astype(np.float16)
    qs = rng.integers(-64, 65, size=(rows, nblk, 32), dtype=np.int8)
    # Pack bytes: [fp16 d (2B) | 32 * int8 (32B)] = 34 B/blk
    d_bytes = np.frombuffer(d_fp16.tobytes(), dtype=np.uint8).reshape(rows, nblk, 2)
    q_bytes = qs.view(np.uint8)
    raw = np.concatenate([d_bytes, q_bytes], axis=2).tobytes()
    # Exact dequant
    deq = (d_fp16.astype(np.float32)[:, :, None] * qs.astype(np.float32)).reshape(rows, cols)
    return GGML_Q8_0, raw, deq


def make_q4_0_tensor(rng: np.random.Generator, rows: int, cols: int, scale: float = 0.05) -> Tuple[int, bytes, np.ndarray]:
    assert cols % 32 == 0
    nblk = cols // 32
    d_fp16 = (rng.uniform(0.5, 1.0, size=(rows, nblk)) * (scale / 4.0)).astype(np.float16)
    lo = rng.integers(0, 16, size=(rows, nblk, 16), dtype=np.uint8)
    hi = rng.integers(0, 16, size=(rows, nblk, 16), dtype=np.uint8)
    packed = (lo | (hi << 4)).astype(np.uint8)
    d_bytes = np.frombuffer(d_fp16.tobytes(), dtype=np.uint8).reshape(rows, nblk, 2)
    raw = np.concatenate([d_bytes, packed], axis=2).tobytes()
    vals = np.concatenate([lo.astype(np.float32) - 8.0, hi.astype(np.float32) - 8.0], axis=2)
    deq = (d_fp16.astype(np.float32)[:, :, None] * vals).reshape(rows, cols)
    return GGML_Q4_0, raw, deq


def make_q4_1_tensor(rng: np.random.Generator, rows: int, cols: int, scale: float = 0.05) -> Tuple[int, bytes, np.ndarray]:
    """Generate valid Q4_1 (20 B / 32: fp16 d, fp16 m, uint8 qs[16]) matching dense_transformer.hpp."""
    assert cols % 32 == 0
    nblk = cols // 32
    d_fp16 = (rng.uniform(0.5, 1.0, size=(rows, nblk)) * (scale / 4.0)).astype(np.float16)
    m_fp16 = (rng.uniform(-1.0, 1.0, size=(rows, nblk)) * (scale * 0.5)).astype(np.float16)
    lo = rng.integers(0, 16, size=(rows, nblk, 16), dtype=np.uint8)
    hi = rng.integers(0, 16, size=(rows, nblk, 16), dtype=np.uint8)
    packed = (lo | (hi << 4)).astype(np.uint8)
    d_bytes = np.frombuffer(d_fp16.tobytes(), dtype=np.uint8).reshape(rows, nblk, 2)
    m_bytes = np.frombuffer(m_fp16.tobytes(), dtype=np.uint8).reshape(rows, nblk, 2)
    raw = np.concatenate([d_bytes, m_bytes, packed], axis=2).tobytes()
    vals = np.concatenate([lo.astype(np.float32), hi.astype(np.float32)], axis=2)
    deq = (d_fp16.astype(np.float32)[:, :, None] * vals + m_fp16.astype(np.float32)[:, :, None]).reshape(rows, cols)
    return GGML_Q4_1, raw, deq


def make_q5_0_tensor(rng: np.random.Generator, rows: int, cols: int, scale: float = 0.05) -> Tuple[int, bytes, np.ndarray]:
    """Generate valid Q5_0 (22 B / 32: fp16 d, uint32 qh, uint8 qs[16]) matching dense_transformer.hpp."""
    assert cols % 32 == 0
    nblk = cols // 32
    d_fp16 = (rng.uniform(0.5, 1.0, size=(rows, nblk)) * (scale / 8.0)).astype(np.float16)
    qh = rng.integers(0, 1 << 32, size=(rows, nblk), dtype=np.uint32)
    lo = rng.integers(0, 16, size=(rows, nblk, 16), dtype=np.uint8)
    hi = rng.integers(0, 16, size=(rows, nblk, 16), dtype=np.uint8)
    packed = (lo | (hi << 4)).astype(np.uint8)
    d_bytes = np.frombuffer(d_fp16.tobytes(), dtype=np.uint8).reshape(rows, nblk, 2)
    qh_bytes = np.frombuffer(qh.tobytes(), dtype=np.uint8).reshape(rows, nblk, 4)
    raw = np.concatenate([d_bytes, qh_bytes, packed], axis=2).tobytes()
    shifts = np.arange(16, dtype=np.uint32)
    xh0 = (((qh[:, :, None] >> shifts) & 1) << 4).astype(np.int32)
    xh1 = (((qh[:, :, None] >> (shifts + 16)) & 1) << 4).astype(np.int32)
    x0 = (lo.astype(np.int32) | xh0) - 16
    x1 = (hi.astype(np.int32) | xh1) - 16
    vals = np.concatenate([x0, x1], axis=2).astype(np.float32)
    deq = (d_fp16.astype(np.float32)[:, :, None] * vals).reshape(rows, cols)
    return GGML_Q5_0, raw, deq


def make_q5_1_tensor(rng: np.random.Generator, rows: int, cols: int, scale: float = 0.05) -> Tuple[int, bytes, np.ndarray]:
    """Generate valid Q5_1 (24 B / 32: fp16 d, fp16 m, uint32 qh, uint8 qs[16]) matching dense_transformer.hpp."""
    assert cols % 32 == 0
    nblk = cols // 32
    d_fp16 = (rng.uniform(0.5, 1.0, size=(rows, nblk)) * (scale / 8.0)).astype(np.float16)
    m_fp16 = (rng.uniform(-1.0, 1.0, size=(rows, nblk)) * (scale * 0.5)).astype(np.float16)
    qh = rng.integers(0, 1 << 32, size=(rows, nblk), dtype=np.uint32)
    lo = rng.integers(0, 16, size=(rows, nblk, 16), dtype=np.uint8)
    hi = rng.integers(0, 16, size=(rows, nblk, 16), dtype=np.uint8)
    packed = (lo | (hi << 4)).astype(np.uint8)
    d_bytes = np.frombuffer(d_fp16.tobytes(), dtype=np.uint8).reshape(rows, nblk, 2)
    m_bytes = np.frombuffer(m_fp16.tobytes(), dtype=np.uint8).reshape(rows, nblk, 2)
    qh_bytes = np.frombuffer(qh.tobytes(), dtype=np.uint8).reshape(rows, nblk, 4)
    raw = np.concatenate([d_bytes, m_bytes, qh_bytes, packed], axis=2).tobytes()
    shifts = np.arange(16, dtype=np.uint32)
    xh0 = (((qh[:, :, None] >> shifts) & 1) << 4).astype(np.int32)
    xh1 = (((qh[:, :, None] >> (shifts + 16)) & 1) << 4).astype(np.int32)
    x0 = (lo.astype(np.int32) | xh0).astype(np.float32)
    x1 = (hi.astype(np.int32) | xh1).astype(np.float32)
    vals = np.concatenate([x0, x1], axis=2)
    deq = (d_fp16.astype(np.float32)[:, :, None] * vals + m_fp16.astype(np.float32)[:, :, None]).reshape(rows, cols)
    return GGML_Q5_1, raw, deq


def make_iq4_nl_tensor(rng: np.random.Generator, rows: int, cols: int, scale: float = 0.05) -> Tuple[int, bytes, np.ndarray]:
    assert cols % 32 == 0
    nblk = cols // 32
    d_fp16 = (rng.uniform(0.5, 1.0, size=(rows, nblk)) * (scale / 64.0)).astype(np.float16)
    lo = rng.integers(0, 16, size=(rows, nblk, 16), dtype=np.uint8)
    hi = rng.integers(0, 16, size=(rows, nblk, 16), dtype=np.uint8)
    packed = (lo | (hi << 4)).astype(np.uint8)
    d_bytes = np.frombuffer(d_fp16.tobytes(), dtype=np.uint8).reshape(rows, nblk, 2)
    raw = np.concatenate([d_bytes, packed], axis=2).tobytes()
    vals = np.concatenate([KVALUES_IQ4NL[lo], KVALUES_IQ4NL[hi]], axis=2)
    deq = (d_fp16.astype(np.float32)[:, :, None] * vals).reshape(rows, cols)
    return GGML_IQ4_NL, raw, deq


def make_q3_k_tensor(rng: np.random.Generator, rows: int, cols: int, scale: float = 0.05) -> Tuple[int, bytes, np.ndarray]:
    """Generate valid Q3_K (110 B / 256) blocks and exact dequant matching dense_transformer.hpp:299-327."""
    assert cols % 256 == 0
    nblk = cols // 256
    hm = rng.integers(0, 256, size=(rows, nblk, 32), dtype=np.uint8)
    qs = rng.integers(0, 256, size=(rows, nblk, 64), dtype=np.uint8)
    sc = rng.integers(0, 256, size=(rows, nblk, 12), dtype=np.uint8)
    d_fp16 = (rng.uniform(0.5, 1.0, size=(rows, nblk)) * (scale / 64.0)).astype(np.float16)
    d_bytes = np.frombuffer(d_fp16.tobytes(), dtype=np.uint8).reshape(rows, nblk, 2)
    raw = np.concatenate([hm, qs, sc, d_bytes], axis=2).tobytes()

    # Exact dequant matching dense_transformer.hpp:299-327
    d_all = d_fp16.astype(np.float32)  # (rows, nblk)
    deq = np.zeros((rows, nblk, 256), dtype=np.float32)
    for sb in range(16):
        if sb < 8:
            lo4 = (sc[:, :, sb] & 0x0F).astype(np.int32)
        else:
            lo4 = ((sc[:, :, sb - 8] >> 4) & 0x0F).astype(np.int32)
        hi2 = (((sc[:, :, 8 + (sb & 3)] >> (2 * (sb >> 2))) & 0x03).astype(np.int32)) << 4
        dl = d_all * ((lo4 | hi2) - 32).astype(np.float32)  # (rows, nblk)
        half = sb >> 3
        j4 = (sb & 7) >> 1
        lo_hi = sb & 1
        qsh = j4 * 2
        hsh = half * 4 + j4
        qp = qs[:, :, half * 32 + lo_hi * 16 : half * 32 + lo_hi * 16 + 16]
        hp = hm[:, :, lo_hi * 16 : lo_hi * 16 + 16]
        q2 = ((qp >> qsh) & 3).astype(np.int32)
        h1 = ((hp >> hsh) & 1).astype(np.int32)
        deq[:, :, sb * 16 : sb * 16 + 16] = dl[:, :, None] * ((q2 | (h1 << 2)) - 4).astype(np.float32)
    return GGML_Q3_K, raw, deq.reshape(rows, cols)


def make_weight(rng: np.random.Generator, qtype: int, rows: int, cols: int, scale: float = 0.05) -> Tuple[int, bytes, np.ndarray]:
    if qtype == GGML_Q8_0:
        return make_q8_0_tensor(rng, rows, cols, scale)
    if qtype == GGML_Q4_0:
        return make_q4_0_tensor(rng, rows, cols, scale)
    if qtype == GGML_Q4_1:
        return make_q4_1_tensor(rng, rows, cols, scale)
    if qtype == GGML_Q5_0:
        return make_q5_0_tensor(rng, rows, cols, scale)
    if qtype == GGML_Q5_1:
        return make_q5_1_tensor(rng, rows, cols, scale)
    if qtype == GGML_IQ4_NL:
        return make_iq4_nl_tensor(rng, rows, cols, scale)
    if qtype == GGML_Q3_K:
        return make_q3_k_tensor(rng, rows, cols, scale)
    if qtype == GGML_F32:
        return make_f32_tensor(rng, (rows, cols), scale)
    raise ValueError(f"Unsupported qtype {qtype}")


def write_gguf(path: str, kv_items: List[Tuple[str, int, object]],
               tensors: List[Tuple[str, List[int], int, bytes]]) -> None:
    """Write a valid GGUF v3 file with 32-byte aligned tensor data."""
    hdr = bytearray()
    hdr.extend(GGUF_MAGIC)
    hdr.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_items)))

    for k, vtype, val in kv_items:
        hdr.extend(_pack_str(k))
        hdr.extend(struct.pack("<I", vtype))
        if vtype == GGUF_TYPE_UINT32:
            hdr.extend(struct.pack("<I", int(val)))
        elif vtype == GGUF_TYPE_FLOAT32:
            hdr.extend(struct.pack("<f", float(val)))
        elif vtype == GGUF_TYPE_BOOL:
            hdr.extend(struct.pack("<B", 1 if val else 0))
        elif vtype == GGUF_TYPE_STRING:
            hdr.extend(_pack_str(str(val)))
        elif vtype == GGUF_TYPE_ARRAY:
            elem_type, elems = val
            hdr.extend(struct.pack("<IQ", elem_type, len(elems)))
            if elem_type == GGUF_TYPE_STRING:
                for s in elems:
                    hdr.extend(_pack_str(str(s)))
            elif elem_type == GGUF_TYPE_UINT32:
                for u in elems:
                    hdr.extend(struct.pack("<I", int(u)))
            elif elem_type == GGUF_TYPE_FLOAT32:
                for item in elems:
                    hdr.extend(struct.pack("<f", float(item)))
            else:
                raise ValueError(f"Unsupported array elem_type {elem_type}")
        else:
            raise ValueError(f"Unsupported kv vtype {vtype}")

    # Compute 32-byte aligned tensor offsets
    offsets: List[int] = []
    cur_off = 0
    for _, _, _, raw in tensors:
        offsets.append(cur_off)
        cur_off += len(raw)
        rem = cur_off % GGUF_ALIGN
        if rem != 0:
            cur_off += GGUF_ALIGN - rem

    for (name, dims, qtype, _), off in zip(tensors, offsets):
        hdr.extend(_pack_str(name))
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims:
            hdr.extend(struct.pack("<Q", int(d)))
        hdr.extend(struct.pack("<IQ", qtype, off))

    _pad_to(hdr, GGUF_ALIGN)

    with open(path, "wb") as f:
        f.write(hdr)
        for _, _, _, raw in tensors:
            f.write(raw)
            rem = len(raw) % GGUF_ALIGN
            if rem != 0:
                f.write(b"\x00" * (GGUF_ALIGN - rem))


# ---------------------------------------------------------------------------
# Exact FP32 Reference Forward Pass
# ---------------------------------------------------------------------------

def rms_norm(x: np.ndarray, w: Optional[np.ndarray], eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    y = x / np.sqrt(ms + np.float32(eps))
    return y * w if w is not None else y


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))


def compute_rope_cos_sin(max_seq: int, head_dim: int, base: float, scale: float = 1.0,
                         scaling_type: str = "", orig_ctx: int = 0,
                         rope_factors: Optional[np.ndarray] = None,
                         rot_dim: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Exact match to DenseConfig::compute_rope_cos_sin in dense_transformer.hpp:966-1015."""
    hd2 = head_dim // 2
    rot_pairs = (rot_dim // 2) if (0 < rot_dim < head_dim) else hd2
    cos_t = np.ones((max_seq, hd2), dtype=np.float32)
    sin_t = np.zeros((max_seq, hd2), dtype=np.float32)
    is_yarn = (rope_factors is None and scaling_type == "yarn" and scale > 1.0)
    yarn_low = 0.0
    yarn_high = float(max(0, rot_pairs - 1))
    mscale = 1.0
    if is_yarn:
        two_pi = 2.0 * math.pi
        n_ctx_orig = float(orig_ctx) if orig_ctx > 0 else float(max_seq)
        log_base = math.log(float(base))
        def corr_dim(n_rot: float) -> float:
            return float(head_dim) * math.log(n_ctx_orig / (n_rot * two_pi)) / (2.0 * log_base)
        yarn_low = max(0.0, math.floor(corr_dim(32.0)))
        yarn_high = min(float(max(0, rot_pairs - 1)), math.ceil(corr_dim(1.0)))
        mscale = 0.1 * math.log(float(scale)) + 1.0

    for pos in range(max_seq):
        for i in range(rot_pairs):
            freq = float(base) ** (-2.0 * float(i) / float(head_dim))
            if rope_factors is not None:
                fac = float(rope_factors[i]) if float(rope_factors[i]) > 0.0 else 1.0
                ang = float(pos) * (freq / fac)
            elif is_yarn:
                denom = max(0.001, yarn_high - yarn_low)
                y = (float(i) - yarn_low) / denom
                ramp = 0.0 if y < 0.0 else (1.0 if y > 1.0 else y)
                extrap_mix = 1.0 - ramp
                eff_freq = freq * ((1.0 - extrap_mix) / float(scale) + extrap_mix)
                ang = float(pos) * eff_freq
            else:
                p = float(pos) / (float(scale) if scale > 0.0 else 1.0)
                ang = p * freq
            cos_t[pos, i] = np.float32(math.cos(ang) * mscale)
            sin_t[pos, i] = np.float32(math.sin(ang) * mscale)
    return cos_t, sin_t


def apply_rope(x: np.ndarray, pos: int, cos_t: np.ndarray, sin_t: np.ndarray, neox: bool) -> np.ndarray:
    # x: (n_heads, head_dim)
    hd = x.shape[-1]
    hd2 = hd // 2
    c = cos_t[pos]  # (hd2,)
    s = sin_t[pos]  # (hd2,)
    out = x.copy()
    if neox:
        x0 = x[:, :hd2]
        x1 = x[:, hd2:]
        out[:, :hd2] = x0 * c - x1 * s
        out[:, hd2:] = x0 * s + x1 * c
    else:
        x0 = x[:, 0::2]
        x1 = x[:, 1::2]
        out[:, 0::2] = x0 * c - x1 * s
        out[:, 1::2] = x0 * s + x1 * c
    return out


def quant_dequant_kv_q4_0(arr: np.ndarray) -> np.ndarray:
    """Exact Q4_0 KV round-trip matching @dt_store_q4_0_kv_blk / @pd_store_q4_0_kv_blk."""
    orig_shape = arr.shape
    x = arr.astype(np.float32, copy=False).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    d = (amax / np.float32(7.0)).astype(np.float16).astype(np.float32)
    inv_d = np.where(d > 0.0, np.float32(1.0) / np.where(d > 0.0, d, np.float32(1.0)), np.float32(0.0))
    scaled = np.clip(x * inv_d, np.float32(-8.0), np.float32(7.0))
    bias = np.where(scaled < 0.0, np.float32(-0.5), np.float32(0.5))
    qi = np.trunc(scaled + bias).astype(np.int32)
    q4 = np.clip(qi + 8, 0, 15)
    out = d * (q4 - 8).astype(np.float32)
    return out.reshape(orig_shape)


def run_fp32_reference(cfg: dict, weights: Dict[str, np.ndarray],
                       prompt_ids: List[int], n_decode_steps: int = 1,
                       vision_embeds: Optional[np.ndarray] = None,
                       kv_type: str = "f32") -> Tuple[List[np.ndarray], List[int]]:
    """Run exact FP32 forward pass for prompt prefill + n_decode_steps greedy decode steps."""
    arch = cfg["arch"]
    n_layer = cfg["n_layer"]
    n_embd = cfg["n_embd"]
    n_head = cfg["n_head"]
    rms_eps = cfg["rms_eps"]
    is_gemma = arch == "gemma4"
    neox = arch in ("gemma4", "phi3", "qwen2", "qwen3", "qwen3moe", "gpt-oss")
    res_scale = cfg.get("residual_scale", 1.0)
    ple_dim = cfg.get("ple_dim", 0)
    swa_window = cfg.get("swa_window", 0)
    swa_pattern = cfg.get("swa_pattern", [])
    shared_kv_layers = cfg.get("shared_kv_layers", 0)

    def layer_is_global(l: int) -> bool:
        if l < len(swa_pattern):
            return swa_pattern[l] == 0
        if arch == "gpt-oss" and swa_window > 0:
            return (l % 2) == 1
        return True

    def layer_head_dim(l: int) -> int:
        if not layer_is_global(l) and cfg.get("head_dim_swa", 0) > 0:
            return cfg["head_dim_swa"]
        return cfg["head_dim"]

    def layer_n_kv(l: int) -> int:
        nkv_pl = cfg.get("n_head_kv_per_layer")
        if nkv_pl:
            return nkv_pl[l]
        return cfg["n_head_kv"]

    def layer_kv_donor(l: int) -> int:
        if shared_kv_layers <= 0 or shared_kv_layers >= n_layer:
            return -1
        first_shared = n_layer - shared_kv_layers
        if l < first_shared:
            return -1
        ig = layer_is_global(l)
        for d in range(first_shared - 1, -1, -1):
            if layer_is_global(d) == ig:
                return d
        return -1

    # Embed scale
    if cfg.get("embedding_scale", 0.0) > 0.0:
        emb_scale = cfg["embedding_scale"]
    elif is_gemma:
        emb_scale = math.sqrt(float(n_embd))
    else:
        emb_scale = 1.0

    # Attention scale
    if cfg.get("attention_scale", 0.0) > 0.0:
        attn_scale_global = cfg["attention_scale"]
    elif is_gemma:
        attn_scale_global = 1.0
    else:
        attn_scale_global = 1.0 / math.sqrt(float(cfg["head_dim"]))

    # Logit scale (Granite divides by meta_logit_scale)
    if arch == "granite" and cfg.get("logit_scale", 0.0) > 0.0:
        logit_scale = 1.0 / cfg["logit_scale"]
    else:
        logit_scale = cfg.get("logit_scale", 1.0) or 1.0

    # Precompute RoPE tables per layer
    max_seq = 256
    rope_factors = weights.get("rope_factors_short.weight")
    rope_tables = []
    for l in range(n_layer):
        is_g = layer_is_global(l)
        hd = layer_head_dim(l)
        base = cfg["rope_freq_base"] if is_g else cfg.get("rope_freq_base_swa", cfg["rope_freq_base"])
        rdim = cfg.get("rope_dim_count", 0) if is_g else cfg.get("rope_dim_count_swa", 0)
        sc_type = cfg.get("rope_scaling_type", "")
        sc_fac = cfg.get("rope_scaling_factor", 1.0)
        orig_ctx = cfg.get("rope_orig_ctx_len", 0)
        rope_tables.append(compute_rope_cos_sin(max_seq, hd, base, sc_fac, sc_type, orig_ctx, rope_factors, rdim))

    # KV caches: list of [K_list, V_list] per layer
    k_cache: List[List[np.ndarray]] = [[] for _ in range(n_layer)]
    v_cache: List[List[np.ndarray]] = [[] for _ in range(n_layer)]

    tok_embd = weights["token_embd.weight"]  # (vocab, n_embd)
    out_norm = weights["output_norm.weight"]
    out_w = weights["output.weight"]

    def step_token(tok_id: int, pos: int, emb_override: Optional[np.ndarray] = None) -> np.ndarray:
        if emb_override is not None:
            x = emb_override.astype(np.float32).copy()
        else:
            x = tok_embd[tok_id].astype(np.float32) * np.float32(emb_scale)

        # Gemma 4 PLE input prep at layer 0 (before layer 0 modifies x)
        ple_in = None
        if ple_dim > 0:
            ple_tok_row = weights["per_layer_token_embd.weight"][tok_id].astype(np.float32) * np.float32(math.sqrt(ple_dim))
            ple_tok = ple_tok_row.reshape(n_layer, ple_dim)
            ple_proj = (weights["per_layer_model_proj.weight"] @ x).reshape(n_layer, ple_dim)
            ple_proj_scaled = ple_proj * np.float32(1.0 / math.sqrt(float(n_embd)))
            ple_nw = weights["per_layer_proj_norm.weight"]
            ple_in = np.zeros((n_layer, ple_dim), dtype=np.float32)
            inv_s2 = np.float32(1.0 / math.sqrt(2.0))
            for l in range(n_layer):
                ple_in[l] = (ple_tok[l] + rms_norm(ple_proj_scaled[l], ple_nw, rms_eps)) * inv_s2

        for l in range(n_layer):
            pfx = f"blk.{l}."
            hd = layer_head_dim(l)
            n_kv = layer_n_kv(l)
            donor = layer_kv_donor(l)
            is_g = layer_is_global(l)

            # Pre-attention norm (omitted on OLMo-2 Post-Norm-only)
            h = rms_norm(x, weights[pfx + "attn_norm.weight"], rms_eps) if (pfx + "attn_norm.weight") in weights else x

            # Q projection (+ optional bias)
            q_flat = weights[pfx + "attn_q.weight"] @ h
            if (pfx + "attn_q.bias") in weights:
                q_flat = q_flat + weights[pfx + "attn_q.bias"]
            q = q_flat.reshape(n_head, hd)

            if donor >= 0:
                k_hist = k_cache[donor]
                v_hist = v_cache[donor]
            else:
                k_flat = weights[pfx + "attn_k.weight"] @ h
                if (pfx + "attn_k.bias") in weights:
                    k_flat = k_flat + weights[pfx + "attn_k.bias"]
                k_raw = k_flat.reshape(n_kv, hd)
                k_eq_v = (pfx + "attn_v.weight") not in weights
                if k_eq_v:
                    v_raw = k_raw.copy()
                else:
                    v_flat = weights[pfx + "attn_v.weight"] @ h
                    if (pfx + "attn_v.bias") in weights:
                        v_flat = v_flat + weights[pfx + "attn_v.bias"]
                    v_raw = v_flat.reshape(n_kv, hd)
                if is_gemma:
                    v_raw = rms_norm(v_raw, None, rms_eps)  # parameter-free V-Norm

                # QK-Norm
                if arch == "olmo2":
                    # Whole-vector QK-Norm
                    q = rms_norm(q.reshape(-1), weights[pfx + "attn_q_norm.weight"], rms_eps).reshape(n_head, hd)
                    k_raw = rms_norm(k_raw.reshape(-1), weights[pfx + "attn_k_norm.weight"], rms_eps).reshape(n_kv, hd)
                elif (pfx + "attn_q_norm.weight") in weights:
                    q = rms_norm(q, weights[pfx + "attn_q_norm.weight"], rms_eps)
                    k_raw = rms_norm(k_raw, weights[pfx + "attn_k_norm.weight"], rms_eps)

                cos_t, sin_t = rope_tables[l]
                q = apply_rope(q, pos, cos_t, sin_t, neox)
                k_rot = apply_rope(k_raw, pos, cos_t, sin_t, neox)
                if kv_type == "q4_0":
                    k_rot = quant_dequant_kv_q4_0(k_rot)
                    v_raw = quant_dequant_kv_q4_0(v_raw)
                k_cache[l].append(k_rot)
                v_cache[l].append(v_raw)
                k_hist = k_cache[l]
                v_hist = v_cache[l]

            if donor >= 0:
                # Still apply Q-norm and RoPE to Q on shared-KV layer!
                if (pfx + "attn_q_norm.weight") in weights:
                    q = rms_norm(q, weights[pfx + "attn_q_norm.weight"], rms_eps)
                cos_t, sin_t = rope_tables[l]
                q = apply_rope(q, pos, cos_t, sin_t, neox)

            # Attention over KV history (with SWA window if applicable)
            n_kv_eff = k_hist[0].shape[0]
            group = n_head // n_kv_eff
            start_t = 0
            if not is_g and swa_window > 0:
                start_t = max(0, pos - swa_window + 1)
            scale_a = attn_scale_global if (is_gemma or cfg.get("attention_scale", 0.0) > 0.0) else (1.0 / math.sqrt(float(hd)))
            attn_sinks = weights.get(pfx + "attn_sinks.weight", None)
            attn_out = np.zeros((n_head, hd), dtype=np.float32)
            for h_i in range(n_head):
                kv_i = h_i // group
                ks = np.stack([k_hist[t][kv_i] for t in range(start_t, pos + 1)], axis=0)  # (T, hd)
                vs = np.stack([v_hist[t][kv_i] for t in range(start_t, pos + 1)], axis=0)  # (T, hd)
                scores = (ks @ q[h_i]) * np.float32(scale_a)
                if attn_sinks is not None:
                    s_val = np.float32(attn_sinks[h_i])
                    mx_s = max(float(np.max(scores)), float(s_val))
                    exps = np.exp(scores - np.float32(mx_s))
                    denom = float(np.sum(exps)) + math.exp(float(s_val) - mx_s)
                    probs = exps / np.float32(denom)
                else:
                    scores = scores - np.max(scores)
                    probs = np.exp(scores)
                    probs = probs / np.sum(probs)
                attn_out[h_i] = probs @ vs

            o_proj = weights[pfx + "attn_output.weight"] @ attn_out.reshape(-1)
            if (pfx + "attn_output.bias") in weights:
                o_proj = o_proj + weights[pfx + "attn_output.bias"]
            if (pfx + "post_attention_norm.weight") in weights:
                o_proj = rms_norm(o_proj, weights[pfx + "post_attention_norm.weight"], rms_eps)
            x = x + np.float32(res_scale) * o_proj

            # FFN (Dense or MoE)
            h_ff = rms_norm(x, weights[pfx + "ffn_norm.weight"], rms_eps) if (pfx + "ffn_norm.weight") in weights else x
            if (pfx + "ffn_gate_exps.weight") in weights:
                w_router = weights[pfx + "ffn_gate_inp.weight"]
                r_logits = (w_router @ h_ff).astype(np.float32)
                if (pfx + "ffn_gate_inp.bias") in weights:
                    r_logits = r_logits + weights[pfx + "ffn_gate_inp.bias"]
                k_used = int(cfg["n_expert_used"])
                if arch == "gpt-oss":
                    tmp = r_logits.copy()
                    top_ids = []
                    top_vals = []
                    for _ in range(k_used):
                        bi = int(np.argmax(tmp))
                        top_ids.append(bi)
                        top_vals.append(float(tmp[bi]))
                        tmp[bi] = -1.0e30
                    tv = np.array(top_vals, dtype=np.float32)
                    tv = np.exp(tv - np.max(tv))
                    top_wts_arr = (tv / np.sum(tv)).astype(np.float32)
                else:
                    r_logits = r_logits - np.max(r_logits)
                    r_probs = np.exp(r_logits)
                    r_probs = (r_probs / np.sum(r_probs)).astype(np.float32)
                    tmp = r_probs.copy()
                    top_ids = []
                    top_wts = []
                    for _ in range(k_used):
                        bi = int(np.argmax(tmp))
                        top_ids.append(bi)
                        top_wts.append(float(tmp[bi]))
                        tmp[bi] = -1.0e30
                    top_wts_arr = np.array(top_wts, dtype=np.float32)
                    if cfg.get("norm_top_k_prob", True) and float(np.sum(top_wts_arr)) > 0.0:
                        top_wts_arr = top_wts_arr / np.sum(top_wts_arr)
                wg_exps = weights[pfx + "ffn_gate_exps.weight"]
                wu_exps = weights[pfx + "ffn_up_exps.weight"]
                wd_exps = weights[pfx + "ffn_down_exps.weight"]
                bg_exps = weights.get(pfx + "ffn_gate_exps.bias", None)
                bu_exps = weights.get(pfx + "ffn_up_exps.bias", None)
                bd_exps = weights.get(pfx + "ffn_down_exps.bias", None)
                ff_out = np.zeros(n_embd, dtype=np.float32)
                for slot_k, eid in enumerate(top_ids):
                    g_e = wg_exps[eid] @ h_ff
                    u_e = wu_exps[eid] @ h_ff
                    if bg_exps is not None:
                        g_e = g_e + bg_exps[eid]
                    if bu_exps is not None:
                        u_e = u_e + bu_exps[eid]
                    if arch == "gpt-oss":
                        gc = np.minimum(g_e, np.float32(7.0))
                        uc = np.clip(u_e, np.float32(-7.0), np.float32(7.0))
                        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(-1.702) * gc))
                        a_e = gc * sig * (uc + np.float32(1.0))
                    else:
                        a_e = silu(g_e) * u_e
                    d_e = wd_exps[eid] @ a_e
                    if bd_exps is not None:
                        d_e = d_e + bd_exps[eid]
                    ff_out = ff_out + top_wts_arr[slot_k] * d_e
            else:
                gate = weights[pfx + "ffn_gate.weight"] @ h_ff
                up = weights[pfx + "ffn_up.weight"] @ h_ff
                act = (gelu_tanh(gate) if is_gemma else silu(gate)) * up
                ff_out = weights[pfx + "ffn_down.weight"] @ act
            if (pfx + "post_ffw_norm.weight") in weights:
                ff_out = rms_norm(ff_out, weights[pfx + "post_ffw_norm.weight"], rms_eps)
            x = x + np.float32(res_scale) * ff_out

            # Gemma 4 PLE per-layer gate -> proj -> post_norm -> residual
            if ple_in is not None and (pfx + "inp_gate.weight") in weights:
                pg = weights[pfx + "inp_gate.weight"] @ x
                pg = gelu_tanh(pg) * ple_in[l]
                pp = weights[pfx + "proj.weight"] @ pg
                if (pfx + "post_norm.weight") in weights:
                    pp = rms_norm(pp, weights[pfx + "post_norm.weight"], rms_eps)
                x = x + pp

            # Gemma 4 layer_output_scale
            if (pfx + "layer_output_scale.weight") in weights:
                x = x * weights[pfx + "layer_output_scale.weight"][0]

        x_final = rms_norm(x, out_norm, rms_eps)
        logits = (out_w @ x_final) * np.float32(logit_scale)
        return logits.astype(np.float32)

    # Prefill all prompt tokens (with optional vision embeddings inserted after prompt_ids[0])
    logits = None
    pos = 0
    if vision_embeds is not None:
        if len(prompt_ids) > 0:
            logits = step_token(prompt_ids[0], pos)
            pos += 1
        for vi in range(vision_embeds.shape[0]):
            logits = step_token(0, pos, emb_override=vision_embeds[vi])
            pos += 1
        for tid in prompt_ids[1:]:
            logits = step_token(tid, pos)
            pos += 1
    else:
        for tid in prompt_ids:
            logits = step_token(tid, pos)
            pos += 1
    assert logits is not None
    step_logits = [logits]
    cur_tok = int(np.argmax(logits))
    gen_ids = [cur_tok]

    # Decode steps
    for _ in range(n_decode_steps):
        logits = step_token(cur_tok, pos)
        step_logits.append(logits)
        cur_tok = int(np.argmax(logits))
        gen_ids.append(cur_tok)
        pos += 1

    return step_logits, gen_ids


# ---------------------------------------------------------------------------
# 6 Synthetic Model Builders
# ---------------------------------------------------------------------------

def _base_kv(arch: str, n_layer: int, n_embd: int, n_ff: int, n_head: int,
             n_head_kv, head_dim: int, vocab: int, rms_eps: float = 1e-5,
             rope_base: float = 10000.0, ctx_len: int = 256) -> List[Tuple[str, int, object]]:
    tokens = ["<unk>", "<s>", "</s>"] + [f"t{i}" for i in range(3, vocab)]
    kv = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, n_layer),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, n_embd),
        (f"{arch}.feed_forward_length", GGUF_TYPE_UINT32, n_ff),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, n_head),
        (f"{arch}.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, rms_eps),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, ctx_len),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, rope_base),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
        ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, 1),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 2),
    ]
    if isinstance(n_head_kv, list):
        kv.append((f"{arch}.attention.head_count_kv", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, n_head_kv)))
    else:
        kv.append((f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, int(n_head_kv)))
    return kv


def build_synth_model(name: str, seed: int) -> Tuple[dict, List[Tuple[str, int, object]], List[Tuple[str, List[int], int, bytes]], Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    vocab = 256
    n_embd = 256
    n_ff = 256
    n_head = 4
    n_head_kv = 2
    head_dim = 64
    rms_eps = 1e-5
    tensors: List[Tuple[str, List[int], int, bytes]] = []
    weights: Dict[str, np.ndarray] = {}

    def add_2d(tname: str, qtype: int, rows: int, cols: int, scale: float = 0.05, store_ref: bool = True) -> np.ndarray:
        qt, raw, deq = make_weight(rng, qtype, rows, cols, scale)
        tensors.append((tname, [cols, rows], qt, raw))
        if store_ref:
            weights[tname] = deq
        return deq

    def add_1d(tname: str, length: int, scale: float = 0.05, bias: float = 1.0) -> np.ndarray:
        qt, raw, arr = make_f32_tensor(rng, (length,), scale=scale, bias=bias)
        tensors.append((tname, [length], qt, raw))
        weights[tname] = arr
        return arr

    def add_3d_exps(tname: str, qtype: int, n_exp: int, rows: int, cols: int, scale: float = 0.05) -> np.ndarray:
        raw_parts = []
        deq_list = []
        qt_out = qtype
        for _ in range(n_exp):
            qt_out, raw_e, deq_e = make_weight(rng, qtype, rows, cols, scale)
            raw_parts.append(raw_e)
            deq_list.append(deq_e)
        tensors.append((tname, [cols, rows, n_exp], qt_out, b"".join(raw_parts)))
        deq_3d = np.stack(deq_list, axis=0)
        weights[tname] = deq_3d
        return deq_3d

    if name == "synth_q40_iq4nl_q3k":
        # 3 layers so each fused Gate+Up+Act+Q8_1 kernel (Q4_0 / IQ4_NL / Q3_K) is exercised live
        arch, n_layer = "llama", 3
        kv = _base_kv(arch, n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, vocab, rms_eps)
        cfg = dict(arch=arch, n_layer=n_layer, n_embd=n_embd, n_ff=n_ff, n_head=n_head,
                   n_head_kv=n_head_kv, head_dim=head_dim, rms_eps=rms_eps, rope_freq_base=10000.0)
        add_2d("token_embd.weight", GGML_Q4_0, vocab, n_embd, scale=0.2)
        ffn_qtypes = [GGML_Q4_0, GGML_IQ4_NL, GGML_Q3_K]
        for l in range(n_layer):
            p = f"blk.{l}."
            fqt = ffn_qtypes[l]
            add_1d(p + "attn_norm.weight", n_embd)
            add_2d(p + "attn_q.weight", GGML_Q4_0, n_head * head_dim, n_embd)
            add_2d(p + "attn_k.weight", GGML_IQ4_NL, n_head_kv * head_dim, n_embd)
            add_2d(p + "attn_v.weight", GGML_Q3_K, n_head_kv * head_dim, n_embd)
            add_2d(p + "attn_output.weight", GGML_Q4_0, n_embd, n_head * head_dim)
            add_1d(p + "ffn_norm.weight", n_embd)
            add_2d(p + "ffn_gate.weight", fqt, n_ff, n_embd)
            add_2d(p + "ffn_up.weight", fqt, n_ff, n_embd)
            add_2d(p + "ffn_down.weight", fqt, n_embd, n_ff)
        add_1d("output_norm.weight", n_embd)
        add_2d("output.weight", GGML_Q8_0, vocab, n_embd, scale=0.1)

    elif name in ("synth_kv_q4_0", "synth_kv_q4_0_nosplit"):
        return build_synth_model("synth_q40_iq4nl_q3k", seed)
    elif name == "synth_kv_q4_0_neox128":
        # 2-layer qwen2 (NeoX RoPE, head_dim=128) exercising Q4_0 KV store LDS barrier on Wave32/Wave64
        arch, n_layer = "qwen2", 2
        hd128, nh4, nkv2, emb512, ff1024 = 128, 4, 2, 512, 1024
        kv = _base_kv(arch, n_layer, emb512, ff1024, nh4, nkv2, hd128, vocab, rms_eps)
        cfg = dict(arch=arch, n_layer=n_layer, n_embd=emb512, n_ff=ff1024, n_head=nh4,
                   n_head_kv=nkv2, head_dim=hd128, rms_eps=rms_eps, rope_freq_base=10000.0)
        add_2d("token_embd.weight", GGML_Q8_0, vocab, emb512, scale=0.2)
        for l in range(n_layer):
            p = f"blk.{l}."
            add_1d(p + "attn_norm.weight", emb512)
            add_2d(p + "attn_q.weight", GGML_Q8_0, nh4 * hd128, emb512)
            add_2d(p + "attn_k.weight", GGML_Q8_0, nkv2 * hd128, emb512)
            add_2d(p + "attn_v.weight", GGML_Q8_0, nkv2 * hd128, emb512)
            add_2d(p + "attn_output.weight", GGML_Q8_0, emb512, nh4 * hd128)
            add_1d(p + "ffn_norm.weight", emb512)
            add_2d(p + "ffn_gate.weight", GGML_Q8_0, ff1024, emb512)
            add_2d(p + "ffn_up.weight", GGML_Q8_0, ff1024, emb512)
            add_2d(p + "ffn_down.weight", GGML_Q8_0, emb512, ff1024)
        add_1d("output_norm.weight", emb512)
        add_2d("output.weight", GGML_Q8_0, vocab, emb512, scale=0.1)
    elif name == "synth_q41_q50_q51":
        # 3 layers exercising all 6 new GPU DP4A kernels (Q4_1 / Q5_0 / Q5_1 GEMV + prefill GEMM)
        arch, n_layer = "llama", 3
        kv = _base_kv(arch, n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, vocab, rms_eps)
        cfg = dict(arch=arch, n_layer=n_layer, n_embd=n_embd, n_ff=n_ff, n_head=n_head,
                   n_head_kv=n_head_kv, head_dim=head_dim, rms_eps=rms_eps, rope_freq_base=10000.0)
        add_2d("token_embd.weight", GGML_Q4_1, vocab, n_embd, scale=0.2)
        ffn_qtypes = [GGML_Q4_1, GGML_Q5_0, GGML_Q5_1]
        for l in range(n_layer):
            p = f"blk.{l}."
            fqt = ffn_qtypes[l]
            add_1d(p + "attn_norm.weight", n_embd)
            add_2d(p + "attn_q.weight", GGML_Q4_1, n_head * head_dim, n_embd)
            add_2d(p + "attn_k.weight", GGML_Q5_0, n_head_kv * head_dim, n_embd)
            add_2d(p + "attn_v.weight", GGML_Q5_1, n_head_kv * head_dim, n_embd)
            add_2d(p + "attn_output.weight", GGML_Q4_1, n_embd, n_head * head_dim)
            add_1d(p + "ffn_norm.weight", n_embd)
            add_2d(p + "ffn_gate.weight", fqt, n_ff, n_embd)
            add_2d(p + "ffn_up.weight", fqt, n_ff, n_embd)
            add_2d(p + "ffn_down.weight", fqt, n_embd, n_ff)
        add_1d("output_norm.weight", n_embd)
        add_2d("output.weight", GGML_Q5_1, vocab, n_embd, scale=0.1)

    elif name == "synth_mistral3_yarn":
        arch, n_layer = "mistral3", 2
        kv = _base_kv(arch, n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, vocab, rms_eps, rope_base=1000000.0)
        kv.extend([
            (f"{arch}.rope.scaling.type", GGUF_TYPE_STRING, "yarn"),
            (f"{arch}.rope.scaling.factor", GGUF_TYPE_FLOAT32, 4.0),
            (f"{arch}.rope.scaling.original_context_length", GGUF_TYPE_UINT32, 128),
        ])
        cfg = dict(arch=arch, n_layer=n_layer, n_embd=n_embd, n_ff=n_ff, n_head=n_head,
                   n_head_kv=n_head_kv, head_dim=head_dim, rms_eps=rms_eps, rope_freq_base=1000000.0,
                   rope_scaling_type="yarn", rope_scaling_factor=4.0, rope_orig_ctx_len=128)
        add_2d("token_embd.weight", GGML_Q8_0, vocab, n_embd, scale=0.2)
        for l in range(n_layer):
            p = f"blk.{l}."
            add_1d(p + "attn_norm.weight", n_embd)
            add_2d(p + "attn_q.weight", GGML_Q8_0, n_head * head_dim, n_embd)
            add_2d(p + "attn_k.weight", GGML_Q8_0, n_head_kv * head_dim, n_embd)
            add_2d(p + "attn_v.weight", GGML_Q8_0, n_head_kv * head_dim, n_embd)
            add_2d(p + "attn_output.weight", GGML_Q8_0, n_embd, n_head * head_dim)
            add_1d(p + "ffn_norm.weight", n_embd)
            add_2d(p + "ffn_gate.weight", GGML_Q8_0, n_ff, n_embd)
            add_2d(p + "ffn_up.weight", GGML_Q8_0, n_ff, n_embd)
            add_2d(p + "ffn_down.weight", GGML_Q8_0, n_embd, n_ff)
        add_1d("output_norm.weight", n_embd)
        add_2d("output.weight", GGML_Q8_0, vocab, n_embd, scale=0.1)

    elif name == "synth_granite":
        arch, n_layer = "granite", 2
        kv = _base_kv(arch, n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, vocab, rms_eps)
        kv.extend([
            (f"{arch}.embedding_scale", GGUF_TYPE_FLOAT32, 12.0),
            (f"{arch}.attention.scale", GGUF_TYPE_FLOAT32, 0.125),
            (f"{arch}.residual_scale", GGUF_TYPE_FLOAT32, 0.22),
            (f"{arch}.logit_scale", GGUF_TYPE_FLOAT32, 16.0),
        ])
        cfg = dict(arch=arch, n_layer=n_layer, n_embd=n_embd, n_ff=n_ff, n_head=n_head,
                   n_head_kv=n_head_kv, head_dim=head_dim, rms_eps=rms_eps, rope_freq_base=10000.0,
                   embedding_scale=12.0, attention_scale=0.125, residual_scale=0.22, logit_scale=16.0)
        add_2d("token_embd.weight", GGML_Q8_0, vocab, n_embd, scale=0.05)
        for l in range(n_layer):
            p = f"blk.{l}."
            add_1d(p + "attn_norm.weight", n_embd)
            add_2d(p + "attn_q.weight", GGML_Q8_0, n_head * head_dim, n_embd)
            add_2d(p + "attn_k.weight", GGML_Q8_0, n_head_kv * head_dim, n_embd)
            add_2d(p + "attn_v.weight", GGML_Q8_0, n_head_kv * head_dim, n_embd)
            add_2d(p + "attn_output.weight", GGML_Q8_0, n_embd, n_head * head_dim)
            add_1d(p + "ffn_norm.weight", n_embd)
            add_2d(p + "ffn_gate.weight", GGML_Q8_0, n_ff, n_embd)
            add_2d(p + "ffn_up.weight", GGML_Q8_0, n_ff, n_embd)
            add_2d(p + "ffn_down.weight", GGML_Q8_0, n_embd, n_ff)
        add_1d("output_norm.weight", n_embd)
        add_2d("output.weight", GGML_Q8_0, vocab, n_embd, scale=0.1)

    elif name == "synth_phi3_longrope":
        arch, n_layer = "phi3", 2
        kv = _base_kv(arch, n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, vocab, rms_eps)
        cfg = dict(arch=arch, n_layer=n_layer, n_embd=n_embd, n_ff=n_ff, n_head=n_head,
                   n_head_kv=n_head_kv, head_dim=head_dim, rms_eps=rms_eps, rope_freq_base=10000.0)
        add_2d("token_embd.weight", GGML_Q8_0, vocab, n_embd, scale=0.2)
        add_1d("rope_factors_short.weight", head_dim // 2, scale=0.15, bias=1.25)
        q_dim = n_head * head_dim
        kv_dim = n_head_kv * head_dim
        for l in range(n_layer):
            p = f"blk.{l}."
            add_1d(p + "attn_norm.weight", n_embd)
            # Fused attn_qkv.weight (virtual split in dense_transformer.hpp)
            qkv_deq = add_2d(p + "attn_qkv.weight", GGML_Q8_0, q_dim + 2 * kv_dim, n_embd, store_ref=False)
            weights[p + "attn_q.weight"] = qkv_deq[:q_dim]
            weights[p + "attn_k.weight"] = qkv_deq[q_dim : q_dim + kv_dim]
            weights[p + "attn_v.weight"] = qkv_deq[q_dim + kv_dim :]
            add_2d(p + "attn_output.weight", GGML_Q8_0, n_embd, q_dim)
            add_1d(p + "ffn_norm.weight", n_embd)
            # Fused ffn_up.weight = [gate; up] (2 * n_ff rows)
            gu_deq = add_2d(p + "ffn_up.weight", GGML_Q8_0, 2 * n_ff, n_embd, store_ref=False)
            weights[p + "ffn_gate.weight"] = gu_deq[:n_ff]
            weights[p + "ffn_up.weight"] = gu_deq[n_ff:]
            add_2d(p + "ffn_down.weight", GGML_Q8_0, n_embd, n_ff)
        add_1d("output_norm.weight", n_embd)
        add_2d("output.weight", GGML_Q8_0, vocab, n_embd, scale=0.1)

    elif name == "synth_olmo2":
        arch, n_layer = "olmo2", 2
        kv = _base_kv(arch, n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, vocab, rms_eps)
        cfg = dict(arch=arch, n_layer=n_layer, n_embd=n_embd, n_ff=n_ff, n_head=n_head,
                   n_head_kv=n_head_kv, head_dim=head_dim, rms_eps=rms_eps, rope_freq_base=10000.0)
        add_2d("token_embd.weight", GGML_Q8_0, vocab, n_embd, scale=0.2)
        q_dim = n_head * head_dim
        kv_dim = n_head_kv * head_dim
        for l in range(n_layer):
            p = f"blk.{l}."
            # OLMo-2: Post-Norm only (NO attn_norm / ffn_norm) + Whole-Vector QK-Norm
            add_2d(p + "attn_q.weight", GGML_Q8_0, q_dim, n_embd)
            add_2d(p + "attn_k.weight", GGML_Q8_0, kv_dim, n_embd)
            add_2d(p + "attn_v.weight", GGML_Q8_0, kv_dim, n_embd)
            add_1d(p + "attn_q_norm.weight", q_dim)
            add_1d(p + "attn_k_norm.weight", kv_dim)
            add_2d(p + "attn_output.weight", GGML_Q8_0, n_embd, q_dim)
            add_1d(p + "post_attention_norm.weight", n_embd)
            add_2d(p + "ffn_gate.weight", GGML_Q8_0, n_ff, n_embd)
            add_2d(p + "ffn_up.weight", GGML_Q8_0, n_ff, n_embd)
            add_2d(p + "ffn_down.weight", GGML_Q8_0, n_embd, n_ff)
            add_1d(p + "post_ffw_norm.weight", n_embd)
        add_1d("output_norm.weight", n_embd)
        add_2d("output.weight", GGML_Q8_0, vocab, n_embd, scale=0.1)

    elif name == "synth_gemma4_ple":
        arch, n_layer = "gemma4", 4
        nkv_pl = [2, 2, 1, 1]
        swa_pattern = [1, 1, 0, 0]  # L0,L1=SWA (hd=32, nkv=2); L2=Global (hd=64, nkv=1, k_eq_v); L3=Global (shared KV from L2)
        head_dim_swa = 32
        ple_dim = 64
        kv = _base_kv(arch, n_layer, n_embd, n_ff, n_head, nkv_pl, head_dim, vocab, rms_eps=1e-6, rope_base=1000000.0)
        kv.extend([
            (f"{arch}.attention.key_length_swa", GGUF_TYPE_UINT32, head_dim_swa),
            (f"{arch}.attention.sliding_window", GGUF_TYPE_UINT32, 128),
            (f"{arch}.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, swa_pattern)),
            (f"{arch}.attention.shared_kv_layers", GGUF_TYPE_UINT32, 1),
            (f"{arch}.rope.freq_base_swa", GGUF_TYPE_FLOAT32, 10000.0),
            (f"{arch}.rope.dimension_count", GGUF_TYPE_UINT32, 32),      # p-RoPE 50% on global
            (f"{arch}.rope.dimension_count_swa", GGUF_TYPE_UINT32, 32),  # full RoPE on SWA
            (f"{arch}.embedding_length_per_layer_input", GGUF_TYPE_UINT32, ple_dim),
        ])
        cfg = dict(arch=arch, n_layer=n_layer, n_embd=n_embd, n_ff=n_ff, n_head=n_head,
                   n_head_kv=2, n_head_kv_per_layer=nkv_pl, head_dim=head_dim, head_dim_swa=head_dim_swa,
                   rms_eps=1e-6, rope_freq_base=1000000.0, rope_freq_base_swa=10000.0,
                   rope_dim_count=32, rope_dim_count_swa=32, swa_window=128, swa_pattern=swa_pattern,
                   shared_kv_layers=1, ple_dim=ple_dim)
        add_2d("token_embd.weight", GGML_Q8_0, vocab, n_embd, scale=0.05)
        # Global PLE tensors
        add_2d("per_layer_token_embd.weight", GGML_Q8_0, vocab, n_layer * ple_dim, scale=0.05)
        add_2d("per_layer_model_proj.weight", GGML_Q8_0, n_layer * ple_dim, n_embd, scale=0.05)
        add_1d("per_layer_proj_norm.weight", ple_dim)
        for l in range(n_layer):
            p = f"blk.{l}."
            is_g = (swa_pattern[l] == 0)
            hd = head_dim if is_g else head_dim_swa
            nkv = nkv_pl[l]
            q_dim = n_head * hd
            kv_dim = nkv * hd
            is_shared = (l == 3)
            is_k_eq_v = (l == 2)
            add_1d(p + "attn_norm.weight", n_embd)
            add_2d(p + "attn_q.weight", GGML_Q8_0, q_dim, n_embd)
            add_1d(p + "attn_q_norm.weight", hd)
            if not is_shared:
                add_2d(p + "attn_k.weight", GGML_Q8_0, kv_dim, n_embd)
                add_1d(p + "attn_k_norm.weight", hd)
                if not is_k_eq_v:
                    add_2d(p + "attn_v.weight", GGML_Q8_0, kv_dim, n_embd)
            add_2d(p + "attn_output.weight", GGML_Q8_0, n_embd, q_dim)
            add_1d(p + "post_attention_norm.weight", n_embd)
            add_1d(p + "ffn_norm.weight", n_embd)
            add_2d(p + "ffn_gate.weight", GGML_Q8_0, n_ff, n_embd)
            add_2d(p + "ffn_up.weight", GGML_Q8_0, n_ff, n_embd)
            add_2d(p + "ffn_down.weight", GGML_Q8_0, n_embd, n_ff)
            add_1d(p + "post_ffw_norm.weight", n_embd)
            # Per-layer PLE tensors
            add_2d(p + "inp_gate.weight", GGML_Q8_0, ple_dim, n_embd)
            add_2d(p + "proj.weight", GGML_Q8_0, n_embd, ple_dim)
            add_1d(p + "post_norm.weight", n_embd)
            # Per-layer output scale
            add_1d(p + "layer_output_scale.weight", 1, scale=0.1, bias=0.85)
        add_1d("output_norm.weight", n_embd)
        add_2d("output.weight", GGML_Q8_0, vocab, n_embd, scale=0.1)

    elif name == "synth_qwen3moe":
        arch, n_layer = "qwen3moe", 2
        n_expert, n_expert_used, n_ff_exp = 8, 2, 128
        kv = _base_kv(arch, n_layer, n_embd, n_ff_exp, n_head, n_head_kv, head_dim, vocab, rms_eps, rope_base=1000000.0)
        kv.extend([
            (f"{arch}.expert_count", GGUF_TYPE_UINT32, n_expert),
            (f"{arch}.expert_used_count", GGUF_TYPE_UINT32, n_expert_used),
            (f"{arch}.expert_feed_forward_length", GGUF_TYPE_UINT32, n_ff_exp),
            (f"{arch}.norm_top_k_prob", GGUF_TYPE_BOOL, True),
        ])
        cfg = dict(arch=arch, n_layer=n_layer, n_embd=n_embd, n_ff=n_ff_exp, n_head=n_head,
                   n_head_kv=n_head_kv, head_dim=head_dim, rms_eps=rms_eps, rope_freq_base=1000000.0,
                   n_expert=n_expert, n_expert_used=n_expert_used, n_ff_exp=n_ff_exp, norm_top_k_prob=True)
        add_2d("token_embd.weight", GGML_Q8_0, vocab, n_embd, scale=0.2)
        for l in range(n_layer):
            p = f"blk.{l}."
            add_1d(p + "attn_norm.weight", n_embd)
            add_2d(p + "attn_q.weight", GGML_Q8_0, n_head * head_dim, n_embd)
            add_2d(p + "attn_k.weight", GGML_Q8_0, n_head_kv * head_dim, n_embd)
            add_2d(p + "attn_v.weight", GGML_Q8_0, n_head_kv * head_dim, n_embd)
            add_1d(p + "attn_q_norm.weight", head_dim)
            add_1d(p + "attn_k_norm.weight", head_dim)
            add_2d(p + "attn_output.weight", GGML_Q8_0, n_embd, n_head * head_dim)
            add_1d(p + "ffn_norm.weight", n_embd)
            add_2d(p + "ffn_gate_inp.weight", GGML_F32, n_expert, n_embd, scale=0.2)
            add_3d_exps(p + "ffn_gate_exps.weight", GGML_Q8_0, n_expert, n_ff_exp, n_embd)
            add_3d_exps(p + "ffn_up_exps.weight", GGML_Q8_0, n_expert, n_ff_exp, n_embd)
            add_3d_exps(p + "ffn_down_exps.weight", GGML_Q4_0, n_expert, n_embd, n_ff_exp)
        add_1d("output_norm.weight", n_embd)
        add_2d("output.weight", GGML_Q8_0, vocab, n_embd, scale=0.1)

    elif name == "synth_gpt_oss":
        arch, n_layer = "gpt-oss", 2
        n_expert, n_expert_used, n_ff_exp = 8, 2, 128
        swa_w = 2  # small SWA window so 4-token prompt + 1 decode exercises SWA eviction on even layer 0!
        kv = _base_kv(arch, n_layer, n_embd, n_ff_exp, n_head, n_head_kv, head_dim, vocab, rms_eps, rope_base=150000.0)
        kv.extend([
            (f"{arch}.attention.sliding_window", GGUF_TYPE_UINT32, swa_w),
            (f"{arch}.expert_count", GGUF_TYPE_UINT32, n_expert),
            (f"{arch}.expert_used_count", GGUF_TYPE_UINT32, n_expert_used),
            (f"{arch}.expert_feed_forward_length", GGUF_TYPE_UINT32, n_ff_exp),
        ])
        cfg = dict(arch=arch, n_layer=n_layer, n_embd=n_embd, n_ff=n_ff_exp, n_head=n_head,
                   n_head_kv=n_head_kv, head_dim=head_dim, rms_eps=rms_eps, rope_freq_base=150000.0,
                   swa_window=swa_w, n_expert=n_expert, n_expert_used=n_expert_used, n_ff_exp=n_ff_exp)
        add_2d("token_embd.weight", GGML_Q8_0, vocab, n_embd, scale=0.2)
        for l in range(n_layer):
            p = f"blk.{l}."
            add_1d(p + "attn_norm.weight", n_embd)
            add_2d(p + "attn_q.weight", GGML_Q8_0, n_head * head_dim, n_embd)
            add_1d(p + "attn_q.bias", n_head * head_dim, scale=0.05, bias=0.0)
            add_2d(p + "attn_k.weight", GGML_Q8_0, n_head_kv * head_dim, n_embd)
            add_1d(p + "attn_k.bias", n_head_kv * head_dim, scale=0.05, bias=0.0)
            add_2d(p + "attn_v.weight", GGML_Q8_0, n_head_kv * head_dim, n_embd)
            add_1d(p + "attn_v.bias", n_head_kv * head_dim, scale=0.05, bias=0.0)
            add_1d(p + "attn_sinks.weight", n_head, scale=0.5, bias=0.2)
            add_2d(p + "attn_output.weight", GGML_Q8_0, n_embd, n_head * head_dim)
            add_1d(p + "attn_output.bias", n_embd, scale=0.05, bias=0.0)
            add_1d(p + "ffn_norm.weight", n_embd)
            add_2d(p + "ffn_gate_inp.weight", GGML_F32, n_expert, n_embd, scale=0.2)
            add_1d(p + "ffn_gate_inp.bias", n_expert, scale=0.1, bias=0.0)
            add_3d_exps(p + "ffn_gate_exps.weight", GGML_Q8_0, n_expert, n_ff_exp, n_embd)
            add_2d(p + "ffn_gate_exps.bias", GGML_F32, n_expert, n_ff_exp, scale=0.05)
            add_3d_exps(p + "ffn_up_exps.weight", GGML_Q8_0, n_expert, n_ff_exp, n_embd)
            add_2d(p + "ffn_up_exps.bias", GGML_F32, n_expert, n_ff_exp, scale=0.05)
            add_3d_exps(p + "ffn_down_exps.weight", GGML_Q4_0, n_expert, n_embd, n_ff_exp)
            add_2d(p + "ffn_down_exps.bias", GGML_F32, n_expert, n_embd, scale=0.05)
        add_1d("output_norm.weight", n_embd)
        add_2d("output.weight", GGML_Q8_0, vocab, n_embd, scale=0.1)

    else:
        raise ValueError(f"Unknown synthetic model: {name}")

    return cfg, kv, tensors, weights


def read_dumped_logits(path: str) -> List[np.ndarray]:
    with open(path, "rb") as f:
        data = f.read()
    magic, vocab, n_steps = struct.unpack_from("<III", data, 0)
    if magic != DUMP_MAGIC:
        raise RuntimeError(f"Bad dump-logits magic: 0x{magic:08x}")
    arr = np.frombuffer(data, dtype=np.float32, offset=12).reshape(n_steps, vocab)
    return [arr[i].copy() for i in range(n_steps)]


def compare_logits(ref: np.ndarray, gpu: np.ndarray) -> Tuple[float, float, bool]:
    ref_f = ref.astype(np.float64)
    gpu_f = gpu.astype(np.float64)
    if not (np.all(np.isfinite(ref_f)) and np.all(np.isfinite(gpu_f))):
        return -1.0, float("inf"), False
    denom = float(np.linalg.norm(ref_f) * np.linalg.norm(gpu_f))
    cos = float(np.dot(ref_f, gpu_f) / denom) if denom > 0.0 else 0.0
    max_abs = float(np.max(np.abs(ref_f - gpu_f)))
    top1_ok = (int(np.argmax(ref_f)) == int(np.argmax(gpu_f)))
    return cos, max_abs, top1_ok



# ---------------------------------------------------------------------------
# Phase 5: Synthetic Vision mmproj GGUF + PPM Image + FP32 ViT Reference
# ---------------------------------------------------------------------------
def _make_f16_tensor(rng: np.random.Generator, shape: Tuple[int, ...], scale: float = 0.05) -> Tuple[int, bytes, np.ndarray]:
    arr = rng.normal(0.0, scale, size=shape).astype(np.float16)
    return GGML_F16, arr.tobytes(), arr.astype(np.float32)


def _layer_norm_f32(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + np.float32(eps))) * w + b


def _rms_norm_f32(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + np.float32(eps))) * w


def _quick_gelu(x: np.ndarray) -> np.ndarray:
    u = np.clip(np.float32(1.702) * x, np.float32(-20.0), np.float32(20.0))
    return (x / (np.float32(1.0) + np.exp(-u))).astype(np.float32)


def _swiglu_f32(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    u = np.clip(gate, np.float32(-20.0), np.float32(20.0))
    silu = gate / (np.float32(1.0) + np.exp(-u))
    return (silu * up).astype(np.float32)


def _apply_rope_2d_f32(x: np.ndarray, grid: int, n_head: int, hd: int, cls_skip: int = 1, theta: float = 10000.0) -> np.ndarray:
    n_tok = x.shape[0]
    half_hd = hd // 2
    qtr_hd = half_hd // 2
    cos_t = np.ones((n_tok, half_hd), dtype=np.float32)
    sin_t = np.zeros((n_tok, half_hd), dtype=np.float32)
    inv_freq = np.array([1.0 / (theta ** ((2.0 * k) / float(half_hd))) for k in range(qtr_hd)], dtype=np.float64)
    for t in range(cls_skip, n_tok):
        p = t - cls_skip
        py, px = p // grid, p % grid
        ay = py * inv_freq
        ax = px * inv_freq
        cos_t[t, :qtr_hd] = np.cos(ay).astype(np.float32)
        sin_t[t, :qtr_hd] = np.sin(ay).astype(np.float32)
        cos_t[t, qtr_hd:2 * qtr_hd] = np.cos(ax).astype(np.float32)
        sin_t[t, qtr_hd:2 * qtr_hd] = np.sin(ax).astype(np.float32)
    xh = x.reshape(n_tok, n_head, hd)
    x0 = xh[:, :, :half_hd]
    x1 = xh[:, :, half_hd:]
    c = cos_t[:, None, :]
    s = sin_t[:, None, :]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return np.concatenate([y0, y1], axis=-1).reshape(n_tok, n_head * hd).astype(np.float32)



def _make_bf16_tensor(rng: np.random.Generator, shape: Tuple[int, ...], scale: float = 0.08, bias: float = 0.0) -> Tuple[int, bytes, np.ndarray]:
    arr = (rng.normal(0.0, scale, size=shape) + bias).astype(np.float32)
    u32 = arr.view(np.uint32)
    bf16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    deq = (bf16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return GGML_BF16, bf16.tobytes(), deq

def build_synth_vlm_mmproj(llm_n_embd: int, seed: int, spatial_merge: int = 1, use_gelu: bool = True,
                           use_rmsnorm: bool = False, use_swiglu: bool = False, use_2d_rope: bool = False,
                           has_class_embd: bool = True, siglip2_proj: bool = False, img_seed_offset: int = 0, use_bf16_q40: bool = False):
    rng = np.random.default_rng(seed)
    img_sz = 32
    ps = 8 if spatial_merge == 2 else 16
    grid = img_sz // ps
    n_patches = grid * grid
    cls_skip = 1 if has_class_embd else 0
    n_tok = n_patches + cls_skip
    pdim = 3 * ps * ps     # 768
    d_vis = 64
    d_ff = 128
    n_layer = 2
    n_head = 4
    hd = d_vis // n_head
    eps = 1e-5
    mean = [0.48145466, 0.4578275, 0.40821073]
    std = [0.26862954, 0.26130258, 0.27577711]

    # Synthetic 32x32 RGB image(s)
    def make_rgb_ppm(off: int):
        arr = np.zeros((img_sz, img_sz, 3), dtype=np.uint8)
        for y in range(img_sz):
            for x in range(img_sz):
                arr[y, x, 0] = (x * 7 + y * 3 + 17 + off * 41) % 256
                arr[y, x, 1] = (x * 5 + y * 11 + 53 + off * 29) % 256
                arr[y, x, 2] = (x * 13 + y * 2 + 97 + off * 67) % 256
        return arr, f"P6\n{img_sz} {img_sz}\n255\n".encode("ascii") + arr.tobytes()

    rgb, ppm_bytes = make_rgb_ppm(img_seed_offset)

    kv = [
        ("general.architecture", GGUF_TYPE_STRING, "clip"),
        ("clip.has_vision_encoder", GGUF_TYPE_BOOL, True),
        ("clip.projector_type", GGUF_TYPE_STRING, "mlp"),
        ("clip.use_gelu", GGUF_TYPE_BOOL, use_gelu),
        ("clip.vision.use_rmsnorm", GGUF_TYPE_BOOL, use_rmsnorm),
        ("clip.vision.use_2d_rope", GGUF_TYPE_BOOL, use_2d_rope),
        ("clip.vision.rope_theta", GGUF_TYPE_FLOAT32, 10000.0),
        ("clip.vision.spatial_merge_size", GGUF_TYPE_UINT32, spatial_merge),
        ("clip.vision.image_size", GGUF_TYPE_UINT32, img_sz),
        ("clip.vision.patch_size", GGUF_TYPE_UINT32, ps),
        ("clip.vision.embedding_length", GGUF_TYPE_UINT32, d_vis),
        ("clip.vision.feed_forward_length", GGUF_TYPE_UINT32, d_ff),
        ("clip.vision.block_count", GGUF_TYPE_UINT32, n_layer),
        ("clip.vision.attention.head_count", GGUF_TYPE_UINT32, n_head),
        ("clip.vision.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32, eps),
        ("clip.vision.projection_dim", GGUF_TYPE_UINT32, llm_n_embd),
        ("clip.vision.image_mean", GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, mean)),
        ("clip.vision.image_std", GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, std)),
    ]

    tensors = []
    weights = {}

    def add_f32(name: str, shape: Tuple[int, ...], scale: float = 0.08, bias: float = 0.0):
        if use_bf16_q40 and (name.endswith(".weight") or name == "v.class_embd"):
            qt, raw_b, deq = _make_bf16_tensor(rng, shape, scale=scale, bias=bias)
            tensors.append((name, list(reversed(shape)), qt, raw_b))
            weights[name] = deq
            return
        arr = (rng.normal(0.0, scale, size=shape) + bias).astype(np.float32)
        tensors.append((name, list(reversed(shape)), GGML_F32, arr.tobytes()))
        weights[name] = arr

    def add_mat(name: str, qtype: int, rows: int, cols: int, scale: float = 0.06):
        if qtype == GGML_F32:
            arr = rng.normal(0.0, scale, size=(rows, cols)).astype(np.float32)
            tensors.append((name, [cols, rows], GGML_F32, arr.tobytes()))
            weights[name] = arr
        elif qtype == GGML_F16:
            qt, raw_b, deq = _make_f16_tensor(rng, (rows, cols), scale=scale)
            tensors.append((name, [cols, rows], qt, raw_b))
            weights[name] = deq
        elif qtype == GGML_BF16:
            qt, raw_b, deq = _make_bf16_tensor(rng, (rows, cols), scale=scale)
            tensors.append((name, [cols, rows], qt, raw_b))
            weights[name] = deq
        elif qtype == GGML_Q4_0:
            qt, raw_b, deq = make_q4_0_tensor(rng, rows, cols, scale=scale)
            tensors.append((name, [cols, rows], qt, raw_b))
            weights[name] = deq
        else:
            qt, raw_b, deq = make_q8_0_tensor(rng, rows, cols, scale=scale)
            tensors.append((name, [cols, rows], qt, raw_b))
            weights[name] = deq

    # Patch embedding (F16 or BF16 weight with 4D GGUF shape [ps, ps, 3, d_vis])
    if use_bf16_q40:
        qt_p, raw_p, deq_p = _make_bf16_tensor(rng, (d_vis, pdim), scale=0.05)
    else:
        qt_p, raw_p, deq_p = _make_f16_tensor(rng, (d_vis, pdim), scale=0.05)
    tensors.append(("v.patch_embd.weight", [ps, ps, 3, d_vis], qt_p, raw_p))
    weights["v.patch_embd.weight"] = deq_p
    add_f32("v.patch_embd.bias", (d_vis,), scale=0.02)
    if has_class_embd:
        add_f32("v.class_embd", (d_vis,), scale=0.05)
    if not use_2d_rope:
        add_f32("v.position_embd.weight", (n_tok, d_vis), scale=0.04)

    # Layer 0 uses F16/F32, Layer 1 uses Q8_0 so all 3 GEMM kernels are verified on GPU
    for l in range(n_layer):
        p = f"v.blk.{l}."
        add_f32(p + "ln1.weight", (d_vis,), scale=0.05, bias=1.0)
        if not use_rmsnorm:
            add_f32(p + "ln1.bias", (d_vis,), scale=0.02)
        qt_attn = (GGML_BF16 if l == 0 else GGML_Q4_0) if use_bf16_q40 else (GGML_F16 if l == 0 else GGML_Q8_0)
        qt_ffn  = (GGML_BF16 if l == 0 else GGML_Q4_0) if use_bf16_q40 else (GGML_F32 if l == 0 else GGML_Q8_0)
        for sfx in ("attn_q", "attn_k", "attn_v", "attn_out"):
            add_mat(p + sfx + ".weight", qt_attn, d_vis, d_vis, scale=0.06)
            add_f32(p + sfx + ".bias", (d_vis,), scale=0.02)
        add_f32(p + "ln2.weight", (d_vis,), scale=0.05, bias=1.0)
        if not use_rmsnorm:
            add_f32(p + "ln2.bias", (d_vis,), scale=0.02)
        if use_swiglu:
            add_mat(p + "ffn_gate.weight", qt_ffn, d_ff, d_vis, scale=0.06)
            add_f32(p + "ffn_gate.bias", (d_ff,), scale=0.02)
        add_mat(p + "ffn_up.weight", qt_ffn, d_ff, d_vis, scale=0.06)
        add_f32(p + "ffn_up.bias", (d_ff,), scale=0.02)
        add_mat(p + "ffn_down.weight", qt_ffn, d_vis, d_ff, scale=0.06)
        add_f32(p + "ffn_down.bias", (d_vis,), scale=0.02)

    add_f32("v.post_ln.weight", (d_vis,), scale=0.05, bias=1.0)
    if not use_rmsnorm:
        add_f32("v.post_ln.bias", (d_vis,), scale=0.02)

    proj_in_dim = (4 * d_vis) if spatial_merge == 2 else d_vis
    if siglip2_proj:
        # Gemma 3/4 SigLIP-2 projector: mm.soft_emb_norm (RMSNorm) + mm.input_projection
        add_f32("mm.soft_emb_norm.weight", (proj_in_dim,), scale=0.05, bias=1.0)
        add_mat("mm.input_projection.weight", GGML_F16, llm_n_embd, proj_in_dim, scale=0.06)
        add_f32("mm.input_projection.bias", (llm_n_embd,), scale=0.02)
    else:
        # 2-layer MLP projector (mm.0 F16 + GELU + mm.2 F32 -> llm_n_embd)
        add_mat("mm.0.weight", GGML_Q4_0 if use_bf16_q40 else GGML_F16, llm_n_embd, proj_in_dim, scale=0.06)
        add_f32("mm.0.bias", (llm_n_embd,), scale=0.02)
        add_mat("mm.2.weight", GGML_BF16 if use_bf16_q40 else GGML_F32, llm_n_embd, llm_n_embd, scale=0.06)
        add_f32("mm.2.bias", (llm_n_embd,), scale=0.02)

    # Exact FP32 ViT reference helper (reusable for multi-image)
    def encode_rgb_ref(rgb_arr: np.ndarray) -> np.ndarray:
        patches = np.zeros((n_patches, pdim), dtype=np.float32)
        for py in range(grid):
            for px in range(grid):
                pidx = py * grid + px
                for c in range(3):
                    for dy in range(ps):
                        for dx in range(ps):
                            val = float(rgb_arr[py * ps + dy, px * ps + dx, c]) / 255.0
                            patches[pidx, (c * ps + dy) * ps + dx] = (val - mean[c]) / std[c]

        pe = patches @ weights["v.patch_embd.weight"].T + weights["v.patch_embd.bias"]
        x = np.vstack([weights["v.class_embd"][None, :], pe]).astype(np.float32) if has_class_embd else pe.astype(np.float32)
        if not use_2d_rope:
            x = x + weights["v.position_embd.weight"]

        scale_att = np.float32(1.0 / math.sqrt(float(hd)))
        for l in range(n_layer):
            p = f"v.blk.{l}."
            xn = (_rms_norm_f32(x, weights[p + "ln1.weight"], eps) if use_rmsnorm
                  else _layer_norm_f32(x, weights[p + "ln1.weight"], weights[p + "ln1.bias"], eps))
            q = xn @ weights[p + "attn_q.weight"].T + weights[p + "attn_q.bias"]
            k = xn @ weights[p + "attn_k.weight"].T + weights[p + "attn_k.bias"]
            v = xn @ weights[p + "attn_v.weight"].T + weights[p + "attn_v.bias"]
            if use_2d_rope:
                q = _apply_rope_2d_f32(q, grid, n_head, hd, cls_skip=cls_skip, theta=10000.0)
                k = _apply_rope_2d_f32(k, grid, n_head, hd, cls_skip=cls_skip, theta=10000.0)
            qh = q.reshape(n_tok, n_head, hd).transpose(1, 0, 2)
            kh = k.reshape(n_tok, n_head, hd).transpose(1, 0, 2)
            vh = v.reshape(n_tok, n_head, hd).transpose(1, 0, 2)
            scores = np.matmul(qh, kh.transpose(0, 2, 1)) * scale_att
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            att = np.matmul(probs, vh).transpose(1, 0, 2).reshape(n_tok, d_vis)
            x = x + (att @ weights[p + "attn_out.weight"].T + weights[p + "attn_out.bias"])

            xn2 = (_rms_norm_f32(x, weights[p + "ln2.weight"], eps) if use_rmsnorm
                   else _layer_norm_f32(x, weights[p + "ln2.weight"], weights[p + "ln2.bias"], eps))
            ff_up = xn2 @ weights[p + "ffn_up.weight"].T + weights[p + "ffn_up.bias"]
            if use_swiglu:
                ff_gate = xn2 @ weights[p + "ffn_gate.weight"].T + weights[p + "ffn_gate.bias"]
                ff = _swiglu_f32(ff_gate, ff_up)
            else:
                ff = gelu_tanh(ff_up) if use_gelu else _quick_gelu(ff_up)
            x = x + (ff @ weights[p + "ffn_down.weight"].T + weights[p + "ffn_down.bias"])

        x = (_rms_norm_f32(x, weights["v.post_ln.weight"], eps) if use_rmsnorm
             else _layer_norm_f32(x, weights["v.post_ln.weight"], weights["v.post_ln.bias"], eps))
        if spatial_merge == 2:
            og = grid // 2
            patches_only = x[cls_skip:].reshape(grid, grid, d_vis)
            merged = np.zeros((og * og, 4 * d_vis), dtype=np.float32)
            for oy in range(og):
                for ox in range(og):
                    ot = oy * og + ox
                    for sy in range(2):
                        for sx in range(2):
                            sub = sy * 2 + sx
                            merged[ot, sub * d_vis:(sub + 1) * d_vis] = patches_only[oy * 2 + sy, ox * 2 + sx]
            x = merged
        if siglip2_proj:
            x = _rms_norm_f32(x, weights["mm.soft_emb_norm.weight"], eps)
            return (x @ weights["mm.input_projection.weight"].T + weights["mm.input_projection.bias"]).astype(np.float32)
        h = gelu_tanh(x @ weights["mm.0.weight"].T + weights["mm.0.bias"])
        return (h @ weights["mm.2.weight"].T + weights["mm.2.bias"]).astype(np.float32)

    if siglip2_proj:
        rgb2, ppm_bytes2 = make_rgb_ppm(img_seed_offset + 1)
        vis_embeds = np.vstack([encode_rgb_ref(rgb), encode_rgb_ref(rgb2)]).astype(np.float32)
        return kv, tensors, [ppm_bytes, ppm_bytes2], vis_embeds

    return kv, tensors, [ppm_bytes], encode_rgb_ref(rgb)



def _ppm_to_png_rgba(ppm_bytes: bytes) -> bytes:
    """Convert binary PPM P6 bytes into a valid 8-bit RGBA PNG exercising all 5 scanline filters."""
    import zlib as _zlib
    # Parse P6 header: "P6\n<w> <h>\n255\n<rgb>"
    nl1 = ppm_bytes.index(b"\n")
    nl2 = ppm_bytes.index(b"\n", nl1 + 1)
    nl3 = ppm_bytes.index(b"\n", nl2 + 1)
    w, h = map(int, ppm_bytes[nl1 + 1 : nl2].decode("ascii").split())
    rgb = ppm_bytes[nl3 + 1 :]
    assert len(rgb) == w * h * 3
    stride = w * 4
    raw = bytearray()
    prev = bytes(stride)
    for y in range(h):
        cur = bytearray(stride)
        for x in range(w):
            si = (y * w + x) * 3
            di = x * 4
            cur[di] = rgb[si]
            cur[di + 1] = rgb[si + 1]
            cur[di + 2] = rgb[si + 2]
            cur[di + 3] = 255
        ft = y % 5
        raw.append(ft)
        if ft == 0:
            raw.extend(cur)
        elif ft == 1:
            for i in range(stride):
                a = cur[i - 4] if i >= 4 else 0
                raw.append((cur[i] - a) & 0xFF)
        elif ft == 2:
            for i in range(stride):
                raw.append((cur[i] - prev[i]) & 0xFF)
        elif ft == 3:
            for i in range(stride):
                a = cur[i - 4] if i >= 4 else 0
                raw.append((cur[i] - ((a + prev[i]) >> 1)) & 0xFF)
        else:
            for i in range(stride):
                a = cur[i - 4] if i >= 4 else 0
                b = prev[i]
                c = prev[i - 4] if i >= 4 else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                raw.append((cur[i] - pr) & 0xFF)
        prev = bytes(cur)
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", _zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat = _zlib.compress(bytes(raw), 9)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _ppm_to_png16_rgba(ppm_bytes: bytes) -> bytes:
    """Convert binary PPM P6 bytes into a valid 16-bit RGBA PNG (bit_depth=16, color_type=6)."""
    import zlib as _zlib
    nl1 = ppm_bytes.index(b"\n")
    nl2 = ppm_bytes.index(b"\n", nl1 + 1)
    nl3 = ppm_bytes.index(b"\n", nl2 + 1)
    w, h = map(int, ppm_bytes[nl1 + 1 : nl2].decode("ascii").split())
    rgb = ppm_bytes[nl3 + 1 :]
    assert len(rgb) == w * h * 3
    bpp = 8  # 4 channels * 2 bytes/channel
    stride = w * bpp
    raw = bytearray()
    prev = bytes(stride)
    for y in range(h):
        cur = bytearray(stride)
        for x in range(w):
            si = (y * w + x) * 3
            di = x * bpp
            cur[di + 0] = rgb[si + 0]
            cur[di + 1] = rgb[si + 0]
            cur[di + 2] = rgb[si + 1]
            cur[di + 3] = rgb[si + 1]
            cur[di + 4] = rgb[si + 2]
            cur[di + 5] = rgb[si + 2]
            cur[di + 6] = 255
            cur[di + 7] = 255
        ft = y % 2  # alternate None and Sub filters with bpp=8
        raw.append(ft)
        if ft == 0:
            raw.extend(cur)
        else:
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                raw.append((cur[i] - a) & 0xFF)
        prev = bytes(cur)
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", _zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 6, 0, 0, 0)
    idat = _zlib.compress(bytes(raw), 9)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _ppm_to_jpeg(ppm_bytes: bytes) -> bytes:
    """Pure stdlib+numpy Baseline 4:4:4 Q=100 (all-1 DQT) JPEG encoder for zero-dep verification."""
    nl1 = ppm_bytes.index(b"\n")
    nl2 = ppm_bytes.index(b"\n", nl1 + 1)
    nl3 = ppm_bytes.index(b"\n", nl2 + 1)
    w, h = map(int, ppm_bytes[nl1 + 1 : nl2].decode("ascii").split())
    rgb = np.frombuffer(ppm_bytes[nl3 + 1 :], dtype=np.uint8).reshape(h, w, 3).astype(np.float64)
    # Pad to multiples of 8
    pw, ph = (w + 7) & ~7, (h + 7) & ~7
    if pw != w or ph != h:
        rgb = np.pad(rgb, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    # RGB -> YCbCr (BT.601, level-shifted by -128)
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    Y  =  0.299 * R + 0.587 * G + 0.114 * B - 128.0
    Cb = -0.168736 * R - 0.331264 * G + 0.5 * B
    Cr =  0.5 * R - 0.418688 * G - 0.081312 * B
    # 8x8 forward DCT basis
    idx = np.arange(8, dtype=np.float64)
    dct_m = np.cos((2.0 * idx[None, :] + 1.0) * idx[:, None] * np.pi / 16.0) * 0.5
    dct_m[0, :] *= np.sqrt(0.5)
    zz = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]
    # Standard Annex K Luminance DC & AC Huffman tables (reused for all 3 components)
    dc_bits = bytes([0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0])
    dc_vals = bytes([0,1,2,3,4,5,6,7,8,9,10,11])
    ac_bits = bytes([0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,125])
    ac_vals = bytes([
        0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
        0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,
        0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
        0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
        0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
        0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
        0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,
        0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,
        0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
        0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
        0xf9,0xfa
    ])
    def _build_enc(bits, vals):
        tbl = {}
        code, k = 0, 0
        for bl in range(1, 17):
            for _ in range(bits[bl - 1]):
                tbl[vals[k]] = (code, bl)
                code += 1
                k += 1
            code <<= 1
        return tbl
    dc_enc = _build_enc(dc_bits, dc_vals)
    ac_enc = _build_enc(ac_bits, ac_vals)
    scan = bytearray()
    bbuf, bcnt = 0, 0
    def _put(val, nbits):
        nonlocal bbuf, bcnt
        for i in range(nbits - 1, -1, -1):
            bbuf = (bbuf << 1) | ((val >> i) & 1)
            bcnt += 1
            if bcnt == 8:
                scan.append(bbuf)
                if bbuf == 0xFF:
                    scan.append(0x00)
                bbuf, bcnt = 0, 0
    def _vli(v):
        if v == 0:
            return 0, 0
        av = abs(v)
        sz = av.bit_length()
        return sz, (v if v > 0 else v + (1 << sz) - 1)
    planes = [Y, Cb, Cr]
    dc_prev = [0, 0, 0]
    for by in range(0, ph, 8):
        for bx in range(0, pw, 8):
            for c in range(3):
                blk = planes[c][by : by + 8, bx : bx + 8]
                coeff = np.rint(dct_m @ blk @ dct_m.T).astype(np.int32).reshape(64)
                dc = int(coeff[0])
                diff = dc - dc_prev[c]
                dc_prev[c] = dc
                sz, bits_v = _vli(diff)
                hc, hl = dc_enc[sz]
                _put(hc, hl)
                if sz > 0:
                    _put(bits_v, sz)
                zrun = 0
                for k in range(1, 64):
                    v = int(coeff[zz[k]])
                    if v == 0:
                        zrun += 1
                    else:
                        while zrun >= 16:
                            hc, hl = ac_enc[0xF0]
                            _put(hc, hl)
                            zrun -= 16
                        sz, bits_v = _vli(v)
                        hc, hl = ac_enc[(zrun << 4) | sz]
                        _put(hc, hl)
                        _put(bits_v, sz)
                        zrun = 0
                if zrun > 0:
                    hc, hl = ac_enc[0x00]
                    _put(hc, hl)
    if bcnt > 0:
        _put((1 << (8 - bcnt)) - 1, 8 - bcnt)
    out = bytearray(b"\xFF\xD8")
    # DQT (id=0, all-1s)
    out += b"\xFF\xDB" + struct.pack(">HB", 67, 0) + bytes([1] * 64)
    # SOF0 (8-bit, 3 comp, 4:4:4)
    out += b"\xFF\xC0" + struct.pack(">HBHHB", 17, 8, h, w, 3)
    out += bytes([1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0])
    # DHT DC0 & AC0
    out += b"\xFF\xC4" + struct.pack(">HB", 3 + 16 + len(dc_vals), 0x00) + dc_bits + dc_vals
    out += b"\xFF\xC4" + struct.pack(">HB", 3 + 16 + len(ac_vals), 0x10) + ac_bits + ac_vals
    # SOS
    out += b"\xFF\xDA" + struct.pack(">HB", 12, 3) + bytes([1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0])
    out += scan + b"\xFF\xD9"
    return bytes(out)

ALL_MODELS = [
    ("synth_q40_iq4nl_q3k", 175),
    ("synth_q41_q50_q51", 181),
    ("synth_kv_q4_0", 193),
    ("synth_kv_q4_0_neox128", 201),
    ("synth_kv_q4_0_nosplit", 195),
    ("synth_mistral3_yarn", 112),
    ("synth_granite", 158),
    ("synth_phi3_longrope", 108),
    ("synth_olmo2", 106),
    ("synth_gemma4_ple", 109),
    ("synth_qwen3moe", 137),
    ("synth_gpt_oss", 149),
    ("synth_vlm_mmproj", 163),
    ("synth_vlm_merge2x2_qgelu", 197),
    ("synth_vlm_qwen25vl_swiglu", 208),
    ("synth_vlm_qwen25vl_rope2d", 225),
    ("synth_vlm_gemma_siglip2_multi", 245),
    ("synth_vlm_bf16_q40_mmproj", 261),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Strata HRX-Loom v0.3.0 Synthetic GGUF GPU Verifier")
    ap.add_argument("--exe", default="", help="Path to strata_hrx_mtp.exe (omit with --self-test)")
    ap.add_argument("--device", default="", help="Optional --device URI passed to strata_hrx_mtp.exe")
    ap.add_argument("--self-test", action="store_true", help="Offline self-test (generate GGUFs + FP32 ref only)")
    ap.add_argument("--cos-thresh", type=float, default=0.995, help="Minimum cosine similarity to PASS")
    ap.add_argument("--wmma-modes", default="on,off", help="Comma-separated --prefill-wmma modes to test (default: on,off)")
    ap.add_argument("--prefill-chunk", type=int, default=64, help="Prefill chunk size (>=16 for WMMA, default: 64)")
    ap.add_argument("--keep-dir", default="", help="Optional directory to keep generated GGUFs")
    args = ap.parse_args()

    if not args.self_test and not args.exe:
        ap.error("Specify --exe <path/to/strata_hrx_mtp.exe> or --self-test")

    prompt_ids = [1, 5, 17, 42]
    prompt_str = ",".join(str(x) for x in prompt_ids)
    wmma_modes = [m.strip() for m in args.wmma_modes.split(",") if m.strip()]

    work_dir = args.keep_dir if args.keep_dir else tempfile.mkdtemp(prefix="strata_synth_p2d_")
    os.makedirs(work_dir, exist_ok=True)
    all_ok = True
    rows = []

    for mname, seed in ALL_MODELS:
        mmproj_path = ""
        image_paths = []
        ref_vis_emb = None
        if mname in ("synth_vlm_mmproj", "synth_vlm_merge2x2_qgelu", "synth_vlm_qwen25vl_swiglu", "synth_vlm_qwen25vl_rope2d", "synth_vlm_gemma_siglip2_multi", "synth_vlm_bf16_q40_mmproj"):
            cfg, kv, tensors, weights = build_synth_model("synth_q40_iq4nl_q3k", seed)
            gguf_path = os.path.join(work_dir, f"{mname}_llm.gguf")
            write_gguf(gguf_path, kv, tensors)
            is_merge = mname in ("synth_vlm_merge2x2_qgelu", "synth_vlm_qwen25vl_swiglu", "synth_vlm_qwen25vl_rope2d", "synth_vlm_gemma_siglip2_multi")
            is_q25 = mname in ("synth_vlm_qwen25vl_swiglu", "synth_vlm_qwen25vl_rope2d")
            is_rope2d = (mname == "synth_vlm_qwen25vl_rope2d")
            is_siglip2 = (mname == "synth_vlm_gemma_siglip2_multi")
            v_kv, v_tensors, ppm_list, ref_vis_emb = build_synth_vlm_mmproj(
                cfg["n_embd"], seed + 1000,
                spatial_merge=(2 if is_merge else 1),
                use_gelu=(is_siglip2 or not is_merge),
                use_rmsnorm=is_q25,
                use_swiglu=is_q25,
                use_2d_rope=is_rope2d,
                has_class_embd=(not is_siglip2),
                siglip2_proj=is_siglip2,
                use_bf16_q40=(mname == "synth_vlm_bf16_q40_mmproj"))
            mmproj_path = os.path.join(work_dir, f"{mname}_mmproj.gguf")
            write_gguf(mmproj_path, v_kv, v_tensors)
            png_b64_uris = []
            for idx, pb in enumerate(ppm_list):
                if is_siglip2 and idx == 0:
                    # Phase 11: verify native 8-bit PNG decoding end-to-end against FP32 reference
                    png_bytes = _ppm_to_png_rgba(pb)
                    ip = os.path.join(work_dir, f"{mname}_img{idx}.png")
                    with open(ip, "wb") as imgf:
                        imgf.write(png_bytes)
                    image_paths.append(ip)
                elif is_rope2d and idx == 0:
                    # Phase 12: verify native Baseline JPEG decoding end-to-end against FP32 reference
                    jpg_bytes = _ppm_to_jpeg(pb)
                    ip = os.path.join(work_dir, f"{mname}_img{idx}.jpg")
                    with open(ip, "wb") as imgf:
                        imgf.write(jpg_bytes)
                    image_paths.append(ip)
                else:
                    ip = os.path.join(work_dir, f"{mname}_img{idx}.ppm")
                    with open(ip, "wb") as imgf:
                        imgf.write(pb)
                    image_paths.append(ip)
                if is_siglip2:
                    import base64 as _b64
                    if idx == 1:
                        # Phase 12: verify data:image/jpeg;base64,... URI live in serve-stdio cache test
                        png_b64_uris.append("data:image/jpeg;base64," + _b64.b64encode(_ppm_to_jpeg(pb)).decode("ascii"))
                    else:
                        png_b64_uris.append("data:image/png;base64," + _b64.b64encode(_ppm_to_png_rgba(pb)).decode("ascii"))
            fsize_kb = (os.path.getsize(gguf_path) + os.path.getsize(mmproj_path)) / 1024.0
            ref_steps, ref_ids = run_fp32_reference(cfg, weights, prompt_ids, n_decode_steps=1, vision_embeds=ref_vis_emb)
        else:
            cfg, kv, tensors, weights = build_synth_model(mname, seed)
            gguf_path = os.path.join(work_dir, f"{mname}.gguf")
            write_gguf(gguf_path, kv, tensors)
            fsize_kb = os.path.getsize(gguf_path) / 1024.0
            ref_kvt = "q4_0" if mname.startswith("synth_kv_q4_0") else "f32"
            ref_steps, ref_ids = run_fp32_reference(cfg, weights, prompt_ids, n_decode_steps=1, kv_type=ref_kvt)
        assert all(np.all(np.isfinite(s)) for s in ref_steps), f"Non-finite ref logits in {mname}"

        if args.self_test:
            rows.append((mname, f"{fsize_kb:.1f} KB", "self-test", 1.0, 0.0, 1.0, 0.0, True, "PASS"))
            continue

        for wm in wmma_modes:
            dump_path = os.path.join(work_dir, f"{mname}_{wm}.logits.bin")
            if os.path.exists(dump_path):
                os.remove(dump_path)
            cmd = [
                args.exe,
                "--model", gguf_path,
                "--prompt-ids", prompt_str,
                "--max-tokens", "2",
                "--prefill-chunk", str(args.prefill_chunk),
                "--prefill-wmma", wm,
                "--kv-type", ("q4_0" if mname.startswith("synth_kv_q4_0") else "f16"),
                "--temp", "0",
                "--dump-logits", dump_path,
            ]
            if mmproj_path:
                cmd.extend(["--mmproj", mmproj_path])
                for ip in image_paths:
                    cmd.extend(["--image", ip])
            if args.device:
                cmd.extend(["--device", args.device])
            run_env = os.environ.copy()
            if mname == "synth_kv_q4_0_nosplit":
                run_env["STRATA_HRX_DECODE_KV_SPLIT"] = "0"
            proc = subprocess.run(cmd, capture_output=True, text=True, env=run_env)
            if proc.returncode != 0 or not os.path.exists(dump_path):
                print(f"[FAIL] {mname} (wmma={wm}) rc={proc.returncode}")
                print("STDOUT:", proc.stdout[-800:])
                print("STDERR:", proc.stderr[-800:])
                rows.append((mname, f"{fsize_kb:.1f} KB", wm, -1.0, float("inf"), -1.0, float("inf"), False, "RUN_FAIL"))
                all_ok = False
                continue

            gpu_steps = read_dumped_logits(dump_path)
            if len(gpu_steps) < 2:
                rows.append((mname, f"{fsize_kb:.1f} KB", wm, -1.0, float("inf"), -1.0, float("inf"), False, f"STEPS={len(gpu_steps)}"))
                all_ok = False
                continue

            cos0, err0, top0 = compare_logits(ref_steps[0], gpu_steps[0])
            cos1, err1, top1 = compare_logits(ref_steps[1], gpu_steps[1])
            passed = (cos0 >= args.cos_thresh and cos1 >= args.cos_thresh and top0 and top1)
            if not passed:
                all_ok = False
            rows.append((mname, f"{fsize_kb:.1f} KB", wm, cos0, err0, cos1, err1, top0 and top1, "PASS" if passed else "FAIL"))

        # Phase 13: live non-square dynamic-resolution (48x32 JPEG -> 6x4 grid -> 6 merged tokens) on RX 9070 XT
        if not args.self_test and mname == "synth_vlm_qwen25vl_rope2d":
            import json as _json
            rect_rgb = np.zeros((32, 48, 3), dtype=np.uint8)
            rect_rgb[:, :24] = [200, 60, 40]
            rect_rgb[:, 24:] = [40, 160, 210]
            rect_ppm = f"P6\n48 32\n255\n".encode("ascii") + rect_rgb.tobytes()
            rect_jpg_path = os.path.join(work_dir, f"{mname}_rect_48x32.jpg")
            with open(rect_jpg_path, "wb") as rf:
                rf.write(_ppm_to_jpeg(rect_ppm))
            dcmd = [args.exe, "--model", gguf_path, "--mmproj", mmproj_path, "--serve-stdio",
                    "--kv-type", "f16", "--prefill-chunk", str(args.prefill_chunk), "--image-max-pixels", "2048"]
            if args.device:
                dcmd.extend(["--device", args.device])
            dreq1 = _json.dumps({
                "cmd": "generate",
                "content": [{"type": "text", "text": "Rect: "}, {"type": "image_url", "image_url": {"url": rect_jpg_path}}],
                "max_tokens": 2, "temp": 0,
            })
            dreq2 = _json.dumps({"cmd": "quit"})
            dproc = subprocess.run(dcmd, input=dreq1 + "\n" + dreq2 + "\n", capture_output=True, text=True)
            ddones = []
            for ln in dproc.stdout.splitlines():
                ln = ln.strip()
                if ln.startswith("{") and '"done"' in ln:
                    try:
                        obj = _json.loads(ln)
                        if obj.get("event") == "done":
                            ddones.append(obj)
                    except Exception:
                        pass
            d_ok = (dproc.returncode == 0 and len(ddones) == 1 and
                    ddones[0].get("vision_images") == 1 and ddones[0].get("vision_tokens") == 6)
            if not d_ok:
                print(f"[FAIL] vlm_dynamic_res_48x32 rc={dproc.returncode} dones={ddones}")
                print("STDERR:", dproc.stderr[-600:])
                all_ok = False
            rows.append(("vlm_dynamic_res_48x32", f"{fsize_kb:.1f} KB", "dyn-res", 1.0 if d_ok else 0.0, 0.0, 1.0 if d_ok else 0.0, 0.0, d_ok, "PASS" if d_ok else "FAIL"))

        # Phase 10: live --serve-stdio multi-image + <image> marker + VisionEmbedCache hit verification
        if not args.self_test and mname == "synth_vlm_gemma_siglip2_multi" and len(image_paths) == 2:
            import json as _json
            scmd = [args.exe, "--model", gguf_path, "--mmproj", mmproj_path, "--serve-stdio", "--kv-type", "f16", "--prefill-chunk", str(args.prefill_chunk)]
            if args.device:
                scmd.extend(["--device", args.device])
            # Phase 11: mix real .png file + data:image/png;base64,... URI in serve-stdio cache test
            stdio_imgs = [image_paths[0], png_b64_uris[1]] if len(png_b64_uris) == 2 else image_paths
            req1 = _json.dumps({"cmd": "generate", "prompt": "A <image> B <image> C", "images": stdio_imgs, "max_tokens": 2, "temp": 0})
            req2 = _json.dumps({"cmd": "generate", "prompt": "A <image> B <image> C", "images": stdio_imgs, "max_tokens": 2, "temp": 0})
            # Phase 13: 3rd turn using OpenAI-compatible multimodal "content" array (reusing same 2 images -> cache hits=2)
            req3 = _json.dumps({
                "cmd": "generate",
                "content": [
                    {"type": "text", "text": "A "},
                    {"type": "image_url", "image_url": {"url": stdio_imgs[0]}},
                    {"type": "text", "text": " B "},
                    {"type": "image_url", "image_url": {"url": stdio_imgs[1]}},
                    {"type": "text", "text": " C"},
                ],
                "max_tokens": 2, "temp": 0,
            })
            req4 = _json.dumps({"cmd": "quit"})
            sproc = subprocess.run(scmd, input=req1 + "\n" + req2 + "\n" + req3 + "\n" + req4 + "\n", capture_output=True, text=True)
            dones = []
            for ln in sproc.stdout.splitlines():
                ln = ln.strip()
                if ln.startswith("{") and '"done"' in ln:
                    try:
                        obj = _json.loads(ln)
                        if obj.get("event") == "done":
                            dones.append(obj)
                    except Exception:
                        pass
            s_ok = (sproc.returncode == 0 and len(dones) == 3 and
                    dones[0].get("vision_images") == 2 and dones[0].get("vision_tokens") == 8 and dones[0].get("vision_cache_hits") == 0 and
                    dones[1].get("vision_images") == 2 and dones[1].get("vision_tokens") == 8 and dones[1].get("vision_cache_hits") == 2 and
                    dones[2].get("vision_images") == 2 and dones[2].get("vision_tokens") == 8 and dones[2].get("vision_cache_hits") == 2)
            if not s_ok:
                print(f"[FAIL] serve_stdio_vlm_cache rc={sproc.returncode} dones={dones}")
                print("STDERR:", sproc.stderr[-600:])
                all_ok = False
            rows.append(("serve_stdio_vlm_cache", f"{fsize_kb:.1f} KB", "stdio", 1.0 if s_ok else 0.0, 0.0, 1.0 if s_ok else 0.0, 0.0, s_ok, "PASS" if s_ok else "FAIL"))
            # Phase 14a: live dynamic 2D bilinear pos_embd interpolation on SigLIP-2 (48x32 PNG -> 6x4 -> 6 merged tokens)
            rect_png_rgb = np.zeros((32, 48, 3), dtype=np.uint8)
            rect_png_rgb[:, :24] = [50, 180, 90]
            rect_png_rgb[:, 24:] = [190, 80, 170]
            rect_png_ppm = b"P6\n48 32\n255\n" + rect_png_rgb.tobytes()
            rect_png_path = os.path.join(work_dir, f"{mname}_rect_48x32.png")
            with open(rect_png_path, "wb") as rf:
                rf.write(_ppm_to_png_rgba(rect_png_ppm))
            pcmd = [args.exe, "--model", gguf_path, "--mmproj", mmproj_path, "--serve-stdio",
                    "--kv-type", "f16", "--prefill-chunk", str(args.prefill_chunk), "--image-max-pixels", "2048"]
            if args.device:
                pcmd.extend(["--device", args.device])
            preq1 = _json.dumps({
                "cmd": "generate",
                "content": [{"type": "text", "text": "SigLIP2 rect: "}, {"type": "image_url", "image_url": {"url": rect_png_path}}],
                "max_tokens": 2, "temp": 0,
            })
            preq2 = _json.dumps({"cmd": "quit"})
            pproc = subprocess.run(pcmd, input=preq1 + "\n" + preq2 + "\n", capture_output=True, text=True)
            pdones = []
            for ln in pproc.stdout.splitlines():
                ln = ln.strip()
                if ln.startswith("{") and '"done"' in ln:
                    try:
                        obj = _json.loads(ln)
                        if obj.get("event") == "done":
                            pdones.append(obj)
                    except Exception:
                        pass
            p_ok = (pproc.returncode == 0 and len(pdones) == 1 and
                    pdones[0].get("vision_images") == 1 and pdones[0].get("vision_tokens") == 6)
            if not p_ok:
                print(f"[FAIL] vlm_siglip2_pos_interp_48x32 rc={pproc.returncode} dones={pdones}")
                print("STDERR:", pproc.stderr[-600:])
                all_ok = False
            rows.append(("vlm_siglip2_pos_interp_48x32", f"{fsize_kb:.1f} KB", "pos-int", 1.0 if p_ok else 0.0, 0.0, 1.0 if p_ok else 0.0, 0.0, p_ok, "PASS" if p_ok else "FAIL"))

            # Phase 14b: live OpenAI-compatible HTTP multimodal server (/health, /v1/models, /v1/chat/completions stream=False & True)
            import threading as _threading
            import urllib.request as _urlreq
            import importlib.util as _ilu
            srv_mod_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strata_vlm_server.py")
            spec = _ilu.spec_from_file_location("strata_vlm_server", srv_mod_path)
            srv_mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(srv_mod)
            h_ok = False
            h_err = ""
            backend = None
            httpd = None
            try:
                backend = srv_mod.StrataStdioBackend(scmd, model_id="synth-gemma-siglip2")
                httpd = srv_mod.build_server(backend, host="127.0.0.1", port=0, api_key="strata-test-key", allow_remote_images=True)
                port = httpd.server_address[1]
                th = _threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                base_url = f"http://127.0.0.1:{port}"
                import urllib.error as _urlerr
                from http.server import BaseHTTPRequestHandler as _BHRH, ThreadingHTTPServer as _THS
                auth_hdrs = {"Authorization": "Bearer strata-test-key"}
                auth_json_hdrs = {"Content-Type": "application/json", "Authorization": "Bearer strata-test-key"}
                with _urlreq.urlopen(base_url + "/health", timeout=15) as r:
                    hj = _json.loads(r.read().decode("utf-8"))
                auth_rejected = False
                try:
                    _urlreq.urlopen(base_url + "/v1/models", timeout=15)
                except _urlerr.HTTPError as he:
                    auth_rejected = (he.code == 401)
                with _urlreq.urlopen(_urlreq.Request(base_url + "/v1/models", headers=auth_hdrs), timeout=15) as r:
                    mj = _json.loads(r.read().decode("utf-8"))
                with _urlreq.urlopen(_urlreq.Request(base_url + "/v1/models/synth-gemma-siglip2", headers=auth_hdrs), timeout=15) as r:
                    m1 = _json.loads(r.read().decode("utf-8"))
                cmpl_req = _urlreq.Request(
                    base_url + "/v1/completions",
                    data=_json.dumps({"model": "synth-gemma-siglip2", "prompt": "Hello", "max_tokens": 2, "temperature": 0}).encode("utf-8"),
                    headers=auth_json_hdrs,
                )
                with _urlreq.urlopen(cmpl_req, timeout=30) as r:
                    cmpl_res = _json.loads(r.read().decode("utf-8"))
                png16_bytes = _ppm_to_png16_rgba(ppm_list[0])
                class _ImgH(_BHRH):
                    def log_message(self, fmt, *a): pass
                    def do_GET(self):
                        self.send_response(200)
                        self.send_header("Content-Type", "image/png")
                        self.send_header("Content-Length", str(len(png16_bytes)))
                        self.end_headers()
                        self.wfile.write(png16_bytes)
                import base64 as _b64_http
                img_srv = _THS(("127.0.0.1", 0), _ImgH)
                _threading.Thread(target=img_srv.serve_forever, daemon=True).start()
                loopback_png16_uri = f"http://127.0.0.1:{img_srv.server_address[1]}/img0_16bit.png"
                # SSRF guard check: loopback remote image URL must be rejected with HTTP 400
                ssrf_rejected = False
                try:
                    ssrf_payload = {
                        "model": "synth-gemma-siglip2",
                        "messages": [{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": loopback_png16_uri}},
                        ]}],
                        "max_tokens": 2,
                        "temperature": 0,
                        "stream": False,
                    }
                    ssrf_req = _urlreq.Request(base_url + "/v1/chat/completions",
                                               data=_json.dumps(ssrf_payload).encode("utf-8"),
                                               headers=auth_json_hdrs)
                    _urlreq.urlopen(ssrf_req, timeout=15)
                except _urlerr.HTTPError as he:
                    ssrf_rejected = (he.code == 400)
                png16_uri = "data:image/png;base64," + _b64_http.b64encode(png16_bytes).decode("ascii")
                payload = {
                    "model": "synth-gemma-siglip2",
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "A "},
                            {"type": "image_url", "image_url": {"url": png16_uri}},
                            {"type": "text", "text": " B "},
                            {"type": "image_url", "image_url": {"url": stdio_imgs[1]}},
                        ],
                    }],
                    "max_tokens": 2,
                    "temperature": 0,
                    "stream": False,
                }
                req_a = _urlreq.Request(base_url + "/v1/chat/completions",
                                        data=_json.dumps(payload).encode("utf-8"),
                                        headers=auth_json_hdrs)
                with _urlreq.urlopen(req_a, timeout=30) as r:
                    res_a = _json.loads(r.read().decode("utf-8"))
                # Second call: stream=True SSE reusing exact same 2 images -> vision_cache_hits == 2
                payload["stream"] = True
                req_b = _urlreq.Request(base_url + "/v1/chat/completions",
                                        data=_json.dumps(payload).encode("utf-8"),
                                        headers=auth_json_hdrs)
                sse_done_chunk = None
                saw_done_sentinel = False
                saw_role_chunk = False
                with _urlreq.urlopen(req_b, timeout=30) as r:
                    for raw_ln in r:
                        ln = raw_ln.decode("utf-8", errors="replace").strip()
                        if ln == "data: [DONE]":
                            saw_done_sentinel = True
                        elif ln.startswith("data: "):
                            ch = _json.loads(ln[6:])
                            if ch.get("choices") and ch["choices"][0].get("delta", {}).get("role") == "assistant":
                                saw_role_chunk = True
                            if "strata_vision" in ch:
                                sse_done_chunk = ch
                img_srv.shutdown()
                img_srv.server_close()
                va = res_a.get("strata_vision", {})
                vb = (sse_done_chunk or {}).get("strata_vision", {})
                tpl_qwen, _ = srv_mod.flatten_openai_messages(payload["messages"], chat_format="chatml")
                tpl_gemma, _ = srv_mod.flatten_openai_messages(payload["messages"], chat_format="gemma")
                tpl_mistral, _ = srv_mod.flatten_openai_messages(payload["messages"], chat_format="mistral")
                tpl_ok = ("<|vision_start|><|image_pad|><|vision_end|>" in tpl_qwen and
                          "<start_of_turn>user" in tpl_gemma and "<start_of_image>" in tpl_gemma and
                          "[INST]" in tpl_mistral and "<image>" in tpl_mistral)
                h_ok = (hj.get("status") == "ok" and
                        hj.get("chat_format") in ("gemma", "llama3") and
                        len(mj.get("data", [])) == 1 and
                        m1.get("id") == "synth-gemma-siglip2" and
                        auth_rejected and ssrf_rejected and saw_role_chunk and
                        srv_mod.default_stop_sequences("chatml") == ["<|im_end|>", "<|endoftext|>"] and
                        cmpl_res.get("object") == "text_completion" and
                        tpl_ok and
                        va.get("vision_images") == 2 and va.get("vision_tokens") == 8 and va.get("vision_cache_hits") == 0 and
                        saw_done_sentinel and
                        vb.get("vision_images") == 2 and vb.get("vision_tokens") == 8 and vb.get("vision_cache_hits") == 2)
                if not h_ok:
                    h_err = f"hj={hj} ssrf={ssrf_rejected} va={va} vb={vb} done={saw_done_sentinel}"
            except Exception as exc:
                h_err = str(exc)
            finally:
                if httpd is not None:
                    httpd.shutdown()
                    httpd.server_close()
                if backend is not None:
                    backend.close()
            if not h_ok:
                print(f"[FAIL] openai_http_vlm_server: {h_err}")
                all_ok = False
            rows.append(("openai_http_vlm_server", f"{fsize_kb:.1f} KB", "http", 1.0 if h_ok else 0.0, 0.0, 1.0 if h_ok else 0.0, 0.0, h_ok, "PASS" if h_ok else "FAIL"))

    print("\n| Model | Size | WMMA | PF Cos | PF MaxErr | Dec Cos | Dec MaxErr | Top1 | Status |")
    print("| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- |")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.6f} | {r[4]:.4e} | {r[5]:.6f} | {r[6]:.4e} | {'OK' if r[7] else 'MISMATCH'} | **{r[8]}** |")

    if not args.keep_dir:
        import shutil
        shutil.rmtree(work_dir, ignore_errors=True)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
