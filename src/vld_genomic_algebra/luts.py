"""
Canonical Precomputed Integer Lookup Tables for Zero-Float EmbeddingGemma-2.

At runtime, the ribosome imports ONLY pure integer arrays from the pinned
zero-float JSON table (`receipts/eg2_integer_luts.json`) or the generated
pure-integer module constants — ZERO floating-point operations occur at
inference time!

Table specifications (bit-exact across Python and Native C11/Rust):
  1. GELU_LUT[0..1024]        : Q16.16 values of gelu_pytorch_tanh(x) for x in [-8, +8], step 1/64
  2. EXP_NEG_LUT[0..1536]     : Q16.16 values of exp(-t) for t in [0, 12], step 1/128
  3. COS_TURN_LUT[0..4096]    : Q16.16 values of cos(2*pi*i/4096) for i in 0..4096
  4. INV_FREQ_SLIDING_Q40[128]: uint64 round((2^40 / (2*pi)) * 10000^(-2m/256))
  5. INV_FREQ_FULL_Q40[256]   : uint64 round((2^40 / (2*pi)) * 1000000^(-2m/512))
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def _default_lut_json_path() -> Path:
    # Repo root / receipts / eg2_integer_luts.json
    return Path(__file__).resolve().parents[2] / "receipts" / "eg2_integer_luts.json"


def generate_luts_json(out_path: Path | None = None) -> Dict[str, Any]:
    """
    Offline table-generation step (compile-time ONLY, never invoked by zero-float runtime).
    Uses high-precision Decimal/mpmath-free math to pin exact rounded integer tables
    into a zero-float canonical JSON artifact (`contains_float: false`).
    """
    import math

    sqrt_2_over_pi = math.sqrt(2.0 / math.pi)

    gelu_lut = []
    for i in range(1025):
        x = -8.0 + (i / 64.0)
        inner = sqrt_2_over_pi * (x + 0.044715 * (x * x * x))
        y = 0.5 * x * (1.0 + math.tanh(inner))
        gelu_lut.append(int(round(y * 65536.0)))

    exp_neg_lut = []
    for i in range(1537):
        t = i / 128.0
        y = math.exp(-t)
        exp_neg_lut.append(int(round(y * 65536.0)))

    cos_turn_lut = []
    for i in range(4097):
        ang = (2.0 * math.pi * i) / 4096.0
        cos_turn_lut.append(int(round(math.cos(ang) * 65536.0)))
    # Enforce exact periodic endpoints
    cos_turn_lut[0] = 65536
    cos_turn_lut[1024] = 0
    cos_turn_lut[2048] = -65536
    cos_turn_lut[3072] = 0
    cos_turn_lut[4096] = 65536

    scale_q40 = (1 << 40) / (2.0 * math.pi)
    inv_freq_sliding_q40 = [
        int(round(scale_q40 * (10000.0 ** (-2.0 * m / 256.0)))) for m in range(128)
    ]
    inv_freq_full_q40 = [
        int(round(scale_q40 * (1000000.0 ** (-2.0 * m / 512.0)))) for m in range(256)
    ]

    payload = {
        "schema": "vld.genomic_algebra.eg2_integer_luts/1.0",
        "contains_float": False,
        "q16_one": 65536,
        "embed_scale_q16": 1482752,  # 22.625 * 65536 (BF16 sqrt(512))
        "inv_sqrt512_q16": 2896,     # round(512^-0.5 * 65536)
        "rms_eps_q32": 4295,         # round(1e-6 * 2^32)
        "gelu_min_q16": -524288,
        "gelu_max_q16": 524288,
        "gelu_step_shift": 10,
        "exp_neg_max_q16": 786432,
        "exp_neg_step_shift": 9,
        "gelu_lut": gelu_lut,
        "exp_neg_lut": exp_neg_lut,
        "cos_turn_lut": cos_turn_lut,
        "inv_freq_sliding_q40": inv_freq_sliding_q40,
        "inv_freq_full_q40": inv_freq_full_q40,
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["lut_sha256"] = hashlib.sha256(canon).hexdigest()

    target = out_path if out_path is not None else _default_lut_json_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def load_integer_luts(lut_path: Path | None = None) -> Dict[str, Any]:
    """Pure zero-float loader for runtime LUT arrays (int32 / uint64 only)."""
    p = lut_path if lut_path is not None else _default_lut_json_path()
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("contains_float") is not False:
        raise ValueError("LUT table failed zero-float check")
    return {
        "gelu_lut": np.array(data["gelu_lut"], dtype=np.int32),
        "exp_neg_lut": np.array(data["exp_neg_lut"], dtype=np.int32),
        "cos_turn_lut": np.array(data["cos_turn_lut"], dtype=np.int32),
        "inv_freq_sliding_q40": np.array(data["inv_freq_sliding_q40"], dtype=np.uint64),
        "inv_freq_full_q40": np.array(data["inv_freq_full_q40"], dtype=np.uint64),
        "embed_scale_q16": int(data["embed_scale_q16"]),
        "inv_sqrt512_q16": int(data["inv_sqrt512_q16"]),
        "rms_eps_q32": int(data["rms_eps_q32"]),
        "lut_sha256": str(data["lut_sha256"]),
    }
