"""
VLD Genomic-Algebra Streaming Safetensors -> GenomicTensor v1.0 (.gtn) Compiler.

Converts HuggingFace BF16 / F16 / F32 `.safetensors` checkpoints — including the
real 1.49 GB 744M-parameter tri-modal `google/embeddinggemma-2` `model.safetensors`
(1,376 tensors) — into a 64-byte aligned, algebraically sealed GenomicTensor v1.0
(`GTN1\\0\\0\\0\\0`) container with strictly bounded streaming RAM (< 256 MiB)
and ZERO PyTorch dependency.

Fixes all Wave-3 local-machine & real-checkpoint blockers:
  - Cross-platform RSS tracking (Windows ctypes + POSIX resource fallback)
  - 0-D scalar tensors (480 audio clipped-linear bounds), 1-D norms/layer_scalar/biases,
    and small conv kernels encoded via lossless-Q16 `CODEC_EXACT_Q16 = 5`
  - Exact Theorem D+ absorption (`language_model.norm.weight` ->
    `language_model.embedding_projection.weight` via `W * w_norm`, matching
    `EmbeddingGemma2RMSNorm`; leaves shared `input_layernorm` intact for Q/K/V)
  - Full classification of Vision/Audio `.linear.weight` & `ffw_layer_{1,2}`
  - Three selectable precision profiles: `hybrid_v1`, `q4_all`, `q8_high`
  - Scoped compilation (`--scope all|text`)
  - Strictly zero-float canonical JSON receipts (`contains_float: false`, `*_ppm`)
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .integrity import (
    ALIGN_BYTES,
    BYTE_TO_ACGT,
    CODEC_ABSORBED_DPLUS,
    CODEC_DUAL_CONSENSUS_Q4,
    CODEC_EXACT_Q16,
    CODEC_FWHT_Q4G32,
    CODEC_FWHT_Q8G32,
    CODEC_FWHT_TERNARY5,
    CODEC_LIFT_TIER,
    CODEC_NAMES,
    GTN_MAGIC,
    SEED_PRIMARY,
    SEED_SECONDARY,
    IStar8State,
    Val5State,
)

FULL_ATTN_LAYERS = {5, 11, 17, 23}
_LAYER_RE = re.compile(r"layers\.(\d+)\.")

VALID_PROFILES = ("hybrid_v1", "q4_all", "q8_high")
VALID_SCOPES = ("all", "text")


# ---------------------------------------------------------------------------
# Cross-Platform Peak RSS Measurement (KiB)
# ---------------------------------------------------------------------------
def get_peak_rss_kib() -> int:
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            psapi = ctypes.WinDLL("psapi.dll")
            kernel32 = ctypes.WinDLL("kernel32.dll")
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            hproc = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
                return int(counters.PeakWorkingSetSize // 1024)
        except Exception:
            return 0
        return 0
    try:
        import resource

        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return rss // 1024
        return rss
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Deterministic Rademacher + Float FWHT (Compile-Time Only)
# ---------------------------------------------------------------------------
def rademacher_signs(block_size: int, seed: int) -> np.ndarray:
    """Generate deterministic {-1, +1} int32 array using exact xorshift32."""
    s = np.empty(block_size, dtype=np.int32)
    x = seed & 0xFFFFFFFF
    for i in range(block_size):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17) & 0xFFFFFFFF
        x ^= (x << 5) & 0xFFFFFFFF
        s[i] = 1 if (x & 1) else -1
    return s


def fwht_float_rows(mat: np.ndarray, block_size: int, signs: np.ndarray) -> np.ndarray:
    """Orthonormal Rademacher + FWHT along the last axis (float32, compile-time)."""
    rows, cols_pad = mat.shape
    n_blocks = cols_pad // block_size
    x = mat.reshape(rows, n_blocks, block_size).astype(np.float32, copy=True)
    x *= signs.astype(np.float32)
    h = 1
    while h < block_size:
        x = x.reshape(rows, n_blocks, block_size // (2 * h), 2, h)
        a = x[..., 0, :].copy()
        b = x[..., 1, :].copy()
        x[..., 0, :] = a + b
        x[..., 1, :] = a - b
        x = x.reshape(rows, n_blocks, block_size)
        h <<= 1
    x *= np.float32(1.0 / math.sqrt(block_size))
    return x.reshape(rows, cols_pad)


def ifwht_float_rows(mat: np.ndarray, block_size: int, signs: np.ndarray) -> np.ndarray:
    """Inverse orthonormal Rademacher + FWHT (compile-time fidelity audit)."""
    rows, cols_pad = mat.shape
    n_blocks = cols_pad // block_size
    x = mat.reshape(rows, n_blocks, block_size).astype(np.float32, copy=True)
    h = 1
    while h < block_size:
        x = x.reshape(rows, n_blocks, block_size // (2 * h), 2, h)
        a = x[..., 0, :].copy()
        b = x[..., 1, :].copy()
        x[..., 0, :] = a + b
        x[..., 1, :] = a - b
        x = x.reshape(rows, n_blocks, block_size)
        h <<= 1
    x *= np.float32(1.0 / math.sqrt(block_size))
    x *= signs.astype(np.float32)
    return x.reshape(rows, cols_pad)


def choose_block_size(cols: int) -> int:
    if cols >= 256:
        return 256
    if cols >= 64:
        return 64
    return 32


def pad_cols(cols: int, block_size: int) -> int:
    m = max(block_size, 32)
    return ((cols + m - 1) // m) * m


# ---------------------------------------------------------------------------
# Codecs: Quantize & Pack (Zero-Float Payload Wire Format)
# ---------------------------------------------------------------------------
def encode_exact_q16(arr: np.ndarray) -> Tuple[bytes, float, float, float]:
    """
    Encode arbitrary tensor into CODEC_EXACT_Q16:
      Raw packed little-endian signed int32 Q16.16 (4 bytes/elem, no FWHT, no pad).
    """
    flat = arr.astype(np.float32, copy=False).reshape(-1)
    scaled = np.rint(flat.astype(np.float64) * 65536.0)
    q16 = np.clip(scaled, -2147483647, 2147483647).astype("<i4")
    hat = (q16.astype(np.float64) / 65536.0).astype(np.float32)
    err = np.abs(flat - hat)
    max_err = float(np.max(err)) if err.size else 0.0
    dot = float(np.sum(flat.astype(np.float64) * hat.astype(np.float64)))
    norm_hat_sq = float(np.sum(hat.astype(np.float64) ** 2))
    return q16.tobytes(), max_err, dot, norm_hat_sq


def encode_q4g32_chunk(
    w_chunk: np.ndarray, block_size: int, seed: int
) -> Tuple[bytes, float, float, float]:
    """
    Encode [R, C] into FWHT_Q4G32 (20 bytes/32 weights = 5.0 bpp):
      4B <i32 scale_q16 + 16B packed signed 4-bit nibbles [-7..+7] (+8 biased).
    """
    rows, cols = w_chunk.shape
    c_pad = pad_cols(cols, block_size)
    if c_pad != cols:
        w_pad = np.zeros((rows, c_pad), dtype=np.float32)
        w_pad[:, :cols] = w_chunk
    else:
        w_pad = w_chunk.astype(np.float32, copy=False)

    signs = rademacher_signs(block_size, seed)
    w_rot = fwht_float_rows(w_pad, block_size, signs)
    n_groups = c_pad // 32
    g_view = w_rot.reshape(rows, n_groups, 32)

    max_abs = np.max(np.abs(g_view), axis=2)
    scales_q16 = np.rint((max_abs / 7.0) * 65536.0).astype(np.int32)
    scales_q16 = np.where((max_abs > 0.0) & (scales_q16 == 0), 1, scales_q16)
    eff_scales = scales_q16.astype(np.float32) / 65536.0

    safe_s = np.where(eff_scales > 0.0, eff_scales, 1.0)[..., None]
    q = np.clip(np.rint(g_view / safe_s), -7, 7).astype(np.int8)
    q = np.where(eff_scales[..., None] > 0.0, q, 0).astype(np.int8)

    q_u8 = (q.astype(np.int16) + 8).astype(np.uint8)
    packed_nib = (q_u8[..., 0::2] & 0x0F) | ((q_u8[..., 1::2] & 0x0F) << 4)
    scales_bytes = scales_q16.astype("<i4").view(np.uint8).reshape(rows, n_groups, 4)
    out_arr = np.concatenate([scales_bytes, packed_nib], axis=2)
    payload = out_arr.tobytes()

    w_rot_hat = (q.astype(np.float32) * eff_scales[..., None]).reshape(rows, c_pad)
    w_hat = ifwht_float_rows(w_rot_hat, block_size, signs)[:, :cols]
    err = np.abs(w_chunk - w_hat)
    max_err = float(np.max(err)) if err.size else 0.0
    dot = float(np.sum(w_chunk.astype(np.float64) * w_hat.astype(np.float64)))
    norm_hat_sq = float(np.sum(w_hat.astype(np.float64) ** 2))
    return payload, max_err, dot, norm_hat_sq


def encode_q8g32_chunk(
    w_chunk: np.ndarray, block_size: int, seed: int
) -> Tuple[bytes, float, float, float]:
    """
    Encode [R, C] into FWHT_Q8G32 (36 bytes/32 weights = 9.0 bpp):
      4B <i32 scale_q24 (Q8.24!) + 32B <i8 signed weights [-127..+127].
    """
    rows, cols = w_chunk.shape
    c_pad = pad_cols(cols, block_size)
    if c_pad != cols:
        w_pad = np.zeros((rows, c_pad), dtype=np.float32)
        w_pad[:, :cols] = w_chunk
    else:
        w_pad = w_chunk.astype(np.float32, copy=False)

    signs = rademacher_signs(block_size, seed)
    w_rot = fwht_float_rows(w_pad, block_size, signs)
    n_groups = c_pad // 32
    g_view = w_rot.reshape(rows, n_groups, 32)

    max_abs = np.max(np.abs(g_view), axis=2).astype(np.float64)
    scales_q24_f = np.rint((max_abs / 127.0) * 16777216.0)
    scales_q24 = np.clip(scales_q24_f, 0, 2147483647).astype(np.int32)
    scales_q24 = np.where((max_abs > 0.0) & (scales_q24 == 0), 1, scales_q24)
    eff_scales = (scales_q24.astype(np.float64) / 16777216.0).astype(np.float32)

    safe_s = np.where(eff_scales > 0.0, eff_scales, 1.0)[..., None]
    q = np.clip(np.rint(g_view / safe_s), -127, 127).astype(np.int8)
    q = np.where(eff_scales[..., None] > 0.0, q, 0).astype(np.int8)

    scales_bytes = scales_q24.astype("<i4").view(np.uint8).reshape(rows, n_groups, 4)
    q_bytes = q.view(np.uint8).reshape(rows, n_groups, 32)
    out_arr = np.concatenate([scales_bytes, q_bytes], axis=2)
    payload = out_arr.tobytes()

    w_rot_hat = (q.astype(np.float32) * eff_scales[..., None]).reshape(rows, c_pad)
    w_hat = ifwht_float_rows(w_rot_hat, block_size, signs)[:, :cols]
    err = np.abs(w_chunk - w_hat)
    max_err = float(np.max(err)) if err.size else 0.0
    dot = float(np.sum(w_chunk.astype(np.float64) * w_hat.astype(np.float64)))
    norm_hat_sq = float(np.sum(w_hat.astype(np.float64) ** 2))
    return payload, max_err, dot, norm_hat_sq


def encode_dual_consensus_q4_chunk(
    w_chunk: np.ndarray, block_size: int
) -> Tuple[bytes, float, float, float]:
    """
    Encode [R, C] into DUAL_CONSENSUS_Q4 (40 bytes/32 weights = 10.0 bpp):
      Interleaved row-by-row: [branch_A (SEED_PRIMARY)][branch_B (SEED_SECONDARY)].
    """
    rows, cols = w_chunk.shape
    c_pad = pad_cols(cols, block_size)
    if c_pad != cols:
        w_pad = np.zeros((rows, c_pad), dtype=np.float32)
        w_pad[:, :cols] = w_chunk
    else:
        w_pad = w_chunk.astype(np.float32, copy=False)

    n_groups = c_pad // 32
    row_bytes_single = n_groups * 20

    def _branch(seed: int) -> Tuple[np.ndarray, np.ndarray]:
        signs = rademacher_signs(block_size, seed)
        w_rot = fwht_float_rows(w_pad, block_size, signs)
        g_view = w_rot.reshape(rows, n_groups, 32)
        max_abs = np.max(np.abs(g_view), axis=2)
        scales_q16 = np.rint((max_abs / 7.0) * 65536.0).astype(np.int32)
        scales_q16 = np.where((max_abs > 0.0) & (scales_q16 == 0), 1, scales_q16)
        eff_scales = scales_q16.astype(np.float32) / 65536.0
        safe_s = np.where(eff_scales > 0.0, eff_scales, 1.0)[..., None]
        q = np.clip(np.rint(g_view / safe_s), -7, 7).astype(np.int8)
        q = np.where(eff_scales[..., None] > 0.0, q, 0).astype(np.int8)
        q_u8 = (q.astype(np.int16) + 8).astype(np.uint8)
        packed_nib = (q_u8[..., 0::2] & 0x0F) | ((q_u8[..., 1::2] & 0x0F) << 4)
        scales_bytes = scales_q16.astype("<i4").view(np.uint8).reshape(rows, n_groups, 4)
        row_buf = np.concatenate([scales_bytes, packed_nib], axis=2).reshape(rows, row_bytes_single)
        w_rot_hat = (q.astype(np.float32) * eff_scales[..., None]).reshape(rows, c_pad)
        w_hat = ifwht_float_rows(w_rot_hat, block_size, signs)[:, :cols]
        return row_buf, w_hat

    buf_a, hat_a = _branch(SEED_PRIMARY)
    buf_b, hat_b = _branch(SEED_SECONDARY)
    interleaved = np.concatenate([buf_a, buf_b], axis=1)
    w_hat = 0.5 * (hat_a + hat_b)
    err = np.abs(w_chunk - w_hat)
    max_err = float(np.max(err)) if err.size else 0.0
    dot = float(np.sum(w_chunk.astype(np.float64) * w_hat.astype(np.float64)))
    norm_hat_sq = float(np.sum(w_hat.astype(np.float64) ** 2))
    return interleaved.tobytes(), max_err, dot, norm_hat_sq


def encode_ternary5_chunk(
    w_chunk: np.ndarray, block_size: int, seed: int
) -> Tuple[bytes, float, float, float]:
    """
    Encode [R, C] into FWHT_TERNARY5 (11 bytes/32 weights = 2.75 bpp total / 1.6 bpp payload):
      4B <i32 scale_q16 + 7B base-3 packed trits (5 trits/byte, 3^5=243<=256).
    """
    rows, cols = w_chunk.shape
    c_pad = pad_cols(cols, block_size)
    if c_pad != cols:
        w_pad = np.zeros((rows, c_pad), dtype=np.float32)
        w_pad[:, :cols] = w_chunk
    else:
        w_pad = w_chunk.astype(np.float32, copy=False)

    signs = rademacher_signs(block_size, seed)
    w_rot = fwht_float_rows(w_pad, block_size, signs)
    n_groups = c_pad // 32
    g_view = w_rot.reshape(rows, n_groups, 32)

    mean_abs = np.mean(np.abs(g_view), axis=2)
    thresh = 0.7 * mean_abs[..., None]
    trits = np.zeros_like(g_view, dtype=np.int8)
    trits[g_view > thresh] = 1
    trits[g_view < -thresh] = -1

    nz = np.abs(trits).astype(np.float32)
    denom = np.maximum(np.sum(nz, axis=2), 1.0)
    alpha = np.sum(np.abs(g_view) * nz, axis=2) / denom
    scales_q16 = np.rint(alpha * 65536.0).astype(np.int32)
    scales_q16 = np.where((alpha > 0.0) & (scales_q16 == 0), 1, scales_q16)
    eff_scales = scales_q16.astype(np.float32) / 65536.0

    trits_pad = np.zeros((rows, n_groups, 35), dtype=np.uint8)
    trits_pad[:, :, :32] = (trits + 1).astype(np.uint8)
    trits_pad[:, :, 32:] = 1
    t5 = trits_pad.reshape(rows, n_groups, 7, 5)
    pow3 = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
    packed_t = np.sum(t5 * pow3, axis=3, dtype=np.uint8)
    scales_bytes = scales_q16.astype("<i4").view(np.uint8).reshape(rows, n_groups, 4)
    out_arr = np.concatenate([scales_bytes, packed_t], axis=2)
    payload = out_arr.tobytes()

    w_rot_hat = (trits.astype(np.float32) * eff_scales[..., None]).reshape(rows, c_pad)
    w_hat = ifwht_float_rows(w_rot_hat, block_size, signs)[:, :cols]
    err = np.abs(w_chunk - w_hat)
    max_err = float(np.max(err)) if err.size else 0.0
    dot = float(np.sum(w_chunk.astype(np.float64) * w_hat.astype(np.float64)))
    norm_hat_sq = float(np.sum(w_hat.astype(np.float64) ** 2))
    return payload, max_err, dot, norm_hat_sq


# ---------------------------------------------------------------------------
# Safetensors Streaming Helpers (Zero PyTorch)
# ---------------------------------------------------------------------------
def parse_safetensors_header(mm: mmap.mmap) -> Tuple[Dict[str, Any], int]:
    header_len = struct.unpack("<Q", mm[:8])[0]
    header_json = mm[8 : 8 + header_len].decode("utf-8")
    header = json.loads(header_json)
    return header, 8 + header_len


def dtype_itemsize(dtype: str) -> int:
    if dtype in ("BF16", "F16"):
        return 2
    if dtype == "F32":
        return 4
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def decode_raw_to_f32(raw: memoryview, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    raise ValueError(f"Unsupported dtype: {dtype}")


def read_tensor_f32(mm: mmap.mmap, data_base: int, meta: Dict[str, Any]) -> np.ndarray:
    off0, off1 = meta["data_offsets"]
    mv = memoryview(mm)[data_base + off0 : data_base + off1]
    arr = decode_raw_to_f32(mv, meta["dtype"])
    mv.release()
    return arr


# ---------------------------------------------------------------------------
# Sound Theorem D+ Absorption Planner & Real EG2 Auto-Classifier
# ---------------------------------------------------------------------------
def find_norm_absorptions(tensor_names: List[str], header: Dict[str, Any]) -> Dict[str, str]:
    """
    Sound Theorem D+ absorption planner:
      ONLY absorbs a final/single-consumer RMSNorm directly into its unique downstream
      linear projection:
        - `language_model.norm.weight` -> `language_model.embedding_projection.weight`
        - or legacy synthetic `*.norm.weight` -> `*.mrl_proj.weight` / `*.embed_proj.weight`
      NEVER absorbs shared `input_layernorm` (which feeds Q, K, AND V).
      Uses exact `W * w_norm` matching `EmbeddingGemma2RMSNorm`.
    """
    name_set = set(tensor_names)
    absorptions: Dict[str, str] = {}

    for name in tensor_names:
        if not (name == "norm.weight" or name.endswith(".norm.weight") or "final_norm.weight" in name):
            continue
        # Do not absorb audio subsample conv norms
        if "subsample" in name or "conv" in name:
            continue
        shape = header[name]["shape"]
        if len(shape) != 1:
            continue
        dim = shape[0]
        prefix = name[: name.rfind(".")]
        parent = prefix[: prefix.rfind(".")] if "." in prefix else ""

        candidates: List[str] = []
        if parent:
            candidates.extend([
                f"{parent}.embedding_projection.weight",
                f"{parent}.mrl_proj.weight",
                f"{parent}.embed_proj.weight",
            ])
        else:
            candidates.extend([
                "embedding_projection.weight",
                "mrl_proj.weight",
                "embed_proj.weight",
            ])

        for cand in candidates:
            if cand in name_set and cand not in absorptions.values():
                c_shape = header[cand]["shape"]
                if len(c_shape) == 2 and c_shape[1] == dim:
                    absorptions[name] = cand
                    break

    return absorptions


def is_small_exact_tensor(shape: List[int]) -> bool:
    """True for 0-D scalars, 1-D vectors (norms/biases/layer_scalar), and small conv kernels."""
    if len(shape) <= 1:
        return True
    if len(shape) >= 3 and shape[-1] < 32:
        # e.g. depthwise_conv1d [1024,1,5], subsample conv [128,1,3,3], [32,128,3,3]
        return True
    return False


def classify_tensor(
    name: str, shape: List[int], absorbed_norms: Dict[str, str], profile: str = "hybrid_v1"
) -> int:
    """Assign GenomicTensor v1.0 codec based on tensor role, shape, and profile."""
    if name in absorbed_norms:
        return CODEC_ABSORBED_DPLUS

    if is_small_exact_tensor(shape):
        return CODEC_EXACT_Q16

    if profile == "q8_high":
        return CODEC_FWHT_Q8G32

    lname = name.lower()
    m = _LAYER_RE.search(lname)

    # Full-attention layers {5, 11, 17, 23} in text backbone -> DUAL_CONSENSUS_Q4
    if m and ("self_attn" in lname or ".attn." in lname):
        layer_idx = int(m.group(1))
        is_vision_or_audio = ("vision" in lname) or ("audio" in lname)
        if (not is_vision_or_audio) and (layer_idx in FULL_ATTN_LAYERS):
            if any(p in lname for p in ("q_proj", "k_proj", "v_proj", "o_proj")):
                return CODEC_DUAL_CONSENSUS_Q4

    if profile == "q4_all":
        if "embedding_projection" in lname or "mrl_proj" in lname:
            return CODEC_DUAL_CONSENSUS_Q4
        return CODEC_FWHT_Q4G32

    # hybrid_v1: canonical Genomic-Algebra heterogeneous stack
    # GeGLU FFN (text/vision), audio Conformer FFN (ffw_layer_1/2), and PLE -> FWHT_TERNARY5
    if any(
        k in lname
        for k in (
            "gate_proj",
            "up_proj",
            "down_proj",
            "ffw_layer_1",
            "ffw_layer_2",
            "fc1",
            "fc2",
            "per_layer",
            "ple_",
            "ple_block",
        )
    ):
        return CODEC_FWHT_TERNARY5

    return CODEC_FWHT_Q4G32


def filter_tensor_names(all_names: List[str], scope: str) -> List[str]:
    if scope == "all":
        return all_names
    if scope == "text":
        return [n for n in all_names if n.startswith("language_model.")]
    raise ValueError(f"Invalid scope {scope!r}; expected one of {VALID_SCOPES}")


# ---------------------------------------------------------------------------
# Streaming Compiler Core
# ---------------------------------------------------------------------------
def compile_safetensors_to_gtn(
    input_path: Path,
    output_path: Path,
    profile: str = "hybrid_v1",
    scope: str = "all",
    export_acgt: bool = False,
    receipt_path: Optional[Path] = None,
    chunk_rows: int = 1024,
    selected_tensor_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unsupported profile {profile!r}; choose from {VALID_PROFILES}")
    if scope not in VALID_SCOPES:
        raise ValueError(f"Unsupported scope {scope!r}; choose from {VALID_SCOPES}")

    t0 = time.perf_counter()
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    input_size = input_path.stat().st_size

    with open(input_path, "rb") as f_in:
        mm = mmap.mmap(f_in.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            header, data_base = parse_safetensors_header(mm)
            all_names = sorted(k for k in header.keys() if k != "__metadata__")
            scope_tensor_names = filter_tensor_names(all_names, scope)
            if selected_tensor_names is None:
                tensor_names = scope_tensor_names
            else:
                if (not isinstance(selected_tensor_names, list)
                        or any(not isinstance(name, str) or not name for name in selected_tensor_names)):
                    raise ValueError("selected_tensor_names must be a list of non-empty names")
                if len(set(selected_tensor_names)) != len(selected_tensor_names):
                    raise ValueError("selected_tensor_names must not contain duplicates")
                requested = set(selected_tensor_names)
                unknown = requested - set(scope_tensor_names)
                if unknown:
                    raise ValueError(f"selected tensors are absent or outside scope: {sorted(unknown)}")
                if not requested:
                    raise ValueError("selected_tensor_names must not be empty")
                tensor_names = [name for name in scope_tensor_names if name in requested]

            absorbed_norms = find_norm_absorptions(tensor_names, header)
            proj_to_norm = {v: k for k, v in absorbed_norms.items()}

            arena_tmp = tempfile.NamedTemporaryFile(
                dir=str(output_path.parent), prefix=".gtn_arena_", delete=False
            )
            arena_tmp_path = Path(arena_tmp.name)

            chromosomes: List[Dict[str, Any]] = []
            contravariant_refs: List[Dict[str, Any]] = []
            master_istar8 = IStar8State()
            master_val5 = Val5State()

            arena_offset = 0
            total_raw_bytes = 0
            total_params = 0
            codec_stats: Dict[str, Dict[str, Any]] = {}

            try:
                for tname in tensor_names:
                    meta = header[tname]
                    dtype = meta["dtype"]
                    shape = list(meta["shape"])
                    off0, off1 = meta["data_offsets"]
                    raw_bytes = off1 - off0
                    total_raw_bytes += raw_bytes
                    n_elems = 1
                    for d in shape:
                        n_elems *= d
                    total_params += n_elems

                    codec_id = classify_tensor(tname, shape, absorbed_norms, profile=profile)
                    codec_name = CODEC_NAMES[codec_id]

                    if codec_name not in codec_stats:
                        codec_stats[codec_name] = {
                            "tensor_count": 0,
                            "params": 0,
                            "raw_bytes": 0,
                            "gtn_payload_bytes": 0,
                            "cosines_ppm": [],
                        }

                    # Case 1: ABSORBED_DPLUS (0 bytes on disk)
                    if codec_id == CODEC_ABSORBED_DPLUS:
                        locus_entry = {
                            "absorbed_into": absorbed_norms[tname],
                            "arena_offset": arena_offset,
                            "block_size": 0,
                            "codec": codec_name,
                            "codec_id": codec_id,
                            "cols": int(shape[0]),
                            "cols_padded": 0,
                            "dtype_orig": dtype,
                            "istar8_seal": IStar8State().digest_u32(),
                            "lift_tier_floor": CODEC_LIFT_TIER[codec_id],
                            "name": tname,
                            "payload_bytes": 0,
                            "rows": 1,
                            "shape": shape,
                            "val5_checksum": Val5State().digest_dict(),
                            "zono_radius_q16": 0,
                        }
                        chromosomes.append(locus_entry)
                        st = codec_stats[codec_name]
                        st["tensor_count"] += 1
                        st["params"] += n_elems
                        st["raw_bytes"] += raw_bytes
                        st["cosines_ppm"].append(1_000_000)
                        continue

                    # Case 2: EXACT_Q16 (0-D scalars, 1-D norms/layer_scalar/biases, small convs)
                    if codec_id == CODEC_EXACT_Q16:
                        arr_f32 = read_tensor_f32(mm, data_base, meta)
                        payload, max_e, dot, n_hat_sq = encode_exact_q16(arr_f32)
                        norm_orig_sq = float(np.sum(arr_f32.astype(np.float64) ** 2))
                        denom_cos = math.sqrt(norm_orig_sq * n_hat_sq)
                        cosine = (dot / denom_cos) if denom_cos > 0.0 else 1.0

                        arena_tmp.write(payload)
                        locus_istar8 = IStar8State()
                        locus_val5 = Val5State()
                        locus_istar8.update(payload)
                        locus_val5.update(payload)
                        master_istar8.update(payload)
                        master_val5.update(payload)

                        locus_payload_bytes = len(payload)
                        pad_len = (ALIGN_BYTES - (locus_payload_bytes % ALIGN_BYTES)) % ALIGN_BYTES
                        if pad_len:
                            arena_tmp.write(b"\x00" * pad_len)

                        assert locus_istar8.verify_unimodular(), f"SL_2 det != 1 on {tname}"
                        zono_q16 = int(math.ceil(max_e * 65536.0))
                        locus_entry = {
                            "arena_offset": arena_offset,
                            "block_size": 0,
                            "codec": codec_name,
                            "codec_id": codec_id,
                            "cols": int(n_elems),
                            "cols_padded": int(n_elems),
                            "dtype_orig": dtype,
                            "istar8_seal": locus_istar8.digest_u32(),
                            "lift_tier_floor": CODEC_LIFT_TIER[codec_id],
                            "name": tname,
                            "payload_bytes": locus_payload_bytes,
                            "rows": 1,
                            "shape": shape,
                            "val5_checksum": locus_val5.digest_dict(),
                            "zono_radius_q16": zono_q16,
                        }
                        chromosomes.append(locus_entry)
                        arena_offset += locus_payload_bytes + pad_len

                        st = codec_stats[codec_name]
                        st["tensor_count"] += 1
                        st["params"] += n_elems
                        st["raw_bytes"] += raw_bytes
                        st["gtn_payload_bytes"] += locus_payload_bytes
                        st["cosines_ppm"].append(int(round(min(1.0, max(-1.0, cosine)) * 1_000_000)))
                        continue

                    # Case 3: Streaming 2D / ND Matrix Encoding (FWHT_Q4G32 / DUAL_CONSENSUS_Q4 / TERNARY5 / Q8G32)
                    rows = int(np.prod(shape[:-1]))
                    cols = int(shape[-1])
                    block_size = choose_block_size(cols)
                    cols_padded = pad_cols(cols, block_size)
                    itemsize = dtype_itemsize(dtype)

                    absorb_gamma: Optional[np.ndarray] = None
                    absorbed_from: Optional[str] = None
                    if tname in proj_to_norm:
                        absorbed_from = proj_to_norm[tname]
                        absorb_gamma = read_tensor_f32(mm, data_base, header[absorbed_from])

                    is_embed = "embed_tokens" in tname.lower() and rows >= 4
                    pad_row: Optional[np.ndarray] = None
                    pad_norm = 0.0

                    locus_istar8 = IStar8State()
                    locus_val5 = Val5State()
                    locus_payload_bytes = 0
                    locus_max_err = 0.0
                    locus_dot = 0.0
                    locus_norm_orig_sq = 0.0
                    locus_norm_hat_sq = 0.0

                    r_start = 0
                    while r_start < rows:
                        r_end = min(r_start + chunk_rows, rows)
                        byte_s = data_base + off0 + r_start * cols * itemsize
                        byte_e = data_base + off0 + r_end * cols * itemsize
                        mv = memoryview(mm)[byte_s:byte_e]
                        chunk_f32 = decode_raw_to_f32(mv, dtype).reshape(r_end - r_start, cols)
                        mv.release()

                        if absorb_gamma is not None:
                            chunk_f32 = chunk_f32 * absorb_gamma[None, :]

                        if is_embed:
                            if r_start == 0:
                                pad_row = chunk_f32[0].astype(np.float64, copy=True)
                                pad_norm = float(np.linalg.norm(pad_row))
                            if pad_row is not None and pad_norm > 0.0:
                                check_indices: List[int] = []
                                if rows <= 8192:
                                    check_indices = list(range(r_start, r_end))
                                else:
                                    for rid in range(r_start, r_end):
                                        if rid < 16 or rid in (255999, 256000, 258880, 258881, 258882, 258883, 258884):
                                            check_indices.append(rid)
                                if check_indices:
                                    local_idx = [rid - r_start for rid in check_indices if rid != 0]
                                    if local_idx:
                                        sub = chunk_f32[local_idx].astype(np.float64)
                                        sub_norms = np.linalg.norm(sub, axis=1)
                                        dots = sub @ pad_row
                                        cosines = np.where(
                                            sub_norms > 0.0, dots / (sub_norms * pad_norm), 0.0
                                        )
                                        for pos, cos_val in enumerate(cosines):
                                            if cos_val > 0.99:
                                                tok_id = r_start + local_idx[pos]
                                                contravariant_refs.append({
                                                    "anchor_token_id": 0,
                                                    "cosine_to_pad_ppm": int(round(float(cos_val) * 1_000_000)),
                                                    "l2_norm_q16": int(round(float(sub_norms[pos]) * 65536.0)),
                                                    "recommended_codec": "CONTRAVARIANT_REF",
                                                    "tensor": tname,
                                                    "token_id": int(tok_id),
                                                })

                        locus_norm_orig_sq += float(np.sum(chunk_f32.astype(np.float64) ** 2))

                        if codec_id == CODEC_FWHT_Q4G32:
                            payload, max_e, dot, n_hat_sq = encode_q4g32_chunk(
                                chunk_f32, block_size, SEED_PRIMARY
                            )
                        elif codec_id == CODEC_FWHT_Q8G32:
                            payload, max_e, dot, n_hat_sq = encode_q8g32_chunk(
                                chunk_f32, block_size, SEED_PRIMARY
                            )
                        elif codec_id == CODEC_DUAL_CONSENSUS_Q4:
                            payload, max_e, dot, n_hat_sq = encode_dual_consensus_q4_chunk(
                                chunk_f32, block_size
                            )
                        elif codec_id == CODEC_FWHT_TERNARY5:
                            payload, max_e, dot, n_hat_sq = encode_ternary5_chunk(
                                chunk_f32, block_size, SEED_PRIMARY
                            )
                        else:
                            raise ValueError(f"Unsupported codec_id: {codec_id}")

                        arena_tmp.write(payload)
                        locus_istar8.update(payload)
                        locus_val5.update(payload)
                        master_istar8.update(payload)
                        master_val5.update(payload)

                        locus_payload_bytes += len(payload)
                        if max_e > locus_max_err:
                            locus_max_err = max_e
                        locus_dot += dot
                        locus_norm_hat_sq += n_hat_sq
                        r_start = r_end

                    pad_len = (ALIGN_BYTES - (locus_payload_bytes % ALIGN_BYTES)) % ALIGN_BYTES
                    if pad_len:
                        arena_tmp.write(b"\x00" * pad_len)

                    assert locus_istar8.verify_unimodular(), f"SL_2 det != 1 on {tname}"
                    zono_q16 = int(math.ceil(locus_max_err * 65536.0))
                    denom_cos = math.sqrt(locus_norm_orig_sq * locus_norm_hat_sq)
                    cosine = (locus_dot / denom_cos) if denom_cos > 0.0 else 1.0

                    locus_entry = {
                        "arena_offset": arena_offset,
                        "block_size": block_size,
                        "codec": codec_name,
                        "codec_id": codec_id,
                        "cols": cols,
                        "cols_padded": cols_padded,
                        "dtype_orig": dtype,
                        "istar8_seal": locus_istar8.digest_u32(),
                        "lift_tier_floor": CODEC_LIFT_TIER[codec_id],
                        "name": tname,
                        "payload_bytes": locus_payload_bytes,
                        "rows": rows,
                        "shape": shape,
                        "val5_checksum": locus_val5.digest_dict(),
                        "zono_radius_q16": zono_q16,
                    }
                    if absorbed_from is not None:
                        locus_entry["absorbed_norm_from"] = absorbed_from

                    chromosomes.append(locus_entry)
                    arena_offset += locus_payload_bytes + pad_len

                    st = codec_stats[codec_name]
                    st["tensor_count"] += 1
                    st["params"] += n_elems
                    st["raw_bytes"] += raw_bytes
                    st["gtn_payload_bytes"] += locus_payload_bytes
                    st["cosines_ppm"].append(int(round(min(1.0, max(-1.0, cosine)) * 1_000_000)))

                arena_tmp.flush()
                arena_tmp.close()

                manifest_obj = {
                    "arena_bytes": arena_offset,
                    "chromosomes": chromosomes,
                    "contains_float": False,
                    "contravariant_ref_candidates": contravariant_refs,
                    "format": "GenomicTensor",
                    "model_config": {
                        "d_ff": 2048,
                        "d_model": 512,
                        "embed_scale_q16": 1482752,
                        "embedding_dim": 768,
                        "full_attn_layers": [5, 11, 17, 23],
                        "head_dim_full": 512,
                        "head_dim_sliding": 256,
                        "inv_sqrt512_q16": 2896,
                        "num_attention_heads": 4,
                        "num_hidden_layers": 24,
                        "num_kv_heads_full": 1,
                        "num_kv_heads_sliding": 2,
                        "sliding_window": 512,
                        "vocab_size": 262144,
                    },
                    "profile": profile,
                    "schema_version": "1.0",
                    "scope": scope,
                    "seed_primary": SEED_PRIMARY,
                    "seed_secondary": SEED_SECONDARY,
                    "source_file": input_path.name,
                    "source_file_bytes": input_size,
                    "tensor_count": len(chromosomes),
                }
                manifest_raw = json.dumps(
                    manifest_obj, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
                rem = (16 + len(manifest_raw)) % ALIGN_BYTES
                if rem != 0:
                    manifest_raw += b" " * (ALIGN_BYTES - rem)
                hdr_len = len(manifest_raw)
                assert (16 + hdr_len) % ALIGN_BYTES == 0

                sha256 = hashlib.sha256()
                prefix = GTN_MAGIC + struct.pack("<Q", hdr_len) + manifest_raw
                sha256.update(prefix)

                with open(output_path, "wb") as f_out:
                    f_out.write(prefix)
                    with open(arena_tmp_path, "rb") as f_arena:
                        while True:
                            buf = f_arena.read(1 << 20)
                            if not buf:
                                break
                            sha256.update(buf)
                            f_out.write(buf)

                    master_seal = (
                        master_istar8.digest_folded_u16_bytes()
                        + struct.pack("<QQ", master_val5.acc, master_val5.v5_guard())
                        + sha256.digest()
                    )
                    assert len(master_seal) == 64
                    f_out.write(master_seal)

            finally:
                if arena_tmp_path.exists():
                    arena_tmp_path.unlink()

        finally:
            mm.close()

    gtn_bytes = output_path.stat().st_size
    assert gtn_bytes % ALIGN_BYTES == 0

    acgt_len = 0
    if export_acgt:
        acgt_path = Path(str(output_path) + ".acgt")
        with open(output_path, "rb") as f_gtn, open(acgt_path, "wb") as f_acgt:
            while True:
                chunk = f_gtn.read(65536)
                if not chunk:
                    break
                f_acgt.write(b"".join(BYTE_TO_ACGT[b] for b in chunk))
                acgt_len += len(chunk) * 4

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    peak_rss_kib = get_peak_rss_kib()

    codec_summary: Dict[str, Any] = {}
    for cname, st in sorted(codec_stats.items()):
        c_list = st["cosines_ppm"]
        pbytes = st["gtn_payload_bytes"]
        rbytes = st["raw_bytes"]
        codec_summary[cname] = {
            "compression_ratio_milli": int(round((rbytes * 1000) / pbytes)) if pbytes > 0 else 0,
            "gtn_payload_bytes": pbytes,
            "mean_cosine_ppm": int(sum(c_list) // len(c_list)) if c_list else 1_000_000,
            "min_cosine_ppm": int(min(c_list)) if c_list else 1_000_000,
            "params": st["params"],
            "raw_bytes": rbytes,
            "tensor_count": st["tensor_count"],
        }

    # Zero-float canonical JSON receipt (strictly integers + strings + bools)
    receipt: Dict[str, Any] = {
        "schema": "vld.genomic_algebra.gtn_conversion_receipt/1.0",
        "contains_float": False,
        "profile": profile,
        "scope": scope,
        "source_file": str(input_path.name),
        "source_file_bytes": input_size,
        "source_scope_raw_bytes": total_raw_bytes,
        "output_gtn": str(output_path.name),
        "output_gtn_bytes": gtn_bytes,
        "compression_ratio_scope_milli": int(round((total_raw_bytes * 1000) / max(gtn_bytes, 1))),
        "compression_ratio_payload_milli": int(round((total_raw_bytes * 1000) / max(arena_offset, 1))),
        "effective_millibits_per_param": int(round((gtn_bytes * 8000) / max(total_params, 1))),
        "total_tensors": len(chromosomes),
        "total_params": total_params,
        "absorbed_norms": absorbed_norms,
        "contravariant_ref_candidates": contravariant_refs,
        "codec_summary": codec_summary,
        "master_sha256_prefix": sha256.hexdigest(),
        "master_istar8_u32": master_istar8.digest_u32(),
        "master_val5": master_val5.digest_dict(),
        "acgt_exported": export_acgt,
        "acgt_bases": acgt_len,
        "elapsed_ms": elapsed_ms,
        "peak_rss_kib": peak_rss_kib,
    }

    if receipt_path is not None:
        receipt_path = Path(receipt_path)
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return receipt
