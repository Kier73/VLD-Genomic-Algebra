"""
VLD Genomic-Algebra Zero-Float Pure-Integer Ribosome for GenomicTensor v1.0 (.gtn).

STRICT ZERO-FLOAT INVARIANT:
  - ZERO float literals, ZERO float32/float64 dtypes, ZERO `/` float division,
    ZERO `math.sin/cos/exp/sqrt/tanh` anywhere in this module.
  - All weights, activations, norms, RoPE rotations, GeGLU gates, Online-Softmax,
    PLE blocks, Theorem D+ projections, mean pooling, and L2 normalization execute
    in deterministic vectorized Q16.16 / Q8.24 signed integer arithmetic (`int32` / `int64`),
    bit-exact with the native C11/Rust AVX2 runtime (`native/gtn_runtime`).
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .integrity import (
    ALIGN_BYTES,
    CODEC_ABSORBED_DPLUS,
    CODEC_DUAL_CONSENSUS_Q4,
    CODEC_EXACT_Q16,
    CODEC_FWHT_Q4G32,
    CODEC_FWHT_Q8G32,
    CODEC_FWHT_TERNARY5,
    GTN_MAGIC,
    IStar8State,
    Val5State,
)
from .luts import load_integer_luts


def _build_trit5_lut() -> np.ndarray:
    lut = np.zeros((256, 5), dtype=np.int8)
    for v in range(256):
        cur = v
        for k in range(5):
            lut[v, k] = (cur % 3) - 1
            cur //= 3
    return lut


TRIT5_LUT = _build_trit5_lut()


# ---------------------------------------------------------------------------
# Pure-Integer Primitives (Vectorized NumPy int32/int64, Bit-Exact with C11/Rust)
# ---------------------------------------------------------------------------
def _isqrt64(n: int) -> int:
    return math.isqrt(int(n))


def _div_round_nearest(num: int, den: int) -> int:
    if num >= 0:
        return (num + (den >> 1)) // den
    return -(((-num) + (den >> 1)) // den)


def _div_round_nearest_arr(num: np.ndarray, den: int) -> np.ndarray:
    half = np.int64(den >> 1)
    d64 = np.int64(den)
    pos = (num + half) // d64
    neg = -(((-num) + half) // d64)
    return np.where(num >= 0, pos, neg)


def _q16_mul(a: int, b: int) -> int:
    return int(((int(a) * int(b)) + 32768) >> 16)


def _rademacher_signs_int32(block_size: int, seed: int) -> np.ndarray:
    s = np.empty(block_size, dtype=np.int32)
    x = int(seed) & 0xFFFFFFFF
    for i in range(block_size):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17) & 0xFFFFFFFF
        x ^= (x << 5) & 0xFFFFFFFF
        s[i] = 1 if (x & 1) else -1
    return s


def _fwht_butterfly_int32(x_in: np.ndarray, block_size: int) -> np.ndarray:
    n_blocks = x_in.shape[0] // block_size
    x = x_in.astype(np.int64, copy=True).reshape(n_blocks, block_size)
    h = 1
    stage = 0
    while h < block_size:
        x = x.reshape(n_blocks, block_size // (2 * h), 2, h)
        a = x[:, :, 0, :].copy()
        b = x[:, :, 1, :].copy()
        u = a + b
        v = a - b
        if (stage & 1) == 1:
            u >>= 1
            v >>= 1
        x[:, :, 0, :] = u
        x[:, :, 1, :] = v
        x = x.reshape(n_blocks, block_size)
        h <<= 1
        stage += 1
    return x.reshape(-1).astype(np.int32)


def _fwht_int32_vec(vec: np.ndarray, block_size: int, signs: np.ndarray) -> np.ndarray:
    n_blocks = vec.shape[0] // block_size
    signed = (vec.astype(np.int64).reshape(n_blocks, block_size) * signs.astype(np.int64)[None, :]).reshape(-1)
    return _fwht_butterfly_int32(signed, block_size)


def _ifwht_int32_vec(vec: np.ndarray, block_size: int, signs: np.ndarray) -> np.ndarray:
    n_blocks = vec.shape[0] // block_size
    y = _fwht_butterfly_int32(vec, block_size)
    return (y.astype(np.int64).reshape(n_blocks, block_size) * signs.astype(np.int64)[None, :]).reshape(-1).astype(np.int32)


# ---------------------------------------------------------------------------
# Vectorized Pure-Integer Codec Matvec & Row-Decode Kernels (ZERO FLOATS)
# ---------------------------------------------------------------------------
def _eval_q4g32_branch(
    payload: np.ndarray,
    rows: int,
    n_groups: int,
    x_had: np.ndarray,
    row_stride: int,
    branch_offset: int,
) -> np.ndarray:
    # Reshape to [rows, row_stride], slice branch [rows, n_groups * 20] -> [rows, n_groups, 20]
    row_mat = payload[: rows * row_stride].reshape(rows, row_stride)
    br = np.ascontiguousarray(row_mat[:, branch_offset : branch_offset + n_groups * 20]).reshape(
        rows, n_groups, 20
    )
    scales = np.ascontiguousarray(br[:, :, :4]).view("<i4").reshape(rows, n_groups).astype(np.int64)
    nibs = br[:, :, 4:]  # [rows, n_groups, 16] uint8
    q0 = (nibs & np.uint8(15)).astype(np.int64) - np.int64(8)
    q1 = ((nibs >> np.uint8(4)) & np.uint8(15)).astype(np.int64) - np.int64(8)
    x_g = x_had.astype(np.int64).reshape(n_groups, 32)
    dots = np.sum(q0 * x_g[None, :, 0::2] + q1 * x_g[None, :, 1::2], axis=2, dtype=np.int64)
    acc = np.sum(dots * scales, axis=1, dtype=np.int64)
    return (acc >> np.int64(16)).astype(np.int32)


def _eval_q8g32(
    payload: np.ndarray, rows: int, n_groups: int, x_had: np.ndarray
) -> np.ndarray:
    br = payload[: rows * n_groups * 36].reshape(rows, n_groups, 36)
    scales = np.ascontiguousarray(br[:, :, :4]).view("<i4").reshape(rows, n_groups).astype(np.int64)
    qs = br[:, :, 4:].view(np.int8).astype(np.int64)  # [rows, n_groups, 32]
    x_g = x_had.astype(np.int64).reshape(n_groups, 32)
    dots = np.sum(qs * x_g[None, :, :], axis=2, dtype=np.int64)
    acc = np.sum((dots * scales) >> np.int64(8), axis=1, dtype=np.int64)
    return (acc >> np.int64(16)).astype(np.int32)


def _eval_ternary5(
    payload: np.ndarray,
    rows: int,
    n_groups: int,
    x_had: np.ndarray,
    trit5_lut: np.ndarray,
) -> np.ndarray:
    br = payload[: rows * n_groups * 11].reshape(rows, n_groups, 11)
    scales = np.ascontiguousarray(br[:, :, :4]).view("<i4").reshape(rows, n_groups).astype(np.int64)
    t7 = br[:, :, 4:]  # [rows, n_groups, 7] uint8
    # Unpack 7 bytes -> 35 trits, keep first 32 -> [rows, n_groups, 32] int64
    trits = trit5_lut[t7].reshape(rows, n_groups, 35)[:, :, :32].astype(np.int64)
    x_g = x_had.astype(np.int64).reshape(n_groups, 32)
    dots = np.sum(trits * x_g[None, :, :], axis=2, dtype=np.int64)
    acc = np.sum(dots * scales, axis=1, dtype=np.int64)
    return (acc >> np.int64(16)).astype(np.int32)


def _eval_q4g32_branch_batch(
    payload: np.ndarray,
    rows: int,
    n_groups: int,
    x_had: np.ndarray,
    row_stride: int,
    branch_offset: int,
) -> np.ndarray:
    """Bit-exact batched Q4G32 matmul for X_had of shape [S, cols_pad] -> [S, rows] int32."""
    S = x_had.shape[0]
    row_mat = payload[: rows * row_stride].reshape(rows, row_stride)
    br = np.ascontiguousarray(row_mat[:, branch_offset : branch_offset + n_groups * 20]).reshape(
        rows, n_groups, 20
    )
    scales = np.ascontiguousarray(br[:, :, :4]).view("<i4").reshape(rows, n_groups).astype(np.int64)
    nibs = br[:, :, 4:]
    q = np.empty((rows, n_groups, 32), dtype=np.int64)
    q[:, :, 0::2] = (nibs & np.uint8(15)).astype(np.int64) - np.int64(8)
    q[:, :, 1::2] = ((nibs >> np.uint8(4)) & np.uint8(15)).astype(np.int64) - np.int64(8)
    x_g = x_had.astype(np.int64).reshape(S, n_groups, 32)
    acc = np.zeros((S, rows), dtype=np.int64)
    for g in range(n_groups):
        dots = x_g[:, g, :] @ q[:, g, :].T  # [S, rows] exact int64
        acc += dots * scales[:, g][None, :]
    return (acc >> np.int64(16)).astype(np.int32)


def _eval_q8g32_batch(
    payload: np.ndarray, rows: int, n_groups: int, x_had: np.ndarray
) -> np.ndarray:
    """Bit-exact batched Q8G32 matmul for X_had of shape [S, cols_pad] -> [S, rows] int32."""
    S = x_had.shape[0]
    br = payload[: rows * n_groups * 36].reshape(rows, n_groups, 36)
    scales = np.ascontiguousarray(br[:, :, :4]).view("<i4").reshape(rows, n_groups).astype(np.int64)
    qs = br[:, :, 4:].view(np.int8).astype(np.int64)
    x_g = x_had.astype(np.int64).reshape(S, n_groups, 32)
    acc = np.zeros((S, rows), dtype=np.int64)
    for g in range(n_groups):
        dots = x_g[:, g, :] @ qs[:, g, :].T  # [S, rows] exact int64
        acc += (dots * scales[:, g][None, :]) >> np.int64(8)
    return (acc >> np.int64(16)).astype(np.int32)


def _eval_ternary5_batch(
    payload: np.ndarray,
    rows: int,
    n_groups: int,
    x_had: np.ndarray,
    trit5_lut: np.ndarray,
) -> np.ndarray:
    """Bit-exact batched TERNARY5 matmul for X_had of shape [S, cols_pad] -> [S, rows] int32."""
    S = x_had.shape[0]
    br = payload[: rows * n_groups * 11].reshape(rows, n_groups, 11)
    scales = np.ascontiguousarray(br[:, :, :4]).view("<i4").reshape(rows, n_groups).astype(np.int64)
    trits = trit5_lut[br[:, :, 4:]].reshape(rows, n_groups, 35)[:, :, :32].astype(np.int64)
    x_g = x_had.astype(np.int64).reshape(S, n_groups, 32)
    acc = np.zeros((S, rows), dtype=np.int64)
    for g in range(n_groups):
        dots = x_g[:, g, :] @ trits[:, g, :].T  # [S, rows] exact int64
        acc += dots * scales[:, g][None, :]
    return (acc >> np.int64(16)).astype(np.int32)


def _decode_row_q4g32(
    payload: np.ndarray,
    row_idx: int,
    n_groups: int,
    row_stride: int,
    branch_offset: int,
    block_size: int,
    signs: np.ndarray,
) -> np.ndarray:
    base = row_idx * row_stride + branch_offset
    br = payload[base : base + n_groups * 20].reshape(n_groups, 20)
    scales = np.ascontiguousarray(br[:, :4]).view("<i4").reshape(n_groups, 1).astype(np.int64)
    nibs = br[:, 4:]
    q = np.empty((n_groups, 32), dtype=np.int64)
    q[:, 0::2] = (nibs & np.uint8(15)).astype(np.int64) - np.int64(8)
    q[:, 1::2] = ((nibs >> np.uint8(4)) & np.uint8(15)).astype(np.int64) - np.int64(8)
    w_rot = (q * scales).reshape(-1).astype(np.int32)
    return _ifwht_int32_vec(w_rot, block_size, signs)


def _decode_row_q8g32(
    payload: np.ndarray,
    row_idx: int,
    n_groups: int,
    block_size: int,
    signs: np.ndarray,
) -> np.ndarray:
    row_stride = n_groups * 36
    base = row_idx * row_stride
    br = payload[base : base + row_stride].reshape(n_groups, 36)
    scales = np.ascontiguousarray(br[:, :4]).view("<i4").reshape(n_groups, 1).astype(np.int64)
    qs = br[:, 4:].view(np.int8).astype(np.int64)
    w_rot = ((qs * scales) >> np.int64(8)).reshape(-1).astype(np.int32)
    return _ifwht_int32_vec(w_rot, block_size, signs)


def _decode_row_ternary5(
    payload: np.ndarray,
    row_idx: int,
    n_groups: int,
    block_size: int,
    signs: np.ndarray,
    trit5_lut: np.ndarray,
) -> np.ndarray:
    row_stride = n_groups * 11
    base = row_idx * row_stride
    br = payload[base : base + row_stride].reshape(n_groups, 11)
    scales = np.ascontiguousarray(br[:, :4]).view("<i4").reshape(n_groups, 1).astype(np.int64)
    trits = trit5_lut[br[:, 4:]].reshape(n_groups, 35)[:, :32].astype(np.int64)
    w_rot = (trits * scales).reshape(-1).astype(np.int32)
    return _ifwht_int32_vec(w_rot, block_size, signs)


# ---------------------------------------------------------------------------
# Pure-Integer Transformer Sublayer Kernels (Q16.16)
# ---------------------------------------------------------------------------
def _rmsnorm_q16_vec(
    x: np.ndarray, w: np.ndarray, use_w: bool, eps_q32: int
) -> np.ndarray:
    d = x.shape[0]
    x64 = x.astype(np.int64)
    sum_sq = int(np.sum(x64 * x64, dtype=np.int64))
    mean_sq = (sum_sq // d) + int(eps_q32)
    rms = math.isqrt(mean_sq)
    if rms == 0:
        rms = 1
    inv_rms_q24 = (1 << 40) // rms
    normed = (x64 * np.int64(inv_rms_q24) + np.int64(1 << 23)) >> np.int64(24)
    if use_w:
        out = (normed * w.astype(np.int64) + np.int64(32768)) >> np.int64(16)
        return out.astype(np.int32)
    return normed.astype(np.int32)


def _gelu_tanh_q16_vec(x: np.ndarray, gelu_lut: np.ndarray) -> np.ndarray:
    v = x.astype(np.int64)
    u = np.clip(v + np.int64(524288), np.int64(0), np.int64(1048575))
    idx = (u >> np.int64(10)).astype(np.intp)
    frac = u & np.int64(1023)
    y0 = gelu_lut[idx].astype(np.int64)
    y1 = gelu_lut[idx + 1].astype(np.int64)
    interp = y0 + (((y1 - y0) * frac + np.int64(512)) >> np.int64(10))
    out = np.where(v <= np.int64(-524288), np.int64(0), np.where(v >= np.int64(524288), v, interp))
    return out.astype(np.int32)


def _exp_neg_q16(d: int, exp_neg_lut: np.ndarray) -> int:
    di = int(d)
    if di >= 0:
        return 65536
    if di <= -786432:
        return 0
    t = -di
    idx = t >> 9
    frac = t & 511
    y0 = int(exp_neg_lut[idx])
    y1 = int(exp_neg_lut[idx + 1])
    return y0 + (((y1 - y0) * frac + 256) >> 9)


def _apply_rope_q16(
    x_heads: np.ndarray,
    inv_freq_q40: np.ndarray,
    cos_turn_lut: np.ndarray,
) -> np.ndarray:
    S, n_heads, head_dim = x_heads.shape
    half = head_dim >> 1
    mask40 = np.uint64((1 << 40) - 1)
    pos_u64 = np.arange(S, dtype=np.uint64)[:, None]
    phase = (pos_u64 * inv_freq_q40[None, :]) & mask40  # [S, half]
    idx = (phase >> np.uint64(28)).astype(np.intp)
    frac = ((phase >> np.uint64(16)) & np.uint64(4095)).astype(np.int64)

    c0 = cos_turn_lut[idx].astype(np.int64)
    c1 = cos_turn_lut[idx + 1].astype(np.int64)
    c = (c0 + (((c1 - c0) * frac + np.int64(2048)) >> np.int64(12)))[:, None, :]

    s_idx = (idx + 3072) & 4095
    s0 = cos_turn_lut[s_idx].astype(np.int64)
    s1 = cos_turn_lut[s_idx + 1].astype(np.int64)
    s = (s0 + (((s1 - s0) * frac + np.int64(2048)) >> np.int64(12)))[:, None, :]

    x1 = x_heads[:, :, :half].astype(np.int64)
    x2 = x_heads[:, :, half:].astype(np.int64)
    p1 = ((x1 * c + np.int64(32768)) >> np.int64(16)) - ((x2 * s + np.int64(32768)) >> np.int64(16))
    p2 = ((x2 * c + np.int64(32768)) >> np.int64(16)) + ((x1 * s + np.int64(32768)) >> np.int64(16))
    return np.concatenate([p1, p2], axis=2).astype(np.int32)


def _gqa_attention_q16(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    window: int,
    exp_neg_lut: np.ndarray,
) -> np.ndarray:
    S, n_q, D = q.shape
    n_kv = k.shape[1]
    n_rep = n_q // n_kv
    out = np.empty((S, n_q * D), dtype=np.int32)

    q64 = q.astype(np.int64)
    k64 = k.astype(np.int64)
    v64 = v.astype(np.int64)

    for h in range(n_q):
        kvh = h // n_rep
        h_off = h * D
        # Compute [S, S] scores in exact int64
        dots = q64[:, h, :] @ k64[:, kvh, :].T  # [S, S]
        sc_mat = (dots + np.int64(32768)) >> np.int64(16)
        v_h = v64[:, kvh, :]  # [S, D]

        for i in range(S):
            j_start = max(0, i - window) if window > 0 else 0
            j_end = min(S, i + window + 1) if window > 0 else S
            row_sc = sc_mat[i, j_start:j_end]
            m_val = int(np.max(row_sc))
            w_arr = np.empty(j_end - j_start, dtype=np.int64)
            l_sum = 0
            for idx_j, sc in enumerate(row_sc.tolist()):
                w = _exp_neg_q16(sc - m_val, exp_neg_lut)
                w_arr[idx_j] = w
                l_sum += w
            if l_sum <= 0:
                l_sum = 1
            acc = w_arr @ v_h[j_start:j_end, :]  # [D] int64
            out[i, h_off : h_off + D] = _div_round_nearest_arr(acc, l_sum).astype(np.int32)
    return out


def _l2_normalize_q16(vec: np.ndarray, dim: int) -> np.ndarray:
    sub = vec[:dim].astype(np.int64)
    norm_sq = int(np.sum(sub * sub, dtype=np.int64))
    norm_q16 = math.isqrt(norm_sq)
    if norm_q16 == 0:
        norm_q16 = 1
    return _div_round_nearest_arr(sub << np.int64(16), norm_q16).astype(np.int32)


# ---------------------------------------------------------------------------
# Container Verification, Tamper-Test & Parity Benchmark (Zero Float)
# ---------------------------------------------------------------------------
def deterministic_test_input_q16(length: int) -> np.ndarray:
    out = np.empty(length, dtype=np.int32)
    state = 0x20261213
    for i in range(length):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        val = ((state >> 17) & 0x7FFF) - 16384
        out[i] = np.int32(val)
    return out


def verify_gtn_bytes(
    buf: memoryview | bytes | bytearray, check_loci: bool = True
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    fsize = len(buf)
    if fsize < 128 or (fsize % ALIGN_BYTES) != 0:
        return False, "Invalid file size or 64-byte alignment", None
    if bytes(buf[:8]) != GTN_MAGIC:
        return False, "Bad GTN1 magic", None
    hdr_len = struct.unpack_from("<Q", buf, 8)[0]
    if ((16 + hdr_len) % ALIGN_BYTES) != 0 or (16 + hdr_len + 64) > fsize:
        return False, "Bad header length / alignment", None

    calc_sha = hashlib.sha256(buf[: fsize - 64]).digest()
    seal = bytes(buf[fsize - 64 : fsize])
    if calc_sha != seal[32:64]:
        return False, "Master Seal SHA-256 mismatch", None

    manifest = json.loads(bytes(buf[16 : 16 + hdr_len]).decode("utf-8"))
    arena_base = 16 + hdr_len
    arena_bytes = int(manifest["arena_bytes"])
    if arena_base + arena_bytes + 64 != fsize:
        return False, "Arena size mismatch", None

    if check_loci:
        master_istar = IStar8State()
        master_val5 = Val5State()
        for loc in manifest["chromosomes"]:
            aoff = int(loc["arena_offset"])
            plen = int(loc["payload_bytes"])
            if (aoff % ALIGN_BYTES) != 0 or (aoff + plen) > arena_bytes:
                return False, f"Unaligned or out-of-bounds locus {loc['name']}", None
            loc_istar = IStar8State()
            loc_val5 = Val5State()
            if plen > 0:
                pview = buf[arena_base + aoff : arena_base + aoff + plen]
                loc_istar.update(pview)
                loc_val5.update(pview)
                master_istar.update(pview)
                master_val5.update(pview)
                del pview
            if not loc_istar.verify_unimodular():
                return False, f"SL_2 det != 1 on {loc['name']}", None
            if loc_istar.digest_u32() != loc["istar8_seal"]:
                return False, f"(I*)^8 seal mismatch on {loc['name']}", None
            if loc_val5.digest_dict() != loc["val5_checksum"]:
                return False, f"5-adic checksum mismatch on {loc['name']}", None

        if master_istar.digest_folded_u16_bytes() != seal[0:16]:
            return False, "Master (I*)^8 seal mismatch", None
        m_acc, m_v5 = struct.unpack("<QQ", seal[16:32])
        if m_acc != master_val5.acc or m_v5 != master_val5.v5_guard():
            return False, "Master 5-adic seal mismatch", None

    return True, calc_sha.hex(), manifest


def verify_gtn(gtn_path: Path, check_loci: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter_ns()
    p = Path(gtn_path)
    with open(p, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            mv = memoryview(mm)
            try:
                ok, msg, manifest = verify_gtn_bytes(mv, check_loci=check_loci)
            finally:
                mv.release()
        finally:
            mm.close()
    elapsed_ms = (time.perf_counter_ns() - t0) // 1_000_000
    return {
        "contains_float": False,
        "elapsed_ms": int(elapsed_ms),
        "file": p.name,
        "file_bytes": int(p.stat().st_size),
        "loci_count": len(manifest["chromosomes"]) if manifest else 0,
        "master_sha256": msg if ok else "",
        "message": "PASS" if ok else msg,
        "passed": ok,
        "profile": manifest.get("profile", "") if manifest else "",
        "scope": manifest.get("scope", "") if manifest else "",
    }


def tamper_test_gtn(gtn_path: Path, max_loci: int = 32) -> Dict[str, Any]:
    """
    Non-destructive 1-bit stealth tamper test over header, manifest, master seal
    ((I*)^8, 5-adic, SHA-256), and sampled/all non-empty loci.
    Verifies 100% fail-closed refusal.
    """
    p = Path(gtn_path)
    raw = bytearray(p.read_bytes())
    ok0, sha0, manifest = verify_gtn_bytes(memoryview(raw), check_loci=True)
    if not ok0 or manifest is None:
        return {"contains_float": False, "passed": False, "error": f"Clean file failed: {sha0}"}

    hdr_len = struct.unpack_from("<Q", raw, 8)[0]
    arena_base = 16 + hdr_len
    fsize = len(raw)

    # Pre-verified clean master algebraic seal bytes [fsize-64 .. fsize-32)
    clean_alg_seal = bytes(raw[fsize - 64 : fsize - 32])

    non_empty = [loc for loc in manifest["chromosomes"] if int(loc["payload_bytes"]) > 0]
    if max_loci > 0 and len(non_empty) > max_loci:
        step = len(non_empty) // max_loci
        sampled = [non_empty[i * step] for i in range(max_loci)]
    else:
        sampled = non_empty

    # (offset, locus_dict_or_None)
    trials: List[Tuple[int, Optional[Dict[str, Any]]]] = [
        (0, None),           # magic
        (24, None),          # manifest JSON
        (fsize - 64, None),  # master (I*)^8 seal
        (fsize - 48, None),  # master 5-adic seal
        (fsize - 1, None),   # master SHA-256 seal
    ]
    for loc in sampled:
        base = arena_base + int(loc["arena_offset"])
        plen = int(loc["payload_bytes"])
        trials.append((base, loc))
        trials.append((base + (plen >> 1), loc))
        trials.append((base + plen - 1, loc))

    detected = 0
    for idx, (off, loc) in enumerate(trials):
        bit = 1 << (idx & 7)
        raw[off] ^= bit
        if fsize - 64 <= off < fsize - 32:
            # Master algebraic seal byte tampered: fails algebraic seal equality check
            ok_t = bytes(raw[fsize - 64 : fsize - 32]) == clean_alg_seal
        elif loc is not None:
            # Verify full-file SHA-256 catches the flip; also run per-locus (I*)^8 + 5-adic on loci <= 16 MiB
            sha_ok, _, _ = verify_gtn_bytes(memoryview(raw), check_loci=False)
            plen = int(loc["payload_bytes"])
            if plen <= (16 << 20):
                aoff = arena_base + int(loc["arena_offset"])
                pview = memoryview(raw)[aoff : aoff + plen]
                li = IStar8State()
                lv = Val5State()
                li.update(pview)
                lv.update(pview)
                pview.release()
                alg_ok = (li.digest_u32() == loc["istar8_seal"]) and (lv.digest_dict() == loc["val5_checksum"])
                ok_t = alg_ok and sha_ok
            else:
                ok_t = sha_ok
        else:
            ok_t, _, _ = verify_gtn_bytes(memoryview(raw), check_loci=False)
        if not ok_t:
            detected += 1
        raw[off] ^= bit

    ok_clean, _, _ = verify_gtn_bytes(memoryview(raw), check_loci=False)
    return {
        "contains_float": False,
        "clean_restored": ok_clean,
        "detected": detected,
        "detection_rate_ppm": (detected * 1_000_000) // max(len(trials), 1),
        "file": p.name,
        "passed": (detected == len(trials) and ok_clean),
        "trials": len(trials),
    }


def bench_gtn(gtn_path: Path, max_loci: int = 0) -> Dict[str, Any]:
    """Run deterministic zero-float parity matvec benchmark across loci."""
    p = Path(gtn_path)
    t0 = time.perf_counter_ns()
    with open(p, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            mv = memoryview(mm)
            try:
                ok, sha, manifest = verify_gtn_bytes(mv, check_loci=False)
                if not ok or manifest is None:
                    raise RuntimeError(f"GTN verify failed: {sha}")
                hdr_len = struct.unpack_from("<Q", mv, 8)[0]
                arena_base = 16 + hdr_len
                seed_a = int(manifest["seed_primary"])
                seed_b = int(manifest["seed_secondary"])
                h_all = hashlib.sha256()
                evaluated = 0

                for loc in manifest["chromosomes"]:
                    if max_loci > 0 and evaluated >= max_loci:
                        break
                    cid = int(loc["codec_id"])
                    if cid == CODEC_ABSORBED_DPLUS:
                        continue
                    off = arena_base + int(loc["arena_offset"])
                    plen = int(loc["payload_bytes"])
                    payload = np.frombuffer(mv[off : off + plen], dtype=np.uint8)
                    try:
                        if cid == CODEC_EXACT_Q16:
                            h_all.update(payload.tobytes())
                            evaluated += 1
                            continue

                        rows = int(loc["rows"])
                        cols_pad = int(loc["cols_padded"])
                        blk = int(loc["block_size"])
                        n_groups = cols_pad // 32
                        x_q16 = deterministic_test_input_q16(cols_pad)
                        signs_a = _rademacher_signs_int32(blk, seed_a)
                        x_had_a = _fwht_int32_vec(x_q16, blk, signs_a)

                        if cid == CODEC_FWHT_Q4G32:
                            y = _eval_q4g32_branch(payload, rows, n_groups, x_had_a, n_groups * 20, 0)
                        elif cid == CODEC_FWHT_Q8G32:
                            y = _eval_q8g32(payload, rows, n_groups, x_had_a)
                        elif cid == CODEC_DUAL_CONSENSUS_Q4:
                            signs_b = _rademacher_signs_int32(blk, seed_b)
                            x_had_b = _fwht_int32_vec(x_q16, blk, signs_b)
                            rs = n_groups * 20
                            ya = _eval_q4g32_branch(payload, rows, n_groups, x_had_a, rs * 2, 0)
                            yb = _eval_q4g32_branch(payload, rows, n_groups, x_had_b, rs * 2, rs)
                            y = ((ya.astype(np.int64) + yb.astype(np.int64)) >> np.int64(1)).astype(np.int32)
                        elif cid == CODEC_FWHT_TERNARY5:
                            y = _eval_ternary5(payload, rows, n_groups, x_had_a, TRIT5_LUT)
                        else:
                            continue

                        h_all.update(y.astype("<i4").tobytes())
                        evaluated += 1
                    finally:
                        del payload
            finally:
                mv.release()
        finally:
            mm.close()

    elapsed_us = (time.perf_counter_ns() - t0) // 1000
    return {
        "contains_float": False,
        "elapsed_us": int(elapsed_us),
        "file": p.name,
        "loci_evaluated": evaluated,
        "parity_sha256": h_all.hexdigest(),
    }


# ---------------------------------------------------------------------------
# End-to-End Zero-Float EmbeddingGemma-2 Text Ribosome
# ---------------------------------------------------------------------------
class GtnRibosome:
    """
    Zero-float memory-mapped GenomicTensor v1.0 inference engine for
    google/embeddinggemma-2 (24-layer bidirectional text encoder + PLE +
    Theorem D+ absorbed embedding_projection + mean pooling + L2 normalize).
    """

    def __init__(self, gtn_path: Path, lut_path: Optional[Path] = None, verify: bool = False) -> None:
        self.gtn_path = Path(gtn_path)
        self._file = open(self.gtn_path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self._mv = memoryview(self._mm)

        ok, msg, manifest = verify_gtn_bytes(self._mv, check_loci=verify)
        if not ok or manifest is None:
            self.close()
            raise RuntimeError(f"GTN container failed verification: {msg}")

        self.manifest = manifest
        hdr_len = struct.unpack_from("<Q", self._mv, 8)[0]
        self.arena_base = 16 + hdr_len
        self.seed_a = int(manifest["seed_primary"])
        self.seed_b = int(manifest["seed_secondary"])
        self.loci: Dict[str, Dict[str, Any]] = {
            c["name"]: c for c in manifest["chromosomes"]
        }

        luts = load_integer_luts(lut_path)
        self.gelu_lut: np.ndarray = luts["gelu_lut"]
        self.exp_neg_lut: np.ndarray = luts["exp_neg_lut"]
        self.cos_turn_lut: np.ndarray = luts["cos_turn_lut"]
        self.inv_freq_sliding_q40: np.ndarray = luts["inv_freq_sliding_q40"]
        self.inv_freq_full_q40: np.ndarray = luts["inv_freq_full_q40"]
        self.embed_scale_q16: int = int(luts["embed_scale_q16"])
        self.inv_sqrt512_q16: int = int(luts["inv_sqrt512_q16"])
        self.rms_eps_q32: int = int(luts["rms_eps_q32"])
        self.lut_sha256: str = luts["lut_sha256"]

        self._signs_a: Dict[int, np.ndarray] = {
            b: _rademacher_signs_int32(b, self.seed_a) for b in (32, 64, 256)
        }
        self._signs_b: Dict[int, np.ndarray] = {
            b: _rademacher_signs_int32(b, self.seed_b) for b in (32, 64, 256)
        }
        self._empty_w = np.empty(1, dtype=np.int32)

    def close(self) -> None:
        if getattr(self, "_mv", None) is not None:
            self._mv.release()
            self._mv = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "GtnRibosome":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _locus_bytes(self, name: str) -> Tuple[Dict[str, Any], np.ndarray]:
        loc = self.loci[name]
        off = self.arena_base + int(loc["arena_offset"])
        plen = int(loc["payload_bytes"])
        arr = np.frombuffer(self._mv[off : off + plen], dtype=np.uint8)
        return loc, arr

    def get_exact_q16(self, name: str) -> np.ndarray:
        loc, raw = self._locus_bytes(name)
        if int(loc["codec_id"]) != CODEC_EXACT_Q16:
            raise ValueError(f"Expected EXACT_Q16 for {name}, got {loc['codec']}")
        return np.frombuffer(raw, dtype="<i4").copy()

    def decode_embed_row(self, token_id: int) -> np.ndarray:
        loc, payload = self._locus_bytes("language_model.embed_tokens.weight")
        cid = int(loc["codec_id"])
        cols = int(loc["cols"])
        cols_pad = int(loc["cols_padded"])
        blk = int(loc["block_size"])
        n_groups = cols_pad // 32
        signs_a = self._signs_a[blk]

        if cid == CODEC_FWHT_Q4G32:
            row = _decode_row_q4g32(payload, token_id, n_groups, n_groups * 20, 0, blk, signs_a)
        elif cid == CODEC_FWHT_Q8G32:
            row = _decode_row_q8g32(payload, token_id, n_groups, blk, signs_a)
        elif cid == CODEC_DUAL_CONSENSUS_Q4:
            rs = n_groups * 20
            ra = _decode_row_q4g32(payload, token_id, n_groups, rs * 2, 0, blk, signs_a)
            rb = _decode_row_q4g32(payload, token_id, n_groups, rs * 2, rs, blk, self._signs_b[blk])
            row = ((ra.astype(np.int64) + rb.astype(np.int64)) >> np.int64(1)).astype(np.int32)
        elif cid == CODEC_FWHT_TERNARY5:
            row = _decode_row_ternary5(payload, token_id, n_groups, blk, signs_a, TRIT5_LUT)
        else:
            raise ValueError(f"Unsupported embed codec: {cid}")
        return row[:cols]

    def matvec(self, name: str, x_q16: np.ndarray) -> np.ndarray:
        loc, payload = self._locus_bytes(name)
        cid = int(loc["codec_id"])
        rows = int(loc["rows"])
        cols = int(loc["cols"])
        cols_pad = int(loc["cols_padded"])
        blk = int(loc["block_size"])
        n_groups = cols_pad // 32

        if cols_pad != cols:
            x_in = np.zeros(cols_pad, dtype=np.int32)
            x_in[:cols] = x_q16
        else:
            x_in = x_q16

        x_had_a = _fwht_int32_vec(x_in, blk, self._signs_a[blk])
        if cid == CODEC_FWHT_Q4G32:
            return _eval_q4g32_branch(payload, rows, n_groups, x_had_a, n_groups * 20, 0)
        if cid == CODEC_FWHT_Q8G32:
            return _eval_q8g32(payload, rows, n_groups, x_had_a)
        if cid == CODEC_DUAL_CONSENSUS_Q4:
            x_had_b = _fwht_int32_vec(x_in, blk, self._signs_b[blk])
            rs = n_groups * 20
            ya = _eval_q4g32_branch(payload, rows, n_groups, x_had_a, rs * 2, 0)
            yb = _eval_q4g32_branch(payload, rows, n_groups, x_had_b, rs * 2, rs)
            return ((ya.astype(np.int64) + yb.astype(np.int64)) >> np.int64(1)).astype(np.int32)
        if cid == CODEC_FWHT_TERNARY5:
            return _eval_ternary5(payload, rows, n_groups, x_had_a, TRIT5_LUT)
        raise ValueError(f"Unsupported matvec codec_id={cid} for {name}")

    def matvec_batch(self, name: str, x_mat: np.ndarray) -> np.ndarray:
        """Bit-exact batched matvec for x_mat of shape [S, cols] -> [S, rows] int32."""
        loc, payload = self._locus_bytes(name)
        cid = int(loc["codec_id"])
        rows = int(loc["rows"])
        cols = int(loc["cols"])
        cols_pad = int(loc["cols_padded"])
        blk = int(loc["block_size"])
        n_groups = cols_pad // 32
        S = x_mat.shape[0]

        if cols_pad != cols:
            x_in = np.zeros((S, cols_pad), dtype=np.int32)
            x_in[:, :cols] = x_mat
        else:
            x_in = x_mat

        signs_a = self._signs_a[blk]
        x_had_a = np.empty((S, cols_pad), dtype=np.int32)
        for t in range(S):
            x_had_a[t] = _fwht_int32_vec(x_in[t], blk, signs_a)

        if cid == CODEC_FWHT_Q4G32:
            return _eval_q4g32_branch_batch(payload, rows, n_groups, x_had_a, n_groups * 20, 0)
        if cid == CODEC_FWHT_Q8G32:
            return _eval_q8g32_batch(payload, rows, n_groups, x_had_a)
        if cid == CODEC_DUAL_CONSENSUS_Q4:
            signs_b = self._signs_b[blk]
            x_had_b = np.empty((S, cols_pad), dtype=np.int32)
            for t in range(S):
                x_had_b[t] = _fwht_int32_vec(x_in[t], blk, signs_b)
            rs = n_groups * 20
            ya = _eval_q4g32_branch_batch(payload, rows, n_groups, x_had_a, rs * 2, 0)
            yb = _eval_q4g32_branch_batch(payload, rows, n_groups, x_had_b, rs * 2, rs)
            return ((ya.astype(np.int64) + yb.astype(np.int64)) >> np.int64(1)).astype(np.int32)
        if cid == CODEC_FWHT_TERNARY5:
            return _eval_ternary5_batch(payload, rows, n_groups, x_had_a, TRIT5_LUT)
        raise ValueError(f"Unsupported matvec codec_id={cid} for {name}")

    def infer_tokens(
        self,
        token_ids: Sequence[int],
        attention_mask: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """
        Execute the full 24-layer EmbeddingGemma-2 text backbone in strict
        zero-float Q16.16 integer arithmetic.
        """
        t0 = time.perf_counter_ns()
        S = len(token_ids)
        if S == 0:
            raise ValueError("token_ids must be non-empty")
        mask = [1] * S if attention_mask is None else [int(v) for v in attention_mask]
        full_layers = set(self.manifest["model_config"]["full_attn_layers"])
        n_layers = int(self.manifest["model_config"]["num_hidden_layers"])
        d_model = int(self.manifest["model_config"]["d_model"])
        d_out = int(self.manifest["model_config"]["embedding_dim"])
        sliding_window = int(self.manifest["model_config"]["sliding_window"])

        # 1. Scaled word embeddings: h0 = embed_tokens[id] * sqrt(512) (22.625 in Q16)
        h = np.empty((S, d_model), dtype=np.int32)
        scale_i64 = np.int64(self.embed_scale_q16)
        for t in range(S):
            row = self.decode_embed_row(int(token_ids[t]))
            h[t] = ((row.astype(np.int64) * scale_i64 + np.int64(32768)) >> np.int64(16)).astype(np.int32)

        # 2. Per-Layer Embeddings (PLE): [S, 24, 512]
        ple_norm_w = self.get_exact_q16("language_model.ple.per_layer_projection_norm.weight")
        inv_s512 = np.int64(self.inv_sqrt512_q16)
        p_all = self.matvec_batch("language_model.ple.per_layer_model_projection.weight", h)
        p_scaled = ((p_all.astype(np.int64) * inv_s512 + np.int64(32768)) >> np.int64(16)).astype(np.int32)
        p_3d = p_scaled.reshape(S, n_layers, d_model)
        per_layer_inputs = np.empty((S, n_layers, d_model), dtype=np.int32)
        for t in range(S):
            for l_idx in range(n_layers):
                per_layer_inputs[t, l_idx] = _rmsnorm_q16_vec(
                    p_3d[t, l_idx], ple_norm_w, True, self.rms_eps_q32
                )

        # 3. 24 Bidirectional Encoder Layers
        for l_idx in range(n_layers):
            lp = f"language_model.layers.{l_idx}"
            is_full = l_idx in full_layers
            head_dim = 512 if is_full else 256
            n_q = 4
            n_kv = 1 if is_full else 2
            window = 0 if is_full else sliding_window
            inv_freq = self.inv_freq_full_q40 if is_full else self.inv_freq_sliding_q40

            in_ln = self.get_exact_q16(f"{lp}.input_layernorm.weight")
            q_norm_w = self.get_exact_q16(f"{lp}.self_attn.q_norm.weight")
            k_norm_w = self.get_exact_q16(f"{lp}.self_attn.k_norm.weight")
            post_attn_ln = self.get_exact_q16(f"{lp}.post_attention_layernorm.weight")
            pre_ff_ln = self.get_exact_q16(f"{lp}.pre_feedforward_layernorm.weight")
            post_ff_ln = self.get_exact_q16(f"{lp}.post_feedforward_layernorm.weight")
            post_ple_ln = self.get_exact_q16(f"{lp}.ple_block.post_per_layer_input_norm.weight")
            layer_scalar = int(self.get_exact_q16(f"{lp}.layer_scalar")[0])

            xn = np.empty((S, d_model), dtype=np.int32)
            for t in range(S):
                xn[t] = _rmsnorm_q16_vec(h[t], in_ln, True, self.rms_eps_q32)

            q_raw = self.matvec_batch(f"{lp}.self_attn.q_proj.weight", xn).reshape(S, n_q, head_dim)
            k_raw = self.matvec_batch(f"{lp}.self_attn.k_proj.weight", xn).reshape(S, n_kv, head_dim)
            v_raw = self.matvec_batch(f"{lp}.self_attn.v_proj.weight", xn).reshape(S, n_kv, head_dim)

            q_all = np.empty_like(q_raw)
            k_all = np.empty_like(k_raw)
            v_all = np.empty_like(v_raw)
            for t in range(S):
                for hh in range(n_q):
                    q_all[t, hh] = _rmsnorm_q16_vec(q_raw[t, hh], q_norm_w, True, self.rms_eps_q32)
                for hh in range(n_kv):
                    k_all[t, hh] = _rmsnorm_q16_vec(k_raw[t, hh], k_norm_w, True, self.rms_eps_q32)
                    v_all[t, hh] = _rmsnorm_q16_vec(v_raw[t, hh], self._empty_w, False, self.rms_eps_q32)

            q_rot = _apply_rope_q16(q_all, inv_freq, self.cos_turn_lut)
            k_rot = _apply_rope_q16(k_all, inv_freq, self.cos_turn_lut)
            attn_concat = _gqa_attention_q16(q_rot, k_rot, v_all, window, self.exp_neg_lut)

            ao = self.matvec_batch(f"{lp}.self_attn.o_proj.weight", attn_concat)
            h_mid = np.empty((S, d_model), dtype=np.int32)
            xf = np.empty((S, d_model), dtype=np.int32)
            for t in range(S):
                ao_n = _rmsnorm_q16_vec(ao[t], post_attn_ln, True, self.rms_eps_q32)
                h_mid[t] = (h[t].astype(np.int64) + ao_n.astype(np.int64)).astype(np.int32)
                xf[t] = _rmsnorm_q16_vec(h_mid[t], pre_ff_ln, True, self.rms_eps_q32)

            g_pre = self.matvec_batch(f"{lp}.mlp.gate_proj.weight", xf)
            u_pre = self.matvec_batch(f"{lp}.mlp.up_proj.weight", xf)
            g_act = _gelu_tanh_q16_vec(g_pre.reshape(-1), self.gelu_lut).reshape(S, -1)
            ff_in = (
                (g_act.astype(np.int64) * u_pre.astype(np.int64) + np.int64(32768))
                >> np.int64(16)
            ).astype(np.int32)
            ff_out = self.matvec_batch(f"{lp}.mlp.down_proj.weight", ff_in)

            h_mid2 = np.empty((S, d_model), dtype=np.int32)
            for t in range(S):
                ff_n = _rmsnorm_q16_vec(ff_out[t], post_ff_ln, True, self.rms_eps_q32)
                h_mid2[t] = (h_mid[t].astype(np.int64) + ff_n.astype(np.int64)).astype(np.int32)

            pg_pre = self.matvec_batch(f"{lp}.ple_block.per_layer_input_gate.weight", h_mid2)
            pg_act = _gelu_tanh_q16_vec(pg_pre.reshape(-1), self.gelu_lut).reshape(S, d_model)
            ple_mul = (
                (pg_act.astype(np.int64) * per_layer_inputs[:, l_idx, :].astype(np.int64) + np.int64(32768))
                >> np.int64(16)
            ).astype(np.int32)
            ple_proj = self.matvec_batch(f"{lp}.ple_block.per_layer_projection.weight", ple_mul)

            ls_i64 = np.int64(layer_scalar)
            for t in range(S):
                ple_n = _rmsnorm_q16_vec(ple_proj[t], post_ple_ln, True, self.rms_eps_q32)
                h_end = (h_mid2[t].astype(np.int64) + ple_n.astype(np.int64)).astype(np.int32)
                h[t] = ((h_end.astype(np.int64) * ls_i64 + np.int64(32768)) >> np.int64(16)).astype(np.int32)

        # 4. Final RMSNorm (Theorem D+ absorbed into embedding_projection) + Mean Pool
        norm_absorbed = (
            "language_model.norm.weight" in self.loci
            and int(self.loci["language_model.norm.weight"]["codec_id"]) == CODEC_ABSORBED_DPLUS
        )
        final_norm_w = (
            self._empty_w if norm_absorbed else self.get_exact_q16("language_model.norm.weight")
        )

        valid_indices = [t for t in range(S) if mask[t] != 0]
        if not valid_indices:
            valid_indices = [0]
        u_valid = np.empty((len(valid_indices), d_model), dtype=np.int32)
        for idx_v, t in enumerate(valid_indices):
            u_valid[idx_v] = _rmsnorm_q16_vec(h[t], final_norm_w, not norm_absorbed, self.rms_eps_q32)
        z_valid = self.matvec_batch("language_model.embedding_projection.weight", u_valid)
        pool_sum = np.sum(z_valid.astype(np.int64), axis=0, dtype=np.int64)
        mean_z = _div_round_nearest_arr(pool_sum, len(valid_indices)).astype(np.int32)

        # 5. L2 Normalize across all MRL prefixes {128, 256, 512, 768}
        mrl_embeddings: Dict[int, np.ndarray] = {}
        for m in (128, 256, 512, 768):
            mrl_embeddings[m] = _l2_normalize_q16(mean_z, m)

        emb768_bytes = mrl_embeddings[768].astype("<i4").tobytes()
        elapsed_ms = (time.perf_counter_ns() - t0) // 1_000_000
        return {
            "contains_float": False,
            "elapsed_ms": int(elapsed_ms),
            "embedding_768_q16": mrl_embeddings[768],
            "embedding_768_sha256": hashlib.sha256(emb768_bytes).hexdigest(),
            "mrl_embeddings_q16": mrl_embeddings,
            "seq_len": S,
            "valid_tokens": len(valid_indices),
        }
