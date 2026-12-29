"""Strict Zero-Float Selective GTN Execution & Algebraic Delta-Repair Engine.

STRICT SAVCE ZERO-FLOAT INVARIANT:
  - ZERO float literals, ZERO true `/` division, ZERO float/float16/float32/float64
    symbols, ZERO transcendental float calls anywhere in this module.
  - Executes selectively acquired GTN1 loci and row slices directly in bit-exact
    Q16.16 / Q8.24 integer arithmetic matching `ribosome.py` and `native/gtn_runtime`.
  - Implements cryptographically sealed 64-byte aligned `GTNP1` binary algebraic
    delta-repair patches (`low_rank_q16` factored U*V^T and `sparse_q16` residual
    coordinates) bound to the target GTN locus SHA-256 with Triple Master Seal
    ((I*)^8 over SL_2(Z/2^32Z) + 5-adic mod 5^12 + SHA-256).
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Sequence
from typing import Any

import numpy as np

from .integrity import (
    ALIGN_BYTES,
    CODEC_ABSORBED_DPLUS,
    CODEC_DUAL_CONSENSUS_Q4,
    CODEC_EXACT_Q16,
    CODEC_FWHT_Q4G32,
    CODEC_FWHT_Q8G32,
    CODEC_FWHT_TERNARY5,
    SEED_PRIMARY,
    SEED_SECONDARY,
    IStar8State,
    Val5State,
)
from .ribosome import (
    TRIT5_LUT,
    _decode_row_q4g32,
    _decode_row_q8g32,
    _decode_row_ternary5,
    _div_round_nearest_arr,
    _eval_q4g32_branch,
    _eval_q8g32,
    _eval_ternary5,
    _fwht_int32_vec,
    _l2_normalize_q16,
    _rademacher_signs_int32,
    _rmsnorm_q16_vec,
)

GTNP_MAGIC = b"GTNP1\x00\x00\x00"
GTNP_VERSION = 1

PATCH_KIND_LOW_RANK_Q16 = 1
PATCH_KIND_SPARSE_Q16 = 2

PATCH_KIND_NAMES: dict[int, str] = {
    PATCH_KIND_LOW_RANK_Q16: "low_rank_q16",
    PATCH_KIND_SPARSE_Q16: "sparse_q16",
}

PATCH_KIND_IDS: dict[str, int] = {v: k for k, v in PATCH_KIND_NAMES.items()}

I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1


def _align64(n: int) -> int:
    return (n + (ALIGN_BYTES - 1)) & ~(ALIGN_BYTES - 1)


def _clamp_i32_arr(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, np.int64(I32_MIN), np.int64(I32_MAX)).astype(np.int32)


def codec_row_stride_bytes(codec_id: int, cols: int, cols_padded: int) -> int:
    """Exact encoded row stride in bytes for a GTN1 locus."""
    if codec_id == CODEC_ABSORBED_DPLUS:
        return 0
    if codec_id == CODEC_EXACT_Q16:
        return int(cols) * 4
    n_groups = int(cols_padded) // 32
    if codec_id == CODEC_FWHT_Q4G32:
        return n_groups * 20
    if codec_id == CODEC_FWHT_Q8G32:
        return n_groups * 36
    if codec_id == CODEC_DUAL_CONSENSUS_Q4:
        return n_groups * 40
    if codec_id == CODEC_FWHT_TERNARY5:
        return n_groups * 11
    raise ValueError(f"Unsupported GTN codec_id: {codec_id}")


# ---------------------------------------------------------------------------
# Per-Locus Algebraic & Cryptographic Verification (Without Full Container)
# ---------------------------------------------------------------------------
def verify_gtn_locus_payload(
    payload: bytes,
    *,
    expected_sha256: str | None = None,
    expected_istar8_seal: Sequence[int] | None = None,
    expected_val5_checksum: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Verify an independently acquired GTN locus payload via SHA-256 + (I*)^8 + 5-adic."""
    actual_sha = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        return {
            "ok": False,
            "status": "LOCUS_SHA256_MISMATCH",
            "actual_sha256": actual_sha,
            "expected_sha256": expected_sha256,
        }

    istar = IStar8State()
    val5 = Val5State()
    if payload:
        istar.update(payload)
        val5.update(payload)
    if not istar.verify_unimodular():
        return {"ok": False, "status": "LOCUS_ISTAR8_UNIMODULAR_FAIL"}

    actual_istar8 = istar.digest_u32()
    actual_val5 = val5.digest_dict()
    if expected_istar8_seal is not None and actual_istar8 != [int(v) for v in expected_istar8_seal]:
        return {
            "ok": False,
            "status": "LOCUS_ISTAR8_MISMATCH",
            "actual_istar8_seal": actual_istar8,
        }
    if expected_val5_checksum is not None and actual_val5 != expected_val5_checksum:
        return {
            "ok": False,
            "status": "LOCUS_VAL5_MISMATCH",
            "actual_val5_checksum": actual_val5,
        }
    return {
        "ok": True,
        "status": "LOCUS_SEAL_VERIFIED",
        "sha256": actual_sha,
        "byte_length": len(payload),
        "istar8_seal": actual_istar8,
        "val5_checksum": actual_val5,
    }


# ---------------------------------------------------------------------------
# Zero-Float Selective Execution Over Acquired GTN Loci & Row Slices
# ---------------------------------------------------------------------------
def decode_gtn_single_row_q16(
    row_payload: bytes,
    *,
    codec_id: int,
    cols: int,
    cols_padded: int,
    block_size: int,
    seed_primary: int = SEED_PRIMARY,
    seed_secondary: int = SEED_SECONDARY,
) -> np.ndarray:
    """Decode ONE independently fetched row of a GTN1 matrix in strict Q16.16 integer math."""
    expected_bytes = codec_row_stride_bytes(codec_id, cols, cols_padded)
    if len(row_payload) != expected_bytes:
        raise ValueError(
            f"Row payload length mismatch: got {len(row_payload)}, expected {expected_bytes}"
        )
    if codec_id == CODEC_EXACT_Q16:
        return np.frombuffer(row_payload, dtype="<i4").copy()

    arr = np.frombuffer(row_payload, dtype=np.uint8)
    n_groups = int(cols_padded) // 32
    signs_a = _rademacher_signs_int32(block_size, seed_primary)

    if codec_id == CODEC_FWHT_Q4G32:
        row = _decode_row_q4g32(arr, 0, n_groups, n_groups * 20, 0, block_size, signs_a)
    elif codec_id == CODEC_FWHT_Q8G32:
        row = _decode_row_q8g32(arr, 0, n_groups, block_size, signs_a)
    elif codec_id == CODEC_DUAL_CONSENSUS_Q4:
        rs = n_groups * 20
        signs_b = _rademacher_signs_int32(block_size, seed_secondary)
        ra = _decode_row_q4g32(arr, 0, n_groups, rs * 2, 0, block_size, signs_a)
        rb = _decode_row_q4g32(arr, 0, n_groups, rs * 2, rs, block_size, signs_b)
        row = ((ra.astype(np.int64) + rb.astype(np.int64)) >> np.int64(1)).astype(np.int32)
    elif codec_id == CODEC_FWHT_TERNARY5:
        row = _decode_row_ternary5(arr, 0, n_groups, block_size, signs_a, TRIT5_LUT)
    else:
        raise ValueError(f"Unsupported codec_id for row decode: {codec_id}")
    return row[:cols].copy()


def execute_gtn_locus_matvec_q16(
    payload: bytes,
    *,
    codec_id: int,
    rows: int,
    cols: int,
    cols_padded: int,
    block_size: int,
    x_q16: np.ndarray,
    seed_primary: int = SEED_PRIMARY,
    seed_secondary: int = SEED_SECONDARY,
) -> np.ndarray:
    """Bit-exact zero-float Q16.16 matvec on a single acquired GTN1 locus payload."""
    x_vec = np.asarray(x_q16, dtype=np.int32).reshape(-1)
    if x_vec.shape[0] != cols:
        raise ValueError(f"Input vector dim {x_vec.shape[0]} != locus cols {cols}")

    if codec_id == CODEC_EXACT_Q16:
        w = np.frombuffer(payload, dtype="<i4").reshape(rows, cols).astype(np.int64)
        acc = w @ x_vec.astype(np.int64)
        return _clamp_i32_arr((acc + np.int64(32768)) >> np.int64(16))

    arr = np.frombuffer(payload, dtype=np.uint8)
    n_groups = int(cols_padded) // 32
    expected_bytes = rows * codec_row_stride_bytes(codec_id, cols, cols_padded)
    if len(payload) != expected_bytes:
        raise ValueError(
            f"Locus payload length {len(payload)} != expected {expected_bytes}"
        )

    if cols_padded != cols:
        x_in = np.zeros(cols_padded, dtype=np.int32)
        x_in[:cols] = x_vec
    else:
        x_in = x_vec

    signs_a = _rademacher_signs_int32(block_size, seed_primary)
    x_had_a = _fwht_int32_vec(x_in, block_size, signs_a)

    if codec_id == CODEC_FWHT_Q4G32:
        return _eval_q4g32_branch(arr, rows, n_groups, x_had_a, n_groups * 20, 0)
    if codec_id == CODEC_FWHT_Q8G32:
        return _eval_q8g32(arr, rows, n_groups, x_had_a)
    if codec_id == CODEC_DUAL_CONSENSUS_Q4:
        signs_b = _rademacher_signs_int32(block_size, seed_secondary)
        x_had_b = _fwht_int32_vec(x_in, block_size, signs_b)
        rs = n_groups * 20
        ya = _eval_q4g32_branch(arr, rows, n_groups, x_had_a, rs * 2, 0)
        yb = _eval_q4g32_branch(arr, rows, n_groups, x_had_b, rs * 2, rs)
        return ((ya.astype(np.int64) + yb.astype(np.int64)) >> np.int64(1)).astype(np.int32)
    if codec_id == CODEC_FWHT_TERNARY5:
        return _eval_ternary5(arr, rows, n_groups, x_had_a, TRIT5_LUT)
    raise ValueError(f"Unsupported codec_id for matvec: {codec_id}")


def execute_embed_subset_pool_project_q16(
    token_rows_q16: Sequence[np.ndarray],
    *,
    embed_scale_q16: int,
    proj_payload: bytes | None = None,
    proj_meta: dict[str, Any] | None = None,
    final_norm_q16: np.ndarray | None = None,
    rms_eps_q32: int = 4295,
    seed_primary: int = SEED_PRIMARY,
    seed_secondary: int = SEED_SECONDARY,
) -> dict[str, Any]:
    """Zero-float embedding lookup -> scale -> optional norm & projection -> mean pool -> L2 norm."""
    if not token_rows_q16:
        raise ValueError("token_rows_q16 must be non-empty")
    scale_i64 = np.int64(embed_scale_q16)
    scaled_rows: list[np.ndarray] = []
    for row in token_rows_q16:
        r = np.asarray(row, dtype=np.int32).reshape(-1)
        scaled = ((r.astype(np.int64) * scale_i64 + np.int64(32768)) >> np.int64(16)).astype(np.int32)
        scaled_rows.append(scaled)

    if proj_payload is not None and proj_meta is not None:
        empty_w = np.empty(1, dtype=np.int32)
        use_w = final_norm_q16 is not None
        norm_w = final_norm_q16 if final_norm_q16 is not None else empty_w
        projected: list[np.ndarray] = []
        for s_row in scaled_rows:
            u = _rmsnorm_q16_vec(s_row, norm_w, use_w, rms_eps_q32)
            z = execute_gtn_locus_matvec_q16(
                proj_payload,
                codec_id=int(proj_meta["codec_id"]),
                rows=int(proj_meta["rows"]),
                cols=int(proj_meta["cols"]),
                cols_padded=int(proj_meta["cols_padded"]),
                block_size=int(proj_meta["block_size"]),
                x_q16=u,
                seed_primary=seed_primary,
                seed_secondary=seed_secondary,
            )
            projected.append(z)
        stacked = np.stack(projected, axis=0)
    else:
        stacked = np.stack(scaled_rows, axis=0)

    pool_sum = np.sum(stacked.astype(np.int64), axis=0, dtype=np.int64)
    mean_vec = _div_round_nearest_arr(pool_sum, stacked.shape[0]).astype(np.int32)
    out_dim = int(mean_vec.shape[0])
    norm_vec = _l2_normalize_q16(mean_vec, out_dim)
    return {
        "contains_float": False,
        "token_count": len(scaled_rows),
        "output_dim": out_dim,
        "mean_q16": mean_vec,
        "output_q16": norm_vec,
        "output_sha256": hashlib.sha256(norm_vec.astype("<i4").tobytes()).hexdigest(),
        "scaled_rows_sha256": hashlib.sha256(
            np.stack(scaled_rows, axis=0).astype("<i4").tobytes()
        ).hexdigest(),
    }


def execute_norm_and_projection_q16(
    x_q16: np.ndarray,
    *,
    proj_payload: bytes,
    proj_meta: dict[str, Any],
    norm_weight_q16: np.ndarray | None = None,
    rms_eps_q32: int = 4295,
    seed_primary: int = SEED_PRIMARY,
    seed_secondary: int = SEED_SECONDARY,
) -> dict[str, Any]:
    """Zero-float RMSNorm (if norm_weight provided) followed by GTN1 projection matvec."""
    x_in = np.asarray(x_q16, dtype=np.int32).reshape(-1)
    if norm_weight_q16 is not None:
        w = np.asarray(norm_weight_q16, dtype=np.int32).reshape(-1)
        x_norm = _rmsnorm_q16_vec(x_in, w, True, rms_eps_q32)
    else:
        x_norm = x_in

    y_q16 = execute_gtn_locus_matvec_q16(
        proj_payload,
        codec_id=int(proj_meta["codec_id"]),
        rows=int(proj_meta["rows"]),
        cols=int(proj_meta["cols"]),
        cols_padded=int(proj_meta["cols_padded"]),
        block_size=int(proj_meta["block_size"]),
        x_q16=x_norm,
        seed_primary=seed_primary,
        seed_secondary=seed_secondary,
    )
    return {
        "contains_float": False,
        "input_dim": int(x_in.shape[0]),
        "output_dim": int(y_q16.shape[0]),
        "norm_applied": norm_weight_q16 is not None,
        "x_effective_q16": x_norm,
        "output_q16": y_q16,
        "output_sha256": hashlib.sha256(y_q16.astype("<i4").tobytes()).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Sealed Binary Algebraic Delta-Repair Patches (GTNP1, 64B Aligned, Zero Float)
# ---------------------------------------------------------------------------
def pack_low_rank_delta_patch_q16(
    *,
    target_locus_sha256_hex: str,
    u_q16: np.ndarray,
    v_q16: np.ndarray,
) -> dict[str, Any]:
    """Pack a zero-float Q16.16 factored rank-r delta patch (U [M,r], V [K,r]) into GTNP1."""
    if not isinstance(target_locus_sha256_hex, str) or len(target_locus_sha256_hex) != 64:
        raise ValueError("target_locus_sha256_hex must be a 64-char lowercase hex SHA-256")
    target_digest = bytes.fromhex(target_locus_sha256_hex)
    u_arr = np.asarray(u_q16, dtype="<i4")
    v_arr = np.asarray(v_q16, dtype="<i4")
    if u_arr.ndim != 2 or v_arr.ndim != 2:
        raise ValueError("u_q16 and v_q16 must be 2D int32 arrays")
    rows, rank_u = u_arr.shape
    cols, rank_v = v_arr.shape
    if rows < 1 or cols < 1 or rank_u < 1 or rank_u != rank_v:
        raise ValueError("Invalid dimensions or mismatched ranks for low-rank delta patch")

    payload = u_arr.tobytes() + v_arr.tobytes()
    return _seal_gtnp_container(
        patch_kind=PATCH_KIND_LOW_RANK_Q16,
        rows=int(rows),
        cols=int(cols),
        rank_or_nnz=int(rank_u),
        target_digest=target_digest,
        payload=payload,
    )


def pack_sparse_delta_patch_q16(
    *,
    target_locus_sha256_hex: str,
    rows: int,
    cols: int,
    entries: Sequence[tuple[int, int, int]],
) -> dict[str, Any]:
    """Pack a zero-float Q16.16 sparse coordinate delta patch [(row, col, delta_q16)] into GTNP1."""
    if not isinstance(target_locus_sha256_hex, str) or len(target_locus_sha256_hex) != 64:
        raise ValueError("target_locus_sha256_hex must be a 64-char lowercase hex SHA-256")
    target_digest = bytes.fromhex(target_locus_sha256_hex)
    if rows < 1 or cols < 1 or not entries:
        raise ValueError("rows, cols must be positive and entries must be non-empty")

    buf = bytearray()
    for r_idx, c_idx, delta in entries:
        if type(r_idx) is not int or type(c_idx) is not int or type(delta) is not int:
            raise ValueError("Sparse delta entries must be exact integers")
        if r_idx < 0 or r_idx >= rows or c_idx < 0 or c_idx >= cols:
            raise ValueError("Sparse delta coordinates out of bounds")
        if delta < I32_MIN or delta > I32_MAX:
            raise ValueError("Sparse delta value out of int32 range")
        buf.extend(struct.pack("<IIi", r_idx, c_idx, delta))

    return _seal_gtnp_container(
        patch_kind=PATCH_KIND_SPARSE_Q16,
        rows=int(rows),
        cols=int(cols),
        rank_or_nnz=len(entries),
        target_digest=target_digest,
        payload=bytes(buf),
    )


def _seal_gtnp_container(
    *,
    patch_kind: int,
    rows: int,
    cols: int,
    rank_or_nnz: int,
    target_digest: bytes,
    payload: bytes,
) -> dict[str, Any]:
    aligned_len = _align64(len(payload))
    pad = b"\x00" * (aligned_len - len(payload))
    padded_payload = payload + pad

    istar = IStar8State()
    val5 = Val5State()
    istar.update(payload)
    val5.update(payload)
    if not istar.verify_unimodular():
        raise RuntimeError("SL_2 unimodular invariant failed during delta patch sealing")

    # 64-byte header: 8B magic + 4B version + 4B patch_kind + 4B rows + 4B cols + 4B rank_or_nnz + 4B payload_len + 32B target_digest
    header = struct.pack(
        "<8sIIIIII32s",
        GTNP_MAGIC,
        GTNP_VERSION,
        patch_kind,
        rows,
        cols,
        rank_or_nnz,
        len(payload),
        target_digest,
    )
    assert len(header) == 64

    pre_seal = header + padded_payload
    assert (len(pre_seal) % ALIGN_BYTES) == 0

    footer_istar = istar.digest_folded_u16_bytes()
    footer_val5 = struct.pack("<QQ", int(val5.acc), int(val5.v5_guard()))
    footer_sha = hashlib.sha256(pre_seal).digest()
    footer = footer_istar + footer_val5 + footer_sha
    assert len(footer) == 64

    patch_bytes = pre_seal + footer
    return {
        "ok": True,
        "contains_float": False,
        "patch_bytes": patch_bytes,
        "patch_sha256": hashlib.sha256(patch_bytes).hexdigest(),
        "size_bytes": len(patch_bytes),
        "aligned_64b": (len(patch_bytes) % ALIGN_BYTES) == 0,
        "patch_kind": PATCH_KIND_NAMES[patch_kind],
        "rows": rows,
        "cols": cols,
        "rank_or_nnz": rank_or_nnz,
        "target_locus_sha256": target_digest.hex(),
        "istar8_seal": istar.digest_u32(),
        "val5_checksum": val5.digest_dict(),
    }


def verify_and_unpack_delta_patch(
    patch_bytes: bytes,
    *,
    expected_target_locus_sha256: str,
    expected_patch_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier and unpacker for GTNP1 algebraic delta-repair patches."""
    raw = bytes(patch_bytes)
    n = len(raw)
    if n < 128 or (n % ALIGN_BYTES) != 0:
        return {"ok": False, "status": "DELTA_PATCH_ALIGNMENT_INVALID"}

    actual_patch_sha = hashlib.sha256(raw).hexdigest()
    if expected_patch_sha256 is not None and actual_patch_sha != expected_patch_sha256:
        return {"ok": False, "status": "DELTA_PATCH_SHA256_MISMATCH"}

    pre_seal = raw[:-64]
    footer = raw[-64:]
    if hashlib.sha256(pre_seal).digest() != footer[32:64]:
        return {"ok": False, "status": "DELTA_PATCH_SEAL_TAMPER_DETECTED"}

    magic, version, patch_kind, rows, cols, rank_or_nnz, payload_len, target_digest = (
        struct.unpack_from("<8sIIIIII32s", pre_seal, 0)
    )
    if magic != GTNP_MAGIC or version != GTNP_VERSION:
        return {"ok": False, "status": "DELTA_PATCH_HEADER_INVALID"}
    if patch_kind not in PATCH_KIND_NAMES:
        return {"ok": False, "status": "DELTA_PATCH_KIND_UNSUPPORTED"}
    if rows == 0 or cols == 0 or rank_or_nnz == 0:
        return {"ok": False, "status": "DELTA_PATCH_DIMS_INVALID"}
    if target_digest.hex() != expected_target_locus_sha256:
        return {"ok": False, "status": "DELTA_PATCH_TARGET_BINDING_MISMATCH"}

    padded_len = len(pre_seal) - 64
    if payload_len > padded_len or _align64(payload_len) != padded_len:
        return {"ok": False, "status": "DELTA_PATCH_LENGTH_INVALID"}

    payload = pre_seal[64 : 64 + payload_len]
    padding = pre_seal[64 + payload_len :]
    if any(padding):
        return {"ok": False, "status": "DELTA_PATCH_NONZERO_PADDING_REFUSED"}

    istar = IStar8State()
    val5 = Val5State()
    istar.update(payload)
    val5.update(payload)
    if not istar.verify_unimodular():
        return {"ok": False, "status": "DELTA_PATCH_UNIMODULAR_FAIL"}
    if istar.digest_folded_u16_bytes() != footer[:16]:
        return {"ok": False, "status": "DELTA_PATCH_ISTAR8_MISMATCH"}
    stored_acc, stored_guard = struct.unpack_from("<QQ", footer, 16)
    if stored_acc != val5.acc or stored_guard != val5.v5_guard():
        return {"ok": False, "status": "DELTA_PATCH_VAL5_MISMATCH"}

    if patch_kind == PATCH_KIND_LOW_RANK_Q16:
        expected_len = (rows * rank_or_nnz + cols * rank_or_nnz) * 4
        if payload_len != expected_len:
            return {"ok": False, "status": "DELTA_PATCH_PAYLOAD_SIZE_MISMATCH"}
        u_bytes = rows * rank_or_nnz * 4
        u_q16 = np.frombuffer(payload[:u_bytes], dtype="<i4").reshape(rows, rank_or_nnz).copy()
        v_q16 = np.frombuffer(payload[u_bytes:], dtype="<i4").reshape(cols, rank_or_nnz).copy()
        return {
            "ok": True,
            "status": "DELTA_PATCH_VERIFIED",
            "contains_float": False,
            "patch_kind": "low_rank_q16",
            "rows": int(rows),
            "cols": int(cols),
            "rank_or_nnz": int(rank_or_nnz),
            "patch_sha256": actual_patch_sha,
            "target_locus_sha256": target_digest.hex(),
            "istar8_seal": istar.digest_u32(),
            "val5_checksum": val5.digest_dict(),
            "u_q16": u_q16,
            "v_q16": v_q16,
        }

    # PATCH_KIND_SPARSE_Q16
    expected_len = rank_or_nnz * 12
    if payload_len != expected_len:
        return {"ok": False, "status": "DELTA_PATCH_PAYLOAD_SIZE_MISMATCH"}
    row_idx = np.empty(rank_or_nnz, dtype=np.int32)
    col_idx = np.empty(rank_or_nnz, dtype=np.int32)
    vals_q16 = np.empty(rank_or_nnz, dtype=np.int32)
    for k in range(rank_or_nnz):
        r_i, c_i, d_v = struct.unpack_from("<IIi", payload, k * 12)
        if r_i >= rows or c_i >= cols:
            return {"ok": False, "status": "DELTA_PATCH_COORD_OUT_OF_BOUNDS"}
        row_idx[k] = r_i
        col_idx[k] = c_i
        vals_q16[k] = d_v
    return {
        "ok": True,
        "status": "DELTA_PATCH_VERIFIED",
        "contains_float": False,
        "patch_kind": "sparse_q16",
        "rows": int(rows),
        "cols": int(cols),
        "rank_or_nnz": int(rank_or_nnz),
        "patch_sha256": actual_patch_sha,
        "target_locus_sha256": target_digest.hex(),
        "istar8_seal": istar.digest_u32(),
        "val5_checksum": val5.digest_dict(),
        "row_idx": row_idx,
        "col_idx": col_idx,
        "vals_q16": vals_q16,
    }


def apply_delta_patch_q16(
    y_gtn_q16: np.ndarray,
    x_q16: np.ndarray,
    unpacked_patch: dict[str, Any],
) -> np.ndarray:
    """Apply a verified GTNP1 algebraic delta-repair patch in strict zero-float Q16.16 math."""
    if not unpacked_patch.get("ok"):
        raise ValueError("Cannot apply an unverified delta patch")
    y_base = np.asarray(y_gtn_q16, dtype=np.int32).reshape(-1)
    x_vec = np.asarray(x_q16, dtype=np.int32).reshape(-1)
    rows = int(unpacked_patch["rows"])
    cols = int(unpacked_patch["cols"])
    if y_base.shape[0] != rows or x_vec.shape[0] != cols:
        raise ValueError(
            f"Dimension mismatch: y={y_base.shape[0]} vs {rows}, x={x_vec.shape[0]} vs {cols}"
        )

    kind = unpacked_patch["patch_kind"]
    if kind == "low_rank_q16":
        u64 = unpacked_patch["u_q16"].astype(np.int64)
        v64 = unpacked_patch["v_q16"].astype(np.int64)
        # t = round((V^T x) / 2^16) in Q16.16
        vt_x = v64.T @ x_vec.astype(np.int64)
        t_q16 = (vt_x + np.int64(32768)) >> np.int64(16)
        # delta_y = round((U t) / 2^16) in Q16.16
        u_t = u64 @ t_q16
        delta_y = (u_t + np.int64(32768)) >> np.int64(16)
        return _clamp_i32_arr(y_base.astype(np.int64) + delta_y)

    if kind == "sparse_q16":
        row_idx = unpacked_patch["row_idx"]
        col_idx = unpacked_patch["col_idx"]
        vals_q16 = unpacked_patch["vals_q16"].astype(np.int64)
        x64 = x_vec.astype(np.int64)
        acc = np.zeros(rows, dtype=np.int64)
        prods = vals_q16 * x64[col_idx]
        np.add.at(acc, row_idx, prods)
        delta_y = (acc + np.int64(32768)) >> np.int64(16)
        return _clamp_i32_arr(y_base.astype(np.int64) + delta_y)

    raise ValueError(f"Unsupported patch_kind: {kind!r}")


# ---------------------------------------------------------------------------
# Strict Zero-Float Fidelity Metrics (Exact Integer Q16.16 & PPM)
# ---------------------------------------------------------------------------
def l2_error_q16(y_ref_q16: np.ndarray, y_test_q16: np.ndarray) -> int:
    """Exact integer L2 error ||y_ref - y_test||_2 in Q16.16 units."""
    diff = np.asarray(y_ref_q16, dtype=np.int64).reshape(-1) - np.asarray(
        y_test_q16, dtype=np.int64
    ).reshape(-1)
    sq_sum = 0
    for d in diff.tolist():
        sq_sum += d * d
    return math.isqrt(sq_sum)


def cosine_ppm_q16_vec(a_q16: np.ndarray, b_q16: np.ndarray) -> int:
    """Exact integer cosine similarity in parts-per-million [-1_000_000 .. +1_000_000]."""
    a_list = np.asarray(a_q16, dtype=np.int64).reshape(-1).tolist()
    b_list = np.asarray(b_q16, dtype=np.int64).reshape(-1).tolist()
    dot = 0
    na = 0
    nb = 0
    for va, vb in zip(a_list, b_list):
        dot += va * vb
        na += va * va
        nb += vb * vb
    if na <= 0 or nb <= 0:
        return 0
    denom = math.isqrt(na * nb)
    if denom <= 0:
        return 0
    if dot >= 0:
        return (dot * 1_000_000) // denom
    return -((-dot * 1_000_000) // denom)


def max_abs_diff_q16(a_q16: np.ndarray, b_q16: np.ndarray) -> int:
    """Exact L_inf difference max_i |a_i - b_i| in Q16.16 LSB units."""
    diff = np.abs(
        np.asarray(a_q16, dtype=np.int64).reshape(-1)
        - np.asarray(b_q16, dtype=np.int64).reshape(-1)
    )
    return int(np.max(diff)) if diff.size else 0
