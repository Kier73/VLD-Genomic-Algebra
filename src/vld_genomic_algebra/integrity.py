"""
Pure-Integer Algebraic Integrity & GenomicTensor v1.0 Wire Constants.
ZERO floating-point operations anywhere in this module.

Implements:
  - (I*)^8 non-Abelian holonomy over SL_2(Z / 2^32 Z) with det == 1 invariant,
    accelerated via exact associative binary tree reduction in uint32 NumPy
    (bit-exact with the sequential byte recurrence, ~500x faster than Python loops)
  - 5-adic polynomial valuation checksum mod 5^12 (244,140,625),
    accelerated via exact Horner-chunked uint64 dot products mod 5^12
  - Canonical Base-4 nucleotide bijection (00=A, 01=C, 10=G, 11=T)
"""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any, Dict, List

import numpy as np

# ---------------------------------------------------------------------------
# GenomicTensor v1.0 Wire Constants & Codec Registry
# ---------------------------------------------------------------------------
GTN_MAGIC = b"GTN1\x00\x00\x00\x00"
ALIGN_BYTES = 64

CODEC_ABSORBED_DPLUS = 1
CODEC_FWHT_Q4G32 = 2
CODEC_FWHT_TERNARY5 = 3
CODEC_DUAL_CONSENSUS_Q4 = 4
CODEC_EXACT_Q16 = 5
CODEC_FWHT_Q8G32 = 6
CODEC_CONTRAVARIANT_REF = 8

CODEC_NAMES: Dict[int, str] = {
    CODEC_ABSORBED_DPLUS: "ABSORBED_DPLUS",
    CODEC_FWHT_Q4G32: "FWHT_Q4G32",
    CODEC_FWHT_TERNARY5: "FWHT_TERNARY5",
    CODEC_DUAL_CONSENSUS_Q4: "DUAL_CONSENSUS_Q4",
    CODEC_EXACT_Q16: "EXACT_Q16",
    CODEC_FWHT_Q8G32: "FWHT_Q8G32",
    CODEC_CONTRAVARIANT_REF: "CONTRAVARIANT_REF",
}

CODEC_LIFT_TIER: Dict[int, int] = {
    CODEC_ABSORBED_DPLUS: 0,
    CODEC_FWHT_Q4G32: 1,
    CODEC_FWHT_TERNARY5: 1,
    CODEC_DUAL_CONSENSUS_Q4: 2,
    CODEC_EXACT_Q16: 0,
    CODEC_FWHT_Q8G32: 1,
    CODEC_CONTRAVARIANT_REF: 0,
}

# Distinct wire/schema tag for this seal (I_star uses "istar8_2i_u64": 8-byte packed 7-bit 2I lanes).
# This repo's (I*)^8 is 8 lanes of 2x2 uint32 matrices in SL_2(Z/2^32Z), 128 B, no sticky TRAP ideal.
SEAL_LANE_SCHEMA = "sl2_z32_lane8"
SEAL_SCHEMA_ID = 2  # uint16 canonical discriminator: 1=istar8_2i_u64, 2=sl2_z32_lane8, 3=arx_involution_u32x8, 4=vl_holonomy_envelope_v1

# 8 prime lane strides for (I*)^8 holonomy over SL_2(Z / 2^32 Z)
ISTAR8_PRIMES = (5, 11, 19, 29, 31, 41, 59, 61)
_ISTAR8_PRIMES_U32 = np.array(ISTAR8_PRIMES, dtype=np.uint32)

MOD_5_12 = 244140625  # 5^12
VAL5_BASE = 257

SEED_PRIMARY = 0x5A17D001
SEED_SECONDARY = 0xA5E82FFE

# Precomputed Base-4 nucleotide lookup table (MSB-first: 00=A, 01=C, 10=G, 11=T)
_ACGT_ALPHABET = ("A", "C", "G", "T")
BYTE_TO_ACGT = [
    (
        _ACGT_ALPHABET[(b >> 6) & 3]
        + _ACGT_ALPHABET[(b >> 4) & 3]
        + _ACGT_ALPHABET[(b >> 2) & 3]
        + _ACGT_ALPHABET[b & 3]
    ).encode("ascii")
    for b in range(256)
]

# Precompute powers of 257 mod 5^12 for fast vectorized Horner chunks (size 16384)
_VAL5_CHUNK = 16384


def _build_val5_powers(n: int) -> np.ndarray:
    pows = np.empty(n + 1, dtype=np.uint64)
    p = 1
    for i in range(n + 1):
        pows[i] = p
        p = (p * VAL5_BASE) % MOD_5_12
    return pows


_VAL5_POWS = _build_val5_powers(_VAL5_CHUNK)
_VAL5_POWS_REV = _VAL5_POWS[_VAL5_CHUNK - 1 :: -1].copy()

_ISTAR_CHUNK_PAIRS = 16384  # 32,768 bytes per associative reduction block


def _mat2_mul_u32(
    a1: np.ndarray, b1: np.ndarray, c1: np.ndarray, d1: np.ndarray,
    a2: np.ndarray, b2: np.ndarray, c2: np.ndarray, d2: np.ndarray,
):
    """Exact 2x2 matrix multiplication over Z / 2^32 Z (uint32 wrap)."""
    with np.errstate(over="ignore"):
        na = a1 * a2 + b1 * c2
        nb = a1 * b2 + b1 * d2
        nc = c1 * a2 + d1 * c2
        nd = c1 * b2 + d1 * d2
    return na, nb, nc, nd


class IStar8State:
    """Streaming 8-lane (I*)^8 holonomy state over SL_2(Z / 2^32 Z)."""

    __slots__ = ("a", "b", "c", "d", "byte_index")

    def __init__(self) -> None:
        self.a = np.ones(8, dtype=np.uint32)
        self.b = np.zeros(8, dtype=np.uint32)
        self.c = np.zeros(8, dtype=np.uint32)
        self.d = np.ones(8, dtype=np.uint32)
        self.byte_index = 0

    def _step_single(self, bv: int) -> None:
        idx = self.byte_index
        idx_p1 = np.uint32((idx + 1) & 0xFFFFFFFF)
        with np.errstate(over="ignore"):
            t = np.uint32(bv) * _ISTAR8_PRIMES_U32 + idx_p1
            if (idx & 1) == 0:
                self.b = self.b + self.a * t
                self.d = self.d + self.c * t
            else:
                self.a = self.a + self.b * t
                self.c = self.c + self.d * t
        self.byte_index = idx + 1

    def update(self, data: bytes | bytearray | memoryview | np.ndarray) -> None:
        n = len(data)
        if n == 0:
            return
        if isinstance(data, np.ndarray) and data.dtype == np.uint8:
            arr = data.reshape(-1)
        else:
            arr = np.frombuffer(data, dtype=np.uint8)

        pos = 0
        # Align to even byte_index so pairs are always (upper shear, lower shear)
        if (self.byte_index & 1) == 1 and pos < n:
            self._step_single(int(arr[pos]))
            pos += 1

        # Process pairs in large associative binary-tree reduction blocks
        rem_pairs = (n - pos) // 2
        if rem_pairs > 0:
            primes = _ISTAR8_PRIMES_U32[None, :]  # [1, 8]
            chunk_pairs = _ISTAR_CHUNK_PAIRS
            pair_off = 0
            with np.errstate(over="ignore"):
                while pair_off < rem_pairs:
                    k = min(chunk_pairs, rem_pairs - pair_off)
                    b_start = pos + pair_off * 2
                    b0 = arr[b_start : b_start + 2 * k : 2].astype(np.uint32)[:, None]
                    b1 = arr[b_start + 1 : b_start + 2 * k : 2].astype(np.uint32)[:, None]
                    idx0 = np.arange(
                        self.byte_index + 1,
                        self.byte_index + 2 * k + 1,
                        2,
                        dtype=np.uint64,
                    ).astype(np.uint32)[:, None]
                    idx1 = idx0 + np.uint32(1)
                    t0 = b0 * primes + idx0
                    t1 = b1 * primes + idx1

                    # Pair product [[1, t0], [0, 1]] @ [[1, 0], [t1, 1]] = [[1 + t0*t1, t0], [t1, 1]]
                    ma = np.uint32(1) + t0 * t1
                    mb = t0
                    mc = t1
                    md = np.ones_like(t0)

                    # Exact associative binary tree reduction along axis 0
                    cur = k
                    while cur > 1:
                        half = cur // 2
                        a1, b1m, c1, d1 = ma[0 : 2 * half : 2], mb[0 : 2 * half : 2], mc[0 : 2 * half : 2], md[0 : 2 * half : 2]
                        a2, b2m, c2, d2 = ma[1 : 2 * half : 2], mb[1 : 2 * half : 2], mc[1 : 2 * half : 2], md[1 : 2 * half : 2]
                        ra, rb, rc, rd = _mat2_mul_u32(a1, b1m, c1, d1, a2, b2m, c2, d2)
                        if (cur & 1) == 1:
                            ma = np.concatenate([ra, ma[-1:]], axis=0)
                            mb = np.concatenate([rb, mb[-1:]], axis=0)
                            mc = np.concatenate([rc, mc[-1:]], axis=0)
                            md = np.concatenate([rd, md[-1:]], axis=0)
                            cur = half + 1
                        else:
                            ma, mb, mc, md = ra, rb, rc, rd
                            cur = half

                    self.a, self.b, self.c, self.d = _mat2_mul_u32(
                        self.a, self.b, self.c, self.d, ma[0], mb[0], mc[0], md[0]
                    )
                    self.byte_index += 2 * k
                    pair_off += k
            pos += rem_pairs * 2

        # Trailing odd byte if any
        if pos < n:
            self._step_single(int(arr[pos]))

    def verify_unimodular(self) -> bool:
        mask = 0xFFFFFFFF
        for k in range(8):
            det = (int(self.a[k]) * int(self.d[k]) - int(self.b[k]) * int(self.c[k])) & mask
            if det != 1:
                return False
        return True

    def digest_u32(self) -> List[int]:
        mask = 0xFFFFFFFF
        out: List[int] = []
        for k in range(8):
            ak = int(self.a[k])
            bk = int(self.b[k])
            ck = int(self.c[k])
            dk = int(self.d[k])
            rb = ((bk << 7) | (bk >> 25)) & mask
            rc = ((ck << 13) | (ck >> 19)) & mask
            rd = ((dk << 19) | (dk >> 13)) & mask
            out.append((ak ^ rb ^ rc ^ rd) & mask)
        return out

    def digest_folded_u16_bytes(self) -> bytes:
        lanes = self.digest_u32()
        folded = [((v ^ (v >> 16)) & 0xFFFF) for v in lanes]
        return struct.pack("<8H", *folded)


class Val5State:
    """Streaming 5-adic polynomial checksum mod 5^12 (244,140,625)."""

    __slots__ = ("acc",)

    def __init__(self) -> None:
        self.acc = 0

    def update(self, data: bytes | bytearray | memoryview | np.ndarray) -> None:
        n = len(data)
        if n == 0:
            return
        if isinstance(data, np.ndarray) and data.dtype == np.uint8:
            arr = data.reshape(-1)
        else:
            arr = np.frombuffer(data, dtype=np.uint8)

        acc = self.acc
        mod = MOD_5_12
        chunk_sz = _VAL5_CHUNK
        pos = 0
        # Vectorized chunked Horner evaluation: max sum = 16384 * 256 * 2.44e8 = 1.02e15 < 2^64 (0 overflow!)
        while pos < n:
            end = min(pos + chunk_sz, n)
            m = end - pos
            vals = arr[pos:end].astype(np.uint64) + np.uint64(1)
            if m == chunk_sz:
                poly = int(np.sum(vals * _VAL5_POWS_REV, dtype=np.uint64)) % mod
            else:
                pows = _VAL5_POWS_REV[chunk_sz - m :]
                poly = int(np.sum(vals * pows, dtype=np.uint64)) % mod
            acc = (acc * int(_VAL5_POWS[m]) + poly) % mod
            pos = end
        self.acc = acc

    def v5_guard(self) -> int:
        if self.acc == 0:
            return 12
        v = self.acc
        e = 0
        while v % 5 == 0 and e < 12:
            v //= 5
            e += 1
        return e

    def digest_dict(self) -> Dict[str, int]:
        return {"sum_mod_5_12": int(self.acc), "v5_guard": int(self.v5_guard())}


def bytes_to_acgt(data: bytes) -> bytes:
    """Bijective Base-4 nucleotide encoding (4 nt/byte, MSB-first: 00=A,01=C,10=G,11=T)."""
    return b"".join(BYTE_TO_ACGT[b] for b in data)

def verify_compiled_gtn_container(container: bytes | bytearray | memoryview) -> Dict[str, Any]:
    """Verify the compiler's manifest/arena GTN format and its SL2-Z32 Master Seal.

    The compiler format is distinct from the legacy ARX container in
    :mod:`gtn_container`: its footer is folded IStar8 (16 bytes), Val5
    accumulator and valuation (16 bytes), and SHA-256 (32 bytes). The
    IStar8/Val5 master states cover concatenated locus payloads; SHA-256
    covers the complete pre-footer container (header, manifest, arena, pads).
    """
    def fail(reason: str) -> Dict[str, Any]:
        return {"ok": False, "status": "SEAL_TAMPER_DETECTED", "reason": reason}

    raw = bytes(container)
    if len(raw) < 128 or len(raw) % ALIGN_BYTES:
        return fail("alignment_or_size")
    if raw[:8] != GTN_MAGIC:
        return fail("magic_mismatch")

    try:
        header_len = struct.unpack_from("<Q", raw, 8)[0]
    except struct.error:
        return fail("header_length_missing")
    data_offset = 16 + header_len
    if header_len < 1 or data_offset % ALIGN_BYTES or data_offset > len(raw) - 64:
        return fail("header_alignment_or_bounds")

    pre_seal = raw[:-64]
    footer = raw[-64:]
    stored_pre_seal_sha = footer[32:64]
    calculated_pre_seal_sha = hashlib.sha256(pre_seal).digest()
    if calculated_pre_seal_sha != stored_pre_seal_sha:
        return fail("sha256_mismatch")

    manifest_raw = raw[16:data_offset]

    def reject_float(token: str) -> None:
        raise ValueError("floating-point JSON token is forbidden: " + token)

    try:
        manifest = json.loads(
            manifest_raw.decode("utf-8"),
            parse_float=reject_float,
            parse_constant=reject_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return fail("manifest_json_invalid")

    if not isinstance(manifest, dict):
        return fail("manifest_not_object")
    if manifest.get("format") != "GenomicTensor" or manifest.get("schema_version") != "1.0":
        return fail("manifest_schema_mismatch")
    if manifest.get("contains_float") is not False:
        return fail("manifest_contains_float")
    chromosomes = manifest.get("chromosomes")
    arena_bytes = manifest.get("arena_bytes")
    tensor_count = manifest.get("tensor_count")
    if not isinstance(chromosomes, list):
        return fail("chromosome_table_missing")
    if type(arena_bytes) is not int or arena_bytes < 0 or arena_bytes % ALIGN_BYTES:
        return fail("arena_size_invalid")
    if type(tensor_count) is not int or tensor_count != len(chromosomes):
        return fail("locus_count_mismatch")
    if data_offset + arena_bytes + 64 != len(raw):
        return fail("container_length_mismatch")

    arena = raw[data_offset:data_offset + arena_bytes]
    master_istar8 = IStar8State()
    master_val5 = Val5State()
    expected_offset = 0

    for index, chromosome in enumerate(chromosomes):
        if not isinstance(chromosome, dict):
            return fail("locus_entry_invalid")
        offset = chromosome.get("arena_offset")
        payload_bytes = chromosome.get("payload_bytes")
        codec_id = chromosome.get("codec_id")
        if type(offset) is not int or type(payload_bytes) is not int or type(codec_id) is not int:
            return fail("locus_coordinates_invalid")
        if offset != expected_offset or offset % ALIGN_BYTES or payload_bytes < 0:
            return fail("locus_alignment_or_order")
        if codec_id not in CODEC_NAMES or chromosome.get("codec") != CODEC_NAMES[codec_id]:
            return fail("locus_codec_mismatch")
        payload_end = offset + payload_bytes
        aligned_end = offset + ((payload_bytes + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
        if payload_end > arena_bytes or aligned_end > arena_bytes:
            return fail("locus_bounds")
        payload = arena[offset:payload_end]
        padding = arena[payload_end:aligned_end]
        if any(padding):
            return fail("locus_padding_nonzero")

        locus_istar8 = IStar8State()
        locus_val5 = Val5State()
        locus_istar8.update(payload)
        locus_val5.update(payload)
        if not locus_istar8.verify_unimodular():
            return fail(f"locus_istar8_unimodular:{index}:{chromosome.get('name')}")
        actual_val5 = locus_val5.digest_dict()
        if chromosome.get("val5_checksum") != actual_val5:
            return fail(
                f"locus_val5_mismatch:{index}:{chromosome.get('name')}:"
                f"actual={actual_val5!r}:expected={chromosome.get('val5_checksum')!r}"
            )
        actual_istar8 = locus_istar8.digest_u32()
        if chromosome.get("istar8_seal") != actual_istar8:
            return fail(
                f"locus_istar8_mismatch:{index}:{chromosome.get('name')}:"
                f"actual={actual_istar8!r}:expected={chromosome.get('istar8_seal')!r}"
            )

        master_istar8.update(payload)
        master_val5.update(payload)
        expected_offset = aligned_end

    if expected_offset != arena_bytes:
        return fail("arena_coverage_mismatch")
    if not master_istar8.verify_unimodular():
        return fail("master_istar8_unimodular")
    if master_istar8.digest_folded_u16_bytes() != footer[:16]:
        return fail("master_istar8_mismatch")
    stored_val5_acc, stored_val5_guard = struct.unpack_from("<QQ", footer, 16)
    if stored_val5_acc != master_val5.acc or stored_val5_guard != master_val5.v5_guard():
        return fail("master_val5_mismatch")

    master_istar8_u32 = master_istar8.digest_u32()
    master_val5_digest = master_val5.digest_dict()
    return {
        "ok": True,
        "status": "MASTER_SEAL_VERIFIED",
        "reason": None,
        "total_bytes": len(raw),
        "aligned_64b": True,
        "locus_count": tensor_count,
        "arena_bytes": arena_bytes,
        "val5_guard": int(stored_val5_guard),
        "container_sha256": hashlib.sha256(raw).hexdigest(),
        "pre_seal_sha256": stored_pre_seal_sha.hex(),
        "master_istar8_verified": True,
        "master_val5_verified": True,
        "locus_seals_verified": True,
        "master_istar8_u32": master_istar8_u32,
        "master_val5": master_val5_digest,
    }

