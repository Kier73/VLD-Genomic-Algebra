"""Zero-float 64-byte aligned .gtn v1.0 container, codecs, and Master Seal engine.

Implements:
  - 64-byte aligned .gtn v1.0 binary container format
  - Master Seal: (I*)^8 non-linear ARX involution seal + 5-adic valuation guard + SHA-256
  - Strict 1-bit tamper detection (SEAL_TAMPER_DETECTED)
  - Bit-exact Q16.16 zero-float codecs matching native/gtn_codecs_v2_avx2.h:
      * ABSORBED_DPLUS (codec_id=1)
      * FWHT_Q4G32 (codec_id=2): 4-bit offset-8 nibbles + int32 Q16.16 scale per 32 weights
      * FWHT_TERNARY5 (codec_id=3): 5 trits/byte base-3 packed (7 bytes/32 weights) + int32 Q16.16 scale
      * DUAL_CONSENSUS_Q4 (codec_id=4): dual Q4G32 streams (A + B) per 32 weights
      * EXACT_Q16 (codec_id=5): exact int32 Q16.16 weights
      * FWHT_Q8G32 (codec_id=6): int8 [-127..127] + int32 Q16.16 scale per 32 weights
"""

import hashlib
import struct

GTN_MAGIC = b"GTN1\x00\x00\x00\x00"
GTN_VERSION = 1
ALIGN_BYTES = 64

# Canonical uint16 (I*)^8 seal discriminator for this module's 8-round ARX involution seal (32 B).
SEAL_LANE_SCHEMA = "arx_involution_u32x8"
SEAL_SCHEMA_ID = 3  # uint16: 1=istar8_2i_u64, 2=sl2_z32_lane8, 3=arx_involution_u32x8, 4=vl_holonomy_envelope_v1

CODEC_ABSORBED_DPLUS = 1
CODEC_FWHT_Q4G32 = 2
CODEC_FWHT_TERNARY5 = 3
CODEC_DUAL_CONSENSUS_Q4 = 4
CODEC_EXACT_Q16 = 5
CODEC_FWHT_Q8G32 = 6

CODEC_NAMES = {
    CODEC_ABSORBED_DPLUS: "ABSORBED_DPLUS",
    CODEC_FWHT_Q4G32: "FWHT_Q4G32",
    CODEC_FWHT_TERNARY5: "FWHT_TERNARY5",
    CODEC_DUAL_CONSENSUS_Q4: "DUAL_CONSENSUS_Q4",
    CODEC_EXACT_Q16: "EXACT_Q16",
    CODEC_FWHT_Q8G32: "FWHT_Q8G32",
}

CODEC_IDS = {v: k for k, v in CODEC_NAMES.items()}

MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF
POW5_13 = 1220703125  # 5^13

# Build 2 KB L1 LUT equivalent for FWHT_TERNARY5 unpacking (256 x 5 trits in {-1, 0, +1})
TERNARY5_LUT = []
for _b in range(256):
    _v = _b if _b < 243 else 0
    _trits = []
    for _ in range(5):
        _trits.append((_v % 3) - 1)
        _v //= 3
    TERNARY5_LUT.append(tuple(_trits))


def align64(n):
    return (n + 63) & ~63


def clamp_i16(v):
    if v > 32767:
        return 32767
    if v < -32768:
        return -32768
    return v


def clamp_i32(v):
    if v > 2147483647:
        return 2147483647
    if v < -2147483648:
        return -2147483648
    return v


def rotl32(x, r):
    return ((x << r) & MASK32) | ((x & MASK32) >> (32 - r))


def compute_istar8_seal(data):
    """Compute 8x uint32 Master Seal via 8-round (I*)^8 non-linear ARX involution."""
    state = [
        0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
        0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
    ]
    n = len(data)
    padded = data + b"\x80" + (b"\x00" * ((32 - ((n + 1) % 32)) % 32))
    for off in range(0, len(padded), 32):
        words = struct.unpack_from("<8I", padded, off)
        for i in range(8):
            state[i] = (state[i] ^ words[i]) & MASK32
        for r in range(8):
            for i in range(8):
                a = state[i]
                b = state[(i + 1) & 7]
                c = state[(i + 3) & 7]
                mix = (a + rotl32(b ^ 0x9E3779B9, ((r + i) % 27) + 1)) & MASK32
                state[i] = (mix ^ rotl32(c, ((2 * r + i) % 23) + 3)) & MASK32
    return state


def compute_val5_guard(data):
    """Compute 5-adic polynomial guard modulo 5^13 over byte stream."""
    acc = 1
    base = 257
    for b in data:
        acc = (acc * base + b + 1) % POW5_13
    return acc


def xorshift32_stream(seed, count):
    """Deterministic zero-float PRNG for synthetic EG2 weight synthesis."""
    x = seed & MASK32
    if x == 0:
        x = 0x9E3779B9
    out = []
    for _ in range(count):
        x ^= (x << 13) & MASK32
        x ^= (x >> 17) & MASK32
        x ^= (x << 5) & MASK32
        # Signed Q16.16 in [-32768, 32767]
        val = (x & 0xFFFF) - 32768
        out.append(val)
    return out


def quantize_row_q8g32(row_q16):
    """Quantize a row (len K, multiple of 32) to FWHT_Q8G32 wire format."""
    k = len(row_q16)
    groups = k // 32
    buf = bytearray()
    for g in range(groups):
        chunk = row_q16[g * 32:(g + 1) * 32]
        max_abs = 0
        for v in chunk:
            av = -v if v < 0 else v
            if av > max_abs:
                max_abs = av
        scale = max_abs // 127
        if scale < 1:
            scale = 1
        buf.extend(struct.pack("<i", scale))
        for v in chunk:
            if v >= 0:
                q = (v + (scale // 2)) // scale
            else:
                q = -((-v + (scale // 2)) // scale)
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            buf.append(q & 0xFF)
    return bytes(buf)


def quantize_row_q4g32(row_q16):
    """Quantize a row (len K, multiple of 32) to FWHT_Q4G32 wire format.
    Each group of 32: int32 scale_q16 (4B) + 16 packed bytes (low nibble = even idx, high = odd idx, offset +8).
    """
    k = len(row_q16)
    groups = k // 32
    buf = bytearray()
    for g in range(groups):
        chunk = row_q16[g * 32:(g + 1) * 32]
        max_abs = 0
        for v in chunk:
            av = -v if v < 0 else v
            if av > max_abs:
                max_abs = av
        scale = max_abs // 7
        if scale < 1:
            scale = 1
        buf.extend(struct.pack("<i", scale))
        qs = []
        for v in chunk:
            if v >= 0:
                q = (v + (scale // 2)) // scale
            else:
                q = -((-v + (scale // 2)) // scale)
            if q > 7:
                q = 7
            elif q < -8:
                q = -8
            qs.append(q + 8)
        for j in range(0, 32, 2):
            buf.append((qs[j] & 0x0F) | ((qs[j + 1] & 0x0F) << 4))
    return bytes(buf)


def quantize_row_dual_q4(row_q16):
    """Quantize a row (len K, multiple of 32) to DUAL_CONSENSUS_Q4 wire format.
    Stream A = coarse Q4G32, Stream B = residual Q4G32; interleaved per group:
    40 bytes/group = [scale_a(4B), nibbles_a(16B), scale_b(4B), nibbles_b(16B)].
    """
    k = len(row_q16)
    groups = k // 32
    buf = bytearray()
    for g in range(groups):
        chunk = row_q16[g * 32:(g + 1) * 32]
        max_a = 0
        for v in chunk:
            av = -v if v < 0 else v
            if av > max_a:
                max_a = av
        scale_a = max_a // 7
        if scale_a < 1:
            scale_a = 1
        qa = []
        res = []
        for v in chunk:
            if v >= 0:
                q = (v + (scale_a // 2)) // scale_a
            else:
                q = -((-v + (scale_a // 2)) // scale_a)
            if q > 7:
                q = 7
            elif q < -8:
                q = -8
            qa.append(q + 8)
            res.append(v - q * scale_a)

        max_b = 0
        for v in res:
            av = -v if v < 0 else v
            if av > max_b:
                max_b = av
        scale_b = max_b // 7
        if scale_b < 1:
            scale_b = 1
        qb = []
        for v in res:
            if v >= 0:
                q = (v + (scale_b // 2)) // scale_b
            else:
                q = -((-v + (scale_b // 2)) // scale_b)
            if q > 7:
                q = 7
            elif q < -8:
                q = -8
            qb.append(q + 8)

        buf.extend(struct.pack("<i", scale_a))
        for j in range(0, 32, 2):
            buf.append((qa[j] & 0x0F) | ((qa[j + 1] & 0x0F) << 4))
        buf.extend(struct.pack("<i", scale_b))
        for j in range(0, 32, 2):
            buf.append((qb[j] & 0x0F) | ((qb[j + 1] & 0x0F) << 4))
    return bytes(buf)


def quantize_row_ternary5(row_q16):
    """Quantize a row (len K, multiple of 32) to FWHT_TERNARY5 wire format.
    Each group of 32: int32 scale_q16 (4B) + 7 packed base-3 bytes (5 trits/byte, last byte uses 2 trits).
    """
    k = len(row_q16)
    groups = k // 32
    buf = bytearray()
    for g in range(groups):
        chunk = row_q16[g * 32:(g + 1) * 32]
        sum_abs = 0
        for v in chunk:
            sum_abs += (-v if v < 0 else v)
        mean_abs = sum_abs // 32
        thresh = (mean_abs * 7) // 10
        scale = mean_abs if mean_abs >= 1 else 1
        trits = []
        for v in chunk:
            if v > thresh:
                trits.append(1)
            elif v < -thresh:
                trits.append(-1)
            else:
                trits.append(0)
        buf.extend(struct.pack("<i", scale))
        for b_idx in range(7):
            base_idx = b_idx * 5
            packed = 0
            p3 = 1
            for t_i in range(5):
                idx = base_idx + t_i
                t_val = trits[idx] if idx < 32 else 0
                packed += (t_val + 1) * p3
                p3 *= 3
            buf.append(packed)
    return bytes(buf)


def encode_matrix_locus(matrix_rows_q16, codec_id):
    """Encode a 2D Q16.16 matrix (M x K) into canonical wire payload bytes."""
    if codec_id == CODEC_ABSORBED_DPLUS:
        return b""
    buf = bytearray()
    if codec_id == CODEC_EXACT_Q16:
        for row in matrix_rows_q16:
            buf.extend(struct.pack("<" + str(len(row)) + "i", *row))
        return bytes(buf)
    if codec_id == CODEC_FWHT_Q8G32:
        for row in matrix_rows_q16:
            buf.extend(quantize_row_q8g32(row))
        return bytes(buf)
    if codec_id == CODEC_FWHT_Q4G32:
        for row in matrix_rows_q16:
            buf.extend(quantize_row_q4g32(row))
        return bytes(buf)
    if codec_id == CODEC_DUAL_CONSENSUS_Q4:
        for row in matrix_rows_q16:
            buf.extend(quantize_row_dual_q4(row))
        return bytes(buf)
    if codec_id == CODEC_FWHT_TERNARY5:
        for row in matrix_rows_q16:
            buf.extend(quantize_row_ternary5(row))
        return bytes(buf)
    raise ValueError("Unsupported codec_id: " + str(codec_id))


def gemv_locus_ref_q16(payload, codec_id, rows, cols, x_q16):
    """Bit-exact Python Q16.16 reference GEMV matching native/gtn_codecs_v2_avx2.h."""
    x16 = [clamp_i16(v >> 4) for v in x_q16]
    groups = cols // 32
    out = [0] * rows

    if codec_id == CODEC_FWHT_Q8G32:
        row_stride = groups * 36
        for m in range(rows):
            base = m * row_stride
            acc = 0
            for g in range(groups):
                goff = base + g * 36
                scale = struct.unpack_from("<i", payload, goff)[0]
                gdot = 0
                xbase = g * 32
                for i in range(32):
                    w = payload[goff + 4 + i]
                    if w >= 128:
                        w -= 256
                    gdot += w * x16[xbase + i]
                acc += gdot * scale
            out[m] = clamp_i32(acc >> 12)
        return out

    if codec_id == CODEC_FWHT_Q4G32:
        row_stride = groups * 20
        for m in range(rows):
            base = m * row_stride
            acc = 0
            for g in range(groups):
                goff = base + g * 20
                scale = struct.unpack_from("<i", payload, goff)[0]
                gdot = 0
                xbase = g * 32
                for j in range(16):
                    pb = payload[goff + 4 + j]
                    w0 = (pb & 0x0F) - 8
                    w1 = ((pb >> 4) & 0x0F) - 8
                    gdot += w0 * x16[xbase + j * 2] + w1 * x16[xbase + j * 2 + 1]
                acc += gdot * scale
            out[m] = clamp_i32(acc >> 12)
        return out

    if codec_id == CODEC_DUAL_CONSENSUS_Q4:
        row_stride = groups * 40
        for m in range(rows):
            base = m * row_stride
            acc = 0
            for g in range(groups):
                goff = base + g * 40
                scale_a = struct.unpack_from("<i", payload, goff)[0]
                scale_b = struct.unpack_from("<i", payload, goff + 20)[0]
                dot_a = 0
                dot_b = 0
                xbase = g * 32
                for j in range(16):
                    pa = payload[goff + 4 + j]
                    wa0 = (pa & 0x0F) - 8
                    wa1 = ((pa >> 4) & 0x0F) - 8
                    dot_a += wa0 * x16[xbase + j * 2] + wa1 * x16[xbase + j * 2 + 1]
                    pb = payload[goff + 24 + j]
                    wb0 = (pb & 0x0F) - 8
                    wb1 = ((pb >> 4) & 0x0F) - 8
                    dot_b += wb0 * x16[xbase + j * 2] + wb1 * x16[xbase + j * 2 + 1]
                acc += dot_a * scale_a + dot_b * scale_b
            out[m] = clamp_i32(acc >> 12)
        return out

    if codec_id == CODEC_FWHT_TERNARY5:
        row_stride = groups * 11
        for m in range(rows):
            base = m * row_stride
            acc = 0
            for g in range(groups):
                goff = base + g * 11
                scale = struct.unpack_from("<i", payload, goff)[0]
                gdot = 0
                xbase = g * 32
                idx = 0
                for b_idx in range(7):
                    trits = TERNARY5_LUT[payload[goff + 4 + b_idx]]
                    limit = 5 if b_idx < 6 else 2
                    for t_i in range(limit):
                        gdot += trits[t_i] * x16[xbase + idx]
                        idx += 1
                acc += gdot * scale
            out[m] = clamp_i32(acc >> 12)
        return out

    if codec_id == CODEC_EXACT_Q16:
        row_stride = cols * 4
        for m in range(rows):
            row_vals = struct.unpack_from("<" + str(cols) + "i", payload, m * row_stride)
            acc = 0
            for j in range(cols):
                acc += row_vals[j] * x16[j]
            out[m] = clamp_i32(acc >> 12)
        return out

    return out


def pack_gtn_container(loci):
    """Pack a list of locus dicts into a 64-byte aligned .gtn v1.0 container with Master Seal.

    Each locus dict: {"name": str, "codec_id": int, "rows": int, "cols": int, "payload": bytes}.
    """
    locus_count = len(loci)
    header_bytes = 64
    toc_offset = 64
    toc_bytes = locus_count * 64
    data_offset = align64(toc_offset + toc_bytes)

    cur_off = data_offset
    toc_entries = []
    payload_blocks = []
    for loc in loci:
        payload = loc["payload"]
        aligned_len = align64(len(payload))
        pad = b"\x00" * (aligned_len - len(payload))
        crc = compute_val5_guard(payload) & MASK32
        name_bytes = loc["name"].encode("utf-8")[:31]
        name_padded = name_bytes + b"\x00" * (32 - len(name_bytes))
        toc_entries.append(struct.pack(
            "<32sIIIQQI",
            name_padded,
            loc["codec_id"],
            loc["rows"],
            loc["cols"],
            cur_off,
            len(payload),
            crc,
        ))
        payload_blocks.append(payload + pad)
        cur_off += aligned_len

    body_without_seal_len = cur_off
    total_bytes = body_without_seal_len + 64  # 64-byte Master Seal footer

    # Assemble body with placeholder val5_guard=0 first to compute val5_guard over TOC+payload
    toc_and_data = b"".join(toc_entries) + (b"\x00" * (data_offset - (toc_offset + toc_bytes))) + b"".join(payload_blocks)
    val5_guard = compute_val5_guard(toc_and_data)

    header = struct.pack(
        "<8sIIIIQQQQQ",
        GTN_MAGIC,
        GTN_VERSION,
        0,
        locus_count,
        header_bytes,
        toc_offset,
        data_offset,
        total_bytes,
        val5_guard,
        0,
    )
    assert len(header) == 64

    pre_seal = header + toc_and_data
    assert len(pre_seal) == body_without_seal_len
    assert (len(pre_seal) % 64) == 0

    istar8 = compute_istar8_seal(pre_seal)
    sha256_bytes = hashlib.sha256(pre_seal).digest()
    footer = struct.pack("<8I", *istar8) + sha256_bytes
    assert len(footer) == 64

    container = pre_seal + footer
    assert (len(container) % 64) == 0
    return container


def verify_and_unpack_gtn(container_bytes):
    """Verify 64-byte alignment + Master Seal ((I*)^8 + 5-adic + SHA-256) and unpack loci."""
    n = len(container_bytes)
    if n < 128 or (n % 64) != 0:
        return {"ok": False, "status": "SEAL_TAMPER_DETECTED", "reason": "alignment_or_size"}

    pre_seal = container_bytes[:-64]
    footer = container_bytes[-64:]
    stored_istar8 = list(struct.unpack_from("<8I", footer, 0))
    stored_sha256 = footer[32:64]

    calc_sha256 = hashlib.sha256(pre_seal).digest()
    if calc_sha256 != stored_sha256:
        return {"ok": False, "status": "SEAL_TAMPER_DETECTED", "reason": "sha256_mismatch"}

    calc_istar8 = compute_istar8_seal(pre_seal)
    if calc_istar8 != stored_istar8:
        return {"ok": False, "status": "SEAL_TAMPER_DETECTED", "reason": "istar8_mismatch"}

    magic, version, flags, locus_count, header_bytes, toc_offset, data_offset, total_bytes, val5_guard, _res = (
        struct.unpack_from("<8sIIIIQQQQQ", pre_seal, 0)
    )
    if magic != GTN_MAGIC or version != GTN_VERSION or total_bytes != n:
        return {"ok": False, "status": "SEAL_TAMPER_DETECTED", "reason": "header_mismatch"}

    calc_val5 = compute_val5_guard(pre_seal[64:])
    if calc_val5 != val5_guard:
        return {"ok": False, "status": "SEAL_TAMPER_DETECTED", "reason": "val5_mismatch"}

    loci = []
    for i in range(locus_count):
        off = toc_offset + i * 64
        name_raw, codec_id, rows, cols, pay_off, pay_len, crc = struct.unpack_from("<32sIIIQQI", pre_seal, off)
        if (pay_off % 64) != 0 or pay_off + pay_len > len(pre_seal):
            return {"ok": False, "status": "SEAL_TAMPER_DETECTED", "reason": "locus_alignment"}
        payload = pre_seal[pay_off:pay_off + pay_len]
        if (compute_val5_guard(payload) & MASK32) != crc:
            return {"ok": False, "status": "SEAL_TAMPER_DETECTED", "reason": "locus_crc_mismatch"}
        loci.append({
            "name": name_raw.split(b"\x00", 1)[0].decode("utf-8"),
            "codec_id": codec_id,
            "codec": CODEC_NAMES.get(codec_id, "UNKNOWN"),
            "rows": rows,
            "cols": cols,
            "payload_offset": pay_off,
            "payload_bytes": pay_len,
            "payload": payload,
        })

    return {
        "ok": True,
        "status": "MASTER_SEAL_VERIFIED",
        "total_bytes": n,
        "aligned_64b": (n % 64) == 0,
        "locus_count": locus_count,
        "val5_guard": val5_guard,
        "istar8_seal_hex": [hex(w) for w in stored_istar8],
        "container_sha256": hashlib.sha256(container_bytes).hexdigest(),
        "pre_seal_sha256": stored_sha256.hex(),
        "loci": loci,
    }
