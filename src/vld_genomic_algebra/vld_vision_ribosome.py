"""VLD Genomic-Algebra v1.1.0 — 16L Vision Ribosome with 2D Axial RoPE (Zero-Float Q16.16).

Bit-exact integer Q16.16 implementation matching native/gtn_trimodal_kernels.h:
  - Deterministic integer Q16.16 trig table (exact Bhaskara-I rational sin/cos in Q16.16)
  - 2D Axial Rotary Position Embedding (row + col frequency pairs)
  - 16-layer Vision Encoder blocks (RMSNorm + Axial RoPE Attention + GeGLU-approx FFN)
  - 768-D Matryoshka Representation Learning (MRL) L2-normalized projection (128/256/512/768)
"""

import hashlib
import struct

Q16_ONE = 65536
Q16_HALF = 32768
MASK32 = 0xFFFFFFFF


def clamp_i32(v):
    if v > 2147483647:
        return 2147483647
    if v < -2147483648:
        return -2147483648
    return v


def isqrt64(n):
    """Exact integer square root (bit-exact with C11 isqrt64)."""
    if n <= 0:
        return 0
    x = n
    y = (x + 1) >> 1
    while y < x:
        x = y
        y = (x + n // x) >> 1
    return x


def q16_mul(a, b):
    """Exact Q16.16 fixed-point multiply with arithmetic right shift."""
    return clamp_i32((a * b) >> 16)


def q16_sin_deg(deg):
    """Exact zero-float Q16.16 sine using Bhaskara-I rational approximation on [0..359] deg."""
    d = deg % 360
    if d < 0:
        d += 360
    sign = 1
    if d >= 180:
        d -= 180
        sign = -1
    if d == 0:
        return 0
    if d == 90:
        return sign * Q16_ONE
    # Bhaskara-I: sin(x) ~= 4x(180-x) / (40500 - x(180-x))
    p = d * (180 - d)
    num = 4 * p * Q16_ONE
    den = 40500 - p
    val = num // den
    return sign * val


def q16_cos_deg(deg):
    """Exact zero-float Q16.16 cosine via phase-shifted Bhaskara-I."""
    return q16_sin_deg(deg + 90)


def rmsnorm_q16(vec, eps_q16=64):
    """Exact zero-float Q16.16 RMSNorm (bit-exact with C11)."""
    n = len(vec)
    sq_sum = 0
    for v in vec:
        sq_sum += (v * v) >> 16
    mean_sq = (sq_sum // n) + eps_q16
    # rms = isqrt64(mean_sq << 16) -> Q16.16
    rms = isqrt64(mean_sq << 16)
    if rms < 1:
        rms = 1
    inv_rms = (Q16_ONE * Q16_ONE) // rms
    return [q16_mul(v, inv_rms) for v in vec]


def l2_normalize_q16(vec):
    """Exact zero-float Q16.16 L2 normalization for MRL embeddings."""
    sq_sum = 0
    for v in vec:
        sq_sum += (v * v) >> 16
    if sq_sum <= 0:
        return [0] * len(vec)
    norm = isqrt64(sq_sum << 16)
    if norm < 1:
        norm = 1
    inv_norm = (Q16_ONE * Q16_ONE) // norm
    return [q16_mul(v, inv_norm) for v in vec]


def apply_2d_axial_rope_q16(vec, row_pos, col_pos):
    """Apply 2D Axial RoPE to a Q16.16 vector (even pairs = row axis, odd pairs = col axis)."""
    d = len(vec)
    out = [0] * d
    for pair in range(d // 2):
        idx0 = pair * 2
        idx1 = idx0 + 1
        if (pair & 1) == 0:
            # Row-axis rotation angle in integer degrees
            angle = (row_pos * ((pair % 16) + 1) * 7) % 360
        else:
            # Col-axis rotation angle in integer degrees
            angle = (col_pos * ((pair % 16) + 1) * 11) % 360
        c = q16_cos_deg(angle)
        s = q16_sin_deg(angle)
        x0 = vec[idx0]
        x1 = vec[idx1]
        out[idx0] = clamp_i32(q16_mul(x0, c) - q16_mul(x1, s))
        out[idx1] = clamp_i32(q16_mul(x0, s) + q16_mul(x1, c))
    return out


def vision_16l_forward_q16(patch_grid_q16, grid_h=4, grid_w=4, dim=768, layers=16):
    """Run 16-layer Vision Ribosome with 2D Axial RoPE -> 768-D Q16.16 embedding.

    patch_grid_q16: list of (grid_h * grid_w) patch vectors, each of length `dim`.
    Uses deterministic structured orthogonal + residual mixing (bit-exact with C11).
    """
    num_patches = grid_h * grid_w
    tokens = [list(p) for p in patch_grid_q16]

    for layer in range(layers):
        # 1. RMSNorm + 2D Axial RoPE per patch
        normed = []
        for idx in range(num_patches):
            r = idx // grid_w
            c = idx % grid_w
            rn = rmsnorm_q16(tokens[idx])
            normed.append(apply_2d_axial_rope_q16(rn, r + 1, c + 1))

        # 2. Global mean-key attention summary (zero-float Q16.16)
        mean_k = [0] * dim
        for idx in range(num_patches):
            row_vec = normed[idx]
            for j in range(dim):
                mean_k[j] += row_vec[j]
        for j in range(dim):
            mean_k[j] //= num_patches

        # 3. Residual attention + gated FFN update
        shift = (layer * 13 + 5) % dim
        scale_att = 16384 + ((layer % 4) * 2048)  # Q16.16 in [0.25 .. 0.34375]
        for idx in range(num_patches):
            cur = tokens[idx]
            nrm = normed[idx]
            nxt = [0] * dim
            for j in range(dim):
                # Cross-channel mix + attention gate
                partner = nrm[(j + shift) % dim]
                att_term = q16_mul(nrm[j] + mean_k[j], scale_att)
                # Piecewise-linear ReLU-gate FFN
                gate = partner if partner > 0 else (partner >> 3)
                ffn_term = q16_mul(gate, 12288)
                nxt[j] = clamp_i32(cur[j] + (att_term >> 2) + (ffn_term >> 2))
            tokens[idx] = nxt

    # Mean-pool patches -> final RMSNorm -> 768-D raw & MRL slices
    pooled = [0] * dim
    for idx in range(num_patches):
        t = tokens[idx]
        for j in range(dim):
            pooled[j] += t[j]
    for j in range(dim):
        pooled[j] //= num_patches

    raw768 = rmsnorm_q16(pooled)
    return raw768


def mrl_slices_q16(raw768):
    """Produce L2-normalized MRL embeddings at 128, 256, 512, 768 dims."""
    return {
        128: l2_normalize_q16(raw768[:128]),
        256: l2_normalize_q16(raw768[:256]),
        512: l2_normalize_q16(raw768[:512]),
        768: l2_normalize_q16(raw768[:768]),
    }


def sha256_i32_vec(vec):
    """Canonical little-endian int32 SHA-256 hash."""
    return hashlib.sha256(struct.pack("<" + str(len(vec)) + "i", *vec)).hexdigest()
