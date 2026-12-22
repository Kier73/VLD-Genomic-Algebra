"""Unit and integration tests for VLD Genomic-Algebra."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from vld_genomic_algebra.compiler import compile_safetensors_to_gtn
from vld_genomic_algebra.integrity import (
    IStar8State,
    Val5State,
    bytes_to_acgt,
)
from vld_genomic_algebra.luts import load_integer_luts
from vld_genomic_algebra.ribosome import (
    _apply_rope_q16,
    _div_round_nearest,
    _exp_neg_q16,
    _fwht_int32_vec,
    _gelu_tanh_q16_vec,
    _ifwht_int32_vec,
    _isqrt64,
    _q16_mul,
    _rademacher_signs_int32,
    _rmsnorm_q16_vec,
    bench_gtn,
    tamper_test_gtn,
    verify_gtn,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = arr.astype("<f4", copy=False).view(np.uint32)
    rounding = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + rounding) >> 16).astype("<u2").tobytes()


def _write_synthetic_safetensors(path: Path) -> None:
    rng = np.random.default_rng(20261213)
    specs = [
        # 0-D scalar (audio clipped-linear bound)
        ("audio_tower.layers.0.feed_forward1.ffw_layer_1.input_max", "BF16", np.array(12.8125, dtype=np.float32)),
        # 1-D layer_scalar & norms
        ("language_model.layers.0.layer_scalar", "BF16", np.array([0.390625], dtype=np.float32)),
        ("language_model.layers.0.input_layernorm.weight", "BF16", rng.uniform(0.5, 5.0, size=(512,)).astype(np.float32)),
        # 3-D small conv kernel
        ("audio_tower.layers.0.lconv1d.depthwise_conv1d.weight", "BF16", rng.normal(0.0, 0.05, size=(16, 1, 5)).astype(np.float32)),
        # Embed tokens with collinear soft token
        ("language_model.embed_tokens.weight", "BF16", rng.normal(0.0, 0.044, size=(64, 512)).astype(np.float32)),
        # Sliding & full attention
        ("language_model.layers.0.self_attn.q_proj.weight", "BF16", rng.normal(0.0, 0.038, size=(1024, 512)).astype(np.float32)),
        ("language_model.layers.5.self_attn.q_proj.weight", "BF16", rng.normal(0.0, 0.036, size=(2048, 512)).astype(np.float32)),
        # FFN
        ("language_model.layers.0.mlp.gate_proj.weight", "BF16", rng.normal(0.0, 0.032, size=(512, 512)).astype(np.float32)),
        # Final norm + embedding_projection (Theorem D+ pair)
        ("language_model.norm.weight", "BF16", rng.uniform(1.0, 16.0, size=(512,)).astype(np.float32)),
        ("language_model.embedding_projection.weight", "BF16", rng.normal(0.0, 0.8, size=(768, 512)).astype(np.float32)),
    ]
    # Make token 10 collinear with token 0 (<pad>)
    emb = specs[4][2]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    emb[10] = emb[0] + rng.normal(0.0, 0.002, size=(512,)).astype(np.float32)
    emb[10] /= np.linalg.norm(emb[10])

    header = {"__metadata__": {"format": "pt"}}
    chunks = []
    off = 0
    for name, dtype, arr in specs:
        raw = _f32_to_bf16_bytes(arr)
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [off, off + len(raw)],
        }
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.writelines(chunks)


def test_zero_float_ast_purity_of_runtime_modules():
    """Verify ribosome.py, integrity.py, and gtn_delta_adapter.py contain ZERO floating-point AST nodes or float ops."""
    for mod_name in ("ribosome.py", "integrity.py", "gtn_delta_adapter.py"):
        src = (REPO_ROOT / "src" / "vld_genomic_algebra" / mod_name).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=mod_name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                pytest.fail(f"{mod_name}:{node.lineno} contains float literal {node.value!r}")
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                pytest.fail(f"{mod_name}:{node.lineno} contains true float division `/`")
            if isinstance(node, ast.Name) and node.id in ("float", "float16", "float32", "float64"):
                pytest.fail(f"{mod_name}:{node.lineno} references float symbol {node.id!r}")
            if isinstance(node, ast.Attribute) and node.attr in (
                "float", "float16", "float32", "float64", "sin", "cos", "exp", "tanh", "sqrt"
            ):
                pytest.fail(f"{mod_name}:{node.lineno} references float attribute {node.attr!r}")


def test_istar8_unimodularity_and_val5():
    st = IStar8State()
    v5 = Val5State()
    data = bytes(range(256)) * 3
    st.update(data)
    v5.update(data)
    assert st.verify_unimodular()
    assert len(st.digest_u32()) == 8
    assert len(st.digest_folded_u16_bytes()) == 16
    assert 0 <= v5.acc < 5**12
    assert 0 <= v5.v5_guard() <= 12
    # Non-commutativity check
    st_rev = IStar8State()
    st_rev.update(data[::-1])
    assert st.digest_u32() != st_rev.digest_u32()
    # Base-4 bijection check
    acgt = bytes_to_acgt(b"\x00\x55\xAA\xFF")
    assert acgt == b"AAAACCCCGGGGTTTT"


def test_fwht256_involutory_and_integer_primitives():
    signs = _rademacher_signs_int32(256, np.uint32(0x5A17D001))
    rng = np.random.default_rng(7)
    x = rng.integers(-65536, 65536, size=256, dtype=np.int32)
    xh = _fwht_int32_vec(x, 256, signs)
    xr = _ifwht_int32_vec(xh, 256, signs)
    # 4 stages of >> 1 in each direction yields at most ~16 LSB truncation diff (<= 2.5e-4 in Q16.16)
    assert int(np.max(np.abs(x.astype(np.int64) - xr.astype(np.int64)))) <= 16

    for val in (0, 1, 2, 15, 16, 65536, 10**12, (1 << 60) - 1):
        assert int(_isqrt64(np.uint64(val))) == math.isqrt(val)

    assert int(_div_round_nearest(np.int64(7), np.int64(2))) == 4
    assert int(_div_round_nearest(np.int64(-7), np.int64(2))) == -4
    assert int(_q16_mul(np.int32(65536), np.int32(32768))) == 32768


def test_integer_luts_accuracy():
    luts = load_integer_luts()
    # GELU_tanh accuracy check
    xs = np.linspace(-6.0, 6.0, 200)
    xs_q16 = np.rint(xs * 65536.0).astype(np.int32)
    ys_q16 = _gelu_tanh_q16_vec(xs_q16, luts["gelu_lut"])
    ys_ref = 0.5 * xs * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (xs + 0.044715 * xs**3)))
    assert float(np.max(np.abs(ys_q16 / 65536.0 - ys_ref))) < 1e-4

    # exp(-t) accuracy check
    for t in np.linspace(0.0, 11.5, 100):
        d = np.int64(-round(t * 65536.0))
        got = int(_exp_neg_q16(d, luts["exp_neg_lut"])) / 65536.0
        assert abs(got - math.exp(-t)) < 1e-4

    # RMSNorm accuracy check
    rng = np.random.default_rng(42)
    v = rng.normal(0.0, 1.5, size=512).astype(np.float64)
    w = rng.uniform(0.2, 8.0, size=512).astype(np.float64)
    v_q16 = np.rint(v * 65536.0).astype(np.int32)
    w_q16 = np.rint(w * 65536.0).astype(np.int32)
    out_q16 = _rmsnorm_q16_vec(v_q16, w_q16, True, np.int64(4295))
    ref = (v / math.sqrt(float(np.mean(v**2)) + 1e-6)) * w
    assert float(np.max(np.abs(out_q16 / 65536.0 - ref))) < 5e-4

    # RoPE accuracy check (position 17, head_dim=256, theta=10000)
    xh = rng.normal(0.0, 1.0, size=(4, 2, 256)).astype(np.float64)
    xh_q16 = np.rint(xh * 65536.0).astype(np.int32)
    rot_q16 = _apply_rope_q16(xh_q16, luts["inv_freq_sliding_q40"], luts["cos_turn_lut"])
    inv_f = 1.0 / (10000.0 ** (np.arange(0, 256, 2) / 256.0))
    for pos in range(4):
        ang = pos * inv_f
        c, s = np.cos(ang), np.sin(ang)
        x1, x2 = xh[pos, :, :128], xh[pos, :, 128:]
        r1 = x1 * c - x2 * s
        r2 = x2 * c + x1 * s
        ref_r = np.concatenate([r1, r2], axis=-1)
        assert float(np.max(np.abs(rot_q16[pos] / 65536.0 - ref_r))) < 2e-4


@pytest.mark.parametrize("profile", ["hybrid_v1", "q4_all", "q8_high"])
def test_compile_verify_tamper_and_dual_audit(tmp_path: Path, profile: str):
    st_path = tmp_path / "syn_eg2.safetensors"
    gtn_path = tmp_path / f"syn_eg2_{profile}.gtn"
    rec_path = tmp_path / f"syn_eg2_{profile}_receipt.json"
    _write_synthetic_safetensors(st_path)

    rec = compile_safetensors_to_gtn(
        input_path=st_path,
        output_path=gtn_path,
        profile=profile,
        scope="all",
        receipt_path=rec_path,
    )
    assert rec["contains_float"] is False
    assert rec["total_tensors"] == 10
    assert rec["absorbed_norms"] == {
        "language_model.norm.weight": "language_model.embedding_projection.weight"
    }
    assert "EXACT_Q16" in rec["codec_summary"]
    assert rec["codec_summary"]["EXACT_Q16"]["tensor_count"] == 4
    assert len(rec["contravariant_ref_candidates"]) >= 1

    # Verify container
    ver = verify_gtn(gtn_path, check_loci=True)
    assert ver["passed"] is True
    assert ver["loci_count"] == 10

    # Tamper test: 100% 1-bit flip refusal
    tam = tamper_test_gtn(gtn_path, max_loci=0)
    assert tam["passed"] is True
    assert tam["detected"] == tam["trials"]
    assert tam["detection_rate_ppm"] == 1_000_000

    # Parity benchmark
    bn = bench_gtn(gtn_path)
    assert bn["loci_evaluated"] == 9  # 10 total - 1 ABSORBED_DPLUS
    assert len(bn["parity_sha256"]) == 64

    # Dual zero-float receipt auditors (Python + Node.js)
    p_py = subprocess.run(
        [sys.executable, str(REPO_ROOT / "verifiers" / "audit_receipts.py"), str(rec_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[AUDIT PASS]" in p_py.stdout
    p_js = subprocess.run(
        ["node", str(REPO_ROOT / "verifiers" / "audit_receipts.mjs"), str(rec_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[AUDIT PASS]" in p_js.stdout


def test_pack_custom_polyploid_gtnd_zero_forgetting_and_sheaf_h1_refusal():
    from vld_genomic_algebra.gtn_delta_adapter import (
        apply_grafted_adapter_q16,
        pack_polyploid_gtnd_adapter,
        verify_and_graft_gtnd,
    )

    base_sha = "a1" * 32
    d0 = [0] * 64
    d0[0:32] = [16384 + i * 17 for i in range(32)]
    d1 = [0] * 64
    d1[32:64] = [-(16384 + i * 19) for i in range(32)]

    packed = pack_polyploid_gtnd_adapter(
        base_sha,
        [
            {"domain": "skill_alpha", "slice_start": 0, "slice_len": 32, "delta_vec": d0},
            {"domain": "skill_beta", "slice_start": 32, "slice_len": 32, "delta_vec": d1},
        ],
        dim=64,
        rank=8,
    )
    assert packed["ok"] is True
    assert packed["aligned_64b"] is True
    assert packed["sheaf_h1_ppm"] == 0

    grafted = verify_and_graft_gtnd(packed["gtnd_bytes"], base_sha)
    assert grafted["ok"] is True
    assert grafted["num_domains"] == 2
    assert grafted["sheaf_h1_ppm"] == 0

    # Zero forgetting on base query (None -> bit-identical) and disjoint domain slices
    base_vec = [1000 * (i + 1) for i in range(64)]
    assert apply_grafted_adapter_q16(base_vec, grafted, None) == base_vec
    out_a = apply_grafted_adapter_q16(base_vec, grafted, "skill_alpha")
    assert out_a[32:64] == base_vec[32:64]
    assert out_a[0:32] != base_vec[0:32]

    # Wrong base binding refused
    assert verify_and_graft_gtnd(packed["gtnd_bytes"], "b2" * 32)["status"] == "BASE_BINDING_MISMATCH_REFUSED"

    # Single-bit tamper refused
    tampered = bytearray(packed["gtnd_bytes"])
    tampered[80] ^= 0x01
    assert verify_and_graft_gtnd(bytes(tampered), base_sha)["status"] == "GTND_SEAL_TAMPER_DETECTED"

    # Non-orthogonal overlapping injection refused by Sheaf H^1 gate
    bad = pack_polyploid_gtnd_adapter(
        base_sha,
        [
            {"domain": "skill_alpha", "slice_start": 0, "slice_len": 32, "delta_vec": d0},
            {"domain": "conflict", "slice_start": 0, "slice_len": 32, "delta_vec": d0},
        ],
        dim=64,
        rank=8,
    )
    assert bad["ok"] is False
    assert bad["status"] == "SHEAF_H1_OBSTRUCTION_REFUSED"

    # Support leak outside active slice refused fail-closed
    leaky = list(d0)
    leaky[40] = 999
    leak_res = pack_polyploid_gtnd_adapter(
        base_sha,
        [{"domain": "leaky", "slice_start": 0, "slice_len": 32, "delta_vec": leaky}],
        dim=64,
        rank=8,
    )
    assert leak_res["ok"] is False
    assert leak_res["status"] == "DOMAIN_SUPPORT_LEAK_REFUSED"

    # Adversarial fail-closed guards: long domain name (>31B truncation collision), float delta, non-hex base, int32 overflow, negative contradiction_ppm
    long_a = {"domain": "prefix_that_is_31_bytes_long_00_A", "slice_start": 0, "slice_len": 32, "delta_vec": d0}
    res_long = pack_polyploid_gtnd_adapter(base_sha, [long_a], dim=64, rank=8)
    assert res_long["ok"] is False and res_long["status"] == "DOMAIN_NAME_TOO_LONG_REFUSED"

    nul_name = {"domain": "bad\x00name", "slice_start": 0, "slice_len": 32, "delta_vec": d0}
    res_nul = pack_polyploid_gtnd_adapter(base_sha, [nul_name], dim=64, rank=8)
    assert res_nul["ok"] is False and res_nul["status"] == "DOMAIN_NAME_INVALID_REFUSED"

    flt_vec = list(d0)
    flt_vec[0] = 1.5
    res_flt = pack_polyploid_gtnd_adapter(base_sha, [{"domain": "flt", "slice_start": 0, "slice_len": 32, "delta_vec": flt_vec}], dim=64, rank=8)
    assert res_flt["ok"] is False and res_flt["status"] == "DOMAIN_VALUE_TYPE_OR_RANGE_REFUSED"

    ovf_vec = list(d0)
    ovf_vec[0] = 1 << 35
    res_ovf = pack_polyploid_gtnd_adapter(base_sha, [{"domain": "ovf", "slice_start": 0, "slice_len": 32, "delta_vec": ovf_vec}], dim=64, rank=8)
    assert res_ovf["ok"] is False and res_ovf["status"] == "DOMAIN_VALUE_TYPE_OR_RANGE_REFUSED"

    res_hex = pack_polyploid_gtnd_adapter("not-valid-hex", [{"domain": "ok", "slice_start": 0, "slice_len": 32, "delta_vec": d0}], dim=64, rank=8)
    assert res_hex["ok"] is False and res_hex["status"] == "BASE_DIGEST_INVALID_REFUSED"

    res_neg_c = pack_polyploid_gtnd_adapter(base_sha, [{"domain": "ok", "slice_start": 0, "slice_len": 32, "delta_vec": d0, "contradiction_ppm": -1}], dim=64, rank=8)
    assert res_neg_c["ok"] is False and res_neg_c["status"] == "DOMAIN_VALUE_TYPE_OR_RANGE_REFUSED"

    # Crafted valid-seal adversarial .gtnd containers must fail closed in verify_and_graft_gtnd
    from vld_genomic_algebra.gtn_container import (
        align64,
        compute_istar8_seal,
        compute_val5_guard,
    )
    from vld_genomic_algebra.gtn_delta_adapter import GTND_MAGIC, GTND_VERSION

    base_bytes = bytes.fromhex(base_sha)

    def _seal(num_domains: int, dim: int, padded_payload: bytes) -> bytes:
        val5 = compute_val5_guard(padded_payload)
        hdr = struct.pack("<8sIIII32sQ", GTND_MAGIC, GTND_VERSION, num_domains, 8, dim, base_bytes, val5)
        pre = hdr + padded_payload
        footer = struct.pack("<8I", *compute_istar8_seal(pre)) + hashlib.sha256(pre).digest()
        return pre + footer

    # Empty domain count (num_domains == 0) refused
    empty_res = verify_and_graft_gtnd(_seal(0, 64, b"\x00" * 64), base_sha)
    assert empty_res["ok"] is False and empty_res["status"] == "GTND_HEADER_INVALID"

    # Duplicate domain names on disjoint slices refused (prevents silent shadowing in apply_grafted_adapter_q16)
    dup_pay = bytearray()
    for s_start in (0, 4):
        name_p = b"dup_dom" + b"\x00" * 25
        dup_pay.extend(struct.pack("<32sIIII", name_p, 0, 8, s_start, 4))
        dup_pay.extend(struct.pack("<4i", 1000, -1000, 2000, -2000))
    dup_padded = bytes(dup_pay) + b"\x00" * (align64(len(dup_pay)) - len(dup_pay))
    dup_res = verify_and_graft_gtnd(_seal(2, 16, dup_padded), base_sha)
    assert dup_res["ok"] is False and dup_res["status"] == "GTND_DUPLICATE_DOMAIN_REFUSED"

    # Non-zero trailing padding bytes beyond unpacked records refused (48 + 3*4 = 60 B -> 4 B pad)
    one_pay = bytearray()
    one_pay.extend(struct.pack("<32sIIII", b"clean_dom" + b"\x00" * 23, 0, 8, 0, 3))
    one_pay.extend(struct.pack("<3i", 1000, -1000, 2000))
    pad_len = align64(len(one_pay)) - len(one_pay)
    assert pad_len == 4
    dirty_padded = bytes(one_pay) + b"\x00" * (pad_len - 1) + b"\x01"
    dirty_res = verify_and_graft_gtnd(_seal(1, 16, dirty_padded), base_sha)
    assert dirty_res["ok"] is False and dirty_res["status"] == "GTND_PAYLOAD_CORRUPT_REFUSED"


def test_repo_manifest_sha256_and_file_integrity():
    """Verify MANIFEST.json zero-float purity, domain-separated manifest_sha256, and all file hashes."""
    mf = REPO_ROOT / "MANIFEST.json"
    raw_mf = mf.read_text(encoding="utf-8")
    float_re = re.compile(
        r'(?:"(?:\\.|[^"\\])*")|(?P<bad>-0(?=[,\s\}\]]|$)|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+|[eE][+-]?[0-9]+)|\bNaN\b|\bInfinity\b)'
    )
    for m in float_re.finditer(raw_mf):
        assert m.group("bad") is None, f"Float token in MANIFEST.json: {m.group('bad')!r}"
    data = json.loads(raw_mf)
    assert data["contains_float"] is False
    core = {k: v for k, v in data.items() if k != "manifest_sha256"}
    canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    expected_sha = hashlib.sha256(data["schema"].encode("ascii") + b"\x00" + canon.encode("ascii")).hexdigest()
    assert data["manifest_sha256"] == expected_sha
    assert data["file_count"] == len(data["files"])
    total_bytes = 0
    max_bytes = 0
    for entry in data["files"]:
        fp = REPO_ROOT / entry["path"]
        assert fp.is_file(), f"Missing manifest file: {entry['path']}"
        raw = fp.read_bytes()
        assert len(raw) == entry["bytes"], f"Byte-size drift on {entry['path']}"
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"], f"SHA-256 drift on {entry['path']}"
        total_bytes += len(raw)
        max_bytes = max(max_bytes, len(raw))
    assert data["total_bytes"] == total_bytes
    assert data["max_file_bytes"] == max_bytes
