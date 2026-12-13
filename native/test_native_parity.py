#!/usr/bin/env python3
"""
VLD Genomic-Algebra — Native Runtime Bit-Exact Parity & Verification Suite
Tests `gtn_runtime.exe` (AVX2) and `gtn_runtime_scalar.exe` (Scalar) against
Python `vld_genomic_algebra.ribosome` on:
  1. Synthetic multi-codec GTN1 container (EXACT_Q16, ABSORBED_DPLUS, FWHT_Q4G32,
     FWHT_TERNARY5, DUAL_CONSENSUS_Q4, FWHT_Q8G32): inspect, verify, tamper-test,
     and bit-exact `bench` PARITY_SHA256 across Python == AVX2 == Scalar.
  2. Real compiled EmbeddingGemma-2 `.gtn` artifacts (when present in `../artifacts/`):
     inspect, verify, tamper-test, bench parity, and full 24-layer `infer`
     bit-exact SHA-256 parity across MRL {128, 256, 512, 768}!
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
from safetensors.numpy import save_file

from vld_genomic_algebra.compiler import compile_safetensors_to_gtn
from vld_genomic_algebra.ribosome import GtnRibosome, bench_gtn, verify_gtn


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={p.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return p


def test_synthetic_all_codecs(avx_exe: Path, scalar_exe: Path) -> dict:
    rng = np.random.default_rng(20261213)
    results = {}

    with tempfile.TemporaryDirectory(prefix="vld_native_test_") as tmp:
        tmp_dir = Path(tmp)
        st_path = tmp_dir / "synth_eg2.safetensors"

        # Cover 0-D scalar, 1-D norm, absorbed norm -> embedding_projection,
        # sliding attn (Q4G32), full attn layer 5 (DUAL_CONSENSUS_Q4), FFN (TERNARY5),
        # and also compile q8_high profile to cover FWHT_Q8G32!
        tensors = {
            "audio_tower.conformer.0.input_min": np.array(-1.25, dtype=np.float32),
            "language_model.layers.0.input_layernorm.weight": rng.normal(1.0, 0.2, size=(256,)).astype(np.float32),
            "language_model.layers.0.self_attn.q_proj.weight": rng.normal(0.0, 0.08, size=(256, 256)).astype(np.float32),
            "language_model.layers.0.mlp.gate_proj.weight": rng.normal(0.0, 0.05, size=(512, 256)).astype(np.float32),
            "language_model.layers.5.self_attn.q_proj.weight": rng.normal(0.0, 0.08, size=(256, 256)).astype(np.float32),
            "language_model.norm.weight": rng.normal(4.0, 1.0, size=(256,)).astype(np.float32),
            "language_model.embedding_projection.weight": rng.normal(0.0, 0.1, size=(128, 256)).astype(np.float32),
        }
        save_file(tensors, str(st_path))

        for profile in ("hybrid_v1", "q8_high"):
            gtn_path = tmp_dir / f"synth_{profile}.gtn"
            compile_safetensors_to_gtn(st_path, gtn_path, profile=profile, scope="all")

            py_ver = verify_gtn(gtn_path, check_loci=True)
            assert py_ver["passed"], f"Python verify failed on {profile}"

            py_bench = bench_gtn(gtn_path)
            py_sha = py_bench["parity_sha256"]

            # Inspect
            insp = json.loads(_run([str(avx_exe), "inspect", str(gtn_path)]).stdout)
            assert insp["contains_float"] is False
            assert insp["tensor_count"] == len(tensors)

            # Verify + Tamper + Bench on BOTH AVX2 and SCALAR
            for label, exe in (("avx2", avx_exe), ("scalar", scalar_exe)):
                ver_out = _run([str(exe), "verify", str(gtn_path)]).stdout
                assert "[VERIFY PASS]" in ver_out
                assert py_ver["master_sha256"] in ver_out

                tmp_out = _run([str(exe), "tamper-test", str(gtn_path)]).stdout
                assert "clean_restored=1" in tmp_out

                b_out = _run([str(exe), "bench", str(gtn_path)]).stdout
                m = re.search(r"PARITY_SHA256=([0-9a-f]{64})", b_out)
                assert m is not None, f"Missing PARITY_SHA256 in {b_out}"
                nat_sha = m.group(1)
                assert nat_sha == py_sha, (
                    f"PARITY MISMATCH ({profile}, {label}): native={nat_sha} != py={py_sha}"
                )

            results[profile] = {
                "master_sha256": py_ver["master_sha256"],
                "bench_parity_sha256": py_sha,
                "loci_evaluated": py_bench["loci_evaluated"],
                "avx2_scalar_python_bit_exact": True,
            }
            print(f"[PASS] Synthetic {profile}: Python == AVX2 == Scalar PARITY_SHA256={py_sha}")

    return results


def test_real_gtn(
    gtn_path: Path, avx_exe: Path, scalar_exe: Path, token_ids: list[int]
) -> dict:
    print(f"\n=== Real GTN Verification & Parity: {gtn_path.name} ===")
    tok_json = json.dumps(token_ids)

    # 1. Inspect
    insp = json.loads(_run([str(avx_exe), "inspect", str(gtn_path)]).stdout)
    assert insp["contains_float"] is False
    print(
        f"  [INSPECT] profile={insp['profile']} tensors={insp['tensor_count']} "
        f"params={insp['total_params']} gtn_bytes={insp['gtn_file_bytes']}"
    )

    # 2. Verify (AVX2)
    ver_out = _run([str(avx_exe), "verify", str(gtn_path)]).stdout.strip()
    assert "[VERIFY PASS]" in ver_out
    print(f"  {ver_out}")

    # 3. Tamper-test (AVX2)
    tmp_out = _run([str(avx_exe), "tamper-test", str(gtn_path)]).stdout.strip()
    assert "clean_restored=1" in tmp_out
    print(f"  {tmp_out}")

    # 4. Bench (AVX2 vs Python on first 24 loci for fast deterministic parity, plus full AVX2 bench)
    py_bench_24 = bench_gtn(gtn_path, max_loci=24)
    avx_bench_24 = _run([str(avx_exe), "bench", str(gtn_path), "--max-loci", "24"]).stdout.strip()
    m24 = re.search(r"PARITY_SHA256=([0-9a-f]{64})", avx_bench_24)
    assert m24 and m24.group(1) == py_bench_24["parity_sha256"], (
        f"Bench-24 parity mismatch: {avx_bench_24} vs {py_bench_24['parity_sha256']}"
    )
    print(f"  [BENCH-24 PARITY PASS] Python == AVX2 SHA256={py_bench_24['parity_sha256']}")

    avx_bench_full = _run([str(avx_exe), "bench", str(gtn_path)]).stdout.strip()
    mfull = re.search(r"elapsed_us=(\d+).*kmacs_per_sec=(\d+).*PARITY_SHA256=([0-9a-f]{64})", avx_bench_full)
    assert mfull is not None
    print(f"  [BENCH-FULL] {avx_bench_full}")

    # 5. Full 24-layer EmbeddingGemma-2 Inference Parity (Python == Native AVX2 == Native Scalar)
    with GtnRibosome(gtn_path, verify=False) as ribo:
        py_inf = ribo.infer_tokens(token_ids)

    avx_inf = json.loads(_run([str(avx_exe), "infer", str(gtn_path), tok_json, "--no-verify"]).stdout)
    sc_inf = json.loads(_run([str(scalar_exe), "infer", str(gtn_path), tok_json, "--no-verify"]).stdout)

    py_sha768 = py_inf["embedding_768_sha256"]
    assert avx_inf["mrl_768_sha256"] == py_sha768, (
        f"INFER AVX2 != Python: {avx_inf['mrl_768_sha256']} != {py_sha768}"
    )
    assert sc_inf["mrl_768_sha256"] == py_sha768, (
        f"INFER SCALAR != Python: {sc_inf['mrl_768_sha256']} != {py_sha768}"
    )
    for m_dim in (128, 256, 512, 768):
        py_m_sha = hashlib.sha256(py_inf["mrl_embeddings_q16"][m_dim].astype("<i4").tobytes()).hexdigest()
        assert avx_inf[f"mrl_{m_dim}_sha256"] == py_m_sha
        assert sc_inf[f"mrl_{m_dim}_sha256"] == py_m_sha

    print(
        f"  [INFER 24L BIT-EXACT PASS] Python({py_inf['elapsed_ms']}ms) == "
        f"AVX2({avx_inf['elapsed_us']//1000}ms) == Scalar({sc_inf['elapsed_us']//1000}ms) "
        f"| MRL-768 SHA256={py_sha768}"
    )
    return {
        "file": gtn_path.name,
        "profile": insp["profile"],
        "gtn_file_bytes": insp["gtn_file_bytes"],
        "tensor_count": insp["tensor_count"],
        "total_params": insp["total_params"],
        "master_seal_sha256": insp["master_seal_sha256"],
        "bench_full_elapsed_us": int(mfull.group(1)),
        "bench_full_kmacs_per_sec": int(mfull.group(2)),
        "bench_full_parity_sha256": mfull.group(3),
        "bench_24_python_avx2_exact": True,
        "infer_token_ids": token_ids,
        "infer_python_elapsed_ms": int(py_inf["elapsed_ms"]),
        "infer_avx2_elapsed_us": int(avx_inf["elapsed_us"]),
        "infer_scalar_elapsed_us": int(sc_inf["elapsed_us"]),
        "infer_mrl_128_sha256": avx_inf["mrl_128_sha256"],
        "infer_mrl_256_sha256": avx_inf["mrl_256_sha256"],
        "infer_mrl_512_sha256": avx_inf["mrl_512_sha256"],
        "infer_mrl_768_sha256": py_sha768,
        "infer_bit_exact_python_avx2_scalar": True,
    }


def main() -> int:
    avx_exe = NATIVE_DIR / "gtn_runtime.exe"
    scalar_exe = NATIVE_DIR / "gtn_runtime_scalar.exe"
    if not avx_exe.exists() or not scalar_exe.exists():
        print("Build native binaries first via native/build.ps1", file=sys.stderr)
        return 1

    receipt: dict = {
        "schema": "vld.genomic_algebra.native_parity_receipt/1.0",
        "contains_float": False,
        "synthetic_all_codecs": test_synthetic_all_codecs(avx_exe, scalar_exe),
        "real_gtn_runs": [],
    }

    # Include disassembly audit summary if present
    disasm_path = NATIVE_DIR / "disasm_audit_receipt.json"
    if disasm_path.exists():
        receipt["disasm_audit_avx2"] = json.loads(disasm_path.read_text(encoding="utf-8"))

    # Test real compiled .gtn files if provided on CLI or present in artifacts/
    if len(sys.argv) > 1:
        targets = [Path(a) for a in sys.argv[1:]]
    else:
        art_dir = REPO_ROOT / "artifacts"
        targets = sorted(art_dir.glob("*.gtn")) if art_dir.exists() else []

    # Exact 22-token EG2 benchmark prompt matching ga-analyst PyTorch oracle smoke test
    sample_tokens = [
        2, 8071, 236787, 3927, 1354, 1109, 7609, 236787, 2088, 1677, 506,
        20148, 62739, 236772, 236814, 29655, 714, 32526, 20504, 205722, 236881, 1,
    ]
    for gtn in targets:
        if gtn.name.startswith("."):
            continue
        receipt["real_gtn_runs"].append(test_real_gtn(gtn, avx_exe, scalar_exe, sample_tokens))

    out_path = NATIVE_DIR / "native_parity_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n[ALL TESTS PASS] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
