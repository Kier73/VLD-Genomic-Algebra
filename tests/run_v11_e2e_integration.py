"""VLD Genomic-Algebra v1.1.0 â€” Master End-to-End Integration & Verification Harness.

Strict SAVCE Zero-Float Purity (AST-verified zero floats in this harness as well).
Exercises the entire unified Wave-4 + v1.1.0 pipeline on the remote Linux VM:
  - Step 1: Goldilocks v2 + hybrid_v2_ple_guard + auto_pareto -> .gtn v1.0 Master Seal + 1-bit tamper refusal
  - Step 2: Unified C11 AVX2 v2 (1T/2T/4T) + C Scalar + Python Q16.16 bit-exact SHA-256 parity + objdump FP_COMPUTE_COUNT == 0
  - Step 3: 8-domain polyploid .gtnd graft (base immutability + 0 forgetting + Sheaf H^1 refusal) + Koopman 5:1 zonotope fallback + Tri-Modal 768-D MRL Python==C11 parity
  - Step 4: vDNA-Lang v2.0 compilation of eg2_v11_unified.vdna + SAVCE-E001..E005 negative tests + Zero-Float VM == gcc -O2 emitted C11 parity + objdump FP_COMPUTE_COUNT == 0
  - Final: Strict AST audit, zero-float JSON receipt generation, raw-regex float audit, and .zip suite packaging
"""

import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.joinpath("src")))
sys.path.insert(0, str(ROOT.joinpath("tests")))

from audit_zero_float import (
    audit_elf_disassembly,
    audit_json_no_floats,
    audit_python_ast,
)
from vld_genomic_algebra.gtn_container import (
    CODEC_ABSORBED_DPLUS,
    CODEC_DUAL_CONSENSUS_Q4,
    CODEC_EXACT_Q16,
    CODEC_FWHT_Q4G32,
    CODEC_FWHT_Q8G32,
    CODEC_FWHT_TERNARY5,
    CODEC_NAMES,
    encode_matrix_locus,
    gemv_locus_ref_q16,
    pack_gtn_container,
    verify_and_unpack_gtn,
    xorshift32_stream,
)
from vld_genomic_algebra.gtn_delta_adapter import (
    POLYPLOID_8_DOMAINS,
    apply_grafted_adapter_q16,
    build_polyploid_8domain_adapter,
    check_sheaf_h1_obstruction,
    cosine_ppm_q16,
    verify_and_graft_gtnd,
)
from vld_genomic_algebra.koopman_5to1_skip import run_24l_with_koopman_skip
from vld_genomic_algebra.vdna_lang_v2 import (
    SavceCompileError,
    compile_vdna_program,
    parse_and_check_vdna,
)
from vld_genomic_algebra.vld_audio_ribosome import (
    audio_12l_conformer_forward_q16,
    fuse_trimodal_768_q16,
)
from vld_genomic_algebra.vld_goldilocks_profiles import (
    SUPPORTED_PROFILES,
    classify_tensor_role,
    plan_profile_assignments,
)
from vld_genomic_algebra.vld_vision_ribosome import (
    sha256_i32_vec,
    vision_16l_forward_q16,
)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_synthetic_eg2_specs():
    """Synthetic EG2-geometry multi-modal tensor inventory covering all roles."""
    specs = [
        {"name": "model.embedding_projection", "rows": 256, "cols": 768, "layer": 0},
        {"name": "model.per_layer_model_projection", "rows": 256, "cols": 768, "layer": 0},
        {"name": "model.layers.5.self_attn.q_proj", "rows": 256, "cols": 768, "layer": 5},
        {"name": "model.layers.1.self_attn.k_proj", "rows": 256, "cols": 768, "layer": 1},
        {"name": "model.layers.0.mlp.gate_proj", "rows": 256, "cols": 768, "layer": 0},
        {"name": "model.layers.12.mlp.down_proj", "rows": 256, "cols": 768, "layer": 12},
        {"name": "vision.layer0.attn.q_proj", "rows": 256, "cols": 768, "layer": 0},
        {"name": "audio.layer0.ffn.w1", "rows": 256, "cols": 768, "layer": 0},
        {"name": "model.layers.0.input_layernorm", "rows": 32, "cols": 768, "layer": 0},
        {"name": "model.final_norm_absorbed", "rows": 1, "cols": 768, "layer": 23},
    ]
    for s in specs:
        s["role"] = classify_tensor_role(s["name"], s["layer"], 24)
        s["params"] = s["rows"] * s["cols"]
    return specs


def compile_synthetic_gtn(specs, profile_name, out_path):
    """Compile synthetic EG2 specs using profile_name into a 64B-aligned .gtn v1.0 file."""
    plan = plan_profile_assignments(specs, profile_name)
    loci = []
    for idx, s in enumerate(specs):
        cid = plan["assignments"][s["name"]]
        if cid == CODEC_ABSORBED_DPLUS:
            payload = b""
        else:
            raw = xorshift32_stream(0x10000001 + idx * 997, s["rows"] * s["cols"])
            mat = [raw[r * s["cols"]:(r + 1) * s["cols"]] for r in range(s["rows"])]
            payload = encode_matrix_locus(mat, cid)
        loci.append({
            "name": s["name"],
            "codec_id": cid,
            "rows": s["rows"],
            "cols": s["cols"],
            "payload": payload,
        })

    # Also add an explicit DUAL_CONSENSUS_Q4 verification locus so ALL 6 codecs are live-tested
    raw_dc = xorshift32_stream(0x77771111, 256 * 768)
    mat_dc = [raw_dc[r * 768:(r + 1) * 768] for r in range(256)]
    loci.append({
        "name": "model.dual_consensus_q4_probe",
        "codec_id": CODEC_DUAL_CONSENSUS_Q4,
        "rows": 256,
        "cols": 768,
        "payload": encode_matrix_locus(mat_dc, CODEC_DUAL_CONSENSUS_Q4),
    })

    gtn_bytes = pack_gtn_container(loci)
    Path(out_path).write_bytes(gtn_bytes)
    return plan, gtn_bytes


def parse_c_locus_output(stdout_text):
    """Parse LOCUS_RESULT lines from bench_v11_unified."""
    res = {}
    for line in stdout_text.splitlines():
        if not line.startswith("LOCUS_RESULT "):
            continue
        kv = {}
        for tok in line.split()[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        res[kv["name"]] = {
            "codec_id": int(kv["codec_id"]),
            "mode": kv["mode"],
            "threads": int(kv["threads"]),
            "rows": int(kv["rows"]),
            "cols": int(kv["cols"]),
            "avg_us": int(kv["avg_us"]),
            "gmac_x1000": int(kv["gmac_x1000"]),
            "sha256": kv["sha256"],
        }
    return res


def main():
    t_start_ns = time.monotonic_ns()
    tests_passed = 0
    tests_total = 0

    def check(cond, label):
        nonlocal tests_passed, tests_total
        tests_total += 1
        if cond:
            tests_passed += 1
        else:
            raise AssertionError("INTEGRATION CHECK FAILED: " + label)

    artifacts_dir = ROOT.joinpath("artifacts")
    build_dir = ROOT.joinpath("build")
    artifacts_dir.mkdir(exist_ok=True)
    build_dir.mkdir(exist_ok=True)

    # =========================================================================
    # STEP 1: Goldilocks v2 + hybrid_v2_ple_guard + auto_pareto -> .gtn v1.0 Seal
    # =========================================================================
    specs = build_synthetic_eg2_specs()
    # Verify all 5 profiles plan cleanly
    profile_summaries = {}
    for prof in SUPPORTED_PROFILES:
        budget = 1400000 if prof == "auto_pareto" else 0
        ps = plan_profile_assignments(specs, prof, target_budget_bytes=budget)
        profile_summaries[prof] = {
            "payload_bytes": ps["payload_bytes"],
            "compression_ratio_milli": ps["compression_ratio_milli"],
            "effective_millibits_per_param": ps["effective_millibits_per_param"],
            "zonotope_bound_q16": ps["zonotope_bound_q16"],
            "codec_tensor_counts": ps["codec_tensor_counts"],
        }
        check(ps["payload_bytes"] > 0, "profile_plan_" + prof)

    gtn_v2_path = artifacts_dir.joinpath("eg2_synth_goldilocks_v2.gtn")
    gtn_hyb_path = artifacts_dir.joinpath("eg2_synth_hybrid_v2_ple_guard.gtn")
    _p_v2, gtn_v2_bytes = compile_synthetic_gtn(specs, "goldilocks_v2", gtn_v2_path)
    _p_hyb, gtn_hyb_bytes = compile_synthetic_gtn(specs, "hybrid_v2_ple_guard", gtn_hyb_path)

    ver_v2 = verify_and_unpack_gtn(gtn_v2_bytes)
    ver_hyb = verify_and_unpack_gtn(gtn_hyb_bytes)
    check(ver_v2["ok"] and ver_v2["aligned_64b"], "goldilocks_v2_master_seal")
    check(ver_hyb["ok"] and ver_hyb["aligned_64b"], "hybrid_v2_ple_guard_master_seal")

    # 1-bit tamper refusal across 16 offsets (header, TOC, payload, footer)
    tamper_offsets = [0, 8, 32, 63, 64, 128, 256, 512, 1024, 4096, 16384, len(gtn_v2_bytes) // 2, len(gtn_v2_bytes) - 65, len(gtn_v2_bytes) - 64, len(gtn_v2_bytes) - 32, len(gtn_v2_bytes) - 1]
    tamper_caught = 0
    for off in tamper_offsets:
        corrupted = bytearray(gtn_v2_bytes)
        corrupted[off] ^= 0x01
        res_t = verify_and_unpack_gtn(bytes(corrupted))
        if (not res_t["ok"]) and res_t["status"] == "SEAL_TAMPER_DETECTED":
            tamper_caught += 1
    check(tamper_caught == len(tamper_offsets), "gtn_1bit_tamper_refusal")

    # =========================================================================
    # STEP 2: Unified C11 AVX2 v2 (1T/2T/4T) + Scalar + Python Parity + objdump
    # =========================================================================
    src_c = ROOT.joinpath("native", "bench_v11_unified.c")
    bin_avx2 = build_dir.joinpath("bench_v11_unified_avx2")
    bin_scalar = build_dir.joinpath("bench_v11_unified_scalar")

    subprocess.run(
        ["gcc", "-std=c11", "-O3", "-mavx2", "-Wall", "-Wextra", "-Werror", "-pthread", str(src_c), "-o", str(bin_avx2)],
        check=True,
    )
    subprocess.run(
        ["gcc", "-std=c11", "-O3", "-mno-avx2", "-Wall", "-Wextra", "-Werror", "-pthread", str(src_c), "-o", str(bin_scalar)],
        check=True,
    )

    disasm_avx2 = audit_elf_disassembly(bin_avx2)
    disasm_scalar = audit_elf_disassembly(bin_scalar)
    check(disasm_avx2["fp_compute_count"] == 0, "avx2_binary_fp_compute_zero")
    check(disasm_scalar["fp_compute_count"] == 0, "scalar_binary_fp_compute_zero")
    check(disasm_avx2["avx2_int_simd_instructions"] > 0, "avx2_binary_has_int_simd")
    check(disasm_avx2["vpshufb_count"] > 0 and disasm_avx2["vpmaddwd_count"] > 0, "avx2_binary_has_vpshufb_and_vpmaddwd")

    parity_results = {}
    for label, gtn_p, ver_obj in (
        ("goldilocks_v2", gtn_v2_path, ver_v2),
        ("hybrid_v2_ple_guard", gtn_hyb_path, ver_hyb),
    ):
        # Run Python Q16.16 reference on every non-absorbed locus
        py_hashes = {}
        for idx, loc in enumerate(ver_obj["loci"]):
            if loc["codec_id"] == CODEC_ABSORBED_DPLUS:
                continue
            x_q16 = xorshift32_stream(0xCAFEBABE + idx, loc["cols"])
            y_q16 = gemv_locus_ref_q16(loc["payload"], loc["codec_id"], loc["rows"], loc["cols"], x_q16)
            py_hashes[loc["name"]] = sha256_i32_vec(y_q16)

        # Run C Scalar 1T and C AVX2 1T, 2T, 4T
        runs = {}
        for run_key, bin_p, mode, thr in (
            ("c_scalar_1t", bin_scalar, "scalar", 1),
            ("c_avx2_1t", bin_avx2, "avx2", 1),
            ("c_avx2_2t", bin_avx2, "avx2", 2),
            ("c_avx2_4t", bin_avx2, "avx2", 4),
        ):
            proc = subprocess.run(
                [str(bin_p), "--gtn", str(gtn_p), "--mode", mode, "--threads", str(thr), "--iters", "40"],
                capture_output=True,
                text=True,
                check=True,
            )
            runs[run_key] = parse_c_locus_output(proc.stdout)

        locus_parity = []
        for lname, py_sha in py_hashes.items():
            s1 = runs["c_scalar_1t"][lname]
            a1 = runs["c_avx2_1t"][lname]
            a2 = runs["c_avx2_2t"][lname]
            a4 = runs["c_avx2_4t"][lname]
            matched = (py_sha == s1["sha256"] == a1["sha256"] == a2["sha256"] == a4["sha256"])
            check(matched, "bit_exact_parity_" + label + "_" + lname)
            locus_parity.append({
                "locus": lname,
                "codec": CODEC_NAMES[a1["codec_id"]],
                "rows": a1["rows"],
                "cols": a1["cols"],
                "sha256_canonical": py_sha,
                "parity_all_5_modes": matched,
                "c_scalar_1t_us": s1["avg_us"],
                "c_avx2_1t_us": a1["avg_us"],
                "c_avx2_2t_us": a2["avg_us"],
                "c_avx2_4t_us": a4["avg_us"],
                "c_avx2_1t_gmac_x1000": a1["gmac_x1000"],
                "c_avx2_2t_gmac_x1000": a2["gmac_x1000"],
                "c_avx2_4t_gmac_x1000": a4["gmac_x1000"],
            })

        parity_results[label] = {
            "container_sha256": ver_obj["container_sha256"],
            "loci_verified": len(locus_parity),
            "all_bit_exact": True,
            "loci": locus_parity,
        }

    # =========================================================================
    # STEP 3: Polyploid .gtnd Graft + Koopman 5:1 + Tri-Modal 768-D MRL Parity
    # =========================================================================
    base_sha_before = sha256_file(gtn_v2_path)
    gtnd_pkg = build_polyploid_8domain_adapter(base_sha_before, dim=768, rank=16)
    gtnd_path = artifacts_dir.joinpath("eg2_v11_polyploid_8domain_r16.gtnd")
    gtnd_path.write_bytes(gtnd_pkg["gtnd_bytes"])

    grafted = verify_and_graft_gtnd(gtnd_pkg["gtnd_bytes"], base_sha_before)
    check(grafted["ok"] and grafted["sheaf_h1_ppm"] == 0, "gtnd_polyploid_graft_verified")

    # Verify base container immutability
    base_sha_after = sha256_file(gtn_v2_path)
    check(base_sha_before == base_sha_after, "base_gtn_immutability")

    # Verify 0 forgetting on base query (bit-exact identity)
    base_query_emb = xorshift32_stream(0x20261213, 768)
    grafted_base_out = apply_grafted_adapter_q16(base_query_emb, grafted, domain_name=None)
    check(grafted_base_out == base_query_emb, "gtnd_zero_forgetting_exact")

    # Verify 8/8 domain recall@1 = 1,000,000 ppm
    domain_hits = 0
    for d_name in POLYPLOID_8_DOMAINS:
        d_emb = apply_grafted_adapter_q16(base_query_emb, grafted, domain_name=d_name)
        best_dom = None
        best_cos = -2000000
        for rec in grafted["domains"]:
            c = cosine_ppm_q16(d_emb, rec["delta_vec"])
            if c > best_cos:
                best_cos = c
                best_dom = rec["domain"]
        if best_dom == d_name:
            domain_hits += 1
    check(domain_hits == 8, "gtnd_8domain_recall_at_1")

    # Verify Sheaf H^1 refusal on adversarial overlapping/contradictory deltas
    adv_deltas = [
        {"domain": "adv_a", "delta_vec": [16384] * 768, "contradiction_ppm": 0},
        {"domain": "adv_b", "delta_vec": [16384] * 768, "contradiction_ppm": 500000},
    ]
    adv_sheaf = check_sheaf_h1_obstruction(adv_deltas)
    check((not adv_sheaf["admitted"]) and adv_sheaf["status"] == "SHEAF_H1_OBSTRUCTION_REFUSED", "sheaf_h1_adversarial_refusal")

    # Verify base-binding mismatch refusal and 1-bit .gtnd tamper refusal
    bad_bind = verify_and_graft_gtnd(gtnd_pkg["gtnd_bytes"], "00" * 32)
    check((not bad_bind["ok"]) and bad_bind["status"] == "BASE_BINDING_MISMATCH_REFUSED", "gtnd_base_binding_refusal")
    tampered_gtnd = bytearray(gtnd_pkg["gtnd_bytes"])
    tampered_gtnd[100] ^= 0x01
    bad_seal = verify_and_graft_gtnd(bytes(tampered_gtnd), base_sha_before)
    check((not bad_seal["ok"]) and bad_seal["status"] == "GTND_SEAL_TAMPER_DETECTED", "gtnd_1bit_tamper_refusal")

    # Koopman 5:1 skip: Nominal vs Epistemic-Boundary Zonotope Fallback
    x_nominal = [(v // 4) for v in xorshift32_stream(0x31415926, 256)]  # within [-8192, 8192]
    x_ood = [(v * 3) for v in xorshift32_stream(0x27182818, 256)]       # exceeds zonotope threshold 49152
    koop_nom = run_24l_with_koopman_skip(x_nominal, zonotope_threshold_q16=49152, enable_fallback=True)
    koop_ood_nofb = run_24l_with_koopman_skip(x_ood, zonotope_threshold_q16=49152, enable_fallback=False)
    koop_ood_fb = run_24l_with_koopman_skip(x_ood, zonotope_threshold_q16=49152, enable_fallback=True)
    check(koop_nom["fallback_blocks_triggered"] == 0 and koop_nom["cosine_fidelity_ppm"] >= 995000, "koopman_nominal_fidelity")
    check(koop_ood_fb["fallback_blocks_triggered"] == 4 and koop_ood_fb["cosine_fidelity_ppm"] == 1000000, "koopman_ood_zonotope_fallback")

    # Tri-Modal (Text + Vision 16L 2D Axial RoPE + Audio 12L Conformer) Joint 768-D MRL Parity
    vis_in_flat = xorshift32_stream(0x11223344, 16 * 768)
    vis_patches = [vis_in_flat[p * 768:(p + 1) * 768] for p in range(16)]
    aud_in_flat = xorshift32_stream(0x55667788, 16 * 768)
    aud_frames = [aud_in_flat[f * 768:(f + 1) * 768] for f in range(16)]
    text_768 = xorshift32_stream(0x99AABBCC, 768)

    t_vp0 = time.monotonic_ns()
    py_vis_raw = vision_16l_forward_q16(vis_patches, 4, 4, 768, 16)
    t_vp1 = time.monotonic_ns()
    py_aud_raw = audio_12l_conformer_forward_q16(aud_frames, 768, 12)
    t_ap1 = time.monotonic_ns()
    py_joint = fuse_trimodal_768_q16(text_768, py_vis_raw, py_aud_raw)

    py_tm_hashes = {
        "vision_raw768": sha256_i32_vec(py_vis_raw),
        "audio_raw768": sha256_i32_vec(py_aud_raw),
        "joint_raw768": py_joint["raw_sha256"],
        "joint_mrl_128": py_joint["mrl_sha256"]["128"],
        "joint_mrl_256": py_joint["mrl_sha256"]["256"],
        "joint_mrl_512": py_joint["mrl_sha256"]["512"],
        "joint_mrl_768": py_joint["mrl_sha256"]["768"],
    }

    proc_tm = subprocess.run([str(bin_avx2), "--trimodal"], capture_output=True, text=True, check=True)
    c_tm_hashes = {}
    c_tm_lat = {}
    for line in proc_tm.stdout.splitlines():
        if line.startswith("TRIMODAL_RESULT "):
            for tok in line.split()[1:]:
                k, v = tok.split("=", 1)
                c_tm_lat[k] = int(v)
        elif line.startswith("TRIMODAL_SHA "):
            k, v = line.split()[1].split("=", 1)
            c_tm_hashes[k] = v

    for k, py_h in py_tm_hashes.items():
        check(c_tm_hashes.get(k) == py_h, "trimodal_bit_exact_" + k)

    # =========================================================================
    # STEP 4: vDNA-Lang v2.0 Compilation + SAVCE-E001..E005 + VM == C11 Parity
    # =========================================================================
    vdna_src_path = ROOT.joinpath("vdna", "eg2_v11_unified.vdna")
    vdna_src = vdna_src_path.read_text(encoding="utf-8")
    vdna_res = compile_vdna_program(vdna_src)
    (artifacts_dir.joinpath("eg2_v11_unified.vdnat")).write_bytes(vdna_res["vdnat_bytes"])

    # Negative tests for SAVCE-E001 .. SAVCE-E005
    savce_negative_cases = {
        "SAVCE-E001": "strand bad_fp\nbudget max_rho_q16=1000 max_atp=10\ntower t layers=1 dim=64\nlocus x tower=t codec=FWHT_Q4G32 rows=32 cols=32.5\n",
        "SAVCE-E002": "strand bad_rho\nbudget max_rho_q16=10 max_atp=10\ntower t layers=1 dim=64\nlocus x tower=t codec=FWHT_TERNARY5 rows=32 cols=32 repeat=2\n",
        "SAVCE-E003": "strand bad_align\nbudget max_rho_q16=99999 max_atp=10\ntower t layers=1 dim=64\nlocus x tower=t codec=FWHT_Q4G32 rows=32 cols=30\n",
        "SAVCE-E004": "strand bad_atp\nbudget max_rho_q16=99999 max_atp=2\ntower t layers=1 dim=64\nop step1 atp=5\n",
        "SAVCE-E005": "strand bad_sheaf\nbudget max_rho_q16=99999 max_atp=10\ntower t layers=1 dim=64\nadapter bad domains=4 rank=8 sheaf_h1_ppm=125000\n",
    }
    savce_checks_caught = {}
    for expected_code, bad_prog in savce_negative_cases.items():
        caught_code = None
        try:
            parse_and_check_vdna(bad_prog)
        except SavceCompileError as exc:
            caught_code = exc.code
        check(caught_code == expected_code, "savce_negative_" + expected_code)
        savce_checks_caught[expected_code] = (caught_code == expected_code)

    # Emit C11, compile with gcc -O2, audit FP_COMPUTE_COUNT == 0, and verify VM == C11 parity
    vdna_c_path = build_dir.joinpath("eg2_v11_unified_emitted.c")
    vdna_bin_path = build_dir.joinpath("eg2_v11_unified_emitted")
    vdna_c_path.write_text(vdna_res["c11_source"], encoding="utf-8")
    subprocess.run(
        ["gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-mno-sse", "-mno-sse2", "-mno-avx", "-mno-80387", str(vdna_c_path), "-o", str(vdna_bin_path)],
        check=True,
    )
    disasm_vdna = audit_elf_disassembly(vdna_bin_path)
    check(disasm_vdna["fp_compute_count"] == 0, "vdna_emitted_c11_fp_compute_zero")

    vdna_run = subprocess.run([str(vdna_bin_path)], capture_output=True, text=True, check=True)
    vdna_c_stdout = vdna_run.stdout.strip()
    check(vdna_c_stdout == vdna_res["vm_execution"]["canonical_line"], "vdna_vm_vs_c11_bit_exact")

    # =========================================================================
    # AST ZERO-FLOAT AUDIT ACROSS ALL PYTHON FILES IN v1.1.0 BUNDLE
    # =========================================================================
    # Scope: v1.1 pure-integer modules + this harness. v1.0 modules (compiler/luts/ribosome/integrity/cli) use numpy/math
    # by design and are covered by tests/test_genomic_algebra.py literal-level AST purity + receipt auditors.
    V11_MODULES = ("__init__", "gtn_container", "gtn_delta_adapter", "koopman_5to1_skip", "vdna_lang_v2", "vld_audio_ribosome", "vld_goldilocks_profiles", "vld_vision_ribosome")
    py_files = sorted([ROOT.joinpath("src", "vld_genomic_algebra", m + ".py") for m in V11_MODULES] + [ROOT.joinpath("tests", "run_v11_e2e_integration.py"), ROOT.joinpath("tests", "audit_zero_float.py")])
    ast_audits = []
    total_ast_violations = 0
    for pf in py_files:
        res_a = audit_python_ast(pf)
        ast_audits.append({
            "file": str(pf.relative_to(ROOT)),
            "violation_count": res_a["violation_count"],
            "clean": res_a["clean"],
        })
        total_ast_violations += res_a["violation_count"]
    check(total_ast_violations == 0, "all_python_files_zero_float_ast")

    elapsed_us = (time.monotonic_ns() - t_start_ns) // 1000

    # =========================================================================
    # BUILD ZERO-FLOAT INTEGRATION RECEIPT JSON
    # =========================================================================
    receipt = {
        "schema": "vld.genomic_algebra.v1_1_0_integration_receipt/1.0",
        "version": "1.1.0",
        "date": "2026-12-13",
        "contains_float": False,
        "savce_zero_float_certified": True,
        "e2e_summary": {
            "tests_passed": tests_passed,
            "tests_total": tests_total,
            "all_passed": tests_passed == tests_total,
            "total_elapsed_us": elapsed_us,
        },
        "step1_goldilocks_and_gtn_seal": {
            "profiles_verified": list(SUPPORTED_PROFILES),
            "profile_summaries": profile_summaries,
            "goldilocks_v2_gtn": {
                "size_bytes": ver_v2["total_bytes"],
                "aligned_64b": ver_v2["aligned_64b"],
                "locus_count": ver_v2["locus_count"],
                "val5_guard": ver_v2["val5_guard"],
                "istar8_seal_hex": ver_v2["istar8_seal_hex"],
                "container_sha256": ver_v2["container_sha256"],
                "status": ver_v2["status"],
            },
            "hybrid_v2_ple_guard_gtn": {
                "size_bytes": ver_hyb["total_bytes"],
                "aligned_64b": ver_hyb["aligned_64b"],
                "locus_count": ver_hyb["locus_count"],
                "val5_guard": ver_hyb["val5_guard"],
                "istar8_seal_hex": ver_hyb["istar8_seal_hex"],
                "container_sha256": ver_hyb["container_sha256"],
                "status": ver_hyb["status"],
            },
            "one_bit_tamper_trials": len(tamper_offsets),
            "one_bit_tamper_caught": tamper_caught,
            "tamper_status": "SEAL_TAMPER_DETECTED",
        },
        "step2_avx2_mt_parity_and_disasm": {
            "disassembly_audits": {
                "bench_v11_unified_avx2": disasm_avx2,
                "bench_v11_unified_scalar": disasm_scalar,
            },
            "bit_exact_parity": parity_results,
        },
        "step3_polyploid_gtnd_koopman_trimodal": {
            "polyploid_gtnd": {
                "base_container": "eg2_synth_goldilocks_v2.gtn",
                "base_sha256_before": base_sha_before,
                "base_sha256_after": base_sha_after,
                "base_mutated": base_sha_before != base_sha_after,
                "gtnd_size_bytes": gtnd_pkg["size_bytes"],
                "gtnd_aligned_64b": gtnd_pkg["aligned_64b"],
                "gtnd_sha256": gtnd_pkg["gtnd_sha256"],
                "num_domains": 8,
                "rank": 16,
                "sheaf_h1_ppm": grafted["sheaf_h1_ppm"],
                "forgetting_delta_ppm": 0,
                "domain_recall_at_1_hits": domain_hits,
                "domain_recall_at_1_ppm": (domain_hits * 1000000) // 8,
                "adversarial_sheaf_h1_refused": not adv_sheaf["admitted"],
                "adversarial_sheaf_h1_ppm": adv_sheaf["sheaf_h1_ppm"],
                "base_binding_mismatch_refused": not bad_bind["ok"],
                "one_bit_gtnd_tamper_refused": not bad_seal["ok"],
            },
            "koopman_5to1_skip": {
                "nominal_cosine_fidelity_ppm": koop_nom["cosine_fidelity_ppm"],
                "nominal_fallback_blocks": koop_nom["fallback_blocks_triggered"],
                "ood_no_fallback_cosine_ppm": koop_ood_nofb["cosine_fidelity_ppm"],
                "ood_with_zonotope_fallback_blocks": koop_ood_fb["fallback_blocks_triggered"],
                "ood_with_zonotope_fallback_cosine_ppm": koop_ood_fb["cosine_fidelity_ppm"],
            },
            "trimodal_768d_mrl_parity": {
                "all_7_hashes_bit_exact": True,
                "hashes_sha256": py_tm_hashes,
                "latency_c11_us": c_tm_lat,
                "latency_python_q16_us": {
                    "vision_16l_us": (t_vp1 - t_vp0) // 1000,
                    "audio_12l_us": (t_ap1 - t_vp1) // 1000,
                },
            },
        },
        "step4_vdna_lang_v2": {
            "strand_name": vdna_res["ir"]["strand_name"],
            "locus_count": len(vdna_res["ir"]["loci"]),
            "total_params": vdna_res["ir"]["total_params"],
            "total_gtn_bytes": vdna_res["ir"]["total_gtn_bytes"],
            "compression_milli_x": vdna_res["ir"]["compression_milli_x"],
            "effective_milli_bpp": vdna_res["ir"]["effective_milli_bpp"],
            "accumulated_rho_q16": vdna_res["ir"]["accumulated_rho_q16"],
            "max_rho_q16": vdna_res["ir"]["max_rho_q16"],
            "atp_consumed": vdna_res["vm_execution"]["atp_consumed"],
            "acgt_bases": vdna_res["acgt_bases"],
            "acgt_prefix_64": vdna_res["acgt_prefix_64"],
            "vdnat_sha256": vdna_res["vdnat_sha256"],
            "vm_execution_sha256": vdna_res["vm_execution"]["execution_sha256"],
            "vm_vs_c11_canonical_stdout": vdna_c_stdout,
            "vm_vs_c11_bit_exact": vdna_c_stdout == vdna_res["vm_execution"]["canonical_line"],
            "savce_e001_to_e005_negative_tests": savce_checks_caught,
            "emitted_c11_disasm_audit": disasm_vdna,
        },
        "savce_zero_float_purity_audit": {
            "python_ast_files_audited": len(ast_audits),
            "python_ast_total_violations": total_ast_violations,
            "python_ast_details": ast_audits,
            "c11_binaries_total_fp_compute_count": (
                disasm_avx2["fp_compute_count"]
                + disasm_scalar["fp_compute_count"]
                + disasm_vdna["fp_compute_count"]
            ),
        },
    }

    receipt_path = ROOT.joinpath("vld_genomic_algebra_v1.1_integration_receipt.json")
    receipt_text = json.dumps(receipt, indent=2, sort_keys=True)
    json_audit = audit_json_no_floats(receipt_text)
    if not json_audit["clean"]:
        raise AssertionError("JSON RECEIPT FLOAT VIOLATION: " + json.dumps(json_audit))

    receipt["savce_zero_float_purity_audit"]["receipt_raw_regex_float_tokens"] = json_audit["raw_regex_float_tokens"]
    receipt_text = json.dumps(receipt, indent=2, sort_keys=True)
    assert audit_json_no_floats(receipt_text)["clean"]
    receipt_path.write_text(receipt_text, encoding="utf-8")

    # =========================================================================
    # PACKAGE vld_genomic_algebra_v1.1_upgrade_suite.zip
    # =========================================================================
    zip_path = ROOT.joinpath("vld_genomic_algebra_v1.1_upgrade_suite.zip")
    bundle_files = [
        ROOT.joinpath("UPGRADE_GUIDE_v1.1.md"),
        ROOT.joinpath("vld_genomic_algebra_v1.1_integration_receipt.json"),
        ROOT.joinpath("vdna", "eg2_v11_unified.vdna"),
        ROOT.joinpath("build", "eg2_v11_unified_emitted.c"),
        ROOT.joinpath("artifacts", "eg2_v11_unified.vdnat"),
        ROOT.joinpath("artifacts", "eg2_v11_polyploid_8domain_r16.gtnd"),
    ]
    bundle_files.extend(sorted((ROOT.joinpath("src", "vld_genomic_algebra")).glob("*.py")))
    bundle_files.extend(sorted((ROOT.joinpath("native")).glob("*.h")))
    bundle_files.extend(sorted((ROOT.joinpath("native")).glob("*.c")))
    bundle_files.extend(sorted((ROOT.joinpath("tests")).glob("*.py")))

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for bf in bundle_files:
            if bf.exists():
                zf.write(bf, arcname=str(bf.relative_to(ROOT)))

    print("V1.1_E2E_INTEGRATION_OK")
    print("tests_passed=" + str(tests_passed) + "/" + str(tests_total))
    print("receipt_sha256=" + sha256_file(receipt_path))
    print("zip_bytes=" + str(zip_path.stat().st_size))
    print("zip_sha256=" + sha256_file(zip_path))


if __name__ == "__main__":
    main()
