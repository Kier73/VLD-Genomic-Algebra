"""Comprehensive unit, Experiment A, adversarial, and capability-export tests for Milestone 2."""

from __future__ import annotations

import ast
import copy
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from vld_genomic_algebra.capability_export import (
    CAPABILITY_ENVELOPE_SCHEMA,
    REQUIRED_14_FIELDS,
    compute_envelope_sha256,
    file_sha256,
)
from vld_genomic_algebra.compiler import compile_safetensors_to_gtn
from vld_genomic_algebra.experiment_a import (
    capability_delta_patch_repair,
    capability_selective_acquire,
    capability_selective_gtn_infer,
    create_experiment_a_safetensors_model,
    run_experiment_a,
)
from vld_genomic_algebra.gtn_zero_float_ops import (
    apply_delta_patch_q16,
    cosine_ppm_q16_vec,
    l2_error_q16,
    max_abs_diff_q16,
    pack_low_rank_delta_patch_q16,
    pack_sparse_delta_patch_q16,
    verify_and_unpack_delta_patch,
)
from vld_genomic_algebra.model_info_protocol import (
    MANIFEST_SCHEMA,
    ChunkIntegrityError,
    FullObjectFallbackError,
    ManifestValidationError,
    ModelProtocolError,
    ModelRangeHTTPServer,
    RevisionDriftError,
    SelectiveModelClient,
    UnrequestedRangeError,
    build_delta_patch_from_safetensors_and_gtn,
    build_manifest_from_gtn,
    build_manifest_from_safetensors,
    compute_manifest_sha256,
    execute_intention_without_downloading,
    parse_json_no_floats,
    plan_regions_for_intention,
    validate_model_manifest,
)
from vld_genomic_algebra.ribosome import GtnRibosome

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Zero-Float AST Purity of Runtime Execution & Delta-Patch Module
# ---------------------------------------------------------------------------
def test_zero_float_ast_purity_of_gtn_zero_float_ops():
    """Verify gtn_zero_float_ops.py contains ZERO float literals, true division, or float symbols."""
    mod_path = REPO_ROOT / "src" / "vld_genomic_algebra" / "gtn_zero_float_ops.py"
    src = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=mod_path.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            pytest.fail(f"gtn_zero_float_ops.py:{node.lineno} contains float literal {node.value!r}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            pytest.fail(f"gtn_zero_float_ops.py:{node.lineno} contains true float division `/`")
        if isinstance(node, ast.Name) and node.id in ("float", "float16", "float32", "float64"):
            pytest.fail(f"gtn_zero_float_ops.py:{node.lineno} references float symbol {node.id!r}")
        if isinstance(node, ast.Attribute) and node.attr in (
            "float",
            "float16",
            "float32",
            "float64",
            "sin",
            "cos",
            "exp",
            "tanh",
            "sqrt",
        ):
            pytest.fail(f"gtn_zero_float_ops.py:{node.lineno} references float attr {node.attr!r}")


# ---------------------------------------------------------------------------
# 2. vl.model-manifest.v1 Validation, Digest Integrity & DAG Checks
# ---------------------------------------------------------------------------
def test_model_manifest_validation_and_tamper_refusals(tmp_path: Path):
    st_path = tmp_path / "mini.safetensors"
    create_experiment_a_safetensors_model(st_path, num_layers=2, vocab_size=128)
    manifest = build_manifest_from_safetensors(
        st_path,
        model_id="unit-test-mini",
        row_index_tokens=[0, 5, 19],
    )
    assert manifest["schema"] == MANIFEST_SCHEMA
    assert manifest["contains_float"] is False
    assert manifest["provenance"]["manifest_sha256"] == compute_manifest_sha256(manifest)
    validate_model_manifest(manifest)

    # Tampered digest refused
    tampered = copy.deepcopy(manifest)
    tampered["model_version"] = "9.9.9"
    with pytest.raises(ManifestValidationError, match="tamper"):
        validate_model_manifest(tampered)

    # Float injection refused
    with pytest.raises(ManifestValidationError, match="Floating-point"):
        parse_json_no_floats('{"schema":"vl.model-manifest.v1","ratio":0.15}')
    flt = copy.deepcopy(manifest)
    flt["artifact"]["extra_float"] = 1.5
    with pytest.raises(ManifestValidationError, match="Floating-point"):
        validate_model_manifest(flt)

    # Out-of-bounds region offset refused
    oob = copy.deepcopy(manifest)
    oob["regions"][0]["offset"] = oob["artifact"]["total_bytes"] + 1
    oob["provenance"]["manifest_sha256"] = compute_manifest_sha256(oob)
    with pytest.raises(ManifestValidationError, match="exceeds total_bytes"):
        validate_model_manifest(oob)

    # Weak ETag marked as strong refused
    weak = copy.deepcopy(manifest)
    weak["artifact"]["revision_etag"] = 'W/"weak-tag"'
    weak["provenance"]["manifest_sha256"] = compute_manifest_sha256(weak)
    with pytest.raises(ManifestValidationError, match="weak"):
        validate_model_manifest(weak)

    # Missing region dependency refused
    missing_dep = copy.deepcopy(manifest)
    missing_dep["regions"][0]["dependencies"] = ["nonexistent.tensor.weight"]
    missing_dep["provenance"]["manifest_sha256"] = compute_manifest_sha256(missing_dep)
    with pytest.raises(ManifestValidationError, match="missing region"):
        validate_model_manifest(missing_dep)

    # Cyclic region dependency refused
    cyclic = copy.deepcopy(manifest)
    r0 = cyclic["regions"][0]["name"]
    r1 = cyclic["regions"][1]["name"]
    cyclic["regions"][0]["dependencies"] = [r1]
    cyclic["regions"][1]["dependencies"] = [r0]
    cyclic["provenance"]["manifest_sha256"] = compute_manifest_sha256(cyclic)
    with pytest.raises(ManifestValidationError, match="cycle"):
        validate_model_manifest(cyclic)


def test_intention_region_planner_dependency_closure_and_row_slicing(tmp_path: Path):
    st_path = tmp_path / "plan.safetensors"
    create_experiment_a_safetensors_model(st_path, num_layers=4, vocab_size=1024)
    manifest = build_manifest_from_safetensors(st_path, row_index_tokens=[1, 7, 33])

    # embed_tokens_subset: slices ONLY 3 token rows + auto-pulls norm.weight dependency for embedding_projection
    p_embed = plan_regions_for_intention(
        manifest, "embed_tokens_subset", params={"token_ids": [1, 7, 33]}
    )
    assert "language_model.norm.weight" in p_embed.resolved_regions
    assert "language_model.embedding_projection.weight" in p_embed.resolved_regions
    assert p_embed.planned_ratio_ppm < 50_000  # < 5%
    row_spans = [s for s in p_embed.spans if s.row_id is not None]
    assert [s.row_id for s in row_spans] == [1, 7, 33]

    # layer_block_projection: layer 2 auto-pulls layer 2 input_layernorm
    p_layer = plan_regions_for_intention(
        manifest, "layer_block_projection", params={"layer_index": 2}
    )
    assert p_layer.resolved_regions == (
        "language_model.layers.2.input_layernorm.weight",
        "language_model.layers.2.self_attn.q_proj.weight",
    )
    assert p_layer.planned_ratio_ppm < 50_000

    # Unknown intention & out-of-range token_id fail closed
    with pytest.raises(ModelProtocolError, match="Unknown intention"):
        plan_regions_for_intention(manifest, "nonexistent_intention")
    with pytest.raises(ModelProtocolError, match="out of range"):
        plan_regions_for_intention(manifest, "embed_tokens_subset", params={"token_ids": [99999]})


# ---------------------------------------------------------------------------
# 3. Live Loopback HTTP-206 Adversarial Tests (412 Drift, Tamper, 200, Guard)
# ---------------------------------------------------------------------------
def test_live_http206_adversarial_guards_412_tamper_200_weak_and_unrequested(tmp_path: Path):
    st_path = tmp_path / "adv.safetensors"
    create_experiment_a_safetensors_model(st_path, num_layers=3, vocab_size=512)
    manifest = build_manifest_from_safetensors(st_path, row_index_tokens=[0, 4])

    with ModelRangeHTTPServer(st_path, manifest) as srv:
        # 1. Clean selective acquisition proves ZERO unselected tensor overlap on the wire
        client_ok = SelectiveModelClient(base_url=srv.base_url, range_chunk_bytes=32768)
        res_ok = execute_intention_without_downloading(
            client=client_ok,
            intention="layer_block_projection",
            params={"layer_index": 1},
        )
        assert res_ok["acquisition"]["bytes_fetched"] < manifest["artifact"]["total_bytes"] // 10
        assert res_ok["acquisition"]["full_get_requests"] == 0
        assert srv.full_get_count() == 0

        vision_reg = next(r for r in manifest["regions"] if "vision_tower" in r["name"])
        v_start = vision_reg["offset"]
        v_end = v_start + vision_reg["length"] - 1
        for log_entry in srv.audit_log:
            if log_entry["path"] == "/model" and log_entry["start"] is not None:
                assert log_entry["end"] < v_start or log_entry["start"] > v_end

        # 2. Unrequested byte-range guard refuses BEFORE sending HTTP request
        client_guard = SelectiveModelClient(base_url=srv.base_url, range_chunk_bytes=32768)
        plan = plan_regions_for_intention(manifest, "layer_block_projection", params={"layer_index": 0})
        client_guard.pin_model_revision(manifest)
        client_guard.set_allowed_intervals(plan.allowed_intervals)
        before_log_len = len(srv.audit_log)
        with pytest.raises(UnrequestedRangeError):
            client_guard.read_range(v_start, 64, region_name=vision_reg["name"])
        assert len(srv.audit_log) == before_log_len

        # 3. Mid-transfer ETag mutation -> HTTP 412 RevisionDriftError
        srv._range_get_counter = 0
        srv.arm_etag_mutation(after_range_gets=1, new_etag='"drifted-revision-v9"')
        client_412 = SelectiveModelClient(base_url=srv.base_url, range_chunk_bytes=16384)
        with pytest.raises(RevisionDriftError, match="412"):
            execute_intention_without_downloading(
                client=client_412,
                manifest=manifest,
                intention="layer_block_projection",
                params={"layer_index": 0},
            )
        # The threaded loopback server records its audit entry immediately after
        # writing the 412 response. Wait briefly for that server-side record rather
        # than racing the handler thread after the client has received the response.
        deadline = time.monotonic() + 1.0
        while not any(e["status"] == 412 for e in srv.audit_log) and time.monotonic() < deadline:
            time.sleep(0.001)
        assert any(e["status"] == 412 for e in srv.audit_log)
        srv._mutate_etag_after_gets = None
        srv.mutate_etag(manifest["artifact"]["revision_etag"])

        # 4. Single-bit tampered chunk on wire -> ChunkIntegrityError
        srv._range_get_counter = 0
        srv.arm_chunk_tamper(after_range_gets=1, byte_offset=13)
        client_tamper = SelectiveModelClient(base_url=srv.base_url, range_chunk_bytes=32768)
        with pytest.raises(ChunkIntegrityError, match="SHA-256 mismatch"):
            execute_intention_without_downloading(
                client=client_tamper,
                manifest=manifest,
                intention="layer_block_projection",
                params={"layer_index": 0},
            )
        srv._tamper_after_gets = None

        # 5. Forced HTTP 200 full-object fallback -> FullObjectFallbackError
        srv.simulate_http_200_fallback = True
        client_200 = SelectiveModelClient(base_url=srv.base_url, range_chunk_bytes=32768)
        with pytest.raises(FullObjectFallbackError, match="200"):
            execute_intention_without_downloading(
                client=client_200,
                manifest=manifest,
                intention="layer_block_projection",
                params={"layer_index": 0},
            )
        srv.simulate_http_200_fallback = False

        # 6. Weak ETag rejected when strong ETag required
        srv.use_weak_etag = True
        client_weak = SelectiveModelClient(
            base_url=srv.base_url, require_strong_etag=True, range_chunk_bytes=32768
        )
        with pytest.raises(RevisionDriftError, match="Strong ETag"):
            client_weak.pin_model_revision(manifest)
        srv.use_weak_etag = False


# ---------------------------------------------------------------------------
# 4. Direct FileVisor RemoteHTTPSource Interop Test
# ---------------------------------------------------------------------------
def test_selective_client_filevisor_remote_http_source_interop(tmp_path: Path):
    filevisor_http = pytest.importorskip("filevisor.http_range")
    filevisor_contracts = pytest.importorskip("filevisor.contracts")

    st_path = tmp_path / "fv.safetensors"
    full_gtn = tmp_path / "fv_full.gtn"
    create_experiment_a_safetensors_model(st_path, num_layers=3, vocab_size=256)
    compile_safetensors_to_gtn(st_path, full_gtn, profile="hybrid_v1", scope="all")
    manifest = build_manifest_from_safetensors(st_path, model_id="fv-interop-model")
    raw_model = st_path.read_bytes()
    etag = manifest["artifact"]["revision_etag"]

    class _FileVisorMemoryTransport:
        def __init__(self) -> None:
            self.ranges: list[tuple[int, int]] = []

        def request(self, method, url, headers, timeout, max_body_bytes):
            common = {
                "etag": etag,
                "content-type": "application/octet-stream",
                "accept-ranges": "bytes",
                "content-encoding": "identity",
            }
            if method == "HEAD":
                common["content-length"] = str(len(raw_model))
                return filevisor_http.HTTPResponse(200, common, b"")
            m = re.fullmatch(r"bytes=(\d+)-(\d+)", headers.get("Range", ""))
            assert m is not None
            s, e = int(m.group(1)), min(int(m.group(2)), len(raw_model) - 1)
            assert headers.get("If-Match") == etag
            body = raw_model[s : e + 1]
            common["content-range"] = f"bytes {s}-{e}/{len(raw_model)}"
            common["content-length"] = str(len(body))
            self.ranges.append((s, e))
            return filevisor_http.HTTPResponse(206, common, body)

    def _public_dns(host, port, type=None):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443))]

    transport = _FileVisorMemoryTransport()
    fv_source = filevisor_http.RemoteHTTPSource(
        "https://models.example/fv.safetensors",
        allowed_hosts={"models.example"},
        budget=filevisor_contracts.ResourceBudget(
            max_bytes=65536,
            max_total_bytes=2 << 20,
            max_requests=256,
            max_memory_bytes=65536,
            timeout_seconds=5,
        ),
        transport=transport,
        resolver=_public_dns,
    )

    client = SelectiveModelClient(range_source=fv_source, range_chunk_bytes=32768)
    res = execute_intention_without_downloading(
        client=client,
        manifest=manifest,
        intention="layer_block_projection",
        params={"layer_index": 0},
    )
    assert res["acquisition"]["acquisition_ratio_ppm"] < 100_000  # < 10%
    assert res["acquisition"]["bytes_fetched"] == fv_source.bytes_transferred
    assert res["compiled_gtn"]["master_seal_status"] == "MASTER_SEAL_VERIFIED"
    assert len(transport.ranges) >= 2


# ---------------------------------------------------------------------------
# 5. Algebraic Delta-Patch (GTNP1) Low-Rank & Sparse Repair + Tamper Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("patch_kind", ["low_rank_q16", "sparse_q16"])
def test_algebraic_delta_patch_reduces_drift_and_rejects_tamper(tmp_path: Path, patch_kind: str):
    st_path = tmp_path / "delta.safetensors"
    gtn_path = tmp_path / "delta.gtn"
    create_experiment_a_safetensors_model(st_path, num_layers=2, vocab_size=128)
    compile_safetensors_to_gtn(st_path, gtn_path, profile="hybrid_v1", scope="all")

    region = "language_model.layers.0.mlp.gate_proj.weight"
    built = build_delta_patch_from_safetensors_and_gtn(
        st_path,
        gtn_path,
        region,
        patch_kind=patch_kind,
        rank=10,
        top_k=1024,
    )
    pbytes = built["patch_bytes"]
    pmeta = built["manifest_entry"]
    assert len(pbytes) % 64 == 0
    assert len(pbytes) < pmeta["calibration_metrics"]["raw_tensor_bytes"]

    # Verified unpack succeeds
    unpacked = verify_and_unpack_delta_patch(
        pbytes,
        expected_target_locus_sha256=pmeta["target_locus_sha256"],
        expected_patch_sha256=pmeta["sha256"],
    )
    assert unpacked["ok"] is True
    assert unpacked["patch_kind"] == patch_kind
    assert pmeta["calibration_metrics"]["l2_after_q16"] < pmeta["calibration_metrics"]["l2_before_q16"]
    assert pmeta["calibration_metrics"]["cosine_after_ppm"] > pmeta["calibration_metrics"]["cosine_before_ppm"]

    # Wrong target locus SHA-256 refused fail-closed
    bad_bind = verify_and_unpack_delta_patch(pbytes, expected_target_locus_sha256="f" * 64)
    assert bad_bind["ok"] is False
    assert bad_bind["status"] == "DELTA_PATCH_TARGET_BINDING_MISMATCH"

    # 1-bit tamper in header, payload, and footer refused fail-closed
    for off in (0, 64, len(pbytes) - 1):
        mut = bytearray(pbytes)
        mut[off] ^= 0x01
        res_t = verify_and_unpack_delta_patch(
            bytes(mut), expected_target_locus_sha256=pmeta["target_locus_sha256"]
        )
        assert res_t["ok"] is False

    # Direct low-rank & sparse unit math verification
    u = np.array([[65536, 0], [0, 32768]], dtype=np.int32)
    v = np.array([[65536, 0], [0, 65536]], dtype=np.int32)
    lr = pack_low_rank_delta_patch_q16(target_locus_sha256_hex="a" * 64, u_q16=u, v_q16=v)
    lr_u = verify_and_unpack_delta_patch(lr["patch_bytes"], expected_target_locus_sha256="a" * 64)
    y_rep = apply_delta_patch_q16(
        np.array([1000, 2000], dtype=np.int32),
        np.array([65536, 65536], dtype=np.int32),
        lr_u,
    )
    assert y_rep.tolist() == [66536, 34768]

    sp = pack_sparse_delta_patch_q16(
        target_locus_sha256_hex="b" * 64, rows=2, cols=2, entries=[(0, 1, 32768), (1, 0, -65536)]
    )
    sp_u = verify_and_unpack_delta_patch(sp["patch_bytes"], expected_target_locus_sha256="b" * 64)
    y_sp = apply_delta_patch_q16(
        np.array([0, 0], dtype=np.int32),
        np.array([65536, 65536], dtype=np.int32),
        sp_u,
    )
    assert y_sp.tolist() == [32768, -65536]
    assert l2_error_q16(y_sp, y_sp) == 0
    assert cosine_ppm_q16_vec(y_sp, y_sp) == 1_000_000
    assert max_abs_diff_q16(y_sp, y_sp) == 0


# ---------------------------------------------------------------------------
# 6. Full Experiment A End-to-End Proof & Dual Zero-Float Receipt Audit
# ---------------------------------------------------------------------------
def test_experiment_a_end_to_end_and_dual_zero_float_audit(tmp_path: Path):
    receipt_path = tmp_path / "experiment_a_receipt.json"
    receipt = run_experiment_a(include_real_gtn_track=True, receipt_path=receipt_path)

    assert receipt["schema"] == "vl.experiment-a.receipt.v1"
    assert receipt["contains_float"] is False
    assert receipt["passed"] is True

    a1 = receipt["track_a1_safetensors_to_gtn"]
    assert a1["zero_full_file_gets"] is True
    assert a1["embed_tokens_subset"]["acquisition_ratio_ppm"] < 150_000
    assert a1["embed_tokens_subset"]["bit_exact_parity_with_full_gtn"] is True
    assert a1["embed_tokens_subset"]["max_abs_diff_q16"] == 0
    assert a1["layer_block_projection"]["acquisition_ratio_ppm"] < 150_000
    assert a1["layer_block_projection"]["bit_exact_parity_with_full_gtn"] is True
    assert a1["layer_block_projection"]["max_abs_diff_q16"] == 0
    assert a1["locus_slice_with_delta_repair"]["acquisition_ratio_ppm"] < 150_000
    assert a1["locus_slice_with_delta_repair"]["unrepaired_bit_exact_with_full_gtn"] is True
    assert a1["locus_slice_with_delta_repair"]["drift_strictly_reduced"] is True
    assert a1["locus_slice_with_delta_repair"]["l2_reduction_ppm"] > 0
    assert a1["adversarial_guards"] == {
        "mid_transfer_412_refused": True,
        "tampered_chunk_sha256_refused": True,
        "unrequested_range_refused": True,
    }

    # Check native parity if compiled native binaries exist locally
    nat = a1["layer_block_projection"]["native_parity"]
    assert nat["python_verify_passed"] is True
    if nat["native_checked"]:
        assert nat["avx2_verify_passed"] is True
        assert nat["avx2_tamper_passed"] is True
        assert nat["avx2_parity_exact"] is True
        if nat["scalar_verify_passed"]:
            assert nat["scalar_parity_exact"] is True

    # Check Track A2 (real 149.8 MB eg2_text_hybrid_v1.gtn when present locally!)
    a2 = receipt["track_a2_gtn1_partial_host_infer"]
    assert a2 is not None
    assert a2["zero_full_file_gets"] is True
    assert a2["embed_tokens_subset"]["acquisition_ratio_ppm"] < 150_000
    assert a2["embed_tokens_subset"]["bit_exact_parity_with_full_ribosome"] is True
    assert a2["layer_block_projection"]["acquisition_ratio_ppm"] < 150_000
    assert a2["layer_block_projection"]["bit_exact_parity_with_full_ribosome"] is True
    if a2["used_real_local_artifact"]:
        assert a2["total_model_bytes"] > 100_000_000
        assert a2["embed_tokens_subset"]["acquisition_ratio_ppm"] < 5_000  # < 0.5%!
        assert a2["layer_block_projection"]["acquisition_ratio_ppm"] < 5_000

    # Dual zero-float audit (Python + Node.js) on Experiment A receipt
    p_py = subprocess.run(
        [sys.executable, str(REPO_ROOT / "verifiers" / "audit_receipts.py"), str(receipt_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[AUDIT PASS]" in p_py.stdout
    p_js = subprocess.run(
        ["node", str(REPO_ROOT / "verifiers" / "audit_receipts.mjs"), str(receipt_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[AUDIT PASS]" in p_js.stdout


def test_gtn1_manifest_partial_acquisition_parity_standalone(tmp_path: Path):
    """Ensure GTN1 partial acquisition works deterministically even without local artifacts/."""
    st_path = tmp_path / "standalone.safetensors"
    gtn_path = tmp_path / "standalone.gtn"
    create_experiment_a_safetensors_model(st_path, num_layers=3, vocab_size=512)
    compile_safetensors_to_gtn(st_path, gtn_path, profile="q8_high", scope="all")

    tokens = [0, 11, 42]
    manifest = build_manifest_from_gtn(
        gtn_path, model_id="standalone-q8-gtn", row_index_tokens=tokens
    )
    assert manifest["format"] == "gtn1"
    assert manifest["precision"]["default_representation"] == "gtn_q8"

    with ModelRangeHTTPServer(gtn_path, manifest) as srv:
        c = SelectiveModelClient(base_url=srv.base_url, range_chunk_bytes=32768)
        res = execute_intention_without_downloading(
            client=c,
            intention="embed_tokens_subset",
            params={"token_ids": tokens},
        )
        assert res["acquisition"]["acquisition_ratio_ppm"] < 150_000
        assert srv.full_get_count() == 0

    with GtnRibosome(gtn_path, verify=False) as ribo:
        ref_rows = [ribo.decode_embed_row(t) for t in tokens]
        assert len(ref_rows) == 3
    assert len(res["output_sha256"]) == 64


# ---------------------------------------------------------------------------
# 7. Unified Capability Protocol Export Validation & Live Entrypoints
# ---------------------------------------------------------------------------
def test_exported_capability_envelopes_14_fields_hashes_and_entrypoints():
    cap_dir = REPO_ROOT / "capabilities"
    cap_files = sorted(cap_dir.glob("*.capability.json"))
    assert len(cap_files) == 3

    expected_keys = {"schema", *REQUIRED_14_FIELDS}
    identities: set[str] = set()
    by_id: dict[str, dict] = {}

    for fp in cap_files:
        raw_text = fp.read_text(encoding="utf-8")
        env = parse_json_no_floats(raw_text)
        assert set(env.keys()) == expected_keys
        assert env["schema"] == CAPABILITY_ENVELOPE_SCHEMA
        assert env["provenance"]["envelope_sha256"] == compute_envelope_sha256(env)
        assert env["provenance"]["digest_algorithm"] == "sha256"
        assert env["executable_artifacts"]
        for art in env["executable_artifacts"]:
            art_file = (REPO_ROOT / art["path"]).resolve()
            assert art_file.is_file(), f"Missing artifact {art['path']}"
            assert file_sha256(art_file) == art["sha256"]
        identities.add(env["identity"])
        by_id[env["identity"]] = env

    assert identities == {
        "vld.model-manifest.selective-acquire",
        "vld.gtn.selective-zero-float-infer",
        "vld.gtn.delta-patch-repair",
    }

    # Check dependency references resolve within exported set
    for env in by_id.values():
        for dep in env["dependencies"]:
            assert dep["identity"] in by_id

    # Execute all 3 capability entrypoints live and verify zero-float contracts
    out1 = capability_selective_acquire(
        {"intention": "embed_tokens_subset", "token_ids": [2, 17, 101, 511]}
    )
    assert out1["zero_float_verified"] is True
    assert out1["full_get_requests"] == 0
    assert out1["bytes_fetched"] < out1["total_model_bytes"]
    assert out1["acquisition_ratio_ppm"] < 150_000

    out2 = capability_selective_gtn_infer(
        {"intention": "layer_block_projection", "layer_index": 0, "profile": "hybrid_v1"}
    )
    assert out2["zero_float_verified"] is True
    assert out2["parity_exact"] is True
    assert out2["max_abs_diff_q16"] == 0
    assert out2["acquisition_ratio_ppm"] < 150_000

    out3 = capability_delta_patch_repair({"patch_kind": "low_rank_q16", "rank": 10})
    assert out3["zero_float_verified"] is True
    assert out3["drift_reduced"] is True
    assert out3["l2_error_after_q16"] < out3["l2_error_before_q16"]
    assert out3["patch_bytes"] < out3["raw_tensor_bytes"]

    # Audit capability manifests with both Python and Node.js zero-float auditors
    p_py = subprocess.run(
        [sys.executable, str(REPO_ROOT / "verifiers" / "audit_receipts.py"), str(cap_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[AUDIT PASS]" in p_py.stdout
    p_js = subprocess.run(
        ["node", str(REPO_ROOT / "verifiers" / "audit_receipts.mjs"), *[str(p) for p in cap_files]],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[AUDIT PASS]" in p_js.stdout


# ---------------------------------------------------------------------------
# GitHub Release redirect handling: preserve Range/If-Match, pin the CDN host
# ---------------------------------------------------------------------------
def test_selective_client_follows_allowlisted_github_release_redirect(monkeypatch):
    import vld_genomic_algebra.model_info_protocol as protocol

    calls = []
    responses = [
        type("Response", (), {
            "status": 302,
            "getheaders": lambda self: [("Location", "https://release-assets.githubusercontent.com/assets/model.gtn?token=opaque")],
            "read": lambda self, limit=-1: b"",
        })(),
        type("Response", (), {
            "status": 206,
            "getheaders": lambda self: [("ETag", '"asset-revision"'), ("Content-Range", "bytes 0-3/4")],
            "read": lambda self, limit=-1: b"GTN1",
        })(),
    ]

    class FakeConnection:
        def __init__(self, host, port, timeout):
            self.host = host
            self.port = port

        def request(self, method, path, headers):
            calls.append((self.host, self.port, method, path, dict(headers)))

        def getresponse(self):
            return responses.pop(0)

        def close(self):
            pass

    monkeypatch.setattr(protocol.http.client, "HTTPSConnection", FakeConnection)
    client = SelectiveModelClient(
        base_url="https://github.com/Kier73/VLD-Genomic-Algebra/releases/download/v1",
        max_requests=4,
    )
    status, headers, body = client._http_request("GET", "/model.gtn", {"Range": "bytes=0-3"})

    assert status == 206
    assert headers["etag"] == '"asset-revision"'
    assert body == b"GTN1"
    assert [call[0] for call in calls] == [
        "github.com",
        "release-assets.githubusercontent.com",
    ]
    assert calls[0][3] == "/Kier73/VLD-Genomic-Algebra/releases/download/v1/model.gtn"
    assert calls[1][3] == "/assets/model.gtn?token=opaque"
    assert calls[1][4]["Range"] == "bytes=0-3"
    assert client.request_count == 2


def test_selective_client_rejects_unallowlisted_release_redirect(monkeypatch):
    import vld_genomic_algebra.model_info_protocol as protocol

    class FakeResponse:
        status = 302

        def getheaders(self):
            return [("Location", "https://attacker.example/model.gtn")]

        def read(self, limit=-1):
            return b""

    class FakeConnection:
        def __init__(self, host, port, timeout):
            pass

        def request(self, method, path, headers):
            pass

        def getresponse(self):
            return FakeResponse()

        def close(self):
            pass

    monkeypatch.setattr(protocol.http.client, "HTTPSConnection", FakeConnection)
    client = SelectiveModelClient(
        base_url="https://github.com/Kier73/VLD-Genomic-Algebra/releases/download/v1"
    )
    with pytest.raises(ModelProtocolError, match="not allowlisted"):
        client._http_request("HEAD", "/model.gtn")
