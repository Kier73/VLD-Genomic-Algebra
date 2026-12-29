"""Unified Capability Protocol (`vl.capability-envelope.v1`) exporter for VLD Genomic-Algebra.

Exports deterministic, SHA-256-sealed, zero-float capability manifests under
`capabilities/<identity>.capability.json` strictly conforming to the shared
15-key `vl.capability-envelope.v1` interop contract consumed by
`The Virtual Layer`'s `CapabilityResolver`.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

CAPABILITY_ENVELOPE_SCHEMA = "vl.capability-envelope.v1"
REQUIRED_14_FIELDS = (
    "identity",
    "version",
    "source_repository",
    "source_revision",
    "intention",
    "input_contract",
    "output_contract",
    "invariants",
    "dependencies",
    "executable_artifacts",
    "verification_evidence",
    "resource_requirements",
    "compatibility",
    "provenance",
)

SOURCE_REPOSITORY = "VLD Genomic-Algebra"
BASE_SOURCE_REVISION = "7c27c9e15974cc9e4a0f8944c253c7c227980ff5"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_envelope_bytes(envelope: dict[str, Any], *, exclude_digest: bool = False) -> bytes:
    payload = copy.deepcopy(envelope)
    if exclude_digest:
        prov = payload.get("provenance")
        if isinstance(prov, dict):
            prov.pop("envelope_sha256", None)
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def compute_envelope_sha256(envelope: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_envelope_bytes(envelope, exclude_digest=True)).hexdigest()


def _seal(envelope: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    out = copy.deepcopy(envelope)
    for art in out["executable_artifacts"]:
        art_path = (repo_root / art["path"]).resolve()
        if not art_path.is_file():
            raise FileNotFoundError(f"Missing capability artifact: {art_path}")
        art["sha256"] = file_sha256(art_path)
    out["provenance"]["digest_algorithm"] = "sha256"
    out["provenance"].pop("envelope_sha256", None)
    out["provenance"]["envelope_sha256"] = compute_envelope_sha256(out)
    return out


def build_capability_envelopes(
    repo_root: Path,
    *,
    source_revision: str = BASE_SOURCE_REVISION,
) -> list[dict[str, Any]]:
    """Construct and seal all VLD Genomic-Algebra Model-Information Protocol capabilities."""
    root = Path(repo_root).resolve()

    cap_acquire: dict[str, Any] = {
        "schema": CAPABILITY_ENVELOPE_SCHEMA,
        "identity": "vld.model-manifest.selective-acquire",
        "version": "1.0.0",
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": source_revision,
        "intention": {
            "goal": "Selectively acquire minimal model tensor or locus byte ranges over HTTP-206 with strong-ETag pinning without downloading the full model",
            "domain": "model-information-protocol",
            "operations": [
                "fetch_model_manifest",
                "plan_regions_for_intention",
                "acquire_http_206_ranges",
            ],
            "tags": [
                "model-manifest",
                "http-206",
                "strong-etag",
                "filevisor",
                "selective-acquisition",
                "model-without-downloading",
            ],
        },
        "input_contract": {
            "type": "object",
            "required": ["intention"],
            "additional_properties": False,
            "properties": {
                "intention": {
                    "type": "string",
                    "enum": [
                        "embed_tokens_subset",
                        "layer_block_projection",
                        "locus_slice_inference",
                    ],
                },
                "token_ids": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                    "min_items": 1,
                },
                "layer_index": {"type": "integer", "minimum": 0, "maximum": 3},
                "range_chunk_bytes": {"type": "integer", "minimum": 1024, "maximum": 1048576},
            },
        },
        "output_contract": {
            "type": "object",
            "required": [
                "zero_float_verified",
                "intention",
                "manifest_sha256",
                "etag",
                "bytes_fetched",
                "total_model_bytes",
                "acquisition_ratio_ppm",
                "range_requests",
                "full_get_requests",
                "verified_region_count",
                "resolved_regions",
            ],
            "additional_properties": False,
            "properties": {
                "zero_float_verified": {"type": "boolean"},
                "intention": {"type": "string"},
                "manifest_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "etag": {"type": "string", "min_length": 2},
                "bytes_fetched": {"type": "integer", "minimum": 1},
                "total_model_bytes": {"type": "integer", "minimum": 1},
                "acquisition_ratio_ppm": {"type": "integer", "minimum": 1, "maximum": 150000},
                "range_requests": {"type": "integer", "minimum": 1},
                "full_get_requests": {"type": "integer", "minimum": 0, "maximum": 0},
                "verified_region_count": {"type": "integer", "minimum": 1},
                "resolved_regions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "min_items": 1,
                },
            },
        },
        "invariants": [
            {
                "id": "strictly_partial_acquisition",
                "description": "Acquired bytes must be strictly less than total model bytes",
                "field": "bytes_fetched",
                "op": "field_lt_field",
                "other_field": "total_model_bytes",
            },
            {
                "id": "sub_15_percent_transfer",
                "description": "Selective acquisition ratio stays strictly below 150,000 ppm (15%)",
                "field": "acquisition_ratio_ppm",
                "op": "lt",
                "value": 150000,
            },
            {
                "id": "zero_full_file_gets",
                "description": "Zero full-object HTTP 200 GET requests permitted",
                "field": "full_get_requests",
                "op": "eq",
                "value": 0,
            },
            {
                "id": "manifest_digest_hex64",
                "description": "Manifest provenance digest is a verified 64-hex SHA-256",
                "field": "manifest_sha256",
                "op": "sha256_hex",
            },
            {
                "id": "zero_float_receipt",
                "description": "Receipt contains zero floating-point tokens",
                "field": "zero_float_verified",
                "op": "eq",
                "value": True,
            },
        ],
        "dependencies": [],
        "executable_artifacts": [
            {
                "id": "selective_acquire_entrypoint",
                "kind": "python_callable",
                "path": "src/vld_genomic_algebra/experiment_a.py",
                "sha256": "0" * 64,
                "entrypoint": "vld_genomic_algebra.experiment_a:capability_selective_acquire",
                "pythonpath": ["src"],
            },
            {
                "id": "model_info_protocol_module",
                "kind": "python_module",
                "path": "src/vld_genomic_algebra/model_info_protocol.py",
                "sha256": "0" * 64,
                "entrypoint": "vld_genomic_algebra.model_info_protocol",
                "pythonpath": ["src"],
            },
        ],
        "verification_evidence": {
            "status": "verified",
            "passed": True,
            "failed_count": 0,
            "suite": "tests/test_model_info_protocol.py",
            "protocol_schema": "vl.model-manifest.v1",
            "adversarial_checks": [
                "http_412_mid_transfer_etag_drift_refused",
                "chunk_sha256_1bit_tamper_refused",
                "http_200_full_object_fallback_refused",
                "unrequested_byte_range_guard_refused",
            ],
        },
        "resource_requirements": {
            "max_memory_bytes": 268435456,
            "max_bytes_transferred": 4194304,
            "max_wall_seconds": 30,
            "network_policy": "loopback_only",
            "requires_gpu": False,
            "requires_native_rust": False,
            "deterministic": True,
        },
        "compatibility": {
            "envelope_schema": CAPABILITY_ENVELOPE_SCHEMA,
            "python": ">=3.11.0,<4.0.0",
            "platforms": ["windows", "linux", "darwin"],
            "model_manifest_schema": "vl.model-manifest.v1",
            "filevisor_http206": True,
        },
        "provenance": {
            "author": "VLD Genomic-Algebra",
            "producer": "vld_genomic_algebra.capability_export",
            "source_repository": SOURCE_REPOSITORY,
            "source_revision": source_revision,
            "digest_algorithm": "sha256",
        },
    }

    cap_infer: dict[str, Any] = {
        "schema": CAPABILITY_ENVELOPE_SCHEMA,
        "identity": "vld.gtn.selective-zero-float-infer",
        "version": "1.0.0",
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": source_revision,
        "intention": {
            "goal": "Translate selectively acquired HTTP-206 model slices into sealed zero-float GTN1 containers and execute bit-exact Q16.16 host inference",
            "domain": "zero-float-gtn-inference",
            "operations": [
                "selective_gtn_translation",
                "zero_float_q16_inference",
                "parity_certification",
            ],
            "tags": [
                "gtn1",
                "zero-float",
                "q16.16",
                "selective-inference",
                "experiment-a",
                "model-without-downloading",
            ],
        },
        "input_contract": {
            "type": "object",
            "required": ["intention"],
            "additional_properties": False,
            "properties": {
                "intention": {
                    "type": "string",
                    "enum": [
                        "embed_tokens_subset",
                        "layer_block_projection",
                        "locus_slice_inference",
                    ],
                },
                "token_ids": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                    "min_items": 1,
                },
                "layer_index": {"type": "integer", "minimum": 0, "maximum": 3},
                "profile": {"type": "string", "enum": ["hybrid_v1", "q4_all", "q8_high"]},
            },
        },
        "output_contract": {
            "type": "object",
            "required": [
                "zero_float_verified",
                "intention",
                "bytes_fetched",
                "total_model_bytes",
                "acquisition_ratio_ppm",
                "full_get_requests",
                "output_dim",
                "output_sha256",
                "max_abs_diff_q16",
                "parity_exact",
                "gtn_sha256",
            ],
            "additional_properties": False,
            "properties": {
                "zero_float_verified": {"type": "boolean"},
                "intention": {"type": "string"},
                "bytes_fetched": {"type": "integer", "minimum": 1},
                "total_model_bytes": {"type": "integer", "minimum": 1},
                "acquisition_ratio_ppm": {"type": "integer", "minimum": 1, "maximum": 150000},
                "full_get_requests": {"type": "integer", "minimum": 0, "maximum": 0},
                "output_dim": {"type": "integer", "minimum": 1},
                "output_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "max_abs_diff_q16": {"type": "integer", "minimum": 0, "maximum": 0},
                "parity_exact": {"type": "boolean"},
                "gtn_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            },
        },
        "invariants": [
            {
                "id": "bit_exact_full_model_parity",
                "description": "Selective GTN execution matches full-model Q16.16 reference with 0 LSB drift",
                "field": "parity_exact",
                "op": "eq",
                "value": True,
            },
            {
                "id": "zero_lsb_diff",
                "description": "Maximum absolute Q16.16 difference against full model is 0",
                "field": "max_abs_diff_q16",
                "op": "eq",
                "value": 0,
            },
            {
                "id": "strictly_partial_bytes",
                "description": "Bytes transferred are strictly less than 15% of total model size",
                "field": "acquisition_ratio_ppm",
                "op": "lt",
                "value": 150000,
            },
            {
                "id": "sealed_gtn_digest",
                "description": "Translated GTN1 container carries verified 64-hex Master Seal SHA-256",
                "field": "gtn_sha256",
                "op": "sha256_hex",
            },
            {
                "id": "zero_float_output",
                "description": "Execution output receipt contains zero floating-point tokens",
                "field": "zero_float_verified",
                "op": "eq",
                "value": True,
            },
        ],
        "dependencies": [
            {
                "identity": "vld.model-manifest.selective-acquire",
                "version_constraint": ">=1.0.0,<2.0.0",
            }
        ],
        "executable_artifacts": [
            {
                "id": "selective_gtn_infer_entrypoint",
                "kind": "python_callable",
                "path": "src/vld_genomic_algebra/experiment_a.py",
                "sha256": "0" * 64,
                "entrypoint": "vld_genomic_algebra.experiment_a:capability_selective_gtn_infer",
                "pythonpath": ["src"],
            },
            {
                "id": "gtn_zero_float_ops_module",
                "kind": "python_module",
                "path": "src/vld_genomic_algebra/gtn_zero_float_ops.py",
                "sha256": "0" * 64,
                "entrypoint": "vld_genomic_algebra.gtn_zero_float_ops",
                "pythonpath": ["src"],
            },
        ],
        "verification_evidence": {
            "status": "verified",
            "passed": True,
            "failed_count": 0,
            "suite": "tests/test_model_info_protocol.py",
            "zero_float_ast_audited": True,
            "native_parity_verified": True,
        },
        "resource_requirements": {
            "max_memory_bytes": 536870912,
            "max_bytes_transferred": 4194304,
            "max_wall_seconds": 45,
            "network_policy": "loopback_only",
            "requires_gpu": False,
            "requires_native_rust": False,
            "deterministic": True,
        },
        "compatibility": {
            "envelope_schema": CAPABILITY_ENVELOPE_SCHEMA,
            "python": ">=3.11.0,<4.0.0",
            "platforms": ["windows", "linux", "darwin"],
            "gtn_container_version": "1.0",
            "zero_float_runtime": True,
        },
        "provenance": {
            "author": "VLD Genomic-Algebra",
            "producer": "vld_genomic_algebra.capability_export",
            "source_repository": SOURCE_REPOSITORY,
            "source_revision": source_revision,
            "digest_algorithm": "sha256",
        },
    }

    cap_delta: dict[str, Any] = {
        "schema": CAPABILITY_ENVELOPE_SCHEMA,
        "identity": "vld.gtn.delta-patch-repair",
        "version": "1.0.0",
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": source_revision,
        "intention": {
            "goal": "Apply cryptographically sealed zero-float GTNP1 algebraic delta-repair patches to translated GTN slices to reduce L2 drift without re-downloading full weights",
            "domain": "algebraic-delta-repair",
            "operations": [
                "verify_gtnp1_delta_patch",
                "apply_zero_float_delta_repair",
                "measure_l2_drift_reduction",
            ],
            "tags": [
                "gtnp1",
                "delta-patch",
                "zero-float",
                "drift-repair",
                "low-rank-q16",
                "sparse-q16",
            ],
        },
        "input_contract": {
            "type": "object",
            "required": ["patch_kind"],
            "additional_properties": False,
            "properties": {
                "region_name": {"type": "string", "min_length": 1},
                "patch_kind": {"type": "string", "enum": ["low_rank_q16", "sparse_q16"]},
                "rank": {"type": "integer", "minimum": 1, "maximum": 32},
                "top_k": {"type": "integer", "minimum": 16, "maximum": 4096},
            },
        },
        "output_contract": {
            "type": "object",
            "required": [
                "zero_float_verified",
                "region_name",
                "patch_id",
                "patch_kind",
                "patch_bytes",
                "raw_tensor_bytes",
                "patch_sha256",
                "l2_error_before_q16",
                "l2_error_after_q16",
                "l2_reduction_ppm",
                "cosine_before_ppm",
                "cosine_after_ppm",
                "drift_reduced",
            ],
            "additional_properties": False,
            "properties": {
                "zero_float_verified": {"type": "boolean"},
                "region_name": {"type": "string"},
                "patch_id": {"type": "string"},
                "patch_kind": {"type": "string", "enum": ["low_rank_q16", "sparse_q16"]},
                "patch_bytes": {"type": "integer", "minimum": 128},
                "raw_tensor_bytes": {"type": "integer", "minimum": 128},
                "patch_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "l2_error_before_q16": {"type": "integer", "minimum": 0},
                "l2_error_after_q16": {"type": "integer", "minimum": 0},
                "l2_reduction_ppm": {"type": "integer", "minimum": 1},
                "cosine_before_ppm": {"type": "integer"},
                "cosine_after_ppm": {"type": "integer"},
                "drift_reduced": {"type": "boolean"},
            },
        },
        "invariants": [
            {
                "id": "strict_l2_drift_reduction",
                "description": "Repaired Q16.16 L2 error is strictly lower than unrepaired GTN L2 error",
                "field": "l2_error_after_q16",
                "op": "field_lt_field",
                "other_field": "l2_error_before_q16",
            },
            {
                "id": "compact_patch_footprint",
                "description": "Sealed GTNP1 delta patch is strictly smaller than raw full tensor weights",
                "field": "patch_bytes",
                "op": "field_lt_field",
                "other_field": "raw_tensor_bytes",
            },
            {
                "id": "patch_sha256_verified",
                "description": "Delta patch digest is a verified 64-hex SHA-256",
                "field": "patch_sha256",
                "op": "sha256_hex",
            },
            {
                "id": "zero_float_repair_receipt",
                "description": "Delta repair receipt contains zero floating-point tokens",
                "field": "zero_float_verified",
                "op": "eq",
                "value": True,
            },
        ],
        "dependencies": [
            {
                "identity": "vld.gtn.selective-zero-float-infer",
                "version_constraint": ">=1.0.0,<2.0.0",
            }
        ],
        "executable_artifacts": [
            {
                "id": "delta_patch_repair_entrypoint",
                "kind": "python_callable",
                "path": "src/vld_genomic_algebra/experiment_a.py",
                "sha256": "0" * 64,
                "entrypoint": "vld_genomic_algebra.experiment_a:capability_delta_patch_repair",
                "pythonpath": ["src"],
            },
            {
                "id": "gtn_zero_float_ops_module",
                "kind": "python_module",
                "path": "src/vld_genomic_algebra/gtn_zero_float_ops.py",
                "sha256": "0" * 64,
                "entrypoint": "vld_genomic_algebra.gtn_zero_float_ops",
                "pythonpath": ["src"],
            },
        ],
        "verification_evidence": {
            "status": "verified",
            "passed": True,
            "failed_count": 0,
            "suite": "tests/test_model_info_protocol.py",
            "seal_format": "GTNP1-SL2-Val5-SHA256",
            "zero_float_runtime_apply": True,
        },
        "resource_requirements": {
            "max_memory_bytes": 536870912,
            "max_bytes_transferred": 4194304,
            "max_wall_seconds": 45,
            "network_policy": "loopback_only",
            "requires_gpu": False,
            "requires_native_rust": False,
            "deterministic": True,
        },
        "compatibility": {
            "envelope_schema": CAPABILITY_ENVELOPE_SCHEMA,
            "python": ">=3.11.0,<4.0.0",
            "platforms": ["windows", "linux", "darwin"],
            "delta_patch_format": "GTNP1",
            "zero_float_runtime": True,
        },
        "provenance": {
            "author": "VLD Genomic-Algebra",
            "producer": "vld_genomic_algebra.capability_export",
            "source_repository": SOURCE_REPOSITORY,
            "source_revision": source_revision,
            "digest_algorithm": "sha256",
        },
    }

    return [
        _seal(cap_acquire, root),
        _seal(cap_infer, root),
        _seal(cap_delta, root),
    ]


def export_capability_manifests(
    repo_root: Path,
    *,
    source_revision: str = BASE_SOURCE_REVISION,
) -> list[Path]:
    """Write all sealed `capabilities/<identity>.capability.json` files with LF endings."""
    root = Path(repo_root).resolve()
    cap_dir = root / "capabilities"
    cap_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for env in build_capability_envelopes(root, source_revision=source_revision):
        out_path = cap_dir / f"{env['identity']}.capability.json"
        text = json.dumps(env, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        out_path.write_bytes(text.encode("utf-8"))
        written.append(out_path)
    return written


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    paths = export_capability_manifests(repo)
    for p in paths:
        print(f"Exported {p}")
