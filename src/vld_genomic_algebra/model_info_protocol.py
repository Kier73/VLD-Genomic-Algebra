"""Addressable Model-Information Protocol (`vl.model-manifest.v1`) & Selective HTTP-206 Acquisition.

Implements Milestone 2 & Experiment A ("Model Without Downloading"):
  intention -> vl.model-manifest.v1 -> minimal dependency-closed region plan
  -> FileVisor-compatible HTTP-206 Range + strong-ETag (If-Match) acquisition
  -> zero-float GTN1 translation & verification -> bit-exact Q16.16 host inference
  -> optional cryptographically sealed GTNP1 algebraic delta-patch repair.

Every remote acquisition enforces fail-closed invariants:
  - Strong ETag (`If-Match`) pinning; HTTP 412 revision drift aborts immediately.
  - Zero full-file GET fallback; HTTP 200 on a Range request aborts immediately.
  - Strict unrequested byte-range guard; bytes outside the plan are never requested.
  - Exact SHA-256 verification on every acquired region/row + (I*)^8 & 5-adic seals.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import mmap
import os
import re
import struct
import tempfile
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self
from urllib.parse import urljoin, urlsplit

import numpy as np

from .compiler import (
    VALID_PROFILES,
    compile_safetensors_to_gtn,
    decode_raw_to_f32,
    dtype_itemsize,
    find_norm_absorptions,
    parse_safetensors_header,
)
from .gtn_zero_float_ops import (
    apply_delta_patch_q16,
    codec_row_stride_bytes,
    cosine_ppm_q16_vec,
    decode_gtn_single_row_q16,
    execute_embed_subset_pool_project_q16,
    execute_gtn_locus_matvec_q16,
    execute_norm_and_projection_q16,
    l2_error_q16,
    pack_low_rank_delta_patch_q16,
    pack_sparse_delta_patch_q16,
    verify_and_unpack_delta_patch,
    verify_gtn_locus_payload,
)
from .integrity import (
    CODEC_ABSORBED_DPLUS,
    CODEC_DUAL_CONSENSUS_Q4,
    CODEC_EXACT_Q16,
    CODEC_FWHT_Q4G32,
    CODEC_FWHT_Q8G32,
    CODEC_FWHT_TERNARY5,
    CODEC_NAMES,
    GTN_MAGIC,
    SEED_PRIMARY,
    SEED_SECONDARY,
    verify_compiled_gtn_container,
)
from .luts import load_integer_luts
from .ribosome import deterministic_test_input_q16

MANIFEST_SCHEMA = "vl.model-manifest.v1"
CANONICALIZATION_RULE = "rfc8785-sorted-compact-ascii"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTENT_RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")
_RANGE_HEADER_RE = re.compile(r"^bytes=(\d+)-(\d+)$")

_VALID_FORMATS = frozenset({"safetensors", "gtn1"})
_VALID_REPRS = frozenset({"bf16", "fp32", "fp16", "gtn_q8", "gtn_hybrid", "gtn_q4", "gtn_exact_q16"})
_VALID_EXEC_MODES = frozenset({
    "embed_tokens_subset",
    "layer_block_projection",
    "locus_slice_inference",
})
_VALID_PATCH_KINDS = frozenset({"low_rank_q16", "sparse_q16"})


# ---------------------------------------------------------------------------
# Fail-Closed Protocol Exception Hierarchy
# ---------------------------------------------------------------------------
class ModelProtocolError(ValueError):
    """Base error for all fail-closed Model-Information Protocol violations."""


class ManifestValidationError(ModelProtocolError):
    """A vl.model-manifest.v1 document failed structural, DAG, or digest verification."""


class RevisionDriftError(ModelProtocolError):
    """Remote revision drifted (HTTP 412 Precondition Failed or mismatched ETag/length)."""


class FullObjectFallbackError(ModelProtocolError):
    """Remote server returned HTTP 200 instead of HTTP 206; full download refused."""


class ChunkIntegrityError(ModelProtocolError):
    """Acquired byte range failed SHA-256, (I*)^8, or 5-adic verification."""


class UnrequestedRangeError(ModelProtocolError):
    """Client attempted to fetch bytes outside the planned minimal acquisition intervals."""


class ProtocolIntegrityError(ModelProtocolError):
    """HTTP range response violated protocol headers, coordinates, or budget bounds."""


# ---------------------------------------------------------------------------
# Canonical Zero-Float JSON & Digest Helpers
# ---------------------------------------------------------------------------
def _assert_no_floats(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        raise ManifestValidationError(f"Floating-point value forbidden at {path}: {obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ManifestValidationError(f"Non-string JSON key at {path}: {k!r}")
            _assert_no_floats(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_floats(item, f"{path}[{idx}]")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize obj as deterministic compact ASCII JSON, refusing any float values."""
    _assert_no_floats(obj)
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def compute_manifest_sha256(manifest: dict[str, Any]) -> str:
    """Compute canonical SHA-256 of vl.model-manifest.v1 excluding provenance.manifest_sha256."""
    clone = json.loads(json.dumps(manifest, allow_nan=False))
    prov = clone.get("provenance")
    if isinstance(prov, dict):
        prov.pop("manifest_sha256", None)
    return hashlib.sha256(
        MANIFEST_SCHEMA.encode("ascii") + b"\x00" + canonical_json_bytes(clone)
    ).hexdigest()


def parse_json_no_floats(raw: bytes | str) -> Any:
    """Parse JSON while strictly rejecting floating-point tokens and NaN/Infinity."""
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray, memoryview)) else raw

    def _reject(tok: str) -> None:
        raise ManifestValidationError(f"Floating-point JSON token forbidden: {tok!r}")

    return json.loads(text, parse_float=_reject, parse_constant=_reject)


def is_strong_etag(etag: str | None) -> bool:
    return isinstance(etag, str) and len(etag) >= 2 and not etag.startswith("W/")


# ---------------------------------------------------------------------------
# Fail-Closed Validation for vl.model-manifest.v1
# ---------------------------------------------------------------------------
def validate_model_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate vl.model-manifest.v1 (schema, zero-float, bounds, DAG, digest)."""
    if not isinstance(manifest, dict):
        raise ManifestValidationError("Manifest root must be a JSON object")
    _assert_no_floats(manifest)

    required_top = (
        "schema",
        "contains_float",
        "model_id",
        "model_version",
        "format",
        "artifact",
        "precision",
        "dependencies",
        "regions",
        "delta_patches",
        "capability_routing",
        "provenance",
    )
    for key in required_top:
        if key not in manifest:
            raise ManifestValidationError(f"Missing required manifest field: {key!r}")

    if manifest["schema"] != MANIFEST_SCHEMA:
        raise ManifestValidationError(f"Unsupported manifest schema: {manifest['schema']!r}")
    if manifest["contains_float"] is not False:
        raise ManifestValidationError("manifest.contains_float must be boolean False")
    if not isinstance(manifest["model_id"], str) or not manifest["model_id"]:
        raise ManifestValidationError("model_id must be a non-empty string")
    if not isinstance(manifest["model_version"], str) or not manifest["model_version"]:
        raise ManifestValidationError("model_version must be a non-empty string")
    if manifest["format"] not in _VALID_FORMATS:
        raise ManifestValidationError(f"Unsupported model format: {manifest['format']!r}")

    artifact = manifest["artifact"]
    if not isinstance(artifact, dict):
        raise ManifestValidationError("artifact must be an object")
    total_bytes = artifact.get("total_bytes")
    if type(total_bytes) is not int or total_bytes < 1:
        raise ManifestValidationError("artifact.total_bytes must be a positive integer")
    etag = artifact.get("revision_etag")
    strength = artifact.get("revision_strength")
    if not isinstance(etag, str) or len(etag) < 2:
        raise ManifestValidationError("artifact.revision_etag must be a non-empty string")
    if strength not in ("strong", "weak"):
        raise ManifestValidationError("artifact.revision_strength must be 'strong' or 'weak'")
    if strength == "strong" and not is_strong_etag(etag):
        raise ManifestValidationError("artifact.revision_etag is weak despite strong strength")
    art_sha = artifact.get("artifact_sha256")
    if not isinstance(art_sha, str) or not _HEX64_RE.fullmatch(art_sha):
        raise ManifestValidationError("artifact.artifact_sha256 must be 64-char lowercase hex")
    for int_field in ("header_offset", "header_length", "data_base"):
        val = artifact.get(int_field)
        if type(val) is not int or val < 0 or val > total_bytes:
            raise ManifestValidationError(f"artifact.{int_field} out of bounds")
    if artifact["header_offset"] + artifact["header_length"] > total_bytes:
        raise ManifestValidationError("artifact header range exceeds total_bytes")

    precision = manifest["precision"]
    if not isinstance(precision, dict) or precision.get("contains_float") is not False:
        raise ManifestValidationError("precision object invalid or contains_float != False")
    if precision.get("runtime_fixed_point") != "Q16.16":
        raise ManifestValidationError("precision.runtime_fixed_point must be 'Q16.16'")

    deps_meta = manifest["dependencies"]
    if not isinstance(deps_meta, dict) or not isinstance(deps_meta.get("runtime"), str):
        raise ManifestValidationError("dependencies metadata invalid")

    regions = manifest["regions"]
    if not isinstance(regions, list) or not regions:
        raise ManifestValidationError("regions must be a non-empty list")

    region_map: dict[str, dict[str, Any]] = {}
    for idx, reg in enumerate(regions):
        if not isinstance(reg, dict):
            raise ManifestValidationError(f"regions[{idx}] must be an object")
        name = reg.get("name")
        if not isinstance(name, str) or not name:
            raise ManifestValidationError(f"regions[{idx}].name must be non-empty string")
        if name in region_map:
            raise ManifestValidationError(f"Duplicate region name: {name!r}")
        off = reg.get("offset")
        length = reg.get("length")
        if type(off) is not int or type(length) is not int or off < 0 or length < 0:
            raise ManifestValidationError(f"Invalid offset/length for region {name!r}")
        if off + length > total_bytes:
            raise ManifestValidationError(
                f"Region {name!r} byte interval [{off}, {off + length}) exceeds total_bytes {total_bytes}"
            )
        r_sha = reg.get("sha256")
        if not isinstance(r_sha, str) or not _HEX64_RE.fullmatch(r_sha):
            raise ManifestValidationError(f"Region {name!r} sha256 invalid")
        shape = reg.get("shape")
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ManifestValidationError(f"Region {name!r} shape invalid")
        if reg.get("representation") not in _VALID_REPRS:
            raise ManifestValidationError(f"Region {name!r} unsupported representation")
        if not isinstance(reg.get("dtype"), str) or not reg["dtype"]:
            raise ManifestValidationError(f"Region {name!r} dtype invalid")
        r_deps = reg.get("dependencies")
        if not isinstance(r_deps, list) or any(not isinstance(d, str) or not d for d in r_deps):
            raise ManifestValidationError(f"Region {name!r} dependencies must be list[str]")
        if reg.get("row_addressable"):
            stride = reg.get("row_stride_bytes")
            if type(stride) is not int or stride < 1 or not shape:
                raise ManifestValidationError(f"Region {name!r} row_stride_bytes invalid")
            if shape[0] * stride != length:
                raise ManifestValidationError(
                    f"Region {name!r} shape[0]*row_stride_bytes != length"
                )
        row_idx = reg.get("row_sha256_index")
        if row_idx is not None:
            if not isinstance(row_idx, dict):
                raise ManifestValidationError(f"Region {name!r} row_sha256_index must be object")
            for rk, rv in row_idx.items():
                if not rk.isdigit() or not isinstance(rv, str) or not _HEX64_RE.fullmatch(rv):
                    raise ManifestValidationError(f"Region {name!r} malformed row_sha256_index entry")
        gtn_locus = reg.get("gtn_locus")
        if gtn_locus is not None:
            if not isinstance(gtn_locus, dict):
                raise ManifestValidationError(f"Region {name!r} gtn_locus must be object")
            seal = gtn_locus.get("istar8_seal")
            if not isinstance(seal, list) or len(seal) != 8 or any(type(w) is not int for w in seal):
                raise ManifestValidationError(f"Region {name!r} gtn_locus.istar8_seal invalid")
        region_map[name] = reg

    # Validate region dependency DAG (missing deps & cycles fail closed)
    visit_state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def _dfs(node: str) -> None:
        st = visit_state.get(node, 0)
        if st == 1:
            raise ManifestValidationError(f"Dependency cycle detected involving region {node!r}")
        if st == 2:
            return
        visit_state[node] = 1
        for dep in region_map[node]["dependencies"]:
            if dep not in region_map:
                raise ManifestValidationError(
                    f"Region {node!r} depends on missing region {dep!r}"
                )
            _dfs(dep)
        visit_state[node] = 2

    for rname in region_map:
        _dfs(rname)

    # Validate delta patches
    delta_patches = manifest["delta_patches"]
    if not isinstance(delta_patches, list):
        raise ManifestValidationError("delta_patches must be a list")
    patch_map: dict[str, dict[str, Any]] = {}
    for idx, patch in enumerate(delta_patches):
        if not isinstance(patch, dict):
            raise ManifestValidationError(f"delta_patches[{idx}] must be an object")
        pid = patch.get("patch_id")
        if not isinstance(pid, str) or not pid or pid in patch_map:
            raise ManifestValidationError(f"delta_patches[{idx}] invalid or duplicate patch_id")
        target_reg = patch.get("target_region")
        if target_reg not in region_map:
            raise ManifestValidationError(
                f"delta_patch {pid!r} targets unknown region {target_reg!r}"
            )
        if patch.get("patch_kind") not in _VALID_PATCH_KINDS:
            raise ManifestValidationError(f"delta_patch {pid!r} unsupported patch_kind")
        for hf in ("sha256", "target_locus_sha256"):
            hv = patch.get(hf)
            if not isinstance(hv, str) or not _HEX64_RE.fullmatch(hv):
                raise ManifestValidationError(f"delta_patch {pid!r} invalid {hf}")
        patch_map[pid] = patch

    # Validate capability routing table
    routing = manifest["capability_routing"]
    if not isinstance(routing, dict) or not routing:
        raise ManifestValidationError("capability_routing must be a non-empty object")
    for intent_name, route in routing.items():
        if not isinstance(route, dict):
            raise ManifestValidationError(f"capability_routing[{intent_name!r}] must be an object")
        if route.get("execution_mode") not in _VALID_EXEC_MODES:
            raise ManifestValidationError(
                f"capability_routing[{intent_name!r}] unsupported execution_mode"
            )
        req_regs = route.get("required_regions")
        if not isinstance(req_regs, list) or not req_regs:
            raise ManifestValidationError(
                f"capability_routing[{intent_name!r}].required_regions must be non-empty"
            )
        for rn in req_regs:
            if rn not in region_map:
                raise ManifestValidationError(
                    f"capability_routing[{intent_name!r}] references unknown region {rn!r}"
                )
        if route.get("supports_row_slicing"):
            rs_reg = route.get("row_sliced_region")
            if rs_reg not in region_map or not region_map[rs_reg].get("row_addressable"):
                raise ManifestValidationError(
                    f"capability_routing[{intent_name!r}] invalid row_sliced_region {rs_reg!r}"
                )
        for pid in route.get("optional_delta_patches", []):
            if pid not in patch_map:
                raise ManifestValidationError(
                    f"capability_routing[{intent_name!r}] references unknown delta patch {pid!r}"
                )

    # Validate provenance and exact manifest_sha256
    prov = manifest["provenance"]
    if not isinstance(prov, dict):
        raise ManifestValidationError("provenance must be an object")
    if prov.get("canonicalization") != CANONICALIZATION_RULE:
        raise ManifestValidationError("provenance.canonicalization mismatch")
    declared_sha = prov.get("manifest_sha256")
    if not isinstance(declared_sha, str) or not _HEX64_RE.fullmatch(declared_sha):
        raise ManifestValidationError("provenance.manifest_sha256 invalid")
    expected_sha = compute_manifest_sha256(manifest)
    if declared_sha != expected_sha:
        raise ManifestValidationError(
            f"Manifest tamper detected: declared {declared_sha} != computed {expected_sha}"
        )

    return manifest


# ---------------------------------------------------------------------------
# Manifest Builders (Real Safetensors & Real GTN1 Containers)
# ---------------------------------------------------------------------------
def _dtype_to_repr_and_bpp(dtype: str) -> tuple[str, int]:
    d = dtype.upper()
    if d == "BF16":
        return "bf16", 1600
    if d == "F16":
        return "fp16", 1600
    if d == "F32":
        return "fp32", 3200
    raise ValueError(f"Unsupported safetensors dtype: {dtype!r}")


def _gtn_codec_to_repr_and_bpp(codec_id: int) -> tuple[str, int]:
    if codec_id == CODEC_FWHT_Q8G32:
        return "gtn_q8", 900
    if codec_id == CODEC_FWHT_Q4G32:
        return "gtn_q4", 500
    if codec_id == CODEC_DUAL_CONSENSUS_Q4:
        return "gtn_hybrid", 1000
    if codec_id == CODEC_FWHT_TERNARY5:
        return "gtn_hybrid", 275
    if codec_id == CODEC_EXACT_Q16:
        return "gtn_exact_q16", 3200
    return "gtn_hybrid", 0


def _infer_region_dependencies(
    region_names: Sequence[str],
    absorbed_norms: dict[str, str],
) -> dict[str, list[str]]:
    """Build deterministic tensor dependency edges (Theorem D+ norm + layer input norm)."""
    name_set = set(region_names)
    proj_to_norm = {proj: norm for norm, proj in absorbed_norms.items()}
    deps: dict[str, list[str]] = {n: [] for n in region_names}

    for name in region_names:
        if name in proj_to_norm and proj_to_norm[name] in name_set:
            deps[name].append(proj_to_norm[name])
        # Layer attention projections depend on their layer's input_layernorm when present
        m = re.match(r"^(.*\.layers\.\d+)\.self_attn\.(q_proj|k_proj|v_proj)\.weight$", name)
        if m:
            ln_name = f"{m.group(1)}.input_layernorm.weight"
            if ln_name in name_set and ln_name != name:
                deps[name].append(ln_name)
    return deps


def _build_default_capability_routing(
    region_map: dict[str, dict[str, Any]],
    delta_patches: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Construct canonical intention -> minimal-region routing table."""
    routing: dict[str, dict[str, Any]] = {}
    patch_by_region: dict[str, list[str]] = {}
    for p in delta_patches:
        patch_by_region.setdefault(p["target_region"], []).append(p["patch_id"])

    # 1. embed_tokens_subset
    embed_name = next((n for n in sorted(region_map) if n.endswith("embed_tokens.weight")), None)
    proj_name = next(
        (n for n in sorted(region_map) if n.endswith("embedding_projection.weight")), None
    )
    if embed_name is not None:
        req = [embed_name]
        if proj_name is not None:
            req.append(proj_name)
        entry: dict[str, Any] = {
            "description": "Acquire only requested token rows from embed_tokens plus optional projection",
            "execution_mode": "embed_tokens_subset",
            "required_regions": req,
            "supports_row_slicing": bool(region_map[embed_name].get("row_addressable")),
        }
        if region_map[embed_name].get("row_addressable"):
            entry["row_sliced_region"] = embed_name
        opt_patches: list[str] = []
        for rn in req:
            opt_patches.extend(patch_by_region.get(rn, []))
        if opt_patches:
            entry["optional_delta_patches"] = sorted(set(opt_patches))
        routing["embed_tokens_subset"] = entry

    # 2. layer_block_projection
    q_proj = next(
        (n for n in sorted(region_map) if "layers.0.self_attn.q_proj.weight" in n),
        None,
    )
    if q_proj is None:
        q_proj = next(
            (n for n in sorted(region_map) if "self_attn.q_proj.weight" in n),
            proj_name,
        )
    if q_proj is not None:
        entry = {
            "description": "Acquire a single targeted layer projection and its input RMSNorm dependency",
            "execution_mode": "layer_block_projection",
            "required_regions": [q_proj],
            "supports_row_slicing": False,
        }
        if patch_by_region.get(q_proj):
            entry["optional_delta_patches"] = sorted(patch_by_region[q_proj])
        routing["layer_block_projection"] = entry

    # 3. locus_slice_inference
    slice_target = proj_name or next(
        (
            n
            for n in sorted(region_map)
            if len(region_map[n]["shape"]) == 2 and region_map[n]["length"] > 0
        ),
        min(region_map),
    )
    entry = {
        "description": "Acquire a single named tensor/locus slice and execute verified zero-float matvec",
        "execution_mode": "locus_slice_inference",
        "required_regions": [slice_target],
        "supports_row_slicing": False,
    }
    if patch_by_region.get(slice_target):
        entry["optional_delta_patches"] = sorted(patch_by_region[slice_target])
    routing["locus_slice_inference"] = entry

    return routing


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest_from_safetensors(
    safetensors_path: Path,
    *,
    model_id: str = "vld-eg2-safetensors",
    model_version: str = "1.0.0",
    gtn_profile: str = "hybrid_v1",
    source_uri: str = "http://127.0.0.1/model",
    source_revision: str | None = None,
    row_index_tokens: Sequence[int] | None = None,
    delta_patches: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Index a real Safetensors binary checkpoint into a signed vl.model-manifest.v1."""
    if gtn_profile not in VALID_PROFILES:
        raise ValueError(f"Unsupported gtn_profile: {gtn_profile!r}")
    path = Path(safetensors_path)
    total_bytes = path.stat().st_size
    artifact_sha = _sha256_file_stream(path)
    etag = f'"{artifact_sha[:32]}"'
    luts_sha = load_integer_luts()["lut_sha256"]

    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            header, data_base = parse_safetensors_header(mm)
            header_length = data_base - 8
            tensor_names = sorted(k for k in header if k != "__metadata__")
            absorbed_norms = find_norm_absorptions(tensor_names, header)
            dep_map = _infer_region_dependencies(tensor_names, absorbed_norms)

            regions: list[dict[str, Any]] = []
            default_repr = "bf16"
            for name in tensor_names:
                meta = header[name]
                dtype = str(meta["dtype"])
                shape = [int(d) for d in meta["shape"]]
                off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                abs_off = data_base + off0
                length = off1 - off0
                raw_view = memoryview(mm)[abs_off : abs_off + length]
                r_sha = hashlib.sha256(raw_view).hexdigest()
                repr_tag, bpp_x100 = _dtype_to_repr_and_bpp(dtype)
                default_repr = repr_tag

                reg: dict[str, Any] = {
                    "name": name,
                    "offset": abs_off,
                    "length": length,
                    "sha256": r_sha,
                    "shape": shape,
                    "dtype": dtype.lower(),
                    "representation": repr_tag,
                    "precision": {
                        "storage_dtype": dtype,
                        "bits_per_param_x100": bpp_x100,
                    },
                    "dependencies": dep_map[name],
                }
                if len(shape) == 2 and shape[0] >= 1 and shape[1] >= 1:
                    itemsize = dtype_itemsize(dtype)
                    row_stride = shape[1] * itemsize
                    if shape[0] * row_stride == length:
                        reg["row_addressable"] = True
                        reg["row_stride_bytes"] = row_stride
                        if "embed_tokens" in name and row_index_tokens:
                            row_hashes: dict[str, str] = {}
                            for tid in sorted({int(t) for t in row_index_tokens}):
                                if 0 <= tid < shape[0]:
                                    r_s = tid * row_stride
                                    row_hashes[str(tid)] = hashlib.sha256(
                                        raw_view[r_s : r_s + row_stride]
                                    ).hexdigest()
                            if row_hashes:
                                reg["row_sha256_index"] = row_hashes
                raw_view.release()
                regions.append(reg)
        finally:
            mm.close()

    region_map = {r["name"]: r for r in regions}
    patches_list = list(delta_patches) if delta_patches else []
    routing = _build_default_capability_routing(region_map, patches_list)

    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "contains_float": False,
        "model_id": model_id,
        "model_version": model_version,
        "format": "safetensors",
        "artifact": {
            "filename": path.name,
            "total_bytes": int(total_bytes),
            "revision_etag": etag,
            "revision_strength": "strong",
            "artifact_sha256": artifact_sha,
            "header_offset": 0,
            "header_length": int(8 + header_length),
            "data_base": int(data_base),
            "seed_primary": SEED_PRIMARY,
            "seed_secondary": SEED_SECONDARY,
        },
        "precision": {
            "default_representation": default_repr,
            "gtn_profile": gtn_profile,
            "runtime_fixed_point": "Q16.16",
            "contains_float": False,
        },
        "dependencies": {
            "runtime": "vld-genomic-algebra>=1.1.0",
            "codecs": ["EXACT_Q16", "FWHT_Q4G32", "FWHT_Q8G32", "FWHT_TERNARY5", "DUAL_CONSENSUS_Q4"],
            "luts_sha256": luts_sha,
        },
        "regions": regions,
        "delta_patches": patches_list,
        "capability_routing": routing,
        "provenance": {
            "source_uri": source_uri,
            "source_revision": source_revision or artifact_sha,
            "created_by": "vld_genomic_algebra.model_info_protocol",
            "canonicalization": CANONICALIZATION_RULE,
            "manifest_sha256": "0" * 64,
        },
    }
    manifest["provenance"]["manifest_sha256"] = compute_manifest_sha256(manifest)
    return validate_model_manifest(manifest)


def build_manifest_from_gtn(
    gtn_path: Path,
    *,
    model_id: str = "vld-eg2-gtn1",
    model_version: str = "1.0.0",
    source_uri: str = "http://127.0.0.1/model",
    source_revision: str | None = None,
    row_index_tokens: Sequence[int] | None = None,
    delta_patches: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Index a real compiled GTN1 (.gtn) container into a signed vl.model-manifest.v1."""
    path = Path(gtn_path)
    total_bytes = path.stat().st_size
    artifact_sha = _sha256_file_stream(path)
    etag = f'"{artifact_sha[:32]}"'
    luts_sha = load_integer_luts()["lut_sha256"]

    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if total_bytes < 128 or mm[:8] != GTN_MAGIC:
                raise ManifestValidationError("Not a valid GTN1 container")
            hdr_len = struct.unpack_from("<Q", mm, 8)[0]
            arena_base = 16 + int(hdr_len)
            gtn_manifest = parse_json_no_floats(mm[16:arena_base])
            chromosomes = gtn_manifest["chromosomes"]
            profile = str(gtn_manifest.get("profile", "hybrid_v1"))
            seed_primary = int(gtn_manifest.get("seed_primary", SEED_PRIMARY))
            seed_secondary = int(gtn_manifest.get("seed_secondary", SEED_SECONDARY))

            names = [str(c["name"]) for c in chromosomes]
            absorbed: dict[str, str] = {}
            for c in chromosomes:
                if c.get("absorbed_into"):
                    absorbed[str(c["name"])] = str(c["absorbed_into"])
            dep_map = _infer_region_dependencies(names, absorbed)

            regions: list[dict[str, Any]] = []
            codec_set: set[str] = set()
            for loc in chromosomes:
                name = str(loc["name"])
                cid = int(loc["codec_id"])
                codec_name = str(loc["codec"])
                codec_set.add(codec_name)
                abs_off = arena_base + int(loc["arena_offset"])
                plen = int(loc["payload_bytes"])
                raw_view = memoryview(mm)[abs_off : abs_off + plen]
                r_sha = hashlib.sha256(raw_view).hexdigest()
                repr_tag, bpp_x100 = _gtn_codec_to_repr_and_bpp(cid)
                shape = [int(d) for d in loc["shape"]]
                rows = int(loc["rows"])
                cols = int(loc["cols"])
                cols_pad = int(loc["cols_padded"])
                blk = int(loc["block_size"])

                gtn_locus: dict[str, Any] = {
                    "codec_id": cid,
                    "codec": codec_name,
                    "rows": rows,
                    "cols": cols,
                    "cols_padded": cols_pad,
                    "block_size": blk,
                    "istar8_seal": [int(w) for w in loc["istar8_seal"]],
                    "val5_checksum": {
                        "sum_mod_5_12": int(loc["val5_checksum"]["sum_mod_5_12"]),
                        "v5_guard": int(loc["val5_checksum"]["v5_guard"]),
                    },
                    "zono_radius_q16": int(loc.get("zono_radius_q16", 0)),
                }
                if loc.get("absorbed_into"):
                    gtn_locus["absorbed_into"] = str(loc["absorbed_into"])

                reg: dict[str, Any] = {
                    "name": name,
                    "offset": abs_off,
                    "length": plen,
                    "sha256": r_sha,
                    "shape": shape,
                    "dtype": f"gtn_{codec_name.lower()}",
                    "representation": repr_tag,
                    "precision": {
                        "storage_dtype": codec_name,
                        "bits_per_param_x100": bpp_x100,
                    },
                    "dependencies": dep_map[name],
                    "gtn_locus": gtn_locus,
                }
                if len(shape) == 2 and cid != CODEC_ABSORBED_DPLUS and rows >= 1:
                    row_stride = codec_row_stride_bytes(cid, cols, cols_pad)
                    if row_stride > 0 and rows * row_stride == plen:
                        reg["row_addressable"] = True
                        reg["row_stride_bytes"] = row_stride
                        if "embed_tokens" in name and row_index_tokens:
                            row_hashes: dict[str, str] = {}
                            for tid in sorted({int(t) for t in row_index_tokens}):
                                if 0 <= tid < rows:
                                    r_s = tid * row_stride
                                    row_hashes[str(tid)] = hashlib.sha256(
                                        raw_view[r_s : r_s + row_stride]
                                    ).hexdigest()
                            if row_hashes:
                                reg["row_sha256_index"] = row_hashes
                raw_view.release()
                regions.append(reg)
        finally:
            mm.close()

    region_map = {r["name"]: r for r in regions}
    patches_list = list(delta_patches) if delta_patches else []
    routing = _build_default_capability_routing(region_map, patches_list)

    artifact_obj: dict[str, Any] = {
        "filename": path.name,
        "total_bytes": int(total_bytes),
        "revision_etag": etag,
        "revision_strength": "strong",
        "artifact_sha256": artifact_sha,
        "header_offset": 0,
        "header_length": int(arena_base),
        "data_base": int(arena_base),
        "seed_primary": seed_primary,
        "seed_secondary": seed_secondary,
    }
    if isinstance(gtn_manifest.get("model_config"), dict):
        artifact_obj["model_config"] = gtn_manifest["model_config"]

    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "contains_float": False,
        "model_id": model_id,
        "model_version": model_version,
        "format": "gtn1",
        "artifact": artifact_obj,
        "precision": {
            "default_representation": "gtn_q8" if profile == "q8_high" else "gtn_hybrid",
            "gtn_profile": profile if profile in VALID_PROFILES else "hybrid_v1",
            "runtime_fixed_point": "Q16.16",
            "contains_float": False,
        },
        "dependencies": {
            "runtime": "vld-genomic-algebra>=1.1.0",
            "codecs": sorted(codec_set),
            "luts_sha256": luts_sha,
        },
        "regions": regions,
        "delta_patches": patches_list,
        "capability_routing": routing,
        "provenance": {
            "source_uri": source_uri,
            "source_revision": source_revision or artifact_sha,
            "created_by": "vld_genomic_algebra.model_info_protocol",
            "canonicalization": CANONICALIZATION_RULE,
            "manifest_sha256": "0" * 64,
        },
    }
    manifest["provenance"]["manifest_sha256"] = compute_manifest_sha256(manifest)
    return validate_model_manifest(manifest)


# ---------------------------------------------------------------------------
# Compile-Time Algebraic Delta-Repair Patch Builder (FP32/BF16 vs GTN1)
# ---------------------------------------------------------------------------
def build_delta_patch_from_safetensors_and_gtn(
    safetensors_path: Path,
    gtn_path: Path,
    tensor_name: str,
    *,
    patch_kind: str = "low_rank_q16",
    rank: int = 8,
    top_k: int = 256,
    patch_id: str | None = None,
) -> dict[str, Any]:
    """Synthesize a compact sealed GTNP1 algebraic delta-repair patch for a GTN1 locus.

    Compares the exact source FP32/BF16 tensor (including any absorbed Theorem D+ norm)
    against the integer-decoded GTN1 locus matrix, computes a compact residual repair
    factorization (rank-r SVD or top-k sparse Q16.16), seals it in GTNP1 bound to the
    exact GTN1 locus payload SHA-256, and records zero-float calibration metrics.
    """
    if patch_kind not in _VALID_PATCH_KINDS:
        raise ValueError(f"Unsupported patch_kind: {patch_kind!r}")

    with open(gtn_path, "rb") as fg:
        raw_gtn = fg.read()
    hdr_len = struct.unpack_from("<Q", raw_gtn, 8)[0]
    arena_base = 16 + int(hdr_len)
    gtn_manifest = parse_json_no_floats(raw_gtn[16:arena_base])
    seed_a = int(gtn_manifest.get("seed_primary", SEED_PRIMARY))
    seed_b = int(gtn_manifest.get("seed_secondary", SEED_SECONDARY))
    loc = next((c for c in gtn_manifest["chromosomes"] if c["name"] == tensor_name), None)
    if loc is None:
        raise KeyError(f"Locus {tensor_name!r} not found in {gtn_path}")
    cid = int(loc["codec_id"])
    rows = int(loc["rows"])
    cols = int(loc["cols"])
    cols_pad = int(loc["cols_padded"])
    blk = int(loc["block_size"])
    off = arena_base + int(loc["arena_offset"])
    plen = int(loc["payload_bytes"])
    locus_payload = raw_gtn[off : off + plen]
    locus_sha = hashlib.sha256(locus_payload).hexdigest()

    with open(safetensors_path, "rb") as fs:
        mm = mmap.mmap(fs.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            header, data_base = parse_safetensors_header(mm)
            all_names = sorted(k for k in header if k != "__metadata__")
            absorbed = find_norm_absorptions(all_names, header)
            proj_to_norm = {v: k for k, v in absorbed.items()}
            meta = header[tensor_name]
            off0, off1 = meta["data_offsets"]
            mv = memoryview(mm)[data_base + off0 : data_base + off1]
            w_true = decode_raw_to_f32(mv, meta["dtype"]).reshape(rows, cols).astype(np.float64)
            mv.release()
            if tensor_name in proj_to_norm:
                nmeta = header[proj_to_norm[tensor_name]]
                noff0, noff1 = nmeta["data_offsets"]
                nmv = memoryview(mm)[data_base + noff0 : data_base + noff1]
                gamma = decode_raw_to_f32(nmv, nmeta["dtype"]).astype(np.float64)
                nmv.release()
                w_true = w_true * gamma[None, :]
        finally:
            mm.close()

    # Reconstruct effective GTN1 matrix W_hat by zero-float integer decoding each row
    stride = codec_row_stride_bytes(cid, cols, cols_pad)
    w_hat_q16 = np.empty((rows, cols), dtype=np.int32)
    for r in range(rows):
        row_bytes = locus_payload[r * stride : (r + 1) * stride]
        w_hat_q16[r] = decode_gtn_single_row_q16(
            row_bytes,
            codec_id=cid,
            cols=cols,
            cols_padded=cols_pad,
            block_size=blk,
            seed_primary=seed_a,
            seed_secondary=seed_b,
        )
    w_hat = w_hat_q16.astype(np.float64) / 65536.0
    residual = w_true - w_hat

    if patch_kind == "low_rank_q16":
        eff_rank = min(int(rank), rows, cols)
        u_svd, s_svd, vt_svd = np.linalg.svd(residual, full_matrices=False)
        sqrt_s = np.sqrt(np.maximum(s_svd[:eff_rank], 0.0))
        u_mat = u_svd[:, :eff_rank] * sqrt_s[None, :]
        v_mat = vt_svd[:eff_rank, :].T * sqrt_s[None, :]
        u_q16 = np.clip(np.rint(u_mat * 65536.0), -(1 << 31), (1 << 31) - 1).astype(np.int32)
        v_q16 = np.clip(np.rint(v_mat * 65536.0), -(1 << 31), (1 << 31) - 1).astype(np.int32)
        packed = pack_low_rank_delta_patch_q16(
            target_locus_sha256_hex=locus_sha,
            u_q16=u_q16,
            v_q16=v_q16,
        )
    else:
        flat_abs = np.abs(residual).reshape(-1)
        k_take = min(int(top_k), flat_abs.size)
        top_flat = np.argpartition(flat_abs, -k_take)[-k_take:]
        top_flat = top_flat[np.argsort(-flat_abs[top_flat])]
        entries: list[tuple[int, int, int]] = []
        for flat_idx in top_flat.tolist():
            r_i, c_i = divmod(flat_idx, cols)
            q_val = int(np.clip(round(residual[r_i, c_i] * 65536.0), -(1 << 31), (1 << 31) - 1))
            if q_val != 0:
                entries.append((int(r_i), int(c_i), q_val))
        if not entries:
            entries.append((0, 0, 0))
        packed = pack_sparse_delta_patch_q16(
            target_locus_sha256_hex=locus_sha,
            rows=rows,
            cols=cols,
            entries=entries,
        )

    # Zero-float verification calibration on deterministic probe input
    x_probe_q16 = deterministic_test_input_q16(cols)
    y_true_f = w_true @ (x_probe_q16.astype(np.float64) / 65536.0)
    y_true_q16 = np.clip(np.rint(y_true_f * 65536.0), -(1 << 31), (1 << 31) - 1).astype(np.int32)
    y_gtn_q16 = execute_gtn_locus_matvec_q16(
        locus_payload,
        codec_id=cid,
        rows=rows,
        cols=cols,
        cols_padded=cols_pad,
        block_size=blk,
        x_q16=x_probe_q16,
        seed_primary=seed_a,
        seed_secondary=seed_b,
    )
    unpacked = verify_and_unpack_delta_patch(
        packed["patch_bytes"],
        expected_target_locus_sha256=locus_sha,
        expected_patch_sha256=packed["patch_sha256"],
    )
    assert unpacked["ok"], f"Self-check failed on newly packed delta patch: {unpacked}"
    y_rep_q16 = apply_delta_patch_q16(y_gtn_q16, x_probe_q16, unpacked)

    l2_before = l2_error_q16(y_true_q16, y_gtn_q16)
    l2_after = l2_error_q16(y_true_q16, y_rep_q16)
    l2_red_ppm = (
        ((l2_before - l2_after) * 1_000_000) // l2_before if l2_before > 0 else 0
    )
    cos_before = cosine_ppm_q16_vec(y_true_q16, y_gtn_q16)
    cos_after = cosine_ppm_q16_vec(y_true_q16, y_rep_q16)

    pid = patch_id or f"delta_{tensor_name.replace('.', '_')}_{patch_kind}"
    manifest_entry: dict[str, Any] = {
        "patch_id": pid,
        "target_region": tensor_name,
        "target_locus_sha256": locus_sha,
        "patch_kind": patch_kind,
        "rows": rows,
        "cols": cols,
        "rank_or_nnz": int(packed["rank_or_nnz"]),
        "resource_path": f"/patches/{pid}",
        "offset": 0,
        "length": int(packed["size_bytes"]),
        "sha256": packed["patch_sha256"],
        "istar8_seal": packed["istar8_seal"],
        "val5_checksum": packed["val5_checksum"],
        "calibration_metrics": {
            "l2_before_q16": int(l2_before),
            "l2_after_q16": int(l2_after),
            "l2_reduction_ppm": int(l2_red_ppm),
            "cosine_before_ppm": int(cos_before),
            "cosine_after_ppm": int(cos_after),
            "raw_tensor_bytes": int(rows * cols * dtype_itemsize(meta["dtype"])),
            "patch_bytes": int(packed["size_bytes"]),
        },
    }
    return {
        "patch_id": pid,
        "patch_bytes": packed["patch_bytes"],
        "manifest_entry": manifest_entry,
    }


# ---------------------------------------------------------------------------
# Intention -> Minimal Dependency-Closed Acquisition Plan
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PlannedSpan:
    region_name: str
    start: int
    length: int
    expected_sha256: str | None
    row_id: int | None = None
    is_header: bool = False

    @property
    def end(self) -> int:
        return self.start + self.length - 1


@dataclass(frozen=True)
class AcquisitionPlan:
    intention: str
    execution_mode: str
    model_format: str
    total_model_bytes: int
    target_regions: tuple[str, ...]
    resolved_regions: tuple[str, ...]
    spans: tuple[PlannedSpan, ...]
    allowed_intervals: tuple[tuple[int, int], ...]
    planned_bytes: int
    planned_ratio_ppm: int
    row_sliced_region: str | None
    token_ids: tuple[int, ...]
    delta_patch_ids: tuple[str, ...]


def _merge_intervals(intervals: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    ordered = sorted((s, e) for s, e in intervals if e >= s)
    if not ordered:
        return ()
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + 1:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return tuple(merged)


def plan_regions_for_intention(
    manifest: dict[str, Any],
    intention: str,
    params: dict[str, Any] | None = None,
) -> AcquisitionPlan:
    """Resolve a host intention into the minimal dependency-closed byte-range acquisition plan."""
    validate_model_manifest(manifest)
    params = dict(params or {})
    routing = manifest["capability_routing"]
    if intention not in routing:
        raise ModelProtocolError(
            f"Unknown intention {intention!r}; available: {sorted(routing)}"
        )

    route = routing[intention]
    exec_mode = str(route["execution_mode"])
    region_map = {r["name"]: r for r in manifest["regions"]}
    total_bytes = int(manifest["artifact"]["total_bytes"])
    model_format = str(manifest["format"])

    # Determine target regions (supporting parameter overrides for layer_index / region_name)
    target_regions: list[str] = list(route["required_regions"])
    if exec_mode == "layer_block_projection" and "layer_index" in params:
        l_idx = int(params["layer_index"])
        proj_kind = str(params.get("proj_kind", "q_proj"))
        cand = next(
            (n for n in region_map if f"layers.{l_idx}.self_attn.{proj_kind}.weight" in n),
            None,
        )
        if cand is None:
            raise ModelProtocolError(
                f"No region found for layer_index={l_idx}, proj_kind={proj_kind!r}"
            )
        target_regions = [cand]
    elif exec_mode == "locus_slice_inference" and "region_name" in params:
        rn = str(params["region_name"])
        if rn not in region_map:
            raise ModelProtocolError(f"Requested region_name {rn!r} not in manifest")
        target_regions = [rn]

    # Expand transitive dependency closure in deterministic topological order
    resolved: list[str] = []
    seen: set[str] = set()

    def _collect(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        for dep in region_map[name]["dependencies"]:
            _collect(dep)
        resolved.append(name)

    for tr in target_regions:
        _collect(tr)

    # Optional token row slicing (e.g. embed_tokens_subset)
    row_sliced_region: str | None = None
    token_ids: tuple[int, ...] = ()
    if route.get("supports_row_slicing") and "token_ids" in params and params["token_ids"] is not None:
        raw_tids = params["token_ids"]
        if not isinstance(raw_tids, (list, tuple)) or not raw_tids:
            raise ModelProtocolError("token_ids must be a non-empty list of integers")
        rs_name = str(route["row_sliced_region"])
        rs_reg = region_map[rs_name]
        vocab_n = int(rs_reg["shape"][0])
        tids: list[int] = []
        for t in raw_tids:
            if type(t) is not int or t < 0 or t >= vocab_n:
                raise ModelProtocolError(f"token_id {t!r} out of range [0, {vocab_n})")
            tids.append(t)
        row_sliced_region = rs_name
        token_ids = tuple(tids)

    spans: list[PlannedSpan] = []

    # Include minimal Safetensors header if compiling remote Safetensors (needed for header parse)
    include_header = bool(params.get("include_header", model_format == "safetensors"))
    if include_header and int(manifest["artifact"]["header_length"]) > 0:
        h_off = int(manifest["artifact"]["header_offset"])
        h_len = int(manifest["artifact"]["header_length"])
        spans.append(
            PlannedSpan(
                region_name="__header__",
                start=h_off,
                length=h_len,
                expected_sha256=None,
                is_header=True,
            )
        )

    for rname in resolved:
        reg = region_map[rname]
        if rname == row_sliced_region and token_ids:
            stride = int(reg["row_stride_bytes"])
            base_off = int(reg["offset"])
            row_hashes = reg.get("row_sha256_index") or {}
            # Deduplicate identical token rows on the wire while preserving order at execution
            for tid in sorted(set(token_ids)):
                spans.append(
                    PlannedSpan(
                        region_name=rname,
                        start=base_off + tid * stride,
                        length=stride,
                        expected_sha256=row_hashes.get(str(tid)),
                        row_id=tid,
                    )
                )
        else:
            r_len = int(reg["length"])
            if r_len > 0:
                spans.append(
                    PlannedSpan(
                        region_name=rname,
                        start=int(reg["offset"]),
                        length=r_len,
                        expected_sha256=str(reg["sha256"]),
                    )
                )

    allowed = _merge_intervals((sp.start, sp.end) for sp in spans if sp.length > 0)
    planned_bytes = sum(sp.length for sp in spans)
    ratio_ppm = (planned_bytes * 1_000_000) // max(total_bytes, 1)

    # Resolve optional delta patches
    patch_ids: list[str] = []
    if params.get("apply_delta_patch", False):
        if params.get("patch_id"):
            pid = str(params["patch_id"])
            if not any(p["patch_id"] == pid for p in manifest["delta_patches"]):
                raise ModelProtocolError(f"Requested delta patch_id {pid!r} not in manifest")
            patch_ids = [pid]
        else:
            for p in manifest["delta_patches"]:
                if p["target_region"] in seen:
                    patch_ids.append(p["patch_id"])

    return AcquisitionPlan(
        intention=intention,
        execution_mode=exec_mode,
        model_format=model_format,
        total_model_bytes=total_bytes,
        target_regions=tuple(target_regions),
        resolved_regions=tuple(resolved),
        spans=tuple(spans),
        allowed_intervals=allowed,
        planned_bytes=planned_bytes,
        planned_ratio_ppm=ratio_ppm,
        row_sliced_region=row_sliced_region,
        token_ids=token_ids,
        delta_patch_ids=tuple(patch_ids),
    )


# ---------------------------------------------------------------------------
# Live Loopback FileVisor-Compatible HTTP-206 Range + Strong-ETag Server
# ---------------------------------------------------------------------------
class ModelRangeHTTPServer(ThreadingHTTPServer):
    """Live loopback HTTP-206 Range + strong-ETag (If-Match / 412) model artifact server.

    Speaks the exact FileVisor Range/ETag/412 contract over real TCP sockets on 127.0.0.1.
    Supports live adversarial testing hooks (mid-transfer ETag mutation, 1-bit wire tamper,
    forced HTTP 200 fallback, weak ETag downgrade) and records a complete wire audit log.
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        model_path: Path,
        manifest: dict[str, Any],
        *,
        patches: dict[str, bytes] | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        if host != "127.0.0.1":
            raise ModelProtocolError("ModelRangeHTTPServer must bind to loopback 127.0.0.1 only")
        validate_model_manifest(manifest)
        self.model_path = Path(model_path)
        self.model_size = self.model_path.stat().st_size
        self.manifest = manifest
        self.manifest_bytes = canonical_json_bytes(manifest)
        self.patches: dict[str, bytes] = dict(patches or {})
        self.current_etag: str = str(manifest["artifact"]["revision_etag"])
        self.simulate_http_200_fallback: bool = False
        self.use_weak_etag: bool = False
        self._tamper_after_gets: int | None = None
        self._tamper_byte_offset: int = 0
        self._mutate_etag_after_gets: tuple[int, str] | None = None
        self._range_get_counter: int = 0
        self._lock = threading.Lock()
        self.audit_log: list[dict[str, Any]] = []
        super().__init__((host, port), _ModelRangeRequestHandler)
        self.base_url = f"http://127.0.0.1:{self.server_address[1]}"
        self._thread: threading.Thread | None = None

    def start_background(self) -> ModelRangeHTTPServer:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop_background(self) -> None:
        self.shutdown()
        self.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> Self:
        return self.start_background()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop_background()

    def mutate_etag(self, new_etag: str) -> None:
        with self._lock:
            self.current_etag = new_etag

    def arm_etag_mutation(self, after_range_gets: int, new_etag: str = '"mutated-rev-v2"') -> None:
        with self._lock:
            self._mutate_etag_after_gets = (int(after_range_gets), new_etag)

    def arm_chunk_tamper(self, after_range_gets: int = 0, byte_offset: int = 0) -> None:
        with self._lock:
            self._tamper_after_gets = int(after_range_gets)
            self._tamper_byte_offset = int(byte_offset)

    def effective_etag(self) -> str:
        if self.use_weak_etag and not self.current_etag.startswith("W/"):
            return "W/" + self.current_etag
        return self.current_etag

    def total_model_bytes_sent(self) -> int:
        with self._lock:
            return sum(
                int(entry["bytes_sent"])
                for entry in self.audit_log
                if entry["path"] == "/model" and entry["method"] == "GET"
            )

    def full_get_count(self) -> int:
        with self._lock:
            return sum(
                1
                for entry in self.audit_log
                if entry["path"] == "/model"
                and entry["method"] == "GET"
                and entry["status"] == 200
            )


class _ModelRangeRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FileVisorModelRange/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _record(
        self,
        method: str,
        path: str,
        status: int,
        bytes_sent: int,
        *,
        range_header: str = "",
        if_match: str = "",
        start: int | None = None,
        end: int | None = None,
    ) -> None:
        srv: ModelRangeHTTPServer = self.server  # type: ignore[assignment]
        with srv._lock:
            srv.audit_log.append({
                "method": method,
                "path": path,
                "status": status,
                "bytes_sent": bytes_sent,
                "range": range_header,
                "if_match": if_match,
                "start": start,
                "end": end,
            })

    def _send_common(self, etag: str) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Encoding", "identity")
        self.send_header("ETag", etag)
        self.send_header("X-Content-Type-Options", "nosniff")

    def _send_error_json(self, status: int, msg: str, *, head: bool = False, extra: dict[str, str] | None = None) -> None:
        srv: ModelRangeHTTPServer = self.server  # type: ignore[assignment]
        body = json.dumps({"error": msg}, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self._send_common(srv.effective_etag())
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", "0" if head else str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def do_HEAD(self) -> None:
        srv: ModelRangeHTTPServer = self.server  # type: ignore[assignment]
        path = urlsplit(self.path).path
        if path == "/model":
            self.send_response(200)
            self._send_common(srv.effective_etag())
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(srv.model_size))
            self.end_headers()
            self._record("HEAD", path, 200, 0)
            return
        if path == "/manifest.json":
            self.send_response(200)
            self._send_common(srv.effective_etag())
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(srv.manifest_bytes)))
            self.end_headers()
            self._record("HEAD", path, 200, 0)
            return
        self._send_error_json(404, "Not found", head=True)
        self._record("HEAD", path, 404, 0)

    def do_GET(self) -> None:
        srv: ModelRangeHTTPServer = self.server  # type: ignore[assignment]
        path = urlsplit(self.path).path
        if path == "/manifest.json":
            self.send_response(200)
            self._send_common(srv.effective_etag())
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(srv.manifest_bytes)))
            self.end_headers()
            self.wfile.write(srv.manifest_bytes)
            self._record("GET", path, 200, len(srv.manifest_bytes))
            return

        if path == "/model":
            self._serve_model_range(path)
            return

        if path.startswith("/patches/"):
            pid = path[len("/patches/") :]
            if pid not in srv.patches:
                self._send_error_json(404, "Patch not found")
                self._record("GET", path, 404, 0)
                return
            self._serve_patch_range(path, srv.patches[pid])
            return

        self._send_error_json(404, "Not found")
        self._record("GET", path, 404, 0)

    def _serve_model_range(self, path: str) -> None:
        srv: ModelRangeHTTPServer = self.server  # type: ignore[assignment]
        range_hdr = self.headers.get("Range", "")
        if_match = self.headers.get("If-Match", "")
        if_range = self.headers.get("If-Range", "")

        with srv._lock:
            srv._range_get_counter += 1
            req_num = srv._range_get_counter
            if srv._mutate_etag_after_gets is not None:
                threshold, new_etag = srv._mutate_etag_after_gets
                if req_num > threshold:
                    srv.current_etag = new_etag
            etag = srv.effective_etag()
            do_tamper = (
                srv._tamper_after_gets is not None and req_num > srv._tamper_after_gets
            )
            tamper_off = srv._tamper_byte_offset
            sim_200 = srv.simulate_http_200_fallback

        if if_match and if_match != etag:
            self._send_error_json(412, "Source revision changed (If-Match mismatch)")
            self._record("GET", path, 412, 0, range_header=range_hdr, if_match=if_match)
            return
        if if_range and if_range != etag:
            self._send_error_json(412, "Source revision changed (If-Range mismatch)")
            self._record("GET", path, 412, 0, range_header=range_hdr, if_match=if_range)
            return

        if sim_200:
            # Adversarial mode: ignore Range and return HTTP 200 to test client refusal
            sample = srv.model_path.read_bytes()[: min(srv.model_size, 4096)]
            self.send_response(200)
            self._send_common(etag)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(sample)))
            self.end_headers()
            self.wfile.write(sample)
            self._record("GET", path, 200, len(sample), range_header=range_hdr, if_match=if_match)
            return

        match = _RANGE_HEADER_RE.fullmatch(range_hdr)
        if not match:
            self._send_error_json(
                416,
                "Explicit single byte range required; full-object GET disabled",
                extra={"Content-Range": f"bytes */{srv.model_size}"},
            )
            self._record("GET", path, 416, 0, range_header=range_hdr, if_match=if_match)
            return

        start, end = int(match.group(1)), int(match.group(2))
        if end < start or start >= srv.model_size:
            self._send_error_json(
                416,
                "Requested byte range not satisfiable",
                extra={"Content-Range": f"bytes */{srv.model_size}"},
            )
            self._record("GET", path, 416, 0, range_header=range_hdr, if_match=if_match)
            return

        actual_end = min(end, srv.model_size - 1)
        length = actual_end - start + 1
        with open(srv.model_path, "rb") as f:
            f.seek(start)
            body = bytearray(f.read(length))

        if do_tamper and body:
            idx = tamper_off % len(body)
            body[idx] ^= 0x01

        scope = "complete-object" if (start == 0 and actual_end == srv.model_size - 1) else "verified-range"
        self.send_response(206)
        self._send_common(etag)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Range", f"bytes {start}-{actual_end}/{srv.model_size}")
        self.send_header("X-FileVisor-Scope", scope)
        self.end_headers()
        self.wfile.write(body)
        self._record(
            "GET",
            path,
            206,
            len(body),
            range_header=range_hdr,
            if_match=if_match,
            start=start,
            end=actual_end,
        )

    def _serve_patch_range(self, path: str, patch_bytes: bytes) -> None:
        range_hdr = self.headers.get("Range", "")
        if_match = self.headers.get("If-Match", "")
        etag = f'"{hashlib.sha256(patch_bytes).hexdigest()[:32]}"'
        if if_match and if_match != etag:
            self._send_error_json(412, "Patch revision mismatch")
            self._record("GET", path, 412, 0, range_header=range_hdr, if_match=if_match)
            return
        match = _RANGE_HEADER_RE.fullmatch(range_hdr)
        if not match:
            self._send_error_json(416, "Explicit byte range required for patch")
            self._record("GET", path, 416, 0, range_header=range_hdr, if_match=if_match)
            return
        start, end = int(match.group(1)), int(match.group(2))
        if end < start or start >= len(patch_bytes):
            self._send_error_json(416, "Patch range not satisfiable")
            self._record("GET", path, 416, 0, range_header=range_hdr, if_match=if_match)
            return
        actual_end = min(end, len(patch_bytes) - 1)
        body = patch_bytes[start : actual_end + 1]
        self.send_response(206)
        self._send_common(etag)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Range", f"bytes {start}-{actual_end}/{len(patch_bytes)}")
        self.send_header("X-FileVisor-Scope", "verified-range")
        self.end_headers()
        self.wfile.write(body)
        self._record(
            "GET",
            path,
            206,
            len(body),
            range_header=range_hdr,
            if_match=if_match,
            start=start,
            end=actual_end,
        )


# ---------------------------------------------------------------------------
# Selective Remote Acquisition Client (HTTP-206 + Strong ETag + Range Guard)
# ---------------------------------------------------------------------------
class SelectiveModelClient:
    """Fail-closed selective HTTP-206 Range + strong-ETag acquisition client.

    Compatible with:
      1. Live FileVisor-compatible HTTP-206 loopback servers (`ModelRangeHTTPServer`)
         and GitHub-raw static byte servers (via `base_url`).
      2. Direct FileVisor `RemoteHTTPSource` instances (via `range_source` exposing
         `describe()` and `read_range(start, length)`).
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        range_source: Any = None,
        require_strong_etag: bool = True,
        range_chunk_bytes: int = 65536,
        max_total_bytes: int = 32 << 20,
        max_requests: int = 4096,
        timeout_seconds: float = 15.0,
        allowed_redirect_hosts: set[str] | None = None,
        max_redirects: int = 5,
    ) -> None:
        if (base_url is None) == (range_source is None):
            raise ValueError("Provide exactly one of base_url or range_source")
        if type(range_chunk_bytes) is not int or range_chunk_bytes < 1:
            raise ValueError("range_chunk_bytes must be a positive integer")
        if type(max_redirects) is not int or max_redirects < 0:
            raise ValueError("max_redirects must be a non-negative integer")
        self.base_url = base_url.rstrip("/") if base_url else None
        self.range_source = range_source
        self.require_strong_etag = bool(require_strong_etag)
        self.range_chunk_bytes = int(range_chunk_bytes)
        self.max_total_bytes = int(max_total_bytes)
        self.max_requests = int(max_requests)
        self.timeout_seconds = float(timeout_seconds)
        origin_host = urlsplit(self.base_url).hostname.lower() if self.base_url else None
        if allowed_redirect_hosts is None:
            self.allowed_redirect_hosts = (
                {"release-assets.githubusercontent.com"}
                if origin_host == "github.com"
                else set()
            )
        else:
            if not isinstance(allowed_redirect_hosts, set) or any(
                not isinstance(host, str) or not host.strip()
                for host in allowed_redirect_hosts
            ):
                raise ValueError("allowed_redirect_hosts must be a set of non-empty hostnames")
            self.allowed_redirect_hosts = {host.lower().rstrip(".") for host in allowed_redirect_hosts}
        self.max_redirects = max_redirects

        self.request_count: int = 0
        self.range_request_count: int = 0
        self.bytes_fetched: int = 0
        self.full_get_requests: int = 0
        self.range_records: list[dict[str, Any]] = []
        self._pinned_etag: str | None = None
        self._pinned_size: int | None = None
        self._allowed_intervals: tuple[tuple[int, int], ...] | None = None

    def _http_request(
        self,
        method: str,
        path: str,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        if self.base_url is None:
            raise ProtocolIntegrityError("HTTP request called without base_url")
        if method not in ("GET", "HEAD"):
            raise ProtocolIntegrityError(f"Unsupported HTTP method {method!r}")
        initial = urlsplit(self.base_url)
        if initial.scheme.lower() not in ("http", "https") or not initial.hostname:
            raise ProtocolIntegrityError(f"Unsupported base_url: {self.base_url!r}")
        origin_host = initial.hostname.lower()
        current_url = self.base_url.rstrip("/") + path
        seen_urls: set[str] = set()

        for redirect_count in range(self.max_redirects + 1):
            if current_url in seen_urls:
                raise ProtocolIntegrityError("HTTP redirect loop detected")
            seen_urls.add(current_url)
            if self.request_count >= self.max_requests:
                raise ProtocolIntegrityError("Request budget exhausted")
            self.request_count += 1

            parsed = urlsplit(current_url)
            scheme = parsed.scheme.lower()
            host = (parsed.hostname or "").lower()
            if scheme not in ("http", "https") or not host:
                raise ProtocolIntegrityError(f"Unsupported request URL: {current_url!r}")
            if parsed.username is not None or parsed.password is not None or parsed.fragment:
                raise ProtocolIntegrityError("Credential-bearing or fragment-bearing request URL refused")
            port = parsed.port or (443 if scheme == "https" else 80)
            full_path = parsed.path or "/"
            if parsed.query:
                full_path += "?" + parsed.query

            conn: http.client.HTTPConnection
            if scheme == "https":
                conn = http.client.HTTPSConnection(host, port, timeout=self.timeout_seconds)
            else:
                conn = http.client.HTTPConnection(host, port, timeout=self.timeout_seconds)
            try:
                req_headers = {
                    "User-Agent": "VLD-ModelProtocol/1.0",
                    "Accept": "*/*",
                    "Accept-Encoding": "identity",
                }
                if headers:
                    req_headers.update(headers)
                if host != origin_host:
                    for sensitive in ("authorization", "cookie", "proxy-authorization"):
                        req_headers.pop(sensitive, None)
                        req_headers.pop(sensitive.title(), None)
                conn.request(method, full_path, headers=req_headers)
                resp = conn.getresponse()
                status = int(resp.status)
                resp_headers = {str(k).lower(): str(v).strip() for k, v in resp.getheaders()}
                if status in (301, 302, 303, 307, 308):
                    location = resp_headers.get("location")
                    if not location:
                        raise ProtocolIntegrityError("HTTP redirect omitted Location")
                    if redirect_count >= self.max_redirects:
                        raise ProtocolIntegrityError("HTTP redirect limit exceeded")
                    target = urljoin(current_url, location)
                    target_parts = urlsplit(target)
                    target_host = (target_parts.hostname or "").lower()
                    if (
                        target_parts.scheme.lower() != "https"
                        or not target_host
                        or target_parts.username is not None
                        or target_parts.password is not None
                        or target_parts.fragment
                        or target_parts.port not in (None, 443)
                    ):
                        raise ProtocolIntegrityError("Redirect target must be credential-free HTTPS on port 443")
                    if target_host != origin_host and target_host not in self.allowed_redirect_hosts:
                        raise ProtocolIntegrityError(
                            f"Redirect host {target_host!r} is not allowlisted"
                        )
                    current_url = target
                    continue
                body = b"" if method == "HEAD" else resp.read(self.max_total_bytes + 1)
                return status, resp_headers, body
            finally:
                conn.close()

        raise ProtocolIntegrityError("HTTP redirect limit exceeded")

    def fetch_manifest(self, path: str = "/manifest.json") -> dict[str, Any]:
        """Retrieve and strictly validate vl.model-manifest.v1 from the remote server."""
        status, _hdrs, body = self._http_request("GET", path)
        if status != 200:
            raise ProtocolIntegrityError(f"Manifest GET returned HTTP {status}")
        manifest = parse_json_no_floats(body)
        return validate_model_manifest(manifest)

    def pin_model_revision(
        self,
        manifest: dict[str, Any],
        *,
        model_path: str = "/model",
    ) -> dict[str, Any]:
        """Verify and pin the remote object's size and strong ETag against the manifest."""
        expected_size = int(manifest["artifact"]["total_bytes"])
        expected_etag = str(manifest["artifact"]["revision_etag"])

        if self.range_source is not None:
            desc = self.range_source.describe()
            if desc.size != expected_size:
                raise RevisionDriftError(
                    f"Source size {desc.size} != manifest total_bytes {expected_size}"
                )
            if self.require_strong_etag and desc.revision_strength != "strong":
                raise RevisionDriftError("Strong ETag validator required for selective acquisition")
            if desc.etag is not None and desc.etag != expected_etag:
                raise RevisionDriftError(
                    f"Source ETag {desc.etag!r} != manifest ETag {expected_etag!r}"
                )
            self._pinned_etag = desc.etag or expected_etag
            self._pinned_size = int(desc.size)
            return {
                "etag": self._pinned_etag,
                "total_bytes": self._pinned_size,
                "revision_strength": desc.revision_strength,
            }

        status, hdrs, _ = self._http_request("HEAD", model_path)
        if status != 200:
            raise ProtocolIntegrityError(f"HEAD {model_path} returned HTTP {status}")
        if hdrs.get("content-encoding", "identity").lower() != "identity":
            raise ProtocolIntegrityError("Non-identity Content-Encoding refused")
        raw_len = hdrs.get("content-length", "")
        if not raw_len.isdigit() or int(raw_len) != expected_size:
            raise RevisionDriftError(
                f"Remote Content-Length {raw_len!r} != manifest total_bytes {expected_size}"
            )
        remote_etag = hdrs.get("etag")
        if self.require_strong_etag and not is_strong_etag(remote_etag):
            raise RevisionDriftError(f"Strong ETag required; server returned {remote_etag!r}")
        if remote_etag != expected_etag:
            raise RevisionDriftError(
                f"Remote ETag {remote_etag!r} != manifest revision_etag {expected_etag!r}"
            )
        self._pinned_etag = remote_etag
        self._pinned_size = expected_size
        return {
            "etag": self._pinned_etag,
            "total_bytes": self._pinned_size,
            "revision_strength": "strong" if is_strong_etag(remote_etag) else "weak",
        }

    def set_allowed_intervals(self, intervals: Sequence[tuple[int, int]]) -> None:
        """Install the fail-closed unrequested byte-range guard from an AcquisitionPlan."""
        self._allowed_intervals = _merge_intervals(intervals)

    def _check_allowed_interval(self, start: int, length: int) -> None:
        if self._allowed_intervals is None:
            return
        end = start + length - 1
        for a_s, a_e in self._allowed_intervals:
            if start >= a_s and end <= a_e:
                return
        raise UnrequestedRangeError(
            f"Refused unrequested byte range [{start}, {end}] outside planned intervals {self._allowed_intervals}"
        )

    def read_range(
        self,
        start: int,
        length: int,
        *,
        model_path: str = "/model",
        region_name: str = "",
        enforce_guard: bool = True,
    ) -> tuple[bytes, dict[str, Any]]:
        """Acquire one exact HTTP-206 byte range with strong-ETag If-Match pinning."""
        if type(start) is not int or start < 0 or type(length) is not int or length < 1:
            raise ValueError("Range start must be >= 0 and length must be >= 1")
        if enforce_guard:
            self._check_allowed_interval(start, length)
        if self.bytes_fetched + length > self.max_total_bytes:
            raise ProtocolIntegrityError("Cumulative acquisition byte budget exceeded")

        end = start + length - 1
        if self.range_source is not None:
            try:
                obs = self.range_source.read_range(start, length)
            except Exception as exc:
                if exc.__class__.__name__ == "SourceChangedError":
                    raise RevisionDriftError(str(exc)) from exc
                if exc.__class__.__name__ == "RangeNotSupported":
                    raise FullObjectFallbackError(str(exc)) from exc
                raise ProtocolIntegrityError(str(exc)) from exc
            if obs.response_status != 206:
                raise ProtocolIntegrityError(f"Expected HTTP 206, got {obs.response_status}")
            if obs.start != start or obs.end != end or len(obs.data) != length:
                raise ProtocolIntegrityError("Range coordinates or byte count mismatch")
            if self._pinned_size is not None and obs.total_length != self._pinned_size:
                raise RevisionDriftError("Remote total_length drifted mid-transfer")
            sha = hashlib.sha256(obs.data).hexdigest()
            if getattr(obs, "content_digest", sha) != sha:
                raise ChunkIntegrityError("Source observation content_digest mismatch")
            self.range_request_count += 1
            self.bytes_fetched += len(obs.data)
            rec = {
                "region": region_name,
                "start": start,
                "end": end,
                "byte_length": len(obs.data),
                "http_status": 206,
                "etag": self._pinned_etag,
                "sha256": sha,
            }
            self.range_records.append(rec)
            return obs.data, rec

        headers: dict[str, str] = {"Range": f"bytes={start}-{end}"}
        if self._pinned_etag:
            headers["If-Match"] = self._pinned_etag
        status, resp_hdrs, body = self._http_request("GET", model_path, headers=headers)
        if status == 412:
            raise RevisionDriftError(
                f"HTTP 412 Precondition Failed: remote ETag drifted while fetching {start}-{end}"
            )
        if status == 200:
            self.full_get_requests += 1
            raise FullObjectFallbackError(
                "Server returned HTTP 200 instead of HTTP 206; full-object fallback refused"
            )
        if status != 206:
            raise ProtocolIntegrityError(f"Range GET returned HTTP {status} (expected 206)")
        if resp_hdrs.get("content-encoding", "identity").lower() != "identity":
            raise ProtocolIntegrityError("Range response used non-identity Content-Encoding")

        cr = resp_hdrs.get("content-range", "")
        m = _CONTENT_RANGE_RE.fullmatch(cr)
        if not m:
            raise ProtocolIntegrityError(f"Malformed Content-Range header: {cr!r}")
        a_start, a_end, a_total = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if a_start != start or a_end != end:
            raise ProtocolIntegrityError(
                f"Content-Range {a_start}-{a_end} != requested {start}-{end}"
            )
        if self._pinned_size is not None and a_total != self._pinned_size:
            raise RevisionDriftError(
                f"Content-Range total {a_total} != pinned size {self._pinned_size}"
            )
        if len(body) != length:
            raise ProtocolIntegrityError(f"Body length {len(body)} != requested {length}")

        resp_etag = resp_hdrs.get("etag")
        if self.require_strong_etag and not is_strong_etag(resp_etag):
            raise RevisionDriftError(f"Weak/missing ETag on 206 response: {resp_etag!r}")
        if self._pinned_etag and resp_etag != self._pinned_etag:
            raise RevisionDriftError(
                f"Response ETag {resp_etag!r} != pinned ETag {self._pinned_etag!r}"
            )

        sha = hashlib.sha256(body).hexdigest()
        self.range_request_count += 1
        self.bytes_fetched += len(body)
        rec = {
            "region": region_name,
            "start": start,
            "end": end,
            "byte_length": len(body),
            "http_status": 206,
            "etag": resp_etag,
            "sha256": sha,
        }
        self.range_records.append(rec)
        return body, rec

    def read_span(
        self,
        start: int,
        length: int,
        *,
        model_path: str = "/model",
        region_name: str = "",
        enforce_guard: bool = True,
    ) -> tuple[bytes, list[dict[str, Any]]]:
        """Read a contiguous span in bounded HTTP-206 chunks."""
        chunks: list[bytes] = []
        recs: list[dict[str, Any]] = []
        cursor = 0
        while cursor < length:
            take = min(self.range_chunk_bytes, length - cursor)
            data, rec = self.read_range(
                start + cursor,
                take,
                model_path=model_path,
                region_name=region_name,
                enforce_guard=enforce_guard,
            )
            chunks.append(data)
            recs.append(rec)
            cursor += take
        return b"".join(chunks), recs

    def acquire_plan(
        self,
        manifest: dict[str, Any],
        plan: AcquisitionPlan,
        *,
        model_path: str = "/model",
    ) -> dict[str, Any]:
        """Execute an AcquisitionPlan with fail-closed ETag, range-guard, and SHA-256 checks."""
        pin_info = self.pin_model_revision(manifest, model_path=model_path)
        self.set_allowed_intervals(plan.allowed_intervals)

        region_map = {r["name"]: r for r in manifest["regions"]}
        total_bytes = int(manifest["artifact"]["total_bytes"])
        source_uri = str(manifest["provenance"]["source_uri"])
        revision = str(manifest["artifact"]["artifact_sha256"])

        header_bytes: bytes | None = None
        region_payloads: dict[str, bytes] = {}
        row_payloads: dict[str, dict[int, bytes]] = {}
        envelopes: list[dict[str, Any]] = []

        for span in plan.spans:
            if span.length == 0:
                region_payloads[span.region_name] = b""
                continue
            data, recs = self.read_span(
                span.start,
                span.length,
                model_path=model_path,
                region_name=span.region_name,
                enforce_guard=True,
            )
            actual_sha = hashlib.sha256(data).hexdigest()
            if span.expected_sha256 is not None and actual_sha != span.expected_sha256:
                raise ChunkIntegrityError(
                    f"SHA-256 mismatch on {span.region_name}"
                    + (f"[row={span.row_id}]" if span.row_id is not None else "")
                    + f": actual={actual_sha} != expected={span.expected_sha256}"
                )

            if span.is_header:
                header_bytes = data
                continue

            reg = region_map[span.region_name]
            if span.row_id is not None:
                row_payloads.setdefault(span.region_name, {})[span.row_id] = data
            else:
                # For full GTN1 loci, also verify algebraic (I*)^8 + 5-adic seals directly!
                if manifest["format"] == "gtn1" and reg.get("gtn_locus"):
                    gl = reg["gtn_locus"]
                    seal_res = verify_gtn_locus_payload(
                        data,
                        expected_sha256=reg["sha256"],
                        expected_istar8_seal=gl["istar8_seal"],
                        expected_val5_checksum=gl["val5_checksum"],
                    )
                    if not seal_res["ok"]:
                        raise ChunkIntegrityError(
                            f"GTN locus seal failure on {span.region_name}: {seal_res['status']}"
                        )
                region_payloads[span.region_name] = data

            range_labels = [
                f"bytes {r['start']}-{r['end']}/{total_bytes}" for r in recs
            ]
            envelopes.append({
                "schema_version": "gtn.model-information/1",
                "source": {
                    "provider": "http-range" if self.base_url else "filevisor",
                    "source_id": manifest["model_id"],
                    "uri": source_uri,
                    "revision": revision,
                },
                "artifact": {
                    "kind": "tensor_range",
                    "logical_name": (
                        f"{span.region_name}[row={span.row_id}]"
                        if span.row_id is not None
                        else span.region_name
                    ),
                    "encoding": reg["dtype"],
                },
                "scope": "verified_range",
                "locator": {
                    "region": span.region_name,
                    "start": span.start,
                    "end": span.end,
                    "row_id": span.row_id,
                },
                "content": {
                    "byte_length": len(data),
                    "sha256": actual_sha,
                },
                "interpretation": {
                    "format": manifest["format"],
                    "representation": reg["representation"],
                    "shape": reg["shape"],
                    "dtype": reg["dtype"],
                },
                "evidence": {
                    "http_status": 206,
                    "range": (
                        range_labels[0]
                        if len(range_labels) == 1
                        else f"{range_labels[0]} (+{len(range_labels) - 1} additional)"
                    ),
                    "ranges": range_labels,
                    "range_digests": [r["sha256"] for r in recs],
                    "revision_verified": True,
                    "revision_id": revision,
                    "etag": pin_info["etag"],
                },
                "cost": {
                    "payload_bytes": len(data),
                    "range_requests": len(recs),
                },
            })

        # Ensure zero-length (absorbed) regions in plan are recorded cleanly
        for rname in plan.resolved_regions:
            if region_map[rname]["length"] == 0 and rname not in region_payloads:
                region_payloads[rname] = b""

        ratio_ppm = (self.bytes_fetched * 1_000_000) // max(total_bytes, 1)
        return {
            "contains_float": False,
            "pin": pin_info,
            "header_bytes": header_bytes,
            "region_payloads": region_payloads,
            "row_payloads": row_payloads,
            "information_envelopes": envelopes,
            "telemetry": {
                "bytes_fetched": int(self.bytes_fetched),
                "total_model_bytes": int(total_bytes),
                "acquisition_ratio_ppm": int(ratio_ppm),
                "range_requests": int(self.range_request_count),
                "total_http_requests": int(self.request_count),
                "full_get_requests": int(self.full_get_requests),
                "etag": pin_info["etag"],
                "verified_region_count": len(envelopes),
            },
        }

    def fetch_delta_patch(self, patch_meta: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
        """Fetch a sealed GTNP1 algebraic delta-repair patch over HTTP-206 and verify SHA-256."""
        resource_path = str(patch_meta.get("resource_path", f"/patches/{patch_meta['patch_id']}"))
        expected_sha = str(patch_meta["sha256"])
        length = int(patch_meta["length"])
        offset = int(patch_meta.get("offset", 0))
        etag_pin = f'"{expected_sha[:32]}"'

        chunks: list[bytes] = []
        cursor = 0
        req_count = 0
        while cursor < length:
            take = min(self.range_chunk_bytes, length - cursor)
            start = offset + cursor
            end = start + take - 1
            status, resp_hdrs, body = self._http_request(
                "GET",
                resource_path,
                headers={"Range": f"bytes={start}-{end}", "If-Match": etag_pin},
            )
            if status == 412:
                raise RevisionDriftError(f"Delta patch {patch_meta['patch_id']!r} ETag drifted")
            if status != 206 or len(body) != take:
                raise ProtocolIntegrityError(
                    f"Delta patch range GET returned HTTP {status} (len={len(body)} vs {take})"
                )
            if resp_hdrs.get("etag") != etag_pin:
                raise RevisionDriftError("Delta patch response ETag mismatch")
            chunks.append(body)
            cursor += take
            req_count += 1

        patch_bytes = b"".join(chunks)
        actual_sha = hashlib.sha256(patch_bytes).hexdigest()
        if actual_sha != expected_sha:
            raise ChunkIntegrityError(
                f"Delta patch SHA-256 mismatch: {actual_sha} != {expected_sha}"
            )
        return patch_bytes, {
            "patch_id": patch_meta["patch_id"],
            "patch_bytes_fetched": len(patch_bytes),
            "patch_range_requests": req_count,
            "patch_sha256": actual_sha,
        }


# ---------------------------------------------------------------------------
# End-to-End Selective Translation & Zero-Float Host Execution
# ---------------------------------------------------------------------------
def _write_compact_subset_safetensors(
    out_path: Path,
    *,
    header_meta: dict[str, Any],
    region_payloads: dict[str, bytes],
    row_payloads: dict[str, dict[int, bytes]],
    token_ids: Sequence[int],
) -> None:
    """Assemble a tiny Safetensors containing ONLY acquired tensors/rows for GTN1 compilation."""
    new_header: dict[str, Any] = {"__metadata__": {"format": "pt", "vl_selective_subset": "1"}}
    blobs: list[bytes] = []
    offset = 0

    for name in sorted(set(region_payloads.keys()) | set(row_payloads.keys())):
        orig = header_meta[name]
        dtype = str(orig["dtype"])
        if name in row_payloads:
            # Pack only the unique requested rows in token_ids order
            ordered_rows = [row_payloads[name][tid] for tid in token_ids]
            raw = b"".join(ordered_rows)
            cols = int(orig["shape"][1])
            new_shape = [len(token_ids), cols]
        else:
            raw = region_payloads[name]
            new_shape = list(orig["shape"])
        new_header[name] = {
            "dtype": dtype,
            "shape": new_shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(new_header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.writelines(blobs)


def execute_intention_without_downloading(
    *,
    client: SelectiveModelClient,
    intention: str,
    manifest: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    x_q16: np.ndarray | None = None,
    gtn_profile: str | None = None,
    output_gtn_path: Path | None = None,
    apply_delta_patch: bool = False,
    patch_bytes_override: dict[str, bytes] | None = None,
    model_path: str = "/model",
) -> dict[str, Any]:
    """Full Milestone 2 pipeline: intention -> manifest -> HTTP-206 -> GTN -> zero-float inference.

    Never downloads the full model! Returns a strictly zero-float certified execution receipt.
    """
    t0 = time.perf_counter_ns()
    if manifest is None:
        manifest = client.fetch_manifest()
    else:
        validate_model_manifest(manifest)

    plan_params = dict(params or {})
    if apply_delta_patch:
        plan_params["apply_delta_patch"] = True
    plan = plan_regions_for_intention(manifest, intention, params=plan_params)

    acquired = client.acquire_plan(manifest, plan, model_path=model_path)
    telemetry = dict(acquired["telemetry"])
    region_map = {r["name"]: r for r in manifest["regions"]}
    luts = load_integer_luts()

    seed_a = int(manifest["artifact"].get("seed_primary", SEED_PRIMARY))
    seed_b = int(manifest["artifact"].get("seed_secondary", SEED_SECONDARY))
    profile = gtn_profile or str(manifest["precision"]["gtn_profile"])

    compiled_gtn_info: dict[str, Any] | None = None
    loci_meta: dict[str, dict[str, Any]] = {}
    loci_payloads: dict[str, bytes] = {}
    embed_row_payloads: dict[int, bytes] = {}
    embed_locus_meta: dict[str, Any] | None = None

    if manifest["format"] == "safetensors":
        # Parse the fetched minimal Safetensors header
        hdr_raw = acquired["header_bytes"]
        if hdr_raw is None or len(hdr_raw) < 10:
            raise ProtocolIntegrityError("Safetensors header was not acquired")
        hdr_len = struct.unpack_from("<Q", hdr_raw, 0)[0]
        if 8 + hdr_len != len(hdr_raw):
            raise ProtocolIntegrityError("Acquired Safetensors header length mismatch")
        st_header = json.loads(hdr_raw[8 : 8 + hdr_len].decode("utf-8"))

        # Translate ONLY acquired tensors/rows into a sealed zero-float GTN1 container!
        cleanup_dir: tempfile.TemporaryDirectory[str] | None = None
        if output_gtn_path is None:
            cleanup_dir = tempfile.TemporaryDirectory(prefix="vl_selective_gtn_")
            work_dir = Path(cleanup_dir.name)
            gtn_out = work_dir / "selective_translated.gtn"
        else:
            gtn_out = Path(output_gtn_path)
            gtn_out.parent.mkdir(parents=True, exist_ok=True)
            work_dir = gtn_out.parent

        fd, tmp_st_str = tempfile.mkstemp(prefix=".vl_subset_", suffix=".safetensors", dir=str(work_dir))
        os.close(fd)
        tmp_st = Path(tmp_st_str)
        try:
            _write_compact_subset_safetensors(
                tmp_st,
                header_meta=st_header,
                region_payloads=acquired["region_payloads"],
                row_payloads=acquired["row_payloads"],
                token_ids=plan.token_ids,
            )
            comp_rec = compile_safetensors_to_gtn(
                tmp_st,
                gtn_out,
                profile=profile,
                scope="all",
            )
            gtn_bytes = gtn_out.read_bytes()
            ver = verify_compiled_gtn_container(gtn_bytes)
            if not ver["ok"]:
                raise ChunkIntegrityError(f"Translated GTN1 failed Master Seal: {ver['reason']}")

            g_hdr_len = struct.unpack_from("<Q", gtn_bytes, 8)[0]
            g_arena_base = 16 + int(g_hdr_len)
            g_manifest = parse_json_no_floats(gtn_bytes[16:g_arena_base])
            seed_a = int(g_manifest.get("seed_primary", SEED_PRIMARY))
            seed_b = int(g_manifest.get("seed_secondary", SEED_SECONDARY))
            for ch in g_manifest["chromosomes"]:
                cname = str(ch["name"])
                aoff = g_arena_base + int(ch["arena_offset"])
                plen = int(ch["payload_bytes"])
                loci_meta[cname] = ch
                loci_payloads[cname] = gtn_bytes[aoff : aoff + plen]

            if plan.row_sliced_region and plan.token_ids:
                em = loci_meta[plan.row_sliced_region]
                embed_locus_meta = em
                epay = loci_payloads[plan.row_sliced_region]
                estride = codec_row_stride_bytes(
                    int(em["codec_id"]), int(em["cols"]), int(em["cols_padded"])
                )
                for idx_t, tid in enumerate(plan.token_ids):
                    embed_row_payloads[tid] = epay[idx_t * estride : (idx_t + 1) * estride]

            compiled_gtn_info = {
                "gtn_file_bytes": len(gtn_bytes),
                "gtn_sha256": ver["container_sha256"],
                "master_seal_status": ver["status"],
                "locus_count": ver["locus_count"],
                "profile": profile,
                "master_istar8_u32": ver["master_istar8_u32"],
                "master_val5": ver["master_val5"],
                "absorbed_norms": comp_rec["absorbed_norms"],
            }
        finally:
            try:
                tmp_st.unlink()
            except FileNotFoundError:
                pass
            if cleanup_dir is not None:
                cleanup_dir.cleanup()
    else:
        # Format == "gtn1": acquired bytes ARE already verified zero-float GTN1 payloads/rows!
        for rname in plan.resolved_regions:
            reg = region_map[rname]
            gl = reg["gtn_locus"]
            loci_meta[rname] = gl
            if rname == plan.row_sliced_region and plan.token_ids:
                embed_locus_meta = gl
                embed_row_payloads = acquired["row_payloads"][rname]
            else:
                loci_payloads[rname] = acquired["region_payloads"][rname]

    # Execute zero-float host inference based on execution_mode
    exec_mode = plan.execution_mode
    primary_target = plan.target_regions[-1]
    effective_x_q16: np.ndarray | None = None
    output_q16: np.ndarray
    exec_details: dict[str, Any] = {}

    if exec_mode == "embed_tokens_subset":
        embed_region = plan.row_sliced_region or next(
            n for n in plan.resolved_regions if "embed_tokens" in n
        )
        em_meta = embed_locus_meta or loci_meta[embed_region]
        em_cid = int(em_meta["codec_id"])
        em_cols = int(em_meta["cols"])
        em_cols_pad = int(em_meta["cols_padded"])
        em_blk = int(em_meta["block_size"])
        em_stride = codec_row_stride_bytes(em_cid, em_cols, em_cols_pad)

        tids = list(plan.token_ids) if plan.token_ids else [0]
        decoded_rows: list[np.ndarray] = []
        for tid in tids:
            if tid in embed_row_payloads:
                row_raw = embed_row_payloads[tid]
            else:
                full_pay = loci_payloads[embed_region]
                row_raw = full_pay[tid * em_stride : (tid + 1) * em_stride]
            decoded_rows.append(
                decode_gtn_single_row_q16(
                    row_raw,
                    codec_id=em_cid,
                    cols=em_cols,
                    cols_padded=em_cols_pad,
                    block_size=em_blk,
                    seed_primary=seed_a,
                    seed_secondary=seed_b,
                )
            )

        proj_region = next(
            (n for n in plan.resolved_regions if "embedding_projection" in n), None
        )
        norm_region = next(
            (n for n in plan.resolved_regions if n.endswith(".norm.weight") or n == "norm.weight"),
            None,
        )
        final_norm_w: np.ndarray | None = None
        if norm_region is not None and int(loci_meta[norm_region]["codec_id"]) == CODEC_EXACT_Q16:
            final_norm_w = np.frombuffer(loci_payloads[norm_region], dtype="<i4").copy()

        res = execute_embed_subset_pool_project_q16(
            decoded_rows,
            embed_scale_q16=int(luts["embed_scale_q16"]),
            proj_payload=loci_payloads[proj_region] if proj_region else None,
            proj_meta=loci_meta[proj_region] if proj_region else None,
            final_norm_q16=final_norm_w,
            rms_eps_q32=int(luts["rms_eps_q32"]),
            seed_primary=seed_a,
            seed_secondary=seed_b,
        )
        output_q16 = res["output_q16"]
        primary_target = proj_region or embed_region
        exec_details = {
            "token_ids": tids,
            "scaled_rows_sha256": res["scaled_rows_sha256"],
            "output_dim": int(res["output_dim"]),
            "projected": proj_region is not None,
        }

    elif exec_mode == "layer_block_projection":
        proj_region = plan.target_regions[0]
        proj_meta = loci_meta[proj_region]
        cols = int(proj_meta["cols"])
        x_in = (
            np.asarray(x_q16, dtype=np.int32).reshape(-1)
            if x_q16 is not None
            else deterministic_test_input_q16(cols)
        )
        norm_region = next(
            (n for n in plan.resolved_regions if n != proj_region and "layernorm" in n),
            None,
        )
        norm_w: np.ndarray | None = None
        if norm_region is not None and int(loci_meta[norm_region]["codec_id"]) == CODEC_EXACT_Q16:
            norm_w = np.frombuffer(loci_payloads[norm_region], dtype="<i4").copy()

        res = execute_norm_and_projection_q16(
            x_in,
            proj_payload=loci_payloads[proj_region],
            proj_meta=proj_meta,
            norm_weight_q16=norm_w,
            rms_eps_q32=int(luts["rms_eps_q32"]),
            seed_primary=seed_a,
            seed_secondary=seed_b,
        )
        output_q16 = res["output_q16"]
        effective_x_q16 = res["x_effective_q16"]
        primary_target = proj_region
        exec_details = {
            "projection_region": proj_region,
            "norm_region": norm_region,
            "norm_applied": res["norm_applied"],
            "input_dim": int(res["input_dim"]),
            "output_dim": int(res["output_dim"]),
        }

    else:
        # locus_slice_inference
        target_region = plan.target_regions[0]
        t_meta = loci_meta[target_region]
        cols = int(t_meta["cols"])
        x_in = (
            np.asarray(x_q16, dtype=np.int32).reshape(-1)
            if x_q16 is not None
            else deterministic_test_input_q16(cols)
        )
        output_q16 = execute_gtn_locus_matvec_q16(
            loci_payloads[target_region],
            codec_id=int(t_meta["codec_id"]),
            rows=int(t_meta["rows"]),
            cols=cols,
            cols_padded=int(t_meta["cols_padded"]),
            block_size=int(t_meta["block_size"]),
            x_q16=x_in,
            seed_primary=seed_a,
            seed_secondary=seed_b,
        )
        effective_x_q16 = x_in
        primary_target = target_region
        exec_details = {
            "locus_region": target_region,
            "codec": CODEC_NAMES.get(int(t_meta["codec_id"]), str(t_meta.get("codec", ""))),
            "input_dim": cols,
            "output_dim": int(output_q16.shape[0]),
        }

    # Optional Algebraic Delta-Patch Repair (zero-float Q16.16)
    delta_repair_record: dict[str, Any] | None = None
    repaired_output_q16 = output_q16
    if apply_delta_patch and plan.delta_patch_ids and effective_x_q16 is not None:
        patch_lookup = {p["patch_id"]: p for p in manifest["delta_patches"]}
        for pid in plan.delta_patch_ids:
            pmeta = patch_lookup[pid]
            if pmeta["target_region"] != primary_target:
                continue
            if patch_bytes_override and pid in patch_bytes_override:
                pbytes = patch_bytes_override[pid]
                p_fetch_meta = {
                    "patch_id": pid,
                    "patch_bytes_fetched": len(pbytes),
                    "patch_range_requests": 0,
                    "patch_sha256": hashlib.sha256(pbytes).hexdigest(),
                }
            else:
                pbytes, p_fetch_meta = client.fetch_delta_patch(pmeta)
            target_locus_sha = hashlib.sha256(loci_payloads[primary_target]).hexdigest()
            unpacked = verify_and_unpack_delta_patch(
                pbytes,
                expected_target_locus_sha256=target_locus_sha,
                expected_patch_sha256=pmeta["sha256"],
            )
            if not unpacked["ok"]:
                raise ChunkIntegrityError(
                    f"Delta patch {pid!r} verification refused: {unpacked['status']}"
                )
            repaired_output_q16 = apply_delta_patch_q16(
                repaired_output_q16, effective_x_q16, unpacked
            )
            telemetry["patch_bytes_fetched"] = int(p_fetch_meta["patch_bytes_fetched"])
            delta_repair_record = {
                "applied": True,
                "patch_id": pid,
                "patch_kind": unpacked["patch_kind"],
                "rank_or_nnz": int(unpacked["rank_or_nnz"]),
                "patch_bytes": len(pbytes),
                "patch_sha256": unpacked["patch_sha256"],
                "target_locus_sha256": target_locus_sha,
                "output_before_sha256": hashlib.sha256(
                    output_q16.astype("<i4").tobytes()
                ).hexdigest(),
                "output_after_sha256": hashlib.sha256(
                    repaired_output_q16.astype("<i4").tobytes()
                ).hexdigest(),
            }
            break

    elapsed_us = (time.perf_counter_ns() - t0) // 1000
    final_sha = hashlib.sha256(repaired_output_q16.astype("<i4").tobytes()).hexdigest()
    return {
        "schema": "vl.model-protocol-execution-receipt.v1",
        "contains_float": False,
        "intention": intention,
        "execution_mode": exec_mode,
        "model_id": manifest["model_id"],
        "model_format": manifest["format"],
        "manifest_sha256": manifest["provenance"]["manifest_sha256"],
        "target_regions": list(plan.target_regions),
        "resolved_regions": list(plan.resolved_regions),
        "acquisition": telemetry,
        "compiled_gtn": compiled_gtn_info,
        "execution": exec_details,
        "delta_repair": delta_repair_record,
        "output_q16": repaired_output_q16,
        "output_unrepaired_q16": output_q16,
        "output_sha256": final_sha,
        "information_envelopes": acquired["information_envelopes"],
        "elapsed_us": int(elapsed_us),
    }


def _default_noop_callback(_msg: str) -> None:
    return None


__all__ = [
    "CANONICALIZATION_RULE",
    "MANIFEST_SCHEMA",
    "AcquisitionPlan",
    "ChunkIntegrityError",
    "FullObjectFallbackError",
    "ManifestValidationError",
    "ModelProtocolError",
    "ModelRangeHTTPServer",
    "PlannedSpan",
    "ProtocolIntegrityError",
    "RevisionDriftError",
    "SelectiveModelClient",
    "UnrequestedRangeError",
    "build_delta_patch_from_safetensors_and_gtn",
    "build_manifest_from_gtn",
    "build_manifest_from_safetensors",
    "canonical_json_bytes",
    "compute_manifest_sha256",
    "execute_intention_without_downloading",
    "is_strong_etag",
    "parse_json_no_floats",
    "plan_regions_for_intention",
    "validate_model_manifest",
]
