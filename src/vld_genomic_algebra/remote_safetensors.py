"""Compile a revision-pinned remote Safetensors source without downloading the whole file.

The adapter stages only selected tensor ranges into a sparse temporary file,
then delegates numerical encoding, container sealing, and fidelity accounting to
the existing local compiler. Remote source acquisition is supplied by a bounded
range-source object such as FileVisor's RemoteHTTPSource.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Any

from .compiler import (
    VALID_PROFILES,
    VALID_SCOPES,
    compile_safetensors_to_gtn,
    dtype_itemsize,
    filter_tensor_names,
)


class RemoteSafetensorsError(ValueError):
    """The remote source or its Safetensors metadata cannot be admitted."""


def _observation_bytes(
    source: Any,
    descriptor: Any,
    start: int,
    length: int,
) -> tuple[bytes, dict[str, Any]]:
    """Read and validate one exact HTTP 206 range against the pinned descriptor."""
    observation = source.read_range(start, length)
    expected_end = start + length - 1
    data = observation.data
    if observation.response_status != 206:
        raise RemoteSafetensorsError("remote range was not returned with HTTP 206")
    if observation.source_id != descriptor.source_id:
        raise RemoteSafetensorsError("range source identity differs from discovered source")
    if observation.revision_id != descriptor.revision_id:
        raise RemoteSafetensorsError("range revision differs from discovered source revision")
    if observation.start != start or observation.end != expected_end:
        raise RemoteSafetensorsError("range coordinates differ from the requested interval")
    if observation.total_length != descriptor.size:
        raise RemoteSafetensorsError("range total length differs from the pinned source size")
    if len(data) != length:
        raise RemoteSafetensorsError("range byte count differs from the requested interval")
    digest = hashlib.sha256(data).hexdigest()
    if observation.content_digest != digest:
        raise RemoteSafetensorsError("range content digest does not verify")
    record = {
        "start": start,
        "end": expected_end,
        "byte_length": length,
        "sha256": digest,
        "response_status": observation.response_status,
        "revision_id": observation.revision_id,
    }
    return data, record


def compile_remote_safetensors_to_gtn(
    source: Any,
    output_path: Path,
    *,
    profile: str = "hybrid_v1",
    scope: str = "text",
    selected_tensor_names: list[str] | None = None,
    source_resolution: Any | None = None,
    export_acgt: bool = False,
    receipt_path: Path | None = None,
    range_chunk_bytes: int = 1 << 20,
    max_header_bytes: int = 16 << 20,
    chunk_rows: int = 1024,
) -> dict[str, Any]:
    """Fetch selected tensor ranges and compile them into a sealed GenomicTensor.

    source must expose FileVisor-compatible describe() and read_range(start, length)
    methods. Its source revision must have a strong or weak validator so multiple
    ranges can be bound to one revision.

    The temporary file is sparse: unselected tensor regions are never fetched or
    written. scope='text' therefore compiles only language_model.* tensors.
    """
    if profile not in VALID_PROFILES:
        raise ValueError(f"unsupported profile {profile!r}; choose from {VALID_PROFILES}")
    if scope not in VALID_SCOPES:
        raise ValueError(f"unsupported scope {scope!r}; choose from {VALID_SCOPES}")
    for name, value in (
        ("range_chunk_bytes", range_chunk_bytes),
        ("max_header_bytes", max_header_bytes),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    descriptor = source.describe()
    total_size = descriptor.size
    if type(total_size) is not int or total_size < 9:
        raise RemoteSafetensorsError("remote source must expose a valid non-empty object size")
    if descriptor.revision_strength not in ("strong", "weak"):
        raise RemoteSafetensorsError(
            "multi-range compilation requires a strong or weak source revision validator"
        )

    resolution_record = None
    if source_resolution is not None:
        final_locator = getattr(source_resolution, "final_locator", None)
        requested_locator = getattr(source_resolution, "requested_locator", None)
        if not isinstance(final_locator, str) or final_locator != descriptor.locator:
            raise RemoteSafetensorsError("resolved object locator does not match the range source")
        if not isinstance(requested_locator, str):
            raise RemoteSafetensorsError("source resolution is missing its requested locator")
        resolved_size = getattr(source_resolution, "content_length", None)
        if resolved_size is not None and resolved_size != descriptor.size:
            raise RemoteSafetensorsError("resolved object size differs from the pinned range source")
        resolved_etag = getattr(source_resolution, "etag", None)
        if resolved_etag is not None and resolved_etag != descriptor.etag:
            raise RemoteSafetensorsError("resolved object ETag differs from the pinned range source")
        redirect_chain = getattr(source_resolution, "redirect_chain", None)
        if not isinstance(redirect_chain, (list, tuple)):
            raise RemoteSafetensorsError("source resolution has an invalid redirect chain")
        safe_chain = []
        for hop in redirect_chain:
            if (not isinstance(hop, (list, tuple)) or len(hop) != 3
                    or type(hop[0]) is not int
                    or not isinstance(hop[1], str) or not isinstance(hop[2], str)):
                raise RemoteSafetensorsError("source resolution contains a malformed redirect hop")
            safe_chain.append([hop[0], hop[1], hop[2]])
        resolution_record = {
            "requested_locator": requested_locator,
            "final_locator": final_locator,
            "redirect_chain": safe_chain,
            "status": int(getattr(source_resolution, "status", 0)),
            "content_length": resolved_size,
            "etag": resolved_etag,
        }

    budget = getattr(source, "budget", None)
    if budget is not None:
        per_range_limit = min(
            int(getattr(budget, "max_bytes", range_chunk_bytes)),
            int(getattr(budget, "max_memory_bytes", range_chunk_bytes)),
        )
        range_chunk_bytes = min(range_chunk_bytes, per_range_limit)
    if range_chunk_bytes < 1:
        raise RemoteSafetensorsError("source range budget does not permit payload reads")

    range_records: list[dict[str, Any]] = []
    remote_payload_bytes = 0

    def read_span(start: int, length: int) -> bytes:
        nonlocal remote_payload_bytes
        chunks: list[bytes] = []
        cursor = 0
        while cursor < length:
            take = min(range_chunk_bytes, length - cursor)
            data, record = _observation_bytes(source, descriptor, start + cursor, take)
            chunks.append(data)
            range_records.append(record)
            remote_payload_bytes += take
            cursor += take
        return b"".join(chunks)

    prefix = read_span(0, 8)
    header_length = struct.unpack("<Q", prefix)[0]
    if header_length < 2 or header_length > max_header_bytes:
        raise RemoteSafetensorsError("Safetensors header length is outside the configured bound")
    data_base = 8 + header_length
    if data_base > total_size:
        raise RemoteSafetensorsError("Safetensors header extends beyond the remote object")
    header_raw = read_span(8, header_length)
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RemoteSafetensorsError("Safetensors header is not valid UTF-8 JSON") from exc
    if not isinstance(header, dict):
        raise RemoteSafetensorsError("Safetensors header root must be an object")

    all_names = sorted(name for name in header if name != "__metadata__")
    scope_tensor_names = filter_tensor_names(all_names, scope)
    if selected_tensor_names is None:
        tensor_names = scope_tensor_names
    else:
        if (not isinstance(selected_tensor_names, list)
                or any(not isinstance(name, str) or not name for name in selected_tensor_names)):
            raise RemoteSafetensorsError("selected_tensor_names must be a list of non-empty names")
        if len(set(selected_tensor_names)) != len(selected_tensor_names):
            raise RemoteSafetensorsError("selected_tensor_names must not contain duplicates")
        requested = set(selected_tensor_names)
        unknown = requested - set(scope_tensor_names)
        if unknown:
            raise RemoteSafetensorsError(
                f"selected tensors are absent or outside scope: {sorted(unknown)}"
            )
        if not requested:
            raise RemoteSafetensorsError("selected_tensor_names must not be empty")
        tensor_names = [name for name in scope_tensor_names if name in requested]
    if not tensor_names:
        raise RemoteSafetensorsError(f"no tensors are available for scope {scope!r}")

    selected: list[tuple[str, int, int]] = []
    for name in tensor_names:
        meta = header[name]
        if not isinstance(meta, dict):
            raise RemoteSafetensorsError(f"tensor metadata for {name!r} is not an object")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        itemsize = dtype_itemsize(dtype)
        if (not isinstance(shape, list)
                or any(type(dim) is not int or dim < 0 for dim in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(offset) is not int for offset in offsets)):
            raise RemoteSafetensorsError(f"tensor metadata for {name!r} is malformed")
        start, end = offsets
        if start < 0 or end < start or data_base + end > total_size:
            raise RemoteSafetensorsError(f"tensor offsets for {name!r} exceed the source object")
        elements = math.prod(shape) if shape else 1
        if end - start != elements * itemsize:
            raise RemoteSafetensorsError(f"tensor byte length contradicts shape/dtype for {name!r}")
        selected.append((name, start, end))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, staging_name = tempfile.mkstemp(
        prefix=".remote-safetensors-", suffix=".safetensors",
        dir=str(output_path.parent),
    )
    staging_path = Path(staging_name)
    try:
        with os.fdopen(fd, "w+b") as staged:
            staged.truncate(total_size)
            staged.seek(0)
            staged.write(prefix)
            staged.write(header_raw)

            tensor_observations: dict[str, dict[str, Any]] = {}
            for tensor_name, offset_start, offset_end in selected:
                cursor = offset_start
                tensor_hash = hashlib.sha256()
                tensor_ranges: list[dict[str, Any]] = []
                while cursor < offset_end:
                    take = min(range_chunk_bytes, offset_end - cursor)
                    absolute_start = data_base + cursor
                    data, record = _observation_bytes(
                        source, descriptor, absolute_start, take
                    )
                    record["tensor"] = tensor_name
                    range_records.append(record)
                    tensor_ranges.append(record)
                    tensor_hash.update(data)
                    remote_payload_bytes += take
                    staged.seek(absolute_start)
                    staged.write(data)
                    cursor += take
                tensor_observations[tensor_name] = {
                    "sha256": tensor_hash.hexdigest(),
                    "ranges": tensor_ranges,
                }
            staged.flush()

        compiler_receipt = compile_safetensors_to_gtn(
            staging_path,
            output_path,
            profile=profile,
            scope=scope,
            export_acgt=export_acgt,
            receipt_path=None,
            chunk_rows=chunk_rows,
            selected_tensor_names=tensor_names,
        )

        output_hash = hashlib.sha256()
        with output_path.open("rb") as result_file:
            for block in iter(lambda: result_file.read(1 << 20), b""):
                output_hash.update(block)

        source_identity = descriptor.to_dict() if callable(getattr(descriptor, "to_dict", None)) else {
            "source_id": descriptor.source_id,
            "size": descriptor.size,
            "revision_id": descriptor.revision_id,
            "revision_strength": descriptor.revision_strength,
        }
        information_envelopes = []
        for tensor_name, offset_start, offset_end in selected:
            meta = header[tensor_name]
            observation = tensor_observations[tensor_name]
            tensor_ranges = observation["ranges"]
            byte_length = offset_end - offset_start
            absolute_start = data_base + offset_start
            absolute_end = data_base + offset_end - 1
            range_labels = [
                f"bytes {record['start']}-{record['end']}/{total_size}"
                for record in tensor_ranges
            ]
            evidence = {
                "revision_verified": True,
                "revision_id": descriptor.revision_id,
                "revision_strength": descriptor.revision_strength,
            }
            if tensor_ranges:
                evidence.update({
                    "http_status": 206,
                    "range": range_labels[0] if len(range_labels) == 1 else (
                        f"{range_labels[0]} (+{len(range_labels) - 1} additional)"
                    ),
                    "ranges": range_labels,
                    "range_digests": [record["sha256"] for record in tensor_ranges],
                    "etag": descriptor.etag,
                })
            information_envelopes.append({
                "schema_version": "gtn.model-information/1",
                "source": {
                    "provider": "https",
                    "source_id": descriptor.source_id,
                    "uri": descriptor.locator,
                    "revision": descriptor.revision_id,
                },
                "artifact": {
                    "kind": "tensor_range" if byte_length else "tensor_header",
                    "logical_name": tensor_name,
                    "encoding": meta["dtype"],
                },
                "scope": "verified_range" if byte_length else "metadata_only",
                "locator": {
                    "shard": descriptor.locator,
                    "tensor": tensor_name,
                    "start": absolute_start,
                    "end": absolute_end,
                    "tensor_offset_start": offset_start,
                    "tensor_offset_end": offset_end,
                },
                "content": {
                    "byte_length": byte_length,
                    "sha256": observation["sha256"],
                },
                "interpretation": {
                    "layout": "safetensors",
                    "shape": meta["shape"],
                    "dtype": meta["dtype"],
                    "itemsize": dtype_itemsize(meta["dtype"]),
                },
                "evidence": evidence,
                "cost": {
                    "payload_bytes": byte_length,
                    "range_requests": len(tensor_ranges),
                    "source_request_count": int(getattr(source, "request_count", 0)),
                    "source_bytes_transferred": int(
                        getattr(source, "bytes_transferred", remote_payload_bytes)
                    ),
                },
            })
        receipt = {
            "schema": "vld.genomic_algebra.remote_safetensors_receipt/1.0",
            "contains_float": False,
            "source": source_identity,
            "source_resolution": resolution_record,
            "scope": scope,
            "profile": profile,
            "selected_tensor_count": len(selected),
            "selected_tensor_names": [item[0] for item in selected],
            "remote_object_bytes": total_size,
            "remote_payload_bytes": remote_payload_bytes,
            "range_count": len(range_records),
            "range_chunk_bytes": range_chunk_bytes,
            "source_request_count": int(getattr(source, "request_count", 0)),
            "source_range_read_count": int(getattr(source, "range_read_count", len(range_records))),
            "source_bytes_transferred": int(getattr(source, "bytes_transferred", remote_payload_bytes)),
            "sparse_staging_logical_bytes": total_size,
            "sparse_staging_payload_bytes": remote_payload_bytes,
            "ranges": range_records,
            "information_envelopes": information_envelopes,
            "output_gtn": output_path.name,
            "output_gtn_bytes": output_path.stat().st_size,
            "output_gtn_sha256": output_hash.hexdigest(),
            "compiler_receipt": compiler_receipt,
        }
        if receipt_path is not None:
            receipt_path = Path(receipt_path)
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(
                json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        return receipt
    finally:
        try:
            staging_path.unlink()
        except FileNotFoundError:
            pass
