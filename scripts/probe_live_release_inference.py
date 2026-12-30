#!/usr/bin/env python3
"""Execute one verified Q16.16 layer projection from a public GitHub Release over HTTP 206."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from vld_genomic_algebra.model_info_protocol import (
    SelectiveModelClient,
    execute_intention_without_downloading,
    is_strong_etag,
)


MEMORY_BUDGET_BYTES = 256 << 20
DEFAULT_MAX_RATIO_PPM = 10_000  # strictly less than 1%


def run_probe(
    *,
    release_base_url: str,
    model_asset: str,
    manifest_asset: str,
    layer_index: int,
    max_total_bytes: int,
    max_ratio_ppm: int,
) -> dict:
    base = urlsplit(release_base_url)
    if (
        base.scheme != "https"
        or base.hostname != "github.com"
        or base.username is not None
        or base.password is not None
        or base.query
        or base.fragment
    ):
        raise ValueError("release_base_url must be a clean HTTPS github.com Release directory")
    if not model_asset.startswith("/") or not manifest_asset.startswith("/"):
        raise ValueError("release asset paths must be absolute paths within the selected Release")
    if type(layer_index) is not int or layer_index < 0:
        raise ValueError("layer_index must be a non-negative integer")
    if type(max_total_bytes) is not int or max_total_bytes < 1:
        raise ValueError("max_total_bytes must be a positive integer")
    if type(max_ratio_ppm) is not int or not 1 <= max_ratio_ppm <= DEFAULT_MAX_RATIO_PPM:
        raise ValueError("max_ratio_ppm must be between 1 and 10000")

    client = SelectiveModelClient(
        base_url=release_base_url,
        range_chunk_bytes=1 << 16,
        max_total_bytes=max_total_bytes,
        max_requests=512,
        timeout_seconds=30,
    )
    manifest = client.fetch_manifest(manifest_asset)
    if manifest["format"] != "gtn1":
        raise RuntimeError("Remote manifest is not a GTN1 model")
    if manifest["provenance"]["source_uri"] != release_base_url.rstrip("/") + model_asset:
        raise RuntimeError("Remote manifest source URI does not match the requested Release asset")
    if not is_strong_etag(manifest["artifact"]["revision_etag"]):
        raise RuntimeError("Remote manifest is not pinned to a strong asset ETag")

    result = execute_intention_without_downloading(
        client=client,
        intention="layer_block_projection",
        manifest=manifest,
        params={"layer_index": layer_index},
        model_path=model_asset,
    )
    telemetry = result["acquisition"]
    output = result["output_q16"]
    if not isinstance(output, np.ndarray) or output.dtype != np.dtype("int32"):
        raise RuntimeError("Remote execution did not produce a Q16.16 int32 output")
    output_sha = hashlib.sha256(output.astype("<i4", copy=False).tobytes()).hexdigest()
    if output_sha != result["output_sha256"]:
        raise RuntimeError("Q16.16 output digest mismatch")

    rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    checks = {
        "zero_full_gets": int(telemetry["full_get_requests"]) == 0,
        "at_least_one_range": int(telemetry["range_requests"]) > 0,
        "verified_regions": int(telemetry["verified_region_count"]) > 0,
        "strong_etag": is_strong_etag(str(telemetry["etag"])),
        "strict_byte_budget": int(telemetry["bytes_fetched"]) < int(telemetry["total_model_bytes"]),
        "sub_one_percent_transfer": int(telemetry["acquisition_ratio_ppm"]) < max_ratio_ppm,
        "bounded_transfer": int(telemetry["bytes_fetched"]) <= max_total_bytes,
        "bounded_memory": rss_bytes < MEMORY_BUDGET_BYTES,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"Live remote inference invariant failure(s): {failed}")

    return {
        "schema": "vl.live-remote-inference-receipt.v1",
        "contains_float": False,
        "status": "passed",
        "model_id": manifest["model_id"],
        "model_version": manifest["model_version"],
        "model_format": manifest["format"],
        "source_uri": manifest["provenance"]["source_uri"],
        "manifest_sha256": manifest["provenance"]["manifest_sha256"],
        "artifact_sha256": manifest["artifact"]["artifact_sha256"],
        "etag": str(telemetry["etag"]),
        "intention": "layer_block_projection",
        "layer_index": layer_index,
        "target_regions": list(result["target_regions"]),
        "resolved_regions": list(result["resolved_regions"]),
        "bytes_fetched": int(telemetry["bytes_fetched"]),
        "total_model_bytes": int(telemetry["total_model_bytes"]),
        "acquisition_ratio_ppm": int(telemetry["acquisition_ratio_ppm"]),
        "max_acquisition_ratio_ppm": max_ratio_ppm,
        "range_requests": int(telemetry["range_requests"]),
        "total_http_requests": int(telemetry["total_http_requests"]),
        "full_get_requests": int(telemetry["full_get_requests"]),
        "verified_region_count": int(telemetry["verified_region_count"]),
        "output_sha256": output_sha,
        "output_dimension": int(output.shape[0]),
        "elapsed_us": int(result["elapsed_us"]),
        "peak_rss_bytes": rss_bytes,
        "memory_budget_bytes": MEMORY_BUDGET_BYTES,
        "zero_float_q16_runtime": True,
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-base-url", required=True)
    parser.add_argument("--model-asset", default="/eg2_text_hybrid_v1.gtn")
    parser.add_argument("--manifest-asset", default="/eg2_text_hybrid_v1.model-manifest.json")
    parser.add_argument("--layer-index", type=int, default=0)
    parser.add_argument("--max-total-bytes", type=int, default=8 << 20)
    parser.add_argument("--max-ratio-ppm", type=int, default=DEFAULT_MAX_RATIO_PPM)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    receipt = run_probe(
        release_base_url=args.release_base_url,
        model_asset=args.model_asset,
        manifest_asset=args.manifest_asset,
        layer_index=args.layer_index,
        max_total_bytes=args.max_total_bytes,
        max_ratio_ppm=args.max_ratio_ppm,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
