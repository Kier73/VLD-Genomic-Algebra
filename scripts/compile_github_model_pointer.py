#!/usr/bin/env python3
"""Compile a commit-pinned GitHub model pointer from its external host into GTN."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from filevisor.contracts import ResourceBudget
from filevisor.http_range import RemoteHTTPSource, resolve_public_https_redirects
from vld_genomic_algebra.github_pointer import compile_github_model_pointer_to_gtn


DEFAULT_ALLOWED_HOSTS = {
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cas-bridge.xethub.hf.co",
    "cas-server.xethub.hf.co",
    "transfer.xethub.hf.co",
    "us.aws.cdn.hf.co",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", default="Kier73/VLD-Genomic-Algebra")
    parser.add_argument("--pointer-path", default="model_sources/embeddinggemma2.model_source.json")
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/embeddinggemma2-text.gtn"))
    parser.add_argument("--receipt", type=Path, default=Path("artifacts/embeddinggemma2-text.receipt.json"))
    parser.add_argument("--range-chunk-bytes", type=int, default=1 << 20)
    parser.add_argument("--max-total-bytes", type=int, default=2 << 30)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument("--allowed-host", action="append", default=[])
    args = parser.parse_args()

    allowed_hosts = set(args.allowed_host) if args.allowed_host else set(DEFAULT_ALLOWED_HOSTS)
    budget = ResourceBudget(
        max_bytes=args.range_chunk_bytes,
        max_total_bytes=args.max_total_bytes,
        max_requests=10000,
        max_memory_bytes=args.range_chunk_bytes,
        timeout_seconds=args.timeout_seconds,
    )

    def source_factory(final_url: str, *, allowed_hosts: set[str]):
        return RemoteHTTPSource(
            final_url,
            allowed_hosts=allowed_hosts,
            budget=budget,
        )

    receipt = compile_github_model_pointer_to_gtn(
        args.repository,
        args.pointer_path,
        args.commit_sha,
        args.output,
        allowed_hosts=allowed_hosts,
        resolve_url=resolve_public_https_redirects,
        source_factory=source_factory,
        receipt_path=args.receipt,
        range_chunk_bytes=args.range_chunk_bytes,
    )
    print(json.dumps({
        "status": "completed",
        "repository": args.repository,
        "pointer_path": args.pointer_path,
        "pointer_commit": args.commit_sha,
        "model": receipt["github_model_pointer"]["model"]["name"],
        "model_revision": receipt["github_model_pointer"]["source"]["revision"],
        "selected_tensor_count": receipt["selected_tensor_count"],
        "remote_payload_bytes": receipt["remote_payload_bytes"],
        "output_gtn": receipt["output_gtn"],
        "output_gtn_bytes": receipt["output_gtn_bytes"],
        "output_gtn_sha256": receipt["output_gtn_sha256"],
        "receipt": str(args.receipt),
    }, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
