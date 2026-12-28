#!/usr/bin/env python3
"""Probe a GitHub-pinned model pointer through one bounded external-host byte range."""
from __future__ import annotations

import argparse
import hashlib
import json
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from filevisor.contracts import ResourceBudget
from filevisor.http_range import RemoteHTTPSource, resolve_public_https_redirects
from vld_genomic_algebra.github_pointer import discover_github_model_pointer


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def first_redirect_host(url: str) -> str | None:
    opener = build_opener(_NoRedirect)
    request = Request(url, headers={"User-Agent": "VLD-Genomic-Algebra/1.0"}, method="HEAD")
    try:
        with opener.open(request, timeout=20):
            return None
    except HTTPError as exc:
        if 300 <= exc.code < 400:
            location = exc.headers.get("Location")
            if location:
                return urlsplit(urljoin(url, location)).hostname
        raise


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
    args = parser.parse_args()

    pointer = discover_github_model_pointer(
        args.repository, args.pointer_path, args.commit_sha
    )
    allowed_hosts = set(DEFAULT_ALLOWED_HOSTS)
    source_url = pointer["source"]["url"]
    first_host = first_redirect_host(source_url)
    print(json.dumps({"first_redirect_host": first_host}, sort_keys=True))
    resolution = resolve_public_https_redirects(
        source_url, allowed_hosts=allowed_hosts
    )
    final_url = getattr(resolution, "final_url", None)
    if not isinstance(final_url, str) or not final_url:
        raise SystemExit("model host resolver returned no final URL")

    budget = ResourceBudget(
        max_bytes=1,
        max_total_bytes=1,
        max_requests=2,
        max_memory_bytes=1,
        timeout_seconds=20,
    )
    source = RemoteHTTPSource(
        final_url,
        allowed_hosts=allowed_hosts,
        budget=budget,
    )
    descriptor = source.describe()
    observation = source.read_range(0, 1)
    raw = bytes(observation.data)
    if len(raw) != 1:
        raise SystemExit("host probe did not return exactly one byte")
    if observation.response_status != 206 or observation.start != 0 or observation.end != 0:
        raise SystemExit("host probe did not return the exact HTTP 206 range")
    if observation.total_length != descriptor.size:
        raise SystemExit("host range total length differs from pinned source descriptor")
    if not descriptor.revision_id or not descriptor.etag:
        raise SystemExit("host source did not expose a revision validator")

    result = {
        "status": "host_range_probe_passed",
        "github_repository": pointer["repository"],
        "github_pointer_path": pointer["path"],
        "github_pointer_commit": pointer["commit_sha"],
        "github_pointer_blob_sha": pointer["git_blob_sha"],
        "model": pointer["model"]["name"],
        "model_revision": pointer["source"]["revision"],
        "declared_model_sha256": pointer["source"]["sha256"],
        "declared_model_sha256_status": "not_verified_one_byte_probe",
        "host": urlsplit(final_url).hostname,
        "source_size_bytes": descriptor.size,
        "source_revision_id": descriptor.revision_id,
        "source_revision_strength": descriptor.revision_strength,
        "range_status": observation.response_status,
        "range_start": observation.start,
        "range_end": observation.end,
        "range_bytes": len(raw),
        "range_sha256": hashlib.sha256(raw).hexdigest(),
    }
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
