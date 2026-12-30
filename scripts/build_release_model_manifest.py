#!/usr/bin/env python3
"""Probe a published GitHub Release asset and seal its vl.model-manifest.v1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from vld_genomic_algebra.github_release import (
    GitHubReleaseAssetError,
    build_release_model_manifest,
)
from vld_genomic_algebra.model_info_protocol import is_strong_etag


ALLOWED_FINAL_HOSTS = {"release-assets.githubusercontent.com"}


def probe_release_asset(asset_url: str, *, timeout_seconds: int = 30) -> tuple[str, int, str]:
    """HEAD the public asset, follow redirects, and return its real ETag and length."""
    parsed = urlsplit(asset_url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "github.com"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or parsed.query
        or parsed.fragment
        or "/releases/download/" not in parsed.path
    ):
        raise GitHubReleaseAssetError("asset URL must be a clean public HTTPS GitHub Release URL")

    request = Request(
        asset_url,
        headers={
            "Accept": "*/*",
            "Accept-Encoding": "identity",
            "User-Agent": "VLD-Release-Manifest-Probe/1.0",
        },
        method="HEAD",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            final = urlsplit(response.geturl())
            final_host = (final.hostname or "").lower()
            if (
                response.status != 200
                or final.scheme.lower() != "https"
                or final_host not in ALLOWED_FINAL_HOSTS
                or final.port not in (None, 443)
                or final.username is not None
                or final.password is not None
            ):
                raise GitHubReleaseAssetError("Release asset did not resolve to the approved HTTPS CDN")
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise GitHubReleaseAssetError("Release asset returned a non-identity content encoding")
            etag = response.headers.get("ETag", "")
            raw_size = response.headers.get("Content-Length", "")
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise GitHubReleaseAssetError("Public GitHub Release HEAD probe failed") from exc

    if not is_strong_etag(etag):
        raise GitHubReleaseAssetError(f"Release CDN did not provide a strong ETag: {etag!r}")
    if not raw_size.isdigit() or int(raw_size) < 1:
        raise GitHubReleaseAssetError(f"Release CDN Content-Length is invalid: {raw_size!r}")
    return etag, int(raw_size), final_host


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gtn", type=Path, required=True)
    parser.add_argument("--asset-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=30)
    args = parser.parse_args()

    etag, asset_size, final_host = probe_release_asset(
        args.asset_url, timeout_seconds=args.timeout_seconds
    )
    manifest = build_release_model_manifest(
        args.gtn,
        asset_url=args.asset_url,
        asset_etag=etag,
        asset_size=asset_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({
        "status": "manifest_sealed",
        "asset_url": args.asset_url,
        "final_host": final_host,
        "etag": etag,
        "total_bytes": asset_size,
        "artifact_sha256": manifest["artifact"]["artifact_sha256"],
        "manifest_sha256": manifest["provenance"]["manifest_sha256"],
        "output": str(args.output),
    }, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
