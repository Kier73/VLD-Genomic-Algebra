"""Discover a GitHub release asset, then compile its host-served Safetensors ranges to GTN.

GitHub is used as the metadata/control plane. The asset's browser URL is handed
to FileVisor's allowlisted redirect resolver and revision-pinned range source;
model payload bytes are never executed and unselected tensors are not fetched.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from .remote_safetensors import compile_remote_safetensors_to_gtn


class GitHubReleaseAssetError(ValueError):
    """GitHub release metadata cannot be admitted as a model source."""


@dataclass(frozen=True)
class GitHubReleaseAsset:
    repository: str
    release_id: int
    tag_name: str
    asset_id: int
    asset_name: str
    size: int
    download_url: str
    api_url: str
    declared_digest: str | None
    content_type: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fetch_json(url: str, *, timeout_seconds: float = 15.0,
                max_response_bytes: int = 2 << 20) -> dict[str, Any]:
    request = Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "VLD-Genomic-Algebra/1.0",
        },
        method="GET",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            if response.status != 200:
                raise GitHubReleaseAssetError(
                    f"GitHub release metadata returned HTTP {response.status}"
                )
            raw = response.read(max_response_bytes + 1)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise GitHubReleaseAssetError("GitHub release metadata request failed") from exc
    if len(raw) > max_response_bytes:
        raise GitHubReleaseAssetError("GitHub release metadata exceeds the configured bound")
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GitHubReleaseAssetError("GitHub release metadata is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise GitHubReleaseAssetError("GitHub release metadata root must be an object")
    return value


def discover_github_release_asset(
    repository: str,
    tag: str,
    asset_name: str,
    *,
    fetch_json: Callable[[str], dict[str, Any]] | None = None,
) -> GitHubReleaseAsset:
    """Resolve one exact uploaded asset from a public GitHub release tag."""
    if not isinstance(repository, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository
    ):
        raise GitHubReleaseAssetError("repository must be an owner/name pair")
    if not isinstance(tag, str) or not tag or len(tag) > 200:
        raise GitHubReleaseAssetError("tag must be a non-empty string of at most 200 characters")
    if not isinstance(asset_name, str) or not asset_name or len(asset_name) > 255:
        raise GitHubReleaseAssetError("asset_name must be a non-empty filename")
    api_url = (
        "https://api.github.com/repos/"
        + repository
        + "/releases/tags/"
        + quote(tag, safe="")
    )
    metadata = (fetch_json or _fetch_json)(api_url)
    if metadata.get("tag_name") != tag:
        raise GitHubReleaseAssetError("release tag does not match the requested tag")
    if metadata.get("draft") is True:
        raise GitHubReleaseAssetError("draft releases are not admissible model sources")
    assets = metadata.get("assets")
    if not isinstance(assets, list):
        raise GitHubReleaseAssetError("release assets must be a list")
    matches = [
        item for item in assets
        if isinstance(item, dict) and item.get("name") == asset_name
    ]
    if len(matches) != 1:
        raise GitHubReleaseAssetError(
            "release must contain exactly one asset with the requested name"
        )
    item = matches[0]
    if item.get("state") not in (None, "uploaded"):
        raise GitHubReleaseAssetError("release asset is not fully uploaded")
    download_url = item.get("browser_download_url")
    parsed = urlsplit(download_url if isinstance(download_url, str) else "")
    if (
        parsed.scheme != "https"
        or parsed.hostname != "github.com"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or parsed.query
        or parsed.fragment
    ):
        raise GitHubReleaseAssetError(
            "release asset must use a credential-free HTTPS github.com download URL"
        )
    size = item.get("size")
    release_id = metadata.get("id")
    asset_id = item.get("id")
    if any(type(value) is not int or value < 0 for value in (size, release_id, asset_id)):
        raise GitHubReleaseAssetError("release and asset identifiers and size must be integers")
    digest = item.get("digest")
    if digest is not None and (
        not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    ):
        raise GitHubReleaseAssetError("asset digest must be a SHA-256 digest when supplied")
    return GitHubReleaseAsset(
        repository=repository,
        release_id=release_id,
        tag_name=tag,
        asset_id=asset_id,
        asset_name=asset_name,
        size=size,
        download_url=download_url,
        api_url=api_url,
        declared_digest=digest,
        content_type=item.get("content_type") if isinstance(item.get("content_type"), str) else None,
    )



def build_release_model_manifest(
    gtn_path: Path,
    *,
    asset_url: str,
    asset_etag: str,
    asset_size: int,
    model_id: str = "google-embeddinggemma2-text",
    model_version: str = "1.0.0",
) -> dict[str, Any]:
    """Build a signed model manifest pinned to the *observed* public Release asset ETag.

    The GTN file's SHA-256 remains the content identity. The HTTP ETag is a separate
    revision validator and must come from a live HEAD of the published asset; deriving
    it from the local file digest would incorrectly assume the host's validator format.
    """
    from .model_info_protocol import (
        build_manifest_from_gtn,
        compute_manifest_sha256,
        is_strong_etag,
        validate_model_manifest,
    )

    if not isinstance(asset_url, str) or len(asset_url) > 4096:
        raise GitHubReleaseAssetError("asset_url must be a bounded HTTPS GitHub Release URL")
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
        raise GitHubReleaseAssetError(
            "asset_url must be a credential-free HTTPS github.com /releases/download/ URL"
        )
    if not is_strong_etag(asset_etag):
        raise GitHubReleaseAssetError("published asset must expose a strong ETag")
    if type(asset_size) is not int or asset_size < 1:
        raise GitHubReleaseAssetError("asset_size must be a positive integer")

    path = Path(gtn_path)
    if not path.is_file() or path.stat().st_size != asset_size:
        raise GitHubReleaseAssetError("local GTN size differs from the published Release asset")

    manifest = build_manifest_from_gtn(
        path,
        model_id=model_id,
        model_version=model_version,
        source_uri=asset_url,
    )
    manifest["artifact"]["revision_etag"] = asset_etag
    manifest["artifact"]["revision_strength"] = "strong"
    manifest["provenance"]["manifest_sha256"] = "0" * 64
    manifest["provenance"]["manifest_sha256"] = compute_manifest_sha256(manifest)
    return validate_model_manifest(manifest)

def compile_github_release_asset_to_gtn(
    repository: str,
    tag: str,
    asset_name: str,
    output_path: Path,
    *,
    allowed_hosts: set[str],
    resolve_url: Callable[..., Any],
    source_factory: Callable[..., Any],
    fetch_json: Callable[[str], dict[str, Any]] | None = None,
    profile: str = "hybrid_v1",
    scope: str = "text",
    selected_tensor_names: list[str] | None = None,
    receipt_path: Path | None = None,
    **compiler_options: Any,
) -> dict[str, Any]:
    """Bridge GitHub release metadata to FileVisor range acquisition and GTN."""
    if not isinstance(allowed_hosts, set) or not allowed_hosts:
        raise GitHubReleaseAssetError("an explicit non-empty HTTPS host allowlist is required")
    asset = discover_github_release_asset(
        repository, tag, asset_name, fetch_json=fetch_json
    )
    resolution = resolve_url(asset.download_url, allowed_hosts=allowed_hosts)
    final_url = getattr(resolution, "final_url", None)
    if not isinstance(final_url, str) or not final_url:
        raise GitHubReleaseAssetError("host resolver did not return a final safe URL")
    resolved_size = getattr(resolution, "content_length", None)
    if resolved_size != asset.size:
        raise GitHubReleaseAssetError(
            "resolved host object size differs from GitHub release asset metadata"
        )
    source = source_factory(final_url, allowed_hosts=allowed_hosts)
    receipt = compile_remote_safetensors_to_gtn(
        source,
        output_path,
        profile=profile,
        scope=scope,
        selected_tensor_names=selected_tensor_names,
        source_resolution=resolution,
        receipt_path=None,
        **compiler_options,
    )
    receipt["github_release_asset"] = {
        **asset.to_dict(),
        "resolved_url": final_url,
        "declared_digest_status": (
            "not_verified_partial_ingestion" if asset.declared_digest else "not_provided"
        ),
    }
    if receipt_path is not None:
        receipt_path = Path(receipt_path)
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(
            json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return receipt
