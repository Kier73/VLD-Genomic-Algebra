"""Compile a GitHub-pinned model pointer into GTN using the model's host URL.

GitHub carries the immutable model pointer and provenance. The large Safetensors
payload remains on its declared host and is acquired through FileVisor range reads.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Callable
from urllib.parse import quote, urlsplit
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .integrity import verify_compiled_gtn_container
from .remote_safetensors import compile_remote_safetensors_to_gtn


class GitHubModelPointerError(ValueError):
    """A GitHub model pointer cannot be admitted."""


def _github_json(url: str) -> dict[str, Any]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "VLD-Genomic-Algebra/1.0",
    }
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, headers=headers, method="GET")
    try:
        with urlopen(request, timeout=15) as response:
            if response.status != 200:
                raise GitHubModelPointerError(
                    f"GitHub contents API returned HTTP {response.status}"
                )
            raw = response.read((2 << 20) + 1)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise GitHubModelPointerError("GitHub model pointer fetch failed") from exc
    if len(raw) > 2 << 20:
        raise GitHubModelPointerError("GitHub model pointer response exceeds 2 MiB")
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GitHubModelPointerError("GitHub contents response is not valid JSON") from exc
    if not isinstance(value, dict):
        raise GitHubModelPointerError("GitHub contents response root must be an object")
    return value


def discover_github_model_pointer(
    repository: str,
    path: str,
    commit_sha: str,
    *,
    fetch_file: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch and validate a model pointer file at an exact Git commit."""
    if not isinstance(repository, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository
    ):
        raise GitHubModelPointerError("repository must be an owner/name pair")
    if not isinstance(path, str) or not path or path.startswith("/") or ".." in path.split("/"):
        raise GitHubModelPointerError("pointer path must be a safe repository-relative path")
    if not isinstance(commit_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", commit_sha):
        raise GitHubModelPointerError("pointer source must be pinned to a full Git commit SHA")
    api_url = (
        f"https://api.github.com/repos/{repository}/contents/"
        f"{quote(path, safe='/')}?ref={commit_sha}"
    )
    response = (fetch_file or _github_json)(api_url)
    if response.get("encoding") != "base64" or not isinstance(response.get("content"), str):
        raise GitHubModelPointerError("GitHub pointer file must be returned as base64 content")
    try:
        encoded = "".join(response["content"].split())
        raw = base64.b64decode(encoded, validate=True)
        pointer = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GitHubModelPointerError("GitHub pointer file is not valid base64 UTF-8 JSON") from exc
    if not isinstance(pointer, dict) or pointer.get("schema") != "vld.github_model_pointer/1.0":
        raise GitHubModelPointerError("unsupported GitHub model pointer schema")
    model = pointer.get("model")
    source = pointer.get("source")
    if not isinstance(model, dict) or not isinstance(source, dict):
        raise GitHubModelPointerError("pointer must contain model and source objects")
    if model.get("format") != "safetensors":
        raise GitHubModelPointerError("only Safetensors model pointers are supported")
    if not isinstance(model.get("name"), str) or not model["name"]:
        raise GitHubModelPointerError("model.name must be a non-empty string")
    if model.get("scope", "text") not in ("text", "all"):
        raise GitHubModelPointerError("model.scope must be text or all")
    names = model.get("selected_tensor_names")
    if names is not None and (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
    ):
        raise GitHubModelPointerError("selected_tensor_names must be unique non-empty names")
    source_url = source.get("url")
    parsed = urlsplit(source_url if isinstance(source_url, str) else "")
    revision = source.get("revision")
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or parsed.query
        or parsed.fragment
    ):
        raise GitHubModelPointerError("model source URL must be credential-free HTTPS without query")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        raise GitHubModelPointerError("source.revision must be a full immutable revision hash")
    if revision not in parsed.path.split("/"):
        raise GitHubModelPointerError("source revision must appear as a URL path segment")
    expected_size = source.get("size")
    if expected_size is not None and (type(expected_size) is not int or expected_size < 9):
        raise GitHubModelPointerError("source.size must be a valid positive object size")
    declared_sha256 = source.get("sha256")
    if declared_sha256 is not None and (
        not isinstance(declared_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", declared_sha256)
    ):
        raise GitHubModelPointerError("source.sha256 must be a lowercase SHA-256 digest")
    file_sha = response.get("sha")
    if not isinstance(file_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", file_sha):
        raise GitHubModelPointerError("GitHub pointer blob SHA is missing or malformed")
    return {
        "repository": repository,
        "path": path,
        "commit_sha": commit_sha,
        "git_blob_sha": file_sha,
        "pointer_sha256": hashlib.sha256(raw).hexdigest(),
        "api_url": api_url,
        "model": {
            "name": model["name"],
            "format": model["format"],
            "scope": model.get("scope", "text"),
            "selected_tensor_names": names,
        },
        "source": {
            "provider": source.get("provider", "https"),
            "url": source_url,
            "revision": revision,
            "size": expected_size,
            "sha256": declared_sha256,
        },
    }


def compile_github_model_pointer_to_gtn(
    repository: str,
    path: str,
    commit_sha: str,
    output_path: Path,
    *,
    allowed_hosts: set[str],
    resolve_url: Callable[..., Any],
    source_factory: Callable[..., Any],
    fetch_file: Callable[[str], dict[str, Any]] | None = None,
    profile: str = "hybrid_v1",
    receipt_path: Path | None = None,
    **compiler_options: Any,
) -> dict[str, Any]:
    """Fetch a pinned GitHub pointer, then range-compile the external model host."""
    if not isinstance(allowed_hosts, set) or not allowed_hosts:
        raise GitHubModelPointerError("an explicit non-empty HTTPS host allowlist is required")
    pointer = discover_github_model_pointer(
        repository, path, commit_sha, fetch_file=fetch_file
    )
    source_url = pointer["source"]["url"]
    host = urlsplit(source_url).hostname
    if host not in allowed_hosts:
        raise GitHubModelPointerError("model pointer host is not in the explicit allowlist")
    resolution = resolve_url(source_url, allowed_hosts=allowed_hosts)
    final_url = getattr(resolution, "final_url", None)
    if not isinstance(final_url, str) or not final_url:
        raise GitHubModelPointerError("host resolver did not return a final safe URL")
    resolved_size = getattr(resolution, "content_length", None)
    expected_size = pointer["source"]["size"]
    if expected_size is not None and resolved_size != expected_size:
        raise GitHubModelPointerError("resolved host object size differs from pointer metadata")
    source = source_factory(final_url, allowed_hosts=allowed_hosts)
    receipt = compile_remote_safetensors_to_gtn(
        source,
        output_path,
        profile=profile,
        scope=pointer["model"]["scope"],
        selected_tensor_names=pointer["model"]["selected_tensor_names"],
        source_resolution=resolution,
        receipt_path=None,
        **compiler_options,
    )
    container_bytes = Path(output_path).read_bytes()
    verification = verify_compiled_gtn_container(container_bytes)
    if not verification.get("ok"):
        raise GitHubModelPointerError(
            "compiled GTN container failed Master Seal verification: "
            + str(verification.get("reason", "unknown"))
        )
    if verification.get("locus_count") != receipt.get("selected_tensor_count"):
        raise GitHubModelPointerError("verified GTN locus count differs from selected tensor count")
    if verification.get("container_sha256") != receipt.get("output_gtn_sha256"):
        raise GitHubModelPointerError("verified GTN container digest differs from compiler receipt")
    compiler_receipt = receipt.get("compiler_receipt")
    if not isinstance(compiler_receipt, dict):
        raise GitHubModelPointerError("compiler receipt is missing from remote compilation receipt")
    if verification.get("master_istar8_u32") != compiler_receipt.get("master_istar8_u32"):
        raise GitHubModelPointerError(
            "verified IStar8 master seal differs from compiler receipt "
            f"(verified={verification.get('master_istar8_u32')!r}, "
            f"receipt={compiler_receipt.get('master_istar8_u32')!r})"
        )
    if verification.get("master_val5") != compiler_receipt.get("master_val5"):
        raise GitHubModelPointerError("verified Val5 master seal differs from compiler receipt")
    receipt["container_verification"] = {
        "status": verification["status"],
        "verified": True,
        "total_bytes": verification["total_bytes"],
        "aligned_64b": verification["aligned_64b"],
        "locus_count": verification["locus_count"],
        "val5_guard": verification["val5_guard"],
        "container_sha256": verification["container_sha256"],
        "pre_seal_sha256": verification["pre_seal_sha256"],
        "master_istar8_verified": verification["master_istar8_verified"],
        "master_val5_verified": verification["master_val5_verified"],
        "locus_seals_verified": verification["locus_seals_verified"],
        "master_istar8_u32": verification["master_istar8_u32"],
        "master_val5": verification["master_val5"],
    }
    del verification
    del container_bytes

    resolved_locator = getattr(resolution, "final_locator", None)
    if not isinstance(resolved_locator, str) or not resolved_locator:
        final_parts = urlsplit(final_url)
        resolved_locator = f"{final_parts.scheme}://{final_parts.netloc}{final_parts.path}"
    receipt["github_model_pointer"] = {
        **pointer,
        "resolved_locator": resolved_locator,
        "declared_model_sha256_status": (
            "not_verified_partial_ingestion"
            if pointer["source"]["sha256"] else "not_provided"
        ),
        "pointer_commit_verified_by": "GitHub contents API ref parameter",
    }
    if receipt_path is not None:
        receipt_path = Path(receipt_path)
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(
            json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return receipt
