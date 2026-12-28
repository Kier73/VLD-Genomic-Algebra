"""Refresh or audit MANIFEST.json using the repository's canonical digest rule."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def manifest_digest(data: dict[str, Any]) -> str:
    core = {key: value for key, value in data.items() if key != "manifest_sha256"}
    canonical = json.dumps(
        core, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return sha256(data["schema"].encode("ascii") + b"\x00" + canonical)


def refresh(data: dict[str, Any], root: Path, add_paths: list[str]) -> dict[str, Any]:
    entries = {item["path"]: item for item in data["files"]}
    for relative in add_paths:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or relative == "MANIFEST.json":
            raise ValueError(f"unsafe manifest path: {relative}")
        entries[relative] = {"path": relative}
    refreshed = []
    for relative in sorted(entries):
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe manifest path: {relative}")
        raw = (root / path).read_bytes()
        refreshed.append({
            "path": relative,
            "bytes": len(raw),
            "sha256": sha256(raw),
        })
    data["files"] = refreshed
    data["file_count"] = len(refreshed)
    data["total_bytes"] = sum(item["bytes"] for item in refreshed)
    data["max_file_bytes"] = max((item["bytes"] for item in refreshed), default=0)
    data["contains_float"] = False
    data["manifest_sha256"] = manifest_digest(data)
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", default="MANIFEST.json")
    parser.add_argument("--add", action="append", default=[])
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    manifest_path = args.root / args.manifest
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    current = original.get("manifest_sha256")
    expected = manifest_digest(original)
    original_entries = {item["path"]: item for item in original["files"]}
    refreshed = json.loads(json.dumps(original))
    data = refresh(refreshed, args.root, args.add)
    stale_files = [
        item["path"] for item in data["files"]
        if original_entries.get(item["path"]) != item
    ]
    metadata_matches = (
        original.get("contains_float") is False
        and original.get("file_count") == data["file_count"]
        and original.get("total_bytes") == data["total_bytes"]
        and original.get("max_file_bytes") == data["max_file_bytes"]
    )
    report = {
        "expected_manifest_sha256": expected,
        "current_manifest_sha256": current,
        "file_count": data["file_count"],
        "total_bytes": data["total_bytes"],
        "stale_files": stale_files,
        "metadata_matches": metadata_matches,
        "matches": expected == current and not stale_files and metadata_matches,
    }
    print(json.dumps(report, sort_keys=True))
    if args.write:
        manifest_path.write_text(
            json.dumps(data, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        return 0
    if args.report:
        return 0
    return 0 if expected == current and not stale_files and metadata_matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
