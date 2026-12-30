from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vld_genomic_algebra.compiler import compile_safetensors_to_gtn
from vld_genomic_algebra.experiment_a import create_experiment_a_safetensors_model
from vld_genomic_algebra.github_release import (
    build_release_model_manifest,
    GitHubReleaseAssetError,
    compile_github_release_asset_to_gtn,
    discover_github_release_asset,
)
from vld_genomic_algebra.model_info_protocol import compute_manifest_sha256, validate_model_manifest


def release_metadata(**overrides):
    value = {
        "id": 101,
        "tag_name": "model-v1",
        "draft": False,
        "assets": [{
            "id": 202,
            "name": "model.safetensors",
            "state": "uploaded",
            "size": 4096,
            "content_type": "application/octet-stream",
            "browser_download_url": (
                "https://github.com/example/models/releases/download/model-v1/model.safetensors"
            ),
            "digest": "sha256:" + "a" * 64,
        }],
    }
    value.update(overrides)
    return value


class GitHubReleaseIngestionTests(unittest.TestCase):
    def test_discovery_fetches_exact_tag_and_asset_metadata(self):
        calls = []

        def fetch(url):
            calls.append(url)
            return release_metadata()

        asset = discover_github_release_asset(
            "example/models", "model-v1", "model.safetensors", fetch_json=fetch
        )
        self.assertEqual(calls, [
            "https://api.github.com/repos/example/models/releases/tags/model-v1"
        ])
        self.assertEqual(asset.repository, "example/models")
        self.assertEqual(asset.asset_id, 202)
        self.assertEqual(asset.size, 4096)
        self.assertEqual(asset.declared_digest, "sha256:" + "a" * 64)

    def test_tag_mismatch_draft_and_ambiguous_asset_fail_closed(self):
        with self.assertRaisesRegex(GitHubReleaseAssetError, "tag"):
            discover_github_release_asset(
                "example/models", "other", "model.safetensors",
                fetch_json=lambda _: release_metadata(),
            )
        with self.assertRaisesRegex(GitHubReleaseAssetError, "draft"):
            discover_github_release_asset(
                "example/models", "model-v1", "model.safetensors",
                fetch_json=lambda _: release_metadata(draft=True),
            )
        duplicate = release_metadata()
        duplicate["assets"] = duplicate["assets"] * 2
        with self.assertRaisesRegex(GitHubReleaseAssetError, "exactly one"):
            discover_github_release_asset(
                "example/models", "model-v1", "model.safetensors",
                fetch_json=lambda _: duplicate,
            )

    def test_untrusted_asset_locator_is_rejected_before_resolution(self):
        bad = release_metadata()
        bad["assets"][0]["browser_download_url"] = "https://attacker.example/model.safetensors"
        with self.assertRaisesRegex(GitHubReleaseAssetError, "github.com"):
            discover_github_release_asset(
                "example/models", "model-v1", "model.safetensors",
                fetch_json=lambda _: bad,
            )

    def test_signed_query_locator_is_not_admitted_from_release_metadata(self):
        bad = release_metadata()
        bad["assets"][0]["browser_download_url"] += "?token=secret"
        with self.assertRaisesRegex(GitHubReleaseAssetError, "github.com"):
            discover_github_release_asset(
                "example/models", "model-v1", "model.safetensors",
                fetch_json=lambda _: bad,
            )

    def test_host_size_must_match_github_asset_metadata(self):
        resolution = SimpleNamespace(
            requested_locator="https://github.com/example/models/releases/download/model-v1/model.safetensors",
            final_locator="https://cdn.example/model.safetensors",
            final_url="https://cdn.example/model.safetensors",
            redirect_chain=[],
            status=200,
            content_length=4095,
            etag='"revision-1"',
        )
        with self.assertRaisesRegex(GitHubReleaseAssetError, "size differs"):
            compile_github_release_asset_to_gtn(
                "example/models", "model-v1", "model.safetensors", Path("model.gtn"),
                allowed_hosts={"github.com", "cdn.example"},
                resolve_url=lambda *_args, **_kwargs: resolution,
                source_factory=lambda *_args, **_kwargs: object(),
                fetch_json=lambda _: release_metadata(),
            )

    def test_release_asset_flows_through_host_resolution_into_gtn_compiler(self):
        resolution = SimpleNamespace(
            requested_locator="https://github.com/example/models/releases/download/model-v1/model.safetensors",
            final_locator="https://cdn.example/model.safetensors",
            final_url="https://cdn.example/model.safetensors",
            redirect_chain=[(302, "github.com", "cdn.example")],
            status=200,
            content_length=4096,
            etag='"revision-1"',
        )
        resolved = []
        sources = []

        def resolve(url, *, allowed_hosts):
            resolved.append((url, allowed_hosts))
            return resolution

        def source_factory(url, *, allowed_hosts):
            source = object()
            sources.append((url, allowed_hosts, source))
            return source

        with TemporaryDirectory() as temporary:
            receipt_path = Path(temporary) / "receipt.json"
            with patch(
                "vld_genomic_algebra.github_release.compile_remote_safetensors_to_gtn",
                return_value={"schema": "vld.genomic_algebra.remote_safetensors_receipt/1.0"},
            ) as compiler:
                receipt = compile_github_release_asset_to_gtn(
                    "example/models",
                    "model-v1",
                    "model.safetensors",
                    Path(temporary) / "model.gtn",
                    allowed_hosts={"github.com", "cdn.example"},
                    resolve_url=resolve,
                    source_factory=source_factory,
                    fetch_json=lambda _: release_metadata(),
                    scope="text",
                    selected_tensor_names=["language_model.proj.weight"],
                    receipt_path=receipt_path,
                )

            self.assertEqual(resolved[0][0], release_metadata()["assets"][0]["browser_download_url"])
            self.assertEqual(sources[0][0], "https://cdn.example/model.safetensors")
            self.assertIs(compiler.call_args.args[0], sources[0][2])
            self.assertEqual(compiler.call_args.kwargs["scope"], "text")
            self.assertEqual(
                compiler.call_args.kwargs["selected_tensor_names"],
                ["language_model.proj.weight"],
            )
            self.assertEqual(compiler.call_args.kwargs["source_resolution"], resolution)
            self.assertEqual(
                receipt["github_release_asset"]["declared_digest_status"],
                "not_verified_partial_ingestion",
            )
            stored = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["github_release_asset"]["asset_id"], 202)



    def test_release_model_manifest_uses_observed_strong_cdn_etag(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            safetensors = root / "source.safetensors"
            gtn = root / "model.gtn"
            create_experiment_a_safetensors_model(
                safetensors,
                vocab_size=128,
                d_model=32,
                ffn_dim=64,
                num_layers=1,
                embed_proj_dim=32,
            )
            compile_safetensors_to_gtn(safetensors, gtn, profile="hybrid_v1", scope="all")
            asset_url = (
                "https://github.com/Kier73/VLD-Genomic-Algebra/releases/"
                "download/test-tag/eg2_text_hybrid_v1.gtn"
            )
            manifest = build_release_model_manifest(
                gtn,
                asset_url=asset_url,
                asset_etag='"github-cdn-strong-etag"',
                asset_size=gtn.stat().st_size,
            )

            self.assertEqual(manifest["provenance"]["source_uri"], asset_url)
            self.assertEqual(manifest["artifact"]["revision_etag"], '"github-cdn-strong-etag"')
            self.assertEqual(manifest["artifact"]["revision_strength"], "strong")
            self.assertTrue(manifest["artifact"]["artifact_sha256"])
            self.assertEqual(
                manifest["provenance"]["manifest_sha256"],
                compute_manifest_sha256(manifest),
            )
            self.assertEqual(validate_model_manifest(manifest), manifest)

            with self.assertRaisesRegex(GitHubReleaseAssetError, "strong ETag"):
                build_release_model_manifest(
                    gtn,
                    asset_url=asset_url,
                    asset_etag='W/"weak"',
                    asset_size=gtn.stat().st_size,
                )

if __name__ == "__main__":
    unittest.main()


    def test_release_model_manifest_uses_observed_strong_cdn_etag(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            safetensors = root / "source.safetensors"
            gtn = root / "model.gtn"
            create_experiment_a_safetensors_model(
                safetensors,
                vocab_size=128,
                d_model=32,
                ffn_dim=64,
                num_layers=1,
                embed_proj_dim=32,
            )
            compile_safetensors_to_gtn(safetensors, gtn, profile="hybrid_v1", scope="all")
            asset_url = (
                "https://github.com/Kier73/VLD-Genomic-Algebra/releases/"
                "download/test-tag/eg2_text_hybrid_v1.gtn"
            )
            manifest = build_release_model_manifest(
                gtn,
                asset_url=asset_url,
                asset_etag='"github-cdn-strong-etag"',
                asset_size=gtn.stat().st_size,
            )

            assert manifest["provenance"]["source_uri"] == asset_url
            assert manifest["artifact"]["revision_etag"] == '"github-cdn-strong-etag"'
            assert manifest["artifact"]["revision_strength"] == "strong"
            assert manifest["artifact"]["artifact_sha256"]
            assert manifest["provenance"]["manifest_sha256"] == compute_manifest_sha256(manifest)
            assert validate_model_manifest(manifest) == manifest

            with self.assertRaisesRegex(GitHubReleaseAssetError, "strong ETag"):
                build_release_model_manifest(
                    gtn,
                    asset_url=asset_url,
                    asset_etag='W/"weak"',
                    asset_size=gtn.stat().st_size,
                )
