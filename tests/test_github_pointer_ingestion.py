from __future__ import annotations

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vld_genomic_algebra.github_pointer import (
    GitHubModelPointerError,
    compile_github_model_pointer_to_gtn,
    discover_github_model_pointer,
)

COMMIT = "a" * 40
HOST_REVISION = "b" * 40


def pointer_payload(**overrides):
    value = {
        "schema": "vld.github_model_pointer/1.0",
        "model": {
            "name": "Example language model",
            "format": "safetensors",
            "scope": "text",
            "selected_tensor_names": ["language_model.embed_tokens.weight"],
        },
        "source": {
            "provider": "huggingface",
            "url": f"https://huggingface.co/example/model/resolve/{HOST_REVISION}/model.safetensors",
            "revision": HOST_REVISION,
            "size": 4096,
        },
    }
    value.update(overrides)
    return value


def github_contents(pointer, *, sha="c" * 40):
    raw = json.dumps(pointer, sort_keys=True).encode("utf-8")
    return {
        "encoding": "base64",
        "content": base64.b64encode(raw).decode("ascii"),
        "sha": sha,
        "size": len(raw),
    }


class GitHubModelPointerTests(unittest.TestCase):
    def test_pointer_is_fetched_at_exact_commit_and_source_revision_is_preserved(self):
        calls = []

        def fetch(url):
            calls.append(url)
            return github_contents(pointer_payload())

        result = discover_github_model_pointer(
            "example/model-index", "models/model_source.json", COMMIT, fetch_file=fetch
        )
        self.assertEqual(
            calls,
            [
                f"https://api.github.com/repos/example/model-index/contents/"
                f"models/model_source.json?ref={COMMIT}"
            ],
        )
        self.assertEqual(result["commit_sha"], COMMIT)
        self.assertEqual(result["source"]["revision"], HOST_REVISION)
        self.assertEqual(result["model"]["selected_tensor_names"],
                         ["language_model.embed_tokens.weight"])

    def test_pointer_rejects_unpinned_commit_unsafe_url_and_untrusted_host(self):
        with self.assertRaisesRegex(GitHubModelPointerError, "full Git commit"):
            discover_github_model_pointer(
                "example/model-index", "model_source.json", "main",
                fetch_file=lambda _: github_contents(pointer_payload()),
            )
        bad = pointer_payload()
        bad["source"]["url"] = "https://attacker.example/model.safetensors"
        with self.assertRaisesRegex(GitHubModelPointerError, "revision must appear"):
            discover_github_model_pointer(
                "example/model-index", "model_source.json", COMMIT,
                fetch_file=lambda _: github_contents(bad),
            )

    def test_pointer_handoff_resolves_host_and_compiles_selected_tensor(self):
        resolution = SimpleNamespace(
            requested_locator=pointer_payload()["source"]["url"],
            final_locator="https://cdn.example/model.safetensors",
            final_url="https://cdn.example/model.safetensors",
            redirect_chain=[(302, "huggingface.co", "cdn.example")],
            status=200,
            content_length=4096,
            etag='"host-revision"',
        )
        seen = []
        source = object()

        def resolve(url, *, allowed_hosts):
            seen.append(("resolve", url, allowed_hosts))
            return resolution

        def source_factory(url, *, allowed_hosts):
            seen.append(("source", url, allowed_hosts))
            return source

        with TemporaryDirectory() as directory:
            receipt_path = Path(directory) / "model.receipt.json"
            with patch(
                "vld_genomic_algebra.github_pointer.compile_remote_safetensors_to_gtn",
                return_value={"schema": "vld.genomic_algebra.remote_safetensors_receipt/1.0"},
            ) as compiler:
                receipt = compile_github_model_pointer_to_gtn(
                    "example/model-index",
                    "models/model_source.json",
                    COMMIT,
                    Path(directory) / "model.gtn",
                    allowed_hosts={"huggingface.co", "cdn.example"},
                    resolve_url=resolve,
                    source_factory=source_factory,
                    fetch_file=lambda _: github_contents(pointer_payload()),
                    receipt_path=receipt_path,
                )
            self.assertEqual([x[0] for x in seen], ["resolve", "source"])
            self.assertEqual(seen[1][1], "https://cdn.example/model.safetensors")
            self.assertIs(compiler.call_args.args[0], source)
            self.assertEqual(compiler.call_args.kwargs["scope"], "text")
            self.assertEqual(
                compiler.call_args.kwargs["selected_tensor_names"],
                ["language_model.embed_tokens.weight"],
            )
            self.assertEqual(compiler.call_args.kwargs["source_resolution"], resolution)
            self.assertEqual(receipt["github_model_pointer"]["commit_sha"], COMMIT)
            self.assertEqual(receipt["github_model_pointer"]["resolved_url"],
                             "https://cdn.example/model.safetensors")
            stored = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["github_model_pointer"]["source"]["revision"], HOST_REVISION)

    def test_pointer_host_must_be_explicitly_allowlisted(self):
        with self.assertRaisesRegex(GitHubModelPointerError, "not in the explicit allowlist"):
            compile_github_model_pointer_to_gtn(
                "example/model-index", "model_source.json", COMMIT, Path("model.gtn"),
                allowed_hosts={"cdn.example"},
                resolve_url=lambda *_args, **_kwargs: None,
                source_factory=lambda *_args, **_kwargs: object(),
                fetch_file=lambda _: github_contents(pointer_payload()),
            )


if __name__ == "__main__":
    unittest.main()
