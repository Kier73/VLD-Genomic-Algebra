from __future__ import annotations

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vld_genomic_algebra.integrity import verify_compiled_gtn_container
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
        self.assertEqual(result["source"]["sha256"], None)
        self.assertEqual(result["model"]["selected_tensor_names"],
                         ["language_model.embed_tokens.weight"])

    def test_declared_model_sha256_is_preserved_as_unverified_claim(self):
        pointer = pointer_payload()
        pointer["source"]["sha256"] = "d" * 64
        result = discover_github_model_pointer(
            "example/model-index", "model_source.json", COMMIT,
            fetch_file=lambda _: github_contents(pointer),
        )
        self.assertEqual(result["source"]["sha256"], "d" * 64)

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
            output_path = Path(directory) / "model.gtn"
            output_path.write_bytes(b"fixture-gtn")
            import hashlib
            output_digest = hashlib.sha256(b"fixture-gtn").hexdigest()
            master_istar8 = [1, 2, 3, 4, 5, 6, 7, 8]
            master_val5 = {"sum_mod_5_12": 123, "v5_guard": 2}
            verification = {
                "ok": True,
                "status": "MASTER_SEAL_VERIFIED",
                "total_bytes": len(b"fixture-gtn"),
                "aligned_64b": True,
                "locus_count": 1,
                "val5_guard": 2,
                "container_sha256": output_digest,
                "pre_seal_sha256": "ab" * 32,
                "master_istar8_verified": True,
                "master_val5_verified": True,
                "locus_seals_verified": True,
                "master_istar8_u32": master_istar8,
                "master_val5": master_val5,
            }
            with patch(
                "vld_genomic_algebra.github_pointer.compile_remote_safetensors_to_gtn",
                return_value={
                    "schema": "vld.genomic_algebra.remote_safetensors_receipt/1.0",
                    "selected_tensor_count": 1,
                    "output_gtn_sha256": output_digest,
                    "compiler_receipt": {
                        "master_istar8_u32": master_istar8,
                        "master_val5": master_val5,
                    },
                },
            ) as compiler, patch(
                "vld_genomic_algebra.github_pointer.verify_compiled_gtn_container",
                return_value=verification,
            ):
                receipt = compile_github_model_pointer_to_gtn(
                    "example/model-index",
                    "models/model_source.json",
                    COMMIT,
                    output_path,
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
            self.assertEqual(receipt["github_model_pointer"]["resolved_locator"],
                             "https://cdn.example/model.safetensors")
            self.assertNotIn("?", receipt["github_model_pointer"]["resolved_locator"])
            self.assertTrue(receipt["container_verification"]["verified"])
            self.assertEqual(receipt["container_verification"]["status"], "MASTER_SEAL_VERIFIED")
            self.assertEqual(receipt["container_verification"]["locus_count"], 1)
            stored = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["github_model_pointer"]["source"]["revision"], HOST_REVISION)

    def test_full_mocked_github_pointer_host_fetch_compiles_a_real_gtn(self):
        import hashlib
        import struct

        values = [((index % 13) - 6) / 16 for index in range(64)]
        tensor = struct.pack("<64f", *values)
        tensor_name = "language_model.embed_tokens.weight"
        header = {
            tensor_name: {
                "dtype": "F32",
                "shape": [2, 32],
                "data_offsets": [0, len(tensor)],
            }
        }
        header_raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
        payload = struct.pack("<Q", len(header_raw)) + header_raw + tensor
        total = len(payload)
        final_url = "https://cdn.example/model.safetensors"
        requested_url = pointer_payload()["source"]["url"]

        class Descriptor:
            source_id = "github-pointer-fixture"
            locator = final_url
            size = total
            revision_id = HOST_REVISION
            revision_strength = "strong"
            etag = '"fixture-v1"'

            def to_dict(self):
                return {
                    "source_id": self.source_id,
                    "locator": self.locator,
                    "size": self.size,
                    "revision_id": self.revision_id,
                    "revision_strength": self.revision_strength,
                    "etag": self.etag,
                }

        class Source:
            def __init__(self):
                self.descriptor = Descriptor()
                self.request_count = 0
                self.range_read_count = 0
                self.bytes_transferred = 0

            def describe(self):
                return self.descriptor

            def read_range(self, start, length):
                self.request_count += 1
                self.range_read_count += 1
                data = payload[start:start + length]
                self.bytes_transferred += len(data)
                return SimpleNamespace(
                    data=data,
                    response_status=206,
                    source_id=self.descriptor.source_id,
                    revision_id=self.descriptor.revision_id,
                    start=start,
                    end=start + len(data) - 1,
                    total_length=total,
                    content_digest=hashlib.sha256(data).hexdigest(),
                )

        source = Source()
        resolution = SimpleNamespace(
            requested_locator=requested_url,
            final_locator=final_url,
            final_url=final_url,
            redirect_chain=[(302, "huggingface.co", "cdn.example")],
            status=200,
            content_length=total,
            etag='"fixture-v1"',
        )

        with TemporaryDirectory() as directory:
            output = Path(directory) / "from-github-pointer.gtn"
            receipt = compile_github_model_pointer_to_gtn(
                "example/model-index",
                "models/model_source.json",
                COMMIT,
                output,
                allowed_hosts={"huggingface.co", "cdn.example"},
                resolve_url=lambda url, **_: resolution,
                source_factory=lambda *_args, **_kwargs: source,
                fetch_file=lambda _: github_contents(
                    pointer_payload(source={
                        "provider": "huggingface",
                        "url": requested_url,
                        "revision": HOST_REVISION,
                        "size": total,
                    })
                ),
                range_chunk_bytes=64,
            )
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)
            self.assertEqual(receipt["github_model_pointer"]["commit_sha"], COMMIT)
            self.assertEqual(receipt["source"]["revision_id"], HOST_REVISION)
            self.assertEqual(receipt["selected_tensor_names"], [tensor_name])
            self.assertEqual(receipt["information_envelopes"][0]["scope"], "verified_range")
            self.assertEqual(receipt["information_envelopes"][0]["content"]["sha256"],
                             hashlib.sha256(tensor).hexdigest())
            self.assertEqual(receipt["remote_payload_bytes"], 8 + len(header_raw) + len(tensor))
            self.assertEqual(receipt["output_gtn_sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
            self.assertTrue(receipt["container_verification"]["verified"])
            self.assertEqual(receipt["container_verification"]["status"], "MASTER_SEAL_VERIFIED")
            self.assertEqual(
                receipt["container_verification"]["locus_count"],
                receipt["selected_tensor_count"],
            )
            self.assertEqual(
                receipt["container_verification"]["container_sha256"],
                receipt["output_gtn_sha256"],
            )
            self.assertTrue(receipt["container_verification"]["master_istar8_verified"])
            self.assertTrue(receipt["container_verification"]["master_val5_verified"])
            self.assertTrue(receipt["container_verification"]["locus_seals_verified"])
            self.assertEqual(
                receipt["container_verification"]["master_istar8_u32"],
                receipt["compiler_receipt"]["master_istar8_u32"],
            )
            self.assertEqual(
                receipt["container_verification"]["master_val5"],
                receipt["compiler_receipt"]["master_val5"],
            )

            tampered = bytearray(output.read_bytes())
            tampered[20] ^= 0x01
            rejected = verify_compiled_gtn_container(tampered)
            self.assertFalse(rejected["ok"])
            self.assertEqual(rejected["reason"], "sha256_mismatch")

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
