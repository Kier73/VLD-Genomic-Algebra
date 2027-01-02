import hashlib
import json
import os
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
for _cand in (
    Path(os.environ["FILEVISOR_SRC_DIR"]) if os.environ.get("FILEVISOR_SRC_DIR") else None,
    _WORKSPACE_ROOT / "FileVisor-main" / "src",
    _WORKSPACE_ROOT / "FileVisor" / "src",
):
    if _cand is not None and _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from filevisor.contracts import ResourceBudget, SourceChangedError
from filevisor.http_range import (
    HTTPResponse,
    RemoteHTTPSource,
    resolve_public_https_redirects,
)

from vld_genomic_algebra.compiler import compile_safetensors_to_gtn
from vld_genomic_algebra.remote_safetensors import (
    RemoteSafetensorsError,
    compile_remote_safetensors_to_gtn,
)


def make_safetensors():
    first = [((index % 11) - 5) / 8 for index in range(64)]
    second = [((index % 7) - 3) / 4 for index in range(64)]
    first_bytes = struct.pack("<64f", *first)
    second_bytes = struct.pack("<64f", *second)
    header = {
        "language_model.proj.weight": {
            "dtype": "F32", "shape": [2, 32], "data_offsets": [0, len(first_bytes)]
        },
        "vision.proj.weight": {
            "dtype": "F32", "shape": [2, 32],
            "data_offsets": [len(first_bytes), len(first_bytes) + len(second_bytes)]
        },
    }
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    prefix = struct.pack("<Q", len(header_bytes))
    return prefix + header_bytes + first_bytes + second_bytes, header_bytes, len(first_bytes)


class MemoryHTTPTransport:
    def __init__(self, payload, *, etag='"fixture-v1"', change_after_get=None):
        self.payload = payload
        self.etag = etag
        self.change_after_get = change_after_get
        self.get_count = 0
        self.ranges = []

    def request(self, method, url, headers, timeout, max_body_bytes):
        common = {
            "etag": self.etag or "",
            "content-type": "application/octet-stream",
            "accept-ranges": "bytes",
            "content-encoding": "identity",
        }
        if method == "HEAD":
            common["content-length"] = str(len(self.payload))
            return HTTPResponse(200, common, b"")
        if method != "GET":
            return HTTPResponse(405, common, b"")
        self.get_count += 1
        if self.change_after_get is not None and self.get_count > self.change_after_get:
            self.etag = '"fixture-v2"'
            common["etag"] = self.etag
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", headers.get("Range", ""))
        if not match:
            return HTTPResponse(400, common, b"")
        start, end = map(int, match.groups())
        if headers.get("If-Match") and headers["If-Match"] != self.etag:
            return HTTPResponse(412, common, b"")
        if start >= len(self.payload):
            return HTTPResponse(416, common, b"")
        end = min(end, len(self.payload) - 1)
        body = self.payload[start:end + 1]
        common["content-range"] = f"bytes {start}-{end}/{len(self.payload)}"
        common["content-length"] = str(len(body))
        self.ranges.append((start, end))
        return HTTPResponse(206, common, body)


def public_dns(host, port, type=None):
    import socket
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443))]


class MemoryRedirectTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, headers, timeout, max_body_bytes):
        self.calls.append((method, url))
        if not self.responses:
            raise AssertionError("Unexpected redirect-resolution request")
        return self.responses.pop(0)


def make_source(payload, *, url="https://models.example/model.safetensors",
                allowed_hosts=None, **transport_options):
    transport = MemoryHTTPTransport(payload, **transport_options)

    source = RemoteHTTPSource(
        url,
        allowed_hosts=allowed_hosts or {"models.example"},
        budget=ResourceBudget(
            max_bytes=64, max_total_bytes=4096, max_requests=100,
            max_memory_bytes=64, timeout_seconds=5,
        ),
        transport=transport,
        resolver=public_dns,
    )
    return source, transport


def read_gtn_arena(path):
    raw = Path(path).read_bytes()
    header_length = struct.unpack_from("<Q", raw, 8)[0]
    manifest = json.loads(raw[16:16 + header_length])
    arena_start = 16 + header_length
    arena_end = arena_start + manifest["arena_bytes"]
    return manifest, raw[arena_start:arena_end]


class RemoteSafetensorsCompilerTests(unittest.TestCase):
    def test_allowlisted_model_host_redirect_flows_into_gtn_translation(self):
        payload, header_bytes, text_tensor_bytes = make_safetensors()
        allowed_hosts = {"models.example", "cdn.models.example"}
        redirect_transport = MemoryRedirectTransport(
            HTTPResponse(302, {
                "location": "https://cdn.models.example/object/model.safetensors?token=secret",
            }, b""),
            HTTPResponse(200, {
                "content-length": str(len(payload)),
                "etag": '"fixture-v1"',
                "content-encoding": "identity",
            }, b""),
        )
        resolution = resolve_public_https_redirects(
            "https://models.example/org/model/resolve/abc/model.safetensors",
            allowed_hosts=allowed_hosts,
            transport=redirect_transport,
            resolver=public_dns,
        )
        source, _ = make_source(
            payload, url=resolution.final_url, allowed_hosts=allowed_hosts
        )
        with tempfile.TemporaryDirectory() as directory:
            receipt = compile_remote_safetensors_to_gtn(
                source,
                Path(directory) / "host-resolved.gtn",
                scope="text",
                selected_tensor_names=["language_model.proj.weight"],
                source_resolution=resolution,
                range_chunk_bytes=64,
            )
            self.assertEqual(receipt["source_resolution"]["requested_locator"],
                             "https://models.example/org/model/resolve/abc/model.safetensors")
            self.assertEqual(receipt["source_resolution"]["final_locator"],
                             "https://cdn.models.example/object/model.safetensors")
            self.assertEqual(len(receipt["source_resolution"]["redirect_chain"]), 1)
            self.assertEqual(receipt["selected_tensor_names"], ["language_model.proj.weight"])
            self.assertEqual(
                receipt["remote_payload_bytes"], 8 + len(header_bytes) + text_tensor_bytes
            )
            envelopes = receipt["information_envelopes"]
            self.assertEqual(len(envelopes), 1)
            envelope = envelopes[0]
            tensor_meta = json.loads(header_bytes)["language_model.proj.weight"]
            data_base = 8 + len(header_bytes)
            tensor_start, tensor_end = tensor_meta["data_offsets"]
            expected_tensor_digest = hashlib.sha256(
                payload[data_base + tensor_start:data_base + tensor_end]
            ).hexdigest()
            self.assertEqual(envelope["schema_version"], "gtn.model-information/1")
            self.assertEqual(envelope["artifact"]["kind"], "tensor_range")
            self.assertEqual(envelope["artifact"]["logical_name"], "language_model.proj.weight")
            self.assertEqual(envelope["scope"], "verified_range")
            self.assertEqual(envelope["content"]["byte_length"], tensor_end - tensor_start)
            self.assertEqual(envelope["content"]["sha256"], expected_tensor_digest)
            self.assertEqual(envelope["evidence"]["http_status"], 206)
            self.assertTrue(envelope["evidence"]["revision_verified"])
            self.assertEqual(envelope["source"]["uri"],
                             "https://cdn.models.example/object/model.safetensors")
            self.assertNotIn("token=secret", json.dumps(receipt))
            manifest, _ = read_gtn_arena(Path(directory) / "host-resolved.gtn")
            self.assertEqual(manifest["tensor_count"], 1)

    def test_remote_text_scope_compiles_only_selected_tensor_ranges(self):
        payload, header_bytes, text_tensor_bytes = make_safetensors()
        source, transport = make_source(payload)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            remote_output = root / "remote.gtn"
            receipt_path = root / "remote.receipt.json"
            receipt = compile_remote_safetensors_to_gtn(
                source, remote_output, scope="text", range_chunk_bytes=64,
                receipt_path=receipt_path,
            )

            local_source = root / "local.safetensors"
            local_source.write_bytes(payload)
            local_output = root / "local.gtn"
            compile_safetensors_to_gtn(local_source, local_output, scope="text")

            remote_manifest, remote_arena = read_gtn_arena(remote_output)
            local_manifest, local_arena = read_gtn_arena(local_output)
            self.assertEqual(remote_arena, local_arena)
            self.assertEqual(remote_manifest["chromosomes"], local_manifest["chromosomes"])
            self.assertEqual(remote_manifest["tensor_count"], 1)
            self.assertEqual(receipt["selected_tensor_names"], ["language_model.proj.weight"])
            self.assertEqual(receipt["remote_payload_bytes"], 8 + len(header_bytes) + text_tensor_bytes)
            self.assertLess(receipt["remote_payload_bytes"], len(payload))
            self.assertEqual(receipt["source_bytes_transferred"], receipt["remote_payload_bytes"])
            self.assertTrue(all(item["response_status"] == 206 for item in receipt["ranges"]))
            self.assertTrue(all(item["sha256"] for item in receipt["ranges"]))
            self.assertEqual(json.loads(receipt_path.read_text()), receipt)

            vision_start = 8 + len(header_bytes) + text_tensor_bytes
            vision_end = len(payload) - 1
            self.assertFalse(any(
                not (end < vision_start or start > vision_end)
                for start, end in transport.ranges
            ))

    def test_all_scope_fetches_both_modalities_and_preserves_tensor_arena(self):
        payload, _, _ = make_safetensors()
        source, _ = make_source(payload)
        with tempfile.TemporaryDirectory() as directory:
            receipt = compile_remote_safetensors_to_gtn(
                source, Path(directory) / "all.gtn", scope="all",
                range_chunk_bytes=64,
            )
            self.assertEqual(receipt["selected_tensor_count"], 2)
            self.assertEqual(
                set(receipt["selected_tensor_names"]),
                {"language_model.proj.weight", "vision.proj.weight"},
            )
            self.assertEqual(receipt["remote_payload_bytes"], len(payload))

    def test_tensor_allowlist_fetches_only_the_requested_tensor(self):
        payload, header_bytes, text_tensor_bytes = make_safetensors()
        source, transport = make_source(payload)
        with tempfile.TemporaryDirectory() as directory:
            receipt = compile_remote_safetensors_to_gtn(
                source, Path(directory) / "vision-only.gtn", scope="all",
                selected_tensor_names=["vision.proj.weight"], range_chunk_bytes=64,
            )
            self.assertEqual(receipt["selected_tensor_names"], ["vision.proj.weight"])
            self.assertEqual(receipt["selected_tensor_count"], 1)
            self.assertEqual(
                receipt["remote_payload_bytes"],
                8 + len(header_bytes) + text_tensor_bytes,
            )
            manifest, _ = read_gtn_arena(Path(directory) / "vision-only.gtn")
            self.assertEqual(
                [item["name"] for item in manifest["chromosomes"]],
                ["vision.proj.weight"],
            )
            text_end = 8 + len(header_bytes) + text_tensor_bytes - 1
            self.assertFalse(any(start <= text_end and end >= 8 + len(header_bytes)
                                 for start, end in transport.ranges))

    def test_unknown_tensor_allowlist_is_refused_before_weight_reads(self):
        payload, header_bytes, _ = make_safetensors()
        source, transport = make_source(payload)
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(RemoteSafetensorsError):
            compile_remote_safetensors_to_gtn(
                source, Path(directory) / "unknown.gtn", scope="all",
                selected_tensor_names=["missing.weight"], range_chunk_bytes=64,
            )
        data_start = 8 + len(header_bytes)
        self.assertFalse(any(end >= data_start for _, end in transport.ranges))

    def test_unknown_revision_validator_is_refused_before_payload_reads(self):
        payload, _, _ = make_safetensors()
        source, transport = make_source(payload, etag=None)
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(RemoteSafetensorsError):
            compile_remote_safetensors_to_gtn(
                source, Path(directory) / "refused.gtn", range_chunk_bytes=64
            )
        self.assertEqual(transport.get_count, 0)

    def test_source_revision_drift_aborts_translation(self):
        payload, _, _ = make_safetensors()
        source, transport = make_source(payload, change_after_get=1)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SourceChangedError):
                compile_remote_safetensors_to_gtn(
                    source, Path(directory) / "drift.gtn", range_chunk_bytes=64
                )
            self.assertFalse((Path(directory) / "drift.gtn").exists())
        self.assertGreaterEqual(transport.get_count, 2)


if __name__ == "__main__":
    unittest.main()
