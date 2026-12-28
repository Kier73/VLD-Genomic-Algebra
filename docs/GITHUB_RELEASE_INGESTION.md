# GitHub release to GenomicTensor ingestion

VLD can use GitHub as the model-artifact metadata plane while reading model bytes from the release asset host.

The ingestion path is deliberately split:

1. `discover_github_release_asset` fetches GitHub's release-by-tag API and admits exactly one uploaded asset with the requested name.
2. FileVisor's `resolve_public_https_redirects` resolves the release URL under an explicit HTTPS host allowlist.
3. FileVisor's `RemoteHTTPSource` pins the resolved object's revision and serves bounded byte ranges.
4. `compile_remote_safetensors_to_gtn` reads the Safetensors header, fetches only selected tensor ranges, and delegates encoding to the existing GTN compiler.
5. The receipt binds the GitHub release and asset IDs, resolved host locator, source revision, range digests, model-information envelopes, and output GTN digest.

## Example

The caller must choose the hosts that are acceptable for the release redirect chain. For GitHub-hosted release assets this commonly includes `github.com` and the exact asset CDN hostnames observed in the redirect chain. Do not use a wildcard or automatically trust a hostname merely because it appears in release metadata.

```python
from pathlib import Path

from filevisor.contracts import ResourceBudget
from filevisor.http_range import RemoteHTTPSource, resolve_public_https_redirects
from vld_genomic_algebra.github_release import compile_github_release_asset_to_gtn

allowed_hosts = {
    "github.com",
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
}

def source_factory(final_url, *, allowed_hosts):
    return RemoteHTTPSource(
        final_url,
        allowed_hosts=allowed_hosts,
        budget=ResourceBudget(
            max_bytes=1 << 20,
            max_total_bytes=2 << 30,
            max_requests=10000,
            max_memory_bytes=1 << 20,
            timeout_seconds=20,
        ),
    )

receipt = compile_github_release_asset_to_gtn(
    "owner/model-releases",
    "model-v1",
    "model.safetensors",
    Path("model.gtn"),
    allowed_hosts=allowed_hosts,
    resolve_url=resolve_public_https_redirects,
    source_factory=source_factory,
    scope="text",
    selected_tensor_names=["language_model.embed_tokens.weight"],
    receipt_path=Path("model.gtn.receipt.json"),
)
print(receipt["output_gtn_sha256"])
```

## Integrity and scope

- The GitHub API response is bounded and the requested repository, release tag, and exact asset name are checked.
- Draft releases, duplicate matching assets, non-HTTPS locators, credential-bearing locators, and non-GitHub initial download URLs are rejected.
- The resolved host object's reported size must match GitHub's asset size.
- FileVisor must provide a revision-pinned range source. Every returned payload range must have exact coordinates, HTTP 206 status, and a matching SHA-256 digest.
- Only selected tensors are read; unselected payload regions remain remote.
- The GitHub release asset's optional whole-file digest is retained as a declared value, but is explicitly marked unverified during partial ingestion. It must not be confused with the verified digests of selected tensor ranges.
- Model code, pickle payloads, and build scripts are not executed.

See `schemas/github_release_gtn_ingestion.v1.json` for the machine-readable capability contract.
