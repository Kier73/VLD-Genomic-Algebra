# GitHub model pointer to external-host GTN ingestion

Use this path when a GitHub repository describes a model whose large tensor payload is hosted elsewhere (for example, on a model-hosting service).

The GitHub repository contains a small `model_source.json` pointer. The caller supplies the full Git commit SHA that pins that pointer. The pointer identifies:
- the model name and Safetensors format;
- the external HTTPS model URL;
- the immutable model-host revision embedded in that URL;
- an optional expected object size;
- the tensor scope and optional exact tensor allowlist.

The adapter fetches the pointer through GitHub's Contents API at the requested commit, validates the pointer, and passes the external URL through FileVisor's allowlisted redirect resolver. FileVisor then serves revision-pinned ranges to the remote GTN compiler.

## Pointer example

```json
{
  "schema": "vld.github_model_pointer/1.0",
  "model": {
    "name": "Example language model",
    "format": "safetensors",
    "scope": "text",
    "selected_tensor_names": ["language_model.embed_tokens.weight"]
  },
  "source": {
    "provider": "huggingface",
    "url": "https://huggingface.co/example/model/resolve/0123456789abcdef0123456789abcdef01234567/model.safetensors",
    "revision": "0123456789abcdef0123456789abcdef01234567",
    "size": 4096,
    "sha256": "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"
  }
}
```

## Python composition

```python
from pathlib import Path

from filevisor.contracts import ResourceBudget
from filevisor.http_range import RemoteHTTPSource, resolve_public_https_redirects
from vld_genomic_algebra.github_pointer import compile_github_model_pointer_to_gtn

allowed_hosts = {"huggingface.co", "cdn.example"}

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

receipt = compile_github_model_pointer_to_gtn(
    "owner/model-index",
    "models/model_source.json",
    "0123456789abcdef0123456789abcdef01234567",  # full Git commit
    Path("model.gtn"),
    allowed_hosts=allowed_hosts,
    resolve_url=resolve_public_https_redirects,
    source_factory=source_factory,
    receipt_path=Path("model.gtn.receipt.json"),
)
```

The GitHub pointer commit and blob identity are recorded separately from the model-host revision. The receipt therefore distinguishes the provenance of the pointer from the provenance of the model bytes.
