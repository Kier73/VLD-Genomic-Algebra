# VLD Genomic-Algebra

**Zero-Float Functorial Translation of `google/embeddinggemma-2` (744M Tri-Modal) into GenomicTensor v1.0 (`.gtn`) & Bit-Exact Integer Ribosomes under Virtual Layer Dynamics (VLD).**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero-Float Certified](https://img.shields.io/badge/SAVCE-contains__float%3Dfalse-brightgreen.svg)](verifiers/audit_receipts.py)

Part of the **Virtual Layer Ecosystem**:
[The-Virtual-Layer](https://github.com/Kier73/The-Virtual-Layer) ·
[S.A.V.C.E](https://github.com/Kier73/S.A.V.C.E) ·
[vDNA-Lang](https://github.com/Kier73/vDNA-Lang) ·
[I_Star](https://github.com/Kier73/I_Star) ·
**VLD-Genomic-Algebra**

---

## 1. Governing Equations

### 1.1 Lax Interval-Enriched Functorial Translation

VLD Genomic-Algebra formalizes a zero-float translation functor from a BF16 Transformer encoder into 64-byte aligned, algebraically sealed GenomicTensor v1.0 (`.gtn`) containers:

$$T : \mathsf{Transf}_{\mathrm{BF16}} \longrightarrow \mathsf{Zono}_{\mathrm{Q16}}(\mathsf{VLD\_Genomic})$$

Every certified runtime state, execution receipt, and inference kernel enforces the three Day-0 Universal SAVCE Laws:
1. **Zero-Float Purity (`contains_float == False`)**: strict signed integer arithmetic (`Q16.16` / `Q8.24`), `*_ppm` / `*_milli` receipts, zero IEEE 754 floating-point instructions in native hot kernels (`FP_COMPUTE_COUNT = 0`).
2. **Algebraic Sealing**: every 64-byte aligned locus carries an 8-lane non-Abelian $(I^*)^8 \subset SL_2(\mathbb{Z}/2^{32}\mathbb{Z})$ holonomy seal ($\det M_k \equiv 1 \pmod{2^{32}}$), a 5-adic polynomial valuation guard $\bmod\, 5^{12}$, a Q16.16 zonotope radius $\rho_l = \lceil \varepsilon_{\max} \cdot 2^{16} \rceil$, and a trailing 64-byte Master Seal (`16 B` folded $(I^*)^8$ + `16 B` 5-adic + `32 B` SHA-256).
3. **Fail-Closed Refusal**: any single-bit tamper or out-of-envelope violation triggers explicit refusal rather than silent drift.

### 1.2 Orthogonal Sylvester FWHT-256 & Algebraic Codecs

For linear maps $W \in \mathbb{R}^{m \times n}$ ($256 \mid n$), Rademacher-signed Sylvester FWHT-256 ($H_{256}^2 = 256 I_{256}$, $2{,}048$ add/sub butterflies, $0$ multipliers) collapses heavy-tailed channel outliers into an isotropic Gaussian distribution:

$$\widetilde{W} = \frac{1}{\sqrt{256}} H_{256} \operatorname{diag}(s)\, W^\top, \qquad \widetilde{x} = \frac{1}{\sqrt{256}} H_{256} \operatorname{diag}(s)\, x \implies \langle \widetilde{W}, \widetilde{x} \rangle = \langle W, x \rangle$$

| `codec_id` | Codec | Wire Footprint | Role in `embeddinggemma-2` |
|---:|---|---|---|
| `1` | `ABSORBED_DPLUS` | `0.0 bpp` | Final `language_model.norm.weight` folded into `embedding_projection.weight` |
| `2` | `FWHT_Q4G32` | `5.0 bpp` (`20 B / 32`) | Sliding GQA attention, `embed_tokens`, vision/audio attention, projections |
| `3` | `FWHT_TERNARY5` | `2.75 bpp` (`11 B / 32`, `1.6 bpp` trits) | GeGLU FFN (`gate/up/down_proj`, `ffw_layer_{1,2}`) & PLE (`3^5 = 243 \le 256`) |
| `4` | `DUAL_CONSENSUS_Q4` | `10.0 bpp` (`40 B / 32`) | Dual-seed orthogonal consensus on full-attention layers $\{5, 11, 17, 23\}$ (`n_kv = 1`) |
| `5` | `EXACT_Q16` | `32.0 bpp` (`4 B / elem`) | Exact Q16.16 for all 0-D audio clip scalars, 1-D norms, `layer_scalar`, & small convs |
| `6` | `FWHT_Q8G32` | `9.0 bpp` (`36 B / 32`) | Signed 8-bit FWHT + Q8.24 per-group scale for near-lossless (`>0.999` cos) inference |

### 1.3 Exact `google/embeddinggemma-2` Ground-Truth Forward Pass (Zero-Float Q16.16)

Anchored directly to the real 1,488,915,288-byte (`1,376` BF16 tensors, `744,371,992` params) `google/embeddinggemma-2` checkpoint and `transformers 5.22.1` (`EmbeddingGemma2Model`):

1. **Scaled Embeddings & Per-Layer Embeddings (PLE):**
   $$h^{(0)}_t = \sqrt{512} \cdot E[\text{id}_t] \;\; (\text{Q16 } 1482752), \qquad P_t = \operatorname{RMSNorm}_{w_{\text{ple}}}\!\left(\operatorname{reshape}_{[24,512]}\!\left(\tfrac{1}{\sqrt{512}} W_{\text{ple}} h^{(0)}_t\right)\right)$$
2. **Direct-Scale RMSNorm** (note: EmbeddingGemma-2 scales directly by $w$, not $1+w$; $V$-norm uses $w \equiv 1$):
   $$\operatorname{RMSNorm}_w(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + 10^{-6}}} \odot w$$
3. **24 Bidirectional Encoder Layers ($l \in \{0..23\}$, 5:1 sliding/full GQA, `scaling = 1.0`):**
   - Sliding layers ($l \notin \{5,11,17,23\}$): $n_q=4, n_{kv}=2, d_{\text{head}}=256, \text{window}=512, \theta_{\text{RoPE}}=10^4$.
   - Full layers ($l \in \{5,11,17,23\}$): $n_q=4, n_{kv}=1, d_{\text{head}}=512, \theta_{\text{RoPE}}=10^6$.
   - Each layer applies attention + GeGLU MLP + gated PLE residual block, scaled by `layer_scalar` $\alpha_l$:
     $$h^{(l+1)} = \alpha_l \cdot \Big(h'' + \operatorname{RMSNorm}_{w_{\text{pple}}}\!\big(W_{\text{ple,proj}}(\operatorname{GELU}_{\tanh}(W_{\text{ple,gate}} h'') \odot P_{:,l,:})\big)\Big)$$
4. **Multi-Token Theorem D+ Output Projection, Mean Pooling & MRL Normalization:**
   $$z_t = \frac{1}{s(h_t^{(24)})}\,\widetilde{W}_{\text{proj}}\,h_t^{(24)}, \quad \widetilde{W}_{\text{proj}} = W_{\text{proj}}\operatorname{diag}(w_{\text{norm}}), \quad \hat{e}_m = \frac{\left[\frac{1}{S}\sum_{t=1}^S z_t\right]_{:m}}{\left\|\left[\frac{1}{S}\sum_{t=1}^S z_t\right]_{:m}\right\|_2}, \quad m \in \{128, 256, 512, 768\}$$

---

## 2. Measured Scorecard (Real 1.49 GB `google/embeddinggemma-2`)

### 2.1 Real Checkpoint Compilation (`model.safetensors` → `.gtn` v1.0)

| Compiled Artifact (Drive-Hosted) | Scope | Tensors | Params | Source BF16 | Compiled `.gtn` | Ratio | Effective bpp | Master SHA-256 (prefix) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `eg2_full_hybrid_v1.gtn` | **Full Tri-Modal** | **1,376** | **744,371,992** | `1,488.74 MB` | **`358.25 MB`** | **`4.156×`** | **`3.850 bpp`** | `fd4955847964084c` |
| `eg2_text_hybrid_v1.gtn` | Text 24L | 413 | 271,002,648 | `542.01 MB` | **`149.83 MB`** | **`3.618×`** | **`4.423 bpp`** | `d69c61f522f70ac3` |
| `eg2_text_q4_all.gtn` | Text 24L | 413 | 271,002,648 | `542.01 MB` | **`176.62 MB`** | **`3.069×`** | **`5.214 bpp`** | `c6853854ba23963d` |
| `eg2_text_q8_high.gtn` | Text 24L | 413 | 271,002,648 | `542.01 MB` | **`305.28 MB`** | **`1.775×`** | **`9.012 bpp`** | `b34ce81b3dc0b0b9` |

*Conversion receipts:* [eg2_full_hybrid_v1](receipts/eg2_full_hybrid_v1_conversion_receipt.json), [eg2_text_hybrid_v1](receipts/eg2_text_hybrid_v1_conversion_receipt.json), [eg2_text_q4_all](receipts/eg2_text_q4_all_conversion_receipt.json), [eg2_text_q8_high](receipts/eg2_text_q8_high_conversion_receipt.json). All 4 containers auto-flagged 4 collinear `CONTRAVARIANT_REF` tokens (`token_id` 3, 258880 `<image>`, 258881 `<audio>`, 258884 `<video>`, $\cos \ge 0.999999$ to `<pad>`).

### 2.2 End-to-End Zero-Float Fidelity vs. Live PyTorch FP32 Oracle (`transformers 5.22.1`)

Evaluated on 24 real tokenized texts (12 diverse domain query–document retrieval pairs) across all 4 Matryoshka prefixes (`receipts/eg2_real_oracle_fidelity_receipt.json`):

| Profile | Size | Mean Cos @768 | Min Cos @768 | Pearson @768 | Spearman @768 | Recall@1 `{128 / 256 / 512 / 768}` | MRR @768 | Python == Native AVX2 == Scalar SHA-256 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **PyTorch FP32 Oracle** | `1,488.9 MB` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `12/12` across all 4 dims | `1.0000` | reference |
| **`eg2_text_q8_high.gtn`** | `305.28 MB` | **`0.999455`** | **`0.998941`** | **`0.999962`** | **`0.999767`** | **`12/12 · 12/12 · 12/12 · 12/12`** | **`1.0000`** | `9ca7bfb1c0254fab` (bit-exact) |
| **`eg2_text_q4_all.gtn`** | `176.62 MB` | **`0.912866`** | `0.859753` | **`0.986966`** | **`0.952938`** | **`12/12 · 12/12 · 12/12 · 12/12`** | **`1.0000`** | `5117d76c2e9bdc7f` (bit-exact) |
| **`eg2_text_hybrid_v1.gtn`** | `149.83 MB` | `0.539555` | `0.436798` | `0.737241` | `0.556949` | `10/12 · 12/12 · 12/12 · 12/12` | **`1.0000`** | `bc6be5686e9bbb77` (bit-exact) |

### 2.3 Honest Epistemic Boundaries (PROVED vs. EMPIRICAL vs. NEGATIVE CERTIFICATES)

- **PROVED & VERIFIED:**
  - Zero-float AST purity of `src/vld_genomic_algebra/ribosome.py` & `integrity.py` (`0` float literals, `0` float divisions, `0` FP types).
  - Dual-substrate zero-float receipt verification (`verifiers/audit_receipts.py` + `verifiers/audit_receipts.mjs` raw-regex lexer).
  - Native C11 AVX2 & Scalar binaries (`native/gtn_runtime.exe`, `FP_COMPUTE_COUNT = 0`, `963` AVX2 integer SIMD instructions) match Python Q16.16 24-layer inference bit-for-bit across all 4 real `.gtn` models.
  - 100% 1-bit stealth tamper refusal across header, manifest, $(I^*)^8$ / 5-adic / SHA-256 Master Seals, and payload loci.
  - Machine-checked Lean 4 specification (`lean4/VLDGenomicAlgebra.lean`) and exhaustive SymPy/Python law verifier (`14,400` $2I$ closure pairs, `1,728,000` associativity triples, `43,200` Profile-B 2I-Feistel inversions).
- **EMPIRICAL & BOUNDARY DISCOVERIES:**
  - Zero-shot post-training `FWHT_TERNARY5` (`hybrid_v1`) on real 24-layer GeGLU + PLE weights compresses 744M params by `4.156×` (`358.25 MB`) and retains `12/12` Retrieval Recall@1 at dims `{256, 512, 768}`, **but** exhibits an honest direct-cosine drop (`0.5396` @768, `10/12` Recall@1 @128) without quantization-aware training (QAT). For production numerical parity (`>0.999` cosine), use `q8_high`; for `3×` balanced compression with `>0.91` cosine and `100%` MRL Recall@1 across all 4 scales, use `q4_all`.
  - Multi-token Theorem D+: absorbing $\operatorname{diag}(w_{\text{norm}})$ into $\widetilde{W}_{\text{proj}}$ is algebraically exact for all $S \ge 1$, while per-token scalar $1/s(h_t)$ cancels identically only for $S = 1$ and must be applied per token before mean pooling for $S > 1$.
  - Vision (`gemma4_vision`) and Audio (`gemma4_audio`) towers are compiled with lossless `EXACT_Q16` scalars/norms/convs into `eg2_full_hybrid_v1.gtn`; end-to-end zero-float execution currently covers the full 24-layer text encoder (vision/audio tower execution kernels are scoped in `archives/vld_multimodal_genomic_suite.zip`).

---

## 3. Quickstart

### Install & Run Tests
```bash
pip install -e ".[dev]"
pytest -v
python verifiers/audit_receipts.py receipts
node verifiers/audit_receipts.mjs receipts
```

### Compile Local `embeddinggemma-2/model.safetensors` → `.gtn`
```bash
# Full 744M tri-modal container (all 1,376 tensors -> 358.25 MB)
vld-ga compile /path/to/embeddinggemma-2/model.safetensors artifacts/eg2_full_hybrid_v1.gtn \
  --scope all --profile hybrid_v1 --receipt receipts/eg2_full_hybrid_v1_conversion_receipt.json

# High-fidelity text container (>0.9994 cosine vs PyTorch FP32 oracle)
vld-ga compile /path/to/embeddinggemma-2/model.safetensors artifacts/eg2_text_q8_high.gtn \
  --scope text --profile q8_high --receipt receipts/eg2_text_q8_high_conversion_receipt.json
```



### Compile from a revision-pinned remote Safetensors source

The Python API can use a FileVisor-compatible range source to compile only the
selected tensor scope. It reads the Safetensors header first, then fetches the
selected tensor byte intervals in bounded chunks. Unselected tensor payloads
are neither fetched nor staged. The local compiler remains the single source
of truth for codec selection, numerical conversion, and GenomicTensor sealing.

```python
from pathlib import Path

from filevisor.contracts import ResourceBudget
from filevisor.http_range import RemoteHTTPSource
from vld_genomic_algebra import compile_remote_safetensors_to_gtn

source = RemoteHTTPSource(
    DIRECT_IMMUTABLE_OBJECT_URL,
    allowed_hosts={"approved-model-object-host.example"},
    budget=ResourceBudget(
        max_bytes=1 << 20,
        max_total_bytes=2 << 30,
        max_requests=10000,
        max_memory_bytes=1 << 20,
        timeout_seconds=30,
    ),
)
receipt = compile_remote_safetensors_to_gtn(
    source,
    Path("artifacts/remote_text.gtn"),
    scope="text",
    selected_tensor_names=["language_model.layers.0.self_attn.q_proj.weight"],
    profile="q8_high",
    range_chunk_bytes=1 << 20,
    receipt_path=Path("receipts/remote_text.receipt.json"),
)
```

The optional selected_tensor_names allowlist narrows acquisition further than the text/all scope; only named tensors are fetched and encoded. The source must be an explicitly admitted HTTPS object URL with a strong or
weak revision validator. FileVisor refuses implicit redirects; resolve and
admit the final object host explicitly before constructing the source. The
current adapter handles one Safetensors shard per invocation. A Hugging Face
repository index resolver and multi-shard orchestration remain follow-on work.
The sparse staging file has the logical size of the source object, but only the
header and selected tensor ranges are written. The receipt records each 206
range, source revision, byte count, digest, compiler result, and output digest.

### Verify, Tamper-Test & Run Zero-Float 24L Inference
```bash
vld-ga verify artifacts/eg2_text_q8_high.gtn
vld-ga tamper-test artifacts/eg2_text_q8_high.gtn
vld-ga infer artifacts/eg2_text_q8_high.gtn "[2, 8071, 236787, 3927, 1354, 1]"
```

### Native C11 AVX2 Zero-Float Runtime (`native/`)
```powershell
# Windows (MSVC cl.exe /O2 /arch:AVX2)
.\native\build.ps1
.\native\gtn_runtime.exe verify artifacts\eg2_text_q8_high.gtn
.\native\gtn_runtime.exe infer artifacts\eg2_text_q8_high.gtn "[2, 8071, 236787, 3927, 1354, 1]"
```
```bash
# Linux / macOS (GCC / Clang)
make -C native audit
./native/gtn_runtime_avx2 verify artifacts/eg2_text_q8_high.gtn
```

---

## 4. Repository Layout

```text
VLD-Genomic-Algebra/
├── src/vld_genomic_algebra/     # Zero-dep Python core: compiler, integrity, luts, zero-float ribosome, CLI
├── native/                      # Zero-float C11 AVX2 & scalar runtime (Windows MSVC + POSIX) + disasm auditor
├── verifiers/                   # Standalone zero-import Python + Node.js raw-regex zero-float receipt auditors
├── benchmarks/                  # Live PyTorch EmbeddingGemma2Model oracle fidelity benchmark
├── tests/                       # Pytest unit, AST zero-float purity, codec, tamper, and auditor tests
├── receipts/                    # Canonical zero-float receipts (real EG2 conversion, fidelity, integrity, LUTs)
│   └── legacy/                  # Preserved Wave 1–3 R&D verification receipts (12 files)
├── docs/reports/                # Master R&D Report, Mathematical Foundations, GTN v1.0 Format Spec (.docx)
├── lean4/                       # Formal Lean 4 spec (VLDGenomicAlgebra.lean) + exhaustive law verifier
├── kernels/                     # Wave-2 C11 SIMD/branchless kernels & 520 B zero-import WASM module
├── apps_script/                 # EG2_vDNA_Ribosome.gs (ES2019 zero-float V8 Google Apps Script ribosome)
├── samples/                     # Preserved Wave-2 .gtn sample containers
├── archives/                    # All 10 original certified Wave 1–3 R&D .zip suites (zero data loss)
└── artifacts/                   # Gitignored local compiled 150–358 MB .gtn models (synced to Google Drive 5 TB)
```

---

## 5. License

MIT License — Copyright (c) 2026 Kier73. See [LICENSE](LICENSE).

---

## 6. v1.1.0 Integration (Drive-certified Wave 4/5)

Merged from the Drive `VLD Genomic-Algebra` folder (`vld_genomic_algebra_v1.1_upgrade_suite`): `gtn_container`, `vld_goldilocks_profiles` (`goldilocks_v2`, `auto_pareto`), 16L `vld_vision_ribosome` (2D axial RoPE), 12L `vld_audio_ribosome` + tri-modal 768-D fusion, sealed `.gtnd` polyploid adapters with Sheaf H^1 refusal (`gtn_delta_adapter`), 5:1 `koopman_5to1_skip`, `vdna_lang_v2` (SAVCE-E001..E005 checker, zero-float VM, C11/ACGT emitter), native `gtn_codecs_v2_avx2.h` / `gtn_mt_pool.h` / `gtn_trimodal_kernels.h` / `bench_v11_unified.c`, and `vdna/eg2_v11_unified.vdna(t)`. See [docs/UPGRADE_GUIDE_v1.1.md](docs/UPGRADE_GUIDE_v1.1.md). Frontier 3/4 and Goldilocks suites are preserved losslessly under `archives/`, receipts under `receipts/legacy/`.

**Seal tag.** The `(I*)^8` integrity seal here is `SEAL_LANE_SCHEMA = "sl2_z32_lane8"` (8 lanes of 2x2 `uint32` matrices over `SL_2(Z/2^32Z)`, 128 B, no sticky trap). It is distinct from I_star's `istar8_2i_u64` (8 B packed 7-bit `2I` lanes). Cross-repo capsules must carry the tag.

Verification: `pytest` 7/7; `python tests/run_v11_e2e_integration.py` (needs gcc/objdump; run under Linux/WSL) 56/56; Python and Node receipt auditors PASS.

### Resolve a model-host URL before remote GTN compilation

For Hugging Face-style model URLs, resolve the bounded redirect chain first,
then use FileVisor's pinned range source. The resolver performs HEAD requests
only; the selected tensor payload is fetched later by the GenomicTensor compiler.

```python
from pathlib import Path
from filevisor import RemoteHTTPSource, ResourceBudget, resolve_public_https_redirects
from vld_genomic_algebra import compile_remote_safetensors_to_gtn

allowed_hosts = {"huggingface.co", "approved-model-object-host.example"}
resolved = resolve_public_https_redirects(
    IMMUTABLE_MODEL_REPOSITORY_URL,
    allowed_hosts=allowed_hosts,
)
source = RemoteHTTPSource(
    resolved.final_url,
    allowed_hosts=allowed_hosts,
    budget=ResourceBudget(
        max_bytes=1 << 20,
        max_total_bytes=2 << 30,
        max_requests=10000,
        max_memory_bytes=1 << 20,
        timeout_seconds=30,
    ),
)
receipt = compile_remote_safetensors_to_gtn(
    source,
    Path("artifacts/remote_tensor.gtn"),
    scope="text",
    selected_tensor_names=["TENSOR_NAME_FROM_PINNED_HEADER"],
    source_resolution=resolved,
    profile="q8_high",
    receipt_path=Path("receipts/remote_tensor.receipt.json"),
)
```

The same exact hostname allowlist must be supplied to both components. The
receipt binds the requested locator, final safe locator, redirect chain,
revision-pinned range observations, and compiled output digest. Signed query
strings are not written into the receipt.


The machine-readable composition contract for this pipeline is
`schemas/remote_safetensors_ingestion.v1.json`. It exposes the host resolver,
FileVisor range source, exact tensor allowlist, supported profiles, evidence
invariants, security requirements, and current one-shard limitation for
cross-repository capability discovery.


### Repository manifest maintenance

After adding or changing tracked files, refresh the repository's byte counts,
SHA-256 entries, and domain-separated manifest digest with:

```bash
python tools/update_manifest.py --write --add path/to/new_file
```

The CI workflow runs `python tools/update_manifest.py --check` before the test
suite so stale or incorrectly regenerated manifests are caught early.


Each selected tensor also emits a `gtn.model-information/1` envelope in the
remote receipt. The envelope binds the pinned source revision, safe object
locator, tensor name and byte interval, tensor digest, dtype/shape
interpretation, HTTP 206 evidence, and acquisition cost. The shared contract is
defined in `schemas/model_information.v1.json` and is intended to be consumed
by Agent-Improv and discovered by the In-Formation-Space repository exchange.
