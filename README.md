# VLD Genomic-Algebra

VLD Genomic-Algebra compiles `google/embeddinggemma-2` BF16 Safetensors checkpoints into 64-byte aligned, algebraically sealed GenomicTensor (`.gtn`) containers and executes bit-exact zero-float Q16.16 inference in Python and C11 AVX2. It consumes local or FileVisor-pinned remote Safetensors shards, and it outputs sealed `.gtn` containers, `gtn.model-information/1` envelopes, and dual-audited zero-float receipts.

| Field | Value |
|---|---|
| Ecosystem role | Zero-float neural container compiler, selective remote Safetensors acquirer, and integer ribosome runtime (`vld.model-manifest.selective-acquire`, `vld.gtn.selective-zero-float-infer`, `vld.gtn.delta-patch-repair`). |
| Status | Verified (`v1.1.0`; 46 pytest tests pass; 10/10 receipts pass Python and Node.js auditors; `MANIFEST.json` matches). |
| Runtime | Python >=3.11 (`numpy>=1.26`), Node.js >=18 (`verifiers/audit_receipts.mjs`), optional C11 AVX2 (`native/`), optional PyTorch oracle. |
| Verification | `python -m pytest -q && python verifiers/audit_receipts.py receipts && node verifiers/audit_receipts.mjs receipts && python tools/update_manifest.py --check` |
| Upstream / Downstream | `FileVisor-main` (remote HTTP 206 range source) -> `Agent Improv`, `VL-I-main`, `Virtual Layer Observer`, `Intelligent-Emulation-main`. |

## Implemented Behavior

- Compiles BF16 Safetensors checkpoints into `.gtn` v1.0/v1.1 containers with six codecs (`ABSORBED_DPLUS`, `FWHT_Q4G32`, `FWHT_TERNARY5`, `DUAL_CONSENSUS_Q4`, `EXACT_Q16`, `FWHT_Q8G32`), 8-lane `sl2_z32_lane8` seals, 5-adic polynomial guards, and 64-byte Master Seals.
- Executes zero-float Q16.16 24-layer text inference (`src/vld_genomic_algebra/ribosome.py`) plus v1.1 vision, audio, and `.gtnd` polyploid adapter modules (`docs/UPGRADE_GUIDE_v1.1.md`), passing AST zero-float purity audits.
- Acquires individual allowlisted tensors from revision-pinned remote HTTPS Safetensors shards through `FileVisor-main` range reads without downloading unselected tensors (`compile_remote_safetensors_to_gtn`, `schemas/remote_safetensors_ingestion.v1.json`).
- Rejects any 1-bit tamper across headers, manifests, Master Seals, and payload loci fail-closed (`vld-ga tamper-test`).
- Audits all canonical receipts in `receipts/` with independent zero-import Python (`verifiers/audit_receipts.py`) and Node.js (`verifiers/audit_receipts.mjs`) T-06 raw-token float scanners and verifies `MANIFEST.json` via `tools/update_manifest.py --check`.
- Exports three 15-key zero-float capability envelopes (`capabilities/*.capability.json`).

## Scope and Non-Claims

- Full compilation and PyTorch FP32 oracle fidelity runs require external `google/embeddinggemma-2` weights (`1.49 GB` BF16, gitignored under `artifacts/`). Recorded scorecards and negative boundaries (`hybrid_v1` cosine `0.5396` without QAT vs `q8_high` `0.9995`) live in [docs/STATUS.md](docs/STATUS.md).
- Remote Safetensors ingestion handles one revision-pinned shard per invocation; multi-shard index resolution remains future work.
- The 128-byte integrity seal uses `SEAL_LANE_SCHEMA = "sl2_z32_lane8"` (eight 2x2 `uint32` matrices over $\mathrm{SL}_2(\mathbb{Z}/2^{32}\mathbb{Z})$, no sticky trap), distinct from `I_Star`'s 8-byte `istar8_2i_u64` seal.
- Native C11 AVX2 E2E compilation (`tests/run_v11_e2e_integration.py`) requires a POSIX/WSL2 GCC and `objdump` toolchain or Windows MSVC (`native/build.ps1`).

## Verification

Run the test suite, dual zero-float receipt auditors, and manifest integrity check from the repository root:

```sh
python -m pytest -q
python verifiers/audit_receipts.py receipts
node verifiers/audit_receipts.mjs receipts
python tools/update_manifest.py --check
```

Observed results on cold local runs:

- `python -m pytest -q`: `46 passed` (`0 failed`).
- `python verifiers/audit_receipts.py receipts`: `[AUDIT PASS] Python zero-float auditor verified 10 file(s).`
- `node verifiers/audit_receipts.mjs receipts`: `[AUDIT PASS] Node.js zero-float auditor verified 10 file(s).`
- `python tools/update_manifest.py --check`: returns JSON with `"matches": true` and `"stale_files": []`.

Optional POSIX native C11 AVX2 build and disassembly zero-FP audit:

```sh
make -C native audit
```

## Architecture and Entrypoints

| Path | Responsibility | Primary Interface / Output |
|---|---|---|
| `src/vld_genomic_algebra/` | Core compiler, codecs, `integrity.py`, zero-float `ribosome.py`, v1.1 containers, and CLI | `vld-ga` CLI (`compile`, `verify`, `tamper-test`, `infer`), `compile_remote_safetensors_to_gtn` |
| `native/` | Zero-float C11 AVX2 and scalar runtime plus zero-FP disassembly audit | `native/Makefile`, `native/build.ps1`, `gtn_runtime` binaries |
| `verifiers/` | Zero-import Python and Node.js T-06 raw-token float receipt auditors | `audit_receipts.py`, `audit_receipts.mjs` |
| `tools/update_manifest.py` | Canonical `MANIFEST.json` refresher and checker | `--check` / `--write` CLI |
| `schemas/` | Machine-readable remote ingestion and `gtn.model-information/1` contracts | `remote_safetensors_ingestion.v1.json`, `model_information.v1.json` |
| `capabilities/` | Three 15-key zero-float capability manifests | `vld.model-manifest.selective-acquire`, `vld.gtn.selective-zero-float-infer`, `vld.gtn.delta-patch-repair` |
| `receipts/` | Canonical zero-float conversion, integrity, and oracle fidelity receipts | 10 audited JSON receipts |
| `lean4/` | Formal Lean 4 specification and exhaustive algebraic law verifier | `lean4/VLDGenomicAlgebra.lean` |
| `tests/` | Pytest unit, AST zero-float purity, remote range, codec, tamper, and auditor suites | 46 local tests |
| `docs/THEORY.md` | Translation functor, FWHT-256 codecs, and EmbeddingGemma-2 equations | Reference documentation |
| `docs/STATUS.md` | Real EG2 compilation/oracle scorecards, boundaries, and v1.1 integration | Reference documentation |

## Terminology

| Virtual Layer Term | Standard Equivalent | Meaning in This Repo |
|---|---|---|
| GenomicTensor (`.gtn` / `.gtnd`) | Sealed quantized neural weight container / delta patch | 64-byte aligned integer weight archive with FWHT-256 codecs and cryptographic Master Seals. |
| Holonomy Seal (`sl2_z32_lane8`) | Non-Abelian order-sensitive integrity checksum | 128-byte product of eight $\mathrm{SL}_2(\mathbb{Z}/2^{32}\mathbb{Z})$ matrices sealing each locus; distinct from `I_Star`'s `istar8_2i_u64`. |
| Ribosome | Backend execution engine | Zero-float Q16.16 Python or C11 AVX2 inference runtime executing `.gtn` containers. |
| Zero-Float Purity | Exact integer / Q16.16 determinism policy | Enforced by AST audits, native `FP_COMPUTE_COUNT = 0`, and dual T-06 receipt auditors. |
| RevisionPin | Immutable version-and-content binding | Strong-ETag and SHA-256 pin propagated from `FileVisor-main` into remote `.gtn` receipts. |

## Related Repositories

- `FileVisor-main`: Supplies bounded, revision-pinned HTTPS range transport for `compile_remote_safetensors_to_gtn`.
- `Agent Improv`: Consumes `vld.gtn.delta-patch-repair` and `gtn.model-information/1` for teacher-free polyploid `.gtn` self-improvement.
- `VL-I-main`: Consumes `vld.model-manifest.selective-acquire` for range-memory and binary-attention quotient operations.
- `SAVCE`, `vDNA-Lang`, `I_star`, `Virtual Layer Observer`, and `Intelligent-Emulation-main`: Share zero-float SAVCE laws, vDNA-v2 integration, and read-only `.gtn` verification adapters.
- Theory, scorecards, and v1.1 upgrade details live in [docs/THEORY.md](docs/THEORY.md), [docs/STATUS.md](docs/STATUS.md), and [docs/UPGRADE_GUIDE_v1.1.md](docs/UPGRADE_GUIDE_v1.1.md).
