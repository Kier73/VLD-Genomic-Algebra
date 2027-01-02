# VLD Genomic-Algebra — Measured Scorecards, v1.1 Integration, and Boundaries

This document preserves the measured `google/embeddinggemma-2` conversion and oracle fidelity scorecards, epistemic boundaries, and v1.1.0 integration notes moved out of `README.md`.

## 1. Real Checkpoint Compilation (`model.safetensors` -> `.gtn` v1.0)

Measured on the real 1,488,915,288-byte (`1,376` BF16 tensors, `744,371,992` params) `google/embeddinggemma-2` checkpoint (receipts archived in `receipts/`):

| Compiled Artifact | Scope | Tensors | Params | Source BF16 | Compiled `.gtn` | Ratio | Effective bpp | Master SHA-256 (prefix) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `eg2_full_hybrid_v1.gtn` | Full Tri-Modal | 1,376 | 744,371,992 | 1,488.74 MB | 358.25 MB | 4.156x | 3.850 bpp | `fd4955847964084c` |
| `eg2_text_hybrid_v1.gtn` | Text 24L | 413 | 271,002,648 | 542.01 MB | 149.83 MB | 3.618x | 4.423 bpp | `d69c61f522f70ac3` |
| `eg2_text_q4_all.gtn` | Text 24L | 413 | 271,002,648 | 542.01 MB | 176.62 MB | 3.069x | 5.214 bpp | `c6853854ba23963d` |
| `eg2_text_q8_high.gtn` | Text 24L | 413 | 271,002,648 | 542.01 MB | 305.28 MB | 1.775x | 9.012 bpp | `b34ce81b3dc0b0b9` |

All four containers auto-flagged 4 collinear `CONTRAVARIANT_REF` tokens (`token_id` 3, 258880 `<image>`, 258881 `<audio>`, 258884 `<video>`, $\cos \ge 0.999999$ to `<pad>`).

## 2. Zero-Float Fidelity vs. Live PyTorch FP32 Oracle (`transformers 5.22.1`)

Cold-computed evaluation on 24 real tokenized texts (12 query-document retrieval pairs) across all 4 Matryoshka prefixes (`benchmarks/`, receipt in `receipts/eg2_real_oracle_fidelity_receipt.json`):

| Profile | Size | Mean Cos @768 | Min Cos @768 | Pearson @768 | Spearman @768 | Recall@1 `{128/256/512/768}` | MRR @768 | Python == Native AVX2 == Scalar SHA-256 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| PyTorch FP32 Oracle | 1,488.9 MB | 1.000000 | 1.000000 | 1.000000 | 1.000000 | `12/12` all 4 dims | 1.0000 | reference |
| `eg2_text_q8_high.gtn` | 305.28 MB | 0.999455 | 0.998941 | 0.999962 | 0.999767 | `12/12 · 12/12 · 12/12 · 12/12` | 1.0000 | `9ca7bfb1c0254fab` (bit-exact) |
| `eg2_text_q4_all.gtn` | 176.62 MB | 0.912866 | 0.859753 | 0.986966 | 0.952938 | `12/12 · 12/12 · 12/12 · 12/12` | 1.0000 | `5117d76c2e9bdc7f` (bit-exact) |
| `eg2_text_hybrid_v1.gtn` | 149.83 MB | 0.539555 | 0.436798 | 0.737241 | 0.556949 | `10/12 · 12/12 · 12/12 · 12/12` | 1.0000 | `bc6be5686e9bbb77` (bit-exact) |

## 3. Empirical Boundaries and Negative Findings

- Zero-shot post-training `FWHT_TERNARY5` (`hybrid_v1`) achieves `4.156x` compression (`358.25 MB`) and `12/12` Recall@1 at dims `{256, 512, 768}`, but exhibits a direct-cosine drop (`0.5396` @768, `10/12` Recall@1 @128) without quantization-aware training. Use `q8_high` for `>0.999` cosine parity or `q4_all` for `3x` compression with `>0.91` cosine.
- `eg2_full_hybrid_v1.gtn` compiles vision and audio towers with `EXACT_Q16` norms/scalars/convs; v1.0 runtime covers the 24-layer text encoder, while v1.1.0 adds 16-layer vision (`vld_vision_ribosome`) and 12-layer audio (`vld_audio_ribosome`) ribosomes.
- Remote Safetensors compilation handles one pinned shard per invocation; multi-shard index resolution remains follow-on work (`schemas/remote_safetensors_ingestion.v1.json`).

## 4. v1.1.0 Integration (Wave 4/5)

Merged in [UPGRADE_GUIDE_v1.1.md](UPGRADE_GUIDE_v1.1.md): `gtn_container`, `vld_goldilocks_profiles` (`goldilocks_v2`, `auto_pareto`), 16L `vld_vision_ribosome` (2D axial RoPE), 12L `vld_audio_ribosome` + tri-modal 768-D fusion, sealed `.gtnd` polyploid adapters with Sheaf $H^1$ refusal (`gtn_delta_adapter`), 5:1 `koopman_5to1_skip`, `vdna_lang_v2` (SAVCE-E001..E005 checker, zero-float VM, C11/ACGT emitter), native headers (`gtn_codecs_v2_avx2.h`, `gtn_mt_pool.h`, `gtn_trimodal_kernels.h`), and `vdna/eg2_v11_unified.vdna(t)`. Linux/WSL2 E2E script: `python tests/run_v11_e2e_integration.py` (requires `gcc` and `objdump`).
