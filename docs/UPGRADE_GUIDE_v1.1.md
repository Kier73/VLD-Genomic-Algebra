# VLD Genomic-Algebra v1.1.0 — Drop-In Upgrade Guide

This upgrade bundle elevates a local `vld-genomic-algebra` v1.0.0 repository to **v1.1.0**, integrating all five Wave-4 breakthroughs under strict **SAVCE Zero-Float Purity** (`contains_float: false`, AST-verified Python, `FP_COMPUTE_COUNT = 0` in all C11 binaries).

## 1. Exact Drop-In File Paths

Copy the files from `vld_genomic_algebra_v1.1_upgrade_suite.zip` directly into your local `vld-genomic-algebra/` repository root:

| Bundle Path | Target Repo Path (`vld-genomic-algebra/`) | Role |
|---|---|---|
| `src/vld_genomic_algebra/__init__.py` | `src/vld_genomic_algebra/__init__.py` | v1.1.0 unified package exports |
| `src/vld_genomic_algebra/gtn_container.py` | `src/vld_genomic_algebra/gtn_container.py` | 64B-aligned `.gtn` v1.0 container + `(I*)^8` / 5-adic / SHA-256 Master Seal + Q16.16 reference codecs |
| `src/vld_genomic_algebra/vld_goldilocks_profiles.py` | `src/vld_genomic_algebra/vld_goldilocks_profiles.py` | `goldilocks_v2`, `hybrid_v2_ple_guard`, `goldilocks_q8_attn_q4_ffn`, `goldilocks_ultra_q8_backbone`, `auto_pareto` |
| `src/vld_genomic_algebra/vld_vision_ribosome.py` | `src/vld_genomic_algebra/vld_vision_ribosome.py` | 16L Vision Ribosome with zero-float 2D Axial RoPE |
| `src/vld_genomic_algebra/vld_audio_ribosome.py` | `src/vld_genomic_algebra/vld_audio_ribosome.py` | 12L Audio Conformer + Tri-Modal 768-D MRL joint fusion |
| `src/vld_genomic_algebra/gtn_delta_adapter.py` | `src/vld_genomic_algebra/gtn_delta_adapter.py` | Sealed `.gtnd` polyploid zero-forgetting adapters + Sheaf $H^1$ refusal gate |
| `src/vld_genomic_algebra/koopman_5to1_skip.py` | `src/vld_genomic_algebra/koopman_5to1_skip.py` | 5:1 Koopman spectral skip with certified zonotope fallback |
| `src/vld_genomic_algebra/vdna_lang_v2.py` | `src/vld_genomic_algebra/vdna_lang_v2.py` | `vDNA-Lang v2.0` compiler, `SAVCE-E001..E005` checker, zero-float VM, C11/ACGT emitter |
| `native/gtn_codecs_v2_avx2.h` | `native/gtn_codecs_v2_avx2.h` | 2 KB L1 LUT `FWHT_TERNARY5`, `vpshufb` `FWHT_Q4G32`/`DUAL_CONSENSUS_Q4`, `FWHT_Q8G32` |
| `native/gtn_mt_pool.h` | `native/gtn_mt_pool.h` | Deterministic row-partitioned POSIX pthread pool (bit-exact across 1T/2T/4T/8T) |
| `native/gtn_trimodal_kernels.h` | `native/gtn_trimodal_kernels.h` | C11 zero-float 16L Vision + 12L Audio Conformer + 768-D MRL joint kernels |
| `native/bench_v11_unified.c` | `native/bench_v11_unified.c` | Unified C11 AVX2 v2 + MT + Tri-Modal parity & benchmark harness |
| `vdna/eg2_v11_unified.vdna` | `vdna/eg2_v11_unified.vdna` | Unified EG2 v1.1 Tri-Modal + Goldilocks v2 + Koopman 5:1 + GTND strand |
| `tests/run_v11_e2e_integration.py` | `tests/run_v11_e2e_integration.py` | End-to-end 4-stage v1.1.0 integration harness |
| `tests/audit_zero_float.py` | `tests/audit_zero_float.py` | Python AST + `objdump -d` + JSON raw-regex zero-float purity auditor |
| `vld_genomic_algebra_v1.1_integration_receipt.json` | `receipts/vld_genomic_algebra_v1.1_integration_receipt.json` | Verified zero-float VM integration receipt |

## 2. Quick Verification Commands

```bash
# 1. Unzip directly into your local vld-genomic-algebra repo
unzip -o vld_genomic_algebra_v1.1_upgrade_suite.zip -d /path/to/vld-genomic-algebra

# 2. Build the unified C11 AVX2 v2 harness (Linux / GCC)
gcc -std=c11 -O3 -mavx2 -Wall -Wextra -Werror -pthread \
    native/bench_v11_unified.c -o native/bench_v11_unified_avx2

# 3. Verify zero floating-point compute instructions
python3 tests/audit_zero_float.py native/bench_v11_unified_avx2

# 4. Run the full 4-stage End-to-End Integration Harness
python3 tests/run_v11_e2e_integration.py
```

## 3. Compatibility & Invariants

- **Backwards Compatibility**: Existing v1.0.0 `.gtn` containers remain 100% readable; `.gtnd` polyploid adapters bind cryptographically to frozen base `.gtn` SHA-256 digests with zero base mutation.
- **Bit-Exact Determinism**: Python Q16.16 reference, C11 scalar, and C11 AVX2 at 1T, 2T, and 4T produce identical SHA-256 digests on every locus.
- **Zero-Float Purity**: Enforced statically in Python AST, in `vDNA-Lang v2.0` (`SAVCE-E001`), in compiled C11 ELF disassembly (`FP_COMPUTE_COUNT = 0`), and in JSON receipts (`contains_float: false`).
