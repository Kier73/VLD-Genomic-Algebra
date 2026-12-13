# VLD Genomic-Algebra — Native Zero-Float C11 AVX2 Runtime

Standalone, zero-dependency C11 runtime for **GenomicTensor v1.0 (`GTN1\0\0\0\0`)** containers and full 24-layer **EmbeddingGemma-2** text inference in pure Q16.16 / Q8.24 integer arithmetic.

## Mathematical & Hardware Guarantees

1. **Zero Floating-Point Execution:**
   $$\text{FP\_COMPUTE\_COUNT}(\texttt{gtn\_runtime.obj}) = 0$$
   All weights, activations, RMSNorm, RoPE (Q40 turn LUT), GeGLU (Q16.16 LUT), Online-Softmax (`exp_neg_q16`), PLE blocks, Theorem D+ projections, mean pooling, and MRL L2 normalization execute strictly in signed `int32_t` / `int64_t` integer arithmetic using AVX2 integer-only instructions (`vpmuldq`, `vpaddq`, `vpmulld`, `vpaddd`, `vpsubd`, `vpsrad`, `vpmovsxbd`, `vpunpcklbw`, `vpunpckhbw`).
2. **Overflow-Free 64-Bit AVX2 Group Dot Products:**
   All quantized codecs (`FWHT_Q4G32`, `FWHT_Q8G32`, `FWHT_TERNARY5`, `DUAL_CONSENSUS_Q4`) accumulate group dot products in 64-bit signed lanes (`_mm256_mul_epi32` + `_mm256_add_epi64`), achieving **100% bit-exact SHA-256 parity** with Python `vld_genomic_algebra.ribosome` across both AVX2 and Scalar targets.
3. **Triple-Layer Algebraic Container Integrity:**
   - **FIPS 180-4 SHA-256** over `[0, EOF - 64)`
   - **Non-Abelian $(I^*)^8$ Holonomy** over $SL_2(\mathbb{Z}/2^{32}\mathbb{Z})$ with $\det(M_k) \equiv 1 \pmod{2^{32}}$ (AVX2 8-lane vectorized)
   - **5-adic Valuation Guard** modulo $5^{12} = 244{,}140{,}625$

## Files

| File | Purpose |
|---|---|
| `gtn_runtime.c` | Main CLI (`inspect`, `verify`, `tamper-test`, `bench`, `infer`) |
| `gtn_platform.h` | Cross-platform Win32 `CreateFileMappingA`/`QueryPerformanceCounter` & POSIX `mmap`/`clock_gettime` |
| `gtn_crypto.h` | Pure-integer SHA-256, AVX2 8-lane $(I^*)^8$ holonomy, 5-adic `Val5State` |
| `gtn_codecs.h` | Canonical manifest parser, Rademacher FWHT/IFWHT, and all 6 GenomicTensor v1.0 codecs |
| `gtn_eg2_infer.h` | Full 24-layer EmbeddingGemma-2 bidirectional text forward pass + MRL `{128,256,512,768}` |
| `gtn_luts.h` | Pinned canonical zero-float integer LUTs (`LUT_SHA256 = 0ef8cd8d965277e7...`) |
| `build.ps1` | Windows MSVC (`cl.exe /O2 /arch:AVX2`) build + `dumpbin /disasm` zero-float audit |
| `Makefile` | Portable POSIX (`gcc`/`clang`) build + `objdump -d` zero-float audit |
| `audit_disasm.py` | Automated disassembly zero-float verifier (`dumpbin` & `objdump`) |
| `test_native_parity.py` | End-to-end Python == Native AVX2 == Native Scalar bit-exact parity harness |

## Build & Verify

### Windows (MSVC x64)
```powershell
powershell -ExecutionPolicy Bypass -File native\build.ps1
```
Produces `native\gtn_runtime.exe` (AVX2) and `native\gtn_runtime_scalar.exe` (Scalar), and certifies `FP_COMPUTE_COUNT == 0` in `native\disasm_audit_receipt.json`.

### Linux / macOS (GCC / Clang)
```bash
make -C native all audit
```

## CLI Usage

```powershell
# Inspect container manifest, codec breakdown, and Master Seal
native\gtn_runtime.exe inspect artifacts\eg2_text_q8_high.gtn

# Full cryptographic & algebraic verification (SHA-256 + (I*)^8 + 5-adic)
native\gtn_runtime.exe verify artifacts\eg2_text_q8_high.gtn

# Copy-on-write 1-bit stealth tamper refusal test
native\gtn_runtime.exe tamper-test artifacts\eg2_text_q8_high.gtn

# Deterministic integer-only AVX2 matvec throughput & parity benchmark
native\gtn_runtime.exe bench artifacts\eg2_text_q8_high.gtn

# Full 24-layer zero-float EmbeddingGemma-2 text inference (outputs Q16.16 MRL {128,256,512,768})
native\gtn_runtime.exe infer artifacts\eg2_text_q8_high.gtn "[2, 9259, 1902, 1]"
```
