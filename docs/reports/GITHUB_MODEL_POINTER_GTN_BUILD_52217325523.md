# GitHub model-pointer to GTN build record

**Status:** successful end-to-end compile; artifact retained by GitHub Actions for 30 days.

## Source and provenance

- Repository: `Kier73/VLD-Genomic-Algebra`
- Pointer: `model_sources/embeddinggemma2.model_source.json`
- Pointer blob SHA: `3f80935296e4de90d3998a03b06b3675cab67da8`
- Build commit: `dc34bdd5dc3cd94c8c496ae5ebb55c52b06c8530` on `experiment/embeddinggemma2-gtn-compile-20261228`
- Current `main` contains the identical pointer blob SHA.
- Model: `google/embeddinggemma-2`
- External model revision: `75c274c824f336ceab700681334ea7f15c71edb5`
- Pinned FileVisor source: `4ba584f0a504047da5060d78b2908c874b0b08c4`
- Actions run: [52217325523](https://github.com/Kier73/VLD-Genomic-Algebra/actions/runs/52217325523)

## Compilation result

| Measure | Result |
|---|---:|
| Source safetensors file | 1,488,915,288 bytes |
| Selected scope | Text |
| Selected tensors | 413 |
| Selected parameters | 271,002,648 |
| Selected source tensor bytes | 542,005,296 |
| Bytes transferred, including range overlap/protocol | 542,176,600 |
| Source range requests | 762 |
| GTN output | 149,827,840 bytes |
| GTN SHA-256 | `6186ff9c4c1aa7d1500fee2b9550f81a45755a69548c5dc7bfc50c6c56d6a2f6` |
| `contains_float` | `false` |

The output artifact is `github-model-pointer-gtn-52217325523-1` (Actions artifact ID `18017859439`). Its ZIP SHA-256 is `189ca28e86af27a8689b691de4b317008348ec42a0f467c2b746eb1da4436d84`.

## Independent local checks performed on the downloaded artifact

- Extracted GTN byte length matches the receipt.
- Extracted GTN SHA-256 matches the receipt's `output_gtn_sha256`.
- ZIP SHA-256 matches the Actions upload digest.
- Receipt parses as JSON.
- The receipt contains zero JSON floating-point tokens and every `contains_float` flag is strictly false.
- The receipt includes 413 information envelopes and 759 recorded range digests.

## Codec evidence

The compiler receipt reports the following per-codec cosine summaries (parts per million):

| Codec | Tensors | Mean cosine | Minimum cosine |
|---|---:|---:|---:|
| ABSORBED_DPLUS | 1 | 1.000000 | 1.000000 |
| DUAL_CONSENSUS_Q4 | 16 | 0.997661 | 0.997650 |
| EXACT_Q16 | 193 | 1.000000 | 1.000000 |
| FWHT_Q4G32 | 82 | 0.995338 | 0.995277 |
| FWHT_TERNARY5 | 121 | 0.904621 | 0.903620 |

These are codec-level receipt measurements, not an end-to-end inference benchmark for this newly fetched artifact.

## Explicit verification boundary

The pointer declares the full source-file SHA-256 `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79`. The receipt correctly records `declared_model_sha256_status: not_verified_partial_ingestion`: only the selected text tensor ranges were fetched, not the entire 1,488,915,288-byte source file. Individual range digests, source revision, pointer blob identity, and the compiled GTN digest are recorded and checked. Do not relabel this as a whole-source-file hash verification.

The GTN and full receipt remain in the Actions artifact with 30-day retention. This record preserves their identities and provenance, but does not make the binary artifact a permanent release asset.
