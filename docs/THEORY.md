# VLD Genomic-Algebra — Mathematical Theory and Forward-Pass Equations

This document preserves the functorial translation equations, FWHT-256 codec specifications, and exact `google/embeddinggemma-2` zero-float forward-pass formulas moved out of `README.md`.

## 1. Lax Interval-Enriched Functorial Translation

VLD Genomic-Algebra defines a zero-float translation functor from a BF16 Transformer encoder into 64-byte aligned, algebraically sealed GenomicTensor v1.0 (`.gtn`) containers:

$$T : \mathsf{Transf}_{\mathrm{BF16}} \longrightarrow \mathsf{Zono}_{\mathrm{Q16}}(\mathsf{VLD\_Genomic})$$

Three Day-0 Universal SAVCE laws govern every certified runtime state and receipt:

1. **Zero-Float Purity (`contains_float == False`):** Signed integer arithmetic (`Q16.16` / `Q8.24`), `*_ppm` / `*_milli` receipts, and zero IEEE-754 FP instructions in native C11 kernels (`FP_COMPUTE_COUNT = 0`).
2. **Algebraic Sealing (`SEAL_LANE_SCHEMA = "sl2_z32_lane8"`):** Each 64-byte aligned locus carries an 8-lane $\mathrm{SL}_2(\mathbb{Z}/2^{32}\mathbb{Z})$ holonomy seal (128 bytes, $\det M_k \equiv 1 \pmod{2^{32}}$, distinct from `I_Star`'s 8-byte `istar8_2i_u64`), a 5-adic polynomial valuation guard $\bmod\, 5^{12}$, a Q16.16 zonotope radius $\rho_l = \lceil \varepsilon_{\max} \cdot 2^{16} \rceil$, and a 64-byte Master Seal (`16 B` folded + `16 B` 5-adic + `32 B` SHA-256).
3. **Fail-Closed Refusal:** Any 1-bit tamper or out-of-envelope violation refuses execution explicitly.

## 2. Orthogonal Sylvester FWHT-256 and Codecs

For linear maps $W \in \mathbb{R}^{m \times n}$ ($256 \mid n$), Rademacher-signed Sylvester FWHT-256 ($H_{256}^2 = 256 I_{256}$, 2,048 add/sub butterflies, 0 multipliers) redistributes heavy-tailed channel outliers isotropically:

$$\widetilde{W} = \frac{1}{\sqrt{256}} H_{256} \operatorname{diag}(s)\, W^\top, \qquad \widetilde{x} = \frac{1}{\sqrt{256}} H_{256} \operatorname{diag}(s)\, x \implies \langle \widetilde{W}, \widetilde{x} \rangle = \langle W, x \rangle$$

| `codec_id` | Codec | Wire Footprint | Role in `embeddinggemma-2` |
|---:|---|---|---|
| `1` | `ABSORBED_DPLUS` | `0.0 bpp` | Final `language_model.norm.weight` folded into `embedding_projection.weight` |
| `2` | `FWHT_Q4G32` | `5.0 bpp` (`20 B / 32`) | Sliding GQA attention, `embed_tokens`, vision/audio attention, projections |
| `3` | `FWHT_TERNARY5` | `2.75 bpp` (`11 B / 32`, `1.6 bpp` trits) | GeGLU FFN (`gate/up/down_proj`, `ffw_layer_{1,2}`) and PLE ($3^5 = 243 \le 256$) |
| `4` | `DUAL_CONSENSUS_Q4` | `10.0 bpp` (`40 B / 32`) | Dual-seed orthogonal consensus on full-attention layers $\{5, 11, 17, 23\}$ (`n_kv = 1`) |
| `5` | `EXACT_Q16` | `32.0 bpp` (`4 B / elem`) | Exact Q16.16 for 0-D audio scalars, 1-D norms, `layer_scalar`, and small convs |
| `6` | `FWHT_Q8G32` | `9.0 bpp` (`36 B / 32`) | Signed 8-bit FWHT + Q8.24 per-group scale (`>0.999` cosine parity) |

## 3. Exact `google/embeddinggemma-2` Ground-Truth Forward Pass (Zero-Float Q16.16)

Anchored to the 1,488,915,288-byte (`1,376` BF16 tensors, `744,371,992` params) `google/embeddinggemma-2` checkpoint (`transformers 5.22.1`):

1. **Scaled Embeddings and Per-Layer Embeddings (PLE):**
   $$h^{(0)}_t = \sqrt{512} \cdot E[\text{id}_t] \;\; (\text{Q16 } 1482752), \qquad P_t = \operatorname{RMSNorm}_{w_{\text{ple}}}\!\left(\operatorname{reshape}_{[24,512]}\!\left(\tfrac{1}{\sqrt{512}} W_{\text{ple}} h^{(0)}_t\right)\right)$$
2. **Direct-Scale RMSNorm** (scales directly by $w$, not $1+w$; $V$-norm uses $w \equiv 1$):
   $$\operatorname{RMSNorm}_w(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + 10^{-6}}} \odot w$$
3. **24 Bidirectional Encoder Layers ($l \in \{0..23\}$, 5:1 sliding/full GQA, `scaling = 1.0`):**
   - Sliding layers ($l \notin \{5,11,17,23\}$): $n_q=4, n_{kv}=2, d_{\text{head}}=256, \text{window}=512, \theta_{\text{RoPE}}=10^4$.
   - Full layers ($l \in \{5,11,17,23\}$): $n_q=4, n_{kv}=1, d_{\text{head}}=512, \theta_{\text{RoPE}}=10^6$.
   - Layer output scaled by `layer_scalar` $\alpha_l$:
     $$h^{(l+1)} = \alpha_l \cdot \Big(h'' + \operatorname{RMSNorm}_{w_{\text{pple}}}\!\big(W_{\text{ple,proj}}(\operatorname{GELU}_{\tanh}(W_{\text{ple,gate}} h'') \odot P_{:,l,:})\big)\Big)$$
4. **Multi-Token Theorem D+ Output Projection, Mean Pooling, and MRL Normalization:**
   $$z_t = \frac{1}{s(h_t^{(24)})}\,\widetilde{W}_{\text{proj}}\,h_t^{(24)}, \quad \widetilde{W}_{\text{proj}} = W_{\text{proj}}\operatorname{diag}(w_{\text{norm}}), \quad \hat{e}_m = \frac{\left[\frac{1}{S}\sum_{t=1}^S z_t\right]_{:m}}{\left\|\left[\frac{1}{S}\sum_{t=1}^S z_t\right]_{:m}\right\|_2}, \quad m \in \{128, 256, 512, 768\}$$
   Absorbing $\operatorname{diag}(w_{\text{norm}})$ into $\widetilde{W}_{\text{proj}}$ is algebraically exact for all $S \ge 1$; the per-token scalar $1/s(h_t)$ cancels identically only for $S=1$ and is applied per token prior to mean pooling for $S > 1$.
