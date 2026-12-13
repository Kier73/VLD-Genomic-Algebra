/*
 * VLD Genomic-Algebra — Zero-Float Integer EmbeddingGemma-2 (24L Text) Forward Pass
 * Strictly ZERO floating-point types or instructions anywhere.
 *
 * Implements bit-exact Q16.16 / Q8.24 integer arithmetic matching
 * `vld_genomic_algebra.ribosome`:
 *   1. Scaled embedding lookup: h0[t] = q16_mul(decode_row(embed_tokens, id[t]), 1482752)
 *   2. PLE projection: P = RMSNorm_w_ple(reshape([S,24,512], q16_mul(W_ple @ h0, 2896)))
 *   3. 24 bidirectional encoder layers (5:1 sliding/full GQA, scale=1.0, q/k/v_norm,
 *      RoPE Q40 turn LUT, GeGLU LUT, PLE block, layer_scalar)
 *   4. Theorem D+ final output: u_t = RMSNorm_1(h_t), z_t = W_proj_absorbed @ u_t
 *      (or fallback unabsorbed norm * W_proj if norm was not absorbed)
 *   5. Mean pooling + integer L2 normalization across MRL {128, 256, 512, 768}.
 */
#ifndef GTN_EG2_INFER_H
#define GTN_EG2_INFER_H

#include "gtn_codecs.h"
#include "gtn_luts.h"

#define EG2_D_MODEL        512U
#define EG2_D_FF           2048U
#define EG2_N_LAYERS       24U
#define EG2_D_OUT          768U
#define EG2_N_Q_HEADS      4U
#define EG2_HD_SLIDING     256U
#define EG2_NKV_SLIDING    2U
#define EG2_HD_FULL        512U
#define EG2_NKV_FULL       1U
#define EG2_SLIDING_WIN    512

GTN_INLINE int eg2_is_full_layer(uint32_t layer_idx) {
    return (layer_idx == 5U || layer_idx == 11U || layer_idx == 17U || layer_idx == 23U);
}

/* Exact Q16.16 multiply with half-up rounding */
GTN_INLINE int32_t q16_mul(int32_t a, int32_t b) {
    return (int32_t)asr64((int64_t)a * (int64_t)b + 32768LL, 16);
}

/* Exact symmetric round-to-nearest integer division (den > 0) */
GTN_INLINE int64_t div_round_nearest(int64_t num, int64_t den) {
    if (num >= 0) {
        return (num + (den >> 1)) / den;
    }
    return -((-num + (den >> 1)) / den);
}

/* Exact floor integer square root for uint64 */
static uint64_t isqrt64(uint64_t n) {
    uint64_t res = 0ULL;
    uint64_t bit = 1ULL << 62;
    while (bit > n) bit >>= 2;
    while (bit != 0ULL) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

/* Exact Q16.16 RMSNorm (direct weight w, NOT 1+w; w == NULL for unit RMSNorm) */
static void rmsnorm_q16(const int32_t *x, int32_t *out, uint32_t d, const int32_t *w_or_null) {
    uint64_t sum_sq = 0ULL;
    for (uint32_t i = 0; i < d; ++i) {
        int64_t v = (int64_t)x[i];
        sum_sq += (uint64_t)(v * v);
    }
    uint64_t mean_sq = (sum_sq / (uint64_t)d) + GTN_RMS_EPS_Q32;
    uint64_t rms = isqrt64(mean_sq);
    if (rms < 1ULL) rms = 1ULL;
    uint64_t inv_rms_q24 = (1ULL << 40) / rms;
    for (uint32_t i = 0; i < d; ++i) {
        int64_t normed = asr64((int64_t)x[i] * (int64_t)inv_rms_q24 + (1LL << 23), 24);
        if (w_or_null != NULL) {
            out[i] = q16_mul((int32_t)normed, w_or_null[i]);
        } else {
            out[i] = (int32_t)normed;
        }
    }
}

/* Exact Q16.16 tanh-approx GeLU via pinned 1025-entry LUT */
GTN_INLINE int32_t gelu_tanh_q16(int32_t x) {
    if (x <= GTN_GELU_MIN_Q16) return 0;
    if (x >= GTN_GELU_MAX_Q16) return x;
    uint32_t u = (uint32_t)(x - GTN_GELU_MIN_Q16);
    uint32_t idx = u >> 10;
    int64_t frac = (int64_t)(u & 1023U);
    int32_t y0 = GTN_GELU_LUT[idx];
    int32_t y1 = GTN_GELU_LUT[idx + 1U];
    return y0 + (int32_t)asr64((int64_t)(y1 - y0) * frac + 512LL, 10);
}

/* Exact Q16.16 exp(d) for d <= 0 via pinned 1537-entry LUT */
GTN_INLINE int64_t exp_neg_q16(int64_t d) {
    if (d <= -(int64_t)GTN_EXP_NEG_MAX_Q16) return 0LL;
    if (d >= 0LL) return (int64_t)GTN_Q16_ONE;
    uint64_t t = (uint64_t)(-d);
    uint32_t idx = (uint32_t)(t >> 9);
    int64_t frac = (int64_t)(t & 511ULL);
    int64_t y0 = (int64_t)GTN_EXP_NEG_LUT[idx];
    int64_t y1 = (int64_t)GTN_EXP_NEG_LUT[idx + 1U];
    return y0 + asr64((y1 - y0) * frac + 256LL, 9);
}

/* Exact Q16.16 RoPE (rotate_half convention) via Q40 turn frequencies & 4097-entry cos LUT */
static void rope_head_q16(int32_t *vec, uint32_t head_dim, uint32_t pos, const uint64_t *inv_freq_q40) {
    uint32_t half = head_dim >> 1;
    const uint64_t mask40 = (1ULL << 40) - 1ULL;
    for (uint32_t m = 0; m < half; ++m) {
        uint64_t phase = ((uint64_t)pos * inv_freq_q40[m]) & mask40;
        uint32_t idx = (uint32_t)(phase >> 28);
        int64_t frac = (int64_t)((phase >> 16) & 4095ULL);

        int32_t c0 = GTN_COS_TURN_LUT[idx];
        int32_t c1 = GTN_COS_TURN_LUT[idx + 1U];
        int32_t c = c0 + (int32_t)asr64((int64_t)(c1 - c0) * frac + 2048LL, 12);

        uint32_t sidx = (idx + 3072U) & 4095U;
        int32_t s0 = GTN_COS_TURN_LUT[sidx];
        int32_t s1 = GTN_COS_TURN_LUT[sidx + 1U];
        int32_t s = s0 + (int32_t)asr64((int64_t)(s1 - s0) * frac + 2048LL, 12);

        int32_t x1 = vec[m];
        int32_t x2 = vec[m + half];
        vec[m]        = q16_mul(x1, c) - q16_mul(x2, s);
        vec[m + half] = q16_mul(x2, c) + q16_mul(x1, s);
    }
}

/* Exact Q16.16 integer L2 normalization (bit-exact with Python ribosome._l2_normalize_q16) */
static void l2_normalize_q16(const int32_t *x, int32_t *out, uint32_t dim) {
    uint64_t sum_sq = 0ULL;
    for (uint32_t i = 0; i < dim; ++i) {
        int64_t v = (int64_t)x[i];
        sum_sq += (uint64_t)(v * v);
    }
    uint64_t norm_q16 = isqrt64(sum_sq);
    if (norm_q16 == 0ULL) {
        norm_q16 = 1ULL;
    }
    int64_t den = (int64_t)norm_q16;
    for (uint32_t i = 0; i < dim; ++i) {
        int64_t num = (int64_t)x[i] * 65536LL;
        out[i] = (int32_t)div_round_nearest(num, den);
    }
}

/* Pre-resolved EG2 text backbone locus table */
typedef struct {
    const GtnLocus *input_ln;
    const GtnLocus *q_proj;
    const GtnLocus *k_proj;
    const GtnLocus *v_proj;
    const GtnLocus *o_proj;
    const GtnLocus *q_norm;
    const GtnLocus *k_norm;
    const GtnLocus *post_attn_ln;
    const GtnLocus *pre_ff_ln;
    const GtnLocus *gate_proj;
    const GtnLocus *up_proj;
    const GtnLocus *down_proj;
    const GtnLocus *post_ff_ln;
    const GtnLocus *ple_gate;
    const GtnLocus *ple_proj;
    const GtnLocus *post_ple_ln;
    const GtnLocus *layer_scalar;
} Eg2LayerLoci;

typedef struct {
    const GtnLocus *embed_tokens;
    const GtnLocus *ple_model_proj;
    const GtnLocus *ple_proj_norm;
    const GtnLocus *final_norm;
    const GtnLocus *embed_proj;
    Eg2LayerLoci layers[EG2_N_LAYERS];
} Eg2TextGraph;

static const GtnLocus *req_locus(const GtnManifest *m, const char *name) {
    const GtnLocus *loc = gtn_find_locus(m, name);
    if (!loc) {
        fprintf(stderr, "[INFER FAIL] Missing required locus: %s\n", name);
    }
    return loc;
}

static int eg2_resolve_graph(const GtnManifest *m, Eg2TextGraph *g) {
    memset(g, 0, sizeof(*g));
    g->embed_tokens   = req_locus(m, "language_model.embed_tokens.weight");
    g->ple_model_proj = req_locus(m, "language_model.ple.per_layer_model_projection.weight");
    g->ple_proj_norm  = req_locus(m, "language_model.ple.per_layer_projection_norm.weight");
    g->final_norm     = req_locus(m, "language_model.norm.weight");
    g->embed_proj     = req_locus(m, "language_model.embedding_projection.weight");
    if (!g->embed_tokens || !g->ple_model_proj || !g->ple_proj_norm || !g->final_norm || !g->embed_proj) {
        return 0;
    }
    char nm[192];
    for (uint32_t l = 0; l < EG2_N_LAYERS; ++l) {
        Eg2LayerLoci *ll = &g->layers[l];
        snprintf(nm, sizeof(nm), "language_model.layers.%u.input_layernorm.weight", l);
        ll->input_ln = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.self_attn.q_proj.weight", l);
        ll->q_proj = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.self_attn.k_proj.weight", l);
        ll->k_proj = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.self_attn.v_proj.weight", l);
        ll->v_proj = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.self_attn.o_proj.weight", l);
        ll->o_proj = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.self_attn.q_norm.weight", l);
        ll->q_norm = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.self_attn.k_norm.weight", l);
        ll->k_norm = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.post_attention_layernorm.weight", l);
        ll->post_attn_ln = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.pre_feedforward_layernorm.weight", l);
        ll->pre_ff_ln = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.mlp.gate_proj.weight", l);
        ll->gate_proj = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.mlp.up_proj.weight", l);
        ll->up_proj = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.mlp.down_proj.weight", l);
        ll->down_proj = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.post_feedforward_layernorm.weight", l);
        ll->post_ff_ln = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.ple_block.per_layer_input_gate.weight", l);
        ll->ple_gate = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.ple_block.per_layer_projection.weight", l);
        ll->ple_proj = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.ple_block.post_per_layer_input_norm.weight", l);
        ll->post_ple_ln = req_locus(m, nm);
        snprintf(nm, sizeof(nm), "language_model.layers.%u.layer_scalar", l);
        ll->layer_scalar = gtn_find_locus(m, nm);
        if (!ll->layer_scalar) {
            snprintf(nm, sizeof(nm), "language_model.layers.%u.layer_scalar.weight", l);
            ll->layer_scalar = req_locus(m, nm);
        }
        if (!ll->input_ln || !ll->q_proj || !ll->k_proj || !ll->v_proj || !ll->o_proj ||
            !ll->q_norm || !ll->k_norm || !ll->post_attn_ln || !ll->pre_ff_ln ||
            !ll->gate_proj || !ll->up_proj || !ll->down_proj || !ll->post_ff_ln ||
            !ll->ple_gate || !ll->ple_proj || !ll->post_ple_ln || !ll->layer_scalar) {
            return 0;
        }
    }
    return 1;
}

typedef struct {
    int32_t pooled_raw_q16[EG2_D_OUT];
    int32_t mrl_128_q16[128];
    int32_t mrl_256_q16[256];
    int32_t mrl_512_q16[512];
    int32_t mrl_768_q16[768];
    uint64_t elapsed_us;
} Eg2InferResult;

static int eg2_forward_text(
    const GtnManifest *m, const uint8_t *arena_ptr,
    const uint32_t *token_ids, uint32_t seq_len,
    Eg2InferResult *out
) {
    if (seq_len == 0U) {
        fprintf(stderr, "[INFER FAIL] Empty token_ids sequence.\n");
        return 0;
    }

    Eg2TextGraph g;
    if (!eg2_resolve_graph(m, &g)) return 0;

    GtnSignCache sc;
    gtn_sign_cache_init(&sc, m->seed_primary, m->seed_secondary);

    uint64_t t0 = gtn_monotonic_us();

    /* Allocate sequence buffers: H [S, 512], P [S, 24, 512], batched intermediates */
    int32_t *H        = (int32_t *)calloc((size_t)seq_len * EG2_D_MODEL, sizeof(int32_t));
    int32_t *P        = (int32_t *)calloc((size_t)seq_len * EG2_N_LAYERS * EG2_D_MODEL, sizeof(int32_t));
    int32_t *XN       = (int32_t *)malloc((size_t)seq_len * EG2_D_MODEL * sizeof(int32_t));
    int32_t *Q        = (int32_t *)malloc((size_t)seq_len * EG2_N_Q_HEADS * EG2_HD_FULL * sizeof(int32_t));
    int32_t *K        = (int32_t *)malloc((size_t)seq_len * EG2_NKV_SLIDING * EG2_HD_SLIDING * sizeof(int32_t));
    int32_t *V        = (int32_t *)malloc((size_t)seq_len * EG2_NKV_SLIDING * EG2_HD_SLIDING * sizeof(int32_t));
    int32_t *ATTN_CAT = (int32_t *)malloc((size_t)seq_len * EG2_N_Q_HEADS * EG2_HD_FULL * sizeof(int32_t));
    int32_t *TMP_D    = (int32_t *)malloc((size_t)seq_len * EG2_D_MODEL * sizeof(int32_t));
    int32_t *GATE_B   = (int32_t *)malloc((size_t)seq_len * EG2_D_FF * sizeof(int32_t));
    int32_t *UP_B     = (int32_t *)malloc((size_t)seq_len * EG2_D_FF * sizeof(int32_t));
    int32_t *Z_OUT    = (int32_t *)malloc((size_t)seq_len * EG2_D_OUT * sizeof(int32_t));
    int64_t *scores   = (int64_t *)malloc((size_t)seq_len * sizeof(int64_t));
    int64_t *weights  = (int64_t *)malloc((size_t)seq_len * sizeof(int64_t));

    if (!H || !P || !XN || !Q || !K || !V || !ATTN_CAT || !TMP_D || !GATE_B || !UP_B || !Z_OUT || !scores || !weights) {
        fprintf(stderr, "[INFER FAIL] Memory allocation failed.\n");
        free(H); free(P); free(XN); free(Q); free(K); free(V); free(ATTN_CAT);
        free(TMP_D); free(GATE_B); free(UP_B); free(Z_OUT); free(scores); free(weights);
        return 0;
    }

    /* 1. Scaled Embedding Lookup + Batched PLE Projection */
    int32_t ple_norm_w[EG2_D_MODEL];
    if (!gtn_read_exact_vec(g.ple_proj_norm, arena_ptr, ple_norm_w, EG2_D_MODEL)) {
        fprintf(stderr, "[INFER FAIL] Failed to read ple_proj_norm.\n");
        free(H); free(P); free(XN); free(Q); free(K); free(V); free(ATTN_CAT);
        free(TMP_D); free(GATE_B); free(UP_B); free(Z_OUT); free(scores); free(weights);
        return 0;
    }

    for (uint32_t t = 0; t < seq_len; ++t) {
        int32_t *ht = H + (size_t)t * EG2_D_MODEL;
        if (!gtn_decode_row_q16(g.embed_tokens, arena_ptr, &sc, token_ids[t], ht)) {
            fprintf(stderr, "[INFER FAIL] Invalid token_id %u.\n", token_ids[t]);
            free(H); free(P); free(XN); free(Q); free(K); free(V); free(ATTN_CAT);
            free(TMP_D); free(GATE_B); free(UP_B); free(Z_OUT); free(scores); free(weights);
            return 0;
        }
        for (uint32_t d = 0; d < EG2_D_MODEL; ++d) {
            ht[d] = q16_mul(ht[d], GTN_EMBED_SCALE_Q16);
        }
    }

    /* Batched PLE: P[t, 0..12287] = W_ple @ H[t], scale by 1/sqrt(512), per-layer RMSNorm */
    gtn_locus_matvec_batch(g.ple_model_proj, arena_ptr, &sc, H, EG2_D_MODEL, seq_len,
                           P, EG2_N_LAYERS * EG2_D_MODEL);
    for (uint32_t t = 0; t < seq_len; ++t) {
        for (uint32_t l = 0; l < EG2_N_LAYERS; ++l) {
            int32_t *p_dst = P + ((size_t)t * EG2_N_LAYERS + (size_t)l) * EG2_D_MODEL;
            for (uint32_t d = 0; d < EG2_D_MODEL; ++d) {
                p_dst[d] = q16_mul(p_dst[d], GTN_INV_SQRT512_Q16);
            }
            rmsnorm_q16(p_dst, p_dst, EG2_D_MODEL, ple_norm_w);
        }
    }

    int32_t norm_tmp[EG2_D_MODEL];
    int32_t w_in_ln[EG2_D_MODEL];
    int32_t w_q_norm[EG2_HD_FULL];
    int32_t w_k_norm[EG2_HD_FULL];
    int32_t w_pa_ln[EG2_D_MODEL];
    int32_t w_pre_ff[EG2_D_MODEL];
    int32_t w_post_ff[EG2_D_MODEL];
    int32_t w_post_ple[EG2_D_MODEL];
    int32_t layer_scalar_q16 = GTN_Q16_ONE;

    /* 2. 24-Layer Bidirectional Encoder (Batched Weight Reuse) */
    for (uint32_t l = 0; l < EG2_N_LAYERS; ++l) {
        const Eg2LayerLoci *ll = &g.layers[l];
        int is_full = eg2_is_full_layer(l);
        uint32_t hd = is_full ? EG2_HD_FULL : EG2_HD_SLIDING;
        uint32_t n_kv = is_full ? EG2_NKV_FULL : EG2_NKV_SLIDING;
        uint32_t gqa_rep = EG2_N_Q_HEADS / n_kv;
        uint32_t q_dim = EG2_N_Q_HEADS * hd;
        uint32_t kv_dim = n_kv * hd;
        const uint64_t *inv_freq = is_full ? GTN_INV_FREQ_FULL_Q40 : GTN_INV_FREQ_SLIDING_Q40;

        gtn_read_exact_vec(ll->input_ln, arena_ptr, w_in_ln, EG2_D_MODEL);
        gtn_read_exact_vec(ll->q_norm, arena_ptr, w_q_norm, hd);
        gtn_read_exact_vec(ll->k_norm, arena_ptr, w_k_norm, hd);
        gtn_read_exact_vec(ll->post_attn_ln, arena_ptr, w_pa_ln, EG2_D_MODEL);
        gtn_read_exact_vec(ll->pre_ff_ln, arena_ptr, w_pre_ff, EG2_D_MODEL);
        gtn_read_exact_vec(ll->post_ff_ln, arena_ptr, w_post_ff, EG2_D_MODEL);
        gtn_read_exact_vec(ll->post_ple_ln, arena_ptr, w_post_ple, EG2_D_MODEL);
        gtn_read_exact_vec(ll->layer_scalar, arena_ptr, &layer_scalar_q16, 1U);

        /* Step 2a: input_layernorm + Batched Q, K, V projections + per-head RMSNorm + RoPE */
        for (uint32_t t = 0; t < seq_len; ++t) {
            rmsnorm_q16(H + (size_t)t * EG2_D_MODEL, XN + (size_t)t * EG2_D_MODEL, EG2_D_MODEL, w_in_ln);
        }
        gtn_locus_matvec_batch(ll->q_proj, arena_ptr, &sc, XN, EG2_D_MODEL, seq_len, Q, q_dim);
        gtn_locus_matvec_batch(ll->k_proj, arena_ptr, &sc, XN, EG2_D_MODEL, seq_len, K, kv_dim);
        gtn_locus_matvec_batch(ll->v_proj, arena_ptr, &sc, XN, EG2_D_MODEL, seq_len, V, kv_dim);

        for (uint32_t t = 0; t < seq_len; ++t) {
            int32_t *qt = Q + (size_t)t * q_dim;
            int32_t *kt = K + (size_t)t * kv_dim;
            int32_t *vt = V + (size_t)t * kv_dim;
            for (uint32_t h_idx = 0; h_idx < EG2_N_Q_HEADS; ++h_idx) {
                int32_t *qh = qt + (size_t)h_idx * hd;
                rmsnorm_q16(qh, qh, hd, w_q_norm);
                rope_head_q16(qh, hd, t, inv_freq);
            }
            for (uint32_t kv_idx = 0; kv_idx < n_kv; ++kv_idx) {
                int32_t *kh = kt + (size_t)kv_idx * hd;
                int32_t *vh = vt + (size_t)kv_idx * hd;
                rmsnorm_q16(kh, kh, hd, w_k_norm);
                rope_head_q16(kh, hd, t, inv_freq);
                rmsnorm_q16(vh, vh, hd, NULL); /* Parameter-free v_norm */
            }
        }

        /* Step 2b: Bidirectional GQA (scale = 1.0) */
        for (uint32_t i = 0; i < seq_len; ++i) {
            uint32_t j_start = 0U;
            uint32_t j_end = seq_len;
            if (!is_full) {
                if ((int64_t)i > (int64_t)EG2_SLIDING_WIN) j_start = i - (uint32_t)EG2_SLIDING_WIN;
                if (i + (uint32_t)EG2_SLIDING_WIN + 1U < seq_len) j_end = i + (uint32_t)EG2_SLIDING_WIN + 1U;
            }
            for (uint32_t h_idx = 0; h_idx < EG2_N_Q_HEADS; ++h_idx) {
                uint32_t kv_idx = h_idx / gqa_rep;
                const int32_t *qh = Q + ((size_t)i * EG2_N_Q_HEADS + h_idx) * hd;

                int64_t max_score = -9223372036854775807LL;
                for (uint32_t j = j_start; j < j_end; ++j) {
                    const int32_t *kh = K + ((size_t)j * n_kv + kv_idx) * hd;
                    int64_t dot = 0;
                    for (uint32_t d = 0; d < hd; ++d) dot += (int64_t)qh[d] * (int64_t)kh[d];
                    int64_t sc_q16 = asr64(dot + 32768LL, 16);
                    scores[j] = sc_q16;
                    if (sc_q16 > max_score) max_score = sc_q16;
                }

                int64_t sum_w = 0;
                for (uint32_t j = j_start; j < j_end; ++j) {
                    int64_t w = exp_neg_q16(scores[j] - max_score);
                    weights[j] = w;
                    sum_w += w;
                }
                if (sum_w <= 0) sum_w = 1;

                int32_t *attn_h = ATTN_CAT + ((size_t)i * EG2_N_Q_HEADS + h_idx) * hd;
                for (uint32_t d = 0; d < hd; ++d) {
                    int64_t num = 0;
                    for (uint32_t j = j_start; j < j_end; ++j) {
                        const int32_t *vh = V + ((size_t)j * n_kv + kv_idx) * hd;
                        num += weights[j] * (int64_t)vh[d];
                    }
                    attn_h[d] = (int32_t)div_round_nearest(num, sum_w);
                }
            }
        }

        /* Step 2c: Batched o_proj + post_attention_layernorm + residual */
        gtn_locus_matvec_batch(ll->o_proj, arena_ptr, &sc, ATTN_CAT, q_dim, seq_len, TMP_D, EG2_D_MODEL);
        for (uint32_t t = 0; t < seq_len; ++t) {
            int32_t *ht = H + (size_t)t * EG2_D_MODEL;
            rmsnorm_q16(TMP_D + (size_t)t * EG2_D_MODEL, norm_tmp, EG2_D_MODEL, w_pa_ln);
            for (uint32_t d = 0; d < EG2_D_MODEL; ++d) ht[d] += norm_tmp[d];
            rmsnorm_q16(ht, XN + (size_t)t * EG2_D_MODEL, EG2_D_MODEL, w_pre_ff);
        }

        /* Step 2d: Batched GeGLU FFN + post_feedforward_layernorm + residual */
        gtn_locus_matvec_batch(ll->gate_proj, arena_ptr, &sc, XN, EG2_D_MODEL, seq_len, GATE_B, EG2_D_FF);
        gtn_locus_matvec_batch(ll->up_proj, arena_ptr, &sc, XN, EG2_D_MODEL, seq_len, UP_B, EG2_D_FF);
        for (uint32_t t = 0; t < seq_len; ++t) {
            int32_t *gb = GATE_B + (size_t)t * EG2_D_FF;
            const int32_t *ub = UP_B + (size_t)t * EG2_D_FF;
            for (uint32_t d = 0; d < EG2_D_FF; ++d) {
                gb[d] = q16_mul(gelu_tanh_q16(gb[d]), ub[d]);
            }
        }
        gtn_locus_matvec_batch(ll->down_proj, arena_ptr, &sc, GATE_B, EG2_D_FF, seq_len, TMP_D, EG2_D_MODEL);
        for (uint32_t t = 0; t < seq_len; ++t) {
            int32_t *ht = H + (size_t)t * EG2_D_MODEL;
            rmsnorm_q16(TMP_D + (size_t)t * EG2_D_MODEL, norm_tmp, EG2_D_MODEL, w_post_ff);
            for (uint32_t d = 0; d < EG2_D_MODEL; ++d) ht[d] += norm_tmp[d];
        }

        /* Step 2e: Batched PLE block + post_per_layer_input_norm + residual + layer_scalar */
        gtn_locus_matvec_batch(ll->ple_gate, arena_ptr, &sc, H, EG2_D_MODEL, seq_len, XN, EG2_D_MODEL);
        for (uint32_t t = 0; t < seq_len; ++t) {
            int32_t *xg = XN + (size_t)t * EG2_D_MODEL;
            const int32_t *p_tl = P + ((size_t)t * EG2_N_LAYERS + (size_t)l) * EG2_D_MODEL;
            for (uint32_t d = 0; d < EG2_D_MODEL; ++d) {
                xg[d] = q16_mul(gelu_tanh_q16(xg[d]), p_tl[d]);
            }
        }
        gtn_locus_matvec_batch(ll->ple_proj, arena_ptr, &sc, XN, EG2_D_MODEL, seq_len, TMP_D, EG2_D_MODEL);
        for (uint32_t t = 0; t < seq_len; ++t) {
            int32_t *ht = H + (size_t)t * EG2_D_MODEL;
            rmsnorm_q16(TMP_D + (size_t)t * EG2_D_MODEL, norm_tmp, EG2_D_MODEL, w_post_ple);
            for (uint32_t d = 0; d < EG2_D_MODEL; ++d) {
                ht[d] = q16_mul(ht[d] + norm_tmp[d], layer_scalar_q16);
            }
        }
    }

    /* 3. Final Output (Theorem D+ Absorbed Norm + Embedding Projection) & Mean Pooling */
    int final_norm_absorbed = (g.final_norm->codec_id == CODEC_ABSORBED_DPLUS);
    int32_t w_final_norm[EG2_D_MODEL];
    if (!final_norm_absorbed) {
        gtn_read_exact_vec(g.final_norm, arena_ptr, w_final_norm, EG2_D_MODEL);
    }

    for (uint32_t t = 0; t < seq_len; ++t) {
        rmsnorm_q16(H + (size_t)t * EG2_D_MODEL, XN + (size_t)t * EG2_D_MODEL,
                    EG2_D_MODEL, final_norm_absorbed ? NULL : w_final_norm);
    }
    gtn_locus_matvec_batch(g.embed_proj, arena_ptr, &sc, XN, EG2_D_MODEL, seq_len, Z_OUT, EG2_D_OUT);

    int64_t pool_acc[EG2_D_OUT];
    memset(pool_acc, 0, sizeof(pool_acc));
    for (uint32_t t = 0; t < seq_len; ++t) {
        const int32_t *zt = Z_OUT + (size_t)t * EG2_D_OUT;
        for (uint32_t d = 0; d < EG2_D_OUT; ++d) pool_acc[d] += (int64_t)zt[d];
    }

    for (uint32_t d = 0; d < EG2_D_OUT; ++d) {
        out->pooled_raw_q16[d] = (int32_t)div_round_nearest(pool_acc[d], (int64_t)seq_len);
    }

    /* 4. MRL L2 Normalization across {128, 256, 512, 768} */
    l2_normalize_q16(out->pooled_raw_q16, out->mrl_128_q16, 128U);
    l2_normalize_q16(out->pooled_raw_q16, out->mrl_256_q16, 256U);
    l2_normalize_q16(out->pooled_raw_q16, out->mrl_512_q16, 512U);
    l2_normalize_q16(out->pooled_raw_q16, out->mrl_768_q16, 768U);

    out->elapsed_us = gtn_monotonic_us() - t0;

    free(H); free(P); free(XN); free(Q); free(K); free(V); free(ATTN_CAT);
    free(TMP_D); free(GATE_B); free(UP_B); free(Z_OUT); free(scores); free(weights);
    return 1;
}

#endif /* GTN_EG2_INFER_H */
