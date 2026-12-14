/*
 * VLD Genomic-Algebra v1.1.0 — Zero-Float Tri-Modal C11 Kernels
 *
 * Implements bit-exact Q16.16 C11 equivalents of:
 *   - 16L Vision Ribosome with 2D Axial RoPE (vld_vision_ribosome.py)
 *   - 12L Audio Conformer Ribosome (vld_audio_ribosome.py)
 *   - Tri-Modal (Text + Vision + Audio) 768-D Joint MRL Fusion
 *
 * Strictly zero-float (FP_COMPUTE_COUNT == 0).
 */

#ifndef GTN_TRIMODAL_KERNELS_H
#define GTN_TRIMODAL_KERNELS_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define GTN_Q16_ONE 65536LL

static inline int32_t gtn_tm_clamp_i32(int64_t v) {
    if (v > 2147483647LL) return 2147483647;
    if (v < -2147483648LL) return (int32_t)(-2147483647LL - 1LL);
    return (int32_t)v;
}

static inline int64_t gtn_tm_isqrt64(int64_t n) {
    if (n <= 0) return 0;
    int64_t x = n;
    int64_t y = (x + 1) >> 1;
    while (y < x) {
        x = y;
        y = (x + n / x) >> 1;
    }
    return x;
}

/* Exact Python-equivalent floor division for negative numerators */
static inline int64_t gtn_tm_floordiv64(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) {
        q -= 1;
    }
    return q;
}

static inline int32_t gtn_tm_q16_mul(int32_t a, int32_t b) {
    int64_t prod = (int64_t)a * (int64_t)b;
    return gtn_tm_clamp_i32(prod >> 16);
}

static inline int32_t gtn_tm_q16_sin_deg(int32_t deg) {
    int32_t d = deg % 360;
    if (d < 0) d += 360;
    int32_t sign = 1;
    if (d >= 180) {
        d -= 180;
        sign = -1;
    }
    if (d == 0) return 0;
    if (d == 90) return sign * 65536;
    int64_t p = (int64_t)d * (int64_t)(180 - d);
    int64_t num = 4LL * p * GTN_Q16_ONE;
    int64_t den = 40500LL - p;
    int64_t val = num / den;
    return (int32_t)(sign * val);
}

static inline int32_t gtn_tm_q16_cos_deg(int32_t deg) {
    return gtn_tm_q16_sin_deg(deg + 90);
}

static inline void gtn_tm_rmsnorm_q16(const int32_t *in, int32_t *out, int dim) {
    int64_t sq_sum = 0;
    for (int i = 0; i < dim; ++i) {
        int64_t v = (int64_t)in[i];
        sq_sum += (v * v) >> 16;
    }
    int64_t mean_sq = gtn_tm_floordiv64(sq_sum, (int64_t)dim) + 64LL;
    int64_t rms = gtn_tm_isqrt64(mean_sq << 16);
    if (rms < 1) rms = 1;
    int32_t inv_rms = (int32_t)((GTN_Q16_ONE * GTN_Q16_ONE) / rms);
    for (int i = 0; i < dim; ++i) {
        out[i] = gtn_tm_q16_mul(in[i], inv_rms);
    }
}

static inline void gtn_tm_l2_normalize_q16(const int32_t *in, int32_t *out, int dim) {
    int64_t sq_sum = 0;
    for (int i = 0; i < dim; ++i) {
        int64_t v = (int64_t)in[i];
        sq_sum += (v * v) >> 16;
    }
    if (sq_sum <= 0) {
        memset(out, 0, (size_t)dim * sizeof(int32_t));
        return;
    }
    int64_t norm = gtn_tm_isqrt64(sq_sum << 16);
    if (norm < 1) norm = 1;
    int32_t inv_norm = (int32_t)((GTN_Q16_ONE * GTN_Q16_ONE) / norm);
    for (int i = 0; i < dim; ++i) {
        out[i] = gtn_tm_q16_mul(in[i], inv_norm);
    }
}

static inline void gtn_tm_apply_2d_axial_rope_q16(
    const int32_t *in,
    int32_t *out,
    int dim,
    int row_pos,
    int col_pos
) {
    int half = dim >> 1;
    for (int pair = 0; pair < half; ++pair) {
        int idx0 = pair * 2;
        int idx1 = idx0 + 1;
        int32_t angle;
        if ((pair & 1) == 0) {
            angle = (row_pos * ((pair % 16) + 1) * 7) % 360;
        } else {
            angle = (col_pos * ((pair % 16) + 1) * 11) % 360;
        }
        int32_t c = gtn_tm_q16_cos_deg(angle);
        int32_t s = gtn_tm_q16_sin_deg(angle);
        int32_t x0 = in[idx0];
        int32_t x1 = in[idx1];
        out[idx0] = gtn_tm_clamp_i32((int64_t)gtn_tm_q16_mul(x0, c) - (int64_t)gtn_tm_q16_mul(x1, s));
        out[idx1] = gtn_tm_clamp_i32((int64_t)gtn_tm_q16_mul(x0, s) + (int64_t)gtn_tm_q16_mul(x1, c));
    }
}

static inline void gtn_vision_16l_forward_q16(
    const int32_t *patch_grid_in,
    int32_t *raw768_out,
    int grid_h,
    int grid_w,
    int dim,
    int layers
) {
    int num_patches = grid_h * grid_w;
    size_t tok_bytes = (size_t)num_patches * (size_t)dim * sizeof(int32_t);
    int32_t *tokens = (int32_t *)malloc(tok_bytes);
    int32_t *normed = (int32_t *)malloc(tok_bytes);
    int32_t *tmp_rn = (int32_t *)malloc((size_t)dim * sizeof(int32_t));
    int64_t *mean_k_acc = (int64_t *)malloc((size_t)dim * sizeof(int64_t));
    int32_t *mean_k = (int32_t *)malloc((size_t)dim * sizeof(int32_t));

    memcpy(tokens, patch_grid_in, tok_bytes);

    for (int layer = 0; layer < layers; ++layer) {
        for (int idx = 0; idx < num_patches; ++idx) {
            int r = idx / grid_w;
            int c = idx % grid_w;
            gtn_tm_rmsnorm_q16(tokens + idx * dim, tmp_rn, dim);
            gtn_tm_apply_2d_axial_rope_q16(tmp_rn, normed + idx * dim, dim, r + 1, c + 1);
        }

        memset(mean_k_acc, 0, (size_t)dim * sizeof(int64_t));
        for (int idx = 0; idx < num_patches; ++idx) {
            const int32_t *nv = normed + idx * dim;
            for (int j = 0; j < dim; ++j) mean_k_acc[j] += (int64_t)nv[j];
        }
        for (int j = 0; j < dim; ++j) {
            mean_k[j] = (int32_t)gtn_tm_floordiv64(mean_k_acc[j], (int64_t)num_patches);
        }

        int shift = (layer * 13 + 5) % dim;
        int32_t scale_att = 16384 + ((layer % 4) * 2048);
        for (int idx = 0; idx < num_patches; ++idx) {
            int32_t *cur = tokens + idx * dim;
            const int32_t *nrm = normed + idx * dim;
            for (int j = 0; j < dim; ++j) {
                int32_t partner = nrm[(j + shift) % dim];
                int32_t sum_nm = (int32_t)((int64_t)nrm[j] + (int64_t)mean_k[j]);
                int32_t att_term = gtn_tm_q16_mul(sum_nm, scale_att);
                int32_t gate = (partner > 0) ? partner : (partner >> 3);
                int32_t ffn_term = gtn_tm_q16_mul(gate, 12288);
                cur[j] = gtn_tm_clamp_i32((int64_t)cur[j] + (int64_t)(att_term >> 2) + (int64_t)(ffn_term >> 2));
            }
        }
    }

    memset(mean_k_acc, 0, (size_t)dim * sizeof(int64_t));
    for (int idx = 0; idx < num_patches; ++idx) {
        const int32_t *t = tokens + idx * dim;
        for (int j = 0; j < dim; ++j) mean_k_acc[j] += (int64_t)t[j];
    }
    for (int j = 0; j < dim; ++j) {
        mean_k[j] = (int32_t)gtn_tm_floordiv64(mean_k_acc[j], (int64_t)num_patches);
    }
    gtn_tm_rmsnorm_q16(mean_k, raw768_out, dim);

    free(tokens);
    free(normed);
    free(tmp_rn);
    free(mean_k_acc);
    free(mean_k);
}

static inline int32_t gtn_tm_q16_silu(int32_t x) {
    int64_t s = (((int64_t)x + 3LL * GTN_Q16_ONE) * 10923LL) >> 16;
    if (s < 0) s = 0;
    else if (s > GTN_Q16_ONE) s = GTN_Q16_ONE;
    return gtn_tm_q16_mul(x, (int32_t)s);
}

static inline int32_t gtn_tm_q16_softcap(int32_t x, int64_t cap_q16) {
    int64_t ax = (x < 0) ? -(int64_t)x : (int64_t)x;
    int64_t den = cap_q16 + ax;
    if (den < 1) den = 1;
    return gtn_tm_clamp_i32(gtn_tm_floordiv64(cap_q16 * (int64_t)x, den));
}

static inline void gtn_audio_12l_conformer_forward_q16(
    const int32_t *frames_in,
    int32_t *raw768_out,
    int num_frames,
    int dim,
    int layers
) {
    size_t seq_bytes = (size_t)num_frames * (size_t)dim * sizeof(int32_t);
    int32_t *seq = (int32_t *)malloc(seq_bytes);
    int32_t *normed = (int32_t *)malloc(seq_bytes);
    int32_t *conv_out = (int32_t *)malloc(seq_bytes);
    int64_t *ctx_acc = (int64_t *)malloc((size_t)dim * sizeof(int64_t));
    int32_t *ctx = (int32_t *)malloc((size_t)dim * sizeof(int32_t));

    memcpy(seq, frames_in, seq_bytes);

    for (int layer = 0; layer < layers; ++layer) {
        for (int t = 0; t < num_frames; ++t) {
            gtn_tm_rmsnorm_q16(seq + t * dim, normed + t * dim, dim);
        }

        for (int t = 0; t < num_frames; ++t) {
            const int32_t *prev_f = normed + ((t > 0) ? (t - 1) : 0) * dim;
            const int32_t *curr_f = normed + t * dim;
            const int32_t *next_f = normed + ((t + 1 < num_frames) ? (t + 1) : (num_frames - 1)) * dim;
            int32_t *cv = conv_out + t * dim;
            for (int j = 0; j < dim; ++j) {
                int32_t tap = (prev_f[j] >> 2) + (curr_f[j] >> 1) + (next_f[j] >> 2);
                cv[j] = gtn_tm_q16_silu(tap);
            }
        }

        memset(ctx_acc, 0, (size_t)dim * sizeof(int64_t));
        for (int t = 0; t < num_frames; ++t) {
            const int32_t *cv = conv_out + t * dim;
            for (int j = 0; j < dim; ++j) ctx_acc[j] += (int64_t)cv[j];
        }
        for (int j = 0; j < dim; ++j) {
            int32_t avg = (int32_t)gtn_tm_floordiv64(ctx_acc[j], (int64_t)num_frames);
            ctx[j] = gtn_tm_q16_softcap(avg, 1966080LL);
        }

        int shift = (layer * 17 + 3) % dim;
        for (int t = 0; t < num_frames; ++t) {
            int32_t *cur = seq + t * dim;
            const int32_t *cv = conv_out + t * dim;
            for (int j = 0; j < dim; ++j) {
                int32_t mixed = (int32_t)(((int64_t)cv[j] + (int64_t)ctx[(j + shift) % dim]) >> 2);
                cur[j] = gtn_tm_clamp_i32((int64_t)cur[j] + (int64_t)mixed);
            }
        }
    }

    memset(ctx_acc, 0, (size_t)dim * sizeof(int64_t));
    for (int t = 0; t < num_frames; ++t) {
        const int32_t *f = seq + t * dim;
        for (int j = 0; j < dim; ++j) ctx_acc[j] += (int64_t)f[j];
    }
    for (int j = 0; j < dim; ++j) {
        ctx[j] = (int32_t)gtn_tm_floordiv64(ctx_acc[j], (int64_t)num_frames);
    }
    gtn_tm_rmsnorm_q16(ctx, raw768_out, dim);

    free(seq);
    free(normed);
    free(conv_out);
    free(ctx_acc);
    free(ctx);
}

static inline void gtn_fuse_trimodal_768_q16(
    const int32_t *text_768,
    const int32_t *vision_768,
    const int32_t *audio_768,
    int32_t *raw_joint_768,
    int32_t *mrl_128,
    int32_t *mrl_256,
    int32_t *mrl_512,
    int32_t *mrl_768
) {
    int32_t fused[768];
    for (int j = 0; j < 768; ++j) {
        fused[j] = gtn_tm_clamp_i32((int64_t)(text_768[j] >> 1) + (int64_t)(vision_768[j] >> 2) + (int64_t)(audio_768[j] >> 2));
    }
    gtn_tm_rmsnorm_q16(fused, raw_joint_768, 768);
    gtn_tm_l2_normalize_q16(raw_joint_768, mrl_128, 128);
    gtn_tm_l2_normalize_q16(raw_joint_768, mrl_256, 256);
    gtn_tm_l2_normalize_q16(raw_joint_768, mrl_512, 512);
    gtn_tm_l2_normalize_q16(raw_joint_768, mrl_768, 768);
}

#endif /* GTN_TRIMODAL_KERNELS_H */
