#ifndef VLD_PIPELINE_H
#define VLD_PIPELINE_H

#include "vld_common.h"

/* Kernel-specific functions implemented by A, B, or C */
static void kernel_fwht256(int32_t *x);
static void kernel_trit5_gemv(const trit5_mat_t *w, const int32_t *x, int32_t *y, int shift);
static void kernel_q4_g32_gemv(const q4_mat_t *w, const int32_t *x, int32_t *y, int shift);

static void run_eg2_sequence(
    const eg2_model_t *m,
    const int32_t *in_seq, /* [EG2_SEQ_LEN * EG2_D_MODEL] */
    int32_t *out_seq       /* [EG2_SEQ_LEN * EG2_D_OUT] */
) {
    static int32_t h[EG2_SEQ_LEN * EG2_D_MODEL];
    static int32_t x_fwht[EG2_SEQ_LEN * EG2_D_MODEL];
    static int32_t Q[EG2_SEQ_LEN * EG2_D_MODEL];
    static int32_t K[EG2_SEQ_LEN * EG2_HEAD_DIM];
    static int32_t V[EG2_SEQ_LEN * EG2_HEAD_DIM];
    static int32_t attn_out[EG2_SEQ_LEN * EG2_D_MODEL];
    static int32_t tmp_d[EG2_D_MODEL];
    static int32_t ffn_gate[EG2_D_FF];
    static int32_t ffn_up[EG2_D_FF];
    static int32_t ffn_mid[EG2_D_FF];
    static int32_t k_z[EG2_KOOPMAN_RANK];

    memcpy(h, in_seq, sizeof(h));

    for (int l = 0; l < EG2_N_ACTIVE; l++) {
        const eg2_layer_t *L = &m->layers[l];

        for (int t = 0; t < EG2_SEQ_LEN; t++) {
            int32_t *xf = x_fwht + t * EG2_D_MODEL;
            memcpy(xf, h + t * EG2_D_MODEL, EG2_D_MODEL * sizeof(int32_t));
            kernel_fwht256(xf);
            kernel_fwht256(xf + 256);

            kernel_q4_g32_gemv(&L->wq, xf, Q + t * EG2_D_MODEL, 8);
            kernel_q4_g32_gemv(&L->wk, xf, K + t * EG2_HEAD_DIM, 8);
            kernel_q4_g32_gemv(&L->wv, xf, V + t * EG2_HEAD_DIM, 8);
        }

        canonical_online_softmax_attn(Q, K, V, attn_out);

        for (int t = 0; t < EG2_SEQ_LEN; t++) {
            int32_t *ht = h + t * EG2_D_MODEL;
            kernel_q4_g32_gemv(&L->wo, attn_out + t * EG2_D_MODEL, tmp_d, 8);
            for (int i = 0; i < EG2_D_MODEL; i++) {
                ht[i] = vld_clamp32(ht[i] + tmp_d[i], -4096, 4096);
            }

            int32_t *xf = x_fwht + t * EG2_D_MODEL;
            memcpy(xf, ht, EG2_D_MODEL * sizeof(int32_t));
            kernel_fwht256(xf);
            kernel_fwht256(xf + 256);

            kernel_trit5_gemv(&L->wgate, xf, ffn_gate, 6);
            kernel_trit5_gemv(&L->wup,   xf, ffn_up,   6);
            for (int i = 0; i < EG2_D_FF; i++) {
                if (ffn_gate[i] > 0) {
                    int32_t prod = (ffn_gate[i] * ffn_up[i]) >> 12;
                    ffn_mid[i] = vld_clamp32(prod, -4096, 4096);
                } else {
                    ffn_mid[i] = 0;
                }
            }
            kernel_trit5_gemv(&L->wdown, ffn_mid, tmp_d, 7);
            for (int i = 0; i < EG2_D_MODEL; i++) {
                ht[i] = vld_clamp32(ht[i] + tmp_d[i], -4096, 4096);
            }
        }

        /* Koopman DMD jumps after active_idx 0, 2, 4 (skipping 1..6, 9..14, 17..22) */
        if (l == 0 || l == 2 || l == 4) {
            int j_idx = l / 2;
            const eg2_koopman_t *J = &m->jumps[j_idx];
            for (int t = 0; t < EG2_SEQ_LEN; t++) {
                int32_t *ht = h + t * EG2_D_MODEL;
                kernel_q4_g32_gemv(&J->v_proj, ht, k_z, 8);
                kernel_q4_g32_gemv(&J->u_proj, k_z, tmp_d, 8);
                for (int i = 0; i < EG2_D_MODEL; i++) {
                    ht[i] = vld_clamp32(ht[i] + tmp_d[i], -4096, 4096);
                }
            }
        }
    }

    /* Theorem D+ Projection -> 768-dim Q15 unit-sphere Matryoshka embedding */
    for (int t = 0; t < EG2_SEQ_LEN; t++) {
        int32_t *ot = out_seq + t * EG2_D_OUT;
        kernel_q4_g32_gemv(&m->proj_dplus, h + t * EG2_D_MODEL, ot, 8);
        theorem_d_plus_norm_q15(ot, EG2_D_OUT);
    }
}

/* 5-way Core Kernel Parity Test: FWHT-256 + 64x256 5-trit/byte Ternary GEMV */
static void run_core_parity_test(char out_hex[65]) {
    vld_rng_t rng = { 0xCAFEBABEU };
    int32_t x[256];
    int32_t y[64];
    for (int i = 0; i < 256; i++) {
        x[i] = (int32_t)(vld_rng_next(&rng) & 1023U) - 512;
    }
    trit5_mat_t w;
    alloc_and_fill_trit5(&w, 64, 256, &rng);

    kernel_fwht256(x);
    kernel_trit5_gemv(&w, x, y, 4);
    vld_sha256_int32(y, 64, out_hex);
    free(w.packed);
}

static int vld_driver_main(const char *kernel_name, int argc, char **argv) {
    int n_iters = 4;
    if (argc > 1) {
        n_iters = atoi(argv[1]);
        if (n_iters < 1) n_iters = 1;
    }

    eg2_model_t model;
    eg2_model_init(&model, 0x20261213U);

    int32_t in_seq[EG2_SEQ_LEN * EG2_D_MODEL];
    int32_t out_seq[EG2_SEQ_LEN * EG2_D_OUT];
    eg2_generate_inputs(in_seq, EG2_SEQ_LEN, 0x1337C0DEU);

    /* Core parity test (matches WASM Kernel E) */
    char core_sha[65];
    run_core_parity_test(core_sha);

    /* Warmup + parity run */
    run_eg2_sequence(&model, in_seq, out_seq);
    char full_sha[65];
    vld_sha256_int32(out_seq, EG2_SEQ_LEN * EG2_D_OUT, full_sha);

    /* Timed benchmark runs (strictly integer nanoseconds, zero floats) */
    uint64_t t0 = vld_now_ns();
    for (int it = 0; it < n_iters; it++) {
        run_eg2_sequence(&model, in_seq, out_seq);
    }
    uint64_t t1 = vld_now_ns();
    uint64_t elapsed_ns = t1 - t0;
    uint64_t total_tokens = (uint64_t)n_iters * (uint64_t)EG2_SEQ_LEN;
    uint64_t total_ops = total_tokens * EG2_OPS_PER_TOKEN;

    /* Emit JSON line using strictly integer formatters (0 float calls in binary) */
    printf("{\"kernel\":\"%s\",\"iters\":%d,\"total_tokens\":%llu,\"total_ops\":%llu,"
           "\"elapsed_ns\":%llu,\"full_sha256\":\"%s\",\"core_sha256\":\"%s\","
           "\"sample_out\":[%d,%d,%d,%d]}\n",
           kernel_name, n_iters,
           (unsigned long long)total_tokens,
           (unsigned long long)total_ops,
           (unsigned long long)elapsed_ns,
           full_sha, core_sha,
           out_seq[0], out_seq[1], out_seq[2], out_seq[3]);
    return 0;
}

#endif /* VLD_PIPELINE_H */
