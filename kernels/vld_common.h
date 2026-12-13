#define _POSIX_C_SOURCE 199309L
#ifndef VLD_COMMON_H
#define VLD_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

/* ============================================================================
 * VLD Genomic-Algebra Wave 2 — EG2-Geometry Constants (100% Zero-Float)
 * ============================================================================ */
#define EG2_D_MODEL       512
#define EG2_D_FF          2048
#define EG2_N_HEADS       4
#define EG2_N_KV_HEADS    1
#define EG2_HEAD_DIM      128
#define EG2_N_LAYERS_ORIG 24
#define EG2_N_ACTIVE      6
#define EG2_N_KOOPMAN     3
#define EG2_KOOPMAN_RANK  64
#define EG2_D_OUT         768
#define EG2_SEQ_LEN       8

/* 5 trits packed per byte (3^5 = 243 <= 256) */
#define TRIT5_BYTES(K) (((K) + 4) / 5)
#define EG2_D_MODEL_T5    TRIT5_BYTES(EG2_D_MODEL)  /* 103 bytes */
#define EG2_D_FF_T5       TRIT5_BYTES(EG2_D_FF)     /* 410 bytes */

/* Q4_G32: 32 weights per group -> 16 packed bytes + 1 int16_t scale */
#define Q4_GROUP_SIZE     32
#define Q4_PACKED_BYTES(K) ((K) / 2)
#define Q4_NUM_GROUPS(K)   ((K) / Q4_GROUP_SIZE)

/* Active layers out of 24: [0, 7, 8, 15, 16, 23] */
/* Koopman jumps after active_idx 0 (skip 1..6), 2 (skip 9..14), 4 (skip 17..22) */
static const int EG2_ACTIVE_LAYERS[EG2_N_ACTIVE] = {0, 7, 8, 15, 16, 23};

/* Exact integer ops per token:
 * Per active layer (x6):
 *   FWHT-256 x 2 blocks: 2 * 256 * 8 = 4,096 butterfly pairs (8,192 adds/subs)
 *   Q4_G32 Attn Q,K,V,O: (512*512 + 128*512 + 128*512 + 512*512) = 655,360 MACs
 *   Online Softmax Attn: 4 * 8 * 128 * 2 = 8,192 ops
 *   5-trit/byte FFN Gate,Up,Down: 3 * (2048 * 512) = 3,145,728 ops
 *   Layer subtotal = 3,817,472 ops
 *   6 Active layers = 22,904,832 ops
 * 3 Koopman jumps (low-rank DMD rank-64: 2 * 64 * 512 = 65,536 each): 196,608 ops
 * Theorem D+ Projection (768 * 512 + norm): 393,216 + 768 = 393,984 ops
 * Total = 23,495,424 integer ops / token (matches Wave 1 ~23.67M ops/token)
 */
#define EG2_OPS_PER_TOKEN 23495424ULL

/* ============================================================================
 * Deterministic 32-bit PRNG (exact match with JS Int32Array / bitwise ops)
 * ============================================================================ */
typedef struct {
    uint32_t state;
} vld_rng_t;

static inline uint32_t vld_rng_next(vld_rng_t *r) {
    uint32_t x = r->state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    r->state = x;
    return x;
}

static inline int32_t vld_clamp32(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

/* Exact truncating integer square root (bit-exact with JS) */
static inline int32_t vld_isqrt32(uint32_t n) {
    uint32_t op = n;
    uint32_t res = 0;
    uint32_t one = 1U << 30;
    while (one > op) one >>= 2;
    while (one != 0) {
        if (op >= res + one) {
            op -= res + one;
            res = (res >> 1) + one;
        } else {
            res >>= 1;
        }
        one >>= 2;
    }
    return (int32_t)res;
}

/* Exact integer truncating division (zero-float in JS too) */
static inline int32_t vld_idiv32(int32_t num, int32_t den) {
    if (den == 0) return 0;
    return num / den;
}

/* 256-entry integer Q12 exp LUT: round(4095 * exp(-i / 32.0)) for i in [0..255] */
static const int32_t VLD_EXP_LUT_Q12[256] = {
    4095, 3969, 3847, 3729, 3614, 3503, 3395, 3291,
    3190, 3091, 2996, 2904, 2815, 2728, 2644, 2563,
    2484, 2408, 2334, 2262, 2192, 2125, 2059, 1996,
    1935, 1875, 1817, 1762, 1707, 1655, 1604, 1555,
    1507, 1460, 1415, 1372, 1330, 1289, 1249, 1211,
    1173, 1137, 1102, 1068, 1036, 1004,  973,  943,
     914,  886,  859,  832,  807,  782,  758,  734,
     712,  690,  669,  648,  628,  609,  590,  572,
     554,  537,  521,  505,  489,  474,  460,  445,
     432,  418,  406,  393,  381,  369,  358,  347,
     336,  326,  316,  306,  297,  288,  279,  270,
     262,  254,  246,  238,  231,  224,  217,  210,
     204,  198,  192,  186,  180,  174,  169,  164,
     159,  154,  149,  145,  140,  136,  132,  128,
     124,  120,  116,  113,  109,  106,  103,   99,
      96,   93,   90,   88,   85,   82,   80,   77,
      75,   73,   70,   68,   66,   64,   62,   60,
      58,   57,   55,   53,   52,   50,   48,   47,
      45,   44,   43,   41,   40,   39,   38,   37,
      35,   34,   33,   32,   31,   30,   29,   28,
      28,   27,   26,   25,   24,   24,   23,   22,
      21,   21,   20,   20,   19,   18,   18,   17,
      17,   16,   16,   15,   15,   14,   14,   13,
      13,   13,   12,   12,   12,   11,   11,   10,
      10,   10,   10,    9,    9,    9,    8,    8,
       8,    8,    7,    7,    7,    7,    7,    6,
       6,    6,    6,    6,    5,    5,    5,    5,
       5,    5,    5,    4,    4,    4,    4,    4,
       4,    4,    4,    3,    3,    3,    3,    3,
       3,    3,    3,    3,    3,    3,    2,    2,
       2,    2,    2,    2,    2,    2,    2,    2,
       2,    2,    2,    2,    2,    2,    1,    1
};

/* ============================================================================
 * 5-Trit/Byte LUT (256 entries x 8 bytes, first 5 bytes hold trits in {-1,0,+1})
 * ============================================================================ */
static int8_t VLD_TRIT5_LUT[256][8];
static int vld_lut_inited = 0;

static void vld_init_trit5_lut(void) {
    if (vld_lut_inited) return;
    for (int b = 0; b < 256; b++) {
        int v = (b < 243) ? b : 0;
        for (int j = 0; j < 5; j++) {
            int rem = v % 3;
            v /= 3;
            VLD_TRIT5_LUT[b][j] = (int8_t)(rem - 1);
        }
        VLD_TRIT5_LUT[b][5] = 0;
        VLD_TRIT5_LUT[b][6] = 0;
        VLD_TRIT5_LUT[b][7] = 0;
    }
    vld_lut_inited = 1;
}

/* ============================================================================
 * Model Weight Structures (24-layer EG2 Geometry)
 * ============================================================================ */
typedef struct {
    int rows;
    int cols;
    uint8_t *packed;   /* rows * (cols / 2) bytes */
    int16_t *scales;   /* rows * (cols / 32) int16 scales */
} q4_mat_t;

typedef struct {
    int rows;
    int cols;
    int stride_bytes;  /* TRIT5_BYTES(cols) */
    uint8_t *packed;   /* rows * stride_bytes */
} trit5_mat_t;

typedef struct {
    q4_mat_t wq;       /* 512 x 512 */
    q4_mat_t wk;       /* 128 x 512 */
    q4_mat_t wv;       /* 128 x 512 */
    q4_mat_t wo;       /* 512 x 512 */
    trit5_mat_t wgate; /* 2048 x 512 */
    trit5_mat_t wup;   /* 2048 x 512 */
    trit5_mat_t wdown; /* 512 x 2048 */
} eg2_layer_t;

typedef struct {
    q4_mat_t v_proj;   /* 64 x 512 */
    q4_mat_t u_proj;   /* 512 x 64 */
} eg2_koopman_t;

typedef struct {
    eg2_layer_t layers[EG2_N_ACTIVE];
    eg2_koopman_t jumps[EG2_N_KOOPMAN];
    q4_mat_t proj_dplus; /* 768 x 512 */
} eg2_model_t;

static void alloc_and_fill_q4(q4_mat_t *m, int rows, int cols, vld_rng_t *rng) {
    m->rows = rows;
    m->cols = cols;
    size_t nbytes = (size_t)rows * (size_t)(cols / 2);
    size_t ngroups = (size_t)rows * (size_t)(cols / Q4_GROUP_SIZE);
    m->packed = (uint8_t *)malloc(nbytes);
    m->scales = (int16_t *)malloc(ngroups * sizeof(int16_t));
    for (size_t i = 0; i < nbytes; i++) {
        m->packed[i] = (uint8_t)(vld_rng_next(rng) & 0xFFU);
    }
    for (size_t i = 0; i < ngroups; i++) {
        /* small signed scale in [-16, 15] excluding 0 -> shiftable safely */
        int32_t s = (int32_t)(vld_rng_next(rng) & 31U) - 16;
        if (s == 0) s = 1;
        m->scales[i] = (int16_t)s;
    }
}

static void alloc_and_fill_trit5(trit5_mat_t *m, int rows, int cols, vld_rng_t *rng) {
    m->rows = rows;
    m->cols = cols;
    m->stride_bytes = TRIT5_BYTES(cols);
    size_t nbytes = (size_t)rows * (size_t)m->stride_bytes;
    m->packed = (uint8_t *)malloc(nbytes);
    for (size_t i = 0; i < nbytes; i++) {
        /* Value in [0, 242] using integer modulo */
        m->packed[i] = (uint8_t)(vld_rng_next(rng) % 243U);
    }
}

static void eg2_model_init(eg2_model_t *model, uint32_t seed) {
    vld_init_trit5_lut();
    vld_rng_t rng = { seed };
    for (int l = 0; l < EG2_N_ACTIVE; l++) {
        alloc_and_fill_q4(&model->layers[l].wq, EG2_D_MODEL, EG2_D_MODEL, &rng);
        alloc_and_fill_q4(&model->layers[l].wk, EG2_N_KV_HEADS * EG2_HEAD_DIM, EG2_D_MODEL, &rng);
        alloc_and_fill_q4(&model->layers[l].wv, EG2_N_KV_HEADS * EG2_HEAD_DIM, EG2_D_MODEL, &rng);
        alloc_and_fill_q4(&model->layers[l].wo, EG2_D_MODEL, EG2_D_MODEL, &rng);
        alloc_and_fill_trit5(&model->layers[l].wgate, EG2_D_FF, EG2_D_MODEL, &rng);
        alloc_and_fill_trit5(&model->layers[l].wup,   EG2_D_FF, EG2_D_MODEL, &rng);
        alloc_and_fill_trit5(&model->layers[l].wdown, EG2_D_MODEL, EG2_D_FF, &rng);
    }
    for (int j = 0; j < EG2_N_KOOPMAN; j++) {
        alloc_and_fill_q4(&model->jumps[j].v_proj, EG2_KOOPMAN_RANK, EG2_D_MODEL, &rng);
        alloc_and_fill_q4(&model->jumps[j].u_proj, EG2_D_MODEL, EG2_KOOPMAN_RANK, &rng);
    }
    alloc_and_fill_q4(&model->proj_dplus, EG2_D_OUT, EG2_D_MODEL, &rng);
}

static void eg2_generate_inputs(int32_t *inputs, int n_tokens, uint32_t seed) {
    vld_rng_t rng = { seed };
    for (int i = 0; i < n_tokens * EG2_D_MODEL; i++) {
        inputs[i] = (int32_t)(vld_rng_next(&rng) & 1023U) - 512;
    }
}

/* ============================================================================
 * Pure-C11 Zero-Float SHA-256
 * ============================================================================ */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} vld_sha256_ctx_t;

static const uint32_t SHA256_K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static inline uint32_t sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(vld_sha256_ctx_t *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; i++) {
        m[i] = ((uint32_t)data[i*4] << 24) | ((uint32_t)data[i*4+1] << 16) |
               ((uint32_t)data[i*4+2] << 8) | ((uint32_t)data[i*4+3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sha_rotr(m[i-15], 7) ^ sha_rotr(m[i-15], 18) ^ (m[i-15] >> 3);
        uint32_t s1 = sha_rotr(m[i-2], 17) ^ sha_rotr(m[i-2], 19) ^ (m[i-2] >> 10);
        m[i] = m[i-16] + s0 + m[i-7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void vld_sha256_bytes(const uint8_t *buf, size_t len, char out_hex[65]) {
    vld_sha256_ctx_t ctx;
    ctx.datalen = 0;
    ctx.bitlen = 0;
    ctx.state[0] = 0x6a09e667; ctx.state[1] = 0xbb67ae85;
    ctx.state[2] = 0x3c6ef372; ctx.state[3] = 0xa54ff53a;
    ctx.state[4] = 0x510e527f; ctx.state[5] = 0x9b05688c;
    ctx.state[6] = 0x1f83d9ab; ctx.state[7] = 0x5be0cd19;

    for (size_t i = 0; i < len; i++) {
        ctx.data[ctx.datalen++] = buf[i];
        if (ctx.datalen == 64) {
            sha256_transform(&ctx, ctx.data);
            ctx.bitlen += 512;
            ctx.datalen = 0;
        }
    }
    size_t i = ctx.datalen;
    ctx.data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx.data[i++] = 0;
        sha256_transform(&ctx, ctx.data);
        i = 0;
    }
    while (i < 56) ctx.data[i++] = 0;
    ctx.bitlen += (uint64_t)ctx.datalen * 8ULL;
    for (int j = 0; j < 8; j++) {
        ctx.data[63 - j] = (uint8_t)((ctx.bitlen >> (j * 8)) & 0xFFU);
    }
    sha256_transform(&ctx, ctx.data);

    static const char hex[] = "0123456789abcdef";
    for (int w = 0; w < 8; w++) {
        for (int b = 0; b < 4; b++) {
            uint8_t v = (uint8_t)((ctx.state[w] >> (24 - b * 8)) & 0xFFU);
            out_hex[(w * 4 + b) * 2]     = hex[v >> 4];
            out_hex[(w * 4 + b) * 2 + 1] = hex[v & 15];
        }
    }
    out_hex[64] = '\0';
}

/* Hash an int32_t array in little-endian byte order (exact cross-substrate match) */
static void vld_sha256_int32(const int32_t *arr, size_t count, char out_hex[65]) {
    uint8_t *tmp = (uint8_t *)malloc(count * 4);
    for (size_t i = 0; i < count; i++) {
        uint32_t u = (uint32_t)arr[i];
        tmp[i * 4 + 0] = (uint8_t)(u & 0xFFU);
        tmp[i * 4 + 1] = (uint8_t)((u >> 8) & 0xFFU);
        tmp[i * 4 + 2] = (uint8_t)((u >> 16) & 0xFFU);
        tmp[i * 4 + 3] = (uint8_t)((u >> 24) & 0xFFU);
    }
    vld_sha256_bytes(tmp, count * 4, out_hex);
    free(tmp);
}

static inline uint64_t vld_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* ============================================================================
 * Shared Canonical Online-Softmax Tree Attention & Theorem D+ Projection
 * ============================================================================ */
static void canonical_online_softmax_attn(
    const int32_t *Q, /* [SEQ_LEN * D_MODEL] */
    const int32_t *K, /* [SEQ_LEN * HEAD_DIM] (GQA 4:1 -> 1 KV head) */
    const int32_t *V, /* [SEQ_LEN * HEAD_DIM] */
    int32_t *Out      /* [SEQ_LEN * D_MODEL] */
) {
    for (int t = 0; t < EG2_SEQ_LEN; t++) {
        for (int h = 0; h < EG2_N_HEADS; h++) {
            const int32_t *qh = Q + t * EG2_D_MODEL + h * EG2_HEAD_DIM;
            int32_t scores[EG2_SEQ_LEN];
            int32_t max_s = -2147483647;
            for (int s = 0; s <= t; s++) {
                const int32_t *ks = K + s * EG2_HEAD_DIM;
                int32_t dot = 0;
                for (int d = 0; d < EG2_HEAD_DIM; d++) {
                    dot += qh[d] * ks[d];
                }
                /* Scale down to integer LUT range */
                int32_t sc = dot >> 11;
                scores[s] = sc;
                if (sc > max_s) max_s = sc;
            }
            int32_t w[EG2_SEQ_LEN];
            for (int s = 0; s < EG2_SEQ_LEN; s++) w[s] = 0;
            for (int s = 0; s <= t; s++) {
                int32_t diff = max_s - scores[s];
                if (diff < 0) diff = 0;
                if (diff > 255) diff = 255;
                w[s] = VLD_EXP_LUT_Q12[diff];
            }
            /* Canonical pairwise tree reduction for denominator (SEQ_LEN=8) */
            int32_t p0 = w[0] + w[1];
            int32_t p1 = w[2] + w[3];
            int32_t p2 = w[4] + w[5];
            int32_t p3 = w[6] + w[7];
            int32_t denom = (p0 + p1) + (p2 + p3);
            if (denom <= 0) denom = 1;

            int32_t *oh = Out + t * EG2_D_MODEL + h * EG2_HEAD_DIM;
            for (int d = 0; d < EG2_HEAD_DIM; d++) {
                int32_t v0 = w[0] * V[0 * EG2_HEAD_DIM + d] + w[1] * V[1 * EG2_HEAD_DIM + d];
                int32_t v1 = w[2] * V[2 * EG2_HEAD_DIM + d] + w[3] * V[3 * EG2_HEAD_DIM + d];
                int32_t v2 = w[4] * V[4 * EG2_HEAD_DIM + d] + w[5] * V[5 * EG2_HEAD_DIM + d];
                int32_t v3 = w[6] * V[6 * EG2_HEAD_DIM + d] + w[7] * V[7 * EG2_HEAD_DIM + d];
                int32_t num = (v0 + v1) + (v2 + v3);
                oh[d] = vld_clamp32(vld_idiv32(num, denom), -4096, 4096);
            }
        }
    }
}

/* Theorem D+ integer unit-sphere projection (Q15: norm ~ 32768) */
static void theorem_d_plus_norm_q15(int32_t *vec, int len) {
    uint32_t sum_sq = 0;
    for (int i = 0; i < len; i++) {
        int32_t v = vld_clamp32(vec[i], -1024, 1024);
        vec[i] = v;
        sum_sq += (uint32_t)(v * v);
    }
    int32_t norm = vld_isqrt32(sum_sq);
    if (norm <= 0) norm = 1;
    for (int i = 0; i < len; i++) {
        /* Exact Q15 scaling: (vec[i] * 32768) / norm, safe in int32_t since |vec[i]| <= 1024 */
        vec[i] = vld_idiv32(vec[i] * 32768, norm);
    }
}

#endif /* VLD_COMMON_H */
