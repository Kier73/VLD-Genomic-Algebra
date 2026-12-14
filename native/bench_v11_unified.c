/*
 * VLD Genomic-Algebra v1.1.0 — Unified Zero-Float C11 AVX2 v2 + MT + Tri-Modal Harness
 *
 * Strictly zero-float (FP_COMPUTE_COUNT == 0 under objdump -d).
 * Supports:
 *   1. --gtn <file.gtn> --mode <scalar|avx2> --threads <1|2|4> --iters <N>
 *      Executes every matrix locus from a compiled .gtn v1.0 container and prints
 *      bit-exact SHA-256 hashes + latency_us + gmac_x1000.
 *   2. --trimodal
 *      Executes 16L Vision (2D Axial RoPE) + 12L Audio Conformer + Tri-Modal 768-D MRL
 *      fusion and prints bit-exact SHA-256 hashes + latency_us.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gtn_codecs_v2_avx2.h"
#include "gtn_mt_pool.h"
#include "gtn_trimodal_kernels.h"

/* ==================== Minimal Zero-Float SHA-256 ==================== */

static const uint32_t SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static inline uint32_t sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    uint32_t datalen;
} sha256_ctx_t;

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)data[i * 4] << 24)
             | ((uint32_t)data[i * 4 + 1] << 16)
             | ((uint32_t)data[i * 4 + 2] << 8)
             | ((uint32_t)data[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(m[i - 15], 7) ^ sha_rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = sha_rotr(m[i - 2], 17) ^ sha_rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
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

static void sha256_hex(const void *buf, size_t len, char out_hex[65]) {
    sha256_ctx_t ctx;
    ctx.datalen = 0;
    ctx.bitlen = 0;
    ctx.state[0] = 0x6a09e667U; ctx.state[1] = 0xbb67ae85U;
    ctx.state[2] = 0x3c6ef372U; ctx.state[3] = 0xa54ff53aU;
    ctx.state[4] = 0x510e527fU; ctx.state[5] = 0x9b05688cU;
    ctx.state[6] = 0x1f83d9abU; ctx.state[7] = 0x5be0cd19U;

    const uint8_t *bytes = (const uint8_t *)buf;
    for (size_t i = 0; i < len; ++i) {
        ctx.data[ctx.datalen++] = bytes[i];
        if (ctx.datalen == 64U) {
            sha256_transform(&ctx, ctx.data);
            ctx.bitlen += 512ULL;
            ctx.datalen = 0U;
        }
    }
    uint32_t i = ctx.datalen;
    if (ctx.datalen < 56U) {
        ctx.data[i++] = 0x80U;
        while (i < 56U) ctx.data[i++] = 0x00U;
    } else {
        ctx.data[i++] = 0x80U;
        while (i < 64U) ctx.data[i++] = 0x00U;
        sha256_transform(&ctx, ctx.data);
        memset(ctx.data, 0, 56U);
    }
    ctx.bitlen += (uint64_t)ctx.datalen * 8ULL;
    for (int k = 0; k < 8; ++k) {
        ctx.data[63 - k] = (uint8_t)(ctx.bitlen >> (k * 8));
    }
    sha256_transform(&ctx, ctx.data);

    static const char HEX[] = "0123456789abcdef";
    for (int k = 0; k < 8; ++k) {
        for (int b = 0; b < 4; ++b) {
            uint8_t v = (uint8_t)((ctx.state[k] >> (24 - b * 8)) & 0xFFU);
            out_hex[(k * 4 + b) * 2]     = HEX[v >> 4];
            out_hex[(k * 4 + b) * 2 + 1] = HEX[v & 0x0FU];
        }
    }
    out_hex[64] = '\0';
}

/* ==================== Helpers ==================== */

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000LL);
}

static void xorshift32_fill_q16(uint32_t seed, int32_t *out, uint32_t count) {
    uint32_t x = (seed == 0U) ? 0x9E3779B9U : seed;
    for (uint32_t i = 0; i < count; ++i) {
        x ^= (x << 13);
        x ^= (x >> 17);
        x ^= (x << 5);
        out[i] = (int32_t)(x & 0xFFFFU) - 32768;
    }
}

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static uint64_t rd_u64(const uint8_t *p) {
    return (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32);
}

static int run_gtn_benchmark(const char *path, int use_avx2, uint32_t threads, uint32_t iters) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open %s\n", path);
        return 1;
    }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz < 128) {
        fclose(fp);
        fprintf(stderr, "ERROR: invalid .gtn size\n");
        return 1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf);
        fclose(fp);
        return 1;
    }
    fclose(fp);

    uint32_t locus_count = rd_u32(buf + 16);
    uint64_t toc_offset = rd_u64(buf + 24);

    for (uint32_t i = 0; i < locus_count; ++i) {
        const uint8_t *ent = buf + toc_offset + (size_t)i * 64U;
        char name[33];
        memcpy(name, ent, 32);
        name[32] = '\0';
        uint32_t codec_id = rd_u32(ent + 32);
        uint32_t rows = rd_u32(ent + 36);
        uint32_t cols = rd_u32(ent + 40);
        uint64_t pay_off = rd_u64(ent + 44);
        if (codec_id == GTN_CODEC_ABSORBED_DPLUS) {
            continue;
        }

        int32_t *x_q16 = (int32_t *)malloc((size_t)cols * sizeof(int32_t));
        int16_t *x16   = (int16_t *)malloc((size_t)cols * sizeof(int16_t));
        int32_t *y_q16 = (int32_t *)malloc((size_t)rows * sizeof(int32_t));

        xorshift32_fill_q16(0xCAFEBABEU + i, x_q16, cols);
        gtn_quantize_x_q16_to_i16(x_q16, x16, cols);

        /* Warmup */
        gtn_gemv_mt_run(codec_id, use_avx2, threads, buf + pay_off, x16, y_q16, rows, cols);

        uint64_t t0 = now_us();
        for (uint32_t it = 0; it < iters; ++it) {
            gtn_gemv_mt_run(codec_id, use_avx2, threads, buf + pay_off, x16, y_q16, rows, cols);
        }
        uint64_t t1 = now_us();
        uint64_t elapsed_us = (t1 > t0) ? (t1 - t0) : 1ULL;
        uint64_t avg_us = (elapsed_us + (iters / 2U)) / iters;
        if (avg_us == 0ULL) avg_us = 1ULL;
        uint64_t total_macs = (uint64_t)rows * (uint64_t)cols * (uint64_t)iters;
        /* gmac_x1000 = (total_macs / 1e6) / (elapsed_us / 1e6) = total_macs / elapsed_us (in MMAC/s = GMAC*1000) */
        uint64_t gmac_x1000 = total_macs / elapsed_us;

        char hex[65];
        sha256_hex(y_q16, (size_t)rows * sizeof(int32_t), hex);

        printf(
            "LOCUS_RESULT name=%s codec_id=%u mode=%s threads=%u rows=%u cols=%u avg_us=%llu gmac_x1000=%llu sha256=%s\n",
            name,
            codec_id,
            use_avx2 ? "avx2" : "scalar",
            threads,
            rows,
            cols,
            (unsigned long long)avg_us,
            (unsigned long long)gmac_x1000,
            hex
        );

        free(x_q16);
        free(x16);
        free(y_q16);
    }

    free(buf);
    return 0;
}

static int run_trimodal_benchmark(void) {
    const int grid_h = 4, grid_w = 4, num_patches = 16, num_frames = 16, dim = 768;
    int32_t *vis_in = (int32_t *)malloc((size_t)(num_patches * dim) * sizeof(int32_t));
    int32_t *aud_in = (int32_t *)malloc((size_t)(num_frames * dim) * sizeof(int32_t));
    int32_t text_768[768];
    int32_t vis_raw[768];
    int32_t aud_raw[768];
    int32_t joint_raw[768];
    int32_t mrl_128[128], mrl_256[256], mrl_512[512], mrl_768[768];

    xorshift32_fill_q16(0x11223344U, vis_in, (uint32_t)(num_patches * dim));
    xorshift32_fill_q16(0x55667788U, aud_in, (uint32_t)(num_frames * dim));
    xorshift32_fill_q16(0x99AABBCCU, text_768, 768U);

    uint64_t tv0 = now_us();
    gtn_vision_16l_forward_q16(vis_in, vis_raw, grid_h, grid_w, dim, 16);
    uint64_t tv1 = now_us();

    uint64_t ta0 = now_us();
    gtn_audio_12l_conformer_forward_q16(aud_in, aud_raw, num_frames, dim, 12);
    uint64_t ta1 = now_us();

    uint64_t tf0 = now_us();
    gtn_fuse_trimodal_768_q16(text_768, vis_raw, aud_raw, joint_raw, mrl_128, mrl_256, mrl_512, mrl_768);
    uint64_t tf1 = now_us();

    char hv[65], ha[65], hj[65], h128[65], h256[65], h512[65], h768[65];
    sha256_hex(vis_raw, sizeof(vis_raw), hv);
    sha256_hex(aud_raw, sizeof(aud_raw), ha);
    sha256_hex(joint_raw, sizeof(joint_raw), hj);
    sha256_hex(mrl_128, sizeof(mrl_128), h128);
    sha256_hex(mrl_256, sizeof(mrl_256), h256);
    sha256_hex(mrl_512, sizeof(mrl_512), h512);
    sha256_hex(mrl_768, sizeof(mrl_768), h768);

    printf("TRIMODAL_RESULT vision_16l_us=%llu audio_12l_us=%llu fuse_us=%llu\n",
           (unsigned long long)(tv1 - tv0),
           (unsigned long long)(ta1 - ta0),
           (unsigned long long)(tf1 - tf0));
    printf("TRIMODAL_SHA vision_raw768=%s\n", hv);
    printf("TRIMODAL_SHA audio_raw768=%s\n", ha);
    printf("TRIMODAL_SHA joint_raw768=%s\n", hj);
    printf("TRIMODAL_SHA joint_mrl_128=%s\n", h128);
    printf("TRIMODAL_SHA joint_mrl_256=%s\n", h256);
    printf("TRIMODAL_SHA joint_mrl_512=%s\n", h512);
    printf("TRIMODAL_SHA joint_mrl_768=%s\n", h768);

    free(vis_in);
    free(aud_in);
    return 0;
}

int main(int argc, char **argv) {
    const char *gtn_path = NULL;
    int use_avx2 = 1;
    uint32_t threads = 1U;
    uint32_t iters = 50U;
    int trimodal = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--gtn") == 0 && i + 1 < argc) {
            gtn_path = argv[++i];
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            use_avx2 = (strcmp(m, "avx2") == 0) ? 1 : 0;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = (uint32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = (uint32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--trimodal") == 0) {
            trimodal = 1;
        }
    }

    if (trimodal) {
        return run_trimodal_benchmark();
    }
    if (gtn_path) {
        return run_gtn_benchmark(gtn_path, use_avx2, threads, iters);
    }
    fprintf(stderr, "Usage: %s --gtn <file> [--mode scalar|avx2] [--threads 1|2|4] [--iters N] | --trimodal\n", argv[0]);
    return 1;
}
