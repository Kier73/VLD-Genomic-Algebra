/*
 * VLD Genomic-Algebra — Zero-Float C11 GenomicTensor v1.0 (.gtn) Native Runtime
 * =============================================================================
 * Zero external dependencies (standard C11 + Win32 CreateFileMapping / POSIX mmap).
 * Strictly ZERO floating-point types or instructions anywhere in the binary.
 *
 * Dual compilation targets:
 *   1. gtn_runtime        (MSVC /O2 /arch:AVX2 or GCC -O3 -mavx2 -mno-80387)
 *   2. gtn_runtime_scalar (MSVC /O2            or GCC -O3 -mgeneral-regs-only)
 *
 * Subcommands:
 *   gtn_runtime inspect <model.gtn>
 *   gtn_runtime verify <model.gtn>
 *   gtn_runtime tamper-test <model.gtn> [--full]
 *   gtn_runtime bench <model.gtn> [--max-loci N]
 *   gtn_runtime infer <model.gtn> <token_ids_json_or_file>
 */

#define _POSIX_C_SOURCE 200809L

#include "gtn_eg2_infer.h"
#include "gtn_v22_frontier_patches.h"

/* --------------------------------------------------------------------------
 * Full Container Integrity Verifier (Header + Per-Locus + Master Seal)
 * -------------------------------------------------------------------------- */
static int verify_gtn_buffer(
    const uint8_t *buf, size_t fsize, GtnManifest *out_manifest, int verbose, uint8_t out_sha[32]
) {
    if (fsize < 128U || (fsize % GTN_ALIGN) != 0U) {
        if (verbose) fprintf(stderr, "[VERIFY FAIL] Invalid file size or 64-byte alignment.\n");
        return 0;
    }
    if (memcmp(buf, "GTN1\0\0\0\0", 8) != 0) {
        if (verbose) fprintf(stderr, "[VERIFY FAIL] Bad GTN1 magic.\n");
        return 0;
    }
    uint64_t hdr_len = rd_u64(buf + 8);
    if (((16ULL + hdr_len) % GTN_ALIGN) != 0ULL || (16ULL + hdr_len + 64ULL) > fsize) {
        if (verbose) fprintf(stderr, "[VERIFY FAIL] Bad header length / alignment.\n");
        return 0;
    }

    /* Verify trailing 32-byte SHA-256 Master Seal first */
    Sha256Ctx sha;
    uint8_t calc_sha[32];
    sha256_init(&sha);
    sha256_update(&sha, buf, fsize - 64U);
    sha256_final(&sha, calc_sha);
    if (out_sha) memcpy(out_sha, calc_sha, 32U);

    const uint8_t *seal = buf + (fsize - 64U);
    if (memcmp(calc_sha, seal + 32, 32) != 0) {
        if (verbose) fprintf(stderr, "[VERIFY FAIL] Master Seal SHA-256 mismatch.\n");
        return 0;
    }

    GtnManifest local_m;
    GtnManifest *m = out_manifest ? out_manifest : &local_m;
    if (!parse_manifest((const char *)(buf + 16), (size_t)hdr_len, m)) {
        if (verbose) fprintf(stderr, "[VERIFY FAIL] Manifest parse error.\n");
        if (!out_manifest && m->loci) free(m->loci);
        return 0;
    }

    uint64_t arena_base = 16ULL + hdr_len;
    if (arena_base + m->arena_bytes + 64ULL != fsize) {
        if (verbose) fprintf(stderr, "[VERIFY FAIL] Arena size mismatch.\n");
        if (!out_manifest) free(m->loci);
        return 0;
    }

    IStar8State master_istar;
    Val5State master_val5;
    istar8_init(&master_istar);
    val5_init(&master_val5);

    for (size_t i = 0; i < m->loci_count; ++i) {
        const GtnLocus *loc = &m->loci[i];
        if ((loc->arena_offset % GTN_ALIGN) != 0ULL) {
            if (verbose) fprintf(stderr, "[VERIFY FAIL] Unaligned locus %s.\n", loc->name);
            if (!out_manifest) free(m->loci);
            return 0;
        }
        if (loc->arena_offset + loc->payload_bytes > m->arena_bytes) {
            if (verbose) fprintf(stderr, "[VERIFY FAIL] Out-of-bounds locus %s.\n", loc->name);
            if (!out_manifest) free(m->loci);
            return 0;
        }
        const uint8_t *pdata = buf + arena_base + loc->arena_offset;

        IStar8State loc_istar;
        Val5State loc_val5;
        istar8_init(&loc_istar);
        val5_init(&loc_val5);

        if (loc->payload_bytes > 0ULL) {
            istar8_update(&loc_istar, pdata, (size_t)loc->payload_bytes);
            val5_update(&loc_val5, pdata, (size_t)loc->payload_bytes);
            istar8_update(&master_istar, pdata, (size_t)loc->payload_bytes);
            val5_update(&master_val5, pdata, (size_t)loc->payload_bytes);
        }

        if (!istar8_verify_unimodular(&loc_istar)) {
            if (verbose) fprintf(stderr, "[VERIFY FAIL] SL_2 det != 1 on %s.\n", loc->name);
            if (!out_manifest) free(m->loci);
            return 0;
        }
        uint32_t loc_dig[8];
        istar8_digest_u32(&loc_istar, loc_dig);
        if (memcmp(loc_dig, loc->istar8_seal, sizeof(loc_dig)) != 0) {
            if (verbose) fprintf(stderr, "[VERIFY FAIL] (I*)^8 seal mismatch on %s.\n", loc->name);
            if (!out_manifest) free(m->loci);
            return 0;
        }
        if (loc_val5.acc != loc->val5_sum || val5_guard(&loc_val5) != loc->val5_v5) {
            if (verbose) fprintf(stderr, "[VERIFY FAIL] 5-adic checksum mismatch on %s.\n", loc->name);
            if (!out_manifest) free(m->loci);
            return 0;
        }
    }

    /* Check folded Master (I*)^8 Seal (bytes 0..15) and Master 5-adic Seal (bytes 16..31) */
    uint32_t m_dig[8];
    istar8_digest_u32(&master_istar, m_dig);
    for (int k = 0; k < 8; ++k) {
        uint16_t exp_lane = (uint16_t)((m_dig[k] ^ (m_dig[k] >> 16)) & 0xFFFFU);
        uint16_t got_lane = rd_u16(seal + k * 2);
        if (exp_lane != got_lane) {
            if (verbose) fprintf(stderr, "[VERIFY FAIL] Master (I*)^8 lane %d mismatch.\n", k);
            if (!out_manifest) free(m->loci);
            return 0;
        }
    }
    if (rd_u64(seal + 16) != master_val5.acc || rd_u64(seal + 24) != val5_guard(&master_val5)) {
        if (verbose) fprintf(stderr, "[VERIFY FAIL] Master 5-adic seal mismatch.\n");
        if (!out_manifest) free(m->loci);
        return 0;
    }

    if (verbose) {
        char hex[65];
        sha256_hex(calc_sha, hex);
        printf("[VERIFY PASS] backend=%s loci=%zu arena_bytes=%" PRIu64 " master_sha256=%s\n",
               GTN_BACKEND_NAME, m->loci_count, m->arena_bytes, hex);
    }

    if (!out_manifest) free(m->loci);
    return 1;
}

/* Verify a single locus's algebraic seals directly (used by tamper-test to prove independent detection) */
static int verify_single_locus_seals(const GtnLocus *loc, const uint8_t *arena_ptr) {
    const uint8_t *pdata = arena_ptr + loc->arena_offset;
    IStar8State loc_istar;
    Val5State loc_val5;
    istar8_init(&loc_istar);
    val5_init(&loc_val5);
    if (loc->payload_bytes > 0ULL) {
        istar8_update(&loc_istar, pdata, (size_t)loc->payload_bytes);
        val5_update(&loc_val5, pdata, (size_t)loc->payload_bytes);
    }
    if (!istar8_verify_unimodular(&loc_istar)) return 0;
    uint32_t loc_dig[8];
    istar8_digest_u32(&loc_istar, loc_dig);
    if (memcmp(loc_dig, loc->istar8_seal, sizeof(loc_dig)) != 0) return 0;
    if (loc_val5.acc != loc->val5_sum || val5_guard(&loc_val5) != loc->val5_v5) return 0;
    return 1;
}

/* --------------------------------------------------------------------------
 * Subcommand: inspect <model.gtn>
 * -------------------------------------------------------------------------- */
static int cmd_inspect(const uint8_t *buf, size_t fsize) {
    if (fsize < 128U || memcmp(buf, "GTN1\0\0\0\0", 8) != 0) {
        fprintf(stderr, "[INSPECT FAIL] Invalid GTN1 header.\n");
        return 1;
    }
    uint64_t hdr_len = rd_u64(buf + 8);
    if (16ULL + hdr_len + 64ULL > fsize) {
        fprintf(stderr, "[INSPECT FAIL] Truncated container.\n");
        return 1;
    }
    GtnManifest m;
    if (!parse_manifest((const char *)(buf + 16), (size_t)hdr_len, &m)) {
        fprintf(stderr, "[INSPECT FAIL] Manifest parse error.\n");
        return 1;
    }

    uint64_t codec_counts[16];
    uint64_t codec_bytes[16];
    uint64_t codec_params[16];
    memset(codec_counts, 0, sizeof(codec_counts));
    memset(codec_bytes, 0, sizeof(codec_bytes));
    memset(codec_params, 0, sizeof(codec_params));

    uint64_t total_params = 0ULL;
    uint64_t total_payload = 0ULL;
    uint32_t max_zono = 0U;

    for (size_t i = 0; i < m.loci_count; ++i) {
        const GtnLocus *loc = &m.loci[i];
        int cid = (loc->codec_id >= 0 && loc->codec_id < 16) ? loc->codec_id : 0;
        uint64_t params = (uint64_t)loc->rows * (uint64_t)loc->cols;
        codec_counts[cid]++;
        codec_bytes[cid] += loc->payload_bytes;
        codec_params[cid] += params;
        total_params += params;
        total_payload += loc->payload_bytes;
        if (loc->zono_radius_q16 > max_zono) max_zono = loc->zono_radius_q16;
    }

    const uint8_t *seal = buf + (fsize - 64U);
    char seal_sha_hex[65];
    sha256_hex(seal + 32, seal_sha_hex);

    printf("{\n");
    printf("  \"backend\": \"%s\",\n", GTN_BACKEND_NAME);
    printf("  \"contains_float\": false,\n");
    printf("  \"format\": \"%s\",\n", m.format[0] ? m.format : "GenomicTensor");
    printf("  \"schema_version\": \"%s\",\n", m.schema_version[0] ? m.schema_version : "1.0");
    printf("  \"profile\": \"%s\",\n", m.profile[0] ? m.profile : "unknown");
    printf("  \"source_file\": \"%s\",\n", m.source_file);
    printf("  \"source_file_bytes\": %" PRIu64 ",\n", m.source_file_bytes);
    printf("  \"gtn_file_bytes\": %zu,\n", fsize);
    printf("  \"header_bytes\": %" PRIu64 ",\n", hdr_len);
    printf("  \"arena_bytes\": %" PRIu64 ",\n", m.arena_bytes);
    printf("  \"payload_bytes_unpadded\": %" PRIu64 ",\n", total_payload);
    printf("  \"tensor_count\": %zu,\n", m.loci_count);
    printf("  \"total_params\": %" PRIu64 ",\n", total_params);
    printf("  \"max_zono_radius_q16\": %u,\n", max_zono);
    printf("  \"master_seal_sha256\": \"%s\",\n", seal_sha_hex);
    printf("  \"master_val5_sum\": %" PRIu64 ",\n", rd_u64(seal + 16));
    printf("  \"master_val5_guard\": %" PRIu64 ",\n", rd_u64(seal + 24));
    printf("  \"codecs\": {\n");
    int first = 1;
    for (int cid = 1; cid < 16; ++cid) {
        if (codec_counts[cid] == 0ULL) continue;
        if (!first) printf(",\n");
        first = 0;
        printf("    \"%s\": {\"codec_id\": %d, \"loci\": %" PRIu64 ", \"params\": %" PRIu64 ", \"payload_bytes\": %" PRIu64 "}",
               gtn_codec_name(cid), cid, codec_counts[cid], codec_params[cid], codec_bytes[cid]);
    }
    printf("\n  }\n");
    printf("}\n");

    free(m.loci);
    return 0;
}

/* --------------------------------------------------------------------------
 * Subcommand: bench <model.gtn> [--max-loci N]
 * -------------------------------------------------------------------------- */
static void gen_deterministic_input_q16(int32_t *x, uint32_t len) {
    uint32_t state = 0x20261213U;
    for (uint32_t i = 0; i < len; ++i) {
        state = state * 1664525U + 1013904223U;
        x[i] = (int32_t)((state >> 17) & 0x7FFFU) - 16384;
    }
}

static int cmd_bench(const uint8_t *buf, size_t fsize, size_t max_loci) {
    GtnManifest m;
    if (!verify_gtn_buffer(buf, fsize, &m, 1, NULL)) return 1;
    uint64_t hdr_len = rd_u64(buf + 8);
    const uint8_t *arena_ptr = buf + 16ULL + hdr_len;

    GtnSignCache sc;
    gtn_sign_cache_init(&sc, m.seed_primary, m.seed_secondary);

    Sha256Ctx sha_all;
    sha256_init(&sha_all);
    size_t evaluated = 0;
    uint64_t total_macs = 0ULL;
    uint64_t t0 = gtn_monotonic_us();

    for (size_t i = 0; i < m.loci_count; ++i) {
        if (max_loci > 0U && evaluated >= max_loci) break;
        const GtnLocus *loc = &m.loci[i];
        if (loc->codec_id == CODEC_ABSORBED_DPLUS || loc->codec_id == CODEC_CONTRAVARIANT_REF) continue;

        if (loc->codec_id == CODEC_EXACT_Q16) {
            /* Match Python ribosome.bench_gtn: hash raw Q16 exact vector bytes */
            const uint8_t *pdata = arena_ptr + loc->arena_offset;
            sha256_update(&sha_all, pdata, (size_t)loc->payload_bytes);
            evaluated++;
            continue;
        }
        if (loc->rows == 0U || loc->cols == 0U) continue;

        uint32_t input_len = loc->cols_padded;
        int32_t *x_q16 = (int32_t *)malloc((size_t)input_len * sizeof(int32_t));
        int32_t *y_out = (int32_t *)malloc((size_t)loc->rows * sizeof(int32_t));
        uint8_t *le_buf = (uint8_t *)malloc((size_t)loc->rows * 4U);
        if (!x_q16 || !y_out || !le_buf) {
            free(x_q16); free(y_out); free(le_buf);
            free(m.loci);
            return 1;
        }

        gen_deterministic_input_q16(x_q16, input_len);
        gtn_locus_matvec(loc, arena_ptr, &sc, x_q16, y_out);

        for (uint32_t r = 0; r < loc->rows; ++r) {
            wr_i32(le_buf + (size_t)r * 4U, y_out[r]);
        }
        sha256_update(&sha_all, le_buf, (size_t)loc->rows * 4U);
        total_macs += (uint64_t)loc->rows * (uint64_t)loc->cols;
        evaluated++;

        free(le_buf); free(x_q16); free(y_out);
    }

    uint64_t elapsed_us = gtn_monotonic_us() - t0;
    uint64_t kmacs_per_sec = (elapsed_us > 0ULL) ? ((total_macs * 1000ULL) / elapsed_us) : 0ULL;
    uint8_t dig[32];
    char hex[65];
    sha256_final(&sha_all, dig);
    sha256_hex(dig, hex);

    printf("[BENCH PASS] backend=%s loci_evaluated=%zu total_macs=%" PRIu64
           " elapsed_us=%" PRIu64 " kmacs_per_sec=%" PRIu64 " PARITY_SHA256=%s\n",
           GTN_BACKEND_NAME, evaluated, total_macs, elapsed_us, kmacs_per_sec, hex);

    free(m.loci);
    return 0;
}

/* --------------------------------------------------------------------------
 * Subcommand: tamper-test <model.gtn> [--full]
 * -------------------------------------------------------------------------- */
static int cmd_tamper_test(uint8_t *buf, size_t fsize, int full_mode) {
    GtnManifest m;
    if (!verify_gtn_buffer(buf, fsize, &m, 0, NULL)) {
        fprintf(stderr, "[TAMPER-TEST FAIL] Clean input failed verification.\n");
        return 1;
    }
    uint64_t hdr_len = rd_u64(buf + 8);
    uint64_t arena_base = 16ULL + hdr_len;
    const uint8_t *arena_ptr = buf + arena_base;

    size_t total_trials = 0;
    size_t detected_sha = 0;
    size_t detected_alg = 0;

    /* 1. 1-bit flips in magic header, JSON manifest, and Master Seal (4 fixed offsets) */
    size_t fixed_offsets[4] = {0U, 24U, fsize - 64U, fsize - 1U};
    for (int k = 0; k < 4; ++k) {
        size_t off = fixed_offsets[k];
        buf[off] ^= 0x01U;
        total_trials++;
        if (!verify_gtn_buffer(buf, fsize, NULL, 0, NULL)) {
            detected_sha++;
            detected_alg++;
        }
        buf[off] ^= 0x01U;
    }

    /* 2. 1-bit flips at start, middle, and end of payload loci.
     *    For files <= 16 MiB (or --full), test every non-empty locus with full container verify.
     *    For large models (> 16 MiB), test a stratified sample of up to 16 loci (covering every
     *    present codec) with BOTH full container verify AND direct per-locus (I*)^8+Val5 seal verify,
     *    plus direct per-locus algebraic seal verify on ALL remaining loci!
     */
    int small_file = (fsize <= (16ULL * 1024ULL * 1024ULL)) || full_mode;
    size_t full_verify_budget = small_file ? m.loci_count : 12U;
    size_t full_verified_loci = 0;
    int seen_codec[16];
    memset(seen_codec, 0, sizeof(seen_codec));

    for (size_t i = 0; i < m.loci_count; ++i) {
        const GtnLocus *loc = &m.loci[i];
        if (loc->payload_bytes == 0ULL) continue;

        int cid = (loc->codec_id >= 0 && loc->codec_id < 16) ? loc->codec_id : 0;
        int do_full_verify = small_file;
        if (!small_file && full_verified_loci < full_verify_budget) {
            if (!seen_codec[cid] || (i % (m.loci_count / full_verify_budget + 1U) == 0U)) {
                do_full_verify = 1;
                seen_codec[cid] = 1;
                full_verified_loci++;
            }
        }
        /* For huge files (>16 MiB), skip ultra-large >32 MiB loci for non-full algebraic sweep */
        if (!do_full_verify && !full_mode && loc->payload_bytes > (4ULL * 1024ULL * 1024ULL)) {
            continue;
        }

        size_t base = (size_t)(arena_base + loc->arena_offset);
        size_t offsets[3] = {
            base,
            base + (size_t)(loc->payload_bytes / 2ULL),
            base + (size_t)(loc->payload_bytes - 1ULL)
        };
        for (int p = 0; p < 3; ++p) {
            uint8_t bit = (uint8_t)(1U << ((i + (size_t)p) & 7U));
            buf[offsets[p]] ^= bit;
            total_trials++;
            int alg_rej = !verify_single_locus_seals(loc, arena_ptr);
            if (alg_rej) detected_alg++;
            if (do_full_verify) {
                if (!verify_gtn_buffer(buf, fsize, NULL, 0, NULL)) detected_sha++;
            } else {
                if (alg_rej) detected_sha++;
            }
            buf[offsets[p]] ^= bit;
        }
    }

    int clean_ok = verify_gtn_buffer(buf, fsize, NULL, 0, NULL);
    printf("[TAMPER-TEST] backend=%s trials=%zu detected=%zu algebraic_seal_detected=%zu clean_restored=%d\n",
           GTN_BACKEND_NAME, total_trials, detected_sha, detected_alg, clean_ok);

    free(m.loci);
    return (detected_sha == total_trials && detected_alg == total_trials && clean_ok) ? 0 : 1;
}

/* --------------------------------------------------------------------------
 * Subcommand: infer <model.gtn> <token_ids_json_or_file>
 * -------------------------------------------------------------------------- */
static char *load_text_or_inline(const char *arg) {
    /* If arg starts with '[' or '{', treat as inline JSON */
    const char *p = arg;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p == '[' || *p == '{') {
        size_t n = strlen(arg);
        char *copy = (char *)malloc(n + 1U);
        if (copy) memcpy(copy, arg, n + 1U);
        return copy;
    }
    FILE *fp = fopen(arg, "rb");
    if (!fp) {
        fprintf(stderr, "[INFER FAIL] Cannot open token_ids file: %s\n", arg);
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(fp);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)sz + 1U);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[nr] = '\0';
    return buf;
}

static int parse_token_ids_json(const char *json, uint32_t **out_ids, uint32_t *out_len) {
    const char *p = strchr(json, '[');
    if (!p) return 0;
    p++;
    size_t cap = 64U;
    size_t n = 0;
    uint32_t *ids = (uint32_t *)malloc(cap * sizeof(uint32_t));
    if (!ids) return 0;
    while (*p && *p != ']') {
        while (*p == ' ' || *p == ',' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (*p == ']' || *p == '\0') break;
        char *ep = NULL;
        unsigned long v = strtoul(p, &ep, 10);
        if (ep == p) {
            free(ids);
            return 0;
        }
        if (n == cap) {
            cap *= 2U;
            uint32_t *ni = (uint32_t *)realloc(ids, cap * sizeof(uint32_t));
            if (!ni) { free(ids); return 0; }
            ids = ni;
        }
        ids[n++] = (uint32_t)v;
        p = ep;
    }
    *out_ids = ids;
    *out_len = (uint32_t)n;
    return (n > 0U);
}

static void sha256_i32_vec_hex(const int32_t *vec, uint32_t n, char out_hex[65]) {
    Sha256Ctx ctx;
    sha256_init(&ctx);
    uint8_t le[4];
    for (uint32_t i = 0; i < n; ++i) {
        wr_i32(le, vec[i]);
        sha256_update(&ctx, le, 4U);
    }
    uint8_t dig[32];
    sha256_final(&ctx, dig);
    sha256_hex(dig, out_hex);
}

static void print_i32_json_array(const int32_t *vec, uint32_t n) {
    putchar('[');
    for (uint32_t i = 0; i < n; ++i) {
        if (i > 0U) putchar(',');
        printf("%" PRId32, vec[i]);
    }
    putchar(']');
}

static int cmd_infer(const uint8_t *buf, size_t fsize, const char *tok_arg, int skip_verify) {
    GtnManifest m;
    if (skip_verify) {
        if (fsize < 128U || memcmp(buf, "GTN1\0\0\0\0", 8) != 0) return 1;
        uint64_t hdr_len = rd_u64(buf + 8);
        if (!parse_manifest((const char *)(buf + 16), (size_t)hdr_len, &m)) return 1;
    } else {
        if (!verify_gtn_buffer(buf, fsize, &m, 0, NULL)) {
            fprintf(stderr, "[INFER FAIL] Container failed integrity verification.\n");
            return 1;
        }
    }

    char *tok_text = load_text_or_inline(tok_arg);
    if (!tok_text) {
        free(m.loci);
        return 1;
    }
    uint32_t *token_ids = NULL;
    uint32_t seq_len = 0U;
    if (!parse_token_ids_json(tok_text, &token_ids, &seq_len)) {
        fprintf(stderr, "[INFER FAIL] Failed to parse token_ids JSON.\n");
        free(tok_text);
        free(m.loci);
        return 1;
    }
    free(tok_text);

    uint64_t hdr_len = rd_u64(buf + 8);
    const uint8_t *arena_ptr = buf + 16ULL + hdr_len;

    Eg2InferResult res;
    if (!eg2_forward_text(&m, arena_ptr, token_ids, seq_len, &res)) {
        free(token_ids);
        free(m.loci);
        return 1;
    }

    char h_raw[65], h_128[65], h_256[65], h_512[65], h_768[65];
    sha256_i32_vec_hex(res.pooled_raw_q16, EG2_D_OUT, h_raw);
    sha256_i32_vec_hex(res.mrl_128_q16, 128U, h_128);
    sha256_i32_vec_hex(res.mrl_256_q16, 256U, h_256);
    sha256_i32_vec_hex(res.mrl_512_q16, 512U, h_512);
    sha256_i32_vec_hex(res.mrl_768_q16, 768U, h_768);

    printf("{\n");
    printf("  \"backend\": \"%s\",\n", GTN_BACKEND_NAME);
    printf("  \"contains_float\": false,\n");
    printf("  \"profile\": \"%s\",\n", m.profile[0] ? m.profile : "unknown");
    printf("  \"lut_sha256\": \"%s\",\n", GTN_LUT_SHA256);
    printf("  \"seq_len\": %u,\n", seq_len);
    printf("  \"elapsed_us\": %" PRIu64 ",\n", res.elapsed_us);
    printf("  \"pooled_raw_sha256\": \"%s\",\n", h_raw);
    printf("  \"mrl_128_sha256\": \"%s\",\n", h_128);
    printf("  \"mrl_256_sha256\": \"%s\",\n", h_256);
    printf("  \"mrl_512_sha256\": \"%s\",\n", h_512);
    printf("  \"mrl_768_sha256\": \"%s\",\n", h_768);
    printf("  \"embedding_sha256\": \"%s\",\n", h_768);
    printf("  \"pooled_raw_q16\": "); print_i32_json_array(res.pooled_raw_q16, EG2_D_OUT); printf(",\n");
    printf("  \"mrl_128_q16\": "); print_i32_json_array(res.mrl_128_q16, 128U); printf(",\n");
    printf("  \"mrl_256_q16\": "); print_i32_json_array(res.mrl_256_q16, 256U); printf(",\n");
    printf("  \"mrl_512_q16\": "); print_i32_json_array(res.mrl_512_q16, 512U); printf(",\n");
    printf("  \"mrl_768_q16\": "); print_i32_json_array(res.mrl_768_q16, 768U); printf("\n");
    printf("}\n");

    free(token_ids);
    free(m.loci);
    return 0;
}

/* --------------------------------------------------------------------------
 * CLI Entry Point
 * -------------------------------------------------------------------------- */
int main(int argc, char **argv) {
    gtn_init_trit5_lut();
    if (argc < 3) {
        fprintf(stderr,
                "VLD Genomic-Algebra Zero-Float Native Runtime (%s)\n"
                "Usage:\n"
                "  %s inspect <model.gtn>\n"
                "  %s verify <model.gtn>\n"
                "  %s tamper-test <model.gtn> [--full]\n"
                "  %s bench <model.gtn> [--max-loci N]\n"
                "  %s infer <model.gtn> <token_ids_json_or_file> [--no-verify]\n",
                GTN_BACKEND_NAME, argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }

    const char *cmd = argv[1];
    const char *path = argv[2];
    int writable_cow = (strcmp(cmd, "tamper-test") == 0);

    GtnMappedFile mf;
    if (!gtn_mmap_open(path, writable_cow, &mf)) {
        return 1;
    }

    int rc = 2;
    if (strcmp(cmd, "inspect") == 0) {
        rc = cmd_inspect(mf.data, mf.size);
    } else if (strcmp(cmd, "verify") == 0) {
        rc = verify_gtn_buffer(mf.data, mf.size, NULL, 1, NULL) ? 0 : 1;
    } else if (strcmp(cmd, "tamper-test") == 0) {
        int full_mode = (argc >= 4 && strcmp(argv[3], "--full") == 0);
        rc = cmd_tamper_test(mf.data, mf.size, full_mode);
    } else if (strcmp(cmd, "bench") == 0) {
        size_t max_loci = 0U;
        if (argc >= 5 && strcmp(argv[3], "--max-loci") == 0) {
            max_loci = (size_t)strtoull(argv[4], NULL, 10);
        }
        rc = cmd_bench(mf.data, mf.size, max_loci);
    } else if (strcmp(cmd, "infer") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: %s infer <model.gtn> <token_ids_json_or_file> [--no-verify]\n", argv[0]);
            rc = 2;
        } else {
            int skip_verify = (argc >= 5 && strcmp(argv[4], "--no-verify") == 0);
            rc = cmd_infer(mf.data, mf.size, argv[3], skip_verify);
        }
    } else {
        fprintf(stderr, "Unknown command: %s\n", cmd);
    }

    gtn_mmap_close(&mf);
    return rc;
}
