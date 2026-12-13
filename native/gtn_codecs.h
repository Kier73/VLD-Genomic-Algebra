/*
 * VLD Genomic-Algebra — Zero-Float GenomicTensor v1.0 Manifest & Codec Kernels
 * Supports all GenomicTensor v1.0 (GTN1) codecs:
 *   1 = ABSORBED_DPLUS    (0 B, norm absorbed into downstream projection)
 *   2 = FWHT_Q4G32        (20 B / 32 cols: i32 scale_q16 + 16B nibbles)
 *   3 = FWHT_TERNARY5     (11 B / 32 cols: i32 scale_q16 + 7B base-3 trits)
 *   4 = DUAL_CONSENSUS_Q4 (40 B / 32 cols: interleaved branch A + branch B)
 *   5 = EXACT_Q16         (4 B / elem: raw packed Q16.16 signed int32)
 *   6 = FWHT_Q8G32        (36 B / 32 cols: i32 scale_q24 + 32B signed int8)
 *   8 = CONTRAVARIANT_REF (0 B, collinear token reference)
 *
 * Strictly ZERO floating-point types or instructions.
 * Uses 64-bit integer AVX2 dot accumulation (vpmuldq + vpaddq) for 100% overflow-free
 * bit-exact parity with Python integer arithmetic.
 */
#ifndef GTN_CODECS_H
#define GTN_CODECS_H

#include "gtn_crypto.h"

#define CODEC_ABSORBED_DPLUS    1
#define CODEC_FWHT_Q4G32        2
#define CODEC_FWHT_TERNARY5     3
#define CODEC_DUAL_CONSENSUS_Q4 4
#define CODEC_EXACT_Q16         5
#define CODEC_FWHT_Q8G32        6
#define CODEC_CONTRAVARIANT_REF 8

static const char *gtn_codec_name(int codec_id) {
    switch (codec_id) {
        case CODEC_ABSORBED_DPLUS:    return "ABSORBED_DPLUS";
        case CODEC_FWHT_Q4G32:        return "FWHT_Q4G32";
        case CODEC_FWHT_TERNARY5:     return "FWHT_TERNARY5";
        case CODEC_DUAL_CONSENSUS_Q4: return "DUAL_CONSENSUS_Q4";
        case CODEC_EXACT_Q16:         return "EXACT_Q16";
        case CODEC_FWHT_Q8G32:        return "FWHT_Q8G32";
        case CODEC_CONTRAVARIANT_REF: return "CONTRAVARIANT_REF";
        default:                      return "UNKNOWN";
    }
}

/* Portable exact two's-complement arithmetic right shift (matches Python >>) */
GTN_INLINE int32_t asr32(int32_t x, int s) {
    return (x < 0) ? (int32_t)(~((~(uint32_t)x) >> s)) : (int32_t)((uint32_t)x >> s);
}

GTN_INLINE int64_t asr64(int64_t x, int s) {
    return (x < 0) ? (int64_t)(~((~(uint64_t)x) >> s)) : (int64_t)((uint64_t)x >> s);
}

/* Precomputed 5-trit-per-byte lookup table: TRIT5_LUT[byte][0..4] in {-1, 0, +1} (padded to 8B for fast memcpy) */
static int8_t TRIT5_LUT[256][8];

static void gtn_init_trit5_lut(void) {
    memset(TRIT5_LUT, 0, sizeof(TRIT5_LUT));
    for (int v = 0; v < 256; ++v) {
        int cur = v;
        for (int k = 0; k < 5; ++k) {
            TRIT5_LUT[v][k] = (int8_t)((cur % 3) - 1);
            cur /= 3;
        }
    }
}

/* --------------------------------------------------------------------------
 * Minimal Zero-Dependency Chromosome Manifest Parser
 * -------------------------------------------------------------------------- */
typedef struct {
    char name[192];
    char absorbed_into[192];
    char absorbed_norm_from[192];
    int codec_id;
    uint64_t arena_offset;
    uint64_t payload_bytes;
    uint32_t rows;
    uint32_t cols;
    uint32_t cols_padded;
    uint32_t block_size;
    uint32_t istar8_seal[8];
    uint64_t val5_sum;
    uint64_t val5_v5;
    uint32_t zono_radius_q16;
} GtnLocus;

typedef struct {
    char format[64];
    char schema_version[32];
    char profile[64];
    char source_file[128];
    uint64_t source_file_bytes;
    uint32_t seed_primary;
    uint32_t seed_secondary;
    uint64_t arena_bytes;
    uint32_t tensor_count;
    GtnLocus *loci;
    size_t loci_count;
} GtnManifest;

static const char *find_key_in_range(const char *start, const char *end, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    size_t plen = strlen(pat);
    for (const char *p = start; p + plen <= end; ++p) {
        if (memcmp(p, pat, plen) == 0) {
            return p + plen;
        }
    }
    return NULL;
}

static int parse_u64_key(const char *start, const char *end, const char *key, uint64_t *out) {
    const char *p = find_key_in_range(start, end, key);
    if (!p) return 0;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    char *ep = NULL;
    *out = strtoull(p, &ep, 10);
    return (ep != p);
}

static int parse_str_key(const char *start, const char *end, const char *key, char *out, size_t out_sz) {
    const char *p = find_key_in_range(start, end, key);
    if (!p) return 0;
    while (p < end && *p != '"' && *p != ',' && *p != '}') p++;
    if (p >= end || *p != '"') return 0;
    p++;
    size_t n = 0;
    while (p < end && *p != '"' && n + 1 < out_sz) {
        out[n++] = *p++;
    }
    out[n] = '\0';
    return 1;
}

static int parse_u32_array8(const char *start, const char *end, const char *key, uint32_t out[8]) {
    const char *p = find_key_in_range(start, end, key);
    if (!p) return 0;
    while (p < end && *p != '[') p++;
    if (p >= end) return 0;
    p++;
    for (int k = 0; k < 8; ++k) {
        while (p < end && (*p == ' ' || *p == ',' || *p == '\t' || *p == '\n')) p++;
        char *ep = NULL;
        out[k] = (uint32_t)strtoul(p, &ep, 10);
        if (ep == p) return 0;
        p = ep;
    }
    return 1;
}

static int parse_manifest(const char *json, size_t json_len, GtnManifest *m) {
    memset(m, 0, sizeof(*m));
    const char *end = json + json_len;
    uint64_t tmp = 0;

    parse_str_key(json, end, "format", m->format, sizeof(m->format));
    parse_str_key(json, end, "schema_version", m->schema_version, sizeof(m->schema_version));
    parse_str_key(json, end, "profile", m->profile, sizeof(m->profile));
    parse_str_key(json, end, "source_file", m->source_file, sizeof(m->source_file));
    parse_u64_key(json, end, "source_file_bytes", &m->source_file_bytes);

    if (!parse_u64_key(json, end, "seed_primary", &tmp)) return 0;
    m->seed_primary = (uint32_t)tmp;
    if (!parse_u64_key(json, end, "seed_secondary", &tmp)) return 0;
    m->seed_secondary = (uint32_t)tmp;
    if (!parse_u64_key(json, end, "arena_bytes", &m->arena_bytes)) return 0;
    if (!parse_u64_key(json, end, "tensor_count", &tmp)) return 0;
    m->tensor_count = (uint32_t)tmp;

    const char *chr = find_key_in_range(json, end, "chromosomes");
    if (!chr) return 0;
    while (chr < end && *chr != '[') chr++;
    if (chr >= end) return 0;
    chr++;

    m->loci = (GtnLocus *)calloc((size_t)m->tensor_count + 1U, sizeof(GtnLocus));
    if (!m->loci) return 0;

    const char *p = chr;
    size_t idx = 0;
    while (p < end && idx < m->tensor_count) {
        while (p < end && *p != '{' && *p != ']') p++;
        if (p >= end || *p == ']') break;
        const char *obj_s = p;
        int depth = 0;
        int in_str = 0;
        while (p < end) {
            char ch = *p;
            if (ch == '"' && (p == obj_s || p[-1] != '\\')) {
                in_str = !in_str;
            } else if (!in_str) {
                if (ch == '{') depth++;
                else if (ch == '}') {
                    depth--;
                    if (depth == 0) {
                        p++;
                        break;
                    }
                }
            }
            p++;
        }
        const char *obj_e = p;
        GtnLocus *loc = &m->loci[idx];
        parse_str_key(obj_s, obj_e, "name", loc->name, sizeof(loc->name));
        parse_str_key(obj_s, obj_e, "absorbed_into", loc->absorbed_into, sizeof(loc->absorbed_into));
        parse_str_key(obj_s, obj_e, "absorbed_norm_from", loc->absorbed_norm_from, sizeof(loc->absorbed_norm_from));
        if (parse_u64_key(obj_s, obj_e, "codec_id", &tmp)) loc->codec_id = (int)tmp;
        parse_u64_key(obj_s, obj_e, "arena_offset", &loc->arena_offset);
        parse_u64_key(obj_s, obj_e, "payload_bytes", &loc->payload_bytes);
        if (parse_u64_key(obj_s, obj_e, "rows", &tmp)) loc->rows = (uint32_t)tmp;
        if (parse_u64_key(obj_s, obj_e, "cols", &tmp)) loc->cols = (uint32_t)tmp;
        if (parse_u64_key(obj_s, obj_e, "cols_padded", &tmp)) loc->cols_padded = (uint32_t)tmp;
        if (parse_u64_key(obj_s, obj_e, "block_size", &tmp)) loc->block_size = (uint32_t)tmp;
        parse_u32_array8(obj_s, obj_e, "istar8_seal", loc->istar8_seal);
        parse_u64_key(obj_s, obj_e, "sum_mod_5_12", &loc->val5_sum);
        parse_u64_key(obj_s, obj_e, "v5_guard", &loc->val5_v5);
        if (parse_u64_key(obj_s, obj_e, "zono_radius_q16", &tmp)) loc->zono_radius_q16 = (uint32_t)tmp;
        idx++;
    }
    m->loci_count = idx;
    return (idx == m->tensor_count);
}

static const GtnLocus *gtn_find_locus(const GtnManifest *m, const char *name) {
    /* Chromosomes are sorted lexicographically by name; binary search with linear fallback */
    size_t lo = 0, hi = m->loci_count;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        int cmp = strcmp(m->loci[mid].name, name);
        if (cmp == 0) return &m->loci[mid];
        if (cmp < 0) lo = mid + 1U;
        else hi = mid;
    }
    for (size_t i = 0; i < m->loci_count; ++i) {
        if (strcmp(m->loci[i].name, name) == 0) return &m->loci[i];
    }
    return NULL;
}

/* --------------------------------------------------------------------------
 * Deterministic Rademacher Sign-Flip & Integer FWHT / IFWHT (Bit-Exact)
 * -------------------------------------------------------------------------- */
static void gen_rademacher_signs(int32_t *signs, uint32_t block_size, uint32_t seed) {
    uint32_t x = seed;
    for (uint32_t i = 0; i < block_size; ++i) {
        x ^= (x << 13);
        x ^= (x >> 17);
        x ^= (x << 5);
        signs[i] = (x & 1U) ? 1 : -1;
    }
}

static void fwht_butterflies_inplace(int32_t *dst, uint32_t block_size) {
    uint32_t stage = 0;
    for (uint32_t h = 1; h < block_size; h <<= 1) {
        int do_shift = (stage & 1U) == 1U;
        for (uint32_t start = 0; start < block_size; start += (h << 1)) {
#if GTN_HAS_AVX2
            if (h >= 8U) {
                for (uint32_t j = 0; j < h; j += 8U) {
                    __m256i va = _mm256_loadu_si256((const __m256i *)(dst + start + j));
                    __m256i vb = _mm256_loadu_si256((const __m256i *)(dst + start + h + j));
                    __m256i vu = _mm256_add_epi32(va, vb);
                    __m256i vv = _mm256_sub_epi32(va, vb);
                    if (do_shift) {
                        vu = _mm256_srai_epi32(vu, 1);
                        vv = _mm256_srai_epi32(vv, 1);
                    }
                    _mm256_storeu_si256((__m256i *)(dst + start + j), vu);
                    _mm256_storeu_si256((__m256i *)(dst + start + h + j), vv);
                }
                continue;
            }
#endif
            for (uint32_t j = 0; j < h; ++j) {
                int32_t a = dst[start + j];
                int32_t b = dst[start + h + j];
                int32_t u = a + b;
                int32_t v = a - b;
                if (do_shift) {
                    u = asr32(u, 1);
                    v = asr32(v, 1);
                }
                dst[start + j] = u;
                dst[start + h + j] = v;
            }
        }
        stage++;
    }
}

/* Forward FWHT: signs FIRST, then normalized butterflies */
static void fwht_int32_vec(const int32_t *in, int32_t *out, uint32_t len, uint32_t block_size, const int32_t *signs) {
    uint32_t n_blocks = len / block_size;
    for (uint32_t blk = 0; blk < n_blocks; ++blk) {
        const int32_t *src = in + blk * block_size;
        int32_t *dst = out + blk * block_size;
        for (uint32_t i = 0; i < block_size; ++i) {
            dst[i] = src[i] * signs[i];
        }
        fwht_butterflies_inplace(dst, block_size);
    }
}

/* Inverse FWHT: normalized butterflies FIRST, then signs */
static void ifwht_int32_vec(const int32_t *in, int32_t *out, uint32_t len, uint32_t block_size, const int32_t *signs) {
    uint32_t n_blocks = len / block_size;
    for (uint32_t blk = 0; blk < n_blocks; ++blk) {
        const int32_t *src = in + blk * block_size;
        int32_t *dst = out + blk * block_size;
        memcpy(dst, src, (size_t)block_size * sizeof(int32_t));
        fwht_butterflies_inplace(dst, block_size);
        for (uint32_t i = 0; i < block_size; ++i) {
            dst[i] = dst[i] * signs[i];
        }
    }
}

/* --------------------------------------------------------------------------
 * Overflow-Free 64-Bit Integer Group Dot Products (AVX2 vpmuldq + vpaddq)
 * -------------------------------------------------------------------------- */
#if GTN_HAS_AVX2
GTN_INLINE int64_t hsum256_epi64(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi64(lo, hi);
    __m128i s_hi = _mm_unpackhi_epi64(s, s);
    s = _mm_add_epi64(s, s_hi);
#if defined(_M_X64) || defined(__x86_64__)
    return (int64_t)_mm_cvtsi128_si64(s);
#else
    int64_t out[2];
    _mm_storeu_si128((__m128i *)out, s);
    return out[0];
#endif
}

GTN_INLINE __m256i dot8_i8_i32_acc64(__m128i w8_lo, const int32_t *x8, __m256i acc) {
    __m256i vw = _mm256_cvtepi8_epi32(w8_lo);
    __m256i vx = _mm256_loadu_si256((const __m256i *)x8);
    __m256i pe = _mm256_mul_epi32(vw, vx);
    __m256i vw_hi = _mm256_srli_epi64(vw, 32);
    __m256i vx_hi = _mm256_srli_epi64(vx, 32);
    __m256i po = _mm256_mul_epi32(vw_hi, vx_hi);
    return _mm256_add_epi64(acc, _mm256_add_epi64(pe, po));
}
#endif

GTN_INLINE int64_t dot_q4g32_group_i64(const uint8_t *nib16, const int32_t *xhad32) {
#if GTN_HAS_AVX2
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias8   = _mm_set1_epi8(8);
    __m128i packed = _mm_loadu_si128((const __m128i *)nib16);
    __m128i lo = _mm_and_si128(packed, mask_lo);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
    __m128i w8_0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias8);
    __m128i w8_1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), bias8);

    __m256i acc = _mm256_setzero_si256();
    acc = dot8_i8_i32_acc64(w8_0, xhad32 + 0, acc);
    acc = dot8_i8_i32_acc64(_mm_srli_si128(w8_0, 8), xhad32 + 8, acc);
    acc = dot8_i8_i32_acc64(w8_1, xhad32 + 16, acc);
    acc = dot8_i8_i32_acc64(_mm_srli_si128(w8_1, 8), xhad32 + 24, acc);
    return hsum256_epi64(acc);
#else
    int64_t dot = 0;
    for (int i = 0; i < 16; ++i) {
        uint8_t b = nib16[i];
        int64_t q0 = (int64_t)(b & 0x0FU) - 8LL;
        int64_t q1 = (int64_t)((b >> 4) & 0x0FU) - 8LL;
        dot += q0 * (int64_t)xhad32[2 * i] + q1 * (int64_t)xhad32[2 * i + 1];
    }
    return dot;
#endif
}

GTN_INLINE int64_t dot_q8g32_group_i64(const int8_t *w32, const int32_t *xhad32) {
#if GTN_HAS_AVX2
    __m128i w8_0 = _mm_loadu_si128((const __m128i *)(w32 + 0));
    __m128i w8_1 = _mm_loadu_si128((const __m128i *)(w32 + 16));
    __m256i acc = _mm256_setzero_si256();
    acc = dot8_i8_i32_acc64(w8_0, xhad32 + 0, acc);
    acc = dot8_i8_i32_acc64(_mm_srli_si128(w8_0, 8), xhad32 + 8, acc);
    acc = dot8_i8_i32_acc64(w8_1, xhad32 + 16, acc);
    acc = dot8_i8_i32_acc64(_mm_srli_si128(w8_1, 8), xhad32 + 24, acc);
    return hsum256_epi64(acc);
#else
    int64_t dot = 0;
    for (int i = 0; i < 32; ++i) {
        dot += (int64_t)w32[i] * (int64_t)xhad32[i];
    }
    return dot;
#endif
}

GTN_INLINE int64_t dot_ternary5_group_i64(const uint8_t *t7, const int32_t *xhad32) {
#if GTN_HAS_AVX2
    int8_t tbuf[40];
    for (int m = 0; m < 7; ++m) {
        memcpy(tbuf + 5 * m, TRIT5_LUT[t7[m]], 8U);
    }
    __m128i w8_0 = _mm_loadu_si128((const __m128i *)(tbuf + 0));
    __m128i w8_1 = _mm_loadu_si128((const __m128i *)(tbuf + 16));
    __m256i acc = _mm256_setzero_si256();
    acc = dot8_i8_i32_acc64(w8_0, xhad32 + 0, acc);
    acc = dot8_i8_i32_acc64(_mm_srli_si128(w8_0, 8), xhad32 + 8, acc);
    acc = dot8_i8_i32_acc64(w8_1, xhad32 + 16, acc);
    acc = dot8_i8_i32_acc64(_mm_srli_si128(w8_1, 8), xhad32 + 24, acc);
    return hsum256_epi64(acc);
#else
    int64_t dot = 0;
    int t_idx = 0;
    for (int m = 0; m < 7; ++m) {
        const int8_t *row = TRIT5_LUT[t7[m]];
        for (int k = 0; k < 5 && t_idx < 32; ++k, ++t_idx) {
            dot += (int64_t)row[k] * (int64_t)xhad32[t_idx];
        }
    }
    return dot;
#endif
}

/* --------------------------------------------------------------------------
 * Batched Row-Reuse Matvec Kernels (Unpack Weights 1x per 32-Token Tile)
 * 100% Bit-Exact with Single-Token Evaluators.
 * -------------------------------------------------------------------------- */
#if GTN_HAS_AVX2
GTN_INLINE int64_t dot_w32_x32_avx2(__m128i w8_0, __m128i w8_1, const int32_t *xhad32) {
    __m256i acc = _mm256_setzero_si256();
    acc = dot8_i8_i32_acc64(w8_0, xhad32 + 0, acc);
    acc = dot8_i8_i32_acc64(_mm_srli_si128(w8_0, 8), xhad32 + 8, acc);
    acc = dot8_i8_i32_acc64(w8_1, xhad32 + 16, acc);
    acc = dot8_i8_i32_acc64(_mm_srli_si128(w8_1, 8), xhad32 + 24, acc);
    return hsum256_epi64(acc);
}
#endif

static void eval_q4g32_branch_batch(
    const uint8_t *payload, uint32_t rows, uint32_t n_groups, uint32_t cols_pad,
    const int32_t *x_had_batch, uint32_t nt,
    size_t row_stride, size_t branch_offset, int32_t *y_batch, uint32_t y_stride
) {
#if GTN_HAS_AVX2
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias8   = _mm_set1_epi8(8);
#endif
    int64_t acc[32];
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < nt; ++k) acc[k] = 0;
        const uint8_t *row_p = payload + (size_t)r * row_stride + branch_offset;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t *gp = row_p + (size_t)g * 20U;
            int64_t scale_q16 = (int64_t)rd_i32(gp);
            size_t g_off = (size_t)g * 32U;
#if GTN_HAS_AVX2
            __m128i packed = _mm_loadu_si128((const __m128i *)(gp + 4));
            __m128i lo = _mm_and_si128(packed, mask_lo);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
            __m128i w8_0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias8);
            __m128i w8_1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), bias8);
            for (uint32_t k = 0; k < nt; ++k) {
                int64_t dot = dot_w32_x32_avx2(w8_0, w8_1, x_had_batch + (size_t)k * cols_pad + g_off);
                acc[k] += dot * scale_q16;
            }
#else
            int8_t wbuf[32];
            for (int i = 0; i < 16; ++i) {
                uint8_t b = gp[4 + i];
                wbuf[2 * i]     = (int8_t)((int)(b & 0x0FU) - 8);
                wbuf[2 * i + 1] = (int8_t)((int)((b >> 4) & 0x0FU) - 8);
            }
            for (uint32_t k = 0; k < nt; ++k) {
                const int32_t *xp = x_had_batch + (size_t)k * cols_pad + g_off;
                int64_t dot = 0;
                for (int i = 0; i < 32; ++i) dot += (int64_t)wbuf[i] * (int64_t)xp[i];
                acc[k] += dot * scale_q16;
            }
#endif
        }
        for (uint32_t k = 0; k < nt; ++k) {
            y_batch[(size_t)k * y_stride + r] = (int32_t)asr64(acc[k], 16);
        }
    }
}

static void eval_q8g32_batch(
    const uint8_t *payload, uint32_t rows, uint32_t n_groups, uint32_t cols_pad,
    const int32_t *x_had_batch, uint32_t nt, int32_t *y_batch, uint32_t y_stride
) {
    size_t row_stride = (size_t)n_groups * 36U;
    int64_t acc[32];
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < nt; ++k) acc[k] = 0;
        const uint8_t *row_p = payload + (size_t)r * row_stride;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t *gp = row_p + (size_t)g * 36U;
            int64_t scale_q24 = (int64_t)rd_i32(gp);
            size_t g_off = (size_t)g * 32U;
#if GTN_HAS_AVX2
            __m128i w8_0 = _mm_loadu_si128((const __m128i *)(gp + 4));
            __m128i w8_1 = _mm_loadu_si128((const __m128i *)(gp + 20));
            for (uint32_t k = 0; k < nt; ++k) {
                int64_t dot = dot_w32_x32_avx2(w8_0, w8_1, x_had_batch + (size_t)k * cols_pad + g_off);
                acc[k] += asr64(dot * scale_q24, 8);
            }
#else
            const int8_t *w32 = (const int8_t *)(gp + 4);
            for (uint32_t k = 0; k < nt; ++k) {
                const int32_t *xp = x_had_batch + (size_t)k * cols_pad + g_off;
                int64_t dot = 0;
                for (int i = 0; i < 32; ++i) dot += (int64_t)w32[i] * (int64_t)xp[i];
                acc[k] += asr64(dot * scale_q24, 8);
            }
#endif
        }
        for (uint32_t k = 0; k < nt; ++k) {
            y_batch[(size_t)k * y_stride + r] = (int32_t)asr64(acc[k], 16);
        }
    }
}

static void eval_ternary5_batch(
    const uint8_t *payload, uint32_t rows, uint32_t n_groups, uint32_t cols_pad,
    const int32_t *x_had_batch, uint32_t nt, int32_t *y_batch, uint32_t y_stride
) {
    size_t row_stride = (size_t)n_groups * 11U;
    int64_t acc[32];
    int8_t tbuf[40];
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < nt; ++k) acc[k] = 0;
        const uint8_t *row_p = payload + (size_t)r * row_stride;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t *gp = row_p + (size_t)g * 11U;
            int64_t scale_q16 = (int64_t)rd_i32(gp);
            size_t g_off = (size_t)g * 32U;
            for (int m = 0; m < 7; ++m) {
                memcpy(tbuf + 5 * m, TRIT5_LUT[gp[4 + m]], 8U);
            }
#if GTN_HAS_AVX2
            __m128i w8_0 = _mm_loadu_si128((const __m128i *)(tbuf + 0));
            __m128i w8_1 = _mm_loadu_si128((const __m128i *)(tbuf + 16));
            for (uint32_t k = 0; k < nt; ++k) {
                int64_t dot = dot_w32_x32_avx2(w8_0, w8_1, x_had_batch + (size_t)k * cols_pad + g_off);
                acc[k] += dot * scale_q16;
            }
#else
            for (uint32_t k = 0; k < nt; ++k) {
                const int32_t *xp = x_had_batch + (size_t)k * cols_pad + g_off;
                int64_t dot = 0;
                for (int i = 0; i < 32; ++i) dot += (int64_t)tbuf[i] * (int64_t)xp[i];
                acc[k] += dot * scale_q16;
            }
#endif
        }
        for (uint32_t k = 0; k < nt; ++k) {
            y_batch[(size_t)k * y_stride + r] = (int32_t)asr64(acc[k], 16);
        }
    }
}

/* --------------------------------------------------------------------------
 * Matrix-Vector Evaluators (All 6 GenomicTensor v1.0 Codecs)
 * -------------------------------------------------------------------------- */
static void eval_q4g32_branch(
    const uint8_t *payload, uint32_t rows, uint32_t n_groups,
    const int32_t *x_had, size_t row_stride, size_t branch_offset, int32_t *y_out
) {
    for (uint32_t r = 0; r < rows; ++r) {
        int64_t acc = 0;
        const uint8_t *row_p = payload + (size_t)r * row_stride + branch_offset;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t *gp = row_p + (size_t)g * 20U;
            int32_t scale_q16 = rd_i32(gp);
            int64_t dot = dot_q4g32_group_i64(gp + 4, x_had + (size_t)g * 32U);
            acc += dot * (int64_t)scale_q16;
        }
        y_out[r] = (int32_t)asr64(acc, 16);
    }
}

static void eval_q8g32(
    const uint8_t *payload, uint32_t rows, uint32_t n_groups,
    const int32_t *x_had, int32_t *y_out
) {
    size_t row_stride = (size_t)n_groups * 36U;
    for (uint32_t r = 0; r < rows; ++r) {
        int64_t acc = 0;
        const uint8_t *row_p = payload + (size_t)r * row_stride;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t *gp = row_p + (size_t)g * 36U;
            int32_t scale_q24 = rd_i32(gp);
            int64_t dot = dot_q8g32_group_i64((const int8_t *)(gp + 4), x_had + (size_t)g * 32U);
            acc += asr64(dot * (int64_t)scale_q24, 8);
        }
        y_out[r] = (int32_t)asr64(acc, 16);
    }
}

static void eval_ternary5(
    const uint8_t *payload, uint32_t rows, uint32_t n_groups,
    const int32_t *x_had, int32_t *y_out
) {
    size_t row_stride = (size_t)n_groups * 11U;
    for (uint32_t r = 0; r < rows; ++r) {
        int64_t acc = 0;
        const uint8_t *row_p = payload + (size_t)r * row_stride;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t *gp = row_p + (size_t)g * 11U;
            int32_t scale_q16 = rd_i32(gp);
            int64_t dot = dot_ternary5_group_i64(gp + 4, x_had + (size_t)g * 32U);
            acc += dot * (int64_t)scale_q16;
        }
        y_out[r] = (int32_t)asr64(acc, 16);
    }
}

static void eval_exact_q16_matvec(
    const uint8_t *payload, uint32_t rows, uint32_t cols,
    const int32_t *x_q16, int32_t *y_out
) {
    for (uint32_t r = 0; r < rows; ++r) {
        int64_t acc = 0;
        const uint8_t *row_p = payload + (size_t)r * (size_t)cols * 4U;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += (int64_t)rd_i32(row_p + (size_t)c * 4U) * (int64_t)x_q16[c];
        }
        y_out[r] = (int32_t)asr64(acc, 16);
    }
}

/* --------------------------------------------------------------------------
 * Unified Locus Matvec & Single-Row Embedding Decoder
 * -------------------------------------------------------------------------- */
typedef struct {
    int32_t signs_a_256[256];
    int32_t signs_b_256[256];
    int32_t signs_a_64[64];
    int32_t signs_b_64[64];
    int32_t signs_a_32[32];
    int32_t signs_b_32[32];
    uint32_t seed_primary;
    uint32_t seed_secondary;
} GtnSignCache;

static void gtn_sign_cache_init(GtnSignCache *sc, uint32_t seed_a, uint32_t seed_b) {
    sc->seed_primary = seed_a;
    sc->seed_secondary = seed_b;
    gen_rademacher_signs(sc->signs_a_256, 256U, seed_a);
    gen_rademacher_signs(sc->signs_b_256, 256U, seed_b);
    gen_rademacher_signs(sc->signs_a_64, 64U, seed_a);
    gen_rademacher_signs(sc->signs_b_64, 64U, seed_b);
    gen_rademacher_signs(sc->signs_a_32, 32U, seed_a);
    gen_rademacher_signs(sc->signs_b_32, 32U, seed_b);
}

static const int32_t *gtn_get_signs(const GtnSignCache *sc, uint32_t block_size, int secondary) {
    if (block_size == 256U) return secondary ? sc->signs_b_256 : sc->signs_a_256;
    if (block_size == 64U)  return secondary ? sc->signs_b_64  : sc->signs_a_64;
    if (block_size == 32U)  return secondary ? sc->signs_b_32  : sc->signs_a_32;
    return NULL;
}

/* Evaluate y[0..rows-1] = W @ x[0..cols-1] in exact Q16.16 */
static int gtn_locus_matvec(
    const GtnLocus *loc, const uint8_t *arena_ptr, const GtnSignCache *sc,
    const int32_t *x_q16, int32_t *y_out
) {
    const uint8_t *pdata = arena_ptr + loc->arena_offset;
    if (loc->codec_id == CODEC_EXACT_Q16) {
        eval_exact_q16_matvec(pdata, loc->rows, loc->cols, x_q16, y_out);
        return 1;
    }
    uint32_t cols_pad = loc->cols_padded;
    uint32_t blk = loc->block_size;
    uint32_t n_groups = cols_pad / 32U;

    /* Stack fast-path for standard EG2 dims (<= 4096), heap fallback otherwise */
    int32_t x_pad_stack[4096];
    int32_t x_had_a_stack[4096];
    int32_t *x_pad = (cols_pad <= 4096U) ? x_pad_stack : (int32_t *)malloc((size_t)cols_pad * sizeof(int32_t));
    int32_t *x_had_a = (cols_pad <= 4096U) ? x_had_a_stack : (int32_t *)malloc((size_t)cols_pad * sizeof(int32_t));
    if (!x_pad || !x_had_a) {
        if (cols_pad > 4096U) { free(x_pad); free(x_had_a); }
        return 0;
    }
    memcpy(x_pad, x_q16, (size_t)loc->cols * sizeof(int32_t));
    if (cols_pad > loc->cols) {
        memset(x_pad + loc->cols, 0, (size_t)(cols_pad - loc->cols) * sizeof(int32_t));
    }

    int32_t *dyn_signs_a = NULL;
    const int32_t *signs_a = gtn_get_signs(sc, blk, 0);
    if (!signs_a) {
        dyn_signs_a = (int32_t *)malloc((size_t)blk * sizeof(int32_t));
        gen_rademacher_signs(dyn_signs_a, blk, sc->seed_primary);
        signs_a = dyn_signs_a;
    }

    fwht_int32_vec(x_pad, x_had_a, cols_pad, blk, signs_a);

    if (loc->codec_id == CODEC_FWHT_Q4G32) {
        eval_q4g32_branch(pdata, loc->rows, n_groups, x_had_a, (size_t)n_groups * 20U, 0U, y_out);
    } else if (loc->codec_id == CODEC_FWHT_Q8G32) {
        eval_q8g32(pdata, loc->rows, n_groups, x_had_a, y_out);
    } else if (loc->codec_id == CODEC_FWHT_TERNARY5) {
        eval_ternary5(pdata, loc->rows, n_groups, x_had_a, y_out);
    } else if (loc->codec_id == CODEC_DUAL_CONSENSUS_Q4) {
        int32_t x_had_b_stack[4096];
        int32_t *x_had_b = (cols_pad <= 4096U) ? x_had_b_stack : (int32_t *)malloc((size_t)cols_pad * sizeof(int32_t));
        int32_t *y_a = (int32_t *)malloc((size_t)loc->rows * sizeof(int32_t));
        int32_t *y_b = (int32_t *)malloc((size_t)loc->rows * sizeof(int32_t));
        int32_t *dyn_signs_b = NULL;
        const int32_t *signs_b = gtn_get_signs(sc, blk, 1);
        if (!signs_b) {
            dyn_signs_b = (int32_t *)malloc((size_t)blk * sizeof(int32_t));
            gen_rademacher_signs(dyn_signs_b, blk, sc->seed_secondary);
            signs_b = dyn_signs_b;
        }
        fwht_int32_vec(x_pad, x_had_b, cols_pad, blk, signs_b);
        size_t single_row = (size_t)n_groups * 20U;
        eval_q4g32_branch(pdata, loc->rows, n_groups, x_had_a, single_row * 2U, 0U, y_a);
        eval_q4g32_branch(pdata, loc->rows, n_groups, x_had_b, single_row * 2U, single_row, y_b);
        for (uint32_t r = 0; r < loc->rows; ++r) {
            y_out[r] = (int32_t)asr64((int64_t)y_a[r] + (int64_t)y_b[r], 1);
        }
        free(dyn_signs_b);
        free(y_a);
        free(y_b);
        if (cols_pad > 4096U) free(x_had_b);
    } else {
        free(dyn_signs_a);
        if (cols_pad > 4096U) { free(x_pad); free(x_had_a); }
        return 0;
    }

    free(dyn_signs_a);
    if (cols_pad > 4096U) { free(x_pad); free(x_had_a); }
    return 1;
}

/* Batched matvec over S tokens: Y[t, 0..rows-1] = W @ X[t, 0..cols-1] (bit-exact) */
static int gtn_locus_matvec_batch(
    const GtnLocus *loc, const uint8_t *arena_ptr, const GtnSignCache *sc,
    const int32_t *x_batch, uint32_t x_stride, uint32_t seq_len,
    int32_t *y_batch, uint32_t y_stride
) {
    if (seq_len == 1U) {
        return gtn_locus_matvec(loc, arena_ptr, sc, x_batch, y_batch);
    }
    const uint8_t *pdata = arena_ptr + loc->arena_offset;
    if (loc->codec_id == CODEC_EXACT_Q16) {
        for (uint32_t t = 0; t < seq_len; ++t) {
            eval_exact_q16_matvec(pdata, loc->rows, loc->cols, x_batch + (size_t)t * x_stride,
                                  y_batch + (size_t)t * y_stride);
        }
        return 1;
    }

    uint32_t cols_pad = loc->cols_padded;
    uint32_t blk = loc->block_size;
    uint32_t n_groups = cols_pad / 32U;
    const int32_t *signs_a = gtn_get_signs(sc, blk, 0);
    const int32_t *signs_b = gtn_get_signs(sc, blk, 1);

    int32_t *x_pad = (int32_t *)malloc((size_t)cols_pad * sizeof(int32_t));
    int32_t *xh_a  = (int32_t *)malloc(32U * (size_t)cols_pad * sizeof(int32_t));
    int32_t *xh_b  = (loc->codec_id == CODEC_DUAL_CONSENSUS_Q4)
                         ? (int32_t *)malloc(32U * (size_t)cols_pad * sizeof(int32_t)) : NULL;
    int32_t *ya    = (loc->codec_id == CODEC_DUAL_CONSENSUS_Q4)
                         ? (int32_t *)malloc(32U * (size_t)loc->rows * sizeof(int32_t)) : NULL;
    int32_t *yb    = (loc->codec_id == CODEC_DUAL_CONSENSUS_Q4)
                         ? (int32_t *)malloc(32U * (size_t)loc->rows * sizeof(int32_t)) : NULL;

    for (uint32_t t0 = 0; t0 < seq_len; t0 += 32U) {
        uint32_t nt = (seq_len - t0 > 32U) ? 32U : (seq_len - t0);
        for (uint32_t k = 0; k < nt; ++k) {
            memcpy(x_pad, x_batch + (size_t)(t0 + k) * x_stride, (size_t)loc->cols * sizeof(int32_t));
            if (cols_pad > loc->cols) {
                memset(x_pad + loc->cols, 0, (size_t)(cols_pad - loc->cols) * sizeof(int32_t));
            }
            fwht_int32_vec(x_pad, xh_a + (size_t)k * cols_pad, cols_pad, blk, signs_a);
            if (xh_b) {
                fwht_int32_vec(x_pad, xh_b + (size_t)k * cols_pad, cols_pad, blk, signs_b);
            }
        }
        int32_t *y_tile = y_batch + (size_t)t0 * y_stride;
        if (loc->codec_id == CODEC_FWHT_Q4G32) {
            eval_q4g32_branch_batch(pdata, loc->rows, n_groups, cols_pad, xh_a, nt,
                                    (size_t)n_groups * 20U, 0U, y_tile, y_stride);
        } else if (loc->codec_id == CODEC_FWHT_Q8G32) {
            eval_q8g32_batch(pdata, loc->rows, n_groups, cols_pad, xh_a, nt, y_tile, y_stride);
        } else if (loc->codec_id == CODEC_FWHT_TERNARY5) {
            eval_ternary5_batch(pdata, loc->rows, n_groups, cols_pad, xh_a, nt, y_tile, y_stride);
        } else if (loc->codec_id == CODEC_DUAL_CONSENSUS_Q4) {
            size_t single = (size_t)n_groups * 20U;
            eval_q4g32_branch_batch(pdata, loc->rows, n_groups, cols_pad, xh_a, nt,
                                    single * 2U, 0U, ya, loc->rows);
            eval_q4g32_branch_batch(pdata, loc->rows, n_groups, cols_pad, xh_b, nt,
                                    single * 2U, single, yb, loc->rows);
            for (uint32_t k = 0; k < nt; ++k) {
                for (uint32_t r = 0; r < loc->rows; ++r) {
                    y_tile[(size_t)k * y_stride + r] = (int32_t)asr64(
                        (int64_t)ya[(size_t)k * loc->rows + r] + (int64_t)yb[(size_t)k * loc->rows + r], 1
                    );
                }
            }
        }
    }

    free(x_pad); free(xh_a); free(xh_b); free(ya); free(yb);
    return 1;
}

/* Decode a single row r of a matrix locus (e.g., embed_tokens) into Q16.16 out[0..cols-1] */
static int gtn_decode_row_q16(
    const GtnLocus *loc, const uint8_t *arena_ptr, const GtnSignCache *sc,
    uint32_t row_idx, int32_t *out_q16
) {
    if (row_idx >= loc->rows) return 0;
    const uint8_t *pdata = arena_ptr + loc->arena_offset;
    if (loc->codec_id == CODEC_EXACT_Q16) {
        const uint8_t *rp = pdata + (size_t)row_idx * (size_t)loc->cols * 4U;
        for (uint32_t c = 0; c < loc->cols; ++c) {
            out_q16[c] = rd_i32(rp + (size_t)c * 4U);
        }
        return 1;
    }

    uint32_t cols_pad = loc->cols_padded;
    uint32_t blk = loc->block_size;
    uint32_t n_groups = cols_pad / 32U;

    int32_t rot_a[4096];
    int32_t dec_a[4096];
    int32_t *rot_p = (cols_pad <= 4096U) ? rot_a : (int32_t *)malloc((size_t)cols_pad * sizeof(int32_t));
    int32_t *dec_p = (cols_pad <= 4096U) ? dec_a : (int32_t *)malloc((size_t)cols_pad * sizeof(int32_t));
    const int32_t *signs_a = gtn_get_signs(sc, blk, 0);

    if (loc->codec_id == CODEC_FWHT_Q4G32) {
        const uint8_t *row_p = pdata + (size_t)row_idx * (size_t)n_groups * 20U;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t *gp = row_p + (size_t)g * 20U;
            int32_t scale_q16 = rd_i32(gp);
            for (int i = 0; i < 16; ++i) {
                uint8_t b = gp[4 + i];
                int32_t q0 = (int32_t)(b & 0x0FU) - 8;
                int32_t q1 = (int32_t)((b >> 4) & 0x0FU) - 8;
                rot_p[g * 32U + 2U * (uint32_t)i]      = q0 * scale_q16;
                rot_p[g * 32U + 2U * (uint32_t)i + 1U] = q1 * scale_q16;
            }
        }
        ifwht_int32_vec(rot_p, dec_p, cols_pad, blk, signs_a);
        memcpy(out_q16, dec_p, (size_t)loc->cols * sizeof(int32_t));
    } else if (loc->codec_id == CODEC_FWHT_Q8G32) {
        const uint8_t *row_p = pdata + (size_t)row_idx * (size_t)n_groups * 36U;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t *gp = row_p + (size_t)g * 36U;
            int32_t scale_q24 = rd_i32(gp);
            const int8_t *w32 = (const int8_t *)(gp + 4);
            for (int i = 0; i < 32; ++i) {
                rot_p[g * 32U + (uint32_t)i] = (int32_t)asr64((int64_t)w32[i] * (int64_t)scale_q24, 8);
            }
        }
        ifwht_int32_vec(rot_p, dec_p, cols_pad, blk, signs_a);
        memcpy(out_q16, dec_p, (size_t)loc->cols * sizeof(int32_t));
    } else if (loc->codec_id == CODEC_FWHT_TERNARY5) {
        const uint8_t *row_p = pdata + (size_t)row_idx * (size_t)n_groups * 11U;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t *gp = row_p + (size_t)g * 11U;
            int32_t scale_q16 = rd_i32(gp);
            int t_idx = 0;
            for (int m = 0; m < 7; ++m) {
                const int8_t *trow = TRIT5_LUT[gp[4 + m]];
                for (int k = 0; k < 5 && t_idx < 32; ++k, ++t_idx) {
                    rot_p[g * 32U + (uint32_t)t_idx] = (int32_t)trow[k] * scale_q16;
                }
            }
        }
        ifwht_int32_vec(rot_p, dec_p, cols_pad, blk, signs_a);
        memcpy(out_q16, dec_p, (size_t)loc->cols * sizeof(int32_t));
    } else if (loc->codec_id == CODEC_DUAL_CONSENSUS_Q4) {
        size_t single = (size_t)n_groups * 20U;
        const uint8_t *row_a = pdata + (size_t)row_idx * single * 2U;
        const uint8_t *row_b = row_a + single;
        const int32_t *signs_b = gtn_get_signs(sc, blk, 1);
        int32_t *rot_b = (int32_t *)malloc((size_t)cols_pad * sizeof(int32_t));
        int32_t *dec_b = (int32_t *)malloc((size_t)cols_pad * sizeof(int32_t));
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t *gpa = row_a + (size_t)g * 20U;
            const uint8_t *gpb = row_b + (size_t)g * 20U;
            int32_t sa = rd_i32(gpa);
            int32_t sb = rd_i32(gpb);
            for (int i = 0; i < 16; ++i) {
                uint8_t ba = gpa[4 + i], bb = gpb[4 + i];
                rot_p[g * 32U + 2U * (uint32_t)i]      = ((int32_t)(ba & 0x0FU) - 8) * sa;
                rot_p[g * 32U + 2U * (uint32_t)i + 1U] = ((int32_t)((ba >> 4) & 0x0FU) - 8) * sa;
                rot_b[g * 32U + 2U * (uint32_t)i]      = ((int32_t)(bb & 0x0FU) - 8) * sb;
                rot_b[g * 32U + 2U * (uint32_t)i + 1U] = ((int32_t)((bb >> 4) & 0x0FU) - 8) * sb;
            }
        }
        ifwht_int32_vec(rot_p, dec_p, cols_pad, blk, signs_a);
        ifwht_int32_vec(rot_b, dec_b, cols_pad, blk, signs_b);
        for (uint32_t c = 0; c < loc->cols; ++c) {
            out_q16[c] = (int32_t)asr64((int64_t)dec_p[c] + (int64_t)dec_b[c], 1);
        }
        free(rot_b);
        free(dec_b);
    } else {
        if (cols_pad > 4096U) { free(rot_p); free(dec_p); }
        return 0;
    }

    if (cols_pad > 4096U) { free(rot_p); free(dec_p); }
    return 1;
}

/* Decode an EXACT_Q16 1-D vector or scalar locus directly into int32 buffer */
static int gtn_read_exact_vec(const GtnLocus *loc, const uint8_t *arena_ptr, int32_t *out_q16, uint32_t expected_len) {
    if (!loc || loc->codec_id != CODEC_EXACT_Q16) return 0;
    uint32_t n = loc->rows * loc->cols;
    if (n != expected_len || loc->payload_bytes < (uint64_t)expected_len * 4ULL) return 0;
    const uint8_t *p = arena_ptr + loc->arena_offset;
    for (uint32_t i = 0; i < expected_len; ++i) {
        out_q16[i] = rd_i32(p + (size_t)i * 4U);
    }
    return 1;
}

#endif /* GTN_CODECS_H */
