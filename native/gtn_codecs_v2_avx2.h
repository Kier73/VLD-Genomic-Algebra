/*
 * VLD Genomic-Algebra v1.1.0 — Zero-Float AVX2 v2 & Scalar Codec Kernels
 *
 * Strictly integer-only (SAVCE Zero-Float Purity: FP_COMPUTE_COUNT == 0).
 * Implements:
 *   - 2 KB L1 LUT FWHT_TERNARY5 (256 x 8 int8_t = 2048 bytes, zero division)
 *   - vpshufb (_mm256_shuffle_epi8) FWHT_Q4G32 & DUAL_CONSENSUS_Q4
 *   - FWHT_Q8G32 (vpmovsxbw + vpmaddwd)
 *   - EXACT_Q16 scalar reference
 *
 * All kernels are bit-exact with Python Q16.16 reference (gtn_container.py).
 */

#ifndef GTN_CODECS_V2_AVX2_H
#define GTN_CODECS_V2_AVX2_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define GTN_CODEC_ABSORBED_DPLUS    1U
#define GTN_CODEC_FWHT_Q4G32        2U
#define GTN_CODEC_FWHT_TERNARY5     3U
#define GTN_CODEC_DUAL_CONSENSUS_Q4 4U
#define GTN_CODEC_EXACT_Q16         5U
#define GTN_CODEC_FWHT_Q8G32        6U

static inline int16_t gtn_clamp_i16(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

static inline int32_t gtn_clamp_i32(int64_t v) {
    if (v > 2147483647LL) return 2147483647;
    if (v < -2147483648LL) return (int32_t)(-2147483647LL - 1LL);
    return (int32_t)v;
}

static inline int32_t gtn_load_i32_le(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0]
               | ((uint32_t)p[1] << 8)
               | ((uint32_t)p[2] << 16)
               | ((uint32_t)p[3] << 24);
    return (int32_t)u;
}

#ifndef GTN_ALIGNAS
#if defined(_MSC_VER)
#define GTN_ALIGNAS(n) __declspec(align(n))
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define GTN_ALIGNAS(n) _Alignas(n)
#else
#define GTN_ALIGNAS(n) __attribute__((aligned(n)))
#endif
#endif

/* 2 KB L1-resident LUT for FWHT_TERNARY5 (256 x 8 bytes = 2048 bytes exact) */
static GTN_ALIGNAS(64) int8_t gtn_t5_lut[256][8];
static int gtn_t5_lut_ready = 0;

static inline void gtn_init_ternary5_lut(void) {
    if (gtn_t5_lut_ready) return;
    for (int b = 0; b < 256; ++b) {
        int v = (b < 243) ? b : 0;
        for (int t = 0; t < 5; ++t) {
            gtn_t5_lut[b][t] = (int8_t)((v % 3) - 1);
            v /= 3;
        }
        gtn_t5_lut[b][5] = 0;
        gtn_t5_lut[b][6] = 0;
        gtn_t5_lut[b][7] = 0;
    }
    gtn_t5_lut_ready = 1;
}

static inline void gtn_quantize_x_q16_to_i16(const int32_t *x_q16, int16_t *x16, uint32_t cols) {
    for (uint32_t j = 0; j < cols; ++j) {
        x16[j] = gtn_clamp_i16(x_q16[j] >> 4);
    }
}

#if defined(__AVX2__)
static inline int32_t gtn_hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}
#endif

/* ==================== 1. FWHT_Q8G32 ==================== */

static inline void gtn_gemv_q8g32_scalar_range(
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols
) {
    uint32_t groups = cols >> 5;
    size_t row_stride = (size_t)groups * 36U;
    for (uint32_t m = row_start; m < row_end; ++m) {
        const uint8_t *row_ptr = payload + (size_t)m * row_stride;
        int64_t acc = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint8_t *gp = row_ptr + (size_t)g * 36U;
            int32_t scale = gtn_load_i32_le(gp);
            const int8_t *w = (const int8_t *)(gp + 4);
            const int16_t *xg = x16 + (g << 5);
            int32_t gdot = 0;
            for (int i = 0; i < 32; ++i) {
                gdot += (int32_t)w[i] * (int32_t)xg[i];
            }
            acc += (int64_t)gdot * (int64_t)scale;
        }
        y_q16[m] = gtn_clamp_i32(acc >> 12);
    }
}

static inline void gtn_gemv_q8g32_avx2_range(
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols
) {
#if defined(__AVX2__)
    uint32_t groups = cols >> 5;
    size_t row_stride = (size_t)groups * 36U;
    for (uint32_t m = row_start; m < row_end; ++m) {
        const uint8_t *row_ptr = payload + (size_t)m * row_stride;
        int64_t acc = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint8_t *gp = row_ptr + (size_t)g * 36U;
            int32_t scale = gtn_load_i32_le(gp);
            const uint8_t *w = gp + 4;
            const int16_t *xg = x16 + (g << 5);

            __m128i w_lo8 = _mm_loadu_si128((const __m128i *)w);
            __m128i w_hi8 = _mm_loadu_si128((const __m128i *)(w + 16));
            __m256i w_lo16 = _mm256_cvtepi8_epi16(w_lo8);
            __m256i w_hi16 = _mm256_cvtepi8_epi16(w_hi8);

            __m256i x_lo16 = _mm256_loadu_si256((const __m256i *)xg);
            __m256i x_hi16 = _mm256_loadu_si256((const __m256i *)(xg + 16));

            __m256i prod0 = _mm256_madd_epi16(w_lo16, x_lo16);
            __m256i prod1 = _mm256_madd_epi16(w_hi16, x_hi16);
            int32_t gdot = gtn_hsum_epi32_avx2(_mm256_add_epi32(prod0, prod1));
            acc += (int64_t)gdot * (int64_t)scale;
        }
        y_q16[m] = gtn_clamp_i32(acc >> 12);
    }
#else
    gtn_gemv_q8g32_scalar_range(payload, x16, y_q16, row_start, row_end, cols);
#endif
}

/* ==================== 2. FWHT_Q4G32 (vpshufb) ==================== */

static inline void gtn_gemv_q4g32_scalar_range(
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols
) {
    uint32_t groups = cols >> 5;
    size_t row_stride = (size_t)groups * 20U;
    for (uint32_t m = row_start; m < row_end; ++m) {
        const uint8_t *row_ptr = payload + (size_t)m * row_stride;
        int64_t acc = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint8_t *gp = row_ptr + (size_t)g * 20U;
            int32_t scale = gtn_load_i32_le(gp);
            const uint8_t *p = gp + 4;
            const int16_t *xg = x16 + (g << 5);
            int32_t gdot = 0;
            for (int j = 0; j < 16; ++j) {
                uint8_t pb = p[j];
                int32_t w0 = (int32_t)(pb & 0x0FU) - 8;
                int32_t w1 = (int32_t)((pb >> 4) & 0x0FU) - 8;
                gdot += w0 * (int32_t)xg[j * 2] + w1 * (int32_t)xg[j * 2 + 1];
            }
            acc += (int64_t)gdot * (int64_t)scale;
        }
        y_q16[m] = gtn_clamp_i32(acc >> 12);
    }
}

static inline void gtn_gemv_q4g32_avx2_range(
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols
) {
#if defined(__AVX2__)
    /* 16-byte signed nibble LUT: nibble [0..15] -> [-8..+7] via vpshufb */
    const __m256i q4_lut = _mm256_setr_epi8(
        -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7,
        -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7
    );
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    uint32_t groups = cols >> 5;
    size_t row_stride = (size_t)groups * 20U;
    for (uint32_t m = row_start; m < row_end; ++m) {
        const uint8_t *row_ptr = payload + (size_t)m * row_stride;
        int64_t acc = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint8_t *gp = row_ptr + (size_t)g * 20U;
            int32_t scale = gtn_load_i32_le(gp);
            const int16_t *xg = x16 + (g << 5);

            __m128i packed = _mm_loadu_si128((const __m128i *)(gp + 4));
            __m128i lo_nib = _mm_and_si128(packed, mask_lo);
            __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);

            /* Interleave even (lo_nib) and odd (hi_nib) back to 32 contiguous bytes */
            __m128i idx_0_15  = _mm_unpacklo_epi8(lo_nib, hi_nib);
            __m128i idx_16_31 = _mm_unpackhi_epi8(lo_nib, hi_nib);
            __m256i idx_32 = _mm256_set_m128i(idx_16_31, idx_0_15);

            /* Single vpshufb decodes all 32 nibbles to signed int8 [-8..+7] */
            __m256i w_s8 = _mm256_shuffle_epi8(q4_lut, idx_32);

            __m256i w_lo16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w_s8));
            __m256i w_hi16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w_s8, 1));

            __m256i x_lo16 = _mm256_loadu_si256((const __m256i *)xg);
            __m256i x_hi16 = _mm256_loadu_si256((const __m256i *)(xg + 16));

            __m256i prod0 = _mm256_madd_epi16(w_lo16, x_lo16);
            __m256i prod1 = _mm256_madd_epi16(w_hi16, x_hi16);
            int32_t gdot = gtn_hsum_epi32_avx2(_mm256_add_epi32(prod0, prod1));
            acc += (int64_t)gdot * (int64_t)scale;
        }
        y_q16[m] = gtn_clamp_i32(acc >> 12);
    }
#else
    gtn_gemv_q4g32_scalar_range(payload, x16, y_q16, row_start, row_end, cols);
#endif
}

/* ==================== 3. DUAL_CONSENSUS_Q4 (vpshufb) ==================== */

static inline void gtn_gemv_dual_q4_scalar_range(
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols
) {
    uint32_t groups = cols >> 5;
    size_t row_stride = (size_t)groups * 40U;
    for (uint32_t m = row_start; m < row_end; ++m) {
        const uint8_t *row_ptr = payload + (size_t)m * row_stride;
        int64_t acc = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint8_t *gp = row_ptr + (size_t)g * 40U;
            int32_t scale_a = gtn_load_i32_le(gp);
            int32_t scale_b = gtn_load_i32_le(gp + 20);
            const uint8_t *pa = gp + 4;
            const uint8_t *pb = gp + 24;
            const int16_t *xg = x16 + (g << 5);
            int32_t dot_a = 0;
            int32_t dot_b = 0;
            for (int j = 0; j < 16; ++j) {
                uint8_t ba = pa[j];
                dot_a += ((int32_t)(ba & 0x0FU) - 8) * (int32_t)xg[j * 2]
                       + ((int32_t)((ba >> 4) & 0x0FU) - 8) * (int32_t)xg[j * 2 + 1];
                uint8_t bb = pb[j];
                dot_b += ((int32_t)(bb & 0x0FU) - 8) * (int32_t)xg[j * 2]
                       + ((int32_t)((bb >> 4) & 0x0FU) - 8) * (int32_t)xg[j * 2 + 1];
            }
            acc += (int64_t)dot_a * (int64_t)scale_a + (int64_t)dot_b * (int64_t)scale_b;
        }
        y_q16[m] = gtn_clamp_i32(acc >> 12);
    }
}

static inline void gtn_gemv_dual_q4_avx2_range(
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols
) {
#if defined(__AVX2__)
    const __m256i q4_lut = _mm256_setr_epi8(
        -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7,
        -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7
    );
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    uint32_t groups = cols >> 5;
    size_t row_stride = (size_t)groups * 40U;
    for (uint32_t m = row_start; m < row_end; ++m) {
        const uint8_t *row_ptr = payload + (size_t)m * row_stride;
        int64_t acc = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint8_t *gp = row_ptr + (size_t)g * 40U;
            int32_t scale_a = gtn_load_i32_le(gp);
            int32_t scale_b = gtn_load_i32_le(gp + 20);
            const int16_t *xg = x16 + (g << 5);
            __m256i x_lo16 = _mm256_loadu_si256((const __m256i *)xg);
            __m256i x_hi16 = _mm256_loadu_si256((const __m256i *)(xg + 16));

            /* Stream A via vpshufb */
            __m128i pack_a = _mm_loadu_si128((const __m128i *)(gp + 4));
            __m128i loa = _mm_and_si128(pack_a, mask_lo);
            __m128i hia = _mm_and_si128(_mm_srli_epi16(pack_a, 4), mask_lo);
            __m256i idxa = _mm256_set_m128i(_mm_unpackhi_epi8(loa, hia), _mm_unpacklo_epi8(loa, hia));
            __m256i wa = _mm256_shuffle_epi8(q4_lut, idxa);
            int32_t dot_a = gtn_hsum_epi32_avx2(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(wa)), x_lo16),
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(wa, 1)), x_hi16)
            ));

            /* Stream B via vpshufb */
            __m128i pack_b = _mm_loadu_si128((const __m128i *)(gp + 24));
            __m128i lob = _mm_and_si128(pack_b, mask_lo);
            __m128i hib = _mm_and_si128(_mm_srli_epi16(pack_b, 4), mask_lo);
            __m256i idxb = _mm256_set_m128i(_mm_unpackhi_epi8(lob, hib), _mm_unpacklo_epi8(lob, hib));
            __m256i wb = _mm256_shuffle_epi8(q4_lut, idxb);
            int32_t dot_b = gtn_hsum_epi32_avx2(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(wb)), x_lo16),
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(wb, 1)), x_hi16)
            ));

            acc += (int64_t)dot_a * (int64_t)scale_a + (int64_t)dot_b * (int64_t)scale_b;
        }
        y_q16[m] = gtn_clamp_i32(acc >> 12);
    }
#else
    gtn_gemv_dual_q4_scalar_range(payload, x16, y_q16, row_start, row_end, cols);
#endif
}

/* ==================== 4. FWHT_TERNARY5 (2 KB L1 LUT) ==================== */

static inline void gtn_gemv_ternary5_scalar_range(
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols
) {
    gtn_init_ternary5_lut();
    uint32_t groups = cols >> 5;
    size_t row_stride = (size_t)groups * 11U;
    for (uint32_t m = row_start; m < row_end; ++m) {
        const uint8_t *row_ptr = payload + (size_t)m * row_stride;
        int64_t acc = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint8_t *gp = row_ptr + (size_t)g * 11U;
            int32_t scale = gtn_load_i32_le(gp);
            const uint8_t *p = gp + 4;
            const int16_t *xg = x16 + (g << 5);
            int32_t gdot = 0;
            int idx = 0;
            for (int b = 0; b < 6; ++b) {
                const int8_t *tr = gtn_t5_lut[p[b]];
                gdot += (int32_t)tr[0] * (int32_t)xg[idx + 0]
                      + (int32_t)tr[1] * (int32_t)xg[idx + 1]
                      + (int32_t)tr[2] * (int32_t)xg[idx + 2]
                      + (int32_t)tr[3] * (int32_t)xg[idx + 3]
                      + (int32_t)tr[4] * (int32_t)xg[idx + 4];
                idx += 5;
            }
            const int8_t *tr6 = gtn_t5_lut[p[6]];
            gdot += (int32_t)tr6[0] * (int32_t)xg[30]
                  + (int32_t)tr6[1] * (int32_t)xg[31];
            acc += (int64_t)gdot * (int64_t)scale;
        }
        y_q16[m] = gtn_clamp_i32(acc >> 12);
    }
}

static inline void gtn_gemv_ternary5_avx2_range(
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols
) {
#if defined(__AVX2__)
    gtn_init_ternary5_lut();
    uint32_t groups = cols >> 5;
    size_t row_stride = (size_t)groups * 11U;
    for (uint32_t m = row_start; m < row_end; ++m) {
        const uint8_t *row_ptr = payload + (size_t)m * row_stride;
        int64_t acc = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint8_t *gp = row_ptr + (size_t)g * 11U;
            int32_t scale = gtn_load_i32_le(gp);
            const uint8_t *p = gp + 4;
            const int16_t *xg = x16 + (g << 5);

            GTN_ALIGNAS(32) int8_t wbuf[32];
            memcpy(wbuf +  0, gtn_t5_lut[p[0]], 5);
            memcpy(wbuf +  5, gtn_t5_lut[p[1]], 5);
            memcpy(wbuf + 10, gtn_t5_lut[p[2]], 5);
            memcpy(wbuf + 15, gtn_t5_lut[p[3]], 5);
            memcpy(wbuf + 20, gtn_t5_lut[p[4]], 5);
            memcpy(wbuf + 25, gtn_t5_lut[p[5]], 5);
            wbuf[30] = gtn_t5_lut[p[6]][0];
            wbuf[31] = gtn_t5_lut[p[6]][1];

            __m256i w_lo16 = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)wbuf));
            __m256i w_hi16 = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wbuf + 16)));
            __m256i x_lo16 = _mm256_loadu_si256((const __m256i *)xg);
            __m256i x_hi16 = _mm256_loadu_si256((const __m256i *)(xg + 16));

            __m256i prod0 = _mm256_madd_epi16(w_lo16, x_lo16);
            __m256i prod1 = _mm256_madd_epi16(w_hi16, x_hi16);
            int32_t gdot = gtn_hsum_epi32_avx2(_mm256_add_epi32(prod0, prod1));
            acc += (int64_t)gdot * (int64_t)scale;
        }
        y_q16[m] = gtn_clamp_i32(acc >> 12);
    }
#else
    gtn_gemv_ternary5_scalar_range(payload, x16, y_q16, row_start, row_end, cols);
#endif
}

/* ==================== 5. EXACT_Q16 ==================== */

static inline void gtn_gemv_exact_q16_range(
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols
) {
    size_t row_stride = (size_t)cols * 4U;
    for (uint32_t m = row_start; m < row_end; ++m) {
        const uint8_t *row_ptr = payload + (size_t)m * row_stride;
        int64_t acc = 0;
        for (uint32_t j = 0; j < cols; ++j) {
            int32_t w = gtn_load_i32_le(row_ptr + (size_t)j * 4U);
            acc += (int64_t)w * (int64_t)x16[j];
        }
        y_q16[m] = gtn_clamp_i32(acc >> 12);
    }
}

static inline void gtn_gemv_dispatch_range(
    uint32_t codec_id,
    int use_avx2,
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols
) {
    switch (codec_id) {
        case GTN_CODEC_FWHT_Q8G32:
            if (use_avx2) gtn_gemv_q8g32_avx2_range(payload, x16, y_q16, row_start, row_end, cols);
            else gtn_gemv_q8g32_scalar_range(payload, x16, y_q16, row_start, row_end, cols);
            break;
        case GTN_CODEC_FWHT_Q4G32:
            if (use_avx2) gtn_gemv_q4g32_avx2_range(payload, x16, y_q16, row_start, row_end, cols);
            else gtn_gemv_q4g32_scalar_range(payload, x16, y_q16, row_start, row_end, cols);
            break;
        case GTN_CODEC_DUAL_CONSENSUS_Q4:
            if (use_avx2) gtn_gemv_dual_q4_avx2_range(payload, x16, y_q16, row_start, row_end, cols);
            else gtn_gemv_dual_q4_scalar_range(payload, x16, y_q16, row_start, row_end, cols);
            break;
        case GTN_CODEC_FWHT_TERNARY5:
            if (use_avx2) gtn_gemv_ternary5_avx2_range(payload, x16, y_q16, row_start, row_end, cols);
            else gtn_gemv_ternary5_scalar_range(payload, x16, y_q16, row_start, row_end, cols);
            break;
        case GTN_CODEC_EXACT_Q16:
            gtn_gemv_exact_q16_range(payload, x16, y_q16, row_start, row_end, cols);
            break;
        default:
            for (uint32_t m = row_start; m < row_end; ++m) y_q16[m] = 0;
            break;
    }
}

#endif /* GTN_CODECS_V2_AVX2_H */
