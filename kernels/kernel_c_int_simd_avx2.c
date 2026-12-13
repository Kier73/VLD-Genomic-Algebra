/* ============================================================================
 * Kernel C — Integer-Only SIMD AVX2 C11 (epi8/epi16/epi32 ONLY, 0 FP Insts)
 * Compiled with: gcc -O3 -mavx2 -mno-80387
 * Uses strictly integer AVX2 vector instructions:
 *   vpaddd, vpsubd, vpmaddwd, vpmovsxbw, vpunpcklbw, vpunpckhbw, vpand, vpsrlw,
 *   vpminsd, vpmaxsd, vpsrad — ZERO floating-point instructions!
 * ============================================================================ */
#include <immintrin.h>
#include "vld_common.h"

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    __m128i s2 = _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2));
    s = _mm_add_epi32(s, s2);
    __m128i s3 = _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1));
    s = _mm_add_epi32(s, s3);
    return _mm_cvtsi128_si32(s);
}

static void kernel_fwht256(int32_t *x) {
    /* Strides 1, 2, 4: scalar/fast L1 butterfly */
    for (int len = 1; len < 8; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 256; i += step) {
            for (int j = 0; j < len; j++) {
                int32_t a = x[i + j];
                int32_t b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    /* Strides 8, 16, 32, 64, 128: AVX2 8-wide epi32 butterflies */
    for (int len = 8; len < 256; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 256; i += step) {
            for (int j = 0; j < len; j += 8) {
                __m256i va = _mm256_loadu_si256((const __m256i *)(x + i + j));
                __m256i vb = _mm256_loadu_si256((const __m256i *)(x + i + j + len));
                _mm256_storeu_si256((__m256i *)(x + i + j),       _mm256_add_epi32(va, vb));
                _mm256_storeu_si256((__m256i *)(x + i + j + len), _mm256_sub_epi32(va, vb));
            }
        }
    }
    /* Shift >> 4 and clamp to [-4096, 4096] with AVX2 epi32 */
    __m256i vlo = _mm256_set1_epi32(-4096);
    __m256i vhi = _mm256_set1_epi32(4096);
    for (int i = 0; i < 256; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        v = _mm256_srai_epi32(v, 4);
        v = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, v));
        _mm256_storeu_si256((__m256i *)(x + i), v);
    }
}

/* Pre-pack int32_t x[cols] (bounded in [-4096, 4096]) into int16_t x16[cols] */
static inline void pack_x_i32_to_i16(const int32_t *x, int16_t *x16, int cols) {
    int i = 0;
    for (; i + 15 < cols; i += 16) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(x + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(x + i + 8));
        /* packs_epi32 interleaves 128-bit lanes; permute4x64 restores linear order */
        __m256i p = _mm256_packs_epi32(a, b);
        p = _mm256_permute4x64_epi64(p, _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_storeu_si256((__m256i *)(x16 + i), p);
    }
    for (; i < cols; i++) {
        x16[i] = (int16_t)x[i];
    }
}

static void kernel_trit5_gemv(const trit5_mat_t *w, const int32_t *x, int32_t *y, int shift) {
    const int rows = w->rows;
    const int cols = w->cols;
    const int stride = w->stride_bytes;

    /* Pack x once per GEMV into L1-resident int16 buffer (padded to multiple of 32) */
    int16_t x16[EG2_D_FF + 32];
    pack_x_i32_to_i16(x, x16, cols);
    int pad_cols = (cols + 31) & ~31;
    for (int i = cols; i < pad_cols; i++) x16[i] = 0;

    /* L1-resident unpacked trit buffer for 1 row (padded for 8-byte LUT stores) */
    int8_t tbuf[EG2_D_FF + 32];
    /* Clear tail padding beyond cols */
    for (int i = cols; i < pad_cols; i++) tbuf[i] = 0;

    for (int r = 0; r < rows; r++) {
        const uint8_t *row_p = w->packed + (size_t)r * (size_t)stride;

        /* Ultra-fast branchless 5-trit/byte LUT unpack using 64-bit stores into L1 */
        int k = 0;
        for (int b = 0; b < stride; b++, k += 5) {
            uint64_t chunk;
            memcpy(&chunk, VLD_TRIT5_LUT[row_p[b]], 8);
            memcpy(tbuf + k, &chunk, 8);
        }
        /* Zero out any extra trits written past cols in the last byte */
        for (int i = cols; i < pad_cols; i++) tbuf[i] = 0;

        /* AVX2 32-trits/iter integer dot product using vpmovsxbw + vpmaddwd + vpaddd */
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (int i = 0; i < pad_cols; i += 32) {
            __m128i t8_0  = _mm_loadu_si128((const __m128i *)(tbuf + i));
            __m128i t8_1  = _mm_loadu_si128((const __m128i *)(tbuf + i + 16));
            __m256i t16_0 = _mm256_cvtepi8_epi16(t8_0);
            __m256i t16_1 = _mm256_cvtepi8_epi16(t8_1);
            __m256i x16_0 = _mm256_loadu_si256((const __m256i *)(x16 + i));
            __m256i x16_1 = _mm256_loadu_si256((const __m256i *)(x16 + i + 16));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(x16_0, t16_0));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(x16_1, t16_1));
        }
        int32_t acc = hsum256_epi32(_mm256_add_epi32(acc0, acc1));
        y[r] = vld_clamp32(acc >> shift, -4096, 4096);
    }
}

static void kernel_q4_g32_gemv(const q4_mat_t *w, const int32_t *x, int32_t *y, int shift) {
    const int rows = w->rows;
    const int cols = w->cols;
    const int ngroups = cols / Q4_GROUP_SIZE;
    const int row_bytes = cols / 2;

    int16_t x16[EG2_D_FF];
    pack_x_i32_to_i16(x, x16, cols);

    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias8   = _mm_set1_epi8(8);

    for (int r = 0; r < rows; r++) {
        const uint8_t *rp = w->packed + (size_t)r * (size_t)row_bytes;
        const int16_t *sp = w->scales + (size_t)r * (size_t)ngroups;
        int32_t acc = 0;
        for (int g = 0; g < ngroups; g++) {
            /* Load 16 packed bytes -> 32 4-bit nibbles */
            __m128i packed = _mm_loadu_si128((const __m128i *)(rp + g * 16));
            __m128i lo = _mm_and_si128(packed, mask_lo);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);

            /* Interleave lo[i], hi[i] -> exact [0..15] and [16..31] weight order */
            __m128i w8_0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias8);
            __m128i w8_1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), bias8);

            /* Sign-extend to 16-bit and vpmaddwd against x16 */
            __m256i w16_0 = _mm256_cvtepi8_epi16(w8_0);
            __m256i w16_1 = _mm256_cvtepi8_epi16(w8_1);
            __m256i x16_0 = _mm256_loadu_si256((const __m256i *)(x16 + g * 32));
            __m256i x16_1 = _mm256_loadu_si256((const __m256i *)(x16 + g * 32 + 16));

            __m256i prod = _mm256_add_epi32(
                _mm256_madd_epi16(x16_0, w16_0),
                _mm256_madd_epi16(x16_1, w16_1)
            );
            int32_t gsum = hsum256_epi32(prod);
            acc += (gsum * (int32_t)sp[g]) >> 4;
        }
        y[r] = vld_clamp32(acc >> shift, -4096, 4096);
    }
}

#include "vld_pipeline.h"

int main(int argc, char **argv) {
    return vld_driver_main("Kernel_C_Int_SIMD_AVX2_C11", argc, argv);
}
