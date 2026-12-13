/* ============================================================================
 * Kernel B — Branchless Scalar Integer C11 (100% Zero-Float, Zero-SIMD)
 * Compiled with: gcc -O3 -mno-sse -mno-sse2 -mno-avx -mno-80387
 * Replaces trit branches with branchless sign-mask arithmetic:
 *   is_nz = -(t & 1); neg_mask = t >> 31; term = ((x & is_nz) ^ neg_mask) - neg_mask
 * plus 5-trit/byte LUT unrolling.
 * ============================================================================ */
#include "vld_common.h"

static inline int32_t branchless_trit_term(int32_t x, int32_t t) {
    /* t in {-1, 0, +1}:
     *   t = +1 -> is_nz = -1, mask =  0 -> (x ^ 0) - 0 = +x
     *   t =  0 -> is_nz =  0, mask =  0 -> (0 ^ 0) - 0 =  0
     *   t = -1 -> is_nz = -1, mask = -1 -> (x ^ -1) - (-1) = -x
     */
    int32_t is_nz = -(t & 1);
    int32_t mask  = t >> 31;
    return ((x & is_nz) ^ mask) - mask;
}

static void kernel_fwht256(int32_t *x) {
    for (int len = 1; len < 256; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 256; i += step) {
            int32_t *p0 = x + i;
            int32_t *p1 = x + i + len;
            for (int j = 0; j < len; j++) {
                int32_t a = p0[j];
                int32_t b = p1[j];
                p0[j] = a + b;
                p1[j] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; i++) {
        int32_t v = x[i] >> 4;
        /* Branchless clamp to [-4096, 4096] */
        int32_t d_hi = v - 4096;
        v = 4096 + (d_hi & (d_hi >> 31));
        int32_t d_lo = v + 4096;
        v = -4096 + (d_lo & ~(d_lo >> 31));
        x[i] = v;
    }
}

static void kernel_trit5_gemv(const trit5_mat_t *w, const int32_t *x, int32_t *y, int shift) {
    const int rows = w->rows;
    const int cols = w->cols;
    const int stride = w->stride_bytes;
    const int full_bytes = cols / 5;

    for (int r = 0; r < rows; r++) {
        const uint8_t *row_p = w->packed + (size_t)r * (size_t)stride;
        int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0, acc4 = 0;
        int k = 0;
        int b = 0;
        /* Unrolled 2 bytes (10 trits) per iteration using LUT + branchless sign-mask */
        for (; b + 1 < full_bytes; b += 2, k += 10) {
            const int8_t *lut0 = VLD_TRIT5_LUT[row_p[b]];
            const int8_t *lut1 = VLD_TRIT5_LUT[row_p[b + 1]];
            acc0 += branchless_trit_term(x[k + 0], (int32_t)lut0[0]);
            acc1 += branchless_trit_term(x[k + 1], (int32_t)lut0[1]);
            acc2 += branchless_trit_term(x[k + 2], (int32_t)lut0[2]);
            acc3 += branchless_trit_term(x[k + 3], (int32_t)lut0[3]);
            acc4 += branchless_trit_term(x[k + 4], (int32_t)lut0[4]);

            acc0 += branchless_trit_term(x[k + 5], (int32_t)lut1[0]);
            acc1 += branchless_trit_term(x[k + 6], (int32_t)lut1[1]);
            acc2 += branchless_trit_term(x[k + 7], (int32_t)lut1[2]);
            acc3 += branchless_trit_term(x[k + 8], (int32_t)lut1[3]);
            acc4 += branchless_trit_term(x[k + 9], (int32_t)lut1[4]);
        }
        int32_t acc = acc0 + acc1 + acc2 + acc3 + acc4;
        for (; b < full_bytes; b++, k += 5) {
            const int8_t *lut = VLD_TRIT5_LUT[row_p[b]];
            acc += branchless_trit_term(x[k + 0], (int32_t)lut[0]);
            acc += branchless_trit_term(x[k + 1], (int32_t)lut[1]);
            acc += branchless_trit_term(x[k + 2], (int32_t)lut[2]);
            acc += branchless_trit_term(x[k + 3], (int32_t)lut[3]);
            acc += branchless_trit_term(x[k + 4], (int32_t)lut[4]);
        }
        if (k < cols) {
            const int8_t *lut = VLD_TRIT5_LUT[row_p[b]];
            for (int t = 0; k < cols; t++, k++) {
                acc += branchless_trit_term(x[k], (int32_t)lut[t]);
            }
        }
        y[r] = vld_clamp32(acc >> shift, -4096, 4096);
    }
}

static void kernel_q4_g32_gemv(const q4_mat_t *w, const int32_t *x, int32_t *y, int shift) {
    const int rows = w->rows;
    const int cols = w->cols;
    const int ngroups = cols / Q4_GROUP_SIZE;
    const int row_bytes = cols / 2;
    for (int r = 0; r < rows; r++) {
        const uint8_t *rp = w->packed + (size_t)r * (size_t)row_bytes;
        const int16_t *sp = w->scales + (size_t)r * (size_t)ngroups;
        int32_t acc = 0;
        for (int g = 0; g < ngroups; g++) {
            const uint8_t *gp = rp + g * 16;
            const int32_t *xg = x + g * 32;
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int i = 0; i < 16; i += 2) {
                uint8_t b0 = gp[i];
                uint8_t b1 = gp[i + 1];
                s0 += ((int32_t)(b0 & 0x0FU) - 8) * xg[i * 2 + 0];
                s1 += ((int32_t)(b0 >> 4)    - 8) * xg[i * 2 + 1];
                s2 += ((int32_t)(b1 & 0x0FU) - 8) * xg[i * 2 + 2];
                s3 += ((int32_t)(b1 >> 4)    - 8) * xg[i * 2 + 3];
            }
            acc += (((s0 + s1) + (s2 + s3)) * (int32_t)sp[g]) >> 4;
        }
        y[r] = vld_clamp32(acc >> shift, -4096, 4096);
    }
}

#include "vld_pipeline.h"

int main(int argc, char **argv) {
    return vld_driver_main("Kernel_B_Branchless_Scalar_C11", argc, argv);
}
