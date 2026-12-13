/* ============================================================================
 * Kernel A — Scalar Branching Baseline (Wave 1 Style, 100% Zero-Float)
 * Compiled with: gcc -O2 -mno-sse -mno-sse2 -mno-avx -mno-80387 -fno-tree-vectorize
 * ============================================================================ */
#include "vld_common.h"

/* Prevent compiler from converting Wave 1 style trit branches into cmov/LUT */
__attribute__((noinline))
static int32_t branching_trit_accum(int32_t acc, int8_t trit, int32_t xval) {
    if (trit == 1) {
        return acc + xval;
    } else if (trit == -1) {
        return acc - xval;
    } else {
        return acc;
    }
}

static void kernel_fwht256(int32_t *x) {
    for (int len = 1; len < 256; len <<= 1) {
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
    for (int i = 0; i < 256; i++) {
        x[i] = vld_clamp32(x[i] >> 4, -4096, 4096);
    }
}

static void kernel_trit5_gemv(const trit5_mat_t *w, const int32_t *x, int32_t *y, int shift) {
    const int rows = w->rows;
    const int cols = w->cols;
    const int stride = w->stride_bytes;
    for (int r = 0; r < rows; r++) {
        const uint8_t *row_p = w->packed + (size_t)r * (size_t)stride;
        int32_t acc = 0;
        int k = 0;
        for (int b = 0; b < stride; b++) {
            uint32_t v = (uint32_t)row_p[b];
            for (int t = 0; t < 5 && k < cols; t++, k++) {
                int8_t trit = (int8_t)((v % 3U) - 1U);
                v /= 3U;
                acc = branching_trit_accum(acc, trit, x[k]);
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
            int32_t gsum = 0;
            for (int i = 0; i < 16; i++) {
                uint8_t byte = gp[i];
                int32_t w0 = (int32_t)(byte & 0x0FU) - 8;
                int32_t w1 = (int32_t)(byte >> 4) - 8;
                gsum += w0 * xg[i * 2] + w1 * xg[i * 2 + 1];
            }
            acc += (gsum * (int32_t)sp[g]) >> 4;
        }
        y[r] = vld_clamp32(acc >> shift, -4096, 4096);
    }
}

#include "vld_pipeline.h"

int main(int argc, char **argv) {
    return vld_driver_main("Kernel_A_Scalar_Branching_C11", argc, argv);
}
