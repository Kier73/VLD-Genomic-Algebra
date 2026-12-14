/*
 * GTN v2.2 Frontier Patches — Strictly Zero-Float C11 / AVX2 Kernels
 * ===================================================================
 * Merges high-value stranded patches into the main GTN v2.2 C11 runtime:
 *   1. conn02 Part A: Energy-compacted SO(d) Block-32 VNNI activation-skip GEMV
 *   2. conn02 Part B: Multi-scale nested MRL prefix (64d, 128d, 256d) mitosis gate
 *   3. conn04:        Certified Q16.16 Koopman early-exit margin & OOD leverage gate
 *   4. B17:           Energy-sorted MXFP4 (FP4 E2M1 + UE8M0) HTTP 206 prefix decoder
 *
 * Zero floating-point types or instructions (FP_COMPUTE_COUNT == 0).
 */

#ifndef GTN_V22_FRONTIER_PATCHES_H
#define GTN_V22_FRONTIER_PATCHES_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "gtn_codecs_v2_avx2.h"

/* =========================================================================
 * 1. conn02 Part A: Block-32 VNNI Activation-Skip Q8G32 GEMV
 *    Skips any 32-element block g whose L_inf activation max |x16[32g..32g+31]|
 *    is strictly below tau_i16. Returns number of skipped blocks via out_skipped.
 * ========================================================================= */
static inline void gtn_gemv_q8g32_vnni_skip(
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t rows,
    uint32_t cols,
    int16_t tau_i16,
    uint32_t *out_active_blocks,
    uint32_t *out_skipped_blocks
) {
    uint32_t groups = cols >> 5;
    size_t row_stride = (size_t)groups * 36U;
    uint32_t active_cnt = 0U;
    uint32_t skipped_cnt = 0U;

    /* Precompute block-32 active mask once for all rows (O(cols) total) */
    uint8_t block_active_stack[512];
    uint8_t *block_active = block_active_stack;
    uint32_t max_groups = (groups <= 512U) ? groups : 512U;

    for (uint32_t g = 0; g < groups; ++g) {
        const int16_t *xg = x16 + (g << 5);
        int32_t bmax = 0;
        for (int i = 0; i < 32; ++i) {
            int32_t av = (xg[i] < 0) ? -(int32_t)xg[i] : (int32_t)xg[i];
            if (av > bmax) bmax = av;
        }
        uint8_t is_act = (bmax >= (int32_t)tau_i16) ? 1U : 0U;
        if (g < max_groups) {
            block_active[g] = is_act;
        }
        if (is_act) {
            active_cnt++;
        } else {
            skipped_cnt++;
        }
    }

    for (uint32_t m = 0; m < rows; ++m) {
        const uint8_t *row_ptr = payload + (size_t)m * row_stride;
        int64_t acc = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            if (g < max_groups) {
                if (!block_active[g]) continue;
            } else {
                const int16_t *xg_chk = x16 + (g << 5);
                int32_t bmax = 0;
                for (int i = 0; i < 32; ++i) {
                    int32_t av = (xg_chk[i] < 0) ? -(int32_t)xg_chk[i] : (int32_t)xg_chk[i];
                    if (av > bmax) bmax = av;
                }
                if (bmax < (int32_t)tau_i16) continue;
            }
            const uint8_t *gp = row_ptr + (size_t)g * 36U;
            int32_t scale = gtn_load_i32_le(gp);
            const int8_t *w = (const int8_t *)(gp + 4);
            const int16_t *xg = x16 + (g << 5);
#if defined(__AVX2__)
            __m128i w_lo8 = _mm_loadu_si128((const __m128i *)w);
            __m128i w_hi8 = _mm_loadu_si128((const __m128i *)(w + 16));
            __m256i w_lo16 = _mm256_cvtepi8_epi16(w_lo8);
            __m256i w_hi16 = _mm256_cvtepi8_epi16(w_hi8);
            __m256i x_lo16 = _mm256_loadu_si256((const __m256i *)xg);
            __m256i x_hi16 = _mm256_loadu_si256((const __m256i *)(xg + 16));
            __m256i p0 = _mm256_madd_epi16(w_lo16, x_lo16);
            __m256i p1 = _mm256_madd_epi16(w_hi16, x_hi16);
            int32_t gdot = gtn_hsum_epi32_avx2(_mm256_add_epi32(p0, p1));
#else
            int32_t gdot = 0;
            for (int i = 0; i < 32; ++i) {
                gdot += (int32_t)w[i] * (int32_t)xg[i];
            }
#endif
            acc += (int64_t)gdot * (int64_t)scale;
        }
        y_q16[m] = gtn_clamp_i32(acc >> 12);
    }

    if (out_active_blocks) *out_active_blocks = active_cnt;
    if (out_skipped_blocks) *out_skipped_blocks = skipped_cnt;
}

/* =========================================================================
 * 2. conn02 Part B: Multi-Scale Nested MRL Prefix (64d, 128d, 256d) Mitosis Gate
 *    Prevents Grassmannian Transparency & Echo-Chamber Inversion in Q16.16.
 * ========================================================================= */
#define GTN_MITOSIS_HOLD_IN_DIST          0
#define GTN_MITOSIS_APPROVE_GLOBAL        1
#define GTN_MITOSIS_QUARANTINE_TAIL_SCAR  2
#define GTN_MITOSIS_QUARANTINE_CLUSTER    3
#define GTN_MITOSIS_DENOISE_TRANSIENT     4

static inline int32_t gtn_mrl_mitosis_gate_q16(
    int32_t med_64_q16,
    int32_t med_128_q16,
    int32_t mean_256_q16,
    int32_t p95_over_med_q16,
    int32_t split_coherence_q16
) {
    /* Thresholds in Q16.16 (1.0 = 65536):
     *   mean_256 < 0.25 (16384) -> HOLD_IN_DIST
     *   p95/med > 2.50 (163840) -> QUARANTINE_CLUSTER (clustered static scar)
     *   coarse-to-fine med_64 / mean_256 < 0.55 (36045) -> QUARANTINE_TAIL_SCAR
     *   split-half coherence < 0.35 (22938) -> DENOISE_TRANSIENT
     *   med_64 >= 0.40 (26214) && med_128 >= 0.40 (26214) -> APPROVE_GLOBAL
     */
    if (mean_256_q16 < 16384) {
        return GTN_MITOSIS_HOLD_IN_DIST;
    }
    if (p95_over_med_q16 > 163840) {
        return GTN_MITOSIS_QUARANTINE_CLUSTER;
    }
    int64_t denom = (mean_256_q16 > 1) ? (int64_t)mean_256_q16 : 1LL;
    int64_t c2f_q16 = ((int64_t)med_64_q16 * 65536LL) / denom;
    if (c2f_q16 < 36045LL) {
        return GTN_MITOSIS_QUARANTINE_TAIL_SCAR;
    }
    if (split_coherence_q16 < 22938) {
        return GTN_MITOSIS_DENOISE_TRANSIENT;
    }
    if (med_64_q16 >= 26214 && med_128_q16 >= 26214) {
        return GTN_MITOSIS_APPROVE_GLOBAL;
    }
    return GTN_MITOSIS_HOLD_IN_DIST;
}

/* =========================================================================
 * 3. conn04: Certified Q16.16 Koopman Early-Exit Margin & OOD Leverage Gate
 *    Checks top-1 margin (z1 - z2) > lip_diff_q16 * eps_q16 + eta_q16
 *    and OOD leverage <= max_leverage_q16.
 * ========================================================================= */
#define GTN_KOOPMAN_CERTIFIED_EARLY_EXIT  0
#define GTN_KOOPMAN_ESCALATE_AMBIGUOUS    1
#define GTN_KOOPMAN_ESCALATE_NOVEL_OOD    2

static inline int32_t gtn_koopman_early_exit_gate_q16(
    int32_t top1_logit_q16,
    int32_t top2_logit_q16,
    int32_t lip_diff_q16,
    int32_t eps_q16,
    int32_t eta_q16,
    int32_t leverage_q16,
    int32_t max_leverage_q16
) {
    if (leverage_q16 > max_leverage_q16 || eps_q16 < 0 || lip_diff_q16 < 0 || eta_q16 < 0) {
        return GTN_KOOPMAN_ESCALATE_NOVEL_OOD;
    }
    int64_t margin = (int64_t)top1_logit_q16 - (int64_t)top2_logit_q16;
    /* Upward-rounded conservative product ceil((lip * eps) / 2^16) + eta */
    int64_t prod = (int64_t)lip_diff_q16 * (int64_t)eps_q16;
    int64_t req = ((prod + 65535LL) >> 16) + (int64_t)eta_q16;
    if (margin > req) {
        return GTN_KOOPMAN_CERTIFIED_EARLY_EXIT;
    }
    return GTN_KOOPMAN_ESCALATE_AMBIGUOUS;
}

/* =========================================================================
 * 4. B17: Energy-Sorted MXFP4 (FP4 E2M1 + UE8M0) HTTP 206 Prefix Decoder
 *    FP4 E2M1 values scaled by 2 in int8_t:
 *      {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
 *    so actual value = lut[nib] / 2.
 *    Each block has 32 elements = 16 packed bytes + 1 UE8M0 scale byte (2^(s-127)).
 *    Supports energy-sorted block permutation + prefix_blocks budget for 1-span HTTP 206.
 * ========================================================================= */
static const int8_t GTN_FP4_E2M1_X2_LUT[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

/* Build descending UE8M0 energy permutation of `num_blocks` blocks (stable tie-break by index). */
static inline void gtn_b17_sort_mxfp4_blocks_by_energy(
    const uint8_t *ue8m0_scales,
    uint32_t num_blocks,
    uint32_t *out_perm
) {
    for (uint32_t i = 0; i < num_blocks; ++i) {
        out_perm[i] = i;
    }
    /* Insertion sort (deterministic, zero-alloc, fast for block counts <= 1024) */
    for (uint32_t i = 1; i < num_blocks; ++i) {
        uint32_t key = out_perm[i];
        uint8_t key_s = ue8m0_scales[key];
        uint32_t j = i;
        while (j > 0) {
            uint32_t prev = out_perm[j - 1];
            uint8_t prev_s = ue8m0_scales[prev];
            if (prev_s < key_s || (prev_s == key_s && prev > key)) {
                out_perm[j] = prev;
                j--;
            } else {
                break;
            }
        }
        out_perm[j] = key;
    }
}

/* Pure-integer dot product over the top `prefix_blocks` of an energy-sorted MXFP4 row.
 * Rejects UE8M0 == 0xFF (NaN) fail-closed by returning -2. */
static inline int32_t gtn_b17_mxfp4_prefix_dot_q16(
    const uint8_t *packed_fp4,
    const uint8_t *ue8m0_scales,
    const uint32_t *block_perm,
    const int32_t *x_q16,
    uint32_t num_blocks,
    uint32_t prefix_blocks,
    int32_t *out_dot_q16
) {
    if (!packed_fp4 || !ue8m0_scales || !x_q16 || !out_dot_q16) {
        return -1;
    }
    uint32_t limit = (prefix_blocks < num_blocks) ? prefix_blocks : num_blocks;
    int64_t total_q16 = 0;

    for (uint32_t p = 0; p < limit; ++p) {
        uint32_t b = block_perm ? block_perm[p] : p;
        if (b >= num_blocks) return -1;
        uint8_t sb = ue8m0_scales[b];
        if (sb == 0xFFU) return -2; /* NaN UE8M0 fail-closed */

        const uint8_t *bp = packed_fp4 + (size_t)b * 16U;
        const int32_t *xb = x_q16 + (size_t)b * 32U;

        int64_t bdot_x2_q16 = 0;
        for (uint32_t k = 0; k < 16U; ++k) {
            uint8_t byte = bp[k];
            int8_t w0 = GTN_FP4_E2M1_X2_LUT[byte & 0x0FU];
            int8_t w1 = GTN_FP4_E2M1_X2_LUT[(byte >> 4) & 0x0FU];
            bdot_x2_q16 += (int64_t)w0 * (int64_t)xb[2U * k];
            bdot_x2_q16 += (int64_t)w1 * (int64_t)xb[2U * k + 1U];
        }
        /* Actual block contribution = bdot_x2_q16 * 2^(sb - 127 - 1)
         * Use unsigned sign-magnitude shift to avoid C11 signed left-shift UB and int64 overflow. */
        int32_t shift = (int32_t)sb - 128;
        int64_t contrib = 0;
        if (bdot_x2_q16 != 0) {
            int neg_b = (bdot_x2_q16 < 0);
            uint64_t mag = neg_b ? (uint64_t)(-(bdot_x2_q16 + 1)) + 1ULL : (uint64_t)bdot_x2_q16;
            if (shift >= 0) {
                if (shift >= 63 || (mag > (0x3FFFFFFFFFFFFFFFULL >> shift))) {
                    contrib = neg_b ? -0x3FFFFFFFFFFFFFFFLL : 0x3FFFFFFFFFFFFFFFLL;
                } else {
                    uint64_t smag = mag << (uint32_t)shift;
                    contrib = neg_b ? -(int64_t)smag : (int64_t)smag;
                }
            } else {
                uint32_t rsh = (uint32_t)(-shift);
                if (rsh < 63U) {
                    uint64_t smag = mag >> rsh;
                    contrib = neg_b ? -(int64_t)smag : (int64_t)smag;
                }
            }
        }
        total_q16 += contrib;
        if (total_q16 > 0x3FFFFFFFFFFFFFFFLL) total_q16 = 0x3FFFFFFFFFFFFFFFLL;
        if (total_q16 < -0x3FFFFFFFFFFFFFFFLL) total_q16 = -0x3FFFFFFFFFFFFFFFLL;
    }
    *out_dot_q16 = gtn_clamp_i32(total_q16);
    return 0;
}

/* =========================================================================
 * 5. conn03: 5-Adic Integer Quaternion Hop-Trace Codec (g0 = 1+2i, g1 = 1+2k)
 *    Encodes up to 24 causal hops in exact int64[4] (w,x,y,z) with N(Q) = 5^K
 *    step-0 tamper refusal (5-ADIC_OBSTRUCTION).
 * ========================================================================= */
static inline void gtn_conn03_5adic_quat_encode(
    const uint8_t *bits,
    uint32_t num_hops,
    int64_t out_q[4]
) {
    int64_t w = 1, x = 0, y = 0, z = 0;
    for (uint32_t t = 0; t < num_hops; ++t) {
        int64_t nw, nx, ny, nz;
        if ((bits[t] & 1U) == 0U) {
            /* Right-multiply by g0 = 1 + 2i: (w+xi+yj+zk)(1+2i) */
            nw = w - 2 * x;
            nx = x + 2 * w;
            ny = y + 2 * z;
            nz = z - 2 * y;
        } else {
            /* Right-multiply by g1 = 1 + 2k: (w+xi+yj+zk)(1+2k) */
            nw = w - 2 * z;
            nx = x + 2 * y;
            ny = y - 2 * x;
            nz = z + 2 * w;
        }
        w = nw; x = nx; y = ny; z = nz;
    }
    out_q[0] = w; out_q[1] = x; out_q[2] = y; out_q[3] = z;
}

/* Verify N(Q) == 5^num_hops and Lipschitz parity (w odd, x,y,z even). Returns 0 if valid, -1 on tamper. */
static inline int32_t gtn_conn03_5adic_quat_verify(
    const int64_t q[4],
    uint32_t num_hops
) {
    if (num_hops > 24U) return -2; /* int64 norm range guard (5^24 < 2^56) */
    if (((q[0] & 1LL) == 0LL) || ((q[1] & 1LL) != 0LL) || ((q[2] & 1LL) != 0LL) || ((q[3] & 1LL) != 0LL)) {
        return -1; /* Step-0 Lipschitz parity obstruction */
    }
    uint64_t target_norm = 1ULL;
    for (uint32_t t = 0; t < num_hops; ++t) {
        target_norm *= 5ULL;
    }
    uint64_t norm = (uint64_t)(q[0] * q[0]) + (uint64_t)(q[1] * q[1])
                  + (uint64_t)(q[2] * q[2]) + (uint64_t)(q[3] * q[3]);
    return (norm == target_norm) ? 0 : -1;
}

/* =========================================================================
 * 6. conn05: Active-Look Precision-Narrowing Verifier (`vl.speculative-realizer.v1`)
 *    Fail-closed check: proposer_rank < realizer_rank, verified == proposed,
 *    0 <= accepted <= verified, max_logit_diff_ulp == 0, lossless_exact == 1,
 *    and exact integer acceptance_rate_ppm == (accepted * 1_000_000) / proposed.
 * ========================================================================= */
static inline int32_t gtn_conn05_verify_speculative_narrowing(
    uint32_t proposer_rank,
    uint32_t realizer_rank,
    uint32_t proposed_count,
    uint32_t verified_count,
    uint32_t accepted_count,
    uint32_t max_logit_diff_ulp,
    uint32_t lossless_exact,
    uint32_t claimed_acceptance_ppm
) {
    if (proposer_rank == 0U || realizer_rank <= proposer_rank) return -1; /* rank inversion */
    if (proposed_count == 0U || verified_count != proposed_count) return -2; /* unverified draft */
    if (accepted_count > verified_count) return -3; /* over-accept */
    if (max_logit_diff_ulp != 0U || lossless_exact != 1U) return -4; /* non-lossless divergence */
    uint32_t expected_ppm = (uint32_t)(((uint64_t)accepted_count * 1000000ULL) / (uint64_t)proposed_count);
    if (claimed_acceptance_ppm != expected_ppm) return -5; /* ppm forgery */
    return 0;
}

/* =========================================================================
 * 7. conn06: K3 Golay Refusal & 2-SAT RNS Verifier Gate (Zero-Float FSM)
 *    verdict: 0=REFUSE_FALSE, 1=REFUSE_UNKNOWN, 2=COMMIT_TRUE, 3=REFUSE_QUORUM
 * ========================================================================= */
static inline int32_t gtn_conn06_rcpu_k3_refusal_verdict(
    uint32_t quorum_ok,
    uint32_t false_cnt,
    uint32_t unk_seen,
    uint32_t golay_margin_u16
) {
    if (!quorum_ok) return 3; /* REFUSE_QUORUM */
    if (false_cnt > 0U) return 0; /* REFUSE_FALSE */
    /* M17_GOLAY_MIN_MARGIN = 0x8000 (0.5 * 0xFFFF) */
    if (unk_seen != 0U || golay_margin_u16 < 0x8000U) return 1; /* REFUSE_UNKNOWN */
    return 2; /* COMMIT_TRUE */
}

/* =========================================================================
 * 8. conn07: DLS-1 Dynamic Sheaf Coboundary Residual Gate (delta^0 * U0 == U1 * delta^0)
 *    Computes L1 norm of (delta0_next * u0_state - u1_edge * delta0_prev) in exact int64.
 *    Returns 0 iff exact commuting square holds (H^1 drift == 0), else L1 residual > 0.
 * ========================================================================= */
static inline int64_t gtn_conn07_dls1_coboundary_l1_residual(
    const int32_t *lhs_vec,
    const int32_t *rhs_vec,
    uint32_t len
) {
    int64_t l1 = 0;
    for (uint32_t i = 0; i < len; ++i) {
        int64_t d = (int64_t)lhs_vec[i] - (int64_t)rhs_vec[i];
        l1 += (d < 0) ? -d : d;
    }
    return l1;
}

/* =========================================================================
 * 9. B5 Canonical Q16.16 Ties-To-Even Multiply (bit-exact with Python/WASM/Rust/WGSL/Verilog)
 * ========================================================================= */
static inline int32_t gtn_q16_mul_tie_even_i32(int32_t a, int32_t b) {
    int neg = ((a < 0) != (b < 0));
    uint64_t ua = (a < 0) ? (uint64_t)(-(int64_t)a) : (uint64_t)a;
    uint64_t ub = (b < 0) ? (uint64_t)(-(int64_t)b) : (uint64_t)b;
    uint64_t prod = ua * ub;
    uint64_t q = prod >> 16;
    uint64_t rem = prod & 0xFFFFULL;
    if (rem > 0x8000ULL || (rem == 0x8000ULL && (q & 1ULL) == 1ULL)) {
        q += 1ULL;
    }
    if (neg) {
        if (q >= 0x80000000ULL) return (int32_t)(-2147483647LL - 1LL);
        return -(int32_t)q;
    }
    if (q >= 0x7FFFFFFFULL) return 2147483647;
    return (int32_t)q;
}

#endif /* GTN_V22_FRONTIER_PATCHES_H */
