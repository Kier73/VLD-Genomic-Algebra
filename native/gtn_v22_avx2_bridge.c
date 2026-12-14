/*
 * GTN v2.2 C11 AVX2 Shared-Library Bridge (`libgtn_v22_avx2.so`)
 * Exports zero-float C-ABI symbols for The Virtual Layer Capstone Pipeline.
 */
#include <stdint.h>
#include <stddef.h>
#include "gtn_v22_frontier_patches.h"

#if defined(_WIN32)
#define GTN_EXPORT __declspec(dllexport)
#else
#define GTN_EXPORT __attribute__((visibility("default")))
#endif

GTN_EXPORT uint32_t gtn_v22_has_avx2(void) {
#if defined(__AVX2__)
    return 1U;
#else
    return 0U;
#endif
}

GTN_EXPORT void gtn_v22_gemv_q8g32_vnni_skip(
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t rows,
    uint32_t cols,
    int16_t tau_i16,
    uint32_t *out_active_blocks,
    uint32_t *out_skipped_blocks
) {
    gtn_gemv_q8g32_vnni_skip(
        payload, x16, y_q16, rows, cols, tau_i16, out_active_blocks, out_skipped_blocks
    );
}

GTN_EXPORT int32_t gtn_v22_mrl_mitosis_gate_q16(
    int32_t med_64_q16,
    int32_t med_128_q16,
    int32_t mean_256_q16,
    int32_t p95_over_med_q16,
    int32_t split_coherence_q16
) {
    return gtn_mrl_mitosis_gate_q16(
        med_64_q16, med_128_q16, mean_256_q16, p95_over_med_q16, split_coherence_q16
    );
}

GTN_EXPORT int32_t gtn_v22_koopman_early_exit_gate_q16(
    int32_t top1_logit_q16,
    int32_t top2_logit_q16,
    int32_t lip_diff_q16,
    int32_t eps_q16,
    int32_t eta_q16,
    int32_t leverage_q16,
    int32_t max_leverage_q16
) {
    return gtn_koopman_early_exit_gate_q16(
        top1_logit_q16, top2_logit_q16, lip_diff_q16, eps_q16, eta_q16, leverage_q16, max_leverage_q16
    );
}

GTN_EXPORT void gtn_v22_b17_sort_mxfp4_blocks(
    const uint8_t *ue8m0_scales,
    uint32_t num_blocks,
    uint32_t *out_perm
) {
    gtn_b17_sort_mxfp4_blocks_by_energy(ue8m0_scales, num_blocks, out_perm);
}

GTN_EXPORT int32_t gtn_v22_b17_mxfp4_prefix_dot_q16(
    const uint8_t *packed_fp4,
    const uint8_t *ue8m0_scales,
    const uint32_t *block_perm,
    const int32_t *x_q16,
    uint32_t num_blocks,
    uint32_t prefix_blocks,
    int32_t *out_dot_q16
) {
    return gtn_b17_mxfp4_prefix_dot_q16(
        packed_fp4, ue8m0_scales, block_perm, x_q16, num_blocks, prefix_blocks, out_dot_q16
    );
}

GTN_EXPORT void gtn_v22_conn03_5adic_quat_encode(
    const uint8_t *bits,
    uint32_t num_hops,
    int64_t out_q[4]
) {
    gtn_conn03_5adic_quat_encode(bits, num_hops, out_q);
}

GTN_EXPORT int32_t gtn_v22_conn03_5adic_quat_verify(
    const int64_t q[4],
    uint32_t num_hops
) {
    return gtn_conn03_5adic_quat_verify(q, num_hops);
}

GTN_EXPORT int32_t gtn_v22_conn05_verify_speculative_narrowing(
    uint32_t proposer_rank,
    uint32_t realizer_rank,
    uint32_t proposed_count,
    uint32_t verified_count,
    uint32_t accepted_count,
    uint32_t max_logit_diff_ulp,
    uint32_t lossless_exact,
    uint32_t claimed_acceptance_ppm
) {
    return gtn_conn05_verify_speculative_narrowing(
        proposer_rank, realizer_rank, proposed_count, verified_count,
        accepted_count, max_logit_diff_ulp, lossless_exact, claimed_acceptance_ppm
    );
}

GTN_EXPORT int32_t gtn_v22_conn06_rcpu_k3_refusal_verdict(
    uint32_t quorum_ok,
    uint32_t false_cnt,
    uint32_t unk_seen,
    uint32_t golay_margin_u16
) {
    return gtn_conn06_rcpu_k3_refusal_verdict(quorum_ok, false_cnt, unk_seen, golay_margin_u16);
}

GTN_EXPORT int64_t gtn_v22_conn07_dls1_coboundary_l1_residual(
    const int32_t *lhs_vec,
    const int32_t *rhs_vec,
    uint32_t len
) {
    return gtn_conn07_dls1_coboundary_l1_residual(lhs_vec, rhs_vec, len);
}

GTN_EXPORT int32_t gtn_v22_q16_mul_tie_even(int32_t a, int32_t b) {
    return gtn_q16_mul_tie_even_i32(a, b);
}
