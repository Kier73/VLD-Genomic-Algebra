/*
 * VLD Genomic-Algebra v1.1.0 — Deterministic Row-Partitioned Multi-Threaded Pool
 *
 * Strictly zero-float C11 + POSIX pthreads.
 * Guarantees bit-exact output across 1T, 2T, 4T, 8T because every worker owns a
 * disjoint contiguous row slice [row_start, row_end) with zero cross-thread reductions.
 */

#ifndef GTN_MT_POOL_H
#define GTN_MT_POOL_H

#include <pthread.h>
#include <stdint.h>
#include "gtn_codecs_v2_avx2.h"

#define GTN_MT_MAX_THREADS 16

typedef struct {
    uint32_t codec_id;
    int use_avx2;
    const uint8_t *payload;
    const int16_t *x16;
    int32_t *y_q16;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t cols;
} gtn_mt_slice_arg_t;

static void *gtn_mt_worker_fn(void *arg) {
    gtn_mt_slice_arg_t *a = (gtn_mt_slice_arg_t *)arg;
    if (a->row_start < a->row_end) {
        gtn_gemv_dispatch_range(
            a->codec_id,
            a->use_avx2,
            a->payload,
            a->x16,
            a->y_q16,
            a->row_start,
            a->row_end,
            a->cols
        );
    }
    return NULL;
}

static inline void gtn_gemv_mt_run(
    uint32_t codec_id,
    int use_avx2,
    uint32_t num_threads,
    const uint8_t *payload,
    const int16_t *x16,
    int32_t *y_q16,
    uint32_t rows,
    uint32_t cols
) {
    if (num_threads <= 1U || rows <= 1U) {
        gtn_gemv_dispatch_range(codec_id, use_avx2, payload, x16, y_q16, 0U, rows, cols);
        return;
    }
    if (num_threads > GTN_MT_MAX_THREADS) {
        num_threads = GTN_MT_MAX_THREADS;
    }
    if (num_threads > rows) {
        num_threads = rows;
    }

    pthread_t tids[GTN_MT_MAX_THREADS];
    gtn_mt_slice_arg_t args[GTN_MT_MAX_THREADS];

    uint32_t base_chunk = rows / num_threads;
    uint32_t rem = rows % num_threads;
    uint32_t cur = 0U;

    for (uint32_t t = 0; t < num_threads; ++t) {
        uint32_t len = base_chunk + (t < rem ? 1U : 0U);
        args[t].codec_id = codec_id;
        args[t].use_avx2 = use_avx2;
        args[t].payload = payload;
        args[t].x16 = x16;
        args[t].y_q16 = y_q16;
        args[t].row_start = cur;
        args[t].row_end = cur + len;
        args[t].cols = cols;
        cur += len;
    }

    for (uint32_t t = 1; t < num_threads; ++t) {
        pthread_create(&tids[t], NULL, gtn_mt_worker_fn, &args[t]);
    }
    /* Main thread executes slice 0 */
    gtn_mt_worker_fn(&args[0]);

    for (uint32_t t = 1; t < num_threads; ++t) {
        pthread_join(tids[t], NULL);
    }
}

#endif /* GTN_MT_POOL_H */
