/*
 * VLD Genomic-Algebra — Zero-Float Cryptographic & Algebraic Integrity Layer
 * Implements:
 *   1. Pure-integer FIPS 180-4 SHA-256 (fast block-streaming)
 *   2. Non-Abelian (I*)^8 Holonomy over SL_2(Z / 2^32 Z) (AVX2 8-lane vectorized + scalar)
 *   3. 5-adic Valuation Checksum mod 5^12 (244,140,625)
 * Strictly ZERO floating-point types or instructions.
 */
#ifndef GTN_CRYPTO_H
#define GTN_CRYPTO_H

#include "gtn_platform.h"

#define GTN_ALIGN 64U
#define GTN_MOD_5_12 244140625ULL
#define GTN_VAL5_BASE 257ULL

static const uint32_t ISTAR8_PRIMES[8] = {5U, 11U, 19U, 29U, 31U, 41U, 59U, 61U};

/* --------------------------------------------------------------------------
 * Pure-Integer FIPS 180-4 SHA-256
 * -------------------------------------------------------------------------- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

GTN_INLINE uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }
GTN_INLINE uint32_t rotl32(uint32_t x, uint32_t n) { return (x << n) | (x >> (32U - n)); }

static GTN_NOINLINE void sha256_transform(Sha256Ctx *ctx, const uint8_t *blk) {
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    size_t i = 0;
    if (ctx->datalen > 0) {
        size_t need = 64U - ctx->datalen;
        if (len < need) {
            memcpy(ctx->data + ctx->datalen, data, len);
            ctx->datalen += len;
            return;
        }
        memcpy(ctx->data + ctx->datalen, data, need);
        sha256_transform(ctx, ctx->data);
        ctx->bitlen += 512ULL;
        ctx->datalen = 0;
        i = need;
    }
    while (i + 64U <= len) {
        sha256_transform(ctx, data + i);
        ctx->bitlen += 512ULL;
        i += 64U;
    }
    if (i < len) {
        size_t rem = len - i;
        memcpy(ctx->data, data + i, rem);
        ctx->datalen = rem;
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->data[i++] = 0x80U;
    if (i > 56U) {
        while (i < 64U) ctx->data[i++] = 0x00U;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56U) ctx->data[i++] = 0x00U;
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    for (int j = 0; j < 8; ++j) {
        ctx->data[63 - j] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xFFU);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xFFU);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xFFU);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xFFU);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xFFU);
    }
}

static void sha256_hex(const uint8_t hash[32], char out_hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2]     = HEX[(hash[i] >> 4) & 0x0FU];
        out_hex[i * 2 + 1] = HEX[hash[i] & 0x0FU];
    }
    out_hex[64] = '\0';
}

/* --------------------------------------------------------------------------
 * (I*)^8 Holonomy over SL_2(Z / 2^32 Z)
 *   Even byte idx: b += a * t, d += c * t
 *   Odd  byte idx: a += b * t, c += d * t
 *   where t_k = data[i] * p_k + (idx + 1) mod 2^32
 * -------------------------------------------------------------------------- */
typedef struct {
    uint32_t a[8];
    uint32_t b[8];
    uint32_t c[8];
    uint32_t d[8];
    uint64_t byte_index;
} IStar8State;

static void istar8_init(IStar8State *st) {
    for (int k = 0; k < 8; ++k) {
        st->a[k] = 1U;
        st->b[k] = 0U;
        st->c[k] = 0U;
        st->d[k] = 1U;
    }
    st->byte_index = 0ULL;
}

static void istar8_update(IStar8State *st, const uint8_t *data, size_t len) {
    uint64_t idx = st->byte_index;
#if GTN_HAS_AVX2
    __m256i va = _mm256_loadu_si256((const __m256i *)st->a);
    __m256i vb = _mm256_loadu_si256((const __m256i *)st->b);
    __m256i vc = _mm256_loadu_si256((const __m256i *)st->c);
    __m256i vd = _mm256_loadu_si256((const __m256i *)st->d);
    const __m256i vp = _mm256_loadu_si256((const __m256i *)ISTAR8_PRIMES);

    size_t i = 0;
    if (i < len && (idx & 1ULL) != 0ULL) {
        uint32_t bv = (uint32_t)data[i++];
        uint32_t idx_p1 = (uint32_t)(idx + 1ULL);
        __m256i vt = _mm256_add_epi32(
            _mm256_mullo_epi32(_mm256_set1_epi32((int32_t)bv), vp),
            _mm256_set1_epi32((int32_t)idx_p1)
        );
        va = _mm256_add_epi32(va, _mm256_mullo_epi32(vb, vt));
        vc = _mm256_add_epi32(vc, _mm256_mullo_epi32(vd, vt));
        idx++;
    }
    while (i + 1U < len) {
        /* Even step */
        uint32_t bv0 = (uint32_t)data[i];
        uint32_t idx0 = (uint32_t)(idx + 1ULL);
        __m256i vt0 = _mm256_add_epi32(
            _mm256_mullo_epi32(_mm256_set1_epi32((int32_t)bv0), vp),
            _mm256_set1_epi32((int32_t)idx0)
        );
        vb = _mm256_add_epi32(vb, _mm256_mullo_epi32(va, vt0));
        vd = _mm256_add_epi32(vd, _mm256_mullo_epi32(vc, vt0));

        /* Odd step */
        uint32_t bv1 = (uint32_t)data[i + 1U];
        uint32_t idx1 = (uint32_t)(idx + 2ULL);
        __m256i vt1 = _mm256_add_epi32(
            _mm256_mullo_epi32(_mm256_set1_epi32((int32_t)bv1), vp),
            _mm256_set1_epi32((int32_t)idx1)
        );
        va = _mm256_add_epi32(va, _mm256_mullo_epi32(vb, vt1));
        vc = _mm256_add_epi32(vc, _mm256_mullo_epi32(vd, vt1));

        i += 2U;
        idx += 2ULL;
    }
    if (i < len) {
        uint32_t bv = (uint32_t)data[i];
        uint32_t idx_p1 = (uint32_t)(idx + 1ULL);
        __m256i vt = _mm256_add_epi32(
            _mm256_mullo_epi32(_mm256_set1_epi32((int32_t)bv), vp),
            _mm256_set1_epi32((int32_t)idx_p1)
        );
        vb = _mm256_add_epi32(vb, _mm256_mullo_epi32(va, vt));
        vd = _mm256_add_epi32(vd, _mm256_mullo_epi32(vc, vt));
        idx++;
    }
    _mm256_storeu_si256((__m256i *)st->a, va);
    _mm256_storeu_si256((__m256i *)st->b, vb);
    _mm256_storeu_si256((__m256i *)st->c, vc);
    _mm256_storeu_si256((__m256i *)st->d, vd);
#else
    for (size_t i = 0; i < len; ++i) {
        uint32_t bv = (uint32_t)data[i];
        uint32_t idx_p1 = (uint32_t)(idx + 1ULL);
        if ((idx & 1ULL) == 0ULL) {
            for (int k = 0; k < 8; ++k) {
                uint32_t t = bv * ISTAR8_PRIMES[k] + idx_p1;
                st->b[k] += st->a[k] * t;
                st->d[k] += st->c[k] * t;
            }
        } else {
            for (int k = 0; k < 8; ++k) {
                uint32_t t = bv * ISTAR8_PRIMES[k] + idx_p1;
                st->a[k] += st->b[k] * t;
                st->c[k] += st->d[k] * t;
            }
        }
        idx++;
    }
#endif
    st->byte_index = idx;
}

static int istar8_verify_unimodular(const IStar8State *st) {
    for (int k = 0; k < 8; ++k) {
        uint32_t det = st->a[k] * st->d[k] - st->b[k] * st->c[k];
        if (det != 1U) return 0;
    }
    return 1;
}

static void istar8_digest_u32(const IStar8State *st, uint32_t out[8]) {
    for (int k = 0; k < 8; ++k) {
        out[k] = st->a[k] ^ rotl32(st->b[k], 7U) ^ rotl32(st->c[k], 13U) ^ rotl32(st->d[k], 19U);
    }
}

/* --------------------------------------------------------------------------
 * 5-adic Valuation Checksum mod 5^12 (244,140,625)
 * -------------------------------------------------------------------------- */
typedef struct {
    uint64_t acc;
} Val5State;

static void val5_init(Val5State *st) { st->acc = 0ULL; }

static void val5_update(Val5State *st, const uint8_t *data, size_t len) {
    uint64_t acc = st->acc;
    for (size_t i = 0; i < len; ++i) {
        acc = (acc * GTN_VAL5_BASE + (uint64_t)data[i] + 1ULL) % GTN_MOD_5_12;
    }
    st->acc = acc;
}

static uint64_t val5_guard(const Val5State *st) {
    if (st->acc == 0ULL) return 12ULL;
    uint64_t v = st->acc;
    uint64_t e = 0ULL;
    while ((v % 5ULL) == 0ULL && e < 12ULL) {
        v /= 5ULL;
        e++;
    }
    return e;
}

#endif /* GTN_CRYPTO_H */
