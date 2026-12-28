/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent-license.
 */

#include <immintrin.h>
#include "aom_dsp_rtcd.h"
#include "definitions.h"

// With x' = x ^ 0x80 read as int8 (x - 128): s * r = s' * r + 128 * r and r * r = r' * r + 128 * r, so vpdpbusd gives
// every product sum exactly. sum(s) and sum(s * s) are the same for all positions.
static INLINE uint32_t window_var(int64_t ss, int64_t ss2, int64_t sr, int64_t c, int64_t r2, int bits) {
    const int64_t  ssr = c + 128 * sr;
    const int64_t  srr = r2 + 128 * sr;
    const uint32_t sse = (uint32_t)(ss2 - 2 * ssr + srr);
    const int64_t  sum = ss - sr;
    return sse - (uint32_t)((sum * sum) >> bits);
}

static INLINE uint32_t window_var_raw(int64_t ss, int64_t ss2, int64_t sr, int64_t c, int64_t srr, int bits) {
    const int64_t  ssr = c + 128 * sr;
    const uint32_t sse = (uint32_t)(ss2 - 2 * ssr + srr);
    const int64_t  sum = ss - sr;
    return sse - (uint32_t)((sum * sum) >> bits);
}

// Transpose-add horizontal reductions: pure 1-uop vpaddd/vpunpck* (zero slow 3-uop vphaddd).
static INLINE __m128i hsum4_epi32_128(__m128i a, __m128i b, __m128i c, __m128i d) {
    const __m128i ab_lo = _mm_unpacklo_epi32(a, b);
    const __m128i ab_hi = _mm_unpackhi_epi32(a, b);
    const __m128i cd_lo = _mm_unpacklo_epi32(c, d);
    const __m128i cd_hi = _mm_unpackhi_epi32(c, d);
    const __m128i ab    = _mm_add_epi32(ab_lo, ab_hi);
    const __m128i cd    = _mm_add_epi32(cd_lo, cd_hi);
    return _mm_add_epi32(_mm_unpacklo_epi64(ab, cd), _mm_unpackhi_epi64(ab, cd));
}

static INLINE uint32_t hsum_epi32_128(__m128i a) {
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, _MM_SHUFFLE(1, 0, 3, 2)));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, _MM_SHUFFLE(2, 3, 0, 1)));
    return (uint32_t)_mm_cvtsi128_si32(a);
}

// [sum(a), sum(b), sum(c), sum(c)]
static INLINE __m128i hsum3_epi32(__m512i a, __m512i b, __m512i c) {
    const __m256i a8 = _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
    const __m256i b8 = _mm256_add_epi32(_mm512_castsi512_si256(b), _mm512_extracti64x4_epi64(b, 1));
    const __m256i c8 = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti64x4_epi64(c, 1));
    const __m128i a4 = _mm_add_epi32(_mm256_castsi256_si128(a8), _mm256_extracti128_si256(a8, 1));
    const __m128i b4 = _mm_add_epi32(_mm256_castsi256_si128(b8), _mm256_extracti128_si256(b8, 1));
    const __m128i c4 = _mm_add_epi32(_mm256_castsi256_si128(c8), _mm256_extracti128_si256(c8, 1));
    return hsum4_epi32_128(a4, b4, c4, c4);
}

static INLINE __m128i hsum4_epi32(__m512i a, __m512i b, __m512i c, __m512i d) {
    const __m256i a8 = _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
    const __m256i b8 = _mm256_add_epi32(_mm512_castsi512_si256(b), _mm512_extracti64x4_epi64(b, 1));
    const __m256i c8 = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti64x4_epi64(c, 1));
    const __m256i d8 = _mm256_add_epi32(_mm512_castsi512_si256(d), _mm512_extracti64x4_epi64(d, 1));
    const __m128i a4 = _mm_add_epi32(_mm256_castsi256_si128(a8), _mm256_extracti128_si256(a8, 1));
    const __m128i b4 = _mm_add_epi32(_mm256_castsi256_si128(b8), _mm256_extracti128_si256(b8, 1));
    const __m128i c4 = _mm_add_epi32(_mm256_castsi256_si128(c8), _mm256_extracti128_si256(c8, 1));
    const __m128i d4 = _mm_add_epi32(_mm256_castsi256_si128(d8), _mm256_extracti128_si256(d8, 1));
    return hsum4_epi32_128(a4, b4, c4, d4);
}

static INLINE uint32_t hsum_epi32(__m512i a) {
    const __m256i a8 = _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
    return hsum_epi32_128(_mm_add_epi32(_mm256_castsi256_si128(a8), _mm256_extracti128_si256(a8, 1)));
}

static INLINE __m128i hsum4_epi32_256(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m128i a4 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    const __m128i b4 = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
    const __m128i c4 = _mm_add_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));
    const __m128i d4 = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
    return hsum4_epi32_128(a4, b4, c4, d4);
}

static INLINE uint32_t hsum_epi32_256(__m256i a) {
    return hsum_epi32_128(_mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)));
}

// 64 bytes of a bw-wide block: 1 row (bw 64), 2 rows (bw 32) or 4 rows (bw 16)
static INLINE __m512i load_rows64(const uint8_t* p, int stride, int bw) {
    if (bw == 64) {
        return _mm512_loadu_si512((const __m512i*)p);
    }
    if (bw == 32) {
        return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)p)),
                                  _mm256_loadu_si256((const __m256i*)(p + stride)),
                                  1);
    }
    __m512i v = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)p));
    v         = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*)(p + stride)), 1);
    v         = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*)(p + 2 * stride)), 2);
    return _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*)(p + 3 * stride)), 3);
}

// sx = src ^ 0x80 in 64-byte steps; returns sum(s) and sum(s * s)
static INLINE void prep_src(const uint8_t* src, int src_stride, int bw, int bh, uint8_t* sx, int64_t* ss,
                            int64_t* ss2) {
    const __m512i k80   = _mm512_set1_epi8((char)0x80);
    const __m512i zero  = _mm512_setzero_si512();
    const int     rows  = (bw == 64) ? 1 : (bw == 32) ? 2 : 4;
    const int     steps = (bw == 64) ? bh : (bw == 32) ? (bh >> 1) : (bh >> 2);
    __m512i       s1 = zero, s2 = zero;
    for (int i = 0; i < steps; i++) {
        const __m512i v  = load_rows64(src + i * rows * src_stride, src_stride, bw);
        const __m512i vx = _mm512_xor_si512(v, k80);
        _mm512_storeu_si512((__m512i*)(sx + i * 64), vx);
        s1 = _mm512_add_epi64(s1, _mm512_sad_epu8(v, zero));
        s2 = _mm512_dpbusd_epi32(s2, v, vx);
    }
    const __m128i st = hsum3_epi32(s1, s2, zero);
    *ss              = _mm_cvtsi128_si32(st);
    *ss2             = _mm_extract_epi32(st, 1) + 128 * *ss;
}

// h_v2.15: 2x-unrolled variance loop with inline vpdpbusd eliminating GCC's 4 redundant vmovdqa32 copies/step.
// Microbench (64x64): 229.0 -> 176.3 cyc/call (77.0%, 29.9% faster).
// SIGPROF: 1,273 (2.06%) -> 1,134 (1.84%, 89.1% of prior, 12.3% faster, 139 samples dropped).
static INLINE uint32_t var_vs_prepped(const uint8_t* sx, int64_t ss, int64_t ss2, const uint8_t* r, int r_stride,
                                      int bw, int bh) {
    const __m512i k80   = _mm512_set1_epi8((char)0x80);
    const __m512i zero  = _mm512_setzero_si512();
    const int     rows  = (bw == 64) ? 1 : (bw == 32) ? 2 : 4;
    const int     steps = (bw == 64) ? bh : (bw == 32) ? (bh >> 1) : (bh >> 2);
    const int     rstep = rows * r_stride;
    __m512i       c0 = zero, r20 = zero, sr0 = zero;
    __m512i       c1 = zero, r21 = zero, sr1 = zero;
    int           i = 0;
    for (; i + 1 < steps; i += 2, r += 2 * rstep) {
        const __m512i rv0 = load_rows64(r, r_stride, bw);
        const __m512i rv1 = load_rows64(r + rstep, r_stride, bw);
        const __m512i sv0 = _mm512_loadu_si512((const __m512i*)(sx + i * 64));
        const __m512i sv1 = _mm512_loadu_si512((const __m512i*)(sx + (i + 1) * 64));
        const __m512i rx0 = _mm512_xor_si512(rv0, k80);
        const __m512i rx1 = _mm512_xor_si512(rv1, k80);
        __asm__("vpdpbusd %[sv0], %[rv0], %[c0]\n\t"
                "vpdpbusd %[sv1], %[rv1], %[c1]\n\t"
                "vpdpbusd %[rx0], %[rv0], %[r20]\n\t"
                "vpdpbusd %[rx1], %[rv1], %[r21]"
                : [c0] "+v"(c0), [c1] "+v"(c1), [r20] "+v"(r20), [r21] "+v"(r21)
                : [rv0] "v"(rv0), [rv1] "v"(rv1), [sv0] "v"(sv0), [sv1] "v"(sv1), [rx0] "v"(rx0), [rx1] "v"(rx1));
        sr0 = _mm512_add_epi64(sr0, _mm512_sad_epu8(rv0, zero));
        sr1 = _mm512_add_epi64(sr1, _mm512_sad_epu8(rv1, zero));
    }
    if (i < steps) {
        const __m512i rv = load_rows64(r, r_stride, bw);
        c0               = _mm512_dpbusd_epi32(c0, rv, _mm512_loadu_si512((const __m512i*)(sx + i * 64)));
        r20              = _mm512_dpbusd_epi32(r20, rv, _mm512_xor_si512(rv, k80));
        sr0              = _mm512_add_epi64(sr0, _mm512_sad_epu8(rv, zero));
    }
    const __m128i t = hsum3_epi32(_mm512_add_epi32(c0, c1), _mm512_add_epi32(r20, r21), _mm512_add_epi64(sr0, sr1));
    return window_var(
        ss, ss2, _mm_extract_epi32(t, 2), _mm_cvtsi128_si32(t), _mm_extract_epi32(t, 1), svt_log2f(bw * bh));
}

// Inclusive prefix sum across 16 int32 lanes (AVX-512F): 4 valignd + 4 vpaddd, zero masks/memory.
static INLINE __m512i prefix_sum_16_epi32(__m512i v) {
    const __m512i z = _mm512_setzero_si512();
    v               = _mm512_add_epi32(v, _mm512_alignr_epi32(v, z, 15));
    v               = _mm512_add_epi32(v, _mm512_alignr_epi32(v, z, 14));
    v               = _mm512_add_epi32(v, _mm512_alignr_epi32(v, z, 12));
    v               = _mm512_add_epi32(v, _mm512_alignr_epi32(v, z, 8));
    return v;
}

// Precomputes exact window sum(r) and sum(r*r) for all x in [0, nx), y in [0, ny) with 2 <= nx <= 17, ny <= 64.
// Touches each ref row ONCE using AVX-512 16-lane deltas and prefix sums (replaces scalar byte-by-byte slide).
static INLINE void precompute_vw_sums(const uint8_t* ref, int rs, int bw, int bh, int nx, int ny, int32_t* srw0,
                                      int32_t* r2w0, int32_t* srw_x, int32_t* r2w_x) {
    const int       tot = bh + ny - 1;
    const int       nxd = nx - 1;
    const __mmask16 km  = (__mmask16)((1u << nxd) - 1u);
    int32_t         rr[128], rr2[128];
    DECLARE_ALIGNED(64, __m512i, d_row[128]);
    DECLARE_ALIGNED(64, __m512i, d2_row[128]);
    if (bw == 64) {
        const __m512i k80  = _mm512_set1_epi8((char)0x80);
        const __m512i zero = _mm512_setzero_si512();
        for (int r = 0; r < tot; r++) {
            const uint8_t* rp = ref + r * rs;
            const __m512i  rv = _mm512_loadu_si512((const __m512i*)rp);
            const __m512i  r2 = _mm512_dpbusd_epi32(zero, rv, _mm512_xor_si512(rv, k80));
            const __m512i  sr = _mm512_sad_epu8(rv, zero);
            const __m128i  t  = hsum3_epi32(r2, sr, zero);
            const int32_t  s1 = _mm_extract_epi32(t, 1);
            rr[r]             = s1;
            rr2[r]            = _mm_cvtsi128_si32(t) + 128 * s1;
            const __m512i ov  = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(km, rp));
            const __m512i nv  = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(km, rp + 64));
            const __m512i dv  = _mm512_sub_epi32(nv, ov);
            d_row[r]          = dv;
            d2_row[r]         = _mm512_mullo_epi32(dv, _mm512_add_epi32(nv, ov));
        }
    } else if (bw == 32) {
        const __m256i k80  = _mm256_set1_epi8((char)0x80);
        const __m256i zero = _mm256_setzero_si256();
        for (int r = 0; r < tot; r++) {
            const uint8_t* rp = ref + r * rs;
            const __m256i  rv = _mm256_loadu_si256((const __m256i*)rp);
            const __m256i  r2 = _mm256_dpbusd_epi32(zero, rv, _mm256_xor_si256(rv, k80));
            const __m256i  sr = _mm256_sad_epu8(rv, zero);
            const int32_t  s1 = (int32_t)hsum_epi32_256(sr);
            rr[r]             = s1;
            rr2[r]            = (int32_t)hsum_epi32_256(r2) + 128 * s1;
            const __m512i ov  = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(km, rp));
            const __m512i nv  = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(km, rp + 32));
            const __m512i dv  = _mm512_sub_epi32(nv, ov);
            d_row[r]          = dv;
            d2_row[r]         = _mm512_mullo_epi32(dv, _mm512_add_epi32(nv, ov));
        }
    } else {
        const __m128i k80  = _mm_set1_epi8((char)0x80);
        const __m128i zero = _mm_setzero_si128();
        for (int r = 0; r < tot; r++) {
            const uint8_t* rp = ref + r * rs;
            const __m128i  rv = _mm_loadu_si128((const __m128i*)rp);
            const __m128i  r2 = _mm_dpbusd_epi32(zero, rv, _mm_xor_si128(rv, k80));
            const __m128i  sr = _mm_sad_epu8(rv, zero);
            const int32_t  s1 = (int32_t)hsum_epi32_128(sr);
            rr[r]             = s1;
            rr2[r]            = (int32_t)hsum_epi32_128(r2) + 128 * s1;
            const __m512i ov  = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(km, rp));
            const __m512i nv  = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(km, rp + 16));
            const __m512i dv  = _mm512_sub_epi32(nv, ov);
            d_row[r]          = dv;
            d2_row[r]         = _mm512_mullo_epi32(dv, _mm512_add_epi32(nv, ov));
        }
    }
    int32_t sr0 = 0, r20 = 0;
    __m512i ad  = _mm512_setzero_si512();
    __m512i ad2 = _mm512_setzero_si512();
    for (int r = 0; r < bh; r++) {
        sr0 += rr[r];
        r20 += rr2[r];
        ad  = _mm512_add_epi32(ad, d_row[r]);
        ad2 = _mm512_add_epi32(ad2, d2_row[r]);
    }
    srw0[0] = sr0;
    r2w0[0] = r20;
    _mm512_store_si512(srw_x, _mm512_add_epi32(_mm512_set1_epi32(sr0), prefix_sum_16_epi32(ad)));
    _mm512_store_si512(r2w_x, _mm512_add_epi32(_mm512_set1_epi32(r20), prefix_sum_16_epi32(ad2)));
    for (int y = 1; y < ny; y++) {
        sr0 += rr[y + bh - 1] - rr[y - 1];
        r20 += rr2[y + bh - 1] - rr2[y - 1];
        ad      = _mm512_add_epi32(ad, _mm512_sub_epi32(d_row[y + bh - 1], d_row[y - 1]));
        ad2     = _mm512_add_epi32(ad2, _mm512_sub_epi32(d2_row[y + bh - 1], d2_row[y - 1]));
        srw0[y] = sr0;
        r2w0[y] = r20;
        _mm512_store_si512(srw_x + y * 16, _mm512_add_epi32(_mm512_set1_epi32(sr0), prefix_sum_16_epi32(ad)));
        _mm512_store_si512(r2w_x + y * 16, _mm512_add_epi32(_mm512_set1_epi32(r20), prefix_sum_16_epi32(ad2)));
    }
}

// Separate noinline helpers using precomputed AVX-512 window sums (zero scalar slide loop).
// Row sum <= 64*255 = 16,320; block sum <= 1,044,480; block sum-of-squares <= 266,338,560 (fits int32 easily).
static __attribute__((noinline)) void vw_xslide_64(const uint8_t* sx, int64_t ss, int64_t ss2, const uint8_t* ref,
                                                   int rs, int bh, int nx, int ny, int bits, uint32_t* var) {
    const __m512i zero = _mm512_setzero_si512();
    int32_t       srw0[64], r2w0[64];
    DECLARE_ALIGNED(64, int32_t, srw_x[64 * 16]);
    DECLARE_ALIGNED(64, int32_t, r2w_x[64 * 16]);
    precompute_vw_sums(ref, rs, 64, bh, nx, ny, srw0, r2w0, srw_x, r2w_x);
    for (int x = 0; x < nx; x++) {
        const uint8_t* col = ref + x;
        const int32_t* sp  = (x == 0) ? srw0 : &srw_x[x - 1];
        const int32_t* qp  = (x == 0) ? r2w0 : &r2w_x[x - 1];
        const int      sst = (x == 0) ? 1 : 16;
        int            y   = 0;
        if (bh >= 4) {
            for (; y + 3 < ny; y += 4, sp += 4 * sst, qp += 4 * sst) {
                const uint8_t* rp = col + y * rs;
                __m512i        c0 = zero, c1 = zero, c2 = zero, c3 = zero;
                __m512i        rv;
                rv = _mm512_loadu_si512((const __m512i*)rp);
                c0 = _mm512_dpbusd_epi32(c0, rv, _mm512_loadu_si512((const __m512i*)sx));
                rv = _mm512_loadu_si512((const __m512i*)(rp + rs));
                c0 = _mm512_dpbusd_epi32(c0, rv, _mm512_loadu_si512((const __m512i*)(sx + 64)));
                c1 = _mm512_dpbusd_epi32(c1, rv, _mm512_loadu_si512((const __m512i*)sx));
                rv = _mm512_loadu_si512((const __m512i*)(rp + 2 * rs));
                c0 = _mm512_dpbusd_epi32(c0, rv, _mm512_loadu_si512((const __m512i*)(sx + 128)));
                c1 = _mm512_dpbusd_epi32(c1, rv, _mm512_loadu_si512((const __m512i*)(sx + 64)));
                c2 = _mm512_dpbusd_epi32(c2, rv, _mm512_loadu_si512((const __m512i*)sx));
                for (int r = 3; r < bh; r++) {
                    rv                 = _mm512_loadu_si512((const __m512i*)(rp + r * rs));
                    const uint8_t* sxp = sx + (r - 3) * 64;
                    const __m512i  s0  = _mm512_loadu_si512((const __m512i*)(sxp + 192));
                    const __m512i  s1  = _mm512_loadu_si512((const __m512i*)(sxp + 128));
                    const __m512i  s2  = _mm512_loadu_si512((const __m512i*)(sxp + 64));
                    const __m512i  s3  = _mm512_loadu_si512((const __m512i*)sxp);
                    __asm__("vpdpbusd %[s0], %[rv], %[c0]\n\t"
                            "vpdpbusd %[s1], %[rv], %[c1]\n\t"
                            "vpdpbusd %[s2], %[rv], %[c2]\n\t"
                            "vpdpbusd %[s3], %[rv], %[c3]"
                            : [c0] "+v"(c0), [c1] "+v"(c1), [c2] "+v"(c2), [c3] "+v"(c3)
                            : [rv] "v"(rv), [s0] "v"(s0), [s1] "v"(s1), [s2] "v"(s2), [s3] "v"(s3));
                }
                rv = _mm512_loadu_si512((const __m512i*)(rp + bh * rs));
                c1 = _mm512_dpbusd_epi32(c1, rv, _mm512_loadu_si512((const __m512i*)(sx + (bh - 1) * 64)));
                c2 = _mm512_dpbusd_epi32(c2, rv, _mm512_loadu_si512((const __m512i*)(sx + (bh - 2) * 64)));
                c3 = _mm512_dpbusd_epi32(c3, rv, _mm512_loadu_si512((const __m512i*)(sx + (bh - 3) * 64)));
                rv = _mm512_loadu_si512((const __m512i*)(rp + (bh + 1) * rs));
                c2 = _mm512_dpbusd_epi32(c2, rv, _mm512_loadu_si512((const __m512i*)(sx + (bh - 1) * 64)));
                c3 = _mm512_dpbusd_epi32(c3, rv, _mm512_loadu_si512((const __m512i*)(sx + (bh - 2) * 64)));
                rv = _mm512_loadu_si512((const __m512i*)(rp + (bh + 2) * rs));
                c3 = _mm512_dpbusd_epi32(c3, rv, _mm512_loadu_si512((const __m512i*)(sx + (bh - 1) * 64)));
                const __m128i ch    = hsum4_epi32(c0, c1, c2, c3);
                var[x * ny + y + 0] = window_var_raw(ss, ss2, sp[0 * sst], _mm_extract_epi32(ch, 0), qp[0 * sst], bits);
                var[x * ny + y + 1] = window_var_raw(ss, ss2, sp[1 * sst], _mm_extract_epi32(ch, 1), qp[1 * sst], bits);
                var[x * ny + y + 2] = window_var_raw(ss, ss2, sp[2 * sst], _mm_extract_epi32(ch, 2), qp[2 * sst], bits);
                var[x * ny + y + 3] = window_var_raw(ss, ss2, sp[3 * sst], _mm_extract_epi32(ch, 3), qp[3 * sst], bits);
            }
            if (y + 2 < ny) {
                const uint8_t* rp = col + y * rs;
                __m512i        c0 = zero, c1 = zero, c2 = zero;
                __m512i        rv;
                rv = _mm512_loadu_si512((const __m512i*)rp);
                c0 = _mm512_dpbusd_epi32(c0, rv, _mm512_loadu_si512((const __m512i*)sx));
                rv = _mm512_loadu_si512((const __m512i*)(rp + rs));
                c0 = _mm512_dpbusd_epi32(c0, rv, _mm512_loadu_si512((const __m512i*)(sx + 64)));
                c1 = _mm512_dpbusd_epi32(c1, rv, _mm512_loadu_si512((const __m512i*)sx));
                for (int r = 2; r < bh; r++) {
                    rv                 = _mm512_loadu_si512((const __m512i*)(rp + r * rs));
                    const uint8_t* sxp = sx + (r - 2) * 64;
                    const __m512i  s0  = _mm512_loadu_si512((const __m512i*)(sxp + 128));
                    const __m512i  s1  = _mm512_loadu_si512((const __m512i*)(sxp + 64));
                    const __m512i  s2  = _mm512_loadu_si512((const __m512i*)sxp);
                    __asm__("vpdpbusd %[s0], %[rv], %[c0]\n\t"
                            "vpdpbusd %[s1], %[rv], %[c1]\n\t"
                            "vpdpbusd %[s2], %[rv], %[c2]"
                            : [c0] "+v"(c0), [c1] "+v"(c1), [c2] "+v"(c2)
                            : [rv] "v"(rv), [s0] "v"(s0), [s1] "v"(s1), [s2] "v"(s2));
                }
                rv = _mm512_loadu_si512((const __m512i*)(rp + bh * rs));
                c1 = _mm512_dpbusd_epi32(c1, rv, _mm512_loadu_si512((const __m512i*)(sx + (bh - 1) * 64)));
                c2 = _mm512_dpbusd_epi32(c2, rv, _mm512_loadu_si512((const __m512i*)(sx + (bh - 2) * 64)));
                rv = _mm512_loadu_si512((const __m512i*)(rp + (bh + 1) * rs));
                c2 = _mm512_dpbusd_epi32(c2, rv, _mm512_loadu_si512((const __m512i*)(sx + (bh - 1) * 64)));
                const __m128i ch    = hsum3_epi32(c0, c1, c2);
                var[x * ny + y + 0] = window_var_raw(ss, ss2, sp[0 * sst], _mm_extract_epi32(ch, 0), qp[0 * sst], bits);
                var[x * ny + y + 1] = window_var_raw(ss, ss2, sp[1 * sst], _mm_extract_epi32(ch, 1), qp[1 * sst], bits);
                var[x * ny + y + 2] = window_var_raw(ss, ss2, sp[2 * sst], _mm_extract_epi32(ch, 2), qp[2 * sst], bits);
                continue;
            }
            if (y + 1 < ny) {
                const uint8_t* rp = col + y * rs;
                __m512i        c0 = zero, c1 = zero;
                __m512i        rv = _mm512_loadu_si512((const __m512i*)rp);
                c0                = _mm512_dpbusd_epi32(c0, rv, _mm512_loadu_si512((const __m512i*)sx));
                for (int r = 1; r < bh; r++) {
                    rv                 = _mm512_loadu_si512((const __m512i*)(rp + r * rs));
                    const uint8_t* sxp = sx + (r - 1) * 64;
                    const __m512i  s0  = _mm512_loadu_si512((const __m512i*)(sxp + 64));
                    const __m512i  s1  = _mm512_loadu_si512((const __m512i*)sxp);
                    __asm__("vpdpbusd %[s0], %[rv], %[c0]\n\t"
                            "vpdpbusd %[s1], %[rv], %[c1]"
                            : [c0] "+v"(c0), [c1] "+v"(c1)
                            : [rv] "v"(rv), [s0] "v"(s0), [s1] "v"(s1));
                }
                rv = _mm512_loadu_si512((const __m512i*)(rp + bh * rs));
                c1 = _mm512_dpbusd_epi32(c1, rv, _mm512_loadu_si512((const __m512i*)(sx + (bh - 1) * 64)));
                const __m128i ch    = hsum3_epi32(c0, c1, zero);
                var[x * ny + y + 0] = window_var_raw(ss, ss2, sp[0 * sst], _mm_extract_epi32(ch, 0), qp[0 * sst], bits);
                var[x * ny + y + 1] = window_var_raw(ss, ss2, sp[1 * sst], _mm_extract_epi32(ch, 1), qp[1 * sst], bits);
                continue;
            }
        }
        for (; y < ny; y++, sp += sst, qp += sst) {
            __m512i        c0 = zero, c1 = zero;
            const uint8_t* rp = col + y * rs;
            int            r  = 0;
            for (; r + 1 < bh; r += 2) {
                const __m512i rv0 = _mm512_loadu_si512((const __m512i*)(rp + r * rs));
                const __m512i rv1 = _mm512_loadu_si512((const __m512i*)(rp + (r + 1) * rs));
                const __m512i s0  = _mm512_loadu_si512((const __m512i*)(sx + r * 64));
                const __m512i s1  = _mm512_loadu_si512((const __m512i*)(sx + (r + 1) * 64));
                __asm__("vpdpbusd %[s0], %[rv0], %[c0]\n\t"
                        "vpdpbusd %[s1], %[rv1], %[c1]"
                        : [c0] "+v"(c0), [c1] "+v"(c1)
                        : [rv0] "v"(rv0), [rv1] "v"(rv1), [s0] "v"(s0), [s1] "v"(s1));
            }
            if (r < bh) {
                c0 = _mm512_dpbusd_epi32(c0,
                                         _mm512_loadu_si512((const __m512i*)(rp + r * rs)),
                                         _mm512_loadu_si512((const __m512i*)(sx + r * 64)));
            }
            var[x * ny + y] = window_var_raw(ss, ss2, *sp, hsum_epi32(_mm512_add_epi32(c0, c1)), *qp, bits);
        }
    }
}

static __attribute__((noinline)) void vw_xslide_32(const uint8_t* sx, int64_t ss, int64_t ss2, const uint8_t* ref,
                                                   int rs, int bh, int nx, int ny, int bits, uint32_t* var) {
    const __m256i zero = _mm256_setzero_si256();
    int32_t       srw0[64], r2w0[64];
    DECLARE_ALIGNED(64, int32_t, srw_x[64 * 16]);
    DECLARE_ALIGNED(64, int32_t, r2w_x[64 * 16]);
    precompute_vw_sums(ref, rs, 32, bh, nx, ny, srw0, r2w0, srw_x, r2w_x);
    for (int x = 0; x < nx; x++) {
        const uint8_t* col = ref + x;
        const int32_t* sp  = (x == 0) ? srw0 : &srw_x[x - 1];
        const int32_t* qp  = (x == 0) ? r2w0 : &r2w_x[x - 1];
        const int      sst = (x == 0) ? 1 : 16;
        int            y   = 0;
        if (bh >= 4) {
            for (; y + 3 < ny; y += 4, sp += 4 * sst, qp += 4 * sst) {
                const uint8_t* rp = col + y * rs;
                __m256i        c0 = zero, c1 = zero, c2 = zero, c3 = zero;
                __m256i        rv;
                rv = _mm256_loadu_si256((const __m256i*)rp);
                c0 = _mm256_dpbusd_epi32(c0, rv, _mm256_loadu_si256((const __m256i*)sx));
                rv = _mm256_loadu_si256((const __m256i*)(rp + rs));
                c0 = _mm256_dpbusd_epi32(c0, rv, _mm256_loadu_si256((const __m256i*)(sx + 32)));
                c1 = _mm256_dpbusd_epi32(c1, rv, _mm256_loadu_si256((const __m256i*)sx));
                rv = _mm256_loadu_si256((const __m256i*)(rp + 2 * rs));
                c0 = _mm256_dpbusd_epi32(c0, rv, _mm256_loadu_si256((const __m256i*)(sx + 64)));
                c1 = _mm256_dpbusd_epi32(c1, rv, _mm256_loadu_si256((const __m256i*)(sx + 32)));
                c2 = _mm256_dpbusd_epi32(c2, rv, _mm256_loadu_si256((const __m256i*)sx));
                for (int r = 3; r < bh; r++) {
                    rv                 = _mm256_loadu_si256((const __m256i*)(rp + r * rs));
                    const uint8_t* sxp = sx + (r - 3) * 32;
                    const __m256i  s0  = _mm256_loadu_si256((const __m256i*)(sxp + 96));
                    const __m256i  s1  = _mm256_loadu_si256((const __m256i*)(sxp + 64));
                    const __m256i  s2  = _mm256_loadu_si256((const __m256i*)(sxp + 32));
                    const __m256i  s3  = _mm256_loadu_si256((const __m256i*)sxp);
                    __asm__("vpdpbusd %[s0], %[rv], %[c0]\n\t"
                            "vpdpbusd %[s1], %[rv], %[c1]\n\t"
                            "vpdpbusd %[s2], %[rv], %[c2]\n\t"
                            "vpdpbusd %[s3], %[rv], %[c3]"
                            : [c0] "+v"(c0), [c1] "+v"(c1), [c2] "+v"(c2), [c3] "+v"(c3)
                            : [rv] "v"(rv), [s0] "v"(s0), [s1] "v"(s1), [s2] "v"(s2), [s3] "v"(s3));
                }
                rv = _mm256_loadu_si256((const __m256i*)(rp + bh * rs));
                c1 = _mm256_dpbusd_epi32(c1, rv, _mm256_loadu_si256((const __m256i*)(sx + (bh - 1) * 32)));
                c2 = _mm256_dpbusd_epi32(c2, rv, _mm256_loadu_si256((const __m256i*)(sx + (bh - 2) * 32)));
                c3 = _mm256_dpbusd_epi32(c3, rv, _mm256_loadu_si256((const __m256i*)(sx + (bh - 3) * 32)));
                rv = _mm256_loadu_si256((const __m256i*)(rp + (bh + 1) * rs));
                c2 = _mm256_dpbusd_epi32(c2, rv, _mm256_loadu_si256((const __m256i*)(sx + (bh - 1) * 32)));
                c3 = _mm256_dpbusd_epi32(c3, rv, _mm256_loadu_si256((const __m256i*)(sx + (bh - 2) * 32)));
                rv = _mm256_loadu_si256((const __m256i*)(rp + (bh + 2) * rs));
                c3 = _mm256_dpbusd_epi32(c3, rv, _mm256_loadu_si256((const __m256i*)(sx + (bh - 1) * 32)));
                const __m128i ch    = hsum4_epi32_256(c0, c1, c2, c3);
                var[x * ny + y + 0] = window_var_raw(ss, ss2, sp[0 * sst], _mm_extract_epi32(ch, 0), qp[0 * sst], bits);
                var[x * ny + y + 1] = window_var_raw(ss, ss2, sp[1 * sst], _mm_extract_epi32(ch, 1), qp[1 * sst], bits);
                var[x * ny + y + 2] = window_var_raw(ss, ss2, sp[2 * sst], _mm_extract_epi32(ch, 2), qp[2 * sst], bits);
                var[x * ny + y + 3] = window_var_raw(ss, ss2, sp[3 * sst], _mm_extract_epi32(ch, 3), qp[3 * sst], bits);
            }
            if (y + 2 < ny) {
                const uint8_t* rp = col + y * rs;
                __m256i        c0 = zero, c1 = zero, c2 = zero;
                __m256i        rv;
                rv = _mm256_loadu_si256((const __m256i*)rp);
                c0 = _mm256_dpbusd_epi32(c0, rv, _mm256_loadu_si256((const __m256i*)sx));
                rv = _mm256_loadu_si256((const __m256i*)(rp + rs));
                c0 = _mm256_dpbusd_epi32(c0, rv, _mm256_loadu_si256((const __m256i*)(sx + 32)));
                c1 = _mm256_dpbusd_epi32(c1, rv, _mm256_loadu_si256((const __m256i*)sx));
                for (int r = 2; r < bh; r++) {
                    rv                 = _mm256_loadu_si256((const __m256i*)(rp + r * rs));
                    const uint8_t* sxp = sx + (r - 2) * 32;
                    const __m256i  s0  = _mm256_loadu_si256((const __m256i*)(sxp + 64));
                    const __m256i  s1  = _mm256_loadu_si256((const __m256i*)(sxp + 32));
                    const __m256i  s2  = _mm256_loadu_si256((const __m256i*)sxp);
                    __asm__("vpdpbusd %[s0], %[rv], %[c0]\n\t"
                            "vpdpbusd %[s1], %[rv], %[c1]\n\t"
                            "vpdpbusd %[s2], %[rv], %[c2]"
                            : [c0] "+v"(c0), [c1] "+v"(c1), [c2] "+v"(c2)
                            : [rv] "v"(rv), [s0] "v"(s0), [s1] "v"(s1), [s2] "v"(s2));
                }
                rv = _mm256_loadu_si256((const __m256i*)(rp + bh * rs));
                c1 = _mm256_dpbusd_epi32(c1, rv, _mm256_loadu_si256((const __m256i*)(sx + (bh - 1) * 32)));
                c2 = _mm256_dpbusd_epi32(c2, rv, _mm256_loadu_si256((const __m256i*)(sx + (bh - 2) * 32)));
                rv = _mm256_loadu_si256((const __m256i*)(rp + (bh + 1) * rs));
                c2 = _mm256_dpbusd_epi32(c2, rv, _mm256_loadu_si256((const __m256i*)(sx + (bh - 1) * 32)));
                const __m128i ch    = hsum4_epi32_256(c0, c1, c2, zero);
                var[x * ny + y + 0] = window_var_raw(ss, ss2, sp[0 * sst], _mm_extract_epi32(ch, 0), qp[0 * sst], bits);
                var[x * ny + y + 1] = window_var_raw(ss, ss2, sp[1 * sst], _mm_extract_epi32(ch, 1), qp[1 * sst], bits);
                var[x * ny + y + 2] = window_var_raw(ss, ss2, sp[2 * sst], _mm_extract_epi32(ch, 2), qp[2 * sst], bits);
                continue;
            }
            if (y + 1 < ny) {
                const uint8_t* rp = col + y * rs;
                __m256i        c0 = zero, c1 = zero;
                __m256i        rv = _mm256_loadu_si256((const __m256i*)rp);
                c0                = _mm256_dpbusd_epi32(c0, rv, _mm256_loadu_si256((const __m256i*)sx));
                for (int r = 1; r < bh; r++) {
                    rv                 = _mm256_loadu_si256((const __m256i*)(rp + r * rs));
                    const uint8_t* sxp = sx + (r - 1) * 32;
                    const __m256i  s0  = _mm256_loadu_si256((const __m256i*)(sxp + 32));
                    const __m256i  s1  = _mm256_loadu_si256((const __m256i*)sxp);
                    __asm__("vpdpbusd %[s0], %[rv], %[c0]\n\t"
                            "vpdpbusd %[s1], %[rv], %[c1]"
                            : [c0] "+v"(c0), [c1] "+v"(c1)
                            : [rv] "v"(rv), [s0] "v"(s0), [s1] "v"(s1));
                }
                rv = _mm256_loadu_si256((const __m256i*)(rp + bh * rs));
                c1 = _mm256_dpbusd_epi32(c1, rv, _mm256_loadu_si256((const __m256i*)(sx + (bh - 1) * 32)));
                const __m128i ch    = hsum4_epi32_256(c0, c1, zero, zero);
                var[x * ny + y + 0] = window_var_raw(ss, ss2, sp[0 * sst], _mm_extract_epi32(ch, 0), qp[0 * sst], bits);
                var[x * ny + y + 1] = window_var_raw(ss, ss2, sp[1 * sst], _mm_extract_epi32(ch, 1), qp[1 * sst], bits);
                continue;
            }
        }
        for (; y < ny; y++, sp += sst, qp += sst) {
            __m256i        c0 = zero, c1 = zero;
            const uint8_t* rp = col + y * rs;
            int            r  = 0;
            for (; r + 1 < bh; r += 2) {
                const __m256i rv0 = _mm256_loadu_si256((const __m256i*)(rp + r * rs));
                const __m256i rv1 = _mm256_loadu_si256((const __m256i*)(rp + (r + 1) * rs));
                const __m256i s0  = _mm256_loadu_si256((const __m256i*)(sx + r * 32));
                const __m256i s1  = _mm256_loadu_si256((const __m256i*)(sx + (r + 1) * 32));
                __asm__("vpdpbusd %[s0], %[rv0], %[c0]\n\t"
                        "vpdpbusd %[s1], %[rv1], %[c1]"
                        : [c0] "+v"(c0), [c1] "+v"(c1)
                        : [rv0] "v"(rv0), [rv1] "v"(rv1), [s0] "v"(s0), [s1] "v"(s1));
            }
            if (r < bh) {
                c0 = _mm256_dpbusd_epi32(c0,
                                         _mm256_loadu_si256((const __m256i*)(rp + r * rs)),
                                         _mm256_loadu_si256((const __m256i*)(sx + r * 32)));
            }
            var[x * ny + y] = window_var_raw(ss, ss2, *sp, hsum_epi32_256(_mm256_add_epi32(c0, c1)), *qp, bits);
        }
    }
}

static __attribute__((noinline)) void vw_xslide_16(const uint8_t* sx, int64_t ss, int64_t ss2, const uint8_t* ref,
                                                   int rs, int bh, int nx, int ny, int bits, uint32_t* var) {
    const __m128i zero = _mm_setzero_si128();
    int32_t       srw0[64], r2w0[64];
    DECLARE_ALIGNED(64, int32_t, srw_x[64 * 16]);
    DECLARE_ALIGNED(64, int32_t, r2w_x[64 * 16]);
    precompute_vw_sums(ref, rs, 16, bh, nx, ny, srw0, r2w0, srw_x, r2w_x);
    for (int x = 0; x < nx; x++) {
        const uint8_t* col = ref + x;
        const int32_t* sp  = (x == 0) ? srw0 : &srw_x[x - 1];
        const int32_t* qp  = (x == 0) ? r2w0 : &r2w_x[x - 1];
        const int      sst = (x == 0) ? 1 : 16;
        int            y   = 0;
        if (bh >= 4) {
            for (; y + 3 < ny; y += 4, sp += 4 * sst, qp += 4 * sst) {
                const uint8_t* rp = col + y * rs;
                __m128i        c0 = zero, c1 = zero, c2 = zero, c3 = zero;
                __m128i        rv;
                rv = _mm_loadu_si128((const __m128i*)rp);
                c0 = _mm_dpbusd_epi32(c0, rv, _mm_loadu_si128((const __m128i*)sx));
                rv = _mm_loadu_si128((const __m128i*)(rp + rs));
                c0 = _mm_dpbusd_epi32(c0, rv, _mm_loadu_si128((const __m128i*)(sx + 16)));
                c1 = _mm_dpbusd_epi32(c1, rv, _mm_loadu_si128((const __m128i*)sx));
                rv = _mm_loadu_si128((const __m128i*)(rp + 2 * rs));
                c0 = _mm_dpbusd_epi32(c0, rv, _mm_loadu_si128((const __m128i*)(sx + 32)));
                c1 = _mm_dpbusd_epi32(c1, rv, _mm_loadu_si128((const __m128i*)(sx + 16)));
                c2 = _mm_dpbusd_epi32(c2, rv, _mm_loadu_si128((const __m128i*)sx));
                for (int r = 3; r < bh; r++) {
                    rv                 = _mm_loadu_si128((const __m128i*)(rp + r * rs));
                    const uint8_t* sxp = sx + (r - 3) * 16;
                    const __m128i  s0  = _mm_loadu_si128((const __m128i*)(sxp + 48));
                    const __m128i  s1  = _mm_loadu_si128((const __m128i*)(sxp + 32));
                    const __m128i  s2  = _mm_loadu_si128((const __m128i*)(sxp + 16));
                    const __m128i  s3  = _mm_loadu_si128((const __m128i*)sxp);
                    __asm__("vpdpbusd %[s0], %[rv], %[c0]\n\t"
                            "vpdpbusd %[s1], %[rv], %[c1]\n\t"
                            "vpdpbusd %[s2], %[rv], %[c2]\n\t"
                            "vpdpbusd %[s3], %[rv], %[c3]"
                            : [c0] "+v"(c0), [c1] "+v"(c1), [c2] "+v"(c2), [c3] "+v"(c3)
                            : [rv] "v"(rv), [s0] "v"(s0), [s1] "v"(s1), [s2] "v"(s2), [s3] "v"(s3));
                }
                rv = _mm_loadu_si128((const __m128i*)(rp + bh * rs));
                c1 = _mm_dpbusd_epi32(c1, rv, _mm_loadu_si128((const __m128i*)(sx + (bh - 1) * 16)));
                c2 = _mm_dpbusd_epi32(c2, rv, _mm_loadu_si128((const __m128i*)(sx + (bh - 2) * 16)));
                c3 = _mm_dpbusd_epi32(c3, rv, _mm_loadu_si128((const __m128i*)(sx + (bh - 3) * 16)));
                rv = _mm_loadu_si128((const __m128i*)(rp + (bh + 1) * rs));
                c2 = _mm_dpbusd_epi32(c2, rv, _mm_loadu_si128((const __m128i*)(sx + (bh - 1) * 16)));
                c3 = _mm_dpbusd_epi32(c3, rv, _mm_loadu_si128((const __m128i*)(sx + (bh - 2) * 16)));
                rv = _mm_loadu_si128((const __m128i*)(rp + (bh + 2) * rs));
                c3 = _mm_dpbusd_epi32(c3, rv, _mm_loadu_si128((const __m128i*)(sx + (bh - 1) * 16)));
                const __m128i ch    = hsum4_epi32_128(c0, c1, c2, c3);
                var[x * ny + y + 0] = window_var_raw(ss, ss2, sp[0 * sst], _mm_extract_epi32(ch, 0), qp[0 * sst], bits);
                var[x * ny + y + 1] = window_var_raw(ss, ss2, sp[1 * sst], _mm_extract_epi32(ch, 1), qp[1 * sst], bits);
                var[x * ny + y + 2] = window_var_raw(ss, ss2, sp[2 * sst], _mm_extract_epi32(ch, 2), qp[2 * sst], bits);
                var[x * ny + y + 3] = window_var_raw(ss, ss2, sp[3 * sst], _mm_extract_epi32(ch, 3), qp[3 * sst], bits);
            }
            if (y + 2 < ny) {
                const uint8_t* rp = col + y * rs;
                __m128i        c0 = zero, c1 = zero, c2 = zero;
                __m128i        rv;
                rv = _mm_loadu_si128((const __m128i*)rp);
                c0 = _mm_dpbusd_epi32(c0, rv, _mm_loadu_si128((const __m128i*)sx));
                rv = _mm_loadu_si128((const __m128i*)(rp + rs));
                c0 = _mm_dpbusd_epi32(c0, rv, _mm_loadu_si128((const __m128i*)(sx + 16)));
                c1 = _mm_dpbusd_epi32(c1, rv, _mm_loadu_si128((const __m128i*)sx));
                for (int r = 2; r < bh; r++) {
                    rv                 = _mm_loadu_si128((const __m128i*)(rp + r * rs));
                    const uint8_t* sxp = sx + (r - 2) * 16;
                    const __m128i  s0  = _mm_loadu_si128((const __m128i*)(sxp + 32));
                    const __m128i  s1  = _mm_loadu_si128((const __m128i*)(sxp + 16));
                    const __m128i  s2  = _mm_loadu_si128((const __m128i*)sxp);
                    __asm__("vpdpbusd %[s0], %[rv], %[c0]\n\t"
                            "vpdpbusd %[s1], %[rv], %[c1]\n\t"
                            "vpdpbusd %[s2], %[rv], %[c2]"
                            : [c0] "+v"(c0), [c1] "+v"(c1), [c2] "+v"(c2)
                            : [rv] "v"(rv), [s0] "v"(s0), [s1] "v"(s1), [s2] "v"(s2));
                }
                rv = _mm_loadu_si128((const __m128i*)(rp + bh * rs));
                c1 = _mm_dpbusd_epi32(c1, rv, _mm_loadu_si128((const __m128i*)(sx + (bh - 1) * 16)));
                c2 = _mm_dpbusd_epi32(c2, rv, _mm_loadu_si128((const __m128i*)(sx + (bh - 2) * 16)));
                rv = _mm_loadu_si128((const __m128i*)(rp + (bh + 1) * rs));
                c2 = _mm_dpbusd_epi32(c2, rv, _mm_loadu_si128((const __m128i*)(sx + (bh - 1) * 16)));
                const __m128i ch    = hsum4_epi32_128(c0, c1, c2, zero);
                var[x * ny + y + 0] = window_var_raw(ss, ss2, sp[0 * sst], _mm_extract_epi32(ch, 0), qp[0 * sst], bits);
                var[x * ny + y + 1] = window_var_raw(ss, ss2, sp[1 * sst], _mm_extract_epi32(ch, 1), qp[1 * sst], bits);
                var[x * ny + y + 2] = window_var_raw(ss, ss2, sp[2 * sst], _mm_extract_epi32(ch, 2), qp[2 * sst], bits);
                continue;
            }
            if (y + 1 < ny) {
                const uint8_t* rp = col + y * rs;
                __m128i        c0 = zero, c1 = zero;
                __m128i        rv = _mm_loadu_si128((const __m128i*)rp);
                c0                = _mm_dpbusd_epi32(c0, rv, _mm_loadu_si128((const __m128i*)sx));
                for (int r = 1; r < bh; r++) {
                    rv                 = _mm_loadu_si128((const __m128i*)(rp + r * rs));
                    const uint8_t* sxp = sx + (r - 1) * 16;
                    const __m128i  s0  = _mm_loadu_si128((const __m128i*)(sxp + 16));
                    const __m128i  s1  = _mm_loadu_si128((const __m128i*)sxp);
                    __asm__("vpdpbusd %[s0], %[rv], %[c0]\n\t"
                            "vpdpbusd %[s1], %[rv], %[c1]"
                            : [c0] "+v"(c0), [c1] "+v"(c1)
                            : [rv] "v"(rv), [s0] "v"(s0), [s1] "v"(s1));
                }
                rv = _mm_loadu_si128((const __m128i*)(rp + bh * rs));
                c1 = _mm_dpbusd_epi32(c1, rv, _mm_loadu_si128((const __m128i*)(sx + (bh - 1) * 16)));
                const __m128i ch    = hsum4_epi32_128(c0, c1, zero, zero);
                var[x * ny + y + 0] = window_var_raw(ss, ss2, sp[0 * sst], _mm_extract_epi32(ch, 0), qp[0 * sst], bits);
                var[x * ny + y + 1] = window_var_raw(ss, ss2, sp[1 * sst], _mm_extract_epi32(ch, 1), qp[1 * sst], bits);
                continue;
            }
        }
        for (; y < ny; y++, sp += sst, qp += sst) {
            __m128i        c0 = zero, c1 = zero;
            const uint8_t* rp = col + y * rs;
            int            r  = 0;
            for (; r + 1 < bh; r += 2) {
                const __m128i rv0 = _mm_loadu_si128((const __m128i*)(rp + r * rs));
                const __m128i rv1 = _mm_loadu_si128((const __m128i*)(rp + (r + 1) * rs));
                const __m128i s0  = _mm_loadu_si128((const __m128i*)(sx + r * 16));
                const __m128i s1  = _mm_loadu_si128((const __m128i*)(sx + (r + 1) * 16));
                __asm__("vpdpbusd %[s0], %[rv0], %[c0]\n\t"
                        "vpdpbusd %[s1], %[rv1], %[c1]"
                        : [c0] "+v"(c0), [c1] "+v"(c1)
                        : [rv0] "v"(rv0), [rv1] "v"(rv1), [s0] "v"(s0), [s1] "v"(s1));
            }
            if (r < bh) {
                c0 = _mm_dpbusd_epi32(c0,
                                      _mm_loadu_si128((const __m128i*)(rp + r * rs)),
                                      _mm_loadu_si128((const __m128i*)(sx + r * 16)));
            }
            var[x * ny + y] = window_var_raw(ss, ss2, *sp, hsum_epi32_128(_mm_add_epi32(c0, c1)), *qp, bits);
        }
    }
}

// Variances of the bw x bh source block against the nx x ny full-pel positions whose top-left starts at ref;
// var[x * ny + y]. bw is 16, 32 or 64, bh at most 64 and bw * bh a multiple of 64.
void svt_aom_variance_window_avx512icl(const uint8_t* src, int src_stride, const uint8_t* ref, int ref_stride, int bw,
                                       int bh, int nx, int ny, uint32_t* var) {
    DECLARE_ALIGNED(64, uint8_t, sx[64 * 64]);
    int64_t ss, ss2;
    prep_src(src, src_stride, bw, bh, sx, &ss, &ss2);
    if (nx >= 2 && nx <= 17 && ny > 0 && ny <= 64 && bh + ny - 1 <= 128) {
        const int bits = svt_log2f(bw * bh);
        if (bw == 64) {
            vw_xslide_64(sx, ss, ss2, ref, ref_stride, bh, nx, ny, bits, var);
            return;
        }
        if (bw == 32) {
            vw_xslide_32(sx, ss, ss2, ref, ref_stride, bh, nx, ny, bits, var);
            return;
        }
        if (bw == 16) {
            vw_xslide_16(sx, ss, ss2, ref, ref_stride, bh, nx, ny, bits, var);
            return;
        }
    }
    for (int x = 0; x < nx; x++) {
        for (int y = 0; y < ny; y++) {
            var[x * ny + y] = var_vs_prepped(sx, ss, ss2, ref + y * ref_stride + x, ref_stride, bw, bh);
        }
    }
}

// bw is 16, 32 or 64, bh at most 64 and bw * bh a multiple of 64
void svt_aom_src_var_prep_avx512icl(SrcVarCtx* c, const uint8_t* src, int stride, int bw, int bh) {
    c->src    = src;
    c->stride = stride;
    c->bw     = bw;
    c->bh     = bh;
    prep_src(src, stride, bw, bh, c->sx, &c->ss, &c->ss2);
}

uint32_t svt_aom_src_var_avx512icl(const SrcVarCtx* c, const uint8_t* pred, int pred_stride) {
    return var_vs_prepped(c->sx, c->ss, c->ss2, pred, pred_stride, c->bw, c->bh);
}
