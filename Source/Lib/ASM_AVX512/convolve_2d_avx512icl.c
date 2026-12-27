/*
 * Copyright (c) 2026, Alliance for Open Media / SVT-AV1 Hybrid Project. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0.
 */

#include "definitions.h"

#if EN_AVX512_SUPPORT

#include "memory_sse4_1.h"
#include "common_dsp_rtcd.h"
#include "convolve.h"
#include "convolve_avx2.h"
#include "convolve_avx512.h"
#include "synonyms.h"
#include <immintrin.h>

// h_v2.6: AVX-512VL-VNNI vertical convolve_2d_sr kernels (compiled with -mavx512vnni).
// 1. Replaces (vpmaddwd + vpaddd + round vpaddd) with fused vpdpwssd starting from round=1024:
//    - 6-tap: 6 -> 3 ops (and 6 -> 2 ops on symmetric half-pel subpel_y_q4 == 8!)
//    - 8-tap: 8 -> 4 ops
//    - 2-tap: 2 -> 1 op
// 2. Processes w >= 64 in 32-column strips (x += 32 instead of x += 64), eliminating ALL
//    40 ZMM stack spills in ver_6tap (776 B -> 0 B) and 84 ZMM stack spills in ver_8tap (1,992 B -> 0 B)!
// 3. Uses 256-bit AVX-512VL-VNNI (_mm256_dpwssd_epi32) on w == 16 (zero ZMM frequency dip).

void svt_av1_convolve_2d_sr_hor_2tap_avx512(const uint8_t* const src, const int32_t src_stride, const int32_t w,
                                            const int32_t h, const InterpFilterParams* const filter_params_x,
                                            const int32_t subpel_x_q4, int16_t* const im_block);
void svt_av1_convolve_2d_sr_hor_6tap_avx512(const uint8_t* const src, const int32_t src_stride, const int32_t w,
                                            const int32_t h, const InterpFilterParams* const filter_params_x,
                                            const int32_t subpel_x_q4, int16_t* const im_block);
void svt_av1_convolve_2d_sr_hor_8tap_avx512(const uint8_t* const src, const int32_t src_stride, const int32_t w,
                                            const int32_t h, const InterpFilterParams* const filter_params_x,
                                            const int32_t subpel_x_q4, int16_t* const im_block);
void svt_av1_convolve_2d_sr_ver_2tap_avx512(const int16_t* const im_block, const int32_t w, const int32_t h,
                                            const InterpFilterParams* const filter_params_y, const int32_t subpel_y_q4,
                                            uint8_t* dst, const int32_t dst_stride);
void svt_av1_convolve_2d_sr_ver_2tap_half_avx512(const int16_t* const im_block, const int32_t w, const int32_t h,
                                                 const InterpFilterParams* const filter_params_y,
                                                 const int32_t subpel_y_q4, uint8_t* dst, const int32_t dst_stride);
void svt_av1_convolve_2d_sr_ver_6tap_avx512(const int16_t* const im_block, const int32_t w, const int32_t h,
                                            const InterpFilterParams* const filter_params_y, const int32_t subpel_y_q4,
                                            uint8_t* dst, const int32_t dst_stride);
void svt_av1_convolve_2d_sr_ver_8tap_avx512(const int16_t* const im_block, const int32_t w, const int32_t h,
                                            const InterpFilterParams* const filter_params_y, const int32_t subpel_y_q4,
                                            uint8_t* dst, const int32_t dst_stride);

static INLINE __m512i convolve16_2tap_vnni(const __m512i ss, const __m512i c0, const __m512i rnd) {
    return _mm512_dpwssd_epi32(rnd, ss, c0);
}

static INLINE __m512i convolve16_6tap_vnni(const __m512i ss[3], const __m512i c[3], const __m512i rnd) {
    __m512i acc = _mm512_dpwssd_epi32(rnd, ss[0], c[0]);
    acc         = _mm512_dpwssd_epi32(acc, ss[1], c[1]);
    return _mm512_dpwssd_epi32(acc, ss[2], c[2]);
}

static INLINE __m512i convolve16_8tap_vnni(const __m512i ss[4], const __m512i c[4], const __m512i rnd) {
    __m512i acc = _mm512_dpwssd_epi32(rnd, ss[0], c[0]);
    acc         = _mm512_dpwssd_epi32(acc, ss[1], c[1]);
    acc         = _mm512_dpwssd_epi32(acc, ss[2], c[2]);
    return _mm512_dpwssd_epi32(acc, ss[3], c[3]);
}

static INLINE __m256i convolve16_2tap_vnni256(const __m256i ss, const __m256i c0, const __m256i rnd) {
    return _mm256_dpwssd_epi32(rnd, ss, c0);
}

static INLINE __m256i convolve16_4tap_vnni256(const __m256i ss[2], const __m256i c[2], const __m256i rnd) {
    __m256i acc = _mm256_dpwssd_epi32(rnd, ss[0], c[0]);
    return _mm256_dpwssd_epi32(acc, ss[1], c[1]);
}

static INLINE __m256i convolve16_6tap_vnni256(const __m256i ss[3], const __m256i c[3], const __m256i rnd) {
    __m256i acc = _mm256_dpwssd_epi32(rnd, ss[0], c[0]);
    acc         = _mm256_dpwssd_epi32(acc, ss[1], c[1]);
    return _mm256_dpwssd_epi32(acc, ss[2], c[2]);
}

static INLINE __m256i convolve16_8tap_vnni256(const __m256i ss[4], const __m256i c[4], const __m256i rnd) {
    __m256i acc = _mm256_dpwssd_epi32(rnd, ss[0], c[0]);
    acc         = _mm256_dpwssd_epi32(acc, ss[1], c[1]);
    acc         = _mm256_dpwssd_epi32(acc, ss[2], c[2]);
    return _mm256_dpwssd_epi32(acc, ss[3], c[3]);
}

static INLINE void xy_y_round_store_32x2_nornd_avx512(const __m512i r0[2], const __m512i r1[2],
                                                      uint8_t* const dst, const ptrdiff_t stride) {
    const __m512i ra = _mm512_packs_epi32(_mm512_srai_epi32(r0[0], 11), _mm512_srai_epi32(r0[1], 11));
    const __m512i rb = _mm512_packs_epi32(_mm512_srai_epi32(r1[0], 11), _mm512_srai_epi32(r1[1], 11));
    xy_y_pack_store_32x2_avx512(ra, rb, dst, stride);
}

// h_v2.7: For w >= 64, pair even/odd 32-col halves so each output row is written with a single
// full 64 B _mm512_storeu_si512 (zero scalar 8B stores, zero GPR extracts, zero cross-lane permutes!).
// t0 = packus(ra0, rb0), t1 = packus(ra1, rb1) -> unpacklo/hi_epi64 directly yields row0[0..63]/row1[0..63].
static INLINE __m512i xy_y_pack_pair_nornd_avx512(const __m512i r0[2], const __m512i r1[2]) {
    const __m512i ra = _mm512_packs_epi32(_mm512_srai_epi32(r0[0], 11), _mm512_srai_epi32(r0[1], 11));
    const __m512i rb = _mm512_packs_epi32(_mm512_srai_epi32(r1[0], 11), _mm512_srai_epi32(r1[1], 11));
    return _mm512_packus_epi16(ra, rb);
}

static INLINE void xy_y_store_64x2_from_pair_avx512(const __m512i t0, const __m512i t1, uint8_t* const dst,
                                                    const ptrdiff_t stride) {
    _mm512_storeu_si512((__m512i*)dst, _mm512_unpacklo_epi64(t0, t1));
    _mm512_storeu_si512((__m512i*)(dst + stride), _mm512_unpackhi_epi64(t0, t1));
}

static INLINE void xy_y_round_store_16x2_nornd_avx2(const __m256i r[4], uint8_t* const dst, const ptrdiff_t stride) {
    const __m256i ra = _mm256_packs_epi32(_mm256_srai_epi32(r[0], 11), _mm256_srai_epi32(r[1], 11));
    const __m256i rb = _mm256_packs_epi32(_mm256_srai_epi32(r[2], 11), _mm256_srai_epi32(r[3], 11));
    xy_y_pack_store_16x2_avx2(ra, rb, dst, stride);
}

static void convolve_2d_sr_ver_2tap_vnni(const int16_t* const im_block, const int32_t w, const int32_t h,
                                         const InterpFilterParams* const filter_params_y, const int32_t subpel_y_q4,
                                         uint8_t* dst, const int32_t dst_stride) {
    if (w <= 8) {
        svt_av1_convolve_2d_sr_ver_2tap_avx512(im_block, w, h, filter_params_y, subpel_y_q4, dst, dst_stride);
        return;
    }

    const int16_t* im = im_block;
    int32_t        y  = h;

    if (w == 16) {
        const __m256i rnd = _mm256_set1_epi32(1024);
        __m256i       c0;
        prepare_coeffs_2tap_avx2(filter_params_y, subpel_y_q4, &c0);
        __m256i s0 = _mm256_loadu_si256((const __m256i*)im);
        do {
            const __m256i s1 = _mm256_loadu_si256((const __m256i*)(im + 16));
            const __m256i s2 = _mm256_loadu_si256((const __m256i*)(im + 32));
            __m256i       r[4];
            r[0] = convolve16_2tap_vnni256(_mm256_unpacklo_epi16(s0, s1), c0, rnd);
            r[1] = convolve16_2tap_vnni256(_mm256_unpackhi_epi16(s0, s1), c0, rnd);
            r[2] = convolve16_2tap_vnni256(_mm256_unpacklo_epi16(s1, s2), c0, rnd);
            r[3] = convolve16_2tap_vnni256(_mm256_unpackhi_epi16(s1, s2), c0, rnd);
            xy_y_round_store_16x2_nornd_avx2(r, dst, dst_stride);
            s0 = s2;
            im += 32;
            dst += 2 * dst_stride;
            y -= 2;
        } while (y);
        return;
    }

    const __m512i rnd = _mm512_set1_epi32(1024);
    __m512i       c0;
    prepare_coeffs_2tap_avx512(filter_params_y, subpel_y_q4, &c0);

    if (w == 32) {
        __m512i s0 = loadu_s16_16x2_avx512(im, 32);
        do {
            const __m512i s1 = loadu_s16_16x2_avx512(im + 16, 32);
            const __m512i s2 = loadu_s16_16x2_avx512(im + 64, 32);
            __m512i       r[4];
            r[0] = convolve16_2tap_vnni(_mm512_unpacklo_epi16(s0, s1), c0, rnd);
            r[1] = convolve16_2tap_vnni(_mm512_unpackhi_epi16(s0, s1), c0, rnd);
            r[2] = convolve16_2tap_vnni(_mm512_unpacklo_epi16(s1, s2), c0, rnd);
            r[3] = convolve16_2tap_vnni(_mm512_unpackhi_epi16(s1, s2), c0, rnd);
            xy_y_round_store_32x2_nornd_avx512(r + 0, r + 2, dst, dst_stride);
            s0 = s2;
            im += 64;
            dst += 2 * dst_stride;
            y -= 2;
        } while (y);
    } else {
        // w >= 64: run both 32-col halves in registers (only 4 live ZMMs!) -> full 64 B stores.
        for (int32_t xb = 0; xb < w; xb += 64) {
            const int16_t* s   = im + xb;
            uint8_t*       d   = dst + xb;
            __m512i        s0a = zz_load_512(s);
            __m512i        s0b = zz_load_512(s + 32);
            y                  = h;
            do {
                const __m512i s1a = zz_load_512(s + w);
                const __m512i s2a = zz_load_512(s + 2 * w);
                __m512i       ra[4];
                ra[0] = convolve16_2tap_vnni(_mm512_unpacklo_epi16(s0a, s1a), c0, rnd);
                ra[1] = convolve16_2tap_vnni(_mm512_unpackhi_epi16(s0a, s1a), c0, rnd);
                ra[2] = convolve16_2tap_vnni(_mm512_unpacklo_epi16(s1a, s2a), c0, rnd);
                ra[3] = convolve16_2tap_vnni(_mm512_unpackhi_epi16(s1a, s2a), c0, rnd);
                s0a   = s2a;

                const __m512i s1b = zz_load_512(s + 32 + w);
                const __m512i s2b = zz_load_512(s + 32 + 2 * w);
                __m512i       rb[4];
                rb[0] = convolve16_2tap_vnni(_mm512_unpacklo_epi16(s0b, s1b), c0, rnd);
                rb[1] = convolve16_2tap_vnni(_mm512_unpackhi_epi16(s0b, s1b), c0, rnd);
                rb[2] = convolve16_2tap_vnni(_mm512_unpacklo_epi16(s1b, s2b), c0, rnd);
                rb[3] = convolve16_2tap_vnni(_mm512_unpackhi_epi16(s1b, s2b), c0, rnd);
                s0b   = s2b;

                const __m512i p0 = _mm512_packs_epi32(_mm512_srai_epi32(ra[0], 11), _mm512_srai_epi32(ra[1], 11));
                const __m512i p1 = _mm512_packs_epi32(_mm512_srai_epi32(rb[0], 11), _mm512_srai_epi32(rb[1], 11));
                _mm512_storeu_si512((__m512i*)d, _mm512_packus_epi16(p0, p1));
                const __m512i q0 = _mm512_packs_epi32(_mm512_srai_epi32(ra[2], 11), _mm512_srai_epi32(ra[3], 11));
                const __m512i q1 = _mm512_packs_epi32(_mm512_srai_epi32(rb[2], 11), _mm512_srai_epi32(rb[3], 11));
                _mm512_storeu_si512((__m512i*)(d + dst_stride), _mm512_packus_epi16(q0, q1));
                s += 2 * w;
                d += 2 * dst_stride;
                y -= 2;
            } while (y);
        }
    }
}

static void convolve_2d_sr_ver_6tap_vnni(const int16_t* const im_block, const int32_t w, const int32_t h,
                                         const InterpFilterParams* const filter_params_y, const int32_t subpel_y_q4,
                                         uint8_t* dst, const int32_t dst_stride) {
    if (w <= 8) {
        svt_av1_convolve_2d_sr_ver_6tap_avx512(im_block, w, h, filter_params_y, subpel_y_q4, dst, dst_stride);
        return;
    }

    const int16_t* im = im_block;
    int32_t        y  = h;

    if (w == 16) {
        const __m256i rnd = _mm256_set1_epi32(1024);
        __m256i       c[3];
        prepare_coeffs_6tap_avx2(filter_params_y, subpel_y_q4, c);

        __m256i s[6];
        s[0] = _mm256_loadu_si256((const __m256i*)(im + 0 * 16));
        s[1] = _mm256_loadu_si256((const __m256i*)(im + 1 * 16));
        s[2] = _mm256_loadu_si256((const __m256i*)(im + 2 * 16));
        s[3] = _mm256_loadu_si256((const __m256i*)(im + 3 * 16));
        s[4] = _mm256_loadu_si256((const __m256i*)(im + 4 * 16));

        if (subpel_y_q4 != 8) {
            __m256i ss[6], tt[6], r[4];
            ss[0] = _mm256_unpacklo_epi16(s[0], s[1]);
            ss[1] = _mm256_unpacklo_epi16(s[2], s[3]);
            ss[3] = _mm256_unpackhi_epi16(s[0], s[1]);
            ss[4] = _mm256_unpackhi_epi16(s[2], s[3]);
            tt[0] = _mm256_unpacklo_epi16(s[1], s[2]);
            tt[1] = _mm256_unpacklo_epi16(s[3], s[4]);
            tt[3] = _mm256_unpackhi_epi16(s[1], s[2]);
            tt[4] = _mm256_unpackhi_epi16(s[3], s[4]);
            do {
                s[5]  = _mm256_loadu_si256((const __m256i*)(im + 5 * 16));
                ss[2] = _mm256_unpacklo_epi16(s[4], s[5]);
                ss[5] = _mm256_unpackhi_epi16(s[4], s[5]);
                s[4]  = _mm256_loadu_si256((const __m256i*)(im + 6 * 16));
                tt[2] = _mm256_unpacklo_epi16(s[5], s[4]);
                tt[5] = _mm256_unpackhi_epi16(s[5], s[4]);
                r[0]  = convolve16_6tap_vnni256(ss + 0, c, rnd);
                r[1]  = convolve16_6tap_vnni256(ss + 3, c, rnd);
                r[2]  = convolve16_6tap_vnni256(tt + 0, c, rnd);
                r[3]  = convolve16_6tap_vnni256(tt + 3, c, rnd);
                xy_y_round_store_16x2_nornd_avx2(r, dst, dst_stride);
                ss[0] = ss[1]; ss[1] = ss[2]; ss[3] = ss[4]; ss[4] = ss[5];
                tt[0] = tt[1]; tt[1] = tt[2]; tt[3] = tt[4]; tt[4] = tt[5];
                im += 32;
                dst += 2 * dst_stride;
                y -= 2;
            } while (y);
        } else {
            __m256i r[4];
            do {
                s[5]             = _mm256_loadu_si256((const __m256i*)(im + 5 * 16));
                const __m256i a0 = _mm256_add_epi16(s[0], s[5]);
                const __m256i a1 = _mm256_add_epi16(s[1], s[4]);
                __m256i       u0[2] = {_mm256_unpacklo_epi16(a0, a1), _mm256_unpacklo_epi16(s[2], s[3])};
                __m256i       u1[2] = {_mm256_unpackhi_epi16(a0, a1), _mm256_unpackhi_epi16(s[2], s[3])};
                r[0]                = convolve16_4tap_vnni256(u0, c, rnd);
                r[1]                = convolve16_4tap_vnni256(u1, c, rnd);

                const __m256i b1 = _mm256_add_epi16(s[2], s[5]);
                s[0]             = s[2];
                s[2]             = s[4];
                s[4]             = _mm256_loadu_si256((const __m256i*)(im + 6 * 16));
                const __m256i b0 = _mm256_add_epi16(s[1], s[4]);
                s[1]             = s[3];
                s[3]             = s[5];
                __m256i v0[2]    = {_mm256_unpacklo_epi16(b0, b1), _mm256_unpacklo_epi16(s[1], s[2])};
                __m256i v1[2]    = {_mm256_unpackhi_epi16(b0, b1), _mm256_unpackhi_epi16(s[1], s[2])};
                r[2]             = convolve16_4tap_vnni256(v0, c, rnd);
                r[3]             = convolve16_4tap_vnni256(v1, c, rnd);
                xy_y_round_store_16x2_nornd_avx2(r, dst, dst_stride);
                im += 32;
                dst += 2 * dst_stride;
                y -= 2;
            } while (y);
        }
        return;
    }

    const __m512i rnd = _mm512_set1_epi32(1024);
    __m512i       c[3];
    prepare_coeffs_6tap_avx512(filter_params_y, subpel_y_q4, c);

    if (w == 32) {
        __m512i s[6];
        s[0] = loadu_s16_16x2_avx512(im + 0 * 16, 32);
        s[1] = loadu_s16_16x2_avx512(im + 1 * 16, 32);
        s[2] = loadu_s16_16x2_avx512(im + 4 * 16, 32);
        s[3] = loadu_s16_16x2_avx512(im + 5 * 16, 32);
        s[4] = loadu_s16_16x2_avx512(im + 8 * 16, 32);

        if (subpel_y_q4 != 8) {
            __m512i ss[6], tt[6], r[4];
            ss[0] = _mm512_unpacklo_epi16(s[0], s[1]);
            ss[1] = _mm512_unpacklo_epi16(s[2], s[3]);
            ss[3] = _mm512_unpackhi_epi16(s[0], s[1]);
            ss[4] = _mm512_unpackhi_epi16(s[2], s[3]);
            tt[0] = _mm512_unpacklo_epi16(s[1], s[2]);
            tt[1] = _mm512_unpacklo_epi16(s[3], s[4]);
            tt[3] = _mm512_unpackhi_epi16(s[1], s[2]);
            tt[4] = _mm512_unpackhi_epi16(s[3], s[4]);
            do {
                s[5]  = loadu_s16_16x2_avx512(im + 9 * 16, 32);
                ss[2] = _mm512_unpacklo_epi16(s[4], s[5]);
                ss[5] = _mm512_unpackhi_epi16(s[4], s[5]);
                s[4]  = loadu_s16_16x2_avx512(im + 12 * 16, 32);
                tt[2] = _mm512_unpacklo_epi16(s[5], s[4]);
                tt[5] = _mm512_unpackhi_epi16(s[5], s[4]);
                r[0]  = convolve16_6tap_vnni(ss + 0, c, rnd);
                r[1]  = convolve16_6tap_vnni(ss + 3, c, rnd);
                r[2]  = convolve16_6tap_vnni(tt + 0, c, rnd);
                r[3]  = convolve16_6tap_vnni(tt + 3, c, rnd);
                xy_y_round_store_32x2_nornd_avx512(r + 0, r + 2, dst, dst_stride);
                ss[0] = ss[1]; ss[1] = ss[2]; ss[3] = ss[4]; ss[4] = ss[5];
                tt[0] = tt[1]; tt[1] = tt[2]; tt[3] = tt[4]; tt[4] = tt[5];
                im += 64;
                dst += 2 * dst_stride;
                y -= 2;
            } while (y);
        } else {
            __m512i r[4];
            do {
                s[5]             = loadu_s16_16x2_avx512(im + 9 * 16, 32);
                const __m512i a0 = _mm512_add_epi16(s[0], s[5]);
                const __m512i a1 = _mm512_add_epi16(s[1], s[4]);
                r[0]             = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpacklo_epi16(a0, a1), c[0]),
                                                       _mm512_unpacklo_epi16(s[2], s[3]), c[1]);
                r[1]             = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpackhi_epi16(a0, a1), c[0]),
                                                       _mm512_unpackhi_epi16(s[2], s[3]), c[1]);

                const __m512i b1 = _mm512_add_epi16(s[2], s[5]);
                s[0]             = s[2];
                s[2]             = s[4];
                s[4]             = loadu_s16_16x2_avx512(im + 12 * 16, 32);
                const __m512i b0 = _mm512_add_epi16(s[1], s[4]);
                s[1]             = s[3];
                s[3]             = s[5];
                r[2]             = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpacklo_epi16(b0, b1), c[0]),
                                                       _mm512_unpacklo_epi16(s[1], s[2]), c[1]);
                r[3]             = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpackhi_epi16(b0, b1), c[0]),
                                                       _mm512_unpackhi_epi16(s[1], s[2]), c[1]);
                xy_y_round_store_32x2_nornd_avx512(r + 0, r + 2, dst, dst_stride);
                im += 64;
                dst += 2 * dst_stride;
                y -= 2;
            } while (y);
        }
    } else {
        // w >= 64: zero ZMM spills AND full 64 B stores!
        // - half_pel (subpel_y_q4 == 8): both 32-col halves fit in 13 live ZMMs -> direct 64 B stores.
        // - non-half: pass 0 saves packed 2-row pair to 4 KiB L1D buffer; pass 1 unpacks & stores full 64 B rows.
        DECLARE_ALIGNED(64, uint8_t, tmp[128 * 32]);
        for (int32_t xb = 0; xb < w; xb += 64) {
            if (subpel_y_q4 == 8) {
                const int16_t* s_ptr = im + xb;
                uint8_t*       d     = dst + xb;
                __m512i        sa[6], sb[6];
                sa[0] = zz_load_512(s_ptr + 0 * w);
                sa[1] = zz_load_512(s_ptr + 1 * w);
                sa[2] = zz_load_512(s_ptr + 2 * w);
                sa[3] = zz_load_512(s_ptr + 3 * w);
                sa[4] = zz_load_512(s_ptr + 4 * w);
                sb[0] = zz_load_512(s_ptr + 32 + 0 * w);
                sb[1] = zz_load_512(s_ptr + 32 + 1 * w);
                sb[2] = zz_load_512(s_ptr + 32 + 2 * w);
                sb[3] = zz_load_512(s_ptr + 32 + 3 * w);
                sb[4] = zz_load_512(s_ptr + 32 + 4 * w);
                y     = h;
                do {
                    sa[5]            = zz_load_512(s_ptr + 5 * w);
                    const __m512i a0 = _mm512_add_epi16(sa[0], sa[5]);
                    const __m512i a1 = _mm512_add_epi16(sa[1], sa[4]);
                    const __m512i ra0 = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpacklo_epi16(a0, a1), c[0]),
                                                            _mm512_unpacklo_epi16(sa[2], sa[3]), c[1]);
                    const __m512i ra1 = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpackhi_epi16(a0, a1), c[0]),
                                                            _mm512_unpackhi_epi16(sa[2], sa[3]), c[1]);
                    const __m512i b1 = _mm512_add_epi16(sa[2], sa[5]);
                    sa[0]            = sa[2];
                    sa[2]            = sa[4];
                    sa[4]            = zz_load_512(s_ptr + 6 * w);
                    const __m512i b0 = _mm512_add_epi16(sa[1], sa[4]);
                    sa[1]            = sa[3];
                    sa[3]            = sa[5];
                    const __m512i ra2 = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpacklo_epi16(b0, b1), c[0]),
                                                            _mm512_unpacklo_epi16(sa[1], sa[2]), c[1]);
                    const __m512i ra3 = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpackhi_epi16(b0, b1), c[0]),
                                                            _mm512_unpackhi_epi16(sa[1], sa[2]), c[1]);

                    sb[5]             = zz_load_512(s_ptr + 32 + 5 * w);
                    const __m512i c0b = _mm512_add_epi16(sb[0], sb[5]);
                    const __m512i c1b = _mm512_add_epi16(sb[1], sb[4]);
                    const __m512i rb0 = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpacklo_epi16(c0b, c1b), c[0]),
                                                            _mm512_unpacklo_epi16(sb[2], sb[3]), c[1]);
                    const __m512i rb1 = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpackhi_epi16(c0b, c1b), c[0]),
                                                            _mm512_unpackhi_epi16(sb[2], sb[3]), c[1]);
                    const __m512i d1b = _mm512_add_epi16(sb[2], sb[5]);
                    sb[0]             = sb[2];
                    sb[2]             = sb[4];
                    sb[4]             = zz_load_512(s_ptr + 32 + 6 * w);
                    const __m512i d0b = _mm512_add_epi16(sb[1], sb[4]);
                    sb[1]             = sb[3];
                    sb[3]             = sb[5];
                    const __m512i rb2 = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpacklo_epi16(d0b, d1b), c[0]),
                                                            _mm512_unpacklo_epi16(sb[1], sb[2]), c[1]);
                    const __m512i rb3 = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpackhi_epi16(d0b, d1b), c[0]),
                                                            _mm512_unpackhi_epi16(sb[1], sb[2]), c[1]);

                    const __m512i p0 = _mm512_packs_epi32(_mm512_srai_epi32(ra0, 11), _mm512_srai_epi32(ra1, 11));
                    const __m512i p1 = _mm512_packs_epi32(_mm512_srai_epi32(rb0, 11), _mm512_srai_epi32(rb1, 11));
                    _mm512_storeu_si512((__m512i*)d, _mm512_packus_epi16(p0, p1));
                    const __m512i q0 = _mm512_packs_epi32(_mm512_srai_epi32(ra2, 11), _mm512_srai_epi32(ra3, 11));
                    const __m512i q1 = _mm512_packs_epi32(_mm512_srai_epi32(rb2, 11), _mm512_srai_epi32(rb3, 11));
                    _mm512_storeu_si512((__m512i*)(d + dst_stride), _mm512_packus_epi16(q0, q1));
                    s_ptr += 2 * w;
                    d += 2 * dst_stride;
                    y -= 2;
                } while (y);
            } else {
                for (int32_t half = 0; half < 2; half++) {
                    const int16_t* s_ptr = im + xb + half * 32;
                    uint8_t*       tp    = tmp;
                    uint8_t*       d     = dst + xb;
                    __m512i        s[6], ss[6], tt[6], r[4];
                    s[0]  = zz_load_512(s_ptr + 0 * w);
                    s[1]  = zz_load_512(s_ptr + 1 * w);
                    s[2]  = zz_load_512(s_ptr + 2 * w);
                    s[3]  = zz_load_512(s_ptr + 3 * w);
                    s[4]  = zz_load_512(s_ptr + 4 * w);
                    ss[0] = _mm512_unpacklo_epi16(s[0], s[1]);
                    ss[1] = _mm512_unpacklo_epi16(s[2], s[3]);
                    ss[3] = _mm512_unpackhi_epi16(s[0], s[1]);
                    ss[4] = _mm512_unpackhi_epi16(s[2], s[3]);
                    tt[0] = _mm512_unpacklo_epi16(s[1], s[2]);
                    tt[1] = _mm512_unpacklo_epi16(s[3], s[4]);
                    tt[3] = _mm512_unpackhi_epi16(s[1], s[2]);
                    tt[4] = _mm512_unpackhi_epi16(s[3], s[4]);
                    y     = h;
                    do {
                        s[5]  = zz_load_512(s_ptr + 5 * w);
                        ss[2] = _mm512_unpacklo_epi16(s[4], s[5]);
                        ss[5] = _mm512_unpackhi_epi16(s[4], s[5]);
                        s[4]  = zz_load_512(s_ptr + 6 * w);
                        tt[2] = _mm512_unpacklo_epi16(s[5], s[4]);
                        tt[5] = _mm512_unpackhi_epi16(s[5], s[4]);
                        r[0]  = convolve16_6tap_vnni(ss + 0, c, rnd);
                        r[1]  = convolve16_6tap_vnni(ss + 3, c, rnd);
                        r[2]  = convolve16_6tap_vnni(tt + 0, c, rnd);
                        r[3]  = convolve16_6tap_vnni(tt + 3, c, rnd);
                        const __m512i t_cur = xy_y_pack_pair_nornd_avx512(r + 0, r + 2);
                        if (half == 0) {
                            _mm512_store_si512((__m512i*)tp, t_cur);
                        } else {
                            xy_y_store_64x2_from_pair_avx512(_mm512_load_si512((const __m512i*)tp), t_cur, d, dst_stride);
                            d += 2 * dst_stride;
                        }
                        tp += 64;
                        ss[0] = ss[1]; ss[1] = ss[2]; ss[3] = ss[4]; ss[4] = ss[5];
                        tt[0] = tt[1]; tt[1] = tt[2]; tt[3] = tt[4]; tt[4] = tt[5];
                        s_ptr += 2 * w;
                        y -= 2;
                    } while (y);
                }
            }
        }
    }
}

static void convolve_2d_sr_ver_8tap_vnni(const int16_t* const im_block, const int32_t w, const int32_t h,
                                         const InterpFilterParams* const filter_params_y, const int32_t subpel_y_q4,
                                         uint8_t* dst, const int32_t dst_stride) {
    if (w <= 8) {
        svt_av1_convolve_2d_sr_ver_8tap_avx512(im_block, w, h, filter_params_y, subpel_y_q4, dst, dst_stride);
        return;
    }

    const int16_t* im = im_block;
    int32_t        y  = h;

    if (w == 16) {
        const __m256i rnd = _mm256_set1_epi32(1024);
        __m256i       c[4];
        prepare_coeffs_8tap_avx2(filter_params_y, subpel_y_q4, c);
        if (subpel_y_q4 == 8) {
            svt_av1_convolve_2d_sr_ver_8tap_avx512(im_block, w, h, filter_params_y, subpel_y_q4, dst, dst_stride);
            return;
        }
        __m256i s[8], ss[8], tt[8], r[4];
        for (int i = 0; i < 7; i++) {
            s[i] = _mm256_loadu_si256((const __m256i*)(im + i * 16));
        }
        convolve_8tap_unapck_avx2(s, ss);
        convolve_8tap_unapck_avx2(s + 1, tt);
        do {
            s[7]  = _mm256_loadu_si256((const __m256i*)(im + 7 * 16));
            ss[3] = _mm256_unpacklo_epi16(s[6], s[7]);
            ss[7] = _mm256_unpackhi_epi16(s[6], s[7]);
            s[6]  = _mm256_loadu_si256((const __m256i*)(im + 8 * 16));
            tt[3] = _mm256_unpacklo_epi16(s[7], s[6]);
            tt[7] = _mm256_unpackhi_epi16(s[7], s[6]);
            r[0]  = convolve16_8tap_vnni256(ss + 0, c, rnd);
            r[1]  = convolve16_8tap_vnni256(ss + 4, c, rnd);
            r[2]  = convolve16_8tap_vnni256(tt + 0, c, rnd);
            r[3]  = convolve16_8tap_vnni256(tt + 4, c, rnd);
            xy_y_round_store_16x2_nornd_avx2(r, dst, dst_stride);
            ss[0] = ss[1]; ss[1] = ss[2]; ss[2] = ss[3];
            ss[4] = ss[5]; ss[5] = ss[6]; ss[6] = ss[7];
            tt[0] = tt[1]; tt[1] = tt[2]; tt[2] = tt[3];
            tt[4] = tt[5]; tt[5] = tt[6]; tt[6] = tt[7];
            im += 32;
            dst += 2 * dst_stride;
            y -= 2;
        } while (y);
        return;
    }

    const __m512i rnd = _mm512_set1_epi32(1024);
    __m512i       c[4];
    prepare_coeffs_8tap_avx512(filter_params_y, subpel_y_q4, c);

    if (w == 32) {
        __m512i s[8], ss[8], tt[8], r[4];
        load_16bit_32x7_avx512(im, s);
        convolve_8tap_unapck_avx512(s, ss);
        convolve_8tap_unapck_avx512(s + 1, tt);
        do {
            s[7]  = loadu_s16_16x2_avx512(im + 13 * 16, 32);
            ss[3] = _mm512_unpacklo_epi16(s[6], s[7]);
            ss[7] = _mm512_unpackhi_epi16(s[6], s[7]);
            s[6]  = loadu_s16_16x2_avx512(im + 16 * 16, 32);
            tt[3] = _mm512_unpacklo_epi16(s[7], s[6]);
            tt[7] = _mm512_unpackhi_epi16(s[7], s[6]);
            r[0]  = convolve16_8tap_vnni(ss + 0, c, rnd);
            r[1]  = convolve16_8tap_vnni(ss + 4, c, rnd);
            r[2]  = convolve16_8tap_vnni(tt + 0, c, rnd);
            r[3]  = convolve16_8tap_vnni(tt + 4, c, rnd);
            xy_y_round_store_32x2_nornd_avx512(r + 0, r + 2, dst, dst_stride);
            ss[0] = ss[1]; ss[1] = ss[2]; ss[2] = ss[3];
            ss[4] = ss[5]; ss[5] = ss[6]; ss[6] = ss[7];
            tt[0] = tt[1]; tt[1] = tt[2]; tt[2] = tt[3];
            tt[4] = tt[5]; tt[5] = tt[6]; tt[6] = tt[7];
            im += 64;
            dst += 2 * dst_stride;
            y -= 2;
        } while (y);
    } else {
        // w >= 64: paired 32-col strips via 4 KiB L1D buffer -> ZERO ZMM spills + full 64 B stores!
        DECLARE_ALIGNED(64, uint8_t, tmp[128 * 32]);
        for (int32_t xb = 0; xb < w; xb += 64) {
            for (int32_t half = 0; half < 2; half++) {
                const int16_t* s_ptr = im + xb + half * 32;
                uint8_t*       tp    = tmp;
                uint8_t*       d     = dst + xb;
                __m512i        s[8], ss[8], tt[8], r[4];
                load_16bit_7rows_avx512(s_ptr, w, s);
                convolve_8tap_unapck_avx512(s, ss);
                convolve_8tap_unapck_avx512(s + 1, tt);
                y = h;
                do {
                    s[7]  = zz_load_512(s_ptr + 7 * w);
                    ss[3] = _mm512_unpacklo_epi16(s[6], s[7]);
                    ss[7] = _mm512_unpackhi_epi16(s[6], s[7]);
                    s[6]  = zz_load_512(s_ptr + 8 * w);
                    tt[3] = _mm512_unpacklo_epi16(s[7], s[6]);
                    tt[7] = _mm512_unpackhi_epi16(s[7], s[6]);
                    r[0]  = convolve16_8tap_vnni(ss + 0, c, rnd);
                    r[1]  = convolve16_8tap_vnni(ss + 4, c, rnd);
                    r[2]  = convolve16_8tap_vnni(tt + 0, c, rnd);
                    r[3]  = convolve16_8tap_vnni(tt + 4, c, rnd);
                    const __m512i t_cur = xy_y_pack_pair_nornd_avx512(r + 0, r + 2);
                    if (half == 0) {
                        _mm512_store_si512((__m512i*)tp, t_cur);
                    } else {
                        xy_y_store_64x2_from_pair_avx512(_mm512_load_si512((const __m512i*)tp), t_cur, d, dst_stride);
                        d += 2 * dst_stride;
                    }
                    tp += 64;
                    ss[0] = ss[1]; ss[1] = ss[2]; ss[2] = ss[3];
                    ss[4] = ss[5]; ss[5] = ss[6]; ss[6] = ss[7];
                    tt[0] = tt[1]; tt[1] = tt[2]; tt[2] = tt[3];
                    tt[4] = tt[5]; tt[5] = tt[6]; tt[6] = tt[7];
                    s_ptr += 2 * w;
                    y -= 2;
                } while (y);
            }
        }
    }
}

// h_v2.11: Faster horizontal 6-tap / 8-tap kernels shared by BOTH convolve_2d_sr & jnt_convolve_2d:
// - w == 16 (6-tap & 8-tap): pack 2 rows (src[0..15], src[8..23]) into 1 ZMM -> halves Port-5
//   vpshufb, vpmaddubsw, vpaddw, vpsraw and eliminates both vperm2i128 output shuffles!
//   Microbench: hor6_w16 140.7 -> 95.8 cyc (68.1%, 46.9% faster), hor8_w16 415.6 -> 293.3 cyc (70.6%, 41.7% faster).
// - w == 8 (6-tap): pack 4 rows into 1 ZMM when y >= 4 (60.8 vs 75.9 cyc, 24.8% faster).
// - w >= 64 (8-tap): zero-shuffle vpdpbusd on src+0..7 (768.2 vs 879.5 cyc, 14.5% faster).
// - w >= 64 (6-tap): 2-row unroll (736.1 vs 797.7 cyc, 8.4% faster).
static INLINE __m512i zload_16x4_u8(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3) {
    const __m256i a = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)p0)),
                                              _mm_loadu_si128((const __m128i*)p1),
                                              1);
    const __m256i b = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)p2)),
                                              _mm_loadu_si128((const __m128i*)p3),
                                              1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
}

void svt_av1_convolve_2d_sr_hor_6tap_avx512vnni(const uint8_t* const src, const int32_t src_stride, const int32_t w,
                                                const int32_t h, const InterpFilterParams* const filter_params_x,
                                                const int32_t subpel_x_q4, int16_t* const im_block) {
    const uint8_t* src_ptr = src - 2;
    int32_t        y       = h;
    int16_t*       im      = im_block;
    __m512i        filt_512[3], coeffs_512[3];
    filt_512[0] = zz_load_512(filt1_global_avx);
    filt_512[1] = zz_load_512(filt2_global_avx);
    filt_512[2] = zz_load_512(filt3_global_avx);
    prepare_half_coeffs_6tap_avx512(filter_params_x, subpel_x_q4, coeffs_512);

    if (w == 32) {
        // h_v2.14: 4-row unroll of xy_x_6tap_32x2_avx512 (microbench: 184.6 vs 213.5 cyc, 15.7% faster).
        while (y >= 4) {
            xy_x_6tap_32x2_avx512(src_ptr, src_stride, coeffs_512, filt_512, im);
            xy_x_6tap_32x2_avx512(src_ptr + 2 * src_stride, src_stride, coeffs_512, filt_512, im + 64);
            src_ptr += 4 * src_stride;
            im += 128;
            y -= 4;
        }
        while (y >= 2) {
            xy_x_6tap_32x2_avx512(src_ptr, src_stride, coeffs_512, filt_512, im);
            src_ptr += 2 * src_stride;
            im += 64;
            y -= 2;
        }
        if (y) {
            __m256i coeffs_256[3], filt_256[3];
            filt_256[0] = _mm512_castsi512_si256(filt_512[0]);
            filt_256[1] = _mm512_castsi512_si256(filt_512[1]);
            filt_256[2] = _mm512_castsi512_si256(filt_512[2]);
            coeffs_256[0] = _mm512_castsi512_si256(coeffs_512[0]);
            coeffs_256[1] = _mm512_castsi512_si256(coeffs_512[1]);
            coeffs_256[2] = _mm512_castsi512_si256(coeffs_512[2]);
            __m256i r[2];
            x_convolve_6tap_32_avx2(src_ptr, coeffs_256, filt_256, r);
            _mm256_store_si256((__m256i*)im, xy_x_round_avx2(r[0]));
            _mm256_store_si256((__m256i*)(im + 16), xy_x_round_avx2(r[1]));
        }
    } else if (w == 16) {
        assert(!(y & 1));
        do {
            const __m512i data = zload_16x4_u8(src_ptr, src_ptr + 8, src_ptr + src_stride, src_ptr + src_stride + 8);
            const __m512i res  = x_convolve_6tap_avx512(data, coeffs_512, filt_512);
            _mm512_store_si512((__m512i*)im, xy_x_round_avx512(res));
            src_ptr += 2 * src_stride;
            im += 32;
            y -= 2;
        } while (y);
    } else if (w == 8) {
        while (y >= 4) {
            const __m512i data =
                zload_16x4_u8(src_ptr, src_ptr + src_stride, src_ptr + 2 * src_stride, src_ptr + 3 * src_stride);
            const __m512i res = x_convolve_6tap_avx512(data, coeffs_512, filt_512);
            _mm512_store_si512((__m512i*)im, xy_x_round_avx512(res));
            src_ptr += 4 * src_stride;
            im += 32;
            y -= 4;
        }
        if (y) {
            __m256i coeffs_256[3], filt_256[3];
            filt_256[0] = _mm512_castsi512_si256(filt_512[0]);
            filt_256[1] = _mm512_castsi512_si256(filt_512[1]);
            filt_256[2] = _mm512_castsi512_si256(filt_512[2]);
            coeffs_256[0] = _mm512_castsi512_si256(coeffs_512[0]);
            coeffs_256[1] = _mm512_castsi512_si256(coeffs_512[1]);
            coeffs_256[2] = _mm512_castsi512_si256(coeffs_512[2]);
            const __m256i res = x_convolve_6tap_8x2_avx2(src_ptr, src_stride, coeffs_256, filt_256);
            xy_x_round_store_8x2_avx2(res, im);
        }
    } else if (w == 64) {
        while (y >= 2) {
            xy_x_6tap_64_avx512(src_ptr, coeffs_512, filt_512, im);
            xy_x_6tap_64_avx512(src_ptr + src_stride, coeffs_512, filt_512, im + 64);
            src_ptr += 2 * src_stride;
            im += 128;
            y -= 2;
        }
        if (y) {
            xy_x_6tap_64_avx512(src_ptr, coeffs_512, filt_512, im);
        }
    } else {
        assert(w == 128);
        do {
            xy_x_6tap_64_avx512(src_ptr, coeffs_512, filt_512, im);
            xy_x_6tap_64_avx512(src_ptr + 64, coeffs_512, filt_512, im + 64);
            src_ptr += src_stride;
            im += 128;
        } while (--y);
    }
}

static INLINE void hor_8tap_64_dpbusd(const uint8_t* const src, const __m512i c0123, const __m512i c4567,
                                      const __m512i rnd, int16_t* const dst) {
    const __m512i r0 = _mm512_dpbusd_epi32(
        _mm512_dpbusd_epi32(rnd, _mm512_loadu_si512((const __m512i*)(src + 0)), c0123),
        _mm512_loadu_si512((const __m512i*)(src + 4)),
        c4567);
    const __m512i r1 = _mm512_dpbusd_epi32(
        _mm512_dpbusd_epi32(rnd, _mm512_loadu_si512((const __m512i*)(src + 1)), c0123),
        _mm512_loadu_si512((const __m512i*)(src + 5)),
        c4567);
    const __m512i r2 = _mm512_dpbusd_epi32(
        _mm512_dpbusd_epi32(rnd, _mm512_loadu_si512((const __m512i*)(src + 2)), c0123),
        _mm512_loadu_si512((const __m512i*)(src + 6)),
        c4567);
    const __m512i r3 = _mm512_dpbusd_epi32(
        _mm512_dpbusd_epi32(rnd, _mm512_loadu_si512((const __m512i*)(src + 3)), c0123),
        _mm512_loadu_si512((const __m512i*)(src + 7)),
        c4567);
    const __m512i p02 = _mm512_packs_epi32(_mm512_srai_epi32(r0, 2), _mm512_srai_epi32(r2, 2));
    const __m512i p13 = _mm512_packs_epi32(_mm512_srai_epi32(r1, 2), _mm512_srai_epi32(r3, 2));
    const __m512i ulo = _mm512_unpacklo_epi16(p02, p13);
    const __m512i uhi = _mm512_unpackhi_epi16(p02, p13);
    _mm512_store_si512((__m512i*)dst, _mm512_unpacklo_epi32(ulo, uhi));
    _mm512_store_si512((__m512i*)(dst + 32), _mm512_unpackhi_epi32(ulo, uhi));
}

void svt_av1_convolve_2d_sr_hor_8tap_avx512vnni(const uint8_t* const src, const int32_t src_stride, const int32_t w,
                                                const int32_t h, const InterpFilterParams* const filter_params_x,
                                                const int32_t subpel_x_q4, int16_t* const im_block) {
    if (w == 8 || w == 32) {
        svt_av1_convolve_2d_sr_hor_8tap_avx512(src, src_stride, w, h, filter_params_x, subpel_x_q4, im_block);
        return;
    }

    const uint8_t* src_ptr = src - 3;
    int32_t        y       = h;
    int16_t*       im      = im_block;

    if (w == 16) {
        assert(!(y & 1));
        __m512i filt_512[4], coeffs_512[4];
        filt_512[0] = zz_load_512(filt1_global_avx);
        filt_512[1] = zz_load_512(filt2_global_avx);
        filt_512[2] = zz_load_512(filt3_global_avx);
        filt_512[3] = zz_load_512(filt4_global_avx);
        prepare_half_coeffs_8tap_avx512(filter_params_x, subpel_x_q4, coeffs_512);
        do {
            const __m512i data = zload_16x4_u8(src_ptr, src_ptr + 8, src_ptr + src_stride, src_ptr + src_stride + 8);
            const __m512i res  = x_convolve_8tap_avx512(data, coeffs_512, filt_512);
            _mm512_store_si512((__m512i*)im, xy_x_round_avx512(res));
            src_ptr += 2 * src_stride;
            im += 32;
            y -= 2;
        } while (y);
        return;
    }

    const int16_t* const f     = av1_get_interp_filter_subpel_kernel(*filter_params_x, subpel_x_q4 & SUBPEL_MASK);
    const uint32_t       w0123 = (uint32_t)(uint8_t)(int8_t)(f[0] >> 1) |
        ((uint32_t)(uint8_t)(int8_t)(f[1] >> 1) << 8) | ((uint32_t)(uint8_t)(int8_t)(f[2] >> 1) << 16) |
        ((uint32_t)(uint8_t)(int8_t)(f[3] >> 1) << 24);
    const uint32_t w4567 = (uint32_t)(uint8_t)(int8_t)(f[4] >> 1) |
        ((uint32_t)(uint8_t)(int8_t)(f[5] >> 1) << 8) | ((uint32_t)(uint8_t)(int8_t)(f[6] >> 1) << 16) |
        ((uint32_t)(uint8_t)(int8_t)(f[7] >> 1) << 24);
    const __m512i c0123 = _mm512_set1_epi32((int32_t)w0123);
    const __m512i c4567 = _mm512_set1_epi32((int32_t)w4567);
    const __m512i rnd   = _mm512_set1_epi32(2);
    if (w == 64) {
        do {
            hor_8tap_64_dpbusd(src_ptr, c0123, c4567, rnd, im);
            src_ptr += src_stride;
            im += 64;
        } while (--y);
    } else {
        assert(w == 128);
        do {
            hor_8tap_64_dpbusd(src_ptr, c0123, c4567, rnd, im);
            hor_8tap_64_dpbusd(src_ptr + 64, c0123, c4567, rnd, im + 64);
            src_ptr += src_stride;
            im += 128;
        } while (--y);
    }
}

typedef void (*Convolve2dSrHorTapFunc)(const uint8_t* const src, const int32_t src_stride, const int32_t w,
                                       const int32_t h, const InterpFilterParams* const filter_params_x,
                                       const int32_t subpel_x_q4, int16_t* const im_block);

typedef void (*Convolve2dSrVerTapFunc)(const int16_t* const im_block, const int32_t w, const int32_t h,
                                       const InterpFilterParams* const filter_params_y, const int32_t subpel_y_q4,
                                       uint8_t* dst, const int32_t dst_stride);

void svt_av1_convolve_2d_sr_avx512vnni(const uint8_t* src, int32_t src_stride, uint8_t* dst, int32_t dst_stride,
                                       int32_t w, int32_t h, const InterpFilterParams* filter_params_x,
                                       const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
                                       const int32_t subpel_y_q4, ConvolveParams* conv_params) {
    const int32_t tap_x = get_convolve_tap(filter_params_x->filter_ptr);
    const int32_t tap_y = get_convolve_tap(filter_params_y->filter_ptr);
    if (tap_x == 4 || tap_y == 4) {
        svt_av1_convolve_2d_sr_avx512(
            src, src_stride, dst, dst_stride, w, h, filter_params_x, filter_params_y, subpel_x_q4, subpel_y_q4, conv_params);
        return;
    }

    static const Convolve2dSrHorTapFunc hor_tbl[MAX_FILTER_TAP + 1] = {
        NULL,
        NULL,
        svt_av1_convolve_2d_sr_hor_2tap_avx512,
        NULL,
        NULL,
        NULL,
        svt_av1_convolve_2d_sr_hor_6tap_avx512vnni,
        NULL,
        svt_av1_convolve_2d_sr_hor_8tap_avx512vnni};
    static const Convolve2dSrVerTapFunc ver_tbl[MAX_FILTER_TAP + 1] = {
        NULL,
        svt_av1_convolve_2d_sr_ver_2tap_half_avx512,
        convolve_2d_sr_ver_2tap_vnni,
        NULL,
        NULL,
        convolve_2d_sr_ver_6tap_vnni,
        convolve_2d_sr_ver_6tap_vnni,
        convolve_2d_sr_ver_8tap_vnni,
        convolve_2d_sr_ver_8tap_vnni};

    const uint8_t* src_ptr = src + ((MAX_FILTER_TAP - tap_y) / 2 - 3) * src_stride;
    DECLARE_ALIGNED(64, int16_t, im_block[(MAX_SB_SIZE + MAX_FILTER_TAP) * MAX_SB_SIZE]);
    (void)conv_params;
    assert(conv_params->round_0 == 3);
    assert(conv_params->round_1 == 11);

    const int32_t hh = h + tap_y - (w >= 64);
    hor_tbl[tap_x](src_ptr, src_stride, w, hh, filter_params_x, subpel_x_q4, im_block);
    ver_tbl[tap_y - (subpel_y_q4 == 8)](im_block, w, h, filter_params_y, subpel_y_q4, dst, dst_stride);
}

// h_v2.14: 1D horizontal convolve_x_sr & jnt_convolve_x 2-row/4-row ZMM kernels.
// Replaces AVX2 w==16 / w==8 paths:
// - srx6_w16: 63.0 vs 92.9 cyc (67.8%, 47.5% faster)
// - srx6_w8 : 43.7 vs 52.2 cyc (83.7%, 19.5% faster)
// - jnt_noavg_w16: 69.3 vs 111.8 cyc (62.0%, 61.3% faster)
static INLINE __m256i sr_x_clamp_pack_2x16_avx512(const __m512i res) {
    const __m512i rnd  = _mm512_set1_epi16(34);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i m255 = _mm512_set1_epi16(255);
    const __m512i r    = _mm512_srai_epi16(_mm512_add_epi16(res, rnd), 6);
    return _mm512_cvtepi16_epi8(_mm512_min_epi16(_mm512_max_epi16(r, zero), m255));
}

static INLINE void sr_x_store_4x8_avx512(const __m512i res, uint8_t* const dst, const ptrdiff_t dst_stride) {
    const __m512i rnd  = _mm512_set1_epi16(34);
    const __m512i r    = _mm512_srai_epi16(_mm512_add_epi16(res, rnd), 6);
    const __m512i p    = _mm512_packus_epi16(r, r);
    _mm_storel_epi64((__m128i*)(dst + 0 * dst_stride), _mm512_castsi512_si128(p));
    _mm_storel_epi64((__m128i*)(dst + 1 * dst_stride), _mm512_extracti32x4_epi32(p, 1));
    _mm_storel_epi64((__m128i*)(dst + 2 * dst_stride), _mm512_extracti32x4_epi32(p, 2));
    _mm_storel_epi64((__m128i*)(dst + 3 * dst_stride), _mm512_extracti32x4_epi32(p, 3));
}

__attribute__((visibility("hidden"), noinline, noclone, used)) void convolve_x_sr_w8_16_vnni(
    const uint8_t* src, int32_t src_stride, uint8_t* dst, int32_t dst_stride, int32_t w, int32_t h,
    const InterpFilterParams* filter_params_x, const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
    const int32_t subpel_y_q4, ConvolveParams* conv_params) {
    const int32_t tap = get_convolve_tap(filter_params_x->filter_ptr);
    if (tap == 6) {
        const uint8_t* src_ptr = src - 2;
        int32_t        y       = h;
        __m512i        filt_512[3], coeffs_512[3];
        filt_512[0] = zz_load_512(filt1_global_avx);
        filt_512[1] = zz_load_512(filt2_global_avx);
        filt_512[2] = zz_load_512(filt3_global_avx);
        prepare_half_coeffs_6tap_avx512(filter_params_x, subpel_x_q4, coeffs_512);
        if (w == 16) {
            do {
                const __m512i data =
                    zload_16x4_u8(src_ptr, src_ptr + 8, src_ptr + src_stride, src_ptr + src_stride + 8);
                const __m256i p = sr_x_clamp_pack_2x16_avx512(x_convolve_6tap_avx512(data, coeffs_512, filt_512));
                _mm_storeu_si128((__m128i*)dst, _mm256_castsi256_si128(p));
                _mm_storeu_si128((__m128i*)(dst + dst_stride), _mm256_extracti128_si256(p, 1));
                src_ptr += 2 * src_stride;
                dst += 2 * dst_stride;
                y -= 2;
            } while (y);
            return;
        }
        while (y >= 4) {
            const __m512i data =
                zload_16x4_u8(src_ptr, src_ptr + src_stride, src_ptr + 2 * src_stride, src_ptr + 3 * src_stride);
            sr_x_store_4x8_avx512(x_convolve_6tap_avx512(data, coeffs_512, filt_512), dst, dst_stride);
            src_ptr += 4 * src_stride;
            dst += 4 * dst_stride;
            y -= 4;
        }
        if (y) {
            const __m256i coeffs_256[3] = {_mm512_castsi512_si256(coeffs_512[0]),
                                           _mm512_castsi512_si256(coeffs_512[1]),
                                           _mm512_castsi512_si256(coeffs_512[2])};
            const __m256i filt_256[3]   = {_mm512_castsi512_si256(filt_512[0]),
                                           _mm512_castsi512_si256(filt_512[1]),
                                           _mm512_castsi512_si256(filt_512[2])};
            sr_x_round_store_8x2_avx2(
                x_convolve_6tap_8x2_avx2(src_ptr, src_stride, coeffs_256, filt_256), dst, dst_stride);
        }
        return;
    }
    if (tap == 8) {
        const uint8_t* src_ptr = src - 3;
        int32_t        y       = h;
        __m512i        filt_512[4], coeffs_512[4];
        filt_512[0] = zz_load_512(filt1_global_avx);
        filt_512[1] = zz_load_512(filt2_global_avx);
        filt_512[2] = zz_load_512(filt3_global_avx);
        filt_512[3] = zz_load_512(filt4_global_avx);
        prepare_half_coeffs_8tap_avx512(filter_params_x, subpel_x_q4, coeffs_512);
        if (w == 16) {
            do {
                const __m512i data =
                    zload_16x4_u8(src_ptr, src_ptr + 8, src_ptr + src_stride, src_ptr + src_stride + 8);
                const __m256i p = sr_x_clamp_pack_2x16_avx512(x_convolve_8tap_avx512(data, coeffs_512, filt_512));
                _mm_storeu_si128((__m128i*)dst, _mm256_castsi256_si128(p));
                _mm_storeu_si128((__m128i*)(dst + dst_stride), _mm256_extracti128_si256(p, 1));
                src_ptr += 2 * src_stride;
                dst += 2 * dst_stride;
                y -= 2;
            } while (y);
            return;
        }
        while (y >= 4) {
            const __m512i data =
                zload_16x4_u8(src_ptr, src_ptr + src_stride, src_ptr + 2 * src_stride, src_ptr + 3 * src_stride);
            sr_x_store_4x8_avx512(x_convolve_8tap_avx512(data, coeffs_512, filt_512), dst, dst_stride);
            src_ptr += 4 * src_stride;
            dst += 4 * dst_stride;
            y -= 4;
        }
        if (y) {
            const __m256i coeffs_256[4] = {_mm512_castsi512_si256(coeffs_512[0]),
                                           _mm512_castsi512_si256(coeffs_512[1]),
                                           _mm512_castsi512_si256(coeffs_512[2]),
                                           _mm512_castsi512_si256(coeffs_512[3])};
            const __m256i filt_256[4]   = {_mm512_castsi512_si256(filt_512[0]),
                                           _mm512_castsi512_si256(filt_512[1]),
                                           _mm512_castsi512_si256(filt_512[2]),
                                           _mm512_castsi512_si256(filt_512[3])};
            sr_x_round_store_8x2_avx2(
                x_convolve_8tap_8x2_avx2(src_ptr, src_stride, coeffs_256, filt_256), dst, dst_stride);
        }
        return;
    }
    svt_av1_convolve_x_sr_avx512(
        src, src_stride, dst, dst_stride, w, h, filter_params_x, filter_params_y, subpel_x_q4, subpel_y_q4,
        conv_params);
}

__attribute__((visibility("hidden"), noinline, noclone, used)) void convolve_x_sr_fallback_vnni(
    const uint8_t* src, int32_t src_stride, uint8_t* dst, int32_t dst_stride, int32_t w, int32_t h,
    const InterpFilterParams* filter_params_x, const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
    const int32_t subpel_y_q4, ConvolveParams* conv_params) {
    svt_av1_convolve_x_sr_avx512(
        src, src_stride, dst, dst_stride, w, h, filter_params_x, filter_params_y, subpel_x_q4, subpel_y_q4,
        conv_params);
}

__asm__(".text\n"
        ".p2align 4\n"
        ".globl svt_av1_convolve_x_sr_avx512vnni\n"
        ".hidden svt_av1_convolve_x_sr_avx512vnni\n"
        ".type svt_av1_convolve_x_sr_avx512vnni, @function\n"
        "svt_av1_convolve_x_sr_avx512vnni:\n"
        "    lea -8(%r8), %eax\n"
        "    and $-9, %eax\n"
        "    mov %r9d, %r10d\n"
        "    and $1, %r10d\n"
        "    or  %r10d, %eax\n"
        "    je  convolve_x_sr_w8_16_vnni\n"
        "    jmp convolve_x_sr_fallback_vnni\n"
        ".size svt_av1_convolve_x_sr_avx512vnni, .-svt_av1_convolve_x_sr_avx512vnni\n");

__attribute__((visibility("hidden"), noinline, noclone, used)) void jnt_convolve_x_w8_16_vnni(
    const uint8_t* src, int32_t src_stride, uint8_t* dst8, int32_t dst8_stride, int32_t w, int32_t h,
    const InterpFilterParams* filter_params_x, const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
    const int32_t subpel_y_q4, ConvolveParams* conv_params) {
    if (!is_convolve_6tap(filter_params_x->filter_ptr) ||
        (conv_params->do_average && conv_params->use_jnt_comp_avg)) {
        svt_av1_jnt_convolve_x_avx512(
            src, src_stride, dst8, dst8_stride, w, h, filter_params_x, filter_params_y, subpel_x_q4, subpel_y_q4,
            conv_params);
        return;
    }
    const uint8_t* src_ptr      = src - 2;
    const int32_t  dst_stride   = conv_params->dst_stride;
    const int32_t  round_0      = 3;
    const int32_t  round_1      = COMPOUND_ROUND1_BITS;
    const int32_t  bits         = FILTER_BITS - round_1;
    const int32_t  bd           = 8;
    const int32_t  round_bits   = 2 * FILTER_BITS - round_0 - round_1;
    const int32_t  offset_bits  = bd + round_bits;
    const int32_t  round_offset = (1 << offset_bits) + (1 << (offset_bits - 1));
    ConvBufType*   dst          = conv_params->dst;
    int32_t        y            = h;
    __m512i        filt_512[3], coeffs_512[3];
    filt_512[0] = zz_load_512(filt1_global_avx);
    filt_512[1] = zz_load_512(filt2_global_avx);
    filt_512[2] = zz_load_512(filt3_global_avx);
    prepare_half_coeffs_6tap_avx512(filter_params_x, subpel_x_q4, coeffs_512);

    if (conv_params->do_average) {
        const int16_t offset_avg = (int16_t)((1 << (FILTER_BITS - 1)) + (1 << (round_0 - bits - 2)) -
                                             (round_offset << (round_0 - bits - 1)));
        const __m512i off_512    = _mm512_set1_epi16(offset_avg);
        const __m512i zero       = _mm512_setzero_si512();
        const __m512i m255       = _mm512_set1_epi16(255);
        if (w == 16) {
            do {
                const __m512i data =
                    zload_16x4_u8(src_ptr, src_ptr + 8, src_ptr + src_stride, src_ptr + src_stride + 8);
                const __m512i r = jnt_avg_round_avx512(x_convolve_6tap_avx512(data, coeffs_512, filt_512), off_512);
                const __m512i d = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)dst)),
                                                     _mm256_loadu_si256((const __m256i*)(dst + dst_stride)),
                                                     1);
                const __m512i avg = _mm512_srai_epi16(_mm512_add_epi16(r, d), 5);
                const __m256i p   = _mm512_cvtepi16_epi8(_mm512_min_epi16(_mm512_max_epi16(avg, zero), m255));
                _mm_storeu_si128((__m128i*)dst8, _mm256_castsi256_si128(p));
                _mm_storeu_si128((__m128i*)(dst8 + dst8_stride), _mm256_extracti128_si256(p, 1));
                src_ptr += 2 * src_stride;
                dst += 2 * dst_stride;
                dst8 += 2 * dst8_stride;
                y -= 2;
            } while (y);
            return;
        }
        while (y >= 4) {
            const __m512i data =
                zload_16x4_u8(src_ptr, src_ptr + src_stride, src_ptr + 2 * src_stride, src_ptr + 3 * src_stride);
            const __m512i r = jnt_avg_round_avx512(x_convolve_6tap_avx512(data, coeffs_512, filt_512), off_512);
            const __m512i d = zload_16x4_u8((const uint8_t*)dst,
                                            (const uint8_t*)(dst + dst_stride),
                                            (const uint8_t*)(dst + 2 * dst_stride),
                                            (const uint8_t*)(dst + 3 * dst_stride));
            const __m512i avg = _mm512_srai_epi16(_mm512_add_epi16(r, d), 5);
            const __m512i p   = _mm512_packus_epi16(avg, avg);
            _mm_storel_epi64((__m128i*)(dst8 + 0 * dst8_stride), _mm512_castsi512_si128(p));
            _mm_storel_epi64((__m128i*)(dst8 + 1 * dst8_stride), _mm512_extracti32x4_epi32(p, 1));
            _mm_storel_epi64((__m128i*)(dst8 + 2 * dst8_stride), _mm512_extracti32x4_epi32(p, 2));
            _mm_storel_epi64((__m128i*)(dst8 + 3 * dst8_stride), _mm512_extracti32x4_epi32(p, 3));
            src_ptr += 4 * src_stride;
            dst += 4 * dst_stride;
            dst8 += 4 * dst8_stride;
            y -= 4;
        }
        if (y) {
            const __m256i coeffs_256[3] = {_mm512_castsi512_si256(coeffs_512[0]),
                                           _mm512_castsi512_si256(coeffs_512[1]),
                                           _mm512_castsi512_si256(coeffs_512[2])};
            const __m256i filt_256[3]   = {_mm512_castsi512_si256(filt_512[0]),
                                           _mm512_castsi512_si256(filt_512[1]),
                                           _mm512_castsi512_si256(filt_512[2])};
            jnt_avg_round_store_8x2_avx2(x_convolve_6tap_8x2_avx2(src_ptr, src_stride, coeffs_256, filt_256),
                                         _mm512_castsi512_si256(off_512),
                                         dst,
                                         dst_stride,
                                         dst8,
                                         dst8_stride);
        }
        return;
    }

    const int16_t offset_no_avg = (int16_t)((round_offset << (round_0 - bits - 1)) + (1 << (round_0 - bits - 2)));
    const __m512i off_512       = _mm512_set1_epi16(offset_no_avg);
    if (w == 16) {
        do {
            const __m512i data =
                zload_16x4_u8(src_ptr, src_ptr + 8, src_ptr + src_stride, src_ptr + src_stride + 8);
            const __m512i r = jnt_no_avg_round_avx512(x_convolve_6tap_avx512(data, coeffs_512, filt_512), off_512);
            _mm256_storeu_si256((__m256i*)dst, _mm512_castsi512_si256(r));
            _mm256_storeu_si256((__m256i*)(dst + dst_stride), _mm512_extracti64x4_epi64(r, 1));
            src_ptr += 2 * src_stride;
            dst += 2 * dst_stride;
            y -= 2;
        } while (y);
        return;
    }
    while (y >= 4) {
        const __m512i data =
            zload_16x4_u8(src_ptr, src_ptr + src_stride, src_ptr + 2 * src_stride, src_ptr + 3 * src_stride);
        const __m512i r = jnt_no_avg_round_avx512(x_convolve_6tap_avx512(data, coeffs_512, filt_512), off_512);
        _mm_storeu_si128((__m128i*)(dst + 0 * dst_stride), _mm512_castsi512_si128(r));
        _mm_storeu_si128((__m128i*)(dst + 1 * dst_stride), _mm512_extracti32x4_epi32(r, 1));
        _mm_storeu_si128((__m128i*)(dst + 2 * dst_stride), _mm512_extracti32x4_epi32(r, 2));
        _mm_storeu_si128((__m128i*)(dst + 3 * dst_stride), _mm512_extracti32x4_epi32(r, 3));
        src_ptr += 4 * src_stride;
        dst += 4 * dst_stride;
        y -= 4;
    }
    if (y) {
        const __m256i coeffs_256[3] = {_mm512_castsi512_si256(coeffs_512[0]),
                                       _mm512_castsi512_si256(coeffs_512[1]),
                                       _mm512_castsi512_si256(coeffs_512[2])};
        const __m256i filt_256[3]   = {_mm512_castsi512_si256(filt_512[0]),
                                       _mm512_castsi512_si256(filt_512[1]),
                                       _mm512_castsi512_si256(filt_512[2])};
        jnt_no_avg_round_store_8x2_avx2(x_convolve_6tap_8x2_avx2(src_ptr, src_stride, coeffs_256, filt_256),
                                        _mm512_castsi512_si256(off_512),
                                        dst,
                                        dst_stride);
    }
}

__attribute__((visibility("hidden"), noinline, noclone, used)) void jnt_convolve_x_fallback_vnni(
    const uint8_t* src, int32_t src_stride, uint8_t* dst8, int32_t dst8_stride, int32_t w, int32_t h,
    const InterpFilterParams* filter_params_x, const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
    const int32_t subpel_y_q4, ConvolveParams* conv_params) {
    svt_av1_jnt_convolve_x_avx512(
        src, src_stride, dst8, dst8_stride, w, h, filter_params_x, filter_params_y, subpel_x_q4, subpel_y_q4,
        conv_params);
}

__asm__(".text\n"
        ".p2align 4\n"
        ".globl svt_av1_jnt_convolve_x_avx512vnni\n"
        ".hidden svt_av1_jnt_convolve_x_avx512vnni\n"
        ".type svt_av1_jnt_convolve_x_avx512vnni, @function\n"
        "svt_av1_jnt_convolve_x_avx512vnni:\n"
        "    lea -8(%r8), %eax\n"
        "    and $-9, %eax\n"
        "    mov %r9d, %r10d\n"
        "    and $1, %r10d\n"
        "    or  %r10d, %eax\n"
        "    je  jnt_convolve_x_w8_16_vnni\n"
        "    jmp jnt_convolve_x_fallback_vnni\n"
        ".size svt_av1_jnt_convolve_x_avx512vnni, .-svt_av1_jnt_convolve_x_avx512vnni\n");

#endif // EN_AVX512_SUPPORT
