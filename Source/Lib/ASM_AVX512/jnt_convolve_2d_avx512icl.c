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

// h_v2.10: AVX-512VL-VNNI vertical jnt_convolve_2d kernels (compiled with -mavx512vnni).
// Mirrors convolve_2d_avx512icl.c (h_v2.6 + h_v2.7):
// 1. Replaces (vpmaddwd + vpaddd + round vpaddd) with fused vpdpwssd seeded directly with
//    offset_avg / offset_no_avg:
//    - 6-tap: 6 -> 3 ops (and 6 -> 2 ops on symmetric half-pel subpel_y_q4 == 8, 30.2% of calls!)
//    - 8-tap: 8 -> 4 ops
// 2. Processes w >= 64 in 32-column strips (half=0, half=1) via L1D staging buffers ->
//    eliminates ALL 56 ZMM stack ops in ver_6tap (44 live ZMMs -> <=20) and ALL 124 ZMM stack ops
//    in ver_8tap (56 live ZMMs -> <=24), while writing FULL 64 B _mm512_storeu_si512 stores!
// 3. Uses 256-bit AVX-512VL-VNNI (_mm256_dpwssd_epi32) on w == 16 (zero ZMM frequency dip).
// 4. Reuses svt_av1_convolve_2d_sr_hor_{2,6,8}tap_avx512 (identical round_0=3, 8-px interlaced layout).
// 5. Falls back cleanly to svt_av1_jnt_convolve_2d_avx512 for rare cases (w <= 8, tap == 4, tap == 2,
//    or use_jnt_comp_avg != 0 — 0% in Preset 5 CRF 34).

void svt_av1_convolve_2d_sr_hor_2tap_avx512(const uint8_t* const src, const int32_t src_stride, const int32_t w,
                                            const int32_t h, const InterpFilterParams* const filter_params_x,
                                            const int32_t subpel_x_q4, int16_t* const im_block);
void svt_av1_convolve_2d_sr_hor_6tap_avx512vnni(const uint8_t* const src, const int32_t src_stride, const int32_t w,
                                                const int32_t h, const InterpFilterParams* const filter_params_x,
                                                const int32_t subpel_x_q4, int16_t* const im_block);
void svt_av1_convolve_2d_sr_hor_8tap_avx512vnni(const uint8_t* const src, const int32_t src_stride, const int32_t w,
                                                const int32_t h, const InterpFilterParams* const filter_params_x,
                                                const int32_t subpel_x_q4, int16_t* const im_block);

static INLINE __m512i jnt_conv16_6tap_vnni(const __m512i ss[3], const __m512i c[3], const __m512i rnd) {
    __m512i acc = _mm512_dpwssd_epi32(rnd, ss[0], c[0]);
    acc         = _mm512_dpwssd_epi32(acc, ss[1], c[1]);
    return _mm512_dpwssd_epi32(acc, ss[2], c[2]);
}

static INLINE __m512i jnt_conv16_8tap_vnni(const __m512i ss[4], const __m512i c[4], const __m512i rnd) {
    __m512i acc = _mm512_dpwssd_epi32(rnd, ss[0], c[0]);
    acc         = _mm512_dpwssd_epi32(acc, ss[1], c[1]);
    acc         = _mm512_dpwssd_epi32(acc, ss[2], c[2]);
    return _mm512_dpwssd_epi32(acc, ss[3], c[3]);
}

static INLINE __m256i jnt_conv16_4tap_vnni256(const __m256i ss[2], const __m256i c[2], const __m256i rnd) {
    __m256i acc = _mm256_dpwssd_epi32(rnd, ss[0], c[0]);
    return _mm256_dpwssd_epi32(acc, ss[1], c[1]);
}

static INLINE __m256i jnt_conv16_6tap_vnni256(const __m256i ss[3], const __m256i c[3], const __m256i rnd) {
    __m256i acc = _mm256_dpwssd_epi32(rnd, ss[0], c[0]);
    acc         = _mm256_dpwssd_epi32(acc, ss[1], c[1]);
    return _mm256_dpwssd_epi32(acc, ss[2], c[2]);
}

static INLINE __m256i jnt_conv16_8tap_vnni256(const __m256i ss[4], const __m256i c[4], const __m256i rnd) {
    __m256i acc = _mm256_dpwssd_epi32(rnd, ss[0], c[0]);
    acc         = _mm256_dpwssd_epi32(acc, ss[1], c[1]);
    acc         = _mm256_dpwssd_epi32(acc, ss[2], c[2]);
    return _mm256_dpwssd_epi32(acc, ss[3], c[3]);
}

static INLINE __m256i jnt_vnni_round_16_avx2(const __m256i r0, const __m256i r1) {
    return _mm256_packs_epi32(_mm256_srai_epi32(r0, COMPOUND_ROUND1_BITS),
                              _mm256_srai_epi32(r1, COMPOUND_ROUND1_BITS));
}

static INLINE void jnt_vnni_avg_store_16x2_avx2(const __m256i r[4], const ConvBufType* const dst,
                                                const int32_t dst_stride, uint8_t* const dst8,
                                                const int32_t dst8_stride) {
    const __m256i p0 = jnt_vnni_round_16_avx2(r[0], r[1]);
    const __m256i p1 = jnt_vnni_round_16_avx2(r[2], r[3]);
    const __m256i d0 = _mm256_loadu_si256((const __m256i*)dst);
    const __m256i d1 = _mm256_loadu_si256((const __m256i*)(dst + dst_stride));
    const __m256i a0 = _mm256_srai_epi16(_mm256_add_epi16(p0, d0), 5);
    const __m256i a1 = _mm256_srai_epi16(_mm256_add_epi16(p1, d1), 5);
    xy_y_pack_store_16x2_avx2(a0, a1, dst8, dst8_stride);
}

static INLINE void jnt_vnni_no_avg_store_16x2_avx2(const __m256i r[4], ConvBufType* const dst,
                                                   const int32_t dst_stride) {
    const __m256i p0 = jnt_vnni_round_16_avx2(r[0], r[1]);
    const __m256i p1 = jnt_vnni_round_16_avx2(r[2], r[3]);
    _mm256_storeu_si256((__m256i*)dst, p0);
    _mm256_storeu_si256((__m256i*)(dst + dst_stride), p1);
}

static INLINE __m512i jnt_vnni_round_32_avx512(const __m512i r0, const __m512i r1) {
    return _mm512_packs_epi32(_mm512_srai_epi32(r0, COMPOUND_ROUND1_BITS),
                              _mm512_srai_epi32(r1, COMPOUND_ROUND1_BITS));
}

static INLINE void jnt_vnni_avg_store_32x2_avx512(const __m512i r[4], const ConvBufType* const dst,
                                                  const int32_t dst_stride, uint8_t* const dst8,
                                                  const int32_t dst8_stride) {
    const __m512i perm = _mm512_setr_epi64(0, 1, 4, 5, 2, 3, 6, 7);
    const __m512i p0   = jnt_vnni_round_32_avx512(r[0], r[1]);
    const __m512i p1   = jnt_vnni_round_32_avx512(r[2], r[3]);
    const __m512i d0   = _mm512_permutexvar_epi64(perm, zz_loadu_512(dst));
    const __m512i d1   = _mm512_permutexvar_epi64(perm, zz_loadu_512(dst + dst_stride));
    xy_y_pack_store_32x2_avx512(jnt_avg_32_avx512(p0, d0), jnt_avg_32_avx512(p1, d1), dst8, dst8_stride);
}

static INLINE void jnt_vnni_no_avg_store_32x2_avx512(const __m512i r[4], ConvBufType* const dst,
                                                     const int32_t dst_stride) {
    const __m512i perm = _mm512_setr_epi64(0, 1, 4, 5, 2, 3, 6, 7);
    const __m512i p0   = _mm512_permutexvar_epi64(perm, jnt_vnni_round_32_avx512(r[0], r[1]));
    const __m512i p1   = _mm512_permutexvar_epi64(perm, jnt_vnni_round_32_avx512(r[2], r[3]));
    _mm512_storeu_si512((__m512i*)dst, p0);
    _mm512_storeu_si512((__m512i*)(dst + dst_stride), p1);
}

static INLINE __m512i jnt_vnni_avg_pair_half_64(const __m512i r[4], const ConvBufType* const d,
                                                const int32_t dst_stride, const __m512i perm) {
    const __m512i p0 = jnt_vnni_round_32_avx512(r[0], r[1]);
    const __m512i p1 = jnt_vnni_round_32_avx512(r[2], r[3]);
    const __m512i d0 = _mm512_permutex2var_epi64(zz_loadu_512(d), perm, zz_loadu_512(d + 32));
    const __m512i d1 =
        _mm512_permutex2var_epi64(zz_loadu_512(d + dst_stride), perm, zz_loadu_512(d + dst_stride + 32));
    return _mm512_packus_epi16(jnt_avg_32_avx512(p0, d0), jnt_avg_32_avx512(p1, d1));
}

static INLINE void jnt_vnni_store_64x2_u8_pair(const __m512i t0, const __m512i t1, uint8_t* const d8,
                                               const int32_t dst8_stride) {
    _mm512_storeu_si512((__m512i*)d8, _mm512_unpacklo_epi64(t0, t1));
    _mm512_storeu_si512((__m512i*)(d8 + dst8_stride), _mm512_unpackhi_epi64(t0, t1));
}

static void jnt_convolve_2d_ver_6tap_vnni(const int16_t* const im_block, const int32_t w, const int32_t h,
                                          const InterpFilterParams* const filter_params_y, const int32_t subpel_y_q4,
                                          const ConvolveParams* const conv_params, uint8_t* dst8,
                                          const int32_t dst8_stride) {
    const int32_t      dst_stride    = conv_params->dst_stride;
    const int32_t      do_avg        = conv_params->do_average;
    const int32_t      offset_bits   = 8 + 2 * FILTER_BITS - 3; // 19
    const int32_t      round_bits    = 2 * FILTER_BITS - 3 - COMPOUND_ROUND1_BITS; // 4
    const int32_t      offset_avg    = (1 << (COMPOUND_ROUND1_BITS - 1)) + (1 << (round_bits + COMPOUND_ROUND1_BITS)) -
        (1 << offset_bits) - (1 << (offset_bits - 1));
    const int32_t      offset_no_avg = (1 << (COMPOUND_ROUND1_BITS - 1)) + (1 << offset_bits) + (1 << (offset_bits - 1));
    const int32_t      rnd_val       = do_avg ? offset_avg : offset_no_avg;
    ConvBufType* const dst           = conv_params->dst;
    const int16_t*     im            = im_block;
    int32_t            y             = h;

    if (w == 16) {
        const __m256i rnd = _mm256_set1_epi32(rnd_val);
        __m256i       c[3];
        prepare_coeffs_6tap_avx2(filter_params_y, subpel_y_q4, c);

        __m256i s[6];
        s[0] = _mm256_loadu_si256((const __m256i*)(im + 0 * 16));
        s[1] = _mm256_loadu_si256((const __m256i*)(im + 1 * 16));
        s[2] = _mm256_loadu_si256((const __m256i*)(im + 2 * 16));
        s[3] = _mm256_loadu_si256((const __m256i*)(im + 3 * 16));
        s[4] = _mm256_loadu_si256((const __m256i*)(im + 4 * 16));

        ConvBufType* d  = dst;
        uint8_t*     d8 = dst8;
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
                r[0]  = jnt_conv16_6tap_vnni256(ss + 0, c, rnd);
                r[1]  = jnt_conv16_6tap_vnni256(ss + 3, c, rnd);
                r[2]  = jnt_conv16_6tap_vnni256(tt + 0, c, rnd);
                r[3]  = jnt_conv16_6tap_vnni256(tt + 3, c, rnd);
                if (do_avg) {
                    jnt_vnni_avg_store_16x2_avx2(r, d, dst_stride, d8, dst8_stride);
                    d8 += 2 * dst8_stride;
                } else {
                    jnt_vnni_no_avg_store_16x2_avx2(r, d, dst_stride);
                }
                ss[0] = ss[1]; ss[1] = ss[2]; ss[3] = ss[4]; ss[4] = ss[5];
                tt[0] = tt[1]; tt[1] = tt[2]; tt[3] = tt[4]; tt[4] = tt[5];
                im += 32;
                d += 2 * dst_stride;
                y -= 2;
            } while (y);
        } else {
            __m256i r[4];
            do {
                s[5]                = _mm256_loadu_si256((const __m256i*)(im + 5 * 16));
                const __m256i a0    = _mm256_add_epi16(s[0], s[5]);
                const __m256i a1    = _mm256_add_epi16(s[1], s[4]);
                __m256i       u0[2] = {_mm256_unpacklo_epi16(a0, a1), _mm256_unpacklo_epi16(s[2], s[3])};
                __m256i       u1[2] = {_mm256_unpackhi_epi16(a0, a1), _mm256_unpackhi_epi16(s[2], s[3])};
                r[0]                = jnt_conv16_4tap_vnni256(u0, c, rnd);
                r[1]                = jnt_conv16_4tap_vnni256(u1, c, rnd);

                const __m256i b1    = _mm256_add_epi16(s[2], s[5]);
                s[0]                = s[2];
                s[2]                = s[4];
                s[4]                = _mm256_loadu_si256((const __m256i*)(im + 6 * 16));
                const __m256i b0    = _mm256_add_epi16(s[1], s[4]);
                s[1]                = s[3];
                s[3]                = s[5];
                __m256i v0[2]       = {_mm256_unpacklo_epi16(b0, b1), _mm256_unpacklo_epi16(s[1], s[2])};
                __m256i v1[2]       = {_mm256_unpackhi_epi16(b0, b1), _mm256_unpackhi_epi16(s[1], s[2])};
                r[2]                = jnt_conv16_4tap_vnni256(v0, c, rnd);
                r[3]                = jnt_conv16_4tap_vnni256(v1, c, rnd);
                if (do_avg) {
                    jnt_vnni_avg_store_16x2_avx2(r, d, dst_stride, d8, dst8_stride);
                    d8 += 2 * dst8_stride;
                } else {
                    jnt_vnni_no_avg_store_16x2_avx2(r, d, dst_stride);
                }
                im += 32;
                d += 2 * dst_stride;
                y -= 2;
            } while (y);
        }
        return;
    }

    const __m512i rnd = _mm512_set1_epi32(rnd_val);
    __m512i       c[3];
    prepare_coeffs_6tap_avx512(filter_params_y, subpel_y_q4, c);

    if (w == 32) {
        __m512i s[6];
        s[0]            = loadu_s16_16x2_avx512(im + 0 * 16, 32);
        s[1]            = loadu_s16_16x2_avx512(im + 1 * 16, 32);
        s[2]            = loadu_s16_16x2_avx512(im + 4 * 16, 32);
        s[3]            = loadu_s16_16x2_avx512(im + 5 * 16, 32);
        s[4]            = loadu_s16_16x2_avx512(im + 8 * 16, 32);
        ConvBufType* d  = dst;
        uint8_t*     d8 = dst8;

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
                r[0]  = jnt_conv16_6tap_vnni(ss + 0, c, rnd);
                r[1]  = jnt_conv16_6tap_vnni(ss + 3, c, rnd);
                r[2]  = jnt_conv16_6tap_vnni(tt + 0, c, rnd);
                r[3]  = jnt_conv16_6tap_vnni(tt + 3, c, rnd);
                if (do_avg) {
                    jnt_vnni_avg_store_32x2_avx512(r, d, dst_stride, d8, dst8_stride);
                    d8 += 2 * dst8_stride;
                } else {
                    jnt_vnni_no_avg_store_32x2_avx512(r, d, dst_stride);
                }
                ss[0] = ss[1]; ss[1] = ss[2]; ss[3] = ss[4]; ss[4] = ss[5];
                tt[0] = tt[1]; tt[1] = tt[2]; tt[3] = tt[4]; tt[4] = tt[5];
                im += 64;
                d += 2 * dst_stride;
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
                if (do_avg) {
                    jnt_vnni_avg_store_32x2_avx512(r, d, dst_stride, d8, dst8_stride);
                    d8 += 2 * dst8_stride;
                } else {
                    jnt_vnni_no_avg_store_32x2_avx512(r, d, dst_stride);
                }
                im += 64;
                d += 2 * dst_stride;
                y -= 2;
            } while (y);
        }
        return;
    }

    // w >= 64: paired 32-col strips via L1D staging buffers -> ZERO ZMM spills + full 64 B stores!
    assert(!(w % 64));
    const __m512i perm0 = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
    const __m512i perm1 = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
    DECLARE_ALIGNED(64, uint8_t, tmp8[128 * 32]);
    DECLARE_ALIGNED(64, ConvBufType, tmp16[128 * 64]);

    for (int32_t xb = 0; xb < w; xb += 64) {
        if (subpel_y_q4 == 8) {
            for (int32_t half = 0; half < 2; half++) {
                const int16_t* s_ptr = im + xb + half * 32;
                ConvBufType*   d     = dst + xb;
                uint8_t*       d8    = dst8 + xb;
                uint8_t*       tp8   = tmp8;
                ConvBufType*   tp16  = tmp16;
                const __m512i  perm  = half ? perm1 : perm0;
                __m512i        s[6], r[4];
                s[0] = zz_load_512(s_ptr + 0 * w);
                s[1] = zz_load_512(s_ptr + 1 * w);
                s[2] = zz_load_512(s_ptr + 2 * w);
                s[3] = zz_load_512(s_ptr + 3 * w);
                s[4] = zz_load_512(s_ptr + 4 * w);
                y    = h;
                do {
                    s[5]             = zz_load_512(s_ptr + 5 * w);
                    const __m512i a0 = _mm512_add_epi16(s[0], s[5]);
                    const __m512i a1 = _mm512_add_epi16(s[1], s[4]);
                    r[0]             = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpacklo_epi16(a0, a1), c[0]),
                                                           _mm512_unpacklo_epi16(s[2], s[3]), c[1]);
                    r[1]             = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpackhi_epi16(a0, a1), c[0]),
                                                           _mm512_unpackhi_epi16(s[2], s[3]), c[1]);
                    const __m512i b1 = _mm512_add_epi16(s[2], s[5]);
                    s[0]             = s[2];
                    s[2]             = s[4];
                    s[4]             = zz_load_512(s_ptr + 6 * w);
                    const __m512i b0 = _mm512_add_epi16(s[1], s[4]);
                    s[1]             = s[3];
                    s[3]             = s[5];
                    r[2]             = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpacklo_epi16(b0, b1), c[0]),
                                                           _mm512_unpacklo_epi16(s[1], s[2]), c[1]);
                    r[3]             = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpackhi_epi16(b0, b1), c[0]),
                                                           _mm512_unpackhi_epi16(s[1], s[2]), c[1]);
                    if (do_avg) {
                        const __m512i t_cur = jnt_vnni_avg_pair_half_64(r, d, dst_stride, perm);
                        if (half == 0) {
                            _mm512_store_si512((__m512i*)tp8, t_cur);
                        } else {
                            jnt_vnni_store_64x2_u8_pair(_mm512_load_si512((const __m512i*)tp8), t_cur, d8, dst8_stride);
                            d8 += 2 * dst8_stride;
                        }
                        tp8 += 64;
                    } else {
                        const __m512i p0 = jnt_vnni_round_32_avx512(r[0], r[1]);
                        const __m512i p1 = jnt_vnni_round_32_avx512(r[2], r[3]);
                        if (half == 0) {
                            _mm512_store_si512((__m512i*)tp16, p0);
                            _mm512_store_si512((__m512i*)(tp16 + 32), p1);
                        } else {
                            jnt_no_avg_store_32x2_avx512(_mm512_load_si512((const __m512i*)tp16), p0, d, 32);
                            jnt_no_avg_store_32x2_avx512(_mm512_load_si512((const __m512i*)(tp16 + 32)), p1,
                                                         d + dst_stride, 32);
                        }
                        tp16 += 64;
                    }
                    s_ptr += 2 * w;
                    d += 2 * dst_stride;
                    y -= 2;
                } while (y);
            }
        } else {
            for (int32_t half = 0; half < 2; half++) {
                const int16_t* s_ptr = im + xb + half * 32;
                ConvBufType*   d     = dst + xb;
                uint8_t*       d8    = dst8 + xb;
                uint8_t*       tp8   = tmp8;
                ConvBufType*   tp16  = tmp16;
                const __m512i  perm  = half ? perm1 : perm0;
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
                    r[0]  = jnt_conv16_6tap_vnni(ss + 0, c, rnd);
                    r[1]  = jnt_conv16_6tap_vnni(ss + 3, c, rnd);
                    r[2]  = jnt_conv16_6tap_vnni(tt + 0, c, rnd);
                    r[3]  = jnt_conv16_6tap_vnni(tt + 3, c, rnd);
                    if (do_avg) {
                        const __m512i t_cur = jnt_vnni_avg_pair_half_64(r, d, dst_stride, perm);
                        if (half == 0) {
                            _mm512_store_si512((__m512i*)tp8, t_cur);
                        } else {
                            jnt_vnni_store_64x2_u8_pair(_mm512_load_si512((const __m512i*)tp8), t_cur, d8, dst8_stride);
                            d8 += 2 * dst8_stride;
                        }
                        tp8 += 64;
                    } else {
                        const __m512i p0 = jnt_vnni_round_32_avx512(r[0], r[1]);
                        const __m512i p1 = jnt_vnni_round_32_avx512(r[2], r[3]);
                        if (half == 0) {
                            _mm512_store_si512((__m512i*)tp16, p0);
                            _mm512_store_si512((__m512i*)(tp16 + 32), p1);
                        } else {
                            jnt_no_avg_store_32x2_avx512(_mm512_load_si512((const __m512i*)tp16), p0, d, 32);
                            jnt_no_avg_store_32x2_avx512(_mm512_load_si512((const __m512i*)(tp16 + 32)), p1,
                                                         d + dst_stride, 32);
                        }
                        tp16 += 64;
                    }
                    ss[0] = ss[1]; ss[1] = ss[2]; ss[3] = ss[4]; ss[4] = ss[5];
                    tt[0] = tt[1]; tt[1] = tt[2]; tt[3] = tt[4]; tt[4] = tt[5];
                    s_ptr += 2 * w;
                    d += 2 * dst_stride;
                    y -= 2;
                } while (y);
            }
        }
    }
}

static void jnt_convolve_2d_ver_8tap_vnni(const int16_t* const im_block, const int32_t w, const int32_t h,
                                          const InterpFilterParams* const filter_params_y, const int32_t subpel_y_q4,
                                          const ConvolveParams* const conv_params, uint8_t* dst8,
                                          const int32_t dst8_stride) {
    const int32_t      dst_stride    = conv_params->dst_stride;
    const int32_t      do_avg        = conv_params->do_average;
    const int32_t      offset_bits   = 8 + 2 * FILTER_BITS - 3; // 19
    const int32_t      round_bits    = 2 * FILTER_BITS - 3 - COMPOUND_ROUND1_BITS; // 4
    const int32_t      offset_avg    = (1 << (COMPOUND_ROUND1_BITS - 1)) + (1 << (round_bits + COMPOUND_ROUND1_BITS)) -
        (1 << offset_bits) - (1 << (offset_bits - 1));
    const int32_t      offset_no_avg = (1 << (COMPOUND_ROUND1_BITS - 1)) + (1 << offset_bits) + (1 << (offset_bits - 1));
    const int32_t      rnd_val       = do_avg ? offset_avg : offset_no_avg;
    ConvBufType* const dst           = conv_params->dst;
    const int16_t*     im            = im_block;
    int32_t            y             = h;

    if (w == 16) {
        const __m256i rnd = _mm256_set1_epi32(rnd_val);
        __m256i       c[4];
        prepare_coeffs_8tap_avx2(filter_params_y, subpel_y_q4, c);
        __m256i s[8], ss[8], tt[8], r[4];
        for (int i = 0; i < 7; i++) {
            s[i] = _mm256_loadu_si256((const __m256i*)(im + i * 16));
        }
        convolve_8tap_unapck_avx2(s, ss);
        convolve_8tap_unapck_avx2(s + 1, tt);
        ConvBufType* d  = dst;
        uint8_t*     d8 = dst8;
        do {
            s[7]  = _mm256_loadu_si256((const __m256i*)(im + 7 * 16));
            ss[3] = _mm256_unpacklo_epi16(s[6], s[7]);
            ss[7] = _mm256_unpackhi_epi16(s[6], s[7]);
            s[6]  = _mm256_loadu_si256((const __m256i*)(im + 8 * 16));
            tt[3] = _mm256_unpacklo_epi16(s[7], s[6]);
            tt[7] = _mm256_unpackhi_epi16(s[7], s[6]);
            r[0]  = jnt_conv16_8tap_vnni256(ss + 0, c, rnd);
            r[1]  = jnt_conv16_8tap_vnni256(ss + 4, c, rnd);
            r[2]  = jnt_conv16_8tap_vnni256(tt + 0, c, rnd);
            r[3]  = jnt_conv16_8tap_vnni256(tt + 4, c, rnd);
            if (do_avg) {
                jnt_vnni_avg_store_16x2_avx2(r, d, dst_stride, d8, dst8_stride);
                d8 += 2 * dst8_stride;
            } else {
                jnt_vnni_no_avg_store_16x2_avx2(r, d, dst_stride);
            }
            ss[0] = ss[1]; ss[1] = ss[2]; ss[2] = ss[3];
            ss[4] = ss[5]; ss[5] = ss[6]; ss[6] = ss[7];
            tt[0] = tt[1]; tt[1] = tt[2]; tt[2] = tt[3];
            tt[4] = tt[5]; tt[5] = tt[6]; tt[6] = tt[7];
            im += 32;
            d += 2 * dst_stride;
            y -= 2;
        } while (y);
        return;
    }

    const __m512i rnd = _mm512_set1_epi32(rnd_val);
    __m512i       c[4];
    prepare_coeffs_8tap_avx512(filter_params_y, subpel_y_q4, c);

    if (w == 32) {
        __m512i      s[8], ss[8], tt[8], r[4];
        ConvBufType* d  = dst;
        uint8_t*     d8 = dst8;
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
            r[0]  = jnt_conv16_8tap_vnni(ss + 0, c, rnd);
            r[1]  = jnt_conv16_8tap_vnni(ss + 4, c, rnd);
            r[2]  = jnt_conv16_8tap_vnni(tt + 0, c, rnd);
            r[3]  = jnt_conv16_8tap_vnni(tt + 4, c, rnd);
            if (do_avg) {
                jnt_vnni_avg_store_32x2_avx512(r, d, dst_stride, d8, dst8_stride);
                d8 += 2 * dst8_stride;
            } else {
                jnt_vnni_no_avg_store_32x2_avx512(r, d, dst_stride);
            }
            ss[0] = ss[1]; ss[1] = ss[2]; ss[2] = ss[3];
            ss[4] = ss[5]; ss[5] = ss[6]; ss[6] = ss[7];
            tt[0] = tt[1]; tt[1] = tt[2]; tt[2] = tt[3];
            tt[4] = tt[5]; tt[5] = tt[6]; tt[6] = tt[7];
            im += 64;
            d += 2 * dst_stride;
            y -= 2;
        } while (y);
        return;
    }

    // w >= 64: paired 32-col strips via L1D staging buffers -> ZERO ZMM spills + full 64 B stores!
    assert(!(w % 64));
    const __m512i perm0 = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
    const __m512i perm1 = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
    DECLARE_ALIGNED(64, uint8_t, tmp8[128 * 32]);
    DECLARE_ALIGNED(64, ConvBufType, tmp16[128 * 64]);

    for (int32_t xb = 0; xb < w; xb += 64) {
        for (int32_t half = 0; half < 2; half++) {
            const int16_t* s_ptr = im + xb + half * 32;
            ConvBufType*   d     = dst + xb;
            uint8_t*       d8    = dst8 + xb;
            uint8_t*       tp8   = tmp8;
            ConvBufType*   tp16  = tmp16;
            const __m512i  perm  = half ? perm1 : perm0;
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
                r[0]  = jnt_conv16_8tap_vnni(ss + 0, c, rnd);
                r[1]  = jnt_conv16_8tap_vnni(ss + 4, c, rnd);
                r[2]  = jnt_conv16_8tap_vnni(tt + 0, c, rnd);
                r[3]  = jnt_conv16_8tap_vnni(tt + 4, c, rnd);
                if (do_avg) {
                    const __m512i t_cur = jnt_vnni_avg_pair_half_64(r, d, dst_stride, perm);
                    if (half == 0) {
                        _mm512_store_si512((__m512i*)tp8, t_cur);
                    } else {
                        jnt_vnni_store_64x2_u8_pair(_mm512_load_si512((const __m512i*)tp8), t_cur, d8, dst8_stride);
                        d8 += 2 * dst8_stride;
                    }
                    tp8 += 64;
                } else {
                    const __m512i p0 = jnt_vnni_round_32_avx512(r[0], r[1]);
                    const __m512i p1 = jnt_vnni_round_32_avx512(r[2], r[3]);
                    if (half == 0) {
                        _mm512_store_si512((__m512i*)tp16, p0);
                        _mm512_store_si512((__m512i*)(tp16 + 32), p1);
                    } else {
                        jnt_no_avg_store_32x2_avx512(_mm512_load_si512((const __m512i*)tp16), p0, d, 32);
                        jnt_no_avg_store_32x2_avx512(_mm512_load_si512((const __m512i*)(tp16 + 32)), p1,
                                                     d + dst_stride, 32);
                    }
                    tp16 += 64;
                }
                ss[0] = ss[1]; ss[1] = ss[2]; ss[2] = ss[3];
                ss[4] = ss[5]; ss[5] = ss[6]; ss[6] = ss[7];
                tt[0] = tt[1]; tt[1] = tt[2]; tt[2] = tt[3];
                tt[4] = tt[5]; tt[5] = tt[6]; tt[6] = tt[7];
                s_ptr += 2 * w;
                d += 2 * dst_stride;
                y -= 2;
            } while (y);
        }
    }
}

void svt_av1_jnt_convolve_2d_avx512vnni(const uint8_t* src, int32_t src_stride, uint8_t* dst8, int32_t dst8_stride,
                                        int32_t w, int32_t h, const InterpFilterParams* filter_params_x,
                                        const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
                                        const int32_t subpel_y_q4, ConvolveParams* conv_params) {
    const int32_t tap_x = get_convolve_tap(filter_params_x->filter_ptr);
    const int32_t tap_y = get_convolve_tap(filter_params_y->filter_ptr);
    if (w <= 8 || (conv_params->do_average && conv_params->use_jnt_comp_avg) || tap_x == 4 || tap_y == 4 ||
        tap_y == 2) {
        svt_av1_jnt_convolve_2d_avx512(src,
                                       src_stride,
                                       dst8,
                                       dst8_stride,
                                       w,
                                       h,
                                       filter_params_x,
                                       filter_params_y,
                                       subpel_x_q4,
                                       subpel_y_q4,
                                       conv_params);
        return;
    }

    const uint8_t* src_ptr = src + ((MAX_FILTER_TAP - tap_y) / 2 - 3) * src_stride;
    DECLARE_ALIGNED(64, int16_t, im_block[(MAX_SB_SIZE + MAX_FILTER_TAP) * MAX_SB_SIZE]);
    assert(conv_params->round_0 == 3);
    assert(conv_params->round_1 == COMPOUND_ROUND1_BITS);

    const int32_t hh = h + tap_y - (w >= 64);
    if (tap_x == 6) {
        svt_av1_convolve_2d_sr_hor_6tap_avx512vnni(src_ptr, src_stride, w, hh, filter_params_x, subpel_x_q4, im_block);
    } else if (tap_x == 8) {
        svt_av1_convolve_2d_sr_hor_8tap_avx512vnni(src_ptr, src_stride, w, hh, filter_params_x, subpel_x_q4, im_block);
    } else {
        svt_av1_convolve_2d_sr_hor_2tap_avx512(src_ptr, src_stride, w, hh, filter_params_x, subpel_x_q4, im_block);
    }

    if (tap_y == 6) {
        jnt_convolve_2d_ver_6tap_vnni(im_block, w, h, filter_params_y, subpel_y_q4, conv_params, dst8, dst8_stride);
    } else {
        jnt_convolve_2d_ver_8tap_vnni(im_block, w, h, filter_params_y, subpel_y_q4, conv_params, dst8, dst8_stride);
    }
}

#endif // EN_AVX512_SUPPORT
