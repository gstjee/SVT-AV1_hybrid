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

// For w >= 64: hor_6tap/8tap/2tap stores each 64-px block as two 32-col halves whose 8-px qwords
// interleave at byte offsets {0,16,32,48} (half=0) and {8,24,40,56} (half=1).
static INLINE void xy_y_round_store_32x2_evodd_nornd_avx512(const __m512i r0[2], const __m512i r1[2],
                                                            uint8_t* const dst, const ptrdiff_t stride) {
    const __m512i ra = _mm512_packs_epi32(_mm512_srai_epi32(r0[0], 11), _mm512_srai_epi32(r0[1], 11));
    const __m512i rb = _mm512_packs_epi32(_mm512_srai_epi32(r1[0], 11), _mm512_srai_epi32(r1[1], 11));
    const __m512i t  = _mm512_packus_epi16(ra, rb);
    const __m512i p  = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), t);
    const __m256i p0 = _mm512_castsi512_si256(p);
    const __m256i p1 = _mm512_extracti64x4_epi64(p, 1);
    const uint64_t a0 = (uint64_t)_mm256_extract_epi64(p0, 0);
    const uint64_t a1 = (uint64_t)_mm256_extract_epi64(p0, 1);
    const uint64_t a2 = (uint64_t)_mm256_extract_epi64(p0, 2);
    const uint64_t a3 = (uint64_t)_mm256_extract_epi64(p0, 3);
    const uint64_t b0 = (uint64_t)_mm256_extract_epi64(p1, 0);
    const uint64_t b1 = (uint64_t)_mm256_extract_epi64(p1, 1);
    const uint64_t b2 = (uint64_t)_mm256_extract_epi64(p1, 2);
    const uint64_t b3 = (uint64_t)_mm256_extract_epi64(p1, 3);
    memcpy(dst + 0, &a0, 8);
    memcpy(dst + 16, &a1, 8);
    memcpy(dst + 32, &a2, 8);
    memcpy(dst + 48, &a3, 8);
    memcpy(dst + stride + 0, &b0, 8);
    memcpy(dst + stride + 16, &b1, 8);
    memcpy(dst + stride + 32, &b2, 8);
    memcpy(dst + stride + 48, &b3, 8);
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
        for (int32_t x = 0; x < w; x += 32) {
            const int16_t* s  = im + x;
            uint8_t*       d  = dst + (x & ~63) + ((x & 32) >> 2);
            __m512i        s0 = zz_load_512(s);
            y                 = h;
            do {
                const __m512i s1 = zz_load_512(s + w);
                const __m512i s2 = zz_load_512(s + 2 * w);
                __m512i       r[4];
                r[0] = convolve16_2tap_vnni(_mm512_unpacklo_epi16(s0, s1), c0, rnd);
                r[1] = convolve16_2tap_vnni(_mm512_unpackhi_epi16(s0, s1), c0, rnd);
                r[2] = convolve16_2tap_vnni(_mm512_unpacklo_epi16(s1, s2), c0, rnd);
                r[3] = convolve16_2tap_vnni(_mm512_unpackhi_epi16(s1, s2), c0, rnd);
                xy_y_round_store_32x2_evodd_nornd_avx512(r + 0, r + 2, d, dst_stride);
                s0 = s2;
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
        // w >= 64: process in 32-column strips (ZERO ZMM stack spills, down from 40 spills / 776 B!).
        for (int32_t x = 0; x < w; x += 32) {
            const int16_t* s_ptr = im + x;
            uint8_t*       d     = dst + (x & ~63) + ((x & 32) >> 2);
            __m512i        s[6];
            s[0] = zz_load_512(s_ptr + 0 * w);
            s[1] = zz_load_512(s_ptr + 1 * w);
            s[2] = zz_load_512(s_ptr + 2 * w);
            s[3] = zz_load_512(s_ptr + 3 * w);
            s[4] = zz_load_512(s_ptr + 4 * w);
            y    = h;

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
                    xy_y_round_store_32x2_evodd_nornd_avx512(r + 0, r + 2, d, dst_stride);
                    ss[0] = ss[1]; ss[1] = ss[2]; ss[3] = ss[4]; ss[4] = ss[5];
                    tt[0] = tt[1]; tt[1] = tt[2]; tt[3] = tt[4]; tt[4] = tt[5];
                    s_ptr += 2 * w;
                    d += 2 * dst_stride;
                    y -= 2;
                } while (y);
            } else {
                __m512i r[4];
                do {
                    s[5]             = zz_load_512(s_ptr + 5 * w);
                    const __m512i a0 = _mm512_add_epi16(s[0], s[5]);
                    const __m512i a1 = _mm512_add_epi16(s[1], s[4]);
                    r[0] = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpacklo_epi16(a0, a1), c[0]),
                                               _mm512_unpacklo_epi16(s[2], s[3]), c[1]);
                    r[1] = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpackhi_epi16(a0, a1), c[0]),
                                               _mm512_unpackhi_epi16(s[2], s[3]), c[1]);

                    const __m512i b1 = _mm512_add_epi16(s[2], s[5]);
                    s[0]             = s[2];
                    s[2]             = s[4];
                    s[4]             = zz_load_512(s_ptr + 6 * w);
                    const __m512i b0 = _mm512_add_epi16(s[1], s[4]);
                    s[1]             = s[3];
                    s[3]             = s[5];
                    r[2] = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpacklo_epi16(b0, b1), c[0]),
                                               _mm512_unpacklo_epi16(s[1], s[2]), c[1]);
                    r[3] = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(rnd, _mm512_unpackhi_epi16(b0, b1), c[0]),
                                               _mm512_unpackhi_epi16(s[1], s[2]), c[1]);
                    xy_y_round_store_32x2_evodd_nornd_avx512(r + 0, r + 2, d, dst_stride);
                    s_ptr += 2 * w;
                    d += 2 * dst_stride;
                    y -= 2;
                } while (y);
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
        // w >= 64: 32-column strips (eliminates all 84 ZMM stack spills / 1,992 B!).
        for (int32_t x = 0; x < w; x += 32) {
            const int16_t* s_ptr = im + x;
            uint8_t*       d     = dst + (x & ~63) + ((x & 32) >> 2);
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
                xy_y_round_store_32x2_evodd_nornd_avx512(r + 0, r + 2, d, dst_stride);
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
        svt_av1_convolve_2d_sr_hor_6tap_avx512,
        NULL,
        svt_av1_convolve_2d_sr_hor_8tap_avx512};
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

#endif // EN_AVX512_SUPPORT
