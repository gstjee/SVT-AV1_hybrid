/*
 * Copyright(c) 2019 Intel Corporation
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license/software-license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
 */

#include "definitions.h"

#if defined(ARCH_X86_64) && EN_AVX512_SUPPORT && CONFIG_ENABLE_HIGH_BIT_DEPTH

#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#include "common_dsp_rtcd.h"

static AOM_FORCE_INLINE __m128i load_u8x4_to_epi16(const uint8_t* ptr, int32_t shift) {
    int32_t v;
    memcpy(&v, ptr, 4);
    return _mm_slli_epi16(_mm_cvtepu8_epi16(_mm_cvtsi32_si128(v)), shift);
}

static AOM_FORCE_INLINE void highbd_get_limit_avx512(const uint8_t* bl, const uint8_t* l, const uint8_t* t, int32_t bd,
                                                     __m128i* blt, __m128i* lt, __m128i* thr, __m128i* t80) {
    const int32_t shift = bd - 8;
    *blt                = load_u8x4_to_epi16(bl, shift);
    *lt                 = load_u8x4_to_epi16(l, shift);
    *thr                = load_u8x4_to_epi16(t, shift);
    *t80                = _mm_set1_epi16((int16_t)(1 << (bd - 1)));
}

static AOM_FORCE_INLINE __m128i abs_diff16_avx512(__m128i a, __m128i b) {
    return _mm_abs_epi16(_mm_sub_epi16(a, b));
}

static AOM_FORCE_INLINE __m128i clamp16_avx512(__m128i v, __m128i pmin, __m128i pmax) {
    return _mm_max_epi16(_mm_min_epi16(v, pmax), pmin);
}

static AOM_FORCE_INLINE __mmask8 highbd_filter_mask_14_avx512(const __m128i* p, const __m128i* q, __m128i limit,
                                                              __m128i blimit) {
    const __m128i abs_p0q0 = abs_diff16_avx512(p[0], q[0]);
    const __m128i abs_p1q1 = abs_diff16_avx512(p[1], q[1]);
    const __m128i bl_sum   = _mm_add_epi16(_mm_add_epi16(abs_p0q0, abs_p0q0), _mm_srli_epi16(abs_p1q1, 1));
    __mmask8      k_mask   = _mm_cmple_epu16_mask(bl_sum, blimit) & 0xF;
    if (!k_mask)
        return 0;

    __m128i max_d = _mm_max_epu16(abs_diff16_avx512(p[1], p[0]), abs_diff16_avx512(q[1], q[0]));
    max_d         = _mm_max_epu16(max_d, abs_diff16_avx512(p[2], p[1]));
    max_d         = _mm_max_epu16(max_d, abs_diff16_avx512(q[2], q[1]));
    max_d         = _mm_max_epu16(max_d, abs_diff16_avx512(p[3], p[2]));
    max_d         = _mm_max_epu16(max_d, abs_diff16_avx512(q[3], q[2]));
    return k_mask & _mm_cmple_epu16_mask(max_d, limit);
}

static AOM_FORCE_INLINE __mmask8 highbd_flat_mask_avx512(const __m128i* p, const __m128i* q, int32_t bd, int32_t start,
                                                         int32_t end) {
    __m128i max_d = _mm_max_epu16(abs_diff16_avx512(q[start], q[0]), abs_diff16_avx512(p[start], p[0]));
    for (int32_t i = start + 1; i < end; ++i) {
        max_d = _mm_max_epu16(max_d, abs_diff16_avx512(p[i], p[0]));
        max_d = _mm_max_epu16(max_d, abs_diff16_avx512(q[i], q[0]));
    }
    const __m128i flat_th = _mm_set1_epi16((int16_t)(1 << (bd - 8)));
    return _mm_cmple_epu16_mask(max_d, flat_th) & 0xF;
}

static AOM_FORCE_INLINE __mmask8 highbd_hev_mask_avx512(__m128i abs_p1p0, __m128i abs_q1q0, __m128i thresh) {
    const __m128i h = _mm_max_epu16(abs_p1p0, abs_q1q0);
    return _mm_cmpgt_epu16_mask(h, thresh) & 0xF;
}

static AOM_FORCE_INLINE void highbd_filter4_avx512(__m128i p1p0, __m128i q1q0, __mmask8 k_hev, __mmask8 k_mask,
                                                   __m128i* qs1qs0, __m128i* ps1ps0, __m128i t80, int32_t bd) {
    const __m128i one  = _mm_set1_epi16(1);
    const __m128i pmax = _mm_set1_epi16((int16_t)((1 << (bd - 1)) - 1));
    const __m128i pmin = _mm_set1_epi16((int16_t)(-(1 << (bd - 1))));
    const __m128i t3t4 = _mm_set_epi16(3, 3, 3, 3, 4, 4, 4, 4);

    __m128i ps1ps0_work = _mm_sub_epi16(p1p0, t80);
    __m128i qs1qs0_work = _mm_sub_epi16(q1q0, t80);

    __m128i work = clamp16_avx512(_mm_subs_epi16(ps1ps0_work, qs1qs0_work), pmin, pmax);
    __m128i filt = _mm_maskz_mov_epi16(k_hev, _mm_srli_si128(work, 8));

    filt = _mm_subs_epi16(filt, work);
    filt = _mm_subs_epi16(filt, work);
    filt = _mm_subs_epi16(filt, work);
    filt = clamp16_avx512(filt, pmin, pmax);
    filt = _mm_maskz_mov_epi16(k_mask, filt);
    filt = _mm_unpacklo_epi64(filt, filt);

    __m128i filter2filter1 = _mm_srai_epi16(clamp16_avx512(_mm_adds_epi16(filt, t3t4), pmin, pmax), 3);

    filt = _mm_srai_epi16(_mm_adds_epi16(filter2filter1, one), 1);
    filt = _mm_maskz_mov_epi16((__mmask8)(~k_hev & 0xF), filt);

    const __m128i filter2filt = _mm_unpacklo_epi64(_mm_srli_si128(filter2filter1, 8), filt);
    const __m128i filter1filt = _mm_unpacklo_epi64(filter2filter1, filt);

    qs1qs0_work = clamp16_avx512(_mm_subs_epi16(qs1qs0_work, filter1filt), pmin, pmax);
    ps1ps0_work = clamp16_avx512(_mm_adds_epi16(ps1ps0_work, filter2filt), pmin, pmax);

    *qs1qs0 = _mm_add_epi16(qs1qs0_work, t80);
    *ps1ps0 = _mm_add_epi16(ps1ps0_work, t80);
}

static AOM_FORCE_INLINE void highbd_transpose4x4_store64(__m128i r0, __m128i r1, __m128i r2, __m128i r3, uint16_t* dst,
                                                         int32_t pitch) {
    const __m128i t0 = _mm_unpacklo_epi16(r0, r1);
    const __m128i t1 = _mm_unpacklo_epi16(r2, r3);
    const __m128i u0 = _mm_unpacklo_epi32(t0, t1);
    const __m128i u1 = _mm_unpackhi_epi32(t0, t1);
    _mm_storel_epi64((__m128i*)(dst + 0 * pitch), u0);
    _mm_storel_epi64((__m128i*)(dst + 1 * pitch), _mm_srli_si128(u0, 8));
    _mm_storel_epi64((__m128i*)(dst + 2 * pitch), u1);
    _mm_storel_epi64((__m128i*)(dst + 3 * pitch), _mm_srli_si128(u1, 8));
}

static AOM_FORCE_INLINE __m256i pack_pair_128(__m128i lo, __m128i hi) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static AOM_FORCE_INLINE void highbd_lpf_14_core_avx512(const __m128i* p, const __m128i* q, __m128i* pq, __mmask8 k_mask,
                                                       __mmask8 k_flat, __mmask8 k_flat2, __m128i thresh, __m128i t80,
                                                       int32_t bd) {
    const __mmask8 k_f4          = k_mask & ~k_flat;
    const __mmask8 k_flat_dup    = (__mmask8)(k_flat | (k_flat << 4));
    const __mmask8 k_flat2_dup   = (__mmask8)(k_flat2 | (k_flat2 << 4));
    const __mmask8 k_f8_needed   = k_flat & ~k_flat2;

    if (k_f4) {
        const __mmask8 k_hev =
            highbd_hev_mask_avx512(abs_diff16_avx512(p[1], p[0]), abs_diff16_avx512(q[1], q[0]), thresh);
        __m128i p1p0 = _mm_unpacklo_epi64(p[0], p[1]);
        __m128i q1q0 = _mm_unpacklo_epi64(q[0], q[1]);
        __m128i ps0ps1, qs0qs1;
        highbd_filter4_avx512(p1p0, q1q0, k_hev, k_mask, &qs0qs1, &ps0ps1, t80, bd);
        pq[0] = _mm_unpacklo_epi64(ps0ps1, qs0qs1);
        pq[1] = _mm_unpackhi_epi64(ps0ps1, qs0qs1);
    } else {
        pq[0] = _mm_unpacklo_epi64(p[0], q[0]);
        pq[1] = _mm_unpacklo_epi64(p[1], q[1]);
    }

    if (!k_flat)
        return;

    pq[2] = _mm_unpacklo_epi64(p[2], q[2]);

    const __m128i four = _mm_set1_epi16(4);
    __m128i       sum_lp = _mm_add_epi16(p[0], _mm_add_epi16(p[2], p[1]));
    __m128i       sum_lq = _mm_add_epi16(q[0], _mm_add_epi16(q[2], q[1]));

    if (k_f8_needed) {
        __m128i sum_l = _mm_add_epi16(four, _mm_add_epi16(sum_lp, sum_lq));
        __m128i fp0   = _mm_add_epi16(sum_l, _mm_add_epi16(p[3], p[0]));
        __m128i fq0   = _mm_add_epi16(sum_l, _mm_add_epi16(q[3], q[0]));

        __m128i sum_p3 = _mm_add_epi16(p[3], p[3]);
        __m128i sum_q3 = _mm_add_epi16(q[3], q[3]);
        __m128i sp     = _mm_sub_epi16(sum_l, q[2]);
        __m128i sq     = _mm_sub_epi16(sum_l, p[2]);
        __m128i fp1    = _mm_add_epi16(sp, _mm_add_epi16(sum_p3, p[1]));
        __m128i fq1    = _mm_add_epi16(sq, _mm_add_epi16(sum_q3, q[1]));

        sum_p3      = _mm_add_epi16(sum_p3, p[3]);
        sum_q3      = _mm_add_epi16(sum_q3, q[3]);
        sp          = _mm_sub_epi16(sp, q[1]);
        sq          = _mm_sub_epi16(sq, p[1]);
        __m128i fp2 = _mm_add_epi16(sp, _mm_add_epi16(sum_p3, p[2]));
        __m128i fq2 = _mm_add_epi16(sq, _mm_add_epi16(sum_q3, q[2]));

        pq[0] = _mm_mask_mov_epi16(pq[0], k_flat_dup, _mm_srli_epi16(_mm_unpacklo_epi64(fp0, fq0), 3));
        pq[1] = _mm_mask_mov_epi16(pq[1], k_flat_dup, _mm_srli_epi16(_mm_unpacklo_epi64(fp1, fq1), 3));
        pq[2] = _mm_mask_mov_epi16(pq[2], k_flat_dup, _mm_srli_epi16(_mm_unpacklo_epi64(fp2, fq2), 3));
    }

    if (!k_flat2)
        return;

    pq[3] = _mm_unpacklo_epi64(p[3], q[3]);
    pq[4] = _mm_unpacklo_epi64(p[4], q[4]);
    pq[5] = _mm_unpacklo_epi64(p[5], q[5]);

    const __m128i eight = _mm_set1_epi16(8);
    __m128i       sum_p = _mm_add_epi16(_mm_add_epi16(p[5], _mm_add_epi16(p[4], p[3])), sum_lp);
    __m128i       sum_q = _mm_add_epi16(_mm_add_epi16(q[5], _mm_add_epi16(q[4], q[3])), sum_lq);
    __m128i       sum_a = _mm_add_epi16(eight, _mm_add_epi16(sum_p, sum_q));

    __m128i f2p0 = _mm_add_epi16(sum_a, _mm_add_epi16(_mm_add_epi16(p[6], p[0]), _mm_add_epi16(p[1], q[0])));
    __m128i f2q0 = _mm_add_epi16(sum_a, _mm_add_epi16(_mm_add_epi16(q[6], q[0]), _mm_add_epi16(p[0], q[1])));

    __m128i sum_p6 = _mm_add_epi16(p[6], p[6]);
    __m128i sum_q6 = _mm_add_epi16(q[6], q[6]);
    __m128i sp     = _mm_sub_epi16(sum_a, q[5]);
    __m128i sq     = _mm_sub_epi16(sum_a, p[5]);
    __m128i f2p1   = _mm_add_epi16(sp, _mm_add_epi16(sum_p6, _mm_add_epi16(p[1], _mm_add_epi16(p[2], p[0]))));
    __m128i f2q1   = _mm_add_epi16(sq, _mm_add_epi16(sum_q6, _mm_add_epi16(q[1], _mm_add_epi16(q[0], q[2]))));

    sum_p6       = _mm_add_epi16(sum_p6, p[6]);
    sum_q6       = _mm_add_epi16(sum_q6, q[6]);
    sp           = _mm_sub_epi16(sp, q[4]);
    sq           = _mm_sub_epi16(sq, p[4]);
    __m128i f2p2 = _mm_add_epi16(sp, _mm_add_epi16(sum_p6, _mm_add_epi16(p[2], _mm_add_epi16(p[3], p[1]))));
    __m128i f2q2 = _mm_add_epi16(sq, _mm_add_epi16(sum_q6, _mm_add_epi16(q[2], _mm_add_epi16(q[1], q[3]))));

    sum_p6       = _mm_add_epi16(sum_p6, p[6]);
    sum_q6       = _mm_add_epi16(sum_q6, q[6]);
    sp           = _mm_sub_epi16(sp, q[3]);
    sq           = _mm_sub_epi16(sq, p[3]);
    __m128i f2p3 = _mm_add_epi16(sp, _mm_add_epi16(sum_p6, _mm_add_epi16(p[3], _mm_add_epi16(p[4], p[2]))));
    __m128i f2q3 = _mm_add_epi16(sq, _mm_add_epi16(sum_q6, _mm_add_epi16(q[3], _mm_add_epi16(q[2], q[4]))));

    sum_p6       = _mm_add_epi16(sum_p6, p[6]);
    sum_q6       = _mm_add_epi16(sum_q6, q[6]);
    sp           = _mm_sub_epi16(sp, q[2]);
    sq           = _mm_sub_epi16(sq, p[2]);
    __m128i f2p4 = _mm_add_epi16(sp, _mm_add_epi16(sum_p6, _mm_add_epi16(p[4], _mm_add_epi16(p[5], p[3]))));
    __m128i f2q4 = _mm_add_epi16(sq, _mm_add_epi16(sum_q6, _mm_add_epi16(q[4], _mm_add_epi16(q[3], q[5]))));

    sum_p6       = _mm_add_epi16(sum_p6, p[6]);
    sum_q6       = _mm_add_epi16(sum_q6, q[6]);
    sp           = _mm_sub_epi16(sp, q[1]);
    sq           = _mm_sub_epi16(sq, p[1]);
    __m128i f2p5 = _mm_add_epi16(sp, _mm_add_epi16(sum_p6, _mm_add_epi16(p[5], _mm_add_epi16(p[6], p[4]))));
    __m128i f2q5 = _mm_add_epi16(sq, _mm_add_epi16(sum_q6, _mm_add_epi16(q[5], _mm_add_epi16(q[4], q[6]))));

    pq[0] = _mm_mask_mov_epi16(pq[0], k_flat2_dup, _mm_srli_epi16(_mm_unpacklo_epi64(f2p0, f2q0), 4));
    pq[1] = _mm_mask_mov_epi16(pq[1], k_flat2_dup, _mm_srli_epi16(_mm_unpacklo_epi64(f2p1, f2q1), 4));
    pq[2] = _mm_mask_mov_epi16(pq[2], k_flat2_dup, _mm_srli_epi16(_mm_unpacklo_epi64(f2p2, f2q2), 4));
    pq[3] = _mm_mask_mov_epi16(pq[3], k_flat2_dup, _mm_srli_epi16(_mm_unpacklo_epi64(f2p3, f2q3), 4));
    pq[4] = _mm_mask_mov_epi16(pq[4], k_flat2_dup, _mm_srli_epi16(_mm_unpacklo_epi64(f2p4, f2q4), 4));
    pq[5] = _mm_mask_mov_epi16(pq[5], k_flat2_dup, _mm_srli_epi16(_mm_unpacklo_epi64(f2p5, f2q5), 4));
}

void svt_aom_highbd_lpf_horizontal_14_avx512(uint16_t* s, int32_t pitch, const uint8_t* blt, const uint8_t* lt,
                                             const uint8_t* thr, int32_t bd) {
    __m128i blimit, limit, thresh, t80;
    highbd_get_limit_avx512(blt, lt, thr, bd, &blimit, &limit, &thresh, &t80);

    __m128i p[7], q[7], pq[6];
    for (int32_t i = 0; i < 4; ++i) {
        p[i] = _mm_loadl_epi64((const __m128i*)(s - (i + 1) * pitch));
        q[i] = _mm_loadl_epi64((const __m128i*)(s + i * pitch));
    }

    const __mmask8 k_mask = highbd_filter_mask_14_avx512(p, q, limit, blimit);
    if (!k_mask)
        return;

    const __mmask8 k_flat  = highbd_flat_mask_avx512(p, q, bd, 1, 4) & k_mask;
    __mmask8       k_flat2 = 0;
    if (k_flat) {
        for (int32_t i = 4; i < 7; ++i) {
            p[i] = _mm_loadl_epi64((const __m128i*)(s - (i + 1) * pitch));
            q[i] = _mm_loadl_epi64((const __m128i*)(s + i * pitch));
        }
        k_flat2 = highbd_flat_mask_avx512(p, q, bd, 4, 7) & k_flat;
    }

    highbd_lpf_14_core_avx512(p, q, pq, k_mask, k_flat, k_flat2, thresh, t80, bd);

    const int32_t n_rows = k_flat2 ? 6 : (k_flat ? 3 : 2);
    for (int32_t i = 0; i < n_rows; ++i) {
        _mm_storel_epi64((__m128i*)(s - (i + 1) * pitch), pq[i]);
        _mm_storel_epi64((__m128i*)(s + i * pitch), _mm_srli_si128(pq[i], 8));
    }
}

void svt_aom_highbd_lpf_vertical_14_avx512(uint16_t* s, int32_t pitch, const uint8_t* blt, const uint8_t* lt,
                                           const uint8_t* thr, int32_t bd) {
    __m128i blimit, limit, thresh, t80;
    highbd_get_limit_avx512(blt, lt, thr, bd, &blimit, &limit, &thresh, &t80);

    // Load 4 rows x 16 uint16_t pixels (lo128: s-8..s-1, hi128: s..s+7)
    const __m256i r0 = _mm256_loadu_si256((const __m256i*)((s - 8) + 0 * pitch));
    const __m256i r1 = _mm256_loadu_si256((const __m256i*)((s - 8) + 1 * pitch));
    const __m256i r2 = _mm256_loadu_si256((const __m256i*)((s - 8) + 2 * pitch));
    const __m256i r3 = _mm256_loadu_si256((const __m256i*)((s - 8) + 3 * pitch));

    const __m256i w0 = _mm256_unpacklo_epi16(r0, r1);
    const __m256i w1 = _mm256_unpacklo_epi16(r2, r3);
    const __m256i w2 = _mm256_unpackhi_epi16(r0, r1);
    const __m256i w3 = _mm256_unpackhi_epi16(r2, r3);

    const __m256i ww0 = _mm256_unpacklo_epi32(w0, w1); // L: d0|p6, H: q0|q1
    const __m256i ww1 = _mm256_unpackhi_epi32(w0, w1); // L: p5|p4, H: q2|q3
    const __m256i ww2 = _mm256_unpacklo_epi32(w2, w3); // L: p3|p2, H: q4|q5
    const __m256i ww3 = _mm256_unpackhi_epi32(w2, w3); // L: p1|p0, H: q6|d7

    __m128i p[7], q[7], pq[6];
    const __m128i ww0_l = _mm256_castsi256_si128(ww0);
    const __m128i ww1_l = _mm256_castsi256_si128(ww1);
    const __m128i ww2_l = _mm256_castsi256_si128(ww2);
    const __m128i ww3_l = _mm256_castsi256_si128(ww3);
    const __m128i ww0_h = _mm256_extracti128_si256(ww0, 1);
    const __m128i ww1_h = _mm256_extracti128_si256(ww1, 1);
    const __m128i ww2_h = _mm256_extracti128_si256(ww2, 1);
    const __m128i ww3_h = _mm256_extracti128_si256(ww3, 1);

    p[0] = _mm_srli_si128(ww3_l, 8);
    p[1] = ww3_l;
    p[2] = _mm_srli_si128(ww2_l, 8);
    p[3] = ww2_l;
    q[0] = ww0_h;
    q[1] = _mm_srli_si128(ww0_h, 8);
    q[2] = ww1_h;
    q[3] = _mm_srli_si128(ww1_h, 8);

    const __mmask8 k_mask = highbd_filter_mask_14_avx512(p, q, limit, blimit);
    if (!k_mask)
        return;

    const __mmask8 k_flat  = highbd_flat_mask_avx512(p, q, bd, 1, 4) & k_mask;
    __mmask8       k_flat2 = 0;
    if (k_flat) {
        p[4]    = _mm_srli_si128(ww1_l, 8);
        p[5]    = ww1_l;
        p[6]    = _mm_srli_si128(ww0_l, 8);
        q[4]    = ww2_h;
        q[5]    = _mm_srli_si128(ww2_h, 8);
        q[6]    = ww3_h;
        k_flat2 = highbd_flat_mask_avx512(p, q, bd, 4, 7) & k_flat;
    }

    highbd_lpf_14_core_avx512(p, q, pq, k_mask, k_flat, k_flat2, thresh, t80, bd);

    if (!k_flat) {
        // Only s-2..s+1 changed (4 columns x 4 rows)
        highbd_transpose4x4_store64(pq[1], pq[0], _mm_srli_si128(pq[0], 8), _mm_srli_si128(pq[1], 8), s - 2, pitch);
        return;
    }

    const __m128i d0   = ww0_l;
    const __m128i d7_2 = _mm_srli_si128(ww3_h, 8);
    const __m128i pq3  = k_flat2 ? pq[3] : _mm_unpacklo_epi64(p[3], q[3]);
    const __m128i pq4  = k_flat2 ? pq[4] : _mm_unpacklo_epi64(p[4], q[4]);
    const __m128i pq5  = k_flat2 ? pq[5] : _mm_unpacklo_epi64(p[5], q[5]);

    const __m256i v0 = pack_pair_128(d0, _mm_srli_si128(pq[0], 8));
    const __m256i v1 = pack_pair_128(p[6], _mm_srli_si128(pq[1], 8));
    const __m256i v2 = pack_pair_128(pq5, _mm_srli_si128(pq[2], 8));
    const __m256i v3 = pack_pair_128(pq4, _mm_srli_si128(pq3, 8));
    const __m256i v4 = pack_pair_128(pq3, _mm_srli_si128(pq4, 8));
    const __m256i v5 = pack_pair_128(pq[2], _mm_srli_si128(pq5, 8));
    const __m256i v6 = pack_pair_128(pq[1], q[6]);
    const __m256i v7 = pack_pair_128(pq[0], d7_2);

    const __m256i t0 = _mm256_unpacklo_epi16(v0, v1);
    const __m256i t1 = _mm256_unpacklo_epi16(v2, v3);
    const __m256i t2 = _mm256_unpacklo_epi16(v4, v5);
    const __m256i t3 = _mm256_unpacklo_epi16(v6, v7);

    const __m256i u0 = _mm256_unpacklo_epi32(t0, t1);
    const __m256i u1 = _mm256_unpackhi_epi32(t0, t1);
    const __m256i u2 = _mm256_unpacklo_epi32(t2, t3);
    const __m256i u3 = _mm256_unpackhi_epi32(t2, t3);

    _mm256_storeu_si256((__m256i*)((s - 8) + 0 * pitch), _mm256_unpacklo_epi64(u0, u2));
    _mm256_storeu_si256((__m256i*)((s - 8) + 1 * pitch), _mm256_unpackhi_epi64(u0, u2));
    _mm256_storeu_si256((__m256i*)((s - 8) + 2 * pitch), _mm256_unpacklo_epi64(u1, u3));
    _mm256_storeu_si256((__m256i*)((s - 8) + 3 * pitch), _mm256_unpackhi_epi64(u1, u3));
}

static AOM_FORCE_INLINE int32_t highbd_lpf_6_core_avx512(__m128i p2, __m128i p1, __m128i p0, __m128i q0, __m128i q1,
                                                         __m128i q2, __m128i* p1p0_out, __m128i* q1q0_out,
                                                         const uint8_t* _blimit, const uint8_t* _limit,
                                                         const uint8_t* _thresh, int32_t bd) {
    __m128i blimit, limit, thresh, t80;
    highbd_get_limit_avx512(_blimit, _limit, _thresh, bd, &blimit, &limit, &thresh, &t80);

    const __m128i abs_p0q0 = abs_diff16_avx512(p0, q0);
    const __m128i abs_p1q1 = abs_diff16_avx512(p1, q1);
    const __m128i bl_sum   = _mm_add_epi16(_mm_add_epi16(abs_p0q0, abs_p0q0), _mm_srli_epi16(abs_p1q1, 1));
    __mmask8      k_mask   = _mm_cmple_epu16_mask(bl_sum, blimit) & 0xF;
    if (!k_mask)
        return 0;

    const __m128i abs_p1p0 = abs_diff16_avx512(p1, p0);
    const __m128i abs_q1q0 = abs_diff16_avx512(q1, q0);
    __m128i       max_d    = _mm_max_epu16(abs_p1p0, abs_q1q0);
    max_d                  = _mm_max_epu16(max_d, abs_diff16_avx512(p2, p1));
    max_d                  = _mm_max_epu16(max_d, abs_diff16_avx512(q2, q1));
    k_mask &= _mm_cmple_epu16_mask(max_d, limit);
    if (!k_mask)
        return 0;

    const __m128i max_f    = _mm_max_epu16(_mm_max_epu16(abs_diff16_avx512(p2, p0), abs_diff16_avx512(q2, q0)),
                                           _mm_max_epu16(abs_p1p0, abs_q1q0));
    const __m128i flat_th  = _mm_set1_epi16((int16_t)(1 << (bd - 8)));
    const __mmask8 k_flat  = _mm_cmple_epu16_mask(max_f, flat_th) & k_mask;
    const __mmask8 k_f4    = k_mask & ~k_flat;

    __m128i p1p0_o, q1q0_o;
    if (k_f4) {
        const __mmask8 k_hev = highbd_hev_mask_avx512(abs_p1p0, abs_q1q0, thresh);
        const __m128i  p1p0  = _mm_unpacklo_epi64(p0, p1);
        const __m128i  q1q0  = _mm_unpacklo_epi64(q0, q1);
        highbd_filter4_avx512(p1p0, q1q0, k_hev, k_mask, &q1q0_o, &p1p0_o, t80, bd);
    } else {
        p1p0_o = _mm_unpacklo_epi64(p0, p1);
        q1q0_o = _mm_unpacklo_epi64(q0, q1);
    }

    if (k_flat) {
        const __m128i  four       = _mm_set1_epi16(4);
        const __mmask8 k_flat_dup = (__mmask8)(k_flat | (k_flat << 4));

        __m128i workp_a     = _mm_add_epi16(_mm_add_epi16(p0, p0), _mm_add_epi16(p1, p1));
        workp_a             = _mm_add_epi16(_mm_add_epi16(workp_a, four), p2);
        __m128i workp_shft0 = _mm_add_epi16(workp_a, _mm_add_epi16(_mm_add_epi16(p2, p2), q0));
        workp_a             = _mm_add_epi16(workp_a, _mm_add_epi16(_mm_add_epi16(q0, q0), q1));
        const __m128i fp1p0 = _mm_srli_epi16(_mm_unpacklo_epi64(workp_a, workp_shft0), 3);

        workp_a             = _mm_sub_epi16(_mm_sub_epi16(workp_a, p2), p1);
        workp_shft0         = _mm_add_epi16(workp_a, _mm_add_epi16(q1, q2));
        workp_a             = _mm_sub_epi16(_mm_sub_epi16(workp_shft0, p1), p0);
        const __m128i w1    = _mm_add_epi16(workp_a, _mm_add_epi16(q2, q2));
        const __m128i fq0q1 = _mm_srli_epi16(_mm_unpacklo_epi64(workp_shft0, w1), 3);

        p1p0_o = _mm_mask_mov_epi16(p1p0_o, k_flat_dup, fp1p0);
        q1q0_o = _mm_mask_mov_epi16(q1q0_o, k_flat_dup, fq0q1);
    }

    *p1p0_out = p1p0_o;
    *q1q0_out = q1q0_o;
    return 1;
}

void svt_aom_highbd_lpf_horizontal_6_avx512(uint16_t* s, int32_t p, const uint8_t* _blimit, const uint8_t* _limit,
                                            const uint8_t* _thresh, int32_t bd) {
    const __m128i p2 = _mm_loadl_epi64((const __m128i*)(s - 3 * p));
    const __m128i p1 = _mm_loadl_epi64((const __m128i*)(s - 2 * p));
    const __m128i p0 = _mm_loadl_epi64((const __m128i*)(s - 1 * p));
    const __m128i q0 = _mm_loadl_epi64((const __m128i*)(s + 0 * p));
    const __m128i q1 = _mm_loadl_epi64((const __m128i*)(s + 1 * p));
    const __m128i q2 = _mm_loadl_epi64((const __m128i*)(s + 2 * p));

    __m128i p1p0_out, q1q0_out;
    if (!highbd_lpf_6_core_avx512(p2, p1, p0, q0, q1, q2, &p1p0_out, &q1q0_out, _blimit, _limit, _thresh, bd))
        return;

    _mm_storel_epi64((__m128i*)(s - 2 * p), _mm_srli_si128(p1p0_out, 8));
    _mm_storel_epi64((__m128i*)(s - 1 * p), p1p0_out);
    _mm_storel_epi64((__m128i*)(s + 0 * p), q1q0_out);
    _mm_storel_epi64((__m128i*)(s + 1 * p), _mm_srli_si128(q1q0_out, 8));
}

void svt_aom_highbd_lpf_vertical_6_avx512(uint16_t* s, int32_t p, const uint8_t* blimit, const uint8_t* limit,
                                          const uint8_t* thresh, int32_t bd) {
    const __m128i r0 = _mm_loadu_si128((const __m128i*)((s - 3) + 0 * p));
    const __m128i r1 = _mm_loadu_si128((const __m128i*)((s - 3) + 1 * p));
    const __m128i r2 = _mm_loadu_si128((const __m128i*)((s - 3) + 2 * p));
    const __m128i r3 = _mm_loadu_si128((const __m128i*)((s - 3) + 3 * p));

    const __m128i w0 = _mm_unpacklo_epi16(r0, r1); // 00 10 01 11 02 12 03 13
    const __m128i w1 = _mm_unpacklo_epi16(r2, r3); // 20 30 21 31 22 32 23 33
    const __m128i w2 = _mm_unpackhi_epi16(r0, r1); // 04 14 05 15 ..
    const __m128i w3 = _mm_unpackhi_epi16(r2, r3); // 24 34 25 35 ..

    const __m128i ww0 = _mm_unpacklo_epi32(w0, w1); // p2 | p1
    const __m128i ww1 = _mm_unpackhi_epi32(w0, w1); // p0 | q0
    const __m128i ww2 = _mm_unpacklo_epi32(w2, w3); // q1 | q2

    __m128i p1p0_out, q1q0_out;
    if (!highbd_lpf_6_core_avx512(ww0, _mm_srli_si128(ww0, 8), ww1, _mm_srli_si128(ww1, 8), ww2,
                                  _mm_srli_si128(ww2, 8), &p1p0_out, &q1q0_out, blimit, limit, thresh, bd))
        return;

    // Only p1, p0, q0, q1 (s-2..s+1) are modified.
    highbd_transpose4x4_store64(_mm_srli_si128(p1p0_out, 8), p1p0_out, q1q0_out, _mm_srli_si128(q1q0_out, 8), s - 2, p);
}

#endif // defined(ARCH_X86_64) && EN_AVX512_SUPPORT && CONFIG_ENABLE_HIGH_BIT_DEPTH
