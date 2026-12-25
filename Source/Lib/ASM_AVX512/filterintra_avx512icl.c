/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
 */

#include <immintrin.h>
#include <string.h>
#include "common_dsp_rtcd.h"
#include "common_utils.h"

#define FILTER_INTRA_SCALE_BITS 4

// Pre-split tap tables matching eb_av1_filter_intra_taps[mode][k][0..7]:
//   [0] = k=0..3 taps 0..3 (multiplied by [p0, p1, p2, p3])
//   [1] = k=0..3 taps 4..7 (multiplied by [p4, p5, p6,  0])
//   [2] = k=4..7 taps 0..3
//   [3] = k=4..7 taps 4..7
DECLARE_ALIGNED(16, static const int8_t, fi_taps[FILTER_INTRA_MODES][4][16]) = {
    {
        {-6, 10, 0, 0, -5, 2, 10, 0, -3, 1, 1, 10, -3, 1, 1, 2},
        {0, 12, 0, 0, 0, 9, 0, 0, 0, 7, 0, 0, 10, 5, 0, 0},
        {-4, 6, 0, 0, -3, 2, 6, 0, -3, 2, 2, 6, -3, 1, 2, 2},
        {0, 2, 12, 0, 0, 2, 9, 0, 0, 2, 7, 0, 6, 3, 5, 0},
    },
    {
        {-10, 16, 0, 0, -6, 0, 16, 0, -4, 0, 0, 16, -2, 0, 0, 0},
        {0, 10, 0, 0, 0, 6, 0, 0, 0, 4, 0, 0, 16, 2, 0, 0},
        {-10, 16, 0, 0, -6, 0, 16, 0, -4, 0, 0, 16, -2, 0, 0, 0},
        {0, 0, 10, 0, 0, 0, 6, 0, 0, 0, 4, 0, 16, 0, 2, 0},
    },
    {
        {-8, 8, 0, 0, -8, 0, 8, 0, -8, 0, 0, 8, -8, 0, 0, 0},
        {0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 8, 16, 0, 0},
        {-4, 4, 0, 0, -4, 0, 4, 0, -4, 0, 0, 4, -4, 0, 0, 0},
        {0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 4, 0, 16, 0},
    },
    {
        {-2, 8, 0, 0, -1, 3, 8, 0, -1, 2, 3, 8, 0, 1, 2, 3},
        {0, 10, 0, 0, 0, 6, 0, 0, 0, 4, 0, 0, 8, 2, 0, 0},
        {-1, 4, 0, 0, -1, 3, 4, 0, -1, 2, 3, 4, -1, 2, 2, 3},
        {0, 3, 10, 0, 0, 4, 6, 0, 0, 4, 4, 0, 4, 3, 3, 0},
    },
    {
        {-12, 14, 0, 0, -10, 0, 14, 0, -9, 0, 0, 14, -8, 0, 0, 0},
        {0, 14, 0, 0, 0, 12, 0, 0, 0, 11, 0, 0, 14, 10, 0, 0},
        {-10, 12, 0, 0, -9, 1, 12, 0, -8, 0, 0, 12, -7, 0, 0, 1},
        {0, 0, 14, 0, 0, 0, 12, 0, 0, 1, 11, 0, 12, 1, 9, 0},
    },
};

static INLINE void filter_intra_4x2_vnni(uint8_t* dst0, uint8_t* dst1, uint32_t p0123, uint32_t p4, __m128i* p_left,
                                         const __m128i f0_lo, const __m128i f0_hi, const __m128i f1_lo,
                                         const __m128i f1_hi, const __m128i bias, const __m128i left_shuf) {
    const __m128i v0123 = _mm_set1_epi32((int32_t)p0123);
    const __m128i v4567 = _mm_or_si128(_mm_set1_epi32((int32_t)p4), *p_left);
    __m128i       acc0  = _mm_dpbusd_epi32(bias, v0123, f0_lo);
    __m128i       acc1  = _mm_dpbusd_epi32(bias, v0123, f1_lo);
    acc0                = _mm_dpbusd_epi32(acc0, v4567, f0_hi);
    acc1                = _mm_dpbusd_epi32(acc1, v4567, f1_hi);
    acc0                = _mm_srai_epi32(acc0, FILTER_INTRA_SCALE_BITS);
    acc1                = _mm_srai_epi32(acc1, FILTER_INTRA_SCALE_BITS);
    const __m128i u16   = _mm_packus_epi32(acc0, acc1);
    const __m128i u8    = _mm_packus_epi16(u16, u16);
    const uint32_t out0 = (uint32_t)_mm_cvtsi128_si32(u8);
    const uint32_t out1 = (uint32_t)_mm_extract_epi32(u8, 1);
    memcpy(dst0, &out0, 4);
    memcpy(dst1, &out1, 4);
    *p_left = _mm_shuffle_epi8(u8, left_shuf);
}

void svt_av1_filter_intra_predictor_avx512vnni(uint8_t* dst, ptrdiff_t stride, TxSize tx_size, const uint8_t* above,
                                               const uint8_t* left, int32_t mode) {
    const int bw = tx_size_wide[tx_size];
    const int bh = tx_size_high[tx_size];

    assert(bw <= 32 && bh <= 32);

    const __m128i f0_lo     = _mm_load_si128((const __m128i*)fi_taps[mode][0]);
    const __m128i f0_hi     = _mm_load_si128((const __m128i*)fi_taps[mode][1]);
    const __m128i f1_lo     = _mm_load_si128((const __m128i*)fi_taps[mode][2]);
    const __m128i f1_hi     = _mm_load_si128((const __m128i*)fi_taps[mode][3]);
    const __m128i bias      = _mm_set1_epi32(1 << (FILTER_INTRA_SCALE_BITS - 1));
    const __m128i left_shuf = _mm_setr_epi8(-1, 3, 7, -1, -1, 3, 7, -1, -1, 3, 7, -1, -1, 3, 7, -1);

    // Row pair r = 0 reads above[-1 .. bw-1] directly (no stack buffer, no memcpy, no copy-out).
    {
        const uint32_t l56    = ((uint32_t)left[0] << 8) | ((uint32_t)left[1] << 16);
        __m128i        p_left = _mm_set1_epi32((int32_t)l56);
        for (int c = 0; c < bw; c += 4) {
            uint32_t p0123;
            memcpy(&p0123, above + c - 1, 4);
            filter_intra_4x2_vnni(
                dst + c, dst + stride + c, p0123, above[c + 3], &p_left, f0_lo, f0_hi, f1_lo, f1_hi, bias, left_shuf);
        }
    }

    // Subsequent row pairs read row r - 1 straight from dst - stride (except p0 at c == 0 from left[r - 1]).
    for (int r = 2; r < bh; r += 2) {
        uint8_t*       row0 = dst + (ptrdiff_t)r * stride;
        uint8_t*       row1 = row0 + stride;
        const uint8_t* prev = row0 - stride;
        const uint32_t l56  = ((uint32_t)left[r] << 8) | ((uint32_t)left[r + 1] << 16);
        __m128i        p_left = _mm_set1_epi32((int32_t)l56);

        uint32_t p1234;
        memcpy(&p1234, prev, 4);
        const uint32_t p0123_0 = (uint32_t)left[r - 1] | (p1234 << 8);
        filter_intra_4x2_vnni(
            row0, row1, p0123_0, prev[3], &p_left, f0_lo, f0_hi, f1_lo, f1_hi, bias, left_shuf);

        for (int c = 4; c < bw; c += 4) {
            uint32_t p0123;
            memcpy(&p0123, prev + c - 1, 4);
            filter_intra_4x2_vnni(
                row0 + c, row1 + c, p0123, prev[c + 3], &p_left, f0_lo, f0_hi, f1_lo, f1_hi, bias, left_shuf);
        }
    }
}
