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

#if EN_AVX512_SUPPORT

#include <immintrin.h> /* AVX2 */
#include "synonyms.h"
#include "synonyms_avx2.h"
#include "cabac_context_model.h"
#include "full_loop.h"
#include "aom_dsp_rtcd.h"

static INLINE __m256i txb_init_levels_32_avx512(const TranLow* const coeff) {
    const __m512i idx   = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i c0    = _mm512_loadu_si512((__m512i*)(coeff + 0 * 16));
    const __m512i c1    = _mm512_loadu_si512((__m512i*)(coeff + 1 * 16));
    const __m512i c01   = _mm512_packs_epi32(c0, c1);
    const __m512i abs01 = _mm512_abs_epi16(c01);
    const __m512i abs_8 = _mm512_packs_epi16(abs01, abs01);
    const __m512i res   = _mm512_permutexvar_epi32(idx, abs_8);
    return _mm512_castsi512_si256(res);
}

static INLINE __m512i txb_init_levels_64_avx512(const TranLow* const coeff) {
    const __m512i idx   = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i c0    = _mm512_loadu_si512((__m512i*)(coeff + 0 * 16));
    const __m512i c1    = _mm512_loadu_si512((__m512i*)(coeff + 1 * 16));
    const __m512i c2    = _mm512_loadu_si512((__m512i*)(coeff + 2 * 16));
    const __m512i c3    = _mm512_loadu_si512((__m512i*)(coeff + 3 * 16));
    const __m512i c01   = _mm512_packs_epi32(c0, c1);
    const __m512i c23   = _mm512_packs_epi32(c2, c3);
    const __m512i abs01 = _mm512_abs_epi16(c01);
    const __m512i abs23 = _mm512_abs_epi16(c23);
    const __m512i abs_8 = _mm512_packs_epi16(abs01, abs23);
    return _mm512_permutexvar_epi32(idx, abs_8);
}

void svt_av1_txb_init_levels_avx512(const TranLow* const coeff, const int32_t width, const int32_t height,
                                    uint8_t* const levels) {
    const TranLow* cf = coeff;
    uint8_t*       ls = levels;
    int32_t        i  = height;

    if (width == 4) {
        const __m256i y_zeros = _mm256_setzero_si256();

        do {
            const __m256i c0    = yy_loadu_256(cf);
            const __m256i c1    = yy_loadu_256(cf + 8);
            const __m256i c01   = _mm256_packs_epi32(c0, c1);
            const __m256i abs01 = _mm256_abs_epi16(c01);
            const __m256i abs_8 = _mm256_packs_epi16(abs01, y_zeros);
            const __m256i res_  = _mm256_shuffle_epi32(abs_8, 0xd8);
            const __m256i res   = _mm256_permute4x64_epi64(res_, 0xd8);
            yy_storeu_256(ls, res);
            cf += 4 * 4;
            ls += 4 * 8;
            i -= 4;
        } while (i);
    } else if (width == 8) {
        do {
            const __m256i res  = txb_init_levels_32_avx512(cf);
            const __m128i res0 = _mm256_castsi256_si128(res);
            const __m128i res1 = _mm256_extracti128_si256(res, 1);
            xx_storel_64(ls + 0 * 12 + 0, res0);
            *(int32_t*)(ls + 0 * 12 + 8) = 0;
            _mm_storeh_epi64((__m128i*)(ls + 1 * 12 + 0), res0);
            *(int32_t*)(ls + 1 * 12 + 8) = 0;
            xx_storel_64(ls + 2 * 12 + 0, res1);
            *(int32_t*)(ls + 2 * 12 + 8) = 0;
            _mm_storeh_epi64((__m128i*)(ls + 3 * 12 + 0), res1);
            *(int32_t*)(ls + 3 * 12 + 8) = 0;
            cf += 4 * 8;
            ls += 4 * 12;
            i -= 4;
        } while (i);
    } else if (width == 16) {
        do {
            const __m512i res  = txb_init_levels_64_avx512(cf);
            const __m256i r0   = _mm512_castsi512_si256(res);
            const __m256i r1   = _mm512_extracti64x4_epi64(res, 1);
            const __m128i res0 = _mm256_castsi256_si128(r0);
            const __m128i res1 = _mm256_extracti128_si256(r0, 1);
            const __m128i res2 = _mm256_castsi256_si128(r1);
            const __m128i res3 = _mm256_extracti128_si256(r1, 1);
            xx_storeu_128(ls + 0 * 20, res0);
            *(int32_t*)(ls + 0 * 20 + 16) = 0;
            xx_storeu_128(ls + 1 * 20, res1);
            *(int32_t*)(ls + 1 * 20 + 16) = 0;
            xx_storeu_128(ls + 2 * 20, res2);
            *(int32_t*)(ls + 2 * 20 + 16) = 0;
            xx_storeu_128(ls + 3 * 20, res3);
            *(int32_t*)(ls + 3 * 20 + 16) = 0;
            cf += 4 * 16;
            ls += 4 * 20;
            i -= 4;
        } while (i);
    } else {
        do {
            const __m512i res  = txb_init_levels_64_avx512(cf);
            const __m256i res0 = _mm512_castsi512_si256(res);
            const __m256i res1 = _mm512_extracti64x4_epi64(res, 1);
            yy_storeu_256(ls, res0);
            *(int32_t*)(ls + 32) = 0;
            yy_storeu_256(ls + 36, res1);
            *(int32_t*)(ls + 36 + 32) = 0;
            cf += 2 * 32;
            ls += 2 * 36;
            i -= 2;
        } while (i);
    }
}

DECLARE_ALIGNED(64, static const uint8_t, pos_to_offsets_512[256]) = {
    0,  1,  6,  6,  21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    1,  6,  6,  21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    6,  6,  21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    6,  21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    0,  16, 6,  6,  21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    16, 16, 6,  21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    16, 16, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21};

static INLINE __m512i pack_4x128_512(__m128i a, __m128i b, __m128i c, __m128i d) {
    const __m256i ab = _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
    const __m256i cd = _mm256_inserti128_si256(_mm256_castsi128_si256(c), d, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(ab), cd, 1);
}

static INLINE __m512i pack_2x256_512(__m256i lo, __m256i hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static INLINE __m512i get_coeff_contexts_kernel_avx512(__m512i* const level) {
    const __m512i const_3 = _mm512_set1_epi8(3);
    const __m512i const_4 = _mm512_set1_epi8(4);
    __m512i       count   = _mm512_min_epu8(level[0], const_3);
    count                 = _mm512_add_epi8(count, _mm512_min_epu8(level[1], const_3));
    count                 = _mm512_add_epi8(count, _mm512_min_epu8(level[2], const_3));
    count                 = _mm512_add_epi8(count, _mm512_min_epu8(level[3], const_3));
    count                 = _mm512_add_epi8(count, _mm512_min_epu8(level[4], const_3));
    count                 = _mm512_avg_epu8(count, _mm512_setzero_si512());
    return _mm512_min_epu8(count, const_4);
}

static INLINE __m256i get_coeff_contexts_kernel_256(__m256i* const level) {
    const __m256i const_3 = _mm256_set1_epi8(3);
    const __m256i const_4 = _mm256_set1_epi8(4);
    __m256i       count   = _mm256_min_epu8(level[0], const_3);
    count                 = _mm256_add_epi8(count, _mm256_min_epu8(level[1], const_3));
    count                 = _mm256_add_epi8(count, _mm256_min_epu8(level[2], const_3));
    count                 = _mm256_add_epi8(count, _mm256_min_epu8(level[3], const_3));
    count                 = _mm256_add_epi8(count, _mm256_min_epu8(level[4], const_3));
    count                 = _mm256_avg_epu8(count, _mm256_setzero_si256());
    return _mm256_min_epu8(count, const_4);
}

static INLINE __m256i load_64x4_512(const uint8_t* const src, const int32_t stride) {
    return _mm256_setr_epi64x(*(const uint64_t*)(src + 0 * stride),
                              *(const uint64_t*)(src + 1 * stride),
                              *(const uint64_t*)(src + 2 * stride),
                              *(const uint64_t*)(src + 3 * stride));
}

static INLINE __m512i load_16x4_512(const uint8_t* const src, const int32_t stride) {
    return pack_4x128_512(_mm_loadu_si128((const __m128i*)(src + 0 * stride)),
                          _mm_loadu_si128((const __m128i*)(src + 1 * stride)),
                          _mm_loadu_si128((const __m128i*)(src + 2 * stride)),
                          _mm_loadu_si128((const __m128i*)(src + 3 * stride)));
}

static INLINE __m512i load_32x2_512(const uint8_t* const src, const int32_t stride) {
    return pack_2x256_512(_mm256_loadu_si256((const __m256i*)src),
                          _mm256_loadu_si256((const __m256i*)(src + stride)));
}

static INLINE void get_4_nz_map_contexts_2d_512(const uint8_t* levels, const int32_t height,
                                                const ptrdiff_t* const offsets, int8_t* const coeff_contexts) {
    const int32_t stride  = 4 + TX_PAD_HOR;
    const __m128i large   = _mm_set1_epi8(21);
    const __m128i const_3 = _mm_set1_epi8(3);
    const __m128i const_4 = _mm_set1_epi8(4);
    __m128i       pos_off = (height == 4) ? _mm_setr_epi8(0, 1, 6, 6, 1, 6, 6, 21, 6, 6, 21, 21, 6, 21, 21, 21)
                                          : _mm_setr_epi8(0, 11, 11, 11, 11, 11, 11, 11, 6, 6, 21, 21, 6, 21, 21, 21);
    int8_t*       cc      = coeff_contexts;
    int32_t       row     = height;
    do {
        const __m128i l0 = _mm_setr_epi32(*(const int32_t*)(levels + 1 + 0 * stride),
                                          *(const int32_t*)(levels + 1 + 1 * stride),
                                          *(const int32_t*)(levels + 1 + 2 * stride),
                                          *(const int32_t*)(levels + 1 + 3 * stride));
        const __m128i l1 = _mm_setr_epi32(*(const int32_t*)(levels + 1 * stride),
                                          *(const int32_t*)(levels + 2 * stride),
                                          *(const int32_t*)(levels + 3 * stride),
                                          *(const int32_t*)(levels + 4 * stride));
        const __m128i l2 = _mm_setr_epi32(*(const int32_t*)(levels + offsets[0] + 0 * stride),
                                          *(const int32_t*)(levels + offsets[0] + 1 * stride),
                                          *(const int32_t*)(levels + offsets[0] + 2 * stride),
                                          *(const int32_t*)(levels + offsets[0] + 3 * stride));
        const __m128i l3 = _mm_setr_epi32(*(const int32_t*)(levels + offsets[1] + 0 * stride),
                                          *(const int32_t*)(levels + offsets[1] + 1 * stride),
                                          *(const int32_t*)(levels + offsets[1] + 2 * stride),
                                          *(const int32_t*)(levels + offsets[1] + 3 * stride));
        const __m128i l4 = _mm_setr_epi32(*(const int32_t*)(levels + offsets[2] + 0 * stride),
                                          *(const int32_t*)(levels + offsets[2] + 1 * stride),
                                          *(const int32_t*)(levels + offsets[2] + 2 * stride),
                                          *(const int32_t*)(levels + offsets[2] + 3 * stride));
        __m128i       c  = _mm_min_epu8(l0, const_3);
        c                = _mm_add_epi8(c, _mm_min_epu8(l1, const_3));
        c                = _mm_add_epi8(c, _mm_min_epu8(l2, const_3));
        c                = _mm_add_epi8(c, _mm_min_epu8(l3, const_3));
        c                = _mm_add_epi8(c, _mm_min_epu8(l4, const_3));
        c                = _mm_min_epu8(_mm_avg_epu8(c, _mm_setzero_si128()), const_4);
        _mm_storeu_si128((__m128i*)cc, _mm_add_epi8(c, pos_off));
        pos_off = large;
        levels += 4 * stride;
        cc += 16;
        row -= 4;
    } while (row);
    coeff_contexts[0] = 0;
}

static INLINE void get_8_coeff_contexts_2d_avx512(const uint8_t* levels, const int32_t height,
                                                  const ptrdiff_t* const offsets, int8_t* coeff_contexts) {
    const int32_t stride = 8 + TX_PAD_HOR;
    __m256i       pos_lo;
    const __m256i pos_hi = _mm256_set1_epi8(21);

    if (height == 8) {
        pos_lo = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_setr_epi8(0, 1, 6, 6, 21, 21, 21, 21, 1, 6, 6, 21, 21, 21, 21, 21)),
            _mm_setr_epi8(6, 6, 21, 21, 21, 21, 21, 21, 6, 21, 21, 21, 21, 21, 21, 21),
            1);
    } else if (height < 8) {
        pos_lo = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_setr_epi8(0, 16, 6, 6, 21, 21, 21, 21, 16, 16, 6, 21, 21, 21, 21, 21)),
            _mm_setr_epi8(16, 16, 21, 21, 21, 21, 21, 21, 16, 16, 21, 21, 21, 21, 21, 21),
            1);
    } else {
        pos_lo = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_setr_epi8(0, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11)),
            _mm_setr_epi8(6, 6, 21, 21, 21, 21, 21, 21, 6, 21, 21, 21, 21, 21, 21, 21),
            1);
    }

    int8_t* cc  = coeff_contexts;
    int32_t row = height;
    // Fast single-instruction ZMM path for 8 rows (TX_8X8 / first 8 rows of tall 8xN blocks).
    if (row >= 8) {
        __m512i level[5];
        level[0] = pack_2x256_512(load_64x4_512(levels + 1, stride), load_64x4_512(levels + 1 + 4 * stride, stride));
        level[1] =
            pack_2x256_512(load_64x4_512(levels + stride, stride), load_64x4_512(levels + 5 * stride, stride));
        level[2] = pack_2x256_512(load_64x4_512(levels + offsets[0], stride),
                                  load_64x4_512(levels + offsets[0] + 4 * stride, stride));
        level[3] = pack_2x256_512(load_64x4_512(levels + offsets[1], stride),
                                  load_64x4_512(levels + offsets[1] + 4 * stride, stride));
        level[4] = pack_2x256_512(load_64x4_512(levels + offsets[2], stride),
                                  load_64x4_512(levels + offsets[2] + 4 * stride, stride));
        __m512i count = _mm512_add_epi8(get_coeff_contexts_kernel_avx512(level), pack_2x256_512(pos_lo, pos_hi));
        _mm512_storeu_si512((__m512i*)cc, count);
        levels += 8 * stride;
        cc += 64;
        row -= 8;
        pos_lo = pos_hi;
    }
    while (row >= 4) {
        __m256i level[5];
        level[0] = load_64x4_512(levels + 1, stride);
        level[1] = load_64x4_512(levels + stride, stride);
        level[2] = load_64x4_512(levels + offsets[0], stride);
        level[3] = load_64x4_512(levels + offsets[1], stride);
        level[4] = load_64x4_512(levels + offsets[2], stride);
        _mm256_storeu_si256((__m256i*)cc, _mm256_add_epi8(get_coeff_contexts_kernel_256(level), pos_lo));
        pos_lo = pos_hi;
        levels += 4 * stride;
        cc += 32;
        row -= 4;
    }
    coeff_contexts[0] = 0;
}

static INLINE void get_16_coeff_contexts_2d_avx512(const uint8_t* levels, const int32_t real_width,
                                                   const int32_t real_height, const int32_t width, const int32_t rows,
                                                   const ptrdiff_t* const offsets, int8_t* coeff_contexts) {
    const int32_t stride = width + TX_PAD_HOR;
    int8_t*       cc     = coeff_contexts;
    int32_t       row    = rows;
    __m512i       pos0;
    __m512i       pos1 = _mm512_set1_epi8(21);

    if (real_width == real_height) {
        pos0 = pack_4x128_512(_mm_loadu_si128((const __m128i*)(pos_to_offsets_512 + 0)),
                              _mm_loadu_si128((const __m128i*)(pos_to_offsets_512 + 32)),
                              _mm_loadu_si128((const __m128i*)(pos_to_offsets_512 + 64)),
                              _mm_loadu_si128((const __m128i*)(pos_to_offsets_512 + 96)));
    } else if (real_width > real_height) {
        const __m128i r2 = _mm_loadu_si128((const __m128i*)(pos_to_offsets_512 + 224));
        pos0             = pack_4x128_512(_mm_loadu_si128((const __m128i*)(pos_to_offsets_512 + 160)),
                                          _mm_loadu_si128((const __m128i*)(pos_to_offsets_512 + 192)),
                                          r2,
                                          r2);
        pos1             = pack_4x128_512(r2, r2, r2, r2);
    } else {
        pos0 = pack_4x128_512(_mm_set1_epi8(11),
                              _mm_set1_epi8(11),
                              _mm_loadu_si128((const __m128i*)(pos_to_offsets_512 + 64)),
                              _mm_loadu_si128((const __m128i*)(pos_to_offsets_512 + 96)));
    }

    while (row >= 4) {
        __m512i level[5];
        level[0] = load_16x4_512(levels + 1, stride);
        level[1] = load_16x4_512(levels + stride, stride);
        level[2] = load_16x4_512(levels + offsets[0], stride);
        level[3] = load_16x4_512(levels + offsets[1], stride);
        level[4] = load_16x4_512(levels + offsets[2], stride);
        _mm512_storeu_si512((__m512i*)cc, _mm512_add_epi8(get_coeff_contexts_kernel_avx512(level), pos0));
        pos0 = pos1;
        levels += 4 * stride;
        cc += 64;
        row -= 4;
    }
    if (row > 0) { // tail of 2 rows
        __m256i level[5];
        level[0] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(levels + 1))),
                                           _mm_loadu_si128((const __m128i*)(levels + stride + 1)),
                                           1);
        level[1] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(levels + stride))),
                                           _mm_loadu_si128((const __m128i*)(levels + 2 * stride)),
                                           1);
        level[2] =
            _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(levels + offsets[0]))),
                                    _mm_loadu_si128((const __m128i*)(levels + offsets[0] + stride)),
                                    1);
        level[3] =
            _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(levels + offsets[1]))),
                                    _mm_loadu_si128((const __m128i*)(levels + offsets[1] + stride)),
                                    1);
        level[4] =
            _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(levels + offsets[2]))),
                                    _mm_loadu_si128((const __m128i*)(levels + offsets[2] + stride)),
                                    1);
        _mm256_storeu_si256((__m256i*)cc,
                            _mm256_add_epi8(get_coeff_contexts_kernel_256(level), _mm512_castsi512_si256(pos0)));
    }
    coeff_contexts[0] = 0;
}

static INLINE void get_32n_coeff_contexts_2d_avx512(const uint8_t* levels, const int32_t real_width,
                                                    const int32_t real_height, const int32_t width, const int32_t rows,
                                                    const ptrdiff_t* const offsets, int8_t* coeff_contexts) {
    const int32_t stride = width + TX_PAD_HOR;
    int8_t*       cc     = coeff_contexts;
    int32_t       row    = rows;
    __m256i       pos_to_offset[5];
    __m256i       pos_to_offset_large[3];

    pos_to_offset_large[2] = _mm256_loadu_si256((const __m256i*)(pos_to_offsets_512 + 128));
    if (real_width == real_height) {
        pos_to_offset[0]       = _mm256_loadu_si256((const __m256i*)(pos_to_offsets_512 + 0));
        pos_to_offset[1]       = _mm256_loadu_si256((const __m256i*)(pos_to_offsets_512 + 32));
        pos_to_offset[2]       = _mm256_loadu_si256((const __m256i*)(pos_to_offsets_512 + 64));
        pos_to_offset[3]       = _mm256_loadu_si256((const __m256i*)(pos_to_offsets_512 + 96));
        pos_to_offset[4]       = pos_to_offset_large[0] = pos_to_offset_large[1] = pos_to_offset_large[2];
    } else if (real_width > real_height) {
        pos_to_offset[0]       = _mm256_loadu_si256((const __m256i*)(pos_to_offsets_512 + 160));
        pos_to_offset[1]       = _mm256_loadu_si256((const __m256i*)(pos_to_offsets_512 + 192));
        pos_to_offset[2]       = _mm256_loadu_si256((const __m256i*)(pos_to_offsets_512 + 224));
        pos_to_offset[3]       = pos_to_offset[4] = pos_to_offset[2];
        pos_to_offset_large[0] = pos_to_offset_large[1] = pos_to_offset_large[2];
    } else {
        pos_to_offset[0]       = _mm256_set1_epi8(11);
        pos_to_offset[2]       = _mm256_loadu_si256((const __m256i*)(pos_to_offsets_512 + 64));
        pos_to_offset[3]       = _mm256_loadu_si256((const __m256i*)(pos_to_offsets_512 + 96));
        pos_to_offset[1]       = pos_to_offset_large[0] = pos_to_offset_large[1] = pos_to_offset[0];
        pos_to_offset[4]                                                         = pos_to_offset_large[2];
    }

    if (width == 32) {
        while (row >= 2) {
            __m512i level[5];
            level[0] = load_32x2_512(levels + 1, stride);
            level[1] = load_32x2_512(levels + stride, stride);
            level[2] = load_32x2_512(levels + offsets[0], stride);
            level[3] = load_32x2_512(levels + offsets[1], stride);
            level[4] = load_32x2_512(levels + offsets[2], stride);
            const __m512i pos = pack_2x256_512(pos_to_offset[0], pos_to_offset[1]);
            _mm512_storeu_si512((__m512i*)cc, _mm512_add_epi8(get_coeff_contexts_kernel_avx512(level), pos));
            pos_to_offset[0] = pos_to_offset[2];
            pos_to_offset[1] = pos_to_offset[3];
            pos_to_offset[2] = pos_to_offset[4];
            pos_to_offset[3] = pos_to_offset[4];
            levels += 2 * stride;
            cc += 64;
            row -= 2;
        }
        if (row > 0) {
            __m256i level[5];
            level[0] = _mm256_loadu_si256((const __m256i*)(levels + 1));
            level[1] = _mm256_loadu_si256((const __m256i*)(levels + stride));
            level[2] = _mm256_loadu_si256((const __m256i*)(levels + offsets[0]));
            level[3] = _mm256_loadu_si256((const __m256i*)(levels + offsets[1]));
            level[4] = _mm256_loadu_si256((const __m256i*)(levels + offsets[2]));
            _mm256_storeu_si256((__m256i*)cc, _mm256_add_epi8(get_coeff_contexts_kernel_256(level), pos_to_offset[0]));
        }
    } else {
        do {
            int32_t w = width;
            do {
                __m512i level[5];
                level[0] = _mm512_loadu_si512((const __m512i*)(levels + 1));
                level[1] = _mm512_loadu_si512((const __m512i*)(levels + stride));
                level[2] = _mm512_loadu_si512((const __m512i*)(levels + offsets[0]));
                level[3] = _mm512_loadu_si512((const __m512i*)(levels + offsets[1]));
                level[4] = _mm512_loadu_si512((const __m512i*)(levels + offsets[2]));
                const __m512i pos = pack_2x256_512(pos_to_offset[0], pos_to_offset_large[0]);
                _mm512_storeu_si512((__m512i*)cc, _mm512_add_epi8(get_coeff_contexts_kernel_avx512(level), pos));
                levels += 64;
                cc += 64;
                w -= 64;
                pos_to_offset[0] = pos_to_offset_large[0];
            } while (w);
            pos_to_offset[0]       = pos_to_offset[1];
            pos_to_offset[1]       = pos_to_offset[2];
            pos_to_offset[2]       = pos_to_offset[3];
            pos_to_offset[3]       = pos_to_offset[4];
            pos_to_offset_large[0] = pos_to_offset_large[1];
            pos_to_offset_large[1] = pos_to_offset_large[2];
            levels += TX_PAD_HOR;
        } while (--row);
    }
    coeff_contexts[0] = 0;
}

void svt_av1_get_nz_map_contexts_2d_rows_avx512(const uint8_t* const levels, const TxSize tx_size, const int32_t rows,
                                                int8_t* const coeff_contexts) {
    const int32_t   real_width  = tx_size_wide[tx_size];
    const int32_t   real_height = tx_size_high[tx_size];
    const int32_t   width       = get_txb_wide(tx_size);
    const int32_t   height      = get_txb_high(tx_size);
    const int32_t   stride      = width + TX_PAD_HOR;
    const ptrdiff_t offsets[3]  = {0 * stride + 2, 1 * stride + 1, 2 * stride + 0};
    if (width == 4) {
        get_4_nz_map_contexts_2d_512(levels, height, offsets, coeff_contexts);
    } else if (width == 8) {
        get_8_coeff_contexts_2d_avx512(levels, height, offsets, coeff_contexts);
    } else if (width == 16) {
        get_16_coeff_contexts_2d_avx512(levels, real_width, real_height, width, rows, offsets, coeff_contexts);
    } else {
        get_32n_coeff_contexts_2d_avx512(levels, real_width, real_height, width, rows, offsets, coeff_contexts);
    }
}

void svt_av1_get_nz_map_contexts_avx512(const uint8_t* const levels, const int16_t* const scan, const uint16_t eob,
                                        TxSize tx_size, const TxClass tx_class, int8_t* const coeff_contexts) {
    if (tx_class != TX_CLASS_2D) {
        svt_av1_get_nz_map_contexts_avx2(levels, scan, eob, tx_size, tx_class, coeff_contexts);
        return;
    }
    const int32_t last_idx = eob - 1;
    if (!last_idx) {
        coeff_contexts[0] = 0;
        return;
    }
    const int32_t   real_width  = tx_size_wide[tx_size];
    const int32_t   real_height = tx_size_high[tx_size];
    const int32_t   width       = get_txb_wide(tx_size);
    const int32_t   height      = get_txb_high(tx_size);
    const int32_t   stride      = width + TX_PAD_HOR;
    const ptrdiff_t offsets[3]  = {0 * stride + 2, 1 * stride + 1, 2 * stride + 0};
    if (width == 4) {
        get_4_nz_map_contexts_2d_512(levels, height, offsets, coeff_contexts);
    } else if (width == 8) {
        get_8_coeff_contexts_2d_avx512(levels, height, offsets, coeff_contexts);
    } else if (width == 16) {
        get_16_coeff_contexts_2d_avx512(levels, real_width, real_height, width, height, offsets, coeff_contexts);
    } else {
        get_32n_coeff_contexts_2d_avx512(levels, real_width, real_height, width, height, offsets, coeff_contexts);
    }
    const int32_t bwl = get_txb_bwl(tx_size);
    const int32_t pos = scan[last_idx];
    if (last_idx <= (height << bwl) / 8) {
        coeff_contexts[pos] = 1;
    } else if (last_idx <= (height << bwl) / 4) {
        coeff_contexts[pos] = 2;
    } else {
        coeff_contexts[pos] = 3;
    }
}
#endif // EN_AVX512_SUPPORT
