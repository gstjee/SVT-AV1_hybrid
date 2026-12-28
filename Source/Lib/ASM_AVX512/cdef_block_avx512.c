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
#include <immintrin.h>
#include "common_dsp_rtcd.h"
#include "bitstream_unit.h"
#include "cdef.h"
#include "memory_avx2.h"

static INLINE __m512i loadu_u16_8x4_avx512(const uint16_t* const src, const uint32_t stride) {
    const __m256i s0 = loadu_u16_8x2_avx2(src + 0 * stride, stride);
    const __m256i s1 = loadu_u16_8x2_avx2(src + 2 * stride, stride);
    return _mm512_inserti64x4(_mm512_castsi256_si512(s0), s1, 1);
}

// sign(a-b) * min(abs(a-b), max(0, threshold - (abs(a-b) >> adjdamp)))
static INLINE __m512i constrain16_avx512(const __m512i in0, const __m512i in1, const __m512i threshold,
                                         const __m128i damping) {
    const __m512i diff = _mm512_sub_epi16(in0, in1);
    const __m512i sign = _mm512_srai_epi16(diff, 15);
    const __m512i a    = _mm512_abs_epi16(diff);
    const __m512i l    = _mm512_srl_epi16(a, damping);
    const __m512i s    = _mm512_subs_epu16(threshold, l);
    const __m512i m    = _mm512_min_epi16(a, s);
    const __m512i d    = _mm512_add_epi16(sign, m);
    return _mm512_xor_si512(d, sign);
}

static INLINE __m512i cdef_8xn_16_pri_pair_avx512(const uint16_t* const in, const __m128i damping,
                                                  const int32_t po, const __m512i row, const __m512i strength,
                                                  const __m512i large, const int32_t do_filter, __m512i* const max,
                                                  __m512i* const min, uint8_t subsampling_factor) {
    const __m512i p0 = loadu_u16_8x4_avx512(in + po, subsampling_factor * CDEF_BSTRIDE);
    const __m512i p1 = loadu_u16_8x4_avx512(in - po, subsampling_factor * CDEF_BSTRIDE);

    *max = _mm512_mask_max_epi16(*max, _mm512_cmpneq_epi16_mask(p0, large), p0, *max);
    *max = _mm512_mask_max_epi16(*max, _mm512_cmpneq_epi16_mask(p1, large), p1, *max);
    *min = _mm512_min_epi16(_mm512_min_epi16(*min, p0), p1);

    if (!do_filter)
        return _mm512_setzero_si512();
    return _mm512_add_epi16(constrain16_avx512(p0, row, strength, damping),
                            constrain16_avx512(p1, row, strength, damping));
}

static INLINE __m512i cdef_8xn_16_sec_quad_avx512(const uint16_t* const in, const __m128i damping,
                                                  const int32_t so1, const int32_t so2, const __m512i row,
                                                  const __m512i strength, const __m512i large, const int32_t do_filter,
                                                  __m512i* const max, __m512i* const min, uint8_t subsampling_factor) {
    const __m512i p0 = loadu_u16_8x4_avx512(in + so1, subsampling_factor * CDEF_BSTRIDE);
    const __m512i p1 = loadu_u16_8x4_avx512(in - so1, subsampling_factor * CDEF_BSTRIDE);
    const __m512i p2 = loadu_u16_8x4_avx512(in + so2, subsampling_factor * CDEF_BSTRIDE);
    const __m512i p3 = loadu_u16_8x4_avx512(in - so2, subsampling_factor * CDEF_BSTRIDE);

    *max = _mm512_mask_max_epi16(*max, _mm512_cmpneq_epi16_mask(p0, large), p0, *max);
    *max = _mm512_mask_max_epi16(*max, _mm512_cmpneq_epi16_mask(p1, large), p1, *max);
    *max = _mm512_mask_max_epi16(*max, _mm512_cmpneq_epi16_mask(p2, large), p2, *max);
    *max = _mm512_mask_max_epi16(*max, _mm512_cmpneq_epi16_mask(p3, large), p3, *max);
    *min = _mm512_min_epi16(_mm512_min_epi16(_mm512_min_epi16(*min, p0), p1), _mm512_min_epi16(p2, p3));

    if (!do_filter)
        return _mm512_setzero_si512();
    const __m512i q01 = _mm512_add_epi16(constrain16_avx512(p0, row, strength, damping),
                                         constrain16_avx512(p1, row, strength, damping));
    const __m512i q23 = _mm512_add_epi16(constrain16_avx512(p2, row, strength, damping),
                                         constrain16_avx512(p3, row, strength, damping));
    return _mm512_add_epi16(q01, q23);
}

// subsampling_factor of 1 means no subsampling
// requires height/subsampling_factor >= 4
void svt_cdef_filter_block_8xn_16_avx512(const uint16_t* const in, const int32_t pri_strength,
                                         const int32_t sec_strength, const int32_t dir, int32_t pri_damping,
                                         int32_t sec_damping, const int32_t coeff_shift, uint16_t* const dst,
                                         const int32_t dstride, uint8_t height, uint8_t subsampling_factor) {
    const int32_t po1     = svt_aom_eb_cdef_directions[dir][0];
    const int32_t po2     = svt_aom_eb_cdef_directions[dir][1];
    const int32_t s1o1    = svt_aom_eb_cdef_directions[(dir + 2)][0];
    const int32_t s1o2    = svt_aom_eb_cdef_directions[(dir + 2)][1];
    const int32_t s2o1    = svt_aom_eb_cdef_directions[(dir - 2)][0];
    const int32_t s2o2    = svt_aom_eb_cdef_directions[(dir - 2)][1];
    const int32_t pri_odd = (pri_strength >> coeff_shift) & 1;
    const __m512i large   = _mm512_set1_epi16(CDEF_VERY_LARGE);
    const __m512i pri_str = _mm512_set1_epi16((int16_t)pri_strength);
    const __m512i sec_str = _mm512_set1_epi16((int16_t)sec_strength);

    if (pri_strength) {
        pri_damping = AOMMAX(0, pri_damping - get_msb(pri_strength));
    }
    if (sec_strength) {
        sec_damping = AOMMAX(0, sec_damping - get_msb(sec_strength));
    }

    const __m128i pri_d = _mm_cvtsi32_si128(pri_damping);
    const __m128i sec_d = _mm_cvtsi32_si128(sec_damping);

    for (uint32_t i = 0; i < height; i += (4 * subsampling_factor)) {
        const uint16_t* ip  = in + i * CDEF_BSTRIDE;
        const __m512i   row = loadu_u16_8x4_avx512(ip, subsampling_factor * CDEF_BSTRIDE);
        __m512i         max = row, min = row;
        __m512i         sum = _mm512_setzero_si512();

        // pri_taps is always {4, 2} (pri_odd==0) or {3, 3} (pri_odd==1).
        const __m512i p_near = cdef_8xn_16_pri_pair_avx512(ip, pri_d, po1, row, pri_str, large, pri_strength, &max,
                                                           &min, subsampling_factor);
        const __m512i p_far  = cdef_8xn_16_pri_pair_avx512(ip, pri_d, po2, row, pri_str, large, pri_strength, &max,
                                                           &min, subsampling_factor);
        if (pri_strength) {
            if (pri_odd) {
                const __m512i pa = _mm512_add_epi16(p_near, p_far);
                sum              = _mm512_add_epi16(pa, _mm512_slli_epi16(pa, 1));
            } else {
                sum = _mm512_slli_epi16(_mm512_add_epi16(_mm512_slli_epi16(p_near, 1), p_far), 1);
            }
        }

        // sec_taps is always {2, 1}.
        const __m512i s_near = cdef_8xn_16_sec_quad_avx512(ip, sec_d, s1o1, s2o1, row, sec_str, large, sec_strength,
                                                           &max, &min, subsampling_factor);
        const __m512i s_far  = cdef_8xn_16_sec_quad_avx512(ip, sec_d, s1o2, s2o2, row, sec_str, large, sec_strength,
                                                           &max, &min, subsampling_factor);
        if (sec_strength) {
            sum = _mm512_add_epi16(sum, _mm512_add_epi16(_mm512_slli_epi16(s_near, 1), s_far));
        }

        // res = clamp(row + ((sum - (sum < 0) + 8) >> 4), min, max)
        const __mmask32 neg = _mm512_movepi16_mask(sum);
        sum                 = _mm512_mask_add_epi16(sum, neg, sum, _mm512_set1_epi16(-1));
        __m512i res         = _mm512_add_epi16(row, _mm512_srai_epi16(_mm512_add_epi16(sum, _mm512_set1_epi16(8)), 4));
        res                 = _mm512_min_epi16(_mm512_max_epi16(res, min), max);

        _mm_storeu_si128((__m128i*)&dst[i * dstride], _mm512_castsi512_si128(res));
        _mm_storeu_si128((__m128i*)&dst[(i + 1 * subsampling_factor) * dstride], _mm512_extracti32x4_epi32(res, 1));
        _mm_storeu_si128((__m128i*)&dst[(i + 2 * subsampling_factor) * dstride], _mm512_extracti32x4_epi32(res, 2));
        _mm_storeu_si128((__m128i*)&dst[(i + 3 * subsampling_factor) * dstride], _mm512_extracti32x4_epi32(res, 3));
    }
}

static INLINE __m512i loadu_u16_4x8_avx512(const uint16_t* const src) {
    return _mm512_set_epi64(*(const int64_t*)(src + 7 * CDEF_BSTRIDE),
                            *(const int64_t*)(src + 6 * CDEF_BSTRIDE),
                            *(const int64_t*)(src + 5 * CDEF_BSTRIDE),
                            *(const int64_t*)(src + 4 * CDEF_BSTRIDE),
                            *(const int64_t*)(src + 3 * CDEF_BSTRIDE),
                            *(const int64_t*)(src + 2 * CDEF_BSTRIDE),
                            *(const int64_t*)(src + 1 * CDEF_BSTRIDE),
                            *(const int64_t*)(src + 0 * CDEF_BSTRIDE));
}

// Single-pass 512-bit ZMM kernel for 4x8 16-bit CDEF blocks (subsampling_factor == 1).
void svt_cdef_filter_block_4x8_16_avx512(uint16_t* dst, int32_t dstride, const uint16_t* in, int32_t pri_strength,
                                         int32_t sec_strength, int32_t dir, int32_t pri_damping, int32_t sec_damping,
                                         int32_t coeff_shift) {
    const int32_t  po1          = svt_aom_eb_cdef_directions[dir][0];
    const int32_t  po2          = svt_aom_eb_cdef_directions[dir][1];
    const int32_t  s1o1         = svt_aom_eb_cdef_directions[(dir + 2)][0];
    const int32_t  s1o2         = svt_aom_eb_cdef_directions[(dir + 2)][1];
    const int32_t  s2o1         = svt_aom_eb_cdef_directions[(dir - 2)][0];
    const int32_t  s2o2         = svt_aom_eb_cdef_directions[(dir - 2)][1];
    const int32_t* pri_taps     = svt_aom_eb_cdef_pri_taps[(pri_strength >> coeff_shift) & 1];
    const int32_t* sec_taps     = svt_aom_eb_cdef_sec_taps[(pri_strength >> coeff_shift) & 1];
    const __m512i  large        = _mm512_set1_epi16(CDEF_VERY_LARGE);
    const __m512i  pri_str_v    = _mm512_set1_epi16((int16_t)pri_strength);
    const __m512i  sec_str_v    = _mm512_set1_epi16((int16_t)sec_strength);
    const __m512i  zero         = _mm512_setzero_si512();

    if (pri_strength) {
        pri_damping = AOMMAX(0, pri_damping - get_msb(pri_strength));
    }
    if (sec_strength) {
        sec_damping = AOMMAX(0, sec_damping - get_msb(sec_strength));
    }
    const __m128i pri_d = _mm_cvtsi32_si128(pri_damping);
    const __m128i sec_d = _mm_cvtsi32_si128(sec_damping);

    const __m512i row = loadu_u16_4x8_avx512(in);
    __m512i       max = row, min = row, sum = zero;

#define CDEF4X8_PRI(OFF, TAP)                                                                 \
    do {                                                                                      \
        const __m512i p0 = loadu_u16_4x8_avx512(in + (OFF));                                  \
        const __m512i p1 = loadu_u16_4x8_avx512(in - (OFF));                                  \
        max              = _mm512_mask_max_epi16(max, _mm512_cmpneq_epi16_mask(p0, large), p0, max); \
        max              = _mm512_mask_max_epi16(max, _mm512_cmpneq_epi16_mask(p1, large), p1, max); \
        min              = _mm512_min_epi16(_mm512_min_epi16(min, p0), p1);                   \
        const __m512i q0 = constrain16_avx512(p0, row, pri_str_v, pri_d);                     \
        const __m512i q1 = constrain16_avx512(p1, row, pri_str_v, pri_d);                     \
        sum = _mm512_add_epi16(sum, _mm512_mullo_epi16(_mm512_set1_epi16((int16_t)(TAP)), _mm512_add_epi16(q0, q1))); \
    } while (0)

#define CDEF4X8_SEC(O1, O2, TAP)                                                              \
    do {                                                                                      \
        const __m512i p0 = loadu_u16_4x8_avx512(in + (O1));                                   \
        const __m512i p1 = loadu_u16_4x8_avx512(in - (O1));                                   \
        const __m512i p2 = loadu_u16_4x8_avx512(in + (O2));                                   \
        const __m512i p3 = loadu_u16_4x8_avx512(in - (O2));                                   \
        max              = _mm512_mask_max_epi16(max, _mm512_cmpneq_epi16_mask(p0, large), p0, max); \
        max              = _mm512_mask_max_epi16(max, _mm512_cmpneq_epi16_mask(p1, large), p1, max); \
        max              = _mm512_mask_max_epi16(max, _mm512_cmpneq_epi16_mask(p2, large), p2, max); \
        max              = _mm512_mask_max_epi16(max, _mm512_cmpneq_epi16_mask(p3, large), p3, max); \
        min              = _mm512_min_epi16(_mm512_min_epi16(_mm512_min_epi16(min, p0), p1), _mm512_min_epi16(p2, p3)); \
        const __m512i q0 = constrain16_avx512(p0, row, sec_str_v, sec_d);                     \
        const __m512i q1 = constrain16_avx512(p1, row, sec_str_v, sec_d);                     \
        const __m512i q2 = constrain16_avx512(p2, row, sec_str_v, sec_d);                     \
        const __m512i q3 = constrain16_avx512(p3, row, sec_str_v, sec_d);                     \
        sum = _mm512_add_epi16(sum, _mm512_mullo_epi16(_mm512_set1_epi16((int16_t)(TAP)),     \
                                                       _mm512_add_epi16(_mm512_add_epi16(q0, q1), _mm512_add_epi16(q2, q3)))); \
    } while (0)

    CDEF4X8_PRI(po1, pri_taps[0]);
    CDEF4X8_PRI(po2, pri_taps[1]);
    CDEF4X8_SEC(s1o1, s2o1, sec_taps[0]);
    CDEF4X8_SEC(s1o2, s2o2, sec_taps[1]);

#undef CDEF4X8_PRI
#undef CDEF4X8_SEC

    const __mmask32 mask = _mm512_cmpgt_epi16_mask(zero, sum);
    sum                  = _mm512_mask_add_epi16(sum, mask, sum, _mm512_set1_epi16(-1));
    __m512i res          = _mm512_add_epi16(row, _mm512_srai_epi16(_mm512_add_epi16(sum, _mm512_set1_epi16(8)), 4));
    res                  = _mm512_min_epi16(_mm512_max_epi16(res, min), max);

    const __m256i lo = _mm512_castsi512_si256(res);
    const __m256i hi = _mm512_extracti64x4_epi64(res, 1);
    *(uint64_t*)(dst + 0 * dstride) = (uint64_t)_mm256_extract_epi64(lo, 0);
    *(uint64_t*)(dst + 1 * dstride) = (uint64_t)_mm256_extract_epi64(lo, 1);
    *(uint64_t*)(dst + 2 * dstride) = (uint64_t)_mm256_extract_epi64(lo, 2);
    *(uint64_t*)(dst + 3 * dstride) = (uint64_t)_mm256_extract_epi64(lo, 3);
    *(uint64_t*)(dst + 4 * dstride) = (uint64_t)_mm256_extract_epi64(hi, 0);
    *(uint64_t*)(dst + 5 * dstride) = (uint64_t)_mm256_extract_epi64(hi, 1);
    *(uint64_t*)(dst + 6 * dstride) = (uint64_t)_mm256_extract_epi64(hi, 2);
    *(uint64_t*)(dst + 7 * dstride) = (uint64_t)_mm256_extract_epi64(hi, 3);
}

static INLINE __m256i loadu_u16_4x4_avx512vl(const uint16_t* const src, const int32_t stride) {
    return _mm256_set_epi64x(*(const int64_t*)(src + 3 * stride),
                             *(const int64_t*)(src + 2 * stride),
                             *(const int64_t*)(src + 1 * stride),
                             *(const int64_t*)(src + 0 * stride));
}

static INLINE __m256i constrain16_avx512vl(const __m256i in0, const __m256i in1, const __m256i threshold,
                                           const __m128i damping) {
    const __m256i diff = _mm256_sub_epi16(in0, in1);
    const __m256i sign = _mm256_srai_epi16(diff, 15);
    const __m256i a    = _mm256_abs_epi16(diff);
    const __m256i l    = _mm256_srl_epi16(a, damping);
    const __m256i s    = _mm256_subs_epu16(threshold, l);
    const __m256i m    = _mm256_min_epi16(a, s);
    return _mm256_xor_si256(_mm256_add_epi16(sign, m), sign);
}

// Single-pass 256-bit AVX-512VL kernel for 4x4 (and 4x8 subsampling_factor=2) 16-bit CDEF blocks.
void svt_cdef_filter_block_4xn_16_avx512vl(uint16_t* dst, int32_t dstride, const uint16_t* in, int32_t pri_strength,
                                           int32_t sec_strength, int32_t dir, int32_t pri_damping, int32_t sec_damping,
                                           int32_t coeff_shift, uint8_t height, uint8_t subsampling_factor) {
    const int32_t po1       = svt_aom_eb_cdef_directions[dir][0];
    const int32_t po2       = svt_aom_eb_cdef_directions[dir][1];
    const int32_t s1o1      = svt_aom_eb_cdef_directions[(dir + 2)][0];
    const int32_t s1o2      = svt_aom_eb_cdef_directions[(dir + 2)][1];
    const int32_t s2o1      = svt_aom_eb_cdef_directions[(dir - 2)][0];
    const int32_t s2o2      = svt_aom_eb_cdef_directions[(dir - 2)][1];
    const int32_t pri_odd   = (pri_strength >> coeff_shift) & 1;
    const __m256i large     = _mm256_set1_epi16(CDEF_VERY_LARGE);
    const __m256i pri_str_v = _mm256_set1_epi16((int16_t)pri_strength);
    const __m256i sec_str_v = _mm256_set1_epi16((int16_t)sec_strength);
    const int32_t istride   = (int32_t)subsampling_factor * CDEF_BSTRIDE;

    if (pri_strength) {
        pri_damping = AOMMAX(0, pri_damping - get_msb(pri_strength));
    }
    if (sec_strength) {
        sec_damping = AOMMAX(0, sec_damping - get_msb(sec_strength));
    }
    const __m128i pri_d = _mm_cvtsi32_si128(pri_damping);
    const __m128i sec_d = _mm_cvtsi32_si128(sec_damping);

    for (uint32_t i = 0; i < height; i += (4u * subsampling_factor)) {
        const uint16_t* ip  = in + i * CDEF_BSTRIDE;
        const __m256i   row = loadu_u16_4x4_avx512vl(ip, istride);
        __m256i         max = row, min = row;
        __m256i         sum = _mm256_setzero_si256();

#define CDEF4X4_PRI_PAIR(OFF, OUT)                                                                   \
    do {                                                                                             \
        const __m256i p0 = loadu_u16_4x4_avx512vl(ip + (OFF), istride);                              \
        const __m256i p1 = loadu_u16_4x4_avx512vl(ip - (OFF), istride);                              \
        max              = _mm256_mask_max_epi16(max, _mm256_cmpneq_epi16_mask(p0, large), p0, max); \
        max              = _mm256_mask_max_epi16(max, _mm256_cmpneq_epi16_mask(p1, large), p1, max); \
        min              = _mm256_min_epi16(_mm256_min_epi16(min, p0), p1);                          \
        if (pri_strength) {                                                                          \
            (OUT) = _mm256_add_epi16(constrain16_avx512vl(p0, row, pri_str_v, pri_d),                \
                                     constrain16_avx512vl(p1, row, pri_str_v, pri_d));               \
        }                                                                                            \
    } while (0)

#define CDEF4X4_SEC_QUAD(O1, O2, OUT)                                                                \
    do {                                                                                             \
        const __m256i p0 = loadu_u16_4x4_avx512vl(ip + (O1), istride);                               \
        const __m256i p1 = loadu_u16_4x4_avx512vl(ip - (O1), istride);                               \
        const __m256i p2 = loadu_u16_4x4_avx512vl(ip + (O2), istride);                               \
        const __m256i p3 = loadu_u16_4x4_avx512vl(ip - (O2), istride);                               \
        max              = _mm256_mask_max_epi16(max, _mm256_cmpneq_epi16_mask(p0, large), p0, max); \
        max              = _mm256_mask_max_epi16(max, _mm256_cmpneq_epi16_mask(p1, large), p1, max); \
        max              = _mm256_mask_max_epi16(max, _mm256_cmpneq_epi16_mask(p2, large), p2, max); \
        max              = _mm256_mask_max_epi16(max, _mm256_cmpneq_epi16_mask(p3, large), p3, max); \
        min              = _mm256_min_epi16(_mm256_min_epi16(_mm256_min_epi16(min, p0), p1),         \
                                            _mm256_min_epi16(p2, p3));                               \
        if (sec_strength) {                                                                          \
            (OUT) = _mm256_add_epi16(                                                                \
                _mm256_add_epi16(constrain16_avx512vl(p0, row, sec_str_v, sec_d),                    \
                                 constrain16_avx512vl(p1, row, sec_str_v, sec_d)),                   \
                _mm256_add_epi16(constrain16_avx512vl(p2, row, sec_str_v, sec_d),                    \
                                 constrain16_avx512vl(p3, row, sec_str_v, sec_d)));                  \
        }                                                                                            \
    } while (0)

        __m256i p_near = sum, p_far = sum, s_near = sum, s_far = sum;
        CDEF4X4_PRI_PAIR(po1, p_near);
        CDEF4X4_PRI_PAIR(po2, p_far);
        if (pri_strength) {
            if (pri_odd) {
                const __m256i pa = _mm256_add_epi16(p_near, p_far);
                sum              = _mm256_add_epi16(pa, _mm256_slli_epi16(pa, 1));
            } else {
                sum = _mm256_slli_epi16(_mm256_add_epi16(_mm256_slli_epi16(p_near, 1), p_far), 1);
            }
        }
        CDEF4X4_SEC_QUAD(s1o1, s2o1, s_near);
        CDEF4X4_SEC_QUAD(s1o2, s2o2, s_far);
        if (sec_strength) {
            sum = _mm256_add_epi16(sum, _mm256_add_epi16(_mm256_slli_epi16(s_near, 1), s_far));
        }

#undef CDEF4X4_PRI_PAIR
#undef CDEF4X4_SEC_QUAD

        const __mmask16 neg = _mm256_movepi16_mask(sum);
        sum                 = _mm256_mask_add_epi16(sum, neg, sum, _mm256_set1_epi16(-1));
        __m256i res         = _mm256_add_epi16(row, _mm256_srai_epi16(_mm256_add_epi16(sum, _mm256_set1_epi16(8)), 4));
        res                 = _mm256_min_epi16(_mm256_max_epi16(res, min), max);

        *(uint64_t*)(dst + (i + 0u * subsampling_factor) * dstride) = (uint64_t)_mm256_extract_epi64(res, 0);
        *(uint64_t*)(dst + (i + 1u * subsampling_factor) * dstride) = (uint64_t)_mm256_extract_epi64(res, 1);
        *(uint64_t*)(dst + (i + 2u * subsampling_factor) * dstride) = (uint64_t)_mm256_extract_epi64(res, 2);
        *(uint64_t*)(dst + (i + 3u * subsampling_factor) * dstride) = (uint64_t)_mm256_extract_epi64(res, 3);
    }
}
#endif // EN_AVX512_SUPPORT
