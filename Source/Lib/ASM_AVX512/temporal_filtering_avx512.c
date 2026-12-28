/*
 * Copyright (c) 2019, Alliance for Open Media. All rights reserved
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

#include <assert.h>
#include <immintrin.h>

#include "temporal_filtering.h"
#include "utility.h"

static const uint32_t sqrt_array_fp16_512[16] = {
    0,      65536,  92681,  113511, 131072, 146542, 160529, 173391,
    185363, 196608, 207243, 217358, 227023, 236293, 245213, 253819};

static INLINE uint32_t sqrt_fast_512(uint32_t x) {
    if (x > 15) {
        const int log2_half = svt_log2f(x) >> 1;
        const int mul2      = log2_half << 1;
        const int base      = x >> (mul2 - 2);
        assert(base < 16);
        return sqrt_array_fp16_512[base] >> (17 - log2_half);
    }
    return sqrt_array_fp16_512[x] >> 16;
}

static const int32_t expf_tab_fp16_512[] = {
    65536, 61565, 57835, 54331, 51039, 47947, 45042, 42313, 39749, 37341, 35078, 32953, 30957, 29081, 27319,
    25664, 24109, 22648, 21276, 19987, 18776, 17638, 16570, 15566, 14623, 13737, 12904, 12122, 11388, 10698,
    10050, 9441,  8869,  8331,  7827,  7352,  6907,  6488,  6095,  5726,  5379,  5053,  4747,  4459,  4189,
    3935,  3697,  3473,  3262,  3065,  2879,  2704,  2541,  2387,  2242,  2106,  1979,  1859,  1746,  1640,
    1541,  1447,  1360,  1277,  1200,  1127,  1059,  995,   934,   878,   824,   774,   728,   683,   642,
    603,   566,   532,   500,   470,   441,   414,   389,   366,   343,   323,   303,   285,   267,   251,
    236,   222,   208,   195,   184,   172,   162,   152,   143,   134,   126,   118,   111,   104,   98,
    92,    86,    81,    76,    72,    67,    63,    59,    56,    52,    49,    46,    43,    41,    38,
    36,    34,    31,    30,    28,    26,    24,    23,    21};

static INLINE uint32_t hsum_epi32_256(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s         = _mm_hadd_epi32(s, s);
    s         = _mm_hadd_epi32(s, s);
    return (uint32_t)_mm_cvtsi128_si32(s);
}

// Computes squared errors for two adjacent 16x16 quadrants simultaneously (32 bytes/row in one ZMM).
static INLINE void sq_err_2x16xh_avx512(const uint8_t* s, int s_stride, const uint8_t* p, int p_stride,
                                        unsigned int h, uint32_t out[2]) {
    __m512i sum = _mm512_setzero_si512();
    for (unsigned int i = 0; i < h; i++) {
        const __m512i s16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(s + i * s_stride)));
        const __m512i p16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(p + i * p_stride)));
        const __m512i dif = _mm512_sub_epi16(s16, p16);
        sum               = _mm512_add_epi32(sum, _mm512_madd_epi16(dif, dif));
    }
    out[0] = hsum_epi32_256(_mm512_castsi512_si256(sum));
    out[1] = hsum_epi32_256(_mm512_extracti64x4_epi64(sum, 1));
}

// Computes squared errors for two adjacent 8xh quadrants simultaneously (16 bytes/row in one YMM).
static INLINE void sq_err_2x8xh_avx512(const uint8_t* s, int s_stride, const uint8_t* p, int p_stride,
                                       unsigned int h, uint32_t out[2]) {
    __m256i sum = _mm256_setzero_si256();
    for (unsigned int i = 0; i < h; i++) {
        const __m256i s16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(s + i * s_stride)));
        const __m256i p16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p + i * p_stride)));
        const __m256i dif = _mm256_sub_epi16(s16, p16);
        sum               = _mm256_add_epi32(sum, _mm256_madd_epi16(dif, dif));
    }
    sum    = _mm256_hadd_epi32(sum, sum);
    sum    = _mm256_hadd_epi32(sum, sum);
    out[0] = (uint32_t)_mm256_extract_epi32(sum, 0);
    out[1] = (uint32_t)_mm256_extract_epi32(sum, 4);
}

static void svt_av1_apply_temporal_filter_planewise_medium_partial_avx512(
    MeContext* me_ctx, const uint8_t* y_src, int y_src_stride, const uint8_t* y_pre, int y_pre_stride,
    unsigned int block_width, unsigned int block_height, uint32_t* y_accum, uint16_t* y_count, uint32_t tf_decay_factor,
    uint32_t luma_window_error_quad_fp8[4], int is_chroma) {
    const int32_t  idx_32x32               = me_ctx->tf_block_col + me_ctx->tf_block_row * 2;
    const uint32_t distance_threshold_fp16 = AOMMAX((me_ctx->tf_mv_dist_th << 16) / 10, 1 << 16);

    uint32_t  d_factor_fp8[4];
    uint32_t  block_error_fp8[4];
    uint32_t  chroma_window_error_quad_fp8[4];
    uint32_t* window_error_quad_fp8 = is_chroma ? chroma_window_error_quad_fp8 : luma_window_error_quad_fp8;

    if (me_ctx->tf_32x32_block_split_flag[idx_32x32]) {
        for (unsigned int i = 0; i < 4; ++i) {
            const int32_t  col          = me_ctx->tf_16x16_mv_x[idx_32x32 * 4 + i];
            const int32_t  row          = me_ctx->tf_16x16_mv_y[idx_32x32 * 4 + i];
            const uint32_t distance_fp4 = sqrt_fast_512(((uint32_t)(col * col + row * row)) << 8);
            d_factor_fp8[i]             = AOMMAX((distance_fp4 << 12) / (distance_threshold_fp16 >> 8), 1 << 8);
            FP_ASSERT(me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i] < ((uint64_t)1 << 31));
            block_error_fp8[i] = (uint32_t)(me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i]);
        }
    } else {
        tf_decay_factor <<= 1;
        const int32_t  col          = me_ctx->tf_32x32_mv_x[idx_32x32];
        const int32_t  row          = me_ctx->tf_32x32_mv_y[idx_32x32];
        const uint32_t distance_fp4 = sqrt_fast_512(((uint32_t)(col * col + row * row)) << 8);
        const uint32_t df           = AOMMAX((distance_fp4 << 12) / (distance_threshold_fp16 >> 8), 1 << 8);
        d_factor_fp8[0] = d_factor_fp8[1] = d_factor_fp8[2] = d_factor_fp8[3] = df;
        FP_ASSERT(me_ctx->tf_32x32_block_error[idx_32x32] < ((uint64_t)1 << 30));
        const uint32_t be  = (uint32_t)(me_ctx->tf_32x32_block_error[idx_32x32] >> 2);
        block_error_fp8[0] = block_error_fp8[1] = block_error_fp8[2] = block_error_fp8[3] = be;
    }

    if (block_width == 32) {
        sq_err_2x16xh_avx512(y_src, y_src_stride, y_pre, y_pre_stride, 16, &window_error_quad_fp8[0]);
        sq_err_2x16xh_avx512(y_src + y_src_stride * 16,
                             y_src_stride,
                             y_pre + y_pre_stride * 16,
                             y_pre_stride,
                             16,
                             &window_error_quad_fp8[2]);
    } else {
        sq_err_2x8xh_avx512(y_src, y_src_stride, y_pre, y_pre_stride, 8, &window_error_quad_fp8[0]);
        sq_err_2x8xh_avx512(y_src + y_src_stride * 8,
                            y_src_stride,
                            y_pre + y_pre_stride * 8,
                            y_pre_stride,
                            8,
                            &window_error_quad_fp8[2]);
        window_error_quad_fp8[0] <<= 2;
        window_error_quad_fp8[1] <<= 2;
        window_error_quad_fp8[2] <<= 2;
        window_error_quad_fp8[3] <<= 2;
    }

    if (is_chroma) {
        for (unsigned int i = 0; i < 4; ++i) {
            FP_ASSERT(((int64_t)window_error_quad_fp8[i] * 5 + luma_window_error_quad_fp8[i]) < ((int64_t)1 << 31));
            window_error_quad_fp8[i] = (window_error_quad_fp8[i] * 5 + luma_window_error_quad_fp8[i]) / 6;
        }
    }

    uint32_t w[4];
    for (unsigned int q = 0; q < 4; q++) {
        const uint32_t combined_error_fp8 =
            (window_error_quad_fp8[q] * TF_WINDOW_BLOCK_BALANCE_WEIGHT + block_error_fp8[q]) /
            (TF_WINDOW_BLOCK_BALANCE_WEIGHT + 1);
        const uint64_t avg_err_fp10  = (uint64_t)(combined_error_fp8 >> 3) * (d_factor_fp8[q] >> 3);
        const uint32_t scaled_diff16 = (uint32_t)AOMMIN(avg_err_fp10 / AOMMAX((tf_decay_factor >> 10), 1), 7 * 16);
        w[q]                         = (expf_tab_fp16_512[scaled_diff16] * TF_WEIGHT_SCALE) >> 16;
    }

    const unsigned int half_h = block_height >> 1;
    if (block_width == 32) {
        // Process 32 pixels/row: left 16px + right 16px in 2 ZMMs.
        for (int half = 0; half < 2; half++) {
            const __m256i w16_l = _mm256_set1_epi16((int16_t)w[half * 2 + 0]);
            const __m256i w16_r = _mm256_set1_epi16((int16_t)w[half * 2 + 1]);
            const __m512i w32_l = _mm512_set1_epi32((int32_t)w[half * 2 + 0]);
            const __m512i w32_r = _mm512_set1_epi32((int32_t)w[half * 2 + 1]);
            const uint8_t* p    = y_pre + half * half_h * y_pre_stride;
            uint32_t*      acc  = y_accum + half * half_h * y_pre_stride;
            uint16_t*      cnt  = y_count + half * half_h * y_pre_stride;
            for (unsigned int i = 0; i < half_h; i++) {
                const __m256i c_l = _mm256_loadu_si256((const __m256i*)cnt);
                const __m256i c_r = _mm256_loadu_si256((const __m256i*)(cnt + 16));
                _mm256_storeu_si256((__m256i*)cnt, _mm256_add_epi16(c_l, w16_l));
                _mm256_storeu_si256((__m256i*)(cnt + 16), _mm256_add_epi16(c_r, w16_r));

                const __m512i p_l = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p));
                const __m512i p_r = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(p + 16)));
                const __m512i a_l = _mm512_loadu_si512((const __m512i*)acc);
                const __m512i a_r = _mm512_loadu_si512((const __m512i*)(acc + 16));
                _mm512_storeu_si512((__m512i*)acc, _mm512_add_epi32(a_l, _mm512_mullo_epi32(p_l, w32_l)));
                _mm512_storeu_si512((__m512i*)(acc + 16), _mm512_add_epi32(a_r, _mm512_mullo_epi32(p_r, w32_r)));

                p += y_pre_stride;
                acc += y_pre_stride;
                cnt += y_pre_stride;
            }
        }
    } else {
        // block_width == 16: process all 16 pixels/row with a single blended ZMM.
        const __mmask16 hi8 = 0xFF00u;
        for (int half = 0; half < 2; half++) {
            const __m256i w16 = _mm256_mask_blend_epi16(hi8,
                                                        _mm256_set1_epi16((int16_t)w[half * 2 + 0]),
                                                        _mm256_set1_epi16((int16_t)w[half * 2 + 1]));
            const __m512i w32 = _mm512_mask_blend_epi32(hi8,
                                                        _mm512_set1_epi32((int32_t)w[half * 2 + 0]),
                                                        _mm512_set1_epi32((int32_t)w[half * 2 + 1]));
            const uint8_t* p   = y_pre + half * half_h * y_pre_stride;
            uint32_t*      acc = y_accum + half * half_h * y_pre_stride;
            uint16_t*      cnt = y_count + half * half_h * y_pre_stride;
            for (unsigned int i = 0; i < half_h; i++) {
                _mm256_storeu_si256((__m256i*)cnt, _mm256_add_epi16(_mm256_loadu_si256((const __m256i*)cnt), w16));
                const __m512i pv = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p));
                const __m512i av = _mm512_loadu_si512((const __m512i*)acc);
                _mm512_storeu_si512((__m512i*)acc, _mm512_add_epi32(av, _mm512_mullo_epi32(pv, w32)));
                p += y_pre_stride;
                acc += y_pre_stride;
                cnt += y_pre_stride;
            }
        }
    }
}

void svt_av1_apply_temporal_filter_planewise_medium_avx512(
    MeContext* me_ctx, const uint8_t* y_src, int y_src_stride, const uint8_t* y_pre, int y_pre_stride,
    const uint8_t* u_src, const uint8_t* v_src, int uv_src_stride, const uint8_t* u_pre, const uint8_t* v_pre,
    int uv_pre_stride, unsigned int block_width, unsigned int block_height, int ss_x, int ss_y, uint32_t* y_accum,
    uint16_t* y_count, uint32_t* u_accum, uint16_t* u_count, uint32_t* v_accum, uint16_t* v_count) {
    uint32_t luma_window_error_quad_fp8[4];

    svt_av1_apply_temporal_filter_planewise_medium_partial_avx512(me_ctx,
                                                                  y_src,
                                                                  y_src_stride,
                                                                  y_pre,
                                                                  y_pre_stride,
                                                                  block_width,
                                                                  block_height,
                                                                  y_accum,
                                                                  y_count,
                                                                  me_ctx->tf_decay_factor_fp16[PLANE_Y],
                                                                  luma_window_error_quad_fp8,
                                                                  0);

    if (me_ctx->tf_chroma) {
        svt_av1_apply_temporal_filter_planewise_medium_partial_avx512(me_ctx,
                                                                      u_src,
                                                                      uv_src_stride,
                                                                      u_pre,
                                                                      uv_pre_stride,
                                                                      block_width >> ss_x,
                                                                      block_height >> ss_y,
                                                                      u_accum,
                                                                      u_count,
                                                                      me_ctx->tf_decay_factor_fp16[PLANE_U],
                                                                      luma_window_error_quad_fp8,
                                                                      1);

        svt_av1_apply_temporal_filter_planewise_medium_partial_avx512(me_ctx,
                                                                      v_src,
                                                                      uv_src_stride,
                                                                      v_pre,
                                                                      uv_pre_stride,
                                                                      block_width >> ss_x,
                                                                      block_height >> ss_y,
                                                                      v_accum,
                                                                      v_count,
                                                                      me_ctx->tf_decay_factor_fp16[PLANE_V],
                                                                      luma_window_error_quad_fp8,
                                                                      1);
    }
}

#if CONFIG_ENABLE_HIGH_BIT_DEPTH
// Computes squared errors for two adjacent 16xh highbd quadrants simultaneously (32 uint16_t/row in one ZMM).
static INLINE void sq_err_2x16xh_hbd_avx512(const uint16_t* s, int s_stride, const uint16_t* p, int p_stride,
                                            unsigned int h, int shift_factor, uint32_t out[2]) {
    __m512i sum = _mm512_setzero_si512();
    for (unsigned int i = 0; i < h; i++) {
        const __m512i s16 = _mm512_loadu_si512((const __m512i*)(s + i * s_stride));
        const __m512i p16 = _mm512_loadu_si512((const __m512i*)(p + i * p_stride));
        const __m512i dif = _mm512_sub_epi16(s16, p16);
        sum               = _mm512_add_epi32(sum, _mm512_madd_epi16(dif, dif));
    }
    out[0] = hsum_epi32_256(_mm512_castsi512_si256(sum)) >> shift_factor;
    out[1] = hsum_epi32_256(_mm512_extracti64x4_epi64(sum, 1)) >> shift_factor;
}

// Computes squared errors for two adjacent 8xh highbd quadrants simultaneously (16 uint16_t/row in one YMM).
static INLINE void sq_err_2x8xh_hbd_avx512(const uint16_t* s, int s_stride, const uint16_t* p, int p_stride,
                                           unsigned int h, int shift_factor, uint32_t out[2]) {
    __m256i sum = _mm256_setzero_si256();
    for (unsigned int i = 0; i < h; i++) {
        const __m256i s16 = _mm256_loadu_si256((const __m256i*)(s + i * s_stride));
        const __m256i p16 = _mm256_loadu_si256((const __m256i*)(p + i * p_stride));
        const __m256i dif = _mm256_sub_epi16(s16, p16);
        sum               = _mm256_add_epi32(sum, _mm256_madd_epi16(dif, dif));
    }
    sum    = _mm256_hadd_epi32(sum, sum);
    sum    = _mm256_hadd_epi32(sum, sum);
    out[0] = ((uint32_t)_mm256_extract_epi32(sum, 0)) >> shift_factor;
    out[1] = ((uint32_t)_mm256_extract_epi32(sum, 4)) >> shift_factor;
}

static void svt_av1_apply_temporal_filter_planewise_medium_hbd_partial_avx512(
    MeContext* me_ctx, const uint16_t* y_src, int y_src_stride, const uint16_t* y_pre, int y_pre_stride,
    unsigned int block_width, unsigned int block_height, uint32_t* y_accum, uint16_t* y_count, uint32_t tf_decay_factor,
    uint32_t luma_window_error_quad_fp8[4], int is_chroma, uint32_t encoder_bit_depth) {
    const int32_t  idx_32x32               = me_ctx->tf_block_col + me_ctx->tf_block_row * 2;
    const int      shift_factor            = (int)((encoder_bit_depth - 8) * 2);
    const uint32_t distance_threshold_fp16 = AOMMAX((me_ctx->tf_mv_dist_th << 16) / 10, 1 << 16);

    uint32_t  d_factor_fp8[4];
    uint32_t  block_error_fp8[4];
    uint32_t  chroma_window_error_quad_fp8[4];
    uint32_t* window_error_quad_fp8 = is_chroma ? chroma_window_error_quad_fp8 : luma_window_error_quad_fp8;

    if (me_ctx->tf_32x32_block_split_flag[idx_32x32]) {
        for (unsigned int i = 0; i < 4; ++i) {
            const int32_t  col          = me_ctx->tf_16x16_mv_x[idx_32x32 * 4 + i];
            const int32_t  row          = me_ctx->tf_16x16_mv_y[idx_32x32 * 4 + i];
            const uint32_t distance_fp4 = sqrt_fast_512(((uint32_t)(col * col + row * row)) << 8);
            d_factor_fp8[i]             = AOMMAX((distance_fp4 << 12) / (distance_threshold_fp16 >> 8), 1 << 8);
            FP_ASSERT(me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i] < ((uint64_t)1 << 35));
            block_error_fp8[i] = (uint32_t)(me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i] >> 4);
        }
    } else {
        tf_decay_factor <<= 1;
        const int32_t  col          = me_ctx->tf_32x32_mv_x[idx_32x32];
        const int32_t  row          = me_ctx->tf_32x32_mv_y[idx_32x32];
        const uint32_t distance_fp4 = sqrt_fast_512(((uint32_t)(col * col + row * row)) << 8);
        const uint32_t df           = AOMMAX((distance_fp4 << 12) / (distance_threshold_fp16 >> 8), 1 << 8);
        d_factor_fp8[0] = d_factor_fp8[1] = d_factor_fp8[2] = d_factor_fp8[3] = df;
        FP_ASSERT(me_ctx->tf_32x32_block_error[idx_32x32] < ((uint64_t)1 << 35));
        const uint32_t be  = (uint32_t)(me_ctx->tf_32x32_block_error[idx_32x32] >> 6);
        block_error_fp8[0] = block_error_fp8[1] = block_error_fp8[2] = block_error_fp8[3] = be;
    }

    if (block_width == 32) {
        sq_err_2x16xh_hbd_avx512(
            y_src, y_src_stride, y_pre, y_pre_stride, 16, shift_factor, &window_error_quad_fp8[0]);
        sq_err_2x16xh_hbd_avx512(y_src + y_src_stride * 16,
                                 y_src_stride,
                                 y_pre + y_pre_stride * 16,
                                 y_pre_stride,
                                 16,
                                 shift_factor,
                                 &window_error_quad_fp8[2]);
    } else {
        sq_err_2x8xh_hbd_avx512(y_src, y_src_stride, y_pre, y_pre_stride, 8, shift_factor, &window_error_quad_fp8[0]);
        sq_err_2x8xh_hbd_avx512(y_src + y_src_stride * 8,
                                y_src_stride,
                                y_pre + y_pre_stride * 8,
                                y_pre_stride,
                                8,
                                shift_factor,
                                &window_error_quad_fp8[2]);
        window_error_quad_fp8[0] <<= 2;
        window_error_quad_fp8[1] <<= 2;
        window_error_quad_fp8[2] <<= 2;
        window_error_quad_fp8[3] <<= 2;
    }

    if (is_chroma) {
        for (unsigned int i = 0; i < 4; ++i) {
            FP_ASSERT(((int64_t)window_error_quad_fp8[i] * 5 + luma_window_error_quad_fp8[i]) < ((int64_t)1 << 31));
            window_error_quad_fp8[i] = (window_error_quad_fp8[i] * 5 + luma_window_error_quad_fp8[i]) / 6;
        }
    }

    uint32_t w[4];
    for (unsigned int q = 0; q < 4; q++) {
        const uint32_t combined_error_fp8 =
            (window_error_quad_fp8[q] * TF_WINDOW_BLOCK_BALANCE_WEIGHT + block_error_fp8[q]) /
            (TF_WINDOW_BLOCK_BALANCE_WEIGHT + 1);
        const uint64_t avg_err_fp10  = (uint64_t)(combined_error_fp8 >> 3) * (d_factor_fp8[q] >> 3);
        const uint32_t scaled_diff16 = (uint32_t)AOMMIN(avg_err_fp10 / AOMMAX((tf_decay_factor >> 10), 1), 7 * 16);
        w[q]                         = (expf_tab_fp16_512[scaled_diff16] * TF_WEIGHT_SCALE) >> 16;
    }

    const unsigned int half_h = block_height >> 1;
    if (block_width == 32) {
        // Process 32 pixels/row: left 16px + right 16px in 2 ZMMs with no inner loop or weight spills.
        for (int half = 0; half < 2; half++) {
            const __m256i   w16_l = _mm256_set1_epi16((int16_t)w[half * 2 + 0]);
            const __m256i   w16_r = _mm256_set1_epi16((int16_t)w[half * 2 + 1]);
            const __m512i   w32_l = _mm512_set1_epi32((int32_t)w[half * 2 + 0]);
            const __m512i   w32_r = _mm512_set1_epi32((int32_t)w[half * 2 + 1]);
            const uint16_t* p     = y_pre + half * half_h * y_pre_stride;
            uint32_t*       acc   = y_accum + half * half_h * y_pre_stride;
            uint16_t*       cnt   = y_count + half * half_h * y_pre_stride;
            for (unsigned int i = 0; i < half_h; i++) {
                const __m256i c_l = _mm256_loadu_si256((const __m256i*)cnt);
                const __m256i c_r = _mm256_loadu_si256((const __m256i*)(cnt + 16));
                _mm256_storeu_si256((__m256i*)cnt, _mm256_add_epi16(c_l, w16_l));
                _mm256_storeu_si256((__m256i*)(cnt + 16), _mm256_add_epi16(c_r, w16_r));

                const __m512i p_l = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)p));
                const __m512i p_r = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(p + 16)));
                const __m512i a_l = _mm512_loadu_si512((const __m512i*)acc);
                const __m512i a_r = _mm512_loadu_si512((const __m512i*)(acc + 16));
                _mm512_storeu_si512((__m512i*)acc, _mm512_add_epi32(a_l, _mm512_mullo_epi32(p_l, w32_l)));
                _mm512_storeu_si512((__m512i*)(acc + 16), _mm512_add_epi32(a_r, _mm512_mullo_epi32(p_r, w32_r)));

                p += y_pre_stride;
                acc += y_pre_stride;
                cnt += y_pre_stride;
            }
        }
    } else {
        // block_width == 16: process all 16 pixels/row with a single blended ZMM.
        const __mmask16 hi8 = 0xFF00u;
        for (int half = 0; half < 2; half++) {
            const __m256i w16 = _mm256_mask_blend_epi16(hi8,
                                                        _mm256_set1_epi16((int16_t)w[half * 2 + 0]),
                                                        _mm256_set1_epi16((int16_t)w[half * 2 + 1]));
            const __m512i w32 = _mm512_mask_blend_epi32(hi8,
                                                        _mm512_set1_epi32((int32_t)w[half * 2 + 0]),
                                                        _mm512_set1_epi32((int32_t)w[half * 2 + 1]));
            const uint16_t* p   = y_pre + half * half_h * y_pre_stride;
            uint32_t*       acc = y_accum + half * half_h * y_pre_stride;
            uint16_t*       cnt = y_count + half * half_h * y_pre_stride;
            for (unsigned int i = 0; i < half_h; i++) {
                _mm256_storeu_si256((__m256i*)cnt, _mm256_add_epi16(_mm256_loadu_si256((const __m256i*)cnt), w16));
                const __m512i pv = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)p));
                const __m512i av = _mm512_loadu_si512((const __m512i*)acc);
                _mm512_storeu_si512((__m512i*)acc, _mm512_add_epi32(av, _mm512_mullo_epi32(pv, w32)));
                p += y_pre_stride;
                acc += y_pre_stride;
                cnt += y_pre_stride;
            }
        }
    }
}

void svt_av1_apply_temporal_filter_planewise_medium_hbd_avx512(
    MeContext* me_ctx, const uint16_t* y_src, int y_src_stride, const uint16_t* y_pre, int y_pre_stride,
    const uint16_t* u_src, const uint16_t* v_src, int uv_src_stride, const uint16_t* u_pre, const uint16_t* v_pre,
    int uv_pre_stride, unsigned int block_width, unsigned int block_height, int ss_x, int ss_y, uint32_t* y_accum,
    uint16_t* y_count, uint32_t* u_accum, uint16_t* u_count, uint32_t* v_accum, uint16_t* v_count,
    uint32_t encoder_bit_depth) {
    uint32_t luma_window_error_quad_fp8[4];

    svt_av1_apply_temporal_filter_planewise_medium_hbd_partial_avx512(me_ctx,
                                                                      y_src,
                                                                      y_src_stride,
                                                                      y_pre,
                                                                      y_pre_stride,
                                                                      block_width,
                                                                      block_height,
                                                                      y_accum,
                                                                      y_count,
                                                                      me_ctx->tf_decay_factor_fp16[PLANE_Y],
                                                                      luma_window_error_quad_fp8,
                                                                      0,
                                                                      encoder_bit_depth);

    if (me_ctx->tf_chroma) {
        svt_av1_apply_temporal_filter_planewise_medium_hbd_partial_avx512(me_ctx,
                                                                          u_src,
                                                                          uv_src_stride,
                                                                          u_pre,
                                                                          uv_pre_stride,
                                                                          block_width >> ss_x,
                                                                          block_height >> ss_y,
                                                                          u_accum,
                                                                          u_count,
                                                                          me_ctx->tf_decay_factor_fp16[PLANE_U],
                                                                          luma_window_error_quad_fp8,
                                                                          1,
                                                                          encoder_bit_depth);

        svt_av1_apply_temporal_filter_planewise_medium_hbd_partial_avx512(me_ctx,
                                                                          v_src,
                                                                          uv_src_stride,
                                                                          v_pre,
                                                                          uv_pre_stride,
                                                                          block_width >> ss_x,
                                                                          block_height >> ss_y,
                                                                          v_accum,
                                                                          v_count,
                                                                          me_ctx->tf_decay_factor_fp16[PLANE_V],
                                                                          luma_window_error_quad_fp8,
                                                                          1,
                                                                          encoder_bit_depth);
    }
}
#endif // CONFIG_ENABLE_HIGH_BIT_DEPTH

#endif // EN_AVX512_SUPPORT
