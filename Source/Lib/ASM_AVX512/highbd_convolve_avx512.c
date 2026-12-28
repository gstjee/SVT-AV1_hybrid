/*
 * Copyright(c) 2026 SVT-AV1 Hybrid Contributors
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
#include <assert.h>

#include "common_dsp_rtcd.h"
#include "convolve.h"

static INLINE void prepare_coeffs_8tap_avx512(const InterpFilterParams* const filter_params, const int32_t subpel_q4,
                                              __m512i coeffs[4]) {
    const int16_t* filter = av1_get_interp_filter_subpel_kernel(*filter_params, subpel_q4 & SUBPEL_MASK);
    const __m128i  c8     = _mm_loadu_si128((const __m128i*)filter);
    const __m512i  c512   = _mm512_broadcast_i32x4(c8);
    coeffs[0]             = _mm512_shuffle_epi32(c512, 0x00); // {0,1} x 16
    coeffs[1]             = _mm512_shuffle_epi32(c512, 0x55); // {2,3} x 16
    coeffs[2]             = _mm512_shuffle_epi32(c512, 0xAA); // {4,5} x 16
    coeffs[3]             = _mm512_shuffle_epi32(c512, 0xFF); // {6,7} x 16
}

static INLINE __m512i convolve16_8tap_avx512(const __m512i s[4], const __m512i coeffs[4]) {
    const __m512i r01   = _mm512_madd_epi16(s[0], coeffs[0]);
    const __m512i r23   = _mm512_madd_epi16(s[1], coeffs[1]);
    const __m512i r45   = _mm512_madd_epi16(s[2], coeffs[2]);
    const __m512i r67   = _mm512_madd_epi16(s[3], coeffs[3]);
    return _mm512_add_epi32(_mm512_add_epi32(r01, r23), _mm512_add_epi32(r45, r67));
}

// Compute 16 horizontal 8-tap outputs for one row into im[0..15].
// Low 256-bit holds even pixels {0,2,..,14}, high 256-bit holds odd {1,3,..,15}.
static INLINE void hbd_convolve_hor16_avx512(const uint16_t* row, const __m512i coeffs_x[4],
                                             const __m512i round_const_x, const __m128i round_shift_x, int16_t* im) {
    __m512i s[4];
    s[0] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 0))),
                              _mm256_loadu_si256((const __m256i*)(row + 1)),
                              1);
    s[1] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 2))),
                              _mm256_loadu_si256((const __m256i*)(row + 3)),
                              1);
    s[2] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 4))),
                              _mm256_loadu_si256((const __m256i*)(row + 5)),
                              1);
    s[3] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 6))),
                              _mm256_loadu_si256((const __m256i*)(row + 7)),
                              1);

    __m512i res = convolve16_8tap_avx512(s, coeffs_x);
    res         = _mm512_sra_epi32(_mm512_add_epi32(res, round_const_x), round_shift_x);

    const __m256i e  = _mm512_castsi512_si256(res);
    const __m256i o  = _mm512_extracti64x4_epi64(res, 1);
    const __m256i ep = _mm256_packs_epi32(e, e);
    const __m256i op = _mm256_packs_epi32(o, o);
    _mm256_store_si256((__m256i*)im, _mm256_unpacklo_epi16(ep, op));
}

// Interleave two 16-pixel rows into lane order [0..3 | 8..11 | 4..7 | 12..15].
// _mm256_packs_epi32(lo, hi) naturally restores linear [0..15] order with zero permutes.
static INLINE __m512i pair_16rows_avx512(const __m256i ra, const __m256i rb) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_unpacklo_epi16(ra, rb)),
                              _mm256_unpackhi_epi16(ra, rb),
                              1);
}

static INLINE __m512i hbd_comp_avg_avx512(const __m512i data_ref, const __m512i res_unsigned, const __m512i wt0,
                                          const __m512i wt1, const int32_t use_jnt_comp_avg) {
    if (use_jnt_comp_avg) {
        const __m512i wt_res =
            _mm512_add_epi32(_mm512_mullo_epi32(data_ref, wt0), _mm512_mullo_epi32(res_unsigned, wt1));
        return _mm512_srai_epi32(wt_res, DIST_PRECISION_BITS);
    }
    return _mm512_srai_epi32(_mm512_add_epi32(data_ref, res_unsigned), 1);
}

static INLINE __m512i hbd_convolve_rounding_avx512(const __m512i res_unsigned, const __m512i offset_const,
                                                   const __m512i round_const, const int32_t round_shift) {
    const __m512i res_signed = _mm512_sub_epi32(res_unsigned, offset_const);
    return _mm512_srai_epi32(_mm512_add_epi32(res_signed, round_const), (unsigned int)round_shift);
}

void svt_av1_highbd_convolve_2d_sr_avx512(const uint16_t* src, int32_t src_stride, uint16_t* dst, int32_t dst_stride,
                                          int32_t w, int32_t h, const InterpFilterParams* filter_params_x,
                                          const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
                                          const int32_t subpel_y_q4, ConvolveParams* conv_params, int32_t bd) {
    if (w < 16 || (w & 15)) {
        svt_av1_highbd_convolve_2d_sr_avx2(src,
                                           src_stride,
                                           dst,
                                           dst_stride,
                                           w,
                                           h,
                                           filter_params_x,
                                           filter_params_y,
                                           subpel_x_q4,
                                           subpel_y_q4,
                                           conv_params,
                                           bd);
        return;
    }

    DECLARE_ALIGNED(64, int16_t, im_block[(MAX_SB_SIZE + MAX_FILTER_TAP) * 16]);
    const int32_t         im_h      = h + filter_params_y->taps - 1;
    const int32_t         fo_vert   = filter_params_y->taps / 2 - 1;
    const int32_t         fo_horiz  = filter_params_x->taps / 2 - 1;
    const uint16_t* const src_ptr   = src - fo_vert * src_stride - fo_horiz;
    const int32_t         im_stride = 16;

    assert(bd + FILTER_BITS + 2 - conv_params->round_0 <= 16);

    __m512i coeffs_x[4], coeffs_y[4];
    prepare_coeffs_8tap_avx512(filter_params_x, subpel_x_q4, coeffs_x);
    prepare_coeffs_8tap_avx512(filter_params_y, subpel_y_q4, coeffs_y);

    const __m512i round_const_x = _mm512_set1_epi32(((1 << conv_params->round_0) >> 1) + (1 << (bd + FILTER_BITS - 1)));
    const __m128i round_shift_x = _mm_cvtsi32_si128(conv_params->round_0);
    const __m512i round_const_y =
        _mm512_set1_epi32(((1 << conv_params->round_1) >> 1) - (1 << (bd + 2 * FILTER_BITS - conv_params->round_0 - 1)));
    const __m128i round_shift_y    = _mm_cvtsi32_si128(conv_params->round_1);
    const int32_t bits             = FILTER_BITS * 2 - conv_params->round_0 - conv_params->round_1;
    const __m128i round_shift_bits = _mm_cvtsi32_si128(bits);
    const __m512i round_const_bits = _mm512_set1_epi32((1 << bits) >> 1);
    const __m256i clp_pxl          = _mm256_set1_epi16((int16_t)(bd == 10 ? 1023 : (bd == 12 ? 4095 : 255)));
    const __m256i zero256          = _mm256_setzero_si256();

    for (int32_t j = 0; j < w; j += 16) {
        const uint16_t* sp = src_ptr + j;
        int16_t*        ip = im_block;
        for (int32_t i = 0; i < im_h; i++) {
            hbd_convolve_hor16_avx512(sp, coeffs_x, round_const_x, round_shift_x, ip);
            sp += src_stride;
            ip += im_stride;
        }

        __m256i r0 = _mm256_load_si256((const __m256i*)(im_block + 0 * im_stride));
        __m256i r1 = _mm256_load_si256((const __m256i*)(im_block + 1 * im_stride));
        __m256i r2 = _mm256_load_si256((const __m256i*)(im_block + 2 * im_stride));
        __m256i r3 = _mm256_load_si256((const __m256i*)(im_block + 3 * im_stride));
        __m256i r4 = _mm256_load_si256((const __m256i*)(im_block + 4 * im_stride));
        __m256i r5 = _mm256_load_si256((const __m256i*)(im_block + 5 * im_stride));
        __m256i r6 = _mm256_load_si256((const __m256i*)(im_block + 6 * im_stride));

        __m512i se[4], so[4];
        se[0] = pair_16rows_avx512(r0, r1);
        se[1] = pair_16rows_avx512(r2, r3);
        se[2] = pair_16rows_avx512(r4, r5);
        so[0] = pair_16rows_avx512(r1, r2);
        so[1] = pair_16rows_avx512(r3, r4);
        so[2] = pair_16rows_avx512(r5, r6);

        int32_t i = 0;
        for (; i + 1 < h; i += 2) {
            const int16_t* data = im_block + i * im_stride;
            const __m256i  r7   = _mm256_load_si256((const __m256i*)(data + 7 * im_stride));
            const __m256i  r8   = _mm256_load_si256((const __m256i*)(data + 8 * im_stride));
            se[3]               = pair_16rows_avx512(r6, r7);
            so[3]               = pair_16rows_avx512(r7, r8);

            __m512i res0 = convolve16_8tap_avx512(se, coeffs_y);
            res0         = _mm512_sra_epi32(_mm512_add_epi32(res0, round_const_y), round_shift_y);
            res0         = _mm512_sra_epi32(_mm512_add_epi32(res0, round_const_bits), round_shift_bits);
            __m256i px0  = _mm256_packs_epi32(_mm512_castsi512_si256(res0), _mm512_extracti64x4_epi64(res0, 1));
            px0          = _mm256_min_epi16(_mm256_max_epi16(px0, zero256), clp_pxl);
            _mm256_storeu_si256((__m256i*)&dst[i * dst_stride + j], px0);

            __m512i res1 = convolve16_8tap_avx512(so, coeffs_y);
            res1         = _mm512_sra_epi32(_mm512_add_epi32(res1, round_const_y), round_shift_y);
            res1         = _mm512_sra_epi32(_mm512_add_epi32(res1, round_const_bits), round_shift_bits);
            __m256i px1  = _mm256_packs_epi32(_mm512_castsi512_si256(res1), _mm512_extracti64x4_epi64(res1, 1));
            px1          = _mm256_min_epi16(_mm256_max_epi16(px1, zero256), clp_pxl);
            _mm256_storeu_si256((__m256i*)&dst[(i + 1) * dst_stride + j], px1);

            se[0] = se[1];
            se[1] = se[2];
            se[2] = se[3];
            so[0] = so[1];
            so[1] = so[2];
            so[2] = so[3];
            r6    = r8;
        }
        if (i < h) {
            const __m256i r7 = _mm256_load_si256((const __m256i*)(im_block + (i + 7) * im_stride));
            se[3]            = pair_16rows_avx512(r6, r7);
            __m512i res0     = convolve16_8tap_avx512(se, coeffs_y);
            res0             = _mm512_sra_epi32(_mm512_add_epi32(res0, round_const_y), round_shift_y);
            res0             = _mm512_sra_epi32(_mm512_add_epi32(res0, round_const_bits), round_shift_bits);
            __m256i px0      = _mm256_packs_epi32(_mm512_castsi512_si256(res0), _mm512_extracti64x4_epi64(res0, 1));
            px0              = _mm256_min_epi16(_mm256_max_epi16(px0, zero256), clp_pxl);
            _mm256_storeu_si256((__m256i*)&dst[i * dst_stride + j], px0);
        }
    }
}

void svt_av1_highbd_jnt_convolve_2d_avx512(const uint16_t* src, int32_t src_stride, uint16_t* dst0,
                                           int32_t dst_stride0, int32_t w, int32_t h,
                                           const InterpFilterParams* filter_params_x,
                                           const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
                                           const int32_t subpel_y_q4, ConvolveParams* conv_params, int32_t bd) {
    if (w < 16 || (w & 15)) {
        svt_av1_highbd_jnt_convolve_2d_avx2(src,
                                            src_stride,
                                            dst0,
                                            dst_stride0,
                                            w,
                                            h,
                                            filter_params_x,
                                            filter_params_y,
                                            subpel_x_q4,
                                            subpel_y_q4,
                                            conv_params,
                                            bd);
        return;
    }

    DECLARE_ALIGNED(64, int16_t, im_block[(MAX_SB_SIZE + MAX_FILTER_TAP) * 16]);
    ConvBufType* const    dst              = conv_params->dst;
    const int32_t         dst_stride       = conv_params->dst_stride;
    const int32_t         im_h             = h + filter_params_y->taps - 1;
    const int32_t         im_stride        = 16;
    const int32_t         fo_vert          = filter_params_y->taps / 2 - 1;
    const int32_t         fo_horiz         = filter_params_x->taps / 2 - 1;
    const uint16_t* const src_ptr          = src - fo_vert * src_stride - fo_horiz;
    const int32_t         do_average       = conv_params->do_average;
    const int32_t         use_jnt_comp_avg = conv_params->use_jnt_comp_avg;

    assert(bd + FILTER_BITS + 2 - conv_params->round_0 <= 16);

    __m512i coeffs_x[4], coeffs_y[4];
    prepare_coeffs_8tap_avx512(filter_params_x, subpel_x_q4, coeffs_x);
    prepare_coeffs_8tap_avx512(filter_params_y, subpel_y_q4, coeffs_y);

    const __m512i wt0           = _mm512_set1_epi32(conv_params->fwd_offset);
    const __m512i wt1           = _mm512_set1_epi32(conv_params->bck_offset);
    const __m256i zero256       = _mm256_setzero_si256();
    const __m512i round_const_x = _mm512_set1_epi32(((1 << conv_params->round_0) >> 1) + (1 << (bd + FILTER_BITS - 1)));
    const __m128i round_shift_x = _mm_cvtsi32_si128(conv_params->round_0);
    const __m512i round_const_y =
        _mm512_set1_epi32(((1 << conv_params->round_1) >> 1) - (1 << (bd + 2 * FILTER_BITS - conv_params->round_0 - 1)));
    const __m128i round_shift_y    = _mm_cvtsi32_si128(conv_params->round_1);
    const int32_t offset_0         = bd + 2 * FILTER_BITS - conv_params->round_0 - conv_params->round_1;
    const __m512i offset_const     = _mm512_set1_epi32((1 << offset_0) + (1 << (offset_0 - 1)));
    const int32_t rounding_shift   = 2 * FILTER_BITS - conv_params->round_0 - conv_params->round_1;
    const __m512i rounding_const   = _mm512_set1_epi32((1 << rounding_shift) >> 1);
    const __m256i clip_pixel_to_bd = _mm256_set1_epi16((int16_t)(bd == 10 ? 1023 : (bd == 12 ? 4095 : 255)));

    for (int32_t j = 0; j < w; j += 16) {
        const uint16_t* sp = src_ptr + j;
        int16_t*        ip = im_block;
        for (int32_t i = 0; i < im_h; i++) {
            hbd_convolve_hor16_avx512(sp, coeffs_x, round_const_x, round_shift_x, ip);
            sp += src_stride;
            ip += im_stride;
        }

        __m256i r0 = _mm256_load_si256((const __m256i*)(im_block + 0 * im_stride));
        __m256i r1 = _mm256_load_si256((const __m256i*)(im_block + 1 * im_stride));
        __m256i r2 = _mm256_load_si256((const __m256i*)(im_block + 2 * im_stride));
        __m256i r3 = _mm256_load_si256((const __m256i*)(im_block + 3 * im_stride));
        __m256i r4 = _mm256_load_si256((const __m256i*)(im_block + 4 * im_stride));
        __m256i r5 = _mm256_load_si256((const __m256i*)(im_block + 5 * im_stride));
        __m256i r6 = _mm256_load_si256((const __m256i*)(im_block + 6 * im_stride));

        __m512i se[4], so[4];
        se[0] = pair_16rows_avx512(r0, r1);
        se[1] = pair_16rows_avx512(r2, r3);
        se[2] = pair_16rows_avx512(r4, r5);
        so[0] = pair_16rows_avx512(r1, r2);
        so[1] = pair_16rows_avx512(r3, r4);
        so[2] = pair_16rows_avx512(r5, r6);

        if (do_average) {
            int32_t i = 0;
            for (; i + 1 < h; i += 2) {
                const int16_t* data = im_block + i * im_stride;
                const __m256i  r7   = _mm256_load_si256((const __m256i*)(data + 7 * im_stride));
                const __m256i  r8   = _mm256_load_si256((const __m256i*)(data + 8 * im_stride));
                se[3]               = pair_16rows_avx512(r6, r7);
                so[3]               = pair_16rows_avx512(r7, r8);

                __m512i res0 = _mm512_sra_epi32(_mm512_add_epi32(convolve16_8tap_avx512(se, coeffs_y), round_const_y),
                                                round_shift_y);
                res0         = _mm512_add_epi32(res0, offset_const);
                const __m256i d0   = _mm256_loadu_si256((const __m256i*)&dst[i * dst_stride + j]);
                const __m512i ref0 = pair_16rows_avx512(d0, zero256);
                __m512i       out0 = hbd_convolve_rounding_avx512(
                    hbd_comp_avg_avx512(ref0, res0, wt0, wt1, use_jnt_comp_avg),
                    offset_const,
                    rounding_const,
                    rounding_shift);
                __m256i px0 = _mm256_min_epi16(
                    _mm256_packus_epi32(_mm512_castsi512_si256(out0), _mm512_extracti64x4_epi64(out0, 1)),
                    clip_pixel_to_bd);
                _mm256_storeu_si256((__m256i*)&dst0[i * dst_stride0 + j], px0);

                __m512i res1 = _mm512_sra_epi32(_mm512_add_epi32(convolve16_8tap_avx512(so, coeffs_y), round_const_y),
                                                round_shift_y);
                res1         = _mm512_add_epi32(res1, offset_const);
                const __m256i d1   = _mm256_loadu_si256((const __m256i*)&dst[(i + 1) * dst_stride + j]);
                const __m512i ref1 = pair_16rows_avx512(d1, zero256);
                __m512i       out1 = hbd_convolve_rounding_avx512(
                    hbd_comp_avg_avx512(ref1, res1, wt0, wt1, use_jnt_comp_avg),
                    offset_const,
                    rounding_const,
                    rounding_shift);
                __m256i px1 = _mm256_min_epi16(
                    _mm256_packus_epi32(_mm512_castsi512_si256(out1), _mm512_extracti64x4_epi64(out1, 1)),
                    clip_pixel_to_bd);
                _mm256_storeu_si256((__m256i*)&dst0[(i + 1) * dst_stride0 + j], px1);

                se[0] = se[1];
                se[1] = se[2];
                se[2] = se[3];
                so[0] = so[1];
                so[1] = so[2];
                so[2] = so[3];
                r6    = r8;
            }
            if (i < h) {
                const __m256i r7 = _mm256_load_si256((const __m256i*)(im_block + (i + 7) * im_stride));
                se[3]            = pair_16rows_avx512(r6, r7);
                __m512i res0     = _mm512_sra_epi32(_mm512_add_epi32(convolve16_8tap_avx512(se, coeffs_y), round_const_y),
                                                round_shift_y);
                res0             = _mm512_add_epi32(res0, offset_const);
                const __m256i d0   = _mm256_loadu_si256((const __m256i*)&dst[i * dst_stride + j]);
                const __m512i ref0 = pair_16rows_avx512(d0, zero256);
                __m512i       out0 = hbd_convolve_rounding_avx512(
                    hbd_comp_avg_avx512(ref0, res0, wt0, wt1, use_jnt_comp_avg),
                    offset_const,
                    rounding_const,
                    rounding_shift);
                __m256i px0 = _mm256_min_epi16(
                    _mm256_packus_epi32(_mm512_castsi512_si256(out0), _mm512_extracti64x4_epi64(out0, 1)),
                    clip_pixel_to_bd);
                _mm256_storeu_si256((__m256i*)&dst0[i * dst_stride0 + j], px0);
            }
        } else {
            int32_t i = 0;
            for (; i + 1 < h; i += 2) {
                const int16_t* data = im_block + i * im_stride;
                const __m256i  r7   = _mm256_load_si256((const __m256i*)(data + 7 * im_stride));
                const __m256i  r8   = _mm256_load_si256((const __m256i*)(data + 8 * im_stride));
                se[3]               = pair_16rows_avx512(r6, r7);
                so[3]               = pair_16rows_avx512(r7, r8);

                __m512i res0 = _mm512_sra_epi32(_mm512_add_epi32(convolve16_8tap_avx512(se, coeffs_y), round_const_y),
                                                round_shift_y);
                res0         = _mm512_add_epi32(res0, offset_const);
                _mm256_storeu_si256(
                    (__m256i*)&dst[i * dst_stride + j],
                    _mm256_packus_epi32(_mm512_castsi512_si256(res0), _mm512_extracti64x4_epi64(res0, 1)));

                __m512i res1 = _mm512_sra_epi32(_mm512_add_epi32(convolve16_8tap_avx512(so, coeffs_y), round_const_y),
                                                round_shift_y);
                res1         = _mm512_add_epi32(res1, offset_const);
                _mm256_storeu_si256(
                    (__m256i*)&dst[(i + 1) * dst_stride + j],
                    _mm256_packus_epi32(_mm512_castsi512_si256(res1), _mm512_extracti64x4_epi64(res1, 1)));

                se[0] = se[1];
                se[1] = se[2];
                se[2] = se[3];
                so[0] = so[1];
                so[1] = so[2];
                so[2] = so[3];
                r6    = r8;
            }
            if (i < h) {
                const __m256i r7 = _mm256_load_si256((const __m256i*)(im_block + (i + 7) * im_stride));
                se[3]            = pair_16rows_avx512(r6, r7);
                __m512i res0     = _mm512_sra_epi32(_mm512_add_epi32(convolve16_8tap_avx512(se, coeffs_y), round_const_y),
                                                round_shift_y);
                res0             = _mm512_add_epi32(res0, offset_const);
                _mm256_storeu_si256(
                    (__m256i*)&dst[i * dst_stride + j],
                    _mm256_packus_epi32(_mm512_castsi512_si256(res0), _mm512_extracti64x4_epi64(res0, 1)));
            }
        }
    }
}

void svt_av1_highbd_jnt_convolve_x_avx512(const uint16_t* src, int32_t src_stride, uint16_t* dst0, int32_t dst_stride0,
                                          int32_t w, int32_t h, const InterpFilterParams* filter_params_x,
                                          const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
                                          const int32_t subpel_y_q4, ConvolveParams* conv_params, int32_t bd) {
    if (w < 16 || (w & 15)) {
        svt_av1_highbd_jnt_convolve_x_avx2(src,
                                           src_stride,
                                           dst0,
                                           dst_stride0,
                                           w,
                                           h,
                                           filter_params_x,
                                           filter_params_y,
                                           subpel_x_q4,
                                           subpel_y_q4,
                                           conv_params,
                                           bd);
        return;
    }

    ConvBufType*          dst        = conv_params->dst;
    const int32_t         dst_stride = conv_params->dst_stride;
    const int32_t         fo_horiz   = filter_params_x->taps / 2 - 1;
    const uint16_t* const src_ptr    = src - fo_horiz;
    const int32_t         bits       = FILTER_BITS - conv_params->round_1;
    const int32_t         do_average = conv_params->do_average;
    const int32_t         use_jnt    = conv_params->use_jnt_comp_avg;
    const __m512i         wt0        = _mm512_set1_epi32(conv_params->fwd_offset);
    const __m512i         wt1        = _mm512_set1_epi32(conv_params->bck_offset);
    const __m256i         zero256    = _mm256_setzero_si256();
    (void)filter_params_y;
    (void)subpel_y_q4;

    __m512i coeffs_x[4];
    prepare_coeffs_8tap_avx512(filter_params_x, subpel_x_q4, coeffs_x);

    const __m512i round_const_x    = _mm512_set1_epi32((1 << conv_params->round_0) >> 1);
    const __m128i round_shift_x    = _mm_cvtsi32_si128(conv_params->round_0);
    const __m128i round_shift_bits = _mm_cvtsi32_si128(bits);
    const int32_t offset_0         = bd + 2 * FILTER_BITS - conv_params->round_0 - conv_params->round_1;
    const __m512i offset_const     = _mm512_set1_epi32((1 << offset_0) + (1 << (offset_0 - 1)));
    const int32_t rounding_shift   = 2 * FILTER_BITS - conv_params->round_0 - conv_params->round_1;
    const __m512i rounding_const   = _mm512_set1_epi32((1 << rounding_shift) >> 1);
    const __m256i clp_pxl          = _mm256_set1_epi16((int16_t)(bd == 10 ? 1023 : (bd == 12 ? 4095 : 255)));

    assert(bits >= 0);

    for (int32_t i = 0; i < h; ++i) {
        const uint16_t* sp = src_ptr + i * src_stride;
        ConvBufType*    dp = dst + i * dst_stride;
        uint16_t*       op = dst0 + i * dst_stride0;
        for (int32_t j = 0; j < w; j += 16) {
            const uint16_t* row = sp + j;
            __m512i         s[4];
            s[0] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 0))),
                                      _mm256_loadu_si256((const __m256i*)(row + 1)),
                                      1);
            s[1] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 2))),
                                      _mm256_loadu_si256((const __m256i*)(row + 3)),
                                      1);
            s[2] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 4))),
                                      _mm256_loadu_si256((const __m256i*)(row + 5)),
                                      1);
            s[3] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 6))),
                                      _mm256_loadu_si256((const __m256i*)(row + 7)),
                                      1);

            __m512i res = convolve16_8tap_avx512(s, coeffs_x);
            res         = _mm512_sra_epi32(_mm512_add_epi32(res, round_const_x), round_shift_x);
            res         = _mm512_add_epi32(_mm512_sll_epi32(res, round_shift_bits), offset_const);

            const __m256i e    = _mm512_castsi512_si256(res);
            const __m256i o    = _mm512_extracti64x4_epi64(res, 1);
            const __m256i u_lo = _mm256_unpacklo_epi32(e, o);
            const __m256i u_hi = _mm256_unpackhi_epi32(e, o);

            if (do_average) {
                const __m512i res_u    = _mm512_inserti64x4(_mm512_castsi256_si512(u_lo), u_hi, 1);
                const __m256i d16      = _mm256_loadu_si256((const __m256i*)(dp + j));
                const __m512i data_ref = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_unpacklo_epi16(d16, zero256)),
                    _mm256_unpackhi_epi16(d16, zero256),
                    1);
                const __m512i avg = hbd_comp_avg_avx512(data_ref, res_u, wt0, wt1, use_jnt);
                const __m512i rnd = hbd_convolve_rounding_avx512(avg, offset_const, rounding_const, rounding_shift);
                const __m256i r16 = _mm256_packus_epi32(_mm512_castsi512_si256(rnd), _mm512_extracti64x4_epi64(rnd, 1));
                _mm256_storeu_si256((__m256i*)(op + j), _mm256_min_epi16(r16, clp_pxl));
            } else {
                _mm256_storeu_si256((__m256i*)(dp + j), _mm256_packus_epi32(u_lo, u_hi));
            }
        }
    }
}

void svt_av1_highbd_jnt_convolve_2d_copy_avx512(const uint16_t* src, int32_t src_stride, uint16_t* dst0,
                                                int32_t dst_stride0, int32_t w, int32_t h,
                                                const InterpFilterParams* filter_params_x,
                                                const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
                                                const int32_t subpel_y_q4, ConvolveParams* conv_params, int32_t bd) {
    if (w < 16 || (w & 15)) {
        svt_av1_highbd_jnt_convolve_2d_copy_avx2(src,
                                                 src_stride,
                                                 dst0,
                                                 dst_stride0,
                                                 w,
                                                 h,
                                                 filter_params_x,
                                                 filter_params_y,
                                                 subpel_x_q4,
                                                 subpel_y_q4,
                                                 conv_params,
                                                 bd);
        return;
    }

    ConvBufType*  dst        = conv_params->dst;
    const int32_t dst_stride = conv_params->dst_stride;
    const int32_t bits       = FILTER_BITS * 2 - conv_params->round_1 - conv_params->round_0;
    const __m128i lshift     = _mm_cvtsi32_si128(bits);
    const int32_t do_average = conv_params->do_average;
    const int32_t use_jnt    = conv_params->use_jnt_comp_avg;
    const int32_t offset_0   = bd + 2 * FILTER_BITS - conv_params->round_0 - conv_params->round_1;
    const int32_t offset     = (1 << offset_0) + (1 << (offset_0 - 1));
    (void)filter_params_x;
    (void)filter_params_y;
    (void)subpel_x_q4;
    (void)subpel_y_q4;
    assert(bits <= 4);

    if (!do_average) {
        const __m512i off16 = _mm512_set1_epi16((int16_t)offset);
        for (int32_t i = 0; i < h; ++i) {
            const uint16_t* sp = src + i * src_stride;
            ConvBufType*    dp = dst + i * dst_stride;
            int32_t         j  = 0;
            for (; j + 32 <= w; j += 32) {
                const __m512i v = _mm512_sll_epi16(_mm512_loadu_si512(sp + j), lshift);
                _mm512_storeu_si512(dp + j, _mm512_adds_epu16(v, off16));
            }
            if (j < w) {
                const __m256i v = _mm256_sll_epi16(_mm256_loadu_si256((const __m256i*)(sp + j)), lshift);
                _mm256_storeu_si256((__m256i*)(dp + j), _mm256_adds_epu16(v, _mm512_castsi512_si256(off16)));
            }
        }
        return;
    }

    const __m512i wt0            = _mm512_set1_epi32(conv_params->fwd_offset);
    const __m512i wt1            = _mm512_set1_epi32(conv_params->bck_offset);
    const __m512i offset_const   = _mm512_set1_epi32(offset);
    const int32_t rounding_shift = 2 * FILTER_BITS - conv_params->round_0 - conv_params->round_1;
    const __m512i rounding_const = _mm512_set1_epi32((1 << rounding_shift) >> 1);
    const __m512i zero512        = _mm512_setzero_si512();
    const __m256i clp_pxl        = _mm256_set1_epi16((int16_t)(bd == 10 ? 1023 : (bd == 12 ? 4095 : 255)));

    for (int32_t i = 0; i < h; ++i) {
        const uint16_t* sp = src + i * src_stride;
        ConvBufType*    dp = dst + i * dst_stride;
        uint16_t*       op = dst0 + i * dst_stride0;
        for (int32_t j = 0; j < w; j += 16) {
            const __m256i sv   = _mm256_sll_epi16(_mm256_loadu_si256((const __m256i*)(sp + j)), lshift);
            const __m256i dv   = _mm256_loadu_si256((const __m256i*)(dp + j));
            const __m512i res  = _mm512_add_epi32(_mm512_cvtepu16_epi32(sv), offset_const);
            const __m512i dref = _mm512_cvtepu16_epi32(dv);
            const __m512i avg  = hbd_comp_avg_avx512(dref, res, wt0, wt1, use_jnt);
            const __m512i rnd  = hbd_convolve_rounding_avx512(avg, offset_const, rounding_const, rounding_shift);
            const __m256i out  = _mm512_cvtusepi32_epi16(_mm512_max_epi32(rnd, zero512));
            _mm256_storeu_si256((__m256i*)(op + j), _mm256_min_epi16(out, clp_pxl));
        }
    }
}

void svt_av1_highbd_convolve_x_sr_avx512(const uint16_t* src, int32_t src_stride, uint16_t* dst, int32_t dst_stride,
                                         int32_t w, int32_t h, const InterpFilterParams* filter_params_x,
                                         const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
                                         const int32_t subpel_y_q4, ConvolveParams* conv_params, int32_t bd) {
    if (w < 16 || (w & 15)) {
        svt_av1_highbd_convolve_x_sr_avx2(src,
                                          src_stride,
                                          dst,
                                          dst_stride,
                                          w,
                                          h,
                                          filter_params_x,
                                          filter_params_y,
                                          subpel_x_q4,
                                          subpel_y_q4,
                                          conv_params,
                                          bd);
        return;
    }

    const int32_t         fo_horiz = filter_params_x->taps / 2 - 1;
    const uint16_t* const src_ptr  = src - fo_horiz;
    const int32_t         bits     = FILTER_BITS - conv_params->round_0;
    (void)filter_params_y;
    (void)subpel_y_q4;

    assert(bd + FILTER_BITS + 2 - conv_params->round_0 <= 16);
    assert(bits >= 0);

    __m512i coeffs_x[4];
    prepare_coeffs_8tap_avx512(filter_params_x, subpel_x_q4, coeffs_x);

    const __m512i round_const_x    = _mm512_set1_epi32((1 << conv_params->round_0) >> 1);
    const __m128i round_shift_x    = _mm_cvtsi32_si128(conv_params->round_0);
    const __m512i round_const_bits = _mm512_set1_epi32((1 << bits) >> 1);
    const __m128i round_shift_bits = _mm_cvtsi32_si128(bits);
    const __m256i clp_pxl          = _mm256_set1_epi16((int16_t)(bd == 10 ? 1023 : (bd == 12 ? 4095 : 255)));
    const __m256i zero256          = _mm256_setzero_si256();

    for (int32_t i = 0; i < h; ++i) {
        const uint16_t* sp = src_ptr + i * src_stride;
        uint16_t*       dp = dst + i * dst_stride;
        for (int32_t j = 0; j < w; j += 16) {
            const uint16_t* row = sp + j;
            __m512i         s[4];
            s[0] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 0))),
                                      _mm256_loadu_si256((const __m256i*)(row + 1)),
                                      1);
            s[1] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 2))),
                                      _mm256_loadu_si256((const __m256i*)(row + 3)),
                                      1);
            s[2] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 4))),
                                      _mm256_loadu_si256((const __m256i*)(row + 5)),
                                      1);
            s[3] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(row + 6))),
                                      _mm256_loadu_si256((const __m256i*)(row + 7)),
                                      1);

            __m512i res = convolve16_8tap_avx512(s, coeffs_x);
            res         = _mm512_sra_epi32(_mm512_add_epi32(res, round_const_x), round_shift_x);
            res         = _mm512_sra_epi32(_mm512_add_epi32(res, round_const_bits), round_shift_bits);

            const __m256i e   = _mm512_castsi512_si256(res);
            const __m256i o   = _mm512_extracti64x4_epi64(res, 1);
            const __m256i ep  = _mm256_packs_epi32(e, e);
            const __m256i op  = _mm256_packs_epi32(o, o);
            __m256i       out = _mm256_unpacklo_epi16(ep, op);
            out               = _mm256_max_epi16(_mm256_min_epi16(out, clp_pxl), zero256);
            _mm256_storeu_si256((__m256i*)(dp + j), out);
        }
    }
}

void svt_aom_highbd_blend_a64_mask_avx512(uint8_t* dst_8, uint32_t dst_stride, const uint8_t* src0_8,
                                          uint32_t src0_stride, const uint8_t* src1_8, uint32_t src1_stride,
                                          const uint8_t* mask, uint32_t mask_stride, int w, int h, int subx, int suby,
                                          int bd) {
    if ((bd != 8 && bd != 10) || subx || suby || w < 8 || (w & 7) || (h & 3)) {
        svt_aom_highbd_blend_a64_mask_8bit_sse4_1(
            dst_8, dst_stride, src0_8, src0_stride, src1_8, src1_stride, mask, mask_stride, w, h, subx, suby, bd);
        return;
    }

    uint16_t*       dst  = (uint16_t*)dst_8;
    const uint16_t* src0 = (const uint16_t*)src0_8;
    const uint16_t* src1 = (const uint16_t*)src1_8;

    if (w >= 32) {
        const __m512i max_a = _mm512_set1_epi16(AOM_BLEND_A64_MAX_ALPHA);
        const __m512i zero  = _mm512_setzero_si512();
        do {
            for (int c = 0; c < w; c += 32) {
                const __m512i m0  = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(mask + c)));
                const __m512i m1  = _mm512_sub_epi16(max_a, m0);
                const __m512i s0  = _mm512_loadu_si512(src0 + c);
                const __m512i s1  = _mm512_loadu_si512(src1 + c);
                const __m512i sum = _mm512_add_epi16(_mm512_mullo_epi16(s0, m0), _mm512_mullo_epi16(s1, m1));
                _mm512_storeu_si512(dst + c, _mm512_avg_epu16(_mm512_srli_epi16(sum, AOM_BLEND_A64_ROUND_BITS - 1), zero));
            }
            dst += dst_stride;
            src0 += src0_stride;
            src1 += src1_stride;
            mask += mask_stride;
        } while (--h);
    } else if (w == 16) {
        const __m256i max_a = _mm256_set1_epi16(AOM_BLEND_A64_MAX_ALPHA);
        const __m256i zero  = _mm256_setzero_si256();
        do {
            const __m256i m0  = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)mask));
            const __m256i m1  = _mm256_sub_epi16(max_a, m0);
            const __m256i s0  = _mm256_loadu_si256((const __m256i*)src0);
            const __m256i s1  = _mm256_loadu_si256((const __m256i*)src1);
            const __m256i sum = _mm256_add_epi16(_mm256_mullo_epi16(s0, m0), _mm256_mullo_epi16(s1, m1));
            _mm256_storeu_si256((__m256i*)dst, _mm256_avg_epu16(_mm256_srli_epi16(sum, AOM_BLEND_A64_ROUND_BITS - 1), zero));
            dst += dst_stride;
            src0 += src0_stride;
            src1 += src1_stride;
            mask += mask_stride;
        } while (--h);
    } else { // w == 8
        const __m128i max_a = _mm_set1_epi16(AOM_BLEND_A64_MAX_ALPHA);
        const __m128i zero  = _mm_setzero_si128();
        do {
            const __m128i m0  = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)mask));
            const __m128i m1  = _mm_sub_epi16(max_a, m0);
            const __m128i s0  = _mm_loadu_si128((const __m128i*)src0);
            const __m128i s1  = _mm_loadu_si128((const __m128i*)src1);
            const __m128i sum = _mm_add_epi16(_mm_mullo_epi16(s0, m0), _mm_mullo_epi16(s1, m1));
            _mm_storeu_si128((__m128i*)dst, _mm_avg_epu16(_mm_srli_epi16(sum, AOM_BLEND_A64_ROUND_BITS - 1), zero));
            dst += dst_stride;
            src0 += src0_stride;
            src1 += src1_stride;
            mask += mask_stride;
        } while (--h);
    }
}

#endif // EN_AVX512_SUPPORT
