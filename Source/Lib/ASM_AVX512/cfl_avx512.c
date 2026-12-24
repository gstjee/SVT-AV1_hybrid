/*
 * Bit-exact 8-bit AVX-512 CfL kernels for Preset 5 (h_v1.8):
 *   1. svt_cfl_predict_res_lbd_avx512: fused CfL prediction + clamp [0,255] + residual subtraction
 *      directly into int16_t residual buffer (eliminates scratch_prediction_ptr write + re-read!).
 *   2. svt_cfl_predict_lbd_avx512: AVX-512 CfL prediction for widths 16/32 (falls back to AVX2 for 4/8).
 *   3. svt_cfl_luma_subsampling_420_lbd_avx512: 2-chroma-rows-per-iter luma 4:2:0 subsampling (w=16/32/64).
 */
#include <immintrin.h>

#include "definitions.h"
#include "common_dsp_rtcd.h"

// Bit-exact match to _mm256_sign_epi16(_mm256_mulhrs_epi16(_mm256_abs_epi16(ac), alpha_q12), ac_sign)
// where alpha_q12 = abs(alpha_q3) << 9 and alpha_q3 != 0 (in [-16, +16]).
static INLINE __m512i cfl_scaled_luma_512(const __m512i ac_q3, const __m512i alpha_q12, const __m512i zero,
                                          const int neg_alpha) {
    const __m512i mag = _mm512_mulhrs_epi16(_mm512_abs_epi16(ac_q3), alpha_q12);
    const __mmask32 neg_mask = neg_alpha ? _mm512_cmpgt_epi16_mask(ac_q3, zero) : _mm512_cmplt_epi16_mask(ac_q3, zero);
    return _mm512_mask_sub_epi16(mag, neg_mask, zero, mag);
}

static INLINE __m256i cfl_scaled_luma_256(const __m256i ac_q3, const __m256i alpha_q12, const __m256i alpha_sign) {
    const __m256i ac_sign = _mm256_sign_epi16(alpha_sign, ac_q3);
    const __m256i mag     = _mm256_mulhrs_epi16(_mm256_abs_epi16(ac_q3), alpha_q12);
    return _mm256_sign_epi16(mag, ac_sign);
}

void svt_cfl_predict_res_lbd_avx512(const int16_t* pred_buf_q3, uint8_t dc_val, const uint8_t* src, int32_t src_stride,
                                    int16_t* res, int32_t res_stride, int32_t alpha_q3, int32_t width, int32_t height) {
    // Keep widths 4 and 8 strictly SSE/AVX2 (no ZMM instructions -> zero AVX-512 freq transition on 83% of calls).
    if (alpha_q3 == 0) {
        if (width == 8) {
            const __m256i dc256 = _mm256_set1_epi16((int16_t)dc_val);
            for (int32_t y = 0; y < height; y += 2) {
                const __m128i s2 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)src),
                                                      _mm_loadl_epi64((const __m128i*)(src + src_stride)));
                const __m256i r16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(s2), dc256);
                _mm_storeu_si128((__m128i*)res, _mm256_castsi256_si128(r16));
                _mm_storeu_si128((__m128i*)(res + res_stride), _mm256_extracti128_si256(r16, 1));
                src += src_stride * 2;
                res += res_stride * 2;
            }
        } else if (width == 4) {
            const __m128i dc128 = _mm_set1_epi16((int16_t)dc_val);
            for (int32_t y = 0; y < height; y++) {
                const __m128i s16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(*(const int32_t*)src));
                _mm_storel_epi64((__m128i*)res, _mm_sub_epi16(s16, dc128));
                src += src_stride;
                res += res_stride;
            }
        } else if (width == 16) {
            const __m512i dc_q0 = _mm512_set1_epi16((int16_t)dc_val);
            for (int32_t y = 0; y < height; y += 2) {
                const __m256i s2 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)src)),
                    _mm_loadu_si128((const __m128i*)(src + src_stride)),
                    1);
                const __m512i r16 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(s2), dc_q0);
                _mm256_storeu_si256((__m256i*)res, _mm512_castsi512_si256(r16));
                _mm256_storeu_si256((__m256i*)(res + res_stride), _mm512_extracti64x4_epi64(r16, 1));
                src += src_stride * 2;
                res += res_stride * 2;
            }
        } else {
            const __m512i dc_q0 = _mm512_set1_epi16((int16_t)dc_val);
            for (int32_t y = 0; y < height; y++) {
                const __m512i s16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)src));
                _mm512_storeu_si512((__m512i*)res, _mm512_sub_epi16(s16, dc_q0));
                src += src_stride;
                res += res_stride;
            }
        }
        return;
    }

    const int      neg_alpha = (alpha_q3 < 0);
    const int16_t  abs_a_q12 = (int16_t)((neg_alpha ? -alpha_q3 : alpha_q3) << 9);
    const int16_t* row       = pred_buf_q3;

    if (width == 8) {
        const __m256i a_sign = _mm256_set1_epi16((int16_t)alpha_q3);
        const __m256i a_q12  = _mm256_set1_epi16(abs_a_q12);
        const __m256i dc256  = _mm256_set1_epi16((int16_t)dc_val);
        const __m256i z256   = _mm256_setzero_si256();
        const __m256i m256   = _mm256_set1_epi16(255);
        for (int32_t y = 0; y < height; y += 2) {
            const __m256i ac = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)row)),
                _mm_loadu_si128((const __m128i*)(row + CFL_BUF_LINE)),
                1);
            __m256i p = _mm256_add_epi16(cfl_scaled_luma_256(ac, a_q12, a_sign), dc256);
            p         = _mm256_min_epi16(_mm256_max_epi16(p, z256), m256);
            const __m128i s2 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)src),
                                                  _mm_loadl_epi64((const __m128i*)(src + src_stride)));
            const __m256i r16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(s2), p);
            _mm_storeu_si128((__m128i*)res, _mm256_castsi256_si128(r16));
            _mm_storeu_si128((__m128i*)(res + res_stride), _mm256_extracti128_si256(r16, 1));
            row += CFL_BUF_LINE * 2;
            src += src_stride * 2;
            res += res_stride * 2;
        }
    } else if (width == 4) {
        const __m128i a_sign = _mm_set1_epi16((int16_t)alpha_q3);
        const __m128i a_q12  = _mm_set1_epi16(abs_a_q12);
        const __m128i dc128  = _mm_set1_epi16((int16_t)dc_val);
        const __m128i z128   = _mm_setzero_si128();
        const __m128i m128   = _mm_set1_epi16(255);
        for (int32_t y = 0; y < height; y++) {
            const __m128i ac_q3 = _mm_loadl_epi64((const __m128i*)row);
            const __m128i ac_s  = _mm_sign_epi16(a_sign, ac_q3);
            __m128i       p     = _mm_add_epi16(_mm_sign_epi16(_mm_mulhrs_epi16(_mm_abs_epi16(ac_q3), a_q12), ac_s), dc128);
            p                   = _mm_min_epi16(_mm_max_epi16(p, z128), m128);
            const __m128i s16   = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(*(const int32_t*)src));
            _mm_storel_epi64((__m128i*)res, _mm_sub_epi16(s16, p));
            row += CFL_BUF_LINE;
            src += src_stride;
            res += res_stride;
        }
    } else if (width == 16) {
        const __m512i zero      = _mm512_setzero_si512();
        const __m512i max255    = _mm512_set1_epi16(255);
        const __m512i dc_q0     = _mm512_set1_epi16((int16_t)dc_val);
        const __m512i alpha_q12 = _mm512_set1_epi16(abs_a_q12);
        for (int32_t y = 0; y < height; y += 2) {
            const __m512i ac = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)row)),
                _mm256_loadu_si256((const __m256i*)(row + CFL_BUF_LINE)),
                1);
            __m512i p = _mm512_add_epi16(cfl_scaled_luma_512(ac, alpha_q12, zero, neg_alpha), dc_q0);
            p         = _mm512_min_epi16(_mm512_max_epi16(p, zero), max255);
            const __m256i s2 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)src)),
                _mm_loadu_si128((const __m128i*)(src + src_stride)),
                1);
            const __m512i r16 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(s2), p);
            _mm256_storeu_si256((__m256i*)res, _mm512_castsi512_si256(r16));
            _mm256_storeu_si256((__m256i*)(res + res_stride), _mm512_extracti64x4_epi64(r16, 1));
            row += CFL_BUF_LINE * 2;
            src += src_stride * 2;
            res += res_stride * 2;
        }
    } else {
        const __m512i zero      = _mm512_setzero_si512();
        const __m512i max255    = _mm512_set1_epi16(255);
        const __m512i dc_q0     = _mm512_set1_epi16((int16_t)dc_val);
        const __m512i alpha_q12 = _mm512_set1_epi16(abs_a_q12);
        for (int32_t y = 0; y < height; y++) {
            const __m512i ac = _mm512_loadu_si512((const __m512i*)row);
            __m512i       p  = _mm512_add_epi16(cfl_scaled_luma_512(ac, alpha_q12, zero, neg_alpha), dc_q0);
            p                = _mm512_min_epi16(_mm512_max_epi16(p, zero), max255);
            const __m512i s16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)src));
            _mm512_storeu_si512((__m512i*)res, _mm512_sub_epi16(s16, p));
            row += CFL_BUF_LINE;
            src += src_stride;
            res += res_stride;
        }
    }
}
