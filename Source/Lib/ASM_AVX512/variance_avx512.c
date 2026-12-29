/*
* Copyright(c) 2021 Intel Corporation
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
#include <string.h>

/* clang-format off */
DECLARE_ALIGNED(32, static const uint8_t, bilinear_filters_avx2[512]) = {
  16,  0, 16,  0, 16,  0, 16,  0, 16,  0, 16,  0, 16,  0, 16,  0,
  16,  0, 16,  0, 16,  0, 16,  0, 16,  0, 16,  0, 16,  0, 16,  0,
  14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2,
  14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2,
  12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4,
  12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4,
  10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6,
  10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6,
   8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,
   8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,
   6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,
   6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,  6, 10,
   4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,
   4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,  4, 12,
   2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,
   2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,  2, 14,
};
/* clang-format on */

#define FILTER_SRC(filter)                                     \
    do {                                                       \
        /* filter the source */                                \
        exp_src_lo = _mm512_maddubs_epi16(exp_src_lo, filter); \
        exp_src_hi = _mm512_maddubs_epi16(exp_src_hi, filter); \
                                                               \
        /* add 8 to source */                                  \
        exp_src_lo = _mm512_add_epi16(exp_src_lo, pw8);        \
        exp_src_hi = _mm512_add_epi16(exp_src_hi, pw8);        \
                                                               \
        /* divide source by 16 */                              \
        exp_src_lo = _mm512_srai_epi16(exp_src_lo, 4);         \
        exp_src_hi = _mm512_srai_epi16(exp_src_hi, 4);         \
    } while (0)

#define MERGE_WITH_SRC(src_reg, reg)                     \
    do {                                                 \
        exp_src_lo = _mm512_unpacklo_epi8(src_reg, reg); \
        exp_src_hi = _mm512_unpackhi_epi8(src_reg, reg); \
    } while (0)

#define LOAD_SRC_DST                                         \
    do {                                                     \
        /* load source and destination */                    \
        src_reg = _mm512_loadu_si512((__m512i const*)(src)); \
        dst_reg = _mm512_loadu_si512((__m512i const*)(dst)); \
    } while (0)

#define AVG_NEXT_SRC(src_reg, size_stride)                                                           \
    do {                                                                                             \
        /* average between current and next stride source */                                         \
        src_reg = _mm512_avg_epu8(src_reg, _mm512_loadu_si512((__m512i const*)(src + size_stride))); \
    } while (0)

#define MERGE_NEXT_SRC(src_reg, size_stride)                                              \
    do {                                                                                  \
        MERGE_WITH_SRC(src_reg, _mm512_loadu_si512((__m512i const*)(src + size_stride))); \
    } while (0)

#define CALC_SUM_SSE_INSIDE_LOOP                                      \
    do {                                                              \
        /* expand each byte to 2 bytes */                             \
        __m512i exp_dst_lo = _mm512_unpacklo_epi8(dst_reg, zero_reg); \
        __m512i exp_dst_hi = _mm512_unpackhi_epi8(dst_reg, zero_reg); \
        /* source - dest */                                           \
        exp_src_lo = _mm512_sub_epi16(exp_src_lo, exp_dst_lo);        \
        exp_src_hi = _mm512_sub_epi16(exp_src_hi, exp_dst_hi);        \
        /* caculate sum */                                            \
        sum_reg    = _mm512_add_epi16(sum_reg, exp_src_lo);           \
        exp_src_lo = _mm512_madd_epi16(exp_src_lo, exp_src_lo);       \
        sum_reg    = _mm512_add_epi16(sum_reg, exp_src_hi);           \
        exp_src_hi = _mm512_madd_epi16(exp_src_hi, exp_src_hi);       \
        /* calculate sse */                                           \
        sse_reg = _mm512_add_epi32(sse_reg, exp_src_lo);              \
        sse_reg = _mm512_add_epi32(sse_reg, exp_src_hi);              \
    } while (0)

// final calculation to sse
#define CALC_SSE                                                                                                       \
    do {                                                                                                               \
        __m512i sse_reg_hi = _mm512_bsrli_epi128(sse_reg, 8);                                                          \
        sse_reg            = _mm512_add_epi32(sse_reg, sse_reg_hi);                                                    \
        sse_reg_hi         = _mm512_bsrli_epi128(sse_reg, 4);                                                          \
        sse_reg            = _mm512_add_epi32(sse_reg, sse_reg_hi);                                                    \
        __m256i sse_tmp256 = _mm256_add_epi32(_mm512_castsi512_si256(sse_reg), _mm512_extracti64x4_epi64(sse_reg, 1)); \
        *((int*)sse)       = _mm_cvtsi128_si32(_mm256_castsi256_si128(sse_tmp256)) +                                   \
            _mm_cvtsi128_si32(_mm256_extractf128_si256(sse_tmp256, 1));                                                \
    } while (0)

// final calculation to sum
#define CALC_SUM                                                                                                       \
    do {                                                                                                               \
        __m512i sum_reg_lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(sum_reg));                                   \
        __m512i sum_reg_hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(sum_reg, 1));                             \
        sum_reg            = _mm512_add_epi32(sum_reg_lo, sum_reg_hi);                                                 \
        sum_reg_hi         = _mm512_bsrli_epi128(sum_reg, 8);                                                          \
        sum_reg            = _mm512_add_epi32(sum_reg, sum_reg_hi);                                                    \
        sum_reg_hi         = _mm512_bsrli_epi128(sum_reg, 4);                                                          \
        sum_reg            = _mm512_add_epi32(sum_reg, sum_reg_hi);                                                    \
        __m256i sum_tmp256 = _mm256_add_epi32(_mm512_castsi512_si256(sum_reg), _mm512_extracti64x4_epi64(sum_reg, 1)); \
        sum                = _mm_cvtsi128_si32(_mm256_castsi256_si128(sum_tmp256)) +                                   \
            _mm_cvtsi128_si32(_mm256_extractf128_si256(sum_tmp256, 1));                                                \
    } while (0)

// Functions related to sub pixel variance width 16
#define LOAD_SRC_DST_INSERT(src_stride, dst_stride)                                               \
    do {                                                                                          \
        /* load source and destination of 2 rows and insert*/                                     \
        src_reg = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((__m256i*)(src))), \
                                     _mm256_loadu_si256((__m256i*)(src + src_stride)),            \
                                     1);                                                          \
        dst_reg = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((__m256i*)(dst))), \
                                     _mm256_loadu_si256((__m256i*)(dst + dst_stride)),            \
                                     1);                                                          \
    } while (0)

#define AVG_NEXT_SRC_INSERT(src_reg, size_stride)                                                         \
    do {                                                                                                  \
        /* average between current and next stride source */                                              \
        src_reg = _mm512_avg_epu8(                                                                        \
            src_reg,                                                                                      \
            _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((__m256i*)(src + size_stride))), \
                               _mm256_loadu_si256((__m256i*)(src + (size_stride << 1))),                  \
                               1));                                                                       \
    } while (0)

#define MERGE_NEXT_SRC_INSERT(src_reg, size_stride)                                                                  \
    do {                                                                                                             \
        MERGE_WITH_SRC(src_reg,                                                                                      \
                       _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((__m256i*)(src + size_stride))), \
                                          _mm256_loadu_si256((__m256i*)(src + (src_stride + size_stride))),          \
                                          1));                                                                       \
    } while (0)

#define LOAD_SRC_NEXT_BYTE_INSERT                                                                          \
    do {                                                                                                   \
        /* load source and another source from next row   */                                               \
        src_reg = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((__m256i*)(src))),          \
                                     _mm256_loadu_si256((__m256i*)(src + src_stride)),                     \
                                     1);                                                                   \
        /* load source and next row source from 1 byte onwards   */                                        \
        src_next_reg = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((__m256i*)(src + 1))), \
                                          _mm256_loadu_si256((__m256i*)(src + src_stride + 1)),            \
                                          1);                                                              \
    } while (0)

#define LOAD_DST_INSERT                                                                           \
    do {                                                                                          \
        dst_reg = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((__m256i*)(dst))), \
                                     _mm256_loadu_si256((__m256i*)(dst + dst_stride)),            \
                                     1);                                                          \
    } while (0)

#define LOAD_SRC_MERGE_FILTER_256BIT(filter)                                               \
    do {                                                                                   \
        __m256i src_reg_0     = _mm256_loadu_si256((__m256i*)(src));                       \
        __m256i src_reg_1     = _mm256_loadu_si256((__m256i*)(src + 1));                   \
        __m256i src_lo        = _mm256_unpacklo_epi8(src_reg_0, src_reg_1);                \
        __m256i src_hi        = _mm256_unpackhi_epi8(src_reg_0, src_reg_1);                \
        __m256i filter_256bit = _mm512_castsi512_si256(filter);                            \
        __m256i pw8_256bit    = _mm512_extracti64x4_epi64(pw8, 1);                         \
        LOAD_DST_INSERT;                                                                   \
        /* filter the source */                                                            \
        src_lo = _mm256_maddubs_epi16(src_lo, filter_256bit);                              \
        src_hi = _mm256_maddubs_epi16(src_hi, filter_256bit);                              \
                                                                                           \
        /* add 8 to source */                                                              \
        src_lo = _mm256_add_epi16(src_lo, pw8_256bit);                                     \
        src_hi = _mm256_add_epi16(src_hi, pw8_256bit);                                     \
                                                                                           \
        /* divide source by 16 */                                                          \
        src_lo       = _mm256_srai_epi16(src_lo, 4);                                       \
        src_hi       = _mm256_srai_epi16(src_hi, 4);                                       \
        src_reg_0    = _mm256_packus_epi16(src_lo, src_hi);                                \
        src_next_reg = _mm512_inserti64x4(                                                 \
            _mm512_castsi256_si512(_mm512_extracti64x4_epi64(src_pack, 1)), src_reg_0, 1); \
    } while (0)

static INLINE unsigned int svt_aom_sub_pixel_variance64xh_avx512(const uint8_t* src, int src_stride, int x_offset,
                                                                 int y_offset, const uint8_t* dst, int dst_stride,
                                                                 int height, unsigned int* sse) {
    __m512i dst_reg, exp_src_lo, exp_src_hi;
    int     sum;
    __m512i sum_reg  = _mm512_set1_epi16(0);
    __m512i sse_reg  = _mm512_set1_epi16(0);
    __m512i zero_reg = _mm512_set1_epi16(0);

    // x_offset = 0 and y_offset = 0
    if (x_offset == 0) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i++) {
                __m512i src_reg;
                LOAD_SRC_DST;
                // expend each byte to 2 bytes
                MERGE_WITH_SRC(src_reg, zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride;
                dst += dst_stride;
            }
            // x_offset = 0 and y_offset = 4
        } else if (y_offset == 4) {
            for (int i = 0; i < height; i++) {
                __m512i src_reg;
                LOAD_SRC_DST;
                AVG_NEXT_SRC(src_reg, src_stride);
                // expend each byte to 2 bytes
                MERGE_WITH_SRC(src_reg, zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride;
                dst += dst_stride;
            }
            // x_offset = 0 and y_offset = bilin interpolation
        } else {
            y_offset <<= 5;
            __m256i filter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + y_offset));
            __m512i filter    = _mm512_castsi256_si512(filter256);
            filter            = _mm512_inserti64x4(filter, filter256, 1);
            __m512i pw8       = _mm512_set1_epi16(8);
            for (int i = 0; i < height; i++) {
                __m512i src_reg;
                LOAD_SRC_DST;
                MERGE_NEXT_SRC(src_reg, src_stride);
                FILTER_SRC(filter);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride;
                dst += dst_stride;
            }
        }
        // x_offset = 4  and y_offset = 0
    } else if (x_offset == 4) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i++) {
                __m512i src_reg;
                LOAD_SRC_DST;
                AVG_NEXT_SRC(src_reg, 1);
                // expand each byte to 2 bytes
                MERGE_WITH_SRC(src_reg, zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride;
                dst += dst_stride;
            }
            // x_offset = 4  and y_offset = 4
        } else if (y_offset == 4) {
            // load source and another source starting from the next
            // following byte
            __m512i src_reg = _mm512_loadu_si512((__m512i const*)(src));
            AVG_NEXT_SRC(src_reg, 1);
            for (int i = 0; i < height; i++) {
                __m512i src_avg = src_reg;
                src += src_stride;
                LOAD_SRC_DST;
                AVG_NEXT_SRC(src_reg, 1);
                // average between previous average to current average
                src_avg = _mm512_avg_epu8(src_avg, src_reg);
                // expand each byte to 2 bytes
                MERGE_WITH_SRC(src_avg, zero_reg);
                // save current source average
                CALC_SUM_SSE_INSIDE_LOOP;
                dst += dst_stride;
            }
            // x_offset = 4  and y_offset = bilin interpolation
        } else {
            y_offset <<= 5;
            __m256i filter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + y_offset));
            __m512i filter    = _mm512_castsi256_si512(filter256);
            filter            = _mm512_inserti64x4(filter, filter256, 1);
            __m512i pw8       = _mm512_set1_epi16(8);
            // load source and another source starting from the next
            // following byte
            __m512i src_reg = _mm512_loadu_si512((__m512i const*)(src));
            AVG_NEXT_SRC(src_reg, 1);
            for (int i = 0; i < height; i++) {
                // save current source average
                __m512i src_avg = src_reg;
                src += src_stride;
                LOAD_SRC_DST;
                AVG_NEXT_SRC(src_reg, 1);
                MERGE_WITH_SRC(src_avg, src_reg);
                FILTER_SRC(filter);
                CALC_SUM_SSE_INSIDE_LOOP;
                dst += dst_stride;
            }
        }
        // x_offset = bilin interpolation and y_offset = 0
    } else {
        if (y_offset == 0) {
            x_offset <<= 5;
            __m256i filter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + x_offset));
            __m512i filter    = _mm512_castsi256_si512(filter256);
            filter            = _mm512_inserti64x4(filter, filter256, 1);

            //Fiter fix
            __m512i pw8 = _mm512_set1_epi16(8);
            for (int i = 0; i < height; i++) {
                __m512i src_reg;
                LOAD_SRC_DST;
                MERGE_NEXT_SRC(src_reg, 1);
                FILTER_SRC(filter);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride;
                dst += dst_stride;
            }
            // x_offset = bilin interpolation and y_offset = 4
        } else if (y_offset == 4) {
            x_offset <<= 5;
            __m256i filter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + x_offset));
            __m512i filter    = _mm512_castsi256_si512(filter256);
            filter            = _mm512_inserti64x4(filter, filter256, 1);
            __m512i pw8       = _mm512_set1_epi16(8);
            __m512i src_reg   = _mm512_loadu_si512((__m512i const*)(src));
            MERGE_NEXT_SRC(src_reg, 1);
            FILTER_SRC(filter);
            // convert each 16 bit to 8 bit to each low and high lane source
            __m512i src_pack = _mm512_packus_epi16(exp_src_lo, exp_src_hi);
            for (int i = 0; i < height; i++) {
                src += src_stride;
                LOAD_SRC_DST;
                MERGE_NEXT_SRC(src_reg, 1);
                FILTER_SRC(filter);
                src_reg = _mm512_packus_epi16(exp_src_lo, exp_src_hi);
                // average between previous pack to the current
                src_pack = _mm512_avg_epu8(src_pack, src_reg);
                MERGE_WITH_SRC(src_pack, zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src_pack = src_reg;
                dst += dst_stride;
            }
            // x_offset = bilin interpolation and y_offset = bilin interpolation
        } else {
            x_offset <<= 5;
            y_offset <<= 5;

            __m256i xfilter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + x_offset));
            __m512i xfilter    = _mm512_castsi256_si512(xfilter256);
            xfilter            = _mm512_inserti64x4(xfilter, xfilter256, 1);

            __m256i yfilter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + y_offset));
            __m512i yfilter    = _mm512_castsi256_si512(yfilter256);
            yfilter            = _mm512_inserti64x4(yfilter, yfilter256, 1);

            __m512i pw8 = _mm512_set1_epi16(8);
            // load source and another source starting from the next
            // following byte
            __m512i src_reg = _mm512_loadu_si512((__m256i const*)(src));
            MERGE_NEXT_SRC(src_reg, 1);

            FILTER_SRC(xfilter);
            // convert each 16 bit to 8 bit to each low and high lane source
            __m512i src_pack = _mm512_packus_epi16(exp_src_lo, exp_src_hi);
            for (int i = 0; i < height; i++) {
                src += src_stride;
                LOAD_SRC_DST;
                MERGE_NEXT_SRC(src_reg, 1);
                FILTER_SRC(xfilter);
                src_reg = _mm512_packus_epi16(exp_src_lo, exp_src_hi);
                // merge previous pack to current pack source
                MERGE_WITH_SRC(src_pack, src_reg);
                // filter the source
                FILTER_SRC(yfilter);
                src_pack = src_reg;
                CALC_SUM_SSE_INSIDE_LOOP;
                dst += dst_stride;
            }
        }
    }

    CALC_SSE;
    CALC_SUM;
    return sum;
}

static INLINE unsigned int svt_aom_sub_pixel_variance32xh_avx512(const uint8_t* src, int src_stride, int x_offset,
                                                                 int y_offset, const uint8_t* dst, int dst_stride,
                                                                 int height, unsigned int* sse) {
    __m512i src_reg, dst_reg, exp_src_lo, exp_src_hi;
    int     sum;
    __m512i sum_reg  = _mm512_set1_epi16(0);
    __m512i sse_reg  = _mm512_set1_epi16(0);
    __m512i zero_reg = _mm512_set1_epi16(0);

    // x_offset = 0 and y_offset = 0
    if (x_offset == 0) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 2) {
                LOAD_SRC_DST_INSERT(src_stride, dst_stride);
                // expend each byte to 2 bytes
                MERGE_WITH_SRC(src_reg, zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += (src_stride << 1);
                dst += (dst_stride << 1);
            }
            // x_offset = 0 and y_offset = 4
        } else if (y_offset == 4) {
            for (int i = 0; i < height; i += 2) {
                LOAD_SRC_DST_INSERT(src_stride, dst_stride);
                AVG_NEXT_SRC_INSERT(src_reg, src_stride);
                // expend each byte to 2 bytes
                MERGE_WITH_SRC(src_reg, zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += (src_stride << 1);
                dst += (dst_stride << 1);
            }
            // x_offset = 0 and y_offset = bilin interpolation
        } else {
            y_offset <<= 5;
            __m256i yfilter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + y_offset));
            __m512i filter     = _mm512_castsi256_si512(yfilter256);
            filter             = _mm512_inserti64x4(filter, yfilter256, 1);
            __m512i pw8        = _mm512_set1_epi16(8);
            for (int i = 0; i < height; i += 2) {
                LOAD_SRC_DST_INSERT(src_stride, dst_stride);
                MERGE_NEXT_SRC_INSERT(src_reg, src_stride);
                FILTER_SRC(filter);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += (src_stride << 1);
                dst += (dst_stride << 1);
            }
        }
        // x_offset = 4  and y_offset = 0
    } else if (x_offset == 4) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 2) {
                __m512i src_next_reg;
                LOAD_SRC_NEXT_BYTE_INSERT;
                LOAD_DST_INSERT;
                /* average between current and next stride source */
                src_reg = _mm512_avg_epu8(src_reg, src_next_reg);
                // expand each byte to 2 bytes
                MERGE_WITH_SRC(src_reg, zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += (src_stride << 1);
                dst += (dst_stride << 1);
            }
            // x_offset = 4  and y_offset = 4
        } else if (y_offset == 4) {
            __m512i src_next_reg;
            // load and insert source and next row source
            LOAD_SRC_NEXT_BYTE_INSERT;
            __m512i src_avg = _mm512_avg_epu8(src_reg, src_next_reg);
            src += src_stride << 1;
            for (int i = 0; i < height - 2; i += 2) {
                LOAD_SRC_NEXT_BYTE_INSERT;
                src_next_reg     = _mm512_avg_epu8(src_reg, src_next_reg);
                __m512i src_temp = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_extracti64x4_epi64(src_avg, 1)),
                                                      _mm512_castsi512_si256(src_next_reg),
                                                      1);
                src_temp         = _mm512_avg_epu8(src_avg, src_temp);
                LOAD_DST_INSERT;
                // expand each byte to 2 bytes
                MERGE_WITH_SRC(src_temp, zero_reg);
                // save current source average
                src_avg = src_next_reg;
                CALC_SUM_SSE_INSIDE_LOOP;
                dst += dst_stride << 1;
                src += src_stride << 1;
            }
            // last 2 rows processing happens here
            __m256i src_reg_0 = _mm256_avg_epu8(_mm256_loadu_si256((__m256i*)(src)),
                                                _mm256_loadu_si256((__m256i*)(src + 1)));
            src_next_reg      = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm512_extracti64x4_epi64(src_avg, 1)), src_reg_0, 1);
            LOAD_DST_INSERT;
            src_avg = _mm512_avg_epu8(src_avg, src_next_reg);
            MERGE_WITH_SRC(src_avg, zero_reg);
            CALC_SUM_SSE_INSIDE_LOOP;
        } else {
            // x_offset = 4  and y_offset = bilin interpolation
            y_offset <<= 5;
            __m256i yfilter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + y_offset));
            __m512i filter     = _mm512_castsi256_si512(yfilter256);
            filter             = _mm512_inserti64x4(filter, yfilter256, 1);
            __m512i pw8        = _mm512_set1_epi16(8);
            // load and insert source and next row source
            __m512i src_next_reg;
            LOAD_SRC_NEXT_BYTE_INSERT;
            __m512i src_avg = _mm512_avg_epu8(src_reg, src_next_reg);
            src += src_stride << 1;
            for (int i = 0; i < height - 2; i += 2) {
                LOAD_SRC_NEXT_BYTE_INSERT;
                src_next_reg     = _mm512_avg_epu8(src_reg, src_next_reg);
                __m512i src_temp = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_extracti64x4_epi64(src_avg, 1)),
                                                      _mm512_castsi512_si256(src_next_reg),
                                                      1);
                LOAD_DST_INSERT;
                MERGE_WITH_SRC(src_avg, src_temp);
                // save current source average
                src_avg = src_next_reg;
                FILTER_SRC(filter);
                CALC_SUM_SSE_INSIDE_LOOP;
                dst += dst_stride << 1;
                src += src_stride << 1;
            }
            // last 2 rows processing happens here
            __m256i src_reg_0 = _mm256_loadu_si256((__m256i*)(src));
            __m256i src_reg_1 = _mm256_loadu_si256((__m256i*)(src + 1));
            src_reg_0         = _mm256_avg_epu8(src_reg_0, src_reg_1);
            src_next_reg      = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm512_extracti64x4_epi64(src_avg, 1)), src_reg_0, 1);
            LOAD_DST_INSERT;
            MERGE_WITH_SRC(src_avg, src_next_reg);
            FILTER_SRC(filter);
            CALC_SUM_SSE_INSIDE_LOOP;
        }
        //  // x_offset = bilin interpolation and y_offset = 0
    } else {
        if (y_offset == 0) {
            __m512i filter, pw8;
            __m256i xfilter256;
            x_offset <<= 5;
            xfilter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + x_offset));
            filter     = _mm512_castsi256_si512(xfilter256);
            filter     = _mm512_inserti64x4(filter, xfilter256, 1);
            pw8        = _mm512_set1_epi16(8);
            for (int i = 0; i < height; i += 2) {
                LOAD_SRC_DST_INSERT(src_stride, dst_stride);
                MERGE_NEXT_SRC_INSERT(src_reg, 1);
                FILTER_SRC(filter);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += (src_stride << 1);
                dst += (dst_stride << 1);
            }
            // x_offset = bilin interpolation and y_offset = 4
        } else if (y_offset == 4) {
            __m512i filter, pw8, src_next_reg, src_pack;
            __m256i xfilter256;
            x_offset <<= 5;
            xfilter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + x_offset));
            filter     = _mm512_castsi256_si512(xfilter256);
            filter     = _mm512_inserti64x4(filter, xfilter256, 1);
            pw8        = _mm512_set1_epi16(8);
            // load and insert source and next row source
            LOAD_SRC_NEXT_BYTE_INSERT;
            MERGE_WITH_SRC(src_reg, src_next_reg);
            FILTER_SRC(filter);
            // convert each 16 bit to 8 bit to each low and high lane source
            src_pack = _mm512_packus_epi16(exp_src_lo, exp_src_hi);
            src += src_stride << 1;
            for (int i = 0; i < height - 2; i += 2) {
                LOAD_SRC_NEXT_BYTE_INSERT;
                LOAD_DST_INSERT;
                MERGE_WITH_SRC(src_reg, src_next_reg);
                FILTER_SRC(filter);
                src_reg      = _mm512_packus_epi16(exp_src_lo, exp_src_hi);
                src_next_reg = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm512_extracti64x4_epi64(src_pack, 1)), _mm512_castsi512_si256(src_reg), 1);

                // average between previous pack to the current
                src_pack = _mm512_avg_epu8(src_pack, src_next_reg);
                MERGE_WITH_SRC(src_pack, zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src_pack = src_reg;
                src += src_stride << 1;
                dst += dst_stride << 1;
            }
            // last 2 rows processing happens here
            LOAD_SRC_MERGE_FILTER_256BIT(filter);
            // average between previous pack to the current
            src_pack = _mm512_avg_epu8(src_pack, src_next_reg);
            MERGE_WITH_SRC(src_pack, zero_reg);
            CALC_SUM_SSE_INSIDE_LOOP;
        } else {
            // x_offset = bilin interpolation and y_offset = bilin interpolation
            __m512i xfilter, yfilter, pw8, src_next_reg, src_pack;
            __m256i xfilter256, yfilter256;
            x_offset <<= 5;
            y_offset <<= 5;

            xfilter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + x_offset));
            xfilter    = _mm512_castsi256_si512(xfilter256);
            xfilter    = _mm512_inserti64x4(xfilter, xfilter256, 1);

            yfilter256 = _mm256_load_si256((__m256i const*)(bilinear_filters_avx2 + y_offset));
            yfilter    = _mm512_castsi256_si512(yfilter256);
            yfilter    = _mm512_inserti64x4(yfilter, yfilter256, 1);
            pw8        = _mm512_set1_epi16(8);

            // load and insert source and next row source
            LOAD_SRC_NEXT_BYTE_INSERT;
            MERGE_WITH_SRC(src_reg, src_next_reg);
            FILTER_SRC(xfilter);
            // convert each 16 bit to 8 bit to each low and high lane source
            src_pack = _mm512_packus_epi16(exp_src_lo, exp_src_hi);
            src += src_stride << 1;
            for (int i = 0; i < height - 2; i += 2) {
                LOAD_SRC_NEXT_BYTE_INSERT;
                LOAD_DST_INSERT;
                MERGE_WITH_SRC(src_reg, src_next_reg);
                FILTER_SRC(xfilter);
                src_reg      = _mm512_packus_epi16(exp_src_lo, exp_src_hi);
                src_next_reg = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm512_extracti64x4_epi64(src_pack, 1)), _mm512_castsi512_si256(src_reg), 1);

                // average between previous pack to the current
                MERGE_WITH_SRC(src_pack, src_next_reg);
                // filter the source
                FILTER_SRC(yfilter);
                src_pack = src_reg;
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride << 1;
                dst += dst_stride << 1;
            }
            // last 2 rows processing happens here
            LOAD_SRC_MERGE_FILTER_256BIT(xfilter);

            MERGE_WITH_SRC(src_pack, src_next_reg);
            FILTER_SRC(yfilter);
            CALC_SUM_SSE_INSIDE_LOOP;
        }
    }

    CALC_SSE;
    CALC_SUM;
    return sum;
}

#define AOM_SUB_PIXEL_VAR_AVX512(w, h, wf, wlog2, hlog2)                                      \
    unsigned int svt_aom_sub_pixel_variance##w##x##h##_avx512(const uint8_t* src,             \
                                                              int            src_stride,      \
                                                              int            x_offset,        \
                                                              int            y_offset,        \
                                                              const uint8_t* dst,             \
                                                              int            dst_stride,      \
                                                              unsigned int*  sse_ptr) {       \
        /*Avoid overflow in helper by capping height (h is a power of two up to 128).*/       \
        const int    hf  = (h) >> ((h) > 64);                                                 \
        const int    wf2 = AOMMIN(wf, 128);                                                   \
        unsigned int sse = 0;                                                                 \
        int          se  = 0;                                                                 \
        for (int i = 0; i < (w / wf2); ++i) {                                                 \
            const uint8_t* src_ptr = src;                                                     \
            const uint8_t* dst_ptr = dst;                                                     \
            for (int j = 0; j < (h / hf); ++j) {                                              \
                unsigned int sse2;                                                            \
                const int    se2 = svt_aom_sub_pixel_variance##wf##xh_avx512(                 \
                    src_ptr, src_stride, x_offset, y_offset, dst_ptr, dst_stride, hf, &sse2); \
                dst_ptr += hf * dst_stride;                                                   \
                src_ptr += hf * src_stride;                                                   \
                se += se2;                                                                    \
                sse += sse2;                                                                  \
            }                                                                                 \
            src += wf;                                                                        \
            dst += wf;                                                                        \
        }                                                                                     \
        *sse_ptr = sse;                                                                       \
        return sse - (unsigned int)(((int64_t)se * se) >> (wlog2 + hlog2));                   \
    }

AOM_SUB_PIXEL_VAR_AVX512(128, 128, 64, 7, 7);
AOM_SUB_PIXEL_VAR_AVX512(128, 64, 64, 7, 6);
AOM_SUB_PIXEL_VAR_AVX512(64, 128, 64, 6, 7);
AOM_SUB_PIXEL_VAR_AVX512(64, 64, 64, 6, 6);
AOM_SUB_PIXEL_VAR_AVX512(64, 32, 64, 6, 5);

AOM_SUB_PIXEL_VAR_AVX512(32, 64, 32, 5, 6);
AOM_SUB_PIXEL_VAR_AVX512(32, 32, 32, 5, 5);
AOM_SUB_PIXEL_VAR_AVX512(32, 16, 32, 5, 4);
AOM_SUB_PIXEL_VAR_AVX512(32, 8, 32, 5, 3);
AOM_SUB_PIXEL_VAR_AVX512(64, 16, 64, 6, 4);

static INLINE __m128i mm512_add_hi_lo_epi16(const __m512i val) {
    const __m256i val_lo = _mm512_castsi512_si256(val);
    const __m256i val_hi = _mm512_extracti64x4_epi64(val, 1);
    const __m256i val2   = _mm256_add_epi16(val_lo, val_hi);

    return _mm_add_epi16(_mm256_castsi256_si128(val2), _mm256_extractf128_si256(val2, 1));
}

static INLINE __m128i mm512_sum_to_128_epi32(const __m512i val) {
    const __m256i val_lo = _mm512_castsi512_si256(val);
    const __m256i val_hi = _mm512_extracti64x4_epi64(val, 1);
    const __m256i val2   = _mm256_add_epi32(val_lo, val_hi);

    return _mm_add_epi32(_mm256_castsi256_si128(val2), _mm256_extractf128_si256(val2, 1));
}

static INLINE int variance_final_from_32bit_sum_avx512(__m512i vsse, __m128i vsum, unsigned int* const sse) {
    // extract the low lane and add it to the high lane
    const __m128i sse_reg_128 = mm512_sum_to_128_epi32(vsse);

    // unpack sse and sum registers and add
    const __m128i sse_sum_lo = _mm_unpacklo_epi32(sse_reg_128, vsum);
    const __m128i sse_sum_hi = _mm_unpackhi_epi32(sse_reg_128, vsum);
    const __m128i sse_sum    = _mm_add_epi32(sse_sum_lo, sse_sum_hi);

    // perform the final summation and extract the results
    const __m128i res = _mm_add_epi32(sse_sum, _mm_srli_si128(sse_sum, 8));
    *((int*)sse)      = _mm_cvtsi128_si32(res);
    return _mm_extract_epi32(res, 1);
}

static INLINE __m512i sum_to_32bit_avx512(const __m512i sum) {
    const __m512i sum_lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(sum));
    const __m512i sum_hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(sum, 1));
    return _mm512_add_epi32(sum_lo, sum_hi);
}

static INLINE void variance_kernel_avx512(const __m512i src, const __m512i ref, __m512i* const sse,
                                          __m512i* const sum) {
    const __m512i adj_sub = _mm512_set1_epi16(0xff01); // (1,-1)

    // unpack into pairs of source and reference values
    const __m512i src_ref0 = _mm512_unpacklo_epi8(src, ref);
    const __m512i src_ref1 = _mm512_unpackhi_epi8(src, ref);

    // subtract adjacent elements using src*1 + ref*-1
    const __m512i diff0 = _mm512_maddubs_epi16(src_ref0, adj_sub);
    const __m512i diff1 = _mm512_maddubs_epi16(src_ref1, adj_sub);
    const __m512i madd0 = _mm512_madd_epi16(diff0, diff0);
    const __m512i madd1 = _mm512_madd_epi16(diff1, diff1);

    // add to the running totals
    *sum = _mm512_add_epi16(*sum, _mm512_add_epi16(diff0, diff1));
    *sse = _mm512_add_epi32(*sse, _mm512_add_epi32(madd0, madd1));
}

static INLINE int variance_final_512_avx512(__m512i vsse, __m512i vsum, unsigned int* const sse) {
    // extract the low lane and add it to the high lane
    const __m128i vsum_128  = mm512_add_hi_lo_epi16(vsum);
    const __m128i vsum_64   = _mm_add_epi16(vsum_128, _mm_srli_si128(vsum_128, 8));
    const __m128i sum_int32 = _mm_cvtepi16_epi32(vsum_64);
    return variance_final_from_32bit_sum_avx512(vsse, sum_int32, sse);
}

static INLINE int variance_final_1024_avx512(__m512i vsse, __m512i vsum, unsigned int* const sse) {
    // extract the low lane and add it to the high lane
    const __m128i vsum_128 = mm512_add_hi_lo_epi16(vsum);
    const __m128i vsum_64  = _mm_add_epi32(_mm_cvtepi16_epi32(vsum_128),
                                           _mm_cvtepi16_epi32(_mm_srli_si128(vsum_128, 8)));
    return variance_final_from_32bit_sum_avx512(vsse, vsum_64, sse);
}

static INLINE int variance_final_2048_avx512(__m512i vsse, __m512i vsum, unsigned int* const sse) {
    vsum                   = sum_to_32bit_avx512(vsum);
    const __m128i vsum_128 = mm512_sum_to_128_epi32(vsum);
    return variance_final_from_32bit_sum_avx512(vsse, vsum_128, sse);
}

static INLINE void variance16_avx512(const uint8_t* src, const int src_stride, const uint8_t* ref, const int ref_stride,
                                     const int h, __m512i* const vsse, __m512i* const vsum) {
    *vsum = _mm512_setzero_si512();

    for (int i = 0; i < (h >> 2); i++) {
        const __m512i s = _mm512_inserti32x4(
            _mm512_inserti32x4(
                _mm512_inserti32x4(_mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)src)),
                                   _mm_loadu_si128((const __m128i*)(src + src_stride)),
                                   1),
                _mm_loadu_si128((const __m128i*)(src + 2 * src_stride)),
                2),
            _mm_loadu_si128((const __m128i*)(src + 3 * src_stride)),
            3);
        const __m512i r = _mm512_inserti32x4(
            _mm512_inserti32x4(
                _mm512_inserti32x4(_mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)ref)),
                                   _mm_loadu_si128((const __m128i*)(ref + ref_stride)),
                                   1),
                _mm_loadu_si128((const __m128i*)(ref + 2 * ref_stride)),
                2),
            _mm_loadu_si128((const __m128i*)(ref + 3 * ref_stride)),
            3);

        variance_kernel_avx512(s, r, vsse, vsum);

        src += (src_stride << 2);
        ref += (ref_stride << 2);
    }
}

static INLINE void variance32_avx512(const uint8_t* src, const int src_stride, const uint8_t* ref, const int ref_stride,
                                     const int h, __m512i* const vsse, __m512i* const vsum) {
    *vsum = _mm512_setzero_si512();

    for (int i = 0; i < (h >> 1); i++) {
        const __m512i s = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((__m256i const*)src)),
                                             _mm256_loadu_si256((__m256i const*)(src + src_stride)),
                                             1);
        const __m512i r = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((__m256i const*)ref)),
                                             _mm256_loadu_si256((__m256i const*)(ref + ref_stride)),
                                             1);

        variance_kernel_avx512(s, r, vsse, vsum);

        src += (src_stride << 1);
        ref += (ref_stride << 1);
    }
}

static INLINE void variance64_avx512(const uint8_t* src, const int src_stride, const uint8_t* ref, const int ref_stride,
                                     const int h, __m512i* const vsse, __m512i* const vsum) {
    *vsum = _mm512_setzero_si512();

    for (int i = 0; i < h; i++) {
        const __m512i s = _mm512_loadu_si512((__m512i const*)(src));
        const __m512i r = _mm512_loadu_si512((__m512i const*)(ref));
        variance_kernel_avx512(s, r, vsse, vsum);

        src += src_stride;
        ref += ref_stride;
    }
}

static INLINE void variance128_avx512(const uint8_t* src, const int src_stride, const uint8_t* ref,
                                      const int ref_stride, const int h, __m512i* const vsse, __m512i* const vsum) {
    *vsum = _mm512_setzero_si512();

    for (int i = 0; i < h; i++) {
        __m512i s = _mm512_loadu_si512((__m512i const*)(src));
        __m512i r = _mm512_loadu_si512((__m512i const*)(ref));
        variance_kernel_avx512(s, r, vsse, vsum);

        s = _mm512_loadu_si512((__m512i const*)(src + 64));
        r = _mm512_loadu_si512((__m512i const*)(ref + 64));
        variance_kernel_avx512(s, r, vsse, vsum);

        src += src_stride;
        ref += ref_stride;
    }
}

#define AOM_VAR_LOOP_AVX512(bw, bh, bits, uh)                                                        \
    unsigned int svt_aom_variance##bw##x##bh##_avx512(                                               \
        const uint8_t* src, int src_stride, const uint8_t* ref, int ref_stride, unsigned int* sse) { \
        __m512i vsse = _mm512_setzero_si512();                                                       \
        __m512i vsum = _mm512_setzero_si512();                                                       \
        for (int i = 0; i < (bh / uh); i++) {                                                        \
            __m512i vsum16;                                                                          \
            variance##bw##_avx512(src, src_stride, ref, ref_stride, uh, &vsse, &vsum16);             \
            vsum = _mm512_add_epi32(vsum, sum_to_32bit_avx512(vsum16));                              \
            src += uh * src_stride;                                                                  \
            ref += uh * ref_stride;                                                                  \
        }                                                                                            \
        const __m128i vsum_128 = mm512_sum_to_128_epi32(vsum);                                       \
        const int     sum      = variance_final_from_32bit_sum_avx512(vsse, vsum_128, sse);          \
        return *sse - (unsigned int)(((int64_t)sum * sum) >> bits);                                  \
    }

AOM_VAR_LOOP_AVX512(64, 64, 12, 32); // 64x32 * ( 64/32)
AOM_VAR_LOOP_AVX512(64, 128, 13, 32); // 64x32 * (128/32)
AOM_VAR_LOOP_AVX512(128, 64, 13, 16); // 128x16 * ( 64/16)
AOM_VAR_LOOP_AVX512(128, 128, 14, 16); // 128x16 * (128/16)

#define AOM_VAR_NO_LOOP_AVX512(bw, bh, bits, max_pixel)                                              \
    unsigned int svt_aom_variance##bw##x##bh##_avx512(                                               \
        const uint8_t* src, int src_stride, const uint8_t* ref, int ref_stride, unsigned int* sse) { \
        __m512i vsse = _mm512_setzero_si512();                                                       \
        __m512i vsum = _mm512_setzero_si512();                                                       \
        variance##bw##_avx512(src, src_stride, ref, ref_stride, bh, &vsse, &vsum);                   \
        const int sum = variance_final_##max_pixel##_avx512(vsse, vsum, sse);                        \
        return *sse - (uint32_t)(((int64_t)sum * sum) >> bits);                                      \
    }

AOM_VAR_NO_LOOP_AVX512(16, 16, 8, 512);
AOM_VAR_NO_LOOP_AVX512(16, 32, 9, 512);
AOM_VAR_NO_LOOP_AVX512(16, 64, 10, 1024);
AOM_VAR_NO_LOOP_AVX512(32, 8, 8, 512);
AOM_VAR_NO_LOOP_AVX512(32, 16, 9, 512);
AOM_VAR_NO_LOOP_AVX512(32, 32, 10, 1024);
AOM_VAR_NO_LOOP_AVX512(32, 64, 11, 2048);

AOM_VAR_NO_LOOP_AVX512(64, 16, 10, 1024);
AOM_VAR_NO_LOOP_AVX512(64, 32, 11, 2048);

extern void svt_aom_downsample_2d_avx2(uint8_t* input_samples, uint32_t input_stride, uint32_t input_area_width,
                                       uint32_t input_area_height, uint8_t* decim_samples, uint32_t decim_stride,
                                       uint32_t decim_step);

void svt_aom_downsample_2d_avx512(uint8_t* input_samples, uint32_t input_stride, uint32_t input_area_width,
                                  uint32_t input_area_height, uint8_t* decim_samples, uint32_t decim_stride,
                                  uint32_t decim_step) {
    if (decim_step != 2) {
        svt_aom_downsample_2d_avx2(
            input_samples, input_stride, input_area_width, input_area_height, decim_samples, decim_stride, decim_step);
        return;
    }

    const __m512i ones    = _mm512_set1_epi8(1);
    const __m512i round_2 = _mm512_set1_epi16(2);
    const uint32_t stride2 = input_stride << 1;
    const uint32_t w64     = input_area_width & ~63u;
    const uint32_t rem     = input_area_width - w64;
    const __mmask64 in_mask  = rem ? (((uint64_t)1 << rem) - 1) : 0;
    const uint32_t  out_rem  = rem >> 1;
    const __mmask32 out_mask = out_rem ? (((uint32_t)1 << out_rem) - 1) : 0;
    uint8_t* in_ptr          = input_samples + input_stride;
    uint8_t* out_ptr         = decim_samples;

    for (uint32_t vert_idx = 1; vert_idx < input_area_height; vert_idx += 2) {
        const uint8_t* prev_in_line = in_ptr - input_stride;
        uint32_t       dx           = 0;
        for (uint32_t hx = 0; hx < w64; hx += 64, dx += 32) {
            const __m512i p = _mm512_loadu_si512((const __m512i*)(prev_in_line + hx));
            const __m512i c = _mm512_loadu_si512((const __m512i*)(in_ptr + hx));
            const __m512i s = _mm512_srli_epi16(
                _mm512_add_epi16(_mm512_add_epi16(_mm512_maddubs_epi16(p, ones), _mm512_maddubs_epi16(c, ones)),
                                 round_2),
                2);
            _mm256_storeu_si256((__m256i*)(out_ptr + dx), _mm512_cvtepi16_epi8(s));
        }
        if (out_rem) {
            const __m512i p = _mm512_maskz_loadu_epi8(in_mask, prev_in_line + w64);
            const __m512i c = _mm512_maskz_loadu_epi8(in_mask, in_ptr + w64);
            const __m512i s = _mm512_srli_epi16(
                _mm512_add_epi16(_mm512_add_epi16(_mm512_maddubs_epi16(p, ones), _mm512_maddubs_epi16(c, ones)),
                                 round_2),
                2);
            _mm256_mask_storeu_epi8(out_ptr + dx, out_mask, _mm512_cvtepi16_epi8(s));
        }
        in_ptr += stride2;
        out_ptr += decim_stride;
    }
}

// 64 bytes = 64 / w rows of a w-wide block
static INLINE __m512i load_rows_64b(const uint8_t* p, const int stride, const int w) {
    if (w == 64) {
        return _mm512_loadu_si512((const __m512i*)p);
    }
    if (w == 32) {
        return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)p)),
                                  _mm256_loadu_si256((const __m256i*)(p + stride)),
                                  1);
    }
    const __m256i lo = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)p)), _mm_loadu_si128((const __m128i*)(p + stride)), 1);
    const __m256i hi = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(p + 2 * stride))),
        _mm_loadu_si128((const __m128i*)(p + 3 * stride)),
        1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static INLINE uint32_t variance_reduce_avx512(const __m512i vsse, const __m512i vsum, const int log2_n, uint32_t* sse) {
    const int sum = _mm512_reduce_add_epi32(_mm512_madd_epi16(vsum, _mm512_set1_epi16(1)));
    *sse          = (uint32_t)_mm512_reduce_add_epi32(vsse);
    return *sse - (uint32_t)(((int64_t)sum * sum) >> log2_n);
}

// Bilinear half-pel variances of the four cardinal neighbours of the full-pel position ref (left, right, up, down),
// identical to sub_pixel_variance at (ref - 1, 4, 0), (ref, 4, 0), (ref - stride, 0, 4), (ref, 0, 4). w: 16, 32, 64.
void svt_aom_sub_pixel_variance_cross_half_avx512(const uint8_t* ref, int ref_stride, const uint8_t* src,
                                                  int src_stride, int w, int h, uint32_t var[4], uint32_t sse[4]) {
    const int rows = 64 / w;
    __m512i   vsse[4], vsum[4];
    for (int k = 0; k < 4; k++) {
        vsse[k] = _mm512_setzero_si512();
        vsum[k] = _mm512_setzero_si512();
    }
    for (int y = 0; y < h; y += rows) {
        const __m512i s = load_rows_64b(src, src_stride, w);
        const __m512i c = load_rows_64b(ref, ref_stride, w);
        const __m512i l = load_rows_64b(ref - 1, ref_stride, w);
        const __m512i r = load_rows_64b(ref + 1, ref_stride, w);
        const __m512i u = load_rows_64b(ref - ref_stride, ref_stride, w);
        const __m512i d = load_rows_64b(ref + ref_stride, ref_stride, w);
        variance_kernel_avx512(s, _mm512_avg_epu8(l, c), &vsse[0], &vsum[0]);
        variance_kernel_avx512(s, _mm512_avg_epu8(c, r), &vsse[1], &vsum[1]);
        variance_kernel_avx512(s, _mm512_avg_epu8(u, c), &vsse[2], &vsum[2]);
        variance_kernel_avx512(s, _mm512_avg_epu8(c, d), &vsse[3], &vsum[3]);
        src += rows * src_stride;
        ref += rows * ref_stride;
    }
    const int log2_n = (w == 64 ? 6 : w == 32 ? 5 : 4) + (h == 64 ? 6 : h == 32 ? 5 : h == 16 ? 4 : 3);
    for (int k = 0; k < 4; k++) {
        var[k] = variance_reduce_avx512(vsse[k], vsum[k], log2_n, &sse[k]);
    }
}

// ---------- h_v1.5: sub_pixel_variance for widths 16, 8, 4 (4 rows/iter) ----------
// Upgrades 16x* from AVX2->AVX-512, and 8x*/4x* from SSSE3->AVX2/SSE4.1+4-row packing.

static INLINE __m512i load_bilinear_filter_512(const int offset) {
    const __m256i f256 = _mm256_load_si256((const __m256i*)(bilinear_filters_avx2 + (offset << 5)));
    return _mm512_inserti64x4(_mm512_castsi256_si512(f256), f256, 1);
}

static INLINE __m512i subpix_filter_rows_512(const __m512i a, const __m512i b, const __m512i filter, const __m512i pw8) {
    __m512i lo = _mm512_unpacklo_epi8(a, b);
    __m512i hi = _mm512_unpackhi_epi8(a, b);
    lo         = _mm512_srai_epi16(_mm512_add_epi16(_mm512_maddubs_epi16(lo, filter), pw8), 4);
    hi         = _mm512_srai_epi16(_mm512_add_epi16(_mm512_maddubs_epi16(hi, filter), pw8), 4);
    return _mm512_packus_epi16(lo, hi);
}

static INLINE unsigned int svt_aom_sub_pixel_variance16xh_avx512(const uint8_t* src, int src_stride, int x_offset,
                                                                 int y_offset, const uint8_t* dst, int dst_stride,
                                                                 int height, unsigned int* sse) {
    __m512i       exp_src_lo, exp_src_hi;
    int           sum;
    __m512i       sum_reg  = _mm512_setzero_si512();
    __m512i       sse_reg  = _mm512_setzero_si512();
    const __m512i zero_reg = _mm512_setzero_si512();
    const __m512i pw8      = _mm512_set1_epi16(8);

    if (x_offset == 0) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4) {
                const __m512i src_reg = load_rows_64b(src, src_stride, 16);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC(src_reg, zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else if (y_offset == 4) {
            for (int i = 0; i < height; i += 4) {
                const __m512i s0      = load_rows_64b(src, src_stride, 16);
                const __m512i s1      = load_rows_64b(src + src_stride, src_stride, 16);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC(_mm512_avg_epu8(s0, s1), zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else {
            const __m512i yfilter = load_bilinear_filter_512(y_offset);
            for (int i = 0; i < height; i += 4) {
                const __m512i s0      = load_rows_64b(src, src_stride, 16);
                const __m512i s1      = load_rows_64b(src + src_stride, src_stride, 16);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC(s0, s1);
                FILTER_SRC(yfilter);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        }
    } else if (x_offset == 4) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4) {
                const __m512i s0      = load_rows_64b(src, src_stride, 16);
                const __m512i s1      = load_rows_64b(src + 1, src_stride, 16);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC(_mm512_avg_epu8(s0, s1), zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else if (y_offset == 4) {
            for (int i = 0; i < height; i += 4) {
                const __m512i a0      = _mm512_avg_epu8(load_rows_64b(src, src_stride, 16),
                                                        load_rows_64b(src + 1, src_stride, 16));
                const __m512i a1      = _mm512_avg_epu8(load_rows_64b(src + src_stride, src_stride, 16),
                                                        load_rows_64b(src + src_stride + 1, src_stride, 16));
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC(_mm512_avg_epu8(a0, a1), zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else {
            const __m512i yfilter = load_bilinear_filter_512(y_offset);
            for (int i = 0; i < height; i += 4) {
                const __m512i a0      = _mm512_avg_epu8(load_rows_64b(src, src_stride, 16),
                                                        load_rows_64b(src + 1, src_stride, 16));
                const __m512i a1      = _mm512_avg_epu8(load_rows_64b(src + src_stride, src_stride, 16),
                                                        load_rows_64b(src + src_stride + 1, src_stride, 16));
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC(a0, a1);
                FILTER_SRC(yfilter);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        }
    } else {
        const __m512i xfilter = load_bilinear_filter_512(x_offset);
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4) {
                const __m512i s0      = load_rows_64b(src, src_stride, 16);
                const __m512i s1      = load_rows_64b(src + 1, src_stride, 16);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC(s0, s1);
                FILTER_SRC(xfilter);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else if (y_offset == 4) {
            for (int i = 0; i < height; i += 4) {
                const __m512i h0      = subpix_filter_rows_512(load_rows_64b(src, src_stride, 16),
                                                               load_rows_64b(src + 1, src_stride, 16),
                                                               xfilter,
                                                               pw8);
                const __m512i h1      = subpix_filter_rows_512(load_rows_64b(src + src_stride, src_stride, 16),
                                                               load_rows_64b(src + src_stride + 1, src_stride, 16),
                                                               xfilter,
                                                               pw8);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC(_mm512_avg_epu8(h0, h1), zero_reg);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else {
            const __m512i yfilter = load_bilinear_filter_512(y_offset);
            for (int i = 0; i < height; i += 4) {
                const __m512i h0      = subpix_filter_rows_512(load_rows_64b(src, src_stride, 16),
                                                               load_rows_64b(src + 1, src_stride, 16),
                                                               xfilter,
                                                               pw8);
                const __m512i h1      = subpix_filter_rows_512(load_rows_64b(src + src_stride, src_stride, 16),
                                                               load_rows_64b(src + src_stride + 1, src_stride, 16),
                                                               xfilter,
                                                               pw8);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC(h0, h1);
                FILTER_SRC(yfilter);
                CALC_SUM_SSE_INSIDE_LOOP;
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        }
    }

    CALC_SSE;
    CALC_SUM;
    return sum;
}

AOM_SUB_PIXEL_VAR_AVX512(16, 4, 16, 4, 2);
AOM_SUB_PIXEL_VAR_AVX512(16, 8, 16, 4, 3);
AOM_SUB_PIXEL_VAR_AVX512(16, 16, 16, 4, 4);
AOM_SUB_PIXEL_VAR_AVX512(16, 32, 16, 4, 5);
AOM_SUB_PIXEL_VAR_AVX512(16, 64, 16, 4, 6);

static INLINE __m256i load_4rows_8b(const uint8_t* p, const int s) {
    const __m128i r01 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)p),
                                           _mm_loadl_epi64((const __m128i*)(p + s)));
    const __m128i r23 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(p + 2 * s)),
                                           _mm_loadl_epi64((const __m128i*)(p + 3 * s)));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(r01), r23, 1);
}

static INLINE __m256i subpix_filter_rows_256(const __m256i a, const __m256i b, const __m256i filter, const __m256i pw8) {
    __m256i lo = _mm256_unpacklo_epi8(a, b);
    __m256i hi = _mm256_unpackhi_epi8(a, b);
    lo         = _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(lo, filter), pw8), 4);
    hi         = _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(hi, filter), pw8), 4);
    return _mm256_packus_epi16(lo, hi);
}

static INLINE void accum_sum_sse_256(__m256i exp_lo, __m256i exp_hi, __m256i dst_reg, __m256i* sum_reg,
                                     __m256i* sse_reg) {
    const __m256i z      = _mm256_setzero_si256();
    const __m256i dst_lo = _mm256_unpacklo_epi8(dst_reg, z);
    const __m256i dst_hi = _mm256_unpackhi_epi8(dst_reg, z);
    exp_lo               = _mm256_sub_epi16(exp_lo, dst_lo);
    exp_hi               = _mm256_sub_epi16(exp_hi, dst_hi);
    *sum_reg             = _mm256_add_epi16(*sum_reg, _mm256_add_epi16(exp_lo, exp_hi));
    *sse_reg             = _mm256_add_epi32(*sse_reg, _mm256_madd_epi16(exp_lo, exp_lo));
    *sse_reg             = _mm256_add_epi32(*sse_reg, _mm256_madd_epi16(exp_hi, exp_hi));
}

static INLINE unsigned int reduce_var_256(__m256i sum_reg, __m256i sse_reg, int log2_n, unsigned int* sse_ptr) {
    const __m256i sum32_v = _mm256_madd_epi16(sum_reg, _mm256_set1_epi16(1));
    __m128i       s128    = _mm_add_epi32(_mm256_castsi256_si128(sum32_v), _mm256_extracti128_si256(sum32_v, 1));
    s128                  = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    s128                  = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
    const int sum         = _mm_cvtsi128_si32(s128);

    __m128i e128 = _mm_add_epi32(_mm256_castsi256_si128(sse_reg), _mm256_extracti128_si256(sse_reg, 1));
    e128         = _mm_add_epi32(e128, _mm_srli_si128(e128, 8));
    e128         = _mm_add_epi32(e128, _mm_srli_si128(e128, 4));
    const unsigned int sse = (unsigned int)_mm_cvtsi128_si32(e128);
    *sse_ptr               = sse;
    return sse - (unsigned int)(((int64_t)sum * sum) >> log2_n);
}

static INLINE unsigned int svt_aom_sub_pixel_variance8xh_avx512(const uint8_t* src, int src_stride, int x_offset,
                                                                int y_offset, const uint8_t* dst, int dst_stride,
                                                                int height, int log2_n, unsigned int* sse_ptr) {
    __m256i       sum_reg = _mm256_setzero_si256();
    __m256i       sse_reg = _mm256_setzero_si256();
    const __m256i z       = _mm256_setzero_si256();
    const __m256i pw8     = _mm256_set1_epi16(8);

    if (x_offset == 0) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4) {
                const __m256i s0 = load_4rows_8b(src, src_stride);
                const __m256i d0 = load_4rows_8b(dst, dst_stride);
                accum_sum_sse_256(_mm256_unpacklo_epi8(s0, z), _mm256_unpackhi_epi8(s0, z), d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else if (y_offset == 4) {
            for (int i = 0; i < height; i += 4) {
                const __m256i a  = _mm256_avg_epu8(load_4rows_8b(src, src_stride),
                                                   load_4rows_8b(src + src_stride, src_stride));
                const __m256i d0 = load_4rows_8b(dst, dst_stride);
                accum_sum_sse_256(_mm256_unpacklo_epi8(a, z), _mm256_unpackhi_epi8(a, z), d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else {
            const __m256i yf = _mm256_load_si256((const __m256i*)(bilinear_filters_avx2 + (y_offset << 5)));
            for (int i = 0; i < height; i += 4) {
                const __m256i s0 = load_4rows_8b(src, src_stride);
                const __m256i s1 = load_4rows_8b(src + src_stride, src_stride);
                const __m256i d0 = load_4rows_8b(dst, dst_stride);
                __m256i       lo = _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpacklo_epi8(s0, s1), yf), pw8), 4);
                __m256i       hi = _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpackhi_epi8(s0, s1), yf), pw8), 4);
                accum_sum_sse_256(lo, hi, d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        }
    } else if (x_offset == 4) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4) {
                const __m256i a  = _mm256_avg_epu8(load_4rows_8b(src, src_stride),
                                                   load_4rows_8b(src + 1, src_stride));
                const __m256i d0 = load_4rows_8b(dst, dst_stride);
                accum_sum_sse_256(_mm256_unpacklo_epi8(a, z), _mm256_unpackhi_epi8(a, z), d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else if (y_offset == 4) {
            for (int i = 0; i < height; i += 4) {
                const __m256i a0 = _mm256_avg_epu8(load_4rows_8b(src, src_stride),
                                                   load_4rows_8b(src + 1, src_stride));
                const __m256i a1 = _mm256_avg_epu8(load_4rows_8b(src + src_stride, src_stride),
                                                   load_4rows_8b(src + src_stride + 1, src_stride));
                const __m256i a  = _mm256_avg_epu8(a0, a1);
                const __m256i d0 = load_4rows_8b(dst, dst_stride);
                accum_sum_sse_256(_mm256_unpacklo_epi8(a, z), _mm256_unpackhi_epi8(a, z), d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else {
            const __m256i yf = _mm256_load_si256((const __m256i*)(bilinear_filters_avx2 + (y_offset << 5)));
            for (int i = 0; i < height; i += 4) {
                const __m256i a0 = _mm256_avg_epu8(load_4rows_8b(src, src_stride),
                                                   load_4rows_8b(src + 1, src_stride));
                const __m256i a1 = _mm256_avg_epu8(load_4rows_8b(src + src_stride, src_stride),
                                                   load_4rows_8b(src + src_stride + 1, src_stride));
                const __m256i d0 = load_4rows_8b(dst, dst_stride);
                __m256i       lo = _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpacklo_epi8(a0, a1), yf), pw8), 4);
                __m256i       hi = _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpackhi_epi8(a0, a1), yf), pw8), 4);
                accum_sum_sse_256(lo, hi, d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        }
    } else {
        const __m256i xf = _mm256_load_si256((const __m256i*)(bilinear_filters_avx2 + (x_offset << 5)));
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4) {
                const __m256i s0 = load_4rows_8b(src, src_stride);
                const __m256i s1 = load_4rows_8b(src + 1, src_stride);
                const __m256i d0 = load_4rows_8b(dst, dst_stride);
                __m256i       lo = _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpacklo_epi8(s0, s1), xf), pw8), 4);
                __m256i       hi = _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpackhi_epi8(s0, s1), xf), pw8), 4);
                accum_sum_sse_256(lo, hi, d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else if (y_offset == 4) {
            for (int i = 0; i < height; i += 4) {
                const __m256i h0 = subpix_filter_rows_256(load_4rows_8b(src, src_stride),
                                                          load_4rows_8b(src + 1, src_stride), xf, pw8);
                const __m256i h1 = subpix_filter_rows_256(load_4rows_8b(src + src_stride, src_stride),
                                                          load_4rows_8b(src + src_stride + 1, src_stride), xf, pw8);
                const __m256i a  = _mm256_avg_epu8(h0, h1);
                const __m256i d0 = load_4rows_8b(dst, dst_stride);
                accum_sum_sse_256(_mm256_unpacklo_epi8(a, z), _mm256_unpackhi_epi8(a, z), d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else {
            const __m256i yf = _mm256_load_si256((const __m256i*)(bilinear_filters_avx2 + (y_offset << 5)));
            for (int i = 0; i < height; i += 4) {
                const __m256i h0 = subpix_filter_rows_256(load_4rows_8b(src, src_stride),
                                                          load_4rows_8b(src + 1, src_stride), xf, pw8);
                const __m256i h1 = subpix_filter_rows_256(load_4rows_8b(src + src_stride, src_stride),
                                                          load_4rows_8b(src + src_stride + 1, src_stride), xf, pw8);
                const __m256i d0 = load_4rows_8b(dst, dst_stride);
                __m256i       lo = _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpacklo_epi8(h0, h1), yf), pw8), 4);
                __m256i       hi = _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpackhi_epi8(h0, h1), yf), pw8), 4);
                accum_sum_sse_256(lo, hi, d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        }
    }
    return reduce_var_256(sum_reg, sse_reg, log2_n, sse_ptr);
}

#define AOM_SUB_PIXEL_VAR_8X_AVX512(h, log2_n)                                                            \
    unsigned int svt_aom_sub_pixel_variance8x##h##_avx512(const uint8_t* src, int src_stride, int x_off,  \
                                                          int y_off, const uint8_t* dst, int dst_stride,  \
                                                          unsigned int* sse_ptr) {                        \
        return svt_aom_sub_pixel_variance8xh_avx512(src, src_stride, x_off, y_off, dst, dst_stride, h,    \
                                                    log2_n, sse_ptr);                                     \
    }

AOM_SUB_PIXEL_VAR_8X_AVX512(4, 5);
AOM_SUB_PIXEL_VAR_8X_AVX512(8, 6);
AOM_SUB_PIXEL_VAR_8X_AVX512(16, 7);
AOM_SUB_PIXEL_VAR_8X_AVX512(32, 8);

static INLINE __m128i load_4rows_4b(const uint8_t* p, const int s) {
    uint32_t r0, r1, r2, r3;
    memcpy(&r0, p, 4);
    memcpy(&r1, p + s, 4);
    memcpy(&r2, p + 2 * s, 4);
    memcpy(&r3, p + 3 * s, 4);
    return _mm_setr_epi32((int)r0, (int)r1, (int)r2, (int)r3);
}

static INLINE __m128i subpix_filter_rows_128(const __m128i a, const __m128i b, const __m128i filter, const __m128i pw8) {
    __m128i lo = _mm_unpacklo_epi8(a, b);
    __m128i hi = _mm_unpackhi_epi8(a, b);
    lo         = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(lo, filter), pw8), 4);
    hi         = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(hi, filter), pw8), 4);
    return _mm_packus_epi16(lo, hi);
}

static INLINE void accum_sum_sse_128(__m128i exp_lo, __m128i exp_hi, __m128i dst_reg, __m128i* sum_reg,
                                     __m128i* sse_reg) {
    const __m128i z      = _mm_setzero_si128();
    const __m128i dst_lo = _mm_unpacklo_epi8(dst_reg, z);
    const __m128i dst_hi = _mm_unpackhi_epi8(dst_reg, z);
    exp_lo               = _mm_sub_epi16(exp_lo, dst_lo);
    exp_hi               = _mm_sub_epi16(exp_hi, dst_hi);
    *sum_reg             = _mm_add_epi16(*sum_reg, _mm_add_epi16(exp_lo, exp_hi));
    *sse_reg             = _mm_add_epi32(*sse_reg, _mm_madd_epi16(exp_lo, exp_lo));
    *sse_reg             = _mm_add_epi32(*sse_reg, _mm_madd_epi16(exp_hi, exp_hi));
}

static INLINE unsigned int reduce_var_128(__m128i sum_reg, __m128i sse_reg, int log2_n, unsigned int* sse_ptr) {
    __m128i s128 = _mm_madd_epi16(sum_reg, _mm_set1_epi16(1));
    s128         = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    s128         = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
    const int sum = _mm_cvtsi128_si32(s128);

    sse_reg                = _mm_add_epi32(sse_reg, _mm_srli_si128(sse_reg, 8));
    sse_reg                = _mm_add_epi32(sse_reg, _mm_srli_si128(sse_reg, 4));
    const unsigned int sse = (unsigned int)_mm_cvtsi128_si32(sse_reg);
    *sse_ptr               = sse;
    return sse - (unsigned int)(((int64_t)sum * sum) >> log2_n);
}

static INLINE unsigned int svt_aom_sub_pixel_variance4xh_avx512(const uint8_t* src, int src_stride, int x_offset,
                                                                int y_offset, const uint8_t* dst, int dst_stride,
                                                                int height, int log2_n, unsigned int* sse_ptr) {
    __m128i       sum_reg = _mm_setzero_si128();
    __m128i       sse_reg = _mm_setzero_si128();
    const __m128i z       = _mm_setzero_si128();
    const __m128i pw8     = _mm_set1_epi16(8);

    if (x_offset == 0) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4) {
                const __m128i s0 = load_4rows_4b(src, src_stride);
                const __m128i d0 = load_4rows_4b(dst, dst_stride);
                accum_sum_sse_128(_mm_unpacklo_epi8(s0, z), _mm_unpackhi_epi8(s0, z), d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else if (y_offset == 4) {
            for (int i = 0; i < height; i += 4) {
                const __m128i a  = _mm_avg_epu8(load_4rows_4b(src, src_stride),
                                                load_4rows_4b(src + src_stride, src_stride));
                const __m128i d0 = load_4rows_4b(dst, dst_stride);
                accum_sum_sse_128(_mm_unpacklo_epi8(a, z), _mm_unpackhi_epi8(a, z), d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else {
            const __m128i yf = _mm_load_si128((const __m128i*)(bilinear_filters_avx2 + (y_offset << 5)));
            for (int i = 0; i < height; i += 4) {
                const __m128i s0 = load_4rows_4b(src, src_stride);
                const __m128i s1 = load_4rows_4b(src + src_stride, src_stride);
                const __m128i d0 = load_4rows_4b(dst, dst_stride);
                __m128i       lo = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(s0, s1), yf), pw8), 4);
                __m128i       hi = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpackhi_epi8(s0, s1), yf), pw8), 4);
                accum_sum_sse_128(lo, hi, d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        }
    } else if (x_offset == 4) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4) {
                const __m128i a  = _mm_avg_epu8(load_4rows_4b(src, src_stride),
                                                load_4rows_4b(src + 1, src_stride));
                const __m128i d0 = load_4rows_4b(dst, dst_stride);
                accum_sum_sse_128(_mm_unpacklo_epi8(a, z), _mm_unpackhi_epi8(a, z), d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else if (y_offset == 4) {
            for (int i = 0; i < height; i += 4) {
                const __m128i a0 = _mm_avg_epu8(load_4rows_4b(src, src_stride),
                                                load_4rows_4b(src + 1, src_stride));
                const __m128i a1 = _mm_avg_epu8(load_4rows_4b(src + src_stride, src_stride),
                                                load_4rows_4b(src + src_stride + 1, src_stride));
                const __m128i a  = _mm_avg_epu8(a0, a1);
                const __m128i d0 = load_4rows_4b(dst, dst_stride);
                accum_sum_sse_128(_mm_unpacklo_epi8(a, z), _mm_unpackhi_epi8(a, z), d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else {
            const __m128i yf = _mm_load_si128((const __m128i*)(bilinear_filters_avx2 + (y_offset << 5)));
            for (int i = 0; i < height; i += 4) {
                const __m128i a0 = _mm_avg_epu8(load_4rows_4b(src, src_stride),
                                                load_4rows_4b(src + 1, src_stride));
                const __m128i a1 = _mm_avg_epu8(load_4rows_4b(src + src_stride, src_stride),
                                                load_4rows_4b(src + src_stride + 1, src_stride));
                const __m128i d0 = load_4rows_4b(dst, dst_stride);
                __m128i       lo = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(a0, a1), yf), pw8), 4);
                __m128i       hi = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpackhi_epi8(a0, a1), yf), pw8), 4);
                accum_sum_sse_128(lo, hi, d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        }
    } else {
        const __m128i xf = _mm_load_si128((const __m128i*)(bilinear_filters_avx2 + (x_offset << 5)));
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4) {
                const __m128i s0 = load_4rows_4b(src, src_stride);
                const __m128i s1 = load_4rows_4b(src + 1, src_stride);
                const __m128i d0 = load_4rows_4b(dst, dst_stride);
                __m128i       lo = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(s0, s1), xf), pw8), 4);
                __m128i       hi = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpackhi_epi8(s0, s1), xf), pw8), 4);
                accum_sum_sse_128(lo, hi, d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else if (y_offset == 4) {
            for (int i = 0; i < height; i += 4) {
                const __m128i h0 = subpix_filter_rows_128(load_4rows_4b(src, src_stride),
                                                          load_4rows_4b(src + 1, src_stride), xf, pw8);
                const __m128i h1 = subpix_filter_rows_128(load_4rows_4b(src + src_stride, src_stride),
                                                          load_4rows_4b(src + src_stride + 1, src_stride), xf, pw8);
                const __m128i a  = _mm_avg_epu8(h0, h1);
                const __m128i d0 = load_4rows_4b(dst, dst_stride);
                accum_sum_sse_128(_mm_unpacklo_epi8(a, z), _mm_unpackhi_epi8(a, z), d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        } else {
            const __m128i yf = _mm_load_si128((const __m128i*)(bilinear_filters_avx2 + (y_offset << 5)));
            for (int i = 0; i < height; i += 4) {
                const __m128i h0 = subpix_filter_rows_128(load_4rows_4b(src, src_stride),
                                                          load_4rows_4b(src + 1, src_stride), xf, pw8);
                const __m128i h1 = subpix_filter_rows_128(load_4rows_4b(src + src_stride, src_stride),
                                                          load_4rows_4b(src + src_stride + 1, src_stride), xf, pw8);
                const __m128i d0 = load_4rows_4b(dst, dst_stride);
                __m128i       lo = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(h0, h1), yf), pw8), 4);
                __m128i       hi = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpackhi_epi8(h0, h1), yf), pw8), 4);
                accum_sum_sse_128(lo, hi, d0, &sum_reg, &sse_reg);
                src += src_stride * 4;
                dst += dst_stride * 4;
            }
        }
    }
    return reduce_var_128(sum_reg, sse_reg, log2_n, sse_ptr);
}

#define AOM_SUB_PIXEL_VAR_4X_AVX512(h, log2_n)                                                            \
    unsigned int svt_aom_sub_pixel_variance4x##h##_avx512(const uint8_t* src, int src_stride, int x_off,  \
                                                          int y_off, const uint8_t* dst, int dst_stride,  \
                                                          unsigned int* sse_ptr) {                        \
        return svt_aom_sub_pixel_variance4xh_avx512(src, src_stride, x_off, y_off, dst, dst_stride, h,    \
                                                    log2_n, sse_ptr);                                     \
    }

AOM_SUB_PIXEL_VAR_4X_AVX512(4, 4);
AOM_SUB_PIXEL_VAR_4X_AVX512(8, 5);
AOM_SUB_PIXEL_VAR_4X_AVX512(16, 6);

#if CONFIG_ENABLE_HIGH_BIT_DEPTH
static INLINE void highbd_10_var_wxh_avx512(const uint16_t* src, int src_stride, const uint16_t* ref, int ref_stride,
                                            int w, int h, uint32_t* sse, int* sum) {
    const __m512i one    = _mm512_set1_epi16(1);
    __m512i       sum32  = _mm512_setzero_si512();
    __m512i       sse32  = _mm512_setzero_si512();

    if (w >= 32) {
        for (int i = 0; i < h; i += 16) {
            const int rows = (h - i < 16) ? (h - i) : 16;
            for (int j = 0; j < w; j += 32) {
                __m512i         sum16 = _mm512_setzero_si512();
                const uint16_t* sp    = src + (size_t)i * src_stride + j;
                const uint16_t* rp    = ref + (size_t)i * ref_stride + j;
                for (int r = 0; r < rows; ++r) {
                    const __m512i diff = _mm512_sub_epi16(_mm512_loadu_si512(sp), _mm512_loadu_si512(rp));
                    sum16              = _mm512_add_epi16(sum16, diff);
                    sse32              = _mm512_add_epi32(sse32, _mm512_madd_epi16(diff, diff));
                    sp += src_stride;
                    rp += ref_stride;
                }
                sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(sum16, one));
            }
        }
    } else if (w == 16) {
        for (int i = 0; i < h; i += 16) {
            __m512i         sum16 = _mm512_setzero_si512();
            const int       rows  = (h - i < 16) ? (h - i) : 16;
            const uint16_t* sp    = src + (size_t)i * src_stride;
            const uint16_t* rp    = ref + (size_t)i * ref_stride;
            for (int r = 0; r < rows; r += 2) {
                const __m512i a = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)sp)),
                    _mm256_loadu_si256((const __m256i*)(sp + src_stride)),
                    1);
                const __m512i b = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)rp)),
                    _mm256_loadu_si256((const __m256i*)(rp + ref_stride)),
                    1);
                const __m512i diff = _mm512_sub_epi16(a, b);
                sum16              = _mm512_add_epi16(sum16, diff);
                sse32              = _mm512_add_epi32(sse32, _mm512_madd_epi16(diff, diff));
                sp += src_stride * 2;
                rp += ref_stride * 2;
            }
            sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(sum16, one));
        }
    } else { // w == 8
        __m512i         sum16 = _mm512_setzero_si512();
        const uint16_t* sp    = src;
        const uint16_t* rp    = ref;
        for (int r = 0; r < h; r += 4) {
            __m512i a = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)(sp + 0 * src_stride)));
            a         = _mm512_inserti32x4(a, _mm_loadu_si128((const __m128i*)(sp + 1 * src_stride)), 1);
            a         = _mm512_inserti32x4(a, _mm_loadu_si128((const __m128i*)(sp + 2 * src_stride)), 2);
            a         = _mm512_inserti32x4(a, _mm_loadu_si128((const __m128i*)(sp + 3 * src_stride)), 3);
            __m512i b = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)(rp + 0 * ref_stride)));
            b         = _mm512_inserti32x4(b, _mm_loadu_si128((const __m128i*)(rp + 1 * ref_stride)), 1);
            b         = _mm512_inserti32x4(b, _mm_loadu_si128((const __m128i*)(rp + 2 * ref_stride)), 2);
            b         = _mm512_inserti32x4(b, _mm_loadu_si128((const __m128i*)(rp + 3 * ref_stride)), 3);
            const __m512i diff = _mm512_sub_epi16(a, b);
            sum16              = _mm512_add_epi16(sum16, diff);
            sse32              = _mm512_add_epi32(sse32, _mm512_madd_epi16(diff, diff));
            sp += src_stride * 4;
            rp += ref_stride * 4;
        }
        sum32 = _mm512_madd_epi16(sum16, one);
    }

    const int32_t  sum_long = _mm512_reduce_add_epi32(sum32);
    const uint64_t sse_long = (uint64_t)_mm512_reduce_add_epi64(_mm512_add_epi64(
        _mm512_cvtepu32_epi64(_mm512_castsi512_si256(sse32)),
        _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(sse32, 1))));
    *sum                    = (sum_long + 2) >> 2;
    *sse                    = (uint32_t)((sse_long + 8) >> 4);
}

#define HBD10_VAR_AVX512(w, h, shift)                                                                      \
    uint32_t svt_aom_highbd_10_variance##w##x##h##_avx512(                                                 \
        const uint8_t* src8, int src_stride, const uint8_t* ref8, int ref_stride, uint32_t* sse) {         \
        int sum;                                                                                           \
        highbd_10_var_wxh_avx512(                                                                          \
            CONVERT_TO_SHORTPTR(src8), src_stride, CONVERT_TO_SHORTPTR(ref8), ref_stride, w, h, sse, &sum); \
        const int64_t var = (int64_t)(*sse) - (((int64_t)sum * sum) >> shift);                             \
        return (var >= 0) ? (uint32_t)var : 0;                                                             \
    }

HBD10_VAR_AVX512(128, 128, 14)
HBD10_VAR_AVX512(128, 64, 13)
HBD10_VAR_AVX512(64, 128, 13)
HBD10_VAR_AVX512(64, 64, 12)
HBD10_VAR_AVX512(64, 32, 11)
HBD10_VAR_AVX512(32, 64, 11)
HBD10_VAR_AVX512(32, 32, 10)
HBD10_VAR_AVX512(32, 16, 9)
HBD10_VAR_AVX512(16, 32, 9)
HBD10_VAR_AVX512(16, 16, 8)
HBD10_VAR_AVX512(16, 8, 7)
HBD10_VAR_AVX512(8, 16, 7)
HBD10_VAR_AVX512(8, 8, 6)
HBD10_VAR_AVX512(8, 32, 8)
HBD10_VAR_AVX512(32, 8, 8)
HBD10_VAR_AVX512(16, 64, 10)
HBD10_VAR_AVX512(64, 16, 10)
#undef HBD10_VAR_AVX512
#endif // CONFIG_ENABLE_HIGH_BIT_DEPTH

#endif // !EN_AVX512_SUPPORT
