/*
 * Copyright(c) 2026 Intel Corporation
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

/* clang-format off */
DECLARE_ALIGNED(32, static const uint8_t, bilinear_filters_vnni[512]) = {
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

static INLINE __m512i load_bilinear_filter_512(const int offset) {
    const __m256i f256 = _mm256_load_si256((const __m256i*)(bilinear_filters_vnni + (offset << 5)));
    return _mm512_inserti64x4(_mm512_castsi256_si512(f256), f256, 1);
}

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

static INLINE __m512i subpix_filter_rows_512(const __m512i a, const __m512i b, const __m512i filter, const __m512i pw8) {
    __m512i lo = _mm512_unpacklo_epi8(a, b);
    __m512i hi = _mm512_unpackhi_epi8(a, b);
    lo         = _mm512_srai_epi16(_mm512_add_epi16(_mm512_maddubs_epi16(lo, filter), pw8), 4);
    hi         = _mm512_srai_epi16(_mm512_add_epi16(_mm512_maddubs_epi16(hi, filter), pw8), 4);
    return _mm512_packus_epi16(lo, hi);
}

#define FILTER_SRC_VNNI(filter)                                \
    do {                                                       \
        exp_src_lo = _mm512_maddubs_epi16(exp_src_lo, filter); \
        exp_src_hi = _mm512_maddubs_epi16(exp_src_hi, filter); \
        exp_src_lo = _mm512_add_epi16(exp_src_lo, pw8);        \
        exp_src_hi = _mm512_add_epi16(exp_src_hi, pw8);        \
        exp_src_lo = _mm512_srai_epi16(exp_src_lo, 4);         \
        exp_src_hi = _mm512_srai_epi16(exp_src_hi, 4);         \
    } while (0)

#define MERGE_WITH_SRC_VNNI(src_reg, reg)                \
    do {                                                 \
        exp_src_lo = _mm512_unpacklo_epi8(src_reg, reg); \
        exp_src_hi = _mm512_unpackhi_epi8(src_reg, reg); \
    } while (0)

// 1-accumulator inline vpdpwssd: microbench spv64_bb 774.1 -> 678.5 cyc (87.7%, 14.1% faster).
// Beats 2-accumulator (798.1 cyc) by keeping register pressure lower inside bilinear loops.
#define CALC_SUM_SSE_VNNI                                                                 \
    do {                                                                                  \
        const __m512i exp_dst_lo = _mm512_unpacklo_epi8(dst_reg, zero_reg);               \
        const __m512i exp_dst_hi = _mm512_unpackhi_epi8(dst_reg, zero_reg);               \
        exp_src_lo               = _mm512_sub_epi16(exp_src_lo, exp_dst_lo);              \
        exp_src_hi               = _mm512_sub_epi16(exp_src_hi, exp_dst_hi);              \
        sum_reg                  = _mm512_add_epi16(sum_reg, _mm512_add_epi16(exp_src_lo, exp_src_hi)); \
        __asm__("vpdpwssd %[lo], %[lo], %[sse]\n\t"                                       \
                "vpdpwssd %[hi], %[hi], %[sse]"                                           \
                : [sse] "+v"(sse_reg)                                                     \
                : [lo] "v"(exp_src_lo), [hi] "v"(exp_src_hi));                            \
    } while (0)

static INLINE uint32_t variance_reduce_vnni(const __m512i vsse, const __m512i vsum, const int log2_n, uint32_t* sse) {
    const int sum = _mm512_reduce_add_epi32(_mm512_madd_epi16(vsum, _mm512_set1_epi16(1)));
    *sse          = (uint32_t)_mm512_reduce_add_epi32(vsse);
    return *sse - (uint32_t)(((int64_t)sum * sum) >> log2_n);
}

static INLINE int reduce_sum_sse_vnni(const __m512i sse_reg, const __m512i sum_reg, unsigned int* sse) {
    __m512i s = sse_reg;
    s         = _mm512_add_epi32(s, _mm512_bsrli_epi128(s, 8));
    s         = _mm512_add_epi32(s, _mm512_bsrli_epi128(s, 4));
    __m256i t = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
    *sse      = (unsigned int)(_mm_cvtsi128_si32(_mm256_castsi256_si128(t)) +
                          _mm_cvtsi128_si32(_mm256_extracti128_si256(t, 1)));
    __m512i u = _mm512_add_epi32(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(sum_reg)),
                                 _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(sum_reg, 1)));
    u         = _mm512_add_epi32(u, _mm512_bsrli_epi128(u, 8));
    u         = _mm512_add_epi32(u, _mm512_bsrli_epi128(u, 4));
    __m256i v = _mm256_add_epi32(_mm512_castsi512_si256(u), _mm512_extracti64x4_epi64(u, 1));
    return _mm_cvtsi128_si32(_mm256_castsi256_si128(v)) + _mm_cvtsi128_si32(_mm256_extracti128_si256(v, 1));
}

// Bilinear half-pel cross variance (left, right, up, down) with shared unpacked src,
// vertical row reuse (w=64 and w=32), and inline vpdpwssd.
// Microbench xh64: 1117.5 -> 898.8 cyc (80.4%, 24.3% faster, match=1).
void svt_aom_sub_pixel_variance_cross_half_avx512vnni(const uint8_t* ref, int ref_stride, const uint8_t* src,
                                                      int src_stride, int w, int h, uint32_t var[4], uint32_t sse[4]) {
    const __m512i z  = _mm512_setzero_si512();
    __m512i       e0 = z, e1 = z, e2 = z, e3 = z;
    __m512i       u0 = z, u1 = z, u2 = z, u3 = z;

    if (w == 64) {
        __m512i prev = _mm512_loadu_si512((const __m512i*)(ref - ref_stride));
        __m512i cur  = _mm512_loadu_si512((const __m512i*)ref);
        for (int y = 0; y < h; y++, src += src_stride, ref += ref_stride) {
            const __m512i s    = _mm512_loadu_si512((const __m512i*)src);
            const __m512i next = _mm512_loadu_si512((const __m512i*)(ref + ref_stride));
            const __m512i l    = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)(ref - 1)), cur);
            const __m512i r    = _mm512_avg_epu8(cur, _mm512_loadu_si512((const __m512i*)(ref + 1)));
            const __m512i u    = _mm512_avg_epu8(prev, cur);
            const __m512i d    = _mm512_avg_epu8(cur, next);
            prev               = cur;
            cur                = next;
            const __m512i sl   = _mm512_unpacklo_epi8(s, z);
            const __m512i sh   = _mm512_unpackhi_epi8(s, z);
            const __m512i d0l  = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(l, z));
            const __m512i d0h  = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(l, z));
            const __m512i d1l  = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(r, z));
            const __m512i d1h  = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(r, z));
            const __m512i d2l  = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(u, z));
            const __m512i d2h  = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(u, z));
            const __m512i d3l  = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(d, z));
            const __m512i d3h  = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(d, z));
            u0                 = _mm512_add_epi16(u0, _mm512_add_epi16(d0l, d0h));
            u1                 = _mm512_add_epi16(u1, _mm512_add_epi16(d1l, d1h));
            u2                 = _mm512_add_epi16(u2, _mm512_add_epi16(d2l, d2h));
            u3                 = _mm512_add_epi16(u3, _mm512_add_epi16(d3l, d3h));
            __asm__("vpdpwssd %[d0l], %[d0l], %[e0]\n\t"
                    "vpdpwssd %[d0h], %[d0h], %[e0]\n\t"
                    "vpdpwssd %[d1l], %[d1l], %[e1]\n\t"
                    "vpdpwssd %[d1h], %[d1h], %[e1]\n\t"
                    "vpdpwssd %[d2l], %[d2l], %[e2]\n\t"
                    "vpdpwssd %[d2h], %[d2h], %[e2]\n\t"
                    "vpdpwssd %[d3l], %[d3l], %[e3]\n\t"
                    "vpdpwssd %[d3h], %[d3h], %[e3]"
                    : [e0] "+v"(e0), [e1] "+v"(e1), [e2] "+v"(e2), [e3] "+v"(e3)
                    : [d0l] "v"(d0l),
                      [d0h] "v"(d0h),
                      [d1l] "v"(d1l),
                      [d1h] "v"(d1h),
                      [d2l] "v"(d2l),
                      [d2h] "v"(d2h),
                      [d3l] "v"(d3l),
                      [d3h] "v"(d3h));
        }
    } else if (w == 32) {
        __m256i prev = _mm256_loadu_si256((const __m256i*)(ref - ref_stride));
        for (int y = 0; y < h; y += 2, src += 2 * src_stride, ref += 2 * ref_stride) {
            const __m512i s      = load_rows_64b(src, src_stride, 32);
            const __m256i c0     = _mm256_loadu_si256((const __m256i*)ref);
            const __m256i c1     = _mm256_loadu_si256((const __m256i*)(ref + ref_stride));
            const __m256i next   = _mm256_loadu_si256((const __m256i*)(ref + 2 * ref_stride));
            const __m512i cur    = _mm512_inserti64x4(_mm512_castsi256_si512(c0), c1, 1);
            const __m512i u_src  = _mm512_inserti64x4(_mm512_castsi256_si512(prev), c0, 1);
            const __m512i d_src  = _mm512_inserti64x4(_mm512_castsi256_si512(c1), next, 1);
            prev                 = c1;
            const __m512i l      = _mm512_avg_epu8(load_rows_64b(ref - 1, ref_stride, 32), cur);
            const __m512i r      = _mm512_avg_epu8(cur, load_rows_64b(ref + 1, ref_stride, 32));
            const __m512i u      = _mm512_avg_epu8(u_src, cur);
            const __m512i d      = _mm512_avg_epu8(cur, d_src);
            const __m512i sl     = _mm512_unpacklo_epi8(s, z);
            const __m512i sh     = _mm512_unpackhi_epi8(s, z);
            const __m512i d0l    = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(l, z));
            const __m512i d0h    = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(l, z));
            const __m512i d1l    = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(r, z));
            const __m512i d1h    = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(r, z));
            const __m512i d2l    = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(u, z));
            const __m512i d2h    = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(u, z));
            const __m512i d3l    = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(d, z));
            const __m512i d3h    = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(d, z));
            u0                   = _mm512_add_epi16(u0, _mm512_add_epi16(d0l, d0h));
            u1                   = _mm512_add_epi16(u1, _mm512_add_epi16(d1l, d1h));
            u2                   = _mm512_add_epi16(u2, _mm512_add_epi16(d2l, d2h));
            u3                   = _mm512_add_epi16(u3, _mm512_add_epi16(d3l, d3h));
            __asm__("vpdpwssd %[d0l], %[d0l], %[e0]\n\t"
                    "vpdpwssd %[d0h], %[d0h], %[e0]\n\t"
                    "vpdpwssd %[d1l], %[d1l], %[e1]\n\t"
                    "vpdpwssd %[d1h], %[d1h], %[e1]\n\t"
                    "vpdpwssd %[d2l], %[d2l], %[e2]\n\t"
                    "vpdpwssd %[d2h], %[d2h], %[e2]\n\t"
                    "vpdpwssd %[d3l], %[d3l], %[e3]\n\t"
                    "vpdpwssd %[d3h], %[d3h], %[e3]"
                    : [e0] "+v"(e0), [e1] "+v"(e1), [e2] "+v"(e2), [e3] "+v"(e3)
                    : [d0l] "v"(d0l),
                      [d0h] "v"(d0h),
                      [d1l] "v"(d1l),
                      [d1h] "v"(d1h),
                      [d2l] "v"(d2l),
                      [d2h] "v"(d2h),
                      [d3l] "v"(d3l),
                      [d3h] "v"(d3h));
        }
    } else {
        for (int y = 0; y < h; y += 4, src += 4 * src_stride, ref += 4 * ref_stride) {
            const __m512i s   = load_rows_64b(src, src_stride, 16);
            const __m512i c   = load_rows_64b(ref, ref_stride, 16);
            const __m512i l   = _mm512_avg_epu8(load_rows_64b(ref - 1, ref_stride, 16), c);
            const __m512i r   = _mm512_avg_epu8(c, load_rows_64b(ref + 1, ref_stride, 16));
            const __m512i u   = _mm512_avg_epu8(load_rows_64b(ref - ref_stride, ref_stride, 16), c);
            const __m512i d   = _mm512_avg_epu8(c, load_rows_64b(ref + ref_stride, ref_stride, 16));
            const __m512i sl  = _mm512_unpacklo_epi8(s, z);
            const __m512i sh  = _mm512_unpackhi_epi8(s, z);
            const __m512i d0l = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(l, z));
            const __m512i d0h = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(l, z));
            const __m512i d1l = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(r, z));
            const __m512i d1h = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(r, z));
            const __m512i d2l = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(u, z));
            const __m512i d2h = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(u, z));
            const __m512i d3l = _mm512_sub_epi16(sl, _mm512_unpacklo_epi8(d, z));
            const __m512i d3h = _mm512_sub_epi16(sh, _mm512_unpackhi_epi8(d, z));
            u0                = _mm512_add_epi16(u0, _mm512_add_epi16(d0l, d0h));
            u1                = _mm512_add_epi16(u1, _mm512_add_epi16(d1l, d1h));
            u2                = _mm512_add_epi16(u2, _mm512_add_epi16(d2l, d2h));
            u3                = _mm512_add_epi16(u3, _mm512_add_epi16(d3l, d3h));
            __asm__("vpdpwssd %[d0l], %[d0l], %[e0]\n\t"
                    "vpdpwssd %[d0h], %[d0h], %[e0]\n\t"
                    "vpdpwssd %[d1l], %[d1l], %[e1]\n\t"
                    "vpdpwssd %[d1h], %[d1h], %[e1]\n\t"
                    "vpdpwssd %[d2l], %[d2l], %[e2]\n\t"
                    "vpdpwssd %[d2h], %[d2h], %[e2]\n\t"
                    "vpdpwssd %[d3l], %[d3l], %[e3]\n\t"
                    "vpdpwssd %[d3h], %[d3h], %[e3]"
                    : [e0] "+v"(e0), [e1] "+v"(e1), [e2] "+v"(e2), [e3] "+v"(e3)
                    : [d0l] "v"(d0l),
                      [d0h] "v"(d0h),
                      [d1l] "v"(d1l),
                      [d1h] "v"(d1h),
                      [d2l] "v"(d2l),
                      [d2h] "v"(d2h),
                      [d3l] "v"(d3l),
                      [d3h] "v"(d3h));
        }
    }

    const int log2_n = (w == 64 ? 6 : w == 32 ? 5 : 4) + (h == 64 ? 6 : h == 32 ? 5 : h == 16 ? 4 : 3);
    var[0]           = variance_reduce_vnni(e0, u0, log2_n, &sse[0]);
    var[1]           = variance_reduce_vnni(e1, u1, log2_n, &sse[1]);
    var[2]           = variance_reduce_vnni(e2, u2, log2_n, &sse[2]);
    var[3]           = variance_reduce_vnni(e3, u3, log2_n, &sse[3]);
}

static INLINE unsigned int svt_aom_sub_pixel_variance64xh_avx512vnni(const uint8_t* src, int src_stride, int x_offset,
                                                                     int y_offset, const uint8_t* dst, int dst_stride,
                                                                     int height, unsigned int* sse) {
    __m512i       exp_src_lo, exp_src_hi;
    __m512i       sum_reg  = _mm512_setzero_si512();
    __m512i       sse_reg  = _mm512_setzero_si512();
    const __m512i zero_reg = _mm512_setzero_si512();
    const __m512i pw8      = _mm512_set1_epi16(8);

    if (x_offset == 0) {
        if (y_offset == 0) {
            int i = 0;
            for (; i + 1 < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                __m512i src_reg = _mm512_loadu_si512((const __m512i*)src);
                __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(src_reg, zero_reg);
                CALC_SUM_SSE_VNNI;
                src_reg = _mm512_loadu_si512((const __m512i*)(src + src_stride));
                dst_reg = _mm512_loadu_si512((const __m512i*)(dst + dst_stride));
                MERGE_WITH_SRC_VNNI(src_reg, zero_reg);
                CALC_SUM_SSE_VNNI;
            }
            if (i < height) {
                const __m512i src_reg = _mm512_loadu_si512((const __m512i*)src);
                const __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(src_reg, zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else if (y_offset == 4) {
            __m512i prev = _mm512_loadu_si512((const __m512i*)src);
            int     i    = 0;
            for (; i + 1 < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i next0   = _mm512_loadu_si512((const __m512i*)(src + src_stride));
                const __m512i dst_r0  = _mm512_loadu_si512((const __m512i*)dst);
                const __m512i next1   = _mm512_loadu_si512((const __m512i*)(src + 2 * src_stride));
                const __m512i dst_r1  = _mm512_loadu_si512((const __m512i*)(dst + dst_stride));
                __m512i       dst_reg = dst_r0;
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(prev, next0), zero_reg);
                CALC_SUM_SSE_VNNI;
                dst_reg = dst_r1;
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(next0, next1), zero_reg);
                prev = next1;
                CALC_SUM_SSE_VNNI;
            }
            if (i < height) {
                const __m512i next    = _mm512_loadu_si512((const __m512i*)(src + src_stride));
                const __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(prev, next), zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else {
            const __m512i filter = load_bilinear_filter_512(y_offset);
            __m512i       prev   = _mm512_loadu_si512((const __m512i*)src);
            int           i      = 0;
            for (; i + 1 < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i next0   = _mm512_loadu_si512((const __m512i*)(src + src_stride));
                const __m512i dst_r0  = _mm512_loadu_si512((const __m512i*)dst);
                const __m512i next1   = _mm512_loadu_si512((const __m512i*)(src + 2 * src_stride));
                const __m512i dst_r1  = _mm512_loadu_si512((const __m512i*)(dst + dst_stride));
                __m512i       dst_reg = dst_r0;
                MERGE_WITH_SRC_VNNI(prev, next0);
                FILTER_SRC_VNNI(filter);
                CALC_SUM_SSE_VNNI;
                dst_reg = dst_r1;
                MERGE_WITH_SRC_VNNI(next0, next1);
                prev = next1;
                FILTER_SRC_VNNI(filter);
                CALC_SUM_SSE_VNNI;
            }
            if (i < height) {
                const __m512i next    = _mm512_loadu_si512((const __m512i*)(src + src_stride));
                const __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(prev, next);
                FILTER_SRC_VNNI(filter);
                CALC_SUM_SSE_VNNI;
            }
        }
    } else if (x_offset == 4) {
        if (y_offset == 0) {
            int i = 0;
            for (; i + 1 < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                __m512i src_reg = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)src),
                                                  _mm512_loadu_si512((const __m512i*)(src + 1)));
                __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(src_reg, zero_reg);
                CALC_SUM_SSE_VNNI;
                src_reg = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)(src + src_stride)),
                                          _mm512_loadu_si512((const __m512i*)(src + src_stride + 1)));
                dst_reg = _mm512_loadu_si512((const __m512i*)(dst + dst_stride));
                MERGE_WITH_SRC_VNNI(src_reg, zero_reg);
                CALC_SUM_SSE_VNNI;
            }
            if (i < height) {
                const __m512i src_reg = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)src),
                                                        _mm512_loadu_si512((const __m512i*)(src + 1)));
                const __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(src_reg, zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else if (y_offset == 4) {
            __m512i src_reg = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)src),
                                              _mm512_loadu_si512((const __m512i*)(src + 1)));
            int     i       = 0;
            for (; i + 1 < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i next0   = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)(src + src_stride)),
                                                        _mm512_loadu_si512((const __m512i*)(src + src_stride + 1)));
                const __m512i next1   = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)(src + 2 * src_stride)),
                                                        _mm512_loadu_si512((const __m512i*)(src + 2 * src_stride + 1)));
                __m512i       dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(src_reg, next0), zero_reg);
                CALC_SUM_SSE_VNNI;
                dst_reg = _mm512_loadu_si512((const __m512i*)(dst + dst_stride));
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(next0, next1), zero_reg);
                src_reg = next1;
                CALC_SUM_SSE_VNNI;
            }
            if (i < height) {
                const __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                const __m512i next    = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)(src + src_stride)),
                                                        _mm512_loadu_si512((const __m512i*)(src + src_stride + 1)));
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(src_reg, next), zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else {
            const __m512i filter  = load_bilinear_filter_512(y_offset);
            __m512i       src_reg = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)src),
                                                    _mm512_loadu_si512((const __m512i*)(src + 1)));
            int           i       = 0;
            for (; i + 1 < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i next0   = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)(src + src_stride)),
                                                        _mm512_loadu_si512((const __m512i*)(src + src_stride + 1)));
                const __m512i next1   = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)(src + 2 * src_stride)),
                                                        _mm512_loadu_si512((const __m512i*)(src + 2 * src_stride + 1)));
                __m512i       dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(src_reg, next0);
                FILTER_SRC_VNNI(filter);
                CALC_SUM_SSE_VNNI;
                dst_reg = _mm512_loadu_si512((const __m512i*)(dst + dst_stride));
                MERGE_WITH_SRC_VNNI(next0, next1);
                src_reg = next1;
                FILTER_SRC_VNNI(filter);
                CALC_SUM_SSE_VNNI;
            }
            if (i < height) {
                const __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                const __m512i next    = _mm512_avg_epu8(_mm512_loadu_si512((const __m512i*)(src + src_stride)),
                                                        _mm512_loadu_si512((const __m512i*)(src + src_stride + 1)));
                MERGE_WITH_SRC_VNNI(src_reg, next);
                FILTER_SRC_VNNI(filter);
                CALC_SUM_SSE_VNNI;
            }
        }
    } else {
        const __m512i xfilter = load_bilinear_filter_512(x_offset);
        if (y_offset == 0) {
            int i = 0;
            for (; i + 1 < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                __m512i src_reg = _mm512_loadu_si512((const __m512i*)src);
                __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(src_reg, _mm512_loadu_si512((const __m512i*)(src + 1)));
                FILTER_SRC_VNNI(xfilter);
                CALC_SUM_SSE_VNNI;
                src_reg = _mm512_loadu_si512((const __m512i*)(src + src_stride));
                dst_reg = _mm512_loadu_si512((const __m512i*)(dst + dst_stride));
                MERGE_WITH_SRC_VNNI(src_reg, _mm512_loadu_si512((const __m512i*)(src + src_stride + 1)));
                FILTER_SRC_VNNI(xfilter);
                CALC_SUM_SSE_VNNI;
            }
            if (i < height) {
                const __m512i src_reg = _mm512_loadu_si512((const __m512i*)src);
                const __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(src_reg, _mm512_loadu_si512((const __m512i*)(src + 1)));
                FILTER_SRC_VNNI(xfilter);
                CALC_SUM_SSE_VNNI;
            }
        } else if (y_offset == 4) {
            __m512i src_pack = subpix_filter_rows_512(_mm512_loadu_si512((const __m512i*)src),
                                                      _mm512_loadu_si512((const __m512i*)(src + 1)),
                                                      xfilter,
                                                      pw8);
            int     i        = 0;
            for (; i + 1 < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i sr0 = subpix_filter_rows_512(_mm512_loadu_si512((const __m512i*)(src + src_stride)),
                                                           _mm512_loadu_si512((const __m512i*)(src + src_stride + 1)),
                                                           xfilter,
                                                           pw8);
                const __m512i sr1 =
                    subpix_filter_rows_512(_mm512_loadu_si512((const __m512i*)(src + 2 * src_stride)),
                                           _mm512_loadu_si512((const __m512i*)(src + 2 * src_stride + 1)),
                                           xfilter,
                                           pw8);
                __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(src_pack, sr0), zero_reg);
                CALC_SUM_SSE_VNNI;
                dst_reg = _mm512_loadu_si512((const __m512i*)(dst + dst_stride));
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(sr0, sr1), zero_reg);
                src_pack = sr1;
                CALC_SUM_SSE_VNNI;
            }
            if (i < height) {
                const __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                const __m512i sr  = subpix_filter_rows_512(_mm512_loadu_si512((const __m512i*)(src + src_stride)),
                                                           _mm512_loadu_si512((const __m512i*)(src + src_stride + 1)),
                                                           xfilter,
                                                           pw8);
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(src_pack, sr), zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else {
            const __m512i yfilter  = load_bilinear_filter_512(y_offset);
            __m512i       src_pack = subpix_filter_rows_512(_mm512_loadu_si512((const __m512i*)src),
                                                            _mm512_loadu_si512((const __m512i*)(src + 1)),
                                                            xfilter,
                                                            pw8);
            int           i        = 0;
            for (; i + 1 < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i sr0 = subpix_filter_rows_512(_mm512_loadu_si512((const __m512i*)(src + src_stride)),
                                                           _mm512_loadu_si512((const __m512i*)(src + src_stride + 1)),
                                                           xfilter,
                                                           pw8);
                const __m512i sr1 =
                    subpix_filter_rows_512(_mm512_loadu_si512((const __m512i*)(src + 2 * src_stride)),
                                           _mm512_loadu_si512((const __m512i*)(src + 2 * src_stride + 1)),
                                           xfilter,
                                           pw8);
                __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                MERGE_WITH_SRC_VNNI(src_pack, sr0);
                FILTER_SRC_VNNI(yfilter);
                CALC_SUM_SSE_VNNI;
                dst_reg = _mm512_loadu_si512((const __m512i*)(dst + dst_stride));
                MERGE_WITH_SRC_VNNI(sr0, sr1);
                src_pack = sr1;
                FILTER_SRC_VNNI(yfilter);
                CALC_SUM_SSE_VNNI;
            }
            if (i < height) {
                const __m512i dst_reg = _mm512_loadu_si512((const __m512i*)dst);
                const __m512i sr  = subpix_filter_rows_512(_mm512_loadu_si512((const __m512i*)(src + src_stride)),
                                                           _mm512_loadu_si512((const __m512i*)(src + src_stride + 1)),
                                                           xfilter,
                                                           pw8);
                MERGE_WITH_SRC_VNNI(src_pack, sr);
                FILTER_SRC_VNNI(yfilter);
                CALC_SUM_SSE_VNNI;
            }
        }
    }
    return (unsigned int)reduce_sum_sse_vnni(sse_reg, sum_reg, sse);
}

#define LOAD_2R_32(p, s)                                                                      \
    _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(p))),       \
                       _mm256_loadu_si256((const __m256i*)((p) + (s))),                       \
                       1)

static INLINE unsigned int svt_aom_sub_pixel_variance32xh_avx512vnni(const uint8_t* src, int src_stride, int x_offset,
                                                                     int y_offset, const uint8_t* dst, int dst_stride,
                                                                     int height, unsigned int* sse) {
    __m512i       exp_src_lo, exp_src_hi;
    __m512i       sum_reg  = _mm512_setzero_si512();
    __m512i       sse_reg  = _mm512_setzero_si512();
    const __m512i zero_reg = _mm512_setzero_si512();
    const __m512i pw8      = _mm512_set1_epi16(8);

    if (x_offset == 0) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i src_reg = LOAD_2R_32(src, src_stride);
                const __m512i dst_reg = LOAD_2R_32(dst, dst_stride);
                MERGE_WITH_SRC_VNNI(src_reg, zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else if (y_offset == 4) {
            __m256i prev = _mm256_loadu_si256((const __m256i*)src);
            for (int i = 0; i < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m256i r1      = _mm256_loadu_si256((const __m256i*)(src + src_stride));
                const __m256i r2      = _mm256_loadu_si256((const __m256i*)(src + 2 * src_stride));
                const __m512i s0      = _mm512_inserti64x4(_mm512_castsi256_si512(prev), r1, 1);
                const __m512i s1      = _mm512_inserti64x4(_mm512_castsi256_si512(r1), r2, 1);
                const __m512i dst_reg = LOAD_2R_32(dst, dst_stride);
                prev                  = r2;
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(s0, s1), zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else {
            const __m512i filter = load_bilinear_filter_512(y_offset);
            __m256i       prev   = _mm256_loadu_si256((const __m256i*)src);
            for (int i = 0; i < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m256i r1      = _mm256_loadu_si256((const __m256i*)(src + src_stride));
                const __m256i r2      = _mm256_loadu_si256((const __m256i*)(src + 2 * src_stride));
                const __m512i s0      = _mm512_inserti64x4(_mm512_castsi256_si512(prev), r1, 1);
                const __m512i s1      = _mm512_inserti64x4(_mm512_castsi256_si512(r1), r2, 1);
                const __m512i dst_reg = LOAD_2R_32(dst, dst_stride);
                prev                  = r2;
                MERGE_WITH_SRC_VNNI(s0, s1);
                FILTER_SRC_VNNI(filter);
                CALC_SUM_SSE_VNNI;
            }
        }
    } else if (x_offset == 4) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i src_reg = _mm512_avg_epu8(LOAD_2R_32(src, src_stride), LOAD_2R_32(src + 1, src_stride));
                const __m512i dst_reg = LOAD_2R_32(dst, dst_stride);
                MERGE_WITH_SRC_VNNI(src_reg, zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else if (y_offset == 4) {
            __m256i prev = _mm256_avg_epu8(_mm256_loadu_si256((const __m256i*)src),
                                           _mm256_loadu_si256((const __m256i*)(src + 1)));
            for (int i = 0; i < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i nxt     = _mm512_avg_epu8(LOAD_2R_32(src + src_stride, src_stride),
                                                        LOAD_2R_32(src + src_stride + 1, src_stride));
                const __m512i s0      = _mm512_inserti64x4(_mm512_castsi256_si512(prev), _mm512_castsi512_si256(nxt), 1);
                const __m512i dst_reg = LOAD_2R_32(dst, dst_stride);
                prev                  = _mm512_extracti64x4_epi64(nxt, 1);
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(s0, nxt), zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else {
            const __m512i filter = load_bilinear_filter_512(y_offset);
            __m256i       prev   = _mm256_avg_epu8(_mm256_loadu_si256((const __m256i*)src),
                                                   _mm256_loadu_si256((const __m256i*)(src + 1)));
            for (int i = 0; i < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i nxt     = _mm512_avg_epu8(LOAD_2R_32(src + src_stride, src_stride),
                                                        LOAD_2R_32(src + src_stride + 1, src_stride));
                const __m512i s0      = _mm512_inserti64x4(_mm512_castsi256_si512(prev), _mm512_castsi512_si256(nxt), 1);
                const __m512i dst_reg = LOAD_2R_32(dst, dst_stride);
                prev                  = _mm512_extracti64x4_epi64(nxt, 1);
                MERGE_WITH_SRC_VNNI(s0, nxt);
                FILTER_SRC_VNNI(filter);
                CALC_SUM_SSE_VNNI;
            }
        }
    } else {
        const __m512i xfilter = load_bilinear_filter_512(x_offset);
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i src_reg = LOAD_2R_32(src, src_stride);
                const __m512i dst_reg = LOAD_2R_32(dst, dst_stride);
                MERGE_WITH_SRC_VNNI(src_reg, LOAD_2R_32(src + 1, src_stride));
                FILTER_SRC_VNNI(xfilter);
                CALC_SUM_SSE_VNNI;
            }
        } else if (y_offset == 4) {
            const __m256i f256 = _mm512_castsi512_si256(xfilter);
            const __m256i p256 = _mm256_set1_epi16(8);
            const __m256i s0a  = _mm256_loadu_si256((const __m256i*)src);
            const __m256i s0b  = _mm256_loadu_si256((const __m256i*)(src + 1));
            __m256i       prev = _mm256_packus_epi16(
                _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpacklo_epi8(s0a, s0b), f256), p256), 4),
                _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpackhi_epi8(s0a, s0b), f256), p256), 4));
            for (int i = 0; i < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i nxt     = subpix_filter_rows_512(LOAD_2R_32(src + src_stride, src_stride),
                                                               LOAD_2R_32(src + src_stride + 1, src_stride),
                                                               xfilter,
                                                               pw8);
                const __m512i s0      = _mm512_inserti64x4(_mm512_castsi256_si512(prev), _mm512_castsi512_si256(nxt), 1);
                const __m512i dst_reg = LOAD_2R_32(dst, dst_stride);
                prev                  = _mm512_extracti64x4_epi64(nxt, 1);
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(s0, nxt), zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else {
            const __m512i yfilter = load_bilinear_filter_512(y_offset);
            const __m256i f256    = _mm512_castsi512_si256(xfilter);
            const __m256i p256    = _mm256_set1_epi16(8);
            const __m256i s0a     = _mm256_loadu_si256((const __m256i*)src);
            const __m256i s0b     = _mm256_loadu_si256((const __m256i*)(src + 1));
            __m256i       prev    = _mm256_packus_epi16(
                _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpacklo_epi8(s0a, s0b), f256), p256), 4),
                _mm256_srai_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpackhi_epi8(s0a, s0b), f256), p256), 4));
            for (int i = 0; i < height; i += 2, src += 2 * src_stride, dst += 2 * dst_stride) {
                const __m512i nxt     = subpix_filter_rows_512(LOAD_2R_32(src + src_stride, src_stride),
                                                               LOAD_2R_32(src + src_stride + 1, src_stride),
                                                               xfilter,
                                                               pw8);
                const __m512i s0      = _mm512_inserti64x4(_mm512_castsi256_si512(prev), _mm512_castsi512_si256(nxt), 1);
                const __m512i dst_reg = LOAD_2R_32(dst, dst_stride);
                prev                  = _mm512_extracti64x4_epi64(nxt, 1);
                MERGE_WITH_SRC_VNNI(s0, nxt);
                FILTER_SRC_VNNI(yfilter);
                CALC_SUM_SSE_VNNI;
            }
        }
    }
    return (unsigned int)reduce_sum_sse_vnni(sse_reg, sum_reg, sse);
}

// Shift 4-row 16-wide ZMM down by 1 row and insert new 16-byte row at lane 3: [r0,r1,r2,r3] + r4 -> [r1,r2,r3,r4].
static INLINE __m512i shift_rows16_512(const __m512i prev, const __m128i r4) {
    return _mm512_inserti32x4(_mm512_alignr_epi32(prev, prev, 4), r4, 3);
}

static INLINE __m128i subpix_filter_row16_128(const uint8_t* p, const __m128i f128, const __m128i p128) {
    const __m128i a  = _mm_loadu_si128((const __m128i*)p);
    const __m128i b  = _mm_loadu_si128((const __m128i*)(p + 1));
    const __m128i lo = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(a, b), f128), p128), 4);
    const __m128i hi = _mm_srai_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpackhi_epi8(a, b), f128), p128), 4);
    return _mm_packus_epi16(lo, hi);
}

static INLINE unsigned int svt_aom_sub_pixel_variance16xh_avx512vnni(const uint8_t* src, int src_stride, int x_offset,
                                                                     int y_offset, const uint8_t* dst, int dst_stride,
                                                                     int height, unsigned int* sse) {
    __m512i       exp_src_lo, exp_src_hi;
    __m512i       sum_reg  = _mm512_setzero_si512();
    __m512i       sse_reg  = _mm512_setzero_si512();
    const __m512i zero_reg = _mm512_setzero_si512();
    const __m512i pw8      = _mm512_set1_epi16(8);

    if (x_offset == 0) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4, src += 4 * src_stride, dst += 4 * dst_stride) {
                const __m512i src_reg = load_rows_64b(src, src_stride, 16);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC_VNNI(src_reg, zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else if (y_offset == 4) {
            __m128i prev = _mm_loadu_si128((const __m128i*)src);
            for (int i = 0; i < height; i += 4, src += 4 * src_stride, dst += 4 * dst_stride) {
                const __m512i s1      = load_rows_64b(src + src_stride, src_stride, 16);
                const __m512i s0      = _mm512_inserti32x4(_mm512_alignr_epi32(s1, s1, 12), prev, 0);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                prev                  = _mm_loadu_si128((const __m128i*)(src + 4 * src_stride));
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(s0, s1), zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else {
            const __m512i yfilter = load_bilinear_filter_512(y_offset);
            __m128i       prev    = _mm_loadu_si128((const __m128i*)src);
            for (int i = 0; i < height; i += 4, src += 4 * src_stride, dst += 4 * dst_stride) {
                const __m512i s1      = load_rows_64b(src + src_stride, src_stride, 16);
                const __m512i s0      = _mm512_inserti32x4(_mm512_alignr_epi32(s1, s1, 12), prev, 0);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                prev                  = _mm_loadu_si128((const __m128i*)(src + 4 * src_stride));
                MERGE_WITH_SRC_VNNI(s0, s1);
                FILTER_SRC_VNNI(yfilter);
                CALC_SUM_SSE_VNNI;
            }
        }
    } else if (x_offset == 4) {
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4, src += 4 * src_stride, dst += 4 * dst_stride) {
                const __m512i s0      = load_rows_64b(src, src_stride, 16);
                const __m512i s1      = load_rows_64b(src + 1, src_stride, 16);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(s0, s1), zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else if (y_offset == 4) {
            __m128i prev = _mm_avg_epu8(_mm_loadu_si128((const __m128i*)src),
                                        _mm_loadu_si128((const __m128i*)(src + 1)));
            for (int i = 0; i < height; i += 4, src += 4 * src_stride, dst += 4 * dst_stride) {
                const __m512i a1 = _mm512_avg_epu8(load_rows_64b(src + src_stride, src_stride, 16),
                                                   load_rows_64b(src + src_stride + 1, src_stride, 16));
                const __m512i a0      = _mm512_inserti32x4(_mm512_alignr_epi32(a1, a1, 12), prev, 0);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                prev                  = _mm512_extracti32x4_epi32(a1, 3);
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(a0, a1), zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else {
            const __m512i yfilter = load_bilinear_filter_512(y_offset);
            __m128i       prev    = _mm_avg_epu8(_mm_loadu_si128((const __m128i*)src),
                                                 _mm_loadu_si128((const __m128i*)(src + 1)));
            for (int i = 0; i < height; i += 4, src += 4 * src_stride, dst += 4 * dst_stride) {
                const __m512i a1 = _mm512_avg_epu8(load_rows_64b(src + src_stride, src_stride, 16),
                                                   load_rows_64b(src + src_stride + 1, src_stride, 16));
                const __m512i a0      = _mm512_inserti32x4(_mm512_alignr_epi32(a1, a1, 12), prev, 0);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                prev                  = _mm512_extracti32x4_epi32(a1, 3);
                MERGE_WITH_SRC_VNNI(a0, a1);
                FILTER_SRC_VNNI(yfilter);
                CALC_SUM_SSE_VNNI;
            }
        }
    } else {
        const __m512i xfilter = load_bilinear_filter_512(x_offset);
        if (y_offset == 0) {
            for (int i = 0; i < height; i += 4, src += 4 * src_stride, dst += 4 * dst_stride) {
                const __m512i s0      = load_rows_64b(src, src_stride, 16);
                const __m512i s1      = load_rows_64b(src + 1, src_stride, 16);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                MERGE_WITH_SRC_VNNI(s0, s1);
                FILTER_SRC_VNNI(xfilter);
                CALC_SUM_SSE_VNNI;
            }
        } else if (y_offset == 4) {
            const __m128i f128 = _mm512_castsi512_si128(xfilter);
            const __m128i p128 = _mm_set1_epi16(8);
            __m128i       prev = subpix_filter_row16_128(src, f128, p128);
            for (int i = 0; i < height; i += 4, src += 4 * src_stride, dst += 4 * dst_stride) {
                const __m512i h1      = subpix_filter_rows_512(load_rows_64b(src + src_stride, src_stride, 16),
                                                               load_rows_64b(src + src_stride + 1, src_stride, 16),
                                                               xfilter,
                                                               pw8);
                const __m512i h0      = _mm512_inserti32x4(_mm512_alignr_epi32(h1, h1, 12), prev, 0);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                prev                  = _mm512_extracti32x4_epi32(h1, 3);
                MERGE_WITH_SRC_VNNI(_mm512_avg_epu8(h0, h1), zero_reg);
                CALC_SUM_SSE_VNNI;
            }
        } else {
            const __m512i yfilter = load_bilinear_filter_512(y_offset);
            const __m128i f128    = _mm512_castsi512_si128(xfilter);
            const __m128i p128    = _mm_set1_epi16(8);
            __m128i       prev    = subpix_filter_row16_128(src, f128, p128);
            for (int i = 0; i < height; i += 4, src += 4 * src_stride, dst += 4 * dst_stride) {
                const __m512i h1      = subpix_filter_rows_512(load_rows_64b(src + src_stride, src_stride, 16),
                                                               load_rows_64b(src + src_stride + 1, src_stride, 16),
                                                               xfilter,
                                                               pw8);
                const __m512i h0      = _mm512_inserti32x4(_mm512_alignr_epi32(h1, h1, 12), prev, 0);
                const __m512i dst_reg = load_rows_64b(dst, dst_stride, 16);
                prev                  = _mm512_extracti32x4_epi32(h1, 3);
                MERGE_WITH_SRC_VNNI(h0, h1);
                FILTER_SRC_VNNI(yfilter);
                CALC_SUM_SSE_VNNI;
            }
        }
    }
    return (unsigned int)reduce_sum_sse_vnni(sse_reg, sum_reg, sse);
}

#define AOM_SUB_PIXEL_VAR_VNNI(w, h, wf, wlog2, hlog2)                                            \
    unsigned int svt_aom_sub_pixel_variance##w##x##h##_avx512vnni(const uint8_t* src,             \
                                                                  int            src_stride,      \
                                                                  int            x_offset,        \
                                                                  int            y_offset,        \
                                                                  const uint8_t* dst,             \
                                                                  int            dst_stride,      \
                                                                  unsigned int*  sse_ptr) {       \
        const int    hf  = (h) >> ((h) > 64);                                                     \
        const int    wf2 = AOMMIN(wf, 128);                                                       \
        unsigned int sse = 0;                                                                     \
        int          se  = 0;                                                                     \
        for (int i = 0; i < (w / wf2); ++i) {                                                     \
            const uint8_t* src_ptr = src;                                                         \
            const uint8_t* dst_ptr = dst;                                                         \
            for (int j = 0; j < (h / hf); ++j) {                                                  \
                unsigned int sse2;                                                                \
                const int    se2 = svt_aom_sub_pixel_variance##wf##xh_avx512vnni(                 \
                    src_ptr, src_stride, x_offset, y_offset, dst_ptr, dst_stride, hf, &sse2);     \
                dst_ptr += hf * dst_stride;                                                       \
                src_ptr += hf * src_stride;                                                       \
                se += se2;                                                                        \
                sse += sse2;                                                                      \
            }                                                                                     \
            src += wf;                                                                            \
            dst += wf;                                                                            \
        }                                                                                         \
        *sse_ptr = sse;                                                                           \
        return sse - (unsigned int)(((int64_t)se * se) >> (wlog2 + hlog2));                       \
    }

AOM_SUB_PIXEL_VAR_VNNI(128, 128, 64, 7, 7);
AOM_SUB_PIXEL_VAR_VNNI(128, 64, 64, 7, 6);
AOM_SUB_PIXEL_VAR_VNNI(64, 128, 64, 6, 7);
AOM_SUB_PIXEL_VAR_VNNI(64, 64, 64, 6, 6);
AOM_SUB_PIXEL_VAR_VNNI(64, 32, 64, 6, 5);
AOM_SUB_PIXEL_VAR_VNNI(64, 16, 64, 6, 4);

AOM_SUB_PIXEL_VAR_VNNI(32, 64, 32, 5, 6);
AOM_SUB_PIXEL_VAR_VNNI(32, 32, 32, 5, 5);
AOM_SUB_PIXEL_VAR_VNNI(32, 16, 32, 5, 4);
AOM_SUB_PIXEL_VAR_VNNI(32, 8, 32, 5, 3);

AOM_SUB_PIXEL_VAR_VNNI(16, 64, 16, 4, 6);
AOM_SUB_PIXEL_VAR_VNNI(16, 32, 16, 4, 5);
AOM_SUB_PIXEL_VAR_VNNI(16, 16, 16, 4, 4);
AOM_SUB_PIXEL_VAR_VNNI(16, 8, 16, 4, 3);
AOM_SUB_PIXEL_VAR_VNNI(16, 4, 16, 4, 2);

// h_v2.27: AVX-512 VNNI full-pel 16x16 MSE (replaces svt_aom_mse16x16_avx2: 112 -> 100 samples, 12.0% faster).
// Processes 2 rows (32 pixels) per ZMM via vpmovzxbw + vpsubw + vpdpwssd (8 iterations total).
uint32_t svt_aom_mse16x16_avx512vnni(const uint8_t* src, int32_t src_stride, const uint8_t* ref, int32_t ref_stride) {
    __m512i      sse0 = _mm512_setzero_si512();
    __m512i      sse1 = _mm512_setzero_si512();
    const size_t ss   = (size_t)src_stride;
    const size_t rs   = (size_t)ref_stride;
    const size_t ss2  = ss * 2;
    const size_t rs2  = rs * 2;

    for (int r = 0; r < 16; r += 4) {
        const __m256i s01 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)src)),
                                                    _mm_loadu_si128((const __m128i*)(src + ss)),
                                                    1);
        const __m256i r01 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)ref)),
                                                    _mm_loadu_si128((const __m128i*)(ref + rs)),
                                                    1);
        const __m256i s23 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(src + ss2))),
                                                    _mm_loadu_si128((const __m128i*)(src + ss2 + ss)),
                                                    1);
        const __m256i r23 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(ref + rs2))),
                                                    _mm_loadu_si128((const __m128i*)(ref + rs2 + rs)),
                                                    1);
        const __m512i d0  = _mm512_sub_epi16(_mm512_cvtepu8_epi16(s01), _mm512_cvtepu8_epi16(r01));
        const __m512i d1  = _mm512_sub_epi16(_mm512_cvtepu8_epi16(s23), _mm512_cvtepu8_epi16(r23));
        sse0              = _mm512_dpwssd_epi32(sse0, d0, d0);
        sse1              = _mm512_dpwssd_epi32(sse1, d1, d1);
        src += ss2 * 2;
        ref += rs2 * 2;
    }
    return (uint32_t)_mm512_reduce_add_epi32(_mm512_add_epi32(sse0, sse1));
}

#endif
