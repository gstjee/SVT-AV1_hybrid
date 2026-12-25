/*
 * Copyright(c) 2026 Meta Platforms, Inc. and affiliates.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license/software-license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
 */

// h_v2.13: Native 8-bit CDEF filter kernels for AVX-512BW/VL.
// Bit-exact with svt_cdef_filter_block_8bit_avx2 / svt_cdef_filter_block_8bit_c:
// - BLOCK_8X8 (sub=1): all 8x8 pixels in a single 512-bit ZMM pass (zero loop).
// - BLOCK_8X4 (sub=1): all 8x4 pixels in a single 256-bit YMM pass (zero loop).
// - BLOCK_4X8 (sub=1): all 4x8 pixels in a single 256-bit YMM pass using maddubs_epi16.
// Other block sizes / subsampling factors fall back cleanly to svt_cdef_filter_block_8bit_avx2.

#include "definitions.h"

#if EN_AVX512_SUPPORT
#include <immintrin.h>
#include <stddef.h>

#include "common_dsp_rtcd.h"
#include "cdef.h"

static INLINE __m512i constrain8x64_avx512(const __m512i a, const __m512i b, const __m512i thr, const __m128i damping,
                                           const __m512i shift_mask) {
    const __m512i bma     = _mm512_subs_epu8(b, a);
    const __m512i amb     = _mm512_subs_epu8(a, b);
    const __m512i diff    = _mm512_or_si512(amb, bma);
    const __m512i shifted = _mm512_and_si512(_mm512_srl_epi16(diff, damping), shift_mask);
    const __m512i s       = _mm512_subs_epu8(thr, shifted);
    return _mm512_sub_epi8(_mm512_min_epu8(amb, s), _mm512_min_epu8(bma, s));
}

static INLINE __m256i constrain8x32_avx512vl(const __m256i a, const __m256i b, const __m256i thr, const __m128i damping,
                                             const __m256i shift_mask) {
    const __m256i bma     = _mm256_subs_epu8(b, a);
    const __m256i amb     = _mm256_subs_epu8(a, b);
    const __m256i diff    = _mm256_or_si256(amb, bma);
    const __m256i shifted = _mm256_and_si256(_mm256_srl_epi16(diff, damping), shift_mask);
    const __m256i s       = _mm256_subs_epu8(thr, shifted);
    return _mm256_sub_epi8(_mm256_min_epu8(amb, s), _mm256_min_epu8(bma, s));
}

// Per-128-bit-lane unpack with row order (r0, r2, r1, r3, r4, r6, r5, r7) lands
// rows {0, 1, 4, 5} in acc_lo (unpacklo) and rows {2, 3, 6, 7} in acc_hi (unpackhi).
static INLINE void accum_taps2_avx512(__m512i* acc_lo, __m512i* acc_hi, const __m512i taps_u8, const __m512i csum_a,
                                      const __m512i csum_b) {
    const __m512i il = _mm512_unpacklo_epi8(csum_a, csum_b);
    const __m512i ih = _mm512_unpackhi_epi8(csum_a, csum_b);
    *acc_lo          = _mm512_add_epi16(*acc_lo, _mm512_maddubs_epi16(taps_u8, il));
    *acc_hi          = _mm512_add_epi16(*acc_hi, _mm512_maddubs_epi16(taps_u8, ih));
}

static INLINE void accum_taps2_avx2(__m256i* acc_lo, __m256i* acc_hi, const __m256i taps_u8, const __m256i csum_a,
                                    const __m256i csum_b) {
    const __m256i il = _mm256_unpacklo_epi8(csum_a, csum_b);
    const __m256i ih = _mm256_unpackhi_epi8(csum_a, csum_b);
    *acc_lo          = _mm256_add_epi16(*acc_lo, _mm256_maddubs_epi16(taps_u8, il));
    *acc_hi          = _mm256_add_epi16(*acc_hi, _mm256_maddubs_epi16(taps_u8, ih));
}

// res = clamp(row + ((sum + 8 + (sum < 0 ? -1 : 0)) >> 4), min, max)
// Using srai(sum, 15) lets add(sum, 8) and sign extraction run in parallel.
static INLINE __m512i cdef_finalize_4rows_avx512(const __m512i sum, const __m256i row_u8, const __m256i min_u8,
                                                 const __m256i max_u8) {
    const __m512i row16  = _mm512_cvtepu8_epi16(row_u8);
    const __m512i min16  = _mm512_cvtepu8_epi16(min_u8);
    const __m512i max16  = _mm512_cvtepu8_epi16(max_u8);
    const __m512i sum_p8 = _mm512_add_epi16(sum, _mm512_set1_epi16(8));
    const __m512i s      = _mm512_add_epi16(sum_p8, _mm512_srai_epi16(sum, 15));
    __m512i       res    = _mm512_add_epi16(_mm512_srai_epi16(s, 4), row16);
    return _mm512_min_epi16(_mm512_max_epi16(res, min16), max16);
}

static INLINE __m256i cdef_finalize_2rows_avx2(const __m256i sum, const __m128i row_u8, const __m128i min_u8,
                                               const __m128i max_u8) {
    const __m256i row16  = _mm256_cvtepu8_epi16(row_u8);
    const __m256i min16  = _mm256_cvtepu8_epi16(min_u8);
    const __m256i max16  = _mm256_cvtepu8_epi16(max_u8);
    const __m256i sum_p8 = _mm256_add_epi16(sum, _mm256_set1_epi16(8));
    const __m256i s      = _mm256_add_epi16(sum_p8, _mm256_srai_epi16(sum, 15));
    __m256i       res    = _mm256_add_epi16(_mm256_srai_epi16(s, 4), row16);
    return _mm256_min_epi16(_mm256_max_epi16(res, min16), max16);
}

#define LOAD4_ORD_S1(BASE, OFF)                                                                           \
    _mm256_inserti128_si256(                                                                              \
        _mm256_castsi128_si256(                                                                           \
            _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)((BASE) + (OFF))),                         \
                               _mm_loadl_epi64((const __m128i*)((BASE) + (OFF) + 2 * CDEF_BSTRIDE)))),    \
        _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)((BASE) + (OFF) + 1 * CDEF_BSTRIDE)),          \
                           _mm_loadl_epi64((const __m128i*)((BASE) + (OFF) + 3 * CDEF_BSTRIDE))),         \
        1)

#define LOAD8_ORD_S1(BASE, OFF)                                                                           \
    _mm512_inserti64x4(_mm512_castsi256_si512(LOAD4_ORD_S1(BASE, OFF)),                                   \
                       LOAD4_ORD_S1((BASE) + 4 * CDEF_BSTRIDE, OFF), 1)

#define LOAD8_4PX_S1(BASE, OFF)                                                                           \
    _mm256_setr_epi32(*(const int*)((BASE) + (0) * CDEF_BSTRIDE + (OFF)),                                 \
                      *(const int*)((BASE) + (2) * CDEF_BSTRIDE + (OFF)),                                 \
                      *(const int*)((BASE) + (4) * CDEF_BSTRIDE + (OFF)),                                 \
                      *(const int*)((BASE) + (6) * CDEF_BSTRIDE + (OFF)),                                 \
                      *(const int*)((BASE) + (1) * CDEF_BSTRIDE + (OFF)),                                 \
                      *(const int*)((BASE) + (3) * CDEF_BSTRIDE + (OFF)),                                 \
                      *(const int*)((BASE) + (5) * CDEF_BSTRIDE + (OFF)),                                 \
                      *(const int*)((BASE) + (7) * CDEF_BSTRIDE + (OFF)))

// Single-pass 512-bit ZMM kernel for 8x8 blocks (subsampling_factor == 1).
static void cdef_8x8_s1_avx512(uint8_t* dst, int32_t dstride, const uint8_t* in, int32_t pri_strength,
                               int32_t sec_strength, int32_t dir, int32_t damping, int32_t coeff_shift) {
    const int*    pri_taps = svt_aom_eb_cdef_pri_taps[(pri_strength >> coeff_shift) & 1];
    const int*    sec_taps = svt_aom_eb_cdef_sec_taps[(pri_strength >> coeff_shift) & 1];
    const __m512i row      = LOAD8_ORD_S1(in, 0);
    __m512i       mn = row, mx = row, tap, ca, cb;
    __m512i       suma = _mm512_setzero_si512();
    __m512i       sumb = _mm512_setzero_si512();

    if (pri_strength) {
        const int32_t   pri_damping = AOMMAX(0, damping - get_msb(pri_strength));
        const ptrdiff_t po1         = svt_aom_eb_cdef_directions[dir][0];
        const ptrdiff_t po2         = svt_aom_eb_cdef_directions[dir][1];
        const __m512i   prithr      = _mm512_set1_epi8((char)pri_strength);
        const __m128i   pridamp     = _mm_cvtsi32_si128(pri_damping);
        const __m512i   primask     = _mm512_set1_epi8((char)(0xFF >> pri_damping));
        const __m512i   pri_tt = _mm512_set1_epi16((short)(((pri_taps[1] & 0xFF) << 8) | (pri_taps[0] & 0xFF)));

        tap = LOAD8_ORD_S1(in, po1);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        ca  = constrain8x64_avx512(tap, row, prithr, pridamp, primask);

        tap = LOAD8_ORD_S1(in, -po1);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        ca  = _mm512_add_epi8(ca, constrain8x64_avx512(tap, row, prithr, pridamp, primask));

        tap = LOAD8_ORD_S1(in, po2);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        cb  = constrain8x64_avx512(tap, row, prithr, pridamp, primask);

        tap = LOAD8_ORD_S1(in, -po2);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        cb  = _mm512_add_epi8(cb, constrain8x64_avx512(tap, row, prithr, pridamp, primask));

        accum_taps2_avx512(&suma, &sumb, pri_tt, ca, cb);
    }

    if (sec_strength) {
        const int32_t   sec_damping = AOMMAX(0, damping - get_msb(sec_strength));
        const ptrdiff_t s1o1        = svt_aom_eb_cdef_directions[dir + 2][0];
        const ptrdiff_t s1o2        = svt_aom_eb_cdef_directions[dir + 2][1];
        const ptrdiff_t s2o1        = svt_aom_eb_cdef_directions[dir - 2][0];
        const ptrdiff_t s2o2        = svt_aom_eb_cdef_directions[dir - 2][1];
        const __m512i   secthr      = _mm512_set1_epi8((char)sec_strength);
        const __m128i   secdamp     = _mm_cvtsi32_si128(sec_damping);
        const __m512i   secmask     = _mm512_set1_epi8((char)(0xFF >> sec_damping));
        const __m512i   sec_tt = _mm512_set1_epi16((short)(((sec_taps[1] & 0xFF) << 8) | (sec_taps[0] & 0xFF)));

        tap = LOAD8_ORD_S1(in, s1o1);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        ca  = constrain8x64_avx512(tap, row, secthr, secdamp, secmask);

        tap = LOAD8_ORD_S1(in, -s1o1);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        ca  = _mm512_add_epi8(ca, constrain8x64_avx512(tap, row, secthr, secdamp, secmask));

        tap = LOAD8_ORD_S1(in, s2o1);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        ca  = _mm512_add_epi8(ca, constrain8x64_avx512(tap, row, secthr, secdamp, secmask));

        tap = LOAD8_ORD_S1(in, -s2o1);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        ca  = _mm512_add_epi8(ca, constrain8x64_avx512(tap, row, secthr, secdamp, secmask));

        tap = LOAD8_ORD_S1(in, s1o2);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        cb  = constrain8x64_avx512(tap, row, secthr, secdamp, secmask);

        tap = LOAD8_ORD_S1(in, -s1o2);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        cb  = _mm512_add_epi8(cb, constrain8x64_avx512(tap, row, secthr, secdamp, secmask));

        tap = LOAD8_ORD_S1(in, s2o2);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        cb  = _mm512_add_epi8(cb, constrain8x64_avx512(tap, row, secthr, secdamp, secmask));

        tap = LOAD8_ORD_S1(in, -s2o2);
        mn  = _mm512_min_epu8(mn, tap);
        mx  = _mm512_max_epu8(mx, tap);
        cb  = _mm512_add_epi8(cb, constrain8x64_avx512(tap, row, secthr, secdamp, secmask));

        accum_taps2_avx512(&suma, &sumb, sec_tt, ca, cb);
    }

    // Reorder qwords from (r0, r2, r1, r3, r4, r6, r5, r7) to
    // low256 = (r0, r1, r4, r5) matching suma, high256 = (r2, r3, r6, r7) matching sumb.
    const __m512i perm = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    const __m512i rowp = _mm512_permutexvar_epi64(perm, row);
    const __m512i mnp  = _mm512_permutexvar_epi64(perm, mn);
    const __m512i mxp  = _mm512_permutexvar_epi64(perm, mx);

    const __m512i res_a = cdef_finalize_4rows_avx512(
        suma, _mm512_castsi512_si256(rowp), _mm512_castsi512_si256(mnp), _mm512_castsi512_si256(mxp));
    const __m512i res_b = cdef_finalize_4rows_avx512(
        sumb, _mm512_extracti64x4_epi64(rowp, 1), _mm512_extracti64x4_epi64(mnp, 1), _mm512_extracti64x4_epi64(mxp, 1));
    // packus_epi16 interleaves per 128-bit lane -> (r0, r2, r1, r3, r4, r6, r5, r7).
    const __m512i packed = _mm512_packus_epi16(res_a, res_b);
    const __m256i p01    = _mm512_castsi512_si256(packed);
    const __m256i p23    = _mm512_extracti64x4_epi64(packed, 1);
    const __m128i q02    = _mm256_castsi256_si128(p01);
    const __m128i q13    = _mm256_extracti128_si256(p01, 1);
    const __m128i q46    = _mm256_castsi256_si128(p23);
    const __m128i q57    = _mm256_extracti128_si256(p23, 1);

    const ptrdiff_t ds = dstride;
    _mm_storel_epi64((__m128i*)(dst + 0 * ds), q02);
    _mm_storel_epi64((__m128i*)(dst + 1 * ds), q13);
    _mm_storeh_pd((double*)(dst + 2 * ds), _mm_castsi128_pd(q02));
    _mm_storeh_pd((double*)(dst + 3 * ds), _mm_castsi128_pd(q13));
    _mm_storel_epi64((__m128i*)(dst + 4 * ds), q46);
    _mm_storel_epi64((__m128i*)(dst + 5 * ds), q57);
    _mm_storeh_pd((double*)(dst + 6 * ds), _mm_castsi128_pd(q46));
    _mm_storeh_pd((double*)(dst + 7 * ds), _mm_castsi128_pd(q57));
}

// Single-pass 256-bit YMM kernel for 8x4 blocks (subsampling_factor == 1, zero tail guards).
static void cdef_8x4_s1_avx512(uint8_t* dst, int32_t dstride, const uint8_t* in, int32_t pri_strength,
                               int32_t sec_strength, int32_t dir, int32_t damping, int32_t coeff_shift) {
    const int*    pri_taps = svt_aom_eb_cdef_pri_taps[(pri_strength >> coeff_shift) & 1];
    const int*    sec_taps = svt_aom_eb_cdef_sec_taps[(pri_strength >> coeff_shift) & 1];
    const __m256i row      = LOAD4_ORD_S1(in, 0);
    __m256i       mn = row, mx = row, tap, ca, cb;
    __m256i       suma = _mm256_setzero_si256();
    __m256i       sumb = _mm256_setzero_si256();

    if (pri_strength) {
        const int32_t   pri_damping = AOMMAX(0, damping - get_msb(pri_strength));
        const ptrdiff_t po1         = svt_aom_eb_cdef_directions[dir][0];
        const ptrdiff_t po2         = svt_aom_eb_cdef_directions[dir][1];
        const __m256i   prithr      = _mm256_set1_epi8((char)pri_strength);
        const __m128i   pridamp     = _mm_cvtsi32_si128(pri_damping);
        const __m256i   primask     = _mm256_set1_epi8((char)(0xFF >> pri_damping));
        const __m256i   pri_tt = _mm256_set1_epi16((short)(((pri_taps[1] & 0xFF) << 8) | (pri_taps[0] & 0xFF)));

        tap = LOAD4_ORD_S1(in, po1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = constrain8x32_avx512vl(tap, row, prithr, pridamp, primask);

        tap = LOAD4_ORD_S1(in, -po1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = _mm256_add_epi8(ca, constrain8x32_avx512vl(tap, row, prithr, pridamp, primask));

        tap = LOAD4_ORD_S1(in, po2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = constrain8x32_avx512vl(tap, row, prithr, pridamp, primask);

        tap = LOAD4_ORD_S1(in, -po2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = _mm256_add_epi8(cb, constrain8x32_avx512vl(tap, row, prithr, pridamp, primask));

        accum_taps2_avx2(&suma, &sumb, pri_tt, ca, cb);
    }

    if (sec_strength) {
        const int32_t   sec_damping = AOMMAX(0, damping - get_msb(sec_strength));
        const ptrdiff_t s1o1        = svt_aom_eb_cdef_directions[dir + 2][0];
        const ptrdiff_t s1o2        = svt_aom_eb_cdef_directions[dir + 2][1];
        const ptrdiff_t s2o1        = svt_aom_eb_cdef_directions[dir - 2][0];
        const ptrdiff_t s2o2        = svt_aom_eb_cdef_directions[dir - 2][1];
        const __m256i   secthr      = _mm256_set1_epi8((char)sec_strength);
        const __m128i   secdamp     = _mm_cvtsi32_si128(sec_damping);
        const __m256i   secmask     = _mm256_set1_epi8((char)(0xFF >> sec_damping));
        const __m256i   sec_tt = _mm256_set1_epi16((short)(((sec_taps[1] & 0xFF) << 8) | (sec_taps[0] & 0xFF)));

        tap = LOAD4_ORD_S1(in, s1o1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask);

        tap = LOAD4_ORD_S1(in, -s1o1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = _mm256_add_epi8(ca, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD4_ORD_S1(in, s2o1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = _mm256_add_epi8(ca, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD4_ORD_S1(in, -s2o1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = _mm256_add_epi8(ca, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD4_ORD_S1(in, s1o2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask);

        tap = LOAD4_ORD_S1(in, -s1o2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = _mm256_add_epi8(cb, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD4_ORD_S1(in, s2o2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = _mm256_add_epi8(cb, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD4_ORD_S1(in, -s2o2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = _mm256_add_epi8(cb, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        accum_taps2_avx2(&suma, &sumb, sec_tt, ca, cb);
    }

    const __m256i rowo  = _mm256_permute4x64_epi64(row, _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i mno   = _mm256_permute4x64_epi64(mn, _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i mxo   = _mm256_permute4x64_epi64(mx, _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i res_a = cdef_finalize_2rows_avx2(
        suma, _mm256_castsi256_si128(rowo), _mm256_castsi256_si128(mno), _mm256_castsi256_si128(mxo));
    const __m256i res_b = cdef_finalize_2rows_avx2(
        sumb, _mm256_extracti128_si256(rowo, 1), _mm256_extracti128_si256(mno, 1), _mm256_extracti128_si256(mxo, 1));
    const __m256i packed = _mm256_packus_epi16(res_a, res_b);
    const __m128i q02    = _mm256_castsi256_si128(packed);
    const __m128i q13    = _mm256_extracti128_si256(packed, 1);

    const ptrdiff_t ds = dstride;
    _mm_storel_epi64((__m128i*)(dst + 0 * ds), q02);
    _mm_storel_epi64((__m128i*)(dst + 1 * ds), q13);
    _mm_storeh_pd((double*)(dst + 2 * ds), _mm_castsi128_pd(q02));
    _mm_storeh_pd((double*)(dst + 3 * ds), _mm_castsi128_pd(q13));
}

// Single-pass 256-bit YMM kernel for 4x8 blocks (subsampling_factor == 1) using maddubs_epi16.
// Loaded row order (r0, r2, r4, r6, r1, r3, r5, r7): wait — unpacklo_epi8 works on 128-bit lanes,
// so using (r0, r2, r1, r3 | r4, r6, r5, r7) pairs (r0,r2),(r1,r3) in lane 0 and (r4,r6),(r5,r7) in lane 1.
static void cdef_4x8_s1_avx512(uint8_t* dst, int32_t dstride, const uint8_t* in, int32_t pri_strength,
                               int32_t sec_strength, int32_t dir, int32_t damping, int32_t coeff_shift) {
    const int*    pri_taps = svt_aom_eb_cdef_pri_taps[(pri_strength >> coeff_shift) & 1];
    const int*    sec_taps = svt_aom_eb_cdef_sec_taps[(pri_strength >> coeff_shift) & 1];
    const __m256i row      = LOAD8_4PX_S1(in, 0);
    __m256i       mn = row, mx = row, tap, ca, cb;
    __m256i       suma = _mm256_setzero_si256();
    __m256i       sumb = _mm256_setzero_si256();

    // For LOAD8_4PX_S1 = (r0, r2, r4, r6 | r1, r3, r5, r7):
    // unpacklo_epi8 takes low 8 bytes of each 128-bit lane = (r0, r2 | r1, r3)
    // unpackhi_epi8 takes high 8 bytes of each 128-bit lane = (r4, r6 | r5, r7)
    // In int16 after maddubs_epi16:
    // suma = (r0, r2, r1, r3), sumb = (r4, r6, r5, r7)!
    // So matching row/mn/mx ordering for finalize is:
    // lo128 = (r0, r2, r1, r3) -> pack(even, odd), hi128 = (r4, r6, r5, r7)!
    if (pri_strength) {
        const int32_t   pri_damping = AOMMAX(0, damping - get_msb(pri_strength));
        const ptrdiff_t po1         = svt_aom_eb_cdef_directions[dir][0];
        const ptrdiff_t po2         = svt_aom_eb_cdef_directions[dir][1];
        const __m256i   prithr      = _mm256_set1_epi8((char)pri_strength);
        const __m128i   pridamp     = _mm_cvtsi32_si128(pri_damping);
        const __m256i   primask     = _mm256_set1_epi8((char)(0xFF >> pri_damping));
        const __m256i   pri_tt = _mm256_set1_epi16((short)(((pri_taps[1] & 0xFF) << 8) | (pri_taps[0] & 0xFF)));

        tap = LOAD8_4PX_S1(in, po1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = constrain8x32_avx512vl(tap, row, prithr, pridamp, primask);

        tap = LOAD8_4PX_S1(in, -po1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = _mm256_add_epi8(ca, constrain8x32_avx512vl(tap, row, prithr, pridamp, primask));

        tap = LOAD8_4PX_S1(in, po2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = constrain8x32_avx512vl(tap, row, prithr, pridamp, primask);

        tap = LOAD8_4PX_S1(in, -po2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = _mm256_add_epi8(cb, constrain8x32_avx512vl(tap, row, prithr, pridamp, primask));

        accum_taps2_avx2(&suma, &sumb, pri_tt, ca, cb);
    }

    if (sec_strength) {
        const int32_t   sec_damping = AOMMAX(0, damping - get_msb(sec_strength));
        const ptrdiff_t s1o1        = svt_aom_eb_cdef_directions[dir + 2][0];
        const ptrdiff_t s1o2        = svt_aom_eb_cdef_directions[dir + 2][1];
        const ptrdiff_t s2o1        = svt_aom_eb_cdef_directions[dir - 2][0];
        const ptrdiff_t s2o2        = svt_aom_eb_cdef_directions[dir - 2][1];
        const __m256i   secthr      = _mm256_set1_epi8((char)sec_strength);
        const __m128i   secdamp     = _mm_cvtsi32_si128(sec_damping);
        const __m256i   secmask     = _mm256_set1_epi8((char)(0xFF >> sec_damping));
        const __m256i   sec_tt = _mm256_set1_epi16((short)(((sec_taps[1] & 0xFF) << 8) | (sec_taps[0] & 0xFF)));

        tap = LOAD8_4PX_S1(in, s1o1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask);

        tap = LOAD8_4PX_S1(in, -s1o1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = _mm256_add_epi8(ca, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD8_4PX_S1(in, s2o1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = _mm256_add_epi8(ca, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD8_4PX_S1(in, -s2o1);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        ca  = _mm256_add_epi8(ca, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD8_4PX_S1(in, s1o2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask);

        tap = LOAD8_4PX_S1(in, -s1o2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = _mm256_add_epi8(cb, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD8_4PX_S1(in, s2o2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = _mm256_add_epi8(cb, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD8_4PX_S1(in, -s2o2);
        mn  = _mm256_min_epu8(mn, tap);
        mx  = _mm256_max_epu8(mx, tap);
        cb  = _mm256_add_epi8(cb, constrain8x32_avx512vl(tap, row, secthr, secdamp, secmask));

        accum_taps2_avx2(&suma, &sumb, sec_tt, ca, cb);
    }

    // Reorder 32-bit dwords from (r0, r2, r4, r6, r1, r3, r5, r7) to
    // (r0, r2, r1, r3, r4, r6, r5, r7) -> low128 matches suma, high128 matches sumb.
    const __m256i perm  = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    const __m256i rowp  = _mm256_permutevar8x32_epi32(row, perm);
    const __m256i mnp   = _mm256_permutevar8x32_epi32(mn, perm);
    const __m256i mxp   = _mm256_permutevar8x32_epi32(mx, perm);
    const __m256i res_a = cdef_finalize_2rows_avx2(
        suma, _mm256_castsi256_si128(rowp), _mm256_castsi256_si128(mnp), _mm256_castsi256_si128(mxp));
    const __m256i res_b = cdef_finalize_2rows_avx2(
        sumb, _mm256_extracti128_si256(rowp, 1), _mm256_extracti128_si256(mnp, 1), _mm256_extracti128_si256(mxp, 1));
    // packus_epi16 interleaves per 128-bit lane:
    // lane0 = (r0, r2, r4, r6), lane1 = (r1, r3, r5, r7)
    const __m256i packed = _mm256_packus_epi16(res_a, res_b);
    const __m128i pe     = _mm256_castsi256_si128(packed);
    const __m128i po     = _mm256_extracti128_si256(packed, 1);

    const ptrdiff_t ds = dstride;
    *(int32_t*)(dst + 0 * ds) = _mm_extract_epi32(pe, 0);
    *(int32_t*)(dst + 1 * ds) = _mm_extract_epi32(po, 0);
    *(int32_t*)(dst + 2 * ds) = _mm_extract_epi32(pe, 1);
    *(int32_t*)(dst + 3 * ds) = _mm_extract_epi32(po, 1);
    *(int32_t*)(dst + 4 * ds) = _mm_extract_epi32(pe, 2);
    *(int32_t*)(dst + 5 * ds) = _mm_extract_epi32(po, 2);
    *(int32_t*)(dst + 6 * ds) = _mm_extract_epi32(pe, 3);
    *(int32_t*)(dst + 7 * ds) = _mm_extract_epi32(po, 3);
}

#define LOAD4_4PX_S1(BASE, OFF)                                                                           \
    _mm_setr_epi32(*(const int*)((BASE) + (0) * CDEF_BSTRIDE + (OFF)),                                    \
                   *(const int*)((BASE) + (2) * CDEF_BSTRIDE + (OFF)),                                    \
                   *(const int*)((BASE) + (1) * CDEF_BSTRIDE + (OFF)),                                    \
                   *(const int*)((BASE) + (3) * CDEF_BSTRIDE + (OFF)))

static INLINE __m128i constrain4x4_avx512vl(const __m128i a, const __m128i b, const __m128i thr, const __m128i damping,
                                            const __m128i shift_mask) {
    const __m128i bma     = _mm_subs_epu8(b, a);
    const __m128i amb     = _mm_subs_epu8(a, b);
    const __m128i diff    = _mm_or_si128(amb, bma);
    const __m128i shifted = _mm_and_si128(_mm_srl_epi16(diff, damping), shift_mask);
    const __m128i s       = _mm_subs_epu8(thr, shifted);
    return _mm_sub_epi8(_mm_min_epu8(amb, s), _mm_min_epu8(bma, s));
}

// Single-pass 128-bit XMM kernel for 4x4 blocks (matches AVX2's else branch: height=4, sub=1).
// Loaded row order (r0, r2, r1, r3) -> unpacklo=(r0,r2) in suma, unpackhi=(r1,r3) in sumb.
// Zero row/min/max shuffle needed before finalize!
static void cdef_4x4_s1_avx512(uint8_t* dst, int32_t dstride, const uint8_t* in, int32_t pri_strength,
                               int32_t sec_strength, int32_t dir, int32_t damping, int32_t coeff_shift) {
    const int*    pri_taps = svt_aom_eb_cdef_pri_taps[(pri_strength >> coeff_shift) & 1];
    const int*    sec_taps = svt_aom_eb_cdef_sec_taps[(pri_strength >> coeff_shift) & 1];
    const __m128i row      = LOAD4_4PX_S1(in, 0);
    __m128i       mn = row, mx = row, tap, ca, cb;
    __m128i       suma = _mm_setzero_si128();
    __m128i       sumb = _mm_setzero_si128();

    if (pri_strength) {
        const int32_t   pri_damping = AOMMAX(0, damping - get_msb(pri_strength));
        const ptrdiff_t po1         = svt_aom_eb_cdef_directions[dir][0];
        const ptrdiff_t po2         = svt_aom_eb_cdef_directions[dir][1];
        const __m128i   prithr      = _mm_set1_epi8((char)pri_strength);
        const __m128i   pridamp     = _mm_cvtsi32_si128(pri_damping);
        const __m128i   primask     = _mm_set1_epi8((char)(0xFF >> pri_damping));
        const __m128i   pri_tt = _mm_set1_epi16((short)(((pri_taps[1] & 0xFF) << 8) | (pri_taps[0] & 0xFF)));

        tap = LOAD4_4PX_S1(in, po1);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        ca  = constrain4x4_avx512vl(tap, row, prithr, pridamp, primask);

        tap = LOAD4_4PX_S1(in, -po1);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        ca  = _mm_add_epi8(ca, constrain4x4_avx512vl(tap, row, prithr, pridamp, primask));

        tap = LOAD4_4PX_S1(in, po2);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        cb  = constrain4x4_avx512vl(tap, row, prithr, pridamp, primask);

        tap = LOAD4_4PX_S1(in, -po2);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        cb  = _mm_add_epi8(cb, constrain4x4_avx512vl(tap, row, prithr, pridamp, primask));

        suma = _mm_add_epi16(suma, _mm_maddubs_epi16(pri_tt, _mm_unpacklo_epi8(ca, cb)));
        sumb = _mm_add_epi16(sumb, _mm_maddubs_epi16(pri_tt, _mm_unpackhi_epi8(ca, cb)));
    }

    if (sec_strength) {
        const int32_t   sec_damping = AOMMAX(0, damping - get_msb(sec_strength));
        const ptrdiff_t s1o1        = svt_aom_eb_cdef_directions[dir + 2][0];
        const ptrdiff_t s1o2        = svt_aom_eb_cdef_directions[dir + 2][1];
        const ptrdiff_t s2o1        = svt_aom_eb_cdef_directions[dir - 2][0];
        const ptrdiff_t s2o2        = svt_aom_eb_cdef_directions[dir - 2][1];
        const __m128i   secthr      = _mm_set1_epi8((char)sec_strength);
        const __m128i   secdamp     = _mm_cvtsi32_si128(sec_damping);
        const __m128i   secmask     = _mm_set1_epi8((char)(0xFF >> sec_damping));
        const __m128i   sec_tt = _mm_set1_epi16((short)(((sec_taps[1] & 0xFF) << 8) | (sec_taps[0] & 0xFF)));

        tap = LOAD4_4PX_S1(in, s1o1);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        ca  = constrain4x4_avx512vl(tap, row, secthr, secdamp, secmask);

        tap = LOAD4_4PX_S1(in, -s1o1);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        ca  = _mm_add_epi8(ca, constrain4x4_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD4_4PX_S1(in, s2o1);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        ca  = _mm_add_epi8(ca, constrain4x4_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD4_4PX_S1(in, -s2o1);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        ca  = _mm_add_epi8(ca, constrain4x4_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD4_4PX_S1(in, s1o2);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        cb  = constrain4x4_avx512vl(tap, row, secthr, secdamp, secmask);

        tap = LOAD4_4PX_S1(in, -s1o2);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        cb  = _mm_add_epi8(cb, constrain4x4_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD4_4PX_S1(in, s2o2);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        cb  = _mm_add_epi8(cb, constrain4x4_avx512vl(tap, row, secthr, secdamp, secmask));

        tap = LOAD4_4PX_S1(in, -s2o2);
        mn  = _mm_min_epu8(mn, tap);
        mx  = _mm_max_epu8(mx, tap);
        cb  = _mm_add_epi8(cb, constrain4x4_avx512vl(tap, row, secthr, secdamp, secmask));

        suma = _mm_add_epi16(suma, _mm_maddubs_epi16(sec_tt, _mm_unpacklo_epi8(ca, cb)));
        sumb = _mm_add_epi16(sumb, _mm_maddubs_epi16(sec_tt, _mm_unpackhi_epi8(ca, cb)));
    }

    // row/mn/mx already hold (r0, r2 | r1, r3) matching suma=(r0, r2) and sumb=(r1, r3).
    const __m128i eight  = _mm_set1_epi16(8);
    const __m128i sa     = _mm_add_epi16(_mm_add_epi16(suma, eight), _mm_srai_epi16(suma, 15));
    const __m128i sb     = _mm_add_epi16(_mm_add_epi16(sumb, eight), _mm_srai_epi16(sumb, 15));
    __m128i       res_a  = _mm_add_epi16(_mm_srai_epi16(sa, 4), _mm_cvtepu8_epi16(row));
    __m128i       res_b  = _mm_add_epi16(_mm_srai_epi16(sb, 4), _mm_cvtepu8_epi16(_mm_srli_si128(row, 8)));
    res_a                = _mm_min_epi16(_mm_max_epi16(res_a, _mm_cvtepu8_epi16(mn)), _mm_cvtepu8_epi16(mx));
    res_b                = _mm_min_epi16(_mm_max_epi16(res_b, _mm_cvtepu8_epi16(_mm_srli_si128(mn, 8))),
                                         _mm_cvtepu8_epi16(_mm_srli_si128(mx, 8)));
    const __m128i packed = _mm_packus_epi16(res_a, res_b);

    const ptrdiff_t ds        = dstride;
    *(int32_t*)(dst + 0 * ds) = _mm_extract_epi32(packed, 0);
    *(int32_t*)(dst + 2 * ds) = _mm_extract_epi32(packed, 1);
    *(int32_t*)(dst + 1 * ds) = _mm_extract_epi32(packed, 2);
    *(int32_t*)(dst + 3 * ds) = _mm_extract_epi32(packed, 3);
}

void svt_cdef_filter_block_8bit_avx512(uint8_t* dst, int32_t dstride, const uint8_t* in, int32_t pri_strength,
                                       int32_t sec_strength, int32_t dir, int32_t damping, int32_t bsize,
                                       int32_t coeff_shift, uint8_t subsampling_factor) {
    if (subsampling_factor == 1) {
        if (bsize == BLOCK_8X8) {
            cdef_8x8_s1_avx512(dst, dstride, in, pri_strength, sec_strength, dir, damping, coeff_shift);
            return;
        }
        if (bsize == BLOCK_4X8) {
            cdef_4x8_s1_avx512(dst, dstride, in, pri_strength, sec_strength, dir, damping, coeff_shift);
            return;
        }
        if (bsize == BLOCK_8X4) {
            cdef_8x4_s1_avx512(dst, dstride, in, pri_strength, sec_strength, dir, damping, coeff_shift);
            return;
        }
    }
    if (bsize != BLOCK_8X8 && bsize != BLOCK_4X8 && bsize != BLOCK_8X4) {
        cdef_4x4_s1_avx512(dst, dstride, in, pri_strength, sec_strength, dir, damping, coeff_shift);
        return;
    }
    svt_cdef_filter_block_8bit_avx2(
        dst, dstride, in, pri_strength, sec_strength, dir, damping, bsize, coeff_shift, subsampling_factor);
}
#endif // EN_AVX512_SUPPORT
