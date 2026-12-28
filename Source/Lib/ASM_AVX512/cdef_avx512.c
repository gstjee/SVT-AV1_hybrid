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
#include "aom_dsp_rtcd.h"
#include "cdef.h"
#include "memory_avx2.h"
#include "synonyms_avx512.h"

uint64_t svt_search_one_dual_avx512(int* lev0, int* lev1, int nb_strengths, uint64_t** mse[2], int sb_count,
                                    int start_gi, int end_gi) {
    const int start        = start_gi & ~7;
    uint64_t  best_tot_mse = (uint64_t)1 << 63;
    int32_t   best_id0     = 0;
    int32_t   best_id1     = 0;
    int32_t   i, j;
    DECLARE_ALIGNED(64, uint64_t, tot_mse[TOTAL_STRENGTHS][TOTAL_STRENGTHS]);

    memset(tot_mse + start_gi * TOTAL_STRENGTHS, 0, sizeof(tot_mse[0][0]) * (end_gi - start_gi) * TOTAL_STRENGTHS);

    for (i = 0; i < sb_count; i++) {
        int32_t  gi;
        uint64_t best_mse = (uint64_t)1 << 63;
        /* Find best mse among already selected options. */
        for (gi = 0; gi < nb_strengths; gi++) {
            uint64_t curr = mse[0][i][lev0[gi]];
            curr += mse[1][i][lev1[gi]];
            if (curr < best_mse) {
                best_mse = curr;
            }
        }

        const __m512i best_mse_ = _mm512_set1_epi64(best_mse);

        /* Find best mse when adding each possible new option. */
        for (j = start_gi; j < end_gi; ++j) {
            int32_t       k;
            const __m512i mse0 = _mm512_set1_epi64(mse[0][i][j]);

            for (k = start; k < end_gi; k += 8) {
                const __m512i mse1 = _mm512_loadu_si512((const __m512i*)&mse[1][i][k]);
                const __m512i tot  = zz_load_512(&tot_mse[j][k]);
                const __m512i curr = _mm512_add_epi64(mse0, mse1);
                const __m512i best = _mm512_min_epu64(best_mse_, curr);
                const __m512i d    = _mm512_add_epi64(tot, best);
                zz_store_512(&tot_mse[j][k], d);
            }
        }
    }

    for (j = start_gi; j < end_gi; j++) {
        int32_t k;
        for (k = start_gi; k < end_gi; k++) {
            if (tot_mse[j][k] < best_tot_mse) {
                best_tot_mse = tot_mse[j][k];
                best_id0     = j;
                best_id1     = k;
            }
        }
    }

    lev0[nb_strengths] = best_id0;
    lev1[nb_strengths] = best_id1;

    return best_tot_mse;
}

// ---------- h_v1.7: AVX-512 compute_cdef_dist_8bit ----------

static INLINE __m512i load_8x8_u8_512(const uint8_t* p, int stride) {
    const __m128i r01 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(p + 0 * stride)),
                                           _mm_loadl_epi64((const __m128i*)(p + 1 * stride)));
    const __m128i r23 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(p + 2 * stride)),
                                           _mm_loadl_epi64((const __m128i*)(p + 3 * stride)));
    const __m128i r45 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(p + 4 * stride)),
                                           _mm_loadl_epi64((const __m128i*)(p + 5 * stride)));
    const __m128i r67 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(p + 6 * stride)),
                                           _mm_loadl_epi64((const __m128i*)(p + 7 * stride)));
    const __m256i lo  = _mm256_inserti128_si256(_mm256_castsi128_si256(r01), r23, 1);
    const __m256i hi  = _mm256_inserti128_si256(_mm256_castsi128_si256(r45), r67, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static INLINE __m256i load_4x8_u8_256(const uint8_t* p, int stride) {
    const __m128i r01 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(p + 0 * stride)),
                                           _mm_loadl_epi64((const __m128i*)(p + 1 * stride)));
    const __m128i r23 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(p + 2 * stride)),
                                           _mm_loadl_epi64((const __m128i*)(p + 3 * stride)));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(r01), r23, 1);
}

static INLINE uint64_t sq_diff_64b_512(const __m512i a, const __m512i b) {
    const __m512i lo = _mm512_sub_epi16(_mm512_unpacklo_epi8(a, _mm512_setzero_si512()),
                                        _mm512_unpacklo_epi8(b, _mm512_setzero_si512()));
    const __m512i hi = _mm512_sub_epi16(_mm512_unpackhi_epi8(a, _mm512_setzero_si512()),
                                        _mm512_unpackhi_epi8(b, _mm512_setzero_si512()));
    const __m512i d  = _mm512_add_epi32(_mm512_madd_epi16(lo, lo), _mm512_madd_epi16(hi, hi));
    return (uint64_t)(uint32_t)_mm512_reduce_add_epi32(d);
}

uint64_t svt_aom_compute_cdef_dist_8bit_avx512(const uint8_t* dst8, int32_t dstride, const uint8_t* src8,
                                               const CdefList* dlist, int32_t cdef_count, BlockSize bsize,
                                               int32_t coeff_shift, uint8_t subsampling_factor) {
    uint64_t sum = 0;
    if (bsize == BLOCK_8X8 && subsampling_factor == 1) {
        __m512i mse32 = _mm512_setzero_si512();
        __m512i mse64 = _mm512_setzero_si512();
        const __m512i z = _mm512_setzero_si512();
        for (int32_t bi = 0; bi < cdef_count; bi++) {
            const int32_t by = dlist[bi].by;
            const int32_t bx = dlist[bi].bx;
            const __m512i s  = _mm512_loadu_si512((const __m512i*)src8);
            const __m512i d  = load_8x8_u8_512(dst8 + 8 * by * dstride + 8 * bx, dstride);
            const __m512i lo = _mm512_sub_epi16(_mm512_unpacklo_epi8(s, z), _mm512_unpacklo_epi8(d, z));
            const __m512i hi = _mm512_sub_epi16(_mm512_unpackhi_epi8(s, z), _mm512_unpackhi_epi8(d, z));
            mse32            = _mm512_add_epi32(mse32, _mm512_add_epi32(_mm512_madd_epi16(lo, lo), _mm512_madd_epi16(hi, hi)));
            if ((bi & 15) == 15) {
                mse64 = _mm512_add_epi64(mse64, _mm512_add_epi64(_mm512_cvtepu32_epi64(_mm512_castsi512_si256(mse32)),
                                                                 _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(mse32, 1))));
                mse32 = z;
            }
            src8 += 64;
        }
        mse64 = _mm512_add_epi64(mse64, _mm512_add_epi64(_mm512_cvtepu32_epi64(_mm512_castsi512_si256(mse32)),
                                                         _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(mse32, 1))));
        sum   = (uint64_t)_mm512_reduce_add_epi64(mse64);
        return sum >> (2 * coeff_shift);
    }
    if (bsize == BLOCK_8X8 && subsampling_factor == 2) {
        const __m512i z     = _mm512_setzero_si512();
        __m512i       mse32 = z;
        for (int32_t bi = 0; bi < cdef_count; bi++) {
            const int32_t by = dlist[bi].by;
            const int32_t bx = dlist[bi].bx;
            const __m512i s  = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)src8));
            const __m512i d  = _mm512_cvtepu8_epi16(load_4x8_u8_256(dst8 + 8 * by * dstride + 8 * bx, dstride * 2));
            const __m512i df = _mm512_sub_epi16(s, d);
            mse32            = _mm512_add_epi32(mse32, _mm512_madd_epi16(df, df));
            src8 += 32;
        }
        sum = (uint64_t)_mm512_reduce_add_epi64(_mm512_add_epi64(
            _mm512_cvtepu32_epi64(_mm512_castsi512_si256(mse32)),
            _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(mse32, 1))));
        return sum >> (2 * coeff_shift);
    }
    (void)sq_diff_64b_512;
    return svt_aom_compute_cdef_dist_8bit_avx2(dst8, dstride, src8, dlist, cdef_count, bsize, coeff_shift,
                                               subsampling_factor);
}

#if CONFIG_ENABLE_HIGH_BIT_DEPTH
static INLINE __m512i load_4x8_u16_avx512(const uint16_t* p0, const uint16_t* p1, const uint16_t* p2,
                                          const uint16_t* p3) {
    __m512i v = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)p0));
    v         = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*)p1), 1);
    v         = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*)p2), 2);
    v         = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*)p3), 3);
    return v;
}

uint64_t svt_aom_compute_cdef_dist_16bit_avx512(const uint16_t* dst, int32_t dstride, const uint16_t* src,
                                                const CdefList* dlist, int32_t cdef_count, BlockSize bsize,
                                                int32_t coeff_shift, uint8_t subsampling_factor) {
    if (bsize == BLOCK_8X8) {
        const __m512i zero  = _mm512_setzero_si512();
        __m512i       mse64 = zero;
        if (subsampling_factor == 1) {
            for (int32_t bi = 0; bi < cdef_count; ++bi) {
                const uint16_t* d = dst + 8 * dlist[bi].by * dstride + 8 * dlist[bi].bx;
                const __m512i   s0 = load_4x8_u16_avx512(src + 0, src + 8, src + 16, src + 24);
                const __m512i   d0 = load_4x8_u16_avx512(d + 0 * dstride, d + 1 * dstride, d + 2 * dstride, d + 3 * dstride);
                const __m512i   s1 = load_4x8_u16_avx512(src + 32, src + 40, src + 48, src + 56);
                const __m512i   d1 = load_4x8_u16_avx512(d + 4 * dstride, d + 5 * dstride, d + 6 * dstride, d + 7 * dstride);
                const __m512i   f0 = _mm512_sub_epi16(d0, s0);
                const __m512i   f1 = _mm512_sub_epi16(d1, s1);
                const __m512i   m  = _mm512_add_epi32(_mm512_madd_epi16(f0, f0), _mm512_madd_epi16(f1, f1));
                mse64 = _mm512_add_epi64(mse64, _mm512_add_epi64(_mm512_unpacklo_epi32(m, zero), _mm512_unpackhi_epi32(m, zero)));
                src += 64;
            }
        } else {
            for (int32_t bi = 0; bi < cdef_count; ++bi) {
                const uint16_t* d = dst + 8 * dlist[bi].by * dstride + 8 * dlist[bi].bx;
                const __m512i   s = load_4x8_u16_avx512(src + 0, src + 16, src + 32, src + 48);
                const __m512i   dv = load_4x8_u16_avx512(d + 0 * dstride, d + 2 * dstride, d + 4 * dstride, d + 6 * dstride);
                const __m512i   df = _mm512_sub_epi16(dv, s);
                const __m512i   m  = _mm512_madd_epi16(df, df);
                mse64 = _mm512_add_epi64(mse64, _mm512_add_epi64(_mm512_unpacklo_epi32(m, zero), _mm512_unpackhi_epi32(m, zero)));
                src += 64;
            }
        }
        return (uint64_t)_mm512_reduce_add_epi64(mse64) >> (2 * coeff_shift);
    }
    if (bsize == BLOCK_8X4 && subsampling_factor == 1) {
        const __m512i zero  = _mm512_setzero_si512();
        __m512i       mse64 = zero;
        for (int32_t bi = 0; bi < cdef_count; ++bi) {
            const uint16_t* d  = dst + 4 * dlist[bi].by * dstride + 8 * dlist[bi].bx;
            const __m512i   s  = load_4x8_u16_avx512(src + 0, src + 8, src + 16, src + 24);
            const __m512i   dv = load_4x8_u16_avx512(d + 0 * dstride, d + 1 * dstride, d + 2 * dstride, d + 3 * dstride);
            const __m512i   df = _mm512_sub_epi16(dv, s);
            const __m512i   m  = _mm512_madd_epi16(df, df);
            mse64 = _mm512_add_epi64(mse64, _mm512_add_epi64(_mm512_unpacklo_epi32(m, zero), _mm512_unpackhi_epi32(m, zero)));
            src += 32;
        }
        return (uint64_t)_mm512_reduce_add_epi64(mse64) >> (2 * coeff_shift);
    }
    return svt_aom_compute_cdef_dist_16bit_avx2(dst, dstride, src, dlist, cdef_count, bsize, coeff_shift,
                                                subsampling_factor);
}
#endif // CONFIG_ENABLE_HIGH_BIT_DEPTH

#endif // EN_AVX512_SUPPORT
