/*
 * Copyright (c) 2026, Alliance for Open Media / SVT-AV1 Hybrid Project. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0.
 */

#include "definitions.h"

#if EN_AVX512_SUPPORT

#include <assert.h>
#include <immintrin.h>
#include "aom_dsp_rtcd.h"

// Native AVX-512BW kernels for the low-bitdepth quantizers (bit-exact with C/AVX2).
// - svt_av1_quantize_fp{,_32x32,_64x64}_avx512: 32 int16 coeffs/iter (2x AVX2 width),
//   with a zero-transition 256-bit path for TX_4X4 (n_coeffs == 16) and odd-16 tails.
// - svt_aom_quantize_b_avx512: first 16 coeffs on 16-wide int32 AVX-512 (finishing
//   TX_4X4 in 1 iteration), bulk log_scale==0 on 32-wide int16 AVX-512, and
//   log_scale>0 on 16-wide int32 AVX-512 (2x AVX2 width).
//
// Packing trick: _mm512_packs_epi32(x0, x1) leaves each 128-bit lane i with
// low 4x16 = x0[lane i] and high 4x16 = x1[lane i]. Keeping c/q/dq in that order
// lets store_quan_512() widen directly via unpacklo/unpackhi (zero cross-lane
// permutes on c, q, or dq). Lane 0 is still DC. Only iscan is permuted by
// {0, 4, 1, 5, 2, 6, 3, 7}, and only inside the nonzero-dq branch.

static INLINE __m512i mm512_sign_epi16(__m512i q, __m512i c) {
    const __m512i   zero = _mm512_setzero_si512();
    const __mmask32 nz   = _mm512_test_epi16_mask(c, c);
    const __mmask32 neg  = _mm512_movepi16_mask(c);
    q                    = _mm512_maskz_mov_epi16(nz, q);
    return _mm512_mask_sub_epi16(q, neg, zero, q);
}

static INLINE __m256i mm256_sign_epi16_evex(__m256i q, __m256i c) {
    return _mm256_sign_epi16(q, c);
}

static INLINE __m512i mm512_sign_epi32_mask(__m512i q, __m512i c, __mmask16 keep) {
    const __m512i   zero = _mm512_setzero_si512();
    const __mmask16 nz   = _mm512_mask_test_epi32_mask(keep, c, c);
    const __mmask16 neg  = _mm512_movepi32_mask(c);
    q                    = _mm512_maskz_mov_epi32(nz, q);
    return _mm512_mask_sub_epi32(q, neg, zero, q);
}

static INLINE __m512i read_coeff_32_packed(const TranLow* coeff) {
    const __m512i x0 = _mm512_loadu_si512((const __m512i*)coeff);
    const __m512i x1 = _mm512_loadu_si512((const __m512i*)(coeff + 16));
    return _mm512_packs_epi32(x0, x1);
}

static INLINE void store_quan_32_packed(__m512i q, TranLow* addr) {
    const __m512i sign_bits = _mm512_srai_epi16(q, 15);
    const __m512i y0        = _mm512_unpacklo_epi16(q, sign_bits);
    const __m512i y1        = _mm512_unpackhi_epi16(q, sign_bits);
    _mm512_storeu_si512((__m512i*)addr, y0);
    _mm512_storeu_si512((__m512i*)(addr + 16), y1);
}

static INLINE void write_zero_32(TranLow* addr) {
    const __m512i zero = _mm512_setzero_si512();
    _mm512_storeu_si512((__m512i*)addr, zero);
    _mm512_storeu_si512((__m512i*)(addr + 16), zero);
}

static INLINE __m256i read_coeff_16(const TranLow* coeff) {
    const __m256i x0 = _mm256_loadu_si256((const __m256i*)coeff);
    const __m256i x1 = _mm256_loadu_si256((const __m256i*)(coeff + 8));
    return _mm256_permute4x64_epi64(_mm256_packs_epi32(x0, x1), 0xD8);
}

static INLINE void store_quan_16(__m256i q, TranLow* addr) {
    const __m256i x0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q));
    const __m256i x1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q, 1));
    _mm256_storeu_si256((__m256i*)addr, x0);
    _mm256_storeu_si256((__m256i*)(addr + 8), x1);
}

static INLINE void write_zero_16(TranLow* addr) {
    const __m256i zero = _mm256_setzero_si256();
    _mm256_storeu_si256((__m256i*)addr, zero);
    _mm256_storeu_si256((__m256i*)(addr + 8), zero);
}

static INLINE uint16_t quant_gather_eob_512(__m512i eob) {
    const __m256i eob_lo = _mm512_castsi512_si256(eob);
    const __m256i eob_hi = _mm512_extracti64x4_epi64(eob, 1);
    const __m256i e256   = _mm256_max_epi16(eob_lo, eob_hi);
    __m128i       eob_s  = _mm_max_epi16(_mm256_castsi256_si128(e256), _mm256_extracti128_si256(e256, 1));
    eob_s                = _mm_subs_epu16(_mm_set1_epi16(INT16_MAX), eob_s);
    eob_s                = _mm_minpos_epu16(eob_s);
    return (uint16_t)(INT16_MAX - _mm_extract_epi16(eob_s, 0));
}

static INLINE uint16_t quant_gather_eob_256(__m256i eob) {
    __m128i eob_s = _mm_max_epi16(_mm256_castsi256_si128(eob), _mm256_extracti128_si256(eob, 1));
    eob_s         = _mm_subs_epu16(_mm_set1_epi16(INT16_MAX), eob_s);
    eob_s         = _mm_minpos_epu16(eob_s);
    return (uint16_t)(INT16_MAX - _mm_extract_epi16(eob_s, 0));
}

static INLINE void init_qp_fp_512(const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* dequant_ptr,
                                  int log_scale, __m512i* thr, __m512i* qp) {
    __m128i round   = _mm_loadu_si128((const __m128i*)round_ptr);
    __m128i quant   = _mm_loadu_si128((const __m128i*)quant_ptr);
    __m128i dequant = _mm_loadu_si128((const __m128i*)dequant_ptr);

    if (log_scale > 0) {
        const __m128i rnd = _mm_set1_epi16((int16_t)(1 << (log_scale - 1)));
        round             = _mm_srai_epi16(_mm_add_epi16(round, rnd), log_scale);
    }
    if (log_scale == 1) {
        quant = _mm_slli_epi16(quant, 1);
    }

    const int16_t r_dc = (int16_t)_mm_extract_epi16(round, 0);
    const int16_t r_ac = (int16_t)_mm_extract_epi16(round, 1);
    const int16_t q_dc = (int16_t)_mm_extract_epi16(quant, 0);
    const int16_t q_ac = (int16_t)_mm_extract_epi16(quant, 1);
    const int16_t d_dc = (int16_t)_mm_extract_epi16(dequant, 0);
    const int16_t d_ac = (int16_t)_mm_extract_epi16(dequant, 1);

    qp[0] = _mm512_mask_set1_epi16(_mm512_set1_epi16(r_ac), 1, r_dc);
    qp[1] = _mm512_mask_set1_epi16(_mm512_set1_epi16(q_ac), 1, q_dc);
    qp[2] = _mm512_mask_set1_epi16(_mm512_set1_epi16(d_ac), 1, d_dc);
    *thr  = _mm512_sub_epi16(_mm512_srai_epi16(qp[2], 1 + log_scale), _mm512_set1_epi16(1));
}

static INLINE void update_qp_fp_512(int log_scale, __m512i* thr, __m512i* qp) {
    qp[0] = _mm512_set1_epi16((int16_t)_mm_extract_epi16(_mm512_castsi512_si128(qp[0]), 1));
    qp[1] = _mm512_set1_epi16((int16_t)_mm_extract_epi16(_mm512_castsi512_si128(qp[1]), 1));
    qp[2] = _mm512_set1_epi16((int16_t)_mm_extract_epi16(_mm512_castsi512_si128(qp[2]), 1));
    *thr  = _mm512_sub_epi16(_mm512_srai_epi16(qp[2], 1 + log_scale), _mm512_set1_epi16(1));
}

static INLINE void update_eob_32_packed(__m512i dq, const int16_t* iscan_ptr, __m512i iscan_perm, __m512i* eob) {
    const __mmask32 nz_dq = _mm512_test_epi16_mask(dq, dq);
    if (nz_dq) {
        const __m512i iscan = _mm512_permutexvar_epi64(iscan_perm, _mm512_loadu_si512((const __m512i*)iscan_ptr));
        const __m512i cur   = _mm512_maskz_add_epi16(nz_dq, iscan, _mm512_set1_epi16(1));
        *eob                = _mm512_max_epi16(*eob, cur);
    }
}

static INLINE void update_eob_16(__m256i dq, const int16_t* iscan_ptr, __m256i* eob) {
    const __mmask16 nz_dq = _mm256_test_epi16_mask(dq, dq);
    if (nz_dq) {
        const __m256i iscan = _mm256_loadu_si256((const __m256i*)iscan_ptr);
        const __m256i cur   = _mm256_maskz_add_epi16(nz_dq, iscan, _mm256_set1_epi16(1));
        *eob                = _mm256_max_epi16(*eob, cur);
    }
}

static INLINE void quantize_fp_32(__m512i thr, const __m512i* qp, __m512i c, const int16_t* iscan_ptr,
                                  __m512i iscan_perm, TranLow* qcoeff, TranLow* dqcoeff, __m512i* eob) {
    const __m512i   abs_coeff = _mm512_abs_epi16(c);
    const __mmask32 nzmask    = _mm512_cmpgt_epi16_mask(abs_coeff, thr);
    if (nzmask) {
        __m512i       q  = _mm512_adds_epi16(abs_coeff, qp[0]);
        q                = _mm512_mulhi_epi16(q, qp[1]);
        q                = mm512_sign_epi16(q, c);
        const __m512i dq = _mm512_mullo_epi16(q, qp[2]);
        store_quan_32_packed(q, qcoeff);
        store_quan_32_packed(dq, dqcoeff);
        update_eob_32_packed(dq, iscan_ptr, iscan_perm, eob);
    } else {
        write_zero_32(qcoeff);
        write_zero_32(dqcoeff);
    }
}

static INLINE void quantize_fp_16(__m256i thr, const __m256i* qp, __m256i c, const int16_t* iscan_ptr,
                                  TranLow* qcoeff, TranLow* dqcoeff, __m256i* eob) {
    const __m256i   abs_coeff = _mm256_abs_epi16(c);
    const __mmask16 nzmask    = _mm256_cmpgt_epi16_mask(abs_coeff, thr);
    if (nzmask) {
        __m256i       q  = _mm256_adds_epi16(abs_coeff, qp[0]);
        q                = _mm256_mulhi_epi16(q, qp[1]);
        q                = mm256_sign_epi16_evex(q, c);
        const __m256i dq = _mm256_mullo_epi16(q, qp[2]);
        store_quan_16(q, qcoeff);
        store_quan_16(dq, dqcoeff);
        update_eob_16(dq, iscan_ptr, eob);
    } else {
        write_zero_16(qcoeff);
        write_zero_16(dqcoeff);
    }
}

void svt_av1_quantize_fp_avx512(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr,
                                uint16_t* eob_ptr, const int16_t* scan_ptr, const int16_t* iscan_ptr) {
    (void)scan_ptr;
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    assert(n_coeffs > 0 && n_coeffs % 16 == 0);

    __m512i qp[3], thr;
    init_qp_fp_512(round_ptr, quant_ptr, dequant_ptr, 0, &thr, qp);

    if (n_coeffs < 32) {
        const __m256i qp256[3] = {
            _mm512_castsi512_si256(qp[0]),
            _mm512_castsi512_si256(qp[1]),
            _mm512_castsi512_si256(qp[2]),
        };
        __m256i eob256 = _mm256_setzero_si256();
        quantize_fp_16(_mm512_castsi512_si256(thr),
                       qp256,
                       read_coeff_16(coeff_ptr),
                       iscan_ptr,
                       qcoeff_ptr,
                       dqcoeff_ptr,
                       &eob256);
        *eob_ptr = quant_gather_eob_256(eob256);
        return;
    }

    const __m512i iscan_perm = _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7);
    __m512i       eob        = _mm512_setzero_si512();

    quantize_fp_32(thr, qp, read_coeff_32_packed(coeff_ptr), iscan_ptr, iscan_perm, qcoeff_ptr, dqcoeff_ptr, &eob);
    coeff_ptr += 32;
    qcoeff_ptr += 32;
    dqcoeff_ptr += 32;
    iscan_ptr += 32;
    n_coeffs -= 32;

    if (n_coeffs > 0) {
        update_qp_fp_512(0, &thr, qp);
        while (n_coeffs >= 32) {
            quantize_fp_32(
                thr, qp, read_coeff_32_packed(coeff_ptr), iscan_ptr, iscan_perm, qcoeff_ptr, dqcoeff_ptr, &eob);
            coeff_ptr += 32;
            qcoeff_ptr += 32;
            dqcoeff_ptr += 32;
            iscan_ptr += 32;
            n_coeffs -= 32;
        }
        if (n_coeffs > 0) {
            const __m256i qp256[3] = {
                _mm512_castsi512_si256(qp[0]),
                _mm512_castsi512_si256(qp[1]),
                _mm512_castsi512_si256(qp[2]),
            };
            __m256i eob256 = _mm256_setzero_si256();
            quantize_fp_16(_mm512_castsi512_si256(thr),
                           qp256,
                           read_coeff_16(coeff_ptr),
                           iscan_ptr,
                           qcoeff_ptr,
                           dqcoeff_ptr,
                           &eob256);
            const __m256i eob_lo = _mm256_max_epi16(_mm512_castsi512_si256(eob), eob256);
            eob                  = _mm512_inserti64x4(eob, eob_lo, 0);
        }
    }
    *eob_ptr = quant_gather_eob_512(eob);
}

static INLINE void quantize_fp_32x32_32(__m512i thr, const __m512i* qp, __m512i c, const int16_t* iscan_ptr,
                                        __m512i iscan_perm, TranLow* qcoeff, TranLow* dqcoeff, __m512i* eob) {
    const __m512i   abs_coeff = _mm512_abs_epi16(c);
    const __mmask32 nzmask    = _mm512_cmpgt_epi16_mask(abs_coeff, thr);
    if (nzmask) {
        __m512i q  = _mm512_adds_epi16(abs_coeff, qp[0]);
        q          = _mm512_mulhi_epu16(q, qp[1]);
        __m512i dq = _mm512_srli_epi16(_mm512_mullo_epi16(q, qp[2]), 1);
        q          = mm512_sign_epi16(q, c);
        dq         = mm512_sign_epi16(dq, c);
        store_quan_32_packed(q, qcoeff);
        store_quan_32_packed(dq, dqcoeff);
        update_eob_32_packed(dq, iscan_ptr, iscan_perm, eob);
    } else {
        write_zero_32(qcoeff);
        write_zero_32(dqcoeff);
    }
}

static INLINE void quantize_fp_32x32_16(__m256i thr, const __m256i* qp, __m256i c, const int16_t* iscan_ptr,
                                        TranLow* qcoeff, TranLow* dqcoeff, __m256i* eob) {
    const __m256i   abs_coeff = _mm256_abs_epi16(c);
    const __mmask16 nzmask    = _mm256_cmpgt_epi16_mask(abs_coeff, thr);
    if (nzmask) {
        __m256i q  = _mm256_adds_epi16(abs_coeff, qp[0]);
        q          = _mm256_mulhi_epu16(q, qp[1]);
        __m256i dq = _mm256_srli_epi16(_mm256_mullo_epi16(q, qp[2]), 1);
        q          = mm256_sign_epi16_evex(q, c);
        dq         = mm256_sign_epi16_evex(dq, c);
        store_quan_16(q, qcoeff);
        store_quan_16(dq, dqcoeff);
        update_eob_16(dq, iscan_ptr, eob);
    } else {
        write_zero_16(qcoeff);
        write_zero_16(dqcoeff);
    }
}

void svt_av1_quantize_fp_32x32_avx512(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                      const int16_t* round_ptr, const int16_t* quant_ptr,
                                      const int16_t* quant_shift_ptr, TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr,
                                      const int16_t* dequant_ptr, uint16_t* eob_ptr, const int16_t* scan_ptr,
                                      const int16_t* iscan_ptr) {
    (void)scan_ptr;
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    assert(n_coeffs > 0 && n_coeffs % 16 == 0);

    __m512i qp[3], thr;
    init_qp_fp_512(round_ptr, quant_ptr, dequant_ptr, 1, &thr, qp);

    if (n_coeffs < 32) {
        const __m256i qp256[3] = {
            _mm512_castsi512_si256(qp[0]),
            _mm512_castsi512_si256(qp[1]),
            _mm512_castsi512_si256(qp[2]),
        };
        __m256i eob256 = _mm256_setzero_si256();
        quantize_fp_32x32_16(_mm512_castsi512_si256(thr),
                             qp256,
                             read_coeff_16(coeff_ptr),
                             iscan_ptr,
                             qcoeff_ptr,
                             dqcoeff_ptr,
                             &eob256);
        *eob_ptr = quant_gather_eob_256(eob256);
        return;
    }

    const __m512i iscan_perm = _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7);
    __m512i       eob        = _mm512_setzero_si512();

    quantize_fp_32x32_32(
        thr, qp, read_coeff_32_packed(coeff_ptr), iscan_ptr, iscan_perm, qcoeff_ptr, dqcoeff_ptr, &eob);
    coeff_ptr += 32;
    qcoeff_ptr += 32;
    dqcoeff_ptr += 32;
    iscan_ptr += 32;
    n_coeffs -= 32;

    if (n_coeffs > 0) {
        update_qp_fp_512(1, &thr, qp);
        while (n_coeffs >= 32) {
            quantize_fp_32x32_32(
                thr, qp, read_coeff_32_packed(coeff_ptr), iscan_ptr, iscan_perm, qcoeff_ptr, dqcoeff_ptr, &eob);
            coeff_ptr += 32;
            qcoeff_ptr += 32;
            dqcoeff_ptr += 32;
            iscan_ptr += 32;
            n_coeffs -= 32;
        }
        if (n_coeffs > 0) {
            const __m256i qp256[3] = {
                _mm512_castsi512_si256(qp[0]),
                _mm512_castsi512_si256(qp[1]),
                _mm512_castsi512_si256(qp[2]),
            };
            __m256i eob256 = _mm256_setzero_si256();
            quantize_fp_32x32_16(_mm512_castsi512_si256(thr),
                                 qp256,
                                 read_coeff_16(coeff_ptr),
                                 iscan_ptr,
                                 qcoeff_ptr,
                                 dqcoeff_ptr,
                                 &eob256);
            const __m256i eob_lo = _mm256_max_epi16(_mm512_castsi512_si256(eob), eob256);
            eob                  = _mm512_inserti64x4(eob, eob_lo, 0);
        }
    }
    *eob_ptr = quant_gather_eob_512(eob);
}

static INLINE void quantize_fp_64x64_32(__m512i thr, const __m512i* qp, __m512i c, const int16_t* iscan_ptr,
                                        __m512i iscan_perm, TranLow* qcoeff, TranLow* dqcoeff, __m512i* eob) {
    const __m512i   abs_coeff = _mm512_abs_epi16(c);
    const __mmask32 nzmask    = _mm512_cmpgt_epi16_mask(abs_coeff, thr);
    if (nzmask) {
        __m512i       q   = _mm512_adds_epi16(abs_coeff, qp[0]);
        const __m512i qh  = _mm512_slli_epi16(_mm512_mulhi_epi16(q, qp[1]), 2);
        const __m512i ql  = _mm512_srli_epi16(_mm512_mullo_epi16(q, qp[1]), 14);
        q                 = _mm512_or_si512(qh, ql);
        const __m512i dqh = _mm512_slli_epi16(_mm512_mulhi_epi16(q, qp[2]), 14);
        const __m512i dql = _mm512_srli_epi16(_mm512_mullo_epi16(q, qp[2]), 2);
        __m512i       dq  = _mm512_or_si512(dqh, dql);
        q                 = mm512_sign_epi16(q, c);
        dq                = mm512_sign_epi16(dq, c);
        store_quan_32_packed(q, qcoeff);
        store_quan_32_packed(dq, dqcoeff);
        update_eob_32_packed(dq, iscan_ptr, iscan_perm, eob);
    } else {
        write_zero_32(qcoeff);
        write_zero_32(dqcoeff);
    }
}

static INLINE void quantize_fp_64x64_16(__m256i thr, const __m256i* qp, __m256i c, const int16_t* iscan_ptr,
                                        TranLow* qcoeff, TranLow* dqcoeff, __m256i* eob) {
    const __m256i   abs_coeff = _mm256_abs_epi16(c);
    const __mmask16 nzmask    = _mm256_cmpgt_epi16_mask(abs_coeff, thr);
    if (nzmask) {
        __m256i       q   = _mm256_adds_epi16(abs_coeff, qp[0]);
        const __m256i qh  = _mm256_slli_epi16(_mm256_mulhi_epi16(q, qp[1]), 2);
        const __m256i ql  = _mm256_srli_epi16(_mm256_mullo_epi16(q, qp[1]), 14);
        q                 = _mm256_or_si256(qh, ql);
        const __m256i dqh = _mm256_slli_epi16(_mm256_mulhi_epi16(q, qp[2]), 14);
        const __m256i dql = _mm256_srli_epi16(_mm256_mullo_epi16(q, qp[2]), 2);
        __m256i       dq  = _mm256_or_si256(dqh, dql);
        q                 = mm256_sign_epi16_evex(q, c);
        dq                = mm256_sign_epi16_evex(dq, c);
        store_quan_16(q, qcoeff);
        store_quan_16(dq, dqcoeff);
        update_eob_16(dq, iscan_ptr, eob);
    } else {
        write_zero_16(qcoeff);
        write_zero_16(dqcoeff);
    }
}

void svt_av1_quantize_fp_64x64_avx512(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                      const int16_t* round_ptr, const int16_t* quant_ptr,
                                      const int16_t* quant_shift_ptr, TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr,
                                      const int16_t* dequant_ptr, uint16_t* eob_ptr, const int16_t* scan_ptr,
                                      const int16_t* iscan_ptr) {
    (void)scan_ptr;
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    assert(n_coeffs > 0 && n_coeffs % 16 == 0);

    __m512i qp[3], thr;
    init_qp_fp_512(round_ptr, quant_ptr, dequant_ptr, 2, &thr, qp);

    if (n_coeffs < 32) {
        const __m256i qp256[3] = {
            _mm512_castsi512_si256(qp[0]),
            _mm512_castsi512_si256(qp[1]),
            _mm512_castsi512_si256(qp[2]),
        };
        __m256i eob256 = _mm256_setzero_si256();
        quantize_fp_64x64_16(_mm512_castsi512_si256(thr),
                             qp256,
                             read_coeff_16(coeff_ptr),
                             iscan_ptr,
                             qcoeff_ptr,
                             dqcoeff_ptr,
                             &eob256);
        *eob_ptr = quant_gather_eob_256(eob256);
        return;
    }

    const __m512i iscan_perm = _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7);
    __m512i       eob        = _mm512_setzero_si512();

    quantize_fp_64x64_32(
        thr, qp, read_coeff_32_packed(coeff_ptr), iscan_ptr, iscan_perm, qcoeff_ptr, dqcoeff_ptr, &eob);
    coeff_ptr += 32;
    qcoeff_ptr += 32;
    dqcoeff_ptr += 32;
    iscan_ptr += 32;
    n_coeffs -= 32;

    if (n_coeffs > 0) {
        update_qp_fp_512(2, &thr, qp);
        while (n_coeffs >= 32) {
            quantize_fp_64x64_32(
                thr, qp, read_coeff_32_packed(coeff_ptr), iscan_ptr, iscan_perm, qcoeff_ptr, dqcoeff_ptr, &eob);
            coeff_ptr += 32;
            qcoeff_ptr += 32;
            dqcoeff_ptr += 32;
            iscan_ptr += 32;
            n_coeffs -= 32;
        }
        if (n_coeffs > 0) {
            const __m256i qp256[3] = {
                _mm512_castsi512_si256(qp[0]),
                _mm512_castsi512_si256(qp[1]),
                _mm512_castsi512_si256(qp[2]),
            };
            __m256i eob256 = _mm256_setzero_si256();
            quantize_fp_64x64_16(_mm512_castsi512_si256(thr),
                                 qp256,
                                 read_coeff_16(coeff_ptr),
                                 iscan_ptr,
                                 qcoeff_ptr,
                                 dqcoeff_ptr,
                                 &eob256);
            const __m256i eob_lo = _mm256_max_epi16(_mm512_castsi512_si256(eob), eob256);
            eob                  = _mm512_inserti64x4(eob, eob_lo, 0);
        }
    }
    *eob_ptr = quant_gather_eob_512(eob);
}

static INLINE void init_qb_qp32_512(const int16_t* zbin_ptr, const int16_t* round_ptr, const int16_t* quant_ptr,
                                    const int16_t* dequant_ptr, const int16_t* quant_shift_ptr, __m512i* qp,
                                    const int add_shift) {
    __m128i       zbin    = _mm_loadu_si128((const __m128i*)zbin_ptr);
    __m128i       round   = _mm_loadu_si128((const __m128i*)round_ptr);
    const __m128i quant   = _mm_loadu_si128((const __m128i*)quant_ptr);
    const __m128i dequant = _mm_loadu_si128((const __m128i*)dequant_ptr);

    if (add_shift) {
        const __m128i add = _mm_set1_epi16((int16_t)add_shift);
        zbin              = _mm_srli_epi16(_mm_add_epi16(zbin, add), add_shift);
        round             = _mm_srli_epi16(_mm_add_epi16(round, add), add_shift);
    }

    const int32_t sh_dc = 16 - add_shift - (int32_t)svt_ctz((unsigned)(uint16_t)quant_shift_ptr[0]);
    const int32_t sh_ac = 16 - add_shift - (int32_t)svt_ctz((unsigned)(uint16_t)quant_shift_ptr[1]);

    qp[0] = _mm512_mask_set1_epi32(_mm512_set1_epi32((int16_t)_mm_extract_epi16(zbin, 1)),
                                   1,
                                   (int16_t)_mm_extract_epi16(zbin, 0));
    qp[1] = _mm512_mask_set1_epi32(_mm512_set1_epi32((int16_t)_mm_extract_epi16(round, 1)),
                                   1,
                                   (int16_t)_mm_extract_epi16(round, 0));
    qp[2] = _mm512_mask_set1_epi32(_mm512_set1_epi32((int16_t)_mm_extract_epi16(quant, 1)),
                                   1,
                                   (int16_t)_mm_extract_epi16(quant, 0));
    qp[3] = _mm512_mask_set1_epi32(_mm512_set1_epi32((int16_t)_mm_extract_epi16(dequant, 1)),
                                   1,
                                   (int16_t)_mm_extract_epi16(dequant, 0));
    qp[4] = _mm512_mask_set1_epi32(_mm512_set1_epi32(sh_ac), 1, sh_dc);
}

static INLINE void update_qb_qp32_512(__m512i* qp) {
    for (int i = 0; i < 5; ++i) {
        qp[i] = _mm512_permutexvar_epi32(_mm512_set1_epi32(1), qp[i]);
    }
}

static INLINE void quantize_b_16_epi32(const __m512i* qp, __m512i c, const int16_t* iscan_ptr, TranLow* qcoeff,
                                       TranLow* dqcoeff, __m512i* eob32, __m512i min, __m512i max, int shift_dq) {
    const __m512i   zero = _mm512_setzero_si512();
    const __m512i   abs  = _mm512_abs_epi32(c);
    const __mmask16 keep = _mm512_cmpge_epi32_mask(abs, qp[0]);

    if (EB_LIKELY(keep)) {
        __m512i q = _mm512_add_epi32(abs, qp[1]);
        q         = _mm512_max_epi32(_mm512_min_epi32(q, max), min);

        const __m512i tmp = _mm512_srai_epi32(_mm512_mullo_epi32(q, qp[2]), 16);
        q                 = _mm512_add_epi32(tmp, q);
        q                 = _mm512_srlv_epi32(q, qp[4]);

        __m512i dq = _mm512_srli_epi32(_mm512_mullo_epi32(q, qp[3]), shift_dq);
        q          = mm512_sign_epi32_mask(q, c, keep);
        dq         = mm512_sign_epi32_mask(dq, c, keep);

        _mm512_storeu_si512((__m512i*)qcoeff, q);
        _mm512_storeu_si512((__m512i*)dqcoeff, dq);

        const __mmask16 nz_dq = _mm512_test_epi32_mask(dq, dq);
        if (nz_dq) {
            const __m512i iscan = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)iscan_ptr));
            const __m512i cur   = _mm512_maskz_add_epi32(nz_dq, iscan, _mm512_set1_epi32(1));
            *eob32              = _mm512_max_epi32(*eob32, cur);
        }
    } else {
        _mm512_storeu_si512((__m512i*)qcoeff, zero);
        _mm512_storeu_si512((__m512i*)dqcoeff, zero);
    }
}

static INLINE void quantize_b_32_packed(const __m512i* qs16, __m128i shift16, __m512i cpk, const int16_t* iscan_ptr,
                                        __m512i iscan_perm, TranLow* qcoeff, TranLow* dqcoeff, __m512i* eob16) {
    const __m512i   abs  = _mm512_abs_epi16(cpk);
    const __mmask32 keep = _mm512_cmpge_epi16_mask(abs, qs16[0]);

    if (EB_LIKELY(keep)) {
        __m512i q  = _mm512_adds_epi16(abs, qs16[1]);
        q          = _mm512_add_epi16(q, _mm512_mulhi_epi16(q, qs16[2]));
        q          = _mm512_sra_epi16(q, shift16);
        q          = _mm512_maskz_mov_epi16(keep, q);
        __m512i dq = _mm512_mullo_epi16(q, qs16[3]);
        q          = mm512_sign_epi16(q, cpk);
        dq         = mm512_sign_epi16(dq, cpk);
        store_quan_32_packed(q, qcoeff);
        store_quan_32_packed(dq, dqcoeff);
        update_eob_32_packed(dq, iscan_ptr, iscan_perm, eob16);
    } else {
        write_zero_32(qcoeff);
        write_zero_32(dqcoeff);
    }
}

// 32-wide packed kernel for log_scale > 0 (32x32 / 64x64): uses full unsigned 16x16->32
// product (mullo + mulhi_epu16) before shifting right by log_scale so |q|*dequant never
// overflows int16, and skips 32 zero coeffs per branch.
static INLINE void quantize_b_32_packed_ls(const __m512i* qs16, __m128i shift16, __m128i ls16, __m128i inv_ls16,
                                           __m512i cpk, const int16_t* iscan_ptr, __m512i iscan_perm, TranLow* qcoeff,
                                           TranLow* dqcoeff, __m512i* eob16) {
    const __m512i   abs  = _mm512_abs_epi16(cpk);
    const __mmask32 keep = _mm512_cmpge_epi16_mask(abs, qs16[0]);

    if (EB_UNLIKELY(keep)) {
        __m512i q     = _mm512_adds_epi16(abs, qs16[1]);
        q             = _mm512_add_epi16(q, _mm512_mulhi_epi16(q, qs16[2]));
        q             = _mm512_sra_epi16(q, shift16);
        q             = _mm512_maskz_mov_epi16(keep, q);
        __m512i dq_lo = _mm512_mullo_epi16(q, qs16[3]);
        __m512i dq_hi = _mm512_mulhi_epu16(q, qs16[3]);
        __m512i dq    = _mm512_or_si512(_mm512_srl_epi16(dq_lo, ls16), _mm512_sll_epi16(dq_hi, inv_ls16));
        q             = mm512_sign_epi16(q, cpk);
        dq            = mm512_sign_epi16(dq, cpk);
        store_quan_32_packed(q, qcoeff);
        store_quan_32_packed(dq, dqcoeff);
        update_eob_32_packed(dq, iscan_ptr, iscan_perm, eob16);
    } else {
        write_zero_32(qcoeff);
        write_zero_32(dqcoeff);
    }
}

void svt_aom_quantize_b_avx512(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                               const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                               TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr, uint16_t* eob_ptr,
                               const int16_t* scan, const int16_t* iscan, const QmVal* qm_ptr, const QmVal* iqm_ptr,
                               const int32_t log_scale) {
    (void)qm_ptr;
    (void)iqm_ptr;
    (void)scan;
    assert(n_coeffs > 0 && n_coeffs % 16 == 0);
    assert(quant_shift_ptr[0] == (1 << svt_ctz((unsigned)(uint16_t)quant_shift_ptr[0])));
    assert(quant_shift_ptr[1] == (1 << svt_ctz((unsigned)(uint16_t)quant_shift_ptr[1])));

    __m512i qp[5];
    init_qb_qp32_512(zbin_ptr, round_ptr, quant_ptr, dequant_ptr, quant_shift_ptr, qp, log_scale);

    __m512i       eob32 = _mm512_setzero_si512();
    const __m512i min   = _mm512_set1_epi32(INT16_MIN);
    const __m512i max   = _mm512_set1_epi32(INT16_MAX);

    quantize_b_16_epi32(
        qp, _mm512_loadu_si512((const __m512i*)coeff_ptr), iscan, qcoeff_ptr, dqcoeff_ptr, &eob32, min, max, log_scale);
    coeff_ptr += 16;
    qcoeff_ptr += 16;
    dqcoeff_ptr += 16;
    iscan += 16;
    n_coeffs -= 16;

    uint16_t eob_out = 0;
    if (n_coeffs > 0) {
        update_qb_qp32_512(qp);
        if (n_coeffs >= 32) {
            const __m512i iscan_perm = _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7);
            __m512i       eob16      = _mm512_setzero_si512();
            if (log_scale == 0) {
                const __m512i qs16[4] = {
                    _mm512_set1_epi16(zbin_ptr[1]),
                    _mm512_set1_epi16(round_ptr[1]),
                    _mm512_set1_epi16(quant_ptr[1]),
                    _mm512_set1_epi16(dequant_ptr[1]),
                };
                const __m128i shift16 = _mm_cvtsi32_si128(16 - (int)svt_ctz((unsigned)(uint16_t)quant_shift_ptr[1]));
                while (n_coeffs >= 32) {
                    quantize_b_32_packed(qs16,
                                         shift16,
                                         read_coeff_32_packed(coeff_ptr),
                                         iscan,
                                         iscan_perm,
                                         qcoeff_ptr,
                                         dqcoeff_ptr,
                                         &eob16);
                    coeff_ptr += 32;
                    qcoeff_ptr += 32;
                    dqcoeff_ptr += 32;
                    iscan += 32;
                    n_coeffs -= 32;
                }
            } else if (log_scale > 0 && log_scale < 16) {
                const int16_t zb1 = (int16_t)(((uint16_t)zbin_ptr[1] + (uint16_t)log_scale) >> log_scale);
                const int16_t rd1 = (int16_t)(((uint16_t)round_ptr[1] + (uint16_t)log_scale) >> log_scale);
                const __m512i qs16[4] = {
                    _mm512_set1_epi16(zb1),
                    _mm512_set1_epi16(rd1),
                    _mm512_set1_epi16(quant_ptr[1]),
                    _mm512_set1_epi16(dequant_ptr[1]),
                };
                const __m128i shift16  = _mm_cvtsi32_si128(
                    16 - log_scale - (int)svt_ctz((unsigned)(uint16_t)quant_shift_ptr[1]));
                const __m128i ls16     = _mm_cvtsi32_si128(log_scale);
                const __m128i inv_ls16 = _mm_cvtsi32_si128(16 - log_scale);
                while (n_coeffs >= 32) {
                    quantize_b_32_packed_ls(qs16,
                                            shift16,
                                            ls16,
                                            inv_ls16,
                                            read_coeff_32_packed(coeff_ptr),
                                            iscan,
                                            iscan_perm,
                                            qcoeff_ptr,
                                            dqcoeff_ptr,
                                            &eob16);
                    coeff_ptr += 32;
                    qcoeff_ptr += 32;
                    dqcoeff_ptr += 32;
                    iscan += 32;
                    n_coeffs -= 32;
                }
            }
            eob_out = quant_gather_eob_512(eob16);
        }
        while (n_coeffs > 0) {
            quantize_b_16_epi32(qp,
                                _mm512_loadu_si512((const __m512i*)coeff_ptr),
                                iscan,
                                qcoeff_ptr,
                                dqcoeff_ptr,
                                &eob32,
                                min,
                                max,
                                log_scale);
            coeff_ptr += 16;
            qcoeff_ptr += 16;
            dqcoeff_ptr += 16;
            iscan += 16;
            n_coeffs -= 16;
        }
    }

    const uint16_t eob32_max = (uint16_t)_mm512_reduce_max_epi32(eob32);
    *eob_ptr                 = eob32_max > eob_out ? eob32_max : eob_out;
}

int svt_aom_satd_avx512(const TranLow* coeff, int length) {
    __m512i accum = _mm512_setzero_si512();
    int     i     = 0;
    for (; i + 16 <= length; i += 16) {
        accum = _mm512_add_epi32(accum, _mm512_abs_epi32(_mm512_loadu_si512((const __m512i*)(coeff + i))));
    }
    int sum = _mm512_reduce_add_epi32(accum);
    if (i + 8 <= length) {
        __m256i a = _mm256_abs_epi32(_mm256_loadu_si256((const __m256i*)(coeff + i)));
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
        s         = _mm_add_epi32(s, _mm_srli_si128(s, 8));
        s         = _mm_add_epi32(s, _mm_srli_si128(s, 4));
        sum += _mm_cvtsi128_si32(s);
        i += 8;
    }
    for (; i < length; i++) {
        sum += coeff[i] < 0 ? -coeff[i] : coeff[i];
    }
    return sum;
}

int64_t svt_av1_block_error_avx512(const TranLow* coeff, const TranLow* dqcoeff, intptr_t block_size, int64_t* ssz) {
    __m512i       sse_acc = _mm512_setzero_si512();
    __m512i       ssz_acc = _mm512_setzero_si512();
    const __m512i zero    = _mm512_setzero_si512();
    intptr_t      i       = 0;

    // Zero-permute packs_epi32 order is valid because sum-of-squares is symmetric.
    for (; i + 32 <= block_size; i += 32) {
        const __m512i c   = read_coeff_32_packed(coeff + i);
        const __m512i dqc = read_coeff_32_packed(dqcoeff + i);
        const __m512i dif = _mm512_sub_epi16(dqc, c);
        const __m512i ds2 = _mm512_madd_epi16(dif, dif);
        const __m512i cs2 = _mm512_madd_epi16(c, c);
        sse_acc           = _mm512_add_epi64(sse_acc, _mm512_unpacklo_epi32(ds2, zero));
        sse_acc           = _mm512_add_epi64(sse_acc, _mm512_unpackhi_epi32(ds2, zero));
        ssz_acc           = _mm512_add_epi64(ssz_acc, _mm512_unpacklo_epi32(cs2, zero));
        ssz_acc           = _mm512_add_epi64(ssz_acc, _mm512_unpackhi_epi32(cs2, zero));
    }
    int64_t sse = _mm512_reduce_add_epi64(sse_acc);
    int64_t s_z = _mm512_reduce_add_epi64(ssz_acc);
    if (i + 16 <= block_size) {
        const __m256i z256 = _mm256_setzero_si256();
        const __m256i c = _mm256_packs_epi32(_mm256_loadu_si256((const __m256i*)(coeff + i)),
                                             _mm256_loadu_si256((const __m256i*)(coeff + i + 8)));
        const __m256i d = _mm256_packs_epi32(_mm256_loadu_si256((const __m256i*)(dqcoeff + i)),
                                             _mm256_loadu_si256((const __m256i*)(dqcoeff + i + 8)));
        const __m256i dif = _mm256_sub_epi16(d, c);
        const __m256i ds2 = _mm256_madd_epi16(dif, dif);
        const __m256i cs2 = _mm256_madd_epi16(c, c);
        __m256i       sa = _mm256_add_epi64(_mm256_unpacklo_epi32(ds2, z256), _mm256_unpackhi_epi32(ds2, z256));
        __m256i       ca = _mm256_add_epi64(_mm256_unpacklo_epi32(cs2, z256), _mm256_unpackhi_epi32(cs2, z256));
        sa               = _mm256_add_epi64(sa, _mm256_srli_si256(sa, 8));
        ca               = _mm256_add_epi64(ca, _mm256_srli_si256(ca, 8));
        sse += _mm_cvtsi128_si64(_mm_add_epi64(_mm256_castsi256_si128(sa), _mm256_extracti128_si256(sa, 1)));
        s_z += _mm_cvtsi128_si64(_mm_add_epi64(_mm256_castsi256_si128(ca), _mm256_extracti128_si256(ca, 1)));
        i += 16;
    }
    for (; i < block_size; i++) {
        const int64_t diff = dqcoeff[i] - coeff[i];
        sse += diff * diff;
        s_z += (int64_t)coeff[i] * coeff[i];
    }
    *ssz = s_z;
    return sse;
}

// h_v2.27: AVX-512 upgrade for svt_av1_compute_cul_level_avx2 (225 SIGPROF samples).
// 16-wide sparse gather when eob * 12 < n_coeffs; 32-wide linear vpabsd/vpaddd otherwise.
int32_t svt_av1_compute_cul_level_avx512(const int16_t* const scan, const int32_t* const quant_coeff, int32_t eob,
                                         int32_t n_coeffs) {
    if (eob * 12 < n_coeffs) {
        __m512i       sum    = _mm512_setzero_si512();
        int32_t       c      = 0;
        const int32_t eob_up = (eob + 7) & ~7;
        for (; c + 16 <= eob_up; c += 16) {
            const __m512i idx = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(scan + c)));
            const __m512i v   = _mm512_i32gather_epi32(idx, quant_coeff, 4);
            sum               = _mm512_add_epi32(sum, _mm512_abs_epi32(v));
        }
        if (c < eob_up) {
            const __m256i idx = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(scan + c)));
            const __m256i v   = _mm256_i32gather_epi32(quant_coeff, idx, 4);
            const __m512i v5  = _mm512_castsi256_si512(_mm256_abs_epi32(v));
            sum               = _mm512_add_epi32(sum, _mm512_inserti64x4(_mm512_setzero_si512(), _mm512_castsi512_si256(v5), 0));
        }
        return _mm512_reduce_add_epi32(sum);
    }
    assert(n_coeffs % 16 == 0);
    __m512i sum0 = _mm512_setzero_si512();
    __m512i sum1 = _mm512_setzero_si512();
    int32_t i    = 0;
    for (; i + 32 <= n_coeffs; i += 32) {
        sum0 = _mm512_add_epi32(sum0, _mm512_abs_epi32(_mm512_loadu_si512((const __m512i*)(quant_coeff + i))));
        sum1 = _mm512_add_epi32(sum1, _mm512_abs_epi32(_mm512_loadu_si512((const __m512i*)(quant_coeff + i + 16))));
    }
    if (i + 16 <= n_coeffs) {
        sum0 = _mm512_add_epi32(sum0, _mm512_abs_epi32(_mm512_loadu_si512((const __m512i*)(quant_coeff + i))));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(sum0, sum1));
}

// ---------------------------------------------------------------------------
// High-bitdepth (10-bit/12-bit) AVX-512BW quantizers (16 int32 coeffs/iter).
// Adds an all-zero early-skip branch to quantize_fp and doubles AVX2 width.
// ---------------------------------------------------------------------------

static INLINE __m512i mm512_mul_shift_epi32(__m512i x, __m512i y, int shift) {
    __m512i       prod_lo = _mm512_srli_epi64(_mm512_mul_epi32(x, y), (unsigned int)shift);
    const __m512i x_hi    = _mm512_srli_epi64(x, 32);
    const __m512i y_hi    = _mm512_srli_epi64(y, 32);
    __m512i       prod_hi = _mm512_srli_epi64(_mm512_mul_epi32(x_hi, y_hi), (unsigned int)shift);
    prod_hi               = _mm512_slli_epi64(prod_hi, 32);
    return _mm512_mask_blend_epi32(0xAAAA, prod_lo, prod_hi);
}

static INLINE uint16_t quant_gather_eob_32_512(__m512i eob) {
    return (uint16_t)_mm512_reduce_max_epi32(eob);
}

static INLINE void hbd_quantize_fp_16(__m512i round, __m512i quant, __m512i dequant, __m512i c,
                                      const int16_t* iscan_ptr, int log_scale, TranLow* qcoeff, TranLow* dqcoeff,
                                      __m512i* eob) {
    const __m512i   abs_c  = _mm512_abs_epi32(c);
    const __m512i   abs_s  = _mm512_slli_epi32(abs_c, (unsigned int)(1 + log_scale));
    const __mmask16 nzmask = _mm512_cmpge_epi32_mask(abs_s, dequant);

    if (!nzmask) {
        const __m512i zero = _mm512_setzero_si512();
        _mm512_storeu_si512((__m512i*)qcoeff, zero);
        _mm512_storeu_si512((__m512i*)dqcoeff, zero);
        return;
    }

    __m512i q  = _mm512_add_epi32(abs_c, round);
    q          = mm512_mul_shift_epi32(q, quant, 16 - log_scale);
    __m512i dq = _mm512_srai_epi32(_mm512_mullo_epi32(q, dequant), (unsigned int)log_scale);

    q  = mm512_sign_epi32_mask(q, c, nzmask);
    dq = mm512_sign_epi32_mask(dq, c, nzmask);

    _mm512_storeu_si512((__m512i*)qcoeff, q);
    _mm512_storeu_si512((__m512i*)dqcoeff, dq);

    const __mmask16 nz_dq = _mm512_test_epi32_mask(dq, dq);
    if (nz_dq) {
        const __m512i isc = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)iscan_ptr));
        const __m512i cur = _mm512_maskz_add_epi32(nz_dq, isc, _mm512_set1_epi32(1));
        *eob              = _mm512_max_epi32(*eob, cur);
    }
}

void svt_av1_highbd_quantize_fp_avx512(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                       const int16_t* round_ptr, const int16_t* quant_ptr,
                                       const int16_t* quant_shift_ptr, TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr,
                                       const int16_t* dequant_ptr, uint16_t* eob_ptr, const int16_t* scan,
                                       const int16_t* iscan, int16_t log_scale) {
    (void)scan;
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    assert(n_coeffs >= 16 && (n_coeffs & 15) == 0);

    __m128i round16 = _mm_loadu_si128((const __m128i*)round_ptr);
    if (log_scale) {
        const __m128i round_scale = _mm_set1_epi16((int16_t)(1 << (15 - log_scale)));
        round16                   = _mm_mulhrs_epi16(round16, round_scale);
    }
    const int32_t r_dc    = (uint16_t)_mm_extract_epi16(round16, 0);
    const int32_t r_ac    = (uint16_t)_mm_extract_epi16(round16, 1);
    const int32_t q_dc    = (uint16_t)quant_ptr[0];
    const int32_t q_ac    = (uint16_t)quant_ptr[1];
    const int32_t d_dc    = (uint16_t)dequant_ptr[0];
    const int32_t d_ac    = (uint16_t)dequant_ptr[1];
    __m512i       round   = _mm512_mask_set1_epi32(_mm512_set1_epi32(r_ac), 1, r_dc);
    __m512i       quant   = _mm512_mask_set1_epi32(_mm512_set1_epi32(q_ac), 1, q_dc);
    __m512i       dequant = _mm512_mask_set1_epi32(_mm512_set1_epi32(d_ac), 1, d_dc);
    __m512i       eob     = _mm512_setzero_si512();

    __m512i coeff = _mm512_loadu_si512((const __m512i*)coeff_ptr);
    hbd_quantize_fp_16(round, quant, dequant, coeff, iscan, log_scale, qcoeff_ptr, dqcoeff_ptr, &eob);

    n_coeffs -= 16;
    if (n_coeffs > 0) {
        round   = _mm512_set1_epi32(r_ac);
        quant   = _mm512_set1_epi32(q_ac);
        dequant = _mm512_set1_epi32(d_ac);
        do {
            coeff_ptr += 16;
            qcoeff_ptr += 16;
            dqcoeff_ptr += 16;
            iscan += 16;
            coeff = _mm512_loadu_si512((const __m512i*)coeff_ptr);
            hbd_quantize_fp_16(round, quant, dequant, coeff, iscan, log_scale, qcoeff_ptr, dqcoeff_ptr, &eob);
            n_coeffs -= 16;
        } while (n_coeffs > 0);
    }

    *eob_ptr = quant_gather_eob_32_512(eob);
}

static INLINE void hbd_quantize_b_16(__m512i zbin, __m512i round, __m512i quant, __m512i dequant, __m512i qshift,
                                     __m512i c, const int16_t* iscan_ptr, int shift_dq, TranLow* qcoeff,
                                     TranLow* dqcoeff, __m512i* eob) {
    const __m512i   abs_c  = _mm512_abs_epi32(c);
    const __mmask16 nzmask = _mm512_cmpge_epi32_mask(abs_c, zbin);

    if (!nzmask) {
        const __m512i zero = _mm512_setzero_si512();
        _mm512_storeu_si512((__m512i*)qcoeff, zero);
        _mm512_storeu_si512((__m512i*)dqcoeff, zero);
        return;
    }

    __m512i q  = _mm512_add_epi32(abs_c, round);
    q          = _mm512_add_epi32(mm512_mul_shift_epi32(q, quant, 16), q);
    q          = mm512_mul_shift_epi32(q, qshift, 16 - shift_dq);
    __m512i dq = _mm512_srli_epi32(_mm512_mullo_epi32(q, dequant), (unsigned int)shift_dq);

    q  = mm512_sign_epi32_mask(q, c, nzmask);
    dq = mm512_sign_epi32_mask(dq, c, nzmask);

    _mm512_storeu_si512((__m512i*)qcoeff, q);
    _mm512_storeu_si512((__m512i*)dqcoeff, dq);

    const __mmask16 nz_dq = _mm512_test_epi32_mask(dq, dq);
    if (nz_dq) {
        const __m512i isc = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)iscan_ptr));
        const __m512i cur = _mm512_maskz_add_epi32(nz_dq, isc, _mm512_set1_epi32(1));
        *eob              = _mm512_max_epi32(*eob, cur);
    }
}

void svt_aom_highbd_quantize_b_avx512(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                      const int16_t* round_ptr, const int16_t* quant_ptr,
                                      const int16_t* quant_shift_ptr, TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr,
                                      const int16_t* dequant_ptr, uint16_t* eob_ptr, const int16_t* scan,
                                      const int16_t* iscan, const QmVal* qm_ptr, const QmVal* iqm_ptr,
                                      const int32_t log_scale) {
    (void)qm_ptr;
    (void)iqm_ptr;
    (void)scan;
    assert(n_coeffs >= 16 && (n_coeffs & 15) == 0);

    int32_t z_dc = zbin_ptr[0], z_ac = zbin_ptr[1];
    int32_t r_dc = round_ptr[0], r_ac = round_ptr[1];
    if (log_scale) {
        z_dc = (int32_t)((uint16_t)(zbin_ptr[0] + log_scale) >> log_scale);
        z_ac = (int32_t)((uint16_t)(zbin_ptr[1] + log_scale) >> log_scale);
        r_dc = (int32_t)((uint16_t)(round_ptr[0] + log_scale) >> log_scale);
        r_ac = (int32_t)((uint16_t)(round_ptr[1] + log_scale) >> log_scale);
        // match sign extension of _mm256_cvtepi16_epi32 on uint16 shifted result
        z_dc = (int16_t)z_dc;
        z_ac = (int16_t)z_ac;
        r_dc = (int16_t)r_dc;
        r_ac = (int16_t)r_ac;
    }
    const int32_t q_dc  = quant_ptr[0];
    const int32_t q_ac  = quant_ptr[1];
    const int32_t d_dc  = dequant_ptr[0];
    const int32_t d_ac  = dequant_ptr[1];
    const int32_t qs_dc = quant_shift_ptr[0];
    const int32_t qs_ac = quant_shift_ptr[1];

    __m512i zbin    = _mm512_mask_set1_epi32(_mm512_set1_epi32(z_ac), 1, z_dc);
    __m512i round   = _mm512_mask_set1_epi32(_mm512_set1_epi32(r_ac), 1, r_dc);
    __m512i quant   = _mm512_mask_set1_epi32(_mm512_set1_epi32(q_ac), 1, q_dc);
    __m512i dequant = _mm512_mask_set1_epi32(_mm512_set1_epi32(d_ac), 1, d_dc);
    __m512i qshift  = _mm512_mask_set1_epi32(_mm512_set1_epi32(qs_ac), 1, qs_dc);
    __m512i eob     = _mm512_setzero_si512();

    __m512i coeff = _mm512_loadu_si512((const __m512i*)coeff_ptr);
    hbd_quantize_b_16(zbin, round, quant, dequant, qshift, coeff, iscan, log_scale, qcoeff_ptr, dqcoeff_ptr, &eob);

    n_coeffs -= 16;
    if (n_coeffs > 0) {
        zbin    = _mm512_set1_epi32(z_ac);
        round   = _mm512_set1_epi32(r_ac);
        quant   = _mm512_set1_epi32(q_ac);
        dequant = _mm512_set1_epi32(d_ac);
        qshift  = _mm512_set1_epi32(qs_ac);
        do {
            coeff_ptr += 16;
            qcoeff_ptr += 16;
            dqcoeff_ptr += 16;
            iscan += 16;
            coeff = _mm512_loadu_si512((const __m512i*)coeff_ptr);
            hbd_quantize_b_16(
                zbin, round, quant, dequant, qshift, coeff, iscan, log_scale, qcoeff_ptr, dqcoeff_ptr, &eob);
            n_coeffs -= 16;
        } while (n_coeffs > 0);
    }

    *eob_ptr = quant_gather_eob_32_512(eob);
}

#endif // EN_AVX512_SUPPORT
