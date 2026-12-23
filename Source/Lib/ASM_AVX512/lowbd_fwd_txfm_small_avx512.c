/*
 * Copyright (c) 2026, Alliance for Open Media / SVT-AV1 Hybrid Project. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0.
 */

#include "definitions.h"

#if EN_AVX512_SUPPORT

#include <immintrin.h>
#include "aom_dsp_rtcd.h"
#include "transforms.h"

// Native low-bitdepth (8-bit) int16 forward transforms for 8x8 (all 16 tx_types),
// 8x16 (DCT_DCT), and 16x8 (DCT_DCT).
//
// Motivation: SVT-AV1's existing AVX2 8x8/8x16/16x8 kernels live in
// highbd_fwd_txfm_avx2.c and run 32-bit int32 arithmetic (mullo_epi32) for all
// tx_types even on 8-bit content. In int16 using madd_epi16 + mulhrs_epi16:
//   - Peak 8x8 intermediate across all 16 tx_types for [-255, 255] is <= 22,378
//     (< 32,767 int16 limit; DCT_DCT peaks at 16,321).
//   - 8x16/16x8 use shift {2,-2,0} + NewSqrt2 scaling (NEW_SQRT2, NEW_SQRT2_BITS),
//     matching lowbd_fwd_txfm2d_avx2.c's 16x32/32x16 bit-for-bit.
//   - Non-8-bit (and non-DCT for 8x16/16x8) fall back to the existing AVX2 kernels.
// Compiled in ASM_AVX512 (-mavx512f/bw/dq/vl), so 128/256-bit EVEX ops incur zero
// AVX2<->AVX-512 transition penalty.

#define NEW_SQRT2_BITS 12
#define NEW_SQRT2      5793

// cos_bit = 13 Q2.13 table (identical to cospi_arr(13) and fwd_cospi_arr_q13_avx512[3]).
#define C4  8153
#define C8  8035
#define C12 7839
#define C16 7568
#define C20 7225
#define C24 6811
#define C28 6333
#define C32 5793
#define C36 5197
#define C40 4551
#define C44 3862
#define C48 3135
#define C52 2378
#define C56 1598
#define C60 803

static INLINE __m128i wpair_128(int16_t a, int16_t b) {
    return _mm_set1_epi32((int32_t)(((uint32_t)(uint16_t)b << 16) | (uint16_t)a));
}

static INLINE __m256i wpair_256(int16_t a, int16_t b) {
    return _mm256_set1_epi32((int32_t)(((uint32_t)(uint16_t)b << 16) | (uint16_t)a));
}

// out0 = rs13(in0*a0 + in1*b0); out1 = rs13(in0*a1 + in1*b1)
static INLINE void btf_x8(__m128i in0, __m128i in1, __m128i w0, __m128i w1, __m128i* out0, __m128i* out1) {
    const __m128i rnd = _mm_set1_epi32(1 << 12);
    const __m128i lo  = _mm_unpacklo_epi16(in0, in1);
    const __m128i hi  = _mm_unpackhi_epi16(in0, in1);
    const __m128i u0  = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(lo, w0), rnd), 13);
    const __m128i u1  = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(hi, w0), rnd), 13);
    const __m128i v0  = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(lo, w1), rnd), 13);
    const __m128i v1  = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(hi, w1), rnd), 13);
    *out0             = _mm_packs_epi32(u0, u1);
    *out1             = _mm_packs_epi32(v0, v1);
}

static INLINE void btf_x16(__m256i in0, __m256i in1, __m256i w0, __m256i w1, __m256i* out0, __m256i* out1) {
    const __m256i rnd = _mm256_set1_epi32(1 << 12);
    const __m256i lo  = _mm256_unpacklo_epi16(in0, in1);
    const __m256i hi  = _mm256_unpackhi_epi16(in0, in1);
    const __m256i u0  = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(lo, w0), rnd), 13);
    const __m256i u1  = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(hi, w0), rnd), 13);
    const __m256i v0  = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(lo, w1), rnd), 13);
    const __m256i v1  = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(hi, w1), rnd), 13);
    *out0             = _mm256_packs_epi32(u0, u1);
    *out1             = _mm256_packs_epi32(v0, v1);
}

static INLINE void btf_cospi32_x8(__m128i w32, __m128i in0, __m128i in1, __m128i* out0, __m128i* out1) {
    *out0 = _mm_mulhrs_epi16(_mm_adds_epi16(in0, in1), w32);
    *out1 = _mm_mulhrs_epi16(_mm_subs_epi16(in0, in1), w32);
}

static INLINE void fdct8_x8(const __m128i* in, __m128i* out) {
    const __m128i u0 = _mm_adds_epi16(in[0], in[7]);
    const __m128i v7 = _mm_subs_epi16(in[0], in[7]);
    const __m128i u1 = _mm_adds_epi16(in[1], in[6]);
    const __m128i u6 = _mm_subs_epi16(in[1], in[6]);
    const __m128i u2 = _mm_adds_epi16(in[2], in[5]);
    const __m128i u5 = _mm_subs_epi16(in[2], in[5]);
    const __m128i u3 = _mm_adds_epi16(in[3], in[4]);
    const __m128i v4 = _mm_subs_epi16(in[3], in[4]);

    const __m128i v0 = _mm_adds_epi16(u0, u3);
    const __m128i v3 = _mm_subs_epi16(u0, u3);
    const __m128i v1 = _mm_adds_epi16(u1, u2);
    const __m128i v2 = _mm_subs_epi16(u1, u2);

    __m128i v5, v6;
    btf_x8(u5, u6, wpair_128(-C32, C32), wpair_128(C32, C32), &v5, &v6);

    btf_x8(v0, v1, wpair_128(C32, C32), wpair_128(C32, -C32), &out[0], &out[4]);
    btf_x8(v2, v3, wpair_128(C48, C16), wpair_128(-C16, C48), &out[2], &out[6]);

    const __m128i w4 = _mm_adds_epi16(v4, v5);
    const __m128i w5 = _mm_subs_epi16(v4, v5);
    const __m128i w6 = _mm_subs_epi16(v7, v6);
    const __m128i w7 = _mm_adds_epi16(v7, v6);

    btf_x8(w4, w7, wpair_128(C56, C8), wpair_128(-C8, C56), &out[1], &out[7]);
    btf_x8(w5, w6, wpair_128(C24, C40), wpair_128(-C40, C24), &out[5], &out[3]);
}

static INLINE void fdct8_x16(const __m256i* in, __m256i* out) {
    const __m256i u0 = _mm256_adds_epi16(in[0], in[7]);
    const __m256i v7 = _mm256_subs_epi16(in[0], in[7]);
    const __m256i u1 = _mm256_adds_epi16(in[1], in[6]);
    const __m256i u6 = _mm256_subs_epi16(in[1], in[6]);
    const __m256i u2 = _mm256_adds_epi16(in[2], in[5]);
    const __m256i u5 = _mm256_subs_epi16(in[2], in[5]);
    const __m256i u3 = _mm256_adds_epi16(in[3], in[4]);
    const __m256i v4 = _mm256_subs_epi16(in[3], in[4]);

    const __m256i v0 = _mm256_adds_epi16(u0, u3);
    const __m256i v3 = _mm256_subs_epi16(u0, u3);
    const __m256i v1 = _mm256_adds_epi16(u1, u2);
    const __m256i v2 = _mm256_subs_epi16(u1, u2);

    __m256i v5, v6;
    btf_x16(u5, u6, wpair_256(-C32, C32), wpair_256(C32, C32), &v5, &v6);

    btf_x16(v0, v1, wpair_256(C32, C32), wpair_256(C32, -C32), &out[0], &out[4]);
    btf_x16(v2, v3, wpair_256(C48, C16), wpair_256(-C16, C48), &out[2], &out[6]);

    const __m256i w4 = _mm256_adds_epi16(v4, v5);
    const __m256i w5 = _mm256_subs_epi16(v4, v5);
    const __m256i w6 = _mm256_subs_epi16(v7, v6);
    const __m256i w7 = _mm256_adds_epi16(v7, v6);

    btf_x16(w4, w7, wpair_256(C56, C8), wpair_256(-C8, C56), &out[1], &out[7]);
    btf_x16(w5, w6, wpair_256(C24, C40), wpair_256(-C40, C24), &out[5], &out[3]);
}

static INLINE void fadst8_x8(const __m128i* in, __m128i* out) {
    const __m128i zero = _mm_setzero_si128();
    __m128i       u0   = in[0];
    __m128i       u1   = _mm_sub_epi16(zero, in[7]);
    __m128i       u2   = _mm_sub_epi16(zero, in[3]);
    __m128i       u3   = in[4];
    __m128i       u4   = _mm_sub_epi16(zero, in[1]);
    __m128i       u5   = in[6];
    __m128i       u6   = in[2];
    __m128i       u7   = _mm_sub_epi16(zero, in[5]);

    __m128i v2, v3, v6, v7;
    btf_x8(u2, u3, wpair_128(C32, C32), wpair_128(C32, -C32), &v2, &v3);
    btf_x8(u6, u7, wpair_128(C32, C32), wpair_128(C32, -C32), &v6, &v7);

    const __m128i w0 = _mm_adds_epi16(u0, v2);
    const __m128i w1 = _mm_adds_epi16(u1, v3);
    const __m128i w2 = _mm_subs_epi16(u0, v2);
    const __m128i w3 = _mm_subs_epi16(u1, v3);
    const __m128i w4 = _mm_adds_epi16(u4, v6);
    const __m128i w5 = _mm_adds_epi16(u5, v7);
    const __m128i w6 = _mm_subs_epi16(u4, v6);
    const __m128i w7 = _mm_subs_epi16(u5, v7);

    __m128i z4, z5, z6, z7;
    btf_x8(w4, w5, wpair_128(C16, C48), wpair_128(C48, -C16), &z4, &z5);
    btf_x8(w6, w7, wpair_128(-C48, C16), wpair_128(C16, C48), &z6, &z7);

    u0 = _mm_adds_epi16(w0, z4);
    u1 = _mm_adds_epi16(w1, z5);
    u2 = _mm_adds_epi16(w2, z6);
    u3 = _mm_adds_epi16(w3, z7);
    u4 = _mm_subs_epi16(w0, z4);
    u5 = _mm_subs_epi16(w1, z5);
    u6 = _mm_subs_epi16(w2, z6);
    u7 = _mm_subs_epi16(w3, z7);

    btf_x8(u0, u1, wpair_128(C4, C60), wpair_128(C60, -C4), &out[7], &out[0]);
    btf_x8(u2, u3, wpair_128(C20, C44), wpair_128(C44, -C20), &out[5], &out[2]);
    btf_x8(u4, u5, wpair_128(C36, C28), wpair_128(C28, -C36), &out[3], &out[4]);
    btf_x8(u6, u7, wpair_128(C52, C12), wpair_128(C12, -C52), &out[1], &out[6]);
}

static INLINE void fidtx8_x8(const __m128i* in, __m128i* out) {
    for (int i = 0; i < 8; i++) {
        out[i] = _mm_slli_epi16(in[i], 1);
    }
}

static INLINE void fdct16_x8(const __m128i* in, __m128i* out) {
    const __m128i w32 = _mm_set1_epi16((int16_t)(C32 * 4));
    __m128i       x1[16], x2[16], x3[16], x4[16], x5[16];

    for (int i = 0; i < 8; i++) {
        x1[i]     = _mm_adds_epi16(in[i], in[15 - i]);
        x1[8 + i] = _mm_subs_epi16(in[7 - i], in[8 + i]);
    }
    for (int i = 0; i < 4; i++) {
        x2[i]     = _mm_adds_epi16(x1[i], x1[7 - i]);
        x2[4 + i] = _mm_subs_epi16(x1[3 - i], x1[4 + i]);
    }
    btf_cospi32_x8(w32, x1[13], x1[10], &x2[13], &x2[10]);
    btf_cospi32_x8(w32, x1[12], x1[11], &x2[12], &x2[11]);

    x3[0] = _mm_adds_epi16(x2[0], x2[3]);
    x3[1] = _mm_adds_epi16(x2[1], x2[2]);
    x3[2] = _mm_subs_epi16(x2[1], x2[2]);
    x3[3] = _mm_subs_epi16(x2[0], x2[3]);
    btf_cospi32_x8(w32, x2[6], x2[5], &x3[6], &x3[5]);
    for (int i = 0; i < 2; i++) {
        x3[8 + i]  = _mm_adds_epi16(x1[8 + i], x2[11 - i]);
        x3[10 + i] = _mm_subs_epi16(x1[9 - i], x2[10 + i]);
        x3[12 + i] = _mm_subs_epi16(x1[15 - i], x2[12 + i]);
        x3[14 + i] = _mm_adds_epi16(x1[14 + i], x2[13 - i]);
    }

    btf_x8(x3[0], x3[1], wpair_128(C32, C32), wpair_128(C32, -C32), &out[0], &out[8]);
    btf_x8(x3[3], x3[2], wpair_128(C16, C48), wpair_128(C48, -C16), &out[4], &out[12]);
    x4[4] = _mm_adds_epi16(x2[4], x3[5]);
    x4[5] = _mm_subs_epi16(x2[4], x3[5]);
    x4[6] = _mm_subs_epi16(x2[7], x3[6]);
    x4[7] = _mm_adds_epi16(x2[7], x3[6]);
    btf_x8(x3[14], x3[9], wpair_128(C16, C48), wpair_128(C48, -C16), &x4[14], &x4[9]);
    btf_x8(x3[13], x3[10], wpair_128(C48, -C16), wpair_128(-C16, -C48), &x4[13], &x4[10]);

    btf_x8(x4[7], x4[4], wpair_128(C8, C56), wpair_128(C56, -C8), &out[2], &out[14]);
    btf_x8(x4[6], x4[5], wpair_128(C40, C24), wpair_128(C24, -C40), &out[10], &out[6]);
    x5[8]  = _mm_adds_epi16(x3[8], x4[9]);
    x5[9]  = _mm_subs_epi16(x3[8], x4[9]);
    x5[10] = _mm_subs_epi16(x3[11], x4[10]);
    x5[11] = _mm_adds_epi16(x3[11], x4[10]);
    x5[12] = _mm_adds_epi16(x3[12], x4[13]);
    x5[13] = _mm_subs_epi16(x3[12], x4[13]);
    x5[14] = _mm_subs_epi16(x3[15], x4[14]);
    x5[15] = _mm_adds_epi16(x3[15], x4[14]);

    btf_x8(x5[15], x5[8], wpair_128(C4, C60), wpair_128(C60, -C4), &out[1], &out[15]);
    btf_x8(x5[14], x5[9], wpair_128(C36, C28), wpair_128(C28, -C36), &out[9], &out[7]);
    btf_x8(x5[13], x5[10], wpair_128(C20, C44), wpair_128(C44, -C20), &out[5], &out[11]);
    btf_x8(x5[12], x5[11], wpair_128(C52, C12), wpair_128(C12, -C52), &out[13], &out[3]);
}

static INLINE void transpose_8x8_epi16(const __m128i* in, __m128i* out) {
    const __m128i p0 = _mm_unpacklo_epi16(in[0], in[1]);
    const __m128i q0 = _mm_unpackhi_epi16(in[0], in[1]);
    const __m128i p1 = _mm_unpacklo_epi16(in[2], in[3]);
    const __m128i q1 = _mm_unpackhi_epi16(in[2], in[3]);
    const __m128i p2 = _mm_unpacklo_epi16(in[4], in[5]);
    const __m128i q2 = _mm_unpackhi_epi16(in[4], in[5]);
    const __m128i p3 = _mm_unpacklo_epi16(in[6], in[7]);
    const __m128i q3 = _mm_unpackhi_epi16(in[6], in[7]);
    const __m128i r0 = _mm_unpacklo_epi32(p0, p1);
    const __m128i r1 = _mm_unpackhi_epi32(p0, p1);
    const __m128i r2 = _mm_unpacklo_epi32(q0, q1);
    const __m128i r3 = _mm_unpackhi_epi32(q0, q1);
    const __m128i r4 = _mm_unpacklo_epi32(p2, p3);
    const __m128i r5 = _mm_unpackhi_epi32(p2, p3);
    const __m128i r6 = _mm_unpacklo_epi32(q2, q3);
    const __m128i r7 = _mm_unpackhi_epi32(q2, q3);
    out[0]           = _mm_unpacklo_epi64(r0, r4);
    out[1]           = _mm_unpackhi_epi64(r0, r4);
    out[2]           = _mm_unpacklo_epi64(r1, r5);
    out[3]           = _mm_unpackhi_epi64(r1, r5);
    out[4]           = _mm_unpacklo_epi64(r2, r6);
    out[5]           = _mm_unpackhi_epi64(r2, r6);
    out[6]           = _mm_unpacklo_epi64(r3, r7);
    out[7]           = _mm_unpackhi_epi64(r3, r7);
}

static INLINE void load_8x8_s16(const int16_t* input, uint32_t stride, __m128i* in, int ud_flip, int lr_flip) {
    const __m128i rev = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    for (int r = 0; r < 8; r++) {
        const int dst = ud_flip ? (7 - r) : r;
        __m128i   v   = _mm_slli_epi16(_mm_loadu_si128((const __m128i*)(input + r * stride)), 2);
        if (lr_flip) {
            v = _mm_shuffle_epi8(v, rev);
        }
        in[dst] = v;
    }
}

static INLINE void store_8x8_s32(const __m128i* in, int32_t* out, uint32_t out_stride) {
    for (int r = 0; r < 8; r++) {
        _mm256_storeu_si256((__m256i*)(out + r * out_stride), _mm256_cvtepi16_epi32(in[r]));
    }
}

static INLINE __m128i round_shift_sqrt2_x8(__m128i a) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i w    = _mm_set1_epi32(NEW_SQRT2);
    const __m128i rnd  = _mm_set1_epi32(1 << (NEW_SQRT2_BITS - 1));
    const __m128i lo   = _mm_madd_epi16(_mm_unpacklo_epi16(a, zero), w);
    const __m128i hi   = _mm_madd_epi16(_mm_unpackhi_epi16(a, zero), w);
    return _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(lo, rnd), NEW_SQRT2_BITS),
                           _mm_srai_epi32(_mm_add_epi32(hi, rnd), NEW_SQRT2_BITS));
}

static INLINE __m256i round_shift_sqrt2_x16(__m256i a) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i w    = _mm256_set1_epi32(NEW_SQRT2);
    const __m256i rnd  = _mm256_set1_epi32(1 << (NEW_SQRT2_BITS - 1));
    const __m256i lo   = _mm256_madd_epi16(_mm256_unpacklo_epi16(a, zero), w);
    const __m256i hi   = _mm256_madd_epi16(_mm256_unpackhi_epi16(a, zero), w);
    return _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(lo, rnd), NEW_SQRT2_BITS),
                              _mm256_srai_epi32(_mm256_add_epi32(hi, rnd), NEW_SQRT2_BITS));
}

void svt_av1_fwd_txfm2d_8x8_avx512(int16_t* input, int32_t* coeff, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT) {
        svt_av1_fwd_txfm2d_8x8_avx2(input, coeff, stride, tx_type, bd);
        return;
    }

    __m128i       in[8], out[8];
    const __m128i r1 = _mm_set1_epi16(1);

    if (EB_LIKELY(tx_type == DCT_DCT)) {
        load_8x8_s16(input, stride, in, 0, 0);
        fdct8_x8(in, out);
        for (int i = 0; i < 8; i++) {
            out[i] = _mm_srai_epi16(_mm_adds_epi16(out[i], r1), 1);
        }
        transpose_8x8_epi16(out, in);
        fdct8_x8(in, out);
        transpose_8x8_epi16(out, in);
        store_8x8_s32(in, coeff, 8);
        return;
    }

    int ud_flip = 0, lr_flip = 0;
    int col_mode = 0, row_mode = 0; // 0=DCT, 1=ADST, 2=IDTX
    switch (tx_type) {
    case ADST_DCT:        col_mode = 1; row_mode = 0; break;
    case DCT_ADST:        col_mode = 0; row_mode = 1; break;
    case ADST_ADST:       col_mode = 1; row_mode = 1; break;
    case FLIPADST_DCT:    col_mode = 1; row_mode = 0; ud_flip = 1; break;
    case DCT_FLIPADST:    col_mode = 0; row_mode = 1; lr_flip = 1; break;
    case FLIPADST_FLIPADST: col_mode = 1; row_mode = 1; ud_flip = 1; lr_flip = 1; break;
    case ADST_FLIPADST:   col_mode = 1; row_mode = 1; lr_flip = 1; break;
    case FLIPADST_ADST:   col_mode = 1; row_mode = 1; ud_flip = 1; break;
    case IDTX:            col_mode = 2; row_mode = 2; break;
    case V_DCT:           col_mode = 0; row_mode = 2; break;
    case H_DCT:           col_mode = 2; row_mode = 0; break;
    case V_ADST:          col_mode = 1; row_mode = 2; break;
    case H_ADST:          col_mode = 2; row_mode = 1; break;
    case V_FLIPADST:      col_mode = 1; row_mode = 2; ud_flip = 1; break;
    case H_FLIPADST:      col_mode = 2; row_mode = 1; lr_flip = 1; break;
    default:
        svt_av1_fwd_txfm2d_8x8_avx2(input, coeff, stride, tx_type, bd);
        return;
    }

    load_8x8_s16(input, stride, in, ud_flip, lr_flip);
    if (col_mode == 0) {
        fdct8_x8(in, out);
    } else if (col_mode == 1) {
        fadst8_x8(in, out);
    } else {
        fidtx8_x8(in, out);
    }
    for (int i = 0; i < 8; i++) {
        out[i] = _mm_srai_epi16(_mm_adds_epi16(out[i], r1), 1);
    }
    if (row_mode == 2) {
        fidtx8_x8(out, out);
        store_8x8_s32(out, coeff, 8);
    } else {
        transpose_8x8_epi16(out, in);
        if (row_mode == 0) {
            fdct8_x8(in, out);
        } else {
            fadst8_x8(in, out);
        }
        transpose_8x8_epi16(out, in);
        store_8x8_s32(in, coeff, 8);
    }
}

void svt_av1_fwd_txfm2d_8x16_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        svt_av1_fwd_txfm2d_8x16_avx2(input, output, stride, tx_type, bd);
        return;
    }

    __m128i       in[16], cb[16], t0[8], t1[8];
    const __m128i r2 = _mm_set1_epi16(2);
    for (int r = 0; r < 16; r++) {
        in[r] = _mm_slli_epi16(_mm_loadu_si128((const __m128i*)(input + r * stride)), 2);
    }
    fdct16_x8(in, cb);
    for (int r = 0; r < 16; r++) {
        cb[r] = _mm_srai_epi16(_mm_adds_epi16(cb[r], r2), 2);
    }
    transpose_8x8_epi16(cb, t0);
    transpose_8x8_epi16(cb + 8, t1);

    // Pack top and bottom 8x8 blocks into 256-bit vectors so one fdct8_x16 transforms all 16 rows.
    __m256i rin[8], rout[8];
    for (int i = 0; i < 8; i++) {
        rin[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(t0[i]), t1[i], 1);
    }
    fdct8_x16(rin, rout);
    for (int i = 0; i < 8; i++) {
        rout[i] = round_shift_sqrt2_x16(rout[i]);
        t0[i]   = _mm256_castsi256_si128(rout[i]);
        t1[i]   = _mm256_extracti128_si256(rout[i], 1);
    }
    transpose_8x8_epi16(t0, in);
    transpose_8x8_epi16(t1, in + 8);
    store_8x8_s32(in, output, 8);
    store_8x8_s32(in + 8, output + 64, 8);
}

void svt_av1_fwd_txfm2d_16x8_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        svt_av1_fwd_txfm2d_16x8_avx2(input, output, stride, tx_type, bd);
        return;
    }

    __m256i       in[8], cb[8];
    const __m256i r2 = _mm256_set1_epi16(2);
    for (int r = 0; r < 8; r++) {
        in[r] = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(input + r * stride)), 2);
    }
    fdct8_x16(in, cb);
    for (int r = 0; r < 8; r++) {
        cb[r] = _mm256_srai_epi16(_mm256_adds_epi16(cb[r], r2), 2);
    }

    __m128i lo[8], hi[8], rin[16], rout[16];
    for (int r = 0; r < 8; r++) {
        lo[r] = _mm256_castsi256_si128(cb[r]);
        hi[r] = _mm256_extracti128_si256(cb[r], 1);
    }
    transpose_8x8_epi16(lo, rin);
    transpose_8x8_epi16(hi, rin + 8);

    fdct16_x8(rin, rout);
    for (int i = 0; i < 16; i++) {
        rout[i] = round_shift_sqrt2_x8(rout[i]);
    }
    transpose_8x8_epi16(rout, lo);
    transpose_8x8_epi16(rout + 8, hi);
    store_8x8_s32(lo, output, 16);
    store_8x8_s32(hi, output + 8, 16);
}

#endif // EN_AVX512_SUPPORT
