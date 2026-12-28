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

// Exact 32-bit EVEX 8x8 forward transform for highbd (10/12-bit).
// Uses 32 YMM registers to avoid the stack spills and out-of-line calls in highbd_fwd_txfm_avx2.c.
static INLINE void transpose_8x8_i32_evex(const __m256i* in, __m256i* out) {
    const __m256i t0 = _mm256_unpacklo_epi32(in[0], in[1]);
    const __m256i t1 = _mm256_unpackhi_epi32(in[0], in[1]);
    const __m256i t2 = _mm256_unpacklo_epi32(in[2], in[3]);
    const __m256i t3 = _mm256_unpackhi_epi32(in[2], in[3]);
    const __m256i t4 = _mm256_unpacklo_epi32(in[4], in[5]);
    const __m256i t5 = _mm256_unpackhi_epi32(in[4], in[5]);
    const __m256i t6 = _mm256_unpacklo_epi32(in[6], in[7]);
    const __m256i t7 = _mm256_unpackhi_epi32(in[6], in[7]);
    const __m256i p0 = _mm256_unpacklo_epi64(t0, t2);
    const __m256i p1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i p2 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i p3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i p4 = _mm256_unpacklo_epi64(t4, t6);
    const __m256i p5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i p6 = _mm256_unpacklo_epi64(t5, t7);
    const __m256i p7 = _mm256_unpackhi_epi64(t5, t7);
    out[0]           = _mm256_permute2x128_si256(p0, p4, 0x20);
    out[1]           = _mm256_permute2x128_si256(p1, p5, 0x20);
    out[2]           = _mm256_permute2x128_si256(p2, p6, 0x20);
    out[3]           = _mm256_permute2x128_si256(p3, p7, 0x20);
    out[4]           = _mm256_permute2x128_si256(p0, p4, 0x31);
    out[5]           = _mm256_permute2x128_si256(p1, p5, 0x31);
    out[6]           = _mm256_permute2x128_si256(p2, p6, 0x31);
    out[7]           = _mm256_permute2x128_si256(p3, p7, 0x31);
}

static INLINE void load_8x8_i32_evex(const int16_t* input, uint32_t stride, __m256i* in, int flipud, int fliplr) {
    const __m128i rev16 = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    for (int i = 0; i < 8; i++) {
        __m128i v = _mm_loadu_si128((const __m128i*)(input + (flipud ? 7 - i : i) * stride));
        if (fliplr) {
            v = _mm_shuffle_epi8(v, rev16);
        }
        in[i] = _mm256_slli_epi32(_mm256_cvtepi16_epi32(v), 2);
    }
}

static INLINE void fdct8x8_i32_evex(const __m256i* in, __m256i* out) {
    const __m256i cospi32  = _mm256_set1_epi32(C32);
    const __m256i cospim32 = _mm256_set1_epi32(-C32);
    const __m256i cospi48  = _mm256_set1_epi32(C48);
    const __m256i cospi16  = _mm256_set1_epi32(C16);
    const __m256i cospi56  = _mm256_set1_epi32(C56);
    const __m256i cospi8   = _mm256_set1_epi32(C8);
    const __m256i cospi24  = _mm256_set1_epi32(C24);
    const __m256i cospi40  = _mm256_set1_epi32(C40);
    const __m256i rnd      = _mm256_set1_epi32(1 << 12);

    const __m256i u0 = _mm256_add_epi32(in[0], in[7]);
    const __m256i v7 = _mm256_sub_epi32(in[0], in[7]);
    const __m256i u1 = _mm256_add_epi32(in[1], in[6]);
    const __m256i u6 = _mm256_sub_epi32(in[1], in[6]);
    const __m256i u2 = _mm256_add_epi32(in[2], in[5]);
    const __m256i u5 = _mm256_sub_epi32(in[2], in[5]);
    const __m256i u3 = _mm256_add_epi32(in[3], in[4]);
    const __m256i v4 = _mm256_sub_epi32(in[3], in[4]);

    const __m256i v0 = _mm256_add_epi32(u0, u3);
    const __m256i v3 = _mm256_sub_epi32(u0, u3);
    const __m256i v1 = _mm256_add_epi32(u1, u2);
    const __m256i v2 = _mm256_sub_epi32(u1, u2);

    const __m256i v5 = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u5, cospim32), _mm256_mullo_epi32(u6, cospi32)), rnd), 13);
    const __m256i v6 = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_sub_epi32(_mm256_mullo_epi32(u5, cospi32), _mm256_mullo_epi32(u6, cospim32)), rnd), 13);

    const __m256i m0 = _mm256_mullo_epi32(v0, cospi32);
    const __m256i m1 = _mm256_mullo_epi32(v1, cospi32);
    out[0]           = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(m0, m1), rnd), 13);
    out[4]           = _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(m0, m1), rnd), 13);

    out[2] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(v2, cospi48), _mm256_mullo_epi32(v3, cospi16)), rnd), 13);
    out[6] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_sub_epi32(_mm256_mullo_epi32(v3, cospi48), _mm256_mullo_epi32(v2, cospi16)), rnd), 13);

    const __m256i u4 = _mm256_add_epi32(v4, v5);
    const __m256i u5b = _mm256_sub_epi32(v4, v5);
    const __m256i u6b = _mm256_sub_epi32(v7, v6);
    const __m256i u7 = _mm256_add_epi32(v7, v6);

    out[1] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u4, cospi56), _mm256_mullo_epi32(u7, cospi8)), rnd), 13);
    out[7] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_sub_epi32(_mm256_mullo_epi32(u7, cospi56), _mm256_mullo_epi32(u4, cospi8)), rnd), 13);
    out[5] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u5b, cospi24), _mm256_mullo_epi32(u6b, cospi40)), rnd),
        13);
    out[3] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_sub_epi32(_mm256_mullo_epi32(u6b, cospi24), _mm256_mullo_epi32(u5b, cospi40)), rnd),
        13);
}

static INLINE void fadst8x8_i32_evex(const __m256i* in, __m256i* out) {
    const __m256i cospi32  = _mm256_set1_epi32(C32);
    const __m256i cospi16  = _mm256_set1_epi32(C16);
    const __m256i cospim16 = _mm256_set1_epi32(-C16);
    const __m256i cospi48  = _mm256_set1_epi32(C48);
    const __m256i cospim48 = _mm256_set1_epi32(-C48);
    const __m256i cospi4   = _mm256_set1_epi32(C4);
    const __m256i cospim4  = _mm256_set1_epi32(-C4);
    const __m256i cospi60  = _mm256_set1_epi32(C60);
    const __m256i cospi20  = _mm256_set1_epi32(C20);
    const __m256i cospim20 = _mm256_set1_epi32(-C20);
    const __m256i cospi44  = _mm256_set1_epi32(C44);
    const __m256i cospi28  = _mm256_set1_epi32(C28);
    const __m256i cospi36  = _mm256_set1_epi32(C36);
    const __m256i cospim36 = _mm256_set1_epi32(-C36);
    const __m256i cospi52  = _mm256_set1_epi32(C52);
    const __m256i cospim52 = _mm256_set1_epi32(-C52);
    const __m256i cospi12  = _mm256_set1_epi32(C12);
    const __m256i rnd      = _mm256_set1_epi32(1 << 12);
    const __m256i zero     = _mm256_setzero_si256();

    __m256i u0 = in[0];
    __m256i u1 = _mm256_sub_epi32(zero, in[7]);
    __m256i u2 = _mm256_sub_epi32(zero, in[3]);
    __m256i u3 = in[4];
    __m256i u4 = _mm256_sub_epi32(zero, in[1]);
    __m256i u5 = in[6];
    __m256i u6 = in[2];
    __m256i u7 = _mm256_sub_epi32(zero, in[5]);

    __m256i x  = _mm256_mullo_epi32(u2, cospi32);
    __m256i y  = _mm256_mullo_epi32(u3, cospi32);
    __m256i v2 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(x, y), rnd), 13);
    __m256i v3 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(x, y), rnd), 13);

    x          = _mm256_mullo_epi32(u6, cospi32);
    y          = _mm256_mullo_epi32(u7, cospi32);
    __m256i v6 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(x, y), rnd), 13);
    __m256i v7 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(x, y), rnd), 13);

    __m256i w0 = _mm256_add_epi32(u0, v2);
    __m256i w1 = _mm256_add_epi32(u1, v3);
    __m256i w2 = _mm256_sub_epi32(u0, v2);
    __m256i w3 = _mm256_sub_epi32(u1, v3);
    __m256i w4 = _mm256_add_epi32(u4, v6);
    __m256i w5 = _mm256_add_epi32(u5, v7);
    __m256i w6 = _mm256_sub_epi32(u4, v6);
    __m256i w7 = _mm256_sub_epi32(u5, v7);

    __m256i v4 = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(w4, cospi16), _mm256_mullo_epi32(w5, cospi48)), rnd), 13);
    __m256i v5 = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(w4, cospi48), _mm256_mullo_epi32(w5, cospim16)), rnd),
        13);
    v6 = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(w6, cospim48), _mm256_mullo_epi32(w7, cospi16)), rnd),
        13);
    v7 = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(w6, cospi16), _mm256_mullo_epi32(w7, cospi48)), rnd), 13);

    u0 = _mm256_add_epi32(w0, v4);
    u1 = _mm256_add_epi32(w1, v5);
    u2 = _mm256_add_epi32(w2, v6);
    u3 = _mm256_add_epi32(w3, v7);
    u4 = _mm256_sub_epi32(w0, v4);
    u5 = _mm256_sub_epi32(w1, v5);
    u6 = _mm256_sub_epi32(w2, v6);
    u7 = _mm256_sub_epi32(w3, v7);

    out[7] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u0, cospi4), _mm256_mullo_epi32(u1, cospi60)), rnd), 13);
    out[0] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u0, cospi60), _mm256_mullo_epi32(u1, cospim4)), rnd), 13);
    out[5] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u2, cospi20), _mm256_mullo_epi32(u3, cospi44)), rnd), 13);
    out[2] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u2, cospi44), _mm256_mullo_epi32(u3, cospim20)), rnd),
        13);
    out[3] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u4, cospi36), _mm256_mullo_epi32(u5, cospi28)), rnd), 13);
    out[4] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u4, cospi28), _mm256_mullo_epi32(u5, cospim36)), rnd),
        13);
    out[1] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u6, cospi52), _mm256_mullo_epi32(u7, cospi12)), rnd), 13);
    out[6] = _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u6, cospi12), _mm256_mullo_epi32(u7, cospim52)), rnd),
        13);
}

static INLINE void store_8x8_i32_evex(const __m256i* in, int32_t* coeff) {
    for (int i = 0; i < 8; i++) {
        _mm256_storeu_si256((__m256i*)(coeff + i * 8), in[i]);
    }
}

static void svt_av1_fwd_txfm2d_8x8_hbd_avx512(int16_t* input, int32_t* coeff, uint32_t stride, TxType tx_type) {
    __m256i       in[8], out[8];
    const __m256i r1 = _mm256_set1_epi32(1);

    if (EB_LIKELY(tx_type == DCT_DCT)) {
        load_8x8_i32_evex(input, stride, in, 0, 0);
        fdct8x8_i32_evex(in, out);
        for (int i = 0; i < 8; i++) {
            out[i] = _mm256_srai_epi32(_mm256_add_epi32(out[i], r1), 1);
        }
        transpose_8x8_i32_evex(out, in);
        fdct8x8_i32_evex(in, out);
        transpose_8x8_i32_evex(out, in);
        store_8x8_i32_evex(in, coeff);
        return;
    }

    int ud_flip = 0, lr_flip = 0;
    int col_mode = 0, row_mode = 0; // 0=DCT, 1=ADST, 2=IDTX
    switch (tx_type) {
    case ADST_DCT:          col_mode = 1; row_mode = 0; break;
    case DCT_ADST:          col_mode = 0; row_mode = 1; break;
    case ADST_ADST:         col_mode = 1; row_mode = 1; break;
    case FLIPADST_DCT:      col_mode = 1; row_mode = 0; ud_flip = 1; break;
    case DCT_FLIPADST:      col_mode = 0; row_mode = 1; lr_flip = 1; break;
    case FLIPADST_FLIPADST: col_mode = 1; row_mode = 1; ud_flip = 1; lr_flip = 1; break;
    case ADST_FLIPADST:     col_mode = 1; row_mode = 1; lr_flip = 1; break;
    case FLIPADST_ADST:     col_mode = 1; row_mode = 1; ud_flip = 1; break;
    case IDTX:              col_mode = 2; row_mode = 2; break;
    case V_DCT:             col_mode = 0; row_mode = 2; break;
    case H_DCT:             col_mode = 2; row_mode = 0; break;
    case V_ADST:            col_mode = 1; row_mode = 2; break;
    case H_ADST:            col_mode = 2; row_mode = 1; break;
    case V_FLIPADST:        col_mode = 1; row_mode = 2; ud_flip = 1; break;
    case H_FLIPADST:        col_mode = 2; row_mode = 1; lr_flip = 1; break;
    default:
        svt_av1_fwd_txfm2d_8x8_avx2(input, coeff, stride, tx_type, EB_TEN_BIT);
        return;
    }

    load_8x8_i32_evex(input, stride, in, ud_flip, lr_flip);
    if (col_mode == 0) {
        fdct8x8_i32_evex(in, out);
    } else if (col_mode == 1) {
        fadst8x8_i32_evex(in, out);
    } else {
        for (int i = 0; i < 8; i++) {
            out[i] = _mm256_slli_epi32(in[i], 1);
        }
    }
    for (int i = 0; i < 8; i++) {
        out[i] = _mm256_srai_epi32(_mm256_add_epi32(out[i], r1), 1);
    }
    if (row_mode == 2) {
        for (int i = 0; i < 8; i++) {
            out[i] = _mm256_slli_epi32(out[i], 1);
        }
        store_8x8_i32_evex(out, coeff);
        return;
    }
    transpose_8x8_i32_evex(out, in);
    if (row_mode == 0) {
        fdct8x8_i32_evex(in, out);
    } else {
        fadst8x8_i32_evex(in, out);
    }
    transpose_8x8_i32_evex(out, in);
    store_8x8_i32_evex(in, coeff);
}

void svt_av1_fwd_txfm2d_8x8_avx512(int16_t* input, int32_t* coeff, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT) {
        svt_av1_fwd_txfm2d_8x8_hbd_avx512(input, coeff, stride, tx_type);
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

// ---------- h_v1.3: 4x4 (all 16 tx_types), 4x8, 8x4, 4x16, 16x4, 8x32, 32x8, 16x16_N4 ----------

// cos_bit = 12 Q2.13 table (identical to cospi_arr(12) / fwd_cospi_arr_q13_avx512[2]).
static const int16_t cospi12_q13[128] = {
    5792, 5792, -5792, -5792, 7568, 3134, -7568, -3134, 8034, 1598, -8034, -1598, 6812, 4552, -6812, -4552,
    8152, 802,  -8152, -802,  7840, 2378, -7840, -2378, 7224, 3862, -7224, -3862, 6332, 5196, -6332, -5196,
    8182, 402,  -8182, -402,  8104, 1202, -8104, -1202, 7946, 1990, -7946, -1990, 7714, 2760, -7714, -2760,
    7406, 3502, -7406, -3502, 7026, 4212, -7026, -4212, 6580, 4880, -6580, -4880, 6070, 5502, -6070, -5502,
    8190, 202,  -8190, -202,  8170, 602,  -8170, -602,  8130, 1002, -8130, -1002, 8072, 1400, -8072, -1400,
    7992, 1794, -7992, -1794, 7896, 2184, -7896, -2184, 7778, 2570, -7778, -2570, 7644, 2948, -7644, -2948,
    7490, 3320, -7490, -3320, 7318, 3684, -7318, -3684, 7128, 4038, -7128, -4038, 6922, 4382, -6922, -4382,
    6698, 4718, -6698, -4718, 6458, 5040, -6458, -5040, 6204, 5350, -6204, -5350, 5934, 5648, -5934, -5648,
};

static const int16_t cospi13_q13[128] = {
    5793, 5793, -5793, -5793, 7568, 3135, -7568, -3135, 8035, 1598, -8035, -1598, 6811, 4551, -6811, -4551,
    8153, 803,  -8153, -803,  7839, 2378, -7839, -2378, 7225, 3862, -7225, -3862, 6333, 5197, -6333, -5197,
    8182, 402,  -8182, -402,  8103, 1202, -8103, -1202, 7946, 1990, -7946, -1990, 7713, 2760, -7713, -2760,
    7405, 3503, -7405, -3503, 7027, 4212, -7027, -4212, 6580, 4880, -6580, -4880, 6070, 5501, -6070, -5501,
    8190, 201,  -8190, -201,  8170, 603,  -8170, -603,  8130, 1003, -8130, -1003, 8071, 1401, -8071, -1401,
    7993, 1795, -7993, -1795, 7895, 2185, -7895, -2185, 7779, 2570, -7779, -2570, 7643, 2948, -7643, -2948,
    7489, 3320, -7489, -3320, 7317, 3683, -7317, -3683, 7128, 4038, -7128, -4038, 6921, 4383, -6921, -4383,
    6698, 4717, -6698, -4717, 6458, 5040, -6458, -5040, 6203, 5351, -6203, -5351, 5933, 5649, -5933, -5649,
};

static INLINE __m128i wp128(const int16_t* w, int a, int b) { return wpair_128(w[a], w[b]); }
static INLINE __m256i wp256(const int16_t* w, int a, int b) { return wpair_256(w[a], w[b]); }
static INLINE __m512i wp512(const int16_t* w, int a, int b) {
    return _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)w[b] << 16) | (uint16_t)w[a]));
}

static INLINE void btf_x32_s(__m512i in0, __m512i in1, __m512i w0, __m512i w1, __m512i* out0, __m512i* out1) {
    const __m512i rnd = _mm512_set1_epi32(1 << 12);
    const __m512i lo  = _mm512_unpacklo_epi16(in0, in1);
    const __m512i hi  = _mm512_unpackhi_epi16(in0, in1);
    const __m512i u0  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(lo, w0), rnd), 13);
    const __m512i u1  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(hi, w0), rnd), 13);
    const __m512i v0  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(lo, w1), rnd), 13);
    const __m512i v1  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(hi, w1), rnd), 13);
    *out0             = _mm512_packs_epi32(u0, u1);
    *out1             = _mm512_packs_epi32(v0, v1);
}

static INLINE void btf_cospi32_x16(__m256i w32, __m256i in0, __m256i in1, __m256i* out0, __m256i* out1) {
    *out0 = _mm256_mulhrs_epi16(_mm256_adds_epi16(in0, in1), w32);
    *out1 = _mm256_mulhrs_epi16(_mm256_subs_epi16(in0, in1), w32);
}

static INLINE void fdct4_x8(const __m128i* in, __m128i* out, const int16_t* cospi) {
    const __m128i s0 = _mm_adds_epi16(in[0], in[3]);
    const __m128i s3 = _mm_subs_epi16(in[0], in[3]);
    const __m128i s1 = _mm_adds_epi16(in[1], in[2]);
    const __m128i s2 = _mm_subs_epi16(in[1], in[2]);
    btf_x8(s0, s1, wp128(cospi, 0, 1), wp128(cospi, 1, 2), &out[0], &out[2]);
    btf_x8(s2, s3, wp128(cospi, 5, 4), wp128(cospi, 6, 5), &out[1], &out[3]);
}

static INLINE void fdct4_x16(const __m256i* in, __m256i* out, const int16_t* cospi) {
    const __m256i s0 = _mm256_adds_epi16(in[0], in[3]);
    const __m256i s3 = _mm256_subs_epi16(in[0], in[3]);
    const __m256i s1 = _mm256_adds_epi16(in[1], in[2]);
    const __m256i s2 = _mm256_subs_epi16(in[1], in[2]);
    btf_x16(s0, s1, wp256(cospi, 0, 1), wp256(cospi, 1, 2), &out[0], &out[2]);
    btf_x16(s2, s3, wp256(cospi, 5, 4), wp256(cospi, 6, 5), &out[1], &out[3]);
}

// sinpi_arr(13) = {0, 2642, 4964, 6689, 7606}
#define S1 2642
#define S2 4964
#define S3 6689
#define S4 7606

static INLINE void fadst4_x8(const __m128i* in, __m128i* out) {
    const __m128i rnd = _mm_set1_epi32(1 << 12);
    const __m128i s01 = _mm_unpacklo_epi16(in[0], in[1]);
    const __m128i s23 = _mm_unpacklo_epi16(in[2], in[3]);
    // Exact 32-bit accumulation matching fadst4x4_sse4_1 on low 4 int16 lanes.
    const __m128i a0 = _mm_madd_epi16(s01, wpair_128(S1, S2)); // in0*S1 + in1*S2
    const __m128i a3 = _mm_madd_epi16(s23, wpair_128(0, S4));  // in3*S4
    const __m128i x0 = _mm_add_epi32(a0, a3);
    const __m128i x2 = _mm_add_epi32(_mm_madd_epi16(s01, wpair_128(S4, -S1)),
                                     _mm_madd_epi16(s23, wpair_128(0, S2)));
    const __m128i x3 = _mm_madd_epi16(s23, wpair_128(S3, 0)); // in2*S3
    const __m128i t7 = _mm_sub_epi16(_mm_add_epi16(in[0], in[1]), in[3]);
    const __m128i x1 = _mm_madd_epi16(_mm_unpacklo_epi16(t7, _mm_setzero_si128()), wpair_128(S3, 0));

    const __m128i y0 = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(x0, x3), rnd), 13);
    const __m128i y1 = _mm_srai_epi32(_mm_add_epi32(x1, rnd), 13);
    const __m128i y2 = _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(x2, x3), rnd), 13);
    const __m128i y3 = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(_mm_sub_epi32(x2, x0), x3), rnd), 13);
    out[0]           = _mm_packs_epi32(y0, y0);
    out[1]           = _mm_packs_epi32(y1, y1);
    out[2]           = _mm_packs_epi32(y2, y2);
    out[3]           = _mm_packs_epi32(y3, y3);
}

static INLINE void transpose_4x4_epi16(const __m128i* in, __m128i* out) {
    const __m128i p0 = _mm_unpacklo_epi16(in[0], in[1]);
    const __m128i p1 = _mm_unpacklo_epi16(in[2], in[3]);
    const __m128i r0 = _mm_unpacklo_epi32(p0, p1);
    const __m128i r1 = _mm_unpackhi_epi32(p0, p1);
    out[0]           = r0;
    out[1]           = _mm_srli_si128(r0, 8);
    out[2]           = r1;
    out[3]           = _mm_srli_si128(r1, 8);
}

static INLINE void fdct8_x8_bit(const __m128i* in, __m128i* out, const int16_t* cospi) {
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
    __m128i       v5, v6;
    btf_x8(u5, u6, wp128(cospi, 2, 1), wp128(cospi, 0, 1), &v5, &v6);
    btf_x8(v0, v1, wp128(cospi, 0, 1), wp128(cospi, 1, 2), &out[0], &out[4]);
    btf_x8(v2, v3, wp128(cospi, 5, 4), wp128(cospi, 6, 5), &out[2], &out[6]);
    const __m128i w4 = _mm_adds_epi16(v4, v5);
    const __m128i w5 = _mm_subs_epi16(v4, v5);
    const __m128i w6 = _mm_subs_epi16(v7, v6);
    const __m128i w7 = _mm_adds_epi16(v7, v6);
    btf_x8(w4, w7, wp128(cospi, 9, 8), wp128(cospi, 10, 9), &out[1], &out[7]);
    btf_x8(w5, w6, wp128(cospi, 12, 13), wp128(cospi, 15, 12), &out[5], &out[3]);
}

static INLINE void fdct8_x16_bit(const __m256i* in, __m256i* out, const int16_t* cospi) {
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
    __m256i       v5, v6;
    btf_x16(u5, u6, wp256(cospi, 2, 1), wp256(cospi, 0, 1), &v5, &v6);
    btf_x16(v0, v1, wp256(cospi, 0, 1), wp256(cospi, 1, 2), &out[0], &out[4]);
    btf_x16(v2, v3, wp256(cospi, 5, 4), wp256(cospi, 6, 5), &out[2], &out[6]);
    const __m256i w4 = _mm256_adds_epi16(v4, v5);
    const __m256i w5 = _mm256_subs_epi16(v4, v5);
    const __m256i w6 = _mm256_subs_epi16(v7, v6);
    const __m256i w7 = _mm256_adds_epi16(v7, v6);
    btf_x16(w4, w7, wp256(cospi, 9, 8), wp256(cospi, 10, 9), &out[1], &out[7]);
    btf_x16(w5, w6, wp256(cospi, 12, 13), wp256(cospi, 15, 12), &out[5], &out[3]);
}

static INLINE void fdct8_x32_bit(const __m512i* in, __m512i* out, const int16_t* cospi) {
    const __m512i u0 = _mm512_adds_epi16(in[0], in[7]);
    const __m512i v7 = _mm512_subs_epi16(in[0], in[7]);
    const __m512i u1 = _mm512_adds_epi16(in[1], in[6]);
    const __m512i u6 = _mm512_subs_epi16(in[1], in[6]);
    const __m512i u2 = _mm512_adds_epi16(in[2], in[5]);
    const __m512i u5 = _mm512_subs_epi16(in[2], in[5]);
    const __m512i u3 = _mm512_adds_epi16(in[3], in[4]);
    const __m512i v4 = _mm512_subs_epi16(in[3], in[4]);
    const __m512i v0 = _mm512_adds_epi16(u0, u3);
    const __m512i v3 = _mm512_subs_epi16(u0, u3);
    const __m512i v1 = _mm512_adds_epi16(u1, u2);
    const __m512i v2 = _mm512_subs_epi16(u1, u2);
    __m512i       v5, v6;
    btf_x32_s(u5, u6, wp512(cospi, 2, 1), wp512(cospi, 0, 1), &v5, &v6);
    btf_x32_s(v0, v1, wp512(cospi, 0, 1), wp512(cospi, 1, 2), &out[0], &out[4]);
    btf_x32_s(v2, v3, wp512(cospi, 5, 4), wp512(cospi, 6, 5), &out[2], &out[6]);
    const __m512i w4 = _mm512_adds_epi16(v4, v5);
    const __m512i w5 = _mm512_subs_epi16(v4, v5);
    const __m512i w6 = _mm512_subs_epi16(v7, v6);
    const __m512i w7 = _mm512_adds_epi16(v7, v6);
    btf_x32_s(w4, w7, wp512(cospi, 9, 8), wp512(cospi, 10, 9), &out[1], &out[7]);
    btf_x32_s(w5, w6, wp512(cospi, 12, 13), wp512(cospi, 15, 12), &out[5], &out[3]);
}

static AOM_FORCE_INLINE void fdct16_x16_bit(const __m256i* input, __m256i* output, const int16_t* cospi) {
    const __m256i  w32 = _mm256_set1_epi16((int16_t)(cospi[0] * 4));
    const int16_t *c32 = cospi + 4 * 0, *c16 = cospi + 4 * 1;
    const int16_t *c8 = cospi + 4 * 2, *c24 = cospi + 4 * 3;
    const int16_t *c4 = cospi + 4 * 4, *c12 = cospi + 4 * 5;
    const int16_t *c20 = cospi + 4 * 6, *c28 = cospi + 4 * 7;
    __m256i        x1[16], x2[16], x3[16], x4[16], x5[16];
    for (int i = 0; i < 8; i++) {
        x1[i]     = _mm256_adds_epi16(input[i], input[15 - i]);
        x1[8 + i] = _mm256_subs_epi16(input[7 - i], input[8 + i]);
    }
    for (int i = 0; i < 4; i++) {
        x2[i]     = _mm256_adds_epi16(x1[i], x1[7 - i]);
        x2[4 + i] = _mm256_subs_epi16(x1[3 - i], x1[4 + i]);
    }
    btf_cospi32_x16(w32, x1[13], x1[10], &x2[13], &x2[10]);
    btf_cospi32_x16(w32, x1[12], x1[11], &x2[12], &x2[11]);
    x3[0] = _mm256_adds_epi16(x2[0], x2[3]);
    x3[1] = _mm256_adds_epi16(x2[1], x2[2]);
    x3[2] = _mm256_subs_epi16(x2[1], x2[2]);
    x3[3] = _mm256_subs_epi16(x2[0], x2[3]);
    btf_cospi32_x16(w32, x2[6], x2[5], &x3[6], &x3[5]);
    for (int i = 0; i < 2; i++) {
        x3[8 + i]  = _mm256_adds_epi16(x1[8 + i], x2[11 - i]);
        x3[10 + i] = _mm256_subs_epi16(x1[9 - i], x2[10 + i]);
        x3[12 + i] = _mm256_subs_epi16(x1[15 - i], x2[12 + i]);
        x3[14 + i] = _mm256_adds_epi16(x1[14 + i], x2[13 - i]);
    }
    btf_x16(x3[0], x3[1], wp256(c32, 0, 1), wp256(c32, 1, 2), &output[0], &output[8]);
    btf_x16(x3[3], x3[2], wp256(c16, 0, 1), wp256(c16, 1, 2), &output[4], &output[12]);
    x4[4] = _mm256_adds_epi16(x2[4], x3[5]);
    x4[5] = _mm256_subs_epi16(x2[4], x3[5]);
    x4[6] = _mm256_subs_epi16(x2[7], x3[6]);
    x4[7] = _mm256_adds_epi16(x2[7], x3[6]);
    btf_x16(x3[14], x3[9], wp256(c16, 0, 1), wp256(c16, 1, 2), &x4[14], &x4[9]);
    btf_x16(x3[13], x3[10], wp256(c16, 1, 2), wp256(c16, 2, 3), &x4[13], &x4[10]);
    btf_x16(x4[7], x4[4], wp256(c8, 0, 1), wp256(c8, 1, 2), &output[2], &output[14]);
    btf_x16(x4[6], x4[5], wp256(c24, 1, 0), wp256(c24, 0, 3), &output[10], &output[6]);
    x5[8]  = _mm256_adds_epi16(x3[8], x4[9]);
    x5[9]  = _mm256_subs_epi16(x3[8], x4[9]);
    x5[10] = _mm256_subs_epi16(x3[11], x4[10]);
    x5[11] = _mm256_adds_epi16(x3[11], x4[10]);
    x5[12] = _mm256_adds_epi16(x3[12], x4[13]);
    x5[13] = _mm256_subs_epi16(x3[12], x4[13]);
    x5[14] = _mm256_subs_epi16(x3[15], x4[14]);
    x5[15] = _mm256_adds_epi16(x3[15], x4[14]);
    btf_x16(x5[15], x5[8], wp256(c4, 0, 1), wp256(c4, 1, 2), &output[1], &output[15]);
    btf_x16(x5[14], x5[9], wp256(c28, 1, 0), wp256(c28, 0, 3), &output[9], &output[7]);
    btf_x16(x5[13], x5[10], wp256(c20, 0, 1), wp256(c20, 1, 2), &output[5], &output[11]);
    btf_x16(x5[12], x5[11], wp256(c12, 1, 0), wp256(c12, 0, 3), &output[13], &output[3]);
}

static INLINE void fdct32_x8_bit(const __m128i* input, __m128i* output, const int16_t* cospi) {
    const __m128i  w32 = _mm_set1_epi16((int16_t)(cospi[0] * 4));
    const int16_t *c32 = cospi + 4 * 0, *c16 = cospi + 4 * 1;
    const int16_t *c8 = cospi + 4 * 2, *c24 = cospi + 4 * 3;
    const int16_t *c4 = cospi + 4 * 4, *c12 = cospi + 4 * 5;
    const int16_t *c20 = cospi + 4 * 6, *c28 = cospi + 4 * 7;
    const int16_t *c2 = cospi + 4 * 8, *c6 = cospi + 4 * 9;
    const int16_t *c10 = cospi + 4 * 10, *c14 = cospi + 4 * 11;
    const int16_t *c18 = cospi + 4 * 12, *c22 = cospi + 4 * 13;
    const int16_t *c26 = cospi + 4 * 14, *c30 = cospi + 4 * 15;
    __m128i        x1[32], x2[32], x3[32], x4[32], x5[32], x6[32], x7[32];

    for (int i = 0; i < 16; i++) {
        x1[i]      = _mm_adds_epi16(input[i], input[31 - i]);
        x1[16 + i] = _mm_subs_epi16(input[15 - i], input[16 + i]);
    }
    for (int i = 0; i < 8; i++) {
        x2[i]     = _mm_adds_epi16(x1[i], x1[15 - i]);
        x2[8 + i] = _mm_subs_epi16(x1[7 - i], x1[8 + i]);
    }
    for (int i = 0; i < 4; i++) {
        btf_cospi32_x8(w32, x1[27 - i], x1[20 + i], &x2[27 - i], &x2[20 + i]);
    }
    for (int i = 0; i < 4; i++) {
        x3[i]     = _mm_adds_epi16(x2[i], x2[7 - i]);
        x3[4 + i] = _mm_subs_epi16(x2[3 - i], x2[4 + i]);
    }
    btf_cospi32_x8(w32, x2[13], x2[10], &x3[13], &x3[10]);
    btf_cospi32_x8(w32, x2[12], x2[11], &x3[12], &x3[11]);
    for (int i = 0; i < 4; i++) {
        x3[16 + i] = _mm_adds_epi16(x1[16 + i], x2[23 - i]);
        x3[20 + i] = _mm_subs_epi16(x1[19 - i], x2[20 + i]);
        x3[24 + i] = _mm_subs_epi16(x1[31 - i], x2[24 + i]);
        x3[28 + i] = _mm_adds_epi16(x1[28 + i], x2[27 - i]);
    }
    x4[0] = _mm_adds_epi16(x3[0], x3[3]);
    x4[1] = _mm_adds_epi16(x3[1], x3[2]);
    x4[2] = _mm_subs_epi16(x3[1], x3[2]);
    x4[3] = _mm_subs_epi16(x3[0], x3[3]);
    btf_cospi32_x8(w32, x3[6], x3[5], &x4[6], &x4[5]);
    for (int i = 0; i < 2; i++) {
        x4[8 + i]  = _mm_adds_epi16(x2[8 + i], x3[11 - i]);
        x4[10 + i] = _mm_subs_epi16(x2[9 - i], x3[10 + i]);
        x4[12 + i] = _mm_subs_epi16(x2[15 - i], x3[12 + i]);
        x4[14 + i] = _mm_adds_epi16(x2[14 + i], x3[13 - i]);
    }
    btf_x8(x3[29], x3[18], wp128(c16, 0, 1), wp128(c16, 1, 2), &x4[29], &x4[18]);
    btf_x8(x3[28], x3[19], wp128(c16, 0, 1), wp128(c16, 1, 2), &x4[28], &x4[19]);
    btf_x8(x3[27], x3[20], wp128(c16, 1, 2), wp128(c16, 2, 3), &x4[27], &x4[20]);
    btf_x8(x3[26], x3[21], wp128(c16, 1, 2), wp128(c16, 2, 3), &x4[26], &x4[21]);

    btf_x8(x4[0], x4[1], wp128(c32, 0, 1), wp128(c32, 1, 2), &output[0], &output[16]);
    btf_x8(x4[3], x4[2], wp128(c16, 0, 1), wp128(c16, 1, 2), &output[8], &output[24]);
    x5[4] = _mm_adds_epi16(x3[4], x4[5]);
    x5[5] = _mm_subs_epi16(x3[4], x4[5]);
    x5[6] = _mm_subs_epi16(x3[7], x4[6]);
    x5[7] = _mm_adds_epi16(x3[7], x4[6]);
    btf_x8(x4[14], x4[9], wp128(c16, 0, 1), wp128(c16, 1, 2), &x5[14], &x5[9]);
    btf_x8(x4[13], x4[10], wp128(c16, 1, 2), wp128(c16, 2, 3), &x5[13], &x5[10]);
    for (int g = 16; g <= 24; g += 8) {
        for (int i = 0; i < 2; i++) {
            x5[g + 0 + i] = _mm_adds_epi16(x3[g + 0 + i], x4[g + 3 - i]);
            x5[g + 2 + i] = _mm_subs_epi16(x3[g + 1 - i], x4[g + 2 + i]);
            x5[g + 4 + i] = _mm_subs_epi16(x3[g + 7 - i], x4[g + 4 + i]);
            x5[g + 6 + i] = _mm_adds_epi16(x3[g + 6 + i], x4[g + 5 - i]);
        }
    }

    btf_x8(x5[7], x5[4], wp128(c8, 0, 1), wp128(c8, 1, 2), &output[4], &output[28]);
    btf_x8(x5[6], x5[5], wp128(c24, 1, 0), wp128(c24, 0, 3), &output[20], &output[12]);
    x6[8]  = _mm_adds_epi16(x4[8], x5[9]);
    x6[9]  = _mm_subs_epi16(x4[8], x5[9]);
    x6[10] = _mm_subs_epi16(x4[11], x5[10]);
    x6[11] = _mm_adds_epi16(x4[11], x5[10]);
    x6[12] = _mm_adds_epi16(x4[12], x5[13]);
    x6[13] = _mm_subs_epi16(x4[12], x5[13]);
    x6[14] = _mm_subs_epi16(x4[15], x5[14]);
    x6[15] = _mm_adds_epi16(x4[15], x5[14]);
    btf_x8(x5[30], x5[17], wp128(c8, 0, 1), wp128(c8, 1, 2), &x6[30], &x6[17]);
    btf_x8(x5[29], x5[18], wp128(c8, 1, 2), wp128(c8, 2, 3), &x6[29], &x6[18]);
    btf_x8(x5[26], x5[21], wp128(c24, 1, 0), wp128(c24, 0, 3), &x6[26], &x6[21]);
    btf_x8(x5[25], x5[22], wp128(c24, 0, 3), wp128(c24, 3, 2), &x6[25], &x6[22]);

    btf_x8(x6[15], x6[8], wp128(c4, 0, 1), wp128(c4, 1, 2), &output[2], &output[30]);
    btf_x8(x6[14], x6[9], wp128(c28, 1, 0), wp128(c28, 0, 3), &output[18], &output[14]);
    btf_x8(x6[13], x6[10], wp128(c20, 0, 1), wp128(c20, 1, 2), &output[10], &output[22]);
    btf_x8(x6[12], x6[11], wp128(c12, 1, 0), wp128(c12, 0, 3), &output[26], &output[6]);
    for (int g = 16; g <= 28; g += 4) {
        x7[g + 0] = _mm_adds_epi16(x5[g + 0], x6[g + 1]);
        x7[g + 1] = _mm_subs_epi16(x5[g + 0], x6[g + 1]);
        x7[g + 2] = _mm_subs_epi16(x5[g + 3], x6[g + 2]);
        x7[g + 3] = _mm_adds_epi16(x5[g + 3], x6[g + 2]);
    }

    btf_x8(x7[31], x7[16], wp128(c2, 0, 1), wp128(c2, 1, 2), &output[1], &output[31]);
    btf_x8(x7[30], x7[17], wp128(c30, 1, 0), wp128(c30, 0, 3), &output[17], &output[15]);
    btf_x8(x7[29], x7[18], wp128(c18, 0, 1), wp128(c18, 1, 2), &output[9], &output[23]);
    btf_x8(x7[28], x7[19], wp128(c14, 1, 0), wp128(c14, 0, 3), &output[25], &output[7]);
    btf_x8(x7[27], x7[20], wp128(c10, 0, 1), wp128(c10, 1, 2), &output[5], &output[27]);
    btf_x8(x7[26], x7[21], wp128(c22, 1, 0), wp128(c22, 0, 3), &output[21], &output[11]);
    btf_x8(x7[25], x7[22], wp128(c26, 0, 1), wp128(c26, 1, 2), &output[13], &output[19]);
    btf_x8(x7[24], x7[23], wp128(c6, 1, 0), wp128(c6, 0, 3), &output[29], &output[3]);
}

void svt_av1_fwd_txfm2d_4x4_avx512(int16_t* input, int32_t* coeff, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT) {
        svt_av1_fwd_txfm2d_4x4_sse4_1(input, coeff, stride, tx_type, bd);
        return;
    }
    int ud_flip = 0, lr_flip = 0;
    int col_mode = 0, row_mode = 0;
    switch (tx_type) {
    case DCT_DCT:           break;
    case ADST_DCT:          col_mode = 1; row_mode = 0; break;
    case DCT_ADST:          col_mode = 0; row_mode = 1; break;
    case ADST_ADST:         col_mode = 1; row_mode = 1; break;
    case FLIPADST_DCT:      col_mode = 1; row_mode = 0; ud_flip = 1; break;
    case DCT_FLIPADST:      col_mode = 0; row_mode = 1; lr_flip = 1; break;
    case FLIPADST_FLIPADST: col_mode = 1; row_mode = 1; ud_flip = 1; lr_flip = 1; break;
    case ADST_FLIPADST:     col_mode = 1; row_mode = 1; lr_flip = 1; break;
    case FLIPADST_ADST:     col_mode = 1; row_mode = 1; ud_flip = 1; break;
    case IDTX:              col_mode = 2; row_mode = 2; break;
    case V_DCT:             col_mode = 0; row_mode = 2; break;
    case H_DCT:             col_mode = 2; row_mode = 0; break;
    case V_ADST:            col_mode = 1; row_mode = 2; break;
    case H_ADST:            col_mode = 2; row_mode = 1; break;
    case V_FLIPADST:        col_mode = 1; row_mode = 2; ud_flip = 1; break;
    case H_FLIPADST:        col_mode = 2; row_mode = 1; lr_flip = 1; break;
    default:
        svt_av1_fwd_txfm2d_4x4_sse4_1(input, coeff, stride, tx_type, bd);
        return;
    }

    __m128i       in[4], out[4];
    const __m128i rev = _mm_setr_epi8(6, 7, 4, 5, 2, 3, 0, 1, 8, 9, 10, 11, 12, 13, 14, 15);
    for (int r = 0; r < 4; r++) {
        __m128i v = _mm_slli_epi16(_mm_loadl_epi64((const __m128i*)(input + r * stride)), 2);
        if (lr_flip) v = _mm_shuffle_epi8(v, rev);
        in[ud_flip ? (3 - r) : r] = v;
    }
    if (col_mode == 0) fdct4_x8(in, out, cospi13_q13);
    else if (col_mode == 1) fadst4_x8(in, out);
    else for (int i = 0; i < 4; i++) out[i] = round_shift_sqrt2_x8(in[i]);
    transpose_4x4_epi16(out, in);

    if (row_mode == 0) fdct4_x8(in, out, cospi13_q13);
    else if (row_mode == 1) fadst4_x8(in, out);
    else for (int i = 0; i < 4; i++) out[i] = round_shift_sqrt2_x8(in[i]);
    transpose_4x4_epi16(out, in);

    for (int r = 0; r < 4; r++) {
        _mm_storeu_si128((__m128i*)(coeff + r * 4), _mm_cvtepi16_epi32(in[r]));
    }
}

void svt_av1_fwd_txfm2d_4x8_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        svt_av1_fwd_txfm2d_4x8_avx2(input, output, stride, tx_type, bd);
        return;
    }
    __m128i       in[8], cb[8], t[8];
    const __m128i r1 = _mm_set1_epi16(1);
    for (int r = 0; r < 8; r++) {
        in[r] = _mm_slli_epi16(_mm_loadl_epi64((const __m128i*)(input + r * stride)), 2);
    }
    fdct8_x8_bit(in, cb, cospi13_q13);
    for (int r = 0; r < 8; r++) {
        cb[r] = _mm_srai_epi16(_mm_adds_epi16(cb[r], r1), 1);
    }
    transpose_8x8_epi16(cb, t);
    fdct4_x8(t, cb, cospi13_q13);
    for (int i = 0; i < 4; i++) {
        cb[i] = round_shift_sqrt2_x8(cb[i]);
    }
    t[4] = t[5] = t[6] = t[7] = _mm_setzero_si128();
    t[0] = cb[0]; t[1] = cb[1]; t[2] = cb[2]; t[3] = cb[3];
    transpose_8x8_epi16(t, cb);
    for (int r = 0; r < 8; r++) {
        _mm_storeu_si128((__m128i*)(output + r * 4), _mm_cvtepi16_epi32(cb[r]));
    }
}

void svt_av1_fwd_txfm2d_8x4_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        svt_av1_fwd_txfm2d_8x4_avx2(input, output, stride, tx_type, bd);
        return;
    }
    __m128i       in[8], cb[8], t[8];
    const __m128i r1 = _mm_set1_epi16(1);
    for (int r = 0; r < 4; r++) {
        in[r] = _mm_slli_epi16(_mm_loadu_si128((const __m128i*)(input + r * stride)), 2);
    }
    fdct4_x8(in, cb, cospi13_q13);
    for (int r = 0; r < 4; r++) {
        cb[r] = _mm_srai_epi16(_mm_adds_epi16(cb[r], r1), 1);
    }
    cb[4] = cb[5] = cb[6] = cb[7] = _mm_setzero_si128();
    transpose_8x8_epi16(cb, t);
    fdct8_x8_bit(t, cb, cospi13_q13);
    for (int i = 0; i < 8; i++) {
        cb[i] = round_shift_sqrt2_x8(cb[i]);
    }
    transpose_8x8_epi16(cb, t);
    for (int r = 0; r < 4; r++) {
        _mm256_storeu_si256((__m256i*)(output + r * 8), _mm256_cvtepi16_epi32(t[r]));
    }
}

void svt_av1_fwd_txfm2d_4x16_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        svt_av1_fwd_txfm2d_4x16_avx2(input, output, stride, tx_type, bd);
        return;
    }
    __m128i       in[16], cb[16], t0[8], t1[8];
    const __m128i r1 = _mm_set1_epi16(1);
    for (int r = 0; r < 16; r++) {
        in[r] = _mm_slli_epi16(_mm_loadl_epi64((const __m128i*)(input + r * stride)), 2);
    }
    fdct16_x8(in, cb);
    for (int r = 0; r < 16; r++) {
        cb[r] = _mm_srai_epi16(_mm_adds_epi16(cb[r], r1), 1);
    }
    transpose_8x8_epi16(cb, t0);
    transpose_8x8_epi16(cb + 8, t1);
    __m256i rin[4], rout[4];
    for (int i = 0; i < 4; i++) {
        rin[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(t0[i]), t1[i], 1);
    }
    fdct4_x16(rin, rout, cospi12_q13);
    for (int i = 0; i < 4; i++) {
        t0[i] = _mm256_castsi256_si128(rout[i]);
        t1[i] = _mm256_extracti128_si256(rout[i], 1);
    }
    for (int i = 4; i < 8; i++) {
        t0[i] = t1[i] = _mm_setzero_si128();
    }
    transpose_8x8_epi16(t0, cb);
    transpose_8x8_epi16(t1, cb + 8);
    for (int r = 0; r < 16; r++) {
        _mm_storeu_si128((__m128i*)(output + r * 4), _mm_cvtepi16_epi32(cb[r]));
    }
}

void svt_av1_fwd_txfm2d_16x4_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        svt_av1_fwd_txfm2d_16x4_avx2(input, output, stride, tx_type, bd);
        return;
    }
    __m256i       in[4], cb[4];
    const __m256i r1 = _mm256_set1_epi16(1);
    for (int r = 0; r < 4; r++) {
        in[r] = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(input + r * stride)), 2);
    }
    fdct4_x16(in, cb, cospi13_q13);
    for (int r = 0; r < 4; r++) {
        cb[r] = _mm256_srai_epi16(_mm256_adds_epi16(cb[r], r1), 1);
    }
    __m128i lo[8], hi[8], rin[16], rout[16];
    for (int r = 0; r < 4; r++) {
        lo[r] = _mm256_castsi256_si128(cb[r]);
        hi[r] = _mm256_extracti128_si256(cb[r], 1);
    }
    for (int r = 4; r < 8; r++) {
        lo[r] = hi[r] = _mm_setzero_si128();
    }
    transpose_8x8_epi16(lo, rin);
    transpose_8x8_epi16(hi, rin + 8);
    fdct16_x8(rin, rout);
    transpose_8x8_epi16(rout, lo);
    transpose_8x8_epi16(rout + 8, hi);
    for (int r = 0; r < 4; r++) {
        _mm256_storeu_si256((__m256i*)(output + r * 16 + 0), _mm256_cvtepi16_epi32(lo[r]));
        _mm256_storeu_si256((__m256i*)(output + r * 16 + 8), _mm256_cvtepi16_epi32(hi[r]));
    }
}

void svt_av1_fwd_txfm2d_8x32_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        svt_av1_fwd_txfm2d_8x32_avx2(input, output, stride, tx_type, bd);
        return;
    }
    __m128i       in[32], cb[32];
    const __m128i r2 = _mm_set1_epi16(2);
    for (int r = 0; r < 32; r++) {
        in[r] = _mm_slli_epi16(_mm_loadu_si128((const __m128i*)(input + r * stride)), 2);
    }
    fdct32_x8_bit(in, cb, cospi12_q13);
    for (int r = 0; r < 32; r++) {
        cb[r] = _mm_srai_epi16(_mm_adds_epi16(cb[r], r2), 2);
    }
    __m128i t[4][8];
    for (int b = 0; b < 4; b++) {
        transpose_8x8_epi16(cb + b * 8, t[b]);
    }
    __m512i rin[8], rout[8];
    for (int i = 0; i < 8; i++) {
        const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(t[0][i]), t[1][i], 1);
        const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(t[2][i]), t[3][i], 1);
        rin[i]           = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    }
    fdct8_x32_bit(rin, rout, cospi12_q13);
    for (int i = 0; i < 8; i++) {
        const __m256i lo = _mm512_castsi512_si256(rout[i]);
        const __m256i hi = _mm512_extracti64x4_epi64(rout[i], 1);
        t[0][i]          = _mm256_castsi256_si128(lo);
        t[1][i]          = _mm256_extracti128_si256(lo, 1);
        t[2][i]          = _mm256_castsi256_si128(hi);
        t[3][i]          = _mm256_extracti128_si256(hi, 1);
    }
    for (int b = 0; b < 4; b++) {
        transpose_8x8_epi16(t[b], cb + b * 8);
        store_8x8_s32(cb + b * 8, output + b * 64, 8);
    }
}

void svt_av1_fwd_txfm2d_32x8_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        svt_av1_fwd_txfm2d_32x8_avx2(input, output, stride, tx_type, bd);
        return;
    }
    __m512i       in[8], cb[8];
    const __m512i r2 = _mm512_set1_epi16(2);
    for (int r = 0; r < 8; r++) {
        in[r] = _mm512_slli_epi16(_mm512_loadu_si512((const __m512i*)(input + r * stride)), 2);
    }
    fdct8_x32_bit(in, cb, cospi13_q13);
    for (int r = 0; r < 8; r++) {
        cb[r] = _mm512_srai_epi16(_mm512_adds_epi16(cb[r], r2), 2);
    }
    __m128i t[4][8], rin[32], rout[32];
    for (int r = 0; r < 8; r++) {
        const __m256i lo = _mm512_castsi512_si256(cb[r]);
        const __m256i hi = _mm512_extracti64x4_epi64(cb[r], 1);
        t[0][r]          = _mm256_castsi256_si128(lo);
        t[1][r]          = _mm256_extracti128_si256(lo, 1);
        t[2][r]          = _mm256_castsi256_si128(hi);
        t[3][r]          = _mm256_extracti128_si256(hi, 1);
    }
    for (int b = 0; b < 4; b++) {
        transpose_8x8_epi16(t[b], rin + b * 8);
    }
    fdct32_x8_bit(rin, rout, cospi12_q13);
    for (int b = 0; b < 4; b++) {
        transpose_8x8_epi16(rout + b * 8, t[b]);
        store_8x8_s32(t[b], output + b * 8, 32);
    }
}

static INLINE void btf_cospi32_x8_bit(__m128i w32, __m128i in0, __m128i in1, __m128i* out0, __m128i* out1) {
    *out0 = _mm_mulhrs_epi16(_mm_adds_epi16(in0, in1), w32);
    *out1 = _mm_mulhrs_epi16(_mm_subs_epi16(in0, in1), w32);
}

static INLINE void fdct16_x8_bit(const __m128i* input, __m128i* output, const int16_t* cospi) {
    const __m128i  w32 = _mm_set1_epi16((int16_t)(cospi[0] * 4));
    const int16_t *c32 = cospi + 4 * 0, *c16 = cospi + 4 * 1;
    const int16_t *c8 = cospi + 4 * 2, *c24 = cospi + 4 * 3;
    const int16_t *c4 = cospi + 4 * 4, *c12 = cospi + 4 * 5;
    const int16_t *c20 = cospi + 4 * 6, *c28 = cospi + 4 * 7;
    __m128i        x1[16], x2[16], x3[16], x4[16], x5[16];
    for (int i = 0; i < 8; i++) {
        x1[i]     = _mm_adds_epi16(input[i], input[15 - i]);
        x1[8 + i] = _mm_subs_epi16(input[7 - i], input[8 + i]);
    }
    for (int i = 0; i < 4; i++) {
        x2[i]     = _mm_adds_epi16(x1[i], x1[7 - i]);
        x2[4 + i] = _mm_subs_epi16(x1[3 - i], x1[4 + i]);
    }
    btf_cospi32_x8_bit(w32, x1[13], x1[10], &x2[13], &x2[10]);
    btf_cospi32_x8_bit(w32, x1[12], x1[11], &x2[12], &x2[11]);
    x3[0] = _mm_adds_epi16(x2[0], x2[3]);
    x3[1] = _mm_adds_epi16(x2[1], x2[2]);
    x3[2] = _mm_subs_epi16(x2[1], x2[2]);
    x3[3] = _mm_subs_epi16(x2[0], x2[3]);
    btf_cospi32_x8_bit(w32, x2[6], x2[5], &x3[6], &x3[5]);
    for (int i = 0; i < 2; i++) {
        x3[8 + i]  = _mm_adds_epi16(x1[8 + i], x2[11 - i]);
        x3[10 + i] = _mm_subs_epi16(x1[9 - i], x2[10 + i]);
        x3[12 + i] = _mm_subs_epi16(x1[15 - i], x2[12 + i]);
        x3[14 + i] = _mm_adds_epi16(x1[14 + i], x2[13 - i]);
    }
    btf_x8(x3[0], x3[1], wp128(c32, 0, 1), wp128(c32, 1, 2), &output[0], &output[8]);
    btf_x8(x3[3], x3[2], wp128(c16, 0, 1), wp128(c16, 1, 2), &output[4], &output[12]);
    x4[4] = _mm_adds_epi16(x2[4], x3[5]);
    x4[5] = _mm_subs_epi16(x2[4], x3[5]);
    x4[6] = _mm_subs_epi16(x2[7], x3[6]);
    x4[7] = _mm_adds_epi16(x2[7], x3[6]);
    btf_x8(x3[14], x3[9], wp128(c16, 0, 1), wp128(c16, 1, 2), &x4[14], &x4[9]);
    btf_x8(x3[13], x3[10], wp128(c16, 1, 2), wp128(c16, 2, 3), &x4[13], &x4[10]);
    btf_x8(x4[7], x4[4], wp128(c8, 0, 1), wp128(c8, 1, 2), &output[2], &output[14]);
    btf_x8(x4[6], x4[5], wp128(c24, 1, 0), wp128(c24, 0, 3), &output[10], &output[6]);
    x5[8]  = _mm_adds_epi16(x3[8], x4[9]);
    x5[9]  = _mm_subs_epi16(x3[8], x4[9]);
    x5[10] = _mm_subs_epi16(x3[11], x4[10]);
    x5[11] = _mm_adds_epi16(x3[11], x4[10]);
    x5[12] = _mm_adds_epi16(x3[12], x4[13]);
    x5[13] = _mm_subs_epi16(x3[12], x4[13]);
    x5[14] = _mm_subs_epi16(x3[15], x4[14]);
    x5[15] = _mm_adds_epi16(x3[15], x4[14]);
    btf_x8(x5[15], x5[8], wp128(c4, 0, 1), wp128(c4, 1, 2), &output[1], &output[15]);
    btf_x8(x5[14], x5[9], wp128(c28, 1, 0), wp128(c28, 0, 3), &output[9], &output[7]);
    btf_x8(x5[13], x5[10], wp128(c20, 0, 1), wp128(c20, 1, 2), &output[5], &output[11]);
    btf_x8(x5[12], x5[11], wp128(c12, 1, 0), wp128(c12, 0, 3), &output[13], &output[3]);
}

void svt_av1_fwd_txfm2d_8x8_N4_avx512(int16_t* input, int32_t* coeff, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        svt_av1_fwd_txfm2d_8x8_N4_avx2(input, coeff, stride, tx_type, bd);
        return;
    }
    __m128i       in[8], cb[8], rin[8], rout[8];
    const __m128i r1 = _mm_set1_epi16(1);
    const __m128i z  = _mm_setzero_si128();
    load_8x8_s16(input, stride, in, 0, 0);
    fdct8_x8(in, cb);
    // 8x8_N4 only writes the top-left 2x2 coefficients (write_buffer_8x8_N4).
    const __m128i c0 = _mm_srai_epi16(_mm_adds_epi16(cb[0], r1), 1);
    const __m128i c1 = _mm_srai_epi16(_mm_adds_epi16(cb[1], r1), 1);
    const __m128i p0 = _mm_unpacklo_epi16(c0, c1); // [c0[0], c1[0], c0[1], c1[1], c0[2], c1[2], c0[3], c1[3]]
    const __m128i p1 = _mm_unpackhi_epi16(c0, c1); // [c0[4], c1[4], c0[5], c1[5], c0[6], c1[6], c0[7], c1[7]]
    rin[0]           = p0;
    rin[1]           = _mm_srli_si128(p0, 4);
    rin[2]           = _mm_srli_si128(p0, 8);
    rin[3]           = _mm_srli_si128(p0, 12);
    rin[4]           = p1;
    rin[5]           = _mm_srli_si128(p1, 4);
    rin[6]           = _mm_srli_si128(p1, 8);
    rin[7]           = _mm_srli_si128(p1, 12);
    (void)z;
    fdct8_x8(rin, rout);
    const __m128i o01 = _mm_cvtepi16_epi32(_mm_unpacklo_epi16(rout[0], rout[1])); // [r0c0, r1c0, r0c1, r1c1]
    const __m512i z512 = _mm512_setzero_si512();
    _mm512_storeu_si512((__m512i*)(coeff + 0), z512);
    _mm512_storeu_si512((__m512i*)(coeff + 16), z512);
    _mm512_storeu_si512((__m512i*)(coeff + 32), z512);
    _mm512_storeu_si512((__m512i*)(coeff + 48), z512);
    _mm_storel_epi64((__m128i*)(coeff + 0), o01);
    _mm_storeh_pi((__m64*)(coeff + 8), _mm_castsi128_ps(o01));
}

// h_v2.12: 4-lane (low 64-bit) butterflies for pruned N4 row pass where lanes 4..7 are unused.
static INLINE void btf_x4_both(__m128i in0, __m128i in1, __m128i w0, __m128i w1, __m128i* out0, __m128i* out1) {
    const __m128i rnd = _mm_set1_epi32(1 << 12);
    const __m128i lo  = _mm_unpacklo_epi16(in0, in1);
    const __m128i u0  = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(lo, w0), rnd), 13);
    const __m128i v0  = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(lo, w1), rnd), 13);
    *out0             = _mm_packs_epi32(u0, u0);
    *out1             = _mm_packs_epi32(v0, v0);
}

static INLINE __m128i btf_x4_one(__m128i in0, __m128i in1, __m128i w0) {
    const __m128i rnd = _mm_set1_epi32(1 << 12);
    const __m128i lo  = _mm_unpacklo_epi16(in0, in1);
    const __m128i u0  = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(lo, w0), rnd), 13);
    return _mm_packs_epi32(u0, u0);
}

// h_v2.12: Pruned 16-bit 16x16 forward DCT computing ONLY outputs 0..3 (for N4 4x4 top-left quarter).
static INLINE void fdct16_x16_n4_bit(const __m256i* input, __m256i* output, const int16_t* cospi) {
    const __m256i  w32 = _mm256_set1_epi16((int16_t)(cospi[0] * 4));
    const int16_t *c32 = cospi + 4 * 0, *c16 = cospi + 4 * 1;
    const int16_t *c8 = cospi + 4 * 2;
    const int16_t *c4 = cospi + 4 * 4, *c12 = cospi + 4 * 5;
    __m256i        x1[16], x2[16], x3[16], x4[16], x5[16], drop;
    for (int i = 0; i < 8; i++) {
        x1[i]     = _mm256_adds_epi16(input[i], input[15 - i]);
        x1[8 + i] = _mm256_subs_epi16(input[7 - i], input[8 + i]);
    }
    for (int i = 0; i < 4; i++) {
        x2[i]     = _mm256_adds_epi16(x1[i], x1[7 - i]);
        x2[4 + i] = _mm256_subs_epi16(x1[3 - i], x1[4 + i]);
    }
    btf_cospi32_x16(w32, x1[13], x1[10], &x2[13], &x2[10]);
    btf_cospi32_x16(w32, x1[12], x1[11], &x2[12], &x2[11]);
    x3[0] = _mm256_adds_epi16(x2[0], x2[3]);
    x3[1] = _mm256_adds_epi16(x2[1], x2[2]);
    btf_cospi32_x16(w32, x2[6], x2[5], &x3[6], &x3[5]);
    x3[8]  = _mm256_adds_epi16(x1[8], x2[11]);
    x3[9]  = _mm256_adds_epi16(x1[9], x2[10]);
    x3[10] = _mm256_subs_epi16(x1[9], x2[10]);
    x3[11] = _mm256_subs_epi16(x1[8], x2[11]);
    x3[12] = _mm256_subs_epi16(x1[15], x2[12]);
    x3[13] = _mm256_subs_epi16(x1[14], x2[13]);
    x3[14] = _mm256_adds_epi16(x1[14], x2[13]);
    x3[15] = _mm256_adds_epi16(x1[15], x2[12]);
    // Only output[0] needed from (x3[0], x3[1]); output[4,8,12] are unused.
    btf_x16(x3[0], x3[1], wp256(c32, 0, 1), wp256(c32, 1, 2), &output[0], &drop);
    x4[4] = _mm256_adds_epi16(x2[4], x3[5]);
    x4[7] = _mm256_adds_epi16(x2[7], x3[6]);
    btf_x16(x3[14], x3[9], wp256(c16, 0, 1), wp256(c16, 1, 2), &x4[14], &x4[9]);
    btf_x16(x3[13], x3[10], wp256(c16, 1, 2), wp256(c16, 2, 3), &x4[13], &x4[10]);
    btf_x16(x4[7], x4[4], wp256(c8, 0, 1), wp256(c8, 1, 2), &output[2], &drop);
    x5[8]  = _mm256_adds_epi16(x3[8], x4[9]);
    x5[11] = _mm256_adds_epi16(x3[11], x4[10]);
    x5[12] = _mm256_adds_epi16(x3[12], x4[13]);
    x5[15] = _mm256_adds_epi16(x3[15], x4[14]);
    btf_x16(x5[15], x5[8], wp256(c4, 0, 1), wp256(c4, 1, 2), &output[1], &drop);
    btf_x16(x5[12], x5[11], wp256(c12, 1, 0), wp256(c12, 0, 3), &drop, &output[3]);
}

static INLINE void fdct16_x8_n4_bit(const __m128i* input, __m128i* output, const int16_t* cospi) {
    const __m128i  w32 = _mm_set1_epi16((int16_t)(cospi[0] * 4));
    const int16_t *c32 = cospi + 4 * 0, *c16 = cospi + 4 * 1;
    const int16_t *c8 = cospi + 4 * 2;
    const int16_t *c4 = cospi + 4 * 4, *c12 = cospi + 4 * 5;
    __m128i        x1[16], x2[16], x3[16], x4[16], x5[16];
    for (int i = 0; i < 8; i++) {
        x1[i]     = _mm_adds_epi16(input[i], input[15 - i]);
        x1[8 + i] = _mm_subs_epi16(input[7 - i], input[8 + i]);
    }
    for (int i = 0; i < 4; i++) {
        x2[i]     = _mm_adds_epi16(x1[i], x1[7 - i]);
        x2[4 + i] = _mm_subs_epi16(x1[3 - i], x1[4 + i]);
    }
    btf_cospi32_x8_bit(w32, x1[13], x1[10], &x2[13], &x2[10]);
    btf_cospi32_x8_bit(w32, x1[12], x1[11], &x2[12], &x2[11]);
    x3[0] = _mm_adds_epi16(x2[0], x2[3]);
    x3[1] = _mm_adds_epi16(x2[1], x2[2]);
    btf_cospi32_x8_bit(w32, x2[6], x2[5], &x3[6], &x3[5]);
    x3[8]  = _mm_adds_epi16(x1[8], x2[11]);
    x3[9]  = _mm_adds_epi16(x1[9], x2[10]);
    x3[10] = _mm_subs_epi16(x1[9], x2[10]);
    x3[11] = _mm_subs_epi16(x1[8], x2[11]);
    x3[12] = _mm_subs_epi16(x1[15], x2[12]);
    x3[13] = _mm_subs_epi16(x1[14], x2[13]);
    x3[14] = _mm_adds_epi16(x1[14], x2[13]);
    x3[15] = _mm_adds_epi16(x1[15], x2[12]);
    output[0] = btf_x4_one(x3[0], x3[1], wp128(c32, 0, 1));
    x4[4]     = _mm_adds_epi16(x2[4], x3[5]);
    x4[7]     = _mm_adds_epi16(x2[7], x3[6]);
    btf_x4_both(x3[14], x3[9], wp128(c16, 0, 1), wp128(c16, 1, 2), &x4[14], &x4[9]);
    btf_x4_both(x3[13], x3[10], wp128(c16, 1, 2), wp128(c16, 2, 3), &x4[13], &x4[10]);
    output[2] = btf_x4_one(x4[7], x4[4], wp128(c8, 0, 1));
    x5[8]     = _mm_adds_epi16(x3[8], x4[9]);
    x5[11]    = _mm_adds_epi16(x3[11], x4[10]);
    x5[12]    = _mm_adds_epi16(x3[12], x4[13]);
    x5[15]    = _mm_adds_epi16(x3[15], x4[14]);
    output[1] = btf_x4_one(x5[15], x5[8], wp128(c4, 0, 1));
    output[3] = btf_x4_one(x5[12], x5[11], wp128(c12, 0, 3));
}

static INLINE void transpose_4x8_to_8x4_epi16(const __m128i r[4], __m128i out[8]) {
    const __m128i t01l = _mm_unpacklo_epi16(r[0], r[1]);
    const __m128i t01h = _mm_unpackhi_epi16(r[0], r[1]);
    const __m128i t23l = _mm_unpacklo_epi16(r[2], r[3]);
    const __m128i t23h = _mm_unpackhi_epi16(r[2], r[3]);
    const __m128i u0   = _mm_unpacklo_epi32(t01l, t23l);
    const __m128i u1   = _mm_unpackhi_epi32(t01l, t23l);
    const __m128i u2   = _mm_unpacklo_epi32(t01h, t23h);
    const __m128i u3   = _mm_unpackhi_epi32(t01h, t23h);
    out[0]             = u0;
    out[1]             = _mm_srli_si128(u0, 8);
    out[2]             = u1;
    out[3]             = _mm_srli_si128(u1, 8);
    out[4]             = u2;
    out[5]             = _mm_srli_si128(u2, 8);
    out[6]             = u3;
    out[7]             = _mm_srli_si128(u3, 8);
}

void svt_av1_fwd_txfm2d_16x16_N4_sub_dct_avx512(const uint8_t* __restrict__ src, uint32_t src_stride,
                                                const uint8_t* __restrict__ pred, uint32_t pred_stride,
                                                int32_t* __restrict__ coeff) {
    __m256i        in[16], cb[4];
    const __m256i  r2  = _mm256_set1_epi16(2);
    const size_t   ss  = src_stride;
    const size_t   ps  = pred_stride;
    const size_t   ss2 = ss * 2;
    const size_t   ps2 = ps * 2;
    const uint8_t* sp0 = src;
    const uint8_t* sp1 = src + ss;
    const uint8_t* pp0 = pred;
    const uint8_t* pp1 = pred + ps;
    for (int r = 0; r < 16; r += 2) {
        const __m256i s0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)sp0));
        const __m256i s1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)sp1));
        const __m256i p0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)pp0));
        const __m256i p1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)pp1));
        in[r]            = _mm256_slli_epi16(_mm256_sub_epi16(s0, p0), 2);
        in[r + 1]        = _mm256_slli_epi16(_mm256_sub_epi16(s1, p1), 2);
        sp0 += ss2;
        sp1 += ss2;
        pp0 += ps2;
        pp1 += ps2;
    }
    fdct16_x16_n4_bit(in, cb, cospi13_q13);
    __m128i lo[4], hi[4], rin[16], rout[4];
    for (int r = 0; r < 4; r++) {
        const __m256i v = _mm256_srai_epi16(_mm256_adds_epi16(cb[r], r2), 2);
        lo[r]           = _mm256_castsi256_si128(v);
        hi[r]           = _mm256_extracti128_si256(v, 1);
    }
    transpose_4x8_to_8x4_epi16(lo, rin);
    transpose_4x8_to_8x4_epi16(hi, rin + 8);
    fdct16_x8_n4_bit(rin, rout, cospi12_q13);
    // Transpose top-left 4x4 of rout[0..3] and write rows 0..3 (cols 4..15 zeroed, single 64B store/row).
    const __m128i t01 = _mm_unpacklo_epi16(rout[0], rout[1]);
    const __m128i t23 = _mm_unpacklo_epi16(rout[2], rout[3]);
    const __m128i u0  = _mm_unpacklo_epi32(t01, t23);
    const __m128i u1  = _mm_unpackhi_epi32(t01, t23);
    _mm512_storeu_si512((__m512i*)(coeff + 0 * 16), _mm512_zextsi128_si512(_mm_cvtepi16_epi32(u0)));
    _mm512_storeu_si512((__m512i*)(coeff + 1 * 16),
                        _mm512_zextsi128_si512(_mm_cvtepi16_epi32(_mm_srli_si128(u0, 8))));
    _mm512_storeu_si512((__m512i*)(coeff + 2 * 16), _mm512_zextsi128_si512(_mm_cvtepi16_epi32(u1)));
    _mm512_storeu_si512((__m512i*)(coeff + 3 * 16),
                        _mm512_zextsi128_si512(_mm_cvtepi16_epi32(_mm_srli_si128(u1, 8))));
}

static INLINE void transpose_16x16_s16_avx512(__m256i buf[16]) {
    __m128i tl[8], tr[8], bl[8], br[8];
    __m128i tlo[8], tro[8], blo[8], bro[8];
    for (int i = 0; i < 8; i++) {
        tl[i] = _mm256_castsi256_si128(buf[i]);
        tr[i] = _mm256_extracti128_si256(buf[i], 1);
        bl[i] = _mm256_castsi256_si128(buf[i + 8]);
        br[i] = _mm256_extracti128_si256(buf[i + 8], 1);
    }
    transpose_8x8_epi16(tl, tlo);
    transpose_8x8_epi16(tr, tro);
    transpose_8x8_epi16(bl, blo);
    transpose_8x8_epi16(br, bro);
    for (int i = 0; i < 8; i++) {
        buf[i]     = _mm256_inserti128_si256(_mm256_castsi128_si256(tlo[i]), blo[i], 1);
        buf[i + 8] = _mm256_inserti128_si256(_mm256_castsi128_si256(tro[i]), bro[i], 1);
    }
}

// Replaces AVX2 svt_lbd_fwd_txfm2d_16x16_dct_avx2 (499 SIGPROF samples, 37 stack spills).
void svt_lbd_fwd_txfm2d_16x16_dct_avx512(int16_t* input, int32_t* coeff, uint32_t stride) {
    __m256i       buf[16];
    const __m256i r2 = _mm256_set1_epi16(2);
    for (int r = 0; r < 16; r++) {
        buf[r] = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(input + r * stride)), 2);
    }
    fdct16_x16_bit(buf, buf, cospi13_q13);
    for (int r = 0; r < 16; r++) {
        buf[r] = _mm256_srai_epi16(_mm256_add_epi16(buf[r], r2), 2);
    }
    transpose_16x16_s16_avx512(buf);
    fdct16_x16_bit(buf, buf, cospi12_q13);
    transpose_16x16_s16_avx512(buf);
    for (int r = 0; r < 16; r++) {
        _mm512_storeu_si512((__m512i*)(coeff + r * 16), _mm512_cvtepi16_epi32(buf[r]));
    }
}

void svt_av1_fwd_txfm2d_16x16_N4_avx512(int16_t* input, int32_t* coeff, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        svt_av1_fwd_txfm2d_16x16_N4_avx2(input, coeff, stride, tx_type, bd);
        return;
    }
    __m256i       in[16], cb[4];
    const __m256i r2 = _mm256_set1_epi16(2);
    for (int r = 0; r < 16; r++) {
        in[r] = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(input + r * stride)), 2);
    }
    fdct16_x16_n4_bit(in, cb, cospi13_q13);
    __m128i lo[4], hi[4], rin[16], rout[4];
    for (int r = 0; r < 4; r++) {
        const __m256i v = _mm256_srai_epi16(_mm256_adds_epi16(cb[r], r2), 2);
        lo[r]           = _mm256_castsi256_si128(v);
        hi[r]           = _mm256_extracti128_si256(v, 1);
    }
    transpose_4x8_to_8x4_epi16(lo, rin);
    transpose_4x8_to_8x4_epi16(hi, rin + 8);
    fdct16_x8_n4_bit(rin, rout, cospi12_q13);
    const __m128i t01 = _mm_unpacklo_epi16(rout[0], rout[1]);
    const __m128i t23 = _mm_unpacklo_epi16(rout[2], rout[3]);
    const __m128i u0  = _mm_unpacklo_epi32(t01, t23);
    const __m128i u1  = _mm_unpackhi_epi32(t01, t23);
    _mm512_storeu_si512((__m512i*)(coeff + 0 * 16), _mm512_zextsi128_si512(_mm_cvtepi16_epi32(u0)));
    _mm512_storeu_si512((__m512i*)(coeff + 1 * 16),
                        _mm512_zextsi128_si512(_mm_cvtepi16_epi32(_mm_srli_si128(u0, 8))));
    _mm512_storeu_si512((__m512i*)(coeff + 2 * 16), _mm512_zextsi128_si512(_mm_cvtepi16_epi32(u1)));
    _mm512_storeu_si512((__m512i*)(coeff + 3 * 16),
                        _mm512_zextsi128_si512(_mm_cvtepi16_epi32(_mm_srli_si128(u1, 8))));
    const __m512i z = _mm512_setzero_si512();
    for (int r = 4; r < 16; r++) {
        _mm512_storeu_si512((__m512i*)(coeff + r * 16), z);
    }
}

void svt_lbd_fwd_txfm2d_32x32_N4_dct_avx512(int16_t* input, int32_t* output, uint32_t stride);
void svt_av1_fwd_txfm2d_32x32_N4_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        svt_av1_fwd_txfm2d_32x32_N4_avx2(input, output, stride, tx_type, bd);
        return;
    }
    svt_lbd_fwd_txfm2d_32x32_N4_dct_avx512(input, output, stride);
}

// ---------- h_v1.4: non-DCT 8x16 / 16x8 / 4x8 / 8x4 in int16 ----------

static INLINE void fidtx16_x8(const __m128i* in, __m128i* out) {
    // Matches fidtx16x8_avx2: round_shift(x * (2 * NEW_SQRT2), 12).
    const __m128i zero = _mm_setzero_si128();
    const __m128i w    = _mm_set1_epi32(2 * NEW_SQRT2);
    const __m128i rnd  = _mm_set1_epi32(1 << (NEW_SQRT2_BITS - 1));
    for (int i = 0; i < 16; i++) {
        const __m128i lo = _mm_madd_epi16(_mm_unpacklo_epi16(in[i], zero), w);
        const __m128i hi = _mm_madd_epi16(_mm_unpackhi_epi16(in[i], zero), w);
        out[i]           = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(lo, rnd), NEW_SQRT2_BITS),
                                           _mm_srai_epi32(_mm_add_epi32(hi, rnd), NEW_SQRT2_BITS));
    }
}

static INLINE void fadst16_x8(const __m128i* in, __m128i* out, const int16_t* cospi) {
    const __m128i  zero = _mm_setzero_si128();
    const int16_t *c32 = cospi + 4 * 0, *c16 = cospi + 4 * 1;
    const int16_t *c8 = cospi + 4 * 2, *c24 = cospi + 4 * 3;
    const int16_t *c2 = cospi + 4 * 8, *c6 = cospi + 4 * 9;
    const int16_t *c10 = cospi + 4 * 10, *c14 = cospi + 4 * 11;
    const int16_t *c18 = cospi + 4 * 12, *c22 = cospi + 4 * 13;
    const int16_t *c26 = cospi + 4 * 14, *c30 = cospi + 4 * 15;
    __m128i        u[16], v[16];

    u[0]  = in[0];
    u[1]  = _mm_sub_epi16(zero, in[15]);
    u[2]  = _mm_sub_epi16(zero, in[7]);
    u[3]  = in[8];
    u[4]  = _mm_sub_epi16(zero, in[3]);
    u[5]  = in[12];
    u[6]  = in[4];
    u[7]  = _mm_sub_epi16(zero, in[11]);
    u[8]  = _mm_sub_epi16(zero, in[1]);
    u[9]  = in[14];
    u[10] = in[6];
    u[11] = _mm_sub_epi16(zero, in[9]);
    u[12] = in[2];
    u[13] = _mm_sub_epi16(zero, in[13]);
    u[14] = _mm_sub_epi16(zero, in[5]);
    u[15] = in[10];

    v[0] = u[0]; v[1] = u[1];
    btf_x8(u[2], u[3], wp128(c32, 0, 1), wp128(c32, 1, 2), &v[2], &v[3]);
    v[4] = u[4]; v[5] = u[5];
    btf_x8(u[6], u[7], wp128(c32, 0, 1), wp128(c32, 1, 2), &v[6], &v[7]);
    v[8] = u[8]; v[9] = u[9];
    btf_x8(u[10], u[11], wp128(c32, 0, 1), wp128(c32, 1, 2), &v[10], &v[11]);
    v[12] = u[12]; v[13] = u[13];
    btf_x8(u[14], u[15], wp128(c32, 0, 1), wp128(c32, 1, 2), &v[14], &v[15]);

    for (int g = 0; g < 16; g += 4) {
        u[g + 0] = _mm_adds_epi16(v[g + 0], v[g + 2]);
        u[g + 1] = _mm_adds_epi16(v[g + 1], v[g + 3]);
        u[g + 2] = _mm_subs_epi16(v[g + 0], v[g + 2]);
        u[g + 3] = _mm_subs_epi16(v[g + 1], v[g + 3]);
    }

    for (int g = 0; g < 16; g += 8) {
        v[g + 0] = u[g + 0]; v[g + 1] = u[g + 1]; v[g + 2] = u[g + 2]; v[g + 3] = u[g + 3];
        btf_x8(u[g + 4], u[g + 5], wp128(c16, 0, 1), wp128(c16, 1, 2), &v[g + 4], &v[g + 5]);
        btf_x8(u[g + 6], u[g + 7], wp128(c16, 3, 0), wp128(c16, 0, 1), &v[g + 6], &v[g + 7]);
    }

    for (int g = 0; g < 16; g += 8) {
        for (int i = 0; i < 4; i++) {
            u[g + i]     = _mm_adds_epi16(v[g + i], v[g + 4 + i]);
            u[g + 4 + i] = _mm_subs_epi16(v[g + i], v[g + 4 + i]);
        }
    }

    for (int i = 0; i < 8; i++) v[i] = u[i];
    btf_x8(u[8], u[9], wp128(c8, 0, 1), wp128(c8, 1, 2), &v[8], &v[9]);
    btf_x8(u[10], u[11], wp128(c24, 1, 0), wp128(c24, 0, 3), &v[10], &v[11]);
    btf_x8(u[12], u[13], wp128(c8, 3, 0), wp128(c8, 0, 1), &v[12], &v[13]);
    btf_x8(u[14], u[15], wp128(c24, 2, 1), wp128(c24, 1, 0), &v[14], &v[15]);

    for (int i = 0; i < 8; i++) {
        u[i]     = _mm_adds_epi16(v[i], v[8 + i]);
        u[8 + i] = _mm_subs_epi16(v[i], v[8 + i]);
    }

    btf_x8(u[0], u[1], wp128(c2, 0, 1), wp128(c2, 1, 2), &v[0], &v[1]);
    btf_x8(u[2], u[3], wp128(c10, 0, 1), wp128(c10, 1, 2), &v[2], &v[3]);
    btf_x8(u[4], u[5], wp128(c18, 0, 1), wp128(c18, 1, 2), &v[4], &v[5]);
    btf_x8(u[6], u[7], wp128(c26, 0, 1), wp128(c26, 1, 2), &v[6], &v[7]);
    btf_x8(u[8], u[9], wp128(c30, 1, 0), wp128(c30, 0, 3), &v[8], &v[9]);
    btf_x8(u[10], u[11], wp128(c22, 1, 0), wp128(c22, 0, 3), &v[10], &v[11]);
    btf_x8(u[12], u[13], wp128(c14, 1, 0), wp128(c14, 0, 3), &v[12], &v[13]);
    btf_x8(u[14], u[15], wp128(c6, 1, 0), wp128(c6, 0, 3), &v[14], &v[15]);

    out[0] = v[1];  out[1] = v[14]; out[2] = v[3];  out[3] = v[12];
    out[4] = v[5];  out[5] = v[10]; out[6] = v[7];  out[7] = v[8];
    out[8] = v[9];  out[9] = v[6];  out[10] = v[11]; out[11] = v[4];
    out[12] = v[13]; out[13] = v[2]; out[14] = v[15]; out[15] = v[0];
}

static INLINE void decode_tx_type_modes(TxType tx_type, int* col_mode, int* row_mode, int* ud_flip, int* lr_flip) {
    *col_mode = 0; *row_mode = 0; *ud_flip = 0; *lr_flip = 0;
    switch (tx_type) {
    case DCT_DCT:           break;
    case ADST_DCT:          *col_mode = 1; *row_mode = 0; break;
    case DCT_ADST:          *col_mode = 0; *row_mode = 1; break;
    case ADST_ADST:         *col_mode = 1; *row_mode = 1; break;
    case FLIPADST_DCT:      *col_mode = 1; *row_mode = 0; *ud_flip = 1; break;
    case DCT_FLIPADST:      *col_mode = 0; *row_mode = 1; *lr_flip = 1; break;
    case FLIPADST_FLIPADST: *col_mode = 1; *row_mode = 1; *ud_flip = 1; *lr_flip = 1; break;
    case ADST_FLIPADST:     *col_mode = 1; *row_mode = 1; *lr_flip = 1; break;
    case FLIPADST_ADST:     *col_mode = 1; *row_mode = 1; *ud_flip = 1; break;
    case IDTX:              *col_mode = 2; *row_mode = 2; break;
    case V_DCT:             *col_mode = 0; *row_mode = 2; break;
    case H_DCT:             *col_mode = 2; *row_mode = 0; break;
    case V_ADST:            *col_mode = 1; *row_mode = 2; break;
    case H_ADST:            *col_mode = 2; *row_mode = 1; break;
    case V_FLIPADST:        *col_mode = 1; *row_mode = 2; *ud_flip = 1; break;
    case H_FLIPADST:        *col_mode = 2; *row_mode = 1; *lr_flip = 1; break;
    default:                *col_mode = -1; break;
    }
}

void svt_av1_fwd_txfm2d_8x16_all_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT) {
        svt_av1_fwd_txfm2d_8x16_avx2(input, output, stride, tx_type, bd);
        return;
    }
    if (EB_LIKELY(tx_type == DCT_DCT)) {
        svt_av1_fwd_txfm2d_8x16_avx512(input, output, stride, tx_type, bd);
        return;
    }
    int col_mode, row_mode, ud_flip, lr_flip;
    decode_tx_type_modes(tx_type, &col_mode, &row_mode, &ud_flip, &lr_flip);
    if (col_mode < 0) {
        svt_av1_fwd_txfm2d_8x16_avx2(input, output, stride, tx_type, bd);
        return;
    }
    const __m128i rev = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m128i r2  = _mm_set1_epi16(2);
    __m128i       in[16], cb[16], t0[8], t1[8];
    for (int r = 0; r < 16; r++) {
        __m128i v = _mm_slli_epi16(_mm_loadu_si128((const __m128i*)(input + r * stride)), 2);
        if (lr_flip) v = _mm_shuffle_epi8(v, rev);
        in[ud_flip ? (15 - r) : r] = v;
    }
    if (col_mode == 0)      fdct16_x8(in, cb);
    else if (col_mode == 1) fadst16_x8(in, cb, cospi13_q13);
    else                    fidtx16_x8(in, cb);
    for (int r = 0; r < 16; r++) {
        cb[r] = _mm_srai_epi16(_mm_adds_epi16(cb[r], r2), 2);
    }
    transpose_8x8_epi16(cb, t0);
    transpose_8x8_epi16(cb + 8, t1);
    __m128i o0[8], o1[8];
    if (row_mode == 0)      { fdct8_x8(t0, o0);  fdct8_x8(t1, o1); }
    else if (row_mode == 1) { fadst8_x8(t0, o0); fadst8_x8(t1, o1); }
    else                    { fidtx8_x8(t0, o0); fidtx8_x8(t1, o1); }
    transpose_8x8_epi16(o0, t0);
    transpose_8x8_epi16(o1, t1);
    for (int i = 0; i < 8; i++) {
        t0[i] = round_shift_sqrt2_x8(t0[i]);
        t1[i] = round_shift_sqrt2_x8(t1[i]);
    }
    store_8x8_s32(t0, output, 8);
    store_8x8_s32(t1, output + 64, 8);
}

void svt_av1_fwd_txfm2d_16x8_all_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type, uint8_t bd) {
    if (bd != EB_EIGHT_BIT) {
        svt_av1_fwd_txfm2d_16x8_avx2(input, output, stride, tx_type, bd);
        return;
    }
    if (EB_LIKELY(tx_type == DCT_DCT)) {
        svt_av1_fwd_txfm2d_16x8_avx512(input, output, stride, tx_type, bd);
        return;
    }
    int col_mode, row_mode, ud_flip, lr_flip;
    decode_tx_type_modes(tx_type, &col_mode, &row_mode, &ud_flip, &lr_flip);
    if (col_mode < 0) {
        svt_av1_fwd_txfm2d_16x8_avx2(input, output, stride, tx_type, bd);
        return;
    }
    const __m128i r2 = _mm_set1_epi16(2);
    __m128i       in0[8], in1[8], c0[8], c1[8], rin[16], rout[16];
    for (int r = 0; r < 8; r++) {
        const int dst = ud_flip ? (7 - r) : r;
        in0[dst]      = _mm_slli_epi16(_mm_loadu_si128((const __m128i*)(input + r * stride + 0)), 2);
        in1[dst]      = _mm_slli_epi16(_mm_loadu_si128((const __m128i*)(input + r * stride + 8)), 2);
    }
    if (col_mode == 0)      { fdct8_x8(in0, c0);  fdct8_x8(in1, c1); }
    else if (col_mode == 1) { fadst8_x8(in0, c0); fadst8_x8(in1, c1); }
    else                    { fidtx8_x8(in0, c0); fidtx8_x8(in1, c1); }
    for (int r = 0; r < 8; r++) {
        c0[r] = _mm_srai_epi16(_mm_adds_epi16(c0[r], r2), 2);
        c1[r] = _mm_srai_epi16(_mm_adds_epi16(c1[r], r2), 2);
    }
    if (lr_flip) {
        __m128i rev[16];
        transpose_8x8_epi16(c0, rev);
        transpose_8x8_epi16(c1, rev + 8);
        for (int i = 0; i < 16; i++) rin[15 - i] = rev[i];
    } else {
        transpose_8x8_epi16(c0, rin);
        transpose_8x8_epi16(c1, rin + 8);
    }
    if (row_mode == 0)      fdct16_x8(rin, rout);
    else if (row_mode == 1) fadst16_x8(rin, rout, cospi13_q13);
    else                    fidtx16_x8(rin, rout);
    for (int i = 0; i < 16; i++) {
        rout[i] = round_shift_sqrt2_x8(rout[i]);
    }
    transpose_8x8_epi16(rout, c0);
    transpose_8x8_epi16(rout + 8, c1);
    store_8x8_s32(c0, output, 16);
    store_8x8_s32(c1, output + 8, 16);
}

// Zero-spill AVX-512 pack (int32 -> int16 saturating) + 16x16 transpose helpers for dav1d_inv_txfm_add.
static INLINE void pack_transpose_16x16_block_avx512(const int32_t* src, uint32_t src_stride, int16_t* dst,
                                                     uint32_t dst_stride) {
    __m256i tmp[16];
    for (int i = 0; i < 16; i++) {
        tmp[i] = _mm512_cvtsepi32_epi16(_mm512_loadu_si512((const __m512i*)(src + i * src_stride)));
    }
    transpose_16x16_s16_avx512(tmp);
    for (int i = 0; i < 16; i++) {
        _mm256_storeu_si256((__m256i*)(dst + i * dst_stride), tmp[i]);
    }
}

void svt_pack_and_transpose_16x16_avx512(const int32_t* dqcoeff_32, int16_t* dqcoeff_16) {
    pack_transpose_16x16_block_avx512(dqcoeff_32, 16, dqcoeff_16, 16);
}

void svt_pack_and_transpose_32x32_avx512(const int32_t* dqcoeff_32, int16_t* dqcoeff_16) {
    pack_transpose_16x16_block_avx512(dqcoeff_32, 32, dqcoeff_16, 32);
    pack_transpose_16x16_block_avx512(dqcoeff_32 + 16, 32, dqcoeff_16 + 16 * 32, 32);
    pack_transpose_16x16_block_avx512(dqcoeff_32 + 16 * 32, 32, dqcoeff_16 + 16, 32);
    pack_transpose_16x16_block_avx512(dqcoeff_32 + 16 * 32 + 16, 32, dqcoeff_16 + 16 * 32 + 16, 32);
}

void svt_pack_and_transpose_16x32_avx512(const int32_t* dqcoeff_32, int16_t* dqcoeff_16) {
    pack_transpose_16x16_block_avx512(dqcoeff_32, 16, dqcoeff_16, 32);
    pack_transpose_16x16_block_avx512(dqcoeff_32 + 16 * 16, 16, dqcoeff_16 + 16, 32);
}

void svt_pack_and_transpose_32x16_avx512(const int32_t* dqcoeff_32, int16_t* dqcoeff_16) {
    pack_transpose_16x16_block_avx512(dqcoeff_32, 32, dqcoeff_16, 16);
    pack_transpose_16x16_block_avx512(dqcoeff_32 + 16, 32, dqcoeff_16 + 16 * 16, 16);
}

// h_v2.29: True 16-bit, eob-pruned AVX-512VL-BW-VNNI TX_16X16 DCT_DCT 8-bit inverse transform.
// Uses all 32 YMM registers (zero stack spills), vpdpwssd fused butterfly+round, exact 16-bit
// pmulhrsw(8192/2048) shifts, and eob<=10 (4x4) / eob<=36 (8x8) pruning.
// Fuses load/transpose/idct/add/clip/store (skips 2KB dqcoeff_16 stack buf & dst_r->dst_w copy).
__attribute__((target("avx512bw,avx512vl,avx512vnni")))
static AOM_FORCE_INLINE void idct16_btf_vnni(__m256i x0, __m256i x1, int16_t c0, int16_t c1, int16_t c2, int16_t c3,
                                             const __m256i r2048, __m256i* o0, __m256i* o1) {
    // o0 = (c0*x0 + c1*x1 + 2048) >> 12 ; o1 = (c2*x0 + c3*x1 + 2048) >> 12
    const __m256i lo  = _mm256_unpacklo_epi16(x0, x1);
    const __m256i hi  = _mm256_unpackhi_epi16(x0, x1);
    const __m256i w0  = _mm256_set1_epi32((int32_t)(uint16_t)c0 | ((int32_t)(uint16_t)c1 << 16));
    const __m256i w1  = _mm256_set1_epi32((int32_t)(uint16_t)c2 | ((int32_t)(uint16_t)c3 << 16));
    const __m256i t0l = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(lo, w0), r2048), 12);
    const __m256i t0h = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(hi, w0), r2048), 12);
    const __m256i t1l = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(lo, w1), r2048), 12);
    const __m256i t1h = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(hi, w1), r2048), 12);
    *o0               = _mm256_packs_epi32(t0l, t0h);
    *o1               = _mm256_packs_epi32(t1l, t1h);
}

__attribute__((target("avx512bw,avx512vl,avx512vnni")))
static AOM_FORCE_INLINE void idct16_1d_vnni(__m256i* x) {
    const __m256i r2048 = _mm256_set1_epi32(2048);
    // Even half (IDCT8_1D on x[0,2,4,6,8,10,12,14])
    __m256i t4, t5, t6, t7, s0, s1, s2, s3;
    idct16_btf_vnni(x[2], x[14], 799, -4017, 4017, 799, r2048, &t4, &t7);
    idct16_btf_vnni(x[10], x[6], 3406, -2276, 2276, 3406, r2048, &t5, &t6);
    idct16_btf_vnni(x[0], x[8], 2896, 2896, 2896, -2896, r2048, &s0, &s1);
    idct16_btf_vnni(x[4], x[12], 1567, -3784, 3784, 1567, r2048, &s2, &s3);
    const __m256i s4 = _mm256_adds_epi16(t4, t5);
    __m256i       s5 = _mm256_subs_epi16(t4, t5);
    __m256i       s6 = _mm256_subs_epi16(t7, t6);
    const __m256i s7 = _mm256_adds_epi16(t7, t6);
    const __m256i e0 = _mm256_adds_epi16(s0, s3);
    const __m256i e1 = _mm256_adds_epi16(s1, s2);
    const __m256i e2 = _mm256_subs_epi16(s1, s2);
    const __m256i e3 = _mm256_subs_epi16(s0, s3);
    __m256i       e5, e6;
    idct16_btf_vnni(s5, s6, -2896, 2896, 2896, 2896, r2048, &e5, &e6);
    const __m256i ev0 = _mm256_adds_epi16(e0, s7);
    const __m256i ev1 = _mm256_adds_epi16(e1, e6);
    const __m256i ev2 = _mm256_adds_epi16(e2, e5);
    const __m256i ev3 = _mm256_adds_epi16(e3, s4);
    const __m256i ev4 = _mm256_subs_epi16(e3, s4);
    const __m256i ev5 = _mm256_subs_epi16(e2, e5);
    const __m256i ev6 = _mm256_subs_epi16(e1, e6);
    const __m256i ev7 = _mm256_subs_epi16(e0, s7);

    // Odd half (IDCT16_1D_ODDHALF on x[1,3,5,7,9,11,13,15])
    __m256i a8, a9, a10, a11, a12, a13, a14, a15;
    idct16_btf_vnni(x[1], x[15], 401, -4076, 4076, 401, r2048, &a8, &a15);
    idct16_btf_vnni(x[9], x[7], 3166, -2598, 2598, 3166, r2048, &a9, &a14);
    idct16_btf_vnni(x[5], x[11], 1931, -3612, 3612, 1931, r2048, &a10, &a13);
    idct16_btf_vnni(x[13], x[3], 3920, -1189, 1189, 3920, r2048, &a11, &a12);
    const __m256i b8  = _mm256_adds_epi16(a8, a9);
    const __m256i b9  = _mm256_subs_epi16(a8, a9);
    const __m256i b10 = _mm256_subs_epi16(a11, a10);
    const __m256i b11 = _mm256_adds_epi16(a10, a11);
    const __m256i b12 = _mm256_adds_epi16(a12, a13);
    const __m256i b13 = _mm256_subs_epi16(a12, a13);
    const __m256i b14 = _mm256_subs_epi16(a15, a14);
    const __m256i b15 = _mm256_adds_epi16(a14, a15);
    __m256i       c9, c10, c13, c14;
    idct16_btf_vnni(b9, b14, -3784, 1567, 1567, 3784, r2048, &c9, &c14);
    idct16_btf_vnni(b10, b13, -1567, -3784, -3784, 1567, r2048, &c10, &c13);
    const __m256i d8  = _mm256_adds_epi16(b8, b11);
    const __m256i d9  = _mm256_adds_epi16(c9, c10);
    const __m256i d10 = _mm256_subs_epi16(c9, c10);
    const __m256i d11 = _mm256_subs_epi16(b8, b11);
    const __m256i d12 = _mm256_subs_epi16(b15, b12);
    const __m256i d13 = _mm256_subs_epi16(c14, c13);
    const __m256i d14 = _mm256_adds_epi16(c13, c14);
    const __m256i d15 = _mm256_adds_epi16(b12, b15);
    __m256i       u10, u11, u12, u13;
    idct16_btf_vnni(d10, d13, -2896, 2896, 2896, 2896, r2048, &u10, &u13);
    idct16_btf_vnni(d11, d12, -2896, 2896, 2896, 2896, r2048, &u11, &u12);

    x[0]  = _mm256_adds_epi16(ev0, d15);
    x[1]  = _mm256_adds_epi16(ev1, d14);
    x[2]  = _mm256_adds_epi16(ev2, u13);
    x[3]  = _mm256_adds_epi16(ev3, u12);
    x[4]  = _mm256_adds_epi16(ev4, u11);
    x[5]  = _mm256_adds_epi16(ev5, u10);
    x[6]  = _mm256_adds_epi16(ev6, d9);
    x[7]  = _mm256_adds_epi16(ev7, d8);
    x[8]  = _mm256_subs_epi16(ev7, d8);
    x[9]  = _mm256_subs_epi16(ev6, d9);
    x[10] = _mm256_subs_epi16(ev5, u10);
    x[11] = _mm256_subs_epi16(ev4, u11);
    x[12] = _mm256_subs_epi16(ev3, u12);
    x[13] = _mm256_subs_epi16(ev2, u13);
    x[14] = _mm256_subs_epi16(ev1, d14);
    x[15] = _mm256_subs_epi16(ev0, d15);
}

// Half-zero butterfly: x1 == 0, computes o0 = (c0*x0 + 2048)>>12, o1 = (c2*x0 + 2048)>>12.
// Exact for all int16_t x0 and |c| <= 4095: pmulhrsw(x0, c*8) == (((x0*c*8)>>14)+1)>>1 == (x0*c+2048)>>12.
__attribute__((target("avx512bw,avx512vl,avx512vnni")))
static AOM_FORCE_INLINE void idct16_btf1_vnni(__m256i x0, int16_t c0, int16_t c2, const __m256i r2048,
                                              __m256i* o0, __m256i* o1) {
    (void)r2048;
    *o0 = _mm256_mulhrs_epi16(x0, _mm256_set1_epi16((int16_t)(c0 * 8)));
    *o1 = _mm256_mulhrs_epi16(x0, _mm256_set1_epi16((int16_t)(c2 * 8)));
}

// Pruned 16-pt IDCT when x[8..15] == 0 (for eob <= 36 / 8x8 top-left).
__attribute__((target("avx512bw,avx512vl,avx512vnni")))
static AOM_FORCE_INLINE void idct16_1d_8nz_vnni(__m256i* x) {
    const __m256i r2048 = _mm256_set1_epi32(2048);
    __m256i       t4, t5, t6, t7, s0, s1, s2, s3;
    idct16_btf1_vnni(x[2], 799, 4017, r2048, &t4, &t7);
    idct16_btf1_vnni(x[6], -2276, 3406, r2048, &t5, &t6);
    idct16_btf1_vnni(x[0], 2896, 2896, r2048, &s0, &s1);
    idct16_btf1_vnni(x[4], 1567, 3784, r2048, &s2, &s3);
    const __m256i s4 = _mm256_adds_epi16(t4, t5);
    const __m256i s5 = _mm256_subs_epi16(t4, t5);
    const __m256i s6 = _mm256_subs_epi16(t7, t6);
    const __m256i s7 = _mm256_adds_epi16(t7, t6);
    const __m256i e0 = _mm256_adds_epi16(s0, s3);
    const __m256i e1 = _mm256_adds_epi16(s1, s2);
    const __m256i e2 = _mm256_subs_epi16(s1, s2);
    const __m256i e3 = _mm256_subs_epi16(s0, s3);
    __m256i       e5, e6;
    idct16_btf_vnni(s5, s6, -2896, 2896, 2896, 2896, r2048, &e5, &e6);
    const __m256i ev0 = _mm256_adds_epi16(e0, s7);
    const __m256i ev1 = _mm256_adds_epi16(e1, e6);
    const __m256i ev2 = _mm256_adds_epi16(e2, e5);
    const __m256i ev3 = _mm256_adds_epi16(e3, s4);
    const __m256i ev4 = _mm256_subs_epi16(e3, s4);
    const __m256i ev5 = _mm256_subs_epi16(e2, e5);
    const __m256i ev6 = _mm256_subs_epi16(e1, e6);
    const __m256i ev7 = _mm256_subs_epi16(e0, s7);

    __m256i a8, a9, a10, a11, a12, a13, a14, a15;
    idct16_btf1_vnni(x[1], 401, 4076, r2048, &a8, &a15);
    idct16_btf1_vnni(x[7], -2598, 3166, r2048, &a9, &a14);
    idct16_btf1_vnni(x[5], 1931, 3612, r2048, &a10, &a13);
    idct16_btf1_vnni(x[3], -1189, 3920, r2048, &a11, &a12);
    const __m256i b8  = _mm256_adds_epi16(a8, a9);
    const __m256i b9  = _mm256_subs_epi16(a8, a9);
    const __m256i b10 = _mm256_subs_epi16(a11, a10);
    const __m256i b11 = _mm256_adds_epi16(a10, a11);
    const __m256i b12 = _mm256_adds_epi16(a12, a13);
    const __m256i b13 = _mm256_subs_epi16(a12, a13);
    const __m256i b14 = _mm256_subs_epi16(a15, a14);
    const __m256i b15 = _mm256_adds_epi16(a14, a15);
    __m256i       c9, c10, c13, c14;
    idct16_btf_vnni(b9, b14, -3784, 1567, 1567, 3784, r2048, &c9, &c14);
    idct16_btf_vnni(b10, b13, -1567, -3784, -3784, 1567, r2048, &c10, &c13);
    const __m256i d8  = _mm256_adds_epi16(b8, b11);
    const __m256i d9  = _mm256_adds_epi16(c9, c10);
    const __m256i d10 = _mm256_subs_epi16(c9, c10);
    const __m256i d11 = _mm256_subs_epi16(b8, b11);
    const __m256i d12 = _mm256_subs_epi16(b15, b12);
    const __m256i d13 = _mm256_subs_epi16(c14, c13);
    const __m256i d14 = _mm256_adds_epi16(c13, c14);
    const __m256i d15 = _mm256_adds_epi16(b12, b15);
    __m256i       u10, u11, u12, u13;
    idct16_btf_vnni(d10, d13, -2896, 2896, 2896, 2896, r2048, &u10, &u13);
    idct16_btf_vnni(d11, d12, -2896, 2896, 2896, 2896, r2048, &u11, &u12);

    x[0]  = _mm256_adds_epi16(ev0, d15);
    x[1]  = _mm256_adds_epi16(ev1, d14);
    x[2]  = _mm256_adds_epi16(ev2, u13);
    x[3]  = _mm256_adds_epi16(ev3, u12);
    x[4]  = _mm256_adds_epi16(ev4, u11);
    x[5]  = _mm256_adds_epi16(ev5, u10);
    x[6]  = _mm256_adds_epi16(ev6, d9);
    x[7]  = _mm256_adds_epi16(ev7, d8);
    x[8]  = _mm256_subs_epi16(ev7, d8);
    x[9]  = _mm256_subs_epi16(ev6, d9);
    x[10] = _mm256_subs_epi16(ev5, u10);
    x[11] = _mm256_subs_epi16(ev4, u11);
    x[12] = _mm256_subs_epi16(ev3, u12);
    x[13] = _mm256_subs_epi16(ev2, u13);
    x[14] = _mm256_subs_epi16(ev1, d14);
    x[15] = _mm256_subs_epi16(ev0, d15);
}

// Pruned 16-pt IDCT when x[4..15] == 0 (for eob <= 10 / 4x4 top-left).
__attribute__((target("avx512bw,avx512vl,avx512vnni")))
static AOM_FORCE_INLINE void idct16_1d_4nz_vnni(__m256i* x) {
    const __m256i r2048 = _mm256_set1_epi32(2048);
    __m256i       t4, t7, s0, s1;
    idct16_btf1_vnni(x[2], 799, 4017, r2048, &t4, &t7);
    idct16_btf1_vnni(x[0], 2896, 2896, r2048, &s0, &s1);
    const __m256i e0 = s0, e1 = s1, e2 = s1, e3 = s0;
    __m256i       e5, e6;
    idct16_btf_vnni(t4, t7, -2896, 2896, 2896, 2896, r2048, &e5, &e6);
    const __m256i ev0 = _mm256_adds_epi16(e0, t7);
    const __m256i ev1 = _mm256_adds_epi16(e1, e6);
    const __m256i ev2 = _mm256_adds_epi16(e2, e5);
    const __m256i ev3 = _mm256_adds_epi16(e3, t4);
    const __m256i ev4 = _mm256_subs_epi16(e3, t4);
    const __m256i ev5 = _mm256_subs_epi16(e2, e5);
    const __m256i ev6 = _mm256_subs_epi16(e1, e6);
    const __m256i ev7 = _mm256_subs_epi16(e0, t7);

    __m256i a8, a15, a11, a12;
    idct16_btf1_vnni(x[1], 401, 4076, r2048, &a8, &a15);
    idct16_btf1_vnni(x[3], -1189, 3920, r2048, &a11, &a12);
    __m256i c9, c10, c13, c14;
    idct16_btf_vnni(a8, a15, -3784, 1567, 1567, 3784, r2048, &c9, &c14);
    idct16_btf_vnni(a11, a12, -1567, -3784, -3784, 1567, r2048, &c10, &c13);
    const __m256i d8  = _mm256_adds_epi16(a8, a11);
    const __m256i d9  = _mm256_adds_epi16(c9, c10);
    const __m256i d10 = _mm256_subs_epi16(c9, c10);
    const __m256i d11 = _mm256_subs_epi16(a8, a11);
    const __m256i d12 = _mm256_subs_epi16(a15, a12);
    const __m256i d13 = _mm256_subs_epi16(c14, c13);
    const __m256i d14 = _mm256_adds_epi16(c13, c14);
    const __m256i d15 = _mm256_adds_epi16(a12, a15);
    __m256i       u10, u11, u12, u13;
    idct16_btf_vnni(d10, d13, -2896, 2896, 2896, 2896, r2048, &u10, &u13);
    idct16_btf_vnni(d11, d12, -2896, 2896, 2896, 2896, r2048, &u11, &u12);

    x[0]  = _mm256_adds_epi16(ev0, d15);
    x[1]  = _mm256_adds_epi16(ev1, d14);
    x[2]  = _mm256_adds_epi16(ev2, u13);
    x[3]  = _mm256_adds_epi16(ev3, u12);
    x[4]  = _mm256_adds_epi16(ev4, u11);
    x[5]  = _mm256_adds_epi16(ev5, u10);
    x[6]  = _mm256_adds_epi16(ev6, d9);
    x[7]  = _mm256_adds_epi16(ev7, d8);
    x[8]  = _mm256_subs_epi16(ev7, d8);
    x[9]  = _mm256_subs_epi16(ev6, d9);
    x[10] = _mm256_subs_epi16(ev5, u10);
    x[11] = _mm256_subs_epi16(ev4, u11);
    x[12] = _mm256_subs_epi16(ev3, u12);
    x[13] = _mm256_subs_epi16(ev2, u13);
    x[14] = _mm256_subs_epi16(ev1, d14);
    x[15] = _mm256_subs_epi16(ev0, d15);
}

__attribute__((target("avx512bw,avx512vl,avx512vnni")))
static AOM_FORCE_INLINE void idct16_add_store_8bit(const __m256i* b, const uint8_t* dst_r, int32_t stride_r,
                                                   uint8_t* dst_w, int32_t stride_w) {
    const __m256i pw2048 = _mm256_set1_epi16(2048);
    const __m256i zero   = _mm256_setzero_si256();
    for (int i = 0; i < 16; ++i) {
        const __m256i r = _mm256_mulhrs_epi16(b[i], pw2048);
        const __m256i p = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(dst_r + (size_t)i * stride_r)));
        const __m256i s = _mm256_adds_epi16(r, p);
        _mm_storeu_si128((__m128i*)(dst_w + (size_t)i * stride_w), _mm256_cvtusepi16_epi8(_mm256_max_epi16(s, zero)));
    }
}

// 128-bit (8-lane) half-zero and full butterflies for Pass 1 of 4nz/8nz (no wasted upper YMM lanes).
__attribute__((target("avx512bw,avx512vl,avx512vnni")))
static AOM_FORCE_INLINE void idct16_btf_xmm_vnni(__m128i x0, __m128i x1, int16_t c0, int16_t c1, int16_t c2,
                                                 int16_t c3, const __m128i r2048, __m128i* o0, __m128i* o1) {
    const __m128i lo = _mm_unpacklo_epi16(x0, x1);
    const __m128i hi = _mm_unpackhi_epi16(x0, x1);
    const __m128i w0 = _mm_set1_epi32((int32_t)(uint16_t)c0 | ((int32_t)(uint16_t)c1 << 16));
    const __m128i w1 = _mm_set1_epi32((int32_t)(uint16_t)c2 | ((int32_t)(uint16_t)c3 << 16));
    *o0              = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(lo, w0), r2048), 12),
                                       _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(hi, w0), r2048), 12));
    *o1              = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(lo, w1), r2048), 12),
                                       _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(hi, w1), r2048), 12));
}

__attribute__((target("avx512bw,avx512vl,avx512vnni")))
static AOM_FORCE_INLINE void idct16_btf1_xmm_vnni(__m128i x0, int16_t c0, int16_t c2, __m128i* o0, __m128i* o1) {
    *o0 = _mm_mulhrs_epi16(x0, _mm_set1_epi16((int16_t)(c0 * 8)));
    *o1 = _mm_mulhrs_epi16(x0, _mm_set1_epi16((int16_t)(c2 * 8)));
}

__attribute__((target("avx512bw,avx512vl,avx512vnni")))
static AOM_FORCE_INLINE void idct16_1d_8nz_xmm_vnni(__m128i* x) {
    const __m128i r2048 = _mm_set1_epi32(2048);
    __m128i       t4, t5, t6, t7, s0, s1, s2, s3;
    idct16_btf1_xmm_vnni(x[2], 799, 4017, &t4, &t7);
    idct16_btf1_xmm_vnni(x[6], -2276, 3406, &t5, &t6);
    idct16_btf1_xmm_vnni(x[0], 2896, 2896, &s0, &s1);
    idct16_btf1_xmm_vnni(x[4], 1567, 3784, &s2, &s3);
    const __m128i s4 = _mm_adds_epi16(t4, t5);
    const __m128i s5 = _mm_subs_epi16(t4, t5);
    const __m128i s6 = _mm_subs_epi16(t7, t6);
    const __m128i s7 = _mm_adds_epi16(t7, t6);
    const __m128i e0 = _mm_adds_epi16(s0, s3);
    const __m128i e1 = _mm_adds_epi16(s1, s2);
    const __m128i e2 = _mm_subs_epi16(s1, s2);
    const __m128i e3 = _mm_subs_epi16(s0, s3);
    __m128i       e5, e6;
    idct16_btf_xmm_vnni(s5, s6, -2896, 2896, 2896, 2896, r2048, &e5, &e6);
    const __m128i ev0 = _mm_adds_epi16(e0, s7);
    const __m128i ev1 = _mm_adds_epi16(e1, e6);
    const __m128i ev2 = _mm_adds_epi16(e2, e5);
    const __m128i ev3 = _mm_adds_epi16(e3, s4);
    const __m128i ev4 = _mm_subs_epi16(e3, s4);
    const __m128i ev5 = _mm_subs_epi16(e2, e5);
    const __m128i ev6 = _mm_subs_epi16(e1, e6);
    const __m128i ev7 = _mm_subs_epi16(e0, s7);

    __m128i a8, a9, a10, a11, a12, a13, a14, a15;
    idct16_btf1_xmm_vnni(x[1], 401, 4076, &a8, &a15);
    idct16_btf1_xmm_vnni(x[7], -2598, 3166, &a9, &a14);
    idct16_btf1_xmm_vnni(x[5], 1931, 3612, &a10, &a13);
    idct16_btf1_xmm_vnni(x[3], -1189, 3920, &a11, &a12);
    const __m128i b8  = _mm_adds_epi16(a8, a9);
    const __m128i b9  = _mm_subs_epi16(a8, a9);
    const __m128i b10 = _mm_subs_epi16(a11, a10);
    const __m128i b11 = _mm_adds_epi16(a10, a11);
    const __m128i b12 = _mm_adds_epi16(a12, a13);
    const __m128i b13 = _mm_subs_epi16(a12, a13);
    const __m128i b14 = _mm_subs_epi16(a15, a14);
    const __m128i b15 = _mm_adds_epi16(a14, a15);
    __m128i       c9, c10, c13, c14;
    idct16_btf_xmm_vnni(b9, b14, -3784, 1567, 1567, 3784, r2048, &c9, &c14);
    idct16_btf_xmm_vnni(b10, b13, -1567, -3784, -3784, 1567, r2048, &c10, &c13);
    const __m128i d8  = _mm_adds_epi16(b8, b11);
    const __m128i d9  = _mm_adds_epi16(c9, c10);
    const __m128i d10 = _mm_subs_epi16(c9, c10);
    const __m128i d11 = _mm_subs_epi16(b8, b11);
    const __m128i d12 = _mm_subs_epi16(b15, b12);
    const __m128i d13 = _mm_subs_epi16(c14, c13);
    const __m128i d14 = _mm_adds_epi16(c13, c14);
    const __m128i d15 = _mm_adds_epi16(b12, b15);
    __m128i       u10, u11, u12, u13;
    idct16_btf_xmm_vnni(d10, d13, -2896, 2896, 2896, 2896, r2048, &u10, &u13);
    idct16_btf_xmm_vnni(d11, d12, -2896, 2896, 2896, 2896, r2048, &u11, &u12);

    x[0]  = _mm_adds_epi16(ev0, d15);
    x[1]  = _mm_adds_epi16(ev1, d14);
    x[2]  = _mm_adds_epi16(ev2, u13);
    x[3]  = _mm_adds_epi16(ev3, u12);
    x[4]  = _mm_adds_epi16(ev4, u11);
    x[5]  = _mm_adds_epi16(ev5, u10);
    x[6]  = _mm_adds_epi16(ev6, d9);
    x[7]  = _mm_adds_epi16(ev7, d8);
    x[8]  = _mm_subs_epi16(ev7, d8);
    x[9]  = _mm_subs_epi16(ev6, d9);
    x[10] = _mm_subs_epi16(ev5, u10);
    x[11] = _mm_subs_epi16(ev4, u11);
    x[12] = _mm_subs_epi16(ev3, u12);
    x[13] = _mm_subs_epi16(ev2, u13);
    x[14] = _mm_subs_epi16(ev1, d14);
    x[15] = _mm_subs_epi16(ev0, d15);
}

__attribute__((target("avx512bw,avx512vl,avx512vnni")))
static AOM_FORCE_INLINE void idct16_1d_4nz_xmm_vnni(__m128i* x) {
    const __m128i r2048 = _mm_set1_epi32(2048);
    __m128i       t4, t7, s0, s1, e5, e6;
    idct16_btf1_xmm_vnni(x[2], 799, 4017, &t4, &t7);
    idct16_btf1_xmm_vnni(x[0], 2896, 2896, &s0, &s1);
    idct16_btf_xmm_vnni(t4, t7, -2896, 2896, 2896, 2896, r2048, &e5, &e6);
    const __m128i ev0 = _mm_adds_epi16(s0, t7);
    const __m128i ev1 = _mm_adds_epi16(s1, e6);
    const __m128i ev2 = _mm_adds_epi16(s1, e5);
    const __m128i ev3 = _mm_adds_epi16(s0, t4);
    const __m128i ev4 = _mm_subs_epi16(s0, t4);
    const __m128i ev5 = _mm_subs_epi16(s1, e5);
    const __m128i ev6 = _mm_subs_epi16(s1, e6);
    const __m128i ev7 = _mm_subs_epi16(s0, t7);

    __m128i a8, a15, a11, a12, c9, c10, c13, c14, u10, u11, u12, u13;
    idct16_btf1_xmm_vnni(x[1], 401, 4076, &a8, &a15);
    idct16_btf1_xmm_vnni(x[3], -1189, 3920, &a11, &a12);
    idct16_btf_xmm_vnni(a8, a15, -3784, 1567, 1567, 3784, r2048, &c9, &c14);
    idct16_btf_xmm_vnni(a11, a12, -1567, -3784, -3784, 1567, r2048, &c10, &c13);
    const __m128i d8  = _mm_adds_epi16(a8, a11);
    const __m128i d9  = _mm_adds_epi16(c9, c10);
    const __m128i d10 = _mm_subs_epi16(c9, c10);
    const __m128i d11 = _mm_subs_epi16(a8, a11);
    const __m128i d12 = _mm_subs_epi16(a15, a12);
    const __m128i d13 = _mm_subs_epi16(c14, c13);
    const __m128i d14 = _mm_adds_epi16(c13, c14);
    const __m128i d15 = _mm_adds_epi16(a12, a15);
    idct16_btf_xmm_vnni(d10, d13, -2896, 2896, 2896, 2896, r2048, &u10, &u13);
    idct16_btf_xmm_vnni(d11, d12, -2896, 2896, 2896, 2896, r2048, &u11, &u12);

    x[0]  = _mm_adds_epi16(ev0, d15);
    x[1]  = _mm_adds_epi16(ev1, d14);
    x[2]  = _mm_adds_epi16(ev2, u13);
    x[3]  = _mm_adds_epi16(ev3, u12);
    x[4]  = _mm_adds_epi16(ev4, u11);
    x[5]  = _mm_adds_epi16(ev5, u10);
    x[6]  = _mm_adds_epi16(ev6, d9);
    x[7]  = _mm_adds_epi16(ev7, d8);
    x[8]  = _mm_subs_epi16(ev7, d8);
    x[9]  = _mm_subs_epi16(ev6, d9);
    x[10] = _mm_subs_epi16(ev5, u10);
    x[11] = _mm_subs_epi16(ev4, u11);
    x[12] = _mm_subs_epi16(ev3, u12);
    x[13] = _mm_subs_epi16(ev2, u13);
    x[14] = _mm_subs_epi16(ev1, d14);
    x[15] = _mm_subs_epi16(ev0, d15);
}

__attribute__((noinline, target("avx512bw,avx512vl,avx512vnni")))
static void inv_txfm_add_dct_dct_16x16_full_vnni(const int32_t* coeff, const uint8_t* dst_r, int32_t stride_r,
                                                 uint8_t* dst_w, int32_t stride_w) {
    __m256i       b[16];
    const __m256i pw8192 = _mm256_set1_epi16(8192);
    for (int i = 0; i < 16; ++i) {
        b[i] = _mm512_cvtsepi32_epi16(_mm512_loadu_si512((const void*)(coeff + i * 16)));
    }
    transpose_16x16_s16_avx512(b);
    idct16_1d_vnni(b);
    for (int i = 0; i < 16; ++i) {
        b[i] = _mm256_mulhrs_epi16(b[i], pw8192);
    }
    transpose_16x16_s16_avx512(b);
    idct16_1d_vnni(b);
    idct16_add_store_8bit(b, dst_r, stride_r, dst_w, stride_w);
}

__attribute__((target("avx512bw,avx512vl,avx512vnni")))
void svt_inv_txfm_add_dct_dct_16x16_8bit_avx512vnni(const int32_t* coeff, const uint8_t* dst_r, int32_t stride_r,
                                                    uint8_t* dst_w, int32_t stride_w, int eob) {
    const __m256i pw8192 = _mm256_set1_epi16(8192);
    if (eob <= 10) {
        // Only top-left 4x4 non-zero: 4x4 transpose + xmm pass1 + 4x16 transpose + ymm 4nz pass2.
        __m128i p[16];
        for (int i = 0; i < 4; ++i) {
            p[i] = _mm_cvtsepi32_epi16(_mm_loadu_si128((const __m128i*)(coeff + i * 16)));
        }
        const __m128i t01 = _mm_unpacklo_epi16(p[0], p[1]);
        const __m128i t23 = _mm_unpacklo_epi16(p[2], p[3]);
        const __m128i u0  = _mm_unpacklo_epi32(t01, t23);
        const __m128i u1  = _mm_unpackhi_epi32(t01, t23);
        p[0]              = u0;
        p[1]              = _mm_srli_si128(u0, 8);
        p[2]              = u1;
        p[3]              = _mm_srli_si128(u1, 8);
        idct16_1d_4nz_xmm_vnni(p);
        const __m128i pw8 = _mm256_castsi256_si128(pw8192);
        for (int i = 0; i < 16; ++i) {
            p[i] = _mm_mulhrs_epi16(p[i], pw8);
        }
        // Transpose 16 rows (low 4 words each) into 4 ymm rows (16 cols each) — only 16 shuffles!
        __m128i lo_t[8], hi_t[8];
        transpose_8x8_epi16(p, lo_t);
        transpose_8x8_epi16(p + 8, hi_t);
        __m256i b[16];
        for (int i = 0; i < 4; ++i) {
            b[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_t[i]), hi_t[i], 1);
        }
        idct16_1d_4nz_vnni(b);
        idct16_add_store_8bit(b, dst_r, stride_r, dst_w, stride_w);
    } else if (eob <= 36) {
        // 82% of all TX_16X16 DCT_DCT blocks at CRF 34: only top-left 8x8 non-zero.
        // 1x 8x8 transpose + xmm pass1 + 2x 8x8 transpose (half of 16x16) + ymm 8nz pass2.
        __m128i in8[8], tr8[8], p[16];
        for (int i = 0; i < 8; ++i) {
            in8[i] = _mm256_cvtsepi32_epi16(_mm256_loadu_si256((const __m256i*)(coeff + i * 16)));
        }
        transpose_8x8_epi16(in8, tr8);
        for (int i = 0; i < 8; ++i) {
            p[i] = tr8[i];
        }
        idct16_1d_8nz_xmm_vnni(p);
        const __m128i pw8 = _mm256_castsi256_si128(pw8192);
        for (int i = 0; i < 16; ++i) {
            p[i] = _mm_mulhrs_epi16(p[i], pw8);
        }
        __m128i lo_t[8], hi_t[8];
        transpose_8x8_epi16(p, lo_t);
        transpose_8x8_epi16(p + 8, hi_t);
        __m256i b[16];
        for (int i = 0; i < 8; ++i) {
            b[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_t[i]), hi_t[i], 1);
        }
        idct16_1d_8nz_vnni(b);
        idct16_add_store_8bit(b, dst_r, stride_r, dst_w, stride_w);
    } else {
        inv_txfm_add_dct_dct_16x16_full_vnni(coeff, dst_r, stride_r, dst_w, stride_w);
    }
}

#endif // EN_AVX512_SUPPORT
