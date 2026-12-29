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

// Low-bit-depth (8-bit) forward transforms with int16 intermediates, native AVX512BW.
// A full 32-wide row/column is ONE zmm (32 int16), so fdct32 runs once per pass
// (vs the AVX2 int16 kernel's two ymm groups) and the whole 32x32 block stays
// register-resident across the transform + transpose. Butterflies use 512-bit
// madd_epi16 / mulhrs_epi16; the transpose uses the lane-local unpack cascade
// (epi16/32/64) followed by a 4x4 shuffle_i64x2 lane transpose.
//
// Bit-exact with the AVX2 int16 lowbd kernel (and thus the int32 transform for
// 8-bit): same Q13 cospi weights, same rounding (madd+rs13, mulhrs==vqrdmulh).

#include <immintrin.h>

#include "aom_dsp_rtcd.h"
#include "definitions.h"
#include "transforms.h"
#include "transpose_avx512.h"

#define TXFM_COS_BIT_MIN_512 10

// cospi constants in Q2.13, indexed [cos_bit - 10]; identical table to the AVX2 port.
static const int16_t fwd_cospi_arr_q13_avx512[4][128] = {
    {
        5792, 5792, -5792, -5792, 7568, 3136, -7568, -3136, 8032, 1600, -8032, -1600, 6808, 4552, -6808, -4552,
        8152, 800,  -8152, -800,  7840, 2376, -7840, -2376, 7224, 3864, -7224, -3864, 6336, 5200, -6336, -5200,
        8184, 400,  -8184, -400,  8104, 1200, -8104, -1200, 7944, 1992, -7944, -1992, 7712, 2760, -7712, -2760,
        7408, 3504, -7408, -3504, 7024, 4208, -7024, -4208, 6576, 4880, -6576, -4880, 6072, 5504, -6072, -5504,
        8192, 200,  -8192, -200,  8168, 600,  -8168, -600,  8128, 1000, -8128, -1000, 8072, 1400, -8072, -1400,
        7992, 1792, -7992, -1792, 7896, 2184, -7896, -2184, 7776, 2568, -7776, -2568, 7640, 2952, -7640, -2952,
        7488, 3320, -7488, -3320, 7320, 3680, -7320, -3680, 7128, 4040, -7128, -4040, 6920, 4384, -6920, -4384,
        6696, 4720, -6696, -4720, 6456, 5040, -6456, -5040, 6200, 5352, -6200, -5352, 5936, 5648, -5936, -5648,
    },
    {
        5792, 5792, -5792, -5792, 7568, 3136, -7568, -3136, 8036, 1600, -8036, -1600, 6812, 4552, -6812, -4552,
        8152, 804,  -8152, -804,  7840, 2380, -7840, -2380, 7224, 3860, -7224, -3860, 6332, 5196, -6332, -5196,
        8184, 400,  -8184, -400,  8104, 1204, -8104, -1204, 7948, 1992, -7948, -1992, 7712, 2760, -7712, -2760,
        7404, 3504, -7404, -3504, 7028, 4212, -7028, -4212, 6580, 4880, -6580, -4880, 6068, 5500, -6068, -5500,
        8188, 200,  -8188, -200,  8168, 604,  -8168, -604,  8132, 1004, -8132, -1004, 8072, 1400, -8072, -1400,
        7992, 1796, -7992, -1796, 7896, 2184, -7896, -2184, 7780, 2568, -7780, -2568, 7644, 2948, -7644, -2948,
        7488, 3320, -7488, -3320, 7316, 3684, -7316, -3684, 7128, 4036, -7128, -4036, 6920, 4384, -6920, -4384,
        6696, 4716, -6696, -4716, 6460, 5040, -6460, -5040, 6204, 5352, -6204, -5352, 5932, 5648, -5932, -5648,
    },
    {
        5792, 5792, -5792, -5792, 7568, 3134, -7568, -3134, 8034, 1598, -8034, -1598, 6812, 4552, -6812, -4552,
        8152, 802,  -8152, -802,  7840, 2378, -7840, -2378, 7224, 3862, -7224, -3862, 6332, 5196, -6332, -5196,
        8182, 402,  -8182, -402,  8104, 1202, -8104, -1202, 7946, 1990, -7946, -1990, 7714, 2760, -7714, -2760,
        7406, 3502, -7406, -3502, 7026, 4212, -7026, -4212, 6580, 4880, -6580, -4880, 6070, 5502, -6070, -5502,
        8190, 202,  -8190, -202,  8170, 602,  -8170, -602,  8130, 1002, -8130, -1002, 8072, 1400, -8072, -1400,
        7992, 1794, -7992, -1794, 7896, 2184, -7896, -2184, 7778, 2570, -7778, -2570, 7644, 2948, -7644, -2948,
        7490, 3320, -7490, -3320, 7318, 3684, -7318, -3684, 7128, 4038, -7128, -4038, 6922, 4382, -6922, -4382,
        6698, 4718, -6698, -4718, 6458, 5040, -6458, -5040, 6204, 5350, -6204, -5350, 5934, 5648, -5934, -5648,
    },
    {
        5793, 5793, -5793, -5793, 7568, 3135, -7568, -3135, 8035, 1598, -8035, -1598, 6811, 4551, -6811, -4551,
        8153, 803,  -8153, -803,  7839, 2378, -7839, -2378, 7225, 3862, -7225, -3862, 6333, 5197, -6333, -5197,
        8182, 402,  -8182, -402,  8103, 1202, -8103, -1202, 7946, 1990, -7946, -1990, 7713, 2760, -7713, -2760,
        7405, 3503, -7405, -3503, 7027, 4212, -7027, -4212, 6580, 4880, -6580, -4880, 6070, 5501, -6070, -5501,
        8190, 201,  -8190, -201,  8170, 603,  -8170, -603,  8130, 1003, -8130, -1003, 8071, 1401, -8071, -1401,
        7993, 1795, -7993, -1795, 7895, 2185, -7895, -2185, 7779, 2570, -7779, -2570, 7643, 2948, -7643, -2948,
        7489, 3320, -7489, -3320, 7317, 3683, -7317, -3683, 7128, 4038, -7128, -4038, 6921, 4383, -6921, -4383,
        6698, 4717, -6698, -4717, 6458, 5040, -6458, -5040, 6203, 5351, -6203, -5351, 5933, 5649, -5933, -5649,
    }};

static INLINE const int16_t* fwd_cospi_q13_avx512(int cos_bit) {
    return fwd_cospi_arr_q13_avx512[cos_bit - TXFM_COS_BIT_MIN_512];
}

static INLINE __m512i wpair_512(const int16_t* w, int a, int b) {
    return _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)w[b] << 16) | (uint16_t)w[a]));
}

// out0 = rs13(in0*w[l0] + in1*w[l1]); out1 = rs13(in0*w[l2] + in1*w[l3]).
// Element-wise across all 32 columns; unpack/madd/packs stay lane-local so each
// column keeps its position.
static INLINE void butterfly_x32(const __m512i in0, const __m512i in1, const __m512i w01, const __m512i w23,
                                 __m512i* out0, __m512i* out1) {
    const __m512i rnd = _mm512_set1_epi32(1 << 12);
    const __m512i lo  = _mm512_unpacklo_epi16(in0, in1);
    const __m512i hi  = _mm512_unpackhi_epi16(in0, in1);
    const __m512i u0  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(lo, w01), rnd), 13);
    const __m512i u1  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(hi, w01), rnd), 13);
    const __m512i v0  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(lo, w23), rnd), 13);
    const __m512i v1  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(hi, w23), rnd), 13);
    *out0             = _mm512_packs_epi32(u0, u1);
    *out1             = _mm512_packs_epi32(v0, v1);
}

// out0 = rdmulh(in0+in1, w32), out1 = rdmulh(in0-in1, w32). mulhrs == vqrdmulh.
static INLINE void btf_cospi32_0112_x32(const __m512i w32, const __m512i in0, const __m512i in1, __m512i* out0,
                                        __m512i* out1) {
    *out0 = _mm512_mulhrs_epi16(_mm512_adds_epi16(in0, in1), w32);
    *out1 = _mm512_mulhrs_epi16(_mm512_subs_epi16(in0, in1), w32);
}

static INLINE void butterfly_dct_pre_x32(const __m512i* in, __m512i* out, int n) {
    for (int i = 0; i < n / 2; ++i) {
        out[i] = _mm512_adds_epi16(in[i], in[n - i - 1]);
    }
    for (int i = 0; i < n / 2; ++i) {
        out[n / 2 + i] = _mm512_subs_epi16(in[n / 2 - i - 1], in[n / 2 + i]);
    }
}

static INLINE void butterfly_dct_post_x32(const __m512i* in0, const __m512i* in1, __m512i* out, int n) {
    for (int i = 0; i < n / 4; ++i) {
        out[i] = _mm512_adds_epi16(in0[i], in1[n / 2 - i - 1]);
    }
    for (int i = 0; i < n / 4; ++i) {
        out[n / 4 + i] = _mm512_subs_epi16(in0[n / 4 - i - 1], in1[n / 4 + i]);
    }
    for (int i = 0; i < n / 4; ++i) {
        out[n / 2 + i] = _mm512_subs_epi16(in0[n - i - 1], in1[n / 2 + i]);
    }
    for (int i = 0; i < n / 4; ++i) {
        out[(3 * n) / 4 + i] = _mm512_adds_epi16(in0[(3 * n) / 4 + i], in1[(3 * n) / 4 - i - 1]);
    }
}

// 32-point forward DCT, int16, 32 columns per zmm.
// Computes the entire even half (outputs 0,2,4,...,30) before starting the odd half
// (outputs 1,3,5,...,31) so peak live ZMM count drops sharply on x86-64.
static INLINE void fdct32_x32_avx512(const __m512i* input, __m512i* output, int cos_bit) {
    const int16_t* cospi = fwd_cospi_q13_avx512(cos_bit);
    const __m512i  w32   = _mm512_set1_epi16((short)(cospi[0] * 4));
    const int16_t *c32 = cospi + 4 * 0, *c16 = cospi + 4 * 1;
    const int16_t *c8 = cospi + 4 * 2, *c24 = cospi + 4 * 3;
    const int16_t *c4 = cospi + 4 * 4, *c12 = cospi + 4 * 5;
    const int16_t *c20 = cospi + 4 * 6, *c28 = cospi + 4 * 7;
    const int16_t *c2 = cospi + 4 * 8, *c6 = cospi + 4 * 9;
    const int16_t *c10 = cospi + 4 * 10, *c14 = cospi + 4 * 11;
    const int16_t *c18 = cospi + 4 * 12, *c22 = cospi + 4 * 13;
    const int16_t *c26 = cospi + 4 * 14, *c30 = cospi + 4 * 15;

    // --- EVEN HALF: outputs 0,2,4,...,30 ---
    {
        __m512i e1[16], e2[16], e3[16], e4[16], e5[16], e6[16];
        for (int i = 0; i < 16; ++i) {
            e1[i] = _mm512_adds_epi16(input[i], input[31 - i]);
        }
        butterfly_dct_pre_x32(e1, e2, 16);
        butterfly_dct_pre_x32(e2, e3, 8);
        btf_cospi32_0112_x32(w32, e2[13], e2[10], &e3[13], &e3[10]);
        btf_cospi32_0112_x32(w32, e2[12], e2[11], &e3[12], &e3[11]);

        butterfly_dct_pre_x32(e3, e4, 4);
        btf_cospi32_0112_x32(w32, e3[6], e3[5], &e4[6], &e4[5]);
        butterfly_dct_post_x32(e2 + 8, e3 + 8, e4 + 8, 8);

        butterfly_x32(e4[0], e4[1], wpair_512(c32, 0, 1), wpair_512(c32, 1, 2), &output[0], &output[16]);
        butterfly_x32(e4[3], e4[2], wpair_512(c16, 0, 1), wpair_512(c16, 1, 2), &output[8], &output[24]);
        butterfly_dct_post_x32(e3 + 4, e4 + 4, e5 + 4, 4);
        butterfly_x32(e4[14], e4[9], wpair_512(c16, 0, 1), wpair_512(c16, 1, 2), &e5[14], &e5[9]);
        butterfly_x32(e4[13], e4[10], wpair_512(c16, 1, 2), wpair_512(c16, 2, 3), &e5[13], &e5[10]);

        butterfly_x32(e5[7], e5[4], wpair_512(c8, 0, 1), wpair_512(c8, 1, 2), &output[4], &output[28]);
        butterfly_x32(e5[6], e5[5], wpair_512(c24, 1, 0), wpair_512(c24, 0, 3), &output[20], &output[12]);
        butterfly_dct_post_x32(e4 + 8, e5 + 8, e6 + 8, 4);
        butterfly_dct_post_x32(e4 + 12, e5 + 12, e6 + 12, 4);

        butterfly_x32(e6[15], e6[8], wpair_512(c4, 0, 1), wpair_512(c4, 1, 2), &output[2], &output[30]);
        butterfly_x32(e6[14], e6[9], wpair_512(c28, 1, 0), wpair_512(c28, 0, 3), &output[18], &output[14]);
        butterfly_x32(e6[13], e6[10], wpair_512(c20, 0, 1), wpair_512(c20, 1, 2), &output[10], &output[22]);
        butterfly_x32(e6[12], e6[11], wpair_512(c12, 1, 0), wpair_512(c12, 0, 3), &output[26], &output[6]);
    }

    // --- ODD HALF: outputs 1,3,5,...,31 ---
    {
        __m512i o1[16], o2[16], o3[16], o4[16], o5[16], o6[16], o7[16];
        for (int i = 0; i < 16; ++i) {
            o1[i] = _mm512_subs_epi16(input[15 - i], input[16 + i]);
        }
        btf_cospi32_0112_x32(w32, o1[11], o1[4], &o2[11], &o2[4]);
        btf_cospi32_0112_x32(w32, o1[10], o1[5], &o2[10], &o2[5]);
        btf_cospi32_0112_x32(w32, o1[9], o1[6], &o2[9], &o2[6]);
        btf_cospi32_0112_x32(w32, o1[8], o1[7], &o2[8], &o2[7]);

        butterfly_dct_post_x32(o1, o2, o3, 16);

        butterfly_x32(o3[13], o3[2], wpair_512(c16, 0, 1), wpair_512(c16, 1, 2), &o4[13], &o4[2]);
        butterfly_x32(o3[12], o3[3], wpair_512(c16, 0, 1), wpair_512(c16, 1, 2), &o4[12], &o4[3]);
        butterfly_x32(o3[11], o3[4], wpair_512(c16, 1, 2), wpair_512(c16, 2, 3), &o4[11], &o4[4]);
        butterfly_x32(o3[10], o3[5], wpair_512(c16, 1, 2), wpair_512(c16, 2, 3), &o4[10], &o4[5]);

        butterfly_dct_post_x32(o3, o4, o5, 8);
        butterfly_dct_post_x32(o3 + 8, o4 + 8, o5 + 8, 8);

        butterfly_x32(o5[14], o5[1], wpair_512(c8, 0, 1), wpair_512(c8, 1, 2), &o6[14], &o6[1]);
        butterfly_x32(o5[13], o5[2], wpair_512(c8, 1, 2), wpair_512(c8, 2, 3), &o6[13], &o6[2]);
        butterfly_x32(o5[10], o5[5], wpair_512(c24, 1, 0), wpair_512(c24, 0, 3), &o6[10], &o6[5]);
        butterfly_x32(o5[9], o5[6], wpair_512(c24, 0, 3), wpair_512(c24, 3, 2), &o6[9], &o6[6]);

        butterfly_dct_post_x32(o5, o6, o7, 4);
        butterfly_dct_post_x32(o5 + 4, o6 + 4, o7 + 4, 4);
        butterfly_dct_post_x32(o5 + 8, o6 + 8, o7 + 8, 4);
        butterfly_dct_post_x32(o5 + 12, o6 + 12, o7 + 12, 4);

        butterfly_x32(o7[15], o7[0], wpair_512(c2, 0, 1), wpair_512(c2, 1, 2), &output[1], &output[31]);
        butterfly_x32(o7[14], o7[1], wpair_512(c30, 1, 0), wpair_512(c30, 0, 3), &output[17], &output[15]);
        butterfly_x32(o7[13], o7[2], wpair_512(c18, 0, 1), wpair_512(c18, 1, 2), &output[9], &output[23]);
        butterfly_x32(o7[12], o7[3], wpair_512(c14, 1, 0), wpair_512(c14, 0, 3), &output[25], &output[7]);
        butterfly_x32(o7[11], o7[4], wpair_512(c10, 0, 1), wpair_512(c10, 1, 2), &output[5], &output[27]);
        butterfly_x32(o7[10], o7[5], wpair_512(c22, 1, 0), wpair_512(c22, 0, 3), &output[21], &output[11]);
        butterfly_x32(o7[9], o7[6], wpair_512(c26, 0, 1), wpair_512(c26, 1, 2), &output[13], &output[19]);
        butterfly_x32(o7[8], o7[7], wpair_512(c6, 1, 0), wpair_512(c6, 0, 3), &output[29], &output[3]);
    }
}

// 32x32 int16 transpose, register-resident. Stages 1-3 (unpack epi16/32/64)
// transpose the 8x8 block inside each 128-bit lane; stage 4 is a 4x4 transpose
// of the 128-bit lanes (shuffle_i64x2) that swaps block-row/block-col.
static INLINE void transpose_32x32_epi16_avx512(const __m512i* in, __m512i* out) {
    __m512i s1[32], s2[32], s3[32];
    for (int i = 0; i < 16; i++) {
        s1[2 * i + 0] = _mm512_unpacklo_epi16(in[2 * i], in[2 * i + 1]);
        s1[2 * i + 1] = _mm512_unpackhi_epi16(in[2 * i], in[2 * i + 1]);
    }
    for (int j = 0; j < 8; j++) {
        s2[4 * j + 0] = _mm512_unpacklo_epi32(s1[4 * j + 0], s1[4 * j + 2]);
        s2[4 * j + 1] = _mm512_unpackhi_epi32(s1[4 * j + 0], s1[4 * j + 2]);
        s2[4 * j + 2] = _mm512_unpacklo_epi32(s1[4 * j + 1], s1[4 * j + 3]);
        s2[4 * j + 3] = _mm512_unpackhi_epi32(s1[4 * j + 1], s1[4 * j + 3]);
    }
    for (int g = 0; g < 4; g++) {
        s3[8 * g + 0] = _mm512_unpacklo_epi64(s2[8 * g + 0], s2[8 * g + 4]);
        s3[8 * g + 1] = _mm512_unpackhi_epi64(s2[8 * g + 0], s2[8 * g + 4]);
        s3[8 * g + 2] = _mm512_unpacklo_epi64(s2[8 * g + 1], s2[8 * g + 5]);
        s3[8 * g + 3] = _mm512_unpackhi_epi64(s2[8 * g + 1], s2[8 * g + 5]);
        s3[8 * g + 4] = _mm512_unpacklo_epi64(s2[8 * g + 2], s2[8 * g + 6]);
        s3[8 * g + 5] = _mm512_unpackhi_epi64(s2[8 * g + 2], s2[8 * g + 6]);
        s3[8 * g + 6] = _mm512_unpacklo_epi64(s2[8 * g + 3], s2[8 * g + 7]);
        s3[8 * g + 7] = _mm512_unpackhi_epi64(s2[8 * g + 3], s2[8 * g + 7]);
    }
    // 4x4 128-bit lane transpose across the four block-rows (regs k, 8+k, 16+k, 24+k).
    for (int k = 0; k < 8; k++) {
        const __m512i a = s3[k], b = s3[8 + k], c = s3[16 + k], d = s3[24 + k];
        const __m512i t0 = _mm512_shuffle_i64x2(a, b, 0x88);
        const __m512i t1 = _mm512_shuffle_i64x2(a, b, 0xdd);
        const __m512i t2 = _mm512_shuffle_i64x2(c, d, 0x88);
        const __m512i t3 = _mm512_shuffle_i64x2(c, d, 0xdd);
        out[k + 0]       = _mm512_shuffle_i64x2(t0, t2, 0x88);
        out[k + 16]      = _mm512_shuffle_i64x2(t0, t2, 0xdd);
        out[k + 8]       = _mm512_shuffle_i64x2(t1, t3, 0x88);
        out[k + 24]      = _mm512_shuffle_i64x2(t1, t3, 0xdd);
    }
}

// 32x32 DCT_DCT, 8-bit, int16. Native AVX512: one zmm per 32-wide row.
void svt_lbd_fwd_txfm2d_32x32_dct_avx512(int16_t* input, int32_t* output, uint32_t stride) {
    __m512i buf[32], cb[32];
    for (int r = 0; r < 32; r++) {
        buf[r] = _mm512_slli_epi16(_mm512_loadu_si512((const void*)(input + r * stride)), 2);
    }
    fdct32_x32_avx512(buf, cb, 12);
    const __m512i rnd = _mm512_set1_epi16(8);
    for (int k = 0; k < 32; k++) {
        cb[k] = _mm512_srai_epi16(_mm512_add_epi16(cb[k], rnd), 4);
    }

    transpose_32x32_epi16_avx512(cb, buf);
    fdct32_x32_avx512(buf, cb, 12);
    transpose_32x32_epi16_avx512(cb, buf);

    for (int r = 0; r < 32; r++) {
        const __m256i lo = _mm512_castsi512_si256(buf[r]);
        const __m256i hi = _mm512_extracti64x4_epi64(buf[r], 1);
        _mm512_storeu_si512((void*)(output + r * 32 + 0), _mm512_cvtepi16_epi32(lo));
        _mm512_storeu_si512((void*)(output + r * 32 + 16), _mm512_cvtepi16_epi32(hi));
    }
}

static INLINE __m512i round_shift_sqrt2_x32(const __m512i a) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i w    = _mm512_set1_epi32(5793);
    const __m512i rnd  = _mm512_set1_epi32(1 << 11);
    const __m512i lo   = _mm512_madd_epi16(_mm512_unpacklo_epi16(a, zero), w);
    const __m512i hi   = _mm512_madd_epi16(_mm512_unpackhi_epi16(a, zero), w);
    return _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(lo, rnd), 12),
                              _mm512_srai_epi32(_mm512_add_epi32(hi, rnd), 12));
}

static INLINE void fdct16_x32_avx512(const __m512i* input, __m512i* output, int cos_bit) {
    const int16_t* cospi = fwd_cospi_q13_avx512(cos_bit);
    const __m512i  w32   = _mm512_set1_epi16((int16_t)(cospi[0] * 4));
    const int16_t *c32 = cospi + 4 * 0, *c16 = cospi + 4 * 1;
    const int16_t *c8 = cospi + 4 * 2, *c24 = cospi + 4 * 3;
    const int16_t *c4 = cospi + 4 * 4, *c12 = cospi + 4 * 5;
    const int16_t *c20 = cospi + 4 * 6, *c28 = cospi + 4 * 7;
    __m512i        x1[16], x2[16], x3[16], x4[16], x5[16];
    for (int i = 0; i < 8; i++) {
        x1[i]     = _mm512_adds_epi16(input[i], input[15 - i]);
        x1[8 + i] = _mm512_subs_epi16(input[7 - i], input[8 + i]);
    }
    for (int i = 0; i < 4; i++) {
        x2[i]     = _mm512_adds_epi16(x1[i], x1[7 - i]);
        x2[4 + i] = _mm512_subs_epi16(x1[3 - i], x1[4 + i]);
    }
    btf_cospi32_0112_x32(w32, x1[13], x1[10], &x2[13], &x2[10]);
    btf_cospi32_0112_x32(w32, x1[12], x1[11], &x2[12], &x2[11]);
    x3[0] = _mm512_adds_epi16(x2[0], x2[3]);
    x3[1] = _mm512_adds_epi16(x2[1], x2[2]);
    x3[2] = _mm512_subs_epi16(x2[1], x2[2]);
    x3[3] = _mm512_subs_epi16(x2[0], x2[3]);
    btf_cospi32_0112_x32(w32, x2[6], x2[5], &x3[6], &x3[5]);
    for (int i = 0; i < 2; i++) {
        x3[8 + i]  = _mm512_adds_epi16(x1[8 + i], x2[11 - i]);
        x3[10 + i] = _mm512_subs_epi16(x1[9 - i], x2[10 + i]);
        x3[12 + i] = _mm512_subs_epi16(x1[15 - i], x2[12 + i]);
        x3[14 + i] = _mm512_adds_epi16(x1[14 + i], x2[13 - i]);
    }
    butterfly_x32(x3[0], x3[1], wpair_512(c32, 0, 1), wpair_512(c32, 1, 2), &output[0], &output[8]);
    butterfly_x32(x3[3], x3[2], wpair_512(c16, 0, 1), wpair_512(c16, 1, 2), &output[4], &output[12]);
    x4[4] = _mm512_adds_epi16(x2[4], x3[5]);
    x4[5] = _mm512_subs_epi16(x2[4], x3[5]);
    x4[6] = _mm512_subs_epi16(x2[7], x3[6]);
    x4[7] = _mm512_adds_epi16(x2[7], x3[6]);
    butterfly_x32(x3[14], x3[9], wpair_512(c16, 0, 1), wpair_512(c16, 1, 2), &x4[14], &x4[9]);
    butterfly_x32(x3[13], x3[10], wpair_512(c16, 1, 2), wpair_512(c16, 2, 3), &x4[13], &x4[10]);
    butterfly_x32(x4[7], x4[4], wpair_512(c8, 0, 1), wpair_512(c8, 1, 2), &output[2], &output[14]);
    butterfly_x32(x4[6], x4[5], wpair_512(c24, 1, 0), wpair_512(c24, 0, 3), &output[10], &output[6]);
    x5[8]  = _mm512_adds_epi16(x3[8], x4[9]);
    x5[9]  = _mm512_subs_epi16(x3[8], x4[9]);
    x5[10] = _mm512_subs_epi16(x3[11], x4[10]);
    x5[11] = _mm512_adds_epi16(x3[11], x4[10]);
    x5[12] = _mm512_adds_epi16(x3[12], x4[13]);
    x5[13] = _mm512_subs_epi16(x3[12], x4[13]);
    x5[14] = _mm512_subs_epi16(x3[15], x4[14]);
    x5[15] = _mm512_adds_epi16(x3[15], x4[14]);
    butterfly_x32(x5[15], x5[8], wpair_512(c4, 0, 1), wpair_512(c4, 1, 2), &output[1], &output[15]);
    butterfly_x32(x5[14], x5[9], wpair_512(c28, 1, 0), wpair_512(c28, 0, 3), &output[9], &output[7]);
    butterfly_x32(x5[13], x5[10], wpair_512(c20, 0, 1), wpair_512(c20, 1, 2), &output[5], &output[11]);
    butterfly_x32(x5[12], x5[11], wpair_512(c12, 1, 0), wpair_512(c12, 0, 3), &output[13], &output[3]);
}

void svt_lbd_fwd_txfm2d_16x32_dct_avx512(int16_t* input, int32_t* output, uint32_t stride) {
    __m512i       buf[32], cb[32];
    const __m512i zero = _mm512_setzero_si512();
    const __m512i rnd  = _mm512_set1_epi16(8);
    for (int r = 0; r < 32; r++) {
        buf[r] = _mm512_castsi256_si512(
            _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(input + r * stride)), 2));
    }
    fdct32_x32_avx512(buf, cb, 12);
    for (int k = 0; k < 32; k++) {
        cb[k] = _mm512_srai_epi16(_mm512_add_epi16(cb[k], rnd), 4);
    }
    transpose_32x32_epi16_avx512(cb, buf);
    fdct16_x32_avx512(buf, cb, 13);
    for (int k = 0; k < 16; k++) {
        cb[k] = round_shift_sqrt2_x32(cb[k]);
    }
    for (int k = 16; k < 32; k++) {
        cb[k] = zero;
    }
    transpose_32x32_epi16_avx512(cb, buf);
    for (int r = 0; r < 32; r++) {
        _mm512_storeu_si512((void*)(output + r * 16), _mm512_cvtepi16_epi32(_mm512_castsi512_si256(buf[r])));
    }
}

void svt_lbd_fwd_txfm2d_32x16_dct_avx512(int16_t* input, int32_t* output, uint32_t stride) {
    __m512i       buf[32], cb[32];
    const __m512i zero = _mm512_setzero_si512();
    const __m512i rnd  = _mm512_set1_epi16(8);
    for (int r = 0; r < 16; r++) {
        buf[r] = _mm512_slli_epi16(_mm512_loadu_si512((const void*)(input + r * stride)), 2);
    }
    fdct16_x32_avx512(buf, cb, 13);
    for (int k = 0; k < 16; k++) {
        cb[k] = _mm512_srai_epi16(_mm512_add_epi16(cb[k], rnd), 4);
    }
    for (int k = 16; k < 32; k++) {
        cb[k] = zero;
    }
    transpose_32x32_epi16_avx512(cb, buf);
    fdct32_x32_avx512(buf, cb, 13);
    for (int k = 0; k < 32; k++) {
        cb[k] = round_shift_sqrt2_x32(cb[k]);
    }
    transpose_32x32_epi16_avx512(cb, buf);
    for (int r = 0; r < 16; r++) {
        const __m256i lo = _mm512_castsi512_si256(buf[r]);
        const __m256i hi = _mm512_extracti64x4_epi64(buf[r], 1);
        _mm512_storeu_si512((void*)(output + r * 32 + 0), _mm512_cvtepi16_epi32(lo));
        _mm512_storeu_si512((void*)(output + r * 32 + 16), _mm512_cvtepi16_epi32(hi));
    }
}

// ---------------------------------------------------------------------------
// 64x64 int16 forward DCT (native AVX512BW), port of av1_fdct64_new_avx512.
//
// Bit-exact by construction: every btf_32_type0/1 maps to madd_epi16 with the
// full cospi weights (<=8192, fit int16) and >>cos_bit -- identical int32
// arithmetic. The cospi32 butterflies instead use mulhrs_epi16 (doubling
// Q15 multiply): mulhrs(x, cospi32<<(15-cos_bit)) == (x*cospi32 + rnd)>>cos_bit
// exactly, and stays int16 (no unpack/widen/pack). Pre-stages use saturating
// adds_epi16/subs_epi16. fwd_shift_64x64={0,-2,-2} keeps intermediates in int16.

// out0 = rs(in0*w0 + in1*w1, bit); out1 = rs(in0*w1 - in1*w0, bit)   (btf type0)
static INLINE void btf16_0_x32(int16_t w0, int16_t w1, __m512i in0, __m512i in1, __m512i* o0, __m512i* o1,
                               const __m512i rnd, int bit) {
    const __m512i wp0 = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)w1 << 16) | (uint16_t)w0)); // (w0, w1)
    const __m512i wp1 = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)(-w0) << 16) | (uint16_t)w1)); // (w1, -w0)
    const __m512i lo  = _mm512_unpacklo_epi16(in0, in1);
    const __m512i hi  = _mm512_unpackhi_epi16(in0, in1);
    *o0               = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(lo, wp0), rnd), bit),
                                           _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(hi, wp0), rnd), bit));
    *o1               = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(lo, wp1), rnd), bit),
                                           _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(hi, wp1), rnd), bit));
}

// btf_32_type1(w0,w1,in0,in1) == btf_32_type0(w1,w0,in1,in0)
static INLINE void btf16_1_x32(int16_t w0, int16_t w1, __m512i in0, __m512i in1, __m512i* o0, __m512i* o1,
                               const __m512i rnd, int bit) {
    btf16_0_x32(w1, w0, in1, in0, o0, o1, rnd, bit);
}

// btf_32_type0(cospi_m32, cospi_p32, in0, in1): out0=(in1-in0)*c32>>bit, out1=(in0+in1)*c32>>bit
static INLINE void btf_c32_x32(__m512i w32, __m512i in0, __m512i in1, __m512i* o0, __m512i* o1) {
    *o0 = _mm512_mulhrs_epi16(_mm512_subs_epi16(in1, in0), w32);
    *o1 = _mm512_mulhrs_epi16(_mm512_adds_epi16(in0, in1), w32);
}

#define A16(a, b) _mm512_adds_epi16((a), (b))
#define S16(a, b) _mm512_subs_epi16((a), (b))

// 64-point forward DCT, int16, 32 columns per zmm. Faithful port of the int32
// av1_fdct64_new_avx512 stage network. `output` holds all 64 coeff rows.
static void fdct64_x32_avx512(const __m512i* in, __m512i* output, int cos_bit) {
    const int32_t* cospi = cospi_arr(cos_bit);
    const __m512i  rnd   = _mm512_set1_epi32(1 << (cos_bit - 1));
    const __m512i  w32   = _mm512_set1_epi16((int16_t)(cospi[32] << (15 - cos_bit)));
    const int16_t  c32 = (int16_t)cospi[32], c16 = (int16_t)cospi[16], c48 = (int16_t)cospi[48];
    const int16_t  c8 = (int16_t)cospi[8], c56 = (int16_t)cospi[56], c40 = (int16_t)cospi[40], c24 = (int16_t)cospi[24];
    const int16_t  c4 = (int16_t)cospi[4], c60 = (int16_t)cospi[60], c36 = (int16_t)cospi[36], c28 = (int16_t)cospi[28];
    const int16_t  c20 = (int16_t)cospi[20], c44 = (int16_t)cospi[44], c52 = (int16_t)cospi[52],
                   c12 = (int16_t)cospi[12];
    const int16_t  c2 = (int16_t)cospi[2], c62 = (int16_t)cospi[62], c34 = (int16_t)cospi[34], c30 = (int16_t)cospi[30];
    const int16_t  c46 = (int16_t)cospi[46], c18 = (int16_t)cospi[18], c50 = (int16_t)cospi[50],
                   c14 = (int16_t)cospi[14];
    const int16_t  c54 = (int16_t)cospi[54], c10 = (int16_t)cospi[10], c42 = (int16_t)cospi[42],
                   c22 = (int16_t)cospi[22];
    const int16_t  c38 = (int16_t)cospi[38], c26 = (int16_t)cospi[26], c58 = (int16_t)cospi[58], c6 = (int16_t)cospi[6];
    const int16_t  c63 = (int16_t)cospi[63], c1 = (int16_t)cospi[1], c31 = (int16_t)cospi[31], c33 = (int16_t)cospi[33];
    const int16_t  c47 = (int16_t)cospi[47], c17 = (int16_t)cospi[17], c49 = (int16_t)cospi[49],
                   c15 = (int16_t)cospi[15];
    const int16_t  c55 = (int16_t)cospi[55], c9 = (int16_t)cospi[9], c41 = (int16_t)cospi[41], c23 = (int16_t)cospi[23];
    const int16_t  c39 = (int16_t)cospi[39], c25 = (int16_t)cospi[25], c57 = (int16_t)cospi[57], c7 = (int16_t)cospi[7];
    const int16_t  c59 = (int16_t)cospi[59], c5 = (int16_t)cospi[5], c37 = (int16_t)cospi[37], c27 = (int16_t)cospi[27];
    const int16_t  c43 = (int16_t)cospi[43], c21 = (int16_t)cospi[21], c53 = (int16_t)cospi[53],
                   c11 = (int16_t)cospi[11];
    const int16_t  c51 = (int16_t)cospi[51], c13 = (int16_t)cospi[13], c19 = (int16_t)cospi[19],
                   c45 = (int16_t)cospi[45];
    const int16_t  c35 = (int16_t)cospi[35], c29 = (int16_t)cospi[29], c3 = (int16_t)cospi[3], c61 = (int16_t)cospi[61];

    __m512i x1[64];
    for (int i = 0; i < 32; i++) {
        x1[i]      = A16(in[i], in[63 - i]);
        x1[63 - i] = S16(in[i], in[63 - i]);
    }
    // stage 2
    __m512i x2[54];
    for (int i = 0; i < 16; i++) {
        x2[i]      = A16(x1[i], x1[31 - i]);
        x2[31 - i] = S16(x1[i], x1[31 - i]);
    }
    for (int i = 0; i < 8; i++) {
        btf_c32_x32(w32, x1[40 + i], x1[55 - i], &x2[32 + i], &x2[47 - i]);
    }
    // stage 3
    __m512i x3[56];
    for (int i = 0; i < 8; i++) {
        x3[i]      = A16(x2[i], x2[15 - i]);
        x3[15 - i] = S16(x2[i], x2[15 - i]);
    }
    for (int i = 0; i < 4; i++) {
        btf_c32_x32(w32, x2[20 + i], x2[27 - i], &x3[16 + i], &x3[23 - i]);
    }
    for (int i = 0; i < 8; i++) {
        x3[32 + i] = A16(x1[32 + i], x2[39 - i]);
        x3[47 - i] = S16(x1[32 + i], x2[39 - i]);
    }
    for (int i = 0; i < 8; i++) {
        x3[24 + i] = A16(x1[63 - i], x2[40 + i]);
        x3[48 + i] = S16(x1[63 - i], x2[40 + i]);
    }
    // stage 4
    for (int i = 0; i < 4; i++) {
        x1[i]     = A16(x3[i], x3[7 - i]);
        x1[7 - i] = S16(x3[i], x3[7 - i]);
    }
    btf_c32_x32(w32, x3[10], x3[13], &x1[8], &x1[11]);
    btf_c32_x32(w32, x3[11], x3[12], &x1[9], &x1[10]);
    for (int i = 0; i < 4; i++) {
        x1[12 + i] = A16(x2[16 + i], x3[19 - i]);
        x1[19 - i] = S16(x2[16 + i], x3[19 - i]);
    }
    for (int i = 0; i < 4; i++) {
        x1[20 + i] = S16(x2[31 - i], x3[20 + i]);
        x1[27 - i] = A16(x2[31 - i], x3[20 + i]);
    }
    for (int i = 0; i < 4; i++) {
        btf16_0_x32(-c16, c48, x3[36 + i], x3[28 + i], &x1[28 + i], &x1[43 - i], rnd, cos_bit);
    }
    for (int i = 0; i < 4; i++) {
        btf16_0_x32(-c48, -c16, x3[40 + i], x3[55 - i], &x1[32 + i], &x1[39 - i], rnd, cos_bit);
    }
    // stage 5
    for (int i = 0; i < 2; i++) {
        x2[i]     = A16(x1[i], x1[3 - i]);
        x2[3 - i] = S16(x1[i], x1[3 - i]);
    }
    btf_c32_x32(w32, x1[5], x1[6], &x2[4], &x2[5]);
    for (int i = 0; i < 2; i++) {
        x2[6 + i] = A16(x3[8 + i], x1[9 - i]);
        x2[9 - i] = S16(x3[8 + i], x1[9 - i]);
    }
    for (int i = 0; i < 2; i++) {
        x2[10 + i] = S16(x3[15 - i], x1[10 + i]);
        x2[13 - i] = A16(x3[15 - i], x1[10 + i]);
    }
    btf16_0_x32(-c16, c48, x1[14], x1[25], &x2[14], &x2[21], rnd, cos_bit);
    btf16_0_x32(-c16, c48, x1[15], x1[24], &x2[15], &x2[20], rnd, cos_bit);
    btf16_0_x32(-c48, -c16, x1[16], x1[23], &x2[16], &x2[19], rnd, cos_bit);
    btf16_0_x32(-c48, -c16, x1[17], x1[22], &x2[17], &x2[18], rnd, cos_bit);
    for (int i = 0; i < 4; i++) {
        x2[22 + i] = A16(x3[32 + i], x1[31 - i]);
        x2[29 - i] = S16(x3[32 + i], x1[31 - i]);
    }
    for (int i = 0; i < 4; i++) {
        x2[30 + i] = S16(x3[47 - i], x1[32 + i]);
        x2[37 - i] = A16(x3[47 - i], x1[32 + i]);
    }
    for (int i = 0; i < 4; i++) {
        x2[38 + i] = A16(x3[48 + i], x1[39 - i]);
        x2[45 - i] = S16(x3[48 + i], x1[39 - i]);
    }
    for (int i = 0; i < 4; i++) {
        x2[46 + i] = S16(x3[24 + i], x1[40 + i]);
        x2[53 - i] = A16(x3[24 + i], x1[40 + i]);
    }
    // stage 6
    btf16_0_x32(c32, c32, x2[0], x2[1], &output[0], &output[32], rnd, cos_bit);
    btf16_1_x32(c48, c16, x2[2], x2[3], &output[16], &output[48], rnd, cos_bit);
    x3[0] = A16(x1[4], x2[4]);
    x3[1] = S16(x1[4], x2[4]);
    x3[2] = S16(x1[7], x2[5]);
    x3[3] = A16(x1[7], x2[5]);
    btf16_0_x32(-c16, c48, x2[7], x2[12], &x3[4], &x3[7], rnd, cos_bit);
    btf16_0_x32(-c48, -c16, x2[8], x2[11], &x3[5], &x3[6], rnd, cos_bit);
    x3[8]  = A16(x1[12], x2[15]);
    x3[11] = S16(x1[12], x2[15]);
    x3[9]  = A16(x1[13], x2[14]);
    x3[10] = S16(x1[13], x2[14]);
    x3[12] = S16(x1[19], x2[16]);
    x3[15] = A16(x1[19], x2[16]);
    x3[13] = S16(x1[18], x2[17]);
    x3[14] = A16(x1[18], x2[17]);
    x3[16] = A16(x1[20], x2[19]);
    x3[19] = S16(x1[20], x2[19]);
    x3[17] = A16(x1[21], x2[18]);
    x3[18] = S16(x1[21], x2[18]);
    x3[20] = S16(x1[27], x2[20]);
    x3[23] = A16(x1[27], x2[20]);
    x3[21] = S16(x1[26], x2[21]);
    x3[22] = A16(x1[26], x2[21]);
    btf16_0_x32(-c8, c56, x2[24], x2[51], &x3[24], &x3[39], rnd, cos_bit);
    btf16_0_x32(-c8, c56, x2[25], x2[50], &x3[25], &x3[38], rnd, cos_bit);
    btf16_0_x32(-c56, -c8, x2[26], x2[49], &x3[26], &x3[37], rnd, cos_bit);
    btf16_0_x32(-c56, -c8, x2[27], x2[48], &x3[27], &x3[36], rnd, cos_bit);
    btf16_0_x32(-c40, c24, x2[32], x2[43], &x3[28], &x3[35], rnd, cos_bit);
    btf16_0_x32(-c40, c24, x2[33], x2[42], &x3[29], &x3[34], rnd, cos_bit);
    btf16_0_x32(-c24, -c40, x2[34], x2[41], &x3[30], &x3[33], rnd, cos_bit);
    btf16_0_x32(-c24, -c40, x2[35], x2[40], &x3[31], &x3[32], rnd, cos_bit);
    // stage 7
    btf16_1_x32(c56, c8, x3[0], x3[3], &output[8], &output[56], rnd, cos_bit);
    btf16_1_x32(c24, c40, x3[1], x3[2], &output[40], &output[24], rnd, cos_bit);
    x1[0] = A16(x2[6], x3[4]);
    x1[1] = S16(x2[6], x3[4]);
    x1[2] = S16(x2[9], x3[5]);
    x1[3] = A16(x2[9], x3[5]);
    x1[4] = A16(x2[10], x3[6]);
    x1[5] = S16(x2[10], x3[6]);
    x1[6] = S16(x2[13], x3[7]);
    x1[7] = A16(x2[13], x3[7]);
    btf16_0_x32(-c8, c56, x3[9], x3[22], &x1[8], &x1[15], rnd, cos_bit);
    btf16_0_x32(-c56, -c8, x3[10], x3[21], &x1[9], &x1[14], rnd, cos_bit);
    btf16_0_x32(-c40, c24, x3[13], x3[18], &x1[10], &x1[13], rnd, cos_bit);
    btf16_0_x32(-c24, -c40, x3[14], x3[17], &x1[11], &x1[12], rnd, cos_bit);
    x1[16] = A16(x2[22], x3[25]);
    x1[17] = S16(x2[22], x3[25]);
    x1[19] = A16(x2[23], x3[24]);
    x1[20] = S16(x2[23], x3[24]);
    x1[18] = S16(x2[29], x3[26]);
    x1[21] = A16(x2[29], x3[26]);
    x1[22] = S16(x2[28], x3[27]);
    x1[23] = A16(x2[28], x3[27]);
    x1[24] = A16(x2[30], x3[29]);
    x1[25] = S16(x2[30], x3[29]);
    x1[26] = A16(x2[31], x3[28]);
    x1[27] = S16(x2[31], x3[28]);
    x1[28] = S16(x2[37], x3[30]);
    x1[29] = A16(x2[37], x3[30]);
    x1[30] = S16(x2[36], x3[31]);
    x1[31] = A16(x2[36], x3[31]);
    x1[32] = A16(x2[38], x3[33]);
    x1[33] = S16(x2[38], x3[33]);
    x1[34] = A16(x2[39], x3[32]);
    x1[35] = S16(x2[39], x3[32]);
    x1[36] = S16(x2[45], x3[34]);
    x1[37] = A16(x2[45], x3[34]);
    x1[38] = S16(x2[44], x3[35]);
    x1[39] = A16(x2[44], x3[35]);
    x1[40] = A16(x2[46], x3[37]);
    x1[41] = S16(x2[46], x3[37]);
    x1[42] = A16(x2[47], x3[36]);
    x1[43] = S16(x2[47], x3[36]);
    x1[44] = S16(x2[53], x3[38]);
    x1[45] = A16(x2[53], x3[38]);
    x1[46] = S16(x2[52], x3[39]);
    x1[47] = A16(x2[52], x3[39]);
    // stage 8
    btf16_1_x32(c60, c4, x1[0], x1[7], &output[4], &output[60], rnd, cos_bit);
    btf16_1_x32(c28, c36, x1[1], x1[6], &output[36], &output[28], rnd, cos_bit);
    btf16_1_x32(c44, c20, x1[2], x1[5], &output[20], &output[44], rnd, cos_bit);
    btf16_1_x32(c12, c52, x1[3], x1[4], &output[52], &output[12], rnd, cos_bit);
    x2[0]  = A16(x3[8], x1[8]);
    x2[1]  = S16(x3[8], x1[8]);
    x2[2]  = S16(x3[11], x1[9]);
    x2[3]  = A16(x3[11], x1[9]);
    x2[4]  = A16(x3[12], x1[10]);
    x2[5]  = S16(x3[12], x1[10]);
    x2[6]  = S16(x3[15], x1[11]);
    x2[7]  = A16(x3[15], x1[11]);
    x2[8]  = A16(x3[16], x1[12]);
    x2[9]  = S16(x3[16], x1[12]);
    x2[10] = S16(x3[19], x1[13]);
    x2[11] = A16(x3[19], x1[13]);
    x2[12] = A16(x3[20], x1[14]);
    x2[13] = S16(x3[20], x1[14]);
    x2[14] = S16(x3[23], x1[15]);
    x2[15] = A16(x3[23], x1[15]);
    btf16_0_x32(-c4, c60, x1[19], x1[47], &x2[16], &x2[31], rnd, cos_bit);
    btf16_0_x32(-c60, -c4, x1[20], x1[46], &x2[17], &x2[30], rnd, cos_bit);
    btf16_0_x32(-c36, c28, x1[22], x1[43], &x2[18], &x2[29], rnd, cos_bit);
    btf16_0_x32(-c28, -c36, x1[23], x1[42], &x2[19], &x2[28], rnd, cos_bit);
    btf16_0_x32(-c20, c44, x1[26], x1[39], &x2[20], &x2[27], rnd, cos_bit);
    btf16_0_x32(-c44, -c20, x1[27], x1[38], &x2[21], &x2[26], rnd, cos_bit);
    btf16_0_x32(-c52, c12, x1[30], x1[35], &x2[22], &x2[25], rnd, cos_bit);
    btf16_0_x32(-c12, -c52, x1[31], x1[34], &x2[23], &x2[24], rnd, cos_bit);
    // stage 9
    btf16_1_x32(c62, c2, x2[0], x2[15], &output[2], &output[62], rnd, cos_bit);
    btf16_1_x32(c30, c34, x2[1], x2[14], &output[34], &output[30], rnd, cos_bit);
    btf16_1_x32(c46, c18, x2[2], x2[13], &output[18], &output[46], rnd, cos_bit);
    btf16_1_x32(c14, c50, x2[3], x2[12], &output[50], &output[14], rnd, cos_bit);
    btf16_1_x32(c54, c10, x2[4], x2[11], &output[10], &output[54], rnd, cos_bit);
    btf16_1_x32(c22, c42, x2[5], x2[10], &output[42], &output[22], rnd, cos_bit);
    btf16_1_x32(c38, c26, x2[6], x2[9], &output[26], &output[38], rnd, cos_bit);
    btf16_1_x32(c6, c58, x2[7], x2[8], &output[58], &output[6], rnd, cos_bit);
    x3[0]  = A16(x1[16], x2[16]);
    x3[1]  = S16(x1[16], x2[16]);
    x3[2]  = S16(x1[17], x2[17]);
    x3[3]  = A16(x1[17], x2[17]);
    x3[4]  = A16(x1[18], x2[18]);
    x3[5]  = S16(x1[18], x2[18]);
    x3[6]  = S16(x1[21], x2[19]);
    x3[7]  = A16(x1[21], x2[19]);
    x3[8]  = A16(x1[24], x2[20]);
    x3[9]  = S16(x1[24], x2[20]);
    x3[10] = S16(x1[25], x2[21]);
    x3[11] = A16(x1[25], x2[21]);
    x3[12] = A16(x1[28], x2[22]);
    x3[13] = S16(x1[28], x2[22]);
    x3[14] = S16(x1[29], x2[23]);
    x3[15] = A16(x1[29], x2[23]);
    x3[16] = A16(x1[32], x2[24]);
    x3[17] = S16(x1[32], x2[24]);
    x3[18] = S16(x1[33], x2[25]);
    x3[19] = A16(x1[33], x2[25]);
    x3[20] = A16(x1[36], x2[26]);
    x3[21] = S16(x1[36], x2[26]);
    x3[22] = S16(x1[37], x2[27]);
    x3[23] = A16(x1[37], x2[27]);
    x3[24] = A16(x1[40], x2[28]);
    x3[25] = S16(x1[40], x2[28]);
    x3[26] = S16(x1[41], x2[29]);
    x3[27] = A16(x1[41], x2[29]);
    x3[28] = A16(x1[44], x2[30]);
    x3[29] = S16(x1[44], x2[30]);
    x3[30] = S16(x1[45], x2[31]);
    x3[31] = A16(x1[45], x2[31]);
    // stage 10
    btf16_1_x32(c63, c1, x3[0], x3[31], &output[1], &output[63], rnd, cos_bit);
    btf16_1_x32(c31, c33, x3[1], x3[30], &output[33], &output[31], rnd, cos_bit);
    btf16_1_x32(c47, c17, x3[2], x3[29], &output[17], &output[47], rnd, cos_bit);
    btf16_1_x32(c15, c49, x3[3], x3[28], &output[49], &output[15], rnd, cos_bit);
    btf16_1_x32(c55, c9, x3[4], x3[27], &output[9], &output[55], rnd, cos_bit);
    btf16_1_x32(c23, c41, x3[5], x3[26], &output[41], &output[23], rnd, cos_bit);
    btf16_1_x32(c39, c25, x3[6], x3[25], &output[25], &output[39], rnd, cos_bit);
    btf16_1_x32(c7, c57, x3[7], x3[24], &output[57], &output[7], rnd, cos_bit);
    btf16_1_x32(c59, c5, x3[8], x3[23], &output[5], &output[59], rnd, cos_bit);
    btf16_1_x32(c27, c37, x3[9], x3[22], &output[37], &output[27], rnd, cos_bit);
    btf16_1_x32(c43, c21, x3[10], x3[21], &output[21], &output[43], rnd, cos_bit);
    btf16_1_x32(c11, c53, x3[11], x3[20], &output[53], &output[11], rnd, cos_bit);
    btf16_1_x32(c51, c13, x3[12], x3[19], &output[13], &output[51], rnd, cos_bit);
    btf16_1_x32(c19, c45, x3[13], x3[18], &output[45], &output[19], rnd, cos_bit);
    btf16_1_x32(c35, c29, x3[14], x3[17], &output[29], &output[35], rnd, cos_bit);
    btf16_1_x32(c3, c61, x3[15], x3[16], &output[61], &output[3], rnd, cos_bit);
}

// 64x64 column pass in int16, emitting the post-round result as int32 in the
// layout the int32 row pipeline expects: out[p*4 + g] = coeff row p, cols
// 16g..16g+15. Column values fit int16 (peak ~8160), so this is bit-exact with
// the int32 column transform; the row pass stays int32 (values reach ~2^17).
void svt_lbd_fwd_col64_avx512(const int16_t* input, uint32_t stride, __m512i* out) {
    const __m512i r2 = _mm512_set1_epi16(2); // round for >>2 (shift[1] = -2)
    for (int g2 = 0; g2 < 2; g2++) { // two 32-column groups
        __m512i cin[64], cout[64];
        for (int p = 0; p < 64; p++) {
            cin[p] = _mm512_loadu_si512((const void*)(input + p * stride + 32 * g2));
        }
        fdct64_x32_avx512(cin, cout, 13); // fwd_cos_bit_col[TX_64X64] = 13
        for (int p = 0; p < 64; p++) {
            const __m512i v         = _mm512_srai_epi16(_mm512_adds_epi16(cout[p], r2), 2);
            const __m256i lo        = _mm512_castsi512_si256(v); // cols 32*g2 .. +15
            const __m256i hi        = _mm512_extracti64x4_epi64(v, 1); // cols 32*g2+16 .. +31
            out[p * 4 + 2 * g2 + 0] = _mm512_cvtepi16_epi32(lo);
            out[p * 4 + 2 * g2 + 1] = _mm512_cvtepi16_epi32(hi);
        }
    }
}

// 32x64 column pass: fdct64 on 32 columns (1 group), shift[0]=0, >>2 (shift[1]).
// Emits int32 layout out[p*2 + g] = row p, cols 16g..16g+15. Column fits int16.
void svt_lbd_fwd_col64_32w_avx512(const int16_t* input, uint32_t stride, __m512i* out) {
    const __m512i r2 = _mm512_set1_epi16(2);
    __m512i       cin[64], cout[64];
    for (int p = 0; p < 64; p++) {
        cin[p] = _mm512_loadu_si512((const void*)(input + p * stride));
    }
    fdct64_x32_avx512(cin, cout, 13);
    for (int p = 0; p < 64; p++) {
        const __m512i v = _mm512_srai_epi16(_mm512_adds_epi16(cout[p], r2), 2);
        out[p * 2 + 0]  = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v));
        out[p * 2 + 1]  = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v, 1));
    }
}

// 64x32 column pass: fdct32 on 64 columns (two 32-col groups), shift[0]=2, >>4
// (shift[1]). Identical to the 32x32 column transform, so bit-exact + fits int16.
// Emits int32 layout out[p*4 + g] = row p (0..31), cols 16g..16g+15.
void svt_lbd_fwd_col32_64w_avx512(const int16_t* input, uint32_t stride, __m512i* out) {
    const __m512i r8 = _mm512_set1_epi16(8); // round for >>4
    for (int g2 = 0; g2 < 2; g2++) {
        __m512i cin[32], cout[32];
        for (int p = 0; p < 32; p++) {
            cin[p] = _mm512_slli_epi16(_mm512_loadu_si512((const void*)(input + p * stride + 32 * g2)), 2);
        }
        fdct32_x32_avx512(cin, cout, 12);
        for (int p = 0; p < 32; p++) {
            const __m512i v         = _mm512_srai_epi16(_mm512_adds_epi16(cout[p], r8), 4);
            out[p * 4 + 2 * g2 + 0] = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v));
            out[p * 4 + 2 * g2 + 1] = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v, 1));
        }
    }
}

static INLINE void transpose_8x8_epi16_local(const __m128i* in, __m128i* out) {
    const __m128i a0 = _mm_unpacklo_epi16(in[0], in[1]), a1 = _mm_unpackhi_epi16(in[0], in[1]);
    const __m128i a2 = _mm_unpacklo_epi16(in[2], in[3]), a3 = _mm_unpackhi_epi16(in[2], in[3]);
    const __m128i a4 = _mm_unpacklo_epi16(in[4], in[5]), a5 = _mm_unpackhi_epi16(in[4], in[5]);
    const __m128i a6 = _mm_unpacklo_epi16(in[6], in[7]), a7 = _mm_unpackhi_epi16(in[6], in[7]);
    const __m128i b0 = _mm_unpacklo_epi32(a0, a2), b1 = _mm_unpackhi_epi32(a0, a2);
    const __m128i b2 = _mm_unpacklo_epi32(a1, a3), b3 = _mm_unpackhi_epi32(a1, a3);
    const __m128i b4 = _mm_unpacklo_epi32(a4, a6), b5 = _mm_unpackhi_epi32(a4, a6);
    const __m128i b6 = _mm_unpacklo_epi32(a5, a7), b7 = _mm_unpackhi_epi32(a5, a7);
    out[0] = _mm_unpacklo_epi64(b0, b4); out[1] = _mm_unpackhi_epi64(b0, b4);
    out[2] = _mm_unpacklo_epi64(b1, b5); out[3] = _mm_unpackhi_epi64(b1, b5);
    out[4] = _mm_unpacklo_epi64(b2, b6); out[5] = _mm_unpackhi_epi64(b2, b6);
    out[6] = _mm_unpacklo_epi64(b3, b7); out[7] = _mm_unpackhi_epi64(b3, b7);
}

static INLINE void btf_x8_local(__m128i in0, __m128i in1, __m128i w0, __m128i w1, __m128i* out0, __m128i* out1) {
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

static INLINE __m128i wp128_local(const int16_t* w, int a, int b) {
    return _mm_set1_epi32((int32_t)(((uint32_t)(uint16_t)w[b] << 16) | (uint16_t)w[a]));
}

static INLINE void btf_c32_x8_local(__m128i w32, __m128i a, __m128i b, __m128i* o0, __m128i* o1) {
    *o0 = _mm_mulhrs_epi16(_mm_adds_epi16(a, b), w32);
    *o1 = _mm_mulhrs_epi16(_mm_subs_epi16(a, b), w32);
}

// Computes only top 8 outputs (0..7) of 32-point DCT across 8 rows, splitting even/odd halves
// to minimize register pressure and eliminate the cross-TU row-pass boundary.
static INLINE void fdct32_x8_top8_local(const __m128i* input, __m128i* output, int cos_bit) {
    const int16_t* cospi = fwd_cospi_q13_avx512(cos_bit);
    const __m128i  w32   = _mm_set1_epi16((int16_t)(cospi[0] * 4));
    const int16_t *c32 = cospi + 4 * 0, *c16 = cospi + 4 * 1;
    const int16_t *c8 = cospi + 4 * 2, *c24 = cospi + 4 * 3;
    const int16_t *c4 = cospi + 4 * 4, *c12 = cospi + 4 * 5;
    const int16_t *c2 = cospi + 4 * 8, *c6 = cospi + 4 * 9;
    const int16_t *c10 = cospi + 4 * 10, *c14 = cospi + 4 * 11;
    __m128i        dummy;

    // Even half -> output[0, 2, 4, 6]
    {
        __m128i e1[16], e2[16], e3[16], e4[16], e5[16], e6[16];
        for (int i = 0; i < 16; ++i) e1[i] = _mm_adds_epi16(input[i], input[31 - i]);
        for (int i = 0; i < 8; ++i) {
            e2[i]     = _mm_adds_epi16(e1[i], e1[15 - i]);
            e2[8 + i] = _mm_subs_epi16(e1[7 - i], e1[8 + i]);
        }
        for (int i = 0; i < 4; ++i) {
            e3[i]     = _mm_adds_epi16(e2[i], e2[7 - i]);
            e3[4 + i] = _mm_subs_epi16(e2[3 - i], e2[4 + i]);
        }
        btf_c32_x8_local(w32, e2[13], e2[10], &e3[13], &e3[10]);
        btf_c32_x8_local(w32, e2[12], e2[11], &e3[12], &e3[11]);
        e4[0] = _mm_adds_epi16(e3[0], e3[3]);
        e4[1] = _mm_adds_epi16(e3[1], e3[2]);
        btf_c32_x8_local(w32, e3[6], e3[5], &e4[6], &e4[5]);
        for (int i = 0; i < 2; ++i) {
            e4[8 + i]  = _mm_adds_epi16(e2[8 + i], e3[11 - i]);
            e4[10 + i] = _mm_subs_epi16(e2[9 - i], e3[10 + i]);
            e4[12 + i] = _mm_subs_epi16(e2[15 - i], e3[12 + i]);
            e4[14 + i] = _mm_adds_epi16(e2[14 + i], e3[13 - i]);
        }
        btf_x8_local(e4[0], e4[1], wp128_local(c32, 0, 1), wp128_local(c32, 1, 2), &output[0], &dummy);
        e5[4] = _mm_adds_epi16(e3[4], e4[5]);
        e5[7] = _mm_adds_epi16(e3[7], e4[6]);
        btf_x8_local(e4[14], e4[9], wp128_local(c16, 0, 1), wp128_local(c16, 1, 2), &e5[14], &e5[9]);
        btf_x8_local(e4[13], e4[10], wp128_local(c16, 1, 2), wp128_local(c16, 2, 3), &e5[13], &e5[10]);
        btf_x8_local(e5[7], e5[4], wp128_local(c8, 0, 1), wp128_local(c8, 1, 2), &output[4], &dummy);
        (void)c24;
        e6[8]  = _mm_adds_epi16(e4[8], e5[9]);
        e6[11] = _mm_adds_epi16(e4[11], e5[10]);
        e6[12] = _mm_adds_epi16(e4[12], e5[13]);
        e6[15] = _mm_adds_epi16(e4[15], e5[14]);
        btf_x8_local(e6[15], e6[8], wp128_local(c4, 0, 1), wp128_local(c4, 1, 2), &output[2], &dummy);
        btf_x8_local(e6[12], e6[11], wp128_local(c12, 1, 0), wp128_local(c12, 0, 3), &dummy, &output[6]);
    }

    // Odd half -> output[1, 3, 5, 7]
    {
        __m128i o1[16], o2[16], o3[16], o4[16], o5[16], o6[16], o7[16];
        for (int i = 0; i < 16; ++i) o1[i] = _mm_subs_epi16(input[15 - i], input[16 + i]);
        for (int i = 0; i < 4; ++i) {
            btf_c32_x8_local(w32, o1[11 - i], o1[4 + i], &o2[11 - i], &o2[4 + i]);
        }
        for (int i = 0; i < 4; ++i) {
            o3[0 + i]  = _mm_adds_epi16(o1[0 + i], o2[7 - i]);
            o3[4 + i]  = _mm_subs_epi16(o1[3 - i], o2[4 + i]);
            o3[8 + i]  = _mm_subs_epi16(o1[15 - i], o2[8 + i]);
            o3[12 + i] = _mm_adds_epi16(o1[12 + i], o2[11 - i]);
        }
        btf_x8_local(o3[13], o3[2], wp128_local(c16, 0, 1), wp128_local(c16, 1, 2), &o4[13], &o4[2]);
        btf_x8_local(o3[12], o3[3], wp128_local(c16, 0, 1), wp128_local(c16, 1, 2), &o4[12], &o4[3]);
        btf_x8_local(o3[11], o3[4], wp128_local(c16, 1, 2), wp128_local(c16, 2, 3), &o4[11], &o4[4]);
        btf_x8_local(o3[10], o3[5], wp128_local(c16, 1, 2), wp128_local(c16, 2, 3), &o4[10], &o4[5]);
        for (int g = 0; g <= 8; g += 8) {
            for (int i = 0; i < 2; ++i) {
                o5[g + 0 + i] = _mm_adds_epi16(o3[g + 0 + i], o4[g + 3 - i]);
                o5[g + 2 + i] = _mm_subs_epi16(o3[g + 1 - i], o4[g + 2 + i]);
                o5[g + 4 + i] = _mm_subs_epi16(o3[g + 7 - i], o4[g + 4 + i]);
                o5[g + 6 + i] = _mm_adds_epi16(o3[g + 6 + i], o4[g + 5 - i]);
            }
        }
        btf_x8_local(o5[14], o5[1], wp128_local(c8, 0, 1), wp128_local(c8, 1, 2), &o6[14], &o6[1]);
        btf_x8_local(o5[13], o5[2], wp128_local(c8, 1, 2), wp128_local(c8, 2, 3), &o6[13], &o6[2]);
        btf_x8_local(o5[10], o5[5], wp128_local(c24, 1, 0), wp128_local(c24, 0, 3), &o6[10], &o6[5]);
        btf_x8_local(o5[9], o5[6], wp128_local(c24, 0, 3), wp128_local(c24, 3, 2), &o6[9], &o6[6]);
        for (int g = 0; g <= 12; g += 4) {
            o7[g + 0] = _mm_adds_epi16(o5[g + 0], o6[g + 1]);
            o7[g + 3] = _mm_adds_epi16(o5[g + 3], o6[g + 2]);
        }
        o7[4] = _mm_adds_epi16(o5[4], o6[5]);
        o7[11] = _mm_adds_epi16(o5[11], o6[10]);
        btf_x8_local(o7[15], o7[0], wp128_local(c2, 0, 1), wp128_local(c2, 1, 2), &output[1], &dummy);
        btf_x8_local(o7[12], o7[3], wp128_local(c14, 1, 0), wp128_local(c14, 0, 3), &dummy, &output[7]);
        btf_x8_local(o7[11], o7[4], wp128_local(c10, 0, 1), wp128_local(c10, 1, 2), &output[5], &dummy);
        btf_x8_local(o7[8], o7[7], wp128_local(c6, 1, 0), wp128_local(c6, 0, 3), &dummy, &output[3]);
    }
}

// 32x32 N4 DCT_DCT (8-bit, int16): single-TU column pass (top 8 freqs only, split even/odd
// from L1 loads) + 4x 8x8 transpose + fdct32_x8_top8_local + 1x 8x8 transpose.
void svt_lbd_fwd_txfm2d_32x32_N4_dct_avx512(int16_t* input, int32_t* output, uint32_t stride) {
    const int16_t* cospi = fwd_cospi_q13_avx512(12);
    const __m512i  w32   = _mm512_set1_epi16((short)(cospi[0] * 4));
    const int16_t *c32 = cospi + 4 * 0, *c16 = cospi + 4 * 1;
    const int16_t *c8 = cospi + 4 * 2, *c24 = cospi + 4 * 3;
    const int16_t *c4 = cospi + 4 * 4, *c12 = cospi + 4 * 5;
    const int16_t *c2 = cospi + 4 * 8, *c6 = cospi + 4 * 9;
    const int16_t *c10 = cospi + 4 * 10, *c14 = cospi + 4 * 11;
    const __m512i  rnd = _mm512_set1_epi16(8);
    __m512i        dummy;
    __m512i        top8[8];

    // Column pass EVEN half (top8[0, 2, 4, 6]) directly from L1 input loads.
    {
        __m512i e1[16], e2[16], e3[16], e4[16], e5[16], e6[16];
        for (int i = 0; i < 16; ++i) {
            const __m512i a = _mm512_slli_epi16(_mm512_loadu_si512((const void*)(input + i * stride)), 2);
            const __m512i b = _mm512_slli_epi16(_mm512_loadu_si512((const void*)(input + (31 - i) * stride)), 2);
            e1[i]           = _mm512_adds_epi16(a, b);
        }
        butterfly_dct_pre_x32(e1, e2, 16);
        butterfly_dct_pre_x32(e2, e3, 8);
        btf_cospi32_0112_x32(w32, e2[13], e2[10], &e3[13], &e3[10]);
        btf_cospi32_0112_x32(w32, e2[12], e2[11], &e3[12], &e3[11]);
        e4[0] = _mm512_adds_epi16(e3[0], e3[3]);
        e4[1] = _mm512_adds_epi16(e3[1], e3[2]);
        btf_cospi32_0112_x32(w32, e3[6], e3[5], &e4[6], &e4[5]);
        butterfly_dct_post_x32(e2 + 8, e3 + 8, e4 + 8, 8);
        butterfly_x32(e4[0], e4[1], wpair_512(c32, 0, 1), wpair_512(c32, 1, 2), &top8[0], &dummy);
        e5[4] = _mm512_adds_epi16(e3[4], e4[5]);
        e5[7] = _mm512_adds_epi16(e3[7], e4[6]);
        butterfly_x32(e4[14], e4[9], wpair_512(c16, 0, 1), wpair_512(c16, 1, 2), &e5[14], &e5[9]);
        butterfly_x32(e4[13], e4[10], wpair_512(c16, 1, 2), wpair_512(c16, 2, 3), &e5[13], &e5[10]);
        butterfly_x32(e5[7], e5[4], wpair_512(c8, 0, 1), wpair_512(c8, 1, 2), &top8[4], &dummy);
        e6[8]  = _mm512_adds_epi16(e4[8], e5[9]);
        e6[11] = _mm512_adds_epi16(e4[11], e5[10]);
        e6[12] = _mm512_adds_epi16(e4[12], e5[13]);
        e6[15] = _mm512_adds_epi16(e4[15], e5[14]);
        butterfly_x32(e6[15], e6[8], wpair_512(c4, 0, 1), wpair_512(c4, 1, 2), &top8[2], &dummy);
        butterfly_x32(e6[12], e6[11], wpair_512(c12, 1, 0), wpair_512(c12, 0, 3), &dummy, &top8[6]);
        top8[0] = _mm512_srai_epi16(_mm512_add_epi16(top8[0], rnd), 4);
        top8[2] = _mm512_srai_epi16(_mm512_add_epi16(top8[2], rnd), 4);
        top8[4] = _mm512_srai_epi16(_mm512_add_epi16(top8[4], rnd), 4);
        top8[6] = _mm512_srai_epi16(_mm512_add_epi16(top8[6], rnd), 4);
    }

    // Column pass ODD half (top8[1, 3, 5, 7]) directly from L1 input loads.
    {
        __m512i o1[16], o2[16], o3[16], o4[16], o5[16], o6[16], o7[16];
        for (int i = 0; i < 16; ++i) {
            const __m512i a = _mm512_slli_epi16(_mm512_loadu_si512((const void*)(input + (15 - i) * stride)), 2);
            const __m512i b = _mm512_slli_epi16(_mm512_loadu_si512((const void*)(input + (16 + i) * stride)), 2);
            o1[i]           = _mm512_subs_epi16(a, b);
        }
        btf_cospi32_0112_x32(w32, o1[11], o1[4], &o2[11], &o2[4]);
        btf_cospi32_0112_x32(w32, o1[10], o1[5], &o2[10], &o2[5]);
        btf_cospi32_0112_x32(w32, o1[9], o1[6], &o2[9], &o2[6]);
        btf_cospi32_0112_x32(w32, o1[8], o1[7], &o2[8], &o2[7]);
        butterfly_dct_post_x32(o1, o2, o3, 16);
        butterfly_x32(o3[13], o3[2], wpair_512(c16, 0, 1), wpair_512(c16, 1, 2), &o4[13], &o4[2]);
        butterfly_x32(o3[12], o3[3], wpair_512(c16, 0, 1), wpair_512(c16, 1, 2), &o4[12], &o4[3]);
        butterfly_x32(o3[11], o3[4], wpair_512(c16, 1, 2), wpair_512(c16, 2, 3), &o4[11], &o4[4]);
        butterfly_x32(o3[10], o3[5], wpair_512(c16, 1, 2), wpair_512(c16, 2, 3), &o4[10], &o4[5]);
        butterfly_dct_post_x32(o3, o4, o5, 8);
        butterfly_dct_post_x32(o3 + 8, o4 + 8, o5 + 8, 8);
        butterfly_x32(o5[14], o5[1], wpair_512(c8, 0, 1), wpair_512(c8, 1, 2), &o6[14], &o6[1]);
        butterfly_x32(o5[13], o5[2], wpair_512(c8, 1, 2), wpair_512(c8, 2, 3), &o6[13], &o6[2]);
        butterfly_x32(o5[10], o5[5], wpair_512(c24, 1, 0), wpair_512(c24, 0, 3), &o6[10], &o6[5]);
        butterfly_x32(o5[9], o5[6], wpair_512(c24, 0, 3), wpair_512(c24, 3, 2), &o6[9], &o6[6]);
        o7[0]  = _mm512_adds_epi16(o5[0], o6[1]);
        o7[3]  = _mm512_adds_epi16(o5[3], o6[2]);
        o7[4]  = _mm512_adds_epi16(o5[4], o6[5]);
        o7[7]  = _mm512_adds_epi16(o5[7], o6[6]);
        o7[8]  = _mm512_adds_epi16(o5[8], o6[9]);
        o7[11] = _mm512_adds_epi16(o5[11], o6[10]);
        o7[12] = _mm512_adds_epi16(o5[12], o6[13]);
        o7[15] = _mm512_adds_epi16(o5[15], o6[14]);
        butterfly_x32(o7[15], o7[0], wpair_512(c2, 0, 1), wpair_512(c2, 1, 2), &top8[1], &dummy);
        butterfly_x32(o7[12], o7[3], wpair_512(c14, 1, 0), wpair_512(c14, 0, 3), &dummy, &top8[7]);
        butterfly_x32(o7[11], o7[4], wpair_512(c10, 0, 1), wpair_512(c10, 1, 2), &top8[5], &dummy);
        butterfly_x32(o7[8], o7[7], wpair_512(c6, 1, 0), wpair_512(c6, 0, 3), &dummy, &top8[3]);
        top8[1] = _mm512_srai_epi16(_mm512_add_epi16(top8[1], rnd), 4);
        top8[3] = _mm512_srai_epi16(_mm512_add_epi16(top8[3], rnd), 4);
        top8[5] = _mm512_srai_epi16(_mm512_add_epi16(top8[5], rnd), 4);
        top8[7] = _mm512_srai_epi16(_mm512_add_epi16(top8[7], rnd), 4);
    }

    // Inline row pass: 4x 8x8 transpose -> fdct32_x8_top8_local -> 1x 8x8 transpose.
    __m128i t[4][8], rin[32], rout[8], out8[8];
    for (int r = 0; r < 8; r++) {
        const __m256i lo = _mm512_castsi512_si256(top8[r]);
        const __m256i hi = _mm512_extracti64x4_epi64(top8[r], 1);
        t[0][r]          = _mm256_castsi256_si128(lo);
        t[1][r]          = _mm256_extracti128_si256(lo, 1);
        t[2][r]          = _mm256_castsi256_si128(hi);
        t[3][r]          = _mm256_extracti128_si256(hi, 1);
    }
    for (int b = 0; b < 4; b++) {
        transpose_8x8_epi16_local(t[b], rin + b * 8);
    }
    fdct32_x8_top8_local(rin, rout, 12);
    transpose_8x8_epi16_local(rout, out8);

    const __m512i z = _mm512_setzero_si512();
    for (int r = 0; r < 8; r++) {
        _mm256_storeu_si256((__m256i*)(output + r * 32 + 0), _mm256_cvtepi16_epi32(out8[r]));
        _mm256_storeu_si256((__m256i*)(output + r * 32 + 8), _mm256_setzero_si256());
        _mm512_storeu_si512((__m512i*)(output + r * 32 + 16), z);
    }
    for (int r = 8; r < 32; r++) {
        _mm512_storeu_si512((__m512i*)(output + r * 32 + 0), z);
        _mm512_storeu_si512((__m512i*)(output + r * 32 + 16), z);
    }
}

// ---------------------------------------------------------------------------
// h_v2.3: Fast 8-bit DCT_DCT 64x64 energy forward transform (AVX-512BW/F)
//
// Eliminates the 16 KiB int32 column write, 16 KiB int32 transpose, 12 KiB
// discarded-quadrant output write/re-read, and 9.2 KiB av1_fdct64_new_avx512
// stack spills by:
//   1. Running the int16 column pass with even/odd split and transposing
//      directly into an 8 KiB int16 row16[64][64] buffer (no col16/int32 tmp).
//   2. Running the int32 row pass 16 columns at a time directly from row16,
//      even/odd split with scalar cospi broadcasts (no 64-ZMM constant array).
//   3. Accumulating discarded-quadrant energy directly in ZMM registers and
//      keeping only kept[64] (4 KiB) for the final 32x32 transpose.
// 100% bit-exact with svt_av1_fwd_txfm2d_64x64_energy_avx512.

static INLINE void transpose_8x16_to_row16_avx512(const __m256i* r, int16_t* dst0, int16_t* dst8) {
    const __m256i t0 = _mm256_unpacklo_epi16(r[0], r[1]);
    const __m256i t1 = _mm256_unpackhi_epi16(r[0], r[1]);
    const __m256i t2 = _mm256_unpacklo_epi16(r[2], r[3]);
    const __m256i t3 = _mm256_unpackhi_epi16(r[2], r[3]);
    const __m256i t4 = _mm256_unpacklo_epi16(r[4], r[5]);
    const __m256i t5 = _mm256_unpackhi_epi16(r[4], r[5]);
    const __m256i t6 = _mm256_unpacklo_epi16(r[6], r[7]);
    const __m256i t7 = _mm256_unpackhi_epi16(r[6], r[7]);

    const __m256i u0 = _mm256_unpacklo_epi32(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi32(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi32(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi32(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi32(t4, t6);
    const __m256i u5 = _mm256_unpackhi_epi32(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi32(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi32(t5, t7);

    const __m256i a[8] = {
        _mm256_unpacklo_epi64(u0, u4),
        _mm256_unpackhi_epi64(u0, u4),
        _mm256_unpacklo_epi64(u1, u5),
        _mm256_unpackhi_epi64(u1, u5),
        _mm256_unpacklo_epi64(u2, u6),
        _mm256_unpackhi_epi64(u2, u6),
        _mm256_unpacklo_epi64(u3, u7),
        _mm256_unpackhi_epi64(u3, u7),
    };
    for (int i = 0; i < 8; i++) {
        _mm_store_si128((__m128i*)(dst0 + i * 64), _mm256_castsi256_si128(a[i]));
        _mm_store_si128((__m128i*)(dst8 + i * 64), _mm256_extracti128_si256(a[i], 1));
    }
}

static const int16_t cospi_q10_512[64] = {
    1024, 1024, 1023, 1021, 1019, 1016, 1013, 1009, 1004, 999, 993, 987, 980, 972, 964, 955,
    946,  936,  926,  915,  903,  891,  878,  865,  851,  837, 822, 807, 792, 775, 759, 742,
    724,  706,  688,  669,  650,  630,  610,  590,  569,  548, 526, 505, 483, 460, 438, 415,
    392,  369,  345,  321,  297,  273,  249,  224,  200,  175, 150, 125, 100, 75,  50,  25,
};

static const int16_t cospi_q13_512[64] = {
    8192, 8190, 8182, 8170, 8153, 8130, 8103, 8071, 8035, 7993, 7946, 7895, 7839, 7779, 7713, 7643,
    7568, 7489, 7405, 7317, 7225, 7128, 7027, 6921, 6811, 6698, 6580, 6458, 6333, 6203, 6070, 5933,
    5793, 5649, 5501, 5351, 5197, 5040, 4880, 4717, 4551, 4383, 4212, 4038, 3862, 3683, 3503, 3320,
    3135, 2948, 2760, 2570, 2378, 2185, 1990, 1795, 1598, 1401, 1202, 1003, 803,  603,  402,  201,
};

// Even/odd sequential split of fdct64_x32_avx512 with compile-time cos_bit specialization
// and direct input reads (eliminates cin/rin stack copies and variable vpsrad shifts).
static inline __attribute__((always_inline)) void fdct64_x32_eo_core(
    const int16_t* in_ptr, const int64_t in_stride, __m512i* output, const int16_t* c, const int cos_bit) {
    const __m512i rnd = _mm512_set1_epi32(1 << (cos_bit - 1));
    const __m512i w32 = _mm512_set1_epi16((int16_t)(c[32] << (15 - cos_bit)));
    const int16_t c16 = c[16], c48 = c[48], c32 = c[32];
    const int16_t c8 = c[8], c56 = c[56], c40 = c[40], c24 = c[24];
    const int16_t c4 = c[4], c60 = c[60], c36 = c[36], c28 = c[28];
    const int16_t c20 = c[20], c44 = c[44], c52 = c[52], c12 = c[12];
    const int16_t c2 = c[2], c62 = c[62], c34 = c[34], c30 = c[30];
    const int16_t c46 = c[46], c18 = c[18], c50 = c[50], c14 = c[14];
    const int16_t c54 = c[54], c10 = c[10], c42 = c[42], c22 = c[22];
    const int16_t c38 = c[38], c26 = c[26], c58 = c[58], c6 = c[6];
    const int16_t c63 = c[63], c1 = c[1], c31 = c[31], c33 = c[33];
    const int16_t c47 = c[47], c17 = c[17], c49 = c[49], c15 = c[15];
    const int16_t c55 = c[55], c9 = c[9], c41 = c[41], c23 = c[23];
    const int16_t c39 = c[39], c25 = c[25], c57 = c[57], c7 = c[7];
    const int16_t c59 = c[59], c5 = c[5], c37 = c[37], c27 = c[27];
    const int16_t c43 = c[43], c21 = c[21], c53 = c[53], c11 = c[11];
    const int16_t c51 = c[51], c13 = c[13], c19 = c[19], c45 = c[45];
    const int16_t c35 = c[35], c29 = c[29], c3 = c[3], c61 = c[61];

#define LOAD_IN(idx) _mm512_loadu_si512((const void*)(in_ptr + (idx) * in_stride))

    // --- EVEN HALF: outputs 0, 2, ..., 62 ---
    {
        __m512i x1[28], x2[32], x3[24];
        for (int i = 0; i < 16; i++) {
            const __m512i a = A16(LOAD_IN(i), LOAD_IN(63 - i));
            const __m512i b = A16(LOAD_IN(31 - i), LOAD_IN(32 + i));
            x2[i]           = A16(a, b);
            x2[31 - i]      = S16(a, b);
        }
        for (int i = 0; i < 8; i++) {
            x3[i]      = A16(x2[i], x2[15 - i]);
            x3[15 - i] = S16(x2[i], x2[15 - i]);
        }
        for (int i = 0; i < 4; i++) {
            btf_c32_x32(w32, x2[20 + i], x2[27 - i], &x3[16 + i], &x3[23 - i]);
        }
        for (int i = 0; i < 4; i++) {
            x1[i]     = A16(x3[i], x3[7 - i]);
            x1[7 - i] = S16(x3[i], x3[7 - i]);
        }
        btf_c32_x32(w32, x3[10], x3[13], &x1[8], &x1[11]);
        btf_c32_x32(w32, x3[11], x3[12], &x1[9], &x1[10]);
        for (int i = 0; i < 4; i++) {
            x1[12 + i] = A16(x2[16 + i], x3[19 - i]);
            x1[19 - i] = S16(x2[16 + i], x3[19 - i]);
            x1[20 + i] = S16(x2[31 - i], x3[20 + i]);
            x1[27 - i] = A16(x2[31 - i], x3[20 + i]);
        }
        for (int i = 0; i < 2; i++) {
            x2[i]     = A16(x1[i], x1[3 - i]);
            x2[3 - i] = S16(x1[i], x1[3 - i]);
        }
        btf_c32_x32(w32, x1[5], x1[6], &x2[4], &x2[5]);
        for (int i = 0; i < 2; i++) {
            x2[6 + i]  = A16(x3[8 + i], x1[9 - i]);
            x2[9 - i]  = S16(x3[8 + i], x1[9 - i]);
            x2[10 + i] = S16(x3[15 - i], x1[10 + i]);
            x2[13 - i] = A16(x3[15 - i], x1[10 + i]);
        }
        btf16_0_x32(-c16, c48, x1[14], x1[25], &x2[14], &x2[21], rnd, cos_bit);
        btf16_0_x32(-c16, c48, x1[15], x1[24], &x2[15], &x2[20], rnd, cos_bit);
        btf16_0_x32(-c48, -c16, x1[16], x1[23], &x2[16], &x2[19], rnd, cos_bit);
        btf16_0_x32(-c48, -c16, x1[17], x1[22], &x2[17], &x2[18], rnd, cos_bit);
        // stage 6 even
        btf16_0_x32(c32, c32, x2[0], x2[1], &output[0], &output[32], rnd, cos_bit);
        btf16_1_x32(c48, c16, x2[2], x2[3], &output[16], &output[48], rnd, cos_bit);
        x3[0] = A16(x1[4], x2[4]);
        x3[1] = S16(x1[4], x2[4]);
        x3[2] = S16(x1[7], x2[5]);
        x3[3] = A16(x1[7], x2[5]);
        btf16_0_x32(-c16, c48, x2[7], x2[12], &x3[4], &x3[7], rnd, cos_bit);
        btf16_0_x32(-c48, -c16, x2[8], x2[11], &x3[5], &x3[6], rnd, cos_bit);
        x3[8]  = A16(x1[12], x2[15]);
        x3[11] = S16(x1[12], x2[15]);
        x3[9]  = A16(x1[13], x2[14]);
        x3[10] = S16(x1[13], x2[14]);
        x3[12] = S16(x1[19], x2[16]);
        x3[15] = A16(x1[19], x2[16]);
        x3[13] = S16(x1[18], x2[17]);
        x3[14] = A16(x1[18], x2[17]);
        x3[16] = A16(x1[20], x2[19]);
        x3[19] = S16(x1[20], x2[19]);
        x3[17] = A16(x1[21], x2[18]);
        x3[18] = S16(x1[21], x2[18]);
        x3[20] = S16(x1[27], x2[20]);
        x3[23] = A16(x1[27], x2[20]);
        x3[21] = S16(x1[26], x2[21]);
        x3[22] = A16(x1[26], x2[21]);
        // stage 7 even
        btf16_1_x32(c56, c8, x3[0], x3[3], &output[8], &output[56], rnd, cos_bit);
        btf16_1_x32(c24, c40, x3[1], x3[2], &output[40], &output[24], rnd, cos_bit);
        x1[0] = A16(x2[6], x3[4]);
        x1[1] = S16(x2[6], x3[4]);
        x1[2] = S16(x2[9], x3[5]);
        x1[3] = A16(x2[9], x3[5]);
        x1[4] = A16(x2[10], x3[6]);
        x1[5] = S16(x2[10], x3[6]);
        x1[6] = S16(x2[13], x3[7]);
        x1[7] = A16(x2[13], x3[7]);
        btf16_0_x32(-c8, c56, x3[9], x3[22], &x1[8], &x1[15], rnd, cos_bit);
        btf16_0_x32(-c56, -c8, x3[10], x3[21], &x1[9], &x1[14], rnd, cos_bit);
        btf16_0_x32(-c40, c24, x3[13], x3[18], &x1[10], &x1[13], rnd, cos_bit);
        btf16_0_x32(-c24, -c40, x3[14], x3[17], &x1[11], &x1[12], rnd, cos_bit);
        // stage 8 even
        btf16_1_x32(c60, c4, x1[0], x1[7], &output[4], &output[60], rnd, cos_bit);
        btf16_1_x32(c28, c36, x1[1], x1[6], &output[36], &output[28], rnd, cos_bit);
        btf16_1_x32(c44, c20, x1[2], x1[5], &output[20], &output[44], rnd, cos_bit);
        btf16_1_x32(c12, c52, x1[3], x1[4], &output[52], &output[12], rnd, cos_bit);
        x2[0]  = A16(x3[8], x1[8]);
        x2[1]  = S16(x3[8], x1[8]);
        x2[2]  = S16(x3[11], x1[9]);
        x2[3]  = A16(x3[11], x1[9]);
        x2[4]  = A16(x3[12], x1[10]);
        x2[5]  = S16(x3[12], x1[10]);
        x2[6]  = S16(x3[15], x1[11]);
        x2[7]  = A16(x3[15], x1[11]);
        x2[8]  = A16(x3[16], x1[12]);
        x2[9]  = S16(x3[16], x1[12]);
        x2[10] = S16(x3[19], x1[13]);
        x2[11] = A16(x3[19], x1[13]);
        x2[12] = A16(x3[20], x1[14]);
        x2[13] = S16(x3[20], x1[14]);
        x2[14] = S16(x3[23], x1[15]);
        x2[15] = A16(x3[23], x1[15]);
        // stage 9 even
        btf16_1_x32(c62, c2, x2[0], x2[15], &output[2], &output[62], rnd, cos_bit);
        btf16_1_x32(c30, c34, x2[1], x2[14], &output[34], &output[30], rnd, cos_bit);
        btf16_1_x32(c46, c18, x2[2], x2[13], &output[18], &output[46], rnd, cos_bit);
        btf16_1_x32(c14, c50, x2[3], x2[12], &output[50], &output[14], rnd, cos_bit);
        btf16_1_x32(c54, c10, x2[4], x2[11], &output[10], &output[54], rnd, cos_bit);
        btf16_1_x32(c22, c42, x2[5], x2[10], &output[42], &output[22], rnd, cos_bit);
        btf16_1_x32(c38, c26, x2[6], x2[9], &output[26], &output[38], rnd, cos_bit);
        btf16_1_x32(c6, c58, x2[7], x2[8], &output[58], &output[6], rnd, cos_bit);
    }

    // --- ODD HALF: outputs 1, 3, ..., 63 ---
    {
        __m512i o1[32], o2[16], o3[32], t1[32], t2[32];
        for (int i = 0; i < 8; i++) {
            o1[31 - i] = S16(LOAD_IN(i), LOAD_IN(63 - i));
            o1[i]      = S16(LOAD_IN(31 - i), LOAD_IN(32 + i));
        }
        for (int i = 0; i < 8; i++) {
            const __m512i a = S16(LOAD_IN(23 - i), LOAD_IN(40 + i));
            const __m512i b = S16(LOAD_IN(8 + i), LOAD_IN(55 - i));
            btf_c32_x32(w32, a, b, &o2[i], &o2[15 - i]);
        }
        for (int i = 0; i < 8; i++) {
            o3[8 + i]  = A16(o1[i], o2[7 - i]);
            o3[23 - i] = S16(o1[i], o2[7 - i]);
            o3[i]      = A16(o1[31 - i], o2[8 + i]);
            o3[24 + i] = S16(o1[31 - i], o2[8 + i]);
        }
        for (int i = 0; i < 4; i++) {
            btf16_0_x32(-c16, c48, o3[12 + i], o3[4 + i], &t1[i], &t1[15 - i], rnd, cos_bit);
            btf16_0_x32(-c48, -c16, o3[16 + i], o3[31 - i], &t1[4 + i], &t1[11 - i], rnd, cos_bit);
        }
        for (int i = 0; i < 4; i++) {
            t2[i]      = A16(o3[8 + i], t1[3 - i]);
            t2[7 - i]  = S16(o3[8 + i], t1[3 - i]);
            t2[8 + i]  = S16(o3[23 - i], t1[4 + i]);
            t2[15 - i] = A16(o3[23 - i], t1[4 + i]);
            t2[16 + i] = A16(o3[24 + i], t1[11 - i]);
            t2[23 - i] = S16(o3[24 + i], t1[11 - i]);
            t2[24 + i] = S16(o3[i], t1[12 + i]);
            t2[31 - i] = A16(o3[i], t1[12 + i]);
        }
        btf16_0_x32(-c8, c56, t2[2], t2[29], &o3[0], &o3[15], rnd, cos_bit);
        btf16_0_x32(-c8, c56, t2[3], t2[28], &o3[1], &o3[14], rnd, cos_bit);
        btf16_0_x32(-c56, -c8, t2[4], t2[27], &o3[2], &o3[13], rnd, cos_bit);
        btf16_0_x32(-c56, -c8, t2[5], t2[26], &o3[3], &o3[12], rnd, cos_bit);
        btf16_0_x32(-c40, c24, t2[10], t2[21], &o3[4], &o3[11], rnd, cos_bit);
        btf16_0_x32(-c40, c24, t2[11], t2[20], &o3[5], &o3[10], rnd, cos_bit);
        btf16_0_x32(-c24, -c40, t2[12], t2[19], &o3[6], &o3[9], rnd, cos_bit);
        btf16_0_x32(-c24, -c40, t2[13], t2[18], &o3[7], &o3[8], rnd, cos_bit);
        t1[0]  = A16(t2[0], o3[1]);   t1[1]  = S16(t2[0], o3[1]);
        t1[3]  = A16(t2[1], o3[0]);   t1[4]  = S16(t2[1], o3[0]);
        t1[2]  = S16(t2[7], o3[2]);   t1[5]  = A16(t2[7], o3[2]);
        t1[6]  = S16(t2[6], o3[3]);   t1[7]  = A16(t2[6], o3[3]);
        t1[8]  = A16(t2[8], o3[5]);   t1[9]  = S16(t2[8], o3[5]);
        t1[10] = A16(t2[9], o3[4]);   t1[11] = S16(t2[9], o3[4]);
        t1[12] = S16(t2[15], o3[6]);  t1[13] = A16(t2[15], o3[6]);
        t1[14] = S16(t2[14], o3[7]);  t1[15] = A16(t2[14], o3[7]);
        t1[16] = A16(t2[16], o3[9]);  t1[17] = S16(t2[16], o3[9]);
        t1[18] = A16(t2[17], o3[8]);  t1[19] = S16(t2[17], o3[8]);
        t1[20] = S16(t2[23], o3[10]); t1[21] = A16(t2[23], o3[10]);
        t1[22] = S16(t2[22], o3[11]); t1[23] = A16(t2[22], o3[11]);
        t1[24] = A16(t2[24], o3[13]); t1[25] = S16(t2[24], o3[13]);
        t1[26] = A16(t2[25], o3[12]); t1[27] = S16(t2[25], o3[12]);
        t1[28] = S16(t2[31], o3[14]); t1[29] = A16(t2[31], o3[14]);
        t1[30] = S16(t2[30], o3[15]); t1[31] = A16(t2[30], o3[15]);
        btf16_0_x32(-c4, c60, t1[3], t1[31], &t2[0], &t2[15], rnd, cos_bit);
        btf16_0_x32(-c60, -c4, t1[4], t1[30], &t2[1], &t2[14], rnd, cos_bit);
        btf16_0_x32(-c36, c28, t1[6], t1[27], &t2[2], &t2[13], rnd, cos_bit);
        btf16_0_x32(-c28, -c36, t1[7], t1[26], &t2[3], &t2[12], rnd, cos_bit);
        btf16_0_x32(-c20, c44, t1[10], t1[23], &t2[4], &t2[11], rnd, cos_bit);
        btf16_0_x32(-c44, -c20, t1[11], t1[22], &t2[5], &t2[10], rnd, cos_bit);
        btf16_0_x32(-c52, c12, t1[14], t1[19], &t2[6], &t2[9], rnd, cos_bit);
        btf16_0_x32(-c12, -c52, t1[15], t1[18], &t2[7], &t2[8], rnd, cos_bit);
        o3[0]  = A16(t1[0], t2[0]);   o3[1]  = S16(t1[0], t2[0]);
        o3[2]  = S16(t1[1], t2[1]);   o3[3]  = A16(t1[1], t2[1]);
        o3[4]  = A16(t1[2], t2[2]);   o3[5]  = S16(t1[2], t2[2]);
        o3[6]  = S16(t1[5], t2[3]);   o3[7]  = A16(t1[5], t2[3]);
        o3[8]  = A16(t1[8], t2[4]);   o3[9]  = S16(t1[8], t2[4]);
        o3[10] = S16(t1[9], t2[5]);   o3[11] = A16(t1[9], t2[5]);
        o3[12] = A16(t1[12], t2[6]);  o3[13] = S16(t1[12], t2[6]);
        o3[14] = S16(t1[13], t2[7]);  o3[15] = A16(t1[13], t2[7]);
        o3[16] = A16(t1[16], t2[8]);  o3[17] = S16(t1[16], t2[8]);
        o3[18] = S16(t1[17], t2[9]);  o3[19] = A16(t1[17], t2[9]);
        o3[20] = A16(t1[20], t2[10]); o3[21] = S16(t1[20], t2[10]);
        o3[22] = S16(t1[21], t2[11]); o3[23] = A16(t1[21], t2[11]);
        o3[24] = A16(t1[24], t2[12]); o3[25] = S16(t1[24], t2[12]);
        o3[26] = S16(t1[25], t2[13]); o3[27] = A16(t1[25], t2[13]);
        o3[28] = A16(t1[28], t2[14]); o3[29] = S16(t1[28], t2[14]);
        o3[30] = S16(t1[29], t2[15]); o3[31] = A16(t1[29], t2[15]);
        btf16_1_x32(c63, c1, o3[0], o3[31], &output[1], &output[63], rnd, cos_bit);
        btf16_1_x32(c31, c33, o3[1], o3[30], &output[33], &output[31], rnd, cos_bit);
        btf16_1_x32(c47, c17, o3[2], o3[29], &output[17], &output[47], rnd, cos_bit);
        btf16_1_x32(c15, c49, o3[3], o3[28], &output[49], &output[15], rnd, cos_bit);
        btf16_1_x32(c55, c9, o3[4], o3[27], &output[9], &output[55], rnd, cos_bit);
        btf16_1_x32(c23, c41, o3[5], o3[26], &output[41], &output[23], rnd, cos_bit);
        btf16_1_x32(c39, c25, o3[6], o3[25], &output[25], &output[39], rnd, cos_bit);
        btf16_1_x32(c7, c57, o3[7], o3[24], &output[57], &output[7], rnd, cos_bit);
        btf16_1_x32(c59, c5, o3[8], o3[23], &output[5], &output[59], rnd, cos_bit);
        btf16_1_x32(c27, c37, o3[9], o3[22], &output[37], &output[27], rnd, cos_bit);
        btf16_1_x32(c43, c21, o3[10], o3[21], &output[21], &output[43], rnd, cos_bit);
        btf16_1_x32(c11, c53, o3[11], o3[20], &output[53], &output[11], rnd, cos_bit);
        btf16_1_x32(c51, c13, o3[12], o3[19], &output[13], &output[51], rnd, cos_bit);
        btf16_1_x32(c19, c45, o3[13], o3[18], &output[45], &output[19], rnd, cos_bit);
        btf16_1_x32(c35, c29, o3[14], o3[17], &output[29], &output[35], rnd, cos_bit);
        btf16_1_x32(c3, c61, o3[15], o3[16], &output[61], &output[3], rnd, cos_bit);
    }

#undef LOAD_IN
}

static __attribute__((noinline)) void fdct64_x32_eo_13(const int16_t* in_ptr, const int64_t in_stride,
                                                       __m512i* output) {
    fdct64_x32_eo_core(in_ptr, in_stride, output, cospi_q13_512, 13);
}

static __attribute__((noinline)) void fdct64_x32_eo_10(const int16_t* in_ptr, __m512i* output) {
    fdct64_x32_eo_core(in_ptr, 64, output, cospi_q10_512, 10);
}

static INLINE __m512i energy_acc_i32_avx512(__m512i acc, const __m512i v) {
    acc             = _mm512_add_epi64(acc, _mm512_mul_epi32(v, v));
    const __m512i h = _mm512_srli_epi64(v, 32);
    return _mm512_add_epi64(acc, _mm512_mul_epi32(h, h));
}

// 32-bit butterfly with scalar memory-broadcast weights (zero ZMM const arrays).
static INLINE void btf32_0_sc(int32_t w0, int32_t w1, __m512i in0, __m512i in1, __m512i* o0, __m512i* o1,
                              const __m512i rnd, int bit) {
    const __m512i vw0 = _mm512_set1_epi32(w0);
    const __m512i vw1 = _mm512_set1_epi32(w1);
    *o0 = _mm512_srai_epi32(
        _mm512_add_epi32(_mm512_add_epi32(_mm512_mullo_epi32(in0, vw0), _mm512_mullo_epi32(in1, vw1)), rnd), bit);
    *o1 = _mm512_srai_epi32(
        _mm512_add_epi32(_mm512_sub_epi32(_mm512_mullo_epi32(in0, vw1), _mm512_mullo_epi32(in1, vw0)), rnd), bit);
}

static INLINE void btf32_1_sc(int32_t w0, int32_t w1, __m512i in0, __m512i in1, __m512i* o0, __m512i* o1,
                              const __m512i rnd, int bit) {
    btf32_0_sc(w1, w0, in1, in0, o0, o1, rnd, bit);
}

// btf32_0(-c32, +c32, a, b): exact identity using 2 mulls instead of 4.
static INLINE void btf32_c32_sc(__m512i vc32, __m512i in0, __m512i in1, __m512i* o0, __m512i* o1,
                                const __m512i rnd, int bit) {
    *o0 = _mm512_srai_epi32(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_sub_epi32(in1, in0), vc32), rnd), bit);
    *o1 = _mm512_srai_epi32(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_add_epi32(in0, in1), vc32), rnd), bit);
}

#define A32(a, b) _mm512_add_epi32((a), (b))
#define S32(a, b) _mm512_sub_epi32((a), (b))

// Single 16-row group of the int32 64-point row DCT:
//   - Widens input from row16[p * 64 + g * 16] on the fly (no 16 KiB in[256]).
//   - Even/odd sequential split + scalar cospi broadcasts (cuts 9.2 KiB spills).
//   - Keeps only idx < 32 when keep_top != 0; accumulates energy directly in e0/e1.
static void fdct64_row_energy_x16_avx512(const int16_t* row16, int g, int keep_top, __m512i* kept, __m512i* e0,
                                         __m512i* e1) {
    const int      cos_bit = 10; // fwd_cos_bit_row[TX_64X64][TX_64X64]
    const int32_t* c       = cospi_arr(cos_bit);
    const __m512i  rnd     = _mm512_set1_epi32(1 << (cos_bit - 1));
    const __m512i  r2      = _mm512_set1_epi32(2);
    const __m512i  vc32    = _mm512_set1_epi32(c[32]);

#define EMIT(idx, val, eacc)                                                                                           \
    do {                                                                                                               \
        const __m512i _v = _mm512_srai_epi32(_mm512_add_epi32((val), r2), 2);                                          \
        if (keep_top && (idx) < 32) {                                                                                  \
            kept[(idx) * 2 + g] = _v;                                                                                  \
        } else {                                                                                                       \
            *(eacc) = energy_acc_i32_avx512(*(eacc), _v);                                                              \
        }                                                                                                              \
    } while (0)

#define LOAD16(p) _mm512_cvtepi16_epi32(_mm256_load_si256((const __m256i*)(row16 + (p) * 64 + g * 16)))

    // --- EVEN HALF: outputs 0, 2, ..., 62 ---
    {
        __m512i x1[32], x2[32], x3[24], oa, ob;
        for (int i = 0; i < 32; i++) {
            x1[i] = A32(LOAD16(i), LOAD16(63 - i));
        }
        for (int i = 0; i < 16; i++) {
            x2[i]      = A32(x1[i], x1[31 - i]);
            x2[31 - i] = S32(x1[i], x1[31 - i]);
        }
        for (int i = 0; i < 8; i++) {
            x3[i]      = A32(x2[i], x2[15 - i]);
            x3[15 - i] = S32(x2[i], x2[15 - i]);
        }
        for (int i = 0; i < 4; i++) {
            btf32_c32_sc(vc32, x2[20 + i], x2[27 - i], &x3[16 + i], &x3[23 - i], rnd, cos_bit);
        }
        for (int i = 0; i < 4; i++) {
            x1[i]     = A32(x3[i], x3[7 - i]);
            x1[7 - i] = S32(x3[i], x3[7 - i]);
        }
        btf32_c32_sc(vc32, x3[10], x3[13], &x1[8], &x1[11], rnd, cos_bit);
        btf32_c32_sc(vc32, x3[11], x3[12], &x1[9], &x1[10], rnd, cos_bit);
        for (int i = 0; i < 4; i++) {
            x1[12 + i] = A32(x2[16 + i], x3[19 - i]);
            x1[19 - i] = S32(x2[16 + i], x3[19 - i]);
            x1[20 + i] = S32(x2[31 - i], x3[20 + i]);
            x1[27 - i] = A32(x2[31 - i], x3[20 + i]);
        }
        for (int i = 0; i < 2; i++) {
            x2[i]     = A32(x1[i], x1[3 - i]);
            x2[3 - i] = S32(x1[i], x1[3 - i]);
        }
        btf32_c32_sc(vc32, x1[5], x1[6], &x2[4], &x2[5], rnd, cos_bit);
        for (int i = 0; i < 2; i++) {
            x2[6 + i]  = A32(x3[8 + i], x1[9 - i]);
            x2[9 - i]  = S32(x3[8 + i], x1[9 - i]);
            x2[10 + i] = S32(x3[15 - i], x1[10 + i]);
            x2[13 - i] = A32(x3[15 - i], x1[10 + i]);
        }
        btf32_0_sc(-c[16], c[48], x1[14], x1[25], &x2[14], &x2[21], rnd, cos_bit);
        btf32_0_sc(-c[16], c[48], x1[15], x1[24], &x2[15], &x2[20], rnd, cos_bit);
        btf32_0_sc(-c[48], -c[16], x1[16], x1[23], &x2[16], &x2[19], rnd, cos_bit);
        btf32_0_sc(-c[48], -c[16], x1[17], x1[22], &x2[17], &x2[18], rnd, cos_bit);
        // stage 6 even
        btf32_0_sc(c[32], c[32], x2[0], x2[1], &oa, &ob, rnd, cos_bit);
        EMIT(0, oa, e0); EMIT(32, ob, e0);
        btf32_1_sc(c[48], c[16], x2[2], x2[3], &oa, &ob, rnd, cos_bit);
        EMIT(16, oa, e0); EMIT(48, ob, e0);
        x3[0] = A32(x1[4], x2[4]);
        x3[1] = S32(x1[4], x2[4]);
        x3[2] = S32(x1[7], x2[5]);
        x3[3] = A32(x1[7], x2[5]);
        btf32_0_sc(-c[16], c[48], x2[7], x2[12], &x3[4], &x3[7], rnd, cos_bit);
        btf32_0_sc(-c[48], -c[16], x2[8], x2[11], &x3[5], &x3[6], rnd, cos_bit);
        x3[8]  = A32(x1[12], x2[15]);
        x3[11] = S32(x1[12], x2[15]);
        x3[9]  = A32(x1[13], x2[14]);
        x3[10] = S32(x1[13], x2[14]);
        x3[12] = S32(x1[19], x2[16]);
        x3[15] = A32(x1[19], x2[16]);
        x3[13] = S32(x1[18], x2[17]);
        x3[14] = A32(x1[18], x2[17]);
        x3[16] = A32(x1[20], x2[19]);
        x3[19] = S32(x1[20], x2[19]);
        x3[17] = A32(x1[21], x2[18]);
        x3[18] = S32(x1[21], x2[18]);
        x3[20] = S32(x1[27], x2[20]);
        x3[23] = A32(x1[27], x2[20]);
        x3[21] = S32(x1[26], x2[21]);
        x3[22] = A32(x1[26], x2[21]);
        // stage 7 even
        btf32_1_sc(c[56], c[8], x3[0], x3[3], &oa, &ob, rnd, cos_bit);
        EMIT(8, oa, e0); EMIT(56, ob, e0);
        btf32_1_sc(c[24], c[40], x3[1], x3[2], &oa, &ob, rnd, cos_bit);
        EMIT(40, oa, e0); EMIT(24, ob, e0);
        x1[0] = A32(x2[6], x3[4]);
        x1[1] = S32(x2[6], x3[4]);
        x1[2] = S32(x2[9], x3[5]);
        x1[3] = A32(x2[9], x3[5]);
        x1[4] = A32(x2[10], x3[6]);
        x1[5] = S32(x2[10], x3[6]);
        x1[6] = S32(x2[13], x3[7]);
        x1[7] = A32(x2[13], x3[7]);
        btf32_0_sc(-c[8], c[56], x3[9], x3[22], &x1[8], &x1[15], rnd, cos_bit);
        btf32_0_sc(-c[56], -c[8], x3[10], x3[21], &x1[9], &x1[14], rnd, cos_bit);
        btf32_0_sc(-c[40], c[24], x3[13], x3[18], &x1[10], &x1[13], rnd, cos_bit);
        btf32_0_sc(-c[24], -c[40], x3[14], x3[17], &x1[11], &x1[12], rnd, cos_bit);
        // stage 8 even
        btf32_1_sc(c[60], c[4], x1[0], x1[7], &oa, &ob, rnd, cos_bit);
        EMIT(4, oa, e0); EMIT(60, ob, e0);
        btf32_1_sc(c[28], c[36], x1[1], x1[6], &oa, &ob, rnd, cos_bit);
        EMIT(36, oa, e0); EMIT(28, ob, e0);
        btf32_1_sc(c[44], c[20], x1[2], x1[5], &oa, &ob, rnd, cos_bit);
        EMIT(20, oa, e0); EMIT(44, ob, e0);
        btf32_1_sc(c[12], c[52], x1[3], x1[4], &oa, &ob, rnd, cos_bit);
        EMIT(52, oa, e0); EMIT(12, ob, e0);
        x2[0]  = A32(x3[8], x1[8]);
        x2[1]  = S32(x3[8], x1[8]);
        x2[2]  = S32(x3[11], x1[9]);
        x2[3]  = A32(x3[11], x1[9]);
        x2[4]  = A32(x3[12], x1[10]);
        x2[5]  = S32(x3[12], x1[10]);
        x2[6]  = S32(x3[15], x1[11]);
        x2[7]  = A32(x3[15], x1[11]);
        x2[8]  = A32(x3[16], x1[12]);
        x2[9]  = S32(x3[16], x1[12]);
        x2[10] = S32(x3[19], x1[13]);
        x2[11] = A32(x3[19], x1[13]);
        x2[12] = A32(x3[20], x1[14]);
        x2[13] = S32(x3[20], x1[14]);
        x2[14] = S32(x3[23], x1[15]);
        x2[15] = A32(x3[23], x1[15]);
        // stage 9 even
        btf32_1_sc(c[62], c[2], x2[0], x2[15], &oa, &ob, rnd, cos_bit);
        EMIT(2, oa, e0); EMIT(62, ob, e0);
        btf32_1_sc(c[30], c[34], x2[1], x2[14], &oa, &ob, rnd, cos_bit);
        EMIT(34, oa, e0); EMIT(30, ob, e0);
        btf32_1_sc(c[46], c[18], x2[2], x2[13], &oa, &ob, rnd, cos_bit);
        EMIT(18, oa, e0); EMIT(46, ob, e0);
        btf32_1_sc(c[14], c[50], x2[3], x2[12], &oa, &ob, rnd, cos_bit);
        EMIT(50, oa, e0); EMIT(14, ob, e0);
        btf32_1_sc(c[54], c[10], x2[4], x2[11], &oa, &ob, rnd, cos_bit);
        EMIT(10, oa, e0); EMIT(54, ob, e0);
        btf32_1_sc(c[22], c[42], x2[5], x2[10], &oa, &ob, rnd, cos_bit);
        EMIT(42, oa, e0); EMIT(22, ob, e0);
        btf32_1_sc(c[38], c[26], x2[6], x2[9], &oa, &ob, rnd, cos_bit);
        EMIT(26, oa, e0); EMIT(38, ob, e0);
        btf32_1_sc(c[6], c[58], x2[7], x2[8], &oa, &ob, rnd, cos_bit);
        EMIT(58, oa, e0); EMIT(6, ob, e0);
    }

    // --- ODD HALF: outputs 1, 3, ..., 63 ---
    {
        __m512i o1[32], o2[16], o3[32], t1[32], t2[32], oa, ob;
        for (int i = 0; i < 32; i++) {
            o1[31 - i] = S32(LOAD16(i), LOAD16(63 - i));
        }
        for (int i = 0; i < 8; i++) {
            btf32_c32_sc(vc32, o1[8 + i], o1[23 - i], &o2[i], &o2[15 - i], rnd, cos_bit);
        }
        for (int i = 0; i < 8; i++) {
            o3[8 + i]  = A32(o1[i], o2[7 - i]);
            o3[23 - i] = S32(o1[i], o2[7 - i]);
            o3[i]      = A32(o1[31 - i], o2[8 + i]);
            o3[24 + i] = S32(o1[31 - i], o2[8 + i]);
        }
        for (int i = 0; i < 4; i++) {
            btf32_0_sc(-c[16], c[48], o3[12 + i], o3[4 + i], &t1[i], &t1[15 - i], rnd, cos_bit);
            btf32_0_sc(-c[48], -c[16], o3[16 + i], o3[31 - i], &t1[4 + i], &t1[11 - i], rnd, cos_bit);
        }
        for (int i = 0; i < 4; i++) {
            t2[i]      = A32(o3[8 + i], t1[3 - i]);
            t2[7 - i]  = S32(o3[8 + i], t1[3 - i]);
            t2[8 + i]  = S32(o3[23 - i], t1[4 + i]);
            t2[15 - i] = A32(o3[23 - i], t1[4 + i]);
            t2[16 + i] = A32(o3[24 + i], t1[11 - i]);
            t2[23 - i] = S32(o3[24 + i], t1[11 - i]);
            t2[24 + i] = S32(o3[i], t1[12 + i]);
            t2[31 - i] = A32(o3[i], t1[12 + i]);
        }
        btf32_0_sc(-c[8], c[56], t2[2], t2[29], &o3[0], &o3[15], rnd, cos_bit);
        btf32_0_sc(-c[8], c[56], t2[3], t2[28], &o3[1], &o3[14], rnd, cos_bit);
        btf32_0_sc(-c[56], -c[8], t2[4], t2[27], &o3[2], &o3[13], rnd, cos_bit);
        btf32_0_sc(-c[56], -c[8], t2[5], t2[26], &o3[3], &o3[12], rnd, cos_bit);
        btf32_0_sc(-c[40], c[24], t2[10], t2[21], &o3[4], &o3[11], rnd, cos_bit);
        btf32_0_sc(-c[40], c[24], t2[11], t2[20], &o3[5], &o3[10], rnd, cos_bit);
        btf32_0_sc(-c[24], -c[40], t2[12], t2[19], &o3[6], &o3[9], rnd, cos_bit);
        btf32_0_sc(-c[24], -c[40], t2[13], t2[18], &o3[7], &o3[8], rnd, cos_bit);
        t1[0]  = A32(t2[0], o3[1]);   t1[1]  = S32(t2[0], o3[1]);
        t1[3]  = A32(t2[1], o3[0]);   t1[4]  = S32(t2[1], o3[0]);
        t1[2]  = S32(t2[7], o3[2]);   t1[5]  = A32(t2[7], o3[2]);
        t1[6]  = S32(t2[6], o3[3]);   t1[7]  = A32(t2[6], o3[3]);
        t1[8]  = A32(t2[8], o3[5]);   t1[9]  = S32(t2[8], o3[5]);
        t1[10] = A32(t2[9], o3[4]);   t1[11] = S32(t2[9], o3[4]);
        t1[12] = S32(t2[15], o3[6]);  t1[13] = A32(t2[15], o3[6]);
        t1[14] = S32(t2[14], o3[7]);  t1[15] = A32(t2[14], o3[7]);
        t1[16] = A32(t2[16], o3[9]);  t1[17] = S32(t2[16], o3[9]);
        t1[18] = A32(t2[17], o3[8]);  t1[19] = S32(t2[17], o3[8]);
        t1[20] = S32(t2[23], o3[10]); t1[21] = A32(t2[23], o3[10]);
        t1[22] = S32(t2[22], o3[11]); t1[23] = A32(t2[22], o3[11]);
        t1[24] = A32(t2[24], o3[13]); t1[25] = S32(t2[24], o3[13]);
        t1[26] = A32(t2[25], o3[12]); t1[27] = S32(t2[25], o3[12]);
        t1[28] = S32(t2[31], o3[14]); t1[29] = A32(t2[31], o3[14]);
        t1[30] = S32(t2[30], o3[15]); t1[31] = A32(t2[30], o3[15]);
        btf32_0_sc(-c[4], c[60], t1[3], t1[31], &t2[0], &t2[15], rnd, cos_bit);
        btf32_0_sc(-c[60], -c[4], t1[4], t1[30], &t2[1], &t2[14], rnd, cos_bit);
        btf32_0_sc(-c[36], c[28], t1[6], t1[27], &t2[2], &t2[13], rnd, cos_bit);
        btf32_0_sc(-c[28], -c[36], t1[7], t1[26], &t2[3], &t2[12], rnd, cos_bit);
        btf32_0_sc(-c[20], c[44], t1[10], t1[23], &t2[4], &t2[11], rnd, cos_bit);
        btf32_0_sc(-c[44], -c[20], t1[11], t1[22], &t2[5], &t2[10], rnd, cos_bit);
        btf32_0_sc(-c[52], c[12], t1[14], t1[19], &t2[6], &t2[9], rnd, cos_bit);
        btf32_0_sc(-c[12], -c[52], t1[15], t1[18], &t2[7], &t2[8], rnd, cos_bit);
        o3[0]  = A32(t1[0], t2[0]);   o3[1]  = S32(t1[0], t2[0]);
        o3[2]  = S32(t1[1], t2[1]);   o3[3]  = A32(t1[1], t2[1]);
        o3[4]  = A32(t1[2], t2[2]);   o3[5]  = S32(t1[2], t2[2]);
        o3[6]  = S32(t1[5], t2[3]);   o3[7]  = A32(t1[5], t2[3]);
        o3[8]  = A32(t1[8], t2[4]);   o3[9]  = S32(t1[8], t2[4]);
        o3[10] = S32(t1[9], t2[5]);   o3[11] = A32(t1[9], t2[5]);
        o3[12] = A32(t1[12], t2[6]);  o3[13] = S32(t1[12], t2[6]);
        o3[14] = S32(t1[13], t2[7]);  o3[15] = A32(t1[13], t2[7]);
        o3[16] = A32(t1[16], t2[8]);  o3[17] = S32(t1[16], t2[8]);
        o3[18] = S32(t1[17], t2[9]);  o3[19] = A32(t1[17], t2[9]);
        o3[20] = A32(t1[20], t2[10]); o3[21] = S32(t1[20], t2[10]);
        o3[22] = S32(t1[21], t2[11]); o3[23] = A32(t1[21], t2[11]);
        o3[24] = A32(t1[24], t2[12]); o3[25] = S32(t1[24], t2[12]);
        o3[26] = S32(t1[25], t2[13]); o3[27] = A32(t1[25], t2[13]);
        o3[28] = A32(t1[28], t2[14]); o3[29] = S32(t1[28], t2[14]);
        o3[30] = S32(t1[29], t2[15]); o3[31] = A32(t1[29], t2[15]);
        btf32_1_sc(c[63], c[1], o3[0], o3[31], &oa, &ob, rnd, cos_bit);
        EMIT(1, oa, e1); EMIT(63, ob, e1);
        btf32_1_sc(c[31], c[33], o3[1], o3[30], &oa, &ob, rnd, cos_bit);
        EMIT(33, oa, e1); EMIT(31, ob, e1);
        btf32_1_sc(c[47], c[17], o3[2], o3[29], &oa, &ob, rnd, cos_bit);
        EMIT(17, oa, e1); EMIT(47, ob, e1);
        btf32_1_sc(c[15], c[49], o3[3], o3[28], &oa, &ob, rnd, cos_bit);
        EMIT(49, oa, e1); EMIT(15, ob, e1);
        btf32_1_sc(c[55], c[9], o3[4], o3[27], &oa, &ob, rnd, cos_bit);
        EMIT(9, oa, e1); EMIT(55, ob, e1);
        btf32_1_sc(c[23], c[41], o3[5], o3[26], &oa, &ob, rnd, cos_bit);
        EMIT(41, oa, e1); EMIT(23, ob, e1);
        btf32_1_sc(c[39], c[25], o3[6], o3[25], &oa, &ob, rnd, cos_bit);
        EMIT(25, oa, e1); EMIT(39, ob, e1);
        btf32_1_sc(c[7], c[57], o3[7], o3[24], &oa, &ob, rnd, cos_bit);
        EMIT(57, oa, e1); EMIT(7, ob, e1);
        btf32_1_sc(c[59], c[5], o3[8], o3[23], &oa, &ob, rnd, cos_bit);
        EMIT(5, oa, e1); EMIT(59, ob, e1);
        btf32_1_sc(c[27], c[37], o3[9], o3[22], &oa, &ob, rnd, cos_bit);
        EMIT(37, oa, e1); EMIT(27, ob, e1);
        btf32_1_sc(c[43], c[21], o3[10], o3[21], &oa, &ob, rnd, cos_bit);
        EMIT(21, oa, e1); EMIT(43, ob, e1);
        btf32_1_sc(c[11], c[53], o3[11], o3[20], &oa, &ob, rnd, cos_bit);
        EMIT(53, oa, e1); EMIT(11, ob, e1);
        btf32_1_sc(c[51], c[13], o3[12], o3[19], &oa, &ob, rnd, cos_bit);
        EMIT(13, oa, e1); EMIT(51, ob, e1);
        btf32_1_sc(c[19], c[45], o3[13], o3[18], &oa, &ob, rnd, cos_bit);
        EMIT(45, oa, e1); EMIT(19, ob, e1);
        btf32_1_sc(c[35], c[29], o3[14], o3[17], &oa, &ob, rnd, cos_bit);
        EMIT(29, oa, e1); EMIT(35, ob, e1);
        btf32_1_sc(c[3], c[61], o3[15], o3[16], &oa, &ob, rnd, cos_bit);
        EMIT(61, oa, e1); EMIT(3, ob, e1);
    }

#undef EMIT
#undef LOAD16
}

uint64_t svt_av1_fwd_txfm2d_64x64_energy_lbd_avx512(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type,
                                                    uint8_t bd) {
    if (bd != EB_EIGHT_BIT || tx_type != DCT_DCT) {
        return svt_av1_fwd_txfm2d_64x64_energy_avx512(input, output, stride, tx_type, bd);
    }

    DECLARE_ALIGNED(64, int16_t, row16[64 * 64]);
    const __m512i r2   = _mm512_set1_epi16(2);
    __m512i       rmax = _mm512_setzero_si512();

    // Column pass in int16 (even/odd split) + fused int16 transpose straight into row16.
    // Tracks unsigned max |row16| across the entire 64x64 block for free (handles -32768 safely).
    for (int g2 = 0; g2 < 2; g2++) {
        __m512i cout[64];
        fdct64_x32_eo_13(input + 32 * g2, (int64_t)stride, cout);
        const int col_base = 32 * g2;
        for (int rb = 0; rb < 64; rb += 8) {
            __m256i lo[8], hi[8];
            for (int r = 0; r < 8; r++) {
                const __m512i v = _mm512_srai_epi16(_mm512_adds_epi16(cout[rb + r], r2), 2);
                rmax            = _mm512_max_epu16(rmax, _mm512_abs_epi16(v));
                lo[r]           = _mm512_castsi512_si256(v);
                hi[r]           = _mm512_extracti64x4_epi64(v, 1);
            }
            transpose_8x16_to_row16_avx512(lo, &row16[(col_base + 0) * 64 + rb], &row16[(col_base + 8) * 64 + rb]);
            transpose_8x16_to_row16_avx512(hi, &row16[(col_base + 16) * 64 + rb], &row16[(col_base + 24) * 64 + rb]);
        }
    }

    __m512i  kept[64];
    __m512i* out = (__m512i*)output;
    uint64_t energy;

    // Bit-exact dynamic-range int16 row pass:
    // Worst-case 64-pt DCT intermediate amplification <= 67.95x; for |row16| <= 384,
    // peak intermediate <= 26,093 << 32,767 (zero overflow possible in any stage).
    // Covers 99.4% of TX_64X64 blocks on H_10s Preset 5 CRF 34!
    if (_mm512_cmple_epu16_mask(rmax, _mm512_set1_epi16(384)) == 0xffffffffu) {
        __m512i es0 = _mm512_setzero_si512(), es1 = _mm512_setzero_si512();
        __m512i rout[64];

        // First 32 rows (g32 = 0): keep k = 0..31 in kept[64], accumulate energy for k = 32..63.
        fdct64_x32_eo_10(row16, rout);
        for (int k = 0; k < 32; k++) {
            const __m512i vr = _mm512_srai_epi16(_mm512_adds_epi16(rout[k], r2), 2);
            kept[k * 2 + 0]  = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(vr));
            kept[k * 2 + 1]  = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(vr, 1));
        }
        for (int k = 32; k < 64; k += 2) {
            const __m512i v0 = _mm512_srai_epi16(_mm512_adds_epi16(rout[k + 0], r2), 2);
            const __m512i v1 = _mm512_srai_epi16(_mm512_adds_epi16(rout[k + 1], r2), 2);
            es0              = _mm512_add_epi32(es0, _mm512_madd_epi16(v0, v0));
            es1              = _mm512_add_epi32(es1, _mm512_madd_epi16(v1, v1));
        }

        // Second 32 rows (g32 = 1): accumulate energy for all k = 0..63 directly via vpmaddwd.
        fdct64_x32_eo_10(row16 + 32, rout);
        for (int k = 0; k < 64; k += 2) {
            const __m512i v0 = _mm512_srai_epi16(_mm512_adds_epi16(rout[k + 0], r2), 2);
            const __m512i v1 = _mm512_srai_epi16(_mm512_adds_epi16(rout[k + 1], r2), 2);
            es0              = _mm512_add_epi32(es0, _mm512_madd_epi16(v0, v0));
            es1              = _mm512_add_epi32(es1, _mm512_madd_epi16(v1, v1));
        }
        const __m512i e64_0 = _mm512_add_epi64(_mm512_cvtepu32_epi64(_mm512_castsi512_si256(es0)),
                                               _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(es0, 1)));
        const __m512i e64_1 = _mm512_add_epi64(_mm512_cvtepu32_epi64(_mm512_castsi512_si256(es1)),
                                               _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(es1, 1)));
        energy              = (uint64_t)_mm512_reduce_add_epi64(_mm512_add_epi64(e64_0, e64_1));
    } else {
        // Fallback int32 row pass for rare high-amplitude blocks (|row16| > 384).
        __m512i e0 = _mm512_setzero_si512();
        __m512i e1 = _mm512_setzero_si512();
        fdct64_row_energy_x16_avx512(row16, 0, 1, kept, &e0, &e1);
        fdct64_row_energy_x16_avx512(row16, 1, 1, kept, &e0, &e1);
        fdct64_row_energy_x16_avx512(row16, 2, 0, kept, &e0, &e1);
        fdct64_row_energy_x16_avx512(row16, 3, 0, kept, &e0, &e1);
        energy = (uint64_t)_mm512_reduce_add_epi64(_mm512_add_epi64(e0, e1));
    }

    // Full 64 B stores for transpose32 (avoids partial 16 B / 32 B cold-line writes).
#define TRANSPOSE_16X16_S2_FULL64(src_ptr, dst_ptr)                                                                    \
    do {                                                                                                               \
        const __m512i* _in  = (src_ptr);                                                                               \
        __m512i*       _out = (dst_ptr);                                                                               \
        __m512i        _o[16];                                                                                         \
        TRANSPOSE_4X4_AVX512(_in[0], _in[2], _in[4], _in[6], _o[0], _o[1], _o[2], _o[3]);                              \
        TRANSPOSE_4X4_AVX512(_in[8], _in[10], _in[12], _in[14], _o[4], _o[5], _o[6], _o[7]);                           \
        TRANSPOSE_4X4_AVX512(_in[16], _in[18], _in[20], _in[22], _o[8], _o[9], _o[10], _o[11]);                        \
        TRANSPOSE_4X4_AVX512(_in[24], _in[26], _in[28], _in[30], _o[12], _o[13], _o[14], _o[15]);                      \
        for (int _r = 0; _r < 4; _r++) {                                                                               \
            __m512i _z = _mm512_inserti32x4(_o[_r], _mm512_castsi512_si128(_o[_r + 4]), 1);                            \
            _z         = _mm512_inserti32x4(_z, _mm512_castsi512_si128(_o[_r + 8]), 2);                                \
            _z         = _mm512_inserti32x4(_z, _mm512_castsi512_si128(_o[_r + 12]), 3);                               \
            _mm512_storeu_si512(&_out[_r * 2], _z);                                                                    \
        }                                                                                                              \
        const __m512i _idx1 = _mm512_setr_epi64(2, 3, 10, 11, 0, 0, 0, 0);                                             \
        const __m512i _idx2 = _mm512_setr_epi64(4, 5, 12, 13, 0, 0, 0, 0);                                             \
        const __m512i _idx3 = _mm512_setr_epi64(6, 7, 14, 15, 0, 0, 0, 0);                                             \
        for (int _r = 0; _r < 4; _r++) {                                                                               \
            const __m256i _l = _mm512_castsi512_si256(_mm512_permutex2var_epi64(_o[_r], _idx1, _o[_r + 4]));           \
            const __m256i _h = _mm512_castsi512_si256(_mm512_permutex2var_epi64(_o[_r + 8], _idx1, _o[_r + 12]));      \
            _mm512_storeu_si512(&_out[(_r + 4) * 2], _mm512_inserti64x4(_mm512_castsi256_si512(_l), _h, 1));           \
        }                                                                                                              \
        for (int _r = 0; _r < 4; _r++) {                                                                               \
            const __m256i _l = _mm512_castsi512_si256(_mm512_permutex2var_epi64(_o[_r], _idx2, _o[_r + 4]));           \
            const __m256i _h = _mm512_castsi512_si256(_mm512_permutex2var_epi64(_o[_r + 8], _idx2, _o[_r + 12]));      \
            _mm512_storeu_si512(&_out[(_r + 8) * 2], _mm512_inserti64x4(_mm512_castsi256_si512(_l), _h, 1));           \
        }                                                                                                              \
        for (int _r = 0; _r < 4; _r++) {                                                                               \
            const __m256i _l = _mm512_castsi512_si256(_mm512_permutex2var_epi64(_o[_r], _idx3, _o[_r + 4]));           \
            const __m256i _h = _mm512_castsi512_si256(_mm512_permutex2var_epi64(_o[_r + 8], _idx3, _o[_r + 12]));      \
            _mm512_storeu_si512(&_out[(_r + 12) * 2], _mm512_inserti64x4(_mm512_castsi256_si512(_l), _h, 1));          \
        }                                                                                                              \
    } while (0)

    TRANSPOSE_16X16_S2_FULL64(&kept[0], &out[0]);
    TRANSPOSE_16X16_S2_FULL64(&kept[1], &out[32]);
    TRANSPOSE_16X16_S2_FULL64(&kept[32], &out[1]);
    TRANSPOSE_16X16_S2_FULL64(&kept[33], &out[33]);
#undef TRANSPOSE_16X16_S2_FULL64
    return energy;
}
