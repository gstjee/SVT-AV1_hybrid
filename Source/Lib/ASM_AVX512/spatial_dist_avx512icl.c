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
#include "common_dsp_rtcd.h"

static INLINE uint64_t hsum_epi32_zmm(__m512i v) {
    const __m256i y = _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i       x = _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
    x               = _mm_hadd_epi32(x, x);
    x               = _mm_hadd_epi32(x, x);
    return (uint32_t)_mm_cvtsi128_si32(x);
}

static INLINE uint64_t hsum_epi32_ymm(__m256i y) {
    __m128i x = _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
    x         = _mm_hadd_epi32(x, x);
    x         = _mm_hadd_epi32(x, x);
    return (uint32_t)_mm_cvtsi128_si32(x);
}

// AVX-512VL-VNNI spatial SSE kernel using inline vpdpwssd (eliminates GCC redundant vmovdqa32 copies).
// Safe against int32 lane overflow for area_width <= 128 and area_height <= 128 (max lane <= 33.3M << INT32_MAX).
// Microbench vs AVX-512 baseline: w=64 290.2->248.9 cyc (85.8%, 16.6% faster),
// w=32 102.1->73.2 cyc (71.7%, 39.5% faster), w=16 39.1->28.0 cyc (71.6%, 39.6% faster).
uint64_t svt_spatial_full_distortion_kernel_avx512vnni(uint8_t* input, uint32_t input_offset, uint32_t input_stride,
                                                       uint8_t* recon, int32_t recon_offset, uint32_t recon_stride,
                                                       uint32_t area_width, uint32_t area_height) {
    const uint8_t* inp = input + input_offset;
    const uint8_t* rec = recon + recon_offset;
    uint32_t       h   = area_height;

    if (h == 0 || h > 128) {
        return svt_spatial_full_distortion_kernel_avx512(
            input, input_offset, input_stride, recon, recon_offset, recon_stride, area_width, area_height);
    }

    switch (area_width) {
    case 64: {
        const __m512i z  = _mm512_setzero_si512();
        __m512i       s0 = z, s1 = z;
        for (; h >= 2; h -= 2, inp += 2 * input_stride, rec += 2 * recon_stride) {
            const __m512i in0 = _mm512_loadu_si512((const __m512i*)inp);
            const __m512i re0 = _mm512_loadu_si512((const __m512i*)rec);
            const __m512i in1 = _mm512_loadu_si512((const __m512i*)(inp + input_stride));
            const __m512i re1 = _mm512_loadu_si512((const __m512i*)(rec + recon_stride));
            const __m512i d0  = _mm512_sub_epi8(_mm512_max_epu8(in0, re0), _mm512_min_epu8(in0, re0));
            const __m512i d1  = _mm512_sub_epi8(_mm512_max_epu8(in1, re1), _mm512_min_epu8(in1, re1));
            const __m512i d0l = _mm512_unpacklo_epi8(d0, z);
            const __m512i d0h = _mm512_unpackhi_epi8(d0, z);
            const __m512i d1l = _mm512_unpacklo_epi8(d1, z);
            const __m512i d1h = _mm512_unpackhi_epi8(d1, z);
            __asm__("vpdpwssd %[d0l], %[d0l], %[s0]\n\t"
                    "vpdpwssd %[d0h], %[d0h], %[s1]\n\t"
                    "vpdpwssd %[d1l], %[d1l], %[s0]\n\t"
                    "vpdpwssd %[d1h], %[d1h], %[s1]"
                    : [s0] "+v"(s0), [s1] "+v"(s1)
                    : [d0l] "v"(d0l), [d0h] "v"(d0h), [d1l] "v"(d1l), [d1h] "v"(d1h));
        }
        if (h) {
            const __m512i in = _mm512_loadu_si512((const __m512i*)inp);
            const __m512i re = _mm512_loadu_si512((const __m512i*)rec);
            const __m512i d  = _mm512_sub_epi8(_mm512_max_epu8(in, re), _mm512_min_epu8(in, re));
            const __m512i dl = _mm512_unpacklo_epi8(d, z);
            const __m512i dh = _mm512_unpackhi_epi8(d, z);
            __asm__("vpdpwssd %[dl], %[dl], %[s0]\n\t"
                    "vpdpwssd %[dh], %[dh], %[s1]"
                    : [s0] "+v"(s0), [s1] "+v"(s1)
                    : [dl] "v"(dl), [dh] "v"(dh));
        }
        return hsum_epi32_zmm(_mm512_add_epi32(s0, s1));
    }

    case 32: {
        __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512();
        for (; h >= 2; h -= 2, inp += 2 * input_stride, rec += 2 * recon_stride) {
            const __m512i d0 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)inp)),
                                                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)rec)));
            const __m512i d1 = _mm512_sub_epi16(
                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(inp + input_stride))),
                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rec + recon_stride))));
            __asm__("vpdpwssd %[d0], %[d0], %[s0]\n\t"
                    "vpdpwssd %[d1], %[d1], %[s1]"
                    : [s0] "+v"(s0), [s1] "+v"(s1)
                    : [d0] "v"(d0), [d1] "v"(d1));
        }
        if (h) {
            const __m512i d0 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)inp)),
                                                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)rec)));
            __asm__("vpdpwssd %[d0], %[d0], %[s0]" : [s0] "+v"(s0) : [d0] "v"(d0));
        }
        return hsum_epi32_zmm(_mm512_add_epi32(s0, s1));
    }

    case 16: {
        __m512i s = _mm512_setzero_si512();
        for (; h >= 2; h -= 2, inp += 2 * input_stride, rec += 2 * recon_stride) {
            const __m256i in = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)inp)),
                _mm_loadu_si128((const __m128i*)(inp + input_stride)),
                1);
            const __m256i re = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)rec)),
                _mm_loadu_si128((const __m128i*)(rec + recon_stride)),
                1);
            const __m512i d = _mm512_sub_epi16(_mm512_cvtepu8_epi16(in), _mm512_cvtepu8_epi16(re));
            __asm__("vpdpwssd %[d], %[d], %[s]" : [s] "+v"(s) : [d] "v"(d));
        }
        if (h) {
            const __m256i d = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)inp)),
                                               _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)rec)));
            __m256i       sy = _mm512_castsi512_si256(s);
            __asm__("vpdpwssd %[d], %[d], %[sy]" : [sy] "+v"(sy) : [d] "v"(d));
            return hsum_epi32_ymm(_mm256_add_epi32(sy, _mm512_extracti64x4_epi64(s, 1)));
        }
        return hsum_epi32_zmm(s);
    }

    case 128: {
        const __m512i z  = _mm512_setzero_si512();
        __m512i       s0 = z, s1 = z;
        do {
            const __m512i i0  = _mm512_loadu_si512((const __m512i*)inp);
            const __m512i r0  = _mm512_loadu_si512((const __m512i*)rec);
            const __m512i i1  = _mm512_loadu_si512((const __m512i*)(inp + 64));
            const __m512i r1  = _mm512_loadu_si512((const __m512i*)(rec + 64));
            const __m512i d0  = _mm512_sub_epi8(_mm512_max_epu8(i0, r0), _mm512_min_epu8(i0, r0));
            const __m512i d1  = _mm512_sub_epi8(_mm512_max_epu8(i1, r1), _mm512_min_epu8(i1, r1));
            const __m512i d0l = _mm512_unpacklo_epi8(d0, z);
            const __m512i d0h = _mm512_unpackhi_epi8(d0, z);
            const __m512i d1l = _mm512_unpacklo_epi8(d1, z);
            const __m512i d1h = _mm512_unpackhi_epi8(d1, z);
            __asm__("vpdpwssd %[d0l], %[d0l], %[s0]\n\t"
                    "vpdpwssd %[d0h], %[d0h], %[s1]\n\t"
                    "vpdpwssd %[d1l], %[d1l], %[s0]\n\t"
                    "vpdpwssd %[d1h], %[d1h], %[s1]"
                    : [s0] "+v"(s0), [s1] "+v"(s1)
                    : [d0l] "v"(d0l), [d0h] "v"(d0h), [d1l] "v"(d1l), [d1h] "v"(d1h));
            inp += input_stride;
            rec += recon_stride;
        } while (--h);
        return hsum_epi32_zmm(_mm512_add_epi32(s0, s1));
    }

    case 96: {
        const __m512i z  = _mm512_setzero_si512();
        __m512i       s0 = z, s1 = z;
        do {
            const __m512i in = _mm512_loadu_si512((const __m512i*)inp);
            const __m512i re = _mm512_loadu_si512((const __m512i*)rec);
            const __m512i d  = _mm512_sub_epi8(_mm512_max_epu8(in, re), _mm512_min_epu8(in, re));
            const __m512i dl = _mm512_unpacklo_epi8(d, z);
            const __m512i dh = _mm512_unpackhi_epi8(d, z);
            const __m512i dt = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(inp + 64))),
                                                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rec + 64))));
            __asm__("vpdpwssd %[dl], %[dl], %[s0]\n\t"
                    "vpdpwssd %[dh], %[dh], %[s1]\n\t"
                    "vpdpwssd %[dt], %[dt], %[s0]"
                    : [s0] "+v"(s0), [s1] "+v"(s1)
                    : [dl] "v"(dl), [dh] "v"(dh), [dt] "v"(dt));
            inp += input_stride;
            rec += recon_stride;
        } while (--h);
        return hsum_epi32_zmm(_mm512_add_epi32(s0, s1));
    }

    case 8: {
        __m256i s = _mm256_setzero_si256();
        for (; h >= 2; h -= 2, inp += 2 * input_stride, rec += 2 * recon_stride) {
            const __m128i in = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)inp),
                                                  _mm_loadl_epi64((const __m128i*)(inp + input_stride)));
            const __m128i re = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)rec),
                                                  _mm_loadl_epi64((const __m128i*)(rec + recon_stride)));
            const __m256i d  = _mm256_sub_epi16(_mm256_cvtepu8_epi16(in), _mm256_cvtepu8_epi16(re));
            __asm__("vpdpwssd %[d], %[d], %[s]" : [s] "+v"(s) : [d] "v"(d));
        }
        if (h) {
            const __m128i d = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)inp)),
                                            _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)rec)));
            __m128i       sx = _mm256_castsi256_si128(s);
            __asm__("vpdpwssd %[d], %[d], %[sx]" : [sx] "+v"(sx) : [d] "v"(d));
            __m128i x = _mm_add_epi32(sx, _mm256_extracti128_si256(s, 1));
            x         = _mm_hadd_epi32(x, x);
            x         = _mm_hadd_epi32(x, x);
            return (uint32_t)_mm_cvtsi128_si32(x);
        }
        return hsum_epi32_ymm(s);
    }

    case 4: {
        __m256i s = _mm256_setzero_si256();
        for (; h >= 4; h -= 4, inp += 4 * input_stride, rec += 4 * recon_stride) {
            const uint64_t a0 = (uint64_t)*(const uint32_t*)inp |
                ((uint64_t)*(const uint32_t*)(inp + input_stride) << 32);
            const uint64_t a1 = (uint64_t)*(const uint32_t*)(inp + 2 * input_stride) |
                ((uint64_t)*(const uint32_t*)(inp + 3 * input_stride) << 32);
            const uint64_t b0 = (uint64_t)*(const uint32_t*)rec |
                ((uint64_t)*(const uint32_t*)(rec + recon_stride) << 32);
            const uint64_t b1 = (uint64_t)*(const uint32_t*)(rec + 2 * recon_stride) |
                ((uint64_t)*(const uint32_t*)(rec + 3 * recon_stride) << 32);
            const __m128i  in = _mm_set_epi64x((int64_t)a1, (int64_t)a0);
            const __m128i  re = _mm_set_epi64x((int64_t)b1, (int64_t)b0);
            const __m256i  d  = _mm256_sub_epi16(_mm256_cvtepu8_epi16(in), _mm256_cvtepu8_epi16(re));
            __asm__("vpdpwssd %[d], %[d], %[s]" : [s] "+v"(s) : [d] "v"(d));
        }
        uint32_t tail = 0;
        while (h--) {
            for (int c = 0; c < 4; c++) {
                const int32_t diff = (int32_t)inp[c] - (int32_t)rec[c];
                tail += (uint32_t)(diff * diff);
            }
            inp += input_stride;
            rec += recon_stride;
        }
        return hsum_epi32_ymm(s) + tail;
    }

    default:
        return svt_spatial_full_distortion_kernel_avx512(
            input, input_offset, input_stride, recon, recon_offset, recon_stride, area_width, area_height);
    }
}

#endif
