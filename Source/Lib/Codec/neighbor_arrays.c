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

#include <stdlib.h>
#include <string.h>

#include "neighbor_arrays.h"
#include "utility.h"

static void neighbor_array_unit_dctor(EbPtr p) {
    NeighborArrayUnit* obj = (NeighborArrayUnit*)p;
    EB_FREE(obj->left_array);
    EB_FREE(obj->top_array);
    EB_FREE(obj->top_left_array);
}

EbErrorType svt_aom_neighbor_array_unit_ctor(NeighborArrayUnit* na_unit_ptr, uint32_t max_picture_width,
                                             uint32_t max_picture_height, uint32_t unit_size,
                                             uint8_t granularity_normal, uint8_t type_mask) {
    na_unit_ptr->dctor            = neighbor_array_unit_dctor;
    na_unit_ptr->unit_size        = (uint8_t)(unit_size);
    na_unit_ptr->granularity_log2 = (uint8_t)(svt_log2f(granularity_normal));

    na_unit_ptr->left_array_size     = (type_mask & NEIGHBOR_ARRAY_UNIT_LEFT_MASK)
        ? max_picture_height >> na_unit_ptr->granularity_log2
        : 0;
    na_unit_ptr->top_array_size      = (type_mask & NEIGHBOR_ARRAY_UNIT_TOP_MASK)
        ? max_picture_width >> na_unit_ptr->granularity_log2
        : 0;
    na_unit_ptr->top_left_array_size = (type_mask & NEIGHBOR_ARRAY_UNIT_TOPLEFT_MASK)
        ? (max_picture_width + max_picture_height) >> na_unit_ptr->granularity_log2
        : 0;

    if (na_unit_ptr->left_array_size) {
        EB_MALLOC(na_unit_ptr->left_array, na_unit_ptr->unit_size * na_unit_ptr->left_array_size);
    }
    if (na_unit_ptr->top_array_size) {
        EB_MALLOC(na_unit_ptr->top_array, na_unit_ptr->unit_size * na_unit_ptr->top_array_size);
    }
    if (na_unit_ptr->top_left_array_size) {
        EB_MALLOC(na_unit_ptr->top_left_array, na_unit_ptr->unit_size * na_unit_ptr->top_left_array_size);
    }
    return EB_ErrorNone;
}

void svt_aom_neighbor_array_unit_reset(NeighborArrayUnit* na_unit_ptr) {
    if (na_unit_ptr->left_array) {
        svt_memset(
            na_unit_ptr->left_array, NEIGHBOR_ARRAY_INVALID, na_unit_ptr->unit_size * na_unit_ptr->left_array_size);
    }
    if (na_unit_ptr->top_array) {
        svt_memset(
            na_unit_ptr->top_array, NEIGHBOR_ARRAY_INVALID, na_unit_ptr->unit_size * na_unit_ptr->top_array_size);
    }
    if (na_unit_ptr->top_left_array) {
        svt_memset(na_unit_ptr->top_left_array,
                   NEIGHBOR_ARRAY_INVALID,
                   na_unit_ptr->unit_size * na_unit_ptr->top_left_array_size);
    }
}

__attribute__((noinline)) void svt_aom_update_recon_neighbor_array(NeighborArrayUnit* na_unit_ptr,
                                                                   uint8_t* src_ptr_top, uint8_t* src_ptr_left,
                                                                   uint32_t pic_origin_x, uint32_t pic_origin_y,
                                                                   uint32_t bw, uint32_t bh) {
    svt_aom_na_memcpy_small(svt_aom_na_top_ptr(na_unit_ptr, pic_origin_x), src_ptr_top, bw);
    svt_aom_na_memcpy_small(svt_aom_na_left_ptr(na_unit_ptr, pic_origin_y), src_ptr_left, bh);
    svt_aom_na_memcpy_small(svt_aom_na_botleft_ptr(na_unit_ptr, pic_origin_x, pic_origin_y, bh), src_ptr_top, bw);

    uint8_t* read_ptr = src_ptr_left;
    uint8_t* dst_ptr  = svt_aom_na_topright_ptr(na_unit_ptr, pic_origin_x, pic_origin_y, bw);
    for (uint32_t idx = 0; idx < bh; ++idx) {
        *dst_ptr-- = *read_ptr++;
    }
}

__attribute__((noinline)) void svt_aom_update_recon_neighbor_array16bit(NeighborArrayUnit* na_unit_ptr,
                                                                        uint16_t* src_ptr_top, uint16_t* src_ptr_left,
                                                                        uint32_t pic_origin_x, uint32_t pic_origin_y,
                                                                        uint32_t bw, uint32_t bh) {
    const uint32_t bw_bytes = bw * (uint32_t)sizeof(uint16_t);
    const uint32_t bh_bytes = bh * (uint32_t)sizeof(uint16_t);
    svt_aom_na_memcpy_small(svt_aom_na_top_ptr(na_unit_ptr, pic_origin_x), (const uint8_t*)src_ptr_top, bw_bytes);
    svt_aom_na_memcpy_small(svt_aom_na_left_ptr(na_unit_ptr, pic_origin_y), (const uint8_t*)src_ptr_left, bh_bytes);
    svt_aom_na_memcpy_small(
        svt_aom_na_botleft_ptr(na_unit_ptr, pic_origin_x, pic_origin_y, bh), (const uint8_t*)src_ptr_top, bw_bytes);

    uint16_t* read_ptr = src_ptr_left;
    uint16_t* dst_ptr  = (uint16_t*)svt_aom_na_topright_ptr(na_unit_ptr, pic_origin_x, pic_origin_y, bw);
    for (uint32_t idx = 0; idx < bh; ++idx) {
        *dst_ptr-- = *read_ptr++;
    }
}

__attribute__((noinline)) void svt_aom_copy_neigh_arr(NeighborArrayUnit* na_src, NeighborArrayUnit* na_dst,
                                                      uint32_t org_x, uint32_t org_y, uint32_t bw, uint32_t bh,
                                                      uint8_t mask) {
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
    const uint32_t na_unit_size = na_src->unit_size;
#else
    const uint32_t na_unit_size = 1;
#endif
    const uint8_t gl2 = na_src->granularity_log2;

    if (mask & NEIGHBOR_ARRAY_UNIT_TOP_MASK) {
        svt_aom_na_memcpy_small(svt_aom_na_top_ptr(na_dst, org_x),
                                svt_aom_na_top_ptr(na_src, org_x),
                                na_unit_size * (bw >> gl2));
    }
    if (mask & NEIGHBOR_ARRAY_UNIT_LEFT_MASK) {
        svt_aom_na_memcpy_small(svt_aom_na_left_ptr(na_dst, org_y),
                                svt_aom_na_left_ptr(na_src, org_y),
                                na_unit_size * (bh >> gl2));
    }
    if (mask & NEIGHBOR_ARRAY_UNIT_TOPLEFT_MASK) {
        svt_aom_na_memcpy_small(svt_aom_na_topleft_ptr(na_dst, org_x, org_y + (bh - 1)),
                                svt_aom_na_topleft_ptr(na_src, org_x, org_y + (bh - 1)),
                                na_unit_size * (((bw + bh) >> gl2) - 1));
    }
}

__attribute__((noinline)) void svt_aom_copy_neigh_arr_pu(NeighborArrayUnit* na_src, NeighborArrayUnit* na_dst,
                                                         uint32_t org_x, uint32_t org_y, uint32_t bw, uint32_t bh,
                                                         uint8_t mask) {
    if (mask & NEIGHBOR_ARRAY_UNIT_TOP_MASK) {
        const uint32_t off = org_x >> 2;
        svt_aom_na_memcpy_small(na_dst->top_array + off, na_src->top_array + off, bw >> 2);
    }
    if (mask & NEIGHBOR_ARRAY_UNIT_LEFT_MASK) {
        const uint32_t off = org_y >> 2;
        svt_aom_na_memcpy_small(na_dst->left_array + off, na_src->left_array + off, bh >> 2);
    }
    if (mask & NEIGHBOR_ARRAY_UNIT_TOPLEFT_MASK) {
        const uint32_t off = (uint32_t)na_src->left_array_size + (org_x >> 2) - ((org_y + (bh - 1)) >> 2);
        svt_aom_na_memcpy_small(na_dst->top_left_array + off, na_src->top_left_array + off, ((bw + bh) >> 2) - 1);
    }
}

__attribute__((noinline)) void svt_aom_neighbor_array_unit16bit_sample_write(NeighborArrayUnit* na_unit_ptr,
                                                                             uint16_t* src_ptr, uint32_t stride,
                                                                             uint32_t src_origin_x,
                                                                             uint32_t src_origin_y,
                                                                             uint32_t pic_origin_x,
                                                                             uint32_t pic_origin_y, uint32_t bw,
                                                                             uint32_t bh, uint8_t mask) {
    src_ptr += ((src_origin_y * stride) + src_origin_x);
    const uint32_t bw_bytes = bw * (uint32_t)sizeof(uint16_t);

    if (mask & NEIGHBOR_ARRAY_UNIT_TOP_MASK) {
        const uint16_t* read_ptr = src_ptr + ((bh - 1) * stride);
        uint16_t* dst_ptr = (uint16_t*)(na_unit_ptr->top_array) + get_neighbor_array_unit_top_index(na_unit_ptr, pic_origin_x);
        svt_aom_na_memcpy_small((uint8_t*)dst_ptr, (const uint8_t*)read_ptr, bw_bytes);
    }
    if (mask & NEIGHBOR_ARRAY_UNIT_LEFT_MASK) {
        const uint16_t* read_ptr = src_ptr + (bw - 1);
        uint16_t* dst_ptr = (uint16_t*)(na_unit_ptr->left_array) + get_neighbor_array_unit_left_index(na_unit_ptr, pic_origin_y);
        for (uint32_t idx = 0; idx < bh; ++idx) {
            *dst_ptr++ = *read_ptr;
            read_ptr += stride;
        }
    }
    if (mask & NEIGHBOR_ARRAY_UNIT_TOPLEFT_MASK) {
        const uint16_t* read_ptr = src_ptr + ((bh - 1) * stride);
        uint16_t* dst_ptr = (uint16_t*)(na_unit_ptr->top_left_array) +
            svt_aom_get_neighbor_array_unit_top_left_index(na_unit_ptr, pic_origin_x, pic_origin_y + (bh - 1));
        svt_aom_na_memcpy_small((uint8_t*)dst_ptr, (const uint8_t*)read_ptr, bw_bytes);

        read_ptr = src_ptr + (bw - 1);
        dst_ptr  = (uint16_t*)(na_unit_ptr->top_left_array) +
            svt_aom_get_neighbor_array_unit_top_left_index(na_unit_ptr, pic_origin_x + (bw - 1), pic_origin_y);
        for (uint32_t idx = 0; idx < bh; ++idx) {
            *dst_ptr-- = *read_ptr;
            read_ptr += stride;
        }
    }
}
