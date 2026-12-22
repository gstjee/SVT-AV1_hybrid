/*
 * Vulkan Compute Hybrid Offload — Bit-exact 8-bit CDEF Strength Search (#3)
 * Two-pass fused command buffer:
 *   Pass 1 (cdef_dir.comp): zero-spill 8x8 dir/var for active FBs only
 *   Pass 2 (cdef_mse.comp): 2D dispatch (num_active_fbs x total_fs) using packed tiles + uint32 MSE
 */
#include "vk_hybrid_internal.h"
#include "cdef_dir_spv.h"
#include "cdef_mse_spv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct CdefDirPC {
    int32_t num_active_fbs;
    int32_t coeff_shift;
} CdefDirPC;

typedef struct CdefMsePC {
    int32_t num_active_fbs;
    int32_t total_fs;
    int32_t damping;
    int32_t coeff_shift;
    int32_t sub_luma;
    int32_t sub_chroma;
} CdefMsePC;

static bool create_compute_pipe(VkHybridContext* ctx, uint32_t num_bindings, size_t pc_size,
                                const uint32_t* spv, size_t spv_bytes,
                                VkDescriptorSetLayout* out_dsl, VkPipelineLayout* out_pl, VkPipeline* out_pipe) {
    VkDescriptorSetLayoutBinding bindings[12];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t i = 0; i < num_bindings; i++) {
        bindings[i].binding         = i;
        bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dsl_ci = {0};
    dsl_ci.sType                           = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount                    = num_bindings;
    dsl_ci.pBindings                       = bindings;
    if (vkCreateDescriptorSetLayout(ctx->device, &dsl_ci, NULL, out_dsl) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)pc_size};
    VkPipelineLayoutCreateInfo pl_ci = {0};
    pl_ci.sType                      = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount             = 1;
    pl_ci.pSetLayouts                = out_dsl;
    pl_ci.pushConstantRangeCount     = 1;
    pl_ci.pPushConstantRanges        = &pcr;
    if (vkCreatePipelineLayout(ctx->device, &pl_ci, NULL, out_pl) != VK_SUCCESS) {
        return false;
    }

    VkShaderModule mod = vk_hybrid_create_shader_module(ctx, spv, spv_bytes);
    if (mod == VK_NULL_HANDLE) {
        return false;
    }

    VkComputePipelineCreateInfo cp_ci = {0};
    cp_ci.sType                       = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.layout                      = *out_pl;
    cp_ci.stage.sType                 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage                 = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module                = mod;
    cp_ci.stage.pName                 = "main";

    VkResult res = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cp_ci, NULL, out_pipe);
    vkDestroyShaderModule(ctx->device, mod, NULL);
    return res == VK_SUCCESS;
}

bool vk_hybrid_cdef_init(VkHybridContext* ctx) {
    VkHybridCdefState* c = &ctx->cdef;
    if (c->ready) {
        return true;
    }

    if (!create_compute_pipe(ctx, 4, sizeof(CdefDirPC), cdef_dir_spv, sizeof(cdef_dir_spv),
                             &c->dsl_dir, &c->pl_dir, &c->pipe_dir) ||
        !create_compute_pipe(ctx, 10, sizeof(CdefMsePC), cdef_mse_spv, sizeof(cdef_mse_spv),
                             &c->dsl_mse, &c->pl_mse, &c->pipe_mse)) {
        fprintf(stderr, "[vk_hybrid] Failed to create CDEF compute pipelines.\n");
        return false;
    }

    VkDescriptorPoolSize pool_sz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 14};
    VkDescriptorPoolCreateInfo dp_ci = {0};
    dp_ci.sType                      = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets                    = 2;
    dp_ci.poolSizeCount              = 1;
    dp_ci.pPoolSizes                 = &pool_sz;
    if (vkCreateDescriptorPool(ctx->device, &dp_ci, NULL, &c->desc_pool) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetLayout dsls[2] = {c->dsl_dir, c->dsl_mse};
    VkDescriptorSet       sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSetAllocateInfo ds_ai = {0};
    ds_ai.sType                       = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_ai.descriptorPool              = c->desc_pool;
    ds_ai.descriptorSetCount          = 2;
    ds_ai.pSetLayouts                 = dsls;
    if (vkAllocateDescriptorSets(ctx->device, &ds_ai, sets) != VK_SUCCESS) {
        return false;
    }
    c->ds_dir            = sets[0];
    c->ds_mse            = sets[1];
    c->descriptors_dirty = true;
    c->ready             = true;
    return true;
}

void vk_hybrid_cdef_destroy(VkHybridContext* ctx) {
    VkHybridCdefState* c = &ctx->cdef;
    vk_hybrid_destroy_buffer(ctx, &c->buf_y_tiles);
    vk_hybrid_destroy_buffer(ctx, &c->buf_y_ref);
    vk_hybrid_destroy_buffer(ctx, &c->buf_c_tiles);
    vk_hybrid_destroy_buffer(ctx, &c->buf_c_ref);
    vk_hybrid_destroy_buffer(ctx, &c->buf_mask);
    vk_hybrid_destroy_buffer(ctx, &c->buf_meta);
    vk_hybrid_destroy_buffer(ctx, &c->buf_dir);
    vk_hybrid_destroy_buffer(ctx, &c->buf_var);
    vk_hybrid_destroy_buffer(ctx, &c->buf_mse_y);
    vk_hybrid_destroy_buffer(ctx, &c->buf_mse_uv);
    if (c->desc_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(ctx->device, c->desc_pool, NULL);
        c->desc_pool = VK_NULL_HANDLE;
    }
    if (c->pipe_dir != VK_NULL_HANDLE) vkDestroyPipeline(ctx->device, c->pipe_dir, NULL);
    if (c->pl_dir != VK_NULL_HANDLE) vkDestroyPipelineLayout(ctx->device, c->pl_dir, NULL);
    if (c->dsl_dir != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(ctx->device, c->dsl_dir, NULL);
    if (c->pipe_mse != VK_NULL_HANDLE) vkDestroyPipeline(ctx->device, c->pipe_mse, NULL);
    if (c->pl_mse != VK_NULL_HANDLE) vkDestroyPipelineLayout(ctx->device, c->pl_mse, NULL);
    if (c->dsl_mse != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(ctx->device, c->dsl_mse, NULL);
    c->ready = false;
}

static void update_ds(VkHybridContext* ctx, VkDescriptorSet ds, VkHybridBuffer** bufs, uint32_t count) {
    VkDescriptorBufferInfo dbis[12];
    VkWriteDescriptorSet   writes[12];
    memset(writes, 0, sizeof(writes));
    for (uint32_t i = 0; i < count; i++) {
        dbis[i].buffer            = bufs[i]->buf;
        dbis[i].offset            = 0;
        dbis[i].range             = bufs[i]->size;
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = ds;
        writes[i].dstBinding      = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo     = &dbis[i];
    }
    vkUpdateDescriptorSets(ctx->device, count, writes, 0, NULL);
}

static bool ensure_cdef_buffers(VkHybridContext* ctx, int32_t num_active_fbs) {
    VkHybridCdefState* c = &ctx->cdef;
    if (c->cap_active_fbs >= num_active_fbs && !c->descriptors_dirty) {
        return true;
    }
    int32_t cap = (num_active_fbs > c->cap_active_fbs) ? num_active_fbs : c->cap_active_fbs;
    if (cap < 128) cap = 128;

    if (!vk_hybrid_ensure_buffer(ctx, &c->buf_y_tiles, (VkDeviceSize)cap * 68u * 68u) ||
        !vk_hybrid_ensure_buffer(ctx, &c->buf_y_ref,   (VkDeviceSize)cap * 64u * 64u) ||
        !vk_hybrid_ensure_buffer(ctx, &c->buf_c_tiles, (VkDeviceSize)cap * 36u * 36u * 2u) ||
        !vk_hybrid_ensure_buffer(ctx, &c->buf_c_ref,   (VkDeviceSize)cap * 32u * 32u * 2u) ||
        !vk_hybrid_ensure_buffer(ctx, &c->buf_mask,    (VkDeviceSize)cap * 64u) ||
        !vk_hybrid_ensure_buffer(ctx, &c->buf_meta,    128u + (VkDeviceSize)cap * 2u) ||
        !vk_hybrid_ensure_buffer(ctx, &c->buf_dir,     (VkDeviceSize)cap * 64u) ||
        !vk_hybrid_ensure_buffer(ctx, &c->buf_var,     (VkDeviceSize)cap * 64u * sizeof(int32_t)) ||
        !vk_hybrid_ensure_buffer(ctx, &c->buf_mse_y,   (VkDeviceSize)cap * 64u * sizeof(uint32_t)) ||
        !vk_hybrid_ensure_buffer(ctx, &c->buf_mse_uv,  (VkDeviceSize)cap * 64u * sizeof(uint32_t))) {
        return false;
    }

    VkHybridBuffer* dir_bufs[4]  = {&c->buf_y_tiles, &c->buf_mask, &c->buf_dir, &c->buf_var};
    VkHybridBuffer* mse_bufs[10] = {&c->buf_y_tiles, &c->buf_y_ref, &c->buf_c_tiles, &c->buf_c_ref, &c->buf_mask,
                                    &c->buf_meta,    &c->buf_dir,   &c->buf_var,     &c->buf_mse_y, &c->buf_mse_uv};
    update_ds(ctx, c->ds_dir, dir_bufs, 4);
    update_ds(ctx, c->ds_mse, mse_bufs, 10);

    c->cap_active_fbs    = cap;
    c->descriptors_dirty = false;
    return true;
}

static inline void pack_tile_clamped(uint8_t* dst, int32_t dst_w, int32_t dst_h,
                                     const uint8_t* src, int32_t stride, int32_t w, int32_t h,
                                     int32_t y0, int32_t x0) {
    // Fast interior path: no clamping needed.
    if (y0 >= 0 && x0 >= 0 && y0 + dst_h <= h && x0 + dst_w <= w) {
        const uint8_t* s = src + (size_t)y0 * (size_t)stride + (size_t)x0;
        for (int32_t r = 0; r < dst_h; r++) {
            memcpy(dst + (size_t)r * (size_t)dst_w, s + (size_t)r * (size_t)stride, (size_t)dst_w);
        }
        return;
    }
    for (int32_t r = 0; r < dst_h; r++) {
        int32_t gy = y0 + r;
        if (gy < 0) gy = 0;
        else if (gy >= h) gy = h - 1;
        const uint8_t* srow = src + (size_t)gy * (size_t)stride;
        uint8_t*       drow = dst + (size_t)r * (size_t)dst_w;
        for (int32_t cc = 0; cc < dst_w; cc++) {
            int32_t gx = x0 + cc;
            if (gx < 0) gx = 0;
            else if (gx >= w) gx = w - 1;
            drow[cc] = srow[gx];
        }
    }
}

bool vk_hybrid_cdef_search_frame(VkHybridContext* ctx, const VkHybridCdefParams* p) {
    if (!ctx || !p) {
        return false;
    }
    const int32_t num_fbs  = p->nvfb * p->nhfb;
    const int32_t total_fs = p->first_pass_fs_num + p->second_pass_fs_num;
    if (num_fbs <= 0 || total_fs <= 0 || total_fs > 64) {
        return false;
    }

    // Build compact active-FB map (typically only 15-25% of FBs are active!).
    int32_t* active_map = (int32_t*)malloc((size_t)num_fbs * sizeof(int32_t));
    if (!active_map) {
        return false;
    }
    int32_t num_active = 0;
    for (int32_t fb = 0; fb < num_fbs; fb++) {
        if (!p->skip_cdef_seg[fb]) {
            active_map[num_active++] = fb;
        }
    }
    if (num_active == 0) {
        free(active_map);
        return true;
    }

    pthread_mutex_lock(&ctx->lock);
    if (!vk_hybrid_cdef_init(ctx) || !ensure_cdef_buffers(ctx, num_active)) {
        pthread_mutex_unlock(&ctx->lock);
        free(active_map);
        return false;
    }

    VkHybridCdefState* c  = &ctx->cdef;
    double             t0 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    const int32_t y_w = p->width;
    const int32_t y_h = p->height;
    const int32_t c_w = (p->width + 1) >> 1;
    const int32_t c_h = (p->height + 1) >> 1;

    uint8_t* y_tiles = (uint8_t*)c->buf_y_tiles.mapped;
    uint8_t* y_ref   = (uint8_t*)c->buf_y_ref.mapped;
    uint8_t* c_tiles = (uint8_t*)c->buf_c_tiles.mapped;
    uint8_t* c_ref   = (uint8_t*)c->buf_c_ref.mapped;
    uint8_t* mask    = (uint8_t*)c->buf_mask.mapped;
    uint8_t* meta    = (uint8_t*)c->buf_meta.mapped;

    memcpy(meta, p->first_pass_fs, (size_t)p->first_pass_fs_num);
    memcpy(meta + p->first_pass_fs_num, p->second_pass_fs, (size_t)p->second_pass_fs_num);
    memcpy(meta + 64, p->first_pass_fs_uv, (size_t)p->first_pass_fs_num);
    memcpy(meta + 64 + p->first_pass_fs_num, p->second_pass_fs_uv, (size_t)p->second_pass_fs_num);

    for (int32_t k = 0; k < num_active; k++) {
        const int32_t fb_idx = active_map[k];
        const int32_t fbr    = fb_idx / p->nhfb;
        const int32_t fbc    = fb_idx - fbr * p->nhfb;
        const int32_t y0     = fbr * 64;
        const int32_t x0     = fbc * 64;
        const int32_t yc0    = fbr * 32;
        const int32_t xc0    = fbc * 32;

        const int32_t hsize = (p->mi_cols_px - x0 < 64) ? (p->mi_cols_px - x0) : 64;
        const int32_t vsize = (p->mi_rows_px - y0 < 64) ? (p->mi_rows_px - y0) : 64;
        const uint8_t eflags = (uint8_t)((fbr == 0 ? 1 : 0) | (fbc == 0 ? 2 : 0) |
                                         (fbr == p->nvfb - 1 ? 4 : 0) | (fbc == p->nhfb - 1 ? 8 : 0));
        const uint8_t blast = (uint8_t)(((hsize >> 3) - 1) | (((vsize >> 3) - 1) << 4));
        meta[128 + k * 2]     = eflags;
        meta[128 + k * 2 + 1] = blast;

        memcpy(mask + (size_t)k * 64u, p->fb_active_mask64 + (size_t)fb_idx * 64u, 64u);

        pack_tile_clamped(y_tiles + (size_t)k * 68u * 68u, 68, 68, p->y_src, p->y_sstride, y_w, y_h, y0 - 2, x0 - 2);
        pack_tile_clamped(y_ref + (size_t)k * 64u * 64u, 64, 64, p->y_ref, p->y_rstride, y_w, y_h, y0, x0);

        uint8_t* ct = c_tiles + (size_t)k * 36u * 36u * 2u;
        uint8_t* cr = c_ref + (size_t)k * 32u * 32u * 2u;
        pack_tile_clamped(ct, 36, 36, p->u_src, p->u_sstride, c_w, c_h, yc0 - 2, xc0 - 2);
        pack_tile_clamped(ct + 36u * 36u, 36, 36, p->v_src, p->v_sstride, c_w, c_h, yc0 - 2, xc0 - 2);
        pack_tile_clamped(cr, 32, 32, p->u_ref, p->u_rstride, c_w, c_h, yc0, xc0);
        pack_tile_clamped(cr + 32u * 32u, 32, 32, p->v_ref, p->v_rstride, c_w, c_h, yc0, xc0);
    }

    double t1 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    CdefDirPC pc_dir = {
        .num_active_fbs = num_active,
        .coeff_shift    = p->coeff_shift,
    };
    CdefMsePC pc_mse = {
        .num_active_fbs = num_active,
        .total_fs       = total_fs,
        .damping        = p->damping,
        .coeff_shift    = p->coeff_shift,
        .sub_luma       = p->sub_luma,
        .sub_chroma     = p->sub_chroma,
    };

    vkResetFences(ctx->device, 1, &ctx->fence);
    vkResetCommandBuffer(ctx->cmd_buf, 0);

    VkCommandBufferBeginInfo bi = {0};
    bi.sType                    = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags                    = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd_buf, &bi);

    if (ctx->query_pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(ctx->cmd_buf, ctx->query_pool, 0, 3);
        vkCmdWriteTimestamp(ctx->cmd_buf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->query_pool, 0);
    }

    // Pass 1: find_dir + var (1 workgroup per active FB, zero register spill)
    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_dir);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_dir, 0, 1, &c->ds_dir, 0, NULL);
    vkCmdPushConstants(ctx->cmd_buf, c->pl_dir, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_dir), &pc_dir);
    vkCmdDispatch(ctx->cmd_buf, (uint32_t)num_active, 1, 1);

    VkMemoryBarrier mb_pass = {0};
    mb_pass.sType           = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb_pass.srcAccessMask   = VK_ACCESS_SHADER_WRITE_BIT;
    mb_pass.dstAccessMask   = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(ctx->cmd_buf,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb_pass, 0, NULL, 0, NULL);

    if (ctx->query_pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(ctx->cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx->query_pool, 1);
    }

    // Zero uint32 atomic accumulators in host-cached coherent unified memory
    memset(c->buf_mse_y.mapped,  0, (size_t)num_active * 64u * sizeof(uint32_t));
    memset(c->buf_mse_uv.mapped, 0, (size_t)num_active * 64u * sizeof(uint32_t));

    // Pass 2: 1-row/thread dispatch (num_active_fbs * 8 x total_fs) — 8x fewer threads, packed uint loads!
    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_mse);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_mse, 0, 1, &c->ds_mse, 0, NULL);
    vkCmdPushConstants(ctx->cmd_buf, c->pl_mse, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_mse), &pc_mse);
    vkCmdDispatch(ctx->cmd_buf, (uint32_t)num_active * 8u, (uint32_t)total_fs, 1);

    if (ctx->query_pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(ctx->cmd_buf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->query_pool, 2);
    }

    VkMemoryBarrier mb_host = {0};
    mb_host.sType           = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb_host.srcAccessMask   = VK_ACCESS_SHADER_WRITE_BIT;
    mb_host.dstAccessMask   = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(ctx->cmd_buf,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb_host, 0, NULL, 0, NULL);

    vkEndCommandBuffer(ctx->cmd_buf);

    VkSubmitInfo si       = {0};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &ctx->cmd_buf;
    if (vkQueueSubmit(ctx->queue, 1, &si, ctx->fence) != VK_SUCCESS ||
        vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        pthread_mutex_unlock(&ctx->lock);
        free(active_map);
        return false;
    }
    double t2 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    const uint32_t (*gpu_mse_y)[64]  = (const uint32_t (*)[64])c->buf_mse_y.mapped;
    const uint32_t (*gpu_mse_uv)[64] = (const uint32_t (*)[64])c->buf_mse_uv.mapped;
    const uint8_t*  gpu_dir          = (const uint8_t*)c->buf_dir.mapped;
    const int32_t*  gpu_var          = (const int32_t*)c->buf_var.mapped;
    const uint32_t  sh2              = (uint32_t)(2 * p->coeff_shift);

    for (int32_t k = 0; k < num_active; k++) {
        const int32_t fb_idx = active_map[k];
        for (int32_t gi = 0; gi < total_fs; gi++) {
            p->mse_y[fb_idx][gi] = (uint64_t)(gpu_mse_y[k][gi] >> sh2) * (uint64_t)p->sub_luma;
            if ((int8_t)meta[64 + gi] == -1) {
                p->mse_uv[fb_idx][gi] = UINT64_C(1040400) * UINT64_C(64);
            } else {
                p->mse_uv[fb_idx][gi] = (uint64_t)(gpu_mse_uv[k][gi] >> sh2) * (uint64_t)p->sub_chroma;
            }
        }
        memcpy(p->out_dir + (size_t)fb_idx * 64u, gpu_dir + (size_t)k * 64u, 64u);
        memcpy(p->out_var + (size_t)fb_idx * 64u, gpu_var + (size_t)k * 64u, 64u * sizeof(int32_t));
    }

    if (ctx->enable_stats) {
        double t3 = vk_hybrid_now_ms();
        ctx->stats.cdef_dispatches++;
        ctx->stats.cdef_active_fbs += (uint64_t)num_active;
        ctx->stats.cdef_upload_ms += (t1 - t0);
        ctx->stats.cdef_wait_ms += (t2 - t1);
        ctx->stats.cdef_readback_ms += (t3 - t2);
        if (ctx->query_pool != VK_NULL_HANDLE) {
            uint64_t ts[3] = {0, 0, 0};
            if (vkGetQueryPoolResults(
                    ctx->device, ctx->query_pool, 0, 3, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) ==
                VK_SUCCESS) {
                ctx->stats.cdef_dir_gpu_ms += (double)(ts[1] - ts[0]) * ctx->timestamp_period_ns * 1e-6;
                ctx->stats.cdef_mse_gpu_ms += (double)(ts[2] - ts[1]) * ctx->timestamp_period_ns * 1e-6;
                ctx->stats.cdef_gpu_ms     += (double)(ts[2] - ts[0]) * ctx->timestamp_period_ns * 1e-6;
            }
        }
    }

    pthread_mutex_unlock(&ctx->lock);
    free(active_map);
    return true;
}
