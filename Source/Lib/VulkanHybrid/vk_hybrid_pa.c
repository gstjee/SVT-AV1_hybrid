/*
 * Vulkan Compute Hybrid Offload — PA Preprocessing (#9):
 *   - Fused 1-command-buffer 1/4 downsample+pad -> 1/16 downsample+pad -> SEA box-sum planes
 *   - Zero intermediate CPU readback between 1/4, 1/16, and SEA passes
 */
#include "vk_hybrid_internal.h"
#include "pa_sea_planes_spv.h"
#include "pa_downsample_spv.h"

#include <string.h>

typedef struct PaSeaPC {
    int32_t width_pad;
    int32_t height_pad;
    int32_t stride;
    int32_t pass;
} PaSeaPC;

typedef struct PaDsPC {
    int32_t in_w;
    int32_t in_h;
    int32_t in_stride;
    int32_t in_border;
    int32_t out_w;
    int32_t out_h;
    int32_t out_stride;
    int32_t out_border;
    int32_t use_bda;
} PaDsPC;

bool vk_hybrid_pa_init(VkHybridContext* ctx) {
    VkHybridPaState* st = &ctx->pa;
    if (st->ready) return true;

    // SEA descriptor layout (3 storage buffers)
    VkDescriptorSetLayoutBinding bindings[3];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t i = 0; i < 3; i++) {
        bindings[i].binding         = i;
        bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {0};
    dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 3;
    dslci.pBindings    = bindings;
    if (vkCreateDescriptorSetLayout(ctx->device, &dslci, NULL, &st->dsl) != VK_SUCCESS) return false;
    if (vkCreateDescriptorSetLayout(ctx->device, &dslci, NULL, &st->dsl_ds) != VK_SUCCESS) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }

    VkDescriptorPoolSize psz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12};
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 4;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes    = &psz;
    if (vkCreateDescriptorPool(ctx->device, &dpci, NULL, &st->desc_pool) != VK_SUCCESS) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }

    VkDescriptorSetLayout layouts[4] = {st->dsl, st->dsl, st->dsl_ds, st->dsl_ds};
    VkDescriptorSet       sets[4]    = {0};
    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = st->desc_pool;
    dsai.descriptorSetCount = 4;
    dsai.pSetLayouts        = layouts;
    if (vkAllocateDescriptorSets(ctx->device, &dsai, sets) != VK_SUCCESS) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }
    st->ds           = sets[0];
    st->ds_sea_fused = sets[1];
    st->ds_qtr       = sets[2];
    st->ds_six       = sets[3];

    VkPushConstantRange pcr_sea = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PaSeaPC)};
    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 1;
    plci.pSetLayouts            = &st->dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &pcr_sea;
    if (vkCreatePipelineLayout(ctx->device, &plci, NULL, &st->pl) != VK_SUCCESS) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }

    VkPushConstantRange pcr_ds = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PaDsPC)};
    plci.pSetLayouts         = &st->dsl_ds;
    plci.pPushConstantRanges = &pcr_ds;
    if (vkCreatePipelineLayout(ctx->device, &plci, NULL, &st->pl_ds) != VK_SUCCESS) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }

    VkShaderModule mod_sea = vk_hybrid_create_shader_module(ctx, pa_sea_planes_spv, sizeof(pa_sea_planes_spv));
    if (mod_sea == VK_NULL_HANDLE) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }
    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod_sea;
    cpci.stage.pName  = "main";
    cpci.layout       = st->pl;
    VkResult res = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, &st->pipe_hsum);
    vkDestroyShaderModule(ctx->device, mod_sea, NULL);
    if (res != VK_SUCCESS) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }

    VkShaderModule mod_ds = vk_hybrid_create_shader_module(ctx, pa_downsample_spv, sizeof(pa_downsample_spv));
    if (mod_ds == VK_NULL_HANDLE) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }
    cpci.stage.module = mod_ds;
    cpci.layout       = st->pl_ds;
    res = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, &st->pipe_ds);
    vkDestroyShaderModule(ctx->device, mod_ds, NULL);
    if (res != VK_SUCCESS ||
        !vk_hybrid_ensure_buffer(ctx, &st->buf_src_bda, 256) ||
        !vk_hybrid_sync_init(ctx, &st->sync, 2)) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }

    st->descriptors_dirty = true;
    st->fused_desc_dirty  = true;
    st->ready             = true;
    return true;
}

void vk_hybrid_pa_destroy(VkHybridContext* ctx) {
    VkHybridPaState* st = &ctx->pa;
    if (ctx->device != VK_NULL_HANDLE) {
        vk_hybrid_sync_destroy(ctx, &st->sync);
        vk_hybrid_destroy_buffer(ctx, &st->buf_src_bda);
        vk_hybrid_destroy_buffer(ctx, &st->buf_qtr);
        vk_hybrid_destroy_buffer(ctx, &st->buf_six);
        vk_hybrid_destroy_buffer(ctx, &st->buf_hsum);
        vk_hybrid_destroy_buffer(ctx, &st->buf_sea);
        if (st->pipe_ds) vkDestroyPipeline(ctx->device, st->pipe_ds, NULL);
        if (st->pipe_hsum) vkDestroyPipeline(ctx->device, st->pipe_hsum, NULL);
        if (st->pl_ds) vkDestroyPipelineLayout(ctx->device, st->pl_ds, NULL);
        if (st->pl) vkDestroyPipelineLayout(ctx->device, st->pl, NULL);
        if (st->desc_pool) vkDestroyDescriptorPool(ctx->device, st->desc_pool, NULL);
        if (st->dsl_ds) vkDestroyDescriptorSetLayout(ctx->device, st->dsl_ds, NULL);
        if (st->dsl) vkDestroyDescriptorSetLayout(ctx->device, st->dsl, NULL);
    }
    st->ready             = false;
    st->cap_bytes         = 0;
    st->cap_qtr_bytes     = 0;
    st->cap_six_bytes     = 0;
    st->descriptors_dirty = true;
    st->fused_desc_dirty  = true;
}

bool vk_hybrid_pa_downsample_and_sea(VkHybridContext* ctx, const VkHybridPaFullParams* p) {
    if (!ctx || !p || !ctx->has_ext_mem_host || !ctx->has_bda) return false;
    if (!p->do_qtr || !p->do_six || !p->y_src || !p->qtr_dst || !p->six_dst) return false;
    if ((p->src_stride & 3) != 0 || (p->qtr_stride & 3) != 0 || (p->six_stride & 3) != 0) return false;
    if ((p->src_w & 3) != 0 || (p->src_h & 3) != 0) return false;

    const int32_t qtr_tot_h = p->qtr_h + 2 * p->qtr_border;
    const int32_t six_tot_h = p->six_h + 2 * p->six_border;
    const int32_t six_tot_w = p->six_w + 2 * p->six_border;
    const size_t  qtr_bytes = (size_t)p->qtr_stride * (size_t)qtr_tot_h;
    const size_t  six_bytes = (size_t)p->six_stride * (size_t)six_tot_h;
    const size_t  sea_plane = six_bytes * sizeof(uint16_t);
    const size_t  sea_bytes = sea_plane * 2u;
    if (p->do_sea && (six_tot_w < 8 || six_tot_h < 8 || !p->sea_sub_dst || !p->sea_full_dst)) return false;

    VkHybridPaState* st = &ctx->pa;
    pthread_mutex_lock(&st->sync.lock);
    if (!st->ready && !vk_hybrid_pa_init(ctx)) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }

    const size_t hsum_off = (six_bytes + 255u) & ~((size_t)255u);
    const size_t need_hsum = hsum_off + sea_plane;
    if (qtr_bytes > st->cap_qtr_bytes || six_bytes > st->cap_six_bytes || need_hsum > st->cap_bytes) {
        if (!vk_hybrid_ensure_buffer(ctx, &st->buf_qtr, (VkDeviceSize)qtr_bytes) ||
            !vk_hybrid_ensure_buffer(ctx, &st->buf_six, (VkDeviceSize)six_bytes) ||
            !vk_hybrid_ensure_buffer(ctx, &st->buf_hsum, (VkDeviceSize)(need_hsum + 65536u)) ||
            !vk_hybrid_ensure_buffer(ctx, &st->buf_sea, (VkDeviceSize)sea_bytes)) {
            pthread_mutex_unlock(&st->sync.lock);
            return false;
        }
        st->cap_qtr_bytes     = qtr_bytes;
        st->cap_six_bytes     = six_bytes;
        st->cap_bytes         = need_hsum + 65536u;
        st->descriptors_dirty = true;
        st->fused_desc_dirty  = true;
    }
    if (st->fused_desc_dirty) {
        VkDescriptorBufferInfo bi_q[3] = {
            {st->buf_src_bda.buf, 0, VK_WHOLE_SIZE},
            {st->buf_qtr.buf, 0, VK_WHOLE_SIZE},
            {st->buf_qtr.buf, 0, VK_WHOLE_SIZE},
        };
        VkDescriptorBufferInfo bi_s[3] = {
            {st->buf_src_bda.buf, 0, VK_WHOLE_SIZE},
            {st->buf_qtr.buf, 0, VK_WHOLE_SIZE},
            {st->buf_six.buf, 0, VK_WHOLE_SIZE},
        };
        VkDescriptorBufferInfo bi_sea[3] = {
            {st->buf_six.buf, 0, six_bytes},
            {st->buf_hsum.buf, hsum_off, sea_plane},
            {st->buf_sea.buf, 0, sea_bytes},
        };
        VkWriteDescriptorSet writes[9];
        memset(writes, 0, sizeof(writes));
        for (uint32_t i = 0; i < 3; i++) {
            writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet          = st->ds_qtr;
            writes[i].dstBinding      = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo     = &bi_q[i];

            writes[3 + i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[3 + i].dstSet          = st->ds_six;
            writes[3 + i].dstBinding      = i;
            writes[3 + i].descriptorCount = 1;
            writes[3 + i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[3 + i].pBufferInfo     = &bi_s[i];

            writes[6 + i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[6 + i].dstSet          = st->ds_sea_fused;
            writes[6 + i].dstBinding      = i;
            writes[6 + i].descriptorCount = 1;
            writes[6 + i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[6 + i].pBufferInfo     = &bi_sea[i];
        }
        vkUpdateDescriptorSets(ctx->device, 9, writes, 0, NULL);
        st->fused_desc_dirty = false;
    }

    double t0 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;
    const uint8_t* src_orig = p->y_src - (ptrdiff_t)p->src_border * (ptrdiff_t)p->src_stride - p->src_border;
    bool pinned[VK_HOST_IMPORT_SLOTS] = {false};
    uint64_t* src_bda_ptr = (uint64_t*)st->buf_src_bda.mapped;
    if (!vk_hybrid_resolve_host_bda(ctx, p->y_alloc_raw, p->y_alloc_sz, src_orig, pinned, &src_bda_ptr[0], NULL)) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }
    double t1 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    VkCommandBuffer cmd = st->sync.cmd_buf;
    VkFence         fnc = st->sync.fence;
    VkQueryPool     qp  = st->sync.query_pool;

    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo cbbi = {0};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &cbbi);
    if (qp != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, qp, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }

    VkMemoryBarrier mb = {0};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    // Pass 0: full-res (zero-copy BDA) -> 1/4 padded
    PaDsPC pc_q = {p->src_w, p->src_h, p->src_stride, p->src_border,
                   p->qtr_w, p->qtr_h, p->qtr_stride, p->qtr_border, 1};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_ds);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl_ds, 0, 1, &st->ds_qtr, 0, NULL);
    vkCmdPushConstants(cmd, st->pl_ds, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_q), &pc_q);
    vkCmdDispatch(cmd, (uint32_t)(((p->qtr_w + 2 * p->qtr_border + 3) / 4 + 15) / 16),
                  (uint32_t)((qtr_tot_h + 15) / 16), 1);

    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    // Pass 1: 1/4 padded (in GPU/LLC) -> 1/16 padded
    PaDsPC pc_s = {p->qtr_w, p->qtr_h, p->qtr_stride, p->qtr_border,
                   p->six_w, p->six_h, p->six_stride, p->six_border, 0};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl_ds, 0, 1, &st->ds_six, 0, NULL);
    vkCmdPushConstants(cmd, st->pl_ds, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_s), &pc_s);
    vkCmdDispatch(cmd, (uint32_t)(((six_tot_w + 3) / 4 + 15) / 16),
                  (uint32_t)((six_tot_h + 15) / 16), 1);

    // Optional Pass 2 & 3: 1/16 padded (in GPU/LLC) -> SEA hsum -> sea_sub/sea_full
    if (p->do_sea) {
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
        const uint32_t gx = (uint32_t)(((p->six_stride / 2) + 15) / 16);
        const uint32_t gy = (uint32_t)((six_tot_h + 15) / 16);
        PaSeaPC pc_sea = {six_tot_w, six_tot_h, p->six_stride, 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_hsum);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl, 0, 1, &st->ds_sea_fused, 0, NULL);
        vkCmdPushConstants(cmd, st->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_sea), &pc_sea);
        vkCmdDispatch(cmd, gx, gy, 1);

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
        pc_sea.pass = 1;
        vkCmdPushConstants(cmd, st->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_sea), &pc_sea);
        vkCmdDispatch(cmd, gx, gy, 1);
    }

    if (qp != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);
    }
    vkEndCommandBuffer(cmd);

    vkResetFences(ctx->device, 1, &fnc);
    if (vk_hybrid_queue_submit(ctx, cmd, fnc) != VK_SUCCESS ||
        vkWaitForFences(ctx->device, 1, &fnc, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }

    double t2 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;
    memcpy(p->qtr_dst, st->buf_qtr.mapped, qtr_bytes);
    memcpy(p->six_dst, st->buf_six.mapped, six_bytes);
    if (p->do_sea) {
        const uint8_t* sea_ptr = (const uint8_t*)st->buf_sea.mapped;
        memcpy(p->sea_sub_dst, sea_ptr, sea_plane);
        memcpy(p->sea_full_dst, sea_ptr + sea_plane, sea_plane);
    }
    double t3 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    if (ctx->enable_stats) {
        if (qp != VK_NULL_HANDLE) {
            uint64_t ts[2] = {0, 0};
            if (vkGetQueryPoolResults(ctx->device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                ctx->stats.pa_gpu_ms += (double)(ts[1] - ts[0]) * ctx->timestamp_period_ns * 1e-6;
            }
        }
        ctx->stats.pa_dispatches++;
        ctx->stats.pa_upload_ms   += (t1 - t0);
        ctx->stats.pa_wait_ms     += (t2 - t1);
        ctx->stats.pa_readback_ms += (t3 - t2);
    }

    pthread_mutex_unlock(&st->sync.lock);
    return true;
}

bool vk_hybrid_pa_compute_sea(VkHybridContext* ctx, const VkHybridPaSeaParams* p) {
    if (!ctx || !p || !p->y || !p->dst_sub || !p->dst_full) return false;
    if ((p->y_stride & 3) != 0) return false;
    const int32_t w = p->width + 2 * p->border;
    const int32_t h = p->height + 2 * p->border;
    if (w < 8 || h < 8) return false;

    const size_t src_bytes   = (size_t)p->y_stride * (size_t)h;
    const size_t plane_bytes = src_bytes * sizeof(uint16_t);
    const size_t sea_bytes   = plane_bytes * 2u;

    VkHybridPaState* st = &ctx->pa;
    pthread_mutex_lock(&st->sync.lock);
    if (!st->ready && !vk_hybrid_pa_init(ctx)) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }

    const size_t hsum_off = (src_bytes + 255u) & ~((size_t)255u);
    const size_t need_buf1 = hsum_off + plane_bytes;
    if (need_buf1 > st->cap_bytes) {
        size_t cap = need_buf1 + 65536u;
        if (!vk_hybrid_ensure_buffer(ctx, &st->buf_hsum, (VkDeviceSize)cap) ||
            !vk_hybrid_ensure_buffer(ctx, &st->buf_sea, (VkDeviceSize)sea_bytes)) {
            pthread_mutex_unlock(&st->sync.lock);
            return false;
        }
        st->cap_bytes         = cap;
        st->descriptors_dirty = true;
        st->fused_desc_dirty  = true;
    }
    if (st->descriptors_dirty) {
        VkDescriptorBufferInfo bi[3] = {
            {st->buf_hsum.buf, 0, hsum_off},
            {st->buf_hsum.buf, hsum_off, plane_bytes},
            {st->buf_sea.buf, 0, sea_bytes},
        };
        VkWriteDescriptorSet writes[3];
        memset(writes, 0, sizeof(writes));
        for (uint32_t i = 0; i < 3; i++) {
            writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet          = st->ds;
            writes[i].dstBinding      = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo     = &bi[i];
        }
        vkUpdateDescriptorSets(ctx->device, 3, writes, 0, NULL);
        st->descriptors_dirty = false;
    }

    double t0 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;
    const uint8_t* src_orig = p->y - (ptrdiff_t)p->border * (ptrdiff_t)p->y_stride - p->border;
    memcpy(st->buf_hsum.mapped, src_orig, src_bytes);
    double t1 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    VkCommandBuffer cmd = st->sync.cmd_buf;
    VkFence         fnc = st->sync.fence;
    VkQueryPool     qp  = st->sync.query_pool;

    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo cbbi = {0};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &cbbi);
    if (qp != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, qp, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }

    const uint32_t gx = (uint32_t)(((p->y_stride / 2) + 15) / 16);
    const uint32_t gy = (uint32_t)((h + 15) / 16);
    PaSeaPC pc = {w, h, p->y_stride, 0};

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_hsum);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl, 0, 1, &st->ds, 0, NULL);
    vkCmdPushConstants(cmd, st->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, gx, gy, 1);

    VkMemoryBarrier mb = {0};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    pc.pass = 1;
    vkCmdPushConstants(cmd, st->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, gx, gy, 1);

    if (qp != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);
    }
    vkEndCommandBuffer(cmd);

    vkResetFences(ctx->device, 1, &fnc);
    if (vk_hybrid_queue_submit(ctx, cmd, fnc) != VK_SUCCESS ||
        vkWaitForFences(ctx->device, 1, &fnc, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }

    double t2 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;
    const uint8_t* sea_ptr = (const uint8_t*)st->buf_sea.mapped;
    memcpy(p->dst_sub, sea_ptr, plane_bytes);
    memcpy(p->dst_full, sea_ptr + plane_bytes, plane_bytes);
    double t3 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    if (ctx->enable_stats) {
        if (qp != VK_NULL_HANDLE) {
            uint64_t ts[2] = {0, 0};
            if (vkGetQueryPoolResults(ctx->device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                ctx->stats.pa_gpu_ms += (double)(ts[1] - ts[0]) * ctx->timestamp_period_ns * 1e-6;
            }
        }
        ctx->stats.pa_dispatches++;
        ctx->stats.pa_upload_ms   += (t1 - t0);
        ctx->stats.pa_wait_ms     += (t2 - t1);
        ctx->stats.pa_readback_ms += (t3 - t2);
    }

    pthread_mutex_unlock(&st->sync.lock);
    return true;
}
