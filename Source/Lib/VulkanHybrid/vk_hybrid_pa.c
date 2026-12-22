/*
 * Vulkan Compute Hybrid Offload — PA Preprocessing (#9): Bit-Exact SEA Box-Sum Planes
 */
#include "vk_hybrid_internal.h"
#include "pa_sea_planes_spv.h"

#include <string.h>

typedef struct PaSeaPC {
    int32_t width_pad;
    int32_t height_pad;
    int32_t stride;
    int32_t pass;
} PaSeaPC;

bool vk_hybrid_pa_init(VkHybridContext* ctx) {
    VkHybridPaState* st = &ctx->pa;
    if (st->ready) return true;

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

    VkDescriptorPoolSize psz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes    = &psz;
    if (vkCreateDescriptorPool(ctx->device, &dpci, NULL, &st->desc_pool) != VK_SUCCESS) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }

    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = st->desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts        = &st->dsl;
    if (vkAllocateDescriptorSets(ctx->device, &dsai, &st->ds) != VK_SUCCESS) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }

    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PaSeaPC)};
    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 1;
    plci.pSetLayouts            = &st->dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &pcr;
    if (vkCreatePipelineLayout(ctx->device, &plci, NULL, &st->pl) != VK_SUCCESS) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }

    VkShaderModule mod = vk_hybrid_create_shader_module(ctx, pa_sea_planes_spv, sizeof(pa_sea_planes_spv));
    if (mod == VK_NULL_HANDLE) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName  = "main";
    cpci.layout       = st->pl;
    VkResult res = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, &st->pipe_hsum);
    vkDestroyShaderModule(ctx->device, mod, NULL);
    if (res != VK_SUCCESS || !vk_hybrid_sync_init(ctx, &st->sync, 2)) {
        vk_hybrid_pa_destroy(ctx);
        return false;
    }

    st->descriptors_dirty = true;
    st->ready             = true;
    return true;
}

void vk_hybrid_pa_destroy(VkHybridContext* ctx) {
    VkHybridPaState* st = &ctx->pa;
    if (ctx->device != VK_NULL_HANDLE) {
        vk_hybrid_sync_destroy(ctx, &st->sync);
        vk_hybrid_destroy_buffer(ctx, &st->buf_hsum);
        vk_hybrid_destroy_buffer(ctx, &st->buf_sea);
        if (st->pipe_hsum) vkDestroyPipeline(ctx->device, st->pipe_hsum, NULL);
        if (st->pl) vkDestroyPipelineLayout(ctx->device, st->pl, NULL);
        if (st->desc_pool) vkDestroyDescriptorPool(ctx->device, st->desc_pool, NULL);
        if (st->dsl) vkDestroyDescriptorSetLayout(ctx->device, st->dsl, NULL);
    }
    st->ready             = false;
    st->cap_bytes         = 0;
    st->descriptors_dirty = true;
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

    // Reuse buf_hsum as [src_padded (src_bytes rounded 4 KiB)] or keep a small staging src?
    // Even simpler: dst_hsum holds uint16[stride*h], and pack src into buf_hsum? No, allocate separate?
    // Using buf_sea for output and storing src in top of buf_hsum is zero extra descriptors!
    // Wait: we have 3 bindings (0=src, 1=hsum, 2=sea) — src is only ~250 KiB for 1/16 res!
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
