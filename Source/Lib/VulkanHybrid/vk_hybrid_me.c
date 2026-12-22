/*
 * Vulkan Compute Hybrid Offload — HME Level 0 (#1): Bit-Exact 1/16-res 16x8 Sub-SAD / 16x16 Full-SAD
 *
 * Batches ALL SBs x ALL (list, ref, sr_w, sr_h) search windows of a frame in 1 zero-copy BDA dispatch.
 * Exact tie-break order matches svt_sad_loop_16xh_sea_avx512(): (sad << 16) | (y << x_bits) | x.
 */
#include "vk_hybrid_internal.h"
#include "hme_l0_search_spv.h"

#include <string.h>

typedef struct HmeL0PC {
    uint32_t num_tasks;
    uint32_t src_slot;
    int32_t  stride;
    int32_t  pad;
} HmeL0PC;

bool vk_hybrid_me_init(VkHybridContext* ctx) {
    VkHybridMeState* st = &ctx->me;
    if (st->ready) return true;
    if (!ctx->has_ext_mem_host || !ctx->has_bda) return false;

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
        vk_hybrid_me_destroy(ctx);
        return false;
    }

    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = st->desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts        = &st->dsl;
    if (vkAllocateDescriptorSets(ctx->device, &dsai, &st->ds) != VK_SUCCESS) {
        vk_hybrid_me_destroy(ctx);
        return false;
    }

    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(HmeL0PC)};
    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 1;
    plci.pSetLayouts            = &st->dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &pcr;
    if (vkCreatePipelineLayout(ctx->device, &plci, NULL, &st->pl) != VK_SUCCESS) {
        vk_hybrid_me_destroy(ctx);
        return false;
    }

    VkShaderModule mod = vk_hybrid_create_shader_module(ctx, hme_l0_search_spv, sizeof(hme_l0_search_spv));
    if (mod == VK_NULL_HANDLE) {
        vk_hybrid_me_destroy(ctx);
        return false;
    }

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName  = "main";
    cpci.layout       = st->pl;
    VkResult res = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, &st->pipe);
    vkDestroyShaderModule(ctx->device, mod, NULL);
    if (res != VK_SUCCESS ||
        !vk_hybrid_ensure_buffer(ctx, &st->buf_ref_y_bda, (VkDeviceSize)(VK_HME_MAX_REFS + 1) * sizeof(uint64_t)) ||
        !vk_hybrid_sync_init(ctx, &st->sync, 2)) {
        vk_hybrid_me_destroy(ctx);
        return false;
    }

    st->descriptors_dirty = true;
    st->ready             = true;
    return true;
}

void vk_hybrid_me_destroy(VkHybridContext* ctx) {
    VkHybridMeState* st = &ctx->me;
    if (ctx->device != VK_NULL_HANDLE) {
        vk_hybrid_sync_destroy(ctx, &st->sync);
        vk_hybrid_destroy_buffer(ctx, &st->buf_ref_y_bda);
        vk_hybrid_destroy_buffer(ctx, &st->buf_tasks);
        vk_hybrid_destroy_buffer(ctx, &st->buf_results);
        if (st->pipe) vkDestroyPipeline(ctx->device, st->pipe, NULL);
        if (st->pl) vkDestroyPipelineLayout(ctx->device, st->pl, NULL);
        if (st->desc_pool) vkDestroyDescriptorPool(ctx->device, st->desc_pool, NULL);
        if (st->dsl) vkDestroyDescriptorSetLayout(ctx->device, st->dsl, NULL);
    }
    st->ready             = false;
    st->cap_tasks         = 0;
    st->descriptors_dirty = true;
}

bool vk_hybrid_me_hme_l0_frame(VkHybridContext* ctx, const VkHybridHmeL0Params* p) {
    if (!ctx || !p || p->num_tasks == 0 || !p->src.y || !p->tasks || !p->out_results) return false;
    const int32_t stride = p->src.y_stride;
    const int32_t pad    = p->src.border;
    if ((stride & 3) != 0 || (pad & 3) != 0) return false;

    for (uint32_t r = 0; r < VK_HME_MAX_REFS; r++) {
        if (!p->refs[r].y) continue;
        if (p->refs[r].y_stride != stride || p->refs[r].border != pad) return false;
    }

    VkHybridMeState* st = &ctx->me;
    pthread_mutex_lock(&st->sync.lock);
    if (!st->ready && !vk_hybrid_me_init(ctx)) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }
    if (p->num_tasks > st->cap_tasks) {
        uint32_t cap = p->num_tasks + 1024u;
        if (!vk_hybrid_ensure_buffer(ctx, &st->buf_tasks, (VkDeviceSize)cap * sizeof(VkHybridHmeTask)) ||
            !vk_hybrid_ensure_buffer(ctx, &st->buf_results, (VkDeviceSize)cap * sizeof(VkHybridHmeResult))) {
            pthread_mutex_unlock(&st->sync.lock);
            return false;
        }
        st->cap_tasks         = cap;
        st->descriptors_dirty = true;
    }
    if (st->descriptors_dirty) {
        VkDescriptorBufferInfo bi[3] = {
            {st->buf_ref_y_bda.buf, 0, VK_WHOLE_SIZE},
            {st->buf_tasks.buf, 0, VK_WHOLE_SIZE},
            {st->buf_results.buf, 0, VK_WHOLE_SIZE},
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

    bool      pinned[VK_HOST_IMPORT_SLOTS] = {false};
    uint64_t* y_bdas                       = (uint64_t*)st->buf_ref_y_bda.mapped;
    const uint32_t src_slot                = VK_HME_MAX_REFS;

    const uint8_t* src_orig = p->src.y - (ptrdiff_t)pad * (ptrdiff_t)stride - pad;
    if (!vk_hybrid_resolve_host_bda(ctx, p->src.y_alloc_raw, p->src.y_alloc_sz, src_orig,
                                    pinned, &y_bdas[src_slot], NULL)) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }
    for (uint32_t r = 0; r < VK_HME_MAX_REFS; r++) {
        if (!p->refs[r].y) {
            y_bdas[r] = 0;
            continue;
        }
        const uint8_t* r_orig = p->refs[r].y - (ptrdiff_t)pad * (ptrdiff_t)stride - pad;
        if (!vk_hybrid_resolve_host_bda(ctx, p->refs[r].y_alloc_raw, p->refs[r].y_alloc_sz, r_orig,
                                        pinned, &y_bdas[r], NULL)) {
            pthread_mutex_unlock(&st->sync.lock);
            return false;
        }
    }
    memcpy(st->buf_tasks.mapped, p->tasks, (size_t)p->num_tasks * sizeof(VkHybridHmeTask));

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

    HmeL0PC pc = {p->num_tasks, src_slot, stride, pad};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl, 0, 1, &st->ds, 0, NULL);
    vkCmdPushConstants(cmd, st->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, p->num_tasks, 1, 1);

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
    memcpy(p->out_results, st->buf_results.mapped, (size_t)p->num_tasks * sizeof(VkHybridHmeResult));
    double t3 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    if (ctx->enable_stats) {
        if (qp != VK_NULL_HANDLE) {
            uint64_t ts[2] = {0, 0};
            if (vkGetQueryPoolResults(ctx->device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                ctx->stats.me_gpu_ms += (double)(ts[1] - ts[0]) * ctx->timestamp_period_ns * 1e-6;
            }
        }
        ctx->stats.me_dispatches++;
        ctx->stats.me_tasks       += (uint64_t)p->num_tasks;
        ctx->stats.me_upload_ms   += (t1 - t0);
        ctx->stats.me_wait_ms     += (t2 - t1);
        ctx->stats.me_readback_ms += (t3 - t2);
    }

    pthread_mutex_unlock(&st->sync.lock);
    return true;
}
