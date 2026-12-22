/*
 * Vulkan Compute Hybrid Offload — Bit-Exact 8-bit TPL Source Search (Preset 5)
 *
 * Offloads Preset-5 16x16 full-pel DC_PRED SAD + Inter SAD + 16x16 N4 DCT + quantize_fp
 * in 1 zero-copy BDA command buffer submission per frame.
 */
#include "vk_hybrid_internal.h"
#include "tpl_src_search_spv.h"

#include <string.h>

typedef struct TplPC {
    uint32_t num_blocks;
    uint32_t src_slot;
    int32_t  width;
    int32_t  height;
    int32_t  ref_max_width;
    int32_t  ref_max_height;
    int32_t  src_stride;
    int32_t  ref_stride;
    int32_t  src_pad;
    int32_t  ref_pad;
    uint32_t disable_intra_pred;
    int32_t  round_dc;
    int32_t  round_ac;
    int32_t  quant_dc;
    int32_t  quant_ac;
    int32_t  dequant_dc;
    int32_t  dequant_ac;
} TplPC;

typedef struct TplGpuBlock {
    uint32_t org_xy;
    uint32_t num_cands;
    uint32_t stats_idx;
    uint32_t pad;
    uint32_t cands[VK_TPL_MAX_CANDS * 2];
} TplGpuBlock;

typedef struct TplGpuResult {
    int64_t  srcrf_dist;
    uint32_t mv_xy;
    int32_t  best_rf_idx;
    uint32_t best_mode;
    uint32_t pad;
} TplGpuResult;

static inline uint32_t pack_mv_i16(int16_t mx, int16_t my) {
    return ((uint32_t)(uint16_t)mx) | (((uint32_t)(uint16_t)my) << 16u);
}

bool vk_hybrid_tpl_init(VkHybridContext* ctx) {
    VkHybridTplState* st = &ctx->tpl;
    if (st->ready) {
        return true;
    }
    if (!ctx->has_ext_mem_host || !ctx->has_bda) {
        return false;
    }

    VkDescriptorSetLayoutBinding bindings[3];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t i = 0; i < 3; i++) {
        bindings[i].binding         = i;
        bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {0};
    dslci.sType                           = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount                    = 3;
    dslci.pBindings                       = bindings;
    if (vkCreateDescriptorSetLayout(ctx->device, &dslci, NULL, &st->dsl) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorPoolSize psz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes    = &psz;
    if (vkCreateDescriptorPool(ctx->device, &dpci, NULL, &st->desc_pool) != VK_SUCCESS) {
        vk_hybrid_tpl_destroy(ctx);
        return false;
    }

    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = st->desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts        = &st->dsl;
    if (vkAllocateDescriptorSets(ctx->device, &dsai, &st->ds) != VK_SUCCESS) {
        vk_hybrid_tpl_destroy(ctx);
        return false;
    }

    VkPushConstantRange pcr = {0};
    pcr.stageFlags          = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset              = 0;
    pcr.size                = sizeof(TplPC);

    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType                      = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount             = 1;
    plci.pSetLayouts                = &st->dsl;
    plci.pushConstantRangeCount     = 1;
    plci.pPushConstantRanges        = &pcr;
    if (vkCreatePipelineLayout(ctx->device, &plci, NULL, &st->pl) != VK_SUCCESS) {
        vk_hybrid_tpl_destroy(ctx);
        return false;
    }

    VkShaderModule mod = vk_hybrid_create_shader_module(ctx, tpl_src_search_spv, sizeof(tpl_src_search_spv));
    if (mod == VK_NULL_HANDLE) {
        vk_hybrid_tpl_destroy(ctx);
        return false;
    }

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType                       = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType                 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage                 = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module                = mod;
    cpci.stage.pName                 = "main";
    cpci.layout                      = st->pl;

    VkResult res = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, &st->pipe);
    vkDestroyShaderModule(ctx->device, mod, NULL);
    if (res != VK_SUCCESS) {
        vk_hybrid_tpl_destroy(ctx);
        return false;
    }

    if (!vk_hybrid_ensure_buffer(ctx, &st->buf_ref_y_bda, (VkDeviceSize)(VK_TPL_MAX_REFS + 1) * sizeof(uint64_t))) {
        vk_hybrid_tpl_destroy(ctx);
        return false;
    }

    st->descriptors_dirty = true;
    st->ready             = true;
    return true;
}

void vk_hybrid_tpl_destroy(VkHybridContext* ctx) {
    VkHybridTplState* st = &ctx->tpl;
    if (ctx->device != VK_NULL_HANDLE) {
        vk_hybrid_destroy_buffer(ctx, &st->buf_ref_y_bda);
        vk_hybrid_destroy_buffer(ctx, &st->buf_blocks);
        vk_hybrid_destroy_buffer(ctx, &st->buf_results);
        if (st->pipe) vkDestroyPipeline(ctx->device, st->pipe, NULL);
        if (st->pl) vkDestroyPipelineLayout(ctx->device, st->pl, NULL);
        if (st->desc_pool) vkDestroyDescriptorPool(ctx->device, st->desc_pool, NULL);
        if (st->dsl) vkDestroyDescriptorSetLayout(ctx->device, st->dsl, NULL);
    }
    memset(st, 0, sizeof(*st));
}

static void tpl_update_descriptors(VkHybridContext* ctx) {
    VkHybridTplState* st = &ctx->tpl;
    VkDescriptorBufferInfo bi[3] = {
        {st->buf_ref_y_bda.buf, 0, VK_WHOLE_SIZE},
        {st->buf_blocks.buf, 0, VK_WHOLE_SIZE},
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

bool vk_hybrid_tpl_src_search_frame(VkHybridContext* ctx, const VkHybridTplParams* p) {
    if (!ctx || !p || p->num_blocks == 0 || p->num_refs > VK_TPL_MAX_REFS) {
        return false;
    }
    if ((p->src.y_stride & 3) != 0 || (p->src.border & 3) != 0 || p->src.border < 1) {
        return false;
    }

    int32_t ref_stride = p->src.y_stride;
    int32_t ref_pad    = p->src.border;
    int32_t ref_max_w  = p->max_width;
    int32_t ref_max_h  = p->max_height;
    bool    have_ref   = false;
    for (uint32_t r = 0; r < VK_TPL_MAX_REFS; r++) {
        if (!p->refs[r].y) continue;
        if ((p->refs[r].y_stride & 3) != 0 || p->refs[r].border < 48) {
            return false;
        }
        if (!have_ref) {
            ref_stride = p->refs[r].y_stride;
            ref_pad    = p->refs[r].border;
            ref_max_w  = p->refs[r].max_width;
            ref_max_h  = p->refs[r].max_height;
            have_ref   = true;
        } else if (p->refs[r].y_stride != ref_stride || p->refs[r].border != ref_pad ||
                   p->refs[r].max_width != ref_max_w || p->refs[r].max_height != ref_max_h) {
            return false;
        }
    }

    pthread_mutex_lock(&ctx->lock);

    VkHybridTplState* st = &ctx->tpl;
    if (!st->ready && !vk_hybrid_tpl_init(ctx)) {
        pthread_mutex_unlock(&ctx->lock);
        return false;
    }

    if (p->num_blocks > st->cap_blocks) {
        uint32_t cap = p->num_blocks + 512u;
        if (!vk_hybrid_ensure_buffer(ctx, &st->buf_blocks, (VkDeviceSize)cap * sizeof(TplGpuBlock)) ||
            !vk_hybrid_ensure_buffer(ctx, &st->buf_results, (VkDeviceSize)cap * sizeof(TplGpuResult))) {
            pthread_mutex_unlock(&ctx->lock);
            return false;
        }
        st->cap_blocks        = cap;
        st->descriptors_dirty = true;
    }
    if (st->descriptors_dirty) {
        tpl_update_descriptors(ctx);
    }

    double t0 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    // 1. Resolve zero-copy BDAs using shared import LRU cache
    bool      pinned[VK_HOST_IMPORT_SLOTS] = {false};
    uint64_t* y_bdas                       = (uint64_t*)st->buf_ref_y_bda.mapped;
    const uint32_t src_slot                = VK_TPL_MAX_REFS;

    const uint8_t* src_orig = p->src.y - (ptrdiff_t)p->src.border * (ptrdiff_t)p->src.y_stride - p->src.border;
    if (!vk_hybrid_resolve_host_bda(ctx, p->src.y_alloc_raw, p->src.y_alloc_sz, src_orig,
                                    pinned, &y_bdas[src_slot], NULL)) {
        pthread_mutex_unlock(&ctx->lock);
        return false;
    }
    for (uint32_t r = 0; r < VK_TPL_MAX_REFS; r++) {
        if (!p->refs[r].y) {
            y_bdas[r] = 0;
            continue;
        }
        const uint8_t* r_orig = p->refs[r].y - (ptrdiff_t)ref_pad * (ptrdiff_t)ref_stride - ref_pad;
        if (!vk_hybrid_resolve_host_bda(ctx, p->refs[r].y_alloc_raw, p->refs[r].y_alloc_sz, r_orig,
                                        pinned, &y_bdas[r], NULL)) {
            pthread_mutex_unlock(&ctx->lock);
            return false;
        }
    }

    // 2. Pack compact block descriptors
    TplGpuBlock* dst_b = (TplGpuBlock*)st->buf_blocks.mapped;
    for (uint32_t i = 0; i < p->num_blocks; i++) {
        const VkHybridTplBlock* sb = &p->blocks[i];
        dst_b[i].org_xy    = ((uint32_t)sb->org_x) | (((uint32_t)sb->org_y) << 16u);
        dst_b[i].num_cands = sb->num_cands;
        dst_b[i].stats_idx = sb->stats_idx;
        dst_b[i].pad       = 0;
        for (uint32_t c = 0; c < sb->num_cands; c++) {
            dst_b[i].cands[c * 2u + 0u] = ((uint32_t)sb->cands[c].ref_slot) | (((uint32_t)sb->cands[c].rf_idx) << 8u);
            dst_b[i].cands[c * 2u + 1u] = pack_mv_i16(sb->cands[c].mv_x_fp, sb->cands[c].mv_y_fp);
        }
    }

    double t1 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    // 3. Submit 1 compute dispatch
    vkResetCommandBuffer(ctx->cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi = {0};
    cbbi.sType                    = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags                    = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(ctx->cmd_buf, &cbbi) != VK_SUCCESS) {
        pthread_mutex_unlock(&ctx->lock);
        return false;
    }

    if (ctx->query_pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(ctx->cmd_buf, ctx->query_pool, 0, 2);
        vkCmdWriteTimestamp(ctx->cmd_buf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->query_pool, 0);
    }

    TplPC pc = {0};
    pc.num_blocks         = p->num_blocks;
    pc.src_slot           = src_slot;
    pc.width              = p->width;
    pc.height             = p->height;
    pc.ref_max_width      = ref_max_w;
    pc.ref_max_height     = ref_max_h;
    pc.src_stride         = p->src.y_stride;
    pc.ref_stride         = ref_stride;
    pc.src_pad            = p->src.border;
    pc.ref_pad            = ref_pad;
    pc.disable_intra_pred = p->disable_intra_pred;
    pc.round_dc           = p->round_fp[0];
    pc.round_ac           = p->round_fp[1];
    pc.quant_dc           = p->quant_fp[0];
    pc.quant_ac           = p->quant_fp[1];
    pc.dequant_dc         = p->dequant[0];
    pc.dequant_ac         = p->dequant[1];

    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl, 0, 1, &st->ds, 0, NULL);
    vkCmdPushConstants(ctx->cmd_buf, st->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(ctx->cmd_buf, p->num_blocks, 1, 1);

    if (ctx->query_pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(ctx->cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx->query_pool, 1);
    }

    if (vkEndCommandBuffer(ctx->cmd_buf) != VK_SUCCESS) {
        pthread_mutex_unlock(&ctx->lock);
        return false;
    }

    vkResetFences(ctx->device, 1, &ctx->fence);
    VkSubmitInfo si       = {0};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &ctx->cmd_buf;
    if (vkQueueSubmit(ctx->queue, 1, &si, ctx->fence) != VK_SUCCESS) {
        pthread_mutex_unlock(&ctx->lock);
        return false;
    }
    if (vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        pthread_mutex_unlock(&ctx->lock);
        return false;
    }

    double t2 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    if (ctx->enable_stats && ctx->query_pool != VK_NULL_HANDLE) {
        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(ctx->device, ctx->query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            ctx->stats.tpl_gpu_ms += (double)(ts[1] - ts[0]) * ctx->timestamp_period_ns * 1e-6;
        }
    }

    const TplGpuResult* src_r = (const TplGpuResult*)st->buf_results.mapped;
    for (uint32_t i = 0; i < p->num_blocks; i++) {
        p->out_results[i].srcrf_dist  = src_r[i].srcrf_dist;
        p->out_results[i].mv_x        = (int16_t)(src_r[i].mv_xy & 0xFFFFu);
        p->out_results[i].mv_y        = (int16_t)(src_r[i].mv_xy >> 16u);
        p->out_results[i].best_rf_idx = src_r[i].best_rf_idx;
        p->out_results[i].best_mode   = (uint8_t)src_r[i].best_mode;
    }

    double t3 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;
    if (ctx->enable_stats) {
        ctx->stats.tpl_dispatches++;
        ctx->stats.tpl_blocks      += (uint64_t)p->num_blocks;
        ctx->stats.tpl_upload_ms   += (t1 - t0);
        ctx->stats.tpl_wait_ms     += (t2 - t1);
        ctx->stats.tpl_readback_ms += (t3 - t2);
    }

    pthread_mutex_unlock(&ctx->lock);
    return true;
}
