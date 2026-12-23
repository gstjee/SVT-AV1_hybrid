/*
 * Vulkan Compute Hybrid Offload — Bit-Exact 8-bit MCTF (Temporal Filtering)
 *
 * Offloads TF_SUBMC (64/32 bilinear + 16 8-tap regular) + MULTITAP_SHARP final MC
 * + planewise integer temporal filter + OD_DIVU normalization in 1 command buffer
 * per altref frame, with an LRU unified-memory frame cache (0x000f).
 */
#include "vk_hybrid_internal.h"
#include "mctf_subpel_spv.h"
#include "mctf_subpel16_spv.h"
#include "mctf_sharp_err32_spv.h"
#include "mctf_mc_filt_spv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VK_MCTF_PAD_Y 72
#define VK_MCTF_PAD_C 36
#define VK_MCTF_EXTRA_ROW_BYTES 8
#define VK_MCTF_EXTRA_ROWS 4
#define VK_MCTF_TASK_INTS 24
#define VK_MCTF_RESULT_UINTS 44

typedef struct MctfSubpelPC {
    uint32_t num_tasks;
    uint32_t src_slot;
    int32_t  width;
    int32_t  height;
    int32_t  mi_cols_px;
    int32_t  mi_rows_px;
    int32_t  slot_y_stride;
    int32_t  slot_y_height;
    int32_t  pad_y;
    int32_t  blk_cols;
    uint32_t pred_err_32_th;
    uint32_t early_exit_th;
    uint32_t half_pel_mode;
    uint32_t quarter_pel_mode;
} MctfSubpelPC;

typedef struct MctfFiltPC {
    uint32_t num_sbs;
    uint32_t src_slot;
    int32_t  mi_cols_px;
    int32_t  mi_rows_px;
    int32_t  slot_y_stride;
    int32_t  slot_y_height;
    int32_t  slot_c_stride;
    int32_t  slot_c_height;
    int32_t  pad_y;
    int32_t  pad_c;
    int32_t  blk_cols;
    int32_t  out_y_stride;
    int32_t  out_c_stride;
    uint32_t tf_mv_dist_th;
    uint32_t decay_y;
    uint32_t decay_u;
    uint32_t decay_v;
    uint32_t tf_chroma;
} MctfFiltPC;

typedef struct MctfLuts {
    int32_t  k_reg[16][8];
    int32_t  k_sharp[16][8];
    int32_t  k_reg_pk[16][2];
    int32_t  k_sharp_pk[16][2];
    uint32_t expf_tab[132];
    uint32_t sqrt_tab[16];
} MctfLuts;

static inline int32_t pack4_i8(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint32_t ua = (uint32_t)(uint8_t)a;
    uint32_t ub = (uint32_t)(uint8_t)b;
    uint32_t uc = (uint32_t)(uint8_t)c;
    uint32_t ud = (uint32_t)(uint8_t)d;
    return (int32_t)(ua | (ub << 8u) | (uc << 16u) | (ud << 24u));
}

static const MctfLuts g_mctf_luts = {
    .k_reg = {
        { 0,  0,   0, 128,   0,   0,  0,  0},
        { 0,  2,  -6, 126,   8,  -2,  0,  0},
        { 0,  2, -10, 122,  18,  -4,  0,  0},
        { 0,  2, -12, 116,  28,  -8,  2,  0},
        { 0,  2, -14, 110,  38, -10,  2,  0},
        { 0,  2, -14, 102,  48, -12,  2,  0},
        { 0,  2, -16,  94,  58, -12,  2,  0},
        { 0,  2, -14,  84,  66, -12,  2,  0},
        { 0,  2, -14,  76,  76, -14,  2,  0},
        { 0,  2, -12,  66,  84, -14,  2,  0},
        { 0,  2, -12,  58,  94, -16,  2,  0},
        { 0,  2, -12,  48, 102, -14,  2,  0},
        { 0,  2, -10,  38, 110, -14,  2,  0},
        { 0,  2,  -8,  28, 116, -12,  2,  0},
        { 0,  0,  -4,  18, 122, -10,  2,  0},
        { 0,  0,  -2,   8, 126,  -6,  2,  0},
    },
    .k_sharp = {
        { 0,  0,   0, 128,   0,   0,  0,  0},
        {-2,  2,  -6, 126,   8,  -2,  2,  0},
        {-2,  6, -12, 124,  16,  -6,  4, -2},
        {-2,  8, -18, 120,  26, -10,  6, -2},
        {-4, 10, -22, 116,  38, -14,  6, -2},
        {-4, 10, -22, 108,  48, -18,  8, -2},
        {-4, 10, -24, 100,  60, -20,  8, -2},
        {-4, 10, -24,  90,  70, -22, 10, -2},
        {-4, 12, -24,  80,  80, -24, 12, -4},
        {-2, 10, -22,  70,  90, -24, 10, -4},
        {-2,  8, -20,  60, 100, -24, 10, -4},
        {-2,  8, -18,  48, 108, -22, 10, -4},
        {-2,  6, -14,  38, 116, -22, 10, -4},
        {-2,  6, -10,  26, 120, -18,  8, -2},
        {-2,  4,  -6,  16, 124, -12,  6, -2},
        { 0,  2,  -2,   8, 126,  -6,  2, -2},
    },
    .expf_tab = {
        65536u, 61565u, 57835u, 54331u, 51039u, 47947u, 45042u, 42313u, 39749u, 37341u, 35078u, 32953u, 30957u,
        29081u, 27319u, 25664u, 24109u, 22648u, 21276u, 19987u, 18776u, 17638u, 16570u, 15566u, 14623u, 13737u,
        12904u, 12122u, 11388u, 10698u, 10050u, 9441u,  8869u,  8331u,  7827u,  7352u,  6907u,  6488u,  6095u,
        5726u,  5379u,  5053u,  4747u,  4459u,  4189u,  3935u,  3697u,  3473u,  3262u,  3065u,  2879u,  2704u,
        2541u,  2387u,  2242u,  2106u,  1979u,  1859u,  1746u,  1640u,  1541u,  1447u,  1360u,  1277u,  1200u,
        1127u,  1059u,  995u,   934u,   878u,   824u,   774u,   728u,   683u,   642u,   603u,   566u,   532u,
        500u,   470u,   441u,   414u,   389u,   366u,   343u,   323u,   303u,   285u,   267u,   251u,   236u,
        222u,   208u,   195u,   184u,   172u,   162u,   152u,   143u,   134u,   126u,   118u,   111u,   104u,
        98u,    92u,    86u,    81u,    76u,    72u,    67u,    63u,    59u,    56u,    52u,    49u,    46u,
        43u,    41u,    38u,    36u,    34u,    31u,    30u,    28u,    26u,    24u,    23u,    21u,    0u, 0u, 0u,
    },
    .sqrt_tab = {
        0u, 65536u, 92681u, 113511u, 131072u, 146542u, 160529u, 173391u,
        185363u, 196608u, 207243u, 217358u, 227023u, 236293u, 245213u, 253819u,
    },
};

static bool create_ubo_luts(VkHybridContext* ctx, VkHybridBuffer* b) {
    VkBufferCreateInfo bi = {0};
    bi.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size        = sizeof(MctfLuts);
    bi.usage       = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bi, NULL, &b->buf) != VK_SUCCESS) return false;

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, b->buf, &req);
    uint32_t mem_idx = UINT32_MAX;
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount; i++) {
        if (!(req.memoryTypeBits & (1u << i))) continue;
        VkMemoryPropertyFlags fl = ctx->mem_props.memoryTypes[i].propertyFlags;
        if ((fl & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            mem_idx = i;
            if (fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) break;
        }
    }
    if (mem_idx == UINT32_MAX) return false;
    VkMemoryAllocateInfo ai = {0};
    ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize  = req.size;
    ai.memoryTypeIndex = mem_idx;
    if (vkAllocateMemory(ctx->device, &ai, NULL, &b->mem) != VK_SUCCESS) return false;
    if (vkBindBufferMemory(ctx->device, b->buf, b->mem, 0) != VK_SUCCESS) return false;
    if (vkMapMemory(ctx->device, b->mem, 0, sizeof(MctfLuts), 0, &b->mapped) != VK_SUCCESS) return false;
    MctfLuts luts_copy = g_mctf_luts;
    for (int p = 0; p < 16; p++) {
        luts_copy.k_reg_pk[p][0]   = pack4_i8(g_mctf_luts.k_reg[p][0], g_mctf_luts.k_reg[p][1], g_mctf_luts.k_reg[p][2], g_mctf_luts.k_reg[p][3]);
        luts_copy.k_reg_pk[p][1]   = pack4_i8(g_mctf_luts.k_reg[p][4], g_mctf_luts.k_reg[p][5], g_mctf_luts.k_reg[p][6], g_mctf_luts.k_reg[p][7]);
        luts_copy.k_sharp_pk[p][0] = pack4_i8(g_mctf_luts.k_sharp[p][0], g_mctf_luts.k_sharp[p][1], g_mctf_luts.k_sharp[p][2], g_mctf_luts.k_sharp[p][3]);
        luts_copy.k_sharp_pk[p][1] = pack4_i8(g_mctf_luts.k_sharp[p][4], g_mctf_luts.k_sharp[p][5], g_mctf_luts.k_sharp[p][6], g_mctf_luts.k_sharp[p][7]);
    }
    memcpy(b->mapped, &luts_copy, sizeof(MctfLuts));
    b->size = sizeof(MctfLuts);
    return true;
}

static inline int32_t align4(int32_t v) { return (v + 3) & ~3; }

static inline uint32_t pack_mv_i16(int16_t mx, int16_t my) {
    return ((uint32_t)(uint16_t)mx) | (((uint32_t)(uint16_t)my) << 16u);
}

static bool create_compute_pipeline(VkDevice dev, VkDescriptorSetLayout dsl, uint32_t pc_size,
                                    const uint32_t* spv, size_t spv_bytes,
                                    VkPipelineLayout* out_pl, VkPipeline* out_pipe) {
    VkPushConstantRange pcr = {0};
    pcr.stageFlags          = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset              = 0;
    pcr.size                = pc_size;

    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType                      = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount             = 1;
    plci.pSetLayouts                = &dsl;
    plci.pushConstantRangeCount     = 1;
    plci.pPushConstantRanges        = &pcr;
    if (vkCreatePipelineLayout(dev, &plci, NULL, out_pl) != VK_SUCCESS) {
        return false;
    }

    VkShaderModuleCreateInfo smci = {0};
    smci.sType                    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize                 = spv_bytes;
    smci.pCode                    = spv;
    VkShaderModule mod            = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smci, NULL, &mod) != VK_SUCCESS) {
        return false;
    }

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType                       = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType                 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage                 = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module                = mod;
    cpci.stage.pName                 = "main";
    cpci.layout                      = *out_pl;

    VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, out_pipe);
    vkDestroyShaderModule(dev, mod, NULL);
    return res == VK_SUCCESS;
}

bool vk_hybrid_mctf_init(VkHybridContext* ctx) {
    VkHybridMctfState* st = &ctx->mctf;
    if (st->ready) {
        return true;
    }

    if (!ctx->has_ext_mem_host || !ctx->has_bda) {
        return false;
    }

    // Subpel: 3 storage buffers + 1 uniform LUT buffer
    VkDescriptorSetLayoutBinding b_sub[4];
    memset(b_sub, 0, sizeof(b_sub));
    for (uint32_t i = 0; i < 4; i++) {
        b_sub[i].binding         = i;
        b_sub[i].descriptorType  = (i == 3) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b_sub[i].descriptorCount = 1;
        b_sub[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl_sub_ci = {0};
    dsl_sub_ci.sType                           = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_sub_ci.bindingCount                    = 4;
    dsl_sub_ci.pBindings                       = b_sub;
    if (vkCreateDescriptorSetLayout(ctx->device, &dsl_sub_ci, NULL, &st->dsl_subpel) != VK_SUCCESS) {
        return false;
    }

    // MC+Filt: 9 storage buffers + 1 uniform LUT buffer
    VkDescriptorSetLayoutBinding b_filt[10];
    memset(b_filt, 0, sizeof(b_filt));
    for (uint32_t i = 0; i < 10; i++) {
        b_filt[i].binding         = i;
        b_filt[i].descriptorType  = (i == 9) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b_filt[i].descriptorCount = 1;
        b_filt[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl_filt_ci = {0};
    dsl_filt_ci.sType                           = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_filt_ci.bindingCount                    = 10;
    dsl_filt_ci.pBindings                       = b_filt;
    if (vkCreateDescriptorSetLayout(ctx->device, &dsl_filt_ci, NULL, &st->dsl_filt) != VK_SUCCESS) {
        vk_hybrid_mctf_destroy(ctx);
        return false;
    }

    VkDescriptorPoolSize pool_sz[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
    };
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 2;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes    = pool_sz;
    if (vkCreateDescriptorPool(ctx->device, &dpci, NULL, &st->desc_pool) != VK_SUCCESS) {
        vk_hybrid_mctf_destroy(ctx);
        return false;
    }

    VkDescriptorSetLayout layouts[2] = {st->dsl_subpel, st->dsl_filt};
    VkDescriptorSet       sets[2]    = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = st->desc_pool;
    dsai.descriptorSetCount = 2;
    dsai.pSetLayouts        = layouts;
    if (vkAllocateDescriptorSets(ctx->device, &dsai, sets) != VK_SUCCESS) {
        vk_hybrid_mctf_destroy(ctx);
        return false;
    }
    st->ds_subpel = sets[0];
    st->ds_filt   = sets[1];

    if (!create_ubo_luts(ctx, &st->buf_luts) ||
        !vk_hybrid_ensure_buffer(ctx, &st->buf_ref_y_bda, (VkDeviceSize)VK_MCTF_CACHE_SLOTS * sizeof(uint64_t)) ||
        !vk_hybrid_ensure_buffer(ctx, &st->buf_ref_u_bda, (VkDeviceSize)VK_MCTF_CACHE_SLOTS * sizeof(uint64_t)) ||
        !vk_hybrid_ensure_buffer(ctx, &st->buf_ref_v_bda, (VkDeviceSize)VK_MCTF_CACHE_SLOTS * sizeof(uint64_t)) ||
        !create_compute_pipeline(ctx->device, st->dsl_subpel, sizeof(MctfSubpelPC),
                                 mctf_subpel_spv, sizeof(mctf_subpel_spv),
                                 &st->pl_subpel, &st->pipe_subpel) ||
        !create_compute_pipeline(ctx->device, st->dsl_subpel, sizeof(MctfSubpelPC),
                                 mctf_subpel16_spv, sizeof(mctf_subpel16_spv),
                                 &st->pl_subpel, &st->pipe_subpel16) ||
        !create_compute_pipeline(ctx->device, st->dsl_subpel, sizeof(MctfSubpelPC),
                                 mctf_sharp_err32_spv, sizeof(mctf_sharp_err32_spv),
                                 &st->pl_subpel, &st->pipe_sharp_err32) ||
        !create_compute_pipeline(ctx->device, st->dsl_filt, sizeof(MctfFiltPC),
                                 mctf_mc_filt_spv, sizeof(mctf_mc_filt_spv),
                                 &st->pl_filt, &st->pipe_filt)) {
        vk_hybrid_mctf_destroy(ctx);
        return false;
    }

    if (!vk_hybrid_sync_init(ctx, &st->sync, 3)) {
        vk_hybrid_mctf_destroy(ctx);
        return false;
    }
    st->descriptors_dirty = true;
    st->ready             = true;
    return true;
}

void vk_hybrid_mctf_destroy(VkHybridContext* ctx) {
    VkHybridMctfState* st = &ctx->mctf;
    if (st->has_pending) {
        vk_hybrid_mctf_finish_async(ctx);
    }
    if (ctx->device != VK_NULL_HANDLE) {
        vk_hybrid_sync_destroy(ctx, &st->sync);
        vk_hybrid_destroy_buffer(ctx, &st->buf_ref_y_bda);
        vk_hybrid_destroy_buffer(ctx, &st->buf_ref_u_bda);
        vk_hybrid_destroy_buffer(ctx, &st->buf_ref_v_bda);
        vk_hybrid_destroy_buffer(ctx, &st->buf_luts);
        vk_hybrid_destroy_buffer(ctx, &st->buf_tasks);
        vk_hybrid_destroy_buffer(ctx, &st->buf_results);
        vk_hybrid_destroy_buffer(ctx, &st->buf_sb_ranges);
        vk_hybrid_destroy_buffer(ctx, &st->buf_out_y);
        vk_hybrid_destroy_buffer(ctx, &st->buf_out_u);
        vk_hybrid_destroy_buffer(ctx, &st->buf_out_v);
        if (st->pipe_subpel) vkDestroyPipeline(ctx->device, st->pipe_subpel, NULL);
        if (st->pipe_subpel16) vkDestroyPipeline(ctx->device, st->pipe_subpel16, NULL);
        if (st->pipe_sharp_err32) vkDestroyPipeline(ctx->device, st->pipe_sharp_err32, NULL);
        if (st->pipe_filt) vkDestroyPipeline(ctx->device, st->pipe_filt, NULL);
        if (st->pl_subpel) vkDestroyPipelineLayout(ctx->device, st->pl_subpel, NULL);
        if (st->pl_filt) vkDestroyPipelineLayout(ctx->device, st->pl_filt, NULL);
        if (st->desc_pool) vkDestroyDescriptorPool(ctx->device, st->desc_pool, NULL);
        if (st->dsl_subpel) vkDestroyDescriptorSetLayout(ctx->device, st->dsl_subpel, NULL);
        if (st->dsl_filt) vkDestroyDescriptorSetLayout(ctx->device, st->dsl_filt, NULL);
    }
    st->ready = false;
    st->descriptors_dirty = true;
}

static bool resolve_frame_bda(VkHybridContext* ctx, const VkHybridMctfFrame* f, bool need_chroma,
                              bool* pinned, uint64_t* out_y_bda, uint64_t* out_u_bda, uint64_t* out_v_bda) {
    if ((f->y_stride & 3) != 0 || (f->u_stride & 3) != 0 || (f->v_stride & 3) != 0 || f->u_stride != f->v_stride) {
        return false;
    }
    const uint8_t* y_orig = f->y - (ptrdiff_t)VK_MCTF_PAD_Y * (ptrdiff_t)f->y_stride - VK_MCTF_PAD_Y;
    const uint8_t* y_raw  = f->y_alloc_raw ? f->y_alloc_raw : f->alloc_raw;
    const size_t   y_sz   = f->y_alloc_raw ? f->y_alloc_sz : f->alloc_sz;
    bool hit = false;
    if (!vk_hybrid_resolve_host_bda(ctx, y_raw, y_sz, y_orig, pinned, out_y_bda, &hit)) {
        return false;
    }
    if (hit) ctx->stats.mctf_cache_hits++; else ctx->stats.mctf_cache_misses++;
    if (need_chroma) {
        const uint8_t* u_orig = f->u - (ptrdiff_t)VK_MCTF_PAD_C * (ptrdiff_t)f->u_stride - VK_MCTF_PAD_C;
        const uint8_t* v_orig = f->v - (ptrdiff_t)VK_MCTF_PAD_C * (ptrdiff_t)f->v_stride - VK_MCTF_PAD_C;
        if (!vk_hybrid_resolve_host_bda(ctx, f->alloc_raw, f->alloc_sz, u_orig, pinned, out_u_bda, &hit)) {
            return false;
        }
        if (hit) ctx->stats.mctf_cache_hits++; else ctx->stats.mctf_cache_misses++;
        if (!vk_hybrid_resolve_host_bda(ctx, f->alloc_raw, f->alloc_sz, v_orig, pinned, out_v_bda, &hit)) {
            return false;
        }
        if (hit) ctx->stats.mctf_cache_hits++; else ctx->stats.mctf_cache_misses++;
    } else {
        *out_u_bda = 0;
        *out_v_bda = 0;
    }
    return true;
}

static void update_descriptors(VkHybridContext* ctx) {
    VkHybridMctfState* st = &ctx->mctf;
    VkDescriptorBufferInfo bi_sub[4] = {
        {st->buf_ref_y_bda.buf, 0, VK_WHOLE_SIZE},
        {st->buf_tasks.buf, 0, VK_WHOLE_SIZE},
        {st->buf_results.buf, 0, VK_WHOLE_SIZE},
        {st->buf_luts.buf, 0, sizeof(MctfLuts)},
    };
    VkDescriptorBufferInfo bi_filt[10] = {
        {st->buf_ref_y_bda.buf, 0, VK_WHOLE_SIZE},
        {st->buf_ref_u_bda.buf, 0, VK_WHOLE_SIZE},
        {st->buf_ref_v_bda.buf, 0, VK_WHOLE_SIZE},
        {st->buf_tasks.buf, 0, VK_WHOLE_SIZE},
        {st->buf_results.buf, 0, VK_WHOLE_SIZE},
        {st->buf_sb_ranges.buf, 0, VK_WHOLE_SIZE},
        {st->buf_out_y.buf, 0, VK_WHOLE_SIZE},
        {st->buf_out_u.buf, 0, VK_WHOLE_SIZE},
        {st->buf_out_v.buf, 0, VK_WHOLE_SIZE},
        {st->buf_luts.buf, 0, sizeof(MctfLuts)},
    };
    VkWriteDescriptorSet writes[14];
    memset(writes, 0, sizeof(writes));
    for (uint32_t i = 0; i < 4; i++) {
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = st->ds_subpel;
        writes[i].dstBinding      = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType  = (i == 3) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo     = &bi_sub[i];
    }
    for (uint32_t i = 0; i < 10; i++) {
        writes[4 + i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[4 + i].dstSet          = st->ds_filt;
        writes[4 + i].dstBinding      = i;
        writes[4 + i].descriptorCount = 1;
        writes[4 + i].descriptorType  = (i == 9) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[4 + i].pBufferInfo     = &bi_filt[i];
    }
    vkUpdateDescriptorSets(ctx->device, 14, writes, 0, NULL);
    st->descriptors_dirty = false;
}

static bool mctf_finish_locked(VkHybridContext* ctx) {
    VkHybridMctfState* st = &ctx->mctf;
    if (!st->has_pending) {
        return true;
    }
    VkFence     fnc = st->sync.fence;
    VkQueryPool qp  = st->sync.query_pool;

    VkResult wr = vkWaitForFences(ctx->device, 1, &fnc, VK_TRUE, UINT64_MAX);
    if (wr != VK_SUCCESS) {
        st->has_pending = false;
        return false;
    }

    double t2 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    if (ctx->enable_stats && qp != VK_NULL_HANDLE) {
        uint64_t ts[3] = {0, 0, 0};
        if (vkGetQueryPoolResults(ctx->device, qp, 0, 3, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            double pns = ctx->timestamp_period_ns;
            ctx->stats.mctf_subpel_gpu_ms += (double)(ts[1] - ts[0]) * pns * 1e-6;
            ctx->stats.mctf_filt_gpu_ms   += (double)(ts[2] - ts[1]) * pns * 1e-6;
            ctx->stats.mctf_gpu_ms        += (double)(ts[2] - ts[0]) * pns * 1e-6;
        }
    }

    // Copy filtered pixels back to centre_pcs->enhanced_unscaled_pic
    const uint8_t* src_out_y = (const uint8_t*)st->buf_out_y.mapped;
    for (int32_t r = 0; r < st->pending_out_y_h; r++) {
        memcpy(st->pending_dst_y + (size_t)r * (size_t)st->pending_dst_y_stride,
               src_out_y + (size_t)r * (size_t)st->pending_out_y_stride,
               (size_t)st->pending_out_y_w);
    }
    if (st->pending_tf_chroma) {
        const uint8_t* src_out_u = (const uint8_t*)st->buf_out_u.mapped;
        const uint8_t* src_out_v = (const uint8_t*)st->buf_out_v.mapped;
        for (int32_t r = 0; r < st->pending_out_c_h; r++) {
            memcpy(st->pending_dst_u + (size_t)r * (size_t)st->pending_dst_u_stride,
                   src_out_u + (size_t)r * (size_t)st->pending_out_c_stride,
                   (size_t)st->pending_out_c_w);
            memcpy(st->pending_dst_v + (size_t)r * (size_t)st->pending_dst_v_stride,
                   src_out_v + (size_t)r * (size_t)st->pending_out_c_stride,
                   (size_t)st->pending_out_c_w);
        }
    }

    double t3 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;
    if (ctx->enable_stats) {
        ctx->stats.mctf_dispatches++;
        ctx->stats.mctf_tasks       += (uint64_t)st->pending_num_tasks;
        ctx->stats.mctf_wait_ms     += (t2 - st->pending_t_submit);
        ctx->stats.mctf_readback_ms += (t3 - t2);
    }
    st->has_pending = false;
    return true;
}

bool vk_hybrid_mctf_finish_async(VkHybridContext* ctx) {
    if (!ctx) return false;
    VkHybridMctfState* st = &ctx->mctf;
    pthread_mutex_lock(&st->sync.lock);
    bool ok = mctf_finish_locked(ctx);
    pthread_mutex_unlock(&st->sync.lock);
    return ok;
}

bool vk_hybrid_mctf_submit_async(VkHybridContext* ctx, const VkHybridMctfParams* p) {
    if (!ctx || !p || p->num_refs < 0 || p->num_refs >= VK_MCTF_CACHE_SLOTS) {
        return false;
    }
    if (p->src.border < VK_MCTF_PAD_Y) {
        return false;
    }
    const int32_t stride_y = p->src.y_stride;
    const int32_t stride_c = p->src.u_stride;
    const bool    need_c   = (p->tf_chroma != 0u);
    if ((stride_y & 3) != 0 || (stride_c & 3) != 0 || p->src.u_stride != p->src.v_stride) {
        return false;
    }
    for (int32_t i = 0; i < p->num_refs; i++) {
        if (p->refs[i].border < VK_MCTF_PAD_Y || p->refs[i].y_stride != stride_y ||
            p->refs[i].u_stride != stride_c || p->refs[i].v_stride != stride_c) {
            return false;
        }
    }
    if (p->num_tasks == 0) {
        // Every ref was skipped; filtered pixels equal source pixels verbatim.
        return true;
    }

    VkHybridMctfState* st = &ctx->mctf;
    pthread_mutex_lock(&st->sync.lock);
    if (!st->ready && !vk_hybrid_mctf_init(ctx)) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }
    if (st->has_pending && !mctf_finish_locked(ctx)) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }

    const int32_t num_sbs      = p->blk_cols * p->blk_rows;
    const int32_t out_y_w      = p->blk_cols * 64;
    const int32_t out_y_h      = p->blk_rows * 64;
    const int32_t out_c_w      = p->blk_cols * 32;
    const int32_t out_c_h      = p->blk_rows * 32;
    const int32_t out_y_stride = align4(out_y_w);
    const int32_t out_c_stride = align4(out_c_w);
    const int32_t out_y_bytes  = out_y_stride * out_y_h;
    const int32_t out_c_bytes  = out_c_stride * out_c_h;

    if (p->num_tasks > st->cap_tasks) {
        int32_t cap = p->num_tasks + 1024;
        if (!vk_hybrid_ensure_buffer(ctx, &st->buf_tasks, (VkDeviceSize)cap * VK_MCTF_TASK_INTS * sizeof(int32_t)) ||
            !vk_hybrid_ensure_buffer(ctx, &st->buf_results, (VkDeviceSize)cap * VK_MCTF_RESULT_UINTS * sizeof(uint32_t))) {
            pthread_mutex_unlock(&st->sync.lock);
            return false;
        }
        st->cap_tasks         = cap;
        st->descriptors_dirty = true;
    }
    if (num_sbs > st->cap_sbs) {
        int32_t cap = num_sbs + 64;
        if (!vk_hybrid_ensure_buffer(ctx, &st->buf_sb_ranges, (VkDeviceSize)cap * 2 * sizeof(uint32_t))) {
            pthread_mutex_unlock(&st->sync.lock);
            return false;
        }
        st->cap_sbs           = cap;
        st->descriptors_dirty = true;
    }
    if (out_y_bytes > st->cap_out_y_bytes || out_c_bytes > st->cap_out_c_bytes) {
        if (!vk_hybrid_ensure_buffer(ctx, &st->buf_out_y, (VkDeviceSize)out_y_bytes) ||
            !vk_hybrid_ensure_buffer(ctx, &st->buf_out_u, (VkDeviceSize)out_c_bytes) ||
            !vk_hybrid_ensure_buffer(ctx, &st->buf_out_v, (VkDeviceSize)out_c_bytes)) {
            pthread_mutex_unlock(&st->sync.lock);
            return false;
        }
        st->cap_out_y_bytes   = out_y_bytes;
        st->cap_out_c_bytes   = out_c_bytes;
        st->descriptors_dirty = true;
    }
    if (st->descriptors_dirty) {
        update_descriptors(ctx);
    }

    double t0 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    // 1. Zero-copy import host picture buffers and fill tiny BDA pointer tables
    bool      pinned[VK_HOST_IMPORT_SLOTS] = {false};
    uint64_t* y_bdas                       = (uint64_t*)st->buf_ref_y_bda.mapped;
    uint64_t* u_bdas                       = (uint64_t*)st->buf_ref_u_bda.mapped;
    uint64_t* v_bdas                       = (uint64_t*)st->buf_ref_v_bda.mapped;
    const uint32_t src_slot                = (uint32_t)p->num_refs;

    if (!resolve_frame_bda(ctx, &p->src, need_c, pinned, &y_bdas[src_slot], &u_bdas[src_slot], &v_bdas[src_slot])) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }
    for (int32_t i = 0; i < p->num_refs; i++) {
        if (!resolve_frame_bda(ctx, &p->refs[i], need_c, pinned, &y_bdas[i], &u_bdas[i], &v_bdas[i])) {
            pthread_mutex_unlock(&st->sync.lock);
            return false;
        }
    }

    // 2. Pack tasks & sb_ranges
    int32_t* dst_tasks = (int32_t*)st->buf_tasks.mapped;
    for (int32_t i = 0; i < p->num_tasks; i++) {
        const VkHybridMctfRefTask* src_t = &p->tasks[i];
        int32_t* o = dst_tasks + (size_t)i * VK_MCTF_TASK_INTS;
        o[0] = src_t->sb_idx;
        o[1] = src_t->ref_idx;
        o[2] = (int32_t)pack_mv_i16(src_t->mv64[0], src_t->mv64[1]);
        for (int k = 0; k < 4; k++) {
            o[3 + k] = (int32_t)pack_mv_i16(src_t->mv32[k][0], src_t->mv32[k][1]);
        }
        for (int k = 0; k < 16; k++) {
            o[7 + k] = (int32_t)pack_mv_i16(src_t->mv16[k][0], src_t->mv16[k][1]);
        }
        o[23] = 0;
    }
    memcpy(st->buf_sb_ranges.mapped, p->sb_ranges, (size_t)num_sbs * 2 * sizeof(uint32_t));

    double t1 = ctx->enable_stats ? vk_hybrid_now_ms() : 0.0;

    // 3. Record & submit 1 command buffer (subpel -> barrier -> mc+filt+norm)
    VkCommandBuffer cmd = st->sync.cmd_buf;
    VkFence         fnc = st->sync.fence;
    VkQueryPool     qp  = st->sync.query_pool;

    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo cbbi = {0};
    cbbi.sType                    = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags                    = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &cbbi) != VK_SUCCESS) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }

    if (qp != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, qp, 0, 3);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }

    MctfSubpelPC pc_sub = {0};
    pc_sub.num_tasks        = (uint32_t)p->num_tasks;
    pc_sub.src_slot         = src_slot;
    pc_sub.width            = p->width;
    pc_sub.height           = p->height;
    pc_sub.mi_cols_px       = p->mi_cols_px;
    pc_sub.mi_rows_px       = p->mi_rows_px;
    pc_sub.slot_y_stride    = stride_y;
    pc_sub.slot_y_height    = p->height + 2 * VK_MCTF_PAD_Y;
    pc_sub.pad_y            = VK_MCTF_PAD_Y;
    pc_sub.blk_cols         = p->blk_cols;
    pc_sub.pred_err_32_th   = p->pred_err_32_th;
    pc_sub.early_exit_th    = p->early_exit_th;
    pc_sub.half_pel_mode    = p->half_pel_mode;
    pc_sub.quarter_pel_mode = p->quarter_pel_mode;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_subpel);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl_subpel, 0, 1, &st->ds_subpel, 0, NULL);
    vkCmdPushConstants(cmd, st->pl_subpel, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_sub), &pc_sub);
    vkCmdDispatch(cmd, (uint32_t)p->num_tasks, 1, 1);

    VkMemoryBarrier mb0 = {0};
    mb0.sType           = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb0.srcAccessMask   = VK_ACCESS_SHADER_WRITE_BIT;
    mb0.dstAccessMask   = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb0, 0, NULL, 0, NULL);

    // Pass 1b (16x16 8-tap, 1 WG per task x q32) and Pass 1c (64x64 sharp err32) operate on
    // strictly disjoint tasks (split_mask&1 == 0 vs != 0), so no barrier is needed between them.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_subpel16);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl_subpel, 0, 1, &st->ds_subpel, 0, NULL);
    vkCmdPushConstants(cmd, st->pl_subpel, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_sub), &pc_sub);
    vkCmdDispatch(cmd, (uint32_t)p->num_tasks, 4, 1);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_sharp_err32);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl_subpel, 0, 1, &st->ds_subpel, 0, NULL);
    vkCmdPushConstants(cmd, st->pl_subpel, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_sub), &pc_sub);
    vkCmdDispatch(cmd, (uint32_t)p->num_tasks, 1, 1);

    if (qp != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);
    }

    VkMemoryBarrier mb = {0};
    mb.sType           = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask   = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask   = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    MctfFiltPC pc_filt = {0};
    pc_filt.num_sbs       = (uint32_t)num_sbs;
    pc_filt.src_slot      = src_slot;
    pc_filt.mi_cols_px    = p->mi_cols_px;
    pc_filt.mi_rows_px    = p->mi_rows_px;
    pc_filt.slot_y_stride = stride_y;
    pc_filt.slot_y_height = p->height + 2 * VK_MCTF_PAD_Y;
    pc_filt.slot_c_stride = stride_c;
    pc_filt.slot_c_height = (p->height >> 1) + 2 * VK_MCTF_PAD_C;
    pc_filt.pad_y         = VK_MCTF_PAD_Y;
    pc_filt.pad_c         = VK_MCTF_PAD_C;
    pc_filt.blk_cols      = p->blk_cols;
    pc_filt.out_y_stride  = out_y_stride;
    pc_filt.out_c_stride  = out_c_stride;
    pc_filt.tf_mv_dist_th = p->tf_mv_dist_th;
    pc_filt.decay_y       = p->decay_fp16[0];
    pc_filt.decay_u       = p->decay_fp16[1];
    pc_filt.decay_v       = p->decay_fp16[2];
    pc_filt.tf_chroma     = p->tf_chroma;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_filt);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pl_filt, 0, 1, &st->ds_filt, 0, NULL);
    vkCmdPushConstants(cmd, st->pl_filt, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_filt), &pc_filt);
    vkCmdDispatch(cmd, (uint32_t)num_sbs * 16u, 1, 1);

    if (qp != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 2);
    }

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }

    vkResetFences(ctx->device, 1, &fnc);
    if (vk_hybrid_queue_submit(ctx, cmd, fnc) != VK_SUCCESS) {
        pthread_mutex_unlock(&st->sync.lock);
        return false;
    }

    st->has_pending          = true;
    st->pending_t_submit     = t1;
    st->pending_num_tasks    = p->num_tasks;
    st->pending_out_y_w      = out_y_w;
    st->pending_out_y_h      = out_y_h;
    st->pending_out_y_stride = out_y_stride;
    st->pending_out_c_w      = out_c_w;
    st->pending_out_c_h      = out_c_h;
    st->pending_out_c_stride = out_c_stride;
    st->pending_tf_chroma    = p->tf_chroma;
    st->pending_dst_y        = p->dst_y;
    st->pending_dst_y_stride = p->dst_y_stride;
    st->pending_dst_u        = p->dst_u;
    st->pending_dst_u_stride = p->dst_u_stride;
    st->pending_dst_v        = p->dst_v;
    st->pending_dst_v_stride = p->dst_v_stride;
    if (ctx->enable_stats) {
        ctx->stats.mctf_upload_ms += (t1 - t0);
    }

    pthread_mutex_unlock(&st->sync.lock);
    return true;
}

bool vk_hybrid_mctf_filter_frame(VkHybridContext* ctx, const VkHybridMctfParams* p) {
    if (!vk_hybrid_mctf_submit_async(ctx, p)) {
        return false;
    }
    return vk_hybrid_mctf_finish_async(ctx);
}
