/*
 * Internal header shared between vk_hybrid_core.c and per-stage Vulkan offload modules.
 */
#ifndef VK_HYBRID_INTERNAL_H
#define VK_HYBRID_INTERNAL_H

#include "vk_hybrid.h"
#include <vulkan/vulkan.h>
#include <pthread.h>
#include <stddef.h>

typedef struct VkHybridBuffer {
    VkBuffer       buf;
    VkDeviceMemory mem;
    void*          mapped;
    VkDeviceSize   size;
} VkHybridBuffer;

typedef struct VkHybridStats {
    uint64_t cdef_dispatches;
    uint64_t cdef_active_fbs;
    double   cdef_upload_ms;
    double   cdef_dir_gpu_ms;
    double   cdef_mse_gpu_ms;
    double   cdef_gpu_ms;
    double   cdef_wait_ms;
    double   cdef_readback_ms;

    uint64_t mctf_dispatches;
    uint64_t mctf_tasks;
    uint64_t mctf_cache_hits;
    uint64_t mctf_cache_misses;
    double   mctf_upload_ms;
    double   mctf_subpel_gpu_ms;
    double   mctf_filt_gpu_ms;
    double   mctf_gpu_ms;
    double   mctf_wait_ms;
    double   mctf_readback_ms;
} VkHybridStats;

#define VK_MCTF_CACHE_SLOTS 32

typedef struct VkHybridMctfCacheSlot {
    bool     valid;
    uint64_t pic_num;
    uint64_t last_use;
} VkHybridMctfCacheSlot;

typedef struct VkHybridMctfState {
    bool                  ready;
    VkDescriptorPool      desc_pool;
    VkDescriptorSetLayout dsl_subpel;
    VkPipelineLayout      pl_subpel;
    VkPipeline            pipe_subpel;
    VkDescriptorSet       ds_subpel;

    VkDescriptorSetLayout dsl_filt;
    VkPipelineLayout      pl_filt;
    VkPipeline            pipe_filt;
    VkDescriptorSet       ds_filt;

    // Frame cache pool (all slots contiguous in unified memory)
    VkHybridBuffer buf_pool_y;
    VkHybridBuffer buf_pool_u;
    VkHybridBuffer buf_pool_v;
    int32_t        slot_mi_cols_px;
    int32_t        slot_mi_rows_px;
    int32_t        slot_y_stride;
    int32_t        slot_y_height;
    int32_t        slot_c_stride;
    int32_t        slot_c_height;
    VkHybridMctfCacheSlot cache[VK_MCTF_CACHE_SLOTS];
    uint64_t       lru_clock;

    // Per-dispatch buffers
    VkHybridBuffer buf_luts;
    VkHybridBuffer buf_tasks;
    VkHybridBuffer buf_results;
    VkHybridBuffer buf_sb_ranges;
    VkHybridBuffer buf_out_y;
    VkHybridBuffer buf_out_u;
    VkHybridBuffer buf_out_v;
    int32_t        cap_tasks;
    int32_t        cap_sbs;
    int32_t        cap_out_y_bytes;
    int32_t        cap_out_c_bytes;
    bool           descriptors_dirty;
} VkHybridMctfState;

typedef struct VkHybridCdefState {
    bool                  ready;
    VkDescriptorSetLayout dsl_dir;
    VkPipelineLayout      pl_dir;
    VkPipeline            pipe_dir;
    VkDescriptorSet       ds_dir;

    VkDescriptorSetLayout dsl_mse;
    VkPipelineLayout      pl_mse;
    VkPipeline            pipe_mse;
    VkDescriptorSet       ds_mse;

    VkDescriptorPool desc_pool;

    // Compact packed active-FB tiles (huge upload & cache-locality win vs full frame)
    VkHybridBuffer buf_y_tiles;   // 68*68 bytes per active FB
    VkHybridBuffer buf_y_ref;     // 64*64 bytes per active FB
    VkHybridBuffer buf_c_tiles;   // 36*36*2 bytes per active FB (U then V)
    VkHybridBuffer buf_c_ref;     // 32*32*2 bytes per active FB (U then V)
    VkHybridBuffer buf_mask;      // 64 bytes per active FB
    VkHybridBuffer buf_meta;      // 128 bytes fs tables + 2 bytes per active FB edge flags
    VkHybridBuffer buf_dir;       // 64 bytes per active FB
    VkHybridBuffer buf_var;       // 64 * sizeof(int32_t) per active FB
    VkHybridBuffer buf_mse_y;     // 64 * sizeof(uint64_t) per active FB
    VkHybridBuffer buf_mse_uv;    // 64 * sizeof(uint64_t) per active FB

    int32_t cap_active_fbs;
    bool    descriptors_dirty;
} VkHybridCdefState;

struct VkHybridContext {
    pthread_mutex_t  lock;
    VkInstance       instance;
    VkPhysicalDevice phys_dev;
    VkDevice         device;
    uint32_t         queue_family;
    VkQueue          queue;
    VkCommandPool    cmd_pool;
    VkCommandBuffer  cmd_buf;
    VkFence          fence;
    VkQueryPool      query_pool;
    double           timestamp_period_ns;
    bool             has_timestamps;
    bool             enable_stats;
    bool             has_int64;
    bool             has_int8_ssbo;
    char             device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];

    VkPhysicalDeviceMemoryProperties mem_props;
    VkHybridCdefState                cdef;
    VkHybridMctfState                mctf;
    VkHybridStats                    stats;
};

bool           vk_hybrid_ensure_buffer(VkHybridContext* ctx, VkHybridBuffer* b, VkDeviceSize needed);
void           vk_hybrid_destroy_buffer(VkHybridContext* ctx, VkHybridBuffer* b);
VkShaderModule vk_hybrid_create_shader_module(VkHybridContext* ctx, const uint32_t* code, size_t byte_size);
double         vk_hybrid_now_ms(void);

bool vk_hybrid_cdef_init(VkHybridContext* ctx);
void vk_hybrid_cdef_destroy(VkHybridContext* ctx);

bool vk_hybrid_mctf_init(VkHybridContext* ctx);
void vk_hybrid_mctf_destroy(VkHybridContext* ctx);

#endif // VK_HYBRID_INTERNAL_H
