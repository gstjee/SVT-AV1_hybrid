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

    uint64_t tpl_dispatches;
    uint64_t tpl_blocks;
    double   tpl_upload_ms;
    double   tpl_gpu_ms;
    double   tpl_wait_ms;
    double   tpl_readback_ms;

    uint64_t pa_dispatches;
    double   pa_upload_ms;
    double   pa_gpu_ms;
    double   pa_wait_ms;
    double   pa_readback_ms;

    uint64_t me_dispatches;
    uint64_t me_tasks;
    double   me_upload_ms;
    double   me_gpu_ms;
    double   me_wait_ms;
    double   me_readback_ms;
} VkHybridStats;

typedef struct VkHybridSync {
    bool            ready;
    pthread_mutex_t lock;
    VkCommandPool   cmd_pool;
    VkCommandBuffer cmd_buf;
    VkFence         fence;
    VkQueryPool     query_pool;
    uint32_t        query_count;
} VkHybridSync;

#define VK_MCTF_CACHE_SLOTS 32
#define VK_HOST_IMPORT_SLOTS 256

typedef struct VkHybridImportedBuf {
    bool           valid;
    const uint8_t* alloc_raw;
    size_t         alloc_sz;
    VkBuffer       buf;
    VkDeviceMemory mem;
    uint64_t       bda;
    uint64_t       last_use;
} VkHybridImportedBuf;

typedef struct VkHybridMctfState {
    bool                  ready;
    VkHybridSync          sync;
    VkDescriptorPool      desc_pool;
    VkDescriptorSetLayout dsl_subpel;
    VkPipelineLayout      pl_subpel;
    VkPipeline            pipe_subpel;
    VkPipeline            pipe_subpel16;
    VkPipeline            pipe_sharp_err32;
    VkDescriptorSet       ds_subpel;

    VkDescriptorSetLayout dsl_filt;
    VkPipelineLayout      pl_filt;
    VkPipeline            pipe_filt;
    VkDescriptorSet       ds_filt;

    // Tiny per-dispatch BDA tables (32 * uint64_t = 256 B each)
    VkHybridBuffer buf_ref_y_bda;
    VkHybridBuffer buf_ref_u_bda;
    VkHybridBuffer buf_ref_v_bda;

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

    // 1-frame-in-flight async state
    bool           has_pending;
    double         pending_t_submit;
    int32_t        pending_num_tasks;
    int32_t        pending_out_y_w;
    int32_t        pending_out_y_h;
    int32_t        pending_out_y_stride;
    int32_t        pending_out_c_w;
    int32_t        pending_out_c_h;
    int32_t        pending_out_c_stride;
    uint32_t       pending_tf_chroma;
    uint8_t*       pending_dst_y;
    int32_t        pending_dst_y_stride;
    uint8_t*       pending_dst_u;
    int32_t        pending_dst_u_stride;
    uint8_t*       pending_dst_v;
    int32_t        pending_dst_v_stride;
} VkHybridMctfState;

typedef struct VkHybridTplState {
    bool                  ready;
    VkHybridSync          sync;
    VkDescriptorPool      desc_pool;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      pl;
    VkPipeline            pipe;
    VkDescriptorSet       ds;

    VkHybridBuffer buf_ref_y_bda; // (VK_TPL_MAX_REFS + 1) * uint64_t
    VkHybridBuffer buf_blocks;
    VkHybridBuffer buf_results;
    uint32_t       cap_blocks;
    bool           descriptors_dirty;
} VkHybridTplState;

typedef struct VkHybridPaState {
    bool                  ready;
    VkHybridSync          sync;
    VkDescriptorPool      desc_pool;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      pl;
    VkPipeline            pipe_hsum;
    VkPipeline            pipe_vsum;
    VkDescriptorSet       ds;

    VkDescriptorSetLayout dsl_ds;
    VkPipelineLayout      pl_ds;
    VkPipeline            pipe_ds;
    VkDescriptorSet       ds_qtr;
    VkDescriptorSet       ds_six;
    VkDescriptorSet       ds_sea_fused;

    VkHybridBuffer buf_src_bda;
    VkHybridBuffer buf_qtr;
    VkHybridBuffer buf_six;
    VkHybridBuffer buf_hsum;
    VkHybridBuffer buf_sea;
    size_t         cap_bytes;
    size_t         cap_qtr_bytes;
    size_t         cap_six_bytes;
    bool           descriptors_dirty;
    bool           fused_desc_dirty;
} VkHybridPaState;

typedef struct VkHybridMeState {
    bool                  ready;
    VkHybridSync          sync;
    VkDescriptorPool      desc_pool;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      pl;
    VkPipeline            pipe;
    VkDescriptorSet       ds;

    VkHybridBuffer buf_ref_y_bda;
    VkHybridBuffer buf_tasks;
    VkHybridBuffer buf_results;
    uint32_t       cap_tasks;
    bool           descriptors_dirty;
} VkHybridMeState;

typedef struct VkHybridCdefState {
    bool                  ready;
    VkHybridSync          sync;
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
    pthread_mutex_t  queue_lock;
    pthread_mutex_t  import_lock;
    VkInstance       instance;
    VkPhysicalDevice phys_dev;
    VkDevice         device;
    uint32_t         queue_family;
    VkQueue          queue;
    double           timestamp_period_ns;
    bool             has_timestamps;
    bool             enable_stats;
    bool             has_int64;
    bool             has_int8_ssbo;
    bool             has_ext_mem_host;
    bool             has_bda;
    VkDeviceSize     ext_mem_host_align;
    PFN_vkGetMemoryHostPointerPropertiesEXT pfn_get_host_ptr_props;
    PFN_vkGetBufferDeviceAddress            pfn_get_buf_addr;
    char             device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];

    VkPhysicalDeviceMemoryProperties mem_props;
    // Shared zero-copy imported host buffer LRU cache (reused across MCTF + TPL + PA)
    VkHybridImportedBuf              imports[VK_HOST_IMPORT_SLOTS];
    uint64_t                         import_lru_clock;
    VkHybridCdefState                cdef;
    VkHybridMctfState                mctf;
    VkHybridTplState                 tpl;
    VkHybridPaState                  pa;
    VkHybridMeState                  me;
    VkHybridStats                    stats;
};

bool           vk_hybrid_sync_init(VkHybridContext* ctx, VkHybridSync* s, uint32_t query_count);
void           vk_hybrid_sync_destroy(VkHybridContext* ctx, VkHybridSync* s);
VkResult       vk_hybrid_queue_submit(VkHybridContext* ctx, VkCommandBuffer cmd, VkFence fence);
bool           vk_hybrid_ensure_buffer(VkHybridContext* ctx, VkHybridBuffer* b, VkDeviceSize needed);
void           vk_hybrid_destroy_buffer(VkHybridContext* ctx, VkHybridBuffer* b);
bool           vk_hybrid_import_host_buffer(VkHybridContext* ctx, const void* host_ptr, size_t size,
                                            VkBuffer* out_buf, VkDeviceMemory* out_mem, uint64_t* out_bda);
bool           vk_hybrid_resolve_host_bda(VkHybridContext* ctx, const uint8_t* alloc_raw, size_t alloc_sz,
                                          const uint8_t* ptr, bool* pinned, uint64_t* out_bda, bool* out_hit);
void           vk_hybrid_destroy_all_imports(VkHybridContext* ctx);
VkShaderModule vk_hybrid_create_shader_module(VkHybridContext* ctx, const uint32_t* code, size_t byte_size);
double         vk_hybrid_now_ms(void);

bool vk_hybrid_cdef_init(VkHybridContext* ctx);
void vk_hybrid_cdef_destroy(VkHybridContext* ctx);

bool vk_hybrid_mctf_init(VkHybridContext* ctx);
void vk_hybrid_mctf_destroy(VkHybridContext* ctx);

bool vk_hybrid_tpl_init(VkHybridContext* ctx);
void vk_hybrid_tpl_destroy(VkHybridContext* ctx);

bool vk_hybrid_pa_init(VkHybridContext* ctx);
void vk_hybrid_pa_destroy(VkHybridContext* ctx);

bool vk_hybrid_me_init(VkHybridContext* ctx);
void vk_hybrid_me_destroy(VkHybridContext* ctx);

#endif // VK_HYBRID_INTERNAL_H
