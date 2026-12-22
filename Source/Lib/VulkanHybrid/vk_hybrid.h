/*
 * Vulkan Compute Hybrid Offload Runtime for SVT-AV1
 * Unified-memory zero-copy compute engine (Intel Iris Xe / Vulkan 1.2+)
 */
#ifndef VK_HYBRID_H
#define VK_HYBRID_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkHybridContext VkHybridContext;

typedef struct VkHybridCdefParams {
    const uint8_t* y_src;
    int32_t        y_sstride;
    const uint8_t* y_ref;
    int32_t        y_rstride;
    const uint8_t* u_src;
    int32_t        u_sstride;
    const uint8_t* u_ref;
    int32_t        u_rstride;
    const uint8_t* v_src;
    int32_t        v_sstride;
    const uint8_t* v_ref;
    int32_t        v_rstride;

    int32_t width;        // visible frame width
    int32_t height;       // visible frame height
    int32_t mi_cols_px;   // cm->mi_cols << 2 (aligned frame width for CDEF edge flags)
    int32_t mi_rows_px;   // cm->mi_rows << 2 (aligned frame height for CDEF edge flags)
    int32_t nvfb;
    int32_t nhfb;
    int32_t damping;      // base damping = 3 + (base_q_idx >> 6)
    int32_t coeff_shift;  // 0 for 8-bit
    int32_t sub_luma;     // MIN(subsampling_factor, 4)
    int32_t sub_chroma;   // MIN(subsampling_factor, 1)

    int32_t        first_pass_fs_num;
    int32_t        second_pass_fs_num;
    const uint8_t* first_pass_fs;
    const uint8_t* second_pass_fs;
    const int8_t*  first_pass_fs_uv;
    const int8_t*  second_pass_fs_uv;

    const uint8_t* skip_cdef_seg;     // [nvfb * nhfb]
    const uint8_t* fb_active_mask64;  // [nvfb * nhfb * 64], 1 if 8x8 block (by*8+bx) is active

    // Outputs
    uint64_t (*mse_y)[64];   // [nvfb * nhfb][64]
    uint64_t (*mse_uv)[64];  // [nvfb * nhfb][64]
    uint8_t*  out_dir;       // [nvfb * nhfb * 64] (compact 8x8 per fb)
    int32_t*  out_var;       // [nvfb * nhfb * 64] (compact 8x8 per fb)
} VkHybridCdefParams;

// Create/destroy runtime context (returns NULL gracefully if Vulkan unavailable).
VkHybridContext* vk_hybrid_create(bool enable_stats);
void             vk_hybrid_destroy(VkHybridContext* ctx);

// Execute fused bit-exact 8-bit CDEF strength search for an entire frame in 1 dispatch.
// Returns true on success, false if caller should fall back to CPU.
bool vk_hybrid_cdef_search_frame(VkHybridContext* ctx, const VkHybridCdefParams* p);

// ---------------- MCTF (Temporal Filtering) Offload ----------------

typedef struct VkHybridMctfFrame {
    uint64_t       pic_num;
    const uint8_t* y;
    int32_t        y_stride;
    const uint8_t* u;
    int32_t        u_stride;
    const uint8_t* v;
    int32_t        v_stride;
    int32_t        border;
} VkHybridMctfFrame;

typedef struct VkHybridMctfRefTask {
    int32_t sb_idx;
    int32_t ref_idx;          // index into params->refs[]
    int16_t mv64[2];          // 1/8-pel initial MV from p_best_mv64x64[0] * 8
    int16_t mv32[4][2];       // 1/8-pel initial MV from p_best_mv32x32[0..3] * 8
    int16_t mv16[16][2];      // 1/8-pel initial MV indexed by idx_32*4 + idx_16
} VkHybridMctfRefTask;

typedef struct VkHybridMctfParams {
    VkHybridMctfFrame        src;
    uint8_t*                 dst_y;
    int32_t                  dst_y_stride;
    uint8_t*                 dst_u;
    int32_t                  dst_u_stride;
    uint8_t*                 dst_v;
    int32_t                  dst_v_stride;
    const VkHybridMctfFrame* refs;
    int32_t                  num_refs;

    int32_t width;
    int32_t height;
    int32_t mi_cols_px;
    int32_t mi_rows_px;
    int32_t blk_cols;
    int32_t blk_rows;

    uint32_t tf_mv_dist_th;
    uint32_t decay_fp16[3];
    uint32_t tf_chroma;
    uint32_t pred_err_32_th;
    uint32_t early_exit_th;
    uint32_t half_pel_mode;
    uint32_t quarter_pel_mode;

    const VkHybridMctfRefTask* tasks;
    int32_t                    num_tasks;
    const uint32_t*            sb_ranges; // [blk_rows * blk_cols * 2]: (start, count)
} VkHybridMctfParams;

// Execute fused bit-exact 8-bit MCTF (subpel + MULTITAP_SHARP MC + planewise filter + OD_DIVU)
// for an entire altref frame in 1 command buffer submission.
bool vk_hybrid_mctf_filter_frame(VkHybridContext* ctx, const VkHybridMctfParams* p);

#ifdef __cplusplus
}
#endif

#endif // VK_HYBRID_H
