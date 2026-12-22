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

#ifdef __cplusplus
}
#endif

#endif // VK_HYBRID_H
