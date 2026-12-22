/*
 * Vulkan Compute Hybrid Offload Runtime for SVT-AV1
 * Unified-memory zero-copy compute engine (Intel Iris Xe / Vulkan 1.2+)
 */
#ifndef VK_HYBRID_H
#define VK_HYBRID_H

#include <stdbool.h>
#include <stddef.h>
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
    const uint8_t* y_alloc_raw; // optional 4 KiB-aligned base owning y (when split from uv via noy8b)
    size_t         y_alloc_sz;
    const uint8_t* alloc_raw;   // optional 4 KiB-aligned base owning uv (and y when combined)
    size_t         alloc_sz;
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

// Async 1-frame-in-flight MCTF API: submit returns immediately without waiting on GPU fence.
bool vk_hybrid_mctf_submit_async(VkHybridContext* ctx, const VkHybridMctfParams* p);
bool vk_hybrid_mctf_finish_async(VkHybridContext* ctx);

// ---------------- TPL Source Search Offload (Preset 5: 16x16 full-pel DC+Inter SAD + N4 DCT + quant_fp) ----------------

#define VK_TPL_MAX_REFS 8
#define VK_TPL_MAX_CANDS 8

typedef struct VkHybridTplRef {
    const uint8_t* y_alloc_raw; // optional 4 KiB-aligned base owning y
    size_t         y_alloc_sz;
    const uint8_t* y;
    int32_t        y_stride;
    int32_t        max_width;
    int32_t        max_height;
    int32_t        border;
} VkHybridTplRef;

typedef struct VkHybridTplCand {
    uint8_t ref_slot; // 0..7 (list_index * 4 + ref_pic_index)
    uint8_t rf_idx;   // svt_get_ref_frame_type(list_index, ref_pic_index) - 1
    int16_t mv_x_fp;  // full-pel MV x before * 8 and clamp
    int16_t mv_y_fp;  // full-pel MV y before * 8 and clamp
    int16_t pad;
} VkHybridTplCand;

typedef struct VkHybridTplBlock {
    uint16_t        org_x;
    uint16_t        org_y;
    uint32_t        num_cands;
    uint32_t        stats_idx; // (org_y >> 4) * aligned16_width + (org_x >> 4)
    uint32_t        pad;
    VkHybridTplCand cands[VK_TPL_MAX_CANDS];
} VkHybridTplBlock;

typedef struct VkHybridTplResult {
    int64_t srcrf_dist;
    int16_t mv_x;        // 1/8-pel
    int16_t mv_y;        // 1/8-pel
    int32_t best_rf_idx;
    uint8_t best_mode;   // 0 = DC_PRED, 1 = NEWMV
    uint8_t pad[7];
} VkHybridTplResult;

typedef struct VkHybridTplGpuBlock {
    uint32_t org_xy;
    uint32_t num_cands;
    uint32_t stats_idx;
    uint32_t pad;
    uint32_t cands[VK_TPL_MAX_CANDS * 2];
} VkHybridTplGpuBlock;

typedef struct VkHybridTplGpuResult {
    int64_t  srcrf_dist;
    uint32_t mv_xy;
    int32_t  best_rf_idx;
    uint32_t best_mode;
    uint32_t pad;
} VkHybridTplGpuResult;

typedef struct VkHybridTplParams {
    VkHybridTplRef src;
    VkHybridTplRef refs[VK_TPL_MAX_REFS];
    uint32_t       num_refs;
    int32_t        width;
    int32_t        height;
    int32_t        max_width;
    int32_t        max_height;
    uint32_t       disable_intra_pred;
    int16_t        round_fp[2];
    int16_t        quant_fp[2];
    int16_t        dequant[2];
    uint32_t       num_blocks;
} VkHybridTplParams;

// Zero-copy, zero-malloc API: lock mapped GPU buffers, pack blocks directly, dispatch, read results, unlock.
bool vk_hybrid_tpl_lock_buffers(VkHybridContext* ctx, uint32_t max_blocks,
                                VkHybridTplGpuBlock** out_blocks, const VkHybridTplGpuResult** out_results);
bool vk_hybrid_tpl_dispatch_locked(VkHybridContext* ctx, const VkHybridTplParams* p, double pack_ms);
void vk_hybrid_tpl_unlock_buffers(VkHybridContext* ctx);

// ---------------- PA Preprocessing Offload (#9: SEA box-sum planes) ----------------

typedef struct VkHybridPaSeaParams {
    const uint8_t* y_alloc_raw;
    size_t         y_alloc_sz;
    const uint8_t* y;        // unpadded origin (y_buffer)
    int32_t        y_stride;
    int32_t        width;    // visible width
    int32_t        height;   // visible height
    int32_t        border;
    uint16_t*      dst_sub;  // [stride * (height + 2*border)]
    uint16_t*      dst_full; // [stride * (height + 2*border)]
} VkHybridPaSeaParams;

bool vk_hybrid_pa_compute_sea(VkHybridContext* ctx, const VkHybridPaSeaParams* p);

typedef struct VkHybridPaFullParams {
    const uint8_t* y_alloc_raw; // 4 KiB-aligned owner of full-res y
    size_t         y_alloc_sz;
    const uint8_t* y_src;
    int32_t        src_w;
    int32_t        src_h;
    int32_t        src_stride;
    int32_t        src_border;

    uint8_t*       qtr_dst; // padded base (qtr->y_buffer - qtr_b*qtr_st - qtr_b)
    int32_t        qtr_w;
    int32_t        qtr_h;
    int32_t        qtr_stride;
    int32_t        qtr_border;

    uint8_t*       six_dst; // padded base (six->y_buffer - six_b*six_st - six_b)
    int32_t        six_w;
    int32_t        six_h;
    int32_t        six_stride;
    int32_t        six_border;

    bool           do_qtr;
    bool           do_six;
    bool           do_sea;
    uint16_t*      sea_sub_dst;  // [six_stride * (six_h + 2*six_border)]
    uint16_t*      sea_full_dst; // [six_stride * (six_h + 2*six_border)]
} VkHybridPaFullParams;

// Fused 1-command-buffer 1/4 downsample+pad -> 1/16 downsample+pad -> SEA box sums.
bool vk_hybrid_pa_downsample_and_sea(VkHybridContext* ctx, const VkHybridPaFullParams* p);

// ---------------- HME Level 0 Offload (#1: 1/16-res 16x8 Sub-SAD / 16x16 Full-SAD) ----------------

#define VK_HME_MAX_REFS 8

typedef struct VkHybridHmeRef {
    const uint8_t* y_alloc_raw;
    size_t         y_alloc_sz;
    const uint8_t* y;
    int32_t        y_stride;
    int32_t        border;
} VkHybridHmeRef;

typedef struct VkHybridHmeTask {
    int32_t  org_x;
    int32_t  org_y;
    int32_t  sa_org_x;
    int32_t  sa_org_y;
    int32_t  sa_w;
    int32_t  sa_h;
    uint32_t ref_slot;
    uint32_t full_sad;
} VkHybridHmeTask;

typedef struct VkHybridHmeResult {
    uint32_t best_sad;
    int32_t  mv_x;
    int32_t  mv_y;
    uint32_t pad;
} VkHybridHmeResult;

typedef struct VkHybridHmeL0Params {
    VkHybridHmeRef         src;
    VkHybridHmeRef         refs[VK_HME_MAX_REFS];
    const VkHybridHmeTask* tasks;
    uint32_t               num_tasks;
    VkHybridHmeResult*     out_results; // [num_tasks]
} VkHybridHmeL0Params;

bool vk_hybrid_me_hme_l0_frame(VkHybridContext* ctx, const VkHybridHmeL0Params* p);

#ifdef __cplusplus
}
#endif

#endif // VK_HYBRID_H
