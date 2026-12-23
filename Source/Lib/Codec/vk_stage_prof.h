/*
 * Lightweight opt-in per-stage CPU profiler for SVT-AV1 hybrid offload planning.
 * Enable at runtime with: SVT_STAGE_PROF=1
 * Measures active thread-time (excludes EB_GET_FULL_OBJECT FIFO wait).
 */
#ifndef VK_STAGE_PROF_H
#define VK_STAGE_PROF_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum SvtStageProfId {
    SVT_PROF_PA = 0,
    SVT_PROF_ME_PAME,
    SVT_PROF_ME_TF,
    SVT_PROF_TPL,
    SVT_PROF_SRC_OPS,
    SVT_PROF_MD_ENCDEC,
    SVT_PROF_DLF,
    SVT_PROF_CDEF,
    SVT_PROF_REST,
    SVT_PROF_EC,
    SVT_PROF_TF_ME,
    SVT_PROF_TF_SUBPEL_MC,
    SVT_PROF_TF_FILTER,
    SVT_PROF_TF_FINAL,
    SVT_PROF_MD_PD0,
    SVT_PROF_MD_PD1,
    SVT_PROF_MD_ENCDEC_SB,
    SVT_PROF_ME_B64,
    SVT_PROF_ME_MTX,
    SVT_PROF_ME_GM,
    SVT_PROF_ME_DGDET,
    SVT_PROF_MD_PREP,
    SVT_PROF_MD_REFPRN,
    SVT_PROF_MD_PME,
    SVT_PROF_MD_GEN0,
    SVT_PROF_MD_MDS0,
    SVT_PROF_MD_MDS1,
    SVT_PROF_MD_MDS2,
    SVT_PROF_MD_MDS3,
    SVT_PROF_MD_RECON,
    SVT_PROF_MD_INDUV,
    SVT_PROF_MD_LPD1_0,
    SVT_PROF_MD_LPD1_3,
    SVT_PROF_PREP_MVP,
    SVT_PROF_PREP_NSQ,
    SVT_PROF_PREP_SUBP,
    SVT_PROF_FL_PRED,
    SVT_PROF_FL_TX,
    SVT_PROF_FL_CHROMA,
    SVT_PROF_FL_COST,
    SVT_PROF_COUNT
};

#ifdef SVT_ENABLE_STAGE_PROF

static inline uint64_t svt_prof_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

extern uint64_t g_svt_prof_ns[SVT_PROF_COUNT];
extern uint64_t g_svt_prof_calls[SVT_PROF_COUNT];
extern int      g_svt_prof_enabled;

void svt_stage_prof_init(void);

static inline uint64_t svt_stage_prof_begin(void) {
    int en = __atomic_load_n(&g_svt_prof_enabled, __ATOMIC_RELAXED);
    if (en == -1) {
        svt_stage_prof_init();
        en = __atomic_load_n(&g_svt_prof_enabled, __ATOMIC_RELAXED);
    }
    return en ? svt_prof_now_ns() : 0ULL;
}

static inline void svt_stage_prof_end(int id, uint64_t t0) {
    if (!t0) {
        return;
    }
    uint64_t dt = svt_prof_now_ns() - t0;
    __atomic_fetch_add(&g_svt_prof_ns[id], dt, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_svt_prof_calls[id], 1ULL, __ATOMIC_RELAXED);
}

#else

static inline uint64_t svt_stage_prof_begin(void) { return 0ULL; }
static inline void     svt_stage_prof_end(int id, uint64_t t0) {
    (void)id;
    (void)t0;
}

#endif // SVT_ENABLE_STAGE_PROF

#endif // VK_STAGE_PROF_H
