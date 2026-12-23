#include "vk_stage_prof.h"

#ifdef SVT_ENABLE_STAGE_PROF

uint64_t g_svt_prof_ns[SVT_PROF_COUNT];
uint64_t g_svt_prof_calls[SVT_PROF_COUNT];
int      g_svt_prof_enabled = -1;

static const char* k_prof_names[SVT_PROF_COUNT] = {
    "PA",
    "ME_PAME",
    "ME_TF",
    "TPL",
    "SRC_OPS",
    "MD_ENCDEC",
    "DLF",
    "CDEF",
    "REST",
    "EC",
    "  TF_ME",
    "  TF_SUBMC",
    "  TF_FILT",
    "  TF_FINAL",
    "  MD_PD0",
    "  MD_PD1",
    "  MD_ENC",
    "  ME_B64",
    "  ME_MTX",
    "  ME_GM",
    "  ME_DGDET",
    "  MD_PREP",
    "  MD_REFPRN",
    "  MD_PME",
    "  MD_GEN0",
    "  MD_MDS0",
    "  MD_MDS1",
    "  MD_MDS2",
    "  MD_MDS3",
    "  MD_RECON",
    "  MD_INDUV",
    "  MD_LPD1_0",
    "  MD_LPD1_3",
    "  PREP_MVP",
    "  PREP_NSQ",
    "  PREP_SUBP",
    "  FL_PRED",
    "  FL_TX",
    "  FL_CHROMA",
    "  FL_COST",
};

static void svt_stage_prof_print(void) {
    uint64_t total_ns = 0;
    for (int i = 0; i <= SVT_PROF_EC; i++) {
        total_ns += __atomic_load_n(&g_svt_prof_ns[i], __ATOMIC_RELAXED);
    }
    if (total_ns == 0) {
        return;
    }
    fprintf(stderr, "\n=== SVT-AV1 Active CPU-Thread Stage Profile (total %.1f ms) ===\n", (double)total_ns * 1e-6);
    for (int i = 0; i < SVT_PROF_COUNT; i++) {
        uint64_t ns    = __atomic_load_n(&g_svt_prof_ns[i], __ATOMIC_RELAXED);
        uint64_t calls = __atomic_load_n(&g_svt_prof_calls[i], __ATOMIC_RELAXED);
        double   ms    = (double)ns * 1e-6;
        double   pct   = (100.0 * (double)ns) / (double)total_ns;
        if (calls > 0 || ns > 0) {
            fprintf(stderr, "  %-10s : %8.2f ms  (%5.1f%%)  [%llu calls]%s\n",
                    k_prof_names[i], ms, pct, (unsigned long long)calls,
                    i > SVT_PROF_EC ? " (nested)" : "");
        }
    }
    fprintf(stderr, "================================================================\n");
}

void svt_stage_prof_init(void) {
    static int registered = 0;
    if (__atomic_load_n(&g_svt_prof_enabled, __ATOMIC_RELAXED) != -1) {
        return;
    }
    const char* env = getenv("SVT_STAGE_PROF");
    int         en  = (env && env[0] == '1') ? 1 : 0;
    __atomic_store_n(&g_svt_prof_enabled, en, __ATOMIC_RELAXED);
    if (en && !__atomic_exchange_n(&registered, 1, __ATOMIC_ACQ_REL)) {
        atexit(svt_stage_prof_print);
    }
}

#endif // SVT_ENABLE_STAGE_PROF
