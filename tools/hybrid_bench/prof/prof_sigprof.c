#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#define TAB_SIZE 32768
#define TAB_MASK (TAB_SIZE - 1)
#define MAX_THREADS 256

typedef struct {
    uintptr_t ip;
    uint64_t  cnt;
} Slot;

typedef struct ThreadProf {
    Slot     tab[TAB_SIZE];
    uint64_t total;
    uint64_t drops;
    timer_t  timer;
    int      has_timer;
    int      active;
} ThreadProf;

static ThreadProf*     g_threads[MAX_THREADS];
static int             g_nthreads = 0;
static pthread_mutex_t g_mu       = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local ThreadProf* t_prof = NULL;

static void sig_handler(int sig, siginfo_t* si, void* uctx_v) {
    (void)sig;
    (void)si;
    ThreadProf* tp = t_prof;
    if (!tp || !tp->active) return;
    ucontext_t* uc = (ucontext_t*)uctx_v;
    uintptr_t   ip = (uintptr_t)uc->uc_mcontext.gregs[REG_RIP];
    tp->total++;
    uint32_t h = (uint32_t)((ip >> 2) * 2654435761u) & TAB_MASK;
    for (int p = 0; p < 16; p++) {
        uint32_t idx = (h + p) & TAB_MASK;
        if (tp->tab[idx].ip == ip) {
            tp->tab[idx].cnt++;
            return;
        }
        if (tp->tab[idx].ip == 0) {
            tp->tab[idx].ip  = ip;
            tp->tab[idx].cnt = 1;
            return;
        }
    }
    tp->drops++;
}

static void stop_thread_timer(ThreadProf* tp) {
    if (!tp) return;
    tp->active = 0;
    if (tp->has_timer) {
        struct itimerspec its = {0};
        timer_settime(tp->timer, 0, &its, NULL);
        timer_delete(tp->timer);
        tp->has_timer = 0;
    }
}

static void start_thread_prof(void) {
    if (t_prof) return;
    ThreadProf* tp = (ThreadProf*)calloc(1, sizeof(ThreadProf));
    if (!tp) return;
    pthread_mutex_lock(&g_mu);
    if (g_nthreads < MAX_THREADS) {
        g_threads[g_nthreads++] = tp;
    } else {
        pthread_mutex_unlock(&g_mu);
        free(tp);
        return;
    }
    pthread_mutex_unlock(&g_mu);
    t_prof     = tp;
    tp->active = 1;

    struct sigevent sev;
    memset(&sev, 0, sizeof(sev));
    sev.sigev_notify     = SIGEV_THREAD_ID;
    sev.sigev_signo      = SIGPROF;
    sev._sigev_un._tid   = (pid_t)syscall(SYS_gettid);
    if (timer_create(CLOCK_THREAD_CPUTIME_ID, &sev, &tp->timer) == 0) {
        tp->has_timer = 1;
        struct itimerspec its;
        its.it_value.tv_sec     = 0;
        its.it_value.tv_nsec    = 1000000; // 1 ms
        its.it_interval.tv_sec  = 0;
        its.it_interval.tv_nsec = 1000000;
        timer_settime(tp->timer, 0, &its, NULL);
    }
}

typedef struct {
    void* (*fn)(void*);
    void* arg;
} StartWrap;

static void* thread_trampoline(void* p) {
    StartWrap w = *(StartWrap*)p;
    free(p);
    start_thread_prof();
    void* ret = w.fn(w.arg);
    stop_thread_timer(t_prof);
    return ret;
}

int pthread_create(pthread_t* thread, const pthread_attr_t* attr,
                   void* (*start_routine)(void*), void* arg) {
    static int (*real_pthread_create)(pthread_t*, const pthread_attr_t*,
                                      void* (*)(void*), void*) = NULL;
    if (!real_pthread_create) {
        real_pthread_create = dlsym(RTLD_NEXT, "pthread_create");
    }
    StartWrap* w = (StartWrap*)malloc(sizeof(StartWrap));
    w->fn  = start_routine;
    w->arg = arg;
    return real_pthread_create(thread, attr, thread_trampoline, w);
}

static int dump_phdr(struct dl_phdr_info* info, size_t size, void* data) {
    (void)size;
    FILE* f = (FILE*)data;
    fprintf(f, "MAP %lx %s\n", (unsigned long)info->dlpi_addr,
            info->dlpi_name[0] ? info->dlpi_name : "<main>");
    return 0;
}

__attribute__((constructor))
static void init_prof(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = sig_handler;
    sa.sa_flags     = SA_SIGINFO | SA_RESTART;
    sigaction(SIGPROF, &sa, NULL);
    start_thread_prof();
}

__attribute__((destructor))
static void fini_prof(void) {
    for (int i = 0; i < g_nthreads; i++) {
        stop_thread_timer(g_threads[i]);
    }
    const char* out = getenv("PROF_OUT");
    if (!out) out = "/tmp/prof_out.txt";
    FILE* f = fopen(out, "w");
    if (!f) return;
    dl_iterate_phdr(dump_phdr, f);
    uint64_t tot = 0, drops = 0;
    for (int i = 0; i < g_nthreads; i++) {
        tot += g_threads[i]->total;
        drops += g_threads[i]->drops;
        for (int j = 0; j < TAB_SIZE; j++) {
            if (g_threads[i]->tab[j].cnt) {
                fprintf(f, "S %lx %llu\n",
                        (unsigned long)g_threads[i]->tab[j].ip,
                        (unsigned long long)g_threads[i]->tab[j].cnt);
            }
        }
    }
    fprintf(f, "META threads=%d total=%llu drops=%llu\n",
            g_nthreads, (unsigned long long)tot, (unsigned long long)drops);
    fclose(f);
}
