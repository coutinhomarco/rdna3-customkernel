#define _GNU_SOURCE
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <tuple>
#include <ctime>

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

using Key = std::tuple<int,int,int,int,int,int,int,int,int,int,int,int,int>;
// (op, M, N, K, transA, transB, lda, ldb, ldc, batch, typeA, typeB, computeType)
static std::mutex g_mtx;
static std::map<Key, std::pair<uint64_t, uint64_t>> g_stats;

extern "C" int hipStreamSynchronize(void * stream);

extern "C" int hipblasGemmEx(
        void * handle, int transA, int transB, int m, int n, int k,
        const void * alpha, const void * A, int Atype, int lda,
        const void * B, int Btype, int ldb,
        const void * beta, void * C, int Ctype, int ldc,
        int computeType, int algo) {
    static auto orig = (int (*)(void*,int,int,int,int,int,const void*,const void*,int,int,const void*,int,int,const void*,void*,int,int,int,int))dlsym(RTLD_NEXT, "hipblasGemmEx");
    static auto sync_fn = (int (*)(void*))dlsym(RTLD_NEXT, "hipStreamSynchronize");
    uint64_t t0 = now_ns();
    int r = orig(handle, transA, transB, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
    if (sync_fn) sync_fn(nullptr);
    uint64_t dt = now_ns() - t0;
    Key key{0, m, n, k, transA, transB, lda, ldb, ldc, 1, Atype, Btype, computeType};
    std::lock_guard<std::mutex> lk(g_mtx);
    g_stats[key].first += 1;
    g_stats[key].second += dt;
    return r;
}

extern "C" int hipblasGemmStridedBatchedEx(
        void * handle, int transA, int transB, int m, int n, int k,
        const void * alpha, const void * A, int Atype, int lda, long long strideA,
        const void * B, int Btype, int ldb, long long strideB,
        const void * beta, void * C, int Ctype, int ldc, long long strideC,
        int batchCount, int computeType, int algo) {
    static auto orig = (int (*)(void*,int,int,int,int,int,const void*,const void*,int,int,long long,const void*,int,int,long long,const void*,void*,int,int,long long,int,int,int))dlsym(RTLD_NEXT, "hipblasGemmStridedBatchedEx");
    static auto sync_fn = (int (*)(void*))dlsym(RTLD_NEXT, "hipStreamSynchronize");
    uint64_t t0 = now_ns();
    int r = orig(handle, transA, transB, m, n, k, alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB, beta, C, Ctype, ldc, strideC, batchCount, computeType, algo);
    if (sync_fn) sync_fn(nullptr);
    uint64_t dt = now_ns() - t0;
    Key key{1, m, n, k, transA, transB, lda, ldb, ldc, batchCount, Atype, Btype, computeType};
    std::lock_guard<std::mutex> lk(g_mtx);
    g_stats[key].first += 1;
    g_stats[key].second += dt;
    return r;
}

__attribute__((destructor)) static void dump() {
    const char * out = getenv("GEMM_SHAPES_OUT");
    FILE * f = out ? fopen(out, "w") : stderr;
    if (!f) f = stderr;
    fprintf(f, "op\tM\tN\tK\ttA\ttB\tlda\tldb\tldc\tbatch\ttypeA\ttypeB\tcomp\tcalls\ttotal_ms\tavg_us\n");
    for (auto & [k, v] : g_stats) {
        auto [op, m, n, kdim, ta, tb, lda, ldb, ldc, b, tA, tB, ct] = k;
        double ms = v.second / 1e6;
        fprintf(f, "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%llu\t%.3f\t%.2f\n",
                op, m, n, kdim, ta, tb, lda, ldb, ldc, b, tA, tB, ct,
                (unsigned long long)v.first, ms, (ms * 1000.0) / v.first);
    }
    if (out && f != stderr) fclose(f);
}
