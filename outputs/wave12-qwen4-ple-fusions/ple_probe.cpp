#define _GNU_SOURCE
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static std::atomic<bool> g_active{false};

static bool refresh_gate() {
    const char * path = getenv("PLE_PROBE_GATE");
    if (!path) { g_active.store(true, std::memory_order_relaxed); return true; }
    FILE * f = fopen(path, "r");
    bool on = false;
    if (f) {
        int c = fgetc(f);
        on = (c == '1');
        fclose(f);
    }
    g_active.store(on, std::memory_order_relaxed);
    return on;
}

static inline bool gate_on() {
    return g_active.load(std::memory_order_relaxed);
}

struct Stat {
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> ns{0};
    void add(uint64_t dt) {
        calls.fetch_add(1, std::memory_order_relaxed);
        ns.fetch_add(dt, std::memory_order_relaxed);
    }
};

static Stat s_prefetch, s_tset, s_sched, s_cpu_compute, s_gpu_compute, s_other_compute, s_hip_graph, s_hip_sync;

extern "C" {
const char * ggml_backend_name(void * backend);
}

extern "C" void _Z19llama_prefetch_rowsPK11ggml_tensorPKim(const void * t, const int * rows, size_t n) {
    static auto orig = (void (*)(const void *, const int *, size_t))dlsym(RTLD_NEXT, "_Z19llama_prefetch_rowsPK11ggml_tensorPKim");
    if (!gate_on()) { orig(t, rows, n); return; }
    uint64_t t0 = now_ns();
    orig(t, rows, n);
    s_prefetch.add(now_ns() - t0);
}

extern "C" void ggml_backend_tensor_set(void * tensor, const void * data, size_t offset, size_t size) {
    static auto orig = (void (*)(void *, const void *, size_t, size_t))dlsym(RTLD_NEXT, "ggml_backend_tensor_set");
    if (!gate_on()) { orig(tensor, data, offset, size); return; }
    uint64_t t0 = now_ns();
    orig(tensor, data, offset, size);
    s_tset.add(now_ns() - t0);
}

extern "C" int ggml_backend_sched_graph_compute_async(void * sched, void * graph) {
    static auto orig = (int (*)(void *, void *))dlsym(RTLD_NEXT, "ggml_backend_sched_graph_compute_async");
    if (!refresh_gate()) return orig(sched, graph);
    uint64_t t0 = now_ns();
    int r = orig(sched, graph);
    s_sched.add(now_ns() - t0);
    return r;
}

extern "C" int ggml_backend_graph_compute_async(void * backend, void * cgraph) {
    static auto orig = (int (*)(void *, void *))dlsym(RTLD_NEXT, "ggml_backend_graph_compute_async");
    static auto name_fn = (const char * (*)(void *))dlsym(RTLD_NEXT, "ggml_backend_name");
    if (!gate_on()) return orig(backend, cgraph);
    uint64_t t0 = now_ns();
    int r = orig(backend, cgraph);
    uint64_t dt = now_ns() - t0;
    const char * bn = name_fn ? name_fn(backend) : "";
    if (bn && strncmp(bn, "CPU", 3) == 0) s_cpu_compute.add(dt);
    else if (bn && strncmp(bn, "ROCm", 4) == 0) s_gpu_compute.add(dt);
    else s_other_compute.add(dt);
    return r;
}

extern "C" int hipGraphLaunch(void * graphExec, void * stream) {
    static auto orig = (int (*)(void *, void *))dlsym(RTLD_NEXT, "hipGraphLaunch");
    if (!gate_on()) return orig(graphExec, stream);
    uint64_t t0 = now_ns();
    int r = orig(graphExec, stream);
    s_hip_graph.add(now_ns() - t0);
    return r;
}

extern "C" int hipStreamSynchronize(void * stream) {
    static auto orig = (int (*)(void *))dlsym(RTLD_NEXT, "hipStreamSynchronize");
    if (!gate_on()) return orig(stream);
    uint64_t t0 = now_ns();
    int r = orig(stream);
    s_hip_sync.add(now_ns() - t0);
    return r;
}

__attribute__((destructor)) static void dump_stats() {
    auto pr = [](const char * name, Stat & s) {
        uint64_t c = s.calls.load();
        double ms = s.ns.load() / 1e6;
        fprintf(stderr, "PLE_PROBE %-20s calls=%8llu total_ms=%10.3f avg_us=%8.2f\n",
                name, (unsigned long long)c, ms, c ? (ms * 1000.0 / c) : 0.0);
    };
    fprintf(stderr, "\n=== PLE_PROBE SUMMARY ===\n");
    pr("llama_prefetch_rows", s_prefetch);
    pr("backend_tensor_set", s_tset);
    pr("sched_compute_async", s_sched);
    pr("cpu_split_compute", s_cpu_compute);
    pr("rocm_split_compute", s_gpu_compute);
    pr("hipGraphLaunch", s_hip_graph);
    pr("hipStreamSync", s_hip_sync);
}
