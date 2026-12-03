#include <hip/hip_runtime_api.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using clk = std::chrono::steady_clock;

inline double us_since(clk::time_point t0) {
    return std::chrono::duration<double, std::micro>(clk::now() - t0).count();
}

struct PendingLaunch {
    hipEvent_t start;
    hipEvent_t end;
    double host_us;
};

std::mutex g_mu;
std::vector<PendingLaunch> g_pending;

bool is_active(std::string & out_path) {
    const char * gate = std::getenv("PROFILE_GATE");
    const char * path = std::getenv("PROFILE_FILE");
    if (!gate || !path) return false;
    if (access(gate, F_OK) != 0) return false;
    out_path = path;
    return true;
}

void log_line(const std::string & path, const char * kind, double wall_us, double gpu_us, unsigned long long extra) {
    std::lock_guard<std::mutex> lk(g_mu);
    FILE * f = std::fopen(path.c_str(), "a");
    if (f) {
        std::fprintf(f, "%s %.2f %.2f %llu\n", kind, wall_us, gpu_us, extra);
        std::fclose(f);
    }
}

void flush_launches(const std::string & path) {
    std::vector<PendingLaunch> local;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        local.swap(g_pending);
    }
    if (local.empty()) return;
    FILE * f = std::fopen(path.c_str(), "a");
    for (auto & p : local) {
        float ms = 0.0f;
        hipEventSynchronize(p.end);
        hipEventElapsedTime(&ms, p.start, p.end);
        if (f) {
            std::fprintf(f, "graph_launch %.2f %.2f 0\n", p.host_us, (double)ms * 1000.0);
        }
        hipEventDestroy(p.start);
        hipEventDestroy(p.end);
    }
    if (f) std::fclose(f);
}
} // namespace

extern "C" {

hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode mode) {
    static auto fn = reinterpret_cast<decltype(&hipStreamBeginCapture)>(dlsym(RTLD_NEXT, "hipStreamBeginCapture"));
    std::string path;
    if (!is_active(path)) return fn(stream, mode);
    auto t0 = clk::now();
    auto st = fn(stream, mode);
    log_line(path, "begin_capture", us_since(t0), 0.0, 0);
    return st;
}

hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t * pGraph) {
    static auto fn = reinterpret_cast<decltype(&hipStreamEndCapture)>(dlsym(RTLD_NEXT, "hipStreamEndCapture"));
    std::string path;
    if (!is_active(path)) return fn(stream, pGraph);
    auto t0 = clk::now();
    auto st = fn(stream, pGraph);
    log_line(path, "end_capture", us_since(t0), 0.0, 0);
    return st;
}

hipError_t hipGraphInstantiate(hipGraphExec_t * pGraphExec, hipGraph_t graph, hipGraphNode_t * pErrorNode, char * pLogBuffer, size_t bufferSize) {
    static auto fn = reinterpret_cast<decltype(&hipGraphInstantiate)>(dlsym(RTLD_NEXT, "hipGraphInstantiate"));
    std::string path;
    if (!is_active(path)) return fn(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize);
    auto t0 = clk::now();
    auto st = fn(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize);
    log_line(path, "instantiate", us_since(t0), 0.0, 0);
    return st;
}

hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t * pGraphExec, hipGraph_t graph, unsigned long long flags) {
    static auto fn = reinterpret_cast<decltype(&hipGraphInstantiateWithFlags)>(dlsym(RTLD_NEXT, "hipGraphInstantiateWithFlags"));
    std::string path;
    if (!is_active(path)) return fn(pGraphExec, graph, flags);
    auto t0 = clk::now();
    auto st = fn(pGraphExec, graph, flags);
    log_line(path, "instantiate_flags", us_since(t0), 0.0, flags);
    return st;
}

hipError_t hipGraphExecUpdate(hipGraphExec_t hGraphExec, hipGraph_t hGraph, hipGraphNode_t * hErrorNode_out, hipGraphExecUpdateResult * updateResult_out) {
    static auto fn = reinterpret_cast<decltype(&hipGraphExecUpdate)>(dlsym(RTLD_NEXT, "hipGraphExecUpdate"));
    std::string path;
    if (!is_active(path)) return fn(hGraphExec, hGraph, hErrorNode_out, updateResult_out);
    auto t0 = clk::now();
    auto st = fn(hGraphExec, hGraph, hErrorNode_out, updateResult_out);
    unsigned long long res = updateResult_out ? (unsigned long long)(*updateResult_out) : 99;
    log_line(path, "graph_update", us_since(t0), 0.0, res);
    return st;
}

hipError_t hipGraphLaunch(hipGraphExec_t graphExec, hipStream_t stream) {
    static auto fn = reinterpret_cast<decltype(&hipGraphLaunch)>(dlsym(RTLD_NEXT, "hipGraphLaunch"));
    std::string path;
    if (!is_active(path)) return fn(graphExec, stream);
    hipEvent_t s = nullptr, e = nullptr;
    hipEventCreate(&s);
    hipEventCreate(&e);
    auto t0 = clk::now();
    hipEventRecord(s, stream);
    auto st = fn(graphExec, stream);
    hipEventRecord(e, stream);
    double host_us = us_since(t0);
    bool do_flush = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_pending.push_back({s, e, host_us});
        if (g_pending.size() >= 64) do_flush = true;
    }
    if (do_flush) flush_launches(path);
    return st;
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
    static auto fn = reinterpret_cast<decltype(&hipStreamSynchronize)>(dlsym(RTLD_NEXT, "hipStreamSynchronize"));
    std::string path;
    if (!is_active(path)) return fn(stream);
    auto t0 = clk::now();
    auto st = fn(stream);
    double w = us_since(t0);
    flush_launches(path);
    log_line(path, "stream_sync", w, 0.0, 0);
    return st;
}

hipError_t hipDeviceSynchronize(void) {
    static auto fn = reinterpret_cast<decltype(&hipDeviceSynchronize)>(dlsym(RTLD_NEXT, "hipDeviceSynchronize"));
    std::string path;
    if (!is_active(path)) return fn();
    auto t0 = clk::now();
    auto st = fn();
    double w = us_since(t0);
    flush_launches(path);
    log_line(path, "device_sync", w, 0.0, 0);
    return st;
}

hipError_t hipMemcpyAsync(void * dst, const void * src, size_t sizeBytes, hipMemcpyKind kind, hipStream_t stream) {
    static auto fn = reinterpret_cast<decltype(&hipMemcpyAsync)>(dlsym(RTLD_NEXT, "hipMemcpyAsync"));
    std::string path;
    if (!is_active(path)) return fn(dst, src, sizeBytes, kind, stream);
    auto t0 = clk::now();
    auto st = fn(dst, src, sizeBytes, kind, stream);
    log_line(path, kind == hipMemcpyHostToDevice ? "h2d_async" : (kind == hipMemcpyDeviceToHost ? "d2h_async" : "d2d_async"),
             us_since(t0), 0.0, (unsigned long long)sizeBytes);
    return st;
}

hipError_t hipMemcpy(void * dst, const void * src, size_t sizeBytes, hipMemcpyKind kind) {
    static auto fn = reinterpret_cast<decltype(&hipMemcpy)>(dlsym(RTLD_NEXT, "hipMemcpy"));
    std::string path;
    if (!is_active(path)) return fn(dst, src, sizeBytes, kind);
    auto t0 = clk::now();
    auto st = fn(dst, src, sizeBytes, kind);
    log_line(path, kind == hipMemcpyHostToDevice ? "h2d_sync" : (kind == hipMemcpyDeviceToHost ? "d2h_sync" : "d2d_sync"),
             us_since(t0), 0.0, (unsigned long long)sizeBytes);
    return st;
}

} // extern "C"
