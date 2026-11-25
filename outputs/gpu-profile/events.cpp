// Sample launches on the inference thread while the benchmark's gate file exists.
#include <hip/hip_runtime_api.h>
#include <dlfcn.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Sample {
    hipEvent_t start, end;
    const char * symbol;
    dim3 grid, block;
};

static void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "HIP event capture failed: %s\n", hipGetErrorString(status));
        std::abort();
    }
}

extern "C" hipError_t hipLaunchKernel(const void * fn, dim3 grid, dim3 block, void ** args,
                                     size_t shared, hipStream_t stream) {
    static auto launch = reinterpret_cast<decltype(&hipLaunchKernel)>(dlsym(RTLD_NEXT, "hipLaunchKernel"));
    static const char * gate = std::getenv("PROFILE_GATE");
    static const char * path = std::getenv("PROFILE_FILE");
    static thread_local bool active = false;
    static thread_local unsigned checks = 0, recorded = 0;
    static thread_local std::vector<Sample> batch;
    if (!launch) std::abort();
    if (!gate || !path || recorded >= 16384) return launch(fn, grid, block, args, shared, stream);
    if (checks++ % 64 == 0) active = access(gate, F_OK) == 0;
    if (!active) return launch(fn, grid, block, args, shared, stream);

    Sample sample{};
    sample.grid = grid;
    sample.block = block;
    sample.symbol = hipKernelNameRefByPtr(fn, stream);
    check(hipEventCreate(&sample.start));
    check(hipEventCreate(&sample.end));
    check(hipEventRecord(sample.start, stream));
    const auto status = launch(fn, grid, block, args, shared, stream);
    check(status);
    check(hipEventRecord(sample.end, stream));
    batch.push_back(sample);
    ++recorded;
    if (batch.size() == 256) {
        check(hipEventSynchronize(batch.back().end));
        FILE * file = std::fopen(path, "a");
        if (!file) { std::perror(path); std::abort(); }
        for (const auto & s : batch) {
            float ms;
            check(hipEventSynchronize(s.end));
            check(hipEventElapsedTime(&ms, s.start, s.end));
            std::fprintf(file, "%.6f %u,%u,%u %u,%u,%u %s\n", ms, s.grid.x, s.grid.y, s.grid.z,
                         s.block.x, s.block.y, s.block.z, s.symbol ? s.symbol : "unknown");
            check(hipEventDestroy(s.start));
            check(hipEventDestroy(s.end));
        }
        if (std::fclose(file) != 0) { std::perror(path); std::abort(); }
        batch.clear();
    }
    return status;
}
