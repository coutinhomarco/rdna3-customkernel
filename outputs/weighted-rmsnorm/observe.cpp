#include <hip/hip_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Separate profiling process with HIP graphs disabled. Time just the named
// launches and retain their grid and block dimensions to verify dispatch.
extern "C" hipError_t hipLaunchKernel(const void * fn, dim3 grid, dim3 block, void ** args,
                                      size_t shared, hipStream_t stream) {
    static auto real = (decltype(&hipLaunchKernel))dlsym(RTLD_NEXT, "hipLaunchKernel");
    const char * symbol = hipKernelNameRefByPtr(fn, stream);
    if (!symbol || (!std::strstr(symbol,"weighted_rms") && !std::strstr(symbol,"rms_norm_f32"))) {
        return real(fn, grid, block, args, shared, stream);
    }
    static thread_local hipEvent_t before, after;
    if (!before && (hipEventCreate(&before) != hipSuccess || hipEventCreate(&after) != hipSuccess)) {
        std::abort();
    }
    if (hipEventRecord(before, stream) != hipSuccess) {
        std::abort();
    }
    const auto status = real(fn, grid, block, args, shared, stream);
    float ms;
    if (status != hipSuccess || hipEventRecord(after, stream) != hipSuccess ||
        hipEventSynchronize(after) != hipSuccess || hipEventElapsedTime(&ms,before,after) != hipSuccess) {
        std::abort();
    }
    std::fprintf(stderr,"RMS_EVENT %.6f %u,%u,%u %u %s\n",ms,grid.x,grid.y,grid.z,block.x,symbol);
    return status;
}
