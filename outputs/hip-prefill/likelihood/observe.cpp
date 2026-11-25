#include <hip/hip_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>

// Capture the first launch of each custom prompt attention kernel during a separate
// quality run. Timed production runs use the unmodified dispatch path.
extern "C" hipError_t hipLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args, size_t shared, hipStream_t stream) {
    static const auto launch = (decltype(&hipLaunchKernel))dlsym(RTLD_NEXT, "hipLaunchKernel");
    static thread_local std::set<std::string> seen;
    const char *symbol = hipKernelNameRefByPtr(fn,stream);
    if (symbol && (std::strstr(symbol,"RdnaAttention") && (std::strstr(symbol,"prefill") || std::strstr(symbol,"bulk_tile"))) && seen.insert(symbol).second) {
        std::fprintf(stderr,"prompt kernel %s grid=%u,%u,%u block=%u,%u,%u\n",symbol,grid.x,grid.y,grid.z,block.x,block.y,block.z);
    }
    return launch(fn,grid,block,args,shared,stream);
}
