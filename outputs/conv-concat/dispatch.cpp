#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

extern "C" hipError_t hipLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                       size_t smem, hipStream_t stream) {
    static auto launch = reinterpret_cast<decltype(&hipLaunchKernel)>(dlsym(RTLD_NEXT, "hipLaunchKernel"));
    static const char *path = std::getenv("CONCAT_DISPATCH_LOG");
    static thread_local bool seen[2][6]{};
    if (path && ((grid.x == 80 && block.x == 128) || (grid.x == 10240 && block.x == 256))) {
        const char *name = hipKernelNameRefByPtr(fn, stream);
        bool old = name && std::strstr(name,"concat_non_contIjLi0E");
        bool custom = name && std::strstr(name,"conv_concatILi");
        if (old || custom) {
            int tokens = old ? int(*static_cast<const int64_t *>(args[11])) :
                               (std::strstr(name,"conv_concatILi4") ? 4 : 5);
            if (tokens >= 1 && tokens <= 5 && !seen[custom][tokens]) {
                seen[custom][tokens] = true;
                FILE *out = std::fopen(path,"a");
                if (!out) std::abort();
                std::fprintf(out,"%s tokens=%d grid=%u block=%u",name,tokens,grid.x,block.x);
                if (old) for (int i=3;i<27;++i) std::fprintf(out," %lld",(long long)*static_cast<const int64_t *>(args[i]));
                std::fputc('\n',out);
                std::fclose(out);
            }
        }
    }
    return launch(fn,grid,block,args,smem,stream);
}
