// Record graph tensor identity and which temporary format each real HIP projection consumes.
#include "ggml.h"

#include <dlfcn.h>
#include <hip/hip_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

struct ggml_backend_cuda_context;
struct ggml_cuda_mm_fusion_args_host;
static thread_local const char * encoding = nullptr;

extern "C" hipError_t hipLaunchKernel(const void * fn,
                                      dim3         grid,
                                      dim3         block,
                                      void **      args,
                                      size_t       bytes,
                                      hipStream_t  stream) {
    static const auto launch = (decltype(&hipLaunchKernel)) dlsym(RTLD_NEXT, "hipLaunchKernel");
    if (encoding) {
        const char * s = hipKernelNameRefByPtr(fn, stream);
        if (s && std::strstr(s, "quantize_q8_1")) {
            encoding = "q8";
        }
        if (s && std::strstr(s, "act_panel") && std::strstr(s, "pack")) {
            encoding = "panel";
        }
    }
    return launch(fn, grid, block, args, bytes, stream);
}

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &           ctx,
                             const ggml_tensor *                   w,
                             const ggml_tensor *                   x,
                             const ggml_tensor *                   ids,
                             ggml_tensor *                         dst,
                             const ggml_cuda_mm_fusion_args_host * fusion) {
    static const auto run =
        (decltype(&ggml_cuda_mul_mat_vec_q)) dlsym(RTLD_NEXT,
                                                   "_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_"
                                                   "tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host");
    static thread_local int collected = 0;
    if ((x->ne[1] != 4 && x->ne[1] != 5) || collected >= 4096) {
        run(ctx, w, x, ids, dst, fusion);
        return;
    }
    static const char *                               path = std::getenv("RDNA_PROJECTION_TRACE");
    static std::mutex                                 lock;
    static std::unordered_map<const void *, unsigned> tensors;
    if (!path) {
        run(ctx, w, x, ids, dst, fusion);
        return;
    }
    encoding = "other";
    run(ctx, w, x, ids, dst, fusion);
    std::lock_guard<std::mutex> guard(lock);
    static FILE *               log = std::fopen(path, "w");
    if (log) {
        auto id = [](const void * p) {
            auto it = tensors.emplace(p, tensors.size() + 1);
            return it.first->second;
        };
        std::fprintf(log, "%u\t%u\t%u\t%s\t%s\t%s\t%s\t%ld\t%ld\t%d\t%s\n", id(&ctx), id(x), id(dst), w->name, x->name,
                     dst->name, ggml_type_name(w->type), long(x->ne[0]), long(x->ne[1]), int(fusion != nullptr),
                     encoding);
        if (!(collected % 128)) {
            std::fflush(log);
        }
    }
    ++collected;
    encoding = nullptr;
}
