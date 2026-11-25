#include "ggml.h"

#include <dlfcn.h>

#include <cstdio>
#include <set>
#include <string>
struct ggml_backend_cuda_context;

void ggml_cuda_gfx1100_project_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b) {
    static const auto run = (decltype(&ggml_cuda_gfx1100_project_pair)) dlsym(
        RTLD_NEXT, "_Z30ggml_cuda_gfx1100_project_pairR25ggml_backend_cuda_contextP11ggml_tensorS2_");
    static thread_local std::set<std::string> seen;
    std::string key = std::string(a->src[0]->name) + " " + b->src[0]->name + " " + std::to_string(a->ne[1]);
    if (seen.insert(key).second) {
        std::fprintf(stderr, "shared quantization %s\n", key.c_str());
    }
    run(ctx, a, b);
}
