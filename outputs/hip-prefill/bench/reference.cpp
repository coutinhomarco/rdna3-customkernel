#include "ggml.h"
#include "mask.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

static uint32_t rng = 0x490d17;
static float sample() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return (int(rng & 65535) - 32768) * (1.0f / 8192);
}
static void fill(ggml_tensor * t) {
    constexpr int d = 256, chunk = 256;
    const size_t stride = ggml_row_size(t->type, d);
    std::vector<float> values(d * chunk);
    std::vector<unsigned char> encoded(stride * chunk);
    for (int64_t r = 0; r < ggml_nrows(t); r += chunk) {
        const auto n = std::min<int64_t>(chunk, ggml_nrows(t) - r);
        std::generate_n(values.data(), n*d, sample);
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, values.data(), r*stride, n*stride);
        } else {
            const size_t bytes = ggml_quantize_chunk(t->type, values.data(), encoded.data(), 0, n, d, nullptr);
            if (bytes != n*stride) std::abort();
            ggml_backend_tensor_set(t, encoded.data(), r*stride, bytes);
        }
    }
}
int main(int argc, char ** argv) {
    if (argc != 6 && argc != 7) return 2;
    const bool head_mask = argc == 7 && std::strcmp(argv[6], "head-mask") == 0;
    const bool explicit_mask = argc==7 && std::strcmp(argv[6],"explicit-mask")==0;
    const bool cpu = std::strcmp(argv[1], "cpu") == 0;
    const int kv = std::atoi(argv[2]), nq = std::atoi(argv[3]), nrep = std::atoi(argv[4]);
    ggml_backend_t be = cpu ? ggml_backend_cpu_init() : ggml_backend_cuda_init(0);
    if (!be || kv < nq || nq < 1 || nrep < 1) return 2;
    if (cpu) ggml_backend_cpu_set_n_threads(be, 8);
    auto ctx = ggml_init({4U << 20, nullptr, true});
    auto q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 24, nq);
    bool head_major=std::getenv("HEAD_MAJOR");
    auto k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q5_0, 256, head_major?kv:4, head_major?4:kv);
    auto v = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, 256, head_major?kv:4, head_major?4:kv);
    const int mask_heads = head_mask ? 24 : 1;
    auto m = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv, nq, mask_heads);
    auto sinks = head_mask ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 24) : nullptr;
    auto op = ggml_flash_attn_ext(ctx, ggml_permute(ctx,q,0,2,1,3), head_major?k:ggml_permute(ctx,k,0,2,1,3),
                                  head_major?v:ggml_permute(ctx,v,0,2,1,3), m, 1.0f/16.0f, head_mask ? 2.0f : 0.0f, head_mask ? 9.0f : 0.0f);
    ggml_flash_attn_ext_add_sinks(op, sinks);
    ggml_prec_set_acc(op, GGML_PREC_F32);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,op);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx,be);
    if (!buf) return 1;
    fill(q); fill(k); fill(v);
    std::vector<ggml_fp16_t> mask(kv);
    if (sinks) {
        float sink_data[24];
        std::generate_n(sink_data, 24, sample);
        ggml_backend_tensor_set(sinks, sink_data, 0, sizeof(sink_data));
    }
    for (int h = 0; h < mask_heads; ++h) {
        for (int i = 0; i < nq; ++i) {
            std::fill(mask.begin(), mask.end(), 0);
            if (head_mask) {
                for (int j = 0; j < kv; ++j) {
                    const int region = (j / 16 + h * 5 + i / 32) % 11;
                    const float bias = region < 3 ? -INFINITY : ((i + 3*j + h) % 9 - 4) * 0.125f;
                    mask[j] = ggml_fp32_to_fp16(bias);
                }
            }
            if (explicit_mask) {
                for (int j=0;j<kv;++j) mask[j]=ggml_fp32_to_fp16(test_mask(j,i,kv,nq));
            }
            std::fill(mask.begin()+kv-nq+i+1, mask.end(), ggml_fp32_to_fp16(-INFINITY));
            if (std::getenv("MASK_EMPTY") && i==nq-1) std::fill(mask.begin(),mask.end(),ggml_fp32_to_fp16(-INFINITY));
            if (std::getenv("MASK_MIXED")) {
                int end = (i * 439 + 17) % kv;
                for (int j=0; j<kv; ++j) mask[j]=ggml_fp32_to_fp16(j<end ? (j%3 ? 0.f : -0.f) : -INFINITY);
                switch (i % 6) {
                    case 0: std::fill(mask.begin(),mask.end(),ggml_fp32_to_fp16(-INFINITY)); break;
                    case 1: std::fill(mask.begin(),mask.end(),ggml_fp32_to_fp16(0.f)); break;
                    case 2: mask[end/2]=ggml_fp32_to_fp16(0.125f); break;
                    case 3: mask[end/2]=ggml_fp32_to_fp16(-INFINITY); break;
                    case 4: mask[kv-1]=ggml_fp32_to_fp16(0.f); break;
                    default: break;
                }
            }
            ggml_backend_tensor_set(m, mask.data(), size_t(h*nq+i)*kv*2, kv*2);
        }
    }
    std::vector<double> times;
    for (int i = 0; i < nrep+1; i++) {
        ggml_backend_synchronize(be);
        auto t = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(be,graph) != GGML_STATUS_SUCCESS) return 1;
        ggml_backend_synchronize(be);
        if (i) times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());
    }
    std::vector<float> y(ggml_nelements(op));
    ggml_backend_tensor_get(op,y.data(),0,ggml_nbytes(op));
    std::ofstream out(argv[5],std::ios::binary);
    out.write(reinterpret_cast<char*>(y.data()),ggml_nbytes(op));
    if (!out) return 1;
    std::sort(times.begin(),times.end());
    std::printf("kv=%d nq=%d median_ms=%.4f reps=%d\n",kv,nq,times[nrep/2],nrep);
    ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);
}
