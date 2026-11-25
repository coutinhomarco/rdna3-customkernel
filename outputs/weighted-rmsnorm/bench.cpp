// Time the ggml RMS_NORM -> MUL graph on the target and near-miss shapes.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

using clock_type = std::chrono::steady_clock;

int main(int argc, char ** argv) try {
    if (argc != 3) {
        throw std::runtime_error("usage: bench OUTPUT SEED");
    }
    std::ofstream out(argv[1], std::ios::binary);
    auto be = ggml_backend_cuda_init(0);
    if (!be || !out) {
        throw std::runtime_error("could not initialize HIP or open the output file");
    }
    std::mt19937 rng(std::stoul(argv[2]));
    for (const int k : {5120, 4096}) {
        for (const int rows : {4, 5}) {
            auto ctx = ggml_init({8u<<20, nullptr, true});
            auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
            auto w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
            auto norm = ggml_rms_norm(ctx, x, 1e-6f);
            auto y = ggml_mul(ctx, norm, w);
            ggml_set_output(y);
            auto graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            auto buffer = ggml_backend_alloc_ctx_tensors(ctx, be);
            if (!buffer) {
                throw std::runtime_error("allocation failed");
            }
            std::vector<float> xv(k*rows), weights(k), yv(k*rows);
            for (int i = 0; i < k*rows; ++i) {
                float scale = i/k == 0 ? 0.f : (i/k == 1 ? 0.0001f : (i/k == 2 ? 32768.f : 1.f));
                xv[i] = scale * (int(rng()%65536)-32768)/4096.f;
            }
            for (float & v : weights) {
                v = (int(rng()%65536)-32768)/8192.f;
            }
            ggml_backend_tensor_set(x,xv.data(),0,ggml_nbytes(x));
            ggml_backend_tensor_set(w,weights.data(),0,ggml_nbytes(w));
            const auto compute = [&] {
                if (ggml_backend_graph_compute(be,graph) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("graph computation failed");
                }
            };
            std::vector<double> timings;
            for (int i=0; i<125; ++i) {
                auto start = clock_type::now();
                compute();
                ggml_backend_synchronize(be);
                auto stop = clock_type::now();
                if (i>=24) {
                    timings.push_back(std::chrono::duration<double,std::micro>(stop-start).count());
                }
            }
            std::sort(timings.begin(),timings.end());
            ggml_backend_tensor_get(y,yv.data(),0,ggml_nbytes(y));
            out.write(reinterpret_cast<const char *>(yv.data()),ggml_nbytes(y));
            if (!out) {
                throw std::runtime_error("could not save the full output");
            }
            std::printf("%d %d %.3f\n",k,rows,timings[timings.size()/2]);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(be);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
