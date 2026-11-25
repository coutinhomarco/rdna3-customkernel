// Compare the normal ggml TOP_K graph with an independent CPU top-16 oracle.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

static uint32_t ordered(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits ^ ((bits >> 31) ? ~uint32_t(0) : 0x80000000U);
}

static void check(ggml_backend_t gpu, int cols, int rows) {
    constexpr int k      = 16;
    auto          ctx    = ggml_init({ 2u << 20, nullptr, true });
    auto          input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
    auto          output = ggml_top_k(ctx, input, k);
    auto          graph  = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buffer) {
        throw std::runtime_error("GPU allocation failed");
    }
    std::mt19937       rng(87);
    std::vector<float> src(size_t(rows) * cols);
    std::vector<int>   ids(cols), actual(size_t(rows) * k);
    for (int pattern = 0; pattern < 4; ++pattern) {
        for (int row = 0; row < rows; ++row) {
            float * data = src.data() + size_t(row) * cols;
            for (int i = 0; i < cols; ++i) {
                if (pattern == 0) {
                    data[i] = float(int(rng() % 2000001) - 1000000);
                }
                if (pattern == 1) {
                    data[i] = float((i + row) % 23);
                }
                if (pattern == 2) {
                    data[i] = (i % 5 == 0) ? 0.f : -0.f;
                }
                if (pattern == 3) {
                    data[i] = -std::numeric_limits<float>::infinity();
                }
            }
            if (pattern == 3) {
                for (int i = 0; i < 10; ++i) {
                    data[cols - 1 - 1025 * i] = std::numeric_limits<float>::infinity();
                }
                data[cols - 2] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        ggml_backend_tensor_set(input, src.data(), 0, ggml_nbytes(input));
        std::vector<double> samples;
        const int           repeats = pattern == 0 ? 67 : 1;
        for (int i = 0; i < repeats; ++i) {
            const auto begin = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("graph failed");
            }
            ggml_backend_synchronize(gpu);
            if (i >= 10) {
                samples.push_back(
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count());
            }
        }
        ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
        for (int row = 0; row < rows; ++row) {
            const float * data = src.data() + size_t(row) * cols;
            std::iota(ids.begin(), ids.end(), 0);
            std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
                const uint32_t x = ordered(data[a]), y = ordered(data[b]);
                return x == y ? a < b : x > y;
            });
            std::sort(ids.begin(), ids.begin() + k);
            auto first = actual.begin() + row * k;
            std::sort(first, first + k);
            if (!std::equal(first, first + k, ids.begin())) {
                std::fprintf(stderr, "top-16 mismatch: cols=%d rows=%d row=%d pattern=%d\n", cols, rows, row, pattern);
                throw std::runtime_error("incorrect candidate set");
            }
        }
        if (!samples.empty()) {
            std::sort(samples.begin(), samples.end());
            std::printf("%d %d %.3f\n", cols, rows, samples[samples.size() / 2]);
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() try {
    auto gpu = ggml_backend_cuda_init(0);
    if (!gpu) {
        throw std::runtime_error("HIP device unavailable");
    }
    for (const auto shape : {
             std::pair{ 32768,   1 },
             { 65539,   3 },
             { 248320,  5 },
             { 248321,  8 },
             { 1048576, 1 }
    }) {
        check(gpu, shape.first, shape.second);
    }
    ggml_backend_free(gpu);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
