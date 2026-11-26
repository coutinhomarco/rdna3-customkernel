#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

struct Fixture {
    ggml_tensor *state, *projected, *out;
};

static uint32_t word(uint32_t i, uint32_t seed) {
    i = (i + seed) * 0x9e3779b9u;
    return (i ^ (i >> 17)) * 0x85ebca6bu;
}

static void run(ggml_backend_t gpu, int tokens, int rows, int padding, int nodes, int seed) {
    auto ctx = ggml_init({8U << 20, nullptr, true});
    auto graph = ggml_new_graph_custom(ctx, 2048, false);
    std::vector<Fixture> cases;
    for (int idx = 0; idx < nodes; ++idx) {
        auto state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, rows);
        auto projected = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows + padding, tokens);
        auto view = ggml_view_2d(ctx, projected, rows, tokens, projected->nb[1], 0);
        auto out = ggml_concat(ctx, state, ggml_transpose(ctx, view), 0);
        ggml_build_forward_expand(graph, out);
        cases.push_back({state, projected, out});
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf) throw std::runtime_error("device allocation failed");
    for (int i = 0; i < nodes; ++i) {
        std::vector<uint32_t> state(rows * 3), x((rows + padding) * tokens);
        for (size_t j = 0; j < state.size(); ++j) state[j] = word(j, seed + 2*i);
        for (size_t j = 0; j < x.size(); ++j) x[j] = word(j, seed + 2*i + 1);
        ggml_backend_tensor_set(cases[i].state, state.data(), 0, state.size()*4);
        ggml_backend_tensor_set(cases[i].projected, x.data(), 0, x.size()*4);
    }
    std::vector<double> times;
    for (int rep = 0; rep < 44; ++rep) {
        auto start = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("graph compute failed");
        ggml_backend_synchronize(gpu);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (rep >= 7) times.push_back(us / nodes);
    }
    for (int i = 0; i < nodes; ++i) {
        std::vector<uint32_t> actual(rows * (3 + tokens));
        ggml_backend_tensor_get(cases[i].out, actual.data(), 0, actual.size()*4);
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < 3 + tokens; ++col) {
                uint32_t expected = col < 3 ? word(3*row + col, seed + 2*i) :
                    word((col - 3)*(rows + padding) + row, seed + 2*i + 1);
                if (actual[(3 + tokens)*row + col] != expected)
                    throw std::runtime_error("concatenated output differs from CPU");
            }
        }
    }
    std::sort(times.begin(), times.end());
    std::printf("%d %d %d %d %.5f\n",tokens,rows,padding,nodes,times[times.size()/2]);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char **argv) try {
    if (argc != 2) return 2;
    int seed = std::stoi(argv[1]);
    auto gpu = ggml_backend_cuda_init(0);
    if (!gpu) return 1;
    for (int tokens : {4,5}) run(gpu, tokens, 10240, 0, 48, seed);
    run(gpu, 4, 10239, 0, 3, seed);
    run(gpu, 5, 10240, 7, 3, seed);
    run(gpu, 6, 10240, 0, 3, seed);
    ggml_backend_free(gpu);
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
