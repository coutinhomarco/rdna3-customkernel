// Measure real GGUF weight projections through the ggml MUL_MAT graph on HIP.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

struct Shape {
    int k, rows;
};

struct Projection {
    ggml_context *        ctx;
    ggml_cgraph *         graph;
    ggml_tensor *         output;
    ggml_backend_buffer_t buffer;
    Shape                 shape;
    std::string           name;
    std::vector<double>   us;
};

int main(int argc, char ** argv) try {
    if (argc < 4) {
        throw std::runtime_error("usage: bench MODEL OUTPUT COLUMNS [TENSOR ...]");
    }
    const int cols = std::stoi(argv[3]);
    if (cols < 128 || cols > 512) {
        throw std::runtime_error("expected 128 to 512 query tokens");
    }
    ggml_context * metadata = nullptr;
    auto           index    = gguf_init_from_file(argv[1], { true, &metadata });
    std::ifstream  file(argv[1], std::ios::binary);
    std::ofstream  out(argv[2], std::ios::binary);
    auto           be = ggml_backend_cuda_init(0);
    if (!index || !file || !out || !be) {
        throw std::runtime_error("input, output or HIP initialization failed");
    }
    std::vector<Projection>    projections;
    const char *seed = std::getenv("GGML_BENCH_SEED");
    std::mt19937 rng(seed ? std::stoul(seed) : 9241);
    std::vector<ggml_tensor *> selected;
    if (argc > 4) {
        for (int arg = 4; arg < argc; ++arg) {
            auto * tensor = ggml_get_tensor(metadata, argv[arg]);
            if (!tensor || !ggml_is_matrix(tensor)) {
                throw std::runtime_error("requested matrix is unavailable");
            }
            selected.push_back(tensor);
        }
    } else {
        std::set<std::tuple<ggml_type, int64_t, int64_t>> seen;
        for (auto weight = ggml_get_first_tensor(metadata); weight; weight = ggml_get_next_tensor(metadata, weight)) {
            const std::string name = weight->name;
            if (!ggml_is_matrix(weight) || (name != "output.weight" && name != "fc.weight" &&
                                            name != "selector_hidden.weight" && name.rfind("blk.", 0) != 0)) {
                continue;
            }
            const auto t = weight->type;
            if (t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q5_K && t != GGML_TYPE_IQ4_XS && t != GGML_TYPE_IQ3_S &&
                t != GGML_TYPE_IQ3_XXS && t != GGML_TYPE_Q8_0) {
                continue;
            }
            if (!seen.emplace(t, weight->ne[0], weight->ne[1]).second) {
                continue;
            }
            selected.push_back(weight);
        }
    }
    if (selected.empty()) {
        throw std::runtime_error("model has no matching projection shapes");
    }
    for (auto * weight : selected) {
        Shape shape{ int(weight->ne[0]), int(weight->ne[1]) };
        auto  id    = gguf_find_tensor(index, weight->name);
        auto  ctx   = ggml_init({ 2u << 20, nullptr, true });
        auto  w     = ggml_dup_tensor(ctx, weight);
        auto  a     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shape.k, cols);
        auto  y     = ggml_mul_mat(ctx, w, a);
        auto  graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) {
            throw std::runtime_error("device allocation failed");
        }
        std::vector<unsigned char> raw(ggml_nbytes(w));
        file.seekg(gguf_get_data_offset(index) + gguf_get_tensor_offset(index, id));
        if (!file.read(reinterpret_cast<char *>(raw.data()), raw.size())) {
            throw std::runtime_error("weight read failed");
        }
        ggml_backend_tensor_set(w, raw.data(), 0, raw.size());
        std::vector<float> act(size_t(shape.k) * cols);
        for (float & x : act) {
            x = (int(rng() % 65536) - 32768) / 8192.f;
        }
        ggml_backend_tensor_set(a, act.data(), 0, ggml_nbytes(a));
        projections.push_back({ ctx, graph, y, buf, shape, weight->name, {} });
    }
    gguf_free(index);
    ggml_free(metadata);
    for (int round = 0; round < 47; ++round) {
        for (auto & p : projections) {
            auto start = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(be, p.graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("graph compute failed");
            }
            ggml_backend_synchronize(be);
            if (round >= 8) {
                p.us.push_back(
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            }
        }
    }
    for (auto & p : projections) {
        std::vector<float> v(ggml_nelements(p.output));
        ggml_backend_tensor_get(p.output, v.data(), 0, ggml_nbytes(p.output));
        out.write(reinterpret_cast<char *>(v.data()), ggml_nbytes(p.output));
        if (!out) {
            throw std::runtime_error("output write failed");
        }
        std::sort(p.us.begin(), p.us.end());
        std::printf("%s %s %d %d %.3f\n", p.name.c_str(), ggml_type_name(p.output->src[0]->type), p.shape.k,
                    p.shape.rows, p.us[p.us.size() / 2]);
        ggml_backend_buffer_free(p.buffer);
        ggml_free(p.ctx);
    }
    ggml_backend_free(be);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
