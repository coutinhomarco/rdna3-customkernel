#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct Pair {
    int          layer;
    const char * left;
    const char * right;
    bool         shared;
};

struct Case {
    std::string           name, types;
    ggml_context *        ctx;
    ggml_cgraph *         graph;
    ggml_tensor *         left, *right;
    ggml_backend_buffer_t buffer;
    std::vector<double>   times;
};
int main(int argc, char ** argv) try {
    if (argc != 5) {
        throw std::runtime_error("usage: bench MODEL OUTPUT COLUMNS SEED");
    }
    const int cols = std::stoi(argv[3]);
    if (cols != 4 && cols != 5) {
        throw std::runtime_error("expected four or five query columns");
    }
    std::mt19937   rng(std::stoul(argv[4]));
    ggml_context * meta    = nullptr;
    auto           index   = gguf_init_from_file(argv[1], { true, &meta });
    auto           backend = ggml_backend_cuda_init(0);
    std::ifstream  model(argv[1], std::ios::binary);
    std::ofstream  output(argv[2], std::ios::binary);
    if (!index || !backend || !model || !output) {
        throw std::runtime_error("initialization failed");
    }
    std::vector<Case> cases;
    for (const Pair spec : {
             Pair{ 0,  "ssm_alpha", "ssm_beta",  true  },
             { 0,  "attn_qkv",  "attn_gate", true  },
             { 0,  "ffn_gate",  "ffn_up",    true  },
             { 1,  "ffn_gate",  "ffn_up",    true  },
             { 2,  "ffn_gate",  "ffn_up",    true  },
             { 7,  "attn_k",    "attn_v",    true  },
             { 11, "attn_q",    "attn_v",    true  },
             { 0,  "ssm_alpha", "ssm_beta",  false },
             { 2,  "ffn_gate",  "ffn_up",    false }
    }) {
        auto weight_name = [&](const char * member) {
            return "blk." + std::to_string(spec.layer) + "." + member + ".weight";
        };
        auto         ctx = ggml_init({ 2u << 20, nullptr, true });
        const auto * wa  = ggml_get_tensor(meta, weight_name(spec.left).c_str());
        const auto * wb  = ggml_get_tensor(meta, weight_name(spec.right).c_str());
        if (!wa || !wb || wa->ne[0] != wb->ne[0]) {
            throw std::runtime_error("invalid tensor pair");
        }
        auto a = ggml_dup_tensor(ctx, wa);
        auto b = ggml_dup_tensor(ctx, wb);
        ggml_set_name(a, wa->name);
        ggml_set_name(b, wb->name);
        auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, wa->ne[0], cols);
        ggml_set_input(x);
        auto z = spec.shared ? x : ggml_dup_tensor(ctx, x);
        if (!spec.shared) {
            ggml_set_input(z);
        }
        auto left  = ggml_mul_mat(ctx, a, x);
        auto right = ggml_mul_mat(ctx, b, z);
        ggml_set_output(left);
        ggml_set_output(right);
        auto graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, left);
        ggml_build_forward_expand(graph, right);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            throw std::runtime_error("allocation failed");
        }
        for (auto w : { a, b }) {
            const auto                 id = gguf_find_tensor(index, ggml_get_name(w));
            std::vector<unsigned char> data(ggml_nbytes(w));
            model.seekg(gguf_get_data_offset(index) + gguf_get_tensor_offset(index, id));
            if (!model.read(reinterpret_cast<char *>(data.data()), data.size())) {
                throw std::runtime_error("weight read failed");
            }
            ggml_backend_tensor_set(w, data.data(), 0, data.size());
        }
        for (auto act : { x, z }) {
            std::vector<float> values(ggml_nelements(act));
            for (auto & v : values) {
                v = (int(rng() % 65536) - 32768) / 8192.f;
            }
            ggml_backend_tensor_set(act, values.data(), 0, ggml_nbytes(act));
            if (spec.shared) {
                break;
            }
        }
        cases.push_back(
            { std::to_string(spec.layer) + "." + spec.left + "+" + spec.right + (spec.shared ? ".shared" : ".distinct"),
              std::string(ggml_type_name(a->type)) + "+" + ggml_type_name(b->type),
              ctx,
              graph,
              left,
              right,
              buf,
              {} });
    }
    gguf_free(index);
    ggml_free(meta);
    for (int trial = 0; trial < 87; ++trial) {
        for (auto & c : cases) {
            auto start = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(backend, c.graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("graph failed");
            }
            ggml_backend_synchronize(backend);
            if (trial >= 16) {
                c.times.push_back(
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            }
        }
    }
    for (auto & c : cases) {
        for (auto result : { c.left, c.right }) {
            std::vector<float> values(ggml_nelements(result));
            ggml_backend_tensor_get(result, values.data(), 0, ggml_nbytes(result));
            output.write(reinterpret_cast<const char *>(values.data()), ggml_nbytes(result));
        }
        std::sort(c.times.begin(), c.times.end());
        std::printf("%s %s %ld %ld %.3f\n", c.name.c_str(), c.types.c_str(), long(c.left->ne[0]), long(c.right->ne[0]),
                    c.times[c.times.size() / 2]);
        ggml_backend_buffer_free(c.buffer);
        ggml_free(c.ctx);
    }
    output.close();
    if (!output) {
        throw std::runtime_error("write failed");
    }
    ggml_backend_free(backend);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
