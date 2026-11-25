// Compare five-query IQ4_XS projections through the normal ggml MUL_MAT graph.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" bool rdna_bench_bind_iq4(const void *, const unsigned *, int, int, int);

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

// Copy, without requantization, all 136 bytes from each 256-weight block.
static std::vector<unsigned char> repack(const std::vector<unsigned char> & src, Shape shape, int mode) {
    std::vector<unsigned char> dst(src.size());
    const bool                 striped = mode % 2 == 0;
    const int                  panel   = (mode == 3 || mode == 4 || mode == 7 || mode == 8) ? 8 : 1;
    const int                  steps   = shape.k / 1024;
    size_t                     meta    = size_t(shape.rows) * steps * 512;
    for (int r = 0; r < shape.rows; ++r) {
        for (int s = 0; s < steps; ++s) {
            size_t segment = (size_t(r / panel) * steps + s) * panel + r % panel;
            for (int b = 0; b < 4; ++b) {
                const unsigned char * in = src.data() + ((size_t(r) * steps + s) * 4 + b) * 136;
                std::memcpy(dst.data() + meta + segment * 32 + 8 * b, in, 8);
                for (int g = 0; g < 8; ++g) {
                    for (int j = 0; j < 4; ++j) {
                        int lane = b * 8 + g;
                        int word = striped ? j * 32 + lane : lane * 4 + j;
                        std::memcpy(dst.data() + segment * 512 + 4 * word, in + 8 + 16 * g + 4 * j, 4);
                    }
                }
            }
        }
    }
    return dst;
}

int main(int argc, char ** argv) try {
    if (argc != 4) {
        throw std::runtime_error("usage: bench MODEL.gguf MODE OUTPUT.f32");
    }
    int mode = std::stoi(argv[2]);
    if (mode < 0 || mode > 8) {
        throw std::runtime_error("mode must be 0..8");
    }
    constexpr int      cols   = 5;
    std::vector<Shape> shapes = {
        { 5120,  6144  },
        { 5120,  10240 },
        { 17408, 5120  },
        { 5120,  17408 },
        { 6144,  5120  },
        { 5120,  12288 }
    };
    ggml_context * metadata = nullptr;
    auto           index    = gguf_init_from_file(argv[1], { true, &metadata });
    std::ifstream  file(argv[1], std::ios::binary);
    std::ofstream  out(argv[3], std::ios::binary);
    auto           be = ggml_backend_cuda_init(0);
    if (!index || !file || !out || !be) {
        throw std::runtime_error("input, output or HIP initialization failed");
    }
    std::vector<Projection> projections;
    std::mt19937            rng(9241);
    for (auto shape : shapes) {
        ggml_tensor * weight = nullptr;
        int64_t       id     = -1;
        for (auto t = ggml_get_first_tensor(metadata); t; t = ggml_get_next_tensor(metadata, t)) {
            if (t->type == GGML_TYPE_IQ4_XS && ggml_is_matrix(t) && t->ne[0] == shape.k && t->ne[1] == shape.rows) {
                weight = t;
                id     = gguf_find_tensor(index, t->name);
                break;
            }
        }
        if (!weight || id < 0) {
            throw std::runtime_error("model lacks required IQ4_XS tensor shape");
        }
        auto ctx    = ggml_init({ 2u << 20, nullptr, true });
        auto w      = ggml_dup_tensor(ctx, weight);
        auto a      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shape.k, cols);
        auto y      = ggml_mul_mat(ctx, w, a);
        auto packed = mode ? ggml_new_tensor_1d(ctx, GGML_TYPE_I8, ggml_nbytes(w)) : nullptr;
        auto graph  = ggml_new_graph(ctx);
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
        // In experimental modes the original is deliberately zero. A dispatch
        // fallback would produce zeros and be caught by the reference comparison.
        if (mode) {
            auto encoded = repack(raw, shape, mode);
            ggml_backend_tensor_set(packed, encoded.data(), 0, encoded.size());
            std::fill(raw.begin(), raw.end(), 0);
            if (!rdna_bench_bind_iq4(w->data, static_cast<unsigned *>(packed->data), mode, shape.k, shape.rows)) {
                throw std::runtime_error("packed tensor registration failed");
            }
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
    for (int round = 0; round < 105; ++round) {
        for (auto & p : projections) {
            auto start = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(be, p.graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("graph compute failed");
            }
            ggml_backend_synchronize(be);
            if (round >= 16) {
                p.us.push_back(
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            }
        }
    }
    rdna_bench_bind_iq4(nullptr, nullptr, 0, 0, 0);
    for (auto & p : projections) {
        std::vector<float> v(ggml_nelements(p.output));
        ggml_backend_tensor_get(p.output, v.data(), 0, ggml_nbytes(p.output));
        out.write(reinterpret_cast<char *>(v.data()), ggml_nbytes(p.output));
        if (!out) {
            throw std::runtime_error("output write failed");
        }
        std::sort(p.us.begin(), p.us.end());
        std::printf("%s %d %d %.3f\n", p.name.c_str(), p.shape.k, p.shape.rows, p.us[p.us.size() / 2]);
        ggml_backend_buffer_free(p.buffer);
        ggml_free(p.ctx);
    }
    ggml_backend_free(be);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
