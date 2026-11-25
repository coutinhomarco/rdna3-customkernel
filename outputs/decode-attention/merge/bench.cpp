// Deterministic inputs match the ggml attention benchmark in ../vulkan-fast-128/bench.
#include "ggml.h"
#include "mask.hpp"
#include "native.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

extern int rdna_bench_merge_mode;
hipError_t rdna_bench_finish(float *, float *, float *, float *, float *, int, int);

static void check(hipError_t err) {
    if (err != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(err));
    }
}

struct Staging {
    void * ptr = nullptr;
    size_t capacity;

    explicit Staging(size_t size) : capacity(size) { check(hipHostMalloc(&ptr, size)); }

    ~Staging() { (void) hipHostFree(ptr); }
};

template <class T> struct Buffer {
    T * ptr = nullptr;

    explicit Buffer(size_t n) { check(hipMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T))); }

    ~Buffer() { (void) hipFree(ptr); }

    void copy(Staging & staging, const void * src, size_t bytes, size_t offset = 0) {
        if (bytes > staging.capacity) {
            throw std::runtime_error("staging overflow");
        }
        std::memcpy(staging.ptr, src, bytes);
        check(hipMemcpy(reinterpret_cast<uint8_t *>(ptr) + offset, staging.ptr, bytes, hipMemcpyHostToDevice));
    }

    Buffer(const Buffer &) = delete;
};

static uint32_t state = 0x490d17;

static float sample() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (int(state & 65535) - 32768) * (1.0f / 8192);
}

static void quantized(Staging & staging, Buffer<uint8_t> & dst, ggml_type type, int n) {
    size_t               stride = ggml_row_size(type, 256);
    std::vector<float>   floats(256 * 256);
    std::vector<uint8_t> bytes(stride * 256);
    for (int row = 0; row < 4 * n; row += 256) {
        int rows = std::min(4 * n - row, 256);
        std::generate_n(floats.data(), rows * 256, sample);
        size_t size = ggml_quantize_chunk(type, floats.data(), bytes.data(), 0, rows, 256, nullptr);
        if (size != stride * rows) {
            throw std::runtime_error("quantized stride mismatch");
        }
        dst.copy(staging, bytes.data(), size, row * stride);
    }
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
int main(int argc, char ** argv) try {
    if (argc != 6) {
        std::cerr << "usage: bench KV QUERIES REPETITIONS OUTPUT.f32 GPU_ID\n";
        return 2;
    }
    int n = std::stoi(argv[1]), nq = std::stoi(argv[2]), reps = std::stoi(argv[3]), device = std::stoi(argv[5]);
    if (n < 1 || n > 131072 || nq < 1 || nq > 8 || nq > n || reps < 1) {
        return 2;
    }
    check(hipSetDevice(device));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, device));
    if (std::string(prop.gcnArchName).find("gfx1100") != 0 || prop.warpSize != 32) {
        return 2;
    }
    auto ctx = ggml_init({ 1048576, nullptr, true });
    if (!ctx) {
        return 1;
    }
    size_t             elements = size_t(24) * nq * 256;
    Staging            staging(std::max({ elements * 4, size_t(176 * 256), size_t(n) * nq * 2 }));
    Buffer<float>      q(elements), out(elements);
    Buffer<uint8_t>    k(size_t(n) * 4 * 176), v(size_t(n) * 4 * 144);
    std::vector<float> cpu(elements);
    std::generate(cpu.begin(), cpu.end(), sample);
    q.copy(staging, cpu.data(), elements * 4);
    quantized(staging, k, GGML_TYPE_Q5_0, n);
    quantized(staging, v, GGML_TYPE_Q4_0, n);
    bool             explicit_mask = std::getenv("RDNA_TEST_MASK") != nullptr;
    Buffer<_Float16> mask(explicit_mask ? size_t(n) * nq : 1);
    if (explicit_mask) {
        std::vector<_Float16> bias(size_t(n) * nq);
        for (int t = 0; t < nq; ++t) {
            for (int j = 0; j < n; ++j) {
                bias[size_t(t) * n + j] = static_cast<_Float16>(std::getenv("RDNA_EMPTY_ROW") && t == nq - 1 ?
                                                                    -std::numeric_limits<float>::infinity() :
                                                                    test_mask(j, t, n, nq));
            }
        }
        mask.copy(staging, bias.data(), bias.size() * sizeof(_Float16));
    }
    ggml_free(ctx);
    int           max_splits = rdna_split_count(n, nq);
    int           groups     = (max_splits + 63) / 64;
    Buffer<float> partial(elements * max_splits), stats(size_t(nq) * 24 * max_splits * 2);
    Buffer<float> middle(elements * groups), midstats(size_t(nq) * 24 * groups * 2);
    hipEvent_t    begin, end;
    check(hipEventCreate(&begin));
    check(hipEventCreate(&end));
    std::cout << std::fixed << std::setprecision(6);
    const int modes[] = { 0, 1, 2, 3, 4, 5, 0, 5, 4, 3, 2, 1, 0 };
    for (int round = 0; round < 13; ++round) {
        rdna_bench_merge_mode = modes[round];
        check(hipMemset(partial.ptr, 0xff, elements * max_splits * sizeof(float)));
        check(hipMemset(stats.ptr, 0xff, size_t(nq) * 24 * max_splits * 2 * sizeof(float)));
        check(hipMemset(middle.ptr, 0xff, elements * groups * sizeof(float)));
        check(hipMemset(midstats.ptr, 0xff, size_t(nq) * 24 * groups * 2 * sizeof(float)));
        check(hipMemset(out.ptr, 0xff, elements * sizeof(float)));
        RdnaAttention in{ q.ptr,     k.ptr,   v.ptr,    explicit_mask ? mask.ptr : nullptr,
                          n,         nq,      24 * 256, 256,
                          4 * 176,   176,     4 * 144,  144,
                          size_t(n), 1.f / 16 };
        if (std::getenv("RDNA_HEAD_MAJOR")) {
            in.k_token = 176;
            in.k_head  = size_t(n) * 176;
            in.v_token = 144;
            in.v_head  = size_t(n) * 144;
        }
        bool merge_only = std::getenv("RDNA_MERGE_ONLY") != nullptr;
        if (merge_only) {
            check(rdna_decode(in, out.ptr, partial.ptr, stats.ptr, middle.ptr, midstats.ptr, nullptr));
        }
        auto run = [&] {
            if (merge_only) {
                check(rdna_bench_finish(out.ptr, partial.ptr, stats.ptr, middle.ptr, midstats.ptr, max_splits, nq));
            } else {
                check(rdna_decode(in, out.ptr, partial.ptr, stats.ptr, middle.ptr, midstats.ptr, nullptr));
            }
        };
        for (int i = 0; i < 3; ++i) {
            run();
        }
        check(hipDeviceSynchronize());
        std::vector<double> gpu, wall;
        for (int i = 0; i < reps; ++i) {
            auto start = std::chrono::steady_clock::now();
            check(hipEventRecord(begin, nullptr));
            run();
            check(hipEventRecord(end, nullptr));
            check(hipEventSynchronize(end));
            wall.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            float ms;
            check(hipEventElapsedTime(&ms, begin, end));
            gpu.push_back(ms);
        }
        check(hipMemcpy(staging.ptr, out.ptr, elements * 4, hipMemcpyDeviceToHost));
        std::memcpy(cpu.data(), staging.ptr, elements * 4);
        std::string   path = std::string(argv[4]) + "." + std::to_string(round);
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<char *>(cpu.data()), elements * 4);
        if (!file) {
            throw std::runtime_error("write failed");
        }
        std::cout << round << " " << modes[round] << " " << n << " " << nq << " " << median(gpu) << " " << median(wall)
                  << std::endl;
    }
    check(hipEventDestroy(begin));
    check(hipEventDestroy(end));
} catch (const std::exception & err) {
    std::cerr << err.what() << '\n';
    return 1;
}
