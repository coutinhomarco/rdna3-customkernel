// Stream the target output.weight bytes through the shader cores on gfx1100.
#include "ggml.h"
#include "gguf.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

static constexpr int threads = 128;
static constexpr size_t matrix_bytes = 874086400;
static constexpr size_t vectors = matrix_bytes / sizeof(uint4);

static void check(hipError_t result) {
    if (result != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(result));
    }
}

template<int loads>
__global__ static void stream_weights(const uint4 * input, uint32_t * sums) {
    const unsigned first = blockIdx.x * threads * loads + threadIdx.x;
    unsigned value = 0;
#pragma unroll
    for (int i = 0; i < loads; ++i) {
        const uint4 v = input[first + i * threads];
        value ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    for (int offset = 16; offset; offset /= 2) {
        value ^= __shfl_xor(value, offset, 32);
    }
    if (threadIdx.x % 32 == 0) {
        sums[(blockIdx.x * threads + threadIdx.x) / 32] = value;
    }
}

template<int loads>
static void measure(const std::vector<uint4> & host, uint4 * input, uint32_t * output) {
    static_assert(vectors % (threads * loads) == 0);
    constexpr int blocks = vectors / (threads * loads);
    const auto launch = [&]() { stream_weights<loads><<<blocks, threads>>>(input, output); };
    for (int i = 0; i < 8; ++i) {
        launch();
    }
    hipEvent_t begin, end;
    check(hipEventCreate(&begin));
    check(hipEventCreate(&end));
    constexpr int passes = 32;
    for (int sample = 0; sample < 7; ++sample) {
        check(hipEventRecord(begin));
        for (int i = 0; i < passes; ++i) {
            launch();
        }
        check(hipGetLastError());
        check(hipEventRecord(end));
        check(hipEventSynchronize(end));
        float ms = 0;
        check(hipEventElapsedTime(&ms, begin, end));
        std::printf("%d %d %.6f %.3f\n", loads, sample, ms / passes, matrix_bytes * passes / (ms * 1e6));
    }
    check(hipEventDestroy(begin));
    check(hipEventDestroy(end));
    std::vector<uint32_t> observed(blocks * threads / 32);
    check(hipMemcpy(observed.data(), output, observed.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    for (int block = 0; block < blocks; ++block) {
        for (int wave = 0; wave < threads / 32; ++wave) {
            uint32_t expected = 0;
            for (int i = 0; i < loads; ++i) {
                for (int lane = 0; lane < 32; ++lane) {
                    const uint4 v = host[(block * loads + i) * threads + wave * 32 + lane];
                    expected ^= v.x ^ v.y ^ v.z ^ v.w;
                }
            }
            if (expected != observed[block * (threads / 32) + wave]) {
                throw std::runtime_error("GPU checksum differed from CPU");
            }
        }
    }
}

int main(int argc, char **argv) try {
    if (argc != 2) {
        throw std::runtime_error("usage: stream TARGET_GGUF");
    }
    ggml_context *meta = nullptr;
    auto index = gguf_init_from_file(argv[1], {true, &meta});
    if (!index) {
        throw std::runtime_error("could not open GGUF file");
    }
    auto weight = ggml_get_tensor(meta, "output.weight");
    if (!weight || weight->type != GGML_TYPE_Q5_K || weight->ne[0] != 5120 ||
        weight->ne[1] != 248320 || ggml_nbytes(weight) != matrix_bytes) {
        throw std::runtime_error("unexpected output.weight");
    }
    auto id = gguf_find_tensor(index, "output.weight");
    std::ifstream file(argv[1], std::ios::binary);
    file.seekg(gguf_get_data_offset(index) + gguf_get_tensor_offset(index, id));
    std::vector<uint4> host(vectors);
    if (!file.read(reinterpret_cast<char *>(host.data()), matrix_bytes)) {
        throw std::runtime_error("truncated output.weight");
    }
    gguf_free(index);
    ggml_free(meta);
    uint4 *input;
    uint32_t *output;
    check(hipMalloc(&input, matrix_bytes));
    check(hipMalloc(&output, (vectors / (4 * 32)) * sizeof(*output)));
    check(hipMemcpy(input, host.data(), matrix_bytes, hipMemcpyHostToDevice));
    measure<4>(host, input, output);
    measure<8>(host, input, output);
    measure<8>(host, input, output);
    measure<4>(host, input, output);
    check(hipFree(output));
    check(hipFree(input));
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
