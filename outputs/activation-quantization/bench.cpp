// Time uncoupled Q8_1 quantization launches in a HIP graph and save every output byte.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

void quantize_row_q8_1_cuda(const float *,
                            void *,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t,
                            hipStream_t);

static void check(hipError_t err) {
    if (err != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(err));
    }
}

struct Shape {
    int width, stride, padded, cols;
};
int main(int argc, char ** argv) try {
    if (argc != 3) {
        throw std::runtime_error("usage: bench OUTPUT SEED");
    }
    std::mt19937  rng(std::stoul(argv[2]));
    std::ofstream out(argv[1], std::ios::binary);
    if (!out) {
        throw std::runtime_error("cannot create output");
    }
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    hipEvent_t begin, end;
    check(hipEventCreate(&begin));
    check(hipEventCreate(&end));
    std::vector<Shape> shapes;
    for (int k : { 5120, 6144, 17408, 4096, 25600 }) {
        for (int c : { 4, 5 }) {
            shapes.push_back({ k, k, k, c });
        }
    }
    shapes.push_back({ 96, 112, 96, 4 });
    shapes.push_back({ 128, 136, 128, 5 });
    shapes.push_back({ 93, 96, 128, 4 });
    shapes.push_back({ 5120, 5120, 5120, 1 });
    for (auto s : shapes) {
        std::vector<float> in(s.stride * s.cols);
        for (size_t k = 0; k < in.size(); ++k) {
            const int   group = k / 32 % 11;
            const float f     = (int(rng() % 65536) - 32768) / 16384.f;
            if (group == 0) {
                in[k] = k % 2 ? 0.f : -0.f;
            } else if (group == 1) {
                in[k] = k % 32 == 0 ? 127.f : std::floor(f * 62.f) + 0.5f;
            } else {
                in[k] = std::ldexp(f, group - 6);
            }
        }
        float * x;
        void *  y;
        check(hipMalloc(&x, in.size() * sizeof(float)));
        const size_t bytes = static_cast<size_t>(s.padded / 32) * s.cols * 36;
        check(hipMalloc(&y, bytes));
        check(hipMemcpy(x, in.data(), in.size() * sizeof(float), hipMemcpyHostToDevice));
        auto run = [&] {
            quantize_row_q8_1_cuda(x, y, s.width, s.stride, s.stride * s.cols, s.stride * s.cols, s.padded, s.cols, 1,
                                   1, stream);
        };
        run();
        check(hipStreamSynchronize(stream));
        hipGraph_t graph;
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        constexpr int calls = 64;
        for (int n = 0; n < calls; ++n) {
            run();
        }
        check(hipStreamEndCapture(stream, &graph));
        hipGraphExec_t replay;
        check(hipGraphInstantiateWithFlags(&replay, graph, 0));
        std::vector<double> samples;
        for (int trial = 0; trial < 22; ++trial) {
            check(hipEventRecord(begin, stream));
            check(hipGraphLaunch(replay, stream));
            check(hipEventRecord(end, stream));
            check(hipEventSynchronize(end));
            float ms;
            check(hipEventElapsedTime(&ms, begin, end));
            if (trial >= 5) {
                samples.push_back(ms * 1000. / calls);
            }
        }
        std::vector<char> block(bytes);
        check(hipMemcpy(block.data(), y, bytes, hipMemcpyDeviceToHost));
        out.write(block.data(), block.size());
        std::sort(samples.begin(), samples.end());
        std::printf("%d %d %d %d %.6f\n", s.width, s.stride, s.padded, s.cols, samples[samples.size() / 2]);
        check(hipGraphExecDestroy(replay));
        check(hipGraphDestroy(graph));
        check(hipFree(y));
        check(hipFree(x));
    }
    check(hipEventDestroy(end));
    check(hipEventDestroy(begin));
    check(hipStreamDestroy(stream));
    out.close();
    if (!out) {
        throw std::runtime_error("output write failed");
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
