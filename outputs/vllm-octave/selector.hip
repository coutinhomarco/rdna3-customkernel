#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>

namespace {
struct Q4K {
    __half d, dmin;
    uint8_t scales[12];
    uint8_t codes[128];
};
static_assert(sizeof(Q4K) == 144);

__device__ __forceinline__ float decode(const Q4K &b, int group, int q) {
    const unsigned s = group < 4 ? b.scales[group] & 63 :
        (b.scales[group + 4] & 15) | ((b.scales[group - 4] >> 6) << 4);
    const unsigned m = group < 4 ? b.scales[group + 4] & 63 :
        (b.scales[group + 4] >> 4) | ((b.scales[group] >> 6) << 4);
    const float value = (__half2float(b.d) * s) * q - __half2float(b.dmin) * m;
    return float(hip_bfloat16(value));
}

// A wave32 evaluates one predecessor/successor pair. Each lane reads the
// low and high nibbles of the same byte at each of four contiguous offsets.
template<class I, class A>
__global__ void score(const Q4K *pre, const Q4K *suc, const I *ids, const float *unary,
                      const hip_bfloat16 *hidden, const A *anchors, float *out,
                      int steps, int vocab, int64_t anchor_stride) {
    int lane = threadIdx.x & 31;
    int edge = blockIdx.x * 4 + threadIdx.x / 32;
    int pos = blockIdx.y, step = pos % steps;
    int i = edge / 16, j = edge % 16;
    int p = step ? int(ids[(pos - 1) * 16 + i]) :
        min(max(int(anchors[(pos / steps) * anchor_stride]), 0), vocab - 1);
    int s = int(ids[pos * 16 + j]);
    float sum = 0;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int q1 = pre[p].codes[g * 32 + lane], q2 = suc[s].codes[g * 32 + lane];
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            int k = 2*g + hi, bit = 4*hi;
            float a = decode(pre[p],k,(q1 >> bit) & 15);
            float b = decode(suc[s],k,(q2 >> bit) & 15);
            float h = float(hidden[pos*256 + 32*k + lane]);
            sum = fmaf(float(hip_bfloat16(a*h)),b,sum);
        }
    }
    #pragma unroll
    for (int d=16; d; d>>=1) sum += __shfl_down(sum,d,32);
    if (!lane) out[pos*256 + edge] = sum + unary[pos*16+j];
}
}
extern "C" int score_q4(const void *pre, const void *suc, const void *ids, const float *unary,
                        const void *hidden, const void *anchor, float *out, int reqs, int steps,
                        int vocab, int i64, int a64, int64_t stride, hipStream_t stream) {
    if (reqs==0 || steps==0) return 0;
    const dim3 grid(64,reqs*steps);
    #define RUN(I,A) hipLaunchKernelGGL((score<I,A>),grid,dim3(128),0,stream, \
           static_cast<const Q4K*>(pre),static_cast<const Q4K*>(suc),static_cast<const I*>(ids), \
           unary,static_cast<const hip_bfloat16*>(hidden),static_cast<const A*>(anchor), \
           out,steps,vocab,stride)
    if (i64 && a64) { RUN(int64_t,int64_t); }
    else if (i64) { RUN(int64_t,int32_t); }
    else if (a64) { RUN(int32_t,int64_t); }
    else { RUN(int32_t,int32_t); }
    #undef RUN
    return int(hipGetLastError());
}
