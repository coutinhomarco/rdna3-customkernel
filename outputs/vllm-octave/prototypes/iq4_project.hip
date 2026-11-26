// IQ4_XS small-batch projection for gfx1100. One wave owns one output row
// and shares each decoded weight word across up to five target token columns.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace {
struct IQ4XS {
    __half d;
    uint16_t high;
    uint8_t low[4];
    uint8_t values[128];
};
static_assert(sizeof(IQ4XS) == 136);
constexpr unsigned bytes(int a, int b, int c, int d) {
    return unsigned(uint8_t(a)) | (unsigned(uint8_t(b)) << 8) |
        (unsigned(uint8_t(c)) << 16) | (unsigned(uint8_t(d)) << 24);
}
__device__ __forceinline__ unsigned lookup(unsigned indices) {
    unsigned select = indices & 0x07070707;
    unsigned lo = __builtin_amdgcn_perm(bytes(-49,-35,-22,-10),bytes(-127,-104,-83,-65),select);
    unsigned hi = __builtin_amdgcn_perm(bytes(53,69,89,113),bytes(1,13,25,38),select);
    return __builtin_amdgcn_perm(hi,lo,0x03020100 | ((indices & 0x08080808) >> 1));
}
// Preserve the plugin's Q8_1 scale rounding and per-32-feature quantization.
__global__ void pack_activations(const hip_bfloat16* x, unsigned* packed, int width) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int lane = threadIdx.x % 32;
    float value = float(x[blockIdx.y * width + i]);
    float peak = fabsf(value);
    #pragma unroll
    for (int d=16; d; d>>=1) peak = fmaxf(peak,__shfl_xor(peak,d,32));
    float scale = peak / 127.f;
    unsigned word = unsigned(peak ? int(roundf(value / scale)) : 0) & 255;
    word |= __shfl_down(word,1,32) << 8;
    word |= __shfl_down(word,2,32) << 16;
    unsigned* tile = packed + ((blockIdx.y * width + i) / 1024) * 288;
    int group = (i / 32) % 32;
    if ((lane & 3) == 0) tile[(lane/16*32 + group)*4 + (lane/4)%4] = word;
    if (!lane) tile[256+group] = __float_as_uint(__half2float(__float2half(scale)));
}
template<int tokens>
__global__ __launch_bounds__(128) void project(const IQ4XS* weights, const unsigned* packed,
                                              hip_bfloat16* y, int tiles, int rows) {
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int group = lane % 8;
    float sums[tokens]{};
    for (int tile=0; tile<tiles; ++tile) {
        const IQ4XS& b = weights[(row*tiles + tile)*4 + lane/8];
        int scale = int(((b.low[group/2] >> (4*(group%2))) & 15) |
                        (((b.high >> (2*group)) & 3) << 4)) - 32;
        unsigned q[4],lo[4],hi[4];
        __builtin_memcpy(q,b.values+16*group,16);
        #pragma unroll
        for (int j=0; j<4; ++j) { lo[j]=lookup(q[j]); hi[j]=lookup(q[j]>>4); }
        #pragma unroll
        for (int t=0; t<tokens; ++t) {
            const unsigned* a = packed+(t*tiles+tile)*288;
            unsigned lower[4],upper[4];
            __builtin_memcpy(lower,a+4*lane,16);
            __builtin_memcpy(upper,a+128+4*lane,16);
            int acc=0;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                acc=__builtin_amdgcn_sudot4(true,lo[j],true,lower[j],acc,false);
                acc=__builtin_amdgcn_sudot4(true,hi[j],true,upper[j],acc,false);
            }
            sums[t] += (__half2float(b.d)*__uint_as_float(a[256+lane])) * float(acc*scale);
        }
    }
    #pragma unroll
    for (int t=0; t<tokens; ++t) {
        float s=sums[t];
        #pragma unroll
        for (int d=16; d; d>>=1) s+=__shfl_down(s,d,32);
        if (!lane) y[t*rows+row]=hip_bfloat16(s);
    }
}
}
extern "C" int iq4_project(const void* w, const void* x, unsigned* scratch, void* y,
                           int tokens,int width,int rows,hipStream_t stream) {
    if (width%1024 || rows%4 || tokens<1 || tokens>5) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(pack_activations,dim3(width/256,tokens),dim3(256),0,stream,
                      static_cast<const hip_bfloat16*>(x),scratch,width);
    #define RUN(N) case N: hipLaunchKernelGGL(project<N>,dim3(rows/4),dim3(128),0,stream, \
          static_cast<const IQ4XS*>(w),scratch,static_cast<hip_bfloat16*>(y),width/1024,rows); break
    switch(tokens) { RUN(1); RUN(2); RUN(3); RUN(4); RUN(5); }
    #undef RUN
    return int(hipGetLastError());
}
