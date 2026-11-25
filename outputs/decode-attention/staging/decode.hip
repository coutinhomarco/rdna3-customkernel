// Native gfx1100 attention for contiguous token-major Q5_0 K and Q4_0 V.
// One workgroup handles a group of query heads and a contiguous KV partition.
#include "native.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

#ifdef RDNA_PIPELINE_BENCH
int rdna_bench_pipeline_mode = 0;
#endif
namespace {
using H         = _Float16;
using H4        = H __attribute__((ext_vector_type(4)));
using H16       = H __attribute__((ext_vector_type(16)));
using F8        = float __attribute__((ext_vector_type(8)));
constexpr int D = 256, heads = 24, sharing = 6, kv_heads = 4;
constexpr int stride = D + 8;

__device__ inline F8 mma(H16 a, H16 b, F8 c) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1100__)
    __builtin_trap();  // host dispatch only permits gfx1100
#else
    asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %3" : "=v"(c) : "v"(a), "v"(b), "v"(c));
#endif
    return c;
}

template <class T> __device__ inline T load(const void * src) {
    T v;
    __builtin_memcpy(&v, src, sizeof(v));
    return v;
}

// Each group of four lanes expands one 32-element ggml block, reading its
// scale, four payload bytes per lane, and the fifth bit plane for keys.
using H2 = H __attribute__((ext_vector_type(2)));

// Build two exact binary16 numbers 1024+x by interleaving their mantissa bytes
// with 0x64. Subtracting 1024 plus the quantizer zero point recovers both signs.
template <int zero> __device__ inline H4 unpack4(unsigned v, H scale) {
    H2 a = __builtin_bit_cast(H2, __builtin_amdgcn_perm(0x64646464u, v, 0x04010400u));
    H2 b = __builtin_bit_cast(H2, __builtin_amdgcn_perm(0x64646464u, v, 0x04030402u));
    a    = (a - H(1024 + zero)) * scale;
    b    = (b - H(1024 + zero)) * scale;
    return H4{ a[0], a[1], b[0], b[1] };
}

template <bool key, int tile, int threads>
__device__ inline void expand(const uint8_t * in,
                              H *             out,
                              int             start,
                              int             n,
                              int             kvhead,
                              size_t          token_stride,
                              size_t          head_stride,
                              int             first_lane = threadIdx.x) {
    constexpr int bytes = key ? 22 : 18;
    for (int i = first_lane; i < tile * 32; i += threads) {
        int t = i / 32, block = (i % 32) / 4, j = (i % 4) * 4;
        H4  lo{}, hi{};
        if (start + t < n) {
            const uint8_t * p      = in + size_t(start + t) * token_stride + kvhead * head_stride + block * bytes;
            H               scale  = load<H>(p);
            uint32_t        packed = load<uint32_t>(p + (key ? 6 : 2) + j);
            uint32_t        fifth  = key ? load<uint32_t>(p + 2) >> j : 0;
            {
                uint32_t l = packed & 0x0f0f0f0fu, hi4 = (packed >> 4) & 0x0f0f0f0fu;
                if constexpr (key) {
                    l |= ((((fifth & 15) * 0x00204081u) & 0x01010101u) << 4);
                    hi4 |= (((((fifth >> 16) & 15) * 0x00204081u) & 0x01010101u) << 4);
                }
                lo = unpack4<key ? 16 : 8>(l, scale);
                hi = unpack4<key ? 16 : 8>(hi4, scale);
            }
        }
        H * dst = out + t * stride + block * 32 + j;
        __builtin_memcpy(dst, &lo, sizeof(lo));
        __builtin_memcpy(dst + 16, &hi, sizeof(hi));
    }
}

template <int waves, int G>
__global__ __launch_bounds__(waves * 32) void attention(RdnaAttention in,
                                                        float * __restrict__ partial,
                                                        float * __restrict__ stats,
                                                        int tiles_per_split) {
    const int        n = in.n, nq = in.nq;
    constexpr int    tile = 32, padding = 8, threads = waves * 32, Q = 16 * G;
    // Padding changes the LDS bank used by consecutive row starts.
    // Two 16-row WMMA tiles share each dequantized K/V tile in verification.
    __shared__ H     values[tile * stride], query[Q][D + padding];
    __shared__ float scores[Q][tile];
    __shared__ H     prob[Q][tile + padding];
    __shared__ float running_max[Q], running_sum[Q], old_weight[Q];

    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, col = lane % 16;
    const int split  = blockIdx.y;
    const int kvhead = blockIdx.x % 4;
    const int group  = blockIdx.x / 4;
    const int splits = gridDim.y;
    const int first  = split * tiles_per_split * tile;
    const int end    = min(n, first + tiles_per_split * tile);

    for (int i = tid; i < Q * D; i += threads) {
        int h = group * Q + i / D;
        query[i / D][i % D] =
            h < nq * sharing ?
                H(in.q[(h / sharing) * in.q_token + (kvhead * sharing + h % sharing) * in.q_head + i % D]) :
                H(0);
    }
    if (tid < Q) {
        running_max[tid] = -INFINITY;
        running_sum[tid] = 0;
    }
    __syncthreads();
    F8 acc[Q / waves]{};
    for (int start = first; start < end; start += tile) {
        expand<true, tile, threads>(in.k, values, start, n, kvhead, in.k_token, in.k_head);
        __syncthreads();
        for (int task = wave; task < G * (tile / 16); task += waves) {
            int g = task / (tile / 16), piece = task % (tile / 16);
            F8  dot{};
#pragma unroll
            for (int d = 0; d < D; d += 16) {
                H16 a = load<H16>(values + (piece * 16 + col) * stride + d);
                H16 b = load<H16>(&query[g * 16 + col][d]);
                dot   = mma(a, b, dot);
            }
            int qi = (group * Q + g * 16 + col) / sharing;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int   token = piece * 16 + 2 * j + lane / 16;
                float bias  = -INFINITY;
                if (start + token < n && qi < nq) {
                    bias = in.mask ? float(in.mask[qi * in.mask_stride + start + token]) :
                                     (start + token <= n - nq + qi ? 0.f : -INFINITY);
                }
                scores[g * 16 + col][token] = dot[j] * in.scale + bias;
            }
        }
        __syncthreads();
        for (int h = wave; h < Q; h += waves) {
            float mx = running_max[h];
            for (int j = lane; j < tile; j += 32) {
                mx = fmaxf(mx, scores[h][j]);
            }
#pragma unroll
            for (int delta = 16; delta; delta /= 2) {
                mx = fmaxf(mx, __shfl_xor(mx, delta));
            }
            float factor = isfinite(mx) ? expf(running_max[h] - mx) : 0.0f;
            float sum    = 0;
            for (int j = lane; j < tile; j += 32) {
                float p    = isfinite(mx) ? expf(scores[h][j] - mx) : 0.0f;
                prob[h][j] = H(p);
                sum += p;
            }
#pragma unroll
            for (int delta = 16; delta; delta /= 2) {
                sum += __shfl_xor(sum, delta);
            }
            if (lane == 0) {
                old_weight[h]  = factor;
                running_sum[h] = running_sum[h] * factor + sum;
                running_max[h] = mx;
            }
        }
        expand<false, tile, threads>(in.v, values, start, n, kvhead, in.v_token, in.v_head);
        __syncthreads();
#pragma unroll
        for (int b = 0; b < Q / waves; ++b) {
            int pos = b * waves + wave, g = pos / 16, d = (pos % 16) * 16 + col;
            F8  a = acc[b];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                a[j] *= old_weight[g * 16 + 2 * j + lane / 16];
            }
#pragma unroll
            for (int t = 0; t < tile; t += 16) {
                H16 weights = load<H16>(&prob[g * 16 + col][t]);
                H16 vals;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    vals[j] = values[(t + j) * stride + d];
                }
                a = mma(weights, vals, a);
            }
            acc[b] = a;
        }
        __syncthreads();
    }
    if (tid < Q && group * Q + tid < nq * sharing) {
        int    h           = group * Q + tid;
        int    head        = h / sharing * heads + kvhead * sharing + h % sharing;
        size_t idx         = size_t(head) * splits + split;
        stats[2 * idx]     = running_max[tid];
        stats[2 * idx + 1] = running_sum[tid];
    }
#pragma unroll
    for (int b = 0; b < Q / waves; ++b) {
        int pos = b * waves + wave, g = pos / 16, d = (pos % 16) * 16 + col;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int h = group * Q + g * 16 + 2 * j + lane / 16;
            if (h < nq * sharing) {
                int head                                         = h / sharing * heads + kvhead * sharing + h % sharing;
                partial[(size_t(head) * splits + split) * D + d] = acc[b][j];
            }
        }
    }
}

#include "staged.cuh"

// Merge partitions in groups before the final pass to keep reduction parallel.
template <bool final>
__global__ void merge(const float * in, const float * stats, float * out, float * next, int count, int chunk) {
    const int        d = threadIdx.x, h = blockIdx.y, part = blockIdx.x;
    int              begin = part * chunk, end = min(begin + chunk, count);
    __shared__ float weight[128], denom, maxlog;
    if (d == 0) {
        float mx = -INFINITY;
        for (int i = begin; i < end; ++i) {
            mx = fmaxf(mx, stats[2 * (size_t(h) * count + i)]);
        }
        float sum = 0;
        for (int i = begin; i < end; ++i) {
            size_t idx        = size_t(h) * count + i;
            float  w          = isfinite(mx) ? expf(stats[2 * idx] - mx) : 0;
            weight[i - begin] = w;
            sum += w * stats[2 * idx + 1];
        }
        denom  = sum;
        maxlog = mx;
    }
    __syncthreads();
    float value = 0;
    for (int i = begin; i < end; ++i) {
        value = fmaf(weight[i - begin], in[(size_t(h) * count + i) * D + d], value);
    }
    size_t dst       = size_t(h) * gridDim.x + part;
    out[dst * D + d] = final ? (denom > 0 ? value / denom : 0.f) : value;
    if (!final && d == 0) {
        next[2 * dst]     = maxlog;
        next[2 * dst + 1] = denom;
    }
}

template <int waves, int G>
void launch(RdnaAttention in, float * partial, float * stats, int splits, int repeats, hipStream_t stream) {
    const int groups = (in.nq * sharing + 16 * G - 1) / (16 * G);
    dim3      grid(groups * kv_heads, splits);
#ifdef RDNA_PIPELINE_BENCH
    int mode = rdna_bench_pipeline_mode;
#else
    static const int mode = [] {
        const char * v = std::getenv("GGML_RDNA3_DECODE_PIPELINE");
        return v ? std::atoi(v) : 0;
    }();
#endif
    switch (mode) {
        case 1:
            staged_attention<waves, G, 1><<<grid, waves * 32, 0, stream>>>(in, partial, stats, repeats);
            break;
        case 2:
            staged_attention<waves, G, 2><<<grid, waves * 32, 0, stream>>>(in, partial, stats, repeats);
            break;
        case 3:
            staged_attention<waves, G, 3><<<grid, waves * 32, 0, stream>>>(in, partial, stats, repeats);
            break;
        case 4:
            staged_attention<waves, G, 4><<<grid, waves * 32, 0, stream>>>(in, partial, stats, repeats);
            break;
        default:
            attention<waves, G><<<grid, waves * 32, 0, stream>>>(in, partial, stats, repeats);
    }
}
}  // namespace

hipError_t rdna_decode(RdnaAttention in,
                       float *       out,
                       float *       partial,
                       float *       stats,
                       float *       middle,
                       float *       midstats,
                       hipStream_t   stream) {
    if (in.n < 1 || in.n > 131072 || in.nq < 1 || in.nq > 8 || in.nq > in.n) {
        return hipErrorInvalidValue;
    }
    const int nq = in.nq, repeats = rdna_tiles_per_split(nq);
    const int splits = rdna_split_count(in.n, nq), groups = (splits + 63) / 64;
    if (nq * sharing <= 16) {
        launch<8, 1>(in, partial, stats, splits, repeats, stream);
    } else {
        launch<16, 2>(in, partial, stats, splits, repeats, stream);
    }
    if (auto err = hipGetLastError(); err != hipSuccess) {
        return err;
    }
    if (groups > 1) {
        merge<false><<<dim3(groups, nq * 24), 256, 0, stream>>>(partial, stats, middle, midstats, splits, 64);
        if (auto err = hipGetLastError(); err != hipSuccess) {
            return err;
        }
        merge<true><<<dim3(1, nq * 24), 256, 0, stream>>>(middle, midstats, out, nullptr, groups, groups);
    } else {
        merge<true><<<dim3(1, nq * 24), 256, 0, stream>>>(partial, stats, out, nullptr, splits, splits);
    }
    return hipGetLastError();
}
