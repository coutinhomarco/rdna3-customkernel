// Native gfx1100 attention for contiguous token-major Q5_0 K and Q4_0 V.
// One workgroup handles a group of query heads and a contiguous KV partition.
#include "native.hpp"
#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
using H = _Float16;
using H4 = H __attribute__((ext_vector_type(4)));
using H16 = H __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
constexpr int D = 256, heads = 24, sharing = 6, kv_heads = 4;
constexpr int stride = D + 8;

__device__ inline F8 mma(H16 a, H16 b, F8 c) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1100__)
    __builtin_trap(); // host dispatch only permits gfx1100
#else
    asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %3" : "=v"(c) : "v"(a), "v"(b), "v"(c));
#endif
    return c;
}

template <class T> __device__ inline T load(const void *src) {
    T v;
    __builtin_memcpy(&v, src, sizeof(v));
    return v;
}

// Each group of four lanes expands one 32-element ggml block, reading its
// scale, four payload bytes per lane, and the fifth bit plane for keys.
template <bool key, int tile, int threads>
__device__ inline void expand(const uint8_t *in, H *out, int start, int n, int kvhead, size_t token_stride,
                              size_t head_stride) {
    constexpr int bytes = key ? 22 : 18;
    for (int i = threadIdx.x; i < tile * 32; i += threads) {
        int t = i / 32, block = (i % 32) / 4, j = (i % 4) * 4;
        H4 lo{}, hi{};
        if (start + t < n) {
            const uint8_t *p = in + size_t(start + t) * token_stride + kvhead * head_stride + block * bytes;
            H scale = load<H>(p);
            uint32_t packed = load<uint32_t>(p + (key ? 6 : 2) + j);
            uint32_t fifth = key ? load<uint32_t>(p + 2) >> j : 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int l = (packed >> (8 * k)) & 15, h = (packed >> (8 * k + 4)) & 15;
                if constexpr (key) {
                    l |= ((fifth >> k) & 1) << 4;
                    h |= ((fifth >> (16 + k)) & 1) << 4;
                }
                lo[k] = H(l - (key ? 16 : 8)) * scale;
                hi[k] = H(h - (key ? 16 : 8)) * scale;
            }
        }
        H *dst = out + t * stride + block * 32 + j;
        __builtin_memcpy(dst, &lo, sizeof(lo));
        __builtin_memcpy(dst + 16, &hi, sizeof(hi));
    }
}

template <int tile, int waves>
__global__ __launch_bounds__(waves * 32) void attention(RdnaAttention in, float *__restrict__ partial,
                                                        float *__restrict__ stats, int tiles_per_split) {
    const int n = in.n, nq = in.nq;
    constexpr int threads = waves * 32;
    __shared__ H values[tile * stride], query[16][D];
    __shared__ float scores[16][tile];
    __shared__ H prob[16][tile];
    __shared__ float running_max[16], running_sum[16], old_weight[16];

    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, col = lane % 16;
    const int split = blockIdx.x, kvhead = blockIdx.y, group = blockIdx.z;
    const int first = split * tiles_per_split * tile;
    const int end = min(n, first + tiles_per_split * tile);

    for (int i = tid; i < 16 * D; i += threads) {
        int h = group * 16 + i / D;
        query[i / D][i % D] =
            h < nq * sharing
                ? H(in.q[(h / sharing) * in.q_token + (kvhead * sharing + h % sharing) * in.q_head + i % D])
                : H(0);
    }
    if (tid < 16) {
        running_max[tid] = -INFINITY;
        running_sum[tid] = 0;
    }
    __syncthreads();
    F8 acc[16 / waves]{};
    for (int start = first; start < end; start += tile) {
        expand<true, tile, threads>(in.k, values, start, n, kvhead, in.k_token, in.k_head);
        __syncthreads();
        for (int piece = wave; piece < tile / 16; piece += waves) {
            F8 dot{};
#pragma unroll
            for (int d = 0; d < D; d += 16) {
                H16 a = load<H16>(values + (piece * 16 + col) * stride + d);
                H16 b = load<H16>(&query[col][d]);
                dot = mma(a, b, dot);
            }
            int qi = (group * 16 + col) / sharing;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int token = piece * 16 + 2 * j + lane / 16;
                float bias = -INFINITY;
                if (start + token < n && qi < nq) {
                    bias = in.mask ? float(in.mask[qi * in.mask_stride + start + token])
                                   : (start + token <= n - nq + qi ? 0.f : -INFINITY);
                }
                scores[col][token] = dot[j] * in.scale + bias;
            }
        }
        __syncthreads();
        for (int h = wave; h < 16; h += waves) {
            float mx = running_max[h];
            for (int j = lane; j < tile; j += 32)
                mx = fmaxf(mx, scores[h][j]);
#pragma unroll
            for (int delta = 16; delta; delta /= 2)
                mx = fmaxf(mx, __shfl_xor(mx, delta));
            float factor = isfinite(mx) ? expf(running_max[h] - mx) : 0.0f;
            float sum = 0;
            for (int j = lane; j < tile; j += 32) {
                float p = isfinite(mx) ? expf(scores[h][j] - mx) : 0.0f;
                prob[h][j] = H(p);
                sum += p;
            }
#pragma unroll
            for (int delta = 16; delta; delta /= 2)
                sum += __shfl_xor(sum, delta);
            if (lane == 0) {
                old_weight[h] = factor;
                running_sum[h] = running_sum[h] * factor + sum;
                running_max[h] = mx;
            }
        }
        expand<false, tile, threads>(in.v, values, start, n, kvhead, in.v_token, in.v_head);
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 16 / waves; ++b) {
            int d = (b * waves + wave) * 16 + col;
            F8 a = acc[b];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                a[j] *= old_weight[2 * j + lane / 16];
#pragma unroll
            for (int t = 0; t < tile; t += 16) {
                H16 weights = load<H16>(&prob[col][t]);
                H16 vals;
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    vals[j] = values[(t + j) * stride + d];
                a = mma(weights, vals, a);
            }
            acc[b] = a;
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int local = 2 * j + lane / 16, h = group * 16 + local;
        if (h >= nq * sharing)
            continue;
        int head = (h / sharing) * heads + kvhead * sharing + h % sharing;
        size_t idx = size_t(head) * gridDim.x + split;
        if (wave == 0 && col == 0) {
            stats[2 * idx] = running_max[local];
            stats[2 * idx + 1] = running_sum[local];
        }
#pragma unroll
        for (int b = 0; b < 16 / waves; ++b)
            partial[idx * D + (b * waves + wave) * 16 + col] = acc[b][j];
    }
}

// Merge partitions in groups before the final pass to keep reduction parallel.
template <bool final>
__global__ void merge(const float *in, const float *stats, float *out, float *next, int count, int chunk) {
    const int d = threadIdx.x, h = blockIdx.y, part = blockIdx.x;
    int begin = part * chunk, end = min(begin + chunk, count);
    __shared__ float weight[128], denom, maxlog;
    if (d == 0) {
        float mx = -INFINITY;
        for (int i = begin; i < end; ++i)
            mx = fmaxf(mx, stats[2 * (size_t(h) * count + i)]);
        float sum = 0;
        for (int i = begin; i < end; ++i) {
            size_t idx = size_t(h) * count + i;
            float w = isfinite(mx) ? expf(stats[2 * idx] - mx) : 0;
            weight[i - begin] = w;
            sum += w * stats[2 * idx + 1];
        }
        denom = sum;
        maxlog = mx;
    }
    __syncthreads();
    float value = 0;
    for (int i = begin; i < end; ++i)
        value = fmaf(weight[i - begin], in[(size_t(h) * count + i) * D + d], value);
    size_t dst = size_t(h) * gridDim.x + part;
    out[dst * D + d] = final ? (denom > 0 ? value / denom : 0.f) : value;
    if (!final && d == 0) {
        next[2 * dst] = maxlog;
        next[2 * dst + 1] = denom;
    }
}

template <int tile, int waves>
void launch(dim3 grid, RdnaAttention in, float *partial, float *stats, int repeats, hipStream_t stream) {
    attention<tile, waves><<<grid, waves * 32, 0, stream>>>(in, partial, stats, repeats);
}
} // namespace

hipError_t rdna_decode(RdnaAttention in, float *out, float *partial, float *stats, float *middle,
                       float *midstats, int tile, int waves, int repeats, hipStream_t stream) {
    int n = in.n, nq = in.nq;
    if (n < 1 || nq < 1 || nq > n || repeats < 1 || (tile != 16 && tile != 32 && tile != 64) ||
        (waves != 4 && waves != 8))
        return hipErrorInvalidValue;
    int splits = (n + tile * repeats - 1) / (tile * repeats);
    int groups = (splits + 63) / 64;
    if (groups > 128)
        return hipErrorInvalidValue;
    dim3 grid(splits, 4, (nq * 6 + 15) / 16);
    if (tile == 16 && waves == 4)
        launch<16, 4>(grid, in, partial, stats, repeats, stream);
    if (tile == 16 && waves == 8)
        launch<16, 8>(grid, in, partial, stats, repeats, stream);
    if (tile == 32 && waves == 4)
        launch<32, 4>(grid, in, partial, stats, repeats, stream);
    if (tile == 32 && waves == 8)
        launch<32, 8>(grid, in, partial, stats, repeats, stream);
    if (tile == 64 && waves == 4)
        launch<64, 4>(grid, in, partial, stats, repeats, stream);
    if (tile == 64 && waves == 8)
        launch<64, 8>(grid, in, partial, stats, repeats, stream);
    if (auto err = hipGetLastError(); err != hipSuccess)
        return err;
    if (groups > 1) {
        merge<false><<<dim3(groups, nq * 24), 256, 0, stream>>>(partial, stats, middle, midstats, splits, 64);
        if (auto err = hipGetLastError(); err != hipSuccess)
            return err;
        merge<true><<<dim3(1, nq * 24), 256, 0, stream>>>(middle, midstats, out, nullptr, groups, groups);
    } else {
        merge<true><<<dim3(1, nq * 24), 256, 0, stream>>>(partial, stats, out, nullptr, splits, splits);
    }
    return hipGetLastError();
}
