// Each wave handles up to two statistics per lane. Keep every FP32 reduction in
// its original partition order so changing the GPU schedule leaves output exact.
__device__ inline float wave_max(float x) {
#pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        x = fmaxf(x, __shfl_xor(x, delta));
    }
    return x;
}

__device__ inline float split_weight(float split_max, float maxlog) {
    return isfinite(maxlog) ? expf(split_max - maxlog) : 0.f;
}

__device__ inline float load_split_weights(const float * stats, int live, int lane, float * weights, float * sums) {
    float hi[2], z[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int p = 32 * i + lane;
        hi[i]       = p < live ? stats[2 * p] : -INFINITY;
        z[i]        = p < live ? stats[2 * p + 1] : 0.f;
    }
    float maxlog = wave_max(fmaxf(hi[0], hi[1]));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        weights[32 * i + lane] = split_weight(hi[i], maxlog);
        sums[32 * i + lane]    = z[i];
    }
    return maxlog;
}

template <bool final, int width>
__global__ void cooperative_merge(const float * in,
                                  const float * stats,
                                  float *       out,
                                  float *       next,
                                  int           count,
                                  int           chunk) {
    __shared__ float weights[64], norms[64], denominator;
    const int        head = blockIdx.y, part = blockIdx.x, x = threadIdx.x;
    const int        first = part * chunk, live = min(chunk, count - first);
    const size_t     base = size_t(head) * count + first, dst = size_t(head) * gridDim.x + part;
    const int        d = blockIdx.z * width + x;
    if (x < 32) {
        float maxlog = load_split_weights(stats + 2 * base, live, x, weights, norms);
        if (!final && x == 0 && blockIdx.z == 0) {
            next[2 * dst] = maxlog;
        }
    }
    __syncthreads();
    float value = 0.f;
    for (int i = 0; i < live; ++i) {
        value = fmaf(weights[i], in[(base + i) * D + d], value);
    }
    if (x == 0 && (final || blockIdx.z == 0)) {
        float sum = 0.f;
        for (int i = 0; i < live; ++i) {
            sum = fmaf(weights[i], norms[i], sum);
        }
        if constexpr (final) {
            denominator = sum;
        } else {
            next[2 * dst + 1] = sum;
        }
    }
    if constexpr (final) {
        __syncthreads();
        out[dst * D + d] = denominator > 0.f ? value / denominator : 0.f;
    } else {
        out[dst * D + d] = value;
    }
}

// Each wave reduces 64 contiguous splits for one slice of output dimensions.
// Its numerator and softmax statistics stay in LDS until wave 0 merges groups.
template <int width> __global__ void single_merge(const float * in, const float * stats, float * out, int count) {
    constexpr int    max_groups = 16;
    __shared__ float weights[max_groups][64], norms[max_groups][64];
    __shared__ float local[max_groups][width], group_max[max_groups], group_sum[max_groups];
    const int        lane = threadIdx.x % 32, part = threadIdx.x / 32, groups = blockDim.x / 32;
    const int        head = blockIdx.y, first = part * 64, live = min(64, count - first);
    const size_t     base = size_t(head) * count + first;
    const int        d    = blockIdx.x * width + lane;
    float            mx   = load_split_weights(stats + base * 2, live, lane, weights[part], norms[part]);
    if (lane == 0) {
        group_max[part] = mx;
    }
    __syncthreads();
    float accum[width / 32]{};
    for (int i = 0; i < live; ++i) {
        const float w = weights[part][i];
#pragma unroll
        for (int f = 0; f < width / 32; ++f) {
            accum[f] = fmaf(w, in[(base + i) * D + d + 32 * f], accum[f]);
        }
    }
#pragma unroll
    for (int f = 0; f < width / 32; ++f) {
        local[part][lane + 32 * f] = accum[f];
    }
    if (lane == 0) {
        float sum = 0.f;
        for (int i = 0; i < live; ++i) {
            sum = fmaf(weights[part][i], norms[part][i], sum);
        }
        group_sum[part] = sum;
    }
    __syncthreads();
    if (part != 0) {
        return;
    }
    float global_max = -INFINITY;
    for (int i = 0; i < groups; ++i) {
        global_max = fmaxf(global_max, group_max[i]);
    }
    float final_value[width / 32]{}, denom = 0.f;
    for (int i = 0; i < groups; ++i) {
        const float w = split_weight(group_max[i], global_max);
        denom         = fmaf(w, group_sum[i], denom);
#pragma unroll
        for (int f = 0; f < width / 32; ++f) {
            final_value[f] = fmaf(w, local[i][lane + 32 * f], final_value[f]);
        }
    }
#pragma unroll
    for (int f = 0; f < width / 32; ++f) {
        out[size_t(head) * D + d + 32 * f] = denom > 0 ? final_value[f] / denom : 0.f;
    }
}

template <int width>
hipError_t split_merge(const float * p,
                       const float * s,
                       float *       out,
                       float *       mid,
                       float *       ms,
                       int           count,
                       int           heads_local,
                       hipStream_t   stream) {
    const int groups = (count + 63) / 64;
    if (groups > 1) {
        cooperative_merge<false, width>
            <<<dim3(groups, heads_local, D / width), width, 0, stream>>>(p, s, mid, ms, count, 64);
        if (auto e = hipGetLastError(); e != hipSuccess) {
            return e;
        }
        cooperative_merge<true, width>
            <<<dim3(1, heads_local, D / width), width, 0, stream>>>(mid, ms, out, nullptr, groups, groups);
    } else {
        cooperative_merge<true, width>
            <<<dim3(1, heads_local, D / width), width, 0, stream>>>(p, s, out, nullptr, count, count);
    }
    return hipGetLastError();
}

template <int width>
hipError_t merged_groups(const float * p,
                         const float * s,
                         float *       out,
                         int           count,
                         int           heads_local,
                         hipStream_t   stream) {
    const int groups = (count + 63) / 64;
    if (groups > 1) {
        single_merge<width><<<dim3(D / width, heads_local), 32 * groups, 0, stream>>>(p, s, out, count);
    } else {
        merge<true><<<dim3(1, heads_local), 256, 0, stream>>>(p, s, out, nullptr, count, count);
    }
    return hipGetLastError();
}
