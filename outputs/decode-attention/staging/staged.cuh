template <int waves, int G, int mode>
__global__ __launch_bounds__(waves * 32) void staged_attention(RdnaAttention in,
                                                               float * __restrict__ partial,
                                                               float * __restrict__ stats,
                                                               int tiles_per_split) {
    const int        n = in.n, nq = in.nq;
    constexpr int    tile = 32, padding = 8, threads = waves * 32, Q = 16 * G;
    // Padding changes the LDS bank used by consecutive row starts.
    // Two 16-row WMMA tiles share each dequantized K/V tile in verification.
    __shared__ H     keys[tile * stride], values[tile * stride];
    constexpr int    score_waves    = G * (tile / 16);
    constexpr bool   pipeline       = mode >= 3;
    constexpr bool   register_query = mode == 4;
    __shared__ H     query[register_query ? 1 : Q][D + padding];
    H16              resident_query[register_query ? D / 16 : 1];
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

    if constexpr (register_query) {
        if (wave < score_waves) {
            const int h = group * Q + (wave / (tile / 16)) * 16 + col;
#pragma unroll
            for (int d = 0; d < D; d += 16) {
                H16 fragment{};
                if (h < nq * sharing) {
                    const float * q =
                        in.q + (h / sharing) * in.q_token + (kvhead * sharing + h % sharing) * in.q_head + d;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        fragment[i] = H(q[i]);
                    }
                }
                resident_query[d / 16] = fragment;
            }
        }
    } else {
        for (int i = tid; i < Q * D; i += threads) {
            int h = group * Q + i / D;
            query[i / D][i % D] =
                h < nq * sharing ?
                    H(in.q[(h / sharing) * in.q_token + (kvhead * sharing + h % sharing) * in.q_head + i % D]) :
                    H(0);
        }
    }
    if (tid < Q) {
        running_max[tid] = -INFINITY;
        running_sum[tid] = 0;
    }
    if constexpr (pipeline) {
        expand<true, tile, threads>(in.k, keys, first, n, kvhead, in.k_token, in.k_head);
    }
    __syncthreads();
    F8 acc[Q / waves]{};
    for (int start = first; start < end; start += tile) {
        if constexpr (!pipeline) {
            expand<true, tile, threads>(in.k, keys, start, n, kvhead, in.k_token, in.k_head);
            if constexpr (mode == 1) {
                expand<false, tile, threads>(in.v, values, start, n, kvhead, in.v_token, in.v_head);
            }
            __syncthreads();
        }
        if constexpr (mode >= 2) {
            if (wave >= score_waves) {
                expand<false, tile, (waves - score_waves) * 32>(in.v, values, start, n, kvhead, in.v_token, in.v_head,
                                                                tid - score_waves * 32);
            }
        }
        for (int task = wave; task < G * (tile / 16); task += waves) {
            int g = task / (tile / 16), piece = task % (tile / 16);
            F8  dot{};
#pragma unroll
            for (int d = 0; d < D; d += 16) {
                H16 a = load<H16>(keys + (piece * 16 + col) * stride + d);
                H16 b;
                if constexpr (register_query) {
                    b = resident_query[d / 16];
                } else {
                    b = load<H16>(&query[g * 16 + col][d]);
                }
                dot = mma(a, b, dot);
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
        if constexpr (pipeline) {
            if (start + tile < end) {
                expand<true, tile, threads>(in.k, keys, start + tile, n, kvhead, in.k_token, in.k_head);
            }
        }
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
