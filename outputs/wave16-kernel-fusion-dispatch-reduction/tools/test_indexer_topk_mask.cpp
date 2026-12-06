#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

static __device__ __forceinline__ uint32_t rdna3_float_to_desc_key(float f) {
    if (f == 0.0f) {
        f = 0.0f;
    }
    const uint32_t u = __float_as_uint(f);
    const uint32_t asc = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ~asc;
}

static __global__ __launch_bounds__(512) void test_rdna3_indexer_topk_mask_f16(
        const half    * __restrict__ mask,
        const float   * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        half          * __restrict__ dst,
        int64_t n_kv, int64_t n_top, int64_t n_pool, int64_t n_blk, int64_t n_extra) {
    const int64_t ir = blockIdx.x;
    const int tid    = threadIdx.x;
    const half  * mask_row  = mask;
    half        * dst_row   = dst + ir * n_kv;
    const float * score_row = score + ir * n_pool;

    const half ninf = __float2half(-INFINITY);
    for (int64_t i = tid; i < n_kv; i += 512) {
        dst_row[i] = ninf;
    }
    __syncthreads();

    for (int64_t i = tid; i < n_extra; i += 512) {
        const int32_t c = extra[ir * n_extra + i];
        if (c >= 0 && c < n_kv) {
            dst_row[c] = mask_row[c];
        }
    }

    auto scatter_pool = [&](int64_t p) {
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[p * n_blk + k];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    };

    if (n_top >= n_pool) {
        for (int64_t p = tid; p < n_pool; p += 512) {
            if (score_row[p] > -INFINITY) {
                scatter_pool(p);
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_k_rem;
    __shared__ uint32_t s_ties_taken;
    __shared__ uint32_t s_warp_cnt[16];

    if (tid == 0) {
        s_prefix     = 0u;
        s_k_rem      = (uint32_t) n_top;
        s_ties_taken = 0u;
    }
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (tid < 256) {
            s_hist[tid] = 0u;
        }
        __syncthreads();
        const uint32_t cur_prefix = s_prefix;
        const uint32_t match_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        for (int64_t p = tid; p < n_pool; p += 512) {
            const uint32_t key = rdna3_float_to_desc_key(score_row[p]);
            if (pass == 0 || ((key & match_mask) == cur_prefix)) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            const uint32_t krem = s_k_rem;
            for (uint32_t b = 0; b < 256u; ++b) {
                const uint32_t c = s_hist[b];
                if (acc + c >= krem) {
                    s_prefix = cur_prefix | (b << shift);
                    s_k_rem  = krem - acc;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh    = s_prefix;
    const uint32_t need_ties = s_k_rem;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int64_t base = 0; base < n_pool; base += 512) {
        const int64_t p = base + tid;
        bool is_lt = false;
        bool is_eq = false;
        float sv   = -INFINITY;
        if (p < n_pool) {
            sv = score_row[p];
            const uint32_t key = rdna3_float_to_desc_key(sv);
            is_lt = (key < thresh);
            is_eq = (key == thresh);
        }

        const uint64_t mask_eq  = __ballot(is_eq);
        const uint32_t w_cnt    = (uint32_t) __popcll(mask_eq);
        const uint64_t lo_mask  = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
        const uint32_t lane_off = (uint32_t) __popcll(mask_eq & lo_mask);
        if (lane == 0) {
            s_warp_cnt[warp] = w_cnt;
        }
        __syncthreads();

        uint32_t warp_off   = 0u;
        uint32_t chunk_ties = 0u;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            if (w < warp) warp_off += s_warp_cnt[w];
            chunk_ties += s_warp_cnt[w];
        }
        const uint32_t tie_rank = s_ties_taken + warp_off + lane_off;
        if ((is_lt || (is_eq && tie_rank < need_ties)) && sv > -INFINITY) {
            scatter_pool(p);
        }
        __syncthreads();
        if (tid == 0) {
            s_ties_taken += chunk_ties;
        }
        __syncthreads();
    }
}

static int run_case(int64_t n_pool, int64_t n_top, int mode) {
    const int64_t n_blk   = 4;
    const int64_t n_kv    = n_pool * n_blk;
    const int64_t n_extra = 3;
    const int64_t n_rows  = 4;

    std::mt19937 rng(42 + (uint32_t) n_pool + mode * 17);
    std::uniform_real_distribution<float> dist(-5.0f, 10.0f);

    std::vector<half>    h_mask(n_kv, __float2half(0.0f));
    std::vector<float>   h_score(n_rows * n_pool);
    std::vector<int32_t> h_blocks(n_pool * n_blk);
    std::vector<int32_t> h_extra(n_rows * n_extra);

    for (int64_t p = 0; p < n_pool; ++p) {
        for (int64_t k = 0; k < n_blk; ++k) {
            h_blocks[p * n_blk + k] = (int32_t) (p * n_blk + k);
        }
    }
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t e = 0; e < n_extra; ++e) {
            h_extra[r * n_extra + e] = (int32_t) ((r * 7 + e) % n_kv);
        }
        for (int64_t p = 0; p < n_pool; ++p) {
            float v = dist(rng);
            if (mode == 1) {
                // Heavy duplicate ties + negative/positive zero + -inf
                int bucket = (int) (rng() % 7);
                if (bucket == 0) v = -INFINITY;
                else if (bucket == 1) v = -0.0f;
                else if (bucket == 2) v = +0.0f;
                else if (bucket == 3) v = 1.5f;
                else if (bucket == 4) v = 1.5f;
                else if (bucket == 5) v = -2.25f;
                else v = 3.75f;
            } else if (mode == 2) {
                // All identical ties (worst-case tie-break)
                v = 1.0f;
            }
            h_score[r * n_pool + p] = v;
        }
    }

    // CPU stable reference
    std::vector<half> h_ref(n_rows * n_kv, __float2half(-INFINITY));
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t e = 0; e < n_extra; ++e) {
            int32_t c = h_extra[r * n_extra + e];
            if (c >= 0 && c < n_kv) h_ref[r * n_kv + c] = h_mask[c];
        }
        std::vector<int64_t> idx(n_pool);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) {
            return h_score[r * n_pool + a] > h_score[r * n_pool + b];
        });
        const int64_t lim = std::min(n_top, n_pool);
        for (int64_t i = 0; i < lim; ++i) {
            int64_t p = idx[i];
            if (h_score[r * n_pool + p] > -INFINITY) {
                for (int64_t k = 0; k < n_blk; ++k) {
                    int32_t c = h_blocks[p * n_blk + k];
                    if (c >= 0 && c < n_kv) h_ref[r * n_kv + c] = h_mask[c];
                }
            }
        }
    }

    half *d_mask, *d_dst;
    float *d_score;
    int32_t *d_blocks, *d_extra;
    (void) hipMalloc(&d_mask,   h_mask.size()   * sizeof(half));
    (void) hipMalloc(&d_score,  h_score.size()  * sizeof(float));
    (void) hipMalloc(&d_blocks, h_blocks.size() * sizeof(int32_t));
    (void) hipMalloc(&d_extra,  h_extra.size()  * sizeof(int32_t));
    (void) hipMalloc(&d_dst,    h_ref.size()    * sizeof(half));

    (void) hipMemcpy(d_mask,   h_mask.data(),   h_mask.size()   * sizeof(half),    hipMemcpyHostToDevice);
    (void) hipMemcpy(d_score,  h_score.data(),  h_score.size()  * sizeof(float),   hipMemcpyHostToDevice);
    (void) hipMemcpy(d_blocks, h_blocks.data(), h_blocks.size() * sizeof(int32_t), hipMemcpyHostToDevice);
    (void) hipMemcpy(d_extra,  h_extra.data(),  h_extra.size()  * sizeof(int32_t), hipMemcpyHostToDevice);

    test_rdna3_indexer_topk_mask_f16<<<dim3((uint32_t)n_rows), 512>>>(
        d_mask, d_score, d_blocks, d_extra, d_dst, n_kv, n_top, n_pool, n_blk, n_extra);
    (void) hipDeviceSynchronize();

    std::vector<half> h_got(n_rows * n_kv);
    (void) hipMemcpy(h_got.data(), d_dst, h_got.size() * sizeof(half), hipMemcpyDeviceToHost);

    int mismatches = 0;
    for (size_t i = 0; i < h_got.size(); ++i) {
        uint16_t a = *(uint16_t *)&h_got[i];
        uint16_t b = *(uint16_t *)&h_ref[i];
        if (a != b) mismatches++;
    }

    (void) hipFree(d_mask); (void) hipFree(d_score); (void) hipFree(d_blocks);
    (void) hipFree(d_extra); (void) hipFree(d_dst);
    printf("  N=%5lld top=%4lld mode=%d -> %s (mismatches=%d)\n",
           (long long)n_pool, (long long)n_top, mode, mismatches == 0 ? "PASS" : "FAIL", mismatches);
    return mismatches;
}

int main() {
    int fails = 0;
    const int64_t Ns[] = {64, 512, 2048, 8192, 32768};
    for (int64_t N : Ns) {
        int64_t top = std::min<int64_t>(N, 512);
        for (int mode = 0; mode < 3; ++mode) {
            fails += run_case(N, top, mode);
        }
        // Also test strict sub-selection when N <= 512 (e.g., top = N/3)
        if (N <= 512) {
            fails += run_case(N, N / 3, 1);
            fails += run_case(N, N / 3, 2);
        }
    }
    printf("TOTAL FAILS: %d\n", fails);
    return fails ? 1 : 0;
}
