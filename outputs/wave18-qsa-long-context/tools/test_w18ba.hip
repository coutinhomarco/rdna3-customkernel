#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

// Minimal standalone definitions matching ggml-common.h & common.cuh so we include the exact production kernels!
#define GGML_USE_HIP 1
#define WARP_SIZE 32
#define QK4_0 32
#define QK5_0 32
#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38f
#endif

typedef struct {
    __half d;
    uint8_t qs[QK4_0 / 2];
} block_q4_0;

typedef struct {
    __half d;
    uint8_t qh[4];
    uint8_t qs[QK5_0 / 2];
} block_q5_0;

static_assert(sizeof(block_q4_0) == 18, "block_q4_0 size");
static_assert(sizeof(block_q5_0) == 22, "block_q5_0 size");

template <int width = 32>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int off = width / 2; off > 0; off >>= 1) {
        x += __shfl_xor(x, off, width);
    }
    return x;
}

static __device__ __forceinline__ float fattn_normalize(float value, float rowsum) {
    return (value == 0.0f && rowsum == 0.0f) ? 0.0f : value / rowsum;
}

static __device__ __forceinline__ uint32_t rdna3_float_to_desc_key(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t asc = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ~asc;
}

struct ggml_backend_cuda_context {
    struct rdna3_qsa_sparse_buf {
        static constexpr int MAX_B       = 8;
        static constexpr int MAX_ACTIVE  = 2064;
        static constexpr int HIST_BINS   = 4096;
        static constexpr int MAX_TIES    = 4096;
        static constexpr int MAX_SLICES  = 1024;
        static constexpr int HEAD_DIM    = 256;
    };
};

// Pull in the exact production kernels verbatim by extracting them or mirroring their exact logic
// We include the production fattn-qsa-gqa8.cuh directly (skipping its ggml includes)!
#define COMMON_CUH_SKIP
#define FATTN_COMMON_CUH_SKIP

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP ERR %d at %d: %s\n", (int)e, __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

// Include verbatim WS-18B + WS-18A kernels via small wrapper
#include "w18ba_kernels_inc.cuh"

static float half_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, 2);
    return __half2float(hh);
}

static uint16_t f32_to_half(float f) {
    __half hh = __float2half(f);
    uint16_t h;
    memcpy(&h, &hh, 2);
    return h;
}

static void dequant_q5_0_cpu(const block_q5_0 * b, float * out) {
    float d = __half2float(b->d);
    uint32_t qh;
    memcpy(&qh, b->qh, 4);
    for (int i = 0; i < 16; ++i) {
        int xh0 = ((qh >> (i +  0)) << 4) & 0x10;
        int xh1 = ((qh >> (i + 12))     ) & 0x10;
        int v0  = (b->qs[i] & 0x0F) | xh0;
        int v1  = (b->qs[i] >>   4) | xh1;
        out[i]      = (v0 - 16) * d;
        out[i + 16] = (v1 - 16) * d;
    }
}

static void dequant_q4_0_cpu(const block_q4_0 * b, float * out) {
    float d = __half2float(b->d);
    for (int i = 0; i < 16; ++i) {
        out[i]      = ((int)(b->qs[i] & 0x0F) - 8) * d;
        out[i + 16] = ((int)(b->qs[i] >>   4) - 8) * d;
    }
}

static void test_topk_case(const char * label, int B, int n_pool, int n_top, int mode, int replays) {
    constexpr int MAX_ACTIVE = ggml_backend_cuda_context::rdna3_qsa_sparse_buf::MAX_ACTIVE;
    constexpr int MAX_TIES   = ggml_backend_cuda_context::rdna3_qsa_sparse_buf::MAX_TIES;
    const int kpool = 4;
    const int n_extra = 3;
    const int n_kv = std::max(n_pool * kpool + 16, 4096);

    std::mt19937 rng(42 + n_pool + mode * 17);
    std::vector<float> h_score(B * n_pool);
    std::vector<int32_t> h_blocks(n_pool * kpool);
    std::vector<int32_t> h_extra(B * n_extra);

    for (int p = 0; p < n_pool; ++p) {
        for (int k = 0; k < kpool; ++k) {
            h_blocks[p * kpool + k] = p * kpool + k;
        }
    }
    for (int b = 0; b < B; ++b) {
        for (int e = 0; e < n_extra; ++e) {
            h_extra[b * n_extra + e] = (e < 2) ? (n_pool * kpool + e) : n_kv; // 1 sentinel
        }
        for (int p = 0; p < n_pool; ++p) {
            if (p >= n_pool - 7) {
                h_score[b * n_pool + p] = -INFINITY; // masked padding tail
            } else if (mode == 0) {
                // Realistic QSA ReLU scores: 40% zeros, 60% positive
                float r = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
                h_score[b * n_pool + p] = (r < 0.4f) ? 0.0f : std::exp(std::uniform_real_distribution<float>(-3.0f, 3.0f)(rng));
            } else if (mode == 1) {
                // Heavy exact ties (only 5 distinct values across all pools)
                int bucket = rng() % 5;
                h_score[b * n_pool + p] = (float) bucket * 1.25f;
            } else if (mode == 2) {
                // Degenerate all-zero (triggers n_ties > MAX_TIES fallback for large n_pool!)
                h_score[b * n_pool + p] = 0.0f;
            } else {
                // All -INFINITY
                h_score[b * n_pool + p] = -INFINITY;
            }
        }
    }

    float * d_score; int32_t * d_blocks; int32_t * d_extra;
    uint32_t * d_hist; uint32_t * d_done; uint32_t * d_tbin; uint32_t * d_rties;
    uint32_t * d_ecnt; uint32_t * d_tcnt; uint32_t * d_tkeys; int32_t * d_tpools;
    int32_t * d_kv_rows; int32_t * d_kv_cnt;

    CHECK(hipMalloc(&d_score,  h_score.size() * sizeof(float)));
    CHECK(hipMalloc(&d_blocks, h_blocks.size() * sizeof(int32_t)));
    CHECK(hipMalloc(&d_extra,  h_extra.size() * sizeof(int32_t)));
    CHECK(hipMalloc(&d_hist,   B * 4096 * sizeof(uint32_t)));
    CHECK(hipMalloc(&d_done,   B * sizeof(uint32_t)));
    CHECK(hipMalloc(&d_tbin,   B * sizeof(uint32_t)));
    CHECK(hipMalloc(&d_rties,  B * sizeof(uint32_t)));
    CHECK(hipMalloc(&d_ecnt,   B * sizeof(uint32_t)));
    CHECK(hipMalloc(&d_tcnt,   B * sizeof(uint32_t)));
    CHECK(hipMalloc(&d_tkeys,  B * MAX_TIES * sizeof(uint32_t)));
    CHECK(hipMalloc(&d_tpools, B * MAX_TIES * sizeof(int32_t)));
    CHECK(hipMalloc(&d_kv_rows, B * MAX_ACTIVE * sizeof(int32_t)));
    CHECK(hipMalloc(&d_kv_cnt,  B * sizeof(int32_t)));

    CHECK(hipMemset(d_hist, 0, B * 4096 * sizeof(uint32_t)));
    CHECK(hipMemset(d_done, 0, B * sizeof(uint32_t)));
    CHECK(hipMemset(d_ecnt, 0, B * sizeof(uint32_t)));
    CHECK(hipMemset(d_tcnt, 0, B * sizeof(uint32_t)));
    CHECK(hipMemcpy(d_score,  h_score.data(),  h_score.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_blocks, h_blocks.data(), h_blocks.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_extra,  h_extra.data(),  h_extra.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    const uint32_t G = (n_pool <= 8192) ? 8u : ((n_pool <= 16384) ? 16u : 32u);
    hipStream_t stream;
    CHECK(hipStreamCreate(&stream));

    hipGraph_t graph;
    hipGraphExec_t exec;
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    rdna3_qsa_topk_hist_kernel<<<dim3(G, B, 1), dim3(256, 1, 1), 0, stream>>>(
        d_score, d_hist, d_done, d_tbin, d_rties, n_pool, n_top, 1, n_pool);
    rdna3_qsa_topk_emit_kernel<<<dim3(G, B, 1), dim3(256, 1, 1), 0, stream>>>(
        d_score, d_blocks, d_extra, d_tbin, d_rties, d_done, d_ecnt, d_tcnt,
        d_tkeys, d_tpools, d_kv_rows, d_kv_cnt,
        n_kv, n_pool, kpool, n_extra, 1, n_pool, 1, kpool, 1, n_extra);
    CHECK(hipStreamEndCapture(stream, &graph));
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // CPU exact reference
    std::vector<std::set<int32_t>> ref_sets(B);
    for (int b = 0; b < B; ++b) {
        std::vector<int> idx(n_pool);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int c) {
            return h_score[b * n_pool + a] > h_score[b * n_pool + c];
        });
        int take = std::min(n_top, n_pool);
        for (int i = 0; i < take; ++i) {
            int p = idx[i];
            if (h_score[b * n_pool + p] > -INFINITY) {
                for (int k = 0; k < kpool; ++k) {
                    int c = h_blocks[p * kpool + k];
                    if (c >= 0 && c < n_kv) ref_sets[b].insert(c);
                }
            }
        }
        for (int e = 0; e < n_extra; ++e) {
            int c = h_extra[b * n_extra + e];
            if (c >= 0 && c < n_kv) ref_sets[b].insert(c);
        }
    }

    std::vector<int32_t> h_kv_rows(B * MAX_ACTIVE);
    std::vector<int32_t> h_kv_cnt(B);
    for (int r = 0; r < replays; ++r) {
        CHECK(hipGraphLaunch(exec, stream));
        CHECK(hipStreamSynchronize(stream));
        CHECK(hipMemcpy(h_kv_rows.data(), d_kv_rows, h_kv_rows.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(h_kv_cnt.data(),  d_kv_cnt,  h_kv_cnt.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            std::set<int32_t> got(h_kv_rows.begin() + b * MAX_ACTIVE, h_kv_rows.begin() + b * MAX_ACTIVE + h_kv_cnt[b]);
            if ((int)got.size() != h_kv_cnt[b] || got != ref_sets[b]) {
                fprintf(stderr, "FAIL TOPK [%s] replay=%d b=%d: got_cnt=%d uniq=%zu ref=%zu\n",
                        label, r, b, h_kv_cnt[b], got.size(), ref_sets[b].size());
                exit(1);
            }
        }
    }
    printf("PASS TOPK [%s] (B=%d n_pool=%d n_top=%d replays=%d cnt0=%d)\n", label, B, n_pool, n_top, replays, h_kv_cnt[0]);

    CHECK(hipGraphExecDestroy(exec));
    CHECK(hipGraphDestroy(graph));
    CHECK(hipStreamDestroy(stream));
    CHECK(hipFree(d_score)); CHECK(hipFree(d_blocks)); CHECK(hipFree(d_extra));
    CHECK(hipFree(d_hist)); CHECK(hipFree(d_done)); CHECK(hipFree(d_tbin)); CHECK(hipFree(d_rties));
    CHECK(hipFree(d_ecnt)); CHECK(hipFree(d_tcnt)); CHECK(hipFree(d_tkeys)); CHECK(hipFree(d_tpools));
    CHECK(hipFree(d_kv_rows)); CHECK(hipFree(d_kv_cnt));
}

static void test_fa_case(const char * label, int B, int n_active) {
    constexpr int MAX_ACTIVE = ggml_backend_cuda_context::rdna3_qsa_sparse_buf::MAX_ACTIVE;
    const int D = 256, H_kv = 2, H_q = 16, n_kv = 4096;
    const float scale = 1.0f / std::sqrt((float) D);
    const int split_k = std::min(16, 1024 / (B * H_q));

    std::mt19937 rng(123 + B * 31 + n_active);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> h_Q(H_q * B * D);
    for (float & x : h_Q) x = nd(rng);

    std::vector<block_q5_0> h_K(H_kv * n_kv * (D / 32));
    std::vector<block_q4_0> h_V(H_kv * n_kv * (D / 32));
    for (auto & b : h_K) {
        b.d = __float2half(std::uniform_real_distribution<float>(0.01f, 0.2f)(rng));
        for (int i = 0; i < 4; ++i)  b.qh[i] = (uint8_t)(rng() & 0xFF);
        for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t)(rng() & 0xFF);
    }
    for (auto & b : h_V) {
        b.d = __float2half(std::uniform_real_distribution<float>(0.01f, 0.2f)(rng));
        for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t)(rng() & 0xFF);
    }

    std::vector<int32_t> h_rows(B * MAX_ACTIVE, 0);
    std::vector<int32_t> h_cnt(B, n_active);
    for (int b = 0; b < B; ++b) {
        std::vector<int32_t> perm(n_kv);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < n_active; ++i) h_rows[b * MAX_ACTIVE + i] = perm[i];
    }

    float * d_Q; block_q5_0 * d_K; block_q4_0 * d_V;
    int32_t * d_rows; int32_t * d_cnt;
    float * d_parts; float2 * d_meta; float * d_dst;
    CHECK(hipMalloc(&d_Q, h_Q.size() * sizeof(float)));
    CHECK(hipMalloc(&d_K, h_K.size() * sizeof(block_q5_0)));
    CHECK(hipMalloc(&d_V, h_V.size() * sizeof(block_q4_0)));
    CHECK(hipMalloc(&d_rows, h_rows.size() * sizeof(int32_t)));
    CHECK(hipMalloc(&d_cnt, h_cnt.size() * sizeof(int32_t)));
    CHECK(hipMalloc(&d_parts, B * H_q * split_k * D * sizeof(float)));
    CHECK(hipMalloc(&d_meta,  B * H_q * split_k * sizeof(float2)));
    CHECK(hipMalloc(&d_dst,   B * H_q * D * sizeof(float)));

    CHECK(hipMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_K, h_K.data(), h_K.size() * sizeof(block_q5_0), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_V, h_V.data(), h_V.size() * sizeof(block_q4_0), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_rows, h_rows.data(), h_rows.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_cnt,  h_cnt.data(),  h_cnt.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    // Q layout: [D=256, B, H_q, 1] -> s01 = D, s02 = B*D
    const int64_t s01 = D, s02 = (int64_t) B * D;
    const int64_t s11 = (D / 32) * sizeof(block_q5_0), s12 = (int64_t) n_kv * s11;
    const int64_t s21 = (D / 32) * sizeof(block_q4_0), s22 = (int64_t) n_kv * s21;

    rdna3_flash_attn_qsa_gqa8_q5_0_q4_0<<<dim3(split_k, H_kv, B), dim3(32, 8, 1)>>>(
        d_Q, (const char *)d_K, (const char *)d_V, d_rows, d_cnt, d_parts, d_meta,
        scale, H_q, split_k, s01, s02, s11, s12, s21, s22);
    rdna3_qsa_combine_256<<<dim3(B, H_q, 1), dim3(256, 1, 1)>>>(d_parts, d_meta, d_dst, split_k);
    CHECK(hipDeviceSynchronize());

    std::vector<float> h_dst(B * H_q * D);
    CHECK(hipMemcpy(h_dst.data(), d_dst, h_dst.size() * sizeof(float), hipMemcpyDeviceToHost));

    // CPU FP64 reference
    double max_err = 0.0;
    std::vector<float> kf(D), vf(D);
    for (int b = 0; b < B; ++b) {
        for (int hq = 0; hq < H_q; ++hq) {
            int hkv = hq / 8;
            const float * qrow = &h_Q[(hq * B + b) * D];
            std::vector<double> dots(n_active);
            double mmax = -1e300;
            for (int i = 0; i < n_active; ++i) {
                int row = h_rows[b * MAX_ACTIVE + i];
                const block_q5_0 * kb = &h_K[(hkv * n_kv + row) * (D / 32)];
                for (int ib = 0; ib < D / 32; ++ib) dequant_q5_0_cpu(&kb[ib], &kf[ib * 32]);
                double s = 0.0;
                for (int d = 0; d < D; ++d) s += (double) qrow[d] * scale * (double) kf[d];
                dots[i] = s;
                mmax = std::max(mmax, s);
            }
            std::vector<double> acc(D, 0.0);
            double lsum = 0.0;
            for (int i = 0; i < n_active; ++i) {
                double w = std::exp(dots[i] - mmax);
                lsum += w;
                int row = h_rows[b * MAX_ACTIVE + i];
                const block_q4_0 * vb = &h_V[(hkv * n_kv + row) * (D / 32)];
                for (int ib = 0; ib < D / 32; ++ib) dequant_q4_0_cpu(&vb[ib], &vf[ib * 32]);
                for (int d = 0; d < D; ++d) acc[d] += w * (double) vf[d];
            }
            const float * gout = &h_dst[(b * H_q + hq) * D];
            for (int d = 0; d < D; ++d) {
                double ref = (lsum == 0.0) ? 0.0 : acc[d] / lsum;
                double err = std::fabs((double) gout[d] - ref);
                max_err = std::max(max_err, err);
            }
        }
    }
    if (max_err > 1e-4 || std::isnan(max_err)) {
        fprintf(stderr, "FAIL FA [%s]: max_abs_err=%.3e\n", label, max_err);
        exit(1);
    }
    printf("PASS FA   [%s] (B=%d n_active=%d split_k=%d max_abs_err=%.3e)\n", label, B, n_active, split_k, max_err);

    CHECK(hipFree(d_Q)); CHECK(hipFree(d_K)); CHECK(hipFree(d_V));
    CHECK(hipFree(d_rows)); CHECK(hipFree(d_cnt));
    CHECK(hipFree(d_parts)); CHECK(hipFree(d_meta)); CHECK(hipFree(d_dst));
}

int main() {
    test_topk_case("N=64_real",        4,    64, 512, 0, 5);
    test_topk_case("N=512_real",       4,   512, 512, 0, 5);
    test_topk_case("N=2048_real",      4,  2048, 512, 0, 5);
    test_topk_case("N=8192_real",      4,  8192, 512, 0, 5);
    test_topk_case("N=15872_real",     4, 15872, 512, 0, 5);
    test_topk_case("N=32768_real",     4, 32768, 512, 0, 5);
    test_topk_case("N=15872_ties",     4, 15872, 512, 1, 5);
    test_topk_case("N=15872_allzero",  4, 15872, 512, 2, 5);
    test_topk_case("N=2048_allninf",   4,  2048, 512, 3, 5);

    test_fa_case("B1_act0",    1,    0);
    test_fa_case("B1_act1",    1,    1);
    test_fa_case("B1_act7",    1,    7);
    test_fa_case("B2_act31",   2,   31);
    test_fa_case("B4_act512",  4,  512);
    test_fa_case("B4_act2048", 4, 2048);
    test_fa_case("B4_act2051", 4, 2051);
    printf("ALL WS-18B+A UNIT TESTS PASSED!\n");
    return 0;
}
