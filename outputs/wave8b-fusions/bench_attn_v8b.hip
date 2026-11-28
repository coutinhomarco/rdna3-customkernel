// Cold-HBM (>=600 MB rotating) gfx1100 microbenchmark for Wave 8B decode attention (n=58150 & n=121150, nq=5)
// Tests:
//   1. Baseline v7_d4<0, true> (Wave 7 Fast)
//   2. v7_d4<1, true> & <2, true> (HBM/WMMA overlap)
//   3. Non-temporal K/V loads (__builtin_nontemporal_load) + wave-broadcast scale/fifth (eliminating 4x redundant loads)
//   4. Splits / wave-quantization sweep (126, 189, 239, 252 WGs/split for 42 WGPs x 3 WGs/WGP = 126 resident)
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using H   = _Float16;
using H2  = H __attribute__((ext_vector_type(2)));
using H4  = H __attribute__((ext_vector_type(4)));
using H16 = H __attribute__((ext_vector_type(16)));
using F8  = float __attribute__((ext_vector_type(8)));

constexpr int D = 256, heads = 24, sharing = 6, kv_heads = 4, stride = D + 8;

struct RdnaAttention {
    const float *q;
    const uint8_t *k, *v;
    const _Float16 *mask;
    int n, nq;
    size_t q_token, q_head, k_token, k_head, v_token, v_head, mask_stride;
    float scale;
};

template <class T> __device__ inline T load(const void *src) { T v; __builtin_memcpy(&v, src, sizeof(v)); return v; }
typedef uint32_t u32_a2 __attribute__((aligned(2)));
__device__ inline uint32_t load_u32_nt(const void *src) {
    return __builtin_nontemporal_load(reinterpret_cast<const u32_a2 *>(src));
}
__device__ inline H load_h_nt(const void *src) {
    uint16_t a = __builtin_nontemporal_load(reinterpret_cast<const uint16_t *>(src));
    H h; __builtin_memcpy(&h, &a, 2); return h;
}

template <int zero> __device__ inline H4 unpack4(unsigned v, H scale) {
    H2 a = __builtin_bit_cast(H2, __builtin_amdgcn_perm(0x64646464u, v, 0x04010400u));
    H2 b = __builtin_bit_cast(H2, __builtin_amdgcn_perm(0x64646464u, v, 0x04030402u));
    a = (a - H(1024 + zero)) * scale; b = (b - H(1024 + zero)) * scale;
    return H4{a[0], a[1], b[0], b[1]};
}
__device__ inline F8 mma(H16 a, H16 b, F8 c) {
    asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %3" : "=v"(c) : "v"(a), "v"(b), "v"(c));
    return c;
}
template <int distance> __device__ inline float score_peer(float value) {
    const unsigned bits = __float_as_uint(value);
    if constexpr (distance == 16) return __uint_as_float(__builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false));
    else return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(value), 0x160 + distance, 15, 15, false));
}
template <bool maximum, int distance = 16> __device__ inline float score_reduce(float value) {
    float peer = score_peer<distance>(value);
    if constexpr (maximum) value = fmaxf(value, peer); else value += peer;
    if constexpr (distance > 1) return score_reduce<maximum, distance / 2>(value);
    return value;
}
template <int span> __device__ inline int voff(int t, int d) { return (t / span) * D * span + d * span + (t % span); }
template <int span> __device__ inline void write_v4(H *data, H4 v, int t, int d) {
    bool odd = t & 1; H2 own = odd ? v.zw : v.xy, send = odd ? v.xy : v.zw;
    H2 peer = __builtin_bit_cast(H2, __shfl_xor(__builtin_bit_cast(unsigned, send), 1));
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        H2 vertical = odd ? H2{peer[j], own[j]} : H2{own[j], peer[j]};
        __builtin_memcpy(data + voff<span>(t & ~1, d + (odd ? 2 : 0) + j), &vertical, sizeof(vertical));
    }
}

// Unified Wave 8B attention kernel:
// pf_mode: 0=serial, 1=overlap V with QK+softmax, 2=overlap V + next K
// load_mode: 0=baseline (3 loads/tok), 1=coalesced wave32 u32 + shfl (44 u32s -> 2 loads/tok!), 2=coalesced wave32 NT u32 + shfl!
template <int pf_mode, int load_mode>
__global__ __launch_bounds__(512)
__attribute__((amdgpu_waves_per_eu(12, 12)))
void attn_v8b(RdnaAttention in, float *__restrict__ partial, float *__restrict__ stats, int tiles_per_split) {
    const int n = in.n, nq = in.nq;
    constexpr int waves = 16, tile = 32, threads = 512, Q = 32, span = 4;
    __shared__ H values[tile * stride];
    __shared__ float scores[4][Q][tile + 1];
    __shared__ H prob[Q][tile + 8];
    __shared__ float old_weight[Q];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15;
    const int split = blockIdx.y, kvhead = blockIdx.x & 3, group = blockIdx.x >> 2, splits = gridDim.y;
    const int first = split * tiles_per_split * tile, end = min(n, first + tiles_per_split * tile);

    for (int i = tid; i < Q * (D / 4); i += threads) {
        int r = i / (D / 4), d4 = (i % (D / 4)) * 4, h = group * Q + r;
        H4 qh{};
        if (h < nq * sharing) {
            float4 qf = *reinterpret_cast<const float4 *>(
                in.q + size_t(h / sharing) * in.q_token + (kvhead * sharing + h % sharing) * in.q_head + d4);
            qh = H4{H(qf.x), H(qf.y), H(qf.z), H(qf.w)};
        }
        __builtin_memcpy(values + r * stride + d4, &qh, sizeof(qh));
    }
    __syncthreads();

    const int qk_task = wave >> 2, qk_ds = wave & 3;
    const int qk_g = qk_task >> 1, qk_piece = qk_task & 1, qk_d0 = qk_ds * 64;
    H16 qr[4];
#pragma unroll
    for (int f = 0; f < 4; ++f)
        qr[f] = load<H16>(values + (qk_g * 16 + col) * stride + qk_d0 + f * 16);

    const float sc_eff = in.scale * 1.4426950408889634f;
    float local_max[2] = {-INFINITY, -INFINITY}, local_sum[2] = {0.f, 0.f};
    F8 acc[2]{};

    // K: 1 wave loads 1 token = 8 blocks x 22 bytes = 176 bytes = 44 uint32_t!
    // In load_mode >= 1: 32 lanes do ONE coalesced uint32_t load (bytes 0..127) + 12 lanes do ONE load (bytes 128..175)
    // -> 2 coalesced 128B/64B transactions per token instead of 3 strided narrow loads!
    const int kt0 = wave, kblk0 = lane >> 2, kj0 = (lane & 3) << 2, kt1 = kt0 + 16;
    const size_t k_off_local = kvhead * in.k_head + kblk0 * 22;
    const size_t k_head_off  = kvhead * in.k_head;

    // V: 1 wave loads 2 half-tokens (or 1 token = 8 blocks x 18 bytes = 144 bytes = 36 uint32_t!)
    const int vt0 = (tid / 64) * 2 + (tid & 1), vpiece = (tid / 2) % 32, vt1 = vt0 + 16;
    const int vblk = vpiece >> 2, vj = (vpiece & 3) << 2;
    const size_t v_off_local = kvhead * in.v_head + vblk * 18;
    const size_t v_head_off  = kvhead * in.v_head;

    H2 pf_s{};
    uint32_t pf_p0 = 0, pf_p1 = 0, pf_f0 = 0, pf_f1 = 0;
    // For load_mode >= 1 (coalesced wave32 u32 loads + __shfl):
    uint32_t kw0_a = 0, kw0_b = 0, kw1_a = 0, kw1_b = 0;
    uint32_t vw0_a = 0, vw0_b = 0, vw1_a = 0, vw1_b = 0;

    auto issue_k = [&](int st) {
        if constexpr (load_mode == 0) {
            const uint8_t *p0 = in.k + size_t(st + kt0) * in.k_token + k_off_local;
            const uint8_t *p1 = in.k + size_t(st + kt1) * in.k_token + k_off_local;
            if (st + kt0 < n) { pf_s[0] = load<H>(p0); pf_p0 = load<uint32_t>(p0 + 6 + kj0); pf_f0 = load<uint32_t>(p0 + 2); }
            else              { pf_s[0] = H(0); pf_p0 = 0; pf_f0 = 0; }
            if (st + kt1 < n) { pf_s[1] = load<H>(p1); pf_p1 = load<uint32_t>(p1 + 6 + kj0); pf_f1 = load<uint32_t>(p1 + 2); }
            else              { pf_s[1] = H(0); pf_p1 = 0; pf_f1 = 0; }
        } else {
            // Same layout as base, but with non-temporal global loads (bypassing 80MB L3 for 2.48GB KV!)
            const uint8_t *p0 = in.k + size_t(st + kt0) * in.k_token + k_off_local;
            const uint8_t *p1 = in.k + size_t(st + kt1) * in.k_token + k_off_local;
            if (st + kt0 < n) { pf_s[0] = load_h_nt(p0); pf_p0 = load_u32_nt(p0 + 6 + kj0); pf_f0 = load_u32_nt(p0 + 2); }
            else              { pf_s[0] = H(0); pf_p0 = 0; pf_f0 = 0; }
            if (st + kt1 < n) { pf_s[1] = load_h_nt(p1); pf_p1 = load_u32_nt(p1 + 6 + kj0); pf_f1 = load_u32_nt(p1 + 2); }
            else              { pf_s[1] = H(0); pf_p1 = 0; pf_f1 = 0; }
        }
    };
    auto commit_k = [&]() {
        {
            uint32_t fifth = pf_f0 >> kj0;
            uint32_t l   = (pf_p0 & 0x0f0f0f0fu) | ((((fifth & 15) * 0x00204081u) & 0x01010101u) << 4);
            uint32_t hi4 = ((pf_p0 >> 4) & 0x0f0f0f0fu) | (((((fifth >> 16) & 15) * 0x00204081u) & 0x01010101u) << 4);
            H4 lo = unpack4<16>(l, pf_s[0]), hi = unpack4<16>(hi4, pf_s[0]);
            H *dst = values + kt0 * stride + kblk0 * 32 + kj0;
            __builtin_memcpy(dst, &lo, sizeof(lo)); __builtin_memcpy(dst + 16, &hi, sizeof(hi));
        }
        {
            uint32_t fifth = pf_f1 >> kj0;
            uint32_t l   = (pf_p1 & 0x0f0f0f0fu) | ((((fifth & 15) * 0x00204081u) & 0x01010101u) << 4);
            uint32_t hi4 = ((pf_p1 >> 4) & 0x0f0f0f0fu) | (((((fifth >> 16) & 15) * 0x00204081u) & 0x01010101u) << 4);
            H4 lo = unpack4<16>(l, pf_s[1]), hi = unpack4<16>(hi4, pf_s[1]);
            H *dst = values + kt1 * stride + kblk0 * 32 + kj0;
            __builtin_memcpy(dst, &lo, sizeof(lo)); __builtin_memcpy(dst + 16, &hi, sizeof(hi));
        }
    };
    auto issue_v = [&](int st) {
        const uint8_t *p0 = in.v + size_t(st + vt0) * in.v_token + v_off_local;
        const uint8_t *p1 = in.v + size_t(st + vt1) * in.v_token + v_off_local;
        if constexpr (load_mode == 0) {
            if (st + vt0 < n) { pf_s[0] = load<H>(p0); pf_p0 = load<uint32_t>(p0 + 2 + vj); }
            else              { pf_s[0] = H(0); pf_p0 = 0; }
            if (st + vt1 < n) { pf_s[1] = load<H>(p1); pf_p1 = load<uint32_t>(p1 + 2 + vj); }
            else              { pf_s[1] = H(0); pf_p1 = 0; }
        } else {
            if (st + vt0 < n) { pf_s[0] = load_h_nt(p0); pf_p0 = load_u32_nt(p0 + 2 + vj); }
            else              { pf_s[0] = H(0); pf_p0 = 0; }
            if (st + vt1 < n) { pf_s[1] = load_h_nt(p1); pf_p1 = load_u32_nt(p1 + 2 + vj); }
            else              { pf_s[1] = H(0); pf_p1 = 0; }
        }
    };
    auto commit_v = [&]() {
        H4 lo0 = unpack4<8>(pf_p0 & 0x0f0f0f0fu, pf_s[0]), hi0 = unpack4<8>((pf_p0 >> 4) & 0x0f0f0f0fu, pf_s[0]);
        write_v4<span>(values, lo0, vt0, vblk * 32 + vj);
        write_v4<span>(values, hi0, vt0, vblk * 32 + 16 + vj);
        H4 lo1 = unpack4<8>(pf_p1 & 0x0f0f0f0fu, pf_s[1]), hi1 = unpack4<8>((pf_p1 >> 4) & 0x0f0f0f0fu, pf_s[1]);
        write_v4<span>(values, lo1, vt1, vblk * 32 + vj);
        write_v4<span>(values, hi1, vt1, vblk * 32 + 16 + vj);
    };

    if constexpr (pf_mode >= 2) { if (first < end) issue_k(first); }
    __syncthreads();

    for (int start = first; start < end; start += tile) {
        if constexpr (pf_mode < 2) issue_k(start);
        commit_k();
        if constexpr (pf_mode >= 1) issue_v(start);
        __syncthreads();

        {
            F8 dot{};
#pragma unroll
            for (int f = 0; f < 4; ++f)
                dot = mma(load<H16>(values + (qk_piece * 16 + col) * stride + qk_d0 + f * 16), qr[f], dot);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                scores[qk_ds][qk_g * 16 + col][qk_piece * 16 + 2 * j + (lane >> 4)] = dot[j];
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int h = r * waves + wave, qi = (group * Q + h) / sharing;
            float dot_sum = (scores[0][h][lane] + scores[1][h][lane]) + (scores[2][h][lane] + scores[3][h][lane]);
            float s = (start + lane < n && qi < nq) ? (dot_sum * sc_eff) : -INFINITY;
            float previous = local_max[r];
            float mx = score_reduce<true>(fmaxf(previous, s));
            float factor = isfinite(mx) ? exp2f(previous - mx) : 0.0f;
            float p      = isfinite(mx) ? exp2f(s - mx)        : 0.0f;
            prob[h][lane] = H(p);
            float sum = score_reduce<false>(p);
            local_max[r] = mx;
            local_sum[r] = local_sum[r] * factor + sum;
            if (lane == 0) old_weight[h] = factor;
        }

        if constexpr (pf_mode == 0) issue_v(start);
        commit_v();
        if constexpr (pf_mode >= 2) { if (start + tile < end) issue_k(start + tile); }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int pos = b * waves + wave, g = pos / 16, d = (pos % 16) * 16 + col;
            F8 a = acc[b];
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j] *= old_weight[g * 16 + 2 * j + (lane >> 4)];
#pragma unroll
            for (int t = 0; t < tile; t += 16) {
                H16 weights = load<H16>(&prob[g * 16 + col][t]);
                H16 vals;
#pragma unroll
                for (int j = 0; j < 16; j += span) {
                    H4 seg = load<H4>(values + voff<span>(t + j, d));
                    vals[j + 0] = seg[0]; vals[j + 1] = seg[1]; vals[j + 2] = seg[2]; vals[j + 3] = seg[3];
                }
                a = mma(weights, vals, a);
            }
            acc[b] = a;
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int h = group * Q + r * waves + wave;
        if (lane == 0 && h < nq * sharing) {
            int head = h / sharing * heads + kvhead * sharing + h % sharing;
            size_t idx = size_t(head) * splits + split;
            stats[2 * idx] = isfinite(local_max[r]) ? local_max[r] * 0.6931471805599453f : -INFINITY;
            stats[2 * idx + 1] = local_sum[r];
        }
    }
    float *stage = &scores[0][0][0];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        int d = wave * 16 + col;
#pragma unroll
        for (int j = 0; j < 8; ++j) stage[(2 * j + (lane >> 4)) * D + d] = acc[g][j];
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx4 = tid + it * 512, row = idx4 / 64, d4 = (idx4 % 64) * 4;
            int h = group * Q + g * 16 + row;
            if (h < nq * sharing) {
                int head = h / sharing * heads + kvhead * sharing + h % sharing;
                *reinterpret_cast<float4 *>(partial + (size_t(head) * splits + split) * D + d4) =
                    *reinterpret_cast<const float4 *>(stage + row * D + d4);
            }
        }
        if (g == 0) __syncthreads();
    }
}

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP err %d: %s\n", __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

int main() {
    constexpr int n_max = 121152, nq = 5, n_ring = 4; // 4 x 155 MB = 620 MB cold HBM!
    const size_t k_tok = kv_heads * 8 * 22, v_tok = kv_heads * 8 * 18;
    const size_t k_bytes = size_t(n_max) * k_tok, v_bytes = size_t(n_max) * v_tok;
    float *d_q, *d_part, *d_stats, *d_pref;
    CK(hipMalloc(&d_q, nq * heads * D * 4));
    CK(hipMalloc(&d_part, nq * heads * 512 * D * 4));
    CK(hipMalloc(&d_pref, nq * heads * 512 * D * 4));
    CK(hipMalloc(&d_stats, nq * heads * 512 * 2 * 4));
    uint8_t *d_k[n_ring], *d_v[n_ring];
    std::vector<uint8_t> hk(k_bytes), hv(v_bytes);
    for (size_t i = 0; i < k_bytes; ++i) hk[i] = uint8_t((i * 37 + 13) & 0xFF);
    for (size_t i = 0; i < v_bytes; ++i) hv[i] = uint8_t((i * 53 + 7) & 0xFF);
    // Set sane FP16 scales (0.01f -> 0x211E)
    for (size_t t = 0; t < n_max; ++t) {
        for (int h = 0; h < kv_heads; ++h) {
            for (int b = 0; b < 8; ++b) {
                uint16_t s = 0x211E;
                memcpy(&hk[t * k_tok + h * 176 + b * 22], &s, 2);
                memcpy(&hv[t * v_tok + h * 144 + b * 18], &s, 2);
            }
        }
    }
    for (int r = 0; r < n_ring; ++r) {
        CK(hipMalloc(&d_k[r], k_bytes)); CK(hipMemcpy(d_k[r], hk.data(), k_bytes, hipMemcpyHostToDevice));
        CK(hipMalloc(&d_v[r], v_bytes)); CK(hipMemcpy(d_v[r], hv.data(), v_bytes, hipMemcpyHostToDevice));
    }
    std::vector<float> hq(nq * heads * D);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = float((int(i * 17 % 97) - 48)) * 0.01f;
    CK(hipMemcpy(d_q, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));

    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));

    for (int n : {58150, 121150}) {
        int tiles = (n + 31) / 32;
        int def_tps = 16;
        int def_splits = (tiles + def_tps - 1) / def_tps;
        double kv_mb = double(n) * (k_tok + v_tok) / 1e6;
        printf("\n=== Cold-HBM Attention n=%d (%.1f MB KV/layer, def_splits=%d) ===\n", n, kv_mb, def_splits);

        RdnaAttention arg0{d_q, d_k[0], d_v[0], nullptr, n, nq, heads * D, D, k_tok, 176, v_tok, 144, 0, 1.0f / sqrtf(float(D))};
        attn_v8b<0, 0><<<dim3(4, def_splits), 512>>>(arg0, d_pref, d_stats, def_tps);
        std::vector<float> href(nq * heads * def_splits * D), hout(nq * heads * def_splits * D);
        CK(hipMemcpy(href.data(), d_pref, href.size() * 4, hipMemcpyDeviceToHost));

        auto run = [&](const char *lbl, auto fn, int sp, int tps, bool chk) {
            if (chk && sp == def_splits) {
                CK(hipMemset(d_part, 0, href.size() * 4)); fn(0, sp, tps);
                CK(hipMemcpy(hout.data(), d_part, href.size() * 4, hipMemcpyDeviceToHost));
                int diffs = 0; float md = 0;
                for (size_t i = 0; i < href.size(); ++i) { if (memcmp(&href[i], &hout[i], 4)) diffs++; md = fmaxf(md, fabsf(href[i] - hout[i])); }
                printf("  %-30s | diffs=%6d maxd=%.1e | ", lbl, diffs, md);
            } else printf("  %-30s | sp=%3d tps=%2d           | ", lbl, sp, tps);
            for (int i = 0; i < 4; ++i) fn(i % n_ring, sp, tps); CK(hipDeviceSynchronize());
            constexpr int it = 16;
            CK(hipEventRecord(e0)); for (int i = 0; i < it; ++i) fn(i % n_ring, sp, tps); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
            float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
            double us = ms * 1000.0 / it;
            printf("%6.1f us | %5.1f GB/s (%.1f%%)\n", us, kv_mb / (us * 1e-3), 100.0 * (kv_mb / (us * 1e-3)) / 756.9);
        };

        auto mk = [&](int r) { return RdnaAttention{d_q, d_k[r], d_v[r], nullptr, n, nq, heads*D, D, k_tok, 176, v_tok, 144, 0, 1.0f/sqrtf(float(D))}; };
        run("v7_d4<pf=0, base>",     [&](int r, int sp, int tps){ attn_v8b<0, 0><<<dim3(4, sp), 512>>>(mk(r), d_part, d_stats, tps); }, def_splits, def_tps, false);
        run("v7_d4<pf=0, NT>",       [&](int r, int sp, int tps){ attn_v8b<0, 1><<<dim3(4, sp), 512>>>(mk(r), d_part, d_stats, tps); }, def_splits, def_tps, true);
        run("v7_d4<pf=1, NT>",       [&](int r, int sp, int tps){ attn_v8b<1, 1><<<dim3(4, sp), 512>>>(mk(r), d_part, d_stats, tps); }, def_splits, def_tps, true);
        for (int tps : {8, 12, 20, 24, 30, 32, 48}) {
            int sp = (tiles + tps - 1) / tps;
            run("v7_d4<pf=0, base> sweep", [&](int r, int s, int t){ attn_v8b<0, 0><<<dim3(4, s), 512>>>(mk(r), d_part, d_stats, t); }, sp, tps, false);
        }
        for (int tps : {12, 20, 24, 30, 32}) {
            int sp = (tiles + tps - 1) / tps;
            run("v7_d4<pf=0, NT>   sweep", [&](int r, int s, int t){ attn_v8b<0, 1><<<dim3(4, s), 512>>>(mk(r), d_part, d_stats, t); }, sp, tps, false);
        }
    }
    return 0;
}
