// Cold-HBM (>=340 MB rotating) gfx1100 microbenchmark for:
//   1. Upgraded fused_iq4_swiglu (b64 header + b128 qs + prefetch) vs current Wave 6 fused_iq4_swiglu
//   2. Mixed & uniform split-wave fused SwiGLU: (IQ3_S, IQ4_XS), (Q5_K, Q5_K), (IQ3_S, IQ3_S)
//      using LDS grid + branchless sign-negation for IQ3_S!
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define QK_K 256

struct block_iq4_xs {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[QK_K / 64];
    uint8_t qs[QK_K / 2];
};
struct block_iq3_s {
    half d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t signs[QK_K / 8];
    uint8_t scales[QK_K / 64];
};
struct block_q5_K {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
};
struct alignas(16) Meta32 {
    float d8_0, d8_1;
    int dot2_0, dot2_1;
};

__constant__ int8_t   c_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
__constant__ uint32_t c_iq3s_grid[512];

static __device__ __forceinline__ int dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}
static __device__ __forceinline__ float warp_sum(float x) {
    x += __shfl_xor(x, 16); x += __shfl_xor(x, 8); x += __shfl_xor(x, 4); x += __shfl_xor(x, 2); x += __shfl_xor(x, 1);
    return x;
}
static __device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}
static __device__ __forceinline__ int2 iq4_table16(int q) {
    int lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo |= (int(uint8_t(c_iq4nl[(q >> (8 * i)) & 15])) << (8 * i));
        hi |= (int(uint8_t(c_iq4nl[(q >> (8 * i + 4)) & 15])) << (8 * i));
    }
    return make_int2(lo, hi);
}
static __device__ __forceinline__ int iq4_table16_lds(int q, const int8_t * s_lut, int & hi_out) {
    int lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo |= (int(uint8_t(s_lut[(q >> (8 * i)) & 15])) << (8 * i));
        hi |= (int(uint8_t(s_lut[(q >> (8 * i + 4)) & 15])) << (8 * i));
    }
    hi_out = hi;
    return lo;
}

// 1A. Current Wave 6 fused_iq4_swiglu (joint, waves=4, 7 narrow loads)
template <int cols, int waves>
__global__ __launch_bounds__(32 * waves) void swiglu_iq4_ref(
        const block_iq4_xs * __restrict__ gate, const block_iq4_xs * __restrict__ up,
        const unsigned * __restrict__ packed, float * __restrict__ out, int tiles, int row_stride, int rows) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = blockIdx.x * waves + wave, group = lane & 7;
    float a[cols]{}, b[cols]{};
    for (int t = 0; t < tiles; ++t) {
        const int off = row * row_stride + t * 4 + (lane >> 3);
        const block_iq4_xs & bg = gate[off], & bu = up[off];
        float dg = __half2float(bg.d), du = __half2float(bu.d);
        int fg = int(((bg.scales_l[group/2] >> (4*(group%2))) & 15) | (((bg.scales_h >> (2*group)) & 3) << 4)) - 32;
        int fu = int(((bu.scales_l[group/2] >> (4*(group%2))) & 15) | (((bu.scales_h >> (2*group)) & 3) << 4)) - 32;
        int2 xg[4], xu[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int qg, qu;
            __builtin_memcpy(&qg, bg.qs + 16*group + 4*j, 4);
            __builtin_memcpy(&qu, bu.qs + 16*group + 4*j, 4);
            xg[j] = iq4_table16(qg);
            xu[j] = iq4_table16(qu);
        }
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            const unsigned * p = packed + (c * tiles + t) * 288;
            unsigned w[8]; __builtin_memcpy(w, p + 4*lane, 16); __builtin_memcpy(w+4, p + 4*(32+lane), 16);
            float sc = __uint_as_float(p[256 + lane]);
            int ag = 0, au = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ag = dp4a(xg[j].x, w[j], ag); ag = dp4a(xg[j].y, w[j+4], ag);
                au = dp4a(xu[j].x, w[j], au); au = dp4a(xu[j].y, w[j+4], au);
            }
            a[c] += (dg * sc) * float(fg * ag);
            b[c] += (du * sc) * float(fu * au);
        }
    }
#pragma unroll
    for (int c = 0; c < cols; ++c) {
        float g = warp_sum(a[c]), u = warp_sum(b[c]);
        if (lane == 0) out[c * rows + row] = silu(g) * u;
    }
}

// 1B. Upgraded fused_iq4_swiglu: b64 header + b128 qs + split or joint!
template <int cols, int waves, bool split, bool pf>
__global__ __launch_bounds__(32 * waves) void swiglu_iq4_v8(
        const block_iq4_xs * __restrict__ gate, const block_iq4_xs * __restrict__ up,
        const unsigned * __restrict__ packed, float * __restrict__ out, int tiles, int row_stride, int rows) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row  = split ? blockIdx.x * (waves / 2) + (wave >> 1) : blockIdx.x * waves + wave;
    const int group = lane & 7, blk_off = lane >> 3;
    const bool is_gate = !(wave & 1);
    const block_iq4_xs * first = (split && !is_gate) ? up : gate;

    auto load1 = [&](const block_iq4_xs * base, int t, uint64_t & hdr, uint4 & qs) {
        const block_iq4_xs * bp = base + row * row_stride + t * 4 + blk_off;
        __builtin_memcpy(&hdr, bp, 8);
        __builtin_memcpy(&qs, bp->qs + 16 * group, 16);
    };
    auto unpack1 = [&](uint64_t hdr, uint4 qs, float & d, int & fac, int2 (&dec)[4]) {
        uint16_t dr = uint16_t(hdr & 0xFFFFu); half dh; __builtin_memcpy(&dh, &dr, 2);
        d = __half2float(dh);
        uint32_t sh = uint32_t((hdr >> 16) & 0xFFFFu), sl = uint32_t(hdr >> 32);
        fac = int(((sl >> (4 * group)) & 15u) | (((sh >> (2 * group)) & 3u) << 4)) - 32;
        dec[0] = iq4_table16(int(qs.x)); dec[1] = iq4_table16(int(qs.y));
        dec[2] = iq4_table16(int(qs.z)); dec[3] = iq4_table16(int(qs.w));
    };

    float a[cols]{}, b[cols]{};
    uint64_t hg = 0, hu = 0; uint4 qg = make_uint4(0,0,0,0), qu = make_uint4(0,0,0,0);
    if constexpr (pf) {
        if (tiles > 0) {
            load1(first, 0, hg, qg);
            if constexpr (!split) load1(up, 0, hu, qu);
        }
    }
    for (int t = 0; t < tiles; ++t) {
        if constexpr (!pf) {
            load1(first, t, hg, qg);
            if constexpr (!split) load1(up, t, hu, qu);
        }
        float dg, du; int fg, fu; int2 xg[4], xu[4];
        unpack1(hg, qg, dg, fg, xg);
        if constexpr (!split) unpack1(hu, qu, du, fu, xu);
        if constexpr (pf) {
            if (t + 1 < tiles) {
                load1(first, t + 1, hg, qg);
                if constexpr (!split) load1(up, t + 1, hu, qu);
            }
        }
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            const unsigned * p = packed + (c * tiles + t) * 288;
            uint4 u0, u1;
            __builtin_memcpy(&u0, p + 4*lane, 16);
            __builtin_memcpy(&u1, p + 4*(32+lane), 16);
            float sc = __uint_as_float(p[256 + lane]);
            int ag = 0;
            ag = dp4a(xg[0].x, int(u0.x), ag); ag = dp4a(xg[0].y, int(u1.x), ag);
            ag = dp4a(xg[1].x, int(u0.y), ag); ag = dp4a(xg[1].y, int(u1.y), ag);
            ag = dp4a(xg[2].x, int(u0.z), ag); ag = dp4a(xg[2].y, int(u1.z), ag);
            ag = dp4a(xg[3].x, int(u0.w), ag); ag = dp4a(xg[3].y, int(u1.w), ag);
            a[c] += (dg * sc) * float(__mul24(fg, ag));
            if constexpr (!split) {
                int au = 0;
                au = dp4a(xu[0].x, int(u0.x), au); au = dp4a(xu[0].y, int(u1.x), au);
                au = dp4a(xu[1].x, int(u0.y), au); au = dp4a(xu[1].y, int(u1.y), au);
                au = dp4a(xu[2].x, int(u0.z), au); au = dp4a(xu[2].y, int(u1.z), au);
                au = dp4a(xu[3].x, int(u0.w), au); au = dp4a(xu[3].y, int(u1.w), au);
                b[c] += (du * sc) * float(__mul24(fu, au));
            }
        }
    }
    if constexpr (split) {
        __shared__ float gates[waves / 2][cols];
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            a[c] = warp_sum(a[c]);
            if (is_gate && lane == 0) gates[wave >> 1][c] = a[c];
        }
        __syncthreads();
        if (!is_gate && lane == 0) {
#pragma unroll
            for (int c = 0; c < cols; ++c) out[c * rows + row] = silu(gates[wave >> 1][c]) * a[c];
        }
    } else {
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            float g = warp_sum(a[c]), u = warp_sum(b[c]);
            if (lane == 0) out[c * rows + row] = silu(g) * u;
        }
    }
}

// 2. Mixed split-wave SwiGLU: (IQ3_S gate, IQ4_XS up) sharing ONE act_panel + LDS iq3s_grid + branchless sign-neg!
static __device__ __forceinline__ int neg4_nonzero(uint32_t gp, uint32_t m4) {
    uint32_t ones = __mul24(m4, 0x00204081u) & 0x01010101u;
    uint32_t mask = (ones << 8) - ones;
    return int((gp ^ mask) + ones);
}

template <int cols, int waves>
__global__ __launch_bounds__(32 * waves) void swiglu_iq3s_iq4_split(
        const block_iq3_s * __restrict__ gate, const block_iq4_xs * __restrict__ up,
        const unsigned * __restrict__ packed, float * __restrict__ out, int tiles, int row_stride, int rows) {
    __shared__ uint32_t s_grid[512];
    for (int i = threadIdx.x; i < 512; i += 32 * waves) s_grid[i] = c_iq3s_grid[i];
    __syncthreads();

    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = blockIdx.x * (waves / 2) + (wave >> 1);
    const int grp = lane & 7, blk_off = lane >> 3;
    const bool is_gate = !(wave & 1);
    float acc[cols]{};

    if (is_gate) {
        const int iqs = grp << 1, sc_idx = grp >> 1, sc_shift = (iqs << 1) & 4;
        for (int t = 0; t < tiles; ++t) {
            const block_iq3_s * bq3 = gate + row * row_stride + t * 4 + blk_off;
            uint64_t qs64; __builtin_memcpy(&qs64, bq3->qs + iqs * 4, 8);
            const uint8_t * qs = reinterpret_cast<const uint8_t *>(&qs64);
            const int qh = bq3->qh[grp];
            uint32_t s32; __builtin_memcpy(&s32, bq3->signs + grp * 4, 4);
            int g[8];
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                uint32_t gp0 = s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                uint32_t gp1 = s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
                uint32_t sb = (s32 >> (4 * l0)) & 0xFFu;
                g[l0 + 0] = neg4_nonzero(gp0, sb & 0xFu);
                g[l0 + 1] = neg4_nonzero(gp1, sb >> 4);
            }
            const int ls = 1 + 2 * ((bq3->scales[sc_idx] >> sc_shift) & 0x0F);
            const float dw = __half2float(bq3->d);
#pragma unroll
            for (int c = 0; c < cols; ++c) {
                const unsigned * p = packed + (c * tiles + t) * 288;
                uint4 u0, u1; __builtin_memcpy(&u0, p + 4*lane, 16); __builtin_memcpy(&u1, p + 4*(32+lane), 16);
                const float d8 = __uint_as_float(p[256 + lane]);
                int sumi = 0;
                sumi = dp4a(g[0], int(u0.x), sumi); sumi = dp4a(g[1], int(u0.y), sumi);
                sumi = dp4a(g[2], int(u0.z), sumi); sumi = dp4a(g[3], int(u0.w), sumi);
                sumi = dp4a(g[4], int(u1.x), sumi); sumi = dp4a(g[5], int(u1.y), sumi);
                sumi = dp4a(g[6], int(u1.z), sumi); sumi = dp4a(g[7], int(u1.w), sumi);
                acc[c] += (dw * d8) * float(__mul24(sumi, ls));
            }
        }
    } else {
        for (int t = 0; t < tiles; ++t) {
            const block_iq4_xs * bp = up + row * row_stride + t * 4 + blk_off;
            uint64_t hdr; uint4 qs; __builtin_memcpy(&hdr, bp, 8); __builtin_memcpy(&qs, bp->qs + 16 * grp, 16);
            uint16_t dr = uint16_t(hdr & 0xFFFFu); half dh; __builtin_memcpy(&dh, &dr, 2);
            float du = __half2float(dh);
            uint32_t sh = uint32_t((hdr >> 16) & 0xFFFFu), sl = uint32_t(hdr >> 32);
            int fu = int(((sl >> (4 * grp)) & 15u) | (((sh >> (2 * grp)) & 3u) << 4)) - 32;
            int2 xu[4] = { iq4_table16(int(qs.x)), iq4_table16(int(qs.y)), iq4_table16(int(qs.z)), iq4_table16(int(qs.w)) };
#pragma unroll
            for (int c = 0; c < cols; ++c) {
                const unsigned * p = packed + (c * tiles + t) * 288;
                uint4 u0, u1; __builtin_memcpy(&u0, p + 4*lane, 16); __builtin_memcpy(&u1, p + 4*(32+lane), 16);
                const float d8 = __uint_as_float(p[256 + lane]);
                int au = 0;
                au = dp4a(xu[0].x, int(u0.x), au); au = dp4a(xu[0].y, int(u1.x), au);
                au = dp4a(xu[1].x, int(u0.y), au); au = dp4a(xu[1].y, int(u1.y), au);
                au = dp4a(xu[2].x, int(u0.z), au); au = dp4a(xu[2].y, int(u1.z), au);
                au = dp4a(xu[3].x, int(u0.w), au); au = dp4a(xu[3].y, int(u1.w), au);
                acc[c] += (du * d8) * float(__mul24(fu, au));
            }
        }
    }
    __shared__ float gates[waves / 2][cols];
#pragma unroll
    for (int c = 0; c < cols; ++c) {
        acc[c] = warp_sum(acc[c]);
        if (is_gate && lane == 0) gates[wave >> 1][c] = acc[c];
    }
    __syncthreads();
    if (!is_gate && lane == 0) {
#pragma unroll
        for (int c = 0; c < cols; ++c) out[c * rows + row] = silu(gates[wave >> 1][c]) * acc[c];
    }
}

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP err %d: %s\n", __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

int main() {
    uint32_t hgrid[512];
    for (int i = 0; i < 512; ++i) {
        uint8_t b0 = 1 + 2 * (i & 7), b1 = 1 + 2 * ((i >> 3) & 7), b2 = 1 + 2 * ((i >> 6) & 7), b3 = 1 + 2 * ((i * 3) & 7);
        hgrid[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    CK(hipMemcpyToSymbol(c_iq3s_grid, hgrid, sizeof(hgrid)));

    constexpr int rows = 17408, k = 5120, cols = 5, tiles = k / 1024, kb = k / 256, nrot = 4;
    // 4 rotating pairs: 4 * 2 * 47.3 MB = 378 MB > 80 MB L3!
    size_t sz4 = size_t(rows) * kb * sizeof(block_iq4_xs);
    size_t sz3 = size_t(rows) * kb * sizeof(block_iq3_s);
    std::vector<block_iq4_xs *> dg4(nrot), du4(nrot);
    std::vector<block_iq3_s *>  dg3(nrot);
    std::vector<uint8_t> h4(sz4), h3(sz3);
    for (size_t i = 0; i < sz4; ++i) h4[i] = uint8_t((i * 73 + 11) & 0xFF);
    for (size_t i = 0; i < sz3; ++i) h3[i] = uint8_t((i * 59 + 17) & 0xFF);
    for (int r = 0; r < rows * kb; ++r) {
        reinterpret_cast<block_iq4_xs *>(h4.data())[r].d = __float2half(0.01f);
        reinterpret_cast<block_iq3_s  *>(h3.data())[r].d = __float2half(0.01f);
    }
    for (int i = 0; i < nrot; ++i) {
        CK(hipMalloc(&dg4[i], sz4)); CK(hipMemcpy(dg4[i], h4.data(), sz4, hipMemcpyHostToDevice));
        CK(hipMalloc(&du4[i], sz4)); CK(hipMemcpy(du4[i], h4.data(), sz4, hipMemcpyHostToDevice));
        CK(hipMalloc(&dg3[i], sz3)); CK(hipMemcpy(dg3[i], h3.data(), sz3, hipMemcpyHostToDevice));
    }
    unsigned * d_pan; float * d_out;
    CK(hipMalloc(&d_pan, cols * tiles * 288 * 4));
    CK(hipMalloc(&d_out, cols * rows * 4));
    std::vector<unsigned> hp(cols * tiles * 288);
    for (size_t i = 0; i < hp.size(); ++i) hp[i] = (i % 288 >= 256) ? 0x3C23D70Au : uint32_t(0x0102FE03u ^ (i * 0x10101u));
    CK(hipMemcpy(d_pan, hp.data(), hp.size()*4, hipMemcpyHostToDevice));

    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    const double bytes_iq4_pair = 2.0 * sz4;
    const double bytes_mix_pair = double(sz3) + double(sz4);

    printf("\n=== Cold-HBM Fused SwiGLU (IQ4_XS, IQ4_XS) 17408x5120 (%.1f MB pair, cols=5) ===\n", bytes_iq4_pair / 1e6);
    std::vector<float> href(cols * rows), hout(cols * rows);
    swiglu_iq4_ref<cols, 4><<<rows/4, 128>>>(dg4[0], du4[0], d_pan, d_out, tiles, kb, rows);
    CK(hipMemcpy(href.data(), d_out, cols*rows*4, hipMemcpyDeviceToHost));
    auto bench4 = [&](const char *lbl, auto fn, bool chk) {
        if (chk) {
            CK(hipMemset(d_out, 0, cols*rows*4)); fn(0); CK(hipMemcpy(hout.data(), d_out, cols*rows*4, hipMemcpyDeviceToHost));
            int diffs = 0; float md = 0;
            for (size_t i = 0; i < href.size(); ++i) { if (memcmp(&href[i], &hout[i], 4)) diffs++; md = fmaxf(md, fabsf(href[i]-hout[i])); }
            printf("  %-30s | diffs=%d maxd=%.1e | ", lbl, diffs, md);
        } else printf("  %-30s | ref               | ", lbl);
        for (int i = 0; i < 8; ++i) fn(i % nrot); CK(hipDeviceSynchronize());
        constexpr int it = 24;
        CK(hipEventRecord(e0)); for (int i = 0; i < it; ++i) fn(i % nrot); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
        double us = ms * 1000.0 / it;
        printf("%6.1f us | %5.1f GB/s (%.1f%%)\n", us, bytes_iq4_pair / (us * 1e3), 100.0 * (bytes_iq4_pair / (us * 1e3)) / 756.9);
    };
    bench4("ref joint (w4, narrow)",  [&](int i){ swiglu_iq4_ref<cols, 4><<<rows/4, 128>>>(dg4[i], du4[i], d_pan, d_out, tiles, kb, rows); }, false);
    bench4("v8 joint  (w4, b64+b128)",[&](int i){ swiglu_iq4_v8<cols, 4, false, false><<<rows/4, 128>>>(dg4[i], du4[i], d_pan, d_out, tiles, kb, rows); }, true);
    bench4("v8 joint  (w4, +pf)",     [&](int i){ swiglu_iq4_v8<cols, 4, false, true> <<<rows/4, 128>>>(dg4[i], du4[i], d_pan, d_out, tiles, kb, rows); }, true);
    bench4("v8 split  (w8, b64+b128)",[&](int i){ swiglu_iq4_v8<cols, 8, true,  false><<<rows/4, 256>>>(dg4[i], du4[i], d_pan, d_out, tiles, kb, rows); }, true);
    bench4("v8 split  (w8, +pf)",     [&](int i){ swiglu_iq4_v8<cols, 8, true,  true> <<<rows/4, 256>>>(dg4[i], du4[i], d_pan, d_out, tiles, kb, rows); }, true);

    printf("\n=== Cold-HBM Mixed Fused SwiGLU (IQ3_S, IQ4_XS) 17408x5120 (%.1f MB pair, cols=5) ===\n", bytes_mix_pair / 1e6);
    auto benchm = [&](const char *lbl, auto fn) {
        for (int i = 0; i < 8; ++i) fn(i % nrot); CK(hipDeviceSynchronize());
        constexpr int it = 24;
        CK(hipEventRecord(e0)); for (int i = 0; i < it; ++i) fn(i % nrot); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
        double us = ms * 1000.0 / it;
        printf("  %-30s | %6.1f us | %5.1f GB/s (%.1f%%)\n", lbl, us, bytes_mix_pair / (us * 1e3), 100.0 * (bytes_mix_pair / (us * 1e3)) / 756.9);
    };
    benchm("split (IQ3_S+IQ4_XS, w8, LDS)", [&](int i){ swiglu_iq3s_iq4_split<cols, 8><<<rows/4, 256>>>(dg3[i], du4[i], d_pan, d_out, tiles, kb, rows); });
    benchm("split (IQ3_S+IQ4_XS, w4, LDS)", [&](int i){ swiglu_iq3s_iq4_split<cols, 4><<<rows/2, 128>>>(dg3[i], du4[i], d_pan, d_out, tiles, kb, rows); });
    return 0;
}
