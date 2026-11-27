// Cold-HBM (>=320 MB rotating) gfx1100 microbenchmark for IQ3_S & IQ3_XXS using coalesced act_panel
// vs current decode-once block_q8_1 path. Checks 0-ULP bit-exactness and VGPR/spill usage.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define QK_K 256
#define QK8_1 32

struct block_q8_1 {
    half2 ds;
    int8_t qs[QK8_1];
};
struct block_iq3_s {
    half d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t signs[QK_K / 8];
    uint8_t scales[QK_K / 64];
};
struct block_iq3_xxs {
    half d;
    uint8_t qs[3 * QK_K / 8];
};

__constant__ uint32_t c_iq3s_grid[512];
__constant__ uint32_t c_iq3xxs_grid[256];
__constant__ uint8_t  c_ksigns[128];

static __device__ __forceinline__ int dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}
static __device__ __forceinline__ int get_int_b2(const void * x, int i32) {
    const uint16_t * x16 = (const uint16_t *) x;
    int x32 = x16[2 * i32 + 0] | (int(x16[2 * i32 + 1]) << 16);
    return x32;
}
static __device__ __forceinline__ int vcmpne4(int a, int b) {
    int res = 0;
    for (int i = 0; i < 4; ++i) {
        if (((a >> (8 * i)) & 0xFF) != ((b >> (8 * i)) & 0xFF)) res |= (0xFF << (8 * i));
    }
    return res;
}
static __device__ __forceinline__ int vsub4(int a, int b) {
    int res = 0;
    for (int i = 0; i < 4; ++i) {
        uint8_t av = (a >> (8 * i)) & 0xFF;
        uint8_t bv = (b >> (8 * i)) & 0xFF;
        res |= int(uint8_t(av - bv)) << (8 * i);
    }
    return res;
}
static __device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) x += __shfl_xor(x, d);
    return x;
}

// Reference IQ3_S (exact Wave 6 project_iq3_s reading block_q8_1)
template <int cols, int waves, int rpw>
__global__ __launch_bounds__(32 * waves) void ref_iq3_s(
        const block_iq3_s * __restrict__ x, const block_q8_1 * __restrict__ y,
        float * __restrict__ dst, int kblocks, int stride_row, int sy, int sd) {
    const int lane = threadIdx.x & 31;
    const int first_row = blockIdx.x * (waves * rpw) + (threadIdx.x >> 5);
    const int grp = lane & 7, iqs = grp << 1, sc_idx = grp >> 1, sc_shift = (iqs << 1) & 4;
    float sums[rpw][cols]{};
    for (int b = lane >> 3; b < kblocks; b += 4) {
        int g[rpw][8], ls[rpw]; float dw[rpw];
#pragma unroll
        for (int r = 0; r < rpw; ++r) {
            const block_iq3_s * bq3 = x + (first_row + r * waves) * stride_row + b;
            const int2 qs_p = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
            const uint8_t * qs = reinterpret_cast<const uint8_t *>(&qs_p);
            const int qh = bq3->qh[grp];
            const int signs32 = get_int_b2(bq3->signs, grp);
            const uint8_t * sg8 = reinterpret_cast<const uint8_t *>(&signs32);
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                const int gp0 = c_iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                const int gp1 = c_iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
                const uint32_t sb = sg8[l0 >> 1];
                const int signs0 = vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0Cu) << 21), 0);
                const int signs1 = vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xC0u) << 17), 0);
                g[r][l0 + 0] = vsub4(gp0 ^ signs0, signs0);
                g[r][l0 + 1] = vsub4(gp1 ^ signs1, signs1);
            }
            ls[r] = 1 + 2 * ((bq3->scales[sc_idx] >> sc_shift) & 0x0F);
            dw[r] = __half2float(bq3->d);
        }
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            const block_q8_1 * bq8 = y + c * sy + b * 8 + grp;
            int u[8]; __builtin_memcpy(u, bq8->qs, 32);
            const float d8 = __low2float(bq8->ds);
#pragma unroll
            for (int r = 0; r < rpw; ++r) {
                int sumi = 0;
#pragma unroll
                for (int l = 0; l < 8; ++l) sumi = dp4a(g[r][l], u[l], sumi);
                sumi = __mul24(sumi, ls[r]);
                sums[r][c] += (dw[r] * d8) * sumi;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < rpw; ++r)
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            float s = warp_sum(sums[r][c]);
            if (lane == 0) dst[c * sd + first_row + r * waves] = s;
        }
}

// Wave 8A IQ3_S reading coalesced act_panel (2x b128 + 1x b32 per col!)
// act_panel tile = 1024 elems = 4 superblocks; tile_words = 256 + 32 = 288
// lane = 0..31 -> blk_in_tile = lane >> 3 (0..3), grp = lane & 7 (0..7)
// words[0..3] = panel + 4*lane, words[4..7] = panel + 4*(32+lane), d8 = panel[256 + lane]!
template <int cols, int waves, int rpw, bool use_pf>
__global__ __launch_bounds__(32 * waves) void panel_iq3_s(
        const block_iq3_s * __restrict__ x, const unsigned * __restrict__ packed,
        float * __restrict__ dst, int tiles, int stride_row, int sd) {
    constexpr int tile_words = 288;
    const int lane = threadIdx.x & 31;
    const int first_row = blockIdx.x * (waves * rpw) + (threadIdx.x >> 5);
    const int blk_off = lane >> 3;
    const int grp = lane & 7, iqs = grp << 1, sc_idx = grp >> 1, sc_shift = (iqs << 1) & 4;
    float sums[rpw][cols]{};

    auto decode_blk = [&](int t, int r, int (&gr)[8], int & lsr, float & dwr) {
        const block_iq3_s * bq3 = x + (first_row + r * waves) * stride_row + t * 4 + blk_off;
        uint64_t qs64; __builtin_memcpy(&qs64, bq3->qs + iqs * 4, 8);
        const uint8_t * qs = reinterpret_cast<const uint8_t *>(&qs64);
        const int qh = bq3->qh[grp];
        uint32_t signs32; __builtin_memcpy(&signs32, bq3->signs + grp * 4, 4);
        const uint8_t * sg8 = reinterpret_cast<const uint8_t *>(&signs32);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int gp0 = c_iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const int gp1 = c_iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const uint32_t sb = sg8[l0 >> 1];
            const int signs0 = vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0Cu) << 21), 0);
            const int signs1 = vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xC0u) << 17), 0);
            gr[l0 + 0] = vsub4(gp0 ^ signs0, signs0);
            gr[l0 + 1] = vsub4(gp1 ^ signs1, signs1);
        }
        lsr = 1 + 2 * ((bq3->scales[sc_idx] >> sc_shift) & 0x0F);
        dwr = __half2float(bq3->d);
    };

    for (int t = 0; t < tiles; ++t) {
        int g[rpw][8], ls[rpw]; float dw[rpw];
#pragma unroll
        for (int r = 0; r < rpw; ++r) decode_blk(t, r, g[r], ls[r], dw[r]);

#pragma unroll
        for (int c = 0; c < cols; ++c) {
            const unsigned * p = packed + (c * tiles + t) * tile_words;
            uint4 u0, u1;
            __builtin_memcpy(&u0, p + 4 * lane, 16);
            __builtin_memcpy(&u1, p + 4 * (32 + lane), 16);
            const float d8 = __uint_as_float(p[256 + lane]);
#pragma unroll
            for (int r = 0; r < rpw; ++r) {
                int sumi = 0;
                sumi = dp4a(g[r][0], int(u0.x), sumi);
                sumi = dp4a(g[r][1], int(u0.y), sumi);
                sumi = dp4a(g[r][2], int(u0.z), sumi);
                sumi = dp4a(g[r][3], int(u0.w), sumi);
                sumi = dp4a(g[r][4], int(u1.x), sumi);
                sumi = dp4a(g[r][5], int(u1.y), sumi);
                sumi = dp4a(g[r][6], int(u1.z), sumi);
                sumi = dp4a(g[r][7], int(u1.w), sumi);
                sumi = __mul24(sumi, ls[r]);
                sums[r][c] += (dw[r] * d8) * sumi;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < rpw; ++r)
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            float s = warp_sum(sums[r][c]);
            if (lane == 0) dst[c * sd + first_row + r * waves] = s;
        }
}

static __device__ __forceinline__ int neg4_nonzero(uint32_t gp, uint32_t m4) {
    uint32_t ones = __mul24(m4, 0x00204081u) & 0x01010101u;
    uint32_t mask = (ones << 8) - ones;
    return int((gp ^ mask) + ones);
}

// Fast IQ3_S with 2KB LDS grid + 4-op branchless sign negation (both q8_1 and act_panel!)
template <int cols, int waves, int rpw, bool use_panel>
__global__ __launch_bounds__(32 * waves) void fast_iq3_s(
        const block_iq3_s * __restrict__ x, const block_q8_1 * __restrict__ y, const unsigned * __restrict__ packed,
        float * __restrict__ dst, int kblocks, int stride_row, int sy, int sd) {
    __shared__ uint32_t s_grid[512];
    for (int i = threadIdx.x; i < 512; i += 32 * waves) s_grid[i] = c_iq3s_grid[i];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int first_row = blockIdx.x * (waves * rpw) + (threadIdx.x >> 5);
    const int blk_off = lane >> 3, grp = lane & 7, iqs = grp << 1, sc_idx = grp >> 1, sc_shift = (iqs << 1) & 4;
    const int tiles = kblocks >> 2;
    float sums[rpw][cols]{};

    for (int t = 0; t < tiles; ++t) {
        const int b = t * 4 + blk_off;
        int g[rpw][8], ls[rpw]; float dw[rpw];
#pragma unroll
        for (int r = 0; r < rpw; ++r) {
            const block_iq3_s * bq3 = x + (first_row + r * waves) * stride_row + b;
            uint64_t qs64; __builtin_memcpy(&qs64, bq3->qs + iqs * 4, 8);
            const uint8_t * qs = reinterpret_cast<const uint8_t *>(&qs64);
            const int qh = bq3->qh[grp];
            uint32_t s32; __builtin_memcpy(&s32, bq3->signs + grp * 4, 4);
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                uint32_t gp0 = s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                uint32_t gp1 = s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
                uint32_t sb = (s32 >> (4 * l0)) & 0xFFu;
                g[r][l0 + 0] = neg4_nonzero(gp0, sb & 0xFu);
                g[r][l0 + 1] = neg4_nonzero(gp1, sb >> 4);
            }
            ls[r] = 1 + 2 * ((bq3->scales[sc_idx] >> sc_shift) & 0x0F);
            dw[r] = __half2float(bq3->d);
        }
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            uint4 u0, u1; float d8;
            if constexpr (use_panel) {
                const unsigned * p = packed + (c * tiles + t) * 288;
                __builtin_memcpy(&u0, p + 4 * lane, 16);
                __builtin_memcpy(&u1, p + 4 * (32 + lane), 16);
                d8 = __uint_as_float(p[256 + lane]);
            } else {
                const block_q8_1 * bq8 = y + c * sy + b * 8 + grp;
                __builtin_memcpy(&u0, bq8->qs, 16);
                __builtin_memcpy(&u1, bq8->qs + 16, 16);
                d8 = __low2float(bq8->ds);
            }
#pragma unroll
            for (int r = 0; r < rpw; ++r) {
                int sumi = 0;
                sumi = dp4a(g[r][0], int(u0.x), sumi); sumi = dp4a(g[r][1], int(u0.y), sumi);
                sumi = dp4a(g[r][2], int(u0.z), sumi); sumi = dp4a(g[r][3], int(u0.w), sumi);
                sumi = dp4a(g[r][4], int(u1.x), sumi); sumi = dp4a(g[r][5], int(u1.y), sumi);
                sumi = dp4a(g[r][6], int(u1.z), sumi); sumi = dp4a(g[r][7], int(u1.w), sumi);
                sums[r][c] += (dw[r] * d8) * float(__mul24(sumi, ls[r]));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < rpw; ++r)
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            float s = warp_sum(sums[r][c]);
            if (lane == 0) dst[c * sd + first_row + r * waves] = s;
        }
}

// Reference IQ3_XXS
template <int cols, int waves, int rpw>
__global__ __launch_bounds__(32 * waves) void ref_iq3_xxs(
        const block_iq3_xxs * __restrict__ x, const block_q8_1 * __restrict__ y,
        float * __restrict__ dst, int kblocks, int stride_row, int sy, int sd) {
    const int lane = threadIdx.x & 31;
    const int first_row = blockIdx.x * (waves * rpw) + (threadIdx.x >> 5);
    const int grp = lane & 7, iqs = grp << 1;
    float sums[rpw][cols]{};
    for (int b = lane >> 3; b < kblocks; b += 4) {
        int g[rpw][8], ls[rpw]; float dw[rpw];
#pragma unroll
        for (int r = 0; r < rpw; ++r) {
            const block_iq3_xxs * bq3 = x + (first_row + r * waves) * stride_row + b;
            const int2 q3_p = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
            const uint8_t * q3 = reinterpret_cast<const uint8_t *>(&q3_p);
            const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + grp);
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                const int gp0 = c_iq3xxs_grid[q3[l0 + 0]];
                const int gp1 = c_iq3xxs_grid[q3[l0 + 1]];
                const uint32_t signs = c_ksigns[(aux32 >> (7 * l0 / 2)) & 127];
                const int signs0 = vcmpne4(signs & 0x08040201u, 0);
                const int signs1 = vcmpne4(signs & 0x80402010u, 0);
                g[r][l0 + 0] = vsub4(gp0 ^ signs0, signs0);
                g[r][l0 + 1] = vsub4(gp1 ^ signs1, signs1);
            }
            ls[r] = int(aux32 >> 28);
            dw[r] = __half2float(bq3->d);
        }
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            const block_q8_1 * bq8 = y + c * sy + b * 8 + grp;
            int u[8]; __builtin_memcpy(u, bq8->qs, 32);
            const float d8 = __low2float(bq8->ds);
#pragma unroll
            for (int r = 0; r < rpw; ++r) {
                int sumi = 0;
#pragma unroll
                for (int l = 0; l < 8; ++l) sumi = dp4a(g[r][l], u[l], sumi);
                sumi = (__mul24(ls[r], sumi) + sumi / 2) / 2;
                sums[r][c] += (dw[r] * d8) * sumi;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < rpw; ++r)
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            float s = warp_sum(sums[r][c]);
            if (lane == 0) dst[c * sd + first_row + r * waves] = s;
        }
}

// Wave 8A IQ3_XXS reading coalesced act_panel
template <int cols, int waves, int rpw>
__global__ __launch_bounds__(32 * waves) void panel_iq3_xxs(
        const block_iq3_xxs * __restrict__ x, const unsigned * __restrict__ packed,
        float * __restrict__ dst, int tiles, int stride_row, int sd) {
    constexpr int tile_words = 288;
    const int lane = threadIdx.x & 31;
    const int first_row = blockIdx.x * (waves * rpw) + (threadIdx.x >> 5);
    const int blk_off = lane >> 3, grp = lane & 7, iqs = grp << 1;
    float sums[rpw][cols]{};
    for (int t = 0; t < tiles; ++t) {
        int g[rpw][8], ls[rpw]; float dw[rpw];
#pragma unroll
        for (int r = 0; r < rpw; ++r) {
            const block_iq3_xxs * bq3 = x + (first_row + r * waves) * stride_row + t * 4 + blk_off;
            uint64_t q3_64; __builtin_memcpy(&q3_64, bq3->qs + iqs * 4, 8);
            const uint8_t * q3 = reinterpret_cast<const uint8_t *>(&q3_64);
            uint32_t aux32; __builtin_memcpy(&aux32, bq3->qs + 64 + grp * 4, 4);
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                const int gp0 = c_iq3xxs_grid[q3[l0 + 0]];
                const int gp1 = c_iq3xxs_grid[q3[l0 + 1]];
                const uint32_t signs = c_ksigns[(aux32 >> (7 * l0 / 2)) & 127];
                const int signs0 = vcmpne4(signs & 0x08040201u, 0);
                const int signs1 = vcmpne4(signs & 0x80402010u, 0);
                g[r][l0 + 0] = vsub4(gp0 ^ signs0, signs0);
                g[r][l0 + 1] = vsub4(gp1 ^ signs1, signs1);
            }
            ls[r] = int(aux32 >> 28);
            dw[r] = __half2float(bq3->d);
        }
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            const unsigned * p = packed + (c * tiles + t) * tile_words;
            uint4 u0, u1;
            __builtin_memcpy(&u0, p + 4 * lane, 16);
            __builtin_memcpy(&u1, p + 4 * (32 + lane), 16);
            const float d8 = __uint_as_float(p[256 + lane]);
#pragma unroll
            for (int r = 0; r < rpw; ++r) {
                int sumi = 0;
                sumi = dp4a(g[r][0], int(u0.x), sumi);
                sumi = dp4a(g[r][1], int(u0.y), sumi);
                sumi = dp4a(g[r][2], int(u0.z), sumi);
                sumi = dp4a(g[r][3], int(u0.w), sumi);
                sumi = dp4a(g[r][4], int(u1.x), sumi);
                sumi = dp4a(g[r][5], int(u1.y), sumi);
                sumi = dp4a(g[r][6], int(u1.z), sumi);
                sumi = dp4a(g[r][7], int(u1.w), sumi);
                sumi = (__mul24(ls[r], sumi) + sumi / 2) / 2;
                sums[r][c] += (dw[r] * d8) * sumi;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < rpw; ++r)
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            float s = warp_sum(sums[r][c]);
            if (lane == 0) dst[c * sd + first_row + r * waves] = s;
        }
}

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP err %d: %s\n", __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

int main() {
    uint32_t h_g3s[512], h_g3x[256]; uint8_t h_ks[128];
    for (int i = 0; i < 512; ++i) h_g3s[i] = 0x01030507u ^ (i * 0x02020202u);
    for (int i = 0; i < 256; ++i) h_g3x[i] = 0x01030507u ^ (i * 0x02020202u);
    for (int i = 0; i < 128; ++i) h_ks[i] = uint8_t(i ^ (i >> 1));
    CK(hipMemcpyToSymbol(c_iq3s_grid, h_g3s, sizeof(h_g3s)));
    CK(hipMemcpyToSymbol(c_iq3xxs_grid, h_g3x, sizeof(h_g3x)));
    CK(hipMemcpyToSymbol(c_ksigns, h_ks, sizeof(h_ks)));

    constexpr int cols = 5, n_ring = 9; // 9 x 38 MB = 342 MB cold HBM!
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));

    for (auto [rows, k] : std::vector<std::pair<int,int>>{{17408, 5120}, {5120, 17408}}) {
        int kb = k / 256, tiles = k / 1024, sy = k / 32;
        // Build matched block_q8_1 and act_panel
        std::vector<block_q8_1> h_q8(cols * sy);
        std::vector<unsigned> h_pan(cols * tiles * 288, 0);
        for (int c = 0; c < cols; ++c) {
            for (int bi = 0; bi < sy; ++bi) {
                float d = 0.01f + 0.003f * ((c * 17 + bi * 13) % 29);
                h_q8[c * sy + bi].ds = __floats2half2_rn(d, 0.0f);
                for (int j = 0; j < 32; ++j) h_q8[c * sy + bi].qs[j] = int8_t(((c * 31 + bi * 7 + j * 11) % 251) - 125);
                int t = bi / 32, g = bi % 32;
                unsigned * p = &h_pan[(c * tiles + t) * 288];
                uint32_t * qs32 = reinterpret_cast<uint32_t *>(h_q8[c * sy + bi].qs);
                for (int w = 0; w < 4; ++w) { p[4 * g + w] = qs32[w]; p[4 * (32 + g) + w] = qs32[4 + w]; }
                float dh = __half2float(__float2half(d));
                memcpy(&p[256 + g], &dh, 4);
            }
        }
        block_q8_1 *d_q8; unsigned *d_pan; float *d_ref, *d_out;
        CK(hipMalloc(&d_q8, h_q8.size() * sizeof(block_q8_1)));
        CK(hipMalloc(&d_pan, h_pan.size() * sizeof(unsigned)));
        CK(hipMalloc(&d_ref, cols * rows * 4));
        CK(hipMalloc(&d_out, cols * rows * 4));
        CK(hipMemcpy(d_q8, h_q8.data(), h_q8.size() * sizeof(block_q8_1), hipMemcpyHostToDevice));
        CK(hipMemcpy(d_pan, h_pan.data(), h_pan.size() * sizeof(unsigned), hipMemcpyHostToDevice));

        // IQ3_S
        {
            size_t nblk = size_t(rows) * kb;
            std::vector<block_iq3_s> h_w(nblk);
            for (size_t i = 0; i < nblk; ++i) {
                h_w[i].d = __float2half(0.015f + 0.002f * (i % 17));
                memset(h_w[i].qs, int(i & 0xff), sizeof(h_w[i].qs));
                memset(h_w[i].qh, int((i * 3) & 0xff), sizeof(h_w[i].qh));
                memset(h_w[i].signs, int((i * 7) & 0xff), sizeof(h_w[i].signs));
                memset(h_w[i].scales, int((i * 11) & 0xff), sizeof(h_w[i].scales));
            }
            block_iq3_s *d_w[n_ring];
            for (int r = 0; r < n_ring; ++r) { CK(hipMalloc(&d_w[r], nblk * sizeof(block_iq3_s))); CK(hipMemcpy(d_w[r], h_w.data(), nblk * sizeof(block_iq3_s), hipMemcpyHostToDevice)); }
            double mb = double(nblk * sizeof(block_iq3_s)) / 1e6;
            printf("\n=== Cold-HBM IQ3_S (%dx%d, %.1f MB, cols=%d) ===\n", rows, k, mb, cols);
            std::vector<float> href(cols * rows), hout(cols * rows);
            ref_iq3_s<cols, 8, 2><<<rows / 16, 256>>>(d_w[0], d_q8, d_ref, kb, kb, sy, rows);
            CK(hipMemcpy(href.data(), d_ref, cols * rows * 4, hipMemcpyDeviceToHost));
            auto run = [&](const char *lbl, auto fn, bool chk) {
                if (chk) {
                    CK(hipMemset(d_out, 0, cols * rows * 4)); fn(d_w[0], d_out); CK(hipMemcpy(hout.data(), d_out, cols * rows * 4, hipMemcpyDeviceToHost));
                    int diffs = 0; float md = 0;
                    for (size_t i = 0; i < href.size(); ++i) { if (hout[i] != href[i]) ++diffs; md = fmaxf(md, fabsf(hout[i] - href[i])); }
                    printf("  %-26s | diffs=%d maxd=%.2e | ", lbl, diffs, md);
                } else printf("  %-26s | ref               | ", lbl);
                for (int i = 0; i < n_ring; ++i) fn(d_w[i], d_out); CK(hipDeviceSynchronize());
                CK(hipEventRecord(e0)); for (int i = 0; i < 36; ++i) fn(d_w[i % n_ring], d_out); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
                float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1)); double us = ms * 1000.0 / 36.0;
                printf("%6.1f us | %5.1f GB/s (%4.1f%%)\n", us, mb * 1e6 / (us * 1e3), mb * 1e6 / (us * 1e3) / 756.9 * 100.0);
            };
            run("ref_iq3_s (w8,r2,q8_1)",     [&](block_iq3_s *w, float *o){ ref_iq3_s<cols, 8, 2><<<rows/16, 256>>>(w, d_q8, o, kb, kb, sy, rows); }, false);
            run("panel_iq3_s (w8,r2)",        [&](block_iq3_s *w, float *o){ panel_iq3_s<cols, 8, 2, false><<<rows/16, 256>>>(w, d_pan, o, tiles, kb, rows); }, true);
            run("panel_iq3_s (w8,r1)",        [&](block_iq3_s *w, float *o){ panel_iq3_s<cols, 8, 1, false><<<rows/8, 256>>>(w, d_pan, o, tiles, kb, rows); }, true);
            run("panel_iq3_s (w4,r2)",        [&](block_iq3_s *w, float *o){ panel_iq3_s<cols, 4, 2, false><<<rows/8, 128>>>(w, d_pan, o, tiles, kb, rows); }, true);
            run("panel_iq3_s (w4,r1)",        [&](block_iq3_s *w, float *o){ panel_iq3_s<cols, 4, 1, false><<<rows/4, 128>>>(w, d_pan, o, tiles, kb, rows); }, true);
            run("fast_iq3_s_lds (q8,w8,r2)",  [&](block_iq3_s *w, float *o){ fast_iq3_s<cols, 8, 2, false><<<rows/16, 256>>>(w, d_q8, d_pan, o, kb, kb, sy, rows); }, true);
            run("fast_iq3_s_lds (q8,w4,r1)",  [&](block_iq3_s *w, float *o){ fast_iq3_s<cols, 4, 1, false><<<rows/4, 128>>>(w, d_q8, d_pan, o, kb, kb, sy, rows); }, true);
            run("fast_iq3_s_lds (pan,w8,r2)", [&](block_iq3_s *w, float *o){ fast_iq3_s<cols, 8, 2, true> <<<rows/16, 256>>>(w, d_q8, d_pan, o, kb, kb, sy, rows); }, true);
            run("fast_iq3_s_lds (pan,w8,r1)", [&](block_iq3_s *w, float *o){ fast_iq3_s<cols, 8, 1, true> <<<rows/8, 256>>>(w, d_q8, d_pan, o, kb, kb, sy, rows); }, true);
            run("fast_iq3_s_lds (pan,w4,r1)", [&](block_iq3_s *w, float *o){ fast_iq3_s<cols, 4, 1, true> <<<rows/4, 128>>>(w, d_q8, d_pan, o, kb, kb, sy, rows); }, true);
            for (int r = 0; r < n_ring; ++r) CK(hipFree(d_w[r]));
        }

        // IQ3_XXS
        {
            size_t nblk = size_t(rows) * kb;
            std::vector<block_iq3_xxs> h_w(nblk);
            for (size_t i = 0; i < nblk; ++i) {
                h_w[i].d = __float2half(0.015f + 0.002f * (i % 17));
                memset(h_w[i].qs, int((i * 5) & 0xff), sizeof(h_w[i].qs));
            }
            block_iq3_xxs *d_w[n_ring];
            for (int r = 0; r < n_ring; ++r) { CK(hipMalloc(&d_w[r], nblk * sizeof(block_iq3_xxs))); CK(hipMemcpy(d_w[r], h_w.data(), nblk * sizeof(block_iq3_xxs), hipMemcpyHostToDevice)); }
            double mb = double(nblk * sizeof(block_iq3_xxs)) / 1e6;
            printf("\n=== Cold-HBM IQ3_XXS (%dx%d, %.1f MB, cols=%d) ===\n", rows, k, mb, cols);
            std::vector<float> href(cols * rows), hout(cols * rows);
            ref_iq3_xxs<cols, 4, 2><<<rows / 8, 128>>>(d_w[0], d_q8, d_ref, kb, kb, sy, rows);
            CK(hipMemcpy(href.data(), d_ref, cols * rows * 4, hipMemcpyDeviceToHost));
            auto run = [&](const char *lbl, auto fn, bool chk) {
                if (chk) {
                    CK(hipMemset(d_out, 0, cols * rows * 4)); fn(d_w[0], d_out); CK(hipMemcpy(hout.data(), d_out, cols * rows * 4, hipMemcpyDeviceToHost));
                    int diffs = 0; float md = 0;
                    for (size_t i = 0; i < href.size(); ++i) { if (hout[i] != href[i]) ++diffs; md = fmaxf(md, fabsf(hout[i] - href[i])); }
                    printf("  %-26s | diffs=%d maxd=%.2e | ", lbl, diffs, md);
                } else printf("  %-26s | ref               | ", lbl);
                for (int i = 0; i < n_ring; ++i) fn(d_w[i], d_out); CK(hipDeviceSynchronize());
                CK(hipEventRecord(e0)); for (int i = 0; i < 36; ++i) fn(d_w[i % n_ring], d_out); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
                float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1)); double us = ms * 1000.0 / 36.0;
                printf("%6.1f us | %5.1f GB/s (%4.1f%%)\n", us, mb * 1e6 / (us * 1e3), mb * 1e6 / (us * 1e3) / 756.9 * 100.0);
            };
            run("ref_iq3_xxs (w4,r2,q8_1)",   [&](block_iq3_xxs *w, float *o){ ref_iq3_xxs<cols, 4, 2><<<rows/8, 128>>>(w, d_q8, o, kb, kb, sy, rows); }, false);
            run("panel_iq3_xxs (w4,r2)",      [&](block_iq3_xxs *w, float *o){ panel_iq3_xxs<cols, 4, 2><<<rows/8, 128>>>(w, d_pan, o, tiles, kb, rows); }, true);
            run("panel_iq3_xxs (w8,r2)",      [&](block_iq3_xxs *w, float *o){ panel_iq3_xxs<cols, 8, 2><<<rows/16, 256>>>(w, d_pan, o, tiles, kb, rows); }, true);
            run("panel_iq3_xxs (w4,r1)",      [&](block_iq3_xxs *w, float *o){ panel_iq3_xxs<cols, 4, 1><<<rows/4, 128>>>(w, d_pan, o, tiles, kb, rows); }, true);
            run("panel_iq3_xxs (w8,r1)",      [&](block_iq3_xxs *w, float *o){ panel_iq3_xxs<cols, 8, 1><<<rows/8, 256>>>(w, d_pan, o, tiles, kb, rows); }, true);
            for (int r = 0; r < n_ring; ++r) CK(hipFree(d_w[r]));
        }
        CK(hipFree(d_q8)); CK(hipFree(d_pan)); CK(hipFree(d_ref)); CK(hipFree(d_out));
    }
    return 0;
}
