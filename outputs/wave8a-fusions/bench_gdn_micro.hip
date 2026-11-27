// Cold-HBM (>=180 MB rotating across 48-layer scale) gfx1100 microbenchmark for Coalesced float4 GDN Recurrent Scan
// Tests BOTH decode (n_tokens=5, keep_rs_t=true) and prefill (n_tokens=256, keep_rs_t=false)
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

constexpr int S_v = 128, H = 48, H_qk = 16; // Qwen3.8-27B GDN: 48 value heads, 16 qk heads, head_dim=128

static __device__ __forceinline__ float warp_reduce_sum8(float x) {
    x += __shfl_xor(x, 4);
    x += __shfl_xor(x, 2);
    x += __shfl_xor(x, 1);
    return x;
}

// Reference: exact gated_delta_net_cuda<128, false, keep_rs_t, 4>
template <bool keep_rs_t>
__global__ __launch_bounds__(128, 2) void gdn_ref(
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ g, const float * __restrict__ beta, const float * __restrict__ curr_state,
        float * __restrict__ dst, float * __restrict__ state,
        int n_tokens, int64_t state_slot_stride, int K, float scale) {
    const int h_idx = blockIdx.x;
    const int lane = threadIdx.x;
    const int col_in_warp = lane / 8, lane_in_col = lane & 7;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * 4 + col_in_warp;
    const int iq1 = h_idx % H_qk;

    curr_state += h_idx * S_v * S_v + col * S_v;
    state      += h_idx * S_v * S_v;
    float * attn_data = dst + h_idx * S_v;

    float s_shard[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) s_shard[r] = curr_state[r * 8 + lane_in_col];

    for (int t = 0; t < n_tokens; ++t) {
        const float * q_t = q + t * H_qk * S_v + iq1 * S_v;
        const float * k_t = k + t * H_qk * S_v + iq1 * S_v;
        const float * v_t = v + t * H * S_v + h_idx * S_v;
        const float beta_val = beta[t * H + h_idx];
        const float g_val = expf(g[t * H + h_idx]);

        float k_reg[16], q_reg[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            int i = r * 8 + lane_in_col;
            k_reg[r] = k_t[i]; q_reg[r] = q_t[i];
        }
        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) kv_shard += s_shard[r] * k_reg[r];
        float kv_col = warp_reduce_sum8(kv_shard);
        float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            attn_partial += s_shard[r] * q_reg[r];
        }
        float attn_col = warp_reduce_sum8(attn_partial);
        if (lane_in_col == 0) attn_data[col] = attn_col * scale;
        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            int target_slot = n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * out_s = state + target_slot * state_slot_stride + col * S_v;
#pragma unroll
                for (int r = 0; r < 16; ++r) out_s[r * 8 + lane_in_col] = s_shard[r];
            }
        }
    }
    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < 16; ++r) state[col * S_v + r * 8 + lane_in_col] = s_shard[r];
    }
}

// Wave 8A Coalesced float4 GDN Scan:
// 8 lanes own 4 contiguous float4s each: i = r*32 + lane_in_col*4 + {0,1,2,3} (r=0..3)
// -> 4x 100%-coalesced global_load_b128 / global_store_b128 (128B per cacheline!) instead of 16x strided scalar b32!
// Optional LDS staging of q_t, k_t (128 floats each = 1 KB LDS total) shared by all 16 columns in the block!
template <bool keep_rs_t, bool lds_qk, int num_warps>
__global__ __launch_bounds__(32 * num_warps, 2) void gdn_v8_f4(
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ g, const float * __restrict__ beta, const float * __restrict__ curr_state,
        float * __restrict__ dst, float * __restrict__ state,
        int n_tokens, int64_t state_slot_stride, int K, float scale) {
    const int h_idx = blockIdx.x;
    const int lane = threadIdx.x;
    const int col_in_warp = lane >> 3, lane_in_col = lane & 7;
    const int col = (blockIdx.z * num_warps + threadIdx.y) * 4 + col_in_warp;
    const int iq1 = h_idx % H_qk;

    __shared__ float4 s_q[lds_qk ? 32 : 1], s_k[lds_qk ? 32 : 1];

    const float4 * cs4 = reinterpret_cast<const float4 *>(curr_state + h_idx * S_v * S_v + col * S_v);
    float * state_h = state + h_idx * S_v * S_v;
    float * attn_data = dst + h_idx * S_v;

    float4 s4[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s4[r] = cs4[r * 8 + lane_in_col];

    const int tid = threadIdx.y * 32 + lane;

    for (int t = 0; t < n_tokens; ++t) {
        const float4 * q4p = reinterpret_cast<const float4 *>(q + t * H_qk * S_v + iq1 * S_v);
        const float4 * k4p = reinterpret_cast<const float4 *>(k + t * H_qk * S_v + iq1 * S_v);
        const float *  v_t = v + t * H * S_v + h_idx * S_v;
        const float beta_val = beta[t * H + h_idx];
        const float g_val = expf(g[t * H + h_idx]);

        float4 k4[4], q4[4];
        if constexpr (lds_qk) {
            if (tid < 32) { s_q[tid] = q4p[tid]; s_k[tid] = k4p[tid]; }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 4; ++r) { k4[r] = s_k[r * 8 + lane_in_col]; q4[r] = s_q[r * 8 + lane_in_col]; }
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) { k4[r] = k4p[r * 8 + lane_in_col]; q4[r] = q4p[r * 8 + lane_in_col]; }
        }

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            kv_shard = fmaf(s4[r].x, k4[r].x, kv_shard);
            kv_shard = fmaf(s4[r].y, k4[r].y, kv_shard);
            kv_shard = fmaf(s4[r].z, k4[r].z, kv_shard);
            kv_shard = fmaf(s4[r].w, k4[r].w, kv_shard);
        }
        float kv_col = warp_reduce_sum8(kv_shard);
        float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s4[r].x = fmaf(g_val, s4[r].x, k4[r].x * delta_col);
            s4[r].y = fmaf(g_val, s4[r].y, k4[r].y * delta_col);
            s4[r].z = fmaf(g_val, s4[r].z, k4[r].z * delta_col);
            s4[r].w = fmaf(g_val, s4[r].w, k4[r].w * delta_col);
            attn_partial = fmaf(s4[r].x, q4[r].x, attn_partial);
            attn_partial = fmaf(s4[r].y, q4[r].y, attn_partial);
            attn_partial = fmaf(s4[r].z, q4[r].z, attn_partial);
            attn_partial = fmaf(s4[r].w, q4[r].w, attn_partial);
        }
        float attn_col = warp_reduce_sum8(attn_partial);
        if (lane_in_col == 0) attn_data[col] = attn_col * scale;
        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            int target_slot = n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float4 * out4 = reinterpret_cast<float4 *>(state_h + target_slot * state_slot_stride + col * S_v);
#pragma unroll
                for (int r = 0; r < 4; ++r) out4[r * 8 + lane_in_col] = s4[r];
            }
        }
        if constexpr (lds_qk) {
            __syncthreads();
        }
    }
    if constexpr (!keep_rs_t) {
        float4 * out4 = reinterpret_cast<float4 *>(state_h + col * S_v);
#pragma unroll
        for (int r = 0; r < 4; ++r) out4[r * 8 + lane_in_col] = s4[r];
    }
}

// Wave 8A v2: Full-Wave32 128-float column (32 lanes x float4 = 512B 100%-coalesced burst!),
// C columns per wave (reusing q_t/k_t/expf across C columns), optional non-temporal stores!
typedef float vf4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ float warp_reduce_sum32(float x) {
    x += __shfl_xor(x, 16);
    x += __shfl_xor(x, 8);
    x += __shfl_xor(x, 4);
    x += __shfl_xor(x, 2);
    x += __shfl_xor(x, 1);
    return x;
}

template <bool keep_rs_t, int cols_per_wave, int num_warps, bool nt_store>
__global__ __launch_bounds__(32 * num_warps, 2) void gdn_v8_w32(
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ g, const float * __restrict__ beta, const float * __restrict__ curr_state,
        float * __restrict__ dst, float * __restrict__ state,
        int n_tokens, int64_t state_slot_stride, int K, float scale) {
    const int h_idx = blockIdx.x;
    const int lane  = threadIdx.x; // 0..31 -> covers 4 contiguous floats: lane*4 .. lane*4+3
    const int col0  = (blockIdx.z * num_warps + threadIdx.y) * cols_per_wave;
    const int iq1   = h_idx % H_qk;

    const vf4 * cs_base = reinterpret_cast<const vf4 *>(curr_state + h_idx * S_v * S_v + col0 * S_v);
    float * state_h     = state + h_idx * S_v * S_v;
    float * attn_data   = dst + h_idx * S_v;

    vf4 s[cols_per_wave];
#pragma unroll
    for (int c = 0; c < cols_per_wave; ++c) {
        if constexpr (nt_store) {
            s[c] = __builtin_nontemporal_load(cs_base + c * 32 + lane);
        } else {
            s[c] = cs_base[c * 32 + lane];
        }
    }

    for (int t = 0; t < n_tokens; ++t) {
        const vf4 qv = reinterpret_cast<const vf4 *>(q + t * H_qk * S_v + iq1 * S_v)[lane];
        const vf4 kv = reinterpret_cast<const vf4 *>(k + t * H_qk * S_v + iq1 * S_v)[lane];
        const float * v_t = v + t * H * S_v + h_idx * S_v;
        const float beta_val = beta[t * H + h_idx];
        const float g_val    = expf(g[t * H + h_idx]);

#pragma unroll
        for (int c = 0; c < cols_per_wave; ++c) {
            const int col = col0 + c;
            float kv_part = fmaf(s[c][0], kv[0], fmaf(s[c][1], kv[1], fmaf(s[c][2], kv[2], s[c][3] * kv[3])));
            float kv_col  = warp_reduce_sum32(kv_part);
            float delta   = (v_t[col] - g_val * kv_col) * beta_val;
            s[c][0] = fmaf(g_val, s[c][0], kv[0] * delta);
            s[c][1] = fmaf(g_val, s[c][1], kv[1] * delta);
            s[c][2] = fmaf(g_val, s[c][2], kv[2] * delta);
            s[c][3] = fmaf(g_val, s[c][3], kv[3] * delta);
            float ap = fmaf(s[c][0], qv[0], fmaf(s[c][1], qv[1], fmaf(s[c][2], qv[2], s[c][3] * qv[3])));
            float ac = warp_reduce_sum32(ap);
            if (lane == 0) attn_data[col] = ac * scale;
        }
        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            int target_slot = n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                vf4 * out_base = reinterpret_cast<vf4 *>(state_h + target_slot * state_slot_stride + col0 * S_v);
#pragma unroll
                for (int c = 0; c < cols_per_wave; ++c) {
                    if constexpr (nt_store) {
                        __builtin_nontemporal_store(s[c], out_base + c * 32 + lane);
                    } else {
                        out_base[c * 32 + lane] = s[c];
                    }
                }
            }
        }
    }
    if constexpr (!keep_rs_t) {
        vf4 * out_base = reinterpret_cast<vf4 *>(state_h + col0 * S_v);
#pragma unroll
        for (int c = 0; c < cols_per_wave; ++c) {
            if constexpr (nt_store) {
                __builtin_nontemporal_store(s[c], out_base + c * 32 + lane);
            } else {
                out_base[c * 32 + lane] = s[c];
            }
        }
    }
}

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP err %d: %s\n", __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

int main() {
    // Rotate across 48 independent layer states (48 x 3.15 MB = 151 MB read + 48 x 5 x 3.15 MB = 755 MB write = 100% cold HBM!)
    constexpr int n_layers = 48;
    constexpr int max_tok = 256, K_slots = 5;
    const size_t st_elems = size_t(H) * S_v * S_v; // 786,432 floats = 3.146 MB per layer
    float *d_q, *d_k, *d_v, *d_g, *d_b, *d_dst_ref, *d_dst, *d_st_in, *d_st_out, *d_st_ref;
    CK(hipMalloc(&d_q, max_tok * H_qk * S_v * 4));
    CK(hipMalloc(&d_k, max_tok * H_qk * S_v * 4));
    CK(hipMalloc(&d_v, max_tok * H * S_v * 4));
    CK(hipMalloc(&d_g, max_tok * H * 4));
    CK(hipMalloc(&d_b, max_tok * H * 4));
    CK(hipMalloc(&d_dst_ref, max_tok * H * S_v * 4));
    CK(hipMalloc(&d_dst,     max_tok * H * S_v * 4));
    CK(hipMalloc(&d_st_in,   n_layers * st_elems * 4));
    CK(hipMalloc(&d_st_out,  n_layers * K_slots * st_elems * 4));
    CK(hipMalloc(&d_st_ref,  K_slots * st_elems * 4));

    std::vector<float> hq(max_tok * H_qk * S_v), hk(max_tok * H_qk * S_v), hv(max_tok * H * S_v), hg(max_tok * H), hb(max_tok * H), hs(st_elems);
    for (size_t i = 0; i < hq.size(); ++i) { hq[i] = float((int(i*13%97)-48))*0.01f; hk[i] = float((int(i*17%89)-44))*0.01f; }
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = float((int(i*19%83)-41))*0.01f;
    for (size_t i = 0; i < hg.size(); ++i) { hg[i] = -0.05f - 0.01f*(i%10); hb[i] = 0.2f + 0.02f*(i%10); }
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = float((int(i*7%101)-50))*0.005f;
    CK(hipMemcpy(d_q, hq.data(), hq.size()*4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_k, hk.data(), hk.size()*4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_v, hv.data(), hv.size()*4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_g, hg.data(), hg.size()*4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_b, hb.data(), hb.size()*4, hipMemcpyHostToDevice));
    for (int l = 0; l < n_layers; ++l) CK(hipMemcpy(d_st_in + l * st_elems, hs.data(), st_elems * 4, hipMemcpyHostToDevice));

    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    float scale = 1.0f / sqrtf(float(S_v));

    // 1. DECODE: n_tokens=5, keep_rs_t=true (48 layers rotating!)
    {
        int nt = 5;
        printf("\n=== Cold-HBM GDN DECODE (n_tokens=%d, keep_rs_t=true, 48 layers x 3.15MB in + 5x3.15MB out) ===\n", nt);
        gdn_ref<true><<<dim3(H, 1, 8), dim3(32, 4, 1)>>>(d_q, d_k, d_v, d_g, d_b, d_st_in, d_dst_ref, d_st_ref, nt, st_elems, K_slots, scale);
        std::vector<float> href(nt * H * S_v), hout(nt * H * S_v);
        CK(hipMemcpy(href.data(), d_dst_ref, href.size()*4, hipMemcpyDeviceToHost));
        auto run = [&](const char *lbl, auto fn, bool chk) {
            if (chk) {
                CK(hipMemset(d_dst, 0, href.size()*4)); fn(0); CK(hipMemcpy(hout.data(), d_dst, href.size()*4, hipMemcpyDeviceToHost));
                float md = 0; for (size_t i = 0; i < href.size(); ++i) md = fmaxf(md, fabsf(hout[i] - href[i]));
                printf("  %-28s | maxd=%.2e | ", lbl, md);
            } else printf("  %-28s | ref           | ", lbl);
            for (int l = 0; l < n_layers; ++l) fn(l); CK(hipDeviceSynchronize());
            CK(hipEventRecord(e0)); for (int l = 0; l < n_layers; ++l) fn(l); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
            float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
            printf("%6.2f us/layer (%5.2f ms / 48 layers)\n", ms * 1000.0 / n_layers, ms);
        };
        run("ref (scalar, 4w)", [&](int l){ gdn_ref<true><<<dim3(H,1,8), dim3(32,4,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, false);
        run("v8_f4 (noLDS, 4w)", [&](int l){ gdn_v8_f4<true, false, 4><<<dim3(H,1,8), dim3(32,4,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
        run("v8_f4 (ldsQK, 4w)", [&](int l){ gdn_v8_f4<true, true,  4><<<dim3(H,1,8), dim3(32,4,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
        run("v8_f4 (noLDS, 8w)", [&](int l){ gdn_v8_f4<true, false, 8><<<dim3(H,1,4), dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
        run("v8_f4 (ldsQK, 8w)", [&](int l){ gdn_v8_f4<true, true,  8><<<dim3(H,1,4), dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
        run("v8_w32 (C1, 8w, reg)",  [&](int l){ gdn_v8_w32<true, 1, 8, false><<<dim3(H,1,16), dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
        run("v8_w32 (C2, 8w, reg)",  [&](int l){ gdn_v8_w32<true, 2, 8, false><<<dim3(H,1,8),  dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
        run("v8_w32 (C4, 4w, reg)",  [&](int l){ gdn_v8_w32<true, 4, 4, false><<<dim3(H,1,8),  dim3(32,4,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
        run("v8_w32 (C4, 8w, reg)",  [&](int l){ gdn_v8_w32<true, 4, 8, false><<<dim3(H,1,4),  dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
        run("v8_w32 (C1, 8w, NT)",   [&](int l){ gdn_v8_w32<true, 1, 8, true> <<<dim3(H,1,16), dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
        run("v8_w32 (C2, 8w, NT)",   [&](int l){ gdn_v8_w32<true, 2, 8, true> <<<dim3(H,1,8),  dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
        run("v8_w32 (C4, 4w, NT)",   [&](int l){ gdn_v8_w32<true, 4, 4, true> <<<dim3(H,1,8),  dim3(32,4,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
        run("v8_w32 (C4, 8w, NT)",   [&](int l){ gdn_v8_w32<true, 4, 8, true> <<<dim3(H,1,4),  dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*K_slots*st_elems, nt, st_elems, K_slots, scale); }, true);
    }

    // 2. PREFILL: n_tokens=256, keep_rs_t=false
    {
        int nt = 256;
        printf("\n=== Cold-HBM GDN PREFILL (n_tokens=%d, keep_rs_t=false, 48 layers) ===\n", nt);
        gdn_ref<false><<<dim3(H, 1, 8), dim3(32, 4, 1)>>>(d_q, d_k, d_v, d_g, d_b, d_st_in, d_dst_ref, d_st_ref, nt, st_elems, 1, scale);
        std::vector<float> href(nt * H * S_v), hout(nt * H * S_v);
        CK(hipMemcpy(href.data(), d_dst_ref, href.size()*4, hipMemcpyDeviceToHost));
        auto run = [&](const char *lbl, auto fn, bool chk) {
            if (chk) {
                CK(hipMemset(d_dst, 0, href.size()*4)); fn(0); CK(hipMemcpy(hout.data(), d_dst, href.size()*4, hipMemcpyDeviceToHost));
                float md = 0; for (size_t i = 0; i < href.size(); ++i) md = fmaxf(md, fabsf(hout[i] - href[i]));
                printf("  %-28s | maxd=%.2e | ", lbl, md);
            } else printf("  %-28s | ref           | ", lbl);
            for (int l = 0; l < 12; ++l) fn(l); CK(hipDeviceSynchronize());
            CK(hipEventRecord(e0)); for (int l = 0; l < n_layers; ++l) fn(l); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
            float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
            printf("%6.2f us/layer (%5.2f ms / 48 layers)\n", ms * 1000.0 / n_layers, ms);
        };
        run("ref (scalar, 4w)", [&](int l){ gdn_ref<false><<<dim3(H,1,8), dim3(32,4,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*st_elems, nt, st_elems, 1, scale); }, false);
        run("v8_f4 (noLDS, 4w)", [&](int l){ gdn_v8_f4<false, false, 4><<<dim3(H,1,8), dim3(32,4,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*st_elems, nt, st_elems, 1, scale); }, true);
        run("v8_f4 (ldsQK, 4w)", [&](int l){ gdn_v8_f4<false, true,  4><<<dim3(H,1,8), dim3(32,4,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*st_elems, nt, st_elems, 1, scale); }, true);
        run("v8_f4 (noLDS, 8w)", [&](int l){ gdn_v8_f4<false, false, 8><<<dim3(H,1,4), dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*st_elems, nt, st_elems, 1, scale); }, true);
        run("v8_f4 (ldsQK, 8w)", [&](int l){ gdn_v8_f4<false, true,  8><<<dim3(H,1,4), dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*st_elems, nt, st_elems, 1, scale); }, true);
        run("v8_w32 (C1, 8w, reg)",  [&](int l){ gdn_v8_w32<false, 1, 8, false><<<dim3(H,1,16), dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*st_elems, nt, st_elems, 1, scale); }, true);
        run("v8_w32 (C2, 8w, reg)",  [&](int l){ gdn_v8_w32<false, 2, 8, false><<<dim3(H,1,8),  dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*st_elems, nt, st_elems, 1, scale); }, true);
        run("v8_w32 (C4, 4w, reg)",  [&](int l){ gdn_v8_w32<false, 4, 4, false><<<dim3(H,1,8),  dim3(32,4,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*st_elems, nt, st_elems, 1, scale); }, true);
        run("v8_w32 (C4, 8w, reg)",  [&](int l){ gdn_v8_w32<false, 4, 8, false><<<dim3(H,1,4),  dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*st_elems, nt, st_elems, 1, scale); }, true);
        run("v8_w32 (C4, 8w, NT)",   [&](int l){ gdn_v8_w32<false, 4, 8, true> <<<dim3(H,1,4),  dim3(32,8,1)>>>(d_q,d_k,d_v,d_g,d_b, d_st_in+l*st_elems, d_dst, d_st_out+l*st_elems, nt, st_elems, 1, scale); }, true);
    }
    return 0;
}
