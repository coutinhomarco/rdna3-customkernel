#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime_api.h>

// Q strides count floats, KV strides count bytes, and mask_stride counts halves.
// A null mask selects right-aligned causal attention for the benchmark.
struct RdnaAttention {
    const float *q;
    const uint8_t *k, *v;
    const _Float16 *mask;
    int n, nq;
    size_t q_token, q_head, k_token, k_head, v_token, v_head, mask_stride;
    float scale;
};
hipError_t rdna_decode(RdnaAttention in, float *out, float *partial, float *stats, float *middle,
                       float *midstats, int tile, int waves, int repeats, hipStream_t stream);
