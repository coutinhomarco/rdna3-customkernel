// SPDX-License-Identifier: Apache-2.0
// Five verification positions times six query heads per KV head fit in
// two 16-row WMMA tiles. The Q/K/V format and inverse transform stay identical.
extern "C" int octave_five(const void *q, const uint8_t *cache, const int *table,
        const int *req, const int *length, float *partial, const int *ks, const int *vs,
        void *out, int num_blocks, int block, int table_width, int splits, int nsb,
        int64_t q0, int64_t q1, int64_t cb, int64_t ch, int64_t ct,
        int64_t o0, int64_t o1, hipStream_t stream) {
    using BF = __hip_bfloat16;
    constexpr int qheads=24, kvheads=4, queries=5, tail=258, row_tiles=2;
    int64_t mid1 = splits * int64_t(tail), mid0 = qheads * mid1;
    if (splits<1 || splits>192 || block%16 || ct%8) return int(hipErrorInvalidValue);
    #define RUN(N) octave_wmma::decode_wmma<4,false,N,BF,false> \
        <<<dim3(1,kvheads,(splits+N-1)/N),64*N,0,stream>>>( \
            static_cast<const BF*>(q),cache,table,req,length,partial,ks,0.0625f, \
            queries,qheads,kvheads,block,table_width,1,num_blocks,splits,64,row_tiles, \
            q0,q1,cb,ch,ct,mid0,mid1,tail,nullptr,0,0,nullptr,nullptr,0,nullptr,0)
    if (nsb==1) { RUN(1); }
    else if (nsb==2) { RUN(2); }
    else { return int(hipErrorInvalidValue); }
    #undef RUN
    octave::reduce_kernel<BF><<<dim3(queries,qheads),256,0,stream>>>(
        partial,static_cast<BF*>(out),vs,splits,mid0,mid1,tail,o0,o1);
    return int(hipGetLastError());
}
