#include "ggml.h"
#include "mask.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <vector>

// Same xorshift and quantizer as the ggml operator fixture. Values are
// dequantized from their actual packed bytes before the double-precision dot.
static uint32_t rng=0x490d17;
static float sample() {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return (int(rng & 65535)-32768)*(1.0f/8192);
}
static std::vector<unsigned char> quantized(ggml_type type,int n) {
    constexpr int d=256, batch=256;
    const size_t stride=ggml_row_size(type,d);
    std::vector<float> input(d*batch);
    std::vector<unsigned char> output(stride*4*n);
    for(int r=0;r<4*n;r+=batch) {
        const int count=std::min(batch,4*n-r);
        std::generate_n(input.data(),count*d,sample);
        if(ggml_quantize_chunk(type,input.data(),output.data()+r*stride,0,count,d,nullptr)!=count*stride)
            std::abort();
    }
    return output;
}
int main(int argc,char **argv) {
    if(argc!=5)return 2;
    constexpr int d=256,heads=24;
    const int n=std::atoi(argv[1]), nq=std::atoi(argv[2]);
    const bool bias=std::atoi(argv[3])!=0;
    ggml_context *ctx=ggml_init({1U<<20,nullptr,true});
    std::vector<float> queries(size_t(nq)*heads*d);
    std::generate(queries.begin(),queries.end(),sample);
    auto k=quantized(GGML_TYPE_Q5_0,n);
    auto v=quantized(GGML_TYPE_Q4_0,n);
    const auto kstride=ggml_row_size(GGML_TYPE_Q5_0,d),vstride=ggml_row_size(GGML_TYPE_Q4_0,d);
    const auto key=ggml_get_type_traits(GGML_TYPE_Q5_0)->to_float;
    const auto value=ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float;
    std::ofstream out(argv[4],std::ios::binary);
    for(int q:{0,1,nq/3,nq/2,nq-2,nq-1}) {
        for(int h:{0,7,23}) {
            std::array<double,d> result{};
            if(q!=nq-1) { // MASK_EMPTY in the paired operator run.
                const float *query=queries.data()+(size_t(q)*heads+h)*d;
                std::vector<double> scores(n,-INFINITY);
                double mx=-INFINITY;
                for(int t=0;t<n;++t) {
                    if(t>n-nq+q)continue;
                    double mask=bias ? test_mask(t,q,n,nq) : 0;
                    if(!std::isfinite(mask))continue;
                    float decoded[d];key(k.data()+(size_t(h/6)*n+t)*kstride,decoded,d);
                    double dot=0;
                    for(int j=0;j<d;++j)dot+=double(query[j])*decoded[j];
                    scores[t]=dot/16+mask;
                    mx=std::max(mx,scores[t]);
                }
                double denom=0;
                for(int t=0;t<n;++t) {
                    if(!std::isfinite(scores[t]))continue;
                    const double p=std::exp(scores[t]-mx);
                    float decoded[d];value(v.data()+(size_t(h/6)*n+t)*vstride,decoded,d);
                    for(int j=0;j<d;++j)result[j]+=p*decoded[j];
                    denom+=p;
                }
                if(denom>0)for(auto &x:result)x/=denom;
            }
            out.write(reinterpret_cast<const char*>(result.data()),sizeof(result));
        }
    }
    ggml_free(ctx);
    return out?0:1;
}
