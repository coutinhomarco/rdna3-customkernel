#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

struct Shape { int heads, tokens, stride; bool expose; };
int main(int argc,char **argv) try {
    if (argc!=3) throw std::runtime_error("usage: bench OUTPUT SEED");
    auto be=ggml_backend_cuda_init(0);
    std::ofstream dump(argv[1],std::ios::binary);
    if (!be || !dump) throw std::runtime_error("HIP initialization or output open failed");
    std::mt19937 rng(std::stoul(argv[2]));
    const std::vector<Shape> shapes={{48,4,48,false},{48,5,48,false},{48,4,96,false},{48,5,96,false},
                                     {32,5,32,false},{48,6,48,false},{48,5,48,true}};
    for (auto s:shapes) {
        auto ctx=ggml_init({8u<<20,nullptr,true});
        auto base=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,s.stride,s.tokens);
        auto x=s.stride==s.heads ? base :
               ggml_view_2d(ctx,base,s.heads,s.tokens,base->nb[1],(s.stride-s.heads)*sizeof(float));
        auto bias=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,s.heads);
        auto gain=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,s.heads);
        auto sum=ggml_add(ctx,x,bias);
        auto soft=ggml_softplus(ctx,sum);
        auto out=ggml_mul(ctx,soft,gain);
        ggml_set_output(out);
        if (s.expose) ggml_set_output(sum);
        auto graph=ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,out);
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);
        if (!buf) throw std::runtime_error("allocation failed");
        std::vector<float> values(s.stride*s.tokens),biases(s.heads),gains(s.heads);
        const auto random=[&]{return (int(rng()%65536)-32768)/8192.f;};
        for (auto &v:values) v=random()*8.f;
        for (auto &v:biases) v=random();
        for (auto &v:gains) v=random();
        const float limits[]={0.f,-0.f,20.f,std::nextafter(20.f,0.f),std::nextafter(20.f,21.f),-100.f,100.f};
        for (unsigned j=0;j<sizeof(limits)/sizeof(limits[0]);++j) {
            biases[j]=0;
            for (int t=0;t<s.tokens;++t) values[t*s.stride+s.stride-s.heads+j]=limits[j];
        }
        ggml_backend_tensor_set(base,values.data(),0,ggml_nbytes(base));
        ggml_backend_tensor_set(bias,biases.data(),0,ggml_nbytes(bias));
        ggml_backend_tensor_set(gain,gains.data(),0,ggml_nbytes(gain));
        std::fprintf(stderr,"GATE_CASE %d %d %d %d\n",s.heads,s.tokens,s.stride,int(s.expose));
        std::vector<double> us;
        for (int iter=0;iter<123;++iter) {
            auto start=std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(be,graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("graph failed");
            ggml_backend_synchronize(be);
            if (iter>=22) us.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
        }
        for (auto * y:{out,s.expose ? sum : nullptr}) {
            if (!y) continue;
            std::vector<float> result(ggml_nelements(y));
            ggml_backend_tensor_get(y,result.data(),0,ggml_nbytes(y));
            dump.write(reinterpret_cast<const char *>(result.data()),ggml_nbytes(y));
        }
        std::sort(us.begin(),us.end());
        std::printf("%d %d %d %d %.3f\n",s.heads,s.tokens,s.stride,int(s.expose),us[us.size()/2]);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    if (!dump) throw std::runtime_error("failed to write results");
    ggml_backend_free(be);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"%s\n",e.what()); return 1;
}
