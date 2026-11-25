#include <hip/hip_runtime_api.h>
#include <hip/hip_ext.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
struct Entry { hipEvent_t begin, end; std::string symbol; const char *api; };
thread_local bool active_hook{};
thread_local std::vector<Entry> entries;

void flush() {
    if (entries.empty()) return;
    hipEventSynchronize(entries.back().end);
    FILE *out = std::fopen(std::getenv("PREFILL_TRACE_FILE"),"a");
    for (auto &e : entries) {
        float elapsed = 0;
        if (hipEventElapsedTime(&elapsed,e.begin,e.end)==hipSuccess && out)
            std::fprintf(out,"%.6f\t%s\t%s\n",elapsed,e.api,e.symbol.c_str());
        hipEventDestroy(e.begin); hipEventDestroy(e.end);
    }
    if(out)std::fclose(out);
    entries.clear();
}
template <class Name, class Launch>
hipError_t record(const char *api, hipStream_t stream, Name name, Launch launch) {
    static const char *gate = std::getenv("PREFILL_TRACE_GATE");
    if (active_hook || !gate || access(gate,F_OK)) return launch();
    active_hook = true;
    const char *label=name();
    Entry entry{nullptr,nullptr,label?label:"unknown",api};
    hipEventCreate(&entry.begin); hipEventCreate(&entry.end);
    hipEventRecord(entry.begin,stream);
    auto status=launch();
    hipEventRecord(entry.end,stream);
    entries.push_back(std::move(entry));
    if(entries.size()>=256)flush();
    active_hook=false;
    return status;
}
}
extern "C" hipError_t hipStreamSynchronize(hipStream_t stream) {
    static auto fn=(decltype(&hipStreamSynchronize))dlsym(RTLD_NEXT,"hipStreamSynchronize");
    auto status=fn(stream);
    if(!active_hook && !entries.empty()){ active_hook=true; flush(); active_hook=false; }
    return status;
}
extern "C" hipError_t hipLaunchKernel(const void *kernel,dim3 grid,dim3 block,void **a,size_t mem,hipStream_t stream) {
    static auto fn=(decltype(&hipLaunchKernel))dlsym(RTLD_NEXT,"hipLaunchKernel");
    return record("host",stream,[&]{return hipKernelNameRefByPtr(kernel,stream);},[&]{return fn(kernel,grid,block,a,mem,stream);});
}
extern "C" hipError_t hipExtLaunchKernel(const void *kernel,dim3 grid,dim3 block,void **a,size_t mem,hipStream_t stream,hipEvent_t start,hipEvent_t end,int flags) {
    static auto fn=(decltype(&hipExtLaunchKernel))dlsym(RTLD_NEXT,"hipExtLaunchKernel");
    return record("host-ext",stream,[&]{return hipKernelNameRefByPtr(kernel,stream);},[&]{return fn(kernel,grid,block,a,mem,stream,start,end,flags);});
}
extern "C" hipError_t hipLaunchKernelExC(const hipLaunchConfig_t *cfg,const void *kernel,void **args) {
    static auto fn=(decltype(&hipLaunchKernelExC))dlsym(RTLD_NEXT,"hipLaunchKernelExC");
    return record("host-ex",cfg->stream,[&]{return hipKernelNameRefByPtr(kernel,cfg->stream);},[&]{return fn(cfg,kernel,args);});
}
extern "C" hipError_t hipModuleLaunchKernel(hipFunction_t kernel,unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,unsigned mem,hipStream_t stream,void **args,void **extra) {
    static auto fn=(decltype(&hipModuleLaunchKernel))dlsym(RTLD_NEXT,"hipModuleLaunchKernel");
    return record("module",stream,[&]{return hipKernelNameRef(kernel);},[&]{return fn(kernel,gx,gy,gz,bx,by,bz,mem,stream,args,extra);});
}
extern "C" hipError_t hipExtModuleLaunchKernel(hipFunction_t kernel,uint32_t gx,uint32_t gy,uint32_t gz,uint32_t bx,uint32_t by,uint32_t bz,size_t mem,hipStream_t stream,void **args,void **extra,hipEvent_t start,hipEvent_t end,uint32_t flags) {
    static auto fn=(decltype(&hipExtModuleLaunchKernel))dlsym(RTLD_NEXT,"hipExtModuleLaunchKernel");
    return record("module-ext",stream,[&]{return hipKernelNameRef(kernel);},[&]{return fn(kernel,gx,gy,gz,bx,by,bz,mem,stream,args,extra,start,end,flags);});
}
