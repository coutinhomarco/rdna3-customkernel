#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>
#include <cstdio>

__global__ __launch_bounds__(1024, 1) void test_coop_kernel(int * buf) {
    cooperative_groups::grid_group g = cooperative_groups::this_grid();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x == 0) {
        buf[blockIdx.x] = blockIdx.x + 1;
    }
    g.sync();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int s = 0;
        for (int i = 0; i < gridDim.x; ++i) s += buf[i];
        buf[128] = s;
    }
}

int main() {
    int coop = 0;
    hipDeviceGetAttribute(&coop, hipDeviceAttributeCooperativeLaunch, 0);
    int max_blks = 0;
    hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, test_coop_kernel, 1024, 0);
    hipDeviceProp_t prop{};
    hipGetDeviceProperties(&prop, 0);
    printf("device=%s CUs=%d coop=%d max_blks_1024_per_cu=%d\n", prop.name, prop.multiProcessorCount, coop, max_blks);

    int * d_buf = nullptr;
    hipMalloc(&d_buf, 256 * sizeof(int));
    hipMemset(d_buf, 0, 256 * sizeof(int));

    hipStream_t stream;
    hipStreamCreate(&stream);

    void * args[] = { &d_buf };
    dim3 grid(64), block(1024);

    // Test 1: direct cooperative launch
    hipError_t e1 = hipLaunchCooperativeKernel((void *)test_coop_kernel, grid, block, args, 0, stream);
    hipStreamSynchronize(stream);
    int res1 = 0;
    hipMemcpy(&res1, d_buf + 128, sizeof(int), hipMemcpyDeviceToHost);
    printf("direct coop: err=%d (%s) sum=%d (expected 2080)\n", (int)e1, hipGetErrorString(e1), res1);

    // Test 2: cooperative launch inside HIP Graph capture!
    hipMemset(d_buf, 0, 256 * sizeof(int));
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    hipError_t eb = hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal);
    hipError_t e2 = hipLaunchCooperativeKernel((void *)test_coop_kernel, grid, block, args, 0, stream);
    hipError_t ee = hipStreamEndCapture(stream, &graph);
    printf("graph capture coop: begin=%d launch=%d (%s) end=%d (%s) graph=%p\n",
           (int)eb, (int)e2, hipGetErrorString(e2), (int)ee, hipGetErrorString(ee), (void*)graph);
    if (graph && ee == hipSuccess) {
        hipError_t ei = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        hipError_t el = (ei == hipSuccess) ? hipGraphLaunch(exec, stream) : ei;
        hipStreamSynchronize(stream);
        int res2 = 0;
        hipMemcpy(&res2, d_buf + 128, sizeof(int), hipMemcpyDeviceToHost);
        printf("graph exec coop: inst=%d (%s) launch=%d (%s) sum=%d (expected 2080)\n",
               (int)ei, hipGetErrorString(ei), (int)el, hipGetErrorString(el), res2);
    }
    return 0;
}
