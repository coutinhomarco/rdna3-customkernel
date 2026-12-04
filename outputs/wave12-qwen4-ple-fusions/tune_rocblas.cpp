#define ROCBLAS_BETA_FEATURES_API
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>

static void bench_shape(rocblas_handle handle, int M, int N, int K, bool bf16, FILE * tsv) {
    rocblas_datatype dt_ab = bf16 ? rocblas_datatype_bf16_r : rocblas_datatype_f16_r;
    rocblas_datatype dt_cd = bf16 ? rocblas_datatype_f32_r  : rocblas_datatype_f16_r;
    rocblas_datatype dt_cp = bf16 ? rocblas_datatype_f32_r  : rocblas_datatype_f16_r;

    size_t nA = (size_t)M * K;
    size_t nB = (size_t)K * N;
    size_t nC = (size_t)M * N;
    void *dA, *dB, *dC;
    hipMalloc(&dA, nA * 2); hipMalloc(&dB, nB * 2); hipMalloc(&dC, nC * (bf16 ? 4 : 2));

    std::vector<uint16_t> hA(nA), hB(nB);
    uint32_t rng = 123456789u;
    auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((int32_t)(rng >> 16) / 65536.0f) - 0.5f;
    };
    if (bf16) {
        for (size_t i = 0; i < nA; ++i) { __hip_bfloat16 v = __float2bfloat16(next_f() * 0.25f); memcpy(&hA[i], &v, 2); }
        for (size_t i = 0; i < nB; ++i) { __hip_bfloat16 v = __float2bfloat16(next_f() * 0.25f); memcpy(&hB[i], &v, 2); }
    } else {
        for (size_t i = 0; i < nA; ++i) { __half v = __float2half(next_f() * 0.25f); memcpy(&hA[i], &v, 2); }
        for (size_t i = 0; i < nB; ++i) { __half v = __float2half(next_f() * 0.25f); memcpy(&hB[i], &v, 2); }
    }
    hipMemcpy(dA, hA.data(), nA * 2, hipMemcpyHostToDevice);
    hipMemcpy(dB, hB.data(), nB * 2, hipMemcpyHostToDevice);

    float alpha_f = 1.0f, beta_f = 0.0f;
    __half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
    const void * alpha = bf16 ? (const void*)&alpha_f : (const void*)&alpha_h;
    const void * beta  = bf16 ? (const void*)&beta_f  : (const void*)&beta_h;

    rocblas_int n_sol = 0;
    rocblas_gemm_ex_get_solutions(handle, rocblas_operation_transpose, rocblas_operation_none,
        M, N, K, alpha, dA, dt_ab, K, dB, dt_ab, K, beta, dC, dt_cd, M, dC, dt_cd, M,
        dt_cp, rocblas_gemm_algo_solution_index, 0, nullptr, &n_sol);
    std::vector<rocblas_int> sols(n_sol);
    if (n_sol > 0) {
        rocblas_gemm_ex_get_solutions(handle, rocblas_operation_transpose, rocblas_operation_none,
            M, N, K, alpha, dA, dt_ab, K, dB, dt_ab, K, beta, dC, dt_cd, M, dC, dt_cd, M,
            dt_cp, rocblas_gemm_algo_solution_index, 0, sols.data(), &n_sol);
    }

    auto run_once = [&](rocblas_gemm_algo algo, rocblas_int sol_idx) -> rocblas_status {
        return rocblas_gemm_ex(handle, rocblas_operation_transpose, rocblas_operation_none,
            M, N, K, alpha, dA, dt_ab, K, dB, dt_ab, K, beta, dC, dt_cd, M, dC, dt_cd, M,
            dt_cp, algo, sol_idx, 0);
    };

    auto time_sol = [&](rocblas_gemm_algo algo, rocblas_int sol_idx, int reps) -> double {
        for (int i = 0; i < 3; ++i) {
            if (run_once(algo, sol_idx) != rocblas_status_success) return 1e18;
        }
        hipDeviceSynchronize();
        hipEvent_t e0, e1;
        hipEventCreate(&e0); hipEventCreate(&e1);
        hipEventRecord(e0);
        for (int i = 0; i < reps; ++i) run_once(algo, sol_idx);
        hipEventRecord(e1);
        hipEventSynchronize(e1);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, e0, e1);
        hipEventDestroy(e0); hipEventDestroy(e1);
        return (ms * 1000.0) / reps;
    };

    // Reference output
    run_once(rocblas_gemm_algo_standard, 0);
    hipDeviceSynchronize();
    std::vector<float> ref(nC);
    if (bf16) {
        hipMemcpy(ref.data(), dC, nC * 4, hipMemcpyDeviceToHost);
    } else {
        std::vector<__half> tmp(nC);
        hipMemcpy(tmp.data(), dC, nC * 2, hipMemcpyDeviceToHost);
        for (size_t i = 0; i < nC; ++i) ref[i] = __half2float(tmp[i]);
    }
    double def_us = time_sol(rocblas_gemm_algo_standard, 0, 40);

    std::vector<std::pair<double, rocblas_int>> cands;
    for (int i = 0; i < n_sol; ++i) {
        double us = time_sol(rocblas_gemm_algo_solution_index, sols[i], 25);
        if (us < def_us * 0.96) cands.push_back({us, sols[i]});
    }
    std::sort(cands.begin(), cands.end());

    double best_us = def_us;
    rocblas_int best_sol = 0;
    float best_err = 0.0f;
    std::vector<float> got(nC);
    std::vector<__half> tmp_h(bf16 ? 0 : nC);
    for (auto [us, sid] : cands) {
        hipMemset(dC, 0, nC * (bf16 ? 4 : 2));
        if (run_once(rocblas_gemm_algo_solution_index, sid) != rocblas_status_success) continue;
        hipDeviceSynchronize();
        if (bf16) {
            hipMemcpy(got.data(), dC, nC * 4, hipMemcpyDeviceToHost);
        } else {
            hipMemcpy(tmp_h.data(), dC, nC * 2, hipMemcpyDeviceToHost);
            for (size_t i = 0; i < nC; ++i) got[i] = __half2float(tmp_h[i]);
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < nC; ++i) {
            float e = fabsf(got[i] - ref[i]);
            if (e > max_err) max_err = e;
        }
        if (max_err < 5e-2f) {
            best_us = time_sol(rocblas_gemm_algo_solution_index, sid, 40);
            best_sol = sid;
            best_err = max_err;
            break;
        }
    }
    printf("M=%4d N=%3d K=%4d %s | def=%7.2f us | best=%11d (%7.2f us, %.2fx, err=%.2e)\n",
           M, N, K, bf16 ? "BF16" : " F16", def_us, best_sol, best_us, def_us / best_us, best_err);
    if (tsv && best_sol != 0 && def_us / best_us >= 1.05) {
        fprintf(tsv, "%d\t%d\t%d\t%s\t%d\t%.2f\t%.2f\t%.2f\t%.2e\n",
                M, N, K, bf16 ? "BF16" : "F16", best_sol, def_us, best_us, def_us / best_us, best_err);
    }
    hipFree(dA); hipFree(dB); hipFree(dC);
}

int main() {
    char ver[256] = {};
    rocblas_get_version_string(ver, sizeof(ver));
    printf("rocBLAS version: %s\n", ver);
    rocblas_handle h;
    rocblas_create_handle(&h);
    FILE * tsv = fopen("/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/wave12_strata/rocblas_tuned_gfx1100.tsv", "w");
    fprintf(tsv, "# rocblas_version=%s\nM\tN\tK\ttype\tsol_id\tdef_us\tbest_us\tspeedup\tmax_err\n", ver);

    // Warmup
    bench_shape(h, 512, 512, 2048, false, nullptr);

    const int f16_shapes[][2] = {{8192,2048},{8192,256},{2048,4096},{2048,512},{512,2048},{260,8192},{64,2048},{128,2048}};
    for (int N : {512, 256, 128, 64}) {
        printf("=== N=%d ===\n", N);
        for (auto & s : f16_shapes) bench_shape(h, s[0], N, s[1], false, tsv);
        bench_shape(h, 2048, N, 2048, true, tsv);
        bench_shape(h, 512, N, 2048, true, tsv);
        bench_shape(h, 128, N, 2048, true, tsv);
    }
    fclose(tsv);
    rocblas_destroy_handle(h);
    return 0;
}
