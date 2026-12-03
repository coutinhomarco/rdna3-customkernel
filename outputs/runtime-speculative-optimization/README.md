# Runtime, Scheduling & Speculative Execution Optimization (RDNA3 / gfx1100)

This directory documents the end-to-end runtime, scheduling, and speculative execution campaign on **AMD Radeon RX 7900 XT (`gfx1100`)**, covering **Qwen3.8-27B (Wave 10)** and **Inkling-2-Mini (Wave 9)** alongside the external research audit.

## Hardware & Software Baseline

- **GPU**: AMD Radeon RX 7900 XT (`gfx1100`, 84 CUs, Wave32, 20 GB VRAM, 80 MB Infinity Cache, 756.9 GB/s measured shader read roof, 253 W power profile)
- **OS / Compiler / Runtime**: Linux `7.3.6-3-cachyos`, HIP `7.16.0-4f6d5037`, `AMD clang version 24.0.0git (bdc35841c97ff51400273b91d7bc05c96e19c2d9)`
- **Models**:
  - **Qwen3.8-27B**: `Qwen3.8-27B-UD-IQ4_XS` + `DFlash2-Q4_K_M` (`K=q5_0`, `V=q4_0`, `n_max=4`, HIP Graphs ON)
  - **Inkling-2-Mini**: `Inkling-2-Mini-UD-Q3_K_XL` (`inkling2_loop`, 24 physical / 48 logical blocks, 128 experts, 8 active, NVFP4 MoE weights, Q8_0 attention) + `dspark-Inkling-2-Mini-Q8_0` (`n_max=4`, HIP Graphs ON)

---

## Experiment A: HIP Graph-Enabled Speculative Cycle Profiling

### Method
Instead of disabling HIP Graphs (which hides production graph-launch behavior and inflates host overhead), we built an `LD_PRELOAD` interposer ([`tools/graph_trace.cpp`](tools/graph_trace.cpp)) that hooks `hipGraphLaunch`, `hipStreamSynchronize`, `hipMemcpyAsync`, `hipStreamBeginCapture`/`EndCapture`, `hipGraphInstantiate*`, and `hipGraphExecUpdate` using HIP start/stop events around graph launches. Driven by [`tools/run_graph_trace.py`](tools/run_graph_trace.py) at `n_predict=384`, `temperature=0`, `top_k=1` with HIP Graphs **enabled**.

### Measured Cycle Breakdown

| Metric | Qwen3.8-27B (Wave 10 Coding) | Inkling-2-Mini (Wave 9 Coding) | Inkling-2-Mini (Wave 9 Copy) |
|---|---:|---:|---:|
| **Server Wall (`prompt+pred`)** | 3,971.65 ms (`99.89 tok/s`) | 3,910.47 ms (`101.59 tok/s`) | 2,814.43 ms (`152.93 tok/s`) |
| **`graph_launch` Count** | 1,186× | 3,001× *(24.4/cycle)* | 1,852× |
| **GPU Active (`graph_launch` sum)** | **3,517.25 ms (88.6%)** | **3,322.35 ms (85.0%)** | **2,291.27 ms (81.4%)** |
| **Host / Idle Gap** | **454.4 ms (11.4%)** | **588.1 ms (15.0%)** | **523.2 ms (18.6%)** |
| **Graph Capture / Update / Inst.** | **12.9 ms (0.32%)** | **22.2 ms (0.57%)** | **32.3 ms (1.15%)** |
| **`stream_sync` Calls** | 7,013× | 6,469× | — |
| **`d2h_async` Volume** | 716.06 MB (`322×`) | 992.10 MB (`623×`) | 651.58 MB |
| **`h2d_async` Volume** | 23.62 MB (`1,979×`) | 16.31 MB (`4,307×`) | — |

### Amdahl's-Law Ceiling Analysis
- **Qwen3.8-27B**: GPU active time is already **88.6%** of wall time. Eliminating 100% of host/idle overhead has a theoretical ceiling of **+12.9%**.
- **Inkling-2-Mini**: GPU active time is **85.0%** (coding) / **81.4%** (copy). Eliminating 100% of host/idle overhead has a theoretical ceiling of **+17.6%** (coding).
- **Graph Management Overhead**: Capture, instantiation, and graph exec updates consume only **0.32%–0.57%** of wall time on coding (**1.15%** on copy).

---

## Experiment B-lite: Backend Sampling (`--backend-sampling`)

### Hypothesis
Moving logits argmax/sampling onto the GPU via llama.cpp's `--backend-sampling` should cut `d2h_async` logit transfers (~716–992 MB per 384-token decode) and reduce host idle time.

### A/B Measurements (`n_predict=384`, HIP Graphs ON)

| Model (Workload) | `d2h_async` Baseline → Backend | Host Idle Baseline → Backend | GPU Active Baseline → Backend | Throughput Baseline → Backend | Verdict |
|---|---|---|---|---|---|
| **Qwen3.8-27B (Coding)** | 716.06 → **167.77 MB** *(−76.6%)* | 454.4 → **356.0 ms** *(−98.4 ms)* | 3,517.25 → **3,629.41 ms** *(+112.2 ms)* | 99.89 → **99.51 tok/s** | **Rejected (net flat)** |
| **Inkling-2-Mini (Coding)** | 992.10 → **505.56 MB** *(−49.0%)* | 588.1 → **504.9 ms** *(−83.2 ms)* | 3,322.35 → **3,427.21 ms** *(+104.9 ms)* | 104.32 → **103.22 tok/s** | **Rejected (net flat)** |
| **Inkling-2-Mini (Copy)** | — | — | — | 157.63 → **157.72 tok/s** | **Rejected (net flat)** |

**Root Cause**: Over PCIe Gen4, 716–992 MB of D2H transfers takes ~83–98 ms, whereas the extra GPU-side sampling/selection kernels add **+105–112 ms** of GPU active time, completely canceling the transfer savings.

---

## Experiment F: Piecewise HIP Graphs

- **Verdict**: **No-Go**.
- **Evidence**: Experiment A measured total graph capture, instantiation, and `hipGraphExecUpdate` overhead at **12.9 ms (0.32%)** on Qwen3.8-27B coding and **22.2 ms (0.57%)** on Inkling-2-Mini coding (**32.3 ms / 1.15%** on copy). Splitting graphs into piecewise subgraphs cannot yield meaningful end-to-end speedups.

---

## Inkling-2-Mini: Chained `ngram-mod,draft-dflash` & Experiment E (Grouped NVFP4 MoE)

### 1. Chained `ngram-mod,draft-dflash` (`n-match=8, n-min=4, n-max=4`)
Testing the same chained speculative strategy from Wave 10 on Inkling-2-Mini (`quick-bench.py`, `temp=0, top_k=1`):

| Workload | Wave 9 Baseline | `ngram-mod,draft-dflash` | Delta | Bit-Exact SHA |
|---|---:|---:|---:|---|
| **Copy** | 157.63 tok/s | **185.35 tok/s** | **+17.6%** | `d16cac8b7910a43a` (100% match) |
| **Coding (Cold turn 1)** | 104.32 tok/s | **104.00 tok/s** | −0.3% *(zero penalty)* | `d856153e1e83118c` (100% match) |
| **Coding (Warm turns)** | 104.32 tok/s | **186.89 tok/s** *(avg 186.02)* | **+79.1% warm** *(+78.3% avg)* | `d856153e1e83118c` (100% match) |

> [!NOTE]
> Cold single-turn coding stays at `104.00 tok/s` (no regression); speedups on coding apply when `ngram-mod` hits repeated suffixes (e.g., multi-turn editing, boilerplate, or repeated context). Copy gets an immediate **+17.6%** single-turn boost.

### 2. Experiment E: Grouped NVFP4 MoE Investigation (`GGML_RDNA3_NVFP4_GROUPED`)
Because Inkling-2-Mini's Wave 9 baseline is **85% GPU-bound**, we measured expert routing overlap during speculative verification (`n_tokens=5`, 8 active experts = 40 expert slots/layer) across **3,400 MoE calls** (`135,376` total slots) on the coding workload:
- **Unique experts per step**: **22.12 / 40 slots** (**1.80× theoretical weight reuse**).
- **Group size distribution** (`75,209` unique expert executions):
  - `grp=1` (single token): `42,482` (56.5%)
  - `grp=2`: `16,740` (22.3%)
  - `grp=3`: `7,975` (10.6%)
  - `grp=4`: `4,571` (6.1%)
  - `grp=5+`: `3,441` (4.6%)

**v1 Prototype Result (Rejected & Reverted)**:
- Implemented a dynamic `rpb=2` grouped kernel (`GGML_RDNA3_NVFP4_GROUPED=1`, dynamic `m < n_match` loop) in `mmvq.cu`.
- **Measured throughput**: Regressed **~4×** — coding dropped `103.90 → 26.67 tok/s` and copy dropped `156.22 → 40.80 tok/s`, with a coding output SHA mismatch (`df69872229f6382e`).
- **Root Cause**: Runtime-indexed per-token accumulator arrays `tmp[r][m]` cannot stay in registers and spill to VGPR scratch memory.
- **Path Forward for v2**: A viable grouped NVFP4 MoE kernel on RDNA3 requires **compile-time specialized `M=2/3/4` bucket kernels** (or a WMMA/tiled path) with no runtime-indexed register arrays, plus strict verification against `GGML_RDNA3_NVFP4_RPB4=1`.

---

## Related Documents & Tools

- [external-research-matrix.md](external-research-matrix.md) — External research audit, P0 VOPD & PR #33373 gates, opportunity matrix, and Wave 10 64K/128K comparison.
- [rejected-experiments.md](rejected-experiments.md) — Consolidated negative-result ledger across both campaigns.
- [../wave10-vskip-vocabtrim/README.md](../wave10-vskip-vocabtrim/README.md) — Wave 10 patches and Qwen3.8-27B results.
- [`tools/graph_trace.cpp`](tools/graph_trace.cpp) — HIP Graph-enabled `LD_PRELOAD` profiler.
- [`tools/run_graph_trace.py`](tools/run_graph_trace.py) — Driver for Experiment A profiling runs.
- [`tools/bench_full_suite.py`](tools/bench_full_suite.py) — 64K / 128K benchmark suite (prefill, coding, reasoning, prose, VRAM, power).
