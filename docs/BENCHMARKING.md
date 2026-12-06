# Benchmarking & Verification Methodology

How every number in this repository is measured, audited, and reproduced across **Qwen4-35B-A3B**, **Qwen3.8-27B**, and **Inkling-2-Mini**.

---

## 1. Core Principles & Four-Gate Verification Contract

Every accepted optimization must clear four hard gates on the target RX 7900 XT (20 GB):

1. **Unprofiled Ground-Truth Timing:** Keep/revert decisions are gated strictly on **unprofiled** latency (`step_total_ms` median & P95) and server-reported `predicted_per_second`. `roctracer` inflates real `~1.1 µs` inter-kernel gaps to `~3.3 µs` and adds `~540 µs` CPU hook overhead per `hipMemcpyAsync`; it is used only for kernel dispatch counts and relative hotspots.
2. **Zero VGPR Register Spill:** Every new or modified HIP kernel is extracted via `llvm-objcopy` and inspected with `llvm-readobj --notes` to verify `.private_segment_fixed_size == 0` (`0 B` scratch spill).
3. **0-ULP Greedy Bit-Exactness:** All parity tests run with `temperature = 0`, `top_k = 1`, fixed seed, and hash the generated output (`sha256(text)[:16]`). Default/strict paths must match stock kernels bit-for-bit across checkpoint creation, restore, and 256–320 token decode runs.
4. **20 GB VRAM & GTT Spill Hygiene:** Every configuration (including 64K and 128K populated context) logs `/sys/class/drm/card*/device/mem_info_vram_used` and `mem_info_gtt_used`. Steady-state GTT must remain `~70–110 MiB` (zero VRAM-to-GTT spill).

Always run A/B comparisons from the **same binary** with `GGML_RDNA3_*` flags toggled via environment variables (or counter-balanced `A B B A` sessions). Expect ~±1–2% run-to-run variance from GPU boost clocks and thermal state; treat deltas inside noise as neutral.

---

## 2. Model-Specific Benchmark Suites

### A. Qwen4-35B-A3B + DFlash2 (`Waves 11–17`)

- **Configuration:** `Qwen4-35B-A3B-UD-IQ3_S` + `Qwen4-35B-A3B-DFlash2-Q6_K-v2`, `-fa on -ctk q5_0 -ctv q4_0 -ub 512 --lazy-mode off --cache-ram 0 --spec-type draft-dflash2 --spec-draft-n-max 3`, `GGML_CUDA_GRAPH_CHUNK_SIZE=512`.
- **Two-tier verification harness:**
  - **Tier 1 + Tier 2 A/B & Checkpoint Parity** ([`outputs/wave17-ws1-ws4-fusions/tools/verify_ws1_ws2.py`](../outputs/wave17-ws1-ws4-fusions/tools/verify_ws1_ws2.py)): runs `roctracer` HCC ops trace (dispatch counts, sync D2H count, H2D handoffs) + unprofiled 3-request run (Request 1: prefill + checkpoint save; Request 2: shared-prefix checkpoint restore; Request 3: 320-token coding with `SPEC_TIMING_FILE`). Reference Wave 17 0-ULP SHA-256 triplet: `f6dffd599ae97396 / c64a0bc871d6fe64 / 331d066338173728`.
  - **VGPR / LDS / Spill Audit** ([`outputs/wave16-kernel-fusion-dispatch-reduction/tools/w16_verify.py`](../outputs/wave16-kernel-fusion-dispatch-reduction/tools/w16_verify.py)): audits `.vgpr_count`, `.sgpr_count`, `.group_segment_fixed_size`, and `.private_segment_fixed_size` across `libggml-hip.so`.
  - **Full 0K / 63.3K / 120K Suite** ([`outputs/wave17-ws1-ws4-fusions/tools/run_w17_full.sh`](../outputs/wave17-ws1-ws4-fusions/tools/run_w17_full.sh)):

| Suite | Context Window | Cached Depth | Workloads (`n_predict=256`, greedy) | Wave 17 Reference |
|---|---:|---:|---|---|
| `w17_short_k3` | `65,536` | `0` | 5 workloads: `coding`, `reasoning`, `tool_call`, `edit_copy`, `pt_br` | `254.45 t/s` core avg · `241.14 t/s` 5-wkl avg · `294.85 t/s` reasoning |
| `w17_60k_k3` | `65,536` | `63,313` | 3 core workloads: `coding`, `reasoning`, `tool_call` | `187.49 t/s` avg (`15.42 ms/step`) · `3,019 t/s` prefill · `19,433 / 104 MiB` |
| `w17_120k_k3` | `131,072` | `120,049` | 3 core workloads: `coding`, `reasoning`, `tool_call` | `171.10 t/s` avg (`16.71 ms/step`) · `2,864 t/s` prefill · `20,018 / 80 MiB` |

### B. Qwen3.8-27B + DFlash2 (`Phase 0 & Waves 1–10`)

- **Configuration:** `Qwen3.8-27B-UD-IQ4_XS` + `DFlash2-Q4_K_M` (`n_max=4`, `K=q5_0 / V=q4_0`), `-ub 512` @ 64K / `-ub 256` @ 128K, `n_predict=384`, greedy.
- **Workloads:**

| Workload | Context Depth | `-ub` | Purpose |
|---|---:|---:|---|
| `10K` coding / copy | `~10K` | `512` | Fast local iteration (`scripts/quick-bench.py`) |
| `64K` coding / reasoning / prose | `58,500` | `512` | Realistic 64K populated benchmark (`bench_full_suite.py`) |
| `128K` coding / copy / prose | `120,900`–`123,324` | `256` | Full-window stress & VRAM ceiling (`exact-copy` SHA `3db62528ba860836`) |

- **Reproduce:**
```bash
# Stock baseline (no GGML_RDNA3_* env vars)
python3 scripts/quick-bench.py

# Strict 0-ULP exact mode
EXACT=1 MODEL=/path/Qwen3.8-27B-UD-IQ4_XS.gguf DRAFT=/path/DFlash2.gguf scripts/run-server.sh 64k
python3 scripts/quick-bench.py

# Fast mode (Wave 10 ATTN_V7=7 + VocabTrim + ngram-mod)
MODEL=/path/Qwen3.8-27B-UD-IQ4_XS.gguf DRAFT=/path/DFlash2.gguf scripts/run-server.sh 64k
python3 scripts/quick-bench.py
```
- **Answer Quality Suites:** 290 coding cases, 189 held-out prompts, and 8 thinking tasks at 64K and 128K in [`outputs/answer-quality/README.md`](../outputs/answer-quality/README.md).

### C. Inkling-2-Mini + `dspark` (`Wave 9`)

- **Configuration:** `Inkling-2-Mini-UD-Q3_K_XL` + `dspark` (`n_max=4`, 64K window, `--spec-type ngram-mod,draft-dflash --spec-ngram-mod-n-match 8`), greedy `temp=0`.
- **Workloads:** `exact_copy` (`185.35 t/s`) and cold/warm `coding` (`104.00` / `186.89 t/s`), 100% bit-exact SHA parity; see [`outputs/inkling2-mini/README.md`](../outputs/inkling2-mini/README.md).

---

## 3. Profiling Tooling

| Tool | HIP Graphs | Purpose & Distortion | Location |
|---|---|---|---|
| **Unprofiled 7-Phase Timer** (`SPEC_TIMING_FILE`) | **ON** | Ground-truth per-step breakdown (`step_total_ms`, `t_target_gpu_ms`, `t_draft_kv_gpu_ms`, `t_draft_fwd_gpu_ms`, `t_target_prep_ms`, `t_draft_host_gap_ms`). Zero launch distortion. | Built into patched `llama-server` (`-DLLAMA_SPEC_TIMING_TRACE=ON`) |
| **`roctracer` HCC Ops Trace** | **ON** | Exact per-cycle GPU kernel count, kernel sequence, sync D2H/H2D bursts, and per-kernel relative duration. Inflates gaps `~1.1 → ~3.3 µs`. | `HSA_TOOLS_LIB=/opt/rocm/lib/roctracer/libroctracer_tool.so` (automated in `verify_ws1_ws2.py`) |
| **HIP Graph `LD_PRELOAD` Interposer** | **ON** | Measures GPU active vs host/idle gap and graph capture/instantiate overhead in production runs. | [`outputs/runtime-speculative-optimization/tools/graph_trace.cpp`](../outputs/runtime-speculative-optimization/tools/graph_trace.cpp) |
| **Legacy HIP Event Shim** | OFF (`DISABLE_GRAPHS=1`) | Early Wave 1–9 ungraphed kernel-family bucketing. | [`outputs/gpu-profile/events.cpp`](../outputs/gpu-profile/events.cpp) |
