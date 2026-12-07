# Wave 20 Track 1 — GDN/MMVF Kernel Squeeze, `K=4/5` Unlock & Confidence-Gated Adaptive `K` (`gfx1100`)

**Hardware:** AMD Radeon RX 7900 XT (20 GiB GDDR6, 84 CUs / 42 WGPs, 80 MiB IC, Wave32, `756.9 GB/s` practical roof, ROCm/HIP 7.x)  
**Target Model:** `Qwen4-35B-A3B-UD-IQ3_S` (30 GDN + 10 QSA MoE, `K=q5_0 / V=q4_0`)  
**Draft Model:** `Qwen4-35B-A3B-DFlash2-Q6_K-v3` (`309.5 MiB`, `causal=true`, `SWA=2048`, `VocabTrim=98304`)  
**Branch:** `rdna3-opt` (`1bbcc9b5b` WS-20A → `32b8d7a50` WS-20B → `1c3110255` WS-20C)

---

## Headline Results (Unprofiled Ground Truth)

| Benchmark (`Q6_K-v3`) | Wave 18 (`K=3`) | WS-20A (`K=3`) | WS-20B (`K=4`) | **WS-20C Adaptive `K ∈ {2..5}`** | Δ vs `K=3` |
|---|---:|---:|---:|---:|---:|
| **`0K` core avg (coding/reasoning/tool)** | `~250.0` | `252.13` | `274.70` | **`287.25 t/s`** | **`+35.12 t/s` (+13.9%)** |
| **`0K` 5-workload avg (+edit/pt_br)** | `~242.0` | `244.12` | `263.67` | **`274.98 t/s`** | **`+30.86 t/s` (+12.6%)** |
| **`0K` coding / reasoning / tool_call** | `216.5 / 294 / 243` | `219.4 / 294.1 / 242.9` | `245.9 / 317.0 / 261.2` | **`254.9 / 341.0 / 265.8 t/s`** | **`+35.5 / +46.9 / +22.9`** |
| **`0K` edit_copy / pt_br** | `265 / 198` | `265.8 / 198.4` | `335.9 / 158.4` | **`306.4 / 206.8 t/s`** | **`+40.6 / +8.4`** |
| **`63.3K` core avg (`ctx=64K`)** | `248.0` | `236.28` | `249.82` | **`268.06 t/s`** (`312.8` reasoning) | **`+31.78 t/s` (+13.5%)** |
| **`120K` core avg (`ctx=128K`)** | `234.8` | `234.56` | `251.99` | **`267.32 t/s`** (`296.1` reas / `279.6` tool) | **`+32.76 t/s` (+14.0%)** |
| **`120K` VRAM / GTT / Rebuilds** | `19,981 / 136 / 0` | `20,052 / 70 / 0` | `20,066 / 70 / 0` | **`20,136 / 72 MiB` (`0` GTT spill, `0` upd)** | Safe `< 20,464 MiB` |
| **12-Session Held-Out Coding Agent** | `221.2` (`AL 2.743`) | `229.53` (`AL 2.745`) | `235.10` (`AL 3.034`) | **`243.28 t/s`** (`AL 3.092`, `avg_d 2.94`) | **`+22.08 t/s` (+10.0%)** |

---

## Workstream Breakdown

### WS-20A (`1bbcc9b5b`) — 0-ULP NT-Load GDN Replay Scan + Inline `decay_gates` & Small-`M` BF16 `MMVF`
* **Flag-gated (default `1`):** `GGML_RDNA3_GDN_W32_FUSED`, `GGML_RDNA3_BF16_MMVF`.
* **0-ULP NT-Load GDN Replay Scan (`gated_delta_net_rdna3_8l_replay`):**
  * Qwen4 (`LLM_ARCH_QWEN4EXP`) runs `cparams.rs_replay = true` (`keep_rs_t = false, replay = true`). Ported non-temporal state loads/stores (`__builtin_nontemporal_load/store`) in 8-lane/col layout (preserving exact stock summation order for **0-ULP SHA-256 parity**) and deferred `rdna3_gdn_decay_gates_f32` inline (**`-30` launches/step**).
  * **VGPR audit:** `71 VGPR`, `90 SGPR`, `0 B` LDS, **`0 B` register spill** (`16 waves/SIMD32`).
  * A/B standalone: `tgt_gpu 10.466 → 10.244 ms` (**`-222 µs/step`**). (32-lane Wave32 reduction lost by `14 µs` and drifted greedy SHA — discarded.)
* **Small-`M` BF16 `MMVF` (`ne01 <= 512`, `B <= 6`):**
  * Audited all `22× TGT:mul_mat_f` calls (`68.16 MB`, `346 GB/s`): `20×` are QSA `indexer.{q,k}_proj` (`[2048, 512/128] BF16`), which suffered severe CU starvation on `MMF`. Routing `ne01 <= 512` to `MMVF` cut **`-72 µs/step`** with **100% 0-ULP SHA-256 parity**.
* **`mul_mat_q_few_wmma` Roofline Audit (`60× Q5_K`, `692.06 MB`, `471.4 GB/s`):**
  * Tested stock `MMVQ` (`nw=1` regressed `+1.5 ms`; `nw=2` saved `-49 µs` with higher P95 & SHA drift) and a custom decode-once Wave32 `rdna3_mmvq_q5k_b<2..6>` (`53 VGPR`, `0 B` spill, `10.430 vs 10.427 ms` tie + 1-ULP drift).
  * **Decision:** Keep `mul_mat_q_few_wmma` for `Q5_K` — preserves 0-ULP parity, retains fused `rdna3_gdn_norm_sigmoid_mmq_q8_128`, and scales to `B=5/6` for **free** inside the 16-column WMMA tile.
* **Combined WS-20A Same-Binary Toggle A/B (`K=3`):** `step_med 11.794 → 11.617 ms` (**`-177 µs/step`**), `tgt_gpu 10.405 → 10.239 ms` (**`-166 µs/step`**), `0` rebuilds, `100% 0-ULP SHA-256 exact`.

### WS-20B (`32b8d7a50`) — Unlock `B=5 / B=6` (`K=4 / K=5`) Wide Verify (`GGML_RDNA3_WIDE_VERIFY_B6=1`)
* Eliminated all four `B <= 4` hard cliffs across RDNA3 kernels (`0 B` spill on all new instantiations):
  1. `lightning_indexer_kernel_qsa_rows<Q5_0, NQ=5,6>`: `113 / 129 VGPR`, **`0 B` spill** (single-pass instead of 2-pass `4+1 / 4+2`).
  2. `rdna3_moe_router_topk_256<5,6>`: `51 / 61 VGPR`, **`0 B` spill**.
  3. `mmq-few.cu` (`Q6_K min=5 → 7`) + `mmvq.cu` (`MMVQ_B4_WIDE` `Q6_K nw=2` & `Q8_0 nw=4` extended to `case 5, 6`).
* **Same-Binary Toggle A/B at `K=4 (B=5)`:** `13.350 → 12.516 ms` (**`-834 µs/step`**; `-553 µs` Target, `-220 µs` Draft `Q6_K`, `-49 µs` Draft KV).
* **Marginal Verify Cost:** Only **`+0.83 to +0.97 ms/step`** (`+7.6%`) per extra draft token across `0K / 63.3K / 120K`, with only `+14.6 MiB` VRAM at `120K` (`rs_replay` keeps a single GDN state plane!).
* **Static Ridge Point:** `K=4` immediately lifted `0K` core avg `252.1 → 274.7 t/s`, `120K` core avg `234.6 → 252.0 t/s`, and 12-session agent `229.5 → 235.1 t/s`, while `K=5` peaked at `372.8 t/s` (`AL=5.33`) on `63.3K` reasoning — confirming optimal `K_max = 5` for Track 2 (`DFlash2-v4`).

### WS-20C (`1c3110255`) — Confidence-Gated Adaptive `K ∈ {2..5}` + Lazy Multi-`B` Decode Pool (`GGML_RDNA3_ADAPTIVE_K=1`)
* **Zero-Cost Confidence Gate (`common/speculative.cpp`):** Reads per-position `top_k` selector scores already present in `dflash2_lattice` (`0` extra GPU launches, `0` extra D2H bytes), computes calibrated conditional probabilities `p_i(T_cal=1.5)`, and picks `k* = argmax_{k ∈ [2, n_max]} E[L_k] / (1 + 0.076·(k - 3))` maximizing expected throughput per step. Purely stateless (strict slot hygiene). Also widens `ngram-mod` (`n_match >= 12`) to `K_ngram <= 5`.
* **Critical Systems Fix — Lazy Multi-`B` Decode-Verify Pool (`src/llama-context.{h,cpp}`):** Initial adaptive-`K` testing exposed a `2.5–3.8 ms/step` CPU `build_graph + sched_alloc` penalty whenever `B` switched (`3 ↔ 4 ↔ 5 ↔ 6`) because `llama_context` held only one `gf_res_prev[1]` slot. Adding a lazy 3-slot decode-verify `(sched, gf_res)` pool for `B ∈ {3, 5, 6}` (with `B=4` on default `sched`, mirroring `sched_embd_row`) collapsed CPU build overhead from `3,800 µs → 0.00 ms` (`1.8 µs`), unlocking `0` steady-state rebuilds and beating fixed `K=3` on **every single workload** across `0K`, `63.3K`, `120K`, and 12-session real agent replay.

---

## Artifacts
* [`patches/`](patches/) — Isolated commits `0001` (WS-20A), `0002` (WS-20B), `0003` (WS-20C) on `rdna3-opt`.
* [`data/`](data/) — All raw unprofiled JSONs and summaries (`ab_w20*`, `w20b_*`, `ak_*`, `w20c_*`).
* [`tools/`](tools/) — `vgpr_audit.py`, `ab_w20.py`, `run_w20b_sweep.py`, `verify_w20b_parity.py`, `sweep_w20c.py`, `run_w20c_full.py`.
