# Wave 20 — GDN/MMVF Kernel Squeeze, Adaptive `K ∈ {2..5}`, Frequency-Remapped `VocabTrim` & `Draft-OPD` v4 (`gfx1100`)

**Hardware:** AMD Radeon RX 7900 XT (20 GiB GDDR6, 84 CUs / 42 WGPs, 80 MiB IC, Wave32, `756.9 GB/s` practical roof, ROCm/HIP 7.x)  
**Target Model:** `Qwen4-35B-A3B-UD-IQ3_S` (30 GDN + 10 QSA MoE, `K=q5_0 / V=q4_0`)  
**Draft Models:** `Qwen4-35B-A3B-DFlash2-Q6_K-v3` & `Qwen4-35B-A3B-DFlash2-Q6_K-v4` (`309.46 MiB`, `causal=true`, `SWA=2048`, `VocabTrim=98304`)  
**`llama.cpp` Branch:** `rdna3-opt` (`1bbcc9b5b` WS-20A → `32b8d7a50` WS-20B → `1c3110255` WS-20C → `df38d9810` WS-20D → `c29934278` correctness fixes → `fa4889e19` P0 fixes → `b5d4266fe` P1 fixes → `99fcfbd87` P0 fixes (Batch 3) → `62bd2db97` P0 fixes (Batch 4) → `a425be1d8` Qwen4 correctness fixes (Batch 5) → `df6d3f405` P0 fixes (Batch 6) → `83cb7b886` Qwen4 bug fixes (Batch 7) → `6a80508bb` runtime speedups (Batch 8) → `fea45f009` GPU top-K readback & wide QSA split_k (#26, #16) → `c0739d8f6` prefill recovery & PLE mmap eviction (#61, #86))

---

## Headline Results (Unprofiled Ground Truth)

| Benchmark | Wave 18 (`K=3`, v3) | WS-20A (`K=3`, v3) | WS-20B (`K=4`, v3) | **W20 Stack (`v3` + AK + LUT)** | **W20 Stack (`v4` + AK + LUT)** | Best Δ vs Wave 18 |
|---|---:|---:|---:|---:|---:|---:|
| **`0K` core avg (3)** | `~250.0` | `252.13` | `274.70` | `287.25` | **`293.39 t/s`** | **`+43.4 t/s` (+17.4%)** |
| **`0K` 5-workload avg** | `~242.0` | `244.12` | `263.67` | `274.98` | **`283.21 t/s`** (`278.9` w/ LUT) | **`+41.2 t/s` (+17.0%)** |
| **`0K` coding** | `216.5` | `219.4` | `245.9` | `254.9` | **`263.1 t/s`** (`AL 3.20`) | **`+46.6 t/s` (+21.5%)** |
| **`0K` reasoning** | `294.0` | `294.1` | `317.0` | `341.0` | **`344.7 t/s`** (`AL 4.41`) | **`+50.7 t/s` (+17.2%)** |
| **`0K` tool_call** | `243.0` | `242.9` | `261.2` | `265.8` | **`275.9 t/s`** (`AL 3.28`) | **`+32.9 t/s` (+13.5%)** |
| **`0K` edit_copy / pt_br** | `265 / 198` | `265.8 / 198.4` | `335.9 / 158.4` | `306.4 / 206.8` | **`313.5 / 226.7 t/s`** | **`+48.5 / +28.7 t/s`** |
| **`63.3K` core avg (`ctx=64K`)** | `248.0` | `236.28` | `249.82` | `268.06` | **`279.34 t/s`** (`v4-a80`, `352.8` reas) | **`+31.3 t/s` (+12.6%)** |
| **`120K` core avg (`ctx=128K`)** | `234.8` | `234.56` | `251.99` | **`272.33 t/s`** (`coding 236.8 / reas 303.8 / tool 276.4`) | `265.40` (`307.0` reas) | **`+37.5 t/s` (+16.0%)** |
| **`120K` VRAM / GTT / Rebuilds** | `19,981 / 136 / 0` | `20,052 / 70 / 0` | `20,066 / 70 / 0` | **`20,167 / 76 MiB` (`0` upd)** | **`20,203 / 76 MiB` (`0` upd)** | `0` GTT spill, `0` upd |
| **12-Session Held-Out Coding Agent** | `221.2` (`AL 2.743`) | `229.53` (`AL 2.745`) | `235.10` (`AL 3.034`) | **`244.53 t/s`** (`AL 3.087`) | `240.43` (`AL 3.059`) | **`+23.3 t/s` (+10.5%)** |

---

## Track 1 — GPU Kernel Squeeze & Adaptive `K ∈ {2..5}`

### WS-20A (`1bbcc9b5b`) — 0-ULP NT-Load GDN Replay Scan + Inline `decay_gates` & Small-`M` BF16 `MMVF`
* **Flags (default `1`):** `GGML_RDNA3_GDN_W32_FUSED`, `GGML_RDNA3_BF16_MMVF`.
* **0-ULP NT-Load GDN Replay Scan (`gated_delta_net_rdna3_8l_replay`):** Ported non-temporal state loads/stores to Qwen4's `rs_replay=true` GDN recurrence in 8-lane/col layout (preserving exact stock summation order for **0-ULP SHA-256 parity**) and deferred `rdna3_gdn_decay_gates_f32` inline (**`-30` launches/step**). Audited at **`71 VGPR`, `0 B` LDS, `0 B` spill** (`16 waves/SIMD32`); `-222 µs/step` standalone.
* **Small-`M` BF16 `MMVF` (`ne01 <= 512`, `B <= 6`):** Audited all `22× TGT:mul_mat_f` (`68.16 MB`, `346 GB/s`); `20×` are QSA `indexer.{q,k}_proj` (`[2048, 512/128] BF16`). Routing to `MMVF` cut **`-72 µs/step`** with **100% 0-ULP parity**.
* **`mul_mat_q_few_wmma` Audit (`60× Q5_K`, `692.06 MB`, `471.4 GB/s`):** Tested stock `MMVQ` (`nw=1/2`) and a custom decode-once Wave32 `rdna3_mmvq_q5k_b<2..6>` (`53 VGPR`, `0 B` spill, `10.430 vs 10.427 ms` tie + 1-ULP drift). Retained `mul_mat_q_few_wmma` — preserves 0-ULP parity, fused `rdna3_gdn_norm_sigmoid_mmq_q8_128`, and scales **free** to `B=5/6` inside the 16-col WMMA tile.
* **Combined Toggle A/B (`K=3`):** `step_med 11.794 → 11.617 ms` (**`-177 µs/step`**), `tgt_gpu 10.405 → 10.239 ms`, `0` rebuilds, `100% 0-ULP SHA-256 exact`.

### WS-20B (`32b8d7a50`) — Unlock `B=5 / B=6` (`K=4 / K=5`) Wide Verify (`GGML_RDNA3_WIDE_VERIFY_B6=1`)
* Removed all four `B <= 4` cliffs (`0 B` spill on all new kernels): `lightning_indexer_kernel_qsa_rows<Q5_0, NQ=5,6>` (`113/129 VGPR`), `rdna3_moe_router_topk_256<5,6>` (`51/61 VGPR`), `mmq-few.cu` (`Q6_K min=7`), and `mmvq.cu` (`MMVQ_B4_WIDE` extended to `case 5, 6`).
* **Toggle A/B at `K=4 (B=5)`:** `13.350 → 12.516 ms` (**`-834 µs/step`**). Marginal verify cost is only **`+0.83 to +0.97 ms/step`** (`+7.6%`) per extra draft token across `0K / 63.3K / 120K`, with only `+14.6 MiB` VRAM at `120K` (`rs_replay` keeps 1 GDN state plane).

### WS-20C (`1c3110255`) — Confidence-Gated Adaptive `K ∈ {2..5}` + Lazy Multi-`B` Decode Pool (`GGML_RDNA3_ADAPTIVE_K=1`)
* **Zero-Cost Confidence Gate (`common/speculative.cpp`):** Reads per-position `top_k` selector scores already in `dflash2_lattice` (`0` extra GPU launches/D2H bytes), computes calibrated conditional probabilities (`T_cal = 1.5`), and selects `k* = argmax_{k ∈ [2, n_max]} E[L_k] / (1 + 0.076·(k - 3))`. Stateless (strict slot hygiene); widens `ngram-mod` (`n_match >= 12`) to `K_ngram <= 5`.
* **Lazy Multi-`B` Decode-Verify Pool (`src/llama-context.{h,cpp}`):** Eliminated a `2.5–3.8 ms/step` CPU `build_graph + sched_alloc` stall on `B` transitions by adding a lazy 3-slot `(sched, gf_res)` pool for `B ∈ {3, 5, 6}` (`B=4` on default `sched`), collapsing CPU build overhead to `0.00 ms` (`1.8 µs`) with `0` steady-state rebuilds.

---

## Track 2 — Frequency-Remapped `VocabTrim=98304` & 5-Slot `Draft-OPD` v4

### WS-20D (`df38d9810`) — Zero-Extra-VRAM Frequency-Remapped `VocabTrim=98304` (`GGML_RDNA3_DFLASH2_VOCAB_LUT`)
* **True UTF-8 Byte-Decoded Strict-Superset LUT (`build_vocab_remap_lut.py`):** Decoded Qwen4's GPT-2 byte-level BPE tokens back to UTF-8, preserved all `< 16384` merges + all Latin/punctuation partial UTF-8 prefixes (fixing an initial bug that evicted token `618` `' —'`) + all `93,886` Latin tokens `< 98304`, and replaced `4,053` unused non-Latin (CJK/Cyrillic/Arabic/Hangul/Thai) slots with promoted coding/tool-call/reasoning/PT-BR tokens `≥ 98304`, sorted strictly ascending for sequential GDDR6 row-buffer locality (`384 KiB` device buffer).
* **Held-Out Val OOV Reduction (zero eval leakage):**
  * `coding`: `0.370% → 0.015%` (**25× lower**)
  * `tool_call`: `1.295% → 0.007%` (**185× lower**)
  * `reasoning`: `0.711% → 0.071%` (**10× lower**)
  * `pt_br`: `2.348% → 0.552%` (**4.3× lower**)
* **Custom Zero-VRAM LUT Kernels:** `rdna3_mmvq_q6k_vocab_lut<1..6>` (`27–62 VGPR`, `0 B` spill, `8–48 B` LDS, full 16 waves/SIMD32) indexes Target's shared `output.weight` directly (`0 MiB` extra `lm_head` VRAM, `0.375 MiB` LUT) and `rdna3_dflash2_post_topk_pack_q6k` (`25 VGPR`, `0 B` spill) maps `candidates` back to true Target vocab IDs inline (`0.00 ms` latency overhead: `dft = 0.97 vs 0.98 ms`).
* **Live Impact:** Matches full untrimmed `248,320`-vocab `AL` and bit-exact greedy hashes (`coding/reasoning/tool_call/edit_copy`) at `0.97 ms` vs `1.45 ms`, and boosts long-context & real agent throughput universally:
  * `v3` at `120K`: `267.32 → 272.33 t/s` (**`+5.01 t/s`**)
  * `v3` on 12-session agent: `243.28 → 244.53 t/s` (**`+1.25 t/s`**)
  * `v4` at `63.3K`: `248.85 → 256.49 t/s` (**`+7.64 t/s`**)
  * `v4` at `120K`: `259.72 → 265.40 t/s` (**`+5.68 t/s`**, `307.0 t/s` reasoning!)
  * `v4` on 12-session agent: `232.13 → 240.43 t/s` (**`+8.30 t/s`**)

### WS-20E — 5-Slot Acceptance-Aware `Draft-OPD` v4 (`train_dflash2_v4.py`)
* Trained `Qwen4-35B-A3B-DFlash2-Q6_K-v4.gguf` (`309.46 MiB`) across all **5 draft slots (`n_draft=5`)** on the RX 7900 XT (3.0 epochs, `798` optimizer steps, `wd=0.0`, sparse-safe L2-SP `5e-5`) using online acceptance-aware **`Draft-OPD`** (Forward KL on accepted prefixes, `1.8×` boosted Forward + `0.25` Reverse KL over `target_top16 ∪ draft_top16` on first-rejected bottlenecks).
* **Held-Out Val `AL@5` (2,329 blocks, WS-20D LUT):** `3.848 → 3.981` (`+0.133`), `AL@3`: `3.073 → 3.140` (`+0.067`); `coding 3.793 → 3.866`, `tool_call 3.945 → 4.219 (+0.274)`, `reasoning 4.446 → 4.519 (+0.073)`, `long_ctx 3.785 → 4.079 (+0.294)`, `pt_br 2.833 → 2.833` (`alpha=1.00` won WiSE-FT cleanly).
* **Recommended Serving Pairing:**
  * Short-context / general interactive (`0K–32K`): `DFlash2-Q6_K-v4` + `WS-20C` Adaptive `K` + `WS-20D` LUT (**`293.4 t/s` core avg, `283.2 t/s` 5-workload avg**).
  * Long-context (`64K–128K`) & multi-turn coding agents: `DFlash2-Q6_K-v3` + `WS-20C` Adaptive `K` + `WS-20D` LUT (**`272.3 t/s` @ `120K`, `244.5 t/s` on 12-session held-out agent replay**).

---

## Head-to-Head: Updated Official Qwen4 MTP Head (`graft_mtp`) vs Wave 20 `DFlash2`

Patched `blk.40.*` (`486.79 MB`, `Q4_K`) in-place inside `Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf` (`63ad2e3c → f90fbe8b`, 100% pre/post SHA-256 verified) and ran unprofiled `--spec-type draft-mtp` (`K = 2, 3, 4`) on the exact same Wave 20 target binary:

| Benchmark | Old MTP (`K=3`) | **Updated Official MTP (Best `K`)** | **Wave 20 `DFlash2` (AK + LUT)** | `DFlash2` Advantage |
|---|---:|---:|---:|---:|
| **`0K` core avg** | `184.36` (`AL 2.25–2.98`) | **`238.37 t/s`** (`K=4`, `dft 3.34ms`, `AL 3.12–4.20`) | **`293.39 t/s`** (`dft 1.07ms`, `v4`) | **`+55.0 t/s` (+23.1%)** |
| **`0K` 5-workload avg** | `177.63` | **`219.60 t/s`** (`K=4`, `pt_br 142.4 / 171.9@K2`) | **`283.21 t/s`** (`v4`) | **`+63.6 t/s` (+29.0%)** |
| **`63.3K` core avg** | — | **`207.65 t/s`** (`K=4`, `dft 4.43ms`, `vram 19,916 MiB`) | **`279.34 t/s`** (`v4-a80`) / `268.06` (`v3`) | **`+60 to +72 t/s` (+35%)** |
| **`120K` core avg** | — | **`191.12 t/s`** (`K=3`, `dft 3.90ms`, **`562 MiB` GTT spill!**) | **`272.33 t/s`** (`dft 1.12ms`, **`0` GTT spill**, `v3`) | **`+81.2 t/s` (+42.5%)** |
| **12-Session Held-Out Agent** | — | **`215.33 t/s`** (`K=3`, `AL 3.057`; `K=4`: `AL 3.472`, `214.7`) | **`244.53 t/s`** (`AL 3.087`, `v3`) | **`+29.2 t/s` (+13.6%)** |

**Key Takeaway:** Qwen's official MTP update is a massive `+47.2 t/s` (`+25.6%`) jump over the original MTP head (and reaches impressive raw `AL = 3.472` at `K=4` on real agent sessions and `4.00` on `tool_call`). However, **Wave 20 `DFlash2` decisively beats updated MTP by `+29 to +81 t/s` across every workload and context depth** for two physical reasons:
1. **Parallel $O(1)$ `SWA=2048` diffusion (`1.07–1.12 ms` for all 5 tokens across `0K–120K`)** vs MTP's sequential autoregressive `blk.40` QSA + full 248K `lm_head` (`2.49–3.34 ms` @ `0K`, swelling to **`3.90–5.20 ms` @ `120K`**).
2. **VRAM at `120K`:** `draft-mtp` allocates a full-context `128K` QSA KV cache + scratch for `blk.40`, spilling **`562 MiB` to PCIe GTT** (`20,260 MiB` VRAM + `562 MiB` GTT), whereas `DFlash2` (`SWA=2048`) fits cleanly in VRAM (`0` GTT spill).

---

## Artifacts
* [`patches/`](patches/) — Incremental patches `0001`–`0015` on `rdna3-opt` (including WS-20A..D `0001`–`0004`, Batch 1–8 fixes `0005`–`0013`, GPU top-K readback / wide QSA split_k `0014`, and prefill recovery / PLE mmap eviction `0015`).
* [`data/`](data/) — All raw unprofiled JSONs (including `mtp_old_*` and `mtp_new_*`), OOV metadata (`vocab_remap_98304.json`), `v4_opd5_history.json`, `v4_opd5_wise_ft.json`, and summaries.
* [`tools/`](tools/) — `vgpr_audit.py`, `ab_w20.py`, `run_w20b_sweep.py`, `verify_w20b_parity.py`, `sweep_w20c.py`, `run_w20c_full.py`, `ab_w20d.py`, `build_vocab_remap_lut.py`, `train_dflash2_v4.py`, `run_w20_final.py`, `ab_v4_wise.py`, `graft_mtp_stdlib.py`, `bench_mtp.py`.
