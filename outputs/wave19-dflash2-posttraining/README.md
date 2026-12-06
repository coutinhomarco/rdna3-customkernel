# Wave 19: Closing the Acceptance-Length Gap (`DFlash2` On-Policy Post-Training + `ngram-mod` Chaining)

![Wave 19 Summary](wave19_summary.png)

## 1. Objective & Baseline

With Wave 18 (`dc278cf51`) flattening hardware step latency across `0K → 120K` (`11.85 / 12.26 / 12.47 ms/step` on RX 7900 XT), decode throughput across workloads and long contexts became governed by **mean accepted tokens per verify step (`AL`, max `K + 1 = 4.0`)**:

* **Target:** `Qwen4-35B-A3B-UD-IQ3_S` (30 GDN + 10 QSA MoE, `K=q5_0 / V=q4_0`)
* **Draft Baseline:** `Qwen4-35B-A3B-DFlash2-Q6_K-v2` (5L block-diffusion drafter, `causal=true`, `SWA=2048`, `conv_k2`, bilinear `candidate_selector` rank `256` / top-`16`, `VocabTrim=98304`, `K=3` → `B=4`)
* **Hardware:** Single AMD Radeon RX 7900 XT (20 GB GDDR6, `gfx1100`, ROCm/HIP 7.x, Linux)

Wave 19 executed four workstreams (`WS-19A` through `WS-19D`):
1. **`WS-19A` (`a590ec4b1`):** Zero-copy prompt pointer (`get_text_tokens_ptr()`) for `ngram-mod,draft-dflash2` chaining + fixing `common_speculative_needs_prompt()` to exempt `DFlash2`/`DSpark`/`LiliCorr` + bounding `ngram-mod` to `n_max=3` (`B=4` RDNA3 ridge point).
2. **`WS-19B`:** Exact PyTorch `DFlash2` implementation ([dflash2_model.py](tools/dflash2_model.py)) + native C++ `UD-IQ3_S` tap & top-16 logit harvester ([dflash2_harvest.cpp](tools/dflash2_harvest.cpp)), gated by a mandatory **100.00% top-1 / 0.999999 cosine similarity parity self-test** against `llama.cpp`.
3. **`WS-19C`:** Single-GPU ROCm on-policy post-training ([train_dflash2_v2.py](tools/train_dflash2_v2.py)) with frozen `token_embd` (`Q5_K`) & `lm_head` (`Q6_K`), joint unary + pairwise `candidate_selector` loss, on-policy multi-step chain masking, `weight_decay=0.0`, sparse-safe exact L2-SP anchoring to `θ_0`, and WiSE-FT anchor interpolation.
4. **`WS-19D`:** GGUF v3 export (`Q6_K-v3` & `Q8_0-v3` A/B) and full verification across `0K / 63.3K / 120K` + `12` strictly held-out real multi-turn coding-agent sessions.

---

## 2. Headline Results (`DFlash2-Q6_K-v3` vs Wave 18 `DFlash2-Q6_K-v2`)

### A. Long-Context (`63.3K` & `120K`) and Held-Out Real Coding-Agent Replay

| Benchmark | Wave 18 (`Q6_K-v2`) | **Wave 19 (`Q6_K-v3`, standalone)** | Delta | `AL` (`v2 -> v3`) | Step Latency (`v2 -> v3`) |
|---|---:|---:|---:|---:|---:|
| **Held-Out Coding-Agent Replay (`12` unseen sessions)** | `204.88 t/s` | **`221.15 t/s`** (`10/12` wins) | **`+16.27 t/s` (`+7.9%`)** | `2.568 -> 2.743` (`+0.175`) | `12.47 -> 12.32 ms` |
| **`120K` Core Avg (`ctx=128K`)** | `218.13 t/s` | **`234.82 t/s`** *(peak run: `242.04 t/s`)* | **`+16.69 t/s` (`+7.7%`)** | `2.71 -> 2.89` | `12.37 -> 12.26 ms` |
| &nbsp;&nbsp;↳ `120K` Coding | `191.49 t/s` | **`205.31 t/s`** *(peak: `223.24`)* | **`+13.82 t/s`** | `2.39 -> 2.53` | `12.45 -> 12.30 ms` |
| &nbsp;&nbsp;↳ `120K` Reasoning | `240.78 t/s` | **`255.91 t/s`** *(peak: `258.84`)* | **`+15.13 t/s`** | `2.98 -> 3.16` | `12.31 -> 12.30 ms` |
| &nbsp;&nbsp;↳ `120K` Tool Call | `222.13 t/s` | **`243.23 t/s`** *(+ngram12: `251.12`)* | **`+21.10 t/s`** | `2.75 -> 2.98` | `12.34 -> 12.19 ms` |
| **`63.3K` Core Avg (`ctx=64K`)** | `245.40 t/s` | **`247.98 t/s`** | **`+2.58 t/s`** | `3.04 -> 3.05` | `12.34 -> 12.23 ms` |
| &nbsp;&nbsp;↳ `63.3K` Tool Call | `235.92 t/s` | **`248.99 t/s`** | **`+13.07 t/s`** | `2.91 -> 3.05` | `12.28 -> 12.19 ms` |
| **`0K` Coding (`ctx=64K`)** | `205.45 t/s` | **`216.45 t/s`** | **`+11.00 t/s`** | `2.46 -> 2.59` | `11.93 -> 11.90 ms` |
| **`0K` Edit / Copy (`ctx=64K`)** | `261.37 t/s` | **`264.89 t/s`** | **`+3.52 t/s`** | `3.16 -> 3.20` | `12.04 -> 12.03 ms` |
| **`0K` PT-BR (`ctx=64K`)** | `183.77 t/s` | **`196.94 t/s`** *(WiSE `a65`: `208.17`)* | **`+13.17 t/s`** | `2.17 -> 2.33` | `11.76 -> 11.77 ms` |

* **VRAM / GTT Hygiene (`120K`, `ctx=128K`):** `19,980.6 MiB` VRAM / `135.8 MiB` GTT (slightly *lower* than Wave 18's `20,026.7 MiB` / `147.4 MiB`, `0` GTT spill).
* **Step Latency:** `WS-19A`'s `common_speculative_needs_prompt()` fix for `DFlash2` also shaved `~0.11–0.15 ms/step` at `63.3K` (`12.34 → 12.23 ms`) and `120K` (`12.37 → 12.26 ms`).
* **Trade-offs & Honest Assessment:** On `0K` short-context synthetic prompts, `0K tool_call` (`AL 3.16 → 2.84`) and `0K reasoning` (`AL 3.56 → 3.46`) dipped slightly under `alpha=1.00` (giving `0K` core avg `240.84` vs `257.43 t/s`, or `252.78 t/s` under WiSE-FT `alpha=0.80`), while **every** long-context (`120K`), `0K coding`, `0K edit_copy`, `0K pt_br`, `63.3K tool_call`, and unseen real coding-agent workload improved substantially (`10/12` agent wins). Closing the remaining `0K` coding gap from `2.59 → 3.10+ AL` requires scaling pure on-policy corpus volume ~`10×–20×` (`10M–20M` supervised tokens) beyond this single-GPU `726K`-token pass.

---

## 3. Workstream Breakdown & Key Engineering Findings

### WS-19A: Zero-Copy `ngram-mod,draft-dflash2` Chaining (`a590ec4b1`)
* Added `server_tokens::get_text_tokens_ptr()` for `O(1)` zero-copy prompt access in `tools/server/server-context.cpp`.
* Fixed `common_speculative_needs_prompt()` to exempt `DRAFT_DFLASH2`, `DRAFT_DSPARK`, and `DRAFT_LILICORR` (previously only exempted `DRAFT_DFLASH`).
* Capped `common_speculative_impl_ngram_mod::draft_one()` to `dparams.n_max` (`3` → `B=4` ridge point) and guarded `sinfo.i_last > cur_len`.
* **A/B Results:** Opt-in `--spec-type ngram-mod,draft-dflash2 --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 3` boosts `120K` on `DFlash2-v2` by **`+17.90 t/s`** (`218.13 → 236.03 t/s`) and boosts `120K tool_call` on `DFlash2-v3` to **`251.12 t/s` (`+28.99 t/s` vs Wave 18)** with `0.00 ms` miss penalty at `120K`, though aggressive `n_match=8` causes minor false-positive `AL` dips on short reasoning/tool prompts. Recommended as an opt-in flag for heavy long-context copy/tool sessions.

### WS-19B: Exact Parity Self-Test & Native `UD-IQ3_S` Harvester
* Verified [dflash2_model.py](tools/dflash2_model.py) (exact `fc + hidden_norm`, 5 layers with `attention_conv`/`mlp_conv` `conv_k2` using `repeat_interleave(16)` group broadcast, `q_norm`/`k_norm`, NeoX RoPE `theta=1e7`, causal + `SWA=2048` attention over `[injected_KV, block_KV]`, frozen dequantized `Q5_K` `token_embd` + `Q6_K` `lm_head`, and bilinear `candidate_selector` lattice walk) against `llama.cpp` `DFlash2-BF16-v2` over `32` live `UD-IQ3_S` steps (`96` draft slots):
  * **FP32 Parity:** **`96/96 (100.00%)` draft top-1 agreement**, **`0.999999` mean / `0.999996` min cosine similarity**, `0.000198` max packed vs single-block diff. **GATE PASS.**
  * **BF16 Parity:** `95/96 (98.96%)` top-1 agreement, `0.999964` mean cosine similarity.
* Native C++ [dflash2_harvest.cpp](tools/dflash2_harvest.cpp) harvested **`1,159` windows** (`4.89M` prefill tokens @ `2,872 tok/s`, `726.2K` supervised tokens) combining `679` pure on-policy `UD-IQ3_S` greedy rollouts (short + `8K–12K` long-context coding, tool-call, reasoning, PT-BR; strictly excluding all `bench_p0.py` prompts) and `480` real multi-turn coding-agent windows (`~/.omp` + `~/.codex`, strict session-level 95/5 split).
* **VocabTrim Diagnostic:** Confirmed `>= 98304` token rate is only `0.41%` on coding, `0.55%` on reasoning, and `1.29%` on tool-call, vs **`6.61%`** on PT-BR (explaining why PT-BR had lower baseline `AL` under `VocabTrim=98304`).

### WS-19C: Single-GPU ROCm Post-Training (Run 1 → Run 2 Ablation)
* **Critical Finding (Run 1 → Run 2):** Standard `AdamW(weight_decay=0.01)` decays all `248,320` rows of `predecessor_codebook` & `successor_codebook` (`127M` sparse embedding params) toward `0` every step even when untouched (`grad == 0`), eroding pretrained short-context calibration (`63.3K reasoning 3.66 → 3.41`).
* **Run 2 Fix ([train_dflash2_v2.py](tools/train_dflash2_v2.py)):**
  * `weight_decay = 0.0` everywhere + **sparse-safe exact L2-SP** (`β = 5e-5`, updating codebook anchor terms ONLY on rows with non-zero gradient so untouched vocab rows remain 100.0% bit-identical to `θ_0`).
  * On-policy multi-step chain masking (supervising `k=2, 3` strictly when prior tokens stayed on `UD-IQ3_S`'s greedy chain) + filtering out `< 72%` on-policy external transcripts + `3×` weighting on pure on-policy rollouts (`90.1%` effective on-policy mix).
  * Joint unary (`0.55 KL + 0.45 CE` over full `248,320` vocab) + pairwise `candidate_selector` loss (`λ_sel = 0.50`, 32-candidate union of target top-16 + live draft top-16 hard negatives), `w = [1.0, 0.75, 0.55]`, `532` steps (`27 min` on RX 7900 XT).
* **Held-Out Validation Set (`3,290` on-policy blocks, `50` strictly unseen sessions/prompts, `VocabTrim=98304`):**

| Bucket | Step 0 (`v2`) | Run 2 (`step 532`, `α=1.00`) | Delta |
|---|---:|---:|---:|
| `all` (`3,290` blk) | `2.9660` | **`3.0137`** | `+0.0477` |
| `coding` (`1,308` blk) | `3.0176` | **`3.0375`** | `+0.0199` |
| `tool_call` (`1,187` blk) | `2.9714` | **`3.0573`** | `+0.0859` |
| `long_ctx >= 4K` (`985` blk) | `2.9330` | **`3.0132`** | `+0.0802` |
| `pt_br` (`341` blk) | `2.3607` | **`2.4252`** | `+0.0645` |
| `reasoning` (`454` blk) | `3.2577` | **`3.2731`** | `+0.0154` |

### WS-19D: `Q6_K-v3` vs `Q8_0-v3` & WiSE-FT (`α=0.65 / 0.80 / 1.00`)
* **`Q6_K-v3` (`309.5 MiB`) is strictly superior to `Q8_0-v3` (`400.7 MiB`):** While `Q8_0-v3` achieved `AL = 2.821` on held-out coding-agent replay, its `+91 MiB` footprint pushed `120K` (`ctx=128K`) VRAM to `20,070.4 MiB`, causing `120K` step latency to regress to `13.86–15.27 ms` (`201.7 t/s`), whereas `Q6_K-v3` held `19,980.6 MiB` and `12.19–12.30 ms/step` (`234.8–242.0 t/s`).
* **WiSE-FT (`α=0.65` vs `α=1.00`):** `α=1.00` (`Q6_K-v3`) maximizes `120K` throughput (`234.8–242.0 t/s`) and coding-agent speed (`221.15 t/s`); `α=0.65` (`Q6_K-v3-a65`) maximizes `0K pt_br` (`208.17 t/s`, `+24.4 t/s`), `63.3K reasoning` `AL` (`3.76`), and held-out agent `AL` (`2.778`, `+0.210`).

---

## 4. Files in This Directory

* `patches/0001-WS-19A-zero-copy-prompt-pointer-for-ngram-mod-chaini.patch` — engine patch (`a590ec4b1` over Wave 18 `dc278cf51`)
* `tools/` — full reproducible ROCm `DFlash2` harvesting, parity testing, training, GGUF v3 export, and held-out agent replay benchmark suite
* `data/` — all raw benchmark JSONs (`WS-19A`, `Q6_K-v3`, `Q8_0-v3`, `ngram-mod` `120K`, held-out agent replay `v2/v3`, Run 1 & Run 2 training histories, WiSE-FT sweep)
* `wave19_summary.png` — throughput & held-out validation `AL` summary chart
