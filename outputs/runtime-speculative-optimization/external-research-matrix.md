# External Research Integration & Opportunity Matrix (Wave 10)

> [!NOTE]
> **Target Hardware**: AMD Radeon RX 7900 XT (`gfx1100`, 84 CUs, 20 GB VRAM, 756.9 GB/s measured shader read roof), Linux `7.3.6-3-cachyos`, HIP `7.16.0-4f6d5037`, `AMD clang version 24.0.0git (bdc35841c97ff51400273b91d7bc05c96e19c2d9)`.
> **Primary Model**: `Qwen3.8-27B-UD-IQ4_XS.gguf` + `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (`K=q5_0`, `V=q4_0`, `n_max=4`).

---

## 1. Research Report & Opportunity Matrix

| Optimization / External Source | Already Implemented | Previously Tested | Applicable to `gfx1100` | Expected / Measured Impact | Evidence & Notes |
|---|---|---|---|---|---|
| **VOPD Compiler Correctness** ([ROCm/llvm-project#5318](https://github.com/ROCm/llvm-project/issues/5318), [llvm#220348](https://github.com/llvm/llvm-project/pull/220348)) | Fixed in host Clang 24 | Audited here | Yes (P0 gate) | **0 same-parity hazards** | Disassembled `decode.hip` (`1,253` `v_dual_` pairs): **0** distinct same-parity VGPR pairs in `SRC0`/`VSRC1`. VOPD can safely stay ON. |
| **Speculative Replay Fix** ([llama.cpp#33373](https://github.com/ggml-org/llama.cpp/pull/33373)) | **No** (missing in `e6d624b9a`) | **Ported & verified** | Yes (P0 gate) | Prevents infinite temp-0 replay loop | `server-context.cpp:4905` had `slot.spec_is_replay && slot.use_spec_rejection()`. Ported in `aeef704ba`. |
| **Draft Catch-Up Graph Truncation** (`AaronWangTT` `mtpstore`) | **Yes** (DFlash `build_inject`) | Yes | Already present | Already active | `src/models/dflash.cpp:299` (`build_inject()`) returns immediately after K/V copy, skipping layers/logits/selector. |
| **Direct Recurrent-State Access** ([llama.cpp#30139](https://github.com/ggml-org/llama.cpp/pull/30139)) | **Yes** (Wave 5 `GDN_STATE=1`) | Yes | Already present | Already active | Wave 5 removed 144 MB/step of GDN state copies. |
| **Speculative GDN Replay** ([llama.cpp#31669](https://github.com/ggml-org/llama.cpp/pull/31669)) | **Yes** (in `e6d624b9a`) | Yes | Already present | Already active | Merged upstream `2026-11-23`, included in `e6d624b9a` base. |
| **Query-Token & GQA Folding** ([llama.cpp#30190](https://github.com/ggml-org/llama.cpp/pull/30190)) | **Yes** (`attention_v7_d4`) | Yes (`cols=5` vs `8`) | Already present | Already active (`cols=5`) | `G=2` (32 Q-heads/tile) fits `5×6=30 ≤ 32` in 1 pass; `cols=8` (`48>32`) regressed in Wave 9. |
| **Adaptive FA Split-K** ([llama.cpp#32097](https://github.com/ggml-org/llama.cpp/pull/32097), [#32585](https://github.com/ggml-org/llama.cpp/pull/32585)) | Partial (`tps=20` in `ATTN_V7=5`) | Yes | Yes (tile-level) | **+16.6% @ 60K** via Zero-V-Load Skipping | Added `ATTN_V7=6/7` (`1d6f4f1a5`) to skip `exp2f` + `V` loads + `P×V` WMMA when `tile_mx < max - vskip_log2`. |
| **Draft Vocab Shortlist** (`AaronWangTT` `--spec-draft-shortlist`) | **No** | **Implemented & tested** | Yes (P1) | **+2.3% cold coding, +2.0% copy** (static 98K) | Static `LLAMA_DFLASH_VOCAB_TRIM=98304` (`877fb7cb9`) cuts draft LM head 2.36× (`1280 → 542 µs`) with 100% acceptance. |
| **DFlash2 Anchor-Column Skip** (from `dflash2.cpp` audit) | **No** | **Implemented & tested** | Yes (P1) | **20% fewer draft LM-head & top-k cols** | Skips unused anchor column 0 in `build_logits` (`4bd57b060`), 100% bit-exact. |
| **N-gram + DFlash2 Hybrid** (`ngram-mod,draft-dflash`) | Built into `common/speculative.cpp` | **Tested** | Yes | **+46% @ 64K, +50% @ 128K** coding | Skips DFlash2 GPU pass on `n_match=8` suffix hits; bit-exact on `quick-bench.py`. |
| **Shared Quant Unpacking in Prefill MMQ** (`AaronWangTT` `hip.mmq_kquant_xs`) | **No** | Not yet | Yes (prefill) | ~10–25% faster `mul_mat_q` prefill | Applicable to `Q4_K`/`Q5_K`/`Q6_K` incremental prefill (`41–56%` of prefill time). |
| **Low-Bit KV Cache** ([llama.cpp#33243](https://github.com/ggml-org/llama.cpp/pull/33243)) | **No** | Deferred | Optional | VRAM / KV bandwidth trade-off | Excluded from lossless baseline. |

---

## 2. Wave 10 Experiment Ledger

| Experiment | Status | 64K Gain | 128K Gain | VRAM Delta | Correctness | Decision |
|---|---|---:|---:|---:|---|---|
| **P0: VOPD Compiler Audit** (`bdc35841`) | Complete | — | — | 0 | **0/1,253** parity hazards | **Keep VOPD ON** |
| **P0: PR #33373 Replay Fix** (`aeef704ba`) | Complete | — | — | 0 | Prevents temp-0 replay loop | **Retain (P0)** |
| **B1: `VocabTrim=32768`** | Tested | −4.9% coding | — | 0 | Bit-exact, lost 11/263 drafts | **Reject** (too small without freq map) |
| **B2: `VocabTrim=65536`** | Tested | −1.4% coding, +2.7% copy | — | 0 | Bit-exact, lost 5/263 drafts | **Conditional** |
| **B3: `VocabTrim=98304`** (`877fb7cb9`) | **Winner** | **+2.3%** cold coding, **+2.0%** copy | Included in Wave 10 | 0 | **100% bit-exact**, 263/473 acc | **Retain** |
| **B4: Anchor-Column Skip** (`4bd57b060`) | **Winner** | **+2.6%** cold coding (`93.54 tok/s`) | Included in Wave 10 | 0 | **100% bit-exact**, 263/473 acc | **Retain (default on)** |
| **A1: `ngram-mod,draft-dflash`** (`n-match=8`) | **Winner** | **+17.3%** copy (`163.38`), **155.72** warm coding | Included in Wave 10 | 0 | **100% bit-exact** (`quick-bench.py`) | **Retain** |
| **A2: `ngram-simple,draft-dflash`** (`n=6, m=4`) | Tested | ~0% (`91.11 / 138.98`) | — | 0 | Bit-exact | **Reject** |
| **G1: Zero-V-Load `ATTN_V7=6`** (`vskip=20`) | Tested | **+1.9%** @ 60K (`74.24 vs 72.84`) | — | 0 | $2^{-20} \approx 10^{-6}$ threshold | **Optional** |
| **G2: Zero-V-Load `ATTN_V7=7`** (`vskip=14`) | **Winner** | **+16.6%** @ 60K (`84.94 vs 72.84`) | Included in Wave 10 | 0 | $2^{-14} \approx 6.1 \times 10^{-5}$; `269/455` acc | **Retain (`ATTN_V7=7`)** |

---

## 3. Final 64K & 128K Benchmark Comparison (`Qwen3.8-27B`)

Measured on `Qwen3.8-27B-UD-IQ4_XS` + `DFlash2-Q4_K_M` (`K=q5_0, V=q4_0`, greedy `temp=0, top_k=1`, HIP Graphs ON, [`tools/bench_full_suite.py`](tools/bench_full_suite.py)):
- **64K**: `cache_n = 58,500`, `ub = 512`
- **128K**: `cache_n = 120,900`, `ub = 256`

| Metric | Baseline 64K (Wave 8B) | Optimized 64K (Wave 10) | 64K Delta | Baseline 128K (Wave 8B) | Optimized 128K (Wave 10) | 128K Delta |
|---|---:|---:|---:|---:|---:|---:|
| **Coding (`tok/s`)** | 82.03 | **119.85** | **+46.1%** | 69.17 | **103.70** *(cold 96.92)* | **+49.9%** *(+40.1% cold)* |
| **Reasoning (`tok/s`)** | 48.11 | **49.10** | **+2.1%** | 43.53 | **43.99** | **+1.1%** |
| **Prose (`tok/s`)** | 66.00 | **80.02** *(cold 76.83)* | **+21.2%** | 53.85 | **68.52** *(cold 60.79)* | **+27.2%** |
| **Incremental Prefill (`tok/s`)** | 581.69 | **596.26** | **+2.5%** | 429.30 | **429.72** | +0.1% |
| **Coding Draft Acceptance** | 177/305 (58.0%) | **195/233 (83.7%)** | **+25.7 pp** | 174/318 (54.7%) | **196/229 (85.6%)** | **+30.9 pp** |
| **Prose Draft Acceptance** | 158/388 (40.7%) | **199/221 (90.0%)** | **+49.3 pp** | 137/380 (36.1%) | **195/233 (83.7%)** | **+47.6 pp** |
| **Peak VRAM (`GiB`)** | 18.21 | **18.21** | **0.00 GiB** | 19.32 | **19.32** | **0.00 GiB** |
| **Avg GPU Power (`W`)** | 198.6 | 212.5 | +13.9 W | 217.2 | 216.1 | −1.1 W |
| **Coding Tokens / Joule** | 0.413 | **0.564** | **+36.6%** | 0.318 | **0.480** | **+50.9%** |

*(Short-context `quick-bench.py` with `ATTN_V7=5` + `VocabTrim=98304` + `AnchorSkip`: **93.54 tok/s** coding and **142.60 tok/s** copy, 100% bit-exact `af8cbc3ae73bfc76` / `acabe37daa99513f`.)*
