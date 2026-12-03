# Wave 10: Zero-V-Load Tile Skipping, DFlash2 Vocab Trim, Anchor Skip & PR #33373

## Summary
Wave 10 builds on top of Wave 8B / Waves 1–9 (`e6d624b9a`) for **Qwen3.8-27B (`UD-IQ4_XS`) + DFlash2 (`Q4_K_M`)** on **AMD Radeon RX 7900 XT (`gfx1100`)**:

1. **P0 Correctness Gates**:
   - **VOPD Compiler Audit**: Verified `AMD clang version 24.0.0git (bdc35841c97ff51400273b91d7bc05c96e19c2d9)` has **0** distinct same-parity VGPR pairs in `SRC0`/`VSRC1` across all `1,253` `v_dual_` instructions in `decode.hip` (LLVM `#220348` interlock fix is present; VOPD remains enabled).
   - **PR #33373 Replay Fix**: Ported `server-context.cpp` temp-0 speculative checkpoint replay fix (`else if (slot.spec_is_replay)`).
2. **Zero-V-Load Tile Skipping (`GGML_RDNA3_ATTN_V7=6` / `7`)**:
   - Each split computes `Q × K[0..31]^T` once at startup (`split > 0 && n >= 64`) to establish a per-head `sink_max` lower bound.
   - Any 32-token tile whose per-head max falls below `max(local_max, sink_max) - vskip_log2` across all active query heads skips `exp2f`, `V` global loads, and the `P × V` WMMA loop.
   - `ATTN_V7=6` (`vskip_log2=20`, $2^{-20} \approx 10^{-6}$): **+1.9%** at 60K (`72.84 → 74.24 tok/s`).
   - `ATTN_V7=7` (`vskip_log2=14`, $2^{-14} \approx 6.1 \times 10^{-5}$): **+16.6%** at 60K (`72.84 → 84.94 tok/s`, `269/455` accepted).
3. **DFlash2 Draft LM Head Pruning (`LLAMA_DFLASH_VOCAB_TRIM=98304`)**:
   - Slices DFlash2's shared 248,320-row `Q5_K` LM head to the first 98,304 rows (−60.4%), cutting draft LM head latency **2.36×** (`1,280 → 542 µs`) with **100% bit-exact output** and **100% preserved draft acceptance** (`263/473` coding, `306/306` copy).
4. **DFlash2 Anchor-Column Skip (`LLAMA_DFLASH_SKIP_ANCHOR=1`, default on)**:
   - Skips unused anchor column `0` before `build_logits` and `ggml_top_k` (`5 → 4` columns, −20% draft head/top-k work, **100% bit-exact**).
   - Combined with `VocabTrim=98304` and `ATTN_V7=5` on `quick-bench.py`: **93.54 tok/s** coding (`+2.6%`) and **142.60 tok/s** copy (`+2.4%`).
5. **Chained `ngram-mod,draft-dflash`** (`--spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 4`):
   - Skips DFlash2 GPU passes on 8-token suffix matches with zero cold penalty and **+17.3%** copy speedup (`139.31 → 163.38 tok/s`, 100% bit-exact).

## 64K & 128K Benchmark Comparison (RX 7900 XT, HIP Graphs ON)

| Metric | Baseline 64K (Wave 8B) | Wave 10 64K | Delta | Baseline 128K (Wave 8B) | Wave 10 128K | Delta |
|---|---:|---:|---:|---:|---:|---:|
| **Coding (`tok/s`)** | 82.03 | **119.85** | **+46.1%** | 69.17 | **103.70** *(cold 96.92)* | **+49.9%** |
| **Reasoning (`tok/s`)** | 48.11 | **49.10** | **+2.1%** | 43.53 | **43.99** | **+1.1%** |
| **Prose (`tok/s`)** | 66.00 | **80.02** *(cold 76.83)* | **+21.2%** | 53.85 | **68.52** *(cold 60.79)* | **+27.2%** |
| **Inc. Prefill (`tok/s`)** | 581.69 | **596.26** | **+2.5%** | 429.30 | **429.72** | +0.1% |
| **Peak VRAM (`GiB`)** | 18.21 | **18.21** | 0.00 | 19.32 | **19.32** | 0.00 |

## Files
- [wave10-over-waves1-9.patch](wave10-over-waves1-9.patch) — Delta patch over Waves 1–9 (`e6d624b9a` + Waves 1–9)
- [../../patches/rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch](../../patches/rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch) — Full consolidated Waves 1–10 patch over upstream `e6d624b9a`
