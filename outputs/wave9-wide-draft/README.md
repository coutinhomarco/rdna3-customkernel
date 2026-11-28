# Wave 9: Wide-Draft (`--spec-draft-n-max 7`, `cols = 7 | 8`) & RDNA3 Ridge-Point Study

Wave 9 extends every RDNA3 (`gfx1100`) custom MatVec and decode fusion kernel from `cols = 4 | 5` to **`cols = 7 | 8`** (zero overhead on `cols = 4 | 5`, **0 VGPR spills** across all 256 compiled RDNA3 kernels) so DFlash2 can be evaluated at its native block width (`--spec-draft-n-max 7`, `cols = 8`).

## Motivation: DFlash2 Native Block Width (`n_max = 7`)

A quick acceptance sweep on Qwen3.8-27B (`UD-IQ4_XS`) + DFlash2 (`Q4_K_M`) confirmed that DFlash2's native block size is **8 tokens** (`1` target + `7` draft tokens; values `>= 8` clamp at `7`):

| `--spec-draft-n-max` | Target `cols` | Coding (`tok/cyc`) | Exact Copy (`tok/cyc`) |
| :---: | :---: | :---: | :---: |
| `4` (Wave 1–8B default) | `5` | `3.36` (`178/305`) | `4.85` (`202/211`) |
| **`7` (DFlash2 native)** | **`8`** | **`4.34` (+29.2%)** (`195/413`) | **`7.53` (+55.3%)** (`220/238`, 92.4% acc) |

## What Was Extended to `cols = 7 | 8`

All 11 kernel and dispatch files were extended cleanly with **0 VGPR scratch spills**:
- **Quantized MatVecs & `act_panel` / `Q8KPanel32`**: `mmvq.cu` (`rowwave`, `act_panel::dot`, `dot_v8`, `dot_pf`, `iq3_s_panel`, `k_panel`, `gdn_ab`) and `rdna3/decode-once.cuh` (`Q4_K`, `Q5_K`, `Q6_K`, `IQ3_S`, `IQ3_XXS` with `r=1` for `cols >= 7` to prevent spills).
- **Fused SwiGLU**: `rdna3/swiglu.cuh` (`fused_swiglu_split_v8` for all 9 uniform/mixed pairs across 57/64 FFN layers).
- **Decode Fusions & Activation Cache**: `ggml-cuda.cu` (`can_share_input`, `add_rms`, `gdn_ab`, `conv_super`), `ssm-conv.cu` (`gdn_conv_super_kernel<7|8>`), `norm.cu` (`add_rms`, `gdn_out`, `rdna3_cache`), `fwht.cu` (`attn_out_fwht64_gate_q8`), `concat.cu`, `rdna3/rms-wave.cuh`, `rdna3/glu-q8.cuh`, `rdna3/softplus-gate.cuh`.
- **Already `cols <= 8` Ready**: `attention_v7_d4` (`nq <= 8`), `gated_delta_net_rdna3_w32` (`n_tokens <= 16`), `MMVQ_MAX_BATCH_SIZE == 8`.

## End-to-End Benchmark: Wave 9 (`n_max = 7`) vs Wave 8B (`n_max = 4`)

RX 7900 XT (`gfx1100`, 20 GiB GDDR6), Qwen3.8-27B `UD-IQ4_XS` + DFlash2 `Q4_K_M`, `K=q5_0`, `V=q4_0`, `n_predict=384`, HIP Graphs ON, greedy (`temp=0`). Full data in [`wave9-results.json`](wave9-results.json) (reproducible via [`bench_wave9.py`](bench_wave9.py)).

| Context | Config | Peak VRAM | Coding 1 (`tok/s`, acc) | Exact Copy (`tok/s`, acc) | Tail Coding (`tok/s`, acc) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **10K** | Wave 8B Exact (`n4`) | 17.82 GiB | **96.32** (`274/433`) | 131.46 (`304/316`) | **89.17** (`265/464`) |
| **10K** | Wave 9 Exact (`n7`) | 18.26 GiB | 81.25 (`294/623`) | **131.90** (`333/350`) | 73.00 (`283/699`) |
| **64K** | Wave 8B Exact (`n4`) | 17.82 GiB | **82.93** (`268/457`) | 94.31 (`282/399`) | **82.30** (`267/460`) |
| **64K** | Wave 9 Exact (`n7`) | 18.26 GiB | 73.11 (`295/607`) | **113.10** (`330/371`, **+19.9%**) | 66.96 (`287/670`) |
| **64K** | Wave 8B Full (`n4`) | 17.82 GiB | **87.05** (`273/440`) | **117.62** (`302/323`) | **82.80** (`267/460`) |
| **64K** | Wave 9 Full (`n7`) | 18.26 GiB | 68.71 (`289/655`) | 77.02 (`300/569`) | 65.32 (`284/687`) |
| **128K** | Wave 8B Exact (`n4`) | 18.68 GiB | **77.20** (`274/426`) | **108.41** (`306/306`) | **68.06** (`260/489`) |
| **128K** | Wave 9 Exact (`n7`) | 19.12 GiB | 56.99 (`286/668`) | 104.04 (`334/338`) | 55.20 (`283/686`) |
| **128K** | Wave 8B Full (`n4`) | 18.67 GiB | **75.70** (`271/446`) | **109.37** (`306/306`) | **71.17** (`264/470`) |
| **128K** | Wave 9 Full (`n7`) | 19.12 GiB | 55.68 (`284/691`) | 104.02 (`334/338`) | 60.19 (`292/635`) |

- **128K VRAM**: `19.12 GiB < 20 GiB` (adds `+0.45 GiB` for 3 extra GDN rollback slots across 48 layers).
- **Fidelity**: Bit-exact greedy SHA-256 matches on 10K copy (`911284a3eb33cebb`), 64K tail coding (`49a380e4b47d5ac1`), and 128K copy (`3db62528ba860836`).

## Architectural Finding: Why `--spec-draft-n-max 4` (`cols = 5`) Is the Hardware Sweet Spot on RDNA3

A live GPU event trace at 10K confirmed that **100% of Wave 9 `cols = 8` kernels fired cleanly** (`Stock MatVec Fallbacks: 0.01 ms/cyc`, `0 spills`), yet total cycle latency jumped by **+56% at 10K** (`36.5 -> 57.1 ms/cyc`) and **+62.5% at 128K** (`45.4 -> 73.8 ms/cyc`):

1. **Quantized MatVec HBM/VALU Ridge Point (`cols = 5` -> `cols = 8`)**:
   - At `cols = 5`, Wave 8B's kernels sit right on the RX 7900 XT's physical ridge point (`70–94%` of the `756.9 GB/s` HBM ceiling).
   - At `cols = 8` (`+60%` more dot-product VALU work per weight byte + VGPRs crossing the 96-VGPR cliff to `106–112 VGPRs` / 8 waves/SIMD), every MatVec becomes compute/occupancy-bound:
     - `project_q5_K_panel` (`lm_head`): `~1150 -> 2008 us` (**+75%**, `760 -> 435 GB/s`)
     - `gated_delta_net_rdna3_w32` (48 layers): `28.4 -> 48.8 us` (**+72%**, 8 sequential steps vs 5)
     - `project_q4_K_panel` / `project_q5_K_panel`: **+48–55%**
     - `act_panel::dot_v8` / `dot_pf` / `fused_swiglu_split_v8`: **+27–40%**
2. **FlashAttention GQA Tile Boundary (`decode.hip:287`)**:
   - With `24 Q / 4 KV` (`sharing = 6`) and `16 * G = 32` Q-heads/tile, `nq = 5` packs all **30 Q-heads into 1 pass (`groups = 1`)**.
   - Above `nq = 5`, `nq * 6 > 32` (`48` at `nq = 8`) forces **`groups = 2`**, reading the entire KV cache **twice** (`+7.8 ms/cyc` at 128K).

**Conclusion**: Because cycle cost rises `+56–62.5%` while DFlash2 yields `+29%` tok/cyc on coding and `+55%` on exact copy, **`--spec-draft-n-max 4` (`cols = 5`) remains the optimal default on RX 7900 XT**, while Wave 9 provides zero-overhead `cols = 7 | 8` custom kernel support for wide-draft experimentation and high-acceptance mid-context copy (`64K exact copy: 94.31 -> 113.10 tok/s`, `+19.9%`).

## Files
- [`wave9-over-wave8b.patch`](wave9-over-wave8b.patch) — Incremental Wave 9 diff over Wave 8B (`b439bc148`)
- [`wave1-9-over-llm-hip-64.patch`](wave1-9-over-llm-hip-64.patch) — Cumulative Waves 1–9 diff over `llm-hip-64`
- [`wave9-results.json`](wave9-results.json) — 10K / 64K / 128K Wave 9 (`n_max = 7`) results
- [`profile_wave8b_summary.json`](profile_wave8b_summary.json) — Final post-Wave-8B 64K & 128K GPU event profile
- [`bench_wave9.py`](bench_wave9.py) — Reproducible benchmark harness
