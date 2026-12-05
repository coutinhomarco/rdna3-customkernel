# Physical Bounds, Hierarchical Roofline, I/O Complexity & MLP

Use this reference to derive **hard physical lower bounds** before proposing any kernel or algorithmic change. Never treat nominal spec-sheet FLOPs or bandwidth as the active ceiling.

---

## 1. Hierarchical Roofline Model

For every hot operator, derive its minimum achievable execution time across **all** relevant hardware ceilings — never just global VRAM bandwidth and peak matrix FLOPs:

$$t_{\text{lower\_bound}} = \max\!\left(
  \frac{O_{\text{VALU}}}{P_{\text{VALU}}},
  \frac{O_{\text{MMA}}}{P_{\text{MMA}}},
  \frac{O_{\text{SFU}}}{P_{\text{SFU}}},
  \frac{B_{\text{VRAM}}}{BW_{\text{VRAM}}},
  \frac{B_{\text{L2}}}{BW_{\text{L2}}},
  \frac{B_{\text{LDS}}}{BW_{\text{LDS}}},
  t_{\text{issue}},
  t_{\text{dep}}
\right)$$

Where:
- $P_{\text{VALU}}, P_{\text{MMA}}, P_{\text{SFU}}$: measured effective throughput for FP32 VALU, FP16/BF16/INT8/FP8 matrix instructions (WMMA/MFMA/Tensor Core), and transcendental/SFU (`expf`, `rcp`, `sqrtf`).
- $BW_{\text{VRAM}}, BW_{\text{L2}}, BW_{\text{LDS}}$: measured streaming bandwidth at realistic working-set sizes and vector widths (`b128` / `float4`).
- $t_{\text{issue}}$: minimum instruction-issue cycles (scalar + vector issue slots per SIMD/SM).
- $t_{\text{dep}}$: unavoidable serial dependency chain latency (e.g., recurrent scan depth $B \cdot L_{\text{recur}}$ or multi-step reductions).
- **Serialized resource correction:** When dequantization VALU instructions cannot overlap with memory loads or MMA (e.g., register-pressure stalls or LDS staging barriers), sum the non-overlapping phases instead of taking a pure $\max$.

### Measuring Real Ceilings
1. Run a streaming read-only microbenchmark (`float4`/`b128`) on a buffer `>= 4× L2/Infinity Cache` to obtain $BW_{\text{VRAM}}$ (e.g., `756.9 GB/s` vs `800 GB/s` nominal on RX 7900 XT).
2. Measure ridge point $I^* = P_{\text{eff}} / BW_{\text{VRAM}}$ (FLOPs/byte) separately for FP16/BF16 MMA and INT8/FP4 MMA.
3. For a quantized weight format of $b$ bits/weight (`B_w = b/8` bytes/weight), dense GEMM of batch $B$ has arithmetic intensity $I(B) \approx 2B / B_w$, so it becomes compute-bound only when $B \gtrsim I^* \cdot B_w / 2$.

---

## 2. Operational Red-Blue Pebble Game (I/O Complexity)

Model fast memory (registers + LDS/shared memory + L2 of capacity $M$) as **red pebbles** and global VRAM as **blue pebbles**. For any operator or subgraph DAG:

1. **Compulsory I/O ($B_{\min}$):** Every unique input weight byte, KV-cache byte, and output tensor byte must cross global VRAM at least once:
   $$B_{\text{compulsory}} = B_{\text{weights\_unique}} + B_{\text{kv\_unique}} + B_{\text{act\_in}} + B_{\text{act\_out}}$$
2. **Avoidable I/O:** Every intermediate tensor materialized to VRAM and re-read by a downstream kernel (e.g., `Q8_1` activation packs, pre-GLU `gate`/`up` buffers, `O(S)` sparse attention masks, un-fused `conv` temporaries) is **avoidable** unless fast-memory capacity $M$ forces spilling.
3. **Tiling lower bound (Hong–Kung):** For dense matrix multiply $(M \times K) \times (K \times N)$ with fast memory size $S_{\text{fast}}$, minimum I/O scales as $\Omega(MNK / \sqrt{S_{\text{fast}}}) + \Omega(MK + KN + MN)$.
4. **Efficiency Ratios (computed by `scripts/roofline_io_bounds.py`):**
   $$\eta_{\text{IO}} = \frac{B_{\text{lower\_bound}}}{B_{\text{measured}}}, \qquad
     \eta_{\text{time}} = \frac{t_{\text{lower\_bound}}}{t_{\text{measured}}}, \qquad
     \text{Headroom} = \frac{t_{\text{measured}}}{t_{\text{lower\_bound}}}$$

Always separate **proven compulsory lower bounds** (e.g., exact GGUF unique weight bytes) from **analytical estimates** (e.g., estimated L2 hit rates).

### Compulsory Byte Audit Checklist (Per Step)
- **Quantized GEMV / MatVecQ ($B=1$):** Exact unique weight bytes from GGUF metadata (excluding skipped layers like unused MTP blocks and host-resident tables).
- **Speculative Verification ($B=n+1$):** For MoE with $E$ experts and $k_e$ active per token, do **not** assume $B \cdot k_e$ or $k_e$ experts — use empirical unique experts $\mathbb{E}[U(B)]$ (uniform baseline: $E(1 - (1 - k_e/E)^B)$, verified with real routing traces).
- **Sparse Attention & Indexers:** Separate $O(S)$ indexer key reads from $O(k_{\text{top}})$ selected KV reads and avoidable $O(S \cdot B)$ mask writes.
- **Recurrent / GDN Layers:** Count compulsory state reads/writes ($H \cdot d_k \cdot d_v \cdot \text{sizeof}(T)$) vs avoidable state copies/gathers (`get_rows` / `cpy`).

---

## 3. Work-Span Analysis

For parallel kernels (scans, reductions, Top-K, attention):

$$T \ge \max\!\left(\frac{W}{P_{\text{eff}}},\; D\right)$$

- $W$: total operations across all threads.
- $D$: longest sequential dependency chain (critical-path depth).
- $P_{\text{eff}}$: active parallel units (`CUs/SMs × active lanes`).

**Diagnostic rule:**
- If $W / P_{\text{eff}} \gg D$: optimize work efficiency (eliminate redundant ops, improve vectorization/packing).
- If $D \ge W / P_{\text{eff}}$: algorithm is latency/span-bound (convert serial $O(B)$ recurrence to chunkwise WY/parallel scan, replace multi-pass reductions with warp/wave DPP/shuffle reductions, or fuse serial launches).

---

## 4. Memory-Level Parallelism (Little's Law)

To saturate target bandwidth $BW_{\text{target}}$ at measured memory round-trip latency $L_{\text{mem}}$:

$$B_{\text{inflight,req}} = BW_{\text{target}} \times L_{\text{mem}}$$

Divide $B_{\text{inflight,req}}$ by active waves/warps across the GPU (`N_units × waves_per_unit`) to obtain required outstanding bytes **per wave**:

$$b_{\text{wave}} = \frac{BW_{\text{target}} \cdot L_{\text{mem}}}{N_{\text{units}} \cdot \text{occ}}$$

**Key insight:** High occupancy is a *means* to MLP, not an end in itself. If 12 waves/SIMD holding `64 B` (`4 × b128`) in flight already exceeds $b_{\text{wave}}$, dropping from 16 to 12 waves/SIMD to keep accumulators in registers with **zero scratch spills** will *increase* bandwidth. Conversely, register spills or narrow scalar loads (`b32`) starve MLP even at high occupancy.

---

## 5. Asymptotic Decomposition Into 4 Weakly Coupled Subproblems

Partition optimization work by scaling invariant so each module can be attacked without regressions in the others:
1. **$O(n)$ — Speculative cycle (`n_max`, drafter, verification `B=n+1`)**
2. **$O(B)$ — Prefill GEMM/MoE (`-ub`, `MMQ` vs `BLAS`, fused `gate+up+GLU`)**
3. **$O(1)$ in $S$ — Trunk decode weights & launch tail (`MatVecQ`, epilogue/block fusions)**
4. **$O(S)$ — Long-context KV, sparse indexers & attention (crossover $S^*$ where $O(S) = O(1)$)**
