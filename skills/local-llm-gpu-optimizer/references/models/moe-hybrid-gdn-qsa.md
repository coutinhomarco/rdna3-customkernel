# Model Playbook: Sparse MoE + Hybrid GDN/SSM + Sparse Attention (QSA) + Host PLE

Use this playbook when optimizing hybrid sparse architectures (e.g., Qwen4-35B-A3B, Qwen3.5/3.8, DeepSeek-V3/V4, Inkling-2, Nemotron-H).

---

## 1. Mixture-of-Experts (MoE) Probabilistic Reuse
Do **not** rely solely on uniform $B_{\text{eff}} = B \cdot k_e / E$. Under uniform independent routing:
$$\mathbb{E}[U(B)] = E\!\left(1 - \left(1 - \frac{k_e}{E}\right)^B\right), \qquad \text{Ideal Reuse}(B) = \frac{B \cdot k_e}{\mathbb{E}[U(B)]}$$
- **Trace-first gate (MANDATORY):** Real routing can be far more concentrated than uniform (e.g., Inkling-2-Mini `E=128, k=8, B=5` has uniform reuse `1.13×`, yet empirical coding reuse is **`1.80×`**!). Before writing any grouped MoE kernel, dump `topk_moe` expert IDs over representative workloads and compute empirical $\mathbb{E}[U(B)]$ and group-size histogram (`grp=1, 2, 3, 4+`).
- **Abort rule:** If empirical reuse `< 1.30×` at your target verification batch $B$, skip grouped MoE kernels and optimize per-token `mul_mat_vec_q_moe` (`MMVQ_MMID_MAX` cutoff, fused `gate+up+GLU` in `MMQ` for prefill).
- **If reuse `>= 1.30×`:** Only use **compile-time specialized** `M=2/3/4` bucket kernels (zero runtime-indexed register arrays `tmp[r][m]`, which spill to VGPR scratch and regress `4×`!).
- **Shared-expert epilogue:** Check `{MUL_MAT(F32, 1-row), SIGMOID, MUL, ADD}` — fusing all 4 ops into 1 kernel (`FUSE_SHGATE_FULL`) eliminates `3×L` launches/step with exact in-place alias support.

---

## 2. Gated DeltaNet (GDN) / Recurrent SSM Layers
Inspect the existing backend before proposing structured linear algebra rewrites!
- **Prefill (`B >= 32`):** Check whether chunkwise **Extended WY + triangular solve + MMA** (`gated-delta-net-mma.cu`) is already implemented and enabled for your GPU arch; audit its minimum `n_tokens` threshold for incremental prefill (`B=16..64`).
- **Speculative Verification & Rollback (`B = 1..8`):** Check whether **recomputation-based replay** (`gdn_replay_args`, PR #31669) is active (replays accepted prefix in-register without writing intermediate states per token).
- **Direct State Access:** Audit `k_get_rows_float` / `cpy` calls around recurrent states (`conv_hist`, `ssm_state`). Eliminating state copies via direct indexed reads saves `> 100 MB/step` and dozens of launches.

---

## 3. Sparse Attention & Learned Indexers (QSA / DSA)
In QSA-style architectures (`k_qsa = 2048` selected cells), sparse attention itself becomes $O(1)$ once $S \ge k_{\text{qsa}}$ — the **only true $O(S)$ decode terms** are:
1. **Indexer score scan** (`lightning-indexer.cu`): reads compressed `K_idx` (`S / compress_ratio`). Ensure `QSA_ROWS` / tiled chunking handles `B = 1..8` without a batch cliff at `B = 5`.
2. **Mask materialization & scatter (`O(S·B)`):** Eliminating `FILL(1D) -> REPEAT_4D(n_kv + n_sel, B)` via vectorized `uint4` `FUSE_FILL_REPEAT` gives immediate prefill gains (`+4–5%` at `120K`); larger long-context gains (`+3–7%` decode, `-130 MiB` scratch) come from **native indexed sparse attention** or **fused RadiK Top-K** that never materializes the full `O(S)` `-INF` mask.
3. **Exact pruning gate (Cauchy–Schwarz):** Only pursue block upper-bound pruning if microbenchmarks prove norm-check overhead is strictly smaller than the compressed `K_idx` streaming read (`640 B/tok` on Qwen4) and preserves strict Top-K tie-breaking.

---

## 4. Host-Resident Tables (PLE / N-gram Embeddings)
- Verify physical RAM residency with `mincore` / `VmRSS` / disk read bytes (`--lazy-mode off` when host RAM fits the table).
- Measure CPU split duration **with GPU graphs ON** before building async overlap: if `< 0.5%` of step time once resident in RAM (e.g., `19 µs/tok` on Qwen4), close host-overlap work permanently.
