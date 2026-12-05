# Model Playbook: Speculative Drafters (DFlash2, MTP, N-gram Chaining)

Use this playbook with `references/serving-and-speculative.md` and `scripts/speculative_analyzer.py`.

---

## 1. Drafter Architectural Classes

| Class | Examples | Draft KV Scaling in $S$ | Draft Compute Cost vs $n_t$ | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Parallel Block Drafter** | DFlash, DFlash2, DSpark | $O(W) = O(1)$ (sliding window `W=2048`) | **Fixed** on `n_block = n_max + 1` (sunk cost!) | Long-context (`64K–128K+`) serving under tight VRAM |
| **Native MTP Head** | Qwen/DeepSeek `blk.L` | $O(S)$ (full attention KV) | Scales linearly with $n_t$ | Short context or when no external drafter exists |
| **N-gram / Suffix Matcher** | `ngram-mod` (`n-match=8`) | $O(1)$ CPU hash table | Near-zero (`< 0.1 ms` CPU) | Chained *before* neural drafter (`ngram-mod,draft-dflash2`) for multi-turn edits, boilerplate & copy |

---

## 2. Mandatory DFlash2 Optimizations & Traps

1. **Skip Unused Anchor Position `0` (`GGML_RDNA3_DFLASH2_SKIP_ANCHOR=1`):**
   - Position `0` in a DFlash2 noise block is the known anchor token; `build_dflash2_selector` only reads positions `1 .. block_size - 1`. Slicing `cur` via zero-copy `ggml_view_2d` before `build_logits` (`output.weight` matmul + `top_k`) and `dflash_selector_hidden` eliminates `1 / (n_max + 1)` (`25%` at `n_max=3`) of draft head compute with **100% bit-exact output**.
2. **Fuse Grouped Depthwise 1D Conv (`GGML_RDNA3_FUSE_DFLASH2_CONV=1`):**
   - Stock `build_dflash2_conv` emits 9 GPU kernels × 4 calls/layer × `L_d` layers (`180` launches/step for `L_d=5`). Swapping `mul(weight, values) -> mul(values, weight)` makes the 18-node subgraph contiguous for both `side=0` and `side=1`, collapsing `180 -> 20` launches/step with **bit-exact parity**.
3. **Skip Unused Native MTP Layer (`blk.L`):**
   - Verify the target loader skips `blk.L` when running DFlash2 (`~464 MiB` VRAM saved on Qwen4, unlocking `-ub 512` at `128K`!).
4. **Drafter Precision Selection (`Q4_K_M` vs `Q6_K` vs `Q8_0`):**
   - Always run paired statistical validation (`scripts/stats_validator.py`) before spending `+90–180 MiB` VRAM on `Q8_0` over `Q6_K`. Auto-fallback to `Q4_K_M` when GPU vision (`mmproj`) tightens the VRAM budget.
5. **Vocab Shortlist / Trim (`VocabTrim`):**
   - Trimming draft LM-head rows (e.g., `98304` or frequency-sorted shortlist) preserves exact target distribution (C5) while cutting `output.weight` read latency `2×+` — **always** check acceptance `E[A]` across coding, reasoning, and JSON/tool-call before enabling (too-small raw trims like `32768` hurt `E[A]` and regress end-to-end).
6. **Adaptive `p_min` Warning on Parallel Block Drafters:**
   - Because `t_draft(n_max + 1)` is sunk and varying `B` can trigger `sched_graph_realloc` + GPU graph warmup resets, verify the **Verify-Confirm Oracle ceiling** via `scripts/speculative_analyzer.py` before investing in adaptive truncation policies.
