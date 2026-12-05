# Graph Optimization, Algebraic Rewrites, Fusion & Graph Caching

Use this reference to systematically eliminate wasted ops, fuse high-count subgraphs safely, and prevent GPU graph-cache thrashing.

---

## 1. Eliminate Work First: Lightweight Algebraic Rewrite Checklist

Before writing custom GPU kernels, inspect the live `cgraph` (`ggml_cgraph` node dump around hot operators) against high-ROI rewrite families:

| Rewrite Family | Concrete Inference Example | Numerical Guarantee |
| :--- | :--- | :--- |
| **Dead-output / slice elimination** | Skip unused anchor position `0` before a `463 MiB` draft `output.weight` matmul + `248K` `top_k` (`DFLASH2_SKIP_ANCHOR`) | **C2** (bit-exact) |
| **Constant fill + broadcast collapse** | Replace `FILL(1D) -> REPEAT_4D(O(S*B))` with single vectorized `uint4` `FILL` (`FUSE_FILL_REPEAT`) | **C2** (bit-exact) |
| **Linear composition / factorization** | $\alpha(Wx) + \beta(Wz) \to W(\alpha x + \beta z)$ (eliminates 1 full weight read) | **C1/C3** (verify `Q8_1` activation scale sensitivity!) |
| **Redundant activation quantization elimination** | Reuse cached `Q8_1` across sibling consumers (`wq/wk/wv`, `gate/up`, `hc_pre -> ffn`) via pointer-range-invalidated arena | **C2** (bit-exact if identical quantizer) |
| **Grouped / tiny-conv collapse** | Collapse 18-node `CONT -> REPEAT -> ADD -> CONT -> MUL -> PAD -> CONT -> MUL -> ADD` into 1 kernel (`FUSE_DFLASH2_CONV`, `180 -> 20` launches) | **C2** (bit-exact) |
| **Scale/bias folding** | Fold post-norm/post-matmul constant scales into producer or consumer **only** if VGPR occupancy tier is preserved | **C1/C3** (check VGPR cliff!) |

> **Why not a full `egg`/Tensat e-graph engine?** In `llama.cpp`/GGML, quantized `Q8_1` scales break algebraic associativity/distributivity, and 95%+ of profitable rewrites are local idioms directly exposed by `libhip_trace`/`nsys` + a 20-node `cgraph` dump. Apply e-graph/beam search only when optimizing a general compiler IR with dozens of un-fused linear ops.

---

## 2. Cost-Aware Fusion Partitioning

Model a candidate fusion replacing subgraph $S$ with fused kernel $K$ using a **multi-resource net gain** estimate:

$$\Delta t_{\text{est}} = \underbrace{(|S| - 1) \cdot t_{\text{launch}}}_{\text{launch savings}} + \underbrace{\frac{B_{\text{elim}}}{BW_{\text{eff}}}}_{\text{traffic savings}} - \underbrace{\Delta t_{\text{occ}}(\Delta \text{VGPR}, \Delta \text{LDS})}_{\text{occupancy/spill penalty}}$$

### Mandatory Fusion Safety & Verification Checklist
1. **Subgraph fan-out check:** Verify every internal node (except declared outputs) has `subgraph_uses == ggml_node_get_use_count(cgraph, idx)` and is not marked `GGML_TENSOR_FLAG_OUTPUT`.
2. **External view caveat (`ggml_view_impl`):** `ggml_can_fuse_subgraph` rejects `VIEW` nodes whose `view_src` is external and non-constant, and `ggml_view_impl` flattens `view_src` to the root tensor while `node->src[0]` points to the immediate parent! Check `src[0]` explicitly when matching views of reshaped tensors.
3. **In-place aliasing & `__restrict__` safety:** The graph allocator frequently reuses a freed input buffer for the final output (`add_node->data == moe->data`).
   - Exact in-place aliasing (`dst->data == src->data && dst->nb[1] == src->nb[1]`) is legal **only** when each thread/block finishes reading `src` before writing `dst` at the exact same index (or separated by `__syncthreads()`).
   - **NEVER** mark potentially aliasing input/output pointers with `__restrict__` (triggers LLVM `-O3` alias-analysis UB!).
4. **Concurrent-stream fork/join safety:** Never fuse across a `concurrent_event->join_node` without preserving stream event synchronization.
5. **Mandatory firing-rate verification (CRITICAL):** Immediately after compiling a new fusion, run a short trace with graphs disabled and verify `launches(fused_kernel) > 0` at the expected count (`L × steps`). **Never trust a benchmark until you confirm the matcher actually fired!** (Wave 12 logged two fusions whose `ggml_cuda_can_fuse` silently returned `false` 100% of the time.)

---

## 3. GPU Graph-Cache & Capture Stability

CUDA/HIP Graphs eliminate CPU launch overhead only when graphs are actually **replayed**, not recaptured:
- **Graph key hygiene:** Key the graph pool by `(first_node_ptr, n_nodes, representative tensor ops & shapes)` with an LRU cap (`<= 16`), **not** just `nodes[0]`, so multi-batch speculative decode (`B = 1..8`) and drafter inject/decode splits do not evict each other.
- **Hidden recapture trap (`sched_graph_realloc`):** Even with a multi-graph backend pool, if the host scheduler reallocates buffers when `ubatch.n_tokens` changes, tensor `data` pointers inside `node_props` change → resetting `warmup_complete = false` (2 un-graphed runs + 1 capture!). Always instrument `graph_reused`, `warmup_reset`, and `graph_reallocs` when testing variable-length adaptive drafting.
- **Graph chunk size (`GGML_CUDA_GRAPH_CHUNK_SIZE`):** Always test chunk size at **populated target depth**, not just `d=0`. On ROCm HIP, monolithic (`chunk=0`) stalls the AQL ring (`-21%`), `chunk=128` wins at `d=0` but regresses at populated `64K/128K` (`-3.3 t/s`, `+34 MiB`), and `chunk=512` is optimal at populated depth.
