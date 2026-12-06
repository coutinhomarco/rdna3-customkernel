#!/usr/bin/env python3
"""Generate +420 additional 100% pure on-policy UD-IQ3_S greedy rollouts targeting:
  - Pure direct code generation (<think>\n</think>\n) in C++20, Python, Rust, TS, Go, CUDA/HIP
  - Long-context (8K-16K) coding, refactoring, and edit/copy tasks exercising QSA sparse attention
  - Short + long-context reasoning (<think>...</think>) anti-forgetting & long-depth boost
  - Clean structured JSON / tool-call arrays & PT-BR technical explanations

Strictly excludes all bench_p0.py benchmark topics to guarantee zero leakage.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import subprocess
import time
import urllib.request
from typing import Any

MODEL_TGT = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
MODEL_DFT = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K-v2.gguf"
SERVER_BIN = "/home/marco/Projects/llama.cpp-rocm/build/bin/llama-server"

W18_ENV = {
    "GGML_RDNA3_DFLASH2_VOCAB_TRIM": "98304",
    "GGML_RDNA3_FAST_TOPK": "1",
    "GGML_RDNA3_FUSE_SWIGLU_Q8": "1",
    "GGML_RDNA3_FUSE_DRAFT_Q8": "1",
    "GGML_RDNA3_FUSE_DRAFT_TAIL": "1",
    "GGML_RDNA3_GDN_MMQ_NORM": "1",
    "GGML_RDNA3_GDN_FUSE_CONV_PREP": "1",
    "GGML_RDNA3_MOE_FUSE_Q8": "1",
    "GGML_RDNA3_FUSE_SHARED_EXPERT": "1",
    "GGML_RDNA3_FUSE_HC_PRE_MLP": "1",
    "GGML_RDNA3_FUSE_SPARSE_ATTN_PREP": "1",
    "GGML_RDNA3_FUSE_INDEXER_TOPK": "1",
    "GGML_RDNA3_KV_PAD_STRIDE_FIX": "1",
    "GGML_RDNA3_DFLASH2_ATTN_MIX_TAP": "1",
    "GGML_RDNA3_BATCH_COPY": "1",
    "GGML_RDNA3_MAPPED_H2D": "0",
    "GGML_RDNA3_FUSE_DRAFT_CONV_NORM": "1",
    "GGML_RDNA3_FUSE_MOE_ROUTER_TOPK": "1",
    "GGML_RDNA3_FUSE_MOE_RED_SHGATE": "1",
    "GGML_RDNA3_QSA_FILL_TKM_DEFER": "1",
    "GGML_RDNA3_FUSE_K_ROPE_FWHT_SET_ROWS": "1",
    "GGML_RDNA3_FUSE_V_FWHT64_SET_ROWS": "1",
    "GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0": "1",
    "GGML_RDNA3_PERSISTENT_KPOOL_META": "1",
    "GGML_RDNA3_SPARSE_TOPK_COMPACT": "1",
    "GGML_RDNA3_SPARSE_FA_GQA8": "1",
}

CPP_DIRECT_TASKS = [
    "a header-only C++20 `SmallVector<T, N>` with inline stack storage, move semantics, exception safety, and a main() benchmark",
    "a C++20 `ThreadPool` with work-stealing queues, `std::future` task submission, graceful drain, and benchmark main()",
    "a C++20 `FlatHashSet<K>` using SwissTable-style 16-byte metadata control tags, linear probing, and unit tests in main()",
    "a C++20 `BPlusTree<K, V, Order>` in-memory ordered map with node splitting, range iteration, and verification main()",
    "a C++20 `MmapFile` RAII wrapper with zero-copy line splitter (`std::string_view`), parallel word counter, and main()",
    "a C++20 `SparseSet<uint32_t>` ECS component storage with O(1) insert/remove/lookup, dense iteration, and benchmark main()",
    "a C++20 `SkipList<K, V>` with deterministic xorshift64 level generator, range queries, and stress test main()",
    "a C++20 `ObjectPool<T>` using aligned byte chunks, intrusive freelist, placement-new construction, and benchmark main()",
    "a C++20 `RingLog` binary structured logger with fixed-size slots, atomic sequence counters, consumer reader, and main()",
    "a C++20 `Expected<T, E>` monadic result type with `and_then`, `transform`, `or_else`, and compile-time static_assert tests",
    "a C++20 `TrieMap<V>` compressed radix trie for ASCII prefixes with longest-prefix match and benchmark main()",
    "a C++20 `Graph` CSR (Compressed Sparse Row) builder with Dijkstra shortest path using binary heap and benchmark main()",
    "a C++20 `JsonWriter` zero-allocation streaming serializer writing directly to a growable char buffer with escaping and main()",
    "a C++20 `CsvReader` state-machine parser using `std::span<const char>` with zero per-field heap allocations and main()",
    "a C++20 `TimerWheel` O(1) hashed wheel timer with cancellation tokens, tick loop, and synthetic load test main()",
    "a C++20 `LruCache<K, V>` with intrusive doubly-linked list and flat open-addressed index table plus benchmark main()",
    "a C++20 `BloomFilter` with splitmix64 double hashing, SIMD-friendly 64-byte cache-line blocks, and false-positive test main()",
    "a C++20 `BitWriter` / `BitReader` variable-bit-width bitstream codec with Elias gamma and delta encoding plus roundtrip tests",
    "a C++20 `FixedPoint<int64_t, 16>` arithmetic class with saturating add/mul, division, formatting, and test main()",
    "a C++20 `Matrix<float>` cache-blocked (64x64) tiled GEMM with loop unrolling, verification against naive GEMM, and timing main()",
    "a C++20 `AhoCorasick` multi-pattern string matcher with failure links, output links, and throughput benchmark main()",
    "a C++20 `SuffixArray` O(n log n) prefix-doubling builder with Kasai LCP array and substring search main()",
    "a C++20 `DisjointSet` (Union-Find) with path halving, union by size, Kruskal MST demo, and benchmark main()",
    "a C++20 `SegmentTree` with lazy range-add and range-max propagation, iterative query, and randomized stress test main()",
    "a C++20 `CoroTask<T>` minimal C++20 coroutine task type with symmetric transfer, `sync_wait`, and chaining test main()",
    "a C++20 `UrlParser` RFC 3986 zero-copy parser extracting scheme, host, port, path, query, fragment into `std::string_view`",
    "a C++20 `IniParser` section/key/value parser with typed getters, comment handling, and roundtrip serializer main()",
    "a C++20 `Crc32c` slicing-by-8 table-driven checksum implementation with test vectors and throughput benchmark main()",
    "a C++20 `Lz77Codec` sliding-window hash-chain compressor/decompressor with roundtrip verification on synthetic data",
    "a C++20 `BarrierSpin` hybrid spin-then-futex/atomic wait synchronization primitive with multi-thread latency benchmark main()",
    "a C++20 `IntrusiveList<T>` circular doubly-linked list with O(1) splice/unlink, iterator traits, and unit tests main()",
    "a C++20 `SpanQueue<T>` single-threaded circular deque with amortized O(1) push/pop front/back and fuzz test main()",
    "a C++20 `ConsistentHash` jump-consistent + Maglev lookup table builder with distribution balance test main()",
    "a C++20 `RegexNfa` Thompson NFA compiler and simulator supporting concatenation, alternation, Kleene star, and `+`/`?`",
    "a C++20 `ExpressionEval` Pratt parser + bytecode VM for arithmetic/boolean expressions with variables and unit tests main()",
]

PY_DIRECT_TASKS = [
    "a Python `BTreeMap` class supporting insert, search, delete, and sorted range iteration with property-based verification tests",
    "a Python `AsyncConnectionPool` with health checks, max-size semaphore, idle eviction, and asyncio unit tests",
    "a Python `DependencyGraph` resolver supporting semantic version constraints, cycle diagnostics, and topological build plan",
    "a Python `StructuredLogger` JSONL logger with contextvars binding, rotating file sink, and sampling filter",
    "a Python `MerkleTree` SHA-256 implementation with inclusion proof generation, proof verification, and tamper tests",
    "a Python `HyperLogLog` cardinality estimator with 14-bit register precision, small-range linear counting, and accuracy test",
    "a Python `CountMinSketch` frequency estimator with conservative updates, heavy-hitter heap, and stream test",
    "a Python `BytecodeVM` stack-based interpreter with compiler from infix expressions, local variables, loops, and tests",
    "a Python `UnifiedDiffPatcher` parser and applier supporting fuzzy context matching and atomic file write",
    "a Python `GraphQLTokenizer` and recursive-descent AST parser for queries, fragments, variables, and directives",
    "a Python `ColumnarTable` in-memory mini-dataframe supporting filter, groupby-agg, hash-join, and dictionary encoding",
    "a Python `RaftNode` deterministic simulator with leader election, heartbeat RPCs, log replication, and partition test",
    "a Python `CronParser` 5-field cron expression parser with `next_run(dt)` iterator handling month-end and leap years",
    "a Python `CircuitBreaker` state machine (CLOSED/OPEN/HALF_OPEN) with sliding error window, decorator API, and tests",
    "a Python `HttpMultipartParser` streaming parser for `multipart/form-data` boundaries without loading full body into RAM",
    "a Python `TrieAutocomplete` weighted prefix search returning top-k completions using cached subtree heaps",
    "a Python `IntervalIndex` augmented AVL/sorted interval index supporting overlap queries, coalescing, and difference",
    "a Python `RateLimitMiddleware` ASGI middleware implementing GCRA (Generic Cell Rate Algorithm) with response headers",
    "a Python `SchemaMigrator` topological SQL migration runner with checksum locking and dry-run planner",
    "a Python `BitpackedArray` compact integer array storing N-bit unsigned integers in a bytearray with slice access",
    "a Python `TaskScheduler` priority-queue event loop supporting delayed tasks, cancellation, and periodic timers",
    "a Python `TomlParser` lightweight TOML subset parser handling tables, inline tables, arrays, dates, and multiline strings",
    "a Python `KdTree` 2D/3D spatial index supporting nearest-neighbor and radius queries with brute-force verification",
    "a Python `GraphFlow` Dinic maximum-flow algorithm with level graph BFS, current-arc optimization, and bipartite matching demo",
    "a Python `SexpEvaluator` mini Scheme/Lisp interpreter with lexical closures, tail-call trampolining, and unit tests",
]

OTHER_LANG_TASKS = [
    ("Rust", "a zero-copy `ByteBuf` ring buffer with `Read`/`Write` traits, contiguous slice views, and unit tests"),
    ("Rust", "a `SmallString<24>` inline-optimized UTF-8 string type with heap spill, `Deref<Target=str>`, and tests"),
    ("Rust", "a lock-free Treiber stack using `AtomicPtr` with safe epoch/drop cleanup or hazard counter and tests"),
    ("Rust", "a `CronSchedule` parser and `next_after` iterator with zero external crates and comprehensive tests"),
    ("Rust", "a `CsvSplitter` iterator over `&[u8]` handling quoted fields and escaped quotes without heap allocation"),
    ("Rust", "a `LruMap<K, V>` backed by `Vec` arena indices (no unsafe pointers) with O(1) get/put/evict and tests"),
    ("Rust", "a `TarReader` streaming POSIX ustar archive header parser and checksum verifier"),
    ("Rust", "a `BTreeIndex` compact sorted-page index with binary search, page split, and range cursor"),
    ("Rust", "a `TokenBucket` atomic lock-free rate limiter using `AtomicU64` packed timestamp+tokens"),
    ("Rust", "a `MiniJson` enum AST + recursive-descent parser and pretty printer with escape handling"),
    ("TypeScript", "a typed `EventBus<EventMap>` with wildcard subscriptions, once-listeners, async emit, and unsubscribe tokens"),
    ("TypeScript", "a `QueryBuilder<Schema>` fluent SQL SELECT/WHERE/JOIN builder with compile-time column type checking"),
    ("TypeScript", "a `PersistentMap<K, V>` HAMT-lite immutable map with structural sharing and batch mutation"),
    ("TypeScript", "a `TaskQueue` concurrency-limited promise runner with priority, timeout, retry backoff, and AbortSignal"),
    ("TypeScript", "a `DiffEngine` Myers line-and-word diff producing structured hunk ops for a code review UI"),
    ("TypeScript", "a `BinaryReader` / `BinaryWriter` DataView wrapper supporting varint, UTF-8 strings, and nested structs"),
    ("TypeScript", "a `TrieRouter<Handler>` HTTP router supporting static, parametric, and catch-all segments"),
    ("TypeScript", "a `ReactiveStore<State>` Redux/Zustand-style store with selectors, middleware pipeline, and time-travel undo"),
    ("Go", "a generic `ShardedCache[K comparable, V any]` with FNV-1a sharding, per-shard LRU, TTL sweep, and benchmarks"),
    ("Go", "a `CircuitBreaker` using `atomic.Int64` lock-free fast path with half-open probe limiting and unit tests"),
    ("Go", "a `WAL` segmented write-ahead log with CRC32 framing, index recovery, and truncated-tail repair"),
    ("Go", "a `ConsistentRing` bounded-load consistent hashing ring with `sort.Search` and concurrency tests"),
    ("Go", "a `BatchWriter[T]` asynchronous micro-batching flusher with size/time triggers and backpressure"),
    ("Go", "a `Pool[T]` generic bounded resource pool with health-check hooks, context deadlines, and leak metrics"),
    ("CUDA/HIP", "a wave32 fused RMSNorm + Q8_1 dynamic quantization kernel with per-block absmax reduction and int8 packing"),
    ("CUDA/HIP", "a wave32 FlashAttention-style online softmax decode kernel for GQA (H_q=16, H_kv=2, D=128) with Q4_0 V dequant"),
    ("CUDA/HIP", "a fused SwiGLU (`silu(gate) * up`) + Q8_1 block quantization HIP kernel optimized for RDNA3 gfx1100"),
    ("CUDA/HIP", "a parallel radix top-k (k=512) selection kernel in HIP using 2-pass 8-bit histograms in LDS"),
    ("CUDA/HIP", "a coalesced Q5_0 dot-product GEMV kernel for RDNA3 Wave32 using `__shfl_xor` warp reductions"),
    ("CUDA/HIP", "a fused RoPE (NeoX half-split) + KV-cache Q4_0/Q5_0 quantized scatter-write HIP kernel"),
]

EDIT_REFACTOR_TEMPLATES = [
    "Refactor the following C++ class by adding a `reserve(size_t n)` method and a `try_pop_batch(T* out, size_t max_n)` method, keeping all existing methods and style intact and returning the full updated class:\n\n```cpp\n{code}\n```",
    "Extend the following Python module by adding structured metrics counters (`hits`, `misses`, `evictions`, `reset_stats()`) and type annotations throughout, preserving all existing behavior and returning the complete updated file:\n\n```python\n{code}\n```",
    "Add thread-safe `snapshot()` and `clear()` methods plus bounds-checked `at(size_t idx)` to the following C++ container, keeping the rest of the implementation identical and outputting the complete updated code:\n\n```cpp\n{code}\n```",
]

MINI_CODE_BASES = [
    """template <typename T>
class BoundedDeque {
public:
    explicit BoundedDeque(size_t cap) : cap_(cap), buf_(cap) {}
    bool push_back(const T& v) {
        if (size_ == cap_) return false;
        buf_[(head_ + size_) % cap_] = v;
        ++size_;
        return true;
    }
    bool pop_front(T& out) {
        if (size_ == 0) return false;
        out = std::move(buf_[head_]);
        head_ = (head_ + 1) % cap_;
        --size_;
        return true;
    }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return size_ == 0; }
private:
    size_t cap_;
    size_t head_ = 0;
    size_t size_ = 0;
    std::vector<T> buf_;
};""",
    """class SimpleTtlStore:
    def __init__(self, max_items=1024):
        self.max_items = max_items
        self._data = {}
        self._exp = {}

    def get(self, key, now):
        if key not in self._data:
            return None
        if self._exp[key] <= now:
            del self._data[key]
            del self._exp[key]
            return None
        return self._data[key]

    def put(self, key, value, ttl, now):
        if len(self._data) >= self.max_items and key not in self._data:
            oldest = min(self._exp, key=self._exp.get)
            del self._data[oldest]
            del self._exp[oldest]
        self._data[key] = value
        self._exp[key] = now + ttl""",
    """template <typename T>
class CompactVec {
public:
    void push_back(T val) {
        if (len_ == cap_) grow();
        data_[len_++] = std::move(val);
    }
    void pop_back() {
        if (len_ > 0) --len_;
    }
    T& operator[](size_t i) noexcept { return data_[i]; }
    const T& operator[](size_t i) const noexcept { return data_[i]; }
    size_t size() const noexcept { return len_; }
private:
    void grow() {
        size_t next = cap_ ? cap_ * 2 : 8;
        auto tmp = std::make_unique<T[]>(next);
        for (size_t i = 0; i < len_; ++i) tmp[i] = std::move(data_[i]);
        data_ = std::move(tmp);
        cap_ = next;
    }
    std::unique_ptr<T[]> data_;
    size_t len_ = 0;
    size_t cap_ = 0;
};""",
]

TOOL_JSON_SCENARIOS = [
    "auditing a Linux container host's cgroups v2 limits, memory pressure (PSI), block I/O latency, overlayfs usage, kernel sysctls, and container runtime logs",
    "running a full CI release check for a C++/CMake repo: git status, configure, build, ctest, binary size check, and symbol export audit",
    "troubleshooting high tail latency on a PostgreSQL 16 primary: pg_stat_activity, lock tree, autovacuum lag, WAL write rate, buffer hit ratio, and slow queries",
    "diagnosing an AMD ROCm HIP inference slowdown: rocm-smi clocks/power/temp, VRAM/GTT usage, PCIe link width/speed, kernel driver dmesg, and NUMA affinity",
    "migrating a Python service from Poetry to uv: inspecting pyproject.toml, generating uv.lock, building venv, running pytest, ruff check, and mypy",
    "investigating an AWS EKS networking drop: CoreDNS pod logs, kube-proxy iptables/IPVS rules, VPC CNI IP exhaustion, security group rules, and node conntrack table",
    "triaging a frontend production incident: checking Sentry stack traces, CDN cache hit ratio, API gateway 5xx rate, recent deploys, and feature flag state",
    "validating a Kafka cluster upgrade: broker versions, ISR shrink events, under-replicated partitions, controller election metrics, and consumer lag",
    "automating a security patch rollout across 4 staging VMs: checking kernel versions, package updates, disk space, draining LB targets, patching, and smoke testing",
    "profiling a Go gRPC microservice: capturing 30s CPU pprof, heap allocs, goroutine count, GC pause percentiles, and open file descriptors",
    "debugging a Redis memory spike: INFO memory, MEMORY STATS, BIGKEYS sample, eviction count, client output buffers, and persistence fork time",
    "inspecting a broken Git rebase in a multi-module monorepo: reflog, conflicted files, submodule commits, diff stats, and test runner verification",
    "setting up automated DuckDB ETL pipeline checks: parquet row counts, schema drift check, null-rate assertions, partition sizes, and query timing",
    "investigating a Linux systemd service crash loop: systemctl status, journalctl -u, coredumpctl info, ulimits, and unit file overrides",
    "auditing a Next.js + Prisma repository for N+1 queries: searching prisma calls, inspecting schema indexes, running EXPLAIN, and verifying bundle size",
    "diagnosing a GitHub Actions runner disk-full failure: df -h, docker system df, build cache directories, artifact retention, and cleanup step",
    "performing a ClickHouse table optimization: system.parts count, mutation queue, merge throughput, primary key granularity, and disk usage",
    "verifying a TLS/mTLS rotation in Envoy Proxy: active cert SANs, expiry dates, SDS stats, handshake failure counters, and upstream health",
    "investigating a Python Ray distributed job stall: cluster node status, object store plasma memory, task queue depth, worker logs, and GPU util",
    "debugging a Rust Cargo workspace build regression: cargo tree duplicates, build timings HTML, sccache hit rate, feature unification, and clippy warnings",
]

REASONING_EXTRA = [
    "Prove step by step that for any integer n >= 1, n^5 - n is divisible by 30, and compute the sum of (n^5 - n)/30 for n = 1 to 6.",
    "Prove that for any odd integer n, n^2 - 1 is divisible by 8, and for any integer n not divisible by 3, n^2 - 1 is divisible by 3; combine to prove n^2 - 1 is divisible by 24 when gcd(n, 6) = 1.",
    "Derive the exact expected number of trials in the Coupon Collector's problem for N distinct coupons, and evaluate it for N = 10.",
    "Prove by induction and combinatorially that sum_{k=0}^n C(n, k)^2 = C(2n, n) (Vandermonde's identity).",
    "Show that a simple graph with n vertices and more than (n-1)(n-2)/2 edges must be connected, and give an extremal disconnected example with exactly (n-1)(n-2)/2 edges.",
    "Derive the steady-state distribution of a 3-state ergodic Markov chain with transition matrix P = [[0.5, 0.3, 0.2], [0.2, 0.6, 0.2], [0.1, 0.4, 0.5]].",
    "Prove that for any positive integer n, sum_{d | n} phi(d) = n where phi is Euler's totient function, and verify for n = 12 and n = 18.",
    "Derive the closed-form solution to the Fibonacci recurrence F_n = F_{n-1} + F_{n-2} (Binet's formula) using eigenvalues of [[1, 1], [1, 0]].",
    "Analyze the worst-case and expected height of a treap (randomized binary search tree) and prove the expected depth of node k is O(log n).",
    "Prove Jensen's inequality for convex functions and use it to prove that KL divergence D_KL(P || Q) >= 0 with equality iff P = Q.",
    "Calculate the number of derangements D_n using inclusion-exclusion for n = 1..6 and derive the limit D_n / n! -> 1/e.",
    "Explain mathematically how Newton-Raphson computes 1/sqrt(x) (fast inverse square root) and prove quadratic convergence near the root.",
    "Prove Hall's Marriage Theorem for bipartite graphs and apply it to show every k-regular bipartite graph (k >= 1) has a perfect matching.",
    "Derive the Chernoff bound for the sum of independent Bernoulli random variables and apply it to bound the tail probability of 1000 fair coin flips exceeding 600 heads.",
    "Show how Strassen's algorithm multiplies 2x2 block matrices in 7 multiplications instead of 8 and solve the recurrence T(n) = 7 T(n/2) + O(n^2).",
    "Prove that the product of k consecutive positive integers is always divisible by k! using binomial coefficients.",
    "Derive the exact bandwidth-bound vs compute-bound crossover batch size B* for an MoE layer with E=256 experts, K=8 active, hidden=2048, ff=512, quantized at 3.5 bpw on a 50 TFLOP/s, 800 GB/s GPU.",
    "Solve the recurrence T(n) = 2 T(n/2) + n log n using the recursion tree method and verify the tight Theta(n log^2 n) bound.",
    "Prove that every sequence of ab + 1 distinct real numbers contains either an increasing subsequence of length a + 1 or a decreasing subsequence of length b + 1 (Erdos-Szekeres theorem).",
    "Derive the formula for the sum of squares 1^2 + 2^2 + ... + n^2 = n(n+1)(2n+1)/6 using telescoping cubes (k+1)^3 - k^3.",
    "Explain why speculative decoding with rejection sampling preserves the exact target distribution p(x) even for non-zero temperature T > 0, proving P(output = x) = p(x) algebraically.",
    "Prove that the number of binary trees with n internal nodes equals the n-th Catalan number C_n = C(2n, n)/(n+1) using generating functions.",
    "Compute the determinant and inverse of the 3x3 Vandermonde matrix V(1, 2, 4) and prove the general Vandermonde determinant formula.",
    "Derive the optimal hash table load factor balancing probe length vs memory footprint for linear probing vs Robin Hood hashing.",
    "Prove that sqrt(p) is irrational for every prime p using the Fundamental Theorem of Arithmetic.",
]

PTBR_EXTRA = [
    "Explique em português técnico conciso como funciona o escalonador CFS/EEVDF do kernel Linux, latência de agendamento e isolamento de CPUs para cargas de baixa latência.",
    "Escreva em português um guia direto sobre como funciona o formato GGUF, quantização por blocos com escalas (K-quants e I-quants) e dequantização vetorizada em GPU.",
    "Explique em português as diferenças entre memória virtual, paginação sob demanda, page cache do Linux e I/O direto (O_DIRECT / io_uring) em bancos de dados.",
    "Detalhe em português como funcionam HIP Graphs e CUDA Graphs para eliminar overhead de despacho da CPU em loops de inferência token-a-token.",
    "Explique em português como funciona o algoritmo de atenção esparsa por blocos (indexer + top-k pools) em contextos de 128K tokens e por que ele mantém a latência quase constante.",
    "Escreva em português um resumo prático sobre Mixture-of-Experts (MoE) esparsos: roteamento top-k, balanceamento de carga, shared experts e por que MoE reduz FLOPs mas exige alta largura de banda de memória.",
    "Explique em português como funcionam arquiteturas híbridas (Gated DeltaNet / linear attention + Full/Sparse Attention) para escalar janelas de contexto longas com uso controlado de VRAM.",
    "Compare em português alocadores de memória modernos (glibc malloc, jemalloc, mimalloc, arena allocators) focando em fragmentação, caches por thread e latência p99.",
    "Explique em português como funcionam barreiras de memória em CPUs x86-64 vs ARM64 (TSO vs weak memory ordering) e como `std::memory_order_acquire/release` mapeia para instruções de hardware.",
    "Crie um guia conciso em português sobre compressão sem perdas (LZ77, Huffman, ANS/Zstandard), explicando por que Zstd supera gzip em taxa e velocidade de descompressão.",
    "Explique em português como funciona o protocolo PCIe Gen4/Gen5 (lanes, codificação 128b/130b, DMA, pinned host memory) e por que transferências H2D frequentes criam gargalos em GPUs.",
    "Detalhe em português o funcionamento interno do compilador LLVM: IR em SSA, passes de otimização (inlining, GVN, loop vectorization), alocação de registradores e spilling para memória privada.",
    "Explique em português como projetar sistemas de fila de mensagens com garantias at-least-once, idempotency keys, outbox transacional e dead-letter queues.",
    "Escreva em português uma explicação técnica sobre B-Trees vs LSM-Trees em SSDs NVMe, analisando amplificação de leitura, escrita e espaço.",
    "Explique em português como funciona a especulação de rascunho por difusão em bloco (block-diffusion speculative decoding) vs modelos draft autoregressivos tradicionais.",
]


def load_long_code_chunks() -> list[tuple[str, str]]:
    """Build realistic 28KB-48KB (~8K-13K tokens) multi-file C++/Python code prefixes from llama.cpp-rocm."""
    files = []
    for pat in [
        "/home/marco/Projects/llama.cpp-rocm/src/llama-context.cpp",
        "/home/marco/Projects/llama.cpp-rocm/src/llama-kv-cache.cpp",
        "/home/marco/Projects/llama.cpp-rocm/src/llama-model.cpp",
        "/home/marco/Projects/llama.cpp-rocm/src/llama-graph.cpp",
        "/home/marco/Projects/llama.cpp-rocm/src/llama-batch.cpp",
        "/home/marco/Projects/llama.cpp-rocm/src/llama-memory-hybrid.cpp",
        "/home/marco/Projects/llama.cpp-rocm/common/arg.cpp",
        "/home/marco/Projects/llama.cpp-rocm/common/common.cpp",
        "/home/marco/Projects/llama.cpp-rocm/common/sampling.cpp",
        "/home/marco/Projects/llama.cpp-rocm/common/json-schema-to-grammar.cpp",
        "/home/marco/Projects/llama.cpp-rocm/tools/server/server-context.cpp",
        "/home/marco/Projects/llama.cpp-rocm/tools/server/server-task.cpp",
        "/home/marco/Projects/llama.cpp-rocm/ggml/src/ggml-backend.cpp",
        "/home/marco/Projects/llama.cpp-rocm/ggml/src/ggml-alloc.cpp",
    ]:
        if os.path.exists(pat):
            files.append(pat)

    chunks = []
    for path in files:
        txt = open(path, "r", errors="ignore").read()
        rel = os.path.relpath(path, "/home/marco/Projects/llama.cpp-rocm")
        # 36KB chunks (~9K-11K tokens)
        for off in range(0, min(len(txt), 180000), 36000):
            seg = txt[off : off + 36000]
            if len(seg) >= 24000:
                chunks.append((f"{rel}@{off}", seg))
    return chunks


def build_prompts(seed: int = 123) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    idx = 0

    def add(domain: int, tag: str, prompt: str, n_predict: int, think: bool):
        nonlocal idx
        suffix = "<|im_start|>assistant\n" if think else "<|im_start|>assistant\n<think>\n</think>\n"
        items.append(
            {
                "id": f"op2_{idx:05d}",
                "domain": domain,
                "tag": tag,
                "prompt": f"<|im_start|>user\n{prompt}<|im_end|>\n{suffix}",
                "n_predict": n_predict,
                "think": think,
            }
        )
        idx += 1

    # 1. Pure direct C++20 code (35 direct + 20 variant = 55)
    for i, spec in enumerate(CPP_DIRECT_TASKS):
        add(0, f"cpp_dir_{i}", f"Write clean, idiomatic {spec}. Output complete, compilable C++20 code.", 448, think=False)
        if i < 20:
            add(0, f"cpp_opt_{i}", f"Implement {spec} focusing on cache locality and zero UB. Output clean C++20 code with a concise benchmark.", 448, think=False)

    # 2. Pure direct Python code (25 direct + 15 variant = 40)
    for i, spec in enumerate(PY_DIRECT_TASKS):
        add(0, f"py_dir_{i}", f"Write clean, production-ready {spec}. Output complete Python 3.12 code with type hints.", 448, think=False)
        if i < 15:
            add(0, f"py_think_{i}", f"Design and implement {spec} with edge-case tests.", 448, think=True)

    # 3. Rust, TypeScript, Go, CUDA/HIP direct code (30 direct + 15 variant = 45)
    for i, (lang, spec) in enumerate(OTHER_LANG_TASKS):
        add(0, f"{lang.lower()}_dir_{i}", f"Write clean, idiomatic {lang} code implementing {spec}. Output complete code.", 448, think=False)
        if i % 2 == 0:
            add(0, f"{lang.lower()}_v2_{i}", f"Implement {spec} in {lang}, prioritizing clarity, safety, and concise unit tests.", 448, think=False)

    # 4. Edit/Copy code refactoring (15 prompts)
    for i in range(15):
        tmpl = EDIT_REFACTOR_TEMPLATES[i % len(EDIT_REFACTOR_TEMPLATES)]
        base = MINI_CODE_BASES[i % len(MINI_CODE_BASES)]
        add(0, f"edit_copy_{i}", tmpl.format(code=base), 384, think=False)

    # 5. Long-context (8K-11K tokens!) Coding, Tool-Call, AND Reasoning (90 prompts!)
    long_chunks = load_long_code_chunks()
    rng.shuffle(long_chunks)
    for i, (name, seg) in enumerate(long_chunks[:72]):
        mod = i % 4
        if mod == 0:
            # Long-context direct C++ coding
            p = f"Here is a large codebase excerpt for context:\n\n```cpp\n{seg}\n```\n\nNow write a clean, self-contained C++20 helper class (unrelated to modifying the file) implementing {CPP_DIRECT_TASKS[i % len(CPP_DIRECT_TASKS)]}."
            add(0, f"long10k_code_{i}", p, 384, think=False)
        elif mod == 1:
            # Long-context code review / refactoring of the actual excerpt
            p = f"Analyze this C++ implementation excerpt carefully:\n\n```cpp\n{seg}\n```\n\nWrite a clean C++20 diagnostic wrapper or unit-test helper referencing the exact structs and functions above to validate invariants and error paths."
            add(0, f"long10k_ref_{i}", p, 384, think=False)
        elif mod == 2:
            # Long-context structured JSON tool-call
            p = f"Reference codebase context:\n\n```cpp\n{seg}\n```\n\nGenerate a JSON array of 6 structured tool calls (`read_file`, `grep_search`, `edit_file`, `run_command`) to audit and test the key functions in this excerpt. Output only valid JSON."
            add(1, f"long10k_tool_{i}", p, 384, think=False)
        else:
            # Long-context reasoning (<think>...</think> — directly boosts 60K & 120K reasoning!)
            rp = REASONING_EXTRA[i % len(REASONING_EXTRA)]
            p = f"Background technical archive (ignore for the math question below):\n\n```cpp\n{seg}\n```\n\nNow solve this problem carefully step by step:\n{rp}"
            add(2, f"long10k_reason_{i}", p, 448, think=True)

    # 6. Short-context structured JSON / tool-call (40 prompts)
    for i, scen in enumerate(TOOL_JSON_SCENARIOS):
        add(1, f"tool2_json_{i}", f"Generate a JSON array of 6 tool calls for {scen}. Each item must include `step`, `tool`, `arguments`, and `description`. Output only JSON.", 384, think=False)
        add(1, f"tool2_xml_{i}", f"Emit a sequence of 5 `<tool_call>{{\"name\": ..., \"arguments\": ...}}</tool_call>` blocks to handle {scen}.", 384, think=False)

    # 7. Short-context Reasoning (40 prompts — strong anti-forgetting anchor!)
    for i, rp in enumerate(REASONING_EXTRA):
        add(2, f"reason2_think_{i}", rp, 512, think=True)
        if i < 15:
            add(2, f"reason2_dir_{i}", rp + " Show all steps clearly and concisely.", 384, think=False)

    # 8. PT-BR (30 prompts — direct + thinking)
    for i, pp in enumerate(PTBR_EXTRA):
        add(3, f"ptbr2_dir_{i}", pp, 384, think=False)
        add(3, f"ptbr2_think_{i}", pp, 448, think=True)

    # Deterministic 95% train / 5% val stratified by domain
    by_dom: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    for it in items:
        by_dom[it["domain"]].append(it)
    for dom, lst in by_dom.items():
        rng.shuffle(lst)
        n_val = max(2, int(round(0.05 * len(lst))))
        for k, it in enumerate(lst):
            it["split"] = 1 if k < n_val else 0

    rng.shuffle(items)
    return items


def wait_server(port: int, timeout: float = 120.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("llama-server timeout")


def complete(port: int, prompt: str, n_predict: int) -> dict[str, Any]:
    payload = json.dumps(
        {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "repeat_penalty": 1.0,
            "cache_prompt": False,
            "stop": ["<|im_end|>"],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/marco/Projects/dflash2-train/data/onpolicy_rollouts_v2.jsonl")
    ap.add_argument("--port", type=int, default=8123)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    items = build_prompts()
    done_ids = set()
    if os.path.exists(args.out):
        for ln in open(args.out):
            if ln.strip():
                try:
                    done_ids.add(json.loads(ln)["id"])
                except Exception:
                    pass
    todo = [it for it in items if it["id"] not in done_ids]
    print(f"V2 Rollouts: total={len(items)}, done={len(done_ids)}, remaining={len(todo)}", flush=True)
    if not todo:
        return

    env = os.environ.copy()
    env.update(W18_ENV)
    cmd = [
        SERVER_BIN,
        "-m", MODEL_TGT,
        "-md", MODEL_DFT,
        "-ngl", "999",
        "-ngld", "999",
        "-c", "32768",
        "-b", "512",
        "-ub", "512",
        "-fa", "on",
        "-ctk", "q5_0",
        "-ctv", "q4_0",
        "--spec-type", "draft-dflash2",
        "--spec-draft-n-max", "3",
        "--port", str(args.port),
        "--host", "127.0.0.1",
        "-np", "1",
        "--no-webui",
    ]
    log_f = open(os.path.join(os.path.dirname(args.out), "rollout_v2_server.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        wait_server(args.port)
        t0 = time.time()
        gen_toks = 0
        with open(args.out, "a") as fout:
            for idx, it in enumerate(todo):
                res = complete(args.port, it["prompt"], it["n_predict"])
                content = res.get("content", "")
                timings = res.get("timings", {})
                n_pred = int(timings.get("predicted_n", 0))
                gen_toks += n_pred
                rec = {
                    "id": it["id"],
                    "domain": it["domain"],
                    "split": it["split"],
                    "tag": it["tag"],
                    "prompt": it["prompt"],
                    "completion": content,
                    "prompt_n": int(timings.get("prompt_n", 0)),
                    "pred_n": n_pred,
                    "pred_tps": round(float(timings.get("predicted_per_second", 0.0)), 2),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if (idx + 1) % 25 == 0 or idx + 1 == len(todo):
                    dt = time.time() - t0
                    print(
                        f"[{idx+1:3d}/{len(todo)}] gen_toks={gen_toks:,} ({gen_toks/max(dt,1e-6):.1f} t/s eff) "
                        f"last={it['tag']} prompt_n={rec['prompt_n']} pred_n={n_pred} tps={rec['pred_tps']}",
                        flush=True,
                    )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()


if __name__ == "__main__":
    main()
