#!/usr/bin/env python3
"""Generate 100% on-policy greedy rollouts from quantized Qwen4-35B-A3B-UD-IQ3_S
using Wave 18 llama-server (250-300 t/s) across coding, tool_call, reasoning, and PT-BR
(both short-context and long-context 3K-16K prefixes).

Strictly excludes all bench_p0.py benchmark prompts to guarantee zero evaluation leakage.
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

# Domain IDs: 0=coding, 1=tool_call, 2=reasoning, 3=pt_br
CODING_SPECS = [
    ("Python", "an O(1) LFU cache with doubly-linked frequency buckets, capacity enforcement, and pytest unit tests"),
    ("Python", "an async token-bucket rate limiter with per-key burst limits, asyncio.Lock safety, and jittered retry decorator"),
    ("Python", "a recursive-descent JSON parser from scratch supporting unicode escapes, numbers, arrays, objects, and line/col error diagnostics"),
    ("Python", "a minimal SQLite-backed job queue supporting retries, exponential backoff, dead-letter table, and worker heartbeats"),
    ("Python", "a radix tree (compressed trie) for HTTP URL routing with path params (:id) and wildcard (*path) matching"),
    ("Python", "a streaming CSV parser handling RFC 4180 quoted fields, escaped quotes, embedded newlines, and schema validation"),
    ("Python", "a topological sort and cycle detector for a DAG build system with parallel task execution using ThreadPoolExecutor"),
    ("Python", "a persistent copy-on-write B-tree index in memory with range scan iterators and snapshot isolation"),
    ("Python", "a Myers diff algorithm producing unified diff hunks with configurable context lines"),
    ("Python", "a zero-dependency binary wire protocol encoder/decoder using struct with varint framing and CRC32 checksums"),
    ("Python", "a Fenwick tree (Binary Indexed Tree) supporting 2D range sum queries and point updates with randomized verification"),
    ("Python", "an interval tree for scheduling overlapping time ranges with merge, query, and free-slot finder"),
    ("Python", "a fast Bloom filter using double hashing (xxhash/blake2b) with optimal bit-array sizing from (n, fp_rate)"),
    ("Python", "a lightweight dependency injection container with singleton/transient scopes, type-annotation resolution, and cycle errors"),
    ("Python", "a state-machine markdown table and fenced code block extractor with byte-offset tracking"),
    ("C++20", "a slab allocator for fixed-size objects with intrusive free lists, alignment guarantees, and RAII handle wrapper"),
    ("C++20", "an open-addressing Robin Hood hash map with backward-shift deletion, power-of-two growth, and transparent lookup"),
    ("C++20", "a coroutine-based generator<T> template with iterator support, exception propagation, and lazy Fibonacci/range examples"),
    ("C++20", "a SIMD-friendly flat sorted vector map with binary search, bulk insert, and custom comparator"),
    ("C++20", "a work-stealing Chase-Lev deque using std::atomic with memory_order_acquire/release and multi-threaded stress test"),
    ("C++20", "a hierarchical timing wheel for millisecond timers supporting schedule, cancel, and tick advancement"),
    ("C++20", "a zero-copy HTTP/1.1 request parser using std::string_view with chunked transfer-encoding state machine"),
    ("C++20", "an intrusive red-black tree container with O(1) erase given node pointer and invariant checker"),
    ("C++20", "a thread-safe bounded MPMC blocking queue using std::mutex and two condition variables with graceful shutdown"),
    ("C++20", "a compact bitset with popcount, find_first_set, bitwise set ops, and std::countr_zero iteration"),
    ("C++20", "an arena bump allocator with checkpoint/rewind markers and std::pmr::memory_resource adapter"),
    ("C++20", "a lightweight command-line flag parser supporting short/long flags, typed values, defaults, and formatted help"),
    ("C++20", "a radix sort (LSD 8-bit passes) for uint64_t and IEEE-754 floats with sign-bit flipping and benchmark harness"),
    ("Rust", "a generic arena-allocated graph with generational indices, BFS/DFS iterators, and cycle detection"),
    ("Rust", "an immutable rope data structure for text editors supporting split, concat, line indexing, and UTF-8 slicing"),
    ("Rust", "a write-ahead log (WAL) with framed records, CRC32C verification, fsync batching, and crash recovery iterator"),
    ("Rust", "a lock-free atomic bitset supporting concurrent set, clear, test_and_set, and snapshot iteration"),
    ("Rust", "a parser combinator library (tag, take_while, map, alt, separated_list) used to parse INI config files"),
    ("Rust", "a consistent hashing ring with virtual nodes, bounded load, and smooth key migration reporting"),
    ("Rust", "an async TCP reverse proxy using tokio with round-robin backend health checks and idle timeouts"),
    ("Rust", "a compact roaring-style bitmap supporting array and bitset containers with union and intersection"),
    ("TypeScript", "a strongly typed reactive signal/computed/effect dependency graph with topological glitch-free updates"),
    ("TypeScript", "a typed finite state machine builder with guarded transitions, entry/exit hooks, and exhaustive event checks"),
    ("TypeScript", "an in-memory TTL cache with LRU eviction, stale-while-revalidate loader deduplication, and metrics"),
    ("TypeScript", "a Zod-like runtime schema validator with static type inference for objects, unions, arrays, and refinements"),
    ("TypeScript", "a virtualized list scroll-window calculator supporting variable row heights via Fenwick tree prefix sums"),
    ("TypeScript", "an optimistic concurrency CRDT LWW-Element-Set with vector clocks and JSON merge serialization"),
    ("Go", "a concurrent singleflight request coalescer with context cancellation and stale-error suppression"),
    ("Go", "a leaky-bucket + sliding-window HTTP middleware rate limiter with sharded sync.RWMutex maps"),
    ("Go", "a worker pool with bounded queue, graceful draining on SIGINT, panic recovery, and Prometheus-style counters"),
    ("Go", "a minimal Raft log storage engine supporting Append, Truncate, Snapshot metadata, and term/index queries"),
    ("Go", "a streaming NDJSON log aggregator with regex filters, tumbling time windows, and percentile sketches"),
    ("SQL", "PostgreSQL schema and window-function queries for multi-tenant usage metering, rolling 7-day active users, cohort retention, and anomaly detection"),
    ("SQL", "ClickHouse / DuckDB analytical queries for e-commerce funnel conversion, sessionization with 30-minute gaps, and top-N per category"),
    ("CUDA/HIP", "a warp-level (wave32) parallel prefix sum (inclusive/exclusive scan) and stream compaction kernel with shared memory bank-conflict avoidance"),
    ("CUDA/HIP", "a tiled FP16 matrix transpose kernel with +1 shared memory padding and vectorized float4 global loads/stores"),
    ("CUDA/HIP", "a fused LayerNorm + residual add + SiLU kernel using Welford online mean/variance and wave32 shuffle reductions"),
    ("CUDA/HIP", "a block-wide radix select top-k (k=32) kernel over float scores using 8-bit histogram passes in LDS/shared memory"),
    ("Bash", "a production-grade backup rotation script with flock locking, rsync --link-dest snapshots, SHA-256 manifest verification, and retention pruning"),
    ("Bash", "a CI/CD git bisect automation script that builds, runs targeted pytest/ctest suites, logs timings, and reports the first regressing commit"),
]

CODING_TASKS_VARIANTS = [
    "Write clean, production-ready {lang} code implementing {desc}. Include docstrings/comments and a concise self-test.",
    "Implement {desc} in idiomatic {lang}. Prioritize clarity, edge-case handling, and zero memory/resource leaks.",
    "You are a senior engineer. Write a complete, self-contained {lang} module for {desc}, followed by 4 edge-case unit tests.",
]

TOOL_CALL_SCENARIOS = [
    "diagnosing a sudden PostgreSQL replication lag spike across primary and two read replicas",
    "investigating a Kubernetes pod CrashLoopBackOff in the `payments` namespace with OOMKilled events",
    "auditing a Git repository for accidentally committed API keys, large binary blobs, and stale release branches",
    "triaging a 502 Bad Gateway storm behind an Nginx + Gunicorn microservices stack",
    "automating a database schema migration with pre-flight backup, lock-timeout check, migration run, and smoke query",
    "debugging a Python memory leak in a long-running Celery worker process on Ubuntu",
    "performing a zero-downtime Redis cluster slot rebalance and verifying key distribution",
    "profiling a slow Rust HTTP service using perf, flamegraph generation, and tokio-console metrics",
    "reviewing an open pull request: fetching diff, running linter, running unit tests, checking coverage, and posting review comments",
    "investigating flaky Playwright end-to-end tests in CI: downloading traces, checking network logs, and comparing screenshots",
    "setting up an AWS S3 lifecycle policy, verifying IAM bucket permissions, and checking CloudTrail access logs",
    "debugging a Docker multi-stage build failure with broken layer cache and DNS resolution errors",
    "recovering a corrupted Kafka consumer group offset and verifying lag across 12 partitions",
    "analyzing a spike in p99 API latency using Prometheus PromQL, Jaeger trace search, and slow-query logs",
    "migrating a monorepo package from Jest to Vitest: scanning config files, updating imports, running test matrix",
    "investigating an SSL/TLS certificate expiry alert across load balancers, ingress controllers, and internal mTLS certs",
    "building a release checklist workflow: tagging git commit, building artifacts, signing checksums, publishing release notes",
    "diagnosing GPU kernel stalls and PCIe bandwidth bottlenecks in a multi-GPU PyTorch training job",
    "triaging a broken DNS propagation issue after migrating nameservers with DNSSEC enabled",
    "cleaning up orphaned EBS volumes, unattached elastic IPs, and idle RDS snapshots across staging accounts",
    "refactoring a legacy TypeScript module: locating all callers via grep, updating signatures, running tsc --noEmit, and running tests",
    "investigating deadlocks in a Go service using pprof goroutine dumps, mutex profiles, and race detector runs",
    "auditing Linux host security: checking SSH config, sudoers, open listening sockets, fail2ban status, and unattended upgrades",
    "benchmarking a C++ binary before and after a compiler flag change using hyperfine, perf stat, and size comparison",
    "debugging a GitHub Actions workflow failure caused by expired OIDC tokens and missing artifact uploads",
    "setting up OpenTelemetry collectors: validating YAML config, testing OTLP ingestion, checking drop counters",
    "reproducing and fixing a race condition in a Node.js WebSocket server using load testing and heap snapshots",
    "investigating Elasticsearch yellow cluster health, unassigned shards, and JVM GC pause spikes",
    "preparing a hotfix branch from production tag, cherry-picking two commits, running regression suite, and opening a PR",
    "inspecting a Linux kernel OOM killer event in dmesg, cgroup memory.events, and systemd journal logs",
]

TOOL_CALL_FORMATS = [
    "Generate a JSON array of 5 to 8 structured tool calls (each with `id`, `tool`, `arguments`, and `purpose`) for {scen}. Output valid JSON only.",
    "You are an autonomous coding agent with tools `shell`, `read_file`, `grep_search`, `edit_file`, and `http_get`. Emit a realistic sequence of `<tool_call>{{\"name\": ..., \"arguments\": ...}}</tool_call>` blocks to handle {scen}, with brief 1-line reasoning before each call.",
    "Produce a strict JSON workflow object (`plan_id`, `steps[]` where each step has `step`, `tool`, `params`, `on_error`, `expected_output_schema`) for {scen}. Output JSON only.",
]

REASONING_PROMPTS = [
    "Prove step by step that there are infinitely many primes congruent to 3 (mod 4), and verify the first 8 such primes.",
    "A fair six-sided die is rolled repeatedly until two consecutive sixes appear. Compute the expected number of rolls using a Markov chain and verify with an alternative recurrence.",
    "Prove that every tree with n >= 2 vertices has at least two leaves, and compute the number of labeled trees on n=6 vertices using Cayley's formula and Prüfer codes.",
    "Derive the closed-form solution for the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} + n with a_0 = 1, a_1 = 2, and check n = 2, 3, 4, 5.",
    "Show why comparison-based sorting requires Omega(n log n) comparisons in the worst case using the decision tree argument and Stirling's approximation.",
    "A cache has 4-way set associativity, 64-byte lines, and 32 KiB total capacity. Calculate the number of sets, index bits, offset bits, and tag bits for a 48-bit physical address, and analyze stride-2048 access conflict misses.",
    "Explain mathematically why Little's Law (L = lambda * W) dictates minimum in-flight memory requests to saturate a 800 GB/s memory bus with 180 ns round-trip latency.",
    "Prove that the sum of the first n odd cubes 1^3 + 3^3 + ... + (2n-1)^3 equals n^2 (2n^2 - 1) by induction and by subtracting even cubes.",
    "Suppose 100 prisoners play the loop strategy with 100 boxes. Derive the exact survival probability 1 - sum_{k=51}^{100} 1/k and approximate it numerically.",
    "Given a directed graph with negative edge weights but no negative cycles, prove correctness of the Bellman-Ford algorithm after |V|-1 relaxation rounds.",
    "Derive the optimal draft length k* in speculative decoding as a function of token acceptance probability alpha and draft-to-target latency ratio c.",
    "Prove that sqrt(2) + sqrt(3) is irrational and find its minimal polynomial over Q.",
    "Analyze the amortized O(1) cost of dynamic array doubling using both the accounting method and the potential function Phi = 2*size - capacity.",
    "Calculate the integral of e^{-x^2} from -inf to +inf using polar coordinates, then derive the variance of a standard normal distribution.",
    "A biased coin lands heads with probability p. How can you simulate a fair coin (von Neumann extractor), and what is the expected number of flips per fair bit?",
    "Prove the AM-GM inequality for n positive reals using Cauchy's forward-backward induction, and apply it to minimize x + 4/x^2 for x > 0.",
    "Explain why B+ trees outperform binary search trees on NVMe SSDs by deriving I/O page reads as a function of branching factor B=512 vs 2 for 10^9 keys.",
    "Solve the 0/1 knapsack problem for capacity W=10 with items (w,v) = [(2,6), (3,10), (4,12), (5,16), (6,18)], showing the DP table and optimal item reconstruction.",
    "Prove that in any group of 6 people, there are either 3 mutual acquaintances or 3 mutual strangers (Ramsey number R(3,3)=6).",
    "Derive the roofline ridge point (FLOP/byte) for a GPU with 51.6 TFLOP/s FP16 compute and 800 GB/s HBM/GDDR bandwidth, and classify GEMV vs GEMM at batch sizes B=1, 4, 32, 128.",
    "Show that a bipartite graph has no odd-length cycles and prove the converse by BFS layer parity.",
    "Compute the number of ways to tile a 2x10 board with 1x2 dominoes and a 3x6 board with 1x2 dominoes using recurrence relations.",
    "Prove that every positive integer has a unique representation as a sum of non-consecutive Fibonacci numbers (Zeckendorf's theorem).",
    "Explain the difference between linearizability and serializability with a concrete two-client key-value execution trace that satisfies one but violates the other.",
    "Find all integer solutions to 17x + 29y = 1 using the extended Euclidean algorithm, and compute 17^{-1} mod 29.",
    "Derive the KL divergence between two univariate Gaussians N(mu_1, sigma_1^2) and N(mu_2, sigma_2^2) step by step.",
    "Prove that the harmonic series diverges using Cauchy's condensation test and bound H_n between ln(n+1) and 1 + ln(n).",
    "A hash table of size m=1024 inserts n=100 keys uniformly at random. Compute the expected number of empty slots and the expected number of collisions.",
    "Derive the exact time complexity of building a binary heap bottom-up (Floyd's heapify) and prove it is O(n), not O(n log n).",
    "Explain how RoPE (Rotary Position Embeddings) achieves relative position dependence in Q^T K by deriving the 2D rotation matrix identity R_m^T R_n = R_{n-m}.",
    "Prove that for any positive integer n, 10^n - 1 is divisible by 9 and derive the divisibility rule for 11 using modular arithmetic.",
    "Given a weighted undirected graph, prove the cut property that guarantees the lightest edge crossing any cut belongs to some Minimum Spanning Tree.",
    "Compute the eigenvalues and eigenvectors of the 2x2 matrix [[4, 1], [2, 3]] and use diagonalization to compute A^5.",
    "In an M/M/1 queue with arrival rate lambda=8 req/s and service rate mu=10 req/s, compute utilization, average queue length, and mean sojourn time.",
    "Prove Fermat's Little Theorem using the multiplicative group (Z/pZ)* and use it to compute 3^100 mod 13.",
    "Explain why two-phase commit (2PC) blocks on coordinator failure while Raft continues making progress as long as a strict majority is alive.",
    "Derive the variance of the sample mean of n i.i.d. observations and explain Bessel's correction (n-1) for the unbiased sample variance estimator.",
    "Show how dynamic programming solves matrix chain multiplication for dimensions [10, 30, 5, 60, 10] and find the optimal parenthesization.",
    "Prove that the number of subsets of an n-element set with even cardinality equals the number of subsets with odd cardinality (for n >= 1).",
    "Analyze why KV-cache quantization to Q5_0/Q4_0 preserves attention accuracy better than uniform INT4 by comparing per-block scaling error bounds.",
    "Solve the differential equation dy/dx + 2y = e^{-x} with y(0) = 3 using an integrating factor and verify by substitution.",
    "Derive the expected number of comparisons in randomized QuickSort using indicator random variables X_{ij}.",
    "Prove that the set of rational numbers Q is countable while the real interval (0, 1) is uncountable via Cantor's diagonal argument.",
    "Calculate the probability that at least two people share a birthday in a room of 23 people and derive the Gaussian approximation.",
    "Explain the CAP theorem and PACELC framework with concrete architectural tradeoffs in Cassandra, Spanner, and PostgreSQL.",
    "Prove that every planar graph has a vertex of degree at most 5 using Euler's formula V - E + F = 2.",
    "Derive the backpropagation gradient of Softmax + Cross-Entropy loss with respect to the pre-softmax logits z_i.",
    "Find the shortest path from node A to F in a weighted DAG using topological relaxation and compare against Dijkstra's algorithm.",
    "Prove that the product of any four consecutive integers plus 1 is always a perfect square.",
    "Derive the optimal batch size and gradient accumulation steps to match an effective batch of 64K tokens under a 20 GB VRAM budget.",
]

PTBR_PROMPTS = [
    "Explique em português técnico claro como funciona o algoritmo Raft para consenso distribuído, detalhando eleição de líder, replicação de log e segurança em partições de rede.",
    "Escreva um guia prático em português sobre índices B-Tree vs GIN vs BRIN no PostgreSQL, com exemplos SQL de quando usar cada um e como interpretar um EXPLAIN ANALYZE.",
    "Explique em português as diferenças entre threads do SO, corrotinas (async/await) em Python e goroutines em Go, incluindo o impacto do GIL e do escalonador M:N.",
    "Descreva em português como funciona a coleta de lixo geracional e o gerenciamento de memória por ownership/borrowing em Rust, comparando latência de cauda (p99).",
    "Crie um tutorial conciso em português com código Python sobre como implementar cache distribuído com Redis usando padrão Cache-Aside e proteção contra cache stampede.",
    "Explique em português o funcionamento do TLS 1.3 handshake, comparando 1-RTT e 0-RTT, forward secrecy com ECDHE e riscos de replay attack.",
    "Detalhe em português as melhores práticas para observabilidade em microsserviços usando OpenTelemetry: logs estruturados, métricas RED/USE e tracing distribuído.",
    "Explique em português como funciona o mecanismo de atenção Multi-Head e Grouped-Query Attention (GQA) em Transformers modernos e por que GQA reduz o tamanho do KV cache.",
    "Escreva em português uma explicação didática sobre contenção de locks, false sharing em linhas de cache de 64 bytes e como usar std::atomic com ordenação acquire/release em C++.",
    "Compare em português arquiteturas orientadas a eventos usando Apache Kafka vs RabbitMQ, discutindo particionamento, semântica exactly-once e backpressure.",
    "Explique em português como funcionam namespaces, cgroups v2 e overlayfs no kernel Linux para viabilizar containers sem virtualização completa de hardware.",
    "Crie um resumo técnico em português sobre quantização de pesos em LLMs (FP16, Q8_0, Q6_K, Q4_K_M e IQ3_S), discutindo trade-offs entre perplexidade, VRAM e velocidade.",
    "Explique em português como funciona o algoritmo de diff de Myers usado pelo Git e por que o Git armazena snapshots completos comprimidos em packfiles em vez de apenas deltas.",
    "Descreva em português padrões de resiliência para APIs críticas: circuit breaker, bulkhead, timeout adaptativo, retry com jitter exponencial e idempotência.",
    "Explique em português o que são páginas de memória virtual, TLB misses, huge pages (2 MiB) e como o page fault funciona no Linux.",
    "Escreva em português um guia de depuração de performance em aplicações React/Next.js cobrindo re-renderizações desnecessárias, bundle splitting, hidratação e Web Vitals.",
    "Explique em português como funciona o algoritmo FlashAttention (tiling em SRAM e softmax online) e por que ele reduz acessos à memória HBM de O(N^2) para O(N).",
    "Detalhe em português como projetar migrações de banco de dados zero-downtime (padrão expand-and-contract) para renomear colunas e adicionar índices concorrentes sem travar produção.",
    "Explique em português as diferenças entre autenticação por sessão (cookies HttpOnly), JWT stateless e OAuth 2.0 com PKCE, incluindo estratégias seguras de revogação.",
    "Crie um exemplo prático em português com código TypeScript demonstrando validação de entrada, tipagem discriminada (discriminated unions) e tratamento funcional de erros com Result<T, E>.",
    "Explique em português o pipeline gráfico e de computação em GPUs modernas: wavefronts/warps, ocupação de registradores, coalescência de acesso à memória global e memória compartilhada (LDS).",
    "Descreva em português como configurar um pipeline CI/CD seguro com build reproduzível, análise estática (SAST), verificação de dependências e deploy canário com rollback automático.",
    "Explique em português como funcionam bancos de dados colunares (Parquet, DuckDB, ClickHouse), compressão por dicionário/RLE e execução vetorizada SIMD.",
    "Escreva em português uma análise comparativa entre REST, gRPC (Protobuf sobre HTTP/2) e GraphQL para comunicação interna entre serviços de alta vazão.",
    "Explique em português como funciona o TCP congestion control (CUBIC e BBR), janela de recepção, slow start e por que packet loss degrada conexões de alta latência (BDP).",
    "Detalhe em português o uso de árvores LSM (Log-Structured Merge-Trees) em RocksDB/Cassandra: memtable, WAL, SSTables, compactação e amplificação de escrita.",
    "Explique em português como funciona a compilação JIT (Just-In-Time) em V8 e PyPy, incluindo inline caching, hidden classes e desotimização especulativa.",
    "Crie um guia em português sobre testes automatizados eficazes: pirâmide de testes, property-based testing com Hypothesis, mocks vs fakes e testes de contrato.",
    "Explique em português como funciona o protocolo QUIC e o HTTP/3, resolvendo head-of-line blocking no transporte e acelerando reconexão em redes móveis.",
    "Descreva em português técnicas de otimização em SQL analítico: particionamento por data, materialized views, pushdown de predicados e eliminação de subqueries correlacionadas.",
    "Explique em português como implementar busca híbrida (BM25 + vetores densos com HNSW e Reciprocal Rank Fusion) em sistemas de RAG em produção.",
    "Escreva em português um tutorial sobre profiling em Linux usando perf record, perf stat, flamegraphs e eBPF/bpftrace para localizar gargalos de CPU e I/O.",
    "Explique em português o funcionamento do algoritmo de consenso Paxos simplificado e compare sua ergonomia de implementação com Raft.",
    "Detalhe em português estratégias de sharding horizontal de bancos de dados: hash consistente, chave de shard, transações distribuídas (Saga/Outbox) e rebalanceamento.",
    "Explique em português o papel de Attention Sinks, Sliding Window Attention (SWA) e RoPE scaling (YaRN/NTK) na extensão da janela de contexto de LLMs para 128K+ tokens.",
]


def load_real_code_snippets() -> list[tuple[str, str]]:
    """Load diverse real C++/Python/CMake files from llama.cpp-rocm (excluding bench_p0/ringbuffer)
    to create realistic 3K-14K long-context coding & tool-call prefixes."""
    candidates = []
    for pat in [
        "/home/marco/Projects/llama.cpp-rocm/common/*.cpp",
        "/home/marco/Projects/llama.cpp-rocm/common/*.h",
        "/home/marco/Projects/llama.cpp-rocm/src/llama-grammar.cpp",
        "/home/marco/Projects/llama.cpp-rocm/src/llama-sampling.cpp",
        "/home/marco/Projects/llama.cpp-rocm/src/llama-vocab.cpp",
        "/home/marco/Projects/llama.cpp-rocm/src/llama-memory-hybrid*.cpp",
        "/home/marco/Projects/llama.cpp-rocm/ggml/src/ggml-opt.cpp",
        "/home/marco/Projects/llama.cpp-rocm/tools/server/server-http.cpp",
        "/home/marco/Projects/llama.cpp-rocm/tools/server/server-queue.cpp",
        "/home/marco/Projects/llama.cpp-rocm/tools/server/server-task.cpp",
    ]:
        candidates.extend(sorted(glob.glob(pat)))
    snippets = []
    for path in candidates:
        try:
            txt = open(path, "r", errors="ignore").read()
        except OSError:
            continue
        if len(txt) < 8000:
            continue
        name = os.path.relpath(path, "/home/marco/Projects/llama.cpp-rocm")
        # Slice into 12KB-36KB chunks (~3K-10K tokens)
        for off in range(0, min(len(txt), 96000), 28000):
            chunk = txt[off : off + 28000]
            if len(chunk) >= 10000:
                snippets.append((f"{name}@char{off}", chunk))
    return snippets


def build_prompt_list(seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    idx = 0

    def add_item(domain: int, tag: str, prompt: str, n_predict: int, think: bool):
        nonlocal idx
        suffix = "<|im_start|>assistant\n" if think else "<|im_start|>assistant\n<think>\n</think>\n"
        full = f"<|im_start|>user\n{prompt}<|im_end|>\n{suffix}"
        items.append(
            {
                "id": f"op_{idx:05d}",
                "domain": domain,
                "tag": tag,
                "prompt": full,
                "n_predict": n_predict,
                "think": think,
            }
        )
        idx += 1

    # 1. Short-context Coding (~110 prompts, mix of direct & thinking)
    for i, (lang, desc) in enumerate(CODING_SPECS):
        tmpl1 = CODING_TASKS_VARIANTS[i % len(CODING_TASKS_VARIANTS)]
        add_item(0, f"code_short_{lang}", tmpl1.format(lang=lang, desc=desc), 448, think=False)
        if i % 2 == 0:
            tmpl2 = CODING_TASKS_VARIANTS[(i + 1) % len(CODING_TASKS_VARIANTS)]
            add_item(0, f"code_think_{lang}", tmpl2.format(lang=lang, desc=desc), 448, think=True)

    # 2. Long-context Coding (~65 prompts with 3K-10K real source file prefixes)
    code_snips = load_real_code_snippets()
    rng.shuffle(code_snips)
    long_code_asks = [
        "Analyze the following source file excerpt, identify 3 concrete edge cases or potential failure modes, and write a clean C++/Python helper or patch snippet addressing the most important one:\n\n```cpp\n{code}\n```",
        "Read the code below carefully. Write a concise architectural summary of its key data structures and invariants, then implement a unit test harness covering 4 corner cases in this module:\n\n```cpp\n{code}\n```",
        "Inspect this file excerpt and refactor its error-handling / logging or state-validation path into a cleaner, self-contained helper function without changing external behavior. Show the full refactored helper and call sites:\n\n```cpp\n{code}\n```",
        "Given the following implementation file, emit a JSON array of 6 code-review / refactoring tool calls (`read_file`, `grep_search`, `edit_file`, `run_tests`) referencing exact function names and symbols from the file:\n\n```cpp\n{code}\n```",
    ]
    for i, (name, chunk) in enumerate(code_snips[:68]):
        ask = long_code_asks[i % len(long_code_asks)].format(code=chunk)
        dom = 1 if (i % 4 == 3) else 0
        add_item(dom, f"long_{name}", ask, 448, think=(i % 3 == 0))

    # 3. Tool-call / JSON (~90 prompts)
    for i, scen in enumerate(TOOL_CALL_SCENARIOS):
        for j, fmt in enumerate(TOOL_CALL_FORMATS):
            add_item(1, f"tool_{i}_{j}", fmt.format(scen=scen), 384, think=(j == 1 and i % 3 == 0))

    # 4. Reasoning (~75 prompts — mostly thinking mode + some concise)
    for i, rp in enumerate(REASONING_PROMPTS):
        add_item(2, f"reason_{i}", rp, 512, think=True)
        if i < 25:
            add_item(2, f"reason_direct_{i}", rp + " Be concise and show every algebraic step clearly.", 448, think=False)

    # 5. PT-BR (~60 prompts — mix of direct and thinking)
    for i, pp in enumerate(PTBR_PROMPTS):
        add_item(3, f"ptbr_{i}", pp, 448, think=False)
        if i < 25:
            add_item(3, f"ptbr_think_{i}", pp, 448, think=True)

    # Deterministic 95% train / 5% val split stratified by domain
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
    raise RuntimeError("llama-server did not become healthy in time")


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
    ap.add_argument("--out", default="/home/marco/Projects/dflash2-train/data/onpolicy_rollouts.jsonl")
    ap.add_argument("--port", type=int, default=8121)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    items = build_prompt_list()
    if args.limit > 0:
        items = items[: args.limit]

    # Resume support
    done_ids = set()
    if os.path.exists(args.out):
        with open(args.out, "r") as f:
            for ln in f:
                if ln.strip():
                    try:
                        done_ids.add(json.loads(ln)["id"])
                    except Exception:
                        pass
    todo = [it for it in items if it["id"] not in done_ids]
    print(f"Total prompts: {len(items)}, already done: {len(done_ids)}, remaining: {len(todo)}", flush=True)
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
    log_path = os.path.join(os.path.dirname(args.out), "rollout_server.log")
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        wait_server(args.port)
        print("llama-server healthy; starting on-policy rollouts...", flush=True)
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
                if (idx + 1) % 20 == 0 or idx + 1 == len(todo):
                    dt = time.time() - t0
                    print(
                        f"[{idx+1:3d}/{len(todo)}] gen_toks={gen_toks:,} ({gen_toks/max(dt,1e-6):.1f} t/s eff) "
                        f"last={it['tag']} pred_n={n_pred} tps={rec['pred_tps']}",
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
