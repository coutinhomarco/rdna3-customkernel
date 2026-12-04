# Análise Matemática (0–1 ILP), Empírica e Assintótica do Serving de Qwen4-35B-A3B na RX 7900 XT (`gfx1100`)

**Hardware Alvo:** AMD Radeon RX 7900 XT (`gfx1100`, 84 CUs, Wave32, `20.464 MiB` VRAM, banda nominal `800 GB/s`, teto efetivo medido `756,9 GB/s`), Ryzen 7 5700X, `~31 GiB` RAM, Linux  
**Modelo Alvo:** `Qwen4-35B-A3B-UD-IQ3_S` (`L = 40` camadas de trunk: `30` GDN + `10` QSA com `compress_ratio = 4`, `k_qsa = 2048`; `E = 256` expertos, `k_e = 8` ativos + `1` compartilhado; `d = 2048`, `d_ff = 512`, `hc = 4`, `H = 16`, `H_kv = 2`, `head_dim = 256`, `PLE = 10,99 GiB` em RAM; `blk.40` MTP `464,2 MiB` pulado sob DFlash2)  
**Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` (`L_d = 5`, `d = 2048`, `d_ff = 6144`, `W = 2048`, `block_size = 8`, `selector_rank = 256`, `top_k = 16`, `V = 248.320`; `Q4_K_M = 230 MiB`, `Q8_0 = 412 MiB`)  
**Stack Ativo:** `llama.cpp-rocm` (`wave12-qwen4-opt` @ `6490a1c`), `--lazy-mode off`, `GGML_RDNA3_Q8_SMALL_K=2`, `FUSE_MMVQ_SCALE=1`, `FUSE_SHGATE=1`, `ROCBLAS_TUNE=1`, `QSA_ROWS=1`, `FUSE_MMQ_GLU=1`.  
**Solver Reprodutível:** [`ilp_serving_analysis.py`](file:///home/marco/Projects/rdna3-customkernel/outputs/wave12-qwen4-ple-fusions/ilp_serving_analysis.py) · **Dados Brutos:** [`ilp_data/`](file:///home/marco/Projects/rdna3-customkernel/outputs/wave12-qwen4-ple-fusions/ilp_data)

---

## 1. Medição Completa dos Passos, Métodos, ILP Exato e Fronteira de Pareto

### 1.1 Parametrização do Pipeline e Protocolo de Medição

Cada passo de inferência decompõe-se em:
1. **Prefill (`B = -ub ∈ {128, 256, 512}`):** Lookup PLE em RAM (`0,30%` do tempo com `--lazy-mode off`), 30 camadas GDN (`SSM + Conv4`), 10 camadas QSA (`Indexer` sobre $S/4$ blocos + `FlashAttention` sobre $k_{\text{qsa}} = 2048$), 40 camadas MoE (`mul_mat_q` com WMMA `iu8` e `gate+up+GLU` fundido) + `rocBLAS` tunado (44 shapes).
2. **Draft Especulativo (`n ≤ 7`):**
   - `MTP2`: carrega `blk.40` (`464,2 MiB`) + KV cache próprio de comprimento $S$; executa $n$ passos autorregressivos com atenção $O(S)$.
   - `DFlash2`: pula `blk.40` (`mparams.load_mtp = false`), extrai 5 estados intermediários (`camadas [19, 23, 27, 31, 35]` via `hc_stream_mean`) e executa 1 passe paralelo de 5 camadas sobre janela deslizante fixa $W = 2048$ (`10,0 MiB` KV) + seletor low-rank (`r = 256, top_k = 16`).
3. **Verificação no Modelo Alvo (`B = n + 1`):** 1 forward do trunk verificando $n$ tokens em paralelo + gerando 1 token bônus (rendimento esperado $1 + \mathbb{E}[A(n)]$ tokens/passo).

**Protocolo reprodutível:** `llama-server` com `--temp 0 --seed 42 --cache-prompt --lazy-mode off`, pré-populando `~57,5K` tokens (`64K`) e `~121K` tokens (`128K`), seguido de 3 workloads distintos (`256` tokens cada): **Coding** (extensão de classe Python presente no contexto), **Reasoning** (prova matemática de primos $4k+3$ vs $4k+1$) e **Tool-Call** (array JSON estruturado com 6 chamadas de ferramenta). Leitura de VRAM e GTT direto de `/sys/class/drm/card*/device/mem_info_*_used` (restrição dura: `GTT ≤ 240 MiB` = zero spill).

### 1.2 Curva Empírica de Custo de Verificação $t_{\text{verify}}(B = n + 1)$ (`llama-bench -p 1..8 -n 0 -r 3`)

| Batch $B$ (`n`) | $S = 0$ (ms) | $S = 58.150$ (ms) | $\Delta_{58\text{K}}$ | $S = 121.150$ (ms) | $\Delta_{121\text{K}}$ |
|---|---:|---:|---:|---:|---:|
| `B=1` (`n=0`) | `16,13` | `23,98` | — | `26,76` | — |
| `B=2` (`n=1`) | `15,40` | `25,19` | `+1,21 ms` | `30,31` | `+3,55 ms` |
| `B=3` (`n=2`) | `16,99` | `27,01` | `+1,82 ms` | `33,90` | `+3,59 ms` |
| **`B=4` (`n=3`)** | `20,20` | **`27,04`** | **`+0,03 ms`** | **`34,52`** | **`+0,62 ms`** |
| **`B=5` (`n=4`)** | `22,54` | **`33,10`** | **`+6,06 ms` (+22,4%!)** | **`40,07`** | **`+5,55 ms` (+16,1%!)** |
| `B=6` (`n=5`) | `21,76` | `32,40` | `-0,70 ms` | `40,04` | `-0,03 ms` |
| `B=7` (`n=6`) | `25,67` | `35,40` | `+3,00 ms` | `43,51` | `+3,47 ms` |
| `B=8` (`n=7`) | `24,04` | `35,13` | `-0,27 ms` | `43,49` | `-0,02 ms` |

> [!IMPORTANT]
> **$t_{\text{verify}}(B)$ não é linear em $B$ — é uma função degrau por partes com um abismo de `+5,55 a +6,06 ms` entre $B=4$ (`n=3`) e $B=5$ (`n=4`).** Dentro do platô $B \le 4$, o 3º token de draft (`B=4`) custa apenas `+0,03 ms` em 58K. Ao cruzar $B=4 \to 5$, `QSA_ROWS` (`NQ ≤ 4`) e `FUSE_MMVQ_SCALE` (`ncols ≤ 4`) caem para kernels não fundidos e `MMVQ` troca de tier de batch.

### 1.3 Matriz Empírica Completa do Espaço Viável $\mathcal{F}$

#### Populado 64K (`~57,5K` tokens, `-ub 512`, `|F| = 14 / 14`, zero GTT spill: `163,7–165,7 MiB`)

| Configuração | VRAM (MiB) | Livre (MiB) | Prefill (t/s) | Coding (t/s, $\mathbb{E}[A]$) | Reasoning (t/s, $\mathbb{E}[A]$) | Tool-Call (t/s, $\mathbb{E}[A]$) | Média Decode |
|---|---:|---:|---:|---|---|---|---:|
| `Plain (n=0)` | `18.620,5` | `1.843,5` | **`3.092,6`** | `77,45` (`0,00`) | `76,56` (`0,00`) | `76,91` (`0,00`) | `76,97` |
| `MTP2 nmax=2` | `19.515,8` | `948,2` | `2.576,9` | `95,67` (`1,31`) | `97,30` (`1,33`) | **`106,02`** (`1,56`) | `99,66` |
| `DF2-Q4 nmax=2` | `19.207,7` | `1.256,3` | `2.886,0` | `88,36` (`1,03`) | `94,84` (`1,17`) | `84,30` (`0,94`) | `89,17` |
| `DF2-Q4 nmax=3` | `19.207,7` | `1.256,3` | `2.867,5` | `103,56` (`1,39`) | `105,81` (`1,42`) | `98,17` (`1,25`) | `102,51` |
| `DF2-Q4 nmax=4` | `19.209,9` | `1.254,1` | `2.910,0` | `84,34` (`1,37`) | `90,22` (`1,51`) | `78,34` (`1,23`) | `84,30` |
| `DF2-Q4 nmax=5` | `19.211,9` | `1.252,1` | `2.901,5` | `89,03` (`1,46`) | `92,88` (`1,53`) | `80,34` (`1,23`) | `87,42` |
| `DF2-Q4 nmax=7` | `19.215,8` | `1.248,2` | `2.899,1` | `85,69` (`1,67`) | `89,71` (`1,72`) | `77,33` (`1,37`) | `84,24` |
| **`DF2-Q8 nmax=3`** | **`19.437,5`** | **`1.026,5`** | `2.901,7` | **`106,54`** (`1,46`) | **`110,81`** (`1,53`) | `99,04` (`1,26`) | **`105,46`** |
| `ngram+DF2-Q4 nmax=3` | `19.207,8` | `1.256,2` | `2.903,7` | `103,48` (`1,39`) | `106,03` (`1,42`) | `97,83` (`1,25`) | `102,45` |
| `DF2-Q4 n7 pmin=0.35` | `19.215,9` | `1.248,1` | `2.900,6` | `71,75` (`1,19`/`n=3,98`) | `82,91` (`1,59`) | `71,38` (`1,23`) | `75,35` |
| `DF2-Q4 n7 pmin=0.50` | `19.216,1` | `1.247,9` | `2.850,1` | `83,15` (`1,37`/`n=2,73`) | `79,94` (`1,19`) | `76,69` (`1,15`) | `79,93` |
| `DF2-Q4 n7 pmin=0.65` | `19.216,4` | `1.247,6` | `2.903,9` | `78,30` (`1,02`/`n=1,48`) | `78,58` (`0,95`) | `72,68` (`0,93`) | `76,52` |
| `DF2-Q4 n7 pmin=0.75` | `19.216,5` | `1.247,5` | `2.912,3` | `74,86` (`0,80`/`n=1,11`) | `77,36` (`0,91`) | `70,56` (`0,77`) | `74,26` |
| `DF2-Q4 n7 pmin=0.85` | `19.216,4` | `1.247,6` | `2.899,8` | `72,17` (`0,67`/`n=0,77`) | `71,42` (`0,65`) | `68,18` (`0,63`) | `70,59` |

#### Populado 128K (`~121K` tokens, zero GTT spill: `163,7–174,8 MiB`)

| Configuração | `-ub` | VRAM (MiB) | Livre (MiB) | Prefill (t/s) | Coding (t/s, $\mathbb{E}[A]$) | Reasoning (t/s, $\mathbb{E}[A]$) | Tool-Call (t/s, $\mathbb{E}[A]$) | Média Decode |
|---|---:|---:|---:|---:|---|---|---|---:|
| `Plain (n=0)` | `512` | `19.387,1` | `1.076,9` | **`2.899,6`** | `73,56` (`0,00`) | `73,38` (`0,00`) | `73,45` (`0,00`) | `73,46` |
| `MTP2 nmax=2 q5/q4` | `256` | `20.056,6` | `407,4` | `1.983,9` | **`90,19`** (`1,33`) | `94,01` (`1,42`) | **`91,09`** (`1,35`) | `91,76` |
| `DF2-Q4 nmax=3` | `512` | `19.792,0` | `672,0` | `2.710,8` | `85,80` (`1,15`) | `104,94` (`1,56`) | `81,28` (`0,98`) | `90,67` |
| `ngram+DF2-Q4 n3` | `512` | `19.784,9` | `679,1` | **`2.710,8`** | `87,77` (`1,15`) | `105,08` (`1,56`) | `82,03` (`0,98`) | `91,63` |
| `DF2-Q8 nmax=3` | `256` | `19.863,8` | `600,2` | `2.208,0` | `86,47` (`1,12`) | `100,74` (`1,44`) | `84,24` (`1,03`) | `90,48` |
| **`DF2-Q8 nmax=3`** | **`512`** | `19.976,1` | `487,9` | `2.707,9` | `90,12` (`1,21`) | **`110,65`** (`1,70`) | `80,73` (`0,95`) | **`93,83`** |
| `DF2-Q4 n7 pmin=0.50` | `512` | `19.792,9` | `671,1` | `2.708,9` | `72,43` (`1,10`/`n=2,14`) | `83,59` (`1,49`) | `72,80` (`1,19`) | `76,27` |

### 1.4 Solução Exata do 0–1 ILP e Fronteira de Pareto 3D

- **64K — Ótimo Global em TODOS os 5 perfis** (Balanced, Coding-heavy, Reasoning-heavy, Tool-Call/Agentic, Prefill-heavy): **`DF2-Q8 nmax=3`** (`105,46 t/s` média decode, `2.901,7 t/s` prefill, **`1.026,5 MiB` VRAM livre** — `78,3 MiB` a menos que `MTP2`).
  - **Fronteira de Pareto 3D (64K):** `DF2-Q8 nmax=3` (máximo decode), `ngram+DF2-Q4 nmax=3` / `DF2-Q4 nmax=3` (`+230 MiB` VRAM livre), `Plain` (máximo prefill `3.092,6 t/s` e `1.843,5 MiB` livres). `MTP2` é **estritamente dominado** no espaço 3D em 64K.
- **128K — Ótimos do 0–1 ILP:**
  - Balanced, Coding, Reasoning e Tool-Call (com peso de prefill `0,02`): **`DF2-Q8 nmax=3 ub512`** (`93,83 t/s` média, `2.707,9 t/s` prefill, `487,9 MiB` livre).
  - Prefill-heavy (`wp = 0,10`): `Plain ub512` (`2.899,6 t/s` prefill, `1.076,9 MiB` livre).
  - **Fronteira de Pareto 3D (128K):** `DF2-Q8 nmax=3 ub512` (máximo decode `93,83 t/s`), `ngram+DF2-Q4 n3 ub512` (`91,63 t/s`, `2.710,8 t/s` prefill, **`679,1 MiB` livres** — melhor equilíbrio segurança/margem VRAM), `Plain ub512` (`1.076,9 MiB` livres).

---

## 2. Análise de Sensibilidade, Gargalos Ativos e Preços-Sombra

### 2.1 Restrições Ativas no Vértice Ótimo
1. **Degrau de Verificação $B = 4 \to 5$ (Restrição Ativa #1 em Decode):** Trava $n^* = 3$ (`B = 4`). O salto de `+6,06 ms` (58K) / `+5,54 ms` (121K) destrói o ganho de aceitação adicional de $n=4..7$.
2. **Invalidação de HIP Graph em $B$ variável (Restrição Oculta Descoberta):** Alterar $B = n_t + 1$ passo a passo invalida a captura de grafo único, adicionando `~5–6 ms/passo` de overhead de lançamento eager.
3. **Largura de Banda VRAM (`756,9 GB/s`):** `MatVecQ` consome `32,8%` do decode e `MMQ` `40,4%` do prefill; em decode, a intensidade aritmética é $I \approx 4{,}65 \cdot B \ll 272{,}2\text{ FLOPs/B}$ (ridge INT8).
4. **Degraus de VGPR na RDNA3 (`96 / 128 / 192 / 256` VGPRs):** `Q8_0` MMQ atinge `246 VGPRs` (`occupancy=1`, por isso roteado a `rocBLAS` quando `B > 64`), e `mmq-few` sofre spills acima de 16 colunas.
5. **Orçamento de VRAM em 128K (`20.464 MiB`):** Folga cai para `487,9 MiB` (`DF2-Q8 ub512`) ou `679,1 MiB` (`DF2-Q4 ub512`). Em 64K a restrição de VRAM tem folga confortável (`1.026,5 MiB` com `DF2-Q8`).

### 2.2 Preços-Sombra (Valores Marginais Exatos)

Da identidade $T = \frac{1000\cdot(1 + \mathbb{E}[A])}{t_{\text{step}}}$:

| Perturbação Marginal | Em 64K (`DF2-Q4 n3`: `102,51 t/s`, $t_{\text{step}}=22,85\text{ ms}$) | Em 128K (`DF2-Q4 n3 ub512`: `90,67 t/s`, $t_{\text{step}}=24,53\text{ ms}$) |
|---|---|---|
| **$\Delta \mathbb{E}[A] = +0{,}1$ tok/passo** | **`+4,38 t/s` (`+4,27%`)** | **`+4,08 t/s` (`+4,50%`)** |
| **$\Delta t_{\text{step}} = -1{,}0\text{ ms}$** | **`+4,71 t/s` (`+4,60%`)** | **`+3,87 t/s` (`+4,26%`)** |
| **$\Delta \text{VRAM} = +100\text{ MiB}$ (em 128K)** | `~0 t/s` (folga > 1 GiB) | **`+445 t/s` prefill** ao cruzar `-ub 256 -> 512` (`+499,9 t/s` por `112,3 MiB` em `DF2-Q8`) |

---

## 3. Investigação de Novas Otimizações Matemáticas sobre o Espaço de Soluções

### 3.1 Controle Ótimo Adaptativo de $n_t$ (Programação Dinâmica / Optimal Stopping)

- **(a) Formulação Matemática (incluindo o termo real de HIP Graph):**
  Seja $p_i = \mathbb{P}(\text{token } i \text{ aceito} \mid \text{prefixo } 1..i-1)$ estimado pela confiança softmax do seletor DFlash2. O número esperado de tokens aceitos ao verificar um prefixo de tamanho $n_t \in \{0..7\}$ é $\mathbb{E}[A(n_t)] = \sum_{k=1}^{n_t} \prod_{j=1}^k p_j$. O problema real por passo inclui a penalidade de recaptura de HIP Graph $\gamma \approx 5\text{–}6\text{ ms}$:
  $$n_t^* = \arg\max_{n \in \{0..n_{\max}\}} \frac{1 + \sum_{k=1}^{n} \prod_{j=1}^k p_j}{t_{\text{draft}}(n_{\max}) + t_{\text{verify}}(n) + \gamma \cdot \mathbb{I}[n \neq n_{t-1}]}$$
- **(b) Teto Teórico (Roofline/Amdahl):** Com grafo único ($\gamma \approx 5{,}5\text{ ms}$), $\gamma$ domina qualquer ganho marginal $\Rightarrow$ ótimo estacionário é **constante** ($n_t \equiv 3$). **Eliminando $\gamma \to 0$** (cache multi-grafo por $B \in \{1..8\}$) **e** removendo o degrau `B=4 -> 5`, o teto teórico sobe de `105 t/s` para **`~120–128 t/s`** (`+14–21%`, aproveitando `E[A]=1,67–1,72` em $n=7$ sem pagar `B=8` nos passos difíceis).
- **(c) Riscos:** Zero risco de paridade (verificação exata no modelo alvo); risco de VRAM se mantiver 8 grafos simultâneos (apenas metadados de comando na GPU, `<20 MiB`).
- **(d) Validação Empírica Executada:** O sweep `--spec-draft-n-max 7 --spec-draft-p-min ∈ {0.35..0.85}` **refutou** o controle adaptativo com captura de grafo único: `pmin=0.50` teve `eff_n = 2,73` e `E[A] = 1,37` (praticamente idêntico a `nmax=3` fixo!), mas caiu de `103,56` para **`83,15 t/s` (`-19,7%`)**, comprovando empiricamente o termo $\gamma \approx 5{,}5\text{ ms}$. **Próximo experimento mínimo:** implementar pool de grafos indexado por `n_tokens ∈ {1..8}` em `ggml-cuda.cu` + estender `QSA_ROWS`/`FUSE_MMVQ_SCALE` para `B ≤ 8`.

### 3.2 Alocação Ótima de Precisão (Mochila / Knapsack 0–1 sob `20.464 MiB`)

- **(a) Formulação Matemática:**
  Dado orçamento disponível $C_{\text{rem}}(S) = 20\,464 - M_{\text{base}}(S) - M_{\text{margem}}$ e conjunto de upgrades discretos $j \in \mathcal{J}$ com custo $m_j$ (MiB) e utilidade $u_j$:
  $$\max_{a_j \in \{0,1\}} \sum_{j \in \mathcal{J}} u_j a_j \quad \text{s.a.} \quad \sum_{j \in \mathcal{J}} m_j a_j \le C_{\text{rem}}(S)$$
- **(b) Solução Medida (Eficiência por `100 MiB`):**
  1. `128K -ub 512 vs 256 (DF2-Q8)`: `+112,3 MiB` $\to$ `+499,9 t/s` prefill e `+3,35 t/s` decode (**maior ROI marginal: `+11,89 / 100 MiB`**).
  2. `DF2-Q4_K_M n3 vs Plain`: `+587,2 MiB` (64K) / `+404,9 MiB` (128K) $\to$ `+25,54` / `+17,21 t/s` (**`+4,35` / `+4,25 / 100 MiB`**).
  3. **`DF2-Q8_0 upgrade vs Q4_K_M`:** `+229,8 MiB` (64K) / `+184,1 MiB` (128K) $\to$ **`+2,95 t/s` (64K)** e **`+3,16 t/s` (128K)** (**`+1,28` a `+1,72 / 100 MiB`**) — **entra na solução ótima em 64K** (`1.026 MiB` livres!).
  4. `Target KV K=q8_0, V=q8_0`: `+640 MiB` (64K) / `+1.280 MiB` (128K, inviável) $\to$ `~0 t/s` ganho de velocidade (`+0,08 / 100 MiB`).
- **(c) Riscos:** Em 128K, combinar `DF2-Q8` + `-ub 512` + `--vision-gpu` excederia o teto; manter `DF2-Q4_K_M` como seguro para `128K` / `--vision-gpu` e **`DF2-Q8_0` como padrão para `64K`**.
- **(d) Validação:** Já validado na matriz 64K/128K acima — gera ganho imediato de `+3 a +5 t/s` em 64K apenas trocando o drafter padrão no launcher 64K para `Q8_0`.

### 3.3 Particionamento e Fusão Ótima do Grafo de Kernels (ILP de Fusão com Degraus de VGPR)

- **(a) Formulação Matemática:**
  Para o DAG de operadores $G = (V_{\text{op}}, E_{\text{op}})$ e variáveis de fusão $e_{uv} \in \{0,1\}$ (fundir arco $(u,v)$ em um único kernel $c$):
  $$\max \sum_{(u,v)\in E_{\text{op}}} \left(\frac{\text{Bytes}_{uv}}{BW} + t_{\text{launch}}\right) e_{uv} - \sum_{c} \Phi_{\text{occ}}\!\left(\text{VGPR}(c)\right)$$
  sujeito à função degrau de ocupação RDNA3 $\text{occ}(g) = \lfloor 1536 / (32 \cdot \lceil g/8 \rceil \cdot 8) \rfloor$ (degraus em $g \in \{96, 128, 192, 256\}$) e limite de LDS (`64 KiB/WGP`).
- **(b) Teto Teórico Restante (pós-Wave 12 + `MMQ_GLU`):**
  No perfil fresco `tg64`, `MatVecQ` (`32,8%`) já opera próximo ao teto de banda. A cauda fundível restante soma **`14,1%`** (`quantize_q8_1` `4,3%` + `op_add` `3,7%` + `dsv4_hc_pre/post` `6,1%`). Pela Lei de Amdahl, fundir 40–50% dessa cauda sem cruzar degrau de VGPR tem teto de **`+3% a +5%` em decode** (`~+3–5 t/s`). Em prefill, o maior candidato isolado restante é `Q5_K` `J=128` (`11,7%` do `pp2048`), cujo teto por re-tuning de tile/ocupação é `~+2–3%`.
- **(c) Riscos:** Cruzar `128 -> 192` ou `192 -> 256` VGPRs derruba ocupação em 33–50% e regride performance (como observado em `Q8_0` MMQ `246 VGPRs` e `mmq-few` 32 cols).
- **(d) Experimento Mínimo:** Estender `QSA_ROWS` (`NQ=1..8`) + `FUSE_MMVQ_SCALE` (`ncols=1..8`) primeiro (ataca o degrau de `+6,06 ms` em `B=4->5`!) antes de micro-fusões de `op_add`.

### 3.4 Otimização Estocástica / Robusta (`CVaR` sob Incerteza de Workload)

- **(a) Formulação Matemática:**
  Com cenários equiprováveis $\omega \in \Omega = \{\text{coding}, \text{reasoning}, \text{tool\_call}\}$ e nível $\alpha = 1/3$ (pior cenário):
  $$\max_{x \in \mathcal{F}} \; (1 - \lambda)\,\mathbb{E}_\omega[T(x,\omega)] + \lambda\,\text{CVaR}_{1/3}(T(x,\omega))$$
- **(b) Resultado Empírico:**
  - **Em 64K:** **`DF2-Q8 nmax=3`** domina **simultaneamente** a média (`105,46 ± 4,87 t/s`) e o pior caso **`CVaR_33 = 99,04 t/s`** (acima de `DF2-Q4` `98,17` e `MTP2` `95,67`). **Não há conflito entre ótimo médio e ótimo robusto em 64K.**
  - **Em 128K:** Há trade-off genuíno:
    - $\lambda = 0$ (máxima média): `DF2-Q8 nmax=3 ub512` (`93,83 ± 12,49 t/s`, `pp = 2.707,9 t/s`, `CVaR_33 = 80,73`).
    - $\lambda = 1$ (máximo piso puro em decode): `MTP2 nmax=2 ub256` (`91,76 ± 1,63 t/s`, `CVaR_33 = 90,19`), porém perdendo `-724 t/s` de prefill (`-26,7%`).
    - Compromisso equilibrado com alta margem VRAM: `ngram+DF2-Q4 n3 ub512` (`91,63 t/s` média, `2.710,8 t/s` prefill, `CVaR_33 = 82,03`, `679,1 MiB` livres).
- **(c) Riscos & (d) Experimento:** A queda de `E[A]` do DFlash2 em JSON 128K (`0,95` vs `1,35` do MTP2) sugere que o seletor de janela `W=2048` perde contexto de schema distante quando o JSON referencia definições antigas; `ngram-mod,draft-dflash2` já recuperou `+0,75 a +1,97 t/s` em 128K sem custo de VRAM.

---

## 4. Análise Assintótica Geral e Decomposição Modular

### 4.1 Tabela Assintótica Completa por Componente

Parâmetros exatos do `Qwen4-35B-A3B`: $L=40$ ($L_{\text{gdn}}=30$, $L_{\text{qsa}}=10$), $d=2048$, $d_{\text{ff}}=512$, $E=256$, $k_e=8$, $H=16$, $H_{\text{kv}}=2$, $d_h=256$, $H_{\text{idx}}=4$, $d_{\text{idx}}=128$, $c_{\text{qsa}}=4$, $k_{\text{qsa}}=2048$, $W=2048$, $L_d=5$, $r=256$, $V=248.320$, $BW=756{,}9\text{ GB/s}$, $P_{\text{int8}}\approx 206\text{ TOPS}$, $P_{\text{fp16}}\approx 103\text{ TFLOPS}$.

| Módulo | Regime | FLOPs $\Theta(\cdot)$ | IO VRAM / PCIe $\Theta(\cdot)$ | Espaço VRAM / RAM | Intensidade $I$ & Regime Dominante |
|---|---|---|---|---|---|
| **(i) QSA Indexer** (`10L`) | Prefill ($B$) / Decode ($B=n+1$) | $\Theta\!\left(L_{\text{qsa}} B \frac{S}{c_{\text{qsa}}} H_{\text{idx}} d_{\text{idx}}\right)$ | $\Theta\!\left(L_{\text{qsa}} \frac{S}{c_{\text{qsa}}} d_{\text{idx}}\right)$ (`640 B/tok`) | VRAM: $\Theta(L_{\text{qsa}} \frac{S}{c_{\text{qsa}}} d_{\text{idx}})$ (`80 MiB @ 128K`) | $I \propto B \cdot H_{\text{idx}} \implies$ **Bandwidth-bound** em decode ($B \le 4$); **Compute** em prefill ($B=512$) |
| **(ii) FlashAttention QSA** (`10L`) | Prefill / Decode ($S \ge k_{\text{qsa}}$) | $\Theta\!\left(L_{\text{qsa}} B \cdot k_{\text{qsa}} H d_h\right)$ | $\Theta\!\left(L_{\text{qsa}} k_{\text{qsa}} H_{\text{kv}} d_h\right)$ ($O(1)$ em $S$ p/ $S \ge 2048$!) | VRAM: $\Theta(L_{\text{qsa}} S H_{\text{kv}} d_h)$ (`800 MiB @ 128K` `q5_0/q4_0`) | $I \propto B \frac{H}{H_{\text{kv}}} = 8B \implies$ **Bandwidth** em decode; **Compute** em prefill |
| **(iii) GDN / SSM / Conv** (`30L`) | Prefill / Decode | $\Theta\!\left(L_{\text{gdn}} B (d \cdot d_{\text{in}} + g d_s^2)\right)$ | $\Theta\!\left(L_{\text{gdn}} (d \cdot d_{\text{in}}\cdot b_w + g d_s^2)\right)$ | VRAM: $\Theta(L_{\text{gdn}} g d_s^2)$ ($O(1)$ em $S$!) | **Bandwidth** em decode; **Compute (rocBLAS/MMQ)** em prefill |
| **(iv) MoE MMQ/MatVecQ + TopK** (`40L`) | Decode ($B=n+1$) / Prefill ($B=512$) | $\Theta\!\left(L B (k_e+1) d d_{\text{ff}}\right)$ | Decode: $\Theta\!\left(L \min(E, B k_e) d d_{\text{ff}} b_w\right)$; Prefill: $\Theta(L E d d_{\text{ff}} b_w)$ | VRAM: $\Theta(L E d d_{\text{ff}} b_w)$ (`~14 GiB` fixos) | $B_{\text{eff}} = \frac{B k_e}{E} = \frac{B}{32}$: `16 tok/exp` em `-ub 512` $\implies$ **Bandwidth/Tile-bound** em decode E prefill! |
| **(v) HC (`hc=4`) / RMSNorm / Elem** | Prefill / Decode | $\Theta(L B \cdot hc \cdot d)$ | $\Theta(L B \cdot hc \cdot d)$ | VRAM: $\Theta(B \cdot hc \cdot d)$ (scratch) | $I = O(1) \implies$ **Bandwidth + Launch-latency bound** (`~28%` do decode!) |
| **(vi) PLE em RAM do Host** | Prefill / Decode | $\Theta(B \cdot d_{\text{ple}})$ | PCIe: $\Theta(B \cdot d_{\text{ple}})$ (`<0,3%` c/ `--lazy-mode off`) | RAM: $\Theta(V_{\text{ple}} d_{\text{ple}} b_w)$ (`10,99 GiB` `IQ4_NL`) | **Latência oculta** com `--lazy-mode off` (`19,3 us/tok` decode) |
| **(vii-a) Drafter MTP2** (`blk.40`) | Draft ($n=2$) + KV | $\Theta(n (k_e d d_{\text{ff}} + S H d_h))$ | $\Theta(n (M_{\text{blk40}}^{\text{act}} + S H_{\text{kv}} d_h))$ (**$O(S)$!**) | VRAM: `464,2 MiB` + $\Theta(S H_{\text{kv}} d_h)$ (**$O(S)$**) | **Bandwidth + Capacity-bound** crescente com $S$ |
| **(vii-b) Drafter DFlash2** (`5L`) | Draft paralelo ($n+1$) | $\Theta(L_d n (d d_{\text{ff},d} + W H d_{h,d}) + n V r)$ | $\Theta(M_{\text{df2}} + L_d W H_{\text{kv}} d_{h,d})$ (**$O(1)$ em $S$!**) | VRAM: `230–412 MiB` + `10 MiB` KV (**$O(1)$ em $S$!**) | **Bandwidth-bound constante em $S$** |
| **(viii) Solver 0–1 ILP / PD** | Offline / Online | ILP: $O(\|\mathcal{F}\|)$; PD $n_t$: $O(n_{\max} \cdot k_{\text{sel}}) = O(112)$ | CPU L1 cache ($<1\text{ KiB}$) | $O(\|\mathcal{F}\|)$ / $O(n_{\max})$ | **Zero overhead** (`< 1 us` online no seletor CPU) |

### 4.2 Pontos de Cruzamento Assintóticos (Crossover Thresholds)

1. **DFlash2 ($O(W) = O(1)$ em $S$) vs MTP2 ($O(S)$):**
   - **VRAM:** Como `blk.40` (`464,2 MiB`) é pulado sob DFlash2, **`S* = 0`** — DFlash2 (`240 MiB` Q4 / `422 MiB` Q8) já usa menos VRAM que MTP2 desde o token zero, economizando `308 MiB` em 64K e `460 MiB` em 128K.
   - **Velocidade:** Em $S=0$, MTP2 empata/vence ligeiramente em coding (`117,9 vs 112,7 t/s`); acima de **$S^* \approx 10\text{K–20K}$ tokens**, o termo $O(S)$ de atenção e prefill do MTP2 faz DFlash2 vencer em prefill (`+12–36%`), coding (`+11%`) e reasoning (`+14–18%`).
2. **`MatVecQ` vs `MMQ` (WMMA `iu8`) vs `rocBLAS` (FP16):**
   - **Ridge Points da RX 7900 XT (`756,9 GB/s`):** FP16 WMMA = **`136,1 FLOPs/B`**; INT8 WMMA = **`272,2 FLOPs/B`**.
   - **Denso `Q8_0` $\to$ `rocBLAS`:** $I_{\text{Q8}}(B) \approx 2B \ge 136{,}1 \implies B^* \approx 68$ (confirmando exatamente o limiar empírico da Wave 11 `ne11 > 64`!).
   - **MoE `IQ3_S` (`3,44 bpw = 0,43 B/peso`):** $I(B_{\text{eff}}) \approx 4{,}65 B_{\text{eff}} \ge 272{,}2 \implies B_{\text{eff}}^* \approx 58{,}5\text{ tok/experto}$. Como $B_{\text{eff}} = B \cdot \frac{8}{256} = \frac{B}{32}$, mesmo em `-ub 512` temos apenas **`B_eff = 16 tok/experto`** — provando analiticamente por que o MoE de prefill continua bandwidth/tile-bound e por que `GGML_RDNA3_FUSE_MMQ_GLU=1` deu ganho limpo de `+2%` em todos os `-ub`!
3. **Custo Marginal de Verificação vs Aceitação ($\Delta t_{\text{verify}}(n)$ vs $\Delta \mathbb{E}[A(n)]$):**
   - Condição de ótimo marginal: $\frac{\Delta \mathbb{E}[A(n)]}{1 + \mathbb{E}[A(n-1)]} > \frac{\Delta t_{\text{verify}}(n)}{t_{\text{step}}(n-1)}$.
   - De $n=2 \to 3$ (`B=3 -> 4`): $\Delta t_{\text{verify}} = +0{,}03\text{ ms}$ (`+0,1%`) vs $\Delta \mathbb{E}[A] = +0{,}36$ (`+17,7%`) $\implies$ **sempre lucrativo**.
   - De $n=3 \to 4$ (`B=4 -> 5`): $\Delta t_{\text{verify}} = +6{,}06\text{ ms}$ (`+22,4%`) vs $\Delta \mathbb{E}[A] \le +0{,}09$ (`+3,8%`) $\implies$ **inviável**, cravando **$n^* = 3$**.
4. **Termo $O(S)$ vs Termo $O(1)$ em $S$ (Profundidade de Domínio do Contexto):**
   - Inclinação empírica medida em decode (`tg64`: `11,58 ms @ d=0` $\to$ `13,87 ms @ d=121.150`): **`+1,89 ms / 100K tokens`**.
   - O termo $O(S)$ (Indexer + gather/overhead de KV) só iguala o termo $O(1)$ (pesos ativos do trunk = `11,58 ms`) em **$S^* \approx 613\text{K}$ tokens**! Entre `64K` e `128K`, o decode ainda é **`83–89%` dominado pelo termo $O(1)$ em $S$**.

---

### 4.3 Decomposição em 4 Subproblemas Fracamente Acoplados e Ordem Ótima de Ataque

| Ordem | Subproblema (Invariante de Escala) | Gargalo Dominante em 64K–128K | Acoplamentos a Preservar | Próximo Alvo de Maior ROI |
|---:|---|---|---|---|
| **1** | **Subproblema $O(n)$ — Especulativo + Verificação** | Degrau `+6 ms` em `B=4->5` + recaptura de HIP Graph em `n_t` variável | Paridade exata (`--temp 0`), VRAM drafter $\le 450\text{ MiB}$ | **(a)** Usar **`DF2-Q8_0 nmax=3`** em 64K (`+3–5 t/s` imediato); **(b)** Estender `QSA_ROWS`/`FUSE_MMVQ_SCALE` para `B ≤ 8` + pool multi-grafo por `B` para destravar `n_t` adaptativo (`+14–21%` teto) |
| **2** | **Subproblema $O(B)$ — Prefill MoE / GEMM (`MMQ` + `rocBLAS`)** | `MMQ` `40,4%` (especialmente `Q5_K` `J=128` `11,7%` + MoE `B_eff=16`) | Degraus VGPR RDNA3 (`≤128` / `≤192`), paridade exata | Tuning de tile `Q5_K` `J=128` em `mmq-config-rdna3.cuh` e manter `-ub 512` em 128K (`+22%` prefill) |
| **3** | **Subproblema $O(1)$ em $S$ — Decode Trunk (`MatVecQ` + Cauda HC/Norm)** | `MatVecQ` (`32,8%`, perto do teto `756,9 GB/s`) + cauda (`14,1%`) | Zero regressão de VGPR/ocupação | Fusões cirúrgicas na cauda (`dsv4_hc_pre/post`, `quantize_q8_1`, `op_add`) — teto `~3–5%` |
| **4** | **Subproblema $O(S)$ — Indexer + KV Cache (`S = 64K..128K`)** | Apenas `11–17%` do tempo em `64K–128K`, mas crítico em **capacidade VRAM** (`880 MiB` em 128K) | Precisão `K=q5_0, V=q4_0` e zero spill GTT | `Native Indexed QSA` (`-96/-192 MiB` VRAM) para acomodar `DF2-Q8` + `--vision-gpu` + `-ub 512` juntos em 128K |
