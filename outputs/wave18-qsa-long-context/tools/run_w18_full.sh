#!/usr/bin/env bash
set -euo pipefail
BENCH=/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/v2_p0/bench_p0.py
OUT=/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/wave18_impl/wave18_final
DFLASH_Q6=/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K-v2.gguf
mkdir -p "$OUT"

W18_ENV=(
  --env GGML_RDNA3_DFLASH2_VOCAB_TRIM=98304
  --env GGML_RDNA3_FAST_TOPK=1
  --env GGML_RDNA3_FUSE_SWIGLU_Q8=1
  --env GGML_RDNA3_FUSE_DRAFT_Q8=1
  --env GGML_RDNA3_FUSE_DRAFT_TAIL=1
  --env GGML_RDNA3_GDN_MMQ_NORM=1
  --env GGML_RDNA3_GDN_FUSE_CONV_PREP=1
  --env GGML_RDNA3_MOE_FUSE_Q8=1
  --env GGML_RDNA3_FUSE_SHARED_EXPERT=1
  --env GGML_RDNA3_FUSE_HC_PRE_MLP=1
  --env GGML_RDNA3_FUSE_SPARSE_ATTN_PREP=1
  --env GGML_RDNA3_FUSE_INDEXER_TOPK=1
  --env GGML_RDNA3_KV_PAD_STRIDE_FIX=1
  --env GGML_RDNA3_DFLASH2_ATTN_MIX_TAP=1
  --env GGML_RDNA3_BATCH_COPY=1
  --env GGML_RDNA3_MAPPED_H2D=0
  --env GGML_RDNA3_FUSE_DRAFT_CONV_NORM=1
  --env GGML_RDNA3_FUSE_MOE_ROUTER_TOPK=1
  --env GGML_RDNA3_FUSE_MOE_RED_SHGATE=1
  --env GGML_RDNA3_QSA_FILL_TKM_DEFER=1
  --env GGML_RDNA3_FUSE_K_ROPE_FWHT_SET_ROWS=1
  --env GGML_RDNA3_FUSE_V_FWHT64_SET_ROWS=1
  --env GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0=1
  --env GGML_RDNA3_PERSISTENT_KPOOL_META=1
  --env GGML_RDNA3_SPARSE_TOPK_COMPACT=1
  --env GGML_RDNA3_SPARSE_FA_GQA8=1
)

echo "=== 1/3: d=0 (ctx=64K, extended 5 workloads, K=3 Q6_K-v2) ==="
python3 "$BENCH" --label w18_short_k3 --ctx 65536 --depth-tokens 0 --ub 512 \
  --spec-type draft-dflash2 --dflash "$DFLASH_Q6" --n-max 3 --suite extended --n-predict 256 \
  --port 8111 "${W18_ENV[@]}" --out-json "$OUT/w18_short_k3.json" > /dev/null

echo "=== 2/3: 63.3K populated (ctx=64K, core 3 workloads, K=3 Q6_K-v2) ==="
python3 "$BENCH" --label w18_60k_k3 --ctx 65536 --depth-tokens 58000 --ub 512 \
  --spec-type draft-dflash2 --dflash "$DFLASH_Q6" --n-max 3 --suite core --n-predict 256 \
  --port 8111 "${W18_ENV[@]}" --out-json "$OUT/w18_60k_k3.json" > /dev/null

echo "=== 3/3: 120K populated (ctx=128K, core 3 workloads, K=3 Q6_K-v2) ==="
python3 "$BENCH" --label w18_120k_k3 --ctx 131072 --depth-tokens 110000 --ub 512 \
  --spec-type draft-dflash2 --dflash "$DFLASH_Q6" --n-max 3 --suite core --n-predict 256 \
  --port 8111 "${W18_ENV[@]}" --out-json "$OUT/w18_120k_k3.json" > /dev/null

python3 -c "
import json, os
for f in ['w18_short_k3.json', 'w18_60k_k3.json', 'w18_120k_k3.json']:
    d = json.load(open(os.path.join('$OUT', f)))
    r = d['runs']
    parts = ' | '.join(f\"{k}={v['pred_tps']:.2f}(AL={1+v['mean_accepted']:.2f},{v['ms_per_step']:.2f}ms)\" for k, v in r.items())
    cache_n = r['coding']['cache_n']
    print(f\"{d['label']:15s} [cache={cache_n:6d}] core_avg={d['core_avg_tps']:6.2f} all_avg={d['all_avg_tps']:6.2f} pp={d['prefill_tps']:7.1f} vram={d['vram_mib']:.1f} gtt={d['gtt_mib']:.1f} | {parts}\")
"
