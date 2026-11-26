#!/bin/sh
# Run inside the pinned vLLM ROCm container with the patched GGUF plugin.
set -eu
case "${1:-}" in
    64|65536) window=65536; cache_bytes=3500000000 ;;
    128|131072) window=131072; cache_bytes=3750000000 ;;
    *) echo "Usage: $0 {64|128} [vllm serve flags...]" >&2; exit 2 ;;
esac
shift
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export TOKENIZERS_PARALLELISM=false VLLM_GGUF_COMPACT_SHARDS=1 VLLM_KV_CACHE_LAYOUT=BLHNC
export PYTHONPATH="/lab:/plugin${PYTHONPATH:+:$PYTHONPATH}"
draft_dir=${DRAFT_DIR:-/lab/draft-packed}
spec=$(python -c 'import json, sys; print(json.dumps(dict(method="dflash", model=sys.argv[1], num_speculative_tokens=4, kv_cache_dtype="auto", quantization="gguf", draft_load_config={"load_format":"safetensors"})))' "$draft_dir")
exec vllm serve "${TARGET_GGUF:-/models/Qwen3.8-27B-UD-IQ4_XS.gguf}" \
    --tokenizer /lab/target --hf-config-path /lab/target --config-format hf \
    --language-model-only --served-model-name fast128 --dtype bfloat16 \
    --max-model-len "$window" --max-num-seqs 1 --max-num-batched-tokens 512 \
    --kv-cache-dtype octave_k3v4 --block-size 512 --no-enable-extensible-kv-cache \
    --kv-cache-memory-bytes "$cache_bytes" --speculative-config "$spec" \
    --host 127.0.0.1 --port "${PORT:-18760}" --reasoning-parser qwen3 --enforce-eager "$@"
