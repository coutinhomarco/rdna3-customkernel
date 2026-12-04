#!/usr/bin/env bash
# Launch llama-server for Inkling-2-Mini + DSpark with all RDNA3 Waves 1-9 optimizations.
#
# Usage:
#   MODEL=/path/Inkling-2-Mini-UD-Q3_K_XL.gguf DRAFT=/path/dspark-Inkling-2-Mini-Q8_0.gguf ./run-inkling2-mini.sh [extra llama-server args]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER="${LLAMA_SERVER:-$HERE/../../llama.cpp-rdna3/build-hip/bin/llama-server}"
: "${MODEL:?set MODEL=/path/to/Inkling-2-Mini-UD-Q3_K_XL.gguf}"
: "${DRAFT:?set DRAFT=/path/to/dspark-Inkling-2-Mini-Q8_0.gguf}"
[ -x "$SERVER" ] || { echo "llama-server not found at $SERVER (set LLAMA_SERVER)" >&2; exit 1; }

for so in /usr/lib/libjemalloc.so.2 /usr/lib/x86_64-linux-gnu/libjemalloc.so.2 /usr/lib64/libjemalloc.so.2; do
    [ -f "$so" ] && { export LD_PRELOAD="$so${LD_PRELOAD:+:$LD_PRELOAD}"; break; }
done
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

defaults=(
    GGML_RDNA3_ACT_CACHE=1
    GGML_RDNA3_INKLING2=1
    GGML_RDNA3_RMS_WAVE=1
    GGML_RDNA3_ATTN_FWHT=1
    GGML_RDNA3_SITU_Q8=1
    GGML_RDNA3_DEPTH_MIX_RMS=1
    GGML_RDNA3_POST_FA_FUSE=1
    GGML_RDNA3_BF16_MV=1
    GGML_RDNA3_NVFP4_RPB4=1
)
for kv in "${defaults[@]}"; do
    k="${kv%%=*}"
    [ -n "${!k+x}" ] || export "$kv"
done

exec "$SERVER" -m "$MODEL" --device ROCm0 -ngl all --fit off \
    -c "${CTX:-65536}" -np 1 -b 512 -ub "${UB:-512}" -t 8 -tb 8 -fa on -ctk q5_0 -ctv q4_0 \
    --load-mode none --cache-ram 0 --cache-prompt --ctx-checkpoints 8 --jinja \
    -md "$DRAFT" --spec-type draft-dflash \
    --spec-draft-type-k q5_0 --spec-draft-type-v q4_0 \
    --spec-draft-device ROCm0 --spec-draft-ngl all \
    --spec-draft-n-max "${NMAX:-4}" --spec-draft-n-min 0 --spec-draft-p-min 0 \
    --no-spec-draft-backend-sampling \
    --host 127.0.0.1 --port "${PORT:-8080}" "$@"
