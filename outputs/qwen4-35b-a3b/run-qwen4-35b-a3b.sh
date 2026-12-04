#!/usr/bin/env bash
# Launch llama-server for Qwen4-35B-A3B (qwen4exp) with RDNA3 Waves 1-6 optimizations.
#
# Usage:
#   MODEL=/path/to/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf ./run-qwen4-35b-a3b.sh [extra llama-server args]
#   MTP=1 CTX=32768 MODEL=/path/to/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf ./run-qwen4-35b-a3b.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER="${LLAMA_SERVER:-$HERE/../../llama.cpp-rdna3/build-hip/bin/llama-server}"
: "${MODEL:?set MODEL=/path/to/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf}"
[ -x "$SERVER" ] || { echo "llama-server not found at $SERVER (set LLAMA_SERVER)" >&2; exit 1; }

MTP="${MTP:-0}"
if [ -z "${CTX+x}" ]; then
    if [ "$MTP" = "1" ]; then
        CTX=32768
    else
        CTX=65536
    fi
fi

# Guard 20 GiB RX 7900 XT VRAM: MTP + >32K context can exhaust desktop VRAM.
if [ "$MTP" = "1" ] && [ "$CTX" -gt 32768 ]; then
    echo "Refusing MTP=1 with CTX=$CTX (>32768) on 20 GiB VRAM; use CTX=32768 or MTP=0." >&2
    exit 1
fi

export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_RDNA3_Q8_SMALL_K="${GGML_RDNA3_Q8_SMALL_K:-2}"

extra_args=()
if [ "$MTP" = "1" ]; then
    extra_args+=(--spec-type draft-mtp)
fi

exec "$SERVER" -m "$MODEL" --device ROCm0 -ngl 99 --fit off \
    -c "$CTX" -np 1 -b 512 -ub "${UB:-512}" -t 8 -tb 8 \
    -fa on -ctk q5_0 -ctv q4_0 --lazy-mode auto \
    --host 127.0.0.1 --port "${PORT:-8080}" "${extra_args[@]}" "$@"
