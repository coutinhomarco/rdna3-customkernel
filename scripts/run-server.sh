#!/usr/bin/env bash
# Launch llama-server for Qwen3.8-27B with the Waves 1-10 RDNA3 kernel set enabled.
# For Qwen4-35B-A3B (Waves 11-19 flagship), use scripts/run-qwen4.sh instead.
#
# Usage:
#   MODEL=/path/target.gguf DRAFT=/path/draft.gguf scripts/run-server.sh [64k|128k] [extra llama-server args]
#
# Environment:
#   LLAMA_SERVER   path to the patched llama-server   (default: ./llama.cpp-qwen38/build-hip/bin/llama-server)
#   MODEL, DRAFT   target model and DFlash2 draft GGUFs (required)
#   EXACT=1        strict 0-ULP mode (ATTN_V7=1, GDN_SCAN=0). Default: 0 (fastest, tiny FP32 rounding differences)
#   NMAX           draft tokens per cycle (default 4; see docs/RDNA3_LESSONS.md before changing)
#   PORT           default 8080
set -euo pipefail

CTX_NAME="${1:-64k}"
case "$CTX_NAME" in
    64k|64K)   CTX=65536;  UB=512; shift ;;
    128k|128K) CTX=131072; UB=256; shift ;;
    *) CTX=65536; UB=512 ;;
esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER="${LLAMA_SERVER:-$HERE/llama.cpp-qwen38/build-hip/bin/llama-server}"
: "${MODEL:?set MODEL=/path/to/target.gguf}"
: "${DRAFT:?set DRAFT=/path/to/dflash2-draft.gguf}"
[ -x "$SERVER" ] || { echo "llama-server not found at $SERVER (run scripts/build.sh or set LLAMA_SERVER)" >&2; exit 1; }

# ROCm's queue creation needs 32-byte aligned allocations on some distros; jemalloc provides them.
for so in /usr/lib/libjemalloc.so.2 /usr/lib/x86_64-linux-gnu/libjemalloc.so.2 /usr/lib64/libjemalloc.so.2; do
    [ -f "$so" ] && { export LD_PRELOAD="$so${LD_PRELOAD:+:$LD_PRELOAD}"; break; }
done
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# --- RDNA3 kernel switches (all opt-in; see docs/ENV_FLAGS.md) ---
defaults=(
  GGML_RDNA3_DECODE=1 GGML_RDNA3_REUSE=3 GGML_RDNA3_SWIGLU=4 GGML_RDNA3_MERGE=1
  GGML_RDNA3_PREFILL=12 GGML_RDNA3_TUNED_PREFILL=1 GGML_RDNA3_PREFILL_TAIL=1
  GGML_RDNA3_CONV_CONCAT=3 GGML_RDNA3_RMS_WAVE=1 GGML_RDNA3_SOFTPLUS_GATE=2
  LLAMA_SHARE_RS_SLOTS=1 GGML_RDNA3_ACT_CACHE=1 GGML_RDNA3_ADD_RMS=2
  GGML_RDNA3_CONV_NORM=1 GGML_RDNA3_GDN_AB=1 GGML_RDNA3_GLU_Q8=1 GGML_RDNA3_GDN_OUT=1
  GGML_RDNA3_ATTN_FUSE=1 GGML_RDNA3_ROWWAVE_EXT=1 GGML_RDNA3_GDN_STATE=1
  GGML_RDNA3_CONV_SUPER=1 GGML_RDNA3_QK_FUSE=1 GGML_RDNA3_DECODE_ONCE=31
  GGML_RDNA3_K_PANEL=1 GGML_RDNA3_PANEL_OPT=2 GGML_RDNA3_SCORE=5
  GGML_RDNA3_IQ3_PANEL=1 GGML_RDNA3_SWIGLU_EXT=1
)
if [ "${EXACT:-0}" = 1 ]; then
    defaults+=(GGML_RDNA3_ATTN_V7=1 GGML_RDNA3_GDN_SCAN=0)
else
    defaults+=(GGML_RDNA3_ATTN_V7=5 GGML_RDNA3_GDN_SCAN=1)
fi
for kv in "${defaults[@]}"; do
    k="${kv%%=*}"
    [ -n "${!k+x}" ] || export "$kv"      # never override something the user already exported
done

exec "$SERVER" -m "$MODEL" --device ROCm0 -ngl all --fit off \
    -c "$CTX" -np 1 -b 512 -ub "$UB" -t 8 -tb 8 -fa on -ctk q5_0 -ctv q4_0 \
    --load-mode none --cache-ram 0 --cache-prompt --ctx-checkpoints 8 --jinja \
    -md "$DRAFT" --spec-type draft-dflash \
    --spec-draft-type-k q5_0 --spec-draft-type-v q4_0 \
    --spec-draft-device ROCm0 --spec-draft-ngl all \
    --spec-draft-n-max "${NMAX:-4}" --spec-draft-n-min 0 --spec-draft-p-min 0 \
    --no-spec-draft-backend-sampling \
    --host 127.0.0.1 --port "${PORT:-8080}" "$@"
