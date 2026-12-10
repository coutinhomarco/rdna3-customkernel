#!/usr/bin/env bash
# Portable RDNA3 (gfx1100) launcher for Qwen4-35B-A3B with all Wave 12-26 optimizations enabled.
#
# Usage:
#   MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
#   DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-Q6_K-v5-gsq.gguf \
#   scripts/run-qwen4.sh [options] [-- extra llama-server args...]
#
# Options:
#   --64k | --128k | --256k  Context window (default: --64k = 65536; --128k = 131072; --256k = 262144 for GSQ-RCO)
#   --dflash2           Use DFlash2 drafter (default when DRAFT is set)
#   --ngram             Chain zero-copy ngram-mod + DFlash2 (n-match=12, n-min=3, n-max=3)
#   --mtp               Use built-in MTP drafter instead of DFlash2 (no DRAFT file needed)
#   --no-spec           Disable speculative decoding (plain B=1 decode)
#   --probabilistic     Enable --spec-draft-sampling probabilistic (recommended for temp=0.6 coding)
#   --greedy            Override sampling to greedy (--temp 0 --top-k 1) for 0-ULP benchmarking
#   --parallel          Safe 2-slot multi-agent mode for 20 GB RX 7900 XT (-np 2 --kv-unified -c 131072 --cache-ram 8192)
#   --vision-cpu        Load MMPROJ on CPU (--no-mmproj-offload; requires MMPROJ=/path/to/mmproj.gguf)
#   --vision-gpu        Load MMPROJ on GPU (use Q4_K_M draft + mmproj-Q8_0 on 20 GB cards)
#   --dry-run           Print the resolved llama-server command without executing it
#   -h | --help         Show this help
#
# Environment variables:
#   LLAMA_SERVER        Path to patched llama-server binary (auto-detected from ./llama.cpp-rdna3/build/bin/llama-server)
#   MODEL               Path to Qwen4-35B-A3B target GGUF (required; also accepts QWEN4_MODEL)
#   DRAFT               Path to DFlash2 draft GGUF (optional; also accepts QWEN4_DFLASH)
#   MMPROJ              Path to vision projector GGUF (optional; also accepts QWEN4_MMPROJ)
#   VOCAB_LUT           Path to vocab_remap_98304_v5.bin / vocab_remap_98304.bin (optional; auto-detected next to DRAFT if present)
#   DEVICE              ROCm device name (default: ROCm0)
#   HOST / PORT         Bind host/port (default: 127.0.0.1 / 8080)
#   THREADS             CPU threads -t / -tb (default: 8)
#   GGML_RDNA3_*        Any pre-exported RDNA3 flag overrides the default below
set -euo pipefail

usage() {
    sed -n '2,31p' "$0" | sed 's/^# \{0,1\}//'
}

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL="${MODEL:-${QWEN4_MODEL:-}}"
DRAFT="${DRAFT:-${QWEN4_DFLASH:-}}"
MMPROJ="${MMPROJ:-${QWEN4_MMPROJ:-}}"
DEVICE="${DEVICE:-ROCm0}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
THREADS="${THREADS:-8}"

# Resolve llama-server binary
if [ -n "${LLAMA_SERVER:-}" ]; then
    SERVER="$LLAMA_SERVER"
elif [ -n "${LLAMA_SERVER_DIR:-}" ]; then
    SERVER="$LLAMA_SERVER_DIR/llama-server"
elif [ -x "$PWD/llama.cpp-rdna3/build/bin/llama-server" ]; then
    SERVER="$PWD/llama.cpp-rdna3/build/bin/llama-server"
elif [ -x "$HERE/llama.cpp-rdna3/build/bin/llama-server" ]; then
    SERVER="$HERE/llama.cpp-rdna3/build/bin/llama-server"
else
    SERVER="$PWD/llama.cpp-rdna3/build/bin/llama-server"
fi

ctx_size=65536
ubatch_size=512
n_parallel=1
kv_unified=0
cache_ram=0
spec_mode="auto"
use_ngram=0
probabilistic=0
greedy=0
vision_mode="off"
dry=0

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help)         usage; exit 0 ;;
        --dry-run)         dry=1; shift ;;
        --64k|-64k)        ctx_size=65536; shift ;;
        --128k|-128k)      ctx_size=131072; shift ;;
        --256k|-256k)      ctx_size=262144; shift ;;
        --dflash2)         spec_mode="dflash2"; shift ;;
        --ngram)           spec_mode="dflash2"; use_ngram=1; shift ;;
        --mtp)             spec_mode="mtp"; shift ;;
        --no-spec|--no-mtp) spec_mode="none"; shift ;;
        --probabilistic)   probabilistic=1; shift ;;
        --greedy)          greedy=1; shift ;;
        --parallel)        n_parallel=2; kv_unified=1; ctx_size=131072; cache_ram=8192; shift ;;
        --vision|--vision-cpu) vision_mode="cpu"; shift ;;
        --vision-gpu)      vision_mode="gpu"; shift ;;
        --no-vision)       vision_mode="off"; shift ;;
        --)                shift; break ;;
        *)                 break ;;
    esac
done

[ -n "$MODEL" ] || { echo "Error: set MODEL=/path/to/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "Error: target model not found at $MODEL" >&2; exit 1; }
if [ "$dry" = "0" ] && [ ! -x "$SERVER" ]; then
    echo "Error: llama-server not found at $SERVER" >&2
    echo "Build it first with: scripts/build-qwen4.sh  (or set LLAMA_SERVER=/path/to/llama-server)" >&2
    exit 1
fi

if [ "$spec_mode" = "auto" ]; then
    if [ -n "$DRAFT" ] && [ -f "$DRAFT" ]; then
        spec_mode="dflash2"
    else
        spec_mode="mtp"
    fi
fi

if [ "$spec_mode" = "dflash2" ]; then
    [ -n "$DRAFT" ] && [ -f "$DRAFT" ] || {
        echo "Error: --dflash2/--ngram requires DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-Q6_K-v5-gsq.gguf (or pass --mtp)" >&2
        exit 1
    }
fi

# Adjust -ub to stay safely inside 20 GB VRAM (RX 7900 XT) when MTP or non-GSQ-RCO GPU vision is active at >=128K
is_gsq_rco=0
case "$MODEL" in
    *GSQ-RCO*) is_gsq_rco=1 ;;
esac
if [ "$spec_mode" = "mtp" ]; then
    if [ "$ctx_size" -ge 131072 ] || [ "$vision_mode" = "gpu" ]; then
        ubatch_size=256
    fi
elif [ "$is_gsq_rco" = "0" ] && [ "$ctx_size" -ge 131072 ] && [ "$vision_mode" = "gpu" ]; then
    ubatch_size=256
fi

# Library path & jemalloc preload (fixes ROCm queue 32-byte alignment on glibc)
SERVER_DIR="$(dirname "$SERVER")"
export LD_LIBRARY_PATH="$SERVER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for so in /usr/lib/libjemalloc.so.2 /usr/lib/x86_64-linux-gnu/libjemalloc.so.2 /usr/lib64/libjemalloc.so.2; do
    if [ -f "$so" ]; then
        export LD_PRELOAD="$so${LD_PRELOAD:+:$LD_PRELOAD}"
        break
    fi
done

# --- Wave 12-19 RDNA3 (gfx1100) kernel & runtime flags (caller env overrides preserved) ---
rdna3_defaults=(
    # Runtime & HIP Graphs
    GGML_CUDA_GRAPH_CHUNK_SIZE=512
    GGML_RDNA3_MULTI_GRAPH=1
    GGML_RDNA3_KV_PAD_STRIDE_FIX=1
    GGML_RDNA3_BATCH_COPY=1
    GGML_RDNA3_MAPPED_H2D=0
    # Waves 12-15: GDN, MoE, QSA, Strata rocBLAS LUT, DFlash2 basics
    GGML_RDNA3_Q8_SMALL_K=2
    GGML_RDNA3_FUSE_MMVQ_SCALE=0
    GGML_RDNA3_FUSE_SHGATE=1
    GGML_RDNA3_FUSE_SHGATE_FULL=1
    GGML_RDNA3_ROCBLAS_TUNE=1
    GGML_RDNA3_QSA_ROWS=1
    GGML_RDNA3_FUSE_MMQ_GLU=1
    GGML_RDNA3_MMVQ_MMID_MAX=8
    GGML_RDNA3_MMVQ_B4_WIDE=1
    GGML_RDNA3_FUSE_FILL_REPEAT=1
    GGML_RDNA3_DFLASH2_SKIP_ANCHOR=1
    GGML_RDNA3_FUSE_DFLASH2_CONV=1
    GGML_RDNA3_DFLASH2_VOCAB_TRIM=98304
    GGML_RDNA3_FAST_TOPK=1
    GGML_RDNA3_FUSE_SWIGLU_Q8=1
    # Wave 16 (Phases 4A-4F) + Qwen4 DFlash2 attn_mix.cur tap
    GGML_RDNA3_FUSE_DRAFT_Q8=1
    GGML_RDNA3_FUSE_DRAFT_TAIL=1
    GGML_RDNA3_GDN_MMQ_NORM=1
    GGML_RDNA3_GDN_FUSE_CONV_PREP=1
    GGML_RDNA3_MOE_FUSE_Q8=1
    GGML_RDNA3_FUSE_SHARED_EXPERT=1
    GGML_RDNA3_FUSE_HC_PRE_MLP=1
    GGML_RDNA3_FUSE_SPARSE_ATTN_PREP=1
    GGML_RDNA3_FUSE_INDEXER_TOPK=1
    GGML_RDNA3_DFLASH2_ATTN_MIX_TAP=1
    # Wave 17 (WS-1..WS-4): deep Draft/MoE/QSA fusions
    GGML_RDNA3_FUSE_DRAFT_CONV_NORM=1
    GGML_RDNA3_FUSE_MOE_ROUTER_TOPK=1
    GGML_RDNA3_FUSE_MOE_RED_SHGATE=1
    GGML_RDNA3_QSA_FILL_TKM_DEFER=1
    GGML_RDNA3_FUSE_K_ROPE_FWHT_SET_ROWS=1
    GGML_RDNA3_FUSE_V_FWHT64_SET_ROWS=1
    # Wave 18 (WS-18C/D/B+A): eliminate QSA long-context knee (d=0 -> 120K)
    GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0=1
    GGML_RDNA3_PERSISTENT_KPOOL_META=1
    GGML_RDNA3_SPARSE_TOPK_COMPACT=1
    GGML_RDNA3_SPARSE_FA_GQA8=1
    # Wave 20: confidence-gated Adaptive-K (2..5)
    GGML_RDNA3_ADAPTIVE_K=1
    GGML_RDNA3_ADAPTIVE_K_TEMP=1.2
    # Wave 26: Prefill WMMA (#94) + Direct HSA AQL OwnDispatch (#95)
    GGML_RDNA3_GDN_CHUNKED_BF16=1
    GGML_RDNA3_MMB=1
    GGML_RDNA3_OWN_DISPATCH=1
)
for kv in "${rdna3_defaults[@]}"; do
    k="${kv%%=*}"
    [ -n "${!k+x}" ] || export "$kv"
done
if [ -z "${GGML_RDNA3_DFLASH2_VOCAB_LUT+x}" ]; then
    if [ -n "${VOCAB_LUT:-}" ] && [ -f "$VOCAB_LUT" ]; then
        export GGML_RDNA3_DFLASH2_VOCAB_LUT="$VOCAB_LUT"
    elif [ -n "$DRAFT" ] && [ -f "$(dirname "$DRAFT")/vocab_remap_98304_v5.bin" ]; then
        export GGML_RDNA3_DFLASH2_VOCAB_LUT="$(dirname "$DRAFT")/vocab_remap_98304_v5.bin"
    elif [ -n "$DRAFT" ] && [ -f "$(dirname "$DRAFT")/vocab_remap_98304.bin" ]; then
        export GGML_RDNA3_DFLASH2_VOCAB_LUT="$(dirname "$DRAFT")/vocab_remap_98304.bin"
    fi
fi

cmd=(
    "$SERVER"
    -m "$MODEL"
    --device "$DEVICE" -ngl 99 --fit off
    -c "$ctx_size" -np "$n_parallel" -b 512 -ub "$ubatch_size" -t "$THREADS" -tb "$THREADS"
    -fa on -ctk q5_0 -ctv q4_0
    --lazy-mode off --cache-ram "$cache_ram" --cache-prompt --ctx-checkpoints 8 --jinja
    --host "$HOST" --port "$PORT"
)

if [ "$kv_unified" = "1" ]; then
    cmd+=(--kv-unified)
fi

if [ "$greedy" = "1" ]; then
    cmd+=(--temp 0 --top-k 1)
else
    # Qwen4 precise coding preset
    cmd+=(
        --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0
        --repeat-penalty 1 --presence-penalty 0
        --reasoning on --reasoning-budget 2048
        --chat-template-kwargs '{"reasoning_effort":"low"}'
    )
fi

if [ "$spec_mode" = "dflash2" ]; then
    dflash_n_max=5
    [ "${GGML_RDNA3_ADAPTIVE_K:-1}" = "0" ] && dflash_n_max=3
    if [ "$use_ngram" = "1" ]; then
        cmd+=(
            --spec-type ngram-mod,draft-dflash2 -md "$DRAFT" --spec-draft-n-max "$dflash_n_max"
            --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 3
        )
    else
        cmd+=(--spec-type draft-dflash2 -md "$DRAFT" --spec-draft-n-max "$dflash_n_max")
    fi
    if [ "$probabilistic" = "1" ]; then
        cmd+=(--spec-draft-sampling probabilistic)
    fi
elif [ "$spec_mode" = "mtp" ]; then
    cmd+=(--spec-type draft-mtp --spec-draft-n-ubatch 64 --spec-draft-n-max 2)
    if [ "$ctx_size" -ge 131072 ]; then
        cmd+=(--spec-draft-type-k q5_0 --spec-draft-type-v q4_0)
    fi
fi

if [ "$vision_mode" = "gpu" ]; then
    [ -n "$MMPROJ" ] && [ -f "$MMPROJ" ] || { echo "Error: --vision-gpu requires MMPROJ=/path/to/mmproj-Q8_0.gguf" >&2; exit 1; }
    cmd+=(--mmproj "$MMPROJ" --image-max-tokens 1536)
elif [ "$vision_mode" = "cpu" ]; then
    [ -n "$MMPROJ" ] && [ -f "$MMPROJ" ] || { echo "Error: --vision-cpu requires MMPROJ=/path/to/mmproj-F16.gguf" >&2; exit 1; }
    cmd+=(--mmproj "$MMPROJ" --no-mmproj-offload)
fi

cmd+=("$@")

if [ "$dry" = "1" ]; then
    printf '%q ' "${cmd[@]}"
    echo
    exit 0
fi

exec "${cmd[@]}"
