#!/usr/bin/env bash
set -euo pipefail
dir=$(cd -- "$(dirname -- "$0")" && pwd)
: "${LLAMA_CPP:?Set LLAMA_CPP to the patched context-tuned v2 source tree}"
: "${GGML_LIBDIR:?Set GGML_LIBDIR to the compiled ggml runtime directory}"
out=${1:?Supply an output directory}
mkdir -p "$out"
rocm=${ROCM_PATH:-/opt/rocm}
case "${2:-score}" in
    score) macro=RDNA_SCORE_BENCH; shape=() ;;
    value-layout) macro=RDNA_VALUE_BENCH; shape=(-DRDNA_BULK_BENCH) ;;
    wave-mask) macro=RDNA_MASK_BENCH; shape=(-DRDNA_BULK_BENCH) ;;
    combined-tiles) macro=RDNA_COMBO_BENCH; shape=(-DRDNA_BULK_BENCH) ;;
    query-storage) macro=RDNA_STORAGE_BENCH; shape=(-DRDNA_BULK_BENCH) ;;
    workgroup-order) macro=RDNA_ORDER_BENCH; shape=(-DRDNA_BULK_BENCH) ;;
    *) exit 2 ;;
esac
# Build the same sources as the serving backend with runtime selection enabled for the benchmark.
"$rocm/bin/hipcc" -O3 -std=c++17 -D"$macro" --offload-arch=gfx1100 \
    -c "$LLAMA_CPP/ggml/src/ggml-hip/rdna3/decode.hip" -o "$out/decode.o"
g++ "${shape[@]}" -std=c++17 -O3 -D__HIP_PLATFORM_AMD__ "$dir/bench.cpp" "$out/decode.o" \
    -I"$LLAMA_CPP/ggml/src/ggml-hip/rdna3" -I"$dir/../../rdna3-decode-v2" -I"$rocm/include" -I"$LLAMA_CPP/ggml/include" \
    -L"$rocm/lib" -L"$GGML_LIBDIR" -Wl,-rpath,"$GGML_LIBDIR" -Wl,-rpath,"$rocm/lib" -lggml-base -lamdhip64 -o "$out/bench"
