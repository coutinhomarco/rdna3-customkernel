#!/usr/bin/env bash
set -euo pipefail
if (($# != 7)); then
    echo "usage: run.sh CAPTURE MODEL CORPUS STOCK_RUNTIME TILED_RUNTIME OBSERVER OUTPUT_DIRECTORY" >&2
    exit 2
fi
capture=$1 model=$2 corpus=$3 control=$4 tiled=$5 observer=$6 out=$7
mkdir -p "$out"
test ! -e "$out/control" && test ! -e "$out/tiled" || { echo "Choose a new output directory" >&2; exit 1; }
for variant in control tiled; do
    runtime=$control
    mode=0
    if [[ $variant == tiled ]]; then runtime=$tiled; mode=12; fi
    LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" LD_PRELOAD="/usr/lib/libjemalloc.so.2:$observer" \
        GGML_RDNA3_DECODE=1 GGML_RDNA3_PREFILL=$mode "$capture" "$model" "$corpus" 131072 "$out/$variant" > "$out/$variant.log" 2>&1
done
grep -q 'prompt kernel .*bulk_tile' "$out/tiled.log"
python3 "$(dirname "$0")/compare.py" "$out/control" "$out/tiled" "$out/results.json"
