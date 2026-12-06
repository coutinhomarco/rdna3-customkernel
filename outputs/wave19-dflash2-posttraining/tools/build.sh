#!/usr/bin/env bash
set -euo pipefail
LLAMA=/home/marco/Projects/llama.cpp-rocm
BUILD=$LLAMA/build/bin
OUT=/home/marco/Projects/dflash2-train/harvester/dflash2_harvest

g++ -O3 -std=c++17 -fopenmp -Wno-deprecated-declarations \
  -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  /home/marco/Projects/dflash2-train/harvester/dflash2_harvest.cpp \
  -L"$BUILD" -L/opt/rocm/lib -Wl,-rpath,"$BUILD:/opt/rocm/lib" -Wl,-rpath-link,/opt/rocm/lib \
  -lllama -lggml -lggml-base \
  -o "$OUT"

echo "Built $OUT"
