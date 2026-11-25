#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
llama=${LLAMA_CPP:-/home/marco/Projects/llama.cpp}
lib=${GGML_LIBDIR:-$llama/build-vulkan-current/bin}
rocm=${ROCM_PATH:-/opt/rocm}
out=${1:-"$src/build"}
mkdir -p "$out"
"$rocm/bin/hipcc" -O3 -std=c++17 --offload-arch=gfx1100 -c "$src/decode.hip" -o "$out/decode.o"
g++ -std=c++17 -O3 -D__HIP_PLATFORM_AMD__ "$src/bench.cpp" "$out/decode.o" \
    -I"$rocm/include" -I"$llama/ggml/include" -L"$rocm/lib" -L"$lib" \
    -Wl,-rpath,"$lib" -Wl,-rpath,"$rocm/lib" -lggml-base -lamdhip64 -o "$out/bench"
"$rocm/bin/hipcc" -O3 -std=c++17 --offload-arch=gfx1100 --genco "$src/decode.hip" -o "$out/decode.bundle"
"$rocm/llvm/bin/clang-offload-bundler" --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx1100 \
    --input="$out/decode.bundle" --output="$out/decode.hsaco"
"$rocm/llvm/bin/llvm-objdump" -d --mcpu=gfx1100 "$out/decode.hsaco" > "$out/decode.isa"
g++ -O3 -std=c++17 "$src/reference.cpp" -I"$llama/ggml/include" -L"$lib" \
    -Wl,-rpath,"$lib" -lggml-vulkan -lggml-cpu -lggml-base -o "$out/reference"
