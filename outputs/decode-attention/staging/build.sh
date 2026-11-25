set -eu
dir=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:-"$dir/build"}
mkdir -p "$out"
: "${LLAMA_CPP:?Pass the llama.cpp source directory}"
: "${GGML_LIBDIR:?Pass the compiled ggml library directory}"
rocm=${ROCM_PATH:-/opt/rocm}
"$rocm/bin/hipcc" -O3 -std=c++17 -DRDNA_PIPELINE_BENCH --offload-arch=gfx1100 -I"$dir/../../rdna3-decode-v2" -c "$dir/decode.hip" -o "$out/decode.o"
g++ -std=c++17 -O3 -D__HIP_PLATFORM_AMD__ "$dir/bench.cpp" "$out/decode.o" -I"$dir/../../rdna3-decode-v2" -I"$rocm/include" -I"$LLAMA_CPP/ggml/include" \
    -L"$rocm/lib" -L"$GGML_LIBDIR" -Wl,-rpath,"$GGML_LIBDIR" -Wl,-rpath,"$rocm/lib" -lggml-base -lamdhip64 -o "$out/bench"
