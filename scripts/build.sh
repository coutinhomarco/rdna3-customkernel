#!/usr/bin/env bash
# Fetch upstream llama.cpp (e6d624b9a), apply the Qwen3.8 Waves 1-10 RDNA3 patch, and build llama-server for gfx1100.
# For Qwen4-35B-A3B (Waves 11-19 flagship), use scripts/build-qwen4.sh instead.
#
# Usage:  scripts/build.sh [work-dir]          (default work-dir: ./llama.cpp-qwen38)
# Needs:  git, cmake, ninja or make, ROCm/HIP >= 7.x (hipcc in /opt/rocm), network access.
set -euo pipefail

UPSTREAM_URL="${UPSTREAM_URL:-https://github.com/ggml-org/llama.cpp.git}"
UPSTREAM_COMMIT="e6d624b9a4b95c6b52f5ca384d70b75581f9821a"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH="$HERE/patches/rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch"
WORK="${1:-$PWD/llama.cpp-qwen38}"
ROCM="${ROCM_PATH:-/opt/rocm}"

[ -f "$PATCH" ] || { echo "missing $PATCH" >&2; exit 1; }

if [ ! -d "$WORK/.git" ]; then
    git clone "$UPSTREAM_URL" "$WORK"
fi
cd "$WORK"
git fetch origin "$UPSTREAM_COMMIT" 2>/dev/null || git fetch origin
git checkout -q "$UPSTREAM_COMMIT"
if git apply --check "$PATCH" 2>/dev/null; then
    git apply "$PATCH"
    echo "patch applied"
elif git apply --check -R "$PATCH" 2>/dev/null; then
    echo "patch already applied"
else
    echo "patch does not apply cleanly to $UPSTREAM_COMMIT" >&2
    exit 1
fi

export HIPCXX="$ROCM/llvm/bin/clang++"
export HIP_PATH="$ROCM"
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 \
    -DGGML_HIP_GRAPHS=ON \
    -DGGML_CUDA_FA_ALL_QUANTS=OFF -DGGML_CUDA_FA_QUANTS="f16-f16;q5_0-q4_0" \
    -DLLAMA_CURL=OFF
cmake --build build-hip --target llama-server -j "$(nproc)"
echo "built: $WORK/build-hip/bin/llama-server"
