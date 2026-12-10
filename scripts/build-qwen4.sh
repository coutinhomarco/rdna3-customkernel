#!/usr/bin/env bash
# Clone (or update) the pre-patched RDNA3 fork (coutinhomarco/llama.cpp-rdna3, Waves 1-25)
# and build llama-server for AMD RDNA3 (gfx1100: RX 7900 XT / XTX / GRE / W7900 / W7800).
#
# Usage:
#   scripts/build-qwen4.sh [work-dir]          (default: ./llama.cpp-rdna3)
#
# Optional environment overrides:
#   FORK_URL      git remote URL               (default: https://github.com/coutinhomarco/llama.cpp-rdna3.git)
#   FORK_REF      branch or tag to checkout    (default: rdna3-opt; pinned release tag: v19-rdna3)
#   GPU_TARGETS   AMDGPU ISA target            (default: gfx1100)
#   ROCM_PATH     ROCm installation prefix     (default: /opt/rocm)
#   SPEC_TIMING=1 enable compile-gated 7-phase unprofiled timer (-DLLAMA_SPEC_TIMING_TRACE=ON)
set -euo pipefail

FORK_URL="${FORK_URL:-https://github.com/coutinhomarco/llama.cpp-rdna3.git}"
FORK_REF="${FORK_REF:-rdna3-opt}"
GPU_TARGETS="${GPU_TARGETS:-gfx1100}"
ROCM="${ROCM_PATH:-/opt/rocm}"
WORK="${1:-$PWD/llama.cpp-rdna3}"

if [ ! -d "$ROCM" ]; then
    echo "ROCm not found at $ROCM (set ROCM_PATH=/path/to/rocm)" >&2
    exit 1
fi

if [ ! -e "$WORK/.git" ]; then
    git clone --branch "$FORK_REF" "$FORK_URL" "$WORK"
else
    git -C "$WORK" fetch origin "$FORK_REF"
    git -C "$WORK" checkout "$FORK_REF"
    if git -C "$WORK" show-ref --verify --quiet "refs/remotes/origin/$FORK_REF"; then
        if ! git -C "$WORK" merge --ff-only "origin/$FORK_REF"; then
            echo "ERROR: $WORK ($FORK_REF) cannot fast-forward to origin/$FORK_REF." >&2
            echo "Local commits and working tree were preserved; resolve divergence or uncommitted changes before rebuilding." >&2
            exit 1
        fi
    fi
fi

cd "$WORK"

export HIPCXX="${HIPCXX:-$ROCM/llvm/bin/clang++}"
export HIP_PATH="$ROCM"

CMAKE_EXTRA=()
if command -v ninja >/dev/null 2>&1; then
    CMAKE_EXTRA+=(-G Ninja)
fi
if [ "${SPEC_TIMING:-0}" = "1" ]; then
    CMAKE_EXTRA+=(-DLLAMA_SPEC_TIMING_TRACE=ON)
fi

cmake -S . -B build \
    "${CMAKE_EXTRA[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON \
    -DGGML_HIP_GRAPHS=ON \
    -DGPU_TARGETS="$GPU_TARGETS" \
    -DGGML_CUDA_FA_ALL_QUANTS=OFF \
    -DGGML_CUDA_FA_QUANTS="f16-f16;q4_0-q4_0;q5_0-q4_0;q5_1-q4_0;q8_0-q8_0;bf16-bf16;f8_e4m3-f8_e4m3"

cmake --build build --target llama-server -j "$(nproc)"
echo ""
echo "Built successfully: $WORK/build/bin/llama-server"
echo "Run with:"
echo "  MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \\"
echo "  DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-Q6_K-v5-gsq.gguf \\"
echo "  scripts/run-qwen4.sh --128k"
