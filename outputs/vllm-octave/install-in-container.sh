#!/bin/sh
# Run once in the pinned container. Mount a clean plugin checkout at /plugin,
# this directory at /experiment, the work directory at /lab and GGUFs at /models.
set -eu
src=${EXPERIMENT_DIR:-/experiment}
site_dir=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
expected=497542d12327a67f806345438238ea702cadd824
actual=$(git -c safe.directory=/plugin -C /plugin rev-parse HEAD)
[ "$actual" = "$expected" ] || { echo "Unexpected GGUF plugin revision $actual" >&2; exit 1; }
git -c safe.directory=/plugin -C /plugin apply --check "$src/gguf-plugin.patch"
git -c safe.directory=/plugin -C /plugin apply "$src/gguf-plugin.patch"
for name in shared-tables selector octave-draft-pages octave-layout; do
    patch --batch --forward -p1 -d "$site_dir" < "$src/vllm-$name.patch"
done
uv pip install --system 'gguf==0.19.0'
PYTORCH_ROCM_ARCH=gfx1100 MAX_JOBS=3 uv pip install --system --no-build-isolation --no-deps /plugin
cp "$site_dir"/vllm_gguf_plugin/_C_gguf*.so /plugin/vllm_gguf_plugin/
cp "$src/packed_selector.py" /lab/
hipcc -O3 -ffp-contract=off --offload-arch=gfx1100 -fPIC -shared "$src/selector.hip" -o /lab/libselector.so
python "$src/prepare_models.py" /models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
