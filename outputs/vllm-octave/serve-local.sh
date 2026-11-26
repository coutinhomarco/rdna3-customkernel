#!/bin/sh
# Start the prepared local ROCm container and serve the requested context window.
set -eu
container=${VLLM_CONTAINER:-rdna3-vllm-octave-lab}
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
case "${1:-}" in
    64|128|65536|131072) ;;
    *) echo "Usage: $0 {64|128} [vllm serve flags...]" >&2; exit 2 ;;
esac
podman start "$container" >/dev/null
exec podman exec -i -e "PORT=${PORT:-18760}" "$container" /bin/sh -s -- "$@" < "$script_dir/serve.sh"
