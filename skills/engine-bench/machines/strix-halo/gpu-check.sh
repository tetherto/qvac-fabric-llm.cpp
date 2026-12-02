#!/bin/bash
# Lists the GPU devices each installed backend sees; used to check GPU access from the detached scheduler.
# on boxes with a GPU lock (gpu-run, e.g. qvac-dev-strix-0 since 2026-11-13) the devices are only visible inside a lease
[ -n "${GPU_RUN_LEASE:-}" ] || ! command -v gpu-run > /dev/null || exec gpu-run -n 1 --timeout 600 -- /bin/bash "$0" "$@"
W=${BENCH_DIR:-$HOME/bench-weekly}; source $W/engines.env
for v in UP_VULKAN_BIN UP_ROCM_BIN; do
  [ -x "${!v}/llama-server" ] && { echo "== $v"; ${!v}/llama-server --list-devices 2>&1 | grep -iE "gfx|radv|8060|Vulkan|ROCm" | head -4; }
done
[ -x "$GUFO_BIN" ] && { echo "== gufo"; LD_LIBRARY_PATH=/opt/rocm-7.2.4/lib $GUFO_BIN diagnose 2>&1 | grep -E "Overall|GPU Model"; }
id
