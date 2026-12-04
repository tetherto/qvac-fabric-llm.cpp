#!/bin/bash
# usage: gpu-busy.sh <lock file>...; exit 0 when this node's GPU is taken: any of the lock files exists (the pair's own
# lock, or another bench's, e.g. a single-Spark bench with its own lock), or the GPU is not free.
# On nodes with gpu-lock (gpu-run / gpu-status, admin-installed; both bench Sparks since 2026-11-13) a GPU that is not
# leased to this user is invisible to CUDA and nvidia-smi ("No devices were found"), so nvidia-smi cannot tell free
# from busy there. With gpu-lock, free means gpu-status lists every GPU as "free": a lease of anyone (this user's other
# jobs too) or a process using the GPU outside gpu-run counts as busy. If gpu-status itself fails, the GPU counts as busy.
# Without gpu-lock: a process holds more than 2 GiB (other experiments park ~400 MB ggml-rpc-servers here, which do not
# count), or the GPU is drawing real power (utilization alone can stick at 96% on an idle GB10 after a context goes away).
for l in "$@"; do [ -e "$l" ] && exit 0; done
if [ -x /usr/local/bin/gpu-status ]; then
  s=$(/usr/local/bin/gpu-status 2>/dev/null) || exit 0
  echo "$s" | grep -q '^ *GPU [0-9]' || exit 0
  echo "$s" | grep '^ *GPU [0-9]' | grep -qv ' free$' && exit 0
  exit 1
fi
# numeric rows only: an error line ("No devices were found") must not compare as a string
nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '$1 ~ /^[0-9]+$/ && $1 + 0 > 2048 {f = 1} END {exit !f}' && exit 0
read u p <<< "$(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ,)"
[ "${u:-0}" -gt 10 ] 2>/dev/null && [ "${p%.*}" -gt 30 ] 2>/dev/null && exit 0
exit 1
