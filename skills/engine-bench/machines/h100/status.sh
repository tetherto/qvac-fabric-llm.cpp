#!/bin/bash
# One-screen status of the weekly bench on this machine: scheduler, lock, the bench's GPU, latest runs.
W=${BENCH_DIR:-$HOME/bench-weekly}
p=$(cat $W/scheduler.pid 2>/dev/null)
if [ -n "$p" ] && kill -0 $p 2>/dev/null; then echo "scheduler: running (pid $p), $(cat $W/scheduler.next 2>/dev/null)"; else echo "scheduler: NOT running"; fi
L=${GPU_LOCK:-/tmp/gpu-bench.lock}; [ -e $L ] && echo "lock: $(cat $L)" || echo "lock: free"
# with a GPU lock the GPU is invisible to nvidia-smi outside a lease; gpu-status shows its memory and holder
if command -v gpu-status > /dev/null; then gpu-status 2>&1 | grep "GPU ${BENCH_GPU:-7} " | sed 's/^ *//'
else echo "GPU ${BENCH_GPU:-7}: $(nvidia-smi -i ${BENCH_GPU:-7} --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader)"; fi
for d in $(ls -d $W/runs/20* 2>/dev/null | tail -3); do
  s=running; [ -e $d/DONE ] && s=DONE; [ -e $d/FAILED ] && s="FAILED: $(cat $d/FAILED)"
  echo "$(basename $d): $s"
done
