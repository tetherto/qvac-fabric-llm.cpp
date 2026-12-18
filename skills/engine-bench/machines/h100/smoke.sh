#!/bin/bash
# usage: smoke.sh [engine:mode ...]   one short spec job per engine x mode into runs/smoke-<time> (no summary.json, so
# history.py never sees it); default: every engine x mode of the weekly matrix
# with a GPU lock (gpu-run), lease the bench's GPU first
[ -z "${GPU_RUN_LEASE:-}" ] && command -v gpu-run > /dev/null && exec gpu-run -g ${BENCH_GPU:-7} --wait -- /bin/bash "$0" "$@"
W=${BENCH_DIR:-$HOME/bench-weekly}; RUN=$W/runs/smoke-$(date +%m%d-%H%M); mkdir -p $RUN/logs
for em in ${*:-up:ar up:mtp up:dflash2 fab:ar fab:mtp fab:dflash2 vllm:ar vllm:mtp vllm:dflash2 sglang:ar sglang:mtp sglang:dflash2}; do
  e=${em%:*}; m=${em#*:}; t0=$(date +%s)
  $W/run_engine.sh $RUN $e $m spec-$e-$m --mode spec --fixed-prefix --gen 256 --reps 1
  echo "$e $m took $(( $(date +%s) - t0 )) s"
done
echo SMOKEDONE $RUN
