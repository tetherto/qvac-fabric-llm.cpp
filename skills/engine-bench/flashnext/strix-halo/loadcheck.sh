#!/bin/bash
# Flash-Next load check: every engine in matrix.conf, each mode, one spec job with 32-token outputs (run under gpu-run)
set -u
W=${FN_DIR:-$HOME/bench-flashnext}; LW=${BENCH_DIR:-$HOME/bench-weekly}; RUN=$W/runs/loadcheck-$(date +%m%d-%H%M); mkdir -p $RUN/logs
source $LW/engines.env; source $W/matrix.conf
cp $LW/engines.env $W/matrix.conf $RUN/
$UP_VULKAN_BIN/llama-server --list-devices > $RUN/logs/devices-check.txt 2>&1
grep -qiE "gfx1151|8060S|RADV" $RUN/logs/devices-check.txt || { echo "no GPU visible to Vulkan"; exit 1; }
CORPUS="$LW/corpus/**/*.md"
for c in ${CONFIGS_OVERRIDE:-$CONFIGS}; do
  for mode in ar mtp dflash2; do
    echo "== $c $mode $(date +%T)"
    $W/run_engine.sh $RUN ${c%:*} ${c#*:} $mode spec --mode spec --fixed-prefix --gen 32 --reps 1 --corpus "$CORPUS"
  done
done
echo "end $(date +%T) $RUN"
