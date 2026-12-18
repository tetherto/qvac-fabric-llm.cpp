#!/bin/bash
# Weekly Qwen3.8-Flash-Next engine benchmark on the Strix Halo box (gfx1151): the 27B bench's matrix and client
# ($BENCH_DIR, default ~/bench-weekly) on Flash-Next, with the engines that bench installed ($BENCH_DIR/engines.env) and its
# per-engine options. scheduler.sh starts it on Saturday after the 27B bench and TurboVec. Writes runs/<date>/summary.json,
# which a scheduled Claude routine publishes to the "Strix Halo Flash-Next Bench" dashboard. Marks the run DONE or FAILED.
# Engines: matrix.conf in this folder (the 27B's engines that load Flash-Next).
#   weekly.sh --after-llm  as scheduler.sh calls it: only on a Saturday (Zurich) whose 27B run has a DONE or FAILED
#                          marker and that has no Flash-Next run yet
#   weekly.sh              full run now
#   weekly.sh --quick      smoke run: 64-token generations, C = 1, 4
set -u
W=${FN_DIR:-$HOME/bench-flashnext}; LW=${BENCH_DIR:-$HOME/bench-weekly}; ROCM=/opt/rocm-7.2.4
export PATH=$HOME/.local/bin:$ROCM/bin:/usr/local/bin:/usr/bin:/bin
if [ "${1:-}" = "--after-llm" ]; then
  d=$(TZ=Europe/Zurich date +%F)
  [ "$(TZ=Europe/Zurich date +%u)" = "6" ] || exit 0
  [ -e $LW/runs/$d/DONE -o -e $LW/runs/$d/FAILED ] || exit 0
  [ -e $W/runs/$d/DONE -o -e $W/runs/$d/FAILED ] && exit 0
  shift; set -- "$@"
fi
QUICK=0; [ "${1:-}" = "--quick" ] && QUICK=1
DATE=$(TZ=Europe/Zurich date +%F); [ $QUICK = 1 ] && DATE="$DATE-quick"
RUN=$W/runs/$DATE; mkdir -p $RUN/logs
exec >> $RUN/weekly.log 2>&1
echo "start $(date)"
rm -f $RUN/DONE $RUN/FAILED

fail() { echo "FAILED: $1"; echo "$1" > $RUN/FAILED; python3 $W/summarize.py $RUN --status failed --reason "$1"; exit 1; }

# A box with a GPU lock (gpu-run; qvac-dev-strix-0 since 2026-11-13) leaves /dev/kfd and /dev/dri/renderD128 to root
# outside a gpu-run lease: without one, Vulkan silently falls back to the CPU and ROCm finds no device (the 2026-11-14
# run). Re-run this script under a lease, waiting up to 6 hours for the GPU; update.sh and every server inherit it.
if [ -z "${GPU_RUN_LEASE:-}" ] && command -v gpu-run > /dev/null; then
  echo "taking a gpu-run lease $(date)"
  gpu-run -n 1 --timeout 21600 -- /bin/bash "$0" "$@"
  rc=$?
  case $rc in 2|75|127) [ -e $RUN/DONE ] || [ -e $RUN/FAILED ] || fail "no gpu-run lease (gpu-run exit $rc)" ;; esac
  exit $rc
fi

# wait for the GPU lock, for other inference processes (any user) and for an idle GPU, at most 6 hours.
# Never kills anything that is not ours.
LOCK=${GPU_LOCK:-/tmp/gpu-bench.lock}
BUSY="llama-(bench|server|batched|cli|perplexity)|gufo (serve|bench|prompt)|vllm|sglang|ollama|lemonade|rpc-server|test-backend-ops"
gpu_busy() { # mean gpu_busy_percent over 5 s above 20
  local s=0 i
  for i in 1 2 3 4 5; do s=$((s + $(cat /sys/class/drm/card0/device/gpu_busy_percent 2>/dev/null || echo 0))); sleep 1; done
  [ $((s / 5)) -gt 20 ]
}
deadline=$(( $(date +%s) + 6 * 3600 ))
while [ -e $LOCK ] || ps -eo args | grep -E "$BUSY" | grep -v grep >/dev/null || gpu_busy; do
  [ $(date +%s) -gt $deadline ] && fail "GPU busy for 6 hours ($(cat $LOCK 2>/dev/null; ps -eo user,args | grep -E "$BUSY" | grep -v grep | head -3))"
  sleep 60
done
echo "${USER:-$(id -un)} Flash-Next weekly bench since $(date +%H:%M) (pid $$)" > $LOCK
trap 'rm -f $LOCK' EXIT
echo "lock taken $(date)"

[ -f $LW/engines.env ] || fail "no $LW/engines.env (the 27B bench installs the engines)"
cp $LW/engines.env $RUN/engines.env; cp $W/matrix.conf $LW/engine-opts.conf $RUN/
source $LW/engines.env; source $W/matrix.conf
# never benchmark on a CPU fallback: the Vulkan build must see the Strix Halo GPU
$UP_VULKAN_BIN/llama-server --list-devices > $RUN/logs/devices-check.txt 2>&1
grep -qiE "gfx1151|8060S|RADV" $RUN/logs/devices-check.txt || fail "no GPU visible to Vulkan (see logs/devices-check.txt)"

FN=${FN_MODELS_DIR:-$HOME/models/flash-next}
M=$FN/unsloth/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
# every file at its full size (a download in progress or cut short is smaller)
for fs in unsloth/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf:10946618 \
    unsloth/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf:49604491008 \
    unsloth/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf:15256783680 \
    unsloth/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf:28800138432 \
    unsloth/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf:4137429120 incoai/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf:652101024; do
  [ "$(stat -c %s $FN/${fs%:*} 2>/dev/null)" = "${fs#*:}" ] || fail "model file $FN/${fs%:*} is missing or incomplete"
done
CORPUS="$LW/corpus/**/*.md"

# 1) one sequence, engine only: llama-bench decode and prefill for every llama.cpp-family build
step() { echo "== $1 $(date +%H:%M:%S)"; }
step "llama-bench"
BR=3; [ $QUICK = 1 ] && BR=1
for c in $CONFIGS; do
  e=${c%:*}; be=${c#*:}; [ $e = gufo ] && continue
  P=$(echo $e | tr a-z A-Z); V=${P}_$(echo $be | tr a-z A-Z)_BIN; bin=${!V:-}
  [ -x "$bin/llama-bench" ] || { echo "no llama-bench for $c"; continue; }
  $bin/llama-bench -m $M -fa 1 -p 512 -n 128 -r $BR -o jsonl > $RUN/bench-$e-$be.jsonl 2> $RUN/logs/bench-$e-$be.err \
    || echo "llama-bench $c failed"
  sleep 5
done

# 2) one request per speculative mode: the four fixed prompts once each, identical prefix for every engine
#    (one rep since the depth sweep was added, to stay within about 2-3 hours)
step "spec"
NR=1; GEN=512; REPS=1; [ $QUICK = 1 ] && GEN=64
for r in $(seq 1 $NR); do
  for c in $CONFIGS; do
    for mode in ar mtp dflash2; do
      $W/run_engine.sh $RUN ${c%:*} ${c#*:} $mode spec --mode spec --fixed-prefix --gen $GEN --reps $REPS --corpus "$CORPUS"
    done
  done
done

# 3) concurrent requests without speculation: unique essay prompts (some servers ignore ignore_eos)
step "conc"
CONC=1,4,16; ROUNDS=1; [ $QUICK = 1 ] && CONC=1,4
for c in $CONFIGS; do
  $W/run_engine.sh $RUN ${c%:*} ${c#*:} ar conc --mode conc --long-output --concurrency $CONC --rounds $ROUNDS \
    --prompt-tokens 128 --gen $GEN --corpus "$CORPUS"
done

# 4) speculation under concurrency: MTP and DFlash2 at 4 requests
step "concspec"
SCONC=4
for c in $CONFIGS; do
  for mode in mtp dflash2; do
    $W/run_engine.sh $RUN ${c%:*} ${c#*:} $mode concspec --mode conc --long-output --concurrency $SCONC --rounds 1 \
      --prompt-tokens 128 --gen $GEN --corpus "$CORPUS"
  done
done

# 5) depth sweep: one request per prompt length through each server without speculation; prefill t/s is prompt
#    tokens / time to first token, decode t/s is measured at that depth (128 tokens)
step "depth"
DP="1024 4096 16384 32768"; [ $QUICK = 1 ] && DP="1024 4096"
for c in $CONFIGS; do
  DEPTHS="$DP" $W/run_engine.sh $RUN ${c%:*} ${c#*:} ar depth
done

step "summary"
python3 $W/summarize.py $RUN --status ok || fail "summarize.py failed"
touch $RUN/DONE
echo "end $(date)"
