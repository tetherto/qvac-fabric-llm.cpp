#!/bin/bash
# Weekly Qwen3.8-Flash-Next engine benchmark on the DGX Spark (GB10): the 27B bench's jobs and client ($BENCH_DIR,
# default ~/bench-weekly) on Flash-Next, with the engines that bench installed ($BENCH_DIR/engines.env). cron runs it on
# Saturday right after the 27B bench and TurboVec, in the same crontab line. Writes runs/<date>/summary.json, which a
# scheduled Claude task publishes to the "DGX Spark Flash-Next Bench" dashboard. Marks the run with DONE or FAILED.
#   weekly.sh --after-llm  as cron calls it: only on a Saturday (Zurich) whose 27B run has a DONE or FAILED marker and
#                          that has no Flash-Next run yet
#   weekly.sh              full run now
#   weekly.sh --quick      pipeline test: 128-token outputs, one rep, C = 1,4
#   weekly.sh --dry-run    lease check: takes the GPU like a real run and shows what nvidia-smi and llama.cpp see
# GPU: gpu-lock (gpu-run leases) as in the 27B weekly.sh, and the same lock file (GPU_LOCK), which
# the 27B bench, TurboVec and the Spark-pair bench also honour.
set -u
W=${FN_DIR:-$HOME/bench-flashnext}; LW=${BENCH_DIR:-$HOME/bench-weekly}
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
ARG=${1:-}
if [ "$ARG" = "--after-llm" ]; then
  d=$(TZ=Europe/Zurich date +%F)
  [ "$(TZ=Europe/Zurich date +%u)" = "6" ] || exit 0
  [ -e $LW/runs/$d/DONE -o -e $LW/runs/$d/FAILED ] || exit 0
  # cron calls this twice a night (two UTC hours for one Zurich hour): if the 27B run failed early, both calls
  # could get here; the lock and the run folder keep it to one Flash-Next run
  exec 9> $W/.after.lock; flock -n 9 || exit 0
  [ -d $W/runs/$d ] && exit 0
  ARG=""
fi
QUICK=0; [ "$ARG" = "--quick" ] && QUICK=1
DRY=0; [ "$ARG" = "--dry-run" ] && DRY=1
DATE=$(TZ=Europe/Zurich date +%F); [ $QUICK = 1 ] && DATE="$DATE-quick"; [ $DRY = 1 ] && DATE="$DATE-dryrun"
RUN=${BENCH_RUN:-$W/runs/$DATE}; mkdir -p $RUN/logs
exec >> $RUN/weekly.log 2>&1
rm -f $RUN/DONE $RUN/FAILED

# a dry run leaves no summary.json (history.py reads every runs/*/summary.json)
fail() { echo "FAILED: $1"; echo "$1" > $RUN/FAILED; [ $DRY = 1 ] || python3 $W/summarize.py $RUN --status failed --reason "$1"; exit 1; }

LOCK=${GPU_LOCK:-/tmp/gpu-bench.lock}
if [ -z "${BENCH_INNER:-}${GPU_RUN_LEASE:-}" ]; then
  echo "start $(date)"
  # wait for the GPU lock and for any other GPU work (any user), at most 6 hours; never touch other users' processes
  gpu_busy() {
    [ -e $LOCK ] && return 0
    # gpu-lock: free only when gpu-status lists every GPU as free (a lease of anyone, this user's other jobs too, or a
    # process outside gpu-run is busy); nvidia-smi sees no GPU without a lease ("No devices were found")
    if [ -x /usr/local/bin/gpu-status ]; then
      local s; s=$(/usr/local/bin/gpu-status 2>/dev/null) || return 0
      echo "$s" | grep -q '^ *GPU [0-9]' || return 0
      echo "$s" | grep '^ *GPU [0-9]' | grep -qv ' free$'
      return
    fi
    [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && return 0
    # utilization alone can stick at 96% on an idle GB10 after a context goes away, so also require real power draw
    local u p
    read u p <<< "$(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ',')"
    [ "${u:-0}" -gt 10 ] 2>/dev/null && [ "${p%.*}" -gt 30 ] 2>/dev/null && return 0
    return 1
  }
  busy_info() {
    cat $LOCK 2>/dev/null
    if [ -x /usr/local/bin/gpu-status ]; then /usr/local/bin/gpu-status 2>&1 | tr -s ' '
    else nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; fi
  }
  deadline=$(( $(date +%s) + 6 * 3600 ))
  while :; do
    while gpu_busy; do
      [ $(date +%s) -gt $deadline ] && fail "GPU busy for 6 hours ($(busy_info | tr '\n' ' '))"
      sleep 60
    done
    if [ -x /usr/local/bin/gpu-run ]; then
      BENCH_RUN=$RUN BENCH_INNER=1 gpu-run -n 1 --timeout 600 -- /bin/bash $W/weekly.sh $ARG
    else
      BENCH_RUN=$RUN BENCH_INNER=1 /bin/bash $W/weekly.sh $ARG
    fi
    rc=$?
    [ $rc = 0 ] && exit 0
    if [ $rc != 75 ]; then
      [ -e $RUN/FAILED ] || fail "run ended with exit code $rc before it finished (see weekly.log)"
      exit $rc
    fi
    [ $(date +%s) -gt $deadline ] && fail "no GPU lease within 6 hours ($(busy_info | tr '\n' ' '))"
    echo "no GPU lease within 10 minutes $(date), waiting again"
    sleep 60
  done
fi

# the inner run: the lease came from gpu-run (CUDA_VISIBLE_DEVICES and GPU_RUN_LEASE in every process of the run)
echo "GPU lease ${GPU_RUN_LEASE:-none (no gpu-lock)} GPU ${GPU_RUN_GPUS:-?} $(date)"
echo "${USER:-$(id -un)} Flash-Next weekly bench ($([ $DRY = 1 ] && echo dry-run || echo run)) since $(date +%H:%M) UTC" > $LOCK
trap 'rm -f $LOCK' EXIT
echo "lock taken $(date)"
if [ $DRY = 1 ]; then
  source $LW/engines.env
  echo "== dry run: $(GPU_LOCK_QUIET=1 nvidia-smi -L 2>&1)"
  echo "== dry run: llama.cpp $($UP_BIN/llama-server --list-devices 2>&1 | grep -E 'CUDA0|CUDA devices' | tr -s ' ' | tr '\n' ' ')"
  echo "end $(date)"
  exit 0
fi
# stop our own engines if the shared machine runs out of memory (first-use kernel builds once did)
$LW/memguard.sh $$ $RUN/weekly.log &

[ -f $LW/engines.env ] || fail "no $LW/engines.env (the 27B bench installs the engines)"
cp $LW/engines.env $RUN/engines.env
cp $W/weights.json $RUN/weights.json 2>/dev/null
source $LW/engines.env

M=${FN_MODELS_DIR:-$HOME/models/flash-next}
for f in $M/unsloth/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-0000{1,2,3,4}-of-00004.gguf \
    $M/unsloth/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf $M/incoai/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf \
    $M/nvfp4-hf/config.json $M/dflash2-hf/config.json; do
  [ -e "$f" ] || fail "missing model file $f"
done
GGUF=$M/unsloth/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf

# The 27B matrix: one round of each test, concurrency without speculation at 1, 4 and 16 requests, speculation under
# concurrency at 4 and 8 requests (8 while the run is under 2h15m). SGLang takes minutes to start, so one server per
# mode serves its one-request and concurrency jobs (and, without speculation, the depth sweep); llama.cpp starts in
# seconds and keeps its one-slot and 32-slot servers apart. TensorFold has no DFlash2 mode for this model.
T0=$(date +%s)
DSTD=1024,4096,16384,32768; [ $QUICK = 1 ] && DSTD=1024,4096
GEN=512; REPS=2; CONC=1,4,16; ROUNDS=2; [ $QUICK = 1 ] && { GEN=128; REPS=1; CONC=1,4; ROUNDS=1; }
SPEC=(--mode spec --fixed-prefix --gen $GEN --reps $REPS)
CONCA=(--mode conc --long-output --concurrency $CONC --rounds $ROUNDS --prompt-tokens 128 --gen $GEN)
sconc() { local c=4; [ $QUICK = 0 ] && [ $(( $(date +%s) - T0 )) -lt 8100 ] && c=4,8
  echo --mode conc --long-output --concurrency $c --rounds 1 --prompt-tokens 128 --gen $GEN; }

# 1) one sequence, engine only: llama-bench decode and prefill (qvac-fabric with its environment from engines.env)
for e in up fab; do
  bin=$UP_BIN; xe=()
  if [ $e = fab ]; then bin=$FAB_BIN; xe=(${FAB_ENV:-}); fi
  env ${xe[@]+"${xe[@]}"} $bin/llama-bench -m $GGUF -fa 1 -p 512 -n 128 -r 3 -o jsonl > $RUN/bench-$e.jsonl 2> $RUN/logs/bench-$e.err \
    || echo "llama-bench $e failed"
done

# 2) llama.cpp and qvac-fabric: one request per mode (four fixed prompts x reps, identical prefix for every engine),
#    then concurrency
for e in up fab; do
  for m in ar mtp dflash2; do
    $W/run_engine.sh $RUN $e $m spec-$e-$m "${SPEC[@]}"
  done
done
for e in up fab; do
  $W/run_engine.sh $RUN $e ar conc-$e-ar "${CONCA[@]}"
  for m in mtp dflash2; do
    $W/run_engine.sh $RUN $e $m concspec-$e-$m $(sconc)
  done
done

# 3) SGLang, one server per mode; TensorFold without speculation and with its MTP head
$W/run_engine.sh $RUN sglang ar spec-sglang-ar "${SPEC[@]}" :: conc-sglang-ar "${CONCA[@]}" :: depth-sglang-ar --depths $DSTD
for m in mtp dflash2; do
  $W/run_engine.sh $RUN sglang $m spec-sglang-$m "${SPEC[@]}" :: concspec-sglang-$m $(sconc)
done
if [ -n "${TF_BIN:-}" ]; then
  $W/run_engine.sh $RUN tf ar spec-tf-ar "${SPEC[@]}" :: conc-tf-ar "${CONCA[@]}"
  $W/run_engine.sh $RUN tf mtp spec-tf-mtp "${SPEC[@]}" :: concspec-tf-mtp $(sconc)
fi

# 4) prefill and decode by depth: one request per prompt length on a one-slot server with a 40960-token context
for e in up fab ${TF_BIN:+tf}; do
  $W/run_engine.sh $RUN $e ar depth-$e-ar --depths $DSTD
done
echo "matrix took $(( ($(date +%s) - T0) / 60 )) min"

python3 $W/summarize.py $RUN --status ok || fail "summarize.py failed"
touch $RUN/DONE
echo "end $(date)"
