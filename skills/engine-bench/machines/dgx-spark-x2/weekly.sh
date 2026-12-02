#!/bin/bash
# Weekly Qwen3.8-27B benchmark of one model split over two DGX Sparks (spark-1ff6 + spark-d9ca by default, direct
# ConnectX-7 cable, see pair.conf): llama.cpp master and qvac-fabric over RPC with -sm tensor, against vLLM with tensor
# parallel 2. Run by cron on the head node at 04:00 every Saturday Europe/Zurich, after the single-Spark bench on
# spark-d9ca (00:00, ~2.5 h). Updates every engine (update.sh), runs the suite under the GPU lock of both nodes, writes
# runs/<date>/summary.json, which a scheduled Claude task publishes to the "2x DGX Spark Engine Bench" dashboard, and
# marks the run with DONE or FAILED.
# Limits over RPC with -sm tensor (tested 2026-10-27/28):
#   qvac-fabric runs with its deferred gated delta net commit off (no -sm tensor split rules for the deferred ops); it
#                needs the rpc-server graph cache fix, in temp-11259 since 2026-10-28 (PR #440);
#   DFlash2 is left out for llama.cpp and qvac-fabric: the draft shares the target's lm_head, which -sm tensor keeps
#                in the split (meta) buffer; a split draft asserts in ggml-backend-meta (split axis 0), a draft on one
#                GPU cannot read that buffer.
# LL_ENGINES and LL_MODES change the llama.cpp-family part of the matrix. EXTRA_LOCKS lists more lock files that mean
# a node is busy (e.g. the single-Spark bench's own lock, when it is not GPU_LOCK).
#   weekly.sh            full run
#   weekly.sh --cron     as cron calls it: the Sparks run on UTC and cron fires at 02:00 and 03:00 UTC on Saturday;
#                        only the call that is 04:00 Saturday in Zurich goes on (CEST or CET)
#   weekly.sh --quick    pipeline test: no updates, 128-token outputs, one rep, C = 1,4
#   weekly.sh --dry-run  lease check (~3 min): takes both nodes' GPUs like a real run, shows the GPU each node sees and
#                        runs a tiny llama-bench through both rpc-servers; no updates, no results, no summary.json
#                        (runs/<date>-dryrun)
# GPUs: both Sparks run gpu-lock since 2026-11-13 (admin-installed; gpu-run, gpu-status): a GPU is usable only under a
# lease, a GPU not leased to this user is invisible to CUDA and nvidia-smi. The run waits until gpu-busy.sh finds both
# nodes free, then runs again as the inner run (BENCH_INNER=1) under `gpu-run` (this node's lease: every process of the
# run carries it), and the inner run leases the second node's GPU through gpu-hold.sh over ssh for as long as it lives. A
# lease not granted within 10 minutes (exit 75) sends it back to waiting; the 6-hour limit covers both.
set -u
W=${BENCH_DIR:-$HOME/bench-pair}
source $W/pair.conf
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
# cron sets no USER (runs of 2026-10-31 and 11-07 died on it)
export USER=${USER:-$(id -un)}
ARG=${1:-}
if [ "$ARG" = "--cron" ]; then
  [ "$(TZ=Europe/Zurich date +%u%H)" = "604" ] || exit 0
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
  # wait for the bench lock and for other GPU work on either node (any user, gpu-lock leases included), at most 6
  # hours; never touch other users' processes
  gpu_busy() { $W/gpu-busy.sh $LOCK ${EXTRA_LOCKS:-} || peer "$W/gpu-busy.sh $LOCK ${EXTRA_LOCKS:-}"; }
  busy_info() {
    echo "head: $(cat $LOCK ${EXTRA_LOCKS:-} 2>/dev/null) $(gpu-status 2>&1 | tr -s ' ' | tr '\n' ' ')"
    echo "second node: $(peer "cat $LOCK ${EXTRA_LOCKS:-} 2>/dev/null; /usr/local/bin/gpu-status" 2>/dev/null | grep -v '^\[gpu-lock\]' | tr -s ' ' | tr '\n' ' ')"
  }
  deadline=$(( $(date +%s) + 6 * 3600 ))
  while :; do
    while gpu_busy; do
      [ $(date +%s) -gt $deadline ] && fail "GPU busy for 6 hours ($(busy_info | tr '\n' ' '))"
      sleep 60
    done
    echo "both nodes free $(date), taking the GPU leases"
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
    [ $(date +%s) -gt $deadline ] && fail "no GPU lease on both nodes within 6 hours ($(busy_info | tr '\n' ' '))"
    echo "no GPU lease on both nodes within 10 minutes $(date), waiting again"
    sleep 60
  done
fi

# the inner run: this node's lease came from gpu-run (CUDA_VISIBLE_DEVICES and GPU_RUN_LEASE in every process here)
echo "head GPU lease ${GPU_RUN_LEASE:-none (no gpu-lock)} GPU ${GPU_RUN_GPUS:-?} $(date)"
# the second node's lease: gpu-hold.sh under gpu-run there. Its ssh connection reads from a loop that ends when this
# script ends, so the holder gets EOF and the lease ends with the run even if this script is killed; the EXIT trap ends
# it at once.
HOLD=""; HOLD_LOG=$RUN/logs/peer-lease.log
trap '[ -n "$HOLD" ] && kill $HOLD 2>/dev/null' EXIT
if peer "test -x /usr/local/bin/gpu-run" 2>/dev/null; then
  ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=60 $PEER_SSH "/usr/local/bin/gpu-run -n 1 --timeout 600 -- $W/gpu-hold.sh" \
    < <(while kill -0 $$ 2>/dev/null; do sleep 10; done) > $HOLD_LOG 2>&1 &
  HOLD=$!
  for i in $(seq 1 132); do
    grep -q '^held ' $HOLD_LOG && break
    kill -0 $HOLD 2>/dev/null || break
    sleep 5
  done
  if ! grep -q '^held ' $HOLD_LOG; then
    grep -v '^\[gpu-lock\]' $HOLD_LOG
    echo "second node: no GPU lease within 10 minutes $(date)"
    exit 75
  fi
  echo "second node GPU lease: $(grep -m1 '^held ' $HOLD_LOG)"
fi
MSG="$USER 2x Spark weekly bench ($([ $DRY = 1 ] && echo dry-run || { [ $QUICK = 1 ] && echo quick || echo full; })) since $(date +%H:%M) $(date +%Z)"
echo "$MSG" > $LOCK; peer "echo '$MSG' > $LOCK"
# the rpc-servers stop before the peer's lease goes
trap 'rm -f $LOCK; peer rm -f $LOCK; $W/rpc.sh stop; [ -n "$HOLD" ] && kill $HOLD 2>/dev/null' EXIT
echo "lock taken $(date)"
# stop our own engines if the head node runs out of memory (it runs the servers and the client)
$W/memguard.sh $$ $RUN/weekly.log &

if [ $QUICK = 0 ] && [ $DRY = 0 ]; then
  $W/update.sh $RUN || echo "update.sh reported errors, see updates.txt"
fi
[ -f $W/engines.env ] || fail "no engines.env; run update.sh once by hand"
cp $W/engines.env $RUN/engines.env
cp $W/weights.json $RUN/weights.json 2>/dev/null
source $W/engines.env

MD=${MODELS_DIR:-$W/models}
GGUF=$MD/gguf/Qwen3.8-27B-NVFP4-modelopt.gguf
for f in $GGUF $MD/dflash2-gguf/Qwen3.8-27B-DFlash2-Q8_0.gguf $MD/nvfp4-hf/config.json $MD/dflash2-hf/config.json; do
  [ -e "$f" ] || fail "missing model file $f"
done

# --dry-run: the GPU each node sees under the leases, then a tiny llama-bench through both rpc-servers (CUDA0 each)
if [ $DRY = 1 ]; then
  echo "== dry run: head $(GPU_LOCK_QUIET=1 nvidia-smi -L 2>&1)"
  echo "== dry run: second node $(peer 'GPU_LOCK_QUIET=1 nvidia-smi -L' 2>&1 | grep -v '^\[gpu-lock\]')"
  $W/rpc.sh start $UP_BIN $RUN/logs/dry || echo "rpc-servers did not start"
  $UP_BIN/llama-bench -m $GGUF --rpc $SELF:$RPC_PORT,$PEER:$RPC_PORT -dev RPC0/RPC1 -sm tensor -fa 1 -p 64 -n 16 -r 1 \
    -o md 2> $RUN/logs/dry-bench.err || echo "llama-bench failed, see logs/dry-bench.err"
  $W/rpc.sh stop
  echo "== dry run: head rpc-server: $(grep -h -E 'CUDA0|CUDA devices' $RUN/logs/dry.rpc0.log | tr -s ' ' | tr '\n' ' ')"
  echo "== dry run: second node rpc-server: $(peer "grep -h -E 'CUDA0|CUDA devices' $RUN/logs/dry.rpc1.log" 2>/dev/null | tr -s ' ' | tr '\n' ' ')"
  echo "end $(date)"
  exit 0
fi

# The matrix follows the single Spark's standard profile, held near two hours: one request on four prompts, concurrency
# without speculation at 1, 4 and 16 requests, speculation under concurrency at 4 (and 8 while the run is under
# 1h45m), and a depth sweep. vLLM takes minutes to start on two nodes, so one server per mode serves all its jobs.
LL_ENGINES=${LL_ENGINES:-up fab}; LL_MODES=${LL_MODES:-ar mtp}
T0=$(date +%s)
DSTD=1024,4096,16384,32768; [ $QUICK = 1 ] && DSTD=1024,4096
GEN=512; REPS=2; CONC=1,4,16; ROUNDS=2; [ $QUICK = 1 ] && { GEN=128; REPS=1; CONC=1,4; ROUNDS=1; }
SPEC=(--mode spec --fixed-prefix --gen $GEN --reps $REPS)
CONCA=(--mode conc --long-output --concurrency $CONC --rounds $ROUNDS --prompt-tokens 128 --gen $GEN)
sconc() { local c=4; [ $QUICK = 0 ] && [ $(( $(date +%s) - T0 )) -lt 6300 ] && c=4,8
  echo --mode conc --long-output --concurrency $c --rounds 1 --prompt-tokens 128 --gen $GEN; }

# 1) llama-bench decode and prefill through the two rpc-servers, -sm tensor
for e in $LL_ENGINES; do
  bin=$UP_BIN; [ $e = fab ] && bin=$FAB_BIN
  $W/rpc.sh start $bin $RUN/logs/bench-$e || echo "rpc-servers did not start for llama-bench $e"
  envs=(DUMMY_ENV=0); [ $e = fab ] && envs=(LLAMA_GDN_DEFERRED=0)
  env "${envs[@]}" $bin/llama-bench -m $GGUF --rpc $SELF:$RPC_PORT,$PEER:$RPC_PORT -dev RPC0/RPC1 -sm tensor -fa 1 \
      -p 512 -n 128 -r 3 -o jsonl > $RUN/bench-$e.jsonl 2> $RUN/logs/bench-$e.err || echo "llama-bench $e failed"
  $W/rpc.sh stop
done

# 2) llama.cpp and qvac-fabric: one request per mode (four fixed prompts x reps), then concurrency
for e in $LL_ENGINES; do
  for m in $LL_MODES; do
    $W/run_engine.sh $RUN $e $m spec-$e-$m "${SPEC[@]}"
  done
done
for e in $LL_ENGINES; do
  $W/run_engine.sh $RUN $e ar conc-$e-ar "${CONCA[@]}"
  for m in $LL_MODES; do
    [ $m = ar ] || $W/run_engine.sh $RUN $e $m concspec-$e-$m $(sconc)
  done
done

# 3) vLLM: one server per mode runs the one-request prompts, then its concurrency levels (and, without speculation,
#    the depth sweep)
$W/run_engine.sh $RUN vllm ar spec-vllm-ar "${SPEC[@]}" :: conc-vllm-ar "${CONCA[@]}" :: depth-vllm-ar --depths $DSTD
for m in mtp dflash2; do
  $W/run_engine.sh $RUN vllm $m spec-vllm-$m "${SPEC[@]}" :: concspec-vllm-$m $(sconc)
done

# 4) prefill and decode by depth, llama.cpp and qvac-fabric: one request per prompt length, one-slot server
for e in $LL_ENGINES; do
  $W/run_engine.sh $RUN $e ar depth-$e-ar --depths $DSTD
done
echo "matrix took $(( ($(date +%s) - T0) / 60 )) min"

python3 $W/summarize.py $RUN --status ok || fail "summarize.py failed"
touch $RUN/DONE
echo "end $(date)"
