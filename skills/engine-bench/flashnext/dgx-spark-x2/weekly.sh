#!/bin/bash
# Weekly Qwen3.8-Flash-Next benchmark of one model split over two DGX Sparks (spark-1ff6 + spark-d9ca by default, direct
# ConnectX-7 cable): llama.cpp master and qvac-fabric over RPC with -sm tensor, against vLLM and SGLang with tensor
# parallel 2. cron on the head node runs it right after the 27B pair bench ($BENCH_DIR/weekly.sh), in the same crontab
# line, with the engines that run installed (this folder's engines.env sources $BENCH_DIR/engines.env). Writes
# runs/<date>/summary.json, which a scheduled Claude task publishes to the "2x DGX Spark Flash-Next Bench" dashboard,
# and marks the run with DONE or FAILED. As in the 27B pair bench, qvac-fabric runs with its deferred gated delta net
# commit off and DFlash2 is left out for llama.cpp and qvac-fabric (the draft shares the target's lm_head, which -sm
# tensor splits).
#   weekly.sh --after-pair  as cron calls it: only on a Saturday (Zurich) whose 27B pair run has a DONE or FAILED marker
#                           and that has no Flash-Next run yet
#   weekly.sh               full run now
#   weekly.sh --quick       pipeline test: 128-token outputs, one rep, C = 1,4
#   weekly.sh --dry-run     lease check: takes both nodes' GPUs and runs a tiny llama-bench through both rpc-servers
# GPUs: both Sparks run gpu-lock since 2026-11-13 (admin-installed; gpu-run, gpu-status): a GPU is usable only under a
# lease, a GPU not leased to this user is invisible to CUDA and nvidia-smi. The run waits until gpu-busy.sh finds both
# nodes free, then runs again as the inner run (BENCH_INNER=1) under `gpu-run` (this node's lease: every process of the
# run carries it), and the inner run leases the second node's GPU through gpu-hold.sh over ssh for as long as it lives. A
# lease not granted within 10 minutes (exit 75) sends it back to waiting; the 6-hour limit covers both.
set -u
W=${FN_DIR:-$HOME/bench-pair-fn}; PW=${BENCH_DIR:-$HOME/bench-pair}
source $PW/pair.conf
# rpc.sh and the lease helpers work from the 27B pair bench
export BENCH_DIR=$PW
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
# cron sets no USER (runs of 2026-10-31 and 11-07 died on it)
export USER=${USER:-$(id -un)}
ARG=${1:-}
if [ "$ARG" = "--after-pair" ]; then
  d=$(TZ=Europe/Zurich date +%F)
  [ "$(TZ=Europe/Zurich date +%u)" = "6" ] || exit 0
  [ -e $PW/runs/$d/DONE -o -e $PW/runs/$d/FAILED ] || exit 0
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
  # wait for the bench lock and for other GPU work on either node (any user, gpu-lock leases included), at most 6
  # hours; never touch other users' processes
  gpu_busy() { $PW/gpu-busy.sh $LOCK ${EXTRA_LOCKS:-} || peer "$PW/gpu-busy.sh $LOCK ${EXTRA_LOCKS:-}"; }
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
# the second node's lease: gpu-hold.sh under gpu-run there. Its ssh connection reads from a loop that ends when this script
# ends, so the holder gets EOF and the lease ends with the run even if this script is killed; the EXIT trap ends it at
# once.
HOLD=""; HOLD_LOG=$RUN/logs/peer-lease.log
trap '[ -n "$HOLD" ] && kill $HOLD 2>/dev/null' EXIT
if peer "test -x /usr/local/bin/gpu-run" 2>/dev/null; then
  ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=60 $PEER_SSH "/usr/local/bin/gpu-run -n 1 --timeout 600 -- $PW/gpu-hold.sh" \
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
MSG="$USER 2x Spark Flash-Next weekly bench ($([ $DRY = 1 ] && echo dry-run || { [ $QUICK = 1 ] && echo quick || echo full; })) since $(date +%H:%M) $(date +%Z)"
echo "$MSG" > $LOCK; peer "echo '$MSG' > $LOCK"
# the rpc-servers stop before the peer's lease goes
trap 'rm -f $LOCK; peer rm -f $LOCK; $PW/rpc.sh stop; [ -n "$HOLD" ] && kill $HOLD 2>/dev/null' EXIT
echo "lock taken $(date)"
# stop our own engines if the head node runs out of memory (it runs the servers and the client)
$PW/memguard.sh $$ $RUN/weekly.log &

# SGLang, which the 27B pair bench does not install: the latest PyPI release on both nodes (venvs/sglang-<version>,
# venvs/sglang points at it); a failed install keeps the one before
if [ $DRY = 0 ]; then
  v=$($W/install-sglang.sh 2> $RUN/logs/install-sglang.err | tail -1) && pv=$(peer "FN_DIR=$W $W/install-sglang.sh $v" 2>> $RUN/logs/install-sglang.err | tail -1) \
    && [ "$pv" = "$v" ] && echo "SGLang $v on both nodes" || echo "SGLang update failed, see logs/install-sglang.err"
fi
[ -f $W/engines.env ] || fail "no engines.env (the 27B pair bench installs the engines)"
# engines.env sources the 27B pair's and adds SGLang: write the resolved values (summarize.py reads plain lines)
( source $W/engines.env; for v in UP_BIN UP_VER FAB_BIN FAB_VER VLLM_PY VLLM_VER SGL_PY SGL_VER; do echo "$v='${!v:-}'"; done ) \
  > $RUN/engines.env
cp $W/weights.json $RUN/weights.json 2>/dev/null
source $W/engines.env

MD=${FN_MODELS_DIR:-$HOME/models/flash-next}
GGUF=$MD/unsloth/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
FILES="$MD/unsloth/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-0000[1-4]-of-00004.gguf $MD/unsloth/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf $MD/incoai/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf $MD/nvfp4-hf/config.json $MD/dflash2-hf/config.json"
# the same files on both nodes (vLLM and SGLang rank 1 load the checkpoint on the second node)
for f in $FILES; do [ -e "$f" ] || fail "missing model file $f"; done
peer "for f in $FILES; do [ -e \$f ] || echo \$f; done" | grep -v '^\[gpu-lock\]' | grep . && fail "model files missing on the second node"

# --dry-run: the GPU each node sees under the leases, then a tiny llama-bench through both rpc-servers (CUDA0 each)
if [ $DRY = 1 ]; then
  echo "== dry run: head $(GPU_LOCK_QUIET=1 nvidia-smi -L 2>&1)"
  echo "== dry run: second node $(peer 'GPU_LOCK_QUIET=1 nvidia-smi -L' 2>&1 | grep -v '^\[gpu-lock\]')"
  $PW/rpc.sh start $UP_BIN $RUN/logs/dry || echo "rpc-servers did not start"
  $UP_BIN/llama-bench -m $GGUF --rpc $SELF:$RPC_PORT,$PEER:$RPC_PORT -dev RPC0/RPC1 -sm tensor -fa 1 -p 64 -n 16 -r 1 \
    -o md 2> $RUN/logs/dry-bench.err || echo "llama-bench failed, see logs/dry-bench.err"
  $PW/rpc.sh stop
  echo "== dry run: head rpc-server: $(grep -h -E 'CUDA0|CUDA devices' $RUN/logs/dry.rpc0.log | tr -s ' ' | tr '\n' ' ')"
  echo "== dry run: second node rpc-server: $(peer "grep -h -E 'CUDA0|CUDA devices' $RUN/logs/dry.rpc1.log" 2>/dev/null | tr -s ' ' | tr '\n' ' ')"
  echo "end $(date)"
  exit 0
fi

# The matrix follows the 27B pair bench: one request on four prompts, concurrency without speculation at 1, 4 and 16
# requests, speculation under concurrency at 4 (and 8 while the run is under 1h45m), and a depth sweep. vLLM and SGLang
# take minutes to start on two nodes, so one server per mode serves all its jobs.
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
  $PW/rpc.sh start $bin $RUN/logs/bench-$e || echo "rpc-servers did not start for llama-bench $e"
  envs=(DUMMY_ENV=0); [ $e = fab ] && envs=(LLAMA_GDN_DEFERRED=0)
  env "${envs[@]}" $bin/llama-bench -m $GGUF --rpc $SELF:$RPC_PORT,$PEER:$RPC_PORT -dev RPC0/RPC1 -sm tensor -fa 1 \
      -p 512 -n 128 -r 3 -o jsonl > $RUN/bench-$e.jsonl 2> $RUN/logs/bench-$e.err || echo "llama-bench $e failed"
  $PW/rpc.sh stop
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
    [ $m = ar ] && continue
    # a mode whose one-request job was skipped (its server cannot load the draft) is skipped here too
    if grep -q "\"spec-$e-$m\"" $RUN/skipped.jsonl 2>/dev/null; then
      grep "\"spec-$e-$m\"" $RUN/skipped.jsonl | head -1 | sed "s/spec-$e-$m/concspec-$e-$m/" >> $RUN/skipped.jsonl; continue
    fi
    $W/run_engine.sh $RUN $e $m concspec-$e-$m $(sconc)
  done
done

# 3) vLLM and SGLang: one server per mode runs the one-request prompts, then its concurrency levels (and, without
#    speculation, the depth sweep). SV_ENGINES changes this part of the matrix.
for e in ${SV_ENGINES:-vllm sglang}; do
  $W/run_engine.sh $RUN $e ar spec-$e-ar "${SPEC[@]}" :: conc-$e-ar "${CONCA[@]}" :: depth-$e-ar --depths $DSTD
  for m in mtp dflash2; do
    $W/run_engine.sh $RUN $e $m spec-$e-$m "${SPEC[@]}" :: concspec-$e-$m $(sconc)
  done
done

# 4) prefill and decode by depth, llama.cpp and qvac-fabric: one request per prompt length, one-slot server
for e in $LL_ENGINES; do
  $W/run_engine.sh $RUN $e ar depth-$e-ar --depths $DSTD
done
echo "matrix took $(( ($(date +%s) - T0) / 60 )) min"

python3 $W/summarize.py $RUN --status ok || fail "summarize.py failed"
touch $RUN/DONE
echo "end $(date)"
