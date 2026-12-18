#!/bin/bash
# usage: run_engine.sh <run dir> <engine up|fab|sglang|tf> <mode ar|mtp|dflash2> <label> <job args...> [:: <label> <job args...>]...
#   env NP/CTX (server slots and context), DEPTHS="1024 4096 ..." (one depth sweep as the only job)
# Qwen3.8-Flash-Next copy of the 27B bench's run_engine.sh ($BENCH_DIR, default ~/bench-weekly): same jobs, client and
# checks, its own model files (FN_MODELS_DIR, default ~/models/flash-next) and the engines the 27B bench installed.
# Starts the engine's OpenAI-compatible server, sends one unmeasured warm-up request, runs each job (jobs are separated
# by "::") against that one server, appends the results to <run dir>/results.jsonl and stops the server. A job is
# bench_client.py arguments, or "--depths 1024,4096,..." for a depth sweep: one request per prompt length (--mode conc
# --long-output --concurrency 1 --rounds 1 --gen 128; prefill t/s = prompt tokens / time to first token).
# Server sizing: llama.cpp -np 1 -c 16384 for --mode spec, -np 32 -kvu -c 65536 for --mode conc (-np 8 -kvu -c 32768
# with speculation), -np 1 -c 40960 for a depth sweep; SGLang 16 running requests (with speculation 8, env SGL_MAXREQ), 4096-token prefill chunks, a 40960-token context and 2 kernel-build jobs; TensorFold 16 streams
# of 16384 tokens, one of 40960 for a depth sweep.
# Weights: llama.cpp and qvac-fabric run unsloth's UD-IQ4_XS GGUF with unsloth's Q8_0 MTP head and incoai's Q8_0
# DFlash2 GGUF (-md); SGLang and TensorFold run NVIDIA's NVFP4 checkpoint (NVFP4 routed experts, BF16 attention, FP8
# n-gram table), SGLang with incoai's DFlash2. The n-gram (PLE) table, 48 GiB in FP8, does not fit beside the rest in the
# GB10's 121 GiB: SGLang maps it from a sparse file (--ple-offload-backend file) and TensorFold maps it from the shards.
# vLLM is not run here: it keeps the table in pinned memory, the same memory on a GB10 (it runs on the Spark pair).
# For SGLang the drafted and verify counters are read from /metrics before and after each job and appended as a
# "specstats" row. Every failed client call, failed request and failed warm-up adds a row to <run dir>/errors.jsonl
# through client_check.py.
set -u
RUN=$1; ENG=$2; MODE=$3; TAG=$4; shift 3
W=${FN_DIR:-$HOME/bench-flashnext}; LW=${BENCH_DIR:-$HOME/bench-weekly}; PORT=8097
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
# ENGINES_ENV: another engines.env, f.ex. for an A/B of one setting
source ${ENGINES_ENV:-$LW/engines.env}
# bench_client.py takes its default corpus ($BENCH_DIR/corpus/docs) from the 27B bench
export BENCH_DIR=$LW
M=${FN_MODELS_DIR:-$HOME/models/flash-next}
GGUF=$M/unsloth/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
MGGUF=$M/unsloth/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf
DGGUF=$M/incoai/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf
HF=$M/nvfp4-hf
DHF=$M/dflash2-hf
LOG=$RUN/logs/$TAG.srv.log
if [ -n "${DEPTHS:-}" ]; then set -- "$TAG" --depths "$(echo $DEPTHS | tr ' ' ',')"; fi
MULTI=0; case " $* " in *" --mode conc "*) MULTI=1 ;; esac
DEPTHJOB=0; case " $* " in *" --depths "*) DEPTHJOB=1 ;; esac
METRICS=0
# check <label> <client log> <byte offset of this call's output> <exit code> <step> [key=value...] [-- <client args>]
check() { local tag=$1 log=$2 off=$3 rc=$4 step=$5; shift 5
  python3 $LW/client_check.py $RUN/errors.jsonl $log $off $rc $tag "$step" engine=$ENG mode=$MODE srvlog=$LOG "$@"; }
case $ENG in
  up|fab)
    BIN=$UP_BIN; XA=(); XE=()
    # qvac-fabric with the server arguments, draft-length policy and environment update.sh found its tree supports
    # (engines.env); its own GGUF (FAB_GGUF, the 27B's FP8 build) is the 27B's and not used here
    if [ $ENG = fab ]; then BIN=$FAB_BIN; XA=(${FAB_ARGS:-}); XE=(${FAB_ENV:-}); fi
    # -cram 0: no host-RAM prompt cache; -ctxcp 0: no context checkpoints, which would also split prompt batches
    CMD=($BIN/llama-server -m $GGUF -ngl 99 -fa on --host 127.0.0.1 --port $PORT --no-cache-prompt --no-webui -cram 0 -ctxcp 0)
    # speculation under concurrency runs at C <= 8: 8 slots. With 32 the draft model, its cache and the per-slot
    # rollback state on top of the 87 GiB of weights ran the Spark out of memory (memguard, 2026-11-20)
    if [ -n "${NP:-}" ]; then SIZE=(-np $NP -kvu -c ${CTX:-65536})
    elif [ $MULTI = 1 ] && [ $MODE != ar ]; then SIZE=(-np 8 -kvu -c 32768)
    elif [ $MULTI = 1 ]; then SIZE=(-np 32 -kvu -c 65536)
    elif [ $DEPTHJOB = 1 ]; then SIZE=(-np 1 -c 40960)
    else SIZE=(-np 1 -c 16384); fi
    CMD+=("${SIZE[@]}" ${XA[@]+"${XA[@]}"})
    case $MODE in
      mtp) CMD+=(-md $MGGUF -ngld 99 --spec-type draft-mtp --spec-draft-n-max 3) ;;
      dflash2) CMD+=(-md $DGGUF -ngld 99 --spec-type draft-dflash --spec-draft-n-max 7) ;;
    esac
    [ $ENG = fab ] && [ $MODE != ar ] && CMD+=(${FAB_SPEC_ARGS:-})
    ENVS=(); [ $ENG = fab ] && ENVS=(LLAMA_GDN_DEFERRED=${FAB_DEFERRED:-1} ${XE[@]+"${XE[@]}"}) ;;
  sglang)
    # the n-gram table as a file-backed map (SGLang's mode for unified-memory GB10s), under the bench folder
    CMD=($SGL_PY -m sglang.launch_server --model-path $HF --served-model-name fn --host 127.0.0.1 --port $PORT
         --disable-radix-cache --mem-fraction-static ${SGL_MEM:-0.8} --enable-metrics
         --ple-offload-embedding --ple-offload-backend file --ple-offload-dir $W/ple
         --moe-runner-backend flashinfer_cutlass)
    # auto picks trtllm-gen MoE (SM100 only; "no attribute g1_scale_c" on GB10): SGLang maps SM120 to
    # flashinfer_cutlass for modelopt_fp4, but this checkpoint is modelopt_mixed. Its fp8 MTP experts use triton.
    # Memory: the weights take 80 GB of the 121 and leave ~22 GB after the KV pool. Requests are capped at what
    # the matrix sends (16 without speculation; 8 with it, where recurrent state is kept per draft position) and
    # chunks at 4096 tokens. SGL_AUTOTUNE=0 / SGL_PREFILL_GRAPH=0 turn off the start-up FlashInfer autotune and
    # the prefill CUDA graphs if they ever run out of room.
    if [ $MODE = ar ]; then CMD+=(--max-running-requests 16)
    else CMD+=(--max-running-requests ${SGL_MAXREQ:-8}); fi
    CMD+=(--chunked-prefill-size ${SGL_CHUNK:-4096} --context-length 40960)
    [ "${SGL_AUTOTUNE:-1}" = 1 ] || CMD+=(--disable-flashinfer-autotune)
    [ "${SGL_PREFILL_GRAPH:-1}" = 1 ] || CMD+=(--disable-prefill-cuda-graph)
    case $MODE in
      mtp) CMD+=(--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4) ;;
      # blocks of 4, not 8: SGLang's sparse attention for this model (QSA) allows at most its compress ratio (4)
      # tokens per verify step ("Qwen QSA requires speculative_num_draft_tokens <= ... (4)", 2026-11-20)
      dflash2) CMD+=(--speculative-algorithm DFLASH --speculative-draft-model-path $DHF --speculative-dflash-block-size 4) ;;
    esac
    # FlashInfer builds its MoE kernels (fused_moe_120, ~100 nvcc jobs) on the first forward of a new release,
    # after the KV pool: 4 parallel jobs at ~3 GB each ran the Spark under memguard on every start (2026-11-20),
    # so 2 jobs, and a start may take up to 90 min. Same PATH and CUDA_HOME as the pair bench, which shares the
    # venv and kernel cache on this node, so neither sees a changed build command and rebuilds.
    ENVS=(MAX_JOBS=2 PATH=$(dirname $SGL_PY):$PATH CUDA_HOME=/usr/local/cuda); METRICS=1 ;;
  tf)
    # TensorFold's native CUDA engine on the same NVFP4 checkpoint; it maps the n-gram table from the shards and keeps
    # 73 GiB on the GPU. Greedy, thinking off, no retained-prefix cache. MTP = its model MTP head with its default
    # chain (up to 6 drafts while their joint probability stays >= 0.4); no DFlash2 for this model.
    case $MODE in ar) D=(--no-drafts) ;; mtp) D=() ;; *) echo "tf: no $MODE mode"; exit 1 ;; esac
    if [ $DEPTHJOB = 1 ]; then SIZE=(--parallel ${NP:-1} --context ${CTX:-40960})
    else SIZE=(--parallel ${NP:-16} --context ${CTX:-16384}); fi
    CMD=($TF_BIN serve $HF --host 127.0.0.1 --port $PORT --name fn "${SIZE[@]}" --no-thinking --prompt-cache-gib 0
         --temperature 0 ${D[@]+"${D[@]}"})
    ENVS=() ;;
  *) echo "unknown engine $ENG"; exit 1 ;;
esac
MODEL_ARG=(); [ $ENG = sglang -o $ENG = tf ] && MODEL_ARG=(--model fn)
{ printf '%s ' "${ENVS[@]}"; printf '%q ' "${CMD[@]}"; echo; } > $RUN/logs/$TAG.cmd
# own process group, so the whole server tree (vLLM's engine core, SGLang's scheduler) stops together
start_server() {
  # every boot rewrites the table through the weight loader: into a fresh sparse file that takes ~2 min, into the
  # last boot's file it page-faults 4 KiB reads (MADV_RANDOM) and did not finish in 30 min (2026-11-20)
  [ $ENG = sglang ] && rm -f $W/ple/*.bin
  env "${ENVS[@]}" setsid "${CMD[@]}" > $LOG 2>&1 &
  SPID=$!
  up=0
  for i in $(seq 1 $([ $ENG = sglang ] && echo 5400 || echo 1800)); do
    curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && { up=1; break; }
    kill -0 $SPID 2>/dev/null || break
    sleep 1
  done
}
start_server
# SGLang sizes its Mamba state pool from the requests it admits; when 0.8 leaves no KV memory, retry once at 0.85
if [ $up = 0 ] && [ $ENG = sglang ] && grep -q "leave no GPU memory for the KV cache" $LOG; then
  echo "$TAG: SGLang needs more static memory, retrying at --mem-fraction-static 0.85"
  for i in "${!CMD[@]}"; do [ "${CMD[$i]}" = "--mem-fraction-static" ] && CMD[$((i + 1))]=0.85; done
  mv $LOG $LOG.first; printf '%q ' "${CMD[@]}" > $RUN/logs/$TAG.cmd; echo >> $RUN/logs/$TAG.cmd
  sleep 10; start_server
fi

scrape() { # <out file>: the spec-decode counters as JSON
  curl -s -m 30 http://127.0.0.1:$PORT/metrics | python3 -c '
import json, re, sys
want = {"vllm:spec_decode_num_drafts_total": "drafts", "vllm:spec_decode_num_draft_tokens_total": "draft_tokens",
        "vllm:spec_decode_num_accepted_tokens_total": "accepted", "vllm:generation_tokens_total": "gen",
        "sglang:spec_verify_calls_total": "verify", "sglang:generation_tokens_total": "gen"}
out = {}
for line in sys.stdin:
    m = re.match(r"([a-z_:]+)(\{[^}]*\})? ([0-9.eE+-]+)$", line.strip())
    if m and m.group(1) in want:
        out[want[m.group(1)]] = out.get(want[m.group(1)], 0) + float(m.group(3))
print(json.dumps(out))' > $1
}

run_job() { # <label> <bench_client args...>
  local tag=$1; shift
  local clog=$RUN/logs/$tag.client.log off rc i d dl
  echo "== $tag job $(date +%H:%M:%S)"
  [ $METRICS = 1 ] && scrape $RUN/logs/$tag.metrics-pre.json
  if [ "${1:-}" = "--depths" ]; then
    # one client call per depth; the first failure stops the sweep and its row lists the depths not run
    dl=(${2//,/ })
    for i in "${!dl[@]}"; do
      d=${dl[$i]}; off=$(cat $clog 2>/dev/null | wc -c)
      python3 $LW/bench_client.py --url http://127.0.0.1:$PORT --label $tag --out $RUN/results.jsonl ${MODEL_ARG[@]+"${MODEL_ARG[@]}"} \
        --mode conc --long-output --concurrency 1 --rounds 1 --prompt-tokens $d --gen 128 >> $clog 2>&1
      rc=$?
      check $tag $clog $off $rc "depth $d" not_run="${dl[*]:$((i + 1))}"
      [ $rc = 0 ] || { echo "client failed: $tag at depth $d"; tail -3 $clog; break; }
    done
  else
    off=$(cat $clog 2>/dev/null | wc -c)
    python3 ${CLIENT:-$LW/bench_client.py} --url http://127.0.0.1:$PORT --label $tag --out $RUN/results.jsonl ${MODEL_ARG[@]+"${MODEL_ARG[@]}"} "$@" \
      >> $clog 2>&1
    rc=$?
    check $tag $clog $off $rc - -- "$@"
    [ $rc = 0 ] || { echo "client failed: $tag"; tail -3 $clog; }
  fi
  if [ $METRICS = 1 ]; then
    scrape $RUN/logs/$tag.metrics-post.json
    python3 - $RUN/logs/$tag.metrics-pre.json $RUN/logs/$tag.metrics-post.json "$tag" >> $RUN/results.jsonl <<'EOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
d = {k: b.get(k, 0) - a.get(k, 0) for k in b}
print(json.dumps({"mode": "specstats", "label": sys.argv[3], **{k: round(v) for k, v in d.items()}}))
EOF
  fi
}

job=()
if [ $up = 1 ]; then
  echo "== $TAG server up $(date +%H:%M:%S)"
  # one unmeasured request first, so kernels an engine builds or compiles on first use are not timed
  M=""; [ ${#MODEL_ARG[@]} -gt 0 ] && M="\"model\": \"${MODEL_ARG[1]}\", "
  curl -s -m 900 http://127.0.0.1:$PORT/v1/completions -H "Content-Type: application/json" \
    -d "{${M}\"prompt\": \"Here is a detailed history of the printing press, century by century:\\n\\n\", \"max_tokens\": 256, \"temperature\": 0}" \
    > $RUN/logs/$TAG.warmup.json 2>&1 \
    || { rc=$?; echo "warm-up request failed: $TAG"; check $TAG - 0 $rc warm-up "error=warm-up request failed (curl exit $rc)"; }
  for a in "$@" "::"; do
    if [ "$a" = "::" ]; then [ ${#job[@]} -gt 0 ] && run_job "${job[@]}"; job=(); else job+=("$a"); fi
  done
else
  echo "server died: $TAG"; tail -5 $LOG
  for a in "$@" "::"; do
    if [ "$a" = "::" ]; then
      [ ${#job[@]} -gt 0 ] && echo "{\"label\": \"${job[0]}\", \"engine\": \"$ENG\", \"mode\": \"$MODE\", \"step\": \"server start\", \"error\": \"server did not start\"}" >> $RUN/errors.jsonl
      job=()
    else job+=("$a"); fi
  done
fi
kill -TERM -- -$SPID 2>/dev/null
for i in $(seq 1 60); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
kill -KILL -- -$SPID 2>/dev/null; wait $SPID 2>/dev/null
# our own leftovers only (pkill without root cannot touch other users' processes); the brackets keep the patterns
# from matching a shell whose command line merely mentions them
pkill -u $(id -u) -f "llama-server .*--port $PORT|vllm serve[ ]|sglang[.]launch_server|sglang::[a-z]|tensorfold-native[ ]serve" 2>/dev/null
for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:$PORT/ >/dev/null 2>&1 || break; sleep 1; done
sleep 5
