#!/bin/bash
# usage: run_engine.sh <run dir> <engine> <mode> <label> <bench_client args...>   env: NP CTX (llama.cpp slots and context)
#   env SGL_CTX: SGLang's context length (default 65536)
#   env SINGLE="512,4096": instead of bench_client.py, single_server.py: prefill of each size and decode of 128 tokens from
#   llama-server's own timings, written to <run dir>/bench-<engine>.jsonl (llama.cpp builds only)
#   env DEPTHS="1024 4096 ...": instead of one client call, one request per prompt length (depth sweep: prefill t/s
#   = prompt tokens / time to first token, decode t/s at that depth), all from one server start
#   env TF_HF_HOME: the Hugging Face cache with TensorFold's weights (default /Users/Shared/huggingface)
#   engine: up | fab | mlx | sglang | omlx | splash | uzu | tf | mtplx      mode: ar | mtp | dflash2
# Starts the engine's OpenAI-compatible server in that speculative mode from the paths in engines.env, sends one
# unmeasured warm-up request, runs bench_client.py against it, appends the results to <run dir>/results.jsonl
# (summarize.py reads engine and mode back from labels <kind>-<engine>-<mode>) and stops the server.
# A mode an engine does not support is an error. Every failed client call (each failed depth step on its own), every
# request that failed inside a concurrency level and a failed warm-up add a row to <run dir>/errors.jsonl through
# client_check.py: label, step, reason ("error") and time, which summarize.py copies into summary.json.
set -u
RUN=$1; ENG=$2; MODE=$3; TAG=$4; shift 4
W=${BENCH_DIR:-$HOME/bench-weekly}; PORT=8098
# ENGINES_ENV: use another engines.env (for example a past run's copy, to add results with the same builds)
source ${ENGINES_ENV:-$W/engines.env}
MODELS=${MODELS_DIR:-/Users/shared/models/mlx-vs-llama}
Q0=$MODELS/gguf/Qwen3.8-27B-Q4_0-pure.gguf
QD=$MODELS/gguf/Qwen3.8-27B-DFlash2-Q4_0.gguf
X=$MODELS/mlx/Qwen3.8-27B-4bit
XD=$MODELS/hf/Qwen3.8-27B-DFlash2
# Uzu: Mirai's 4-bit Qwen3.8-27B-M (its own format); the DFlash2 drafter lives in speculator/, and the -nospec folder
# holds APFS clones of the same files without it. Revision 51a4664b (2026-11-19) since 2026-11-25: Uzu 0.7.3 cannot read
# the 10-28 files ("data did not match any variant of untagged enum AnyModelConfig")
U=$MODELS/uzu/Qwen3.8-27B-M-r51a4
UA=$MODELS/uzu/Qwen3.8-27B-M-r51a4-nospec
# MTPLX: Youssofal's Bare Speed pack, flat MLX 4-bit g64 (the other MLX engines' quantization; its own shards, vision
# tower in a separate file) with the model's MTP head (mtp.safetensors), revision b59d7002
MP=$MODELS/mtplx/Qwen3.8-27B-MTPLX-Bare-Speed
LOG=$RUN/logs/$TAG.srv.log
MODEL_ARG=()
# CHAT=(--chat) for servers that only have /v1/chat/completions
CHAT=()
unsupported() { echo "unsupported: $ENG $MODE"; echo "{\"label\": \"$TAG\", \"engine\": \"$ENG\", \"mode\": \"$MODE\", \"step\": \"server start\", \"error\": \"mode not supported\"}" >> $RUN/errors.jsonl; exit 1; }
# check <client log> <byte offset of this call's output> <exit code> <step> [key=value...] [-- <client args>]
check() { local log=$1 off=$2 rc=$3 step=$4; shift 4
  python3 $W/client_check.py $RUN/errors.jsonl $log $off $rc $TAG "$step" engine=$ENG mode=$MODE srvlog=$LOG "$@"; }
CLOG=$RUN/logs/$TAG.client.log
case $ENG in
  up|fab)
    BIN=$UP_BIN; [ $ENG = fab ] && BIN=$FAB_BIN
    SPEC=()
    case $MODE in
      ar) ;;
      mtp) SPEC=(--spec-type draft-mtp --spec-draft-n-max 3) ;;
      dflash2) SPEC=(-md $QD -ngld 99 --spec-type draft-dflash --spec-draft-n-max 7) ;;
      *) unsupported ;;
    esac
    # qvac-fabric: deferred recurrent-state commit for speculative decoding (no effect without speculation).
    # -cram 0 turns off the host-RAM prompt cache (and the idle-slot saving that needs it), -ctxcp 0 the per-slot
    # context checkpoints: both copy state around requests and would skew the timings.
    # FAB_ARGS (engines.env): extra qvac-fabric server flags, the Core ML FFN sidecar
    XA=(); [ $ENG = fab ] && XA=(${FAB_ARGS:-})
    LLAMA_GDN_DEFERRED=1 $BIN/llama-server -m $Q0 -ngl 99 -fa on --port $PORT --no-cache-prompt -cram 0 -ctxcp 0 --no-webui \
        -np ${NP:-32} -kvu -c ${CTX:-65536} ${SPEC[@]+"${SPEC[@]}"} ${XA[@]+"${XA[@]}"} > $LOG 2>&1 & ;;
  mlx)
    [ $MODE = ar ] || unsupported
    $MLX_PY -m mlx_lm.server --model $X --port $PORT --max-tokens 4096 > $LOG 2>&1 & ;;
  sglang)
    [ $MODE = ar ] || unsupported
    ( cd $SGL_DIR && SGLANG_USE_MLX=1 exec .venv/bin/python -m sglang.launch_server --model-path $X --served-model-name q27 \
        --disable-cuda-graph --disable-radix-cache --mamba-radix-cache-strategy no_buffer --context-length ${SGL_CTX:-65536} \
        --host 127.0.0.1 --port $PORT ) > $LOG 2>&1 &
    MODEL_ARG=(--model q27) ;;
  omlx)
    # each mode has its own base path; model_settings.json there enables DFlash2 or the MTP drafter
    case $MODE in ar) BASE=$W/omlx-base ;; mtp) BASE=$W/omlx-base-mtp ;; dflash2) BASE=$W/omlx-base-dflash ;; *) unsupported ;; esac
    mkdir -p $W/omlx-models $BASE && ln -sfn $X $W/omlx-models/Qwen3.8-27B-4bit
    if [ ! -f $BASE/model_settings.json ]; then
      case $MODE in
        mtp) S='"vlm_mtp_enabled": true, "vlm_mtp_draft_model": "'$MODELS/mlx/Qwen3.8-27B-MTP-4bit'", "vlm_mtp_draft_block_size": 3' ;;
        dflash2) S='"dflash_enabled": true, "dflash_draft_model": "'$XD'"' ;;
        *) S= ;;
      esac
      echo '{"version": 1, "models": {"Qwen3.8-27B-4bit": {'"$S"'}}}' > $BASE/model_settings.json
    fi
    $OMLX_DIR/.venv/bin/omlx serve --model-dir $W/omlx-models --base-path $BASE --port $PORT --no-cache \
        --max-concurrent-requests 16 > $LOG 2>&1 &
    MODEL_ARG=(--model Qwen3.8-27B-4bit) ;;
  splash)
    # Splash always decodes with its DFlash2 draft
    [ $MODE = dflash2 ] || unsupported
    # prepare_local_model is cheap after the first call and must be redone after an upgrade
    SM=$(cd $SPLASH_DIR && PYTHONPATH=$SPLASH_DIR python/bin/python3 -P -c "
from install.local import prepare_local_model
print(prepare_local_model('$X', draft='$XD', language_only=True))" 2> $RUN/logs/$TAG.prepare.err | tail -1)
    [ -d "$SM" ] || { echo "splash prepare failed: $TAG"; tail -3 $RUN/logs/$TAG.prepare.err
      check $RUN/logs/$TAG.prepare.err 0 1 "server start" "error=splash prepare failed: $(tail -1 $RUN/logs/$TAG.prepare.err | cut -c1-200)"; exit 1; }
    # SPLASH_CONC: requests Splash runs at once (--max-concurrent-requests: default 4, maximum 8; weekly.sh step 2 asks
    # for 8 since 2026-11-28). Releases without the option (1.7.0 and older) keep their own count, so it is passed only
    # when the installed release has it
    SC=(); [ -n "${SPLASH_CONC:-}" ] && grep -q -- '"--max-concurrent-requests"' $SPLASH_DIR/server/serve_options.py 2>/dev/null \
      && SC=(--max-concurrent-requests $SPLASH_CONC)
    ( cd $SPLASH_DIR && PYTHONPATH=$SPLASH_DIR exec python/bin/python3 -P -m server.server "$SM" --model mlx-community/Qwen3.8-27B-4bit \
        --binary $SPLASH_DIR/engine/splash --port $PORT --kv-format bf16 --max-cache-disk 0 --idle-release off --no-webui \
        ${SC[@]+"${SC[@]}"} ) > $LOG 2>&1 &
    MODEL_ARG=(--model mlx-community/Qwen3.8-27B-4bit) ;;
  uzu)
    # uzu_server.py: the CLI server's behaviour on Mirai's Python package (the CLI needs a macOS keychain to start, see
    # its docstring); one chat session behind a lock, so concurrent requests queue, reset on every request. No
    # speculation: Mirai's drafter (speculator/ in $U) only has tree shapes for M5/M6 chips, so the engine leaves it off
    # on the M3 Ultra, and a copied M5 Ultra shape crashes the drafter's load (0.6.13: "Weaver MLP does not support
    # input Hadamard factors"). The ar folder has no speculator/ at all.
    # Revision 51a4664b's speculator/shapes.json has a "default" shape besides M5/M6: dflash2 serves the folder with the
    # drafter (tried 2026-11-25)
    case $MODE in ar) UM=$UA ;; dflash2) UM=$U ;; *) unsupported ;; esac
    $UZU_PY $W/uzu_server.py --model $UM --port $PORT > $LOG 2>&1 &
    CHAT=(--chat) ;;
  tf)
    # TensorFold on its own MLX 4-bit build with the z-lab DFlash2 drafter, from a shared Hugging Face cache. ar turns
    # its default prompt-copy drafts off; with DFlash2 they stay on beside the drafter. Never run `tensorfold benchmark`:
    # it uploads results
    case $MODE in ar) D=(--no-drafts) ;; dflash2) D=(--drafter z-lab/Qwen3.8-27B-DFlash2) ;; *) unsupported ;; esac
    HF_HOME=${TF_HF_HOME:-/Users/Shared/huggingface} $TF_BIN serve TensorFold/Qwen3.8-27B-MLX-4bit --port $PORT --name q27 \
        --parallel ${NP:-16} --context ${CTX:-16384} --no-thinking --no-update-check --prompt-cache-gib 0 --temperature 0 \
        "${D[@]}" > $LOG 2>&1 &
    MODEL_ARG=(--model q27) ;;
  mtplx)
    # MTPLX (since 2026-11-28): ar = --no-mtp, mtp = its native MTP with the pack's own head; no DFlash2. Its default
    # scheduler serves one request at a time and queues the rest. In the 2026-11-25 smoke --scheduler-mode ar_batch queued
    # the same way, and mtp_batch is refused ("serves the Qwen 3.6 35B-A3B packs only, and this model is qwen3_5"), so
    # concurrent levels queue like Uzu's. --ssd-session-cache off: no prompt cache kept between requests
    case $MODE in ar) G=(--no-mtp) ;; mtp) G=(--mtp) ;; *) unsupported ;; esac
    $MTPLX_BIN serve --model $MP --port $PORT --no-auth --yes --model-id q27 --ssd-session-cache off --no-stats-footer \
        ${MTPLX_EXTRA:-} "${G[@]}" > $LOG 2>&1 &
    MODEL_ARG=(--model q27) ;;
  *) echo "unknown engine $ENG"; exit 1 ;;
esac
SPID=$!
up=0
for i in $(seq 1 900); do
  curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && { up=1; break; }
  kill -0 $SPID 2>/dev/null || break
  sleep 1
done
[ $ENG = splash ] && [ $up = 1 ] && for i in $(seq 1 300); do curl -sf http://127.0.0.1:$PORT/ready >/dev/null 2>&1 && break; sleep 1; done
if [ $up = 1 ]; then
  echo "== $TAG server up $(date +%H:%M:%S)"
  # one unmeasured request first, so kernels an engine builds on first use (oMLX 0.7.1 does) are not timed
  M=""; [ ${#MODEL_ARG[@]} -gt 0 ] && M="\"model\": \"${MODEL_ARG[1]}\", "
  WP="Here is a detailed history of the printing press, century by century:\\n\\n"
  WU=/v1/completions; WB="{${M}\"prompt\": \"$WP\", \"max_tokens\": 256, \"temperature\": 0}"
  [ ${#CHAT[@]} -gt 0 ] && { WU=/v1/chat/completions
    WB="{${M}\"messages\": [{\"role\": \"user\", \"content\": \"$WP\"}], \"chat_template_kwargs\": {\"enable_thinking\": false}, \"max_tokens\": 256, \"temperature\": 0}"; }
  curl -s -m 600 http://127.0.0.1:$PORT$WU -H "Content-Type: application/json" -d "$WB" \
    > $RUN/logs/$TAG.warmup.json 2>&1 \
    || { rc=$?; echo "warm-up request failed: $TAG"; check - 0 $rc warm-up "error=warm-up request failed (curl exit $rc)"; }
  if [ -n "${SINGLE:-}" ]; then
    python3 $W/single_server.py --url http://127.0.0.1:$PORT --out $RUN/bench-$ENG.jsonl --label $TAG --errors $RUN/errors.jsonl \
      --sizes $SINGLE > $CLOG 2>&1 || echo "client failed: $TAG"
  elif [ -n "${DEPTHS:-}" ]; then
    # one client call per depth; the first failure stops the sweep and its row lists the depths not run
    DL=($DEPTHS)
    for i in "${!DL[@]}"; do
      d=${DL[$i]}; off=$(cat $CLOG 2>/dev/null | wc -c)
      python3 $W/bench_client.py --url http://127.0.0.1:$PORT --label $TAG --out $RUN/results.jsonl ${MODEL_ARG[@]+"${MODEL_ARG[@]}"} \
        ${CHAT[@]+"${CHAT[@]}"} --mode conc --long-output --concurrency 1 --rounds 1 --prompt-tokens $d --gen 128 >> $CLOG 2>&1
      rc=$?
      check $CLOG $off $rc "depth $d" not_run="${DL[*]:$((i + 1))}"
      [ $rc = 0 ] || { echo "client failed: $TAG at depth $d"; break; }
    done
  else
    python3 $W/bench_client.py --url http://127.0.0.1:$PORT --label $TAG --out $RUN/results.jsonl ${MODEL_ARG[@]+"${MODEL_ARG[@]}"} \
      ${CHAT[@]+"${CHAT[@]}"} "$@" > $CLOG 2>&1
    rc=$?
    check $CLOG 0 $rc - -- "$@"
    [ $rc = 0 ] || echo "client failed: $TAG"
  fi
else
  echo "server died: $TAG"; tail -5 $LOG
  echo "{\"label\": \"$TAG\", \"engine\": \"$ENG\", \"mode\": \"$MODE\", \"step\": \"server start\", \"error\": \"server did not start\"}" >> $RUN/errors.jsonl
fi
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
# oMLX renames its process to omlx-server, so match both names
pkill -f "sglang.launch_server|omlx serve|omlx-server|mlx_lm.server|splash-[0-9.]+-arm64-macos26/|$W/uzu_server.py|$W/engines/tensorfold-.*serve|$W/venvs/mtplx-[0-9.]+/bin/mtplx serve" 2>/dev/null
pkill -f "llama-server(-coreml)? .*--port $PORT" 2>/dev/null
sleep 6
