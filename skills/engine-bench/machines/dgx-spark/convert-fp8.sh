#!/bin/bash
# usage: convert-fp8.sh   (CPU only, about 21 GB out; run it once, then update.sh picks the file up)
# Converts the ModelOpt NVFP4 checkpoint into the NVFP4 + FP8 GGUF qvac-fabric runs on the Spark from 2026-11-18
# (FAB_GGUF in engines.env, see update.sh fabric_settings): qvac-fabric's convert_hf_to_gguf --outtype auto keeps the
# FP8 E4M3 attention with its per-tensor scales instead of dequantizing it to Q8_0, the MTP head stays BF16. Uses the
# qvac-fabric checkout update.sh keeps in src/fabric (temp-11739 or newer; the weekly file came from temp-11739 @
# 2aa8dbece) and a venv with its conversion requirements in venvs/convert.
set -u
W=${BENCH_DIR:-$HOME/bench-weekly}; MD=${MODELS_DIR:-$HOME/models/qwen38-27b}
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
SRC=$W/src/fabric; V=$W/venvs/convert
OUT=$MD/gguf/Qwen3.8-27B-NVFP4-fp8-r11739.gguf; LOG=$MD/gguf/convert-fp8.log
[ -f $SRC/convert_hf_to_gguf.py ] || { echo "no qvac-fabric checkout in $SRC: run update.sh first"; exit 1; }
grep -q 'F8_E4M3' $SRC/ggml/include/ggml.h || { echo "$SRC has no FP8 type: update.sh must build a newer temp branch"; exit 1; }
if [ ! -x $V/bin/python ]; then
  uv venv -q -p 3.12 $V && uv pip install -q --python $V/bin/python -r $SRC/requirements/requirements-convert_hf_to_gguf.txt || exit 1
fi
mkdir -p $MD/gguf
echo "start $(date -u), converter $(git -C $SRC log -1 --format='%h %ci')" > $LOG
$V/bin/python $SRC/convert_hf_to_gguf.py $MD/nvfp4-hf --outtype auto --outfile $OUT.tmp >> $LOG 2>&1 \
  && mv $OUT.tmp $OUT && echo "done $(date -u)" >> $LOG || { echo "conversion failed, see $LOG"; exit 1; }
ls -l $OUT
