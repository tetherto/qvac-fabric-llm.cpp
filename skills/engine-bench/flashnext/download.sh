#!/bin/bash
# usage: download.sh   Qwen3.8-Flash-Next GGUFs for llama.cpp and qvac-fabric at the pinned revisions, into FN_MODELS_DIR
# (default ~/models/flash-next): unsloth UD-IQ4_XS (4 shards, 87.2 GiB) + its Q8_0 MTP head, incoai DFlash2 Q8_0.
# Resumable curl, which also works where `hf download` stalls (the Strix box's slow link). Every machine of the
# Flash-Next bench needs these; the Spark pair needs them on both nodes at the same path.
set -u
D=${FN_MODELS_DIR:-$HOME/models/flash-next}
get() { # <repo> <rev> <path> <dest dir>
  local u=https://huggingface.co/$1/resolve/$2/$3 o=$4/$3
  mkdir -p $(dirname $o)
  for i in $(seq 1 20); do curl -sSfL -C - --retry 5 -o $o "$u" && return 0; sleep 30; done; return 1
}
U=unsloth/Qwen3.8-Flash-Next-GGUF; UR=f5d175de2cf7f720d45d6064019a81fcf056e986
I=incoai/Qwen3.8-Flash-Next-DFlash2-GGUF; IR=4f5a39be8f0a9e9a573ac9824251830a8f4096d9
get $I $IR Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf $D/incoai || exit 1
get $U $UR MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf $D/unsloth || exit 1
for n in 1 2 3 4; do get $U $UR UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-0000$n-of-00004.gguf $D/unsloth || exit 1; done
du -sh $D/*; echo DLDONE
