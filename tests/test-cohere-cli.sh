#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 ]]; then
    echo "Usage: $0 BIN_DIR DECODER ENCODER TOKENIZER AUDIO_30_SECONDS" >&2
    exit 2
fi

bin=$1 decoder=$2 encoder=$3 tokenizer=$4 audio=$5
args=(-m "$decoder" --mmproj "$encoder" --audio "$audio" -p '<__media__>' --jinja --temp 0 -n 1 -sys '<|verbatim|><|en|>')
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
log="$scratch/cli.log"

status=0
"$bin/cohere-cli" "$decoder" "$encoder" "$tokenizer" "$audio" en verbatim --reference-file >"$log" 2>&1 || status=$?
if [[ $status != 2 ]] || ! grep -q -- '--reference-file requires a path' "$log"; then
    cat "$log" >&2
    exit 1
fi

status=0
"$bin/cohere-cli" --device >"$log" 2>&1 || status=$?
if [[ $status != 2 ]] || ! grep -q -- '--device requires a name' "$log"; then
    cat "$log" >&2
    exit 1
fi

status=0
"$bin/cohere-cli" --cpu --device --json "$decoder" "$encoder" "$tokenizer" "$audio" en verbatim >"$log" 2>&1 || status=$?
if [[ $status != 2 ]] || ! grep -q -- '--device requires a name' "$log"; then
    cat "$log" >&2
    exit 1
fi

status=0
"$bin/cohere-cli" --device NoSuchDevice "$decoder" "$encoder" "$tokenizer" "$audio" en verbatim >"$log" 2>&1 || status=$?
if [[ $status != 1 ]] || ! grep -q 'unknown device NoSuchDevice, available: ' "$log"; then
    cat "$log" >&2
    exit 1
fi

status=0
"$bin/cohere-cli" --coreml-ffn-cache "" >"$log" 2>&1 || status=$?
if [[ $status != 1 ]] || ! grep -q -- '--coreml-ffn-cache requires a directory' "$log"; then
    cat "$log" >&2
    exit 1
fi

status=0
"$bin/llama-mtmd-cli" "${args[@]}" -ub 256 >"$log" 2>&1 || status=$?
if [[ $status != 1 ]] || ! grep -q 'requires a microbatch of at least 375 tokens (-ub 375), configured 256' "$log"; then
    cat "$log" >&2
    exit 1
fi
"$bin/llama-mtmd-cli" "${args[@]}" -ub 375

for lang in ja zh; do
    "$bin/cohere-cli" --json "$decoder" "$encoder" "$tokenizer" "$audio" "$lang" verbatim '東京𠮷野' |
        jq -e '.[0].words | (map(.text) | join("") == "東京𠮷野") and any(.[]; .text == "𠮷" and .start < .end)'
done

ffmpeg -nostdin -loglevel error -stream_loop 13 -i "$audio" -ar 16000 -ac 1 "$scratch/long.wav"
status=0
"$bin/cohere-cli" --json "$decoder" "$encoder" "$tokenizer" "$scratch/long.wav" en verbatim "Test" >"$log" 2>&1 || status=$?
if [[ $status != 1 ]] || ! grep -q 'exceeds the 256 MiB CTC logit budget' "$log"; then
    cat "$log" >&2
    exit 1
fi
