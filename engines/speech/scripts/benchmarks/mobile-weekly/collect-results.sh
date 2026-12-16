#!/usr/bin/env bash
set -euo pipefail

readonly RESULTS_ARCHIVE_PATTERN="*speech-bench-results.tar.gz"

usage() {
  echo "usage: collect-results.sh --from DIR --out DIR   (merges every shard archive under --from into DIR/<machine>/)" >&2
}

parse_arguments() {
  FROM=""
  OUT=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --from) FROM="$2"; shift 2 ;;
      --out) OUT="$2"; shift 2 ;;
      *) usage; exit 2 ;;
    esac
  done
  [ -d "$FROM" ] && [ -n "$OUT" ] || { usage; exit 2; }
}

shard_archives() { find "$FROM" -type f -name "$RESULTS_ARCHIVE_PATTERN" | sort; }

copy_once() {
  if [ -f "$1" ] && [ ! -e "$2" ]; then cp "$1" "$2"; fi
}

merge_pins() {
  local shard="$1" merged="$2"
  if [ ! -e "$merged" ]; then cp "$shard" "$merged"; return 0; fi
  jq -s '.[0] + {models: (.[0].models + .[1].models | unique_by(.name))}' "$merged" "$shard" > "$merged.next"
  mv "$merged.next" "$merged"
}

merge_run_record() {
  local shard="$1" merged="$2"
  if [ ! -e "$merged" ]; then cp "$shard" "$merged"; return 0; fi
  jq -s '.[0] + {started: ([.[].started] | min), finished: ([.[].finished] | max),
    families: ([.[].families | select(. != "")] | join(",")),
    requested_families: ([.[].requested_families | select(. != "")] | join(","))}' "$merged" "$shard" > "$merged.next"
  mv "$merged.next" "$merged"
}

shard_count() { find "$1/logs" -mindepth 1 -maxdepth 1 -type d 2> /dev/null | wc -l | tr -d ' '; }

merge_shard() {
  local shard="$1" machine destination
  machine="$(jq -r '.machine' "$shard/run.json")"
  destination="$OUT/$machine"
  mkdir -p "$destination/results" "$destination/logs/shard-$(( $(shard_count "$destination") + 1 ))"
  cp -R "$shard/results/." "$destination/results/"
  cp -R "$shard/logs/." "$destination/logs/shard-$(shard_count "$destination")/"
  copy_once "$shard/machine.json" "$destination/machine.json"
  copy_once "$shard/families.json" "$destination/families.json"
  merge_pins "$shard/pins.json" "$destination/pins.json"
  merge_run_record "$shard/run.json" "$destination/run.json"
}

merge_archive() {
  local archive="$1" work
  work="$(mktemp -d)"
  tar -xzf "$archive" -C "$work"
  merge_shard "$work"
  rm -rf "$work"
}

merge_archives() {
  local archive
  while IFS= read -r archive; do merge_archive "$archive"; done < <(shard_archives)
}

main() {
  parse_arguments "$@"
  [ -n "$(shard_archives)" ] || { echo "collect-results.sh: no shard archive under $FROM" >&2; exit 1; }
  mkdir -p "$OUT"
  merge_archives
}

main "$@"
