#!/usr/bin/env bash
set -euo pipefail

readonly RESULTS_ARCHIVE_PATTERN="*speech-bench-results.tar.gz"
readonly INCOMPLETE_STATUS="incomplete"

usage() {
  cat <<USAGE >&2
usage: collect-results.sh --from DIR --out DIR [--plan FILE --families-json FILE]
  Merges every shard archive under --from into DIR/<machine>/. An archive that cannot be read is reported and left out.
  --plan           the shard matrix from plan-shards.sh. A planned shard without an archive keeps its cells in the
                   results with status $INCOMPLETE_STATUS, and is listed under missing_shards in run.json
  --families-json  the family specs for a phone none of whose shards returned (required with --plan)
USAGE
}

parse_arguments() {
  FROM=""
  OUT=""
  PLAN=""
  FAMILIES_JSON=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --from) FROM="$2"; shift 2 ;;
      --out) OUT="$2"; shift 2 ;;
      --plan) PLAN="$2"; shift 2 ;;
      --families-json) FAMILIES_JSON="$2"; shift 2 ;;
      *) usage; exit 2 ;;
    esac
  done
  [ -d "$FROM" ] && [ -n "$OUT" ] || { usage; exit 2; }
  [ -z "$PLAN" ] || { [ -f "$PLAN" ] && [ -f "$FAMILIES_JSON" ]; } || { usage; exit 2; }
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

shard_record() { jq '. + {returned_shards: [.requested_families], missing_shards: []}' "$1"; }

merge_run_record() {
  local shard="$1" merged="$2"
  if [ ! -e "$merged" ]; then shard_record "$shard" > "$merged"; return 0; fi
  shard_record "$shard" | jq -s '.[0] + {started: ([.[].started] | min), finished: ([.[].finished] | max),
    families: ([.[].families | select(. != "")] | join(",")),
    requested_families: ([.[].requested_families | select(. != "")] | join(",")),
    returned_shards: (.[0].returned_shards + .[1].returned_shards)}' "$merged" - > "$merged.next"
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

unpack_archive() { tar -xzf "$1" -C "$2" 2> /dev/null && jq -e '.machine | type == "string"' "$2/run.json" > /dev/null 2>&1; }

merge_archive() {
  local archive="$1" work
  work="$(mktemp -d)"
  if unpack_archive "$archive" "$work"; then merge_shard "$work"
  else echo "collect-results.sh: $archive cannot be read as a results archive; its shard counts as missing" >&2; fi
  rm -rf "$work"
}

merge_archives() {
  local archive
  while IFS= read -r archive; do merge_archive "$archive"; done < <(shard_archives)
}

split_list() { echo "$1" | tr ',' '\n' | sed '/^$/d'; }

row_field() { echo "$1" | jq -r --arg key "$2" '.[$key] // empty'; }

planned_shards() { jq -c '.[]' "$PLAN"; }

shard_returned() {
  jq -e --arg families "$(row_field "$1" families)" '.returned_shards | index($families) != null' \
    "$OUT/$(row_field "$1" machine)/run.json" > /dev/null 2>&1
}

start_machine_without_results() {
  local row="$1" destination="$OUT/$(row_field "$1" machine)"
  [ ! -e "$destination/run.json" ] || return 0
  mkdir -p "$destination/results" "$destination/logs"
  cp "$FAMILIES_JSON" "$destination/families.json"
  echo "$row" | jq '{hostname: .machine, os: .platform, device: {model: .model}}' > "$destination/machine.json"
  echo "$row" | jq --arg now "$(date -u +%Y-%m-%dT%H:%M:%SZ)" '{machine, started: $now, finished: $now, backends,
    requested_families: "", families: "", skipped_cells: .skip_cells, returned_shards: [], missing_shards: []}' > "$destination/run.json"
}

write_incomplete_cell() {
  local directory="$1" family="$2" backend="$3" shard="$4"
  mkdir -p "$directory"
  jq -n --arg family "$family" --arg backend "$backend" --arg status "$INCOMPLETE_STATUS" \
    --arg notes "shard $shard returned no results from Device Farm" \
    '{family: $family, model: $family, backend: $backend, runs: 0, status: $status, notes: $notes}' > "$directory/$family.json"
}

write_incomplete_backend() {
  local row="$1" backend="$2" family
  for family in $(split_list "$(row_field "$row" families)"); do
    write_incomplete_cell "$OUT/$(row_field "$row" machine)/results/$backend" "$family" "$backend" "$(row_field "$row" shard)"
  done
}

write_incomplete_cells() {
  local row="$1" backend
  for backend in $(split_list "$(row_field "$row" backends)"); do write_incomplete_backend "$row" "$backend"; done
}

record_missing_shard() {
  local row="$1" record="$OUT/$(row_field "$1" machine)/run.json"
  start_machine_without_results "$row"
  write_incomplete_cells "$row"
  jq --argjson row "$row" '. + {families: ([.families, $row.families] | map(select(. != "")) | join(",")),
    requested_families: ([.requested_families, $row.families] | map(select(. != "")) | join(",")),
    missing_shards: (.missing_shards + [{shard: $row.shard, families: $row.families}])}' "$record" > "$record.next"
  mv "$record.next" "$record"
  echo "collect-results.sh: $(row_field "$row" machine) shard $(row_field "$row" shard) returned no results ($(row_field "$row" families))" >&2
}

record_missing_shards() {
  local row
  [ -n "$PLAN" ] || return 0
  while IFS= read -r row; do shard_returned "$row" || record_missing_shard "$row"; done < <(planned_shards)
}

main() {
  parse_arguments "$@"
  [ -n "$PLAN" ] || [ -n "$(shard_archives)" ] || { echo "collect-results.sh: no shard archive under $FROM" >&2; exit 1; }
  mkdir -p "$OUT"
  merge_archives
  record_missing_shards
}

main "$@"
