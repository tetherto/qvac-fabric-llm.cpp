#!/usr/bin/env bash
set -uo pipefail

readonly MOBILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly DEFAULT_BUDGET_MINUTES=120
readonly RESULTS_ARCHIVE="speech-bench-results.tar.gz"
readonly BUNDLE_HOST_BIN="host-bin"

BUNDLE=""
OUT=""
FAMILIES_ARG=""
BUDGET_MINUTES="$DEFAULT_BUDGET_MINUTES"
MACHINE=""
SHARD_FILE=""
SHARD_SKIP_CELLS=""

usage() {
  cat <<USAGE >&2
usage: run-bundle.sh --bundle DIR --out DIR [--shard FILE | --machine NAME] [--families a,b] [--budget-minutes N] [--registry-urls FILE]
  --bundle         a directory written by make-bundle.sh
  --out            directory for the results and their archive ($RESULTS_ARCHIVE)
  --machine        name the phone is reported under
  --shard          JSON object {machine, families, budget_minutes, skip_cells} supplying the three options above
                   and the family:backend cells this phone does not run
  --families       comma-separated subset of the bundle's families (default: all of them)
  --budget-minutes cells that would start after this many minutes are reported as over budget (default: $DEFAULT_BUDGET_MINUTES)
  --registry-urls  JSON object mapping registry keys to download URLs
USAGE
}

parse_arguments() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --bundle) BUNDLE="$(cd "$2" && pwd)"; shift 2 ;;
      --out) OUT="$2"; shift 2 ;;
      --machine) MACHINE="$2"; shift 2 ;;
      --shard) SHARD_FILE="$2"; shift 2 ;;
      --families) FAMILIES_ARG="$2"; shift 2 ;;
      --budget-minutes) BUDGET_MINUTES="$2"; shift 2 ;;
      --registry-urls) export REGISTRY_URLS_FILE="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) usage; exit 2 ;;
    esac
  done
  [ -n "$BUNDLE" ] && [ -n "$OUT" ] || { usage; exit 2; }
}

bundle_tools_run_here() { "$BUNDLE/$BUNDLE_HOST_BIN/jq" --version > /dev/null 2>&1; }

use_bundle_tools() {
  bundle_tools_run_here || return 0
  export EXTRA_PATH="$BUNDLE/$BUNDLE_HOST_BIN:$PATH"
  export PATH="$EXTRA_PATH"
}

shard_field() { jq -r --arg key "$1" '.[$key] // empty' "$SHARD_FILE"; }

apply_shard() {
  [ -n "$SHARD_FILE" ] || return 0
  MACHINE="${MACHINE:-$(shard_field machine)}"
  FAMILIES_ARG="${FAMILIES_ARG:-$(shard_field families)}"
  BUDGET_MINUTES="$(shard_field budget_minutes)"
  BUDGET_MINUTES="${BUDGET_MINUTES:-$DEFAULT_BUDGET_MINUTES}"
  SHARD_SKIP_CELLS="$(shard_field skip_cells)"
}

adopt_bundle() {
  [ -n "$MACHINE" ] || { usage; exit 2; }
  export BENCH_HOME="$BUNDLE/home" MACHINE_NAME="$MACHINE"
  export ADB="${ADB:-$(command -v adb)}"
  export IOS_BENCH_DEVICE="${IOS_BENCH_DEVICE:-${DEVICEFARM_DEVICE_UDID:-}}"
  . "$MOBILE_DIR/../desktop-weekly/lib.sh"
  load_config
  SKIP_FAMILIES="${SHARD_SKIP_CELLS:-$SKIP_FAMILIES}"
}

bundle_field() { jq -r --arg key "$1" '.[$key]' "$BUNDLE/bundle.json"; }

requested_families() { echo "${FAMILIES_ARG:-$(bundle_field families)}"; }

start_budget() {
  STARTED="$(utc_now)"
  export RUN_DEADLINE_EPOCH=$(( $(epoch_now) + BUDGET_MINUTES * SECONDS_PER_MINUTE ))
}

provision_models() {
  bash "$TOOLS_DIR/fetch-models.sh" "$1" > "$OUT/logs/fetch-models.log" 2>&1 || log "fetch-models.sh reported errors"
}

run_backends() {
  local families="$1" backend
  for backend in $(split_list "$(resolve_backends)"); do run_families_on_backend "$backend" "$families" "$OUT"; done
}

write_pins() {
  bash "$TOOLS_DIR/collect-pins.sh" "$1" 2> /dev/null |
    jq --slurpfile source "$BUNDLE/source-pins.json" '. + {engine: $source[0].engine, ggml: $source[0].ggml}' > "$OUT/pins.json"
}

write_run_record() {
  jq -n --arg machine "$MACHINE" --arg started "$STARTED" --arg finished "$(utc_now)" --arg backends "$(resolve_backends)" \
    --arg requested "$1" --arg families "$2" --arg cells "$(skipped_cells)" \
    '{machine:$machine, started:$started, finished:$finished, backends:$backends, requested_families:$requested, families:$families,
      skipped_cells:$cells}' \
    > "$OUT/run.json"
  cp "$FAMILIES_JSON" "$OUT/families.json"
}

pack_results() { tar -czf "$1" -C "$OUT" --exclude "$RESULTS_ARCHIVE" .; }

archive_results() {
  local staging status=0
  staging="$(mktemp -d)"
  rm -f "$OUT/$RESULTS_ARCHIVE"
  if pack_results "$staging/$RESULTS_ARCHIVE"; then mv "$staging/$RESULTS_ARCHIVE" "$OUT/$RESULTS_ARCHIVE"; else status=1; fi
  rm -rf "$staging"
  return "$status"
}

main() {
  parse_arguments "$@"
  use_bundle_tools
  apply_shard
  adopt_bundle
  target_is_reachable || { echo "run-bundle.sh: $(unreachable_target_message)" >&2; exit 1; }
  mkdir -p "$OUT/logs" "$OUT/results"
  OUT="$(cd "$OUT" && pwd)"
  start_budget
  local requested families
  requested="$(requested_families)"
  log "start $MACHINE families=$requested backends=$(resolve_backends) budget=$BUDGET_MINUTES minutes"
  provision_models "$requested"
  families="$(families_fitting_target "$requested")"
  bash "$TOOLS_DIR/machine-info.sh" > "$OUT/machine.json"
  run_backends "$families"
  write_pins "$families"
  write_run_record "$requested" "$families"
  archive_results || { log "FAILED: the results could not be archived; no $RESULTS_ARCHIVE is published"; exit 1; }
  log "end $MACHINE"
}

main "$@"
