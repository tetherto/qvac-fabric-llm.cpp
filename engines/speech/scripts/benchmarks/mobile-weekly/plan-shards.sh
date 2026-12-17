#!/usr/bin/env bash
set -uo pipefail

readonly MOBILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$MOBILE_DIR/../desktop-weekly/weekly.sh"

readonly DEVICES_JSON="${DEVICES_JSON:-$MOBILE_DIR/devices.json}"
readonly ALL="all"
readonly DEFAULT_SHARD_MINUTES=60

DEVICES_ARG="$ALL"
SHARD_MINUTES="$DEFAULT_SHARD_MINUTES"

plan_usage() {
  cat <<USAGE >&2
usage: plan-shards.sh [--devices a,b|all] [--families a,b|all] [--shard-minutes N]
  Prints a JSON array with one entry per device and shard:
  {machine, platform, target, model, model_operator, backends, skip_cells, shard, families, minutes}.
  A shard holds consecutive families whose minutes add up to at most --shard-minutes (default: $DEFAULT_SHARD_MINUTES).
  A family weighs the device's measured family_minutes (those of the device named by minutes_like until it has its own),
  or, when there is no measurement, its timeout_minutes once for every backend it runs on.
  A family that weighs more than a shard holds gets a shard of its own and a warning: the run's time budget may cut its last cells.
USAGE
}

parse_plan_arguments() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --devices) DEVICES_ARG="$2"; shift 2 ;;
      --families) if [ "$2" != "$ALL" ]; then FAMILIES_ARG="$2"; fi; shift 2 ;;
      --shard-minutes) SHARD_MINUTES="$2"; shift 2 ;;
      -h|--help) plan_usage; exit 0 ;;
      *) plan_usage; exit 2 ;;
    esac
  done
}

plan_fail() { echo "plan-shards.sh: $1" >&2; exit 2; }

known_devices() { jq -r 'keys[]' "$DEVICES_JSON"; }

requested_devices() {
  if [ "$DEVICES_ARG" = "$ALL" ]; then known_devices; else split_list "$DEVICES_ARG"; fi
}

require_known_device() {
  jq -e --arg d "$1" 'has($d)' "$DEVICES_JSON" > /dev/null || plan_fail "unknown device '$1' (known: $(known_devices | paste -sd, -))"
}

require_known_devices() {
  local device
  for device in $(requested_devices); do require_known_device "$device"; done
}

require_known_family() {
  jq -e --arg f "$1" 'has($f) and ($f | startswith("_") | not)' "$FAMILIES_JSON" > /dev/null || plan_fail "unknown family '$1'"
}

require_known_families() {
  local family
  for family in $(split_list "$FAMILIES_ARG"); do require_known_family "$family"; done
}

require_positive_integer() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]] || plan_fail "$2 must be a positive integer, got '$1'"
}

minutes_source() {
  local like
  like="$(device_field "$1" minutes_like)"
  echo "${like:-$1}"
}

measured_minutes() { jq -r --arg d "$(minutes_source "$1")" --arg f "$2" '.[$d].family_minutes[$f] // empty' "$DEVICES_JSON"; }

print_runnable_backends() {
  local family="$1" backend
  for backend in $(split_list "$(resolve_backends)"); do
    if ! cell_skipped "$family" "$backend" && family_runs_on_backend "$family" "$backend"; then echo "$backend"; fi
  done
}

runnable_cell_count() { print_runnable_backends "$1" | grep -c . || true; }

timeout_minutes_of_cells() { echo $(( $(family_field "$1" timeout_minutes) * $(runnable_cell_count "$1") )); }

family_weight() {
  local measured
  measured="$(measured_minutes "$1" "$2")"
  echo "${measured:-$(timeout_minutes_of_cells "$2")}"
}

family_weights() {
  local family
  for family in $(split_list "$2"); do printf '%s %s\n' "$family" "$(family_weight "$1" "$family")"; done
}

warn_about_oversized_families() {
  awk -v limit="$SHARD_MINUTES" -v device="$1" '$2 > limit {
    printf "plan-shards.sh: %s may need %d minutes on %s, more than the %d a shard holds; it gets a shard of its own\n", $1, $2, device, limit
  }' >&2
}

pack_shards() {
  awk -v limit="$SHARD_MINUTES" '
    { if (filled > 0 && filled + $2 > limit) { print filled, shard; shard = ""; filled = 0 }
      shard = shard (shard == "" ? "" : ",") $1; filled += $2 }
    END { if (shard != "") print filled, shard }'
}

shards_json() {
  local weights
  weights="$(family_weights "$1" "$2")"
  echo "$weights" | warn_about_oversized_families "$1"
  echo "$weights" | pack_shards |
    jq -R 'split(" ") | {minutes: (.[0] | tonumber), families: .[1]}' | jq -s 'to_entries | map({shard: (.key + 1)} + .value)'
}

device_field() { jq -r --arg d "$1" --arg k "$2" '.[$d][$k] // empty' "$DEVICES_JSON"; }

adopt_device() {
  TARGET="$(device_field "$1" target)"
  SKIP_FAMILIES="$(device_field "$1" skip_families)"
}

device_plan() {
  local device="$1" families
  adopt_device "$device"
  families="$(selected_families 2> /dev/null)"
  [ -n "$families" ] || plan_fail "no family is left to run on $device"
  jq -c --arg d "$device" --arg cells "$(skipped_cells)" --arg backends "$(resolve_backends)" \
    --argjson shards "$(shards_json "$device" "$families")" \
    '(.[$d] | del(.skip_families, .family_minutes, .minutes_like)) as $device
      | $shards[] | {machine: $d, backends: $backends, skip_cells: $cells} + $device + .' "$DEVICES_JSON"
}

print_plan() {
  local device
  for device in $(requested_devices); do device_plan "$device" || return 1; done | jq -s -c '.'
}

main() {
  parse_plan_arguments "$@"
  TARGET="$TARGET_ANDROID"
  load_config
  require_positive_integer "$SHARD_MINUTES" "--shard-minutes"
  require_known_devices
  require_known_families
  print_plan
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
