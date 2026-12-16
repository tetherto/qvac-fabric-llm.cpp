#!/usr/bin/env bash
set -euo pipefail

readonly WRAPPER_NAME="ios-exec"
readonly TRANSPORT="${IOS_BENCH_TRANSPORT:-simulator}"
readonly KNOWN_TRANSPORTS="simulator device devicefarm"
readonly DEVICE="${IOS_BENCH_DEVICE:-booted}"
readonly BUNDLE_ID="${IOS_BENCH_BUNDLE_ID:-to.tether.qvac.SpeechBenchHost}"
readonly HOST_APP="${IOS_BENCH_APP:-}"
readonly XCRUN_TOOL="${XCRUN:-xcrun}"
readonly AFC_TOOL="${PYMOBILEDEVICE3:-pymobiledevice3}"
readonly CURL_TOOL="${CURL:-curl}"
readonly APPIUM_SESSION_URL="${IOS_BENCH_APPIUM_SESSION_URL:-}"
readonly APP_POLL_SECONDS="${IOS_BENCH_POLL_SECONDS:-2}"
readonly APP_RUNNING_STATES="2 3 4"
readonly PROGRAM_SET="${IOS_BENCH_PROGRAM_SET:-}"
readonly PROGRAM_SET_SEPARATOR="-"
readonly WORK_DIR="Documents/speech-bench"
readonly MIRROR_NAME="host"
readonly REQUEST_NAME="request"
readonly RESULT_NAME="result"
readonly ARGUMENTS_FILE="arguments"
readonly REMOVALS_FILE="removals"
readonly DIRECTORIES_FILE="directories"
readonly REQUEST_FILES="$ARGUMENTS_FILE $REMOVALS_FILE $DIRECTORIES_FILE"
readonly STDOUT_FILE="stdout"
readonly STDERR_FILE="stderr"
readonly MEASUREMENTS_FILE="measurements"
readonly LAUNCH_LOG="launch.log"
readonly TRANSFER_LOG="transfer.log"
readonly PUSH_TREE_NAME="push-tree"
readonly PULL_SCRATCH_NAME="pulled"
readonly INSTALLED_APPS_FILE="installed-apps.json"
readonly BUILD_ID_FILE="build-id"
readonly RUN_ID_KEY="run_id"
readonly EXIT_CODE_KEY="exit_code"
readonly WALL_KEY="wall_ms"
readonly PEAK_MEMORY_KEY="peak_rss_kib"
readonly DEVICE_STATE_KEYS="physical_memory_kib thermal_state processor_count system_version device_model device_name cpu_brand kernel_release gpu_name"
readonly DEVICE_FILE_DOMAIN="appDataContainer"
readonly OUTPUT_ROOT="$(cd "${TMPDIR:-/tmp}" && pwd -P)"
readonly PUSH_RECORDS_DIR="$OUTPUT_ROOT/.ios-pushed"
readonly TIME_FLAGS="-v -l"
readonly VERSION_FLAG="--version"
readonly RELEASE_FLAG="--release"
readonly PROBE_FLAG="--probe"
readonly MISSING_RESULT_EXIT_CODE=125

STAGING=""
RUN_ID=""
PULL_BACK=()

usage() {
  echo "usage: $0 [-v|-l] <program> [arguments] | $RELEASE_FLAG <host path>... | $PROBE_FLAG | $VERSION_FLAG" >&2
  exit 2
}

simulator_container() { "$XCRUN_TOOL" simctl get_app_container "$DEVICE" "$BUNDLE_ID" "$1"; }

simulator_work_path() {
  local container
  container="$(simulator_container data)"
  printf '%s/%s/%s' "$container" "$WORK_DIR" "$1"
}

simulator_installed_build() {
  local app
  app="$(simulator_container app 2> /dev/null)" || return 0
  cat "$app/$BUILD_ID_FILE" 2> /dev/null || true
}

simulator_install() { "$XCRUN_TOOL" simctl install "$DEVICE" "$1"; }

simulator_push() {
  local destination
  destination="$(simulator_work_path "$2")"
  mkdir -p "$(dirname "$destination")"
  if [ -d "$1" ]; then rsync -aL "$1/" "$destination/"; else rsync -aL "$1" "$destination"; fi
}

simulator_pull() {
  local source
  source="$(simulator_work_path "$1")"
  [ -e "$source" ] || return 0
  if [ -d "$source" ]; then mkdir -p "$2" && cp -R "$source/." "$2/"; else cp "$source" "$2"; fi
}

simulator_launch() { "$XCRUN_TOOL" simctl launch --console --terminate-running-process "$DEVICE" "$BUNDLE_ID"; }

device_copy() {
  local direction="$1"
  shift
  "$XCRUN_TOOL" devicectl device copy "$direction" --device "$DEVICE" --domain-type "$DEVICE_FILE_DOMAIN" \
    --domain-identifier "$BUNDLE_ID" --quiet "$@"
}

followed_link() { if [ -L "$1" ]; then realpath "$1"; else printf '%s' "$1"; fi; }

device_installed_build() {
  local listing="$STAGING/$INSTALLED_APPS_FILE"
  "$XCRUN_TOOL" devicectl device info apps --device "$DEVICE" --bundle-id "$BUNDLE_ID" --quiet --json-output "$listing" > /dev/null || return 0
  jq -r '.result.apps[0].bundleVersion // empty' "$listing"
}

device_install() { "$XCRUN_TOOL" devicectl device install app --device "$DEVICE" --quiet "$1"; }

device_push() { device_copy to --source "$(followed_link "$1")" --destination "$WORK_DIR/$2"; }

device_pull() { device_copy from --source "$WORK_DIR/$1" --destination "$2"; }

device_launch() { "$XCRUN_TOOL" devicectl device process launch --device "$DEVICE" --terminate-existing --console "$BUNDLE_ID"; }

app_files() {
  local direction="$1"
  shift
  "$AFC_TOOL" apps "$direction" --udid "$DEVICE" --documents "$BUNDLE_ID" "$@" >> "$STAGING/$TRANSFER_LOG" 2>&1
}

device_work_root() { printf '/%s' "$WORK_DIR"; }

content_signature() { ls -lLR "$1" 2> /dev/null | cksum; }

push_record() { printf '%s/%s' "$PUSH_RECORDS_DIR" "$(printf '%s' "$1" | cksum | tr ' ' '-')"; }

push_is_recorded() { [ "$(cat "$(push_record "$2")" 2> /dev/null)" = "$(content_signature "$1")" ]; }

record_push() {
  mkdir -p "$PUSH_RECORDS_DIR"
  content_signature "$1" > "$(push_record "$2")"
}

forget_pushes() { rm -rf "$PUSH_RECORDS_DIR"; }

stage_push_tree() {
  local tree="$STAGING/$PUSH_TREE_NAME"
  rm -rf "$tree"
  mkdir -p "$tree/$(dirname "$2")"
  ln -s "$1" "$tree/$2"
  printf '%s/%s' "$tree" "${2%%/*}"
}

devicefarm_installed_build() { :; }

devicefarm_install() {
  echo "$WRAPPER_NAME: the $TRANSPORT transport runs the app the Device Farm installed; unset IOS_BENCH_APP" >&2
  return 2
}

devicefarm_push() {
  if push_is_recorded "$1" "$2"; then return 0; fi
  app_files push "$(stage_push_tree "$1" "$2")" "$(device_work_root)" || return 1
  record_push "$1" "$2"
}

devicefarm_pull() {
  local scratch="$STAGING/$PULL_SCRATCH_NAME" pulled
  rm -rf "$scratch"
  mkdir -p "$scratch"
  app_files pull "$(device_work_root)/$1" "$scratch" || return 1
  pulled="$scratch/$(basename "$1")"
  if [ -d "$pulled" ]; then mkdir -p "$2" && cp -R "$pulled/." "$2/"; else cp "$pulled" "$2"; fi
}

app_command() {
  jq -n --arg script "mobile: $1" --arg bundle "$BUNDLE_ID" '{script: $script, args: [{bundleId: $bundle}]}' |
    "$CURL_TOOL" -sS -X POST -H "Content-Type: application/json" --data-binary @- "$APPIUM_SESSION_URL/execute/sync"
}

app_state() { app_command queryAppState 2> /dev/null | jq -r '.value' 2> /dev/null; }

app_is_running() {
  case " $APP_RUNNING_STATES " in *" $(app_state) "*) return 0 ;; *) return 1 ;; esac
}

wait_until_app_stops() {
  while app_is_running; do sleep "$APP_POLL_SECONDS"; done
}

devicefarm_launch() {
  [ -n "$APPIUM_SESSION_URL" ] || { echo "IOS_BENCH_APPIUM_SESSION_URL is not set"; return 2; }
  app_command terminateApp || true
  app_command launchApp || true
  wait_until_app_stops
}

transport_installed_build() { "${TRANSPORT}_installed_build"; }

transport_install() { "${TRANSPORT}_install" "$@" > /dev/null; }

transport_push() { "${TRANSPORT}_push" "$@" > /dev/null; }

transport_pull() { "${TRANSPORT}_pull" "$@" > /dev/null; }

transport_launch() { "${TRANSPORT}_launch" > "$STAGING/$LAUNCH_LOG" 2>&1; }

require_known_transport() {
  case " $KNOWN_TRANSPORTS " in *" $TRANSPORT "*) ;; *) echo "unsupported transport: $TRANSPORT (supported: $KNOWN_TRANSPORTS)" >&2; exit 2 ;; esac
}

mirror_path() { printf '%s%s' "$MIRROR_NAME" "$1"; }

is_output_path() {
  case "$1" in "$OUTPUT_ROOT"/*) return 0 ;; *) return 1 ;; esac
}

absolute_path() {
  local parent
  parent="$(dirname "$1")"
  if [ -d "$parent" ]; then (cd "$parent" && printf '%s/%s' "$(pwd -P)" "$(basename "$1")"); else printf '%s' "$1"; fi
}

names_host_path() {
  case "$1" in /*) return 0 ;; esac
  [ -e "$1" ] && case "$1" in */*) return 0 ;; esac
  return 1
}

is_time_flag() {
  case " $TIME_FLAGS " in *" $1 "*) return 0 ;; *) return 1 ;; esac
}

request_dir() { printf '%s/%s/%s' "$STAGING" "$REQUEST_NAME" "$RUN_ID"; }

append_field() { printf '%s\0' "$2" >> "$(request_dir)/$1"; }

create_request_files() {
  local name
  mkdir -p "$(request_dir)"
  for name in $REQUEST_FILES; do : > "$(request_dir)/$name"; done
}

remove_staging() { if [ -n "$STAGING" ]; then rm -rf "$STAGING"; fi; }

begin_request() {
  STAGING="$(mktemp -d)"
  trap remove_staging EXIT
  RUN_ID="$(date +%s)-$$-$RANDOM"
  create_request_files
  append_field "$REMOVALS_FILE" "$RESULT_NAME"
}

install_current_app() {
  [ -n "$HOST_APP" ] || return 0
  [ -f "$HOST_APP/$BUILD_ID_FILE" ] || { echo "IOS_BENCH_APP is not a host app built by build-ios.sh: $HOST_APP" >&2; exit 2; }
  if [ "$(transport_installed_build)" != "$(cat "$HOST_APP/$BUILD_ID_FILE")" ]; then transport_install "$HOST_APP"; fi
}

expect_output() {
  local host="$1"
  if [ -d "$host" ]; then append_field "$DIRECTORIES_FILE" "$(mirror_path "$host")"
  else append_field "$DIRECTORIES_FILE" "$(mirror_path "$(dirname "$host")")"; fi
  PULL_BACK+=("$host")
}

add_argument() {
  local argument="$1" host
  if ! names_host_path "$argument"; then append_field "$ARGUMENTS_FILE" "$argument"; return; fi
  host="$(absolute_path "$argument")"
  if is_output_path "$host"; then expect_output "$host"
  elif [ -e "$host" ]; then transport_push "$host" "$(mirror_path "$host")"
  else append_field "$ARGUMENTS_FILE" "$argument"; return; fi
  append_field "$ARGUMENTS_FILE" "$(mirror_path "$host")"
}

add_arguments() {
  local argument
  for argument in "$@"; do add_argument "$argument"; done
}

measurement() { sed -n "s/^$1 //p" "$STAGING/$RESULT_NAME/$MEASUREMENTS_FILE" 2> /dev/null | head -n 1; }

relay_stream() { cat "$STAGING/$RESULT_NAME/$1" 2> /dev/null || true; }

relay_streams() {
  relay_stream "$STDOUT_FILE"
  relay_stream "$STDERR_FILE" >&2
}

explain_missing_result() {
  cat "$STAGING/$TRANSFER_LOG" "$STAGING/$LAUNCH_LOG" >&2 2> /dev/null || true
  echo "$WRAPPER_NAME: the app did not report a result for this run" >&2
}

explain_interrupted_program() {
  relay_streams
  echo "$WRAPPER_NAME: the program stopped before it reported an exit code" >&2
}

explain_incomplete_result() {
  if [ "$(measurement "$RUN_ID_KEY")" = "$RUN_ID" ]; then explain_interrupted_program; else explain_missing_result; fi
}

result_is_complete() { [ "$(measurement "$RUN_ID_KEY")" = "$RUN_ID" ] && [ -n "$(measurement "$EXIT_CODE_KEY")" ]; }

perform_request() {
  transport_push "$STAGING/$REQUEST_NAME" "$REQUEST_NAME"
  transport_launch || true
  transport_pull "$RESULT_NAME" "$STAGING/$RESULT_NAME" || true
  if result_is_complete; then return 0; fi
  explain_incomplete_result
  return "$MISSING_RESULT_EXIT_CODE"
}

report_measurements() {
  echo "Maximum resident set size (kbytes): $(measurement "$PEAK_MEMORY_KEY")" >&2
  echo "Remote wall clock (ms): $(measurement "$WALL_KEY")" >&2
}

pull_outputs() {
  local host
  for host in ${PULL_BACK[@]+"${PULL_BACK[@]}"}; do transport_pull "$(mirror_path "$host")" "$host" || true; done
}

program_name() { printf '%s%s' "${PROGRAM_SET:+$PROGRAM_SET$PROGRAM_SET_SEPARATOR}" "$(basename "$1")"; }

run_program() {
  begin_request
  install_current_app
  append_field "$REMOVALS_FILE" "$(mirror_path "$OUTPUT_ROOT")"
  append_field "$ARGUMENTS_FILE" "$(program_name "$1")"
  shift
  add_arguments "$@"
  perform_request || return $?
  relay_streams
  report_measurements
  pull_outputs
  return "$(measurement "$EXIT_CODE_KEY")"
}

run_command() {
  if is_time_flag "${1:-}"; then shift; fi
  [ $# -ge 1 ] || usage
  run_program "$@"
}

add_mirror_removals() {
  local host
  for host in "$@"; do append_field "$REMOVALS_FILE" "$(mirror_path "$(absolute_path "$host")")"; done
}

release_mirrors() {
  [ $# -ge 1 ] || usage
  begin_request
  add_mirror_removals "$@"
  forget_pushes
  perform_request
}

print_device_state() {
  local key
  for key in $DEVICE_STATE_KEYS; do echo "$key $(measurement "$key")"; done
}

probe_device() {
  begin_request
  install_current_app
  perform_request || return $?
  print_device_state
}

main() {
  if [ "${1:-}" = "$VERSION_FLAG" ]; then echo "$WRAPPER_NAME"; return 0; fi
  require_known_transport
  case "${1:-}" in
    "$RELEASE_FLAG") shift; release_mirrors "$@" ;;
    "$PROBE_FLAG") probe_device ;;
    *) run_command "$@" ;;
  esac
}

main "$@"
