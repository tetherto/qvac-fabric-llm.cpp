#!/usr/bin/env bash
set -euo pipefail

readonly TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly DEVICE_DIR="${ANDROID_BENCH_DIR:-/data/local/tmp/speech-bench}"
readonly DEVICE_MIRROR="$DEVICE_DIR/host"
readonly DEVICE_RUNNER="$DEVICE_DIR/device-run.sh"
readonly DEVICE_RUNTIME="$DEVICE_DIR/runtime"
readonly HOST_RUNTIME="${ANDROID_BENCH_RUNTIME_DIR:-}"
readonly DEVICE_LIBRARY_PATH="/vendor/lib64"
readonly OUTPUT_ROOT="$(cd "${TMPDIR:-/tmp}" && pwd -P)"
readonly TIME_VERBOSE_FLAG="-v"
readonly RELEASE_FLAG="--release"
readonly STOP_FLAG="--stop"
readonly ADB_TOOL="${ADB:-adb}"

DEVICE_COMMAND=()
PULL_BACK=()

device_shell() { "$ADB_TOOL" shell "$@" < /dev/null; }

quote_for_device() {
  local quoted="${1//\'/\'\\\'\'}"
  printf "'%s'" "$quoted"
}

device_path() { printf '%s%s' "$DEVICE_MIRROR" "$1"; }

is_output_path() {
  case "$1" in "$OUTPUT_ROOT"/*) return 0 ;; *) return 1 ;; esac
}

push_file() {
  local host="$1" device
  device="$(device_path "$host")"
  device_shell "mkdir -p $(quote_for_device "$(dirname "$device")")"
  "$ADB_TOOL" push --sync "$host" "$device" > /dev/null
}

push_directory_files() {
  local host="$1" device
  device="$(device_path "$host")"
  device_shell "mkdir -p $(quote_for_device "$device")"
  "$ADB_TOOL" push --sync "$host/." "$device/" > /dev/null
}

linked_entries() { find "$1/" -type l; }

push_linked_entries() {
  local entry
  while IFS= read -r entry; do push_to_device "$entry"; done < <(linked_entries "$1")
}

push_directory() {
  if [ -z "$(linked_entries "$1")" ]; then push_directory_files "$1"; return; fi
  push_directory_files "$1" 2> /dev/null || true
  push_linked_entries "$1"
}

push_to_device() {
  if [ -d "$1" ]; then push_directory "$1"; else push_file "$1"; fi
}

prepare_output_path() {
  local host="$1" device
  device="$(device_path "$host")"
  if [ -d "$host" ]; then device_shell "mkdir -p $(quote_for_device "$device")"
  else device_shell "mkdir -p $(quote_for_device "$(dirname "$device")")"; fi
  PULL_BACK+=("$host")
}

absolute_path() {
  if [ -e "$1" ]; then (cd "$(dirname "$1")" && printf '%s/%s' "$(pwd -P)" "$(basename "$1")"); else printf '%s' "$1"; fi
}

names_host_path() {
  case "$1" in /*) return 0 ;; esac
  [ -e "$1" ] && case "$1" in */*) return 0 ;; esac
  return 1
}

translate_argument() {
  local argument="$1" host
  if ! names_host_path "$argument"; then printf '%s' "$argument"; return; fi
  host="$(absolute_path "$argument")"
  if is_output_path "$host"; then prepare_output_path "$host" >&2
  elif [ -e "$host" ]; then push_to_device "$host" >&2
  else printf '%s' "$argument"; return; fi
  device_path "$host"
}

collect_output_paths() {
  local argument host
  for argument in "$@"; do
    names_host_path "$argument" || continue
    host="$(absolute_path "$argument")"
    if is_output_path "$host"; then PULL_BACK+=("$host"); fi
  done
}

build_device_command() {
  local argument
  DEVICE_COMMAND=()
  for argument in "$@"; do
    DEVICE_COMMAND+=("$(quote_for_device "$(translate_argument "$argument")")")
  done
}

push_runner() {
  device_shell "mkdir -p $(quote_for_device "$DEVICE_RUNTIME")"
  "$ADB_TOOL" push --sync "$TOOLS_DIR/device-run.sh" "$DEVICE_RUNNER" > /dev/null
}

push_runtime_libraries() {
  [ -d "$HOST_RUNTIME" ] || return 0
  "$ADB_TOOL" push --sync "$HOST_RUNTIME/." "$DEVICE_RUNTIME/" > /dev/null
}

pull_one_output() {
  local host="$1" device
  device="$(device_path "$host")"
  device_shell "[ -e $(quote_for_device "$device") ]" || return 0
  if [ -d "$host" ]; then "$ADB_TOOL" pull "$device/." "$host/" > /dev/null
  else "$ADB_TOOL" pull "$device" "$host" > /dev/null; fi
}

pull_outputs() {
  local host
  for host in ${PULL_BACK[@]+"${PULL_BACK[@]}"}; do pull_one_output "$host"; done
}

remove_device_outputs() {
  device_shell "rm -rf $(quote_for_device "$(device_path "$OUTPUT_ROOT")")"
}

run_on_device() {
  local binary_dir
  binary_dir="$(dirname "$(device_path "$(absolute_path "$1")")")"
  device_shell "cd $(quote_for_device "$binary_dir") && LD_LIBRARY_PATH=$DEVICE_LIBRARY_PATH:$(quote_for_device "$DEVICE_RUNTIME") sh $(quote_for_device "$DEVICE_RUNNER") ${DEVICE_COMMAND[*]}"
}

release_mirror() { device_shell "rm -rf $(quote_for_device "$(device_path "$1")")"; }

stop_programs() { device_shell "pkill -f $(quote_for_device "$DEVICE_DIR/")"; }

usage() {
  echo "usage: $0 [-v] <binary> [arguments]" >&2
  echo "       $0 $RELEASE_FLAG <host path>   removes the device's copy of a host file or directory" >&2
  echo "       $0 $STOP_FLAG                  stops every program started from $DEVICE_DIR" >&2
}

main() {
  if [ "${1:-}" = "--version" ]; then echo "android-exec"; return 0; fi
  if [ "${1:-}" = "$RELEASE_FLAG" ]; then [ $# -eq 2 ] || { usage; return 2; }; release_mirror "$2"; return; fi
  if [ "${1:-}" = "$STOP_FLAG" ]; then stop_programs; return; fi
  if [ "${1:-}" = "$TIME_VERBOSE_FLAG" ]; then shift; fi
  [ $# -ge 1 ] || { usage; return 2; }
  local code=0
  push_runner
  push_runtime_libraries
  collect_output_paths "$@"
  build_device_command "$@"
  run_on_device "$@" || code=$?
  pull_outputs
  remove_device_outputs
  return "$code"
}

main "$@"
