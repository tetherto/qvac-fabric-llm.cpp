#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
PASS=0
readonly SLEEP_MILLISECONDS=300
readonly WALL_CEILING_MILLISECONDS=3000
readonly TOOL_EXIT_CODE=5

fail() { echo "FAIL: $*" >&2; exit 1; }
ok() { PASS=$((PASS + 1)); echo "ok $PASS - $*"; }

check_scripts_parse() {
  local script
  for script in "$HERE"/*.sh "$HERE/test-support/adb"; do bash -n "$script" || fail "$script does not parse"; done
  sh -n "$HERE/device-run.sh" || fail "device-run.sh does not parse as a POSIX shell script"
  ok "every script parses"
}

reported_value() { sed -n "s/^$1: *//p" "$2"; }

check_device_runner_measures() {
  local code=0 wall
  TMPDIR="$TMP" sh "$HERE/device-run.sh" sh -c "sleep 0.$SLEEP_MILLISECONDS; exit 7" 2> "$TMP/runner.err" || code=$?
  [ "$code" = 7 ] || fail "device-run.sh returned $code instead of the command's exit code"
  wall="$(reported_value 'Remote wall clock (ms)' "$TMP/runner.err")"
  [ "$wall" -ge "$SLEEP_MILLISECONDS" ] && [ "$wall" -lt "$WALL_CEILING_MILLISECONDS" ] || fail "wall clock of a 0.3 s command: '$wall' ms"
  [ "$(reported_value 'Maximum resident set size (kbytes)' "$TMP/runner.err")" -gt 0 ] || fail "no peak memory reported"
  ok "the device runner reports the command's wall clock, peak memory and exit code"
}

make_fake_tool() {
  mkdir -p "$TMP/build/bin" "$TMP/models" "$TMP/out"
  cat > "$TMP/build/bin/tool" <<TOOL
#!/bin/sh
cat "\$2" > "\$4"
echo "level \$6"
exit $TOOL_EXIT_CODE
TOOL
  chmod +x "$TMP/build/bin/tool"
  echo "weights" > "$TMP/models/model.gguf"
}

run_through_wrapper() {
  TMPDIR="$TMP/out" ANDROID_BENCH_DIR="$TMP/device" ANDROID_BENCH_RUNTIME_DIR="$TMP/runtime" ADB="$HERE/test-support/adb" \
    bash "$HERE/android-exec.sh" "$@"
}

check_wrapper_mirrors_paths() {
  local code=0
  make_fake_tool
  mkdir -p "$TMP/runtime"
  echo "library" > "$TMP/runtime/libomp.so"
  run_through_wrapper -v "$TMP/build/bin/tool" --model "$TMP/models/model.gguf" --out "$TMP/out/result.json" --level 3 \
    > "$TMP/wrapper.out" 2> "$TMP/wrapper.err" || code=$?
  [ "$code" = "$TOOL_EXIT_CODE" ] || fail "android-exec.sh returned $code instead of the tool's exit code"
  [ "$(cat "$TMP/out/result.json")" = "weights" ] || fail "the output written on the device did not come back"
  [ "$(cat "$TMP/wrapper.out")" = "level 3" ] || fail "plain arguments changed: $(cat "$TMP/wrapper.out")"
  [ -f "$TMP/device/host$TMP/models/model.gguf" ] || fail "the model was not pushed under the device mirror"
  [ -f "$TMP/device/runtime/libomp.so" ] || fail "the runtime libraries were not pushed"
  [ ! -e "$TMP/device/host$TMP/out" ] || fail "device outputs were left behind"
  grep -q '^Remote wall clock (ms): [0-9]' "$TMP/wrapper.err" || fail "no device wall clock in the wrapper's stderr"
  ok "the adb wrapper pushes inputs, pulls outputs back and keeps the exit code"
}

check_wrapper_version() {
  [ "$(run_through_wrapper --version)" = "android-exec" ] || fail "--version"
  if run_through_wrapper 2> /dev/null; then fail "android-exec.sh accepted an empty command"; fi
  ok "the adb wrapper answers --version and rejects an empty command"
}

check_build_rejects_unknown_backend() {
  if bash "$HERE/build-android.sh" --ggml-source "$TMP" --engine-source "$TMP" --out "$TMP/build-out" --backend vulkan \
    --targets tool 2> "$TMP/build.err"; then fail "build-android.sh accepted the vulkan backend"; fi
  grep -q "vulkan" "$TMP/build.err" || fail "the rejection does not name the backend: $(cat "$TMP/build.err")"
  ok "the Android build rejects a backend it does not support"
}

main() {
  check_scripts_parse
  check_device_runner_measures
  check_wrapper_mirrors_paths
  check_wrapper_version
  check_build_rejects_unknown_backend
  echo "all $PASS checks passed"
}

main "$@"
