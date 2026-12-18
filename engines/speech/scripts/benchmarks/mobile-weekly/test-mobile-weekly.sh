#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DESKTOP="$HERE/../desktop-weekly"
ENGINE="$(cd "$HERE/../../.." && pwd)"
SUPPORT="$HERE/test-support"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
PASS=0
readonly SLEEP_MILLISECONDS=300
readonly WALL_CEILING_MILLISECONDS=3000
readonly TOOL_EXIT_CODE=5
readonly IOS_MISSING_RESULT_EXIT_CODE=125
readonly IOS_FIRST_BUILD_ID=100
readonly IOS_SECOND_BUILD_ID=200
readonly IOS_WORK_DIR="Documents/speech-bench"
readonly IOS_BUNDLE_ID="to.tether.qvac.SpeechBenchHost"
readonly FARM_SESSION_URL="http://appium.test/wd/hub/session/fake-session"
readonly FARM_RUNNING_POLLS=2
readonly WORKFLOW_FILE="$ENGINE/../../.github/workflows/speech-benchmark-mobile.yml"
readonly AWKWARD_REF="bench/o'connor \$(id)"
readonly TRANSIENT_FAILURES=2
readonly TEST_SPECS="$HERE/devicefarm/android-test-spec.yml $HERE/devicefarm/ios-test-spec.yml"
readonly CREDENTIALS_ENVIRONMENT="speech-benchmark-mobile"
readonly SIGN_IDENTITY="TEAMIDENTITY"
readonly TAR_FAILURE_EXIT_CODE=2
readonly TRUNCATED_ARCHIVE_BYTES=64
readonly SECONDS_IN_A_MINUTE=60
readonly TRIGGER_HOUR=11
readonly MOVED_TRIGGER_HOUR=10
readonly TRIGGER_CRON_TAG="# speech-bench-mobile-weekly"
readonly FILE_WAIT_ATTEMPTS=100
readonly FILE_WAIT_SECONDS=0.1
readonly SUNDAY=0
readonly NEVER_A_PID=99999999
readonly REFUSAL="another trigger.sh run holds"
readonly FIXED_CLOCK="$SUPPORT/fixed-clock"
readonly SCHEDULED_WEEKDAY=3
readonly SCHEDULED_HOUR=4
readonly SCHEDULED_MINUTE=5
readonly MINUTE_PAST_THE_SCHEDULE=7
readonly ANOTHER_WEEKDAY=5
readonly SCHEDULED_DAY="2026-01-07"
readonly BYSTANDER_SECONDS=60

fail() { echo "FAIL: $*" >&2; exit 1; }
ok() { PASS=$((PASS + 1)); echo "ok $PASS - $*"; }

check_scripts_parse() {
  local script
  for script in "$HERE"/*.sh "$HERE"/devicefarm/*.sh "$SUPPORT"/* "$SUPPORT"/device-bin/* "$FIXED_CLOCK"/*; do
    [ -d "$script" ] || bash -n "$script" || fail "$script does not parse"
  done
  sh -n "$HERE/device-run.sh" || fail "device-run.sh does not parse as a POSIX shell script"
  ok "every script parses"
}

reported_value() { sed -n "s/^$1: *//p" "$2"; }

run_on_fake_device() { TMPDIR="$TMP" PATH="$SUPPORT/device-bin:$PATH" sh "$HERE/device-run.sh" "$@"; }

check_device_runner_measures() {
  local code=0 wall
  run_on_fake_device sh -c "sleep 0.$SLEEP_MILLISECONDS; echo from-the-command >&2; exit 7" 2> "$TMP/runner.err" || code=$?
  [ "$code" = 7 ] || fail "device-run.sh returned $code instead of the command's exit code"
  wall="$(reported_value 'Remote wall clock (ms)' "$TMP/runner.err")"
  [ "$wall" -ge "$SLEEP_MILLISECONDS" ] && [ "$wall" -lt "$WALL_CEILING_MILLISECONDS" ] || fail "wall clock of a 0.3 s command: '$wall' ms"
  [ "$(reported_value 'Maximum resident set size (kbytes)' "$TMP/runner.err")" -gt 0 ] || fail "no peak memory reported"
  grep -q "^from-the-command$" "$TMP/runner.err" || fail "the command's own stderr was lost: $(cat "$TMP/runner.err")"
  if grep -q "^Real time\|^Max RSS" "$TMP/runner.err"; then fail "the accounting tool's own lines leaked: $(cat "$TMP/runner.err")"; fi
  ok "the device runner reports the command's wall clock, peak memory and exit code"
}

check_device_runner_measures_short_command() {
  run_on_fake_device true 2> "$TMP/short.err" || fail "device-run.sh failed for a command that ends at once"
  [ "$(reported_value 'Maximum resident set size (kbytes)' "$TMP/short.err")" -gt 0 ] ||
    fail "a command that ends at once reported no peak memory: $(cat "$TMP/short.err")"
  mkdir -p "$TMP/old-toybox"
  printf '#!/bin/sh\necho "time: Unknown option v" >&2\nexit 1\n' > "$TMP/old-toybox/toybox"
  chmod +x "$TMP/old-toybox/toybox"
  if TMPDIR="$TMP" PATH="$TMP/old-toybox:$PATH" sh "$HERE/device-run.sh" true 2> "$TMP/unaccounted.err"; then
    fail "a phone whose toybox cannot account a command ran it unmeasured"
  fi
  grep -q "time: Unknown option v" "$TMP/unaccounted.err" || fail "the accounting tool's complaint was lost: $(cat "$TMP/unaccounted.err")"
  if grep -q "Maximum resident set size" "$TMP/unaccounted.err"; then fail "a peak was reported without accounting: $(cat "$TMP/unaccounted.err")"; fi
  ok "the peak memory of a command that ends at once is the one accounted when it ended, and none is made up without accounting"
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

make_directory_tool() {
  mkdir -p "$TMP/build/bin" "$TMP/store" "$TMP/model-dir/nested" "$TMP/out"
  cat > "$TMP/build/bin/dir-tool" <<'TOOL'
#!/bin/sh
cat "$2/linked.gguf" "$2/nested/plain.txt" > "$4"
TOOL
  chmod +x "$TMP/build/bin/dir-tool"
  echo "linked weights" > "$TMP/store/real.gguf"
  ln -sf "$TMP/store/real.gguf" "$TMP/model-dir/linked.gguf"
  echo "plain file" > "$TMP/model-dir/nested/plain.txt"
}

run_directory_tool() {
  run_through_wrapper "$TMP/build/bin/dir-tool" --model-dir "$TMP/model-dir" --out "$TMP/out/directory.txt" 2> "$TMP/directory.err"
}

check_wrapper_pushes_directories() {
  make_directory_tool
  run_directory_tool || fail "a model directory with a linked file did not reach the device: $(cat "$TMP/directory.err")"
  run_directory_tool || fail "the second push of a model directory failed: $(cat "$TMP/directory.err")"
  [ "$(cat "$TMP/out/directory.txt")" = "linked weights"$'\n'"plain file" ] || fail "the directory's files did not reach the tool"
  [ ! -e "$TMP/device/host$TMP/model-dir/model-dir" ] || fail "a repeated directory push nested a second copy on the device"
  if grep -q 'symlink' "$TMP/directory.err"; then fail "adb's link complaints leaked into the cell log"; fi
  ok "the adb wrapper pushes a directory's linked files and does not nest repeated pushes"
}

check_wrapper_version() {
  [ "$(run_through_wrapper --version)" = "android-exec" ] || fail "--version"
  if run_through_wrapper 2> /dev/null; then fail "android-exec.sh accepted an empty command"; fi
  if run_through_wrapper --release 2> /dev/null; then fail "android-exec.sh accepted --release without a path"; fi
  ok "the adb wrapper answers --version and rejects an empty command and a release without a path"
}

check_build_rejects_unknown_backend() {
  if bash "$HERE/build-android.sh" --ggml-source "$TMP" --engine-source "$TMP" --out "$TMP/build-out" --backend vulkan \
    --targets tool 2> "$TMP/build.err"; then fail "build-android.sh accepted the vulkan backend"; fi
  grep -q "vulkan" "$TMP/build.err" || fail "the rejection does not name the backend: $(cat "$TMP/build.err")"
  ok "the Android build rejects a backend it does not support"
}

family_spec() {
  jq -n --arg binary "$1" --argjson minutes "$2" --arg platform "${3:-}" \
    '{cmake_target: "x", bench_kind: "time-wrapped", binary: $binary, models: [], args: [], audio_duration_seconds: 1.0,
      task: "ASR", model_label: "Tool", weights: "none", runs: 1, warmup: 0, cpu_runs: 1, cpu_warmup: 0,
      timeout_minutes: $minutes, provision: []} + (if $platform == "" then {} else {platform: $platform} end)'
}

write_plan_fixtures() {
  jq -n --argjson a "$(family_spec bin/a 20)" --argjson b "$(family_spec bin/b 20)" --argjson c "$(family_spec bin/c 90)" \
    --argjson d "$(family_spec bin/d 20 Darwin)" '{"_comment": "test", a: $a, b: $b, c: $c, d: $d}' > "$TMP/plan-families.json"
  cat > "$TMP/plan-devices.json" <<'DEVICES'
{
  "phone-one": {"platform": "Android", "target": "android", "model": "Phone One", "model_operator": "EQUALS"},
  "phone-two": {"platform": "Android", "target": "android", "model": "Phone Two", "model_operator": "EQUALS",
    "skip_families": "b,a:opencl", "family_minutes": {"c": 30}},
  "phone-three": {"platform": "iOS", "target": "ios", "model": "Phone Three", "model_operator": "EQUALS", "minutes_like": "phone-two"}
}
DEVICES
}

plan() {
  CONFIG_FILE="$TMP/none" BENCH_HOME="$TMP/plan-home" FAMILIES_JSON="$TMP/plan-families.json" DEVICES_JSON="$TMP/plan-devices.json" \
    bash "$HERE/plan-shards.sh" "$@"
}

check_plan_packs_shards() {
  write_plan_fixtures
  plan --shard-minutes 60 > "$TMP/plan.json" 2> /dev/null || fail "plan-shards.sh failed"
  [ "$(jq -c '[.[] | select(.machine == "phone-one") | .families]' "$TMP/plan.json")" = '["a","b","c"]' ] ||
    fail "shards of phone-one: $(cat "$TMP/plan.json")"
  [ "$(jq -c '[.[] | select(.machine == "phone-two") | .families]' "$TMP/plan.json")" = '["a,c"]' ] ||
    fail "a device's skip_families or measured family_minutes were not honoured: $(cat "$TMP/plan.json")"
  [ "$(jq -c '[.[] | .skip_cells] | unique' "$TMP/plan.json")" = '["","a:opencl"]' ] || fail "skipped cells of the devices: $(cat "$TMP/plan.json")"
  [ "$(plan --devices phone-three --shard-minutes 110 | jq -c '[.[].families]')" = '["a,b,c"]' ] ||
    fail "a device without measurements did not pack with the minutes of the device it names"
  [ "$(jq -c '[.[] | .platform + ":" + .target] | unique' "$TMP/plan.json")" = '["Android:android","iOS:ios"]' ] || fail "platforms of the plan rows"
  [ "$(jq -c '[.[] | .target + " " + .backends] | unique' "$TMP/plan.json")" = '["android cpu,opencl","ios cpu,metal"]' ] ||
    fail "backends of the plan rows: $(cat "$TMP/plan.json")"
  jq -e 'all(.[]; .model != null and (has("skip_families") or has("family_minutes") or has("minutes_like") | not))' "$TMP/plan.json" > /dev/null ||
    fail "plan rows lack the device fields"
  [ "$(plan --devices phone-one --families c 2> /dev/null | jq -c '[.[].families]')" = '["c"]' ] || fail "--devices and --families were not applied"
  if plan --families "a;id" 2> /dev/null; then fail "an unknown family was accepted"; fi
  if plan --devices other 2> /dev/null; then fail "an unknown device was accepted"; fi
  if plan --shard-minutes 0 2> /dev/null; then fail "a zero shard size was accepted"; fi
  ok "the planner packs families into shards by measured minutes or timeout, per device, and accepts only known names"
}

check_plan_weighs_unmeasured_family_per_backend() {
  plan --devices phone-one --shard-minutes 60 > "$TMP/weights.json" 2> "$TMP/weights.err" || fail "plan-shards.sh failed"
  [ "$(jq -c '[.[] | .minutes]' "$TMP/weights.json")" = '[40,40,180]' ] ||
    fail "a family without a measurement was not weighed with its timeout on each of the two backends: $(cat "$TMP/weights.json")"
  grep -q "c may need 180 minutes on phone-one, more than the 60 a shard holds" "$TMP/weights.err" ||
    fail "a family that exceeds the shard limit was not reported: $(cat "$TMP/weights.err")"
  [ "$(grep -c "may need" "$TMP/weights.err")" = 1 ] || fail "a family that fits was reported as too large: $(cat "$TMP/weights.err")"
  [ "$(plan --devices phone-two --shard-minutes 60 2> /dev/null | jq -c '[.[] | .minutes]')" = '[50]' ] ||
    fail "a skipped cell was weighed, or a measured family was weighed by its timeout"
  [ "$(plan --devices phone-one --families a,b --shard-minutes 80 | jq -c '[.[] | [.families, .minutes]]')" = '[["a,b",80]]' ] ||
    fail "two unmeasured families that fill a shard exactly were split"
  ok "an unmeasured family weighs its timeout on every backend it runs on, and one that exceeds a shard is reported and packed alone"
}

make_ndk_for_host() {
  local ndk="$1" host_tag="$2"
  mkdir -p "$ndk/build/cmake" "$ndk/toolchains/llvm/prebuilt/$host_tag/lib/clang/19/lib/linux/aarch64"
  touch "$ndk/build/cmake/android.toolchain.cmake"
  echo "openmp for $host_tag" > "$ndk/toolchains/llvm/prebuilt/$host_tag/lib/clang/19/lib/linux/aarch64/libomp.so"
}

make_host_tools() {
  local tools="$1" system="$2"
  mkdir -p "$tools"
  printf '#!/bin/sh\necho "%s"\n' "$system" > "$tools/uname"
  printf '#!/bin/sh\necho "$*" >> "%s"\n' "$tools/cmake.log" > "$tools/cmake"
  printf '#!/bin/sh\necho "nproc: command not found" >&2\nexit 127\n' > "$tools/nproc"
  chmod +x "$tools/uname" "$tools/cmake" "$tools/nproc"
}

build_android_on() {
  local tools="$1" out="$2"
  PATH="$tools:$PATH" ANDROID_NDK_ROOT="$TMP/host-ndk" bash "$HERE/build-android.sh" --ggml-source "$TMP" --engine-source "$TMP" \
    --out "$out" --backend cpu --targets tool > "$TMP/host-build.log" 2>&1
}

check_android_build_follows_the_host() {
  make_ndk_for_host "$TMP/host-ndk" darwin-x86_64
  make_ndk_for_host "$TMP/host-ndk" linux-x86_64
  make_host_tools "$TMP/mac-tools" Darwin
  make_host_tools "$TMP/other-tools" Plan9
  build_android_on "$TMP/mac-tools" "$TMP/mac-build" || fail "build-android.sh failed on a macOS host: $(cat "$TMP/host-build.log")"
  [ "$(cat "$TMP/mac-build/cpu/runtime/libomp.so")" = "openmp for darwin-x86_64" ] || fail "the runtime did not come from the macOS NDK toolchain"
  grep -Eq -- "--build .* -j[1-9][0-9]*( |$)" "$TMP/mac-tools/cmake.log" || fail "no job count without nproc: $(cat "$TMP/mac-tools/cmake.log")"
  if build_android_on "$TMP/other-tools" "$TMP/other-build"; then fail "build-android.sh ran on an unsupported host"; fi
  grep -q "runs on Linux or macOS, not on Plan9" "$TMP/host-build.log" || fail "the unsupported host was not named: $(cat "$TMP/host-build.log")"
  [ ! -s "$TMP/other-tools/cmake.log" ] || fail "a build started on an unsupported host"
  ok "the Android build takes the NDK toolchain and the job count of the host it runs on, and stops on an unsupported host"
}

check_models_download_from_urls() {
  local home="$TMP/fetch-home"
  mkdir -p "$home" "$TMP/remote"
  jq -n --argjson spec "$(family_spec bin/a 20)" \
    '{a: ($spec + {provision: [{registry: "group/2026/a.gguf"}, {registry: "group/2026/missing.gguf"}, {fixture: "x.wav"}]})}' > "$TMP/url-families.json"
  echo "weights" > "$TMP/remote/a.gguf"
  jq -n --arg url "file://$TMP/remote/a.gguf" '{"group/2026/a.gguf": $url}' > "$TMP/fetch-urls.json"
  if CONFIG_FILE="$TMP/none" BENCH_HOME="$home" FAMILIES_JSON="$TMP/url-families.json" REGISTRY_URLS_FILE="$TMP/fetch-urls.json" \
    bash "$DESKTOP/fetch-models.sh" a > "$TMP/fetch.log" 2>&1; then fail "a registry file without a URL did not count as a failure"; fi
  [ "$(cat "$home/models/families/a/a.gguf")" = "weights" ] || fail "the listed registry file was not downloaded: $(cat "$TMP/fetch.log")"
  [ "$(cat "$home/models/store/a.gguf.source")" = "registry qvac_models_compiled/ggml/group/2026/a.gguf" ] || fail "download origin record"
  grep -q "no URL listed for registry key group/2026/missing.gguf" "$TMP/fetch.log" || fail "the unlisted key was not logged"
  if grep -q "file://" "$TMP/fetch.log"; then fail "a download URL was written to the log"; fi
  ok "with a URL list, registry files are downloaded from it and the URLs stay out of the log"
}

fetch_from_url_list() {
  CONFIG_FILE="$TMP/none" BENCH_HOME="$TMP/retry-home" FAMILIES_JSON="$TMP/retry-families.json" REGISTRY_URLS_FILE="$TMP/retry-urls.json" \
    DOWNLOAD_CURL="$SUPPORT/failing-curl" FAKE_CURL_LOG="$TMP/curl.log" DOWNLOAD_FIRST_BACKOFF_SECONDS=0 \
    bash "$DESKTOP/fetch-models.sh" a > "$TMP/retry.log" 2>&1
}

curl_calls() { wc -l < "$TMP/curl.log" | tr -d ' '; }

check_downloads_retry_transient_failures_only() {
  mkdir -p "$TMP/retry-home"
  jq -n --argjson spec "$(family_spec bin/a 20)" '{a: ($spec + {provision: [{registry: "group/2026/a.gguf"}]})}' > "$TMP/retry-families.json"
  echo '{"group/2026/a.gguf": "https://models.example/a.gguf?signature=secret"}' > "$TMP/retry-urls.json"
  : > "$TMP/curl.log"
  if fetch_from_url_list; then fail "a refused download did not count as a failure"; fi
  [ "$(curl_calls)" = 1 ] || fail "a download the server refuses was tried $(curl_calls) times"
  grep -q "failed for good (curl exit 22, HTTP 403)" "$TMP/retry.log" || fail "the refusal was not logged: $(cat "$TMP/retry.log")"
  if grep -q "max-time" "$TMP/curl.log"; then fail "a run without a deadline limited its download time"; fi
  if grep -q "signature=secret" "$TMP/retry.log"; then fail "a download URL was written to the log"; fi
  : > "$TMP/curl.log"
  FAKE_CURL_HTTP_STATUS=503 FAKE_CURL_FAILURES="$TRANSIENT_FAILURES" RUN_DEADLINE_EPOCH=$(( $(date +%s) + 600 )) fetch_from_url_list ||
    fail "a download that fails twice with a transient status was given up: $(cat "$TMP/retry.log")"
  [ "$(curl_calls)" = $(( TRANSIENT_FAILURES + 1 )) ] || fail "transient failures were retried $(curl_calls) times"
  [ "$(cat "$TMP/retry-home/models/store/a.gguf")" = "weights" ] || fail "the retried download was not stored"
  grep -Eq -- "--max-time (5[0-9][0-9]|600) " "$TMP/curl.log" || fail "a download was not limited to the time the run has left: $(cat "$TMP/curl.log")"
  rm -rf "$TMP/retry-home/models"
  : > "$TMP/curl.log"
  if RUN_DEADLINE_EPOCH=$(( $(date +%s) - 1 )) fetch_from_url_list; then fail "a download past the run's deadline did not count as a failure"; fi
  [ "$(curl_calls)" = 0 ] || fail "a download started after the run's deadline"
  grep -q "time budget ran out before a.gguf was downloaded" "$TMP/retry.log" || fail "the spent budget was not logged: $(cat "$TMP/retry.log")"
  ok "a download is retried only after a transient failure, stops at a refusal, and never runs past the run's deadline"
}

check_config_writer_quotes_values() {
  local config="$TMP/quoted/config.env"
  bash "$HERE/write-config.sh" --out "$config" TARGET=android "ENGINE_BRANCH=$AWKWARD_REF" "ANDROID_OPENCL_DIR=$TMP/open cl" ||
    fail "write-config.sh failed"
  ( . "$DESKTOP/lib.sh"
    CONFIG_FILE="$config" BENCH_HOME="$TMP/quoted" load_config
    [ "$ENGINE_BRANCH" = "$AWKWARD_REF" ] || fail "a branch name with an apostrophe was read back as: $ENGINE_BRANCH"
    [ "$ANDROID_OPENCL_DIR" = "$TMP/open cl" ] || fail "the setting after the branch name was lost: $ANDROID_OPENCL_DIR" ) || exit 1
  [ "$(ls -l "$config" | cut -c5-10)" = "------" ] || fail "the written config is not private"
  if bash "$HERE/write-config.sh" --out "$config" "NOT A NAME=1" 2> /dev/null; then fail "a malformed setting name was accepted"; fi
  if bash "$HERE/write-config.sh" --out "$config" 2> /dev/null; then fail "an empty config was accepted"; fi
  [ "$(grep -c 'write-config.sh' "$WORKFLOW_FILE")" = 2 ] || fail "the workflow does not write both bundle configs through write-config.sh"
  if grep -q 'echo "ENGINE_BRANCH=' "$WORKFLOW_FILE"; then fail "the workflow writes the branch name unquoted"; fi
  ok "the bundle config keeps a branch name with an apostrophe intact and the settings after it readable"
}

make_fake_device() {
  mkdir -p "$TMP/device-bin" "$TMP/tmp"
  printf '#!/bin/sh\necho "Thermal Status: 0"\necho "GLES: Test GPU"\n' > "$TMP/device-bin/dumpsys"
  printf '#!/bin/sh\necho "value"\n' > "$TMP/device-bin/getprop"
  chmod +x "$TMP/device-bin/dumpsys" "$TMP/device-bin/getprop"
}

make_fake_bundle() {
  local bundle="$1"
  mkdir -p "$bundle/home/builds/cpu/speech/bin" "$bundle/home/src/speech/engines"
  ln -s "$ENGINE" "$bundle/home/src/speech/engines/speech"
  printf '#!/bin/sh\nsleep 0.1\n' > "$bundle/home/builds/cpu/speech/bin/tool"
  chmod +x "$bundle/home/builds/cpu/speech/bin/tool"
  jq -n --argjson spec "$(family_spec bin/tool 20)" '{"tool-family": $spec}' > "$bundle/home/families.json"
  printf 'TARGET=android\nBACKENDS=cpu\nFAMILIES_JSON="$BENCH_HOME/families.json"\n' > "$bundle/home/config.env"
  echo '{"families": "tool-family", "backends": "cpu"}' > "$bundle/bundle.json"
  echo '{"engine": {"sha": "abc"}, "ggml": {"sha": "abc"}}' > "$bundle/source-pins.json"
}

run_bundle() {
  env -u CONFIG_FILE -u BENCH_HOME TMPDIR="$TMP/tmp" ADB="$SUPPORT/adb" FAKE_DEVICE_BIN="$TMP/device-bin" ANDROID_BENCH_DIR="$TMP/device" \
    bash "$HERE/run-bundle.sh" --bundle "${FAKE_BUNDLE:-$TMP/bundle}" "$@"
}

check_bundle_runs_on_a_device() {
  make_fake_device
  make_fake_bundle "$TMP/bundle"
  run_bundle --machine test-phone --out "$TMP/bundle-out" > "$TMP/bundle.log" 2>&1 || fail "run-bundle.sh failed: $(cat "$TMP/bundle.log")"
  [ "$(jq -r .status "$TMP/bundle-out/results/cpu/tool-family.json")" = "ok" ] ||
    fail "bundle cell: $(cat "$TMP/bundle-out/results/cpu/tool-family.json") $(cat "$TMP/bundle-out/results/cpu/tool-family.log")"
  [ "$(jq -r .runner "$TMP/bundle-out/results/cpu/tool-family.json")" = "test-phone-cpu" ] || fail "bundle runner name"
  jq -e '.machine == "test-phone" and .families == "tool-family" and .backends == "cpu"' "$TMP/bundle-out/run.json" > /dev/null || fail "run.json"
  [ "$(jq -r .engine.sha "$TMP/bundle-out/pins.json")" = "abc" ] || fail "pins.json does not carry the bundle's source pins"
  [ "$(jq -r .hostname "$TMP/bundle-out/machine.json")" = "test-phone" ] || fail "machine.json"
  tar -tzf "$TMP/bundle-out/speech-bench-results.tar.gz" | grep -q "run.json" || fail "the results archive lacks run.json"
  if grep -q "file changed as we read it\|not a git repository" "$TMP/bundle.log"; then fail "bundle run is noisy: $(cat "$TMP/bundle.log")"; fi
  if tar -tzf "$TMP/bundle-out/speech-bench-results.tar.gz" | grep -q "speech-bench-results"; then fail "the results archive contains itself"; fi
  ok "a bundle runs its families on the device and archives results, pins and the machine description"
}

check_bundle_honours_shard_and_budget() {
  echo '{"machine": "shard-phone", "families": "tool-family", "budget_minutes": 0}' > "$TMP/shard.json"
  run_bundle --shard "$TMP/shard.json" --out "$TMP/budget-out" > "$TMP/budget.log" 2>&1 || fail "run-bundle.sh --shard failed"
  [ "$(jq -r .status "$TMP/budget-out/results/cpu/tool-family.json")" = "budget" ] || fail "a cell started after the time budget"
  [ "$(jq -r .machine "$TMP/budget-out/run.json")" = "shard-phone" ] || fail "the shard file's machine name was ignored"
  ok "a shard file names the machine and families, and cells past the time budget are reported instead of started"
}

check_bundle_skips_shard_cells() {
  echo '{"machine": "skip-phone", "families": "tool-family", "budget_minutes": 10, "skip_cells": "tool-family:cpu"}' > "$TMP/skip-shard.json"
  run_bundle --shard "$TMP/skip-shard.json" --out "$TMP/skip-out" > "$TMP/skip.log" 2>&1 || fail "run-bundle.sh with skipped cells failed"
  [ ! -e "$TMP/skip-out/results/cpu/tool-family.json" ] || fail "a cell the shard file skips was run"
  [ "$(jq -r .skipped_cells "$TMP/skip-out/run.json")" = "tool-family:cpu" ] || fail "run.json does not record the skipped cells"
  ok "a shard file's skipped cells are not run and are recorded with the results"
}

check_bundle_survives_refused_model() {
  local bundle="$TMP/refused-bundle" out="$TMP/refused-out"
  make_fake_bundle "$bundle"
  jq '."tool-family".provision = [{registry: "group/2026/refused.gguf"}]' "$TMP/bundle/home/families.json" > "$bundle/home/families.json"
  echo '{"group/2026/refused.gguf": "https://models.example/refused.gguf?signature=secret"}' > "$TMP/refused-urls.json"
  echo '{"machine": "refused-phone", "families": "tool-family", "budget_minutes": 10}' > "$TMP/refused-shard.json"
  : > "$TMP/refused-curl.log"
  FAKE_BUNDLE="$bundle" DOWNLOAD_CURL="$SUPPORT/failing-curl" FAKE_CURL_LOG="$TMP/refused-curl.log" \
    run_bundle --shard "$TMP/refused-shard.json" --registry-urls "$TMP/refused-urls.json" --out "$out" > "$TMP/refused.log" 2>&1 ||
    fail "a refused model download stopped the shard: $(cat "$TMP/refused.log")"
  [ "$(wc -l < "$TMP/refused-curl.log" | tr -d ' ')" = 1 ] || fail "the refused download was retried: $(cat "$TMP/refused-curl.log")"
  grep -Eq -- "--max-time [1-9][0-9]* " "$TMP/refused-curl.log" || fail "the shard's download was not limited to its budget: $(cat "$TMP/refused-curl.log")"
  tar -xzf "$out/speech-bench-results.tar.gz" -C "$TMP" ./run.json ./logs/fetch-models.log || fail "the shard wrote no results archive"
  grep -q "failed for good" "$TMP/logs/fetch-models.log" || fail "the archive does not say why the model is missing"
  [ -f "$out/results/cpu/tool-family.json" ] || fail "the shard did not go on to its cells"
  ok "a model download the server refuses is tried once and the shard still writes its results archive"
}

make_failing_tar() {
  mkdir -p "$1"
  cat > "$1/tar" <<TAR
#!/bin/sh
if [ "\$1" = "-czf" ]; then echo "partial" > "\$2"; echo "tar: write error" >&2; exit $TAR_FAILURE_EXIT_CODE; fi
exec "$(command -v tar)" "\$@"
TAR
  chmod +x "$1/tar"
}

check_bundle_publishes_no_partial_archive() {
  local out="$TMP/unarchived-out" spec
  make_failing_tar "$TMP/failing-tar"
  if PATH="$TMP/failing-tar:$PATH" run_bundle --machine test-phone --out "$out" > "$TMP/unarchived.log" 2>&1; then
    fail "run-bundle.sh succeeded although the archive could not be written"
  fi
  [ ! -e "$out/speech-bench-results.tar.gz" ] || fail "a partly written archive was published"
  grep -q "the results could not be archived" "$TMP/unarchived.log" || fail "the archive failure was not logged: $(cat "$TMP/unarchived.log")"
  [ -f "$out/results/cpu/tool-family.json" ] || fail "the shard did not run before the archive failed"
  for spec in $TEST_SPECS; do
    grep -q 'test "$BENCH_STATUS" -eq 0 && test -s' "$spec" || fail "$spec passes a shard whose run-bundle.sh failed"
  done
  ok "a results archive that cannot be written whole is not published, and the run and its test spec fail"
}

archive_shard() {
  local name="$1" family="$2" shard="$TMP/shard-$1"
  mkdir -p "$shard/results/cpu" "$shard/logs" "$TMP/downloads/$name"
  echo '{"status": "ok"}' > "$shard/results/cpu/$family.json"
  echo "log" > "$shard/logs/fetch-models.log"
  echo '{"hostname": "phone"}' > "$shard/machine.json"
  echo '{}' > "$shard/families.json"
  jq -n --arg family "$family" '{engine: {sha: "abc"}, models: [{name: "shared.gguf"}, {name: ($family + ".gguf")}]}' > "$shard/pins.json"
  jq -n --arg family "$family" --arg started "$3" --arg finished "$4" \
    '{machine: "phone", started: $started, finished: $finished, backends: "cpu", requested_families: $family, families: $family}' > "$shard/run.json"
  tar -czf "$TMP/downloads/$name/run_speech-bench-results.tar.gz" -C "$shard" .
}

plan_row() {
  jq -cn --arg machine "$1" --argjson shard "$2" --arg families "$3" \
    '{machine: $machine, platform: "Android", model: "Planned Phone", shard: $shard, families: $families, backends: "cpu,opencl",
      skip_cells: "c:opencl"}'
}

summarize_collected() {
  local tree="$1"
  python3 "$DESKTOP/summarize.py" --run-dir "$tree" --families "$TMP/collect-families.json" --backends "$(jq -r .backends "$tree/run.json")" \
    --families-selected "$(jq -r .families "$tree/run.json")" --skip-cells "$(jq -r '.skipped_cells // ""' "$tree/run.json")" > /dev/null
}

check_collect_reports_missing_shards() {
  local out="$TMP/collected-plan"
  jq -n --argjson spec "$(family_spec bin/a 20)" '{a: $spec, b: $spec, c: $spec}' > "$TMP/collect-families.json"
  jq -s -c '.' <(plan_row phone 1 a) <(plan_row phone 2 b) <(plan_row lost-phone 1 c) > "$TMP/collect-plan.json"
  mkdir -p "$TMP/one-download"
  cp -R "$TMP/downloads/one" "$TMP/one-download/one"
  bash "$HERE/collect-results.sh" --from "$TMP/one-download" --out "$out" --plan "$TMP/collect-plan.json" \
    --families-json "$TMP/collect-families.json" 2> "$TMP/collect-plan.err" || fail "collect-results.sh --plan failed: $(cat "$TMP/collect-plan.err")"
  jq -e '.families == "a,b" and .requested_families == "a,b" and .missing_shards == [{shard: 2, families: "b"}]' "$out/phone/run.json" > /dev/null ||
    fail "run.json with a missing shard: $(cat "$out/phone/run.json")"
  jq -e '.status == "incomplete" and (.notes | contains("shard 2"))' "$out/phone/results/cpu/b.json" > /dev/null || fail "the missing shard's cell"
  [ "$(jq -r .status "$out/phone/results/cpu/a.json")" = "ok" ] || fail "the returned shard's result was replaced"
  grep -q "phone shard 2 returned no results (b)" "$TMP/collect-plan.err" || fail "the missing shard was not reported: $(cat "$TMP/collect-plan.err")"
  jq '. + {backends: "cpu"}' "$out/phone/run.json" > "$out/phone/run.next" && mv "$out/phone/run.next" "$out/phone/run.json"
  cp "$TMP/collect-families.json" "$out/phone/families.json"
  summarize_collected "$out/phone" || fail "summarize.py failed on a tree with a missing shard"
  jq -e '.run.status == "partial" and .counts.expected == 2 and .counts.ok == 1' "$out/phone/summary.json" > /dev/null ||
    fail "a phone with a missing shard counts as: $(jq -c '[.run.status, .counts]' "$out/phone/summary.json")"
  jq -e '.problems | any(contains("b on cpu incomplete: shard 2 returned no results"))' "$out/phone/summary.json" > /dev/null ||
    fail "the report does not name the missing shard: $(jq -c .problems "$out/phone/summary.json")"
  jq -e '.machine == "lost-phone" and .families == "c" and .backends == "cpu,opencl" and .skipped_cells == "c:opencl"
    and .missing_shards == [{shard: 1, families: "c"}]' "$out/lost-phone/run.json" > /dev/null || fail "run.json of a phone without any archive"
  summarize_collected "$out/lost-phone" || fail "summarize.py failed on a phone without any archive"
  jq -e '.run.status == "failed" and .counts.expected == 1 and .counts.ok == 0' "$out/lost-phone/summary.json" > /dev/null ||
    fail "a phone without any archive counts as: $(jq -c '[.run.status, .counts]' "$out/lost-phone/summary.json")"
  if bash "$HERE/collect-results.sh" --from "$TMP/one-download" --out "$TMP/collected-bad" --plan "$TMP/collect-plan.json" 2> /dev/null; then
    fail "a plan without family specs was accepted"
  fi
  ok "a planned shard that returns nothing stays in the expected cells as incomplete, for a phone with and without other results"
}

check_collect_survives_unreadable_archive() {
  local out="$TMP/collected-truncated" from="$TMP/truncated-downloads"
  mkdir -p "$from/two"
  cp -R "$TMP/downloads/one" "$from/one"
  head -c "$TRUNCATED_ARCHIVE_BYTES" "$TMP/downloads/two/run_speech-bench-results.tar.gz" > "$from/two/run_speech-bench-results.tar.gz"
  jq -s -c '.' <(plan_row phone 1 a) <(plan_row phone 2 b) > "$TMP/truncated-plan.json"
  bash "$HERE/collect-results.sh" --from "$from" --out "$out" --plan "$TMP/truncated-plan.json" \
    --families-json "$TMP/collect-families.json" 2> "$TMP/truncated.err" || fail "a partly written archive stopped the collection: $(cat "$TMP/truncated.err")"
  [ "$(jq -r .status "$out/phone/results/cpu/a.json")" = "ok" ] || fail "the readable shard was not collected"
  [ "$(jq -r .status "$out/phone/results/cpu/b.json")" = "incomplete" ] || fail "the unreadable shard's cells are not reported as incomplete"
  jq -e '.missing_shards == [{shard: 2, families: "b"}]' "$out/phone/run.json" > /dev/null || fail "run.json: $(cat "$out/phone/run.json")"
  grep -q "two/run_speech-bench-results.tar.gz cannot be read as a results archive" "$TMP/truncated.err" ||
    fail "the unreadable archive was not named: $(cat "$TMP/truncated.err")"
  ok "a partly written shard archive is reported and counted as missing while the other shards are collected"
}

check_collect_merges_shards() {
  archive_shard one a 2026-01-01T10:00:00Z 2026-01-01T10:30:00Z
  archive_shard two b 2026-01-01T09:00:00Z 2026-01-01T11:00:00Z
  bash "$HERE/collect-results.sh" --from "$TMP/downloads" --out "$TMP/collected" || fail "collect-results.sh failed"
  [ -f "$TMP/collected/phone/results/cpu/a.json" ] && [ -f "$TMP/collected/phone/results/cpu/b.json" ] || fail "shard results were not merged"
  jq -e '.families == "a,b" and .started == "2026-01-01T09:00:00Z" and .finished == "2026-01-01T11:00:00Z"' "$TMP/collected/phone/run.json" > /dev/null ||
    fail "merged run.json: $(cat "$TMP/collected/phone/run.json")"
  [ "$(jq -r '[.models[].name] | join(",")' "$TMP/collected/phone/pins.json")" = "a.gguf,b.gguf,shared.gguf" ] || fail "merged pins"
  [ -f "$TMP/collected/phone/logs/shard-1/fetch-models.log" ] && [ -f "$TMP/collected/phone/logs/shard-2/fetch-models.log" ] || fail "shard logs"
  if bash "$HERE/collect-results.sh" --from "$TMP/device-bin" --out "$TMP/collected-none" 2> /dev/null; then fail "an empty download passed"; fi
  ok "shard archives merge into one result tree per phone"
}

check_trigger_saves_reports() {
  local home="$TMP/mobile-home" run
  mkdir -p "$TMP/gh-results/test-phone" "$home"
  tar -xzf "$TMP/bundle-out/speech-bench-results.tar.gz" -C "$TMP/gh-results/test-phone"
  jq '. + {backends: "cpu,opencl", skipped_cells: "tool-family:opencl"}' "$TMP/bundle-out/run.json" > "$TMP/gh-results/test-phone/run.json"
  MOBILE_HOME="$home" CONFIG_FILE="$TMP/none" EXTRA_PATH="$SUPPORT" FAKE_GH_LOG="$TMP/gh.log" FAKE_GH_RESULTS="$TMP/gh-results" \
    RUN_LOOKUP_SECONDS=0 bash "$HERE/trigger.sh" --families tool-family --label ci --no-mail > "$TMP/trigger.log" 2>&1 ||
    fail "trigger.sh failed: $(cat "$TMP/trigger.log")"
  run="$home/test-phone/runs/$(date +%F)-ci"
  [ -f "$run/DONE" ] && [ -f "$run/report.md" ] || fail "no saved report under $run: $(cat "$TMP/trigger.log")"
  jq -e '.counts.ok == 1 and .counts.expected == 1' "$run/summary.json" > /dev/null || fail "summary counts with a skipped cell: $(jq -c .counts "$run/summary.json")"
  grep -q "test-phone" "$run/report.md" || fail "the report does not name the phone"
  grep -q "workflow run speech-benchmark-mobile.yml --repo tetherto/qvac-fabric --ref temp-12429 -f devices=all -f families=tool-family -f quick=false -f request_id=" "$TMP/gh.log" ||
    fail "dispatch arguments: $(cat "$TMP/gh.log")"
  grep -q "run download 4242" "$TMP/gh.log" ||
    fail "the run was not picked by its whole title and ref among runs that share the request's prefix: $(grep "run download" "$TMP/gh.log")"
  grep -q '^run-name: speech-benchmark-mobile \${{ inputs.request_id }}$' "$WORKFLOW_FILE" || fail "the workflow's run name is not the title the trigger looks for"
  ok "the trigger starts the workflow, finds its own run by title and ref, downloads its results and saves a report per phone"
}

trigger_for_test_phone() {
  MOBILE_HOME="$TMP/mobile-home" CONFIG_FILE="$TMP/none" EXTRA_PATH="$SUPPORT" FAKE_GH_LOG="$TMP/gh.log" FAKE_GH_RESULTS="$1" \
    RUN_LOOKUP_SECONDS=0 bash "$HERE/trigger.sh" --families tool-family --label ci --no-mail
}

check_trigger_retry_replaces_the_run() {
  local run="$TMP/mobile-home/test-phone/runs/$(date +%F)-ci" lost="$TMP/gh-lost-results"
  [ "$(jq -r .pins.engine.sha "$run/summary.json")" = "abc" ] && [ -f "$run/pins.json" ] || fail "the first attempt saved no source pins"
  mkdir -p "$TMP/no-downloads"
  jq -s -c '.' <(plan_row test-phone 1 tool-family) > "$TMP/lost-plan.json"
  bash "$HERE/collect-results.sh" --from "$TMP/no-downloads" --out "$lost" --plan "$TMP/lost-plan.json" \
    --families-json "$TMP/bundle/home/families.json" 2> /dev/null || fail "collect-results.sh failed for a run without any archive"
  trigger_for_test_phone "$lost" > "$TMP/retry-trigger.log" 2>&1 || fail "the retry failed: $(cat "$TMP/retry-trigger.log")"
  [ ! -e "$run/pins.json" ] || fail "the retry kept the source pins of the earlier attempt"
  jq -e '(.pins | length) == 0 and .machine == {hostname: "test-phone", os: "Android", device: {model: "Planned Phone"}}' \
    "$run/summary.json" > /dev/null || fail "the retry's report inherits the earlier attempt: $(jq -c '[.pins, .machine]' "$run/summary.json")"
  jq -e '.run.status == "failed" and .counts.ok == 0 and .counts.expected == 2' "$run/summary.json" > /dev/null ||
    fail "the retry without results counts as: $(jq -c '[.run.status, .counts]' "$run/summary.json")"
  [ ! -e "$run/logs/fetch-models.log" ] && [ -f "$run/DONE" ] || fail "files of the earlier attempt are still in the run directory"
  [ -z "$(find "$TMP/mobile-home/test-phone/runs" -mindepth 1 -maxdepth 1 -name '.*')" ] || fail "the replacement left a staging directory"
  ok "a retry with the same label replaces the run directory, so a phone that returns nothing inherits no device or source data"
}

with_fake_crontab() { PATH="$SUPPORT:$PATH" FAKE_CRONTAB="${FAKE_CRONTAB:-$TMP/crontab}" "$@"; }

trigger_cron_line() { echo "0 $1 * * ${3:-$SUNDAY} MOBILE_HOME=$2 /bin/bash $2/tools/trigger.sh >> $2/cron.log 2>&1 $TRIGGER_CRON_TAG"; }

check_trigger_installs_like_a_desktop_machine() {
  local home="$TMP/trigger-home" desktop_home="$TMP/desktop-home" desktop_line tool
  with_fake_crontab bash "$DESKTOP/install.sh" --bench-home "$desktop_home" --hour "$TRIGGER_HOUR" > /dev/null || fail "the desktop install.sh failed"
  desktop_line="$(cat "$TMP/crontab")"
  with_fake_crontab bash "$HERE/install-trigger.sh" --bench-home "$home" --hour "$TRIGGER_HOUR" > "$TMP/install-trigger.log" 2>&1 ||
    fail "install-trigger.sh failed: $(cat "$TMP/install-trigger.log")"
  [ "$(cat "$TMP/crontab")" = "$desktop_line"$'\n'"$(trigger_cron_line "$TRIGGER_HOUR" "$home")" ] ||
    fail "the crontab after the trigger install: $(cat "$TMP/crontab")"
  for tool in trigger.sh install-trigger.sh weekly.sh scheduler.sh; do
    [ -x "$home/tools/$tool" ] || fail "install-trigger.sh did not install $tool"
  done
  [ "$(ls -l "$home/config.env" | cut -c5-10)" = "------" ] || fail "the trigger's config.env is not private"
  with_fake_crontab bash "$home/tools/install-trigger.sh" --bench-home "$home" --hour "$MOVED_TRIGGER_HOUR" > "$TMP/reinstall-trigger.log" 2>&1 ||
    fail "install-trigger.sh from the installed tools failed: $(cat "$TMP/reinstall-trigger.log")"
  [ "$(cat "$TMP/crontab")" = "$desktop_line"$'\n'"$(trigger_cron_line "$MOVED_TRIGGER_HOUR" "$home")" ] ||
    fail "the crontab after moving the trigger's hour: $(cat "$TMP/crontab")"
  BENCH_HOME="$desktop_home" MOBILE_HOME="$TMP/trigger-env-home" bash "$HERE/install-trigger.sh" --no-cron > /dev/null || fail "install-trigger.sh --no-cron"
  [ -x "$TMP/trigger-env-home/tools/trigger.sh" ] && [ ! -e "$desktop_home/tools/trigger.sh" ] ||
    fail "install-trigger.sh did not install into MOBILE_HOME, or wrote into the desktop bench home"
  if bash "$HERE/install-trigger.sh" --bench-home "$home" --no-cron --hour 99 > /dev/null 2>&1; then fail "install-trigger.sh accepted hour 99"; fi
  ok "the trigger installs like a desktop machine: tools, private config and its own crontab line next to the desktop one"
}

installed_trigger_for_test_phone() {
  MOBILE_HOME="$TMP/trigger-home" CONFIG_FILE="$TMP/none" EXTRA_PATH="$SUPPORT" FAKE_GH_LOG="$1" FAKE_GH_RESULTS="$TMP/gh-results" \
    RUN_LOOKUP_SECONDS=0 bash "$TMP/trigger-home/tools/trigger.sh" --families tool-family --label ci --no-mail
}

check_installed_trigger_saves_reports() {
  local home="$TMP/trigger-home" run
  run="$home/test-phone/runs/$(date +%F)-ci"
  installed_trigger_for_test_phone "$TMP/gh-installed.log" > "$TMP/installed-trigger.log" 2>&1 ||
    fail "the installed trigger.sh failed: $(cat "$TMP/installed-trigger.log")"
  [ -f "$run/DONE" ] && [ -f "$run/report.md" ] || fail "the installed trigger saved no report under $run: $(cat "$TMP/installed-trigger.log")"
  [ ! -e "$home/run.lock" ] || fail "the trigger left its run lock behind"
  ok "the installed copy of the trigger runs from the bench home's tools and saves the report there"
}

check_trigger_refuses_a_second_run() {
  local home="$TMP/trigger-home"
  mkdir "$home/run.lock"
  echo "$$ 2026-01-01T00:00:00Z" > "$home/run.lock/owner"
  : > "$TMP/gh-locked.log"
  if installed_trigger_for_test_phone "$TMP/gh-locked.log" > "$TMP/locked-trigger.log" 2>&1; then fail "a second trigger ran next to a live one"; fi
  grep -q "another trigger.sh run holds $home/run.lock ($$ " "$TMP/locked-trigger.log" || fail "the refusal does not name the holder: $(cat "$TMP/locked-trigger.log")"
  [ ! -s "$TMP/gh-locked.log" ] || fail "the refused trigger still reached GitHub: $(cat "$TMP/gh-locked.log")"
  [ -d "$home/run.lock" ] || fail "the refused trigger removed the lock of the live one"
  rm -rf "$home/run.lock"
  ok "a second trigger for the same home stops before it starts a workflow"
}

printed_smoke_command() { sed -n 's/.*then try: \(.*\))$/\1/p' "$1"; }

check_printed_smoke_command_runs_in_the_installed_home() {
  local home="$TMP/custom-home" account="$TMP/account" command
  mkdir -p "$account/speech-bench-mobile"
  echo "GITHUB_REPO=default/repo" > "$account/speech-bench-mobile/config.env"
  bash "$HERE/install-trigger.sh" --bench-home "$home" --no-cron > "$TMP/install-custom.log" 2>&1 || fail "install-trigger.sh into a custom home: $(cat "$TMP/install-custom.log")"
  echo "GITHUB_REPO=custom/repo" >> "$home/config.env"
  command="$(printed_smoke_command "$TMP/install-custom.log")"
  [ "$command" = "MOBILE_HOME=$home $home/tools/trigger.sh --quick --no-mail" ] || fail "the printed smoke command: '$command'"
  env -u MOBILE_HOME -u CONFIG_FILE HOME="$account" EXTRA_PATH="$SUPPORT" FAKE_GH_LOG="$TMP/gh-custom.log" FAKE_GH_RESULTS="$TMP/gh-results" \
    RUN_LOOKUP_SECONDS=0 bash -c "$command" > "$TMP/custom-trigger.log" 2>&1 || fail "the printed smoke command failed: $(cat "$TMP/custom-trigger.log")"
  grep -q "^workflow run .* --repo custom/repo .* -f quick=true " "$TMP/gh-custom.log" ||
    fail "the printed smoke command did not read the installed home's config: $(cat "$TMP/gh-custom.log")"
  [ -f "$home/test-phone/runs/$(date +%F)-quick/DONE" ] || fail "the printed smoke command saved no run under $home"
  ok "the smoke command the installer prints runs in the home it installed, not in the account's default one"
}

check_trigger_installs_from_a_relative_home() {
  local elsewhere="$TMP/elsewhere"
  mkdir -p "$elsewhere" "$TMP/account"
  ( cd "$elsewhere" && HOME="$TMP/account" FAKE_CRONTAB="$TMP/crontab-relative" with_fake_crontab \
      bash "$HERE/install-trigger.sh" --bench-home ./mobile --hour "$TRIGGER_HOUR" > "$TMP/install-relative.log" 2>&1 ) ||
    fail "install-trigger.sh with a relative home: $(cat "$TMP/install-relative.log")"
  [ "$(cat "$TMP/crontab-relative")" = "$(trigger_cron_line "$TRIGGER_HOUR" "$elsewhere/mobile")" ] ||
    fail "the crontab line of a relative home: $(cat "$TMP/crontab-relative")"
  [ -x "$elsewhere/mobile/tools/trigger.sh" ] && [ ! -e "$TMP/account/mobile" ] || fail "the relative home was not resolved against the working directory"
  ( cd "$elsewhere" && MOBILE_HOME="from-env" bash "$HERE/install-trigger.sh" --no-cron > "$TMP/install-relative-env.log" 2>&1 ) ||
    fail "install-trigger.sh with a relative MOBILE_HOME: $(cat "$TMP/install-relative-env.log")"
  grep -q -F "then try: MOBILE_HOME=$elsewhere/from-env $elsewhere/from-env/tools/trigger.sh" "$TMP/install-relative-env.log" ||
    fail "a relative MOBILE_HOME was not made absolute: $(cat "$TMP/install-relative-env.log")"
  ok "a relative home is resolved against the working directory, so the crontab line holds absolute paths"
}

wait_for_content() {
  local attempt
  for (( attempt = 0; attempt < FILE_WAIT_ATTEMPTS; attempt++ )); do
    if [ -s "$1" ]; then return 0; fi
    sleep "$FILE_WAIT_SECONDS"
  done
  return 1
}

wait_for_refusal() {
  local attempt
  for (( attempt = 0; attempt < FILE_WAIT_ATTEMPTS; attempt++ )); do
    if grep -q -F "$REFUSAL" "$@"; then return 0; fi
    sleep "$FILE_WAIT_SECONDS"
  done
  return 1
}

wait_until_gone() {
  local attempt
  for (( attempt = 0; attempt < FILE_WAIT_ATTEMPTS; attempt++ )); do
    if ! kill -0 "$1" 2> /dev/null; then return 0; fi
    sleep "$FILE_WAIT_SECONDS"
  done
  return 1
}

check_two_triggers_share_a_stale_lock() {
  local home="$TMP/trigger-home" log="$TMP/gh-contest.log" hold="$TMP/gh-hold" first second first_code=0 second_code=0
  mkdir "$home/run.lock"
  echo "$NEVER_A_PID 2026-01-01T00:00:00Z" > "$home/run.lock/owner"
  : > "$log"
  touch "$hold"
  FAKE_GH_HOLD="$hold" installed_trigger_for_test_phone "$log" > "$TMP/contest-first.log" 2>&1 &
  first=$!
  FAKE_GH_HOLD="$hold" installed_trigger_for_test_phone "$log" > "$TMP/contest-second.log" 2>&1 &
  second=$!
  wait_for_refusal "$TMP/contest-first.log" "$TMP/contest-second.log" || true
  wait_for_content "$log" || true
  rm -f "$hold"
  wait "$first" || first_code=$?
  wait "$second" || second_code=$?
  [ "$(grep -c "^workflow run" "$log")" = 1 ] || fail "two triggers on one stale lock started $(grep -c "^workflow run" "$log") workflows"
  [ "$first_code $second_code" = "0 1" ] || [ "$first_code $second_code" = "1 0" ] ||
    fail "exit codes of two triggers on one stale lock: $first_code $second_code"
  [ "$(cat "$TMP/contest-first.log" "$TMP/contest-second.log" | grep -c -F "$REFUSAL")" = 1 ] || fail "the trigger that lost the stale lock did not say so"
  [ ! -e "$home/run.lock" ] || fail "the trigger that took the stale lock over left it behind"
  ok "of two triggers that find the same stale lock, one takes it over and the other stops before it starts a workflow"
}

stop_scheduler_of() {
  local pid children
  pid="$(cat "$1/scheduler.pid")"
  children="$(pgrep -P "$pid" || true)"
  kill "$pid" $children 2> /dev/null || true
}

replace_installed_trigger_with_recorder() {
  printf '#!/bin/bash\necho "$MOBILE_HOME" > "%s"\n' "$2" > "$1/tools/trigger.sh"
}

with_fixed_clock() {
  PATH="$FIXED_CLOCK:$PATH" FIXED_WEEKDAY="$SCHEDULED_WEEKDAY" FIXED_HOUR="$SCHEDULED_HOUR" FIXED_MINUTE="$MINUTE_PAST_THE_SCHEDULE" \
    FIXED_DAY="$SCHEDULED_DAY" "$@"
}

install_trigger_without_cron() {
  FAKE_CRONTAB_REFUSES=1 CONFIG_FILE="$TMP/none" EXTRA_PATH="$SUPPORT" FAKE_GH_LOG="$TMP/gh-scheduled.log" with_fixed_clock with_fake_crontab \
    bash "$1/tools/install-trigger.sh" --bench-home "$1" --weekday "$2" --hour "$SCHEDULED_HOUR" --minute "$SCHEDULED_MINUTE"
}

check_scheduler_runs_the_trigger_without_cron() {
  local home="$TMP/trigger-home" ran="$TMP/trigger-ran"
  replace_installed_trigger_with_recorder "$home" "$ran"
  install_trigger_without_cron "$home" "$SCHEDULED_WEEKDAY" > "$TMP/install-fallback.log" 2>&1 ||
    fail "install-trigger.sh with a refused crontab: $(cat "$TMP/install-fallback.log")"
  grep -q "scheduler.sh (pid $(cat "$home/scheduler.pid")) runs trigger.sh" "$TMP/install-fallback.log" ||
    fail "install-trigger.sh did not fall back to the scheduler: $(cat "$TMP/install-fallback.log")"
  wait_for_content "$ran" || { stop_scheduler_of "$home"; fail "the scheduler did not run the trigger at its time"; }
  stop_scheduler_of "$home"
  [ "$(cat "$ran")" = "$home" ] || fail "the scheduled trigger got MOBILE_HOME '$(cat "$ran")'"
  ok "without cron the scheduler runs the trigger at its time, in the home it was installed for"
}

wait_for_child() {
  local attempt
  for (( attempt = 0; attempt < FILE_WAIT_ATTEMPTS; attempt++ )); do
    if pgrep -P "$1" -x "$2" > /dev/null; then return 0; fi
    sleep "$FILE_WAIT_SECONDS"
  done
  return 1
}

start_bystander() { ( sleep "$BYSTANDER_SECONDS" > /dev/null 2>&1 & echo $! > "$1" ); }

check_cron_replaces_the_fallback_scheduler() {
  local home="$TMP/trigger-home" store="$TMP/crontab-later" scheduler sleeper bystander
  install_trigger_without_cron "$home" "$ANOTHER_WEEKDAY" > "$TMP/install-before-cron.log" 2>&1 ||
    fail "install-trigger.sh with a refused crontab: $(cat "$TMP/install-before-cron.log")"
  scheduler="$(cat "$home/scheduler.pid")"
  wait_for_child "$scheduler" sleep || fail "the fallback scheduler is not waiting for its time"
  sleeper="$(pgrep -P "$scheduler" -x sleep)"
  FAKE_CRONTAB="$store" with_fake_crontab bash "$home/tools/install-trigger.sh" --bench-home "$home" --weekday "$SCHEDULED_WEEKDAY" \
    --hour "$TRIGGER_HOUR" > "$TMP/install-with-cron.log" 2>&1 || fail "install-trigger.sh once cron accepts the write: $(cat "$TMP/install-with-cron.log")"
  kill "$sleeper" 2> /dev/null || true
  wait_until_gone "$scheduler" || { kill "$scheduler"; fail "the fallback scheduler outlived a successful crontab install"; }
  [ ! -e "$home/scheduler.pid" ] || fail "the stopped scheduler's pid file was kept"
  [ "$(cat "$store")" = "$(trigger_cron_line "$TRIGGER_HOUR" "$home" "$SCHEDULED_WEEKDAY")" ] || fail "the crontab once cron accepts the write: $(cat "$store")"
  start_bystander "$home/scheduler.pid"
  bystander="$(cat "$home/scheduler.pid")"
  FAKE_CRONTAB="$store" with_fake_crontab bash "$home/tools/install-trigger.sh" --bench-home "$home" --hour "$TRIGGER_HOUR" > /dev/null 2>&1 ||
    fail "install-trigger.sh with a pid file that names another program"
  kill "$bystander" 2> /dev/null || fail "the installer stopped a program that is not its scheduler"
  wait_until_gone "$bystander" || fail "the bystander program is still running"
  [ ! -e "$home/scheduler.pid" ] || fail "a pid file that names another program was kept"
  ok "a crontab install stops the fallback scheduler of an earlier install, and only that program"
}

make_fake_ios_app() {
  local app="$TMP/ios-build/SpeechBenchHost.app"
  make_fake_tool
  mkdir -p "$app/Frameworks"
  cp "$TMP/build/bin/tool" "$app/Frameworks/tool.bundle"
  echo "$1" > "$app/build-id"
}

run_through_ios_wrapper() {
  TMPDIR="$TMP/out" XCRUN="$SUPPORT/xcrun" FAKE_IOS_ROOT="$TMP/ios-$IOS_TRANSPORT" FAKE_XCRUN_LOG="$TMP/xcrun-$IOS_TRANSPORT.log" \
    PYMOBILEDEVICE3="$SUPPORT/pymobiledevice3" CURL="$SUPPORT/appium-curl" FAKE_AFC_LOG="$TMP/afc.log" FAKE_APPIUM_LOG="$TMP/appium.log" \
    IOS_BENCH_APPIUM_SESSION_URL="$FARM_SESSION_URL" IOS_BENCH_POLL_SECONDS=0 IOS_BENCH_PROGRAM_SET="${IOS_PROGRAM_SET:-}" \
    IOS_BENCH_TRANSPORT="$IOS_TRANSPORT" IOS_BENCH_DEVICE=test-phone IOS_BENCH_APP="${IOS_APP-$TMP/ios-build/SpeechBenchHost.app}" \
    bash "$HERE/ios-exec.sh" "$@"
}

ios_work_dir() { echo "$TMP/ios-$IOS_TRANSPORT/data/$IOS_WORK_DIR"; }

run_fake_tool_on_ios() {
  local code=0
  rm -f "$TMP/out/result.json"
  run_through_ios_wrapper "$@" "$TMP/build/bin/tool" --model "$TMP/models/model.gguf" --out "$TMP/out/result.json" --level 3 \
    > "$TMP/ios.out" 2> "$TMP/ios.err" || code=$?
  echo "$code"
}

check_ios_run_round_trip() {
  [ "$(run_fake_tool_on_ios -v)" = "$TOOL_EXIT_CODE" ] || fail "ios-exec.sh ($IOS_TRANSPORT) did not return the tool's exit code: $(cat "$TMP/ios.err")"
  [ "$(cat "$TMP/out/result.json")" = "weights" ] || fail "the output written on the $IOS_TRANSPORT did not come back"
  [ "$(cat "$TMP/ios.out")" = "level 3" ] || fail "plain arguments changed on the $IOS_TRANSPORT: $(cat "$TMP/ios.out")"
  [ -f "$(ios_work_dir)/host$TMP/models/model.gguf" ] || fail "the model was not pushed under the $IOS_TRANSPORT mirror"
  grep -q '^Remote wall clock (ms): [0-9]' "$TMP/ios.err" || fail "no wall clock from the $IOS_TRANSPORT in the wrapper's stderr"
  grep -q '^Maximum resident set size (kbytes): [0-9]' "$TMP/ios.err" || fail "no peak memory from the $IOS_TRANSPORT in the wrapper's stderr"
}

check_ios_wrapper_mirrors_paths() {
  IOS_TRANSPORT=simulator
  make_fake_ios_app "$IOS_FIRST_BUILD_ID"
  check_ios_run_round_trip
  ok "the iOS wrapper pushes inputs into the app's container, pulls outputs back and keeps the exit code"
}

check_ios_wrapper_accepts_darwin_time_flag() {
  [ "$(run_fake_tool_on_ios -l)" = "$TOOL_EXIT_CODE" ] || fail "the -l flag of the macOS time command was not accepted: $(cat "$TMP/ios.err")"
  [ "$(cat "$TMP/ios.out")" = "level 3" ] || fail "the -l flag reached the program: $(cat "$TMP/ios.out")"
  ok "the iOS wrapper also accepts the flag run-family.sh passes to time on macOS"
}

check_ios_wrapper_resolves_linked_output_directory() {
  local code=0
  ln -s "$TMP/out" "$TMP/out-link"
  rm -f "$TMP/out/result.json"
  run_through_ios_wrapper "$TMP/build/bin/tool" --model "$TMP/models/model.gguf" --out "$TMP/out-link/result.json" --level 3 \
    > /dev/null 2>&1 || code=$?
  [ "$code" = "$TOOL_EXIT_CODE" ] || fail "run with a linked output directory returned $code"
  [ "$(cat "$TMP/out/result.json")" = "weights" ] || fail "an output named through a link to the temporary directory did not come back"
  ok "an output that does not exist yet is recognised through a symbolic link to the temporary directory"
}

installs_logged() { grep -c "simctl install" "$TMP/xcrun-simulator.log" || true; }

check_ios_wrapper_installs_changed_app() {
  local before
  before="$(installs_logged)"
  run_fake_tool_on_ios > /dev/null
  [ "$(installs_logged)" = "$before" ] || fail "an unchanged app was installed again"
  make_fake_ios_app "$IOS_SECOND_BUILD_ID"
  run_fake_tool_on_ios > /dev/null
  [ "$(cat "$TMP/ios-simulator/app/build-id")" = "$IOS_SECOND_BUILD_ID" ] || fail "a rebuilt app was not installed"
  ok "the iOS wrapper installs the host app only when its build differs from the installed one"
}

check_ios_wrapper_reports_missing_result() {
  local code
  code="$(FAKE_IOS_LAUNCH_FAILS=1 run_fake_tool_on_ios)"
  [ "$code" = "$IOS_MISSING_RESULT_EXIT_CODE" ] || fail "a run whose app never started returned $code"
  grep -q "did not report a result" "$TMP/ios.err" || fail "the missing result was not explained: $(cat "$TMP/ios.err")"
  [ ! -s "$TMP/ios.out" ] || fail "output of an earlier run was replayed: $(cat "$TMP/ios.out")"
  [ ! -e "$TMP/out/result.json" ] || fail "an output of an earlier run was pulled back"
  ok "a launch that produces no result fails with an explanation and replays nothing from an earlier run"
}

check_ios_wrapper_reports_interrupted_program() {
  local code
  code="$(FAKE_IOS_PROGRAM_CRASHES=1 run_fake_tool_on_ios)"
  [ "$code" = "$IOS_MISSING_RESULT_EXIT_CODE" ] || fail "a program that stopped without an exit code returned $code"
  grep -q "stopped before it reported an exit code" "$TMP/ios.err" || fail "the interruption was not explained: $(cat "$TMP/ios.err")"
  [ "$(cat "$TMP/ios.out")" = "level 3" ] || fail "the output written before the interruption was lost"
  code="$(run_through_ios_wrapper "$TMP/build/bin/absent" 2> "$TMP/ios.err" || echo $?)"
  [ "$code" != 0 ] && grep -q "cannot load program absent" "$TMP/ios.err" || fail "a program the app does not host: code '$code', $(cat "$TMP/ios.err")"
  ok "a program that stops without an exit code, and a program the app does not host, fail with what they printed"
}

check_ios_wrapper_maintenance() {
  run_through_ios_wrapper --release "$TMP/models" || fail "ios-exec.sh --release failed"
  [ ! -e "$(ios_work_dir)/host$TMP/models" ] || fail "released model files are still in the app's container"
  ok "the iOS wrapper releases mirrored files from the app's container"
}

check_ios_wrapper_probes_device() {
  run_through_ios_wrapper --probe > "$TMP/ios-probe.txt" || fail "ios-exec.sh --probe failed"
  [ "$(grep -cE '^(physical_memory_kib|thermal_state|processor_count) [0-9]+$' "$TMP/ios-probe.txt")" = 3 ] ||
    fail "--probe lacks memory, thermal state or processor count: $(cat "$TMP/ios-probe.txt")"
  grep -q "^device_model iPhone17,1$" "$TMP/ios-probe.txt" || fail "--probe reports no device model"
  grep -q "^device_name Test iPhone$" "$TMP/ios-probe.txt" || fail "--probe cut a value with a space: $(cat "$TMP/ios-probe.txt")"
  grep -q "^system_version 26.5$" "$TMP/ios-probe.txt" || fail "--probe reports no system version"
  run_fake_tool_on_ios > /dev/null
  if grep -q "physical_memory_kib" "$TMP/ios.err"; then fail "device facts leaked into a program run"; fi
  ok "the iOS probe reports memory, thermal state, processors, system version and the device model, and only when asked"
}

check_ios_wrapper_version() {
  [ "$(run_through_ios_wrapper --version)" = "ios-exec" ] || fail "ios-exec.sh --version"
  if run_through_ios_wrapper 2> /dev/null; then fail "ios-exec.sh accepted an empty command"; fi
  if IOS_TRANSPORT=carrier-pigeon run_through_ios_wrapper "$TMP/build/bin/tool" 2> "$TMP/ios.err"; then fail "an unknown transport was accepted"; fi
  grep -q "carrier-pigeon" "$TMP/ios.err" || fail "the rejection does not name the transport: $(cat "$TMP/ios.err")"
  ok "the iOS wrapper answers --version and rejects an empty command and an unknown transport"
}

check_ios_device_transport() {
  IOS_TRANSPORT=device
  make_fake_ios_app "$IOS_FIRST_BUILD_ID"
  check_ios_run_round_trip
  grep -q "devicectl device install app --device test-phone" "$TMP/xcrun-device.log" || fail "the app was not installed through devicectl"
  grep -q "devicectl device copy to --device test-phone --domain-type appDataContainer --domain-identifier to.tether.qvac.SpeechBenchHost" \
    "$TMP/xcrun-device.log" || fail "files were not copied into the app's data container: $(cat "$TMP/xcrun-device.log")"
  grep -q "devicectl device process launch --device test-phone --terminate-existing --console to.tether.qvac.SpeechBenchHost" \
    "$TMP/xcrun-device.log" || fail "the app was not launched through devicectl"
  ok "the cabled-device transport installs, copies and launches through devicectl"
}

preinstall_farm_app() {
  local app="$1/app"
  make_fake_tool
  mkdir -p "$app/Frameworks"
  cp "$TMP/build/bin/tool" "$app/Frameworks/metal-tool.bundle"
}

logged() { grep -c "$1" "$2" 2> /dev/null || true; }

check_ios_devicefarm_transport() {
  local pushes code
  IOS_TRANSPORT=devicefarm IOS_APP="" IOS_PROGRAM_SET=metal
  preinstall_farm_app "$TMP/ios-devicefarm"
  check_ios_run_round_trip
  grep -q "apps push --udid test-phone --documents $IOS_BUNDLE_ID .*/push-tree/host /$IOS_WORK_DIR" "$TMP/afc.log" ||
    fail "files were not pushed into the app's Documents folder: $(cat "$TMP/afc.log")"
  grep -q "apps pull --udid test-phone --documents $IOS_BUNDLE_ID /$IOS_WORK_DIR/result " "$TMP/afc.log" || fail "the result was not pulled: $(cat "$TMP/afc.log")"
  grep -q "mobile: launchApp $IOS_BUNDLE_ID" "$TMP/appium.log" || fail "the app was not launched through the Appium session"
  pushes="$(logged "push-tree/host" "$TMP/afc.log")"
  [ "$(FAKE_APP_RUNNING_POLLS=$FARM_RUNNING_POLLS run_fake_tool_on_ios)" = "$TOOL_EXIT_CODE" ] || fail "a second run on the Device Farm transport failed"
  [ "$(logged "push-tree/host" "$TMP/afc.log")" = "$pushes" ] || fail "an unchanged model was pushed again"
  [ "$(logged "queryAppState" "$TMP/appium.log")" -gt "$FARM_RUNNING_POLLS" ] || fail "the wrapper did not wait while the app was running"
  run_through_ios_wrapper --release "$TMP/models" || fail "ios-exec.sh --release failed on the Device Farm transport"
  run_fake_tool_on_ios > /dev/null
  [ "$(logged "push-tree/host" "$TMP/afc.log")" -gt "$pushes" ] || fail "a released model was not pushed again"
  code="$(IOS_APP="$TMP/ios-build/SpeechBenchHost.app" run_fake_tool_on_ios)"
  [ "$code" != 0 ] && grep -q "Device Farm installed" "$TMP/ios.err" || fail "an app to install was accepted on the Device Farm transport: $(cat "$TMP/ios.err")"
  unset IOS_APP IOS_PROGRAM_SET
  ok "the Device Farm transport copies through the app's Documents folder, launches through Appium, runs a backend's program set and pushes a model once"
}

check_appium_session_opens() {
  local url
  url="$(APPIUM_SERVER_URL=http://appium.test/wd/hub CURL="$SUPPORT/appium-curl" FAKE_IOS_ROOT="$TMP/ios-devicefarm" FAKE_APPIUM_LOG="$TMP/session.log" \
    bash "$HERE/devicefarm/open-appium-session.sh" --udid farm-udid --app /tmp/host.ipa --agent-build /tmp/wda)" || fail "open-appium-session.sh failed"
  [ "$url" = "$FARM_SESSION_URL" ] || fail "session URL: $url"
  sed -n 's/^session //p' "$TMP/session.log" | jq -e '.capabilities.alwaysMatch | ."appium:udid" == "farm-udid" and ."appium:app" == "/tmp/host.ipa"
    and ."appium:autoLaunch" == false and ."appium:noReset" == true and ."appium:derivedDataPath" == "/tmp/wda"' > /dev/null ||
    fail "session capabilities: $(cat "$TMP/session.log")"
  if APPIUM_READY_ATTEMPTS=1 APPIUM_READY_WAIT_SECONDS=0 CURL="$SUPPORT/appium-curl" FAKE_IOS_ROOT="$TMP/ios-devicefarm" FAKE_APPIUM_DOWN=1 \
    bash "$HERE/devicefarm/open-appium-session.sh" --udid farm-udid 2> "$TMP/session.err"; then fail "a session opened without a server"; fi
  grep -q "no Appium server answers" "$TMP/session.err" || fail "the missing server was not explained: $(cat "$TMP/session.err")"
  ok "the session helper waits for Appium and opens a session that installs the app without starting it"
}

make_fake_ios_bundle() {
  local bundle="$1"
  make_fake_bundle "$bundle"
  mkdir -p "$bundle/home/builds/metal/speech/bin"
  cp "$bundle/home/builds/cpu/speech/bin/tool" "$bundle/home/builds/metal/speech/bin/tool"
  printf 'TARGET=ios\nBACKENDS=metal\nIOS_PLATFORM=device\nIOS_BENCH_TRANSPORT=devicefarm\nFAMILIES_JSON="$BENCH_HOME/families.json"\n' > "$bundle/home/config.env"
  echo '{"families": "tool-family", "backends": "metal"}' > "$bundle/bundle.json"
}

run_ios_bundle() {
  env -u CONFIG_FILE -u BENCH_HOME TMPDIR="$TMP/tmp" XCRUN="$SUPPORT/xcrun" FAKE_IOS_ROOT="$TMP/ios-farm-bundle" \
    PYMOBILEDEVICE3="$SUPPORT/pymobiledevice3" CURL="$SUPPORT/appium-curl" FAKE_AFC_LOG="$TMP/bundle-afc.log" \
    IOS_BENCH_APPIUM_SESSION_URL="$FARM_SESSION_URL" IOS_BENCH_POLL_SECONDS=0 DEVICEFARM_DEVICE_UDID=farm-udid \
    bash "$HERE/run-bundle.sh" --bundle "$TMP/ios-bundle" "$@"
}

check_bundle_runs_on_a_farm_iphone() {
  local out="$TMP/ios-bundle-out"
  mkdir -p "$TMP/tmp" "$TMP/ios-farm-bundle/app/Frameworks"
  printf '#!/bin/sh\nsleep 0.1\n' > "$TMP/ios-farm-bundle/app/Frameworks/metal-tool.bundle"
  make_fake_ios_bundle "$TMP/ios-bundle"
  run_ios_bundle --machine test-iphone --out "$out" > "$TMP/ios-bundle.log" 2>&1 || fail "run-bundle.sh failed for an iOS bundle: $(cat "$TMP/ios-bundle.log")"
  [ "$(jq -r .status "$out/results/metal/tool-family.json")" = "ok" ] ||
    fail "iOS bundle cell: $(cat "$out/results/metal/tool-family.json") $(cat "$out/results/metal/tool-family.log")"
  jq -e '.machine == "test-iphone" and .backends == "metal"' "$out/run.json" > /dev/null || fail "run.json of the iOS bundle"
  grep -q -- "--udid farm-udid" "$TMP/bundle-afc.log" || fail "the Device Farm's phone was not addressed: $(cat "$TMP/bundle-afc.log")"
  [ ! -e "$TMP/ios-bundle/home/builds/ios-probe" ] || fail "the bundle run built a host app instead of using the installed one"
  rm -rf "$TMP/ios-farm-bundle/app"
  if run_ios_bundle --machine test-iphone --out "$TMP/ios-bundle-none" > "$TMP/ios-bundle.log" 2>&1; then fail "a bundle ran without the app on the phone"; fi
  grep -q "host app does not answer" "$TMP/ios-bundle.log" || fail "the unreachable iPhone was not explained: $(cat "$TMP/ios-bundle.log")"
  ok "an iOS bundle runs on the Device Farm's phone through the installed app and says when the app does not answer"
}

presign() {
  AWS="$SUPPORT/bucket-aws" FAKE_AWS_LOG="$TMP/aws.log" FAKE_AWS_MISSING="missing.gguf" bash "$HERE/presign-models.sh" \
    --families-json "$TMP/url-families.json" --bucket test-bucket --region test-region --out "$TMP/presigned.json" "$@" 2> "$TMP/presign.err"
}

check_models_are_presigned() {
  presign --families a --expires-seconds 60 || fail "presign-models.sh failed: $(cat "$TMP/presign.err")"
  [ "$(jq -c . "$TMP/presigned.json")" = '{"group/2026/a.gguf":"https://signed.example/test-bucket/qvac_models_compiled/ggml/group/2026/a.gguf?expires=60"}' ] ||
    fail "presigned URLs: $(cat "$TMP/presigned.json")"
  grep -q "qvac_models_compiled/ggml/group/2026/missing.gguf is not in the model bucket" "$TMP/presign.err" || fail "the missing file was not reported"
  grep -q "s3 presign s3://test-bucket/qvac_models_compiled/ggml/group/2026/a.gguf --region test-region --expires-in 60" "$TMP/aws.log" || fail "presign call: $(cat "$TMP/aws.log")"
  if presign --families other; then fail "an unknown family was presigned"; fi
  jq '.a.provision = [{registry: "group/../secret"}]' "$TMP/url-families.json" > "$TMP/bad-families.json"
  if AWS="$SUPPORT/bucket-aws" bash "$HERE/presign-models.sh" --families a --families-json "$TMP/bad-families.json" --bucket test-bucket \
    --out "$TMP/bad-presigned.json" 2> /dev/null; then fail "a key that leaves the registry prefix was presigned"; fi
  ok "registry files of the requested families get download URLs, a missing file gets a warning, and odd keys are refused"
}

make_backend_app() {
  local app="$TMP/ios-merge/$1/SpeechBenchHost.app"
  mkdir -p "$app/Frameworks"
  echo "$1 program" > "$app/Frameworks/tool.bundle"
  bash "$SUPPORT/PlistBuddy" -c "Add :tool string entry_of_$1" "$app/programs.plist"
}

merge_ios() {
  XCRUN="$SUPPORT/xcrun" PLIST_BUDDY="$SUPPORT/PlistBuddy" FAKE_IOS_ROOT="$TMP/ios-simulator" bash "$HERE/build-ios.sh" \
    --out "$TMP/ios-merge" --platform device "$@" > "$TMP/merge.log" 2>&1
}

check_ios_build_merges_backends() {
  local app="$TMP/ios-merge/merged/SpeechBenchHost.app"
  make_backend_app cpu
  make_backend_app metal
  merge_ios --merge-backends "cpu metal" --archive "$TMP/ios-merge/host.ipa" || fail "build-ios.sh --merge-backends failed: $(cat "$TMP/merge.log")"
  [ "$(cat "$app/Frameworks/cpu-tool.bundle")" = "cpu program" ] && [ "$(cat "$app/Frameworks/metal-tool.bundle")" = "metal program" ] ||
    fail "the merged app lacks a backend's program"
  [ "$(bash "$SUPPORT/PlistBuddy" -c "Print :metal-tool" "$app/programs.plist")" = "entry_of_metal" ] || fail "the merged entry table"
  [ -s "$app/SpeechBenchHost" ] && [ -s "$app/Info.plist" ] || fail "the merged app lacks its executable or description"
  unzip -l "$TMP/ios-merge/host.ipa" | grep -q "Payload/SpeechBenchHost.app/Frameworks/cpu-tool.bundle" || fail "the archive does not hold the app under Payload"
  if merge_ios --merge-backends "cpu vulkan"; then fail "a backend that was not built was merged"; fi
  grep -q "no vulkan app" "$TMP/merge.log" || fail "the missing backend was not named: $(cat "$TMP/merge.log")"
  ok "the iOS build merges the programs of several backends into one app and archives it as an .ipa"
}

sign_ios() {
  XCRUN="$SUPPORT/xcrun" PLIST_BUDDY="$SUPPORT/PlistBuddy" SECURITY="$SUPPORT/security" FAKE_IOS_ROOT="$TMP/ios-simulator" \
    FAKE_XCRUN_LOG="$TMP/sign-xcrun.log" bash "$HERE/sign-ios.sh" "$@" 2> "$TMP/sign.err"
}

check_ios_archive_is_signed_again() {
  local archive="$TMP/ios-sign/host.ipa" profile="$TMP/ios-sign/team.mobileprovision"
  mkdir -p "$TMP/ios-sign"
  cp "$TMP/ios-merge/host.ipa" "$archive"
  printf 'Entitlements\tteam-entitlements\n' > "$profile"
  : > "$TMP/sign-xcrun.log"
  sign_ios --archive "$archive" --sign-identity "$SIGN_IDENTITY" --provisioning-profile "$profile" || fail "sign-ios.sh failed: $(cat "$TMP/sign.err")"
  grep -q "codesign --force --timestamp=none --sign $SIGN_IDENTITY .*/Payload/SpeechBenchHost.app/Frameworks/cpu-tool.bundle$" "$TMP/sign-xcrun.log" ||
    fail "an embedded program was not signed with the identity: $(cat "$TMP/sign-xcrun.log")"
  grep -q "codesign --force --timestamp=none --sign $SIGN_IDENTITY --entitlements .*/entitlements.plist .*/Payload/SpeechBenchHost.app$" \
    "$TMP/sign-xcrun.log" || fail "the app was not signed with the profile's entitlements: $(cat "$TMP/sign-xcrun.log")"
  unzip -p "$archive" "Payload/SpeechBenchHost.app/embedded.mobileprovision" | grep -q "team-entitlements" || fail "the profile is not in the signed archive"
  unzip -l "$archive" | grep -q "Payload/SpeechBenchHost.app/Frameworks/metal-tool.bundle" || fail "the signed archive lost a program"
  if sign_ios --archive "$archive" --sign-identity "$SIGN_IDENTITY"; then fail "sign-ios.sh accepted an identity without a profile"; fi
  if sign_ios --archive "$archive" --app "$TMP/ios-merge/merged/SpeechBenchHost.app"; then fail "sign-ios.sh accepted two subjects"; fi
  ok "an archived app is signed again with an identity and its profile, without a build"
}

workflow_jobs_with_secrets_outside_the_environment() {
  awk -v environment="environment: $CREDENTIALS_ENVIRONMENT" '
    function report() { if (job != "" && uses_secret && !protected) print job }
    /^jobs:/ { in_jobs = 1; next }
    in_jobs && /^  [a-z][a-z-]*:$/ { report(); job = $1; uses_secret = 0; protected = 0; next }
    index($0, environment) { protected = 1 }
    /\$\{\{ *secrets\./ { uses_secret = 1 }
    END { report() }' "$WORKFLOW_FILE"
}

check_workflow_keeps_credentials_from_builds() {
  [ -z "$(workflow_jobs_with_secrets_outside_the_environment)" ] ||
    fail "jobs read secrets outside the $CREDENTIALS_ENVIRONMENT environment: $(workflow_jobs_with_secrets_outside_the_environment)"
  [ "$(grep -c "^    environment: $CREDENTIALS_ENVIRONMENT$" "$WORKFLOW_FILE")" = 2 ] || fail "sign-ios and bench are not the two jobs of the environment"
  if grep -q 'PACKAGE/bundle/home/src\|PACKAGE/test-spec' "$WORKFLOW_FILE"; then fail "a job with credentials runs a script from the built bundle"; fi
  if grep -q 'IOS_SIGN_IDENTITY\|security unlock-keychain.*make-bundle' "$WORKFLOW_FILE"; then fail "the build still receives the signing identity"; fi
  grep -q 'bash "$BENCH_TOOLS/presign-models.sh"' "$WORKFLOW_FILE" || fail "the model URLs are not signed by the checked-out script"
  grep -q 'bash "$BENCH_TOOLS/sign-ios.sh" --archive' "$WORKFLOW_FILE" || fail "the app is not signed by the checked-out script"
  ok "only the jobs of the protected environment read secrets, and they run the checked-out scripts, not the built bundle"
}

workflow_setting() { sed -n "s/^  $1: \"\([0-9]*\)\"$/\1/p" "$WORKFLOW_FILE"; }

check_workflow_limits_cover_the_queue() {
  local queue job upload wait session
  queue="$(workflow_setting QUEUE_MINUTES)"; job="$(workflow_setting JOB_TIMEOUT_MINUTES)"; upload="$(workflow_setting UPLOAD_MINUTES)"
  wait="$(workflow_setting WAIT_SECONDS)"; session="$(workflow_setting SESSION_SECONDS)"
  [ "$queue" -gt 0 ] || fail "the workflow allows no time in the Device Farm queue"
  [ "$wait" -ge $(( (queue + job) * SECONDS_IN_A_MINUTE )) ] || fail "the wait of $wait s does not cover $queue queued and $job running minutes"
  [ "$session" -ge $(( wait + upload * SECONDS_IN_A_MINUTE )) ] || fail "the session of $session s ends before the wait and the uploads do"
  grep -q 'max-parallel: ${{ fromJSON(inputs.parallel_runs) }}' "$WORKFLOW_FILE" || fail "the shards are not capped at the project's device slots"
  grep -q 'max-wait-seconds: ${{ env.WAIT_SECONDS }}' "$WORKFLOW_FILE" || fail "the wait does not use WAIT_SECONDS"
  grep -q 'role-duration-seconds: ${{ env.SESSION_SECONDS }}' "$WORKFLOW_FILE" || fail "the session does not use SESSION_SECONDS"
  grep -q -- '--expires-seconds "$SESSION_SECONDS"' "$WORKFLOW_FILE" || fail "the model URLs do not live as long as the session"
  ok "the workflow caps the runs in flight, and its wait, session and model URLs cover the queue time it allows"
}

build_ios() {
  bash "$HERE/build-ios.sh" --ggml-source "$TMP" --engine-source "$TMP" --out "$TMP/ios-out" --targets tool "$@" 2> "$TMP/build.err"
}

check_ios_build_rejects_bad_requests() {
  if build_ios --platform watch; then fail "build-ios.sh accepted the watch platform"; fi
  grep -q "watch" "$TMP/build.err" || fail "the rejection does not name the platform: $(cat "$TMP/build.err")"
  if build_ios --platform simulator --backend vulkan; then fail "build-ios.sh accepted the vulkan backend"; fi
  grep -q "vulkan" "$TMP/build.err" || fail "the rejection does not name the backend: $(cat "$TMP/build.err")"
  if build_ios --platform device --sign-identity "Apple Development"; then fail "build-ios.sh accepted an identity without a profile"; fi
  grep -q "provisioning-profile" "$TMP/build.err" || fail "the rejection does not name the missing profile: $(cat "$TMP/build.err")"
  [ ! -e "$TMP/ios-out" ] || fail "a rejected request started a build"
  ok "the iOS build rejects an unknown platform or backend and incomplete signing material"
}

check_ios_build_packs_host_only_app() {
  local app="$TMP/ios-probe/SpeechBenchHost.app"
  XCRUN="$SUPPORT/xcrun" FAKE_IOS_ROOT="$TMP/ios-simulator" bash "$HERE/build-ios.sh" --host-only --out "$TMP/ios-probe" --platform device \
    --bundle-id com.example.bench > "$TMP/build.log" 2>&1 || fail "build-ios.sh --host-only failed: $(cat "$TMP/build.log")"
  [ -s "$app/SpeechBenchHost" ] && [ -s "$app/build-id" ] || fail "the host-only app lacks its executable or build id"
  grep -q "<string>com.example.bench</string>" "$app/Info.plist" || fail "the bundle id is not in Info.plist"
  grep -q "<string>iPhoneOS</string>" "$app/Info.plist" || fail "the platform is not in Info.plist"
  grep -q "<string>$(cat "$app/build-id")</string>" "$app/Info.plist" || fail "the build id is not the bundle version"
  if grep -q "@[A-Z_]*@" "$app/Info.plist"; then fail "Info.plist keeps a placeholder"; fi
  [ ! -e "$app/Frameworks" ] || fail "a host-only app embeds programs"
  if bash "$HERE/build-ios.sh" --host-only --platform simulator 2> /dev/null; then fail "a host-only build without --out was accepted"; fi
  ok "a host-only build packs the app without sources or programs and describes it in Info.plist"
}

check_ios_build_discards_another_platform() {
  local build="$TMP/ios-out/metal"
  mkdir -p "$build/speech"
  echo "simulator" > "$build/PLATFORM"
  if XCRUN=false build_ios --platform simulator; then fail "build-ios.sh succeeded without Xcode"; fi
  [ -d "$build/speech" ] || fail "a build tree of the requested platform was discarded"
  if XCRUN=false build_ios --platform device; then fail "build-ios.sh succeeded without Xcode"; fi
  [ ! -e "$build/speech" ] || fail "a build tree of the other platform was kept"
  [ "$(cat "$build/PLATFORM")" = "device" ] || fail "the platform of the build tree was not recorded"
  ok "the iOS build discards a build tree made for the other platform"
}

main() {
  check_scripts_parse
  check_device_runner_measures
  check_device_runner_measures_short_command
  check_wrapper_mirrors_paths
  check_wrapper_pushes_directories
  check_wrapper_version
  check_build_rejects_unknown_backend
  check_plan_packs_shards
  check_plan_weighs_unmeasured_family_per_backend
  check_android_build_follows_the_host
  check_models_download_from_urls
  check_models_are_presigned
  check_downloads_retry_transient_failures_only
  check_config_writer_quotes_values
  check_bundle_runs_on_a_device
  check_bundle_honours_shard_and_budget
  check_bundle_skips_shard_cells
  check_bundle_survives_refused_model
  check_bundle_publishes_no_partial_archive
  check_collect_merges_shards
  check_collect_reports_missing_shards
  check_collect_survives_unreadable_archive
  check_trigger_saves_reports
  check_trigger_retry_replaces_the_run
  check_trigger_installs_like_a_desktop_machine
  check_installed_trigger_saves_reports
  check_trigger_refuses_a_second_run
  check_two_triggers_share_a_stale_lock
  check_printed_smoke_command_runs_in_the_installed_home
  check_trigger_installs_from_a_relative_home
  check_scheduler_runs_the_trigger_without_cron
  check_cron_replaces_the_fallback_scheduler
  check_ios_wrapper_mirrors_paths
  check_ios_wrapper_accepts_darwin_time_flag
  check_ios_wrapper_resolves_linked_output_directory
  check_ios_wrapper_installs_changed_app
  check_ios_wrapper_reports_missing_result
  check_ios_wrapper_reports_interrupted_program
  check_ios_wrapper_maintenance
  check_ios_wrapper_probes_device
  check_ios_wrapper_version
  check_ios_device_transport
  check_ios_devicefarm_transport
  check_appium_session_opens
  check_bundle_runs_on_a_farm_iphone
  check_ios_build_rejects_bad_requests
  check_ios_build_packs_host_only_app
  check_ios_build_discards_another_platform
  check_ios_build_merges_backends
  check_ios_archive_is_signed_again
  check_workflow_keeps_credentials_from_builds
  check_workflow_limits_cover_the_queue
  echo "all $PASS checks passed"
}

main "$@"
