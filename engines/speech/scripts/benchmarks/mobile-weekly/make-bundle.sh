#!/usr/bin/env bash
set -uo pipefail

readonly MOBILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$MOBILE_DIR/../desktop-weekly/weekly.sh"

readonly BUNDLE_HOME_NAME="home"
readonly BUNDLE_HOST_BIN="host-bin"
readonly BUNDLE_PACKAGE_JSON='{"name":"speech-bench-bundle","version":"1.0.0"}'
readonly BUNDLE_FORMAT=1
readonly NDK_STRIP_GLOB="toolchains/llvm/prebuilt/*/bin/llvm-strip"

OUT=""
HOST_JQ=""
HOST_APP_ARCHIVE=""

bundle_usage() {
  cat <<USAGE >&2
usage: make-bundle.sh --out DIR [--families a,b] [--backends a,b] [--quick] [--jq PATH] [--host-app FILE]
  --out       directory the bundle is written to (replaced when it exists)
  --families  comma-separated family names from families.json (default: every family the phone target can run)
  --backends  comma-separated backends (default: the target's)
  --quick     one timed iteration per family
  --jq        a jq binary for the host that will run the bundle
  --host-app  for an iOS target: the .ipa to write, one app holding the programs of every backend
USAGE
}

parse_bundle_arguments() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --out) OUT="$2"; shift 2 ;;
      --families) FAMILIES_ARG="$2"; shift 2 ;;
      --backends) BACKENDS_ARG="$2"; shift 2 ;;
      --quick) QUICK=1; shift ;;
      --jq) HOST_JQ="$2"; shift 2 ;;
      --host-app) HOST_APP_ARCHIVE="$2"; shift 2 ;;
      -h|--help) bundle_usage; exit 0 ;;
      *) bundle_usage; exit 2 ;;
    esac
  done
  [ -n "$OUT" ] || { bundle_usage; exit 2; }
}

bundle_home() { echo "$OUT/$BUNDLE_HOME_NAME"; }

bundle_fail() { echo "make-bundle.sh: $1" >&2; exit 1; }

build_bundle_backends() {
  local backend
  for backend in $(split_list "$(resolve_backends)"); do
    build_backend "$backend" "$OUT/logs" || bundle_fail "build $backend failed, see $OUT/logs/build-$backend"
  done
}

android_package_host_app() { :; }

ios_package_host_app() {
  [ -n "$HOST_APP_ARCHIVE" ] || return 0
  bash "$MOBILE_DIR/build-ios.sh" --merge-backends "$(echo $(split_list "$(resolve_backends)"))" --out "$BUILDS_DIR" \
    --platform "$IOS_PLATFORM" --archive "$HOST_APP_ARCHIVE" > "$OUT/logs/host-app.log" 2>&1 ||
    bundle_fail "packing the host app failed: $(tail -n 5 "$OUT/logs/host-app.log")"
}

build_bundle_binaries() {
  REFERENCE_ASR_STATIC=1
  build_reference_asr "$OUT/logs" || bundle_fail "build $REFERENCE_ASR_BUILD failed, see $OUT/logs/build-$REFERENCE_ASR_BUILD"
  build_bundle_backends
  on_phone package_host_app
}

copy_engine_sources() {
  local destination="$(bundle_home)/src/speech"
  mkdir -p "$destination"
  git -C "$ENGINE_CHECKOUT" archive HEAD "$ENGINE_SUBDIR" | tar -x -C "$destination"
}

copy_build_file() {
  local relative="$1" destination="$(bundle_home)/builds/$1"
  mkdir -p "$(dirname "$destination")"
  cp "$BUILDS_DIR/$relative" "$destination"
}

family_binary() { family_field "$1" binary; }

ndk_strip() { ls "${ANDROID_NDK_ROOT:-}"/$NDK_STRIP_GLOB 2> /dev/null | head -n 1; }

strip_device_binary() {
  local tool
  tool="$(ndk_strip)"
  if [ -n "$tool" ]; then "$tool" "$1"; fi
}

copy_device_binary() {
  copy_build_file "$1"
  strip_device_binary "$(bundle_home)/builds/$1"
}

copy_family_binaries() {
  local backend="$1" family
  for family in $(split_list "$FAMILIES"); do copy_device_binary "$backend/speech/$(family_binary "$family")"; done
}

android_copy_runtime() {
  mkdir -p "$(bundle_home)/builds/$1/runtime"
  cp -R "$BUILDS_DIR/$1/runtime/." "$(bundle_home)/builds/$1/runtime/"
}

ios_copy_runtime() { :; }

copy_backend_build() {
  local backend="$1"
  copy_family_binaries "$backend"
  on_phone copy_runtime "$backend"
}

copy_backend_builds() {
  local backend
  for backend in $(split_list "$(resolve_backends)"); do copy_backend_build "$backend"; done
}

copy_host_tools() {
  copy_build_file "$REFERENCE_ASR_BUILD/speech/bin/$REFERENCE_ASR_TARGET"
  [ -n "$HOST_JQ" ] || return 0
  mkdir -p "$OUT/$BUNDLE_HOST_BIN"
  cp "$HOST_JQ" "$OUT/$BUNDLE_HOST_BIN/jq"
  chmod +x "$OUT/$BUNDLE_HOST_BIN/jq"
}

android_bundle_config() {
  echo "ANDROID_NDK_REVISION=$(sed -n 's/^Pkg.Revision *= *//p' "${ANDROID_NDK_ROOT:-}/source.properties" 2> /dev/null)"
}

ios_bundle_config() {
  echo "IOS_PLATFORM=$IOS_PLATFORM"
  echo "IOS_BENCH_TRANSPORT=$IOS_FARM_TRANSPORT"
  if [ -n "${IOS_BENCH_BUNDLE_ID:-}" ]; then echo "IOS_BENCH_BUNDLE_ID=$IOS_BENCH_BUNDLE_ID"; fi
}

write_bundle_config() {
  cp "$FAMILIES_JSON" "$(bundle_home)/families.json"
  cat > "$(bundle_home)/config.env" <<CONFIG
TARGET=$TARGET
BACKENDS=$(resolve_backends)
FAMILIES_JSON="\$BENCH_HOME/families.json"
$(on_phone bundle_config)
CONFIG
}

write_bundle_manifest() {
  bash "$TOOLS_DIR/collect-pins.sh" "$FAMILIES" > "$OUT/source-pins.json"
  jq -n --argjson format "$BUNDLE_FORMAT" --arg created "$(utc_now)" --arg families "$FAMILIES" --arg backends "$(resolve_backends)" \
    --arg target "$TARGET" '{format:$format, created:$created, target:$target, families:$families, backends:$backends}' > "$OUT/bundle.json"
  echo "$BUNDLE_PACKAGE_JSON" > "$OUT/package.json"
}

apply_bundle_iterations() {
  RUN_DIR="$OUT"
  apply_quick_iterations
}

main() {
  parse_bundle_arguments "$@"
  load_config
  setup_path
  target_is_host && bundle_fail "a bundle is built for a phone target; set TARGET in $CONFIG_FILE"
  if [ -n "$BACKENDS_ARG" ]; then BACKENDS="$BACKENDS_ARG"; fi
  rm -rf "${OUT:?}"
  mkdir -p "$OUT/logs" "$(bundle_home)"
  FAMILIES="$(selected_families)"
  export SELECTED_FAMILIES="$FAMILIES"
  apply_bundle_iterations
  build_bundle_binaries
  copy_engine_sources
  copy_backend_builds
  copy_host_tools
  write_bundle_config
  write_bundle_manifest
  rm -rf "${OUT:?}/logs" "${OUT:?}/families-quick.json"
  log "bundle for $FAMILIES on $(resolve_backends) written to $OUT"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
