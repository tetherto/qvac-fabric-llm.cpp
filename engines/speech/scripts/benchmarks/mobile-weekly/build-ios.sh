#!/usr/bin/env bash
set -euo pipefail

readonly TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly APP_SOURCE_DIR="$TOOLS_DIR/ios"
readonly APP_NAME="SpeechBenchHost"
readonly DEFAULT_BUNDLE_ID="to.tether.qvac.SpeechBenchHost"
readonly IOS_ARCHITECTURE="arm64"
readonly IOS_DEPLOYMENT_TARGET="16.0"
readonly PLATFORM_SIMULATOR="simulator"
readonly PLATFORM_DEVICE="device"
readonly SUPPORTED_PLATFORMS="$PLATFORM_SIMULATOR $PLATFORM_DEVICE"
readonly BACKEND_CPU="cpu"
readonly BACKEND_METAL="metal"
readonly SUPPORTED_BACKENDS="$BACKEND_CPU $BACKEND_METAL"
readonly ENTRY_NAME="bench_entry"
readonly PROGRAM_PREFIX_HEADER="$APP_SOURCE_DIR/program-prefix.h"
readonly MACH_O_SYMBOL_NAME_START=2
readonly PROGRAM_LINK_MODE="-bundle"
readonly PROGRAMS_DIR_NAME="Frameworks"
readonly PROGRAM_EXTENSION="bundle"
readonly ENTRY_TABLE_NAME="programs.plist"
readonly BUILD_ID_FILE="build-id"
readonly PLATFORM_MARKER="PLATFORM"
readonly AD_HOC_IDENTITY="-"
readonly EMBEDDED_PROFILE_NAME="embedded.mobileprovision"
readonly FILE_API_QUERY=".cmake/api/v1/query/codemodel-v2"
readonly FILE_API_REPLY=".cmake/api/v1/reply"
readonly PLIST_BUDDY="${PLIST_BUDDY:-/usr/libexec/PlistBuddy}"
readonly XCRUN_TOOL="${XCRUN:-xcrun}"
readonly HOST_ONLY_FLAG="--host-only"
readonly MERGED_BUILD_NAME="merged"
readonly PROGRAM_SET_SEPARATOR="-"
readonly ARCHIVE_APP_DIR="Payload"
readonly ARCHIVE_NAME="app.ipa"

usage() {
  echo "usage: $0 --ggml-source <ggml dir> --engine-source <engines/speech dir> --out <build root> --targets \"<cmake targets>\" --platform <simulator|device> [--backend <metal|cpu>] [--jobs N] [--bundle-id <id>] [--sign-identity <codesign identity> --provisioning-profile <.mobileprovision>]" >&2
  echo "       $0 $HOST_ONLY_FLAG --out <app parent dir> --platform <simulator|device> [--bundle-id <id>] [signing arguments]" >&2
  echo "       $0 --merge-backends \"<backends>\" --out <build root> --platform <simulator|device> [--archive <.ipa>] [--bundle-id <id>] [signing arguments]" >&2
  echo "         packs the programs each listed backend built under <build root> into one app, <build root>/$MERGED_BUILD_NAME, as <backend>$PROGRAM_SET_SEPARATOR<program>" >&2
  exit 2
}

GGML_SOURCE_DIR="" ENGINE_SOURCE_DIR="" OUT_DIR="" TARGETS="" PLATFORM="" BACKEND="$BACKEND_METAL" JOBS="" HOST_ONLY=0
MERGE_BACKENDS="" ARCHIVE=""
BUNDLE_ID="${IOS_BENCH_BUNDLE_ID:-$DEFAULT_BUNDLE_ID}"
SIGN_IDENTITY="${IOS_SIGN_IDENTITY:-}" PROVISIONING_PROFILE="${IOS_PROVISIONING_PROFILE:-}"

set_option() {
  case "$1" in
    --ggml-source) GGML_SOURCE_DIR="$2" ;;
    --engine-source) ENGINE_SOURCE_DIR="$2" ;;
    --out) OUT_DIR="$2" ;;
    --targets) TARGETS="$2" ;;
    --platform) PLATFORM="$2" ;;
    --backend) BACKEND="$2" ;;
    --jobs) JOBS="$2" ;;
    --bundle-id) BUNDLE_ID="$2" ;;
    --sign-identity) SIGN_IDENTITY="$2" ;;
    --provisioning-profile) PROVISIONING_PROFILE="$2" ;;
    --merge-backends) MERGE_BACKENDS="$2" ;;
    --archive) ARCHIVE="$2" ;;
    *) usage ;;
  esac
}

parse_arguments() {
  while [ $# -gt 0 ]; do
    if [ "$1" = "$HOST_ONLY_FLAG" ]; then HOST_ONLY=1; shift; continue; fi
    [ $# -ge 2 ] || usage
    set_option "$1" "$2"
    shift 2
  done
}

is_host_only() { [ "$HOST_ONLY" = 1 ]; }

is_merge() { [ -n "$MERGE_BACKENDS" ]; }

builds_programs() { ! is_host_only && ! is_merge; }

require_arguments() {
  [ -n "$OUT_DIR" ] && [ -n "$PLATFORM" ] || usage
  if ! builds_programs; then return 0; fi
  [ -n "$GGML_SOURCE_DIR" ] && [ -n "$ENGINE_SOURCE_DIR" ] && [ -n "$TARGETS" ] || usage
}

require_listed() {
  local kind="$1" value="$2" supported="$3"
  case " $supported " in *" $value "*) ;; *) echo "unsupported $kind: $value (supported: $supported)" >&2; exit 2 ;; esac
}

require_complete_signing_material() {
  if [ -n "$SIGN_IDENTITY" ] && [ ! -f "$PROVISIONING_PROFILE" ]; then
    echo "--sign-identity needs --provisioning-profile <existing .mobileprovision>" >&2; exit 2
  fi
  if [ -z "$SIGN_IDENTITY" ] && [ -n "$PROVISIONING_PROFILE" ]; then
    echo "--provisioning-profile needs --sign-identity" >&2; exit 2
  fi
}

is_device_build() { [ "$PLATFORM" = "$PLATFORM_DEVICE" ]; }

sdk_name() { if is_device_build; then echo "iphoneos"; else echo "iphonesimulator"; fi; }

platform_name() { if is_device_build; then echo "iPhoneOS"; else echo "iPhoneSimulator"; fi; }

compiler_target() {
  local target="$IOS_ARCHITECTURE-apple-ios$IOS_DEPLOYMENT_TARGET"
  if is_device_build; then echo "$target"; else echo "$target-simulator"; fi
}

build_root() {
  if is_host_only; then echo "$OUT_DIR"
  elif is_merge; then echo "$OUT_DIR/$MERGED_BUILD_NAME"
  else echo "$OUT_DIR/$BACKEND"; fi
}

backend_app_dir() { echo "$OUT_DIR/$1/$APP_NAME.app"; }

ggml_build_dir() { echo "$(build_root)/ggml"; }

ggml_install_dir() { echo "$(build_root)/ggml-install"; }

engine_build_dir() { echo "$(build_root)/speech"; }

exit_capture_object() { echo "$(build_root)/exit-capture.o"; }

app_dir() { echo "$(build_root)/$APP_NAME.app"; }

default_jobs() { getconf _NPROCESSORS_ONLN; }

generator() {
  if command -v ninja > /dev/null; then echo "Ninja"; else echo "Unix Makefiles"; fi
}

discard_builds_of_another_platform() {
  local marker="$(build_root)/$PLATFORM_MARKER"
  mkdir -p "$(build_root)"
  if [ -f "$marker" ] && [ "$(cat "$marker")" != "$PLATFORM" ]; then
    rm -rf "$(ggml_build_dir)" "$(ggml_install_dir)" "$(engine_build_dir)"
  fi
  echo "$PLATFORM" > "$marker"
}

TOOLCHAIN_ARGS=()
set_toolchain_arguments() {
  TOOLCHAIN_ARGS=(
    "-DCMAKE_SYSTEM_NAME=iOS"
    "-DCMAKE_OSX_SYSROOT=$(sdk_name)"
    "-DCMAKE_OSX_ARCHITECTURES=$IOS_ARCHITECTURE"
    "-DCMAKE_OSX_DEPLOYMENT_TARGET=$IOS_DEPLOYMENT_TARGET"
    "-DCMAKE_MACOSX_BUNDLE=OFF"
    "-DCMAKE_BUILD_TYPE=Release"
  )
}

BACKEND_ARGS=()
set_backend_arguments() {
  BACKEND_ARGS=(-DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF)
  if [ "$BACKEND" = "$BACKEND_METAL" ]; then BACKEND_ARGS+=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON)
  else BACKEND_ARGS+=(-DGGML_METAL=OFF); fi
}

compile_for_ios() { "$XCRUN_TOOL" --sdk "$(sdk_name)" clang -target "$(compiler_target)" -O2 "$@"; }

build_exit_capture() { compile_for_ios -c "$APP_SOURCE_DIR/exit-capture.c" -o "$(exit_capture_object)"; }

build_ggml() {
  cmake -S "$GGML_SOURCE_DIR" -B "$(ggml_build_dir)" -G "$(generator)" "${TOOLCHAIN_ARGS[@]}" "${BACKEND_ARGS[@]}" \
    -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_CCACHE=OFF \
    "-DCMAKE_INSTALL_PREFIX=$(ggml_install_dir)"
  cmake --build "$(ggml_build_dir)" -j"$JOBS"
  rm -rf "$(ggml_install_dir)"
  cmake --install "$(ggml_build_dir)"
}

request_target_descriptions() {
  mkdir -p "$(dirname "$(engine_build_dir)/$FILE_API_QUERY")"
  touch "$(engine_build_dir)/$FILE_API_QUERY"
}

program_compile_flags() { echo "-Dmain=$ENTRY_NAME -include $PROGRAM_PREFIX_HEADER"; }

build_engine() {
  local targets=()
  read -r -a targets <<< "$TARGETS"
  request_target_descriptions
  cmake -S "$ENGINE_SOURCE_DIR" -B "$(engine_build_dir)" -G "$(generator)" "${TOOLCHAIN_ARGS[@]}" \
    -DSPEECH_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF \
    "-DCMAKE_PREFIX_PATH=$(ggml_install_dir)" "-DCMAKE_FIND_ROOT_PATH=$(ggml_install_dir)" \
    "-DCMAKE_C_FLAGS=$(program_compile_flags)" "-DCMAKE_CXX_FLAGS=$(program_compile_flags)" \
    "-DCMAKE_EXE_LINKER_FLAGS=$PROGRAM_LINK_MODE $(exit_capture_object)"
  cmake --build "$(engine_build_dir)" -j"$JOBS" --target "${targets[@]}"
}

target_artifact() {
  local path
  path="$(jq -r --arg name "$1" 'select(.name == $name and .type == "EXECUTABLE") | .artifacts[0].path' \
    "$(engine_build_dir)/$FILE_API_REPLY"/target-*.json | head -n 1)"
  [ -n "$path" ] || { echo "cmake describes no executable target named $1" >&2; exit 1; }
  echo "$(engine_build_dir)/$path"
}

entry_symbol() {
  local symbols
  symbols="$("$XCRUN_TOOL" nm -gU "$1" | awk -v entry="$ENTRY_NAME" -v start="$MACH_O_SYMBOL_NAME_START" \
    'index($NF, entry) { print substr($NF, start) }')"
  [ "$(printf '%s' "$symbols" | grep -c .)" = 1 ] || { echo "$1 does not export exactly one $ENTRY_NAME symbol: $symbols" >&2; exit 1; }
  echo "$symbols"
}

embed_program() {
  local artifact symbol name embedded
  artifact="$(target_artifact "$1")"
  symbol="$(entry_symbol "$artifact")"
  name="$(basename "$artifact")"
  embedded="$(app_dir)/$PROGRAMS_DIR_NAME/$name.$PROGRAM_EXTENSION"
  [ ! -e "$embedded" ] || { echo "two targets produce a program named $name" >&2; exit 1; }
  chmod +x "$artifact"
  cp "$artifact" "$embedded"
  "$PLIST_BUDDY" -c "Add :$name string $symbol" "$(app_dir)/$ENTRY_TABLE_NAME" > /dev/null
}

embed_programs() {
  local target targets=()
  read -r -a targets <<< "$TARGETS"
  mkdir -p "$(app_dir)/$PROGRAMS_DIR_NAME"
  for target in "${targets[@]}"; do embed_program "$target"; done
}

merge_program() {
  local backend="$1" program="$2" name symbol merged
  name="$(basename "$program" ".$PROGRAM_EXTENSION")"
  symbol="$("$PLIST_BUDDY" -c "Print :$name" "$(backend_app_dir "$backend")/$ENTRY_TABLE_NAME")"
  merged="$backend$PROGRAM_SET_SEPARATOR$name"
  cp "$program" "$(app_dir)/$PROGRAMS_DIR_NAME/$merged.$PROGRAM_EXTENSION"
  "$PLIST_BUDDY" -c "Add :$merged string $symbol" "$(app_dir)/$ENTRY_TABLE_NAME" > /dev/null
}

merge_backend_programs() {
  local backend="$1" program
  [ -d "$(backend_app_dir "$backend")/$PROGRAMS_DIR_NAME" ] || { echo "no $backend app with programs under $OUT_DIR; build that backend first" >&2; exit 1; }
  for program in "$(backend_app_dir "$backend")/$PROGRAMS_DIR_NAME"/*."$PROGRAM_EXTENSION"; do merge_program "$backend" "$program"; done
}

merge_programs() {
  local backend
  mkdir -p "$(app_dir)/$PROGRAMS_DIR_NAME"
  for backend in $MERGE_BACKENDS; do merge_backend_programs "$backend"; done
}

build_host_executable() {
  compile_for_ios -fobjc-arc -framework UIKit -framework Foundation -framework Metal "$APP_SOURCE_DIR/$APP_NAME.m" -o "$(app_dir)/$APP_NAME"
}

write_app_description() {
  local build_id
  build_id="$(date +%s)"
  sed -e "s/@APP_NAME@/$APP_NAME/g" -e "s/@BUNDLE_ID@/$BUNDLE_ID/g" -e "s/@BUILD_ID@/$build_id/g" \
    -e "s/@PLATFORM_NAME@/$(platform_name)/g" -e "s/@DEPLOYMENT_TARGET@/$IOS_DEPLOYMENT_TARGET/g" \
    "$APP_SOURCE_DIR/Info.plist.in" > "$(app_dir)/Info.plist"
  echo "$build_id" > "$(app_dir)/$BUILD_ID_FILE"
}

package_app() {
  rm -rf "$(app_dir)"
  mkdir -p "$(app_dir)"
  build_host_executable
  write_app_description
  if is_merge; then merge_programs
  elif ! is_host_only; then embed_programs; fi
}

sign_code() { "$XCRUN_TOOL" codesign --force --timestamp=none --sign "${SIGN_IDENTITY:-$AD_HOC_IDENTITY}" "$@"; }

sign_programs() {
  local program
  for program in "$(app_dir)/$PROGRAMS_DIR_NAME"/*; do
    if [ -e "$program" ]; then sign_code "$program"; fi
  done
}

write_profile_entitlements() {
  local profile="$(build_root)/provisioning-profile.plist"
  security cms -D -i "$PROVISIONING_PROFILE" > "$profile"
  "$PLIST_BUDDY" -x -c "Print :Entitlements" "$profile" > "$1"
}

sign_app_with_profile() {
  local entitlements="$(build_root)/entitlements.plist"
  cp "$PROVISIONING_PROFILE" "$(app_dir)/$EMBEDDED_PROFILE_NAME"
  write_profile_entitlements "$entitlements"
  sign_code --entitlements "$entitlements" "$(app_dir)"
}

sign_app() {
  sign_programs
  if [ -n "$SIGN_IDENTITY" ]; then sign_app_with_profile; else sign_code "$(app_dir)"; fi
}

archive_app() {
  local staging
  [ -n "$ARCHIVE" ] || return 0
  staging="$(mktemp -d)"
  mkdir -p "$staging/$ARCHIVE_APP_DIR" "$(dirname "$ARCHIVE")"
  cp -R "$(app_dir)" "$staging/$ARCHIVE_APP_DIR/"
  rm -f "$ARCHIVE"
  (cd "$staging" && zip -qry "$ARCHIVE_NAME" "$ARCHIVE_APP_DIR")
  mv "$staging/$ARCHIVE_NAME" "$ARCHIVE"
  rm -rf "$staging"
}

build_programs() {
  JOBS="${JOBS:-$(default_jobs)}"
  discard_builds_of_another_platform
  set_toolchain_arguments
  set_backend_arguments
  build_exit_capture
  build_ggml
  build_engine
}

main() {
  parse_arguments "$@"
  require_arguments
  require_listed "platform" "$PLATFORM" "$SUPPORTED_PLATFORMS"
  require_listed "backend" "$BACKEND" "$SUPPORTED_BACKENDS"
  require_complete_signing_material
  if builds_programs; then build_programs; fi
  package_app
  sign_app
  archive_app
}

main "$@"
