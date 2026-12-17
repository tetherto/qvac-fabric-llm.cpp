#!/usr/bin/env bash
set -euo pipefail

readonly HEADERS_REPO="https://github.com/KhronosGroup/OpenCL-Headers"
readonly HEADERS_COMMIT="8a97ebc88daa3495d6f57ec10bb515224400186f"
readonly LOADER_REPO="https://github.com/KhronosGroup/OpenCL-ICD-Loader"
readonly LOADER_COMMIT="ad770a1b64c6b8d5f2ed4e153f22e4f45939f27f"
readonly ANDROID_ABI="arm64-v8a"
readonly ANDROID_API_LEVEL=29
readonly LIBRARY_NAME="libOpenCL.so"

usage() {
  echo "usage: build-opencl-android.sh --out DIR   (writes DIR/include/CL and DIR/lib/$LIBRARY_NAME for linking; needs ANDROID_NDK_ROOT)" >&2
}

parse_arguments() {
  OUT=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --out) OUT="$2"; shift 2 ;;
      *) usage; exit 2 ;;
    esac
  done
  [ -n "$OUT" ] || { usage; exit 2; }
}

ndk_dir() {
  local dir="${ANDROID_NDK_ROOT:-${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-}}}"
  [ -d "$dir" ] || { echo "set ANDROID_NDK_ROOT to an Android NDK" >&2; exit 1; }
  echo "$dir"
}

fetch_commit() {
  local repo="$1" commit="$2" dir="$3"
  rm -rf "$dir"
  git init -q "$dir"
  git -C "$dir" fetch -q --depth 1 "$repo" "$commit"
  git -C "$dir" checkout -q FETCH_HEAD
}

install_headers() {
  mkdir -p "$OUT/include"
  cp -R "$WORK/headers/CL" "$OUT/include/"
}

build_loader() {
  cmake -S "$WORK/loader" -B "$WORK/loader-build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$(ndk_dir)/build/cmake/android.toolchain.cmake" -DANDROID_ABI="$ANDROID_ABI" \
    -DANDROID_PLATFORM="android-$ANDROID_API_LEVEL" -DOPENCL_ICD_LOADER_HEADERS_DIR="$OUT/include" -DBUILD_TESTING=OFF > "$WORK/loader-configure.log" 2>&1
  cmake --build "$WORK/loader-build" -j > "$WORK/loader-build.log" 2>&1
}

install_loader() {
  mkdir -p "$OUT/lib"
  cp "$WORK/loader-build/$LIBRARY_NAME" "$OUT/lib/$LIBRARY_NAME"
}

main() {
  parse_arguments "$@"
  WORK="$(mktemp -d)"
  trap 'rm -rf "$WORK"' EXIT
  fetch_commit "$HEADERS_REPO" "$HEADERS_COMMIT" "$WORK/headers"
  fetch_commit "$LOADER_REPO" "$LOADER_COMMIT" "$WORK/loader"
  install_headers
  build_loader || { cat "$WORK/loader-configure.log" "$WORK/loader-build.log" >&2; exit 1; }
  install_loader
}

main "$@"
