#!/usr/bin/env bash
set -euo pipefail

readonly ANDROID_ABI="arm64-v8a"
readonly ANDROID_API_LEVEL="29"
readonly ANDROID_STL="c++_static"
readonly SUPPORTED_BACKENDS="cpu opencl"
readonly OPENMP_RUNTIME="libomp.so"
readonly NDK_RUNTIME_ARCH="aarch64"
readonly LINUX_NDK_HOST_TAG="linux-x86_64"
readonly DARWIN_NDK_HOST_TAG="darwin-x86_64"
readonly HOST_OS="$(uname -s)"

usage() {
  echo "usage: $0 --ggml-source <ggml dir> --engine-source <engines/speech dir> --out <build root> --backend <cpu|opencl> --targets \"<cmake targets>\" [--opencl-dir <dir with include/ and lib/libOpenCL.so>] [--jobs N]" >&2
  exit 2
}

GGML_SOURCE_DIR="" ENGINE_SOURCE_DIR="" OUT_DIR="" BACKEND="" TARGETS="" OPENCL_DIR="${OPENCL_DIR:-}" JOBS=""

parse_arguments() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --ggml-source) GGML_SOURCE_DIR="$2"; shift 2 ;;
      --engine-source) ENGINE_SOURCE_DIR="$2"; shift 2 ;;
      --out) OUT_DIR="$2"; shift 2 ;;
      --backend) BACKEND="$2"; shift 2 ;;
      --targets) TARGETS="$2"; shift 2 ;;
      --opencl-dir) OPENCL_DIR="$2"; shift 2 ;;
      --jobs) JOBS="$2"; shift 2 ;;
      *) usage ;;
    esac
  done
  [ -n "$GGML_SOURCE_DIR" ] && [ -n "$ENGINE_SOURCE_DIR" ] && [ -n "$OUT_DIR" ] && [ -n "$BACKEND" ] && [ -n "$TARGETS" ] || usage
}

ndk_host_tag() {
  case "$HOST_OS" in
    Linux) echo "$LINUX_NDK_HOST_TAG" ;;
    Darwin) echo "$DARWIN_NDK_HOST_TAG" ;;
    *) echo "the Android build runs on Linux or macOS, not on $HOST_OS" >&2; exit 2 ;;
  esac
}

require_supported_host() { ndk_host_tag > /dev/null; }

host_cpu_count() { getconf _NPROCESSORS_ONLN; }

require_supported_backend() {
  case " $SUPPORTED_BACKENDS " in *" $BACKEND "*) ;; *) echo "unsupported backend: $BACKEND" >&2; exit 2 ;; esac
}

ndk_dir() {
  local dir="${ANDROID_NDK_ROOT:-${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-}}}"
  [ -f "$dir/build/cmake/android.toolchain.cmake" ] || { echo "set ANDROID_NDK_ROOT to an installed NDK" >&2; exit 2; }
  echo "$dir"
}

generator() {
  if command -v ninja > /dev/null; then echo "Ninja"; else echo "Unix Makefiles"; fi
}

TOOLCHAIN_ARGS=()
set_toolchain_arguments() {
  TOOLCHAIN_ARGS=(
    "-DCMAKE_TOOLCHAIN_FILE=$(ndk_dir)/build/cmake/android.toolchain.cmake"
    "-DANDROID_ABI=$ANDROID_ABI"
    "-DANDROID_PLATFORM=android-$ANDROID_API_LEVEL"
    "-DANDROID_STL=$ANDROID_STL"
    "-DCMAKE_BUILD_TYPE=Release"
  )
}

BACKEND_ARGS=()
OPENCL_FIND_ARGS=()
set_backend_arguments() {
  BACKEND_ARGS=(-DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF)
  OPENCL_FIND_ARGS=()
  if [ "$BACKEND" = "cpu" ]; then BACKEND_ARGS+=(-DGGML_OPENCL=OFF); return; fi
  [ -f "$OPENCL_DIR/lib/libOpenCL.so" ] || { echo "--opencl-dir needs include/ and lib/libOpenCL.so for $ANDROID_ABI" >&2; exit 2; }
  OPENCL_FIND_ARGS=("-DOpenCL_INCLUDE_DIR=$OPENCL_DIR/include" "-DOpenCL_LIBRARY=$OPENCL_DIR/lib/libOpenCL.so")
  BACKEND_ARGS+=(-DGGML_OPENCL=ON "${OPENCL_FIND_ARGS[@]}")
}

build_ggml() {
  local build="$OUT_DIR/$BACKEND/ggml" install="$OUT_DIR/$BACKEND/ggml-install"
  cmake -S "$GGML_SOURCE_DIR" -B "$build" -G "$(generator)" "${TOOLCHAIN_ARGS[@]}" "${BACKEND_ARGS[@]}" \
    -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_CCACHE=OFF \
    "-DCMAKE_INSTALL_PREFIX=$install"
  cmake --build "$build" -j"$JOBS"
  rm -rf "$install"
  cmake --install "$build"
}

build_engine() {
  local build="$OUT_DIR/$BACKEND/speech" targets=()
  read -r -a targets <<< "$TARGETS"
  cmake -S "$ENGINE_SOURCE_DIR" -B "$build" -G "$(generator)" "${TOOLCHAIN_ARGS[@]}" ${OPENCL_FIND_ARGS[@]+"${OPENCL_FIND_ARGS[@]}"} \
    -DSPEECH_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF "-DCMAKE_FIND_ROOT_PATH=$OUT_DIR/$BACKEND/ggml-install"
  cmake --build "$build" -j"$JOBS" --target "${targets[@]}"
}

openmp_runtime_path() {
  find "$(ndk_dir)/toolchains/llvm/prebuilt/$(ndk_host_tag)/lib/clang" -path "*/$NDK_RUNTIME_ARCH/$OPENMP_RUNTIME" | head -n 1
}

stage_runtime_libraries() {
  local runtime="$OUT_DIR/$BACKEND/runtime" openmp
  openmp="$(openmp_runtime_path)"
  [ -f "$openmp" ] || { echo "$OPENMP_RUNTIME for $NDK_RUNTIME_ARCH not found in the NDK" >&2; exit 1; }
  mkdir -p "$runtime"
  cp "$openmp" "$runtime/"
}

main() {
  parse_arguments "$@"
  require_supported_host
  JOBS="${JOBS:-$(host_cpu_count)}"
  require_supported_backend
  set_toolchain_arguments
  set_backend_arguments
  build_ggml
  build_engine
  stage_runtime_libraries
}

main "$@"
