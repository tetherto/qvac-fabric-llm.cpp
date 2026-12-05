#!/usr/bin/env bash
# Exercise the production shader build rule without building the Vulkan backend or using a GPU.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/ggml-vulkan-shader-deps.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
glslc=${GLSLC:-$(command -v glslc)}
features="$root/ggml/src/ggml-vulkan/vulkan-shaders/feature-tests"
if ! "$glslc" --target-env=vulkan1.3 "$features/integer_dot.comp" -o /dev/null &&
   ! "$glslc" --target-env=vulkan1.3 "$features/integer_dot_spirv.comp" -o /dev/null; then
    echo 'Integer dot shaders require native glslc support or SPIR-V intrinsics; skipping.'
    exit 77
fi
cp -R "$root/ggml" "$work/ggml"
cmake -G Ninja -S "$work/ggml" -B "$work/build" -DCMAKE_BUILD_TYPE=Debug \
    -DGGML_VULKAN=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_CPU=OFF \
    -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DVulkan_GLSLC_EXECUTABLE="$glslc" "$@"

output=src/ggml-vulkan/mmid_bucket.comp.cpp
build_bucket() {
    cmake --build "$work/build" --target "$output"
}

build_bucket
spv="$work/build/src/ggml-vulkan/vulkan-shaders.spv"
cp "$spv/mmid_bucket_q8_0.spv" "$work/q8.spv"
cp "$spv/mmid_bucket_nvfp4.spv" "$work/nvfp4.spv"
cp "$spv/mmid_bucket_nvfp4_q8_1.spv" "$work/nvfp4_q8_1.spv"
cp "$work/build/$output" "$work/bucket.cpp"

# Only the Q8_0 variant calls this helper; neither NVFP4 shader may change.
printf '\n#define mmvq_dot_product(a, b) 0.0\n' >> "$work/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_funcs.glsl"
build_bucket
if cmp -s "$work/q8.spv" "$spv/mmid_bucket_q8_0.spv" || cmp -s "$work/bucket.cpp" "$work/build/$output"; then
    echo 'Q8-only include changed but bucket bytecode or its embedding is stale' >&2
    exit 1
fi
cmp "$work/nvfp4_q8_1.spv" "$spv/mmid_bucket_nvfp4_q8_1.spv"
cmp "$work/nvfp4.spv" "$spv/mmid_bucket_nvfp4.spv"
