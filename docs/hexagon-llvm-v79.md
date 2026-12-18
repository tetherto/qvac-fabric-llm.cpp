# Building the Android Hexagon v79 backend with LLVM

Set `GGML_HEXAGON_LLVM` to an LLVM 24 installation with the Hexagon target,
Clang and LLD. The Android host still requires the NDK. Leave the option
unset for the existing Qualcomm SDK build.

```sh
cmake -S . -B build-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
  -DANDROID_STL=c++_shared -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_HEXAGON=ON \
  -DGGML_HEXAGON_LLVM="$LLVM_PREFIX"
cmake --build build-android --target ggml-hexagon
```

Deploy the generated Android libraries and `libggml-htp-v79.so` together.
The LLVM host and DSP use a paired control protocol. Mixing them with the
SDK-generated interface is unsupported. The device must provide compatible
FastRPC, DSP queue and firmware services, and allow the companion to load.
Only arm64 Android with Hexagon v79 is targeted by this option.

The host headers in `ggml/src/ggml-hexagon/llvm/fastrpc` come from
[Qualcomm FastRPC](https://github.com/qualcomm/fastrpc/tree/cee3789f0dad7238908acf3c6fded7d17a71ba6a/inc)
with trailing whitespace normalized. Their BSD-3-Clause license is included
in the same directory. The DSP declarations live in `llvm/dsp/platform.h`.
The link-only shared objects produced in the intermediate build directory
are not device libraries and must stay out of deployment packages.
