# Building the Android Hexagon v69 and v79 backends with LLVM

Set `GGML_HEXAGON_LLVM` to an LLVM 24 installation with the Hexagon target,
Clang and LLD. The Android host still requires the NDK. Leave the option
unset for the existing Qualcomm SDK build.

```sh
cmake -S . -B build-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
  -DANDROID_STL=c++_shared -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_HEXAGON=ON \
  -DLLAMA_BUILD_TESTS=ON -DGGML_HEXAGON_LLVM="$LLVM_PREFIX"
cmake --build build-android --target ggml-hexagon
```

Deploy the Android libraries with `libggml-htp-v69.so` and
`libggml-htp-v79.so`. The host queries the cDSP and selects the matching
companion. For a single target, only its companion is required.
The LLVM host and DSP use a paired control protocol. Mixing them with the
SDK-generated interface is unsupported. The device must provide compatible
FastRPC, DSP queue and firmware services, and allow the companion to load.
The LLVM build rejects other revisions. Leave `GGML_HEXAGON_ARCH` unset for
automatic detection.

## What changes on v69

- `llvm/dsp.cmake` compiles the shared kernels separately for each ISA.
  `llvm/dsp/hvx-v69.h` implements signed integer conversions to and from
  FP16 and FP32 using HVX shifts, masks and rounding.
- `llvm/dsp/platform.h` supplies the older memory mapping and HMX power
  interfaces. ETM tracing and post-acquisition priority adjustment are
  unavailable on this path.
- `htp/dma-queue.h` disables DMA cache bypass to avoid faults on VTCM
  transfers. `htp/main.c` waits up to 5 ms for the next request between
  batches to avoid stalls with the OnePlus queue firmware.
- `htp/hmx-utils.h` encodes a signed six-bit exponent in the v69 column
  control word. Zero gives identity scaling. The v79 FP16 encoding of
  1.0 clipped v69 results near ±2. Q4_0 and Q8_0 are weight formats.
  The HMX path dequantizes these weights for FP16 matrix multiplication.

## Reproduce the device checks

Build `test-backend-ops`, `test-hexagon-runtime-info-device`,
`test-hexagon-matmul-device` and `test-hexagon-hmx-device`. Copy those
executables and their shared libraries, including the matching Android
C++ and OpenMP runtimes if dynamically linked, to the device directory.
Run the following there in an Android shell.

```sh
export ADSP_LIBRARY_PATH="$PWD" DSP_LIBRARY_PATH="$PWD"
export GGML_HEXAGON_LIBHTP_DIR="$PWD" LD_LIBRARY_PATH="$PWD:/system/lib64:/vendor/lib64"
export OMP_NUM_THREADS=4
./test-hexagon-runtime-info-device
./test-backend-ops test -b HTP0 -o CPY
./test-backend-ops test -b HTP0 -o SOFT_MAX
for h in 0 1; do
    export GGML_HEXAGON_NHMX=$h
    ./test-backend-ops test -b HTP0 -o MUL_MAT \
        -p 'type_a=(f16|q4_0|q8_0),type_b=f32,m=(16,n=(1|8),k=(256|4096)|100,n=128,k=32),'
    GGML_HEXAGON_VERBOSE=1 ./test-hexagon-matmul-device
    ./test-hexagon-matmul-device --bench
    GGML_HEXAGON_VERBOSE=1 ./test-hexagon-hmx-device
    ./test-hexagon-hmx-device --bench
done
```

The verbose pass should show `hvx-tiled` with HMX disabled and `hmx-tiled`
with it enabled for all six benchmark cases. Enabling HMX still allows HVX
on shapes outside the benchmark. The test runs directly on HTP0, with
no graph scheduler or CPU fallback. Exit code 77 means no device was found.

## Matrix benchmark at `56bb66d8d`

The OnePlus 10T (SM8475, v69, four HVX units) and Galaxy S25 (SM8750,
v79, six HVX units) ran the same Android arm64 release build with NDK r29
and LLVM 24 revision `add215850556`. Both were awake with Android thermal
status 0 before and after timing. At that revision the v79 DSP binary matched the one built
from `480c2425c` byte for byte.

Both devices passed the runtime check and all supported cases in the
selected tests. Each passed 166 copy cases, 299 softmax cases and 45
matrix cases per HMX setting. Unsupported shapes are excluded from counts.

For the benchmark, M and K are equal, N is 128 and activations are FP32.
The reference computes every dot product in FP32 from the stored weights
after dequantization. The test checks normalized squared error
`sum((actual - reference)^2) / sum(reference^2)` before and after timing.
The limit is 5e-4. Worst observed errors were 1.10e-5 (HVX) and 4.51e-7
(HMX) on the OnePlus, and 1.14e-5 (HVX) and 7.24e-8 (HMX) on the S25.

Times below are **microseconds per synchronous HTP0 graph call** including
dispatch and completion. Each run uses five warmups after the initial
check, then eleven groups of twenty calls on resident tensors. Values are
the median of three run medians. The largest ratio of slowest to fastest
run median was 1.24 on the OnePlus and 1.10 on the S25. Speedups compare
HMX with HVX on the same phone. These timings exclude model loading,
storage access and token generation.

| M = K | Weights | 10T HVX | 10T HMX | S25 HVX | S25 HMX | 10T speedup | S25 speedup |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | FP16 | 1317 | 585 | 518 | 224 | 2.25× | 2.31× |
| 512 | Q4_0 | 1054 | 605 | 343 | 215 | 1.74× | 1.60× |
| 512 | Q8_0 | 1012 | 599 | 330 | 213 | 1.69× | 1.55× |
| 1024 | FP16 | 3188 | 793 | 1446 | 245 | 4.02× | 5.91× |
| 1024 | Q4_0 | 2163 | 804 | 773 | 247 | 2.69× | 3.13× |
| 1024 | Q8_0 | 2026 | 883 | 727 | 254 | 2.30× | 2.87× |

## Five additional HMX operators

`htp-kparams.cpp` uses the same shape, HMX availability and VTCM checks
on both devices. The matrix products run on HMX. HVX handles packing,
elementwise math and precision corrections.

| Source in `ggml/src/ggml-hexagon/htp/` | Implementation |
| --- | --- |
| `gated-delta-net-ops.c` | Use identity scaling for the matrix products. Keep gate prefixes in FP32 and finish up to four tokens per 64-token chunk with the FP32 HVX recurrence to preserve the outgoing state. |
| `ssm-scan-ops.c`, `ssm-scan-ops.h` | Use identity scaling. Store high and residual halves of C, B transpose and state transpose in VTCM. HMX accumulates both first-order correction terms before storing the two C products. |
| `flash-attn-ops.c` | On v69, use the HMX exponent for the power-of-two factor and multiply the packed query by any remaining factor once on HVX. Keep the v79 LLVM HVX softmax exponential out of line to avoid incorrect inlined results. |
| `conv2d-ops.c` | Encode the anti-overflow scale as a negative exponent on v69 and restore the result in FP32 for both windowed and tiled kernels. |
| `lightning-indexer-ops.c` | On v69, apply ReLU to the unscaled dot products in the first HMX pass. Use the signed channel weights in the second HMX pass. |

### Device checks and timing

`tests/test-hexagon-hmx-device.cpp` compares the complete output, including
recurrent state, with a separate ggml CPU graph on the phone. For each of
the seven cases, check the verbose HTP0 dispatch before timing. With
`GGML_HEXAGON_NHMX=1` the expected paths in order are
`hmx-chunked-scalar`, `hmx`, `hmx-pipe`, `hmx-pipe`, `hmx-win`, `tiled` and
`hmx`. With HMX disabled, direct Conv2D is unavailable. The HVX graph
uses im2col, matmul and layout conversion for the same convolution and
is checked against direct CPU Conv2D. Both graph timings include dispatch
and completion, with resident tensors. CPU checks and readback are untimed.

Both devices passed all seven cases before and after timing in each mode.
The worst normalized squared errors on the 10T were 4.46e-6 (HVX) and
1.62e-6 (HMX). On the S25 they were 1.57e-7 and 3.36e-7. Limits are
1e-7 for Gated Delta Net, 2e-7 for SSM Scan, 1e-5 for attention and
1e-6 for convolution and the indexer. Both phones also passed the
standalone matmul check in both modes.

The following `test-backend-ops` selection passed on each phone with
33 HMX cases and 29 HVX cases. Only the HMX run includes direct Conv2D.

```sh
for h in 0 1; do
    export GGML_HEXAGON_NHMX=$h
    ./test-backend-ops test -b HTP0 -o SSM_SCAN -p 'head_dim=64,.*n_seq_tokens=(64|65|128|300),'
    ./test-backend-ops test -b HTP0 -o GATED_DELTA_NET -p 'head_count=(4|8|16|32),head_size=(64|128),n_seq_tokens=(64|128|65|129|256|512|1024),.*kda=0,K=1'
    ./test-backend-ops test -b HTP0 -o LIGHTNING_INDEXER -p 'hsk=128,nh=64,kv=65,nb=7,'
    ./test-backend-ops test -b HTP0 -o FLASH_ATTN_EXT -p 'hsk=(64|128),hsv=(64|128),nh=8,.*kv=513,nb=33,.*type_K=f16,type_V=f16'
    if [ "$h" = 1 ]; then
        ./test-backend-ops test -b HTP0 -o CONV_2D -p 'ne_input=.(19,17|13,11),'
    fi
done
```

All sequence tests below use 128 tokens and eight query or recurrent
heads. Gated Delta Net uses width 128 and scalar gates. SSM Scan uses
state size 128, head dimension 64 and one group. Attention uses two KV
heads and 512 KV positions. The indexer uses width 128, 512 keys,
signed weights and a mask. Conv2D uses a 32×32 input with 32 channels,
64 filters of size 3×3 and padding 1.

Times are **microseconds per synchronous HTP0 graph call**. Both phones
ran the same LLVM 24 and NDK r29 release build. Both were awake with
thermal status 0 before and after each run. Each run uses five warmups
and nine groups of ten calls. The table shows the median of three run
medians per mode, in mode order 0, 1, 1, 0, 0, 1. The largest ratio of
slowest to fastest run median was 1.25 on the 10T and 1.04 on the S25.
Speedups use unrounded timings.

| Operator | 10T HVX | 10T HMX | S25 HVX | S25 HMX | 10T speedup | S25 speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gated Delta Net | 4242 | 1373 | 1950 | 557 | 3.09× | 3.50× |
| SSM Scan | 1293 | 745 | 555 | 265 | 1.74× | 2.10× |
| Flash Attention, d=64 | 7921 | 990 | 3041 | 331 | 8.00× | 9.19× |
| Flash Attention, d=128 | 10504 | 1011 | 4119 | 341 | 10.39× | 12.09× |
| Conv2D, stride 1 | 3443 | 531 | 1638 | 201 | 6.49× | 8.14× |
| Conv2D, stride 2 | 1335 | 588 | 555 | 201 | 2.27× | 2.77× |
| Lightning Indexer | 2035 | 679 | 1111 | 220 | 3.00× | 5.05× |

## Header provenance

The host headers in `ggml/src/ggml-hexagon/llvm/fastrpc` come from
[Qualcomm FastRPC](https://github.com/qualcomm/fastrpc/tree/cee3789f0dad7238908acf3c6fded7d17a71ba6a/inc)
with trailing whitespace normalized. Their BSD-3-Clause license is included
in the same directory. The DSP declarations live in `llvm/dsp/platform.h`.
The link-only shared objects produced in the intermediate build directory
are not device libraries and must stay out of deployment packages.
