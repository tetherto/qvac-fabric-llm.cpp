# Building Android Hexagon backends with LLVM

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

## Release targets

The Android LLVM build ships **v69 and v79 only**. The `device_archs` list
in `ggml/src/ggml-hexagon/llvm/dsp.cmake` controls the dependencies of
`ggml-hexagon`, the install rules and the revisions accepted by the host.
A compiler upgrade cannot add a device to this list.

Deploy the Android libraries with `libggml-htp-v69.so` and
`libggml-htp-v79.so`. For one known device, only its matching companion is
needed. Leave `GGML_HEXAGON_ARCH` unset for cDSP detection. The backend
declines registration for revisions outside the release list.

Use the LLVM host and companion together. They use a paired control
protocol incompatible with the SDK-generated interface. The device must
provide compatible FastRPC, DSP queue and firmware services and permit
loading the companion.

## Check another revision without shipping it

CMake lists Clang's numeric Hexagon targets and checks which ones accept
the flags for 128-byte HVX, IEEE floating point and HMX. This runs on the
build machine with an empty C input. FastRPC reports a numeric revision,
so variants such as v71t cannot be selected separately.

The optional targets below compile and link the actual kernels and apply
the same SWIV processing used for release binaries.

```sh
cmake --build build-android --target htp-llvm-check-v73
cmake --build build-android --target htp-llvm-check-all
```

These checks write `llvm-v<revision>/companion.elf` under the backend build
directory. They do not add a library to the Android output directory,
install it or enable runtime selection. A passing check establishes
compiler compatibility only.

When bringing up a device, review the kernels' `__HVX_ARCH__` checks for
instruction support, HMX column scales and DMA. Check the firmware services
in `htp/main.c` and the HMX eligibility and queue policy in `htp/htp-arch.h`.
Use a local test build with the candidate in `device_archs`. Before adding it to the
release list, verify loading, hardware resources, queue handling and
numerical accuracy on that device. Record the results below.

## Hardware and firmware behavior

- v69 uses software HVX integer conversions and exponent-based HMX scales.
  v79 uses FP16 HMX scales and LLVM's legacy qfloat mode. The DSP checks
  for HMX resource services before reporting matrix support.
- LLVM uses regular mappings. The firmware ABI for extended mappings is
  absent from the LLVM headers. SDK builds retain their existing mapping
  support.
- Packet callbacks always use nonblocking reads. The dedicated thread on
  v69 uses a 5 ms timed read to avoid stalls between batches. The v79
  thread uses bounded polling.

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

On the two release devices, check the verbose output for `hvx-tiled` with
HMX disabled and `hmx-tiled` with HMX enabled for all six benchmark cases.
Other shapes may use HVX in either mode. The test runs directly on HTP0
without CPU fallback. Exit code 77 means no device was found.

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

## Architecture and queue regression results

On 18 December 2026, the refactor and baseline `7156e2e9c` passed the
runtime checks and the same **617 supported backend cases per phone**.
The selection above covers 166 copies, 299 softmax cases, 45 matrix
multiplications in each mode and 29 HVX plus 33 HMX cases for the five
additional operators. Counts include shapes repeated across modes.

The six matrix and seven other benchmark cases ran in both modes on both
phones. All 52 combinations matched the baseline's kernel selection,
reported normalized squared error and maximum absolute error where
reported. Both builds passed the reference checks before and after timing.

### Latency compared with the baseline

Both arm64 release builds used LLVM 24 `add215850556`, NDK r29 and Android
API 34. The same test executables ran against both builds, alternating
which build ran first in each pair. Both phones stayed awake and reported
thermal status 0 at every sample.

For each case, divide the refactor's median run time by the baseline's
median run time. The table shows the geometric mean of those 13 ratios
as a percentage change. Positive values mean higher latency.

| Phone | Mode | Pairs per case | Mean change | Largest case increase | Pairs slower in that case |
|---|---|---:|---:|---|---:|
| OnePlus 10T (v69) | HVX | 8 | +0.44% | Q4_0 matmul, M = K = 512 (+3.94%) | 5/8 |
| OnePlus 10T (v69) | HMX | 12 | -0.20% | Conv2D, stride 1 (+2.40%) | 7/12 |
| Galaxy S25 (v79) | HVX | 8 | -2.86% | Q8_0 matmul, M = K = 512 (+0.48%) | 5/8 |
| Galaxy S25 (v79) | HMX | 12 | -0.22% | Flash Attention, width 128 (+3.38%) | 8/12 |

OnePlus HMX convolution showed substantial variation. A separate check
kept the refactored Android host fixed and alternated only the DSP library.
Across 24 pairs, the ratio of median latencies increased by 4.71% for
stride 1 and 6.73% for stride 2. The refactor was slower in 14 and 13
pairs, respectively. Calculating the change within each pair first gave
median increases of 2.06% and 0.82%. A small slowdown remains possible.

These measurements cover synchronous HTP0 operator calls with resident
tensors. They exclude end-to-end inference. The device runs used the
firmware's normal queue path and did not force the packet callback fallback.

## Header provenance

The host headers in `ggml/src/ggml-hexagon/llvm/fastrpc` come from
[Qualcomm FastRPC](https://github.com/qualcomm/fastrpc/tree/cee3789f0dad7238908acf3c6fded7d17a71ba6a/inc)
with trailing whitespace normalized. Their BSD-3-Clause license is included
in the same directory. The DSP declarations live in `llvm/dsp/platform.h`.
The link-only shared objects produced in the intermediate build directory
are not device libraries and must stay out of deployment packages.
