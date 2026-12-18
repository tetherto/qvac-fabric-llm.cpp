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
in `htp/main.c` and the HMX eligibility in `htp/htp-arch.h`.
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

## FastRPC queue reads

`htp/main.c` uses the queue policy in `htp/htp-arch.h`. A packet callback
drains available requests with nonblocking reads and returns immediately
when the queue is empty. The dedicated v69 worker waits up to 5 ms for
the next request to avoid stalls between batches. The v79 worker retains
bounded polling. The host test in `tests/test-hexagon-runtime-info.cpp`
covers all three choices. Device runs use the normal firmware path and
do not force the callback fallback.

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

## Device regression checks

The OnePlus 10T (SM8475, v69) and Galaxy S25 (SM8750, v79) ran an arm64
Release build with Android API 34, NDK r29 and LLVM 24. Each passed the
runtime check and 617 supported backend cases on 18 December 2026.
Counts include 166 copies, 299 softmax cases, 45 matrix cases in each
mode and the 29 + 33 operator cases below. Repeated shapes in different
modes count separately.

The matrix benchmark checks FP16, Q4_0 and Q8_0 weights with FP32
activations at M = K = 512 and 1024, N = 128. It compares with an FP32
reference using the stored weights after dequantization. The normalized
squared error limit is 5e-4. The tests check accuracy before and after
timing synchronous HTP0 graph calls with resident tensors.

## Operator coverage

`htp-kparams.cpp` uses the same shape, HMX availability and VTCM checks
on both devices. Eligible matrix products run on HMX when enabled. HVX handles packing,
elementwise math and precision corrections.

| Source in `ggml/src/ggml-hexagon/htp/` | Implementation |
| --- | --- |
| `gated-delta-net-ops.c` | Use identity scaling for the matrix products. Keep gate prefixes in FP32 and finish up to four tokens per 64-token chunk with the FP32 HVX recurrence to preserve the outgoing state. |
| `ssm-scan-ops.c`, `ssm-scan-ops.h` | Use identity scaling. Store high and residual halves of C, B transpose and state transpose in VTCM. HMX accumulates both first-order correction terms before storing the two C products. |
| `flash-attn-ops.c` | On v69, use the HMX exponent for the power-of-two factor and multiply the packed query by any remaining factor once on HVX. Keep the v79 LLVM HVX softmax exponential out of line to avoid incorrect inlined results. |
| `conv2d-ops.c` | Encode the anti-overflow scale as a negative exponent on v69 and restore the result in FP32 for both windowed and tiled kernels. |
| `lightning-indexer-ops.c` | On v69, apply ReLU to the unscaled dot products in the first HMX pass. Use the signed channel weights in the second HMX pass. |

### Recurrent operators

The HMX paths use the hardware-specific identity scale on both chips.
Gated Delta Net keeps nearby gate prefixes distinct before subtraction
and finishes the final state updates in FP32. SSM Scan keeps the error
from rounding each operand to FP16 and adds the two first-order products
before rounding the result. The additional tiles count toward the VTCM
limit. These precision changes apply to the shared kernels, including
the SDK build. The LLVM host allows HMX again for eligible shapes.

### Device checks

`tests/test-hexagon-hmx-device.cpp` compares the complete output, including
recurrent state, with a separate ggml CPU graph on the phone. For each of
the seven cases, check the verbose HTP0 dispatch before timing. With
`GGML_HEXAGON_NHMX=1` the expected paths in order are
`hmx-chunked-scalar`, `hmx`, `hmx-pipe`, `hmx-pipe`, `hmx-win`, `tiled` and
`hmx`. With HMX disabled, direct Conv2D is unavailable. The HVX graph
uses im2col, matmul and layout conversion for the same convolution and
is checked against direct CPU Conv2D. Both graph timings include dispatch
and completion, with resident tensors. CPU checks and readback are untimed.

The normalized squared error limits are 1e-7 for Gated Delta Net, 2e-7
for SSM Scan, 1e-5 for attention and 1e-6 for convolution and the indexer.

The following `test-backend-ops` selection covers 33 cases with HMX
enabled and 29 with HMX disabled. Only the former includes direct Conv2D.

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

The sequence benchmarks use 128 tokens and eight query or recurrent
heads. Gated Delta Net uses width 128 and scalar gates. SSM Scan uses
state size 128, head dimension 64 and one group. Attention uses two KV
heads and 512 KV positions. The indexer uses width 128, 512 keys,
signed weights and a mask. Conv2D uses a 32×32 input with 32 channels,
64 filters of size 3×3 and padding 1.

## Header provenance

The host headers in `ggml/src/ggml-hexagon/llvm/fastrpc` come from
[Qualcomm FastRPC](https://github.com/qualcomm/fastrpc/tree/cee3789f0dad7238908acf3c6fded7d17a71ba6a/inc)
with trailing whitespace normalized. Their BSD-3-Clause license is included
in the same directory. The DSP declarations live in `llvm/dsp/platform.h`.
The link-only shared objects produced in the intermediate build directory
are not device libraries and must stay out of deployment packages.

## Streaming expert weights on Android

The optional direct reader expects the same immutable GGUF file used for
the shared read-only mapping. It verifies the device, inode and byte range.
Keep the mapping alive for the entire inference request. If the file cannot
be opened for direct I/O or a read fails, the scheduler uses the mapped path.
This option affects bulk prefill. Single-token cache misses use mapped weights.

For a 2,048-token prefill with a 2 GiB expert cache, enable the Hexagon
tiled backend, select the model in the runner, and set these process variables
before loading the backend. Use an OpenMP-enabled Android build.

```sh
export GGML_HEXAGON_STREAM_FILE="$MODEL"
export GGML_HEXAGON_STREAM_EXPERTS_MIN_TOKENS=1024
export GGML_HEXAGON_STREAM_OVERLAP=1
export GGML_HEXAGON_STREAM_LANES=4
export GGML_HEXAGON_STREAM_CHUNK_KB=8192
export GGML_HEXAGON_STREAM_DEPTH=4
export GGML_HEXAGON_IQ2_TILE_MAJOR=1
export GGML_HEXAGON_MOE_PIPELINE=0
```

The cache budget is configured by the runner. The reader separately allocates
up to four compressed tensors by default. Depth is bounded to 16 slots and
the reader reduces it to keep allocations within 1 GiB. Keep the default
depth on memory-constrained devices. Each slot is reused only after all
reads and packing for that tensor have completed.

`GGML_HEXAGON_MOE_PIPELINE` selects independent gate and up submissions (0),
joining eligible adjacent splits (1), or joining only when the second weight
is ready (2). The original allocation and dependency checks still apply.

## Routed HMX prefill

The HMX path handles eligible IQ2_XXS and Q2_K expert matrices with
256 experts, eight routes, and 1,024 to 2,048 prompt rows. It checks the
activation layout, projection dimensions, available VTCM and queue support.
Unsupported layouts continue through the existing matmul implementation.
The planner compares all routing IDs before reusing a plan. Reusing the
same tensor address alone does not establish that the routes are unchanged.

Set `GGML_HEXAGON_MOE_WEIGHTED=1` to apply FP32 routing weights during
the output conversion for eligible down projections. The final reduction
still sums the eight contributions in the original order. This option is
independent of the gate/up submission policy.

Set `GGML_HEXAGON_PROFILE=4` to report per-batch worker counters and routed
operator summaries without collecting a full event trace. Worker-cycle
sums can include parallel work. They are unsuitable for estimating wall
time by addition. Use a matching host and DSP build when profiling.

## Diagnosing queue boundaries

Summary profiling emits an `HTP_QUEUE` record beside each `HTP_BATCH`.
Join them by sequence number. The fields after the record name are

```text
sequence reason operators mapped_bytes graphs sync_calls empty_syncs gap_us host_read_us
```

The graph and synchronization counters are cumulative at submission.
An empty sync found no pending operators, outstanding responses, peers
or subdevices to drain. The reason identifies the trigger for sending
the batch. `stream` is an explicit streaming submission, `sync` flushes
pending work, and `vmem`, `ops`, `buffers` and `tensors` identify capacity
limits. Other asynchronous submissions use `async`.

The DSP gap precedes the reported batch. It covers the interval from the
previous batch's estimated end to this batch's start, including any host
dependencies, transport delays and dispatch. The first gap is zero.
Host response-read time can overlap DSP execution. Avoid summing it with
operator times. Set `GGML_HEXAGON_STREAM_TRACE=1` for direct control-call
records and reader intervals. Queue submissions use a separate interface.
