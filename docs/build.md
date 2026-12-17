# Build llama.cpp locally

The main product of this project is the `llama` library. Its C-style interface can be found in [include/llama.h](../include/llama.h).

The project also includes many example programs and tools using the `llama` library. The examples range from simple, minimal code snippets to sophisticated sub-projects such as an OpenAI-compatible HTTP server.

**To get the Code:**

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
```

The following sections describe how to build with different backends and options.

* [CPU Build](#cpu-build)
* [BLAS Build](#blas-build)
* [Metal Build](#metal-build)
* [SYCL](#sycl)
* [CUDA](#cuda)
* [MUSA](#musa)
* [HIP](#hip)
* [Vulkan](#vulkan)
* [CANN](#cann)
* [ZenDNN](#zendnn)
* [Arm® KleidiAI™](#arm-kleidiai)
* [OpenCL](#opencl)
* [Android](#android-1)
* [OpenVINO](#openvino)
* [Hexagon](#hexagon)
* [Notes about GPU-accelerated backends](#notes-about-gpu-accelerated-backends)

## CPU Build

Build llama.cpp using `CMake`:

```bash
cmake -B build
cmake --build build --config Release
```

**Notes**:

- For faster compilation, add the `-j` argument to run multiple jobs in parallel, or use a generator that does this automatically such as Ninja. For example, `cmake --build build --config Release -j 8` will run 8 jobs in parallel.
- For faster repeated compilation, install [ccache](https://ccache.dev/)
- For debug builds, there are two cases:

    1. Single-config generators (e.g. default = `Unix Makefiles`; note that they just ignore the `--config` flag):

       ```bash
       cmake -B build -DCMAKE_BUILD_TYPE=Debug
       cmake --build build
       ```

    2. Multi-config generators (`-G` param set to Visual Studio, XCode...):

       ```bash
       cmake -B build -G "Xcode"
       cmake --build build --config Debug
       ```

    For more details and a list of supported generators, see the [CMake documentation](https://cmake.org/cmake/help/latest/manual/cmake-generators.7.html).
- For static builds, add `-DBUILD_SHARED_LIBS=OFF`:
  ```
  cmake -B build -DBUILD_SHARED_LIBS=OFF
  cmake --build build --config Release
  ```

- Building for Windows (x86, x64 and arm64) with MSVC or clang as compilers:
    - Install Visual Studio 2022, e.g. via the [Community Edition](https://visualstudio.microsoft.com/vs/community/). In the installer, select at least the following options (this also automatically installs the required additional tools like CMake,...):
    - Tab Workload: Desktop-development with C++
    - Tab Components (select quickly via search): C++-_CMake_ Tools for Windows, _Git_ for Windows, C++-_Clang_ Compiler for Windows, MS-Build Support for LLVM-Toolset (clang)
    - Please remember to always use a Developer Command Prompt / PowerShell for VS2022 for git, build, test
    - For Windows on ARM (arm64, WoA), build with:
      ```bash
      cmake --preset arm64-windows-llvm-release -D GGML_OPENMP_FETCH=ON
      cmake --build build-arm64-windows-llvm-release
      ```
      - Use `ARM64 Native Tools Command Prompt for VS 2022` if you are building on an ARM64 machine.
      - `GGML_OPENMP_FETCH` downloads the official LLVM OpenMP runtime and requires Clang, 7-Zip and network access during configuration. CMake selects the runtime from the target architecture, so this also works when cross-compiling for WoA from x64. The extracted header, import library, DLL and OpenMP license are placed under `build/_deps`. The build copies `libomp.dll` and `LICENSE-LLVM-OpenMP` to the runtime output directory and installs them together. Omit the option to use CMake's normal OpenMP detection, or pass `-D GGML_OPENMP=OFF` to disable OpenMP.
    - For building with ninja generator and clang compiler as default:
      - Set path:
        ```
        set LIB=C:\Program Files (x86)\Windows Kits\10\Lib\10.0.22621.0\um\x64;C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.41.34120\lib\x64\uwp;C:\Program Files (x86)\Windows Kits\10\Lib\10.0.22621.0\ucrt\x64
        ```
      - Run:
        ```bash
        cmake --preset x64-windows-llvm-release
        cmake --build build-x64-windows-llvm-release
        ```
- If you want HTTPS/TLS features, you may install OpenSSL development libraries. If not installed, the project will build and run without SSL support.
  - **Debian / Ubuntu:** `sudo apt-get install libssl-dev`
  - **Fedora / RHEL / Rocky / Alma:** `sudo dnf install openssl-devel`
  - **Arch / Manjaro:** `sudo pacman -S openssl`

## BLAS Build

Building the program with BLAS support may lead to some performance improvements in prompt processing using batch sizes higher than 32 (the default is 512). Using BLAS doesn't affect the generation performance. There are currently several different BLAS implementations available for build and use:

### Accelerate Framework

This is only available on Mac PCs and it's enabled by default. You can just build using the normal instructions.

### OpenBLAS

This provides BLAS acceleration using only the CPU. Make sure to have OpenBLAS installed on your machine.

- Using `CMake` on Linux:

    ```bash
    cmake -B build -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS
    cmake --build build --config Release
    ```

### BLIS

Check [BLIS.md](./backend/BLIS.md) for more information.

### AMD AOCL-BLAS

For AMD CPU inference, the [ZenDNN backend](#zendnn) is recommended. AOCL-BLAS is also available as a vendor option for the generic `GGML_BLAS` backend.

Source `amd-libs.cfg` from your AOCL install (MT tree by default), then build (CMake 3.27+ recommended for the `AOCL` / `AOCL_mt` vendors):

```bash
source /opt/aocl/<version>/aocc/MT/amd-libs.cfg   # adjust path; ST tree uses .../ST/amd-libs.cfg
cmake -B build -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=AOCL_mt -DBLAS_INCLUDE_DIRS="${AOCL_ROOT}/include" -DGGML_NATIVE=ON
cmake --build build --config Release
```

Full steps, threading notes, and a fallback for older CMake: [AOCL.md](./backend/AOCL.md).

### Intel oneMKL

Building through oneAPI compilers will make avx_vnni instruction set available for intel processors that do not support avx512 and avx512_vnni. Please note that this build config **does not support Intel GPU**. For Intel GPU support, please refer to [llama.cpp for SYCL](./backend/SYCL.md).

- Using manual oneAPI installation:
  By default, `GGML_BLAS_VENDOR` is set to `Generic`, so if you already sourced intel environment script and assign `-DGGML_BLAS=ON` in cmake, the mkl version of Blas will automatically been selected. Otherwise please install oneAPI and follow the below steps:
    ```bash
    source /opt/intel/oneapi/setvars.sh # You can skip this step if  in oneapi-basekit docker image, only required for manual installation
    cmake -B build -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Intel10_64lp -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_NATIVE=ON
    cmake --build build --config Release
    ```

- Using oneAPI docker image:
  If you do not want to source the environment vars and install oneAPI manually, you can also build the code using intel docker container: [oneAPI-basekit](https://hub.docker.com/r/intel/oneapi-basekit). Then, you can use the commands given above.

Check [Optimizing and Running LLaMA2 on Intel® CPU](https://builders.intel.com/solutionslibrary/optimizing-and-running-llama2-on-intel-cpu) for more information.

### Other BLAS libraries

Any other BLAS library can be used by setting the `GGML_BLAS_VENDOR` option. See the [CMake documentation](https://cmake.org/cmake/help/latest/module/FindBLAS.html#blas-lapack-vendors) for a list of supported vendors.

## Metal Build

On MacOS, Metal is enabled by default. Using Metal makes the computation run on the GPU.
To disable the Metal build at compile time use the `-DGGML_METAL=OFF` cmake option.

When built with Metal support, you can explicitly disable GPU inference with the `--n-gpu-layers 0` command-line argument.

## Core ML embeddings

On macOS 15 / iOS 18, enable EmbeddingGemma 2 Core ML support with `-DLLAMA_COREML=ON`. The runtime is part of the `llama` library and can use CPU + Neural Engine; it requires a matching exported sidecar with raw pooled output. The embedding CLI and server select it with `--coreml-model DIR` and retain ggml fallback. See the [Core ML guide](../examples/embedding-coreml/README.md) for export, public API configuration, and validation.

The same option builds the Qwen Core ML FFN sidecar, which runs part of each prefill FFN, and of the Qwen3.5-0.8B/2B/4B/9B vision encoder FFN, on the Neural Engines; tools that use `common` enable it with `--coreml-ffn`, and the vision part with `--coreml-ffn-vision`. See [coreml-ffn.md](coreml-ffn.md).

## Qwen3-TTS

For the [Qwen3-TTS engine](../engines/speech/tts/docs/qwen3-tts.md), configure with `-DFABRIC_BUILD_SPEECH=ON -DTTS_CPP_QWEN3_TTS=ON`. The optional [Qwen3-TTS Core ML support](coreml-qwen3-tts.md) is controlled by `MTMD_QWEN3TTS_COREML`. Its empty default follows `LLAMA_COREML`, and `ON` or `OFF` overrides it.

## SYCL

SYCL is a higher-level programming model to improve programming productivity on various hardware accelerators.

llama.cpp based on SYCL is used to **support Intel GPU** (Data Center Max series, Flex series, Arc series, Built-in GPU and iGPU).

For detailed info, please refer to [llama.cpp for SYCL](./backend/SYCL.md).

## CUDA

This provides GPU acceleration using an NVIDIA GPU. Make sure to have the [CUDA toolkit](https://developer.nvidia.com/cuda-toolkit) installed.

#### Download directly from NVIDIA
You may find the official downloads here: [NVIDIA developer site](https://developer.nvidia.com/cuda-downloads).


#### Compile and run inside a Fedora Toolbox Container
We also have a [guide](./backend/CUDA-FEDORA.md) for setting up CUDA toolkit in a Fedora [toolbox container](https://containertoolbx.org/).

**Recommended for:**
- ***Necessary*** for users of [Atomic Desktops for Fedora](https://fedoraproject.org/atomic-desktops/); such as: [Silverblue](https://fedoraproject.org/atomic-desktops/silverblue/) and [Kinoite](https://fedoraproject.org/atomic-desktops/kinoite/).
  - (there are no supported CUDA packages for these systems)
- ***Necessary*** for users that have a host that is not a: [Supported Nvidia CUDA Release Platform](https://developer.nvidia.com/cuda-downloads).
  - (for example, you may have [Fedora 42 Beta](https://fedoramagazine.org/announcing-fedora-linux-42-beta/) as your host operating system)
- ***Convenient*** For those running [Fedora Workstation](https://fedoraproject.org/workstation/) or [Fedora KDE Plasma Desktop](https://fedoraproject.org/spins/kde), and want to keep their host system clean.
- *Optionally* toolbox packages are available: [Arch Linux](https://archlinux.org/), [Red Hat Enterprise Linux >= 8.5](https://www.redhat.com/en/technologies/linux-platforms/enterprise-linux), or [Ubuntu](https://ubuntu.com/download)


### Compilation

Make sure to read the notes about the CPU build for general instructions for e.g. speeding up the compilation.

```bash
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release
```

To use a specific CCCL version instead of the one bundled with the installed CUDA Toolkit, add `-DGGML_CUDA_CCCL_VERSION=vMAJOR.MINOR.PATCH`. CUB DeviceTopK requires CCCL 3.4.3 or newer; older versions use the sort fallback.

Note that this also builds the CPU backend by default. On Windows on ARM, MSVC's
support for the ARM NEON intrinsics used by the CPU backend may be incomplete, so
a CUDA build produced entirely with MSVC might have a slower CPU backend. If CPU
performance matters, try following the split build used in our release workflow
([.github/workflows/release.yml](../.github/workflows/release.yml)): the CPU backend
is built with clang (`cmake/arm64-windows-llvm.cmake`) and the CUDA backend with MSVC
(`cmake/arm64-windows-msvc-cuda.cmake`), and the artifacts are merged afterwards.

### Non-Native Builds

By default llama.cpp will be built for the hardware that is connected to the system at that time.
For a build covering all CUDA GPUs, disable `GGML_NATIVE`:

```bash
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=OFF
```

The resulting binary should run on all CUDA GPUs with optimal performance, though some just-in-time compilation may be required.

### Override Compute Capability Specifications

If `nvcc` cannot detect your gpu, you may get compile warnings such as:
 ```text
nvcc warning : Cannot find valid GPU for '-arch=native', default arch is used
```

One option is to do a non-native build as described above.
However, this will result in a large binary that takes a long time to compile.
Alternatively it is also possible to explicitly specify CUDA architectures.
This may also make sense for a non-native build, for that one should look at the logic in `ggml/src/ggml-cuda/CMakeLists.txt` as a starting point.

To override the default CUDA architectures:

#### 1. Take note of the `Compute Capability` of your NVIDIA devices: ["CUDA: Your GPU Compute > Capability"](https://developer.nvidia.com/cuda-gpus).

```text
GeForce RTX 4090      8.9
GeForce RTX 3080 Ti   8.6
GeForce RTX 3070      8.6
```

#### 2. Manually list each varying `Compute Capability` in the `CMAKE_CUDA_ARCHITECTURES` list.

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;89"
```

### Overriding the CUDA Version

If you have multiple CUDA installations on your system and want to compile llama.cpp for a specific one, e.g. for CUDA 11.7 installed under `/opt/cuda-11.7`:

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/opt/cuda-11.7/bin/nvcc -DCMAKE_INSTALL_RPATH="/opt/cuda-11.7/lib64;\$ORIGIN" -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
```

#### Fixing Compatibility Issues with Old CUDA and New glibc

If you try to use an old CUDA version (e.g. v11.7) with a new glibc version you can get errors like this:

```
/usr/include/bits/mathcalls.h(83): error: exception specification is
  incompatible with that of previous function "cospi"


  /opt/cuda-11.7/bin/../targets/x86_64-linux/include/crt/math_functions.h(5545):
  here
```

It seems the least bad solution is to patch the CUDA installation to declare the correct signatures.
Replace the following lines in `/path/to/your/cuda/installation/targets/x86_64-linux/include/crt/math_functions.h`:

```C++
// original lines
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 cospi(double x);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  cospif(float x);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 sinpi(double x);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  sinpif(float x);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 rsqrt(double x);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  rsqrtf(float x);

// edited lines
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 cospi(double x) noexcept (true);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  cospif(float x) noexcept (true);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 sinpi(double x) noexcept (true);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  sinpif(float x) noexcept (true);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 rsqrt(double x) noexcept (true);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  rsqrtf(float x) noexcept (true);
```

### Runtime CUDA environmental variables

You may set the [cuda environmental variables](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#env-vars) at runtime.

```bash
# Use `CUDA_VISIBLE_DEVICES` to hide the first compute device.
CUDA_VISIBLE_DEVICES="-0" ./build/bin/llama-server --model /srv/models/llama.gguf
```

#### CUDA_SCALE_LAUNCH_QUEUES

The environment variable [`CUDA_SCALE_LAUNCH_QUEUES`](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-scale-launch-queues) controls the size of CUDA's command buffer, which determines how many GPU operations can be queued before the CPU must wait for the GPU to catch up. A larger buffer reduces CPU-side stalls and allows more work to be queued on a GPU.

Consider setting `CUDA_SCALE_LAUNCH_QUEUES=4x`, which increases the CUDA command buffer to 4 times its default size. This optimization is particularly beneficial for **Multi-GPU setups with pipeline parallelism**, where it significantly improves prompt processing throughput by allowing more operations to be enqueued across GPUs.

#### GGML_CUDA_CUBLAS_COMPUTE_TYPE

Override default, speed-optimized compute types for cuBLAS matrix multiplications.
Legal values: `auto`, `f16`, `fp16`, `bf16`, `f32`, `fp32`.

#### GGML_CUDA_MMQ_PREC

Override the activation precision that the model requests for NVFP4 and MXFP4 matrix multiplications.
Currently supported values: `auto`, `q8`, `q4`.

NVFP4 and MXFP4 layers marked as W4A16 request 8-bit activations, so on Blackwell those layers run through the W4A8 path instead of the native W4A4 path. Set `q4` to keep the native W4A4 path for faster prompt processing at the cost of accuracy, or `q8` to use the W4A8 path for every layer, `auto` uses per-tensor prec metadata (this is the same behavior as when the environment variable is not set).

#### MiniMax-H3 on DGX Spark

The optional Spark path targets GB10 only. Build on ARM64 with CUDA 13,
`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real -DGGML_CUDA_H3_FLASH_ATTN=ON`,
leaving `GGML_CUDA_FA` enabled. Its pinned FlashAttention and CUTLASS sources
are downloaded at configure time.

At runtime, `GGML_CUDA_H3_FLASH_ATTN=1` enables the specialized 56-head,
128-channel attention kernel and matching scale/cast fusions. Unsupported
layouts, masked or indexed attention, other GPUs and unavailable workspace
use the existing CUDA path. Graphs containing supported Spark attention
execute without CUDA graph capture. Attention output stays in FP32 through
rescaling to preserve small nonzero values. Scratch is capped at 768 MiB;
the kernel tile is selected using its FP32 output shared-memory requirement.

`GGML_CUDA_H3_BF16_PROJECTIONS=1` separately enables BF16 cuBLAS computation
for the four supported MiniMax-H3 Q4_K projection shapes with at least 1024
input columns. It changes numerical precision and remains opt-in. Explicit
FP32 accumulation, a nonautomatic `GGML_CUDA_CUBLAS_COMPUTE_TYPE`, forced MMQ,
and unsupported shapes keep the existing dispatch. Allocation failure falls
back to MMQ before any conversion kernels run.

Build `test-cuda-h3-attention` and `test-cuda-h3-projection`, then run
`ctest --test-dir build -R '^test-cuda-h3-' --output-on-failure` on Spark.
These checks cover numerical results, fused layouts, repeated inputs, graph
capture and projection allocation failures. Tests skip when GB10 is absent;
a skip is not device validation.

### Unified Memory

The environment variable `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` can be used to enable unified memory in Linux. This allows swapping to system RAM instead of crashing when the GPU VRAM is exhausted. In Windows this setting is available in the NVIDIA control panel as `System Memory Fallback`.

### Peer Access

The environment variable `GGML_CUDA_P2P` can be set to enable peer-to-peer access between multiple GPUs, allowing them to transfer data directly rather than to go through system memory.
Requires driver support (usually restricted to workstation/datacenter GPUs).
May cause crashes or corrupted outputs for some motherboards and BIOS settings (e.g. IOMMU).

### Performance Tuning

The following compilation options are also available to tweak performance:

| Option                        | Legal values           | Default | Description                                                                                                                                                                                                                                                                                                                                                                      |
|-------------------------------|------------------------|---------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GGML_CUDA_FORCE_MMQ           | Boolean                | false   | Force the use of custom matrix multiplication kernels for quantized models instead of FP16 cuBLAS even if there is no int8 tensor core implementation available (affects V100, CDNA and RDNA3+). MMQ kernels are enabled by default on GPUs with int8 tensor core support. With MMQ force enabled, speed for large batch sizes will be worse but VRAM consumption will be lower. |
| GGML_CUDA_FORCE_CUBLAS        | Boolean                | false   | Force the use of FP16 cuBLAS instead of custom matrix multiplication kernels for quantized models. There may be issues with numerical overflows (except for V100, CDNA and RDNA4 which use FP32 compute type by default) and memory use will be higher. Prompt processing may become faster on recent datacenter GPUs (the custom kernels were tuned primarily for RTX 3000/4000).   |
| GGML_CUDA_FA_QUANTS           | `all` or `type_K-type_V` list | q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16 | Select which K/V type combinations to compile the FlashAttention CUDA kernels for. `all` compiles every combination, but compilation takes much longer. Otherwise a `;`-separated list of `type_K-type_V` pairs; f16-f16 is always compiled. Combinations that were not compiled fall back to f16-f16 kernel with a warning. Legal types: f16, bf16, q4_0, q4_1, q5_0, q5_1, q8_0. |
| GGML_CUDA_FA_ALL_QUANTS       | Boolean                | false   | Deprecated alias for `GGML_CUDA_FA_QUANTS=all`.                                                                                                                                                                                                                                                                                                                               |

`GGML_CUDA_CUTLASS=ON` enables optional block-scaled matrix multiplication for dense MXFP4 and NVFP4 weights on SM120/SM121 Blackwell GPUs. It requires CUDA 12.9 or newer. CMake downloads the pinned CUTLASS release unless `FETCHCONTENT_SOURCE_DIR_CUTLASS` points to a local CUTLASS source tree.

Weights are repacked during loading without changing the GGUF format. Small batches use the repacked MMVQ kernels; larger batches use CUTLASS where supported, with the existing CUDA kernels as a fallback. MXFP4 uses FP8 activations and NVFP4 uses FP4 activations for CUTLASS prefill. Measure model accuracy as well as prompt processing and generation speed when enabling this option. `--no-repack`, `GGML_CUDA_FORCE_MMQ`, and `GGML_CUDA_FORCE_CUBLAS` disable automatic placement in the repacked buffer.

## MUSA

This provides GPU acceleration using a Moore Threads GPU. Make sure to have the [MUSA SDK](https://developer.mthreads.com/musa/musa-sdk) installed.

#### Download directly from Moore Threads

You may find the official downloads here: [Moore Threads developer site](https://developer.mthreads.com/sdk/download/musa).

### Compilation

```bash
cmake -B build -DGGML_MUSA=ON
cmake --build build --config Release
```

#### Override Compute Capability Specifications

By default, compute capabilities `2.2` (MTT S4000) and `3.1` (MTT S5000) are enabled, compute capability `2.1` (MTT S70, MTT S80, MTT S3000) is deprecated and has to be enabled explicitly. To customize this behavior, you can specify the `MUSA_ARCHITECTURES` option in the CMake command:

```bash
cmake -B build -DGGML_MUSA=ON -DMUSA_ARCHITECTURES="31"
cmake --build build --config Release
```

This configuration enables only compute capability `3.1` (MTT S5000) during compilation, which can help reduce compilation time.

#### Compilation options

Most of the compilation options available for CUDA should also be available for MUSA, though they haven't been thoroughly tested yet.

- For static builds, add `-DBUILD_SHARED_LIBS=OFF` and `-DCMAKE_POSITION_INDEPENDENT_CODE=ON`:
  ```
  cmake -B build -DGGML_MUSA=ON \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  cmake --build build --config Release
  ```

### Runtime MUSA environmental variables

You may set the [musa environmental variables](https://docs.mthreads.com/musa-sdk/musa-sdk-doc-online/programming_guide/Z%E9%99%84%E5%BD%95/) at runtime.

```bash
# Use `MUSA_VISIBLE_DEVICES` to hide the first compute device.
MUSA_VISIBLE_DEVICES="-0" ./build/bin/llama-server --model /srv/models/llama.gguf
```

### Unified Memory

The environment variable `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` can be used to enable unified memory in Linux. This allows swapping to system RAM instead of crashing when the GPU VRAM is exhausted.

## HIP

This provides GPU acceleration on HIP-supported AMD GPUs.
Make sure to have ROCm installed.
You can download it from your Linux distro's package manager or from here: [ROCm Quick Start (Linux)](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/tutorial/quick-start.html#rocm-install-quick).

- Using `CMake` for Linux (assuming a gfx1030-compatible AMD GPU):
  ```bash
  HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
      cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DCMAKE_BUILD_TYPE=Release \
      && cmake --build build --config Release -- -j 16
  ```

  Note: `GPU_TARGETS` is optional, omitting it will build the code for all GPUs in the current system.

  Note that if you get the following error:
  ```
  clang: error: cannot find ROCm device library; provide its path via '--rocm-path' or '--rocm-device-lib-path', or pass '-nogpulib' to build without ROCm device library
  ```
  Try searching for a directory under `HIP_PATH` that contains the file
  `oclc_abi_version_400.bc`. Then, add the following to the start of the
  command: `HIP_DEVICE_LIB_PATH=<directory-you-just-found>`, so something
  like:
  ```bash
  HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -p)" \
  HIP_DEVICE_LIB_PATH=<directory-you-just-found> \
      cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DCMAKE_BUILD_TYPE=Release \
      && cmake --build build -- -j 16
  ```

- Using `CMake` for Windows (using x64 Native Tools Command Prompt for VS, and assuming a gfx1100-compatible AMD GPU):
  ```bash
  set PATH=%HIP_PATH%\bin;%PATH%
  cmake -S . -B build -G Ninja -DGPU_TARGETS=gfx1100 -DGGML_HIP=ON -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
  cmake --build build
  ```
  If necessary, adapt `GPU_TARGETS` to the GPU arch you want to compile for. The above example uses `gfx1100` that corresponds to Radeon RX 7900XTX/XT/GRE. You can find a list of targets [here](https://llvm.org/docs/AMDGPUUsage.html#processors)
  Find your gpu version string by matching the most significant version information from `rocminfo | grep gfx | head -1 | awk '{print $2}'` with the list of processors, e.g. `gfx1035` maps to `gfx1030`.


The environment variable [`HIP_VISIBLE_DEVICES`](https://rocm.docs.amd.com/en/latest/understand/gpu_isolation.html#hip-visible-devices) can be used to specify which GPU(s) will be used.
If your GPU is not officially supported you can use the environment variable [`HSA_OVERRIDE_GFX_VERSION`] set to a similar GPU, for example 10.3.0 on RDNA2 (e.g. gfx1030, gfx1031, or gfx1035) or 11.0.0 on RDNA3. Note that [`HSA_OVERRIDE_GFX_VERSION`] is [not supported on Windows](https://github.com/ROCm/ROCm/issues/2654)

### Unified Memory

On Linux it is possible to use unified memory architecture (UMA) to share main memory between the CPU and integrated GPU by setting environment variable `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`. However, this hurts performance for non-integrated GPUs (but enables working with integrated GPUs).

## Vulkan

### For Windows Users:
**w64devkit**

Download and extract [`w64devkit`](https://github.com/skeeto/w64devkit/releases).

Download and install the [`Vulkan SDK`](https://vulkan.lunarg.com/sdk/home#windows) with the default settings.

Launch `w64devkit.exe` and run the following commands to copy Vulkan dependencies:
```sh
SDK_VERSION=1.3.283.0
cp /VulkanSDK/$SDK_VERSION/Bin/glslc.exe $W64DEVKIT_HOME/bin/
cp /VulkanSDK/$SDK_VERSION/Lib/vulkan-1.lib $W64DEVKIT_HOME/x86_64-w64-mingw32/lib/
cp -r /VulkanSDK/$SDK_VERSION/Include/* $W64DEVKIT_HOME/x86_64-w64-mingw32/include/
cat > $W64DEVKIT_HOME/x86_64-w64-mingw32/lib/pkgconfig/vulkan.pc <<EOF
Name: Vulkan-Loader
Description: Vulkan Loader
Version: $SDK_VERSION
Libs: -lvulkan-1
EOF

```

Switch into the `llama.cpp` directory and build using CMake.
```sh
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release
```

**Git Bash MINGW64**

Download and install [`Git-SCM`](https://git-scm.com/downloads/win) with the default settings

Download and install [`Visual Studio Community Edition`](https://visualstudio.microsoft.com/) and make sure you select `C++`

Download and install [`CMake`](https://cmake.org/download/) with the default settings

Download and install the [`Vulkan SDK`](https://vulkan.lunarg.com/sdk/home#windows) with the default settings.

Go into your `llama.cpp` directory and right click, select `Open Git Bash Here` and then run the following commands

```
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release
```

Now you can load the model in conversation mode using `Vulkan`

```sh
build/bin/Release/llama-cli -m "[PATH TO MODEL]" -ngl 100 -c 16384 -t 10 -n -2
```

**MSYS2**

Install [MSYS2](https://www.msys2.org/) and then run the following commands in a UCRT terminal to install dependencies.
```sh
pacman -S git \
    mingw-w64-ucrt-x86_64-gcc \
    mingw-w64-ucrt-x86_64-cmake \
    mingw-w64-ucrt-x86_64-vulkan-devel \
    mingw-w64-ucrt-x86_64-shaderc \
    mingw-w64-ucrt-x86_64-spirv-headers
```

Switch into the `llama.cpp` directory and build using CMake.
```sh
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release
```

### For Docker users:

You don't need to install the Vulkan SDK. It will be installed inside the container.

```sh
# Build the image
docker build -t llama-cpp-vulkan --target light -f .devops/vulkan.Dockerfile .

# Then, use it:
docker run -it --rm -v "$(pwd):/app:Z" --device /dev/dri/renderD128:/dev/dri/renderD128 --device /dev/dri/card1:/dev/dri/card1 llama-cpp-vulkan -m "/app/models/YOUR_MODEL_FILE" -p "Building a website can be done in 10 simple steps:" -n 400 -e -ngl 33
```

### For Linux users:

#### Using the LunarG Vulkan SDK

First, follow the official LunarG instructions for the installation and setup of the Vulkan SDK in the [Getting Started with the Linux Tarball Vulkan SDK](https://vulkan.lunarg.com/doc/sdk/latest/linux/getting_started.html) guide.

> [!IMPORTANT]
> After completing the first step, ensure that you have used the `source` command on the `setup_env.sh` file inside of the Vulkan SDK in your current terminal session. Otherwise, the build won't work. Additionally, if you close out of your terminal, you must perform this step again if you intend to perform a build. However, there are ways to make this persistent. Refer to the Vulkan SDK guide linked in the first step for more information about any of this.

#### Using system packages

On Debian / Ubuntu, you can install the required dependencies using:
```sh
sudo apt-get install libvulkan-dev glslc spirv-headers
```

If the packaged `glslc` lacks `GL_EXT_integer_dot_product`, the build emits the same integer dot product instructions through `GL_EXT_spirv_intrinsics`, so the integer dot product shaders are still built.

SPIRV-Headers (`spirv/unified1/spirv.hpp`) are required for the Vulkan backend and are **not** always pulled in by the Vulkan loader dev package alone. Other distros use names such as `spirv-headers` (Ubuntu / Debian / Arch), or `spirv-headers-devel` (Fedora / openSUSE). On Windows, the LunarG Vulkan SDK’s `Include` directory already contains these headers.

#### Common steps

Second, after verifying that you have followed all of the SDK installation/setup steps, use this command to make sure before proceeding:
```bash
vulkaninfo
```

Then, assuming you have `cd` into your llama.cpp folder and there are no errors with running `vulkaninfo`, you can proceed to build llama.cpp using the CMake commands below:
```bash
cmake -B build -DGGML_VULKAN=1
cmake --build build --config Release
```

Finally, after finishing your build, you should be able to do something like this:
```bash
# Test the output binary
# "-ngl 99" should offload all of the layers to GPU for most (if not all) models.
./build/bin/llama-cli -m "PATH_TO_MODEL" -p "Hi you how are you" -ngl 99

# You should see in the output, ggml_vulkan detected your GPU. For example:
# ggml_vulkan: Using Intel(R) Graphics (ADL GT2) | uma: 1 | fp16: 1 | warp size: 32
```

### Opt-in relaxed numerics (RADV RDNA3)

These switches are off by default. Each trades a small, measured KLD against the default routes for speed, and applies to Q8_0 mat-vecs of 9 to 48 columns on RADV RDNA3.

- `GGML_VK_RELAXED_NUMERICS=1` turns on both routes below.
- `GGML_VK_MMVQ_WMMA_WIDE=1` runs the mat-vecs on int8 WMMA with Q8_1 activations.
- `GGML_VK_MMVQ_WMMA_WIDE_F16=1` runs them on f16 WMMA with f32 accumulation. It takes the shapes it covers (512 to 4095 rows and the 8192 x 256 shape) when both routes are on.

A route's own switch wins over `GGML_VK_RELAXED_NUMERICS` when it is set: `GGML_VK_RELAXED_NUMERICS=1 GGML_VK_MMVQ_WMMA_WIDE=0` leaves the int8 route off. `GGML_VK_MMVQ_WMMA=0` also turns the int8 route off, because it builds on the same WMMA mat-vec device check; the f16 route does not read it.

K is a multiple of 64 from 256: the int8 route takes K up to 4096, the f16 route K up to 4096 or, from 2048 rows, any larger K. The rule was fitted on K <= 4096; 2048 rows and up keep the shape the ship lease measured at K = 6144, and the other larger K (Qwen3.8 Q8_0, K = 5120 at 1024 rows, loses in-model) stays on the default routes.

### Strix Halo (gfx1151) route switches

These routes run on RADV gfx1151 only; other devices keep their routes and ignore the switches. A switch marked "on" is read as an integer, and `0` turns the route off. A switch marked "off" turns the route on for any nonzero integer. `GGML_VK_RELAXED_NUMERICS` does not change them.

| Switch | Default | Effect |
|---|---|---|
| `GGML_VK_FUSE_FFN_ROUTER` | on | single-token FFN router fusion |
| `GGML_VK_FUSE_SSM_GATES` | on | merged SSM gate projections |
| `GGML_VK_FUSE_SSM_QKVZ` | on | the extra SSM QKVZ projection read with the gates |
| `GGML_VK_FUSE_SSM_DEFERRED` | on | deferred-state SSM fusion |
| `GGML_VK_MMVQ_ID_SWIGLU` | on | Q4_K and Q5_K gate and up `MUL_MAT_ID` with SwiGLU in one mat-vec (also needs `GGML_VK_MMID_ROUTED_PAIR`) |
| `GGML_VK_MMVQ_Q8_0_8` | on | the q8_0_8 pipelines for 7 to 16 column Q8_0 projections of the verification step |
| `GGML_VK_MMID_Q45` | on | the 64-lane Q4_K and Q5_K `MUL_MAT_ID` mat-vec |
| `GGML_VK_MMID_WMMA_LANES` | on | alternating WMMA lanes in the routed expert tiles |
| `GGML_VK_MMID_BATCH_KB` | 4096 and 16384 | stripe size in KB of batched K-quant expert reads; `0` dispatches per token |
| `GGML_VK_SSM_IN_CONV_PACK` | on | packed SSM input convolution |
| `GGML_VK_GDN_WINDOW` | on | 8-token gated delta net windows |
| `GGML_VK_GDN_DEFERRED_PREFIX` | on | prefix kernel of the deferred gated delta net |
| `GGML_VK_MMID_VEC_MAX` | off | raises the token limit of the `MUL_MAT_ID` mat-vec route to N, at most 32 |
| `GGML_VK_MMID_GROUPS` | off | grouped `MUL_MAT_ID` expert tiles |
| `GGML_VK_MMVQ_Q8_0_PACK` | off | packed Q8_0 tiles for the mat-vec |
| `GGML_VK_MMVQ_Q4_K_PACK` | off | packed Q4_K tiles for the mat-vec |
| `GGML_VK_Q8_0_WMMA_PACK` | off | packed Q8_0 tile reuse in the dense WMMA GEMM |
| `GGML_VK_HC_UP_PACK` | off | packed hyper-connection up projection tiles |
| `GGML_VK_HC_RESIDUAL` | off | `bf16` or `f16` stores the hyper-connection residual in that type instead of f32 |

### For Mac users:

Generally, follow LunarG's [Getting Started with the MacOS Vulkan SDK](https://vulkan.lunarg.com/doc/sdk/latest/mac/getting_started.html) guide for installation and setup of the Vulkan SDK. There are two options of Vulkan drivers on macOS, both of which implement translation layers to map Vulkan to Metal. They can be hot-swapped by setting the `VK_ICD_FILENAMES` environment variable to point to the respective ICD JSON file.

Check the box for "KosmicKrisp" during the LunarG Vulkan SDK installation.

Set environment variable for the LunarG Vulkan SDK after installation (and optionally add to your shell profile for persistence):
```bash
source /path/to/vulkan-sdk/setup-env.sh
```

#### Using MoltenVK

MoltenVK is the default Vulkan driver installed with the LunarG Vulkan SDK on macOS, so you can use the above environment variable settings as is.

#### Using KosmicKrisp

Override the environment variable for KosmicKrisp:
```bash
export VK_ICD_FILENAMES=$VULKAN_SDK/share/vulkan/icd.d/libkosmickrisp_icd.json
export VK_DRIVER_FILES=$VULKAN_SDK/share/vulkan/icd.d/libkosmickrisp_icd.json
```

#### Build

This is the only step different from [above](#common-steps) instructions.
```bash
cmake -B build -DGGML_VULKAN=1 -DGGML_METAL=OFF
cmake --build build --config Release
```

### Vulkan environment switches

Every `GGML_VK_*` variable the Vulkan backend reads. Unless noted, "Set" means any value, and `0` turns a default-on switch off.

| Variable | Effect |
| --- | --- |
| `GGML_VK_ALLOW_CPU_DEVICES` | Any non-empty value other than 0 lets CPU Vulkan devices (lavapipe) be used; for tests |
| `GGML_VK_ALLOW_GRAPHICS_QUEUE` | Set: also use a graphics-capable queue family for compute; off by default |
| `GGML_VK_ALLREDUCE_SPIN_US` | Microseconds the multi-GPU all-reduce spins before sleeping; negative values count as 0 |
| `GGML_VK_ASYNC_USE_TRANSFER_QUEUE` | Set: use the dedicated transfer queue for async copies on devices that do not prefer it |
| `GGML_VK_BF16_B_F16` | 0: keep B as F32 for BF16 weights on the f16 coopmat route, so B values beyond the f16 range stay finite; default on |
| `GGML_VK_BF16_MATVEC` | Read exactly-BF16 F32 weights as BF16 in mat-vecs; unset: RADV GFX11 only, 1: every device, 0: never |
| `GGML_VK_BF16_WEIGHTS` | 0: read F32 weights as F32 even where a BF16 copy holds the same values; default on |
| `GGML_VK_COUNT_EXPERTS_WG` | 0: disable the workgroup expert-count kernel; default on |
| `GGML_VK_DEBUG_MARKERS` | Set: enable VK_EXT_debug_utils so captures show named regions |
| `GGML_VK_DENSE_F16COOPMAT` | 0: keep dense GEMMs on int8 MMQ instead of the f16 cooperative-matrix route; default on |
| `GGML_VK_DENSE_N_CHUNK` | 0: run wide dense Q8_0 GEMMs whole instead of in column chunks; default on |
| `GGML_VK_DENSE_N_CHUNK_WIDE` | Chunk columns for the wide dense Q8_0 case; 0 off; unset: the RADV RDNA3 default |
| `GGML_VK_DISABLE_ALLREDUCE` | Set: disable the multi-GPU all-reduce |
| `GGML_VK_DISABLE_ASYNC` | Set: disable async execution |
| `GGML_VK_DISABLE_BFLOAT16` | Set: do not use VK_KHR_shader_bfloat16 |
| `GGML_VK_DISABLE_COOPMAT` | Set: do not use VK_KHR_cooperative_matrix |
| `GGML_VK_DISABLE_COOPMAT2` | Set: do not use VK_NV_cooperative_matrix2 |
| `GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR` | Set: do not use the cooperative-matrix decode-vector extension |
| `GGML_VK_DISABLE_DESCRIPTOR_REUSE` | Set: build new descriptor sets instead of reusing them |
| `GGML_VK_DISABLE_DOT2` | Set: do not use VK_VALVE_shader_mixed_float_dot_product |
| `GGML_VK_DISABLE_F16` | Set: do not use f16 storage and compute |
| `GGML_VK_DISABLE_FA_FLIP` | Set: never use the flipped-ownership flash-attention kernel |
| `GGML_VK_DISABLE_FUSION` | Set: disable graph fusion on every device |
| `GGML_VK_DISABLE_GRAPH_OPTIMIZE` | Set: skip the backend graph reordering |
| `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT` | Set: do not use VK_KHR_shader_integer_dot_product |
| `GGML_VK_DISABLE_MMVQ` | Set: never use the quantized-B mat-vec (MMVQ) |
| `GGML_VK_DISABLE_MULTI_ADD` | Set: do not fuse chains of ADDs into one multi-add pass |
| `GGML_VK_DISABLE_NARROW_MUL_MAT` | Set: disable the narrow MUL_MAT path |
| `GGML_VK_DISABLE_OCP_FP4` | Set: do not use the OCP FP4 shader path |
| `GGML_VK_DISABLE_SMALL_K_MATVEC` | Set: disable the small-K mat-vec on RADV GFX11 |
| `GGML_VK_DISABLE_STREAM_K` | Set: disable stream-K scheduling |
| `GGML_VK_ENABLE_MEMORY_PRIORITY` | Set: use VK_EXT_memory_priority where the device has it |
| `GGML_VK_FA_BACK_SCALAR` | Set: force the scalar flash-attention path on devices with cooperative-matrix 2 |
| `GGML_VK_FA_BC` | Flash-attention tile override, 1 to the build limit; invalid values are reported and ignored |
| `GGML_VK_FA_BIAS_COOP` | Cooperative bias staging in flash attention; unset: coopmat1 on RADV GFX11, 1: every coopmat1 device, 0: off |
| `GGML_VK_FA_BIAS_COOP_LOG` | Non-zero: log each flash-attention dispatch that takes the cooperative bias staging |
| `GGML_VK_FA_BIAS_FOLD` | 0: do not fold the bias into the staging; default on where the cooperative staging is on |
| `GGML_VK_FA_BIAS_FOLD_LOG` | Non-zero: log each flash-attention dispatch that folds the bias |
| `GGML_VK_FA_BIAS_SUB` | 0: keep the flash-attention bias subtraction as its own pass; default on |
| `GGML_VK_FA_BR` | Flash-attention tile override, 1 to the build limit; invalid values are reported and ignored |
| `GGML_VK_FA_DEBUG` | Set: print the flash-attention override and tuning state |
| `GGML_VK_FA_DEQUANT` | 1: always dequantize quantized K and V once per layer for flash attention; 0: never; unset: by shape |
| `GGML_VK_FA_DEQUANT_RESERVE_MB` | Memory in MiB kept free when deciding to dequantize K and V; default 1024 |
| `GGML_VK_FA_DSPLIT` | Flash-attention split override, 1 to the build limit; invalid values are reported and ignored |
| `GGML_VK_FA_F16ACC` | 1: force f16 accumulation in flash attention |
| `GGML_VK_FA_F32_KV_FP16` | Set: allow f16 staging for F32 K and V with f32 accumulation |
| `GGML_VK_FA_MR` | Multi-row flash attention; unset: default routing, 1: every eligible shape, 0: off |
| `GGML_VK_FA_MR_H` | Heads per multi-row workgroup; 0 or unset: default |
| `GGML_VK_FA_MR_LAZY` | 0: multi-row kernel rescales O at every step; default skips identity rescales |
| `GGML_VK_FA_MR_LIST4_MIN_KV` | Smallest KV length for 4-token key lists in multi-row flash attention; 0: never; unset: built-in default |
| `GGML_VK_FA_MR_LOG` | Non-zero: log each multi-row flash-attention dispatch |
| `GGML_VK_FA_MR_NOEB` | 0: multi-row kernel keeps its loop-end barrier; default drops it |
| `GGML_VK_FA_MR_VPOST` | 0: multi-row kernel loads V^T after the softmax barrier; default loads it before |
| `GGML_VK_FA_MR_VSTAGE` | 0: the group-list kernel reads V^T instead of staging V rows in LDS; default stages |
| `GGML_VK_FA_NOSUBGROUP` | Flash-attention override: non-zero builds the kernel without subgroup ops, 0 keeps them |
| `GGML_VK_FA_PREP_FUSE` | 0: keep the flash-attention input preparation as separate passes; default on |
| `GGML_VK_FA_RSPLIT` | Flash-attention split override, 1 to the build limit; invalid values are reported and ignored |
| `GGML_VK_FA_SGS` | Flash-attention subgroup-size override, 1 to the build limit; invalid values are reported and ignored |
| `GGML_VK_FA_SPARSE_DISABLE` | Set: never use the sparse flash-attention kernel |
| `GGML_VK_FA_STAGING` | Flash-attention override: non-zero stages K/V in shared memory, 0 does not |
| `GGML_VK_FA_VT` | V^T flash-attention kernel; unset: default routing, 1: everywhere, 0: off |
| `GGML_VK_FA_WAVE32` | Wave32 pin for flash attention: 1 applies the rule (default), 0 off, 2 forces it; diagnostic |
| `GGML_VK_FA_WG` | Flash-attention workgroup-size override, 1 to the build limit; invalid values are reported and ignored |
| `GGML_VK_FIRST_NODES_PER_SUBMIT` | Nodes in the first command-buffer submit of a graph, clamped to the per-submit maximum |
| `GGML_VK_FORCE_BF16_COPY_FAIL` | Non-zero: fail every BF16 weight-copy allocation, to test the F32 fallback |
| `GGML_VK_FORCE_FA_FLIP` | Set: allow the flipped-ownership flash-attention kernel on every architecture |
| `GGML_VK_FORCE_MAX_ALLOCATION_SIZE` | Override the maximum single allocation size, in bytes |
| `GGML_VK_FORCE_MAX_BUFFER_SIZE` | Override the maximum buffer size, in bytes |
| `GGML_VK_FORCE_MMVQ` | Set: use the quantized-B mat-vec (MMVQ) wherever it applies |
| `GGML_VK_FORCE_STREAM_K` | Set: force stream-K scheduling |
| `GGML_VK_FORCE_XE_FA` | Set: use the Xe flash-attention kernel on 32-wide subgroup devices with a 16x16x16 f32 cooperative matrix |
| `GGML_VK_FUSE_ATTN_GATE_PACK` | 0: disable the attention gate pack fusion; default on |
| `GGML_VK_FUSE_CONTROL_MIX` | 0: run the controller mix as separate passes; default on |
| `GGML_VK_FUSE_DEPTH_MIX` | 0: run the depth mix as separate passes; default on |
| `GGML_VK_FUSE_GDN_CACHE` | 0: keep the gated-delta-net and its state copy into the cache as two passes; default on |
| `GGML_VK_FUSE_GDN_L2` | 0: disable the SSM input conv fusion that includes the L2 norm of Q and K; default on |
| `GGML_VK_FUSE_GLU_MATVEC` | 0: do not fuse the GLU into the mat-vec; default on, RADV RDNA3 only |
| `GGML_VK_FUSE_GLU_Q8_1` | 0: keep the SWIGLU apart from the pass that quantizes its result; default on |
| `GGML_VK_FUSE_HC_ACT` | 0: disable the HC_ACT fusion and its graph reordering; default on |
| `GGML_VK_FUSE_L2_CLIP` | 0: run the L2 clips as separate passes; default on |
| `GGML_VK_FUSE_LOOP_CTRL` | 0: run the loop controller unfused; default on |
| `GGML_VK_FUSE_MERGED_GATES` | 0: disable the four-node merged-gates fusion; default on |
| `GGML_VK_FUSE_MMID_MUL_MUL` | 0: run the second MUL after a MUL_MAT_ID+MUL as its own pass; default on |
| `GGML_VK_FUSE_MOE_GATE_ADD` | 0: disable the MoE gate-add fusion; default on |
| `GGML_VK_FUSE_NORM_EXTRA` | 0: disable the RMS_NORM+MUL+MUL and RMS_NORM+SCALE fusions on the short-row kernel; default on |
| `GGML_VK_FUSE_NORM_IMROPE` | 0: do not fuse RMS_NORM+MUL+IMROPE; default on |
| `GGML_VK_FUSE_PLE_TAP` | 0: disable the PLE tap fusion; default on |
| `GGML_VK_FUSE_SELECT_MASK` | 0: disable the select-mask fusion; default on |
| `GGML_VK_FUSE_SHORT_CONV` | 0: disable the short-conv fusion; default on |
| `GGML_VK_FUSE_SHORT_CONV_DYN` | 0: run the dynamic-tap short convs as separate passes; default on |
| `GGML_VK_FUSE_SHORT_CONV_STATE` | 0: keep the concat and the state copy of a short conv as their own passes; default on |
| `GGML_VK_FUSE_SHORT_CONV_STATE_ADD` | 0: leave the residual ADD behind the short-conv SCALE as its own pass; default on |
| `GGML_VK_FUSE_SITU` | 0: keep the ten SITU nodes as separate passes; default on |
| `GGML_VK_FUSE_SSM_CONV_SILU_STATE` | 0: disable the SSM conv SILU and state-write fusion; default on |
| `GGML_VK_FUSE_SSM_IN_CONV` | 0: disable the packed SSM input conv fusion; default on |
| `GGML_VK_FUSION_DEBUG` | Set: log at debug level why a direct SSM conv fusion did not match |
| `GGML_VK_GDN_GATED_NORM` | 0: disable the gated-delta-net gated-norm fusion; default on |
| `GGML_VK_GDN_OUT_F16B` | 0: keep the gated norm output in f32 for the GEMM to convert; default on |
| `GGML_VK_GDN_REF` | 0: disable the reference gated-delta-net kernel, used from a minimum token count; default on |
| `GGML_VK_GDN_WIDE` | 0: disable the wide gated-delta-net kernel; default on |
| `GGML_VK_GET_ROWS_BCAST` | 0: disable the GET_ROWS broadcast fusion; default on |
| `GGML_VK_HC_DEFER_POST` | 0: do not fuse the hyper-connection post step with the RMS norm after it; default on |
| `GGML_VK_HC_GEMM` | 0: disable the hyper-connection GEMM path; default on |
| `GGML_VK_HC_NORM_F16` | 0: do not use the f16 hyper-connection norm pipeline; default on |
| `GGML_VK_HC_NORM_Q8` | 0: HC_PRE keeps a private F16 copy of the normalized input instead of reading the Q8 tiles; default on |
| `GGML_VK_HC_PRODUCER_Q8` | 0: disable the hyper-connection producer Q8 route, which also needs HC_GEMM; default on |
| `GGML_VK_HC_Q8_FOLD` | 0: disable the Q8 fold of the hyper-connection route; default on |
| `GGML_VK_HC_SHARED_GATE` | 0: disable the shared-gate hyper-connection MoE fusion; default on |
| `GGML_VK_HC_UP_PRE_DECODE` | 0: keep the decode hc_up mat-vec and DSV4_HC_PRE as two dispatches; default on |
| `GGML_VK_INDEXER_FAST` | 0: disable the fast lightning-indexer kernel, which needs cooperative matrices; default on |
| `GGML_VK_IRQ_KEEPER` | 0 off, other values on; unset: on for RADV gfx1151 only. Linux only, not Android |
| `GGML_VK_KEEPALIVE` | Seconds between idle keep-alive writes to the device; 0 or unset: off |
| `GGML_VK_MAX_NODES_PER_SUBMIT` | Nodes per command-buffer submit, at least 1; default 100 |
| `GGML_VK_MEMORY_LOGGER` | Set: log device memory allocations |
| `GGML_VK_MMID_EPILOGUE` | 0: disable the MUL_MAT_ID+MUL GEMM epilogue fusion (the mat-vec fusion is unaffected); default on |
| `GGML_VK_MMID_PAIR_A_SELECT` | 0: use the plain exchange pipeline for the routed MoE pair; default uses A-select where the type has one |
| `GGML_VK_MMID_PREFETCH` | 0: keep the MoE expert GEMMs on int8 MMQ instead of the prefetch route; default on, RADV GFX11 with cooperative matrices |
| `GGML_VK_MMID_PREFETCH_LOG` | Non-zero: print the MUL_MAT_ID GEMM pipeline each time it changes |
| `GGML_VK_MMID_ROUTED` | 0: keep every MUL_MAT_ID off the routed route; default on |
| `GGML_VK_MMID_ROUTED_PAIR` | 0: disable the routed MoE pair route; default on |
| `GGML_VK_MMQ_CM1_FEW_COLS` | 0: keep the one-wave and four-wave int8 coopmat tiles off below 65 columns on RADV RDNA3; default on |
| `GGML_VK_MMQ_CM1_WIDE` | 0: keep the 32x32 warp tiles of the large int8 MMQ tile off on RDNA3; default on |
| `GGML_VK_MMQ_PACKSTORE` | 0: keep the per-element store in int8 MMQ instead of the packed vec4 store; default on |
| `GGML_VK_MMVQ_WIDE` | 0: keep 9-16 column dense mat-muls off the mat-vec; default on |
| `GGML_VK_MMVQ_WMMA` | 0: keep the wide mat-vecs on the integer-dot shader instead of WMMA; default on |
| `GGML_VK_MMVQ_WMMA_WIDE` | 1: run Q8_0 mat-vecs of 9 to 48 columns on int8 WMMA on RADV RDNA3; unset: follows `GGML_VK_RELAXED_NUMERICS`, off |
| `GGML_VK_MMVQ_WMMA_WIDE_F16` | 1: run them on f16 WMMA with f32 accumulation on RADV RDNA3; unset: follows `GGML_VK_RELAXED_NUMERICS`, off |
| `GGML_VK_MM_PREFETCH` | 0: run the f16-B GEMMs on the generic quant coopmat matmul, which has no XL tile; default on |
| `GGML_VK_MM_XL` | 0: keep the prefetch matmuls on their 128x128 L tile; default on |
| `GGML_VK_MOE_HC_COMBINE` | 0: disable the MoE hyper-connection combine; default on |
| `GGML_VK_NORM_SMALL` | 0: disable the short-row RMS_NORM kernel and the fusions that only it has; default on |
| `GGML_VK_PAIR_K256` | 0: disable the K256 pair-codes variant for Q4_K; default on |
| `GGML_VK_PERF_LOGGER` | Set: log per-op timings |
| `GGML_VK_PERF_LOGGER_CONCURRENT` | Set: the perf logger runs in its concurrent mode |
| `GGML_VK_PERF_LOGGER_FREQUENCY` | Print the perf logger table once per this many graph computes |
| `GGML_VK_PIPELINE_STATS` | Name filter: print compiler statistics for matching pipelines |
| `GGML_VK_PREFER_HOST_MEMORY` | 0: allocate buffers in device memory; any other value: prefer host memory; unset: on for RADV gfx1151, where it avoids "Not enough memory for command submission" on large contexts, off elsewhere. Before this change any value, including 0, turned it on |
| `GGML_VK_Q8_0_WMMA` | 0: keep dense Q8_0 GEMMs on int8 MMQ; default on |
| `GGML_VK_Q8_0_WMMA_PW` | 0: keep narrow dense Q8_0 GEMMs on the dense tile without producer waves; default on |
| `GGML_VK_RELAXED_NUMERICS` | 1: turn on both wide WMMA mat-vec routes unless their own switch is set; default off |
| `GGML_VK_SERIALIZE_SUBMISSIONS` | Set: serialize queue submissions for diagnostics |
| `GGML_VK_SHARED_AVAIL_REWRITE` | 0: keep the per-access shared availability operations on Mesa before 25.3; default on |
| `GGML_VK_SSMCONV_DIRECT` | 0: keep the CONCAT before SSM_CONV; default reads the state directly for ubatches of 8 or more tokens |
| `GGML_VK_SUBALLOCATION_BLOCK_SIZE` | Suballocation block size, in bytes |
| `GGML_VK_SYNC_LOGGER` | Set: log queue synchronization |
| `GGML_VK_TBQ_COPY_SG_SIZE` | Override the subgroup size of the TBQ copy shader; invalid values are warned about and ignored |
| `GGML_VK_TILING_DISABLE` | Set: do not tile large operations on Adreno |
| `GGML_VK_VISIBLE_DEVICES` | Comma-separated device indices to expose, as CUDA_VISIBLE_DEVICES |

### Test hooks

`-DGGML_VULKAN_TEST_HOOKS=ON` (default `OFF`) adds test-only entry points to the Vulkan backend and builds the tests that use them, such as `test-vk-cover-check`, which checks the graph optimizer on a simulated device and needs no GPU.

Tests that need an AMD GFX11 device carry the `vulkan-strix` label and are not part of `ctest -L main`. Before each merge into the Vulkan stack, run `ctest -L "main|vulkan-strix"` on a Radeon 8060S (RADV, gfx1151): the `main` cases include ones that fuse only on RADV RDNA3, such as `test-vk-glue-fusions`.

## CANN
This provides NPU acceleration using the AI cores of your Ascend NPU. And [CANN](https://www.hiascend.com/en/software/cann) is a hierarchical APIs to help you to quickly build AI applications and service based on Ascend NPU.

For more information about Ascend NPU in [Ascend Community](https://www.hiascend.com/en/).

Make sure to have the CANN toolkit installed. You can download it from here: [CANN Toolkit](https://www.hiascend.com/developer/download/community/result?module=cann)

Go to `llama.cpp` directory and build using CMake.
```bash
cmake -B build -DGGML_CANN=on -DCMAKE_BUILD_TYPE=release
cmake --build build --config release
```

You can test with:

```bash
./build/bin/llama-cli -m PATH_TO_MODEL -p "Building a website can be done in 10 steps:" -ngl 32
```

If the following info is output on screen, you are using `llama.cpp` with the CANN backend:
```bash
llm_load_tensors:       CANN model buffer size = 13313.00 MiB
llama_init_from_model:       CANN compute buffer size =  1260.81 MiB
```

For detailed info, such as model/device supports, CANN install, please refer to [llama.cpp for CANN](./backend/CANN.md).

## ZenDNN

ZenDNN provides optimized deep learning primitives for AMD EPYC™ CPUs. It accelerates matrix multiplication operations for inference workloads.

### Compilation

- Using `CMake` on Linux (automatic build):

    ```bash
    cmake -B build -DGGML_ZENDNN=ON
    cmake --build build --config Release
    ```

    The first build will automatically download and build ZenDNN, which may take 5-10 minutes. Subsequent builds will be much faster.

- Using `CMake` with custom ZenDNN installation:

    ```bash
    cmake -B build -DGGML_ZENDNN=ON -DZENDNN_ROOT=/path/to/zendnn/install
    cmake --build build --config Release
    ```

### Testing

You can test with:

```bash
./build/bin/llama-cli -m PATH_TO_MODEL -p "Building a website can be done in 10 steps:" -n 50
```

For detailed information about hardware support, setup instructions, and performance optimization, refer to [llama.cpp for ZenDNN](./backend/ZenDNN.md).

## Arm® KleidiAI™
KleidiAI provides optimized Arm CPU microkernels used by the ggml CPU backend. Enabling it at build time makes those kernels available; it does not force every operation to use KleidiAI. At runtime, llama.cpp selects the best compatible CPU kernel from the detected CPU features, tensor type, operation shape, and active backend priority.

Supported targets:

| Platform | Supported ABI / architecture | Notes |
| --- | --- | --- |
| Linux | AArch64 / arm64 | Runtime CPU feature detection is automatic. |
| Android | `arm64-v8a` | Use the Android NDK command below for a portable build. |
| Apple | arm64 | Runtime CPU feature detection is automatic. Non-streaming SVE vector length is treated as unavailable. |
| Windows | arm64 | Runtime CPU feature detection is automatic. SMCU count is treated as unknown until a detection path is verified. |

`GGML_CPU_KLEIDIAI=ON` is valid only for AArch64/arm64 builds. Do not enable it for x86, 32-bit Arm, or Android ABIs other than `arm64-v8a`.

### Native AArch64/arm64 build

From the llama.cpp source directory:

```bash
cmake -S . -B build -DGGML_CPU_KLEIDIAI=ON
cmake --build build --config Release
```

### Android arm64-v8a NDK build

Set `ANDROID_NDK` to the Android NDK root, then run the following from the llama.cpp source directory. This command configures a portable Android `arm64-v8a` build with KleidiAI enabled and avoids Android dependencies that are not part of the NDK stable native API set.

```bash
cmake -S . -B build-android \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DGGML_CPU_KLEIDIAI=ON \
  -DGGML_NATIVE=OFF \
  -DGGML_OPENMP=OFF \
  -DGGML_LLAMAFILE=OFF \
  -DLLAMA_OPENSSL=OFF
cmake --build build-android --config Release --parallel
cmake --install build-android --prefix {install-dir} --config Release
```

Important Android options:

- `GGML_CPU_KLEIDIAI=ON` enables KleidiAI for Android `arm64-v8a`.
- `GGML_NATIVE=OFF` is required for cross-compilation because the build host CPU is not the Android target CPU.
- `GGML_OPENMP=OFF` avoids adding an OpenMP runtime dependency to this NDK command-line build.
- `GGML_LLAMAFILE=OFF` avoids the llamafile backend, which is not supported on Android.
- `LLAMA_OPENSSL=OFF` avoids depending on OpenSSL, which is not part of the Android NDK stable native API set.

The Android Studio project under `examples/llama.android` enables KleidiAI automatically for `arm64-v8a`. For Android command-line CMake builds on `arm64-v8a`, pass `-DGGML_CPU_KLEIDIAI=ON` explicitly.

Global -march flags such as `-march=armv8.7a` flag are not required for a portable Android `arm64-v8a` build. Global `-march` flags raise the baseline instruction set for generic code. No manual architecture-specific source selection is required; llama.cpp selects compatible KleidiAI kernels at runtime. The KleidiAI libraries internal CMake handles the -march flags for each particular kernel.

### Verifying the build

Run an installed or in-tree binary:

```bash
./build/bin/llama-cli -m PATH_TO_MODEL -p "What is a car?"
```

If KleidiAI is enabled, the output contains a line similar to:

```
load_tensors: CPU_KLEIDIAI model buffer size =  3474.00 MiB
```

This confirms that the model has tensors allocated through the KleidiAI CPU buffer. It does not prove that every operation, or any specific SME-family operation, used a KleidiAI microkernel. Runtime CPU features, tensor type, operation shape, and backend priority still control dispatch.

Depending on the build target, another backend may have higher priority than the CPU backend. To force CPU execution for a run, disable higher priority backends at build time, for example `-DGGML_METAL=OFF`, or use a runtime device option such as `--device none` where supported.

### Runtime dispatch

KleidiAI microkernels use Arm CPU features such as dotprod, i8mm, SVE, and SME/SME2. Build-time configuration makes the kernels available. Runtime dispatch selects a compatible kernel for the detected CPU and operation. Older or lower-feature CPUs fall back automatically to compatible kernels.

KleidiAI accelerates selected `GGML_OP_MUL_MAT` paths for F32 and common quantized formats. Exact coverage depends on the bundled KleidiAI version and the llama.cpp runtime selector, so unsupported tensor types, unsupported operation shapes, or higher priority backends may bypass KleidiAI even when the CPU supports the required Arm feature. This is also why a model may not use SME-family kernels on SME-capable hardware.

The current llama.cpp KleidiAI SVE selector only enables SVE kernels when the runtime SVE vector length is known to be QK8_0 bytes, currently 32 bytes. Linux and Android query this at runtime. Apple reports SVE capability separately from userspace non-streaming SVE availability, so llama.cpp treats the SVE vector length as unknown there. Windows exposes SVE feature presence but not the runtime SVE vector length used by this selector, so that value is also treated as unknown. Windows arm64 also treats SMCU count as unknown until a detection mechanism is verified.

The set of available SME-family kernels depends on the bundled KleidiAI version and the detected CPU capabilities. Production configuration does not require any KleidiAI runtime environment variables.

### Diagnostics and debug overrides

KleidiAI runtime environment variables are diagnostics/debug overrides, not production configuration. Leave them unset for normal use.

`GGML_KLEIDIAI_SME` controls SME-family kernel selection and overrides the maximum number of threads assigned to selected quantized SME-family kernels:

- Not set: use automatic runtime detection.
- `0`: disable SME-family kernels.
- `<n> > 0`: enable compatible SME-family kernels and allow up to `<n>` threads for quantized SME-family kernels.

On Windows arm64, use `GGML_KLEIDIAI_SME=<n>` as the temporary diagnostics/debug override for SME thread-cap calibration until automatic SMCU count detection is verified.

If the CPU does not support the required SME-family capability for a bundled kernel, that kernel is disabled regardless of the environment variable.

## OpenCL

This provides GPU acceleration through OpenCL on recent Adreno GPU.
More information about OpenCL backend can be found in [OPENCL.md](./backend/OPENCL.md) for more information.

### Android

Assume NDK is available in `$ANDROID_NDK`. First, install OpenCL headers and ICD loader library if not available,

```sh
mkdir -p ~/dev/llm
cd ~/dev/llm

git clone https://github.com/KhronosGroup/OpenCL-Headers && \
cd OpenCL-Headers && \
cp -r CL $ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/include

cd ~/dev/llm

git clone https://github.com/KhronosGroup/OpenCL-ICD-Loader && \
cd OpenCL-ICD-Loader && \
mkdir build_ndk && cd build_ndk && \
cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DOPENCL_ICD_LOADER_HEADERS_DIR=$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/include \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=24 \
  -DANDROID_STL=c++_shared && \
ninja && \
cp libOpenCL.so $ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android
```

Then build llama.cpp with OpenCL enabled,

```sh
cd ~/dev/llm

git clone https://github.com/ggml-org/llama.cpp && \
cd llama.cpp && \
mkdir build-android && cd build-android

cmake .. -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_OPENCL=ON

ninja
```

### Windows Arm64

First, install OpenCL headers and ICD loader library if not available,

```powershell
mkdir -p ~/dev/llm

cd ~/dev/llm
git clone https://github.com/KhronosGroup/OpenCL-Headers && cd OpenCL-Headers
mkdir build && cd build
cmake .. -G Ninja `
  -DBUILD_TESTING=OFF `
  -DOPENCL_HEADERS_BUILD_TESTING=OFF `
  -DOPENCL_HEADERS_BUILD_CXX_TESTS=OFF `
  -DCMAKE_INSTALL_PREFIX="$HOME/dev/llm/opencl"
cmake --build . --target install

cd ~/dev/llm
git clone https://github.com/KhronosGroup/OpenCL-ICD-Loader && cd OpenCL-ICD-Loader
mkdir build && cd build
cmake .. -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_PREFIX_PATH="$HOME/dev/llm/opencl" `
  -DCMAKE_INSTALL_PREFIX="$HOME/dev/llm/opencl"
cmake --build . --target install
```

Then build llama.cpp with OpenCL enabled,

```powershell
cmake .. -G Ninja `
  -DCMAKE_TOOLCHAIN_FILE="$HOME/dev/llm/llama.cpp/cmake/arm64-windows-llvm.cmake" `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_PREFIX_PATH="$HOME/dev/llm/opencl" `
  -DBUILD_SHARED_LIBS=OFF `
  -DGGML_OPENCL=ON
ninja
```

## Android

To read documentation for how to build on Android, [click here](./android.md)

## WebGPU

The WebGPU backend relies on [Dawn](https://dawn.googlesource.com/dawn). Follow the instructions [here](https://dawn.googlesource.com/dawn/+/refs/heads/main/docs/quickstart-cmake.md) to install Dawn locally so that llama.cpp can find it using CMake. The current implementation is up-to-date with Dawn commit `94c3c9c`.

In the llama.cpp directory, build with CMake:

```
cmake -B build -DGGML_WEBGPU=ON
cmake --build build --config Release
```

Native builds must use a Dawn package compatible with the target platform and C++ runtime. For clang/libc++ builds, build Dawn with the same toolchain instead of combining it with a GCC/libstdc++ prebuilt package. Set `Dawn_DIR` or `CMAKE_PREFIX_PATH` to locate that package.

WebGPU does not require disabling CUDA, Vulkan, or Metal. Disable other GPU backends when isolating WebGPU measurements, or select the WebGPU device explicitly with `--device WebGPU`. Dynamic backend builds must package the WebGPU module alongside their other backend modules. WebGPU discovery through `ggml_backend_load_all()` is opt-in: set `GGML_WEBGPU_AUTOLOAD=1` before starting the process. Otherwise a packaged WebGPU module is not loaded, preserving the existing CUDA, Vulkan, and Metal selection. `--device WebGPU` selects an already registered device; it does not enable loading. The automatic loader keeps WebGPU disabled on Adreno 6xx when the Vulkan probe identifies that device family. Explicit module loading through `ggml_backend_load()` or `GGML_BACKEND_PATH` remains available and bypasses the automatic loading policy.

### Browser Support

Browser builds compile the engine to WebAssembly with [Emscripten](https://emscripten.org/) and use emdawnwebgpu to access the browser's WebGPU API. A native Bare addon cannot be loaded by a browser; the WASM build is a separate artifact.

Follow the instructions [here](https://dawn.googlesource.com/dawn/+/refs/heads/main/src/emdawnwebgpu/) to download or build the emdawnwebgpu package (Note that it might be safer to build the emdawnwebgpu package locally, so that it stays in sync with the version of Dawn you have installed above). When building using CMake, the path to the emdawnwebgpu port file needs to be set with the flag `EMDAWNWEBGPU_DIR`.

The backend requires the adapter to expose `shader-f16`. If it is missing, WebGPU registers no device and logs the reason. On affected Chromium NVIDIA/Vulkan configurations, launching Chromium with `--enable-dawn-features=vulkan_enable_f16_on_nvidia` can expose this feature. Check the actual adapter features and GPU offload logs before interpreting benchmark results.

To build the browser benchmark, activate Emscripten and run from the repository root:

```sh
emcmake cmake -S . -B build-webgpu-wasm -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_WEBGPU=ON \
    -DGGML_OPENMP=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_HTML=OFF \
    -DLLAMA_BUILD_APP=OFF \
    -DEMDAWNWEBGPU_DIR=/absolute/path/to/emdawnwebgpu_pkg
cmake --build build-webgpu-wasm --target llama-bench
python3 -m http.server 8000 --bind 127.0.0.1
```

Open `http://localhost:8000/tests/test-webgpu-browser.html`, select a GGUF model, and run the benchmark. The page stages the model in WASM memory and explicitly selects WebGPU. It uses one CPU thread because this build does not enable Emscripten pthreads. The benchmark target reserves an 8 MiB stack for model graph construction. Reload the page for each run because the benchmark exits its runtime. Require positive GPU layer-offload counts, benchmark results, and `EXIT: 0`; a feature probe alone does not establish that inference used the GPU. The page holds the model in browser memory, so allow enough memory for the model, staging copies, and inference buffers.

### Native registration test

With `GGML_WEBGPU=ON` and `LLAMA_BUILD_TESTS=ON`, build and run the registry regression test:

```sh
cmake --build build --target test-webgpu-registry
TEST_WEBGPU_REQUIRE_DEVICE=1 ctest --test-dir build -R '^test-webgpu-registry' --output-on-failure
```

Run this in separate native builds with `GGML_BACKEND_DL=ON` and `GGML_BACKEND_DL=OFF`. The test enables dynamic discovery with `GGML_WEBGPU_AUTOLOAD=1` and checks repeated registration and device reuse. A separate dynamic-build test verifies that `GGML_WEBGPU_AUTOLOAD=0` does not load WebGPU. Without `TEST_WEBGPU_REQUIRE_DEVICE=1`, an unavailable device or Dawn's Null test backend skips the test with exit code 77. With `TEST_WEBGPU_REQUIRE_DEVICE=1`, either condition fails the test. For a deliberately disabled adapter fixture, set `TEST_WEBGPU_EXPECT_DISABLED=1` instead; this requires zero devices and an explanatory warning. These environment variables control test expectations, not adapter capabilities.

For inference validation, use the same model and workload on native and browser builds:

```sh
cmake --build build --target llama-bench test-backend-ops
GGML_WEBGPU_AUTOLOAD=1 build/bin/test-backend-ops test -b WebGPU
GGML_WEBGPU_AUTOLOAD=1 build/bin/llama-bench -v -m /absolute/path/to/model.gguf --load-mode none --device WebGPU -ngl 999 -fa on -t 1 -p 128 -n 16 -r 3
```

Check that the operator test actually exercises WebGPU and that the benchmark offloads layers to it. On hybrid GPU systems, also record the adapter identity without external ICD pinning to verify the high-performance preference. Compare throughput only with matching model, quantization, flash-attention settings, and prompt and generation lengths.

## WASI

Requires [wasi-sdk](https://github.com/WebAssembly/wasi-sdk) 34+ with `WASI_SDK_PATH` set. Only the libraries build (`llama-common` does not support WASI yet), so link your program against them:

```bash
FLAGS="-msimd128 -D_WASI_EMULATED_SIGNAL -fwasm-exceptions -mllvm -wasm-use-legacy-eh=false"
cmake -B build-wasi -DCMAKE_TOOLCHAIN_FILE=$WASI_SDK_PATH/share/cmake/wasi-sdk-p2.cmake \
    -DCMAKE_C_FLAGS="$FLAGS" -DCMAKE_CXX_FLAGS="$FLAGS" -DCMAKE_HAVE_LIBC_PTHREAD=1 \
    -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_COMMON=OFF
cmake --build build-wasi --target llama

$WASI_SDK_PATH/bin/clang++ --target=wasm32-wasip3 -O3 $FLAGS -I include -I ggml/include examples/simple/simple.cpp \
    build-wasi/src/libllama.a build-wasi/ggml/src/libggml*.a -lunwind -ldl -Wl,-z,stack-size=8388608 -o llama-simple.wasm
wasmtime run -W exceptions=y --dir models llama-simple.wasm -m models/model.gguf "Hello"
```

### wasi:webgpu

The WebGPU backend can target [wasi:webgpu](https://github.com/WebAssembly/wasi-webgpu) via [wasi-webgpu-headers](https://github.com/wasi-gfx/wasi-webgpu-headers) (with its submodule) and Dawn's `dawn-headers` release. Point `Dawn_DIR` at a directory containing this `DawnConfig.cmake` next to both:

```cmake
set(_wasi_webgpu "${CMAKE_CURRENT_LIST_DIR}/wasi-webgpu-headers")
add_library(dawn::webgpu_dawn INTERFACE IMPORTED)
set_target_properties(dawn::webgpu_dawn PROPERTIES
    INTERFACE_SOURCES "${_wasi_webgpu}/webgpu.c;${_wasi_webgpu}/async_futures.c;${_wasi_webgpu}/imports.c;${_wasi_webgpu}/imports_component_type.o"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/dawn-headers/include/webgpu_upstream;${_wasi_webgpu}")
```

Then build as above, but with `wasi-sdk-p3.cmake` / `--target=wasm32-wasip3`, `-DGGML_WEBGPU=ON -DDawn_DIR=...` at configure, and `build-wasi/ggml/src/ggml-webgpu/libggml-webgpu.a` added at link. See `.github/workflows/build-wasi.yml` for a more complete example.

## IBM Z & LinuxONE

To read documentation for how to build on IBM Z & LinuxONE, [click here](./build-s390x.md)

## OpenVINO

[OpenVINO](https://docs.openvino.ai/) is an open-source toolkit for optimizing and deploying high-performance AI inference, specifically designed for Intel hardware (CPUs, GPUs, and NPUs).

For build instructions and usage examples, refer to [OPENVINO.md](backend/OPENVINO.md).

### Hexagon

Check [README.md](./backend/snapdragon/README.md) for target specific build and run info.

---
## Notes about GPU-accelerated backends

The GPU may still be used to accelerate some parts of the computation even when using the `-ngl 0` option. You can fully disable GPU acceleration by using `--device none`.

In most cases, it is possible to build and use multiple backends at the same time. For example, you can build llama.cpp with both CUDA and Vulkan support by using the `-DGGML_CUDA=ON -DGGML_VULKAN=ON` options with CMake. At runtime, you can specify which backend devices to use with the `--device` option. To see a list of available devices, use the `--list-devices` option.

### Dynamic backend loading

Backends can be built as dynamic libraries that can be loaded dynamically at runtime. This allows you to use the same llama.cpp binary on different machines with different GPUs. To enable this feature, use the `GGML_BACKEND_DL` option when building.

#### QVAC shared-core linkage

With `GGML_BACKEND_DL=ON`, backends and their consumers link the shared ggml
core. The `qvac-ggml-*-1` library names and `QVAC_GGML_*_ABI_1` symbol nodes
identify the first shared-core linkage generation. They do not promise ABI
compatibility between Fabric releases.

The default `GGML_MAX_NAME` is 160, including the terminating null byte, to
retain diffusion tensor names. This changes `ggml_tensor` layout from the
previous 128-byte name field. Rebuild the runtime, backend modules and all
consuming addons together; compiling only diffusion with a larger value is
not compatible with an existing runtime. RPC protocol 123 carries this layout;
RPC clients and servers must be upgraded together.

A process must use one Fabric release. Fabric, its core libraries, backend
modules and consuming addons must be built and released in lockstep with
matching build configurations. Mixing releases is unsupported; the library
names and symbol nodes do not enforce this restriction.

Upstream ggml changes, including changes to structures or backend interfaces,
require rebuilding the dependent components together. They do not by themselves
require a generation bump under this lockstep contract.

Change the generation when replacing the shared-core linkage contract, such as
moving the exported C++ runtime to another provider or restructuring the shared
libraries so consumers need a different import contract. Update library names,
symbol nodes, pkg-config files, package metadata and consumer imports together.

Supporting independently updated consumers or multiple Fabric releases in one
process would require a separate compatibility and loading design.
