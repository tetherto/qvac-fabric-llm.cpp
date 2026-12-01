# audiogen-cpp

Native [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) and MiniMax-Music3 text-to-music in pure C++ on [ggml](https://github.com/tetherto/qvac-fabric-llm.cpp/tree/master/ggml): caption and lyrics in, stereo audio out, no Python or PyTorch at inference time.

| Property | Value |
|---|---|
| CMake project | `audiogen-cpp` v0.1.0 |
| Public API | `tts_cpp::acestep::Engine`, `tts_cpp::minimax::Engine`; [memory-fit preflights](docs/memory-fit.md) `tts_cpp::acestep::fit_params`, `tts_cpp::minimax::fit_params` |
| Output | interleaved stereo PCM, model-defined sample rate, `pcm[t * 2 + ch]` |
| Backends | CPU, Vulkan (including Android Mali iGPUs), Metal, OpenCL (validated on Adreno 700+), CUDA, Hexagon NPU on explicit request (`backend = "hexagon"`, every ACE-Step stage including the LM, validated on Snapdragon 8 Elite); WebGPU (Dawn) is selectable with `backend = "webgpu"` but unmeasured, so the LM and detokenizer stay on the CPU there; [AMD XDNA DiT](docs/backends.md#amd-xdna-npu) on explicit request with the remaining stages on CPU; optional Core ML VAE-decoder sidecar on Apple (`AUDIOGEN_COREML`) |
| ggml | requires the fabric ggml (`qvac-fabric` port) for the custom `ggml_snake` and `ggml_col2im_1d` ops |
| Consumed by | the `@qvac/audiogen-ggml` addon in [QVAC](https://github.com/tetherto/qvac) |

Automatic GPU selection accepts only devices supporting the required F32
matrix multiplication. An unusable virtual Metal device therefore leaves the
engine on another compatible GPU or CPU; explicit device requests keep their
existing behavior. See [backend selection](docs/backends.md#backends).

## Supported models

| Model | Task | Output | Quantization | Backends |
|---|---|---|---|---|
| ACE-Step v15 turbo / sft / base | text-to-music, source-conditioned covers, editing, LRC timestamps; base-only lego stems | 48 kHz stereo | `f32`, `f16`, `bf16`, `q8_0`; turbo also `q4_k_m` | CPU, Vulkan, Metal, OpenCL (Adreno 700+), CUDA, Hexagon (turbo `q8_0` DiT; K-quant GGUFs are refused at load); AMD XDNA (turbo BF16 DiT, remaining stages on CPU); optional Core ML VAE-decoder sidecar |
| MiniMax-Music3 | text-to-music | 44.1 kHz stereo | `f16`, `q8_0`; LM, DiT and depth decoder also `q4_k_m` | desktop CPU + GPU (CUDA, Vulkan, Metal); optional conditioner or full-network Core ML on Apple |

Apple builds can optionally use a Core ML sidecar for the ACE-Step VAE decoder,
either exported next to the VAE GGUF or, with `EngineOptions::coreml.cache_dir`
set on macOS 15 or later, generated from the VAE GGUF itself into that cache.
It loads in the background (the decode runs on ggml until it is ready) and is
released with the other stages in low-memory mode while its warm hint keeps the
next reload fast. Generation, options, low-memory behaviour, export, placement
and fallback contracts are in
[docs/backends.md](docs/backends.md#core-ml-vae-decoder-sidecar).
Process exit with Core ML: a process that exits while a sidecar is still compiling or loading in the
background waits for that load (by default at most 15 s on macOS, 2 s on iOS) when its main thread is armed.
The main thread is armed automatically when it makes the engine; a host that makes engines on another thread
(as the qvac addons do) calls `coreml_arm_exit_guard()` on its main thread, or the terminal
`coreml_shutdown_for_exit()` right before the process exits (`audiogen-cpp/coreml_exit.h`). See
[the runtime's README](../coreml/README.md#process-exit).
MiniMax-Music3 can explicitly use a [Core ML conditioner projection](docs/backends.md#minimax-core-ml-conditioner)
with its remaining stages on the configured native backend. MiniMax is unavailable on mobile.

The public MiniMax engine also supports the [full Core ML route](docs/minimax-coreml-validation.md)
with `AUDIOGEN_MINIMAX_COREML=ON`, `EngineOptions::coreml_profile_dir`, and
`EngineOptions::coreml_compute_units`. Both fields are required together.
The runtime retains its compiled LM, depth, conditioner, DiT, and vocoder
programs between generations, using the selected Apple device policy on
macOS 15+. The separate flag leaves ACE-Step's sidecar behavior unchanged.
The guide records device-dependent timings and pending CPU/ANE numerical parity.

## Performance

Dated ACE-Step and MiniMax campaigns, including CUDA/Vulkan/Metal and
Snapdragon measurements, live in [docs/performance.md](docs/performance.md).
For reproducible comparisons with upstream `acestep.cpp`, use the
[comparison harness](benchmarks/comparison/README.md).

The [music alignment guide](../scripts/benchmarks/music-alignment.md)
documents opt-in CLAP diagnostics, artifacts, benchmark timing boundaries,
and MiniMax model preparation and transfer. Diagnostics do not gate quality.

## Documentation

Cross-platform CI selects affected engines and caches Windows compiler outputs;
see the [CI guide](../docs/CI.md).

Model-free tests run as separate math, tokenizer, backend, loading,
quantization, audio, and generation-policy suites. The macOS CI lane also
requires real ACE-Step and MiniMax generation with pinned fixtures, including
MiniMax Q4 and explicit GPU execution. See [tests and parity](docs/testing.md)
for dependencies, fixture caching, and local commands.

| Topic | Where |
|---|---|
| Pipeline, model stages, model setup | [docs/pipeline.md](docs/pipeline.md) |
| Backends, environment overrides, Core ML VAE sidecar | [docs/backends.md](docs/backends.md) |
| Build and C++ usage | [docs/build.md](docs/build.md) |
| Audio editing (repaint, FlowEdit) | [docs/editing.md](docs/editing.md) |
| Command-line tools | [docs/cli.md](docs/cli.md) |
| Memory-fit preflight | [docs/memory-fit.md](docs/memory-fit.md) |
| Tests and parity | [docs/testing.md](docs/testing.md) |
| Performance campaigns and timing methods | [docs/performance.md](docs/performance.md) |
| Engine comparison harness | [benchmarks/comparison/README.md](benchmarks/comparison/README.md) |
| Experimental MiniMax full Core ML replay | [docs/minimax-coreml-validation.md](docs/minimax-coreml-validation.md) |

## License

`audiogen-cpp` is MIT licensed; see [LICENSE](LICENSE). Model weights and upstream model code carry their own terms, listed in [NOTICE](NOTICE).
