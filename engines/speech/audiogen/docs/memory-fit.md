# audiogen engine: memory-fit preflight

Part of the [audiogen engine documentation](../README.md).

Both engines can project whether a model and a generation workload fit the
memory available right now, before any weight is read.

| Engine | Library entry point | Command line |
|---|---|---|
| ACE-Step | `tts_cpp::acestep::fit_params` in `audiogen-cpp/acestep/fit.h` | [`acestep-fit-params`](cli.md#acestep-fit-params) |
| MiniMax-Music3 | `tts_cpp::minimax::fit_params` in `audiogen-cpp/minimax/fit.h` | none |

## ACE-Step

```cpp
#include <audiogen-cpp/acestep/fit.h>

tts_cpp::acestep::FitOptions options;
options.models_dir = "models/acestep";
options.n_gpu_layers = 99;
options.duration_seconds = 60.0f;
options.with_source_audio = true; // include VAE encoding for source/reference audio

const auto fit = tts_cpp::acestep::fit_params(options);
```

`FitOptions` combines model paths, placement, and workload settings. Use the
same paths, `backend`, `lm_backend`, and residency policy as the intended engine.
`text_tokens` and `lyric_tokens` budget prompt lengths; `lm_cfg_scale` and
`guidance_scale` should match the request. `with_source_audio` includes the
windowed VAE encoder phase needed for cover, lego, repaint, or timbre reference.

By default, the projection follows `ACESTEP_KEEP_STAGES`: lazy loading prices
the largest phase in each memory pool, including the text/condition encoder
overlap. Set `keep_stages = 1` to project retained stages, or `0` for lazy
loading. `margin_bytes` defaults to 256 MiB. `FitStatus::Success` means the
workload fits, `Failure` is a valid does-not-fit result, and `Error` means no
projection could be made. Inspect `fits`, `reason`, and `report` before loading.
Device naming and shared-memory semantics follow the
[repository contract](../../README.md#memory-fit-results).

### Core ML VAE decoder

`FitOptions::coreml` mirrors `EngineOptions::coreml`, and `FitResult::coreml`
reports the decoder's route (`prebuilt`, `generate` or `none`), decided from
the options, the `ACESTEP_COREML_*` environment, the OS, the build, the
template match and the presence of a prebuilt sidecar, never from the cache:
a projection is the same before and after the first generation, with or
without warm hints (`test-acestep-vae-fit-stable`).

A **generated** decoder adds the template's Core ML envelope to host memory
(`coreml.bytes`; `coreml.validated` when it was measured for the resolved
compute units), and `fits` is the Core ML-inclusive verdict; the ggml VAE
stays charged too, since it decodes until the sidecar is ready. The envelope
has two parts with their own residency:

- the **transient** (generation and on-device compile, or the load and
  warm-up, whichever is larger) is charged in every phase, because a load
  started in the VAE phase can finish during the next phase or the next
  `generate()`;
- the **resident** decoder (weights, input and output buffers, prediction
  workspace) only in the VAE decode phase, which is the only phase that holds
  it in low-memory mode. With `keep_stages` it is charged in every phase. A
  construction load (`coreml.prewarm = all`) is released as soon as its group
  has finished in low-memory mode, whether or not `create()` waits for it; the
  transient covers it while it completes.

The template's constants (`coreml-templates/acestep-vae-t64/template.json`,
`memory`) are 1.25 times the largest value measured by the overlapped memory
schedule (`test-acestep-vae-coreml --memory-schedule`, early and late
completion) on every host in `validated_for` (an M2 on macOS 27.2.1 and the
CI runners' M4 Max on macOS 26.7.2), rounded up to 8 MiB, so the envelope adds
no margin of its own.
The largest generation and compile came from the M4 Max: 525.8 MiB over the
footprint just before it began, in a process whose footprint started at
403 MiB (most M4 Max runs started near 710 MiB and stayed near 240 MiB; the
M2's largest was 242.6 MiB). The M2 gave the largest steady state while
loaded, 854.1 MiB over the footprint just before the load, and, after a late
run's eviction, 1097.4 MiB over the warmed ggml-only baseline (preparation
leftovers included, since that is what the transient covers outside the VAE
decode phase; the load and warm-up alone peaked at 854.4 MiB over the
footprint just before the load). The M4 Max stayed below those (load 603.4
and steady 563.8 MiB; at most 802.3 MiB over the baseline after an
eviction). The charges are a transient of 1376 MiB (the load; the generation
charge is 664 MiB) and a resident decoder of 1072 MiB, 2448 MiB together,
while a whole run peaked at 1130.3 MiB (M4 Max) over the ggml baseline: the
load's plateau is the resident decoder's memory, which the envelope's
resident + transient form counts twice. A cold Neural Engine compile is
admitted only while 1472 MiB are free (`ane_compile_reserve_bytes`, 1.25
times `ANECompilerService`'s largest absolute size while a load ran,
1172.0 MiB on the M4 Max, rounded up to 8 MiB. 86 of its runs found the
service clean; the others held 35-582 MiB of other jobs' compiles before the
load, and growth over a service that already holds memory understates a cold
compile, so the absolute size bounds it. On the M2 it never exceeded 466.6 MiB).

With `coreml.memory_budget_bytes`, a budget that only the ggml projection
fits resolves `use = off` instead (memory-degrade): `coreml.disabled_reason`
is `memory`, the verdict is the ggml one, and an `Engine` created with the
same budget and `coreml.memory_degrade = true` decodes on ggml. The budget
caps both verdicts (`coreml.ggml_only_fits` and `coreml.fits`) before either
is decided, so a budget neither projection fits does not fit and does not
degrade. Without a generated route `coreml.ggml_only_fits` is today's
verdict. With a prebuilt sidecar, fit returns `Error` with reason
`coreml-memory-estimate-unavailable`: its memory is not priced yet.
`ANECompilerService`'s memory for a cold Neural Engine compile is not part of
the projection: it is a separate system process, and the runtime admits a cold
load only while enough memory is free (`ane_compile_reserve_bytes`).

The [CLI reference](cli.md#acestep-fit-params) documents equivalent flags,
JSON output, and exit codes.

## MiniMax-Music3

```cpp
#include <audiogen-cpp/minimax/fit.h>

tts_cpp::minimax::EngineOptions options;
options.model_dir = "/path/to/minimax-music3";
options.device    = "gpu";

tts_cpp::minimax::FitWorkload workload;
workload.max_frames    = 3000;  // 120 s at 25 frames per second
workload.prompt_tokens = 900;   // tokenized caption, lyrics and prompt template

const tts_cpp::minimax::FitResult fit = tts_cpp::minimax::fit_params(options, workload);
```

`EngineOptions` is the struct `Engine::create` takes, with the same model
resolution (`model_dir` or both `lm_model_path` and `synth_model_path`), the
same `device` semantics (`cpu`, `gpu` or `auto`; empty defers to
`MM3_DEVICE`, then `cpu`) and the same `backends_dir`. `device = "gpu"` without
a usable GPU is an error, as it is for a load.

When `coreml_conditioner_path`, `coreml_profile_dir`, or
`coreml_compute_units` is set, the preflight returns `Error` with
reason `coreml-memory-estimate-unavailable`. It cannot project Core ML's
resident model and prediction allocations, so it does not report the native
estimate as a Core ML fit verdict. This does not prevent `Engine::create` or
`generate` from using the explicitly configured Core ML route.

| `FitWorkload` field | Default | Meaning |
|---|---|---|
| `max_frames` | 300 (12 s) | `GenerateParams::max_frames`; capped at the checkpoint's `mm3.max_audio_frames` exactly as `generate()` caps it |
| `prompt_tokens` | 1024 | Tokenized prompt length; above `mm3.max_prompt_tokens`, or when the prompt and the frames exceed `qwen3.context_length`, the result is `workload-too-large` |
| `margin_bytes` | 256 MiB | Free memory that must remain for the projection to count as fitting |

The fitter opens both GGUFs metadata-only, so a weightless copy of the pair
gives the same answer as the full files. It wires every tensor through the
engine's own loaders, builds the runtime's LM, depth, condition, DiT and
vocoder graphs at the workload's shapes, and prices each one through the same
ggml scheduler layout the engine allocates it with, so weight, KV-cache and
compute buffers come out as a real load allocates them, including the host
buffer in which a GPU scheduler stages graph inputs. Nothing is allocated on a
device and no graph runs.

The projection follows the engine's residency. The weights stay resident from
`Engine::create`, and the depth, condition, DiT and vocoder graphs stay
allocated from the first `generate()` until the engine is destroyed. The LM's
KV cache and graphs are freed after the autoregressive stage and rebuilt by the
next call, so from the second call on they sit beside everything else. That
steady state is the device peak. Host memory is the largest of the stage
phases: the autoregressive stage with its per-frame hidden states, the flow
windows, the vocoder preparation, the stitched waveform, and the final
interleaved PCM. On the CPU and on devices that share system memory, both
requirements are charged against the same free memory.

`FitResult` has the ACE-Step shape. Its `stages` rows are `lm`, `depth`,
`cond`, `dit` and `vocoder`: `weights_bytes` includes the derived buffers a
stage keeps beside its weights, `state_bytes` is a KV cache, `compute_bytes`
is the device side of the stage's graph buffers, and `host_bytes` is what the
stage holds in system memory. `status` is `Success` (`fits`), `Failure`
(`does-not-fit`, a valid answer) or `Error` with one of `invalid-arguments`,
`model-unreadable`, `workload-too-large`, `no-backend-device` or
`measurement-failed` or `coreml-memory-estimate-unavailable`; `report` carries
a readable summary or the error.

The tokenizer tables, ggml's per-graph CPU work buffers and the scheduler's own
bookkeeping are not projected; the margin covers them.
