# audiogen engine: backends

Part of the [audiogen engine documentation](../README.md).

## Backends

`n_gpu_layers > 0` (`--gpu` on the CLI) selects a GPU backend through the ggml
registry. Selection tries Adreno 700+ OpenCL first; validated
Vulkan/Metal/CUDA discrete devices, then validated integrated devices; and
finally other discrete, then integrated GPU backends. Integrated-device
support is required because Vulkan reports Android UMA adapters such as
Pixel's Mali-G715 as `IGPU`. Each automatic candidate must initialise and
report support for the engine's F32 matrix projection. Unsupported devices,
including virtual Metal adapters without SIMD-group reduction, are released
and selection continues to another GPU or CPU. The same resolver is used by
generation and memory-fit projection.

`EngineOptions::backend` (`--backend` on the CLIs) replaces that walk with an
explicit device: `cpu`, `opencl`, `webgpu`, `xdna`, `hexagon` (the Snapdragon HTP0
NPU), or an exact ggml device name. An explicit request has no fallback, so `create()`
throws when the device is missing. The Hexagon NPU is never picked by the
automatic walk; see [Hexagon NPU](#hexagon-npu).
`EngineOptions::lm_backend` (`--lm-backend`) moves only the LM to another
device with the same names.

| Stage | Placement when a GPU is selected |
|---|---|
| DiT, VAE | GPU (or the Hexagon NPU on request) |
| Text encoder, condition encoder | GPU, unless `ACESTEP_ENCODERS_CPU` is present |
| LM | GPU on Vulkan (every device except Mali), Metal, OpenCL and CUDA, the NPU on Hexagon; CPU on Mali Vulkan devices and every unmeasured backend (WebGPU included) |
| FSQ detokenizer | GPU on Vulkan, Metal, OpenCL, and CUDA, the NPU on Hexagon; CPU on every unmeasured backend (WebGPU included) |

The LM and detokenizer use the backend allowlists in the table above. Mali
Vulkan devices keep the LM on CPU because testing showed code collapse and
early termination. HIP/MUSA register as `ROCm`/`MUSA` and remain outside the
allowlists until measured.

CUDA requires the fabric ggml's (`qvac-fabric` port) `snake` / `col2im_1d` VAE kernels and
`GGML_PREC_F32` matmul support. Hexagon requires the matching HTP activation
quantizer described [below](#hexagon-npu). Recorded comparisons and the
F32-dequantized reference protocol are in
[performance.md](performance.md#ace-step-backend-validation).

On a GPU that supports F32 flash attention, Phase 2 also decodes the conditional and unconditional CFG paths in one batched graph. This matches the reference `acestep.cpp` LM path: the same prompt, model, sampler settings, and seed produce the same semantic-code sequence. Unsupported backends keep the separate F32 manual-attention path.

`lm-smoke --gpu --quantized-batch-cfg-regression --model <Q4-or-Q8-LM.gguf>` (or `--backend hexagon` in place of `--gpu`) compares the compact batched head against two full-vocabulary decode streams. It requires quantized tied embeddings and fails if either stream changes argmax or drops below `0.99999` logit cosine.

The policy itself lives in [`src/acestep/stage_placement.h`](../src/acestep/stage_placement.h), separate from the engine, so it is unit tested without a GPU.

### Environment overrides

Applied after the allowlist. The LM, detokenizer, and encoder overrides use
presence semantics: even a value of `0` activates them, and CPU wins when both
CPU and GPU are present for one stage. `ACESTEP_VAE_GPU` checks its first
character: `1` selects GPU and every other present value selects CPU.

| Variable | Effect |
|---|---|
| `ACESTEP_LM_GPU` / `ACESTEP_LM_CPU` | presence forces the LM onto the GPU or CPU |
| `ACESTEP_DETOK_GPU` / `ACESTEP_DETOK_CPU` | presence forces the detokenizer onto the GPU or CPU |
| `ACESTEP_ENCODERS_CPU` | presence moves the encoders to the CPU to trim wired memory |
| `ACESTEP_VAE_GPU` | a value beginning with `1` forces GPU; any other present value forces CPU |
| `ACESTEP_KEEP_STAGES` | values beginning with `1`, `t`, `T`, `y`, or `Y` eagerly load and keep every stage resident |
| `ACESTEP_LM_DUMP_LAYERS` | write the LM's per-layer prefill hidden states to this file path |
| `ACESTEP_LM_DUMP_TOKENS` | write the Phase-2 prompt token IDs as CSV |
| `ACESTEP_LM_DUMP_LOGITS` | write the conditional Phase-2 prefill logits as raw F32 |
| `ACESTEP_VAE_PROFILE` | print the VAE per-op-type time inventory |
| `ACESTEP_VAE_WIN_CORE` | diagnostic-only positive integer that pins the decode window core; not a supported tuning API |

Use `ACESTEP_LM_GPU` or `ACESTEP_DETOK_GPU` to take the measurement that would widen the allowlist for a new backend, without a rebuild.

### Parity debug hooks

`ACESTEP_PARITY_DEBUG` is a compile-time macro, not an environment variable, and there is no CMake option for it: configure with `-DCMAKE_CXX_FLAGS=-DACESTEP_PARITY_DEBUG`. The hooks below are `#ifdef`-ed out of `generate()` without it, so setting them on a default build does nothing.

| Variable | Effect |
|---|---|
| `ACESTEP_DUMP_DIR` | log the tokenizer shapes and write `our_dit_output.bin`, `our_noise.bin`, `our_context.bin`, `our_enc_hidden.bin` here for tensor-level comparison against acestep.cpp |
| `ACESTEP_INJECT_NOISE`, `ACESTEP_INJECT_ENC`, `ACESTEP_INJECT_CONTEXT` | replace the noise, encoder hidden states, or DiT context with an acestep.cpp `--dump` tensor to isolate a diverging stage |

Dumps use a flat `[ndim, d0, d1]` int32 header followed by the `f32` payload, the same format the injection hooks read.

### Memory

By default no stage stays resident after `create()`: `generate()` loads each stage immediately before its step and frees it right after, so only one stage is resident for the LM, detokenizer, DiT, and VAE steps rather than all six at once, which is what keeps a non-entitled iOS app inside its memory budget. The one overlap is the condition encoder: it supplies the silence frame that pads the DiT context before the text encoder runs and its own forward comes after text encoding, so it is loaded first and the two encoders are co-resident until the text encoder is freed. That pair is the only two-stage overlap, not necessarily the largest memory footprint. A truthy `ACESTEP_KEEP_STAGES` opts out, eagerly loads every stage in `Engine::create()`, and keeps them resident. With stages kept resident, the LM and DiT also retain their reusable forward graphs and activation pools between generations (they are freed with the model in the default per-stage mode), trading additional steady-state memory for repeat-generation speed.

Long VAE decodes are split into overlapping windows. The engine probes the
active backend's maximum allocation size against the real decode graph and
shrinks the core window when needed; short inputs remain a single graph.
`ACESTEP_VAE_WIN_CORE` can pin the core only for diagnostics. VAE encode also uses
overlapping windows on long inputs, trimming their context before stitching
the latent cores. Each encode graph is bounded to one window.

## AMD XDNA NPU

`EngineOptions::backend = "xdna"` or `"XDNA0"` (`--backend xdna` on
`music-cli`) selects Fabric LLM's native GGML XDNA backend for the DiT.
The graph cache retains a scheduler for XDNA operations and CPU fallback;
lyric cross-attention probes use the same scheduling policy. Text and condition
encoders, the LM, FSQ detokenizer and VAE use CPU placement. Existing explicit
stage overrides still apply. Automatic GPU selection never picks XDNA, and
an unavailable explicit XDNA request fails instead of selecting another device.

Build against a GGML installation with XDNA and the speech operations, plus
matching XRT, amdxdna and kernel artifacts. Follow the
[shared XDNA runtime setup](../../parakeet/docs/backends.md#amd-xdna-npu), then
build AudioGen with `CMAKE_PREFIX_PATH` pointing to that GGML installation as
in the [build guide](build.md). There is no ONNX conversion or ONNX Runtime
in this path. The published `qvac-fabric` port carries XDNA as a feature since
11739.0.0#1; ordinary package CI validates regression compatibility separately
from native NPU hardware execution.

Use the existing stage GGUFs, selecting a BF16 turbo DiT for the validated
NPU matmuls. Quantized weights can take XDNA's host path and are not covered by
the reported speedup. The other stage models can keep their existing precision.

```sh
export GGML_XDNA_KERNEL_DIR=/path/to/matching-kernel-artifacts
./build/audiogen/music-cli --models /path/to/acestep-models --backend xdna \
  --caption "Warm piano with a steady acoustic rhythm" --dur 5 --seed 42 \
  --out music.wav
./build/audiogen/test-acestep-xdna-generation /path/to/acestep-models
```

The hardware test exercises public Engine generation, CPU stage placement,
seeded repeated calls, engine recreation, exact-device selection and lyric
alignment. Without an XDNA device it reports a skipped hardware test. It prints
CPU/XDNA numerical differences rather than asserting bitwise equality between
backends.

A Strix Halo Ryzen AI MAX+ 395 validation used the full 24-layer turbo BF16
DiT, eight diffusion steps, shift 3 and Haar DCW. With the same captured
conditioning for 5.2 seconds of stereo audio, the warm median was 5.91 seconds
with XDNA DiT and CPU VAE versus 7.37 seconds on CPU (one warmup, three runs,
four CPU threads and four XDNA host threads). This excludes prompt encoding,
LM generation and model loading. The first XDNA generation took 20.13 seconds.
Peak process RSS was 7.37 GB versus 4.18 GB on CPU, including backend packing.
CPU/XDNA PCM cosine was 0.99873 and relative L2 error was 5.11%; this is a
numerical comparison, not proof of perceptual equivalence. Driver tracing
confirmed real NPU command submission. Validation used
[Fabric LLM GGML e4df67a](https://github.com/tetherto/qvac-fabric-llm.cpp/commit/e4df67a89e430d2918f7b16ac85b044fffa4588d).

## Hexagon NPU

`backend = "hexagon"` runs every stage on the HTP0 session of the
fabric ggml Hexagon backend: the DiT, the VAE, both encoders, the FSQ
detokenizer and the LM. `lm_backend = "cpu"` or `"opencl"` moves only the LM
off the NPU. Requirements:

- A fabric ggml built with `GGML_HEXAGON=ON`, with the `libggml-htp-v*.so` DSP
  skeletons staged next to the host backends. `backends_dir` is prepended to
  FastRPC's `DSP_LIBRARY_PATH` before the HTP session opens.
- A fabric ggml whose HTP `q8_0` activation quantizer matches the CPU's
  (an F32 scale per 32 activations). Older skeletons scale 128 activations at
  a time in F16: the LM's prompt logits then land 6x further from the F32
  reference than CPU Q8_0, its greedy decode leaves the reference at the first
  audio code, and activations past 65504 turn into NaN.
- The `q8_0` DiT (`ditVariant: 'turbo-q8'`). The HTP matmuls cover
  `q4_0`/`q8_0`/`mxfp4` and float weights, not the K-quants of the default
  `turbo-q4` (`Q4_K_M`) DiT. A GGUF with a tensor outside `f32`, `f16`,
  `bf16`, `q4_0`, `q4_1`, `q8_0`, `iq4_nl` and `mxfp4` is refused with an
  error naming the file, the tensor, its type and that list.
  `Engine::create` checks the DiT GGUF, so the default lazy-loading engine
  refuses it before generating anything (`[acestep-engine]
  acestep-v15-turbo-Q4_K_M.gguf: decoder.condition_embedder.weight is q4_K;
  ...`), and every stage loader checks its own GGUF before uploading
  anything, which covers the text-encoder, LM and VAE GGUFs when their stage
  loads. `acestep-fit-params` reports the same diagnostic as its error
  verdict (`measurement-failed`, exit code 2). The stages compute
  their graphs directly on the backend, so without that check the K-quant
  matmul reached the DSP and the process aborted on `HTP0 aborting on DSP
  failure`. `bf16` passes because the text encoder gathers its token table
  from a `bf16` tensor; the loaders widen the `bf16` matmul weights they
  know about to `f32`, so the check does not cover a full-`bf16` DiT.

Stage weights are uploaded into the session's repack buffer type instead of
being mapped from the GGUF (HTP computes only on its own buffers), so a stage
load includes a one-time repack. The LM's tied embedding is both a
`GET_ROWS` table and a 217,204-row head; HTP cannot gather rows from its
repacked weights and refuses a `MUL_MAT` past 32,768 rows. On such a backend
the LM looks the embeddings up on the host from the mapped GGUF and projects
the head in row chunks, cut where the Phase-1 prefix head and the Phase-2
compact head begin and end, so neither phase copies the table.

Parity on a Galaxy S25 (Snapdragon 8 Elite, Hexagon v79), cosine against the
CPU backend with each stage fed identical inputs, OpenCL on the same phone
for reference:

| Stage | Hexagon | OpenCL (Adreno 830) |
|---|--:|--:|
| FSQ detokenizer | 0.99999 | 0.99991 |
| text encoder | 0.99941 | 0.99913 |
| condition encoder | 0.99947 | 0.99924 |
| DiT, 8 turbo steps | 0.989 | 0.958 |
| VAE decode, 7.2 s | 0.999992 | 0.999992 |

The DiT row compounds eight flow-matching steps, so it is where every
backend drifts furthest from the CPU; complete renders therefore differ from
the CPU waveform on OpenCL and Hexagon alike, and the per-stage rows isolate
each backend's own error.

The `q8_0` LM on HTP0 is as close to the F32-dequantized reference as CPU
`q8_0`. Over a 69-token Phase-2 prompt and 48 greedy steps it keeps the
reference's greedy trajectory, as the CPU does, with a mean audio-code logit
KL of 1.05e-2 (CPU 1.10e-2, OpenCL 2.6e-6). `--quantized-batch-cfg-regression`
passes with identical logits.

Generation timings for the same placements are in
[performance.md](performance.md#ace-step-15-on-snapdragon-8-elite-2026-10).

## MiniMax Core ML conditioner

On Apple Silicon with macOS 13 or later, build with `AUDIOGEN_COREML=ON`
and export the projection from the same F16 synth GGUF used by the engine:

```bash
python audiogen/scripts/export-minimax-conditioner-coreml.py \
  --synth models/minimax/mm3-synth-f16.gguf \
  --out models/minimax/conditioner.mlpackage --frames 150 \
  --compile-dir models/minimax
```

Export requires PyTorch, NumPy, `gguf` and `coremltools`; inference requires
only the native library and Apple frameworks. Request the compiled model in
the C++ API:

```cpp
tts_cpp::minimax::EngineOptions options;
options.model_dir = "models/minimax";
options.device = "gpu";
options.coreml_conditioner_path = "models/minimax/conditioner.mlmodelc";
auto engine = tts_cpp::minimax::Engine::create(options);
```

Only the condition encoder's original three-tap convolution moves to Core ML
with `CPUAndNeuralEngine`. The original layer mix and nearest resampling run
on the CPU. LM, Depth, DiT and vocoder retain their native backend, including
Metal on Apple. This is a hybrid route, not a complete ANE implementation.
The Core ML model and IO buffers remain loaded between `generate()` calls;
its convolution weights are omitted from the native synth allocation.

`--frames` controls the exported window size, not the maximum generation
length. C++ supplies both convolution halos at each window boundary and
stitches every projected frame before resampling. The final partial window
and requests longer than one window use the same learned convolution.

An empty `coreml_conditioner_path` preserves native generation. An explicit
path fails when the build lacks Core ML support, the model cannot load, or
its IO contract is incompatible; prediction errors fail generation. There
is no silent switch to the native projection. Core ML controls placement
within CPU + ANE; Instruments' Core AI / ANE intervals verify hardware use.
The [memory-fit preflight](memory-fit.md#minimax-music3) reports
`coreml-memory-estimate-unavailable` for this route.

## Core ML VAE decoder sidecar

`AUDIOGEN_COREML=ON` is Apple-only. It enables an optional Core ML sidecar for
the ACE-Step Oobleck VAE decoder — the stage that dominates generation time at
song lengths on Apple GPUs — running it predominantly on the Neural Engine.
Every other stage stays on ggml, and the decoder falls back to ggml on any
sidecar failure. The sidecar loads through the shared Core ML runtime
(`coreml`), from one of two places:

- **Prebuilt**, next to the VAE GGUF as `<basename-minus-quant>-decoder.mlmodelc`
  (`vae-BF16.gguf` resolves to `vae-decoder.mlmodelc`), exported with
  `scripts/export-vae-coreml.py` (below).
- **Generated** from the VAE GGUF itself, when no prebuilt sidecar sits next
  to it and `EngineOptions::coreml.cache_dir` (or `VaeOptions::coreml.cache_dir`,
  or `QVAC_COREML_CACHE_DIR`) names a cache directory, on macOS 15 or later.
  The library embeds the weight-free template `acestep-vae-t64`
  (`coreml-templates/acestep-vae-t64/`, made from the unchanged exporter at
  its 64-frame window): the first decode writes the fp16 `weight.bin` from the
  GGUF's decoder tensors, compiles the package on the device and publishes it
  in the cache (`AUDIOGEN_COREML_GENERATE`, on by default on macOS, compiles
  the generator in). Later engines, and later processes, find the artifact
  there: a decode adopts the cached artifact and its warm hint before it
  decides whether to wait, so a new process's first decode reloads warm and
  runs on Core ML. `music-cli` defaults the cache directory to
  `~/Library/Application Support/qvac-speech/coreml` on macOS when neither
  `--coreml-cache-dir` nor `QVAC_COREML_CACHE_DIR` is given. The generated weights match the exporter's within one fp16 ulp per
  element (the template's `real` gate on `vae-BF16.gguf`), and
  `test-vae-coreml-parity --cache-dir` holds the generated decoder to cosine
  0.999 against the ggml decode (measured 0.99999 on an M2).
- The generated decoder belongs to the VAE file the engine was created with
  (its size, modification time, inode and device). Every load of the ggml VAE
  (low-memory mode reloads it at each VAE phase) reads the metadata and the
  weights through one descriptor and compares that file with the decoder's:
  a VAE GGUF replaced in place under a live engine decodes on ggml from then
  on (`coreml_pending` false; strict fails the decode) instead of running the
  old decoder next to the new ggml weights.
- The ggml VAE reads its weights as BF16 (the converter keeps the VAE BF16),
  so a VAE GGUF with a tensor of any other type is refused at load with the
  tensor's name and type. The template accepts other source types only for
  its own generator gates.

Either way the sidecar loads in the background and nothing waits for it:

- `Engine::create` requests nothing. The decoder is requested by the first
  decode (`Vae::decode`), never by an encoding (source or reference audio,
  `understand()`), so a generation that never decodes starts no Core ML work.
- Each decode acquires the decoder once and runs entirely on what it got:
  Core ML windows, or the ggml decode when the decoder is not ready yet
  (`GenerateResult::coreml_pending`). It waits for a load only when this host
  loaded the sidecar quickly before (a warm hint under the cache directory)
  and the hinted load (1.5 x its recorded warm time, plus any hinted loads
  queued ahead) would finish before the ggml decode would. The ggml decode
  time is this host's own: once the engine has decoded a latent of at least
  64 frames on ggml it uses the fastest cost per latent frame it measured
  (ggml with Metal takes about 27.6 ms per frame on an M2 and 8 ms on an
  M4 Max); before that, a low estimate of 7 ms per frame. A clip whose ggml
  decode is shorter than that budget does not wait and decodes on ggml (in
  low-memory mode, every time). A latent shorter than the generated
  decoder's 64-frame window never requests it and is not pending (strict
  fails it).
- A wait that runs out while the decoder's own load is still running past
  1.5 x its warm time marks the warm hint stale for 24 hours, and a stale
  hint is never waited on. In low-memory mode, where every decode reloads
  the decoder, that would keep a whole day of generations on ggml. So the
  next load that is as fast as the recorded warm load (it runs in the
  background during the next generation's ggml decode) ends the cooldown:
  one slow reload costs one generation.
  `GenerateResult::vae_backend` reports `ggml`, `coreml-all`,
  `coreml-ane`, `coreml-gpu`, `coreml-cpu` or `mixed` (an edit plan whose
  decodes ran on different backends).
- **Low-memory mode** (the default; `ACESTEP_KEEP_STAGES` unset) releases the
  decoder at every VAE stage boundary like the ggml stages. The generated
  artifact and the warm hint stay, so the next `generate()` reloads the
  decoder in a fraction of a second and decodes on Core ML. The very first
  generation decodes on ggml while the sidecar is generated and compiled for
  the Neural Engine (tens of seconds, once per host and cache path); a load
  still running when the first generation releases the decoder finishes in the
  background, records its warm hint and releases its model. Core ML therefore
  starts with the second generation of the first process on a host, and with
  the first generation of every later process that uses the same cache
  directory (that decode waits for the warm reload). With
  `ACESTEP_KEEP_STAGES` the decoder stays loaded, and every decode after its
  load has finished runs on Core ML. A cancelled call (a progress callback
  returning `false`, or `Engine::cancel()`) ends its VAE phase the same way,
  and a cancel that arrives while a decode waits for the decoder returns
  without starting a ggml decode. A repaint that re-decodes and re-encodes
  its source releases the decoder before the encode.
- **A prebuilt sidecar needs a cache directory (or `coreml.wait = call`) in
  low-memory mode.** Before the shared runtime, a prebuilt sidecar loaded
  synchronously in `Vae::load`, so every decode used it. It now loads in the
  background like the generated one, and only a warm hint lets a decode wait
  for its reload; hints live under the cache directory (keyed by the
  sidecar's real path), so without one nothing ever waits. With the default
  `coreml.wait = none`, low-memory mode and no cache directory, each decode
  starts the reload, runs on ggml, and releases the loaded decoder at the
  stage boundary: such an engine may never decode on Core ML. Set
  `coreml.cache_dir` (or `QVAC_COREML_CACHE_DIR`; `music-cli` has a default)
  so the second generation waits for the warm reload, or `coreml.wait = call`
  to block every decode until the sidecar is loaded (the previous behaviour),
  or keep the stages loaded (`ACESTEP_KEEP_STAGES`).
- `coreml.prewarm = all` with `coreml.wait = construct` is install-time
  preparation: `create()` generates, loads and warms the decoder, then (in
  low-memory mode) releases it again. Without `coreml.wait = construct` the
  same happens in the background: in low-memory mode the decoder is released
  as soon as the construction group has finished, unless a decode has asked
  for it by then. That release runs on one process-wide thread that holds the
  engine's decoder stage only weakly, so destroying the engine never waits
  for it. `Engine::coreml_construction()` reports
  the group's success (with no usable route, including a build without
  `AUDIOGEN_COREML`, an empty successful group with `nothing_to_prepare` and
  the decoder under `skipped_route_none`); `Engine::coreml_status()` and
  `Engine::coreml_wait()` report and wait for the decoder.
- `Engine::coreml_prewarm(scope, wait)` issues the same kind of group on an
  existing engine: `all` prepares, loads and warms the decoder (in low-memory
  mode it is released again and the group still reports success), any other
  scope is an empty group. With `wait` it returns the group's result JSON
  once the group has finished (`cancel()` interrupts it); without, the
  snapshot at once. A `cancel()` that interrupts only a `coreml_wait()` or a
  waited `coreml_prewarm()` is consumed by it, so the next `generate()` runs;
  with nothing in flight, `cancel()` cancels the next `generate()` or
  `understand()`.
- `coreml.memory_budget_bytes` with `coreml.memory_degrade`: pass the budget
  the memory-fit preflight was assessed against and its decision
  (`FitResult::coreml.disabled_reason == "memory"`), and `create()` runs the
  route fit chose for that workload. With a budget and no decision, `create()`
  assesses fit itself with the default workload (60 s, no source audio).
- `coreml.use = require` (or `ACESTEP_COREML_STRICT`) makes a decoder that
  cannot serve a decode — none available, a failed generation or load, a
  failed prediction, a latent shorter than one window — fail the decode instead
  of falling back; `create()` throws when there is no usable route at all.

The memory-fit preflight charges a generated decoder ([memory-fit](memory-fit.md#ace-step)).

Export a prebuilt sidecar from the VAE GGUF:

```bash
python3.11 -m venv .venv-coreml
. .venv-coreml/bin/activate
python -m pip install -r parakeet/scripts/requirements-coreml.txt
python audiogen/scripts/export-vae-coreml.py \
  --gguf models/vae-BF16.gguf \
  --out models/vae-decoder.mlpackage --compile-dir models
```

The export is fixed-shape; the engine decodes in
fixed overlapped windows of exactly the exported latent length (the last
window end-aligned), keeping the same trimmed-core stitching as the ggml
chunked decode. A latent shorter than one window falls back to ggml.

The default 64-frame window is the Neural Engine sweet spot, not a memory
compromise: the ANE caps the decoder's output width near 131072 samples
(68 x 1920 still fits, 72 x 1920 splits ops onto the GPU), a 68-frame window
runs over 2x slower per frame than the 64-aligned one, and a window of 128 or
more fails ANE compilation outright, leaving a Core ML GPU model an order of
magnitude slower than ggml Metal. Windows overlap by a fixed 8 frames:
stitching is bit-exact against a full decode down to a 12-frame overlap (the
decoder's receptive field) and at 8 the boundary error stays below the
sidecar's own fp16 conversion error. `--palettize {4,6,8}` additionally
compresses the weights to a k-means LUT for smaller sidecars; the parity test
is the quality gate for such exports (measured on the ACE-Step VAE: 8-bit
passes at cosine 0.9997 and halves the sidecar to 81 MB at unchanged speed,
6-bit fails the 0.999 gate). The very first load of a new sidecar pays a
one-time on-device ANE compilation (tens of seconds); the OS caches the
result for subsequent loads.

The export replaces the two `ConvTranspose1d(kernel 8, stride 4)` upsample
stages with an exact phase-convolution + depth-to-space form: the native
operation miscomputes on the Apple Neural Engine (measured on an M5, macOS 26:
output cosine 0.71 vs CPU at any size), while the phase form matches the CPU
reference at fp16 rounding error. `test-vae-coreml-parity` gates the sidecar
against the ggml decode at cosine 0.999 (measured 0.99999).

Options are resolved once, at construction: each `CoremlOptions` field
(`audiogen-cpp/coreml_options.h`), then the environment, then
`QVAC_COREML_CACHE_DIR` for the cache directory, then the default.
`ACESTEP_COREML_DISABLE=1` forces the ggml decode and overrides everything,
including `use = require`; the parity test uses it for its ggml reference.
`ACESTEP_COREML_STRICT=1` is `use = require`, so a test cannot measure ggml
and attribute it to Core ML — the parity test and benchmark set it (or
`use = require`) for their Core ML legs.
`ACESTEP_COREML_COMPUTE_UNITS=cpu_only|cpu_and_gpu|cpu_and_ane` (or
`coreml.compute_units`) overrides the default all-units placement for
comparisons — on an M5 both non-default choices are large regressions
(`cpu_and_ane` pushes the ANE-declined upsample stages onto the CPU). A
generated decoder is offered only for compute units its memory envelope was
validated for (`all`); other units leave the decoder on ggml.

`bench-vae-coreml` (`--cache-dir DIR` for the generated sidecar) times the
ggml GPU decode against the sidecar on the same deterministic 30 s and 60 s
latents (median of 3 after a warm-up that absorbs
the one-time ANE compile) and prints a markdown table; it fails below the
0.999 parity gate, so its numbers are correctness-checked. The audiogen CI
macOS lane runs it for the float16 and the 8-bit palettized sidecar and
appends both tables to the job summary. Measured on an M5 (macOS 26): 1.24x
over ggml Metal at 30 s, 1.32x at 60 s. In a full `music-cli` generation the
VAE stage drops from 2.6 s (Metal) to 2.2 s at 30 s and from 5.0 s to 4.0 s
at 60 s, and the decode leaves the GPU entirely.
