# tts engine: CosyVoice3

Part of the [tts engine documentation](../README.md).

## CosyVoice3

CosyVoice3 runs a Qwen2.5 speech-token LM, DiT conditional-flow-matching
network, and CausalHiFT vocoder through `tts_cpp::cosyvoice::Engine`. The
validated backends are CPU, Metal (macOS / iOS), OpenCL (Adreno), and Vulkan
(Linux / Windows desktop); `n_gpu_layers > 0` selects the GPU path via the
engine's backend requirement and other GPU backends fall back to CPU. On
Android the requirement stays Metal-or-OpenCL, so Vulkan-only mobile GPUs
(e.g. Mali, Xclipse) keep declining to CPU rather than running unvalidated.
`--vulkan-device N` pins the Vulkan adapter on multi-GPU hosts (`-1`
auto-picks the discrete card with the most free VRAM). The Hexagon NPU runs
only on explicit request (see [Snapdragon Hexagon NPU](#snapdragon-hexagon-npu)).

Use `cosyvoice-cli` for end-to-end synthesis. The `cosyvoice-hift`,
`cosyvoice-flow`, and `cosyvoice-llm` executables isolate stages, and
`cosyvoice-bench` reports per-stage timing. The streaming callback currently
chunks PCM only after the full utterance has been generated, so it preserves
the callback shape but does not reduce first-audio latency.

```bash
./build/cosyvoice-cli --model-dir models/cosyvoice3-0.5b \
  --text "Hello from CosyVoice3." --out out.wav
```

### Core ML sidecars

Configure with `-DTTS_CPP_COREML=ON` on Apple platforms. The default build
keeps Core ML disabled. The engine discovers compiled models next to the
corresponding GGUFs and keeps their handles across synthesis calls. The
speech LM, flow frontend, DiT, F0 predictor and HiFT neural decoder can each
use a sidecar. Tokenization, sampling, Euler integration, sine excitation,
STFT and inverse STFT keep their native implementations. The flow
front-end, the F0 predictor and the HiFT decoder can also be generated on the
device from the GGUFs, and load in the background (see
[Generated sidecars and background loading](#generated-sidecars-and-background-loading));
the LM and DiT sidecars open at construction, as below.

Export from the same GGUFs used by the engine with Python packages `torch`,
`numpy`, `gguf` and `coremltools`, plus Xcode's `coremlcompiler`:

```bash
python3 scripts/export-cosyvoice3-coreml.py --stage llm \
    --gguf models/cosyvoice3-llm-q8_0.gguf --context 2048 --output models --compile
python3 scripts/export-cosyvoice3-coreml.py --stage flow-frontend \
    --gguf models/cosyvoice3-flow-f32.gguf --frames 1024 --output models --compile
python3 scripts/export-cosyvoice3-coreml.py --stage flow \
    --gguf models/cosyvoice3-flow-f32.gguf --frames 1024 --output models --compile
python3 scripts/export-cosyvoice3-coreml.py --stage hift-f0 \
    --gguf models/cosyvoice3-hift-f32.gguf --frames 512 --output models --compile
python3 scripts/export-cosyvoice3-coreml.py --stage hift \
    --gguf models/cosyvoice3-hift-f32.gguf --frames 512 --output models --compile
```

These dimensions describe exported artifacts. They do not change generation
limits. The LM uses Core ML only when its context can hold the entire
existing workload; otherwise it retains ggml. Flow capacity includes the
voice prompt's mel frames. Frontend and flow padding exclude padded tokens
from embeddings and attention. An incompatible or too-small sidecar retains
ggml for that stage. An LM or DiT execution error after the stage starts
fails synthesis; a front-end, F0 or HiFT execution error retires that
sidecar and the stage is redone on ggml (see below). The optional flow
prompt-cut path retains ggml for the DiT.

For `cosyvoice3-llm-q8_0.gguf`, the LM sidecar is
`cosyvoice3-llm.mlmodelc`. Flow uses `cosyvoice3-flow.mlmodelc` and
`cosyvoice3-flow-frontend.mlmodelc`; HiFT uses `cosyvoice3-hift.mlmodelc`
and `cosyvoice3-hift-f0.mlmodelc`. The exporter strips a trailing
quantization tag using the same naming rule as the runtime. Do not reuse a
sidecar for different checkpoint weights.

`COSYVOICE_COREML_COMPUTE_UNITS` accepts `cpu_and_ane` (default), `cpu_only`,
`cpu_and_gpu`, `all`, or `disabled` (the same as `COSYVOICE_COREML_DISABLE`). CPU+ANE excludes Metal from Core ML;
Core ML decides which supported operations run on ANE. The backend label
adds `coreml-ane` only after successful prediction. This label reports the
requested Core ML compute policy; it does not assert that every operation
runs on ANE. The engine's ggml backend selection remains unchanged.

The LM exchanges explicit key/value arrays, initialized for each synthesis,
so it does not depend on Core ML state operations. Artifacts target macOS
15 / iOS 18 or later; unavailable runtimes retain ggml. First load may
compile an ANE execution plan and take substantially longer than a warm load.

Re-export LM sidecars produced before the cache-layer split correction.
The current exporter separates cache layers through a four-dimensional view
before selecting each layer. Directly indexing the five-dimensional cache
can discard earlier positions on macOS 15 and 26. Input/output shapes and
precision are unchanged; existing compiled artifacts require re-exporting
to include the corrected graph.

HiFT exports preserve FP32 throughout the spectrum decoder to meet the
existing waveform parity gate. Under CPU+ANE this stage may execute on CPU;
the sidecar does not guarantee ANE placement. Re-export HiFT artifacts made
with the earlier mixed-precision policy before deployment.

When Core ML is compiled in and any enabled prebuilt LM, flow/frontend, HiFT
or F0 sidecar exists, `fit_params` returns `FitStatus::Error` with reason
`coreml-memory-estimate-unavailable`. The native staged estimate cannot
account for the resident Core ML models and prediction buffers. Detection
is conservative and does not load or validate the sidecar. With Core ML
disabled or not compiled in, the existing native estimate remains available.
Generated front-end, F0 and HiFT sidecars are projected instead (below).

Native fixture tests use `COSYVOICE_COREML_TEST_LM_GGUF` for the LM and
`COSYVOICE_COREML_TEST_MODELS_DIR` for stage parity. The stage directory
contains the published F32 flow/HiFT GGUFs, `voice.gguf`, compiled sidecars,
and `parity-tokens.txt` recorded with `cosyvoice-bench --tokens-out`.
`test-cosyvoice-coreml-lm` checks a two-position prefix from the model's SOS
and text embeddings against the independent ggml graph, including nonzero
RoPE, cache feedback and reset. `test-cosyvoice-coreml-stages` compares flow,
F0 and a waveform with pinned F0 against ggml using the existing tier gates.
Without staged fixtures these tests report a skip; they do not claim an
inference pass.

#### Generated sidecars and background loading

The flow front-end, the F0 predictor and the HiFT decoder run on the shared
Core ML runtime (`EngineOptions::coreml`, `tts-cpp/coreml_options.h`). Each
stage's sidecar is either the exporter's, next to its GGUF (the names above),
or, with `coreml.cache_dir` (or `QVAC_COREML_CACHE_DIR`) set, macOS 15 or
later, `TTS_CPP_COREML_GENERATE=ON` (the macOS default) and no prebuilt
sidecar, generated on the device from the GGUF the engine reads: the library
embeds three weight-free templates, `cosyvoice3-frontend-f1024`,
`cosyvoice3-hift-f0-m512` and `cosyvoice3-hift-m512` (the exporter's
`--frames 1024` and `--frames 512` geometries, its precision per stage: fp16
for the front-end, fp16 and fp32 for the F0 predictor, fp32 throughout the
HiFT decoder), writes the weights from the GGUF, compiles the package and
keeps it in the cache, where every later process adopts it. A prebuilt sidecar
next to the GGUF takes precedence. The LM and DiT sidecars are not generated.

Both kinds load in the background. The engine takes each stage's model once,
at the start of the stage's unit (the front-end at the start of the flow
call, the F0 predictor at the start of the vocoder call, the HiFT decoder
right before its decode, after the F0, excitation and source STFT) and holds
it for that unit; a stage whose sidecar is not ready yet runs on
ggml with exactly the ggml-only plan, and the call reports
`SynthesisResult::coreml_pending`. `coreml.wait = construct` makes the
constructor wait until the three are ready (`coreml_construction()` returns
that group's result); `coreml.wait = call` makes each stage wait for its own.
`coreml.prewarm` none loads nothing until a stage first needs it; the other
scopes request the three at construction, in pipeline order. The result
reports what each stage ran on (`frontend_backend`, `f0_backend`,
`hift_backend`: `ggml`, `coreml-ane`, ...) and their merge, `coreml_backend`
(`mixed` when they differ). `coreml_status()` returns each stage's state,
route (`prebuilt`, `generated` or `cached`), compute units and timings;
`coreml_wait()` waits for readiness and `coreml_prewarm()` requests the
stages again.

A stage whose prediction fails is retired for every engine on that sidecar,
and the unit is redone on ggml from its inputs; later calls run that stage on
ggml. With `coreml.use = require` (or `COSYVOICE_COREML_STRICT`) a missing,
failed or too small sidecar fails the call instead. Use = off (or
`COSYVOICE_COREML_DISABLE`, or `COSYVOICE_COREML_COMPUTE_UNITS=disabled`)
keeps every CosyVoice3 sidecar closed, the LM and DiT included.

The stages default to `cpu_and_ane`; the generated route is enabled for the
compute units its templates' memory was validated for (`cpu_and_ane`), and
other units keep the stage on ggml (`unsupported(unvalidated_units)`) unless a
prebuilt sidecar sits next to the GGUF. The templates accept every tier the
converters write (the flow front-end's weights in f32, f16, bf16, q8_0 or
q4_0, HiFT's in f32 or f16): weights are dequantised by ggml and cast as the
exporter does. On an M2 (macOS 27.2.1) the generated sidecars match the
ggml stages at the existing gates: the flow mel with the generated front-end
at cosine 1.000000 (max 0.098), F0 at cosine 1.000000 (max
0.94 Hz) and the HiFT waveform with pinned F0 at cosine 1.000000
(max 4.4e-5).

`cosyvoice-cli` and `cosyvoice-bench` take `--coreml-cache-dir DIR` (default
`QVAC_COREML_CACHE_DIR`, else `~/Library/Application Support/qvac-speech/coreml`),
`--coreml-wait`, `--coreml-prewarm`, `--coreml-units`, `--coreml-status-json
FILE` and, for measurements, `--coreml-ignore-prebuilt` (plans as if no
sidecar sat next to the GGUFs). `cosyvoice-fit-params` takes the options that decide the
routes, `--coreml-cache-dir`, `--coreml-units` and `--coreml-ignore-prebuilt`,
with the same cache default, so its projection charges the sidecars
`cosyvoice-cli` will generate; its `--json` output carries `coremlRoute`,
`coremlBytes`, `coremlFits`, `coremlGgmlOnlyFits` and
`coremlDisabledReason`.

**Fit.** `fit_params` projects generated stages (`FitResult::coreml`): the
verdict adds their templates' Core ML envelope to the peak phase, since the
sidecars stay loaded while the LM, flow and HiFT phases run. The envelope is
the three stages' resident parts (weights, twice their I/O, the prediction
workspace) plus the largest one-off charge of a single stage (a generation
and compile, or a load and warm-up; the runtime runs one Core ML job at a
time): 417.7 MiB under `cpu_and_ane`. With `coreml.memory_budget_bytes`,
every verdict is taken against the smaller of the free memory and the budget,
so fit never approves more than the budget: a budget only the ggml
projection fits reports `coreml.disabled_reason` `"memory"` and the ggml
verdict, a budget under the ggml projection does not fit, and an Engine given the same budget and
fit workload (`fit_text_tokens`, `fit_speech_tokens`, `fit_margin_bytes`)
runs the three stages on ggml. The Engine decides this before it creates its
backend or reads its voice, so it reads the free memory the caller's fit read.
The budget is inclusive: a budget equal to the
Core ML-inclusive requirement keeps the stages, one byte less drops them.
Prebuilt sidecars keep the `Error` above.

The memory constants come from `test-cosyvoice-coreml --memory-schedule DIR
CACHE`: ggml F0 calls run while the three sidecars are generated, compiled,
loaded and warmed in the background, then every stage runs on Core ML; the
test samples the process footprint and `ANECompilerService` and holds each
phase to the template constant that charges it. Each constant is 1.25 times
the largest value measured over every run on every validated host, rounded
up to 8 MiB (shared rule: `coreml/README.md`, "Measured memory constants");
the hosts are listed in each template's `memory.validated_for`. They are,
under `cpu_and_ane`:

| Stage | Template | `weight.bin` | Prepare (largest measured) | Load and warm-up | Compiler reserve (stage’s measured peak) |
|---|---|---|---|---|---|
| Flow front-end | `cosyvoice3-frontend-f1024` | 2.1 MiB fp16 | 24.0 MiB (13.4, M4 Max) | 8.0 MiB (3.2) | 1336 MiB (1066.6, M4 Max) |
| F0 predictor | `cosyvoice3-hift-f0-m512` | 6.6 MiB | 16.0 MiB (11.2) | 16.0 MiB (7.1) | 1336 MiB (573.5, M4 Max) |
| HiFT decoder | `cosyvoice3-hift-m512` | 66.6 MiB fp32 | 64.0 MiB (48.1, M4 Max) | 160.0 MiB (125.5) | 1336 MiB (573.5, M4 Max) |

The resident parts (weights, twice the I/O, and 164.2 MiB of prediction
workspace held by the HiFT stage) total 257.7 MiB, which covers 1.25 times
the largest steady state with the three stages ready (203.8 MiB over the warm
ggml baseline), and the envelope is 417.7 MiB (438,002,592 bytes). Measured on
an M2 (macOS 27.2.1, seven runs) and an M4 Max (macOS 26.7.2, fifty-seven CI runs).

The process keeps part of what the three generations allocated (about
65 MiB on an M2) while the stages run, so the resident parts cover the
steady state over the warm ggml baseline, not over the footprint just
before the first load.
All three stages share a 1336 MiB cold-load compiler reserve, based on the
largest absolute `ANECompilerService` footprint during any of their loads
(1066.6 MiB). Each measurement includes memory already held by the service
on the shared runner. Under `cpu_and_ane`, Core ML places most of the fp32
HiFT decoder on the CPU. Its load and warm-up is the largest one-off charge.

`test-cosyvoice-coreml --generated DIR CACHE` checks the generated route on a
model directory with the flow and HiFT GGUFs, `voice.gguf`, the tokenizer
files and `parity-tokens.txt` (the LM is not loaded): a call before the
sidecars are ready equals the Core ML-off Engine, every stage then runs on
its generated sidecar, the stage parity gates above hold, and a second
instance adopts the artifacts from the cache. CI stages the f32 GGUFs from
the pinned checkpoint, seeds the voice and the tokens
(`test/prepare_cosyvoice_generated_fixture.py`), runs the real-weights
template gate, these gates, three memory schedules on its M4 Max and
`test-cosyvoice-fit-stable --fit` on the populated cache, with a tiny LM
written by `test/prepare_cosyvoice_coreml_fixture.py`: `fit_params` must
succeed on the generated route with the same verdict in every cache state,
and fit and an Engine made with a budget at, and one byte under, the Core
ML-inclusive requirement must keep and drop the stages alike. The template
CI also builds flow and HiFT twins laid out like the converters' Q8_0, Q4_0
and F16 tiers at production geometry
(`test/check_cosyvoice_tier_twins.py`, from the whole flow's manifest
`test/cosyvoice3-flow-reference-gguf.json`) and requires the generator on
each to equal the exporter on its dequantised copy. The unit tests check that
a failed prediction retires the stage and the unit is redone on ggml (bit for
bit, `test-cosyvoice-coreml-f0-redo`), and that the routes and the envelope do
not depend on the cache (`test-cosyvoice-fit-stable`, on template twins).

A build without Core ML has no sidecars: `coreml_status()` reports
generation unsupported (`"build"`) and every stage `unsupported(build)`, the
construction and prewarm groups have nothing to prepare (success), and
`coreml.use = require` (or `COSYVOICE_COREML_STRICT`) fails each synthesis
instead of running it on ggml, unless `COSYVOICE_COREML_DISABLE` is set.
`coreml_wait()` and a waited `coreml_prewarm()` return as soon as `cancel()`
is called, even when the last stage becomes ready in the same instant (the
prewarm then reports `success: false`).

**Benchmark.** `scripts/bench-cosyvoice3-coreml.py` runs the load-time
benchmark configurations (Metal, cold prebuilt, cold generated, time to
ready, cached startup and warm) through `cosyvoice-bench` on the pinned
`cosyvoice3` workload of `scripts/coreml/bench-manifest.json`: the f32 flow
and HiFT GGUFs, the seeded voice and speech tokens (`--tokens-in`, so the
first call is the flow and the vocoder), seed 42. The Metal and cold runs
alternate round by round (Metal, cold prebuilt, cold generated), so a change
in the machine's load reaches the baseline and the cold arms alike. Cold runs
use a fresh codesign identity each (`scripts/coreml/fresh-host.sh`); a stage
disabled for memory fails the run. It writes `results.jsonl` and `summary.json` with the
first-call ratio against Metal (at most 1.05) and the warm front-end, F0 and
HiFT decode time of the generated sidecars against the exporter's (within
5 %):

```bash
python3 test/prepare_cosyvoice_generated_fixture.py --out cosyvoice3-fixture
python3 scripts/bench-cosyvoice3-coreml.py --bench build/cosyvoice-bench \
    --model-dir cosyvoice3-gguf --llm cosyvoice3-gguf/cosyvoice3-llm-q8_0.gguf \
    --fixture cosyvoice3-fixture --prebuilt cosyvoice3-sidecars --out bench-cosyvoice3
```

Results on an Apple M2 (macOS 27.2.1), on AC power, medians with the MAD in
brackets. Stage times are the front-end, F0 and HiFT decode of the first
call; the cache column is the Core ML cache and the identity's e5rt bundle
cache. The Metal and cold rows come from one run of ten alternating rounds,
time to ready from a full run of every configuration the same day, cached
startup from a full run the day before (in the same-day run, the ggml DiT
step, the same work in every configuration, took 5.0-6.0 s during the
cached-startup runs instead of its usual 3.8 s):

| Configuration | Runs | First call (ms) | Construction (ms) | Front-end / F0 / HiFT decode (ms) | Peak footprint / max RSS (MiB) | Cache / e5rt (MiB) | Stages |
|---|---|---|---|---|---|---|---|
| Metal | 10 | 5230 (19) | 4667 (917) | 9.1 / 8.9 / 1030.1 | 1382 / 1429 | - | ggml |
| Cold prebuilt | 10 | 4696 (46) | 4873 (589) | 0.8 / 5.5 / 470.3 | 1535 / 1663 | 0 / 68.9 | `prebuilt`, all `coreml-ane` |
| Cold generated | 10 | 4670 (35) | 123 (3) | 9.1 / 5.0 / 459.7 | 1497 / 1652 | 75.7 / 68.9 | `generated`; front-end on ggml (pending), F0 and HiFT `coreml-ane` |
| Time to ready | 5 | 4669 (35) | 2405 (4) | 0.9 / 6.0 / 445.6 | 1403 / 1659 | 75.7 / 68.9 | `generated`, all `coreml-ane` |
| Cached startup | 5 | 4687 (15) | 101 (1) | 0.9 / 5.3 / 486.4 | 1517 / 1644 | 75.7 / 137.8 | `cached`, all `coreml-ane` |

The cold first call is 0.898 x Metal with the exporter's sidecars and
0.893 x Metal on the generated route: the HiFT decoder is ready before the
vocoder call, and only the front-end of that first call runs on ggml. In the
alternating order, the Metal and cold prebuilt construction times include
ggml's Metal library compile (about 3-4 s for `fa_f16` in the run logs),
which back-to-back runs of one configuration reuse; the first call does not
include it. The cached-startup e5rt size counts the primed identity's
generated and prebuilt bundles together. Warm, in five rounds of one process
per configuration (one warm-up call, then three), the front-end, F0 and HiFT
decode take 447.3 ms (3.7) on the generated sidecars, 451.6 ms (1.3) on the
exporter's and 1205.6 ms (13.1) on Metal: generated over exporter 0.990.

`test-cosyvoice-coreml-routing` runs the actual `cosyvoice_llm_generate`
path against a tiny exported LM: Core ML selection, repeated generation
with fresh caches, and native fallback when the artifact context is too
small. The macOS CI prepares this fixture without model downloads:

```bash
python3 test/prepare_cosyvoice_coreml_fixture.py --out cosyvoice-coreml-fixture
python3 scripts/export-cosyvoice3-coreml.py --stage llm --context 16 \
    --gguf cosyvoice-coreml-fixture/cosyvoice3-llm-f32.gguf \
    --output cosyvoice-coreml-fixture --compile
COSYVOICE_COREML_ROUTING_GGUF="$PWD/cosyvoice-coreml-fixture/cosyvoice3-llm-f32.gguf" \
    ./build/test-cosyvoice-coreml --routing-fixture
```

### Convert

Everything the engine loads converts from the official
[Fun-CosyVoice3-0.5B](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)
checkpoint plus the 3D-Speaker CAM++ torch checkpoint;
`scripts/download-cosyvoice3-checkpoint.sh` fetches both (Hugging Face CLI:
`pip install -U huggingface_hub`). The LM/flow/HiFT converters need the
[Conversion tooling](build.md#conversion-tooling) environment with `torch`; the
tokenizer converter additionally needs `pip install s3tokenizer` (or
`--s3tokenizer-repo` at a checkout of it).

```bash
scripts/download-cosyvoice3-checkpoint.sh --dir checkpoints/cosyvoice3

python3 scripts/convert-cosyvoice3-llm-to-gguf.py \
    --llm checkpoints/cosyvoice3/llm.pt \
    --outfile cosyvoice3-llm-f32.gguf --dtype f32
python3 scripts/convert-cosyvoice3-flow-to-gguf.py \
    --flow checkpoints/cosyvoice3/flow.pt \
    --config checkpoints/cosyvoice3/cosyvoice3.yaml \
    --outfile cosyvoice3-flow-f32.gguf --dtype f32
python3 scripts/convert-cosyvoice3-hift-to-gguf.py \
    --hift checkpoints/cosyvoice3/hift.pt \
    --outfile cosyvoice3-hift-f32.gguf --dtype f32

# voice-cloning add-on (required only when reference_audio is used)
python3 scripts/convert-s3tokenizer-v3-to-gguf.py \
    --onnx checkpoints/cosyvoice3/speech_tokenizer_v3.onnx \
    --out cosyvoice3-s3tok-f16.gguf --outtype f16
python3 scripts/convert-campplus-to-gguf.py \
    --ckpt checkpoints/cosyvoice3/campplus_cn_common.bin \
    --out cosyvoice3-campplus-f32.gguf
```

The LM converter accepts `--dtype {f32,f16,q8_0,q4_0}`, the flow converter
`--dtype {f32,f16,bf16,q8_0,q4_0}`, and HiFT `f32`/`f16` (its f0 predictor
stays f32 either way). The recommended desktop GPU tier is LM `q8_0` + flow
`q8_0` + HiFT `f16`, except on Metal, where flow `f16` is preferred: the DiT
there is compute-bound at the GPU's f16 GEMM rate, so `q8_0` buys no wall
time and costs a little accuracy. Measured on an M3 Ultra against one pinned
543-token trajectory with HiFT held at `f16`, `f16` leads on the DiT
(dit_euler 1351 vs 1403 ms) and the two tie on the flow+vocoder wall
(1734 vs 1728 ms), so the recommendation rests on the DiT margin and the
accuracy, not on an end-to-end gap. On CPU the float flow tiers beat `q8_0`
once ggml is built with tinyBLAS (`GGML_LLAMAFILE=ON`, the bundled-ggml
default): flow `bf16` is fastest on AVX512-BF16 hosts (Zen 4/5, recent Xeon),
flow `f16` elsewhere, both with HiFT `f16`. On Apple-silicon CPU flow `f16`
is worth 1.57x on the DiT (23848 -> 15186 ms, 20 threads, same pinned
trajectory). The CPU LM decode is weight-bandwidth bound, so LM `q4_0`
roughly halves it against `q8_0` (measured 7.5 -> 4.1 ms/token) where its
output quality is acceptable. A quantized HiFT tier would gain nothing: like
the flow's `q8_0`, quantization applies only to 2-D matmul weights, and the
vocoder is convolutions end to end. The `f16` HiFT tier does help, but
modestly and only off the critical path people expect: 1.13-1.14x on the
vocoder decode on Metal, less than the fused snake activations above it,
because `mul_mm` already stages f32 operands as half there. Avoid LM `f16`:
the engine reads the embedding tables as f32, so a f16 LM is not loadable
today — use the quantized LM tiers instead.
In `q8_0`/`q4_0` mode the flow converter quantizes only the 2D matmul
weights (conv kernels, norms, biases, the token embedding and the baked
`rand_noise` stay float), and it always writes the per-block attention
projections pre-fused as one `to_qkv` tensor; the engine also still loads
older GGUFs with separate `to_q`/`to_k`/`to_v` tensors. `bf16` mode stores
those same 2D matmul weights as bf16 and the conv kernels as f16, keeping
the kernel-typed f16 im2col path. Every reduced-precision tier is gated
against the f32 reference by `test-cosyvoice-{flow,hift}-tier-*`, which
needs only the two GGUFs staged (no PyTorch fixture). It drives the stage
with deliberately synthetic, off-distribution inputs (random-normal mel
around log-mel statistics), which is what keeps it fixture-free but also
amplifies the deviation — so what it measures is as much the host CPU
backend's matmul rounding as it is the tier GGUF, and the same GGUF
measures differently on the x86 and ARM CPU paths. Both are measured, and
the bounds registered in CMakeLists.txt are per-arch:

| flow tier | x86-64 cosine / max abs | arm64 cosine / max abs |
|---|---|---|
| `f16`  | 0.999961 / 0.246 | 0.999855 / 0.697 |
| `bf16` | 0.999671 / 0.989 | 0.998686 / 2.990 (historical scalar path; see below) |
| `q8_0` | 0.999829 / 0.658 | 0.999018 / 2.384 |
| `q4_0` | 0.986591 / 4.845 | 0.971658 / 4.125 |

(x86-64: Ryzen 9 9950X3D; arm64: Apple M3 Ultra, macOS 15.7, the CPU backend
of a Metal build. `GGML_LLAMAFILE` does not move these numbers on either
arch.) Prefer `q8_0` over `q4_0` where the flow size allows. The cosine is
the tier-integrity signal — a mis-loaded or mis-dequantized tensor collapses
it far past either column — and the absolute deviation is the host-dependent
half, which is why the arm64 column gates `q8_0` at max abs 4.0 against the
x86 column's 2.0. An x86-measured bound applied to ARM is what made
`test-cosyvoice-flow-tier-q8_0` (2.38 against a 2.0 bound) and
`-q4_0` (cosine 0.9717 against a 0.98 threshold) fail on Apple silicon.

Neither tinyBLAS nor `ggml_vec_dot_bf16` in the pinned ggml has an ARM bf16
fast path. The ARM CPU loader therefore expands `flow/` bf16 tensors to f32
once per stage load, preserving the stored bf16 values exactly, and runs
the f32 matmul path. Activations and accumulation follow that path's rounding,
so synthesized output need not be identical to the former scalar bf16 path.
The expansion doubles the resident bytes of those tensors; metadata-only
memory preflight uses the same expanded types. Conversion streams through
bounded scratch rather than materializing another full copy of the weights.
GPU loads and non-ARM CPU loads retain bf16. Prefer an f16 flow bundle on
ARM for its lower memory use and faster matmuls. The bf16 tier now also runs
in the ARM quality gate (minimum cosine 0.997, maximum absolute error 4.0).

The HiFT leg pins f0 so the gate measures weight precision rather than
sine-phase noise; its `f16` waveform deviation is 0.999966 / 0.0012 on
x86-64 and 0.999427 / 0.0065 on arm64, both inside the single
0.999 / 0.01 gate it carries on every host.

The LM converter applies the same attention fusion to each layer
(`qkv_proj`, rows q ++ k ++ v): one matvec feeds all three heads per decode
step. Row-wise quantization makes the fused tensor bit-identical to the
separate ones, and the engine still loads older GGUFs with separate
`q/k/v_proj` tensors. The engine rejects a fused tensor whose row count
disagrees with the GGUF's own `n_head` / `n_kv` / `head_dim` metadata: the
Q/K/V slices carry a custom token stride, so a short fused tensor would read
past the projection output during multi-token prefill rather than fail
loudly. Because the layout is chosen per GGUF, `test-cosyvoice-xb` reports
which one the pinned LM carries, so a pass states whether it covered the
fused matvec or the fallback.

### Stage profiling

`cosyvoice-bench` accepts `--llm-gguf`, `--flow-gguf`, and `--hift-gguf` to
override individual components while retaining the voice and tokenizer from
`--model-dir`. The JSON `model_overrides` object records these explicit paths;
an empty string means the component was discovered under `model_dir`.

First record a speech-token trajectory, then replay it with each flow tier:

```bash
./build/cosyvoice-bench --model-dir models/cosyvoice3 --backend cpu \
  --text "Hello from CosyVoice3." --threads 4 --runs 3 --warmup 1 \
  --tokens-out short.tokens --json-out baseline.json
./build/cosyvoice-bench --model-dir models/cosyvoice3 --backend cpu \
  --flow-gguf models/cosyvoice3-flow-f16.gguf --threads 4 \
  --tokens-in short.tokens --runs 3 --warmup 1 --json-out flow-f16.json
```

Repeat with a longer text and a separate trajectory. Keep HiFT fixed when
comparing flow f16, bf16, q8_0 and q4_0. Check `work` for equal speech tokens,
mel frames and samples, then compare `flow_frontend` and `dit_euler` timing.
Pinned runs skip LM generation and cannot measure LM speed. To compare LM
q4_0 and q8_0, omit `--tokens-in`, vary only `--llm-gguf`, and examine prefill,
`lm_decode_per_token` and decode-step counts. The per-token stage divides
each measured run's decode time by its own step count before aggregation;
it has zero observations for pinned runs. Differing generated lengths make raw
end-to-end RTF an unreliable attribution to a particular stage.

On RTX, repeat the same short/long flow trajectories with explicit backend
selection (`--backend CUDA0` or the Vulkan device name exposed by the build).
An unavailable explicit backend fails instead of silently using CPU. Compare
all stage timings before selecting an optimization; do not assign a mixed
LM/flow bundle's performance gap to either stage from end-to-end RTF alone.

### CUDA LM attention

Single-token LM decoding uses `FLASH_ATTN_EXT` on CUDA when the backend
supports the model's head dimensions. The KV cache stays in F32; prefill
keeps regular attention. The same selection is used by memory-fit projection.
Unsupported backends and dimensions retain the regular attention path.

CUDA decode reuses a graph within each 128-token cache window when indexed
F32 cache writes and masked flash attention are supported. Position inputs
select the cache row; an F16 mask excludes unused positions. Cache values and
attention accumulation remain F32. The mask stays allocated across replays,
and memory-fit projection includes it. Forced scheduler execution retains
the per-step graph path. CUDA graph capture also requires a ggml build with
CUDA graphs enabled.

`test-cosyvoice-lm-attention-cuda` needs no model files. It checks the
capability gate and strided-cache attention against a scalar reference across
short, unaligned, and long cache lengths. A synthetic Qwen model also compares
sampled trajectories with replay enabled and disabled across cache-window
boundaries, without external model files. `test-cosyvoice-xb-cuda` additionally
checks exact greedy-token parity against CPU when model fixtures are staged.
Floating-point differences can change sampled trajectories, so compare
`lm_decode_per_token` alongside end-to-end timings when profiling.

### Vulkan flow attention

Flow prefers F16 key/value operands for Vulkan flash attention and retains
F32 accumulation. Model weight precision is unchanged. The backend capability
probe selects F32 operands when F16 is unsupported, and regular attention
when neither flash-attention configuration is supported. Memory-fit projection
uses the same graph builder and selection.

`test-cosyvoice-flow-attention-vulkan` requires no model files. It checks the
operand selection, unsupported-dimension fallback, and batched attention
against an F32 scalar reference at short and unaligned sequence lengths.
The CPU version is registered as `test-cosyvoice-flow-attention`. On a build
with WebGPU, both attention tests also run on that device as
`test-cosyvoice-lm-attention-webgpu` and `test-cosyvoice-flow-attention-webgpu`,
and the stage tests gain `-webgpu` arms next to their `-cuda` and `-vulkan` ones.

### Metal graph paths

On Metal the engine takes graph shapes chosen from a per-op GPU profile, all
gated by `test-cosyvoice-xb` and the per-backend harnesses: one
`FLASH_ATTN_EXT` per layer for single-token LM decode (with the all-zeros
causal mask elided, which is bitwise identical on every backend), f16 K/V
operands for the DiT's flash attention, and the DiT's grouped
`conv_pos_embed` emitted as one batched im2col plus one batched matmul — that
last one takes the layer pair from roughly 64 dispatches per Euler step to 6.
The per-group form stays for backends whose im2col fusion needs an unbatched
2-D signal (Adreno). The vocoder's snake activations emit the fused
`GGML_OP_SNAKE` every backend implements, which is also worth 1.09x on the
CPU vocoder decode.

The vocoder's SineGen2 source excitation (`hift_source`) is host-side work no
backend touches. Its per-harmonic sine tracks and the mix/tanh arithmetic run
on the engine's `n_threads` host threads, while the gauss draws stay one
sequential pass in the original order — the vocoder was trained on this exact
excitation, so the parallel path must stay byte-identical to the serial one
at any thread count, which `test-cosyvoice-sinegen` pins. On a pinned
543-token trajectory this takes `hift_source` from 59.7 to 34.7 ms on an M3
Ultra (20 threads) and from 49.0 to 34.7 ms on an M4 (4 threads); the
remainder is the sequential draw pass itself.

`cosyvoice-cli --flow-cut-prompt` enables an opt-in flow shortcut that treats
the voice-prompt frames as attention conditioning only (the same design
cosyvoice.cpp uses by default). It cuts DiT time by roughly the prompt's share
of the mel sequence but deviates from the PyTorch reference, so it is off by
default; `test-cosyvoice-flow-cut` pins its output against the reference mel
with a looser bound.

The engine will not construct without a baked default voice (`voice.gguf`): it
packs the four prompt tensors of one reference utterance, computed on the
upstream PyTorch stack. The dump scripts load the upstream CosyVoice3 Python
model, so they need a full Hugging Face snapshot (including `campplus.onnx`
and the yaml/config set — the converter inputs fetched above are not enough)
plus a [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) checkout with its
dependencies on `PYTHONPATH`:

```bash
hf download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 \
    --local-dir checkpoints/Fun-CosyVoice3-0.5B

PYTHONPATH=CosyVoice:CosyVoice/third_party/Matcha-TTS \
python3 scripts/dump-cosyvoice3-reference.py \
    --model-dir checkpoints/Fun-CosyVoice3-0.5B \
    --prompt-audio CosyVoice/asset/zero_shot_prompt.wav \
    --prompt-text "希望你以后能够做的比我还好呦。" \
    --out-dir artifacts/cv3-ref
PYTHONPATH=CosyVoice:CosyVoice/third_party/Matcha-TTS \
python3 scripts/dump-cosyvoice3-llm-reference.py \
    --model-dir checkpoints/Fun-CosyVoice3-0.5B \
    --prompt-audio CosyVoice/asset/zero_shot_prompt.wav \
    --prompt-text "希望你以后能够做的比我还好呦。" \
    --out-dir artifacts/llm-ref

python3 scripts/bake-cosyvoice3-voice.py \
    --prompt-stok  artifacts/llm-ref/prompt_stok.npy \
    --prompt-token artifacts/cv3-ref/prompt_token.npy \
    --prompt-feat  artifacts/cv3-ref/prompt_feat.npy \
    --embedding    artifacts/cv3-ref/embedding.npy \
    --prompt-text "希望你以后能够做的比我还好呦。" \
    --outfile voice.gguf
```

Any 5-15 s reference clip works in place of `zero_shot_prompt.wav`; pass its
verbatim transcript as `--prompt-text`. Assemble the model directory the
engine scans:

```bash
python3 scripts/assemble-cosyvoice3-model.py \
    --llm cosyvoice3-llm-f32.gguf --flow cosyvoice3-flow-f32.gguf \
    --hift cosyvoice3-hift-f32.gguf --voice voice.gguf \
    --vocab checkpoints/cosyvoice3/CosyVoice-BlankEN/vocab.json \
    --merges checkpoints/cosyvoice3/CosyVoice-BlankEN/merges.txt \
    --s3tok cosyvoice3-s3tok-f16.gguf --campplus cosyvoice3-campplus-f32.gguf \
    --out models/cosyvoice3-0.5b
```

### Voice cloning

With no reference audio the engine speaks with the baked default voice
(`voice.gguf`). Zero-shot / cross-lingual cloning runs fully natively — the
reference wav is tokenized by a ggml port of `speech_tokenizer_v3` (12-block
FSMN encoder + FSQ, converted by `scripts/convert-s3tokenizer-v3-to-gguf.py`),
the 192-d speaker embedding comes from the CAM++ port
(`scripts/convert-campplus-to-gguf.py`; the same 3D-Speaker checkpoint
CosyVoice ships as `campplus.onnx`), and the prompt mel from the shared
matcha-compatible mel extractor. Both GGUFs are required whenever
`reference_audio` is set (`cosyvoice3-s3tok*.gguf`,
`cosyvoice3-campplus*.gguf`, auto-resolved from the model dir); a missing
model, an unreadable wav, or an out-of-range duration (0.5-30 s hard limits,
5-15 s recommended) fails construction rather than silently keeping the baked
voice.

The reference transcript selects the mode, mirroring the upstream frontends:

```bash
# zero-shot: transcript given, LM prompted with the reference speech tokens
# (best fidelity when synthesizing the reference's own language)
./build/cosyvoice-cli --model-dir models/cosyvoice3-0.5b \
  --reference-audio me.wav --prompt-text "verbatim transcript of me.wav" \
  --text "Same language as the reference." --out out.wav

# cross-lingual: no transcript, timbre-only conditioning through the flow
./build/cosyvoice-cli --model-dir models/cosyvoice3-0.5b \
  --reference-audio me.wav --text "Any other language." --out out.wav
```

The bake runs once at engine construction (roughly a second of CPU for the
tokenizer + CAM++ + mel on a short clip; the tokenizer graph rides the
engine's GPU backend when one is selected, and the CPU on Hexagon). Instruct
mode composes with a cloned voice: the instruction drives dialect/style while
the cloned tensors supply the timbre.

### Snapdragon Hexagon NPU

CosyVoice3 runs on the Snapdragon Hexagon NPU (HTP0; measured on a Snapdragon
8 Elite, Hexagon v79) when it is requested explicitly:
`EngineOptions::backend = "hexagon"` or `--backend hexagon` on
`cosyvoice-cli`, `cosyvoice-bench` and `cosyvoice-fit-params`. There is no
fallback: construction fails when HTP0 is missing, and the automatic
`--n-gpu-layers` walk never selects it. The LM (prefill and every decode
step), the DiT and the vocoder run on the NPU; the host samples the speech
tokens and builds the vocoder's source excitation. With a reference WAV the
cloning tokenizer stays on the CPU, where CAM++ runs on every backend. Weights
go into the Hexagon repack buffer type. HTP multiplies only `f32`, `f16`,
`q8_0` and `q4_0` weights, so the `bf16` flow is refused at load. It needs a
fabric ggml build with the Hexagon F32 flash attention, nearest
upscale, ELU, ABS, leaky ReLU, sin and cos kernels and the batched-matmul
flattening.

The DiT's attention runs in an F32 HVX kernel rather than the F16 HMX one.
Several DiT layers carry attention-sink activations (|q| and |k| up to about
1,100 under real conditioning) whose logits reach about 1.6e6 while the gaps
that set the softmax are tens: F16 logits overflow or round them away, and F16
queries and keys lose them. The F16 kernel would take the DiT of a 7.8 s clip
from 12.6 to 4.4 s, but the output's log-mel cosine to the CPU falls from
0.9893 to 0.9655. Three graph forms also differ from the other backends: the
DiT rotates the first head inside each full row (one ROPE over the fused QKV
view rather than split, rotate and concatenate), the vocoder's iSTFT runs as
one GEMM into columns plus `ggml_col2im_1d` (HTP has no transposed
convolution), and the vocoder's convolutions run over F16 im2col columns on
HMX, which multiplies in F16 anyway; HTP has no fast F32 im2col.
`test-cosyvoice-hexagon-graphs` pins the first two against the generic forms
on the CPU and, with `COSYVOICE_TEST_BACKEND=hexagon`, on the NPU.

Accuracy, `test-cosyvoice-xb --backend NAME` (each stage over the same
deterministic inputs on the CPU and on the named device; the LM leg compares
the greedy speech-token trajectory over the baked voice, the flow leg the mel,
the HiFT leg the waveform with f0 pinned):

| Check | Hexagon | OpenCL (Adreno 830) |
|---|--:|--:|
| LM `q8_0` (fused QKV), greedy trajectory, 800 tokens | identical | identical |
| LM `q4_0` (separate Q/K/V) | identical | identical |
| flow `q8_0`, mel cosine / max abs | 0.999839 / 0.584 | 0.999859 / 0.463 |
| flow `q4_0` | 0.999229 / 0.647 | 0.999415 / 0.562 |
| flow `f16` | 0.999889 / 0.349 | 0.999926 / 0.381 |
| flow `f32` | 0.999941 / 0.462 | 1.000000 / 0.003 |
| HiFT `f16`, waveform cosine / max abs | 0.999269 / 0.0082 | 0.999282 / 0.0089 |
| HiFT `f32` | 0.999898 / 0.0029 | 1.000000 / 0.0000 |

HMX multiplies in F16 wherever a matmul does not request F32 precision, so
unlike OpenCL even the `f32` tiers are not bit-close to the CPU on Hexagon;
every tier stays well inside the gates (flow 0.995 / 4.0, HiFT 0.999).

On real text with the speech tokens pinned (the three utterances below), the
output's log-mel cosine to the CPU's is 0.9887-0.9899 on Hexagon and
0.9878-0.9889 on OpenCL, and whisper `base.en` transcribes the Hexagon output
verbatim.

Galaxy S25, LM `q8_0` + flow `q8_0` + HiFT `f16`, baked English voice. The
flow and vocoder run over the speech tokens of one seeded CPU run
(`cosyvoice-bench --tokens-in`), median of 2 warm runs, each backend started
from thermal status 0, ms:

| Audio | CPU (6 threads) | OpenCL (Adreno 830) | Hexagon | Hexagon vs OpenCL |
|---|--:|--:|--:|--:|
| 4.3 s (107 speech tokens) | 56,109 | 28,536 | 9,025 | 3.16x |
| 7.8 s (195 speech tokens) | 75,746 | 37,176 | 13,726 | 2.71x |
| 19.8 s (494 speech tokens) | 182,744 | 105,216 | 35,323 | 2.98x |

The DiT is 92% of the Hexagon time: ten Euler steps over the voice prompt's
550 mel frames plus the utterance's, at classifier-free-guidance batch 2. On
the 7.8 s utterance the F32 attention is about three quarters of it (43 ms per
call, 220 calls), so the weight tier barely matters: the flow and vocoder take
13.7 s with the `q8_0` flow, 13.9 s with `q4_0`, 14.0 s with `f16` and 14.1 s
with `f32` (and an `f32` HiFT). The recommended GPU tier (`q8_0` LM and flow,
`f16` HiFT) holds on Hexagon too.

The LM is the one stage where Hexagon trails. Its matmuls request F32
precision (the cross-backend LM gate is exact greedy equality), which keeps
them on HVX instead of HMX, and a decode step is short enough for the host's
per-step work to show: prefill takes 1.4-1.8 s against 0.9-1.1 s on the CPU
and 0.34-0.41 s on OpenCL, and a decode step 15.9-20.3 ms against 8.6-9.1 ms
and 12.6-14.3 ms. With the LM at those rates over the same tokens, Hexagon
renders the three utterances end to end in 12.1, 18.4 and 47.2 s: 2.2-2.5x
faster than OpenCL and 4.0-4.8x faster than the CPU, but still 2.4-2.8x slower
than real time. `GGML_HEXAGON_OPPOLL=1` (the host polls the DSP queue instead
of waiting) cuts LM decoding to 12.9-18.0 ms per token, slows the flow by
about 5% and leaves the phone at thermal status 2, for no net gain.
