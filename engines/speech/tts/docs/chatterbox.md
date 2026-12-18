# tts engine: Chatterbox

Part of the [tts engine documentation](../README.md).

## Chatterbox

End-to-end inference on a short sentence with voice cloning from an 11 s
reference wav (T3 + S3Gen + HiFT, warm runs, excludes model load):

**Turbo:**

| Backend                              | Wall      | `RTF`  | vs real-time |
|--------------------------------------|----------:|-------:|-------------:|
| Vulkan (CI · Linux x86-64, Q4_0)     |   410 ms  | 0.099  | **10.1×**    |
| Metal (Mac Studio M3 Ultra, Q4_0)    |   985 ms  | 0.16   | 6.4×         |
| CPU (CI · Linux x86-64, Q4_0)        | 5 841 ms  | 1.54   | 0.65×        |
| CPU (Mac Studio M3 Ultra, NEON)      | 7 568 ms  | 1.05   | 0.96×        |

> Rows are independent warm runs on different machines/backends, so **`RTF`** —
> not wall time — is the comparable metric; wall time tracks each run's own
> generated audio length. The Linux x86-64 rows are CI numbers (see the
> [Performance](performance.md#ci-benchmarks-2026-08-12-linux-x86-64) section for the full CI table + provenance).

**Multilingual** (same Spanish prompt, seed 42, built-in voice):

| Backend                              | Wall      | `RTF` | vs real-time |
|--------------------------------------|----------:|------:|-------------:|
| **Metal (M3 Ultra, Q4_0, `--cfm-steps 7`)** | **1.05 s**| **0.30** | **3.3×**     |
| Metal (M3 Ultra, Q4_0)               |  **1.22 s** | 0.35  | 2.9×        |
| Metal (M3 Ultra, F16, `--cfm-steps 7`)| 1.16 s   |  0.32  | 3.2×        |
| Metal (M3 Ultra, F16)                |  1.41 s   |  0.38  | 2.6×        |
| **Metal (M4, Q4_0)**                 |  **3.0 s**| 1.37  | 0.73×        |
| Metal (M4, F16)                      |   4.0 s   | 1.65  | 0.61×        |
| CPU (M4, 4t NEON, Q4_0)              |  10.7 s²  | 4.32² | 0.23×        |
| CPU (M4, 4t NEON, F16)               |  17.1 s²  | 6.70² | 0.15×        |

The M3 Ultra rows reflect the §3.21 optimisation pass — CFG cond+uncond
batched into one Metal forward (B=2) on T3, the new `--cfm-steps N` knob
on the standard 10-step CFM (N=7 is the recommended quality knee, log-mel
cosine vs N=10 = **0.995**), and `ggml_swiglu_split` on the Llama MLP.
The M4 rows are kept for continuity with §3.19/§3.20.

² **CPU multilingual rows re-measured after restoring CFG on the
non-Metal CFM path.**  The previous numbers in this row (`6.0 s / 2.69`
and `7.8 s / 3.24`) were captured between Apr 23–May 4 while the
non-`use_b2` branch in the CFM step loop was silently running only the
conditional pass — i.e. half the CFM compute, no classifier-free
guidance steering on CPU/Vulkan/CUDA.  Fixed in commit `6d9b42b`; the
two rows above are now end-to-end re-measurements on the same M4 host
with CFG correctly applied (12 CFM steps × 2 forward calls).
S3Gen wall-time roughly doubled, RTF went up ~2×.  Metal rows are
unaffected (the `use_b2` branched path always carried the CFG combine).

See the [full benchmark](performance.md#ci-benchmarks-2026-08-12-linux-x86-64) report for the CI benchmark
table, or the [Chatterbox port archive](history/chatterbox-port.md) for the full chronological
development journal — every numerical-parity stage and optimization pass
(T3 Flash Attention, KV-cache layout rework, Metal kernel patches,
CAMPPlus + VoiceEncoder + S3TokenizerV2 ported to ggml graphs, mel
extraction via STFT matmul, T3 Q4/Q5/Q8 quantization, the multilingual
Llama-520M port + CFG dual-cache (§3.19), and the shared S3Gen weight-
quantisation pass that ships in this repo (§3.20)).


### Core ML sidecars

Configure with `-DTTS_CPP_COREML=ON` on Apple platforms; the default build
keeps Core ML disabled. The S3Gen encoder, CFM estimator and HiFT decoder can
each run on a Core ML sidecar next to the S3Gen GGUF, by default on the CPU and
Neural Engine. T3, tokenization, the voice frontend, the time embedding, the
Euler update, the F0 predictor, SineGen, STFT and the inverse STFT stay on
ggml, so T3 keeps the GPU.

Export from the same S3Gen GGUF (`f32` or `f16`; one export serves every
quantization tier of the checkpoint) with the
[Core ML requirements](../../parakeet/scripts/requirements-coreml.txt)
(`torch`, `numpy`, `gguf`, `coremltools`) and Xcode's `coremlcompiler`:

```bash
python3 scripts/export-chatterbox-coreml.py --gguf models/chatterbox-s3gen-f32.gguf \
    --output models --compile
python3 scripts/export-chatterbox-coreml.py --gguf models/chatterbox-s3gen-mtl-f32.gguf \
    --output models --compile
```

`chatterbox-s3gen-q8_0.gguf` then finds `chatterbox-s3gen-encoder.mlmodelc`,
`chatterbox-s3gen-cfm.mlmodelc` and `chatterbox-s3gen-hift.mlmodelc`; the
Multilingual files are `chatterbox-s3gen-mtl-{encoder,cfm,hift}.mlmodelc`. The
quantization tag is dropped by the rule every TTS sidecar uses; do not reuse a
sidecar for different checkpoint weights. `--stage encoder|cfm|hift` exports
one stage. The artifacts target macOS 15 / iOS 18 (multi-function models);
older runtimes keep ggml.

The encoder and CFM estimator are multi-function models with one function per
width: `--frames` (default `512,640,768,896,1024,1280,1536` mel frames, and half
that in tokens for the encoder) covers the voice prompt plus a sentence. A call
takes the narrowest function that holds it, with the padding masked out of
every attention, so it matches a ggml call at its own length; a longer input
keeps ggml for that stage. The Multilingual estimator carries the
classifier-free-guidance pair in its batch. HiFT is one 128-frame window walked
over the utterance with 15 frames of real context on each side (its receptive
field), zero-masked past the end, so the stitched spectrum matches a
whole-utterance decode. Exp, sine and the inverse STFT of its output stay in
float32 on the host. Every stage computes in float16: the Neural Engine has no
sine (Snake is a range-reduced polynomial), runs dilation-5 and stride-15
convolutions on the CPU (they are respelled as undilated/blocked convolutions)
and miscomputes native transposed convolutions (respelled in phase form), as
for the Parler and Audio8 sidecars.

#### Generated sidecars

Without sidecars next to the S3Gen GGUF, a `TTS_CPP_COREML=ON` build with
`TTS_CPP_COREML_GENERATE` (the macOS default) generates them from the GGUF
itself, on macOS 15.7 or later (the tested floor of every stage, HiFT
included), for the compute units the templates' memory was validated for
(`cpu_and_ane`), when a cache directory is set (`CoremlOptions::cache_dir`,
`QVAC_COREML_CACHE_DIR`; `tts-cli` and `chatterbox-fit-params` default to
`~/Library/Application Support/qvac-speech/coreml`): no Python, no download.
A prebuilt sidecar next to the GGUF still wins, stage by stage. A stage whose
template matches but which cannot generate stays on ggml and says why in the
status and in the request groups' `skipped_route_none`: `unsupported(os)`
below macOS 15.7 (`generation.supported` is then false, reason `os`),
`unsupported(unvalidated_units)` for other compute units
(`all`, `cpu_and_gpu`, `cpu_only`; `generation.reason` is then
`unvalidated_units` when no stage generates), `no_template` when the GGUF
differs from the template (for instance another `s3gen.layer_norm_eps`,
which the encoder's program bakes in), `unsupported(no_cache_dir)` without a
cache directory and `disabled` with `generate: never`. Options that turn Core
ML off list every S3Gen stage `disabled`: `use: off` (or
`CHATTERBOX_COREML_DISABLE`) and fit's memory-degrade under
`memory_budget_bytes` (reason `memory`). Each such entry carries the reason
(`"reason": "generate=never"`, `"use=off"`, `"memory"`, ...), and the groups
stay successful and empty (`nothing_to_prepare`). The library embeds five weight-free
templates made from the unchanged exporter (its default seven widths,
`--window 128`):

| Template | Stage | GGUFs | Functions | `weight.bin` |
|---|---|---|---|--:|
| `chatterbox-enc` | encoder | Turbo and Multilingual | `tokens_256` ... `tokens_768` (7) | 165.9 MB |
| `chatterbox-cfm-b1` | CFM estimator | Turbo (meanflow, batch 1) | `frames_512` ... `frames_1536` (7) | 139.9 MB |
| `chatterbox-cfm-b2` | CFM estimator | Multilingual (the guidance pair, batch 2) | `frames_512` ... `frames_1536` (7) | 139.9 MB |
| `chatterbox-hift-w128` | HiFT | Turbo | `main` | 35.5 MB |
| `chatterbox-mtl-hift-w128` | HiFT | Multilingual | `main` | 35.5 MB |

HiFT has one template per variant because the exporter records the variant
name in the program, and the two names differ in length. Generation reads the
GGUF's tensors at any tier (`f32`, `f16`, `q8_0`, `q5_0`, `q4_0`; quantized
tensors are dequantized by ggml) and writes them in fp16, as an export of the
GGUF's f32 copy would. The encoder's relative-position tables are computed
in C++ (`tts/coreml-provided/chatterbox.cpp`) and projected by the generator
(f64 accumulation); every width's table is a row slice of the widest. A
generated sidecar equals the exporter's byte for byte, except those tables,
which differ by at most one fp16 ulp. Generation reads only the file the ggml
S3Gen streamed its weights from: the loader reads every weight through one
descriptor, and a GGUF replaced after that load fails the stages with
`source_changed` (they stay on ggml). A set of generated sidecars, or one
whose templates refused the GGUF, is planned from one snapshot of the
process's latest S3Gen load through its path and bound to it: the templates
are matched against, and generated from, the file that load streamed (a
symlink retargeted later keeps it; the path itself only names adjacent
sidecars). The `Engine` makes its set after its preload, `tts-cli` right
after its S3Gen load (its construction group, and with `--coreml-wait
construct` the wait, follow that load, also for `--tokens-file` without a
T3), and a direct `s3gen_synthesize_to_wav` caller gets a new set once the
path is loaded again from other weights (a GGUF the templates refused, then
replaced by one they match, generates from then on). Each S3Gen call also
checks the weights its generated models were made from against the model it
renders with: when the path was reloaded from other weights since its set was
made (an `Engine` whose GGUF was replaced while another `Engine` held the
one-entry S3Gen cache), those stages run on ggml; a sentence overlapping T3
that loses its CFM or HiFT this way is handed back and rendered in sequence
(see [Sentence overlap](#sentence-overlap)). After a failed S3Gen load
the generated stages fail at once instead of waiting. Every generated slot
takes the artifact the cache already holds before its first request (in the
construction group, a prediction or a call's demand), so a call's bounded
wait reads its warm hint at once.

A Core ML load error is transient, with the framework's error domain and code
(an interrupted XPC connection or a memory shortage must not count against a
valid artifact; only the same failure in another process makes it
deterministic); only a model whose declared inputs, outputs or state this
engine cannot bind is rejected, which quarantines a generated artifact and
regenerates it once. A loaded model whose feature or state buffers Core ML
cannot allocate is a transient memory shortage, never a rejection: the
artifact stays published.

The seven widths are the exporter's default and the prebuilt set: three
widths compile about 2.5 times faster, but long Multilingual sentences then
pad to 1536 frames and warm synthesis no longer clears a 30 % gain over Metal
(see "Width set" below). Each width is a slot of its own; the template's
`expected_warm_load_ms` per function is the measured warm load before this
host recorded one.

Everything else is as for prebuilt sidecars (below): the background loads,
prewarm, the resident cap, waiting, fallback and status. Before the minimal
set is chosen, each generated width adopts the artifact the cache already
holds for the loaded weights (a memo lookup), so a warm process lists HiFT
plus the three most recently loaded widths per stage with a warm hint, and a
cached width gets the bounded wait at its first sentence. The status reports
the route `generated` (made by this process) or `cached` (adopted from the
cache) and the artifact's path.

`--coreml-ignore-prebuilt` (`tts-cli` and `chatterbox-fit-params`, a
development flag for benchmarks; `CoremlOptions::ignore_prebuilt` in the
library) plans every stage as if no prebuilt sidecar sat next to the GGUF, in
fit and in synthesis alike. It travels with the options that set it: other
fits, Engines and shared sidecar sets in the same process keep the prebuilt
sidecars.

Parity of the generated sidecars against ggml (q8_0, every function
generated from the GGUF alone, then each stage on its own and all three
together; `test-chatterbox-coreml-generated --generated`):

| Host | Variant | Encoder `mu` | CFM mel | HiFT waveform | All three: mel / waveform | All 15 ready after construction |
|---|---|--:|--:|--:|--:|--:|
| M2, macOS 27.2.1 | Turbo | 0.999996 | 0.999990 | 0.999894 | 0.999989 / 0.997124 | 442.7 s |
| M2, macOS 27.2.1 | Multilingual | 0.999995 | 0.999990 | 0.999524 | 0.999989 / 0.990632 | 517.2 s |
| M4 Max, macOS 26.7.2 (CI) | Turbo | 0.999996 | 0.999991 | 0.999903 | 0.999990 / 0.996934 | 227.6 s |
| M4 Max, macOS 26.7.2 (CI) | Multilingual | 0.999995 | 0.999990 | 0.999670 | 0.999990 / 0.992525 | 250.4 s |

The gates are encoder `mu` > 0.9999, CFM mel > 0.999, HiFT waveform > 0.995
and all-three mel > 0.999 (the all-three waveform is reported only: the CFM's
small mel differences move HiFT's phase). The M2 readiness times were taken
with other jobs on the Neural Engine.

Fit charges a generated route the templates' envelope; its constants are
measured by `test-chatterbox-coreml-generated --memory-schedule DIR GGUF
[--prewarm all]`: ggml S3Gen calls keep running while every stage is
generated, compiled, loaded and warmed in the background (three widths per
stage plus HiFT, or all 15 functions). Each stage's prepare, its functions'
load and warm-up, the steady state with every needed function ready and
ANECompilerService's absolute size while a stage loads need 1.25 times their
measurement within the constant that charges them, and the whole run its
measurement within the envelope; a run whose probes failed or that never
sampled a phase fails. Each constant is 1.25 times the largest value over
every run on every validated host (`template.json` `memory`), rounded up to
8 MiB, so only a run whose new maximum outgrows that rounding fails until the
constants are recomputed. Validated on `cpu_and_ane` on an Apple M2 (macOS 27.2.1, 7 runs)
and the CI runners' Apple M4 Max (macOS 26.7.2, 72 runs), MiB:

| Phase | M2 | M4 Max | Charged |
|---|---|---|---|
| encoder prepare (generate + compile) | 65.5–144.7 | 58.7–158.3 | 200 |
| encoder load + warm-up | 9.7–31.8 | 9.0–164.4 | 208 |
| CFM prepare, Turbo / Multilingual | 256.7–284.0 / 152.0–288.0 | 254.3–308.3 / 246.5–319.0 | 392 / 400 |
| CFM load + warm-up, Turbo / Multilingual | 121.7–203.3 / 129.3–305.0 | 97.3–339.0 / 108.2–343.3 | 424 / 432 |
| HiFT prepare | 39.1–78.5 | 31.6–70.8 | 104 |
| HiFT load + warm-up | 1.0–87.9 | 0.1–185.3 | 232 |
| steady, every needed function ready | 0.0–211.4 | 0.0–404.4 | 630 / 646 (Turbo / Multilingual resident parts, CFM three weight copies) |
| whole run | 282.4–488.6 | 252.4–553.0 | envelope 1054 / 1079 (1588 / 1612 with `prewarm: all`; CFM includes its rollback copy) |
| ANECompilerService while the encoder loads (absolute) | 625.5–848.9 | 154.2–878.2 | reserve 1104 |
| ANECompilerService while CFM loads, Turbo / Multilingual | 702.0–867.9 / 633.4–1038.1 | 359.5–995.9 / 390.2–924.3 | reserve 1248 / 1304 |
| ANECompilerService while HiFT loads | 303.8–796.9 | 188.8–885.2 | reserve 1112 |

On the Neural Engine the weights live outside the process, so the steady
state stays well below the charged weights; the resident part still charges
them, since the Neural Engine's memory is the system's. ANECompilerService
never started clean in these runs (other models had compiled before), so the
reserve covers its absolute size, not its growth. The size is summed over
every user's ANECompilerService on the host, so readings taken while another
CI runner on the same host loaded a Neural Engine model are left out.

#### Loading, fallback and options

Every encoder and CFM function and HiFT is a slot of the shared Core ML
runtime (`coreml`): functions load in the background, one at a time
and in priority order, and a stage runs on ggml until its function is ready.
Neither construction nor synthesis waits for a load by default.

- **One backend per S3Gen call.** Each call (a batch sentence, or a streamed
  chunk) acquires its models once, before it starts: the narrowest *loaded*
  encoder and CFM functions that cover its exact token and frame counts (a
  wider loaded function serves it with the padding masked) and HiFT. The
  exact function is requested at once if it is not loaded (after the call
  holds its covering functions, so a full resident pool never evicts one it
  uses); a call waits for it (as `wait` allows) only when no loaded function
  covers the call. Each
  `Engine` owns its slots and requests; Engines and `tts-cli` on the same
  sidecars still share loads and models. A stage without a
  model runs that whole call on ggml, so readiness never changes a backend
  mid-call. `SynthesisResult::coreml_pending` reports a call that ran on ggml
  only because a function was still loading. The first call of a cold process
  therefore runs on Metal and matches a `CHATTERBOX_COREML_DISABLE` run sample
  for sample.
- **What loads when** (`CoremlOptions::prewarm`, `--coreml-prewarm`):
  `predicted` (default) loads HiFT plus the encoder and CFM widths this host
  loaded most recently (warm hints, at most three per stage) at construction,
  and each `synthesize()` (each `tts-cli` text) requests the widths its
  sentences need, estimated from the text length, ahead of the remaining
  construction loads; `minimal` stops after construction; `all` loads every
  function; `none` loads only on demand. Outside `all`, at most three encoder
  and three CFM functions stay loaded; the least recently used one that no
  running call holds and no sentence (or streamed chunk) still ahead in the
  current request needs is released first. A sentence's widths stop being
  protected once it has acquired its models, so a request whose sentences need
  more widths than that still gets each one, a finished sentence's width
  making room for a later, wider one.
- **Waiting** (`CoremlOptions::wait`, `--coreml-wait`): `none` (default) never
  blocks, except for a bounded wait when this host loaded the function quickly
  before (a warm hint, kept in `cache_dir`): the call waits while the load
  should finish within the sentence's estimated Metal time, never longer. A
  hinted load that runs past 1.5x its usual time marks the hint stale for 24
  hours, so a cold compile is never waited on twice. `construct` makes the
  constructor wait for its construction group (`{prewarm: all, wait:
  construct}` loads all 15 functions first; `tts-cli` waits once its S3Gen
  weights are loaded, since a generated stage prepares from them); `call`
  makes every call wait for its functions when none loaded covers it. `Engine::coreml_wait()`,
  `coreml_prewarm()`, `coreml_construction()` and `coreml_status()`
  (`--coreml-status-json PATH`; `-` is stdout, refused with `--out -`, and a
  path naming the `--out` file is refused) expose the same; the status
  carries the construction group's result as `construction`. Without a
  sidecar in use (Core ML off, absent or not built) a group is empty and
  succeeds with `nothing_to_prepare`: `coreml_wait()` returns true at once,
  and an Engine constructed that way never loads a function later. A
  sidecar that lists no usable function makes every group fail with its
  diagnostic.
- **Cache directory** (`CoremlOptions::cache_dir`, `QVAC_COREML_CACHE_DIR`,
  `--coreml-cache-dir`): where warm hints and generated sidecars live. Without
  one there are no hints, hence no bounded wait and no hinted widths at
  construction, and nothing is generated; `tts-cli` defaults to
  `~/Library/Application Support/qvac-speech/coreml`.
- **Compute units** (`CoremlOptions::compute_units`,
  `CHATTERBOX_COREML_COMPUTE_UNITS`, `--coreml-compute-units`): `cpu_and_ane`
  (default), `all`, `cpu_and_gpu` or `cpu_only`; `cpu_and_ane` measured fastest
  for every stage and keeps the GPU for T3.
- **Off and strict** (`CoremlOptions::use`, `--coreml-use`): `off` (or
  `CHATTERBOX_COREML_DISABLE`) keeps every stage on ggml; `require` (or
  `CHATTERBOX_COREML_STRICT`) waits like `call` and makes a sidecar that cannot
  serve a call (failed load or prediction, an input past the widest function,
  a sidecar that lists no usable function) an error instead of a fallback. The
  older `EngineOptions::coreml_compute_units` / `coreml_strict` and
  `s3gen_synthesize_opts::coreml_compute_units` / `coreml_strict` /
  `coreml_disabled` remain as aliases that fill unset fields: an explicit
  `use` always wins over them (only `CHATTERBOX_COREML_DISABLE` overrides it).
- **Failures.** Before each prediction every input and output shape the
  sidecar declares is checked against what the call packs. A function that
  declares another shape (an incompatible export, or the other variant's
  sidecar) or fails a prediction is retired for the process and ggml takes
  over. The CFM trajectory never mixes backends: a failure at any Euler step
  restores the initial noise and integrates every step again on ggml (no step
  draws random numbers, so the result equals a whole ggml integration).
- **Destruction never waits**: dropping an Engine cancels its unstarted loads;
  a started one finishes in the background (a Neural Engine compile cannot be
  interrupted) and only records its warm hint.

`SynthesisResult::s3gen_backend` reports `ggml`, the sidecar label
(`coreml-ane`, ...) when every stage of the call ran on Core ML, or `mixed`.

#### Sentence overlap

When a sentence's plan holds Core ML CFM and HiFT models on `cpu_and_ane`, its
S3Gen leaves the GPU to T3, so the batch path vocodes sentence *i* on a worker
thread while T3 decodes sentence *i + 1* (`Engine` with `max_sentence_chars`;
`tts-cli`, whose default 180 splits, prefetches the next sentence's T3 instead).
The decision is made per sentence from the models it acquired: a sentence
whose CFM or HiFT runs on ggml (or on units that may use the GPU) renders
inline, as the two would only contend. A Core ML failure during the overlap
does not run ggml while T3 may hold the GPU: the sentence is handed back and
rendered again on the dispatching thread once the next sentence's T3 has
finished (`tts-cli` waits for its prefetched T3 first), on the same plan with
the failed stage on ggml (CFM from the sentence's own initial noise, never on
another width) and the other stages on their models. With the encoder alone on Metal, overlapped T3 measured
about 9 % slower on Turbo.

#### First use and the plan cache

The Neural Engine compiles each function on its first load (3-4 s per encoder
function, 20-30 s per CFM function, about 10 s for HiFT on an M2; about 200 s
for all 15 functions, in the background). The compiled plan is cached by the
OS under a key that includes the sidecar's **path** and the host binary's
code-signing identifier (for ad-hoc-signed binaries, the executable's name),
so moving or copying the sidecars, or running them from a differently named
binary, compiles again. The per-executable
`~/Library/Caches/<identifier>/com.apple.e5rt.e5bundlecache` directory holds
only the CPU and GPU bundles; the Neural Engine cache cannot be inspected or
cleared from there. After that, a function loads in 0.1 to 1.5 s per process,
growing with the whole multi-function program (a seven-width CFM function about
1.1 s, a three-width one 0.5 s).

**Width set.** The exporter keeps seven widths by default. Three widths
(`--frames 512,1024,1536`) cut the cold compile of all functions about 2.5x
(Turbo 201 s to 78 s, Multilingual 236 s to 98 s) and halve each CFM load,
but long Multilingual sentences then pad to 1536 frames and warm synthesis
loses about 9 % (Turbo) and 6 % (Multilingual), which takes Multilingual below
a 30 % gain over Metal. See [`docs/COREML-LOAD-TIME.md`](../../docs/COREML-LOAD-TIME.md)
for the measurements.

Measured on an Apple M2 (macOS 15.7, 10-core GPU), `q8_0` T3 and S3Gen, the
built-in voice, seed 42, `tts-cli` with the benchmark prompt (three sentences
split into two segments), median of three warm runs with compiled sidecars,
same binary with and without `CHATTERBOX_COREML_DISABLE`:

| Model | Path | T3 | S3Gen (2 segments) | Synthesis | RTF | Process wall |
|---|---|--:|--:|--:|--:|--:|
| Turbo | Metal | 3.00 s | 1.75 s | 4.73 s | 0.49 | 5.70 s |
| Turbo | Core ML | 2.66 s | 0.72 s (overlapped) | **2.91 s** | **0.30** | 3.68 s |
| Multilingual | Metal | 5.06 s | 3.57 s | 8.63 s | 1.04 | 9.23 s |
| Multilingual | Core ML | 5.22 s | 1.73 s (overlapped) | **5.87 s** | **0.70** | 6.68 s |

Synthesis takes 39% (Turbo) and 32% (Multilingual) less time, 1.63x and 1.47x
the Metal throughput. Per stage, the Turbo encoder takes 47-60 ms against
55-84 ms on Metal, a CFM step 45-57 ms against 89-140 ms, and HiFT 87-190 ms
against 368-798 ms; the Multilingual CFM step (CFG pair) takes 55-81 ms against
105-155 ms. Through `Engine` (`max_sentence_chars = 180`, median of four calls on one
Engine) the same prompt takes 3.08 s against 4.49 s for Turbo (31% less) and
5.66 s against 8.40 s for Multilingual (33% less): T3 runs a few percent slower
while the Neural Engine vocodes the previous sentence, as both share memory
bandwidth. Streaming Turbo (`--stream-chunk-tokens 25`) delivers its first
chunk after 1.94 s against 2.53 s and finishes in 4.58 s against 6.38 s. A
single sentence has nothing to overlap: there the gain is the S3Gen time alone
(Turbo 0.59 s to 0.25 s, Multilingual 1.32 s to 0.65 s on the last sentence
above).

Accuracy against ggml (Metal) on the same `q8_0` GGUF and tokens
(`test-chatterbox-coreml --stages-fixture`: each sidecar alone, then all
three):

| Model | Encoder `mu` | CFM mel | HiFT waveform | All three, mel |
|---|--:|--:|--:|--:|
| Turbo | 0.999992 | 0.999976 | 0.999894 | 0.999973 |
| Multilingual | 0.999990 | 0.999981 | 0.999609 | 0.999980 |

(cosine similarity; the gates are 0.9999, 0.999, 0.995 and 0.999). On the
benchmark prompt the Multilingual HiFT alone reproduces the Metal waveform at
cosine 0.99992 (37 dB SNR). Whisper `tiny` transcribes the Metal and
Core ML outputs of the benchmark prompt identically for both models and for
seeds 1-4; `base.en` heard one word differently on one Multilingual run.

When Core ML is compiled in and any prebuilt S3Gen sidecar is enabled,
`fit_params` returns `FitStatus::Error` with reason
`coreml-memory-estimate-unavailable`: the native projection cannot account for
resident Core ML models and prediction buffers. Generated sidecars are
projected (`FitResult::coreml`, route `generate`): fit adds the templates'
Core ML envelope to the ggml projection, which keeps its residency because
ggml serves every stage until its sidecar is ready. The envelope is every
generated stage's resident part (its weights, twice its functions' I/O and
its measured workspace) plus the largest stage transient (a preparation, or a
function's load and warm-up). The Neural Engine keeps a copy of a CFM
function's weights per loaded function, so CFM charges three copies (the
resident cap), or all seven with `prewarm: all`; the encoder's functions share
theirs. A generated CFM stage also charges, once, the rollback copy of its
initial noise that its Core ML integration keeps (`[80, 1536]` float32). With
`coreml.memory_budget_bytes` a generated route compares every verdict against
`min(free, budget)`, and when only the ggml projection fits the budget the
Engine resolves `use = off` (`coreml.disabled_reason` is `memory`); without a
generated route the budget leaves today's ggml verdict alone. The Engine
measures fit for this only when a stage generates and a budget is set, after
its backend configuration. Beside a prebuilt sidecar (whose memory fit does
not price, so its route is `prebuilt`) the generated stages are still held to
the budget: their envelope over the ggml projection decides the same
memory-degrade. `tts-cli --coreml-memory-budget-mib` applies the same
decision before any sidecar slot is made: with `--model` on fit's T3 and
S3Gen projection, and on speech tokens alone (`--s3gen-gguf` with
`--tokens-file`) on the projection of that one S3Gen call on the S3Gen
backend; a degraded run prints `memory-degrade` and every stage runs on
ggml. `chatterbox-fit-params` takes the same `--coreml-*` options as
`tts-cli` and its JSON reports `coreml` (route, fits, bytes, validated,
disabledReason) and `ggmlOnly`; on an error (status 2, for instance
`coreml-memory-estimate-unavailable`) neither was assessed and both `fits`
are `null`. The
verdict depends only on the sidecars' presence, the templates' match and the
options, never on what has loaded or been generated, so it is the same before
and after the first load. `FitOptions::coreml.use = off` or
`CHATTERBOX_COREML_DISABLE=1` restores the ggml projection unchanged.

`test-chatterbox-coreml` covers the options and their aliases, naming,
function selection, the HiFT window plan, call shapes and the Metal estimate,
the CFM rollback with stand-in steps and the fit verdict (including `use =
off`) without models; `test/test_export_chatterbox_coreml.py` checks the
rebuild on random weights (padding equivalence, the window walk against a
whole decode, the respelled convolutions and Snake). Both fixtures below load
tiny sidecars from `test/prepare_chatterbox_coreml_shape_fixture.py`
(`CHATTERBOX_COREML_TEST_SHAPES`): `test-chatterbox-coreml-shapes` checks that
one declaring any feature larger than the runtime packs it is rejected before
prediction, and `test-chatterbox-coreml-pending` drives background loading on
multi-width sidecars: a call while its functions load runs on ggml without
blocking, a ready short width and a pending long one, a call longer than
predicted, a ready wider function serving a narrower call, the call's own
width loading right after the one in flight, a stale hint never holding a call
past its deadline, retirement, the resident cap keeping held and predicted
widths, four sentences of ascending widths all served under `use = require`, a
ready covering function serving `wait = call` and `use = require`
without waiting, a lone unusable sidecar refused under `require`, `prewarm`
`none` and `minimal` loading nothing ahead of a call, and destruction
mid-load returning in under 100 ms.
`test-chatterbox-coreml-stages` reads `CHATTERBOX_COREML_TEST_S3GEN` (an S3Gen
GGUF with its exported sidecars); `test-chatterbox-coreml-engine` also reads
`CHATTERBOX_COREML_TEST_T3` and checks the `Engine` sentence overlap (PCM
identical to the segments synthesized one call at a time and crossfaded in
order, the aggregated backend, cancellation mid-request, strict mode, a
failure on the worker handed back and rendered again after the next T3 with
CFM on ggml), the real CFM rollback and a handed-back call's replay equal to a
ggml run, two Engines owning separate slots, and fit on the real GGUFs
(`use = off` projecting exactly the sidecar-free bytes; the enabled verdict
unchanged by loads). `test-chatterbox-coreml-engine-slow-load` (`--slow-load`, also
`CHATTERBOX_COREML_TEST_CLI`, a `tts-cli`) delays every load and checks that the
first synthesis, through the `Engine` and through `tts-cli`, equals a `use =
off` run sample for sample, that later calls run on Core ML, and that
`tts-cli` renders a sentence handed back by a failing CFM prediction again
only after the next sentence's T3. `test-chatterbox-coreml-streaming`
(`--streaming-fixture`, the same two GGUFs) streams through the `Engine` with
every load held until the first chunk's callback, which releases them: the
first chunk runs on ggml, marked pending, and equals a `use = off` stream's
first chunk; every later chunk runs on Core ML on the plan it acquires; the
request aggregates as `mixed` with `coreml_pending` set; only the final chunk
is `is_last`; and a stream once everything loaded has nothing pending. Each
reports a skip without its inputs. The macOS CI lane runs the exporter, shape and pending
checks, and the engine fixtures on staged Turbo GGUFs.

### Adreno OpenCL

ggml-opencl declines `FLASH_ATTN_EXT` on Adreno (its kernels miscompute some
inputs there unless `GGML_OPENCL_FA_ADRENO=1`), so T3 builds its attention
from score and value products and a masked softmax wherever the backend
declines the fused node; before, the scheduler ran every T3 attention on the
CPU and copied the KV cache across on every step. On Adreno, the Multilingual
cond+uncond pair also runs its weight products without batch broadcasting
(ggml-opencl dequantized each quantized weight to F16 for a broadcast
product): the prompt as one flattened product, each decode step as one
matrix-vector product per half. `test-attention-fallback` pins the unfused
form to `ggml_flash_attn_ext`. T3 decode on a Galaxy S25 (Adreno 830, `q4_0`,
one sentence):

| T3 | Before | After | CPU (6 threads) |
|---|--:|--:|--:|
| Turbo, 70 tokens | 3.9 s | 1.3 s | 1.6 s |
| Multilingual, 61 tokens | 134 s | 1.9 s | 1.4 s |

`test-t3-backend-logits` against the CPU over the same teacher-forced tokens:
Turbo min cosine 0.99985 with 24 of 25 argmaxes equal, Multilingual 0.99914
with 47 of 50. The S3Gen CFM keeps its flash attention on OpenCL, whose
output matches the CPU's (mel rel 2.3e-6 on the `f32` tier). The
Multilingual F32 KV cache at the GGUF's context (1.44 GB per tensor) still
exceeds OpenCL's 1 GB allocation limit on Adreno: cap `n_ctx` (e.g. 1200) or
use the `f16` cache.

### Snapdragon Hexagon NPU

Chatterbox Turbo and Multilingual run on the Snapdragon Hexagon NPU (HTP0;
measured on a Galaxy S25, Snapdragon 8 Elite, Hexagon v79) when it is requested
explicitly: `EngineOptions::backend = "hexagon"` or `--backend hexagon` on
`tts-cli` and `chatterbox-fit-params`. There is no fallback: construction fails
when HTP0 is missing, and the automatic `--n-gpu-layers` walk never selects it.
T3 (the prompt and every decode step) and S3Gen (encoder, CFM, F0 predictor,
STFT and HiFT) run on the NPU. With a reference WAV, the S3Tokenizer and
CAM++ stay on the CPU, as the voice encoder does on every backend. Weights go
into the Hexagon repack buffer type; HTP multiplies only `f32`, `f16`, `q8_0`
and `q4_0` weights, so a T3 or S3Gen GGUF holding another type is refused at
load. It needs a fabric ggml build with the Hexagon `COL2IM_1D`,
F16 `IM2COL`, flash attention (F32 and F16 keys and values), sin, cos and
leaky ReLU kernels (measured at `a6122941`).

On Hexagon every S3Gen graph is checked against the operations HTP reports it
can run (support depends on shapes, e.g. flash attention past its VTCM budget)
and goes through the `[backend, CPU]` scheduler when one is missing; other
backends keep that check for HiFT only, as before. Four Hexagon forms keep the
whole pipeline on the NPU:

- **HiFT upsamplers and iSTFT.** HTP has no transposed convolution, so each
  runs as one GEMM into columns plus `ggml_col2im_1d`
  (`conv_transpose_1d_columns`), pinned to `ggml_conv_transpose_1d` by
  `test-conv-columns`.
- **F16 convolution columns.** HTP has no fast F32 `im2col`, and HMX
  multiplies in F16 regardless, so convolutions whose kernel sits on the NPU
  take F16 columns. HiFT on 36 s of audio drops from 13.5 to 4.2 s. The
  batched (classifier-free-guidance) CFM convolutions keep F32 columns: HTP's
  batched F16 `im2col` is slower than its F32 one.
- **F16 K/V CFM attention.** HTP runs F32 flash attention on HVX; F16 keys
  and values move it onto HMX, 15x faster (7.1 to 0.47 s of attention over
  the 2,306-frame CFM of a 36 s clip). On `f32` S3Gen weights the first CFM
  step's velocity then differs from the CPU's by at most 0.27 (cosine
  0.999996) instead of 0.058; the `q4_0` tier itself moves it by up to 5.1
  from the `f32` weights, identically on the CPU and on the NPU.
- **F16 T3 KV cache.** The DSP maps at most 3.2 GB of buffers per batch of
  operations. The Multilingual F32 cache at the GGUF's context (2.9 GB for the
  cond+uncond pair) overflows it beside the weights, so every decode step
  remapped: 3.1 s of T3 for a 60-token sentence against 0.67 s with the F16
  cache. Hexagon therefore stores the cache as F16 whatever
  `kv_cache_type` requests (Turbo 0.77 GB, Multilingual 1.44 GB).

The conformer encoder keeps its unfused relative-position attention (an F16
mask drifts it past the WAV quality gate; see §3.25 of the
[port archive](history/chatterbox-port.md)), whose F32 score and value
products run on HVX. On a single 36 s segment it takes 5.2 s on the NPU
against 2.4 s on the CPU, so split long text into sentences
(`EngineOptions::max_sentence_chars`, the CLI's default 180).

Accuracy against the CPU on the same GGUF (the CPU and the NPU run different
quantized-matmul paths, so the residual is larger at `q4_0` than at `f32`):

| Check | Result | Gate |
|---|---|---|
| `test-s3gen-agreement-hexagon`, Turbo S3Gen `f32`, 900 tokens | mel rel 4.0e-3, waveform rms ratio 0.056 | 2e-2, 0.15 |
| `test-s3gen-agreement-hexagon-q4_0`, 900 tokens | mel rel 3.2e-2, rms ratio 0.177 | 5e-2, 0.5 |
| Multilingual S3Gen `q4_0`, 900 tokens, 10 CFG steps | mel cosine 0.99998; max abs 1.9, above 1.0 on four of 1,806 frames | (noise of the tier, above) |
| `test-t3-backend-logits-turbo-hexagon` (`q4_0`, prompt + 24 teacher-forced steps) | min cosine 0.99980, argmax 25/25 | 0.995, 0.75 |
| `test-t3-backend-logits-mtl-hexagon` (`q4_0`, cond and uncond) | min cosine 0.99792, argmax 48/50 | 0.995, 0.75 |
| `test-chatterbox-parity-mtl-hexagon` (`q4_0`, greedy) | token counts within 4.3% | duration 1.35x |

Whisper `small.en` transcribes the NPU's Turbo, Multilingual, JFK-cloned and
streamed Multilingual outputs verbatim. Greedy Turbo decoding (`top_k = 1`)
misses the stop token on some sentences on every backend: over 12 sentences
the `q8_0` T3 ran on to the limit for the same three on the CPU and on the
NPU, and the `q4_0` T3 for two on each (different ones). Requesting F32
products for the Hexagon prompt removed one of them at three times the
prefill cost, so the prompt keeps HMX. With the default sampling (seed 42) all
12 sentences stopped on both the CPU and the NPU (at most 87 and 84 tokens).

Speed on the Galaxy S25 (registry `q4_0` T3 and S3Gen, built-in voice,
seed 42, `tts-cli`, each run started at thermal status 0, median of two runs;
inference only, model load excluded). The short text is "The quick brown fox
jumps over the lazy dog."; the paragraph is three sentences (62 words),
synthesised sentence by sentence. The OpenCL Multilingual rows cap the context
at 1,200 (see Adreno OpenCL above):

| Model | Text | Backend | Tokens | T3 | S3Gen (encoder / CFM / HiFT) | Audio | RTF |
|---|---|---|--:|--:|--:|--:|--:|
| Turbo | short | CPU (6 threads) | 69 | 1.73 s | 3.59 s (0.38 s / 2.04 s / 1.16 s) | 2.9 s | 1.85 |
| Turbo | short | OpenCL (Adreno 830) | 70 | 1.28 s | 1.41 s (0.15 s / 0.86 s / 0.40 s) | 2.9 s | 0.92 |
| Turbo | short | Hexagon | 73 | 0.55 s | 0.95 s (0.33 s / 0.29 s / 0.33 s) | 3.0 s | 0.49 |
| Turbo | paragraph | CPU (6 threads) | 427 | 8.51 s | 23.37 s (2.09 s / 11.90 s / 9.37 s) | 17.4 s | 1.83 |
| Turbo | paragraph | OpenCL (Adreno 830) | 422 | 8.16 s | 5.67 s (0.72 s / 2.77 s / 2.15 s) | 17.2 s | 0.80 |
| Turbo | paragraph | Hexagon | 454 | 3.39 s | 4.61 s (1.48 s / 1.11 s / 2.01 s) | 18.5 s | 0.43 |
| Multilingual | short | CPU (6 threads) | 61 | 1.44 s | 14.01 s (0.25 s / 12.57 s / 1.19 s) | 2.6 s | 6.04 |
| Multilingual | short | OpenCL (Adreno 830) | 61 | 1.90 s | 4.55 s (0.10 s / 4.08 s / 0.37 s) | 2.6 s | 2.52 |
| Multilingual | short | Hexagon | 60 | 0.66 s | 2.92 s (0.15 s / 2.47 s / 0.29 s) | 2.5 s | 1.42 |
| Multilingual | paragraph | CPU (6 threads) | 352 | 14.48 s | 91.79 s (1.97 s / 80.51 s / 9.30 s) | 14.4 s | 7.36 |
| Multilingual | paragraph | OpenCL (Adreno 830) | 346 | 12.06 s | 18.76 s (0.39 s / 16.52 s / 1.83 s) | 14.2 s | 2.17 |
| Multilingual | paragraph | Hexagon | 365 | 4.23 s | 12.01 s (0.75 s / 9.61 s / 1.64 s) | 15.0 s | 1.09 |

On the paragraph the NPU runs Turbo faster than real time, at RTF 0.43 (4.3x
the CPU, 1.9x OpenCL), and Multilingual close to it, at 1.09 (6.8x the CPU,
2.0x OpenCL). The Multilingual CFM dominates there: ten Euler steps of the
cond+uncond pair at about 250 ms each for a short sentence, a quarter of it
attention; its batched convolutions keep F32 columns (see above).

---
