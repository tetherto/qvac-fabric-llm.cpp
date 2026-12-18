# parakeet engine: models and conversion

Part of the [parakeet engine documentation](../README.md).

## Acquisition by family

Commands in this guide run from the repository root unless a section explicitly
selects the engine directory. Install the selected model's conversion
dependencies before running its converter.

| Family | Acquisition | Runtime artifact |
|---|---|---|
| Parakeet CTC / Unified RNN-T / TDT / EOU; IndicConformer; Sortformer v1/v2/v2.1 | `parakeet/scripts/download-all-models.sh`, then `convert-nemo-to-gguf.py` | Converted GGUF; IndicConformer defaults to CTC, with optional `--head rnnt` |
| Nemotron 3.5 ASR | `convert-nemo-to-gguf.py` with explicit `--hf-repo nvidia/nemotron-3.5-asr-streaming-0.6b` and checkpoint/output paths | Converted ASR GGUF |
| Nemotron 3 Diarization | `parakeet/scripts/download_nemotron_diarization.py` | Official pinned Q8_0 GGUF; optional source conversion is separate |
| MOSS-Transcribe-Diarize | Download the [Hugging Face checkpoint](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize), then [convert-moss-transcribe-to-gguf.py](moss-transcribe.md#convert) | Separate MOSS GGUF, API and CLI |
| TranscribePsy-250M-EU-sub | `parakeet/scripts/download-all-models.sh transcribepsy` | Published q8_0 GGUF; on Apple, the encoder-less GGUF with its Neural Engine encoder and decoder sidecars |
| TranscribePsy-250M-EU | Download the NeMo checkpoint, CAFE adapters and language gate, then convert all three into one GGUF | Full 25-language TDT model; `en`, `other` and `auto` routing |
| TranscribePsy2-0.6B, TranscribePsy2-250M-EU-sub | Download a published GGUF; for Clean Mode, add the adapter from the 0.6B NeMo checkpoint | Verbatim TDT GGUFs; [Clean Mode](#transcribepsy2) on the 0.6B model |

### TranscribePsy

The full [TranscribePsy-250M-EU](https://huggingface.co/qvac/TranscribePsy-250M-EU)
is separate from the published eight-language EU-sub model below. Its bare
trunk handles English; six CAFE adapters handle non-English speech. The
language gate selects between them when the caller does not know which route
to use. Convert the checkpoint, adapters and gate together:

```bash
hf download qvac/TranscribePsy-250M-EU \
  TranscribePsy-250M-EU.nemo adapters.safetensors language_gate.safetensors \
  --local-dir parakeet/models
python parakeet/scripts/convert-nemo-to-gguf.py \
  --ckpt parakeet/models/TranscribePsy-250M-EU.nemo \
  --hf-repo qvac/TranscribePsy-250M-EU \
  --eu-adapters parakeet/models/adapters.safetensors \
  --eu-gate parakeet/models/language_gate.safetensors \
  --out parakeet/models/transcribepsy-250m-eu.gguf --quant q8_0 \
  --description "TranscribePsy-250M-EU, FastConformer-TDT speech recognition (Apache-2.0)" \
  --long-form-window-sec 60 --long-form-overlap 0.25
```

For full-EU Core ML export, run the same conversion with `--quant f16` and
`--out parakeet/models/transcribepsy-250m-eu.f16.gguf` instead. The Q8_0
command above does not produce that F16 file. The
[Core ML guide](transcribepsy-eu-coreml.md#export-and-deployment) includes the
complete F16 conversion and macOS/Xcode prerequisites, and recommends FP16
encoders/decoder as the baseline, with six-bit encoders as a size-saving option.

Use `--language en` for known English, `--language other` for known non-English,
or `--language auto` (also the default) to run the gate on the first 20 seconds
before transcription. `EngineOptions::language` accepts the same values for
this model. The gate and adapters are embedded in the GGUF; no extra files are
needed at inference time. CPU, Metal and Vulkan/Android handle both routes. Full-EU Core ML sidecars accelerate both routes
and the gate encoder on macOS/iOS; [export the matching full-EU sidecars](transcribepsy-eu-coreml.md).
EU-sub sidecars do not contain this model's adapters and are rejected for full EU.

Full-EU conversion defaults to TranscribePsy provenance with the Apache-2.0
license and a 60-second long-form window with 25% overlap. The explicit options
above also make those settings visible in the conversion command. Older full-EU
GGUFs with a generic description use the same window default through their model
variant; explicit model hints and caller window options take precedence.

Across all backends, full-EU callback and push streaming default to 2000 ms
chunks when `StreamingOptions::chunk_ms = 0`; explicit positive chunk sizes
are preserved. Auto push streams buffer the initial 20 seconds for routing, or
route shorter streams on `finalize()`. Known `en`/`other` streams emit without
that gate delay. See the [streaming API](api.md).

```bash
build-parakeet/parakeet --model parakeet/models/transcribepsy-250m-eu.gguf \
  --wav parakeet/test/samples/fr-multipiece-16k.wav --language auto
```

[TranscribePsy-250M-EU-sub](https://huggingface.co/qvac/TranscribePsy-250M-EU-sub)
is a 254M FastConformer-TDT distilled from Parakeet-TDT-0.6B-v3 for Dutch,
English, French, German, Italian, Polish, Portuguese and Spanish. It is
published ready to run, so there is nothing to convert; the engine recognises
it and transcribes long recordings with the 60 s / 25 % windows the research
team validated unless the caller asks for a window (a re-export can state the
window itself with the converter's `--long-form-window-sec 60
--long-form-overlap 0.25`):

```bash
parakeet/scripts/download-all-models.sh transcribepsy

build-parakeet/parakeet \
  --model parakeet/models/transcribepsy-250m-eu-sub.gguf \
  --wav parakeet/test/samples/jfk.wav --threads 6
```

On a Snapdragon device the same GGUF runs on the Hexagon NPU with
`--backend hexagon`: encoder and TDT decoder on HTP0, the same transcript as
the CPU, and a 191 s recording 3.3 times faster than on the phone's CPU (see
[Hexagon NPU](backends.md#hexagon-npu)).

The selector also downloads the Core ML distribution: a 17 MB GGUF that holds
the vocabulary, the mel filterbank, the decoder weights and the configuration
but no encoder weights, plus `transcribepsy-250m-eu-sub-coreml-encoder.mlmodelc`
and `transcribepsy-250m-eu-sub-coreml-decoder.mlmodelc`. The three stay in one
directory under these names; the engine finds the sidecars next to the GGUF.
That GGUF loads only on an Apple build with `PARAKEET_COREML=ON` and its encoder
sidecar present; anywhere else it fails with a message saying so. See
[Neural Engine sidecars](backends.md#neural-engine-fixed-window-encoder-and-tdt-decoder-sidecars).

The published GGUF is a direct conversion of the NeMo checkpoint, reproduced
byte for byte with `--description`, which replaces the converter's default
`general.description` text:

```bash
hf download qvac/TranscribePsy-250M-EU-sub TranscribePsy-250M-EU-sub.nemo \
  --local-dir parakeet/models
python parakeet/scripts/convert-nemo-to-gguf.py \
  --ckpt parakeet/models/TranscribePsy-250M-EU-sub.nemo \
  --out  parakeet/models/transcribepsy-250m-eu-sub.gguf --quant q8_0 \
  --description "TranscribePsy-250M-EU-sub, FastConformer-TDT speech recognition"
```

To produce the encoder-less EU-sub GGUF for Core ML deployment, export the
encoder and decoder sidecars from the full GGUF first, then strip its encoder
tensors:

```bash
python parakeet/scripts/strip-encoder-gguf.py \
  --gguf parakeet/models/transcribepsy-250m-eu-sub.gguf \
  --out parakeet/models/transcribepsy-250m-eu-sub-coreml.gguf
```

This preserves metadata and the retained tensor bytes, including quantized
weights, while removing every `encoder.*` tensor. It refuses an existing output.
Deploy the result beside sidecars named
`transcribepsy-250m-eu-sub-coreml-encoder.mlmodelc` and
`transcribepsy-250m-eu-sub-coreml-decoder.mlmodelc`. Export those names explicitly
or rename the compiled directories after export. The stripped file requires its
Core ML encoder and cannot fall back to a native encoder.

### TranscribePsy2

[TranscribePsy2-0.6B](https://huggingface.co/qvac/TranscribePsy2-0.6B) has the
architecture of Parakeet-TDT-0.6B-v3 and its 25 languages;
[TranscribePsy2-250M-EU-sub](https://huggingface.co/qvac/TranscribePsy2-250M-EU-sub)
has the architecture of TranscribePsy-250M-EU-sub and its eight languages. Both
are published as ready-made GGUFs
([0.6B](https://huggingface.co/qvac/TranscribePsy2-0.6B-ggufs),
[250M](https://huggingface.co/qvac/TranscribePsy2-250M-EU-sub-ggufs)) that load
as TDT models, use the 60 s / 25 % long-form windows, and stream from 2-second
push chunks:

```bash
hf download qvac/TranscribePsy2-0.6B-ggufs transcribepsy2-0.6b-q8_0.gguf \
  --local-dir parakeet/models
build-parakeet/parakeet --model parakeet/models/transcribepsy2-0.6b-q8_0.gguf \
  --wav parakeet/test/samples/jfk.wav
```

The published GGUFs transcribe verbatim. The 0.6B NeMo checkpoint also carries
**Clean Mode**: a rank-32 low-rank adapter on eleven matrices of each encoder
layer plus two decoder vectors (27.5 M parameters), which writes edited text
without fillers, repeated words and false starts. The converter's
`--clean-mode` chooses what a GGUF does with it:

| `--clean-mode` | GGUF | Transcribes |
|---|---|---|
| `omit` (default) | Verbatim weights only; reproduces the published GGUFs byte for byte | Verbatim |
| `embed` | Verbatim weights plus the adapter as `clean.*` tensors (53 MiB at any quantization) | Verbatim by default, Clean Mode with `--clean-mode` |
| `fold` | The adapter added into the weights; same size as `omit` | Clean Mode only |

```bash
hf download qvac/TranscribePsy2-0.6B TranscribePsy2-0.6B.nemo --local-dir parakeet/models
python parakeet/scripts/convert-nemo-to-gguf.py \
  --ckpt parakeet/models/TranscribePsy2-0.6B.nemo \
  --out  parakeet/models/transcribepsy2-0.6b-cleanmode.q8_0.gguf --quant q8_0 \
  --description "TranscribePsy2-0.6B" --clean-mode embed
build-parakeet/parakeet --model parakeet/models/transcribepsy2-0.6b-cleanmode.q8_0.gguf \
  --wav parakeet/test/samples/jfk.wav --clean-mode
```

`add-clean-mode-gguf.py` adds the adapter to a GGUF that already exists, copying
its metadata and tensors unchanged, so a published quantization (the
importance-matrix ones included) gains Clean Mode without being quantized again:

```bash
python parakeet/scripts/add-clean-mode-gguf.py \
  --gguf parakeet/models/transcribepsy2-0.6b-q4_0-imat.gguf \
  --ckpt parakeet/models/TranscribePsy2-0.6B.nemo \
  --out  parakeet/models/transcribepsy2-0.6b-cleanmode-q4_0-imat.gguf
```

An embedded adapter is stored as `clean.blk.<layer>.<site>.down` and `.up`
(F16, `up` already scaled by alpha / rank) with the keys
`parakeet.clean_mode.rank` and `parakeet.clean_mode.alpha`, and the two decoder
biases as `clean.tdt.predict.lstm.0.b_ih` and `clean.tdt.joint.pred.bias`. The
engine binds a pair for all eleven sites of every encoder layer and checks each
pair against its weight and the declared rank, and each bias against the one it
replaces, so `embed` and `add-clean-mode-gguf.py` refuse an adapter that leaves
a site out (`fold` still accepts one). The engine adds the low-rank term in the encoder graph, so the result is the same
for every quantization of the base weights, and an f16 `embed` GGUF with Clean
Mode on transcribes exactly like the f16 `fold` GGUF. A verbatim load allocates
no memory for the adapter. Clean Mode is chosen when the model loads
(`--clean-mode`, `EngineOptions::clean_mode`, `FitOptions::clean_mode`), is
rejected for a GGUF without the adapter, and runs on ggml (checked on CPU and
Metal) or on [dual-mode Core ML sidecars](#clean-mode-on-core-ml). Leave it off
where an exact transcript matters.

#### TranscribePsy2 on Core ML

Both sizes take the
[Neural Engine fixed-window encoder and TDT decoder sidecars](backends.md#neural-engine-fixed-window-encoder-and-tdt-decoder-sidecars).
Export them from an f16 GGUF (the published one for 0.6B; convert the NeMo
checkpoint with `--quant f16` for 250M-EU-sub) and put them next to any
quantization of the same model: `transcribepsy2-0.6b-q8_0.gguf` and
`transcribepsy2-0.6b-q4_0-imat.gguf` both resolve to
`transcribepsy2-0.6b-encoder.mlmodelc` and `transcribepsy2-0.6b-decoder.mlmodelc`.

```bash
python parakeet/scripts/export-encoder-coreml-ane.py \
  --gguf parakeet/models/transcribepsy2-0.6b-f16.gguf \
  --out  parakeet/models/transcribepsy2-0.6b-encoder.mlpackage \
  --compile-dir parakeet/models --palettize-workers 8 --check
python parakeet/scripts/export-decoder-coreml-ane.py \
  --gguf parakeet/models/transcribepsy2-0.6b-f16.gguf \
  --out  parakeet/models/transcribepsy2-0.6b-decoder.mlpackage \
  --compile-dir parakeet/models --nbits-out 6 --check
```

Both exports place every operation on the Neural Engine (1489 of 1489 encoder
operations for either size). The 6-bit encoder is 440 MiB for 0.6B and 179 MiB
for 250M-EU-sub; the decoders are 9 MiB and 7 MiB. `strip-encoder-gguf.py` turns
the q8_0 GGUF into the 20 MiB encoder-less file that goes with them, and the
[measurements](performance.md#transcribepsy2-on-the-apple-neural-engine-2026-12)
give speed, memory and agreement with the ggml transcripts.

The single-input fixed export (`export-encoder-coreml.py --n-mel-frames 1501`)
also loads, but a TDT model tiles long audio only across a sidecar with a
validated seam context, so that export serves inputs up to 15 s and leaves
longer ones on ggml.

#### Clean Mode on Core ML

Exported with `--clean-mode` from an `embed` GGUF, each sidecar is a **dual-mode
bundle**: one compiled model with two functions, `main` (the verbatim graph,
which is what a verbatim load and an engine that predates Clean Mode run) and
`clean`. The file names do not change, so one GGUF with one encoder and one
decoder sidecar serves both modes, on Core ML as on ggml:

```bash
python parakeet/scripts/export-encoder-coreml-ane.py \
  --gguf parakeet/models/transcribepsy2-0.6b-cleanmode.f16.gguf \
  --out  parakeet/models/transcribepsy2-0.6b-cleanmode-encoder.mlpackage \
  --compile-dir parakeet/models --palettize-workers 8 --check --clean-mode
python parakeet/scripts/export-decoder-coreml-ane.py \
  --gguf parakeet/models/transcribepsy2-0.6b-cleanmode.f16.gguf \
  --out  parakeet/models/transcribepsy2-0.6b-cleanmode-decoder.mlpackage \
  --compile-dir parakeet/models --nbits-out 6 --check --clean-mode
```

The encoder's `clean` function keeps every verbatim convolution and adds the
low-rank pair beside it, as the ggml graph does, so the two functions share the
palettized base weights and the bundle stores them once; the pairs stay fp16.
The decoder's `clean` function differs only in the two adapted biases. For
TranscribePsy2-0.6B the dual-mode encoder is 506 MiB against 440 MiB verbatim
only, the decoder stays 9 MiB, and both functions of both bundles are placed
entirely on the Neural Engine (`--check` compares each function with the
reference encoder, verbatim and with the adapter folded in).
`strip-encoder-gguf.py` drops the encoder's low-rank pairs with the encoder and
keeps the two decoder biases, so the encoder-less GGUF still runs both modes.

With Clean Mode on, the engine loads a sidecar by its `clean` function and
treats a sidecar without one (a verbatim-only export) as absent: that stage
runs on ggml with the adapter, so the transcript is the cleaned-up one either
way. `coreml.use = require` then needs an encoder sidecar that has the function
next to the GGUF; without one the engine refuses to load and `fit_params`
answers `invalid-arguments`. `fit_params` applies the loader's test to each
sidecar: in Clean Mode it charges the encoder and the decoder sidecar only when
that bundle has the function, so a dual-mode decoder beside a verbatim-only
encoder is charged on its own (the engine loads it, although the lane decode
needs the encoder sidecar too). A dual-mode bundle needs macOS 15 or iOS 18,
the deployment target of the verbatim exports too; on an older OS neither the
engine nor `fit_params` counts a sidecar as serving Clean Mode.

`fit_params` also projects the encoder-less GGUF, in either mode, when the
metadata of the encoder sidecar next to it says the load would hand it the
encoder: Core ML enabled, an offline CTC, RNN-T or TDT model other than full
TranscribePsy EU, a sidecar that serves the mode and, for TDT, the fixed-window
Neural Engine export. The projection then holds no ggml encoder graph, charges
the sidecar's fp16 weights from the encoder geometry (the GGUF has no encoder
tensors to count), and sets `coreml.required`: there is no ggml route, so
`ggml_only_fits` is false and a memory budget never turns Core ML off. The
top-level verdict covers the ggml side, as for every prebuilt sidecar, and
`coreml.fits` is the one that includes the sidecars; its envelope is the
unmeasured default, about four times the 428 MB the 0.6B model was measured
at. Where the load would fail (no such sidecar, `use = off`, Clean Mode with a
verbatim-only encoder sidecar) the projection answers `model-unreadable`. The
[measurements](performance.md#transcribepsy2-on-the-apple-neural-engine-2026-12)
cover speed, memory and agreement with ggml Clean Mode.

A conversion can state the model's shortest validated push-stream chunk with
`--min-push-chunk-ms` (`parakeet.streaming.min_push_chunk_ms`); the published
TranscribePsy2 GGUFs are recognized by their description and need no re-export.

The converter reads the TDT durations from `model_defaults`, as NeMo's released
checkpoints keep them, or from `loss.tdt_kwargs` / `decoding`, where some
training configs keep them instead. The Core ML models are exported from the
GGUF with the Neural Engine exporters described in
[backends.md](backends.md#neural-engine-fixed-window-encoder-and-tdt-decoder-sidecars).

### Nemotron 3.5 ASR conversion

```bash
python parakeet/scripts/convert-nemo-to-gguf.py \
  --hf-repo nvidia/nemotron-3.5-asr-streaming-0.6b \
  --ckpt parakeet/models/nemotron-3.5-asr-streaming-0.6b.nemo \
  --out parakeet/models/nemotron-3.5-asr-streaming-0.6b.f16.gguf \
  --quant f16
```

If the checkpoint is absent, the converter downloads from the explicit HF
repository. Passing that repository prevents fallback to the CTC default.

## Models and conversion

The engine runs GGUF, not `.nemo`. `scripts/download-all-models.sh` downloads
NeMo archives for the CTC, Unified RNN-T, TDT, EOU, IndicConformer and
Sortformer v1/v2/v2.1 families only; those downloads must still be converted.
Nemotron and MOSS use the separate acquisition paths below.
Python is required only for conversion, Core ML export, and NeMo parity tooling;
runtime inference remains pure C++.

Create an isolated environment using a Python version supported by the selected
NeMo release:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch gguf numpy pyyaml soundfile librosa sentencepiece \
  "nemo_toolkit[asr]" huggingface_hub
```

Convert the downloaded checkpoint:

```bash
python parakeet/scripts/convert-nemo-to-gguf.py \
  --ckpt parakeet/models/parakeet-ctc-0.6b.nemo \
  --out parakeet/models/parakeet-ctc-0.6b.q8_0.gguf \
  --quant q8_0
```

The converter defaults to CTC 0.6B and `q8_0`. When `--out` is omitted, it
derives `models/parakeet-ctc-0.6b.<quant>.gguf` from `--quant`. For every other
checkpoint, pass an explicit `--ckpt`, `--hf-repo`, and `--out`; otherwise a
missing local checkpoint can cause the default CTC repository to be downloaded.
Keep the quantization in explicit filenames:

```text
<model>.q8_0.gguf
<model>.f16.gguf
```

Use f16 for numerical parity against NeMo references and q8_0 for normal runtime
fixtures. Small tensors or dimensions unsuitable for block quantization remain
f16. Hybrid RNNT+CTC checkpoints export their CTC branch by default; pass
`--head rnnt` to export the Transducer branch instead. RNN-T conversion rejects
checkpoints whose joint output is not exactly vocabulary plus blank, preventing
a duration-bearing TDT head from being mislabeled as plain RNN-T.

Recorded CTC 0.6B quantization results on an M4 Air CPU:

| Quantization | Size | 20-second encoder | 11-second encoder | Transcript |
|---|---:|---:|---:|---|
| f32 | 2.4 GiB | n/a | n/a | exact |
| f16 | 1.3 GiB | 1221 ms | ~680 ms | bit-equal |
| q8_0 | 697 MiB | 839 ms | 460 ms | bit-equal |
| q5_0 | 453 MiB | 1475 ms | ~650 ms | bit-equal |
| q4_0 | 372 MiB | 1080 ms | 595 ms | bit-equal |

For the NeMo families covered by `scripts/download-all-models.sh`, the
script fetches the archive (including the AI4Bharat IndicConformer hybrid) and
`scripts/convert-nemo-to-gguf.py` converts it to GGUF. The downloader also caches
a forward-looking TDT+CTC checkpoint; downloading it does not establish support. The IndicConformer conversion emits the per-language
token ranges the run-time `--language` selection needs:

```bash
python parakeet/scripts/convert-nemo-to-gguf.py \
  --ckpt parakeet/models/indicconformer_stt_multi_hybrid_rnnt_600m.nemo \
  --out parakeet/models/indic-conformer-600m-multilingual.q8_0.gguf \
  --quant q8_0
```

To select the same checkpoint's RNN-T branch, add `--head rnnt` and use a
distinct output filename. The auxiliary `ctc_decoder.*` tensors are then
ignored.

## Nemotron 3 Diarization

The commands in this section run from `parakeet` (`cd parakeet`).

Nemotron 3 Diarization loads NVIDIA's official `Nemotron-3-Diarization.q8_0.gguf`
directly. Use it with `--model` for standalone diarization or
`--diarization-model` with a Parakeet ASR model for speaker attribution. Its
native output contains eight independent speaker probabilities every 10 ms.
The streaming API uses a speaker cache and 80 ms encoder frames; its default
chunk is 1040 ms with 0 ms left and 80 ms right context. Explicit 80 ms left
context retains one encoder frame. Streaming uses a gain from its first window
for the whole session; offline inference normalizes its full input. Custom chunk and context durations
must be multiples of 80 ms. The Q8 checkpoint is covered by a numerical
reference test against NVIDIA's C++ implementation. With `--n-gpu-layers` or
`EngineOptions::n_gpu_layers` above zero the whole graph runs on CUDA, Vulkan,
Metal, or OpenCL; offline inference and cached streaming pass the same
numerical and session tests on an RTX 5090 (CUDA and Vulkan), an AMD Radeon
RX 7600 XT (Vulkan), an Apple M3 Ultra (Metal), and the Adreno 830 of a
Snapdragon 8 Elite (OpenCL and Vulkan). Backends without fused flash
attention for this graph, such as ggml-opencl on Adreno, keep attention on
the GPU with an unfused path, and Adreno GPUs run the matmuls at F32
precision.
`EngineOptions::prewarm` runs one offline pass and one chunk at the default
live geometry, and `parakeet-fit-params` projects the model's memory. GPU
timings and accuracy are in
[docs/performance.md](performance.md#nemotron-3-diarization-on-gpu).
On Apple builds with `PARAKEET_COREML=ON`, `scripts/export-nemotron-diarization-coreml.py`
exports optional [Core ML diarizer sidecars](backends.md#core-ml-diarizer-sidecars)
from this GGUF; `scripts/export-sortformer-diarizer-coreml.py` does the same for
Sortformer v2.1.
Offline inputs longer than 90 s (`EngineOptions::long_form_window_frames`)
are diarized by the cached long-form path in 30 s chunks instead of one
graph: a single graph loses speaker identity past about two minutes (DER
28-48 % on the 160 s and 191 s `abcba`/`abcdba` fixtures against 3.7-4.4 %
long-form), and inputs past 400 s now run instead of failing.

Install `huggingface_hub` and download the pinned official GGUF into `models/`:

```bash
python -m pip install huggingface_hub
python scripts/download_nemotron_diarization.py
```

Add `--include-source` to also download the original `.nemo` checkpoint. To
produce a separate Q8 GGUF from that checkpoint, prepare the pinned NVIDIA
converter checkout, install its Python requirements, and run:

```bash
python scripts/convert_nemotron_diarization.py --prepare-only
python -m pip install -r models/sources/NeMo-Speech.cpp/requirements.txt
python scripts/convert_nemotron_diarization.py
```

The conversion script downloads the checkpoint and checks the converter source
revision, updating a stale checkout to the pinned revision. It writes
`models/Nemotron-3-Diarization.converted.q8_0.gguf`
and leaves the official GGUF intact.

## Documented storage tiers

The table distinguishes recorded model tiers from additional converter
outputs. Format availability does not establish equivalent quality or backend
parity; see the [checkpoint table](../README.md#supported-checkpoints),
[backend validation](backends.md) and [testing guide](testing.md).

| Model | Storage and quantization |
|---|---|
| `nvidia/parakeet-ctc-0.6b` | `f32`, `f16`, `q8_0`, `q5_0`, `q4_0` |
| `nvidia/parakeet-ctc-1.1b` | `f16`, `q8_0` |
| `ai4bharat/indic-conformer-600m-multilingual` | `f16`, `q8_0`, `q4_0` |
| `nvidia/parakeet-unified-en-0.6b` | `q8_0` |
| `nvidia/parakeet-tdt-0.6b-v3` | `f32`, `f16`, `q8_0`, `q5_0`, `q4_0` |
| `nvidia/parakeet-tdt-1.1b` | `f16`, `q8_0` |
| `qvac/TranscribePsy-250M-EU-sub` | published `q8_0` GGUF; encoder-less GGUF with 6-bit palettized Core ML encoder and decoder |
| `qvac/TranscribePsy2-0.6B` | published `f16`, `q8_0`, `q5_0-imat`, `q4_0-imat` GGUFs; each also with the Clean Mode adapter embedded |
| `qvac/TranscribePsy2-250M-EU-sub` | published `q8_0`, `q5_0-imat`, `q4_0-imat` GGUFs |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | `f16` |
| `OpenMOSS-Team/MOSS-Transcribe-Diarize` | `f16`, `q8_0`, `q5_0`; converter also writes `f32`, `bf16` |
| `nvidia/parakeet_realtime_eou_120m-v1` | `f16`, `q8_0` |
| `nvidia/diar_sortformer_4spk-v1` | `f16`, `q8_0`, `q4_0` |
| `nvidia/diar_streaming_sortformer_4spk-v2` | `f16`, `q8_0`, `q4_0` |
| `nvidia/diar_streaming_sortformer_4spk-v2.1` | `f16`, `q8_0`, `q4_0` |
| `nvidia/Nemotron-3-Diarization` | official `q8_0` GGUF |

## EOU artifact preparation

From the repository root, download EOU, verify an F16 export, and create the
Q8_0 runtime file. Install the [conversion environment](#models-and-conversion)
first. Optional Core ML export and exact-shape routing are documented in
[backends.md](backends.md#core-ml-encoder-sidecar).

```sh
parakeet/scripts/download-all-models.sh eou
python parakeet/scripts/convert-nemo-to-gguf.py \
  --ckpt parakeet/models/parakeet_realtime_eou_120m-v1.nemo \
  --hf-repo nvidia/parakeet_realtime_eou_120m-v1 \
  --out parakeet/models/parakeet_realtime_eou_120m-v1.f16.gguf --quant f16
python parakeet/scripts/verify-gguf-roundtrip.py \
  --nemo parakeet/models/parakeet_realtime_eou_120m-v1.nemo \
  --gguf parakeet/models/parakeet_realtime_eou_120m-v1.f16.gguf
python parakeet/scripts/convert-nemo-to-gguf.py \
  --ckpt parakeet/models/parakeet_realtime_eou_120m-v1.nemo \
  --hf-repo nvidia/parakeet_realtime_eou_120m-v1 \
  --out parakeet/models/parakeet_realtime_eou_120m-v1.q8_0.gguf --quant q8_0

```
