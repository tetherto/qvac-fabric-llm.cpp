# parakeet engine: tests and parity

Part of the [parakeet engine documentation](../README.md).

## Tests and NeMo parity

Set up fixtures in this order:

1. Download the required `.nemo` archive.
2. Convert it to the exact q8_0 runtime or f16 parity GGUF filename expected by
   `CMakeLists.txt`.
3. Generate NeMo `.npy` references with the matching `dump-*-reference.py`
   script when the test requires references.
4. Configure after fixtures exist so CTest registrations detect them.
5. Build, inspect `ctest -N`, then run CTest.

```bash
parakeet/scripts/download-all-models.sh

python parakeet/scripts/convert-nemo-to-gguf.py \
  --ckpt parakeet/models/parakeet-ctc-0.6b.nemo \
  --out parakeet/models/parakeet-ctc-0.6b.f16.gguf --quant f16

python parakeet/scripts/dump-ctc-reference.py \
  --wav parakeet/test/samples/jfk.wav \
  --out parakeet/artifacts/ctc-ref

# Hybrid checkpoint: select its RNN-T branch in both conversion and NeMo.
python parakeet/scripts/dump-rnnt-reference.py \
  --nemo-model parakeet/models/stt_ka_fastconformer_hybrid_large_pc.nemo \
  --wav parakeet/test/samples/rnnt-ka-16k.wav \
  --out parakeet/artifacts/rnnt-ref

cmake -S parakeet -B build-parakeet -DCMAKE_BUILD_TYPE=Release
cmake --build build-parakeet -j
ctest --test-dir build-parakeet -N
ctest --test-dir build-parakeet --output-on-failure
```

`download-all-models.sh` produces `.nemo` files, not runnable GGUFs. Missing
model, audio, or reference fixtures cause individual tests to be registered as
`DISABLED`, not failed. Configure again after adding a fixture. Test labels
include `unit`, `fixture`, `cpu`, `gpu`, and `perf`; tests may carry multiple
labels. Select the model-free unit suite with:

```bash
ctest --test-dir build-parakeet -L unit --output-on-failure
```

For the non-GPU, non-performance suite, including enabled fixture tests:

```bash
ctest --test-dir build-parakeet -LE 'gpu|perf' --output-on-failure
```

CTC, TDT and Sortformer encoder parity requires matching tensor shapes and
nonempty, finite output. CTC stage and logits references, TDT mel and encoder
references, and Sortformer mel, encoder and speaker-probability references must
all exist at configure time. Removing or truncating a required reference after
configuration fails the harness. Mel comparisons that intentionally allow
trailing-frame padding differences remain diagnostic.
All three encoder gates consume the reference mel, keeping preprocessing padding
differences separate from encoder shape validation.

`test-parity` covers numerical and shape validation; `test-parity-harness` runs
the actual three parity entry points with synthetic model outputs, including
missing, truncated and mismatched reference cases. Both are model-free unit tests.
The converter arguments, reference generators, checkpoint inspector, Nemotron
preparation scripts and packed-affine checks are also registered under `unit`.
Reference-generator tests report a skip when their Python dependencies are absent.

### Require executed fixture coverage

A successful ordinary CTest run can contain disabled or skipped model tests.
Use the fixture runner (Python and CTest 3.21+) when checking model coverage:

```bash
python parakeet/scripts/run-fixture-tests.py --test-dir build-parakeet \
  --label fixture --require test-encoder --require test-tdt-encoder-parity \
  --require test-sortformer-parity
```

With `--require`, only the named tests within the selected label run, and every
one must execute successfully. Missing, disabled, skipped or failed required tests
fail the command. Without `--require`, all enabled tests with the label run and
at least one must execute successfully; optional backend skips are allowed.
The JUnit report is saved as `fixture-results.xml` in the build directory.
Use `--configuration Release` for a multi-configuration build.

The `parakeet-ci.yml` dispatch accepts `fixture_root`, a pre-staged directory on
each participating runner containing `models/`, `audio/` and `references/`.
It does not download fixtures. `required_fixture_tests` is a space-separated list
of CPU fixture test names required by the build-test jobs. With `run_gpu=true`,
the GPU job always requires executed coverage; `required_gpu_tests` optionally
selects the exact GPU test names that must run. Keep the fixture root outside the
checkout because the GPU job cleans its workspace. Ordinary PR CI remains usable
without model downloads.

`test-rnnt-decoder-parity` is enabled when the hybrid RNN-T GGUF, its WAV, and
the NeMo `token_ids.npy` dump are available. It requires bit-exact token IDs
between the reference and the current shared RNN-T/TDT decoder.

Model-free logic tests (`-L unit`) cover the CTC language mask, mel FFT
parity, the blocked STFT's independence from its block size, a reused
`MelState` or `IncrementalMelState` following tables that changed at the same
address, per-feature CMVN, the fixed-window Core ML export's valid lengths for
a slab with zeroed trailing padding, RNN-T graph construction, long-form window planning and the CLI's
`--window-sec` / `--overlap` conversions, the pause-cut segment planner and
the batched TDT lane walk behind the Core ML decoder sidecar (driven by a
scripted stepper), Sortformer finalization and probability thresholding, the
streaming energy VAD, the SentencePiece detokenizer, the NeMo converter and
the Neural Engine Core ML exporters (Python).

`test-transcribepsy` (`-L fixture`) runs when
`models/transcribepsy-250m-eu-sub.gguf` is staged
(`scripts/download-all-models.sh transcribepsy`): it checks the published
GGUF's transcript of `jfk.wav`, `transcribe_mel` parity with `transcribe`
including a mel computed on a worker thread, the rejection of a
`PrecomputedMel` whose buffer does not match its declared shape, the
60 s / 25 % long-form windows against the single pass, and a 187 s pause-free
English recording (`jfk.wav` and `sample-16k.wav` six times) held to one
percent word error with the default options and with the 60 s / 25 % windows.
`test-transcribepsy-gpu` (`-L gpu`) runs the same binary with
`--n-gpu-layers 999` on the GPU backend of the build,
`test-transcribepsy-hexagon` runs it with `--backend hexagon` on HTP0 (see
[Hexagon NPU tests](#hexagon-npu-tests)), and on a Core ML build
`test-transcribepsy-coreml` (`-L coreml`) runs it on the encoder-less Core ML
GGUF with its sidecars, so every backend meets the same accuracy bar. Two more fixture tests
use the same GGUF: `test-encoder-graph-cache` fills the ggml encoder graph
cache with several shapes, lowers the limit and checks the eviction, then
checks that a windowed pass holds one graph and restores the limit on both a
complete and a cancelled run; `test-tdt-cpu-copies` builds the CPU-resident
decoder weight copies an OpenCL load makes and checks them byte for byte
against the originals on the CPU backend; `test-coreml-encoder-owner-reject` checks that
the encoder-less Core ML GGUF (`transcribepsy-250m-eu-sub-coreml.gguf`) is
refused with a clear error when no sidecar can take the encoder over, and on
a Core ML build with the `-encoder.mlmodelc` sidecar staged
`test-coreml-encoder-owner` (`-L coreml`) loads it, runs the encoder,
checks that a ggml encoder request is refused rather than reading unallocated
weights, and checks that `PARAKEET_COREML_ONLY=1` skips the encoder weights of
the full GGUF.

### Generated Core ML encoder

On a Core ML build, `PARAKEET_TEST_GENERATED_ENCODER_GGUFS` names GGUFs whose
encoder the device tests generate from the GGUF alone: semicolon-separated
`<family>=<path>` entries, each GGUF in a directory with no
`-encoder.mlmodelc` beside it. The families this library has an encoder
template for are `eou` (the EOU 120M GGUF; CI stages the registry's f16 one),
`tdt` (TDT 0.6B v3), `ctc` (CTC 0.6B, English) and `unified` (Unified RNN-T
0.6B); CI stages the registry's q8_0 GGUF of the last three. Configure fails
on an entry that is not `<family>=<path>` with a lower-case identifier as the
family, or that names another family. The `eou` entry registers (label
`coreml-generated`, never skipped):

- `test-parakeet-coreml-stream-window-gate-generated-eou`: a default
  StreamSession over the 160 s `abcba.wav` runs every full window on the
  encoder this run generated from `parakeet-eou-120m-f1301` (the encoder
  stage's route must be `generated`), with the tokens of a ggml stream and
  its end-of-utterance boundaries on the same chunks, at most one differing;
- `test-parakeet-coreml-stream-wer-generated-eou`: the same gate on the
  pinned WER clip (`jfk.wav`, 11 s, too short to fill a 13 s window on its
  own) played three times, its reference transcript three times; the Core ML
  word error rate must be within 0.1 of ggml's;
- `test-fit-coreml-generated-eou-encoder`: `fit_params` charges the
  template's envelope with `encoder_route: "generate"`, the same with an empty
  cache, a populated one and a fresh or stale hint; an Engine whose budget is
  one byte under the Core ML-inclusive total (or between it and the ggml-only
  total) resolves Core ML off for memory and generates nothing, one at the
  total generates and loads the encoder; `cpu_and_gpu` and `generate = never`
  charge nothing, and neither does the GGUF beside an encoder bundle;
- `test-parakeet-coreml-refused-generated-eou`: the encoder generated into an
  empty cache loads; with its `coremldata.bin` overwritten by garbage of the
  same size, the next Engine's load is refused, the bundle moves to the
  cache's quarantine, and the encoder is generated again and ready on the
  `generated` route.

The `tdt` entry registers two gates, the `ctc` entry seven and the `unified`
entry six (label `coreml-generated`; a skip fails them). The first generates
the encoder from an empty cache; the others run after it on the same cache:

- `test-transcribe-coreml-parity-generated-tdt`: from an empty cache, the
  encoder is generated from `parakeet-tdt-600m-f1501-p6` and `jfk.wav` gives
  ggml's tokens, segments and streaming result on it, batch and streaming;
- `test-parakeet-coreml-long-form-gate-generated-tdt`: on the encoder that run
  generated, `jfk.wav` runs on Core ML and the 160 s `abcba.wav` (over the
  15 s capacity) runs on the ggml encoder alone (no Core ML dispatch) with
  the ggml tokens;
- `test-parakeet-coreml-long-form-generated-ctc-16s` and `-unified-16s`:
  `jfk.wav` tiled to 16 s runs both of its 15 s windows on the generated
  encoder, with a token similarity to ggml's single pass of at least 0.95,
  the floor of the published Unified sidecar's gate;
- `test-parakeet-coreml-short-input-generated-ctc` and `-unified`
  (`test-coreml-short-input-ggml`): `abcba.wav` from 112 to 126 s, the clip on
  which the zero-padded generated Unified encoder returned no text where ggml
  gives 29 words. With the generated encoder active, the call must run on
  ggml (these encoders take no `mel_valid_mask`, so under `use = automatic` an
  input shorter than their capacity stays on ggml) with a non-empty token
  stream equal to ggml's, and the CLI's `--stream` and `--stream-duplex`
  lines must report ggml, where the calls ran. A `--stream-duplex` run on an
  empty WAV (no segment) must exit 31 under `--require-coreml`;
- `test-parakeet-coreml-short-input-require-generated-ctc` and `-unified`:
  the same span under `use = require` runs on the generated encoder,
  zero-padded;
- `test-parakeet-coreml-short-input-padded-mel-generated-ctc` and
  `-unified`: the span's mel zero-padded by the caller to 1501 rows, through
  `transcribe_mel`, runs on ggml with the tokens of a Core ML-disabled engine
  on the same buffer (the rule counts valid frames, not stored rows), and a
  full 15 s span (1500 valid of 1501 frames) runs on Core ML;
- `test-parakeet-coreml-short-input-pending-generated-ctc` and `-unified`:
  with a cache of its own, so the encoder is still being generated, the span
  runs on ggml without `coreml_pending` under `wait = none` and returns under
  `wait = call` without waiting for the encoder; a 15 s span during the
  generation reports `coreml_pending`;
- `test-parakeet-coreml-short-input-push-stream-generated-ctc`: a push
  stream with the default options (`stream_start`, PCM in 4 KiB pieces,
  `finalize`) runs every window on the generated encoder, zero-padded, under
  `use = require`, and every window on ggml under `use = automatic`. With a
  cache of its own, so the encoder is still being generated, the stream
  under `wait = call` runs on ggml without waiting for the encoder;
- `test-parakeet-coreml-long-form-generated-ctc` and `-unified`: `jfk.wav`
  tiled to 60 s runs every encoder window on the generated encoder (CTC and
  RNN-T split a longer input into 15 s windows), with a token similarity to
  ggml's single pass of at least 0.95 (CTC) or 0.90 (Unified).

The `tdt`, `ctc` and `unified` entries also register
`test-fit-coreml-generated-tdt-encoder`,
`test-fit-coreml-generated-ctc-encoder` and
`test-fit-coreml-generated-unified-encoder`, the EOU fit test above on their
GGUF and in a cache of its own: the charge is the template's envelope under
its default `cpu_and_ane` units.

Each first gate removes and recreates its family's cache directory under the
build tree (`coreml-generated-encoder-cache/`) before it runs. The gates that
compare Core ML with ggml run each Engine in a child that re-executes the test
binary (`posix_spawn`): a child that only forked cannot compile Metal
pipelines, and ggml aborts there. A child that fails reports its exit status
or signal.
`test-parakeet-eou-encoder-template-match` (`-L coreml-runtime`, model-free)
checks the template's match on twins of its reference GGUF: the reference
geometry, mixed q8_0 / q4_0 matrices and the registry's recorded
`subsampling_freq_bins` match; another model type, layer count, a TDT
0.6B-shaped GGUF, or an EOU GGUF holding an optional encoder bias get
`no_template`; every matrix source accepts each block type ggml reads. With
the `eou` entry set, the staged GGUF itself must match too.
`test-parakeet-tdt-encoder-template-match` checks the TDT 0.6B v3 template the
same way: the reference geometry and mixed q8_0 / q4_0 matrices match; another
model type, depth, width, mel-bin count, bias or attention setting, causal
downsampling, a causal convolution, or a GGUF holding an optional encoder bias
get `no_template`. With the `tdt` entry set, the staged GGUF must match too.
`test-parakeet-ctc-encoder-template-match` and
`test-parakeet-unified-encoder-template-match` (`-L coreml-runtime`,
model-free) check the same for the CTC 0.6B and Unified RNN-T 0.6B templates:
the reference geometry, mixed q8_0 / q4_0 matrices and ternary TQ1_0 / TQ2_0
matrices match; another model
type, layer count, mel-bin count, bias, x-scaling or attention setting, causal
downsampling or a causal convolution context, and for CTC IndicConformer's
5633-token vocabulary, get `no_template` (a `default` convolution context
matches, as `None` does), and so does
a GGUF without one of the biases the traced graph adds; every matrix source
accepts exactly f32, f16, bf16, the legacy types, the K-quants, the nine IQ
types and the ternary TQ1_0 and TQ2_0; the template is traced at 1501 mel
frames with no `mel_valid_mask` input. With the `ctc` or `unified` entry set, the
staged GGUF must match too.

### Hexagon NPU tests

The Hexagon arms are registered on every build and exit with the skip code
(ctest "Skipped") where HTP0 cannot be opened, so they run for real only on a
Snapdragon device with the GGML Hexagon backend and its DSP library staged.
Cross-build with `-DGGML_HEXAGON=ON` in the GGML build, push the binaries,
`libqvac-speech-ggml*.so`, the `libggml-htp-v*.so` skeletons, `libc++_shared.so`
and `libomp.so`, then run each binary with `LD_LIBRARY_PATH` and
`DSP_LIBRARY_PATH` pointing at that directory:

| Test | Checks |
|---|---|
| `test-transcribepsy-hexagon` | The `test-transcribepsy` accuracy bar with encoder and TDT decoder on HTP0 |
| `test-encoder-backend-parity-transcribepsy` | TranscribePsy encoder on HTP0 against the CPU on `hi-16k.wav`, whose first feed-forward exceeds the F16 range; turns non-finite without the matmul headroom |
| `test-attn-path-graph-transcribepsy-hexagon` | The loader picks the unfused attention and the 96-wide HMX head size from the model's own 80-wide heads |
| `test-tdt-backend-graphs-hexagon` | HTP0 accepts every node of the TDT decoder graphs, including the stacked LSTM GEMV; `test-tdt-backend-graphs` runs the same check on the CPU |
| `test-matmul-headroom-hexagon` | A q8_0 matmul whose result is 76800 comes back finite with the Hexagon headroom; `test-matmul-headroom` checks the CPU builds the plain matmul |
| `test-streaming-tdt-hexagon`, `test-streaming-eou-hexagon`, `test-encoder-backend-parity-{ctc,tdt,eou,sortformer}`, `test-parakeet-fit-params-ctc-hexagon` | The other Parakeet families on HTP0 |

## Mosaic integration

`test-mosaic-*` loads the exact 486,693,152-byte Mosaic GGUF and
transcribes two complete LibriSpeech dev-clean recordings (2.245 and 3.525 s).
The committed references are checked after case/punctuation normalization;
tokens and raw text must repeat exactly on a second call. CPU and explicit
Metal/CUDA/HIP lanes require native execution. The Core ML lane verifies the matching
masked512 sidecar's provenance/inventory and requires actual per-call Core ML
use, with the decoder on Metal; fallback fails. There are no timing gates.
These smoke tests do not establish broader WER or ANE placement.

Set `PARAKEET_TEST_MOSAIC_DIR` to a fixture root containing `bundle/` (the
outputs of `scripts/prepare-mosaic.py`) and `audio/` (the pinned WAVs and
`receipt.json`). The provisioner is `test/prepare_mosaic_fixtures.py`; it
downloads the hash-pinned original archive, uses the production Mosaic
exporter, and verifies the source FLACs before lossless PCM16 WAV conversion.
An S3/registry mirror can supply the same verified bundle later without
changing the inference tests. No model weights or audio are committed.

Like other model tests, missing fixtures disable these registrations in
ordinary PR CI. The opt-in Apple CI job provisions them and requires all six
arms to execute successfully; missing/disabled/skipped coverage cannot pass:

```bash
gh workflow run parakeet-ci.yml --ref YOUR_BRANCH -f run_mosaic=true
```

The `mosaic-integration-*` workflow artifact contains CTest results, runtime
route/transcript logs, dependency SHA and model/sidecar/audio receipts.

Fixture roots are configurable with `PARAKEET_TEST_MODEL_DIR`,
`PARAKEET_TEST_AUDIO_DIR`, and `PARAKEET_TEST_REF_DIR`. `test-gpu-vs-cpu`
(formerly `test-vk-vs-cpu`) is available when Vulkan or Metal is configured.
`verify-gguf-roundtrip.py`,
`ref-encoder-from-gguf.py`, and `streaming-reference.py` support converter and
parity investigation.
