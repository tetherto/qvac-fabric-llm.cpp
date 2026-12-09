# CI build selection and caching

## Conversation CPU lane

`speech-conversation-ci.yml` runs for conversation changes and changes to its
native dependencies. It enables the opt-in conversation target, builds the CPU
CLI and adapters, runs the `conversation-unit` CTest label with no model
downloads, and runs the dependency-free Node terminal tests. The matrix covers
Ubuntu static and shared libraries plus macOS shared libraries. It includes
private mel preprocessing, a frozen-header shared ABI caller, speech/llama-common
configuration with conversation disabled, and cancellation subprocess tests.
Production builds
keep `SPEECH_BUILD_CONVERSATION=OFF` unless explicitly enabled.

## Cross-platform speech lanes

The cross-platform workflow selects engines from the complete PR diff or all
commits in a push. Changes confined to `parakeet/`, `tts/`, or
`audiogen/` run that engine's Windows, Android, and iOS jobs. Changes to
shared files, including the Whisper subtree, root CMake configuration, scripts,
shared engine helpers, and runner configuration, run all ten jobs. Manual runs
and unavailable comparison commits also run the full matrix. Moves select both
the source and destination engines. Platform job names remain stable.

Selection lives in `engines/speech/ci/scripts/lib/engine-matrix.mjs`, alongside each
platform's CMake flags. Keep the workflow path filters current when adding shared
build dependencies. Every workflow that builds the in-tree `ggml/` also runs on
`ggml/**` changes, and a ggml change selects the full matrix;
`engines/speech/ci/scripts/lib/workflow-triggers.mjs` lists those workflows and its
test fails when one drops the filter. Run the tests with:

```sh
node --test engines/speech/ci/scripts/test/*.test.mjs
```

## GPU lane

`speech-gpu-ci.yml` runs the Parakeet and Whisper GPU tests on real devices for
every change to `ggml/`, `parakeet/`, the Whisper subtree, or the lane itself:
Metal on the self-hosted Apple runner, Vulkan and CUDA on the self-hosted NVIDIA
runner, each against a ggml built with only that GPU backend. The CPU lanes never
reach the GPU graph paths (Parakeet's channels-first depthwise convolution, for
one), so a ggml change that breaks them only shows up here.

`engines/speech/ci/gpu-lane.json` is the single source for the lane:

- `models`: the q8_0 Parakeet GGUFs (QVAC registry) and `ggml-tiny.en.bin`
  (pinned Hugging Face revision), each with its sha256.
  `ci/scripts/stage-gpu-fixtures.mjs` keeps them in the runner's tool cache,
  re-checks every digest on each run, downloads only missing or mismatched
  files, and links them into the directory passed as `PARAKEET_TEST_MODEL_DIR`.
- `suites`: the CTest names and their build targets. `{backend}` expands to the
  matrix backend, and `backends` limits an entry to the backends it passes on.
  `ci/scripts/gpu-lane-plan.mjs` prints the tests and targets for one suite and
  backend. The job builds only those targets and requires every listed test to
  execute and pass (`parakeet/scripts/run-fixture-tests.py --require`).

A Whisper `whisper-cli` transcription of `jfk.wav` with `ggml-tiny.en.bin` must
also report the matrix GPU device and the expected text. To add a test, add its
entry (and any model) to the manifest; the script tests check that each model is
pinned and that the workflow matrix matches the manifest backends.

Windows builds use Ninja with the x64 MSVC environment and four compile workers.
Ccache stores compiler outputs separately for each engine; cache keys include the
ggml pin and commit, with fallbacks to earlier builds of the same engine. Ccache
also checks compiler contents, source files, headers, and compiler flags before
reusing an object. Each job prints cache statistics. The installed ggml cache is
separate and remains shared across engines. Cold builds still compile every
target, and Windows jobs continue to run their full non-GPU test suites.

The Whisper VAD contract tests use one CPU thread for the complete `jfk.wav`
fixture to avoid worker synchronization on each small inference graph. All
full-input probability, segment, reset, and CPU/GPU comparisons remain enabled.
The streaming test additionally exercises the default thread count on a short
input with a partial final window. Production VAD defaults are unchanged.

Run these tests from a configured Whisper test build with:

```sh
ctest --test-dir build -R '^test-vad(-streaming|-gpu)?$' --output-on-failure
```

Measure Windows build/cache timings and hosted macOS VAD timings on subsequent
CI runs; local hardware timings do not establish hosted-runner speedups.
