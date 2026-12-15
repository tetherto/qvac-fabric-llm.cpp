# Qwen3-TTS

`tts_cpp::qwen3tts::Engine` uses Fabric's libllama talker and libmtmd speaker,
code predictor, and waveform decoder. The engine owns the loaded models and
supports repeat requests, one-shot synthesis, and native 24 kHz mono PCM
streaming. It delivers the first four 80 ms codec frames as a chunk, then
decodes eight frames at a time and drains the final partial chunk.

| Checkpoint | Controls |
| --- | --- |
| 0.6B and 1.7B Base | Speaker-embedding cloning and transcript-conditioned cloning |
| 0.6B CustomVoice | Preset voice |
| 1.7B CustomVoice | Preset voice and optional style instructions |
| 1.7B VoiceDesign | Natural-language voice and delivery instructions |

The model supports automatic language selection and Chinese, English, German,
Italian, Portuguese, Spanish, Japanese, Korean, French, and Russian.
`interleave_text` conditions the talker on successive text tokens during
generation. You can enable it with either output mode.
[Official Qwen3-TTS model family](https://github.com/QwenLM/Qwen3-TTS)

## Build

From the Fabric repository root, enable the Qwen3-TTS engine together with the
speech library.

```sh
cmake -S . -B build -DFABRIC_BUILD_SPEECH=ON -DTTS_CPP_QWEN3_TTS=ON
cmake --build build --target tts-cpp
```

On Linux, add `-DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON` for NVIDIA CUDA or
`-DGGML_VULKAN=ON` for Vulkan. You can enable both in the same build. CUDA
requires the CUDA toolkit. Vulkan requires the Vulkan headers and loader,
`glslc`, and SPIRV-Headers.

For a library-only mobile build, use the target's normal iOS toolchain, keep
`BUILD_LLAMA=ON`, and disable the llama tools, common library, app, examples,
server and tests. The Qwen3-TTS option includes libmtmd and uses the same GGML
as the rest of the speech library. An installed Fabric package with libmtmd can
also supply the dependencies to a standalone tts-cpp build. Installed consumers
can require it with `find_package(tts-cpp CONFIG REQUIRED COMPONENTS qwen3tts)`
and link `tts-cpp::tts-cpp`.

## Weights

Use a talker GGUF and its matching mmproj GGUF. To convert official weights:

```sh
python convert_hf_to_gguf.py /path/to/Qwen3-TTS-12Hz-0.6B-Base \
    --outtype f16 --outfile qwen3-tts-f16.gguf
python convert_hf_to_gguf.py /path/to/Qwen3-TTS-12Hz-0.6B-Base \
    --mmproj --outtype f16 --outfile qwen3-tts-codec-f16.gguf
build/bin/llama-quantize qwen3-tts-f16.gguf qwen3-tts-q5_k_m.gguf Q5_K_M
```

On the local English intelligibility check, 0.6B Q5_K_M was the smallest
tested talker that transcribed all 34 reference words correctly. For 1.7B,
Q4_K_M with the Q8_0 projector transcribed all 34. The test used three prompts,
one seed, a synthetic speaker reference, speaker-embedding cloning, one-shot
Metal synthesis, and Whisper Tiny on CPU.

| Talker | Projector | Word errors |
| --- | --- | ---: |
| 0.6B F16 | F16 | 1 / 34 |
| 0.6B Q8_0 | F16 | 0 / 34 |
| 0.6B Q6_K | F16 | 1 / 34 |
| 0.6B Q5_K_M | F16 | 0 / 34 |
| 0.6B Q4_K_M with Q8_0 embeddings and output | F16 | 2 / 34 |
| 0.6B Q4_K_M | F16 | 5 / 34 |
| 1.7B BF16, Q8_0 or Q4_K_M | BF16 | 0 / 34 each |
| 1.7B Q4_K_M | Q8_0 | 0 / 34 |

The converter accepts `--mmproj --outtype q8_0` for projector quantization.
CUDA and Vulkan expand the Q8_0 waveform-decoder projection weights to F16
when they load the projector. This keeps streaming and one-shot decoding
closer when different chunk sizes select different matrix multiplication kernels.

When converting a Base projector, `--qwen3tts-x-vector-only` omits the
reference audio tokenizer for a smaller speaker-embedding-only build.

## Run

```cpp
#include <tts-cpp/qwen3tts/engine.h>

tts_cpp::qwen3tts::EngineOptions engine_options;
engine_options.model_path = "qwen3-tts-q5_k_m.gguf";
engine_options.codec_path = "qwen3-tts-codec-f16.gguf";
engine_options.use_gpu = true;
tts_cpp::qwen3tts::Engine engine(engine_options);

tts_cpp::qwen3tts::SynthesisOptions speech;
speech.language = "en";
speech.reference_audio_path = "speaker.wav";
auto result = engine.synthesize("The morning train has arrived.", speech);
```

Set `engine_options.backend` to `"CUDA0"` or `"Vulkan0"` to select a GPU
explicitly. The talker, speaker encoder, code predictor, and waveform decoder
use the selected GGML device, with CPU fallback for unsupported operations.
`llama-tts --list-devices` shows the names in the current process. Vulkan
and CUDA enumerate devices independently, so check the device description
when more than one GPU is visible.

The native engine limits reference audio to 30 seconds by default for both
cloning modes. Set a positive value in
`SynthesisOptions::max_reference_seconds` to change the limit. Transcript-conditioned
cloning also obeys the codec's 30-second cap.

For transcript-conditioned cloning, set `speech.reference_transcript` to the
words spoken in a reference clip of 30 seconds or less and use a Base
projector with the upstream reference audio tokenizer. Reconvert Fabric
projectors exported with the earlier reference tensor layout.

`Engine::synthesize_stream(text, callback, speech)` calls the callback with
each chunk on the synthesis thread. Copy the PCM in the callback if the caller
needs to keep it. Return `false` to stop the request or call `Engine::cancel()`
from another thread. `cancel()` affects whichever request is active when it
is called. It has no effect while the engine is idle. File loading and decoding
run to completion before cancellation takes effect. The engine can serve
another request after either form of cancellation.

On Apple builds, set `MTMD_QWEN3TTS_COREML=ON` and use
`tools/mtmd/export_qwen3tts_coreml.py` to export a code predictor from the exact
projector GGUF. Pass the compiled `.mlmodelc` in
`EngineOptions::coreml_model_path`. Set `coreml_required` to make a sidecar
failure stop synthesis. The talker and waveform decoder use the selected
GGML backend. [Core ML export and verification](../../../../docs/coreml-qwen3-tts.md)

## Tests

Enable `SPEECH_BUILD_TESTS` to build `test-qwen3tts-engine`. The integration
test runs with `QWEN3_TTS_TEST_MODEL` and `QWEN3_TTS_TEST_MMPROJ` set to a
matching GGUF pair. Set `QWEN3_TTS_TEST_REFERENCE` to a speaker reference WAV
and `QWEN3_TTS_TEST_DEVICE=CUDA0` or `QWEN3_TTS_TEST_DEVICE=Vulkan0` to
exercise a specific GPU. `QWEN3_TTS_TEST_GPU=1` enables automatic selection.
Set `QWEN3_TTS_TEST_REFERENCE_TRANSCRIPT` to exercise transcript-conditioned
cloning with a Base projector that contains the reference tokenizer.

`tools/tts/bench-qwen3.py` compares one-shot synthesis with Serveurperso
`qwentts.cpp` on either Linux backend. Pass `--backend cuda --backend vulkan`
to measure both. The harness checks the selected backend and reports inference
time, process time, and real-time factor separately.
Pass `--competitor danmoreng --backend cuda` to compare with Danmoreng's
`qwen3-tts.cpp`. Point `--competitor-model` at the talker file in a directory
that also contains its matching tokenizer GGUF.
