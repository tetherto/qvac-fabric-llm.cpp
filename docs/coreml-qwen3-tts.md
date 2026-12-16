# Qwen3-TTS on Core ML

On Apple Silicon, libmtmd can run the Qwen3-TTS code predictor through Core ML with `CPU_AND_NE` compute units. The code predictor generates the 15 acoustic codes following each talker code. The optional speaker encoder uses the CPU and GPU independently of the predictor. The talker and waveform decoder use their selected GGML backends.

Build with `-DMTMD_QWEN3TTS_COREML=ON`. An empty `MTMD_QWEN3TTS_COREML` follows `LLAMA_COREML` on each configure. Both sidecars require macOS 15 or iOS 18. The predictor also requires an available Apple Neural Engine.

## Speaker encoder

Export from the projector you will load, using Python 3.11 or newer with coremltools, torch and numpy. The FP32 model accepts the actual mel length and pools over the entire reference. It expects 128 mel bins and 5 to 2,812 frames (up to 30 seconds at 24 kHz with a hop of 256). Shorter inputs cannot support the native reflection padding and are rejected. Longer inputs accepted by the caller use GGML for that request. No input is truncated to fit the sidecar.

```sh
python tools/mtmd/export_qwen3tts_speaker.py "$MMPROJ" speaker.mlpackage
xcrun coremlcompiler compile speaker.mlpackage .
MTMD_QWEN3TTS_COREML_SPEAKER="$PWD/speaker.mlmodelc" \
  build/bin/llama-tts -m "$TALKER" --mmproj "$MMPROJ" \
    --tts-speaker-file "$REFERENCE" -p "Hello from Core ML." --output out.wav
```

Set `mtmd_context_params.audio_speaker_coreml_model` to a compiled path, an empty string to disable, or NULL to read the environment variable. In tts-cpp, set `EngineOptions::speaker_coreml_model_path` explicitly. Leave the predictor path empty to keep generation on GGML. A missing model, projector fingerprint mismatch or invalid prediction falls back to the selected GGML backend. Check `mtmd_audio_speaker_used_coreml()` or `Engine::speaker_used_coreml()` after encoding. Small floating-point differences can change sampled audio even with the same seed.

```sh
QWEN3_TTS_TEST_MODEL="$TALKER" QWEN3_TTS_TEST_MMPROJ="$MMPROJ" \
QWEN3_TTS_TEST_COREML_SPEAKER="$PWD/speaker.mlmodelc" \
  ctest --test-dir build -R '^test-qwen3tts-speaker-coreml$' --output-on-failure
```

## Code predictor

Use Python 3.11 or later with `coremltools`, `torch`, and `numpy`. Export from the same GGUF projector file that libmtmd will load, including its quantization. The sidecar uses FP16 weights and compute. Each prediction evaluates the prefix and projects only the requested acoustic head. Re-export and compile any older sidecar to use this contract. The exporter embeds the projector's SHA-256 in the compiled model metadata so a sidecar created from different weights is rejected.

```sh
python tools/mtmd/export_qwen3tts_coreml.py "$MMPROJ" code-predictor.mlpackage
xcrun coremlcompiler compile code-predictor.mlpackage .

MTMD_QWEN3TTS_COREML_MODEL="$PWD/code-predictor.mlmodelc" \
  build/bin/llama-tts -m "$TALKER" --mmproj "$MMPROJ" \
    --tts-speaker-file "$REFERENCE" -p "Hello from Core ML." --output out.wav
```

For embedded clients, including iOS apps, copy the compiled `.mlmodelc` into the application bundle or data container and set `mtmd_context_params.audio_code_predictor_coreml_model` to its absolute path before creating the libmtmd context. An empty string disables the sidecar for that instance. The default null value reads `MTMD_QWEN3TTS_COREML_MODEL`. If the model fails to load or predict, libmtmd logs the failure and uses GGML for that stage.

Set `audio_code_predictor_coreml_required` to fail if the sidecar cannot run, or query `mtmd_get_audio_code_predictor_coreml_status()` to report whether it loaded, ran a prediction, or fell back.

## Verify the route

The integration test uses real model weights to check Neural Engine placement in the Core ML compute plan, selected-head logit parity against the FP32 predictor, audio generation, and deterministic fallback after a sidecar load failure.

```sh
python tools/mtmd/tests/test-qwen3tts-coreml.py \
  --sidecar code-predictor.mlmodelc --llama-tts build/bin/llama-tts \
  --talker "$TALKER" --mmproj "$MMPROJ" --reference "$REFERENCE"
```

For executed device placement, record a run with the Core ML Instruments template and inspect the Neural Engine activity associated with prediction. The load-time device and compute plan describe the eligible runtime route.

With `LLAMA_BUILD_TESTS=ON`, the C++ route test checks optional fallback, strict loading, and status after a prediction using the public libmtmd API.

```sh
QWEN3_TTS_TEST_MMPROJ="$MMPROJ" \
QWEN3_TTS_TEST_COREML="$PWD/code-predictor.mlmodelc" \
  ctest --test-dir build -R '^test-qwen3tts-coreml$' --output-on-failure
```
