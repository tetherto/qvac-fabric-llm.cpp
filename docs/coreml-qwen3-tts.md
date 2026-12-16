# Qwen3-TTS on Core ML

On Apple Silicon, libmtmd can run the Qwen3-TTS code predictor through Core ML with `CPU_AND_NE` compute units. The code predictor generates the 15 acoustic codes following each talker code. The talker, speaker encoder, and streaming waveform decoder use their selected GGML backends.

Build with `-DMTMD_QWEN3TTS_COREML=ON`. An empty `MTMD_QWEN3TTS_COREML` follows `LLAMA_COREML` on each configure. The sidecar requires macOS 15 or iOS 18 and an available Apple Neural Engine.

## Export and run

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
