# llama.cpp TTS

This is a tool to demonstrate audio generation capability in llama.cpp via `libmtmd`. It was added via PR [#26254](https://github.com/ggml-org/llama.cpp/pull/26254)

Note: this tool used to serve as a demo for OuteTTS, but it was converted to a more model-agnostic tool.

## Common usage

Simple usage:

```sh
llama-tts -hf ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF -p "Hello world" --output out.wav
```

Note: it's highly recommended to always provide a speaker reference voice (via `--tts-speaker-file`); otherwise, the model's performance may be degraded.

Common params:
- Sampling params such as `--top-k`, `--top-p`, `--temp`, etc. `--temp` also sets the temperature of the audio frames for models that support it, without it they use the model default
- `-n <number_of_frames>` limits the output length, e.g. `-n 500` (default: the limit of the model, 512 frames for most models). Note that how many milliseconds each frame represents varies by model
- `--tts-speaker-text` (optional) gives the transcript of `--tts-speaker-file`, some models put it in the prompt (e.g. Fish Audio S2 Pro)
- Core inference params such as `-ngl`, `-b`, `-ub`, etc.

## Supported models

See [docs/multimodal/tts.md](../../docs/multimodal/tts.md) for the list of supported models, their params and GGUF conversion notes.

## Benchmarks

Run the CLI on a physical iPhone using the [iOS benchmark app](ios/README.md).

`bench-qwen3.py` compares Fabric with
[Serveurperso qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp)
commit `2edb35f87b709a070b2d5379f77e5c52a1daa585` on CPU and Metal. Build both
projects in Release mode and use equal checkpoints and comparable
quantization for each project's own GGUF format.

```sh
python3 tools/tts/bench-qwen3.py \
  --fabric-bin "$LLAMA_TTS" --fabric-model "$TALKER" --fabric-codec "$PROJECTOR" \
  --competitor-bin "$QWEN_TTS" --competitor-model "$QWEN_TALKER" --competitor-codec "$QWEN_CODEC" \
  --reference "$REFERENCE" --output tts-benchmark
```

The benchmark sends both engines the same English text and reference WAV for
speaker-embedding cloning, uses greedy sampling, and caps the output at the
same frame count. It retains WAVs and logs and reports the observed duration
of each run. The first run for each backend and engine warms the model file
cache. Subsequent runs start new processes and include model loading in
process real-time factor (wall time divided by audio duration). Inference
real-time factor uses each CLI's timings, whose stage boundaries can differ.
Compare the generated durations alongside both metrics.

For Metal with a Core ML code predictor, use the 0.6B Base F16 checkpoint with
[predict-woo qwen3-tts.cpp](https://github.com/predict-woo/qwen3-tts.cpp)
commit `134251fbf573036f4aebb0a2283a4fbfe7c31633`. Build Fabric with
`MTMD_QWEN3TTS_COREML=ON` and the competitor with `QWEN3_TTS_TIMING=ON`.
Use `--competitor predict-woo --competitor-model <model-directory>` in the
same command, omit `--competitor-codec`, and pass `--fabric-coreml-model`
and `--competitor-coreml-model` with their compiled sidecar paths. Choose
`--backend metal --backend metal-coreml` to measure both Metal routes. Use
Instruments to verify Neural Engine execution.
