<div align="center">

<h1 align="center" id="qvac-fabric"><img src="docs/assets/qvac-fabric.svg" alt="QVAC Fabric"></h1>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/qvac-fabric-dark.gif">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/qvac-fabric-light.gif">
  <img src="docs/assets/qvac-fabric-dark.gif" alt="QVAC Fabric running speech-to-text, image generation and translation on device">
</picture>

<p><strong>On-device AI engines for language, speech and audio, and image and video generation.</strong></p>

<p>
<a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
<a href="https://github.com/ggml-org/llama.cpp"><img src="https://img.shields.io/badge/based%20on-llama.cpp%20b12429-orange.svg" alt="Based on llama.cpp"></a>
</p>

</div>

`qvac-fabric` is a family of C/C++ inference engines for desktop, mobile and any edge device. It started as a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) and now also hosts speech, audio, diffusion, vision and translation engines. All of them build against the same in-tree [`ggml/`](ggml/), so one build ships one set of backends: CPU, Metal, Vulkan, CUDA, OpenCL and others, plus Apple Neural Engine sidecars and the AMD XDNA and Qualcomm Hexagon NPUs where an engine supports them. No Python runtime is needed at inference time.

---

## Engines

| Engine | Folder | What it does | Enable with |
| :-- | :-- | :-- | :-- |
| [LLM](#llm-engine) | repository root (`src/`, `tools/`, `common/`) | Text and multimodal chat, an OpenAI-compatible server, embeddings, LoRA fine-tuning, inference spread across machines | on by default (`BUILD_LLAMA=ON`) |
| [Speech and audio](#speech-and-audio-engine) | [`engines/speech/`](engines/speech/README.md) | Speech-to-text, speaker diarization, end-of-turn detection, text-to-speech, voice cloning, sound effects, speech-to-speech, speech enhancement, music generation, and a voice conversation pipeline | `-DFABRIC_BUILD_SPEECH=ON` |
| [Diffusion](#diffusion-engine) | [`engines/diffusion/`](engines/diffusion/README.md) | Text-to-image, image editing, text- and image-to-video, upscaling | `-DFABRIC_BUILD_DIFFUSION=ON` |
| [Vision](#vision-engine) | [`engines/vision/`](engines/vision/README.md) | Image classification, place recognition, stereo depth, object pose estimation and instance segmentation | `-DFABRIC_BUILD_VISION=ON` |
| [Translation](#translation-engine) | [`engines/translation/`](engines/translation/) | Neural machine translation libraries (Bergamot and IndicTrans) | `-DFABRIC_BUILD_TRANSLATION=ON` |

Each engine has a short section below with a first run and a link to its guide. What runs on which hardware is in [Backends and accelerators](#backends-and-accelerators).

---

## Build

```bash
git clone https://github.com/tetherto/qvac-fabric.git
cd qvac-fabric

# LLM engine only (CPU, plus Metal on Apple silicon)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j

# LLM, speech and audio, and diffusion in one build
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DFABRIC_BUILD_SPEECH=ON -DFABRIC_BUILD_DIFFUSION=ON -DSD_BUILD_EXAMPLES=ON
cmake --build build --config Release -j

# One engine without the LLM engine, here speech and audio
cmake -B build -DCMAKE_BUILD_TYPE=Release -DFABRIC_BUILD_SPEECH=ON -DBUILD_LLAMA=OFF
cmake --build build --config Release -j
```

The engine flags from the table combine in one configure. These options go with them:

| Option | Effect |
| :-- | :-- |
| `-DBUILD_LLAMA=OFF` | Build only `ggml` and the engines you selected |
| `-DSD_BUILD_EXAMPLES=ON` | Build the diffusion command-line tools (`sd-cli`) |
| `-DSPEECH_BUILD_CONVERSATION=ON` | Build the voice conversation pipeline; it needs the LLM engine |
| `-DTRANSLATION_BUILD_INDICTRANS=ON` | Build IndicTrans; it needs SentencePiece installed |
| `-DSPEECH_BUILD_TESTS=ON`, `-DSD_BUILD_TESTS=ON` | Build the speech and the diffusion tests |

Pick the GPU or NPU backend with the usual ggml options. They apply to every engine in the build:

```bash
cmake -B build -DGGML_VULKAN=ON    # Android, Windows, Linux
cmake -B build -DGGML_METAL=ON     # macOS, iOS
cmake -B build -DGGML_CUDA=ON      # NVIDIA
cmake -B build -DGGML_METAL=ON -DLLAMA_COREML=ON    # LLM Core ML / Neural Engine sidecars (macOS 15+)
cmake -B build -DGGML_XDNA=ON -DGGML_OPENMP=ON \
      -DGGML_XDNA_GEMM_PYTHON=$HOME/aie-env/bin/python   # AMD XDNA NPU (Linux, Strix-class APUs)
```

Executables land in `build/bin/`. See [docs/build.md](docs/build.md) for detailed build instructions and [engines/speech/docs/BUILD.md](engines/speech/docs/BUILD.md) for the per-component speech options (`SPEECH_BUILD_WHISPER`, `SPEECH_BUILD_PARAKEET`, `SPEECH_BUILD_TTS`, `SPEECH_BUILD_AUDIOGEN`).

---

## LLM Engine

The LLM engine is llama.cpp plus qvac-fabric's own additions. Any GGUF model that llama.cpp supports runs here, and the llama.cpp tools work as usual: `llama-cli`, `llama-server`, `llama-bench`, `llama-mtmd-cli` and the rest.

```bash
# Chat with a model, offloading all layers to the GPU
./build/bin/llama-cli -m model.gguf -ngl 99 -c 4096 -p "Explain quantum computing in simple terms"

# Serve an OpenAI-compatible API on http://localhost:8080
./build/bin/llama-server -m model.gguf -ngl 99
```

What qvac-fabric develops and maintains on top of llama.cpp is listed in [Fabric additions to llama.cpp](#fabric-additions-to-llamacpp).

---

## Speech and Audio Engine

[`engines/speech/`](engines/speech/README.md) holds the speech and audio components. They run without Python, PyTorch, NeMo or ONNX Runtime at inference time, on Linux, macOS, Windows, Android and iOS.

| Component | Models | What it does |
| :-- | :-- | :-- |
| [Whisper](engines/speech/docs/WHISPER.md) | Whisper tiny to large-v3-turbo, Silero VAD | Speech-to-text in many languages, translation into English, voice activity detection |
| [Parakeet](engines/speech/parakeet/README.md) | Parakeet CTC, RNN-T and TDT, TranscribePsy and TranscribePsy2, IndicConformer, Nemotron, Sortformer, MOSS-Transcribe-Diarize | Offline, streaming and long-form speech-to-text, end-of-turn detection, speaker diarization, one-pass transcription with speakers and timestamps |
| [TTS](engines/speech/tts/README.md) | Chatterbox, Supertonic, Parler, CosyVoice3, Audio8, Pocket TTS, MOSS-TTS, MOSS-SoundEffect, MOSS-Speech, LavaSR | Text-to-speech with preset, described or cloned voices, streaming output and multi-speaker dialogue; also sound effects, speech-to-speech and speech enhancement |
| [AudioGen](engines/speech/audiogen/README.md) | ACE-Step, MiniMax-Music3 | Music from a caption and lyrics, covers of a source track, editing and stem generation |
| [Conversation](engines/speech/conversation/README.md) | A speech-to-text model, a local GGUF language model and a text-to-speech model | A local voice assistant that you can interrupt by speaking; it combines this engine with the LLM engine |

The [engine README](engines/speech/README.md#supported-models) lists every checkpoint and what was validated for each model and backend. Every component also offers a metadata-only memory-fit preflight, which checks whether a model fits on a device without loading its weights.

```bash
# Transcribe the bundled sample with Parakeet, using TranscribePsy-250M-EU-sub
# (speech-to-text in eight European languages, ready-made GGUF, ~305 MB)
mkdir -p models
curl -L -o models/transcribepsy-250m-eu-sub.gguf \
    https://huggingface.co/qvac/TranscribePsy-250M-EU-sub-gguf/resolve/main/transcribepsy-250m-eu-sub.gguf
./build/bin/parakeet --model models/transcribepsy-250m-eu-sub.gguf \
    --wav engines/speech/parakeet/test/samples/jfk.wav --n-gpu-layers 1
```

`--n-gpu-layers 1` runs the model on the GPU backend in the build; leave it out to stay on the CPU. The [Parakeet guide](engines/speech/parakeet/README.md) lists the other checkpoints and how to convert them.

The other components have their own command-line tools: `whisper-cli`, `moss-transcribe`, `tts-cli`, `supertonic-cli`, `cosyvoice-cli`, `pocket-cli`, `moss-cli` and `music-cli`. [engines/speech/docs/CLI.md](engines/speech/docs/CLI.md) lists every tool with examples and where to get each model's weights. The conversation pipeline (`-DSPEECH_BUILD_CONVERSATION=ON`) includes the native `qvac-conversation-cli` and a Node.js terminal view with no external npm dependencies; other frontends can consume its JSON event interface.

---

## Diffusion Engine

[`engines/diffusion/`](engines/diffusion/README.md) is a port of [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) built against qvac-fabric's ggml.

- **Text-to-image**: SD 1.x / 2.x / SD-Turbo, SDXL / SDXL-Turbo, SD3 / SD3.5, FLUX.1, FLUX.2 and FLUX.3 Klein, Qwen-Image and Qwen-Image 2.1, Z-Image, Chroma, Lens, PiD, Krea2, Ideogram4, MOSS-Image, PixArt and more. The [engine README](engines/diffusion/README.md#features) has the full list.
- **Image editing**: FLUX.1-Kontext, the Qwen-Image-Edit series, LongCat, Boogu, Mage-Flow, LLaDA-Image and Fibo 2.0 edit models.
- **Video**: Wan2.1 / Wan2.2, LTX-2.3 / LTX-2.5, HunyuanVideo 1.5, MiniMax-H3 and LingBot-Video.
- **Control and adapters**: LoRA, LCM / LCM-LoRA, ControlNet (SD 1.5), PhotoMaker, IP-Adapter and ADetailer.
- **Speed and memory**: flash attention, VAE tiling, TAESD fast latent decoding, ESRGAN upscaling and step caching.
- **Weights**: PyTorch checkpoints, safetensors and GGUF, with a built-in convert mode to GGUF or safetensors.

```bash
# Generate an image with FLUX.2 [klein] 4B in four steps
# (diffusion model, Qwen3-4B text encoder and the FLUX.2 VAE, ~7 GB in total)
mkdir -p models
curl -L -o models/flux-2-klein-4b-Q8_0.gguf \
    https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q8_0.gguf
curl -L -o models/Qwen3-4B-Q4_K_M.gguf \
    https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
curl -L -o models/flux2-vae.safetensors \
    https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/resolve/main/full_encoder_small_decoder.safetensors
./build/bin/sd-cli --diffusion-model models/flux-2-klein-4b-Q8_0.gguf \
    --llm models/Qwen3-4B-Q4_K_M.gguf --vae models/flux2-vae.safetensors \
    -p "a lovely cat" --cfg-scale 1.0 --steps 4 -o cat.png
```

Add `--offload-to-cpu` when GPU memory is short. The [FLUX.2 guide](engines/diffusion/docs/flux2.md) covers the larger klein 9B and FLUX.2-dev models and image editing with `-r`. `sd-server` serves the same pipeline over HTTP. See the [CLI reference](engines/diffusion/examples/cli/README.md) for every option and the [model guides](engines/diffusion/docs/) for each model's files and settings.

The engine comes from `tetherto/qvac-ext-stable-diffusion.cpp` at `08a5801475eb6d6adf08c5f214027492b394ffd1` (branch `2026-11-01`). To build it on its own against an installed ggml, configure `engines/diffusion` with `-DSD_USE_SYSTEM_GGML=ON`; that ggml must use the same `GGML_MAX_NAME` (160, the default in this repository). With `-DSD_BUILD_TESTS=ON`, `ctest --test-dir build/engines/diffusion -C Release` runs the model-free tests.

---

## Vision Engine

[`fabric-vision`](engines/vision/README.md) runs MobileNetV3-Small, MegaLoc, BridgeDepth, CleanPose and RTMDet-Ins-m from GGUF files. It can also estimate the memory needed for a model and input size before loading the weights.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DFABRIC_BUILD_VISION=ON -DBUILD_LLAMA=OFF
cmake --build build --config Release --target fabric-vision -j
```

---

## Translation Engine

[`engines/translation/`](engines/translation/) provides neural machine translation libraries on ggml:

- **Bergamot** (`fabric-translation`): CPU inference for Bergamot's tied-embedding intgemm8 Transformer models with an SSRU decoder, the models behind Firefox's offline translations.
- **IndicTrans** (`fabric-indictrans`): an encoder-decoder translation model for Indic languages, with beam search and SentencePiece tokenization.

They ship as libraries with tests, not as command-line tools:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DFABRIC_BUILD_TRANSLATION=ON -DBUILD_LLAMA=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build --config Release -j
ctest --test-dir build/engines/translation -C Release --output-on-failure
```

---

## Backends and Accelerators

All engines use the backends of the one in-tree ggml, so a backend chosen at build time serves every engine in that build.

| Platform | Backends |
| :-- | :-- |
| Linux (x86_64, ARM64) | CPU, Vulkan, CUDA, OpenCL; AMD XDNA NPU on Ryzen AI |
| macOS (Intel, Apple silicon) | CPU, Metal; Core ML on Apple silicon |
| Windows (x86_64) | CPU, Vulkan, CUDA |
| Android (ARM64) | CPU, Vulkan, OpenCL; Hexagon NPU |
| iOS | CPU, Metal, Core ML |

| Engine | CPU and GPU | Neural Engine and NPUs |
| :-- | :-- | :-- |
| LLM | CPU, Metal, Vulkan, CUDA, OpenCL and the other llama.cpp backends | Core ML sidecars, AMD XDNA |
| Speech and audio | CPU, Metal, Vulkan, OpenCL, CUDA; opt-in [WebGPU (Dawn)](engines/speech/README.md#webgpu-dawn) | Core ML sidecars, Hexagon and AMD XDNA, each for selected models |
| Diffusion | CPU, Metal, Vulkan, CUDA, OpenCL | Core ML sidecars |
| Vision | The ggml backends in the build | - |
| Translation | CPU; IndicTrans can also select a GPU device | - |

Model and backend coverage differ between engines; each engine's guide lists what has been validated.

**Apple Neural Engine (Core ML sidecars).** An opt-in sidecar runs part of a model on the Neural Engine while Metal runs the rest.

- LLM (`-DLLAMA_COREML=ON`, macOS 15 / iOS 18 or later): `--coreml-ffn` runs part of the Qwen3.8-27B prefill there, which took a 4372-token prompt from 341.7 to 470.5 tok/s on an M3 Ultra, and part of the Qwen3.5 (0.8B to 9B) prefill and batched decode, and `--coreml-model DIR` accelerates EmbeddingGemma 2 embeddings. If a model, build or context is unsupported, the model runs on Metal as usual. See [docs/coreml-ffn.md](docs/coreml-ffn.md) and [examples/embedding-coreml](examples/embedding-coreml/README.md).
- Speech and audio: encoders, vocoders and other stages of selected models. See [Apple Core ML sidecars](engines/speech/README.md#apple-core-ml-sidecars).
- Diffusion: the diffusion model and the tiny decoder of selected models. See the [Core ML guide](engines/diffusion/docs/coreml.md).

**AMD XDNA NPU.** A ggml backend (`-DGGML_XDNA=ON`, Linux) that runs part of a graph on the XDNA2 NPU of Ryzen AI processors (Strix Point, Strix Halo, Krackan) through XRT. It is built around Qwen3.5-style models from 0.8B to 9B, where single-token decode runs almost entirely on the NPU, and it also runs the EmbeddingGemma 2 embedding model. In the speech engine, [Parakeet](engines/speech/parakeet/docs/backends.md#amd-xdna-npu) and [ACE-Step](engines/speech/audiogen/docs/backends.md#amd-xdna-npu) can use it. See [ggml/src/ggml-xdna/README.md](ggml/src/ggml-xdna/README.md) for requirements, supported quantizations, `llama-server` behaviour, environment variables and troubleshooting.

**Qualcomm Hexagon NPU.** Selected speech models run on the Hexagon accelerator of Snapdragon devices with `--backend hexagon`. See [Hexagon NPU (Snapdragon)](engines/speech/README.md#hexagon-npu-snapdragon).

---

## Fabric Additions to llama.cpp

These capabilities are developed and maintained in qvac-fabric.

- **Cluster inference.** Run one model across GPUs on several machines over RPC (`-DGGML_RPC=ON`, one `ggml-rpc-server` per GPU on a private network). `--split-mode layer` splits layers across GPUs and overlaps prompt microbatches (pipeline parallelism). `--split-mode tensor` splits work within each layer to speed up decoding on supported models, and with 2, 4, 8 or 16 RPC devices the servers exchange partial results directly instead of through the main host. TCP works everywhere; on Linux, RDMA over RoCEv2 (`-DGGML_RPC_RDMA=ON`) is negotiated automatically and falls back to TCP. See the [RPC guide](tools/rpc/README.md) and the [multi-GPU guide](docs/multi-gpu.md).

  ```bash
  # On GPU host 1 and GPU host 2
  ./build/bin/ggml-rpc-server -H 192.168.88.10 -p 50052 --device CUDA0
  ./build/bin/ggml-rpc-server -H 192.168.88.11 -p 50052 --device CUDA0

  # On the main host
  ./build/bin/llama-cli -m model.gguf --rpc 192.168.88.10:50052,192.168.88.11:50052 \
      --device RPC0,RPC1 --split-mode tensor -ngl all
  ```

- **LoRA fine-tuning.** Native [LoRA](https://arxiv.org/abs/2106.09685) training on CPU, Vulkan, Metal and CUDA, including phones and integrated GPUs, and from iOS through the `llama.swiftui` example. It has FP32, FP16, Q8 and Q4 training paths, assistant-only masked loss for instruction tuning, checkpoints with resumable training, learning-rate schedulers with warmup, and adapter merging with `llama-export-lora`. It is verified with Qwen3, Qwen3.5 and Qwen3.6 (dense and MoE), Gemma3, and Gemma4 (dense and MoE). See the [fine-tuning guide](examples/training/README.md).
- **BitNet.** Inference and LoRA fine-tuning of [BitNet](https://arxiv.org/abs/2402.17764) ternary models through the TQ2_0 data type on CPU, Vulkan (with cooperative matrices where the device has them) and Metal, plus HuggingFace-to-GGUF conversion. The official [microsoft/BitNet](https://github.com/microsoft/BitNet) framework covers CPU and CUDA; this brings BitNet to Apple silicon, mobile GPUs (Adreno, Mali) and AMD and Intel GPUs. Example models: [bitnet_b1_58-xl](https://huggingface.co/gianni-cor/bitnet_b1_58-xl-TQ2_0) and [bitnet_b1_58-3B](https://huggingface.co/1bitLLM/bitnet_b1_58-3B).
- **Weight prefetch for offloaded models.** `-pw/--prefetch-weights 0|1|auto` overlaps CPU-to-GPU weight transfers with compute when only part of a model fits in VRAM. `auto` (the default) enables it for fitted dense models. The scheduler also exposes prefetch, reserve-size and shared-compute-buffer APIs (`ggml_backend_sched_*`) for embedding applications.
- **Local vector search (TurboVec).** `ggml-vector-index` is a standalone C library for on-device retrieval, separate from the llama runtime and server. It stores f32, q8 and q4 vectors and TurboVec 2-, 3- and 4-bit codes (a byte-exact port of [turbovec](https://github.com/ryancodrai/turbovec)), searches with exact top-k, ID filters and optional IVF, and persists snapshots with read-only mmap loading. Enable it with `-DGGML_VECTOR_INDEX=ON` and link `ggml::vector-index`. See the [vector index guide](docs/vector-index.md).
- **Apple Neural Engine and AMD XDNA NPU.** See [Backends and accelerators](#backends-and-accelerators).

---

## Relationship with llama.cpp

qvac-fabric is a maintained fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) and regularly synchronizes with upstream releases. The current upstream baseline is llama.cpp b12429.

All standard llama.cpp functionality, models and APIs remain compatible, and the [llama.cpp documentation](https://github.com/ggml-org/llama.cpp/tree/master/docs) applies to the shared functionality.

---

## Contributing

We welcome contributions! Please see our development workflow:

1. Fork the repository
2. Create a feature branch from `master`
3. Submit a pull request

---

## License

MIT License - see [LICENSE](LICENSE) for details.

qvac-fabric is built on [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and contributors. The diffusion engine derives from [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (MIT) and the speech engines include [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT); see [engines/diffusion/LICENSE](engines/diffusion/LICENSE) and [engines/speech/LICENSE](engines/speech/LICENSE). Model weights are not shipped and have their own terms, listed in each engine's guide.

---

## Dependencies

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [stb-image](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [minja](https://github.com/google/minja) - Minimal Jinja parser in C++, used by various tools/examples - MIT License
- [linenoise.cpp](./tools/run/linenoise.cpp/linenoise.cpp) - C++ library that provides readline-like line editing capabilities, used by `llama-run` - BSD 2-Clause License
- [curl](https://curl.se/) - Client-side URL transfer library, used by various tools/examples - [CURL License](https://curl.se/docs/copyright.html)
- [miniaudio.h](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
