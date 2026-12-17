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
| [Speech and audio](#speech-and-audio-engines) | [`engines/speech/`](engines/speech/README.md) | Speech-to-text, speaker diarization, end-of-turn detection, text-to-speech, voice cloning, sound effects, speech-to-speech, speech enhancement, music generation, and a voice conversation pipeline | `-DFABRIC_BUILD_SPEECH=ON` |
| [Diffusion](#diffusion-engine) | [`engines/diffusion/`](engines/diffusion/README.md) | Text-to-image, image editing, text- and image-to-video, upscaling | `-DFABRIC_BUILD_DIFFUSION=ON` |
| [Vision](#vision-engine) | [`engines/vision/`](engines/vision/README.md) | Image classification, place recognition, stereo depth, object pose estimation and instance segmentation | `-DFABRIC_BUILD_VISION=ON` |
| [Translation](#translation-engine) | [`engines/translation/`](engines/translation/) | Neural machine translation libraries (Bergamot and IndicTrans) | `-DFABRIC_BUILD_TRANSLATION=ON` |

The flags combine: one configure can build any set of engines. Add `-DBUILD_LLAMA=OFF` to build only `ggml` and the engines you selected.

---

## Quick Start

```bash
git clone https://github.com/tetherto/qvac-fabric.git
cd qvac-fabric

# LLM only (CPU, plus Metal on Apple silicon)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j

# LLM, speech and audio, and diffusion (with the diffusion CLI) in one build
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DFABRIC_BUILD_SPEECH=ON -DFABRIC_BUILD_DIFFUSION=ON -DSD_BUILD_EXAMPLES=ON
cmake --build build --config Release -j
```

Pick the GPU or NPU backend with the usual ggml options. They apply to every engine in the build:

```bash
cmake -B build -DGGML_VULKAN=ON    # Android, Windows, Linux
cmake -B build -DGGML_METAL=ON     # macOS, iOS
cmake -B build -DGGML_CUDA=ON      # NVIDIA
cmake -B build -DGGML_METAL=ON -DLLAMA_COREML=ON    # LLM Core ML / Neural Engine sidecars (macOS 15+)
cmake -B build -DGGML_XDNA=ON -DGGML_OPENMP=ON \
      -DGGML_XDNA_GEMM_PYTHON=$HOME/aie-env/bin/python   # AMD XDNA NPU (Linux, Strix-class APUs)
```

Executables land in `build/bin/`. The per-engine sections below show a first run for each engine. See [docs/build.md](docs/build.md) for detailed build instructions.

---

## LLM Engine

The LLM engine is llama.cpp plus qvac-fabric's own extensions. Any GGUF model that llama.cpp supports runs here, and the llama.cpp tools work as usual: `llama-cli`, `llama-server`, `llama-bench`, `llama-mtmd-cli` and the rest.

### Quick start

```bash
# Chat with a model, offloading all layers to the GPU
./build/bin/llama-cli -m model.gguf -ngl 99 -c 4096 -p "Explain quantum computing in simple terms"

# Serve an OpenAI-compatible API on http://localhost:8080
./build/bin/llama-server -m model.gguf -ngl 99
```

The sections below cover the capabilities that are developed and maintained in qvac-fabric.

### Cluster Inference

Run inference across GPUs on multiple machines using RPC. TCP is supported by default; **RDMA is Linux-only**, with compatible RoCEv2 adapters and `libibverbs`, and is negotiated automatically.

Build with `-DGGML_RPC=ON` and the GPU backend for each host. For RDMA, also set `-DGGML_RPC_RDMA=ON` on the Linux client and servers, with `libibverbs` installed (see the [RPC Guide](tools/rpc/README.md)). Start one server per GPU on a private network:

```bash
# Run on GPU host 1 and GPU host 2, respectively
./build/bin/ggml-rpc-server -H 192.168.88.10 -p 50052 --device CUDA0
./build/bin/ggml-rpc-server -H 192.168.88.11 -p 50052 --device CUDA0
```

#### Pipeline Parallelism

Split layers across GPUs and overlap prompt microbatches. Use one endpoint per stage and a batch larger than the microbatch. On the main host:

```bash
./build/bin/llama-cli -m model.gguf --rpc 192.168.88.10:50052,192.168.88.11:50052 \
    --device RPC0,RPC1 --split-mode layer -ngl all -b 2048 -ub 256
```

#### Tensor Parallelism

Split work within each layer across GPUs to accelerate decoding for supported models. Fast network links help because the GPUs exchange results frequently. Using the same servers:

```bash
./build/bin/llama-cli -m model.gguf --rpc 192.168.88.10:50052,192.168.88.11:50052 \
    --device RPC0,RPC1 --split-mode tensor -ngl all
```

#### Direct All-Reduce and RDMA Transport

Tensor split across a power-of-two number of RPC devices (2, 4, 8, 16) uses a direct recursive-doubling (butterfly) all-reduce between the servers, so partial results no longer pass through the main host. Asynchronous RPC transfers and events (protocol 113) let layer split overlap microbatches across stages. Shared builds load `libibverbs` at runtime, so hosts without RDMA fall back to TCP automatically. All servers and the client must run the same protocol version; the direct communicator is for trusted private networks only. See the [RPC Guide](tools/rpc/README.md).

### LoRA Fine-Tuning

`qvac-fabric` provides native [LoRA](https://arxiv.org/abs/2106.09685) (Low-Rank Adaptation) fine-tuning across CPU, Vulkan, and Metal backends. The training pipeline runs directly on consumer hardware, including mobile phones and integrated GPUs.

- Multi-backend GPU training on CPU, Vulkan (NVIDIA, AMD, Intel, Mali, Adreno), Metal (Apple) and CUDA
- Backward kernels for GELU/GEGLU/SIGLU, L2-norm, MoE `mul_mat_id`, flash attention, SSM-conv and gated-delta-net, plus quantized `out_prod` on Vulkan
- On-device fine-tuning from iOS via the `llama.swiftui` example (`FinetuneBridge`)
- FP32, FP16, Q8, and Q4 training paths
- Supervised instruction-tuning via assistant-only masked loss (SFT)
- Checkpoint saving, optimizer-state save/load, resumable training and stop requests (`llama_opt_*` / `llama_lora_*` C API)
- Learning rate schedulers (constant, cosine, linear) with warmup support
- LoRA adapter merging into base models via **llama-export-lora**
- Verified compatibility with Qwen3, Qwen3.5 and Qwen3.6 (dense and MoE), Gemma3, and Gemma4 (dense and MoE) model architectures

For usage details and CLI reference, see the [Finetuning Guide](examples/training/README.md).

### TurboVec / Local Vector Search

`ggml-vector-index` provides a standalone C API for local vector search, including compressed CPU indexes for applications that need on-device retrieval.

- **Storage**: full-precision f32, generic q8 and packed q4, plus TurboVec 2-, 3- and 4-bit modes (a byte-exact port of [turbovec](https://github.com/ryancodrai/turbovec) 1.1.2, dimensions up to 16384) with scalar, NEON, and AVX2 scoring paths.
- **Search**: exact top-k scans, filtering by caller-provided IDs, reusable prepared filters, and optional IVF search for approximate candidate selection.
- **Persistence**: index snapshots, with read-only mmap loading and incremental mutation logs for the generic storage modes. TurboVec writes turbovec's own v8 files, in memory or on disk, and saves incrementally with crash-safe `sync`.

The library is disabled by default. Enable it with `-DGGML_VECTOR_INDEX=ON` and link `ggml::vector-index` explicitly; it is not integrated into the llama runtime or server. See the [Vector Index Guide](docs/vector-index.md) for supported dimensions, API usage, persistence contracts, and benchmarks.

### Apple Neural Engine via Core ML *(exclusive)*

Opt-in Core ML sidecars run part of the workload on the Apple Neural Engine (ANE) while Metal runs the rest, freeing GPU time on Apple silicon. Build with `-DLLAMA_COREML=ON` (macOS 15 / iOS 18 or later, Metal backend). If a model, build or context is unsupported, the sidecar logs a warning and the model runs on Metal as usual.

- **Qwen3.8-27B prefill** (`--coreml-ffn`): part of each prefill FFN runs on the Neural Engines, and decode stays on Metal. On an M3 Ultra with `Qwen3.8-27B-Q4_0`, prefill of a 4372-token prompt rose from 341.7 to 470.5 tok/s, with KL divergence from Metal's logits of 1e-5 to 7e-5.
  - Only prompt batches of 256 or more tokens use the Neural Engine.
  - The split between Metal and Core ML adapts to the chip (two Neural Engines on Ultra parts, one elsewhere) and can be overridden with `--coreml-ffn-split`.
  - The Core ML programs (4.5-9 GB) compile on first start in about 1-2 minutes into `--coreml-ffn-cache`; later starts load them in about 3 s.
  - It currently supports the Qwen3.8-27B shape (64 layers, 5120 hidden, 17408 FFN).
- **Qwen3.5-0.8B/2B/4B/9B prefill and batched decode** (`--coreml-ffn`): batches of 32 or more tokens (64 on 0.8B) use the Neural Engine, so decoding that many sequences together does too, as in `llama-server -np 64`. On a MacBook Air M4, decode of 64 sequences rose 33% on 2B, 39% on 4B and 49% on 9B; `--coreml-ffn-min-tokens` overrides the threshold.
- **EmbeddingGemma 2 embeddings** (`--coreml-model DIR`): ANE acceleration for the embedding API, CLI and server. Short texts are packed into fixed 256-token windows, predictions can be pipelined asynchronously (`--coreml-max-inflight 1..8`), and output order and normalization match the regular path. An exporter, a compute-plan tool and a benchmark are in [examples/embedding-coreml](examples/embedding-coreml/README.md).
- **Library integration**: `llama_supports_coreml()`, `llama_set_coreml_model()` and `llama_set_coreml_ffn()` configure the sidecars from native apps and addons. Each context owns its Core ML models and worker, and a failed configuration leaves the previous one unchanged. Applications only provide a writable cache directory; no Python exporter is needed at run time. `-DLLAMA_COREML_FFN=ON/OFF` selects only the FFN or only the embedding sidecar.

```bash
cmake -B build -DLLAMA_COREML=ON
cmake --build build --target llama-server
build/bin/llama-server -m Qwen3.8-27B-Q4_0.gguf --coreml-ffn
```

See [docs/coreml-ffn.md](docs/coreml-ffn.md) for the full guide.

### AMD XDNA (NPU) Backend *(exclusive)*

A ggml backend that runs part of a graph on the AMD XDNA2 NPU (Ryzen AI: Strix Point, Strix Halo, Krackan) through XRT. It is built around Qwen3.5-style models with gated-delta-net layers, where single-token decode runs almost entirely on the NPU array. The EmbeddingGemma 2 embedding model also runs, checked against the CPU by `test-xdna-embedding`. See [ggml/src/ggml-xdna/README.md](ggml/src/ggml-xdna/README.md) for build, environment variables and troubleshooting.

- **Matrix multiplication**: BF16, F16, Q4_K, Q5_K and Q6_K weights with F32 activations. Decode GEMV keeps weights quantized in memory and applies group parameters on the accumulator. Small batches use a decode GEMM and larger prefill batches use a prefill GEMM, with an int8 path for K-quants.
- **Fused decode layer**: one design holds the whole recurrent layer of a decode token (conv, norm, gated delta net, gated epilogue, projections and the FFN transition), with the recurrent state kept on the device between tokens.
- **Prefill ops**: gated-delta-net and flash-attention kernels run on the array above size thresholds. Below them the host is faster and cheaper per token, so the backend leaves them there.
- **Wider models**: besides the 0.8B, the fused decode layers run Qwen3.5 2B, 4B and 9B (residual widths up to 4096), by default for the quantizations they cover. On a Ryzen AI MAX+ 395 their Q4_K_M decode takes 36-44% less package energy per token above idle than the host decode, at 41-47% of its speed; `GGML_XDNA_FUSED_WIDE=0` restores the faster host decode. A model wider than 1024 whose layers are not Qwen3.5's keeps the host decode.
- **llama-server**: with the default four slots, requests that run one at a time decode their attention on the NPU. While two requests overlap, their attention runs on the host, and the later request's decode attention stays there until it ends. `-np 1` keeps every request's decode attention on the NPU.
- **Packaging**: it can be built as a loadable module (`GGML_BACKEND_DL`), with the kernel artifacts installed next to the library.

Requires Linux with an NPU2 device (`/dev/accel/accel0`), XRT 2.25.x under `/opt/xilinx/xrt`, `uuid-dev`, and a Python environment with mlir-aie (IRON) 1.4.3 to compile the kernels at build time. Enable with `-DGGML_XDNA=ON`. All llama contexts in a process share one backend context and take turns on the array.

### BitNet Inference and Fine-Tuning

Native support for [BitNet](https://arxiv.org/abs/2402.17764) ternary quantized models via the TQ2_0 data type, enabling efficient inference and LoRA fine-tuning of models such as [bitnet_b1_58-xl](https://huggingface.co/gianni-cor/bitnet_b1_58-xl-TQ2_0) on resource-constrained devices.

The official [microsoft/BitNet](https://github.com/microsoft/BitNet) inference framework provides optimized CPU kernels and GPU support limited to CUDA. `qvac-fabric` **extends** BitNet to all major GPU backends -- Vulkan, Metal, and CPU -- bringing cross-platform GPU-accelerated BitNet inference and on-device fine-tuning to hardware not covered by the upstream framework, including Apple Silicon, mobile GPUs (Adreno, Mali), and AMD/Intel discrete GPUs. Compatible with models such as [bitnet_b1_58-3B](https://huggingface.co/1bitLLM/bitnet_b1_58-3B).

- **Backends**: Vulkan, Metal and CPU TQ2_0 quantization support
- **Training**: LoRA fine-tuning of BitNet models on Vulkan, Metal, and CPU backends
- **Conversion**: HuggingFace-to-GGUF conversion for BitNet model architectures
- Cooperative matrix (coopmat) support for Vulkan devices that expose the extension

### Weight Prefetch for Offloaded Models

`-pw/--prefetch-weights 0|1|auto` overlaps CPU-to-GPU weight transfers with compute when only part of a model fits in VRAM. `auto` (the default) enables it for fitted dense models. The scheduler also exposes prefetch, reserve-size and shared-compute-buffer APIs (`ggml_backend_sched_*`) for embedding applications.

---

## Speech and Audio Engines

[`engines/speech/`](engines/speech/README.md) holds the speech and audio engines. They run without Python, PyTorch, NeMo or ONNX Runtime at inference time, on Linux, macOS, Windows, Android and iOS.

### What they can do

| Engine | Models | Capabilities |
| :-- | :-- | :-- |
| [Whisper](engines/speech/docs/WHISPER.md) | Whisper tiny to large-v3 and large-v3-turbo; Silero VAD v5.1.2 / v6.2.0 | Speech-to-text in many languages, translation into English, voice activity detection, tinydiarize speaker turns |
| [Parakeet](engines/speech/parakeet/README.md) | Parakeet CTC, RNN-T and TDT, TranscribePsy and TranscribePsy2 (with Clean Mode), IndicConformer, Nemotron 3.5 ASR, realtime EOU, Sortformer, Nemotron 3 Diarization, MOSS-Transcribe-Diarize | Offline, streaming and long-form speech-to-text, end-of-turn detection, speaker diarization (up to four speakers with Sortformer, eight with Nemotron), one-pass transcription with speakers, timestamps and hotwords |
| [TTS](engines/speech/tts/README.md) | Chatterbox Turbo / Multilingual, Supertonic 1/2/3, Parler mini / large / Indic, CosyVoice3, Audio8, Pocket TTS, MOSS-TTS-v1.5 / MOSS-TTSD | Text-to-speech with preset, described or cloned voices, streaming output and multi-speaker dialogue, depending on the model |
| TTS | MOSS-SoundEffect-v2, MOSS-Speech, LavaSR | Sound-effect generation, spoken replies (speech-to-speech), speech denoising and bandwidth extension |
| [AudioGen](engines/speech/audiogen/README.md) | ACE-Step v15 turbo / sft / base, MiniMax-Music3 | Stereo music from a caption and lyrics, covers of a source track, editing, and stem generation (ACE-Step base); MiniMax-Music3 is desktop-only |
| [Conversation](engines/speech/conversation/README.md) | TranscribePsy EU or Whisper for ASR; a local GGUF language model (BotPsy, Qwen3.5 2B, Qwen3 4B Instruct or a compatible model); Supertonic, Pocket, Parler, Chatterbox, CosyVoice3 or Audio8 for TTS | A local voice assistant: microphone to speech-to-text to language model to text-to-speech, which you can interrupt by speaking |

Backends: CPU, Metal, Vulkan, OpenCL and CUDA, with opt-in [WebGPU (Dawn)](engines/speech/README.md#webgpu-dawn). Selected models also run on the [Qualcomm Hexagon NPU](engines/speech/README.md#hexagon-npu-snapdragon), the AMD XDNA NPU (Parakeet and ACE-Step), or with [Apple Core ML sidecars](engines/speech/README.md#apple-core-ml-sidecars) on the Neural Engine. Every engine also offers a metadata-only memory-fit preflight, which checks whether a model fits on a device without loading its weights. Validation varies by model and backend; the engine guides list what was measured.

### Quick start

```bash
# Build ggml and the speech engines (add -DSPEECH_BUILD_TESTS=ON for their tests)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DFABRIC_BUILD_SPEECH=ON -DBUILD_LLAMA=OFF
cmake --build build --config Release -j

# Transcribe the bundled sample with Parakeet, using TranscribePsy-250M-EU-sub
# (speech-to-text in eight European languages, ready-made GGUF, ~305 MB)
mkdir -p models
curl -L -o models/transcribepsy-250m-eu-sub.gguf \
    https://huggingface.co/qvac/TranscribePsy-250M-EU-sub-gguf/resolve/main/transcribepsy-250m-eu-sub.gguf
./build/bin/parakeet --model models/transcribepsy-250m-eu-sub.gguf \
    --wav engines/speech/parakeet/test/samples/jfk.wav --n-gpu-layers 1
```

`--n-gpu-layers 1` runs the model on the GPU backend in the build; leave it out to stay on the CPU. The [Parakeet guide](engines/speech/parakeet/README.md) lists the other checkpoints (Parakeet TDT and CTC, Nemotron, Sortformer diarization and more) and how to convert them.

The other engines have their own command-line tools: `whisper-cli` for Whisper, `moss-transcribe` for transcription with speakers; `tts-cli`, `supertonic-cli`, `cosyvoice-cli`, `pocket-cli` and `moss-cli` for speech synthesis; and `music-cli` for music. [engines/speech/docs/CLI.md](engines/speech/docs/CLI.md) lists every tool with examples and where to get each model's weights. [engines/speech/docs/BUILD.md](engines/speech/docs/BUILD.md) covers the per-engine build options (`SPEECH_BUILD_WHISPER`, `SPEECH_BUILD_PARAKEET`, `SPEECH_BUILD_TTS`, `SPEECH_BUILD_AUDIOGEN`).

To build the conversation engine, keep the LLM engine on and add `-DSPEECH_BUILD_CONVERSATION=ON`:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DFABRIC_BUILD_SPEECH=ON -DSPEECH_BUILD_CONVERSATION=ON
cmake --build build --config Release -j
```

It includes the native `qvac-conversation-cli` and a Node.js terminal view with no external npm dependencies. Other frontends can consume its JSON event interface.

---

## Diffusion Engine

[`engines/diffusion/`](engines/diffusion/README.md) is a port of [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), taken from `tetherto/qvac-ext-stable-diffusion.cpp` at `08a5801475eb6d6adf08c5f214027492b394ffd1` (branch `2026-11-01`), and built against qvac-fabric's ggml.

### What it can do

- **Text-to-image**: SD 1.x / 2.x / SD-Turbo, SDXL / SDXL-Turbo, SD3 / SD3.5, FLUX.1, FLUX.2 and FLUX.3 Klein, Qwen-Image and Qwen-Image 2.1, Z-Image, Chroma, Lens, PiD, Krea2, Ideogram4, MOSS-Image, PixArt and more. The [engine README](engines/diffusion/README.md#features) has the full list.
- **Image editing**: FLUX.1-Kontext, the Qwen-Image-Edit series, LongCat, Boogu, Mage-Flow, LLaDA-Image and Fibo 2.0 edit models.
- **Video**: Wan2.1 / Wan2.2, LTX-2.3 / LTX-2.5, HunyuanVideo 1.5, MiniMax-H3 and LingBot-Video.
- **Control and adapters**: LoRA, LCM / LCM-LoRA, ControlNet (SD 1.5), PhotoMaker, IP-Adapter and ADetailer.
- **Speed and memory**: flash attention, VAE tiling, TAESD fast latent decoding, ESRGAN upscaling and step caching. On Apple devices, the UNet of SD 1.x / 2.x and SDXL models can run on the Neural Engine through a [Core ML sidecar](engines/diffusion/docs/coreml.md).
- **Weights**: PyTorch checkpoints, safetensors and GGUF, with a built-in convert mode to GGUF or safetensors.

### Quick start

```bash
# Build ggml and the diffusion engine with its CLI
cmake -B build -DCMAKE_BUILD_TYPE=Release -DFABRIC_BUILD_DIFFUSION=ON -DBUILD_LLAMA=OFF -DSD_BUILD_EXAMPLES=ON
cmake --build build --config Release -j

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

Diffusion requires at least 160 bytes for GGML tensor names, so enabling it sets `GGML_MAX_NAME=160` for the whole build. Build GGML and all of its consumers together with the same `GGML_MAX_NAME` setting. To build the engine on its own against an installed compatible GGML, configure `engines/diffusion` with `-DSD_USE_SYSTEM_GGML=ON`. Add `-DSD_BUILD_TESTS=ON` and run `ctest --test-dir build/engines/diffusion -C Release` for the model-free tests.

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
- **IndicTrans** (`fabric-indictrans`): an encoder-decoder translation model for Indic languages, with beam search and SentencePiece tokenization. It needs SentencePiece installed and is enabled with `-DTRANSLATION_BUILD_INDICTRANS=ON`.

They ship as libraries with tests, not as command-line tools:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DFABRIC_BUILD_TRANSLATION=ON -DBUILD_LLAMA=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build --config Release -j
ctest --test-dir build/engines/translation -C Release --output-on-failure
```

---

## Supported Platforms

| Platform | Backend | Status |
| :-- | :-- | :--: |
| Linux (x86_64, ARM64) | CPU, Vulkan, CUDA, OpenCL | ✅ Full support |
| Linux (Ryzen AI / Strix) | XDNA NPU (XDNA2) | ✅ Inference backend |
| macOS (Intel, Apple Silicon) | CPU, Metal, Core ML (Apple silicon) | ✅ Full support |
| Windows (x86_64) | CPU, Vulkan, CUDA | ✅ Full support |
| Android (ARM64) | CPU, Vulkan, OpenCL, Hexagon NPU (speech) | ✅ Full support |
| iOS | CPU, Metal, Core ML | ✅ Full support |

Model and backend coverage differ between engines; each engine's guide lists what has been validated.

---

## Relationship with llama.cpp

qvac-fabric is a maintained fork of [llama.cpp](https://github.com/ggml-org/llama.cpp). The project regularly synchronizes with upstream releases to incorporate improvements, bug fixes, and new model support, while extending the engine with capabilities not present in the upstream project.

**Current upstream baseline:** llama.cpp b12429

### Upstream Compatibility

All standard llama.cpp functionality, models, and APIs remain fully compatible.

- Any GGUF model supported by llama.cpp is supported by qvac-fabric
- Existing llama.cpp documentation applies to shared functionality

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

For additional documentation, refer to the [llama.cpp documentation](https://github.com/ggml-org/llama.cpp/tree/master/docs).

## Dependencies

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [stb-image](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [minja](https://github.com/google/minja) - Minimal Jinja parser in C++, used by various tools/examples - MIT License
- [linenoise.cpp](./tools/run/linenoise.cpp/linenoise.cpp) - C++ library that provides readline-like line editing capabilities, used by `llama-run` - BSD 2-Clause License
- [curl](https://curl.se/) - Client-side URL transfer library, used by various tools/examples - [CURL License](https://curl.se/docs/copyright.html)
- [miniaudio.h](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
