# Multimodal Support in llama.cpp

This directory provides multimodal capabilities for `llama.cpp`. Initially intended as a showcase for running LLaVA models, its scope has expanded significantly over time to include various other vision-capable models. As a result, LLaVA is no longer the only multimodal architecture supported.

> [!IMPORTANT]
>
> Multimodal support can be viewed as a sub-project within `llama.cpp`. It is under **very heavy development**, and **breaking changes are expected**.

The naming and structure related to multimodal support have evolved, which might cause some confusion. Here's a brief timeline to clarify:

- [#3436](https://github.com/ggml-org/llama.cpp/pull/3436): Initial support for LLaVA 1.5 was added, introducing `llava.cpp` and `clip.cpp`. The `llava-cli` binary was created for model interaction.
- [#4954](https://github.com/ggml-org/llama.cpp/pull/4954): Support for MobileVLM was added, becoming the second vision model supported. This built upon the existing `llava.cpp`, `clip.cpp`, and `llava-cli` infrastructure.
- **Expansion & Fragmentation:** Many new models were subsequently added (e.g., [#7599](https://github.com/ggml-org/llama.cpp/pull/7599), [#10361](https://github.com/ggml-org/llama.cpp/pull/10361), [#12344](https://github.com/ggml-org/llama.cpp/pull/12344), and others). However, `llava-cli` lacked support for the increasingly complex chat templates required by these models. This led to the creation of model-specific binaries like `qwen2vl-cli`, `minicpmv-cli`, and `gemma3-cli`. While functional, this proliferation of command-line tools became confusing for users.
- [#12849](https://github.com/ggml-org/llama.cpp/pull/12849): `libmtmd` was introduced as a replacement for `llava.cpp`. Its goals include providing a single, unified command-line interface, improving the user/developer experience (UX/DX), and supporting both audio and image inputs.
- [#13012](https://github.com/ggml-org/llama.cpp/pull/13012): `mtmd-cli` was added, consolidating the various model-specific CLIs into a single tool powered by `libmtmd`.

## Pre-quantized models

See the list of pre-quantized model [here](../../docs/multimodal.md)

## Cohere Transcribe 2.0

Convert the checkpoint into a decoder GGUF and an audio encoder GGUF. Both files
must come from the same checkpoint.

```sh
python convert_hf_to_gguf.py /path/to/cohere-transcribe-2.0 --outtype bf16 --outfile cohere-decoder.gguf
python convert_hf_to_gguf.py /path/to/cohere-transcribe-2.0 --mmproj --outtype bf16 --outfile cohere-encoder.gguf
cmake --build build --target llama-mtmd-cli
build/bin/llama-mtmd-cli -m cohere-decoder.gguf --mmproj cohere-encoder.gguf \
  --audio sample.wav -p '<__media__>' --jinja --temp 0 -n 512 \
  -sys '<|verbatim|><|en|>'
```

Omit `-sys` for verbatim transcription with automatic language selection. Use
`<|clean|>` to remove disfluencies and `<|unklang|>` for automatic language
selection with either mode. To run both model components on CPU, pass
`-ngl 0 --no-mmproj-offload`. The CLI returns text from each audio chunk.
The decoder and encoder graphs are based on [llama.cpp #34034](https://github.com/ggml-org/llama.cpp/pull/34034).

### Word timestamps and forced alignment

Reconvert the audio encoder GGUF to include the two alignment heads. Use
`alignment_tokenizer/tokenizer.json` from the same checkpoint.

```sh
cmake --build build --target cohere-cli
build/bin/cohere-cli cohere-decoder.gguf cohere-encoder.gguf \
  /path/to/alignment_tokenizer/tokenizer.json sample.wav en verbatim
build/bin/cohere-cli --json cohere-decoder.gguf cohere-encoder.gguf \
  /path/to/alignment_tokenizer/tokenizer.json sample.wav en verbatim --reference-file transcript.txt
```

The first command transcribes and times the generated text using the same encoder
pass. The second aligns a supplied transcript and loads only the text vocabulary
from the decoder GGUF. Use `ja` or `zh` for piece-level timestamps, or `auto`
to infer segmentation from the transcript. Prefix the arguments with `--cpu` to
run on CPU.

The terminal output lists each word with its time in seconds. With `--json`,
each entry includes both the CTC span and the final span. The `refined` flag
reports whether boundary refinement succeeded.

`mtmd_cohere_run_file` exposes the same operation to native callers. Load the
backends before calling it. Set `reference_text` to `NULL` to transcribe or
provide the transcript to align. The function returns 0 with JSON output or 1
with an error message. Release the returned string with
`mtmd_cohere_free_string`.

### Core ML encoder FFN on Apple devices

Build `cohere-cli` with `-DLLAMA_COREML_FFN=ON` and a linked Metal backend,
then pass `--coreml-ffn-cache DIR` before the GGUF paths. Use a cache directory
that only you can write to. Fabric compiles the sidecars from the encoder GGUF on
first use and reuses them across launches. This feature requires macOS 15 or
iOS 18 and shared buffers on the default Metal device.

The first feed-forward block in encoder layers 13–48 splits its intermediate
channels between Metal and a Core ML program configured for CPU and Neural
Engine. The sidecar uses FP16 weights and works with transcription and forced
alignment. Slices below 96 encoder frames use the regular graph. The decoder
continues to use its configured llama backend.

Native callers can use `mtmd_cohere_run_file_with_coreml` with a cache path or
set `mtmd_context_params.coreml_ffn_cache` when they manage their own MTMD
context. A null path keeps the default inference path.

### Alignment tensors

The libmtmd C API accepts text prepared by the alignment tokenizer. Call
`mtmd_audio_alignment_encode` for each chunk and keep the returned object alive
while reading its borrowed logit view. The CTC scores are frame-major at 80 ms
intervals, and the boundary scores contain a start and an end logit per 10 ms
frame. Pass `output_embeddings=true` to populate `mtmd_get_output_embd` for
transcription from the same encoder pass. A failed encode returns `NULL`.

Pass the views in audio order to `mtmd_audio_alignment_decode_chunks`, along
with the CTC labels excluding the blank and the number of labels per word.
Allocate one output span per word in each result buffer. Spans are expressed in
10 ms frames with exclusive ends. The decode function returns 1 for refined
spans, 0 when both buffers contain the CTC spans, or -1 on error.

## How it works and what is `mmproj`?

Multimodal support in `llama.cpp` works by encoding images into embeddings using a separate model component, and then feeding these embeddings into the language model.

This approach keeps the multimodal components distinct from the core `libllama` library. Separating these allows for faster, independent development cycles. While many modern vision models are based on Vision Transformers (ViTs), their specific pre-processing and projection steps can vary significantly. Integrating this diverse complexity directly into `libllama` is currently challenging.

Consequently, running a multimodal model typically requires two GGUF files:
1.  The standard language model file.
2.  A corresponding **multimodal projector (`mmproj`)** file, which handles the image encoding and projection.

## What is `libmtmd`?

As outlined in the history, `libmtmd` is the modern library designed to replace the original `llava.cpp` implementation for handling multimodal inputs.

Originally built upon `clip.cpp` (similar to `llava.cpp`), `libmtmd` offers several advantages:
- **Unified Interface:** Aims to consolidate interaction for various multimodal models.
- **Improved UX/DX:** Features a more intuitive API, inspired by the `Processor` class in the Hugging Face `transformers` library.
- **Flexibility:** Designed to support multiple input types (text, audio, images) while respecting the wide variety of chat templates used by different models.

## Logging Configuration

By default, `libmtmd` logs messages directly to stderr. To integrate `libmtmd` logging with your application's logging system, you can use the `mtmd_log_set()` function (or its backward-compatible alias `mtmd_log_set_llama_callback()`) to redirect all mtmd logs through llama's logging callback.

**Example usage:**

```c
#include "llama.h"
#include "mtmd.h"

// Your custom logging callback
void my_log_callback(ggml_log_level level, const char * text, void * user_data) {
    // Your logging logic here
    printf("[%d] %s", level, text);
}

int main() {
    // Set up llama's logging
    llama_log_set(my_log_callback, NULL);
    
    // Redirect mtmd logging to use the same callback
    mtmd_log_set(my_log_callback, NULL);
    
    // Now all mtmd logs will use your custom callback
    mtmd_context * ctx = mtmd_init_from_file(...);
    // ...
}
```

This ensures that all logging from `libmtmd`, including the vision and audio encoders, is routed through your application's logging system consistently.

## How to obtain `mmproj`

Multimodal projector (`mmproj`) files are specific to each model architecture.

For the following models, you can use `convert_hf_to_gguf.py` with `--mmproj` flag to get the `mmproj` file:
- [Gemma 3](https://huggingface.co/collections/google/gemma-3-release-67c6c6f89c4f76621268bb6d) ; See the guide [here](../../docs/multimodal/gemma3.md) - Note: 1B variant does not have vision support
- SmolVLM (from [HuggingFaceTB](https://huggingface.co/HuggingFaceTB))
- SmolVLM2 (from [HuggingFaceTB](https://huggingface.co/HuggingFaceTB))
- [Pixtral 12B](https://huggingface.co/mistral-community/pixtral-12b) - only works with `transformers`-compatible checkpoint
- Qwen 2 VL and Qwen 2.5 VL (from [Qwen](https://huggingface.co/Qwen))
- [Mistral Small 3.1 24B](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503)
- InternVL 2.5 and InternVL 3 from [OpenGVLab](https://huggingface.co/OpenGVLab) (note: we don't support conversion of `InternVL3-*-hf` model, only non-HF version is supported ; `InternLM2Model` **text** model is not supported)
- [MiniCPM-V 4.6](https://huggingface.co/openbmb/MiniCPM-V-4_6) ; See the guide [here](../../docs/multimodal/minicpmv4.6.md) - requires the standard `transformers` v5.7.0+ checkpoint

For older models, please refer to the relevant guide for instructions on how to obtain or create them:

NOTE: conversion scripts are located under `tools/mtmd/legacy-models`

- [LLaVA](../../docs/multimodal/llava.md)
- [MobileVLM](../../docs/multimodal/MobileVLM.md)
- [GLM-Edge](../../docs/multimodal/glmedge.md)
- [MiniCPM-V 2.5](../../docs/multimodal/minicpmv2.5.md)
- [MiniCPM-V 2.6](../../docs/multimodal/minicpmv2.6.md)
- [MiniCPM-o 2.6](../../docs/multimodal/minicpmo2.6.md)
- [MiniCPM-V 4.0](../../docs/multimodal/minicpmv4.0.md)
- [MiniCPM-o 4.0](../../docs/multimodal/minicpmo4.0.md)
- [MiniCPM-V 4.5](../../docs/multimodal/minicpmv4.5.md)
- [IBM Granite Vision](../../docs/multimodal/granitevision.md)
