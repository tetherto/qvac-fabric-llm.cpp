# Qwen Core ML FFN sidecar

Opt-in Core ML sidecar for Qwen3.5-0.8B, 2B, 4B and 9B prefill and batched decode, Qwen3.8-27B prefill, and for the Qwen3.5-0.8B, 2B, 4B and 9B vision encoders, on Apple Silicon: part of each FFN runs through Core ML while Metal runs the rest. The runtime requests CPU and Neural Engine compute units; Core ML selects operation placement. [Vision encoder](#vision-encoder) covers the vision sidecar; the other sections describe the text sidecar.

## Command line

The sidecar is off by default. Build with `-DLLAMA_COREML=ON` (macOS 15 or later, Metal backend linked) and add `--coreml-ffn` (or set `LLAMA_ARG_COREML_FFN=1`) to `llama-server`, `llama-cli` or any other tool that uses `common`. `--no-coreml-ffn` (or `LLAMA_ARG_COREML_FFN=0`) turns it off again. `LLAMA_ARG_COREML_FFN` takes `true`, `1`, `on` or `enabled` and `false`, `0`, `off` or `disabled`; in the environment, any other value stops the tool at startup. The older `LLAMA_COREML=1` still works but is deprecated: in the environment when neither `LLAMA_ARG_COREML_FFN` nor `LLAMA_ARG_NO_COREML_FFN` is set, and in a preset or `config.ini` section with no other key for `--coreml-ffn`:

```sh
cmake -S . -B build -DLLAMA_COREML=ON
cmake --build build --target llama-server -j 8
build/bin/llama-server -m Qwen3.8-27B-Q4_0.gguf --coreml-ffn
```

The same `--coreml-ffn` flag enables all these models and selects the split automatically. For the supported Qwen3.5 shapes (0.8B and 2B with 24 layers, 4B and 9B with 32 layers), the Metal FFN channel count equals the model's hidden dimension, with one Core ML program per layer. Qwen3.8-27B keeps its existing hardware-dependent defaults:

| Model | Automatic split |
| --- | --- |
| Qwen3.5-0.8B | `1024x1` |
| Qwen3.5-2B | `2048x1` |
| Qwen3.5-4B | `2560x1` |
| Qwen3.5-9B | `4096x1` |
| Qwen3.8-27B | `8192x2` on chips with two Neural Engines (Ultra), or `11264x1` otherwise |

`--coreml-ffn-split METALxN` is an optional override: `METAL` is the number of intermediate FFN channels kept on Metal and `N` is the number of Core ML programs per layer. An explicit split takes precedence over automatic selection. The equivalent environment variables are `LLAMA_ARG_COREML_FFN=1` and the optional `LLAMA_ARG_COREML_FFN_SPLIT`. Unsupported models and splits log a configuration warning and keep inference on Metal.

Batches of 256 or more tokens use the sidecar. On the Qwen3.5 models every batch of 32 or more tokens does (64 on 0.8B), so decode with that many sequences in one batch uses it too; single-sequence decode stays on Metal. `--coreml-ffn-min-tokens N` (2 to 512, or `LLAMA_ARG_COREML_FFN_MIN_TOKENS`) overrides the threshold; see [Batched decode](#batched-decode). Other models, other builds and unsupported contexts, including private Metal compute buffers (`GGML_METAL_SHARED_BUFFERS_DISABLE`), log a warning and run on Metal. The first start exports and compiles programs into `--coreml-ffn-cache` (default `~/Library/Caches/llama.cpp/coreml-ffn`, or `$LLAMA_CACHE/coreml-ffn`); size and startup cost depend on the model and split. For Qwen3.8-27B, this takes about 1-2 minutes and 4.5-9 GB; later starts load them in about 3 s.

For Qwen3.5-0.8B, 1024 intermediate FFN channels stay on Metal and the remaining 2560 run through one Core ML program per layer:

```sh
build/bin/llama-server -m Qwen3.5-0.8B-Q4_K_M.gguf --coreml-ffn
```

For Qwen3.5-2B, 2048 FFN channels stay on Metal and the remaining 4096 run through one Core ML program per layer:

```sh
build/bin/llama-server -m Qwen3.5-2B-Q4_K_M.gguf --coreml-ffn
```

For 2B, `--coreml-ffn-split 3072x1` and `--coreml-ffn-split 4096x1` remain supported overrides with smaller Core ML partitions. The hidden-dimension rule is specific to the supported Qwen3.5 models, not a general split formula for other model sizes.

For Qwen3.5-4B, 2560 FFN channels stay on Metal and the remaining 6656 run through one Core ML program per layer. `--coreml-ffn-split 3072x1` is a supported override with 6144 Core ML channels. For Qwen3.5-9B, 4096 FFN channels stay on Metal and the remaining 8192 run through one Core ML program per layer. The compiled cache is about 1.5 GB for 4B and 3.0 GB for 9B, and the same amount of memory is resident in addition to the GGUF. 9B is intended for macOS.

On a MacBook Air M2 (16 GB) with Q4_K_M models, `llama-perplexity` prefill over four 2048-token passes (mean of three alternating runs) went from 208.3 to 315.5 tok/s for 4B with `2560x1` (307.6 tok/s with `3072x1`), and from 114.7 to 180.4 tok/s for 9B. The mean KL divergence from Metal's logits was 4e-4 for 4B and 3e-4 for 9B.

On an M3 Ultra with `Qwen3.8-27B-Q4_0`, `llama-server` prefill of a 4372-token prompt went from 341.7 tok/s on Metal to 470.5 tok/s with the default split. The KL divergence from Metal's logits was 1e-5 to 7e-5.

## Batched decode

The Qwen3.5 templates hold two programs per layer that share their weights: one takes 512 rows, the other 64. A batch runs as full 512-row chunks, then 64-row chunks for the rest, so a decode step of 32 to 64 sequences is one 64-row prediction per layer. 0.8B and 2B load both programs, and a rest of more than 128 rows runs as one padded 512-row chunk instead: from 192 rows on 2B and 256 on 0.8B, that measured 0.7-5% faster than 64-row chunks. With a token threshold above 128, 0.8B and 2B load only the 512-row program, as before: the 64-row one would then only take the short rest of a prompt, and it adds about 220 MB of memory on 0.8B and 670 MB on 2B. 4B and 9B load only the 64-row program and run every batch in 64-row chunks: with both programs loaded on a 16 GB MacBook Air M4, batched decode reached 2% free memory, and 9B decoded slower than Metal (55 against 109 tok/s with 32 sequences). The likely cause, not confirmed, is that the Neural Engine keeps a copy of the weights for each loaded program. The compiled cache is about 180 MB for 0.8B, 580 MB for 2B, 1.5 GB for 4B and 3.0 GB for 9B. A batch that needs more than 64 chunks per layer, which on 4B and 9B means more than 4096 tokens, or more than 32 with two programs per layer (Qwen3.8-27B with two Neural Engines, over 16384 tokens), keeps the normal FFN so the graph stays within its node limit; a warning is logged the first time.

Decode reaches the sidecar when a server or application decodes many sequences in one batch, for example `llama-server -np 64 --coreml-ffn`, which batches its slots. Fewer sequences than the threshold, 32 (64 on 0.8B), keep the normal FFN.

On a MacBook Air M4 (16 GB) with Q4_K_M models, `llama-batched-bench` (16-token prompts, 32 generated tokens per sequence, one process per run, median of three alternating runs) measured these decode rates in tok/s, Metal against the sidecar:

| Sequences | 0.8B | 2B | 4B | 9B |
| --- | --- | --- | --- | --- |
| 32 | 726.5 (Metal) | 399.6 → 451.0 (+13%) | 184.2 → 217.4 (+18%) | 111.5 → 151.9 (+36%) |
| 48 | 694.4 (Metal) | 377.8 → 470.6 (+25%) | 176.6 → 231.9 (+31%) | 106.2 → 152.8 (+44%) |
| 64 | 766.1 → 820.6 (+7%) | 423.2 → 561.7 (+33%) | 191.7 → 265.6 (+39%) | 114.4 → 169.9 (+49%) |
| 128 | 843.2 → 890.0 (+6%) | 465.9 → 600.5 (+29%) | 204.7 → 280.4 (+37%) | does not fit |
| 256 | 843.9 → 926.0 (+10%) | 467.8 → 603.9 (+29%) | not measured | not measured |

With 32 sequences the sidecar measured 670.5 tok/s on 0.8B, 8% below Metal, which is why its threshold is 64. In `llama-perplexity` with 32- to 1024-token ubatches, the mean KL divergence from Metal's logits was 2.4e-4 on 0.8B, 2.8e-4 on 2B, 1.7e-4 on 4B and 2.2e-4 on 9B, and 2048-token ubatches (32 chunks per layer on 4B and 9B) ran within 0.1% of Metal's perplexity. Batches below the threshold ran at Metal's rate. On 4B with 128 sequences free memory fell to 4% (15% on Metal); on 9B, 128 sequences do not fit in GPU memory on Metal either.

## Vision encoder

With `--mmproj`, `--coreml-ffn-vision` (or `LLAMA_ARG_COREML_FFN_VISION=1`) runs part of the vision encoder FFN through Core ML in `llama-mtmd-cli`, `llama-server` and `llama-cli`, and `--no-coreml-ffn-vision` (or `LLAMA_ARG_COREML_FFN_VISION=0`) turns it off; the variable takes the same values as `LLAMA_ARG_COREML_FFN`. It is independent of `--coreml-ffn`; pass both for the text and vision sidecars. It supports three `qwen3vl_merger` encoders, with one Core ML program per layer for the channels that do not stay on Metal: Qwen3.5-0.8B (12 layers, 768 hidden, 3072 FFN channels, 768 of them on Metal), Qwen3.5-2B and 4B (24 layers, 1024 hidden, 4096 FFN channels, 1024 on Metal) and Qwen3.5-9B (27 layers, 1152 hidden, 4304 FFN channels, 1232 on Metal). Only the second half of the layers use it, because errors in the earlier layers grow through the rest of the encoder. Encoders that pass intermediate layers to the text model (deepstack, as in Qwen3-VL), other encoders, devices other than `MTL0`, private Metal buffers and encodes of 16640 or more patches (over 32 chunks of 512 per layer) log a warning or run on Metal. `--coreml-ffn-split` and the text sidecar's token threshold (`--coreml-ffn-min-tokens`) do not apply: the split is fixed, and encodes of fewer than 256 patches use the normal FFN. The programs are stored in `--coreml-ffn-cache`. Library users set `mtmd_context_params.coreml_ffn_cache` to a writable directory that only the user can write to: cached programs are loaded without a check.

The templates `gelu-f16-h768-c2304`, `gelu-f16-h1024-c3072` and `gelu-f16-h1152-c3072` keep FP16 weights, because int8 weights moved the image embeddings by about 7%. They compute the tanh GELU as `x * e / (1 + e)` with `e = exp(2z)`: `1 + tanh(z)` cancels in FP16 for the negative inputs of this FFN. The compiled programs take 41 MB on disk for 0.8B, 144 MB for 2B and 4B and 189 MB for 9B, mostly these FP16 weights, and the loaded programs keep them in memory in addition to the mmproj, whose Metal buffer still holds all FFN channels. The mmproj memory estimate that `llama-server` adds to its fit counts these weights on the Metal device. On a MacBook Air M4, the first start exports, compiles and loads them in about 0.8 s for 0.8B, 2 s for 2B and 4B and 2.6 s for 9B; later starts load them in 0.06-0.14 s.

On a MacBook Air M4 (16 GB) with `Qwen3.5-4B-Q4_K_M` and `mmproj-F16`, `llama-mtmd-cli` encoded a 1024x1024 image in 2042 ms instead of 2238 ms, and a 1536x1536 image (four 768x768 tiles and an overview) in 4635 ms instead of 5127 ms (medians of five alternating runs). With the text sidecar as well, the time to the first token went from 5718 to 4187 ms and from 14497 to 10438 ms. The mean relative error of the image embeddings against Metal was 0.37% and 0.30%; turning flash attention off on Metal gives 0.48% and 0.24%. With `Qwen3.5-2B-Q4_K_M`, the 1024x1024 encode took 1976 ms instead of 2161 ms, with an error of 0.46% (0.70% with flash attention off). With `Qwen3.5-9B-Q4_K_M`, the 1024x1024 encode took 2980 ms instead of 3334 ms and the 1536x1536 encode 6994 ms instead of 7926 ms, with errors of 0.33% and 0.29% (0.67% and 0.31% with flash attention off). With `Qwen3.5-0.8B-Q4_K_M`, the same encodes took 709 ms instead of 756 ms and 1556 ms instead of 1673 ms, with errors of 0.27% and 0.26% (0.51% and 0.25% with flash attention off).

## Library integration

Build `libllama` with `-DLLAMA_COREML=ON` to use the in-graph FFN sidecar from a native application or addon. That option also builds the EmbeddingGemma sidecar; `-DLLAMA_COREML_FFN=ON` alone builds only the FFN sidecar, and `-DLLAMA_COREML_FFN=OFF` keeps only the embedding one. It works with examples, tools and common utilities disabled. Each context must own its scheduler. The installed header is `llama-coreml-ffn.h`; the ordinary build keeps the API and reports the feature unavailable.

The runtime, exporter and templates live in `src/`, and CMake embeds the templates in the Apple library. Applications provide a writable cache directory, with no Python exporter, template directory or FFN environment variables. `src/llama-coreml-ffn-templates/make_template.py` regenerates the templates with coremltools when the program changes. The bundled templates are Core ML model files (the format is specified in [coremltools](https://github.com/apple/coremltools/tree/main/mlmodel/format), under its own BSD-3-Clause license). They contain no model weights and are covered by the repository's MIT license; the weights come from the user's GGUF at load time, under that model's terms. The disk model source is recorded by `llama_model_load_from_file`; buffer-backed and split-file models are rejected. The source GGUF must remain unchanged and available while configuring the sidecar.

```cpp
#include "llama-coreml-ffn.h"

// ctx is a normal Metal context for a Qwen3.8-27B GGUF.
auto params = llama_coreml_ffn_default_params();
params.cache_dir = "/application/writable/cache/coreml-ffn";
char error[512];
if (!llama_set_coreml_ffn(ctx, &params, error, sizeof(error))) {
    // Report error; ctx retains its previous configuration.
}
// llama_decode(ctx, batch) now builds the sidecar into eligible FFNs.
// Disable after synchronizing through the configuration API:
llama_set_coreml_ffn(ctx, nullptr, error, sizeof(error));
```

For a Qwen3.5-0.8B context, set `params.metal_channels = 1024` and `params.n_packages = 1` before calling `llama_set_coreml_ffn`. Its supported shape is 24 layers, 1024 hidden dimensions and 3584 intermediate FFN channels. Its Core ML programs take 512 or 64 rows and store INT8 weights with FP16 computation. Applications must retain the GGUF weights because single-sequence decode and batches below `params.min_tokens` use Metal. Apple frameworks built with `build-xcframework.sh` expose the configuration API through `llama-coreml-ffn.h`.

For a Qwen3.5-2B context, set `params.metal_channels = 2048` and `params.n_packages = 1`. Its supported shape is 24 layers, 2048 hidden dimensions and 6144 intermediate FFN channels. Metal partitions of 3072 or 4096 channels also use one package. These templates take 512 or 64 rows (4B and 9B load only the 64-row program, and 0.8B and 2B load it only when `params.min_tokens` is 128 or less) and store INT8 weights with FP16 computation. For a Qwen3.5-4B context (32 layers, 2560 hidden dimensions, 9216 FFN channels), set `params.metal_channels = 2560` or `3072`; for Qwen3.5-9B (32 layers, 4096 hidden dimensions, 12288 FFN channels), set `params.metal_channels = 4096`. Both use `params.n_packages = 1`. Automatic model-based selection is performed by the shared CLI initialization code; applications calling this API directly must set these smaller-model parameters explicitly, including `params.min_tokens` (32, or 64 for 0.8B) for batched decode, because `llama_coreml_ffn_default_params` retains the 27B hardware defaults.

Keep Metal available if sidecar setup fails or its extra memory does not fit the application's budget. Check the configuration API's return value; a failed setup leaves the context's previous configuration intact. Resident sidecar models add memory alongside the GGUF and Metal buffers. With `--fit`, the load keeps an upper estimate of it free on the Metal device: the int8 Core ML weights once per loaded program plus 192 MiB, 0.58 GB for 0.8B, 1.41 GB for 2B, 1.84 GB for 4B and 3.42 GB for 9B with their default thresholds. On a MacBook Air M4 the sidecar measured 0.57, 1.38, 1.00 and 1.6-3.0 GB. `llama_coreml_ffn_memory_estimate` returns the estimate, and `common_fit_targets` returns the fit's per-device targets with it included. An operating-system memory termination cannot be recovered through this API. A prediction error fails the request; callers must discard that request's KV state before retrying.

Qwen3.8-27B supports the 64-layer, 5120-hidden, 17408-FFN shape. `llama_coreml_ffn_default_params` picks 8192 Metal channels and two 4608-channel Core ML programs on chips with more than 16 Neural Engine cores, and 11264 Metal channels and one 6144-channel program otherwise, with a minimum of 256 rows. Each package must use one of these two widths. All supported models require FFN weights on `MTL0`, with no external weight scales, Hadamard transforms or per-weight precision overrides. Batches smaller than `min_tokens`, single-token decode included, keep the normal FFN. LoRA adapters, training and eval callbacks also keep the normal FFN; configuration rejects training and eval callbacks. This is a model-specific sidecar, not a general ggml Core ML backend.

To regenerate the weight-free 0.8B template, use coremltools 9.0 and NumPy 1.26.4 in a separate Python environment. The output directory must not exist:

```sh
python src/llama-coreml-ffn-templates/make_template.py /tmp/int8-h1024-c2560 --hidden 1024 --channels 2560 --chunk 2048 --small-tokens 64
```

Copy its `Manifest.json`, `model.mlmodel` and `layout.txt` into `src/llama-coreml-ffn-templates/int8-h1024-c2560/`. The runtime supplies weights from the GGUF and compiles each layer on first use; later loads reuse the compiled cache.

For the 2B `2048x1` split, generate the `int8-h2048-c4096` template with `--hidden 2048 --channels 4096 --chunk 2048`. The `3072x1` and `4096x1` splits use `int8-h2048-c3072` and `int8-h2048-c2048`, respectively, with the matching `--channels` value. The 4B `2560x1` and `3072x1` splits use `int8-h2560-c6656` and `int8-h2560-c6144` (`--hidden 2560`), and the 9B `4096x1` split uses `int8-h4096-c8192` (`--hidden 4096 --channels 8192`). Every Qwen3.5 template needs `--small-tokens 64`: the runtime loads its 64-row function.

Each context owns its models, serial worker, events and pending calls. Two contexts may be used independently; calls on one context must follow the existing caller-side synchronization contract. Configuration waits for outstanding graph work, invalidates graphs containing old runtime pointers, and replaces the old sidecar only after successful setup. Cache entries are shared on disk, and concurrent compilation uses separate staging paths. Compiled weights are keyed by the source path, size and modification time, the template program and layout, and the channel range. Do not modify the GGUF while configuring it.

Each chunk starts a prediction with shared Metal input/output buffers. An identity custom op holds the input alive and inserts the GPU wait, then ordinary graph nodes add the Core ML partials. There are no hidden join graphs or cached bindings to scheduler allocations. Prediction errors are checked before encode/decode returns success; an error fails only that request, whose KV state must be discarded, and later requests use the sidecar again.

`test-coreml-ffn`, `test-coreml-ffn-export` and `test-metal-custom` cover the public error contracts, template and quantization layout, cache invalidation, and asynchronous Metal custom ops with independent workers.
