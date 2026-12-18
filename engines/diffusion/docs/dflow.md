# DFlow 2B v0.7

DFlow text-to-image runs through the normal C++ engine API and `sd-cli`. A DFlow GGUF selects the native pipeline automatically; there is no DFlow enable flag or Python runtime dependency. The implementation includes prompt tokenization, the 12-layer T5Gemma2 text encoder, adapter, two-layer text refiner, denoiser, path-drop guidance, Euler/Euler ancestral sampling, and tiled dinac3 decoding.

This targets data-archetype/dflow_2b v0.7, model revision `df87cbeabc1a1e16980614ab74746e4ab1b0e024`. Development is consolidated in [Fabric PR #762](https://github.com/tetherto/qvac-fabric/pull/762), under `engines/diffusion` on `temp-12429`, superseding [standalone PR #94](https://github.com/tetherto/qvac-ext-stable-diffusion.cpp/pull/94). The older Python CUDA example is replaced by the native path; its source and measurements remain in Git history.

## Build and run

Build Fabric with its integrated diffusion engine and a GPU backend. For CUDA:

```sh
cmake -S . -B build-dflow -DBUILD_LLAMA=OFF \
  -DFABRIC_BUILD_DIFFUSION=ON -DSD_BUILD_EXAMPLES=ON \
  -DSD_CUDA=ON -DGGML_CUDA=ON
cmake --build build-dflow --target sd-cli -j
```

Use the v0.7 assets already prepared locally; inference does not download assets:

```sh
build-dflow/bin/sd-cli \
  --diffusion-model dflow-2b-v0.7-Q4_K.gguf \
  --llm text_encoder/model.safetensors \
  --tokenizer text_encoder/tokenizer.json \
  --vae dinac3_96/model.safetensors \
  --backend cuda --rng cpu \
  --prompt-file prompt.txt --width 1120 --height 1664 \
  --steps 50 --sampling-method euler_a --cfg-scale 2.5 \
  --seed 7002 --output image.png
```

The GGUF must contain the original `denoiser.*` tensors and seven `text_adapter.*` tensors. The encoder and VAE use the original safetensors names. The C API uses the same paths in `sd_ctx_params_t.diffusion_model_path`, `llm_path`, `tokenizer`, and `vae_path`, then `generate_image_with_result`. An explicit `model_path` can also supply the GGUF. `txt_cfg` controls positive-text path-drop guidance here, rather than negative-prompt CFG. Supply 2.5 for the release setting; the shared API/CLI guidance default remains unchanged for other models.

## Execution and memory

Text encoding, denoising and decoding load sequentially on their assigned compute backends. Weights and graph buffers from each stage are released before the next stage loads. The encoder reads only the needed embedding rows from disk instead of keeping the full vocabulary embedding table in host or GPU memory. Parameters stream one tensor at a time; a second complete CPU copy is not retained. Each denoiser call has one graph allocation, and the convolutional VAE head uses 24x24 latent tiles with a nine-token halo and decodes each distinct clipped input patch only once. The VAE transformer still attends over the entire latent grid.

Matrix, attention and convolution graphs execute on the selected backend. Unsupported operators fail explicitly; there is no automatic CPU fallback. Tokenization, embedding row reads, noise, guidance and solver state updates use C++. Noise follows the engine RNG selection (use `--rng cpu` for the release MT19937 seed convention). Noise and scalar/vector sampling run on CPU, and stage inputs/outputs pass through host memory. Backend workspaces and driver allocations can remain resident after graph buffers are freed.

The native path supports one text-to-image result, dimensions divisible by 16, up to 8192 latent tokens and 6144 prompt tokens. ASCII/curly quoted text and compiled JSON layout string spans receive character tokenization. Euler and Euler ancestral use the resolution-dependent shifted linear schedule; the default reference gain follows the release size rule, and register bias is -3 on the PDG branch for the inclusive first 30% step window. Explicit sampler settings outside this subset, negative prompts, LoRAs, image inputs, hires, circular axes and caching are rejected. Prompt emphasis, layout compilation from another format, other guidance policies, model hot-swapping, parameter offload and VRAM budgets are not implemented. An external compiled JSON prompt can be supplied as literal text.

## Numerical contract

The model preserves stored parameter types, including 120 compressed Q4_K projection tensors. Arithmetic and accumulation use F32 with explicit rounding at BF16 storage boundaries. Q4_K describes the compressed weights, not entirely 4-bit arithmetic. K/V use the existing F16 flash-attention interface. This does not substitute a full BF16 denoiser or enable the experimental BF16 cuBLAS computation override.

The denoiser/refiner graph is in `src/model/diffusion/dflow.hpp`; native orchestration is in `src/runtime/dflow_pipeline.cpp`. GGML dimensions list the contiguous axis first:

| Value | Shape and type |
| --- | --- |
| Latents / velocity | F32 `[96, image_tokens]` |
| Prepared text | F32 `[2304, text_tokens]`, including three suffix tokens |
| Timestep features | F32 `[256, 1]`, sine before cosine |
| Joint rotary matrices | F32 `[2, 2, 64, image_tokens + text_tokens]` |
| Register attention mask | Optional F16 `[total_tokens, padded_queries]` |

The model uses six prefix, eighteen middle and six suffix blocks. Masks are contiguous additive key biases expanded across queries, with queries padded to a multiple of 32. The optional model backend pointer permits a supported Q4_K/BF16 activation-storage path; the native CUDA runner keeps the validated F32 activation interface.

## Validation and measurements

Native CUDA validation on 17 December 2026: all eight prompt-tokenization cases matched the reference IDs exactly, including quoted text, Unicode and compiled JSON. Text encoder plus adapter relative RMSE was 0.00894756 for the 46-token perfume prompt and 0.01145567 for a 422-token prompt exercising sliding attention. VAE RGB relative RMSE was 0.01443242 for 8x8 latents and 0.01134811 for 20x24 latents, below the 0.02 component gate. A 32x32 latent test spanning tile boundaries differed from the untiled reference decoder by 0.01121345 relative RMSE. A native public-API 256x256 two-step smoke test and 1120x1664 50-step seed-7002 render completed; the full image was visually inspected. These are component comparisons and one full prompt, not byte-identical end-to-end output or broad image-quality parity.

The retained denoiser tests passed eight strict Q4_K fixtures on CUDA, Metal and Vulkan, with maximum relative RMSE 0.01778305, 0.01699691 and 0.01750033. Repeated component outputs were identical. Metal and Vulkan exact BF16 cast-fusion tests passed eleven regression cases and 91 CPU-reference CPY cases per backend, with byte-identical full-render PNGs for fused versus unfused execution. Native Vulkan compilation, a 128x128 two-step smoke test and a 1120x1664 50-step render passed with every compute stage on Vulkan; the full image was visually inspected. Eight API cases covered invalid requests, cancellation, unconditional generation and context reuse. The normal CUDA CLI builds and saves PNG output with generation metadata.

Native Metal text encoder plus adapter relative RMSE was 0.00972158 for the 46-token prompt and 0.01182849 for the 422-token sliding-attention prompt. Its 32x32 tiled VAE comparison against the untiled reference was 0.01118454. Metal VAE upsampling preserves the rounded folded kernel and evaluates its four spatial phases with matrix convolutions, avoiding the slow scalar transposed-convolution kernel. The current 24x24 tiling was also checked on a larger 48x56 latent fixture against the original untiled reference decoder: relative RMSE was 0.01131332 on CUDA, 0.01093647 on Metal and 0.01372263 on Vulkan, all below the 0.02 gate. All 512 supported axis lengths passed output-coverage, patch-bounds and halo checks.

All rows below use v0.7 Q4_K, the perfume prompt, 1120x1664, 50 denoiser steps, seed 7002. These long runtimes include 50 full and 50 path-drop denoiser passes plus text refinement and decoding. All three rows measure the native C++ pipeline in a fresh process, including stage weight reads and text encoding, with no warmup generation. Native Metal completed the full render, which was visually inspected, and the normal CLI saved a PNG with generation metadata.

| System | Execution | Runtime | Sampled peak GPU allocation | Process peak RSS |
| --- | --- | ---: | ---: | ---: |
| CUDA / RTX 5090 | Native C++ | 51.382 s | 2.859 GiB | 0.787 GiB |
| Vulkan / Radeon 8060S | Native C++ | 313.853 s | 2.308 GiB | 0.485 GiB |
| Metal / M3 Ultra | Native C++ | 289.631 s | 2.130 GiB | 2.211 GiB |

Larger output tiles and reuse of identical border patches reduce convolution-head calls from 117 to 12 at this resolution, retaining the nine-token halo and the same weights and precision. Compared with the preceding native measurements, generation time fell 21.9% on CUDA, 27.8% on Metal and 5.3% on Vulkan; sampled process GPU peaks stayed unchanged. These are individual full-run measurements. Metal output is byte-identical to its prior native render. CUDA and Vulkan convolution kernels change accumulation order with tile shape: mean absolute pixel-channel differences from their prior renders were 0.120 and 0.123 on the 0..255 scale, with maxima of 4 and 8. All three full images were visually inspected. The denoiser and 50-step sampling settings are unchanged.

The CUDA validation build used FP32 accumulation with `GGML_CUDA_FORCE_CUBLAS=ON`, CUDA graphs disabled, and the BF16 computation override unset. Its GPU counter samples per-process NVML allocations at a target 0.1-second interval; actual intervals include query time and can miss brief peaks. RSS is the process OS high-water mark, separate from VRAM and excluding nonresident file cache. The GPU peak spans the full native process, including context creation and generation. Runtime excludes output-file writing.

Native Vulkan uses strict rounding and samples process DRM VRAM+GTT allocation at a target 0.1-second interval, deduplicating device/client counters; brief peaks can be missed. Its host RSS is the process OS high-water mark. Native Metal uses strict rounding and samples `MTLDevice.currentAllocatedSize` in the same process at a target 0.1-second interval. Its process RSS is the macOS high-water mark (`ru_maxrss`, in bytes). Brief allocation peaks can be missed. Unified-memory GPU allocations overlap host RSS, so do not add them. These measurements do not establish total physical RAM use or fit on a 3–4 GB phone.

### Hexagon NPU

Every compute stage also runs on the Snapdragon Hexagon NPU (`--backend HTP0`), with no stage left on the CPU. Measured on a Galaxy S25 (SM8750, Hexagon v79, 8 MB VTCM) on 17 December 2026 with v0.7 Q4_K, a 20-token prompt, PDG 2.5 and seed 7002, in a fresh process per run including stage weight reads:

| Resolution | Text encoder and adapter | Denoiser step | VAE decode | Four steps end to end | CPU denoiser step |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256x256 | 1.1 s | 0.50 s | 0.7 s | 5.3 s | not measured |
| 512x512 | 1.0 s | 1.69 s | 1.6 s | 11.2 s | 25 s |
| 1024x1024 | 1.9 s | 7.85 s | 18.0 s | 53.4 s | not measured |

A 512x512 20-step render took 38.5 s with a steady 1.70 s per step; the same four-step 512x512 render on the phone's CPU took 121.7 s. Each step is one full and one path-drop denoiser pass. The 1024x1024 decode runs nine overlapping 42x42-latent head tiles, which is why it grows faster than the pixel count.

HMX matrix products accumulate in half precision, so the NPU does not reproduce the CPU bit for bit. Against CPU renders of the same request the PNGs measured 50.7 dB PSNR at 256x256 (four steps), 49.8 dB at 512x512 (four steps, phone CPU) and 49.3 dB at 512x512 (20 steps, x86 CPU), with a maximum channel difference of 16 on the 0..255 scale. These are single prompts, not a broad image-quality study, and peak memory on the phone was not measured.

## Backend work retained

Exact eligible F32 -> BF16 -> F32 cast fusion remains in Fabric's normal Metal and Vulkan backends, preserving the original conversion and rejecting retained intermediates, extra readers, unsupported layouts and unsafe overlap. CUDA uses existing fused RoPE. The Hexagon backend adds F32/BF16 copy kernels with the same fused rounding pass, a fused RoPE kernel and `GGML_OP_MEAN`. On Hexagon the VAE head hands its channel-last activations to the direct convolution kernel as a permuted view and builds each 2x upsample from four phase convolutions interleaved in channel-last layout, which avoids both the im2col matrices and the transposed convolution. The earlier larger Metal Q4 matmul/epilogue/attention/RoPE patch remains a separate unported candidate; this update does not claim to include it.
