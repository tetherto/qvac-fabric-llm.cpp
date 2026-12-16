# DFlow 2B v0.7 development component

The native denoiser and text-refiner graph are in `src/model/diffusion/dflow.hpp`.
This component targets data-archetype/dflow_2b v0.7, model revision `df87cbeabc1a1e16980614ab74746e4ab1b0e024`. It is not yet a registered model in the public image-generation pipeline.

## Graph contract

The component uses the original `denoiser.*` GGUF tensor names and preserves stored parameter types, including compressed Q4_K projection weights. Arithmetic and accumulation use F32 with explicit rounding at the model's BF16 storage boundaries. Q4_K describes quantized weights, not entirely 4-bit arithmetic or an all-Q4 tensor inventory. Do not select the experimental BF16 cuBLAS computation override for the validated Q4_K configuration.

`prepare_text` evaluates two text-refiner blocks. `forward` evaluates six prefix, eighteen middle and six suffix blocks, with either full or path-drop routing. The caller supplies adapter output, timestep features, centered adjacent-pair rotary matrices and attention masks. The component supports batch one; prompt emphasis, stochastic three-quarter routing and LoRA integration are not exposed.

GGML dimensions list the contiguous axis first:

| Value | Shape and type |
| --- | --- |
| Latents | F32 `[96, image_tokens]` |
| Prepared text | F32 `[2304, text_tokens]`, including suffix tokens |
| Timestep features | F32 `[256, 1]`, sine before cosine |
| Rotary matrices | F32 `[2, 2, 64, image_tokens + text_tokens]` |
| Base/register attention mask | Optional F16 `[total_tokens, padded_queries]` |
| Suffix attention mask | Same shape; includes base/register and caption bias |
| Velocity | F32 `[96, image_tokens]`, rounded at the head's storage boundary |

Mask columns address keys and rows address queries; the query dimension may be padded. Prefix and middle blocks use the base mask. Suffix blocks use the suffix override when present, otherwise the base mask. Restore graph inputs before every evaluation because their buffers can be reused after the last read.

## Fabric backend

Build the Fabric root with `FABRIC_BUILD_DIFFUSION=ON`; the diffusion engine consumes the existing in-tree `ggml` target. Fused RoPE is selected by the normal `SD_GGML_HAS_ROPE_FLUX` feature check. The graph uses strided Q/K/V views and existing GGML operations; no separate ext-GGML dependency is added.

The optional backend pointer enables a supported Q4_K/BF16 activation-storage projection path. Leaving it null retains the original F32 activation interface used for CUDA validation. Explicit FP32 accumulation remains required. K/V use F16 storage for the existing flash-attention implementation.

## Integration still required

The text encoder/tokenizer/adapter, dinac3 VAE, resolution-dependent scheduling, guidance and public model/runner registration remain outside this component. Existing development image generation uses reference Python companions around the native graph. Successful component or hybrid image tests do not establish complete native public API support or quantization quality parity.


## Initial Fabric validation

On 15 December 2026 the component was built against Fabric's integrated diffusion target and in-tree CUDA GGML on an RTX 5090. Eight graph-contract combinations passed for mask/routing behavior, output shape/type and F32 accumulation. Eight same-Q4_K component fixtures passed the 2% relative-RMSE gate, with a maximum of 0.01778305 and identical repeated native outputs.

A hybrid 1120x1664, 50-step, seed-7002 image completed in 48.4659 seconds after warmup. Sampled device peak was 10,366 MiB, including GGML/PyTorch allocations and caches; one-second sampling can miss brief peaks. The BF16 cuBLAS computation override was unset. Generation still used reference Python text/adapter, sampling/guidance and VAE companions.

Compared with the preceding ext-GGML hybrid run using the same inputs, final latent relative L2 difference was 0.024171 and the PNG was not byte-identical. These are single-run execution results, not a broad quality assessment or a controlled speed comparison. The quantized artifact SHA256 was `4eb8749c2e434cb8a4d067a34241509107bf732ab4cba6b7eb173d38a0befb6b`.

## Standalone consumer and CUDA memory follow-up

The same graph is maintained in [qvac-ext-stable-diffusion.cpp PR #94](https://github.com/tetherto/qvac-ext-stable-diffusion.cpp/pull/94), targeting `2026-11-01`. The standalone consumer was validated with this branch's GGML target, without a second backend or a dependency repin.

On 16 December 2026, an external low-memory CUDA harness using that standalone consumer completed the same 1120x1664, 50-step, seed-7002 case in 52.354 seconds on an RTX 5090. All eight Q4_K fixtures passed again, and the saved image and latents were byte-identical to the previous low-memory run. Sampled whole-process GPU memory peaked at 3.014 GiB; brief peaks may be missed. The BF16 cuBLAS computation override remained unset.

The memory reduction comes from an external one-graph bridge cache, sequential model residency and tiled VAE head. Those policies are not part of this Fabric component or its public options. Reference PyTorch CUDA text/adapter, sampling/guidance and VAE components remain in the harness. These measurements do not establish the peak memory of Fabric's public pipeline or broad image-quality parity.
