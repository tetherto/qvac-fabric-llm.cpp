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

Masks are contiguous additive biases: columns address keys and rows address queries; the query dimension may be padded. A per-key bias must be expanded across queries. Prefix and middle blocks use the base mask. Suffix blocks use the suffix override when present, otherwise the base mask. Restore graph inputs before every evaluation because their buffers can be reused after the last read.

## Fabric backend

Build the Fabric root with `FABRIC_BUILD_DIFFUSION=ON`; the diffusion engine consumes the existing in-tree `ggml` target. Fused RoPE is selected by the normal `SD_GGML_HAS_ROPE_FLUX` feature check. The graph uses strided Q/K/V views and existing GGML operations; no separate ext-GGML dependency is added.

The opt-in [CUDA low-memory example](../examples/dflow-cuda-lowmem/README.md) includes the one-graph bridge cache, sequential CUDA residency and tiled VAE head used in the memory experiment. It builds against this integrated engine and requires local reference Python companions. It is not enabled by normal builds or exposed through the public diffusion API. Its GPU allocation figure excludes host-side RAM.

The optional backend pointer enables a supported Q4_K/BF16 activation-storage projection path. Leaving it null retains the original F32 activation interface used for CUDA validation. Explicit FP32 accumulation remains required. K/V use F16 storage for the existing flash-attention implementation.

## Integration still required

The text encoder/tokenizer/adapter, dinac3 VAE, resolution-dependent scheduling, guidance and public model/runner registration remain outside this component. Existing development image generation uses reference Python companions around the native graph. Successful component or hybrid image tests do not establish complete native public API support or quantization quality parity.


## Initial Fabric validation

On 15 December 2026 the component was built against Fabric's integrated diffusion target and in-tree CUDA GGML on an RTX 5090. Eight graph-contract combinations passed for mask/routing behavior, output shape/type and F32 accumulation. Eight same-Q4_K component fixtures passed the 2% relative-RMSE gate, with a maximum of 0.01778305 and identical repeated native outputs.

A hybrid 1120x1664, 50-step, seed-7002 image completed in 48.4659 seconds after warmup. Sampled device peak was 10,366 MiB, including GGML/PyTorch allocations and caches; one-second sampling can miss brief peaks. The BF16 cuBLAS computation override was unset. Generation still used reference Python text/adapter, sampling/guidance and VAE companions.

Compared with the preceding ext-GGML hybrid run using the same inputs, final latent relative L2 difference was 0.024171 and the PNG was not byte-identical. These are single-run execution results, not a broad quality assessment or a controlled speed comparison. The quantized artifact SHA256 was `4eb8749c2e434cb8a4d067a34241509107bf732ab4cba6b7eb173d38a0befb6b`.

## Consolidated engine and standalone validation

DFlow development is consolidated in Fabric's `engines/diffusion` on `temp-12429`, tracked by [Fabric PR #762](https://github.com/tetherto/qvac-fabric/pull/762). This supersedes [standalone diffusion PR #94](https://github.com/tetherto/qvac-ext-stable-diffusion.cpp/pull/94), which targeted `2026-11-01`. The DFlow model headers in the two PRs are byte-identical; the model implementation is not duplicated as a second engine or backend in Fabric.

The standalone engine at `7698d9346b5f44e7eefc9f0a5992fe54c109a7d7`, with that same v0.7 header, was validated with Fabric GGML at `cf0742e76835824ea3fadf4f6705eb35b43918ef`, without a dependency repin. All eight strict Q4_K fixtures passed on CUDA, Metal and Vulkan with identical repeated outputs. Maximum relative RMSE was 0.01778305, 0.01699691 and 0.01750033 respectively. These standalone measurements remain valid evidence for the shared component; they do not imply that every integrated public pipeline was tested.

On 16 December 2026, an external low-memory CUDA harness using that standalone consumer completed the same 1120x1664, 50-step, seed-7002 case in 52.354 seconds on an RTX 5090. All eight Q4_K fixtures passed again, and the saved image and latents were byte-identical to the previous low-memory run. Sampled whole-process GPU memory peaked at 3.014 GiB; brief peaks may be missed. The BF16 cuBLAS computation override remained unset.

The memory reduction comes from an external one-graph bridge cache, sequential model residency and tiled VAE head. Those policies are now included in the opt-in CUDA example; they are not public engine options. Reference PyTorch CUDA text/adapter, sampling/guidance and VAE components remain in the harness. These measurements do not establish the peak memory of Fabric's public pipeline or broad image-quality parity.

## Runtime and sampled GPU memory (16 December 2026)

All rows use the same DFlow v0.7 Q4_K artifact (120 compressed projection tensors), perfume prompt, 1120x1664 output, 50 steps and seed 7002. Times are synchronized generation after warmup, including sampling, transfers, denoising and VAE output conversion; initial loading, fixture validation, warmup and PNG saving are excluded. These are individual runs, not repeated benchmark averages.

| Backend / system | Runtime mode | Generation (s) | Sampled peak GPU allocation (GiB) | Text / VAE companions |
| --- | --- | ---: | ---: | --- |
| CUDA / RTX 5090 | Strict rounding, per-route graph cache | 48.414 | 10.1133 | CUDA |
| CUDA / RTX 5090 | Strict rounding, one graph, sequential residency, tiled VAE head | 52.335 | 3.0137 | CUDA |
| Vulkan / Radeon 8060S | Exact BF16 cast fusion, per-route graph cache | 295.717 | 2.9801 | CPU |
| Vulkan / Radeon 8060S | Relaxed rounding, one-graph cache | 256.964 | 2.4003 | CPU |
| Metal / M3 Ultra | Exact BF16 cast fusion, per-route graph cache | 272.539 | 8.8921 | MPS |
| Metal / M3 Ultra | Relaxed rounding, one graph, isolated GPU stages, tiled VAE head | 227.215 | 2.1854 | MPS workers |

The native denoiser and text refiner execute on the named GPU backend. Python reference components still provide text encoding/adapter, sampling/guidance and VAE. CUDA sampling remains on CUDA; Metal/Vulkan experimental sampling runs on CPU. The CUDA low-memory policies are included in the opt-in example. The Metal/Vulkan low-memory policies and relaxed-rounding overlay remain external development runners; none are public engine options in this PR. No full BF16 denoiser or BF16 cuBLAS computation override is substituted.

The strict component fixtures pass the original 0.02 relative-RMSE gate on all three backends. Relaxed Metal and Vulkan modes reach 0.02018934 and 0.02041361 respectively, slightly above that gate; these modes require explicit acceptance of numerical drift. The CUDA low-memory mode preserves baseline denoising latents byte for byte; its tiled VAE changes RGB values slightly (mean absolute pixel error 0.09534 on the 0-255 scale, maximum 3). The Metal tiled VAE comparison reproduced identical float RGB for one retained latent, but the isolated mode changes the sampling device and does not promise identical noise across devices. These checks cover one prompt, not broad quality parity.

GPU peaks span loading, validation, warmup, generation and saving, with a target 0.2-second sample interval (observed CUDA median 0.291 seconds); brief peaks can be missed. CUDA uses per-process NVML accounting, including GGML, CUDA workspaces and PyTorch caches. Vulkan uses process DRM fdinfo VRAM + GTT allocation; its CPU companions are excluded from GPU usage. Metal uses process MTLDevice.currentAllocatedSize, including caches; the isolated mode also accounts for sequential worker allocations. These counters and companion placements differ, so compare modes within each system rather than treating absolute totals as equivalent. GPU allocations overlap host RSS on unified-memory systems and must not be added to RSS.

## Exact Metal and Vulkan kernel fusion

The Fabric backend update fuses eligible contiguous F32 -> BF16 -> F32 casts into a single pass, preserving the original BF16 conversion. It rejects retained intermediate outputs, additional readers, unsupported layouts and unsafe source/output overlap. It does not enable relaxed rounding or change quantized weights.

| Backend / system | Before fusion (s) | After fusion (s) | Time reduction | Image comparison |
| --- | ---: | ---: | ---: | --- |
| Metal / M3 Ultra | 412.594 | 271.980 | 34.1% | Byte-identical PNG |
| Vulkan / Radeon 8060S | 320.060 | 306.324 | 4.3% | Byte-identical PNG |

These earlier timing pairs are separate runs from the memory-instrumented table. Eleven regression cases per backend compare fused and unfused results bit for bit, covering rounding ties, random bit patterns, signed zero, subnormals, infinities, NaNs, tail lengths and non-fusion cases. Existing CPU-reference CPY coverage passed 91/91 cases on each backend; all eight strict Q4_K fixtures and both full renders passed. Fabric includes the regression test for static Metal/Vulkan builds. Broader hardware validation and full CI remain separate checks.

CUDA uses the existing fused RoPE operator selected by the graph feature check; this update adds no CUDA kernel. The earlier larger Metal Q4 matmul/epilogue/attention/RoPE patch remains a separate unported candidate and is not included in this update.
