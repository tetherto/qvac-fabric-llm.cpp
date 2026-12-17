# DFlow LoRA integration draft

This draft records the selected four-step LoRA reference for a later native Fabric implementation. It does not enable LoRA inference. It is stacked on [Fabric PR #762](https://github.com/tetherto/qvac-fabric/pull/762), starting at `9a18c36c2d85b16963af4bbd3200af08b2f9dc88`; after that PR merges, rebase and retarget this work to `temp-12429`.

The current [native DFlow pipeline](../src/runtime/dflow_pipeline.cpp) rejects nonempty LoRA requests and only implements Euler/Euler ancestral with a shifted linear schedule. Loading an adapter alone will not reproduce the selected result: ER-SDE and `beta_1_25` scheduling are also required.

## Selected reference

The selected checkpoint is archived **chk00038000**, with **four steps, strength 1.0, and PDG/CFG off**. The choice is based on visual preference from the 17 December 2026 comparison. The machine-readable [reference preset](dflow-lora-38k-reference.json) records the exact settings, asset revisions and SHA-256 hashes. It is a reference record, not a supported Fabric request or server recipe.

| Setting | Tested value |
| --- | --- |
| Base | DFlow 2B v0.7, BF16 |
| Decoder | Matching v0.7 dinac3_96 |
| Adapter | chk00038000, rank 64, alpha 64, unmerged |
| Resolution | 1024 x 1024 |
| Sampler / steps | ER-SDE / 4 |
| Schedule | beta_1_25, resolution shift enabled, base log-SNR shift -0.25 |
| Noise scale | 1.0 |
| LoRA strength | 1.0 |
| Guidance | PDG disabled, CFG disabled; displayed as G=1 in the comparison |
| Attention gain | Fixed -0.03 at this resolution |
| Initial noise | CPU generator, fixed seed within each prompt comparison |

The [pinned adapter repository](https://huggingface.co/lvladikov/DFlow2-Distill-4steps-eDMD-LADD-LoRA/tree/e25aaaca0d98398a54369d75700950ca18bd41a2) stores this checkpoint at `_archive/checkpoints/dflow2_4steps_edmd_ladd_rank_64_lora_chk00038000.safetensors`. The checkpoint metadata identifies v0.6 as its training base; the tests below establish a limited v0.7 reference, not compatibility with every release. Keep model assets external and preserve their upstream license; no weights or upstream loader code are included in this draft.

## Reference evidence

The complete comparison produced 180 images: 144 portraits across 12 settings and 36 JSON layout images across six settings. The selected 38k setting accounts for 18 images: 12 fictional adult actor portraits and six JSON layout examples. All selected images are 1024 x 1024, completed four steps, and have finite final latents. Every adapter application matched 120 projections with no unused tensor keys. Starting noise and encoded prompt hashes matched within each prompt comparison.

These are **Python/PyTorch reference results, not qvac-fabric benchmarks**. The reference used PyTorch `2.15.0+cu132`, an RTX 5090, BF16 base weights, the unmerged adapter, and compilation disabled.

| Measurement across the 18 selected images | Seconds |
| --- | ---: |
| Mean generation time | 0.719820 |
| Minimum | 0.706503 |
| Maximum | 0.741014 |

The timer surrounds the reference pipeline call and synchronizes CUDA before stopping. It excludes initial model loading, adapter setup and PNG writing. It cannot be compared directly with native cold-process timings in [dflow.md](dflow.md). Native LoRA speed, memory, Q4_K accuracy and image quality remain unmeasured.

Visual inspection confirmed the broad JSON requests: left/right portrait placement, a two-person side swap, a blue cup and red book in separate positions, and readable `NIGHTFALL` text. Stored boxes use `[y0,x0,y1,x1]` normalized to 0..1000 and are compiled to model-facing pixel coordinates before encoding. Exact box overlap and persistent character identity were not scored. No rerolls were used to replace failures in the comparison.

The 60k comparison showed increasing saturation with extra guidance; its eight-step variant showed heavy grain. These findings do not establish how 38k behaves with extra guidance or eight steps, which were not tested. The chosen default remains the tested 38k four-step setting.

## Native implementation checklist

- [ ] Load the adapter through the existing `sd_img_gen_params_t.loras` request and model I/O facilities. Support the checkpoint's `<K>.lora_down.weight`, `<K>.lora_up.weight` and optional `<K>.alpha` keys, with or without the `denoiser.` prefix. Validate finite scale/alpha, tensor dimensions, rank, duplicate mappings and complete down/up pairs before allocating execution state; reject unsupported or unmatched tensors explicitly.
- [ ] Add runtime LoRA projection support to [dflow.hpp](../src/model/diffusion/dflow.hpp), with parameter ownership in [dflow_native.hpp](../src/model/diffusion/dflow_native.hpp). The selected checkpoint targets four projections (`attn.qkv`, `attn.proj_out`, `mlp.up`, `mlp.down`) in six prefix, eighteen middle and six suffix blocks: 120 projections. It does not target the text refiner, encoder, adapter, VAE or convolutional heads.
- [ ] Preserve the unmerged operation `base(x) + strength * (alpha / rank) * up(down(x))`. Match the reference activation casts, intermediate rounding and addition order with projection fixtures. Keep base GGUF weights unchanged; do not merge and requantize Q4_K weights or fold small updates into BF16 weights. A zero-strength or removed adapter must restore the base path.
- [ ] Add the DFlow reference `beta_1_25` schedule and ER-SDE solver semantics to the native pipeline, including the resolution shift, noise convention and endpoint behavior. Verify complete timestep vectors and fixed-noise updates before comparing images. Do not silently substitute the existing Euler ancestral implementation.
- [ ] Map guidance off to DFlow's PDG scale 1.0, with no second guidance denoiser pass. Keep attention gain separate from guidance; reproduce fixed -0.03 at 1024 x 1024. Validate the adapter-specific size rule before extending the preset to other resolutions.
- [ ] Keep adapter state local to the request/context and compatible with staged model residency. Validate cancellation, failures, context reuse, adapter replacement and unloading without leaving stale adapter tensors or graphs. Preserve existing no-LoRA behavior and explicit rejection of unsupported modes.
- [ ] Record the applied adapter identifier, strength, resolved schedule, solver and guidance in generation metadata. Use existing structured API/CLI plumbing; do not introduce a separate built-in server recipe solely for this acceleration LoRA.

## Acceptance before enabling support

- [ ] Projection-level reference comparisons cover all four projection types, rank/alpha scaling, base bias, zero strength and BF16 rounding; malformed adapters fail clearly without partial application.
- [ ] Schedule and solver fixtures match the pinned v0.7 reference, including final denoising and deterministic seeded noise. Existing 50-step no-LoRA fixtures still pass.
- [ ] Run native 38k four-step generation first with an unquantized reference base, then independently with Q4_K. Report precision and component error separately; do not infer Q4_K quality from the BF16 experiment.
- [ ] Repeat the 12 portrait prompts and six compiled JSON layouts with the same seeds and settings. Inspect images as well as finite tensors and hashes; document visible differences rather than treating a successful load as image-quality parity.
- [ ] Validate CUDA, Metal and Vulkan before claiming backend support. Measure cold-process and warm generation separately, including adapter load time, GPU allocation and host RSS; do not reuse the 0.72-second PyTorch figure as native performance.
- [ ] Run relevant native API/CLI checks for invalid input, metadata, cancellation and repeated generation, then update [dflow.md](dflow.md) and this draft to describe the actual supported behavior.
