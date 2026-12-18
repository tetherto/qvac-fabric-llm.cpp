# DFlow LoRA integration

This draft implements unmerged DFlow LoRA inference through Fabric's normal diffusion API and CLI, with the beta schedule and ER-SDE solver needed by the selected four-step checkpoint. It is stacked on [Fabric PR #762](https://github.com/tetherto/qvac-fabric/pull/762), starting at `9a18c36c2d85b16963af4bbd3200af08b2f9dc88`; after that PR merges, rebase and retarget this work to `temp-12429`.

The [native pipeline](../src/runtime/dflow_pipeline.cpp) accepts one DFlow safetensors adapter per request. Adapter parameters are loaded for the denoiser stage and released before decoding. The existing no-LoRA defaults remain Euler ancestral with the shifted linear schedule; select the four-step settings explicitly.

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

The timer surrounds the reference pipeline call and synchronizes CUDA before stopping. It excludes initial model loading, adapter setup and PNG writing. It cannot be compared directly with native cold-process timings in [dflow.md](dflow.md) or the native validation below.

Visual inspection confirmed the broad JSON requests: left/right portrait placement, a two-person side swap, a blue cup and red book in separate positions, and readable `NIGHTFALL` text. Stored boxes use `[y0,x0,y1,x1]` normalized to 0..1000 and are compiled to model-facing pixel coordinates before encoding. Exact box overlap and persistent character identity were not scored. No rerolls were used to replace failures in the comparison.

The 60k comparison showed increasing saturation with extra guidance; its eight-step variant showed heavy grain. These findings do not establish how 38k behaves with extra guidance or eight steps, which were not tested. The chosen default remains the tested 38k four-step setting.

## Native usage

Use the model paths described in [dflow.md](dflow.md) and add these options. Put the pinned checkpoint in `loras/` under its upstream filename:

```sh
sd-cli --diffusion-model dflow-2b-v0.7-BF16.gguf \
  --llm text_encoder/model.safetensors --tokenizer text_encoder/tokenizer.json \
  --vae dinac3_96/model.safetensors --backend cuda --rng cpu \
  --lora-model-dir loras --lora-apply-mode at_runtime \
  --prompt 'A cinematic portrait <lora:dflow2_4steps_edmd_ladd_rank_64_lora_chk00038000:1.0>' \
  --width 1024 --height 1024 --steps 4 \
  --sampling-method er_sde --scheduler beta --eta 1 --cfg-scale 1 \
  --seed 17001 --output portrait.png
```

For compressed four-step inference, use the mixed Q4_K/Q8_0 base described below. The adapter remains separate and unmerged. The original all-Q4_K projection file can introduce anatomy regressions with this distilled adapter.

The C API uses one `sd_lora_t` in `sd_img_gen_params_t.loras`, `lora_count = 1`, multiplier 1.0, `ER_SDE_SAMPLE_METHOD`, `BETA_SCHEDULER`, four steps, `eta = 1`, and `guidance.txt_cfg = 1`. Set the context RNG to `CPU_RNG`; the sampler RNG inherits it unless explicitly overridden. `LORA_APPLY_AUTO` and `LORA_APPLY_AT_RUNTIME` both use unmerged projections. Immediate merging, multiple adapters, and high-noise adapters are rejected.

For DFlow, `beta` means Beta(1.25, 1.25) quantiles with the existing resolution shift. ER-SDE caps the noisy endpoint at 0.9999, uses third-stage divided differences and 16-point Gauss-Legendre quadrature, and returns the clean estimate at the final zero timestep. `eta` sets the independent-normal noise multiplier in [0,1]. Extra sampler arguments and custom schedules remain unsupported. Guidance 1 disables the second PDG pass; attention gain remains separate and is -0.03 at 1024 x 1024. Quality at other resolutions has not been validated for this adapter.

## Adapter format and ownership

[dflow_lora.hpp](../src/model/diffusion/dflow_lora.hpp) accepts `<K>.lora_down.weight`, `<K>.lora_up.weight`, and optional scalar `<K>.alpha`, with or without a `denoiser.` prefix. Alpha defaults to rank. F32, F16 and BF16 adapter tensors are supported. Targets are `attn.qkv`, `attn.proj_out`, `mlp.up`, and `mlp.down` in the six prefix, eighteen middle, and six suffix blocks. Partial sets of complete projection pairs are allowed; the selected checkpoint matches all 120 projections. Other targets, duplicate mappings, incomplete pairs, incompatible ranks/shapes, and non-finite strengths or alpha are rejected before model execution. Matrix values are checked while loading.

[dflow.hpp](../src/model/diffusion/dflow.hpp) evaluates `base(x) + strength * (alpha / rank) * up(down(x))`, preserving BF16 rounding after the base projection, each adapter projection, scaling, and the final addition. [dflow_native.hpp](../src/model/diffusion/dflow_native.hpp) owns the adapter buffers for that request's denoiser. Zero strength takes the base projection path. Later requests construct fresh denoisers, so removal, replacement, cancellation, and errors cannot retain an earlier adapter.

PNG/API metadata records the adapter path and multiplier, matched projection count, unmerged operation, sampler, resolved schedule and timesteps, resolution shift, attention gain, and guidance.

## Quantized four-step base

The fixed-seed train portrait exposed an extra-hand artifact with the original Q4_K file and the 38k adapter. The artifact also appears in the independent v0.7 Python implementation when its linear layers use the same decoded Q4_K values, including an F32 matrix-multiplication control. The unquantized tensors match the original v0.7 checkpoint exactly. Native Q4_K projections with and without the adapter agree with independent calculations, so this reproduction points to sensitivity to quantized weights rather than an adapter-loading error.

Retaining higher precision for attention Q/K/V corrects this reproduction. The supplied preparation script regenerates those 30 matrices as Q8_0 from the original BF16 weights, preserves the other 90 projections as Q4_K byte for byte, and preserves every other tensor. It does not merge or alter the LoRA. This is a mixed-precision model, not recovery of the missing precision from the original Q4_K file.

From the repository root, with the `gguf-py` Python dependencies installed:

```sh
python3 engines/diffusion/scripts/prepare_dflow_v07_lora_gguf.py \
  --base model.safetensors \
  --q4-model dflow-2b-v0.7-Q4_K.gguf \
  --output dflow-v07-Q4_K-Q8_0-QKV.gguf
```

Then use `--diffusion-model dflow-v07-Q4_K-Q8_0-QKV.gguf` with the same adapter and four-step options above. The converter accepts the pinned v0.7 safetensors or the byte-verified lossless BF16 GGUF export. It checks input SHA-256 hashes, verifies every output tensor, publishes the completed file atomically, and refuses to overwrite an existing destination. Other releases or quantizations require separate validation. The output is 1,760,621,280 bytes (about 228 MiB larger than the original Q4_K file), with SHA-256 `96067e336ac43ecae1e959c7b2439760684f6ca5e0f9757f5b09a6a0bd9078ac`.

On 18 December, the same prompt, seed 17001, adapter, strength, guidance and sampler reproduced the corrected bent-arm pose on CUDA, Metal and Vulkan. Three repeats per backend were pixel-identical within that backend. All 18 original prompts were also rendered with the mixed base on CUDA and visually reviewed; the six broad layouts, separate props and readable title were retained. This verifies the reported reproduction and the retained comparison set, not universal anatomical correctness or equality to BF16.

| System | Peak graphics GiB | Peak process RSS GiB | Median image seconds | Median denoising seconds |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 / CUDA | 3.16 | 0.80 | 6.39 | 2.10 |
| M3 Ultra / Metal | 2.39 | 2.41 | 21.66 | 8.83 |
| Strix Halo / Vulkan | 2.62 | 0.39 | 18.34 | 11.24 |

These are three 1024 x 1024 requests in one context. Image time includes stage weight loading, text encoding, four denoising steps and decoding; it excludes context initialization and output writing. Metal's first request took 45.03 seconds; its next two took about 21.65 seconds. Graphics peaks were sampled at a 10 ms target using NVML process allocation, Metal `currentAllocatedSize`, or AMD DRM VRAM plus GTT. RSS is the process high-water mark. Graphics and RSS overlap on unified-memory machines and must not be added. Spark remained unavailable in the cross-system survey.

## Native validation

CUDA validation uses an RTX 5090, the pinned 38k adapter, a byte-verified lossless BF16 export, and the existing Q4_K base. The DFlow translation unit was rebuilt and the CLI and local probes relinked against the CUDA build from #762. The focused checks passed:

- 28 sampler cases against the pinned v0.7 Python reference: linear/beta schedules, 1/2/3/4/7/8/50 steps, and zero/unit noise.
- 18 BF16-base projection cases: all four target types, zero/positive/negative strength, base biases, and F16/BF16 adapter storage.
- 16 additional Q4_K/Q8_0 projection cases against independent F32 decoded-weight calculations, using real model and adapter matrices, with and without the adapter. Maximum relative RMSE on CUDA was 0.00087648.
- 13 malformed-adapter checks covering tensor names, shapes, pairing, types, non-finite values and strength.
- 15 public API checks covering invalid requests, zero-strength equivalence, seeded repeatability, strength changes, cancellation, and adapter removal on the next request.
- The saved 1120 x 1664, 50-step no-LoRA CUDA baseline remains pixel-identical.

All 18 selected prompts were initially rendered at 1024 x 1024 with each native base precision: 36 images with valid dimensions and recorded adapter/sampling metadata. BF16 closely follows the Python reference. Both native precisions followed the six layouts' broad placements, including side swaps, separate blue cup/red book, and readable `NIGHTFALL` title. The original Q4_K set also contains the extra-hand regression addressed by the mixed base above. Image identity, exact box overlap and a numerical quality score are not established by these checks.

| Native base, 18 images each | Mean seconds | Minimum | Maximum |
| --- | ---: | ---: | ---: |
| BF16 | 7.484699 | 7.423914 | 7.576855 |
| Q4_K | 6.883120 | 6.839050 | 6.973250 |

These are cold-process wall times including model loading, encoding, denoising, decoding and PNG writing. They are not comparable to the 0.72-second Python pipeline-call measurement above. No rerolls replaced failures.

The mixed-precision loader and public API probe were rebuilt and exercised on CUDA, Metal and Vulkan. After the loader change, three repeats of the original BF16 and Q4_K CUDA benchmark remain pixel-identical to their saved results. The converter produced the same verified file from safetensors on Linux and from the lossless BF16 GGUF on macOS. Other resolutions, resident-denoiser timing and full CI remain unverified. The draft stays open for review. No model weights, upstream Python loader, generated images, or local test programs are included in the change.
