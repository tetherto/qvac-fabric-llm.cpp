# Experimental DFlow CUDA low-memory runner

This example contains the runtime used for the DFlow v0.7 Q4_K CUDA memory experiment. The C++ bridge executes the native denoiser and text refiner through Fabric's integrated diffusion engine and in-tree GGML. Python reference components provide text encoding/adapter, sampling/guidance and dinac3 VAE decoding. This is a separate development example, not a registered public text-to-image pipeline or a new CUDA kernel.

The bridge retains one route graph at a time. The runner releases native GPU resources before text encoding or VAE decoding, stages inactive companion weights on the CPU, and reloads the denoiser when sampling resumes. The VAE attention trunk remains global; only its convolutional upsampling head is tiled, using 8x8 latent cores and a nine-latent halo. Fixed input extents reuse convolution workspaces. The supported VAE architecture has three residual blocks per level and three upsamplers. CUDA arithmetic and the original BF16 storage-rounding boundaries are preserved; the relaxed Metal/Vulkan activation policy is not enabled.

## Build

Use Linux, a CUDA toolkit compatible with the GPU, CMake 3.19 or later, and a C++17 compiler. From the Fabric repository root, the measured RTX 5090 build uses the architecture below; select the appropriate CUDA architecture for other GPUs:

```sh
cmake -S engines/diffusion/examples/dflow-cuda-lowmem \
  -B build-dflow-lowmem -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120a-real
cmake --build build-dflow-lowmem --target dflow-native-lowmem --parallel 4
```

The library is `build-dflow-lowmem/lib/libdflow-native-lowmem.so`. This standalone example build selects the validated static CUDA/cuBLAS configuration, disables CUDA graph capture and reuses Fabric's engine. Normal Fabric builds do not enable this example or require Python.

## Local assets and Python environment

Use a CUDA-enabled PyTorch environment with NumPy, Pillow, safetensors, transformers and the DFlow reference package's dependencies. The retained experiment used Python 3.12, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132 and transformers 5.19.0. These are recorded versions, not a claim that other combinations are validated.

Prepare this asset layout outside the source checkout:

```text
ASSET_ROOT/
  models/
    dflow-v0.7/          # upstream reference Python source, config.json, text_encoder/
    gguf/dflow-2b-v0.7-Q4_K.gguf
    text-adapter.safetensors
    dinac3_96/           # VAE checkpoint and configuration
  prompts/perfume.txt
  reference/            # retained numerical fixtures; optional with --skip-validation
    manifest.json
    *.npy
```

The reference source/model is `data-archetype/dflow_2b` v0.7 at revision `df87cbeabc1a1e16980614ab74746e4ab1b0e024`. The tested GGUF SHA256 is `4eb8749c2e434cb8a4d067a34241509107bf732ab4cba6b7eb173d38a0befb6b` (1,521,744,160 bytes). Obtain models subject to their own licenses. This example does not download assets or include weights, fixtures or reference Python source. It uses local files in offline mode.

## Run

Set `ASSET_ROOT` to the prepared asset directory. Use a fresh output directory for each run. On a shared GPU host, run through its GPU lease scheduler; this example always uses logical CUDA device 0 within the selected visibility:

```sh
gpu-run -n 1 -- env -u GGML_CUDA_CUBLAS_COMPUTE_TYPE \
  DFLOW_ASSET_ROOT="$ASSET_ROOT" \
  python engines/diffusion/examples/dflow-cuda-lowmem/generate.py \
  --library build-dflow-lowmem/lib/libdflow-native-lowmem.so \
  --output dflow-output --capture-latents
```

On a dedicated machine, omit `gpu-run -n 1 --`. `--asset-root` can replace `DFLOW_ASSET_ROOT`. Use `--prompt-file`, `--width`, `--height`, `--steps` and `--seed` to select inputs. Defaults are the retained perfume prompt, 1120x1664, 50 sampling steps and seed 7002. The runner supports batch one and dimensions divisible by 16, with at most 8192 image tokens. The bridge validates shape/routing bounds and rejects CPU graph fallback.

By default the retained reference manifest and NumPy fixtures must be present. The runner checks numerical error against the manifest tolerance and requires repeat-identical component outputs before rendering. `--validate-only` stops after those checks. `--skip-validation` explicitly permits generation without those separately retained fixtures and records that validation was skipped; it does not establish parity. Input assets, the native library and fixture manifests must come from trusted sources.

`DFLOW_LOW_MEMORY=1` is the only supported runner policy and is selected automatically. A BF16 cuBLAS computation override or per-op profiling is rejected. The output includes `image.png`, `run.json`, fixture results when enabled, and raw GPU-memory samples; `--capture-latents` also saves the final denoising latents.

## Measured scope and limitations

The retained RTX 5090 run completed in 52.335 seconds with 3.014 GiB sampled process GPU allocation, versus 48.414 seconds and 10.113 GiB before staging. Generation includes a 50-step workload with 50 full and 50 path-drop denoiser passes plus two text-refiner calls. All model and sampling computation remained on CUDA. Eight strict Q4_K fixtures passed with maximum relative RMSE 0.01778305. Final denoising latents matched the previous CUDA implementation byte for byte. Tiled VAE decoding changed RGB values slightly: mean absolute pixel error 0.09534 on the 0-255 scale, maximum 3. These are single-image measurements, not broad quality parity or repeated timing averages.

The GPU counter is sampled per-process NVIDIA allocation, including GGML, CUDA workspaces and PyTorch allocator caches. Samples can miss brief peaks. Host RSS reached 4.287 GiB because inactive weights remain in CPU storage. The 3.014 GiB result is not total application RAM, and this example does not demonstrate a 3 GB mobile application. Text conditioning is cached after warmup; generation timing excludes initial loading, fixture checks, warmup and PNG saving, while GPU sampling covers those phases too.

The packaged example was rebuilt from a fresh integrated Fabric source snapshot on 17 December 2026. All eight strict fixtures passed with the same maximum error; the full 50-step run took 52.084 seconds with 3.014 GiB sampled GPU allocation and 4.287 GiB host RSS. Its PNG and denoising latents were byte-identical to the preceding CUDA low-memory run. This verifies the included example, rather than only the earlier external harness.
