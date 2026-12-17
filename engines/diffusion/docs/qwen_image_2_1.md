# Qwen-Image-2.1

Qwen-Image-2.1 supports text-to-image generation and ordered reference-image
editing. The engine detects this architecture from the weights and selects its
flow schedule automatically. Use the dedicated 2.1 VAE and a Qwen3-VL-8B
encoder; earlier Qwen Image model components are not interchangeable.

## Validated model files

| File | Source revision |
| --- | --- |
| `qwen_image_2.1-Q4_K.gguf` | [leejet/Qwen-Image-2.1-GGUF](https://huggingface.co/leejet/Qwen-Image-2.1-GGUF/tree/cc11433936a06e9765f7c0c0b1f0436cfd2b9856) |
| `Qwen3VL-8B-Instruct-Q4_K_M.gguf` | [Qwen/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/tree/f982a07559d4a2f6c8744d840bf6fccab30eea96) |
| `mmproj-Qwen3VL-8B-Instruct-F16.gguf` | Same encoder repository and revision; required for editing with the separate GGUF encoder |
| `qwen_image_2.1_vae_bf16.safetensors` | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/tree/a8342359c61979b06a8dafb1a47991fe1f30e994/vae) |

Weights retain their own licenses. See the [official model license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/LICENSE)
before using or distributing them.

## Native CLI

With a CUDA-enabled build and the model files under `models/`:

```sh
CUDA_VISIBLE_DEVICES=0 ./build/bin/sd-cli \
  --diffusion-model models/qwen_image_2.1-Q4_K.gguf \
  --llm models/Qwen3VL-8B-Instruct-Q4_K_M.gguf \
  --vae models/qwen_image_2.1_vae_bf16.safetensors \
  --backend cuda0 --params-backend cuda0 --diffusion-fa \
  --steps 30 --cfg-scale 6 --sampling-method euler \
  -W 512 -H 512 --seed 42 \
  -p 'A red ceramic teapot on a wooden table, soft daylight.' \
  -o teapot.png
```

Dimensions must be multiples of 32. Dynamic-backend builds must make their CUDA
module discoverable; `GGML_BACKEND_PATH` can point to the backend library file.
The CLI loads backend modules before context creation.

## C API reference editing and RGBA

Set `sd_ctx_params_t.llm_vision_path` to the projector file when using the split
GGUF encoder. Leave prediction and scheduler automatic. Supply references in
`sd_img_gen_params_t.ref_images`, with their count in `ref_images_count`.
References are interpreted in array order, and target generation starts from
noise. FLUX `@imageN` prompt tags are not required.

`sd_ctx_uses_reference_images()` identifies contexts whose reference images
should use that path. `sd_ctx_get_image_channels()` returns the decoded channel
count expected by the context (four for Qwen-Image-2.1, zero for an invalid
context). Decode transparent inputs as RGBA and preserve the channel count when
saving the returned image. The CLI's existing RGB input loader does not preserve
reference alpha; use the C API for transparent references.

The VAE produces RGBA output. Describe an RGBA image on a transparent background
to request transparent content. Alpha values are preserved without thresholding;
model-generated RGB beneath transparent pixels need not be neutral.

## Core ML decoder on macOS

Build the library with `SD_COREML=ON`. Export the official Diffusers VAE
from its local `vae/` directory with PyTorch 2.7, diffusers 0.43, coremltools 9
and NumPy 1.26.4.

```sh
python script/coreml/convert_qwen_image_21_decoder.py \
  --vae /path/to/Qwen-Image-2.1/vae --size 512x512,768x768,1024x768,1024x1024 \
  --out qwen-image-21-vae.mlpackage
xcrun coremlcompiler compile qwen-image-21-vae.mlpackage .
```

Several sizes give a multifunction model (macOS 15 or later) with one function
per size. The file stores one copy of the weights, so four sizes take 966 MB,
the same as one. The exporter decodes one image with 4-D tensors only; the
Diffusers decoder is written for video and folds channels into space through an
8-D reshape. The two agree within 1e-4 in FP32, which the exporter checks.

On an M3 Ultra's CPU and GPU, the exported decoder took 208 ms at 512×512,
471 ms at 768×768, 623 ms at 1024×768 and 827 ms at 1024×1024, against 288,
558, 723 and 936 ms for a conversion of the Diffusers graph.

`--precision fp16` is 10–12% faster and half the size, but can change alpha at
transparent edges. Decoding four 512×512 RGBA generations (an apple, a perfume
bottle, smoke and a sticker) with the same latents in both precisions, opaque
pixels matched within 1/255. Alpha matched within 4/255 on three images; on the
apple, 27 of 262,144 pixels differed by more than 8/255, by up to 99/255.
Running the decoder's last norm and convolution in FP32 did not change this, so
FP32 is the default.

Pass `--model-args qwen_image_2_1_coreml_decoder=qwen-image-21-vae.mlmodelc`
alongside the usual model and VAE paths. The same key is accepted by the C API
in `sd_ctx_params_t.model_args`. Core ML uses CPU and GPU to decode untiled
images of the exported sizes. Other sizes and tiled or circular decoding use
the GGML VAE, and reference encoding uses the GGML encoder.

The Neural Engine compiles the FP16 decoder, all 398 operations, but on an M3
Ultra it decoded 512×512 in 485 ms against 190 ms on CPU and GPU, with RGB at
40.2 dB and alpha up to 4.9/255 from FP32 on opaque images. The decoder
therefore always uses CPU and GPU. The Diffusers graph's 5-D and 8-D tensors
kept the Neural Engine compiler busy for over an hour without finishing.

## Core ML denoiser on macOS

With `--coreml-diffusion` (`sd_ctx_params_t.coreml_diffusion_path`), every
denoising step runs on Core ML and GGML does not load the denoiser. Each step
attends to the prefix (prompt and reference images), whose K/V do not depend
on the step. The first step of a sampling run also takes the prefix tokens and
returns their K/V; later steps attend to that copy, which is released when
sampling ends or is cancelled. The prefix length and the image size are
flexible inputs, so one export serves any prompt, reference layout, and image
size up to 2048×2048 (`--max-size`) with prefixes up to 8192 tokens
(`--max-prefix`). Other sizes and prefixes fail.

Export from the official Diffusers `transformer/` folder
([Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/d26bb61231c349cf6b7896fa83353113880e1ba3/transformer))
with the same Python packages as the decoder. Each chunk holds eight layers
with 8-bit k-means palettes (1.75–1.86 GB, 7.1 GB in total). Run one chunk per
process; each took about 29 minutes on an M3 Ultra, and two can run at once.

```sh
for k in 1 2 3 4; do
  python script/coreml/export_qwen_image_21_coreml.py chunk \
    --weights /path/to/Qwen-Image-2.1/transformer --output qwen21_dit --chunk $k
done
```

Pass the folder with `--coreml-diffusion qwen21_dit`. The weights must match
the export's 32 layers, hidden size 4096 and 64 latent channels; otherwise
loading fails. Matching sizes do not show that both come from the same
checkpoint, and the engine cannot check it: the GGUF is a separate conversion.
The exporter records a SHA-256 of the Diffusers checkpoint's `config.json` and
weight index in each chunk, and the engine logs it at load. Exports from
before this record are logged as unrecorded. LoRAs are rejected. Core ML uses CPU and GPU by default; set
`SD_COREML_COMPUTE_UNITS` to override this.

`--no-prefix` exports chunks that take the prefix K/V from GGML instead. GGML
then loads the denoiser and computes the first step of each run, and the K/V
are copied to Core ML once. Sizes and prefix lengths the export does not take,
prefix caches in other types than F16 and F32
(`qwen_image_2_1_prefix_cache_type`), and runs without prefix caching then use
GGML throughout. `--size WIDTHxHEIGHT` exports one fixed size.

To check an export, capture a GGML step into a new folder, without
`--coreml-diffusion`, and compare the chunks with it. The capture writes
`manifest.json` last, and `verify` rejects a folder without it. `verify` runs
the chunks on GGML's cached prefix and, for an export that computes the
prefix, also as a first step that computes it:

```sh
SDCPP_QWEN21_CAPTURE_DIR=fixture ./build/bin/sd-cli ... --steps 3
python script/coreml/export_qwen_image_21_coreml.py verify \
  --weights /path/to/transformer --fixture fixture --output qwen21_dit
```

`check` runs the same steps in PyTorch, in FP32 or FP16. The residual stream is
divided by 16 (`--rescale`), an exact rewrite, because every read of it goes
through a LayerNorm without affine parameters. This keeps FP16 activations
finite.

Measured on a Mac Studio with an M3 Ultra (96 GB) running macOS 26.7.1, after
a reboot, with 30 Euler steps, CFG 6 and seed 42, using the default export (Core
ML runs every step) and a four-size decoder exported with `--precision fp16`,
which decodes about 20–90 ms faster per image than the FP32 default. `sd-server` requests after a
512×512 warm-up:

| Size | Metal sampling | Core ML sampling | Metal image | Core ML image | PSNR |
| --- | --- | --- | --- | --- | --- |
| 512×512 | 112.75 s | 58.38 s | 114.36 s | 58.57 s | 24.0 dB |
| 768×768 | 256.69 s | 126.52 s | 260.51 s | 127.77 s | 28.6 dB |
| 1024×768 | 347.17 s | 170.22 s | 352.22 s | 171.60 s | 27.6 dB |
| 1024×1024 | 471.97 s | 231.35 s | 478.62 s | 232.92 s | 24.2 dB |

Each decoder function loads on the first latent of its size, which took
1.1–1.4 s in a new compile cache; later decodes at 512×512 took 0.19 s. The
server peaked at 15.0 GB of resident memory, against 11.3 GB on Metal.

With `sd-cli` at 1024×1024, an init image at strength 0.6 took 152.23 s against
311.18 s on Metal (32.8 dB PSNR), and a reference edit took 301.83 s against
570.20 s (33.7 dB).

Against a captured GGML step at 512×512, the Core ML output has a normalized
RMSE of 0.066 when it computes the prefix and 0.069 on GGML's cached prefix;
PyTorch in FP32 gives 0.065 and 0.067, so most of this comes from the Q4_K
GGML weights. A reference edit with a 1,050-token prefix gives 0.048 and 0.047.
A step takes 1.13 s at 512×512. Whole images share their composition with
Metal's; repeated runs are identical.

Peak resident memory with `sd-cli`:

| Run | Metal | Core ML | Core ML, `--no-prefix` |
| --- | --- | --- | --- |
| 512×512 text-to-image | 11.2 GB | 14.0 GB | 19.3 GB |
| 512×512 reference edit | 13.5 GB | 16.7 GB | – |
| 1024×1024 init image | 11.0 GB | 13.6 GB | 19.2 GB |
| 1024×1024 reference edit | 19.3 GB | 22.3 GB | 31.6 GB |

The 512×512 rows and the `--no-prefix` column were measured with the FP32
decoder. Core ML holds the 7.1 GB of palettized chunks and the decoder. With
`--no-prefix`, GGML also holds its 4.2 GB denoiser and its own copy of the
prefix K/V. macOS reports a peak memory footprint 1.3–3.6 GB above these
figures for Core ML, because it also counts GPU allocations. The first load of
the chunks in a new process took 21 s; later loads took 5 s.

On this machine the Neural Engine is slower than the GPU for this model: four
real layers took 152–216 ms each on CPU and Neural Engine against 34 ms on CPU
and GPU. Int8 linear weight quantization also takes 149 ms per layer on the
GPU, so the export uses palettes. Core ML loads each function of a
multifunction model with its own copy of the weights, so the prefix is an input
of the step rather than a separate function. In `sd-server`, the text encoder
loads once. Later requests reuse its weights.

Core ML keeps its compiled GPU programs in the process's cache folder (7.6 GB
for `sd-cli` after these runs). When the disk is nearly full, macOS can delete
files from it. Core ML then logs `resources.bin missing` or `Original module
missing`, and in one run the decoder then aborted with an MPSGraph assertion.
Keep free disk space, or delete `~/Library/Caches/<program>/com.apple.e5rt.e5bundlecache`
so Core ML compiles the models again.

## Validation and limits

Validated with the model files above on RTX 5090 device 0 using CUDA 13.3.
Text-to-image, single/two-reference edits, and transparent generation/editing
were exercised through the C API via a separately modified QVAC addon. The
addon and registry changes are maintained separately from this engine change.
Cancellation, subsequent generation, repeated unload, and missing-projector
failure/recovery were also checked. Other hardware, Turbo, prefix KV caching,
and broad LoRA compatibility have not been validated.

The Qwen VAE skips temporal upsampling on its first frame; applying the existing
Wan video path here corrupts the decoded image. `test-qwen-image-21` checks this
behavior while retaining Wan's temporal convolution, as well as reference-token
ordering and the model's flow schedule:

```sh
ctest --test-dir build --output-on-failure \
  -R 'qwen-image-21|vae-routing|vae-name-conversion|fit-params|lora-validation'
```
