"""Export the full Qwen-Image-2.1 VAE decoder for one or more desktop image sizes.

The diffusers decoder is written for video: each conv squeezes and unsqueezes a time axis, its norms work on 5-D
tensors, and each up block's shortcut folds repeated channels into space through an 8-D reshape. The exported graph
decodes one image with the same weights and 4-D tensors only: for a single frame the shortcut picks channels and
upsamples them, and the temporal upsampling convolution never runs. On an M3 Ultra's CPU and GPU it decodes
512x512 in 208 ms in FP32, against 288 ms for the Diffusers graph, and it is the form the Neural Engine compiler
accepts.
"""

import argparse
import re
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLQwenImage21


def conv(module, x):
    if hasattr(module, "_padding"):  # QwenImage21CausalConv3d, a Conv2d with its own padding
        x = F.pad(x, list(module._padding))
    return F.conv2d(x, module.weight, module.bias, module.stride, module.padding)


def rms_norm(module, x):
    # x / ||x|| * sqrt(C) * gamma over channels; scaled before squaring so FP16 cannot overflow, and an all-zero
    # pixel stays zero instead of becoming NaN.
    y = x * (1 / 64)
    mean = torch.clamp((y * y).mean(1, keepdim=True), min=6e-8)
    return y * torch.rsqrt(mean) * module.gamma.view(1, -1, 1, 1) + module.bias


def shortcut_plan(dup):
    """Which channels the first frame's shortcut copies, as plain ints so tracing records only slices.

    Output channel o, sub-pixel j copies channel src[o][j]: the last time slot, which the first frame keeps, in the
    channel order pixel_shuffle expects."""
    fs, n = dup.factor_s, dup.out_channels
    src = [[(o * dup.factor + (dup.factor_t - 1) * fs * fs + j) // dup.repeats for j in range(fs * fs)]
           for o in range(n)]

    def strided(idx):
        step = idx[1] - idx[0] if len(idx) > 1 else 1
        return (idx[0], step) if step > 0 and all(v == idx[0] + step * k for k, v in enumerate(idx)) else None

    per_channel = [row[0] for row in src]
    if all(len(set(row)) == 1 for row in src) and strided(per_channel):
        return ("nearest", *strided(per_channel), n)
    flat = [v for row in src for v in row]
    if strided(flat):
        return ("shuffle", *strided(flat), len(flat))
    return ("gather", flat)


class SingleImageDecoder(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae
        self.plans = [shortcut_plan(b.avg_shortcut) if b.avg_shortcut is not None else None
                      for b in vae.decoder.up_blocks]

    @staticmethod
    def resnet(block, x):
        h = x if isinstance(block.conv_shortcut, torch.nn.Identity) else conv(block.conv_shortcut, x)
        x = conv(block.conv1, F.silu(rms_norm(block.norm1, x)))
        return conv(block.conv2, F.silu(rms_norm(block.norm2, x))) + h

    @staticmethod
    def attention(block, x):
        b, c, h, w = x.shape
        qkv = conv(block.to_qkv, rms_norm(block.norm, x)).reshape(b, 3 * c, h * w).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        y = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        return conv(block.proj, y.transpose(1, 2).reshape(b, c, h, w)) + x

    @staticmethod
    def shortcut(dup, plan, x):
        if plan[0] == "nearest":
            _, start, step, n = plan
            return F.interpolate(x[:, start::step][:, :n], scale_factor=dup.factor_s, mode="nearest")
        if plan[0] == "shuffle":
            _, start, step, n = plan
            return F.pixel_shuffle(x[:, start::step][:, :n], dup.factor_s)
        return F.pixel_shuffle(x[:, plan[1]], dup.factor_s)

    def forward(self, latent):
        vae, d = self.vae, self.vae.decoder
        x = conv(vae.post_quant_conv, latent)
        x = conv(d.conv_in, x)
        mid = d.mid_block
        x = self.resnet(mid.resnets[0], x)
        for attn, resnet in zip(mid.attentions, mid.resnets[1:]):
            x = self.resnet(resnet, self.attention(attn, x) if attn is not None else x)
        for block, plan in zip(d.up_blocks, self.plans):
            skip = x
            for resnet in block.resnets:
                x = self.resnet(resnet, x)
            if block.upsampler is not None:
                # nearest-exact and nearest select the same pixels for 2x.
                x = conv(block.upsampler.resample[1], F.interpolate(x, scale_factor=2, mode="nearest"))
            if plan is not None:
                x = x + self.shortcut(block.avg_shortcut, plan, skip)
        x = conv(d.conv_out, F.silu(rms_norm(d.norm_out, x)))
        return torch.clamp(x, -1.0, 1.0)


def parse_sizes(parser, text):
    sizes = []
    for item in text.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)x([1-9][0-9]*)", item.strip())
        if not match:
            parser.error("--size must be WIDTHxHEIGHT[,WIDTHxHEIGHT...]")
        width, height = map(int, match.groups())
        if width % 32 or height % 32:
            parser.error("width and height must be multiples of 32")
        sizes.append((width, height))
    if len(set(sizes)) != len(sizes):
        parser.error("a size is listed twice")
    return sizes


def convert(decoder, width, height, precision):
    latent = torch.randn((1, 64, height // 16, width // 16),
                         generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        traced = torch.jit.trace(decoder, latent, check_trace=False)
    return ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="latent", shape=tuple(latent.shape), dtype=np.float32)],
        outputs=[ct.TensorType(name="image", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.macOS14,
        skip_model_load=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vae", required=True, type=Path, help="local Qwen-Image-2.1 Diffusers vae/ directory")
    parser.add_argument("--size", default="512x512",
                        help="image sizes in pixels, WIDTHxHEIGHT[,WIDTHxHEIGHT...]; several give a multifunction "
                             "model (macOS 15) with one function per size sharing one copy of the weights")
    parser.add_argument("--out", required=True, type=Path, help="output .mlpackage")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32",
                        help="fp32 (default) keeps RGB and alpha exact. fp16 is about 10%% faster and half the size, but "
                             "can move alpha at transparent edges: on four 512x512 RGBA images, up to 99/255 at one pixel")
    args = parser.parse_args()

    sizes = parse_sizes(parser, args.size)
    if args.out.suffix != ".mlpackage" or args.out.exists():
        parser.error("--out must be a new .mlpackage path")

    vae = AutoencoderKLQwenImage21.from_pretrained(
        args.vae, torch_dtype=torch.float32, local_files_only=True,
    ).eval()
    if (vae.config.z_dim, vae.config.out_channels, vae.spatial_compression_ratio) != (64, 4, 16):
        parser.error("expected the Qwen-Image-2.1 VAE (64 latent channels, RGBA, 16x spatial scale)")

    decoder = SingleImageDecoder(vae).eval()
    latent = torch.randn((1, 64, 1, sizes[0][1] // 16, sizes[0][0] // 16),
                         generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        reference = vae.decode(latent, return_dict=False)[0][:, :, 0]
        torch.testing.assert_close(decoder(latent[:, :, 0]), reference, rtol=0, atol=1e-4)

    description = "Qwen-Image-2.1 RGBA VAE decoder"
    if len(sizes) == 1:
        model = convert(decoder, *sizes[0], args.precision)
        model.short_description = description
        model.save(str(args.out))
        return

    import tempfile

    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        multifunction = ct.utils.MultiFunctionDescriptor()
        for width, height in sizes:
            part = Path(tmp) / f"{width}x{height}.mlpackage"
            convert(decoder, width, height, args.precision).save(str(part))
            multifunction.add_function(str(part), src_function_name="main",
                                       target_function_name=f"image_{width}x{height}")
        multifunction.default_function_name = f"image_{sizes[0][0]}x{sizes[0][1]}"
        ct.utils.save_multifunction(multifunction, str(args.out))


if __name__ == "__main__":
    main()
