"""Export six DFlow 2B prefix MLPs for --coreml-diffusion with SD_COREML enabled.

Use the same denoiser GGUF at export and inference. Set --tokens to the sum
of the latent and prepared text lengths. The output directory holds compiled
models for this machine and this sequence length.
"""

import argparse
import tempfile
from pathlib import Path
from typing import Any

import coremltools as ct
import gguf
import numpy as np
from coremltools.converters.mil import Builder
from coremltools.converters.mil.mil import types
from coremltools.models.utils import compile_model

# Core ML registers MIL operations on the builder at runtime.
mb: Any = Builder


def export_layer(tensors, layer, tokens, output):
    stem = f"prefix_layers.{layer}"

    def read(name, shape):
        tensor = tensors[f"denoiser.{stem}.mlp.{name}"]
        if tuple(reversed(tensor.shape)) != shape:
            raise ValueError(f"Unexpected shape for {tensor.name}")
        return gguf.dequantize(tensor.data, tensor.tensor_type).astype(np.float16)

    up = read("up.weight", (9216, 2304))
    down = read("down.weight", (2304, 9216))
    up_bias = read("up.bias", (9216,))
    down_bias = read("down.bias", (2304,))

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, tokens, 2304), dtype=types.fp32)], opset_version=ct.target.macOS15)
    def mlp(x):
        x = mb.cast(x=x, dtype="fp16")
        x = mb.expand_dims(x=mb.transpose(x=x, perm=[0, 2, 1]), axes=[2])
        parts = []
        for i in range(4):
            channels = slice(i * 2304, (i + 1) * 2304)
            hidden = mb.conv(x=x, weight=up[channels, :, None, None].copy(), bias=up_bias[channels])
            hidden = mb.gelu(x=hidden, mode="EXACT")
            # Sum the four partial projections with a single output bias.
            bias = down_bias if i == 0 else np.zeros_like(down_bias)
            parts.append(mb.conv(x=hidden, weight=down[:, channels, None, None].copy(), bias=bias))
        y = mb.add(x=mb.add(x=parts[0], y=parts[1]), y=mb.add(x=parts[2], y=parts[3]))
        y = mb.transpose(x=mb.squeeze(x=y, axes=[2]), perm=[0, 2, 1])
        return mb.cast(x=y, dtype="fp32", name="y")

    model = ct.convert(
        mlp,
        source="milinternal",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        package = str(Path(tmp) / f"{stem}.mlpackage")
        model.save(package)
        compile_model(package, str(output / f"{stem}.mlmodelc"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", required=True, type=int, help="latent tokens + prepared text tokens")
    args = parser.parse_args()
    if not 4 < args.tokens < 16383:
        parser.error("invalid DFlow sequence length")
    reader = gguf.GGUFReader(args.gguf)
    tensors = {t.name: t for t in reader.tensors}
    args.output.mkdir(parents=True, exist_ok=False)
    for layer in range(6):
        export_layer(tensors, layer, args.tokens, args.output)


if __name__ == "__main__":
    main()
