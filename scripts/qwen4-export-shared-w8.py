"""Compile the Qwen4 single-token shared experts for Apple expert streaming."""

import argparse
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize


def export_layer(tensors, layer, dest):
    try:
        import coremltools as ct  # ty: ignore[import-not-found]
        from coremltools.converters.mil import Builder as mb  # ty: ignore[import-not-found]
        from coremltools.converters.mil.mil import types  # ty: ignore[import-not-found]
        from coremltools.optimize import coreml as opt  # ty: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(f"Shared expert export requires coremltools on macOS: {exc}") from exc

    def weight(name):
        tensor = tensors[f"blk.{layer}.{name}.weight"]
        return dequantize(tensor.data, tensor.tensor_type).reshape(-1, int(tensor.shape[0])).astype(np.float32)

    gate = weight("ffn_gate_shexp")
    up = weight("ffn_up_shexp")
    down = weight("ffn_down_shexp")
    shared_gate = weight("ffn_gate_inp_shexp")
    width = gate.shape[1]

    def linear(x, w):
        return mb.conv(x=x, weight=w[:, :, None, None])

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, width), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def program(x):
        x = mb.expand_dims(x=mb.transpose(x=x, perm=[1, 0]), axes=[0, 2])
        hidden = mb.mul(x=mb.silu(x=linear(x, gate)), y=linear(x, up))
        out = mb.mul(x=linear(hidden, down), y=mb.sigmoid(x=linear(x, shared_gate)))
        return mb.transpose(x=mb.squeeze(x=out, axes=[0, 2]), perm=[1, 0], name="y")

    model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                       compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    config = opt.OpLinearQuantizerConfig(dtype="int8", mode="linear_symmetric", weight_threshold=4096)
    compressed = opt.linear_quantize_weights(model, opt.OptimizationConfig(global_config=config))
    name = f"shexp-L{layer}-p0.mlmodelc"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        package = str(Path(tmp) / "expert.mlpackage")
        compressed.save(package)
        shutil.move(ct.models.utils.compile_model(package), dest / name)
    return f"shexp {layer} {width} {down.shape[0]} 1 {name} 0 {down.shape[0]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="new output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists")
    tensors = {tensor.name: tensor for tensor in GGUFReader(args.model).tensors}
    layers = sorted(int(m[1]) for name in tensors if (m := re.fullmatch(r"blk\.(\d+)\.ffn_down_shexp\.weight", name)))
    if not layers:
        parser.error("model has no Qwen4 shared experts")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "ane-w8"
        dest.mkdir()
        entries = [export_layer(tensors, layer, dest) for layer in layers]
        (dest / "manifest.txt").write_text("\n".join(["rows 1", *entries]) + "\n")
        dest.rename(args.output)


if __name__ == "__main__":
    main()
