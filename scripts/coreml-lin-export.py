#!/usr/bin/env python3
# Export Neural Engine programs for dense projections of a GGUF, for the experimental Core ML linear runtime
# (src/llama-coreml-lin.mm, LLAMA_COREML_LIN_DIR). Qwen4exp's token-halves pipeline needs the qkvz and output
# projections of the GDN layers:
#
#   coreml-lin-export.py model.gguf out --tag qkvz --tensor attn_qkv_gate --rows 1024
#   coreml-lin-export.py model.gguf out --tag out  --tensor ssm_out       --rows 1024
#
# rows is the number of tokens per call (half of the ubatch). Each projection is split into --programs programs by
# output channels; the runtime runs them concurrently, which uses both Neural Engines of an Ultra.
import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

import coremltools as ct  # noqa: E402
from coremltools.converters.mil import Builder as mb  # noqa: E402
from coremltools.converters.mil.mil import types  # noqa: E402


# y [rows, cout] = x [rows, cin] W^T, as 1x1 convolutions of at most 2048 output channels, int8 per-channel weights
def build(path, rows, w, chunk=2048):
    cout, cin = w.shape

    @mb.program(input_specs=[mb.TensorSpec(shape=(rows, cin), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        x = mb.expand_dims(x=mb.transpose(x=x, perm=[1, 0]), axes=[0, 2])
        outs = [mb.conv(x=x, weight=w[s:min(s + chunk, cout), :, None, None]) for s in range(0, cout, chunk)]
        y = outs[0] if len(outs) == 1 else mb.concat(values=outs, axis=1)
        return mb.transpose(x=mb.squeeze(x=y, axes=[0, 2]), perm=[1, 0], name="y")

    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    cfg = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=4096))
    m = ct.optimize.coreml.linear_quantize_weights(m, cfg)
    m.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("--tag", required=True, help="projection name used by the graph (qkvz, out)")
    ap.add_argument("--tensor", required=True, help="GGUF tensor name without blk.N. and .weight")
    ap.add_argument("--rows", type=int, required=True, help="tokens per call")
    ap.add_argument("--programs", type=int, default=2, help="programs per projection")
    ap.add_argument("--layers", default="", help="comma-separated layers (default: every layer with the tensor)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    tensors = {t.name: t for t in GGUFReader(a.gguf).tensors}
    suffix = "." + a.tensor + ".weight"
    layers = [int(x) for x in a.layers.split(",")] if a.layers else sorted(
        int(n.split(".")[1]) for n in tensors if n.startswith("blk.") and n.endswith(suffix))

    manifest = os.path.join(a.out, "manifest.txt")
    lines = []
    if os.path.exists(manifest):
        with open(manifest) as f:
            head, *lines = f.read().splitlines()
        if int(head.split()[1]) != a.rows:
            sys.exit(f"{manifest} has {head}, not rows {a.rows}")
    lines = [line for line in lines if line.split()[0] != a.tag]

    for il in layers:
        t = tensors[f"blk.{il}{suffix}"]
        w = dequantize(t.data, t.tensor_type).reshape(int(t.shape[1]), int(t.shape[0])).astype(np.float32)
        n_out, n_in = w.shape
        step = n_out // a.programs
        if step * a.programs != n_out:
            sys.exit(f"{t.name}: {n_out} output channels do not split into {a.programs} programs")
        entry = [a.tag, str(il), str(n_in), str(n_out), str(a.programs)]
        for p in range(a.programs):
            c0, c1 = p * step, (p + 1) * step
            name = f"{a.tag}-L{il}-p{p}"
            pkg = os.path.join(a.out, name + ".mlpackage")
            dst = os.path.join(a.out, name + ".mlmodelc")
            build(pkg, a.rows, np.ascontiguousarray(w[c0:c1]))
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.move(str(ct.models.utils.compile_model(pkg)), dst)
            shutil.rmtree(pkg)
            entry += [name + ".mlmodelc", str(c0), str(c1)]
        lines.append(" ".join(entry))
        print(f"{a.tag} layer {il} done", flush=True)

    with open(manifest, "w") as f:
        f.write(f"rows {a.rows}\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
