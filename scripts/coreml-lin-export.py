#!/usr/bin/env python3
# Export Neural Engine programs for dense projections of a GGUF, for the experimental Core ML linear runtime
# (src/llama-coreml-lin.mm, LLAMA_COREML_LIN_DIR). Qwen4exp's token-halves pipeline needs the qkvz and output
# projections of the GDN layers and can use the shared experts (see docs/coreml-qwen4-ane-halves.md):
#
#   coreml-lin-export.py model.gguf out --tag qkvz  --tensor attn_qkv_gate --rows 1024 --programs 2
#   coreml-lin-export.py model.gguf out --tag out   --tensor ssm_out       --rows 1024 --programs 1
#   coreml-lin-export.py model.gguf out --tag shexp --tensor shexp         --rows 1024 --programs 1 --layers 1,...,38
#
# --tensor shexp exports the whole gated shared expert: sigmoid(x g) * down(silu(gate x) * up x).
# rows is the number of tokens per call (half of the ubatch). Each projection is split into --programs programs by
# output channels; the runtime runs them concurrently, which uses both Neural Engines of an Ultra.
import argparse
import hashlib
import logging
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


# x [1, cin, 1, rows] W^T as 1x1 convolutions of at most 2048 output channels
def linear(x, w, chunk=2048):
    cout = w.shape[0]
    outs = [mb.conv(x=x, weight=w[s:min(s + chunk, cout), :, None, None]) for s in range(0, cout, chunk)]
    return outs[0] if len(outs) == 1 else mb.concat(values=outs, axis=1)


# y [rows, cout] = body(x [rows, cin]) with int8 per-channel weights
def build(path, rows, cin, body):
    @mb.program(input_specs=[mb.TensorSpec(shape=(rows, cin), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        y = body(mb.expand_dims(x=mb.transpose(x=x, perm=[1, 0]), axes=[0, 2]))
        return mb.transpose(x=mb.squeeze(x=y, axes=[0, 2]), perm=[1, 0], name="y")

    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    cfg = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=4096))
    m = ct.optimize.coreml.linear_quantize_weights(m, cfg)
    m.save(path)


def weight_digest(weights):
    digest = hashlib.sha256()
    for t in weights:
        digest.update(f"{int(t.tensor_type)}:{int(t.shape[0])}:{int(np.prod(t.shape[1:]))}:".encode("ascii"))
        digest.update(t.data)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("--tag", required=True, help="projection name used by the graph (qkvz, out)")
    ap.add_argument("--tensor", required=True, help="GGUF tensor name without blk.N. and .weight, or shexp")
    ap.add_argument("--rows", type=int, required=True, help="tokens per call")
    ap.add_argument("--programs", type=int, default=2, help="programs per projection")
    ap.add_argument("--layers", default="", help="comma-separated layers (default: every layer with the tensor)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    os.makedirs(a.out, exist_ok=True)
    tensors = {t.name: t for t in GGUFReader(a.gguf).tensors}
    shexp = a.tensor == "shexp"
    suffix = "." + ("ffn_down_shexp" if shexp else a.tensor) + ".weight"

    def weight(il, name):
        t = tensors[f"blk.{il}.{name}.weight"]
        rows = int(np.prod(t.shape[1:]))
        return dequantize(t.data, t.tensor_type).reshape(rows, int(t.shape[0])).astype(np.float32)
    layers = [int(x) for x in a.layers.split(",") if x] if a.layers else sorted(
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
        if shexp:
            w = weight(il, "ffn_down_shexp")
            wg, wu, ws = weight(il, "ffn_gate_shexp"), weight(il, "ffn_up_shexp"), weight(il, "ffn_gate_inp_shexp")
            n_in = wg.shape[1]
        else:
            w = weight(il, a.tensor)
            n_in = w.shape[1]
        n_out = w.shape[0]
        step = n_out // a.programs
        if step * a.programs != n_out:
            sys.exit(f"layer {il}: {n_out} output channels do not split into {a.programs} programs")
        names = ["ffn_down_shexp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_gate_inp_shexp"] if shexp else [a.tensor]
        digest = weight_digest(tensors[f"blk.{il}.{name}.weight"] for name in names)
        entry = [a.tag, str(il), str(n_in), str(n_out), str(a.programs), digest]
        for p in range(a.programs):
            c0, c1 = p * step, (p + 1) * step
            name = f"{a.tag}-L{il}-p{p}"
            pkg = os.path.join(a.out, name + ".mlpackage")
            dst = os.path.join(a.out, name + ".mlmodelc")
            wp = np.ascontiguousarray(w[c0:c1])
            if shexp:
                def body(x, wp=wp):
                    h = mb.mul(x=mb.silu(x=linear(x, wg)), y=linear(x, wu))
                    return mb.mul(x=linear(h, wp), y=mb.sigmoid(x=linear(x, ws)))
            else:
                def body(x, wp=wp):
                    return linear(x, wp)
            build(pkg, a.rows, n_in, body)
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.move(str(ct.models.utils.compile_model(pkg)), dst)
            shutil.rmtree(pkg)
            entry += [name + ".mlmodelc", str(c0), str(c1)]
        lines.append(" ".join(entry))
        logging.info("%s layer %d done", a.tag, il)

    with open(manifest, "w") as f:
        f.write(f"rows {a.rows}\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
