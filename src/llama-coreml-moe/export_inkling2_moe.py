#!/usr/bin/env python3
"""Export the Neural Engine experts of an Inkling 2 GGUF for the Core ML MoE sidecar (src/llama-coreml-moe.mm).

For each physical layer, the given experts become `halves` Core ML programs of experts/halves experts each:
    x [G, C, n_embd] F16, w [G, C, 1] F16  ->  y [G, C, n_embd] F16 = w * down(situ(gate(x), up(x)))
with C the capacity (token rows) of every expert. The weights are INT8 per output channel (linear_quantize_weights),
the compute F16, one 1x1 conv chain per expert (the layout the Neural Engine runs fastest).

The experts of a layer are read from --experts (one line of expert ids per physical layer) or chosen as the most
used ones of --routes, CSV lines "ubatch,slot,n_tokens,count_0..count_127" of expert counts per layer slot.

Uses coremltools 9.0, numpy 1.26 and gguf-py from this repository:
    export_inkling2_moe.py Inkling-2-Mini-IQ4_NL.gguf out/ --routes 'route-*.csv' --experts-per-layer 32 --capacity 128
"""

import argparse
import glob
import logging
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402
from gguf import GGUFReader  # noqa: E402

logger = logging.getLogger("export_inkling2_moe")


def field(reader, key):
    f = reader.fields[key]
    return f.contents()


def layer_phys(il, n_phys, core_start, core_end):
    return il if il < n_phys else core_start + (il - n_phys) % (core_end - core_start)


def choose_experts(routes, n_phys, n_expert, n_set, core):
    totals = np.zeros((n_phys, n_expert))
    for path in sorted(glob.glob(routes)):
        for line in open(path):
            parts = line.strip().split(",")
            totals[layer_phys(int(parts[1]), n_phys, *core)] += np.array(parts[3:], dtype=np.float64)
    if not totals.any():
        raise SystemExit(f"no routing counts in {routes}")
    return [list(np.argsort(-totals[p], kind="stable")[:n_set]) for p in range(n_phys)]


def dequant_experts(reader, name, experts):
    t = next(t for t in reader.tensors if t.name == name)
    data = np.asarray(t.data)  # [n_expert, rows, row bytes or values]
    return [gguf.quants.dequantize(data[e], t.tensor_type).astype(np.float32) for e in experts]


def build(path, gate_up, down, capacity, beta, linear_beta):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    G = len(gate_up)
    two_f, K = gate_up[0].shape
    F = two_f // 2
    h = np.float16

    @mb.program(input_specs=[mb.TensorSpec(shape=(G, capacity, K), dtype=types.fp16),
                             mb.TensorSpec(shape=(G, capacity, 1), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def program(x, w):
        xt = mb.transpose(x=x, perm=[0, 2, 1])   # [G, K, C]
        wt = mb.transpose(x=w, perm=[0, 2, 1])   # [G, 1, C]
        outs = []
        for e in range(G):
            xe = mb.reshape(x=mb.slice_by_size(x=xt, begin=[e, 0, 0], size=[1, K, capacity]), shape=[1, K, 1, capacity])
            gu = mb.conv(x=xe, weight=gate_up[e].astype(h)[:, :, None, None])                       # [1, 2F, 1, C]
            g = mb.slice_by_size(x=gu, begin=[0, 0, 0, 0], size=[1, F, 1, capacity])
            u = mb.slice_by_size(x=gu, begin=[0, F, 0, 0], size=[1, F, 1, capacity])
            # situ(g, u) = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)
            a = mb.mul(x=mb.mul(x=mb.tanh(x=mb.mul(x=g, y=h(1.0 / beta))), y=h(beta)), y=mb.sigmoid(x=g))
            a = mb.mul(x=a, y=mb.mul(x=mb.tanh(x=mb.mul(x=u, y=h(1.0 / linear_beta))), y=h(linear_beta)))
            d = mb.conv(x=a, weight=down[e].astype(h)[:, :, None, None])                            # [1, K, 1, C]
            we = mb.reshape(x=mb.slice_by_size(x=wt, begin=[e, 0, 0], size=[1, 1, capacity]), shape=[1, 1, 1, capacity])
            outs.append(mb.mul(x=d, y=we))
        y = outs[0] if G == 1 else mb.concat(values=outs, axis=0)                                  # [G, K, 1, C]
        return mb.transpose(x=mb.reshape(x=y, shape=[G, K, capacity]), perm=[0, 2, 1], name="y")

    model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                       compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    config = ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=4096)
    model = ct.optimize.coreml.linear_quantize_weights(model, ct.optimize.coreml.OptimizationConfig(global_config=config))
    package = path.with_suffix(".mlpackage")
    model.save(str(package))
    compiled = ct.models.utils.compile_model(str(package))
    shutil.rmtree(path, ignore_errors=True)
    shutil.move(compiled, path)
    shutil.rmtree(package)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--experts", type=Path, help="one line of expert ids per physical layer")
    parser.add_argument("--routes", help="glob of routing count CSVs to choose the experts from")
    parser.add_argument("--experts-per-layer", type=int, default=32)
    parser.add_argument("--capacity", type=int, default=128)
    parser.add_argument("--halves", type=int, default=2, help="programs per layer, one per Neural Engine")
    parser.add_argument("--min-tokens", type=int, default=1024)
    parser.add_argument("--layers", help="only these physical layers, e.g. 0-3 (for tests)")
    parser.add_argument("--only-halves", help="only these programs of each layer, e.g. 2,3 (to extend an export with more experts)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    reader = GGUFReader(args.gguf)
    arch = field(reader, "general.architecture")
    if arch not in ("inkling2", "inkling2_loop"):
        raise SystemExit(f"{args.gguf}: architecture {arch} is not Inkling 2")
    n_phys = int(field(reader, f"{arch}.block_count"))
    n_embd = int(field(reader, f"{arch}.embedding_length"))
    n_expert = int(field(reader, f"{arch}.expert_count"))
    n_ff = int(field(reader, f"{arch}.expert_feed_forward_length"))
    beta = float(field(reader, f"{arch}.activation.situ_beta"))
    linear_beta = float(field(reader, f"{arch}.activation.situ_linear_beta"))
    core = (int(field(reader, f"{arch}.loop.start")), int(field(reader, f"{arch}.loop.end"))) if arch == "inkling2_loop" else (0, 1)

    G = args.experts_per_layer
    if G % args.halves:
        raise SystemExit("--experts-per-layer must be a multiple of --halves")
    if args.experts:
        sets = [list(map(int, line.split())) for line in args.experts.read_text().splitlines() if line.strip()]
    elif args.routes:
        sets = choose_experts(args.routes, n_phys, n_expert, G, core)
    else:
        raise SystemExit("give --experts or --routes")
    if len(sets) != n_phys or any(len(s) != G for s in sets):
        raise SystemExit(f"need {n_phys} lines of {G} experts")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "experts.txt").write_text("".join(" ".join(map(str, s)) + "\n" for s in sets))
    (args.output / "config.txt").write_text(
        f"n_embd {n_embd}\nn_ff {n_ff}\nexperts {G}\ncapacity {args.capacity}\nhalves {args.halves}\nmin_tokens {args.min_tokens}\n")

    layers = range(n_phys)
    if args.layers:
        a, _, b = args.layers.partition("-")
        layers = range(int(a), int(b or a) + 1)
    per_half = G // args.halves
    for p in layers:
        gate_up = dequant_experts(reader, f"blk.{p}.ffn_gate_up_exps.weight", sets[p])
        down = dequant_experts(reader, f"blk.{p}.ffn_down_exps.weight", sets[p])
        if gate_up[0].shape != (2 * n_ff, n_embd) or down[0].shape != (n_embd, n_ff):
            raise SystemExit(f"layer {p}: unexpected expert shapes {gate_up[0].shape} {down[0].shape}")
        only = set(map(int, args.only_halves.split(","))) if args.only_halves else set(range(args.halves))
        for hh in range(args.halves):
            if hh not in only:
                continue
            sl = slice(hh * per_half, (hh + 1) * per_half)
            out = args.output / f"layer{p:02d}_{hh}.mlmodelc"
            build(out, gate_up[sl], down[sl], args.capacity, beta, linear_beta)
            logger.info(f"layer {p} half {hh}: {out}")


if __name__ == "__main__":
    main()
