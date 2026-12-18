#!/usr/bin/env python3
# Generates the CoreML programs ggml-coreml runs: one fp16 BatchedMatMul per
# row count M, taking x [M, K] and w [K, N] as inputs and returning y [M, N].
# The runtime picks the smallest generated M that covers a request and pads.
#
#   derive-templates.py OUTDIR [K N [M ...]]
#
# With no K N it writes K=2048, N=6144. Default M list: 8 ... 2048 (powers of
# two). Point GGML_COREML_TEMPLATES at OUTDIR. Needs the coremltools package.
import os, sys
from coremltools.models import datatypes
from coremltools.models.neural_network import NeuralNetworkBuilder
from coremltools.models.utils import save_spec

K, N = 2048, 6144
args = sys.argv[1:]
if not args:
    sys.exit(__doc__)
outdir = args[0]
Ms = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
if len(args) >= 3:
    K, N = int(args[1]), int(args[2])
    Ms = [int(a) for a in args[3:]] or Ms
os.makedirs(outdir, exist_ok=True)
prefix = "m1template" if (K, N) == (2048, 6144) else f"m2template_K{K}_N{N}"
for M in Ms:
    builder = NeuralNetworkBuilder(
        input_features=[("x", datatypes.Array(M, K)), ("w", datatypes.Array(K, N))],
        output_features=[("y", datatypes.Array(M, N))],
        disable_rank5_shape_mapping=True)
    builder.add_batched_mat_mul(name="mm", input_names=["x", "w"], output_name="y",
                                transpose_a=False, transpose_b=False)
    out = os.path.join(outdir, f"{prefix}_M{M}.mlmodel")
    save_spec(builder.spec, out)
    print("saved", out, os.path.getsize(out))
