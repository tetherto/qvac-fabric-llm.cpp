#!/usr/bin/env python3
# M1 templates: one BatchedMatMul per M (dynamic w input). The runtime picks
# the model for the requested M (rounds up to the nearest generated power).
# The int8-on-ANE program is M2; M1 feeds dequantized fp16.
import os, sys
from coremltools.models import datatypes
from coremltools.models.neural_network import NeuralNetworkBuilder
from coremltools.models.utils import save_spec

# M1 battery: K2048/N6144. M2 adds diverse shapes via argv:
#   derive-templates.py OUTDIR [K N [M...]]
K, N = 2048, 6144
args = sys.argv[1:]
outdir = args[0]
if len(args) >= 3:
    K, N = int(args[1]), int(args[2])
    Ms = [int(a) for a in args[3:]] or [8, 16, 32, 64, 128, 256, 512, 1024]
else:
    Ms = [8, 16, 32, 64, 128, 256, 512, 1024]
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
