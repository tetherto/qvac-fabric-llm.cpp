#!/usr/bin/env python3
# M1 templates: one BatchedMatMul per M (dynamic w input). The runtime picks
# the model for the requested M (rounds up to the nearest generated power).
# The int8-on-ANE program is M2; M1 feeds dequantized fp16.
import os, sys
from coremltools.models import datatypes
from coremltools.models.neural_network import NeuralNetworkBuilder
from coremltools.models.utils import save_spec

K, N = 2048, 6144
outdir = sys.argv[1]
os.makedirs(outdir, exist_ok=True)
for M in (8, 16, 32, 64, 128, 256, 512, 1024):
    builder = NeuralNetworkBuilder(
        input_features=[("x", datatypes.Array(M, K)), ("w", datatypes.Array(K, N))],
        output_features=[("y", datatypes.Array(M, N))],
        disable_rank5_shape_mapping=True)
    builder.add_batched_mat_mul(name="mm", input_names=["x", "w"], output_name="y",
                                transpose_a=False, transpose_b=False)
    out = os.path.join(outdir, f"m1template_M{M}.mlmodel")
    save_spec(builder.spec, out)
    print("saved", out, os.path.getsize(out))
