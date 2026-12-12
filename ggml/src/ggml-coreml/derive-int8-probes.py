#!/usr/bin/env python3
# M2 int8 probes: two spec-knob variants of the K2048/N6144 matmul.
#   A: int_8_dynamic_quantize=True   (the layer quantizes activations in-graph)
#   B: is_quantized_weight=True + nbits=8 (weights baked int8 into the model)
# The rig compiles both; the harness-side probe predicts and times vs fp16.
import os, sys
from coremltools.models import datatypes
from coremltools.models.neural_network import NeuralNetworkBuilder
from coremltools.models.utils import save_spec
import numpy as np

K, N, M = 2048, 6144, 512
outdir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/m2int8"
os.makedirs(outdir, exist_ok=True)

# A: dynamic int8 quantization in-graph (x and w fed fp16)
b = NeuralNetworkBuilder(
    input_features=[("x", datatypes.Array(M, K)), ("w", datatypes.Array(K, N))],
    output_features=[("y", datatypes.Array(M, N))],
    disable_rank5_shape_mapping=True)
b.add_batched_mat_mul(name="mm", input_names=["x", "w"], output_name="y",
                      transpose_a=False, transpose_b=False, int_8_dynamic_quantize=True)
save_spec(b.spec, os.path.join(outdir, "int8dyn_M512.mlmodel"))
print("A saved")

# B: baked int8 weight (is_quantized_weight); W random linear-quantized
rng = np.random.default_rng(42)
W = ((rng.standard_normal((N, K)) * 8).round().clip(-127, 127)).astype(np.int8)
scale = np.float32(0.01)
b2 = NeuralNetworkBuilder(
    input_features=[("x", datatypes.Array(M, K))],
    output_features=[("y", datatypes.Array(M, N))],
    disable_rank5_shape_mapping=True)
b2.add_batched_mat_mul(name="mm", input_names=["x"], output_name="y",
                       transpose_a=False, transpose_b=True,
                       weight_matrix_rows=K, weight_matrix_columns=N,
                       W=W, is_quantized_weight=True, quantization_type="linear", nbits=8)
save_spec(b2.spec, os.path.join(outdir, "int8w_M512.mlmodel"))
print("B saved")
