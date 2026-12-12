#!/usr/bin/env python3
# M2 int8 probes: two spec-knob variants of the matmul.
#   A: int_8_dynamic_quantize=True   (the layer quantizes activations in-graph)
#   B: is_quantized_weight=True + nbits=8 (weights baked int8 into the model)
# derive-int8-probes.py OUTDIR [K N M ...]  (default 2048 6144 8..1024)
import os, sys
import numpy as np
from coremltools.models import datatypes
from coremltools.models.neural_network import NeuralNetworkBuilder
from coremltools.models.utils import save_spec

outdir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/m2int8"
K = int(sys.argv[2]) if len(sys.argv) > 3 else 2048
N = int(sys.argv[3]) if len(sys.argv) > 3 else 6144
shapes = [int(v) for v in sys.argv[4:]] or [8, 16, 32, 64, 128, 256, 512, 1024]
os.makedirs(outdir, exist_ok=True)

rng = np.random.default_rng(42)
# linear int8: the runtime dequant is w = q * quant_scale; quant_scale 0.01
# mirrors the Q8_0 fixture's per-tensor scale. The int8 leg's numerics bar is
# quantization-aware: the KL is reported next to the fp16 KL, not vs 4e-4.
W = ((rng.standard_normal((N, K)) * 8).round().clip(-127, 127)).astype(np.int8).tobytes()

for M in shapes:
    # A: dynamic int8 quantization in-graph (x and w fed fp16)
    b = NeuralNetworkBuilder(
        input_features=[("x", datatypes.Array(M, K)), ("w", datatypes.Array(K, N))],
        output_features=[("y", datatypes.Array(M, N))],
        disable_rank5_shape_mapping=True)
    b.add_batched_mat_mul(name="mm", input_names=["x", "w"], output_name="y",
                          transpose_a=False, transpose_b=False,
                          int_8_dynamic_quantize=True)
    save_spec(b.spec, os.path.join(outdir, f"int8dyn_K{K}_N{N}_M{M}.mlmodel"))
    # B: baked int8 weight (is_quantized_weight)
    b2 = NeuralNetworkBuilder(
        input_features=[("x", datatypes.Array(M, K))],
        output_features=[("y", datatypes.Array(M, N))],
        disable_rank5_shape_mapping=True)
    b2.add_batched_mat_mul(name="mm", input_names=["x"], output_name="y",
                           transpose_a=False, transpose_b=True,
                           weight_matrix_rows=K, weight_matrix_columns=N,
                           W=W, is_quantized_weight=True,
                           quantization_type="linear",
                           quant_scale=np.array([0.01], dtype=np.float32),
                           quant_bias=np.array([0], dtype=np.float32), nbits=8)
    save_spec(b2.spec, os.path.join(outdir, f"int8_K{K}_N{N}_M{M}.mlmodel"))
    # the fp16-baked sibling with the SAME W: the valid numerics gate is
    # y_int8 vs y_fp16w (same weights, quantization error only)
    Wf = np.frombuffer(W, dtype=np.int8).astype(np.float32).reshape(N, K) * 0.01
    b3 = NeuralNetworkBuilder(
        input_features=[("x", datatypes.Array(M, K))],
        output_features=[("y", datatypes.Array(M, N))],
        disable_rank5_shape_mapping=True)
    b3.add_batched_mat_mul(name="mm", input_names=["x"], output_name="y",
                           transpose_a=False, transpose_b=True,
                           weight_matrix_rows=K, weight_matrix_columns=N,
                           W=Wf, is_quantized_weight=False)
    save_spec(b3.spec, os.path.join(outdir, f"fp16w_K{K}_N{N}_M{M}.mlmodel"))
    print(f"saved K{K} N{N} M{M}")
