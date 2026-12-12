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

# The harness's EXACT weight fixture (same LCG, same per-row scales): the
# fp16w sibling bakes wf exactly; the int8 sibling bakes wf quantized
# per-row at 8 bits. y_int8 vs y_fp16w is then the TRUE quantization
# error of 8-bit on the real weight distribution — the gate Main asked
# for against the 4e-4 bar.
wf = np.empty((N, K), dtype=np.float32)
seed = 42
for n in range(N):
    seed = (seed * 1103515245 + 12345) & 0xFFFFFFFF
    row_scale = np.exp2(-10.0 + 13.3 * ((seed >> 16) & 0x7FFF) / 16384.0)
    for k in range(K):
        seed = (seed * 1103515245 + 12345) & 0xFFFFFFFF
        wf[n, k] = row_scale * (((seed >> 16) & 0x7FFF) / 16384.0 - 1.0)
if os.environ.get("INT8_PER_TENSOR"):
    # per-tensor scale: finite on ANE at every M (the per-row variant's
    # M>=32 programs miscompile — see the M2 report); the KL then carries
    # the real per-tensor quantization error, not parity.
    row_s = np.array([max(np.abs(wf).max() / 127.0, 1e-12)], dtype=np.float32)
else:
    row_max = np.abs(wf).max(axis=1)
    row_s = np.maximum(row_max / 127.0, 1e-12).astype(np.float32)
q = np.clip(np.rint(wf / row_s.reshape(-1, 1)), -127, 127).astype(np.int8)
# INT8_SCALE_RANK selects the quant_scale array rank: 0=(N,) default,
# 1=(N,1) column, 2=(1,N) row — the M>=32 per-row nan may be an implicit
# broadcast-vs-tiling break; the sweep picks the finite form empirically.
SCALE_RANK = int(os.environ.get("INT8_SCALE_RANK", "0"))
if SCALE_RANK == 1:
    row_s = row_s.reshape(-1, 1)
elif SCALE_RANK == 2:
    row_s = row_s.reshape(1, -1)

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
                           W=q.tobytes(), is_quantized_weight=True,
                           quantization_type="linear",
                           quant_scale=row_s, quant_bias=np.zeros(N, dtype=np.float32),
                           nbits=8)
    save_spec(b2.spec, os.path.join(outdir, f"int8_K{K}_N{N}_M{M}.mlmodel"))
    # the fp16-baked sibling with the SAME W: the valid numerics gate is
    # y_int8 vs y_fp16w (same weights, quantization error only)
    Wf = wf.T.copy()   # the fp32 path takes (K,N): the transpose was the 7.2-KL bug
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
