#!/usr/bin/env python3
# M2 fused multi-op FFN probe: y = Wd · ( silu(x·Wg) ⊙ (x·Wu) )
# in ONE CoreML program — gate+up+SiLU+down fused, weights baked fp16.
# derive-ffn.py OUTDIR [D I M ...]   (default 2048 6144 8..2048)
import os, sys
import numpy as np
from coremltools.models import datatypes
from coremltools.models.neural_network import NeuralNetworkBuilder
from coremltools.models.utils import save_spec

outdir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/m2ffn"
D = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
I = int(sys.argv[3]) if len(sys.argv) > 3 else 6144
shapes = [int(v) for v in sys.argv[4:]] or [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
os.makedirs(outdir, exist_ok=True)

rng = np.random.default_rng(7)
Wg = (rng.standard_normal((I, D)) * 0.02).astype(np.float32)   # D -> I
Wu = (rng.standard_normal((I, D)) * 0.02).astype(np.float32)   # D -> I
Wd = (rng.standard_normal((D, I)) * 0.02).astype(np.float32)   # I -> D

for M in shapes:
    b = NeuralNetworkBuilder(
        input_features=[("x", datatypes.Array(M, D))],
        output_features=[("y", datatypes.Array(M, D))],
        disable_rank5_shape_mapping=True)
    b.add_batched_mat_mul(name="gate", input_names=["x"], output_name="g",
                          transpose_a=False, transpose_b=True,
                          weight_matrix_rows=D, weight_matrix_columns=I,
                          W=Wg.T.copy(), bias=None)
    b.add_batched_mat_mul(name="up", input_names=["x"], output_name="u",
                          transpose_a=False, transpose_b=True,
                          weight_matrix_rows=D, weight_matrix_columns=I,
                          W=Wu.T.copy(), bias=None)
    # the NN spec has no SiLU primitive: compose silu(g) = g * sigmoid(g)
    b.add_activation(name="gsig", input_name="g", output_name="gsig",
                     non_linearity="sigmoid")
    b.add_elementwise(name="silu", input_names=["g", "gsig"], output_name="gs",
                      mode="MULTIPLY")
    b.add_elementwise(name="mult", input_names=["gs", "u"], output_name="h",
                      mode="MULTIPLY")
    b.add_batched_mat_mul(name="down", input_names=["h"], output_name="y",
                          transpose_a=False, transpose_b=True,
                          weight_matrix_rows=I, weight_matrix_columns=D,
                          W=Wd.T.copy(), bias=None)
    # name ffn_K<N>_N<N>_M<M>: rt_load_ffn resolves by (K, N, M) and composes
    # its pkg_root as $GGML_COREML_FFN_DIR/mil, so the flat template must use
    # the resolver's exact tokens (D is the model dim = K; I the FFN width = N).
    save_spec(b.spec, os.path.join(outdir, f"ffn_K{D}_N{I}_M{M}.mlmodel"))
    print(f"saved ffn D{D} I{I} M{M}")
