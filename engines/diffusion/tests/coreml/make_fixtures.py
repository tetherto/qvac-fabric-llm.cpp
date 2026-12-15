"""Builds the tiny CoreML models that tests/coreml/test_coreml.cpp runs.

They have the I/O of the real sidecars but a few ops each, with outputs test_coreml.cpp computes exactly:
  unet:  noise_pred[b] = 0.5 * sample[b] + sum_{t,d} ehs[b, t, d] * W[t, d] + 0.001 * timestep[b]
         with W[t, d] = 0.1 * (t + 1) + 0.01 * (d + 1), so a wrong context layout changes the result
         SDXL-style models add sum_a y[b, a] * V[a] with V[a] = 0.02 * (a + 1), where y is either an input (A values)
         or text_embeds (P values) followed by time_ids (K values); time_ids use V[k] = 0.001 * (k + 1)
         unet_chunks/ computes the same as unet_b1 in two chunks: unet_chunk1 returns 0.5 * sample + 0.001 * timestep,
         unet_chunk2 takes that and encoder_hidden_states
  flux:  output = 0.5 * latent + sum_{t,d} context[0, 0, t, d] * W[t, d] + 0.001 * timesteps (FLUX.2 sidecar I/O:
         latent [1, C, H, W], timesteps [1, 1, 1, 1], context [1, 1, T, D]); flux_chunks/ computes it in two chunks
         that pass an fp16 tensor between them; flux_multi/ is flux_chunks/ as a multifunction model with functions
         flux_128x128 (latent 8x8) and flux_256x128 (latent 16 wide, 8 high)
  qwen:  Qwen-Image-2.1 cached-prefix step with one layer of prefix K/V:
         output = reshape(0.5 * latent + c, [1, 64, h * w]) with c = 0.001 * timesteps + 0.001 * sum(prefix_k_0)
         + 0.002 * sum(prefix_v_0) + 0.01 * sum(rope_cos) - 0.01 * sum(rope_sin); latent h and w take 1..4, rope
         tokens 1..16, prefix lengths 1..8. qwen_wide_prefix/ declares a 16-head, 256-wide prefix_k_0;
         qwen_transposed/ is fixed to a 2x3 latent and a 4-token prefix and returns [1, 64, 3, 2]
         qwen_joint/ also takes a new prefix (context, ref_tokens, prefix_index, prefix_mask, prefix_rope_cos and
         prefix_rope_sin, key_bias) and adds 0.001 * sum(context) + 0.002 * sum(ref_tokens) + 0.0001 * sum(prefix_index)
         + 0.001 * sum(prefix_mask) + 0.01 * sum(prefix_rope_cos) - 0.01 * sum(prefix_rope_sin) + 1e-7 * sum(key_bias)
         to c; it returns new_k_0 = prefix_rope_cos repeated to [1, 32, P, 128] and new_v_0 = new_k_0 as [1, P, 32, 128];
         qwen_joint_fp32_kv/ returns them in FP32; both record the source checkpoint "fixture-checkpoint"
  tae:   image = nearest 8x upsampling of latent channels 0..2 (tae_x16: 16x, the scale of TAEF2); tae_multi is tae
         as a multifunction model with functions for 8x8 and 16x8 latents

  python tests/coreml/make_fixtures.py OUT_DIR

pip install coremltools==8.3.0 numpy==1.26.4 (no torch needed)
"""

import shutil
import sys
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import get_new_symbol, types

C, H, W = 4, 8, 8  # latent
T, D = 5, 6  # text tokens, embedding width; T != D so a transposed context gives a different result
A = 7  # y values for the SDXL-style fixture with a y input
P, K = 3, 2  # text_embeds and time_ids values for the Apple-style SDXL fixture


def weights(channels_first):
    w = 0.1 * (np.arange(T)[:, None] + 1) + 0.01 * (np.arange(D)[None, :] + 1)  # [T, D]
    return (w.T[None, :, None, :] if channels_first else w[None]).astype(np.float32)  # [1, D, 1, T] or [1, T, D]


def unet(batch, dtype=types.fp32, channels_first=False, prediction=None, vector=None):
    """vector: None, "y" (a y input) or "text_time" (text_embeds and time_ids inputs)."""
    ctx_shape = (batch, D, 1, T) if channels_first else (batch, T, D)
    specs = [mb.TensorSpec((batch, C, H, W), dtype), mb.TensorSpec((batch,), dtype), mb.TensorSpec(ctx_shape, dtype)]
    if vector == "y":
        specs.append(mb.TensorSpec((batch, A), dtype))
    elif vector == "text_time":
        specs += [mb.TensorSpec((batch, P), dtype), mb.TensorSpec((batch, K), dtype)]

    def body(sample, timestep, encoder_hidden_states, *vectors):
        if dtype == types.fp16:
            sample = mb.cast(x=sample, dtype="fp32")
            timestep = mb.cast(x=timestep, dtype="fp32")
            encoder_hidden_states = mb.cast(x=encoder_hidden_states, dtype="fp32")
            vectors = [mb.cast(x=v, dtype="fp32") for v in vectors]
        c = mb.reduce_sum(x=mb.mul(x=encoder_hidden_states, y=weights(channels_first)),
                          axes=[1, 2, 3] if channels_first else [1, 2], keep_dims=False)
        bias = mb.add(x=c, y=mb.mul(x=timestep, y=np.float32(0.001)))
        scales = {"y": [0.02 * (np.arange(A) + 1)], "text_time": [0.02 * (np.arange(P) + 1), 0.001 * (np.arange(K) + 1)]}
        for v, scale in zip(vectors, scales.get(vector, [])):
            term = mb.reduce_sum(x=mb.mul(x=v, y=scale[None].astype(np.float32)), axes=[1], keep_dims=False)
            bias = mb.add(x=bias, y=term)
        bias = mb.reshape(x=bias, shape=(batch, 1, 1, 1))
        return mb.add(x=mb.mul(x=sample, y=np.float32(0.5)), y=bias, name="noise_pred")

    # mb.program names the inputs after the function's parameters.
    if vector == "y":
        def prog(sample, timestep, encoder_hidden_states, y):
            return body(sample, timestep, encoder_hidden_states, y)
    elif vector == "text_time":
        def prog(sample, timestep, encoder_hidden_states, text_embeds, time_ids):
            return body(sample, timestep, encoder_hidden_states, text_embeds, time_ids)
    else:
        def prog(sample, timestep, encoder_hidden_states):
            return body(sample, timestep, encoder_hidden_states)

    model = ct.convert(mb.program(input_specs=specs, opset_version=ct.target.iOS17)(prog), convert_to="mlprogram",
                       compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.iOS17)
    if prediction:
        model.user_defined_metadata["prediction_type"] = prediction
    return model


def unet_chunks():
    """unet_b1's function in two chunks: the second takes the first's output and a UNet input."""

    @mb.program(input_specs=[mb.TensorSpec((1, C, H, W), types.fp32), mb.TensorSpec((1,), types.fp32)],
                opset_version=ct.target.iOS17)
    def chunk1(sample, timestep):
        t = mb.reshape(x=mb.mul(x=timestep, y=np.float32(0.001)), shape=(1, 1, 1, 1))
        return mb.add(x=mb.mul(x=sample, y=np.float32(0.5)), y=t, name="hidden")

    @mb.program(input_specs=[mb.TensorSpec((1, C, H, W), types.fp32), mb.TensorSpec((1, T, D), types.fp32)],
                opset_version=ct.target.iOS17)
    def chunk2(hidden, encoder_hidden_states):
        c = mb.reduce_sum(x=mb.mul(x=encoder_hidden_states, y=weights(False)), axes=[1, 2], keep_dims=False)
        return mb.add(x=hidden, y=mb.reshape(x=c, shape=(1, 1, 1, 1)), name="noise_pred")

    return [ct.convert(p, convert_to="mlprogram", compute_precision=ct.precision.FLOAT32,
                       minimum_deployment_target=ct.target.iOS17) for p in (chunk1, chunk2)]


def flux_body(latent, timesteps, context, reference_latent=None):
    c = mb.reduce_sum(x=mb.mul(x=context, y=weights(False)[None]), axes=[1, 2, 3], keep_dims=True)
    x = mb.add(x=mb.mul(x=latent, y=np.float32(0.5)), y=c)
    if reference_latent is not None:
        x = mb.add(x=x, y=reference_latent)
    return mb.add(x=x, y=mb.mul(x=timesteps, y=np.float32(0.001)), name="output")


FLUX_SPECS = {"latent": (1, C, H, W), "timesteps": (1, 1, 1, 1), "context": (1, 1, T, D)}


def flux():
    @mb.program(input_specs=[mb.TensorSpec(s, types.fp32) for s in FLUX_SPECS.values()], opset_version=ct.target.iOS17)
    def prog(latent, timesteps, context):
        return flux_body(latent, timesteps, context)

    return ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT32,
                      minimum_deployment_target=ct.target.iOS17)


def flux_reference():
    shapes = [*FLUX_SPECS.values(), FLUX_SPECS["latent"]]

    @mb.program(input_specs=[mb.TensorSpec(s, types.fp32) for s in shapes], opset_version=ct.target.iOS17)
    def prog(latent, timesteps, context, reference_latent):
        return flux_body(latent, timesteps, context, reference_latent)

    return ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT32,
                      minimum_deployment_target=ct.target.iOS17)


def flux_chunks(h=H, w=W):
    """A text-only sidecar with an intermediate named reference_latent."""

    @mb.program(input_specs=[mb.TensorSpec((1, C, h, w), types.fp32),
                             mb.TensorSpec(FLUX_SPECS["timesteps"], types.fp32)], opset_version=ct.target.iOS17)
    def chunk1(latent, timesteps):
        x = mb.add(x=mb.mul(x=latent, y=np.float32(0.5)), y=mb.mul(x=timesteps, y=np.float32(0.001)))
        return mb.cast(x=x, dtype="fp16", name="reference_latent")

    @mb.program(input_specs=[mb.TensorSpec((1, C, h, w), types.fp16),
                             mb.TensorSpec(FLUX_SPECS["context"], types.fp32)], opset_version=ct.target.iOS17)
    def chunk2(reference_latent, context):
        c = mb.reduce_sum(x=mb.mul(x=context, y=weights(False)[None]), axes=[1, 2, 3], keep_dims=True)
        return mb.add(x=mb.cast(x=reference_latent, dtype="fp32"), y=c, name="output")

    return [ct.convert(p, convert_to="mlprogram", compute_precision=ct.precision.FLOAT32,
                       minimum_deployment_target=ct.target.iOS17) for p in (chunk1, chunk2)]


QWEN_CHANNELS, QWEN_HEADS, QWEN_HEAD_DIM = 64, 32, 128
QWEN_MAX_LATENT, QWEN_MAX_PREFIX = 4, 8


def qwen(kind="flexible"):
    """kind: "flexible", "wide_prefix" (16 heads of 256) or "transposed" (fixed 2x3 latent, output [1, 64, 3, 2])."""
    flexible = kind != "transposed"
    heads, head_dim = (16, 256) if kind == "wide_prefix" else (QWEN_HEADS, QWEN_HEAD_DIM)
    h, w = (get_new_symbol(), get_new_symbol()) if flexible else (2, 3)
    tokens = get_new_symbol() if flexible else 6
    prefix = get_new_symbol() if flexible else 4
    shapes = {
        "latent": ((1, QWEN_CHANNELS, h, w), types.fp32),
        "timesteps": ((1,), types.fp32),
        "rope_cos": ((1, 1, tokens, QWEN_HEAD_DIM // 2), types.fp32),
        "rope_sin": ((1, 1, tokens, QWEN_HEAD_DIM // 2), types.fp32),
        "prefix_k_0": ((1, heads, prefix, head_dim), types.fp16),
        "prefix_v_0": ((1, prefix, heads, head_dim), types.fp16),
    }

    @mb.program(input_specs=[mb.TensorSpec(*spec) for spec in shapes.values()], opset_version=ct.target.iOS17)
    def prog(latent, timesteps, rope_cos, rope_sin, prefix_k_0, prefix_v_0):
        def total(x, scale):
            x = mb.cast(x=x, dtype="fp32") if x.dtype == types.fp16 else x
            return mb.mul(x=mb.reduce_sum(x=x, keep_dims=False), y=np.float32(scale))

        c = mb.add(x=mb.mul(x=mb.reduce_sum(x=timesteps, keep_dims=False), y=np.float32(0.001)),
                   y=mb.add(x=mb.add(x=total(prefix_k_0, 0.001), y=total(prefix_v_0, 0.002)),
                            y=mb.add(x=total(rope_cos, 0.01), y=total(rope_sin, -0.01))))
        x = mb.add(x=mb.mul(x=latent, y=np.float32(0.5)), y=c)
        if flexible:
            return mb.reshape(x=x, shape=[1, QWEN_CHANNELS, -1], name="output")
        return mb.transpose(x=x, perm=[0, 1, 3, 2], name="output")

    inputs = None
    if flexible:
        latent_dim = lambda: ct.RangeDim(1, QWEN_MAX_LATENT, default=2)
        prefix_dim = lambda: ct.RangeDim(1, QWEN_MAX_PREFIX, default=4)
        token_dim = ct.RangeDim(1, QWEN_MAX_LATENT * QWEN_MAX_LATENT, default=4)
        dims = {
            "latent": (1, QWEN_CHANNELS, latent_dim(), latent_dim()),
            "timesteps": (1,),
            "rope_cos": (1, 1, token_dim, QWEN_HEAD_DIM // 2),
            "rope_sin": (1, 1, token_dim, QWEN_HEAD_DIM // 2),
            "prefix_k_0": (1, heads, prefix_dim(), head_dim),
            "prefix_v_0": (1, prefix_dim(), heads, head_dim),
        }
        inputs = [ct.TensorType(name=name, shape=ct.Shape(dims[name]),
                                dtype=np.float16 if name.startswith("prefix") else np.float32) for name in dims]
    return ct.convert(prog, convert_to="mlprogram", inputs=inputs, compute_precision=ct.precision.FLOAT32,
                      minimum_deployment_target=ct.target.iOS17)


def qwen_joint(kv_dtype="fp16"):
    """The Qwen fixture that also computes a new prefix's K/V (see the module docstring); kv_dtype "fp32" returns
    them in FP32, which the engine refuses to cache."""
    h, w, tokens, cached, new, text, refs, keys = (get_new_symbol() for _ in range(8))
    shapes = {
        "latent": ((1, QWEN_CHANNELS, h, w), types.fp32),
        "timesteps": ((1,), types.fp32),
        "rope_cos": ((1, 1, tokens, QWEN_HEAD_DIM // 2), types.fp32),
        "rope_sin": ((1, 1, tokens, QWEN_HEAD_DIM // 2), types.fp32),
        "context": ((1, text, QWEN_HEADS * QWEN_HEAD_DIM), types.fp32),
        "ref_tokens": ((1, refs, QWEN_CHANNELS), types.fp32),
        "prefix_index": ((new,), types.int32),
        "prefix_mask": ((1, 1, new, new), types.fp16),
        "prefix_rope_cos": ((1, 1, new, QWEN_HEAD_DIM // 2), types.fp32),
        "prefix_rope_sin": ((1, 1, new, QWEN_HEAD_DIM // 2), types.fp32),
        "key_bias": ((1, 1, 1, keys), types.fp16),
        "prefix_k_0": ((1, QWEN_HEADS, cached, QWEN_HEAD_DIM), types.fp16),
        "prefix_v_0": ((1, cached, QWEN_HEADS, QWEN_HEAD_DIM), types.fp16),
    }

    @mb.program(input_specs=[mb.TensorSpec(*spec) for spec in shapes.values()], opset_version=ct.target.iOS17)
    def prog(latent, timesteps, rope_cos, rope_sin, context, ref_tokens, prefix_index, prefix_mask, prefix_rope_cos,
             prefix_rope_sin, key_bias, prefix_k_0, prefix_v_0):
        def total(x, scale):
            x = mb.cast(x=x, dtype="fp32") if x.dtype != types.fp32 else x
            return mb.mul(x=mb.reduce_sum(x=x, keep_dims=False), y=np.float32(scale))

        terms = [total(timesteps, 0.001), total(prefix_k_0, 0.001), total(prefix_v_0, 0.002), total(rope_cos, 0.01),
                 total(rope_sin, -0.01), total(context, 0.001), total(ref_tokens, 0.002), total(prefix_index, 0.0001),
                 total(prefix_mask, 0.001), total(prefix_rope_cos, 0.01), total(prefix_rope_sin, -0.01),
                 total(key_bias, 1e-7)]
        c = terms[0]
        for term in terms[1:]:
            c = mb.add(x=c, y=term)
        output = mb.reshape(x=mb.add(x=mb.mul(x=latent, y=np.float32(0.5)), y=c), shape=[1, QWEN_CHANNELS, -1],
                            name="output")
        k = mb.tile(x=mb.concat(values=[prefix_rope_cos, prefix_rope_cos], axis=-1), reps=[1, QWEN_HEADS, 1, 1])
        k = mb.cast(x=k, dtype=kv_dtype, name="new_k_0")
        v = mb.transpose(x=k, perm=[0, 2, 1, 3], name="new_v_0")
        return output, k, v

    small = lambda default=2: ct.RangeDim(1, QWEN_MAX_PREFIX, default=default)
    new_dim, cached_dim = small(), small()
    latent_dim = lambda: ct.RangeDim(1, QWEN_MAX_LATENT, default=2)
    token_dim = ct.RangeDim(1, QWEN_MAX_LATENT * QWEN_MAX_LATENT, default=4)
    dims = {
        "latent": (1, QWEN_CHANNELS, latent_dim(), latent_dim()),
        "timesteps": (1,),
        "rope_cos": (1, 1, token_dim, QWEN_HEAD_DIM // 2),
        "rope_sin": (1, 1, token_dim, QWEN_HEAD_DIM // 2),
        "context": (1, small(), QWEN_HEADS * QWEN_HEAD_DIM),
        "ref_tokens": (1, small(1), QWEN_CHANNELS),
        "prefix_index": (new_dim,),
        "prefix_mask": (1, 1, new_dim, new_dim),
        "prefix_rope_cos": (1, 1, new_dim, QWEN_HEAD_DIM // 2),
        "prefix_rope_sin": (1, 1, new_dim, QWEN_HEAD_DIM // 2),
        "key_bias": (1, 1, 1, ct.RangeDim(2, 2 * QWEN_MAX_PREFIX, default=4)),
        "prefix_k_0": (1, QWEN_HEADS, cached_dim, QWEN_HEAD_DIM),
        "prefix_v_0": (1, cached_dim, QWEN_HEADS, QWEN_HEAD_DIM),
    }
    dtypes = {"prefix_index": np.int32, "prefix_mask": np.float16, "key_bias": np.float16,
              "prefix_k_0": np.float16, "prefix_v_0": np.float16}
    inputs = [ct.TensorType(name=name, shape=ct.Shape(dims[name]), dtype=dtypes.get(name, np.float32)) for name in dims]
    model = ct.convert(prog, convert_to="mlprogram", inputs=inputs, compute_precision=ct.precision.FLOAT32,
                       minimum_deployment_target=ct.target.iOS17)
    model.user_defined_metadata["qwen21.source_sha256"] = "fixture-checkpoint"
    return model


def tae(scale, h=H, w=W):
    @mb.program(input_specs=[mb.TensorSpec((1, C, h, w), types.fp32)], opset_version=ct.target.iOS17)
    def prog(latent):
        rgb = mb.slice_by_index(x=latent, begin=[0, 0, 0, 0], end=[1, 3, h, w])
        return mb.upsample_nearest_neighbor(x=rgb, scale_factor_height=scale, scale_factor_width=scale, name="image")

    return ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT32,
                      minimum_deployment_target=ct.target.iOS17)


def save_multifunction(functions, path):
    """Saves {function name: model} as one multifunction model at path."""
    with tempfile.TemporaryDirectory() as tmp:
        desc = ct.utils.MultiFunctionDescriptor()
        for name, model in functions.items():
            part = f"{tmp}/{name}.mlpackage"
            model.save(part)
            desc.add_function(part, src_function_name="main", target_function_name=name)
        desc.default_function_name = next(iter(functions))
        shutil.rmtree(path, ignore_errors=True)
        ct.utils.save_multifunction(desc, str(path))


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fixtures = {
        "unet_b1.mlpackage": unet(1),
        "unet_b1_fp16.mlpackage": unet(1, dtype=types.fp16),
        "unet_b1_channels_first.mlpackage": unet(1, channels_first=True),
        "unet_b2_vpred.mlpackage": unet(2, prediction="v_prediction"),
        "unet_y_b1.mlpackage": unet(1, vector="y"),
        "unet_text_time_b2.mlpackage": unet(2, dtype=types.fp16, channels_first=True, vector="text_time"),
        "tae.mlpackage": tae(8),
        "tae_x16.mlpackage": tae(16),
        "tae_wrong_scale.mlpackage": tae(4),  # [1, 4, 8, 8] -> [1, 3, 32, 32]: neither 8x nor 16x
    }
    for i, model in enumerate(unet_chunks()):
        fixtures[f"unet_chunks/unet_chunk{i + 1}.mlpackage"] = model
    fixtures["flux.mlpackage"] = flux()
    fixtures["flux_reference.mlpackage"] = flux_reference()
    sizes = {"flux_128x128": (H, W), "flux_256x128": (H, 2 * W)}
    multi = [flux_chunks(h, w) for h, w in sizes.values()]
    for i, model in enumerate(multi[0]):
        fixtures[f"flux_chunks/chunk{i + 1}.mlpackage"] = model
    fixtures["flux_mismatched_chunks/chunk1.mlpackage"] = multi[0][0]
    fixtures["flux_mismatched_chunks/chunk2.mlpackage"] = multi[1][1]
    for i in range(2):
        fixtures[f"flux_multi/chunk{i + 1}.mlpackage"] = {name: chunks[i] for name, chunks in zip(sizes, multi)}
    fixtures["qwen/chunk1.mlpackage"] = qwen()
    fixtures["qwen_wide_prefix/chunk1.mlpackage"] = qwen("wide_prefix")
    fixtures["qwen_transposed/chunk1.mlpackage"] = qwen("transposed")
    fixtures["qwen_joint/chunk1.mlpackage"] = qwen_joint()
    fixtures["qwen_joint_fp32_kv/chunk1.mlpackage"] = qwen_joint("fp32")
    fixtures["tae_multi.mlpackage"] = {"tae_64x64": tae(8), "tae_128x64": tae(8, H, 2 * W)}
    for name, model in fixtures.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(model, dict):
            save_multifunction(model, out / name)
        else:
            model.save(str(out / name))
        print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
