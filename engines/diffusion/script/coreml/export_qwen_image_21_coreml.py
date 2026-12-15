#!/usr/bin/env python3
"""Export the Qwen-Image-2.1 denoiser's step to Core ML.

Every step attends to the prefix (prompt and reference images), whose K/V do not depend on the step. The exported
step takes the cached prefix K/V and, for the first step of a sampling run, the prefix tokens, whose K/V it
returns; GGML then never loads the denoiser. --no-prefix exports the cached-prefix step alone, for which sd.cpp
computes each run's first step with GGML. The prefix length and the image size are flexible input dimensions, so
one export serves any prompt, reference layout and image size. It targets Core ML's CPU and GPU, which outrun the
Neural Engine for this 7B model on Max and Ultra chips.

  check  run the PyTorch step against a captured GGML step (SDCPP_QWEN21_CAPTURE_DIR) and print the error,
         on GGML's prefix and computing the prefix
  chunk  export layers [lo, hi) as <output>/chunk<k>.mlmodelc, FP16 with 8-bit k-means palettes; run each chunk
         in its own process
  verify run the exported chunks on a captured step and print the error and time per call

--weights is the official Diffusers transformer/ folder (Qwen/Qwen-Image-2.1).
"""

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

HIDDEN, HEADS, HEAD_DIM, CHANNELS, LAYERS = 4096, 32, 128, 64, 32


def load_weights(folder, wanted, torch):
    """{name: tensor} for the Diffusers weights whose names wanted(name) accepts."""
    from safetensors import safe_open

    index = json.loads((folder / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    names = [name for name in index if wanted(name)]
    weights = {}
    for file in sorted({index[name] for name in names}):
        with safe_open(str(folder / file), framework="pt") as handle:
            for name in names:
                if index[name] == file:
                    weights[name] = handle.get_tensor(name)
    return weights


def build_step(torch, weights, lo, hi, dtype, rescale=1.0, with_prefix=False):
    """The cached-prefix step restricted to layers [lo, hi).

    Inputs (Core ML order): the first chunk takes latent, timesteps, rope_cos, rope_sin; later chunks take
    hidden_<lo>, mod, temb, rope_cos, rope_sin. Every chunk takes prefix_k_<i> [1, 32, P, 128] and prefix_v_<i> [1, P, 32, 128]
    for its layers. The last chunk returns output [1, 64, h*w]; the others return hidden_<hi> (and mod and temb
    from the first chunk). No image size is fixed in the graph.

    rescale divides the residual stream by a power of two. Every read of the stream is a LayerNorm without affine
    parameters, so with eps scaled to match this changes nothing but keeps FP16 activations finite.
    """
    F = torch.nn.functional

    def param(name, scale=1.0):
        value = weights[name].float() * scale
        return torch.nn.Parameter(value.to(dtype), requires_grad=False)

    class Layer(torch.nn.Module):
        def __init__(self, i):
            super().__init__()
            p = f"transformer_blocks.{i}."
            self.q = param(p + "attn.to_q.weight")
            self.k = param(p + "attn.to_k.weight")
            self.v = param(p + "attn.to_v.weight")
            self.o = param(p + "attn.to_out.0.weight", 1 / rescale)
            self.norm_q = param(p + "attn.norm_q.weight")
            self.norm_k = param(p + "attn.norm_k.weight")
            self.gate = param(p + "img_mlp.gate_layer.weight")
            self.proj = param(p + "img_mlp.proj.weight")
            self.out = param(p + "img_mlp.out.weight", 1 / rescale)

        @staticmethod
        def rms(x, weight):
            # LayerNorm of [x, -x] (mean 0, variance mean(x^2)) is RMSNorm; its reduction stays accurate in FP16.
            y = F.layer_norm(torch.cat((x, -x), -1), (2 * x.shape[-1],), eps=1e-6)
            return y[..., : x.shape[-1]] * weight

        def qkv(self, x, mod, cos, sin):
            """The attention inputs after RoPE: q and k [1, 32, n, 128], v [1, n, 32, 128]."""
            eps = 1e-6 / (rescale * rescale)
            h = F.layer_norm(x, (HIDDEN,), eps=eps) * (1 + mod.chunk(4, -1)[0])
            q = self.rms(F.linear(h, self.q).view(1, -1, HEADS, HEAD_DIM), self.norm_q).transpose(1, 2)
            k = self.rms(F.linear(h, self.k).view(1, -1, HEADS, HEAD_DIM), self.norm_k).transpose(1, 2)

            def rope(t):  # interleaved pairs, as GGML's Rope::apply_rope
                a, b = t[..., 0::2], t[..., 1::2]
                return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

            return rope(q), rope(k), F.linear(h, self.v).view(1, -1, HEADS, HEAD_DIM)

        def finish(self, x, mod, attention):
            _, gate1, scale2, gate2 = mod.chunk(4, -1)
            eps = 1e-6 / (rescale * rescale)
            attention = attention.transpose(1, 2).reshape(1, -1, HIDDEN)
            x = x + torch.tanh(gate1) * F.linear(attention, self.o)
            h = F.layer_norm(x, (HIDDEN,), eps=eps) * (1 + scale2)
            return x + torch.tanh(gate2) * F.linear(F.silu(F.linear(h, self.gate)) * F.linear(h, self.proj), self.out)

        def forward(self, x, mod, cos, sin, prefix_k, prefix_v):
            q, k, v = self.qkv(x, mod, cos, sin)
            k = torch.cat((prefix_k, k), 2)
            v = torch.cat((prefix_v, v), 1).transpose(1, 2)
            return self.finish(x, mod, F.scaled_dot_product_attention(q, k, v))

    class Step(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(Layer(i) for i in range(lo, hi))
            if lo == 0:
                self.img_in = param("img_in.weight", 1 / rescale)
                self.time_1 = param("time_text_embed.timestep_embedder.linear_1.weight")
                self.time_2 = param("time_text_embed.timestep_embedder.linear_2.weight")
                self.modulation = param("modulation.1.weight")
                half = 128
                freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
                self.register_buffer("freqs", freqs, persistent=False)
                if with_prefix:
                    self.text_norm = param("txt_in.text_norm.weight")
                    self.text_in = param("txt_in.in_layer.weight")
                    self.text_out = param("txt_in.out_layer.weight", 1 / rescale)
            if with_prefix:
                self.register_buffer("prefix_mod", prefix_modulation(torch, weights).to(dtype)[:, None], persistent=False)
            if hi == LAYERS:
                self.norm_out = param("norm_out.linear.weight")
                self.proj_out = param("proj_out.weight")

        def embed_prefix(self, context, ref_tokens, index):
            # Zero-centred RMSNorm in FP32: text encoder states can exceed FP16's range when squared.
            text = context.float()
            text = text * torch.rsqrt(text.pow(2).mean(-1, keepdim=True) + 1e-6)
            text = text.to(dtype) * (1 + self.text_norm)
            text = F.linear(F.gelu(F.linear(text, self.text_in), approximate="tanh"), self.text_out)
            images = F.linear(ref_tokens.to(dtype), self.img_in)
            return torch.index_select(torch.cat((text, images), 1), 1, index.long())

        def forward(self, *args):
            a = dict(zip(chunk_inputs(lo, hi, with_prefix), args))
            if lo == 0:
                # Timesteps are already on the [0, 1000] scale; cos occupies the first half.
                angles = a["timesteps"].float().reshape(1, 1) * self.freqs[None]
                embedding = torch.cat((torch.cos(angles), torch.sin(angles)), -1).to(dtype)
                temb = F.silu(F.linear(F.silu(F.linear(embedding, self.time_1)), self.time_2))
                mod = F.linear(temb, self.modulation)
                x = F.linear(a["latent"].to(dtype).flatten(2).transpose(1, 2), self.img_in)
            else:
                x, mod, temb = a[f"hidden_{lo}"], a["mod"], a["temb"]
            cos, sin = a["rope_cos"].to(dtype), a["rope_sin"].to(dtype)
            new_k, new_v = [], []
            if with_prefix:
                xp = self.embed_prefix(a["context"], a["ref_tokens"], a["prefix_index"]) if lo == 0 else a[f"prefix_hidden_{lo}"]
                mask = a["prefix_mask"].to(dtype)
                pcos, psin = a["prefix_rope_cos"].to(dtype), a["prefix_rope_sin"].to(dtype)
                # The target attends to the cached and the new prefix and to itself; key_bias hides placeholders.
                bias = torch.cat((a["key_bias"].to(dtype), torch.zeros_like(x[:, None, None, :, 0])), -1)
            for i, layer in enumerate(self.layers):
                pk, pv = a[f"prefix_k_{lo + i}"].to(dtype), a[f"prefix_v_{lo + i}"].to(dtype)
                if not with_prefix:
                    x = layer(x, mod[:, None], cos, sin, pk, pv)
                    continue
                qp, kp, vp = layer.qkv(xp, self.prefix_mod, pcos, psin)
                new_k.append(kp)
                new_v.append(vp)
                if lo + i < LAYERS - 1:  # prefix tokens never attend to the target
                    xp = layer.finish(xp, self.prefix_mod,
                                      F.scaled_dot_product_attention(qp, kp, vp.transpose(1, 2), attn_mask=mask))
                q, k, v = layer.qkv(x, mod[:, None], cos, sin)
                k = torch.cat((pk, kp, k), 2)
                v = torch.cat((pv, vp, v), 1).transpose(1, 2)
                x = layer.finish(x, mod[:, None], F.scaled_dot_product_attention(q, k, v, attn_mask=bias))
            prefix_out = (*new_k, *new_v) + ((xp,) if with_prefix and hi < LAYERS else ())
            if hi < LAYERS:
                return ((x, mod, temb) if lo == 0 else (x,)) + prefix_out
            scale = F.linear(temb, self.norm_out)[:, None]
            x = F.layer_norm(x, (HIDDEN,), eps=1e-6 / (rescale * rescale)) * (1 + scale)
            x = F.linear(x, self.proj_out)
            # [1, 64, h*w] has the memory order of the latent, so no size is baked into the graph.
            return (x.transpose(1, 2).float(),) + prefix_out

    return Step().eval()


def prefix_modulation(torch, weights):
    """The modulation of prefix tokens: GGML embeds them at timestep 0, so it is a constant [1, 4 * hidden]."""
    F = torch.nn.functional
    w = {name: weights[name].float() for name in
         ("time_text_embed.timestep_embedder.linear_1.weight", "time_text_embed.timestep_embedder.linear_2.weight",
          "modulation.1.weight")}
    embedding = torch.cat((torch.ones(1, 128), torch.zeros(1, 128)), -1)  # cos(0) then sin(0)
    temb = F.silu(F.linear(F.silu(F.linear(embedding, w["time_text_embed.timestep_embedder.linear_1.weight"])),
                           w["time_text_embed.timestep_embedder.linear_2.weight"]))
    return F.linear(temb, w["modulation.1.weight"])


def placeholder_prefix(np):
    """New-prefix inputs for steps whose prefix is cached: one token that key_bias hides from the target."""
    return {"context": np.zeros((1, 1, HIDDEN), np.float32), "ref_tokens": np.zeros((1, 1, CHANNELS), np.float32),
            "prefix_index": np.zeros(1, np.int32), "prefix_mask": np.zeros((1, 1, 1, 1), np.float16),
            "prefix_rope_cos": np.ones((1, 1, 1, HEAD_DIM // 2), np.float32),
            "prefix_rope_sin": np.zeros((1, 1, 1, HEAD_DIM // 2), np.float32)}


def placeholder_cache(np):
    """Cached-prefix inputs for the step that computes the prefix: one token that key_bias hides."""
    values = {}
    for i in range(LAYERS):
        values[f"prefix_k_{i}"] = np.zeros((1, HEADS, 1, HEAD_DIM), np.float16)
        values[f"prefix_v_{i}"] = np.zeros((1, 1, HEADS, HEAD_DIM), np.float16)
    return values


def key_bias(cached, new, hide_cached, np):
    bias = np.zeros((1, 1, 1, cached + new), np.float16)
    bias[..., :cached] = -60000 if hide_cached else 0
    bias[..., cached:] = 0 if hide_cached else -60000
    return bias


def read_fixture(folder, np):
    """The step's inputs and, separately, GGML's output. A capture without manifest.json is incomplete."""
    if not (folder / "manifest.json").is_file():
        raise SystemExit(f"{folder} has no manifest.json; capture again into a new folder")
    manifest = json.loads((folder / "manifest.json").read_text())
    _, _, h, w = manifest["latent"]
    prefix, layers = manifest["prefix_length"], manifest["layers"]
    read = lambda name, dtype: np.fromfile(folder / name, dtype=dtype)
    fixture = {
        # GGML [w, h, 64, 1] memory is Core ML [1, 64, h, w].
        "latent": read("latent.f32", np.float32).reshape(1, CHANNELS, h, w),
        "timesteps": read("timestep.f32", np.float32).reshape(1),
        "rope_cos": read("rope_cos.f32", np.float32).reshape(1, 1, h * w, HEAD_DIM // 2),
        "rope_sin": read("rope_sin.f32", np.float32).reshape(1, 1, h * w, HEAD_DIM // 2),
    }
    reference = read("output.f32", np.float32).reshape(1, CHANNELS, h, w)
    for i in range(layers):
        fixture[f"prefix_k_{i}"] = read(f"prefix_k_{i}.f16", np.float16).reshape(1, HEADS, prefix, HEAD_DIM)
        fixture[f"prefix_v_{i}"] = read(f"prefix_v_{i}.f16", np.float16).reshape(1, prefix, HEADS, HEAD_DIM)
    return fixture, reference, h, w, prefix


def read_prefix_fixture(folder, np):
    """The prefix function's inputs from a capture, or None for a capture without them."""
    manifest = json.loads((folder / "manifest.json").read_text())
    if "text_tokens" not in manifest:
        return None
    p, text, refs = manifest["prefix_length"], manifest["text_tokens"], manifest["ref_count"]
    read = lambda name, dtype: np.fromfile(folder / name, dtype=dtype)
    return {
        "context": read("context.f32", np.float32).reshape(1, text, HIDDEN),
        "ref_tokens": read("ref_tokens.f32", np.float32).reshape(1, refs, CHANNELS),
        "prefix_index": read("prefix_index.i32", np.int32).reshape(p),
        "prefix_mask": read("prefix_mask.f16", np.float16).reshape(1, 1, p, p),
        "prefix_rope_cos": read("prefix_rope_cos.f32", np.float32).reshape(1, 1, p, HEAD_DIM // 2),
        "prefix_rope_sin": read("prefix_rope_sin.f32", np.float32).reshape(1, 1, p, HEAD_DIM // 2),
    }



def metrics(actual, reference, np):
    actual, reference = actual.astype(np.float64).ravel(), reference.astype(np.float64).ravel()
    rmse = float(np.sqrt(np.mean((actual - reference) ** 2)))
    return {"normalized_rmse": rmse / float(np.sqrt(np.mean(reference ** 2))),
            "cosine": float(actual @ reference / (np.linalg.norm(actual) * np.linalg.norm(reference))),
            "max_abs_error": float(np.max(np.abs(actual - reference)))}


def chunk_inputs(lo, hi, with_prefix=False):
    """The hidden state passed between chunks is named after the layer it enters: hidden_<layer>."""
    head = ["latent", "timesteps", "rope_cos", "rope_sin"] if lo == 0 else [f"hidden_{lo}", "mod", "temb", "rope_cos", "rope_sin"]
    if with_prefix:
        head += (["context", "ref_tokens", "prefix_index"] if lo == 0 else [f"prefix_hidden_{lo}"]) + \
                ["prefix_mask", "prefix_rope_cos", "prefix_rope_sin", "key_bias"]
    return head + [f"prefix_k_{i}" for i in range(lo, hi)] + [f"prefix_v_{i}" for i in range(lo, hi)]


def chunk_outputs(lo, hi, with_prefix=False):
    """With the prefix inputs, each chunk also returns its layers' new prefix K/V as new_k_<i> and new_v_<i>."""
    names = ["output"] if hi == LAYERS else [f"hidden_{hi}", "mod", "temb"] if lo == 0 else [f"hidden_{hi}"]
    if with_prefix:
        names += [f"new_k_{i}" for i in range(lo, hi)] + [f"new_v_{i}" for i in range(lo, hi)]
        names += [f"prefix_hidden_{hi}"] if hi < LAYERS else []
    return names


def run_chunks(models, bounds, inputs, with_prefix=False):
    """Runs the chunks in order on the step's inputs; returns the last chunk's output and the new prefix K/V."""
    values = dict(inputs)
    for k, (model, lo, hi) in enumerate(zip(models, bounds[:-1], bounds[1:]), 1):
        produced = model.predict({name: values[name] for name in chunk_inputs(lo, hi, with_prefix)})
        missing = [name for name in chunk_outputs(lo, hi, with_prefix) if name not in produced]
        if missing:
            raise SystemExit(f"chunk {k} does not return {', '.join(missing)}")
        values.update(produced)
    return values["output"], {name: values[name] for name in values if name.startswith(("new_k_", "new_v_"))}


def judge(actual, reference, max_nrmse, np):
    """The comparison with GGML's output, and why it fails (None when it passes)."""
    if actual.size != reference.size:
        return {"finite": False}, f"Core ML returned {actual.size} values, GGML {reference.size}"
    result = {"finite": bool(np.isfinite(actual).all()), **metrics(actual, reference, np)}
    if not result["finite"]:
        return result, "Core ML output has non-finite values"
    if not all(math.isfinite(result[key]) for key in ("normalized_rmse", "cosine", "max_abs_error")):
        return result, "the error metrics are not finite"
    if result["normalized_rmse"] > max_nrmse:
        return result, "Core ML output does not match the GGML step"
    return result, None


def check(args, np, torch):
    """Runs the step in PyTorch on a captured GGML step: on GGML's cached prefix and, when the capture has the
    prefix inputs, computing the prefix itself as the export's first step does."""
    fixture, reference, h, w, prefix = read_fixture(args.fixture, np)
    prefix_fixture = read_prefix_fixture(args.fixture, np)
    with_prefix = prefix_fixture is not None
    dtype = {"fp32": torch.float32, "fp16": torch.float16}[args.dtype]
    print(f"Loading the transformer as {dtype} ({w * 16}x{h * 16}, {prefix} prefix tokens)", flush=True)
    weights = load_weights(args.weights, lambda name: True, torch)
    step = build_step(torch, weights, 0, LAYERS, dtype, args.rescale, with_prefix)
    del weights
    gc.collect()
    peak = {"value": 0.0}

    def watch(module, inputs, output):
        peak["value"] = max(peak["value"], float(output.float().abs().max()))

    for layer in step.layers:
        layer.register_forward_hook(watch)

    def run(values):
        with torch.inference_mode():
            out = step(*[torch.from_numpy(values[name]) for name in chunk_inputs(0, LAYERS, with_prefix)])
        out = out if isinstance(out, tuple) else (out,)
        return out[0].numpy(), dict(zip(chunk_outputs(0, LAYERS, with_prefix)[1:], (o.float().numpy() for o in out[1:])))

    cached = dict(fixture)
    if with_prefix:
        cached.update(placeholder_prefix(np), key_bias=key_bias(prefix, 1, False, np))
    actual, _ = run(cached)
    result = {"dtype": args.dtype, "rescale": args.rescale, "max_abs_residual": peak["value"],
              "finite": bool(np.isfinite(actual).all()), **metrics(actual, reference, np)}
    print(json.dumps(result, indent=2), flush=True)
    if with_prefix:
        actual, new = run({**fixture, **prefix_fixture, **placeholder_cache(np), "key_bias": key_bias(1, prefix, True, np)})
        worst = max((metrics(new["new_" + name[7:]], fixture[name], np)["normalized_rmse"], name)
                    for name in fixture if name.startswith(("prefix_k_", "prefix_v_")))
        print(json.dumps({"computing_the_prefix": metrics(actual, reference, np), "worst_prefix_layer": worst[1],
                          "worst_prefix_nrmse": worst[0]}, indent=2), flush=True)


def timestep_only_ops(program, input_name):
    """Ops before any matmul that depend only on input_name: the sinusoidal timestep embedding stays FP32."""
    depends, keep = {input_name}, set()
    for op in program.functions["main"].operations:
        if op.op_type in ("linear", "matmul", "conv"):
            continue
        values = []
        for value in op.inputs.values():
            values.extend(value if isinstance(value, (list, tuple)) else [value])
        computed = [v for v in values if getattr(v, "op", None) is not None and v.op.op_type != "const"]
        if (computed and all(v.name in depends for v in computed)) or \
                (not computed and any(getattr(v, "name", None) == input_name for v in values)):
            keep.add(op.name)
            depends.update(o.name for o in op.outputs)
    return keep


PALETTIZE = """
import shutil, sys
import coremltools as ct
package, bits, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
config = ct.optimize.coreml.OptimizationConfig(ct.optimize.coreml.OpPalettizerConfig(
    mode="kmeans", nbits=bits, weight_threshold=2048, num_kmeans_workers=workers))
model = ct.optimize.coreml.palettize_weights(ct.models.MLModel(package, skip_model_load=True), config)
shutil.rmtree(package)
model.save(package)
"""


def source_fingerprint(weights):
    """Which Diffusers checkpoint an export read: the model class, and SHA-256 of its config.json and weight index.

    The engine logs it at load. It cannot compare it with the GGUF, which is a separate conversion."""
    import hashlib

    digest = hashlib.sha256()
    for name in ("config.json", "diffusion_pytorch_model.safetensors.index.json"):
        digest.update((weights / name).read_bytes())
    model = json.loads((weights / "config.json").read_text()).get("_class_name", "unknown")
    return {"qwen21.source_model": model, "qwen21.source_sha256": digest.hexdigest()}


def convert_function(args, np, torch, module, names, shapes, outputs, fp32_inputs, keep_fp32, package, metadata=None):
    """Traces module, converts it with names' shapes (Core ML shapes or RangeDims) and saves it to package with
    metadata among its user-defined metadata."""
    import coremltools as ct

    dtypes = {"prefix_index": (torch.int32, np.int32)}
    example = []
    for name in names:
        shape = [d.default if hasattr(d, "default") else d for d in shapes[name]]
        torch_dtype = dtypes.get(name, (torch.float32 if name in fp32_inputs else torch.float16,))[0]
        example.append(torch.zeros(*shape, dtype=torch_dtype))
    with torch.inference_mode():
        traced = torch.jit.trace(module, tuple(example), check_trace=False)
    inputs = [ct.TensorType(name=name, shape=shapes[name],
                            dtype=dtypes.get(name, (None, np.float32 if name in fp32_inputs else np.float16))[1])
              for name in names]
    outputs = [ct.TensorType(name=name, dtype=np.float32 if name == "output" else np.float16) for name in outputs]
    target = ct.target.macOS15
    fp32_ops = set()
    for name in keep_fp32:
        program = ct.convert(traced, convert_to="milinternal", inputs=inputs, minimum_deployment_target=target)
        fp32_ops |= timestep_only_ops(program, name)
        del program
    model = ct.convert(traced, convert_to="mlprogram", inputs=inputs, outputs=outputs,
                       compute_precision=ct.transform.FP16ComputePrecision(op_selector=lambda op: op.name not in fp32_ops),
                       minimum_deployment_target=target, skip_model_load=True)
    del traced
    gc.collect()
    shutil.rmtree(package, ignore_errors=True)
    model.save(str(package))
    del model
    gc.collect()
    if args.palette_bits:
        started = time.perf_counter()
        subprocess.run([sys.executable, "-c", PALETTIZE, str(package), str(args.palette_bits), str(args.kmeans_workers)],
                       check=True)
        print(f"{package.name}: palettized to {args.palette_bits} bits in {time.perf_counter() - started:.0f}s", flush=True)
    if metadata:
        tag_package(package, metadata)


def tag_package(package, metadata):
    """Adds metadata to a saved package's user-defined metadata."""
    import coremltools as ct

    model = ct.models.MLModel(str(package), skip_model_load=True)
    model.user_defined_metadata.update(metadata)
    tagged = package.with_name(package.stem + ".tagged.mlpackage")
    shutil.rmtree(tagged, ignore_errors=True)
    model.save(str(tagged))  # saving over the package it was read from could lose its weights
    del model
    shutil.rmtree(package)
    tagged.rename(package)


def input_shapes(ct, lo, hi, size, max_size, max_prefix, with_prefix):
    """Each input's shape for layers [lo, hi): fixed ints, or RangeDims for flexible sizes and prefixes. Trace
    examples (the RangeDims' defaults) stay inside the ranges, so small limits convert too."""
    if size == "any":
        side = min(32, max_size // 16)  # 512x512 unless --max-size is smaller
        h = w = side
    else:
        width, height = (int(v) for v in size.lower().split("x"))
        h, w = height // 16, width // 16
    tokens, example_prefix = h * w, min(32, max_prefix)
    prefix_dim = ct.RangeDim(lower_bound=1, upper_bound=max_prefix, default=example_prefix)
    shapes = {"latent": (1, CHANNELS, h, w), "timesteps": (1,), "rope_cos": (1, 1, tokens, HEAD_DIM // 2),
              "rope_sin": (1, 1, tokens, HEAD_DIM // 2), f"hidden_{lo}": (1, tokens, HIDDEN),
              "mod": (1, 4 * HIDDEN), "temb": (1, HIDDEN)}
    if size == "any":
        # Core ML's GPU runs dynamic shapes, so one function serves every image size.
        side_dim = lambda: ct.RangeDim(lower_bound=1, upper_bound=max_size // 16, default=h)
        token_dim = ct.RangeDim(lower_bound=1, upper_bound=(max_size // 16) ** 2, default=tokens)
        shapes.update({"latent": (1, CHANNELS, side_dim(), side_dim()), "rope_cos": (1, 1, token_dim, HEAD_DIM // 2),
                       "rope_sin": (1, 1, token_dim, HEAD_DIM // 2), f"hidden_{lo}": (1, token_dim, HIDDEN)})
    for i in range(lo, hi):
        shapes[f"prefix_k_{i}"] = (1, HEADS, prefix_dim, HEAD_DIM)
        shapes[f"prefix_v_{i}"] = (1, prefix_dim, HEADS, HEAD_DIM)
    if with_prefix:
        # Separate ranges: the cached and the new prefix are never both real.
        new_dim = ct.RangeDim(lower_bound=1, upper_bound=max_prefix, default=example_prefix)
        shapes.update({"context": (1, ct.RangeDim(lower_bound=1, upper_bound=max_prefix, default=example_prefix), HIDDEN),
                       "ref_tokens": (1, ct.RangeDim(lower_bound=1, upper_bound=max_prefix, default=1), CHANNELS),
                       "prefix_index": (new_dim,), "prefix_mask": (1, 1, new_dim, new_dim),
                       "prefix_rope_cos": (1, 1, new_dim, HEAD_DIM // 2), "prefix_rope_sin": (1, 1, new_dim, HEAD_DIM // 2),
                       f"prefix_hidden_{lo}": (1, new_dim, HIDDEN),
                       "key_bias": (1, 1, 1, ct.RangeDim(lower_bound=2, upper_bound=2 * max_prefix, default=2 * example_prefix))})
    return shapes


def check_limits(size, max_size, max_prefix):
    """The reason the export limits are unusable, or None."""
    if max_size < 16 or max_size % 16:
        return "--max-size must be a positive multiple of 16"
    if max_prefix < 1:
        return "--max-prefix must be at least 1"
    if size != "any":
        try:
            width, height = (int(v) for v in size.lower().split("x"))
        except ValueError:
            return "--size must be WIDTHxHEIGHT or 'any'"
        if width <= 0 or height <= 0 or width % 16 or height % 16:
            return "--size must be a multiple of 16 in each dimension, or 'any'"
    return None


def export_chunk(args, np, torch):
    import coremltools as ct

    bounds = [0, *args.cuts, LAYERS]
    if not 1 <= args.chunk < len(bounds):
        raise SystemExit(f"--chunk must be between 1 and {len(bounds) - 1}")
    lo, hi = bounds[args.chunk - 1], bounds[args.chunk]
    final = args.output / f"chunk{args.chunk}.mlmodelc"
    if final.exists():
        raise SystemExit(f"{final} already exists")
    flexible = args.size == "any"
    print(f"Chunk {args.chunk}: layers {lo}-{hi - 1}, " +
          (f"any size up to {args.max_size}x{args.max_size}" if flexible else args.size) +
          ("" if args.no_prefix else ", computing the prefix"), flush=True)
    started = time.perf_counter()
    shared = (("img_in.", "time_text_embed.", "modulation.") if lo == 0 else ()) + \
             (("norm_out.", "proj_out.") if hi == LAYERS else ())
    if not args.no_prefix:
        shared += ("time_text_embed.", "modulation.") + (("txt_in.",) if lo == 0 else ())  # constant prefix modulation
    layers = tuple(f"transformer_blocks.{i}." for i in range(lo, hi))
    weights = load_weights(args.weights, lambda name: name.startswith(shared + layers), torch)

    with_prefix = not args.no_prefix
    shapes = input_shapes(ct, lo, hi, args.size, args.max_size, args.max_prefix, with_prefix)
    engine_f32 = {"latent", "timesteps", "rope_cos", "rope_sin"}
    if with_prefix:
        engine_f32 |= {"context", "ref_tokens", "prefix_rope_cos", "prefix_rope_sin"}
    args.output.mkdir(parents=True, exist_ok=True)
    package = args.output / f".chunk{args.chunk}.mlpackage"
    step = build_step(torch, weights, lo, hi, torch.float16, args.rescale, with_prefix)
    del weights
    gc.collect()
    keep_fp32 = (["timesteps"] + (["context"] if with_prefix else [])) if lo == 0 else []
    convert_function(args, np, torch, step, chunk_inputs(lo, hi, with_prefix), shapes, chunk_outputs(lo, hi, with_prefix),
                     engine_f32, keep_fp32, package, source_fingerprint(args.weights))
    del step
    gc.collect()
    print(f"converted in {time.perf_counter() - started:.0f}s", flush=True)
    ct.utils.compile_model(str(package), str(final))
    shutil.rmtree(package, ignore_errors=True)
    size = sum(f.stat().st_size for f in final.rglob("*") if f.is_file())
    print(f"Saved {final} ({size / 1e9:.2f} GB)", flush=True)

def verify(args, np):
    """Runs the exported chunks on a captured step and compares them with GGML's output: on GGML's cached prefix,
    and, for an export with the prefix inputs, computing the prefix as the first step of a run does."""
    import coremltools as ct

    fixture, reference, _, _, prefix = read_fixture(args.fixture, np)
    chunks = sorted(args.output.glob("chunk*.mlmodelc"), key=lambda p: int(p.stem[5:]))
    units = {"cpu_gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu_ne": ct.ComputeUnit.CPU_AND_NE,
             "all": ct.ComputeUnit.ALL}[args.compute_units]
    started = time.perf_counter()
    models = [ct.models.CompiledMLModel(str(chunk), compute_units=units) for chunk in chunks]
    print(f"loaded {len(models)} chunk(s) in {time.perf_counter() - started:.1f}s", flush=True)

    bounds = [0, *args.cuts, LAYERS]
    if len(chunks) != len(bounds) - 1:
        raise SystemExit(f"found {len(chunks)} chunks; --cuts implies {len(bounds) - 1}")
    with_prefix = "> context," in next(line for line in (chunks[0] / "model.mil").read_text().splitlines() if "func main" in line)
    prefix_fixture = read_prefix_fixture(args.fixture, np)
    if with_prefix and prefix_fixture is None:
        raise SystemExit("this export computes the prefix; capture again to record the prefix inputs")

    cached = dict(fixture)
    if with_prefix:
        cached.update(placeholder_prefix(np), key_bias=key_bias(prefix, 1, False, np))
    actual, _ = run_chunks(models, bounds, cached, with_prefix)
    times = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        run_chunks(models, bounds, cached, with_prefix)
        times.append(time.perf_counter() - started)
    comparison, failure = judge(actual, reference, args.max_nrmse, np)
    result = {"compute_units": args.compute_units, "median_seconds": float(np.median(times)), **comparison}
    print(json.dumps(result, indent=2), flush=True)
    if failure:
        raise SystemExit(failure)
    if not with_prefix:
        return

    report, failure = check_first_step(models, bounds, fixture, prefix_fixture, reference, prefix, args.max_nrmse, np)
    print(json.dumps(report, indent=2), flush=True)
    if failure:
        raise SystemExit(failure)


def check_first_step(models, bounds, fixture, prefix_fixture, reference, prefix, max_nrmse, np):
    """Runs the step that computes the prefix, then a cached step on the K/V it returned, as sampling does.

    Both outputs must match GGML's. GGML's own prefix comes from its quantized weights, so the K/V themselves are
    only reported; a cache that is wrong shows up in the cached step. Returns (report, failure or None)."""
    first = {**fixture, **prefix_fixture, **placeholder_cache(np), "key_bias": key_bias(1, prefix, True, np)}
    started = time.perf_counter()
    actual, new = run_chunks(models, bounds, first, True)
    seconds = time.perf_counter() - started
    report = {"computing_the_prefix": {"seconds": seconds}}
    comparison, failure = judge(actual, reference, max_nrmse, np)
    report["computing_the_prefix"].update(comparison)
    if failure:
        return report, failure
    cache = {}
    for name in fixture:
        if not name.startswith(("prefix_k_", "prefix_v_")):
            continue
        value = np.asarray(new["new_" + name[7:]])
        if value.shape != fixture[name].shape or not np.isfinite(value).all():
            return report, f"the returned {name} is {value.shape} or not finite; expected {fixture[name].shape}"
        cache[name] = value.astype(np.float16)
    worst = max((metrics(cache[name], fixture[name], np)["normalized_rmse"], name) for name in cache)
    report.update(worst_prefix_layer=worst[1], worst_prefix_nrmse=worst[0])
    cached = {**fixture, **cache, **placeholder_prefix(np), "key_bias": key_bias(prefix, 1, False, np)}
    actual, _ = run_chunks(models, bounds, cached, True)
    comparison, failure = judge(actual, reference, max_nrmse, np)
    report["cached_step_on_returned_prefix"] = comparison
    return report, failure and f"a cached step on the returned prefix fails: {failure}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("check", "chunk", "verify"))
    parser.add_argument("--weights", type=Path, required=True, help="Diffusers transformer/ folder")
    parser.add_argument("--fixture", type=Path, help="check: SDCPP_QWEN21_CAPTURE_DIR output")
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32", help="check: precision")
    parser.add_argument("--rescale", type=float, default=16.0,
                        help="divide the residual stream by this power of two (exact; keeps FP16 finite)")
    parser.add_argument("--output", type=Path, help="chunk: output folder")
    parser.add_argument("--chunk", type=int, help="chunk: which chunk to export (1-based)")
    parser.add_argument("--cuts", default="8,16,24", help="chunk: layer indices to cut before")
    parser.add_argument("--size", default="any",
                        help="chunk: 'any' for every size up to --max-size, or one fixed WIDTHxHEIGHT (multiples of 16)")
    parser.add_argument("--max-size", type=int, default=2048, help="chunk: largest width or height for --size any")
    parser.add_argument("--max-prefix", type=int, default=8192, help="chunk: largest prefix length accepted")
    parser.add_argument("--no-prefix", action="store_true",
                        help="chunk: take the prefix K/V only from GGML, which then loads the denoiser for each run's first step")
    parser.add_argument("--palette-bits", type=int, choices=(0, 6, 8), default=8, help="chunk: 0 keeps FP16 weights")
    parser.add_argument("--kmeans-workers", type=int, default=8)
    parser.add_argument("--compute-units", choices=("cpu_gpu", "cpu_ne", "all"), default="cpu_gpu", help="verify")
    parser.add_argument("--iterations", type=int, default=3, help="verify: timed runs after a warm-up")
    parser.add_argument("--max-nrmse", type=float, default=0.1, help="verify: largest normalized RMSE accepted")
    args = parser.parse_args()
    if args.rescale < 1 or not math.log2(args.rescale).is_integer():
        parser.error("--rescale must be a power of two")
    args.cuts = sorted(int(c) for c in args.cuts.split(","))
    if args.mode == "chunk" and (problem := check_limits(args.size, args.max_size, args.max_prefix)):
        parser.error(problem)

    import numpy as np
    import torch

    torch.set_grad_enabled(False)
    if args.mode == "check":
        if not args.fixture:
            parser.error("check requires --fixture")
        check(args, np, torch)
    elif args.mode == "verify":
        if not args.fixture or not args.output:
            parser.error("verify requires --fixture and --output (the chunk folder)")
        verify(args, np)
    else:
        if not args.output or not args.chunk:
            parser.error("chunk requires --output and --chunk")
        export_chunk(args, np, torch)


if __name__ == "__main__":
    main()
