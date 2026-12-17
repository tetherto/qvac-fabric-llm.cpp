#!/usr/bin/env python3
"""Build a weight-free int8 Core ML template for the FFN sidecar.

The runtime (src/llama-coreml-ffn-export.h) writes weights/weight.bin for each layer from the GGUF at load time, so
users do not run a conversion. The program is a SwiGLU block in the 1x1 conv layout with tanh SiLU and channel chunks,
with per-channel symmetric int8 weights, as linear_quantize_weights makes them. layout.txt lists every weight blob of
the program in file order: offset of its metadata, MILBlob data type, role, kind, chunk and shape.

The bundled templates were made with coremltools 9.0 and numpy 2.0.2:
    make_template.py int8-c4608 --channels 4608
    make_template.py int8-c6144 --channels 6144

The Qwen3.5-0.8B, 2B, 4B and 9B templates add a 64-row function, "small", next to the 512-row "main"; both share
one copy of the weights, so layout.txt is the same as for a single function. They use coremltools 9.0 and
numpy 1.26.4:
    make_template.py int8-h1024-c2560 --hidden 1024 --channels 2560 --chunk 2048 --small-tokens 64
    make_template.py int8-h2048-c4096 --hidden 2048 --channels 4096 --chunk 2048 --small-tokens 64
    make_template.py int8-h2048-c3072 --hidden 2048 --channels 3072 --chunk 2048 --small-tokens 64
    make_template.py int8-h2048-c2048 --hidden 2048 --channels 2048 --chunk 2048 --small-tokens 64
    make_template.py int8-h2560-c6656 --hidden 2560 --channels 6656 --chunk 2048 --small-tokens 64
    make_template.py int8-h2560-c6144 --hidden 2560 --channels 6144 --chunk 2048 --small-tokens 64
    make_template.py int8-h4096-c8192 --hidden 4096 --channels 8192 --chunk 2048 --small-tokens 64

The Qwen3.5 vision encoder templates (tools/mtmd, up projection with bias, tanh GELU, down projection) keep FP16
weights: int8 weights move the image embeddings too far. h768 serves 0.8B, h1024 2B and 4B, h1152 9B. Same versions:
    make_template.py gelu-f16-h768-c2304 --act gelu --weights f16 --hidden 768 --channels 2304 --chunk 2048
    make_template.py gelu-f16-h1024-c3072 --act gelu --weights f16 --hidden 1024 --channels 3072 --chunk 2048
    make_template.py gelu-f16-h1152-c3072 --act gelu --weights f16 --hidden 1152 --channels 3072 --chunk 2048

The Cohere Transcribe 2.0 audio encoder uses biased SwiGLU with FP16 weights:
    make_template.py swiglu-f16-h1280-c2048-r256 --act swiglu-bias --weights f16 --hidden 1280 --channels 2048 --tokens 256 --chunk 1024
"""

import argparse
import logging
from pathlib import Path
import shutil
import struct

import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

logger = logging.getLogger("make_template")


def build(path, tokens, chunk, weights, act, int8=True):
    channels, hidden = weights["up"].shape

    @mb.program(input_specs=[mb.TensorSpec(shape=(tokens, hidden))], opset_version=ct.target.macOS15)
    def program(x):
        x = mb.expand_dims(x=mb.transpose(x=x, perm=[1, 0]), axes=[0, 2])
        result = None
        # Split intermediate channels for ANE compilation.
        for start in range(0, channels, chunk):
            end = min(start + chunk, channels)
            if act == "gelu":
                up = mb.conv(x=x, weight=weights["up"][start:end, :, None, None], bias=weights["upb"][start:end])
                # tanh GELU as x * e / (1 + e), e = exp(2z): 1 + tanh(z) cancels in FP16 for negative inputs
                cube = mb.mul(x=mb.mul(x=mb.mul(x=up, y=up), y=up), y=0.044715)
                z2 = mb.clip(x=mb.mul(x=mb.add(x=up, y=cube), y=float(2 * np.sqrt(2 / np.pi))), alpha=-30.0, beta=10.0)
                e = mb.exp(x=z2)
                activated = mb.mul(x=up, y=mb.real_div(x=e, y=mb.add(x=e, y=1.0)))
            elif act == "swiglu-bias":
                up = mb.conv(x=x, weight=weights["up"][start:end, :, None, None], bias=weights["upb"][start:end])
                gate = mb.conv(x=x, weight=weights["gate"][start:end, :, None, None], bias=weights["gateb"][start:end])
                activated = mb.mul(x=mb.mul(x=gate, y=mb.sigmoid(x=gate)), y=up)
            else:
                up = mb.conv(x=x, weight=weights["up"][start:end, :, None, None])
                gate = mb.conv(x=x, weight=weights["gate"][start:end, :, None, None])
                half = mb.mul(x=gate, y=0.5)
                activated = mb.mul(x=mb.mul(x=half, y=mb.add(x=mb.tanh(x=half), y=1.0)), y=up)
            part = mb.conv(x=activated, weight=weights["down"][:, start:end, None, None].copy())
            result = part if result is None else mb.add(x=result, y=part)
        return mb.transpose(x=mb.squeeze(x=result, axes=[0, 2]), perm=[1, 0], name="y")

    model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                       compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    if int8:
        config = ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=4096)
        model = ct.optimize.coreml.linear_quantize_weights(model, ct.optimize.coreml.OptimizationConfig(global_config=config))
    model.save(str(path))
    return model


def build_multifunction(path, tokens, small_tokens, chunk, weights, act, int8=True):
    # "main" takes `tokens` rows, "small" `small_tokens`; save_multifunction stores their identical weights once
    parts = path.parent / "parts"
    build(parts / "main.mlpackage", tokens, chunk, weights, act, int8)
    build(parts / "small.mlpackage", small_tokens, chunk, weights, act, int8)
    desc = ct.utils.MultiFunctionDescriptor()
    desc.add_function(str(parts / "main.mlpackage"), src_function_name="main", target_function_name="main")
    desc.add_function(str(parts / "small.mlpackage"), src_function_name="main", target_function_name="small")
    desc.default_function_name = "main"
    ct.utils.save_multifunction(desc, str(path))


def quantize(w):
    # coremltools linear_symmetric per channel (axis 0), computed in FP16 like quantize_weight_by_dtype
    w = w.astype(np.float16)
    amax = np.abs(w.astype(np.float32)).max(axis=1, keepdims=True)
    scale = (amax * 2 / 254).astype(np.float16)
    q = np.rint((w.astype(np.float32) / scale.astype(np.float32)).astype(np.float16).astype(np.float32))
    return np.clip(q, -127, 127).astype(np.int8), scale.reshape(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--channels", type=int, required=True)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--small-tokens", type=int, default=0, help="also add a function \"small\" with this many rows")
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--act", choices=("swiglu", "gelu", "swiglu-bias"), default="swiglu")
    parser.add_argument("--weights", choices=("int8", "f16"), default="int8")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.output.exists():
        parser.error("output already exists")
    if args.act == "swiglu-bias" and args.weights != "f16":
        parser.error("--act swiglu-bias needs --weights f16")
    if args.act == "swiglu" and args.weights == "f16":
        parser.error("--weights f16 needs --act gelu or --act swiglu-bias")
    C, H = args.channels, args.hidden
    shapes: list[tuple[str, tuple[int, ...]]]
    rng = np.random.default_rng(11259)
    if args.act == "gelu":
        shapes = [("up", (C, H)), ("upb", (C,)), ("down", (H, C))]
    else:
        shapes = [("gate", (C, H)), ("up", (C, H)), ("down", (H, C))]
    if args.act == "swiglu-bias":
        shapes.extend([("upb", (C,)), ("gateb", (C,))])
    weights = {k: (rng.standard_normal(s) * 0.02).astype(np.float16) for k, s in shapes}
    work = args.output.with_name(args.output.name + ".build")
    shutil.rmtree(work, ignore_errors=True)
    package = work / "ffn.mlpackage"
    if args.small_tokens:
        build_multifunction(package, args.tokens, args.small_tokens, args.chunk, weights, args.act, args.weights == "int8")
    else:
        build(package, args.tokens, args.chunk, weights, args.act, args.weights == "int8")

    # identify every blob by its contents: int8 data and FP16 scales of a weight chunk, or the zero conv bias
    blob = (package / "Data/com.apple.CoreML/weights/weight.bin").read_bytes()
    count, version = struct.unpack_from("<II", blob, 0)
    if version != 2:
        raise ValueError(f"unexpected MILBlob version {version}")
    candidates = []
    for start in range(0, C, args.chunk):
        end = min(start + args.chunk, C)
        roles = [("up", weights["up"][start:end]), ("down", weights["down"][:, start:end])]
        if "gate" in weights:
            gate = weights["gate"][start:end]
            roles.append(("gate", gate * np.float16(0.5) if args.act == "swiglu" else gate))
        for bias in ("upb", "gateb"):
            if bias in weights:
                candidates.append((bias, "data", start, end, weights[bias][start:end]))
        for role, w in roles:
            if args.weights == "f16":
                candidates.append((role, "data", start, end, np.ascontiguousarray(w)))
                continue
            q, s = quantize(w)
            candidates.append((role, "data", start, end, q))
            candidates.append((role, "scale", start, end, s))
    lines = []
    offset = 64
    for _ in range(count):
        sentinel, dtype, size, data = struct.unpack_from("<IIQQ", blob, offset)
        if sentinel != 0xDEADBEEF:
            raise ValueError(f"bad blob metadata at {offset}")
        raw = blob[data:data + size]
        match = [c for c in candidates if c[4].tobytes() == raw]
        if match:
            role, kind, start, end, arr = match[0]
            rows, cols = (arr.shape[0], arr.shape[1]) if arr.ndim == 2 else (arr.shape[0], 1)
        elif dtype == 1 and not any(raw):
            role, kind, start, end, rows, cols = "bias", "zero", 0, 0, size // 2, 1
        else:
            raise ValueError(f"unidentified blob at {offset} (dtype {dtype}, {size} bytes)")
        lines.append(f"{offset} {dtype} {size} {role} {kind} {start} {end} {rows} {cols}")
        offset = data + size
        offset += (-offset) % 64
    if offset != len(blob):
        raise ValueError("weight.bin has trailing data")
    weight_keys = [tuple(line.split()[3:7]) for line in lines if line.split()[4] != "zero"]
    if len(weight_keys) != len(set(weight_keys)):
        raise ValueError("a weight blob is stored more than once")

    args.output.mkdir(parents=True)
    shutil.copy(package / "Manifest.json", args.output / "Manifest.json")
    shutil.copy(package / "Data/com.apple.CoreML/model.mlmodel", args.output / "model.mlmodel")
    (args.output / "layout.txt").write_text("\n".join(lines) + "\n")
    shutil.rmtree(work)
    logger.info(f"template {args.output}: {count} blobs, weight.bin {len(blob)} bytes")


if __name__ == "__main__":
    main()
