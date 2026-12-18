#!/usr/bin/env python3
"""Prepare the validated v0.7 Q4_K/Q8_0 base for the unmerged four-step LoRA.

Requires numpy and gguf (available from this repository's gguf-py directory).
The original BF16 weights are required: decoding Q4_K cannot restore weights.
Only the pinned v0.7 inputs are accepted; the adapter is not merged or modified.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile

import numpy as np

local_gguf = Path(__file__).resolve().parents[3] / "gguf-py"
if local_gguf.is_dir():
    sys.path.insert(0, str(local_gguf))
import gguf


BASE_SHA256 = "40fe7304c2f64bc6bf9512d2fb63409b9fc9c781e0d163fcc3f2f7b0c0f5ab4f"
BF16_GGUF_SHA256 = "c04bd7114201b1e69aa49f95146d63af2b3e4f6049c552cd6fecf101cb94ab69"
Q4_SHA256 = "4eb8749c2e434cb8a4d067a34241509107bf732ab4cba6b7eb173d38a0befb6b"
QKV_NAME = re.compile(r"denoiser\.(prefix|middle|suffix)_layers\.\d+\.attn\.qkv\.weight\Z")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(base, q4_model, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    base_digest = sha256(base)
    if base_digest not in (BASE_SHA256, BF16_GGUF_SHA256) or sha256(q4_model) != Q4_SHA256:
        raise ValueError("Inputs must match the pinned DFlow v0.7 BF16 and Q4_K files")
    bf16_tensors = None
    if base_digest == BF16_GGUF_SHA256:
        bf16_reader = gguf.GGUFReader(base)
        bf16_tensors = {t.name: t for t in bf16_reader.tensors}
        names = set(bf16_tensors)
    else:
        with base.open("rb") as stream:
            header_bytes = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(header_bytes))
        header.pop("__metadata__", None)
        names = set(header)
    reader = gguf.GGUFReader(q4_model)
    if {t.name for t in reader.tensors} != names:
        raise ValueError("Base and Q4_K tensor inventories differ")
    selected = {t.name for t in reader.tensors if QKV_NAME.fullmatch(t.name)}
    if len(selected) != 30:
        raise ValueError("Expected 30 attention Q/K/V matrices")

    def tensor_data(tensor):
        if tensor.name not in selected:
            return tensor.data, tensor.tensor_type
        if tensor.tensor_type != gguf.GGMLQuantizationType.Q4_K:
            raise ValueError(f"Unexpected source type: {tensor.name}")
        if bf16_tensors is not None:
            original = bf16_tensors[tensor.name]
            if original.tensor_type != gguf.GGMLQuantizationType.BF16:
                raise ValueError(f"Expected BF16 source: {tensor.name}")
            values = gguf.dequantize(original.data, original.tensor_type)
        else:
            spec = header[tensor.name]
            if spec["dtype"] != "BF16":
                raise ValueError(f"Expected BF16 source: {tensor.name}")
            words = np.memmap(base, mode="r", dtype="<u2",
                              offset=8 + header_bytes + spec["data_offsets"][0], shape=tuple(spec["shape"]))
            values = (words.astype(np.uint32) << 16).view(np.float32)
        kind = gguf.GGMLQuantizationType.Q8_0
        return gguf.quantize(values, kind), kind

    required = q4_model.stat().st_size + 30 * 6912 * 2304 // 2 + 16 * 1024 * 1024
    if shutil.disk_usage(output.parent).free < required:
        raise OSError("Insufficient space for the mixed-precision GGUF")
    descriptor, temporary_name = tempfile.mkstemp(prefix=output.name + ".", suffix=".tmp", dir=output.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    writer = None
    try:
        writer = gguf.GGUFWriter(temporary, "dflow")
        writer.add_name("DFlow v0.7 Q4_K with Q8_0 attention QKV")
        writer.add_string("dflow.quantization_recipe", "q4_k_q8_0_qkv_v1")
        writer.add_string("dflow.source.bf16.sha256", BASE_SHA256)
        writer.add_string("dflow.source.q4_k.sha256", Q4_SHA256)
        for tensor in reader.tensors:
            data, kind = tensor_data(tensor)
            writer.add_tensor_info(tensor.name, data.shape, data.dtype, data.nbytes, raw_dtype=kind)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for tensor in reader.tensors:
            data, _ = tensor_data(tensor)
            writer.write_tensor_data(data)
        writer.close()
        writer = None

        result = gguf.GGUFReader(temporary)
        if len(result.tensors) != len(reader.tensors):
            raise ValueError("Output tensor count differs")
        for original, stored in zip(reader.tensors, result.tensors):
            data, kind = tensor_data(original)
            if (stored.name != original.name or stored.tensor_type != kind or
                    not np.array_equal(stored.shape, original.shape) or
                    not np.array_equal(stored.data, data)):
                raise ValueError(f"Output verification failed: {original.name}")
        del result
        # Publish only a verified file, without replacing an existing destination.
        os.link(temporary, output)
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
    print(f"Saved {output}: {output.stat().st_size} bytes, 90 Q4_K and 30 Q8_0 projections")
    print(f"SHA256 {sha256(output)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Original v0.7 safetensors or pinned lossless BF16 GGUF")
    parser.add_argument("--q4-model", type=Path, required=True, help="Original v0.7 Q4_K GGUF")
    parser.add_argument("--output", type=Path, required=True, help="New mixed-precision GGUF; must not exist")
    args = parser.parse_args()
    prepare(args.base, args.q4_model, args.output)


if __name__ == "__main__":
    main()
