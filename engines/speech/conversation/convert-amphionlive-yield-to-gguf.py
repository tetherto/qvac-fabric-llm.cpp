#!/usr/bin/env python3
"""Export AmphionLive 1.7B's learned-null yield path to GGUF."""

import argparse
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import safe_open


ARCHITECTURE = "amphionlive-yield"
SOURCE = "https://huggingface.co/AmphionLive/AmphionLive-1.0-1.7B"
REVISION = "12944596d746d842ad263c8604055da16349c7a7"
YIELD_CONFIG = {
    "audio_dim": 1024, "dim": 1024, "ffn_mult": 4, "null_hidden": True,
    "num_heads": 8, "num_layers": 4, "window_frames": 37,
}
THINKER_WIDTH = 2048
YIELD_SLOT = 0


def load_tensors(path):
    with safe_open(path, framework="np") as checkpoint:
        if json.loads(checkpoint.metadata()["yield_audio_config"]) != YIELD_CONFIG:
            raise ValueError("Unsupported AmphionLive yield head configuration")
        hidden = checkpoint.get_tensor("audio_yield_head.null_hidden")
        if hidden.shape != (THINKER_WIDTH,):
            raise ValueError("Expected the AmphionLive 1.7B Thinker width")
        control = checkpoint.get_tensor("control_head.weight")[YIELD_SLOT]
        control_bias = checkpoint.get_tensor("control_head.bias")[YIELD_SLOT]
        result = {"control_offset": np.array([control @ hidden + control_bias], dtype=np.float32)}
        for key in checkpoint.keys():
            if key.startswith("audio_yield_head."):
                tensor = checkpoint.get_tensor(key)
                relative_bias = key.endswith(".relative_bias")
                dtype = np.float16 if tensor.ndim == 2 and not relative_bias else np.float32
                result[key.removeprefix("audio_yield_head.")] = tensor.astype(dtype)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heads", type=Path, help="Released heads.safetensors")
    parser.add_argument("output", type=Path, help="Output GGUF path")
    args = parser.parse_args()
    tensors = load_tensors(args.heads)
    writer = gguf.GGUFWriter(args.output, ARCHITECTURE)
    writer.add_name("AmphionLive 1.0 1.7B Yield Head")
    writer.add_license("Apache-2.0")
    writer.add_source_url(f"{SOURCE}/tree/{REVISION}")
    for key, tensor in tensors.items():
        writer.add_tensor(key, tensor)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
