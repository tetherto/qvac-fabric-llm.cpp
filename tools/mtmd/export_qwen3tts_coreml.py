#!/usr/bin/env python3
"""Export the Qwen3-TTS code predictor from the same GGUF used by libmtmd."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import sys

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
from gguf import GGUFReader, dequantize  # noqa: E402


CONTRACT_VERSION = "2"
ROPE_THETA = 1_000_000.0  # same as the Qwen3-TTS model loader
CAUSAL_MASK_VALUE = -10_000.0  # stays finite when converted to FP16


class PredictorWeights:
    def __init__(self, reader: GGUFReader):
        self.reader = reader
        self.tensors = {tensor.name: tensor for tensor in reader.tensors}

    def setting(self, name: str, default=None):
        field = self.reader.get_field("clip.gen.audio." + name)
        return field.contents() if field is not None else default

    def tensor(self, name: str) -> torch.Tensor:
        data = self.tensors["a.gen.code." + name]
        array = dequantize(data.data, data.tensor_type)
        return torch.from_numpy(np.array(array, dtype=np.float32, copy=True))


def rms_norm(x, weight, eps):
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * weight


class PredictorLayer(torch.nn.Module):
    ln1: torch.Tensor
    ln2: torch.Tensor
    attn_q: torch.Tensor
    attn_k: torch.Tensor
    attn_v: torch.Tensor
    attn_out: torch.Tensor
    attn_q_norm: torch.Tensor
    attn_k_norm: torch.Tensor
    ffn_gate: torch.Tensor
    ffn_up: torch.Tensor
    ffn_down: torch.Tensor
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(self, weights, index, positions, n_heads, n_kv_heads, eps):
        super().__init__()
        for name in (
            "ln1", "ln2", "attn_q", "attn_k", "attn_v", "attn_out",
            "attn_q_norm", "attn_k_norm", "ffn_gate", "ffn_up", "ffn_down",
        ):
            self.register_buffer(name, weights.tensor(f"blk.{index}.{name}.weight"))

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = self.attn_q_norm.numel()
        self.positions = positions
        self.eps = eps

        half = self.head_dim // 2
        frequency = ROPE_THETA ** (-torch.arange(half, dtype=torch.float32) / half)
        angles = torch.arange(positions, dtype=torch.float32).unsqueeze(-1) * frequency
        self.register_buffer("rope_cos", angles.cos()[None, :, None, :])
        self.register_buffer("rope_sin", angles.sin()[None, :, None, :])

    def rope(self, x):
        half = self.head_dim // 2
        first, second = x[..., :half], x[..., half:]
        return torch.cat((first * self.rope_cos - second * self.rope_sin,
                          first * self.rope_sin + second * self.rope_cos), dim=-1)

    def attention(self, x, mask):
        q = F.linear(x, self.attn_q).reshape(1, self.positions, self.n_heads, self.head_dim)
        k = F.linear(x, self.attn_k).reshape(1, self.positions, self.n_kv_heads, self.head_dim)
        v = F.linear(x, self.attn_v).reshape(1, self.positions, self.n_kv_heads, self.head_dim)

        q = self.rope(rms_norm(q, self.attn_q_norm, self.eps)).transpose(1, 2)
        k = self.rope(rms_norm(k, self.attn_k_norm, self.eps)).transpose(1, 2)
        v = v.transpose(1, 2)
        heads_per_kv = self.n_heads // self.n_kv_heads
        q = q.reshape(self.n_kv_heads, heads_per_kv * self.positions, self.head_dim)
        k = k.reshape(self.n_kv_heads, self.positions, self.head_dim)
        v = v.reshape(self.n_kv_heads, self.positions, self.head_dim)
        attention = torch.matmul(q * (1.0 / math.sqrt(self.head_dim)), k.transpose(-1, -2))
        attention = attention.reshape(1, self.n_heads, self.positions, self.positions)
        probabilities = torch.softmax(attention + mask, dim=-1)
        probabilities = probabilities.reshape(self.n_kv_heads, heads_per_kv * self.positions, self.positions)
        values = torch.matmul(probabilities, v).reshape(1, self.n_heads, self.positions, self.head_dim)
        values = values.transpose(1, 2).reshape(1, self.positions, self.n_heads * self.head_dim)
        return F.linear(values, self.attn_out)

    def forward(self, x, mask):
        x = x + self.attention(rms_norm(x, self.ln1, self.eps), mask)
        hidden = rms_norm(x, self.ln2, self.eps)
        hidden = F.silu(F.linear(hidden, self.ffn_gate)) * F.linear(hidden, self.ffn_up)
        return x + F.linear(hidden, self.ffn_down)


class CodePredictor(torch.nn.Module):
    norm: torch.Tensor
    heads: torch.Tensor
    projection: torch.Tensor | None
    projection_bias: torch.Tensor | None
    mask: torch.Tensor

    def __init__(self, weights):
        super().__init__()
        self.input_dim = weights.setting("projection_dim")
        self.eps = weights.setting("attention.layer_norm_epsilon")
        self.register_buffer("norm", weights.tensor("output_norm.weight"))
        self.register_buffer("heads", weights.tensor("head.weight"))
        self.positions = self.heads.shape[0] + 1
        self.layers = torch.nn.ModuleList(
            PredictorLayer(weights, i, self.positions, weights.setting("attention.head_count"),
                           weights.setting("attention.head_count_kv", weights.setting("attention.head_count")), self.eps)
            for i in range(weights.setting("block_count"))
        )
        self.register_buffer("projection", weights.tensor("proj_in.weight")
                             if "a.gen.code.proj_in.weight" in weights.tensors else None)
        self.register_buffer("projection_bias", weights.tensor("proj_in.bias")
                             if "a.gen.code.proj_in.bias" in weights.tensors else None)
        self.register_buffer("mask", torch.triu(torch.full((self.positions, self.positions), CAUSAL_MASK_VALUE), 1))

    def encode_prefix(self, prefix):
        x = F.linear(prefix, self.projection, self.projection_bias) if self.projection is not None else prefix
        for layer in self.layers:
            x = layer(x, self.mask)
        return x

    def forward(self, prefix, head_index):
        x = self.encode_prefix(prefix)
        hidden = rms_norm(torch.index_select(x, 1, head_index + 1), self.norm, self.eps)
        head = torch.index_select(self.heads, 0, head_index)
        return torch.matmul(hidden, head.transpose(-1, -2))


def projector_sha256(mmproj: Path) -> str:
    digest = hashlib.sha256()
    with mmproj.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_model(mmproj: Path, output: Path):
    weights = PredictorWeights(GGUFReader(mmproj))
    if weights.setting("projector_type") != "qwen3tts_gen":
        raise ValueError("The GGUF must contain a Qwen3-TTS audio generation projector")

    model = CodePredictor(weights).eval()
    prefix = torch.zeros((1, model.positions, model.input_dim))
    head_index = torch.zeros((1,), dtype=torch.int32)
    with torch.inference_mode():
        traced = torch.jit.trace(model, (prefix, head_index))
    converted = ct.convert(
        traced,
        inputs=[ct.TensorType(name="prefix", shape=prefix.shape, dtype=np.float32),
                ct.TensorType(name="head_index", shape=head_index.shape, dtype=np.int32)],
        outputs=[ct.TensorType(name="logits", dtype=np.float32)],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    converted.user_defined_metadata["qwen3tts_code_predictor_contract"] = CONTRACT_VERSION
    converted.user_defined_metadata["qwen3tts_mmproj_sha256"] = projector_sha256(mmproj)
    converted.save(str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mmproj", type=Path)
    parser.add_argument("output", type=Path, help="Output .mlpackage directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    export_model(args.mmproj, args.output)


if __name__ == "__main__":
    main()
