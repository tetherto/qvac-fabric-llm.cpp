#!/usr/bin/env python3
"""Create a frame/logit parity fixture from the release's FP32 weights."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F


WIDTH = 1024
HEADS = 8
LAYERS = 4
LOOKBACK = 9
FRAMES = 48
SEED = 701


def reference_logits(weights, frames):
    def weight(name):
        return weights["audio_yield_head." + name]

    def norm(x, name):
        return F.layer_norm(x, (x.shape[-1],), weight(name + ".weight"), weight(name + ".bias"))

    def linear(x, name):
        return F.linear(x, weight(name + ".weight"), weight(name + ".bias"))

    x = linear(norm(frames, "audio_proj.0"), "audio_proj.1")
    pos = torch.arange(len(x))
    distance = pos[:, None] - pos[None, :]
    for layer in range(LAYERS):
        name = f"layers.{layer}"
        qkv = linear(norm(x, name + ".norm1"), name + ".qkv")
        q, k, v = qkv.reshape(len(x), 3, HEADS, WIDTH // HEADS).permute(1, 2, 0, 3)
        bias = weight(name + ".relative_bias")[:, distance.clamp(0, LOOKBACK)]
        mask = bias.masked_fill((distance < 0) | (distance > LOOKBACK), float("-inf"))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + linear(attended.transpose(0, 1).reshape(len(x), WIDTH), name + ".out_proj")
        x = x + linear(F.gelu(linear(norm(x, name + ".norm2"), name + ".linear1")), name + ".linear2")
    null = weight("null_hidden")
    hidden = linear(norm(null, "thinker_proj.0"), "thinker_proj.1").expand(len(x), -1)
    features = torch.cat((hidden, x), -1)
    logits = linear(F.gelu(linear(norm(features, "readout.0"), "readout.1")), "readout.3")
    return logits + F.linear(null, weights["control_head.weight"], weights["control_head.bias"])[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heads", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(SEED)
    features = torch.randn((FRAMES, WIDTH), generator=rng) * 0.5
    logits = reference_logits(load_file(args.heads), features)
    torch.cat((features, logits), 1).numpy().astype("<f4").tofile(args.output)


if __name__ == "__main__":
    main()
