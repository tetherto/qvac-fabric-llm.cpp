#!/usr/bin/env python3
"""Export the offline FastConformer encoder from a parakeet GGUF to a Core ML
package laid out for the Apple Neural Engine.

The exported graph:

  - uses a channel-first [1, C, 1, T] layout, with every linear projection
    as a 1x1 conv;
  - has a fixed window length (--window-mel-frames); the engine's long-form
    plan tiles longer audio across overlapping windows, and the engine's
    independent-segment path cuts audio into windows of at most this length;
  - takes runtime masks: `mel_mask` zeroes padded mel frames and, through
    its even-index slices, the padded frames at every subsampling
    resolution (the valid length after a stride-2 conv is exactly the
    number of even indices below the previous one), `pad_mask` zeroes
    invalid encoder frames and `key_bias` masks invalid attention keys, so
    a partially filled window uses the same graph and padding never reaches
    a valid frame through a convolution kernel;
  - stores palettized weights (6-bit by default; --nbits 0 for fp16);
  - with --clean-mode, from a TranscribePsy2 GGUF that embeds the Clean Mode
    adapter, becomes a dual-mode package (coreml_clean_mode.py): the default
    function `main` is the verbatim graph and the function `clean` adds the
    adapter's low-rank term next to each adapted projection, kept fp16. Both
    share the verbatim weights, so the package grows by the adapter alone.

The output approximates the ggml encoder but is not bit-identical (fp16
throughout, palettized weights, different accumulation order).

I/O contract (see src/coreml/parakeet-encoder.h):

    mel          fp16 [1, n_mels, 1, window_mel_frames]
    mel_mask     fp16 [1, 1, 1, window_mel_frames]  1.0 valid, 0.0 pad
    pad_mask     fp16 [1, 1, 1, enc_frames]     1.0 valid, 0.0 pad
    key_bias     fp16 [1, enc_frames, 1, 1]     0.0 valid, -1e4 pad
    encoder_out  fp16 [1, d_model, 1, enc_frames]

The engine fills `mel_mask` when the export declares it; exports without it
(the published TranscribePsy model) still load and mask after subsampling only.

Example:

  python parakeet/scripts/export-encoder-coreml-ane.py \
      --gguf parakeet/models/transcribepsy-250m-eu-sub.gguf \
      --out  parakeet/models/transcribepsy-250m-eu-sub-encoder.mlpackage \
      --compile-dir parakeet/models

Needs the pinned scripts/requirements-coreml.txt environment and macOS for
--compile-dir. Unlike export-encoder-coreml.py, this layout is specific to
the Neural Engine: fully ANE-resident under CPU_AND_NE on the published
TranscribePsy export, where the generic single-input export keeps a few
operations on the GPU.
"""

import argparse
import gc
import importlib.util
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import coremltools as ct

# 15 s at hop 160, matching the subsampling stack's 8x decimation to 188 frames.
DEFAULT_WINDOW_MEL_FRAMES = 1500
EU_VARIANT = "transcribepsy-250m-eu"
EU_GATE_WINDOW_MEL_FRAMES = 2001


def validate_eu_route(meta, route):
    full_eu = meta.get("parakeet.model_variant") == EU_VARIANT
    if full_eu != (route is not None):
        raise ValueError("Full TranscribePsy EU requires --eu-route en, other, or gate; "
                         "--eu-route cannot be used with another model")
    if route is not None and route not in ("en", "other", "gate"):
        raise ValueError("Invalid TranscribePsy EU route")
    return route

# Additive mask for invalid attention keys. fp16 -inf would poison the softmax
# denominator for an all-pad row; -1e4 saturates the softmax just as hard while
# staying representable.
KEY_BIAS_PAD = -1.0e4

# Palettization group size along the output-channel axis, in channels per LUT.
PALETTIZE_GROUP_SIZE = 16


def load_script(scripts_dir, filename, module_name):
    spec = importlib.util.spec_from_file_location(module_name, str(Path(scripts_dir) / filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_reference_encoder(scripts_dir):
    return load_script(scripts_dir, "ref-encoder-from-gguf.py", "parakeet_ref_encoder")


CLEAN_MODE = load_script(Path(__file__).resolve().parent, "coreml_clean_mode.py",
                         "parakeet_coreml_clean_mode")

MACARON_SCALE = 0.5
BYTES_PER_MIB = 2 ** 20
CLEAN_SITE_CONVS = {
    "ff1.linear1": ("ff1_l1", 1.0),
    "ff1.linear2": ("ff1_l2", MACARON_SCALE),
    "attn.q": ("attn_q", 1.0),
    "attn.k": ("attn_k", 1.0),
    "attn.v": ("attn_v", 1.0),
    "attn.out": ("attn_out", 1.0),
    "conv.pw1": ("conv_pw1", 1.0),
    "conv.pw2": ("conv_pw2", 1.0),
    "ff2.linear1": ("ff2_l1", 1.0),
    "ff2.linear2": ("ff2_l2", MACARON_SCALE),
}
CLEAN_DOWN_TAG = "_clean_down"
CLEAN_UP_TAG = "_clean_up"


def conv_out_len(length, k=3, s=2, p=1):
    return (length + 2 * p - k) // s + 1


def encoder_frames_for_mel(n_mel_frames, causal):
    def nxt(length):
        return (length // 2 + 1) if causal else conv_out_len(length)

    return nxt(nxt(nxt(n_mel_frames)))


def channel_norm(x, gamma, beta, eps):
    # LayerNorm over the channel axis of [1, C, 1, T], written as the explicit
    # mean/centre/rsqrt sequence coremltools' layernorm fusion pass recognises,
    # which lowers to `layer_norm(axes=[1])` plus a `batch_norm` carrying the
    # affine.
    mean = x.mean(dim=1, keepdim=True)
    centered = x - mean
    var = (centered * centered).mean(dim=1, keepdim=True)
    return centered * torch.rsqrt(var + eps) * gamma + beta


class AneEncoder(torch.nn.Module):
    """FastConformer encoder over a fixed window, in [1, C, 1, T] throughout."""

    def __init__(self, ref, weights, meta, window_mel_frames, eps=1e-5, eu_route=None,
                 clean_mode=False):
        super().__init__()
        self.eu_route = validate_eu_route(meta, eu_route)
        self.clean_mode = bool(clean_mode)
        if self.clean_mode:
            CLEAN_MODE.require_adapter(weights)
        self.ref = ref
        self.d_model = int(meta["parakeet.encoder.d_model"])
        self.n_layers = int(meta["parakeet.encoder.n_layers"])
        if eu_route == "gate":
            self.n_layers = int(meta["parakeet.eu.gate_layer"]) + 1
        self.adapter_layers = (list(meta["parakeet.eu.adapter_layers"])
                               if eu_route == "other" else [])
        self.n_heads = int(meta["parakeet.encoder.n_heads"])
        self.head_dim = self.d_model // self.n_heads
        self.eps = float(eps)
        self.conv_layer_norm = (
            str(meta.get("parakeet.encoder.conv_norm_type", "batch_norm")) == "layer_norm"
        )
        self.window_mel_frames = int(window_mel_frames)
        self.n_mels = int(weights["preproc.mel_filterbank"].shape[0])
        causal = bool(meta.get("parakeet.encoder.causal_downsampling", False))
        self.enc_frames = encoder_frames_for_mel(self.window_mel_frames, causal)
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)

        self._register_subsampling(weights, meta)
        for i in range(self.n_layers):
            self._register_block(weights, i)
        for index, layer in enumerate(self.adapter_layers):
            prefix = f"eu.adapter.{index}"
            for projection in ("down", "up"):
                self._conv1x1(f"eu{layer}_{projection}", weights[f"{prefix}.{projection}.weight"],
                              weights[f"{prefix}.{projection}.bias"])

    # -- weight staging ----------------------------------------------------
    # Everything is staged as a buffer in its final runtime shape so the traced
    # graph contains no reshape/transpose of a weight, only of activations.

    def _buf(self, name, tensor):
        self.register_buffer(name, tensor.contiguous().float())

    def _optional_buf(self, name, tensor):
        if tensor is None:
            self.register_buffer(name, None)
        else:
            self._buf(name, tensor)

    def _conv1x1(self, name, weight, bias=None, scale=1.0):
        # F.linear weight is [out, in]; a 1x1 conv wants [out, in, 1, 1].
        out_f, in_f = weight.shape
        self._buf(f"{name}_w", (weight * scale).reshape(out_f, in_f, 1, 1))
        self._optional_buf(f"{name}_b", None if bias is None else bias * scale)

    def _norm(self, name, weights, prefix):
        # Channel-axis affine operands are [1, C, 1, 1] so they broadcast
        # against [1, C, 1, T] without a reshape at runtime.
        self._buf(f"{name}_g", weights[f"{prefix}.weight"].view(1, -1, 1, 1))
        self._buf(f"{name}_b", weights[f"{prefix}.bias"].view(1, -1, 1, 1))

    def _register_subsampling(self, weights, meta):
        for key in ("conv0", "conv1_dw", "conv1_pw", "conv2_dw", "conv2_pw"):
            self._buf(f"sub_{key}_w", weights[f"encoder.subsampling.{key}.weight"])
            self._buf(f"sub_{key}_b", weights[f"encoder.subsampling.{key}.bias"])
        # xscaling folds into the pre-encode output projection: it is a scalar
        # multiply on this projection's output and nothing reads the unscaled
        # value.
        xscale = (
            math.sqrt(self.d_model)
            if bool(meta.get("parakeet.encoder.xscaling", True))
            else 1.0
        )
        self._conv1x1(
            "sub_out",
            weights["encoder.subsampling.out.weight"],
            weights["encoder.subsampling.out.bias"],
            scale=xscale,
        )

    def _register_block(self, weights, i):
        p = f"encoder.blk.{i}"

        for tag, src in (("ff1", "norm_ff1"), ("attn", "norm_attn"),
                         ("conv", "norm_conv"), ("ff2", "norm_ff2"), ("out", "norm_out")):
            self._norm(f"b{i}_n_{tag}", weights, f"{p}.{src}")

        # The Macaron 0.5 folds into linear2 rather than becoming a runtime mul.
        for tag in ("ff1", "ff2"):
            self._conv1x1(f"b{i}_{tag}_l1", weights[f"{p}.{tag}.linear1.weight"],
                          weights.get(f"{p}.{tag}.linear1.bias"))
            self._conv1x1(f"b{i}_{tag}_l2", weights[f"{p}.{tag}.linear2.weight"],
                          weights.get(f"{p}.{tag}.linear2.bias"), scale=MACARON_SCALE)

        for tag in ("q", "k", "v", "out"):
            self._conv1x1(f"b{i}_attn_{tag}", weights[f"{p}.attn.{tag}.weight"],
                          weights.get(f"{p}.attn.{tag}.bias"))

        # pos_bias_u/v are [n_heads, head_dim]; u is consumed per-head against a
        # [H, hd, 1, T] view, v is consumed against the packed [1, C, 1, T] q.
        self._buf(f"b{i}_bias_u", weights[f"{p}.attn.pos_bias_u"].reshape(self.n_heads, self.head_dim, 1, 1))
        self._buf(f"b{i}_bias_v", weights[f"{p}.attn.pos_bias_v"].reshape(1, self.d_model, 1, 1))
        self._buf(f"b{i}_pos_proj", self._pos_proj(self._pos_weight(weights, i)))
        if self.clean_mode:
            self._register_clean_pairs(weights, i)

        self._conv1x1(f"b{i}_conv_pw1", weights[f"{p}.conv.pw1.weight"],
                      weights.get(f"{p}.conv.pw1.bias"))
        self._conv1x1(f"b{i}_conv_pw2", weights[f"{p}.conv.pw2.weight"],
                      weights.get(f"{p}.conv.pw2.bias"))
        dw = weights[f"{p}.conv.dw.weight"]           # [C, 1, k]
        self._buf(f"b{i}_conv_dw_w", dw.unsqueeze(2))  # [C, 1, 1, k]
        self._optional_buf(f"b{i}_conv_dw_b", weights.get(f"{p}.conv.dw.bias"))
        if self.conv_layer_norm:
            self._norm(f"b{i}_conv_norm", weights, f"{p}.conv.norm")
        else:
            self._buf(f"b{i}_conv_bn_s", weights[f"{p}.conv.bn.scale"].view(1, -1, 1, 1))
            self._buf(f"b{i}_conv_bn_t", weights[f"{p}.conv.bn.shift"].view(1, -1, 1, 1))

    def _pos_weight(self, weights, i):
        if self.clean_mode:
            return CLEAN_MODE.adapted_weight(weights, i, CLEAN_MODE.POSITION_SITE)
        return weights[f"encoder.blk.{i}.attn.pos.weight"]

    def _pos_proj(self, weight):
        # The relative-position table depends only on the (fixed) window length,
        # so its projection is a compile-time constant and the per-layer
        # projection matmul disappears from the graph entirely.
        t = self.enc_frames
        pe = self.ref.sinusoidal_rel_pe(t, self.d_model)        # [1, 2t-1, d_model]
        proj = F.linear(pe[0], weight)                          # [2t-1, d_model]
        return proj.reshape(2 * t - 1, self.n_heads, self.head_dim).permute(1, 0, 2)

    def _register_clean_pairs(self, weights, i):
        for site, (tag, scale) in CLEAN_SITE_CONVS.items():
            down, up = CLEAN_MODE.low_rank_pair(weights, i, site)
            self._conv1x1(f"b{i}_{tag}{CLEAN_DOWN_TAG}", down)
            self._conv1x1(f"b{i}_{tag}{CLEAN_UP_TAG}", up, scale=scale)

    # -- forward -----------------------------------------------------------

    def _conv(self, x, name, **kw):
        bias = getattr(self, f"{name}_b", None)
        y = F.conv2d(x, getattr(self, f"{name}_w"), bias, **kw)
        down = getattr(self, f"{name}{CLEAN_DOWN_TAG}_w", None)
        if down is None:
            return y
        return y + F.conv2d(F.conv2d(x, down), getattr(self, f"{name}{CLEAN_UP_TAG}_w"))

    def _norm_apply(self, x, name):
        return channel_norm(x, getattr(self, f"{name}_g"), getattr(self, f"{name}_b"), self.eps)

    @staticmethod
    def halve_mask(mask):
        # A stride-2, kernel-3, pad-1 conv keeps floor((v - 1) / 2) + 1 valid
        # frames out of v, which is exactly the count of even indices below v,
        # so the next resolution's mask is this one's even entries.
        return mask[:, :, 0::2]

    def subsample(self, mel, mel_mask):
        # Runs in (time, freq) orientation, the orientation the GGUF subsampling
        # kernels are stored for; the result is permuted into channel-first
        # once, before the conformer blocks. Padded frames are zeroed at every
        # resolution, as the reference encoder does, so they cannot leak into
        # valid boundary frames through the conv kernels.
        mask = mel_mask.reshape(1, 1, -1, 1)                       # [1, 1, T_mel, 1]
        x = mel.squeeze(2).transpose(1, 2).unsqueeze(1) * mask     # [1, 1, T_mel, n_mels]
        x = F.conv2d(x, self.sub_conv0_w, self.sub_conv0_b, stride=2, padding=1)
        mask = self.halve_mask(mask)
        x = F.relu(x * mask)
        x = F.conv2d(x, self.sub_conv1_dw_w, self.sub_conv1_dw_b,
                     stride=2, padding=1, groups=x.size(1))
        mask = self.halve_mask(mask)
        x = F.conv2d(x * mask, self.sub_conv1_pw_w, self.sub_conv1_pw_b)
        x = F.relu(x * mask)
        x = F.conv2d(x, self.sub_conv2_dw_w, self.sub_conv2_dw_b,
                     stride=2, padding=1, groups=x.size(1))
        mask = self.halve_mask(mask)
        x = F.conv2d(x * mask, self.sub_conv2_pw_w, self.sub_conv2_pw_b)
        x = F.relu(x * mask)
        # [1, C, T_enc, F] -> [1, C*F, 1, T_enc], channel index c*F + f, which is
        # the input ordering encoder.subsampling.out.weight expects.
        b, c, t, f = x.shape
        x = x.permute(0, 1, 3, 2).reshape(b, c * f, 1, t)
        return self._conv(x, "sub_out")

    def attention(self, x, key_bias, i):
        h, hd, t = self.n_heads, self.head_dim, self.enc_frames
        q = self._conv(x, f"b{i}_attn_q")
        k = self._conv(x, f"b{i}_attn_k")
        v = self._conv(x, f"b{i}_attn_v")

        # matrix_bd: q biased by pos_bias_v against the baked positional
        # projection, then the Transformer-XL rel-shift as pad/reshape/slice.
        qb = (q + getattr(self, f"b{i}_bias_v")).reshape(h, hd, t)
        bd = torch.matmul(getattr(self, f"b{i}_pos_proj"), qb)     # [h, 2t-1, t]
        bd = bd.transpose(1, 2)                                    # [h, t, 2t-1]
        bd = F.pad(bd, (1, 0))                                     # [h, t, 2t]
        bd = bd.reshape(h, 2 * t, t)[:, 1:, :].reshape(h, t, 2 * t - 1)
        bd = bd[:, :, :t]                                          # [h, q, k]

        # matrix_ac in (head, key, 1, query) so the softmax reduces axis 1 and
        # every operand stays 4D and channel-first.
        qh = q.reshape(h, hd, 1, t) + getattr(self, f"b{i}_bias_u")
        kh = k.reshape(h, hd, 1, t).permute(0, 3, 2, 1)            # [h, k, 1, hd]
        ac = torch.einsum("bkhc,bchq->bkhq", kh, qh)               # [h, k, 1, q]

        scores = (ac + bd.transpose(1, 2).unsqueeze(2)) * self.attn_scale + key_bias
        attn = torch.softmax(scores, dim=1)                        # over keys

        ctx = torch.matmul(
            attn.permute(0, 2, 3, 1).reshape(h, t, t),             # [h, q, k]
            v.reshape(h, hd, 1, t).permute(0, 2, 3, 1).reshape(h, t, hd),
        )                                                          # [h, q, hd]
        ctx = ctx.reshape(h, 1, t, hd).permute(0, 3, 1, 2).reshape(1, self.d_model, 1, t)
        return self._conv(ctx, f"b{i}_attn_out")

    def conv_module(self, x, pad_mask, i):
        y = self._conv(x, f"b{i}_conv_pw1")
        a, b = y.chunk(2, dim=1)
        y = a * torch.sigmoid(b)
        # Zero the pad region before the depthwise conv so padding cannot leak
        # into valid frames through its receptive field.
        y = y * pad_mask
        k = getattr(self, f"b{i}_conv_dw_w").size(-1)
        y = F.conv2d(y, getattr(self, f"b{i}_conv_dw_w"), getattr(self, f"b{i}_conv_dw_b"),
                     padding=(0, (k - 1) // 2), groups=y.size(1))
        if self.conv_layer_norm:
            y = self._norm_apply(y, f"b{i}_conv_norm")
        else:
            y = y * getattr(self, f"b{i}_conv_bn_s") + getattr(self, f"b{i}_conv_bn_t")
        y = F.silu(y)
        return self._conv(y, f"b{i}_conv_pw2")

    def block(self, x, pad_mask, key_bias, i):
        y = self._norm_apply(x, f"b{i}_n_ff1")
        y = self._conv(F.silu(self._conv(y, f"b{i}_ff1_l1")), f"b{i}_ff1_l2")
        x = x + y

        y = self._norm_apply(x, f"b{i}_n_attn")
        x = x + self.attention(y, key_bias, i)

        y = self._norm_apply(x, f"b{i}_n_conv")
        x = x + self.conv_module(y, pad_mask, i)

        y = self._norm_apply(x, f"b{i}_n_ff2")
        y = self._conv(F.silu(self._conv(y, f"b{i}_ff2_l1")), f"b{i}_ff2_l2")
        x = x + y

        return self._norm_apply(x, f"b{i}_n_out")

    def forward(self, mel, mel_mask, pad_mask, key_bias):
        x = self.subsample(mel, mel_mask) * pad_mask
        for i in range(self.n_layers):
            x = self.block(x, pad_mask, key_bias, i)
            if i in self.adapter_layers:
                y = F.gelu(self._conv(x, f"eu{i}_down"), approximate="none")
                x = x + self._conv(y, f"eu{i}_up")
        return x


PARITY_REL_TOLERANCE = 1e-4


def window_inputs(model, mel_2d, valid_mel=None):
    """The graph's four inputs for a mel of at most one window: the mel padded
    with zeros to the window and the three masks for its valid part, which is
    the whole mel unless `valid_mel` says its trailing frames are padding."""
    n_frames = mel_2d.shape[1]
    if valid_mel is None:
        valid_mel = n_frames
    valid_enc = encoder_frames_for_mel(valid_mel, causal=False)
    mel = torch.zeros(1, model.n_mels, 1, model.window_mel_frames)
    mel[0, :, 0, :n_frames] = mel_2d
    mel_mask = torch.zeros(1, 1, 1, model.window_mel_frames)
    mel_mask[..., :valid_mel] = 1.0
    pad_mask = torch.zeros(1, 1, 1, model.enc_frames)
    pad_mask[..., :valid_enc] = 1.0
    key_bias = torch.full((1, model.enc_frames, 1, 1), KEY_BIAS_PAD)
    key_bias[:, :valid_enc] = 0.0
    return (mel, mel_mask, pad_mask, key_bias), valid_enc


def ane_encoder_frames(model, mel_2d, valid_mel=None):
    """Valid encoder frames of the ANE graph for a mel of at most one window, as [T, d_model]."""
    inputs, valid_enc = window_inputs(model, mel_2d, valid_mel)
    with torch.inference_mode():
        out = model(*inputs)
    return out[0, :, 0, :valid_enc].transpose(0, 1)


def relative_error(got, want):
    """Relative L2 distance of `got` from `want`; infinite when the shapes differ."""
    if got.shape != want.shape:
        return float("inf")
    diff = (got - want).double()
    return float(torch.sqrt((diff * diff).sum() / (want.double() ** 2).sum()))


def reference_frames(ref, weights, meta, mel_2d, valid_mel=None, eu_route=None, clean_mode=False):
    """Reference encoder frames for the audio frames of `mel_2d` (all of them,
    or the first `valid_mel`), as [T, d_model]; in Clean Mode, of the encoder
    with the adapter folded into its weights."""
    audio = mel_2d if valid_mel is None else mel_2d[:, :valid_mel]
    if clean_mode:
        weights = CLEAN_MODE.clean_encoder_weights(weights)
    if eu_route == "gate":
        meta = dict(meta, **{"parakeet.encoder.n_layers": int(meta["parakeet.eu.gate_layer"]) + 1})
    with torch.inference_mode():
        return ref.encoder_forward(audio, weights, meta, eu_use_adapters=eu_route == "other")[0]


def compare_with_reference(model, ref, weights, meta, mel_2d, label, valid_mel=None):
    """True when the graph's valid frames match the reference on the audio
    frames of `mel_2d` (all of them, or the first `valid_mel`)."""
    want = reference_frames(ref, weights, meta, mel_2d, valid_mel, model.eu_route, model.clean_mode)
    got = ane_encoder_frames(model, mel_2d, valid_mel)
    if got.shape != want.shape:
        print(f"[check] FAIL {label} shape: ane={tuple(got.shape)} ref={tuple(want.shape)}")
        return False
    rel = relative_error(got, want)
    print(f"[check] {label} rel={rel:.3e} max_abs={float((got - want).abs().max()):.3e} "
          f"shape={tuple(got.shape)}")
    if rel >= PARITY_REL_TOLERANCE:
        print(f"[check] FAIL: the ANE graph does not match the reference encoder on {label}.")
        return False
    return True


def check_parity(model, ref, weights, meta, seed=0):
    """Compare the ANE graph against the reference encoder on a full window
    and on a partially filled one, whose valid frames must match the
    reference run on the short input alone.

    Returns True if both relative errors are below PARITY_REL_TOLERANCE.
    """
    torch.manual_seed(seed)
    full = torch.randn(model.n_mels, model.window_mel_frames)
    partial = full[:, : model.window_mel_frames // 3 + 7]
    ok = compare_with_reference(model, ref, weights, meta, full, "full window")
    ok = compare_with_reference(model, ref, weights, meta, partial, "partial window") and ok
    print("[check] OK" if ok else "[check] FAIL")
    return ok


def is_clean_pair_weight(name):
    return CLEAN_DOWN_TAG + "_w" in name or CLEAN_UP_TAG + "_w" in name


def clean_pair_convs(mlmodel):
    """Names of the convs that apply a Clean Mode low-rank pair."""
    return [op.name
            for function in mlmodel._mil_program.functions.values()
            for op in function.operations
            if op.op_type == "conv" and is_clean_pair_weight(op.inputs["weight"].name)]


def release_closed_kmeans_pool(workers):
    """coremltools closes its k-means worker pool after one compression and
    keeps the closed pool, so a second compression in the same process (the
    Clean Mode function) fails unless the pool is released first."""
    if workers <= 1:
        return
    from coremltools.optimize.coreml import _quantization_passes

    _quantization_passes.palettize_weights._compress_pool = None


def palettize(mlmodel, nbits, workers=1):
    """Palettize every weight but the Clean Mode pairs, which stay fp16: the
    verbatim weights then compress exactly as in a verbatim export, which is
    what lets a dual-mode package store them once."""
    from coremltools.optimize.coreml import (
        OpPalettizerConfig, OptimizationConfig, palettize_weights,
    )

    release_closed_kmeans_pool(workers)
    config = OptimizationConfig(
        global_config=OpPalettizerConfig(
            nbits=nbits,
            mode="kmeans",
            granularity="per_grouped_channel",
            group_size=PALETTIZE_GROUP_SIZE,
            num_kmeans_workers=workers,
        ),
        op_name_configs={name: None for name in clean_pair_convs(mlmodel)},
    )
    return palettize_weights(mlmodel, config)


def _placement_counts(mlmodelc_path, compute_units):
    from collections import Counter
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(str(mlmodelc_path), compute_units=compute_units)

    def device_name(device):
        if device is None:
            return "None"
        return type(device).__name__.replace("ML", "").replace("ComputeDevice", "")

    counts = Counter()

    def walk(block):
        for op in block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            counts[device_name(usage.preferred_compute_device) if usage is not None else "None"] += 1
            nested = getattr(op, "blocks", None) or getattr(op, "block", None)
            if nested:
                for inner in (nested if isinstance(nested, (list, tuple)) else [nested]):
                    walk(inner)

    walk(plan.model_structure.program.functions["main"].block)
    return counts


def report_compute_placement(mlmodelc_path):
    # Reports op placement under CPU_AND_NE, which parakeet-encoder.mm pins, and
    # under ALL, Core ML's default preference, which may resolve to the GPU even
    # for a fully ANE-capable graph.
    #
    # Requires macOS 14.4+ / coremltools>=8.
    for label, units in (("CPU_AND_NE (what the wrapper pins)", ct.ComputeUnit.CPU_AND_NE),
                         ("ALL        (Core ML's own preference)", ct.ComputeUnit.ALL)):
        try:
            counts = _placement_counts(mlmodelc_path, units)
        except Exception as exc:
            print(f"[export] compute-plan check skipped for {label} ({type(exc).__name__}: {exc})")
            continue

        compute = sum(v for key, v in counts.items() if key != "None")
        ane = counts.get("NeuralEngine", 0)
        share = f"{ane}/{compute} = {100.0 * ane / compute:.1f}%" if compute else "n/a"
        print(f"[export] {label}: ANE {share}  "
              f"[{', '.join(f'{k}={v}' for k, v in counts.most_common())}]")

        if units is ct.ComputeUnit.CPU_AND_NE and compute and ane < compute:
            print("[export] WARNING: not fully ANE-resident under CPU_AND_NE. Every op that falls "
                  "back also forces a round trip of its inputs and outputs, so partial residency "
                  "costs far more than the op itself. A fully ANE-shaped encoder measures 100% "
                  "here.")


def validate_fixed_precision(precision, nbits):
    if precision == "fp32" and nbits:
        raise ValueError("FP32 correctness exports require --nbits 0")


def validate_clean_mode(clean_mode, eu_route):
    if clean_mode and eu_route is not None:
        raise ValueError("--clean-mode exports TranscribePsy2; it cannot be used with --eu-route")


def checked_encoder(ref, weights, meta, args, clean_mode):
    """The graph of one function, or None when --check finds it off the reference."""
    model = AneEncoder(ref, weights, meta, args.window_mel_frames, eu_route=args.eu_route,
                       clean_mode=clean_mode).eval()
    print(f"[export] {'Clean Mode' if clean_mode else 'verbatim'} graph: d_model={model.d_model} "
          f"layers={model.n_layers} heads={model.n_heads} "
          f"head_dim={model.head_dim} n_mels={model.n_mels} "
          f"conv_norm={'layer_norm' if model.conv_layer_norm else 'batch_norm'}")
    print(f"[export] window: {model.window_mel_frames} mel frames -> {model.enc_frames} encoder frames "
          f"({model.window_mel_frames * 160 / 16000.0:.2f} s at hop 160)")
    if args.check and not check_parity(model, ref, weights, meta):
        return None
    return model


def converted_encoder(model, args):
    mel = torch.zeros(1, model.n_mels, 1, model.window_mel_frames)
    mel_mask = torch.ones(1, 1, 1, model.window_mel_frames)
    pad_mask = torch.ones(1, 1, 1, model.enc_frames)
    key_bias = torch.zeros(1, model.enc_frames, 1, 1)
    example = (mel, mel_mask, pad_mask, key_bias)

    with torch.inference_mode():
        out = model(*example)
    print(f"[export] traced output: {tuple(out.shape)}")

    io_dtype = np.float32 if args.precision == "fp32" else np.float16
    precision = ct.precision.FLOAT32 if args.precision == "fp32" else ct.precision.FLOAT16
    traced = torch.jit.trace(model, example, check_trace=False)
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="mel", shape=mel.shape, dtype=io_dtype),
            ct.TensorType(name="mel_mask", shape=mel_mask.shape, dtype=io_dtype),
            ct.TensorType(name="pad_mask", shape=pad_mask.shape, dtype=io_dtype),
            ct.TensorType(name="key_bias", shape=key_bias.shape, dtype=io_dtype),
        ],
        outputs=[ct.TensorType(name="encoder_out", dtype=io_dtype)],
        compute_units=ct.ComputeUnit.ALL,
        compute_precision=precision,
        minimum_deployment_target=ct.target.iOS18,
    )
    if not args.nbits:
        return mlmodel
    mlmodel = palettize(mlmodel, args.nbits, args.palettize_workers)
    print(f"[export] palettized weights to {args.nbits}-bit "
          f"(per_grouped_channel, group_size={PALETTIZE_GROUP_SIZE})")
    return mlmodel


def compile_package(package, compile_dir):
    import subprocess
    subprocess.run(["xcrun", "coremlc", "compile", str(package), str(compile_dir)], check=True)
    print(f"[export] compiled .mlmodelc into {compile_dir}")
    return Path(compile_dir) / (Path(package).stem + ".mlmodelc")


def report_function_placements(sources, directory):
    """Op placement of each function of a dual-mode package, read from the
    function's own single-function package: a compute plan covers only a
    package's default function."""
    for function, source in sources.items():
        print(f"[export] function {function}:")
        report_compute_placement(compile_package(source, directory))


def merge_dual_mode_package(sources, metadata, out, compile_dir, directory):
    stored = CLEAN_MODE.merge_sources(sources, metadata, out)
    print(f"[export] saved {out}: functions {' and '.join(sources)}, "
          f"{stored / BYTES_PER_MIB:.1f} MiB of weights")
    if compile_dir is not None:
        compile_package(out, compile_dir)
        report_function_placements(sources, directory)


def save_dual_mode_package(verbatim, clean, out, compile_dir):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        sources = CLEAN_MODE.save_sources(verbatim, clean, temporary)
        merge_dual_mode_package(sources, verbatim.user_defined_metadata, out, compile_dir, temporary)


def save_single_mode_package(mlmodel, out, compile_dir):
    mlmodel.save(str(out))
    print(f"[export] saved {out}")
    if compile_dir is not None:
        report_compute_placement(compile_package(out, compile_dir))


def save_package(verbatim, clean, out, compile_dir):
    """Save the export (dual-mode when `clean` is given), compile it when asked
    and report where its operations run."""
    if clean is not None:
        save_dual_mode_package(verbatim, clean, out, compile_dir)
        return
    save_single_mode_package(verbatim, out, compile_dir)


def parsed_arguments():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--eu-route", choices=["en", "other", "gate"],
                    help="required for full TranscribePsy EU: bare trunk, CAFE adapters, or gate tap")
    ap.add_argument("--out", type=Path, required=True, help="output .mlpackage path")
    ap.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--window-mel-frames", type=int, default=DEFAULT_WINDOW_MEL_FRAMES,
                    help=f"fixed mel length of one window (default {DEFAULT_WINDOW_MEL_FRAMES}, "
                         "= 15 s at hop 160)")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                    help="fp16 for ANE; fp32 for masked CPU/GPU correctness exports")
    ap.add_argument("--nbits", type=int, default=6, choices=[0, 2, 3, 4, 6, 8],
                    help="weight palettization bit width; 0 keeps uncompressed weights (default 6)")
    ap.add_argument("--palettize-workers", type=int, default=1,
                    help="parallel k-means workers (default 1; more workers use more RAM)")
    ap.add_argument("--compile-dir", type=Path, default=None,
                    help="if set, compile the .mlpackage to a .mlmodelc here and report op placement")
    ap.add_argument("--check", action="store_true",
                    help="verify the ANE graph against the reference encoder before converting, "
                         "and stop if it does not match")
    ap.add_argument("--clean-mode", action="store_true",
                    help="write a dual-mode package from a GGUF that embeds the Clean Mode adapter: "
                         "function main transcribes verbatim, function clean in Clean Mode")
    args = ap.parse_args()
    if args.palettize_workers <= 0:
        ap.error("--palettize-workers must be positive")

    try:
        validate_fixed_precision(args.precision, args.nbits)
        validate_clean_mode(args.clean_mode, args.eu_route)
    except ValueError as exc:
        ap.error(str(exc))
    return args


def tag_eu_route(mlmodel, args, n_layers):
    if args.eu_route is None:
        return
    mlmodel.user_defined_metadata["parakeet.model_variant"] = EU_VARIANT
    mlmodel.user_defined_metadata["parakeet.eu.route"] = args.eu_route
    mlmodel.user_defined_metadata["parakeet.encoder.precision"] = args.precision
    mlmodel.user_defined_metadata["parakeet.encoder.n_layers"] = str(n_layers)


def converted_mode(ref, weights, meta, args, clean_mode):
    """One mode's converted model, or None when its parity check fails. Its
    PyTorch graph is alive only inside this call."""
    model = checked_encoder(ref, weights, meta, args, clean_mode)
    if model is None:
        return None
    mlmodel = converted_encoder(model, args)
    if not clean_mode:
        tag_eu_route(mlmodel, args, model.n_layers)
    return mlmodel


def save_mode_source(ref, weights, meta, args, function, directory):
    """Convert one function of a dual-mode package and save it as a
    single-function package; returns its metadata, or None when its parity
    check fails. Nothing of the conversion outlives the call but the package."""
    mlmodel = converted_mode(ref, weights, meta, args, function == CLEAN_MODE.CLEAN_FUNCTION)
    if mlmodel is None:
        return None
    mlmodel.save(str(CLEAN_MODE.source_package(directory, function)))
    return dict(mlmodel.user_defined_metadata)


def save_mode_sources(ref, weights, meta, args, directory):
    """Convert and save the two functions one after the other, releasing each
    before the next starts; returns the verbatim metadata, or None when a
    parity check fails."""
    metadata = {}
    for function in CLEAN_MODE.FUNCTIONS:
        metadata[function] = save_mode_source(ref, weights, meta, args, function, directory)
        gc.collect()
        if metadata[function] is None:
            return None
    return metadata[CLEAN_MODE.VERBATIM_FUNCTION]


def export_dual_mode(ref, weights, meta, args):
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
        metadata = save_mode_sources(ref, weights, meta, args, temporary)
        if metadata is None:
            return False
        merge_dual_mode_package(CLEAN_MODE.function_sources(temporary), metadata, args.out,
                                args.compile_dir, temporary)
    return True


def export_single_mode(ref, weights, meta, args):
    mlmodel = converted_mode(ref, weights, meta, args, clean_mode=False)
    if mlmodel is None:
        return False
    save_single_mode_package(mlmodel, args.out, args.compile_dir)
    return True


def main():
    args = parsed_arguments()
    ref = load_reference_encoder(args.scripts)
    weights, meta = ref.load_gguf(args.gguf)
    validate_eu_route(meta, args.eu_route)
    if args.eu_route == "gate" and args.window_mel_frames < EU_GATE_WINDOW_MEL_FRAMES:
        args.window_mel_frames = EU_GATE_WINDOW_MEL_FRAMES

    exported = (export_dual_mode if args.clean_mode else export_single_mode)(ref, weights, meta, args)
    return 0 if exported else 1


if __name__ == "__main__":
    raise SystemExit(main())
