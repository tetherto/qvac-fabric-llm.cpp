#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Small GGUF models written by the tests themselves: a hybrid LFM2 target (conv layers and sliding-window attention
# layers) with random weights, and a DFlash2 drafter for it. The drafter shares the vocabulary of the target, adds the
# mask token its blocks are filled with, has zero weights and unit norms and borrows the token embeddings and the head
# of the target; its drafts are verified like any others, so the greedy output of the target does not depend on them.

import functools
import struct

import numpy as np

GGUF_MAGIC     = b"GGUF"
GGUF_VERSION   = 3
GGUF_ALIGNMENT = 32

GGML_TYPE_F32 = 0

GGUF_TYPE_UINT32  = 4
GGUF_TYPE_INT32   = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL    = 7
GGUF_TYPE_STRING  = 8
GGUF_TYPE_ARRAY   = 9

VALUE_FORMATS = {
    GGUF_TYPE_UINT32:  "<I",
    GGUF_TYPE_INT32:   "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL:    "<?",
}

RMS_EPS = 1e-5

TARGET_N_EMBD     = 64
TARGET_N_HEAD     = 2
TARGET_N_HEAD_KV  = [0, TARGET_N_HEAD, 0, TARGET_N_HEAD] # 0: a conv layer
TARGET_N_FF       = 128
TARGET_N_VOCAB    = 512
TARGET_L_CACHE    = 3
TARGET_N_SWA      = 16
TARGET_WEIGHT_STD = 0.1
TARGET_SEED       = 42
MASK_TOKEN_ID     = TARGET_N_VOCAB - 1

DRAFT_N_FF          = 32
DRAFT_N_HEAD        = 2
DRAFT_BLOCK_SIZE    = 8
DRAFT_SELECTOR_RANK = 4
DRAFT_TOP_K         = 2
DRAFT_CONV_KERNEL   = 2
DRAFT_CONV_GROUP    = 4
DRAFT_N_SWA         = 16
DRAFT_TARGET_LAYERS = [1, 2]


def gguf_string(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def gguf_value(kind: int, value) -> bytes:
    if kind == GGUF_TYPE_STRING:
        return gguf_string(value)
    return struct.pack(VALUE_FORMATS[kind], value)


def gguf_kv(key: str, kind: int, value) -> bytes:
    if isinstance(value, list):
        items = b"".join(gguf_value(kind, item) for item in value)
        return gguf_string(key) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, kind, len(value)) + items
    return gguf_string(key) + struct.pack("<I", kind) + gguf_value(kind, value)


def padding(n: int) -> bytes:
    return b"\0" * ((GGUF_ALIGNMENT - n % GGUF_ALIGNMENT) % GGUF_ALIGNMENT)


def tensor_info(name: str, shape: list, offset: int) -> bytes:
    dims = b"".join(struct.pack("<Q", ne) for ne in shape)
    return gguf_string(name) + struct.pack("<I", len(shape)) + dims + struct.pack("<IQ", GGML_TYPE_F32, offset)


# metadata: [(key, type, value)], tensors: [(name, ggml shape with ne[0] first, float32 values)]
def write_gguf(path: str, metadata: list, tensors: list):
    infos  = []
    blobs  = []
    offset = 0
    for name, shape, values in tensors:
        data = values.astype(np.float32).tobytes()
        infos.append(tensor_info(name, shape, offset))
        blobs.append(data + padding(len(data)))
        offset += len(blobs[-1])

    header = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(metadata))
    meta   = header + b"".join(gguf_kv(*kv) for kv in metadata) + b"".join(infos)

    with open(path, "wb") as f:
        f.write(meta + padding(len(meta)))
        f.write(b"".join(blobs))


def norm_or(fill, name: str, shape: list):
    n = int(np.prod(shape))
    return np.ones(n) if name.endswith("norm.weight") else fill(n)


def lfm2_layer_shapes(il: int) -> list:
    head_dim = TARGET_N_EMBD // TARGET_N_HEAD
    common = [
        (f"blk.{il}.attn_norm.weight", [TARGET_N_EMBD]),
        (f"blk.{il}.ffn_norm.weight",  [TARGET_N_EMBD]),
        (f"blk.{il}.ffn_gate.weight",  [TARGET_N_EMBD, TARGET_N_FF]),
        (f"blk.{il}.ffn_down.weight",  [TARGET_N_FF, TARGET_N_EMBD]),
        (f"blk.{il}.ffn_up.weight",    [TARGET_N_EMBD, TARGET_N_FF]),
    ]
    if TARGET_N_HEAD_KV[il] == 0:
        return common + [
            (f"blk.{il}.shortconv.conv.weight",     [TARGET_L_CACHE, TARGET_N_EMBD]),
            (f"blk.{il}.shortconv.in_proj.weight",  [TARGET_N_EMBD, 3 * TARGET_N_EMBD]),
            (f"blk.{il}.shortconv.out_proj.weight", [TARGET_N_EMBD, TARGET_N_EMBD]),
        ]
    n_embd_kv = TARGET_N_HEAD_KV[il] * head_dim
    return common + [
        (f"blk.{il}.attn_q_norm.weight", [head_dim]),
        (f"blk.{il}.attn_k_norm.weight", [head_dim]),
        (f"blk.{il}.attn_q.weight",      [TARGET_N_EMBD, TARGET_N_EMBD]),
        (f"blk.{il}.attn_k.weight",      [TARGET_N_EMBD, n_embd_kv]),
        (f"blk.{il}.attn_v.weight",      [TARGET_N_EMBD, n_embd_kv]),
        (f"blk.{il}.attn_output.weight", [TARGET_N_EMBD, TARGET_N_EMBD]),
    ]


def lfm2_shapes() -> list:
    shapes = [
        ("token_embd.weight",      [TARGET_N_EMBD, TARGET_N_VOCAB]),
        ("token_embd_norm.weight", [TARGET_N_EMBD]),
    ]
    for il in range(len(TARGET_N_HEAD_KV)):
        shapes += lfm2_layer_shapes(il)
    return shapes


def tokenizer_metadata() -> list:
    return [
        ("tokenizer.ggml.model",  GGUF_TYPE_STRING,  "test"),
        ("tokenizer.ggml.tokens", GGUF_TYPE_STRING,  [f"tok_{i}" for i in range(TARGET_N_VOCAB)]),
        ("tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, [0.0] * TARGET_N_VOCAB),
    ]


def write_lfm2_target(path: str, n_ctx: int):
    metadata = [
        ("general.architecture",                  GGUF_TYPE_STRING,  "lfm2"),
        ("lfm2.block_count",                      GGUF_TYPE_UINT32,  len(TARGET_N_HEAD_KV)),
        ("lfm2.context_length",                   GGUF_TYPE_UINT32,  n_ctx),
        ("lfm2.embedding_length",                 GGUF_TYPE_UINT32,  TARGET_N_EMBD),
        ("lfm2.feed_forward_length",              GGUF_TYPE_UINT32,  TARGET_N_FF),
        ("lfm2.attention.head_count",             GGUF_TYPE_UINT32,  TARGET_N_HEAD),
        ("lfm2.attention.head_count_kv",          GGUF_TYPE_UINT32,  TARGET_N_HEAD_KV),
        ("lfm2.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, RMS_EPS),
        ("lfm2.attention.sliding_window",         GGUF_TYPE_UINT32,  TARGET_N_SWA),
        ("lfm2.shortconv.l_cache",                GGUF_TYPE_UINT32,  TARGET_L_CACHE),
        ("lfm2.vocab_size",                       GGUF_TYPE_UINT32,  TARGET_N_VOCAB),
    ] + tokenizer_metadata()
    random_weights = functools.partial(np.random.default_rng(TARGET_SEED).normal, 0.0, TARGET_WEIGHT_STD)
    tensors = [(name, shape, norm_or(random_weights, name, shape)) for name, shape in lfm2_shapes()]
    write_gguf(path, metadata, tensors)


def dflash2_shapes(n_target_layers: int) -> list:
    n = TARGET_N_EMBD
    return [
        ("fc.weight",                   [n * n_target_layers, n]),
        ("enc.output_norm.weight",      [n]),
        ("output_norm.weight",          [n]),
        ("blk.0.attn_norm.weight",      [n]),
        ("blk.0.attn_q.weight",         [n, n]),
        ("blk.0.attn_k.weight",         [n, n]),
        ("blk.0.attn_v.weight",         [n, n]),
        ("blk.0.attn_output.weight",    [n, n]),
        ("blk.0.attn_q_norm.weight",    [n // DRAFT_N_HEAD]),
        ("blk.0.attn_k_norm.weight",    [n // DRAFT_N_HEAD]),
        ("blk.0.ffn_norm.weight",       [n]),
        ("blk.0.ffn_gate.weight",       [n, DRAFT_N_FF]),
        ("blk.0.ffn_down.weight",       [DRAFT_N_FF, n]),
        ("blk.0.ffn_up.weight",         [n, DRAFT_N_FF]),
        ("selector_predecessor.weight", [DRAFT_SELECTOR_RANK, TARGET_N_VOCAB]),
        ("selector_successor.weight",   [DRAFT_SELECTOR_RANK, TARGET_N_VOCAB]),
        ("selector_hidden.weight",      [n, DRAFT_SELECTOR_RANK]),
        ("blk.0.attn_conv_base",        [n, DRAFT_CONV_KERNEL, DRAFT_CONV_KERNEL]),
        ("blk.0.attn_conv_proj.weight", [n, n]),
        ("blk.0.ffn_conv_base",         [n, DRAFT_CONV_KERNEL, DRAFT_CONV_KERNEL]),
        ("blk.0.ffn_conv_proj.weight",  [n, n]),
    ]


def write_dflash2_draft(path: str, n_ctx: int):
    metadata = [
        ("general.architecture",                    GGUF_TYPE_STRING,  "dflash"),
        ("dflash.block_count",                      GGUF_TYPE_UINT32,  1),
        ("dflash.context_length",                   GGUF_TYPE_UINT32,  n_ctx),
        ("dflash.embedding_length",                 GGUF_TYPE_UINT32,  TARGET_N_EMBD),
        ("dflash.feed_forward_length",              GGUF_TYPE_UINT32,  DRAFT_N_FF),
        ("dflash.attention.head_count",             GGUF_TYPE_UINT32,  DRAFT_N_HEAD),
        ("dflash.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, RMS_EPS),
        ("dflash.vocab_size",                       GGUF_TYPE_UINT32,  TARGET_N_VOCAB),
        ("tokenizer.ggml.mask_token_id",            GGUF_TYPE_UINT32,  MASK_TOKEN_ID),
        ("dflash.target_layers",                    GGUF_TYPE_INT32,   DRAFT_TARGET_LAYERS),
        ("dflash.block_size",                       GGUF_TYPE_UINT32,  DRAFT_BLOCK_SIZE),
        ("dflash.attention.sliding_window",         GGUF_TYPE_UINT32,  DRAFT_N_SWA),
        ("dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL,    [True]),
        ("dflash.conv_kernel_size",                 GGUF_TYPE_UINT32,  DRAFT_CONV_KERNEL),
        ("dflash.conv_group_size",                  GGUF_TYPE_UINT32,  DRAFT_CONV_GROUP),
        ("dflash.selector_rank",                    GGUF_TYPE_UINT32,  DRAFT_SELECTOR_RANK),
        ("dflash.selector_top_k",                   GGUF_TYPE_UINT32,  DRAFT_TOP_K),
    ] + tokenizer_metadata()
    tensors = [(name, shape, norm_or(np.zeros, name, shape)) for name, shape in dflash2_shapes(len(DRAFT_TARGET_LAYERS))]
    write_gguf(path, metadata, tensors)
