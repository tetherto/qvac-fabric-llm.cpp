#!/bin/bash
# usage: download-hf.sh   Qwen3.8-Flash-Next checkpoints for SGLang, vLLM and TensorFold at the pinned revisions, into
# FN_MODELS_DIR (default ~/models/flash-next): nvfp4-hf/ (nvidia/Qwen3.8-Flash-Next-NVFP4, 123.6 GiB) and dflash2-hf/
# (incoai/Qwen3.8-Flash-Next-DFlash2, bf16). Needs `hf` (huggingface_hub) on PATH. The DGX Spark and the Spark pair (both
# nodes, same path) need these; Strix does not.
set -eu
D=${FN_MODELS_DIR:-$HOME/models/flash-next}; mkdir -p $D
hf download incoai/Qwen3.8-Flash-Next-DFlash2 --revision a22a1744e85c17364dcc54a6a420af7135d4c7f6 --local-dir $D/dflash2-hf
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54fb0174e0913e6adf86691ef85a4ead47 --local-dir $D/nvfp4-hf
du -sh $D/dflash2-hf $D/nvfp4-hf
