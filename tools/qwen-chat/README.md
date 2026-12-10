# Qwen terminal chat

`qwen-chat` opens the original GGUF with Fabric. In `stream` mode, Fabric keeps the MoE expert weights memory-mapped and fills its GPU expert cache on demand. The model can reside on a read-only volume. The chat uses Qwen-style turn markers.

## Build and run

```sh
cmake -S . -B build -DLLAMA_BUILD_QWEN_CHAT=ON -DGGML_METAL=ON
cmake --build build --target qwen-chat

LLAMA_MOE_CACHE_DIRECT_IO=1 build/bin/qwen-chat \
  --model /path/to/Qwen4-35B-A3B-original-BF16.gguf \
  --backend stream --threads 8 --cache-mib 8192 \
  --prompt 'In one short sentence, what does an SSD do?' \
  --max-tokens 32 --metrics-jsonl /path/to/metrics.jsonl
```

Use the CMake option for your GPU backend on Linux. On macOS, `LLAMA_MOE_CACHE_DIRECT_IO=1` opts in to Fabric's direct reader. Set it to `0` to compare mmap uploads with the same GPU cache. Use `--verbose` to see Fabric's backend and I/O diagnostics.

Omit `--prompt` for interactive chat. Enter `/reset` to clear the conversation or `/exit` to quit. Use `--backend cpu` for CPU mmap inference or `--backend metal --metal-layers N` for partial Metal offload. `--backend stream` requires a GPU and a positive expert-cache budget.

The context starts at 4,096 tokens by default and grows on demand while preserving the current conversation. Use `--context` for the initial capacity and `--max-context` to set the growth limit. The default limit is 8,192 tokens or the initial capacity if it is larger, up to the model's trained context size. A growth operation briefly holds both contexts and transfers the current sequence state.

The chat reports prefill and decode timings, token throughput, sampled process memory, process read counters when available, and Fabric cache hits, misses, cache-fill uploads, and direct-read payload bytes. Cache size is the allocated GPU expert buffer. The sampled peak covers snapshots taken during generation. The JSONL field `gpu_layers_requested` uses `-2` for all layers in streaming mode.

## Test

```sh
cmake --build build --target test-qwen-chat-terminal
ctest --test-dir build --output-on-failure -R '^test-qwen-chat-terminal$'
```
