# SSD expert streaming prototype

`qwen-chat` runs the Qwen4-35B-A3B GGUF with a bounded C++ cache of expert weights.
The model router selects experts normally. The provider reads cache misses from the original GGUF and fills the resident CPU buffers before each routed matrix multiplication.
Reader workers can load the next projection while the CPU computes the current one.
The cache budget covers retained expert weights. The runtime also uses memory for shared tensors, the KV cache, and I/O.

## Build and run on macOS

```sh
cmake -S . -B build -DLLAMA_BUILD_SSD_STREAMING_POC=ON
cmake --build build --target qwen-chat

build/bin/qwen-chat --model /path/to/Qwen4-35B-A3B-original-BF16.gguf \
  --backend stream --layout gguf --threads 4 --cache-mib 8192 \
  --context 128 --prompt 'What is 19 plus 23? Answer with the number only.' \
  --max-tokens 8 --metrics-jsonl /path/to/metrics.jsonl
```

Pass the model path explicitly to choose BF16 or Q4_K_M. Omit `--prompt` for interactive chat. Enter `/reset` to clear the conversation or `/exit` to quit.
Streaming uses the CPU and requires a writable APFS directory beside the model for a temporary sparse clone. The original GGUF remains intact. For a full-model comparison, use `--backend cpu` or `--backend metal` with `--metal-layers`.
Packed streaming requires a trusted local expert pack for the same GGUF and its accompanying manifest. Use `--layout packed --expert-pack /path/to/pack.bin`. The manifest validates layout and file metadata.

## Tests

With `LLAMA_BUILD_COMMON=ON`, `LLAMA_BUILD_TESTS=ON`, and `BUILD_TESTING=ON`, build and run the focused tests.

```sh
cmake --build build --target test-ssd-expert-streaming test-qwen-chat-terminal
ctest --test-dir build --output-on-failure -R '^(test-ssd-expert-streaming|test-qwen-chat-terminal)$'
```

The streaming test checks exact expert bytes, prefetching, resident and staged buffers, packed and GGUF reads, zero cache, and forced eviction. The terminal test checks long responses, wide characters, and control-sequence handling.
The prototype targets Qwen4's routed tensor layout and macOS. Integrating a portable loader and adapters for other model families is follow-up work.
