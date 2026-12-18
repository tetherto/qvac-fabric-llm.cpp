# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`, but not when they are mmap'd (the default). The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

## Opt in to Qwen4 layer streaming on macOS

Use this when a Qwen4 MoE GGUF exceeds available unified memory. Keep the full model on local storage. The streaming path reads weights directly into a shared Metal cache and keeps the model's expert selection unchanged. Prefill speed varies with microbatch size and the number of distinct experts selected.

Build a static server with Metal linked in. The build option is off by default.

```bash
cmake -S . -B build-qwen -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=ON -DGGML_BACKEND_DL=OFF \
    -DLLAMA_QWEN_APPLE_STREAMING=ON
cmake --build build-qwen --target llama-server -j 4
```

Set `MODEL` to the GGUF file or the first shard of a split model. Leave `QWEN_PACK_PATH` unset. This example uses a 4,608 MiB expert cache on a 16 GiB Mac.

```bash
MODEL=/path/to/Qwen4-35B-A3B-Q4_K_M.gguf
unset QWEN_PACK_PATH
QWEN_LAYER_STREAM=1 build-qwen/bin/llama-server -m "$MODEL" \
    --fit off -ngl 99 --cpu-moe --override-tensor 'per_layer_token_embd=CPU' \
    --load-mode mmap --lazy-mode on --no-repack --no-host \
    --moe-cache-mib 4608 --moe-cache-cpu-share 0 \
    -c 4608 -b 1024 -ub 1024 -np 1 -fa on -lv 4
```

With `-lv 4`, look for `streaming 40 MoE layers directly from GGUF into shared Metal buffers` at startup on this model. The cache budget covers expert weights only. Leave memory for the rest of the model, the context, compute buffers and macOS.

This path requires a single Metal device, memory-mapped Qwen4 expert tensors with 256 experts per layer, and zero CPU share for misses. When the expert cache can hold a full layer, the runtime chooses how to load weights for each microbatch, including the final partial batch.

- For 128 to 575 tokens, read only the selected experts missing from their layer slots. Combine adjacent reads.
- For 576 tokens and above, stream whole layers and read ahead when a second buffer is available.
- Smaller batches use the existing path. Decode reuses cached weights and reads missing experts individually.

Omit `QWEN_LAYER_STREAM=1` to return to the standard MoE cache with the same settings. Set `--moe-cache-mib 0` to disable the cache entirely.

### Optional Core ML shared expert on macOS

By default, layer streaming uses Metal for the shared expert. To run that expert through Core ML during single-token decode, export its weights once from the same GGUF you serve. The routed experts stay on Metal. The 8-bit shared weights can change generated tokens.

With NumPy, `gguf` and `coremltools` installed, run the following before the server command above. Choose a new output directory. The exporter reads only the specified file, so for a split model use a shard containing all shared expert tensors.

```bash
python3 scripts/qwen4-export-shared-w8.py "$MODEL" "$PWD/ane-w8"
export LLAMA_COREML_LIN_DIR="$PWD/ane-w8"
export QWEN_ANE_W8=1
```

`LLAMA_COREML_LIN_DIR` selects the compiled models. `QWEN_ANE_W8=1` enables overlap with Metal work. Keep `QWEN_LAYER_STREAM=1` and leave `QWEN_PACK_PATH` unset. Check the startup log for `Core ML shared experts:` and the number of projections loaded. To return to Metal, run `unset LLAMA_COREML_LIN_DIR QWEN_ANE_W8` and restart the server.

## Picking the arguments

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.
