# Qwen4exp prefill: ANE projections in token halves (experimental)

Experimental Core ML path for Qwen4exp (Qwen4-35B-A3B) prompt processing on Apple Silicon: the Neural Engine computes the
dense projections of the gated delta-net (GDN) layers while Metal runs the rest of the graph. It is off unless
`LLAMA_COREML_LIN_DIR` points to exported programs, and it only exists in builds with `-DLLAMA_COREML=ON`.

## Usage

Export the programs once per model (coremltools 9, macOS 15 or later). `--rows` is half of the ubatch:

```sh
python scripts/coreml-lin-export.py Qwen4-35B-A3B-Q4_K_M.gguf lin --tag qkvz --tensor attn_qkv_gate --rows 1024
python scripts/coreml-lin-export.py Qwen4-35B-A3B-Q4_K_M.gguf lin --tag out  --tensor ssm_out       --rows 1024
```

Then run any tool with `LLAMA_COREML_LIN_DIR=lin` and `-ub 2048`. The programs hold int8 weights, about 1 GB for this model,
and load in about 2 s (about 9 s on the first run, while Core ML compiles them for the ANE).

## How it works

A single ANE call costs about 3 ms of fixed latency, and the ANE powers down after 2-3 ms idle. Splitting a projection
by channels between Metal and the ANE inside one layer therefore loses: Metal waits for the ANE. The path instead
splits the prompt into two halves A and B and builds the layers so that there is always independent GPU work while the
ANE runs:

- per GDN layer, the ANE computes qkvz and the output projection of each half; the conv window and the recurrent state
  carry from A to B
- the full-attention and PLE layers run on the joined batch, the FFNs per half
- the qkvz of A for the next layer starts before the FFN of B
- the last layer runs in the normal loop, which selects the output rows

`src/llama-coreml-lin.mm` turns each projection into a start and a finish custom op. The Metal backend runs them
serially. `start` signals an MTLSharedEvent once the GPU has written the input. A worker thread then converts the input
to FP16 in an IOSurface and runs the programs, one per output channel range concurrently, so both ANEs of an Ultra are
used. The worker converts the outputs back to F32 itself, which avoids GPU casts that cost about 115 ms per 2048-token
pass. `finish` makes the GPU wait for the worker's event.

The path applies to single-sequence prompt batches whose halves hold 256 tokens up to the exported rows, without
LoRA adapters or layer-input embeddings. Anything else, including a missing program, keeps the normal graph.

## Results

M3 Ultra, `Qwen4-35B-A3B-Q4_K_M`, real text, ubatch 2048, FA on, against the same build on Metal alone:

| Prompt | Metal | ANE halves | Speedup |
| --- | --- | --- | --- |
| 2048 tokens | 1071 ms (1912 t/s) | 937 ms (2186 t/s) | +14.5% |
| 8192 tokens | 4561 ms (1796 t/s) | 4039 ms (2028 t/s) | +12.9% |
| 16384 tokens | 9341 ms (1754 t/s) | 8304 ms (1973 t/s) | +12.5% |

Against CPU logits (`llama-perplexity -c 2048 --chunks 4`):

| | Mean KLD | Same top token | PPL |
| --- | --- | --- | --- |
| Metal | 0.0137 | 95.8% | 4.054 |
| ANE halves | 0.0162 | 95.5% | 4.072 |
| CPU | | | 4.077 |

With the projections removed from the graph entirely, the same pass takes about 877 ms, so the ANE path runs about
60 ms above that floor.

## Limits

- Prefill only, and only with ubatch 2048 for the exported 1024-row programs: the llama-server default of 512 needs
  256-row programs.
- The full-attention projections and the shared expert stay on Metal.
- The programs are exported offline with Python. The Core ML FFN sidecar's in-process exporter and cache are not used yet.
