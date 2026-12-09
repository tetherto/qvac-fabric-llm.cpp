# Qwen4exp prefill: ANE projections in token halves (experimental)

Experimental Core ML path for Qwen4exp (Qwen4-35B-A3B) prompt processing on Apple Silicon: the Neural Engine computes the
dense projections of the gated delta-net (GDN) layers and the shared experts while Metal runs the rest of the graph. It is off unless
`LLAMA_COREML_LIN_DIR` points to exported programs, and it only exists in builds with `-DLLAMA_COREML=ON`.

## Usage

Export the programs once per model (coremltools 9, macOS 15 or later). `--rows` is half of the ubatch:

```sh
G=Qwen4-35B-A3B-Q4_K_M.gguf
python scripts/coreml-lin-export.py $G lin --tag qkvz  --tensor attn_qkv_gate --rows 1024 --programs 2
python scripts/coreml-lin-export.py $G lin --tag out   --tensor ssm_out       --rows 1024 --programs 1
python scripts/coreml-lin-export.py $G lin --tag shexp --tensor shexp         --rows 1024 --programs 1 --layers $(seq -s, 1 38)
```

Then run any tool with `LLAMA_COREML_LIN_DIR=lin` and `-ub 2048`. The programs hold int8 weights, about 1.1 GB for this
model, and load in a few seconds (longer on the first run, while Core ML compiles them for the ANE).

The process can keep about 128 ANE programs loaded. Beyond that, Core ML logs "ANE model load has failed ... re-compile"
and reloads programs during inference, which costs more than the ANE saves (160 programs: 1582 ms instead of 900). The
commands above load 60 + 30 + 38 = 128: the shared expert of layer 0 stays on Metal, and the last layer never uses the
ANE. Without the shared expert, `out` with 2 programs is about 10 ms faster.

## How it works

A single ANE call costs about 3 ms of fixed latency, and the ANE powers down after 2-3 ms idle. Splitting a projection
by channels between Metal and the ANE inside one layer therefore loses: Metal waits for the ANE. The path instead
splits the prompt into two halves A and B and builds the layers so that there is always independent GPU work while the
ANE runs:

- per GDN layer, the ANE computes qkvz and the output projection of each half; the conv window and the recurrent state
  carry from A to B
- the full-attention and PLE layers run on the joined batch, the FFNs per half
- with a program, the gated shared expert of each half runs on the ANE while the GPU runs the routed experts
- the qkvz of A for the next layer starts before the FFN of B
- the last layer runs in the normal loop, which selects the output rows

`src/llama-coreml-lin.mm` turns each projection into a start and a finish custom op. The Metal backend runs them
serially. `start` signals an MTLSharedEvent once the GPU has written the input. A worker thread then converts the input
to FP16 in an IOSurface and runs the programs, one per output channel range concurrently, so both ANEs of an Ultra are
used. The worker converts the outputs back to F32 itself, which avoids GPU casts that cost about 115 ms per 2048-token
pass. `finish` makes the GPU wait for the worker's event.

With the 1024-row programs, single-sequence prompt batches of 1792 to 2048 tokens use the ANE. Shorter tails run on Metal. On M3 Ultra with #685, Metal was faster at 1536 tokens and the ANE was faster at 1792. For odd lengths the second half takes the extra token and continues the first half's conv and recurrent state.

Other exports use equal halves of at least 256 tokens that fit the exported rows. LoRA adapters, layer-input embeddings, or a missing required projection use the normal graph.

## Results

M3 Ultra, `Qwen4-35B-A3B-Q4_K_M`, real text, ubatch 2048, FA on, against the same build on Metal alone (`temp-12429`):

| Prompt | Metal | ANE halves | Speedup |
| --- | --- | --- | --- |
| 2048 tokens | 1135 ms (1804 t/s) | 971 ms (2109 t/s) | +16.9% |
| 8192 tokens | 4821 ms (1699 t/s) | 4179 ms (1960 t/s) | +15.4% |

With the Metal changes of #685, the same programs take 2048 tokens from 1071 to 901 ms (+18.9%) and 8192 tokens from 4557 to 3911 ms (+16.5%). Of that, the shared experts give 36 ms at 2048 tokens and 124 ms at 8192 tokens; qkvz and the output projections give the rest.

Against CPU logits (`llama-perplexity -c 2048 --chunks 4`):

| | Mean KLD | Same top token | PPL |
| --- | --- | --- | --- |
| Metal | 0.0152 | 95.9% | 4.061 |
| ANE halves | 0.0168 | 95.1% | 4.064 |
| CPU | | | 4.077 |

## Limits

- Prefill only, and only with ubatch 2048. Smaller ubatches lose: halves of 256 tokens make the GPU work, mostly the
  routed experts, 400 ms slower per 2048 tokens (with #685, ubatch 512: 1305 ms on Metal, 1521 ms with 256-row programs), and
  ubatch 1024 with the qkvz and output programs takes 1201 ms against 1138 ms. On Metal alone this model is also fastest at
  ubatch 2048.
- The full-attention projections stay on Metal: on the ANE they saved under 5 ms, since half B's call has no GPU work
  to overlap until the attention runs on the joined batch.
- The programs are exported offline with Python. The Core ML FFN sidecar's in-process exporter and cache are not used yet.
