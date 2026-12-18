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
python scripts/coreml-lin-export.py $G lin --tag shexp --tensor shexp         --rows 1024 --programs 1 --layers "$(jot -s, 38 1)"
```

Use a fresh output directory for each GGUF. Re-export all three groups if your manifest predates weight digests.
Each entry contains a SHA-256 digest of the source tensors with their types and shapes. The runtime checks all entries
against the loaded tensors before opening any programs. A missing digest or mismatch selects the normal graph.
Keep the manifest and programs together. This check assumes a trusted export directory and does not authenticate the compiled files.

Then run any tool with `LLAMA_COREML_LIN_DIR=lin` and `-ub 2048`. The context reads the manifest header at startup.
The first eligible prompt batch triggers weight verification and program loading. Short prompts skip both.
The default programs hold about 1.1 GB of int8 weights for this model. The initial ANE compilation adds to first-use latency.

The process can keep about 128 ANE programs loaded. Beyond that, Core ML logs "ANE model load has failed ... re-compile"
and reloads programs during inference, which costs more than the ANE saves (160 programs: 1582 ms instead of 900). The
commands above load 60 + 30 + 38 = 128: the shared expert of layer 0 stays on Metal, and the last layer never uses the
ANE. On the part 21 Metal stack the full 128-program configuration was fastest among the three tested below.

## Adaptive microbatches

For a mix of prompt lengths, use a parent directory with subdirectories named by row count. A manifest directly in the parent selects the original single-export behavior.

```sh
for rows in 1024 2048 4096; do
    dir=lin-adaptive/$rows
    python scripts/coreml-lin-export.py "$G" "$dir" --tag qkvz  --tensor attn_qkv_gate --rows "$rows" --programs 2
    python scripts/coreml-lin-export.py "$G" "$dir" --tag out   --tensor ssm_out       --rows "$rows" --programs 1
    python scripts/coreml-lin-export.py "$G" "$dir" --tag shexp --tensor shexp         --rows "$rows" --programs 1 --layers "$(jot -s, 38 1)"
done
LLAMA_COREML_LIN_DIR=lin-adaptive llama-server -m "$G" -ngl 99 -fa on -np 1 -c 12288 -b 8192 -ub 8192
```

The first eligible microbatch selects one export for the lifetime of the context. Only that export is verified and loaded. This keeps the program count within the ANE limit and avoids loading a new set on every size change.

| First eligible microbatch (tokens) | Preferred rows per call | Subsequent microbatches eligible for this set (tokens) |
| ---: | ---: | ---: |
| 1792-2048 | 1024 | 1792-8192 |
| 2049-4096 | 2048 | 2048-8192 |
| 4097-8192 | 4096 | 4096-8192 |

If a preferred size is absent, the runtime tries the largest smaller export. If none fits, the microbatch runs on Metal. A load failure also sends that microbatch to Metal and disables the failed size for that context.

For each subsequent microbatch, the graph checks the actual token count, including the final prompt tail. Shorter batches than the selected minimum and batches over 8192 tokens stay on Metal. Larger eligible batches reuse the loaded programs in chunks within each half. For example, an 8192-token microbatch with the 1024-row export runs four calls per half for each projection. Odd lengths give the second half one extra token.

For mixed workloads with frequent short prompts, putting only the 1024-row export in `lin-adaptive/1024` allows tiling up to 8192 tokens regardless of which prompt arrives first. For consistently long prompts, the 4096-row export avoids those extra calls. Increase both `-b` and `-ub` to allow large microbatches and account for the additional Metal buffer memory.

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
to FP16 in an IOSurface, runs the programs concurrently across output channel ranges and converts the outputs back to F32.
QKVZ has a dedicated serial queue so that output projections and shared experts can start while QKVZ is running. Each
queue owns its IOSurfaces and completion event. The GPU signals inputs in graph order, but the two queues can finish
out of order. `finish` waits for the event of the queue that owns the projection.

In single-export mode with 1024-row programs, single-sequence prompt batches of 1792 to 2048 tokens use the ANE. Shorter tails run on Metal. On M3 Ultra with #685, Metal was faster at 1536 tokens and the ANE was faster at 1792. For odd lengths the second half takes the extra token and continues the first half's conv and recurrent state.

Other single exports use equal halves of at least 256 tokens that fit the exported rows. LoRA adapters or a missing required projection use the normal graph.

## DFlash2

Use either layout with a matching drafter. For adaptive routing, use the parent directory and set both `-b` and `-ub` to 8192. For example, set `D` to the Inco Qwen4-35B-A3B DFlash2 Q8_0 GGUF and run

```sh
LLAMA_COREML_LIN_DIR=lin llama-server -m "$G" -md "$D" -ngl 99 -ngld 99 -fa on -np 1 -c 12288 -b 2048 -ub 2048 \
    --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-n-auto
```

The server detects DFlash2 from the draft model. The target exports the requested layer inputs in prompt order.
For stream means it captures the residual before PLE. For mixer inputs it captures the attention input after PLE.
During deferred GDN prefill, half B replays the pending rows recorded by A and writes its own pending rows back
to the original slot. The next step can then verify or reject draft tokens on Metal as usual.

The split path needs a single sequence, one active recurrent cell and a final full-attention layer.
Snapshot-based rollback (`LLAMA_GDN_DEFERRED=0`), ragged batches and tree verification use the normal graph.
Use `-lv 4` to check for both `Core ML linear executing` and `draft-dflash2` in the server log.


## M3 Ultra results on the Metal stack

Base: Qwen4 Metal part 21 (#763, `2a50806d9c`). Model: Unsloth Qwen4-35B-A3B-UD-Q4_K_M. Pass the first shard to the exporter for this model because it contains all the requested tensors.

The following timing comparison predates the weight check and deferred loading. One Release binary ran all three configurations. The one-queue control routed all programs through the same worker.
The benchmark used a fixed tokenized prompt from the repository documentation, full GPU offload, flash attention,
one sequence, FP16 KV and `-b 2048 -ub 2048`. Each process warmed up once per length. The first pass ran Metal,
one queue and two queues. The second reversed the order. Throughputs are means of six timed samples in tokens/s.

| Tokens | Metal | Core ML one queue | Core ML two queues | Two queues vs Metal | Two vs one queue |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 | 2167.4 | 2398.3 | 2480.9 | +14.46% | +3.44% |
| 8192 | 2092.8 | 2304.0 | 2370.1 | +13.25% | +2.87% |

These are warm prefill measurements. Reuse the context to amortize program loading. Cached loading took 1.8-2.0 seconds per context. The first load in the configuration comparison took 18.6 seconds. Short sessions can be slower overall.

The initial 2048-token comparison averaged four timed runs per variant. GDN alone reached 2326 tokens/s with one output program per layer and 2361 with two. GDN with one output program plus shared experts reached 2405 tokens/s. The model uses two QKVZ programs per GDN layer in all three cases.

The one-queue and two-queue runs produced byte-identical final-token logits for 1793, 2048 and 8192 tokens in the warmup and one repeat. A separate four-chunk check of the 128-program configuration before the runtime lifetime and error-handling changes gave mean KL divergence 0.0483 and 94.23% top-token agreement against the Metal stack. The paired perplexities were 2.7534 with Core ML and 2.7633 with Metal. This small sample does not establish quality parity.

A later check with weight verification ran one continuous 16384-token documentation prompt in two contexts on the same
model. It scored the last 1024 targets in each 2048-token batch, 8192 positions total. Mean KL divergence from Metal
to Core ML was 0.03332, top-token agreement was 95.21%, and perplexity was 2.8001 on Metal and 2.7858 with Core ML.
This comparison does not cover other tasks or quants.

## Limits

- The default single export targets 1792-2048 tokens per microbatch. Decode and shorter tails stay on Metal. CPU layers, private Metal compute buffers and missing required programs disable this path.
- Programs belong to one inference context. Prediction failure or an event timeout fails the affected microbatch. Each shared expert runs only once, even when the Metal stack can compute it as a routed slot.
- The exporter requires Python and coremltools. Export and compilation time are excluded from prefill throughput.
