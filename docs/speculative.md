# Speculative Decoding

llama.cpp supports speculative decoding, a technique that can significantly accelerate token generation by predicting multiple tokens ahead of the main model.

[Speculative decoding](https://en.wikipedia.org/wiki/Transformer_(deep_learning)#Speculative_decoding) leverages the fact that computing n tokens in a batch (as in prompt processing) is more efficient than computing n sequentially (as in response generation). By generating draft tokens quickly and then verifying them with the target model in a single batch, this approach can achieve substantial speedups when the draft predictions are frequently correct.

## Implementations

The `llama-server` application supports several implementations of speculative decoding. An implementation with draft model can be mixed with an implementation without draft model.

### Draft Model (`draft`)

A much smaller model (called the _draft model_) generates drafts.
A draft model is the most used approach in speculative decoding.

### EAGLE-3 (`draft-eagle3`)

EAGLE-3 uses a small draft model that reads the target model's hidden states to predict the next tokens, so it
reaches higher acceptance than a standalone draft model of the same size. The draft is a one-layer transformer
trained for a specific target model; it shares the target model's tokenizer and, optionally, uses a reduced draft
vocabulary with its own `lm_head`, which is mapped back using a `d2t` table.

Convert the EAGLE-3 checkpoint with `--target-model-dir` so it inherits the target's tokenizer and the layer
indices to read. Both the SpecForge `LlamaForCausalLMEagle3` and the vLLM/AngelSlim `Eagle3LlamaForCausalLM`
checkpoint formats are supported (for example [`AngelSlim/Qwen3-4B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3)
for `Qwen/Qwen3-4B`):

```bash
python convert_hf_to_gguf.py AngelSlim/Qwen3-4B_eagle3 \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-eagle3.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-eagle3.gguf --spec-type draft-eagle3
```

Supported EAGLE-3 draft models include:

- [yuhuili/EAGLE3-LLaMA3.1-Instruct-8B](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.1-Instruct-8B)
- [yuhuili/EAGLE3-LLaMA3.3-Instruct-70B](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.3-Instruct-70B)
- [RedHatAI/gemma-4-31B-it-speculator.eagle3](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.eagle3)
- [RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3)
- [Tengyunw/qwen3_8b_eagle3](https://huggingface.co/Tengyunw/qwen3_8b_eagle3)
- [Tengyunw/qwen3_30b_moe_eagle3](https://huggingface.co/Tengyunw/qwen3_30b_moe_eagle3)
- [AngelSlim/Qwen3-1.7B_eagle3](https://huggingface.co/AngelSlim/Qwen3-1.7B_eagle3)
- [AngelSlim/Qwen3-4B_eagle3](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3)
- [AngelSlim/Qwen3-8B_eagle3](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3)
- [AngelSlim/Qwen3-14B_eagle3](https://huggingface.co/AngelSlim/Qwen3-14B_eagle3)
- [AngelSlim/Qwen3-32B_eagle3](https://huggingface.co/AngelSlim/Qwen3-32B_eagle3)
- [AngelSlim/Qwen3-a3B_eagle3](https://huggingface.co/AngelSlim/Qwen3-a3B_eagle3)
- [RedHatAI/gpt-oss-20b-speculator.eagle3](https://huggingface.co/RedHatAI/gpt-oss-20b-speculator.eagle3)
- [lmsys/EAGLE3-gpt-oss-120b-bf16](https://huggingface.co/lmsys/EAGLE3-gpt-oss-120b-bf16)
- [nvidia/gpt-oss-120b-Eagle3-long-context](https://huggingface.co/nvidia/gpt-oss-120b-Eagle3-long-context)

For the full and up-to-date list of supported models, see #18039.

### DFlash (`draft-dflash`)

DFlash produces an entire block of draft tokens in a single forward pass (block diffusion) and
injects the target model's hidden states into the draft model's attention, instead of drafting one
token at a time. This keeps the draft model small while making drafting GPU-friendly. Unlike EAGLE-3
(a single-layer autoregressive draft), the DFlash draft uses several transformer layers but emits a
whole block per draft step.

The draft is a small block-diffusion model trained for a specific target (for example
`z-lab/Qwen3-4B-DFlash` for `Qwen/Qwen3-4B`). Convert it with `--target-model-dir` so it inherits the
target's tokenizer and token embeddings:

```bash
python convert_hf_to_gguf.py z-lab/Qwen3-4B-DFlash \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-DFlash.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-DFlash.gguf \
    --spec-type draft-dflash --spec-draft-n-max 15 -fa on --jinja
```

By default the draft maximum is 3 tokens and the minimum is 0. `draft-dflash`, `draft-dflash2` and `draft-lilicorr` default to at most 5 drafts, except for the greedy DFlash2 policy below. A DSpark draft keeps 3, also under `draft-dflash`. A DFlash block reserves one position for the anchor.

With a greedy DFlash2 drafter, leave the width options unset to use the trained block minus its anchor, up to 7 drafts. The inferred maximum shrinks to fit one draft decode if there is room for at least one draft and the requested minimum. An explicit maximum is still clamped to the trained width, but not to the batch capacity: if the block does not fit, speculative setup fails.
Setting `--spec-draft-n-max`, `--spec-draft-p-min`, `--spec-draft-p-cum-min`, `--spec-draft-n-short`, either form of the server's `--spec-draft-n-auto`, or their environment variables disables this inference, even if the value is zero. Probabilistic DFlash2 and DSpine also keep the 5-token default.
When the width is inferred, `llama-server` and the local server started by `llama-cli` pick the length per step. Callers without a per-step policy, such as `llama-speculative-simple`, instead stop each draft as with `--spec-draft-p-cum-min 0.5`.

With `-np` greater than 1, DFlash and DSpark use one KV stream for the draft even if the target uses separate streams. DFlash2 can fill one draft ubatch with target features from several slots. Its draft blocks are decoded in whole groups that fit `--spec-draft-n-ubatch`; raise `--batch-size` too if it is smaller. DSpine requires all slots' blocks to fit at once (see below).

DFlash2, DSpark and LiliCorr drafts are DFlash backbones with a head on the block, and the head is read from the draft model.
`draft-dflash` runs each of them with the driver of its head.
The other spec types must match the head of the draft model: `draft-dspark` needs the Markov head, `draft-dflash2` the candidate selector and `draft-lilicorr` the candidate scorer. On a mismatch, speculative decoding is not initialized.
Without `--spec-type`, the type is detected from the draft model.

Inkling 2 DFlash2 drafters (for example `incoai/Inkling-2-Mini-DFlash2`) convert the same way against a local Inkling 2 checkpoint.
With `tokenizer.ggml.pre = inkling2`, a whole pre-tokenized word found in the vocabulary is one token even if the BPE merges would split it. Existing GGUFs with this tag need no reconversion for this behavior.
The drafter reads the hidden states of target layer visits (loop passes counted, the last one is the final norm output), which the GGUF stores as `target_visits`, and takes the target's normalized token embeddings:

```bash
python convert_hf_to_gguf.py incoai/Inkling-2-Mini-DFlash2 \
    --target-model-dir /path/to/Inkling-2-Mini --outtype q8_0 --outfile Inkling-2-Mini-DFlash2-Q8_0.gguf

llama-server -m Inkling-2-Mini.gguf -md Inkling-2-Mini-DFlash2-Q8_0.gguf \
    --spec-type draft-dflash -fa on --jinja
```

DFlash2 GGUFs can specify `dflash.selector_softcap_mode` as `after_correction` or `before_correction`. If `dflash.selector_softcap_after_correction` is also present, the two must agree or the model will not load. The predecessor and successor codebooks may each have padding rows beyond the vocabulary, including in split GGUFs; the drafter never proposes those rows.

A DFlash2 drafter can propose tokens from part of the vocabulary only.
`--spec-draft-vocab` takes ascending, disjoint `[begin, end)` token id ranges. The drafter computes its output head over those rows only, and the target still verifies over the full vocabulary, so the output is unchanged.
Tokens outside the ranges are never drafted, which can lower acceptance for text that uses them.
Each range adds a mat-mul and a concat to the draft graph, so a few wide ranges cost less than many narrow ones.
The ranges have no effect when the draft output head has a LoRA adapter or a Hadamard rotation, or when the loader stores it in a repacked or split buffer type, such as `CPU_REPACK` for a quantized head on the CPU. The drafter then uses the full vocabulary.
Invalid ranges, ranges that cover fewer tokens than the drafter's selector top-k, a speculative type other than `draft-dflash`, or a drafter that is not DFlash2 or has a reduced (d2t) vocabulary stop the speculative setup with an error.
For the Qwen3.8 DFlash2 drafter, `0:98304,248032:248320` keeps the first 98304 tokens and the special tokens at the end of the vocabulary:

```bash
llama-server -m Qwen3.8-27B.gguf -md Qwen3.8-27B-DFlash2.gguf \
    --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-vocab 0:98304,248032:248320 -fa on --jinja
```

A DFlash2 drafter that borrows the target's output head can rank the vocabulary with a coarse copy of that head.
`--spec-draft-head-shortlist` makes a Q2_K copy of the head's vocabulary rows when the speculative setup starts, in a buffer of the head's own type (144 MiB for the 200058 x 2304 head of Inkling 2 Mini).
Plain F32 heads are supported. `--fit` counts the copy on the device holding the target head, even when the draft is on a different device. The setup log reports the copy size, time and thread count; if allocation or worker startup fails, it warns and drafting continues with the exact head.
Each draft step then takes the 64 rows with the largest Q2_K logits per block position, rescores only those rows with the exact head, and passes the best of them to the selector.
For a Q8_0 head the step reads about a third of the head's bytes, and its candidates are the full head's, up to rounding, whenever those are among the 64.
Draft batches with more than 32 rows, a selector top-k greater than 64, draft logits requested by the caller, a draft vocabulary (`--spec-draft-vocab`), a negative logit scale, and a head with a LoRA adapter or a Hadamard rotation do not use the shortlist.
A drafter with its own head or a reduced (d2t) vocabulary, a DSpine draft, a vocabulary of fewer than 64 tokens, and a target head in a repacked or row-split buffer, with per-row scales, of a type that cannot be converted to float, or with rows that are not a multiple of 256 values stop the speculative setup with an error.

[DSpine](https://github.com/Tencent/DSpine) drafts are DFlash drafts with a code bridge, for example `tencent/Qwen3-8B-DSpine-b16` for `Qwen/Qwen3-8B` and `tencent/Qwen3.8-27B-DSpine-b16` for `Qwen/Qwen3.8-27B`.
They are detected from the checkpoint and use the same `draft-dflash` type.
Each draft layer passes a code of the previous block position's token to the next position, and the draft rescores its top-k candidates per position (16 in both checkpoints) with the exact predecessor token.

```bash
python convert_hf_to_gguf.py tencent/Qwen3-8B-DSpine-b16 \
    --target-model-dir Qwen/Qwen3-8B --outtype bf16 --outfile Qwen3-8B-DSpine.gguf

llama-server -m Qwen3-8B.gguf -md Qwen3-8B-DSpine.gguf \
    --spec-type draft-dflash --spec-draft-n-max 15 -fa on --jinja
```

A DSpine draft can be quantized. Keep the codebook in bf16, because the draft only reads its rows:

```bash
llama-quantize --tensor-type dspine_codebook=bf16 Qwen3-8B-DSpine.gguf Qwen3-8B-DSpine-Q6_K.gguf q6_K
```

The draft ubatch (`--spec-draft-n-ubatch`, default `--ubatch-size`) must hold one block per parallel sequence, that is `-np * (--spec-draft-n-max + 1)` tokens.
`--spec-draft-vocab` is for DFlash2 drafters only and stops the speculative setup with an error for a DSpine draft.
The draft reads rows of the target output head directly, so a head in a repacked or row-split buffer stops the draft context with an error.
Load the target with `--no-repack` and without `-sm row` in that case.

The verify cost of a step can jump with the number of drafted tokens, for example on Metal past 8 rows.
With a lattice drafter (DFlash2, DSpine or LiliCorr), `--spec-draft-n-short N` keeps only the first N drafts of a step unless the full draft pays for its cost.
Other drafters reject the option, and N must be 0 or at least `--spec-draft-n-min`.
The rule applies to greedy lattice drafts only and does not shorten a DFlash2 draft sampled with `--spec-draft-sampling probabilistic`.
It decides from transitions past the drafts it keeps, so a sampled draft would no longer follow the distribution that the target's rejection test assumes, and the setup warns when both are set.
The expected accepted tokens come from the lattice's own transition probabilities, and `--spec-draft-long-cost R` is the time of a step with more than N drafts relative to a step with N drafts.
The rule uses the same R for every path longer than N, including one that `--spec-draft-p-min` stops before `--spec-draft-n-max`, so set N where the verify cost jumps, for example 7 on Metal.
Take R from two runs, one with `--spec-draft-n-max` at each value.
Every step still decodes the full draft block, so compare the result with `--spec-draft-n-max N` alone.

`--spec-draft-p-min P` stops a lattice draft at the first transition whose own probability is below P.
`--spec-draft-p-cum-min P` stops it before the token that takes the product of the transition probabilities so far below P, the lattice's estimate that the target accepts every draft up to that token.
P must be a finite number in `[0, 1]`; 0 disables the cumulative cut. At startup, the DFlash settings log shows `p_cum_min` alongside `n_max`, `n_min` and `p_min`.
Like `--spec-draft-n-short`, it needs a lattice drafter and applies to greedy drafts only, and the setup warns when it is set with `--spec-draft-sampling probabilistic`.
On Inkling 2 Mini with its DFlash2 drafter on Vulkan (Strix Halo), `--spec-draft-p-cum-min 0.5` decoded 3% faster than `--spec-draft-p-min 0.7`.

`--spec-draft-n-auto` makes the server pick one draft length per step for all generating slots, from the measured time of a step at each row count.
With a greedy lattice drafter it picks after drafting, using the drafts' transition probabilities calibrated against observed acceptance.
Until steps at two row counts have been timed, it uses the longest prefix that any draft would keep at `--spec-draft-p-cum-min 0.5`. After that it chooses the length whose expected tokens minus the long-run tokens per second times the step's time is largest.
Without a lattice drafter, the server picks before drafting from acceptance per position. It also uses acceptance per position if any draft lacks probabilities, for example a sampled draft. The `draft length per step: picked ...` INFO line identifies the configured policy.
Slots verify up to the common length. A finishing slot can draft past its remaining output budget to keep the batch widths equal, but its response still stops at `n_predict`.
Per-slot cuts such as `--spec-draft-p-cum-min` give the slots different lengths, and a target with recurrent layers (for example Inkling 2) then runs one verify forward per length instead of one for the batch.

See:

- #22105

### DFlash2 (`draft-dflash2`)

[DFlash2](https://inco.ai/blog/dflash2/) adds a local convolution to the DFlash layers and a _candidate selector_ on the block.

DFlash2 drafts convert like DFlash drafts, with `--target-model-dir`:

```bash
python convert_hf_to_gguf.py <dflash2-draft-dir> \
    --target-model-dir <target-model-dir> --outtype bf16 --outfile DFlash2.gguf

llama-server -m target.gguf -md DFlash2.gguf \
    --spec-type draft-dflash2 -fa on --jinja
```

Reconvert older DFlash2 GGUFs for image or video inputs; the draft needs the target's M-RoPE metadata.

`--spec-draft-p-min P` truncates the draft at the first step whose selector probability falls below `P`.

With `--spec-draft-sampling probabilistic`, the draft samples the path at the request's temperature
and the target verifies it by rejection sampling.

See:

- #27816, #30663

#### Qwen4-35B-A3B

Convert the original [RadixArk DFlash2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) using only the Qwen4 configuration and tokenizer from the target repository. Use a matching [Qwen4-35B-A3B GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) for inference.

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
    --local-dir qwen4-dflash2-hf
hf download Qwen/Qwen4-35B-A3B config.json generation_config.json tokenizer_config.json \
    tokenizer-compat/chat_template.jinja tokenizer-compat/merges.txt tokenizer-compat/tokenizer.json \
    tokenizer-compat/tokenizer_config.json tokenizer-compat/vocab.json \
    --local-dir qwen4-target-meta
python convert_hf_to_gguf.py qwen4-dflash2-hf \
    --target-model-dir qwen4-target-meta --outtype bf16 --outfile Qwen4-35B-A3B-DFlash2-BF16.gguf

llama-server -m Qwen4-35B-A3B-Q6_K.gguf -md Qwen4-35B-A3B-DFlash2-BF16.gguf \
    --spec-type draft-dflash2 --spec-draft-n-max 5 -fa on --jinja
```

The converter also supports `--outtype q8_0` for this draft. The RadixArk checkpoint lists layers 19, 23, 27, 31 and 35. DFlash2 reads the mixed attention inputs of the following blocks (20, 24, 28, 32 and 36). Regular Qwen4 layer-input capture returns the mean of the residual streams.

### DSpark (`draft-dspark`)

[DSpark](https://arxiv.org/pdf/2607.05147) extends DFlash with a semi-autoregressive _Markov head_: the draft still emits a whole
block per forward pass, but each block position's logits are biased by a low-rank term keyed on
the previous token, chained in-graph across the block. This keeps drafting at one decode per
block while recovering some of the left-to-right signal that pure block diffusion loses.

The draft is a small DeepSpec checkpoint trained for a specific target (for example
[`deepseek-ai/dspark_qwen3_4b_block7`](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7)
for `Qwen/Qwen3-4B`). Convert it with `--target-model-dir` so it inherits the target's tokenizer
and token embeddings:

```bash
python convert_hf_to_gguf.py deepseek-ai/dspark_qwen3_4b_block7 \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-DSpark.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-DSpark.gguf \
    --spec-type draft-dspark --spec-draft-n-max 7 -fa on --jinja
```

`--spec-draft-n-max` is clamped to the draft model's trained block size.

`--spec-draft-p-min P` truncates each drafted block at the first position whose predicted
acceptance (from the draft's confidence head) falls below `P` (default 0 = disabled).
Values above 0 require a draft with a confidence head.

Inkling 2 ships its DSpark drafter as `mtp.safetensors` in the model directory. Export it from a local
checkpoint with `--dspark`; the converter also reads the target's lm head and embedding norm from there:

```bash
python convert_hf_to_gguf.py /path/to/Inkling-2-Mini --dspark --outtype bf16 --outfile Inkling-2-Mini-DSpark.gguf

llama-server -m Inkling-2-Mini.gguf -md Inkling-2-Mini-DSpark.gguf \
    --spec-type draft-dspark --spec-draft-n-max 3 -fa on --jinja
```

The Inkling 2 drafter supports `--spec-draft-sampling probabilistic`:
at a positive request temperature, each drawn token conditions the next one, and the target verifies the draft by
rejection sampling.

Currently drafts with a Qwen3 backbone and the Inkling 2 drafter are supported; support for other backbones
(e.g. Gemma4) is planned.

DSpark drafts exported in the [speculators](https://github.com/vllm-project/speculators) format
(for example [`RedHatAI/gemma-4-31B-it-speculator.dspark`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dspark))
convert the same way.

See:

- #25173

### LiliCorr (`draft-lilicorr`)

[LiliCorr](https://arxiv.org/pdf/2608.20530) puts a _candidate scorer_ on the DFlash block: a small transformer over the top-k candidates
of each block position, conditioned on the target's hidden state at the last position, scores the paths through the block like the DFlash2 selector.

LiliCorr drafts (`LiLiCorrDraftModel`) convert with `--target-model-dir`:

```bash
python convert_hf_to_gguf.py <lilicorr-draft-dir> \
    --target-model-dir <target-model-dir> --outtype bf16 --outfile LiliCorr.gguf

llama-server -m target.gguf -md LiliCorr.gguf --spec-type draft-lilicorr -fa on --jinja
```

`--spec-draft-p-min P` truncates the draft at the first step whose scorer probability falls below `P`.

See:

- #30506

### n-gram Cache (`ngram-cache`)

An n-gram is a sequence of n tokens. The n-gram cache implementation maintains statistics about short n-gram sequences.
A draft is computed using probabilities derived from these statistics. External statistics can also be loaded from files for improved accuracy.

See:

- #5479, #6828, #6848

### n-gram Map (`ngram-simple`, `ngram-map-*`)

These implementations search the token history for patterns and use matching sequences as draft candidates.
They require no additional model but rely on patterns that have already appeared in the generated text.
An example to use this approach can be the rewriting of source code by a LLM.

#### n-gram Map (`ngram-simple`)

This implementation looks for the last n-gram in history that matches the current n-gram and creates a draft using the m tokens following the matched n-gram. It is the simplest self-speculative approach with minimal overhead.

```
llama-server [...] --spec-type ngram-simple --spec-draft-n-max 64
```

#### n-gram Map Key (`ngram-map-k`)

This implementation looks for the current n-gram of size n (called the _key_) in the token history. If the key n-gram is followed by the same m tokens (called the _mgram_) multiple times, it creates a draft using these m tokens. This approach requires a minimum number of occurrences (argument `--spec-ngram-map-k-min-hits`, default is 1) before generating drafts.

The number of accepted tokens is stored for each used n-gram.

**Example:**
```
llama-server [...] --spec-type ngram-map-k --spec-draft-n-max 64
```

#### n-gram Map Key-4-Values (`ngram-map-k4v`)

This experimental implementation looks for the current n-gram of size n (called the _key_) in the token history. For each key, up to four _values_ (n-grams of size m, called _mgrams_) are tracked. An internal statistic counts the occurrences of each mgram after the key n-gram. If one mgram is significantly more frequent than the others, it is used as the draft.

The number of accepted tokens is stored for each used n-gram.

**Example:** Server options to be used if there are a lot of longer repetitions.
```
llama-server [...] --spec-type ngram-map-k4v --spec-ngram-map-k4v-size-n 8 --spec-ngram-map-k4v-size-m 8 --spec-ngram-map-k4v-min-hits 2 --spec-draft-n-max 64
```

### n-gram Mod (`ngram-mod`)

Add basic ngram hasher for speculative decoding:

- For each ngram, compute a hash using LCG
- For each computed hash, store the next token
- During speculation, iteratively compute the rolling hash of the last n tokens and pick the next token from the storage

Some characteristics:

- Lightweight (~16 MB)
- Constant memory and complexity
- Can generate variable draft lengths (i.e. m is not fixed)

Currently, a single hash pool is shared across all server slots, so different requests can benefit from each other.

**Sample usage:**

```
# notes:
# - small `n` are not recommended
# - MoEs require long drafts
# - dense models: can reduce `--spec-ngram-mod-n-min` and `--spec-ngram-mod-n-max`

llama-server ... --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
```

Applications:

- Iterating over a block of text/code (e.g. in [llama.vim](https://github.com/ggml-org/llama.vim))
- Reasoning models (when they have to repeat their thinking in the final answer)
- Summarization

Example Video:

- See #19164

### Differences between ngram-simple, ngram-map and ngram-mod

- ngram-simple looks for a previous matching n-gram and inserts the following m-gram.
- ngram-map-k looks for a previous matching n-gram and inserts the following m-gram but uses an internal hash-map of n-grams in the current context window.
- ngram-mod uses a hash pool which is shared across all server slots. The hash pool is a map from n-gram hash to the next token (not the next m-gram as in ngram-map).

## Command-Line Options

If a draft model is combined with a draftless decoding the draftless decoding has higher precedence.

The compatibility variables `LLAMA_ARG_NO_SPEC_DRAFT_HEAD_SHORTLIST` and, on the server, `LLAMA_ARG_NO_SPEC_DRAFT_N_AUTO` turn off the corresponding option whenever they are present, regardless of their value. They take precedence over the positive environment variables, but an explicit command-line flag takes precedence over both.

### Backend Sampling

Use `--backend-sampling` to run supported target-model samplers on the model backend. Draft-model sampling uses the backend by default and can be controlled with `--spec-draft-backend-sampling` and `--no-spec-draft-backend-sampling`.

Unsupported samplers and device layouts fall back to CPU sampling. Tensor split mode does not support backend sampling. A fixed seed produces repeatable random draws, but stochastic CPU and backend sampling can still select different tokens because floating-point operations can differ between implementations and devices. Use greedy sampling when exact output matching is required.

### Synthetic Acceptance

`llama-server` and `llama-cli` can replace normal speculative verification with synthetic decisions for benchmarking. The generated output is not valid model output because accepted draft tokens do not have to match the target model.

Use exactly one of these options:

- `--spec-synth-rates P0,P1,...` sets unconditional per-position acceptance probabilities. Entry `i` is the probability that the first `i+1` draft tokens are all accepted. The number of entries must match the effective maximum draft length. Values must be finite, within `[0, 1]`, and monotonically non-increasing.
- `--spec-synth-len L` sets the target mean acceptance length, including the target token. For `K` maximum draft tokens, `L` must be within `[1, K+1]`. The server finds a constant conditional probability `p` such that `p + p^2 + ... + p^K = L - 1`, then uses unconditional rates `[p, p^2, ..., p^K]`.

For example, without a draft width option `draft-dflash`, `draft-dflash2` and `draft-lilicorr` have an effective maximum of 5, so they take 5 rates or `L` in `[1, 6]`. A DSpark draft keeps 3, also under `draft-dflash`, so it takes 3 rates or `L` in `[1, 4]`. A greedy DFlash2 drafter with an inferred maximum of 7 takes 7 rates or `L` in `[1, 8]`, even when a particular step uses fewer drafts.

### General Speculative Parameters

```
--spec-type [none|draft-simple|draft-eagle3|draft-dflash|draft-dflash2|draft-dspark|draft-lilicorr|draft-mtp|ngram-cache|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod]
                                        comma-separated list of types of speculative decoding to use
                                        (default: none)
                                        (env: LLAMA_ARG_SPEC_TYPE)
--spec-default                          use default speculative decoding config
                                        (enables ngram-mod)
```

### Draft Model Parameters

```
--spec-draft-model, -md, --model-draft  FNAME
                                        draft model for speculative decoding (default: unused)
                                        (env: LLAMA_ARG_SPEC_DRAFT_MODEL)
--spec-draft-hf, -hfd, -hfrd, --hf-repo-draft  <user>/<model>[:quant]
                                        HuggingFace repository for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_HF_REPO)
--spec-draft-n-max                      N
                                        number of tokens to draft for speculative decoding (default: 3, 5 with --spec-type draft-dflash, draft-dflash2 or draft-lilicorr,
                                        up to 7 with a greedy DFlash2 drafter and no other draft width option)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MAX)
--spec-draft-n-min                      N
                                        minimum number of draft tokens to use for speculative decoding; greedy drafts only, a draft sampled with
                                        --spec-draft-sampling probabilistic is kept at any length (default: 0)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MIN)
--spec-draft-n-ubatch                   N
                                        physical maximum batch size of the draft context, use a smaller value to spare VRAM (default: 0 - same as --n-ubatch)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_UBATCH)
--spec-draft-p-split, --draft-p-split   P
                                        speculative decoding split probability (default: 0.10)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_SPLIT)
--spec-draft-p-min, --draft-p-min       P
                                        minimum speculative decoding probability (greedy) (default: 0.00)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_MIN)
--spec-draft-p-cum-min                  P
                                        lattice drafters (DFlash2, DSpine, LiliCorr): stop a draft before the
                                        token that takes the product of its draft probabilities below P;
                                        greedy drafts only (default: 0.00, 0 = off)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_CUM_MIN)
--spec-draft-n-short                    N
                                        lattice drafters (DFlash2, DSpine, LiliCorr): keep only N drafts in a step unless the expected accepted tokens of
                                        the full draft pay for --spec-draft-long-cost; greedy drafts only, a DFlash2 draft sampled with
                                        --spec-draft-sampling probabilistic is never shortened (default: 0, 0 = off)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_SHORT)
--spec-draft-long-cost                  R
                                        time of a step with more than --spec-draft-n-short drafts relative to one with --spec-draft-n-short drafts
                                        (default: 1.00)
                                        (env: LLAMA_ARG_SPEC_DRAFT_LONG_COST)
--spec-draft-vocab                      B:E[,B:E...]
                                        token id ranges [B, E) a DFlash2 drafter may propose; the target still verifies over the full vocabulary
                                        (default: full vocabulary)
                                        (env: LLAMA_ARG_SPEC_DRAFT_VOCAB)
--spec-draft-head-shortlist, --no-spec-draft-head-shortlist
                                        a DFlash2 drafter that shares the target's head ranks the vocabulary with a Q2_K copy of the head
                                        (made at start-up) and rescores the best rows with the exact head (default: disabled)
                                        (env: LLAMA_ARG_SPEC_DRAFT_HEAD_SHORTLIST)
--spec-draft-ngl, -ngld, --gpu-layers-draft, --n-gpu-layers-draft  N
                                        max. number of draft model layers to store in VRAM, either an exact number, 'auto', or 'all' (default: auto)
                                        (env: LLAMA_ARG_N_GPU_LAYERS_DRAFT)
--spec-draft-device, -devd, --device-draft  <dev1,dev2,..>
                                        comma-separated list of devices to use for offloading the draft model
                                        (use --list-devices to see available devices)
```

### Draft Model CPU Scheduling Parameters

```
--spec-draft-threads, -td, --threads-draft  N
                                        number of CPU threads to use during generation
--spec-draft-threads-batch, -tbd, --threads-batch-draft  N
                                        number of threads to use during batch and prompt processing (default: same as --threads-draft)
--spec-draft-cpu-mask, -Cd, --cpu-mask-draft  M
                                        Draft model CPU affinity mask. Complements cpu-range-draft
--spec-draft-cpu-range, -Crd, --cpu-range-draft  lo-hi
                                        Ranges of CPUs for affinity. Complements --cpu-mask-draft
--spec-draft-cpu-strict, --cpu-strict-draft  <0|1>
                                        Use strict CPU placement for draft model (default: same as --cpu-strict)
--spec-draft-prio, --prio-draft  N
                                        set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime
--spec-draft-poll, --poll-draft  <0|1>
                                        Use polling to wait for draft model work (default: same as --poll)
--spec-draft-cpu-mask-batch, -Cbd, --cpu-mask-batch-draft  M
                                        Draft model CPU affinity mask for batch. Complements cpu-range-batch-draft
--spec-draft-cpu-range-batch, -Crbd, --cpu-range-batch-draft  lo-hi
                                        Ranges of CPUs for affinity for batch. Complements --cpu-mask-batch-draft
--spec-draft-cpu-strict-batch, --cpu-strict-batch-draft  <0|1>
                                        Use strict CPU placement for draft model batch (default: --cpu-strict-draft)
--spec-draft-prio-batch, --prio-batch-draft  N
                                        set draft process/thread priority for batch : 0-normal, 1-medium, 2-high, 3-realtime
--spec-draft-poll-batch, --poll-batch-draft  <0|1>
                                        Use polling to wait for draft model work for batch (default: --poll-draft)
```

### Draft Model KV Cache and Tensor Override Parameters

```
--spec-draft-type-k, -ctkd, --cache-type-k-draft  TYPE
                                        KV cache data type for K for the draft model
                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
                                        (env: LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K)
--spec-draft-type-v, -ctvd, --cache-type-v-draft  TYPE
                                        KV cache data type for V for the draft model
                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
                                        (env: LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V)
--spec-draft-override-tensor, -otd, --override-tensor-draft  <tensor name pattern>=<buffer type>,...
                                        override tensor buffer type for draft model
--spec-draft-cpu-moe, -cmoed, --cpu-moe-draft
                                        keep all Mixture of Experts (MoE) weights in the CPU for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_CPU_MOE)
--spec-draft-n-cpu-moe, --spec-draft-ncmoe, -ncmoed, --n-cpu-moe-draft  N
                                        keep the MoE weights of the first N layers in the CPU for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE)
```

### n-gram Mod Parameters

```
--spec-ngram-mod-n-match                N
                                        ngram-mod lookup length (default: 24)
--spec-ngram-mod-n-min                  N
                                        minimum number of ngram tokens to use for ngram-based speculative decoding (default: 48)
--spec-ngram-mod-n-max                  N
                                        maximum number of ngram tokens to use for ngram-based speculative decoding (default: 64)
```

### n-gram Simple Parameters

```
--spec-ngram-simple-size-n              N
                                        ngram size N for ngram-simple speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-simple-size-m              N
                                        ngram size M for ngram-simple speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-simple-min-hits            N
                                        minimum hits for ngram-simple speculative decoding (default: 1)
```

### n-gram Map Key Parameters

```
--spec-ngram-map-k-size-n               N
                                        ngram size N for ngram-map-k speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-map-k-size-m               N
                                        ngram size M for ngram-map-k speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-map-k-min-hits             N
                                        minimum hits for ngram-map-k speculative decoding (default: 1)
```

### n-gram Map Key-4-Values Parameters

```
--spec-ngram-map-k4v-size-n             N
                                        ngram size N for ngram-map-k4v speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-map-k4v-size-m             N
                                        ngram size M for ngram-map-k4v speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-map-k4v-min-hits           N
                                        minimum hits for ngram-map-k4v speculative decoding (default: 1)
```

### `--spec-type TYPE`

Specifies a comma-separated list of speculative decoding types to use.

| Type | Description |
|------|-------------|
| `none` | No speculative decoding (default) |
| `draft-simple` | Use a simple draft model for speculation |
| `draft-eagle3` | Use an EAGLE-3 draft model that reads the target's hidden states |
| `draft-dflash` | Use a DFlash block-diffusion draft model that emits a block per step (also DFlash2, DSpark and LiliCorr drafts, resolved from the model) |
| `draft-dflash2` | Use a DFlash2 draft model (DFlash + local convolution + candidate selector) |
| `draft-dspark` | Use a DSpark draft model (DFlash backbone + semi-autoregressive Markov head) |
| `draft-lilicorr` | Use a LiliCorr draft model (DFlash + candidate scorer conditioned on the target's hidden state) |
| `draft-mtp` | Use Multi Token Prediction (MTP) heads from the main model |
| `ngram-cache` | Use n-gram cache lookup |
| `ngram-simple` | Use simple n-gram pattern matching |
| `ngram-map-k` | Use n-gram pattern matching with n-gram-keys |
| `ngram-map-k4v` | Use n-gram pattern matching with n-gram-keys and up to four m-gram values (experimental) |
| `ngram-mod` | Use basic ngram hasher for speculative decoding with shared pool |

**Example:** Server-instance used to refactor source code.
```bash
./llama-server [...] --spec-type ngram-simple
```

**Example:** Multiple speculative implementations.
```bash
./llama-server [...] --spec-type ngram-mod,ngram-map-k4v
```

### `--spec-ngram-*-size-n N`

Sets the size N of the lookup n-gram for n-gram map based speculative decoding.
The n-gram size N determines how many tokens in a row to look back when searching for matching patterns.

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-size-n` for `ngram-simple`
- `--spec-ngram-map-k-size-n` for `ngram-map-k`
- `--spec-ngram-map-k4v-size-n` for `ngram-map-k4v`
- `--spec-ngram-mod-n-match` for `ngram-mod`

### `--spec-ngram-*-size-m M`

Sets the size M of the draft m-gram for n-gram map based speculative decoding.
The m-gram size determines how many tokens to draft when a match is found.
Larger values can provide more speedup but may reduce acceptance rate.

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-size-m` for `ngram-simple`
- `--spec-ngram-map-k-size-m` for `ngram-map-k`
- `--spec-ngram-map-k4v-size-m` for `ngram-map-k4v`

### `--spec-ngram-*-min-hits H`

This option defines how often a key has to appear in the token history to be used as a draft (default is 1).

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-min-hits` for `ngram-simple`
- `--spec-ngram-map-k-min-hits` for `ngram-map-k`
- `--spec-ngram-map-k4v-min-hits` for `ngram-map-k4v`

## Statistics
Each speculative decoding implementation prints statistics.

```
draft acceptance rate = 0.57576 (  171 accepted /   297 generated)
statistics ngram_simple: #calls = 15, #gen drafts = 5, #acc drafts = 5, #gen tokens = 187, #acc tokens = 73
statistics draft: #calls = 10, #gen drafts = 10, #acc drafts = 10, #gen tokens = 110, #acc tokens = 98
```

```
draft acceptance rate = 0.70312 (   90 accepted /   128 generated)
statistics ngram_mod: #calls = 810, #gen drafts = 15, #acc drafts = 15, #gen tokens = 960, #acc tokens = 730, dur(b,g,a) = 0.149, 0.347, 0.005 ms
```

```
statistics ngram_map_k: #calls(b,g,a) = 6 1690 26, #gen drafts = 26, #acc drafts = 26, #gen tokens = 1248, #acc tokens = 968, dur(b,g,a) = 2.234, 1.427, 0.016 ms
```


- `#calls(b,g,a)`: number of calls of begin (new prompt), generation and accumulation of this implementations
- `#gen drafts`: number of drafts generated by this implementation
- `#acc drafts`: number of drafts accepted (partially) by the main model
- `#gen tokens`: number of tokens generated by this implementation (including rejected tokens)
- `#acc tokens`: number of tokens accepted by the main model
- `dur(b,g,a): durations of begin (new prompt), generation and accumulation (process acceptance).

## Benchmarking

To measure the end-to-end effect of speculative decoding (throughput, latency, and draft acceptance) across diverse prompts, see the SPEED-Bench client in [tools/server/bench/speed-bench](../tools/server/bench/speed-bench/README.md).
It runs against a running `llama-server` and can compare a baseline run against a speculative-decoding run.
