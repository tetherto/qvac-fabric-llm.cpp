# Experimental shared Fabric server service

`QVAC_FABRIC_SERVER_SERVICE=ON` builds `qvac-server-service` and the existing
`server-context` archive. Fabric's carrier links these once and exports only
the `qvac_fabric_server_*` C interface. Addons call that interface; they do not
link server-context or compile against its C++ headers.

This is a proof of concept for QVAC's existing LLM addon API. It reuses server
routes in memory, including chat preparation, task submission, streaming and
token counting. It starts no HTTP listener, executable, router or web UI. The
next extraction can replace HTTP-shaped internal request/result objects while
keeping the same C boundary and server execution implementation.

## Ownership

Call `qvac_fabric_server_abi()` before use. ABI 2 accepts length-delimited JSON
matching the existing addon configuration and input envelopes, with media bytes
passed separately as borrowed buffers. Configuration and backend policy live in
`tools/server/qvac-compat`; server-common/server-context own inference. The
compatibility policy is adapted from the existing addon and keeps its platform
placement restrictions. Invalid configurations return status -2; execution errors
return -1. `create_ex` also returns that status for asynchronous addon loading.

Callers set the size of their statistics structure in `struct_size`. The
service accepts the original ABI 2 layout and the extended layout with
`tool_definitions_dropped`. The extension counts requests whose chat template
omitted the supplied tool definitions and sums that count for a batch.

Create and destroy engines on a host worker, not the JS thread. Each engine owns
one server context and its loop. The host loads Fabric's matching backends before
creation. Backend teardown is process-wide and is deliberately not performed
when one engine is destroyed.

Register each job before dispatch, call run on a host worker, and use its ID
for targeted cancellation. Registration closes the dequeue-to-run cancellation
race. The existing generic addon scheduler manages host jobs and JS delivery;
the server owns inference slots, continuous batching, sampling and decoding.
Cancel-all snapshots the currently registered jobs. Never destroy an engine
until all run/count calls have returned. Callback bytes are borrowed and must
be copied before returning. Callbacks must not throw or destroy the engine.

Errors are copied into caller-owned buffers. Engine allocations are released
inside Fabric. No STL object or server-internal type is part of the C ABI.

## Current scope

The implementation covers text and image input (buffers, paths and ordered
parts), tools and structured generation, batch groups, prefill and named cache
operations, fit preflight and an exclusive LoRA training entry point. Training
and configuration compatibility code is owned by this package; the addon only
marshals arguments and events. All generation is scheduled and decoded by
server-context, including draft-model inference.

Cache snapshot, restore and file operations run as tasks on the context owner
thread. A service lease binds a conversation key to a slot while a request is
live. Prefill cancellation restores its prior snapshot, including draft context
and speculative state. Training takes an exclusive engine gate, flushes named
caches, releases the inference context, owns the training context and restores
the inference service before returning. Callers must still enforce exclusive
job admission so another request cannot enter while training is queued.

Use `qvac_fabric_server_finetune_ex` to stream progress and collect the terminal
result separately. Return the collected result through the host scheduler after
the native call finishes, so completion reaches JS after the exclusive job slot
is released. The original `finetune` entry point retains its combined callback
for compatibility; a terminal callback does not itself release a host job.

Use `qvac_fabric_server_run_ex` for single requests. With
`generationParams.top_logprobs` (1 to 50), it passes each sampled token's
`{"type":"token_logprobs",id,text,logprob,topLogprobs}` JSON to its logprobs
callback before any text that token adds. Like the addon's legacy engine, the
service takes these values from a log-softmax over the whole vocabulary of raw
logits, before any sampler, and renders special tokens in `text`. A token whose
text is held back as an incomplete UTF-8 character still gets its entry. The
service refuses `top_logprobs` in batch groups, with speculative decoding, with
backend sampling, and from `qvac_fabric_server_run`, which has no logprobs
callback. The cooperative driver emits the same JSON as a `Logprobs` event.
`generationParams.continue_final_message` leaves the trailing assistant message
open and continues after its content. The service refuses it on the legacy
(non-Jinja) renderer, under a grammar or JSON schema set at load, and for content
whose reasoning block the render does not close.

Validation is in progress. Cache-file interoperability, extended checkpoint and
RAM policies, GPU performance, all platform builds and a cooperative Wasm driver
remain production cutover gates. Passing the small C conformance test alone is
not feature or platform parity. The QVAC PoC CI lane additionally runs unchanged
integration suites and local release validation compares published same-version
packages.

## Model-backed conformance test

Set `QVAC_SERVER_DIAGNOSTICS=1` before loading an engine to trace service preparation and scheduler allocation. `QVAC_SERVER_DIAG` records chat preservation counts, thinking-prefix metadata, fit errors and non-finite training progress at the JSON boundary. `QVAC_MEM_DIAG` records scheduler replacement, allocation sizes/results and the first four graph splits per scheduler; Apple builds also record process virtual size, resident size and physical footprint. Diagnostics are opt-in and do not change inference or allocation policy. Use them for targeted functional reproductions, not performance comparisons.

Configure with `QVAC_SERVER_SERVICE_TESTS=ON`, build
`test-qvac-server-service`, then run:

```sh
./build/bin/test-qvac-server-service /models/model.gguf ./build/bin
```

The test checks error handling, token counting, streaming and usage, deterministic
repetition, token log-probabilities and their ordering, reply continuation, two
overlapping requests with targeted cancellation, cancellation before dispatch
and engine cleanup. It uses a caller-supplied model and the CPU
backend from the same build. It does not download models or require a listener.
