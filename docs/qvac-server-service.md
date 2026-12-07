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

Call `qvac_fabric_server_abi()` before use. ABI 1 accepts length-delimited JSON
matching the existing addon configuration and text-message payload. Supported
load settings are explicitly enumerated in `configure()`; unsupported settings
and request fields fail with an error rather than being ignored.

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

Implemented: text history, chat-template application, streaming, independent
concurrent requests, per-job cancellation including cancel-before-run, basic
generation overrides, raw/history token counting and basic runtime statistics.

Not yet implemented: batch groups, QVAC named/persistent cache semantics,
prefill, media input, tools, structured output, fit preflight, fine-tuning,
complete stop/concurrency/speculative metrics and a cooperative Wasm driver.
These remain required before replacing the production addon on all platforms.
The PoC rejects unsupported calls. GPU/backend selection and mobile packaging
need their own validation; the first model-backed conformance run is CPU/Linux.

## Model-backed conformance test

Configure with `QVAC_SERVER_SERVICE_TESTS=ON`, build
`test-qvac-server-service`, then run:

```sh
./build/bin/test-qvac-server-service /models/model.gguf ./build/bin
```

The test checks error handling, token counting, streaming and usage, deterministic
repetition, two overlapping requests with targeted cancellation, cancellation
before dispatch and engine cleanup. It uses a caller-supplied model and the CPU
backend from the same build. It does not download models or require a listener.
