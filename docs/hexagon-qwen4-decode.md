# Qwen4 single-token decode on Hexagon v79

This native experiment uses Qwen4-35B-A3B IQ2_XXS with Engram enabled on a
12 GB OnePlus 13s. The run settings below apply to this workload. They do
not change the default cache size, model placement or polling policy.

## Run on Android

Build the arm64 Android Release target with OpenMP and Hexagon enabled.
Stage `llama-bench`, the Android shared libraries including `libomp.so`,
and the matching `libggml-htp-v79.so` in one directory. Rebuild both sides
of the DSP interface together. Place the GGUF in a sibling `models`
directory. From an Android shell in the runtime directory, run

```sh
export LD_LIBRARY_PATH="$PWD" ADSP_LIBRARY_PATH="$PWD" TMPDIR="$(dirname "$PWD")"
export GGML_HEXAGON_DEVICES=HTP0:0
export GGML_HEXAGON_MBUF=512,640
export LLAMA_MMAP_NORMAL=1 OMP_WAIT_POLICY=PASSIVE
export GGML_HEXAGON_OPPOLL=1 GGML_HEXAGON_BATCH_EXPERT_UPLOAD=1
export GGML_HEXAGON_EXPERT_OVERLAP=1 GGML_HEXAGON_EXPERT_PREFETCH=1
export GGML_HEXAGON_EXPERT_PREFETCH_PARALLEL=1 GGML_HEXAGON_EXPERT_UPLOAD_THREADS=4
export LLAMA_MOE_CACHE_TIMING=1

./llama-bench -m ../models/Qwen4-35B-A3B-IQ2_XXS.gguf \
  -ngl 42 -lm mmap -lzm on --no-host 1 --repack 0 --no-warmup \
  -v -o jsonl -dev HTP0:0 -ncmoe 40 --moe-cache-mib 2048 \
  -t 6 --poll 50 -p 0 -n 128 -d 1024 -b 1024 -ub 992 -r 2
```

The 992-token microbatch leaves a final 32-token prompt chunk eligible for
the expert cache. Four upload workers pack missed experts while independent
work runs on the DSP. The 2,048 MiB expert cache and the 640 MiB static
buffer cap were tuned together. Check the log for the actual cache size,
overlapped uploads and the number of expert misses computed on the CPU.

## Interpret the result

* Wait for five idle samples about five seconds apart with Android thermal
  status 0, skin readings within 1°C and battery readings within 0.5°C.
  For the confirmation run, skin was at or below 36.5°C, median CPU at or
  below 44°C and median NSP at or below 42°C. Use the current HAL readings
  from `dumpsys thermalservice` and battery temperature from `dumpsys battery`.
* Sample during the run about every two seconds. Exclude elevated thermal
  status, battery drift over 1.5°C or monitoring gaps of five seconds or
  more. Allow a fresh cooldown before each independent launch.
* Report both 128-step samples. Compute pooled tok/s as
  `256e9 / sum(samples_ns)` for a launch. The 1,024-token context is outside
  the timed region. This benchmark uses synthetic tokens. Real text can
  require more expert uploads. Time greedy feedback separately and check
  logits and routing against the same prompt and microbatch size.

## Scope and checks

Qwen4 uses the same recurrent state layout for reservation, prefill and
decode when rollback and deferred indexing are disabled. Displaced rows
are moved before use. To check successive updates and sequence copies, run
`GGML_SCHED_DEBUG_REALLOC=1 ctest --test-dir build -R test-qwen4-recurrent-decode`
after building `test-llama-archs` on the host.

The Hexagon host reuses a tensor descriptor index across batches and packs
complete IQ2_XXS tiles two rows at a time. On v79 with burst mode and explicit
completion polling, a batch with a single-row ARGSORT or TOP_K requests up to
180 microseconds of DSP polling for the next submission. Attention can also
issue TOP_K. Check power and thermal behavior for longer workloads.

The DSP widens IQ2_XXS indices into byte offsets in even and odd groups.
The 32×1 dot product waits once for each pair of tiles. This affects other
IQ2_XXS workloads on the backend as well. Test the native repacker with
`./test-backend-memory --repack HTP0:0` and compare full model outputs
before interpreting a speed change.
