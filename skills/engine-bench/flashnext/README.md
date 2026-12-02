# Qwen3.8-Flash-Next bench

The 27B engine bench's method on a second model, Qwen3.8-Flash-Next (a large MoE with Gated DeltaNet, sparse attention and an n-gram embedding table). It runs weekly on the DGX Spark, the Strix Halo box and the Spark pair, right after each machine's Saturday 27B run, with the engines that run installed. There is no Mac run.

## What it runs

The same client, prompts, jobs and `summary.json` layout as the 27B bench (see `SKILL.md`), on these weights (`weights.json` per machine):

| engine | weights | MTP | DFlash2 |
| --- | --- | --- | --- |
| llama.cpp, qvac-fabric, Strix forks | `unsloth/Qwen3.8-Flash-Next-GGUF` @ `f5d175de`, UD-IQ4_XS (4 shards, 87.2 GiB) | unsloth's Q8_0 MTP head GGUF (`-md`) | `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF` @ `4f5a39be`, Q8_0 |
| SGLang, vLLM, TensorFold | `nvidia/Qwen3.8-Flash-Next-NVFP4` @ `fc694b54` (NVFP4 routed experts, BF16 attention, FP8 n-gram table; 123.6 GiB) | the checkpoint's MTP head | `incoai/Qwen3.8-Flash-Next-DFlash2` @ `a22a1744`, bf16 |

Per machine:

| machine | folder | engines | matrix | notes |
| --- | --- | --- | --- | --- |
| `dgx-spark` | `dgx-spark/` | llama.cpp, qvac-fabric, SGLang, TensorFold (no DFlash2) | the 27B Spark matrix: concurrency 1, 4, 16; speculation under concurrency 4 and 8 on 8 slots (32 ran out of memory) | vLLM is left out: it pins the 48 GiB n-gram table in host memory, which is the GB10's only memory. SGLang maps the table from a file (`--ple-offload-backend file`, under `ple/`) and needs `--moe-runner-backend flashinfer_cutlass` (its default MoE runner is SM100-only) |
| `strix-halo` | `strix-halo/` | the 27B builds that load the model (`matrix.conf`: llama.cpp, strix-llama.cpp, qvac-fabric, paoai on Vulkan) | the 27B Strix matrix (one round, concurrency 1, 4, 16, speculation under concurrency 4) | `SKIP_RULES` in `matrix.conf` skip cells a build cannot run while that build's version is installed (a note, not an error); `loadcheck.sh` tries every engine and mode once with short outputs |
| `dgx-spark-x2` | `dgx-spark-x2/` | llama.cpp and qvac-fabric over RPC `-sm tensor`, vLLM and SGLang with tensor parallel 2 | the 27B pair matrix | `install-sglang.sh` installs SGLang on both nodes (the 27B pair bench has no SGLang); DFlash2 is left out for llama.cpp and qvac-fabric as in the 27B pair bench |

## Files

| path | what it is |
| --- | --- |
| `<machine>/weekly.sh` | entry point: the after-27B gate, the GPU lease and lock, the matrix, `summary.json`, `DONE` or `FAILED` |
| `<machine>/run_engine.sh` | one engine's server in one mode, warm-up, client jobs, stop (the 27B `run_engine.sh` with this model's files and sizing) |
| `<machine>/summarize.py` | one run directory -> `summary.json` (schema 3 plus a `"model"` key) |
| `download.sh` | the GGUFs at the pinned revisions, resumable `curl` |
| `download-hf.sh` | the NVFP4 and DFlash2 checkpoints for SGLang, vLLM and TensorFold (`hf download`) |

Each machine's folder uses its 27B bench folder for everything it shares: `engines.env` (the engines; this bench installs none, except SGLang on the pair), `bench_client.py`, `client_check.py`, the prompt corpus, `memguard.sh` and, on the pair, `pair.conf`, `rpc.sh` and the lease helpers. Environment:
- `FN_DIR`: this bench's folder (`~/bench-flashnext`; `~/bench-pair-fn` on the pair);
- `BENCH_DIR`: the 27B bench folder it uses (`~/bench-weekly`; `~/bench-pair` on the pair);
- `FN_MODELS_DIR`: the Flash-Next weights (`~/models/flash-next`);
- `GPU_LOCK`, `EXTRA_LOCKS` (pair): as in the 27B bench.

## Deploy

The 27B bench must be deployed and its `update.sh` run first on the same account (see `SKILL.md`). Then, from the repository root:

```sh
H=<host>; M=<dgx-spark|strix-halo|dgx-spark-x2>; S=skills/engine-bench/flashnext
D='~/bench-flashnext'   # '~/bench-pair-fn' for dgx-spark-x2
ssh $H "mkdir -p $D"
scp $S/$M/* $S/download*.sh $H:${D#\~/}/
ssh $H "cd $D && nohup ./download.sh > download.log 2>&1 &"       # 92 GB: minutes on a fast link, many hours at Strix's ~2 MB/s
ssh $H "cd $D && nohup ./download-hf.sh > download-hf.log 2>&1 &" # Spark and the pair only, 124 GB
```

For the pair, deploy to both nodes at the same path and put the weights on both. Check `df -h ~` first: the weights take about 92 GB (GGUFs) plus 124 GB (checkpoints).

## Run

- `weekly.sh`: full run now, into `runs/<date>`.
- `weekly.sh --quick`: pipeline test (shorter outputs, fewer levels), into `runs/<date>-quick`.
- `weekly.sh --dry-run` (Spark, pair): takes the GPU lease like a real run and shows what each node sees.
- `weekly.sh --after-llm` (Spark, Strix) and `--after-pair` (pair): the weekly trigger, chained after the 27B run in the same cron line (Strix: `scheduler.sh`). It runs only on a Saturday (Zurich) once that day's 27B run has `DONE` or `FAILED`, and once per date.

Start it detached (`nohup ./weekly.sh --quick < /dev/null > /dev/null 2>&1 &`) and wait for `runs/<date>/DONE` or `FAILED`. A full run took about 2 h on the Spark, 1 h 20 min on the pair and 1 h 15 min on Strix (2026-11-28). `scripts/report.py` reads the summaries; their sections are titled `<machine> / Qwen3.8-Flash-Next`, and `--previous` compares only runs of the same machine and model.
