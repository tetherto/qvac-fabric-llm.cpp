#!/usr/bin/env python3
"""Core ML load-time benchmark for the CosyVoice3 front-end, F0 and HiFT stages.

Runs the configurations of the load-time benchmark protocol through
cosyvoice-bench on the pinned `cosyvoice3` workload of
scripts/coreml/bench-manifest.json: the F32 flow and HiFT GGUFs, the seeded
voice and speech tokens of tts/test/prepare_cosyvoice_generated_fixture.py
(--tokens-in, so the LM is never run: the first call is the flow and the
vocoder, the stages Core ML serves), seed 42, ggml on Metal.

  metal           COSYVOICE_COREML_DISABLE=1, a new process per run       N=10
  cold_prebuilt   fresh identity, the exporter's three sidecars copied
                  next to the GGUFs in a fresh directory                  N=10
  cold_generate   fresh identity, empty cache, default options, the
                  generated route (--coreml-ignore-prebuilt)              N=10
  time_to_ready   fresh identity, empty cache, wait=construct,
                  prewarm=all: construction time to three ready stages    N=5
  cached_startup  a priming process (wait=construct, prewarm=all), then
                  new processes with the same identity and cache,
                  default options                                         N=5
  warm            wait=construct on a primed identity, one warm-up call
                  then three: the front-end, F0 and HiFT decode time of
                  the generated sidecars against the exporter's sidecars
                  of the same GGUFs (and Metal)                           N=5

Each cold run waits until ANECompilerService stays below 5 % CPU, uses its own
codesign identity (scripts/coreml/fresh-host.sh) and deletes it and its e5rt
cache afterwards. Every run records the power source, its
--coreml-status-json (route and state per stage; a stage disabled for memory
fails the run, so memory-degrade never makes a Core ML run measure ggml) and
cosyvoice-bench's --json-out (per-stage times and the backend of each stage).
The report gives first-call time (median and MAD), construction time, the
three Core ML stages' times, max RSS and the cache's bytes on disk.
Pass rules: the cold first-call median is at most 1.05 x Metal's, and the warm
generated stages (front-end + F0 + HiFT decode) are within 5 % of the
exporter's sidecars.

usage: bench-cosyvoice3-coreml.py --bench build/cosyvoice-bench
           --model-dir DIR (cosyvoice3-flow-f32.gguf, cosyvoice3-hift-f32.gguf,
                            vocab.json, merges.txt; no sidecars)
           --llm LLM.gguf --fixture DIR (voice.gguf, parity-tokens.txt)
           --prebuilt DIR (the exporter's three .mlmodelc)
           --out DIR [--runs 10] [--arms metal,cold_generate,...]
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEECH = HERE.parent.parent
FRESH_HOST = SPEECH / "scripts" / "coreml" / "fresh-host.sh"
ARMS = ("metal", "cold_prebuilt", "cold_generate", "time_to_ready", "cached_startup", "warm")
TEXT = "The quick brown fox jumps over the lazy dog."
MODEL_FILES = ("cosyvoice3-flow-f32.gguf", "cosyvoice3-hift-f32.gguf", "vocab.json", "merges.txt")
SIDECARS = ("cosyvoice3-flow-frontend.mlmodelc", "cosyvoice3-hift-f0.mlmodelc", "cosyvoice3-hift.mlmodelc")
STAGES = ("flow_frontend", "hift_f0", "hift_decode")
LOAD = re.compile(r"^load: ([\d.]+) ms", re.M)
RSS = re.compile(r"^\s*(\d+)\s+maximum resident set size", re.M)


def power_source():
    try:
        out = subprocess.run(["pmset", "-g", "ps"], capture_output=True, text=True).stdout
    except OSError:
        return "unknown"
    return "ac" if "AC Power" in out else "battery" if "Battery Power" in out else "unknown"


def wait_compiler_idle(limit=5.0, settle=3, timeout=300):
    calm, start = 0, time.time()
    while time.time() - start < timeout:
        out = subprocess.run(["ps", "-A", "-o", "%cpu=,comm="], capture_output=True, text=True).stdout
        cpu = sum(float(l.split()[0]) for l in out.splitlines() if "ANECompilerService" in l)
        calm = calm + 1 if cpu < limit else 0
        if calm >= settle:
            return
        time.sleep(1)


def fresh_identity(binary, hosts):
    env = dict(os.environ, QVAC_BENCH_HOSTS=str(hosts))
    out = subprocess.run([str(FRESH_HOST), "new", str(binary)], check=True, capture_output=True, text=True,
                         env=env).stdout
    return json.loads(out)["binary"]


def drop_identity(binary, hosts):
    env = dict(os.environ, QVAC_BENCH_HOSTS=str(hosts))
    subprocess.run([str(FRESH_HOST), "cleanup", str(binary)], check=False, env=env)


def tree_bytes(path):
    path = Path(path)
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def model_dir(a, parent, tag, prebuilt):
    """A run's model directory: links to the GGUFs, tokenizer, voice and LM;
    with `prebuilt`, copies of the exporter's sidecars at a fresh path."""
    d = Path(tempfile.mkdtemp(prefix=f"cosyvoice3-{tag}-", dir=parent))
    for name in MODEL_FILES:
        (d / name).symlink_to((Path(a.model_dir) / name).resolve())
    (d / "voice.gguf").symlink_to((Path(a.fixture) / "voice.gguf").resolve())
    (d / Path(a.llm).name).symlink_to(Path(a.llm).resolve())
    if prebuilt:
        for name in SIDECARS:
            shutil.copytree(Path(a.prebuilt) / name, d / name)
    return d


def run_bench(bench, a, mdir, work, tag, extra=(), env_extra=None, runs=1, warmup=0):
    status, out_json = work / f"{tag}.status.json", work / f"{tag}.bench.json"
    cmd = ["/usr/bin/time", "-l", str(bench), "--model-dir", str(mdir), "--text", TEXT,
           "--tokens-in", str(Path(a.fixture) / "parity-tokens.txt"), "--seed", "42", "--n-gpu-layers", "99",
           "--runs", str(runs), "--warmup", str(warmup), "--json-out", str(out_json),
           "--coreml-status-json", str(status), *extra]
    env = dict(os.environ)
    for v in ("COSYVOICE_COREML_DISABLE", "COSYVOICE_COREML_STRICT", "COSYVOICE_COREML_COMPUTE_UNITS",
              "QVAC_COREML_CACHE_DIR"):
        env.pop(v, None)
    env.update(env_extra or {})
    power = power_source()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    (work / f"{tag}.log").write_text(p.stdout + p.stderr)
    row = {"tag": tag, "rc": p.returncode, "power": power}
    if m := LOAD.search(p.stdout):
        row["construct_ms"] = float(m.group(1))
    if m := RSS.search(p.stderr):
        row["max_rss"] = int(m.group(1))
    if out_json.is_file():
        try:
            b = json.loads(out_json.read_text())
            row["first_call_ms"] = b["stages"]["total"]["median_ms"]
            for s in STAGES:
                row[f"{s}_ms"] = b["stages"][s]["median_ms"]
            row["coreml_stages_ms"] = sum(row[f"{s}_ms"] for s in STAGES)
            row["labels"] = b["coreml"]
            row["work"] = b["work"]
        except (ValueError, KeyError):
            pass
    if status.is_file():
        try:
            st = json.loads(status.read_text())
            row["routes"] = {s.get("stage"): s.get("route") for s in st.get("stages", [])}
            row["states"] = {s.get("stage"): s.get("state") for s in st.get("stages", [])}
            row["timings_ms"] = {s.get("stage"): s.get("timings_ms") for s in st.get("stages", [])}
        except ValueError:
            pass
    # Memory-degrade must never turn a Core ML run into a ggml one.
    if "COSYVOICE_COREML_DISABLE" not in (env_extra or {}):
        if any("memory" in str(v) for v in (row.get("states") or {}).values()):
            row["rc"] = row["rc"] or 3
            row["error"] = "a stage was disabled for memory"
    return row


def check_fixture(fixture):
    """The voice and tokens must be the manifest's pinned workload."""
    manifest = json.loads((SPEECH / "scripts" / "coreml" / "bench-manifest.json").read_text())
    pinned = manifest["workloads"]["cosyvoice3"]["fixture"]
    for name, key in (("voice.gguf", "voice_sha256"), ("parity-tokens.txt", "tokens_sha256")):
        got = hashlib.sha256((Path(fixture) / name).read_bytes()).hexdigest()
        if got != pinned[key]:
            sys.exit(f"{fixture}/{name} is not the pinned workload ({got}); write it with {pinned['script']}")


def stats(rows, key):
    xs = [r[key] for r in rows if r.get(key) is not None]
    if not xs:
        return None
    m = statistics.median(xs)
    return {"median": m, "mad": statistics.median(abs(x - m) for x in xs), "n": len(xs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--llm", required=True, help="the LM GGUF (resolved, never run: the tokens are pinned)")
    ap.add_argument("--fixture", required=True, help="voice.gguf and parity-tokens.txt")
    ap.add_argument("--prebuilt", required=True, help="the exporter's compiled sidecars of the same GGUFs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    check_fixture(a.fixture)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [x for x in a.arms.split(",") if x]
    small = max(1, a.runs // 2)
    hosts = Path(tempfile.mkdtemp(prefix="cosyvoice3-bench-hosts-"))
    results = out / "results.jsonl"
    rows = []

    def record(arm, row):
        row["arm"] = arm
        rows.append(row)
        with results.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    plain = model_dir(a, out, "ggml", prebuilt=False)
    if "metal" in arms:
        for i in range(a.runs):
            record("metal", run_bench(a.bench, a, plain, out, f"metal-{i}",
                                      env_extra={"COSYVOICE_COREML_DISABLE": "1"}))
    for arm in ("cold_prebuilt", "cold_generate", "time_to_ready"):
        if arm not in arms:
            continue
        n = small if arm == "time_to_ready" else a.runs
        for i in range(n):
            wait_compiler_idle()
            binary = fresh_identity(a.bench, hosts)
            cache = Path(tempfile.mkdtemp(prefix=f"cosyvoice3-{arm}-cache-", dir=out))
            extra = ["--coreml-cache-dir", str(cache)]
            mdir, scratch = plain, None
            if arm == "cold_prebuilt":
                scratch = mdir = model_dir(a, out, f"{arm}-{i}", prebuilt=True)
            else:
                extra.append("--coreml-ignore-prebuilt")
            if arm == "time_to_ready":
                extra += ["--coreml-wait", "construct", "--coreml-prewarm", "all"]
            try:
                row = run_bench(binary, a, mdir, out, f"{arm}-{i}", extra)
                row["cache_bytes"] = tree_bytes(cache)
                record(arm, row)
            finally:
                drop_identity(binary, hosts)
                shutil.rmtree(cache, ignore_errors=True)
                if scratch:
                    shutil.rmtree(scratch, ignore_errors=True)
    if "cached_startup" in arms or "warm" in arms:
        binary = fresh_identity(a.bench, hosts)
        cache = Path(tempfile.mkdtemp(prefix="cosyvoice3-primed-cache-", dir=out))
        pre = model_dir(a, out, "warm", prebuilt=True)
        try:
            primed = ["--coreml-cache-dir", str(cache), "--coreml-wait", "construct", "--coreml-prewarm", "all"]
            generated = primed + ["--coreml-ignore-prebuilt"]
            record("prime", run_bench(binary, a, plain, out, "prime-generated", generated))
            record("prime", run_bench(binary, a, pre, out, "prime-prebuilt", primed))
            if "cached_startup" in arms:
                for i in range(small):
                    row = run_bench(binary, a, plain, out, f"cached-{i}",
                                    ["--coreml-cache-dir", str(cache), "--coreml-ignore-prebuilt"])
                    row["cache_bytes"] = tree_bytes(cache)
                    record("cached_startup", row)
            if "warm" in arms:
                for i in range(small):
                    record("warm_generated", run_bench(binary, a, plain, out, f"warm-gen-{i}", generated,
                                                       runs=3, warmup=1))
                    record("warm_prebuilt", run_bench(binary, a, pre, out, f"warm-pre-{i}", primed,
                                                      runs=3, warmup=1))
                    record("warm_metal", run_bench(binary, a, plain, out, f"warm-metal-{i}", primed,
                                                   {"COSYVOICE_COREML_DISABLE": "1"}, runs=3, warmup=1))
        finally:
            drop_identity(binary, hosts)
            shutil.rmtree(cache, ignore_errors=True)
            shutil.rmtree(pre, ignore_errors=True)
    shutil.rmtree(plain, ignore_errors=True)
    shutil.rmtree(hosts, ignore_errors=True)

    summary = {}
    keys = ("first_call_ms", "construct_ms", "coreml_stages_ms", *(f"{s}_ms" for s in STAGES), "max_rss",
            "cache_bytes")
    for arm in sorted({r["arm"] for r in rows}):
        sel = [r for r in rows if r["arm"] == arm]
        summary[arm] = {k: stats(sel, k) for k in keys}
        summary[arm]["labels"] = sorted({json.dumps(r.get("labels"), sort_keys=True) for r in sel})
        summary[arm]["routes"] = sorted({json.dumps(r.get("routes"), sort_keys=True) for r in sel})
        summary[arm]["power"] = sorted({r["power"] for r in sel})
        summary[arm]["failed"] = sum(1 for r in sel if r["rc"] != 0)
    verdict = {}
    metal = (summary.get("metal") or {}).get("first_call_ms")
    for arm in ("cold_prebuilt", "cold_generate"):
        cold = (summary.get(arm) or {}).get("first_call_ms")
        if metal and cold:
            verdict[f"{arm}_vs_metal"] = cold["median"] / metal["median"]
    gen = (summary.get("warm_generated") or {}).get("coreml_stages_ms")
    pre = (summary.get("warm_prebuilt") or {}).get("coreml_stages_ms")
    if gen and pre:
        verdict["warm_generated_vs_prebuilt"] = gen["median"] / pre["median"]
    verdict["pass"] = (all(v <= 1.05 for k, v in verdict.items() if k.endswith("_vs_metal")) and
                       verdict.get("warm_generated_vs_prebuilt", 1.0) <= 1.05)
    verdict["all_on_ac"] = all(r["power"] == "ac" for r in rows)
    (out / "summary.json").write_text(json.dumps({"summary": summary, "verdict": verdict}, indent=1) + "\n")
    print(json.dumps(verdict))
    return 0 if all(r["rc"] == 0 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
