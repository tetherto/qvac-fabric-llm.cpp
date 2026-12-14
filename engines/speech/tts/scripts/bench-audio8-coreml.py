#!/usr/bin/env python3
"""Core ML load-time benchmark for the Audio8 codec, through audio8-cli.

Runs the configurations of the load-time benchmark protocol on one pinned
workload (LM, decoder, text, seed, greedy sampling, a frame cap):

  metal           AUDIO8_COREML_DISABLE=1, a new process per run      N=10
  cold_prebuilt   fresh identity, the exporter's sidecar copied next
                  to the decoder in a fresh directory                 N=10
  cold_generate   fresh identity, empty cache, default options, the
                  generated route (--coreml-ignore-prebuilt)          N=10
  time_to_ready   fresh identity, empty cache, wait=construct,
                  prewarm=all: construction time to a ready codec     N=5
  cached_startup  a priming process (wait=construct, prewarm=all)
                  then new processes with the same identity and
                  cache, default options                              N=5
  warm            wait=construct on a primed identity: codec synthesis
                  time of the generated sidecar against the exporter's
                  fp16 prebuilt (and Metal)                           N=5

Each cold run waits until ANECompilerService stays below 5 % CPU, uses its
own codesign identity (scripts/coreml/fresh-host.sh) and deletes it and its
e5rt cache afterwards. Every run records the power source. Each run's
`--coreml-status-json` is kept; the report gives first-audio and total time
(median and MAD), the codec stage time, construction time, the codec backend
of each call, max RSS and the cache's bytes on disk.
Pass rules: the cold first-call median is at most 1.05 x Metal's, and the warm
generated codec stage is within 5 % of the exporter's fp16 prebuilt.

usage: bench-audio8-coreml.py --cli build/audio8-cli --lm LM.gguf
           --decoder DEC.gguf --prebuilt DIR/audio8-codec-decoder.mlmodelc
           --out DIR [--runs 10] [--arms metal,cold_generate,...]
"""

import argparse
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
TEXT = "The quick brown fox jumps over the lazy dog, and the dog does not mind at all."
SIDECAR = "audio8-codec-decoder.mlmodelc"

PERF = re.compile(r"\[audio8-performance\] .*first_audio_ms=([\d.]+) total_ms=([\d.]+)")
CODEC = re.compile(r"\[audio8-timing\] codec-synth\s+([\d.]+) ms")
COREML = re.compile(r"\[audio8-coreml\] construct_ms=([\d.]+) codec=(\S+) coreml_pending=(\w+)")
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


def run_cli(cli, a, decoder, work, tag, extra=(), env_extra=None):
    status = work / f"{tag}.status.json"
    cmd = ["/usr/bin/time", "-l", str(cli), "--lm", a.lm, "--codec-decoder", str(decoder), "--text", TEXT,
           "--greedy", "--seed", "42", "--max-frames", str(a.max_frames), "--n-gpu-layers", "99", "--verbose",
           "--out", str(work / f"{tag}.wav"), "--coreml-status-json", str(status), *extra]
    env = dict(os.environ)
    env.pop("AUDIO8_COREML_DISABLE", None)
    env.update(env_extra or {})
    power = power_source()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    (work / f"{tag}.log").write_text(p.stdout + p.stderr)
    row = {"tag": tag, "rc": p.returncode, "power": power}
    if m := PERF.search(p.stderr):
        row["first_audio_ms"], row["total_ms"] = float(m.group(1)), float(m.group(2))
    if m := CODEC.search(p.stderr):
        row["codec_synth_ms"] = float(m.group(1))
    if m := COREML.search(p.stderr):
        row["construct_ms"], row["codec"], row["pending"] = float(m.group(1)), m.group(2), m.group(3) == "true"
    if m := RSS.search(p.stderr):
        row["max_rss"] = int(m.group(1))
    if status.is_file():
        try:
            st = json.loads(status.read_text())
            stage = st["stages"][0]
            row.update({"route": stage.get("route"), "state": stage.get("state"),
                        "timings_ms": stage.get("timings_ms"), "bytes_on_disk": stage.get("bytes_on_disk")})
        except (ValueError, KeyError, IndexError):
            pass
    return row


def stats(rows, key):
    xs = [r[key] for r in rows if r.get(key) is not None]
    if not xs:
        return None
    m = statistics.median(xs)
    return {"median": m, "mad": statistics.median(abs(x - m) for x in xs), "n": len(xs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--lm", required=True)
    ap.add_argument("--decoder", required=True, help="decoder GGUF with no adjacent sidecar")
    ap.add_argument("--prebuilt", required=True, help="the exporter's fp16 compiled sidecar")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=256)
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [x for x in a.arms.split(",") if x]
    small = max(1, a.runs // 2)
    hosts = Path(tempfile.mkdtemp(prefix="audio8-bench-hosts-"))
    results = out / "results.jsonl"
    rows = []

    def record(arm, row):
        row["arm"] = arm
        rows.append(row)
        with results.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def prebuilt_dir(tag):
        d = Path(tempfile.mkdtemp(prefix=f"audio8-{tag}-", dir=out))
        dec = d / Path(a.decoder).name
        dec.symlink_to(Path(a.decoder).resolve())
        shutil.copytree(a.prebuilt, d / SIDECAR)
        return d, dec

    if "metal" in arms:
        for i in range(a.runs):
            record("metal", run_cli(a.cli, a, a.decoder, out, f"metal-{i}", env_extra={"AUDIO8_COREML_DISABLE": "1"}))
    for arm in ("cold_prebuilt", "cold_generate", "time_to_ready"):
        if arm not in arms:
            continue
        n = small if arm == "time_to_ready" else a.runs
        for i in range(n):
            wait_compiler_idle()
            binary = fresh_identity(a.cli, hosts)
            cache = Path(tempfile.mkdtemp(prefix=f"audio8-{arm}-cache-", dir=out))
            extra = ["--coreml-cache-dir", str(cache)]
            decoder, scratch = a.decoder, None
            if arm == "cold_prebuilt":
                scratch, decoder = prebuilt_dir(f"{arm}-{i}")
            if arm != "cold_prebuilt":
                extra.append("--coreml-ignore-prebuilt")
            if arm == "time_to_ready":
                extra += ["--coreml-wait", "construct", "--coreml-prewarm", "all"]
            try:
                row = run_cli(binary, a, decoder, out, f"{arm}-{i}", extra)
                row["cache_bytes"] = tree_bytes(cache)
                record(arm, row)
            finally:
                drop_identity(binary, hosts)
                shutil.rmtree(cache, ignore_errors=True)
                if scratch:
                    shutil.rmtree(scratch, ignore_errors=True)
    if "cached_startup" in arms or "warm" in arms:
        binary = fresh_identity(a.cli, hosts)
        cache = Path(tempfile.mkdtemp(prefix="audio8-primed-cache-", dir=out))
        scratch, decoder = prebuilt_dir("warm")
        try:
            primed = ["--coreml-cache-dir", str(cache), "--coreml-wait", "construct", "--coreml-prewarm", "all"]
            generated = primed + ["--coreml-ignore-prebuilt"]
            record("prime", run_cli(binary, a, a.decoder, out, "prime-generated", generated))
            record("prime", run_cli(binary, a, decoder, out, "prime-prebuilt", primed))
            if "cached_startup" in arms:
                for i in range(small):
                    row = run_cli(binary, a, a.decoder, out, f"cached-{i}",
                                  ["--coreml-cache-dir", str(cache), "--coreml-ignore-prebuilt"])
                    row["cache_bytes"] = tree_bytes(cache)
                    record("cached_startup", row)
            if "warm" in arms:
                for i in range(small):
                    record("warm_generated", run_cli(binary, a, a.decoder, out, f"warm-gen-{i}", generated))
                    record("warm_prebuilt", run_cli(binary, a, decoder, out, f"warm-pre-{i}", primed))
                    record("warm_metal", run_cli(binary, a, a.decoder, out, f"warm-metal-{i}", primed,
                                                 {"AUDIO8_COREML_DISABLE": "1"}))
        finally:
            drop_identity(binary, hosts)
            shutil.rmtree(cache, ignore_errors=True)
            shutil.rmtree(scratch, ignore_errors=True)
    shutil.rmtree(hosts, ignore_errors=True)

    summary = {}
    for arm in sorted({r["arm"] for r in rows}):
        sel = [r for r in rows if r["arm"] == arm]
        summary[arm] = {k: stats(sel, k) for k in ("first_audio_ms", "total_ms", "codec_synth_ms", "construct_ms",
                                                    "max_rss", "cache_bytes")}
        summary[arm]["codec"] = sorted({r.get("codec", "?") for r in sel})
        summary[arm]["power"] = sorted({r["power"] for r in sel})
        summary[arm]["failed"] = sum(1 for r in sel if r["rc"] != 0)
    verdict = {}
    metal = (summary.get("metal") or {}).get("first_audio_ms")
    for arm in ("cold_prebuilt", "cold_generate"):
        cold = (summary.get(arm) or {}).get("first_audio_ms")
        if metal and cold:
            verdict[f"{arm}_vs_metal"] = cold["median"] / metal["median"]
    gen = (summary.get("warm_generated") or {}).get("codec_synth_ms")
    pre = (summary.get("warm_prebuilt") or {}).get("codec_synth_ms")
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
