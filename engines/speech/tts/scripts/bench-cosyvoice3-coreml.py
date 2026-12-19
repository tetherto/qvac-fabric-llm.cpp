#!/usr/bin/env python3
"""Core ML load-time benchmark for the CosyVoice3 front-end, F0 and HiFT stages.

Runs the configurations of the load-time benchmark protocol through
cosyvoice-bench on the pinned `cosyvoice3` workload of
scripts/coreml/bench-manifest.json: the F32 flow and HiFT GGUFs, the seeded
voice and speech tokens of tts/test/prepare_cosyvoice_generated_fixture.py
(--tokens-in, so the LM is never run: the first call is the flow and the
vocoder, the stages Core ML serves), seed 42, ggml on Metal. Each arm runs
the manifest's count (workloads.cosyvoice3.runs, N below); --runs N runs N of
each Metal and cold arm and N // 2 of the others instead.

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

The Metal and cold runs alternate round by round (Metal, cold prebuilt, cold
generated), so a change in the machine's load during the benchmark reaches the
baseline and the cold arms alike. Each Metal and cold run waits until
ANECompilerService stays below 5 % CPU (a wait that times out fails the run);
each cold run uses its own codesign identity (scripts/coreml/fresh-host.sh)
and deletes it and its e5rt cache afterwards. Every run records the power
source, its --coreml-status-json (route and state per stage; a stage disabled
for memory fails the run, so memory-degrade never makes a Core ML run measure
ggml) and cosyvoice-bench's --json-out (per-stage times and the backend of
each stage).
The report gives first-call time (median and MAD), construction time, the
three Core ML stages' times, peak memory footprint (phys_footprint), max RSS,
the cache's bytes on disk and the bytes of the identity's e5rt bundle cache.
Pass rules: the cold first-call median is at most 1.05 x Metal's, and the warm
generated stages (front-end + F0 + HiFT decode) are within 5 % of the
exporter's sidecars. A comparison the requested arms make that is missing
fails, and so does any run that does not count: off AC power, started while
ANECompilerService was still busy, the ggml baseline off Metal, an incomplete
sample, other work than the other runs, a Core ML arm without the three stages
or with a stage disabled (memory included), unsupported, absent, without a
template, failed, retired or deferred for memory, a route other than the arm's
(prebuilt, cached, generated), a wait=construct run whose construction group
did not prepare and succeed with every stage ready, or a cached or warm Core
ML run whose calls did not all run on Core ML. The exit status is 0 only on a
pass.

usage: bench-cosyvoice3-coreml.py --bench build/cosyvoice-bench
           --model-dir DIR (cosyvoice3-flow-f32.gguf, cosyvoice3-hift-f32.gguf,
                            vocab.json, merges.txt; no sidecars)
           --llm LLM.gguf --fixture DIR (voice.gguf, parity-tokens.txt)
           --prebuilt DIR (the exporter's three .mlmodelc)
           --out DIR [--runs N] [--arms metal,cold_generate,...]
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
MANIFEST = SPEECH / "scripts" / "coreml" / "bench-manifest.json"
ARMS = ("metal", "cold_prebuilt", "cold_generate", "time_to_ready", "cached_startup", "warm")
COLD_ARMS = ("metal", "cold_prebuilt", "cold_generate")
TEXT = "The quick brown fox jumps over the lazy dog."
MODEL_FILES = ("cosyvoice3-flow-f32.gguf", "cosyvoice3-hift-f32.gguf", "vocab.json", "merges.txt")
SIDECARS = ("cosyvoice3-flow-frontend.mlmodelc", "cosyvoice3-hift-f0.mlmodelc", "cosyvoice3-hift.mlmodelc")
STAGES = ("flow_frontend", "hift_f0", "hift_decode")
LOAD = re.compile(r"^load: ([\d.]+) ms", re.M)
RSS = re.compile(r"^\s*(\d+)\s+maximum resident set size", re.M)
FOOTPRINT = re.compile(r"^\s*(\d+)\s+peak memory footprint", re.M)


def power_source():
    try:
        out = subprocess.run(["pmset", "-g", "ps"], capture_output=True, text=True).stdout
    except OSError:
        return "unknown"
    return "ac" if "AC Power" in out else "battery" if "Battery Power" in out else "unknown"


def wait_compiler_idle(limit=5.0, settle=3, timeout=300):
    """Whether ANECompilerService stayed below `limit` % CPU for `settle`
    seconds before `timeout`."""
    calm, start = 0, time.time()
    while time.time() - start < timeout:
        out = subprocess.run(["ps", "-A", "-o", "%cpu=,comm="], capture_output=True, text=True).stdout
        cpu = sum(float(l.split()[0]) for l in out.splitlines() if "ANECompilerService" in l)
        calm = calm + 1 if cpu < limit else 0
        if calm >= settle:
            return True
        time.sleep(1)
    return False


def fresh_identity(binary, hosts):
    """A re-signed copy of `binary`: (its path, the cache directory its e5rt
    bundles go to)."""
    env = dict(os.environ, QVAC_BENCH_HOSTS=str(hosts))
    out = subprocess.run([str(FRESH_HOST), "new", str(binary)], check=True, capture_output=True, text=True,
                         env=env).stdout
    host = json.loads(out)
    return host["binary"], host["cache"]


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


# Stage states that mean a Core ML arm did not run (or cannot run) on Core ML.
FAILING_STATES = ("disabled", "absent", "no_template", "failed", "retired", "deferred(memory)")
COREML_STAGES = ("frontend", "f0", "hift")


def parse_status(text):
    """The --coreml-status-json file: {"status": {"stages": [...]}, "construction": {...}}."""
    doc = json.loads(text)
    status = doc.get("status") or {}
    return status.get("stages") or [], doc.get("construction") or {}


def collect_row(tag, rc, power, stdout, stderr, out_json, status_path):
    """One run's row from cosyvoice-bench's outputs (its stdout and stderr, the
    --json-out and --coreml-status-json files)."""
    row = {"tag": tag, "rc": rc, "power": power}
    if m := LOAD.search(stdout):
        row["construct_ms"] = float(m.group(1))
    if m := RSS.search(stderr):
        row["max_rss"] = int(m.group(1))
    if m := FOOTPRINT.search(stderr):
        row["peak_footprint"] = int(m.group(1))
    if Path(out_json).is_file():
        try:
            b = json.loads(Path(out_json).read_text())
            row["first_call_ms"] = b["stages"]["total"]["median_ms"]
            for s in STAGES:
                row[f"{s}_ms"] = b["stages"][s]["median_ms"]
            row["coreml_stages_ms"] = sum(row[f"{s}_ms"] for s in STAGES)
            row["labels"] = b["coreml"]
            row["work"] = b["work"]
            row["backend"] = b["backend"]
            row["samples"] = b["stages"]["total"].get("n", b.get("runs"))
            row["runs"] = b.get("runs")
        except (ValueError, KeyError, TypeError):
            pass
    if Path(status_path).is_file():
        try:
            stages, construction = parse_status(Path(status_path).read_text())
            row["routes"] = {s.get("stage"): s.get("route") for s in stages}
            row["states"] = {s.get("stage"): s.get("state") for s in stages}
            row["timings_ms"] = {s.get("stage"): s.get("timings_ms") for s in stages}
            row["construction"] = {k: construction.get(k) for k in ("success", "nothing_to_prepare")}
        except (ValueError, AttributeError):
            pass
    return row


def row_errors(arm, row, coreml, construct, expect_routes=None, coreml_labels=False):
    """Why a run does not count: a Core ML arm whose stages did not all reach
    Core ML's states, a wait=construct run whose construction group did not
    succeed with work to do, a run whose calls were not all on Core ML when
    that is the point of the arm, the ggml baseline off Metal, battery power,
    or a Metal or cold run that started while ANECompilerService was busy."""
    errors = []
    if row.get("rc") != 0:
        errors.append(f"exit status {row.get('rc')}")
    if row.get("power") != "ac":
        errors.append(f"power source {row.get('power')}, not AC")
    if row.get("compiler_idle") is False:
        errors.append("ANECompilerService did not go idle before the run")
    if "first_call_ms" not in row or not row.get("work"):
        errors.append("no timings or work in --json-out")
    elif not row.get("runs") or row.get("samples") != row.get("runs"):
        errors.append(f"{row.get('samples')} timed calls of {row.get('runs')}")
    backend = row.get("backend") or ""
    if "MTL" not in backend and "Metal" not in backend:
        errors.append(f"the ggml backend is {backend or 'unknown'}, not Metal")
    states = row.get("states")
    if coreml:
        if not states or set(states) != set(COREML_STAGES):
            errors.append(f"the status has no front-end, F0 and HiFT stages ({states})")
        for stage, state in (states or {}).items():
            if state in FAILING_STATES or str(state).startswith("unsupported"):
                errors.append(f"{stage} is {state}")
        if expect_routes and (row.get("routes") or {}) != {s: expect_routes for s in COREML_STAGES}:
            errors.append(f"routes {row.get('routes')}, expected {expect_routes} for every stage")
    else:
        labels = row.get("labels") or {}
        if any(str(labels.get(s, "ggml")) != "ggml" for s in COREML_STAGES):
            errors.append(f"a ggml run used Core ML ({labels})")
    if construct:
        c = row.get("construction") or {}
        if c.get("success") is not True or c.get("nothing_to_prepare") is not False:
            errors.append(f"the construction group did not prepare and succeed ({c})")
        if any(v != "ready" for v in (states or {}).values()) or not states:
            errors.append(f"not every stage is ready after construction ({states})")
    if coreml_labels:
        labels = row.get("labels") or {}
        if not all(str(labels.get(s, "")).startswith("coreml-") for s in COREML_STAGES):
            errors.append(f"not every stage ran on Core ML ({labels})")
    return errors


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
    return collect_row(tag, p.returncode, power, p.stdout, p.stderr, out_json, status)


# What each arm's runs must show (row_errors): whether it is a Core ML arm, a
# wait=construct run, the status route of every stage, and whether every
# call must have run on Core ML.
ARM_RULES = {
    "metal": dict(coreml=False, construct=False),
    "warm_metal": dict(coreml=False, construct=False),
    "cold_prebuilt": dict(coreml=True, construct=False, expect_routes="prebuilt"),
    "cold_generate": dict(coreml=True, construct=False),
    "time_to_ready": dict(coreml=True, construct=True, expect_routes="generated"),
    "prime_generated": dict(coreml=True, construct=True),
    "prime_prebuilt": dict(coreml=True, construct=True, expect_routes="prebuilt"),
    "cached_startup": dict(coreml=True, construct=False, expect_routes="cached", coreml_labels=True),
    "warm_generated": dict(coreml=True, construct=True, expect_routes="cached", coreml_labels=True),
    "warm_prebuilt": dict(coreml=True, construct=True, expect_routes="prebuilt", coreml_labels=True),
}


def verdict_of(summary, rows, expected_counts, arms):
    """The pass rules. Every comparison the requested arms make must be present
    (a missing one fails), every row must count (row errors), every arm must
    have its full sample count, and every run must have done the same work."""
    verdict = {"errors": []}
    metal = (summary.get("metal") or {}).get("first_call_ms")
    for arm in ("cold_prebuilt", "cold_generate"):
        if arm not in arms:
            continue
        cold = (summary.get(arm) or {}).get("first_call_ms")
        if metal and cold:
            verdict[f"{arm}_vs_metal"] = cold["median"] / metal["median"]
        else:
            verdict["errors"].append(f"no {arm} vs Metal comparison")
    if "warm" in arms:
        gen = (summary.get("warm_generated") or {}).get("coreml_stages_ms")
        pre = (summary.get("warm_prebuilt") or {}).get("coreml_stages_ms")
        if gen and pre:
            verdict["warm_generated_vs_prebuilt"] = gen["median"] / pre["median"]
        else:
            verdict["errors"].append("no warm generated vs prebuilt comparison")
    for k, v in list(verdict.items()):
        if k.endswith(("_vs_metal", "_vs_prebuilt")) and v > 1.05:
            verdict["errors"].append(f"{k} {v:.3f} > 1.05")
    for arm, n in expected_counts.items():
        got = sum(1 for r in rows if r["arm"] == arm)
        if got != n:
            verdict["errors"].append(f"{arm}: {got} of {n} runs")
    works = {json.dumps(r.get("work"), sort_keys=True) for r in rows}
    if len(works) != 1:
        verdict["errors"].append(f"the runs did different work: {sorted(works)}")
    for r in rows:
        for e in r.get("errors") or []:
            verdict["errors"].append(f"{r['tag']}: {e}")
    verdict["all_on_ac"] = all(r.get("power") == "ac" for r in rows)
    verdict["pass"] = not verdict["errors"]
    return verdict


def arm_counts(pinned, arms, runs):
    """Each requested arm's run count: the manifest's, or with --runs N, N for
    the Metal and cold arms and N // 2 (at least 1) for the others."""
    if runs:
        return {arm: runs if arm in COLD_ARMS else max(1, runs // 2) for arm in arms}
    missing = [arm for arm in arms if not isinstance(pinned.get(arm), int) or pinned[arm] < 1]
    if missing:
        sys.exit(f"workloads.cosyvoice3.runs in {MANIFEST} has no run count for {', '.join(missing)}")
    return {arm: pinned[arm] for arm in arms}


def run_order(counts):
    """The Metal and cold runs, one round at a time (Metal, cold prebuilt, cold
    generated), so drift in the machine's load over the benchmark reaches the
    Metal baseline and the cold arms alike (an arm with fewer runs sits out the
    last rounds); then the time-to-ready runs."""
    cold = [arm for arm in COLD_ARMS if arm in counts]
    rounds = max((counts[arm] for arm in cold), default=0)
    order = [(arm, i) for i in range(rounds) for arm in cold if i < counts[arm]]
    order += [("time_to_ready", i) for i in range(counts.get("time_to_ready", 0))]
    return order


def check_fixture(fixture, pinned):
    """The voice and tokens must be the manifest's pinned workload."""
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
    ap.add_argument("--runs", type=int,
                    help="runs of each Metal and cold arm, half that of the others (default: the manifest's)")
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    workload = json.loads(MANIFEST.read_text())["workloads"]["cosyvoice3"]
    check_fixture(a.fixture, workload["fixture"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [x for x in a.arms.split(",") if x]
    counts = arm_counts(workload.get("runs") or {}, arms, a.runs)
    hosts = Path(tempfile.mkdtemp(prefix="cosyvoice3-bench-hosts-"))
    results = out / "results.jsonl"
    rows = []

    def record(arm, row):
        row["arm"] = arm
        row["errors"] = row_errors(arm, row, **ARM_RULES[arm])
        rows.append(row)
        with results.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    plain = model_dir(a, out, "ggml", prebuilt=False)
    for arm, i in run_order(counts):
        idle = wait_compiler_idle()
        if arm == "metal":
            row = run_bench(a.bench, a, plain, out, f"metal-{i}", env_extra={"COSYVOICE_COREML_DISABLE": "1"})
            row["compiler_idle"] = idle
            record("metal", row)
            continue
        binary, e5rt = fresh_identity(a.bench, hosts)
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
            row["compiler_idle"] = idle
            row["cache_bytes"] = tree_bytes(cache)
            row["e5rt_bytes"] = tree_bytes(e5rt)
            record(arm, row)
        finally:
            drop_identity(binary, hosts)
            shutil.rmtree(cache, ignore_errors=True)
            if scratch:
                shutil.rmtree(scratch, ignore_errors=True)
    if "cached_startup" in arms or "warm" in arms:
        binary, e5rt = fresh_identity(a.bench, hosts)
        cache = Path(tempfile.mkdtemp(prefix="cosyvoice3-primed-cache-", dir=out))
        pre = model_dir(a, out, "warm", prebuilt=True)
        try:
            primed = ["--coreml-cache-dir", str(cache), "--coreml-wait", "construct", "--coreml-prewarm", "all"]
            generated = primed + ["--coreml-ignore-prebuilt"]
            record("prime_generated", run_bench(binary, a, plain, out, "prime-generated", generated))
            record("prime_prebuilt", run_bench(binary, a, pre, out, "prime-prebuilt", primed))
            if "cached_startup" in arms:
                for i in range(counts["cached_startup"]):
                    row = run_bench(binary, a, plain, out, f"cached-{i}",
                                    ["--coreml-cache-dir", str(cache), "--coreml-ignore-prebuilt"])
                    row["cache_bytes"] = tree_bytes(cache)
                    row["e5rt_bytes"] = tree_bytes(e5rt)
                    record("cached_startup", row)
            if "warm" in arms:
                for i in range(counts["warm"]):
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
            "peak_footprint", "cache_bytes", "e5rt_bytes")
    for arm in sorted({r["arm"] for r in rows}):
        sel = [r for r in rows if r["arm"] == arm]
        summary[arm] = {k: stats(sel, k) for k in keys}
        summary[arm]["labels"] = sorted({json.dumps(r.get("labels"), sort_keys=True) for r in sel})
        summary[arm]["routes"] = sorted({json.dumps(r.get("routes"), sort_keys=True) for r in sel})
        summary[arm]["power"] = sorted({r["power"] for r in sel})
        summary[arm]["states"] = sorted({json.dumps(r.get("states"), sort_keys=True) for r in sel})
        summary[arm]["timings_ms"] = [r.get("timings_ms") for r in sel]
        summary[arm]["failed"] = sum(1 for r in sel if r.get("errors"))
    expected = {arm: counts[arm] for arm in (*COLD_ARMS, "time_to_ready", "cached_startup") if arm in counts}
    if "cached_startup" in arms or "warm" in arms:
        expected["prime_generated"] = expected["prime_prebuilt"] = 1
    if "warm" in arms:
        expected["warm_generated"] = expected["warm_prebuilt"] = expected["warm_metal"] = counts["warm"]
    verdict = verdict_of(summary, rows, expected, arms)
    (out / "summary.json").write_text(json.dumps({"summary": summary, "verdict": verdict}, indent=1) + "\n")
    print(json.dumps(verdict))
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
