#!/usr/bin/env python3
"""MOSS-Transcribe Core ML encoder benchmark on the pinned workload.

Reads workloads["moss-transcribe"] of scripts/coreml/bench-manifest.json
(the model tier, the WAV and their digests, the window, the request and the
run counts), checks both files, then runs bench-moss-transcribe-coreml with
ggml on the explicit Metal backend in every case (each report names the
resolved device, and a run on any other device fails the benchmark):

  - first call, `metal` (Core ML off) and `cold-generate` (default options,
    an empty cache directory at a fresh path, the GGUF with no bundle
    beside it), interleaved: each run is a new process in a fresh host
    identity (scripts/coreml/fresh-host.sh), so the Neural Engine and GPU
    caches are cold, started once ANECompilerService is idle. The first call
    is the engine's construction plus its first transcription; the gate is
    the cold-generate median of that whole call against the Metal one (pass:
    at most 1.05x), with the transcription alone as a breakdown. Each
    cold-generate process then waits for the encoder and transcribes again
    (in-memory-ready, the same process);
  - time-to-ready: wait = construct, prewarm = all into an empty cache, in a
    fresh identity; the construction group must report the encoder ready;
  - cached startup: one priming process (prewarm = all, wait = construct,
    encoder ready) in a fresh identity, then new processes of that same
    identity and cache with default options;
  - warm, one 30 s window: processes alternate between the generated encoder
    (from a cold-generate run's cache) and the exporter's fp16 bundle of the
    same GGUF (--prebuilt-dir: the bundle beside a link to the GGUF); the
    median Core ML window of each against the other (pass: the generated
    encoder within 5 % of the bundle).

Every first-call report carries the footprint, maximum RSS and the time the
encoder spent deferred(memory); each identity's e5rt bytes are read before
its caches are deleted. The power source is recorded at the start and the
end; a run off AC power fails unless --allow-battery.

Prints markdown tables and writes every run to --json.

  bench-moss-transcribe-coreml.py --bench build/bench-moss-transcribe-coreml \\
      --prebuilt-dir ~/tether/models/moss-transcribe/prebuilt --json out.json

Run it on an otherwise idle machine on AC power.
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
MANIFEST = SPEECH / "scripts" / "coreml" / "bench-manifest.json"
FRESH_HOST = SPEECH / "scripts" / "coreml" / "fresh-host.sh"
FIRST_CALL_BAND = 1.05
WARM_BAND = 1.05
ANE_IDLE_PCT = 5.0
ANE_IDLE_TIMEOUT_S = 600
METAL_DEVICES = ("MTL", "Metal")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pinned_file(entry, models):
    path = (SPEECH if entry["root"] == "repo" else models) / entry["path"]
    if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
        sys.exit(f"{path}: missing, or not the pinned {entry['bytes']} bytes / sha256 {entry['sha256']}")
    return path


def ane_compiler_cpu():
    out = subprocess.run(["ps", "-axo", "%cpu=,comm="], capture_output=True, text=True, check=False).stdout
    return sum(float(line.split(None, 1)[0]) for line in out.splitlines()
               if line.strip() and line.strip().endswith("ANECompilerService"))


def wait_ane_idle():
    deadline = time.monotonic() + ANE_IDLE_TIMEOUT_S
    while ane_compiler_cpu() >= ANE_IDLE_PCT:
        if time.monotonic() > deadline:
            sys.exit("ANECompilerService stayed busy")
        time.sleep(2)


def median_mad(values):
    med = statistics.median(values)
    return med, statistics.median(abs(v - med) for v in values)


def power_source():
    """The power source pmset reports ("AC Power", "Battery Power"), or "unknown"."""
    out = subprocess.run(["pmset", "-g", "ps"], capture_output=True, text=True, check=False).stdout
    m = re.search(r"drawing from '([^']+)'", out)
    return m.group(1) if m else "unknown"


def check_report(mode, report):
    """Why a first-call report does not count (None when it does)."""
    device = report.get("ggml_device", "")
    if not any(device.startswith(d) for d in METAL_DEVICES):
        return f"{mode}: ggml ran on '{device}', not Metal"
    if mode != "metal" and (report.get("fit_route") != "generate" or report.get("fit_disabled_reason")):
        return f"{mode}: fit plans route {report.get('fit_route')} (disabled '{report.get('fit_disabled_reason')}')"
    return None


class Hosts:
    """Host identities from fresh-host.sh; e5rt bytes are read before cleanup."""

    def __init__(self, bench):
        self.bench = bench

    def new(self):
        return json.loads(subprocess.run([str(FRESH_HOST), "new", str(self.bench)], capture_output=True, text=True,
                                         check=True).stdout)

    def cleanup(self, host):
        out = subprocess.run([str(FRESH_HOST), "caches", host["id"]], capture_output=True, text=True,
                             check=False).stdout
        e5rt = sum(directory_bytes(Path(line)) for line in out.splitlines() if line.strip())
        subprocess.run([str(FRESH_HOST), "cleanup", host["id"]], capture_output=True, check=False)
        return e5rt


def directory_bytes(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else 0


def run_process(binary, wav, gguf, mode=None, cache=None):
    """One bench process; its stdout. Exits on failure."""
    env = dict(os.environ, MOSS_TRANSCRIBE_COREML_MODEL=str(gguf))
    env.pop("MOSS_TRANSCRIBE_BENCH_FIRST_CALL", None)
    env.pop("MOSS_TRANSCRIBE_COREML_CACHE_DIR", None)
    if mode:
        env["MOSS_TRANSCRIBE_BENCH_FIRST_CALL"] = mode
    if cache:
        env["MOSS_TRANSCRIBE_COREML_CACHE_DIR"] = str(cache)
    wait_ane_idle()
    proc = subprocess.run([str(binary), str(wav)], capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        sys.exit(f"{mode or 'warm'} run failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def first_call_report(stdout, mode):
    lines = [line for line in stdout.splitlines() if line.startswith("{")]
    if not lines:
        sys.exit(f"{mode}: no report")
    report = json.loads(lines[-1])
    why = check_report(mode, report)
    if why:
        sys.exit(why)
    return report


def warm_row(stdout):
    """The warm-window row (ggml device, ggml ms, Core ML ms, agreement, label)."""
    row = re.search(r"^\| MOSS-Transcribe encoder \| [^|]+\| (\S+) \| ([\d.]+) ms \| ([\d.]+) ms \| [\d.]+x \| "
                    r"([\d.]+) \| (\S+) \|", stdout, re.M)
    if not row:
        sys.exit(f"warm run printed no row:\n{stdout}")
    r = {"ggml_device": row.group(1), "ggml_ms": float(row.group(2)), "coreml_ms": float(row.group(3)),
         "agreement": float(row.group(4)), "label": row.group(5)}
    if not any(r["ggml_device"].startswith(d) for d in METAL_DEVICES):
        sys.exit(f"warm: ggml ran on '{r['ggml_device']}', not Metal")
    return r


def session(counts, first_call, warm):
    """Runs every case in protocol order. first_call(mode, host_key, cache_key)
    returns a report (host_key None: a fresh identity cleaned up after the
    run; a key: that identity, kept until the session ends); warm(which)
    returns a warm row for "generated" or "prebuilt"."""
    runs = {"metal": [], "generate": [], "ready": [], "prime": [], "cached": []}
    # Interleaved, so drift over the session affects both alike.
    for i in range(max(counts["metal"], counts["cold_generate"])):
        if i < counts["metal"]:
            runs["metal"].append(first_call("metal", None, None))
        if i < counts["cold_generate"]:
            runs["generate"].append(first_call("generate", None, "generate" if i == 0 else None))
    for _ in range(counts["time_to_ready"]):
        runs["ready"].append(first_call("ready", None, None))
    runs["prime"].append(first_call("prime", "primed", "primed"))
    for _ in range(counts["cached_startup"]):
        runs["cached"].append(first_call("cached", "primed", "primed"))
    warm_runs = {"generated": [], "prebuilt": []}
    for i in range(counts["warm_processes"]):
        order = ("generated", "prebuilt") if i % 2 == 0 else ("prebuilt", "generated")
        for which in order:
            warm_runs[which].append(warm(which))
    return runs, warm_runs


def summarize(runs, warm_runs, in_memory_count):
    """Medians and the pass rules: the cold-generate full first call
    (construction + transcription) within FIRST_CALL_BAND of Metal's, and the
    generated encoder's warm window within WARM_BAND of the exporter bundle's."""
    s = {}
    for mode in ("metal", "generate", "cached"):
        s[mode] = {"total": median_mad([r["total_ms"] for r in runs[mode]]),
                   "first_call": median_mad([r["first_call_ms"] for r in runs[mode]]),
                   "construct": median_mad([r["construct_ms"] for r in runs[mode]])}
    s["ready"] = median_mad([r["ready_ms"] for r in runs["ready"]])
    in_memory = [ms for r in runs["generate"] for ms in r["in_memory_ms"]]
    s["in_memory"] = {"ms": in_memory, "median_mad": median_mad(in_memory) if in_memory else None,
                      "complete": all(len(r["in_memory_ms"]) >= in_memory_count for r in runs["generate"])}
    every = [r for mode in runs for r in runs[mode]]
    s["deferred_ms_max"] = max(r["deferred_ms"] for r in every)
    s["footprint_peak_max"] = max(r["phys_footprint_peak"] for r in every)
    s["max_rss_max"] = max(r["max_rss"] for r in every)
    s["first_call_ratio"] = s["generate"]["total"][0] / s["metal"]["total"][0]
    s["first_call_transcription_ratio"] = s["generate"]["first_call"][0] / s["metal"]["first_call"][0]
    s["warm_generated_ms"] = statistics.median(w["coreml_ms"] for w in warm_runs["generated"])
    s["warm_prebuilt_ms"] = statistics.median(w["coreml_ms"] for w in warm_runs["prebuilt"])
    s["warm_ratio"] = s["warm_generated_ms"] / s["warm_prebuilt_ms"]
    s["pass"] = s["first_call_ratio"] <= FIRST_CALL_BAND and s["warm_ratio"] <= WARM_BAND and s["in_memory"]["complete"]
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, type=Path, help="the bench-moss-transcribe-coreml binary")
    ap.add_argument("--prebuilt-dir", required=True, type=Path,
                    help="a directory holding the exporter's fp16 bundle beside a link to the pinned GGUF")
    ap.add_argument("--models", type=Path, default=Path(os.environ.get("QVAC_BENCH_MODELS", "~/tether/models")))
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--runs", type=int, help="runs per cold first-call configuration (default: the manifest's)")
    ap.add_argument("--allow-battery", action="store_true", help="do not fail a session run off AC power")
    ap.add_argument("--json", type=Path, help="write every run here")
    args = ap.parse_args()

    workload = json.loads(args.manifest.read_text())["workloads"]["moss-transcribe"]
    models = args.models.expanduser()
    gguf = pinned_file(workload["model"], models)
    wav = pinned_file(workload["audio"], models)
    prebuilt_dir = args.prebuilt_dir.expanduser()
    prebuilt_gguf = prebuilt_dir / gguf.name
    bundle = prebuilt_dir / gguf.name.replace(f"-{workload['tier']}.gguf", "-encoder.mlmodelc")
    if not bundle.is_dir() or not prebuilt_gguf.exists() or prebuilt_gguf.resolve() != gguf.resolve():
        sys.exit(f"{prebuilt_dir} must hold {bundle.name} beside a link to {gguf}")
    counts = dict(workload["runs"])
    if args.runs:
        counts["metal"] = counts["cold_generate"] = args.runs

    power = {"start": power_source()}
    hosts = Hosts(args.bench)
    kept = {}
    caches = {}
    e5rt = []
    work = Path(tempfile.mkdtemp(prefix="moss-transcribe-bench-"))
    try:
        alone = work / "model"
        alone.mkdir()
        (alone / gguf.name).symlink_to(gguf)
        serial = iter(range(1 << 30))

        def first_call(mode, host_key, cache_key):
            host = kept.get(host_key) if host_key else None
            if host is None:
                host = hosts.new()
                if host_key:
                    kept[host_key] = host
            cache = None
            if mode != "metal":
                cache = caches.get(cache_key) if cache_key else None
                if cache is None:
                    cache = work / f"cache-{mode}-{next(serial)}"
                    if cache_key:
                        caches[cache_key] = cache
            try:
                report = first_call_report(run_process(host["binary"], wav, alone / gguf.name, mode, cache), mode)
            finally:
                if not host_key:
                    e5rt.append(hosts.cleanup(host))
            if cache is not None and not cache_key:
                shutil.rmtree(cache, ignore_errors=True)
            print(f"[{mode}] total {report['total_ms']:.0f} ms (construct {report['construct_ms']:.0f}), "
                  f"{report['ggml_device']}, {report['encoder_backend'] or '-'}", file=sys.stderr)
            return report

        def warm(which):
            if which == "generated":
                return warm_row(run_process(args.bench, wav, alone / gguf.name, cache=caches["generate"]))
            return warm_row(run_process(args.bench, wav, prebuilt_gguf))

        runs, warm_runs = session(counts, first_call, warm)
    finally:
        for host in kept.values():
            e5rt.append(hosts.cleanup(host))
        shutil.rmtree(work, ignore_errors=True)
    power["end"] = power_source()

    s = summarize(runs, warm_runs, 5)
    on_ac = power["start"] == "AC Power" and power["end"] == "AC Power"
    print(f"MOSS-Transcribe {workload['tier']}, {workload['audio']['path']} (one {workload['window_seconds']} s "
          f"window), default request, ggml on {runs['metal'][0]['ggml_device']}, power {power['start']} -> "
          f"{power['end']}\n")
    print("| configuration | runs | construct + first call (median) | MAD | first call | construct |")
    print("|---|---:|---:|---:|---:|---:|")
    for mode, label in (("metal", "Metal"), ("generate", "cold-generate"), ("cached", "cached startup")):
        t = s[mode]
        print(f"| {label} | {len(runs[mode])} | {t['total'][0]:.0f} ms | {t['total'][1]:.0f} ms "
              f"| {t['first_call'][0]:.0f} ms | {t['construct'][0]:.0f} ms |")
    print(f"| time-to-ready (construct, prewarm all) | {len(runs['ready'])} | {s['ready'][0]:.0f} ms "
          f"| {s['ready'][1]:.0f} ms | | |")
    im = s["in_memory"]
    if im["median_mad"]:
        print(f"| in-memory-ready | {len(im['ms'])} | {im['median_mad'][0]:.0f} ms | {im['median_mad'][1]:.0f} ms "
              f"| | |")
    print(f"\ncold-generate / Metal full first call: {s['first_call_ratio']:.3f}x (band {FIRST_CALL_BAND}x): "
          f"{'PASS' if s['first_call_ratio'] <= FIRST_CALL_BAND else 'FAIL'} (transcription alone "
          f"{s['first_call_transcription_ratio']:.3f}x); deferred(memory) at most {s['deferred_ms_max']:.0f} ms; "
          f"peak footprint {s['footprint_peak_max'] / 1048576:.0f} MiB, max RSS {s['max_rss_max'] / 1048576:.0f} MiB; "
          f"e5rt {max(e5rt, default=0) / 1048576:.1f} MiB per identity (largest)")
    print(f"\n| warm, one 30 s window, {counts['warm_processes']} alternating processes each | Core ML (median) |")
    print("|---|---:|")
    print(f"| generated encoder | {s['warm_generated_ms']:.1f} ms |")
    print(f"| exporter fp16 bundle | {s['warm_prebuilt_ms']:.1f} ms |")
    print(f"\ngenerated / exporter fp16 warm: {s['warm_ratio']:.3f}x (band {WARM_BAND}x): "
          f"{'PASS' if s['warm_ratio'] <= WARM_BAND else 'FAIL'}")
    if not on_ac:
        print(f"\nnot on AC power for the whole session ({power['start']} -> {power['end']})")
    if args.json:
        args.json.write_text(json.dumps({"workload": workload, "power": power, "runs": runs, "warm": warm_runs,
                                         "e5rt_bytes": e5rt, "summary": s}, indent=2) + "\n")
    return 0 if s["pass"] and (on_ac or args.allow_battery) else 1


if __name__ == "__main__":
    sys.exit(main())
