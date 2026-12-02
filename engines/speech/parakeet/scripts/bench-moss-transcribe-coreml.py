#!/usr/bin/env python3
"""MOSS-Transcribe Core ML encoder benchmark on the pinned workload.

Reads workloads["moss-transcribe"] of scripts/coreml/bench-manifest.json
(the model tier, the WAV and their digests, the window and the request),
checks both files, then runs bench-moss-transcribe-coreml:

  - first call, `metal` (Core ML off) and `cold-generate` (default options,
    an empty cache directory at a fresh path, the GGUF with no bundle
    beside it): each run is a new process in a fresh host identity
    (scripts/coreml/fresh-host.sh), so the Neural Engine and GPU caches are
    cold, started once ANECompilerService is idle. The first call is the
    engine's construction plus its first transcription; the median and the
    median absolute deviation of each configuration, and the cold-generate
    median against the Metal one (pass: at most 1.05x);
  - warm, one 30 s window: the generated encoder (from one cold-generate
    run's cache) and the exporter's fp16 bundle of the same GGUF
    (--prebuilt-dir: the bundle beside a link to the GGUF), each against the
    ggml encoder on Metal (pass: the generated encoder within 5 % of the
    bundle).

Prints a markdown table and writes every run to --json.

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


def run_first_call(bench, mode, gguf, wav, work, index):
    """One first-call process in a fresh host identity; its JSON report."""
    host = json.loads(subprocess.run([str(FRESH_HOST), "new", str(bench)], capture_output=True, text=True,
                                     check=True).stdout)
    cache = work / f"cache-{mode}-{index}"
    env = dict(os.environ, MOSS_TRANSCRIBE_COREML_MODEL=str(gguf), MOSS_TRANSCRIBE_BENCH_FIRST_CALL=mode)
    if mode == "generate":
        env["MOSS_TRANSCRIBE_COREML_CACHE_DIR"] = str(cache)
    try:
        wait_ane_idle()
        proc = subprocess.run([host["binary"], str(wav)], capture_output=True, text=True, env=env, check=False)
    finally:
        subprocess.run([str(FRESH_HOST), "cleanup", host["id"]], capture_output=True, check=False)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if proc.returncode != 0 or not lines:
        sys.exit(f"{mode} run {index} failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    report = json.loads(lines[-1])
    report["run"] = index
    report["cache"] = str(cache) if mode == "generate" else None
    return report


def run_warm(bench, gguf, wav, cache=None):
    """The warm-window row (ggml Metal ms, Core ML ms, agreement, label)."""
    env = dict(os.environ, MOSS_TRANSCRIBE_COREML_MODEL=str(gguf))
    env.pop("MOSS_TRANSCRIBE_BENCH_FIRST_CALL", None)
    if cache:
        env["MOSS_TRANSCRIBE_COREML_CACHE_DIR"] = str(cache)
    else:
        env.pop("MOSS_TRANSCRIBE_COREML_CACHE_DIR", None)
    wait_ane_idle()
    proc = subprocess.run([str(bench), str(wav)], capture_output=True, text=True, env=env, check=False)
    row = re.search(r"^\| MOSS-Transcribe encoder \| [^|]+\| ([\d.]+) ms \| ([\d.]+) ms \| [\d.]+x \| ([\d.]+) \| (\S+) \|",
                    proc.stdout, re.M)
    if proc.returncode != 0 or not row:
        sys.exit(f"warm run failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return {"ggml_ms": float(row.group(1)), "coreml_ms": float(row.group(2)), "agreement": float(row.group(3)),
            "label": row.group(4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, type=Path, help="the bench-moss-transcribe-coreml binary")
    ap.add_argument("--prebuilt-dir", required=True, type=Path,
                    help="a directory holding the exporter's fp16 bundle beside a link to the pinned GGUF")
    ap.add_argument("--models", type=Path, default=Path(os.environ.get("QVAC_BENCH_MODELS", "~/tether/models")))
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--runs", type=int, help="runs per first-call configuration (default: the manifest's)")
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

    work = Path(tempfile.mkdtemp(prefix="moss-transcribe-bench-"))
    try:
        alone = work / "model"
        alone.mkdir()
        (alone / gguf.name).symlink_to(gguf)
        runs = {"metal": [], "generate": []}
        counts = {"metal": args.runs or workload["runs"]["metal"],
                  "generate": args.runs or workload["runs"]["cold_generate"]}
        # Interleaved, so drift over the session affects both alike.
        for i in range(max(counts.values())):
            for mode in ("metal", "generate"):
                if i < counts[mode]:
                    r = run_first_call(args.bench, mode, alone / gguf.name, wav, work, i)
                    runs[mode].append(r)
                    print(f"[{mode} {i}] first call {r['first_call_ms']:.0f} ms (construct {r['construct_ms']:.0f}), "
                          f"{r['encoder_backend']}, pending {r['coreml_pending']}", file=sys.stderr)
                    if mode == "generate" and i + 1 < counts[mode]:
                        shutil.rmtree(r["cache"], ignore_errors=True)
        warm_generated = run_warm(args.bench, alone / gguf.name, wav, runs["generate"][-1]["cache"])
        warm_prebuilt = run_warm(args.bench, prebuilt_gguf, wav)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    summary = {}
    for mode, label in (("metal", "Metal"), ("generate", "cold-generate")):
        first = [r["first_call_ms"] for r in runs[mode]]
        total = [r["total_ms"] for r in runs[mode]]
        summary[mode] = {"first_call": median_mad(first), "total": median_mad(total), "label": label}
    ratio = summary["generate"]["first_call"][0] / summary["metal"]["first_call"][0]
    warm_ratio = warm_generated["coreml_ms"] / warm_prebuilt["coreml_ms"]
    ready = statistics.median(r["ready_ms"] for r in runs["generate"])
    cache_bytes = statistics.median(r["cache_bytes"] for r in runs["generate"])

    print(f"MOSS-Transcribe {workload['tier']}, {workload['audio']['path']} (one {workload['window_seconds']} s "
          f"window), default request, {len(runs['metal'])} + {len(runs['generate'])} runs\n")
    print("| configuration | first call (median) | MAD | construct + first call (median) | MAD | encoder |")
    print("|---|---:|---:|---:|---:|---|")
    for mode in ("metal", "generate"):
        s = summary[mode]
        backends = sorted({r["encoder_backend"] + (" (pending)" if r["coreml_pending"] else "") for r in runs[mode]})
        print(f"| {s['label']} | {s['first_call'][0]:.0f} ms | {s['first_call'][1]:.0f} ms | {s['total'][0]:.0f} ms "
              f"| {s['total'][1]:.0f} ms | {', '.join(backends)} |")
    print(f"\ncold-generate / Metal first call: {ratio:.3f}x (band {FIRST_CALL_BAND}x): "
          f"{'PASS' if ratio <= FIRST_CALL_BAND else 'FAIL'}; generated encoder ready after {ready / 1000:.1f} s "
          f"(median), cache {cache_bytes / 1048576:.1f} MiB")
    print("\n| warm, one 30 s window | ggml Metal | Core ML | agreement | placement |")
    print("|---|---:|---:|---:|---|")
    for name, w in (("generated encoder", warm_generated), ("exporter fp16 bundle", warm_prebuilt)):
        print(f"| {name} | {w['ggml_ms']:.1f} ms | {w['coreml_ms']:.1f} ms | {w['agreement']:.6f} | {w['label']} |")
    print(f"\ngenerated / exporter fp16 warm: {warm_ratio:.3f}x (band {WARM_BAND}x): "
          f"{'PASS' if warm_ratio <= WARM_BAND else 'FAIL'}")
    if args.json:
        args.json.write_text(json.dumps({"workload": workload, "runs": runs, "warm": {
            "generated": warm_generated, "prebuilt": warm_prebuilt}, "first_call_ratio": ratio,
            "warm_ratio": warm_ratio}, indent=2) + "\n")
    return 0 if ratio <= FIRST_CALL_BAND and warm_ratio <= WARM_BAND else 1


if __name__ == "__main__":
    sys.exit(main())
