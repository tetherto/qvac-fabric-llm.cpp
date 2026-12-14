#!/usr/bin/env python3
"""Core ML benchmark of the MOSS speech tokenizer and SoundEffect VAE.

Runs each configuration of the Core ML load-time benchmark protocol in its own
process (bench-moss-coreml with MOSS_BENCH_SAMPLE) and aggregates the samples:

  metal          Core ML off, the first unit                        N=10
  cold-generate  fresh host identity, empty cache, default options  N=10
  time-to-ready  fresh identity, empty cache, prewarm=all,
                 wait=construct; the construction group must report
                 the stage ready                                    N=5
  cached-startup one priming process (prewarm=all, wait=construct),
                 then new processes with the same identity and
                 cache, default options; the first unit             N=5
  in-memory-ready the same identity and cache, after coreml_wait()  N=5
  exporter fp16  the exporter's fp16 export as a bundle next to the
                 GGUF, after coreml_wait()                          N=5

A unit is one full 30 s tokenizer segment, or one 30 s VAE decode acquired the
way SoundEffectEngine acquires it. The report gives medians and the median
absolute deviation, the backend each sample ran on and its route, peak
phys_footprint and max RSS, and the cache and e5rt bytes on disk, and applies
the pass rules: the cold first-unit median within 1.05 x the Metal median, and
the warm median within 5 % of the exporter's fp16 export (or faster).

Run it on AC power on an idle machine, e.g. under the lane's quiet mode:

  bench-moss-coreml.py --bench build/bench-moss-coreml \\
      --tokenizer moss-speech-tokenizer-f16.gguf --vae moss-sfx-vae-f16.gguf \\
      --python <coremltools python> --out results/
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEECH_ROOT = HERE.parents[1]
FRESH_HOST = SPEECH_ROOT / "scripts" / "coreml" / "fresh-host.sh"
RUNS = {"metal": 10, "cold": 10, "ready": 5, "cached": 5}
COLD_BAND = 1.05
WARM_BAND = 1.05
STAGES = {
    "tokenizer": {"env": "MOSS_SPEECH_COREML_CODEC", "exporter": "export-moss-speech-tokenizer-coreml.py",
                  "exporter_args": []},
    "vae": {"env": "MOSS_SFX_COREML_MODEL", "exporter": "export-moss-sfx-coreml.py",
            "exporter_args": ["--stage", "vae"]},
}


def fresh_host(binary: Path) -> dict:
    out = subprocess.run([str(FRESH_HOST), "new", str(binary)], check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def cleanup_host(host: dict) -> None:
    subprocess.run([str(FRESH_HOST), "cleanup", host["id"]], check=False, capture_output=True)


def directory_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).lstat().st_size
            except OSError:
                pass
    return total


def run_sample(binary: str, config: str, stage: str, gguf: Path, cache: Path) -> dict:
    env = dict(os.environ)
    for spec in STAGES.values():
        env.pop(spec["env"], None)
    env.update({"MOSS_BENCH_SAMPLE": config, "MOSS_BENCH_CACHE": str(cache), STAGES[stage]["env"]: str(gguf)})
    out = subprocess.run([binary], env=env, capture_output=True, text=True)
    for line in out.stdout.splitlines():
        if line.startswith("sample: "):
            sample = json.loads(line[len("sample: "):])
            sample["rc"] = out.returncode
            return sample
    raise RuntimeError(f"{stage} {config}: no sample (rc {out.returncode}): {out.stderr[-2000:]}")


def fresh_sample(bench: Path, config: str, stage: str, gguf: Path, work: Path) -> dict:
    host = fresh_host(bench)
    cache = Path(tempfile.mkdtemp(prefix="cache-", dir=work))
    try:
        sample = run_sample(host["binary"], config, stage, gguf, cache)
        sample["e5rt_bytes"] = directory_bytes(Path(host["cache"]))
        return sample
    finally:
        cleanup_host(host)
        shutil.rmtree(cache, ignore_errors=True)


def staged_bundle(stage: str, gguf: Path, python: str, work: Path) -> Path:
    dir = work / f"exporter-{stage}"
    dir.mkdir(parents=True, exist_ok=True)
    staged = dir / gguf.name
    if not staged.exists():
        staged.symlink_to(gguf.resolve())
    spec = STAGES[stage]
    # The exporter names the package and the compiled bundle after the
    # sidecar the engine looks for next to the GGUF.
    subprocess.run([python, "-B", str(HERE / spec["exporter"]), "--gguf", str(staged), "--compile-dir", str(dir),
                    *spec["exporter_args"]], check=True)
    return staged


def bench_stage(stage: str, gguf: Path, bench: Path, python: str, work: Path, log, configs: set[str]) -> list[dict]:
    samples = []

    def keep(sample: dict, config: str) -> None:
        sample["protocol"] = config
        samples.append(sample)
        log.write(json.dumps(sample) + "\n")
        log.flush()
        print(f"{stage} {config}: {json.dumps(sample)}", flush=True)

    for config, protocol in (("metal", "metal"), ("cold", "cold-generate"), ("ready", "time-to-ready")):
        if config not in configs:
            continue
        for _ in range(RUNS[config]):
            keep(fresh_sample(bench, config, stage, gguf, work), protocol)

    if "cached" in configs:
        bench_cached(stage, gguf, bench, work, keep)
    if "bundle" in configs:
        bench_bundle(stage, gguf, bench, python, work, keep)
    return samples


def bench_cached(stage: str, gguf: Path, bench: Path, work: Path, keep) -> None:
    host = fresh_host(bench)
    cache = Path(tempfile.mkdtemp(prefix="cache-", dir=work))
    try:
        prime = run_sample(host["binary"], "prime", stage, gguf, cache)
        if not prime.get("construction_ready"):
            raise RuntimeError(f"{stage}: the priming process did not report the stage ready: {prime}")
        for _ in range(RUNS["cached"]):
            keep(run_sample(host["binary"], "cached", stage, gguf, cache), "cached-startup")
        warm = run_sample(host["binary"], "warm", stage, gguf, cache)
        warm["cache_dir_bytes"] = directory_bytes(cache)
        warm["e5rt_bytes"] = directory_bytes(Path(host["cache"]))
        keep(warm, "in-memory-ready")
    finally:
        cleanup_host(host)
        shutil.rmtree(cache, ignore_errors=True)


def bench_bundle(stage: str, gguf: Path, bench: Path, python: str, work: Path, keep) -> None:
    staged = staged_bundle(stage, gguf, python, work)
    host = fresh_host(bench)
    cache = Path(tempfile.mkdtemp(prefix="cache-", dir=work))
    try:
        sample = run_sample(host["binary"], "bundle", stage, staged, cache)
        if sample.get("route") != "prebuilt" or not sample.get("label", "").startswith("coreml"):
            raise RuntimeError(f"{stage}: the exporter's bundle did not serve the samples: {sample}")
        keep(sample, "exporter fp16")
    finally:
        cleanup_host(host)
        shutil.rmtree(cache, ignore_errors=True)


def median_mad(values: list[float]) -> tuple[float, float]:
    m = statistics.median(values)
    return m, statistics.median(abs(v - m) for v in values)


def counts(samples: list[dict], key: str) -> str:
    seen: dict[str, int] = {}
    for s in samples:
        value = str(s.get(key, ""))
        seen[value] = seen.get(value, 0) + 1
    return ", ".join(f"{k} x{v}" for k, v in sorted(seen.items()))


def report(stage: str, samples: list[dict]) -> tuple[str, bool]:
    by = {}
    for s in samples:
        by.setdefault(s["protocol"], []).append(s)
    lines = [f"### {samples[0]['stage']}", "",
             "| configuration | N | median | MAD | ran on | route | peak footprint (MiB) | max RSS (MiB) |",
             "|---|---:|---:|---:|---|---|---:|---:|"]
    medians = {}
    for protocol in ("metal", "cold-generate", "time-to-ready", "cached-startup", "in-memory-ready", "exporter fp16"):
        group = by.get(protocol, [])
        if not group:
            continue
        if protocol in ("in-memory-ready", "exporter fp16"):
            values = [v for s in group for v in s["samples_ms"]]
        elif protocol == "time-to-ready":
            values = [s["construct_ms"] for s in group]
        else:
            values = [s["first_ms"] for s in group]
        m, mad = median_mad(values)
        medians[protocol] = m
        ran_on = counts(group, "label") if protocol != "time-to-ready" else \
            f"ready x{sum(1 for s in group if s.get('construction_ready'))}/{len(group)}"
        footprint = statistics.median(s["peak_footprint"] for s in group) / 2**20
        rss = statistics.median(s["max_rss"] for s in group) / 2**20
        lines.append(f"| {protocol} | {len(values)} | {m:.1f} ms | {mad:.1f} ms | {ran_on} | {counts(group, 'route')} "
                     f"| {footprint:.0f} | {rss:.0f} |")
    warm = by.get("in-memory-ready", [{}])[0]
    lines += ["", f"Disk: cache directory {warm.get('cache_dir_bytes', 0) / 2**20:.1f} MiB, "
                  f"e5rt caches {warm.get('e5rt_bytes', 0) / 2**20:.1f} MiB (primed identity)."]
    ok = True
    if "metal" in medians and "cold-generate" in medians:
        ratio = medians["cold-generate"] / medians["metal"]
        passed = ratio <= COLD_BAND
        ok = ok and passed
        lines.append(f"Cold first unit / Metal: {ratio:.3f} (band {COLD_BAND}): {'pass' if passed else 'FAIL'}.")
    if "in-memory-ready" in medians and "exporter fp16" in medians:
        ratio = medians["in-memory-ready"] / medians["exporter fp16"]
        passed = ratio <= WARM_BAND
        ok = ok and passed
        lines.append(f"Warm generated / exporter fp16: {ratio:.3f} (band {WARM_BAND}): {'pass' if passed else 'FAIL'}.")
    if "metal" in medians and "in-memory-ready" in medians:
        lines.append(f"Warm speedup over Metal: {medians['metal'] / medians['in-memory-ready']:.2f}x.")
    if "metal" in medians and "cached-startup" in medians:
        lines.append(f"Cached-startup first unit / Metal: {medians['cached-startup'] / medians['metal']:.3f}.")
    return "\n".join(lines) + "\n", ok


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", required=True, type=Path, help="bench-moss-coreml")
    p.add_argument("--tokenizer", type=Path, help="a MOSS-Speech codec or tokenizer GGUF")
    p.add_argument("--vae", type=Path, help="a MOSS-SoundEffect or VAE GGUF")
    p.add_argument("--python", default=sys.executable, help="the Python with coremltools for the exporters")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--configs", default="metal,cold,ready,cached,bundle",
                   help="the configurations to run (cached also runs in-memory-ready; bundle is the exporter's)")
    p.add_argument("--report-from", nargs="+", type=Path,
                   help="only render the report from saved results.jsonl files")
    args = p.parse_args()
    if args.report_from:
        samples: dict[str, list[dict]] = {}
        for path in args.report_from:
            for line in path.read_text().splitlines():
                if line.strip():
                    sample = json.loads(line)
                    samples.setdefault(sample["stage"], []).append(sample)
        text, ok = [], True
        for group in samples.values():
            section, passed = report(group[0]["stage"], group)
            text.append(section)
            ok = ok and passed
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.md").write_text("\n".join(text))
        print("\n".join(text))
        return 0 if ok else 1
    configs = set(args.configs.split(","))
    stages = [(name, path) for name, path in (("tokenizer", args.tokenizer), ("vae", args.vae)) if path]
    if not stages:
        p.error("pass --tokenizer and/or --vae")
    args.out.mkdir(parents=True, exist_ok=True)
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()
    power_line = power[0] if power else "unknown"
    print(power_line, flush=True)
    work = Path(tempfile.mkdtemp(prefix="moss-bench-"))
    text = [f"Power: {power_line}", ""]
    ok = True
    try:
        with open(args.out / "results.jsonl", "w") as log:
            for name, path in stages:
                section, passed = report(name, bench_stage(name, path, args.bench.resolve(), args.python, work, log,
                                                           configs))
                text.append(section)
                ok = ok and passed
    finally:
        shutil.rmtree(work, ignore_errors=True)
    (args.out / "report.md").write_text("\n".join(text))
    print("\n".join(text))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
