#!/usr/bin/env python3
"""Compare one-shot Qwen3-TTS inference across GGML implementations."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from time import perf_counter
import wave


PROMPT = (
    "The lighthouse keeper climbed the stairs and looked out over the ocean. "
    "Far below, two small boats made their way back to the harbor as the sun went down."
)
SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2
SEED = 42
FABRIC_COREML_ENV = "MTMD_QWEN3TTS_COREML_MODEL"
GPU_DEVICES = {"metal": "MTL0", "metal-coreml": "MTL0", "cuda": "CUDA0", "vulkan": "Vulkan0"}
LINUX_GPU_BACKENDS = ("cuda", "vulkan")


def fabric_command(args, backend, output):
    if backend == "cpu":
        device_args = ["--device", "none", "-ngl", "0", "--no-mmproj-offload"]
    else:
        device = GPU_DEVICES[backend]
        device_args = ["--device", device, "-ngl", "99", "--mmproj-device", device]
        if backend in LINUX_GPU_BACKENDS:
            device_args += ["--fit", "off"]
    verbosity = "4" if backend == "metal-coreml" or backend in LINUX_GPU_BACKENDS else "3"
    return [
        args.fabric_bin, "-m", args.fabric_model, "-mm", args.fabric_codec,
        "-p", args.prompt, "--tts-lang", "en", "--tts-speaker-file", args.reference,
        "--seed", str(SEED), "--temp", "0", "-n", str(args.frames), "-c", str(args.context),
        "-t", str(args.threads), "-tb", str(args.threads), "--verbosity", verbosity, "-o", output,
        *device_args,
    ]


def serveurperso_command(args, backend, output):
    return [
        args.competitor_bin, "--model", args.competitor_model, "--codec", args.competitor_codec,
        "--device", "CPU" if backend == "cpu" else GPU_DEVICES[backend],
        "--lang", "English", "--ref-wav", args.reference, "--seed", str(SEED),
        "--greedy", "--max-new", str(args.frames), "-o", output,
    ]


def predict_woo_command(args, backend, output):
    return [
        args.competitor_bin, "-m", args.competitor_model, "-t", args.prompt,
        "-l", "en", "-r", args.reference, "--temperature", "0",
        "--max-tokens", str(args.frames), "-j", str(args.threads), "-o", output,
    ]


def danmoreng_command(args, _backend, output):
    return [
        args.competitor_bin, "-m", args.competitor_model.parent, "--model-name", args.competitor_model.name,
        "-t", args.prompt, "-l", "en", "-r", args.reference,
        "--temperature", "0", "--seed", str(SEED), "--max-tokens", str(args.frames), "-o", output,
    ]


def route_environment(args, engine, backend):
    environment = os.environ.copy()
    environment.pop(FABRIC_COREML_ENV, None)
    if engine == "fabric" and backend == "metal-coreml":
        environment[FABRIC_COREML_ENV] = str(args.fabric_coreml_model)
    if engine == "predict-woo":
        environment["QWEN3_TTS_BACKEND"] = "cpu" if backend == "cpu" else "auto"
        environment["QWEN3_TTS_USE_COREML"] = "1" if backend == "metal-coreml" else "0"
        if backend == "metal-coreml":
            environment["QWEN3_TTS_COREML_MODEL"] = str(args.competitor_coreml_model)
    return environment


def verify_coreml_route(engine, log, path):
    marker = {
        "fabric": "Qwen3-TTS Core ML code predictor ran with CPU_AND_NE",
        "predict-woo": "CoreML code predictor loaded:",
    }[engine]
    if marker not in log or "prediction failed" in log.lower() or "falling back to ggml" in log.lower():
        raise RuntimeError(f"{engine} did not complete on the requested Core ML route. See {path}")


def verify_gpu_route(engine, backend, log, path):
    device = GPU_DEVICES[backend]
    if engine == "fabric":
        layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
        codec_devices = re.findall(r"mtmd_backends: using (\S+) backend\b", log)
        success = (
            layers and int(layers[1]) > 0 and layers[1] == layers[2]
            and codec_devices and all(codec_device == device for codec_device in codec_devices)
        )
    elif engine == "serveurperso":
        # Serveurperso shares the talker's selected backend with the codec pipeline.
        success = re.search(rf"\[Load\] Talker backend: {re.escape(device)}\b", log)
    else:
        success = all(re.search(rf"{stage} backend: {re.escape(device)}\b", log) for stage in (
            "TTSTransformer", "AudioTokenizerEncoder", "AudioTokenizerDecoder",
        ))
    if not success:
        raise RuntimeError(f"{engine} did not use {device} for talker and codec. See {path}")


def audio_samples(path):
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, SAMPLE_WIDTH, SAMPLE_RATE):
            raise ValueError(f"{path} is not a mono 24 kHz PCM16 WAV")
        count = audio.getnframes()
        samples = audio.readframes(count)
        if not count or len(samples) != SAMPLE_WIDTH * count or not any(samples):
            raise ValueError(f"{path} contains empty, truncated, or all-zero PCM")
        return count


def inference_seconds(engine, log):
    if engine == "fabric":
        match = re.search(r"timings: .* = total ([\d.]+)s", log)
        return float(match[1]) if match else None
    if engine == "danmoreng":
        phases = dict(re.findall(r"(?m)^  (Generate|Decode):\s+(\d+) ms", log))
        return (int(phases["Generate"]) + int(phases["Decode"])) / 1000 if len(phases) == 2 else None
    pattern = r"\[Perf\] Total ([\d.]+) ms" if engine == "serveurperso" else r"(?m)^  Total:\s+(\d+) ms"
    match = re.search(pattern, log)
    return float(match[1]) / 1000 if match else None


def run(args, engine, backend, run_label):
    prefix = args.output / f"{engine}-{backend}-{run_label}"
    wav_path = prefix.with_suffix(".wav")
    log_path = prefix.with_suffix(".log")
    build_command = {"fabric": fabric_command, "serveurperso": serveurperso_command,
                     "predict-woo": predict_woo_command, "danmoreng": danmoreng_command}
    command = build_command[engine](args, backend, wav_path)
    input_text = args.prompt + "\n" if engine == "serveurperso" else ""
    start = perf_counter()
    result = subprocess.run(
        command, input=input_text, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", check=False,
        env=route_environment(args, engine, backend),
    )
    elapsed = perf_counter() - start
    log_path.write_text(result.stdout, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"{engine} {backend} exited {result.returncode}. See {log_path}")
    if backend == "metal-coreml":
        verify_coreml_route(engine, result.stdout, log_path)
    if backend in LINUX_GPU_BACKENDS:
        verify_gpu_route(engine, backend, result.stdout, log_path)
    samples = audio_samples(wav_path)
    duration = samples / SAMPLE_RATE
    inference = inference_seconds(engine, result.stdout)
    return {
        "engine": engine,
        "backend": backend,
        "run": run_label,
        "audio_samples": samples,
        "audio_s": duration,
        "process_s": elapsed,
        "process_rtf": elapsed / duration,
        "inference_s": inference,
        "inference_rtf": inference / duration if inference is not None else None,
    }


def summarize(rows):
    metrics = ("audio_samples", "audio_s", "process_s", "process_rtf", "inference_s", "inference_rtf")
    groups = {}
    for row in rows:
        groups.setdefault((row["engine"], row["backend"]), []).append(row)
    summary = []
    for (engine, backend), group in groups.items():
        stats = {"engine": engine, "backend": backend}
        for metric in metrics:
            values = [row[metric] for row in group if row[metric] is not None]
            stats[f"median_{metric}"] = median(values) if len(values) == len(group) else None
        summary.append(stats)
    return summary


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competitor", choices=("serveurperso", "predict-woo", "danmoreng"), default="serveurperso")
    for name in ("fabric-bin", "fabric-model", "fabric-codec", "competitor-bin", "competitor-model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--competitor-codec", type=Path, help="codec GGUF for Serveurperso")
    parser.add_argument("--fabric-coreml-model", type=Path, help="compiled Fabric predictor sidecar")
    parser.add_argument("--competitor-coreml-model", type=Path, help="compiled predict-woo predictor")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for WAVs, logs and report")
    parser.add_argument("--backend", choices=("cpu", *GPU_DEVICES), action="append",
                        help="default: CPU and Metal, or CUDA with danmoreng")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--frames", type=positive_int, default=96)
    parser.add_argument("--context", type=positive_int, default=2048, help="Fabric context size")
    parser.add_argument("--runs", type=positive_int, default=3)
    parser.add_argument(
        "--threads", type=positive_int, default=max(1, (os.cpu_count() or 1) // 2),
        help="Fabric and predict-woo CPU threads. Serveurperso selects its thread count internally.",
    )
    args = parser.parse_args()
    if args.competitor == "serveurperso" and args.competitor_codec is None:
        parser.error("--competitor-codec is required with Serveurperso")
    backends = args.backend or (["cuda"] if args.competitor == "danmoreng" else ["cpu", "metal"])
    if args.competitor == "predict-woo" and set(backends).intersection(LINUX_GPU_BACKENDS):
        parser.error("predict-woo comparisons support CPU, Metal and Core ML")
    if args.competitor == "danmoreng" and set(backends) != {"cuda"}:
        parser.error("danmoreng comparisons require CUDA")
    if "metal-coreml" in (args.backend or ()) and (
        args.competitor != "predict-woo" or not args.fabric_coreml_model or not args.competitor_coreml_model
    ):
        parser.error("metal-coreml requires predict-woo and both compiled Core ML predictors")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for backend in dict.fromkeys(backends):
        for index in range(args.runs + 1):
            for engine in ("fabric", args.competitor):
                label = str(index) if index else "warmup"
                print(f"{engine} {backend} {label}", flush=True)
                row = run(args, engine, backend, label)
                if index:
                    rows.append(row)
    report = {"configuration": vars(args), "runs": rows, "summary": summarize(rows)}
    document = json.dumps(report, indent=2, default=str)
    (args.output / "results.json").write_text(document + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
