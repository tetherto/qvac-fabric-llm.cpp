#!/usr/bin/env python3
"""Check an exported Qwen3-TTS Core ML sidecar on an Apple Silicon Mac."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from coremltools.models.compute_plan import MLComputePlan

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_qwen3tts_coreml import CodePredictor, GGUFReader, PredictorWeights, ct, np, rms_norm, torch  # noqa: E402


COREML_ENV = "MTMD_QWEN3TTS_COREML_MODEL"
ANE_DEVICE = "MLNeuralEngineComputeDevice"
# FP16 errors accumulate through the transformer and its output projection.
COSINE_THRESHOLD = 0.995
SAMPLE_RATE = 24_000


def check_ane_plan(path):
    plan = MLComputePlan.load_from_path(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    operations = plan.model_structure.program.functions["main"].block.operations
    linear_devices = []
    for operation in operations:
        if operation.operator_name.endswith(".linear"):
            usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
            linear_devices.append(type(usage.preferred_compute_device).__name__ if usage is not None else None)
    assert linear_devices and all(device == ANE_DEVICE for device in linear_devices), linear_devices
    print(f"Neural Engine preferred by {len(linear_devices)} linear operations")


def check_logits(path, mmproj):
    model = ct.models.CompiledMLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    torch.set_num_threads(1)
    reference = CodePredictor(PredictorWeights(GGUFReader(mmproj))).eval()
    rng = np.random.default_rng(42)
    for position in (1, reference.positions // 2, reference.positions - 1):
        prefix = np.zeros((1, reference.positions, reference.input_dim), dtype=np.float32)
        prefix[0, :position + 1] = rng.normal(0, 0.5, size=(position + 1, reference.input_dim))
        head_index = np.array([position - 1], dtype=np.int32)
        with torch.inference_mode():
            hidden = reference.encode_prefix(torch.from_numpy(prefix))[0, position]
            hidden = rms_norm(hidden, reference.norm, reference.eps)
            reference_logits = torch.nn.functional.linear(hidden, reference.heads[position - 1]).numpy()
        logits = model.predict({"prefix": prefix, "head_index": head_index})["logits"]
        assert logits.shape == (1, 1, reference_logits.size)
        output_logits = logits[0, 0]
        cosine = np.dot(reference_logits, output_logits) / np.linalg.norm(reference_logits) / np.linalg.norm(output_logits)
        assert cosine > COSINE_THRESHOLD, f"position {position}: logit cosine {cosine}"
        print(f"position {position}: logit cosine {cosine:.6f}")


def synthesize(args, wav_path, sidecar):
    env = os.environ.copy()
    env.pop(COREML_ENV, None)
    if sidecar is not None:
        env[COREML_ENV] = str(sidecar)
    result = subprocess.run(
        [str(args.llama_tts), "-m", str(args.talker), "--mmproj", str(args.mmproj),
         "--tts-speaker-file", str(args.reference), "-p", "Hello. This is the Core ML test.",
         "--output", str(wav_path), "--seed", "42", "--top-k", "1", "--temp", "0", "-n", "8", "--verbosity", "4"],
        env=env, capture_output=True, text=True,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    with wave.open(str(wav_path), "rb") as wav:
        assert wav.getframerate() == SAMPLE_RATE and wav.getnframes() > 0, log
    return log


def check_runtime(args):
    with tempfile.TemporaryDirectory(prefix="qwen3tts-coreml-test-") as directory:
        output = Path(directory)
        baseline = output / "baseline.wav"
        fallback = output / "fallback.wav"
        accelerated = output / "accelerated.wav"
        baseline_log = synthesize(args, baseline, None)
        fallback_log = synthesize(args, fallback, output / "missing.mlmodelc")
        accelerated_log = synthesize(args, accelerated, args.sidecar)
        assert "Qwen3-TTS Core ML" not in baseline_log, baseline_log
        assert "Qwen3-TTS Core ML could not be enabled" in fallback_log, fallback_log
        assert baseline.read_bytes() == fallback.read_bytes(), "Missing sidecar changed GGML output"
        assert "Core ML code predictor ran with CPU_AND_NE" in accelerated_log, accelerated_log
        assert "using GGML" not in accelerated_log, accelerated_log
        print("Core ML synthesis and deterministic GGML fallback passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--llama-tts", type=Path, required=True)
    parser.add_argument("--talker", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    check_ane_plan(args.sidecar)
    check_logits(args.sidecar, args.mmproj)
    check_runtime(args)


if __name__ == "__main__":
    main()
