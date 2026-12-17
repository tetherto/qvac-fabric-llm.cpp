"""DFlow 2B v0.7 Q4_K: QVAC CUDA denoiser with reference Python companions."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

SCOPE = "QVAC C++/GGML CUDA denoiser and text refiner; reference PyTorch CUDA text encoder/adapter, sampling/guidance and dinac3 VAE; host staging."


def save(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=os.environ.get("DFLOW_ASSET_ROOT"), help="Prepared local DFlow assets")
    parser.add_argument("--output", type=Path, help="New output directory; must not exist")
    parser.add_argument("--prompt-file", type=Path, default=None)
    parser.add_argument("--width", type=int, default=1120)
    parser.add_argument("--height", type=int, default=1664)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7002)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--skip-validation", action="store_true", help="Run without retained reference fixtures")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--capture-latents", action="store_true")
    args = parser.parse_args()
    if args.asset_root is None:
        parser.error("Set --asset-root or DFLOW_ASSET_ROOT")
    ROOT = args.asset_root.expanduser().resolve()
    args.prompt_file = args.prompt_file or ROOT / "prompts/perfume.txt"
    if sys.platform != "linux":
        parser.error("This experimental CUDA runner requires Linux")
    if os.environ.get("DFLOW_LOW_MEMORY", "1") != "1":
        parser.error("This runner requires DFLOW_LOW_MEMORY=1")
    os.environ["DFLOW_LOW_MEMORY"] = "1"
    if args.width <= 0 or args.height <= 0 or args.width % 16 or args.height % 16:
        parser.error("Dimensions must be positive multiples of 16")
    if args.width // 16 * (args.height // 16) > 8192 or args.steps <= 0:
        parser.error("Requested size/steps exceed this experimental runner's supported bounds")
    if os.environ.get("GGML_CUDA_CUBLAS_COMPUTE_TYPE"):
        parser.error("Compute overrides are disabled for the requested Q4_K configuration; unset GGML_CUDA_CUBLAS_COMPUTE_TYPE")
    if os.environ.get("DFLOW_PROFILE_OPS"):
        parser.error("DFLOW_PROFILE_OPS must be unset for image generation")
    if args.validate_only and args.skip_validation:
        parser.error("--validate-only and --skip-validation are mutually exclusive")
    prompt = args.prompt_file.read_text().strip()
    if not prompt:
        parser.error("Prompt must not be empty")
    output = args.output or ROOT / "outputs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(output / "compile-cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(ROOT / "models/dflow-v0.7"))
    import numpy as np
    import torch
    from staged import StagedNativeModel as NativeModel, StagedVae
    from dflow.pipeline import DFlowPipeline, DFlowComponents
    from dflow.inference import DFlowEngine, GenerationSettings
    from dflow.configuration import read_inference_policy
    from dflow.text_conditioning import TextAdapter, DFlowTextEncoder
    from dflow.types import InferencePrecision
    from safetensors.torch import load_file
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.cuda.set_device(0)
    torch.set_num_threads(8)
    report = {"status": "validating", "scope": SCOPE, "torch": torch.__version__,
              "request": vars(args).copy(), "prompt": prompt,
              "execution_environment": {k: os.environ.get(k) for k in
                  ("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "CUDA_VISIBLE_DEVICES")}}
    from memory_metrics import PeakMemory
    memory = PeakMemory(output / "memory-samples.jsonl")
    model = None
    try:
        model = NativeModel(args.library.resolve(),
                            ROOT / "models/gguf/dflow-2b-v0.7-Q4_K.gguf", "Q4_K")
        memory.phase("validation")
        manifest = {"cases": []} if args.skip_validation else json.loads((ROOT / "reference/manifest.json").read_text())
        validation = []
        with torch.inference_mode():
            for case in manifest["cases"]:
                inputs = {k: torch.from_numpy(np.load(ROOT / "reference" / name, allow_pickle=False))
                          for k, name in case["inputs"].items()}
                n = inputs["latents"].shape[0] if "latents" in inputs else 0
                length = n + inputs["text"].shape[0]
                register, caption = case.get("register_bias", 0), case.get("suffix_caption_bias", 0)
                if register:
                    base = torch.zeros(((length + 31) // 32 * 32, length))
                    base[:, length - 3:] = register
                    inputs["base_mask"] = base
                if caption:
                    suffix = inputs["base_mask"].clone() if register else torch.zeros(((length + 31) // 32 * 32, length))
                    suffix[:, n:length - 3] = caption
                    inputs["mask"] = suffix
                expected = np.load(ROOT / "reference" / case["expected"], allow_pickle=False).astype(np.float64)
                values = [model.run_raw(inputs, path=case.get("path", "full"), scale=case.get("scale", 1.)).numpy().astype(np.float64)
                          for _ in range(2)]
                error = float(np.linalg.norm(values[0] - expected) / max(np.linalg.norm(expected), 1e-30))
                row = {"case": case["name"], "relative_rmse": error,
                       "repeated_output_identical": bool(np.array_equal(*values))}
                row["passed"] = bool(np.isfinite(error) and error <= manifest["tolerance"] and row["repeated_output_identical"])
                validation.append(row)
                save(output / "validation.json", validation)
                print("PARITY", json.dumps(row), flush=True)
                if not row["passed"]:
                    raise RuntimeError("Component parity failed; generation stopped")
        if validation:
            del inputs, expected, values
        report["fixture_validation"] = "skipped" if args.skip_validation else "passed"
        if args.validate_only:
            report["status"] = "validated"
            return
        model.suspend()
        memory.phase("companion_loading")
        directory = ROOT / "models/dflow-v0.7"
        adapter = TextAdapter()
        state = load_file(str(ROOT / "models/text-adapter.safetensors"))
        adapter.load_state_dict({k.removeprefix("text_adapter."): v for k, v in state.items()}, strict=True)
        adapter.requires_grad_(False)
        del state
        text_encoder = DFlowTextEncoder.from_directory(directory / "text_encoder", adapter=adapter, device=torch.device("cuda:0"))
        original_encode = text_encoder.encode
        def encode(*a, **kw):
            model.suspend()
            memory.phase("text_encode")
            text_encoder.to("cuda:0")
            result = original_encode(*a, **kw)
            torch.cuda.synchronize()
            text_encoder.to("cpu")
            torch.clear_autocast_cache()
            torch.cuda.empty_cache()
            memory.phase("denoising")
            return result
        text_encoder.encode = encode
        vae = StagedVae(ROOT, model, text_encoder, memory)
        pipe = DFlowPipeline(DFlowComponents(engine=DFlowEngine(model, text_encoder, policy=read_inference_policy(directory / "config.json")),
                                             vae=vae, compiled=False, weights_version="0.7", precision=InferencePrecision.BF16))
        if sum(p.numel() for p in model.parameters()) != 0:
            raise RuntimeError("Unexpected PyTorch denoiser parameters")
        original_decode = vae.decode
        def decode(latents):
            if not torch.isfinite(latents).all().item():
                raise RuntimeError("Nonfinite final latent")
            rgb = original_decode(latents)
            if not torch.isfinite(rgb).all().item():
                raise RuntimeError("Nonfinite decoded image")
            return rgb
        vae.decode = decode
        settings = GenerationSettings(width=args.width, height=args.height, seed=args.seed)
        settings = replace(settings, sampling=replace(settings.sampling, schedule=replace(settings.sampling.schedule, steps=args.steps)))
        report["settings"] = asdict(settings)
        report["status"] = "warming_up"
        save(output / "run.json", report)
        updates = []
        final_latent = None
        def callback(latents, done, total):
            nonlocal final_latent
            if not torch.isfinite(latents).all().item():
                raise RuntimeError("Nonfinite sampler state")
            if done == 1: memory.phase("denoising")
            updates.append(done)
            if args.capture_latents and done == total:
                final_latent = latents.detach().clone()
            print(f"STEP {done}/{total}", flush=True)
        with torch.inference_mode():
            warm = replace(settings, sampling=replace(settings.sampling, schedule=replace(settings.sampling.schedule, steps=2)))
            torch.cuda.synchronize()
            started = time.perf_counter()
            memory.phase("warmup")
            pipe(prompt, warm)
            torch.cuda.synchronize()
            report["warmup_seconds"] = time.perf_counter() - started
            before = model.info()
            vae_before = vae.decode_seconds
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            memory.phase("generation")
            started = time.perf_counter()
            image = pipe(prompt, settings, callback=callback).images[0]
            torch.cuda.synchronize()
            report["generation_seconds"] = time.perf_counter() - started
            after = model.info()
        memory.phase("saving")
        report["vae_decode_seconds"] = vae.decode_seconds - vae_before
        report["memory_policy"] = "one_graph_sequential_cuda_residency_tiled_vae_head"
        report["companion_compute_device"] = "cuda"
        calls = {k: after["calls"][k] - before["calls"][k] for k in before["calls"]}
        if calls != {"refiner": 2, "full": args.steps, "drop": args.steps}:
            raise RuntimeError(f"Unexpected native calls: {calls}")
        if updates != list(range(1, args.steps + 1)) or image.size != (args.width, args.height):
            raise RuntimeError("Incomplete generation")
        image_path = output / "image.png"
        if final_latent is not None:
            values = final_latent.cpu().float().numpy()
            np.save(output / "final-latents.npy", values, allow_pickle=False)
            report["latent_sha256"] = hashlib.sha256(values.tobytes()).hexdigest()
        info = pipe.png_info(image)
        info.add_text("dflow_execution", SCOPE)
        image.save(image_path, pnginfo=info)
        report.update(status="complete", image="image.png", native_calls=calls,
                      pytorch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      pytorch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                      native_before=before, native_after=after,
                      library_sha256=hashlib.sha256(args.library.resolve().read_bytes()).hexdigest(),
                      timing_scope="Synchronized generation after warmup: text, sampling, native denoising, host staging, finite checks, VAE and PIL; excludes validation, loading, warmup and PNG writing.")
        print("COMPLETE", image_path, report["generation_seconds"], flush=True)
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        if model is not None:
            model.close()
        report["memory_metrics"] = memory.finish()
        report["cuda_device_name"] = torch.cuda.get_device_name(0)
        save(output / "run.json", report)


if __name__ == "__main__":
    main()
