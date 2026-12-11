import importlib.util
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
import wave


spec = importlib.util.spec_from_file_location("benchmark", Path(__file__).with_name("bench-qwen3.py"))
assert spec is not None and spec.loader is not None
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class BenchmarkTests(unittest.TestCase):
    def test_reads_nonempty_pcm(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "audio.wav"
            with wave.open(str(output), "wb") as wav:
                wav.setparams((1, 2, 24000, 0, "NONE", ""))
                wav.writeframes(b"\x00\x01" * 1920)
            self.assertEqual(benchmark.audio_samples(output), 1920)

    def test_rejects_silence_and_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "audio.wav"
            with wave.open(str(output), "wb") as wav:
                wav.setparams((1, 2, 24000, 0, "NONE", ""))
                wav.writeframes(b"\x00\x00" * 1920)
            with self.assertRaisesRegex(ValueError, "all-zero PCM"):
                benchmark.audio_samples(output)
            output.write_bytes(output.read_bytes()[:-2])
            with self.assertRaisesRegex(ValueError, "truncated"):
                benchmark.audio_samples(output)

    def test_inference_metrics_use_seconds(self):
        self.assertEqual(
            benchmark.inference_seconds("fabric", "timings: prompt eval 0.20s + generation 2.31s + vocoder 0.09s = total 2.60s"),
            2.60,
        )
        self.assertEqual(benchmark.inference_seconds("serveurperso", "[Perf] Total 1200.0 ms (10 frames)"), 1.2)
        self.assertEqual(benchmark.inference_seconds("predict-woo", "Timing:\n  Total:        704 ms"), 0.704)
        self.assertEqual(benchmark.inference_seconds(
            "danmoreng", "  Total: 300 ms\n  Encode: 50 ms\n  Generate: 220 ms\n  Decode: 40 ms\n  Total: 310 ms",
        ), 0.26)
        self.assertIsNone(benchmark.inference_seconds("fabric", ""))

    def test_requires_coreml_without_fallback(self):
        marker = "CoreML code predictor loaded: CPU+NE"
        benchmark.verify_coreml_route("predict-woo", marker, "speaker.log")
        with self.assertRaisesRegex(RuntimeError, "requested Core ML route"):
            benchmark.verify_coreml_route("predict-woo", marker + "\nfalling back to GGML", "speaker.log")

    def test_selects_the_same_explicit_device_for_each_model(self):
        args = Namespace(
            fabric_bin="llama-tts", fabric_model="fabric.gguf", fabric_codec="fabric-codec.gguf",
            competitor_bin="qwen-tts", competitor_model="peer.gguf", competitor_codec="peer-codec.gguf",
            prompt="Hello", reference="speaker.wav", frames=48, context=512, threads=4,
        )
        for backend, device in (("cuda", "CUDA0"), ("vulkan", "Vulkan0")):
            with self.subTest(backend=backend):
                fabric = benchmark.fabric_command(args, backend, "fabric.wav")
                peer = benchmark.serveurperso_command(args, backend, "peer.wav")
                for flag in ("--device", "--mmproj-device"):
                    self.assertEqual(fabric[fabric.index(flag) + 1], device)
                self.assertEqual(peer[peer.index("--device") + 1], device)

    def test_rejects_wrong_gpu_and_cpu_fallback(self):
        fabric = "offloaded 29/29 layers to GPU\nmtmd_backends: using Vulkan0 backend"
        peer = "[Load] Talker backend: CUDA0 (CPU threads: 4)"
        benchmark.verify_gpu_route("fabric", "vulkan", fabric, "speaker.log")
        benchmark.verify_gpu_route("serveurperso", "cuda", peer, "speaker.log")
        with self.assertRaisesRegex(RuntimeError, "did not use Vulkan0"):
            benchmark.verify_gpu_route("fabric", "vulkan", fabric.replace("29/29", "28/29"), "speaker.log")
        with self.assertRaisesRegex(RuntimeError, "did not use Vulkan0"):
            benchmark.verify_gpu_route("fabric", "vulkan", fabric + "\nmtmd_backends: using CPU backend", "speaker.log")
        with self.assertRaisesRegex(RuntimeError, "did not use CUDA0"):
            benchmark.verify_gpu_route("serveurperso", "cuda", peer.replace("CUDA0", "CPU"), "speaker.log")

    def test_danmoreng_requires_cuda_for_each_stage(self):
        log = ("TTSTransformer backend: CUDA0\nAudioTokenizerEncoder backend: CUDA0\n"
               "AudioTokenizerDecoder backend: CUDA0")
        benchmark.verify_gpu_route("danmoreng", "cuda", log, "speaker.log")
        with self.assertRaisesRegex(RuntimeError, "did not use CUDA0"):
            benchmark.verify_gpu_route("danmoreng", "cuda", log.replace("Encoder backend: CUDA0", "Encoder backend: CPU"),
                                       "speaker.log")


if __name__ == "__main__":
    unittest.main()
