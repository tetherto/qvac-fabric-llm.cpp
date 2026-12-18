"""Tests for export_qwen_image_21_coreml.py's verify mode, with stand-in chunks instead of Core ML models, and for
its export limits.

  python -m unittest script/coreml/test_export_qwen_image_21.py

pip install numpy==1.26.4 (the input shape tests also use coremltools and are skipped without it)
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_qwen_image_21_coreml as export  # noqa: E402

H, W, PREFIX = 2, 3, 4
BOUNDS = [0, 16, export.LAYERS]


class Chunk:
    """Returns fixed outputs for the names chunk_outputs expects, minus any in drop."""

    def __init__(self, lo, hi, output, drop=(), with_prefix=False):
        self.lo, self.hi, self.output, self.drop, self.with_prefix = lo, hi, output, set(drop), with_prefix

    def predict(self, feed):
        missing = set(export.chunk_inputs(self.lo, self.hi, self.with_prefix)) - set(feed)
        assert not missing, missing
        produced = {}
        for name in export.chunk_outputs(self.lo, self.hi, self.with_prefix):
            if name not in self.drop:
                produced[name] = self.output if name == "output" else np.zeros(1, np.float32)
        return produced


class PrefixChunk:
    """A stand-in for an export that computes the prefix.

    The step that computes the prefix (a one-token cached placeholder) returns the reference and new K/V of
    kv_scale times the fixture's, at kv_shape if given. A cached step returns the reference times the mean of the
    cached K it is fed, so it matches only when the cached K are the fixture's (all ones)."""

    def __init__(self, lo, hi, reference, kv_scale=1.0, kv_shape=None):
        self.lo, self.hi, self.reference, self.kv_scale, self.kv_shape = lo, hi, reference, kv_scale, kv_shape

    def predict(self, feed):
        missing = set(export.chunk_inputs(self.lo, self.hi, True)) - set(feed)
        assert not missing, missing
        new = feed["prefix_rope_cos"].shape[2]  # every chunk takes the new prefix's RoPE
        produced = {}
        for name in export.chunk_outputs(self.lo, self.hi, True):
            if name.startswith(("new_k_", "new_v_")):
                shape = self.kv_shape or ((1, export.HEADS, new, export.HEAD_DIM) if name.startswith("new_k_")
                                          else (1, new, export.HEADS, export.HEAD_DIM))
                produced[name] = np.full(shape, self.kv_scale, np.float16)
            elif name == "output":
                cached = feed[f"prefix_k_{self.lo}"]
                scale = 1.0 if cached.shape[2] == 1 else float(cached.astype(np.float32).mean())
                produced[name] = self.reference.reshape(1, export.CHANNELS, -1) * scale
            else:
                produced[name] = np.zeros(1, np.float16)
        return produced


def write_prefix_fixture(folder):
    text, refs = 3, 1
    files = {
        "context.f32": np.zeros(text * export.HIDDEN, np.float32),
        "ref_tokens.f32": np.zeros(refs * export.CHANNELS, np.float32),
        "prefix_index.i32": np.arange(PREFIX, dtype=np.int32) % (text + refs),
        "prefix_mask.f16": np.zeros(PREFIX * PREFIX, np.float16),
        "prefix_rope_cos.f32": np.ones(PREFIX * export.HEAD_DIM // 2, np.float32),
        "prefix_rope_sin.f32": np.zeros(PREFIX * export.HEAD_DIM // 2, np.float32),
    }
    for name, values in files.items():
        values.tofile(folder / name)
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest.update(text_tokens=text, ref_count=refs)
    (folder / "manifest.json").write_text(json.dumps(manifest))


def write_fixture(folder):
    rng = np.random.default_rng(0)
    tokens = H * W
    files = {
        "latent.f32": rng.standard_normal(export.CHANNELS * tokens).astype(np.float32),
        "timestep.f32": np.array([500.0], np.float32),
        "rope_cos.f32": rng.standard_normal(tokens * export.HEAD_DIM // 2).astype(np.float32),
        "rope_sin.f32": rng.standard_normal(tokens * export.HEAD_DIM // 2).astype(np.float32),
        "output.f32": rng.standard_normal(export.CHANNELS * tokens).astype(np.float32),
    }
    for i in range(export.LAYERS):
        for kind in "kv":
            files[f"prefix_{kind}_{i}.f16"] = np.ones(export.HIDDEN * PREFIX, np.float16)
    for name, values in files.items():
        values.tofile(folder / name)
    manifest = {"latent": [1, export.CHANNELS, H, W], "prefix_length": PREFIX, "layers": export.LAYERS}
    (folder / "manifest.json").write_text(json.dumps(manifest))


class VerifyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        write_fixture(self.folder)
        self.inputs, self.reference, _, _, _ = export.read_fixture(self.folder, np)

    def tearDown(self):
        self.tmp.cleanup()

    def chunks(self, output, drop=(), with_prefix=False):
        return [Chunk(lo, hi, output, drop if hi == export.LAYERS else (), with_prefix)
                for lo, hi in zip(BOUNDS[:-1], BOUNDS[1:])]

    def test_reference_is_not_an_input(self):
        self.assertNotIn("output", self.inputs)

    def test_matching_output_passes(self):
        actual, _ = export.run_chunks(self.chunks(self.reference.reshape(1, export.CHANNELS, -1)), BOUNDS, self.inputs)
        result, failure = export.judge(actual, self.reference, 0.1, np)
        self.assertIsNone(failure)
        self.assertLess(result["normalized_rmse"], 1e-6)

    def test_final_chunk_without_output_fails(self):
        with self.assertRaises(SystemExit) as raised:
            export.run_chunks(self.chunks(self.reference, drop={"output"}), BOUNDS, self.inputs)
        self.assertIn("does not return output", str(raised.exception))

    def test_nan_output_fails(self):
        actual = self.reference.copy()
        actual.flat[0] = np.nan
        actual, _ = export.run_chunks(self.chunks(actual), BOUNDS, self.inputs)
        _, failure = export.judge(actual, self.reference, 0.1, np)
        self.assertEqual(failure, "Core ML output has non-finite values")

    def test_prefix_outputs_are_returned(self):
        inputs = {**self.inputs, **export.placeholder_prefix(np), **export.placeholder_cache(np),
                  "key_bias": export.key_bias(1, 1, True, np)}
        _, new = export.run_chunks(self.chunks(self.reference, with_prefix=True), BOUNDS, inputs, True)
        self.assertEqual(len(new), 2 * export.LAYERS)
        with self.assertRaises(SystemExit) as raised:
            export.run_chunks(self.chunks(self.reference, drop={"new_k_31"}, with_prefix=True), BOUNDS, inputs, True)
        self.assertIn("does not return new_k_31", str(raised.exception))

    def test_key_bias_hides_one_placeholder(self):
        first, later = export.key_bias(1, 3, True, np), export.key_bias(3, 1, False, np)
        self.assertEqual(first.ravel().tolist(), [-60000, 0, 0, 0])
        self.assertEqual(later.ravel().tolist(), [0, 0, 0, -60000])

    def test_large_error_fails(self):
        _, failure = export.judge(self.reference * -1, self.reference, 0.1, np)
        self.assertEqual(failure, "Core ML output does not match the GGML step")

    def test_wrong_size_fails(self):
        _, failure = export.judge(self.reference[..., :2], self.reference, 0.1, np)
        self.assertIn("returned", failure)

    def first_step(self, **kw):
        write_prefix_fixture(self.folder)
        fixture, reference, _, _, prefix = export.read_fixture(self.folder, np)
        prefix_inputs = export.read_prefix_fixture(self.folder, np)
        models = [PrefixChunk(lo, hi, reference, **kw) for lo, hi in zip(BOUNDS[:-1], BOUNDS[1:])]
        return export.check_first_step(models, BOUNDS, fixture, prefix_inputs, reference, prefix, 0.1, np)

    def test_first_step_with_a_correct_cache_passes(self):
        report, failure = self.first_step()
        self.assertIsNone(failure)
        self.assertLess(report["cached_step_on_returned_prefix"]["normalized_rmse"], 1e-6)

    def test_first_step_with_a_wrong_but_finite_cache_fails(self):
        # The first step's own output is right; only a cached step on the returned K/V exposes the cache.
        report, failure = self.first_step(kv_scale=8.0)
        self.assertLess(report["computing_the_prefix"]["normalized_rmse"], 1e-6)
        self.assertIn("cached step on the returned prefix", failure)
        self.assertGreater(report["cached_step_on_returned_prefix"]["normalized_rmse"], 1)

    def test_first_step_with_a_wrong_cache_shape_fails(self):
        _, failure = self.first_step(kv_shape=(1, export.HEADS, PREFIX + 1, export.HEAD_DIM))
        self.assertIn("returned prefix_k_0", failure)

    def test_capture_without_manifest_is_rejected(self):
        (self.folder / "manifest.json").unlink()
        with self.assertRaises(SystemExit):
            export.read_fixture(self.folder, np)


class SourceTest(unittest.TestCase):
    def test_fingerprint_follows_config_and_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "config.json").write_text(json.dumps({"_class_name": "QwenImage21Transformer2DModel"}))
            (folder / "diffusion_pytorch_model.safetensors.index.json").write_text('{"weight_map": {"a": "1"}}')
            first = export.source_fingerprint(folder)
            self.assertEqual(first["qwen21.source_model"], "QwenImage21Transformer2DModel")
            self.assertEqual(len(first["qwen21.source_sha256"]), 64)
            (folder / "diffusion_pytorch_model.safetensors.index.json").write_text('{"weight_map": {"a": "2"}}')
            self.assertNotEqual(export.source_fingerprint(folder)["qwen21.source_sha256"], first["qwen21.source_sha256"])

    def test_tagging_keeps_the_model(self):
        try:
            import coremltools as ct
            from coremltools.converters.mil import Builder as mb
        except ImportError:
            self.skipTest("coremltools is not installed")

        @mb.program(input_specs=[mb.TensorSpec((1, 4))], opset_version=ct.target.iOS17)
        def prog(x):
            return mb.mul(x=x, y=np.full((1, 4), 2.0, np.float32), name="y")

        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "m.mlpackage"
            ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17,
                       skip_model_load=True).save(str(package))
            export.tag_package(package, {"qwen21.source_sha256": "abc"})
            model = ct.models.MLModel(str(package), skip_model_load=True)
            self.assertEqual(model.user_defined_metadata["qwen21.source_sha256"], "abc")
            self.assertEqual(len(model.get_spec().mlProgram.functions["main"].block_specializations), 1)
            self.assertEqual([f.name for f in Path(tmp).iterdir()], ["m.mlpackage"])


class LimitsTest(unittest.TestCase):
    def test_unusable_limits_are_named(self):
        self.assertIsNone(export.check_limits("any", 2048, 8192))
        self.assertIsNone(export.check_limits("512x768", 256, 16))
        self.assertIn("--max-size", export.check_limits("any", 200, 16))
        self.assertIn("--max-size", export.check_limits("any", 0, 16))
        self.assertIn("--max-prefix", export.check_limits("any", 256, 0))
        self.assertIn("--size", export.check_limits("500x512", 2048, 16))

    def test_small_limits_give_in_range_examples(self):
        try:
            import coremltools as ct
        except ImportError:
            self.skipTest("coremltools is not installed")
        for max_size, max_prefix in [(256, 16), (16, 1), (2048, 8192)]:
            shapes = export.input_shapes(ct, 0, 8, "any", max_size, max_prefix, True)
            for name, shape in shapes.items():
                for dim in shape:
                    if isinstance(dim, ct.RangeDim):
                        self.assertTrue(dim.lower_bound <= dim.default <= dim.upper_bound, (max_size, max_prefix, name))


if __name__ == "__main__":
    unittest.main()
