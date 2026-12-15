"""TranscribePsy2 Clean Mode conversion; no model checkpoint required."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import gguf
    import numpy as np
    import torch
    import yaml  # noqa: F401
except ImportError as error:
    print(f"SKIP: Clean Mode conversion requires numpy, torch, gguf and pyyaml ({error})", file=sys.stderr)
    raise SystemExit(77)

SCRIPTS_DIR = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import clean_mode  # noqa: E402
from converter_args import parse_args  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONVERTER = load_script("convert-nemo-to-gguf")
MERGER = load_script("add-clean-mode-gguf")

RANK = 2
ALPHA = 4.0
SCALE = ALPHA / RANK
D_MODEL = 4
FF_DIM = 6
PRED_HIDDEN = 3
LINEAR = "layers.0.feed_forward1.linear1"
POINTWISE = "layers.0.conv.pointwise_conv1"
CONFIG = {"transcribepsy2": {"clean_mode": {"rank": RANK, "alpha": ALPHA}}}


def checkpoint_state():
    generator = torch.Generator().manual_seed(7)

    def random(*shape):
        return torch.randn(*shape, generator=generator)

    return {
        f"encoder.{LINEAR}.weight": random(FF_DIM, D_MODEL),
        f"encoder.{POINTWISE}.weight": random(2 * D_MODEL, D_MODEL, 1),
        clean_mode.LSTM_INPUT_WEIGHT: random(4 * PRED_HIDDEN, PRED_HIDDEN),
        clean_mode.LSTM_INPUT_BIAS: random(4 * PRED_HIDDEN),
        clean_mode.JOINT_PREDICTION_BIAS: random(PRED_HIDDEN),
        f"clean_mode.{LINEAR}.A": random(RANK, D_MODEL),
        f"clean_mode.{LINEAR}.B": random(FF_DIM, RANK),
        f"clean_mode.{POINTWISE}.A": random(RANK, D_MODEL),
        f"clean_mode.{POINTWISE}.B": random(2 * D_MODEL, RANK),
        "clean_mode.decoder_input": random(PRED_HIDDEN),
        "clean_mode.joint_hidden": random(PRED_HIDDEN),
    }


class RecordingWriter:
    def __init__(self):
        self.values = {}
        self.tensors = {}

    def add_uint32(self, key, value):
        self.values[key] = value

    def add_float32(self, key, value):
        self.values[key] = value

    def record(self, name, tensor):
        self.tensors[name] = tensor


class CleanModeAdapterTests(unittest.TestCase):
    def setUp(self):
        self.state = checkpoint_state()
        self.base, self.adapter = clean_mode.split_clean_mode(self.state)

    def test_split_separates_the_adapter_from_the_model(self):
        self.assertTrue(clean_mode.has_clean_mode(self.state))
        self.assertFalse(clean_mode.has_clean_mode(self.base))
        self.assertEqual(clean_mode.adapted_modules(self.adapter), [POINTWISE, LINEAR])
        self.assertIn("decoder_input", self.adapter)

    def test_spec_reads_rank_and_alpha(self):
        self.assertEqual(clean_mode.clean_mode_spec(CONFIG), (RANK, ALPHA))
        with self.assertRaises(ValueError):
            clean_mode.clean_mode_spec({})

    def test_encoder_site_maps_to_the_gguf_stem(self):
        self.assertEqual(clean_mode.encoder_site("layers.5.self_attn.linear_pos"), (5, "attn.pos"))
        with self.assertRaises(ValueError):
            clean_mode.encoder_site("layers.0.conv.depthwise_conv")

    def test_fold_adds_the_scaled_low_rank_product(self):
        folded = clean_mode.fold_clean_mode(self.base, self.adapter, CONFIG)
        linear = self.base[f"encoder.{LINEAR}.weight"] + SCALE * (
            self.adapter[f"{LINEAR}.B"] @ self.adapter[f"{LINEAR}.A"])
        pointwise = self.base[f"encoder.{POINTWISE}.weight"] + SCALE * (
            self.adapter[f"{POINTWISE}.B"] @ self.adapter[f"{POINTWISE}.A"]).unsqueeze(-1)
        torch.testing.assert_close(folded[f"encoder.{LINEAR}.weight"], linear)
        torch.testing.assert_close(folded[f"encoder.{POINTWISE}.weight"], pointwise)

    def test_fold_moves_the_decoder_vectors_into_the_biases(self):
        folded = clean_mode.fold_clean_mode(self.base, self.adapter, CONFIG)
        lstm_bias = self.base[clean_mode.LSTM_INPUT_BIAS] + (
            self.base[clean_mode.LSTM_INPUT_WEIGHT] @ self.adapter["decoder_input"])
        joint_bias = self.base[clean_mode.JOINT_PREDICTION_BIAS] + self.adapter["joint_hidden"]
        torch.testing.assert_close(folded[clean_mode.LSTM_INPUT_BIAS], lstm_bias)
        torch.testing.assert_close(folded[clean_mode.JOINT_PREDICTION_BIAS], joint_bias)
        torch.testing.assert_close(self.base[clean_mode.LSTM_INPUT_BIAS],
                                   self.state[clean_mode.LSTM_INPUT_BIAS])

    def test_write_emits_keys_pairs_and_decoder_biases(self):
        writer = RecordingWriter()
        pairs = clean_mode.write_clean_mode(writer, self.base, self.adapter, CONFIG,
                                            writer.record, writer.record)
        self.assertEqual(pairs, 2)
        self.assertEqual(writer.values, {clean_mode.RANK_KEY: RANK, clean_mode.ALPHA_KEY: ALPHA})
        self.assertEqual(set(writer.tensors), {
            "clean.blk.0.ff1.linear1.down", "clean.blk.0.ff1.linear1.up",
            "clean.blk.0.conv.pw1.down", "clean.blk.0.conv.pw1.up",
            clean_mode.GGUF_LSTM_INPUT_BIAS, clean_mode.GGUF_JOINT_PREDICTION_BIAS,
        })
        torch.testing.assert_close(writer.tensors["clean.blk.0.ff1.linear1.down"], self.adapter[f"{LINEAR}.A"])
        torch.testing.assert_close(writer.tensors["clean.blk.0.ff1.linear1.up"],
                                   SCALE * self.adapter[f"{LINEAR}.B"])

    def test_rejects_a_pair_that_does_not_fit_its_weight(self):
        self.adapter[f"{LINEAR}.A"] = torch.zeros(RANK, D_MODEL + 1)
        with self.assertRaises(ValueError):
            clean_mode.fold_clean_mode(self.base, self.adapter, CONFIG)

    def test_rejects_unexpected_adapter_tensors(self):
        self.adapter["layers.0.extra"] = torch.zeros(1)
        with self.assertRaises(ValueError):
            clean_mode.fold_clean_mode(self.base, self.adapter, CONFIG)


class ConverterCleanModeTests(unittest.TestCase):
    def setUp(self):
        self.state = checkpoint_state()

    def test_argument_defaults_to_verbatim(self):
        self.assertEqual(parse_args(argv=[]).clean_mode, "omit")
        self.assertEqual(parse_args(argv=["--clean-mode", "embed"]).clean_mode, "embed")
        with self.assertRaises(SystemExit):
            parse_args(argv=["--clean-mode", "always"])

    def test_omit_drops_the_adapter(self):
        state, adapter = CONVERTER.resolve_clean_mode(CONFIG, self.state, "tdt", "omit")
        self.assertIsNone(adapter)
        self.assertFalse(clean_mode.has_clean_mode(state))
        torch.testing.assert_close(state[f"encoder.{LINEAR}.weight"], self.state[f"encoder.{LINEAR}.weight"])

    def test_embed_keeps_verbatim_weights_and_returns_the_adapter(self):
        state, adapter = CONVERTER.resolve_clean_mode(CONFIG, self.state, "tdt", "embed")
        self.assertIn(f"{LINEAR}.A", adapter)
        torch.testing.assert_close(state[f"encoder.{LINEAR}.weight"], self.state[f"encoder.{LINEAR}.weight"])

    def test_fold_changes_the_weights_and_returns_no_adapter(self):
        state, adapter = CONVERTER.resolve_clean_mode(CONFIG, self.state, "tdt", "fold")
        self.assertIsNone(adapter)
        self.assertFalse(torch.equal(state[f"encoder.{LINEAR}.weight"], self.state[f"encoder.{LINEAR}.weight"]))

    def test_rejects_a_checkpoint_without_the_adapter(self):
        base, _ = clean_mode.split_clean_mode(self.state)
        for mode in ("embed", "fold"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                CONVERTER.resolve_clean_mode(CONFIG, base, "tdt", mode)

    def test_rejects_a_model_that_is_not_tdt(self):
        with self.assertRaises(ValueError):
            CONVERTER.resolve_clean_mode(CONFIG, self.state, "ctc", "embed")


def write_source_gguf(path, model_type="tdt", layers=1):
    writer = gguf.GGUFWriter(path, "parakeet-ctc")
    writer.add_string("parakeet.model.type", model_type)
    writer.add_uint32("parakeet.encoder.n_layers", layers)
    writer.add_string("general.description", "TranscribePsy2 fixture")
    writer.add_array("tokenizer.ggml.tokens", ["<unk>", "▁a"])
    writer.add_tensor("encoder.blk.0.ff1.linear1.weight", np.arange(24, dtype=np.float16).reshape(6, 4))
    packed = gguf.quants.quantize(np.arange(64, dtype=np.float32).reshape(2, 32),
                                  gguf.GGMLQuantizationType.Q8_0)
    writer.add_tensor("encoder.blk.0.ff1.linear2.weight", packed, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.add_tensor("tdt.joint.pred.bias", np.zeros(PRED_HIDDEN, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def tensors_by_name(reader):
    return {tensor.name: tensor for tensor in reader.tensors}


class AddCleanModeGgufTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "verbatim.gguf"
        self.output = Path(directory.name) / "cleanmode.gguf"
        self.state = checkpoint_state()

    def load_checkpoint(self, _path):
        return CONFIG, self.state

    def merge(self):
        return MERGER.add_clean_mode(self.source, "checkpoint.nemo", self.output, self.load_checkpoint)

    def test_copies_the_source_and_appends_the_adapter(self):
        write_source_gguf(self.source)
        self.assertEqual(self.merge(), 2)
        source = gguf.GGUFReader(self.source)
        merged = gguf.GGUFReader(self.output)
        merged_tensors = tensors_by_name(merged)
        for tensor in source.tensors:
            copied = merged_tensors[tensor.name]
            self.assertEqual(copied.tensor_type, tensor.tensor_type)
            self.assertEqual(copied.shape.tolist(), tensor.shape.tolist())
            self.assertEqual(copied.data.tobytes(), tensor.data.tobytes())
        for key in ("general.architecture", "parakeet.model.type", "general.description",
                    "tokenizer.ggml.tokens"):
            self.assertEqual(merged.fields[key].contents(), source.fields[key].contents())
        self.assertEqual(merged.fields[clean_mode.RANK_KEY].contents(), RANK)
        self.assertEqual(merged.fields[clean_mode.ALPHA_KEY].contents(), ALPHA)

    def test_adapter_tensors_hold_the_scaled_pairs_and_clean_biases(self):
        write_source_gguf(self.source)
        self.merge()
        tensors = tensors_by_name(gguf.GGUFReader(self.output))
        _, adapter = clean_mode.split_clean_mode(self.state)
        up = tensors["clean.blk.0.ff1.linear1.up"]
        self.assertEqual(up.tensor_type, gguf.GGMLQuantizationType.F16)
        np.testing.assert_allclose(up.data, (SCALE * adapter[f"{LINEAR}.B"]).numpy(), rtol=1e-3, atol=1e-3)
        joint_bias = tensors[clean_mode.GGUF_JOINT_PREDICTION_BIAS]
        self.assertEqual(joint_bias.tensor_type, gguf.GGMLQuantizationType.F32)
        expected = self.state[clean_mode.JOINT_PREDICTION_BIAS] + adapter["joint_hidden"]
        np.testing.assert_allclose(joint_bias.data, expected.numpy(), rtol=1e-6)

    def test_rejects_a_gguf_that_already_has_the_adapter(self):
        write_source_gguf(self.source)
        self.merge()
        again = self.output.with_name("again.gguf")
        with self.assertRaises(ValueError):
            MERGER.add_clean_mode(self.output, "checkpoint.nemo", again, self.load_checkpoint)
        self.assertFalse(again.exists())

    def test_rejects_a_model_that_is_not_tdt(self):
        write_source_gguf(self.source, model_type="ctc")
        with self.assertRaises(ValueError):
            self.merge()

    def test_rejects_a_checkpoint_of_another_depth(self):
        write_source_gguf(self.source, layers=2)
        with self.assertRaises(ValueError):
            self.merge()

    def test_rejects_a_checkpoint_without_the_adapter(self):
        write_source_gguf(self.source)
        self.state, _ = clean_mode.split_clean_mode(self.state)
        with self.assertRaises(ValueError):
            self.merge()

    def test_never_overwrites_an_existing_output(self):
        write_source_gguf(self.source)
        self.output.write_bytes(b"kept")
        with self.assertRaises(ValueError):
            self.merge()
        self.assertEqual(self.output.read_bytes(), b"kept")


if __name__ == "__main__":
    unittest.main()
