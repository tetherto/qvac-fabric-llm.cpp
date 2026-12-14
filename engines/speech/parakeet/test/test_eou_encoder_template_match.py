"""The EOU encoder template matches only the GGUFs its traced graph computes.

The template was traced from the EOU 120M GGUF: 17 layers, d_model 512, causal
downsampling, chunked-limited attention, no linear or convolution biases. Twins
come from the template's reference-gguf.json (the shipped GGUF's metadata and
tensor geometry) through `qvac-coreml-tool twin`; `digest` refuses a GGUF the
template does not match with "no_template: <reason>". Checked here:

- a twin of the reference matches, with q8_0 or mixed q8_0 / q4_0 matrices,
  and so does one recording subsampling_freq_bins 16 (the converter that wrote
  the registry's GGUF recorded 16 for the same 4352-wide projection);
- a GGUF of another model type or layer count, and a TDT 0.6B-shaped one, get
  no_template;
- a GGUF that holds an optional encoder bias (an FF, attention or convolution
  bias the ggml encoder adds when present) gets no_template: the traced graph
  has none, so generating from it would silently drop the bias;
- every matrix source accepts each block type ggml can read whose block fits
  the row: the legacy and K-quant types and all nine IQ types;
- the template is traced at the default stream window (128 x 1301 mel in,
  164 x 512 out);
- with --gguf, the shipped GGUF matches.

Usage: test_eou_encoder_template_match.py --tool <qvac-coreml-tool>
           --template-dir <parakeet-eou-120m-f1301> [--gguf <shipped.gguf>]
"""

import argparse
import copy
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ARGS = None

TEMPLATE_ID = "parakeet-eou-120m-f1301"
N_LAYERS = 17

# The per-layer biases the converter writes whenever the checkpoint has them
# and the ggml encoder adds whenever the GGUF has them (maybe_tensor).
OPTIONAL_LAYER_BIASES = [
    "ff1.linear1.bias", "ff1.linear2.bias",
    "attn.q.bias", "attn.k.bias", "attn.v.bias", "attn.qkv.bias", "attn.out.bias",
    "conv.pw1.bias", "conv.dw.bias", "conv.pw2.bias",
    "ff2.linear1.bias", "ff2.linear2.bias",
]

# Every block type ggml reads (to_float) whose 32- or 256-wide block divides
# the matrices' rows (all multiples of 256), besides f32 / f16 / bf16.
MATRIX_TYPES = {
    "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1",
    "q2_k", "q3_k", "q4_k", "q5_k", "q6_k",
    "iq2_xxs", "iq2_xs", "iq3_xxs", "iq1_s", "iq3_s", "iq2_s", "iq4_nl", "iq4_xs", "iq1_m",
}


def run(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


class EouTemplateMatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.template_dir = Path(ARGS.template_dir)
        cls.manifest = json.loads((cls.template_dir / "reference-gguf.json").read_text())
        cls.template = json.loads((cls.template_dir / "template.json").read_text())
        cls.recipe = (cls.template_dir / "recipe.txt").read_text()

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    def twin(self, name, manifest=None, types="q8_0", tensors=True):
        """A twin of `manifest` (default the reference). tensors=False keeps
        only the metadata: enough for a refusal decided on metadata."""
        m = copy.deepcopy(manifest or self.manifest)
        if not tensors:
            m["tensors"] = []
        path = Path(self.work.name) / f"{name}.json"
        path.write_text(json.dumps(m))
        out = Path(self.work.name) / f"{name}.gguf"
        r = run([ARGS.tool, "twin", "--manifest", str(path), "--seed", "1", "--types", types, "-o", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr)
        path.unlink()
        return out

    def digest(self, gguf):
        r = run([ARGS.tool, "digest", "--template", str(self.template_dir), "--gguf", str(gguf)])
        Path(gguf).unlink(missing_ok=True)
        return r

    def with_meta(self, **values):
        m = copy.deepcopy(self.manifest)
        for e in m["metadata"]:
            if e["key"] in values:
                e["value"] = values.pop(e["key"])
        self.assertEqual(values, {}, "keys the reference does not record")
        return m

    def assert_matches(self, r):
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["template"], TEMPLATE_ID)

    def assert_refused(self, r, reason):
        self.assertNotEqual(r.returncode, 0, "the template matched")
        self.assertIn("no_template: " + reason, r.stderr)

    def test_reference_matches(self):
        self.assert_matches(self.digest(self.twin("reference")))

    def test_mixed_quant_matches(self):
        self.assert_matches(self.digest(self.twin("mixed", types="q8_0,q4_0")))

    def test_registry_freq_bins_matches(self):
        m = self.with_meta(**{"parakeet.encoder.subsampling_freq_bins": 16})
        self.assert_matches(self.digest(self.twin("freq-bins-16", m)))

    def test_other_models_refused(self):
        cases = {
            "tdt": ({"parakeet.model.type": "tdt"}, "metadata parakeet.model.type"),
            "layers-16": ({"parakeet.encoder.n_layers": 16}, "metadata parakeet.encoder.n_layers"),
            # TDT 0.6B v3: 24 layers of width 1024, full-context attention.
            "tdt-0.6b": ({"parakeet.model.type": "tdt", "parakeet.encoder.d_model": 1024,
                          "parakeet.encoder.n_layers": 24, "parakeet.encoder.ff_dim": 4096,
                          "parakeet.encoder.causal_downsampling": False},
                         "metadata parakeet."),
        }
        for name, (values, reason) in cases.items():
            with self.subTest(model=name):
                self.assert_refused(self.digest(self.twin(name, self.with_meta(**values), tensors=False)), reason)

    def test_absent_tensors_list_every_optional_bias(self):
        want = sorted(f"encoder.blk.{i}.{b}" for i in range(N_LAYERS) for b in OPTIONAL_LAYER_BIASES)
        got = self.template["match"].get("absent_tensors")
        self.assertIsInstance(got, list)
        self.assertEqual(sorted(got), want)
        present = {t["name"] for t in self.manifest["tensors"]}
        self.assertFalse(present & set(want), "the reference GGUF holds an optional bias")

    def test_optional_bias_refused(self):
        # The first and the last layer, an FF and a convolution bias.
        for layer, bias, width in [(0, "ff1.linear1.bias", 2048), (N_LAYERS - 1, "conv.dw.bias", 512)]:
            name = f"encoder.blk.{layer}.{bias}"
            with self.subTest(tensor=name):
                m = copy.deepcopy(self.manifest)
                m["tensors"].append({"name": name, "type": "f32", "n_dims": 1, "ne": [width, 1, 1, 1],
                                     "stats": {"min": -0.1, "max": 0.1, "mean": 0.0, "std": 0.05}})
                self.assert_refused(self.digest(self.twin("bias", m, types="q4_0")), f"tensor {name} is present")

    def test_matrix_sources_accept_every_readable_block_type(self):
        matrices = 0
        for line in self.recipe.splitlines():
            m = re.fullmatch(r'source "([^"]+)" ([a-z0-9_,]+) \[([0-9,]+)\]', line)
            if not m or "q8_0" not in m.group(2).split(","):
                continue
            matrices += 1
            with self.subTest(source=m.group(1)):
                self.assertEqual(set(m.group(2).split(",")), MATRIX_TYPES)
                self.assertEqual(int(m.group(3).split(",")[-1]) % 256, 0, "the row fits a 256-wide block")
        self.assertGreater(matrices, 100)

    def test_traced_shape_is_the_stream_window(self):
        # The route test derives the default stream window (1301 mel frames)
        # from the streaming defaults; the template must be traced at it.
        fn = self.template["functions"][0]
        self.assertEqual(fn["inputs"][0]["shape"], [128, 1301])
        self.assertEqual(fn["outputs"][0]["shape"], [164, 512])
        self.assertTrue(self.template["id"].endswith("-f1301"))

    def test_shipped_gguf_matches(self):
        if not ARGS.gguf:
            self.skipTest("no shipped GGUF given")
        r = run([ARGS.tool, "digest", "--template", str(self.template_dir), "--gguf", ARGS.gguf])
        self.assert_matches(r)


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--template-dir", required=True)
    ap.add_argument("--gguf", default="")
    ARGS, rest = ap.parse_known_args()
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)


if __name__ == "__main__":
    main()
