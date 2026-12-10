"""The TDT 0.6B v3 encoder template matches only the GGUFs its traced graph computes.

The template was traced from the TDT 0.6B v3 GGUF at 15 s (1501 mel frames):
24 layers of width 1024, no x-scaling, no linear or convolution biases,
batch-normalised non-causal convolution, full-context attention. Twins come
from the template's reference-gguf.json (the shipped GGUF's metadata and
tensor geometry) through `qvac-coreml-tool twin`; `digest` refuses a GGUF the
template does not match with "no_template: <reason>". Checked here:

- a twin of the reference matches, with q8_0 or mixed q8_0 / q4_0 matrices;
- a GGUF of another model type, depth, width, mel-bin count or attention
  setting gets no_template, and so does one with causal downsampling or a
  causal convolution (the engine runs a causal encoder on ggml only, so a
  generated sidecar would never be used);
- the converter writes a non-causal convolution as "None" (a null
  conv_context_size) or "default" (none in the config); the engine and the
  exporter treat both alike, and so does the match;
- a GGUF that holds an optional encoder bias (an FF, attention or convolution
  bias the ggml encoder adds when present) gets no_template: the traced graph
  has none, so generating from it would silently drop the bias;
- the template is traced at 15 s (128 x 1501 mel and a 1501-frame valid mask
  in, 188 x 1024 out);
- with --gguf, the shipped GGUF matches.

Usage: test_tdt_encoder_template_match.py --tool <qvac-coreml-tool>
           --template-dir <parakeet-tdt-600m-f1501-p6> [--gguf <shipped.gguf>]
"""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ARGS = None

TEMPLATE_ID = "parakeet-tdt-600m-f1501-p6"
N_LAYERS = 24

# The per-layer biases the converter writes whenever the checkpoint has them
# and the ggml encoder adds whenever the GGUF has them (maybe_tensor).
OPTIONAL_LAYER_BIASES = [
    "ff1.linear1.bias", "ff1.linear2.bias",
    "attn.q.bias", "attn.k.bias", "attn.v.bias", "attn.qkv.bias", "attn.out.bias",
    "conv.pw1.bias", "conv.dw.bias", "conv.pw2.bias",
    "ff2.linear1.bias", "ff2.linear2.bias",
]


def run(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


class TdtTemplateMatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.template_dir = Path(ARGS.template_dir)
        cls.manifest = json.loads((cls.template_dir / "reference-gguf.json").read_text())
        cls.template = json.loads((cls.template_dir / "template.json").read_text())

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

    def test_other_models_refused(self):
        cases = {
            "ctc": ({"parakeet.model.type": "ctc"}, "metadata parakeet.model.type"),
            "rnnt": ({"parakeet.model.type": "rnnt"}, "metadata parakeet.model.type"),
            "layers-17": ({"parakeet.encoder.n_layers": 17}, "metadata parakeet.encoder.n_layers"),
            "d-model-512": ({"parakeet.encoder.d_model": 512}, "metadata parakeet.encoder.d_model"),
            "mels-80": ({"parakeet.preproc.n_mels": 80}, "metadata parakeet.preproc.n_mels"),
            "bias": ({"parakeet.encoder.use_bias": True}, "metadata parakeet.encoder.use_bias"),
            "chunked-attention": ({"parakeet.encoder.att_context_style": "chunked_limited"},
                                  "metadata parakeet.encoder.att_context_style"),
            "causal-downsampling": ({"parakeet.encoder.causal_downsampling": True},
                                    "metadata parakeet.encoder.causal_downsampling"),
            # The only change a causal TDT checkpoint makes to the metadata the
            # template reads: every other key keeps the reference value.
            "causal-convolution": ({"parakeet.encoder.conv_context_size": "causal"},
                                   "metadata parakeet.encoder.conv_context_size"),
        }
        for name, (values, reason) in cases.items():
            with self.subTest(model=name):
                self.assert_refused(self.digest(self.twin(name, self.with_meta(**values), tensors=False)), reason)

    def test_match_records_the_offline_convolution(self):
        self.assertEqual(self.template["match"]["metadata"].get("parakeet.encoder.conv_context_size"),
                         {"one_of": ["None", "default"]})
        ref = {e["key"]: e["value"] for e in self.manifest["metadata"]}
        self.assertEqual(ref.get("parakeet.encoder.conv_context_size"), "None")

    def test_default_convolution_matches(self):
        # A config without conv_context_size converts to "default", which
        # the engine and the exporter treat as non-causal like "None"; the
        # causal twin in test_other_models_refused changes the same key.
        self.assert_matches(self.digest(self.twin(
            "default-convolution", self.with_meta(**{"parakeet.encoder.conv_context_size": "default"}))))

    def test_absent_tensors_list_every_optional_bias(self):
        want = sorted(f"encoder.blk.{i}.{b}" for i in range(N_LAYERS) for b in OPTIONAL_LAYER_BIASES)
        got = self.template["match"].get("absent_tensors")
        self.assertIsInstance(got, list)
        self.assertEqual(sorted(got), want)
        present = {t["name"] for t in self.manifest["tensors"]}
        self.assertFalse(present & set(want), "the reference GGUF holds an optional bias")

    def test_optional_bias_refused(self):
        # The first and the last layer, an FF and a convolution bias.
        for layer, bias, width in [(0, "ff1.linear1.bias", 4096), (N_LAYERS - 1, "conv.dw.bias", 1024)]:
            name = f"encoder.blk.{layer}.{bias}"
            with self.subTest(tensor=name):
                m = copy.deepcopy(self.manifest)
                m["tensors"].append({"name": name, "type": "f32", "n_dims": 1, "ne": [width, 1, 1, 1],
                                     "stats": {"min": -0.1, "max": 0.1, "mean": 0.0, "std": 0.05}})
                self.assert_refused(self.digest(self.twin("bias", m, types="q4_0")), f"tensor {name} is present")

    def test_traced_shape_is_15_seconds(self):
        # 1 + 240000 / 160 mel frames; 188 encoder frames after 8x subsampling.
        fn = self.template["functions"][0]
        self.assertEqual([i["name"] for i in fn["inputs"]], ["mel", "mel_valid_mask"])
        self.assertEqual(fn["inputs"][0]["shape"], [128, 1501])
        self.assertEqual(fn["inputs"][1]["shape"], [1501])
        self.assertEqual(fn["outputs"][0]["shape"], [188, 1024])
        self.assertEqual(self.template["id"], TEMPLATE_ID)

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
