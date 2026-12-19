"""The CTC 0.6B and Unified RNN-T 0.6B encoder templates match only the GGUFs
their traced graphs compute.

Each template was traced from one GGUF at 15 s (1501 mel frames): 24 layers of
width 1024, x-scaling, linear and convolution biases, batch-normalised
convolution, full-context attention. CTC 0.6B takes 80 mel bins and its
1025-token vocabulary; Unified RNN-T takes 128 mel bins and records the
chunked-limited attention and dynamic-chunked convolution styles its
checkpoint streams with (the offline trace uses full context). Twins come from
the template's reference-gguf.json (the shipped GGUF's metadata and tensor
geometry) through `qvac-coreml-tool twin`; `digest` refuses a GGUF the
template does not match with "no_template: <reason>". Checked here:

- a twin of the reference matches, with q8_0 or mixed q8_0 / q4_0 matrices;
- a GGUF of another model type, layer count, mel-bin count or bias setting,
  or with causal downsampling or a causal convolution context, gets
  no_template (a non-causal context written "None", a null value in the NeMo
  config, or "default", none in the config, matches: the engine and the
  exporter treat both alike), and so does, for the CTC template, IndicConformer (the same
  encoder geometry with a 5633-token vocabulary, not validated with it);
- a GGUF without one of the biases the traced graph adds gets no_template;
- every matrix source accepts exactly the supported types: f32, f16, bf16,
  the legacy q4_0, q4_1, q5_0, q5_1 and q8_0, the K-quants q2_K, q3_K, q4_K,
  q5_K and q6_K, the nine IQ types (iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s,
  iq3_xxs, iq3_s, iq4_nl, iq4_xs) and the ternary TQ1_0 and TQ2_0; a twin
  with TQ1_0 and TQ2_0 matrices matches;
- the template is traced at 15 s (mel x 1501 in, 188 x 1024 out) and has no
  mel_valid_mask input: under use = automatic the engine runs an input that
  would leave it mostly zero padding on ggml (use = require pads it), and a
  longer input runs on overlapping 15 s windows;
- with --gguf, the shipped GGUF matches.

Usage: test_offline_encoder_template_match.py --tool <qvac-coreml-tool>
           --template-dir <parakeet-ctc-600m-f1501-p6 | parakeet-unified-600m-f1501-p6>
           [--gguf <shipped.gguf>]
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

N_LAYERS = 24

# Per family: the mel bins it reads and the metadata changes that describe a
# model the template must refuse, with the reason digest gives.
FAMILIES = {
    "parakeet-ctc-600m-f1501-p6": {
        "n_mels": 80,
        "refused": {
            "rnnt": ({"parakeet.model.type": "rnnt"}, "metadata parakeet.model.type"),
            "indic-conformer": ({"parakeet.ctc.vocab_size": 5633}, "metadata parakeet.ctc.vocab_size"),
            "mels-128": ({"parakeet.preproc.n_mels": 128}, "metadata parakeet.preproc.n_mels"),
        },
    },
    "parakeet-unified-600m-f1501-p6": {
        "n_mels": 128,
        "refused": {
            "tdt": ({"parakeet.model.type": "tdt"}, "metadata parakeet.model.type"),
            "ctc": ({"parakeet.model.type": "ctc"}, "metadata parakeet.model.type"),
            "regular-attention": ({"parakeet.encoder.att_context_style": "regular"},
                                  "metadata parakeet.encoder.att_context_style"),
            "bounded-context": ({"parakeet.encoder.att_context_size_left": 70},
                                "metadata parakeet.encoder.att_context_size_left"),
        },
    },
}

# Refused by both: another depth, no biases, no x-scaling, causal downsampling,
# and a causal convolution context alone (the offline encoder route requires
# non-causal convolution as well, so such a GGUF could never use the bundle).
COMMON_REFUSED = {
    "layers-17": ({"parakeet.encoder.n_layers": 17}, "metadata parakeet.encoder.n_layers"),
    "no-bias": ({"parakeet.encoder.use_bias": False}, "metadata parakeet.encoder.use_bias"),
    "no-xscaling": ({"parakeet.encoder.xscaling": False}, "metadata parakeet.encoder.xscaling"),
    "causal": ({"parakeet.encoder.causal_downsampling": True}, "metadata parakeet.encoder.causal_downsampling"),
    "causal-conv": ({"parakeet.encoder.conv_context_size": "causal"},
                    "metadata parakeet.encoder.conv_context_size"),
}

# The matrix types the templates accept, and no others (MXFP4 and NVFP4, for
# example, are not among them): f32, f16, bf16, the legacy types, the
# K-quants, the nine IQ types and the ternary TQ1_0 and TQ2_0. Each block is
# 32 or 256 wide and divides the matrices' rows (all multiples of 256).
MATRIX_TYPES = {
    "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1",
    "q2_k", "q3_k", "q4_k", "q5_k", "q6_k",
    "iq2_xxs", "iq2_xs", "iq3_xxs", "iq1_s", "iq3_s", "iq2_s", "iq4_nl", "iq4_xs", "iq1_m",
    "tq1_0", "tq2_0",
}


def run(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


class OfflineEncoderTemplateMatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.template_dir = Path(ARGS.template_dir)
        cls.manifest = json.loads((cls.template_dir / "reference-gguf.json").read_text())
        cls.template = json.loads((cls.template_dir / "template.json").read_text())
        cls.recipe = (cls.template_dir / "recipe.txt").read_text()
        cls.family = FAMILIES[cls.template["id"]]

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    def twin(self, name, manifest=None, types="q8_0", tensors=True, tensor_types=()):
        """A twin of `manifest` (default the reference). tensors=False keeps
        only the metadata: enough for a refusal decided on metadata.
        tensor_types: `name=type` entries written in that type."""
        m = copy.deepcopy(manifest or self.manifest)
        if not tensors:
            m["tensors"] = []
        path = Path(self.work.name) / f"{name}.json"
        path.write_text(json.dumps(m))
        out = Path(self.work.name) / f"{name}.gguf"
        forced = [a for t in tensor_types for a in ("--tensor-type", t)]
        r = run([ARGS.tool, "twin", "--manifest", str(path), "--seed", "1", "--types", types, *forced,
                 "-o", str(out)])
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
        self.assertEqual(json.loads(r.stdout)["template"], self.template["id"])

    def assert_refused(self, r, reason):
        self.assertNotEqual(r.returncode, 0, "the template matched")
        self.assertIn("no_template: " + reason, r.stderr)

    def test_reference_matches(self):
        self.assert_matches(self.digest(self.twin("reference")))

    def test_mixed_quant_matches(self):
        self.assert_matches(self.digest(self.twin("mixed", types="q8_0,q4_0")))

    def test_ternary_matrices_match(self):
        # The first layer's query projection (rows of 1024) in TQ2_0 and its
        # first feed-forward matrix (rows of 1024) in TQ1_0: 256-wide blocks.
        forced = ["encoder.blk.0.attn.q.weight=tq2_0", "encoder.blk.0.ff1.linear1.weight=tq1_0"]
        for t in forced:
            self.assertRegex(self.recipe, r'source "%s" [a-z0-9_,]*\b%s\b' % tuple(re.escape(x) for x in t.split("=")))
        self.assert_matches(self.digest(self.twin("ternary", tensor_types=forced)))

    def test_non_causal_convolution_spellings_match(self):
        # The converter writes "None" for a null conv_context_size and
        # "default" when the config has none; the causal twin in
        # test_other_models_refused changes the same key.
        self.assertEqual(self.template["match"]["metadata"].get("parakeet.encoder.conv_context_size"),
                         {"one_of": ["None", "default"]})
        ref = {e["key"]: e["value"] for e in self.manifest["metadata"]}
        self.assertEqual(ref.get("parakeet.encoder.conv_context_size"), "None")
        self.assert_matches(self.digest(self.twin(
            "default-convolution", self.with_meta(**{"parakeet.encoder.conv_context_size": "default"}))))

    def test_other_models_refused(self):
        cases = dict(COMMON_REFUSED)
        cases.update(self.family["refused"])
        for name, (values, reason) in cases.items():
            with self.subTest(model=name):
                self.assert_refused(self.digest(self.twin(name, self.with_meta(**values), tensors=False)), reason)

    def test_missing_bias_refused(self):
        # The first and the last layer, an attention and a convolution bias.
        for layer, bias in [(0, "attn.q.bias"), (N_LAYERS - 1, "conv.dw.bias")]:
            name = f"encoder.blk.{layer}.{bias}"
            with self.subTest(tensor=name):
                self.assertIn(f'source "{name}" ', self.recipe, "the recipe reads the bias")
                m = copy.deepcopy(self.manifest)
                m["tensors"] = [t for t in m["tensors"] if t["name"] != name]
                self.assert_refused(self.digest(self.twin("no-bias", m, types="q4_0")), f"tensor {name} is absent")

    def test_matrix_sources_accept_the_supported_types(self):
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

    def test_traced_shape_is_15_seconds(self):
        # 1 + 240000 / 160 mel frames; 188 encoder frames after 8x subsampling.
        fn = self.template["functions"][0]
        self.assertEqual([i["name"] for i in fn["inputs"]], ["mel"])
        self.assertEqual(fn["inputs"][0]["shape"], [self.family["n_mels"], 1501])
        self.assertEqual(fn["outputs"][0]["shape"], [188, 1024])
        self.assertTrue(self.template["id"].endswith("-f1501-p6"))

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
