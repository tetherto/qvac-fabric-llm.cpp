#!/usr/bin/env python3
"""The CosyVoice3 templates on GGUFs laid out like the converters' lower tiers.

The templates' own twins come from their reference-gguf.json files. The
front-end's holds only the seven flow tensors it reads, all F32, so the
cross-seed gate never shows the front-end template a flow GGUF as
convert-cosyvoice3-flow-to-gguf.py writes its Q8_0 and Q4_0 tiers: the speaker
projection (the front-end's only 2-D matmul weight) in the block type, every
other front-end tensor F32, next to the whole DiT. The HiFT templates' twins
are F32, while convert-cosyvoice3-hift-to-gguf.py --dtype f16 stores every
tensor of two or more dimensions as F16 except the F0 predictor's.

This gate builds those twins at production geometry: the flow from
cosyvoice3-flow-reference-gguf.json (`qvac-coreml-tool dump` of the pinned F32
flow, all 243 tensors and its metadata), the HiFT from the HiFT templates'
reference manifest (the whole HiFT GGUF), each tensor stored as the converter
stores it in that tier (the flow converter's own should_quant rule). It
asserts the twin holds exactly that storage, including the block type on the
speaker projection, then compares the C++ generator on the twin with the
unmodified exporter on its ggml-dequantized F32 copy (coreml_template.py
`real`): the weight.bin blobs and the spec must be equal.

usage: check_cosyvoice_tier_twins.py [--tool qvac-coreml-tool] [--python PY]
"""

import argparse
import importlib.util
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEECH = HERE.parents[1]
sys.path.insert(0, str(SPEECH / "coreml" / "python"))

import coreml_template as ctpl  # noqa: E402

TEMPLATES = SPEECH / "tts" / "coreml-templates"
FLOW_MANIFEST = HERE / "cosyvoice3-flow-reference-gguf.json"
HIFT_MANIFEST = TEMPLATES / "cosyvoice3-hift-m512" / "reference-gguf.json"
SPEAKER_PROJECTION = "flow/spk_embed_affine_layer/weight"
SEED = 11


def _flow_converter():
    spec = importlib.util.spec_from_file_location(
        "cosyvoice3_flow_converter", SPEECH / "tts" / "scripts" / "convert-cosyvoice3-flow-to-gguf.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Shape:
    """What the converters read of an array: its rank, numpy shape and size."""

    def __init__(self, tensor):
        ne = [int(x) for x in tensor["ne"][: int(tensor["n_dims"])]]
        self.ndim = len(ne)
        self.shape = tuple(reversed(ne))
        self.size = math.prod(ne)


def flow_tier_types(manifest, tier):
    """name -> storage of every flow tensor in a q8_0 / q4_0 tier: the 2-D
    matmul weights the converter quantizes (its should_quant) in the block
    type, everything else F32."""
    should_quant = _flow_converter().should_quant
    return {t["name"]: tier if should_quant(Shape(t)) else "f32" for t in manifest["tensors"]}


def hift_tier_types(manifest, tier):
    """name -> storage of every HiFT tensor in the f16 tier: the F0 predictor
    stays F32, other tensors of two or more dimensions (32 elements or more)
    are F16, the rest F32."""
    assert tier == "f16"
    out = {}
    for t in manifest["tensors"]:
        s = Shape(t)
        if t["name"].startswith("hift/f0_predictor/"):
            out[t["name"]] = "f32"
        else:
            out[t["name"]] = "f16" if s.ndim >= 2 and s.size >= 32 else "f32"
    return out


# (label, manifest, tier, types, templates, tensors that must hold the tier)
CASES = [
    ("flow", FLOW_MANIFEST, "q8_0", flow_tier_types, ["cosyvoice3-frontend-f1024"], [SPEAKER_PROJECTION]),
    ("flow", FLOW_MANIFEST, "q4_0", flow_tier_types, ["cosyvoice3-frontend-f1024"], [SPEAKER_PROJECTION]),
    ("hift", HIFT_MANIFEST, "f16", hift_tier_types, ["cosyvoice3-hift-f0-m512", "cosyvoice3-hift-m512"],
     ["hift/conv_pre/weight", "hift/conv_post/weight"]),
]


def check_case(tool, python, work, label, manifest_path, tier, types_of, templates, must_hold):
    failures = []
    manifest = json.loads(manifest_path.read_text())
    planned = types_of(manifest, tier)
    twin = ctpl.make_twin(tool, manifest_path, SEED, "f32", work / f"twin-{label}-{tier}.gguf", tensor_types=planned)
    held = ctpl.verified_types(twin)
    wrong = sorted(n for n, t in planned.items() if held.get(n) != t)
    if wrong:
        failures.append(f"{label} {tier}: the twin does not hold the converter's storage: {wrong[:5]}")
    for name in must_hold:
        if held.get(name) != tier:
            failures.append(f"{label} {tier}: {name} is {held.get(name)}, not {tier}")
    print(f"{label} {tier} twin: {ctpl.type_summary(held)}")
    for tid in templates:
        tdir = TEMPLATES / tid
        sources = ctpl.recipe_source_types((tdir / "recipe.txt").read_text())
        print(f"  {tid} sources: {ctpl.type_summary({n: held[n] for n in sources if n in held})}")
        real = work / f"real-{tid}-{tier}"
        real.mkdir()
        try:
            result = ctpl.check_real(tool, tdir, twin, python, SPEECH, real)
        except ctpl.TemplateError as e:
            failures.append(f"{tid} on the {tier} twin: the template refused it: {e}")
            continue
        finally:
            shutil.rmtree(real, ignore_errors=True)
        detail = (f"spec differs at {result['spec_diff'][:3]}" if result.get("spec_diff") else
                  (result["verify"][-1] if result.get("verify") else result.get("verify_stderr", "")))
        print(f"  {tid}: generator vs exporter on the dequantized twin: {detail}")
        if not result["pass"]:
            failures.append(f"{tid} on the {tier} twin: the generated package differs from the exporter's")
    twin.unlink()
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tool", help="qvac-coreml-tool (default: $QVAC_COREML_TOOL or PATH)")
    p.add_argument("--python", help="interpreter for the exporter (default: this one)")
    a = p.parse_args()
    tool = ctpl.find_tool(a.tool)
    failures = []
    with tempfile.TemporaryDirectory(prefix="cosyvoice3-tier-twins-") as tmp:
        for case in CASES:
            failures += check_case(tool, a.python, Path(tmp), *case)
    for f in failures:
        print(f"FAIL {f}")
    print(f"cosyvoice3 tier twins: {'FAIL' if failures else 'PASS'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
