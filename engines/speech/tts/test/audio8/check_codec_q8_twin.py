#!/usr/bin/env python3
"""The Audio8 codec template on a decoder in the Q8_0 storage tier.

convert-audio8-codec-to-gguf.py --dtype q8_0 stores the post-transformer's
matrices as Q8_0 and keeps the synthesis inputs the template reads at F16 or
F32 (audio8_reference.codec_tensor_role). The template's own twins come from
reference-gguf.json, which holds only those synthesis tensors, so they never
show the template a decoder laid out like a Q8_0 production file. This gate
builds that twin from the whole decoder's manifest (decoder-reference-gguf.json,
`qvac-coreml-tool dump` of the pinned F16 decoder), asserts it really holds
Q8_0 matrices and keeps every synthesis input at the converter's F16/F32
storage, then compares the C++ generator on the twin with the unmodified
exporter on its ggml-dequantized F32 copy (coreml_template.py `real`): the
weight.bin blobs and the spec must be equal.

usage: check_codec_q8_twin.py [--tool qvac-coreml-tool] [--python PY]
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEECH = HERE.parents[2]
sys.path.insert(0, str(SPEECH / "coreml" / "python"))
sys.path.insert(0, str(SPEECH / "tts" / "scripts"))

import audio8_reference as ref  # noqa: E402
import coreml_template as ctpl  # noqa: E402

TEMPLATE = SPEECH / "tts" / "coreml-templates" / "audio8-codec-w64"
MANIFEST = HERE / "decoder-reference-gguf.json"
SEED = 7
TIER = "q8_0"


class Shape:
    """What codec_tensor_role reads of an array: its rank and numpy shape."""

    def __init__(self, tensor):
        ne = [int(x) for x in tensor["ne"][: int(tensor["n_dims"])]]
        self.ndim = len(ne)
        self.shape = tuple(reversed(ne))


def tier_types(manifest, tier):
    """name -> storage type of every tensor, as the converter writes the tier."""
    return {t["name"]: ref.storage_encoding(tier, ref.codec_tensor_role(t["name"], Shape(t)))
            for t in manifest["tensors"]}


def check(tool, python, work):
    manifest = json.loads(MANIFEST.read_text())
    planned = tier_types(manifest, TIER)
    recipe = (TEMPLATE / "recipe.txt").read_text()
    sources = ctpl.recipe_source_types(recipe)
    twin = ctpl.make_twin(tool, MANIFEST, SEED, "f32", work / "twin-q8_0.gguf", tensor_types=planned)
    held = ctpl.verified_types(twin)
    failures = []
    wrong = sorted(n for n, t in planned.items() if held.get(n) != t)
    if wrong:
        failures.append(f"the twin does not hold the planned storage: {wrong[:5]}")
    quantized = sorted(n for n, t in held.items() if t == TIER)
    if not quantized:
        failures.append(f"the twin holds no {TIER} matrix")
    missing = sorted(n for n in sources if n not in held)
    if missing:
        failures.append(f"recipe sources missing from the decoder manifest: {missing[:5]}")
    synthesis = {n: held[n] for n in sources if n in held}
    lowered = sorted(n for n, t in synthesis.items() if t not in ("f16", "f32"))
    if lowered:
        failures.append(f"synthesis inputs below F16: {lowered[:5]}")
    print(f"twin {TIER}: {ctpl.type_summary(held)}; synthesis inputs {ctpl.type_summary(synthesis)}")
    try:
        result = ctpl.check_real(tool, TEMPLATE, twin, python, SPEECH, work / "real")
    except ctpl.TemplateError as e:
        failures.append(f"the template refused the twin: {e}")
        return failures
    detail = (f"spec differs at {result['spec_diff'][:3]}" if result.get("spec_diff") else
              (result["verify"][-1] if result.get("verify") else result.get("verify_stderr", "")))
    print(f"generator vs exporter on the dequantized twin: {detail}")
    if not result["pass"]:
        failures.append("the generated package differs from the exporter's")
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tool", help="qvac-coreml-tool (default: $QVAC_COREML_TOOL or PATH)")
    p.add_argument("--python", help="interpreter for the exporter (default: this one)")
    a = p.parse_args()
    tool = ctpl.find_tool(a.tool)
    with tempfile.TemporaryDirectory(prefix="audio8-q8-twin-") as tmp:
        work = Path(tmp)
        (work / "real").mkdir()
        failures = check(tool, a.python, work)
    for f in failures:
        print(f"FAIL {f}")
    print(f"audio8 codec {TIER} twin: {'FAIL' if failures else 'PASS'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
