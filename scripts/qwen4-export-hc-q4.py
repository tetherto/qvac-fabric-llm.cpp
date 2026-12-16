"""Export Qwen4 hyper-connection weights for Apple expert streaming."""

import argparse
import re
from pathlib import Path

from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter
from gguf.quants import dequantize, quantize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output file already exists")

    reader = GGUFReader(args.model)
    pattern = re.compile(r"blk\.(\d+)\.hc_(attn|ffn)_(up|down_inject)\.weight")
    tensors = [tensor for tensor in reader.tensors if pattern.fullmatch(tensor.name)]
    expected = {f"blk.{layer}.hc_{branch}_{op}.weight" for layer in range(40)
                for branch in ("attn", "ffn") for op in ("up", "down_inject")}
    if {tensor.name for tensor in tensors} != expected:
        parser.error("expected four hyper-connection weights in each of 40 layers")
    writer = GGUFWriter(args.output, "qwen4exp", use_temp_file=True)
    for tensor in tensors:
        if tensor.tensor_type != GGMLQuantizationType.BF16:
            parser.error(f"expected BF16 weights for {tensor.name}")
        values = dequantize(tensor.data, tensor.tensor_type)
        packed = quantize(values, GGMLQuantizationType.Q4_0)
        writer.add_tensor(tensor.name, packed, raw_dtype=GGMLQuantizationType.Q4_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
