#!/usr/bin/env python3
"""Add the TranscribePsy2 Clean Mode adapter to an existing GGUF.

Copies the GGUF's metadata and tensors unchanged and appends the `clean.*`
tensors read from the model's NeMo checkpoint, so a published quantization
gains Clean Mode without being converted or quantized again. The result
transcribes verbatim by default and cleans up with `--clean-mode`.

Requires the converter's dependencies (numpy, torch, gguf, pyyaml).
"""

import argparse
import importlib.util
from pathlib import Path

import clean_mode

CONVERTER_PATH = Path(__file__).with_name("convert-nemo-to-gguf.py")
ARCHITECTURE_KEY = "general.architecture"
VIRTUAL_KEY_PREFIX = "GGUF."
MODEL_TYPE_KEY = "parakeet.model.type"
LAYER_COUNT_KEY = "parakeet.encoder.n_layers"
SUPPORTED_MODEL_TYPE = "tdt"
ADAPTER_DTYPE = "float16"
BIAS_DTYPE = "float32"


def load_converter():
    spec = importlib.util.spec_from_file_location("convert_nemo_to_gguf", CONVERTER_PATH)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    return converter


def is_copied_field(field):
    return field.name != ARCHITECTURE_KEY and not field.name.startswith(VIRTUAL_KEY_PREFIX)


def copy_metadata(reader, writer):
    import gguf

    for field in filter(is_copied_field, reader.fields.values()):
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), value_type, sub_type=sub_type)


def copy_tensors(reader, writer):
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type,
                          tensor_endianess=reader.endianess)


def tensor_adder(writer, dtype):
    def add(name, tensor):
        writer.add_tensor(name, tensor.detach().cpu().numpy().astype(dtype))

    return add


def adapted_layer_count(adapter):
    return 1 + max(clean_mode.encoder_site(module)[0] for module in clean_mode.adapted_modules(adapter))


def validate_source(reader, adapter):
    if clean_mode.RANK_KEY in reader.fields:
        raise ValueError("The GGUF already holds a Clean Mode adapter")
    model_type = reader.fields[MODEL_TYPE_KEY].contents()
    if model_type != SUPPORTED_MODEL_TYPE:
        raise ValueError(f"Clean Mode needs a TDT GGUF, got '{model_type}'")
    gguf_layers = int(reader.fields[LAYER_COUNT_KEY].contents())
    adapter_layers = adapted_layer_count(adapter)
    if gguf_layers != adapter_layers:
        raise ValueError(
            f"The checkpoint adapts {adapter_layers} encoder layers, the GGUF has {gguf_layers}")


def write_gguf(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def add_clean_mode(gguf_path, checkpoint_path, output_path, load_checkpoint=None):
    import gguf

    gguf_path, output_path = Path(gguf_path), Path(output_path)
    if output_path.exists():
        raise ValueError(f"The output already exists: {output_path}")
    load_checkpoint = load_checkpoint or load_converter().load_nemo
    cfg, state = load_checkpoint(Path(checkpoint_path))[:2]
    if not clean_mode.has_clean_mode(state):
        raise ValueError("The checkpoint holds no Clean Mode adapter")
    base, adapter = clean_mode.split_clean_mode(state)
    reader = gguf.GGUFReader(gguf_path)
    validate_source(reader, adapter)
    writer = gguf.GGUFWriter(output_path, reader.fields[ARCHITECTURE_KEY].contents(),
                             endianess=reader.endianess)
    writer.data_alignment = reader.alignment
    copy_metadata(reader, writer)
    copy_tensors(reader, writer)
    pairs = clean_mode.write_clean_mode(writer, base, adapter, cfg,
                                        tensor_adder(writer, ADAPTER_DTYPE),
                                        tensor_adder(writer, BIAS_DTYPE))
    write_gguf(writer)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True, help="Verbatim TranscribePsy2 GGUF")
    parser.add_argument("--ckpt", type=Path, required=True,
                        help="NeMo checkpoint the GGUF was converted from, with its Clean Mode adapter")
    parser.add_argument("--out", type=Path, required=True, help="New GGUF (must not exist)")
    args = parser.parse_args()
    pairs = add_clean_mode(args.gguf, args.ckpt, args.out)
    print(f"Added {pairs} Clean Mode low-rank pairs: {args.out}")


if __name__ == "__main__":
    main()
