"""TranscribePsy2 Clean Mode in the Core ML exports.

A dual-mode package holds two functions over one set of weights. `main`
transcribes verbatim and is the default, so an engine that knows nothing of
Clean Mode loads the package as a plain verbatim sidecar. `clean` adds the
adapter: the encoder keeps every verbatim projection and adds the low-rank
term next to it, the decoder swaps its two adapted biases. Core ML stores a
weight both functions use once, so the package grows by the adapter alone.

The GGUF read here is one written with `--clean-mode embed`; its `clean.*`
tensors are described in clean_mode.py.
"""

import importlib.util
import tempfile
from pathlib import Path


def load_script(scripts_dir, filename, module_name):
    spec = importlib.util.spec_from_file_location(module_name, str(Path(scripts_dir) / filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GGUF = load_script(Path(__file__).resolve().parent, "clean_mode.py", "parakeet_clean_mode")

VERBATIM_FUNCTION = "main"
CLEAN_FUNCTION = "clean"
FUNCTIONS = (VERBATIM_FUNCTION, CLEAN_FUNCTION)
FUNCTION_METADATA_KEY = "parakeet.clean_mode.function"
SOURCE_FUNCTION = "main"
ENCODER_SITES = tuple(GGUF.ENCODER_SITES.values())
POSITION_SITE = "attn.pos"
DOWN_SUFFIX = ".down"
UP_SUFFIX = ".up"
LSTM_INPUT_BIAS = GGUF.GGUF_LSTM_INPUT_BIAS[len(GGUF.GGUF_PREFIX):]
JOINT_PREDICTION_BIAS = GGUF.GGUF_JOINT_PREDICTION_BIAS[len(GGUF.GGUF_PREFIX):]


def has_adapter(weights):
    return any(name.startswith(GGUF.GGUF_PREFIX) for name in weights)


def require_adapter(weights):
    if not has_adapter(weights):
        raise ValueError("--clean-mode needs a GGUF converted with --clean-mode embed")


def pair_stem(layer, site):
    return f"{GGUF.GGUF_PREFIX}blk.{layer}.{site}"


def low_rank_pair(weights, layer, site):
    """`down` as [rank, inputs] and `up` as [outputs, rank], `up` already scaled."""
    stem = pair_stem(layer, site)
    return weights[stem + DOWN_SUFFIX], weights[stem + UP_SUFFIX]


def low_rank_delta(weights, layer, site):
    down, up = low_rank_pair(weights, layer, site)
    return up @ down


def adapted_weight(weights, layer, site):
    """The projection of one site with the adapter added, in the verbatim weight's shape."""
    weight = weights[f"encoder.blk.{layer}.{site}.weight"]
    return weight + low_rank_delta(weights, layer, site).view_as(weight)


def adapted_layers(weights):
    stems = (name[len(f"{GGUF.GGUF_PREFIX}blk."):] for name in weights
             if name.startswith(f"{GGUF.GGUF_PREFIX}blk."))
    return sorted({int(stem.split(".", 1)[0]) for stem in stems})


def clean_encoder_weights(weights):
    """The weights of the encoder transcribing in Clean Mode, adapter folded in."""
    folded = type(weights)(weights)
    for layer in adapted_layers(weights):
        for site in ENCODER_SITES:
            folded[f"encoder.blk.{layer}.{site}.weight"] = adapted_weight(weights, layer, site)
    return folded


def clean_decoder_weights(weights):
    """The decoder's weights with the two Clean Mode biases in place of the verbatim ones."""
    clean = type(weights)(weights)
    clean[LSTM_INPUT_BIAS] = weights[GGUF.GGUF_LSTM_INPUT_BIAS]
    clean[JOINT_PREDICTION_BIAS] = weights[GGUF.GGUF_JOINT_PREDICTION_BIAS]
    return clean


def weight_bytes(package):
    return sum(path.stat().st_size for path in Path(package).rglob("*.bin"))


def source_package(directory, function):
    return Path(directory) / f"{function}.mlpackage"


def function_sources(directory):
    """The single-function packages of a dual-mode package, by function name."""
    return {function: source_package(directory, function) for function in FUNCTIONS}


def save_sources(verbatim, clean, directory):
    """Save the two converted models as single-function packages, by function name."""
    sources = function_sources(directory)
    for function, model in zip(FUNCTIONS, (verbatim, clean)):
        model.save(str(sources[function]))
    return sources


def function_descriptor(sources):
    import coremltools as ct

    descriptor = ct.utils.MultiFunctionDescriptor()
    for function, source in sources.items():
        descriptor.add_function(str(source), SOURCE_FUNCTION, function)
    descriptor.default_function_name = VERBATIM_FUNCTION
    return descriptor


def merge_sources(sources, metadata, out):
    """Write the saved functions as one package that stores a shared weight once;
    returns the bytes of weights it holds."""
    import coremltools as ct

    out = Path(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        merged = Path(temporary) / "merged.mlpackage"
        ct.utils.save_multifunction(function_descriptor(sources), str(merged))
        package = ct.models.MLModel(str(merged), skip_model_load=True)
        package.user_defined_metadata.update(metadata)
        package.user_defined_metadata[FUNCTION_METADATA_KEY] = CLEAN_FUNCTION
        package.save(str(out))
    return weight_bytes(out)
