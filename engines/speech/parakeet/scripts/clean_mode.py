"""TranscribePsy2 Clean Mode: the adapter a NeMo checkpoint carries next to its weights.

The checkpoint keeps the adapter under `clean_mode.*`: one low-rank pair
(`A`, `B`) per adapted encoder matrix, a vector added to the prediction
network's input and a vector added to the joint network's prediction bias.
`model_config.yaml` holds the rank and alpha under `transcribepsy2.clean_mode`.

A GGUF carries the adapter as `clean.*` tensors: `down` is `A`, `up` is `B`
times alpha / rank, and the two decoder biases are stored with the adapter
already added, so the engine reads them in place of the verbatim ones. The
engine binds a pair for every site of every encoder layer, so only an adapter
that covers them all is written; a partial one can still be folded.
"""

CHECKPOINT_PREFIX = "clean_mode."
ENCODER_LAYER_PREFIX = "encoder.layers."
GGUF_PREFIX = "clean."
RANK_KEY = "parakeet.clean_mode.rank"
ALPHA_KEY = "parakeet.clean_mode.alpha"
DECODER_INPUT = "decoder_input"
JOINT_HIDDEN = "joint_hidden"
LSTM = "decoder.prediction.dec_rnn.lstm"
LSTM_INPUT_WEIGHT = f"{LSTM}.weight_ih_l0"
LSTM_INPUT_BIAS = f"{LSTM}.bias_ih_l0"
JOINT_PREDICTION_BIAS = "joint.pred.bias"
GGUF_LSTM_INPUT_BIAS = f"{GGUF_PREFIX}tdt.predict.lstm.0.b_ih"
GGUF_JOINT_PREDICTION_BIAS = f"{GGUF_PREFIX}tdt.joint.pred.bias"
MODES = ["omit", "embed", "fold"]

ENCODER_SITES = {
    "feed_forward1.linear1": "ff1.linear1",
    "feed_forward1.linear2": "ff1.linear2",
    "self_attn.linear_q": "attn.q",
    "self_attn.linear_k": "attn.k",
    "self_attn.linear_v": "attn.v",
    "self_attn.linear_out": "attn.out",
    "self_attn.linear_pos": "attn.pos",
    "conv.pointwise_conv1": "conv.pw1",
    "conv.pointwise_conv2": "conv.pw2",
    "feed_forward2.linear1": "ff2.linear1",
    "feed_forward2.linear2": "ff2.linear2",
}


def has_clean_mode(state):
    return any(name.startswith(CHECKPOINT_PREFIX) for name in state)


def split_clean_mode(state):
    """The checkpoint's own tensors and its Clean Mode adapter, as two dicts."""
    base = {}
    adapter = {}
    for name, tensor in state.items():
        if name.startswith(CHECKPOINT_PREFIX):
            adapter[name[len(CHECKPOINT_PREFIX):]] = tensor
        else:
            base[name] = tensor
    return base, adapter


def clean_mode_spec(cfg):
    spec = (cfg.get("transcribepsy2") or {}).get("clean_mode")
    if not spec:
        raise ValueError("checkpoint config has no transcribepsy2.clean_mode section")
    rank = int(spec["rank"])
    alpha = float(spec["alpha"])
    if rank <= 0 or alpha <= 0:
        raise ValueError("Clean Mode rank and alpha must be positive")
    return rank, alpha


def adapted_modules(adapter):
    return sorted({name.rsplit(".", 1)[0] for name in adapter if name.endswith((".A", ".B"))})


def encoder_site(module):
    """`layers.<i>.<site>` as (layer index, GGUF site stem)."""
    parts = module.split(".", 2)
    if len(parts) != 3 or parts[0] != "layers" or not parts[1].isdigit() or parts[2] not in ENCODER_SITES:
        raise ValueError(f"Clean Mode adapts an encoder module the engine does not support: {module}")
    return int(parts[1]), ENCODER_SITES[parts[2]]


def validate_pair(module, weight, down, up, rank):
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    if tuple(down.shape) != (rank, in_features) or tuple(up.shape) != (out_features, rank):
        raise ValueError(f"Clean Mode pair of {module} does not match its weight shape")


def validate_adapter(state, adapter, rank):
    for vector in (DECODER_INPUT, JOINT_HIDDEN):
        if vector not in adapter:
            raise ValueError(f"Clean Mode adapter has no {vector} vector")
    modules = adapted_modules(adapter)
    expected = {DECODER_INPUT, JOINT_HIDDEN}
    for module in modules:
        encoder_site(module)
        expected.update({f"{module}.A", f"{module}.B"})
        weight = state.get(f"encoder.{module}.weight")
        if weight is None:
            raise ValueError(f"Clean Mode adapts encoder.{module}.weight, which the model does not have")
        validate_pair(module, weight, adapter[f"{module}.A"], adapter[f"{module}.B"], rank)
    if set(adapter) != expected:
        raise ValueError(f"Clean Mode adapter has unexpected tensors: {sorted(set(adapter) - expected)}")
    return modules


def encoder_layer_indices(state):
    names = (name[len(ENCODER_LAYER_PREFIX):] for name in state if name.startswith(ENCODER_LAYER_PREFIX))
    return {int(name.split(".", 1)[0]) for name in names if name.split(".", 1)[0].isdigit()}


def required_modules(state):
    """Every encoder module the engine binds a pair for: all sites of all layers."""
    layers = range(1 + max(encoder_layer_indices(state), default=-1))
    return {f"layers.{layer}.{site}" for layer in layers for site in ENCODER_SITES}


def validate_coverage(state, modules):
    missing = sorted(required_modules(state) - set(modules))
    if missing:
        raise ValueError(
            f"Clean Mode adapter lacks {len(missing)} of the encoder pairs the engine requires, "
            f"the first is {missing[0]}; a partial adapter can only be folded into the weights")


def clean_decoder_biases(state, adapter):
    """The LSTM input bias and the joint prediction bias with the adapter added."""
    lstm_bias = state[LSTM_INPUT_BIAS] + state[LSTM_INPUT_WEIGHT] @ adapter[DECODER_INPUT]
    joint_bias = state[JOINT_PREDICTION_BIAS] + adapter[JOINT_HIDDEN]
    return lstm_bias, joint_bias


def fold_encoder_module(state, adapter, module, scale):
    key = f"encoder.{module}.weight"
    delta = scale * (adapter[f"{module}.B"] @ adapter[f"{module}.A"])
    state[key] = state[key] + delta.view_as(state[key]).to(state[key].dtype)


def fold_clean_mode(state, adapter, cfg):
    """The state dict of the model transcribing in Clean Mode."""
    rank, alpha = clean_mode_spec(cfg)
    modules = validate_adapter(state, adapter, rank)
    folded = dict(state)
    folded[LSTM_INPUT_BIAS], folded[JOINT_PREDICTION_BIAS] = clean_decoder_biases(state, adapter)
    for module in modules:
        fold_encoder_module(folded, adapter, module, alpha / rank)
    return folded


def write_encoder_pairs(adapter, modules, scale, add_matrix):
    for module in modules:
        layer, site = encoder_site(module)
        stem = f"{GGUF_PREFIX}blk.{layer}.{site}"
        add_matrix(f"{stem}.down", adapter[f"{module}.A"])
        add_matrix(f"{stem}.up", scale * adapter[f"{module}.B"])


def write_clean_mode(writer, state, adapter, cfg, add_matrix, add_f32):
    """Add the adapter to a GGUF being written: two metadata keys and the `clean.*` tensors."""
    rank, alpha = clean_mode_spec(cfg)
    modules = validate_adapter(state, adapter, rank)
    validate_coverage(state, modules)
    writer.add_uint32(RANK_KEY, rank)
    writer.add_float32(ALPHA_KEY, alpha)
    write_encoder_pairs(adapter, modules, alpha / rank, add_matrix)
    lstm_bias, joint_bias = clean_decoder_biases(state, adapter)
    add_f32(GGUF_LSTM_INPUT_BIAS, lstm_bias)
    add_f32(GGUF_JOINT_PREDICTION_BIAS, joint_bias)
    return len(modules)
