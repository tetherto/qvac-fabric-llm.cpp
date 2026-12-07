"""Print the four C++ reference arrays for test-marian-graph.cpp.

Install torch==2.11.0 and transformers==5.20.2 in a Python environment, then
run python engines/translation/generate_marian_reference.py from the repo root.
The script uses CPU tensors and needs no model downloads.
"""

import sys

import torch
from transformers import MarianConfig, MarianMTModel


def make_reference(activation, scale):
    config = MarianConfig(
        vocab_size=7,
        decoder_vocab_size=9,
        d_model=6,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=3,
        encoder_ffn_dim=8,
        decoder_ffn_dim=10,
        max_position_embeddings=8,
        pad_token_id=6,
        eos_token_id=0,
        decoder_start_token_id=6,
        share_encoder_decoder_embeddings=False,
        tie_word_embeddings=False,
        activation_function=activation,
        scale_embedding=scale,
    )
    model = MarianMTModel(config).eval()
    model.set_attn_implementation("eager")
    weight_index = 0

    def fill(tensor, base=0):
        nonlocal weight_index
        weight_index += 1
        element = torch.arange(tensor.numel())
        values = ((weight_index * 13 + element * 7 + element // 3 * 11) % 53 - 26) / 32
        tensor.copy_((values + base).reshape(tensor.shape))

    def linear(module):
        fill(module.weight)
        fill(module.bias)

    def norm(module):
        fill(module.weight, 1)
        fill(module.bias)

    def attention(module, layer_norm):
        for projection in (module.q_proj, module.k_proj, module.v_proj, module.out_proj):
            linear(projection)
        norm(layer_norm)

    def ffn(layer):
        linear(layer.fc1)
        linear(layer.fc2)
        norm(layer.final_layer_norm)

    with torch.inference_mode():
        fill(model.model.encoder.embed_tokens.weight)
        for layer in model.model.encoder.layers:
            attention(layer.self_attn, layer.self_attn_layer_norm)
            ffn(layer)
        fill(model.model.decoder.embed_tokens.weight)
        for layer in model.model.decoder.layers:
            attention(layer.self_attn, layer.self_attn_layer_norm)
            attention(layer.encoder_attn, layer.encoder_attn_layer_norm)
            ffn(layer)
        fill(model.lm_head.weight)
        fill(model.final_logits_bias)

        source = torch.tensor([[2, 5, 0]])
        target = torch.tensor([[6, 3, 1, 4]])
        result = model(input_ids=source, decoder_input_ids=target, use_cache=False)
        return result.encoder_last_hidden_state[0], result.logits[0]


def write_array(kind, name, matrix):
    sys.stdout.write(f"constexpr {kind}_values transformers_{name}_{kind} = {{\n")
    for row in matrix:
        sys.stdout.write("    " + " ".join(f"{value.item():.9f}f," for value in row) + "\n")
    sys.stdout.write("};\n\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, activation, scale in (("scaled_silu", "swish", True), ("unscaled_relu", "relu", False)):
        encoder, decoder = make_reference(activation, scale)
        write_array("encoder", name, encoder)
        write_array("decoder", name, decoder)
