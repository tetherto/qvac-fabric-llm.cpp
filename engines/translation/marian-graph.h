#pragma once

#include <cstdint>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace fabric::marian {

enum class activation {
    relu,
    silu,
};

struct stack_config {
    int64_t head_count;
    activation ffn_activation;
    bool scale_embeddings;
};

struct linear_weights {
    ggml_tensor * weight;
    ggml_tensor * bias;
};

struct norm_weights {
    ggml_tensor * gain;
    ggml_tensor * bias;
};

struct attention_weights {
    linear_weights query;
    linear_weights key;
    linear_weights value;
    linear_weights output;
    norm_weights norm;
};

struct ffn_weights {
    linear_weights up;
    linear_weights down;
    norm_weights norm;
};

struct encoder_layer {
    attention_weights self_attn;
    ffn_weights ffn;
};

struct decoder_layer {
    attention_weights self_attn;
    attention_weights cross_attn;
    ffn_weights ffn;
};

struct embedding_weights {
    ggml_tensor * tokens;
    ggml_tensor * positions;
};

struct encoder_weights {
    embedding_weights embedding;
    std::vector<encoder_layer> layers;
};

struct decoder_weights {
    embedding_weights embedding;
    std::vector<decoder_layer> layers;
    linear_weights lm_head;
};

ggml_tensor * build_encoder(
        ggml_context * ctx, const stack_config & config, const encoder_weights & weights,
        ggml_tensor * tokens, ggml_tensor * positions);

ggml_tensor * build_decoder(
        ggml_context * ctx, const stack_config & config, const decoder_weights & weights,
        ggml_tensor * tokens, ggml_tensor * positions, ggml_tensor * causal_mask, ggml_tensor * encoder_output);

}
