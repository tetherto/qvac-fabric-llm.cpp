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

// The optional source mask is a contiguous F16 or F32 vector with one entry per source token.
// In both builders, 0 allows a source key and -infinity blocks it. At least one key must be allowed.
ggml_tensor * build_encoder(
        ggml_context * ctx, const stack_config & config, const encoder_weights & weights,
        ggml_tensor * tokens, ggml_tensor * positions, ggml_tensor * source_mask = nullptr);

// The causal mask is contiguous F16 or F32, with one row per query and keys across each row.
// Use 0 for allowed keys and -infinity for blocked keys. Each row needs an allowed key.
// Pass the same optional source mask used by the encoder to mask cross-attention.
ggml_tensor * build_decoder(
        ggml_context * ctx, const stack_config & config, const decoder_weights & weights,
        ggml_tensor * tokens, ggml_tensor * positions, ggml_tensor * causal_mask, ggml_tensor * encoder_output,
        ggml_tensor * source_mask = nullptr);

}
