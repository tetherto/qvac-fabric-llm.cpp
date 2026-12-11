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
    float input_multiplier = 0.0f;
    float output_scale = 1.0f;
};

struct norm_weights {
    ggml_tensor * gain;
    ggml_tensor * bias;
    float epsilon = 1e-5f;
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
    float value_scale = 1.0f;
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

struct ssru_weights {
    linear_weights projection;
    linear_weights forget;
};

struct ssru_state {
    ggml_tensor * cell;
    ggml_tensor * output;
};

ssru_state build_ssru_step(
        ggml_context * ctx, const ssru_weights & weights, ggml_tensor * input, ggml_tensor * previous_cell);

struct ssru_decoder_layer {
    ssru_weights recurrent;
    norm_weights recurrent_norm;
    attention_weights cross_attn;
    ffn_weights ffn;
};

struct ssru_decoder_weights {
    embedding_weights embedding;
    std::vector<ssru_decoder_layer> layers;
    linear_weights lm_head;
};

struct attention_kv {
    ggml_tensor * key;
    ggml_tensor * value;
};

std::vector<attention_kv> build_ssru_cross_attention(
        ggml_context * ctx, const stack_config & config, const ssru_decoder_weights & weights, ggml_tensor * encoder_output);

// Each cell has one column per hypothesis. Null tokens select the zero start embedding.
ggml_tensor * build_ssru_decoder_step(
        ggml_context * ctx, const stack_config & config, const ssru_decoder_weights & weights,
        ggml_tensor * tokens, ggml_tensor * positions, const std::vector<attention_kv> & cross_attention,
        std::vector<ggml_tensor *> & cells);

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
