#include "marian-graph.h"

#include "ggml.h"

#include <cmath>

namespace fabric::marian {
namespace {

constexpr float norm_epsilon = 1e-5f;

ggml_tensor * build_linear(ggml_context * ctx, const linear_weights & weights, ggml_tensor * input) {
    return ggml_add(ctx, ggml_mul_mat(ctx, weights.weight, input), weights.bias);
}

ggml_tensor * build_residual_norm(
        ggml_context * ctx, const norm_weights & weights, ggml_tensor * residual, ggml_tensor * update) {
    ggml_tensor * normalized = ggml_norm(ctx, ggml_add(ctx, residual, update), norm_epsilon);
    return ggml_add(ctx, ggml_mul(ctx, normalized, weights.gain), weights.bias);
}

ggml_tensor * build_embedding(
        ggml_context * ctx, const embedding_weights & weights,
        ggml_tensor * tokens, ggml_tensor * positions, bool scale) {
    ggml_tensor * token_embedding = ggml_get_rows(ctx, weights.tokens, tokens);
    if (scale) {
        token_embedding = ggml_scale(ctx, token_embedding, std::sqrt(static_cast<float>(token_embedding->ne[0])));
    }

    return ggml_add(ctx, token_embedding, ggml_get_rows(ctx, weights.positions, positions));
}

ggml_tensor * split_heads(ggml_context * ctx, ggml_tensor * projection, int64_t head_count) {
    GGML_ASSERT(head_count > 0 && projection->ne[0] % head_count == 0);
    return ggml_reshape_3d(ctx, projection, projection->ne[0] / head_count, head_count, projection->ne[1]);
}

ggml_tensor * expand_source_mask(ggml_context * ctx, ggml_tensor * mask, int64_t key_count, int64_t query_count) {
    if (mask == nullptr) {
        return nullptr;
    }

    GGML_ASSERT(ggml_is_vector(mask) && ggml_is_contiguous(mask) && mask->ne[0] == key_count);
    GGML_ASSERT(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32);
    return ggml_repeat_4d(ctx, mask, key_count, query_count, 1, 1);
}

ggml_tensor * build_attention(
        ggml_context * ctx, const attention_weights & weights, ggml_tensor * input, ggml_tensor * context,
        int64_t head_count, ggml_tensor * mask) {
    ggml_tensor * query = split_heads(ctx, build_linear(ctx, weights.query, input), head_count);
    ggml_tensor * key   = split_heads(ctx, build_linear(ctx, weights.key, context), head_count);
    ggml_tensor * value = split_heads(ctx, build_linear(ctx, weights.value, context), head_count);

    query = ggml_permute(ctx, query, 0, 2, 1, 3);
    key   = ggml_permute(ctx, key,   0, 2, 1, 3);
    value = ggml_cont(ctx, ggml_permute(ctx, value, 1, 2, 0, 3));

    ggml_tensor * scores = ggml_mul_mat(ctx, key, query);
    const float scale = 1.0f / std::sqrt(static_cast<float>(query->ne[0]));
    ggml_tensor * probabilities = ggml_soft_max_ext(ctx, scores, mask, scale, 0.0f);

    ggml_tensor * attended = ggml_mul_mat(ctx, value, probabilities);
    attended = ggml_cont_2d(ctx, ggml_permute(ctx, attended, 0, 2, 1, 3), input->ne[0], input->ne[1]);
    return build_residual_norm(ctx, weights.norm, input, build_linear(ctx, weights.output, attended));
}

ggml_tensor * build_ffn(ggml_context * ctx, const ffn_weights & weights, ggml_tensor * input, activation fn) {
    ggml_tensor * hidden = build_linear(ctx, weights.up, input);
    switch (fn) {
        case activation::relu: hidden = ggml_relu(ctx, hidden); break;
        case activation::silu: hidden = ggml_silu(ctx, hidden); break;
    }
    return build_residual_norm(ctx, weights.norm, input, build_linear(ctx, weights.down, hidden));
}

}

ggml_tensor * build_encoder(
        ggml_context * ctx, const stack_config & config, const encoder_weights & weights,
        ggml_tensor * tokens, ggml_tensor * positions, ggml_tensor * source_mask) {
    ggml_tensor * mask = expand_source_mask(ctx, source_mask, tokens->ne[0], tokens->ne[0]);
    ggml_tensor * hidden = build_embedding(ctx, weights.embedding, tokens, positions, config.scale_embeddings);
    for (const encoder_layer & layer : weights.layers) {
        hidden = build_attention(ctx, layer.self_attn, hidden, hidden, config.head_count, mask);
        hidden = build_ffn(ctx, layer.ffn, hidden, config.ffn_activation);
    }
    return hidden;
}

ggml_tensor * build_decoder(
        ggml_context * ctx, const stack_config & config, const decoder_weights & weights,
        ggml_tensor * tokens, ggml_tensor * positions, ggml_tensor * causal_mask, ggml_tensor * encoder_output,
        ggml_tensor * source_mask) {
    GGML_ASSERT(causal_mask);
    ggml_tensor * cross_mask = expand_source_mask(ctx, source_mask, encoder_output->ne[1], tokens->ne[0]);
    ggml_tensor * hidden = build_embedding(ctx, weights.embedding, tokens, positions, config.scale_embeddings);
    for (const decoder_layer & layer : weights.layers) {
        hidden = build_attention(ctx, layer.self_attn, hidden, hidden, config.head_count, causal_mask);
        hidden = build_attention(ctx, layer.cross_attn, hidden, encoder_output, config.head_count, cross_mask);
        hidden = build_ffn(ctx, layer.ffn, hidden, config.ffn_activation);
    }
    return build_linear(ctx, weights.lm_head, hidden);
}

}
