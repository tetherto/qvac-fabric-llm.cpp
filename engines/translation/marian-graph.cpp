#include "marian-graph.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>

namespace fabric::marian {
namespace {

void quantize_shifted(ggml_tensor * dst, const ggml_tensor * src, int task, int tasks, void *) {
    const auto * input = static_cast<const float *>(src->data);
    auto * output = static_cast<float *>(dst->data);
    const int64_t elements = ggml_nelements(src);
    const int64_t chunk = (elements + tasks - 1) / tasks;
    for (int64_t i = task * chunk; i < std::min(int64_t(task + 1) * chunk, elements); ++i) {
        output[i] = std::clamp(std::nearbyint(input[i]), -127.0f, 127.0f) + 127.0f;
    }
}

ggml_tensor * build_linear(ggml_context * ctx, const linear_weights & weights, ggml_tensor * input) {
    if (weights.input_multiplier > 0.0f) {
        input = ggml_scale(ctx, input, weights.input_multiplier);
        input = ggml_map_custom1_inplace(ctx, input, quantize_shifted, GGML_N_TASKS_MAX, nullptr);
    }
    ggml_tensor * output = ggml_mul_mat(ctx, weights.weight, input);
    if (weights.input_multiplier > 0.0f) {
        output = ggml_scale(ctx, output, weights.output_scale);
    }
    return weights.bias ? ggml_add(ctx, output, weights.bias) : output;
}

ggml_tensor * build_residual_norm(
        ggml_context * ctx, const norm_weights & weights, ggml_tensor * residual, ggml_tensor * update) {
    ggml_tensor * normalized = ggml_norm(ctx, ggml_add(ctx, residual, update), weights.epsilon);
    return ggml_add(ctx, ggml_mul(ctx, normalized, weights.gain), weights.bias);
}

ggml_tensor * build_embedding(
        ggml_context * ctx, const embedding_weights & weights,
        ggml_tensor * tokens, ggml_tensor * positions, bool scale) {
    ggml_tensor * position_embedding = weights.positions ? ggml_get_rows(ctx, weights.positions, positions) : positions;
    if (!tokens) {
        return position_embedding;
    }
    ggml_tensor * token_embedding = ggml_get_rows(ctx, weights.tokens, tokens);
    if (weights.value_scale != 1.0f) {
        token_embedding = ggml_scale(ctx, token_embedding, weights.value_scale);
    }
    if (scale) {
        token_embedding = ggml_scale(ctx, token_embedding, std::sqrt(static_cast<float>(token_embedding->ne[0])));
    }

    return ggml_add(ctx, token_embedding, position_embedding);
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

attention_kv project_attention_kv(
        ggml_context * ctx, const attention_weights & weights, ggml_tensor * context, int64_t head_count) {
    ggml_tensor * key   = build_linear(ctx, weights.key, context);
    ggml_tensor * value = split_heads(ctx, build_linear(ctx, weights.value, context), head_count);
    return { key, ggml_cont(ctx, ggml_permute(ctx, value, 1, 2, 0, 3)) };
}

ggml_tensor * attend(
        ggml_context * ctx, const attention_weights & weights, ggml_tensor * input, const attention_kv & kv,
        int64_t head_count, ggml_tensor * mask) {
    ggml_tensor * query = split_heads(ctx, build_linear(ctx, weights.query, input), head_count);
    ggml_tensor * key = split_heads(ctx, kv.key, head_count);

    query = ggml_permute(ctx, query, 0, 2, 1, 3);
    key   = ggml_permute(ctx, key,   0, 2, 1, 3);

    ggml_tensor * scores = ggml_mul_mat(ctx, key, query);
    const float scale = 1.0f / std::sqrt(static_cast<float>(query->ne[0]));
    ggml_tensor * probabilities = ggml_soft_max_ext(ctx, scores, mask, scale, 0.0f);

    ggml_tensor * attended = ggml_mul_mat(ctx, kv.value, probabilities);
    attended = ggml_cont_2d(ctx, ggml_permute(ctx, attended, 0, 2, 1, 3), input->ne[0], input->ne[1]);
    return build_residual_norm(ctx, weights.norm, input, build_linear(ctx, weights.output, attended));
}

ggml_tensor * build_attention(
        ggml_context * ctx, const attention_weights & weights, ggml_tensor * input, ggml_tensor * context,
        int64_t head_count, ggml_tensor * mask) {
    return attend(ctx, weights, input, project_attention_kv(ctx, weights, context, head_count), head_count, mask);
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

ssru_state build_ssru_step(
        ggml_context * ctx, const ssru_weights & weights, ggml_tensor * input, ggml_tensor * previous_cell) {
    ggml_tensor * projection = build_linear(ctx, weights.projection, input);
    ggml_tensor * forget = ggml_sigmoid(ctx, build_linear(ctx, weights.forget, input));
    ggml_tensor * cell = ggml_add(ctx, ggml_mul(ctx, forget, previous_cell),
            ggml_mul(ctx, ggml_scale_bias(ctx, forget, -1.0f, 1.0f), projection));
    return { cell, ggml_relu(ctx, cell) };
}

std::vector<attention_kv> build_ssru_cross_attention(
        ggml_context * ctx, const stack_config & config, const ssru_decoder_weights & weights, ggml_tensor * encoder_output) {
    std::vector<attention_kv> result;
    result.reserve(weights.layers.size());
    for (const auto & layer : weights.layers) {
        result.push_back(project_attention_kv(ctx, layer.cross_attn, encoder_output, config.head_count));
    }
    return result;
}

ggml_tensor * build_ssru_decoder_step(
        ggml_context * ctx, const stack_config & config, const ssru_decoder_weights & weights,
        ggml_tensor * tokens, ggml_tensor * positions, const std::vector<attention_kv> & cross_attention,
        std::vector<ggml_tensor *> & cells) {
    ggml_tensor * hidden = build_embedding(ctx, weights.embedding, tokens, positions, config.scale_embeddings);
    for (size_t i = 0; i < weights.layers.size(); ++i) {
        const auto & layer = weights.layers[i];
        const auto state = build_ssru_step(ctx, layer.recurrent, hidden, cells[i]);
        cells[i] = state.cell;
        hidden = build_residual_norm(ctx, layer.recurrent_norm, hidden, state.output);
        hidden = attend(ctx, layer.cross_attn, hidden, cross_attention[i], config.head_count, nullptr);
        hidden = build_ffn(ctx, layer.ffn, hidden, config.ffn_activation);
    }
    return build_linear(ctx, weights.lm_head, hidden);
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
