#include "bergamot-checkpoint.h"
#include "marian-graph.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace {

using namespace fabric::marian;

constexpr int64_t model_width = 6;
constexpr int64_t source_vocab = 7;
constexpr int64_t target_vocab = 9;
constexpr int64_t encoder_heads = 2;
constexpr int64_t decoder_heads = 3;
constexpr int64_t encoder_ffn_width = 8;
constexpr int64_t decoder_ffn_width = 10;
constexpr int64_t position_count = 8;
constexpr int layer_count = 2;
constexpr size_t graph_nodes = 512;
constexpr float tolerance = 2e-5f;

constexpr std::array<int32_t, 3> source_ids = {2, 5, 0};
constexpr int32_t pad_id = 6;
constexpr std::array<int32_t, 5> padded_source_ids = {source_ids[0], source_ids[1], source_ids[2], pad_id, pad_id};
constexpr std::array<int32_t, 4> target_ids = {6, 3, 1, 4};
constexpr std::array<int32_t, 4> changed_target_ids = {6, 3, 5, 2};
constexpr std::array<int32_t, 5> source_positions = {0, 1, 2, 3, 4};
constexpr std::array<int32_t, 4> target_positions = {0, 1, 2, 3};
constexpr size_t shared_prefix = 2;
constexpr float blocked_attention = -std::numeric_limits<float>::infinity();
constexpr std::array<float, padded_source_ids.size()> source_padding_mask = {
    0.0f, 0.0f, 0.0f, blocked_attention, blocked_attention,
};
constexpr std::array<float, target_ids.size() * target_ids.size()> causal_mask = {
    0.0f, blocked_attention, blocked_attention, blocked_attention,
    0.0f,             0.0f, blocked_attention, blocked_attention,
    0.0f,             0.0f,             0.0f, blocked_attention,
    0.0f,             0.0f,             0.0f,             0.0f,
};

using encoder_values = std::array<float, model_width * source_ids.size()>;
using decoder_values = std::array<float, target_vocab * target_ids.size()>;

// Regenerate these reference arrays with generate_marian_reference.py.
constexpr encoder_values transformers_scaled_silu_encoder = {
    -1.364840984f, 0.838568509f,  0.110684589f,  1.207789421f, -1.650845885f,  0.581433833f,
    -0.561248362f, -0.230988830f, 0.134638771f,  1.132968545f, -1.854351044f,  0.963437557f,
    -0.133579075f, 2.828633308f, -0.566045225f, -0.440352917f,  1.175972342f, -0.453539431f,
};

constexpr decoder_values transformers_scaled_silu_decoder = {
    0.810423613f,  0.300717175f, -0.801931620f, -2.756626129f, 1.882401943f,  0.498950362f,  0.332993865f, -0.769654870f,  0.505438089f,
    0.885488033f,  0.242088318f, -0.866742253f, -2.796856642f, 1.953861475f,  0.571571231f,  0.271921515f, -0.836909056f,  0.619951248f,
    1.525662541f, -0.154136837f, -1.264629841f, -2.676651716f, 2.357656479f,  1.198048711f, -0.138000906f, -1.248493910f,  0.901880026f,
    0.194908619f,  0.738072991f, -0.149984956f, -2.703573942f, 1.253783941f, -0.086249620f,  0.800664723f, -0.087393165f, -0.145018101f,
};

constexpr encoder_values transformers_unscaled_relu_encoder = {
    -1.212837934f, 3.228278637f, -0.573625743f, 0.668974698f, -0.419391930f, 0.472378492f,
    -0.833380222f, 3.152773142f, -0.582100570f, 0.683436573f, -0.529744625f, 0.343376696f,
    -0.560230315f, 3.180728197f, -0.696090460f, 0.321449786f, -0.137569383f, 0.569016635f,
};

constexpr decoder_values transformers_unscaled_relu_decoder = {
    0.706481218f, 0.132169098f, -1.166000962f, -2.191173077f, 1.793966055f, 0.377273768f, 0.146711528f, -1.151458502f, 0.967843771f,
    0.678283870f, 0.144454569f, -1.153526783f, -2.152921438f, 1.782758236f, 0.349569023f, 0.159489721f, -1.138491869f, 0.923876524f,
    0.675478458f, 0.187206417f, -1.108582139f, -2.175468683f, 1.702577114f, 0.348204702f, 0.203682601f, -1.092105746f, 0.871443868f,
    0.690084577f, 0.140119344f, -1.159276485f, -2.183325768f, 1.773701429f, 0.361096591f, 0.154881507f, -1.144514322f, 0.969019055f,
};

class weight_fixture {
public:
    explicit weight_fixture(ggml_context * ctx) : ctx(ctx) {}

    encoder_weights make_encoder() {
        encoder_weights model {{ make_weights(model_width, source_vocab), make_positions() }, {}};
        for (int i = 0; i < layer_count; ++i) {
            model.layers.push_back({ make_attention(), make_ffn(encoder_ffn_width) });
        }
        return model;
    }

    decoder_weights make_decoder() {
        decoder_weights model {{ make_weights(model_width, target_vocab), make_positions() }, {}, {}};
        for (int i = 0; i < layer_count; ++i) {
            model.layers.push_back({ make_attention(), make_attention(), make_ffn(decoder_ffn_width) });
        }
        model.lm_head = make_linear(model_width, target_vocab);
        return model;
    }

    void upload() const {
        for (const auto & [tensor, data] : tensors) {
            ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
        }
    }

private:
    ggml_tensor * make_weights(int64_t width, int64_t rows, float base = 0.0f) {
        ggml_tensor * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
        std::vector<float> data(ggml_nelements(tensor));
        ++weight_index;
        for (size_t i = 0; i < data.size(); ++i) {
            const int value = static_cast<int>((weight_index * 13 + i * 7 + i / 3 * 11) % 53) - 26;
            data[i] = base + value / 32.0f;
        }
        tensors.emplace_back(tensor, std::move(data));
        return tensor;
    }

    ggml_tensor * make_positions() {
        ggml_tensor * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, model_width, position_count);
        std::vector<float> data(ggml_nelements(tensor));
        for (int64_t i = 0; i < position_count; ++i) {
            fill_position(data.data() + i * model_width, i);
        }
        tensors.emplace_back(tensor, std::move(data));
        return tensor;
    }

    static void fill_position(float * row, int64_t position) {
        constexpr int64_t half_width = model_width / 2;
        constexpr double frequency_base = 10000.0;
        for (int64_t i = 0; i < half_width; ++i) {
            const double angle = position / std::pow(frequency_base, static_cast<double>(i) / half_width);
            row[i] = std::sin(angle);
            row[i + half_width] = std::cos(angle);
        }
    }

    linear_weights make_linear(int64_t input_width, int64_t output_width) {
        return { make_weights(input_width, output_width), make_weights(output_width, 1) };
    }

    norm_weights make_norm() {
        return { make_weights(model_width, 1, 1.0f), make_weights(model_width, 1) };
    }

    attention_weights make_attention() {
        return {
            make_linear(model_width, model_width),
            make_linear(model_width, model_width),
            make_linear(model_width, model_width),
            make_linear(model_width, model_width),
            make_norm(),
        };
    }

    ffn_weights make_ffn(int64_t hidden_width) {
        return { make_linear(model_width, hidden_width), make_linear(hidden_width, model_width), make_norm() };
    }

    ggml_context * ctx;
    size_t weight_index = 0;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> tensors;
};

bool matches(const char * name, const float * values, const float * expected, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!(std::abs(values[i] - expected[i]) <= tolerance)) {
            std::fprintf(stderr, "%s[%zu]: expected %.8f, got %.8f\n", name, i, expected[i], values[i]);
            return false;
        }
    }
    return true;
}

bool has_output_shape(const char * name, const ggml_tensor * tensor, int64_t width, int64_t token_count) {
    if (tensor->type != GGML_TYPE_F32 || !ggml_is_matrix(tensor) ||
            tensor->ne[0] != width || tensor->ne[1] != token_count || !ggml_is_contiguous(tensor)) {
        std::fprintf(stderr, "%s has an unexpected output type or shape\n", name);
        return false;
    }
    return true;
}

bool verify_causal_prefix(ggml_backend_t backend, ggml_cgraph * graph,
        ggml_tensor * target, ggml_tensor * logits, const decoder_values & original) {
    ggml_backend_tensor_set(target, changed_target_ids.data(), 0, ggml_nbytes(target));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }

    decoder_values changed;
    ggml_backend_tensor_get(logits, changed.data(), 0, ggml_nbytes(logits));
    constexpr size_t changed_offset = shared_prefix * target_vocab;
    if (!(std::abs(changed[changed_offset] - original[changed_offset]) > tolerance)) {
        std::fprintf(stderr, "Changing the decoder token did not change its logits\n");
        return false;
    }
    return matches("causal prefix", changed.data(), original.data(), changed_offset);
}

bool run_case(ggml_backend_t backend, activation fn, bool scale,
        const encoder_values & expected_encoder, const decoder_values & expected_decoder, bool pad_source = false) {
    const size_t metadata_size = graph_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_nodes, false);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({ metadata_size, nullptr, true }), ggml_free);
    weight_fixture fixture(ctx.get());
    const auto encoder = fixture.make_encoder();
    const auto decoder = fixture.make_decoder();
    const size_t source_count = pad_source ? padded_source_ids.size() : source_ids.size();
    auto * source = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, source_count);
    auto * source_pos = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, source_count);
    auto * source_mask = pad_source ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, source_count) : nullptr;
    auto * target = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, target_ids.size());
    auto * target_pos = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, target_positions.size());
    auto * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, target_ids.size(), target_ids.size());

    auto * encoded = build_encoder(ctx.get(), { encoder_heads, fn, scale }, encoder, source, source_pos, source_mask);
    auto * logits = build_decoder(ctx.get(), { decoder_heads, fn, scale }, decoder, target, target_pos, mask, encoded, source_mask);
    if (!has_output_shape("encoder", encoded, model_width, source_count) ||
            !has_output_shape("decoder", logits, target_vocab, target_ids.size())) {
        return false;
    }

    auto * graph = ggml_new_graph_custom(ctx.get(), graph_nodes, false);
    ggml_build_forward_expand(graph, logits);

    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    if (!buffer) {
        std::fprintf(stderr, "Could not allocate Marian test tensors\n");
        return false;
    }
    fixture.upload();
    const int32_t * input_ids = pad_source ? padded_source_ids.data() : source_ids.data();
    ggml_backend_tensor_set(source, input_ids, 0, ggml_nbytes(source));
    ggml_backend_tensor_set(source_pos, source_positions.data(), 0, ggml_nbytes(source_pos));
    if (source_mask) {
        ggml_backend_tensor_set(source_mask, source_padding_mask.data(), 0, ggml_nbytes(source_mask));
    }
    ggml_backend_tensor_set(target, target_ids.data(), 0, ggml_nbytes(target));
    ggml_backend_tensor_set(target_pos, target_positions.data(), 0, ggml_nbytes(target_pos));
    ggml_backend_tensor_set(mask, causal_mask.data(), 0, ggml_nbytes(mask));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "Could not compute Marian test graph\n");
        return false;
    }

    encoder_values actual_encoder;
    decoder_values actual_decoder;
    ggml_backend_tensor_get(encoded, actual_encoder.data(), 0, actual_encoder.size() * sizeof(float));
    ggml_backend_tensor_get(logits, actual_decoder.data(), 0, ggml_nbytes(logits));
    return matches("encoder", actual_encoder.data(), expected_encoder.data(), actual_encoder.size()) &&
           matches("decoder", actual_decoder.data(), expected_decoder.data(), actual_decoder.size()) &&
           verify_causal_prefix(backend, graph, target, logits, actual_decoder);
}

bool run_bergamot_case(ggml_backend_t backend, const char * path) {
    constexpr int width = 384;
    constexpr int vocab = 32000;
    bergamot_checkpoint checkpoint(path);
    const auto config = checkpoint.read_config();
    if (config.find("transformer-decoder-autoreg: rnn\n") == std::string::npos ||
            config.find("dec-cell: ssru\n") == std::string::npos) {
        std::fprintf(stderr, "Expected the released English-to-Italian Bergamot SSRU checkpoint\n");
        return false;
    }

    {
        const auto embedding = checkpoint.read_tensor("Wemb");
        constexpr float first_embedding = 0.0127634074f;
        constexpr float last_embedding = 0.0701987408f;
        if (embedding.shape != std::vector<int64_t> { vocab, width } ||
                !matches("first embedding value", embedding.values.data(), &first_embedding, 1) ||
                !matches("last embedding value", &embedding.values.back(), &last_embedding, 1)) {
            std::fprintf(stderr, "Unexpected Bergamot embedding data\n");
            return false;
        }
    }
    const auto projection = checkpoint.read_tensor("decoder_l1_rnn_W");
    const auto gate = checkpoint.read_tensor("decoder_l1_rnn_Wf");
    const auto bias = checkpoint.read_tensor("decoder_l1_rnn_bf");
    const std::vector<int64_t> matrix_shape { width, width };
    if (projection.shape != matrix_shape || gate.shape != matrix_shape ||
            bias.shape != std::vector<int64_t> { 1, width }) {
        std::fprintf(stderr, "Unexpected Bergamot SSRU weight shapes\n");
        return false;
    }

    const size_t metadata_size = graph_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_nodes, false);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({ metadata_size, nullptr, true }), ggml_free);
    const ssru_weights weights {
        { ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, width), nullptr },
        { ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, width),
          ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width) },
    };
    auto * initial_cell = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    auto * input_first = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    auto * input_second = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    const auto first = build_ssru_step(ctx.get(), weights, input_first, initial_cell);
    const auto second = build_ssru_step(ctx.get(), weights, input_second, first.cell);
    auto * graph = ggml_new_graph_custom(ctx.get(), graph_nodes, false);
    ggml_build_forward_expand(graph, first.output);
    ggml_build_forward_expand(graph, second.output);

    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    if (!buffer) {
        std::fprintf(stderr, "Could not allocate Bergamot test tensors\n");
        return false;
    }
    std::array<float, width> initial, first_values, second_values;
    for (int i = 0; i < width; ++i) {
        initial[i] = (i % 13 - 6) / 8.0f;
        first_values[i] = (i % 23 - 11) / 16.0f;
        second_values[i] = ((3 * i + 7) % 31 - 15) / 32.0f;
    }
    ggml_backend_tensor_set(weights.projection.weight, projection.values.data(), 0, ggml_nbytes(weights.projection.weight));
    ggml_backend_tensor_set(weights.forget.weight, gate.values.data(), 0, ggml_nbytes(weights.forget.weight));
    ggml_backend_tensor_set(weights.forget.bias, bias.values.data(), 0, ggml_nbytes(weights.forget.bias));
    ggml_backend_tensor_set(initial_cell, initial.data(), 0, sizeof(initial));
    ggml_backend_tensor_set(input_first, first_values.data(), 0, sizeof(first_values));
    ggml_backend_tensor_set(input_second, second_values.data(), 0, sizeof(second_values));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "Could not compute the Bergamot SSRU test graph\n");
        return false;
    }

    // Computed with scalar Marian SSRU equations and the checkpoint's raw intgemm weights.
    constexpr std::array<int, 6> channels = { 0, 34, 68, 153, 306, 383 };
    constexpr std::array<float, channels.size()> first_expected =
        { -0.939936651f, 0.159823071f, -0.196841344f, 0.364193843f, -0.295252919f, -0.662537611f };
    constexpr std::array<float, channels.size()> second_expected =
        { -0.084346833f, -0.095757704f, 0.080640954f, 0.090969175f, 0.011531652f, -0.329543199f };
    bool ok = true;
    for (size_t i = 0; i < channels.size(); ++i) {
        std::array<float, 4> actual;
        const size_t offset = channels[i] * sizeof(float);
        ggml_backend_tensor_get(first.cell, &actual[0], offset, sizeof(float));
        ggml_backend_tensor_get(first.output, &actual[1], offset, sizeof(float));
        ggml_backend_tensor_get(second.cell, &actual[2], offset, sizeof(float));
        ggml_backend_tensor_get(second.output, &actual[3], offset, sizeof(float));
        const std::array<float, 4> expected = {
            first_expected[i], std::max(first_expected[i], 0.0f),
            second_expected[i], std::max(second_expected[i], 0.0f),
        };
        ok = matches("Bergamot SSRU state and output", actual.data(), expected.data(), expected.size()) && ok;
    }
    return ok;
}

}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
            ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), ggml_backend_free);
    if (!backend) {
        std::fprintf(stderr, "No GGML CPU backend available\n");
        return 1;
    }

    if (argc == 2) {
        try {
            return run_bergamot_case(backend.get(), argv[1]) ? 0 : 1;
        } catch (const std::exception & error) {
            std::fprintf(stderr, "Cannot test the Bergamot checkpoint: %s\n", error.what());
            return 1;
        }
    }

    const bool silu = run_case(backend.get(), activation::silu, true, transformers_scaled_silu_encoder,
            transformers_scaled_silu_decoder);
    const bool relu = run_case(backend.get(), activation::relu, false, transformers_unscaled_relu_encoder,
            transformers_unscaled_relu_decoder);
    const bool padded = run_case(backend.get(), activation::silu, true, transformers_scaled_silu_encoder,
            transformers_scaled_silu_decoder, true);
    return silu && relu && padded ? 0 : 1;
}
