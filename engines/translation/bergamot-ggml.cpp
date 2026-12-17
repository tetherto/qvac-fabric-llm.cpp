#include "bergamot-ggml.h"

#include "bergamot-checkpoint.h"
#include "marian-graph.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

namespace fabric::marian {
namespace {

using backend_ptr = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using context_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using config_map = std::map<std::string_view, std::string_view, std::less<>>;

constexpr size_t graph_nodes = 4096;
constexpr size_t source_limit = 128;
constexpr size_t target_limit = 4096;
constexpr size_t beam_limit = 64;
constexpr float marian_norm_epsilon = 1e-6f;

std::string_view strip(std::string_view value) {
    const auto first = value.find_first_not_of(" \t\r");
    return first == std::string_view::npos ? std::string_view{} :
        value.substr(first, value.find_last_not_of(" \t\r") - first + 1);
}

config_map model_options(std::string_view text) {
    config_map result;
    while (!text.empty()) {
        const auto newline = text.find('\n');
        const auto line = text.substr(0, newline);
        text.remove_prefix(newline == std::string_view::npos ? text.size() : newline + 1);
        const auto delimiter = line.find(':');
        if (line.empty() || line[0] == ' ' || line[0] == '\t' || line[0] == '#' || delimiter == std::string_view::npos) {
            continue;
        }
        auto value = strip(line.substr(delimiter + 1));
        if (value.size() >= 2 && value.front() == value.back() && (value.front() == '"' || value.front() == '\'')) {
            value = value.substr(1, value.size() - 2);
        }
        if (!result.emplace(strip(line.substr(0, delimiter)), value).second) {
            throw std::runtime_error("duplicate Bergamot model option");
        }
    }
    return result;
}

void expect(const config_map & config, std::string_view key, std::string_view expected) {
    const auto it = config.find(key);
    if (it == config.end() || it->second != expected) {
        throw bergamot_unsupported("unsupported Bergamot model option: " + std::string(key));
    }
}

int64_t dimension(const config_map & config, std::string_view key, int64_t limit) {
    const auto it = config.find(key);
    if (it != config.end() && !it->second.empty()) {
        const auto value = it->second;
        int64_t parsed;
        const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
        if (result.ec == std::errc{} && result.ptr == value.data() + value.size() && parsed > 0 && parsed <= limit) {
            return parsed;
        }
    }
    throw std::runtime_error("invalid Bergamot model dimension: " + std::string(key));
}

struct evaluation {
    context_ptr ctx {
        ggml_init({ graph_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_nodes, false), nullptr, true }),
        ggml_free,
    };
    buffer_ptr buffer { nullptr, ggml_backend_buffer_free };
    ggml_cgraph * graph;

    evaluation() {
        if (!ctx) {
            throw std::runtime_error("cannot allocate Bergamot graph context");
        }
        graph = ggml_new_graph_custom(ctx.get(), graph_nodes, false);
    }

    void allocate(ggml_backend_t backend) {
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer) {
            throw std::runtime_error("cannot allocate Bergamot graph tensors");
        }
    }

    void add_output(ggml_tensor * output) {
        ggml_build_forward_expand(graph, output);
    }

    void run(ggml_backend_t backend) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Bergamot graph evaluation failed");
        }
    }
};

struct pending_weight {
    std::string name;
    ggml_tensor * tensor;
};

struct pending_projection {
    std::string weight_name;
    std::string bias_name;
    linear_weights weights;
    float shift_scale;
};

struct hypothesis {
    std::vector<int32_t> tokens;
    size_t previous_row = 0;
    float score = 0.0f;
};

struct candidate {
    size_t parent;
    int32_t token;
    float score;
};

std::vector<float> position_signal(int64_t width, size_t count, size_t start) {
    std::vector<float> signal(width * count);
    const int64_t half = width / 2;
    const float increment = std::log(10000.0f) / (half - 1);
    for (size_t position = 0; position < count; ++position) {
        for (int64_t channel = 0; channel < half; ++channel) {
            const float angle = (start + position) * std::exp(channel * -increment);
            signal[position * width + channel] = std::sin(angle);
            signal[position * width + channel + half] = std::cos(angle);
        }
    }
    return signal;
}

float activation_multiplier(bergamot_checkpoint & checkpoint, const std::string & weight_name) {
    // The released checkpoint packs the tied output's scalar as intgemm8.
    const float multiplier = checkpoint.read_scalar(weight_name + "_QuantMultA", weight_name == "Wemb");
    if (!std::isfinite(multiplier) || multiplier <= 0.0f || !std::isfinite(127.0f / multiplier)) {
        throw std::runtime_error("invalid Bergamot activation scale: " + weight_name);
    }
    return multiplier;
}

float checked_f32(double value, const std::string & name) {
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max()) {
        throw std::runtime_error("Bergamot projection value is out of float range: " + name);
    }
    return static_cast<float>(value);
}

}

struct bergamot_model::impl {
    explicit impl(const std::filesystem::path & path, int threads);

    std::vector<int32_t> translate(const std::vector<int32_t> & source, const bergamot_decode_options & options);

    backend_ptr backend { ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), ggml_backend_free };
    context_ptr weight_ctx { ggml_init({ graph_nodes * ggml_tensor_overhead(), nullptr, true }), ggml_free };
    buffer_ptr weight_buffer { nullptr, ggml_backend_buffer_free };
    stack_config config {};
    encoder_weights encoder {};
    ssru_decoder_weights decoder {};
    int64_t width = 0;
    int64_t vocab = 0;
};

bergamot_model::impl::impl(const std::filesystem::path & path, int threads) {
    if (!backend || !weight_ctx) {
        throw std::runtime_error("Bergamot requires a GGML CPU backend");
    }
    auto registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
    const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_n_threads"));
    if (set_threads) {
        set_threads(backend.get(), std::max(1, threads));
    }

    bergamot_checkpoint checkpoint(path);
    const std::string yaml = checkpoint.read_config();
    const auto options = model_options(yaml);
    for (const auto & [key, value] : {
             std::pair{"type", "transformer"},
             {"transformer-decoder-autoreg", "rnn"}, {"dec-cell", "ssru"},
             {"transformer-ffn-depth", "2"}, {"transformer-decoder-ffn-depth", "0"},
             {"transformer-preprocess", ""}, {"transformer-postprocess", "dan"},
             {"transformer-postprocess-emb", "d"}, {"transformer-postprocess-top", ""},
             {"transformer-train-position-embeddings", "false"},
             {"tied-embeddings-all", "true"}, {"transformer-tied-layers", "[]"},
             {"layer-normalization", "false"}, {"transformer-pool", "false"},
             {"transformer-no-affine", "false"}, {"transformer-no-projection", "false"},
             {"transformer-no-bias", "false"}, {"output-omit-bias", "false"},
             {"right-left", "false"}, {"lemma-dim-emb", "0"},
         }) {
        expect(options, key, value);
    }
    const auto activation_option = options.find("transformer-ffn-activation");
    if (activation_option == options.end() ||
            (activation_option->second != "relu" && activation_option->second != "swish")) {
        throw bergamot_unsupported("unsupported Bergamot feed-forward activation");
    }
    const auto enc_depth = dimension(options, "enc-depth", 32);
    const auto dec_depth = dimension(options, "dec-depth", 32);
    const auto ffn_width = dimension(options, "transformer-dim-ffn", 16384);
    const auto heads = dimension(options, "transformer-heads", 128);
    width = dimension(options, "dim-emb", 4096);
    if (width < 4 || width % 2 != 0 || width % heads != 0) {
        throw std::runtime_error("invalid Bergamot attention dimensions");
    }
    config = { heads, activation_option->second == "relu" ? activation::relu : activation::silu, true };

    const auto embedding_info = checkpoint.validate_tied_embedding(width);
    if (!embedding_info.quantized) {
        throw bergamot_unsupported("Bergamot F32 tied embeddings require legacy Marian");
    }
    vocab = embedding_info.vocab;
    auto * embeddings = ggml_new_tensor_2d(weight_ctx.get(), GGML_TYPE_F32, width, vocab);
    const float embedding_multiplier = checkpoint.read_weight_multiplier("Wemb");
    encoder.embedding = { embeddings, nullptr, 1.0f / embedding_multiplier };
    decoder.embedding = encoder.embedding;

    std::vector<pending_weight> pending;
    std::vector<pending_projection> projections;
    auto vector = [&](const std::string & name, int64_t length) {
        checkpoint.validate_tensor(name, { 1, length }, false);
        auto * tensor = ggml_new_tensor_1d(weight_ctx.get(), GGML_TYPE_F32, length);
        pending.push_back({ name, tensor });
        return tensor;
    };
    auto linear = [&](const std::string & weight, const std::string & bias, int64_t input_width, int64_t output_width,
                      bool tied_output = false) {
        checkpoint.validate_tensor(weight, tied_output ? std::vector<int64_t>{ output_width, input_width } :
                std::vector<int64_t>{ input_width, output_width }, true);
        if (!bias.empty()) {
            checkpoint.validate_tensor(bias, { 1, output_width }, false);
        }
        const float input_multiplier = activation_multiplier(checkpoint, weight);
        const float weight_multiplier = tied_output ? embedding_multiplier : checkpoint.read_weight_multiplier(weight);
        const float output_scale = checked_f32(1.0 / (double(input_multiplier) * weight_multiplier), weight);
        // Keep the float rounding of Marian's shifted-bias calculation.
        const float input_range = checked_f32(127.0 / input_multiplier, weight);
        const float weight_range = checked_f32(127.0 / weight_multiplier, weight);
        const float shifted_product = checked_f32(double(input_range) * weight_range, weight);
        const float shift_scale = checked_f32(-double(shifted_product) / 127.0, weight);
        if (output_scale == 0.0f || shift_scale == 0.0f) {
            throw std::runtime_error("Bergamot projection scale rounds to zero: " + weight);
        }
        const linear_weights result {
            tied_output ? embeddings : ggml_new_tensor_2d(weight_ctx.get(), GGML_TYPE_F32, input_width, output_width),
            ggml_new_tensor_1d(weight_ctx.get(), GGML_TYPE_F32, output_width),
            input_multiplier,
            output_scale,
        };
        projections.push_back({ weight, bias, result, shift_scale });
        return result;
    };
    auto norm = [&](const std::string & prefix) {
        return norm_weights { vector(prefix + "_ln_scale", width), vector(prefix + "_ln_bias", width), marian_norm_epsilon };
    };
    auto attention = [&](const std::string & prefix) {
        return attention_weights {
            linear(prefix + "_Wq", prefix + "_bq", width, width),
            linear(prefix + "_Wk", prefix + "_bk", width, width),
            linear(prefix + "_Wv", prefix + "_bv", width, width),
            linear(prefix + "_Wo", prefix + "_bo", width, width),
            norm(prefix + "_Wo"),
        };
    };
    auto ffn = [&](const std::string & prefix) {
        return ffn_weights {
            linear(prefix + "_W1", prefix + "_b1", width, ffn_width),
            linear(prefix + "_W2", prefix + "_b2", ffn_width, width),
            norm(prefix + "_ffn"),
        };
    };
    for (int64_t layer = 1; layer <= enc_depth; ++layer) {
        const auto prefix = "encoder_l" + std::to_string(layer);
        encoder.layers.push_back({ attention(prefix + "_self"), ffn(prefix + "_ffn") });
    }
    for (int64_t layer = 1; layer <= dec_depth; ++layer) {
        const auto prefix = "decoder_l" + std::to_string(layer);
        decoder.layers.push_back({
            { linear(prefix + "_rnn_W", "", width, width), linear(prefix + "_rnn_Wf", prefix + "_rnn_bf", width, width) },
            norm(prefix + "_rnn_ffn"), attention(prefix + "_context"), ffn(prefix + "_ffn"),
        });
    }
    decoder.lm_head = linear("Wemb", "decoder_ff_logit_out_b", width, vocab, true);

    const auto embedding = checkpoint.read_tensor("Wemb", false);
    weight_buffer.reset(ggml_backend_alloc_ctx_tensors(weight_ctx.get(), backend.get()));
    if (!weight_buffer) {
        throw std::runtime_error("cannot allocate Bergamot weights");
    }
    ggml_backend_buffer_set_usage(weight_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto & item : pending) {
        const auto weight = checkpoint.read_tensor(item.name);
        ggml_backend_tensor_set(item.tensor, weight.values.data(), 0, ggml_nbytes(item.tensor));
    }
    for (const auto & projection : projections) {
        const auto & linear = projection.weights;
        const auto stored = linear.weight == embeddings ? bergamot_checkpoint::tensor{} :
            checkpoint.read_tensor(projection.weight_name, false);
        const auto & weight = linear.weight == embeddings ? embedding.values : stored.values;
        const int64_t columns = linear.weight->ne[0];
        const int64_t rows = linear.weight->ne[1];
        auto bias = projection.bias_name.empty() ? std::vector<float>(rows) :
            checkpoint.read_tensor(projection.bias_name).values;
        // Marian cancels the unsigned activation offset in each projection's bias.
        for (int64_t row = 0; row < rows; ++row) {
            int32_t sum = 0;
            for (int64_t column = 0; column < columns; ++column) {
                sum += static_cast<int32_t>(weight[row * columns + column]);
            }
            const float correction = checked_f32(double(sum) * projection.shift_scale, projection.weight_name);
            bias[row] = checked_f32(double(bias[row]) + correction, projection.weight_name);
        }
        ggml_backend_tensor_set(linear.weight, weight.data(), 0, ggml_nbytes(linear.weight));
        ggml_backend_tensor_set(linear.bias, bias.data(), 0, ggml_nbytes(linear.bias));
    }
}

std::vector<int32_t> bergamot_model::impl::translate(
        const std::vector<int32_t> & source, const bergamot_decode_options & options) {
    const auto valid_token = [this](int32_t token) { return token >= 0 && token < vocab; };
    if (source.empty() || source.size() > source_limit || !std::all_of(source.begin(), source.end(), valid_token)) {
        throw std::invalid_argument("invalid Bergamot source segment");
    }
    const float limit = std::ceil(options.max_length_factor * float(source.size()));
    if (options.beam_size == 0 || options.beam_size > beam_limit || !std::isfinite(options.normalize) ||
            !(limit >= 1 && limit <= target_limit) || !valid_token(options.eos) ||
            (options.unk != -1 && (!valid_token(options.unk) || options.unk == options.eos))) {
        throw std::invalid_argument("invalid Bergamot decode options");
    }
    const size_t max_steps = static_cast<size_t>(limit);

    evaluation encode;
    auto * tokens = ggml_new_tensor_1d(encode.ctx.get(), GGML_TYPE_I32, source.size());
    auto * positions = ggml_new_tensor_2d(encode.ctx.get(), GGML_TYPE_F32, width, source.size());
    auto * encoded = build_encoder(encode.ctx.get(), config, encoder, tokens, positions);
    auto cross_attention = build_ssru_cross_attention(encode.ctx.get(), config, decoder, encoded);
    // Store projections in graph leaves so decoder steps do not traverse the encoder graph.
    for (auto & kv : cross_attention) {
        for (auto ** projection : { &kv.key, &kv.value }) {
            auto * cache = ggml_dup_tensor(encode.ctx.get(), *projection);
            encode.add_output(ggml_cpy(encode.ctx.get(), *projection, cache));
            *projection = cache;
        }
    }
    encode.allocate(backend.get());
    ggml_backend_tensor_set(tokens, source.data(), 0, ggml_nbytes(tokens));
    const auto source_positions = position_signal(width, source.size(), 0);
    ggml_backend_tensor_set(positions, source_positions.data(), 0, ggml_nbytes(positions));
    encode.run(backend.get());

    std::vector<hypothesis> beam(1);
    std::vector<std::vector<float>> prior_cells(decoder.layers.size(), std::vector<float>(width));
    std::vector<int32_t> best;
    float best_score = -std::numeric_limits<float>::infinity();
    size_t capacity = options.beam_size;
    for (size_t step = 0; step < max_steps && !beam.empty(); ++step) {
        const size_t count = beam.size();
        evaluation decode;
        auto * ctx = decode.ctx.get();
        auto * last_tokens = step == 0 ? nullptr : ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
        auto * position = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
        std::vector<ggml_tensor *> cells(decoder.layers.size());
        for (auto * & cell : cells) {
            cell = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, count);
        }
        const auto cell_inputs = cells;
        auto * logits = build_ssru_decoder_step(ctx, config, decoder, last_tokens, position, cross_attention, cells);
        decode.add_output(logits);
        decode.allocate(backend.get());

        const auto signal = position_signal(width, 1, step);
        ggml_backend_tensor_set(position, signal.data(), 0, ggml_nbytes(position));
        std::vector<int32_t> last;
        if (last_tokens) {
            for (const auto & hyp : beam) {
                last.push_back(hyp.tokens.back());
            }
            ggml_backend_tensor_set(last_tokens, last.data(), 0, ggml_nbytes(last_tokens));
        }
        for (size_t layer = 0; layer < cells.size(); ++layer) {
            const size_t row_size = width * sizeof(float);
            for (size_t row = 0; row < count; ++row) {
                const auto * src = prior_cells[layer].data() + beam[row].previous_row * width;
                ggml_backend_tensor_set(cell_inputs[layer], src, row * row_size, row_size);
            }
        }
        decode.run(backend.get());
        for (size_t layer = 0; layer < cells.size(); ++layer) {
            prior_cells[layer].resize(count * width);
            ggml_backend_tensor_get(cells[layer], prior_cells[layer].data(), 0, ggml_nbytes(cells[layer]));
        }

        std::vector<float> scores(vocab * count);
        ggml_backend_tensor_get(logits, scores.data(), 0, ggml_nbytes(logits));
        std::vector<candidate> candidates;
        candidates.reserve(scores.size());
        for (size_t row = 0; row < count; ++row) {
            for (int32_t token = 0; token < vocab; ++token) {
                const float score = beam[row].score + scores[row * vocab + token];
                if (token != options.unk && std::isfinite(score)) {
                    candidates.push_back({ row, token, score });
                }
            }
        }

        capacity = std::min(capacity, candidates.size());
        if (capacity == 0) {
            throw std::runtime_error("Bergamot produced no finite scores");
        }
        const auto cutoff = candidates.begin() + capacity;
        std::partial_sort(candidates.begin(), cutoff, candidates.end(), [](const auto & a, const auto & b) {
            if (a.score != b.score) {
                return a.score > b.score;
            }
            return std::tie(a.parent, a.token) < std::tie(b.parent, b.token);
        });

        const bool at_limit = step + 1 == max_steps;
        std::vector<hypothesis> next;
        for (auto it = candidates.begin(); it != cutoff; ++it) {
            auto result = beam[it->parent].tokens;
            result.push_back(it->token);
            if (it->token == options.eos || at_limit) {
                const float score = it->score / std::pow(float(step + 1), options.normalize);
                if (score > best_score) {
                    best_score = score;
                    best = std::move(result);
                }
            } else {
                next.push_back({ std::move(result), it->parent, it->score });
            }
        }
        beam = std::move(next);
        capacity = beam.size();
    }
    return best;
}

bergamot_model::bergamot_model(const std::filesystem::path & path, int threads)
    : model(std::make_unique<impl>(path, threads)) {}

bergamot_model::~bergamot_model() = default;

std::vector<int32_t> bergamot_model::translate(const std::vector<int32_t> & source, const bergamot_decode_options & options) {
    return model->translate(source, options);
}

}
