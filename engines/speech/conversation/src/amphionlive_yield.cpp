#include "amphionlive_yield.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace qvac::conversation {
namespace {
constexpr int width = AmphionLiveYieldHead::encoder_width;
constexpr int thinker_width = 2048;
constexpr int heads = 8;
constexpr int head_width = width / heads;
constexpr int layers = 4;
constexpr int lookback = 9;
constexpr int span = lookback + 1;
constexpr int ff_width = 4 * width;
constexpr float norm_epsilon = 1e-5f;
constexpr int graph_nodes = 512;
constexpr int tensor_count = 68;
constexpr std::size_t maximum_tensor_bytes = ff_width * width * sizeof(float);
constexpr std::uint64_t maximum_file_bytes = 128ull * 1024 * 1024;

template<class T, auto Free>
struct Deleter {
    void operator()(T * value) const { Free(value); }
};
template<class T, auto Free>
using Owner = std::unique_ptr<T, Deleter<T, Free>>;

std::int64_t file_size(FILE * file) {
#if defined(_WIN32)
    if (_fseeki64(file, 0, SEEK_END) != 0) return -1;
    return _ftelli64(file);
#else
    if (fseeko(file, 0, SEEK_END) != 0) return -1;
    return ftello(file);
#endif
}

ggml_backend_t open_backend(const std::string & name, int threads) {
    auto * backend = name == "cpu" ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)
                                  : ggml_backend_init_by_name(name.c_str(), nullptr);
    if (!backend) throw std::runtime_error("Could not open AmphionLive backend: " + name);
    auto registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_n_threads"));
    if (set_threads) set_threads(backend, threads);
    return backend;
}

struct LayerState {
    ggml_tensor * old_keys = nullptr;
    ggml_tensor * old_values = nullptr;
    ggml_tensor * new_key = nullptr;
    ggml_tensor * new_value = nullptr;
    ggml_tensor * attention_bias = nullptr;
    std::array<float, width * lookback> keys{};
    std::array<float, width * lookback> values{};
    std::array<float, heads * span> relative_bias{};
};

void remember(ggml_tensor * tensor, std::array<float, width * lookback> & cache) {
    std::move(cache.begin() + width, cache.end(), cache.begin());
    ggml_backend_tensor_get(tensor, cache.data() + width * (lookback - 1), 0, width * sizeof(float));
}
} // namespace

struct AmphionLiveYieldHead::Impl {
    Owner<ggml_backend, ggml_backend_free> backend;
    Owner<ggml_context, ggml_free> weights;
    Owner<ggml_backend_buffer, ggml_backend_buffer_free> weight_buffer;
    Owner<ggml_context, ggml_free> context;
    Owner<ggml_gallocr, ggml_gallocr_free> allocator;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * audio = nullptr;
    ggml_tensor * result = nullptr;
    std::array<LayerState, layers> state;
    int history = 0;

    Impl(const std::string & path, const std::string & name, int threads)
        : backend(open_backend(name, threads)) {
        load(path);
        build();
    }

    void load(const std::string & path) {
        Owner<FILE, std::fclose> source(ggml_fopen(path.c_str(), "rb"));
        if (!source) throw std::runtime_error("Could not read AmphionLive GGUF: " + path);
        const auto length = file_size(source.get());
        if (length < 0) throw std::runtime_error("Could not measure AmphionLive GGUF: " + path);
        const auto size = static_cast<std::uint64_t>(length);
        if (size > maximum_file_bytes) throw std::runtime_error("AmphionLive yield GGUF exceeds its size limit");
        if (std::fseek(source.get(), 0, SEEK_SET) != 0) throw std::runtime_error("Could not rewind AmphionLive GGUF: " + path);

        ggml_context * tensor_context = nullptr;
        Owner<gguf_context, gguf_free> file(gguf_init_from_file_ptr(source.get(), {true, &tensor_context}));
        weights.reset(tensor_context);
        if (!file || !weights) throw std::runtime_error("Could not open AmphionLive GGUF: " + path);
        const auto arch = gguf_find_key(file.get(), "general.architecture");
        if (arch < 0 || gguf_get_kv_type(file.get(), arch) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(file.get(), arch)) != "amphionlive-yield" ||
            gguf_get_n_tensors(file.get()) != tensor_count) {
            throw std::runtime_error("Invalid AmphionLive 1.7B yield GGUF metadata");
        }
        const auto start = gguf_get_data_offset(file.get());
        for (int64_t i = 0; i < gguf_get_n_tensors(file.get()); ++i) {
            const auto offset = gguf_get_tensor_offset(file.get(), i);
            const auto bytes = gguf_get_tensor_size(file.get(), i);
            if (start > size || offset > size - start || bytes > size - start - offset ||
                !bytes || bytes > maximum_tensor_bytes) {
                throw std::runtime_error("Invalid AmphionLive tensor storage");
            }
        }
        weight_buffer.reset(ggml_backend_alloc_ctx_tensors(weights.get(), backend.get()));
        if (!weight_buffer) throw std::runtime_error("Could not allocate AmphionLive weights");
        for (int64_t i = 0; i < gguf_get_n_tensors(file.get()); ++i) {
            auto * tensor = ggml_get_tensor(weights.get(), gguf_get_tensor_name(file.get(), i));
            std::vector<char> bytes(ggml_nbytes(tensor));
            const auto offset = start + gguf_get_tensor_offset(file.get(), i);
            if (std::fseek(source.get(), static_cast<long>(offset), SEEK_SET) != 0 ||
                std::fread(bytes.data(), 1, bytes.size(), source.get()) != bytes.size()) {
                throw std::runtime_error("Truncated AmphionLive tensor");
            }
            ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
        }
    }

    ggml_tensor * weight(const std::string & name, int columns, int rows = 1, bool matrix = false) {
        auto * tensor = ggml_get_tensor(weights.get(), name.c_str());
        if (!tensor || tensor->ne[0] != columns || tensor->ne[1] != rows ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1 || tensor->type != (matrix ? GGML_TYPE_F16 : GGML_TYPE_F32)) {
            throw std::runtime_error("Invalid AmphionLive tensor: " + name);
        }
        return tensor;
    }

    ggml_tensor * linear(ggml_tensor * x, const std::string & name, int in, int out) {
        auto * product = ggml_mul_mat(context.get(), weight(name + ".weight", in, out, true), x);
        return ggml_add(context.get(), product, weight(name + ".bias", out));
    }

    ggml_tensor * norm(ggml_tensor * x, const std::string & name, int size) {
        auto * normalized = ggml_norm(context.get(), x, norm_epsilon);
        auto * scaled = ggml_mul(context.get(), normalized, weight(name + ".weight", size));
        return ggml_add(context.get(), scaled, weight(name + ".bias", size));
    }

    ggml_tensor * input(int columns, int rows = 1, int groups = 1) {
        auto * tensor = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, columns, rows, groups);
        ggml_set_input(tensor);
        return tensor;
    }

    ggml_tensor * split_heads(ggml_tensor * tensor, int frames) {
        auto * shaped = ggml_reshape_3d(context.get(), tensor, head_width, heads, frames);
        return ggml_cont(context.get(), ggml_permute(context.get(), shaped, 0, 2, 1, 3));
    }

    ggml_tensor * attend(ggml_tensor * query, LayerState & layer) {
        auto * ctx = context.get();
        auto * key_rows = ggml_concat(ctx, layer.old_keys, layer.new_key, 1);
        auto * value_rows = ggml_concat(ctx, layer.old_values, layer.new_value, 1);
        auto * keys = split_heads(key_rows, span);
        auto * values = ggml_cont(ctx, ggml_transpose(ctx, split_heads(value_rows, span)));
        auto * scores = ggml_mul_mat(ctx, keys, split_heads(query, 1));
        scores = ggml_scale(ctx, scores, 1.0f / std::sqrt(float(head_width)));
        auto * probs = ggml_soft_max(ctx, ggml_add(ctx, scores, layer.attention_bias));
        auto * output = ggml_mul_mat(ctx, values, probs);
        return ggml_reshape_1d(ctx, ggml_cont(ctx, output), width);
    }

    ggml_tensor * layer_graph(ggml_tensor * x, int index) {
        auto * ctx = context.get();
        auto & layer = state[index];
        const std::string name = "layers." + std::to_string(index);
        auto * qkv = linear(norm(x, name + ".norm1", width), name + ".qkv", width, 3 * width);
        layer.old_keys = input(width, lookback);
        layer.old_values = input(width, lookback);
        layer.attention_bias = input(span, 1, heads);
        layer.new_key = ggml_cont(ctx, ggml_view_1d(ctx, qkv, width, width * sizeof(float)));
        layer.new_value = ggml_cont(ctx, ggml_view_1d(ctx, qkv, width, 2 * width * sizeof(float)));
        ggml_set_output(layer.new_key);
        ggml_set_output(layer.new_value);
        ggml_backend_tensor_get(weight(name + ".relative_bias", span, heads),
                                layer.relative_bias.data(), 0, sizeof(layer.relative_bias));
        auto * query = ggml_view_1d(ctx, qkv, width, 0);
        auto * attended = attend(query, layer);
        x = ggml_add(ctx, x, linear(attended, name + ".out_proj", width, width));
        auto * expanded = linear(norm(x, name + ".norm2", width), name + ".linear1", width, ff_width);
        return ggml_add(ctx, x, linear(ggml_gelu_erf(ctx, expanded), name + ".linear2", ff_width, width));
    }

    void build() {
        const auto arena = ggml_tensor_overhead() * graph_nodes + ggml_graph_overhead_custom(graph_nodes, false);
        context.reset(ggml_init({arena, nullptr, true}));
        if (!context) throw std::runtime_error("Could not create AmphionLive graph context");
        auto * ctx = context.get();
        audio = input(width);
        auto * x = linear(norm(audio, "audio_proj.0", width), "audio_proj.1", width, width);
        for (int index = 0; index < layers; ++index) x = layer_graph(x, index);
        auto * hidden = linear(norm(weight("null_hidden", thinker_width), "thinker_proj.0", thinker_width),
                               "thinker_proj.1", thinker_width, width);
        auto * features = ggml_concat(ctx, hidden, x, 0);
        features = linear(norm(features, "readout.0", 2 * width), "readout.1", 2 * width, width);
        result = ggml_add(ctx, linear(ggml_gelu_erf(ctx, features), "readout.3", width, 1), weight("control_offset", 1));
        ggml_set_output(result);
        graph = ggml_new_graph_custom(ctx, graph_nodes, false);
        ggml_build_forward_expand(graph, result);
        allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        if (!allocator || !ggml_gallocr_alloc_graph(allocator.get(), graph)) {
            throw std::runtime_error("Could not allocate AmphionLive yield graph");
        }
    }

    void upload(LayerState & layer) {
        std::array<float, span * heads> bias;
        for (int head = 0; head < heads; ++head) {
            for (int key = 0; key < span; ++key) {
                const int distance = lookback - key;
                bias[head * span + key] = distance <= history ? layer.relative_bias[head * span + distance]
                    : -std::numeric_limits<float>::infinity();
            }
        }
        ggml_backend_tensor_set(layer.old_keys, layer.keys.data(), 0, sizeof(layer.keys));
        ggml_backend_tensor_set(layer.old_values, layer.values.data(), 0, sizeof(layer.values));
        ggml_backend_tensor_set(layer.attention_bias, bias.data(), 0, sizeof(bias));
    }

    float push(const float * frame) {
        ggml_backend_tensor_set(audio, frame, 0, width * sizeof(float));
        for (auto & layer : state) upload(layer);
        if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("AmphionLive yield graph failed");
        }
        for (auto & layer : state) {
            remember(layer.new_key, layer.keys);
            remember(layer.new_value, layer.values);
        }
        history = std::min(history + 1, lookback);
        float logit = 0.0f;
        ggml_backend_tensor_get(result, &logit, 0, sizeof(logit));
        if (!std::isfinite(logit)) throw std::runtime_error("Invalid AmphionLive yield logit");
        return logit;
    }
};

AmphionLiveYieldHead::AmphionLiveYieldHead(const std::string & path, const std::string & backend, int threads)
    : impl_(std::make_unique<Impl>(path, backend, threads)) {}
AmphionLiveYieldHead::~AmphionLiveYieldHead() = default;
float AmphionLiveYieldHead::push(const float * frame) { return impl_->push(frame); }
void AmphionLiveYieldHead::reset() { impl_->history = 0; }

} // namespace qvac::conversation
