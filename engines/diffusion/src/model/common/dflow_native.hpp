#ifndef __SD_MODEL_COMMON_DFLOW_NATIVE_HPP__
#define __SD_MODEL_COMMON_DFLOW_NATIVE_HPP__

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/ggml_extend.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "model.h"
#include "model_io/gguf_io.h"
#include "model_io/safetensors_io.h"

namespace DFlowNative {
    inline void require(bool value, const char* message) {
        if (!value)
            throw std::runtime_error(std::string("DFlow: ") + message);
    }
    inline void require(bool value, const std::string& message) {
        if (!value)
            throw std::runtime_error("DFlow: " + message);
    }
    struct Weights {
        ggml_backend_t backend;
        ggml_context* context        = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        std::map<std::string, ggml_tensor*> tensors;
        String2TensorStorage storage;
        struct File {
            std::string path, prefix, select;
        };
        explicit Weights(ggml_backend_t backend)
            : backend(backend) {}
        ~Weights() {
            if (buffer)
                ggml_backend_buffer_free(buffer);
            if (context)
                ggml_free(context);
        }
        Weights(const Weights&)            = delete;
        Weights& operator=(const Weights&) = delete;
        using Factory                      = std::function<void(ggml_context*, const String2TensorStorage&, std::map<std::string, ggml_tensor*>&)>;
        using Validator                    = std::function<void(const TensorStorage&, const std::vector<char>&)>;
        void load(const std::vector<File>& files, const Factory& factory = {}, const Validator& validate = {}) {
            require(!context, "weights already loaded");
            struct Entry {
                TensorStorage tensor;
                size_t file;
            };
            std::vector<Entry> entries;
            for (size_t i = 0; i < files.size(); ++i) {
                std::vector<TensorStorage> items;
                std::string error;
                const bool ok = std::filesystem::path(files[i].path).extension() == ".gguf"
                                    ? read_gguf_file(files[i].path, items, &error)
                                    : read_safetensors_file(files[i].path, items, &error);
                require(ok, error);
                require(items.size() <= 10000, "too many parameter tensors");
                for (auto item : items) {
                    if (!files[i].select.empty() && item.name.compare(0, files[i].select.size(), files[i].select) != 0)
                        continue;
                    item.name = files[i].prefix + item.name;
                    require(item.n_dims > 0 && item.n_dims <= 4 && !item.is_f64 && !item.is_i64,
                            "unsupported parameter rank or dtype: " + item.name);
                    require(item.type == GGML_TYPE_F32 || item.type == GGML_TYPE_F16 || item.type == GGML_TYPE_BF16 ||
                                item.type == GGML_TYPE_Q4_K || item.type == GGML_TYPE_Q8_0,
                            "unsupported parameter type: " + item.name);
                    require(item.ne[0] % ggml_blck_size(item.type) == 0, "unaligned quantized parameter");
                    uint64_t elements = 1;
                    for (int j = 0; j < item.n_dims; ++j) {
                        require(item.ne[j] > 0 && uint64_t(item.ne[j]) <= (uint64_t(1) << 30) / elements,
                                "invalid parameter shape: " + item.name);
                        elements *= item.ne[j];
                    }
                    require(storage.emplace(item.name, item).second, "duplicate parameter: " + item.name);
                    entries.push_back({item, i});
                }
            }
            require(!entries.empty() && entries.size() <= 10000, "empty or oversized parameter set");
            context = ggml_init({ggml_tensor_overhead() * (2 * entries.size() + 32), nullptr, true});
            require(context, "parameter context allocation failed");
            if (factory) {
                factory(context, storage, tensors);
            } else {
                for (const auto& entry : entries) {
                    const auto& s = entry.tensor;
                    tensors.emplace(s.name, ggml_new_tensor(context, s.type, s.n_dims, s.ne));
                }
            }
            require(tensors.size() == entries.size(), "unexpected parameter inventory");
            for (const auto& entry : entries) {
                auto t = get(entry.tensor.name);
                require(t->type == entry.tensor.type, "parameter type mismatch: " + entry.tensor.name);
                for (int i = 0; i < 4; ++i)
                    require(t->ne[i] == entry.tensor.ne[i], "parameter shape mismatch: " + entry.tensor.name);
            }
            buffer = ggml_backend_alloc_ctx_tensors(context, backend);
            require(buffer, "parameter buffer allocation failed");
            ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (const auto& entry : entries) {
                const auto& s    = entry.tensor;
                const auto& path = files[entry.file].path;
                const auto size  = std::filesystem::file_size(path);
                const auto bytes = ggml_nbytes(tensors.at(s.name));
                require(s.offset <= size && bytes <= size - s.offset, "truncated parameter: " + s.name);
                std::vector<char> staging(bytes);
                std::ifstream input(path, std::ios::binary);
                input.seekg(s.offset);
                input.read(staging.data(), staging.size());
                require(bool(input), "failed to read parameter: " + s.name);
                if (validate)
                    validate(s, staging);
                ggml_backend_tensor_set(tensors.at(s.name), staging.data(), 0, bytes);
            }
        }
        ggml_tensor* get(const std::string& name) const {
            auto it = tensors.find(name);
            require(it != tensors.end(), "missing parameter: " + name);
            return it->second;
        }
        ggml_tensor* shape(const std::string& name, std::initializer_list<int64_t> dims) const {
            auto t   = get(name);
            int axis = 0;
            for (auto d : dims)
                require(t->ne[axis++] == d, "unexpected parameter shape: " + name);
            for (; axis < 4; ++axis)
                require(t->ne[axis] == 1, "unexpected parameter rank: " + name);
            return t;
        }
    };
    struct Graph {
        ggml_context* c           = nullptr;
        ggml_gallocr_t allocation = nullptr;
        ggml_cgraph* graph        = nullptr;
        std::vector<std::pair<ggml_tensor*, const void*>> inputs;
        Graph() {
            c = ggml_init({ggml_tensor_overhead() * 32768 + ggml_graph_overhead_custom(32768, false), nullptr, true});
            require(c, "compute context allocation failed");
        }
        ~Graph() {
            if (allocation)
                ggml_gallocr_free(allocation);
            if (c)
                ggml_free(c);
        }
        Graph(const Graph&)            = delete;
        Graph& operator=(const Graph&) = delete;
        ggml_tensor* input(std::initializer_list<int64_t> dims, const void* values, ggml_type type = GGML_TYPE_F32) {
            std::vector<int64_t> shape(dims);
            auto t = ggml_new_tensor(c, type, shape.size(), shape.data());
            ggml_set_input(t);
            inputs.emplace_back(t, values);
            return t;
        }
        std::vector<float> compute(ggml_backend_t backend, ggml_tensor* out) {
            require(out->type == GGML_TYPE_F32, "output must be F32");
            ggml_set_output(out);
            graph = ggml_new_graph_custom(c, 32768, false);
            ggml_build_forward_expand(graph, out);
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                auto node = ggml_graph_node(graph, i);
                require(ggml_backend_supports_op(backend, node), std::string("backend lacks ") + ggml_op_name(node->op));
            }
            allocation = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            require(allocation && ggml_gallocr_alloc_graph(allocation, graph), "graph allocation failed");
            for (const auto& in : inputs)
                ggml_backend_tensor_set(in.first, in.second, 0, ggml_nbytes(in.first));
            require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph execution failed");
            ggml_backend_synchronize(backend);
            std::vector<float> result(ggml_nelements(out));
            ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
            for (float value : result)
                require(std::isfinite(value), "non-finite output");
            return result;
        }
    };
    inline ggml_tensor* f32(ggml_context* c, ggml_tensor* t) {
        return t->type == GGML_TYPE_F32 ? t : ggml_cast(c, t, GGML_TYPE_F32);
    }
    inline ggml_tensor* bf16(ggml_context* c, ggml_tensor* t) {
        return f32(c, ggml_cast(c, t, GGML_TYPE_BF16));
    }
    inline ggml_tensor* linear(ggml_context* c, ggml_tensor* x, ggml_tensor* w, ggml_tensor* bias = nullptr) {
        auto weight = w->type == GGML_TYPE_F32 ? ggml_cast(c, w, GGML_TYPE_BF16) : w;
        auto y      = ggml_mul_mat(c, weight, bf16(c, x));
        ggml_ext_set_acc_precision(y, GGML_PREC_F32);
        return bf16(c, bias ? ggml_add(c, y, f32(c, bias)) : y);
    }
}
#endif
