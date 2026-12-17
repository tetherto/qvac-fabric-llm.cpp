#ifndef __SD_MODEL_DIFFUSION_DFLOW_LORA_HPP__
#define __SD_MODEL_DIFFUSION_DFLOW_LORA_HPP__

#include "model/common/dflow_native.hpp"
#include "model/diffusion/dflow.hpp"

namespace DFlowNative {
    class LoRA {
        struct Entry {
            std::string down, up;
            float scale;
        };
        std::string path_;
        float strength_;
        std::map<std::string, Entry> entries_;

        static float value(const char* data, ggml_type type) {
            if (type == GGML_TYPE_F32) {
                float result;
                std::memcpy(&result, data, sizeof(result));
                return result;
            }
            if (type == GGML_TYPE_F16) {
                ggml_fp16_t result;
                std::memcpy(&result, data, sizeof(result));
                return ggml_fp16_to_fp32(result);
            }
            ggml_bf16_t result;
            std::memcpy(&result, data, sizeof(result));
            return ggml_bf16_to_fp32(result);
        }

        std::map<std::string, Entry> validate(const String2TensorStorage& storage) const {
            const DFlow::DFlowConfig config;
            std::map<std::string, std::pair<int64_t, int64_t>> targets;
            for (auto stack : {std::make_pair("prefix", config.prefix_depth), {"middle", config.middle_depth}, {"suffix", config.suffix_depth}}) {
                for (int64_t i = 0; i < stack.second; ++i) {
                    const auto stem                 = std::string(stack.first) + "_layers." + std::to_string(i) + ".";
                    targets[stem + "attn.qkv"]      = {config.width, 3 * config.width};
                    targets[stem + "attn.proj_out"] = {config.width, config.width};
                    targets[stem + "mlp.up"]        = {config.width, 4 * config.width};
                    targets[stem + "mlp.down"]      = {4 * config.width, config.width};
                }
            }
            std::map<std::string, std::map<std::string, const TensorStorage*>> groups;
            require(!storage.empty() && storage.size() <= 360, "empty or oversized LoRA");
            for (const auto& pair : storage) {
                const auto& tensor = pair.second;
                require(!tensor.is_f64 && !tensor.is_i64 && !tensor.is_f8_e4m3 && !tensor.is_f8_e5m2 &&
                            (tensor.type == GGML_TYPE_F32 || tensor.type == GGML_TYPE_F16 || tensor.type == GGML_TYPE_BF16),
                        "LoRA tensors must be F32, F16 or BF16: " + pair.first);
                std::string name = pair.first;
                if (name.compare(0, 9, "denoiser.") == 0)
                    name.erase(0, 9);
                bool matched = false;
                for (const std::string suffix : {".lora_down.weight", ".lora_up.weight", ".alpha"}) {
                    if (name.size() <= suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
                        continue;
                    const auto target = name.substr(0, name.size() - suffix.size());
                    require(targets.count(target), "unsupported LoRA target: " + pair.first);
                    require(groups[target].emplace(suffix, &tensor).second, "duplicate LoRA mapping: " + target);
                    matched = true;
                    break;
                }
                require(matched, "unsupported LoRA tensor: " + pair.first);
            }
            std::map<std::string, Entry> result;
            for (const auto& group : groups) {
                const auto& parts = group.second;
                require(parts.count(".lora_down.weight") && parts.count(".lora_up.weight"), "incomplete LoRA pair: " + group.first);
                const auto& down   = *parts.at(".lora_down.weight");
                const auto& up     = *parts.at(".lora_up.weight");
                const auto dims    = targets.at(group.first);
                const int64_t rank = down.ne[1];
                require(down.n_dims == 2 && up.n_dims == 2 && rank > 0 && rank <= std::min(dims.first, dims.second) &&
                            down.ne[0] == dims.first && up.ne[0] == rank && up.ne[1] == dims.second,
                        "invalid LoRA dimensions: " + group.first);
                float alpha = float(rank);
                if (parts.count(".alpha")) {
                    const auto& tensor = *parts.at(".alpha");
                    require(tensor.n_dims == 1 && tensor.ne[0] == 1, "LoRA alpha must be scalar: " + group.first);
                    char bytes[4];
                    std::ifstream input(path_, std::ios::binary);
                    input.seekg(tensor.offset);
                    input.read(bytes, ggml_type_size(tensor.type));
                    require(bool(input), "failed to read LoRA alpha: " + group.first);
                    alpha = value(bytes, tensor.type);
                }
                const float scale = float(double(strength_) * double(alpha) / double(rank));
                require(std::isfinite(alpha) && std::isfinite(scale), "non-finite LoRA scale: " + group.first);
                result.emplace(group.first, Entry{down.name, up.name, scale});
            }
            return result;
        }

    public:
        LoRA(const std::string& path, float strength)
            : path_(path), strength_(strength) {
            require(std::isfinite(strength), "LoRA strength must be finite");
            require(std::filesystem::path(path).extension() == ".safetensors", "DFlow LoRA requires a safetensors adapter");
            std::vector<TensorStorage> items;
            std::string error;
            require(read_safetensors_file(path, items, &error), error);
            String2TensorStorage storage;
            for (const auto& item : items)
                require(storage.emplace(item.name, item).second, "duplicate LoRA tensor: " + item.name);
            entries_ = validate(storage);
        }

        size_t size() const { return entries_.size(); }

        std::unique_ptr<Weights> load(ggml_backend_t backend, DFlow::Model& model) const {
            if (strength_ == 0.f)
                return nullptr;
            auto weights = std::make_unique<Weights>(backend);
            std::map<std::string, Entry> entries;
            weights->load({{path_, "", ""}}, [&](ggml_context* c, const String2TensorStorage& storage, std::map<std::string, ggml_tensor*>& tensors) {
                entries = validate(storage);
                for (const auto& item : storage)
                    tensors.emplace(item.first, ggml_new_tensor(c, item.second.type, item.second.n_dims, item.second.ne)); }, [](const TensorStorage& tensor, const std::vector<char>& data) {
                const auto bytes = ggml_type_size(tensor.type);
                for (size_t i = 0; i < data.size(); i += bytes) {
                    if (!std::isfinite(value(data.data() + i, tensor.type)))
                        require(false, "non-finite LoRA tensor: " + tensor.name);
                } });
            for (const auto& entry : entries)
                model.set_lora(entry.first, weights->get(entry.second.down), weights->get(entry.second.up), entry.second.scale);
            return weights;
        }
    };
}
#endif
