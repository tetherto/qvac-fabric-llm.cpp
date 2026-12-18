#ifndef __SD_MODEL_TE_DFLOW_TEXT_HPP__
#define __SD_MODEL_TE_DFLOW_TEXT_HPP__

#include <array>
#include <limits>
#include "model/common/dflow_native.hpp"
#include "tokenizers/hf_tokenizer.h"

namespace DFlowNative {
    class TextEncoder {
        Weights weights_;
        std::string encoder_file_;
        TensorStorage embedding_;

        ggml_tensor* norm(ggml_context* c, ggml_tensor* x, const std::string& name, bool rounded) {
            auto gain   = ggml_scale_bias(c, f32(c, weights_.shape(name + ".weight", {x->ne[0]})), 1.f, 1.f);
            auto result = ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), gain);
            return rounded ? bf16(c, result) : result;
        }
        ggml_tensor* project(ggml_context* c, ggml_tensor* x, const std::string& name, int64_t output) {
            return linear(c, x, weights_.shape(name + ".weight", {x->ne[0], output}));
        }
        ggml_tensor* rotate(ggml_context* c, ggml_tensor* x, ggml_tensor* cosine, ggml_tensor* sine) {
            const int64_t half = x->ne[0] / 2;
            auto lo            = ggml_view_3d(c, x, half, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
            auto hi            = ggml_view_3d(c, x, half, x->ne[1], x->ne[2], x->nb[1], x->nb[2], half * x->nb[0]);
            auto other         = ggml_concat(c, ggml_neg(c, hi), lo, 0);
            return bf16(c, ggml_add(c, bf16(c, ggml_mul(c, x, cosine)), bf16(c, ggml_mul(c, other, sine))));
        }

    public:
        TextEncoder(ggml_backend_t backend, const std::string& encoder, const std::string& adapter)
            : weights_(backend), encoder_file_(encoder) {
            std::vector<TensorStorage> items;
            std::string error;
            require(read_safetensors_file(encoder, items, &error), error);
            bool found = false;
            for (const auto& item : items)
                if (item.name == "embed_tokens.weight") {
                    require(item.type == GGML_TYPE_BF16 && item.ne[0] == 640 && item.ne[1] == 262144 && item.ne[2] == 1 && item.ne[3] == 1,
                            "unsupported text embedding table");
                    embedding_ = item;
                    found      = true;
                }
            require(found, "missing text embeddings");
            // Read only the requested embedding_ rows from disk; never keep a duplicate vocabulary table resident.
            weights_.load({{encoder, "", "layers."}, {encoder, "", "embed_tokens.eoi_embedding"}, {adapter, "", "text_adapter."}});
            require(weights_.shape("text_adapter.tap_mean", {640, 3})->type == GGML_TYPE_F32, "adapter tap mean must be F32");
            require(weights_.shape("text_adapter.tap_std", {640, 3})->type == GGML_TYPE_F32, "adapter tap standard deviation must be F32");
            weights_.shape("text_adapter.suffix_tokens", {2304, 3});
            weights_.shape("text_adapter.uncond_token", {2304, 1});
        }
        std::vector<float> encode(const std::vector<int>& ids, bool taps_only = false) {
            require(!ids.empty() && ids.size() <= 6144, "text length outside 1..6144");
            const int64_t length = ids.size();
            std::ifstream file(encoder_file_, std::ios::binary);
            const uint64_t file_size = std::filesystem::file_size(encoder_file_);
            std::vector<float> embeddings(length * 640);
            std::vector<uint16_t> row(640);
            for (int64_t i = 0; i < length; ++i) {
                require(ids[i] >= 0 && ids[i] < 262144, "token outside embedding vocabulary");
                uint64_t offset = embedding_.offset + uint64_t(ids[i]) * row.size() * sizeof(uint16_t);
                require(offset <= file_size && row.size() * sizeof(uint16_t) <= file_size - offset, "truncated text embedding");
                if (ids[i] == 256000) {
                    auto eoi = weights_.shape("embed_tokens.eoi_embedding", {640});
                    require(eoi->type == GGML_TYPE_BF16, "unsupported EOI storage");
                    ggml_backend_tensor_get(eoi, row.data(), 0, row.size() * sizeof(uint16_t));
                } else {
                    file.seekg(offset);
                    file.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(uint16_t));
                    require(bool(file), "cannot read text embedding");
                }
                for (int j = 0; j < 640; ++j) {
                    uint32_t bits = uint32_t(row[j]) << 16;
                    float value;
                    std::memcpy(&value, &bits, sizeof(value));
                    embeddings[i * 640 + j] = ids[i] == 256000 ? value : value * float(std::sqrt(640.));
                }
            }
            Graph graph;
            auto c = graph.c;
            auto x = graph.input({640, length}, embeddings.data());
            std::array<std::vector<float>, 2> cosines, sines;
            std::array<ggml_tensor*, 2> cos_t, sin_t;
            for (int kind = 0; kind < 2; ++kind) {
                cosines[kind].resize(256 * length);
                sines[kind].resize(256 * length);
                for (int64_t pos = 0; pos < length; ++pos)
                    for (int d = 0; d < 256; ++d) {
                        const float freq             = 1.f / std::pow(kind ? 1000000.f : 10000.f, float(2 * (d % 128)) / 256.f);
                        const float angle            = float(pos) * (kind ? freq / 8.f : freq);
                        cosines[kind][pos * 256 + d] = std::cos(angle);
                        sines[kind][pos * 256 + d]   = std::sin(angle);
                    }
                cos_t[kind] = bf16(c, graph.input({256, 1, length}, cosines[kind].data()));
                sin_t[kind] = bf16(c, graph.input({256, 1, length}, sines[kind].data()));
            }
            const int64_t padded = (length + 31) / 32 * 32;
            std::vector<ggml_fp16_t> mask(length * padded);
            for (int64_t q = 0; q < padded; ++q)
                for (int64_t k = 0; k < length; ++k)
                    mask[q * length + k] = ggml_fp32_to_fp16((q - k > 255 || k - q > 256) ? -INFINITY : 0.f);
            auto sliding = graph.input({length, padded}, mask.data(), GGML_TYPE_F16);
            std::array<ggml_tensor*, 3> taps;
            int tap_index = 0;
            for (int layer = 0; layer < 12; ++layer) {
                const std::string name = "layers." + std::to_string(layer) + ".";
                const int kind         = (layer + 1) % 6 == 0;
                auto h                 = norm(c, x, name + "pre_self_attn_layernorm", false);
                auto q                 = ggml_reshape_3d(c, project(c, h, name + "self_attn.q_proj", 1024), 256, 4, length);
                auto k                 = ggml_reshape_3d(c, project(c, h, name + "self_attn.k_proj", 256), 256, 1, length);
                auto v                 = ggml_reshape_3d(c, project(c, h, name + "self_attn.v_proj", 256), 256, 1, length);
                q                      = rotate(c, norm(c, q, name + "self_attn.q_norm", true), cos_t[kind], sin_t[kind]);
                k                      = rotate(c, norm(c, k, name + "self_attn.k_norm", true), cos_t[kind], sin_t[kind]);
                q                      = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));
                k                      = ggml_cast(c, ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3)), GGML_TYPE_F16);
                v                      = ggml_cast(c, ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3)), GGML_TYPE_F16);
                auto a                 = ggml_flash_attn_ext(c, q, k, v, kind ? nullptr : sliding, 1.f / 16.f, 0.f, 0.f);
                ggml_ext_set_acc_precision(a, GGML_PREC_F32);
                h         = project(c, ggml_reshape_2d(c, bf16(c, a), 1024, length), name + "self_attn.o_proj", 640);
                x         = ggml_add(c, x, norm(c, h, name + "post_self_attn_layernorm", true));
                h         = norm(c, x, name + "pre_feedforward_layernorm", false);
                auto gate = bf16(c, ggml_gelu(c, project(c, h, name + "mlp.gate_proj", 2048)));
                auto up   = project(c, h, name + "mlp.up_proj", 2048);
                h         = project(c, bf16(c, ggml_mul(c, gate, up)), name + "mlp.down_proj", 640);
                x         = ggml_add(c, x, norm(c, h, name + "post_feedforward_layernorm", true));
                if (layer == 1 || layer == 5 || layer == 11)
                    taps[tap_index++] = x;
            }
            if (taps_only)
                return graph.compute(weights_.backend, ggml_concat(c, ggml_concat(c, taps[0], taps[1], 0), taps[2], 0));
            ggml_tensor* sum    = nullptr;
            const char* names[] = {"proj_lo", "proj_mid", "proj_hi"};
            for (int i = 0; i < 3; ++i) {
                auto mean       = ggml_view_1d(c, weights_.get("text_adapter.tap_mean"), 640, i * 640 * sizeof(float));
                auto stddev     = ggml_view_1d(c, weights_.get("text_adapter.tap_std"), 640, i * 640 * sizeof(float));
                auto normalized = ggml_div(c, ggml_sub(c, taps[i], mean), stddev);
                auto y          = project(c, normalized, std::string("text_adapter.") + names[i], 2304);
                sum             = sum ? ggml_add(c, sum, y) : y;
            }
            return graph.compute(weights_.backend, ggml_concat(c, sum, f32(c, weights_.get("text_adapter.suffix_tokens")), 1));
        }
        std::vector<float> unconditional() {
            Graph graph;
            return graph.compute(weights_.backend, ggml_concat(graph.c, f32(graph.c, weights_.get("text_adapter.uncond_token")), f32(graph.c, weights_.get("text_adapter.suffix_tokens")), 1));
        }
    };
}
#endif
