#ifndef __SD_MODEL_DIFFUSION_DFLOW_HPP__
#define __SD_MODEL_DIFFUSION_DFLOW_HPP__

#include <array>
#include <cinttypes>
#include <cmath>
#include <stdexcept>
#include "model/common/ggml_block.hpp"
#include "model/common/rope.hpp"

namespace DFlow {
    struct DFlowConfig {
        int64_t width        = 2304;
        int64_t heads        = 18;
        int64_t head_width   = 128;
        int64_t channels     = 96;
        int64_t time_width   = 256;
        int64_t time_hidden  = 1024;
        int64_t prefix_depth = 6;
        int64_t middle_depth = 18;
        int64_t suffix_depth = 6;
        float norm_eps       = 1e-6f;

        static DFlowConfig detect_from_weights(const String2TensorStorage& weights, const std::string& prefix) {
            DFlowConfig config;
            auto check = [&](const std::string& name, std::initializer_list<int64_t> shape) {
                auto it = weights.find(prefix + "." + name);
                if (it == weights.end()) {
                    throw std::runtime_error("Missing DFlow weight: " + prefix + "." + name);
                }
                int i            = 0;
                int64_t elements = 1;
                for (auto dim : shape) {
                    elements *= dim;
                    if (it->second.ne[i++] != dim) {
                        throw std::runtime_error("Unsupported DFlow weight shape: " + name);
                    }
                }
                if (it->second.nelements() != elements) {
                    throw std::runtime_error("Unsupported DFlow weight rank: " + name);
                }
            };
            check("patch_embed.weight", {1, 1, config.channels, config.width});
            check("time_embed.proj_in.weight", {config.time_width, config.time_hidden});
            check("time_embed.proj_out.weight", {config.time_hidden, config.time_width});
            check("velocity_head.weight", {config.width, config.channels});
            for (const auto& stack : {std::make_pair("prefix", 6), {"middle", 18}, {"suffix", 6}, {"text_refiner", 2}}) {
                for (int i = 0; i < stack.second; ++i) {
                    auto stem = std::string(stack.first) + "_layers." + std::to_string(i) + ".";
                    check(stem + "attn.qkv.weight", {config.width, 3 * config.width});
                    check(stem + "attn.q_norm.weight", {config.head_width});
                    check(stem + "mlp.up.weight", {config.width, 4 * config.width});
                }
            }
            LOG_VERBOSE("dflow: width = %" PRId64 ", heads = %" PRId64 ", channels = %" PRId64,
                        config.width, config.heads, config.channels);
            return config;
        }
    };

    // Arithmetic stays F32 between explicit BF16 storage boundaries. In
    // particular, RMSNorm/RoPE/modulation must not silently use F16 rounding.
    inline ggml_tensor* round_bf16(ggml_context* c, ggml_tensor* x) {
        if (x->type == GGML_TYPE_BF16) {
            return ggml_cast(c, x, GGML_TYPE_F32);
        }
        // Reshaping does not change the already rounded values. Keep the storage
        // boundary adjacent to its producer so backends can fuse the write.
        auto source = x;
        while (source->op == GGML_OP_RESHAPE) {
            source = source->src[0];
        }
        if (x->type == GGML_TYPE_F32 && source->op == GGML_OP_CPY &&
            source->src[0]->type == GGML_TYPE_BF16 && source->src[1] == source) {
            return x;
        }
        return ggml_cast(c, ggml_cast(c, x, GGML_TYPE_BF16), GGML_TYPE_F32);
    }

    inline ggml_tensor* slice_channels(ggml_context* c, ggml_tensor* x, int64_t start, int64_t count) {
        return ggml_cont(c, ggml_view_2d(c, x, count, x->ne[1], x->nb[1], start * x->nb[0]));
    }

    class Projection : public GGMLBlock {
        int64_t input_, output_;
        bool bias_;
        bool pointwise_conv_;
        ggml_tensor* lora_down_ = nullptr;
        ggml_tensor* lora_up_   = nullptr;
        float lora_scale_       = 0.f;

        void init_params(ggml_context* c, const String2TensorStorage& weights, const std::string prefix) override {
            auto type        = get_type(prefix + "weight", weights, GGML_TYPE_BF16);
            params["weight"] = pointwise_conv_ ? ggml_new_tensor_4d(c, type, 1, 1, input_, output_)
                                               : ggml_new_tensor_2d(c, type, input_, output_);
            if (bias_) {
                params["bias"] = ggml_new_tensor_1d(c, get_type(prefix + "bias", weights, GGML_TYPE_BF16), output_);
            }
        }

    public:
        Projection(int64_t input, int64_t output, bool bias = true, bool pointwise_conv = false)
            : input_(input), output_(output), bias_(bias), pointwise_conv_(pointwise_conv) {}

        void set_lora(ggml_tensor* down, ggml_tensor* up, float scale) {
            if (pointwise_conv_ || !down || !up || !std::isfinite(scale) ||
                down->ne[0] != input_ || down->ne[1] <= 0 || up->ne[0] != down->ne[1] || up->ne[1] != output_ ||
                down->ne[2] != 1 || down->ne[3] != 1 || up->ne[2] != 1 || up->ne[3] != 1) {
                throw std::runtime_error("Invalid DFlow LoRA projection");
            }
            lora_down_  = down;
            lora_up_    = up;
            lora_scale_ = scale;
        }

        ggml_tensor* forward(ggml_context* c, ggml_tensor* x, ggml_backend_t backend = nullptr) {
            auto w = params.at("weight");
            if (pointwise_conv_) {
                w = ggml_reshape_2d(c, w, input_, output_);
            }
            if (w->type == GGML_TYPE_F32) {
                w = ggml_cast(c, w, GGML_TYPE_BF16);
            }
            x              = round_bf16(c, x);
            ggml_tensor* y = nullptr;
            // GELU projection epilogues can retain BF16 storage for the next matmul.
            if (backend != nullptr && w->type == GGML_TYPE_Q4_K && x->op == GGML_OP_CPY &&
                x->type == GGML_TYPE_F32 && x->src[0]->type == GGML_TYPE_BF16 && x->src[1] == x) {
                auto stored = x->src[0];
                if (stored->op == GGML_OP_CPY && stored->src[0]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(stored->src[0]) == GGML_UNARY_OP_GELU_ERF) {
                    auto candidate = ggml_mul_mat(c, w, stored);
                    if (ggml_backend_supports_op(backend, candidate)) {
                        y = candidate;
                    }
                }
            }
            if (y == nullptr) {
                y = ggml_mul_mat(c, w, x);
            }
            ggml_ext_set_acc_precision(y, GGML_PREC_F32);
            if (bias_) {
                y = ggml_add(c, y, round_bf16(c, params.at("bias")));
            }
            y = round_bf16(c, y);
            if (lora_down_ && lora_scale_ != 0.f) {
                auto down = ggml_cast(c, lora_down_, GGML_TYPE_BF16);
                auto up   = ggml_cast(c, lora_up_, GGML_TYPE_BF16);
                auto h    = ggml_mul_mat(c, down, x);
                ggml_ext_set_acc_precision(h, GGML_PREC_F32);
                h = ggml_mul_mat(c, up, round_bf16(c, h));
                ggml_ext_set_acc_precision(h, GGML_PREC_F32);
                h = round_bf16(c, ggml_scale(c, round_bf16(c, h), lora_scale_));
                y = round_bf16(c, ggml_add(c, y, h));
            }
            return y;
        }
    };

    class Norm : public GGMLBlock {
        int64_t width_;
        float eps_;

        void init_params(ggml_context* c, const String2TensorStorage&, const std::string) override {
            params["weight"] = ggml_new_tensor_1d(c, GGML_TYPE_F32, width_);
        }

    public:
        Norm(int64_t width, float eps)
            : width_(width), eps_(eps) {}

        ggml_tensor* forward(ggml_context* c, ggml_tensor* x, bool bf16 = true) {
            auto w = params.at("weight");
            if (bf16)
                w = round_bf16(c, w);
            auto y = ggml_mul(c, ggml_rms_norm(c, x, eps_), w);
            return bf16 ? round_bf16(c, y) : y;
        }
    };

    class TransformerBlock : public GGMLBlock {
        DFlowConfig config_;
        ggml_backend_t backend_;

        ggml_tensor* norm(ggml_context* c, const char* name, ggml_tensor* x, bool bf16 = true) {
            return std::static_pointer_cast<Norm>(blocks.at(name))->forward(c, x, bf16);
        }

        ggml_tensor* project(ggml_context* c, const char* name, ggml_tensor* x) {
            return std::static_pointer_cast<Projection>(blocks.at(name))->forward(c, x, backend_);
        }

    public:
        explicit TransformerBlock(const DFlowConfig& config, ggml_backend_t backend = nullptr)
            : config_(config), backend_(backend) {
            for (auto name : {"attn_norm1", "attn_norm2", "mlp_norm1", "mlp_norm2"})
                blocks[name] = std::make_shared<Norm>(config.width, config.norm_eps);
            blocks["attn.q_norm"]   = std::make_shared<Norm>(config.head_width, config.norm_eps);
            blocks["attn.k_norm"]   = std::make_shared<Norm>(config.head_width, config.norm_eps);
            blocks["attn.qkv"]      = std::make_shared<Projection>(config.width, 3 * config.width, false);
            blocks["attn.proj_out"] = std::make_shared<Projection>(config.width, config.width, false);
            blocks["mlp.up"]        = std::make_shared<Projection>(config.width, 4 * config.width);
            blocks["mlp.down"]      = std::make_shared<Projection>(4 * config.width, config.width);
        }

        void set_lora(const std::string& projection, ggml_tensor* down, ggml_tensor* up, float scale) {
            std::static_pointer_cast<Projection>(blocks.at(projection))->set_lora(down, up, scale);
        }

        ggml_tensor* forward(ggml_context* c, ggml_tensor* x, ggml_tensor* pe, ggml_tensor* modulation = nullptr, float query_scale = 1.f, ggml_tensor* attention_mask = nullptr) {
            GGML_ASSERT(x->ne[0] == config_.width && x->ne[2] == 1 && x->ne[3] == 1);
            const bool image = modulation != nullptr;
            auto modulate    = [&](ggml_tensor* y, int index) {
                if (!image)
                    return y;
                auto scale = slice_channels(c, modulation, index * config_.width, config_.width);
                return round_bf16(c, ggml_mul(c, y, ggml_scale_bias(c, scale, 1.f, 1.f)));
            };
            auto residual = [&](ggml_tensor* base, ggml_tensor* y, int index) {
                if (!image)
                    return ggml_add(c, base, y);
                auto gate = slice_channels(c, modulation, index * config_.width, config_.width);
                y         = round_bf16(c, ggml_mul(c, y, ggml_tanh(c, gate)));
                return round_bf16(c, ggml_add(c, base, y));
            };
            auto y     = modulate(norm(c, "attn_norm1", x, image), 0);
            auto qkv   = project(c, "attn.qkv", y);
            auto split = [&](int index) {
#ifdef SD_GGML_HAS_ROPE_FLUX
                // RMSNorm and fused RoPE accept the token stride of the QKV view.
                return ggml_view_4d(c, qkv, config_.head_width, config_.heads, x->ne[1], 1,
                                    config_.head_width * qkv->nb[0], qkv->nb[1], qkv->nb[2],
                                    index * config_.width * qkv->nb[0]);
#else
                return ggml_reshape_4d(c, slice_channels(c, qkv, index * config_.width, config_.width),
                                       config_.head_width, config_.heads, x->ne[1], 1);
#endif
            };
#ifdef SD_GGML_HAS_ROPE_FLUX
            auto q = round_bf16(c, ggml_rope_flux(c, norm(c, "attn.q_norm", split(0)), pe));
            auto k = round_bf16(c, ggml_rope_flux(c, norm(c, "attn.k_norm", split(1)), pe));
            auto v = ggml_rope_flux(c, split(2), nullptr);
#else
            GGMLRunnerContext rope_ctx;
            rope_ctx.ggml_ctx = c;
            auto q            = round_bf16(c, Rope::apply_rope(&rope_ctx, norm(c, "attn.q_norm", split(0)), pe));
            auto k            = round_bf16(c, Rope::apply_rope(&rope_ctx, norm(c, "attn.k_norm", split(1)), pe));
            auto v            = ggml_cont(c, ggml_permute(c, split(2), 0, 2, 1, 3));
#endif
            q = round_bf16(c, ggml_scale(c, q, query_scale));
            y = ggml_flash_attn_ext(c, q, ggml_cast(c, k, GGML_TYPE_F16), ggml_cast(c, v, GGML_TYPE_F16),
                                    attention_mask, 1.f / std::sqrt(float(config_.head_width)), 0.f, 0.f);
            ggml_ext_set_acc_precision(y, GGML_PREC_F32);
            y = round_bf16(c, y);
            y = project(c, "attn.proj_out", ggml_reshape_2d(c, y, config_.width, x->ne[1]));
            x = residual(x, norm(c, "attn_norm2", y), 1);
            y = modulate(norm(c, "mlp_norm1", x, image), 2);
            y = round_bf16(c, ggml_gelu_erf(c, project(c, "mlp.up", y)));
            y = norm(c, "mlp_norm2", project(c, "mlp.down", y));
            return residual(x, y, 3);
        }
    };

    enum class Path { Full,
                      Drop };

    class Model : public GGMLBlock {
        DFlowConfig config_;
        ggml_backend_t backend_;

        void init_params(ggml_context* c, const String2TensorStorage& weights, const std::string prefix) override {
            params["tail_join.mask_token"] = ggml_new_tensor_2d(c,
                                                                get_type(prefix + "tail_join.mask_token", weights, GGML_TYPE_BF16), config_.width, 1);
        }

        ggml_tensor* project(ggml_context* c, const std::string& name, ggml_tensor* x) {
            return std::static_pointer_cast<Projection>(blocks.at(name))->forward(c, x, backend_);
        }

        ggml_tensor* layers(ggml_context* c, const std::string& stack, int64_t count, ggml_tensor* x, ggml_tensor* time_act, ggml_tensor* pe, float query_scale, ggml_tensor* mask) {
            for (int64_t i = 0; i < count; ++i) {
                auto suffix = std::to_string(i);
                auto mod    = project(c, stack + "_adaln." + suffix, time_act);
                x           = std::static_pointer_cast<TransformerBlock>(blocks.at(stack + "_layers." + suffix))->forward(c, x, pe, mod, query_scale, mask);
            }
            return x;
        }

    public:
        explicit Model(const DFlowConfig& config, ggml_backend_t backend = nullptr)
            : config_(config), backend_(backend) {
            blocks["patch_embed"]         = std::make_shared<Projection>(config.channels, config.width, true, true);
            blocks["time_embed.proj_in"]  = std::make_shared<Projection>(config.time_width, config.time_hidden);
            blocks["time_embed.proj_out"] = std::make_shared<Projection>(config.time_hidden, config.time_width);
            for (int i = 0; i < 2; ++i)
                blocks["text_refiner_layers." + std::to_string(i)] = std::make_shared<TransformerBlock>(config, backend);
            for (auto stack : {std::make_pair("prefix", config.prefix_depth), {"middle", config.middle_depth}, {"suffix", config.suffix_depth}}) {
                for (int64_t i = 0; i < stack.second; ++i) {
                    auto index                                            = std::to_string(i);
                    blocks[std::string(stack.first) + "_layers." + index] = std::make_shared<TransformerBlock>(config, backend);
                    blocks[std::string(stack.first) + "_adaln." + index]  = std::make_shared<Projection>(config.time_width, 4 * config.width);
                }
            }
            blocks["tail_join.adascale"]          = std::make_shared<Projection>(config.time_width, 2 * config.width);
            blocks["tail_join.proj"]              = std::make_shared<Projection>(2 * config.width, config.width);
            blocks["tail_join.dropped_skip_proj"] = std::make_shared<Projection>(config.width, config.width, false);
            blocks["final_norm"]                  = std::make_shared<Norm>(config.width, config.norm_eps);
            blocks["final_modulation"]            = std::make_shared<Projection>(config.time_width, 2 * config.width);
            blocks["velocity_head"]               = std::make_shared<Projection>(config.width, config.channels);
        }

        void set_lora(const std::string& target, ggml_tensor* down, ggml_tensor* up, float scale) {
            const auto split = target.find('.', target.find('.') + 1);
            std::static_pointer_cast<TransformerBlock>(blocks.at(target.substr(0, split)))->set_lora(target.substr(split + 1), down, up, scale);
        }

        ggml_tensor* prepare_text(ggml_context* c, ggml_tensor* tokens, ggml_tensor* pe) {
            for (int i = 0; i < 2; ++i)
                tokens = std::static_pointer_cast<TransformerBlock>(blocks.at("text_refiner_layers." + std::to_string(i)))->forward(c, tokens, pe);
            return tokens;
        }

        // Latents are channel-contiguous [96, H*W], prepared text is [2304,L].
        // The caller supplies the sinusoidal timestep features and centred PE.
        // Prompt emphasis and stochastic THREE_QUARTER routing are not exposed.
        ggml_tensor* forward(ggml_context* c, ggml_tensor* latents, ggml_tensor* prepared, ggml_tensor* time_features, ggml_tensor* pe, Path path, float query_scale = 1.f, ggml_tensor* suffix_mask = nullptr, ggml_tensor* base_mask = nullptr) {
            GGML_ASSERT(latents->ne[0] == config_.channels && prepared->ne[0] == config_.width);
            GGML_ASSERT(latents->ne[2] == 1 && prepared->ne[2] == 1);
            const auto length = latents->ne[1] + prepared->ne[1];
            for (auto mask : {base_mask, suffix_mask}) {
                if (mask != nullptr) {
                    GGML_ASSERT(mask->ne[0] == length && mask->ne[1] >= length);
                }
            }
            auto image          = project(c, "patch_embed", latents);
            auto x              = ggml_concat(c, image, round_bf16(c, prepared), 1);
            auto time           = project(c, "time_embed.proj_in", time_features);
            time                = project(c, "time_embed.proj_out", round_bf16(c, ggml_silu(c, time)));
            time                = round_bf16(c, ggml_silu(c, time));
            auto prefix         = layers(c, "prefix", config_.prefix_depth, x, time, pe, query_scale, base_mask);
            ggml_tensor* middle = nullptr;
            switch (path) {
                case Path::Full:
                    middle = layers(c, "middle", config_.middle_depth, prefix, time, pe, query_scale, base_mask);
                    break;
                case Path::Drop:
                    middle = ggml_repeat(c, ggml_cast(c, params.at("tail_join.mask_token"), GGML_TYPE_F32), prefix);
                    break;
                default:
                    throw std::runtime_error("Unsupported DFlow path");
            }
            auto scale = project(c, "tail_join.adascale", time);
            auto rows  = round_bf16(c, ggml_mul(c, ggml_concat(c, prefix, middle, 0), ggml_scale_bias(c, scale, 1.f, 1.f)));
            x          = project(c, "tail_join.proj", rows);
            if (path == Path::Drop) {
                auto skip = project(c, "tail_join.dropped_skip_proj", slice_channels(c, rows, 0, config_.width));
                x         = round_bf16(c, ggml_add(c, x, skip));
            }
            // A suffix override includes both the base bias and any caption bias.
            x          = layers(c, "suffix", config_.suffix_depth, x, time, pe, query_scale, suffix_mask != nullptr ? suffix_mask : base_mask);
            x          = ggml_cont(c, ggml_view_2d(c, x, config_.width, latents->ne[1], x->nb[1], 0));
            x          = std::static_pointer_cast<Norm>(blocks.at("final_norm"))->forward(c, x);
            auto mod   = project(c, "final_modulation", time);
            auto shift = slice_channels(c, mod, 0, config_.width);
            scale      = slice_channels(c, mod, config_.width, config_.width);
            x          = round_bf16(c, ggml_add(c, ggml_mul(c, x, ggml_scale_bias(c, scale, 1.f, 1.f)), shift));
            return project(c, "velocity_head", x);
        }
    };
}

#endif
