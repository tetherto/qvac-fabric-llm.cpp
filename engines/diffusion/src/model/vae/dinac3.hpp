#ifndef __SD_MODEL_VAE_DINAC3_HPP__
#define __SD_MODEL_VAE_DINAC3_HPP__

#include <algorithm>
#include <array>
#include "model/common/dflow_native.hpp"

namespace DFlowNative {
    using ChannelLastPhases = std::array<ggml_tensor*, 4>;

    inline ggml_tensor* interleave_columns(ggml_context* c, ggml_tensor* even, ggml_tensor* odd) {
        return ggml_reshape_3d(c, ggml_concat(c, even, odd, 0), even->ne[0], 2 * even->ne[1], even->ne[2]);
    }
    inline ggml_tensor* interleave_rows(ggml_context* c, ggml_tensor* even, ggml_tensor* odd) {
        const int64_t row = even->ne[0] * even->ne[1];
        auto stacked      = ggml_concat(c, ggml_reshape_2d(c, even, row, even->ne[2]), ggml_reshape_2d(c, odd, row, odd->ne[2]), 0);
        return ggml_reshape_3d(c, stacked, even->ne[0], even->ne[1], 2 * even->ne[2]);
    }
    inline ggml_tensor* interleave_channel_last_phases(ggml_context* c, const ChannelLastPhases& phases) {
        return interleave_rows(c, interleave_columns(c, phases[0], phases[1]), interleave_columns(c, phases[2], phases[3]));
    }

    class Dinac3Decoder {
        Weights weights_;
        ggml_context* folded_context_        = nullptr;
        ggml_backend_buffer_t folded_buffer_ = nullptr;
        std::map<std::string, ggml_tensor*> folded_;
        bool phase_convolution_        = false;
        bool channel_last_convolution_ = false;

        static constexpr int phase_kernel_size_ = 2;
        static constexpr const char* metal_registration_   = "MTL";
        static constexpr const char* hexagon_registration_ = "HTP";

        static bool is_registered_as(ggml_backend_reg_t registration, const char* name) {
            return registration && std::strcmp(ggml_backend_reg_name(registration), name) == 0;
        }

        ggml_tensor* rms(ggml_context* c, ggml_tensor* x, const std::string& name) {
            return bf16(c, ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), f32(c, weights_.shape(name + ".weight", {x->ne[0]}))));
        }
        ggml_tensor* linear_layer(ggml_context* c, ggml_tensor* x, const std::string& name, int64_t output, bool bias) {
            auto w = weights_.shape(name + ".weight", {x->ne[0], output});
            return linear(c, x, w, bias ? weights_.shape(name + ".bias", {output}) : nullptr);
        }
        ggml_tensor* channel_norm(ggml_context* c, ggml_tensor* x, const std::string& name, bool affine) {
            auto square  = bf16(c, ggml_sqr(c, x));
            auto mean    = ggml_mean(c, square);
            auto inverse = bf16(c, ggml_div(c, ggml_scale_bias(c, mean, 0.f, 1.f), ggml_sqrt(c, ggml_scale_bias(c, mean, 1.f, 1e-6f))));
            auto y       = bf16(c, ggml_mul(c, x, inverse));
            if (affine) {
                y = bf16(c, ggml_mul(c, y, f32(c, weights_.shape(name + ".weight", {x->ne[0]}))));
                y = bf16(c, ggml_add(c, y, f32(c, weights_.shape(name + ".bias", {x->ne[0]}))));
            }
            return y;
        }
        ggml_tensor* pointwise(ggml_context* c, ggml_tensor* x, const std::string& name, int64_t output) {
            auto w = weights_.shape(name + ".weight", {1, 1, x->ne[0], output});
            auto y = linear(c, ggml_reshape_2d(c, x, x->ne[0], x->ne[1] * x->ne[2]),
                            ggml_reshape_2d(c, w, x->ne[0], output), weights_.shape(name + ".bias", {output}));
            return ggml_reshape_3d(c, y, output, x->ne[1], x->ne[2]);
        }
        ggml_tensor* spatial_layout(ggml_context* c, ggml_tensor* x) {
            auto spatial = ggml_permute(c, x, 2, 0, 1, 3);
            return channel_last_convolution_ ? spatial : ggml_cont(c, spatial);
        }
        ggml_tensor* padded_convolution(ggml_context* c, ggml_tensor* kernel, ggml_tensor* spatial) {
            if (channel_last_convolution_)
                return ggml_conv_2d_direct(c, kernel, spatial, 1, 1, 1, 1, 1, 1);
            return ggml_conv_2d(c, kernel, spatial, 1, 1, 1, 1, 1, 1);
        }
        ggml_tensor* convolution(ggml_context* c, ggml_tensor* x, const std::string& name, int64_t output) {
            auto w = weights_.shape(name + ".weight", {3, 3, x->ne[0], output});
            auto y = padded_convolution(c, ggml_cast(c, f32(c, w), GGML_TYPE_F16), spatial_layout(c, x));
            y            = ggml_add(c, y, ggml_reshape_3d(c, f32(c, weights_.shape(name + ".bias", {output})), 1, 1, output));
            return bf16(c, ggml_cont(c, ggml_permute(c, y, 1, 2, 0, 3)));
        }
        ggml_tensor* phase_kernel(ggml_context* c, ggml_tensor* kernel, int phase, int64_t channels) {
            const int64_t elements = phase_kernel_size_ * phase_kernel_size_ * channels * channels;
            return ggml_reshape_4d(c, ggml_view_1d(c, kernel, elements, phase * elements * sizeof(ggml_fp16_t)),
                                   phase_kernel_size_, phase_kernel_size_, channels, channels);
        }
        ggml_tensor* channel_last_phase(ggml_context* c, ggml_tensor* spatial, ggml_tensor* kernel, int phase) {
            const int64_t width = spatial->ne[0], height = spatial->ne[1], channels = spatial->ne[2];
            auto part    = padded_convolution(c, phase_kernel(c, kernel, phase, channels), spatial);
            auto cropped = ggml_view_3d(c, part, width, height, channels, part->nb[1], part->nb[2],
                                        (phase % 2) * part->nb[0] + (phase / 2) * part->nb[1]);
            return ggml_cont(c, ggml_permute(c, cropped, 1, 2, 0, 3));
        }
        ggml_tensor* upsample_channel_last(ggml_context* c, ggml_tensor* spatial, const std::string& name) {
            auto kernel = folded_.at(name);
            const ChannelLastPhases phases = {channel_last_phase(c, spatial, kernel, 0), channel_last_phase(c, spatial, kernel, 1),
                                              channel_last_phase(c, spatial, kernel, 2), channel_last_phase(c, spatial, kernel, 3)};
            auto bias = f32(c, weights_.shape(name + ".conv.bias", {spatial->ne[2]}));
            return bf16(c, ggml_add(c, interleave_channel_last_phases(c, phases), bias));
        }
        ggml_tensor* upsample(ggml_context* c, ggml_tensor* x, const std::string& name) {
            const int64_t channels = x->ne[0], width = x->ne[1] * 2, height = x->ne[2] * 2;
            auto spatial = spatial_layout(c, x);
            if (channel_last_convolution_)
                return upsample_channel_last(c, spatial, name);
            ggml_tensor* y;
            if (phase_convolution_) {
                std::array<ggml_tensor*, 4> phases;
                auto kernel = folded_.at(name);
                for (int phase = 0; phase < 4; ++phase) {
                    auto w        = ggml_reshape_4d(c, ggml_view_1d(c, kernel, 4 * channels * channels, phase * 4 * channels * channels * sizeof(ggml_fp16_t)),
                                                    2, 2, channels, channels);
                    auto part     = ggml_conv_2d(c, w, spatial, 1, 1, 1, 1, 1, 1);
                    phases[phase] = ggml_cont(c, ggml_view_3d(c, part, width / 2, height / 2, channels,
                                                              part->nb[1], part->nb[2],
                                                              (phase % 2) * part->nb[0] + (phase / 2) * part->nb[1]));
                }
                auto row = [&](int phase) {
                    auto a = ggml_reshape_4d(c, phases[phase], 1, width / 2, height / 2, channels);
                    auto b = ggml_reshape_4d(c, phases[phase + 1], 1, width / 2, height / 2, channels);
                    return ggml_reshape_4d(c, ggml_concat(c, a, b, 0), width, 1, height / 2, channels);
                };
                y = ggml_reshape_3d(c, ggml_concat(c, row(0), row(2), 1), width, height, channels);
            } else {
                y = ggml_conv_transpose_2d_p0(c, folded_.at(name), spatial, 2);
                y = ggml_cont(c, ggml_view_3d(c, y, width, height, channels, y->nb[1], y->nb[2], y->nb[0] + y->nb[1]));
            }
            y = ggml_add(c, y, ggml_reshape_3d(c, f32(c, weights_.shape(name + ".conv.bias", {channels})), 1, 1, channels));
            return bf16(c, ggml_cont(c, ggml_permute(c, y, 1, 2, 0, 3)));
        }
        std::vector<float> trunk(const std::vector<float>& latents, int width, int height) {
            const int64_t tokens = int64_t(width) * height;
            Graph graph;
            auto c      = graph.c;
            auto x      = graph.input({96, tokens}, latents.data());
            auto mean   = f32(c, weights_.shape("latent_mean", {96}));
            auto stddev = ggml_sqrt(c, ggml_scale_bias(c, f32(c, weights_.shape("latent_var", {96})), 1.f, 0.0001f));
            x           = ggml_add(c, ggml_mul(c, x, stddev), mean);
            auto w      = weights_.shape("decoder.latent_up.weight", {1, 1, 96, 1152});
            x           = linear(c, x, ggml_reshape_2d(c, w, 96, 1152), weights_.shape("decoder.latent_up.bias", {1152}));
            std::vector<float> rotations(tokens * 32 * 4);
            for (int64_t n = 0; n < tokens; ++n)
                for (int pair = 0; pair < 32; ++pair) {
                    const int axis       = pair / 16;
                    const float position = axis == 0 ? float(n / width) : float(n % width);
                    const float angle    = position / std::pow(10000.f, float(2 * (pair % 16)) / 32.f);
                    auto r               = &rotations[(n * 32 + pair) * 4];
                    r[0] = r[3] = std::cos(angle);
                    r[1]        = -std::sin(angle);
                    r[2]        = std::sin(angle);
                }
            auto pe = graph.input({2, 2, 32, tokens}, rotations.data());
            for (int layer = 0; layer < 4; ++layer) {
                const auto name = "decoder.trunk." + std::to_string(layer) + ".";
                auto h          = rms(c, x, name + "attn_norm1");
                auto qkv        = linear_layer(c, h, name + "attn.qkv", 3456, false);
                auto split      = [&](int index) {
                    return ggml_reshape_3d(c, ggml_cont(c, ggml_view_2d(c, qkv, 1152, tokens, qkv->nb[1], index * 1152 * sizeof(float))), 64, 18, tokens);
                };
                auto q = bf16(c, ggml_rope_flux(c, rms(c, split(0), name + "attn.q_norm"), pe));
                auto k = ggml_cast(c, bf16(c, ggml_rope_flux(c, rms(c, split(1), name + "attn.k_norm"), pe)), GGML_TYPE_F16);
                auto v = ggml_cast(c, ggml_rope_flux(c, split(2), nullptr), GGML_TYPE_F16);
                auto a = ggml_flash_attn_ext(c, q, k, v, nullptr, 1.f / 8.f, 0.f, 0.f);
                ggml_ext_set_acc_precision(a, GGML_PREC_F32);
                h = linear_layer(c, ggml_reshape_2d(c, bf16(c, a), 1152, tokens), name + "attn.proj_out", 1152, false);
                x = bf16(c, ggml_add(c, x, rms(c, h, name + "attn_norm2")));
                h = rms(c, x, name + "mlp_norm1");
                h = bf16(c, ggml_gelu_erf(c, linear_layer(c, h, name + "mlp.up", 4608, true)));
                h = linear_layer(c, h, name + "mlp.down", 1152, true);
                x = bf16(c, ggml_add(c, x, rms(c, h, name + "mlp_norm2")));
            }
            return graph.compute(weights_.backend, x);
        }
        std::vector<float> head(const std::vector<float>& features, int width, int height) {
            Graph graph;
            auto c                   = graph.c;
            const std::string prefix = "decoder.conv_up_head.";
            auto x                   = graph.input({1152, width, height}, features.data());
            x                        = pointwise(c, channel_norm(c, x, prefix + "handoff_norm", false), prefix + "handoff_proj", 512);
            x                        = upsample(c, x, prefix + "handoff_upsample");
            const int channels[]     = {256, 256, 128, 128};
            for (int i = 0; i < 12; ++i) {
                const auto name = prefix + "blocks." + std::to_string(i) + ".";
                auto h          = bf16(c, ggml_silu(c, channel_norm(c, x, name + "norm1", true)));
                h               = convolution(c, h, name + "conv1", channels[i / 3]);
                h               = bf16(c, ggml_silu(c, channel_norm(c, h, name + "norm2", true)));
                h               = convolution(c, h, name + "conv2", channels[i / 3]);
                auto skip       = x->ne[0] == h->ne[0] ? x : pointwise(c, x, name + "shortcut", h->ne[0]);
                x               = bf16(c, ggml_add(c, skip, h));
                if (i % 3 == 2 && i / 3 < 3)
                    x = upsample(c, x, prefix + "upsamples." + std::to_string(i / 3));
            }
            return graph.compute(weights_.backend, convolution(c, bf16(c, ggml_silu(c, channel_norm(c, x, prefix + "out_norm", true))), prefix + "out_proj", 3));
        }

    public:
        Dinac3Decoder(ggml_backend_t backend, const std::string& path) : weights_(backend) {
            auto device        = ggml_backend_get_device(backend);
            auto registration  = device ? ggml_backend_dev_backend_reg(device) : nullptr;
            channel_last_convolution_ = is_registered_as(registration, hexagon_registration_);
            phase_convolution_        = channel_last_convolution_ || is_registered_as(registration, metal_registration_);
            try {
                weights_.load({{path, "", "decoder."}, {path, "", "latent_mean"}, {path, "", "latent_var"}});
                folded_context_ = ggml_init({ggml_tensor_overhead() * 8, nullptr, true});
                require(folded_context_, "upsampling parameter context allocation failed");
                const int channels[] = {512, 256, 256, 128};
                std::array<std::vector<ggml_fp16_t>, 4> kernels;
                const int fold[4][3] = {{0, 0, 1}, {0, 1, 1}, {1, 1, 0}, {1, 0, 0}};
                for (int i = 0; i < 4; ++i) {
                    const auto name = std::string("decoder.conv_up_head.") + (i == 0 ? "handoff_upsample" : "upsamples." + std::to_string(i - 1));
                    const int n     = channels[i];
                    auto source     = weights_.shape(name + ".conv.weight", {3, 3, n, n});
                    require(source->type == GGML_TYPE_F32, "upsampling kernel must be stored as F32");
                    std::vector<float> values(9 * n * n);
                    ggml_backend_tensor_get(source, values.data(), 0, values.size() * sizeof(float));
                    kernels[i].resize(16 * n * n);
                    for (int in = 0; in < n; ++in)
                        for (int out = 0; out < n; ++out)
                            for (int y = 0; y < 4; ++y)
                                for (int x = 0; x < 4; ++x) {
                                    float value = 0;
                                    for (int ky = 0; ky < 3; ++ky)
                                        for (int kx = 0; kx < 3; ++kx)
                                            value += float(fold[y][ky] * fold[x][kx]) * values[((out * n + in) * 3 + ky) * 3 + kx];
                                    const ggml_bf16_t rounded                    = ggml_fp32_to_bf16(value);
                                    kernels[i][((in * n + out) * 4 + y) * 4 + x] = ggml_fp32_to_fp16(ggml_bf16_to_fp32(rounded));
                                }
                    if (phase_convolution_) {
                        // Keep the rounded folded kernel; four spatial phases use the backend's matrix convolution.
                        auto original = kernels[i];
                        for (int phase = 0; phase < 4; ++phase)
                            for (int out = 0; out < n; ++out)
                                for (int in = 0; in < n; ++in)
                                    for (int y = 0; y < 2; ++y)
                                        for (int x = 0; x < 2; ++x)
                                            kernels[i][(((phase * n + out) * n + in) * 2 + y) * 2 + x] =
                                                original[((in * n + out) * 4 + 3 - phase / 2 - 2 * y) * 4 + 3 - phase % 2 - 2 * x];
                    }
                    folded_[name] = ggml_new_tensor_4d(folded_context_, GGML_TYPE_F16, 4, 4, n, n);
                }
                folded_buffer_ = ggml_backend_alloc_ctx_tensors(folded_context_, backend);
                require(folded_buffer_, "upsampling parameter allocation failed");
                // Map iteration is not the architecture order; upload each named tensor explicitly.
                for (int level = 0; level < 4; ++level) {
                    const auto name = std::string("decoder.conv_up_head.") + (level == 0 ? "handoff_upsample" : "upsamples." + std::to_string(level - 1));
                    ggml_backend_tensor_set(folded_.at(name), kernels[level].data(), 0, kernels[level].size() * sizeof(ggml_fp16_t));
                }
            } catch (...) {
                if (folded_buffer_)
                    ggml_backend_buffer_free(folded_buffer_);
                if (folded_context_)
                    ggml_free(folded_context_);
                throw;
            }
        }
        ~Dinac3Decoder() {
            if (folded_buffer_)
                ggml_backend_buffer_free(folded_buffer_);
            if (folded_context_)
                ggml_free(folded_context_);
        }
        std::vector<float> decode(const std::vector<float>& latents, int width, int height) {
            require(width > 0 && height > 0 && width <= 512 && height <= 512 && int64_t(width) * height <= 8192,
                    "invalid VAE latent dimensions");
            require(latents.size() == size_t(width) * height * 96, "VAE latent size mismatch");
            auto features = trunk(latents, width, height);
            std::vector<float> rgb(size_t(width) * height * 256 * 3);
            constexpr int tile = 24, halo = 9;
            auto origin = [](int at, int size) { return std::min(std::max(0, at - halo), std::max(0, size - tile - 2 * halo)); };
            // Adjacent output tiles can share the same clipped input patch at image borders.
            for (int y = 0, next_y; y < height; y = next_y) {
                const int sy = origin(y, height);
                for (next_y = y + tile; next_y < height && origin(next_y, height) == sy; next_y += tile) {
                }
                for (int x = 0, next_x; x < width; x = next_x) {
                    const int sh = std::min(height, tile + 2 * halo), sw = std::min(width, tile + 2 * halo);
                    const int sx = origin(x, width);
                    for (next_x = x + tile; next_x < width && origin(next_x, width) == sx; next_x += tile) {
                    }
                    std::vector<float> patch(size_t(sw) * sh * 1152);
                    for (int row = 0; row < sh; ++row)
                        std::copy_n(features.data() + ((sy + row) * width + sx) * 1152, sw * 1152, patch.data() + row * sw * 1152);
                    const auto decoded = head(patch, sw, sh);
                    const int rows = (std::min(next_y, height) - y) * 16, columns = (std::min(next_x, width) - x) * 16;
                    for (int row = 0; row < rows; ++row)
                        std::copy_n(decoded.data() + (((y - sy) * 16 + row) * sw * 16 + (x - sx) * 16) * 3,
                                    columns * 3, rgb.data() + ((y * 16 + row) * width * 16 + x * 16) * 3);
                }
            }
            return rgb;
        }
    };
}
#endif
