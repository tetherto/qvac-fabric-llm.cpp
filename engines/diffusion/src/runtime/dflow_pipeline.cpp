#include "runtime/dflow_pipeline.h"
#include <algorithm>
#include <cstdlib>
#include "core/rng.hpp"
#include "generation_info.h"
#include "model/diffusion/dflow_native.hpp"
#include "model/te/dflow_text.hpp"
#include "model/te/dflow_tokenizer.hpp"
#include "model/vae/dinac3.hpp"
#include "pipeline/diffusion_engine.h"
#include "pipeline/request.h"

namespace DFlowNative {
    static std::string text(const char* value) {
        return value ? value : "";
    }
    static std::string denoiser_path(const sd_ctx_params_t& p) {
        return text(p.diffusion_model_path).empty() ? text(p.model_path) : text(p.diffusion_model_path);
    }
    bool Pipeline::matches(const sd_ctx_params_t& p) {
        const auto path = denoiser_path(p);
        if (std::filesystem::path(path).extension() != ".gguf")
            return false;
        std::vector<TensorStorage> items;
        if (!read_gguf_file(path, items))
            return false;
        for (const auto& item : items)
            if (item.name == "denoiser.patch_embed.weight")
                return true;
        return false;
    }
    Pipeline::Pipeline(const sd_ctx_params_t& p)
        : model_path_(denoiser_path(p)), encoder_path_(text(p.llm_path)), tokenizer_path_(text(p.tokenizer)), vae_path_(text(p.vae_path)), coreml_path_(text(p.coreml_diffusion_path)) {
#ifndef SD_USE_COREML
        require(coreml_path_.empty(), "Core ML prefix models require an SD_COREML build");
#endif
        require(!encoder_path_.empty() && !tokenizer_path_.empty() && !vae_path_.empty(),
                "supply --llm TEXT_ENCODER.safetensors, --tokenizer tokenizer.json and --vae DINAC3.safetensors");
        for (const auto& path : {model_path_, encoder_path_, tokenizer_path_, vae_path_})
            require(std::filesystem::is_regular_file(path), "missing model asset: " + path);
        const auto budget    = text(p.max_vram);
        char* budget_end     = nullptr;
        const bool unlimited = budget.empty() || (std::strtod(budget.c_str(), &budget_end) == 0. && budget_end == budget.c_str() + budget.size());
        require(text(p.params_backend).empty() && text(p.split_mode).empty() && unlimited,
                "native staged execution does not support params-backend, split-mode or max-vram overrides");
        require(p.wtype == SD_TYPE_COUNT && text(p.tensor_type_rules).empty(), "use stored DFlow tensor types");
        require(text(p.model_args).empty(), "DFlow model-args are not supported");
        require(p.linear_scale == 0.f && p.attn_scale == 0.f, "DFlow does not support precision scale overrides");
        require(text(p.control_net_path).empty() && text(p.ip_adapter_path).empty() && text(p.motion_module_path).empty() &&
                    text(p.high_noise_diffusion_model_path).empty() && text(p.uncond_diffusion_model_path).empty() &&
                    text(p.taesd_path).empty() && text(p.photo_maker_path).empty() && text(p.pulid_weights_path).empty(),
                "DFlow currently supports native text-to-image without auxiliary models");
    }
    static std::vector<float> noise(RNG& rng, size_t tokens) {
        const auto planar = rng.randn(uint32_t(tokens * 96));
        std::vector<float> result(planar.size());
        for (size_t n = 0; n < tokens; ++n)
            for (size_t c = 0; c < 96; ++c)
                result[n * 96 + c] = planar[c * tokens + n];
        return result;
    }
    static std::vector<float> schedule(int steps, int width, int height) {
        const float shift = float(std::min(0., -.25 - std::log(double(width) * height / 65536.)));
        std::vector<float> result(steps + 1);
        result[0] = 1.f;
        for (int i = 1; i < steps; ++i) {
            const float t     = float(steps - i) / float(steps);
            const float logit = std::log(t / (1.f - t));
            result[i]         = 1.f / (1.f + std::exp(-(logit - .5f * shift)));
        }
        return result;
    }
    static float query_scale(int width, int height) {
        const double area = double(width) * height;
        double gain       = -.03;
        if (area > 1048576.)
            gain = std::min(0., std::round((gain + .02 * std::log(area / 1048576.) / std::log(2.25)) * 1e12) / 1e12);
        return float(std::exp(double(float(gain))));
    }
    bool Pipeline::generate(StableDiffusionGGML& engine, const sd_img_gen_params_t& p, sd_image_t** images, int* count, std::vector<nlohmann::json>* infos) {
        require(images && count, "missing output arguments");
        const auto& s = p.sample_params;
        require(p.width > 0 && p.height > 0 && p.width % 16 == 0 && p.height % 16 == 0 &&
                    p.width <= 8192 && p.height <= 8192 && int64_t(p.width / 16) * (p.height / 16) <= 8192,
                "image dimensions must be multiples of 16 with at most 8192 latent tokens");
        require(p.batch_count == 1 && !p.init_image.data && !p.mask_image.data && p.ref_images_count == 0 &&
                    !p.control_image.data && !p.ip_adapter_image.data && p.lora_count == 0 &&
                    p.pm_params.id_images_count == 0 && text(p.pm_params.id_embed_path).empty() &&
                    text(p.pulid_params.id_embedding_path).empty() && !p.hires.enabled && !p.circular_x && !p.circular_y,
                "DFlow currently supports one text-to-image result without image inputs, LoRAs or hires");
        require(text(p.negative_prompt).empty(), "DFlow uses positive-text path-drop guidance; negative prompts are not supported");
        require(p.cache.mode == SD_CACHE_DISABLED, "DFlow caching is not supported");
        require(s.sample_steps > 0 && s.sample_steps <= 1000, "steps must be in 1..1000");
        const auto method = s.sample_method == SAMPLE_METHOD_COUNT ? EULER_A_SAMPLE_METHOD : s.sample_method;
        require(method == EULER_A_SAMPLE_METHOD || method == EULER_SAMPLE_METHOD, "DFlow supports euler_a and euler");
        require(s.scheduler == SCHEDULER_COUNT || s.scheduler == DISCRETE_SCHEDULER, "DFlow supports the discrete linear schedule");
        require(s.custom_sigmas_count == 0 && !s.custom_sigmas && s.flow_shift == INFINITY && s.shifted_timestep == 0 &&
                    text(s.extra_sample_args).empty() && s.guidance.slg.scale == 0,
                "custom schedules, flow-shift, extra-sample-args and SLG are not supported for DFlow");
        const float scale = s.guidance.txt_cfg;
        require(std::isfinite(scale) && scale >= 0, "cfg-scale must be finite and nonnegative (DFlow PDG, recommended 2.5)");
        const float eta = method == EULER_SAMPLE_METHOD ? 0.f : (s.eta == INFINITY ? 1.f : s.eta);
        require(std::isfinite(eta) && eta >= 0.f && eta <= 1.f, "Euler ancestral eta must be in [0,1]");
        const int64_t seed = sd::pipeline::resolve_seed(p.seed);
        const int width = p.width / 16, height = p.height / 16;
        const size_t tokens = size_t(width) * height;
        auto cancelled      = [&] { return engine.get_cancel_flag() != SD_CANCEL_RESET; };
        engine.reset_cancel_flag();
        std::vector<float> conditioning;
        {
            LOG_INFO("DFlow: native text encoder and adapter");
            auto backend = engine.backend_for(SDBackendModule::TE);
            require(backend, "text backend unavailable");
            sd_backend_cpu_set_n_threads(backend, engine.n_threads > 0 ? engine.n_threads : sd_get_num_physical_cores());
            TextEncoder encoder(backend, encoder_path_, model_path_);
            conditioning = text(p.prompt).empty() ? encoder.unconditional() : encoder.encode(tokenize(text(p.prompt), tokenizer_path_));
        }
        if (cancelled())
            return false;
        auto initial    = engine.rng->clone();
        auto stochastic = engine.sampler_rng->clone();
        initial->manual_seed(seed);
        stochastic->manual_seed(seed);
        auto latent      = noise(*initial, tokens);
        const auto times = schedule(s.sample_steps, p.width, p.height);
        {
            LOG_INFO("DFlow: native denoising (%d steps, PDG %.3f)", s.sample_steps, scale);
            auto backend = engine.backend_for(SDBackendModule::DIFFUSION);
            require(backend, "diffusion backend unavailable");
            sd_backend_cpu_set_n_threads(backend, engine.n_threads > 0 ? engine.n_threads : sd_get_num_physical_cores());
            Denoiser denoiser(backend, model_path_);
            conditioning         = denoiser.prepare(conditioning);
            const int length     = conditioning.size() / 2304;
            const auto rotations = position_matrices(width, height, length);
#ifdef SD_USE_COREML
            if (!coreml_path_.empty())
                denoiser.enable_coreml(coreml_path_, tokens + length);
#endif
            std::vector<ggml_fp16_t> register_bias(tokens + length, ggml_fp32_to_fp16(0.f)), empty_bias;
            std::fill(register_bias.end() - 3, register_bias.end(), ggml_fp32_to_fp16(-3.f));
            const int register_stop      = int(std::floor(.3 * double(s.sample_steps - 1) + .5));
            const float main_query_scale = query_scale(p.width, p.height);
            pretty_progress(0, s.sample_steps, 0.f);
            for (int step = 0; step < s.sample_steps; ++step) {
                if (cancelled())
                    return false;
                const auto start = ggml_time_us();
                auto velocity    = denoiser.forward(latent, conditioning, rotations, empty_bias, times[step], false, main_query_scale);
                if (std::abs(scale - 1.f) > 1e-6f) {
                    const auto reference = denoiser.forward(latent, conditioning, rotations, step <= register_stop ? register_bias : empty_bias,
                                                            times[step], true, 1.f);
                    for (size_t i = 0; i < velocity.size(); ++i)
                        velocity[i] = reference[i] + scale * (velocity[i] - reference[i]);
                }
                const double t = times[step], next = times[step + 1];
                double fresh = 0., kept = next;
                if (next != 0. && eta != 0.f) {
                    const double ratio = ((1. - t) * next) / ((1. - next) * t);
                    fresh              = eta * next * std::sqrt(std::max(0., 1. - ratio * ratio));
                    kept               = std::sqrt(std::max(0., next * next - fresh * fresh));
                }
                const auto random = fresh != 0. ? noise(*stochastic, tokens) : std::vector<float>();
                for (size_t i = 0; i < latent.size(); ++i) {
                    const float clean   = latent[i] - float(t) * velocity[i];
                    const float implied = latent[i] + float(1. - t) * velocity[i];
                    latent[i]           = next == 0. ? clean : float(1. - next) * clean + float(kept) * implied + (fresh != 0. ? float(fresh) * random[i] : 0.f);
                    require(std::isfinite(latent[i]), "non-finite sampling state");
                }
                pretty_progress(step + 1, s.sample_steps, float(ggml_time_us() - start) / 1e6f);
            }
        }
        if (cancelled())
            return false;
        std::vector<float> rgb;
        {
            LOG_INFO("DFlow: native tiled dinac3 decode");
            auto backend = engine.backend_for(SDBackendModule::VAE);
            require(backend, "VAE backend unavailable");
            sd_backend_cpu_set_n_threads(backend, engine.n_threads > 0 ? engine.n_threads : sd_get_num_physical_cores());
            Dinac3Decoder decoder(backend, vae_path_);
            rgb = decoder.decode(latent, width, height);
        }
        if (cancelled())
            return false;
        auto pixels = std::unique_ptr<uint8_t, decltype(&std::free)>(static_cast<uint8_t*>(std::malloc(rgb.size())), std::free);
        require(bool(pixels), "image allocation failed");
        for (size_t i = 0; i < rgb.size(); ++i)
            pixels.get()[i] = uint8_t(std::clamp((rgb[i] + 1.f) * 127.5f, 0.f, 255.f));
        if (infos) {
            auto resolved                             = p;
            resolved.seed                             = seed;
            resolved.sample_params.sample_method      = method;
            resolved.sample_params.scheduler          = DISCRETE_SCHEDULER;
            resolved.sample_params.eta                = eta;
            auto info                                 = sd::generation_info(resolved);
            info["model"]                             = "DFlow-2B-v0.7";
            info["sample_params"]["guidance"]["mode"] = "path_drop";
            info["rng"]                               = sd_rng_type_name(engine.config_->params.rng_type);
            info["models"]                            = {{"diffusion_model", std::filesystem::path(model_path_).filename().string()},
                                                         {"llm", std::filesystem::path(encoder_path_).filename().string()},
                                                         {"vae", std::filesystem::path(vae_path_).filename().string()}};
            infos->push_back(std::move(info));
        }
        auto result = static_cast<sd_image_t*>(std::calloc(1, sizeof(sd_image_t)));
        require(result, "image result allocation failed");
        *result = {uint32_t(p.width), uint32_t(p.height), 3, pixels.release()};
        *images = result;
        *count  = 1;
        return true;
    }
}
