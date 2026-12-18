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
#include "runtime/dflow_sampling.h"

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
        : model_path_(denoiser_path(p)), encoder_path_(text(p.llm_path)), tokenizer_path_(text(p.tokenizer)), vae_path_(text(p.vae_path)) {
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
                    !p.control_image.data && !p.ip_adapter_image.data &&
                    p.pm_params.id_images_count == 0 && text(p.pm_params.id_embed_path).empty() &&
                    text(p.pulid_params.id_embedding_path).empty() && !p.hires.enabled && !p.circular_x && !p.circular_y,
                "DFlow currently supports one text-to-image result without image inputs or hires");
        require(text(p.negative_prompt).empty(), "DFlow uses positive-text path-drop guidance; negative prompts are not supported");
        require(p.cache.mode == SD_CACHE_DISABLED, "DFlow caching is not supported");
        require(s.sample_steps > 0 && s.sample_steps <= 1000, "steps must be in 1..1000");
        const auto method    = s.sample_method == SAMPLE_METHOD_COUNT ? EULER_A_SAMPLE_METHOD : s.sample_method;
        const bool er_sde    = method == ER_SDE_SAMPLE_METHOD;
        const auto scheduler = s.scheduler == SCHEDULER_COUNT ? DISCRETE_SCHEDULER : s.scheduler;
        require(method == EULER_A_SAMPLE_METHOD || method == EULER_SAMPLE_METHOD || er_sde, "DFlow supports euler_a, euler and er_sde");
        require(scheduler == DISCRETE_SCHEDULER || scheduler == BETA_SCHEDULER, "DFlow supports discrete (linear) and beta (1.25, 1.25) schedules");
        require(s.custom_sigmas_count == 0 && !s.custom_sigmas && s.flow_shift == INFINITY && s.shifted_timestep == 0 &&
                    text(s.extra_sample_args).empty() && s.guidance.slg.scale == 0,
                "custom schedules, flow-shift, extra-sample-args and SLG are not supported for DFlow");
        const float scale = s.guidance.txt_cfg;
        require(std::isfinite(scale) && scale >= 0, "cfg-scale must be finite and nonnegative (DFlow PDG, recommended 2.5)");
        const float eta = method == EULER_SAMPLE_METHOD ? 0.f : (s.eta == INFINITY ? 1.f : s.eta);
        require(std::isfinite(eta) && eta >= 0.f && eta <= 1.f, "DFlow noise scale (eta) must be in [0,1]");
        require(p.lora_count <= 1 && (p.lora_count == 0 || p.loras), "DFlow supports at most one LoRA adapter");
        std::unique_ptr<LoRA> lora;
        if (p.lora_count) {
            require(!p.loras[0].is_high_noise, "DFlow has no high-noise LoRA stage");
            const auto apply_mode = engine.config_->params.lora_apply_mode;
            require(apply_mode == LORA_APPLY_AUTO || apply_mode == LORA_APPLY_AT_RUNTIME, "DFlow LoRAs must remain unmerged; use auto or at_runtime mode");
            lora = std::make_unique<LoRA>(text(p.loras[0].path), p.loras[0].multiplier);
            LOG_INFO("DFlow: unmerged LoRA (%zu projections, strength %.3f)", lora->size(), p.loras[0].multiplier);
        }
        const auto times   = schedule(s.sample_steps, p.width, p.height, scheduler == BETA_SCHEDULER, er_sde);
        auto solver        = er_sde ? std::make_unique<ERSDE>(times) : nullptr;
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
        auto latent = noise(*initial, tokens);
        {
            LOG_INFO("DFlow: native denoising (%d steps, PDG %.3f)", s.sample_steps, scale);
            auto backend = engine.backend_for(SDBackendModule::DIFFUSION);
            require(backend, "diffusion backend unavailable");
            sd_backend_cpu_set_n_threads(backend, engine.n_threads > 0 ? engine.n_threads : sd_get_num_physical_cores());
            Denoiser denoiser(backend, model_path_, lora.get());
            conditioning         = denoiser.prepare(conditioning);
            const int length     = conditioning.size() / 2304;
            const auto rotations = position_matrices(width, height, length);
            const size_t total = tokens + length, padded = (total + 31) / 32 * 32;
            std::vector<float> register_mask(total * padded, 0.f), empty_mask;
            for (size_t q = 0; q < padded; ++q)
                for (size_t k = total - 3; k < total; ++k)
                    register_mask[q * total + k] = -3.f;
            const int register_stop      = int(std::floor(.3 * double(s.sample_steps - 1) + .5));
            const float main_query_scale = query_scale(p.width, p.height);
            pretty_progress(0, s.sample_steps, 0.f);
            for (int step = 0; step < s.sample_steps; ++step) {
                if (cancelled())
                    return false;
                const auto start = ggml_time_us();
                auto velocity    = denoiser.forward(latent, conditioning, rotations, empty_mask, times[step], false, main_query_scale);
                if (std::abs(scale - 1.f) > 1e-6f) {
                    const auto reference = denoiser.forward(latent, conditioning, rotations, step <= register_stop ? register_mask : empty_mask,
                                                            times[step], true, 1.f);
                    for (size_t i = 0; i < velocity.size(); ++i)
                        velocity[i] = reference[i] + scale * (velocity[i] - reference[i]);
                }
                const double t = times[step], next = times[step + 1];
                if (er_sde) {
                    const auto random = next != 0. && eta != 0.f ? noise(*stochastic, tokens) : std::vector<float>();
                    solver->step(latent, velocity, step, eta, random);
                    pretty_progress(step + 1, s.sample_steps, float(ggml_time_us() - start) / 1e6f);
                    continue;
                }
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
            resolved.sample_params.scheduler          = scheduler;
            resolved.sample_params.eta                = eta;
            auto info                                 = sd::generation_info(resolved);
            info["model"]                             = "DFlow-2B-v0.7";
            info["sample_params"]["guidance"]["mode"] = "path_drop";
            info["rng"]                               = sd_rng_type_name(engine.config_->params.rng_type);
            info["dflow"]                             = {{"schedule", scheduler == BETA_SCHEDULER ? "beta_1_25" : "linear"},
                                                         {"base_log_snr_shift", -.25f},
                                                         {"resolution_shift", true},
                                                         {"timesteps", times},
                                                         {"self_attention_gain", std::log(query_scale(p.width, p.height))},
                                                         {"lora_unmerged", bool(lora)},
                                                         {"lora_projections", lora ? lora->size() : 0}};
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
