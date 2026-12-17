#include <cstdlib>
#include <cstring>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#include "conditioning/conditioner.hpp"
#include "model/diffusion/flux_coreml_runner.h"
#include "model/integrations/flux.hpp"
#include "model_definition.h"
#include "pipeline/model_builders.h"

const char* flux_coreml_model_path(const char* path) {
    return path && path[0] != '\0' ? path : std::getenv("SDCPP_FLUX2_COREML_MODEL");
}

bool flux2_coreml_load_on_demand([[maybe_unused]] const sd_ctx_params_t& params) {
    const char* override_value = std::getenv("SD_COREML_LOAD_ON_DEMAND");
    if (override_value != nullptr && override_value[0] != '\0') {
        return std::strcmp(override_value, "1") == 0;
    }
#if defined(__APPLE__) && TARGET_OS_IOS && !TARGET_OS_SIMULATOR
    const char* denoiser_path = flux_coreml_model_path(params.coreml_diffusion_path);
    return denoiser_path && denoiser_path[0] && params.coreml_te_path && params.coreml_te_path[0];
#else
    return false;
#endif
}

static bool build_flux2(const sd::model_builders::Context& ctx, const TokenizerConfig& tokenizers, sd::model_builders::CoreRunners& result) {
    const auto* sd_ctx_params      = &ctx.params;
    const auto& tensor_storage_map = ctx.tensor_storage_map;
    const auto version             = ctx.version;
    const auto& weight_manager     = ctx.weight_manager;
    const bool load_on_demand      = !ctx.flux2_ggml_fallback && flux2_coreml_load_on_demand(*sd_ctx_params);
    bool is_chroma                 = false;
    result.conditioner             = std::make_shared<LLMEmbedder>(ctx.backends.runtime_backend(SDBackendModule::TE),
                                                                   tensor_storage_map,
                                                                   version,
                                                                   "",
                                                                   false,
                                                                   weight_manager,
                                                                   tokenizers,
                                                                   sd_ctx_params->coreml_te_path,
                                                                   load_on_demand);
    const auto backend             = ctx.backends.runtime_backend(SDBackendModule::DIFFUSION);
    if (ctx.flux2_ggml_fallback) {
        result.diffusion = std::make_shared<Flux::FluxRunner>(
            backend, tensor_storage_map, "model.diffusion_model", version, weight_manager, sd_ctx_params->model_args);
        return true;
    }
    result.diffusion               = std::make_shared<FluxCoreMLRunner>(backend,
                                                                        tensor_storage_map,
                                                                        "model.diffusion_model",
                                                                        version,
                                                                        weight_manager,
                                                                        sd_ctx_params->model_args,
                                                                        sd_ctx_params->coreml_diffusion_path,
                                                                        load_on_demand);
    return true;
}

const std::vector<ModelDefinition>& flux2_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        std::vector<ModelDefinition> result;
        {
            ModelDefinition definition;
            definition.version                          = VERSION_FLUX2;
            definition.geometry                         = {1, 128, 3};
            definition.ref_image_preset                 = "flux2";
            definition.name                             = "Flux.2";
            definition.traits.is_dit                    = true;
            definition.traits.vae_kind                  = ModelVAEKind::FLUX2;
            definition.sampling                         = {FLUX_FLOW_PRED, 1.0f};
            definition.sampling.default_sample_method   = EULER_SAMPLE_METHOD;
            definition.sampling.default_scheduler       = FLUX2_SCHEDULER;
            definition.build                            = build_flux2;
            definition.sampling.flow_shift_from_weights = flux_guidance_flow_shift;
            result.push_back(std::move(definition));
        }
        {
            ModelDefinition definition;
            definition.version                          = VERSION_FLUX2_KLEIN;
            definition.geometry                         = {1, 128, 3};
            definition.ref_image_preset                 = "flux2";
            definition.name                             = "Flux.2 klein";
            definition.traits.is_dit                    = true;
            definition.traits.vae_kind                  = ModelVAEKind::FLUX2;
            definition.sampling                         = {FLUX_FLOW_PRED, 1.0f};
            definition.sampling.default_sample_method   = EULER_SAMPLE_METHOD;
            definition.sampling.default_scheduler       = FLUX2_SCHEDULER;
            definition.build                            = build_flux2;
            definition.sampling.flow_shift_from_weights = flux_guidance_flow_shift;
            result.push_back(std::move(definition));
        }
        {
            ModelDefinition definition;
            definition.version                        = VERSION_SEFI_IMAGE;
            definition.geometry                       = {1, 144, 3};
            definition.ref_image_preset               = "flux2";
            definition.name                           = "SeFi-Image";
            definition.traits.is_dit                  = true;
            definition.traits.vae_kind                = ModelVAEKind::FLUX2;
            definition.sampling                       = {SEFI_FLOW_PRED, INFINITY};
            definition.sampling.default_sample_method = EULER_SAMPLE_METHOD;
            definition.sampling.default_scheduler     = DISCRETE_SCHEDULER;
            definition.build                          = build_flux2;
            result.push_back(std::move(definition));
        }
        return result;
    }();
    return definitions;
}
