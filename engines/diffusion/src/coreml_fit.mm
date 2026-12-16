#include "coreml_fit.h"
#include "coreml_utils.h"
#include "model/integrations/flux.hpp"

#include <algorithm>
#include <filesystem>

namespace sd::fit_params {
    namespace fs  = std::filesystem;
    using Modules = std::map<SDBackendModule, ModuleMemory>;
    enum class Layout { Single,
                        Chunks,
                        Either };
    constexpr size_t max_component_bytes = INT64_MAX / 4;

    static bool add_weights(const fs::path& root, size_t& bytes) {
        const auto weights = root / "weights" / "weight.bin";
        if (!fs::is_regular_file(root / "analytics" / "coremldata.bin") || !fs::is_regular_file(root / "coremldata.bin") || !fs::is_regular_file(root / "model.mil") ||
            !fs::is_regular_file(weights)) {
            return false;
        }
        const auto size = fs::file_size(weights);
        if (size == 0 || size > max_component_bytes - bytes) {
            return false;
        }
        bytes += size;
        return true;
    }

    static bool read_weights(const char* path, Layout layout, size_t& bytes) {
        if (!path || !*path) {
            return true;
        }
        if (layout == Layout::Single || (layout == Layout::Either && fs::is_regular_file(fs::path(path) / "coremldata.bin"))) {
            return add_weights(path, bytes);
        }
        const auto parts = sd_coreml::find_chunks(path, "coreml fit");
        return !parts.empty() && std::all_of(parts.begin(), parts.end(), [&](const auto& part) {
            return add_weights(part, bytes);
        });
    }

    static size_t replace_graph(Modules& modules, SDBackendModule id) {
        auto& module           = modules[id];
        const size_t workspace = module.compute_bytes;
        module                 = {};
        module.module          = id;
        module.runtime_on_cpu  = true;
        module.fixed_residency = true;
        return workspace;
    }

    bool CoreMLMemory::read(sd_ctx_params_t params) {
        *this = {};
        @autoreleasepool {
            try {
                if (!params.coreml_diffusion_path || !*params.coreml_diffusion_path) {
                    params.coreml_diffusion_path = params.coreml_unet_path;
                }
                on_demand = flux2_coreml_load_on_demand(params);
                cpu_vae   = params.backend && std::strcmp(params.backend, "vae=cpu") == 0;
                return read_weights(params.coreml_diffusion_path, Layout::Either, denoiser) &&
                       read_weights(params.coreml_te_path, Layout::Chunks, encoder) &&
                       read_weights(params.coreml_tae_decoder_path, Layout::Single, decoder);
            } catch (const std::exception& e) {
                LOG_WARN("Core ML fit: %s", e.what());
                return false;
            }
        }
    }

    bool CoreMLMemory::read_flux_override(const sd_ctx_params_t& params) {
        if (denoiser) {
            return true;
        }
        const char* path = flux_coreml_model_path(nullptr);
        if (!path || !*path) {
            return true;
        }
        auto resolved                  = params;
        resolved.coreml_diffusion_path = path;
        return read(resolved);
    }

    bool CoreMLMemory::active() const {
        return denoiser || encoder || decoder;
    }

    bool CoreMLMemory::apply(SDVersion version, bool tiny_vae, Modules& modules) const {
        if ((denoiser && version != VERSION_FLUX2_KLEIN && !sd_version_is_unet(version)) ||
            (encoder && version != VERSION_FLUX2_KLEIN) || (decoder && !tiny_vae)) {
            return false;
        }
        // A sidecar replaces the GGML parameters. Use its dry graph as a workspace estimate.
        const size_t denoiser_workspace = denoiser ? replace_graph(modules, SDBackendModule::DIFFUSION) : 0;
        const size_t encoder_workspace  = encoder ? replace_graph(modules, SDBackendModule::TE) : 0;
        size_t peak                     = on_demand ? std::max(denoiser + denoiser_workspace, encoder + encoder_workspace)
                                                    : denoiser + encoder + std::max(denoiser_workspace, encoder_workspace);
        auto& vae                       = modules[SDBackendModule::VAE];
        if (denoiser && encoder && decoder) {
            // FLUX.2-klein 512x512, all three sidecars. The GGML graph can be smaller
            // than the observed Core ML workspace, particularly with flash attention.
            // Keep the higher projection for larger shapes. See docs/coreml.md.
            constexpr size_t mib  = 1024 * 1024;
            const size_t resident = on_demand ? std::max(denoiser, encoder) : denoiser + encoder;
            // The planner already charges the VAE workspace separately.
            const size_t pipeline_floor  = (on_demand ? 1536 : 1280) * mib;
            const size_t workspace_floor = pipeline_floor - std::min(pipeline_floor, vae.compute_bytes);
            peak                         = std::max(peak, resident + workspace_floor);
        }
        // The tiny VAE stays available for encoding. Attach the fixed host charge once,
        // outside the graph buffers that the placement planner can time-share or offload.
        vae.module = SDBackendModule::VAE;
        vae.host_bytes += peak + decoder;
        if (cpu_vae) {
            vae.runtime_on_cpu  = true;
            vae.fixed_residency = true;
        }
        LOG_INFO("Core ML fit: denoiser %zu, encoder %zu, decoder %zu, on demand %d, projected host bytes %zu",
                 denoiser, encoder, decoder, on_demand, peak + decoder);
        return true;
    }
}
