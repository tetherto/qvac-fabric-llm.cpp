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

    // Registry fit stubs have file lengths but no executable metadata. The
    // catalog's component list must describe every chunk, including the last.
    static bool matches_catalog(NSURL* manifest, const std::vector<std::string>& parts) {
        NSData* data = [NSData dataWithContentsOfURL:manifest];
        id set = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
        if (![set isKindOfClass:NSDictionary.class] || ![set[@"files"] isKindOfClass:NSArray.class])
            return false;
        NSMutableDictionary<NSString*, NSNumber*>* sizes = [NSMutableDictionary dictionary];
        for (id file in set[@"files"]) {
            if (![file isKindOfClass:NSDictionary.class] || ![file[@"key"] isKindOfClass:NSString.class] ||
                ![file[@"expectedSize"] isKindOfClass:NSNumber.class])
                return false;
            NSString* key = file[@"key"];
            if ([key hasSuffix:@"/weights/weight.bin"]) {
                if (sizes[key] != nil)
                    return false;
                sizes[key] = file[@"expectedSize"];
            }
        }
        if (sizes.count != parts.size())
            return false;
        for (const auto& part : parts) {
            NSString* key = [@(part.c_str()).lastPathComponent stringByAppendingString:@"/weights/weight.bin"];
            std::error_code error;
            const auto size = fs::file_size(fs::path(part) / "weights/weight.bin", error);
            if (error || sizes[key] == nil || [sizes[key] unsignedLongLongValue] != size)
                return false;
        }
        return true;
    }

    static bool has_flux_output(MLModelDescription* description) {
        MLFeatureDescription* output = description.outputDescriptionsByName[@"output"];
        return output && output.type == MLFeatureTypeMultiArray;
    }

    static bool complete_flux_export(const std::vector<std::string>& parts) {
        NSURL* last = [NSURL fileURLWithPath:@(parts.back().c_str())];
        NSURL* manifest = [last.URLByDeletingLastPathComponent URLByAppendingPathComponent:@".coreml-bundle.json"];
        if ([NSFileManager.defaultManager fileExistsAtPath:manifest.path])
            return matches_catalog(manifest, parts);
        // Contiguous numbering alone cannot detect a missing trailing chunk.
        if (@available(macOS 15.0, iOS 18.0, *)) {
            const auto functions = sd_coreml::list_functions(last);
            if (!functions.empty()) {
                return std::all_of(functions.begin(), functions.end(), [](const auto& function) {
                    return has_flux_output(function.description);
                });
            }
            MLModelAsset* asset = [MLModelAsset modelAssetWithURL:last error:nil];
            if (!asset)
                return false;
            __block bool valid = false;
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            [asset modelDescriptionWithCompletionHandler:^(MLModelDescription* description, NSError*) {
                valid = has_flux_output(description);
                dispatch_semaphore_signal(done);
            }];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            return valid;
        }
        return false;
    }

    static bool read_weights(const char* path, Layout layout, size_t& bytes, std::vector<std::string>* chunks = nullptr) {
        if (!path || !*path) {
            return true;
        }
        if (layout == Layout::Single || (layout == Layout::Either && fs::is_regular_file(fs::path(path) / "coremldata.bin"))) {
            return add_weights(path, bytes);
        }
        auto parts = sd_coreml::find_chunks(path, "coreml fit");
        if (parts.empty())
            return false;
        for (const auto& part : parts) {
            if (!add_weights(part, bytes))
                return false;
        }
        if (chunks)
            *chunks = std::move(parts);
        return true;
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
                cpu_only  = params.preferred_gpu_backend == SD_BACKEND_PREF_CPU;
                cpu_vae   = params.backend && std::strcmp(params.backend, "vae=cpu") == 0;
                return read_weights(params.coreml_diffusion_path, Layout::Either, denoiser, &denoiser_chunks) &&
                       read_weights(params.coreml_te_path, Layout::Chunks, encoder) &&
                       read_weights(params.coreml_tae_decoder_path, Layout::Single, decoder);
            } catch (const std::exception& e) {
                LOG_WARN("Core ML fit: %s", e.what());
                return false;
            }
        }
    }

    bool CoreMLMemory::resolve_flux(const sd_ctx_params_t& params) {
        if (!denoiser) {
            auto resolved                  = params;
            resolved.coreml_diffusion_path = flux_coreml_model_path(nullptr);
            if (resolved.coreml_diffusion_path && *resolved.coreml_diffusion_path && !read(resolved))
                return false;
        }
        @autoreleasepool {
            return denoiser_chunks.empty() || complete_flux_export(denoiser_chunks);
        }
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
            // Only credit workspace guaranteed to remain after placement.
            const size_t pipeline_floor  = (on_demand ? 1536 : 1280) * mib;
            const size_t workspace       = !cpu_only && !cpu_vae && vae.compute_bytes_tiled > 0
                                               ? std::min(vae.compute_bytes, vae.compute_bytes_tiled)
                                               : vae.compute_bytes;
            const size_t workspace_floor = pipeline_floor - std::min(pipeline_floor, workspace);
            peak                         = std::max(peak, resident + workspace_floor);
        }
        // The tiny VAE stays available for encoding. Attach the fixed host charge once,
        // outside the graph buffers that the placement planner can time-share or offload.
        vae.module = SDBackendModule::VAE;
        vae.host_bytes += peak + decoder;
        // The separate upscaler is added after this context's placement.
        if (cpu_only) {
            for (auto& entry : modules) {
                entry.second.runtime_on_cpu  = true;
                entry.second.fixed_residency = true;
            }
        } else if (cpu_vae) {
            vae.runtime_on_cpu  = true;
            vae.fixed_residency = true;
        }
        LOG_INFO("Core ML fit: denoiser %zu, encoder %zu, decoder %zu, on demand %d, projected host bytes %zu",
                 denoiser, encoder, decoder, on_demand, peak + decoder);
        return true;
    }
}
