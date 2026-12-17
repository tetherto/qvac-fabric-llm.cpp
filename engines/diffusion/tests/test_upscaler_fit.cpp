#include "core/util.h"
#include "json.hpp"
#include "model_io/binary_io.h"
#include "model_io/safetensors_io.h"
#include "upscaler.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

namespace upscaler_fit_test {

    size_t write_model(const std::filesystem::path& path, int scale = 4) {
        ggml_init_params init{};
        init.mem_size     = 2 * 1024 * 1024;
        init.no_alloc     = true;
        ggml_context* ctx = ggml_init(init);
        GGML_ASSERT(ctx != nullptr);
        ESRGANConfig config;
        config.num_block = 1;
        config.scale     = scale;
        RRDBNet network(config);
        network.init(ctx, {}, "");
        std::map<std::string, ggml_tensor*> tensors;
        network.get_param_tensors(tensors);
        nlohmann::json header;
        size_t offset       = 0;
        size_t params_bytes = 0;
        for (const auto& entry : tensors) {
            std::vector<int64_t> shape;
            for (int i = ggml_n_dims(entry.second) - 1; i >= 0; --i) {
                shape.push_back(entry.second->ne[i]);
            }
            const size_t bytes  = ggml_nelements(entry.second) * sizeof(float);
            header[entry.first] = {{"dtype", "F32"}, {"shape", shape}, {"data_offsets", {offset, offset + bytes}}};
            offset += bytes;
            params_bytes += ends_with(entry.first, ".bias") ? bytes : bytes / 2;
        }
        const auto json = header.dump();
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        model_io::write_u64(file, json.size());
        file.write(json.data(), static_cast<std::streamsize>(json.size()));
        GGML_ASSERT(file.good());
        ggml_free(ctx);
        return params_bytes;
    }

    void set_host_memory(const char* gib) {
#if defined(_WIN32)
        GGML_ASSERT(_putenv_s("SD_FIT_DEBUG_HOST_MEMORY_GIB", gib) == 0);
#else
        GGML_ASSERT(setenv("SD_FIT_DEBUG_HOST_MEMORY_GIB", gib, 1) == 0);
#endif
    }

    void test_measurement(const std::string& path, size_t params_bytes) {
        sd_upscaler_fit_params_t params;
        sd_upscaler_fit_params_init(&params);
        params.esrgan_path = path.c_str();
        params.device      = SD_UPSCALER_DEVICE_CPU;
        params.width       = 16;
        params.height      = 12;
        params.tile_size   = 0;
        sd::fit_params::ModuleMemory full;
        GGML_ASSERT(sd_measure_upscaler(params, full));
        GGML_ASSERT(full.params_bytes == params_bytes);
        GGML_ASSERT(full.compute_bytes > 0 && full.host_bytes > 0);
        GGML_ASSERT(!GGMLRunner::measure_mode_enabled() && !sd_get_metadata_only_read());
        params.tile_size = 8;
        sd::fit_params::ModuleMemory tiled;
        GGML_ASSERT(sd_measure_upscaler(params, tiled));
        GGML_ASSERT(tiled.params_bytes == full.params_bytes);
        GGML_ASSERT(tiled.compute_bytes < full.compute_bytes);
        params.width  = 32;
        params.height = 24;
        sd::fit_params::ModuleMemory larger;
        GGML_ASSERT(sd_measure_upscaler(params, larger));
        GGML_ASSERT(larger.compute_bytes == tiled.compute_bytes);
        GGML_ASSERT(larger.host_bytes > tiled.host_bytes);
        params.width   = 16;
        params.height  = 12;
        params.repeats = 2;
        sd::fit_params::ModuleMemory repeated;
        GGML_ASSERT(sd_measure_upscaler(params, repeated));
        GGML_ASSERT(repeated.compute_bytes == tiled.compute_bytes);
        GGML_ASSERT(repeated.host_bytes > larger.host_bytes);
        params.direct = true;
        sd::fit_params::ModuleMemory direct;
        GGML_ASSERT(sd_measure_upscaler(params, direct));
        GGML_ASSERT(direct.params_bytes == repeated.params_bytes);
        GGML_ASSERT(direct.host_bytes == repeated.host_bytes);
        GGML_ASSERT(direct.compute_bytes <= repeated.compute_bytes);

        std::vector<TensorStorage> tensors;
        GGML_ASSERT(!read_safetensors_file(path, tensors));
        set_host_memory("64");
        sd_fit_result_t result{};
        GGML_ASSERT(sd_upscaler_fit_params(&params, &result) == SD_FIT_SUCCESS);
        GGML_ASSERT(!result.changed && result.report != nullptr);
        GGML_ASSERT(std::string(result.report).find("upscaler") != std::string::npos);
        GGML_ASSERT(std::string(result.report).find("host memory") != std::string::npos);
        GGML_ASSERT(result.device_count == 1 && result.devices[0].host);
        GGML_ASSERT(result.devices[0].used_bytes >= repeated.host_bytes + repeated.params_bytes);
        sd_fit_result_free(&result);
        set_host_memory("0.5");
        GGML_ASSERT(sd_upscaler_fit_params(&params, &result) == SD_FIT_FAILURE);
        sd_fit_result_free(&result);
        set_host_memory("");

        params.repeats = 0;
        GGML_ASSERT(sd_upscaler_fit_params(&params, &result) == SD_FIT_ERROR);
        params.repeats = 100;
        GGML_ASSERT(sd_upscaler_fit_params(&params, &result) == SD_FIT_ERROR);
        params.repeats = 1;
        params.width   = std::numeric_limits<int>::max();
        GGML_ASSERT(sd_upscaler_fit_params(&params, &result) == SD_FIT_ERROR);
        params.width = -1;
        GGML_ASSERT(sd_upscaler_fit_params(&params, &result) == SD_FIT_ERROR);
        GGML_ASSERT(sd_upscaler_fit_params(nullptr, &result) == SD_FIT_ERROR);
        GGML_ASSERT(result.report == nullptr && !result.changed);
        GGML_ASSERT(sd_upscaler_fit_params(&params, nullptr) == SD_FIT_ERROR);
        params.width       = 16;
        params.esrgan_path = "missing-esrgan.safetensors";
        GGML_ASSERT(sd_upscaler_fit_params(&params, &result) == SD_FIT_ERROR);
        GGML_ASSERT(!GGMLRunner::measure_mode_enabled() && !sd_get_metadata_only_read());
    }

#ifdef SD_USE_COREML
    void test_coreml_combined_fit(const std::string& dir, const std::string& esrgan) {
        const auto dit = dir + "/flux-2-klein-4b.safetensors";
        const auto llm = dir + "/qwen_3_4b.safetensors";
        const auto vae = dir + "/flux2-vae.safetensors";
        const auto ml  = dir + "/flux2-denoiser-512.mlmodelc-set";
        sd_ctx_params_t params;
        sd_ctx_params_init(&params);
        params.diffusion_model_path  = dit.c_str();
        params.llm_path              = llm.c_str();
        params.vae_path              = vae.c_str();
        params.preferred_gpu_backend = SD_BACKEND_PREF_CPU;
        params.backend               = "vae=cpu";
        sd_fit_workload_t workload;
        sd_fit_workload_init(&workload);
        sd_fit_result_t result{};
        set_host_memory("64");
        GGML_ASSERT(setenv("SDCPP_FLUX2_COREML_MODEL", ml.c_str(), 1) == 0);
        GGML_ASSERT(sd_fit_params(&params, &workload, &result) == SD_FIT_SUCCESS);
        GGML_ASSERT(result.device_count > 0);
        sd_fit_result_free(&result);
        unsetenv("SDCPP_FLUX2_COREML_MODEL");

        params.coreml_diffusion_path = ml.c_str();
        sd_upscaler_fit_params_t upscaler;
        sd_upscaler_fit_params_init(&upscaler);
        upscaler.esrgan_path = esrgan.c_str();
        upscaler.device      = SD_UPSCALER_DEVICE_GPU;
        upscaler.width       = 64;
        upscaler.height      = 64;
        GGML_ASSERT(setenv("SD_FIT_DEBUG_DEVICES", "GPU0:0.5", 1) == 0);
        GGML_ASSERT(sd_fit_params_with_upscaler(&params, &workload, &upscaler, &result) == SD_FIT_FAILURE);
        GGML_ASSERT(result.report && std::strstr(result.report, "retained upscaler does not fit"));
        sd_fit_result_free(&result);
        GGML_ASSERT(setenv("SD_FIT_DEBUG_DEVICES", "GPU0:2", 1) == 0);
        GGML_ASSERT(sd_fit_params_with_upscaler(&params, &workload, &upscaler, &result) == SD_FIT_SUCCESS);
        sd_fit_result_free(&result);
        unsetenv("SD_FIT_DEBUG_DEVICES");
    }
#endif

}  // namespace upscaler_fit_test

int main() {
    ggml_time_init();
    const auto path           = std::filesystem::temp_directory_path() / "sd-test-upscaler-fit.safetensors";
    const size_t params_bytes = upscaler_fit_test::write_model(path);
    GGML_ASSERT(sd_upscaler_model_scale(path.string().c_str()) == 4);
    GGML_ASSERT(sd_upscaler_model_scale(nullptr) == 0);
    GGML_ASSERT(sd_upscaler_model_scale("missing-esrgan.safetensors") == 0);
    GGML_ASSERT(!sd_model_supports_video(nullptr));
    GGML_ASSERT(!sd_model_supports_video("missing-model.gguf"));
    upscaler_fit_test::test_measurement(path.string(), params_bytes);
#ifdef SD_USE_COREML
    if (const char* dir = std::getenv("SD_TEST_FLUX2_DIR"))
        upscaler_fit_test::test_coreml_combined_fit(dir, path.string());
#endif
    for (int scale : {1, 2}) {
        upscaler_fit_test::write_model(path, scale);
        GGML_ASSERT(sd_upscaler_model_scale(path.string().c_str()) == scale);
    }
    std::filesystem::remove(path);
    return 0;
}
