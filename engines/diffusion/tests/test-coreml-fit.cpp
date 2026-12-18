#include "coreml_fit.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
using namespace sd::fit_params;
constexpr size_t MiB = 1024ull * 1024;

void test_chunk_count_and_override() {
    auto pattern = (fs::temp_directory_path() / "sd-fit-XXXXXX").string();
    GGML_ASSERT(mkdtemp(pattern.data()));
    const fs::path dir(pattern);
    for (const auto* name : {"chunk1.mlmodelc", "chunk2.mlmodelc"}) {
        auto chunk = dir / name;
        fs::create_directories(chunk / "analytics");
        fs::create_directories(chunk / "weights");
        for (const auto* file : {"analytics/coremldata.bin", "coremldata.bin", "model.mil", "weights/weight.bin"})
            std::ofstream(chunk / file).put('x');
    }
    std::ofstream(dir / ".coreml-bundle.json") << R"({"files":[
        {"key":"chunk1.mlmodelc/weights/weight.bin","expectedSize":1},
        {"key":"chunk2.mlmodelc/weights/weight.bin","expectedSize":1}]})";

    sd_ctx_params_t params;
    sd_ctx_params_init(&params);
    params.backend = "vae=cpu";
    GGML_ASSERT(setenv("SDCPP_FLUX2_COREML_MODEL", dir.c_str(), 1) == 0);
    CoreMLMemory memory;
    GGML_ASSERT(memory.read(params) && memory.resolve_flux(params));
    GGML_ASSERT(memory.cpu_vae && memory.denoiser == 2);
    GGML_ASSERT(memory.read(params) && !memory.active());
    fs::remove_all(dir / "chunk2.mlmodelc");
    GGML_ASSERT(memory.read(params) && !memory.resolve_flux(params));
    unsetenv("SDCPP_FLUX2_COREML_MODEL");
    fs::remove_all(dir);
}

void test_compiled_chunks(const fs::path& models) {
    const auto source = fs::absolute(models / "flux2-denoiser-512.mlmodelc-set");
    auto pattern = (fs::temp_directory_path() / "sd-compiled-XXXXXX").string();
    GGML_ASSERT(mkdtemp(pattern.data()));
    const fs::path dir(pattern);
    // Only remove a link in the temporary copy, never the original weights.
    for (int i = 1; i <= 5; ++i) {
        const auto name = "chunk" + std::to_string(i) + ".mlmodelc";
        fs::create_directory_symlink(source / name, dir / name);
    }
    sd_ctx_params_t params;
    sd_ctx_params_init(&params);
    params.coreml_diffusion_path = dir.c_str();
    CoreMLMemory memory;
    GGML_ASSERT(memory.read(params) && memory.resolve_flux(params));
    fs::remove(dir / "chunk5.mlmodelc");
    GGML_ASSERT(memory.read(params) && !memory.resolve_flux(params));
    fs::remove_all(dir);
}

void test_tiled_floor() {
    CoreMLMemory memory;
    memory.denoiser = 512 * MiB;
    memory.encoder  = 256 * MiB;
    memory.decoder  = 16 * MiB;
    std::map<SDBackendModule, ModuleMemory> modules;
    auto& vae = modules[SDBackendModule::VAE];
    vae.compute_bytes       = 512 * MiB;
    vae.compute_bytes_tiled = 128 * MiB;
    GGML_ASSERT(memory.apply(VERSION_FLUX2_KLEIN, true, modules));

    // 256 MiB left on the GPU forces tiling. A 2 GiB host budget is
    // 16 MiB short of the weights plus the resident 1280 MiB floor.
    GGML_ASSERT(setenv("SD_FIT_DEBUG_DEVICES", "MTL0:0.75:shared", 1) == 0);
    sd::ggml_graph_cut::MaxVramAssignment budgets;
    budgets.reset(0.f);
    const auto check_budget = [&](const char* available, bool fits) {
        GGML_ASSERT(setenv("SD_FIT_DEBUG_HOST_MEMORY_GIB", available, 1) == 0);
        FitPlan plan;
        GGML_ASSERT(plan_placement({vae}, budgets, &plan));
        GGML_ASSERT(plan.vae_tiling && plan.measured);
        GGML_ASSERT(plan.valid == fits);
        GGML_ASSERT(plan.host_bytes + vae.compute_bytes_tiled >= 2064 * MiB);
    };
    check_budget("2.5", false);
    check_budget("3", true);
}

}  // namespace

int main() {
    ggml_time_init();
    test_chunk_count_and_override();
    if (const char* dir = std::getenv("SD_TEST_FLUX2_DIR"))
        test_compiled_chunks(dir);
    test_tiled_floor();
}
