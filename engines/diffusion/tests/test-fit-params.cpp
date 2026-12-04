#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "ggml-backend-impl.h"
#include "core/fit_params.h"
#include "core/ggml_extend.hpp"

namespace {

constexpr size_t GiB = 1024ull * 1024ull * 1024ull;

bool expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << std::endl;
        return false;
    }
    return true;
}

bool set_test_env(const char* name, const std::string& value) {
#if defined(_WIN32)
    return _putenv_s(name, value.c_str()) == 0;
#else
    return setenv(name, value.c_str(), 1) == 0;
#endif
}

void unset_test_env(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

struct MeasureRunner : public GGMLRunner {
    bool warm_cache_seen = false;
    ggml_tensor* output  = nullptr;
    int output_rank      = 0;

    explicit MeasureRunner(ggml_backend_t backend)
        : GGMLRunner(backend) {
        set_fit_module(SDBackendModule::VAE);
    }

    std::string get_desc() override {
        return "fit measurement test";
    }

    std::optional<sd::Tensor<float>> run(bool no_return = false) {
        const sd::Tensor<float> input = sd::zeros<float>({2, 3});
        const sd::Tensor<float> initial_cache = sd::zeros<float>({5});
        auto get_graph = [&]() {
            ggml_cgraph* graph = new_graph_custom(32);
            ggml_tensor* x     = make_input(input);
            output             = ggml_scale(compute_ctx, x, 2.f);
            ggml_build_forward_expand(graph, output);

            ggml_tensor* previous_cache = get_cache_tensor_by_name("state");
            warm_cache_seen             = previous_cache != nullptr;
            ggml_tensor* cache_input    = previous_cache != nullptr
                                              ? previous_cache
                                              : make_input(initial_cache);
            cache("state", ggml_scale(compute_ctx, cache_input, 2.f));
            return graph;
        };
        return compute(get_graph, 1, false, no_return, [&]() { output_rank = ggml_n_dims(output); return true; });
    }
};

sd::fit_params::ModuleMemory module(SDBackendModule module,
                                    size_t params_gib,
                                    size_t compute_gib,
                                    bool splittable = false,
                                    size_t tiled_compute_mib = 0) {
    sd::fit_params::ModuleMemory memory;
    memory.module              = module;
    memory.params_bytes        = params_gib * GiB;
    memory.compute_bytes       = compute_gib * GiB;
    memory.splittable          = splittable;
    memory.compute_bytes_tiled = tiled_compute_mib * 1024ull * 1024ull;
    if (splittable && params_gib > 0) {
        std::vector<size_t> segment_params(params_gib, GiB);
        std::vector<size_t> segment_compute(params_gib, std::min<size_t>(compute_gib, 1) * GiB);
        memory.split_graph_segment_params.push_back(std::move(segment_params));
        memory.split_graph_segment_compute.push_back(std::move(segment_compute));
    }
    return memory;
}

bool plan_with_devices(const char* devices,
                       float max_vram_gib,
                       const std::vector<sd::fit_params::ModuleMemory>& modules,
                       sd::fit_params::FitPlan* plan,
                       float host_memory_gib = 64.f) {
    if (!set_test_env("SD_FIT_DEBUG_DEVICES", devices) ||
        !set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", std::to_string(host_memory_gib))) {
        return false;
    }
    sd::ggml_graph_cut::MaxVramAssignment budgets;
    budgets.reset(max_vram_gib);
    return sd::fit_params::plan_placement(modules, budgets, plan);
}

bool test_default_fits() {
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:8", 8.f,
                                {module(SDBackendModule::DIFFUSION, 1, 1, true),
                                 module(SDBackendModule::TE, 1, 1, true),
                                 module(SDBackendModule::VAE, 1, 1)},
                                &plan);
    return expect(ok && plan.valid, "default fit plan should be valid") &&
           expect(!plan.changed, "default fit should not emit placement changes") &&
           expect(plan.runtime_spec.empty(), "default fit runtime spec should be empty") &&
           expect(plan.params_spec.empty(), "default fit params spec should be empty");
}

bool test_resident_spread() {
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:9,GPU1:9", 9.f,
                                {module(SDBackendModule::DIFFUSION, 5, 2, true),
                                 module(SDBackendModule::TE, 3, 1, true),
                                 module(SDBackendModule::VAE, 2, 3)},
                                &plan);
    return expect(ok && plan.valid, "resident spread plan should be valid") &&
           expect(plan.changed, "resident spread should emit placement changes") &&
           expect(!plan.time_share, "resident spread should not time-share params") &&
           expect(plan.runtime_spec == "diffusion=GPU0,te=GPU1,vae=GPU1",
                  ("unexpected resident runtime spec: " + plan.runtime_spec).c_str()) &&
           expect(plan.params_spec.empty(), "resident spread should not place params on disk");
}

bool test_time_share_cpu_fallback() {
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:6", 0.f,
                                {module(SDBackendModule::DIFFUSION, 5, 2, true),
                                 module(SDBackendModule::TE, 1, 1, true),
                                 module(SDBackendModule::VAE, 1, 2)},
                                &plan);
    return expect(ok && plan.valid, "time-share plan should be valid") &&
           expect(plan.time_share, "oversized resident plan should time-share") &&
           expect(plan.runtime_spec == "diffusion=cpu,te=GPU0,vae=GPU0",
                  ("unexpected time-share runtime spec: " + plan.runtime_spec).c_str()) &&
           expect(plan.params_spec == "te=disk,vae=disk",
                  ("unexpected time-share params spec: " + plan.params_spec).c_str());
}

bool test_stream_layers_after_split_fails() {
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:6,GPU1:6", 6.f,
                                {module(SDBackendModule::DIFFUSION, 20, 2, true)},
                                &plan);
    return expect(ok && plan.valid, "streaming plan should be valid") &&
           expect(plan.time_share, "streaming plan should be a time-share fallback") &&
           expect(plan.stream_layers, "streaming plan should request stream layers") &&
           expect(plan.runtime_spec == "diffusion=GPU0",
                  ("unexpected streaming runtime spec: " + plan.runtime_spec).c_str()) &&
           expect(plan.params_spec == "diffusion=cpu",
                  ("unexpected streaming params spec: " + plan.params_spec).c_str());
}

bool test_split_and_tiling() {
    sd::fit_params::FitPlan split_plan;
    bool split_ok = plan_with_devices("GPU0:7,GPU1:7", 7.f,
                                      {module(SDBackendModule::DIFFUSION, 8, 2, true)},
                                      &split_plan);
    if (!expect(split_ok && split_plan.valid, "split plan should be valid") ||
        !expect(split_plan.runtime_spec == "diffusion=GPU0&GPU1",
                ("unexpected split runtime spec: " + split_plan.runtime_spec).c_str()) ||
        !expect(split_plan.params_spec == "diffusion=disk",
                ("unexpected split params spec: " + split_plan.params_spec).c_str())) {
        return false;
    }

    sd::fit_params::FitPlan tiling_plan;
    bool tiling_ok = plan_with_devices("GPU0:4", 4.f,
                                       {module(SDBackendModule::VAE, 1, 5, false, 512)},
                                       &tiling_plan);
    return expect(tiling_ok && tiling_plan.valid, "tiling plan should be valid") &&
           expect(tiling_plan.vae_tiling, "tiling plan should request VAE tiling") &&
           expect(tiling_plan.runtime_spec == "vae=GPU0",
                  ("unexpected tiling runtime spec: " + tiling_plan.runtime_spec).c_str()) &&
           expect(tiling_plan.params_spec.empty(),
                  ("unexpected tiling params spec: " + tiling_plan.params_spec).c_str());
}

bool test_split_rejects_indivisible_segment() {
    auto memory                        = module(SDBackendModule::DIFFUSION, 8, 2, true);
    memory.split_graph_segment_params  = {{5 * GiB, 3 * GiB}};
    memory.split_graph_segment_compute = {{1 * GiB, 1 * GiB}};

    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:7,GPU1:7", 7.f, {memory}, &plan);
    return expect(ok && plan.valid, "indivisible split fallback should remain valid") &&
           expect(plan.stream_layers, "indivisible split should fall back to streaming") &&
           expect(plan.runtime_spec == "diffusion=GPU0",
                  ("unexpected indivisible fallback runtime spec: " + plan.runtime_spec).c_str()) &&
           expect(plan.params_spec == "diffusion=cpu",
                  ("unexpected indivisible fallback params spec: " + plan.params_spec).c_str());
}

bool test_explicit_budget_keeps_headroom() {
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:8", 8.f,
                                {module(SDBackendModule::VAE, 7, 1)},
                                &plan);
    return expect(ok && plan.valid, "headroom fallback plan should be valid") &&
           expect(plan.changed, "explicit max-vram must retain safety headroom") &&
           expect(plan.runtime_spec == "vae=cpu",
                  ("unexpected headroom fallback runtime spec: " + plan.runtime_spec).c_str());
}

bool test_controlnet_compute_is_concurrent() {
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:8", 8.f,
                                {module(SDBackendModule::DIFFUSION, 2, 2, true),
                                 module(SDBackendModule::CONTROL_NET, 2, 2)},
                                &plan);
    return expect(ok && plan.valid, "ControlNet plan should remain valid") &&
           expect(plan.changed, "concurrent ControlNet and diffusion buffers must not use the default placement") &&
           expect(plan.time_share, "concurrent ControlNet pressure should require the time-share tier");
}

bool test_cpu_fallback_checks_host_memory() {
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:4", 4.f,
                                {module(SDBackendModule::DIFFUSION, 8, 2, true)},
                                &plan,
                                8.f);
    return expect(ok, "host-capacity failure should be a completed planning attempt") &&
           expect(!plan.valid, "CPU fallback must fail when projected use exceeds host memory") &&
           expect(plan.report.find("no placement fits available host memory") != std::string::npos,
                  "host-capacity failure should be explained in the report");
}

bool test_cpu_param_offload_is_planned() {
    if (!set_test_env("SD_FIT_DEBUG_DEVICES", "GPU0:8") ||
        !set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", "64")) {
        return false;
    }

    const std::vector<sd::fit_params::ModuleMemory> modules = {
        module(SDBackendModule::DIFFUSION, 2, 2, true),
        module(SDBackendModule::TE, 1, 1, true),
    };
    sd::ggml_graph_cut::MaxVramAssignment budgets;
    budgets.reset(0.f);
    sd::fit_params::FitPlan plan;
    bool ok = sd::fit_params::plan_placement(modules, budgets, &plan, true);
    if (!expect(ok && plan.valid, "CPU parameter offload plan should be valid") ||
        !expect(plan.changed && plan.time_share, "CPU parameter offload should use a time-share placement") ||
        !expect(plan.runtime_spec == "diffusion=GPU0,te=GPU0",
                ("unexpected CPU offload runtime spec: " + plan.runtime_spec).c_str()) ||
        !expect(plan.params_spec == "diffusion=cpu,te=cpu",
                ("unexpected CPU offload params spec: " + plan.params_spec).c_str())) {
        return false;
    }

    if (!set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", "3")) {
        return false;
    }
    sd::fit_params::FitPlan constrained_plan;
    ok = sd::fit_params::plan_placement(modules, budgets, &constrained_plan, true);
    return expect(ok && !constrained_plan.valid,
                  "CPU parameter offload must fail when its weights exceed host memory");
}

bool test_host_buffers_checked_with_gpu_weights() {
    auto memory       = module(SDBackendModule::UPSCALER, 1, 1);
    memory.host_bytes = 4 * GiB;
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:8", 0.f, {memory}, &plan, 4.f);
    if (!expect(ok && !plan.valid, "GPU placement must still fit the host image buffers")) {
        return false;
    }
    ok = plan_with_devices("GPU0:8", 0.f, {memory}, &plan, 5.f);
    return expect(ok && plan.valid && !plan.changed, "host buffers should fit independently of GPU weights");
}

bool test_explicit_cpu_uses_host_budget() {
    if (!set_test_env("SD_FIT_DEBUG_DEVICES", "GPU0:64") ||
        !set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", "4")) {
        return false;
    }
    sd::ggml_graph_cut::MaxVramAssignment budgets;
    budgets.reset(0.f);
    sd::fit_params::FitPlan plan;
    bool ok = sd::fit_params::plan_placement({module(SDBackendModule::UPSCALER, 3, 1)}, budgets, &plan, false, true);
    return expect(ok && !plan.valid, "explicit CPU placement must not use spare GPU capacity");
}

bool test_mixed_cpu_upscaler_placement() {
    auto upscaler           = module(SDBackendModule::UPSCALER, 3, 1);
    upscaler.runtime_on_cpu = true;
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:3", 0.f,
                                {module(SDBackendModule::DIFFUSION, 1, 1), upscaler}, &plan, 5.f);
    if (!expect(ok && plan.valid && !plan.changed, "CPU upscaler weights must not consume diffusion's GPU budget")) {
        return false;
    }
    ok = plan_with_devices("GPU0:3", 0.f,
                           {module(SDBackendModule::DIFFUSION, 1, 1), upscaler}, &plan, 4.f);
    return expect(ok && !plan.valid, "CPU upscaler weights and graph must fit alongside host buffers");
}

bool test_offloaded_upscaler_staging() {
    auto upscaler          = module(SDBackendModule::UPSCALER, 3, 1);
    upscaler.params_on_cpu = true;
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:8", 0.f, {upscaler}, &plan, 4.f);
    if (!expect(ok && plan.valid && !plan.changed, "offloaded upscaler should fit CPU weights and GPU staging")) {
        return false;
    }
    ok = plan_with_devices("GPU0:8", 0.f, {upscaler}, &plan, 3.f);
    if (!expect(ok && !plan.valid, "GPU staging does not replace the host parameter allocation")) {
        return false;
    }
    ok = plan_with_devices("GPU0:4", 0.f, {upscaler}, &plan, 5.f);
    return expect(ok && (!plan.valid || plan.changed), "offloaded weights still need GPU staging capacity");
}

bool test_combined_offload_keeps_upscaler_resident() {
    if (!set_test_env("SD_FIT_DEBUG_DEVICES", "GPU0:8") ||
        !set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", "64")) {
        return false;
    }
    auto upscaler                                           = module(SDBackendModule::UPSCALER, 1, 1);
    upscaler.fixed_residency                                = true;
    const std::vector<sd::fit_params::ModuleMemory> modules = {
        module(SDBackendModule::DIFFUSION, 4, 1),
        module(SDBackendModule::TE, 4, 1),
        upscaler,
    };
    sd::ggml_graph_cut::MaxVramAssignment budgets;
    budgets.reset(0.f);
    sd::fit_params::FitPlan plan;
    bool ok = sd::fit_params::plan_placement(modules, budgets, &plan, true, false, true);
    if (!expect(ok && plan.valid && !plan.changed,
                "combined CPU offload should retain the upscaler and stage one diffusion module at a time")) {
        return false;
    }
    if (!set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", "8")) {
        return false;
    }
    ok = sd::fit_params::plan_placement(modules, budgets, &plan, true, false, true);
    return expect(ok && !plan.valid, "combined offload must still fit all host weights and headroom");
}

bool test_retained_upscaler_time_share() {
    auto upscaler            = module(SDBackendModule::UPSCALER, 1, 0);
    upscaler.params_bytes    = 3 * GiB / 2;
    upscaler.compute_bytes   = GiB / 2;
    upscaler.fixed_residency = true;
    const auto diffusion     = module(SDBackendModule::DIFFUSION, 6, 1);
    if (!set_test_env("SD_FIT_DEBUG_DEVICES", "GPU0:8") ||
        !set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", "64")) {
        return false;
    }
    for (bool offload : {false, true}) {
        sd::ggml_graph_cut::MaxVramAssignment budgets;
        budgets.reset(0.f);
        sd::fit_params::FitPlan plan;
        bool ok = sd::fit_params::plan_placement({diffusion, upscaler}, budgets, &plan, offload, false, true);
        if (!expect(ok && plan.valid && plan.runtime_spec == "diffusion=cpu" && plan.params_spec.empty(),
                    "time sharing must reserve the separate upscaler and never emit its placement")) {
            return false;
        }
    }
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:8", 0.f, {diffusion, upscaler}, &plan, 4.f);
    return expect(ok && !plan.valid, "reject when neither retained GPU placement nor CPU fallback fits");
}

bool test_hires_and_separate_upscalers() {
    auto separate            = module(SDBackendModule::UPSCALER, 1, 1);
    separate.fixed_residency = true;
    const auto hires         = module(SDBackendModule::UPSCALER, 2, 1);
    if (!set_test_env("SD_FIT_DEBUG_DEVICES", "GPU0:8") ||
        !set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", "4")) {
        return false;
    }
    sd::ggml_graph_cut::MaxVramAssignment budgets;
    budgets.reset(0.f);
    sd::fit_params::FitPlan plan;
    bool ok = sd::fit_params::plan_placement({module(SDBackendModule::DIFFUSION, 3, 1), hires, separate},
                                             budgets, &plan, true, false, true);
    if (!expect(ok && !plan.valid, "CPU-offloaded hires upscaler must count against host RAM")) {
        return false;
    }
    ok                    = plan_with_devices("GPU0:5", 0.f, {module(SDBackendModule::DIFFUSION, 3, 1), hires, separate}, &plan);
    const auto assignment = plan.runtime_spec.find("upscaler=");
    return expect(ok && plan.valid && plan.changed && assignment != std::string::npos &&
                      plan.runtime_spec.find("upscaler=", assignment + 1) == std::string::npos,
                  "only the context hires upscaler may emit an upscaler assignment");
}

bool test_cpu_upscaler_keeps_offload_assignments_separate() {
    auto upscaler            = module(SDBackendModule::UPSCALER, 1, 1);
    upscaler.fixed_residency = true;
    upscaler.runtime_on_cpu  = true;
    if (!set_test_env("SD_FIT_DEBUG_DEVICES", "GPU0:8") ||
        !set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", "64")) {
        return false;
    }
    sd::ggml_graph_cut::MaxVramAssignment budgets;
    budgets.reset(0.f);
    sd::fit_params::FitPlan plan;
    bool ok = sd::fit_params::plan_placement({module(SDBackendModule::DIFFUSION, 4, 1),
                                              module(SDBackendModule::TE, 4, 1), upscaler},
                                             budgets, &plan, true);
    return expect(ok && plan.valid && plan.time_share,
                  "CPU ESRGAN should fit alongside time-shared diffusion") &&
           expect(plan.runtime_spec == "diffusion=GPU0,te=GPU0" &&
                      plan.params_spec == "diffusion=cpu,te=cpu",
                  "separate CPU ESRGAN must not alter the diffusion offload assignments");
}

bool test_shared_memory_placements() {
    auto diffusion           = module(SDBackendModule::DIFFUSION, 2, 1);
    diffusion.host_bytes     = GiB;
    auto upscaler            = module(SDBackendModule::UPSCALER, 1, 1);
    upscaler.fixed_residency = true;
    sd::fit_params::FitPlan plan;
    for (const char* devices : {"GPU0:8", "MTL0:8:shared"}) {
        const bool shared = std::string(devices).find("shared") != std::string::npos;
        for (float host : {5.f, 6.f}) {
            bool ok = plan_with_devices(devices, 0.f, {diffusion, upscaler}, &plan, host);
            if (!expect(ok && plan.valid == (!shared || host == 6.f),
                        "resident GPU weights, retained ESRGAN and host buffers must fit a shared pool")) {
                return false;
            }
        }
    }

    const auto large = module(SDBackendModule::DIFFUSION, 5, 2);
    const auto text  = module(SDBackendModule::TE, 3, 1);
    for (float host : {10.f, 11.f}) {
        bool ok = plan_with_devices("MTL0:9:shared,GPU1:9", 0.f, {large, text}, &plan, host);
        if (!expect(ok && plan.valid, "only shared-device allocations should consume host RAM in a spread placement") ||
            !expect(plan.changed && !plan.time_share, "spread regression must exercise resident device assignment")) {
            return false;
        }
        ok = plan_with_devices("MTL0:9:shared,MTL1:9:shared", 0.f, {large, text}, &plan, host);
        if (!expect(ok && plan.valid == (host == 11.f), "resident allocations across shared devices must be combined")) {
            return false;
        }
    }
    return true;
}

bool test_shared_memory_time_share_and_offload() {
    auto diffusion           = module(SDBackendModule::DIFFUSION, 4, 1);
    diffusion.host_bytes     = GiB;
    auto upscaler            = module(SDBackendModule::UPSCALER, 1, 1);
    upscaler.fixed_residency = true;
    const auto text          = module(SDBackendModule::TE, 4, 1);
    for (bool offload : {false, true}) {
        for (bool check_first : {false, true}) {
            for (float host : {7.f, 15.f, 16.f}) {
                if (!set_test_env("SD_FIT_DEBUG_DEVICES", "MTL0:8:shared") ||
                    !set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", std::to_string(host))) {
                    return false;
                }
                sd::ggml_graph_cut::MaxVramAssignment budgets;
                budgets.reset(0.f);
                sd::fit_params::FitPlan plan;
                bool ok         = sd::fit_params::plan_placement({diffusion, text, upscaler}, budgets, &plan,
                                                                 offload, false, check_first);
                const bool fits = offload ? host == 16.f : host != 7.f;
                if (!expect(ok && plan.valid == fits,
                            "shared time sharing must count retained ESRGAN, GPU staging and CPU weight copies")) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool test_shared_memory_streaming_and_split() {
    auto memory = module(SDBackendModule::DIFFUSION, 20, 2, true);
    sd::fit_params::FitPlan plan;
    for (float host : {22.f, 23.f}) {
        bool ok = plan_with_devices("MTL0:6:shared", 6.f, {memory}, &plan, host);
        if (!expect(ok && plan.valid == (host == 23.f),
                    "shared streaming must count CPU weights plus the measured GPU segment")) {
            return false;
        }
        if (plan.valid && !expect(plan.stream_layers, "shared streaming must not charge the full GPU parameter allocation")) {
            return false;
        }
    }
    memory            = module(SDBackendModule::DIFFUSION, 8, 2, true);
    memory.host_bytes = GiB;
    for (float host : {13.f, 14.f}) {
        bool ok = plan_with_devices("MTL0:7:shared,MTL1:7:shared", 7.f, {memory}, &plan, host);
        if (!expect(ok && plan.valid == (host == 14.f),
                    "split placement must combine measured shard allocations across a shared pool")) {
            return false;
        }
        if (plan.valid && !expect(plan.runtime_spec == "diffusion=MTL0&MTL1", "split test must exercise both devices")) {
            return false;
        }
    }
    auto upscaler           = module(SDBackendModule::UPSCALER, 1, 2);
    upscaler.runtime_on_cpu = true;
    bool ok                 = plan_with_devices("MTL0:8:shared", 0.f,
                                                {module(SDBackendModule::DIFFUSION, 2, 1), upscaler}, &plan, 6.f);
    return expect(ok && plan.valid, "sequential CPU upscaling and shared GPU graphs should use their phase peak");
}

bool test_shared_memory_tiling() {
    auto memory       = module(SDBackendModule::VAE, 1, 5, false, 512);
    memory.host_bytes = GiB;
    for (bool offload : {false, true}) {
        for (float host : {2.5f, 3.f, 3.5f, 4.f}) {
            if (!set_test_env("SD_FIT_DEBUG_DEVICES", "MTL0:4:shared") ||
                !set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", std::to_string(host))) {
                return false;
            }
            sd::ggml_graph_cut::MaxVramAssignment budgets;
            budgets.reset(4.f);
            sd::fit_params::FitPlan plan;
            bool ok   = sd::fit_params::plan_placement({memory}, budgets, &plan, offload);
            bool fits = offload ? host >= 4.f : host >= 3.f;
            if (!expect(ok && plan.valid == fits, "shared tiling must price its chosen graph and CPU parameter copy") ||
                (plan.valid && !expect(plan.vae_tiling, "shared tiling must avoid charging the full decode graph"))) {
                return false;
            }
        }
    }
    return true;
}

bool expect_device(const sd::fit_params::FitPlan& plan,
                   size_t index,
                   const char* name,
                   int64_t used_bytes,
                   const char* message) {
    return expect(index < plan.devices.size() && plan.devices[index].name == name &&
                      plan.devices[index].used_bytes == used_bytes,
                  message);
}

bool test_device_use_of_default_placement() {
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:8", 8.f,
                                {module(SDBackendModule::DIFFUSION, 1, 1, true),
                                 module(SDBackendModule::TE, 1, 1, true),
                                 module(SDBackendModule::VAE, 1, 1)},
                                &plan);
    return expect(ok && plan.valid && plan.measured, "default placement should be measured") &&
           expect(plan.devices.size() == 1, "default placement uses one device") &&
           expect_device(plan, 0, "GPU0", 4 * GiB, "default placement charges params plus the compute peak") &&
           expect(plan.devices[0].free_bytes == (int64_t)(8 * GiB), "device entry carries the free memory read while planning") &&
           expect(plan.host_bytes == 0, "a resident GPU placement uses no host memory");
}

bool test_device_use_of_resident_spread() {
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:9,GPU1:9", 9.f,
                                {module(SDBackendModule::DIFFUSION, 5, 2, true),
                                 module(SDBackendModule::TE, 3, 1, true),
                                 module(SDBackendModule::VAE, 2, 3)},
                                &plan);
    return expect(ok && plan.valid && plan.measured, "resident spread should be measured") &&
           expect(plan.devices.size() == 2, "resident spread uses both devices") &&
           expect_device(plan, 0, "GPU0", 7 * GiB, "GPU0 holds diffusion params and graph") &&
           expect_device(plan, 1, "GPU1", 8 * GiB, "GPU1 holds both params with the larger serial graph") &&
           expect(plan.host_bytes == 0, "a resident GPU placement uses no host memory");
}

bool test_device_use_of_time_share() {
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:6", 0.f,
                                {module(SDBackendModule::DIFFUSION, 5, 2, true),
                                 module(SDBackendModule::TE, 1, 1, true),
                                 module(SDBackendModule::VAE, 1, 2)},
                                &plan);
    return expect(ok && plan.valid && plan.time_share, "time-share plan should be valid") &&
           expect(plan.devices.size() == 1, "time-share plan uses one device") &&
           expect_device(plan, 0, "GPU0", 3 * GiB, "time-shared modules hold the device one phase at a time") &&
           expect(plan.host_bytes == (int64_t)(7 * GiB), "the CPU module's params and graph are host memory");
}

bool test_device_use_of_failed_placement() {
    sd::fit_params::FitPlan plan;
    bool ok = plan_with_devices("GPU0:4", 4.f,
                                {module(SDBackendModule::DIFFUSION, 8, 2, true)},
                                &plan,
                                8.f);
    return expect(ok && !plan.valid && plan.measured, "a failed placement still carries its figures") &&
           expect(plan.stream_layers, "the checked placement streams diffusion layers") &&
           expect_device(plan, 0, "GPU0", 2 * GiB, "streaming holds the largest segment and its graph") &&
           expect(plan.host_bytes == (int64_t)(8 * GiB), "streamed params stay in host memory");
}

bool test_public_device_entries() {
    if (!set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", "6")) {
        return false;
    }
    sd::fit_params::FitPlan plan;
    plan.measured   = true;
    plan.devices    = {{"GPU0", 3 * (int64_t)GiB, 8 * (int64_t)GiB, 16 * (int64_t)GiB}};
    plan.host_bytes = 2 * GiB;
    sd_fit_result_t result{};
    const bool ok    = sd::fit_params::write_device_use(plan, &result);
    const bool shape = ok && result.device_count == 2 && result.devices != nullptr;
    const bool passed =
        expect(shape, "a measured plan writes its devices and a host entry") &&
        expect(std::string(result.devices[0].name) == "GPU0" && !result.devices[0].host &&
                   result.devices[0].used_bytes == 3 * GiB && result.devices[0].free_bytes == 8 * GiB &&
                   result.devices[0].total_bytes == 16 * GiB,
               "device entry copies the plan's figures") &&
        expect(result.devices[1].host && result.devices[1].used_bytes == 2 * GiB &&
                   result.devices[1].free_bytes == 6 * GiB && result.devices[1].name[0] != '\0',
               "host entry is last with the host figure and available host memory");
    sd_fit_result_free(&result);
    if (!passed) {
        return false;
    }

    sd::fit_params::FitPlan unmeasured;
    sd_fit_result_t empty{};
    return expect(sd::fit_params::write_device_use(unmeasured, &empty) && empty.devices == nullptr &&
                      empty.device_count == 0,
                  "an unmeasured plan writes no device entries");
}

bool test_measure_mode_preserves_outputs_and_projects_cache() {
    ggml_backend_t backend = sd_backend_cpu_init();
    if (!expect(backend != nullptr, "CPU backend should initialize for measurement test")) {
        return false;
    }

    bool passed = true;
    {
        MeasureRunner runner(backend);
        std::vector<GGMLRunner::graph_memory_measurement> records;
        GGMLRunner::set_measure_mode(true, &records);

        auto first = runner.run();
        passed &= expect(first.has_value() && first->dim() == 2,
                         "measure output should preserve the named result rank");
        passed &= expect(first.has_value() && first->shape()[0] == 2 && first->shape()[1] == 3,
                         "measure output should preserve the named result shape");
        passed &= expect(!records.empty() && records.back().cache_bytes > 0,
                         "measurements should include projected persistent cache bytes");
        passed &= expect(!records.empty() && records.back().module == SDBackendModule::VAE,
                         "measurements should preserve their runner module attribution");

        auto second = runner.run(true);
        passed &= expect(second.has_value() && runner.warm_cache_seen,
                         "the next measured graph should observe projected warm cache state");
        passed &= expect(runner.output_rank == 2,
                         "no-return graph tensors should remain available to the output callback");

        GGMLRunner::set_measure_mode(false);
    }
    ggml_backend_free(backend);
    return passed;
}

bool test_host_memory_keeps_an_exhausted_os_allowance() {
    using sd::fit_params::host_memory_or_fallback;
    const int64_t cpu_free = 8 * (int64_t)GiB;
    const int64_t os_free  = 3 * (int64_t)GiB;
    return expect(host_memory_or_fallback(0, cpu_free) == 0, "an exhausted OS allowance stays 0") &&
           expect(host_memory_or_fallback(os_free, cpu_free) == os_free, "an OS figure is used as given") &&
           expect(host_memory_or_fallback(std::nullopt, cpu_free) == cpu_free,
                  "a failed OS query falls back to the CPU device") &&
           expect(host_memory_or_fallback(std::nullopt, 0) == -1, "no figure at all is -1");
}

bool test_placement_prefers_discrete_then_integrated_gpus() {
    auto device_of_type = [](ggml_backend_device& device, enum ggml_backend_dev_type& type) {
        device.context        = &type;
        device.iface.get_type = [](ggml_backend_dev_t dev) {
            return *static_cast<enum ggml_backend_dev_type*>(dev->context);
        };
    };
    enum ggml_backend_dev_type cpu_type = GGML_BACKEND_DEVICE_TYPE_CPU;
    enum ggml_backend_dev_type gpu_type = GGML_BACKEND_DEVICE_TYPE_GPU;
    enum ggml_backend_dev_type igpu_type = GGML_BACKEND_DEVICE_TYPE_IGPU;
    ggml_backend_device cpu{}, gpu{}, igpu{};
    device_of_type(cpu, cpu_type);
    device_of_type(gpu, gpu_type);
    device_of_type(igpu, igpu_type);

    const auto with_gpu = sd::fit_params::placement_devices({&cpu, &igpu, &gpu});
    const auto igpu_only = sd::fit_params::placement_devices({&cpu, &igpu});
    const auto cpu_only = sd::fit_params::placement_devices({&cpu});
    return expect(with_gpu.size() == 1 && with_gpu[0] == &gpu, "a discrete GPU is placed on before an integrated one") &&
           expect(igpu_only.size() == 1 && igpu_only[0] == &igpu, "an integrated GPU is placed on when it is the only GPU") &&
           expect(cpu_only.empty(), "a CPU-only machine has no placement devices");
}

bool test_unified_memory_checks_combined_host_use() {
    if (!set_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB", "2")) {
        return false;
    }
    ggml_backend_reg reg{};
    reg.iface.get_name = [](ggml_backend_reg_t) { return "MTL"; };
    ggml_backend_device device{};
    device.reg              = &reg;
    device.iface.get_name   = [](ggml_backend_dev_t) { return "GPU0"; };
    device.iface.get_memory = [](ggml_backend_dev_t, size_t* free, size_t* total) {
        *free = *total = 16 * GiB;
    };
    device.iface.get_type = [](ggml_backend_dev_t dev) {
        return *static_cast<enum ggml_backend_dev_type*>(dev->context);
    };
    ggml_backend backend{};
    backend.device = &device;
    for (auto type : {GGML_BACKEND_DEVICE_TYPE_IGPU, GGML_BACKEND_DEVICE_TYPE_GPU}) {
        device.context = &type;
        sd::ggml_graph_cut::MaxVramAssignment budgets;
        budgets.reset(0.f);
        sd::fit_params::FitPlan plan;
        bool unified = type == GGML_BACKEND_DEVICE_TYPE_IGPU;
#if defined(__APPLE__) && defined(__aarch64__)
        unified = true;
#endif
        const bool ok = sd::fit_params::check_placement({{&backend, GiB}}, GiB, budgets, &plan);
        if (!expect(ok && plan.valid == !unified,
                    "unified device and host allocations must fit the same host pool")) {
            return false;
        }
        if (!expect(plan.measured && plan.devices.size() == 1 && plan.devices[0].name == "GPU0" &&
                        plan.devices[0].used_bytes == (int64_t)GiB && plan.host_bytes == (int64_t)GiB,
                    "configured placement reports the device use and host use apart")) {
            return false;
        }
        if (!expect(plan.devices[0].shares_host_memory == unified &&
                        plan.devices[0].free_bytes == (unified ? 2 * GiB : 16 * GiB),
                    "configured placement marks a unified device and caps its free memory at the host's")) {
            return false;
        }
    }
    return true;
}

bool test_measure_mode_is_thread_local() {
    std::vector<GGMLRunner::graph_memory_measurement> records;
    GGMLRunner::set_measure_mode(true, &records);
    const bool enabled_on_calling_thread = GGMLRunner::measure_mode_enabled();
    bool enabled_on_other_thread         = true;
    std::thread other_thread([&]() {
        enabled_on_other_thread = GGMLRunner::measure_mode_enabled();
    });
    other_thread.join();
    GGMLRunner::set_measure_mode(false);

    return expect(enabled_on_calling_thread, "measurement should be enabled on the fitting thread") &&
           expect(!enabled_on_other_thread, "measurement must not affect another thread");
}

bool test_public_result_is_initialized_on_error() {
    sd_fit_workload_t workload;
    sd_fit_workload_init(&workload);
    if (!expect(workload.image_gen_params == nullptr && workload.video_gen_params == nullptr,
                "fit workload request pointers should default to null")) {
        return false;
    }

    sd_fit_result_t result{};
    result.changed        = true;
    result.backend        = reinterpret_cast<char*>(1);
    result.params_backend = reinterpret_cast<char*>(1);
    result.report         = reinterpret_cast<char*>(1);
    const auto status     = sd_fit_params(nullptr, &workload, &result);
    return expect(status == SD_FIT_ERROR, "invalid fit arguments should return SD_FIT_ERROR") &&
           expect(!result.changed && result.backend == nullptr && result.params_backend == nullptr && result.report == nullptr,
                  "fit result should be initialized before argument validation");
}

bool test_public_rejects_explicit_placement() {
    sd_ctx_params_t params;
    sd_ctx_params_init(&params);
    params.backend = "cpu";
    sd_fit_workload_t workload;
    sd_fit_workload_init(&workload);
    sd_fit_result_t result;

    const enum sd_fit_status_t status = sd_fit_params(&params, &workload, &result);
    const bool passed                 = expect(status == SD_FIT_FAILURE, "explicit placement should be rejected") &&
                                        expect(!result.changed && result.backend == nullptr && result.params_backend == nullptr && result.report == nullptr &&
                                                   result.devices == nullptr && result.device_count == 0,
                                               "placement rejection should leave an initialized result");
    sd_fit_result_free(&result);
    return passed;
}

}  // namespace

int main() {
    if (!test_default_fits() ||
        !test_resident_spread() ||
        !test_time_share_cpu_fallback() ||
        !test_stream_layers_after_split_fails() ||
        !test_split_and_tiling() ||
        !test_split_rejects_indivisible_segment() ||
        !test_explicit_budget_keeps_headroom() ||
        !test_controlnet_compute_is_concurrent() ||
        !test_cpu_fallback_checks_host_memory() ||
        !test_cpu_param_offload_is_planned() ||
        !test_host_buffers_checked_with_gpu_weights() ||
        !test_explicit_cpu_uses_host_budget() ||
        !test_mixed_cpu_upscaler_placement() ||
        !test_offloaded_upscaler_staging() ||
        !test_combined_offload_keeps_upscaler_resident() ||
        !test_host_memory_keeps_an_exhausted_os_allowance() ||
        !test_placement_prefers_discrete_then_integrated_gpus() ||
        !test_unified_memory_checks_combined_host_use() ||
        !test_retained_upscaler_time_share() ||
        !test_hires_and_separate_upscalers() ||
        !test_cpu_upscaler_keeps_offload_assignments_separate() ||
        !test_shared_memory_placements() ||
        !test_shared_memory_time_share_and_offload() ||
        !test_shared_memory_streaming_and_split() ||
        !test_shared_memory_tiling() ||
        !test_device_use_of_default_placement() ||
        !test_device_use_of_resident_spread() ||
        !test_device_use_of_time_share() ||
        !test_device_use_of_failed_placement() ||
        !test_public_device_entries() ||
        !test_measure_mode_preserves_outputs_and_projects_cache() ||
        !test_measure_mode_is_thread_local() ||
        !test_public_rejects_explicit_placement() ||
        !test_public_result_is_initialized_on_error()) {
        return 1;
    }
    unset_test_env("SD_FIT_DEBUG_DEVICES");
    unset_test_env("SD_FIT_DEBUG_HOST_MEMORY_GIB");
    return 0;
}
