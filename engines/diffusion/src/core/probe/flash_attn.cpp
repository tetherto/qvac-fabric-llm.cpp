#include "core/probe/flash_attn.h"

#include <array>
#include <exception>
#include <utility>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/probe/backend_probe.h"
#include "core/probe/flash_attn_policy.h"
#include "core/util.h"

static FlashAttentionBackendTraits backend_traits(ggml_backend_t backend, bool probe_graph_supported) {
    FlashAttentionBackendTraits traits;
    traits.probe_graph_supported = probe_graph_supported;
    traits.cpu                   = sd_backend_is_cpu(backend);
    traits.cuda_mma              = sd_backend_supports_cuda_mma(backend);
    traits.hip_mma               = sd_backend_supports_hip_mma(backend);
    auto device                  = ggml_backend_get_device(backend);
    auto reg                     = device != nullptr ? ggml_backend_dev_backend_reg(device) : nullptr;
    if (reg != nullptr) {
        traits.registry_name = ggml_backend_reg_name(reg);
        traits.description   = ggml_backend_dev_description(device);
    }
    return traits;
}

static void build_flash_attention_probe(BackendProbeGraph& graph, ggml_backend_t backend, int length, int head_size, bool flash) {
    constexpr int heads = 4;
    auto q              = ggml_new_tensor_3d(graph.ctx, GGML_TYPE_F32, head_size * heads, length, 1);
    auto k              = ggml_dup_tensor(graph.ctx, q);
    auto v              = ggml_dup_tensor(graph.ctx, q);
    graph.inputs        = {q, k, v};
    bool used_flash     = false;
    auto output         = ggml_ext_attention_ext(graph.ctx, backend, q, k, v, heads, nullptr, false, flash, 1.f, false, &used_flash);
    graph.output        = flash && !used_flash ? nullptr : output;
}

FlashAttentionAutoAction sd_flash_attention_auto_action(ggml_backend_t backend, FlashAttentionWorkload workload) {
    if (backend == nullptr) {
        return FlashAttentionAutoAction::off;
    }
    const char* name          = ggml_backend_name(backend);
    const char* workload_name = sd_flash_attention_workload_name(workload);
    try {
        BackendProbeGraph capability(backend);
        if (capability.ctx == nullptr) {
            LOG_INFO("flash attention auto: %s, %s -> off (probe graph unavailable)", name, workload_name);
            return FlashAttentionAutoAction::off;
        }
        build_flash_attention_probe(capability, backend, 512, 64, true);
        const FlashAttentionAutoDecision decision =
            sd_flash_attention_auto_decision(backend_traits(backend, capability.supported()), workload);
        if (decision.action != FlashAttentionAutoAction::measure) {
            LOG_INFO("flash attention auto: %s, %s -> %s (%s)", name, workload_name,
                     decision.action == FlashAttentionAutoAction::on ? "on" : "off", decision.reason);
        }
        return decision.action;
    } catch (const std::exception& error) {
        LOG_WARN("flash attention auto: %s, %s -> off (probe failed: %s)", name, workload_name, error.what());
        return FlashAttentionAutoAction::off;
    }
}

bool sd_measure_flash_attention(ggml_backend_t backend, int n_threads) {
    if (backend == nullptr) {
        return false;
    }
    const char* name = ggml_backend_name(backend);
    try {
        std::vector<BackendProbeCase> cases;
        for (const auto& shape : {std::array<int, 2>{512, 64}, std::array<int, 2>{1024, 128}}) {
            BackendProbeCase test;
            test.build = [backend, shape](BackendProbeGraph& graph, bool candidate) {
                build_flash_attention_probe(graph, backend, shape[0], shape[1], candidate);
            };
            cases.push_back(std::move(test));
        }
        const auto result = sd_run_backend_probe(backend, n_threads, cases);
        if (!result.completed) {
            LOG_WARN("flash attention auto: %s -> off (%s)", name, result.error.c_str());
            return false;
        }
        LOG_INFO("flash attention auto: %s -> %s (probe: normal %.3f ms, flash %.3f ms)",
                 name, result.candidate_faster ? "on" : "off", result.reference_ms, result.candidate_ms);
        return result.candidate_faster;
    } catch (const std::exception& error) {
        LOG_WARN("flash attention auto: %s -> off (probe failed: %s)", name, error.what());
        return false;
    }
}
