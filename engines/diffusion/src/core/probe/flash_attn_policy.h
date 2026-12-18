#ifndef __SD_CORE_PROBE_FLASH_ATTN_POLICY_H__
#define __SD_CORE_PROBE_FLASH_ATTN_POLICY_H__

#include <cstring>
#include <initializer_list>
#include <set>
#include <sstream>
#include <string>

struct FlashAttentionBackendTraits {
    bool probe_graph_supported = false;
    bool cpu                   = false;
    bool cuda_mma              = false;
    bool hip_mma               = false;
    const char* registry_name  = nullptr;
    const char* description    = nullptr;
};

enum class FlashAttentionWorkload {
    denoiser,
    other,
};

enum class FlashAttentionAutoAction {
    off,
    on,
    measure,
};

struct FlashAttentionAutoDecision {
    FlashAttentionAutoAction action;
    const char* reason;
};

inline bool sd_flash_attention_description_has_tokens(const char* description,
                                                      std::initializer_list<const char*> required_tokens) {
    std::istringstream stream(description);
    std::set<std::string> tokens;
    std::string token;
    while (stream >> token) {
        tokens.insert(token);
    }
    for (const char* required : required_tokens) {
        if (tokens.count(required) == 0) {
            return false;
        }
    }
    return true;
}

inline const char* sd_flash_attention_workload_name(FlashAttentionWorkload workload) {
    return workload == FlashAttentionWorkload::denoiser ? "denoiser" : "other modules";
}

inline const char* sd_flash_attention_device_rule(const char* registry_name, const char* description, FlashAttentionWorkload workload) {
    if (registry_name == nullptr || description == nullptr) {
        return nullptr;
    }
    if (std::strcmp(registry_name, "Vulkan") == 0 &&
        sd_flash_attention_description_has_tokens(description, {"NVIDIA", "RTX"})) {
        return "Vulkan NVIDIA RTX";
    }
    if (workload == FlashAttentionWorkload::denoiser && std::strcmp(registry_name, "OpenCL") == 0 &&
        std::strstr(description, "Adreno") != nullptr) {
        return "OpenCL Adreno denoiser";
    }
    return nullptr;
}

inline FlashAttentionAutoDecision sd_flash_attention_auto_decision(const FlashAttentionBackendTraits& traits,
                                                                   FlashAttentionWorkload workload) {
    if (!traits.probe_graph_supported) {
        return {FlashAttentionAutoAction::off, "unsupported probe graph"};
    }
    if (traits.cpu) {
        return {FlashAttentionAutoAction::on, "CPU"};
    }
    if (traits.cuda_mma) {
        return {FlashAttentionAutoAction::on, "CUDA MMA"};
    }
    if (traits.hip_mma) {
        return {FlashAttentionAutoAction::on, "HIP MMA"};
    }
    if (const char* device_rule = sd_flash_attention_device_rule(traits.registry_name, traits.description, workload)) {
        return {FlashAttentionAutoAction::on, device_rule};
    }
    return {FlashAttentionAutoAction::measure, nullptr};
}

#endif  // __SD_CORE_PROBE_FLASH_ATTN_POLICY_H__
