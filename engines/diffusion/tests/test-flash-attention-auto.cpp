#include "core/probe/flash_attn_policy.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

    constexpr const char* ADRENO_830          = "QUALCOMM Adreno(TM) 830";
    constexpr const char* ADRENO_840          = "QUALCOMM Adreno(TM) 840";
    constexpr const char* INTEL_ARC           = "Intel(R) Arc(TM) A770 Graphics";
    constexpr const char* NVIDIA_RTX          = "NVIDIA GeForce RTX 4090";
    constexpr const char* NVIDIA_GTX          = "NVIDIA GeForce GTX 1080";
    constexpr const char* ADRENO_VULKAN       = "Adreno (TM) 830";
    constexpr const char* OPENCL_REGISTRY     = "OpenCL";
    constexpr const char* VULKAN_REGISTRY     = "Vulkan";
    constexpr const char* CUDA_REGISTRY       = "CUDA";
    constexpr FlashAttentionWorkload DENOISER = FlashAttentionWorkload::denoiser;
    constexpr FlashAttentionWorkload OTHER    = FlashAttentionWorkload::other;

    struct RuleCase {
        const char* registry_name;
        const char* description;
        FlashAttentionWorkload workload;
        const char* expected_rule;
    };

    struct DecisionCase {
        const char* name;
        FlashAttentionBackendTraits traits;
        FlashAttentionWorkload workload;
        FlashAttentionAutoAction expected_action;
    };

    const std::vector<RuleCase>& rule_cases() {
        static const std::vector<RuleCase> cases = {
            {OPENCL_REGISTRY, ADRENO_830, DENOISER, "OpenCL Adreno denoiser"},
            {OPENCL_REGISTRY, ADRENO_840, DENOISER, "OpenCL Adreno denoiser"},
            {OPENCL_REGISTRY, ADRENO_830, OTHER, nullptr},
            {OPENCL_REGISTRY, INTEL_ARC, DENOISER, nullptr},
            {VULKAN_REGISTRY, NVIDIA_RTX, DENOISER, "Vulkan NVIDIA RTX"},
            {VULKAN_REGISTRY, NVIDIA_RTX, OTHER, "Vulkan NVIDIA RTX"},
            {VULKAN_REGISTRY, NVIDIA_GTX, DENOISER, nullptr},
            {VULKAN_REGISTRY, ADRENO_VULKAN, DENOISER, nullptr},
            {CUDA_REGISTRY, NVIDIA_RTX, DENOISER, nullptr},
            {OPENCL_REGISTRY, nullptr, DENOISER, nullptr},
            {nullptr, ADRENO_830, DENOISER, nullptr},
        };
        return cases;
    }

    FlashAttentionBackendTraits gpu_traits(const char* registry_name, const char* description, bool supported) {
        FlashAttentionBackendTraits traits;
        traits.probe_graph_supported = supported;
        traits.registry_name         = registry_name;
        traits.description           = description;
        return traits;
    }

    FlashAttentionBackendTraits cpu_traits() {
        FlashAttentionBackendTraits traits;
        traits.probe_graph_supported = true;
        traits.cpu                   = true;
        return traits;
    }

    const std::vector<DecisionCase>& decision_cases() {
        static const std::vector<DecisionCase> cases = {
            {"supported Adreno denoiser skips timing", gpu_traits(OPENCL_REGISTRY, ADRENO_830, true), DENOISER, FlashAttentionAutoAction::on},
            {"supported Adreno other modules are timed", gpu_traits(OPENCL_REGISTRY, ADRENO_830, true), OTHER, FlashAttentionAutoAction::measure},
            {"unsupported Adreno denoiser stays off", gpu_traits(OPENCL_REGISTRY, ADRENO_830, false), DENOISER, FlashAttentionAutoAction::off},
            {"unsupported Adreno other modules stay off", gpu_traits(OPENCL_REGISTRY, ADRENO_830, false), OTHER, FlashAttentionAutoAction::off},
            {"other OpenCL device is timed", gpu_traits(OPENCL_REGISTRY, INTEL_ARC, true), DENOISER, FlashAttentionAutoAction::measure},
            {"Vulkan RTX skips timing", gpu_traits(VULKAN_REGISTRY, NVIDIA_RTX, true), OTHER, FlashAttentionAutoAction::on},
            {"Vulkan GTX is timed", gpu_traits(VULKAN_REGISTRY, NVIDIA_GTX, true), DENOISER, FlashAttentionAutoAction::measure},
            {"CPU skips timing", cpu_traits(), OTHER, FlashAttentionAutoAction::on},
        };
        return cases;
    }

    const char* printable(const char* text) {
        return text == nullptr ? "(null)" : text;
    }

    const char* action_name(FlashAttentionAutoAction action) {
        switch (action) {
            case FlashAttentionAutoAction::off:
                return "off";
            case FlashAttentionAutoAction::on:
                return "on";
            case FlashAttentionAutoAction::measure:
                return "measure";
        }
        return "unknown";
    }

    bool same_rule(const char* actual, const char* expected) {
        if (actual == nullptr || expected == nullptr) {
            return actual == expected;
        }
        return std::strcmp(actual, expected) == 0;
    }

    int count_rule_failures() {
        int failures = 0;
        for (const RuleCase& rule_case : rule_cases()) {
            const char* actual = sd_flash_attention_device_rule(rule_case.registry_name, rule_case.description, rule_case.workload);
            if (!same_rule(actual, rule_case.expected_rule)) {
                fprintf(stderr, "%s / %s / %s: expected %s, got %s\n", printable(rule_case.registry_name),
                        printable(rule_case.description), sd_flash_attention_workload_name(rule_case.workload),
                        printable(rule_case.expected_rule), printable(actual));
                ++failures;
            }
        }
        return failures;
    }

    int count_decision_failures() {
        int failures = 0;
        for (const DecisionCase& decision_case : decision_cases()) {
            const FlashAttentionAutoDecision decision = sd_flash_attention_auto_decision(decision_case.traits, decision_case.workload);
            if (decision.action != decision_case.expected_action) {
                fprintf(stderr, "%s: expected %s, got %s\n", decision_case.name,
                        action_name(decision_case.expected_action), action_name(decision.action));
                ++failures;
            }
        }
        return failures;
    }

}  // namespace

int main() {
    return count_rule_failures() + count_decision_failures() == 0 ? 0 : 1;
}
