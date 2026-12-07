#pragma once

#include <string>
#include <stdexcept>

namespace qvac::conversation::detail {

inline bool supports_reasoning(const std::string & chat_template) {
    // Nonthinking instruct templates can remove historical <think> spans.
    // Only the generation branch can establish a reasoning assistant prefix.
    const auto generation_branch = chat_template.rfind("add_generation_prompt");
    return generation_branch != std::string::npos &&
           (chat_template.find("<think>", generation_branch) != std::string::npos ||
            chat_template.find("enable_thinking", generation_branch) != std::string::npos);
}

inline std::string fast_assistant_prefill(const std::string & model_template) {
    // Thinking-enabled templates need an empty private span for immediate speech.
    return supports_reasoning(model_template) ? "<think>\n\n</think>\n\n" : "";
}

inline void validate_reasoning_capability(bool enabled, const std::string & model_template) {
    if (enabled && !supports_reasoning(model_template)) {
        throw std::invalid_argument("Private reasoning requires a thinking-capable model; this GGUF's generation template is non-thinking");
    }
}

struct GenerationBudget {
    int answer_tokens;
    int private_tokens = 0;
    bool shared_total = false;

    int reserved_tokens() const { return answer_tokens + (shared_total ? 0 : private_tokens); }
    int remaining_answer_tokens(int used_private) const {
        return shared_total ? answer_tokens - used_private : answer_tokens;
    }
};

} // namespace qvac::conversation::detail
