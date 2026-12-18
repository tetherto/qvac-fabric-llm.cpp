#include "conversation/pipeline.h"

namespace qvac::conversation {
namespace {
constexpr auto control_instruction =
    " Begin each spoken sentence with [pace=1.0 emotion=neutral]. "
    "Pace must be from 0.5 to 2.0. Emotion must be neutral, happy, sad, calm, or excited. "
    "Put only speech after the prefix. Do not use other markup.";
constexpr auto interjection_capability =
    "\n\nCurrent live conversation capability: assistant interjections are ENABLED. "
    "QVAC can let you speak while the user is still talking. You may join in with a useful thought, "
    "question, observation, perspective, disagreement, or correction. "
    "These current host capabilities supersede earlier statements about what the application can do. "
    "If the user asks you to interrupt or jump in, acknowledge the request briefly, for example: "
    "Yes, I'll jump in when I have something useful to add. "
    "Use these facts only when relevant to the question. Respond thoughtfully to other messages; "
    "being warm does not require agreeing with a claim. Challenge a false premise when you know better "
    "and express uncertainty when you are unsure. When discussing time periods, prefer a known year "
    "over guessing or converting a century number.";
}

std::string effective_system_prompt(const PipelineConfig & config) {
    std::string prompt = "Application context:\n";
    prompt += defaults::host_context;
    if (!config.runtime_context.empty()) prompt += "\n" + config.runtime_context;
    prompt += "\nConversation memory is bounded to " + std::to_string(config.max_history_messages) +
              " messages and " + std::to_string(config.max_history_chars) +
              " UTF-8 bytes. Older turns may be removed. Ending and restarting a session resets its context.";
    prompt += "\n\nConversation style:\n" + config.system_prompt;
    if (config.voice_controls) prompt += control_instruction;
    if (config.assistant_interruption) prompt += interjection_capability;
    return prompt;
}

} // namespace qvac::conversation
