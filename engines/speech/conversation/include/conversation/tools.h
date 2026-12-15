#pragma once

#include <functional>
#include <string>
#include <string_view>

namespace qvac::conversation {

class Cancellation;

struct ConversationTool {
    std::string name;
    std::string description;
    // Closed JSON object schema with scalar properties, required names, and optional enums.
    // The handler enforces application permissions and domain-specific rules.
    std::string parameters_json;
    // Called synchronously on the generation thread. Return UTF-8 text or serialized JSON.
    std::function<std::string(std::string_view, Cancellation &)> handler;
    // Read-only tools can run again with identical arguments in the same turn.
    bool read_only = false;
};

} // namespace qvac::conversation
