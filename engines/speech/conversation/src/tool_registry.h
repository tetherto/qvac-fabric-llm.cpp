#pragma once

#include "conversation/adapters.h"
#include "chat.h"

#include <json.hpp>

namespace qvac::conversation {

using ToolJson = nlohmann::json;

enum class ToolReplyStatus { text, call, rejected, context_limit, stopped };

struct ToolReply {
    common_chat_msg message;
    ToolReplyStatus status = ToolReplyStatus::text;
    std::string error;
};

using ToolInference = std::function<ToolReply(const std::vector<common_chat_msg> &,
                                             const std::vector<common_chat_tool> &,
                                             const TokenCallback &, std::string_view)>;

class ToolRegistry {
public:
    explicit ToolRegistry(const std::vector<ConversationTool> & tools);
    bool empty() const { return tools_.empty(); }
    const std::vector<common_chat_tool> & definitions() const { return definitions_; }
    void run_turn(const TokenCallback &, Cancellation &, const ToolInference &, const TokenCallback & fallback = {}) const;

private:
    struct RegisteredTool {
        ToolJson schema;
        decltype(ConversationTool::handler) handler;
        bool read_only;
    };

    std::vector<RegisteredTool> tools_;
    std::vector<common_chat_tool> definitions_;
};

} // namespace qvac::conversation
