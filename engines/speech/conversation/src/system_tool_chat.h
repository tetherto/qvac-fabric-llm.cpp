#pragma once

#include "response_filter.h"
#include "tool_registry.h"

namespace qvac::conversation::detail {

constexpr std::size_t maximum_tool_payload_bytes = 20 * 1024;

// The shared Qwen parser can expose partial calls during streaming. Only submit
// a complete bounded frame, and keep its unparsed bytes out of the speech callback.
inline void parse_tool_frame(ToolReply & reply, const ResponseFilter & output,
                             common_chat_session & chat, bool allow_tools, bool reasoning = false) {
    using Frame = ResponseFilter::ToolFrame;
    const auto frame = output.tool_frame();
    if (frame == Frame::none) return;
    reply.status = ToolReplyStatus::rejected;
    if (frame == Frame::incomplete) {
        reply.error = "The tool call was incomplete.";
    } else if (frame == Frame::oversized) {
        reply.error = "The tool call exceeded the size limit.";
    } else if (frame == Frame::complete && allow_tools) {
        try {
            const auto & message = chat.finish(
                common_chat_input(std::string(reasoning ? "</think><tool_call>" : "<tool_call>") + output.tool_payload() + "</tool_call>"));
            if (message.tool_calls.size() == 1 && message.content.empty()) {
                reply.message.tool_calls = message.tool_calls;
                reply.status = ToolReplyStatus::call;
                return;
            }
        } catch (const std::runtime_error &) {
            // The shared parser rejects unknown tools and invalid syntax.
        }
        reply.error = "The tool call was malformed or requested an unavailable tool.";
    } else {
        reply.error = "Unexpected tool markup in the reply.";
    }
}

} // namespace qvac::conversation::detail
