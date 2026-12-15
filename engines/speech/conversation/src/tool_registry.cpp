#include "tool_registry.h"
#include "chat-peg-parser.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace qvac::conversation {
namespace {

constexpr int maximum_tool_calls = 12;
constexpr std::size_t maximum_tool_name_length = 64;
constexpr std::size_t maximum_registered_tools = 16;
constexpr std::size_t maximum_properties = 16;
constexpr std::size_t maximum_definition_bytes = 32 * 1024;
constexpr std::size_t maximum_result_bytes = 24 * 1024;
constexpr int maximum_argument_depth = 1;
constexpr int maximum_schema_depth = 4;
constexpr auto no_tool_reply = "I couldn't finish the reply using the available tool information.";

bool valid_tool_name(std::string_view name) {
    constexpr std::string_view allowed = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-";
    return !name.empty() && name.size() <= maximum_tool_name_length && name.find_first_not_of(allowed) == name.npos;
}

ToolJson parse_json(std::string_view text, int max_depth) {
    std::vector<std::unordered_set<std::string>> object_keys;
    try {
        return ToolJson::parse(text, [&](int depth, ToolJson::parse_event_t event, ToolJson & value) {
            using Event = ToolJson::parse_event_t;
            if (depth > max_depth) throw std::invalid_argument("Unsupported JSON depth");
            if (event == Event::object_start) object_keys.emplace_back();
            if (event == Event::object_end) object_keys.pop_back();
            if (event == Event::key && !object_keys.back().insert(value.get<std::string>()).second) {
                throw std::invalid_argument("Duplicate JSON property");
            }
            return true;
        }, false);
    } catch (const std::invalid_argument &) {
        return ToolJson::value_t::discarded;
    }
}

bool has_type(const ToolJson & value, const std::string & type) {
    if (type == "string") return value.is_string();
    if (type == "boolean") return value.is_boolean();
    if (type == "integer") return value.is_number_integer();
    if (type == "number") return value.is_number();
    return type == "null" && value.is_null();
}

bool valid_property(const ToolJson & property) {
    if (!property.is_object() || !property.contains("type") || !property.at("type").is_string()) return false;
    const auto type = property.at("type").get<std::string>();
    if (type != "string" && type != "boolean" && type != "integer" && type != "number" && type != "null") return false;
    for (const auto & entry : property.items()) {
        if (entry.key() == "type") continue;
        if (entry.key() == "description" && entry.value().is_string()) continue;
        if (entry.key() == "enum" && entry.value().is_array() && !entry.value().empty() &&
            std::all_of(entry.value().begin(), entry.value().end(), [&](const ToolJson & option) {
                return has_type(option, type);
            })) continue;
        return false;
    }
    return true;
}

bool supported_schema(const ToolJson & schema) {
    if (!schema.is_object() || schema.value("type", ToolJson{}) != "object") return false;
    const auto properties = schema.value("properties", ToolJson::object());
    const auto required = schema.value("required", ToolJson::array());
    if (!properties.is_object() || properties.size() > maximum_properties ||
        !required.is_array() || required.size() > COMMON_CHAT_MAX_PERMUTE ||
        schema.value("additionalProperties", ToolJson(false)) != false ||
        !schema.value("description", ToolJson("")).is_string()) return false;

    auto keys = schema;
    for (const auto * key : {"type", "properties", "required", "additionalProperties", "description"}) keys.erase(key);
    if (!keys.empty()) return false;
    for (const auto & property : properties.items()) {
        if (!valid_tool_name(property.key()) || !valid_property(property.value())) return false;
    }
    std::unordered_set<std::string> names;
    return std::all_of(required.begin(), required.end(), [&](const ToolJson & name) {
        return name.is_string() && properties.contains(name.get<std::string>()) &&
            names.insert(name.get<std::string>()).second;
    });
}

ToolJson normalize_schema(const ConversationTool & tool) {
    auto schema = parse_json(tool.parameters_json, maximum_schema_depth);
    if (!supported_schema(schema)) {
        throw std::invalid_argument("Tool " + tool.name + " requires a supported closed object schema.");
    }
    schema["additionalProperties"] = false;
    return schema;
}

bool valid_arguments(const ToolJson & args, const ToolJson & schema) {
    if (!args.is_object()) return false;
    const auto properties = schema.value("properties", ToolJson::object());
    for (const auto & name : schema.value("required", ToolJson::array())) {
        if (!args.contains(name.get<std::string>())) return false;
    }
    for (const auto & entry : args.items()) {
        const auto property = properties.find(entry.key());
        if (property == properties.end() || !has_type(entry.value(), property->at("type").get<std::string>())) return false;
        const auto options = property->find("enum");
        if (options != property->end() && std::find(options->begin(), options->end(), entry.value()) == options->end()) return false;
    }
    return true;
}

std::string error_result(const char * message) {
    return ToolJson({{"error", message}}).dump();
}

std::string invoke_handler(const decltype(ConversationTool::handler) & handler, const std::string & arguments, Cancellation & cancellation) {
    std::string result;
    try {
        result = handler(arguments, cancellation);
    } catch (...) {
        return error_result("The tool handler failed. Its action may have been applied.");
    }
    if (result.size() > maximum_result_bytes) return error_result("The tool ran but its result exceeded the size limit.");
    try {
        ToolJson(result).dump();
    } catch (const ToolJson::type_error &) {
        return error_result("The tool returned invalid UTF-8 text.");
    }
    return result;
}

void append_result(std::vector<common_chat_msg> & history, common_chat_msg assistant, std::string result, int index) {
    auto & call = assistant.tool_calls.front();
    // Some templates require exactly nine alphanumeric characters.
    constexpr int four_digit_id_base = 1000;
    if (call.id.empty()) call.id = "callA" + std::to_string(four_digit_id_base + index);
    common_chat_msg response;
    response.role = "tool";
    response.tool_call_id = assistant.tool_calls.front().id;
    response.tool_name = assistant.tool_calls.front().name;
    response.content = std::move(result);
    history.push_back(std::move(assistant));
    history.push_back(std::move(response));
}

} // namespace

ToolRegistry::ToolRegistry(const std::vector<ConversationTool> & tools) {
    if (tools.size() > maximum_registered_tools) throw std::invalid_argument("Too many registered tools.");
    std::unordered_set<std::string> names;
    std::size_t definition_bytes = 0;
    for (const auto & tool : tools) {
        if (!valid_tool_name(tool.name) || !tool.handler || !names.insert(tool.name).second) {
            throw std::invalid_argument("Tools require unique names and callable handlers.");
        }
        for (const auto * field : {&tool.name, &tool.description, &tool.parameters_json}) {
            if (field->size() > maximum_definition_bytes - definition_bytes) {
                throw std::invalid_argument("Tool definitions exceed the byte limit.");
            }
            definition_bytes += field->size();
        }
        auto schema = normalize_schema(tool);
        common_chat_tool definition{tool.name, tool.description, schema.dump()};
        definitions_.push_back(std::move(definition));
        tools_.push_back({std::move(schema), tool.handler, tool.read_only});
    }
}

void ToolRegistry::run_turn(const TokenCallback & reply, Cancellation & cancellation, const ToolInference & infer,
                            const TokenCallback & fallback) const {
    std::vector<common_chat_msg> history;
    std::vector<std::pair<std::string, ToolJson>> invocations;
    std::string recovery = "The tool call limit was reached.";
    for (int count = 0; count < maximum_tool_calls && !cancellation.cancelled(); ++count) {
        auto answer = infer(history, definitions_, reply, {});
        if (cancellation.cancelled() || answer.status == ToolReplyStatus::stopped) return;
        if (answer.status == ToolReplyStatus::text && answer.message.content.find_first_not_of(" \t\r\n") != std::string::npos) return;
        if (answer.status != ToolReplyStatus::call || answer.message.tool_calls.size() != 1) {
            if (!answer.message.content.empty()) {
                answer.message.tool_calls.clear();
                history.push_back(std::move(answer.message));
            }
            recovery = answer.error.empty() ? "No usable reply was generated." : answer.error;
            break;
        }

        auto & call = answer.message.tool_calls.front();
        const auto tool = std::find_if(definitions_.begin(), definitions_.end(), [&](const common_chat_tool & definition) {
            return definition.name == call.name;
        });
        if (tool == definitions_.end()) {
            recovery = "The requested tool is unavailable.";
            break;
        }
        auto args = parse_json(call.arguments, maximum_argument_depth);
        if (!args.is_object()) {
            recovery = "The tool arguments were malformed.";
            break;
        }
        const auto & registered = tools_.at(static_cast<std::size_t>(tool - definitions_.begin()));
        call.arguments = args.dump();
        std::string result;
        if (!valid_arguments(args, registered.schema)) {
            result = error_result("Arguments did not match the tool schema.");
        } else if (!registered.read_only &&
                   std::find(invocations.begin(), invocations.end(), std::make_pair(call.name, args)) != invocations.end()) {
            result = error_result("This call was already attempted in this turn. Use the earlier result.");
        } else {
            if (cancellation.cancelled()) return;
            if (!registered.read_only) invocations.emplace_back(call.name, std::move(args));
            result = invoke_handler(registered.handler, call.arguments, cancellation);
        }
        if (cancellation.cancelled()) return;
        append_result(history, std::move(answer.message), std::move(result), count + 1);
    }
    if (cancellation.cancelled()) return;
    const auto answer = infer(history, {}, reply, recovery);
    if (!cancellation.cancelled() && answer.status != ToolReplyStatus::stopped &&
        answer.message.content.find_first_not_of(" \t\r\n") == std::string::npos) {
        (fallback ? fallback : reply)(no_tool_reply);
    }
}

} // namespace qvac::conversation
