#include "system_tool_chat.h"
#include "host_tools.h"
#include "workspace_publish.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <thread>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#endif
#include <iostream>
#include <stdexcept>

using namespace qvac::conversation;
namespace fs = std::filesystem;

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

struct Workspace {
    fs::path path = fs::temp_directory_path() /
        ("qvac-system-tools-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Workspace() { fs::create_directory(path); }
    ~Workspace() { std::error_code error; fs::remove_all(path, error); }
};

ToolReply call(const std::string & name, const ToolJson & args) {
    ToolReply answer;
    answer.status = ToolReplyStatus::call;
    answer.message.role = "assistant";
    answer.message.tool_calls.push_back({name, args.dump(), {}});
    return answer;
}

void test_workspace_turn() {
    Workspace workspace;
    std::ofstream(workspace.path / "notes.txt") << "Collection notes";
    ToolRegistry tools(app::make_host_tools(false, workspace.path.u8string()));
    Cancellation cancellation;
    int step = 0;
    tools.run_turn([](const std::string &) { return true; },
        cancellation, [&](const auto & messages, const auto & schema, const TokenCallback & reply, std::string_view recovery) {
            require(recovery.empty() && schema.size() == 4, "Unexpected workspace tools");
            const std::string latest = messages.empty() ? std::string{} : messages.back().content;
            switch (step++) {
                case 0: return call("list_files", ToolJson::object());
                case 1:
                    require(ToolJson::parse(latest).at("files") == ToolJson::array({"notes.txt"}), "List missed file");
                    return call("read_file", {{"filename", "notes.txt"}});
                case 2:
                    require(ToolJson::parse(latest).at("content") == "Collection notes", "Read returned wrong file");
                    return call("write_document", {{"filename", "report.html"}, {"content", "<p>Collection notes</p>"}});
                case 3:
                    require(latest == "Saved report.html.", "Write did not publish");
                    return call("write_document", {{"filename", "report.html"}, {"content", "overwrite"}});
                case 4:
                    require(ToolJson::parse(latest).contains("error"), "Write overwrote an existing report");
                    return call("read_file", {{"filename", "../report.html"}});
                case 5:
                    require(ToolJson::parse(latest).contains("error"), "Read allowed traversal");
                    return call("read_file", {{"filename", "report.html"}});
                case 6:
                    require(ToolJson::parse(latest).at("content") == "<p>Collection notes</p>", "Saved report was corrupted");
                    return call("write_document", {{"filename", "report.html"}, {"content", "<p>Updated notes</p>"}, {"replace", true}});
                case 7:
                    require(ToolJson::parse(latest).at("error").get<std::string>().find("host") != std::string::npos,
                            "A model-supplied replace flag bypassed host authorization");
                    return call("read_file", {{"filename", "report.html"}});
                default:
                    require(ToolJson::parse(latest).at("content") == "<p>Collection notes</p>", "The unauthorized update changed the document");
                    reply("The report is ready.");
                    ToolReply answer;
                    answer.message.content = "The report is ready.";
                    return answer;
            }
        });
    require(step == 9, "Tool turn stopped before it completed");
}

void test_concurrent_workspace_creation_is_preserved() {
    Workspace workspace;
    const auto destination = workspace.path / "report.txt";
    const auto staged = workspace.path / "staged.txt";
    require(!fs::exists(destination), "Test destination already existed");
    std::ofstream(staged) << "tool";
    std::thread writer([&] { std::ofstream(destination) << "other writer"; });
    writer.join();
#if defined(_WIN32)
    const auto directory = CreateFileW(workspace.path.c_str(), FILE_LIST_DIRECTORY | FILE_TRAVERSE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    const auto file = CreateFileW(staged.c_str(), DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    require(directory != INVALID_HANDLE_VALUE && file != INVALID_HANDLE_VALUE, "Could not open publication fixture");
    const bool published = app::detail::publish_document(directory, file, destination.filename().native(), false);
    CloseHandle(file);
    CloseHandle(directory);
#elif defined(__unix__) || defined(__APPLE__)
    const auto directory = ::open(workspace.path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    require(directory >= 0, "Could not open publication fixture");
    const bool published = app::detail::publish_document(directory, staged.filename().c_str(), destination.filename().c_str(), false);
    ::close(directory);
#else
    const bool published = false;
#endif
    require(!published, "Publication overwrote a competing file");
    std::ifstream input(destination);
    const std::string content{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    require(content == "other writer", "The competing file's content changed");
}

void test_workspace_operations_use_the_pinned_directory() {
    Workspace workspace;
    const auto active = workspace.path / "active";
    const auto moved = workspace.path / "moved";
    fs::create_directories(active);
    std::ofstream(active / "report.txt") << "original workspace";
    auto tools = app::make_host_tools(false, active.u8string(), {"report.txt", {}});
    fs::rename(active, moved);
    fs::create_directory(active);
    std::ofstream(active / "report.txt") << "outside workspace";
    std::ofstream(active / "replacement-only.txt") << "outside workspace";
#if defined(__unix__) || defined(__APPLE__)
    fs::create_symlink(active / "report.txt", moved / "link.txt");
#endif
    std::ofstream(moved / "different.txt") << "pinned workspace";
    std::ofstream(moved / "large.txt") << std::string(17 * 1024, 'x');
    Cancellation cancellation;
    const auto invoke = [&](const char * name, const ToolJson & args) {
        const auto tool = std::find_if(tools.begin(), tools.end(), [&](const ConversationTool & item) {
            return item.name == name;
        });
        require(tool != tools.end(), "Workspace tool was not registered");
        return tool->handler(args.dump(), cancellation);
    };
    const auto read = [&](const char * name) {
        return ToolJson::parse(invoke("read_file", {{"filename", name}}));
    };
    require(read("report.txt").at("content") == "original workspace", "Read escaped the pinned directory");
#if defined(__unix__) || defined(__APPLE__)
    require(read("link.txt").contains("error"), "Read followed a workspace symlink");
#endif
    require(read("large.txt").contains("error"), "Read accepted an oversized file");
    const auto files = ToolJson::parse(invoke("list_files", ToolJson::object())).at("files");
    require(files == ToolJson::array({"different.txt", "large.txt", "report.txt"}), "Listing escaped the pinned directory");
    require(invoke("write_document", {{"filename", "report.txt"}, {"content", "updated"}, {"replace", true}}) ==
        "Saved report.txt.", "Replacement did not use the pinned directory");
    require(read("report.txt").at("content") == "updated", "Write and read used different workspaces");
    require(ToolJson::parse(invoke("write_document", {{"filename", "different.txt"}, {"content", "wrong"}, {"replace", true}}))
            .contains("error"), "Authorization for one filename allowed replacement of another");
    std::ifstream outside(active / "report.txt");
    require(std::string(std::istreambuf_iterator<char>(outside), {}) == "outside workspace",
            "Replacement changed the new directory");
    require(invoke("write_document", {{"filename", "new.txt"}, {"content", "new"}}) == "Saved new.txt." &&
            fs::exists(moved / "new.txt") && !fs::exists(active / "new.txt"), "Creation escaped the pinned directory");
#if defined(__APPLE__)
    require(ToolJson::parse(invoke("open_document", {{"filename", "replacement-only.txt"}})).contains("error"),
            "Opening a document used the replacement directory");
#endif
}

std::string invoke_tool(const std::vector<ConversationTool> & tools, std::string_view name, const ToolJson & args) {
    const auto tool = std::find_if(tools.begin(), tools.end(), [&](const auto & entry) { return entry.name == name; });
    require(tool != tools.end(), "Workspace tool was not registered");
    Cancellation cancellation;
    return tool->handler(args.dump(), cancellation);
}

void test_unicode_workspace_pages() {
    Workspace workspace;
    const auto tools = app::make_host_tools(false, workspace.path.u8string());
    const std::string unicode = u8"r\u00e9sum\u00e9-\u97f3\u58f0.txt";
    require(invoke_tool(tools, "write_document", {{"filename", unicode}, {"content", "Unicode round trip"}}) ==
            "Saved " + unicode + ".", "Could not write a UTF-8 filename");
    const auto read = ToolJson::parse(invoke_tool(tools, "read_file", {{"filename", unicode}}));
    require(read.at("filename") == unicode && read.at("content") == "Unicode round trip", "UTF-8 filename did not round-trip");

    std::vector<std::string> expected{unicode};
    constexpr int file_count = 150;
    for (int i = 0; i < file_count; ++i) {
        const auto filename = "note-" + std::to_string(i) + '-' + std::string(180, 'x') + ".txt";
        std::ofstream(workspace.path / filename) << i;
        expected.push_back(filename);
    }
    std::sort(expected.begin(), expected.end());

    std::vector<std::string> received;
    ToolJson args = ToolJson::object();
    int pages = 0;
    for (;;) {
        const auto result = invoke_tool(tools, "list_files", args);
        require(result.size() <= 4 * 1024, "A workspace page exceeded its byte budget");
        const auto page = ToolJson::parse(result);
        const auto files = page.at("files").get<std::vector<std::string>>();
        require(!files.empty() && ++pages <= file_count, "Workspace pagination made no progress");
        received.insert(received.end(), files.begin(), files.end());
        if (page.at("next_page").is_null()) break;
        args["after"] = page.at("next_page");
    }
    require(pages > 1 && received == expected, "Pagination skipped, duplicated, or corrupted filenames");
}

#if defined(__APPLE__)
void test_document_launch_uses_private_snapshot() {
    Workspace workspace;
    const auto original = workspace.path / "report.txt";
    const std::string verified = "verified contents" + std::string(18 * 1024, 'x');
    std::ofstream(original) << verified;
    bool launched = false;
    app::WorkspaceToolOptions options;
    options.launch_document = [&](const fs::path & snapshot) {
        fs::rename(original, workspace.path / "moved.txt");
        std::ofstream(original) << "replacement";
        std::ifstream input(snapshot);
        const std::string contents(std::istreambuf_iterator<char>(input), {});
        require(snapshot.parent_path() != workspace.path && contents == verified,
                "Document launch reopened the workspace path");
        launched = true;
        fs::remove_all(snapshot.parent_path());
    };
    const auto tools = app::make_host_tools(false, workspace.path.u8string(), options);
    require(invoke_tool(tools, "open_document", {{"filename", "report.txt"}}) == "Opened a copy of report.txt." && launched,
            "Private document snapshot was not handed to the launcher");
}
#endif

common_chat_templates_ptr load_template(const char * path) {
    std::ifstream file(path);
    require(file.good(), "Chat template fixture is unavailable");
    const std::string source{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    return common_chat_templates_init(nullptr, source);
}

common_chat_session test_chat(const common_chat_templates * templates, const common_chat_templates_inputs & inputs) {
    common_chat_session_params params;
    params.require_complete_tool_calls = true;
    params.track_content_source = true;
    return {templates, nullptr, inputs, params};
}

ToolReply parse_reply(common_chat_session chat, std::string_view raw, const TokenCallback & emit,
                      bool complete = true, bool allow_tools = true) {
    detail::ChatOutput output(chat, emit, allow_tools);
    for (const char byte : raw) {
        if (!output.consume(std::string(1, byte), LLAMA_TOKEN_NULL)) break;
    }
    return output.finish(complete);
}

void test_native_tool_markup() {
    const auto templates = load_template(CONVERSATION_QWEN4_TEMPLATE);
    detail::require_tool_support(templates.get());
    common_chat_templates_inputs inputs;
    common_chat_msg user;
    user.role = "user";
    user.content = "Make a page.";
    inputs.messages.push_back(user);
    inputs.tools.push_back({"write_document", "Write an HTML document.",
        R"({"type":"object","properties":{"filename":{"type":"string"},"content":{"type":"string"},"replace":{"type":"boolean"}},"required":["filename","content"],"additionalProperties":false})"});
    inputs.enable_thinking = false;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    const auto chat = test_chat(templates.get(), inputs);
    require(chat.prompt().str().find("write_document") != std::string::npos, "Template omitted the registered tool");
    std::string spoken;
    const auto emit = [&](const std::string & piece) { spoken += piece; return true; };
    const std::string raw_call = "<tool_call>\n<function=write_document>\n<parameter=filename>\nreport.html\n</parameter>\n"
        "<parameter=content>\n<p>First line</p>\n<p>Second line</p>\n</parameter>\n"
        "<parameter=replace>\ntrue\n</parameter>\n</function>\n</tool_call>";
    const auto parsed = parse_reply(chat, "I'll write it. " + raw_call, emit);
    require(spoken.find("I'll write it.") == 0 && spoken.find('<') == std::string::npos &&
            parsed.status == ToolReplyStatus::call, "Valid tool reply did not stream: " + spoken + " " + parsed.error);
    const auto arguments = ToolJson::parse(parsed.message.tool_calls.front().arguments);
    require(arguments.at("replace") == true && arguments.at("content") == "<p>First line</p>\n<p>Second line</p>",
            "Native Qwen4 parsing lost multiline content or argument type");

    spoken.clear();
    for (const std::string invalid : {raw_call.substr(0, raw_call.find("</tool_call>")),
             std::string("<tool_call>\n<function=unknown>\n</function>\n</tool_call>"),
             std::string("<tool_call>\n<function=write_document>\n</function>\n</tool_call>"),
             "<tool_call>" + std::string(detail::maximum_tool_reply_bytes + 100, 'x') + "</tool_call>"}) {
        const auto rejected = parse_reply(chat, invalid, emit);
        require(rejected.status == ToolReplyStatus::rejected && rejected.message.tool_calls.empty() &&
                !rejected.error.empty() && spoken.empty(), "Invalid model output was accepted or spoken: " + invalid.substr(0, 80) + " / " + spoken + " / " +
                std::to_string(static_cast<int>(rejected.status)) + " / " + rejected.error);
    }

    common_chat_msg assistant = parsed.message;
    assistant.tool_calls.front().id = "test_call";
    common_chat_msg result;
    result.role = "tool";
    result.tool_call_id = "test_call";
    result.content = "Saved report.html.";
    inputs.messages.push_back(std::move(assistant));
    inputs.messages.push_back(std::move(result));
    inputs.tools.clear();
    inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE;
    const auto follow_up = common_chat_templates_apply(templates.get(), inputs).prompt.str();
    require(follow_up.find("<|im_start|>tool\nSaved report.html.") != std::string::npos &&
            follow_up.find("<tools>") == std::string::npos, "Tools-off follow-up lost a result or advertised tools");
}

void check_tool_recovery(const char * fixture, std::initializer_list<const char *> pieces) {
    const auto templates = load_template(fixture);
    common_chat_templates_inputs inputs;
    common_chat_msg user;
    user.role = "user";
    user.content = "Continue without calling any tools.";
    inputs.messages.push_back(user);
    inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE;
    inputs.enable_thinking = false;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    auto chat = test_chat(templates.get(), inputs);
    require(chat.grammar().empty() && !chat.tool_markers().empty(), "Recovery lost template markers or advertised tools");
    std::string spoken;
    const TokenCallback emit = [&](const std::string & piece) { spoken += piece; return true; };
    detail::ChatOutput output(chat, emit, false, 32, true);
    output.consume("I can help. ", LLAMA_TOKEN_NULL);
    for (const auto * piece : pieces) {
        if (!output.consume(piece, LLAMA_TOKEN_NULL)) break;
    }
    const auto reply = output.finish(true);
    require(reply.status == ToolReplyStatus::rejected && reply.message.tool_calls.empty() &&
            (spoken == "I can help." || spoken == "I can help. "),
            "A tool generated without definitions reached speech or dispatch: " + spoken);
}

void test_recovery_suppresses_tool_markup() {
    check_tool_recovery(CONVERSATION_QWEN4_TEMPLATE, {"<tool", "_call>\n", "<function=write_document>\n", "</tool_call>"});
    check_tool_recovery(CONVERSATION_MISTRAL_TEMPLATE, {"[TOOL_", "CALLS]", "write_document[ARGS]{}"});
    check_tool_recovery(CONVERSATION_GEMMA4_TEMPLATE, {"<|tool_", "call>", "call:write_document{}<tool_call|>"});
}

void test_listening_history_preserves_transcripts_in_alternating_template() {
    const auto templates = load_template(CONVERSATION_MISTRAL_NEMO_TEMPLATE);
    const std::vector<Message> history = {
        {"system", "Respond briefly."},
        {"user", "Earlier question."},
        {"assistant", "Earlier answer."},
        {"user", "Listening-only transcript."},
        {"user", "Now please respond."},
    };
    const auto inputs = detail::make_chat_inputs(history, {}, {}, {}, false);
    const auto chat = test_chat(templates.get(), inputs);
    const auto prompt = chat.prompt().str();
    require(prompt.find("[INST]Earlier question.[/INST]Earlier answer.") != std::string::npos,
            "Render changed a completed user and assistant turn");
    require(prompt.find("Listening-only transcript.\n\nNow please respond.[/INST]") != std::string::npos,
            "Render dropped or reordered one of the adjacent user transcripts");
}

void test_buffered_tokens_share_the_visible_budget() {
    const auto templates = load_template(CONVERSATION_GEMMA_TEMPLATE);
    common_chat_templates_inputs inputs;
    common_chat_msg user;
    user.role = "user";
    user.content = "Say hello.";
    inputs.messages.push_back(user);
    inputs.enable_thinking = false;
    auto chat = test_chat(templates.get(), inputs);
    std::vector<std::string> callbacks;
    const TokenCallback emit = [&](const std::string & piece) { callbacks.push_back(piece); return true; };
    detail::ChatOutput output(chat, emit, false, 2);
    require(output.consume("\xc3", LLAMA_TOKEN_NULL) && callbacks.empty(), "Parser did not buffer incomplete UTF-8");
    require(!output.consume("\xa9", LLAMA_TOKEN_NULL), "Both buffered tokens did not exhaust the visible budget");
    output.finish(true);
    require(callbacks == std::vector<std::string>{u8"\u00e9"} && output.visible_tokens() == 2,
            "One callback was charged for only one of two sampled tokens");

    callbacks.clear();
    auto limited_chat = test_chat(templates.get(), inputs);
    detail::ChatOutput limited(limited_chat, emit, false, 1);
    require(limited.consume("\xc3", LLAMA_TOKEN_NULL) && !limited.consume("\xa9", LLAMA_TOKEN_NULL),
            "A code point spanning more than the remaining budget did not stop generation");
    limited.finish(false);
    require(callbacks.empty() && limited.visible_tokens() == 0, "A clipped code point was emitted or charged");

    auto malformed_chat = test_chat(templates.get(), inputs);
    detail::ChatOutput malformed(malformed_chat, emit, false, 2);
    require(malformed.consume("\xe0", LLAMA_TOKEN_NULL) && malformed.consume("\xa0", LLAMA_TOKEN_NULL) &&
            !malformed.consume("a", LLAMA_TOKEN_NULL), "A replacement code point failed to account for its sampled bytes");
    malformed.finish(false);
    require(callbacks == std::vector<std::string>{u8"\ufffd"} && malformed.visible_tokens() == 2,
            "The replacement code point did not use both source tokens");
}

void test_mistral_tool_markup() {
    const auto templates = load_template(CONVERSATION_MISTRAL_TEMPLATE);
    detail::require_tool_support(templates.get());
    common_chat_templates_inputs inputs;
    common_chat_msg user;
    user.role = "user";
    user.content = "Look up order QV-742.";
    inputs.messages.push_back(user);
    inputs.tools.push_back({"lookup_order", "Look up an order.",
        R"({"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]})"});
    inputs.enable_thinking = false;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    const auto chat = test_chat(templates.get(), inputs);

    std::string spoken;
    const auto emit = [&](const std::string & piece) { spoken += piece; return true; };
    const auto raw_call = R"([TOOL_CALLS]lookup_order[CALL_ID]abc123DEF[ARGS]{"order_id":"QV-742"})";
    const auto parsed = parse_reply(chat, raw_call, emit);
    require(parsed.status == ToolReplyStatus::call && spoken.empty(),
            "Mistral tool request was rejected or spoken: " + spoken + " " + parsed.error);
    const auto & call = parsed.message.tool_calls.front();
    require(call.name == "lookup_order" && ToolJson::parse(call.arguments).at("order_id") == "QV-742",
            "Mistral tool arguments were not decoded");
    require(parse_reply(chat, raw_call, emit, false).status == ToolReplyStatus::rejected,
            "Tool dispatch was allowed after reaching the generation limit");
    require(parse_reply(chat, raw_call, emit, true, false).status == ToolReplyStatus::rejected,
            "Tool dispatch was allowed during recovery");

    ToolRegistry registry({{"lookup_order", "Look up an order.", inputs.tools.front().parameters,
        [](std::string_view, Cancellation &) { return "Delivered to Lisbon."; }}});
    Cancellation cancellation;
    registry.run_turn(emit, cancellation, [&](const auto & history, const auto &, const auto &, std::string_view) {
        if (history.empty()) return parsed;
        require(history.back().tool_call_id.size() == 9 &&
                history.back().tool_call_id == history.front().tool_calls.front().id, "Mistral tool IDs are incompatible");
        if (!call.id.empty()) require(history.back().tool_call_id == call.id, "Model-supplied tool ID was replaced");
        inputs.messages.insert(inputs.messages.end(), history.begin(), history.end());
        require(common_chat_templates_apply(templates.get(), inputs).prompt.str().find("Delivered to Lisbon.") != std::string::npos,
                "Mistral follow-up omitted the result");
        return parse_reply(test_chat(templates.get(), inputs), "It was delivered to Lisbon.", emit);
    });
    require(spoken == "It was delivered to Lisbon.", "Mistral final answer did not stream");

    common_chat_msg assistant;
    assistant.role = "assistant";
    assistant.content = "It was delivered to ";
    inputs.messages = {user, assistant};
    inputs.tools.clear();
    inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE;
    inputs.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
    spoken.clear();
    require(parse_reply(test_chat(templates.get(), inputs), "Lisbon.", emit, true, false).status == ToolReplyStatus::text &&
            spoken == "Lisbon.", "Assistant continuation repeated or dropped the prefilled answer: " + spoken);
}

void test_non_tool_template() {
    const auto templates = load_template(CONVERSATION_GEMMA_TEMPLATE);
    bool rejected = false;
    try {
        detail::require_tool_support(templates.get());
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Accepted tools for a non-tool template");
    common_chat_templates_inputs inputs;
    common_chat_msg user;
    user.role = "user";
    user.content = "Say hello.";
    inputs.messages.push_back(user);
    inputs.enable_thinking = false;
    const auto chat = test_chat(templates.get(), inputs);
    std::string spoken;
    const auto emit = [&](const std::string & piece) { spoken += piece; return true; };
    require(parse_reply(chat, "Hello there.", emit, true, false).status == ToolReplyStatus::text &&
            spoken == "Hello there.", "A non-tool model did not stream ordinary chat");
}

void test_caller_registration() {
    int invocations = 0;
    const ConversationTool lookup{"lookup_order", "Read the status of an order.",
        R"({"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]})",
        [&](std::string_view arguments, Cancellation &) {
            require(ToolJson::parse(arguments).at("order_id") == "QV-742", "Wrong caller arguments");
            ++invocations;
            return "Delivered";
        }};
    ToolRegistry registry({lookup});
    Cancellation cancellation;
    int step = 0;
    std::string spoken;
    const auto emit = [&](const std::string & text) { spoken += text; return true; };
    registry.run_turn(emit, cancellation,
        [&](const auto & chat, const auto & schema, const TokenCallback & reply, std::string_view recovery) {
            require(schema.size() == 1 && schema.front().name == lookup.name, "Caller tool definition was lost");
            switch (step++) {
                case 0: return call("lookup_order", {{"order_id", false}});
                case 1:
                    require(ToolJson::parse(chat.back().content).contains("error"), "Wrong type was dispatched");
                    return call("lookup_order", {{"order_id", "QV-742"}});
                case 2:
                    require(chat.back().role == "tool" && chat.back().content == "Delivered",
                            "Engine did not return the caller's result");
                    require(chat.back().tool_call_id == chat[2].tool_calls.front().id &&
                            chat.back().tool_call_id != chat[1].tool_call_id, "Tool result was not correlated");
                    return call("lookup_order", {{"order_id", "QV-742"}});
                default:
                    require(ToolJson::parse(chat.back().content).contains("error"), "Repeated tool was dispatched");
                    reply("Delivered.");
                    ToolReply answer;
                    answer.message.content = "Delivered.";
                    return answer;
            }
        });
    require(invocations == 1 && step == 4 && spoken == "Delivered.", "Registered tool turn did not complete");
}

void test_schema_rejections() {
    constexpr auto schema = R"({"type":"object","properties":{"status":{"type":"string","enum":["ready"]}},"required":["status"]})";
    int invocations = 0;
    ConversationTool tool{"action", "Perform an action.", schema, [&](std::string_view, Cancellation &) {
        ++invocations;
        return "Done";
    }};
    ToolRegistry registry({tool});
    Cancellation active;
    const auto emit = [](const std::string &) { return true; };
    for (const auto & invalid : {ToolJson::object(), ToolJson{{"status", "pending"}},
                               ToolJson{{"status", "ready"}, {"extra", true}}}) {
        int attempts = 0;
        registry.run_turn(emit, active, [&](const auto & chat, const auto &, const TokenCallback &, std::string_view) {
            if (!attempts++) return call(tool.name, invalid);
            require(chat.size() == 2 && ToolJson::parse(chat.back().content).contains("error"),
                    "Schema failure did not produce a structured error");
            ToolReply answer;
            answer.message.content = "Unable to perform the action.";
            return answer;
        });
        require(attempts == 2 && invocations == 0, "A schema-invalid call reached the handler");
    }
    for (const auto * unsupported : {
            R"({"type":"object","additionalProperties":true})",
            R"({"type":"object","properties":{"value":{"type":"string","minLength":1}}})",
            R"({"type":"object","required":["undeclared"]})"}) {
        tool.parameters_json = unsupported;
        bool rejected = false;
        try { ToolRegistry invalid({tool}); }
        catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "An unsupported schema was accepted");
    }
}

void test_tool_turn_budget() {
    constexpr int tool_call_budget = 12;
    int invocations = 0;
    ToolRegistry registry({{"action", "Perform an action.", R"({"type":"object"})",
        [&](std::string_view, Cancellation &) {
            ++invocations;
            constexpr std::size_t oversized_result = 25 * 1024;
            return std::string(oversized_result, 'x');
        }}});
    Cancellation active;
    int attempts = 0;
    std::string spoken;
    registry.run_turn([&](const std::string & text) { spoken += text; return true; }, active,
        [&](const auto & chat, const auto & tools, const TokenCallback &, std::string_view recovery) {
            if (attempts++ == 1) {
                require(ToolJson::parse(chat.back().content).contains("error"), "Oversized result was propagated");
            }
            if (tools.empty()) {
                require(!recovery.empty(), "Tool budget did not lead to recovery");
                return ToolReply{};
            }
            require(attempts <= tool_call_budget, "Tool turn ran beyond the call budget");
            return call("action", ToolJson::object());
        });
    require(attempts == tool_call_budget + 1 && invocations == 1 && !spoken.empty(), "Tool limit replayed a handler or lost recovery");
}

void test_recovery_and_cancellation() {
    int invocations = 0;
    ToolRegistry registry({{"action", "Perform an action.", R"({"type":"object"})",
        [&](std::string_view, Cancellation & cancellation) {
            ++invocations;
            cancellation.cancel();
            return "Done";
        }}});
    std::string spoken;
    const auto emit = [&](const std::string & text) { spoken += text; return true; };
    Cancellation cancelled;
    int attempts = 0;
    registry.run_turn(emit, cancelled,
        [&](const auto &, const auto &, const TokenCallback &, std::string_view) {
            ++attempts;
            return call("action", ToolJson::object());
        });
    require(attempts == 1 && invocations == 1 && spoken.empty(), "Cancellation allowed another model reply");

    Cancellation active;
    attempts = 0;
    registry.run_turn(emit, active,
        [&](const auto & history, const auto & tools, const TokenCallback &, std::string_view recovery) {
            require(history.empty(), "Unknown tool was added to the history");
            if (!attempts++) return call("unknown", ToolJson::object());
            require(tools.empty() && !recovery.empty(), "Unknown tool did not trigger tools-off recovery");
            return call("action", ToolJson::object());
        });
    require(attempts == 2 && invocations == 1 && !spoken.empty(), "Recovery could dispatch or silently end");
}

} // namespace

int main() {
    try {
        test_workspace_turn();
        test_concurrent_workspace_creation_is_preserved();
        test_workspace_operations_use_the_pinned_directory();
        test_unicode_workspace_pages();
#if defined(__APPLE__)
        test_document_launch_uses_private_snapshot();
#endif
        test_native_tool_markup();
        test_recovery_suppresses_tool_markup();
        test_listening_history_preserves_transcripts_in_alternating_template();
        test_buffered_tokens_share_the_visible_budget();
        test_mistral_tool_markup();
        test_non_tool_template();
        test_caller_registration();
        test_schema_rejections();
        test_tool_turn_budget();
        test_recovery_and_cancellation();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
