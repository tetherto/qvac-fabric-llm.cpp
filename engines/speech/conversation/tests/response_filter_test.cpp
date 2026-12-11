#include "response_filter.h"

#include <iostream>
#include <stdexcept>
#include <vector>

using qvac::conversation::detail::ResponseFilter;

namespace {
void require(bool value, const std::string & message) {
    if (!value) throw std::runtime_error(message);
}

std::string filter(const std::vector<std::string> & pieces) {
    std::string spoken;
    ResponseFilter output([&](const std::string & text) { spoken += text; return true; });
    for (const auto & piece : pieces) output.consume(piece);
    output.finish();
    return spoken;
}

void test_boundaries() {
    const std::string hidden = "<think>Private reasoning.</think>Hello. <tool_call>{\"name\":\"tool\"}</tool_call>Goodbye.";
    const std::string expected = "Hello. Goodbye.";
    for (std::size_t split = 0; split <= hidden.size(); ++split) {
        require(filter({hidden.substr(0, split), hidden.substr(split)}) == expected, "Two-part tag boundary leaked hidden text");
    }
    std::vector<std::string> bytes;
    for (char byte : hidden) bytes.emplace_back(1, byte);
    require(filter(bytes) == expected, "One-byte token boundaries leaked hidden text");
}

void test_incomplete_output() {
    require(filter({"Hello. <think>Never finished."}) == "Hello. ", "Unterminated reasoning leaked");
    require(filter({"Hello. <thi"}) == "Hello. ", "Incomplete reasoning tag leaked");
    require(filter({"</think>Hello."}) == "Hello.", "Unmatched closing reasoning tag leaked");
    require(filter({"One < two and three > two."}) == "One < two and three > two.", "Ordinary comparisons changed");
    require(filter({"Hello. <think>", std::string(100000, 'x'), "</think>Goodbye."}) == "Hello. Goodbye.", "Long hidden text corrupted output");
}

void test_stop() {
    int callbacks = 0;
    ResponseFilter output([&](const std::string &) { ++callbacks; return false; });
    require(!output.consume("Hello.<think>secret</think>Again."), "Filter ignored callback stop");
    require(!output.consume("More text."), "Filter restarted after callback stop");
    require(callbacks == 1, "Filter called output after stop");
}

void test_prefilled_reasoning_remains_private() {
    std::string visible;
    ResponseFilter output([&](const std::string & text) { visible += text; return true; });
    output.consume("<think>");
    require(output.reasoning_pending(), "Prefilled reasoning was not recognized as private");
    output.consume("The user's claim needs factual verification.");
    require(visible.empty(), "Prefilled reasoning leaked before an answer was ready");
    output.consume("</thi");
    output.consume("nk>A brief correction.");
    output.finish();
    require(visible == "A brief correction.", "Prefilled reasoning corrupted the visible correction");
    require(!output.reasoning_pending(), "The final answer retained a private-reasoning state");
}

void test_desktop_tool_capture() {
    const std::string payload = "\n<function=open_application>\n<parameter=application>\nCalculator\n</parameter>\n</function>\n";
    const std::string call = "<tool_call>" + payload + "</tool_call>";
    const std::string hidden = "<think>" + call + "</think><tool_call>unfinished";
    require(filter({call}).empty(), "Tool payload was spoken with tools disabled");

    using Frame = ResponseFilter::ToolFrame;
    std::string spoken;
    const auto emit = [&](const std::string & text) { spoken += text; return true; };
    constexpr std::size_t limit = 512;
    ResponseFilter incomplete(emit, limit);
    incomplete.consume(hidden);
    incomplete.finish();
    require(incomplete.tool_frame() == Frame::incomplete, "Incomplete frame was accepted");

    ResponseFilter oversized(emit, limit);
    require(!oversized.consume("<tool_call>" + std::string(limit + 1, 'a') + "</tool_call>") &&
            oversized.tool_frame() == Frame::oversized, "Oversized frame was accepted");

    ResponseFilter complete(emit, limit);
    for (const char byte : call) complete.consume(std::string(1, byte));
    require(complete.tool_frame() == Frame::complete && complete.tool_payload() == payload, "Split frame was lost");
    require(!complete.consume(call) && spoken.empty(), "Tool stop allowed a second call or spoken XML");

    ResponseFilter orphan(emit, limit);
    orphan.consume("Let me check. <fun");
    require(!orphan.consume("ction=unknown>") && orphan.tool_frame() == Frame::malformed &&
            spoken == "Let me check. ", "Malformed markup reached speech");
}

} // namespace

int main() {
    try {
        test_boundaries();
        test_incomplete_output();
        test_stop();
        test_prefilled_reasoning_remains_private();
        test_desktop_tool_capture();
        std::cout << "Response filter tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
