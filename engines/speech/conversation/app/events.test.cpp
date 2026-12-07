#include "control.h"
#include "events.h"

#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>

using namespace qvac::conversation::app;
namespace {
void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

void test_json_escaping() {
    require(json_string("quote\"\\\n\r\t\b\f") == "\"quote\\\"\\\\\\n\\r\\t\\b\\f\"", "JSON reserved characters");
    require(json_string(std::string(1, '\0')) == "\"\\u0000\"", "JSON NUL escaping");
    require(json_string(std::string(1, '\x1f')) == "\"\\u001f\"", "JSON control escaping");
    require(json_string("Fran\xc3\xa7" "ais") == "\"Fran\xc3\xa7" "ais\"", "Preserve UTF-8 text");
}

void test_failed_speech_and_confirmed_words() {
    std::ostringstream output;
    EventWriter events(true, output);
    qvac::conversation::TurnResult result;
    result.speech_failed = true;
    result.speech_error = "Backend \"unavailable\"";
    result.synthesis_retries = 1;
    events.turn_end(2, 200, 5, result);
    events.assistant_heard(2, 15);
    require(output.str().find("\"speech_failed\":true,\"speech_error\":\"Backend \\\"unavailable\\\"\"") != std::string::npos &&
            output.str().find("\"synthesis_retries\":1") != std::string::npos,
            "Speech failure or bounded retries were missing from the terminal protocol");
    require(output.str().find("{\"type\":\"assistant_heard\",\"turn\":2,\"spoken_chars\":15,\"speaking_chars\":15}") != std::string::npos,
            "Late confirmed words lost the original assistant turn");
}

void test_events() {
    std::ostringstream output;
    EventWriter events(true, output);
    events.state("listening", "Ready", 1);
    events.state("listening", "Ready", 1);
    events.text("transcript", "Hello\nworld", 1);
    events.text("assistant_text", "Hello!", 1);
    events.turn_end(1, 123, 3, {"Hello", "Hello!", false, true});
    require(output.str() ==
        "{\"type\":\"state\",\"state\":\"listening\",\"message\":\"Ready\",\"turn\":1,\"microphone_active\":false}\n"
        "{\"type\":\"transcript\",\"text\":\"Hello\\nworld\",\"turn\":1}\n"
        "{\"type\":\"assistant_text\",\"text\":\"Hello!\",\"turn\":1}\n"
        "{\"type\":\"turn_end\",\"turn\":1,\"duration_ms\":123,\"history_messages\":3,\"cancelled\":false,\"interrupted\":false,\"output_limited\":true}\n",
        "Exact NDJSON schema, escaping, deduplication and turn statistics");
}

void test_capture_and_interruption_state() {
    std::ostringstream output;
    EventWriter events(true, output);
    events.state("speaking", {}, 1);
    events.set_microphone_active(true);
    events.state("speaking", {}, 1);
    qvac::conversation::TurnResult result;
    result.cancelled = true;
    result.interrupted = true;
    events.turn_end(1, 20, 3, result);
    require(output.str().find("\"microphone_active\":true") != std::string::npos,
            "Microphone monitoring during a reply is visible to the frontend");
    require(output.str().find("\"interrupted\":true") != std::string::npos,
            "Turn interruption must not be confused with session shutdown");
}

void test_live_transcription_and_playback_progress() {
    std::ostringstream output;
    EventWriter events(true, output);
    events.text("transcript_partial", "What is Bit", 2);
    events.text("transcript_partial", "What is Bitcoin?", 2);
    events.text("transcript", "What is Bitcoin?", 2);
    events.assistant_progress(2, 0, 24);
    events.assistant_progress(2, 24, 24);
    events.assistant_progress(2, 24, 0);
    require(output.str() ==
        "{\"type\":\"transcript_partial\",\"text\":\"What is Bit\",\"turn\":2}\n"
        "{\"type\":\"transcript_partial\",\"text\":\"What is Bitcoin?\",\"turn\":2}\n"
        "{\"type\":\"transcript\",\"text\":\"What is Bitcoin?\",\"turn\":2}\n"
        "{\"type\":\"assistant_progress\",\"turn\":2,\"spoken_chars\":0,\"speaking_chars\":24}\n"
        "{\"type\":\"assistant_progress\",\"turn\":2,\"spoken_chars\":24,\"speaking_chars\":24}\n"
        "{\"type\":\"assistant_progress\",\"turn\":2,\"spoken_chars\":24,\"speaking_chars\":24}\n",
        "Replacement transcription and UTF-8 byte playback boundaries stay explicit in NDJSON");
    std::ostringstream hidden;
    EventWriter disabled(false, hidden);
    disabled.assistant_progress(1, 0, 20);
    require(hidden.str().empty(), "Disabled playback progress leaked into terminal output");
}

void test_lookahead_text_keeps_speaking_state() {
    std::ostringstream output;
    EventWriter events(true, output);
    events.state("speaking", {}, 1);
    events.state("answering", {}, 1);
    events.text("assistant_text", "The next sentence is ready.", 1);
    require(output.str().find("\"state\":\"answering\"") == std::string::npos,
            "Lookahead text hid active speech in the same turn");
    require(output.str().find("The next sentence is ready.") != std::string::npos,
            "Lookahead text was hidden with the redundant phase");
    events.state("answering", {}, 2);
    require(output.str().find("\"state\":\"answering\"") != std::string::npos,
            "A new turn could not enter the answering phase");
}

void test_levels_and_devices() {
    std::ostringstream output;
    EventWriter events(true, output);
    events.input_level(2);
    events.input_level(-1);
    events.input_level(std::numeric_limits<float>::quiet_NaN());
    events.devices({{{0, "Microphone \"A\"", true}}, {{2, "Speaker", false}}});
    require(output.str() ==
        "{\"type\":\"input_level\",\"level\":1.0000}\n"
        "{\"type\":\"input_level\",\"level\":0.0000}\n"
        "{\"type\":\"input_level\",\"level\":0.0000}\n"
        "{\"type\":\"devices\",\"capture\":[{\"index\":0,\"name\":\"Microphone \\\"A\\\"\",\"isDefault\":true}],\"playback\":[{\"index\":2,\"name\":\"Speaker\",\"isDefault\":false}]}\n",
        "Finite normalized levels and escaped structured devices");
}

void test_disabled_and_concurrent_output() {
    std::ostringstream output;
    EventWriter disabled(false, output);
    disabled.state("loading");
    disabled.notice("hidden");
    disabled.input_level(1);
    require(output.str().empty(), "Default terminal mode emits no protocol events");
    EventWriter events(true, output);
    auto write = [&] { for (int index = 0; index < 20; ++index) events.notice("complete line"); };
    std::thread worker(write);
    write();
    worker.join();
    std::istringstream lines(output.str());
    std::string line;
    int count = 0;
    while (std::getline(lines, line)) {
        require(line == "{\"type\":\"notice\",\"message\":\"complete line\"}", "Concurrent events stay whole");
        ++count;
    }
    require(count == 40, "All concurrent events are present");
}

void test_control_commands() {
    ControlCommands commands;
    require(!commands.append("st", 2), "Partial command waits for completion");
    require(!commands.append("op", 2), "Command waits for newline");
    require(commands.append("\n", 1), "Stop command is recognized");
    require(commands.append("unknown\r\nstop\r\n", 16), "CRLF and ignored unknown commands");
    const std::string oversized(1024, 'x');
    require(!commands.append(oversized.data(), oversized.size()), "Oversized line is bounded and ignored");
    require(!commands.append("stop\n", 5), "Oversized line suffix is not a command");
    require(commands.append("stop\n", 5), "Commands recover after oversized line");
    require(!commands.append("STOP\n", 5), "Commands have explicit case-sensitive names");
}
}

int main() {
    try {
        test_json_escaping();
        test_failed_speech_and_confirmed_words();
        test_events();
        test_levels_and_devices();
        test_disabled_and_concurrent_output();
        test_control_commands();
        test_capture_and_interruption_state();
        test_live_transcription_and_playback_progress();
        test_lookahead_text_keeps_speaking_state();
        std::cout << "Conversation event/control tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
