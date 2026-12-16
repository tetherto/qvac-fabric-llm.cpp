#include "control.h"
#include "events.h"
#include "duplex_capture.h"

#include <condition_variable>
#include <future>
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

class StalledSink final : public std::stringbuf {
public:
    bool wait_for_write() {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_for(lock, std::chrono::seconds(2), [this] { return entered_; });
    }
    void resume() {
        std::lock_guard<std::mutex> lock(mutex_);
        released_ = true;
        changed_.notify_all();
    }
private:
    std::mutex mutex_;
    std::condition_variable changed_;
    bool entered_ = false, released_ = false;
    std::streamsize xsputn(const char * data, std::streamsize count) override {
        std::unique_lock<std::mutex> lock(mutex_);
        entered_ = true;
        changed_.notify_all();
        changed_.wait(lock, [this] { return released_; });
        return std::stringbuf::xsputn(data, count);
    }
};

void test_stalled_sink_does_not_block_capture() {
    StalledSink sink;
    std::ostream output(&sink);
    EventWriter events(true, output, true);
    events.state("listening", "Ready", 1);
    const auto entered = sink.wait_for_write();
    if (!entered) sink.resume();
    require(entered, "Asynchronous event sink did not start");
    auto capture = std::async(std::launch::async, [&] {
        CaptureOptions options;
        options.priming_ms = options.minimum_speech_ms = 20;
        options.silence_ms = 100;
        options.adaptive_threshold = false;
        DuplexCaptureProcessor processor(options);
        constexpr std::size_t frame_samples = capture_sample_rate / 50;
        constexpr int captured_frames = 5000;
        constexpr int burst_frames = 7;
        int completed = 0;
        std::vector<float> frame(frame_samples);
        for (int index = 0; index < captured_frames; ++index) {
            std::fill(frame.begin(), frame.end(), index % burst_frames == 0 ? 0.2f : 0.0f);
            for (const auto & update : processor.push_updates(frame.data(), frame.size())) {
                completed += update.completed ? 1 : 0;
                events.input_level(update.rms);
                events.assistant_progress(1, index, index);
                events.text("transcript_partial", std::to_string(index), 1);
            }
        }
        events.input_level(0.75f);
        events.text("transcript", "Final capture survived the stalled sink", 1);
        return completed;
    });
    const bool processed = capture.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    sink.resume();
    const auto completed = capture.get();
    events.flush();
    require(processed && completed > 0, "A stalled event sink blocked synthetic microphone frames");
    const auto text = sink.str();
    const auto level = text.find("{\"type\":\"input_level\"");
    require(level != std::string::npos && text.find("{\"type\":\"input_level\"", level + 1) == std::string::npos,
            "Pending microphone levels were not coalesced");
    require(text.find("\"level\":0.7500") != std::string::npos &&
            text.find("Final capture survived the stalled sink") != std::string::npos,
            "Resuming output lost the latest level or finalized transcript");
}

void test_stalled_sink_has_bounded_critical_backlog() {
    StalledSink sink;
    std::ostream output(&sink);
    EventWriter events(true, output, true);
    events.state("loading");
    const auto entered = sink.wait_for_write();
    if (!entered) sink.resume();
    require(entered, "Asynchronous event sink did not start");
    bool bounded = false;
    constexpr int maximum_attempts = 4096;
    try {
        for (int index = 0; index < maximum_attempts; ++index) events.notice("Pending notice");
    } catch (const std::runtime_error &) { bounded = true; }
    sink.resume();
    events.flush();
    require(bounded, "A stalled frontend allowed an unbounded critical-event backlog");
}

void test_coalesced_progress_follows_its_text() {
    StalledSink sink;
    std::ostream output(&sink);
    EventWriter events(true, output, true);
    events.state("speaking", {}, 1);
    const bool entered = sink.wait_for_write();
    if (!entered) sink.resume();
    require(entered, "Asynchronous event sink did not start");
    events.assistant_progress(1, 0, 4);
    events.text("assistant_text", "New segment", 1);
    events.assistant_progress(1, 4, 15);
    sink.resume();
    events.flush();
    const auto text = sink.str();
    const auto segment = text.find("\"type\":\"assistant_text\"");
    const auto progress = text.find("\"type\":\"assistant_progress\"");
    require(segment < progress && progress != std::string::npos &&
            text.find("\"speaking_chars\":15", progress) != std::string::npos &&
            text.find("\"type\":\"assistant_progress\"", progress + 1) == std::string::npos,
            "The coalesced playback boundary must follow the text it refers to");
}

void test_failed_sink_is_reported_without_terminating_worker() {
    class FailedSink final : public std::streambuf {
        std::streamsize xsputn(const char *, std::streamsize) override { return 0; }
    } sink;
    std::ostream output(&sink);
    EventWriter events(true, output, true);
    events.notice("Write failure");
    bool failed = false;
    try { events.flush(); } catch (const std::runtime_error &) { failed = true; }
    require(failed, "The event worker hid a broken output stream");
}

void test_json_escaping() {
    require(json_string("quote\"\\\n\r\t\b\f") == "\"quote\\\"\\\\\\n\\r\\t\\b\\f\"", "JSON reserved characters");
    require(json_string(std::string(1, '\0')) == "\"\\u0000\"", "JSON NUL escaping");
    require(json_string(std::string(1, '\x1f')) == "\"\\u001f\"", "JSON control escaping");
    require(json_string("Fran\xc3\xa7" "ais") == "\"Fran\xc3\xa7" "ais\"", "Preserve UTF-8 text");
    std::ostringstream output;
    EventWriter events(true, output);
    events.state("error", "model-\xff-\xc3\xa7-\xe2.gguf");
    require(output.str().find("model-\xef\xbf\xbd-\xc3\xa7-\xef\xbf\xbd.gguf") != std::string::npos,
            "Startup error must replace malformed UTF-8 without altering valid text");
    require(json_string("\xed\xa0\x80") == "\"\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\"",
            "UTF-8 surrogate encodings must not appear verbatim in JSON");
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

void test_actionable_notice_is_marked_for_display() {
    std::ostringstream output;
    EventWriter events(true, output);
    events.notice("Please repeat.", /*actionable=*/true);
    require(output.str() == "{\"type\":\"notice\",\"message\":\"Please repeat.\",\"actionable\":true}\n",
            "User-facing notice lost its actionable flag");
}
}

void test_turn_timing() {
    std::ostringstream output;
    EventWriter events(true, output);
    using namespace std::chrono_literals;
    const AudioClock::time_point start(1s);
    TurnTiming timing;
    timing.speech_end = start;
    timing.endpoint = start + 200ms;
    timing.asr_ready = start + 260ms;
    timing.reply_started = start + 270ms;
    timing.first_text = start + 320ms;
    timing.first_pcm = start + 380ms;
    timing.playback = {start + 400ms, start + 600ms, 50ms};
    timing.interruption_onset = start + 500ms;
    timing.playback_stopped = start + 650ms;
    events.turn_timing(1, timing);
    events.turn_timing(2, {});
    const auto text = output.str();
    require(text.find("\"speech_end_to_endpoint_ms\":200") != std::string::npos &&
            text.find("\"endpoint_to_asr_ready_ms\":60") != std::string::npos &&
            text.find("\"reply_start_to_first_text_ms\":50") != std::string::npos &&
            text.find("\"reply_start_to_first_pcm_ms\":110") != std::string::npos &&
            text.find("\"speech_end_to_estimated_playback_ms\":450") != std::string::npos &&
            text.find("\"interruption_to_last_submission_ms\":100") != std::string::npos &&
            text.find("\"interruption_to_stop_ms\":150") != std::string::npos &&
            text.find("{\"type\":\"turn_timing\",\"turn\":2}") != std::string::npos,
            "Timing must report available stages and omit unobserved stages");
}

int main() {
    try {
        test_json_escaping();
        test_stalled_sink_does_not_block_capture();
        test_stalled_sink_has_bounded_critical_backlog();
        test_coalesced_progress_follows_its_text();
        test_failed_sink_is_reported_without_terminating_worker();
        test_failed_speech_and_confirmed_words();
        test_events();
        test_turn_timing();
        test_levels_and_devices();
        test_disabled_and_concurrent_output();
        test_actionable_notice_is_marked_for_display();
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
