#include "events.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>

namespace qvac::conversation::app {
namespace {
constexpr char hexadecimal[] = "0123456789abcdef";

std::string device_array(const std::vector<AudioDeviceInfo> & devices) {
    std::string json = "[";
    for (const auto & device : devices) {
        if (json.size() > 1) json += ',';
        json += "{\"index\":" + std::to_string(device.index) + ",\"name\":" + json_string(device.name) +
                ",\"isDefault\":" + (device.is_default ? "true" : "false") + "}";
    }
    return json + ']';
}
}

std::string json_string(const std::string & value) {
    std::string result = "\"";
    for (unsigned char character : value) {
        switch (character) {
        case '"': result += "\\\""; break;
        case '\\': result += "\\\\"; break;
        case '\b': result += "\\b"; break;
        case '\f': result += "\\f"; break;
        case '\n': result += "\\n"; break;
        case '\r': result += "\\r"; break;
        case '\t': result += "\\t"; break;
        default:
            if (character < 0x20) {
                result += "\\u00";
                result += hexadecimal[character >> 4];
                result += hexadecimal[character & 0x0f];
            } else result += static_cast<char>(character);
        }
    }
    return result + '"';
}

void EventWriter::write(const std::string & json) {
    if (enabled_) output_ << json << '\n' << std::flush;
}

void EventWriter::set_microphone_active(bool active) {
    std::lock_guard<std::mutex> lock(mutex_);
    microphone_active_ = active;
}

void EventWriter::state(const std::string & state, const std::string & message, int turn) {
    std::lock_guard<std::mutex> lock(mutex_);
    // Text can arrive ahead of playback; later text must not hide active speech.
    if (state == "answering" && last_state_ == "speaking" && turn == last_turn_ && message.empty()) return;
    if (state == last_state_ && message == last_message_ && turn == last_turn_ &&
        microphone_active_ == last_microphone_active_) return;
    last_state_ = state;
    last_message_ = message;
    last_turn_ = turn;
    last_microphone_active_ = microphone_active_;
    write("{\"type\":\"state\",\"state\":" + json_string(state) +
          ",\"message\":" + json_string(message) + ",\"turn\":" + std::to_string(turn) +
          ",\"microphone_active\":" + (microphone_active_ ? "true" : "false") + "}");
}

void EventWriter::text(const std::string & type, const std::string & text, int turn) {
    std::lock_guard<std::mutex> lock(mutex_);
    write("{\"type\":" + json_string(type) + ",\"text\":" + json_string(text) +
          ",\"turn\":" + std::to_string(turn) + "}");
}

void EventWriter::input_level(float level) {
    if (!std::isfinite(level)) level = 0;
    std::ostringstream number;
    number.imbue(std::locale::classic());
    number << std::fixed << std::setprecision(4) << std::clamp(level, 0.0f, 1.0f);
    std::lock_guard<std::mutex> lock(mutex_);
    write("{\"type\":\"input_level\",\"level\":" + number.str() + "}");
}

void EventWriter::assistant_progress(int turn, std::size_t spoken_chars, std::size_t speaking_chars) {
    std::lock_guard<std::mutex> lock(mutex_);
    write("{\"type\":\"assistant_progress\",\"turn\":" + std::to_string(turn) +
          ",\"spoken_chars\":" + std::to_string(spoken_chars) +
          ",\"speaking_chars\":" + std::to_string(std::max(spoken_chars, speaking_chars)) + "}");
}

void EventWriter::notice(const std::string & message) {
    std::lock_guard<std::mutex> lock(mutex_);
    write("{\"type\":\"notice\",\"message\":" + json_string(message) + "}");
}

void EventWriter::assistant_heard(int turn, std::size_t spoken_chars) {
    std::lock_guard<std::mutex> lock(mutex_);
    write("{\"type\":\"assistant_heard\",\"turn\":" + std::to_string(turn) +
          ",\"spoken_chars\":" + std::to_string(spoken_chars) +
          ",\"speaking_chars\":" + std::to_string(spoken_chars) + "}");
}

void EventWriter::devices(const AudioDevices & devices) {
    std::lock_guard<std::mutex> lock(mutex_);
    write("{\"type\":\"devices\",\"capture\":" + device_array(devices.capture) +
          ",\"playback\":" + device_array(devices.playback) + "}");
}

void EventWriter::turn_end(int turn, std::int64_t milliseconds, std::size_t history_messages,
                           const TurnResult & result) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto failure = result.speech_failed ? ",\"speech_failed\":true,\"speech_error\":" + json_string(result.speech_error) : std::string{};
    const auto retries = result.synthesis_retries ? ",\"synthesis_retries\":" + std::to_string(result.synthesis_retries) : std::string{};
    write("{\"type\":\"turn_end\",\"turn\":" + std::to_string(turn) +
          ",\"duration_ms\":" + std::to_string(milliseconds) +
          ",\"history_messages\":" + std::to_string(history_messages) +
          ",\"cancelled\":" + (result.cancelled ? "true" : "false") +
          ",\"interrupted\":" + (result.interrupted ? "true" : "false") +
          ",\"output_limited\":" + (result.output_limited ? "true" : "false") + failure + retries + "}");
}

} // namespace qvac::conversation::app
