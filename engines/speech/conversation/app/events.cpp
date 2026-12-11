#include "events.h"
#include "pipe_output.h"
#include "../src/terminal_text.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>
#include <condition_variable>
#include <deque>
#include <exception>
#include <stdexcept>
#include <thread>

namespace qvac::conversation::app {
namespace {
constexpr char hexadecimal[] = "0123456789abcdef";
constexpr std::size_t maximum_pending_events = 256;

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
    for (std::size_t index = 0; index < value.size();) {
        const auto character = static_cast<unsigned char>(value[index]);
        if (character >= 0x80) {
            const auto size = detail::utf8_sequence_size(value, index);
            if (size) result.append(value, index, size);
            else result += "\xef\xbf\xbd";
            index += size ? size : 1;
            continue;
        }
        ++index;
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

class EventWriter::Dispatch {
public:
    explicit Dispatch(std::ostream & output)
        : output_(output), pipe_(&output == &std::cout), worker_([this] { run(); }) {}
    ~Dispatch() {
        { std::lock_guard<std::mutex> lock(mutex_); closing_ = true; }
        pipe_.request_shutdown();
        changed_.notify_all();
        worker_.join();
    }

    void post(const std::string & json, const std::string & key) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failure_) std::rethrow_exception(failure_);
        if (!key.empty()) {
            const auto pending = std::find_if(queue_.begin(), queue_.end(), [&](const Entry & entry) { return entry.key == key; });
            if (pending != queue_.end()) queue_.erase(pending);
        }
        if (queue_.size() == maximum_pending_events) {
            throw std::runtime_error("Frontend event backlog exceeded its limit; resume reading native events");
        }
        queue_.push_back({json, key});
        changed_.notify_all();
    }

    void flush() {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] { return failure_ || (queue_.empty() && !writing_); });
        if (failure_) std::rethrow_exception(failure_);
    }

private:
    struct Entry { std::string json, key; };
    std::ostream & output_;
    PipeOutput pipe_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Entry> queue_;
    bool closing_ = false, writing_ = false;
    std::exception_ptr failure_;
    std::thread worker_;

    void drain() {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait(lock, [this] { return closing_ || !queue_.empty(); });
            if (queue_.empty()) return;
            auto entry = std::move(queue_.front());
            queue_.pop_front();
            writing_ = true;
            lock.unlock();
            const bool delivered = deliver(entry.json);
            lock.lock();
            writing_ = false;
            if (!delivered) queue_.clear();
            changed_.notify_all();
            if (!delivered) return;
        }
    }

    void run() noexcept {
        try { pipe_.prepare_worker(); drain(); }
        catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            failure_ = std::current_exception();
            queue_.clear();
            writing_ = false;
            changed_.notify_all();
        }
    }

    bool deliver(const std::string & json) {
        if (pipe_.active()) return pipe_.write_line(json + '\n');
        output_ << json << '\n' << std::flush;
        if (!output_) throw std::runtime_error("Native event output failed");
        return true;
    }
};

EventWriter::EventWriter(bool enabled, std::ostream & output, bool asynchronous)
    : enabled_(enabled), output_(output) {
    if (enabled && asynchronous) dispatch_ = std::make_unique<Dispatch>(output);
}

EventWriter::~EventWriter() = default;

void EventWriter::flush() {
    if (dispatch_) dispatch_->flush();
}

void EventWriter::write(const std::string & json, const std::string & key) {
    if (!enabled_) return;
    if (dispatch_) dispatch_->post(json, key);
    else output_ << json << '\n' << std::flush;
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
          ",\"turn\":" + std::to_string(turn) + "}",
          type == "transcript_partial" ? type + std::to_string(turn) : std::string{});
}

void EventWriter::input_level(float level) {
    if (!std::isfinite(level)) level = 0;
    std::ostringstream number;
    number.imbue(std::locale::classic());
    number << std::fixed << std::setprecision(4) << std::clamp(level, 0.0f, 1.0f);
    std::lock_guard<std::mutex> lock(mutex_);
    write("{\"type\":\"input_level\",\"level\":" + number.str() + "}", "input_level");
}

void EventWriter::assistant_progress(int turn, std::size_t spoken_chars, std::size_t speaking_chars) {
    std::lock_guard<std::mutex> lock(mutex_);
    write("{\"type\":\"assistant_progress\",\"turn\":" + std::to_string(turn) +
          ",\"spoken_chars\":" + std::to_string(spoken_chars) +
          ",\"speaking_chars\":" + std::to_string(std::max(spoken_chars, speaking_chars)) + "}",
          "assistant_progress" + std::to_string(turn));
}

void EventWriter::notice(const std::string & message, bool actionable) {
    std::lock_guard<std::mutex> lock(mutex_);
    write("{\"type\":\"notice\",\"message\":" + json_string(message) +
          (actionable ? ",\"actionable\":true}" : "}"));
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

void EventWriter::turn_timing(int turn, const TurnTiming & timing) {
    if (!enabled_) return;
    std::string json = "{\"type\":\"turn_timing\",\"turn\":" + std::to_string(turn);
    const auto add = [&json](const char * name, AudioClock::time_point from, AudioClock::time_point to) {
        if (from == AudioClock::time_point{} || to == AudioClock::time_point{} || to < from) return;
        const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(to - from).count();
        json += ",\"" + std::string(name) + "\":" + std::to_string(milliseconds);
    };
    add("speech_end_to_asr_ready_ms", timing.speech_end, timing.asr_ready);
    add("speech_end_to_endpoint_ms", timing.speech_end, timing.endpoint);
    add("endpoint_to_asr_ready_ms", timing.endpoint, timing.asr_ready);
    add("asr_ready_to_reply_start_ms", timing.asr_ready, timing.reply_started);
    add("reply_start_to_first_text_ms", timing.reply_started, timing.first_text);
    add("reply_start_to_first_pcm_ms", timing.reply_started, timing.first_pcm);
    if (timing.playback.first_submitted != AudioClock::time_point{}) {
        add("speech_end_to_estimated_playback_ms", timing.speech_end,
            timing.playback.first_submitted + timing.playback.buffer_delay);
        add("interruption_to_last_submission_ms", timing.interruption_onset, timing.playback.last_submitted);
    }
    add("interruption_to_stop_ms", timing.interruption_onset, timing.playback_stopped);
    std::lock_guard<std::mutex> lock(mutex_);
    write(json + '}');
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
