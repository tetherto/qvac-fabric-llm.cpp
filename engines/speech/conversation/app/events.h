#pragma once

#include "conversation/pipeline.h"
#include "audio.h"

#include <cstdint>
#include <mutex>
#include <memory>
#include <ostream>
#include <string>

namespace qvac::conversation::app {

std::string json_string(const std::string & value);

struct TurnTiming {
    AudioClock::time_point speech_end;
    AudioClock::time_point endpoint;
    AudioClock::time_point asr_ready;
    AudioClock::time_point reply_started;
    AudioClock::time_point first_text;
    AudioClock::time_point first_pcm;
    AudioClock::time_point interruption_onset;
    AudioClock::time_point playback_stopped;
    PlaybackTiming playback;
};

class EventWriter {
public:
    EventWriter(bool enabled, std::ostream & output, bool asynchronous = false);
    ~EventWriter();
    void flush();
    bool enabled() const noexcept { return enabled_; }
    void set_microphone_active(bool active);
    void state(const std::string & state, const std::string & message = {}, int turn = 0);
    void text(const std::string & type, const std::string & text, int turn);
    void assistant_progress(int turn, std::size_t spoken_chars, std::size_t speaking_chars);
    void assistant_heard(int turn, std::size_t spoken_chars);
    void input_level(float level);
    void notice(const std::string & message, bool actionable = false);
    void devices(const AudioDevices & devices);
    void turn_end(int turn, std::int64_t milliseconds, std::size_t history_messages,
                  const TurnResult & result);
    void turn_timing(int turn, const TurnTiming & timing);

private:
    class Dispatch;
    bool enabled_;
    std::ostream & output_;
    std::mutex mutex_;
    std::string last_state_;
    std::string last_message_;
    int last_turn_ = 0;
    bool microphone_active_ = false;
    bool last_microphone_active_ = false;
    std::unique_ptr<Dispatch> dispatch_;
    void write(const std::string & json, const std::string & key = {});
};

} // namespace qvac::conversation::app
