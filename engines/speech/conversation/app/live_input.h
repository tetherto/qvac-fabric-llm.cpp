#pragma once
#include <utility>

#include "conversation/live_recognition.h"
#include "duplex_capture.h"

#include <map>
#include <mutex>

namespace qvac::conversation::app {

struct CaptureTiming {
    AudioClock::time_point speech_end;
    AudioClock::time_point endpoint;
    AudioClock::time_point asr_ready;
};

// Bridges capture-thread deltas to finalized transcripts on the turn-owning thread.
class LiveInputTranscription {
public:
    LiveInputTranscription(Recognizer &, Cancellation &, LiveRecognition::PartialCallback,
                           LiveRecognitionOptions = {});
    // False rejects a completed utterance when recognition was already saturated.
    bool observe(const CaptureUpdate &);
    // Call after capture has closed and its observer has stopped.
    void discard_unfinished();
    std::string take(int turn, CaptureTiming * timing = nullptr);
    std::future<std::string> transcribe_reference(Audio audio) { return recognition_.transcribe_reference(std::move(audio)); }
private:
    std::mutex mutex_;
    struct PendingTranscript {
        std::future<LiveTranscript> transcript;
        CaptureTiming timing;
    };
    std::map<int, PendingTranscript> pending_;
    int next_turn_ = 1;
    bool started_ = false;
    bool rejected_ = false;
    bool saturated_ = false;
    LiveRecognition recognition_;
};

} // namespace qvac::conversation::app
