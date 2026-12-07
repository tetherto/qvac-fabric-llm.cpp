#pragma once
#include <utility>

#include "conversation/live_recognition.h"
#include "duplex_capture.h"

#include <map>
#include <mutex>

namespace qvac::conversation::app {

// Bridges capture-thread deltas to finalized transcripts on the turn-owning thread.
class LiveInputTranscription {
public:
    LiveInputTranscription(Recognizer &, Cancellation &, LiveRecognition::PartialCallback,
                           LiveRecognitionOptions = {});
    // False rejects a completed utterance when recognition was already saturated.
    bool observe(const CaptureUpdate &);
    // Call after capture has closed and its observer has stopped.
    void discard_unfinished();
    std::string take(int turn);
    std::future<std::string> transcribe_reference(Audio audio) { return recognition_.transcribe_reference(std::move(audio)); }
private:
    std::mutex mutex_;
    std::map<int, std::future<std::string>> pending_;
    int next_turn_ = 1;
    bool started_ = false;
    bool rejected_ = false;
    bool saturated_ = false;
    LiveRecognition recognition_;
};

} // namespace qvac::conversation::app
