#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>

namespace qvac::conversation::app {

struct SpeechProgress {
    std::size_t spoken_chars = 0;
    std::size_t speaking_chars = 0;
};

// Text offsets are UTF-8 bytes. Boundaries follow the PCM actually consumed by
// the playback device, without estimating word timing from character counts.
class PlaybackProgress {
public:
    void mark(std::size_t text_end, bool finished, std::uint64_t submitted_frames) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!finished) segments_.push_back({text_end, submitted_frames, submitted_frames, false});
        else if (!segments_.empty() && segments_.back().text_end == text_end) {
            segments_.back().end_frame = submitted_frames;
            segments_.back().finished = true;
        }
    }

    SpeechProgress advance(std::uint64_t consumed_frames) {
        std::lock_guard<std::mutex> lock(mutex_);
        while (!segments_.empty()) {
            const auto & segment = segments_.front();
            if (segment.finished && segment.start_frame == segment.end_frame) {
                segments_.pop_front();
                continue;
            }
            if (consumed_frames <= segment.start_frame) break;
            progress_.speaking_chars = segment.text_end;
            if (!segment.finished || consumed_frames < segment.end_frame) break;
            progress_.spoken_chars = segment.text_end;
            segments_.pop_front();
        }
        if (segments_.empty()) progress_.speaking_chars = progress_.spoken_chars;
        return progress_;
    }

    void interrupt() {
        std::lock_guard<std::mutex> lock(mutex_);
        segments_.clear();
        progress_.speaking_chars = progress_.spoken_chars;
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        segments_.clear();
        progress_ = {};
    }

private:
    struct Segment {
        std::size_t text_end;
        std::uint64_t start_frame;
        std::uint64_t end_frame;
        bool finished;
    };
    std::mutex mutex_;
    std::deque<Segment> segments_;
    SpeechProgress progress_;
};

} // namespace qvac::conversation::app
