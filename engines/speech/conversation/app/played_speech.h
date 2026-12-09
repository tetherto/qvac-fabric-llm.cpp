#pragma once

#include "conversation/pipeline.h"
#include <algorithm>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>

namespace qvac::conversation::app {

struct PlayedSpeechSnapshot {
    Audio audio;
    std::size_t text_begin = 0;
    std::size_t text_end = 0;
};

Audio resample_played_speech(const Audio & audio);

// Called from the writer/monitor, never the realtime device callback. A rolling
// 30-second cap bounds retained PCM; missing segment beginnings disable refinement.
class PlayedSpeechBuffer {
public:
    void enable(bool enabled) {
        std::lock_guard<std::mutex> lock(mutex_);
        enabled_ = enabled;
        reset_active();
        frozen_.reset();
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        reset_active();
    }

    void mark(std::size_t text_end, bool finished, std::uint64_t frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!enabled_ || interrupted_) return;
        if (!finished) {
            if (segments_.size() == maximum_segments) segments_.pop_front();
            segments_.push_back({last_text_end_ ? last_text_end_ + 1 : 0, text_end, frame, frame, false});
            last_text_end_ = text_end;
        } else if (!segments_.empty() && segments_.back().text_end == text_end) {
            segments_.back().end_frame = frame;
            segments_.back().finished = true;
        }
    }

    void append(const float * samples, std::size_t count, int rate, std::uint64_t first_frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!enabled_ || interrupted_ || !count || rate <= 0 || !samples) return;
        if ((rate_ && rate_ != rate) || (!pcm_.empty() && first_frame != first_frame_ + pcm_.size())) {
            pcm_.clear();
        }
        rate_ = rate;
        if (pcm_.empty()) first_frame_ = first_frame;
        const auto capacity = static_cast<std::size_t>(rate) * retained_seconds;
        const auto skipped = count > capacity ? count - capacity : 0;
        if (skipped) { pcm_.clear(); first_frame_ = first_frame + skipped; }
        pcm_.insert(pcm_.end(), samples + skipped, samples + count);
        while (pcm_.size() > capacity) { pcm_.pop_front(); ++first_frame_; }
    }

    void advance(std::uint64_t audible_frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (enabled_ && !interrupted_) discard_completed(audible_frame);
    }

    void interrupt(std::uint64_t audible_frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!enabled_ || interrupted_) return;
        frozen_ = snapshot(audible_frame);
        interrupted_ = true;
        pcm_.clear();
        segments_.clear();
    }

    PlayedSpeechSnapshot take(std::uint64_t audible_frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!enabled_) return {};
        if (frozen_) {
            auto result = std::move(*frozen_);
            frozen_.reset();
            return result;
        }
        if (taken_ || interrupted_) return {};
        taken_ = true;
        return snapshot(audible_frame);
    }

private:
    static constexpr std::size_t retained_seconds = 30;
    static constexpr std::size_t maximum_segments = 128;
    struct Segment {
        std::size_t text_begin, text_end;
        std::uint64_t start_frame, end_frame;
        bool finished;
    };
    std::mutex mutex_;
    bool enabled_ = false, interrupted_ = false, taken_ = false;
    int rate_ = 0;
    std::size_t last_text_end_ = 0;
    std::uint64_t first_frame_ = 0;
    std::deque<float> pcm_;
    std::deque<Segment> segments_;
    std::optional<PlayedSpeechSnapshot> frozen_;

    void reset_active() {
        interrupted_ = taken_ = false;
        rate_ = 0;
        last_text_end_ = first_frame_ = 0;
        pcm_.clear();
        segments_.clear();
    }

    void discard_completed(std::uint64_t audible_frame) {
        while (!segments_.empty() && segments_.front().finished && audible_frame >= segments_.front().end_frame) {
            segments_.pop_front();
        }
        const auto keep = segments_.empty() ? first_frame_ + pcm_.size() : segments_.front().start_frame;
        while (!pcm_.empty() && first_frame_ < keep) { pcm_.pop_front(); ++first_frame_; }
    }

    PlayedSpeechSnapshot snapshot(std::uint64_t audible_frame) {
        discard_completed(audible_frame);
        if (segments_.empty() || !rate_) return {};
        const auto & segment = segments_.front();
        const auto end = std::min(audible_frame, first_frame_ + pcm_.size());
        if (end <= segment.start_frame || first_frame_ > segment.start_frame) return {};
        PlayedSpeechSnapshot result;
        result.text_begin = segment.text_begin;
        result.text_end = segment.text_end;
        result.audio.sample_rate = rate_;
        const auto begin = static_cast<std::size_t>(segment.start_frame - first_frame_);
        const auto count = static_cast<std::size_t>(end - segment.start_frame);
        result.audio.samples.assign(pcm_.begin() + begin, pcm_.begin() + begin + count);
        return result;
    }
};
} // namespace qvac::conversation::app
