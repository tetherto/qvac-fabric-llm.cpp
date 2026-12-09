#pragma once

#include "conversation/adapters.h"
#include "speech_padding.h"

namespace qvac::conversation::detail {

class CloneAudioDelivery {
public:
    CloneAudioDelivery(const SynthesizerConfig & config, const AudioCallback & callback, Cancellation & cancellation)
        : callback_(callback), cancellation_(cancellation),
          padding_{config.trim_silence, config.leading_silence_ms, config.trailing_silence_ms, config.silence_rms} {}

    bool stream(const float * pcm, std::size_t count, int rate) {
        streamed_ = streamed_ || count > 0;
        return forward(pcm, count, rate);
    }

    void finish(const float * pcm, std::size_t count, int rate) {
        if (streamed_ || cancellation_.cancelled()) return;
        const auto range = find_speech_range(pcm, count, rate, padding_);
        if (range.begin != range.end) forward(pcm + range.begin, range.end - range.begin, rate);
    }

private:
    bool forward(const float * pcm, std::size_t count, int rate) {
        if (cancellation_.cancelled()) return false;
        if (count > 0 && callback_ && !callback_(pcm, count, rate)) cancellation_.cancel();
        return !cancellation_.cancelled();
    }

    const AudioCallback & callback_;
    Cancellation & cancellation_;
    SpeechPaddingConfig padding_;
    bool streamed_ = false;
};
} // namespace qvac::conversation::detail
