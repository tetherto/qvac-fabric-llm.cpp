#pragma once

#include <AudioToolbox/AudioToolbox.h>

#include <atomic>
#include <cstddef>
#include <vector>

namespace qvac::conversation::app {

class VoiceProcessingAudio {
public:
    using Capture = void (*)(void *, const float *, std::size_t) noexcept;
    using Playback = void (*)(void *, float *, std::size_t) noexcept;

    VoiceProcessingAudio(int sample_rate, void * context, Capture capture, Playback playback);
    ~VoiceProcessingAudio();
    VoiceProcessingAudio(const VoiceProcessingAudio &) = delete;
    VoiceProcessingAudio & operator=(const VoiceProcessingAudio &) = delete;

    double playback_latency() const;
    OSStatus capture_error() const noexcept;

private:
    void configure(int sample_rate);
    void close() noexcept;
    static OSStatus capture_callback(void *, AudioUnitRenderActionFlags *, const AudioTimeStamp *,
                                     UInt32, UInt32, AudioBufferList *) noexcept;
    static OSStatus playback_callback(void *, AudioUnitRenderActionFlags *, const AudioTimeStamp *,
                                      UInt32, UInt32, AudioBufferList *) noexcept;

    AudioUnit unit_ = nullptr;
    void * context_;
    Capture capture_;
    Playback playback_;
    std::vector<float> capture_buffer_;
    std::atomic<OSStatus> capture_error_{noErr};
};

}
