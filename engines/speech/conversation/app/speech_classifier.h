#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace qvac::conversation::app {

// One capture thread owns the classifier. Input is mono float PCM at 16 kHz.
class SpeechClassifier {
public:
    virtual ~SpeechClassifier() = default;
    // Accepts at most 20 ms. Returns the latest speech probability, or -1 while
    // the initial 32 ms inference window is incomplete after construction/reset.
    virtual float process(const float * samples, std::size_t count) = 0;
    virtual void reset() = 0;
};

// Loads and warms a CPU Silero model before returning. Invalid models fail
// explicitly; callers choose whether to provide an energy-only fallback.
std::shared_ptr<SpeechClassifier> make_speech_classifier(const std::string & model_path,
                                                        int threads = 1);

} // namespace qvac::conversation::app
