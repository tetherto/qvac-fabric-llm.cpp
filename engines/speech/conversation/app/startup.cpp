#include "startup.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qvac::conversation::app {
namespace {
constexpr std::size_t maximum_warmup_seconds = 5;
constexpr std::size_t maximum_recognition_samples = maximum_warmup_seconds * input_sample_rate;
constexpr int minimum_synthesis_sample_rate = 8000;
constexpr int maximum_synthesis_sample_rate = 192000;
constexpr auto warmup_speech = "Ready.";
constexpr std::size_t maximum_warmup_output_pieces = 2;

class WarmupAudio {
public:
    void collect(const float * samples, std::size_t count, int rate) {
        if (!count) return;
        if (!samples || rate < minimum_synthesis_sample_rate || rate > maximum_synthesis_sample_rate) {
            throw std::runtime_error("Warm-up synthesis returned invalid PCM or sample rate");
        }
        if (sample_rate_ && sample_rate_ != rate) {
            throw std::runtime_error("Warm-up synthesis changed its sample rate");
        }
        sample_rate_ = rate;
        const auto capacity = maximum_warmup_seconds * static_cast<std::size_t>(rate);
        const auto retained = std::min(count, capacity - samples_.size());
        for (std::size_t index = 0; index < retained; ++index) {
            if (!std::isfinite(samples[index])) throw std::runtime_error("Warm-up synthesis returned nonfinite PCM");
        }
        samples_.insert(samples_.end(), samples, samples + retained);
    }

    Audio recognition_audio() const {
        if (samples_.empty()) throw std::runtime_error("Warm-up synthesis produced no audio");
        Audio result;
        const double ratio = static_cast<double>(sample_rate_) / input_sample_rate;
        const auto count = std::min(maximum_recognition_samples,
            static_cast<std::size_t>(std::ceil(samples_.size() / ratio)));
        result.samples.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double position = index * ratio;
            const auto left = std::min(static_cast<std::size_t>(position), samples_.size() - 1);
            const auto right = std::min(left + 1, samples_.size() - 1);
            const double fraction = position - left;
            const double sample = samples_[left] + (double(samples_[right]) - samples_[left]) * fraction;
            result.samples.push_back(static_cast<float>(sample));
        }
        return result;
    }

    int sample_rate() const { return sample_rate_; }

private:
    std::vector<float> samples_;
    int sample_rate_ = 0;
};

bool report_status(const StartupStatus & on_status, const std::string & message,
                   Cancellation & cancellation) {
    if (cancellation.cancelled()) return false;
    if (on_status) on_status(message);
    return !cancellation.cancelled();
}
} // namespace

int warm_up_models(Recognizer & recognizer, LanguageModel & language_model,
                    Synthesizer & synthesizer, Cancellation & cancellation,
                    const StartupStatus & on_status) {
    if (!report_status(on_status, "Warming speech synthesis...", cancellation)) return 0;
    WarmupAudio audio;
    synthesizer.synthesize({warmup_speech}, [&](const float * samples, std::size_t count, int rate) {
        if (cancellation.cancelled()) return false;
        audio.collect(samples, count, rate);
        return !cancellation.cancelled();
    }, cancellation);
    if (!report_status(on_status, "Warming recognition...", cancellation)) return 0;
    recognizer.transcribe(audio.recognition_audio(), cancellation);
    if (!report_status(on_status, "Warming language model...", cancellation)) return 0;
    const std::vector<Message> messages = {{"system", "Reply briefly in English."}, {"user", "Reply with Ready."}};
    std::size_t output_pieces = 0;
    language_model.generate(messages, [&](const std::string & piece) {
        if (cancellation.cancelled()) return false;
        if (piece.empty()) return true;
        return ++output_pieces < maximum_warmup_output_pieces;
    }, cancellation);
    return cancellation.cancelled() ? 0 : audio.sample_rate();
}

} // namespace qvac::conversation::app
