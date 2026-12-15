#include "speech_classifier.h"

#include "whisper.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace qvac::conversation::app {
namespace {
constexpr std::size_t inference_samples = 512;
constexpr std::size_t maximum_frame_samples = 320;
constexpr float pending_probability = -1.0f;

struct VadDeleter {
    void operator()(whisper_vad_context * context) const { whisper_vad_free(context); }
};

std::unique_ptr<whisper_vad_context, VadDeleter> load_model(const std::string & path, int threads) {
    if (path.empty() || threads <= 0) throw std::invalid_argument("Speech classifier requires a model path and positive thread count");
    auto options = whisper_vad_default_context_params();
    options.use_gpu = false;
    options.n_threads = threads;
    std::unique_ptr<whisper_vad_context, VadDeleter> context(
        whisper_vad_init_from_file_with_params(path.c_str(), options));
    if (!context) throw std::runtime_error("Could not load the Silero speech classifier: " + path);
    return context;
}

class SileroSpeechClassifier final : public SpeechClassifier {
public:
    SileroSpeechClassifier(const std::string & path, int threads) : context_(load_model(path, threads)) {
        infer();
        reset();
    }

    float process(const float * samples, std::size_t count) override {
        if (count > maximum_frame_samples || (!samples && count)) {
            throw std::invalid_argument("Speech classifier frames must contain at most 20 ms of mono 16 kHz PCM");
        }
        if (!count) return probability_;
        if (!std::all_of(samples, samples + count, [](float sample) { return std::isfinite(sample); })) {
            throw std::invalid_argument("Speech classifier PCM must be finite");
        }
        std::size_t consumed = 0;
        while (consumed < count) {
            const auto accepted = std::min(count - consumed, inference_samples - buffered_);
            std::copy_n(samples + consumed, accepted, window_.data() + buffered_);
            buffered_ += accepted;
            consumed += accepted;
            if (buffered_ == inference_samples) {
                infer();
                buffered_ = 0;
            }
        }
        return probability_;
    }

    void reset() override {
        whisper_vad_reset_state(context_.get());
        buffered_ = 0;
        probability_ = pending_probability;
        window_.fill(0);
    }

private:
    std::unique_ptr<whisper_vad_context, VadDeleter> context_;
    std::array<float, inference_samples> window_{};
    std::size_t buffered_ = 0;
    float probability_ = pending_probability;

    void infer() {
        if (!whisper_vad_detect_speech_no_reset(context_.get(), window_.data(), static_cast<int>(window_.size())) ||
            whisper_vad_n_probs(context_.get()) != 1) {
            throw std::runtime_error("Silero speech classification failed");
        }
        const auto * probabilities = whisper_vad_probs(context_.get());
        if (!probabilities || !std::isfinite(probabilities[0]) || probabilities[0] < 0 || probabilities[0] > 1) {
            throw std::runtime_error("Silero speech classifier returned an invalid probability");
        }
        probability_ = probabilities[0];
    }
};
} // namespace

std::shared_ptr<SpeechClassifier> make_speech_classifier(const std::string & model_path, int threads) {
    return std::make_shared<SileroSpeechClassifier>(model_path, threads);
}

} // namespace qvac::conversation::app
