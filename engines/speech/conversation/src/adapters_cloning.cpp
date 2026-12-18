#include "adapters_cloning.h"
#include "cancellation_monitor.h"
#include "cloning_delivery.h"
#include "cloning_options.h"

#include <stdexcept>

namespace qvac::conversation::detail {
namespace {
struct StopCloneDelivery {};

void require_unconditioned_clone(const SpeechSegment & segment) {
    if (segment.pace != 1.0f || segment.emotion != "neutral") {
        throw std::invalid_argument("Dynamic pace and emotion require the Parler TTS adapter");
    }
}

// These engines retain reference-speaker features from construction. Their
// void callbacks can abort synthesis by throwing; returned PCM is only a
// fallback for batch mode, never a second delivery of streamed audio.
template<typename Engine>
class BufferedCloneSynthesizer final : public Synthesizer {
public:
    template<typename Options>
    BufferedCloneSynthesizer(const SynthesizerConfig & config, const Options & options, int callback_rate)
        : engine_(options), config_(config), callback_rate_(callback_rate) {}

    void synthesize(const SpeechSegment & segment, const AudioCallback & callback, Cancellation & cancellation) override {
        require_unconditioned_clone(segment);
        if (cancellation.cancelled()) return;
        CancellationMonitor monitor(cancellation, [this] { engine_.cancel(); });
        CloneAudioDelivery delivery(config_, callback, cancellation);
        try {
            const auto result = engine_.synthesize(segment.text, [&](const float * pcm, std::size_t count, int, bool) {
                if (!delivery.stream(pcm, count, callback_rate_)) throw StopCloneDelivery{};
            });
            delivery.finish(result.pcm.data(), result.pcm.size(), result.sample_rate);
        } catch (const StopCloneDelivery &) {
            engine_.cancel();
        } catch (...) {
            if (!cancellation.cancelled()) throw;
        }
    }

private:
    Engine engine_;
    SynthesizerConfig config_;
    int callback_rate_;
};

class Audio8Synthesizer final : public Synthesizer {
public:
    explicit Audio8Synthesizer(const SynthesizerConfig & config)
        : engine_(audio8_options(config)), config_(config) {
        if (!config.reference_audio_path.empty()) {
            voice_ = tts_cpp::audio8::load_voice_prompt(config.reference_audio_path, config.reference_text);
        }
    }

    void synthesize(const SpeechSegment & segment, const AudioCallback & callback, Cancellation & cancellation) override {
        require_unconditioned_clone(segment);
        if (cancellation.cancelled()) return;
        CancellationMonitor monitor(cancellation, [this] { engine_.cancel(); });
        CloneAudioDelivery delivery(config_, callback, cancellation);
        const tts_cpp::audio8::AudioCallback on_chunk = [&](const float * pcm, std::size_t count, int rate) {
            return delivery.stream(pcm, count, rate);
        };
        try {
            const auto result = voice_.empty() ? engine_.synthesize_stream(segment.text, on_chunk)
                                              : engine_.synthesize_stream(segment.text, voice_, on_chunk);
            delivery.finish(result.pcm.data(), result.pcm.size(), result.sample_rate);
        } catch (...) {
            if (!cancellation.cancelled()) throw;
        }
    }

private:
    tts_cpp::audio8::Engine engine_;
    SynthesizerConfig config_;
    tts_cpp::audio8::VoicePrompt voice_;
};
} // namespace

std::unique_ptr<Synthesizer> make_cloning_synthesizer(const SynthesizerConfig & config) {
    if (config.engine == "chatterbox") {
        return std::make_unique<BufferedCloneSynthesizer<tts_cpp::chatterbox::Engine>>(
            config, chatterbox_options(config), config.sample_rate);
    }
    if (config.engine == "cosyvoice") {
        return std::make_unique<BufferedCloneSynthesizer<tts_cpp::cosyvoice::Engine>>(
            config, cosyvoice_options(config), tts_cpp::cosyvoice::kNativeSampleRate);
    }
    if (config.engine == "audio8") return std::make_unique<Audio8Synthesizer>(config);
    throw std::invalid_argument("Unknown voice cloning engine");
}
} // namespace qvac::conversation::detail
