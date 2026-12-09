#include "conversation/adapters.h"
#include "audio_activity.h"
#include "adapters_cloning.h"
#include "cancellation_monitor.h"
#include "speech_padding.h"
#include "terminal_text.h"
#include "pocket_options.h"
#include "parler_options.h"
#include "ggml-backend.h"
#include "llama.h"

#include "tts-cpp/parler/engine.h"
#include "tts-cpp/pocket/engine.h"
#include "tts-cpp/supertonic/engine.h"
#ifdef CONVERSATION_HAS_WHISPER
#include "whisper.h"
#endif
#ifdef CONVERSATION_HAS_PARAKEET
#include "parakeet/engine.h"
#include "parakeet/log.h"
#endif

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace qvac::conversation {
namespace {
constexpr float silence_no_speech_threshold = 0.6f;
constexpr int parler_sample_rate = 44100;
constexpr int minimum_sample_rate = 8000;
constexpr int maximum_sample_rate = 192000;
constexpr int maximum_language_gate_ms = 20000;
std::atomic<bool> verbose_runtime_logs{false};

void runtime_log(ggml_log_level level, const char * text, void *) {
    if (verbose_runtime_logs.load() || level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(detail::escape_terminal_text(text).c_str(), stderr);
    }
}

using detail::CancellationMonitor;

void validate_audio(const Audio & audio) {
    if (audio.sample_rate != input_sample_rate || audio.samples.empty() ||
        audio.samples.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("ASR requires nonempty 16 kHz mono PCM within the sample count limit");
    }
    for (float sample : audio.samples) {
        if (!std::isfinite(sample)) {
            throw std::invalid_argument("ASR PCM contains a nonfinite sample");
        }
    }
}

void validate_recognizer_config(const RecognizerConfig & config) {
    if (config.engine != "whisper" && config.engine != "parakeet") {
        throw std::invalid_argument("ASR engine must be whisper or parakeet");
    }
    if (config.model_path.empty() || config.threads <= 0 || config.max_tokens <= 0 || config.gpu_layers < 0 ||
        !std::isfinite(config.minimum_rms) || config.minimum_rms < 0 || config.minimum_rms > 1 ||
        config.streaming_chunk_ms < 0 || config.streaming_lookahead_ms < 0 ||
        config.streaming_language_gate_ms < 0 || config.streaming_language_gate_ms > maximum_language_gate_ms) {
        throw std::invalid_argument("ASR requires a model path, positive threads and token limit, nonnegative GPU layers and streaming intervals, and minimum RMS in [0, 1]");
    }
}

bool forward_audio(const AudioCallback & callback, Cancellation & cancellation,
                   const float * pcm, std::size_t samples, int sample_rate) {
    if (cancellation.cancelled()) return false;
    if (callback && !callback(pcm, samples, sample_rate)) {
        cancellation.cancel();
        return false;
    }
    return true;
}

void require_unconditioned(const SpeechSegment & segment) {
    if (segment.pace != 1.0f || segment.emotion != "neutral") {
        throw std::invalid_argument("Dynamic pace and emotion require the Parler TTS adapter");
    }
}

#ifdef CONVERSATION_HAS_WHISPER
struct WhisperDeleter {
    void operator()(whisper_context * context) const { whisper_free(context); }
};

class WhisperRecognizer final : public Recognizer {
public:
    explicit WhisperRecognizer(const RecognizerConfig & config) : config_(config) {
        if (config.backend != "cpu" && config.backend != "auto") {
            throw std::invalid_argument("Whisper supports backend cpu or auto; use GPU layers to enable its compiled GPU backend");
        }
        if (!config.backends_dir.empty()) ggml_backend_load_all_from_path(config.backends_dir.c_str());
        auto options = whisper_context_default_params();
        options.use_gpu = config.backend != "cpu" && config.gpu_layers > 0;
        context_.reset(whisper_init_from_file_with_params(config.model_path.c_str(), options));
        if (!context_) throw std::runtime_error("Failed to load Whisper model: " + config.model_path);
    }

    std::string transcribe(const Audio & audio, Cancellation & cancellation) override {
        validate_audio(audio);
        if (cancellation.cancelled() || !detail::has_minimum_rms(audio.samples, config_.minimum_rms)) return {};
        auto options = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        options.n_threads = config_.threads;
        options.no_context = true;
        options.no_timestamps = true;
        options.print_progress = false;
        options.print_realtime = false;
        options.print_timestamps = false;
        options.suppress_nst = true;
        options.language = config_.language.c_str();
        options.max_tokens = config_.max_tokens;
        options.temperature = 0;
        options.temperature_inc = 0;
        options.abort_callback = [](void * data) { return static_cast<Cancellation *>(data)->cancelled(); };
        options.abort_callback_user_data = &cancellation;
        options.vad = !config_.vad_model_path.empty();
        options.vad_model_path = options.vad ? config_.vad_model_path.c_str() : nullptr;
        const int status = whisper_full(context_.get(), options, audio.samples.data(),
                                        static_cast<int>(audio.samples.size()));
        if (cancellation.cancelled()) return {};
        if (status != 0) throw std::runtime_error("Whisper transcription failed");
        std::string text;
        const int segments = whisper_full_n_segments(context_.get());
        for (int i = 0; i < segments; ++i) {
            if (whisper_full_get_segment_no_speech_prob(context_.get(), i) < silence_no_speech_threshold) {
                text += whisper_full_get_segment_text(context_.get(), i);
            }
        }
        return text;
    }

private:
    RecognizerConfig config_;
    std::unique_ptr<whisper_context, WhisperDeleter> context_;
};
#endif

#ifdef CONVERSATION_HAS_PARAKEET
class ParakeetRecognitionStream final : public RecognitionStream {
public:
    ParakeetRecognitionStream(parakeet::Engine & engine, const RecognizerConfig & config,
                              TranscriptCallback callback)
        : engine_(engine), minimum_rms_(config.minimum_rms), callback_(std::move(callback)) {
        parakeet::StreamingOptions options;
        options.chunk_ms = config.streaming_chunk_ms;
        options.right_lookahead_ms = config.streaming_lookahead_ms;
        options.emit_partials = true;
        stream_ = engine_.stream_start(options,
            [this](const parakeet::StreamingSegment & segment) { receive(segment); },
            config.streaming_language_gate_ms);
    }

    void push(const Audio & audio, Cancellation & stop) override {
        validate_audio(audio);
        if (stop.cancelled()) return;
        has_speech_ = has_speech_ || detail::has_minimum_rms(audio.samples, minimum_rms_);
        CancellationMonitor monitor(stop, [this] { engine_.cancel(); });
        stream_->feed_pcm_f32(audio.samples.data(), static_cast<int>(audio.samples.size()));
    }

    std::string finish(Cancellation & stop) override {
        if (stop.cancelled() || !has_speech_) return {};
        CancellationMonitor monitor(stop, [this] { engine_.cancel(); });
        stream_->finalize();
        return stop.cancelled() ? std::string{} : joined(pending_, pending_starts_word_);
    }

private:
    parakeet::Engine & engine_;
    float minimum_rms_;
    TranscriptCallback callback_;
    std::unique_ptr<parakeet::StreamSession> stream_;
    std::string committed_, pending_;
    bool has_speech_ = false, pending_starts_word_ = true;

    std::string joined(const std::string & text, bool starts_word) const {
        const bool separator = !committed_.empty() && !text.empty() && starts_word &&
            !std::isspace(static_cast<unsigned char>(committed_.back())) &&
            !std::isspace(static_cast<unsigned char>(text.front()));
        return committed_ + (separator ? " " : "") + text;
    }

    void receive(const parakeet::StreamingSegment & segment) {
        if (segment.is_final) {
            committed_ = joined(segment.text, segment.starts_word);
            pending_.clear();
        } else {
            pending_ = segment.text;
            pending_starts_word_ = segment.starts_word;
        }
        if (has_speech_ && callback_) callback_(joined(pending_, pending_starts_word_));
    }
};

parakeet::EngineOptions parakeet_options(const RecognizerConfig & config) {
    if (!config.vad_model_path.empty()) {
        throw std::invalid_argument("The external Silero VAD model option belongs to the Whisper adapter");
    }
    parakeet::EngineOptions options;
    options.model_gguf_path = config.model_path;
    options.n_threads = config.threads;
    options.n_gpu_layers = config.gpu_layers;
    options.language = config.language;
    options.backend = config.backend;
    options.backends_dir = config.backends_dir;
    return options;
}

class ParakeetRecognizer final : public Recognizer {
public:
    explicit ParakeetRecognizer(const RecognizerConfig & config)
        : engine_(parakeet_options(config)), minimum_rms_(config.minimum_rms), config_(config) {}

    std::string transcribe(const Audio & audio, Cancellation & cancellation) override {
        validate_audio(audio);
        if (cancellation.cancelled() || !detail::has_minimum_rms(audio.samples, minimum_rms_)) return {};
        CancellationMonitor monitor(cancellation, [this] { engine_.cancel(); });
        const auto result = engine_.transcribe_samples(audio.samples.data(),
            static_cast<int>(audio.samples.size()), audio.sample_rate);
        return cancellation.cancelled() ? std::string{} : result.text;
    }

    std::unique_ptr<RecognitionStream> start_stream(const TranscriptCallback & callback) override {
        return std::make_unique<ParakeetRecognitionStream>(engine_, config_, callback);
    }

private:
    parakeet::Engine engine_;
    float minimum_rms_;
    RecognizerConfig config_;
};
#endif

tts_cpp::supertonic::EngineOptions supertonic_options(const SynthesizerConfig & config) {
    tts_cpp::supertonic::EngineOptions options;
    options.model_gguf_path = config.model_path;
    options.voice = config.voice;
    options.voice_json_path = config.voice_json_path;
    options.language = config.language;
    options.n_threads = config.threads;
    options.n_gpu_layers = config.gpu_layers;
    options.backend = config.backend;
    options.backends_dir = config.backends_dir;
    options.seed = config.seed;
    options.steps = config.steps;
    options.pace = config.pace;
    options.output_sample_rate = config.sample_rate;
    options.stream_chunk_tokens = config.stream_chunk_size;
    return options;
}

struct StopSynthesis {};

detail::SpeechPaddingConfig speech_padding_options(const SynthesizerConfig & config) {
    return {config.trim_silence, config.leading_silence_ms, config.trailing_silence_ms, config.silence_rms};
}

bool forward_speech_audio(const AudioCallback & callback, Cancellation & cancellation,
                          const float * pcm, std::size_t count, int rate,
                          const detail::SpeechPaddingConfig & padding) {
    if (cancellation.cancelled()) return false;
    const auto range = detail::find_speech_range(pcm, count, rate, padding);
    if (range.begin == range.end) return !cancellation.cancelled();
    return forward_audio(callback, cancellation, pcm + range.begin, range.end - range.begin, rate);
}

class SupertonicSynthesizer final : public Synthesizer {
public:
    explicit SupertonicSynthesizer(const SynthesizerConfig & config)
        : engine_(supertonic_options(config)), sample_rate_(config.sample_rate),
          preserve_segments_(config.stream_chunk_size == 0), padding_(speech_padding_options(config)) {}

    void release_thread_resources() noexcept override { engine_.release_thread_resources(); }

    void synthesize(const SpeechSegment & segment, const AudioCallback & callback,
                    Cancellation & cancellation) override {
        require_unconditioned(segment);
        if (cancellation.cancelled()) return;
        CancellationMonitor monitor(cancellation, [this] { engine_.cancel(); });
        bool delivered = false;
        try {
            const tts_cpp::supertonic::StreamCallback on_chunk = [&](const float * pcm, std::size_t count, int, bool) {
                delivered = true;
                if (!forward_speech_audio(callback, cancellation, pcm, count, sample_rate_, padding_)) throw StopSynthesis{};
            };
            auto result = preserve_segments_ ? engine_.synthesize_segment(segment.text, on_chunk)
                                            : engine_.synthesize(segment.text, on_chunk);
            if (!delivered) forward_speech_audio(callback, cancellation, result.pcm.data(), result.pcm.size(), result.sample_rate, padding_);
        } catch (const StopSynthesis &) {
            engine_.cancel();
        } catch (...) {
            if (!cancellation.cancelled()) throw;
        }
    }

private:
    tts_cpp::supertonic::Engine engine_;
    int sample_rate_;
    bool preserve_segments_;
    detail::SpeechPaddingConfig padding_;
};

class PocketSynthesizer final : public Synthesizer {
public:
    explicit PocketSynthesizer(const SynthesizerConfig & config) : engine_(detail::pocket_options(config)) {}

    void synthesize(const SpeechSegment & segment, const AudioCallback & callback,
                    Cancellation & cancellation) override {
        require_unconditioned(segment);
        if (cancellation.cancelled()) return;
        CancellationMonitor monitor(cancellation, [this] { engine_.cancel(); });
        const auto result = engine_.synthesize_stream(segment.text, [&](const float * pcm, std::size_t count, int rate) {
            return forward_audio(callback, cancellation, pcm, count, rate);
        });
        if (result.cancelled) cancellation.cancel();
    }

private:
    tts_cpp::pocket::Engine engine_;
};

class ParlerSynthesizer final : public Synthesizer {
public:
    explicit ParlerSynthesizer(const SynthesizerConfig & config)
        : engine_(detail::parler_options(config)), description_(config.description) {}

    void synthesize(const SpeechSegment & segment, const AudioCallback & callback,
                    Cancellation & cancellation) override {
        if (cancellation.cancelled()) return;
        const auto description = detail::describe_parler_segment(description_, segment);
        CancellationMonitor monitor(cancellation, [this] { engine_.cancel(); });
        bool delivered = false;
        try {
            auto result = engine_.synthesize(segment.text, description, [&](const float * pcm, std::size_t count, int, bool) {
                delivered = true;
                if (!forward_audio(callback, cancellation, pcm, count, parler_sample_rate)) throw StopSynthesis{};
            });
            if (!delivered) forward_audio(callback, cancellation, result.pcm.data(), result.pcm.size(), result.sample_rate);
        } catch (const StopSynthesis &) {
            engine_.cancel();
        } catch (...) {
            if (!cancellation.cancelled()) throw;
        }
    }

private:
    tts_cpp::parler::Engine engine_;
    std::string description_;
};

void validate_synthesizer_config(const SynthesizerConfig & config) {
    detail::validate_speech_padding(speech_padding_options(config));
    if (config.engine != "supertonic" && config.engine != "pocket" && config.engine != "parler" &&
        config.engine != "chatterbox" && config.engine != "cosyvoice" && config.engine != "audio8") {
        throw std::invalid_argument("TTS engine must be supertonic, pocket, parler, chatterbox, cosyvoice, or audio8");
    }
    const bool missing_model = config.model_path.empty() &&
        !(config.engine == "cosyvoice" && !config.cosyvoice_model_dir.empty());
    if (missing_model || config.threads <= 0 || config.gpu_layers < 0 ||
        config.steps < 0 || config.stream_chunk_size < 0 || config.max_frames <= 0 || config.pocket_max_tokens <= 0 ||
        config.sample_rate < minimum_sample_rate || config.sample_rate > maximum_sample_rate) {
        throw std::invalid_argument("Invalid TTS model path, thread count, generation limit, or sample rate");
    }
}
} // namespace

std::unique_ptr<Recognizer> make_recognizer(const RecognizerConfig & config) {
    validate_recognizer_config(config);
    if (config.engine == "whisper") {
#ifdef CONVERSATION_HAS_WHISPER
        return std::make_unique<WhisperRecognizer>(config);
#else
        throw std::runtime_error("Whisper adapter is disabled in this build");
#endif
    }
#ifdef CONVERSATION_HAS_PARAKEET
    return std::make_unique<ParakeetRecognizer>(config);
#else
    throw std::runtime_error("Parakeet adapter is disabled in this build");
#endif
}

std::unique_ptr<Synthesizer> make_synthesizer(const SynthesizerConfig & config) {
    validate_synthesizer_config(config);
    if (config.engine == "supertonic") return std::make_unique<SupertonicSynthesizer>(config);
    if (config.engine == "pocket") return std::make_unique<PocketSynthesizer>(config);
    if (config.engine == "parler") return std::make_unique<ParlerSynthesizer>(config);
    return detail::make_cloning_synthesizer(config);
}

void configure_runtime_logging(bool verbose) {
    verbose_runtime_logs.store(verbose);
    llama_log_set(runtime_log, nullptr);
#ifdef CONVERSATION_HAS_WHISPER
    whisper_log_set(runtime_log, nullptr);
#endif
#ifdef CONVERSATION_HAS_PARAKEET
    parakeet_log_set(runtime_log, nullptr);
#endif
    ggml_log_set(runtime_log, nullptr);
}
} // namespace qvac::conversation
