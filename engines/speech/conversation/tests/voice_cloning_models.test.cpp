#include "conversation/adapters.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace qvac::conversation;

namespace {
constexpr auto reference_transcript =
    "And so my fellow Americans ask not what your country can do for you "
    "ask what you can do for your country.";
constexpr auto test_sentence = "Hello, welcome back.";
constexpr int short_generation_frames = 160;
constexpr float minimum_peak = 0.0001f;
using TestClock = std::chrono::steady_clock;

bool requires_reference(const std::string & engine) {
    return engine == "chatterbox" || engine == "cosyvoice" || engine == "audio8";
}

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

std::string environment(const char * name) {
    const auto * value = std::getenv(name);
    return value ? value : "";
}

int configured_integer(const char * name, int fallback) {
    const auto value = environment(name);
    if (value.empty()) return fallback;
    std::size_t consumed = 0;
    const auto result = std::stoi(value, &consumed);
    if (consumed != value.size()) throw std::invalid_argument(std::string(name) + " must be an integer");
    return result;
}

std::string synthesis_text() {
    const auto value = environment("CONVERSATION_TEST_TTS_TEXT");
    return value.empty() ? test_sentence : value;
}

void configure_diagnostic(SynthesizerConfig & config) {
    const auto description = environment("CONVERSATION_TEST_TTS_DESCRIPTION");
    if (!description.empty()) config.description = description;
    config.threads = configured_integer("CONVERSATION_TEST_TTS_THREADS", config.threads);
    config.max_frames = configured_integer("CONVERSATION_TEST_TTS_MAX_FRAMES", config.max_frames);
    config.stream_chunk_size = configured_integer("CONVERSATION_TEST_TTS_CHUNK", config.stream_chunk_size);
    const auto backend = environment("CONVERSATION_TEST_TTS_BACKEND");
    if (!backend.empty()) config.backend = backend;
    config.gpu_layers = configured_integer("CONVERSATION_TEST_TTS_GPU_LAYERS", config.gpu_layers);
}

SynthesizerConfig model_config(const std::string & engine, const std::filesystem::path & models) {
    SynthesizerConfig config;
    config.engine = engine;
    config.reference_audio_path = environment("CONVERSATION_TEST_CLONE_WAV");
    config.reference_text = reference_transcript;
    config.backend = "cpu";
    config.max_frames = short_generation_frames;
    if (!requires_reference(engine)) {
        config.reference_audio_path.clear();
        config.reference_text.clear();
    }
    if (engine == "supertonic") {
        config.model_path = (models / "supertonic3-q8_0.gguf").string();
    } else if (engine == "parler") {
        config.model_path = (models / "parler-mini-v1-q8_0.gguf").string();
    } else if (engine == "pocket") {
        const auto bundle = models / "pocket";
        config.model_path = (bundle / "flow-lm.gguf").string();
        config.pocket_mimi_path = (bundle / "mimi.gguf").string();
        config.pocket_frontend_path = (bundle / "frontend.json").string();
        config.voice = (bundle / "voice.gguf").string();
    } else if (engine == "chatterbox") {
        config.model_path = (models / "chatterbox-t3-turbo.gguf").string();
        config.chatterbox_s3gen_path = (models / "chatterbox-s3gen.gguf").string();
    } else if (engine == "cosyvoice") {
        config.cosyvoice_model_dir = (models / "cosyvoice3").string();
    } else if (engine == "audio8") {
        config.model_path = (models / "audio8-lm-q8_0.gguf").string();
        config.audio8_codec_decoder_path = (models / "audio8-codec-decoder-q8_0.gguf").string();
        config.audio8_codec_encoder_path = (models / "audio8-codec-encoder-q8_0.gguf").string();
    } else {
        throw std::invalid_argument("Unknown speech synthesis test engine");
    }
    configure_diagnostic(config);
    return config;
}

Audio recognition_audio(const std::vector<float> & pcm, int rate) {
    Audio audio;
    const double step = double(rate) / input_sample_rate;
    audio.samples.resize(static_cast<std::size_t>(pcm.size() / step));
    for (std::size_t index = 0; index < audio.samples.size(); ++index) {
        const double position = index * step;
        const auto left = static_cast<std::size_t>(position);
        const auto right = std::min(left + 1, pcm.size() - 1);
        const auto fraction = static_cast<float>(position - left);
        audio.samples[index] = pcm[left] + fraction * (pcm[right] - pcm[left]);
    }
    return audio;
}

std::unique_ptr<Recognizer> diagnostic_recognizer() {
    const auto model = environment("CONVERSATION_TEST_TTS_ASR_MODEL");
    if (model.empty()) return {};
    RecognizerConfig config;
    config.model_path = model;
    config.language = "en";
    config.backend = "cpu";
    return make_recognizer(config);
}

void assert_audible(Synthesizer & synthesizer, Recognizer * recognizer) {
    Cancellation cancellation;
    std::size_t samples = 0;
    float peak = 0;
    int sample_rate = 0;
    std::vector<float> output;
    const auto started = TestClock::now();
    double first_audio_ms = 0;
    synthesizer.synthesize({synthesis_text()}, [&](const float * pcm, std::size_t count, int rate) {
        require(rate > 0, "Invalid callback sample rate");
        require(!sample_rate || sample_rate == rate, "Sample rate changed during synthesis");
        sample_rate = rate;
        if (!samples && count > 0) first_audio_ms = std::chrono::duration<double, std::milli>(TestClock::now() - started).count();
        samples += count;
        if (recognizer && count > 0) output.insert(output.end(), pcm, pcm + count);
        for (std::size_t index = 0; index < count; ++index) {
            require(std::isfinite(pcm[index]), "Nonfinite speech PCM");
            peak = std::max(peak, std::abs(pcm[index]));
        }
        return true;
    }, cancellation);
    require(samples > 0 && peak > minimum_peak, "Synthesis produced no audible PCM");
    const auto elapsed_ms = std::chrono::duration<double, std::milli>(TestClock::now() - started).count();
    const double audio_seconds = double(samples) / sample_rate;
    const auto realtime_factor = elapsed_ms / std::chrono::milliseconds::period::den / audio_seconds;
    std::cout << "Speech PCM: " << samples << " samples, peak " << peak
              << ", sample rate " << sample_rate << " Hz, first audio " << first_audio_ms << " ms, total " << elapsed_ms << " ms, audio "
              << audio_seconds << " seconds, RTF " << realtime_factor << '\n';
    if (recognizer) {
        Cancellation recognition;
        std::cout << "Generated speech transcript: " << recognizer->transcribe(recognition_audio(output, sample_rate), recognition) << '\n';
    }
}

void assert_callback_stop(Synthesizer & synthesizer) {
    Cancellation cancellation;
    int callbacks = 0;
    synthesizer.synthesize({synthesis_text()}, [&](const float *, std::size_t, int) {
        ++callbacks;
        return false;
    }, cancellation);
    require(callbacks == 1, "Callback rejection did not stop playback");
}

void assert_precancelled(Synthesizer & synthesizer) {
    Cancellation cancellation;
    cancellation.cancel();
    synthesizer.synthesize({synthesis_text()}, [](const float *, std::size_t, int) {
        throw std::runtime_error("Precancelled synthesis emitted audio");
        return false;
    }, cancellation);
}
} // namespace

int main() {
    std::cout.setf(std::ios::unitbuf);
    const auto engine = environment("CONVERSATION_TEST_CLONE_ENGINE");
    const auto models = environment("CONVERSATION_TEST_CLONE_MODELS");
    if (engine.empty() || models.empty() ||
        (requires_reference(engine) && environment("CONVERSATION_TEST_CLONE_WAV").empty())) {
        std::cout << "Set CONVERSATION_TEST_CLONE_ENGINE, CONVERSATION_TEST_CLONE_MODELS, "
                     "and CONVERSATION_TEST_CLONE_WAV (JFK recording; only required for Chatterbox, CosyVoice and Audio8) to run.\n";
        return 77;
    }
    try {
        configure_runtime_logging(environment("CONVERSATION_TEST_TTS_VERBOSE") == "1");
        const auto started = TestClock::now();
        auto synthesizer = make_synthesizer(model_config(engine, models));
        std::cout << "Model load: " << std::chrono::duration<double, std::milli>(TestClock::now() - started).count() << " ms\n";
        auto recognizer = diagnostic_recognizer();
        std::cout << "Synthesis text: " << synthesis_text() << '\n';
        assert_precancelled(*synthesizer);
        assert_audible(*synthesizer, recognizer.get());
        assert_callback_stop(*synthesizer);
        assert_audible(*synthesizer, recognizer.get());
        synthesizer->release_thread_resources();
        std::cout << engine << " voice synthesis, callback cancellation, and reuse passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << engine << ": " << error.what() << '\n';
        return 1;
    }
}
