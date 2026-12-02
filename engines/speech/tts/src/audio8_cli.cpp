// audio8-cli: text -> 44.1 kHz WAV through the public tts_cpp::audio8::Engine,
// the same API the SDK binding drives.
//
//   audio8-cli --lm audio8-lm-q8_0.gguf --codec-decoder audio8-codec-decoder-f16.gguf \
//       --text "Hello from a fully on-device C++ pipeline." --out out.wav
//
// Cloning is in-process: add the encoder GGUF and a reference recording with
// its transcript, and the voice comes from the recording.
//
//   audio8-cli ... --codec-encoder audio8-codec-encoder-f16.gguf \
//       --ref-audio voice.wav --ref-text "What the recording says." --out out.wav

#include "tts-cpp/audio8/engine.h"

#include "audio8/cli.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace cli = tts_cpp::audio8::cli;

namespace {

constexpr int BITS_PER_SAMPLE = 16;
constexpr int CHANNELS = 1;
constexpr float FULL_SCALE = 32767.0f;
constexpr uint32_t PCM_FORMAT_CHUNK_BYTES = 16;
constexpr uint16_t PCM_FORMAT_TAG = 1;
constexpr uint32_t HEADER_BYTES_AFTER_SIZE = 36;

using cli::options;

void write_u32(std::FILE * file, uint32_t value) {
    std::fwrite(&value, sizeof(value), 1, file);
}

void write_u16(std::FILE * file, uint16_t value) {
    std::fwrite(&value, sizeof(value), 1, file);
}

void write_tag(std::FILE * file, const char * tag) {
    std::fwrite(tag, 1, 4, file);
}

void write_header(std::FILE * file, size_t n_samples, int sample_rate) {
    const uint32_t data_bytes =
        static_cast<uint32_t>(n_samples * (BITS_PER_SAMPLE / 8) * CHANNELS);
    write_tag(file, "RIFF");
    write_u32(file, HEADER_BYTES_AFTER_SIZE + data_bytes);
    write_tag(file, "WAVE");
    write_tag(file, "fmt ");
    write_u32(file, PCM_FORMAT_CHUNK_BYTES);
    write_u16(file, PCM_FORMAT_TAG);
    write_u16(file, CHANNELS);
    write_u32(file, static_cast<uint32_t>(sample_rate));
    write_u32(file,
              static_cast<uint32_t>(sample_rate * CHANNELS * (BITS_PER_SAMPLE / 8)));
    write_u16(file, CHANNELS * (BITS_PER_SAMPLE / 8));
    write_u16(file, BITS_PER_SAMPLE);
    write_tag(file, "data");
    write_u32(file, data_bytes);
}

int16_t to_pcm16(float sample) {
    const float clipped = std::max(-1.0f, std::min(1.0f, sample));
    return static_cast<int16_t>(std::lrintf(clipped * FULL_SCALE));
}

void write_samples(std::FILE * file, const std::vector<float> & pcm) {
    for (float sample : pcm) {
        const int16_t value = to_pcm16(sample);
        std::fwrite(&value, sizeof(value), 1, file);
    }
}

bool write_wav(const std::string & path, const std::vector<float> & pcm, int sample_rate) {
    std::FILE * file = std::fopen(path.c_str(), "wb");
    if (!file) return false;
    write_header(file, pcm.size(), sample_rate);
    write_samples(file, pcm);
    std::fclose(file);
    return true;
}

bool write_text(const std::string & path, const std::string & text) {
    std::FILE * file = std::fopen(path.c_str(), "wb");
    if (!file) return false;
    const bool ok = std::fwrite(text.data(), 1, text.size(), file) == text.size();
    return std::fclose(file) == 0 && ok;
}

tts_cpp::audio8::VoicePrompt load_voice(const options & opts) {
    if (opts.ref_audio.empty()) return {};
    return tts_cpp::audio8::load_voice_prompt(opts.ref_audio, opts.ref_text);
}

tts_cpp::audio8::EngineOptions to_engine_options(const options & opts) {
    tts_cpp::audio8::EngineOptions engine;
    engine.lm_gguf_path = opts.lm;
    engine.codec_decoder_gguf_path = opts.codec_decoder;
    engine.codec_encoder_gguf_path = opts.codec_encoder;
    engine.n_threads = opts.threads;
    engine.n_gpu_layers = opts.n_gpu_layers;
    engine.greedy = opts.greedy;
    engine.seed = opts.seed;
    engine.temperature = opts.temperature;
    engine.top_k = opts.top_k;
    engine.top_p = opts.top_p;
    engine.max_frames = opts.max_frames;
    engine.output_sample_rate = opts.output_sample_rate;
    engine.verbose = opts.verbose;
    engine.backends_dir = opts.backends_dir;
    if (!opts.backend.empty()) engine.backend = opts.backend;
    using CoremlOptions = tts_cpp::CoremlOptions;
    if (!opts.coreml_cache_dir.empty()) engine.coreml.cache_dir = opts.coreml_cache_dir;
    if (!opts.coreml_units.empty()) engine.coreml.compute_units = opts.coreml_units;
    if (opts.coreml_require) engine.coreml.use = CoremlOptions::Use::require;
    if (opts.coreml_wait == "none") engine.coreml.wait = CoremlOptions::Wait::none;
    if (opts.coreml_wait == "construct") engine.coreml.wait = CoremlOptions::Wait::construct;
    if (opts.coreml_wait == "call") engine.coreml.wait = CoremlOptions::Wait::call;
    if (opts.coreml_prewarm == "none") engine.coreml.prewarm = CoremlOptions::Prewarm::none;
    if (opts.coreml_prewarm == "minimal") engine.coreml.prewarm = CoremlOptions::Prewarm::minimal;
    if (opts.coreml_prewarm == "predicted") engine.coreml.prewarm = CoremlOptions::Prewarm::predicted;
    if (opts.coreml_prewarm == "all") engine.coreml.prewarm = CoremlOptions::Prewarm::all;
    engine.coreml_ignore_prebuilt = opts.coreml_ignore_prebuilt;
#if defined(__APPLE__)
    const char * shared_cache = std::getenv("QVAC_COREML_CACHE_DIR");
    const char * home = std::getenv("HOME");
    if (!engine.coreml.cache_dir && (!shared_cache || !*shared_cache) && home && *home) {
        engine.coreml.cache_dir =
            std::string(home) + "/Library/Application Support/qvac-speech/coreml";
    }
#endif
    return engine;
}

tts_cpp::audio8::SynthesisResult speak(tts_cpp::audio8::Engine & engine,
                                       const options & opts,
                                       const tts_cpp::audio8::VoicePrompt & voice) {
    const auto started = std::chrono::steady_clock::now();
    double first_audio_ms = -1.0;
    size_t chunks = 0;
    const auto callback = [&](const float *, size_t, int) {
        if (chunks++ == 0) {
            first_audio_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - started).count();
        }
        return true;
    };
    auto result = opts.stream ? engine.synthesize_stream(opts.text, voice, callback)
                              : engine.synthesize(opts.text, voice);
    const double total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    if (!opts.stream) first_audio_ms = total_ms;
    std::fprintf(stderr,
        "[audio8-performance] mode=%s first_audio_ms=%.3f total_ms=%.3f audio_s=%.3f realtime_factor=%.3f chunks=%zu\n",
        opts.stream ? "stream" : "batch", first_audio_ms, total_ms, result.duration_s,
        result.duration_s > 0 ? total_ms / (1000.0 * result.duration_s) : 0.0, chunks);
    return result;
}

}  // namespace

int main(int argc, char ** argv) {
    options opts;
    if (!cli::parse_args(argc, argv, opts)) {
        cli::print_usage(argv[0]);
        return 1;
    }

    if (!opts.ref_audio.empty() && opts.codec_encoder.empty()) {
        std::fprintf(stderr, "--ref-audio needs --codec-encoder\n");
        return 1;
    }

    try {
        const tts_cpp::audio8::VoicePrompt voice = load_voice(opts);
        const auto constructing = std::chrono::steady_clock::now();
        tts_cpp::audio8::Engine engine(to_engine_options(opts));
        const double construct_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - constructing).count();
        const tts_cpp::audio8::SynthesisResult result = speak(engine, opts, voice);
        std::fprintf(stderr,
            "[audio8-coreml] construct_ms=%.3f codec=%s coreml_pending=%s\n",
            construct_ms, result.codec_synthesis_backend.c_str(),
            result.coreml_pending ? "true" : "false");
        if (!opts.coreml_status_json.empty() &&
            !write_text(opts.coreml_status_json, engine.coreml_status() + "\n")) {
            std::fprintf(stderr, "cannot write %s\n", opts.coreml_status_json.c_str());
            return 1;
        }
        if (!write_wav(opts.out, result.pcm, result.sample_rate)) {
            std::fprintf(stderr, "cannot write %s\n", opts.out.c_str());
            return 1;
        }
        if (!opts.codes_out.empty() &&
            !cli::write_codes(opts.codes_out, result.codes, result.frames)) {
            std::fprintf(stderr, "cannot write %s\n", opts.codes_out.c_str());
            return 1;
        }
        std::printf("%s: %d frames, %.2f s at %d Hz on %s\n", opts.out.c_str(),
                    result.frames, result.duration_s, result.sample_rate,
                    engine.backend_name().c_str());
    } catch (const std::exception & failure) {
        std::fprintf(stderr, "%s\n", failure.what());
        return 1;
    }
    return 0;
}
