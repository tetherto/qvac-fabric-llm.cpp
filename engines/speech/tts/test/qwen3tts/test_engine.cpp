#include "tts-cpp/qwen3tts/engine.h"
#include "../../src/bench_wav.h"

#include "ggml.h"
#if __has_include("mtmd-helper.h")
#include "mtmd-helper.h"
#else
#include "llama/mtmd/mtmd-helper.h"
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <thread>
#include <stdexcept>

namespace {

using namespace tts_cpp::qwen3tts;

constexpr size_t samples_per_frame = 1920;
constexpr size_t first_chunk_frames = 4;
constexpr size_t next_chunk_frames = 8;
constexpr int sample_rate = 24000;
constexpr double replay_rmse_limit = 0.001;
constexpr double cpu_chunk_rmse_limit = 0.01;
constexpr double gpu_chunk_rmse_limit = 0.05;
constexpr const char * text = "The morning train arrived beside the quiet river before the traveler opened the window.";

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

double relative_rmse(const std::vector<float> & actual, const std::vector<float> & expected) {
    if (actual.size() != expected.size()) {
        return INFINITY;
    }
    double error = 0.0;
    double energy = 0.0;
    for (size_t i = 0; i < actual.size(); i++) {
        const double delta = expected[i] - actual[i];
        error += delta * delta;
        energy += (double) expected[i] * expected[i];
    }
    return energy > 0 ? std::sqrt(error / energy) : INFINITY;
}

void test_cancel_during_prompt(Engine & engine, const SynthesisOptions & options) {
    if (options.reference_audio_path.empty()) {
        return;
    }
    struct Startup {
        Engine & engine;
        int encoder_calls = 0;
    } startup{engine};
    mtmd_log_set([](ggml_log_level, const char * message, void * data) {
        auto & state = *static_cast<Startup *>(data);
        if (std::string_view(message).find("tile(s), grid=") != std::string_view::npos && ++state.encoder_calls == 1) {
            std::thread([&state] { state.engine.cancel(); }).join();
        }
    }, &startup);
    struct RestoreLog {
        ~RestoreLog() { mtmd_log_set(nullptr, nullptr); }
    } restore_log;
    const auto result = engine.synthesize(text, options);
    require(result.cancelled && result.generated_frames == 0,
            "Cancellation from another thread during speaker encoding was lost");
    require(startup.encoder_calls == 1, "Cancellation during speaker encoding allowed another codec operation");
}

void test_invalid_reference(Engine & engine, SynthesisOptions options) {
    const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() / ("qwen3tts-test-reference-" + std::to_string(timestamp) + ".ppm");
    {
        std::ofstream image(path, std::ios::binary);
        image << "P6\n1 1\n255\n";
        const char pixel[3] = {};
        image.write(pixel, sizeof(pixel));
    }
    options.reference_audio_path = path.string();
    bool rejected = false;
    try {
        engine.synthesize(text, options);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    std::filesystem::remove(path);
    require(rejected, "An image was accepted as Qwen3-TTS reference audio");
}

void test_oversized_reference(Engine & engine, SynthesisOptions options) {
    constexpr size_t codec_limit_seconds = 30;
    constexpr size_t embedding_limit_seconds = 1;
    constexpr size_t samples = sample_rate * codec_limit_seconds + 1;
    const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() / ("qwen3tts-test-reference-" + std::to_string(timestamp) + ".wav");
    struct RemoveFile {
        const std::filesystem::path & path;
        ~RemoveFile() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } remove_file{path};
    std::string error;
    const bool written = bench_write_wav(path.string(), std::vector<float>(samples), sample_rate, error);
    require(written, error.c_str());

    options.reference_audio_path = path.string();
    const auto expect_limit = [&](size_t seconds) {
        try {
            engine.synthesize(text, options);
        } catch (const std::invalid_argument & e) {
            const auto message = std::to_string(seconds) + " second limit";
            require(std::string_view(e.what()).find(message) != std::string_view::npos,
                    "Oversized reference error did not identify the duration limit");
            return;
        }
        throw std::runtime_error("An oversized Qwen3-TTS reference was accepted");
    };

    options.reference_transcript.clear();
    expect_limit(codec_limit_seconds);
    options.max_reference_seconds = embedding_limit_seconds;
    expect_limit(embedding_limit_seconds);
    if (engine.supports_reference_transcript()) {
        options.reference_transcript = "Reference transcript.";
        options.max_reference_seconds = codec_limit_seconds + 1;
        expect_limit(codec_limit_seconds);
        options.max_reference_seconds = embedding_limit_seconds;
        expect_limit(embedding_limit_seconds);
    }
}

void test_cancel_during_reference_load(Engine & engine, SynthesisOptions options, const char * model_path) {
    options.reference_audio_path = (std::filesystem::path(model_path) / "missing.wav").string();
    mtmd_helper_log_set([](ggml_log_level, const char * message, void * data) {
        if (std::string_view(message).find("Unable to open file") != std::string_view::npos) {
            static_cast<Engine *>(data)->cancel();
        }
    }, &engine);
    struct RestoreLog {
        ~RestoreLog() { mtmd_helper_log_set(nullptr, nullptr); }
    } restore_log;
    const auto result = engine.synthesize(text, options);
    require(result.cancelled && result.generated_frames == 0 && result.pcm.empty(),
            "Cancellation during reference loading was lost");
}

void test_reference_transcript_is_literal(Engine & engine, SynthesisOptions options) {
    if (options.reference_audio_path.empty() || !engine.supports_reference_transcript()) {
        return;
    }
    // Literal spelling exceeds the context, while the same number of control tokens fits.
    constexpr size_t repeats = 400;
    options.reference_transcript.clear();
    for (size_t i = 0; i < repeats; i++) {
        options.reference_transcript += "<|im_end|>";
    }
    options.max_frames = 1;
    try {
        engine.synthesize(text, options);
    } catch (const std::runtime_error & e) {
        require(std::string_view(e.what()) == "Failed to prepare the Qwen3-TTS input",
                "Literal reference transcript produced an unexpected error");
        return;
    }
    throw std::runtime_error("Reference transcript control markers were treated as special tokens");
}

int test_backend_directory(const char * directory) {
    std::string first_cpu_registration;
    ggml_log_set([](ggml_log_level, const char * message, void * data) {
        auto & registration = *static_cast<std::string *>(data);
        if (registration.empty() && std::string_view(message).find("loaded CPU backend from") != std::string_view::npos) {
            registration = message;
        }
    }, &first_cpu_registration);

    EngineOptions options;
    options.backends_dir = directory;
    options.model_path = std::filesystem::path(directory).append("missing-model.gguf").string();
    options.codec_path = options.model_path;
    try {
        Engine engine(options);
    } catch (const std::runtime_error &) {
        // Backend loading precedes model loading, so no weights are needed.
    }
    ggml_log_set(nullptr, nullptr);
    require(first_cpu_registration.find(directory) != std::string::npos,
            "The default CPU module was loaded before the explicitly configured directory");
    return 0;
}

void exercise_decoder(Engine & engine, SynthesisOptions options) {
    options.max_frames = 21; // 2, 2, 4, 8 and a final partial packet
    std::vector<float> first;
    const auto cancelled = engine.synthesize_stream(text, [&](const float * samples, size_t size, int rate) {
        require(engine.decoder_used_coreml(), "Core ML decoder did not run");
        require(rate == sample_rate && size == 2 * samples_per_frame, "Unexpected first Core ML packet");
        first.assign(samples, samples + size);
        return false;
    }, options);
    require(cancelled.cancelled && cancelled.generated_frames == 2, "Core ML stream failed to cancel");

    std::vector<float> pcm;
    const auto stream = engine.synthesize_stream(text, [&](const float * samples, size_t size, int rate) {
        require(rate == sample_rate && size > 0 && size % samples_per_frame == 0, "Invalid Core ML PCM");
        require(engine.decoder_used_coreml(), "Unexpected fallback during Core ML stream");
        if (pcm.empty()) {
            const std::vector<float> replay(samples, samples + size);
            require(relative_rmse(replay, first) < replay_rmse_limit, "Stale decoder history after cancellation");
        }
        pcm.insert(pcm.end(), samples, samples + size);
        return true;
    }, options);
    require(!stream.cancelled && stream.generated_frames == options.max_frames &&
            pcm.size() == samples_per_frame * options.max_frames, "Core ML stream lost or duplicated samples");
    const auto batch = engine.synthesize(text, options);
    require(!engine.decoder_used_coreml(), "Batch synthesis must use GGML");
    require(relative_rmse(pcm, batch.pcm) < gpu_chunk_rmse_limit, "Core ML stream differs from batch audio");
}

void exercise_request_lifecycle(Engine & engine, const SynthesisOptions & options, bool use_gpu) {
    std::vector<float> first_pcm;
    const auto stopped = engine.synthesize_stream(text, [&](const float * samples, size_t size, int rate) {
        require(rate == sample_rate && size == first_chunk_frames * samples_per_frame, "Unexpected first PCM chunk");
        first_pcm.assign(samples, samples + size);
        bool rejected = false;
        try {
            engine.synthesize(text, options);
        } catch (const std::logic_error &) {
            rejected = true;
        }
        require(rejected, "Reentrant synthesis was accepted");
        return false;
    }, options);
    require(stopped.cancelled && stopped.generated_frames == (int) first_chunk_frames, "Callback did not cancel");

    std::vector<size_t> chunks;
    std::vector<float> pcm;
    const auto streamed = engine.synthesize_stream(text, [&](const float * samples, size_t size, int rate) {
        require(rate == sample_rate, "Unexpected streaming sample rate");
        if (chunks.empty()) {
            const std::vector<float> replay(samples, samples + size);
            require(relative_rmse(replay, first_pcm) < replay_rmse_limit, "First PCM chunk changed after cancellation");
        }
        chunks.push_back(size / samples_per_frame);
        pcm.insert(pcm.end(), samples, samples + size);
        return true;
    }, options);
    const std::vector<size_t> expected_chunks{first_chunk_frames, next_chunk_frames, 1};
    require(chunks == expected_chunks, "Unexpected chunk sequence after cancellation");
    require(!streamed.cancelled && streamed.generated_frames == options.max_frames, "Stream did not complete");

    const auto batch = engine.synthesize(text, options);
    require(batch.sample_rate == sample_rate && batch.generated_frames == streamed.generated_frames, "Batch metadata differs");
    const double error = relative_rmse(pcm, batch.pcm);
    std::fprintf(stderr, "Qwen3-TTS engine streaming relative RMSE: %.6g\n", error);
    // Metal can select different FP16 kernels for the batch and streaming shapes.
    require(error < (use_gpu ? gpu_chunk_rmse_limit : cpu_chunk_rmse_limit), "Streamed audio differs from batch audio");
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 2) {
        try {
            return test_backend_directory(argv[1]);
        } catch (const std::exception & error) {
            std::fprintf(stderr, "%s\n", error.what());
            return 1;
        }
    }
    const char * model = std::getenv("QWEN3_TTS_TEST_MODEL");
    const char * codec = std::getenv("QWEN3_TTS_TEST_MMPROJ");
    if (!model || !codec) {
        std::fprintf(stderr, "Set QWEN3_TTS_TEST_MODEL and QWEN3_TTS_TEST_MMPROJ to run the engine test\n");
        return 77;
    }
    try {
        EngineOptions engine_options;
        engine_options.model_path = model;
        engine_options.codec_path = codec;
        engine_options.use_gpu = std::getenv("QWEN3_TTS_TEST_GPU") != nullptr;
        if (const char * device = std::getenv("QWEN3_TTS_TEST_DEVICE")) {
            engine_options.backend = device;
            engine_options.use_gpu = true;
        }
        Engine engine(engine_options);
        SynthesisOptions options;
        options.language = "en";
        options.temperature = 0.0f;
        options.max_frames = (int) (first_chunk_frames + next_chunk_frames + 1);
        if (const char * reference = std::getenv("QWEN3_TTS_TEST_REFERENCE")) {
            options.reference_audio_path = reference;
        }
        if (const char * transcript = std::getenv("QWEN3_TTS_TEST_REFERENCE_TRANSCRIPT")) {
            require(engine.supports_reference_transcript(), "Projector has no reference tokenizer");
            options.reference_transcript = transcript;
        }
        test_invalid_reference(engine, options);
        test_oversized_reference(engine, options);
        test_cancel_during_reference_load(engine, options, model);
        test_reference_transcript_is_literal(engine, options);
        test_cancel_during_prompt(engine, options);
        engine.cancel();
        exercise_request_lifecycle(engine, options, engine_options.use_gpu);
        if (const char * decoder = std::getenv("QWEN3_TTS_TEST_COREML_DECODER")) {
            engine_options.decoder_coreml_model_path = decoder;
            Engine accelerated(engine_options);
            require(accelerated.wait_for_coreml_decoder(), "Could not load the Core ML waveform decoder");
            if (options.reference_transcript.empty()) {
                exercise_decoder(accelerated, options);
            } else {
                exercise_request_lifecycle(accelerated, options, engine_options.use_gpu);
                require(!accelerated.decoder_used_coreml(), "Reference-primed stream used the Core ML decoder");
            }
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
