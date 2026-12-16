#pragma once

#include "tts-cpp/export.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tts_cpp::qwen3tts {

struct EngineOptions {
    std::string model_path;
    std::string codec_path; // matching Qwen3-TTS mmproj GGUF
    int n_threads = 4;
    uint32_t context = 1024;
    uint32_t batch = 128;
    bool use_gpu = false;
    std::string backend; // optional ggml device name, for example MTL0
    std::string backends_dir;
    std::string coreml_model_path; // compiled code predictor built for codec_path
    bool coreml_required = false;
    std::string speaker_coreml_model_path; // optional compiled speaker encoder, falls back to GGML
    std::string decoder_coreml_model_path; // optional compiled streaming DAC, falls back to GGML
};

struct SynthesisOptions {
    std::string language = "auto";
    std::string voice;
    std::string instructions;
    std::string reference_audio_path;
    std::string reference_transcript; // enables transcript-conditioned cloning on Base
    bool interleave_text = false;
    int max_frames = 512;
    uint32_t seed = 1234;
    float temperature = 0.9f;
    int top_k = 50;
    float top_p = 1.0f;
    float repetition_penalty = 1.05f;
    uint32_t max_reference_seconds = 30; // positive; transcript cloning also obeys the codec limit
};

struct SynthesisResult {
    std::vector<float> pcm; // populated by synthesize()
    int sample_rate = 0;
    int generated_frames = 0;
    bool cancelled = false;
    double first_audio_ms = 0;
    double generation_ms = 0;
};

using AudioCallback = std::function<bool(const float *, size_t, int)>;
enum class CoreMLStatus { off, ready, active, fallback };

// One request at a time. Callbacks run on the synthesis thread, and their PCM is valid
// until they return. Returning false or calling cancel() ends the request.
class TTS_CPP_API Engine {
public:
    explicit Engine(const EngineOptions & options);
    ~Engine();
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;

    SynthesisResult synthesize(const std::string & text, const SynthesisOptions & options = {});
    SynthesisResult synthesize_stream(const std::string & text, const AudioCallback & callback,
                                      const SynthesisOptions & options = {});
    // Cancels the request active at the time of the call. Calls while idle have no effect.
    // File loading and decoding run to completion before cancellation takes effect.
    void cancel() noexcept;

    int sample_rate() const noexcept;
    const char * backend_name() const noexcept;
    CoreMLStatus coreml_status() const noexcept;
    bool speaker_used_coreml() const noexcept;
    bool decoder_used_coreml() const noexcept;
    // Optional blocking preload barrier. Until ready, new streams use GGML.
    bool wait_for_coreml_decoder() const;
    bool supports_instructions() const noexcept;
    bool supports_reference_transcript() const noexcept;
    std::vector<std::string> voices() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tts_cpp::qwen3tts
