#pragma once
#include "tts-cpp/coreml_options.h"
#include "tts-cpp/export.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tts_cpp::moss {

struct SpeechOptions {
    std::string model_path;
    std::string codec_path;
    int n_threads = 4;
    bool use_gpu = false;
    std::string backends_dir;
    std::string backend;
    CoremlOptions coreml;
};

enum class SpeechRole { System, User, Assistant };

struct SpeechMessage {
    SpeechRole role = SpeechRole::User;
    std::string text;
    std::vector<float> audio;
    int sample_rate = 0;
};

struct SpeechRequest {
    std::vector<SpeechMessage> messages;
    std::vector<float> voice;
    int voice_sample_rate = 0;
    bool text_reply = false;
    float max_reply_seconds = 0.0f;
    int max_new_tokens = 0;
    bool greedy = false;
    float temperature = 0.7f;
    float top_p = 0.95f;
    int top_k = 20;
    uint32_t seed = 0;
};

struct SpeechResult {
    std::vector<float> pcm;
    int sample_rate = 0;
    std::string text;
    int reply_tokens = 0;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    bool truncated = false;
    bool cancelled = false;
    double encode_ms = 0;
    double prefill_ms = 0;
    double generate_ms = 0;
    double decode_ms = 0;
    std::string tokenizer_backend;
    // Some full 30 s segment was tokenized on ggml only because the
    // tokenizer's Core ML model was not ready yet.
    bool coreml_pending = false;
};

using SpeechProgress = std::function<bool(int generated_tokens, int max_new_tokens)>;

class TTS_CPP_API SpeechEngine {
public:
    explicit SpeechEngine(const SpeechOptions & options);
    ~SpeechEngine();
    SpeechEngine(const SpeechEngine &) = delete;
    SpeechEngine & operator=(const SpeechEngine &) = delete;
    SpeechResult respond(const SpeechRequest & request, const SpeechProgress & progress = {});
    void cancel() noexcept;
    int sample_rate() const noexcept;
    float tokens_per_second() const noexcept;
    const char * backend_name() const noexcept;
    // The tokenizer's Core ML model is ready now; SpeechResult reports what a
    // response actually used.
    bool tokenizer_on_coreml() const noexcept;
    // Core ML status JSON (schema 1) of the speech tokenizer, "{}" without
    // Core ML.
    std::string coreml_status() const;
    // The construction request group's result JSON (coreml.prewarm and
    // coreml.wait = construct).
    std::string coreml_construction_json() const;
    // Requests the tokenizer's Core ML model (scope none requests nothing);
    // with `wait`, waits until the group finishes or cancel() is called.
    std::string coreml_prewarm(CoremlOptions::Prewarm scope, bool wait);
    // Polls with 0, or waits for ready (true), a terminal, idle or deferred
    // state, the timeout (< 0: none) or a later cancel().
    bool coreml_wait(int64_t timeout_ms = -1) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tts_cpp::moss
