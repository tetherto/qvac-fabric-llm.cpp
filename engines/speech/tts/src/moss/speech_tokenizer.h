#pragma once

#include "moss/backend_request.h"
#include "moss/coreml_generation.h"
#include "moss/coreml_sidecar.h"
#include "tts-cpp/coreml_options.h"

#include <atomic>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tts_cpp::moss::detail {

struct SpeechVqConfig {
    int sample_rate = 0;
    int n_fft = 0;
    int hop_length = 0;
    int n_mels = 0;
    int chunk_samples = 0;
    int n_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_heads = 0;
    int n_ctx = 0;
    int pooling_kernel = 0;
    int codebook_size = 0;
    int samples_per_token() const;
};

size_t speech_segment_tokens(const SpeechVqConfig & config, size_t samples);
size_t speech_padded_samples(const SpeechVqConfig & config, size_t samples);
void normalize_whisper_log_mel(std::vector<float> & mel);

struct SpeechSegmentCapacity {
    int mel_frames = 0;
    int tokens = 0;
};

SpeechSegmentCapacity speech_segment_capacity(const SpeechVqConfig & config);

class SpeechTokenizerSidecar {
public:
    virtual ~SpeechTokenizerSidecar() = default;
    virtual bool pooled_states(const std::vector<float> & mel, std::vector<float> & states) = 0;
    virtual const char * label() const = 0;
};

std::unique_ptr<SpeechTokenizerSidecar> open_speech_tokenizer_sidecar(const std::string & codec_path,
                                                                      const SpeechVqConfig & config,
                                                                      const CoremlPolicy & policy);

// The compute headroom SpeechEngine keeps for a turn beside its weights
// (KV cache and the prefill and step graphs).
inline constexpr uint64_t SPEECH_COREML_TURN_HEADROOM_BYTES = 2048ull * 1024 * 1024;

// The speech engine's ggml projection for a Core ML memory budget: its GGUF
// weights plus the turn headroom. SpeechEngine has no fit estimator, so a
// budget (CoremlOptions::memory_budget_bytes) is assessed against this.
uint64_t speech_ggml_projection(const std::vector<std::string> & gguf_paths);

// Thrown by SpeechTokenizer::encode() and encode_segment() when the engine's
// cancel flag is set: a cancelled tokenization yields no codes at all, so a
// caller can never mistake its partial codes for a complete result.
class TokenizationCancelled : public std::runtime_error {
public:
    TokenizationCancelled() : std::runtime_error("moss speech tokenizer: cancelled") {}
};

class SpeechTokenizer {
public:
    SpeechTokenizer(const std::string & codec_path, const BackendRequest & backend, int n_threads,
                    AttentionLayout attention = AttentionLayout::Automatic,
                    const CoremlOptions & coreml = {},
                    std::optional<uint64_t> coreml_ggml_bytes = std::nullopt);
    ~SpeechTokenizer();
    SpeechTokenizer(const SpeechTokenizer &) = delete;
    SpeechTokenizer & operator=(const SpeechTokenizer &) = delete;

    const SpeechVqConfig & config() const;
    const char * backend_name() const;
    bool fused_attention() const;
    std::vector<float> log_mel(const float * samples, size_t count) const;
    std::vector<int32_t> encode_segment(const float * samples, size_t count);
    std::vector<int32_t> encode(const std::vector<float> & pcm_16k, const std::function<bool()> & stop = {});

    // Replaces the Core ML stage with a sidecar that is ready until a failed
    // prediction retires it (tests and tools), or with any stage.
    void attach_sidecar(std::unique_ptr<SpeechTokenizerSidecar> sidecar, bool strict);
    void attach_stage(std::shared_ptr<CoremlStage> stage);
    bool on_coreml() const;
    CoremlStage & coreml() const;
    // The engine's cancel flag: it ends a full segment's Core ML wait, and
    // encode() and encode_segment() then throw TokenizationCancelled.
    void set_cancel(const std::atomic<bool> * cancel);
    void begin_run();
    std::string run_backend() const;
    // Since begin_run(), some full segment ran on ggml only because the
    // Core ML stage was not ready yet.
    bool run_pending() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tts_cpp::moss::detail
