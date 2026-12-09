#pragma once
#include "tts-cpp/coreml_options.h"
#include "tts-cpp/export.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tts_cpp::moss {

struct SoundEffectOptions {
    std::string model_path;
    int n_threads = 4;
    bool use_gpu = false;
    std::string backends_dir;
    std::string backend;
    CoremlOptions coreml;
    // The headroom of the fit_params call that assessed this engine (its
    // margin_bytes). With coreml.memory_budget_bytes set on a generated VAE
    // route, the constructor decides memory-degrade from the worst-case
    // request's ggml projection plus this margin against min(free memory,
    // budget), as fit_params does, so it must match the assessment's margin,
    // or the engine can keep Core ML where that fit dropped it.
    uint64_t fit_margin_bytes = 256ull * 1024 * 1024;
};

struct SoundEffectRequest {
    std::string prompt;
    std::string negative_prompt;
    double seconds = 10.0;
    int steps = 0;
    float guidance = 0.0f;
    float shift = 0.0f;
    uint32_t seed = 0;
};

struct SoundEffectResult {
    std::vector<float> pcm;
    int sample_rate = 0;
    bool cancelled = false;
    double text_ms = 0;
    double diffusion_ms = 0;
    double decode_ms = 0;
    std::string dit_backend;
    std::string vae_backend;
    // The VAE decoded on ggml only because its Core ML model was not ready
    // when the request started.
    bool coreml_pending = false;
};

using SoundEffectProgress = std::function<bool(int step, int total)>;

class TTS_CPP_API SoundEffectEngine {
public:
    explicit SoundEffectEngine(const SoundEffectOptions & options);
    ~SoundEffectEngine();
    SoundEffectEngine(const SoundEffectEngine &) = delete;
    SoundEffectEngine & operator=(const SoundEffectEngine &) = delete;
    SoundEffectResult generate(const SoundEffectRequest & request, const SoundEffectProgress & progress = {});
    void cancel() noexcept;
    int sample_rate() const noexcept;
    float max_seconds() const noexcept;
    const char * backend_name() const noexcept;
    bool dit_on_coreml() const noexcept;
    // The VAE's Core ML model is ready now; SoundEffectResult reports the
    // route a request actually used.
    bool vae_on_coreml() const noexcept;
    // Core ML status JSON (schema 1) of the VAE stage, "{}" without Core ML.
    std::string coreml_status() const;
    // The construction request group's result JSON (coreml.prewarm and
    // coreml.wait = construct).
    std::string coreml_construction_json() const;
    // Requests the VAE's Core ML model (scope none requests nothing); with
    // `wait`, waits until the group finishes or cancel() is called.
    std::string coreml_prewarm(CoremlOptions::Prewarm scope, bool wait);
    // Polls with 0, or waits for ready (true), a terminal, idle or deferred
    // state, the timeout (< 0: none) or a later cancel().
    bool coreml_wait(int64_t timeout_ms = -1) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tts_cpp::moss
