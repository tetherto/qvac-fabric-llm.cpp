#pragma once

#include "tts-cpp/coreml_options.h"
#include "tts-cpp/fit.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>

struct audio8_coreml_codec_context;

#ifdef QVAC_COREML_NS
#include "qvac_coreml/slot.h"
#endif

namespace tts_cpp::audio8::detail {

struct codec_model;
struct codec_source;

#ifdef QVAC_COREML_NS
struct codec_source {
    QVAC_COREML_NS::SourceStat stat;
};
#endif

// A single acquired model, held by the caller and its stream worker until
// the call finishes. The worker uses the handle to predict and retire a
// failed model. The caller owns acquisition and replay.
class codec_coreml_model {
  public:
    virtual ~codec_coreml_model() = default;
    virtual int window() const = 0;
    virtual const char * label() const = 0;
    virtual bool synthesize(const float * post, float * pcm) const = 0;
    virtual void retire(const char * reason) const = 0;
};

struct codec_coreml_call {
    std::shared_ptr<const codec_coreml_model> model;
    bool pending = false;
    bool strict = false;
};

enum class codec_budget { unprojected, projected, degrade };

class codec_coreml {
  public:
    static std::shared_ptr<codec_coreml> create(const codec_model & codec,
                                                const std::string & path,
                                                const codec_source & source,
                                                const CoremlOptions & options,
                                                codec_budget budget,
                                                bool ignore_prebuilt = false);
    // A build without Core ML: no route, the policy kept for strict calls
    // and status.
    static std::shared_ptr<codec_coreml> unbuilt(const CoremlOptions & options);
    ~codec_coreml();

    // `frames` sizes the bounded wait: a warm-hinted load is waited on only
    // while it ends before the call's estimated ggml synthesis time would.
    codec_coreml_call acquire(int frames, const std::atomic<bool> * cancel) const;
    std::string status() const;
    std::string construction_json() const;
    std::string prewarm(CoremlOptions::Prewarm scope, bool wait,
                        const std::atomic<uint64_t> & cancels) const;
    bool wait(int64_t timeout_ms,
              const std::atomic<uint64_t> * cancels = nullptr) const;
    // The codec slot's state name ("generating", "loading", "ready", ...)
    // without building the status JSON; "none" with no slot.
    const char * slot_state() const;

  private:
    struct Impl;
    explicit codec_coreml(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// The bounded-wait deadline of one acquisition, from the ggml synthesis time
// of `frames` (never below a small floor).
int64_t codec_acquire_budget_ms(int frames);

void validate_codec_coreml_options(const CoremlOptions & options);
uint64_t codec_fit_capacity(const CoremlOptions & options, uint64_t free_bytes);

#ifdef TTS_CPP_USE_COREML
bool codec_needs_budget_projection(const std::string & path,
                                   const CoremlOptions & options,
                                   bool ignore_prebuilt = false);
uint64_t prebuilt_codec_ane_reserve(const std::string & path);
#endif

// True when the route plans the adjacent prebuilt sidecar, whose resident
// memory fit does not price. Always false without Core ML. `ignore_prebuilt`
// (a development override) plans as if no sidecar sat next to the GGUF.
bool codec_plans_prebuilt(const std::string & path, const CoremlOptions & options,
                          bool ignore_prebuilt = false);

#if defined(TTS_CPP_USE_COREML) && defined(QVAC_COREML_NS)
// The codec LoadFn with its Core ML entry points injectable, so tests can
// observe the cache lease while a rejected model is destroyed.
struct codec_load_ops {
    audio8_coreml_codec_context * (*init)(const char * path,
                                          int64_t latent_dim,
                                          int64_t frame_size,
                                          const char * compute_units);
    int64_t (*window)(const audio8_coreml_codec_context * model);
    void (*free)(audio8_coreml_codec_context * model);
};
QVAC_COREML_NS::LoadResult
load_codec_sidecar_with(const QVAC_COREML_NS::LoadRequest & req,
                        const codec_load_ops & ops);

// codec_coreml::wait over an injectable slot state. Returns false once the
// cancel epoch moves, even when the slot became ready in the same interval.
bool wait_codec_ready(const std::function<QVAC_COREML_NS::SlotState()> & state,
                      int64_t timeout_ms,
                      const std::atomic<uint64_t> * cancels);
#endif

// Fit plans only from a template match and adjacent sidecar presence. No
// model load, generation, cache or hint lookup takes place here.
FitCoreml fit_codec_coreml(const std::string & path,
                           const CoremlOptions & options, uint64_t ggml_bytes,
                           uint64_t free_bytes, int frames,
                           const codec_model & model,
                           bool ignore_prebuilt = false);

} // namespace tts_cpp::audio8::detail
