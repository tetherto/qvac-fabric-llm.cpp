#pragma once

#include "moss/coreml_sidecar.h"
#include "tts-cpp/coreml_options.h"
#include "tts-cpp/fit.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tts_cpp::moss::detail {

enum class GeneratedStage { speech_tokenizer, sfx_vae };

// The generated SoundEffect VAE decodes this many latent frames per
// prediction.
inline constexpr int GENERATED_VAE_WINDOW = 320;

// One Core ML model acquired for a whole unit of work (a full tokenizer
// segment, a SoundEffect request). It stays usable for that unit even if the
// stage changes state meanwhile.
class StageModel {
public:
    virtual ~StageModel() = default;
    // Latent frames per prediction (VAE) or mel frames (tokenizer).
    virtual int window() const = 0;
    virtual bool predict(const std::vector<float> & input,
                         std::vector<float> & output) = 0;
    virtual const char * label() const = 0;
    // A failed prediction retires the model, process-wide; the unit is redone
    // on ggml and later units stay there.
    virtual void retire() = 0;
};

// The estimated ggml time of one unit, the deadline a bounded Core ML wait
// never outlasts. Each is about a third of the M2's Metal time, so the wait
// stays below what faster GPUs take: the SoundEffect VAE decodes about 11 ms
// per kept latent frame and the speech tokenizer about 800 ms per full
// segment there.
std::chrono::milliseconds sfx_vae_acquire_budget(int kept_frames);
std::chrono::milliseconds tokenizer_acquire_budget();

struct StageCall {
    std::shared_ptr<StageModel> model;  // null: the unit runs on ggml
    bool pending = false;  // ggml only because the stage was not ready yet
};

// The Core ML route of one MOSS stage: an adjacent prebuilt bundle or a
// sidecar generated from the GGUF, loaded in the background through the
// shared runtime, with ggml until it is ready.
class CoremlStage {
public:
    virtual ~CoremlStage() = default;
    // Acquire once, at the start of a unit, and keep the result for the
    // whole unit. Never throws: under a strict policy the caller fails the
    // unit when no model came back, unless `cancel` is set (which also ends
    // a blocking wait). `ggml_estimate` is the unit's estimated ggml time
    // (sfx_vae_acquire_budget, tokenizer_acquire_budget): under the default
    // policy a warm-hinted load in progress is waited on only while it ends
    // within it, and a cold or unhinted load never is; wait = call and
    // use = require block through the slot policy.
    virtual StageCall acquire(const std::atomic<bool> * cancel,
                              std::chrono::milliseconds ggml_estimate =
                                  std::chrono::milliseconds(0)) = 0;
    // The effective policy is use=require (the kill switch and
    // memory-degrade both turn it off).
    virtual bool strict() const = 0;
    // The stage has a Core ML route that can serve a unit (a slot exists).
    virtual bool routed() const = 0;
    virtual bool ready() const = 0;
    // The slot's state label ("idle" before any request), or the route's
    // label without a slot.
    virtual std::string state() const = 0;
    // Status JSON (schema 1, one stage), "{}" without Core ML support.
    virtual std::string status() const = 0;
    // The construction request group's result JSON.
    virtual std::string construction_json() const = 0;
    // Issues a prewarm group; with `wait`, waits for it or for a cancel
    // counted after the call started.
    virtual std::string prewarm(CoremlOptions::Prewarm scope, bool wait,
                                const std::atomic<uint64_t> & cancels) = 0;
    // Waits for ready (true), a terminal, idle or deferred state, the timeout
    // (< 0: none; 0 only polls) or a cancel counted after the call started.
    virtual bool wait(int64_t timeout_ms,
                      const std::atomic<uint64_t> * cancels) const = 0;
};

// The GGUF's file identity, sampled before the engine's first read of it.
// make_coreml_stage samples it again (after the engine's last read), and a
// generated route refuses a file that changed in between.
class GgufSample {
public:
    explicit GgufSample(const std::string & gguf);
    struct Impl;
    std::shared_ptr<const Impl> impl;
};

// The stage geometry its loader checks:
//   speech tokenizer: {n_mels, mel_frames, tokens, n_embd}, one full segment
//   SoundEffect VAE:  {latent_dim, hop, latent_frames}; a prebuilt bundle may
//                     declare any window up to latent_frames, a generated one
//                     GENERATED_VAE_WINDOW.
//
// `ggml_bytes` is the ggml projection the memory budget
// (CoremlOptions::memory_budget_bytes) is assessed against, and `free_bytes`
// the device's free memory when the engine reads it (the SoundEffect engine
// does, as its fit does; the speech engine has no fit and assesses the budget
// alone). With a budget and a priced route (generated, or an adjacent copy of
// the validated generated VAE), Core ML stays on only while the projection
// plus the template's envelope fits the capacity,
// budget_capacity(budget, free_bytes) (budget_keeps_coreml); otherwise the
// stage resolves use=off ("memory"). Without a projection a budget leaves a
// priced route off as well ("unprojected_budget").
std::shared_ptr<CoremlStage>
make_coreml_stage(GeneratedStage stage, const std::string & gguf,
                  const GgufSample & before, const CoremlOptions & options,
                  const std::vector<int64_t> & geometry,
                  std::optional<uint64_t> ggml_bytes,
                  std::optional<uint64_t> free_bytes = std::nullopt);

// The one memory-degrade rule the stages and the SoundEffect fit share:
// Core ML stays on only while the ggml projection plus the envelope fits the
// capacity.
bool budget_keeps_coreml(uint64_t ggml_bytes, uint64_t envelope_bytes,
                         uint64_t capacity_bytes);

// The capacity a budget is assessed against: min(free memory, budget), or
// the budget alone without a free-memory reading.
uint64_t budget_capacity(uint64_t budget_bytes,
                         std::optional<uint64_t> free_bytes);

// True when a memory budget is set and the planned route generates, so the
// caller must supply a ggml projection.
bool stage_needs_budget(GeneratedStage stage, const std::string & gguf,
                        const CoremlOptions & options);

// True when the planned route is an adjacent prebuilt bundle whose memory
// fit does not price: any bundle but a copy of the validated generated VAE
// (fp16 weights of the template's size, the generated window, validated
// units), which the template's measured charges price like the generated
// route.
bool stage_plans_prebuilt(GeneratedStage stage, const std::string & gguf,
                          const CoremlOptions & options);

// The route of one stage and the template charges behind its Core ML
// envelope, before any slot exists. Reads the options, the build, the OS, the
// template match and an adjacent bundle's presence; never the cache, so it is
// the same before and after a generation. Charges are 0 unless the route is
// priced ("generate", or a "prebuilt" VAE that is a copy of the validated
// generated model); `envelope_bytes` includes the template margin.
struct GeneratedRoute {
    std::string template_id;
    std::string route;          // prebuilt | generate | none
    std::string state;          // the status label of a `none` route
    std::string compute_units;  // resolved units
    bool validated = false;     // the template's memory is validated for the units
    uint64_t envelope_bytes = 0;
    uint64_t resident_bytes = 0;
    uint64_t workspace_bytes = 0;
    uint64_t prepare_peak_bytes = 0;
    uint64_t load_peak_bytes = 0;
    uint64_t ane_compile_reserve_bytes = 0;
};

GeneratedRoute plan_generated_route(GeneratedStage stage,
                                    const std::string & gguf,
                                    const CoremlOptions & options);

// The SoundEffect VAE's Core ML fit. `request_bytes` is the ggml projection
// of the assessed request with the caller's margin, `free_bytes` the device's
// free memory, and `worst_case_bytes` the request-independent projection with
// the same margin, which the engine decides memory-degrade from at
// construction (SoundEffectOptions::fit_margin_bytes). A priced route is the
// generated one or an adjacent copy of the validated generated model
// (stage_plans_prebuilt). Without a budget, or on a route that is not priced,
// every verdict compares against the free memory, as without Core ML. With a
// budget on a priced route, every
// verdict compares against min(free memory, budget), and memory-degrade is
// decided exactly as the engine decides it: when worst_case_bytes plus the
// envelope exceeds that capacity, the engine resolves use = off, so fit
// reports disabled_reason "memory" and the ggml-only verdict. Because the
// worst case bounds every request, Core ML that stays on always fits the
// request, and Core ML never turns a working ggml verdict into a refusal.
// No cache or live slot state is read.
FitCoreml sfx_vae_coreml_fit(const std::string & gguf,
                             const CoremlOptions & options,
                             uint64_t request_bytes, uint64_t free_bytes,
                             uint64_t worst_case_bytes);

// Test seam: when set, make_coreml_stage returns this factory's stage.
using CoremlStageFactory = std::shared_ptr<CoremlStage> (*)(
    GeneratedStage stage, const CoremlOptions & options);
void set_coreml_stage_factory_for_test(CoremlStageFactory factory);

} // namespace tts_cpp::moss::detail
