#pragma once

// The flow front-end, the HiFT F0 predictor and the HiFT decoder of CosyVoice3
// on the shared Core ML runtime (see cosyvoice_coreml.h). Compiled into the
// tts-cpp library only.

#include "cosyvoice_coreml.h"
#include "tts-cpp/coreml_options.h"

#if defined(QVAC_COREML_NS)
#include "qvac_coreml/options.h"
#endif

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// ---- the front-end, F0 and HiFT stages on the shared Core ML runtime -------

enum class cosyvoice_stage : int { frontend = 0, f0 = 1, hift = 2 };
constexpr int COSYVOICE_STAGE_COUNT = 3;
constexpr const char * COSYVOICE_GGML_LABEL = "ggml";
constexpr const char * COSYVOICE_MIXED_LABEL = "mixed";
// The family of the stages' templates, and the prefix of the environment
// their options resolve with (COSYVOICE_COREML_*).
constexpr const char * COSYVOICE_COREML_FAMILY = "cosyvoice3";
constexpr const char * COSYVOICE_COREML_ENV_PREFIX = "COSYVOICE";

#if defined(QVAC_COREML_NS)
// `options` as the stages resolve them: validated (std::invalid_argument),
// with the legacy COSYVOICE_COREML_COMPUTE_UNITS=disabled and the
// COSYVOICE_COREML_* environment applied.
QVAC_COREML_NS::Resolved cosyvoice_resolve_coreml(const tts_cpp::CoremlOptions & options);
#endif

// The margin a generated stage's memory is charged with when its template
// declares none.
constexpr double COSYVOICE_DEFAULT_TEMPLATE_MARGIN = 1.25;

// "frontend", "f0", "hift": the status stage names.
const char * cosyvoice_stage_name(cosyvoice_stage s);
// The prebuilt sidecar suffix next to the stage's GGUF: "-frontend" (flow),
// "-f0" (HiFT), "" (HiFT).
const char * cosyvoice_stage_suffix(cosyvoice_stage s);

// One stage's route, decided from options, OS, build, template match and the
// presence of a prebuilt sidecar, never from the cache, so it is the same
// before and after the first generation. For the generated route it carries
// the Core ML memory the stage charges, from its template.
struct cosyvoice_stage_route {
    std::string route = "none";  // prebuilt | generate | none
    std::string state;           // when none: unsupported | disabled | absent | no_template
    std::string reason;
    std::string compute_units;   // resolved
    bool validated = false;      // generate: the template's memory is validated for compute_units
    // generate: the parts before the margin, from the template, and its margin.
    uint64_t resident_bytes = 0;      // weights, 2 x I/O, state, workspace
    uint64_t workspace_bytes = 0;     // included in resident_bytes
    uint64_t prepare_peak_bytes = 0;  // generation and compile transient
    uint64_t load_peak_bytes = 0;     // load and warm-up transient for compute_units
    double margin = COSYVOICE_DEFAULT_TEMPLATE_MARGIN;
    // generate: the free memory a cold Neural Engine load waits for (runtime
    // admission; fit does not charge it). 0 when compute_units has no ANE.
    uint64_t ane_compile_reserve_bytes = 0;
};

// The three stages' routes and the Core ML envelope fit charges for the
// generated ones: each generated stage's resident part plus one transient per
// library image (the largest stage's; the runtime runs one Core ML job at a
// time), each with its template's margin.
struct cosyvoice_coreml_plan {
    cosyvoice_stage_route stages[COSYVOICE_STAGE_COUNT];
    bool strict = false;
    bool any_prebuilt = false;
    bool any_generate = false;
    bool validated = false;  // every generated stage is validated
    uint64_t envelope_bytes = 0;
};

// Throws std::invalid_argument for invalid explicit options.
cosyvoice_coreml_plan cosyvoice_plan_coreml(const std::string & flow_gguf, const std::string & hift_gguf,
                                            const tts_cpp::CoremlOptions & options, bool ignore_prebuilt = false);

// Whether the legacy LM and flow-DiT sidecars may be opened under `options`
// (the COSYVOICE_COREML_* environment included): false when Core ML is off.
bool cosyvoice_coreml_enabled(const tts_cpp::CoremlOptions & options);

// The identity of the file at `path` (device, inode, size and modification
// time), or "" when it cannot be read or the build has no Core ML.
std::string cosyvoice_source_identity(const std::string & path);
// The identity of the file open on `fd` (fstat of the descriptor), in the
// same form, or "". The engine loads each stage's GGUF through one descriptor
// (cosyvoice_load_gguf's on_open) and passes this to acquire(), so the
// identity is the file the weights were read from even when the path names
// another file before or after the load.
std::string cosyvoice_source_identity_fd(int fd, const std::string & path);

// Why a stage's Core ML model cannot serve the engine's units ("" when it
// can): every input and output shape is checked, batch included, against the
// interface cosyvoice_coreml_pipeline.cpp feeds at the model's own width.
// `dims` returns a feature's shape ([] when absent). A model that fails this
// is not loaded (a deterministic error), so it never reports ready.
std::string cosyvoice_stage_interface_error(cosyvoice_stage s,
                                            const std::function<std::vector<int64_t>(const char *)> & dims);

// The widest unit a generated sidecar of the stage serves, in the units
// acquire() takes: front-end tokens (512; 1024 mel frames), F0 and HiFT mel
// frames (512 each). A wider unit runs on ggml.
int cosyvoice_generated_capacity(cosyvoice_stage s);

// What one poll of a blocking Core ML wait saw: still waiting, done (every
// stage ready, or the group finished), or a state that ends the wait early.
enum class cosyvoice_wait_poll { waiting, done, stop };
// Polls `poll` every `interval_ms` until it reports done (true) or stop
// (false), `timeout_ms` passes (< 0: no limit; false) or `cancels` differs
// from `since` (false). The cancel counter is read before each poll, so a
// cancel that lands while the waiter sleeps wins over a completion in the
// same interval.
bool cosyvoice_wait_until(const std::function<cosyvoice_wait_poll()> & poll, int64_t timeout_ms,
                          const std::atomic<uint64_t> * cancels, uint64_t since, int interval_ms = 20);

// What one stage unit runs on, acquired once at its start and held for the
// whole unit.
struct cosyvoice_stage_call {
    std::shared_ptr<cosyvoice_coreml> model;  // null: the unit runs on ggml
    bool pending = false;  // on ggml only because the sidecar was not ready yet
};

// The front-end, F0 and HiFT stages of one Engine on the shared Core ML
// runtime: the resolved options, the routes, the slots, the construction
// group and status.
class cosyvoice_coreml_stages {
public:
    // Resolves `options` (with the COSYVOICE_* environment) and plans the
    // three routes. Creates a slot per stage whose route is not none and
    // issues the construction group in pipeline order (front-end, F0, HiFT),
    // waiting for it with wait = construct. `memory_degrade` resolves
    // use = off (fit's memory-degrade). In builds without TTS_CPP_COREML the
    // stages have no slots: every stage is unsupported(build), groups have
    // nothing to prepare, and use = require makes acquire() throw (unless
    // Core ML is disabled). Throws std::invalid_argument for invalid options
    // and std::runtime_error when use = require cannot be met.
    static std::shared_ptr<cosyvoice_coreml_stages> create(const std::string & flow_gguf, const std::string & hift_gguf,
                                                           const tts_cpp::CoremlOptions & options,
                                                           bool ignore_prebuilt, bool memory_degrade);
    ~cosyvoice_coreml_stages();

    // Once per stage unit. `frames` sizes the bounded wait for a warm load
    // (never longer than the unit would take on ggml). `loaded_source` is the
    // identity of the GGUF this call loaded the stage's ggml weights from
    // (cosyvoice_source_identity_fd of the descriptor the load read through;
    // "" when unknown, which runs the unit on ggml): a generated sidecar serves the unit only
    // when it was generated from that same file, so a checkpoint replaced at
    // the same path after the engine was made runs on ggml (not pending).
    // Throws std::runtime_error when use = require and the stage cannot serve
    // the unit (failed, retired, timed out, generated from another file, or
    // a generated sidecar narrower than the unit: that one is known before
    // acquiring, so the call runs on ggml at once, not pending).
    cosyvoice_stage_call acquire(cosyvoice_stage s, int frames, const std::atomic<bool> * cancel,
                                 const std::string & loaded_source);
    bool strict() const;
    // The compute units the synchronous LM and flow-DiT sidecars load on,
    // from the options resolved once at construction; nullopt when Core ML
    // is off for this Engine (or not built).
    std::optional<std::string> legacy_units() const;
    const cosyvoice_coreml_plan & plan() const;
    // Whether the stage has a slot (route != none).
    bool active(cosyvoice_stage s) const;
    // Status JSON (schema 1: engine, cache_dir, generation, stages).
    std::string status_json() const;
    // The construction group's result JSON.
    std::string construction_json() const;
    // Issues another group over every stage with a slot (scope none: an empty
    // group) and, with `wait`, blocks until it finishes or `cancels` differs
    // from `since`. Returns its result JSON; a cancelled wait reports
    // success false, even when the last stage became ready meanwhile.
    std::string prewarm_json(tts_cpp::CoremlOptions::Prewarm scope, bool wait,
                             const std::atomic<uint64_t> * cancels, uint64_t since);
    // Blocks until every stage with a slot is ready or one is terminal,
    // `timeout_ms` passes (< 0: no limit) or `cancels` differs from `since`.
    // True when all are ready; false at once while one is idle (not requested
    // yet) or deferred(memory).
    bool wait(int64_t timeout_ms, const std::atomic<uint64_t> * cancels, uint64_t since) const;

    struct impl;

private:
    explicit cosyvoice_coreml_stages(std::unique_ptr<impl> p);
    std::unique_ptr<impl> p_;
};

// Label merge across stages or calls: equal labels stay, anything else is
// "mixed" (an empty accumulator takes the next label).
std::string cosyvoice_merge_label(const std::string & acc, const std::string & next);
