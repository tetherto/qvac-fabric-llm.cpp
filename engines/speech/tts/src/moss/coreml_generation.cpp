#include "moss/coreml_generation.h"

#include "fit_util.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <utility>

#ifndef TTS_CPP_USE_COREML
#include "json.hpp"

#include <cstdlib>
#endif

#ifdef TTS_CPP_USE_COREML
#include "coreml_sidecar_path.h"

#include "qvac_coreml/generation.h"
#include "qvac_coreml/manager.h"
#include "qvac_coreml/status.h"

#include <sys/stat.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <regex>
#include <thread>
#endif

namespace tts_cpp::moss::detail {
namespace {

std::atomic<CoremlStageFactory> stage_factory{nullptr};

const char * stage_name(GeneratedStage stage) {
    return stage == GeneratedStage::speech_tokenizer ? "speech-tokenizer"
                                                     : "sfx-vae";
}

void validate_options(const CoremlOptions & options) {
    if (options.compute_units) {
        const std::string & units = *options.compute_units;
        if (units != "all" && units != "cpu_and_ane" &&
            units != "cpu_and_gpu" && units != "cpu_only") {
            throw std::invalid_argument(
                "moss: invalid Core ML compute_units: " + units);
        }
    }
}

#ifdef TTS_CPP_USE_COREML
namespace cm = QVAC_COREML_NS;

constexpr const char * ENGINE = "moss";
constexpr int TOKENIZER_GEOMETRY = 4;
constexpr int VAE_GEOMETRY = 3;
constexpr int RANK = 3;
constexpr double PREBUILT_ANE_RESERVE_FACTOR = 1.6;
constexpr uint64_t PREBUILT_UNKNOWN_WEIGHT_RESERVE = 512ULL << 20;
constexpr auto WAIT_POLL = std::chrono::milliseconds(20);
// The warm load (load and warm-up prediction) a bounded wait expects before
// this host has observed one, about the M2's hinted loads: the first process
// after a priming run has only the cold load's hint.
constexpr int64_t TOKENIZER_EXPECTED_WARM_LOAD_MS = 1500;
constexpr int64_t VAE_EXPECTED_WARM_LOAD_MS = 1200;

std::string prebuilt_path(GeneratedStage stage, const std::string & gguf) {
    return stage == GeneratedStage::speech_tokenizer
               ? speech_tokenizer_sidecar_path(gguf)
               : sfx_vae_sidecar_path(gguf);
}

const char * template_id(GeneratedStage stage) {
    return stage == GeneratedStage::speech_tokenizer
               ? "moss-speech-tokenizer-30s"
               : "moss-sfx-vae-w320";
}

cm::Resolved resolve(const CoremlOptions & options) {
    validate_options(options);
    cm::Options runtime;
    runtime.use = static_cast<cm::Use>(options.use);
    runtime.generate = static_cast<cm::Generate>(options.generate);
    runtime.prewarm = static_cast<cm::Prewarm>(options.prewarm);
    runtime.wait = static_cast<cm::Wait>(options.wait);
    runtime.compute_units = options.compute_units;
    runtime.cache_dir = options.cache_dir;
    runtime.strict_wait_ms = options.strict_wait_ms;
    runtime.memory_budget_bytes = options.memory_budget_bytes;
    return cm::resolve_coreml(runtime, "MOSS");
}

struct StagePlan {
    cm::Plan plan;
    std::optional<cm::generation::Candidate> candidate;
    cm::ComputeUnits units = cm::ComputeUnits::cpu_and_gpu;
    std::string prebuilt;
    // The prebuilt route is an adjacent copy of the validated generated
    // model, so the template's measured charges price it.
    bool prebuilt_priced = false;

    // A route whose Core ML memory the template's envelope charges.
    bool priced() const {
        return plan.route == cm::Route::generate ||
               (plan.route == cm::Route::prebuilt && prebuilt_priced);
    }
    uint64_t envelope() const {
        return priced() ? cm::generation::envelope_bytes(candidate->memory, units)
                        : 0;
    }
};

// The latents window a compiled VAE bundle declares in its main function
// (model.mil), or 0 when it cannot be read.
int64_t bundle_vae_window(const std::string & bundle) {
    std::ifstream mil(bundle + "/model.mil");
    static const std::regex latents(R"(tensor<[a-z0-9]+, \[([0-9]+), ([0-9]+), ([0-9]+)\]> latents\b)");
    std::string line;
    while (std::getline(mil, line)) {
        if (line.find("func main") == std::string::npos) continue;
        std::smatch m;
        if (!std::regex_search(line, m, latents)) return 0;
        return std::stoll(m[3].str());
    }
    return 0;
}

uint64_t bundle_weight_bytes(const std::string & bundle) {
    struct stat weights{};
    if (stat((bundle + "/weights/weight.bin").c_str(), &weights) != 0 ||
        !S_ISREG(weights.st_mode) || weights.st_size <= 0) {
        return 0;
    }
    return (uint64_t) weights.st_size;
}

// Validation measured the adjacent VAE route with a copy of the generated
// model (fp16 weights, the generated window), within the template's charges
// for the validated units. A bundle of that geometry is priced by them; any
// other (palettized weights, another window, unvalidated units) is not.
void price_adjacent_vae(StagePlan & out, const std::string & gguf,
                        const cm::Resolved & options) {
    if (!cm::generation::built()) return;
    auto candidates =
        cm::generation::probe({template_id(GeneratedStage::sfx_vae)}, gguf, options);
    if (candidates.empty()) return;
    auto & candidate = candidates.front();
    const auto & validated = candidate.memory.validated_units;
    if (!candidate.available || !candidate.matched ||
        std::find(validated.begin(), validated.end(), out.units) == validated.end() ||
        bundle_weight_bytes(out.prebuilt) != candidate.memory.weight_bin_size ||
        bundle_vae_window(out.prebuilt) != GENERATED_VAE_WINDOW) {
        return;
    }
    out.candidate = std::move(candidate);
    out.prebuilt_priced = true;
}

StagePlan plan_stage(GeneratedStage stage, const std::string & gguf,
                     const cm::Resolved & options, bool source_changed = false) {
    StagePlan out;
    out.prebuilt = prebuilt_path(stage, gguf);
    cm::PlanInput in;
    const auto manager = cm::Manager::instance();
    in.coreml_built = true;
    in.generation_built = cm::generation::built();
    in.prebuilt_present =
        ::tts_cpp::detail::coreml_sidecar_exists(out.prebuilt);
    in.platform = manager->platform();
    in.os = manager->os_version();
    // Probe whatever the generate and cache settings, so plan() names the
    // setting that keeps generation off.
    if (in.generation_built && !in.prebuilt_present && options.enabled()) {
        auto candidates =
            cm::generation::probe({template_id(stage)}, gguf, options);
        if (!candidates.empty()) out.candidate = std::move(candidates.front());
    }
    const auto & candidate = out.candidate;
    in.template_available = candidate && candidate->available;
    // A changed source fails in prepare even if its new header would not
    // match; the policy gates still apply.
    in.template_matched =
        in.template_available && (candidate->matched || source_changed);
    if (in.template_available)
        in.validated_units = candidate->memory.validated_units;
    out.units = options.units_or(cm::ComputeUnits::cpu_and_gpu);
    in.units = out.units;
    out.plan = cm::plan(in, options);
    if (out.plan.none_state == cm::SlotState::no_template && candidate &&
        !candidate->reason.empty()) {
        out.plan.reason += ": " + candidate->reason;
    }
    if (stage == GeneratedStage::sfx_vae && out.plan.route == cm::Route::prebuilt)
        price_adjacent_vae(out, gguf, options);
    return out;
}

struct Model {
    std::unique_ptr<CoremlModel> coreml;
    CoremlTensor input;
    CoremlTensor output;
    int window = 0;

    bool predict(const std::vector<float> & data, std::vector<float> & result) {
        if (data.size() != (size_t) tensor_elements(input)) return false;
        result.assign((size_t) tensor_elements(output), 0.0f);
        return coreml->predict({input}, {data.data()}, {output},
                               {result.data()});
    }
};

// The tensors one stage's bundle must declare, or an empty message.
std::string bind_tensors(Model & model, const cm::LoadRequest & request) {
    const auto & g = request.geometry;
    if (request.stage == stage_name(GeneratedStage::speech_tokenizer)) {
        if (g.size() != TOKENIZER_GEOMETRY) return "invalid tokenizer geometry";
        model.input = {"mel", {1, g[0], g[1]}};
        model.output = {"states", {1, g[2], g[3]}};
        model.window = (int) g[1];
    } else {
        if (g.size() != VAE_GEOMETRY) return "invalid VAE geometry";
        const std::vector<int64_t> latents = model.coreml->dims("latents");
        if (latents.size() != RANK || latents[0] != 1 || latents[1] != g[0] ||
            latents[2] < 1 || latents[2] > g[2]) {
            return "the VAE bundle declares unexpected latents";
        }
        if (request.tmpl != nullptr && latents[2] != GENERATED_VAE_WINDOW)
            return "unexpected generated VAE window";
        model.window = (int) latents[2];
        model.input = {"latents", latents};
        model.output = {"pcm", {1, 1, latents[2] * g[1]}};
    }
    if (model.coreml->stateful() || !model.coreml->declares(model.input) ||
        !model.coreml->declares(model.output)) {
        return "the bundle has unexpected features";
    }
    return {};
}

cm::LoadResult load_model(const cm::LoadRequest & request) {
    cm::LoadResult result;
    if (!cm::generation::begin_load(request, result)) return result;
    auto model = std::make_shared<Model>();
    try {
        model->coreml =
            CoremlModel::open(request.artifact_path,
                              {false, false, cm::to_string(request.units)});
        if (!model->coreml) {
            result.error = cm::Error::transient(
                "moss: could not load Core ML model " + request.artifact_path);
        } else {
            const std::string problem = bind_tensors(*model, request);
            if (problem.empty()) {
                result.model = model;
            } else {
                result.error = cm::Error::deterministic("moss: " + problem);
            }
        }
    } catch (...) {
        model.reset();
        cm::generation::end_load(request, result);
        throw;
    }
    // The model is released before end_load closes the cache lease.
    if (!result.model) model.reset();
    cm::generation::end_load(request, result);
    return result;
}

cm::Error warm_model(void * loaded, const cm::LoadRequest &) {
    auto & model = *static_cast<Model *>(loaded);
    if (!model.coreml->warm()) {
        return cm::Error::transient(
            "moss: Core ML warm-up prediction failed");
    }
    return {};
}

uint64_t prebuilt_ane_reserve(const std::string & path) {
    struct stat weights{};
    if (stat((path + "/weights/weight.bin").c_str(), &weights) != 0 ||
        !S_ISREG(weights.st_mode) || weights.st_size <= 0) {
        // Keep cold ANE admission in effect without a usable weight size.
        return PREBUILT_UNKNOWN_WEIGHT_RESERVE;
    }
    return fitutil::sat_u64_from_double(PREBUILT_ANE_RESERVE_FACTOR *
                                        weights.st_size);
}

class HeldModel final : public StageModel {
public:
    explicit HeldModel(cm::Handle handle) : handle_(std::move(handle)) {}
    int window() const override { return handle_->as<Model>()->window; }
    bool predict(const std::vector<float> & input,
                 std::vector<float> & output) override {
        auto lock = handle_->lock_for_prediction();
        return handle_->as<Model>()->predict(input, output);
    }
    const char * label() const override { return handle_->label(); }
    void retire() override {
        handle_->retire("moss: Core ML prediction failed");
    }

private:
    cm::Handle handle_;
};

class RuntimeStage final : public CoremlStage {
public:
    cm::Resolved options;
    std::shared_ptr<cm::Manager> manager;
    std::shared_ptr<cm::Slot> slot;
    cm::SlotStatus unavailable;
    std::shared_ptr<cm::Group> construction;

    std::shared_ptr<cm::Group> group(cm::GroupKind kind, cm::Prewarm scope,
                                     bool waited) const {
        std::vector<cm::GroupRequest> requests;
        std::vector<cm::SlotStatus> skipped;
        if (scope != cm::Prewarm::none) {
            if (slot) {
                requests.push_back({slot, kind == cm::GroupKind::construction
                                              ? cm::Priority::minimal
                                              : cm::Priority::prewarm});
            } else {
                skipped.push_back(unavailable);
            }
        }
        return manager->issue_group(kind, requests, waited, std::move(skipped));
    }

    StageCall acquire(const std::atomic<bool> * cancel,
                      std::chrono::milliseconds ggml_estimate) override {
        StageCall call;
        if (!slot || (cancel && cancel->load())) return call;
        try {
            auto got = slot->acquire(cm::Demand::now,
                                     cm::Clock::now() + ggml_estimate, cancel);
            call.pending = got.pending;
            if (got.model)
                call.model = std::make_shared<HeldModel>(std::move(got.model));
        } catch (const cm::CoremlError &) {
            // Strict: the caller fails the unit with its stage's message.
        }
        return call;
    }

    bool strict() const override { return options.strict(); }
    bool routed() const override { return slot != nullptr; }
    bool ready() const override {
        return slot && slot->state() == cm::SlotState::ready;
    }

    std::string state() const override {
        if (slot) return cm::to_string(slot->state());
        return cm::state_label(unavailable.state, unavailable.reason);
    }

    std::string status() const override {
        cm::GenerationStatus generation;
        generation.supported =
            cm::generation::built() &&
            manager->platform() == cm::Platform::macos &&
            cm::os_at_least(manager->os_version(), 15, 0);
        if (!generation.supported) {
            generation.reason = cm::generation::built() ? "os" : "build";
        } else if (unavailable.reason == cm::kUnvalidatedUnits) {
            generation.reason = unavailable.reason;
        }
        if (slot) {
            return cm::to_json(manager->status(ENGINE, options.cache_dir,
                                               {slot}, generation));
        }
        cm::EngineStatus status;
        status.engine = ENGINE;
        status.cache_dir = options.cache_dir;
        status.generation = generation;
        status.stages.push_back(unavailable);
        return cm::to_json(status);
    }

    std::string construction_json() const override {
        return cm::to_json(construction->result());
    }

    std::string prewarm(CoremlOptions::Prewarm scope, bool wait,
                        const std::atomic<uint64_t> & cancels) override {
        const auto since = cancels.load(std::memory_order_relaxed);
        const auto issued = group(cm::GroupKind::prewarm,
                                  static_cast<cm::Prewarm>(scope), wait);
        if (!wait) return cm::to_json(issued->result());
        return cm::to_json(issued->wait(std::nullopt, cancels, since));
    }

    bool wait(int64_t timeout_ms,
              const std::atomic<uint64_t> * cancels) const override {
        if (!slot) return false;
        const auto start = cm::Clock::now();
        const auto since =
            cancels ? cancels->load(std::memory_order_relaxed) : 0;
        for (;;) {
            const auto st = slot->state();
            if (st == cm::SlotState::ready) return true;
            if (cm::is_terminal(st) || st == cm::SlotState::idle ||
                st == cm::SlotState::deferred_memory)
                return false;
            if (cancels && cancels->load(std::memory_order_relaxed) != since)
                return false;
            if (timeout_ms >= 0 &&
                cm::Clock::now() - start >= std::chrono::milliseconds(timeout_ms))
                return false;
            std::this_thread::sleep_for(WAIT_POLL);
        }
    }
};
#else
// Without Core ML every unit runs on ggml; a strict policy (the
// environment's or use=require, unless disabled) still refuses it. Status and
// request groups keep the shared schema: the stage is route none,
// unsupported(build), skipped by any group whose scope covers it.
class GgmlStage final : public CoremlStage {
public:
    bool strict_ = false;
    std::string stage;
    std::string units;
    std::string cache_dir;
    CoremlOptions::Prewarm construction_scope = CoremlOptions::Prewarm::predicted;

    StageCall acquire(const std::atomic<bool> *,
                      std::chrono::milliseconds) override {
        return {};
    }
    bool strict() const override { return strict_; }
    bool routed() const override { return false; }
    bool ready() const override { return false; }
    std::string state() const override { return "unsupported(build)"; }
    std::string status() const override {
        nlohmann::json j;
        j["schema"] = 1;
        j["engine"] = "moss";
        j["cache_dir"] = cache_dir;
        j["generation"] = {{"supported", false}, {"reason", "build"}};
        j["stages"] = nlohmann::json::array({stage_json()});
        return j.dump();
    }
    std::string construction_json() const override {
        return group("construction", construction_scope);
    }
    std::string prewarm(CoremlOptions::Prewarm scope, bool,
                        const std::atomic<uint64_t> &) override {
        return group("prewarm", scope);
    }
    bool wait(int64_t, const std::atomic<uint64_t> *) const override {
        return false;
    }

private:
    nlohmann::json stage_json() const {
        nlohmann::json j;
        j["stage"] = stage;
        j["function"] = "main";
        j["state"] = "unsupported(build)";
        j["route"] = "none";
        j["compute_units"] = units;
        j["label"] = "ggml";
        j["artifact_key"] = nullptr;
        j["path"] = nullptr;
        j["hint"] = nullptr;
        j["timings_ms"] = {{"queued", 0}, {"digest", 0}, {"write", 0},
                           {"compile", 0}, {"load", 0},   {"warm", 0}};
        j["bytes_on_disk"] = 0;
        j["error"] = nullptr;
        j["error_class"] = nullptr;
        return j;
    }

    std::string group(const char * kind, CoremlOptions::Prewarm scope) const {
        nlohmann::json j;
        j["group"] = kind;
        j["success"] = true;
        j["nothing_to_prepare"] = true;
        j["slots"] = nlohmann::json::array();
        j["skipped_route_none"] = nlohmann::json::array();
        if (scope != CoremlOptions::Prewarm::none &&
            scope != CoremlOptions::Prewarm::unset)
            j["skipped_route_none"].push_back(stage_json());
        return j.dump();
    }
};
#endif

} // namespace

struct GgufSample::Impl {
#ifdef TTS_CPP_USE_COREML
    cm::SourceStat stat;
#endif
    bool ok = false;
};

GgufSample::GgufSample(const std::string & gguf) {
    auto sample = std::make_shared<Impl>();
#ifdef TTS_CPP_USE_COREML
    sample->ok = cm::generation::source_stat(gguf, sample->stat);
#else
    (void) gguf;
#endif
    impl = std::move(sample);
}

namespace {
constexpr double SFX_VAE_GGML_MS_PER_FRAME = 4.0;
constexpr int64_t TOKENIZER_GGML_MS_PER_SEGMENT = 250;
constexpr int64_t GGML_ESTIMATE_FLOOR_MS = 20;
} // namespace

std::chrono::milliseconds sfx_vae_acquire_budget(int kept_frames) {
    return std::chrono::milliseconds(std::max<int64_t>(
        GGML_ESTIMATE_FLOOR_MS,
        (int64_t) (SFX_VAE_GGML_MS_PER_FRAME * std::max(kept_frames, 0))));
}

std::chrono::milliseconds tokenizer_acquire_budget() {
    return std::chrono::milliseconds(TOKENIZER_GGML_MS_PER_SEGMENT);
}

bool budget_keeps_coreml(uint64_t ggml_bytes, uint64_t envelope_bytes,
                         uint64_t capacity_bytes) {
    return ggml_bytes <= capacity_bytes &&
           envelope_bytes <= capacity_bytes - ggml_bytes;
}

uint64_t budget_capacity(uint64_t budget_bytes,
                         std::optional<uint64_t> free_bytes) {
    return free_bytes ? std::min(budget_bytes, *free_bytes) : budget_bytes;
}

void set_coreml_stage_factory_for_test(CoremlStageFactory factory) {
    stage_factory.store(factory);
}

std::shared_ptr<CoremlStage>
make_coreml_stage(GeneratedStage stage, const std::string & gguf,
                  const GgufSample & before, const CoremlOptions & options,
                  const std::vector<int64_t> & geometry,
                  std::optional<uint64_t> ggml_bytes,
                  std::optional<uint64_t> free_bytes) {
    if (const auto factory = stage_factory.load()) return factory(stage, options);
#ifdef TTS_CPP_USE_COREML
    auto out = std::make_shared<RuntimeStage>();
    out->options = resolve(options);
    for (const auto & warning : out->options.warnings)
        std::fprintf(stderr, "[moss] %s\n", warning.c_str());
    out->manager = cm::Manager::instance();

    cm::SourceStat after;
    const bool have_after = cm::generation::source_stat(gguf, after);
    const auto source = cm::generation::loaded_source(
        before.impl->stat, before.impl->ok, after, have_after, gguf);
    auto planned = plan_stage(stage, gguf, out->options, source.changed);
    if (planned.priced() && out->options.memory_budget_bytes) {
        const auto budget = (uint64_t) *out->options.memory_budget_bytes;
        if (!ggml_bytes) {
            planned.plan = {cm::Route::none, cm::SlotState::unsupported,
                            "unprojected_budget"};
        } else if (!budget_keeps_coreml(*ggml_bytes, planned.envelope(),
                                        budget_capacity(budget, free_bytes))) {
            // Memory-degrade resolves use=off for this stage, so strictness
            // never turns the ggml route into a refusal.
            out->options.use = cm::Use::off;
            out->options.disabled_reason = "memory";
            planned.plan = {cm::Route::none, cm::SlotState::disabled, "memory"};
        }
    }

    if (planned.plan.route == cm::Route::none) {
        auto & u = out->unavailable;
        u.stage = stage_name(stage);
        u.function = "main";
        u.state = planned.plan.none_state;
        u.reason = planned.plan.reason;
        u.compute_units = cm::to_string(planned.units);
        u.label = "ggml";
    } else {
        cm::SlotSpec spec;
        spec.engine = ENGINE;
        spec.stage = stage_name(stage);
        spec.units = planned.units;
        spec.route = planned.plan.route;
        spec.load_fn = load_model;
        // A GPU's first prediction compiles its kernels, so warm it in the
        // background rather than in the first unit.
        if (spec.units == cm::ComputeUnits::cpu_and_gpu ||
            spec.units == cm::ComputeUnits::all)
            spec.warm_fn = warm_model;
        spec.geometry = geometry;
        spec.expected_warm_load_ms = stage == GeneratedStage::speech_tokenizer
                                         ? TOKENIZER_EXPECTED_WARM_LOAD_MS
                                         : VAE_EXPECTED_WARM_LOAD_MS;
        if (spec.route == cm::Route::prebuilt) {
            spec.artifact_path = planned.prebuilt;
            if (cm::units_include_ane(spec.units))
                spec.ane_compile_reserve_bytes =
                    prebuilt_ane_reserve(spec.artifact_path);
        } else {
            const auto & candidate = *planned.candidate;
            spec.tmpl = candidate.tmpl;
            spec.prepare = cm::generation::prepare_request(candidate, source,
                                                           out->options);
            spec.prepare_fn = cm::generation::prepare;
            // A unit adopts an artifact a previous process left in the cache
            // (and its warm hint) before deciding the bounded wait, so a new
            // process's first unit can wait for the cached load. A prewarm
            // group queues a preparation first, which is never waited on.
            spec.lookup_fn = cm::generation::lookup;
            spec.ane_compile_reserve_bytes =
                cm::generation::ane_compile_reserve_bytes(candidate.memory,
                                                          spec.units);
        }
        out->slot = out->manager->make_slot(
            std::move(spec), cm::SlotPolicy::from(out->options));
    }

    const bool waited = out->options.wait == cm::Wait::construct;
    out->construction =
        out->group(cm::GroupKind::construction, out->options.prewarm, waited);
    if (waited) {
        std::optional<cm::Clock::duration> timeout;
        if (out->options.strict() && out->options.strict_wait_ms)
            timeout = std::chrono::milliseconds(*out->options.strict_wait_ms);
        if (!out->construction->wait(timeout).success &&
            out->options.strict() && out->slot) {
            const auto status = out->slot->status();
            throw std::runtime_error(
                std::string("moss: required Core ML ") + stage_name(stage) +
                " unavailable after construction (" +
                cm::state_label(status.state, status.reason) +
                "): " + status.error);
        }
    }
    return out;
#else
    (void) stage;
    (void) gguf;
    (void) before;
    (void) geometry;
    (void) ggml_bytes;
    validate_options(options);
    CoremlPolicy policy = read_coreml_policy();
    if (options.use != CoremlOptions::Use::unset) {
        policy.strict = options.use == CoremlOptions::Use::require;
        policy.disabled =
            policy.disabled || options.use == CoremlOptions::Use::off;
    }
    auto out = std::make_shared<GgmlStage>();
    out->strict_ = policy.strict && !policy.disabled;
    out->stage = stage_name(stage);
    out->units = options.compute_units.value_or("");
    if (out->units.empty()) {
        const char * units = std::getenv("MOSS_COREML_COMPUTE_UNITS");
        const std::string value = units ? units : "";
        out->units = value == "all" || value == "cpu_and_ane" ||
                             value == "cpu_and_gpu" || value == "cpu_only"
                         ? value
                         : "cpu_and_gpu";
    }
    if (options.cache_dir) {
        out->cache_dir = *options.cache_dir;
    } else if (const char * shared = std::getenv("QVAC_COREML_CACHE_DIR")) {
        out->cache_dir = shared;
    }
    if (options.prewarm != CoremlOptions::Prewarm::unset)
        out->construction_scope = options.prewarm;
    return out;
#endif
}

bool stage_needs_budget(GeneratedStage stage, const std::string & gguf,
                        const CoremlOptions & options) {
#ifdef TTS_CPP_USE_COREML
    if (!options.memory_budget_bytes) return false;
    return plan_stage(stage, gguf, resolve(options)).priced();
#else
    (void) stage;
    (void) gguf;
    (void) options;
    return false;
#endif
}

bool stage_plans_prebuilt(GeneratedStage stage, const std::string & gguf,
                          const CoremlOptions & options) {
#ifdef TTS_CPP_USE_COREML
    const auto planned = plan_stage(stage, gguf, resolve(options));
    return planned.plan.route == cm::Route::prebuilt && !planned.priced();
#else
    (void) stage;
    (void) gguf;
    (void) options;
    return false;
#endif
}

GeneratedRoute plan_generated_route(GeneratedStage stage,
                                    const std::string & gguf,
                                    const CoremlOptions & options) {
    GeneratedRoute out;
#ifdef TTS_CPP_USE_COREML
    const auto resolved = resolve(options);
    const auto planned = plan_stage(stage, gguf, resolved);
    out.template_id = template_id(stage);
    out.route = cm::to_string(planned.plan.route);
    out.compute_units = cm::to_string(planned.units);
    if (planned.candidate) {
        const auto & validated = planned.candidate->memory.validated_units;
        out.validated = std::find(validated.begin(), validated.end(),
                                  planned.units) != validated.end();
    }
    if (planned.plan.route == cm::Route::none) {
        out.state =
            cm::state_label(planned.plan.none_state, planned.plan.reason);
    }
    if (planned.priced()) {
        const auto & m = planned.candidate->memory;
        out.envelope_bytes = planned.envelope();
        out.resident_bytes = cm::generation::resident_bytes(m);
        out.workspace_bytes = m.workspace_bytes;
        out.prepare_peak_bytes = cm::generation::prepare_peak_bytes(m);
        out.load_peak_bytes =
            cm::generation::load_peak_bytes(m, planned.units);
        out.ane_compile_reserve_bytes =
            cm::generation::ane_compile_reserve_bytes(m, planned.units);
    }
#else
    (void) stage;
    (void) gguf;
    validate_options(options);
    out.route = "none";
    out.state = "unsupported(build)";
#endif
    return out;
}

FitCoreml sfx_vae_coreml_fit(const std::string & gguf,
                             const CoremlOptions & options,
                             uint64_t request_bytes, uint64_t free_bytes,
                             uint64_t worst_case_bytes) {
    FitCoreml result;
    const bool projected =
        request_bytes != std::numeric_limits<uint64_t>::max();
    // Without a generated route the budget does not apply: today's verdict.
    result.ggml_only_fits = projected && request_bytes <= free_bytes;
    result.fits = result.ggml_only_fits;
#ifdef TTS_CPP_USE_COREML
    const auto resolved = resolve(options);
    const auto planned = plan_stage(GeneratedStage::sfx_vae, gguf, resolved);
    result.route = cm::to_string(planned.plan.route);
    if (!resolved.enabled()) result.disabled_reason = resolved.disabled_reason;
    if (planned.priced()) {
        result.bytes = planned.envelope();
        result.validated = true;
        uint64_t capacity = free_bytes;
        if (resolved.memory_budget_bytes) {
            capacity = budget_capacity(
                (uint64_t) *resolved.memory_budget_bytes, free_bytes);
            // The engine's decision (make_coreml_stage, from the same worst
            // case, margin and capacity).
            if (!budget_keeps_coreml(worst_case_bytes, result.bytes, capacity))
                result.disabled_reason = "memory";
        }
        result.ggml_only_fits = projected && request_bytes <= capacity;
        result.fits = projected &&
                      budget_keeps_coreml(request_bytes, result.bytes, capacity);
    }
#else
    (void) gguf;
    (void) worst_case_bytes;
    validate_options(options);
#endif
    return result;
}

} // namespace tts_cpp::moss::detail
