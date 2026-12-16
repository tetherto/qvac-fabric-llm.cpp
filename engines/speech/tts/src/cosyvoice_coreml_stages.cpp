#include "cosyvoice_coreml_stages.h"

#include "coreml_sidecar_path.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#ifdef TTS_CPP_USE_COREML
#include "moss/coreml/runner.h"

#include "qvac_coreml/generation.h"
#include "qvac_coreml/manager.h"
#include "qvac_coreml/options.h"
#include "qvac_coreml/slot.h"
#include "qvac_coreml/status.h"

#include <sys/stat.h>

#include <optional>
#endif

#ifndef TTS_CPP_USE_COREML
#include "json.hpp"
#endif

namespace {
[[maybe_unused]] constexpr int max_feature_dimensions = 8;
constexpr const char * UNITS_ENV = "COSYVOICE_COREML_COMPUTE_UNITS";
// The legacy value of UNITS_ENV that turns Core ML off.
constexpr const char * UNITS_DISABLED = "disabled";

[[maybe_unused]] bool units_env_disabled() {
    const char * units = std::getenv(UNITS_ENV);
    return units && std::string(units) == UNITS_DISABLED;
}
}  // namespace

const char * cosyvoice_stage_name(cosyvoice_stage s) {
    switch (s) {
        case cosyvoice_stage::frontend: return "frontend";
        case cosyvoice_stage::f0: return "f0";
        case cosyvoice_stage::hift: return "hift";
    }
    return "?";
}

const char * cosyvoice_stage_suffix(cosyvoice_stage s) {
    switch (s) {
        case cosyvoice_stage::frontend: return "-frontend";
        case cosyvoice_stage::f0: return "-f0";
        case cosyvoice_stage::hift: return "";
    }
    return "";
}

int cosyvoice_generated_capacity(cosyvoice_stage s) {
    // The templates' input widths: cosyvoice3-frontend-f1024 token_ids
    // [1, 512], cosyvoice3-hift-f0-m512 and cosyvoice3-hift-m512 mel
    // [1, 80, 512].
    switch (s) {
        case cosyvoice_stage::frontend: return 512;
        case cosyvoice_stage::f0: return 512;
        case cosyvoice_stage::hift: return 512;
    }
    return 0;
}

bool cosyvoice_wait_until(const std::function<cosyvoice_wait_poll()> & poll, int64_t timeout_ms,
                          const std::atomic<uint64_t> * cancels, uint64_t since, int interval_ms) {
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        if (cancels && cancels->load() != since) return false;
        const cosyvoice_wait_poll seen = poll();
        // A poll can block (on the scheduler's lock) while the call is
        // cancelled: a cancel seen after the poll still wins over the ready
        // state it observed.
        if (cancels && cancels->load() != since) return false;
        if (seen != cosyvoice_wait_poll::waiting) return seen == cosyvoice_wait_poll::done;
        if (timeout_ms >= 0 && std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(timeout_ms)) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
    }
}

std::string cosyvoice_merge_label(const std::string & acc, const std::string & next) {
    if (acc.empty() || acc == next) return next;
    return COSYVOICE_MIXED_LABEL;
}

namespace {

bool valid_units(const std::string & u) {
    return u == "all" || u == "cpu_and_ane" || u == "cpu_and_gpu" || u == "cpu_only";
}

void validate_options(const tts_cpp::CoremlOptions & o) {
    if (o.compute_units && !valid_units(*o.compute_units)) {
        throw std::invalid_argument("cosyvoice: invalid coreml.compute_units='" + *o.compute_units +
                                    "' (expected all, cpu_and_ane, cpu_and_gpu or cpu_only)");
    }
    if (o.strict_wait_ms && *o.strict_wait_ms < 0) {
        throw std::invalid_argument("cosyvoice: coreml.strict_wait_ms must not be negative");
    }
    if (o.memory_budget_bytes && *o.memory_budget_bytes < 0) {
        throw std::invalid_argument("cosyvoice: coreml.memory_budget_bytes must not be negative");
    }
}

}  // namespace

std::string cosyvoice_stage_interface_error(cosyvoice_stage s,
                                            const std::function<std::vector<int64_t>(const char *)> & dims) {
    constexpr int64_t MEL = 80;
    constexpr int64_t SPECTRUM = 18;
    constexpr int64_t STFT_FRAMES_PER_MEL = 120;
    constexpr int64_t SPEAKER = 192;
    using V = std::vector<int64_t>;
    // Every dimension is checked, the batch included: a sidecar that loads
    // and warms but whose shapes no unit can feed must not report ready.
    switch (s) {
        case cosyvoice_stage::frontend: {
            const V ids = dims("token_ids");
            const int64_t c = ids.size() == 2 && ids[0] == 1 ? ids[1] : 0;
            if (c > 0 && dims("token_mask") == V{1, c, 1} && dims("speaker") == V{1, SPEAKER} &&
                dims("mu") == V{1, 2 * c, MEL} && dims("spks") == V{1, MEL}) {
                return {};
            }
            return "does not declare token_ids [1, T], token_mask [1, T, 1], speaker [1, 192], mu [1, 2T, 80] "
                   "and spks [1, 80]";
        }
        case cosyvoice_stage::f0: {
            const V mel = dims("mel");
            const int64_t c = mel.size() == 3 ? mel[2] : 0;
            if (c > 0 && mel == V{1, MEL, c} && dims("f0") == V{1, c}) return {};
            return "does not declare mel [1, 80, T] and f0 [1, T]";
        }
        case cosyvoice_stage::hift: {
            const V mel = dims("mel");
            const int64_t c = mel.size() == 3 ? mel[2] : 0;
            const V src{1, SPECTRUM, c * STFT_FRAMES_PER_MEL + 1};
            if (c > 0 && mel == V{1, MEL, c} && dims("source_stft") == src && dims("spec") == src) return {};
            return "does not declare mel [1, 80, T], source_stft and spec [1, 18, 120 T + 1]";
        }
    }
    return "unknown stage";
}

#ifdef TTS_CPP_USE_COREML

namespace pcm = QVAC_COREML_NS;

namespace {

constexpr const char * ENGINE_NAME = "cosyvoice";
constexpr const char * ENV_PREFIX = "COSYVOICE";
// CosyVoice's Core ML stages default to the CPU and the Neural Engine.
constexpr const char * DEFAULT_UNITS = "cpu_and_ane";

constexpr const char * TEMPLATE_IDS[COSYVOICE_STAGE_COUNT] = {
    "cosyvoice3-frontend-f1024", "cosyvoice3-hift-f0-m512", "cosyvoice3-hift-m512"};

// The legacy COSYVOICE_COREML_COMPUTE_UNITS=disabled turns Core ML off, as
// COSYVOICE_COREML_DISABLE does, unless the options set `use` explicitly.
tts_cpp::CoremlOptions with_legacy_env(tts_cpp::CoremlOptions o) {
    if (o.use == tts_cpp::CoremlOptions::Use::unset && units_env_disabled()) o.use = tts_cpp::CoremlOptions::Use::off;
    return o;
}

// The bounded wait of an acquisition never exceeds what the unit costs on
// ggml (Metal on an M2; the CPU is slower): per token for the front-end
// (10 ms for 480 tokens), per mel frame for the F0 predictor (13 ms for 410
// frames) and the HiFT decode (1.7 s for 410 frames).
constexpr int64_t GGML_FLOOR_MS = 20;
constexpr double GGML_MS_PER_FRAME[COSYVOICE_STAGE_COUNT] = {0.02, 0.03, 4.0};


template <class E, class F> F map_enum(E v) {
    return static_cast<F>(static_cast<int>(v));
}

pcm::Options to_runtime_options(const tts_cpp::CoremlOptions & o) {
    using O = tts_cpp::CoremlOptions;
    static_assert(static_cast<int>(O::Use::require) == static_cast<int>(pcm::Use::require), "Use");
    static_assert(static_cast<int>(O::Generate::background) == static_cast<int>(pcm::Generate::background), "Generate");
    static_assert(static_cast<int>(O::Wait::call) == static_cast<int>(pcm::Wait::call), "Wait");
    static_assert(static_cast<int>(O::Prewarm::all) == static_cast<int>(pcm::Prewarm::all), "Prewarm");
    pcm::Options r;
    r.use = map_enum<O::Use, pcm::Use>(o.use);
    r.generate = map_enum<O::Generate, pcm::Generate>(o.generate);
    r.wait = map_enum<O::Wait, pcm::Wait>(o.wait);
    r.prewarm = map_enum<O::Prewarm, pcm::Prewarm>(o.prewarm);
    r.cache_dir = o.cache_dir;
    r.compute_units = o.compute_units;
    r.strict_wait_ms = o.strict_wait_ms;
    r.memory_budget_bytes = o.memory_budget_bytes;
    return r;
}

// The environment the resolution reads, minus the legacy "disabled" units
// value (with_legacy_env handles it), so it is not reported as invalid.
const char * resolve_getenv(const char * name) {
    if (std::strcmp(name, UNITS_ENV) == 0 && units_env_disabled()) return nullptr;
    return std::getenv(name);
}

pcm::Resolved resolve(const tts_cpp::CoremlOptions & options) {
    validate_options(options);
    return pcm::resolve_coreml(to_runtime_options(with_legacy_env(options)), ENV_PREFIX, &resolve_getenv);
}

// The loaded model a slot holds.
struct stage_model {
    moss_coreml_model * model = nullptr;
    ~stage_model() {
        if (model) moss_coreml_free(model);
    }
};

std::vector<int64_t> dims_of(moss_coreml_model * m, const char * name) {
    int64_t d[max_feature_dimensions] = {};
    const int rank = moss_coreml_feature_dims(m, name, d, max_feature_dimensions);
    return std::vector<int64_t>(d, d + std::max(rank, 0));
}

// The interface the stage's engine code feeds (cosyvoice_coreml_pipeline.cpp)
// at the model's own capacity; empty when it does not have one.
std::string interface_error(cosyvoice_stage s, moss_coreml_model * m) {
    return cosyvoice_stage_interface_error(s, [m](const char * name) { return dims_of(m, name); });
}

// LoadFn. Takes the shared lease of a generated artifact first, then loads
// the model on the request's compute units and checks the interface of the
// stage named by the geometry the constructing thread passed by value.
pcm::LoadResult load_stage(const pcm::LoadRequest & req) {
    pcm::LoadResult r;
    if (!pcm::generation::begin_load(req, r)) return r;
    auto fail = [&](const pcm::Error & e) {
        r.model.reset();
        r.error = e;
        pcm::generation::end_load(req, r);
        return r;
    };
    if (req.geometry.size() != 1 || req.geometry[0] < 0 || req.geometry[0] >= COSYVOICE_STAGE_COUNT) {
        return fail(pcm::Error::deterministic("cosyvoice: stage load without its geometry"));
    }
    const auto stage = static_cast<cosyvoice_stage>(req.geometry[0]);
    moss_coreml_model * m = moss_coreml_load(req.artifact_path.c_str(), pcm::to_string(req.units));
    if (m == nullptr) return fail(pcm::Error::transient("cosyvoice: Core ML could not load " + req.artifact_path));
    const std::string why = interface_error(stage, m);
    if (!why.empty()) {
        moss_coreml_free(m);
        return fail(pcm::Error::deterministic("cosyvoice: " + req.artifact_path + " " + why));
    }
    auto * sm = new stage_model;
    sm->model = m;
    r.model = std::shared_ptr<void>(sm, [](void * p) { delete static_cast<stage_model *>(p); });
    pcm::generation::end_load(req, r);
    return r;
}

// WarmFn: one prediction on silent inputs at the model's capacity, so a
// unit's first prediction does not pay the first-run cost.
pcm::Error warm_stage(void * model, const pcm::LoadRequest & req) {
    moss_coreml_model * m = static_cast<stage_model *>(model)->model;
    const auto stage = static_cast<cosyvoice_stage>(req.geometry.empty() ? 0 : req.geometry[0]);
    auto count = [](const std::vector<int64_t> & d) {
        size_t n = 1;
        for (int64_t x : d) n *= static_cast<size_t>(std::max<int64_t>(x, 1));
        return n;
    };
    std::vector<const char *> in_names, out_names;
    std::vector<std::vector<float>> in_bufs, out_bufs;
    auto in = [&](const char * name, float value) {
        in_names.push_back(name);
        in_bufs.emplace_back(count(dims_of(m, name)), value);
    };
    auto out = [&](const char * name) {
        out_names.push_back(name);
        out_bufs.emplace_back(count(dims_of(m, name)), 0.0f);
    };
    switch (stage) {
        case cosyvoice_stage::frontend:
            in("token_ids", 0.0f);
            in("token_mask", 1.0f);
            in("speaker", 1.0f);
            out("mu");
            out("spks");
            break;
        case cosyvoice_stage::f0:
            in("mel", 0.0f);
            out("f0");
            break;
        case cosyvoice_stage::hift:
            in("mel", 0.0f);
            in("source_stft", 0.0f);
            out("spec");
            break;
    }
    std::vector<const float *> in_data;
    std::vector<float *> out_data;
    for (auto & b : in_bufs) in_data.push_back(b.data());
    for (auto & b : out_bufs) out_data.push_back(b.data());
    if (moss_coreml_predict(m, in_names.data(), in_data.data(), (int) in_names.size(), out_names.data(),
                            out_data.data(), (int) out_names.size()) != 0) {
        return pcm::Error::transient(std::string("cosyvoice: the Core ML ") + cosyvoice_stage_name(stage) +
                                     " warm-up prediction failed");
    }
    return {};
}

uint64_t prebuilt_weight_bytes(const std::string & artifact) {
    struct stat st {};
    return ::stat((artifact + "/weights/weight.bin").c_str(), &st) == 0 ? (uint64_t) st.st_size : 0;
}

constexpr double ANE_COMPILE_RESERVE_FACTOR = 1.6;

struct planned_stage {
    cosyvoice_stage_route route;
    pcm::Plan plan;
    pcm::ComputeUnits units = pcm::ComputeUnits::cpu_and_ane;
    std::optional<pcm::generation::Candidate> candidate;
    std::string gguf;
    std::string prebuilt_path;
};

planned_stage plan_stage(cosyvoice_stage s, const std::string & gguf, const pcm::Resolved & r, bool ignore_prebuilt) {
    planned_stage out;
    out.gguf = gguf;
    out.prebuilt_path = tts_cpp::detail::coreml_sidecar_path(gguf, cosyvoice_stage_suffix(s));
    const std::shared_ptr<pcm::Manager> mgr = pcm::Manager::instance();
    pcm::PlanInput in;
    in.coreml_built = true;
    in.generation_built = pcm::generation::built();
    in.prebuilt_present = !ignore_prebuilt && tts_cpp::detail::coreml_sidecar_exists(out.prebuilt_path);
    // A prebuilt sidecar on the Neural Engine is admitted against the cold
    // compile it causes. When the stage's template matches this GGUF and
    // holds as many weight bytes as the prebuilt, the prebuilt is that graph
    // (an adjacent copy of a generated or exported sidecar): it waits for the
    // template's measured reserve, as the generated route does. Any other
    // prebuilt keeps the on-disk estimate.
    std::optional<pcm::generation::Candidate> reserve_template;
    if (in.generation_built && r.enabled()) {
        std::vector<pcm::generation::Candidate> c =
            pcm::generation::probe({TEMPLATE_IDS[static_cast<int>(s)]}, gguf, r);
        if (!c.empty()) {
            if (!in.prebuilt_present) {
                out.candidate = std::move(c.front());
            } else if (c.front().available && c.front().matched) {
                reserve_template = std::move(c.front());
            }
        }
    }
    const bool available = out.candidate && out.candidate->available;
    const pcm::ComputeUnits stage_default =
        available && out.candidate->default_units ? *out.candidate->default_units
                                                   : *pcm::parse_compute_units(DEFAULT_UNITS);
    out.units = r.units_or(stage_default);
    out.route.compute_units = pcm::to_string(out.units);
    in.template_available = available;
    in.template_matched = available && out.candidate->matched;
    if (available) in.validated_units = out.candidate->memory.validated_units;
    in.units = out.units;
    in.platform = mgr->platform();
    in.os = mgr->os_version();
    out.plan = pcm::plan(in, r);
    out.route.route = pcm::to_string(out.plan.route);
    if (out.plan.route == pcm::Route::none) {
        out.route.state = pcm::to_string(out.plan.none_state);
        out.route.reason = out.plan.reason;
        if (out.plan.none_state == pcm::SlotState::no_template && out.candidate && !out.candidate->reason.empty()) {
            out.route.reason += ": " + out.candidate->reason;
        }
    }
    if (out.plan.route == pcm::Route::prebuilt && pcm::units_include_ane(out.units)) {
        const uint64_t on_disk = prebuilt_weight_bytes(out.prebuilt_path);
        out.route.ane_compile_reserve_bytes = (uint64_t) (ANE_COMPILE_RESERVE_FACTOR * (double) on_disk);
        if (reserve_template && reserve_template->memory.weight_bin_size == on_disk) {
            out.route.ane_compile_reserve_bytes =
                std::max(out.route.ane_compile_reserve_bytes,
                         pcm::generation::ane_compile_reserve_bytes(reserve_template->memory, out.units));
        }
    }
    if (out.plan.route == pcm::Route::generate) {
        const pcm::generation::TemplateMemory & m = out.candidate->memory;
        out.route.margin = m.margin > 0 ? m.margin : 1.25;
        out.route.resident_bytes = pcm::generation::resident_bytes(m);
        out.route.workspace_bytes = m.workspace_bytes;
        out.route.prepare_peak_bytes = pcm::generation::prepare_peak_bytes(m);
        out.route.load_peak_bytes = pcm::generation::load_peak_bytes(m, out.units);
        out.route.ane_compile_reserve_bytes = pcm::generation::ane_compile_reserve_bytes(m, out.units);
        out.route.validated = std::find(m.validated_units.begin(), m.validated_units.end(), out.units) !=
                              m.validated_units.end();
    }
    return out;
}

std::string identity_of(const pcm::SourceStat & st) {
    return std::to_string(st.dev) + ":" + std::to_string(st.ino) + ":" + std::to_string(st.size) + ":" +
           std::to_string(st.mtime_ns);
}

const std::string & stage_gguf(cosyvoice_stage s, const std::string & flow, const std::string & hift) {
    return s == cosyvoice_stage::frontend ? flow : hift;
}

cosyvoice_coreml_plan summarize(const planned_stage (&stages)[COSYVOICE_STAGE_COUNT], const pcm::Resolved & r) {
    cosyvoice_coreml_plan p;
    p.strict = r.strict();
    p.validated = true;
    uint64_t resident = 0, transient = 0;
    for (int i = 0; i < COSYVOICE_STAGE_COUNT; ++i) {
        const cosyvoice_stage_route & sr = stages[i].route;
        p.stages[i] = sr;
        if (sr.route == "prebuilt") p.any_prebuilt = true;
        if (sr.route != "generate") continue;
        p.any_generate = true;
        p.validated = p.validated && sr.validated;
        resident += (uint64_t) std::ceil((double) sr.resident_bytes * sr.margin);
        transient = std::max(transient, (uint64_t) std::ceil(
                                            (double) std::max(sr.prepare_peak_bytes, sr.load_peak_bytes) * sr.margin));
    }
    if (!p.any_generate) p.validated = false;
    p.envelope_bytes = p.any_generate ? resident + transient : 0;
    return p;
}

}  // namespace

pcm::Resolved cosyvoice_resolve_coreml(const tts_cpp::CoremlOptions & options) { return resolve(options); }

cosyvoice_coreml_plan cosyvoice_plan_coreml(const std::string & flow_gguf, const std::string & hift_gguf,
                                            const tts_cpp::CoremlOptions & options, bool ignore_prebuilt) {
    const pcm::Resolved r = resolve(options);
    planned_stage stages[COSYVOICE_STAGE_COUNT];
    for (int i = 0; i < COSYVOICE_STAGE_COUNT; ++i) {
        const auto s = static_cast<cosyvoice_stage>(i);
        stages[i] = plan_stage(s, stage_gguf(s, flow_gguf, hift_gguf), r, ignore_prebuilt);
    }
    return summarize(stages, r);
}

bool cosyvoice_coreml_enabled(const tts_cpp::CoremlOptions & options) {
    return resolve(options).enabled();
}

std::string cosyvoice_source_identity(const std::string & path) {
    pcm::SourceStat st;
    return pcm::generation::source_stat(path, st) ? identity_of(st) : std::string();
}

std::string cosyvoice_source_identity_fd(int fd, const std::string & path) {
    pcm::SourceStat st;
    return pcm::generation::source_stat_fd(fd, path, st) ? identity_of(st) : std::string();
}

struct cosyvoice_coreml_stages::impl {
    pcm::Resolved resolved;
    planned_stage stages[COSYVOICE_STAGE_COUNT];
    cosyvoice_coreml_plan plan;
    std::shared_ptr<pcm::Manager> manager;
    std::shared_ptr<pcm::Slot> slots[COSYVOICE_STAGE_COUNT];
    // Generated routes: the identity of the GGUF the sidecar is generated
    // from (sampled at construction; "" when it could not be read).
    std::string source_identity[COSYVOICE_STAGE_COUNT];
    pcm::SlotStatus none_status[COSYVOICE_STAGE_COUNT];
    std::shared_ptr<pcm::Group> construction;

    std::vector<pcm::GroupRequest> requests(pcm::Priority p) const {
        std::vector<pcm::GroupRequest> out;
        for (const auto & slot : slots) {
            if (slot) out.push_back({slot, p});
        }
        return out;
    }
    std::vector<pcm::SlotStatus> skipped() const {
        std::vector<pcm::SlotStatus> out;
        for (int i = 0; i < COSYVOICE_STAGE_COUNT; ++i) {
            if (!slots[i]) out.push_back(none_status[i]);
        }
        return out;
    }
};

std::shared_ptr<cosyvoice_coreml_stages> cosyvoice_coreml_stages::create(const std::string & flow_gguf,
                                                                         const std::string & hift_gguf,
                                                                         const tts_cpp::CoremlOptions & options,
                                                                         bool ignore_prebuilt, bool memory_degrade) {
    auto p = std::make_unique<impl>();
    p->resolved = resolve(options);
    for (const std::string & w : p->resolved.warnings) std::fprintf(stderr, "cosyvoice: %s\n", w.c_str());
    if (memory_degrade && p->resolved.enabled()) {
        p->resolved.use = pcm::Use::off;
        p->resolved.disabled_reason = "memory";
    }
    p->manager = pcm::Manager::instance();
    for (int i = 0; i < COSYVOICE_STAGE_COUNT; ++i) {
        const auto s = static_cast<cosyvoice_stage>(i);
        p->stages[i] = plan_stage(s, stage_gguf(s, flow_gguf, hift_gguf), p->resolved, ignore_prebuilt);
    }
    p->plan = summarize(p->stages, p->resolved);

    for (int i = 0; i < COSYVOICE_STAGE_COUNT; ++i) {
        const auto s = static_cast<cosyvoice_stage>(i);
        planned_stage & ps = p->stages[i];
        if (ps.plan.route == pcm::Route::none) {
            pcm::SlotStatus & st = p->none_status[i];
            st.stage = cosyvoice_stage_name(s);
            st.function = "main";
            st.state = ps.plan.none_state;
            st.reason = ps.plan.reason;
            st.compute_units = ps.route.compute_units;
            st.label = COSYVOICE_GGML_LABEL;
            if (p->resolved.strict()) {
                throw std::runtime_error(std::string("cosyvoice: no usable Core ML ") + cosyvoice_stage_name(s) +
                                         " sidecar (" + ps.route.state + ": " + ps.route.reason +
                                         "); Core ML strict policy is enabled (use = require / COSYVOICE_COREML_STRICT)");
            }
            continue;
        }
        pcm::SlotSpec spec;
        spec.engine = ENGINE_NAME;
        spec.stage = cosyvoice_stage_name(s);
        spec.function = "main";
        spec.units = ps.units;
        spec.route = ps.plan.route;
        spec.load_fn = &load_stage;
        spec.warm_fn = &warm_stage;
        spec.geometry = {static_cast<int64_t>(i)};
        spec.shareable = true;
        if (spec.route == pcm::Route::prebuilt) {
            spec.artifact_path = ps.prebuilt_path;
            spec.ane_compile_reserve_bytes = ps.route.ane_compile_reserve_bytes;  // plan_stage
        } else {
            const pcm::generation::Candidate & c = *ps.candidate;
            // The engine reads the GGUF again for every synthesis (each stage's
            // weights load per call), so the identity is the file at the path
            // when the engine is made: prepare fails with source_changed when
            // the path names another file by then, and acquire() serves a
            // call only when the call loaded that same file.
            pcm::SourceStat source;
            if (pcm::generation::source_stat(ps.gguf, source)) {
                p->source_identity[i] = identity_of(source);
            } else {
                source.changed = true;
            }
            spec.tmpl = c.tmpl;
            spec.prepare = pcm::generation::prepare_request(c, source, p->resolved);
            spec.prepare_fn = &pcm::generation::prepare;
            spec.ane_compile_reserve_bytes = pcm::generation::ane_compile_reserve_bytes(c.memory, spec.units);
        }
        p->slots[i] = p->manager->make_slot(std::move(spec), pcm::SlotPolicy::from(p->resolved));
    }

    // Construction group: every stage with a slot, in pipeline order (equal
    // priorities run first in, first out). prewarm none: nothing until a unit
    // demands it.
    std::vector<pcm::GroupRequest> requests;
    if (p->resolved.prewarm != pcm::Prewarm::none) requests = p->requests(pcm::Priority::minimal);
    const bool waited = p->resolved.wait == pcm::Wait::construct;
    p->construction = p->manager->issue_group(pcm::GroupKind::construction, requests, waited, p->skipped());
    auto out = std::shared_ptr<cosyvoice_coreml_stages>(new cosyvoice_coreml_stages(std::move(p)));
    if (waited) {
        const pcm::PrewarmResult result = out->p_->construction->wait();
        if (out->p_->resolved.strict() && !requests.empty() && !result.success) {
            for (const pcm::SlotStatus & st : result.slots) {
                if (st.state == pcm::SlotState::ready) continue;
                throw std::runtime_error("cosyvoice: the Core ML " + st.stage +
                                         " sidecar is not ready after construction (" +
                                         pcm::state_label(st.state, st.reason) + (st.error.empty() ? "" : ": " + st.error) +
                                         "); Core ML strict policy is enabled (use = require / COSYVOICE_COREML_STRICT)");
            }
        }
    }
    return out;
}

cosyvoice_coreml_stages::cosyvoice_coreml_stages(std::unique_ptr<impl> p) : p_(std::move(p)) {}
cosyvoice_coreml_stages::~cosyvoice_coreml_stages() = default;

cosyvoice_stage_call cosyvoice_coreml_stages::acquire(cosyvoice_stage s, int frames, const std::atomic<bool> * cancel,
                                                     const std::string & loaded_source) {
    cosyvoice_stage_call call;
    const int i = static_cast<int>(s);
    const std::shared_ptr<pcm::Slot> & slot = p_->slots[i];
    if (!slot) return call;
    // A generated sidecar has a fixed width: a wider unit can never run on
    // it, so it runs on ggml now, without requesting or waiting for the slot.
    if (p_->stages[i].plan.route == pcm::Route::generate && frames > cosyvoice_generated_capacity(s)) {
        if (p_->resolved.strict()) {
            throw std::runtime_error(std::string("cosyvoice: the Core ML ") + cosyvoice_stage_name(s) +
                                     " sidecar cannot serve this call (" + std::to_string(frames) +
                                     " is wider than its " + std::to_string(cosyvoice_generated_capacity(s)) +
                                     "); Core ML strict policy is enabled (use = require / COSYVOICE_COREML_STRICT)");
        }
        return call;
    }
    // A generated sidecar holds the weights of the file it was generated
    // from; a call that loaded another file (the checkpoint was replaced at
    // the same path) runs on ggml, without requesting the slot.
    if (p_->stages[i].plan.route == pcm::Route::generate &&
        (loaded_source.empty() || loaded_source != p_->source_identity[i])) {
        if (p_->resolved.strict()) {
            throw std::runtime_error(std::string("cosyvoice: the Core ML ") + cosyvoice_stage_name(s) +
                                     " sidecar cannot serve this call (it is generated from another file than " +
                                     p_->stages[i].gguf +
                                     " holds now); Core ML strict policy is enabled (use = require / "
                                     "COSYVOICE_COREML_STRICT)");
        }
        return call;
    }
    const int64_t budget_ms = std::max<int64_t>(
        GGML_FLOOR_MS, (int64_t) (GGML_MS_PER_FRAME[i] * (double) std::max(frames, 0)));
    const auto deadline = pcm::Clock::now() + std::chrono::milliseconds(budget_ms);
    pcm::Acquired got;
    try {
        got = slot->acquire(pcm::Demand::now, deadline, cancel);
    } catch (const pcm::CoremlError & e) {
        throw std::runtime_error(std::string("cosyvoice: the Core ML ") + cosyvoice_stage_name(s) +
                                 " sidecar cannot serve this call (" + e.what() +
                                 "); Core ML strict policy is enabled (use = require / COSYVOICE_COREML_STRICT)");
    }
    call.pending = got.pending;
    if (!got.model) return call;
    auto handle = std::make_shared<pcm::Handle>(std::move(got.model));
    moss_coreml_model * m = (*handle)->as<stage_model>()->model;
    cosyvoice_coreml::binding b;
    b.lock = [handle] { return (*handle)->lock_for_prediction(); };
    b.retire = [handle](const std::string & reason) { (*handle)->retire(reason); };
    b.strict = p_->resolved.strict();
    const std::string label = (*handle)->label();
    call.model = cosyvoice_coreml::borrow(handle, m, label, std::move(b));
    return call;
}

bool cosyvoice_coreml_stages::strict() const { return p_->resolved.strict(); }
std::optional<std::string> cosyvoice_coreml_stages::legacy_units() const {
    if (!p_->resolved.enabled()) return std::nullopt;
    return std::string(pcm::to_string(p_->resolved.units_or(*pcm::parse_compute_units(DEFAULT_UNITS))));
}
const cosyvoice_coreml_plan & cosyvoice_coreml_stages::plan() const { return p_->plan; }
bool cosyvoice_coreml_stages::active(cosyvoice_stage s) const { return p_->slots[static_cast<int>(s)] != nullptr; }

std::string cosyvoice_coreml_stages::status_json() const {
    pcm::GenerationStatus gen;
    gen.supported = pcm::generation::built() && p_->manager->platform() == pcm::Platform::macos &&
                    pcm::os_at_least(p_->manager->os_version(), 15, 0);
    if (!gen.supported) {
        gen.reason = !pcm::generation::built() ? "build" : "os";
    } else {
        for (const planned_stage & ps : p_->stages) {
            if (ps.plan.route == pcm::Route::none && ps.plan.reason == "unvalidated_units") gen.reason = "unvalidated_units";
        }
    }
    std::vector<std::shared_ptr<pcm::Slot>> slots;
    for (const auto & s : p_->slots) {
        if (s) slots.push_back(s);
    }
    pcm::EngineStatus st = p_->manager->status(ENGINE_NAME, p_->resolved.cache_dir, slots, gen);
    // Stages without a slot, in pipeline order with the others.
    std::vector<pcm::SlotStatus> ordered;
    size_t next = 0;
    for (int i = 0; i < COSYVOICE_STAGE_COUNT; ++i) {
        if (p_->slots[i]) {
            if (next < st.stages.size()) ordered.push_back(st.stages[next++]);
        } else {
            ordered.push_back(p_->none_status[i]);
        }
    }
    st.stages = std::move(ordered);
    return pcm::to_json(st);
}

std::string cosyvoice_coreml_stages::construction_json() const {
    return p_->construction ? pcm::to_json(p_->construction->result()) : std::string("{}");
}

namespace {
// The group's result once it finished; a cancelled wait is interrupted and
// reports success false, whatever the slots reached meanwhile.
pcm::PrewarmResult wait_group(pcm::Group & g, const std::atomic<uint64_t> * cancels, uint64_t since) {
    const bool finished = cosyvoice_wait_until(
        [&] { return g.finished() ? cosyvoice_wait_poll::done : cosyvoice_wait_poll::waiting; }, -1, cancels, since);
    pcm::PrewarmResult r = g.result();
    if (!finished) r.success = false;
    return r;
}
}  // namespace

std::string cosyvoice_coreml_stages::prewarm_json(tts_cpp::CoremlOptions::Prewarm scope, bool wait,
                                                  const std::atomic<uint64_t> * cancels, uint64_t since) {
    std::vector<pcm::GroupRequest> requests;
    if (scope != tts_cpp::CoremlOptions::Prewarm::none) requests = p_->requests(pcm::Priority::minimal);
    // The group lives only for this call: its requests stay queued in the
    // runtime after it is dropped.
    std::shared_ptr<pcm::Group> g = p_->manager->issue_group(pcm::GroupKind::prewarm, requests, wait, p_->skipped());
    return pcm::to_json(wait ? wait_group(*g, cancels, since) : g->result());
}

bool cosyvoice_coreml_stages::wait(int64_t timeout_ms, const std::atomic<uint64_t> * cancels, uint64_t since) const {
    bool any = false;
    for (const auto & slot : p_->slots) any = any || slot != nullptr;
    if (!any) return false;
    return cosyvoice_wait_until(
        [&] {
            cosyvoice_wait_poll seen = cosyvoice_wait_poll::done;
            for (const auto & slot : p_->slots) {
                if (!slot) continue;
                const pcm::SlotState st = slot->state();
                if (st == pcm::SlotState::ready) continue;
                // Terminal, or nothing will move it without a request: idle
                // (prewarm none before the first call, or evicted) and
                // deferred(memory).
                if (pcm::is_terminal(st) || st == pcm::SlotState::idle || st == pcm::SlotState::deferred_memory) {
                    return cosyvoice_wait_poll::stop;
                }
                seen = cosyvoice_wait_poll::waiting;
            }
            return seen;
        },
        timeout_ms, cancels, since);
}

#else  // !TTS_CPP_USE_COREML

cosyvoice_coreml_plan cosyvoice_plan_coreml(const std::string &, const std::string &,
                                            const tts_cpp::CoremlOptions & options, bool) {
    validate_options(options);
    cosyvoice_coreml_plan p;
    for (auto & s : p.stages) {
        s.state = "unsupported";
        s.reason = "build";
    }
    return p;
}

bool cosyvoice_coreml_enabled(const tts_cpp::CoremlOptions & options) {
    validate_options(options);
    return false;
}

// A build without Core ML keeps the resolved policy, so a required unit still
// fails, and reports the three stages as unsupported(build) in the shared
// status and group schema.
struct cosyvoice_coreml_stages::impl {
    cosyvoice_coreml_plan plan;
    bool strict = false;
    std::string units;
    std::string cache_dir;

    nlohmann::json stage(cosyvoice_stage s) const {
        nlohmann::json j;
        j["stage"] = cosyvoice_stage_name(s);
        j["function"] = "main";
        j["state"] = "unsupported(build)";
        j["route"] = "none";
        j["compute_units"] = units;
        j["label"] = COSYVOICE_GGML_LABEL;
        j["artifact_key"] = nullptr;
        j["path"] = nullptr;
        j["hint"] = nullptr;
        j["timings_ms"] = {{"queued", 0}, {"digest", 0}, {"write", 0}, {"compile", 0}, {"load", 0}, {"warm", 0}};
        j["bytes_on_disk"] = 0;
        j["error"] = nullptr;
        j["error_class"] = nullptr;
        return j;
    }
    // A group of no slots: nothing to prepare, which counts as success; the
    // three stages are listed as skipped (route none), as a Core ML build
    // lists stages it cannot route.
    std::string group(const char * kind) const {
        nlohmann::json j;
        j["group"] = kind;
        j["success"] = true;
        j["nothing_to_prepare"] = true;
        j["slots"] = nlohmann::json::array();
        j["skipped_route_none"] = nlohmann::json::array();
        for (int i = 0; i < COSYVOICE_STAGE_COUNT; ++i) {
            j["skipped_route_none"].push_back(stage(static_cast<cosyvoice_stage>(i)));
        }
        return j.dump();
    }
};

std::shared_ptr<cosyvoice_coreml_stages> cosyvoice_coreml_stages::create(const std::string &, const std::string &,
                                                                         const tts_cpp::CoremlOptions & options, bool,
                                                                         bool memory_degrade) {
    validate_options(options);
    using Use = tts_cpp::CoremlOptions::Use;
    auto p = std::make_unique<impl>();
    p->plan = cosyvoice_plan_coreml("", "", options);
    // The same precedence as a Core ML build: COSYVOICE_COREML_DISABLE (and
    // the legacy units value "disabled" when `use` is unset) wins over an
    // explicit or environment requirement.
    if (std::getenv("COSYVOICE_COREML_DISABLE") == nullptr && !memory_degrade) {
        p->strict = options.use == Use::require ||
                    (options.use == Use::unset && !units_env_disabled() &&
                     std::getenv("COSYVOICE_COREML_STRICT") != nullptr);
    }
    const char * env_units = std::getenv(UNITS_ENV);
    p->units = options.compute_units.value_or(env_units && valid_units(env_units) ? env_units : "cpu_and_ane");
    if (options.cache_dir) {
        p->cache_dir = *options.cache_dir;
    } else if (const char * shared = std::getenv("QVAC_COREML_CACHE_DIR")) {
        p->cache_dir = shared;
    }
    return std::shared_ptr<cosyvoice_coreml_stages>(new cosyvoice_coreml_stages(std::move(p)));
}

cosyvoice_coreml_stages::cosyvoice_coreml_stages(std::unique_ptr<impl> p) : p_(std::move(p)) {}
cosyvoice_coreml_stages::~cosyvoice_coreml_stages() = default;
std::string cosyvoice_source_identity(const std::string &) { return {}; }
std::string cosyvoice_source_identity_fd(int, const std::string &) { return {}; }
cosyvoice_stage_call cosyvoice_coreml_stages::acquire(cosyvoice_stage s, int, const std::atomic<bool> * cancel,
                                                     const std::string &) {
    if (p_->strict && !(cancel && cancel->load())) {
        throw std::runtime_error(std::string("cosyvoice: no usable Core ML ") + cosyvoice_stage_name(s) +
                                 " sidecar (unsupported(build): this build has no Core ML); Core ML strict policy "
                                 "is enabled (use = require / COSYVOICE_COREML_STRICT)");
    }
    return {};
}
bool cosyvoice_coreml_stages::strict() const { return p_->strict; }
std::optional<std::string> cosyvoice_coreml_stages::legacy_units() const { return std::nullopt; }
const cosyvoice_coreml_plan & cosyvoice_coreml_stages::plan() const { return p_->plan; }
bool cosyvoice_coreml_stages::active(cosyvoice_stage) const { return false; }
std::string cosyvoice_coreml_stages::status_json() const {
    nlohmann::json j;
    j["schema"] = 1;
    j["engine"] = "cosyvoice";
    j["cache_dir"] = p_->cache_dir;
    j["generation"] = {{"supported", false}, {"reason", "build"}};
    j["stages"] = nlohmann::json::array();
    for (int i = 0; i < COSYVOICE_STAGE_COUNT; ++i) j["stages"].push_back(p_->stage(static_cast<cosyvoice_stage>(i)));
    return j.dump();
}
std::string cosyvoice_coreml_stages::construction_json() const { return p_->group("construction"); }
std::string cosyvoice_coreml_stages::prewarm_json(tts_cpp::CoremlOptions::Prewarm, bool, const std::atomic<uint64_t> *,
                                                  uint64_t) {
    return p_->group("prewarm");
}
bool cosyvoice_coreml_stages::wait(int64_t, const std::atomic<uint64_t> *, uint64_t) const { return false; }

#endif
