// The MOSS speech tokenizer and SoundEffect VAE generated from their GGUFs on
// the device:
//
//   test-moss-coreml-generated [--tokenizer GGUF] [--vae GGUF] [--wav WAV]
//       --cache-dir DIR [--require-coreml] [--cpu]
//   test-moss-coreml-generated [--tokenizer GGUF] [--vae GGUF]
//       --memory-schedule DIR [--require-coreml] [--cpu]
//
// --tokenizer takes a GGUF with the speech tokenizer (the codec GGUF, or the
// tokenizer-only one convert-moss-speech-codec-to-gguf.py --tokenizer-only
// writes), --vae one with the SoundEffect VAE (the SoundEffect GGUF, or the
// VAE-only one convert-moss-sfx-to-gguf.py --vae-only writes). --cache-dir
// must be empty or absent: each stage is generated from the GGUF alone into
// its own subdirectory, compiled and loaded on the GPU (cpu_and_gpu, the
// stages' default), then checked against ggml on the same weights:
//   tokenizer  one full 30 s segment of --wav (default: jfk.wav looped) gives
//              codes that agree with ggml at >= 0.95 (the prebuilt sidecar's
//              gate); a shorter input never demands the generated model
//   VAE        a 500-frame decode on the generated model has cosine >= 0.999
//              with the ggml decode, and fit charges the template envelope,
//              the same before and after the generation, with a stale hint,
//              and drops Core ML near the budget (memory-degrade)
// plus each stage's route and status rules (validated units only, strict
// partial segments, the memory budget).
//
// --memory-schedule runs the overlapped memory schedule of each stage into a
// fresh cache under DIR and holds every phase to the template constant that
// charges it (coreml/test/memory_schedule.h).
//
// Exits 77 (skip) without TTS_CPP_COREML or when no stage is given;
// --require-coreml turns every Core ML route that is not `generate` into a
// failure instead.

#include "../test_env_portable.h"

#include "moss/coreml_generation.h"
#include "moss/coreml_sidecar.h"
#include "moss/sfx_coreml.h"
#include "moss/sfx_model.h"
#include "moss/sfx_networks.h"
#include "moss/sfx_request.h"
#include "moss/sfx_sampler.h"
#include "moss/speech_tokenizer.h"

#include "memory_probe.h"
#include "memory_schedule.h"
#include "voice_features.h"
#include "../../../coreml/third_party/nlohmann/json.hpp"

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace tts_cpp::moss::detail;
using tts_cpp::CoremlOptions;
namespace fs = std::filesystem;

namespace {

constexpr int SKIP = 77;
constexpr int THREADS = 8;
constexpr double CODE_AGREEMENT = 0.95;
constexpr double VAE_COSINE = 0.999;
constexpr int VAE_KEEP_FRAMES = 500;
constexpr uint32_t NOISE_SEED = 7;
constexpr const char * GPU_LABEL = "coreml-gpu";
constexpr int SCHEDULE_COREML_CALLS = 5;
constexpr auto SCHEDULE_LIMIT = std::chrono::minutes(10);

int failures = 0;
bool require_coreml = false;
bool on_gpu = true;

void check(bool condition, const std::string & label) {
    std::printf("%s: %s\n", condition ? "ok  " : "FAIL", label.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

double mib(uint64_t bytes) { return (double) bytes / (1024.0 * 1024.0); }

std::string cpu_brand() {
#if defined(__APPLE__)
    char brand[256] = {};
    size_t size = sizeof(brand);
    if (sysctlbyname("machdep.cpu.brand_string", brand, &size, nullptr, 0) == 0) return brand;
#endif
    return "unknown";
}

BackendRequest backend() { return {"", on_gpu}; }

CoremlOptions generated_options(const fs::path & cache) {
    CoremlOptions options;
    options.cache_dir = cache.string();
    options.compute_units = "cpu_and_gpu";
    return options;
}

std::vector<float> looped(const std::vector<float> & pcm, size_t samples) {
    std::vector<float> out;
    out.reserve(samples);
    while (out.size() < samples) {
        const size_t take = std::min(pcm.size(), samples - out.size());
        out.insert(out.end(), pcm.begin(), pcm.begin() + (std::ptrdiff_t) take);
    }
    return out;
}

double cosine(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return -2.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * b[i];
        na += (double) a[i] * a[i];
        nb += (double) b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

double code_agreement(const std::vector<int32_t> & a, const std::vector<int32_t> & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    size_t same = 0;
    for (size_t i = 0; i < a.size(); ++i) same += a[i] == b[i] ? 1 : 0;
    return (double) same / (double) a.size();
}

// The one stage entry of a stage's schema-1 status object.
nlohmann::json status_of(const CoremlStage & stage) {
    const auto j = nlohmann::json::parse(stage.status());
    return j.contains("stages") && !j["stages"].empty() ? j["stages"][0] : nlohmann::json::object();
}

std::vector<int64_t> tokenizer_geometry(const SpeechVqConfig & config) {
    const SpeechSegmentCapacity capacity = speech_segment_capacity(config);
    return {config.n_mels, capacity.mel_frames, capacity.tokens, config.n_embd};
}

std::vector<int64_t> vae_geometry(const SfxConfig & config) {
    return {config.vae.latent_dim, config.vae.hop_length(), config.latent_frames()};
}

// Whether `stage` generates from `gguf` under cpu_and_gpu. A route that does
// not is a failure under --require-coreml and a reason to skip the stage
// otherwise.
bool generates(GeneratedStage stage, const std::string & gguf, const char * name) {
    const auto route = plan_generated_route(stage, gguf, generated_options(fs::temp_directory_path()));
    if (route.route == "generate") {
        check(route.validated && route.compute_units == "cpu_and_gpu" && route.envelope_bytes > 0,
              std::string(name) + ": route generate, validated for cpu_and_gpu, envelope " +
                  std::to_string(route.envelope_bytes) + " bytes");
        return true;
    }
    const std::string why = std::string(name) + ": route " + route.route + " (" + route.state + ")";
    if (require_coreml) {
        check(false, why + "; expected generate");
    } else {
        std::printf("%s: not run (%s)\n", name, why.c_str());
    }
    return false;
}

// Only the validated units generate: cpu_and_ane has no measured envelope.
void check_unvalidated_units(GeneratedStage stage, const std::string & gguf, const fs::path & cache,
                             const char * name) {
    auto options = generated_options(cache);
    options.compute_units = "cpu_and_ane";
    const auto route = plan_generated_route(stage, gguf, options);
    const auto made = make_coreml_stage(stage, gguf, GgufSample(gguf), options, {}, std::nullopt);
    check(route.route == "none" && route.state == "unsupported(unvalidated_units)" && !made->routed() &&
              status_of(*made)["state"] == "unsupported(unvalidated_units)",
          std::string(name) + ": cpu_and_ane is not validated, so it stays on ggml (" + route.state + ")");
}

void check_ready(const CoremlStage & stage, const char * route, const std::string & name) {
    const auto json = status_of(stage);
    check(json["state"] == "ready" && json["route"] == route && json["label"] == GPU_LABEL,
          name + ": slot ready via " + route + " (" + json.dump() + ")");
    check(json["timings_ms"]["warm"].get<double>() > 0.0, name + ": the GPU slot ran its warm-up prediction");
}

// An adjacent bundle (here the generated artifact copied next to a link to
// the GGUF) is the prebuilt route: nothing loads it at construction; the
// first unit's demand loads and warms it in the background, and a bundle
// that cannot load leaves the stage on ggml. The first unit is not waited on
// (no hint yet); once the load wrote its hint, a new stage's first unit waits
// for the hinted load that ends within the unit's estimated ggml time, and a
// zero estimate does not.
void check_adjacent_bundle(GeneratedStage stage, const std::string & gguf, const std::string & artifact,
                           const std::vector<int64_t> & geometry, const fs::path & root, const char * name,
                           std::chrono::milliseconds estimate) {
    const auto sidecar = [stage](const fs::path & model) {
        return fs::path(stage == GeneratedStage::speech_tokenizer ? speech_tokenizer_sidecar_path(model.string())
                                                                  : sfx_vae_sidecar_path(model.string()));
    };
    const fs::path dir = root / "adjacent";
    fs::create_directories(dir);
    const fs::path model = dir / fs::path(gguf).filename();
    fs::create_symlink(fs::absolute(gguf), model);
    fs::copy(artifact, sidecar(model), fs::copy_options::recursive);
    auto options = generated_options(root / "adjacent-cache");
    options.prewarm = CoremlOptions::Prewarm::none;
    options.wait = CoremlOptions::Wait::none;
    check(plan_generated_route(stage, model.string(), options).route == "prebuilt",
          std::string(name) + ": an adjacent bundle plans the prebuilt route");
    {
        const auto made = make_coreml_stage(stage, model.string(), GgufSample(model.string()), options, geometry,
                                            std::nullopt);
        const auto idle = status_of(*made);
        check(idle["state"] == "idle" && idle["route"] == "prebuilt",
              std::string(name) + ": construction does not load the adjacent bundle (" + idle.dump() + ")");
        StageCall first = made->acquire(nullptr, estimate);
        check(!first.model && first.pending,
              std::string(name) + ": the first unit demands the adjacent bundle and is not waited on without a hint");
        first = {};
        check(made->wait(-1, nullptr), std::string(name) + ": the adjacent bundle becomes ready in the background");
        check_ready(*made, "prebuilt", std::string(name) + " adjacent");
        const StageCall warm = made->acquire(nullptr);
        check(warm.model && !warm.pending && warm.model->label() == std::string(GPU_LABEL),
              std::string(name) + ": a unit after the load runs on the adjacent bundle");
    }
    {
        const auto hinted = make_coreml_stage(stage, model.string(), GgufSample(model.string()), options, geometry,
                                              std::nullopt);
        const auto start = std::chrono::steady_clock::now();
        const StageCall waited = hinted->acquire(nullptr, estimate);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::printf("%s: the hinted adjacent load was waited on for %.1f ms (estimate %lld ms)\n", name, ms,
                    (long long) estimate.count());
        check(waited.model && !waited.pending,
              std::string(name) + ": a new stage's first unit waits for the hinted load within its ggml estimate (" +
                  status_of(*hinted).dump() + ")");
    }
    {
        const auto hinted = make_coreml_stage(stage, model.string(), GgufSample(model.string()), options, geometry,
                                              std::nullopt);
        StageCall zero = hinted->acquire(nullptr, std::chrono::milliseconds(0));
        check(!zero.model && zero.pending, std::string(name) + ": a zero estimate does not wait for the hinted load");
        zero = {};
        hinted->wait(-1, nullptr);
    }

    const fs::path broken_dir = root / "adjacent-broken";
    fs::create_directories(broken_dir);
    const fs::path broken = broken_dir / fs::path(gguf).filename();
    fs::create_symlink(fs::absolute(gguf), broken);
    fs::create_directories(sidecar(broken));
    std::ofstream(sidecar(broken) / "coremldata.bin") << "not a model";
    auto call = options;
    call.wait = CoremlOptions::Wait::call;
    const auto failing = make_coreml_stage(stage, broken.string(), GgufSample(broken.string()), call, geometry,
                                           std::nullopt);
    bool threw = false;
    StageCall none;
    try {
        none = failing->acquire(nullptr);
    } catch (const std::exception &) {
        threw = true;
    }
    check(!threw && !none.model && status_of(*failing)["state"] == "failed",
          std::string(name) + ": a bundle that cannot load leaves the stage on ggml (" +
              status_of(*failing).dump() + ")");
}

// ---- speech tokenizer ------------------------------------------------------

void run_tokenizer(const std::string & gguf, const std::vector<float> & audio, const fs::path & cache) {
    check_unvalidated_units(GeneratedStage::speech_tokenizer, gguf, cache / "unvalidated", "tokenizer");
    auto options = generated_options(cache / "generated");
    options.prewarm = CoremlOptions::Prewarm::none;
    options.wait = CoremlOptions::Wait::none;
    SpeechTokenizer generated(gguf, backend(), THREADS, AttentionLayout::Automatic, options);
    auto off = options;
    off.use = CoremlOptions::Use::off;
    SpeechTokenizer ggml(gguf, backend(), THREADS, AttentionLayout::Automatic, off);
    check(!generated.on_coreml() && status_of(generated.coreml())["state"] == "idle",
          "tokenizer: an unrequested generated tokenizer stays idle");
    const auto construction = nlohmann::json::parse(generated.coreml().construction_json());
    check(construction["group"] == "construction" && construction["nothing_to_prepare"] == true,
          "tokenizer: prewarm none issues an empty construction group");

    // A partial segment never demands the generated model (prewarm none:
    // nothing else would start it).
    const size_t segment = (size_t) generated.config().chunk_samples;
    const auto partial = looped(audio, segment - 1);
    generated.begin_run();
    check(generated.encode(partial) == ggml.encode(partial) && generated.run_backend() == GGML_STAGE_BACKEND &&
              !generated.run_pending() && status_of(generated.coreml())["state"] == "idle",
          "tokenizer: a partial segment is bit-equal to ggml and leaves generation idle");

    // The first full segment demands the model and, with wait none, runs on
    // ggml while it generates.
    const auto full = looped(audio, segment);
    const auto reference = ggml.encode(full);
    generated.begin_run();
    check(generated.encode(full) == reference && generated.run_backend() == GGML_STAGE_BACKEND &&
              generated.run_pending(),
          "tokenizer: a full segment while its model generates runs on ggml with coreml_pending");
    check(generated.coreml().wait(-1, nullptr), "tokenizer: the demanded model becomes ready");
    check_ready(generated.coreml(), "generated", "tokenizer");

    generated.begin_run();
    const auto codes = generated.encode(full);
    const double agreement = code_agreement(codes, reference);
    std::printf("tokenizer: %zu codes, agreement %.4f with ggml on %s\n", codes.size(), agreement,
                generated.run_backend().c_str());
    check(generated.run_backend() == GPU_LABEL && !generated.run_pending(),
          "tokenizer: the next full segment runs on the generated model, not pending");
    check(agreement >= CODE_AGREEMENT, "tokenizer: generated codes agree with ggml (>= 0.95)");
    check(!ggml.run_pending(), "tokenizer: Core ML off is never pending");

    // A second tokenizer on the same cache adopts the artifact (wait = call).
    auto call = options;
    call.wait = CoremlOptions::Wait::call;
    SpeechTokenizer cached(gguf, backend(), THREADS, AttentionLayout::Automatic, call);
    cached.begin_run();
    cached.encode(full);
    check(cached.run_backend() == GPU_LABEL && status_of(cached.coreml())["route"] == "cached",
          "tokenizer: a second tokenizer reuses the cached artifact");

    // Strict: a partial segment is not a failure while the generated route
    // exists; it never runs on that model.
    auto strict = call;
    strict.use = CoremlOptions::Use::require;
    bool threw = false;
    try {
        SpeechTokenizer required(gguf, backend(), THREADS, AttentionLayout::Automatic, strict);
        required.begin_run();
        required.encode(partial);
        threw = required.run_backend() != GGML_STAGE_BACKEND;
    } catch (const std::exception &) {
        threw = true;
    }
    check(!threw, "tokenizer: strict mode runs a partial segment on ggml");

    // A memory budget is assessed against the speech ggml projection plus the
    // tokenizer's envelope: a roomy one keeps generation (and strictness), one
    // that only the projection fits resolves use = off.
    const auto route = plan_generated_route(GeneratedStage::speech_tokenizer, gguf, options);
    auto roomy = strict;
    roomy.memory_budget_bytes = int64_t(1) << 40;
    SpeechTokenizer kept(gguf, backend(), THREADS, AttentionLayout::Automatic, roomy);
    kept.begin_run();
    kept.encode(full);
    check(kept.run_backend() == GPU_LABEL && kept.coreml().strict(),
          "tokenizer: a roomy memory budget keeps the generated tokenizer, strict included (" +
              kept.run_backend() + ", " + status_of(kept.coreml()).dump() + ")");
    auto near = strict;
    near.memory_budget_bytes = (int64_t) (speech_ggml_projection({gguf}) + route.envelope_bytes / 2);
    SpeechTokenizer limited(gguf, backend(), THREADS, AttentionLayout::Automatic, near);
    limited.begin_run();
    bool limited_ok = true;
    try {
        limited.encode(full);
    } catch (const std::exception &) {
        limited_ok = false;
    }
    check(limited_ok && limited.run_backend() == GGML_STAGE_BACKEND && !limited.coreml().strict() &&
              status_of(limited.coreml())["state"] == "disabled",
          "tokenizer: near the budget the tokenizer degrades to ggml, strict dropped (" +
              std::string(limited_ok ? "" : "threw, ") + limited.run_backend() + ", " +
              status_of(limited.coreml()).dump() + ")");

    // The tokenizer's own estimate is below its hinted load, so a generous
    // one shows the wait.
    check_adjacent_bundle(GeneratedStage::speech_tokenizer, gguf, status_of(generated.coreml())["path"],
                          tokenizer_geometry(generated.config()), cache, "tokenizer", std::chrono::seconds(60));
}

// ---- SoundEffect VAE -------------------------------------------------------

void stale_hints(const fs::path & cache) {
    for (const auto & entry : fs::directory_iterator(cache / "qvac-coreml-v1" / "hints")) {
        if (entry.path().extension() != ".json") continue;
        auto hint = nlohmann::json::parse(std::ifstream(entry.path()));
        hint["stale_until"] = "2099-01-01T00:00:00Z";
        std::ofstream(entry.path()) << hint;
    }
}

// Fit and construction reach the same memory-degrade decision from the same
// inputs: the worst-case projection with the margin, against min(free memory,
// budget). Under memory-degrade, fit reports the ggml-only verdict, so Core ML
// never turns a request ggml serves into a refusal.
void check_vae_budgets(const std::string & gguf, const SfxConfig & config, const CoremlOptions & options,
                       uint64_t envelope) {
    constexpr uint64_t REQUEST_BYTES = 48ull << 20;
    constexpr uint64_t WORST_CASE_BYTES = 64ull << 20;
    constexpr uint64_t MARGIN_BYTES = 32ull << 20;
    constexpr uint64_t FREE_BYTES = 4ull << 30;
    struct Case {
        const char * name;
        uint64_t budget, free, margin;
        bool coreml_fits, ggml_fits, degraded, fits;
    };
    const Case cases[] = {
        {"a roomy budget", FREE_BYTES, FREE_BYTES, 0, true, true, false, true},
        {"a budget only ggml fits", WORST_CASE_BYTES + envelope / 2, FREE_BYTES, 0, false, true, true, true},
        {"a budget equal to the ggml projection", WORST_CASE_BYTES, FREE_BYTES, 0, false, true, true, true},
        {"a budget below the ggml projection", REQUEST_BYTES / 2, FREE_BYTES, 0, false, false, true, false},
        // The worst case fits with the envelope, the margin pushes it over.
        {"a margin crossing the boundary", WORST_CASE_BYTES + envelope, FREE_BYTES, MARGIN_BYTES, false, true, true,
         true},
        {"free memory below the budget", FREE_BYTES, WORST_CASE_BYTES + envelope / 2, 0, false, true, true, true},
        {"free memory below a budget that fits", FREE_BYTES, WORST_CASE_BYTES + envelope, 0, true, true, false, true},
    };
    for (const Case & c : cases) {
        auto budget = options;
        budget.use = CoremlOptions::Use::require;
        budget.memory_budget_bytes = (int64_t) c.budget;
        const uint64_t worst = WORST_CASE_BYTES + c.margin;
        const auto fit = sfx_vae_coreml_fit(gguf, budget, REQUEST_BYTES + c.margin, c.free, worst);
        const auto made =
            make_coreml_stage(GeneratedStage::sfx_vae, gguf, GgufSample(gguf), budget, vae_geometry(config), worst,
                              c.free);
        const std::string state = status_of(*made)["state"];
        const bool fits = fit.disabled_reason.empty() ? fit.fits : fit.ggml_only_fits;
        check(fit.fits == c.coreml_fits && fit.ggml_only_fits == c.ggml_fits &&
                  (fit.disabled_reason == "memory") == c.degraded && fits == c.fits,
              std::string("VAE: ") + c.name + ": fit verdicts (coreml " + (fit.fits ? "fits" : "no") + ", ggml " +
                  (fit.ggml_only_fits ? "fits" : "no") + ", disabled '" + fit.disabled_reason + "')");
        check(!(fit.ggml_only_fits && !fits), std::string("VAE: ") + c.name + ": fit never refuses what ggml serves");
        check(made->routed() != c.degraded && made->strict() != c.degraded && (state == "disabled") == c.degraded,
              std::string("VAE: ") + c.name + ": construction " + (c.degraded ? "drops" : "keeps") +
                  " Core ML and strictness as fit says (" + state + ")");
    }
}

// An adjacent copy of the validated generated VAE is priced by the
// template's charges, in fit and construction alike: fit charges the same
// envelope as the generated route, and near a budget both drop Core ML. A
// bundle of another geometry (here a weight file of another size) is not
// priced, so fit cannot project it.
void check_adjacent_vae_pricing(const std::string & gguf, const std::string & artifact, const SfxConfig & config,
                                const fs::path & root, uint64_t envelope) {
    constexpr uint64_t REQUEST_BYTES = 48ull << 20;
    constexpr uint64_t WORST_CASE_BYTES = 64ull << 20;
    constexpr uint64_t FREE_BYTES = 4ull << 30;
    const auto stage_at = [&](const char * name) {
        const fs::path dir = root / name;
        fs::create_directories(dir);
        const fs::path model = dir / fs::path(gguf).filename();
        fs::create_symlink(fs::absolute(gguf), model);
        fs::copy(artifact, sfx_vae_sidecar_path(model.string()), fs::copy_options::recursive);
        return model.string();
    };
    auto options = generated_options(root / "priced-cache");
    options.prewarm = CoremlOptions::Prewarm::none;
    options.wait = CoremlOptions::Wait::none;
    const std::string priced = stage_at("priced");
    const auto roomy = sfx_vae_coreml_fit(priced, options, REQUEST_BYTES, FREE_BYTES, WORST_CASE_BYTES);
    check(roomy.route == "prebuilt" && roomy.validated && roomy.bytes == envelope && roomy.fits &&
              !stage_plans_prebuilt(GeneratedStage::sfx_vae, priced, options),
          "VAE: an adjacent copy of the validated generated model is priced by the template's envelope (" +
              std::to_string(roomy.bytes) + " bytes)");
    auto near = options;
    near.memory_budget_bytes = (int64_t) (WORST_CASE_BYTES + envelope / 2);
    const auto fit = sfx_vae_coreml_fit(priced, near, REQUEST_BYTES, FREE_BYTES, WORST_CASE_BYTES);
    const auto made = make_coreml_stage(GeneratedStage::sfx_vae, priced, GgufSample(priced), near,
                                        vae_geometry(config), WORST_CASE_BYTES, FREE_BYTES);
    check(fit.disabled_reason == "memory" && fit.ggml_only_fits && !made->routed() &&
              status_of(*made)["state"] == "disabled",
          "VAE: near the budget, fit and construction drop the priced adjacent bundle (" + fit.disabled_reason +
              ", " + status_of(*made).dump() + ")");

    const std::string other = stage_at("unpriced");
    const fs::path weights = fs::path(sfx_vae_sidecar_path(other)) / "weights" / "weight.bin";
    fs::resize_file(weights, fs::file_size(weights) - 64);
    check(stage_plans_prebuilt(GeneratedStage::sfx_vae, other, options) &&
              sfx_vae_coreml_fit(other, options, REQUEST_BYTES, FREE_BYTES, WORST_CASE_BYTES).bytes == 0,
          "VAE: an adjacent bundle of another geometry stays unpriced");
}

void run_vae(const std::string & gguf, const fs::path & cache_root) {
    check_unvalidated_units(GeneratedStage::sfx_vae, gguf, cache_root / "unvalidated", "VAE");
    const fs::path cache = cache_root / "generated";
    auto options = generated_options(cache);
    options.prewarm = CoremlOptions::Prewarm::none;
    options.wait = CoremlOptions::Wait::none;
    constexpr uint64_t GGML_BYTES = 64ull << 20;
    constexpr uint64_t FREE_BYTES = 4ull << 30;
    const auto before = sfx_vae_coreml_fit(gguf, options, GGML_BYTES, FREE_BYTES, GGML_BYTES);
    const auto route = plan_generated_route(GeneratedStage::sfx_vae, gguf, options);
    check(before.route == "generate" && before.bytes == route.envelope_bytes && before.validated && before.fits,
          "VAE: fit charges the template envelope (" + std::to_string(before.bytes) + " bytes)");

    const SfxLayout layout{TablePlacement::Device, AttentionLayout::Automatic, WeightPacking::Plain};
    SfxModel model(gguf, backend(), THREADS, false, layout);
    const auto & config = model.config();
    auto stage = make_coreml_stage(GeneratedStage::sfx_vae, gguf, GgufSample(gguf), options,
                                   vae_geometry(config), std::nullopt);
    // A request while its model generates runs on ggml, pending: a cold
    // route is never waited on, whatever the estimate.
    const StageCall cold = stage->acquire(nullptr, sfx_vae_acquire_budget(config.latent_frames()));
    check(!cold.model && cold.pending, "VAE: a request while its model generates runs on ggml with coreml_pending");
    check(stage->wait(-1, nullptr), "VAE: the demanded model becomes ready");
    check_ready(*stage, "generated", "VAE");
    StageCall call = stage->acquire(nullptr);
    check(call.model && !call.pending && call.model->window() == GENERATED_VAE_WINDOW,
          "VAE: the next request acquires its generated decoder");
    if (call.model) {
        auto sidecar = sfx_vae_sidecar(call.model);
        const int frames = config.latent_frames();
        const auto latents = gaussian_noise((size_t) frames * config.vae.latent_dim, NOISE_SEED);
        const auto reference =
            decode_latents(model, latents, frames, VAE_KEEP_FRAMES, SFX_DECODE_WINDOW_FRAMES, {});
        StageBackends backends;
        const auto pcm = decode_sfx_latents(model, sidecar, true, backends, latents, frames, VAE_KEEP_FRAMES,
                                            SFX_DECODE_WINDOW_FRAMES, {});
        check(backends.summary() == GPU_LABEL, "VAE: the whole decode ran on the generated model");
        const double c = cosine(pcm, reference);
        std::printf("VAE: waveform cosine %.6f with ggml\n", c);
        check(c >= VAE_COSINE, "VAE: the generated waveform matches ggml (>= 0.999)");
    }

    const auto after = sfx_vae_coreml_fit(gguf, options, GGML_BYTES, FREE_BYTES, GGML_BYTES);
    check(after.route == before.route && after.bytes == before.bytes && after.fits == before.fits,
          "VAE: fit is the same with the populated cache and its hint");

    // A new process's first request (here a new stage once the first one's
    // model is released) adopts the cached artifact and its warm hint before
    // deciding the bounded wait, so it waits for the cached load within its
    // ggml estimate instead of decoding on ggml.
    const std::string artifact = status_of(*stage)["path"];
    call = {};
    stage.reset();
    {
        const auto restarted = make_coreml_stage(GeneratedStage::sfx_vae, gguf, GgufSample(gguf), options,
                                                 vae_geometry(config), std::nullopt);
        const auto start = std::chrono::steady_clock::now();
        const StageCall first = restarted->acquire(nullptr, sfx_vae_acquire_budget(config.latent_frames()));
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::printf("VAE: the cached load was waited on for %.1f ms\n", ms);
        check(first.model && !first.pending && status_of(*restarted)["route"] == "cached",
              "VAE: a new stage's first request waits for the cached artifact's load (" +
                  status_of(*restarted).dump() + ")");
    }
    auto wait_call = options;
    wait_call.wait = CoremlOptions::Wait::call;
    const auto cached = make_coreml_stage(GeneratedStage::sfx_vae, gguf, GgufSample(gguf), wait_call,
                                          vae_geometry(config), std::nullopt);
    check(cached->acquire(nullptr).model != nullptr && status_of(*cached)["route"] == "cached",
          "VAE: a second slot reuses the cached artifact");
    stale_hints(cache);
    const auto stale = sfx_vae_coreml_fit(gguf, options, GGML_BYTES, FREE_BYTES, GGML_BYTES);
    check(stale.route == before.route && stale.bytes == before.bytes && stale.fits == before.fits,
          "VAE: fit is the same with a stale hint");

    check_vae_budgets(gguf, config, wait_call, before.bytes);
    check_adjacent_bundle(GeneratedStage::sfx_vae, gguf, artifact, vae_geometry(config), cache_root, "VAE",
                          sfx_vae_acquire_budget(config.latent_frames()));
    check_adjacent_vae_pricing(gguf, artifact, config, cache_root, before.bytes);
}

// ---- memory schedule -------------------------------------------------------

struct ScheduleCall {
    bool ok = false;
    std::string backend;
};

// A model the measured slot acquired, lent to one unit of the production
// path; the slot's handle keeps it alive.
class BorrowedModel final : public StageModel {
public:
    explicit BorrowedModel(StageModel & model) : m_(model) {}
    int window() const override { return m_.window(); }
    bool predict(const std::vector<float> & in, std::vector<float> & out) override { return m_.predict(in, out); }
    const char * label() const override { return m_.label(); }
    void retire() override { m_.retire(); }

private:
    StageModel & m_;
};

// The stage a schedule's production tokenizer runs through: each unit gets
// the model lent for it, or none (ggml).
class LentStage final : public CoremlStage {
public:
    std::shared_ptr<StageModel> lent;
    StageCall acquire(const std::atomic<bool> *, std::chrono::milliseconds) override {
        StageCall call;
        call.model = lent;
        return call;
    }
    bool strict() const override { return false; }
    bool routed() const override { return true; }
    bool ready() const override { return lent != nullptr; }
    std::string state() const override { return lent ? "ready" : "queued"; }
    std::string status() const override { return "{}"; }
    std::string construction_json() const override { return "{}"; }
    std::string prewarm(CoremlOptions::Prewarm, bool, const std::atomic<uint64_t> &) override { return "{}"; }
    bool wait(int64_t, const std::atomic<uint64_t> *) const override { return ready(); }
};

// The overlapped memory schedule of one stage: ggml calls on this thread
// while the stage's sidecar is generated, compiled, loaded and warmed in the
// background into a fresh cache (or, for an adjacent bundle, loaded and
// warmed), until SCHEDULE_COREML_CALLS calls have run on Core ML. One sampler
// thread reads the footprint and the slot state every millisecond. The units
// (cpu_and_gpu) do not include the Neural Engine, so there is no compiler
// reserve to check. 1.25 x every phase's measurement must stay within the
// template constant that charges it, and a failed probe or a call that failed
// or ran on another backend fails the run. `coreml_call` runs one unit on the
// model a stage acquisition returned.
template <class GgmlCall, class CoremlCall>
void memory_schedule(const char * name, GeneratedStage stage, const std::string & gguf, const std::string & model,
                     const fs::path & cache, const std::vector<int64_t> & geometry, GgmlCall ggml_call,
                     CoremlCall coreml_call) {
    using namespace qvac_coreml_memory;
    const bool prebuilt = model != gguf;
    const std::string chip = cpu_brand();
    std::printf("%s: memory schedule (%s, cache %s, host %s)\n", name, prebuilt ? "adjacent bundle" : "generated",
                cache.string().c_str(), chip.c_str());
    auto options = generated_options(cache);
    // Create the slot without queueing it. The first acquire starts work
    // after the sampler is running.
    options.prewarm = CoremlOptions::Prewarm::none;
    options.wait = CoremlOptions::Wait::none;
    // The charges are the template's, whichever route loads the model.
    const auto route = plan_generated_route(stage, gguf, generated_options(cache.parent_path() / "plan"));
    const auto planned = plan_generated_route(stage, model, options).route;
    if (route.route != "generate" || planned != (prebuilt ? "prebuilt" : "generate")) {
        check(false, std::string(name) + ": memory schedule: route " + planned + " (" + route.state + ")");
        return;
    }
    // The stage and its slot exist before the sampler starts reading them.
    const std::shared_ptr<CoremlStage> coreml =
        make_coreml_stage(stage, model, GgufSample(model), options, geometry, std::nullopt);

    // The baseline once the footprint settles under the ggml call
    // (settle_baseline); the slot does no work until the first acquire. A
    // VAE call takes about 5 s on the M2, so the wait may take 90 s here.
    settle_rule rule;
    rule.timeout = std::chrono::milliseconds(90000);
    std::string warm_backend;
    const settled_baseline settled = settle_baseline(
        [&] {
            const ScheduleCall call = ggml_call();
            warm_backend = call.backend;
            return classify_call(call.ok, call.backend, GGML_STAGE_BACKEND, "") == schedule_call::ggml;
        },
        rule);
    std::printf("  baseline: %s\n", settle_report(settled).c_str());
    if (settled.status == settle_status::unit_failed) {
        check(false, std::string(name) + ": memory schedule: the ggml warm-up call succeeds (" + warm_backend + ")");
        return;
    }
    if (settled.status == settle_status::never_settled) {
        check(false, std::string(name) + ": memory schedule: the footprint never settled (" + settle_report(settled) +
                         ")");
        return;
    }
    const uint64_t base = settled.base;
    const bool base_ok = settled.status == settle_status::settled;
    size_t footprint_failures = 0;
    std::vector<mem_sample> samples;
    samples.reserve(1 << 20);
    int ggml_calls = 0, coreml_calls = 0, bad_calls = 0;
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::atomic<bool> stop{false};
        std::thread sampler([&] {
            while (!stop.load()) {
                const mem_phase phase = mem_phase_of(coreml->state());
                uint64_t fp = 0;
                if (phys_footprint(fp)) {
                    samples.push_back({fp, phase});
                } else {
                    ++footprint_failures;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
        // Joins the sampler however this scope ends, a thrown call included.
        struct StopSampler {
            std::atomic<bool> & stop;
            std::thread & sampler;
            ~StopSampler() {
                stop.store(true);
                sampler.join();
            }
        } stop_sampler{stop, sampler};
        while (std::chrono::steady_clock::now() - t0 < SCHEDULE_LIMIT) {
            const StageCall acquired = coreml->acquire(nullptr);
            const ScheduleCall call = acquired.model ? coreml_call(*acquired.model) : ggml_call();
            const schedule_call k = classify_call(call.ok, call.backend, GGML_STAGE_BACKEND, GPU_LABEL);
            if (k == schedule_call::bad) {
                ++bad_calls;
                check(false, std::string(name) + ": memory schedule: every overlapped call succeeds on ggml or " +
                                 GPU_LABEL + " (" + (call.ok ? call.backend : "failed on " + call.backend) + ")");
                break;
            }
            if (k == schedule_call::ggml) {
                ++ggml_calls;
            } else if (++coreml_calls >= SCHEDULE_COREML_CALLS) {
                break;
            }
        }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  status: %s\n", coreml->status().c_str());

    const mem_breakdown b = mem_breakdown_of(samples, base);
    const mem_charges c{route.prepare_peak_bytes, route.load_peak_bytes, route.resident_bytes,
                        route.ane_compile_reserve_bytes, route.envelope_bytes};
    const uint64_t other_resident = route.resident_bytes - route.workspace_bytes;
    const uint64_t workspace = b.steady > other_resident ? b.steady - other_resident : 0;
    std::printf("  memory (MiB; each phase over the footprint just before it began, steady over the footprint just "
                "before the load, whole run over the warm ggml baseline %.1f; a phase needs x%.2f its "
                "measurement):\n"
                "    prepare    %7.1f  needs %7.1f  charged %7.1f  (generate %.1f, compile %.1f)\n"
                "    load+warm  %7.1f  needs %7.1f  charged %7.1f  (load %.1f, warm-up %.1f)\n"
                "    steady     %7.1f  needs %7.1f  charged %7.1f  (workspace %.1f, charged %.1f; over the baseline "
                "%.1f)\n"
                "    whole run  %7.1f  needs %7.1f  charged %7.1f  (the envelope: margined phases)\n",
                mib(base), MEASURED_MARGIN, mib(b.prepare), MEASURED_MARGIN * mib(b.prepare), mib(c.prepare),
                mib(b.generate), mib(b.compile), mib(b.load_warm), MEASURED_MARGIN * mib(b.load_warm), mib(c.load),
                mib(b.load), mib(b.warm), mib(b.steady), MEASURED_MARGIN * mib(b.steady), mib(c.resident),
                mib(workspace), mib(route.workspace_bytes), mib(b.steady_over_base), mib(b.total), mib(b.total),
                mib(c.envelope));
    std::printf("  memory report: {\"chip\":\"%s\",\"template\":\"%s\",\"route\":\"%s\",\"units\":\"%s\","
                "\"base\":%llu,\"settle_ms\":%lld,\"settle_calls\":%zu,\"prepare\":%llu,\"generate\":%llu,"
                "\"compile\":%llu,\"load_warm\":%llu,\"load\":%llu,"
                "\"warm\":%llu,\"steady\":%llu,\"steady_over_base\":%llu,\"workspace\":%llu,\"total\":%llu,"
                "\"samples\":%zu}\n",
                chip.c_str(), route.template_id.c_str(), prebuilt ? "prebuilt" : "generate",
                route.compute_units.c_str(), (unsigned long long) base, (long long) settled.waited.count(),
                settled.calls, (unsigned long long) b.prepare,
                (unsigned long long) b.generate, (unsigned long long) b.compile, (unsigned long long) b.load_warm,
                (unsigned long long) b.load, (unsigned long long) b.warm, (unsigned long long) b.steady,
                (unsigned long long) b.steady_over_base, (unsigned long long) workspace, (unsigned long long) b.total,
                samples.size());
    std::vector<std::string> problems = probe_failures(base_ok, footprint_failures, false, AneGrowth{});
    for (const std::string & f : mem_failures(b, 0, c)) {
        // An adjacent bundle is loaded, never generated or compiled.
        if (prebuilt && (f.find("slot generating") != std::string::npos ||
                         f.find("slot compiling") != std::string::npos))
            continue;
        problems.push_back(f);
    }
    for (const std::string & f : problems) check(false, std::string(name) + ": memory schedule: " + f);
    std::printf("%s: overlapped schedule: %d ggml + %d Core ML calls in %.1f s; footprint base %.1f MiB, peak +%.1f "
                "MiB (envelope %.1f MiB, units %s)\n",
                name, ggml_calls, coreml_calls, secs, mib(base), mib(b.total), mib(route.envelope_bytes),
                route.compute_units.c_str());
    check(coreml_calls >= SCHEDULE_COREML_CALLS && ggml_calls >= 1 && bad_calls == 0,
          std::string(name) + ": memory schedule: " + std::to_string(ggml_calls) + " ggml and " +
              std::to_string(coreml_calls) + " Core ML calls");
}

// A link to `gguf` with the artifact the generated schedule left in `cache`
// next to it: the adjacent-bundle route.
std::string adjacent_copy(GeneratedStage stage, const std::string & gguf, const fs::path & cache,
                          const fs::path & dir) {
    std::string artifact;
    for (const auto & e : fs::directory_iterator(cache / "qvac-coreml-v1" / "artifacts")) {
        if (fs::is_directory(e.path() / "model.mlmodelc")) artifact = (e.path() / "model.mlmodelc").string();
    }
    if (artifact.empty()) throw std::runtime_error("no generated artifact under " + cache.string());
    fs::create_directories(dir);
    const fs::path model = dir / fs::path(gguf).filename();
    fs::create_symlink(fs::absolute(gguf), model);
    fs::copy(artifact,
             stage == GeneratedStage::speech_tokenizer ? speech_tokenizer_sidecar_path(model.string())
                                                       : sfx_vae_sidecar_path(model.string()),
             fs::copy_options::recursive);
    return model.string();
}

// Both calls run the production full-segment path (log-mel, the encoder on
// ggml or on the measured slot's model, then the ggml quantizer over the
// pooled states), on one tokenizer, so the sampler sees the quantizer graph
// and the mel and pooled buffers beside the resident Core ML model. A Core ML
// call must report its backend and codes that agree with ggml.
void schedule_tokenizer(const std::string & gguf, const fs::path & cache) {
    auto off = generated_options(cache);
    off.use = CoremlOptions::Use::off;
    SpeechTokenizer tokenizer(gguf, backend(), THREADS, AttentionLayout::Automatic, off);
    auto lent = std::make_shared<LentStage>();
    tokenizer.attach_stage(lent);
    const auto & config = tokenizer.config();
    std::vector<float> audio((size_t) config.chunk_samples);
    for (size_t i = 0; i < audio.size(); ++i) audio[i] = 0.1f * std::sin(0.05f * (float) i);
    tokenizer.begin_run();
    const std::vector<int32_t> reference = tokenizer.encode(audio);
    const auto ggml_call = [&] {
        lent->lent.reset();
        tokenizer.begin_run();
        const bool ok = tokenizer.encode(audio).size() == reference.size();
        return ScheduleCall{ok, tokenizer.run_backend()};
    };
    const auto coreml_call = [&](StageModel & model) {
        lent->lent = std::make_shared<BorrowedModel>(model);
        tokenizer.begin_run();
        const std::vector<int32_t> codes = tokenizer.encode(audio);
        lent->lent.reset();
        const bool ok = codes.size() == reference.size() && code_agreement(codes, reference) >= CODE_AGREEMENT;
        return ScheduleCall{ok, tokenizer.run_backend()};
    };
    memory_schedule("tokenizer", GeneratedStage::speech_tokenizer, gguf, gguf, cache / "generated",
                    tokenizer_geometry(config), ggml_call, coreml_call);
    const std::string adjacent =
        adjacent_copy(GeneratedStage::speech_tokenizer, gguf, cache / "generated", cache / "adjacent");
    memory_schedule("tokenizer", GeneratedStage::speech_tokenizer, gguf, adjacent, cache / "adjacent-cache",
                    tokenizer_geometry(config), ggml_call, coreml_call);
}

void schedule_vae(const std::string & gguf, const fs::path & cache) {
    const SfxLayout layout{TablePlacement::Device, AttentionLayout::Automatic, WeightPacking::Plain};
    SfxModel model(gguf, backend(), THREADS, false, layout);
    const auto & config = model.config();
    const int frames = config.latent_frames();
    const auto latents = gaussian_noise((size_t) frames * config.vae.latent_dim, NOISE_SEED);
    const auto decode = [&](std::unique_ptr<SfxVaeSidecar> & sidecar) {
        StageBackends backends;
        const auto pcm = decode_sfx_latents(model, sidecar, false, backends, latents, frames, VAE_KEEP_FRAMES,
                                            SFX_DECODE_WINDOW_FRAMES, {});
        return ScheduleCall{!pcm.empty(), backends.summary()};
    };
    std::unique_ptr<SfxVaeSidecar> none;
    const auto ggml_call = [&] { return decode(none); };
    // One request holds one model for its whole decode, as the engine does.
    const auto coreml_call = [&](StageModel & held) {
        auto sidecar = sfx_vae_sidecar(std::make_shared<BorrowedModel>(held));
        return decode(sidecar);
    };
    memory_schedule("VAE", GeneratedStage::sfx_vae, gguf, gguf, cache / "generated", vae_geometry(config),
                    ggml_call, coreml_call);
    const std::string adjacent = adjacent_copy(GeneratedStage::sfx_vae, gguf, cache / "generated", cache / "adjacent");
    memory_schedule("VAE", GeneratedStage::sfx_vae, gguf, adjacent, cache / "adjacent-cache", vae_geometry(config),
                    ggml_call, coreml_call);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string tokenizer, vae, cache_dir, memory_dir;
    std::string wav = TTS_CPP_MOSS_TEST_WAV;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tokenizer" && i + 1 < argc) tokenizer = argv[++i];
        else if (a == "--vae" && i + 1 < argc) vae = argv[++i];
        else if (a == "--wav" && i + 1 < argc) wav = argv[++i];
        else if (a == "--cache-dir" && i + 1 < argc) cache_dir = argv[++i];
        else if (a == "--memory-schedule" && i + 1 < argc) memory_dir = argv[++i];
        else if (a == "--require-coreml") require_coreml = true;
        else if (a == "--cpu") on_gpu = false;
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
#ifndef TTS_CPP_USE_COREML
    std::printf("%s: built without TTS_CPP_COREML\n", require_coreml ? "FAIL" : "SKIP");
    return require_coreml ? 1 : SKIP;
#endif
    if (tokenizer.empty() && vae.empty()) {
        std::printf("%s: pass --tokenizer and/or --vae\n", require_coreml ? "FAIL" : "SKIP");
        return require_coreml ? 1 : SKIP;
    }
    if (cache_dir.empty() == memory_dir.empty()) {
        std::fprintf(stderr, "pass exactly one of --cache-dir and --memory-schedule\n");
        return 2;
    }
    unsetenv("MOSS_COREML_DISABLE");
    unsetenv("MOSS_COREML_STRICT");
    unsetenv("MOSS_COREML_COMPUTE_UNITS");
    unsetenv("QVAC_COREML_CACHE_DIR");
    const fs::path root = cache_dir.empty() ? fs::path(memory_dir) : fs::path(cache_dir);
    std::error_code ec;
    if (fs::exists(root) && !fs::is_empty(root, ec)) {
        std::fprintf(stderr, "%s must be empty: every stage is generated into a fresh cache\n", root.string().c_str());
        return 2;
    }
    bool ran = false;
    try {
        if (!tokenizer.empty() && generates(GeneratedStage::speech_tokenizer, tokenizer, "tokenizer")) {
            ran = true;
            if (memory_dir.empty()) {
                std::vector<float> audio;
                int rate = 0;
                if (!wav_load(wav, audio, rate)) throw std::runtime_error("cannot read " + wav);
                run_tokenizer(tokenizer, audio, root / "tokenizer");
            } else {
                schedule_tokenizer(tokenizer, root / "tokenizer");
            }
        }
        if (!vae.empty() && generates(GeneratedStage::sfx_vae, vae, "VAE")) {
            ran = true;
            if (memory_dir.empty()) {
                run_vae(vae, root / "vae");
            } else {
                schedule_vae(vae, root / "vae");
            }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    if (!ran && failures == 0) {
        std::printf("SKIP: no stage generates on this host\n");
        return SKIP;
    }
    std::printf(failures ? "moss generated Core ML: %d failure(s)\n" : "moss generated Core ML: OK\n", failures);
    return failures ? 1 : 0;
}
