// Chatterbox S3Gen Core ML sidecars generated from the GGUF.
//
//   test-chatterbox-coreml-generated --twin GGUF [--twin GGUF ...]
//       Fit's route and envelope for each GGUF (twins of the Chatterbox
//       templates' reference manifests: each matches one stage's template)
//       are the same on an empty cache directory, on one holding what a
//       generation leaves behind and with non-stale and stale warm hints at
//       the runtime's ids; the resident weight copies follow the prewarm
//       scope. On macOS 15.7 or later with the generator, every twin plans
//       the generated route and its charge is the template's.
//   test-chatterbox-coreml-generated --generated S3GEN.gguf [--t3 T3.gguf]
//       Every encoder, CFM and HiFT function generated from the GGUF alone
//       (no adjacent sidecar) into a fresh cache directory, with prewarm all
//       and wait construct (the time until all are ready is printed), then
//       each stage's parity against ggml on the generated sidecars: encoder
//       mu cosine > 0.9999, CFM mel > 0.999, HiFT waveform > 0.995 and all
//       three together mel > 0.999. With --t3 (the matching T3 GGUF), fit
//       near the budget: a budget only the ggml projection fits degrades to
//       ggml (an Engine built with it has no sidecar), one above both keeps
//       Core ML.
//   test-chatterbox-coreml-generated --memory-schedule DIR S3GEN.gguf [--prewarm all]
//       The overlapped memory schedule of the generated stages into the
//       empty cache directory DIR: S3Gen calls keep running on ggml while
//       the sidecars are generated, compiled, loaded and warmed in the
//       background, then on Core ML once ready. By default the calls need
//       three widths per stage (the resident cap) plus HiFT; --prewarm all
//       requests every function at construction. Each stage's prepare and
//       load-and-warm, the steady state and the whole run are held to the
//       templates' charges (memory_schedule.h), and one `memory report:`
//       JSON line records the measurements.
//
// The device modes report a skip (77) without Core ML, the generator or
// macOS 15.7.

#include "chatterbox_coreml.h"
#include "coreml_sidecar_path.h"
#include "npy.h"
#include "test_env_portable.h"
#include "tts-cpp/chatterbox/engine.h"
#include "tts-cpp/chatterbox/fit.h"
#include "tts-cpp/chatterbox/s3gen_pipeline.h"

#ifdef TTS_CPP_USE_COREML
#include "hints.h"
#include "memory_schedule.h"
#include "nlohmann/json.hpp"
#include "qvac_coreml/generation.h"
#include "qvac_coreml/manager.h"
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace cb = tts_cpp::chatterbox::detail;
namespace fs = std::filesystem;
using tts_cpp::CoremlOptions;

namespace {

constexpr int SKIP = 77;

int g_failures = 0;

void check(bool ok, const std::string & what) {
    std::fprintf(stderr, "  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void require(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error(what);
}

struct temp_dir {
    fs::path path;
    explicit temp_dir(const std::string & tag)
        : path(fs::path(test_tmpdir()) / ("chatterbox-generated-" + tag + "-" + test_process_tag())) {
        std::error_code error;
        fs::remove_all(path, error);
        fs::create_directories(path);
    }
    ~temp_dir() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

void unset_coreml_env() {
    unsetenv(cb::COREML_UNITS_ENV);
    unsetenv(cb::COREML_STRICT_ENV);
    unsetenv(cb::COREML_DISABLE_ENV);
    unsetenv("QVAC_COREML_CACHE_DIR");
}

// ------------------------------------------------------------- hermetic --

void check_template_ids() {
    check(cb::coreml_template_ids((int) cb::s3gen_stage::encoder) == std::vector<std::string>{"chatterbox-enc"},
          "encoder template");
    check(cb::coreml_template_ids((int) cb::s3gen_stage::cfm) ==
              std::vector<std::string>{"chatterbox-cfm-b1", "chatterbox-cfm-b2"},
          "CFM templates (Turbo batch 1, Multilingual batch 2)");
    check(cb::coreml_template_ids((int) cb::s3gen_stage::hift) ==
              std::vector<std::string>{"chatterbox-hift-w128", "chatterbox-mtl-hift-w128"},
          "HiFT templates (one per variant name)");
}

void check_weight_copies() {
    const int enc = (int) cb::s3gen_stage::encoder, cfm = (int) cb::s3gen_stage::cfm,
              hift = (int) cb::s3gen_stage::hift;
    check(cb::coreml_resident_weight_copies(enc, 7, false) == 1 && cb::coreml_resident_weight_copies(enc, 7, true) == 1,
          "the encoder's functions share one weight copy");
    check(cb::coreml_resident_weight_copies(hift, 1, true) == 1, "HiFT keeps one");
    check(cb::coreml_resident_weight_copies(cfm, 7, false) == cb::COREML_RESIDENT_CAP,
          "CFM keeps the resident cap's copies");
    check(cb::coreml_resident_weight_copies(cfm, 7, true) == 7, "CFM keeps every function's copy with prewarm all");
    check(cb::coreml_resident_weight_copies(cfm, 2, false) == 2, "CFM never more copies than functions");
    check(cb::coreml_resident_weight_copies(cfm, 0, true) == 0, "no function, no copy");
}

std::string describe(const cb::coreml_fit_route & r) {
    return r.route + "|" + std::to_string(r.envelope_bytes) + "|" + (r.validated ? "validated" : "unvalidated");
}

std::string describe(const std::vector<cb::coreml_stage_charge> & charges) {
    std::string out;
    for (const auto & c : charges) {
        out += c.route + ":" + c.reason + ":" + c.template_id + ":" + c.units + ":" + std::to_string(c.functions) +
               ":" + std::to_string(c.prepare_bytes) + ":" + std::to_string(c.load_bytes) + ":" +
               std::to_string(c.resident_bytes) + ":" + std::to_string(c.ane_reserve_bytes) + ";";
    }
    return out;
}

#ifdef TTS_CPP_USE_COREML
namespace pcm = QVAC_COREML_NS;

// A cache holding what a generation leaves behind for `template_id`: an
// artifact directory with a compiled-model placeholder, its memo and used
// marker, and a warm hint for every function at the runtime's id.
void populate_cache(const fs::path & cache, const std::string & template_id, const std::vector<std::string> & functions,
                    const std::string & units, bool stale) {
    const fs::path root = cache / "qvac-coreml-v1";
    const fs::path artifact = root / "artifacts" / (template_id + ".0123456789abcdef0123456789abcdef");
    fs::create_directories(artifact / "model.mlmodelc" / "weights");
    std::ofstream(artifact / "artifact.json") << "{\"schema\":1,\"template_id\":\"" << template_id << "\"}\n";
    fs::create_directories(root / "sources");
    std::ofstream(root / "sources" / (template_id + ".memo.json")) << "{}\n";
    fs::create_directories(root / "used");
    std::ofstream(root / "used" / "0123456789abcdef0123456789abcdef") << "";
    const auto m = pcm::Manager::instance();
    for (const std::string & function : functions) {
        const std::string path = pcm::detail::hint_path_for(cache.string(), m->host_id(),
                                                             (artifact / "model.mlmodelc").string(), function, units,
                                                             m->os_build());
        pcm::detail::HintRecord rec;
        rec.warm_load_ms = 150;
        rec.cold_load_ms = 25000;
        rec.last_ok = pcm::detail::iso8601_utc(pcm::detail::unix_now_s());
        if (stale) rec.stale_until_s = pcm::detail::unix_now_s() + 365LL * 24 * 3600;
        rec.artifact = (artifact / "model.mlmodelc").string();
        fs::create_directories(fs::path(path).parent_path());
        pcm::detail::write_hint(path, rec);
    }
}
#endif

// The generated route a twin of one template plans on this host: its stage
// generates on macOS 15.7+ with the generator, and fit's verdict never reads
// the cache.
void fit_stable(const std::string & twin) {
    std::fprintf(stderr, "fit stability: %s\n", twin.c_str());
    temp_dir scratch("fit");
    const fs::path cache = scratch.path / "cache";
    fs::create_directories(cache);
    CoremlOptions o;
    o.cache_dir = cache.string();
    const cb::coreml_fit_route empty = cb::coreml_route_for_fit(twin, o);
    const auto empty_charges = cb::coreml_stage_charges(twin, o);
    std::fprintf(stderr, "  route %s; stages %s\n", describe(empty).c_str(), describe(empty_charges).c_str());

    bool generated = false;
    for (const auto & c : empty_charges) generated = generated || c.route == "generate";
#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__)
    const auto manager = pcm::Manager::instance();
    const bool supported = pcm::generation::built() && pcm::os_at_least(manager->os_version(), 15, 7);
    if (supported) {
        check(generated && empty.route == "generate" && empty.validated && empty.envelope_bytes > 0,
              "a template twin plans the validated generated route: " + describe(empty));
    } else {
        check(!generated, "no generator or macOS before 15.7: nothing generates (" + describe(empty) + ")");
    }
    for (const auto & c : empty_charges) {
        if (c.route != "generate") continue;
        check(c.units == cb::COREML_DEFAULT_UNITS, "stage units " + c.units);
        // The envelope of one generated stage is its resident part plus its
        // own transient, with the template's margin.
        const uint64_t own = (uint64_t) std::ceil(
            (double) (c.resident_bytes + std::max(c.prepare_bytes, c.load_bytes)) * c.margin);
        check(own == empty.envelope_bytes, "the envelope is the stage's resident part plus its transient");
    }

    // A cache that holds this template's artifact and warm hints, non-stale
    // and then stale, leaves the route and the charge unchanged.
    for (const auto & c : empty_charges) {
        if (c.template_id.empty()) continue;
        std::vector<std::string> functions;
        if (c.stage == (int) cb::s3gen_stage::hift) {
            functions = {"main"};
        } else {
            for (int f : {512, 640, 768, 896, 1024, 1280, 1536}) {
                functions.push_back(c.stage == (int) cb::s3gen_stage::encoder ? "tokens_" + std::to_string(f / 2)
                                                                                : "frames_" + std::to_string(f));
            }
        }
        for (bool stale : {false, true}) {
            populate_cache(cache, c.template_id, functions, c.units, stale);
            check(describe(cb::coreml_route_for_fit(twin, o)) == describe(empty) &&
                      describe(cb::coreml_stage_charges(twin, o)) == describe(empty_charges),
                  std::string("route and charges unchanged with a generated artifact and ") +
                      (stale ? "stale" : "non-stale") + " hints of " + c.template_id);
        }
    }
#else
    check(!generated && empty.route == "none", "no Core ML in this build: route none (" + describe(empty) + ")");
#endif

    // prewarm all keeps every CFM function resident: one more weight copy
    // per function beyond the cap; the encoder and HiFT charge the same.
    CoremlOptions all = o;
    all.prewarm = CoremlOptions::Prewarm::all;
    const auto all_charges = cb::coreml_stage_charges(twin, all);
    for (size_t i = 0; i < all_charges.size() && i < empty_charges.size(); ++i) {
        const auto & capped = empty_charges[i];
        const auto & every = all_charges[i];
        if (capped.route != "generate") continue;
        if (capped.stage != (int) cb::s3gen_stage::cfm) {
            check(every.resident_bytes == capped.resident_bytes, "prewarm all: same resident charge for " +
                                                                     capped.template_id);
            continue;
        }
        const uint64_t extra = every.resident_bytes - capped.resident_bytes;
        const size_t more = capped.functions - cb::COREML_RESIDENT_CAP;
        check(every.resident_bytes > capped.resident_bytes && more > 0 && extra % more == 0,
              "prewarm all charges " + std::to_string(more) + " more CFM weight copies (" + std::to_string(extra) +
                  " bytes)");
    }

    // use = off: no route at all.
    CoremlOptions off = o;
    off.use = CoremlOptions::Use::off;
    check(cb::coreml_route_for_fit(twin, off).route == "none", "use = off plans nothing");
    // Without a cache directory nothing is generated.
    check(cb::coreml_route_for_fit(twin, CoremlOptions{}).route == "none", "no cache directory, no generated route");
}

int hermetic(const std::vector<std::string> & twins) {
    unset_coreml_env();
    check_template_ids();
    check_weight_copies();
    if (twins.empty()) {
        std::fprintf(stderr, "fit stability: no --twin given\n");
        ++g_failures;
    }
    for (const std::string & t : twins) fit_stable(t);
    if (g_failures) {
        std::fprintf(stderr, "test-chatterbox-coreml-generated: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test-chatterbox-coreml-generated: ok");
    return 0;
}

// ---------------------------------------------------------------- device --

#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__)
using Json = nlohmann::json;

// Skips (77) unless this build and host can generate the multifunction
// templates (macOS 15.7, the generator).
std::optional<int> skip_unless_generation() {
    if (!pcm::generation::built()) {
        std::puts("SKIP: built without the Core ML generator (TTS_CPP_COREML_GENERATE)");
        return SKIP;
    }
    if (!pcm::os_at_least(pcm::Manager::instance()->os_version(), 15, 7)) {
        std::puts("SKIP: generating the multifunction templates needs macOS 15.7");
        return SKIP;
    }
    return std::nullopt;
}

std::string host_chip() {
    char brand[128] = {};
    size_t size = sizeof(brand);
    return sysctlbyname("machdep.cpu.brand_string", brand, &size, nullptr, 0) == 0 ? std::string(brand) : "unknown";
}

double mib(uint64_t b) { return (double) b / (1024.0 * 1024.0); }

// A directory holding only a link to the GGUF (no adjacent sidecar).
std::string linked_gguf(const fs::path & dir, const std::string & gguf) {
    fs::create_directories(dir);
    const fs::path link = dir / fs::path(gguf).filename();
    fs::create_symlink(fs::absolute(gguf), link);
    return link.string();
}

struct run_result {
    std::vector<float> wav, mu, mel;
    std::string backend;
};

std::vector<float> load_npy(const std::string & path) {
    npy_array a = npy_load(path);
    const float * data = reinterpret_cast<const float *>(a.data.data());
    return std::vector<float>(data, data + a.n_elements());
}

run_result synthesize(const std::string & gguf, const std::vector<int32_t> & tokens, const fs::path & scratch,
                      bool disabled, int strict, const CoremlOptions & coreml = {}) {
    s3gen_synthesize_opts opts;
    opts.s3gen_gguf_path = gguf;
    opts.n_gpu_layers = 99;
    opts.seed = 42;
    opts.coreml_disabled = disabled;
    opts.coreml_strict = strict;
    opts.coreml = coreml;
    run_result r;
    opts.pcm_out = &r.wav;
    opts.s3gen_backend_out = &r.backend;
    opts.dump_mel_path = (scratch / "dump.npy").string();
    require(s3gen_synthesize_to_wav(tokens, opts) == 0, "s3gen_synthesize_to_wav failed");
    r.mu = load_npy((scratch / "dump_mu.npy").string());
    r.mel = load_npy((scratch / "dump.npy").string());
    return r;
}

double cosine(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size() && !a.empty(), "compared tensors differ in size");
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += (double) a[i] * b[i];
        aa += (double) a[i] * a[i];
        bb += (double) b[i] * b[i];
    }
    return ab / (std::sqrt(aa * bb) + 1e-30);
}

std::vector<int32_t> fixture_tokens(int count) {
    std::mt19937 rng(7);
    std::uniform_int_distribution<int32_t> token(0, 6560);
    std::vector<int32_t> tokens((size_t) count);
    for (auto & t : tokens) t = token(rng);
    return tokens;
}

const char * const STAGE_SUFFIX[cb::S3GEN_STAGES] = {cb::COREML_ENCODER_SUFFIX, cb::COREML_CFM_SUFFIX,
                                                     cb::COREML_HIFT_SUFFIX};

// A directory holding a link to the GGUF and, as the adjacent sidecars of the
// named stages, links to the generated artifacts.
std::string stage_dir(const fs::path & root, const std::string & gguf, const std::string artifacts[cb::S3GEN_STAGES],
                      const std::vector<int> & stages, const std::string & tag) {
    const std::string link = linked_gguf(root / tag, gguf);
    for (int s : stages) fs::create_directory_symlink(artifacts[s], cb::coreml_stage_path(link, STAGE_SUFFIX[s]));
    return link;
}

// Fit near the budget with the generated route: a budget between the ggml
// projection and the Core ML-inclusive one degrades to ggml (use = off, the
// ggml verdict), and an Engine constructed with that budget generates
// nothing; a budget above both keeps Core ML.
void near_budget(const std::string & t3, const std::string & s3gen, const fs::path & cache) {
    tts_cpp::chatterbox::FitOptions fit;
    fit.t3_gguf_path = t3;
    fit.s3gen_gguf_path = s3gen;
    fit.n_gpu_layers = 99;
    fit.coreml.cache_dir = cache.string();
    const tts_cpp::FitResult plain = tts_cpp::chatterbox::fit_params(fit);
    std::printf("[fit] %s route=%s envelope=%.1f MiB validated=%d\n", plain.reason.c_str(), plain.coreml.route.c_str(),
                mib(plain.coreml.bytes), plain.coreml.validated ? 1 : 0);
    require(plain.coreml.route == "generate" && plain.coreml.bytes > 0 && plain.coreml.validated,
            "fit charges the validated generated envelope");
    uint64_t required = plain.device.total_bytes + fit.margin_bytes;
    if (plain.device_shares_host_memory) required += plain.host_bytes;
    require(required + plain.coreml.bytes <= plain.device_free_bytes, "this host fits the Core ML-inclusive projection");
    fit.coreml.memory_budget_bytes = (int64_t) (required + plain.coreml.bytes / 2);
    const tts_cpp::FitResult near = tts_cpp::chatterbox::fit_params(fit);
    std::printf("[fit] budget %.1f MiB: %s, disabled_reason=%s\n", mib((uint64_t) *fit.coreml.memory_budget_bytes),
                near.reason.c_str(), near.coreml.disabled_reason.c_str());
    require(near.fits && near.coreml.disabled_reason == "memory" && near.coreml.ggml_only_fits && !near.coreml.fits,
            "a budget only the ggml projection fits degrades to ggml");
    fit.coreml.memory_budget_bytes = (int64_t) (required + plain.coreml.bytes + (64ull << 20));
    const tts_cpp::FitResult roomy = tts_cpp::chatterbox::fit_params(fit);
    require(roomy.fits && roomy.coreml.disabled_reason.empty() && roomy.coreml.fits,
            "a budget above the Core ML-inclusive projection keeps Core ML");

    tts_cpp::chatterbox::EngineOptions e;
    e.t3_gguf_path = t3;
    e.s3gen_gguf_path = s3gen;
    e.n_gpu_layers = 99;
    e.coreml.cache_dir = cache.string();
    e.coreml.memory_budget_bytes = (int64_t) (required + plain.coreml.bytes / 2);
    {
        tts_cpp::chatterbox::Engine engine(e);
        const Json status = Json::parse(engine.coreml_status());
        std::printf("[fit] near-budget Engine status: %s\n", status.dump().c_str());
        require(!status.contains("stages") || status.at("stages").empty(), "the degraded Engine has no sidecar slots");
    }
    s3gen_unload();
}

int generated_fixture(const std::string & gguf, const std::string & t3) {
    if (auto skip = skip_unless_generation()) return *skip;
    unset_coreml_env();
    temp_dir root("stages");
    const std::string source = linked_gguf(root.path / "source", gguf);
    const fs::path cache = root.path / "cache";
    const std::vector<int32_t> tokens = fixture_tokens(90);

    // The ggml reference; it also loads the S3Gen weights, the file a
    // generated sidecar is made from.
    const run_result ref = synthesize(source, tokens, root.path / "source", true, -1);
    require(ref.backend == cb::GGML_STAGE_BACKEND, "ggml reference reports ggml");

    CoremlOptions o;
    o.cache_dir = cache.string();
    o.prewarm = CoremlOptions::Prewarm::all;
    o.wait = CoremlOptions::Wait::construct;
    const cb::coreml_fit_route route = cb::coreml_route_for_fit(source, o);
    std::printf("[generate] fit route %s, envelope %.1f MiB%s\n", route.route.c_str(), mib(route.envelope_bytes),
                route.validated ? " (validated)" : "");
    require(route.route == "generate", "every stage of the GGUF plans the generated route");
    const auto t0 = std::chrono::steady_clock::now();
    auto set = cb::s3gen_sidecars::create(source, o);
    require(set != nullptr, "a sidecar set for the generated route");
    set->start_construction();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const Json status = Json::parse(set->status_json());
    std::string artifacts[cb::S3GEN_STAGES];
    int ready = 0, slots = 0;
    for (const Json & st : status.at("stages")) {
        ++slots;
        const std::string stage = st.at("stage").get<std::string>();
        const std::string state = st.at("state").get<std::string>();
        require(st.at("route").get<std::string>() == "generated" || st.at("route").get<std::string>() == "cached",
                "status route of " + stage + " " + st.dump());
        if (state != "ready") continue;
        ++ready;
        for (int s = 0; s < cb::S3GEN_STAGES; ++s) {
            if (stage == cb::to_string((cb::s3gen_stage) s) && st.at("path").is_string()) {
                artifacts[s] = st.at("path").get<std::string>();
            }
        }
    }
    std::printf("[generate] %d of %d functions ready %.1f s after construction (prewarm all, wait construct)\n", ready,
                slots, secs);
    std::printf("  construction: %s\n", set->construction_json().c_str());
    require(slots == 15 && ready == slots, "all 15 functions generated, compiled and loaded");
    for (int s = 0; s < cb::S3GEN_STAGES; ++s) {
        require(!artifacts[s].empty() && fs::exists(fs::path(artifacts[s]) / "weights" / "weight.bin"),
                std::string("the generated ") + cb::to_string((cb::s3gen_stage) s) + " artifact");
        std::printf("  %s: %s\n", cb::to_string((cb::s3gen_stage) s), artifacts[s].c_str());
    }
    set.reset();

    // Each stage alone on its generated sidecar, then all three.
    auto stage = [&](int s, const char * tag) {
        const std::string g = stage_dir(root.path, gguf, artifacts, {s}, tag);
        return synthesize(g, tokens, fs::path(g).parent_path(), false, 1);
    };
    const run_result enc = stage((int) cb::s3gen_stage::encoder, "encoder");
    const double enc_cos = cosine(enc.mu, ref.mu);
    std::printf("[encoder] backend=%s mu cosine=%.6f\n", enc.backend.c_str(), enc_cos);
    require(enc.backend == cb::MIXED_STAGE_BACKEND && enc_cos > 0.9999, "encoder parity");
    const run_result cfm = stage((int) cb::s3gen_stage::cfm, "cfm");
    const double cfm_cos = cosine(cfm.mel, ref.mel);
    std::printf("[cfm] mel cosine=%.6f\n", cfm_cos);
    require(cosine(cfm.mu, ref.mu) > 0.999999 && cfm_cos > 0.999, "CFM parity");
    const run_result hift = stage((int) cb::s3gen_stage::hift, "hift");
    const double hift_cos = cosine(hift.wav, ref.wav);
    std::printf("[hift] waveform cosine=%.6f\n", hift_cos);
    require(cosine(hift.mel, ref.mel) > 0.999999 && hift_cos > 0.995, "HiFT parity");
    const std::string all_gguf = stage_dir(root.path, gguf, artifacts, {0, 1, 2}, "all");
    const run_result all = synthesize(all_gguf, tokens, fs::path(all_gguf).parent_path(), false, 1);
    const double all_cos = cosine(all.mel, ref.mel);
    std::printf("[all] backend=%s mel cosine=%.6f waveform cosine=%.6f\n", all.backend.c_str(), all_cos,
                cosine(all.wav, ref.wav));
    require(all.backend == "coreml-ane" && all_cos > 0.999 && all.wav.size() == ref.wav.size(), "all stages");
    s3gen_unload();
    if (!t3.empty()) near_budget(t3, source, root.path / "budget-cache");
    std::puts("test-chatterbox-coreml-generated --generated: ok");
    return 0;
}

// ------------------------------------------------------- memory schedule --

namespace qm = qvac_coreml_memory;

struct slot_view {
    int stage = -1;
    std::string function, state;
};

std::vector<slot_view> slots_of(const cb::s3gen_sidecars * set) {
    std::vector<slot_view> out;
    if (set == nullptr) return out;
    const Json st = Json::parse(set->status_json());
    for (const Json & s : st.at("stages")) {
        slot_view v;
        const std::string stage = s.at("stage").get<std::string>();
        for (int i = 0; i < cb::S3GEN_STAGES; ++i) {
            if (stage == cb::to_string((cb::s3gen_stage) i)) v.stage = i;
        }
        v.function = s.at("function").get<std::string>();
        v.state = s.at("state").get<std::string>();
        out.push_back(std::move(v));
    }
    return out;
}

bool active(const std::string & state) {
    const qm::mem_phase p = qm::mem_phase_of(state);
    return p != qm::mem_phase::ggml && p != qm::mem_phase::ready;
}

// One footprint sample: the phase of each stage (the state of its slot that
// runs a Core ML job, ready once every function the schedule needs from it is
// ready, else ggml), of the whole set, and which slot ran a job.
struct schedule_sample {
    uint64_t footprint = 0;
    qm::mem_phase stage[cb::S3GEN_STAGES] = {qm::mem_phase::ggml, qm::mem_phase::ggml, qm::mem_phase::ggml};
    qm::mem_phase all = qm::mem_phase::ggml;
    std::string job;  // "<stage>/<function>" of the slot in a Core ML job, or ""
};

// The breakdown of one stage (or, with stage < 0, the whole set). A new job
// (another function) starts a new phase from the footprint before it, so two
// loads in a row are each measured from their own start.
qm::mem_breakdown breakdown(const std::vector<schedule_sample> & samples, uint64_t base, int stage) {
    std::vector<qm::mem_sample> seq;
    seq.reserve(samples.size() + 64);
    std::string last_job;
    uint64_t prev = base;
    for (const schedule_sample & s : samples) {
        const qm::mem_phase p = stage < 0 ? s.all : s.stage[stage];
        if (!s.job.empty() && s.job != last_job && !last_job.empty()) seq.push_back({prev, qm::mem_phase::ggml});
        if (!s.job.empty()) last_job = s.job;
        seq.push_back({s.footprint, p});
        prev = s.footprint;
    }
    return qm::mem_breakdown_of(seq, base);
}

int memory_schedule(const std::string & gguf, const fs::path & cache, bool prewarm_all) {
    if (auto skip = skip_unless_generation()) return *skip;
    unset_coreml_env();
    std::error_code ec;
    require(!fs::exists(cache) || fs::is_empty(cache, ec), "the memory schedule needs an empty cache directory");
    fs::create_directories(cache);
    temp_dir root("memory");
    const std::string source = linked_gguf(root.path / "source", gguf);
    const cb::s3gen_gguf_facts facts = cb::s3gen_read_facts(source);

    CoremlOptions o;
    o.cache_dir = cache.string();
    o.prewarm = prewarm_all ? CoremlOptions::Prewarm::all : CoremlOptions::Prewarm::predicted;
    const auto charges = cb::coreml_stage_charges(source, o);
    const cb::coreml_fit_route route = cb::coreml_route_for_fit(source, o);
    require(route.route == "generate" && charges.size() == cb::S3GEN_STAGES, "every stage generates");
    for (const auto & c : charges) require(c.route == "generate", "stage " + std::to_string(c.stage) + " generates");

    // Speech tokens of a call that needs `frames` CFM frames with the
    // built-in voice: the widths 512, 640 and 768 (three per stage, the
    // resident cap) unless every function is requested.
    auto speech_tokens_for = [&](int frames) {
        return std::max(1, frames / facts.token_mel_ratio - facts.builtin_prompt_tokens - cb::S3GEN_LOOKAHEAD_TOKENS);
    };
    const int widths[] = {512, 640, 768};
    std::vector<std::vector<int32_t>> calls;
    for (int f : widths) calls.push_back(fixture_tokens(speech_tokens_for(f)));
    // Functions the schedule waits for: per stage, those widths (HiFT's
    // one), or every function with prewarm all.
    std::map<std::string, bool> needed;
    for (int f : widths) {
        needed["encoder/tokens_" + std::to_string(f / facts.token_mel_ratio)] = true;
        needed["cfm/frames_" + std::to_string(f)] = true;
    }
    needed["hift/main"] = true;

    // The ggml S3Gen loaded and its arenas warmed before the baseline, on
    // the call shapes the schedule runs.
    for (const auto & t : calls) synthesize(source, t, root.path / "source", true, -1);

    auto set = cb::s3gen_sidecars::get(source, o);
    require(set != nullptr, "the shared sidecar set");
    std::atomic<bool> stop{false};
    std::atomic<int> steady_samples{0};
    auto phases = [&](schedule_sample & s) {
        const auto slots = slots_of(set.get());
        bool every_ready[cb::S3GEN_STAGES] = {true, true, true};
        bool all_ready = true;
        for (const slot_view & v : slots) {
            if (v.stage < 0) continue;
            const std::string key = std::string(cb::to_string((cb::s3gen_stage) v.stage)) + "/" + v.function;
            if (active(v.state)) {
                s.stage[v.stage] = qm::mem_phase_of(v.state);
                s.all = qm::mem_phase_of(v.state);
                s.job = key;
            }
            if ((prewarm_all || needed.count(key)) && v.state != "ready") {
                every_ready[v.stage] = false;
                all_ready = false;
            }
        }
        for (int i = 0; i < cb::S3GEN_STAGES; ++i) {
            if (s.stage[i] == qm::mem_phase::ggml && every_ready[i]) s.stage[i] = qm::mem_phase::ready;
        }
        if (s.job.empty() && all_ready) s.all = qm::mem_phase::ready;
    };
    std::vector<schedule_sample> samples;
    samples.reserve(1 << 18);
    size_t footprint_failures = 0;
    std::vector<qm::AneSample> ane_samples[cb::S3GEN_STAGES];
    uint64_t base = 0;
    const bool base_ok = qm::phys_footprint(base);
    std::thread sampler([&] {
        while (!stop.load()) {
            schedule_sample s;
            phases(s);
            if (qm::phys_footprint(s.footprint)) {
                if (s.all == qm::mem_phase::ready) ++steady_samples;
                samples.push_back(std::move(s));
            } else {
                ++footprint_failures;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
    std::thread ane_sampler([&] {
        while (!stop.load()) {
            // Each query is bracketed by two reads of the stages' phases and
            // counts for a stage only when both say it was (or was not)
            // loading that stage.
            schedule_sample before, after;
            phases(before);
            qm::AneSample a;
            a.ok = qm::ane_compiler_rss(a.rss);
            phases(after);
            for (int i = 0; i < cb::S3GEN_STAGES; ++i) {
                if (const std::optional<bool> loading = qm::ane_query_loading(before.stage[i], after.stage[i])) {
                    qm::AneSample x = a;
                    x.loading = *loading;
                    ane_samples[i].push_back(x);
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    });

    const auto t0 = std::chrono::steady_clock::now();
    if (prewarm_all) set->start_construction();
    int ggml_calls = 0, coreml_calls = 0, bad_calls = 0;
    size_t next = 0;
    while (std::chrono::steady_clock::now() - t0 < std::chrono::minutes(prewarm_all ? 30 : 12)) {
        const auto & t = calls[next++ % calls.size()];
        const fs::path scratch = root.path / "source";
        std::string backend;
        bool ok = true;
        try {
            backend = synthesize(source, t, scratch, false, -1, o).backend;
        } catch (const std::exception &) {
            ok = false;
        }
        const qm::schedule_call k = qm::classify_call(ok, backend, cb::GGML_STAGE_BACKEND, "coreml-ane");
        if (k == qm::schedule_call::coreml) ++coreml_calls;
        else if (k == qm::schedule_call::ggml || (ok && backend == cb::MIXED_STAGE_BACKEND)) ++ggml_calls;
        else ++bad_calls;
        if (coreml_calls >= 3 && steady_samples.load() >= 100) break;
    }
    std::printf("  status: %s\n", set->status_json().c_str());
    stop.store(true);
    sampler.join();
    ane_sampler.join();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    set.reset();
    cb::s3gen_sidecars::release_all();

    const qm::mem_breakdown whole = breakdown(samples, base, -1);
    uint64_t resident = 0;
    std::vector<std::string> failures;
    std::printf("  memory (MiB; each stage's phase over the footprint just before it began, steady with every needed "
                "function ready over the footprint just before the first load, whole run over the warm ggml "
                "baseline %.1f; prewarm %s):\n",
                mib(base), prewarm_all ? "all" : "predicted (three widths per stage)");
    std::string report = "{\"chip\":\"" + host_chip() + "\",\"prewarm\":\"" + (prewarm_all ? "all" : "predicted") +
                         "\",\"base\":" + std::to_string(base);
    for (const auto & c : charges) {
        const qm::mem_breakdown b = breakdown(samples, base, c.stage);
        const qm::AneGrowth ane = qm::ane_compiler_growth(ane_samples[c.stage]);
        resident += c.resident_bytes;
        const char * name = cb::to_string((cb::s3gen_stage) c.stage);
        std::printf("    %-7s %-24s prepare %7.1f charged %7.1f  load+warm %7.1f charged %7.1f  (generate %.1f, "
                    "compile %.1f, load %.1f, warm %.1f)  ANECompilerService peak %.1f (growth %.1f over %.1f, %s) "
                    "reserve %.1f\n",
                    name, c.template_id.c_str(), mib(b.prepare), mib(c.prepare_bytes), mib(b.load_warm),
                    mib(c.load_bytes), mib(b.generate), mib(b.compile), mib(b.load), mib(b.warm), mib(ane.peak),
                    mib(ane.growth), mib(ane.before), qm::ane_baseline_name(qm::ane_compiler_baseline(ane)),
                    mib(c.ane_reserve_bytes));
        qm::mem_charges charged;
        charged.prepare = c.prepare_bytes;
        charged.load = c.load_bytes;
        charged.resident = UINT64_MAX;  // the stages' resident parts are held together below
        charged.envelope = UINT64_MAX;
        charged.ane_reserve = c.ane_reserve_bytes;
        for (const std::string & f : qm::mem_failures(b, ane.peak, charged)) failures.push_back(std::string(name) + ": " + f);
        for (const std::string & f : qm::probe_failures(base_ok, 0, true, ane)) failures.push_back(std::string(name) + ": " + f);
        report += std::string(",\"") + name + "_prepare\":" + std::to_string(b.prepare) + ",\"" + name +
                  "_load_warm\":" + std::to_string(b.load_warm) + ",\"" + name +
                  "_ane_compiler_peak\":" + std::to_string(ane.peak) + ",\"" + name +
                  "_ane_compiler_growth\":" + std::to_string(ane.growth) + ",\"" + name +
                  "_ane_compiler_before_load\":" + std::to_string(ane.before) + ",\"" + name +
                  "_ane_compiler_baseline\":\"" + qm::ane_baseline_name(qm::ane_compiler_baseline(ane)) + "\"";
    }
    std::printf("    steady  %7.1f  charged %7.1f (every stage's resident part)\n", mib(whole.steady), mib(resident));
    std::printf("    whole   %7.1f  charged %7.1f (envelope)\n", mib(whole.total), mib(route.envelope_bytes));
    qm::mem_charges together;
    together.prepare = UINT64_MAX;
    together.load = UINT64_MAX;
    together.resident = resident;
    together.envelope = route.envelope_bytes;
    for (const std::string & f : qm::mem_failures(whole, 0, together)) failures.push_back("all stages: " + f);
    if (footprint_failures > 0) failures.push_back(std::to_string(footprint_failures) + " footprint probe(s) failed");
    if (coreml_calls < 3 || ggml_calls < 1 || bad_calls > 0) {
        failures.push_back("expected ggml calls while pending, then at least 3 Core ML calls and no failed call (got " +
                           std::to_string(ggml_calls) + ", " + std::to_string(coreml_calls) + " and " +
                           std::to_string(bad_calls) + ")");
    }
    report += ",\"steady\":" + std::to_string(whole.steady) + ",\"total\":" + std::to_string(whole.total) +
              ",\"samples\":" + std::to_string(samples.size()) + ",\"ggml_calls\":" + std::to_string(ggml_calls) +
              ",\"coreml_calls\":" + std::to_string(coreml_calls) + ",\"seconds\":" + std::to_string(secs) + "}";
    std::printf("  memory report: %s\n", report.c_str());
    for (const auto & f : failures) std::printf("  [FAIL] memory schedule: %s\n", f.c_str());
    s3gen_unload();
    require(failures.empty(), "memory schedule: a phase exceeded its charge or was not measured");
    std::puts("test-chatterbox-coreml-generated --memory-schedule: ok");
    return 0;
}
#endif

} // namespace

int main(int argc, char ** argv) {
    try {
        std::vector<std::string> twins;
        std::string generated, t3, memory_dir, memory_gguf;
        bool prewarm_all = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--twin" && i + 1 < argc) twins.push_back(argv[++i]);
            else if (a == "--generated" && i + 1 < argc) generated = argv[++i];
            else if (a == "--t3" && i + 1 < argc) t3 = argv[++i];
            else if (a == "--memory-schedule" && i + 2 < argc) {
                memory_dir = argv[++i];
                memory_gguf = argv[++i];
            } else if (a == "--prewarm" && i + 1 < argc) {
                prewarm_all = std::string(argv[++i]) == "all";
            } else {
                throw std::runtime_error("unknown argument " + a);
            }
        }
        if (!generated.empty() || !memory_dir.empty()) {
#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__)
            return generated.empty() ? memory_schedule(memory_gguf, memory_dir, prewarm_all)
                                     : generated_fixture(generated, t3);
#else
            std::puts("SKIP: built without TTS_CPP_COREML");
            return SKIP;
#endif
        }
        return hermetic(twins);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-chatterbox-coreml-generated: FAIL: %s\n", e.what());
        return 1;
    }
}
