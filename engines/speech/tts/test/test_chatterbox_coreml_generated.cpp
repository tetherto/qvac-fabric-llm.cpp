// Chatterbox S3Gen Core ML sidecars generated from the GGUF.
//
//   test-chatterbox-coreml-generated --twin GGUF [--twin GGUF ...]
//       Fit's route and envelope for each GGUF (twins of the Chatterbox
//       templates' reference manifests: each matches one stage's template)
//       are the same on an empty cache directory, after a real publication
//       of the template's artifact (the generator with the compile step
//       replaced; the runtime's lookup finds it) and with fresh and stale
//       warm hints at the runtime's ids; the resident weight copies follow
//       the prewarm scope and CFM charges its rollback copy. On macOS 15.7
//       or later with the generator, every twin plans the generated route
//       and its charge is the template's. Also, without the Neural Engine:
//       a new set on such a cache lists the three most recent hinted widths
//       in its construction group; a stage suppressed for its compute units
//       (or the OS) reports why; every template's OS floor is 15.7; the
//       encoder matches only the reference layer-norm epsilon; a set is
//       bound to the S3Gen load (a failed load ends its construction, a
//       retargeted symlink keeps the loaded file for generation and the
//       template match, replaced weights make a new shared set, a refused
//       match is planned again once a matching GGUF is loaded, a plan made
//       before its path was reloaded from other weights runs its generated
//       stages on ggml); a resource load failure keeps the artifact; a
//       slot's first demand adopts its cached artifact; the status follows
//       the 15.7 floor; and fit's JSON leaves unassessed verdicts null.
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
//   test-chatterbox-coreml-generated --degrade-budget S3GEN.gguf (--t3 T3.gguf | --tokens FILE) [--cache-dir DIR]
//       Prints "budget_mib=N", halfway between fit's ggml projection and the
//       Core ML-inclusive one (with T3, or the one S3Gen call on the speech
//       tokens in FILE), after checking that it degrades and that a budget
//       above both does not: the budget CI gives tts-cli.
//   test-chatterbox-coreml-generated --warm-calls S3GEN.gguf --cache-dir DIR [--calls N] [--speech-tokens T]
//                                    [--ignore-prebuilt]
//       In-memory-ready timing: every function of the GGUF's route ready
//       (prewarm all, wait construct), then a warm-up and N timed S3Gen calls
//       in this process, each printing its stages' times and backends.
//
// The device modes report a skip (77) without Core ML, the generator or
// macOS 15.7.

#include "chatterbox_cli_coreml.h"
#include "chatterbox_coreml.h"
#include "chatterbox_fit_internal.h"
#include "coreml_sidecar_path.h"
#include "ggml.h"
#include "gguf.h"
#include "npy.h"
#include "test_env_portable.h"
#include "tts-cpp/chatterbox/engine.h"
#include "tts-cpp/chatterbox/fit.h"
#include "tts-cpp/chatterbox/s3gen_pipeline.h"

#ifdef TTS_CPP_USE_COREML
#include "hints.h"
#include "memory_schedule.h"
#include "nlohmann/json.hpp"
#include "moss/coreml/runner.h"
#include "qvac_coreml/generation.h"
#include "qvac_coreml/manager.h"
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__)
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/wait.h>

#include <cerrno>
#include <new>

extern char ** environ;

// Allocation failure on demand: while t_out_of_memory is set, operator new on
// this thread throws std::bad_alloc (unwind_oom_child). The replacement serves
// the whole binary, the statically linked library included; otherwise it is
// malloc, like the default.
namespace {
thread_local bool t_out_of_memory = false;
}  // namespace

void * operator new(std::size_t n) {
    if (t_out_of_memory) throw std::bad_alloc();
    if (void * p = std::malloc(n == 0 ? 1 : n)) return p;
    throw std::bad_alloc();
}
void * operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, std::size_t) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t) noexcept { std::free(p); }
#endif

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

struct quiet_context : pcm::PrepareContext {
    void phase(pcm::PreparePhase) override {}
    bool abandoned() const override { return false; }
};

// The compile step of a hermetic generation: the compiled bundle's files
// without the Core ML compiler (the generated program and weights are real).
std::string fake_compile(const std::string & package, const std::string & out) {
    std::error_code ec;
    fs::create_directories(fs::path(out) / "weights", ec);
    fs::copy_file(fs::path(package) / "Data/com.apple.CoreML/weights/weight.bin", fs::path(out) / "weights/weight.bin",
                  ec);
    if (ec) return ec.message();
    std::ofstream(fs::path(out) / "model.mil") << "hermetic program\n";
    std::ofstream(fs::path(out) / "coremldata.bin") << "hermetic\n";
    return {};
}

// Records `gguf` as the file this process streamed its S3Gen weights from,
// as the S3Gen loader does.
void mark_loaded(const std::string & gguf) {
    const auto before = cb::coreml_s3gen_source_before(gguf);
    const int fd = ::open(gguf.c_str(), O_RDONLY);
    require(fd >= 0, "open " + gguf);
    cb::coreml_s3gen_source_loaded(before, fd);
    ::close(fd);
}

pcm::Resolved resolved_for(const fs::path & cache) {
    pcm::Options ro;
    ro.cache_dir = cache.string();
    return pcm::resolve_coreml(ro, cb::COREML_ENV_PREFIX);
}

// What a generation of `template_id` from `gguf` publishes in `cache`: the
// real pipeline (memo, digest, generated program and weights, publication)
// with the compile step replaced.
struct primed {
    pcm::PrepareRequest request;
    std::string artifact;  // .../model.mlmodelc
    std::vector<std::string> functions;
};

std::optional<primed> prime_cache(const std::string & gguf, const std::string & template_id, const fs::path & cache) {
    if (!pcm::generation::built()) return std::nullopt;
    const pcm::Resolved r = resolved_for(cache);
    for (pcm::generation::Candidate & c : pcm::generation::probe({template_id}, gguf, r)) {
        if (!c.available || !c.matched) continue;
        pcm::SourceStat source;
        require(pcm::generation::source_stat(gguf, source), "source identity of " + gguf);
        primed p;
        p.request = pcm::generation::prepare_request(c, source, r);
        p.functions = c.functions;
        quiet_context ctx;
        pcm::generation::set_compile_override(&fake_compile);
        const pcm::PrepareResult res = pcm::generation::prepare(p.request, ctx);
        pcm::generation::set_compile_override(nullptr);
        require(res.error.ok() && !res.artifact_path.empty(),
                "hermetic generation of " + template_id + ": " + res.error.message);
        p.artifact = res.artifact_path;
        return p;
    }
    return std::nullopt;
}

// Writes the warm hint the runtime reads for `function` of the published
// artifact, with the given file time (most recent first in the minimal set).
void write_runtime_hint(const fs::path & cache, const primed & p, const std::string & function,
                        const std::string & units, bool stale, int age_s) {
    const auto m = pcm::Manager::instance();
    const std::string path =
        pcm::detail::hint_path_for(cache.string(), m->host_id(), p.artifact, function, units, m->os_build());
    pcm::detail::HintRecord rec;
    rec.warm_load_ms = 150;
    rec.cold_load_ms = 25000;
    rec.last_ok = pcm::detail::iso8601_utc(pcm::detail::unix_now_s());
    if (stale) rec.stale_until_s = pcm::detail::unix_now_s() + 365LL * 24 * 3600;
    rec.artifact = fs::canonical(p.artifact).string();
    fs::create_directories(fs::path(path).parent_path());
    require(pcm::detail::write_hint(path, rec), "write hint " + path);
    fs::last_write_time(path, fs::file_time_type::clock::now() - std::chrono::seconds(age_s));
}
#endif

// The generated route a twin of one template plans on this host: its stage
// generates on macOS 15.7+ with the generator, and fit's verdict never reads
// the cache: it is the same before the template's artifact is published,
// after a real publication (the runtime's lookup finds it), and with fresh
// and stale warm hints at the runtime's ids for each of its functions.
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

    // The template's artifact really published in the cache (the runtime's
    // lookup finds it), then its warm hints, fresh and then stale: the route
    // and the charge never change.
    for (const auto & c : empty_charges) {
        if (c.template_id.empty()) continue;
        const std::optional<primed> p = prime_cache(twin, c.template_id, cache);
        if (!p) {
            check(c.route != "generate", "a matched template generates hermetically: " + c.template_id);
            continue;
        }
        pcm::PrepareResult hit;
        check(pcm::generation::lookup(p->request, hit) && hit.artifact_path == p->artifact,
              "the runtime's cache lookup finds the published " + c.template_id);
        check(describe(cb::coreml_route_for_fit(twin, o)) == describe(empty) &&
                  describe(cb::coreml_stage_charges(twin, o)) == describe(empty_charges),
              "route and charges unchanged after publishing " + c.template_id);
        for (bool stale : {false, true}) {
            for (const std::string & f : p->functions) write_runtime_hint(cache, *p, f, c.units, stale, 1);
            check(describe(cb::coreml_route_for_fit(twin, o)) == describe(empty) &&
                      describe(cb::coreml_stage_charges(twin, o)) == describe(empty_charges),
                  std::string("route and charges unchanged with ") + (stale ? "stale" : "fresh") +
                      " hints of every function of " + c.template_id);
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

#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__)
using Json = nlohmann::json;

std::vector<std::string> group_functions(const std::string & group_json, const std::string & stage) {
    std::vector<std::string> out;
    const Json group = Json::parse(group_json);  // named: the loop must not outlive it
    for (const Json & s : group.at("slots")) {
        if (s.at("stage").get<std::string>() == stage) out.push_back(s.at("function").get<std::string>());
    }
    std::sort(out.begin(), out.end());
    return out;
}

// A new set on a cache an earlier process left behind (the published
// artifact of the loaded weights, warm hints on four widths and a stale one
// on the most recent): the construction group lists the three most recent
// non-stale widths, read before anything was requested.
void cached_minimal_set(const std::string & twin) {
    if (!pcm::generation::built() || !pcm::os_at_least(pcm::Manager::instance()->os_version(), 15, 7)) return;
    temp_dir scratch("minimal");
    const fs::path cache = scratch.path / "cache";
    fs::create_directories(cache);
    CoremlOptions o;
    o.cache_dir = cache.string();
    const auto charges = cb::coreml_stage_charges(twin, o);
    const cb::coreml_stage_charge * enc = nullptr;
    for (const auto & c : charges) {
        if (c.stage == (int) cb::s3gen_stage::encoder && c.route == "generate") enc = &c;
    }
    if (enc == nullptr) return;  // not the encoder's twin
    std::fprintf(stderr, "cached minimal set: %s\n", twin.c_str());
    const std::optional<primed> p = prime_cache(twin, enc->template_id, cache);
    require(p && p->functions.size() >= 5, "a published encoder artifact");
    std::vector<std::string> functions = p->functions;
    for (size_t i = 0; i < 4; ++i) write_runtime_hint(cache, *p, functions[i], enc->units, false, 100 - (int) i * 10);
    write_runtime_hint(cache, *p, functions[4], enc->units, true, 1);
    std::vector<std::string> expected = {functions[1], functions[2], functions[3]};
    std::sort(expected.begin(), expected.end());

    mark_loaded(twin);
    cb::coreml_test().hold_loads = true;
    auto set = cb::s3gen_sidecars::create(twin, o);
    require(set != nullptr, "a sidecar set on the encoder twin");
    set->start_construction();
    const std::string first_group = set->construction_json();
    const std::vector<std::string> listed = group_functions(first_group, "encoder");
    std::string text;
    for (const auto & f : listed) text += f + " ";
    const Json status = Json::parse(set->status_json());
    if (listed != expected) std::fprintf(stderr, "  group: %s\n", first_group.c_str());
    check(listed == expected, "the construction group holds the three most recent non-stale hinted widths: " + text);
    bool cached = false;
    for (const Json & st : status.at("stages")) cached = cached || st.at("route").get<std::string>() == "cached";
    check(cached, "the encoder's slots adopted the cached artifact");
    cb::coreml_test().hold_loads = false;
    set.reset();
}

// Every Chatterbox template generates from macOS 15.7, the tested build: a
// matched twin plans unsupported(os) on 15.6 and generates on 15.7, stage by
// stage (the runtime's plan, with the host's OS replaced).
void os_floor(const std::string & twin) {
    if (!pcm::generation::built()) return;
    temp_dir scratch("os");
    const pcm::Resolved r = resolved_for(scratch.path / "cache");
    for (int s = 0; s < cb::S3GEN_STAGES; ++s) {
        for (const pcm::generation::Candidate & c : pcm::generation::probe(cb::coreml_template_ids(s), twin, r)) {
            if (!c.available || !c.matched) continue;
            pcm::PlanInput in;
            in.coreml_built = true;
            in.generation_built = true;
            in.template_available = true;
            in.template_matched = true;
            in.validated_units = c.memory.validated_units;
            in.multifunction_ane = c.multifunction_ane;
            in.units = pcm::ComputeUnits::cpu_and_ane;
            in.platform = pcm::Platform::macos;
            in.os = pcm::OsVersion{15, 6, 0};
            const pcm::Plan below = pcm::plan(in, r);
            in.os = pcm::OsVersion{15, 7, 0};
            const pcm::Plan at = pcm::plan(in, r);
            check(below.route == pcm::Route::none && below.reason == "os" && at.route == pcm::Route::generate,
                  c.template_id + ": unsupported(os) on macOS 15.6, generated on 15.7");
        }
    }
}

// The encoder twin's copy at `out` with another layer-norm epsilon (0.01):
// the same geometry, which the encoder template does not match.
void write_epsilon_twin(const std::string & twin, const fs::path & out) {
    const std::string key = "s3gen.layer_norm_eps";
    std::string bytes;
    {
        std::ifstream in(twin, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const size_t at = bytes.find(key);
    require(at != std::string::npos, "the twin records " + key);
    uint32_t type = 0;
    std::memcpy(&type, bytes.data() + at + key.size(), 4);
    require(type == 6, key + " is a float32");  // GGUF_TYPE_FLOAT32
    const float eps = 0.01f;
    std::memcpy(&bytes[at + key.size() + 4], &eps, 4);
    std::ofstream(out, std::ios::binary | std::ios::trunc) << bytes;
}

bool encoder_twin(const std::string & twin, const pcm::Resolved & r) {
    bool encoder = false;
    for (const auto & c : pcm::generation::probe({"chatterbox-enc"}, twin, r)) encoder = encoder || c.matched;
    return encoder;
}

// The status entry of `stage` in a set's status ("" when it lists none).
std::string stage_state(const Json & status, const std::string & stage) {
    for (const Json & st : status.at("stages")) {
        if (st.at("stage").get<std::string>() == stage) {
            return st.at("route").get<std::string>() + "/" + st.at("state").get<std::string>();
        }
    }
    return {};
}

// A generated stage's slot in the status: idle until requested (no route
// yet), then generated or cached.
bool generating(const std::string & state) {
    return state == "none/idle" || state.rfind("generated/", 0) == 0 || state.rfind("cached/", 0) == 0;
}

// The encoder's program bakes in the GGUF's layer-norm epsilon, so the
// template matches only the reference value: the same twin with another
// epsilon is no_template.
void epsilon_match(const std::string & twin) {
    if (!pcm::generation::built()) return;
    temp_dir scratch("eps");
    const pcm::Resolved r = resolved_for(scratch.path / "cache");
    if (!encoder_twin(twin, r)) return;
    const fs::path changed = scratch.path / "eps.gguf";
    write_epsilon_twin(twin, changed);
    const std::string key = "s3gen.layer_norm_eps";
    bool matched = true;
    std::string reason;
    for (const auto & c : pcm::generation::probe({"chatterbox-enc"}, changed.string(), r)) {
        matched = c.matched;
        reason = c.reason;
    }
    check(!matched && reason.find(key) != std::string::npos,
          "an encoder GGUF with another layer-norm epsilon does not match: " + reason);
}

// A shared set planned from a GGUF whose template match was refused is bound
// to that load too: once the path is loaded again from a GGUF the template
// matches (the same pathname, replaced), get() plans it again and the
// encoder generates.
void refused_match_replanned(const std::string & twin) {
    if (!pcm::generation::built() || !pcm::os_at_least(pcm::Manager::instance()->os_version(), 15, 7)) return;
    temp_dir scratch("refused");
    const pcm::Resolved r = resolved_for(scratch.path / "cache");
    if (!encoder_twin(twin, r)) return;
    std::fprintf(stderr, "refused match, then a matching GGUF: %s\n", twin.c_str());
    const fs::path path = scratch.path / "s3gen.gguf";
    write_epsilon_twin(twin, path);
    CoremlOptions o;
    o.cache_dir = (scratch.path / "cache").string();
    mark_loaded(path.string());
    auto refused = cb::s3gen_sidecars::get(path.string(), o);
    require(refused != nullptr, "a set reports the refused encoder");
    check(!refused->generates() && stage_state(Json::parse(refused->status_json()), "encoder") == "none/no_template",
          "the changed-epsilon load: the encoder is no_template");
    const fs::path matching = scratch.path / "matching.gguf";
    fs::copy_file(twin, matching);
    fs::rename(matching, path);
    mark_loaded(path.string());
    auto replanned = cb::s3gen_sidecars::get(path.string(), o);
    check(replanned && replanned != refused && replanned->generates(),
          "after the path was loaded from a matching GGUF, get() plans again and the encoder generates");
    refused.reset();
    replanned.reset();
    cb::s3gen_sidecars::release_all();
}

// The templates are matched against the file the S3Gen load streamed, not
// what the caller's pathname names now: loaded through a symlink to the
// matching twin and then retargeted to the changed-epsilon one, a new set
// still generates the encoder (and the other way round it refuses it).
void loaded_file_matched(const std::string & twin) {
    if (!pcm::generation::built() || !pcm::os_at_least(pcm::Manager::instance()->os_version(), 15, 7)) return;
    temp_dir scratch("snapshot");
    const pcm::Resolved r = resolved_for(scratch.path / "cache");
    if (!encoder_twin(twin, r)) return;
    std::fprintf(stderr, "template match on the loaded file: %s\n", twin.c_str());
    const fs::path good = scratch.path / "good.gguf", eps = scratch.path / "eps.gguf",
                   link = scratch.path / "link.gguf";
    fs::copy_file(twin, good);
    write_epsilon_twin(twin, eps);
    CoremlOptions o;
    o.cache_dir = (scratch.path / "cache").string();
    for (const bool matching_loaded : {true, false}) {
        fs::remove(link);
        fs::create_symlink(matching_loaded ? good : eps, link);
        mark_loaded(link.string());
        fs::remove(link);
        fs::create_symlink(matching_loaded ? eps : good, link);  // retargeted after the load
        auto set = cb::s3gen_sidecars::create(link.string(), o);
        require(set != nullptr, "a set through the retargeted link");
        const std::string encoder = stage_state(Json::parse(set->status_json()), "encoder");
        if (matching_loaded) {
            check(set->generates() && generating(encoder),
                  "loaded the matching twin, retargeted to the changed epsilon: the encoder generates (" + encoder +
                      ")");
        } else {
            check(!set->generates() && encoder == "none/no_template",
                  "loaded the changed epsilon, retargeted to the matching twin: the encoder is no_template (" +
                      encoder + ")");
        }
    }
}

// A generated CFM stage's resident charge holds, once, the rollback copy of
// the initial noise its Core ML integration keeps ([80, widest frames]
// float32), next to the template's resident part and its extra weight copies.
void cfm_rollback_charge(const std::string & twin) {
    temp_dir scratch("rollback");
    CoremlOptions o;
    o.cache_dir = (scratch.path / "cache").string();
    const pcm::Resolved r = resolved_for(scratch.path / "cache");
    for (const auto & c : cb::coreml_stage_charges(twin, o)) {
        if (c.stage != (int) cb::s3gen_stage::cfm || c.route != "generate") continue;
        for (const auto & cand : pcm::generation::probe({c.template_id}, twin, r)) {
            if (!cand.matched) continue;
            const uint64_t z0 = 80ull * 1536 * sizeof(float);
            check(cb::coreml_cfm_rollback_bytes(cand.functions) == z0, "the rollback copy is [80, 1536] float32");
            const uint64_t want = pcm::generation::resident_bytes(cand.memory) +
                                  (cb::COREML_RESIDENT_CAP - 1) * cand.memory.runtime_weight_bytes + z0;
            check(c.resident_bytes == want, c.template_id + " charges the rollback copy once: " +
                                                std::to_string(c.resident_bytes) + " vs " + std::to_string(want));
        }
    }
}

// The twin whose HiFT stage generates on this host (one function, the
// quickest to generate), or "".
std::string hift_twin(const std::vector<std::string> & twins) {
    if (!pcm::generation::built() || !pcm::os_at_least(pcm::Manager::instance()->os_version(), 15, 7)) return {};
    temp_dir scratch("pick");
    CoremlOptions o;
    o.cache_dir = (scratch.path / "cache").string();
    for (const std::string & t : twins) {
        for (const auto & c : cb::coreml_stage_charges(t, o)) {
            if (c.stage == (int) cb::s3gen_stage::hift && c.route == "generate") return t;
        }
    }
    return {};
}

// The twin whose encoder generates on this host, or "".
std::string encoder_twin_of(const std::vector<std::string> & twins) {
    if (!pcm::generation::built() || !pcm::os_at_least(pcm::Manager::instance()->os_version(), 15, 7)) return {};
    temp_dir scratch("pick-enc");
    CoremlOptions o;
    o.cache_dir = (scratch.path / "cache").string();
    for (const std::string & t : twins) {
        for (const auto & c : cb::coreml_stage_charges(t, o)) {
            if (c.stage == (int) cb::s3gen_stage::encoder && c.route == "generate") return t;
        }
    }
    return {};
}

// Runs the construction group of `set` (wait = construct) on another thread
// and gives it `seconds`; a group still waiting then is cancelled. Returns
// the group's JSON, or "" when it did not finish in time.
std::string construct_within(const std::shared_ptr<cb::s3gen_sidecars> & set, int seconds) {
    std::atomic<bool> cancel{false}, done{false};
    std::thread t([&] {
        set->start_construction(&cancel);
        done = true;
    });
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!done && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const bool finished = done.load();
    cancel = true;
    t.join();
    return finished ? set->construction_json() : std::string();
}

CoremlOptions construct_all(const fs::path & cache) {
    CoremlOptions o;
    o.cache_dir = cache.string();
    o.prewarm = CoremlOptions::Prewarm::all;
    o.wait = CoremlOptions::Wait::construct;
    return o;
}

// A generated set is bound to the S3Gen load it follows: after a failed
// load its stages fail at once (the construction group ends instead of
// waiting for weights that never come), and through a symlink retargeted
// after the load it generates from the file that was loaded.
void bound_to_load(const std::string & twin) {
    std::fprintf(stderr, "bound to the S3Gen load: %s\n", twin.c_str());
    temp_dir scratch("bound");
    pcm::generation::set_compile_override(&fake_compile);

    const fs::path failed = scratch.path / "failed" / "s3gen.gguf";
    fs::create_directories(failed.parent_path());
    fs::copy_file(twin, failed);
    { const auto probe = cb::coreml_s3gen_source_before(failed.string()); }  // the load threw
    auto set = cb::s3gen_sidecars::create(failed.string(), construct_all(scratch.path / "cache-failed"));
    require(set != nullptr, "a set after a failed load");
    std::string group = construct_within(set, 60);
    check(!group.empty() && !Json::parse(group).at("success").get<bool>(),
          "after a failed S3Gen load the construction group ends, failed");
    set.reset();

    const fs::path a = scratch.path / "a.gguf", b = scratch.path / "b.gguf", link = scratch.path / "link.gguf";
    fs::copy_file(twin, a);
    fs::copy_file(twin, b);
    fs::create_symlink(a, link);
    mark_loaded(link.string());
    fs::remove(link);
    fs::create_symlink(b, link);  // retargeted after the load
    const fs::path cache = scratch.path / "cache-link";
    set = cb::s3gen_sidecars::create(link.string(), construct_all(cache));
    require(set != nullptr, "a set through the retargeted link");
    group = construct_within(set, 120);
    bool generated = false;
    std::error_code ec;
    for (const auto & e : fs::directory_iterator(cache / "qvac-coreml-v1" / "artifacts", ec)) {
        generated = generated || fs::exists(e.path() / "model.mlmodelc" / "weights" / "weight.bin");
    }
    check(!group.empty() && generated && group.find("source_changed") == std::string::npos,
          "through a symlink retargeted after the load, the loaded file is generated");
    set.reset();
    pcm::generation::set_compile_override(nullptr);
}

// A load that throws records a failed outcome from its probe's destructor,
// which may run while the load unwinds from an allocation failure: there it
// must not allocate, since an exception out of it terminates the host. In a
// child process (unwind_oom_recorded): every allocation on the loading thread
// fails from inside the load until it has unwound; the failed load is then
// recorded like any other (the construction group ends failed).
int unwind_oom_child(const std::string & twin) {
    unset_coreml_env();
    temp_dir scratch("unwind-oom");
    { const auto primed = cb::coreml_s3gen_source_before((scratch.path / "primed.gguf").string()); }
    const fs::path gguf = scratch.path / "s3gen.gguf";
    fs::copy_file(twin, gguf);
    try {
        const auto probe = cb::coreml_s3gen_source_before(gguf.string());
        t_out_of_memory = true;
        throw std::bad_alloc();
    } catch (const std::bad_alloc &) {
        t_out_of_memory = false;
    }
    pcm::generation::set_compile_override(&fake_compile);
    auto set = cb::s3gen_sidecars::create(gguf.string(), construct_all(scratch.path / "cache"));
    require(set != nullptr, "a set after the failed load");
    const std::string group = construct_within(set, 60);
    check(!group.empty() && !Json::parse(group).at("success").get<bool>(),
          "a load that unwound from an allocation failure is recorded failed: the construction group ends failed");
    set.reset();
    pcm::generation::set_compile_override(nullptr);
    return g_failures ? 1 : 0;
}

void unwind_oom_recorded(const std::string & twin) {
    std::fprintf(stderr, "a load unwinding from an allocation failure: %s\n", twin.c_str());
    char self[4096];
    uint32_t size = sizeof(self);
    require(_NSGetExecutablePath(self, &size) == 0, "this executable's path");
    std::vector<std::string> args = {self, "--unwind-oom", twin};
    std::vector<char *> argv;
    for (std::string & a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    pid_t pid = 0;
    require(::posix_spawn(&pid, self, nullptr, nullptr, argv.data(), environ) == 0, "spawn the child");
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    const std::string how = WIFEXITED(status)     ? "exit " + std::to_string(WEXITSTATUS(status))
                            : WIFSIGNALED(status) ? "signal " + std::to_string(WTERMSIG(status))
                                                  : "status " + std::to_string(status);
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "a load unwinding from an allocation failure is recorded and the host survives (child " + how + ")");
}

// The shared set of a path serves only the weights loaded through it: once
// the path is loaded again from another file (other weights, same
// geometry), get() makes a new set instead of returning the old one's
// models.
void rebound_on_replacement(const std::string & twin) {
    std::fprintf(stderr, "replaced weights: %s\n", twin.c_str());
    temp_dir scratch("replace");
    const fs::path path = scratch.path / "s3gen.gguf";
    fs::copy_file(twin, path);
    CoremlOptions o;
    o.cache_dir = (scratch.path / "cache").string();
    mark_loaded(path.string());
    auto first = cb::s3gen_sidecars::get(path.string(), o);
    require(first && first->generates(), "a generated shared set");
    check(cb::s3gen_sidecars::get(path.string(), o) == first, "the same weights share the set");
    // Other weights of the same geometry, atomically replacing the file.
    const fs::path other = scratch.path / "other.gguf";
    fs::copy_file(twin, other);
    {
        std::fstream f(other, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(-64, std::ios::end);
        const char bytes[4] = {0x11, 0x22, 0x33, 0x44};
        f.write(bytes, sizeof(bytes));
    }
    fs::rename(other, path);
    mark_loaded(path.string());
    auto second = cb::s3gen_sidecars::get(path.string(), o);
    check(second && second != first && second->generates(),
          "after the path was loaded from other weights, get() makes a new set");
    first.reset();
    second.reset();
    cb::s3gen_sidecars::release_all();
}

// A load the runner refuses before Core ML sees it (a path that is not
// UTF-8) says why: a null load never reports kind OK.
void runner_path_refusal() {
    const std::string not_utf8 = test_tmpdir() + "/\xff\xfe.mlmodelc";
    moss_coreml_load_error error{};
    moss_coreml_model * model = moss_coreml_load_function_ex(not_utf8.c_str(), "cpu_and_ane", nullptr, &error);
    check(model == nullptr && error.kind != MOSS_COREML_LOAD_OK,
          "the runner refuses a path that is not UTF-8 with a reason (kind " + std::to_string(error.kind) + ")");
    if (model) moss_coreml_free(model);
}

// A copy of `twin` at `out` with tensor `name` retyped to another type of the
// same element size (f16 to bf16, f32 to i32): a recipe that allows only f32
// and f16 for it then refuses the GGUF on that tensor alone.
void write_retyped_twin(const std::string & twin, const std::string & name, const fs::path & out) {
    std::string bytes;
    {
        std::ifstream in(twin, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    // A tensor info: the name (uint64 length, bytes), n_dims (uint32), the
    // dims (int64 each), the type (uint32), the offset.
    std::string needle(sizeof(uint64_t), '\0');
    const uint64_t length = name.size();
    std::memcpy(&needle[0], &length, sizeof(length));
    needle += name;
    const size_t at = bytes.find(needle);
    require(at != std::string::npos, "the twin holds " + name);
    size_t pos = at + needle.size();
    uint32_t n_dims = 0;
    std::memcpy(&n_dims, bytes.data() + pos, sizeof(n_dims));
    pos += sizeof(n_dims) + n_dims * sizeof(int64_t);
    uint32_t type = 0;
    std::memcpy(&type, bytes.data() + pos, sizeof(type));
    require(type == GGML_TYPE_F16 || type == GGML_TYPE_F32, name + " is f16 or f32");
    const uint32_t other = type == GGML_TYPE_F16 ? GGML_TYPE_BF16 : GGML_TYPE_I32;
    std::memcpy(&bytes[pos], &other, sizeof(other));
    std::ofstream(out, std::ios::binary | std::ios::trunc) << bytes;
}

// A Multilingual GGUF that no CFM (or no HiFT) template matches reports the
// Multilingual template's mismatch, not the Turbo one's refusal on
// s3gen.meanflow or s3gen.variant (flags that are right for it).
void mtl_mismatch_reason(const std::vector<std::string> & twins) {
    if (!pcm::generation::built()) return;
    // The stage, the twin of its Multilingual template, a tensor to retype.
    const struct {
        const char * stage;
        const char * twin;
        const char * tensor;
    } cases[] = {
        {"cfm", "chatterbox-cfm-b2-twin", "cfm/down_blocks/0/0/block1/block/0/weight"},
        {"hift", "chatterbox-mtl-hift-w128-twin", "hift/conv_pre/weight"},
    };
    for (const auto & c : cases) {
        std::string mtl;
        for (const std::string & t : twins) {
            if (t.find(c.twin) != std::string::npos) mtl = t;
        }
        if (mtl.empty()) continue;
        std::fprintf(stderr, "Multilingual GGUF without a matching %s template: %s\n", c.stage, mtl.c_str());
        temp_dir scratch(std::string("mtl-reason-") + c.stage);
        const fs::path gguf = scratch.path / "s3gen.gguf";
        write_retyped_twin(mtl, c.tensor, gguf);
        CoremlOptions o;
        o.cache_dir = (scratch.path / "cache").string();
        mark_loaded(gguf.string());
        auto set = cb::s3gen_sidecars::create(gguf.string(), o);
        require(set != nullptr, "a set reports the refused stages");
        const Json status = Json::parse(set->status_json());
        std::string reason;
        for (const Json & st : status.at("stages")) {
            if (st.at("stage").get<std::string>() == c.stage) reason = st.value("reason", "");
        }
        check(reason.find(std::string("tensor ") + c.tensor) != std::string::npos,
              std::string("a Multilingual GGUF whose ") + c.stage +
                  " matches no template gives its own template's reason: " + reason);
    }
}

// tts-cli makes a generated set on the S3Gen preload thread, right after the
// load (cli_coreml_set::bind): a set that cannot be planned there is
// reported, never thrown, since an exception out of that thread terminates
// the CLI.
void cli_bind_never_throws(const std::string & twin) {
    std::fprintf(stderr, "tts-cli set that cannot be planned after the load: %s\n", twin.c_str());
    temp_dir scratch("cli-bind");
    const fs::path path = scratch.path / "s3gen.gguf";
    fs::copy_file(twin, path);
    CoremlOptions o;
    o.cache_dir = (scratch.path / "cache").string();
    o.prewarm = CoremlOptions::Prewarm::none;
    cb::cli_coreml_set cli;
    cli.start(path.string(), o);
    require(cli.waiting_for_weights(), "a generated set waits for the S3Gen weights");
    mark_loaded(path.string());
    cb::coreml_test().fail_plan = 1;
    bool threw = false;
    try {
        cli.bind();
    } catch (...) {
        threw = true;
    }
    cb::coreml_test().fail_plan = 0;
    check(!threw, "a set that cannot be planned after the S3Gen load is reported, not thrown out of bind()");
    check(cli.current() != nullptr, "the CLI asks for that set again once it can be planned");
    cb::s3gen_sidecars::release_all();
}

// After a failed S3Gen preload, tts-cli's set (bound to the failed load)
// gives way to the one the first S3Gen call plans when it loads the
// weights: the CLI then predicts on and reports the set the calls use.
void cli_set_follows_load(const std::string & twin) {
    std::fprintf(stderr, "tts-cli set after a failed preload: %s\n", twin.c_str());
    temp_dir scratch("cli-follow");
    const fs::path path = scratch.path / "s3gen.gguf";
    fs::copy_file(twin, path);
    CoremlOptions o;
    o.cache_dir = (scratch.path / "cache").string();
    o.prewarm = CoremlOptions::Prewarm::none;
    cb::cli_coreml_set cli;
    cli.start(path.string(), o);
    require(cli.waiting_for_weights(), "a generated set waits for the S3Gen weights");
    { const auto probe = cb::coreml_s3gen_source_before(path.string()); }  // the preload's load threw
    cli.bind();
    const auto failed = cli.current();
    require(failed != nullptr, "a set after the failed preload");
    mark_loaded(path.string());  // the first S3Gen call loads the weights
    const auto planned = cb::s3gen_sidecars::get(path.string(), o);  // and acquires from them
    check(planned && planned != failed && cli.current() == planned,
          "after a failed preload, the CLI's set is the one the S3Gen call planned from its own load");
    cb::s3gen_sidecars::release_all();
}

// A copy of `twin` at `out` with `key` (a uint32) set to `value`: the same
// file length.
void write_u32_twin(const std::string & twin, const std::string & key, uint32_t value, const fs::path & out) {
    std::string bytes;
    {
        std::ifstream in(twin, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const size_t at = bytes.find(key);
    require(at != std::string::npos, "the twin records " + key);
    uint32_t type = 0;
    std::memcpy(&type, bytes.data() + at + key.size(), 4);
    require(type == 4, key + " is a uint32");  // GGUF_TYPE_UINT32
    std::memcpy(&bytes[at + key.size() + 4], &value, 4);
    std::ofstream(out, std::ios::binary | std::ios::trunc) << bytes;
}

// The GGUF facts a set plans its call shapes with describe the file the
// path was last loaded from: a replacement of the same length and the same
// modification time (another inode) with another speech vocabulary is read
// again, by s3gen_read_facts and by the set get() makes after the reload.
void facts_follow_replacement(const std::string & twin) {
    std::fprintf(stderr, "facts follow a replaced GGUF: %s\n", twin.c_str());
    temp_dir scratch("facts");
    const fs::path path = scratch.path / "s3gen.gguf";
    write_u32_twin(twin, "s3gen.speech_vocab_size", 4096, path);
    CoremlOptions o;
    o.cache_dir = (scratch.path / "cache").string();
    mark_loaded(path.string());
    require(cb::s3gen_read_facts(path.string()).speech_vocab == 4096, "the first file's vocabulary is 4096");
    auto first = cb::s3gen_sidecars::get(path.string(), o);
    require(first != nullptr, "a shared set for the first file");
    check(first->facts().speech_vocab == 4096, "the first set plans with a 4096-token vocabulary");
    struct stat before {};
    require(::stat(path.c_str(), &before) == 0, "stat the first file");
    const fs::path other = scratch.path / "other.gguf";
    fs::copy_file(twin, other);
    require(fs::file_size(other) == fs::file_size(path), "the replacement has the same length");
    fs::rename(other, path);
    const struct timespec times[2] = {before.st_atimespec, before.st_mtimespec};
    require(::utimensat(AT_FDCWD, path.c_str(), times, 0) == 0, "keep the first file's modification time");
    mark_loaded(path.string());
    check(cb::s3gen_read_facts(path.string()).speech_vocab == 6561,
          "a replacement of the same length and time is read again (6561 tokens)");
    auto second = cb::s3gen_sidecars::get(path.string(), o);
    require(second != nullptr && second != first, "a new shared set after the reload");
    check(second->facts().speech_vocab == 6561, "the new set plans with the replacement's 6561-token vocabulary");
    s3gen_synthesize_opts opts;
    opts.s3gen_gguf_path = path.string();
    const std::vector<int32_t> tokens(300, 5000);
    const cb::s3gen_call_shape planned = cb::s3gen_call_shape_for(opts, tokens, second->facts());
    cb::s3gen_gguf_facts fresh;
    fresh.token_mel_ratio = second->facts().token_mel_ratio;
    fresh.builtin_prompt_tokens = second->facts().builtin_prompt_tokens;
    fresh.speech_vocab = 6561;
    const cb::s3gen_call_shape expected = cb::s3gen_call_shape_for(opts, tokens, fresh);
    check(planned.tokens == expected.tokens && planned.tokens >= 300,
          "300 tokens of id 5000 plan as speech tokens on the replacement (" + std::to_string(planned.tokens) +
              " planned, " + std::to_string(expected.tokens) + " expected)");
    first.reset();
    second.reset();
    cb::s3gen_sidecars::release_all();
}

// The template id the twin's `stage` generates from on this host, or "".
std::string generated_template(const std::string & twin, cb::s3gen_stage stage, const fs::path & cache) {
    CoremlOptions o;
    o.cache_dir = cache.string();
    for (const auto & c : cb::coreml_stage_charges(twin, o)) {
        if (c.stage == (int) stage && c.route == "generate") return c.template_id;
    }
    return {};
}

// A generated stage serves only the S3Gen weights its set was made from.
// Engine A's set acquires its HiFT on the weights A loaded; Engine B then
// loads another GGUF (the S3Gen cache holds one model); A's file is
// atomically replaced with other weights of the same geometry, and A's next
// call reloads it before rendering on the plan it acquired. The synthesis
// check (plan_bind_to_load) then runs that stage on ggml; on the weights it
// was made from the plan keeps its model.
void plan_bound_to_weights(const std::string & twin) {
    std::fprintf(stderr, "plan bound to the rendered weights: %s\n", twin.c_str());
    temp_dir scratch("weights");
    const fs::path a = scratch.path / "a" / "s3gen.gguf", b = scratch.path / "b" / "s3gen.gguf";
    fs::create_directories(a.parent_path());
    fs::create_directories(b.parent_path());
    fs::copy_file(twin, a);
    fs::copy_file(twin, b);
    const fs::path cache = scratch.path / "cache";
    const std::string hift_id = generated_template(twin, cb::s3gen_stage::hift, cache);
    const std::optional<primed> p = prime_cache(a.string(), hift_id, cache);
    require(p.has_value(), "a published HiFT artifact");
    mark_loaded(a.string());  // Engine A's load
    cb::coreml_test().placeholder_models = true;
    auto engine_a = cb::s3gen_sidecars::create(a.string(), construct_all(cache));
    require(engine_a != nullptr && engine_a->has(cb::s3gen_stage::hift), "Engine A's set with a generated HiFT");
    engine_a->start_construction();
    const auto plan = engine_a->acquire(cb::s3gen_call_shape{10, 20}, std::chrono::steady_clock::now());
    require(plan && cb::plan_view(*plan, cb::s3gen_stage::hift).model, "Engine A's plan holds its ready HiFT");
    cb::plan_bind_to_load(*plan, a.string());
    check(cb::plan_view(*plan, cb::s3gen_stage::hift).model,
          "on the weights it was made from, the plan keeps its generated HiFT");
    mark_loaded(b.string());  // Engine B's load evicts A's model
    const fs::path other = scratch.path / "other.gguf";
    fs::copy_file(twin, other);
    {
        std::fstream f(other, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(-64, std::ios::end);
        const char bytes[4] = {0x11, 0x22, 0x33, 0x44};
        f.write(bytes, sizeof(bytes));
    }
    fs::rename(other, a);
    mark_loaded(a.string());  // A's next call reloads its path: other weights
    cb::plan_bind_to_load(*plan, a.string());
    const cb::plan_stage_view hift = cb::plan_view(*plan, cb::s3gen_stage::hift);
    check(!hift.model && hift.label == cb::GGML_STAGE_BACKEND,
          "after A's path was reloaded from other weights, the plan runs its generated HiFT on ggml");
    engine_a.reset();
    cb::coreml_test().placeholder_models = false;
}

// The twin whose `stage` generates on this host, or "".
std::string stage_twin(const std::vector<std::string> & twins, cb::s3gen_stage stage) {
    if (!pcm::generation::built() || !pcm::os_at_least(pcm::Manager::instance()->os_version(), 15, 7)) return {};
    temp_dir scratch("pick-stage");
    CoremlOptions o;
    o.cache_dir = (scratch.path / "cache").string();
    for (const std::string & t : twins) {
        for (const auto & c : cb::coreml_stage_charges(t, o)) {
            if (c.stage == (int) stage && c.route == "generate") return t;
        }
    }
    return {};
}

// One GGUF holding the metadata and tensors of both twins (their tensors
// are disjoint): a file from which CFM and HiFT both generate.
void merge_twins(const std::string & a, const std::string & b, const fs::path & out) {
    ggml_context * ca = nullptr, * cbx = nullptr;
    gguf_context * ga = gguf_init_from_file(a.c_str(), {/*no_alloc=*/false, &ca});
    gguf_context * gb = gguf_init_from_file(b.c_str(), {/*no_alloc=*/false, &cbx});
    require(ga && gb, "read the twins to merge");
    gguf_context * g = gguf_init_empty();
    gguf_set_kv(g, ga);
    gguf_set_kv(g, gb);
    for (gguf_context * src : {ga, gb}) {
        ggml_context * ctx = src == ga ? ca : cbx;
        for (int64_t i = 0; i < gguf_get_n_tensors(src); ++i) {
            const char * name = gguf_get_tensor_name(src, i);
            if (gguf_find_tensor(g, name) < 0) gguf_add_tensor(g, ggml_get_tensor(ctx, name));
        }
    }
    require(gguf_write_to_file(g, out.c_str(), false), "write the merged GGUF");
    gguf_free(g);
    gguf_free(ga);
    gguf_free(gb);
    ggml_free(ca);
    ggml_free(cbx);
}

// A sentence handed to a worker overlapping T3 runs no ggml stage. Engine
// A's plan holds a generated CFM and HiFT, so the overlap decision hands
// the sentence to a worker (failures deferred); before the worker renders,
// another Engine's load evicts A's model and A's file is replaced, so the
// worker's reload drops both generated stages. The binding then tells the
// worker to hand the sentence back (nothing rendered there) instead of
// running CFM and HiFT on ggml next to T3; the dispatching thread's replay
// (failures no longer deferred) runs them on ggml in sequence.
void overlap_lost_on_replacement(const std::string & cfm_twin, const std::string & hift_twin) {
    std::fprintf(stderr, "overlap lost on replaced weights: %s + %s\n", cfm_twin.c_str(), hift_twin.c_str());
    temp_dir scratch("overlap");
    const fs::path merged = scratch.path / "merged.gguf";
    merge_twins(cfm_twin, hift_twin, merged);
    const fs::path a = scratch.path / "a" / "s3gen.gguf", b = scratch.path / "b" / "s3gen.gguf";
    fs::create_directories(a.parent_path());
    fs::create_directories(b.parent_path());
    fs::copy_file(merged, a);
    fs::copy_file(merged, b);
    const fs::path cache = scratch.path / "cache";
    const std::string cfm_id = generated_template(a.string(), cb::s3gen_stage::cfm, cache);
    const std::string hift_id = generated_template(a.string(), cb::s3gen_stage::hift, cache);
    require(!cfm_id.empty() && !hift_id.empty(), "the merged GGUF generates CFM and HiFT");
    require(prime_cache(a.string(), cfm_id, cache).has_value() && prime_cache(a.string(), hift_id, cache).has_value(),
            "published CFM and HiFT artifacts");
    mark_loaded(a.string());  // Engine A's load
    cb::coreml_test().placeholder_models = true;
    auto engine_a = cb::s3gen_sidecars::create(a.string(), construct_all(cache));
    require(engine_a != nullptr && engine_a->has(cb::s3gen_stage::cfm) && engine_a->has(cb::s3gen_stage::hift),
            "Engine A's set with a generated CFM and HiFT");
    engine_a->start_construction();
    const cb::s3gen_call_shape shape{10, 20};
    const auto worker = engine_a->acquire(shape, std::chrono::steady_clock::now());
    const auto inline_plan = engine_a->acquire(shape, std::chrono::steady_clock::now());
    require(worker && inline_plan && s3gen_coreml_plan_offloads(*worker),
            "the overlap decision hands Engine A's sentence to a worker");
    cb::defer_coreml_failures(*worker);
    check(cb::plan_bind_to_load(*worker, a.string()) && s3gen_coreml_plan_offloads(*worker),
          "on the weights it was made from, the worker renders the sentence on Core ML");
    // A deferred call that never offloaded (no CFM width covers it, so CFM
    // runs on ggml) loses nothing to the binding: it renders where it is.
    const std::vector<int> cfm_widths = engine_a->buckets(cb::s3gen_stage::cfm);
    require(!cfm_widths.empty(), "Engine A's CFM widths");
    const auto uncovered =
        engine_a->acquire(cb::s3gen_call_shape{10, cfm_widths.back() + 1}, std::chrono::steady_clock::now());
    require(uncovered && !cb::plan_view(*uncovered, cb::s3gen_stage::cfm).model &&
                cb::plan_view(*uncovered, cb::s3gen_stage::hift).model && !s3gen_coreml_plan_offloads(*uncovered),
            "a call wider than every CFM width holds HiFT only");
    cb::defer_coreml_failures(*uncovered);
    check(cb::plan_bind_to_load(*uncovered, a.string()),
          "a deferred call the binding takes nothing from renders where it is, although it does not offload");
    mark_loaded(b.string());  // Engine B's load evicts A's model
    const fs::path other = scratch.path / "other.gguf";
    fs::copy_file(merged, other);
    {
        std::fstream f(other, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(-64, std::ios::end);
        const char bytes[4] = {0x11, 0x22, 0x33, 0x44};
        f.write(bytes, sizeof(bytes));
    }
    fs::rename(other, a);
    mark_loaded(a.string());  // the worker reloads A's path: other weights
    check(!cb::plan_bind_to_load(*worker, a.string()),
          "after the reload dropped CFM and HiFT, the worker hands the sentence back instead of running ggml");
    check(!cb::plan_view(*worker, cb::s3gen_stage::cfm).model && !cb::plan_view(*worker, cb::s3gen_stage::hift).model,
          "the handed-back plan holds neither generated stage");
    const auto replay = cb::replay_plan(worker);
    check(cb::plan_bind_to_load(*replay, a.string()) && !s3gen_coreml_plan_offloads(*replay),
          "the replay on the dispatching thread runs CFM and HiFT on ggml, in sequence with T3");
    check(cb::plan_bind_to_load(*inline_plan, a.string()),
          "a sentence rendered in sequence runs its dropped stages on ggml where it is");
    engine_a.reset();
    cb::coreml_test().placeholder_models = false;
}

// The status entry of one function, or null.
Json slot_entry(const Json & status, const std::string & stage, const std::string & function) {
    for (const Json & st : status.at("stages")) {
        if (st.at("stage") == stage && st.at("function") == function) return st;
    }
    return nullptr;
}

// A generated slot's first demand takes the artifact the cache already holds
// before it requests a load, so the bounded wait reads its warm hint at
// once, also while another load holds the loader (a request queued behind
// it would not adopt): an encoder width demanded with prewarm none, HiFT in
// the minimal construction group, and HiFT demanded with prewarm none.
void first_demand_adopts(const std::string & enc_twin, const std::string & hift_twin) {
    std::fprintf(stderr, "first demand adopts the cached artifact: %s, %s\n", enc_twin.c_str(), hift_twin.c_str());
    temp_dir scratch("adopt");
    const fs::path cache = scratch.path / "cache";
    const std::string enc_id = generated_template(enc_twin, cb::s3gen_stage::encoder, cache);
    const std::string hift_id = generated_template(hift_twin, cb::s3gen_stage::hift, cache);
    const std::optional<primed> enc = prime_cache(enc_twin, enc_id, cache);
    const std::optional<primed> hift = prime_cache(hift_twin, hift_id, cache);
    require(enc && enc->functions.size() >= 2 && hift, "published encoder and HiFT artifacts");
    write_runtime_hint(cache, *enc, enc->functions[1], cb::COREML_DEFAULT_UNITS, false, 10);
    write_runtime_hint(cache, *hift, "main", cb::COREML_DEFAULT_UNITS, false, 10);
    mark_loaded(enc_twin);
    mark_loaded(hift_twin);
    CoremlOptions none;
    none.cache_dir = cache.string();
    none.prewarm = CoremlOptions::Prewarm::none;
    CoremlOptions minimal = none;
    minimal.prewarm = CoremlOptions::Prewarm::minimal;

    auto & hooks = cb::coreml_test();
    hooks.clear_loads();
    hooks.tracing = true;
    hooks.hold_loads = true;
    auto encoder = cb::s3gen_sidecars::create(enc_twin, none);
    require(encoder != nullptr, "an encoder set");
    const std::vector<int> widths = encoder->buckets(cb::s3gen_stage::encoder);
    require(widths.size() >= 2, "encoder widths");
    // The narrowest width's load starts and is held: the loader is busy.
    encoder->acquire(cb::s3gen_call_shape{1, 2}, std::chrono::steady_clock::now());
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (hooks.loads().empty() && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    require(!hooks.loads().empty(), "a held encoder load");
    const auto soon = [] { return std::chrono::steady_clock::now() + std::chrono::milliseconds(200); };
    auto adopted = [](const Json & e) { return e.is_object() && !e.at("path").is_null() && !e.at("hint").is_null(); };

    encoder->acquire(cb::s3gen_call_shape{widths[0] + 1, 2}, soon());
    const Json width = slot_entry(Json::parse(encoder->status_json()), "encoder", enc->functions[1]);
    check(adopted(width), "prewarm none: the first demand of a cached encoder width reads its artifact and hint: " +
                              width.dump());

    auto hift_minimal = cb::s3gen_sidecars::create(hift_twin, minimal);
    require(hift_minimal != nullptr, "a HiFT set");
    hift_minimal->start_construction();
    const Json in_group = slot_entry(Json::parse(hift_minimal->status_json()), "hift", "main");
    check(adopted(in_group), "prewarm minimal: HiFT's construction request reads its artifact and hint: " +
                                 in_group.dump());

    auto hift_none = cb::s3gen_sidecars::create(hift_twin, none);
    require(hift_none != nullptr, "a HiFT set");
    hift_none->acquire(cb::s3gen_call_shape{10, 20}, soon());
    const Json demanded = slot_entry(Json::parse(hift_none->status_json()), "hift", "main");
    check(adopted(demanded), "prewarm none: HiFT's first demand reads its artifact and hint: " + demanded.dump());

    hooks.hold_loads = false;
    hooks.tracing = false;
    hooks.clear_loads();
    encoder.reset();
    hift_minimal.reset();
    hift_none.reset();
}

// The public status of a matched twin follows the Chatterbox generation
// floor, macOS 15.7: on 15.6 generation is unsupported (os) and so is every
// matched stage; on 15.7 it is supported and the stage generates.
void status_os_floor(const std::string & twin) {
    if (!pcm::generation::built()) return;
    temp_dir scratch("osstatus");
    const fs::path cache = scratch.path / "cache";
    std::string stage;
    for (int s = 0; s < cb::S3GEN_STAGES && stage.empty(); ++s) {
        if (!generated_template(twin, (cb::s3gen_stage) s, cache).empty()) stage = cb::to_string((cb::s3gen_stage) s);
    }
    if (stage.empty()) return;  // nothing generates on this host
    std::fprintf(stderr, "status at the OS floor: %s (%s)\n", twin.c_str(), stage.c_str());
    mark_loaded(twin);
    CoremlOptions o;
    o.cache_dir = cache.string();
    for (const int os : {150600, 150700}) {
        cb::coreml_test().os_override = os;
        auto set = cb::s3gen_sidecars::create(twin, o);
        const Json status = set ? Json::parse(set->status_json()) : Json::object();
        cb::coreml_test().os_override = 0;
        require(set != nullptr, "a set on the matched twin");
        const Json & g = status.at("generation");
        const std::string state = stage_state(status, stage);
        if (os == 150600) {
            check(g.at("supported") == false && g.at("reason") == "os" && state == "none/unsupported(os)",
                  "macOS 15.6: generation.supported false, reason os, " + stage + " " + state);
        } else {
            check(g.at("supported") == true && g.at("reason").is_null() && generating(state),
                  "macOS 15.7: generation.supported true, reason null, " + stage + " " + state);
        }
    }
}

// --coreml-ignore-prebuilt belongs to the invocation that passes it: after
// a CLI in this process parsed it, an ordinary fit and an ordinary shared set
// still take the prebuilt sidecar next to the GGUF, while options carrying
// the override plan (and share) the generated route.
void ignore_prebuilt_scoped(const std::string & twin) {
    std::fprintf(stderr, "ignore-prebuilt is per invocation: %s\n", twin.c_str());
    temp_dir scratch("ignore");
    const fs::path gguf = scratch.path / "s3gen.gguf";
    fs::copy_file(twin, gguf);
    fs::create_directories(cb::coreml_stage_path(gguf.string(), cb::COREML_HIFT_SUFFIX));
    CoremlOptions ordinary;
    ordinary.cache_dir = (scratch.path / "cache").string();
    CoremlOptions overridden = ordinary;
    overridden.ignore_prebuilt = true;
    check(cb::coreml_route_for_fit(gguf.string(), ordinary).route == "prebuilt", "an ordinary fit takes the prebuilt");
    check(cb::coreml_route_for_fit(gguf.string(), overridden).route == "generate",
          "the overridden fit plans the generated route");
    std::vector<std::string> args = {"chatterbox-fit-params", "--coreml-ignore-prebuilt", "--help"};
    std::vector<char *> argv;
    for (auto & a : args) argv.push_back(a.data());
    std::fflush(stdout);
    const int saved = ::dup(1);
    const int null_fd = ::open("/dev/null", O_WRONLY);
    require(saved >= 0 && null_fd >= 0, "redirect stdout");
    ::dup2(null_fd, 1);
    ::close(null_fd);
    chatterbox_fit_cli_main((int) argv.size(), argv.data());
    std::fflush(stdout);
    ::dup2(saved, 1);
    ::close(saved);
    check(cb::coreml_route_for_fit(gguf.string(), ordinary).route == "prebuilt",
          "after a CLI parsed --coreml-ignore-prebuilt, an ordinary fit still takes the prebuilt");
    mark_loaded(gguf.string());
    auto generated = cb::s3gen_sidecars::get(gguf.string(), overridden);
    auto prebuilt = cb::s3gen_sidecars::get(gguf.string(), ordinary);
    check(generated && generated->generates(), "the overridden shared set generates");
    check(prebuilt && prebuilt != generated && !prebuilt->generates(),
          "an ordinary shared set on the same path takes the prebuilt, never the overridden set");
    generated.reset();
    prebuilt.reset();
    cb::s3gen_sidecars::release_all();
}

// chatterbox-fit-params --json on an assessment that ends in an error (an
// adjacent prebuilt sidecar, whose memory is not priced, and a missing T3):
// status 2, coreml-memory-estimate-unavailable, and both component verdicts
// null, never an affirmative default.
void fit_json_error_unassessed(const std::string & twin) {
    temp_dir scratch("fitjson");
    const fs::path gguf = scratch.path / "chatterbox-s3gen-q8_0.gguf";
    fs::copy_file(twin, gguf);
    fs::create_directories(scratch.path / "chatterbox-s3gen-hift.mlmodelc");
    const std::string t3 = (scratch.path / "missing-t3.gguf").string(), s3gen = gguf.string(),
                      cache = (scratch.path / "cache").string(), out = (scratch.path / "fit.json").string();
    std::vector<std::string> args = {"chatterbox-fit-params", "--t3", t3, "--s3gen", s3gen, "--json",
                                     "--coreml-cache-dir", cache};
    std::vector<char *> argv;
    for (auto & a : args) argv.push_back(a.data());
    std::fflush(stdout);
    const int saved = ::dup(1);
    const int fd = ::open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    require(saved >= 0 && fd >= 0, "redirect stdout");
    ::dup2(fd, 1);
    ::close(fd);
    const int rc = chatterbox_fit_cli_main((int) argv.size(), argv.data());
    std::fflush(stdout);
    ::dup2(saved, 1);
    ::close(saved);
    std::ifstream in(out);
    const Json j = Json::parse(in, nullptr, false);
    const bool ok = !j.is_discarded() && rc == 2 && j.at("status") == 2 && j.at("fits") == false &&
                    j.at("reason") == "coreml-memory-estimate-unavailable" &&
                    j.at("coreml").at("route") == "prebuilt" && j.at("coreml").at("fits").is_null() &&
                    j.at("ggmlOnly").at("fits").is_null();
    check(ok, "fit JSON on an error: status 2 and both component verdicts null: " +
                  (j.is_discarded() ? std::string("?") : j.dump()));
}

// A resource failure of a load (the framework's interrupted XPC connection)
// is transient: the published artifact stays where it is (no quarantine) and
// the cache still finds it.
void resource_failure_keeps_artifact(const std::string & twin) {
    std::fprintf(stderr, "resource load failure: %s\n", twin.c_str());
    temp_dir scratch("resource");
    const fs::path cache = scratch.path / "cache";
    std::string template_id;
    for (const auto & c : cb::coreml_stage_charges(twin, construct_all(cache))) {
        if (c.stage == (int) cb::s3gen_stage::hift) template_id = c.template_id;
    }
    const std::optional<primed> p = prime_cache(twin, template_id, cache);
    require(p.has_value(), "a published HiFT artifact");
    mark_loaded(twin);
    pcm::generation::set_compile_override(&fake_compile);
    auto set = cb::s3gen_sidecars::create(twin, construct_all(cache));
    require(set != nullptr, "a set on the published artifact");
    cb::coreml_test().fail_load_xpc = 1;
    const std::string group = construct_within(set, 60);
    cb::coreml_test().fail_load_xpc = 0;
    std::error_code ec;
    size_t quarantined = 0;
    for (const auto & e : fs::directory_iterator(cache / "qvac-coreml-v1" / "quarantine", ec)) {
        (void) e;
        ++quarantined;
    }
    pcm::PrepareResult hit;
    check(!group.empty() && group.find("transient") != std::string::npos, "the load failed transient");
    check(quarantined == 0 && pcm::generation::lookup(p->request, hit) && hit.artifact_path == p->artifact,
          "the publication stays usable after a resource failure");
    set.reset();
    pcm::generation::set_compile_override(nullptr);
}

// A twin whose stage would generate but for the resolved compute units: the
// set still reports the stage, unsupported(unvalidated_units) (unsupported(os)
// below the templates' OS floor), lists it in the construction group's
// skipped_route_none, and the generation status says why nothing generates.
void suppressed_status(const std::string & twin) {
    CoremlOptions base;
    temp_dir scratch("suppressed");
    base.cache_dir = (scratch.path / "cache").string();
    int stage = -1;
    for (const auto & c : cb::coreml_stage_charges(twin, base)) {
        if (c.route == "generate" || c.reason == "os") stage = c.stage;
    }
    if (stage < 0) return;  // nothing to suppress on this host or build
    const std::string name = cb::to_string((cb::s3gen_stage) stage);
    const bool os_ok = pcm::os_at_least(pcm::Manager::instance()->os_version(), 15, 7);
    for (const char * units : {"all", "cpu_only"}) {
        CoremlOptions o = base;
        o.compute_units = std::string(units);
        auto set = cb::s3gen_sidecars::create(twin, o);
        check(set != nullptr, std::string("a set reports the suppressed stage with units ") + units);
        if (!set) continue;
        set->start_construction();
        const Json status = Json::parse(set->status_json());
        const std::string want = os_ok ? "unsupported(unvalidated_units)" : "unsupported(os)";
        bool listed = false;
        for (const Json & st : status.at("stages")) {
            if (st.at("stage").get<std::string>() == name) {
                listed = st.at("state").get<std::string>() == want && st.at("route").get<std::string>() == "none";
            }
        }
        check(listed, name + " reports " + want + " with units " + units);
        if (!listed) std::fprintf(stderr, "  status: %s\n", status.dump().c_str());
        if (os_ok) {
            check(status.at("generation").at("reason") == "unvalidated_units",
                  std::string("generation.reason is unvalidated_units with units ") + units);
        }
        const Json group = Json::parse(set->construction_json());
        bool skipped = false;
        for (const Json & st : group.at("skipped_route_none")) {
            skipped = skipped || (st.at("stage").get<std::string>() == name && st.at("state").get<std::string>() == want);
        }
        check(skipped && group.at("success").get<bool>(),
              "the construction group lists the suppressed " + name + " in skipped_route_none");
    }
}
// Stages that policy keeps off Core ML stay in the status and in each
// group's skipped_route_none, disabled with the reason: generate=never with
// a matching GGUF and no adjacent sidecar, use = off, and fit's
// memory-degrade (reason "memory"). The groups stay successful and empty.
void policy_disabled_status(const std::string & twin) {
    std::fprintf(stderr, "policy-disabled stages are reported: %s\n", twin.c_str());
    temp_dir scratch("policy");
    CoremlOptions base;
    base.cache_dir = (scratch.path / "cache").string();
    const std::string name = cb::to_string(cb::s3gen_stage::hift);
    struct variant {
        const char * what;
        CoremlOptions options;
        bool memory_degraded;
        std::string reason;
    };
    CoremlOptions never = base, off = base;
    never.generate = CoremlOptions::Generate::never;
    off.use = CoremlOptions::Use::off;
    CoremlOptions no_cache;
    const variant variants[] = {{"generate=never", never, false, "generate=never"},
                                {"use=off", off, false, "use=off"},
                                {"memory-degrade", off, true, "memory"},
                                {"memory-degrade, options on", base, true, "memory"},
                                {"no cache directory", no_cache, false, "no_cache_dir"}};
    for (const variant & v : variants) {
        auto set = cb::s3gen_sidecars::create(twin, v.options, v.memory_degraded);
        check(set != nullptr, std::string(v.what) + ": a set reports the stages");
        if (!set) continue;
        check(!set->has(cb::s3gen_stage::hift) && !set->generates(), std::string(v.what) + ": no slot is made");
        set->start_construction();
        const std::string want_state = v.reason == "no_cache_dir" ? "unsupported" : "disabled";
        auto lists = [&](const Json & entries) {
            for (const Json & st : entries) {
                if (st.at("stage").get<std::string>() == name && st.at("route").get<std::string>() == "none" &&
                    st.at("state").get<std::string>().rfind(want_state, 0) == 0 &&
                    st.at("reason").get<std::string>() == v.reason) {
                    return true;
                }
            }
            return false;
        };
        const Json status = Json::parse(set->status_json());
        check(lists(status.at("stages")), std::string(v.what) + ": the status lists " + name + " " + want_state +
                                              " (" + v.reason + ")");
        const Json construction = Json::parse(set->construction_json());
        check(lists(construction.at("skipped_route_none")) && construction.at("success").get<bool>() &&
                  construction.at("nothing_to_prepare").get<bool>() && construction.at("slots").empty(),
              std::string(v.what) + ": the construction group succeeds, empty, and lists " + name);
        const Json prewarm = Json::parse(set->prewarm(CoremlOptions::Prewarm::all, true));
        check(lists(prewarm.at("skipped_route_none")) && prewarm.at("success").get<bool>() &&
                  prewarm.at("slots").empty(),
              std::string(v.what) + ": the prewarm group succeeds, empty, and lists " + name);
        check(set->wait(0, nullptr), std::string(v.what) + ": waiting for the empty construction group succeeds");
        if (!lists(status.at("stages"))) std::fprintf(stderr, "  status: %s\n", status.dump().c_str());
        if (std::string(v.what) == "use=off" || v.memory_degraded) {
            int disabled = 0;
            for (const Json & st : status.at("stages")) disabled += st.at("reason") == v.reason ? 1 : 0;
            check(disabled == cb::S3GEN_STAGES, std::string(v.what) + ": every S3Gen stage is listed disabled");
        }
    }
}
#endif

int hermetic(const std::vector<std::string> & twins) {
    unset_coreml_env();
    check_template_ids();
    check_weight_copies();
    if (twins.empty()) {
        std::fprintf(stderr, "fit stability: no --twin given\n");
        ++g_failures;
    }
    for (const std::string & t : twins) fit_stable(t);
#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__)
    for (const std::string & t : twins) cached_minimal_set(t);
    for (const std::string & t : twins) suppressed_status(t);
    if (const std::string h = hift_twin(twins); !h.empty()) policy_disabled_status(h);
    for (const std::string & t : twins) os_floor(t);
    for (const std::string & t : twins) cfm_rollback_charge(t);
    for (const std::string & t : twins) epsilon_match(t);
    for (const std::string & t : twins) refused_match_replanned(t);
    for (const std::string & t : twins) loaded_file_matched(t);
    mtl_mismatch_reason(twins);
    runner_path_refusal();
    if (!twins.empty()) {
        status_os_floor(twins.front());
        fit_json_error_unassessed(twins.front());
    }
    if (const std::string e = encoder_twin_of(twins); !e.empty()) facts_follow_replacement(e);
    if (const std::string h = hift_twin(twins); !h.empty()) {
        ignore_prebuilt_scoped(h);
        bound_to_load(h);
        unwind_oom_recorded(h);
        rebound_on_replacement(h);
        cli_bind_never_throws(h);
        cli_set_follows_load(h);
        plan_bound_to_weights(h);
        resource_failure_keeps_artifact(h);
        if (const std::string e = encoder_twin_of(twins); !e.empty()) first_demand_adopts(e, h);
        if (const std::string c = stage_twin(twins, cb::s3gen_stage::cfm); !c.empty()) {
            overlap_lost_on_replacement(c, h);
        }
    }
#endif
    if (g_failures) {
        std::fprintf(stderr, "test-chatterbox-coreml-generated: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test-chatterbox-coreml-generated: ok");
    return 0;
}

// ---------------------------------------------------------------- device --

#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__)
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

    // Without a generated route the budget plays no part: use = off and
    // generate = never keep today's ggml verdict under any budget.
    for (const char * how : {"use = off", "generate = never"}) {
        tts_cpp::chatterbox::FitOptions g = fit;
        g.coreml = CoremlOptions{};
        g.coreml.cache_dir = cache.string();
        if (std::string(how) == "use = off") g.coreml.use = CoremlOptions::Use::off;
        else g.coreml.generate = CoremlOptions::Generate::never;
        const tts_cpp::FitResult unbudgeted = tts_cpp::chatterbox::fit_params(g);
        g.coreml.memory_budget_bytes = 1 << 20;
        const tts_cpp::FitResult tight = tts_cpp::chatterbox::fit_params(g);
        std::printf("[fit] %s with a 1 MiB budget: %s (without: %s)\n", how, tight.reason.c_str(),
                    unbudgeted.reason.c_str());
        require(unbudgeted.fits && tight.fits && tight.coreml.route == "none" && tight.coreml.disabled_reason.empty(),
                std::string(how) + ": a budget does not touch the ggml verdict");
    }

    tts_cpp::chatterbox::EngineOptions e;
    e.t3_gguf_path = t3;
    e.s3gen_gguf_path = s3gen;
    e.n_gpu_layers = 99;
    e.coreml.cache_dir = cache.string();
    e.coreml.memory_budget_bytes = (int64_t) (required + plain.coreml.bytes / 2);
    cb::coreml_test().tracing = true;
    cb::coreml_test().clear_events();
    auto probed = [] {
        const auto ev = cb::coreml_test().events();
        return std::count(ev.begin(), ev.end(), std::string("engine fit probe"));
    };
    {
        tts_cpp::chatterbox::Engine engine(e);
        const Json status = Json::parse(engine.coreml_status());
        std::printf("[fit] near-budget Engine status: %s\n", status.dump().c_str());
        size_t memory = 0, slots = 0;
        for (const Json & st : status.at("stages")) {
            slots += st.at("route") != "none" ? 1 : 0;
            memory += st.at("state") == "disabled" && st.value("reason", "") == "memory" ? 1 : 0;
        }
        require(slots == 0, "the degraded Engine has no sidecar slots");
        require(memory == (size_t) cb::S3GEN_STAGES, "the degraded Engine lists every S3Gen stage disabled (memory)");
        const Json group = Json::parse(engine.coreml_construction());
        require(group.at("success").get<bool>() && group.at("skipped_route_none").size() == (size_t) cb::S3GEN_STAGES,
                "the degraded Engine's construction group succeeds and lists the stages it skipped");
        require(probed() == 1, "an Engine with a budget on the generated route measures fit once");
    }
    s3gen_unload();
    // A budget without a generated route measures nothing.
    cb::coreml_test().clear_events();
    e.coreml.use = CoremlOptions::Use::off;
    {
        tts_cpp::chatterbox::Engine engine(e);
        require(probed() == 0, "an Engine with a budget and no generated route measures no fit");
    }
    s3gen_unload();
    cb::coreml_test().tracing = false;
}

// A prebuilt HiFT bundle next to the GGUF while the encoder and CFM still
// generate: the route is prebuilt (fit does not price that stage), and a
// budget still holds the generated stages to their envelope. A budget between
// the ggml projection and that projection plus the generated stages'
// envelope degrades to ggml, in the projection the CLI applies and in an
// Engine constructed with it (one fit probe, every stage disabled for memory).
void mixed_budget(const std::string & t3, const std::string & mixed, const fs::path & cache) {
    const int failures = g_failures;
    CoremlOptions o;
    o.cache_dir = cache.string();
    require(cb::coreml_route_for_fit(mixed, o).route == "prebuilt", "an adjacent HiFT bundle makes the route prebuilt");
    // The generated stages' envelope: their resident parts plus the largest
    // transient, with the templates' margin.
    uint64_t resident = 0, transient = 0;
    double margin = 0.0;
    int generated = 0;
    for (const cb::coreml_stage_charge & c : cb::coreml_stage_charges(mixed, o)) {
        if (c.route != "generate") continue;
        ++generated;
        resident += c.resident_bytes;
        transient = std::max({transient, c.prepare_bytes, c.load_bytes});
        margin = std::max(margin, c.margin);
    }
    const uint64_t envelope = (uint64_t) std::ceil((double) (resident + transient) * margin);
    require(generated == 2 && envelope > 0, "the encoder and CFM still generate beside the prebuilt HiFT");
    tts_cpp::chatterbox::FitOptions fit;
    fit.t3_gguf_path = t3;
    fit.s3gen_gguf_path = mixed;
    fit.n_gpu_layers = 99;
    fit.coreml = o;
    fit.coreml.use = CoremlOptions::Use::off;
    const tts_cpp::FitResult plain = tts_cpp::chatterbox::fit_params(fit);
    require(plain.status != tts_cpp::FitStatus::Error, "the ggml projection");
    uint64_t required = plain.device.total_bytes + fit.margin_bytes;
    if (plain.device_shares_host_memory) required += plain.host_bytes;
    require(required + envelope <= plain.device_free_bytes, "this host fits the ggml projection and the generated stages");
    const int64_t halfway = (int64_t) (required + envelope / 2);
    std::printf("[mixed] ggml %.1f MiB, generated encoder and CFM %.1f MiB, budget %.1f MiB\n", mib(required),
                mib(envelope), mib((uint64_t) halfway));
    fit.coreml = o;
    fit.coreml.memory_budget_bytes = halfway;
    check(cb::coreml_memory_degrades(fit),
          "mixed stages: a budget only the ggml projection fits degrades to ggml (the CLI's check)");
    fit.coreml.memory_budget_bytes = (int64_t) (required + envelope + (64ull << 20));
    check(!cb::coreml_memory_degrades(fit),
          "mixed stages: a budget above the ggml projection plus the generated stages keeps Core ML");

    tts_cpp::chatterbox::EngineOptions e;
    e.t3_gguf_path = t3;
    e.s3gen_gguf_path = mixed;
    e.n_gpu_layers = 99;
    e.coreml = o;
    e.coreml.memory_budget_bytes = halfway;
    cb::coreml_test().tracing = true;
    cb::coreml_test().clear_events();
    {
        tts_cpp::chatterbox::Engine engine(e);
        const Json status = Json::parse(engine.coreml_status());
        std::printf("[mixed] Engine status: %s\n", status.dump().c_str());
        size_t memory = 0, slots = 0;
        for (const Json & st : status.at("stages")) {
            slots += st.at("route") != "none" ? 1 : 0;
            memory += st.at("state") == "disabled" && st.value("reason", "") == "memory" ? 1 : 0;
        }
        const auto events = cb::coreml_test().events();
        const auto probes = std::count(events.begin(), events.end(), std::string("engine fit probe"));
        check(probes == 1 && slots == 0 && memory == (size_t) cb::S3GEN_STAGES,
              "mixed stages: an Engine with that budget measures fit once and runs every S3Gen stage on ggml (" +
                  std::to_string(probes) + " probe(s), " + std::to_string(slots) + " slot(s))");
        // An Engine that kept Core ML is loading the prebuilt bundle: let it
        // finish before the fixture's directory goes.
        engine.coreml_wait();
    }
    s3gen_unload();
    cb::coreml_test().tracing = false;
    require(g_failures == failures, "the budget holds the generated stages beside a prebuilt one");
}

// Core ML failing to allocate a feature buffer while a loaded generated
// function is bound is a resource failure: transient, the published
// artifacts stay where they are (nothing quarantined), and a new set loads
// every minimal function from them (route cached, all ready).
void binding_allocation_failure(const std::string & source, const fs::path & cache) {
    CoremlOptions o;
    o.cache_dir = cache.string();
    o.prewarm = CoremlOptions::Prewarm::minimal;
    o.wait = CoremlOptions::Wait::construct;
    auto set = cb::s3gen_sidecars::create(source, o);
    require(set != nullptr, "a set on the published artifacts");
    moss_coreml_test_fail_next_binding_allocation();
    set->start_construction();
    const Json failed = Json::parse(set->construction_json());
    set.reset();
    bool transient = false;
    for (const Json & st : failed.at("slots")) {
        transient = transient || (st.at("error_class") == "transient" && st.at("error").is_string() &&
                                  st.at("error").get<std::string>().find("feature buffers") != std::string::npos);
    }
    size_t quarantined = 0;
    std::error_code ec;
    for (const auto & e : fs::directory_iterator(cache / "qvac-coreml-v1" / "quarantine", ec)) {
        (void) e;
        ++quarantined;
    }
    auto again = cb::s3gen_sidecars::create(source, o);
    require(again != nullptr, "a second set on the published artifacts");
    again->start_construction();
    const Json group = Json::parse(again->construction_json());
    bool all_cached = group.at("success").get<bool>() && !group.at("slots").empty();
    for (const Json & st : group.at("slots")) {
        all_cached = all_cached && st.at("state") == "ready" && st.at("route") == "cached";
    }
    std::printf("[binding] resource failure: transient=%d quarantined=%zu, then %s\n", transient ? 1 : 0, quarantined,
                group.dump().c_str());
    require(transient && quarantined == 0 && all_cached,
            "a binding allocation failure is transient and the publication stays usable");
    again.reset();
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
    // The public fit verdict before anything is generated (with a T3).
    auto public_fit = [&] {
        tts_cpp::chatterbox::FitOptions f;
        f.t3_gguf_path = t3;
        f.s3gen_gguf_path = source;
        f.n_gpu_layers = 99;
        f.coreml = o;
        const tts_cpp::FitResult r = tts_cpp::chatterbox::fit_params(f);
        return r.reason + "|" + r.coreml.route + "|" + std::to_string(r.coreml.bytes) + "|" +
               (r.coreml.validated ? "validated" : "") + "|" + r.coreml.disabled_reason;
    };
    const std::string fit_before = t3.empty() ? std::string() : public_fit();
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
    if (!t3.empty()) {
        // The same verdict and charge after the publication with the real
        // warm hints this run wrote, and with every hint stale.
        const std::string after = public_fit();
        std::printf("[fit] before %s, after %s\n", fit_before.c_str(), after.c_str());
        require(after == fit_before, "fit is the same after the generation, with fresh hints");
        int rewritten = 0;
        std::error_code ec;
        for (const auto & h : fs::recursive_directory_iterator(cache / "qvac-coreml-v1" / "hints", ec)) {
            if (h.path().extension() != ".json") continue;
            std::optional<pcm::detail::HintRecord> rec = pcm::detail::read_hint(h.path().string());
            if (!rec) continue;
            rec->stale_until_s = pcm::detail::unix_now_s() + 365LL * 24 * 3600;
            rewritten += pcm::detail::write_hint(h.path().string(), *rec) ? 1 : 0;
        }
        require(rewritten >= 15 && public_fit() == fit_before, "fit is the same with every hint stale");
    }
    for (int s = 0; s < cb::S3GEN_STAGES; ++s) {
        require(!artifacts[s].empty() && fs::exists(fs::path(artifacts[s]) / "weights" / "weight.bin"),
                std::string("the generated ") + cb::to_string((cb::s3gen_stage) s) + " artifact");
        std::printf("  %s: %s\n", cb::to_string((cb::s3gen_stage) s), artifacts[s].c_str());
    }
    set.reset();
    binding_allocation_failure(source, cache);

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
    if (!t3.empty()) {
        near_budget(t3, source, root.path / "budget-cache");
        mixed_budget(t3, stage_dir(root.path, gguf, artifacts, {(int) cb::s3gen_stage::hift}, "mixed"),
                     root.path / "mixed-cache");
    }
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

    // The baseline once the footprint settles under the ggml S3Gen, a call
    // on each shape the schedule runs per read (settle_baseline). It comes
    // before the set: the ggml calls load the S3Gen weights through the
    // path, so the set is the shared one the schedule's calls acquire (a set
    // made before any load is the caller's own and never does work). A pass
    // takes about 4 s on the M2, so the wait may take 90 s here. The ggml
    // S3Gen's footprint moves by up to 12.2 MiB from one pass to the next with
    // no trend on the M2, so the reads need only stay within 24 MiB; the base
    // counts only for the whole run and the steady state, hundreds of MiB
    // inside their charges.
    qm::settle_rule rule;
    rule.timeout = std::chrono::milliseconds(90000);
    rule.tolerance = 24ull << 20;
    const qm::settled_baseline settled = qm::settle_baseline(
        [&] {
            for (const auto & t : calls) synthesize(source, t, root.path / "source", true, -1);
            return true;
        },
        rule);
    std::printf("  baseline: %s\n", qm::settle_report(settled).c_str());
    require(settled.status != qm::settle_status::never_settled,
            "memory schedule: the footprint never settled (" + qm::settle_report(settled) + ")");
    const uint64_t base = settled.base;
    const bool base_ok = settled.status == qm::settle_status::settled;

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
                         "\",\"base\":" + std::to_string(base) + ",\"settle_ms\":" +
                         std::to_string(settled.waited.count()) + ",\"settle_calls\":" + std::to_string(settled.calls);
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

#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__)
// --warm-calls: in-memory-ready S3Gen timing. Loads the S3Gen weights,
// readies every sidecar function of the GGUF's route (prewarm all, wait
// construct: generated from the GGUF into DIR, or the prebuilt ones next to
// it; --ignore-prebuilt plans the generated route beside them), then makes
// one warm-up call and `calls` timed S3Gen calls of `tokens` speech tokens in
// this process, verbose, so every call prints its stages' times and backends.
// Each call ends with a line "[call i] ms=... backend=...".
int warm_calls(const std::string & gguf, const std::string & cache, int calls, int tokens, bool ignore_prebuilt) {
    if (auto skip = skip_unless_generation()) return *skip;
    require(s3gen_preload(gguf, 99, "") == 0, "S3Gen preload");
    CoremlOptions o;
    o.ignore_prebuilt = ignore_prebuilt;
    o.cache_dir = cache;
    o.prewarm = CoremlOptions::Prewarm::all;
    o.wait = CoremlOptions::Wait::construct;
    const auto t0 = std::chrono::steady_clock::now();
    auto set = cb::s3gen_sidecars::get(gguf, o);
    require(set != nullptr, "a sidecar set");
    set->start_construction();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int ready = 0, slots = 0;
    std::map<std::string, int> routes;
    const Json status = Json::parse(set->status_json());
    for (const Json & st : status.at("stages")) {
        ++slots;
        ready += st.at("state") == "ready" ? 1 : 0;
        ++routes[st.at("route").get<std::string>()];
    }
    std::string route_text;
    for (const auto & [r, n] : routes) route_text += r + "=" + std::to_string(n) + " ";
    std::fprintf(stderr, "[ready] %d of %d functions ready %.1f s after construction; routes %s\n", ready, slots, secs,
                 route_text.c_str());
    if (ready != slots || slots != 15) std::fprintf(stderr, "  status: %s\n", status.dump().c_str());
    require(ready == slots && slots == 15, "every function ready before the timed calls");
    const std::vector<int32_t> speech = fixture_tokens(tokens);
    for (int i = -1; i < calls; ++i) {
        s3gen_synthesize_opts opts;
        opts.s3gen_gguf_path = gguf;
        opts.n_gpu_layers = 99;
        opts.seed = 42;
        opts.coreml = o;
        opts.verbose = true;
        std::vector<float> wav;
        std::string backend;
        opts.pcm_out = &wav;
        opts.s3gen_backend_out = &backend;
        const auto c0 = std::chrono::steady_clock::now();
        require(s3gen_synthesize_to_wav(speech, opts) == 0, "s3gen_synthesize_to_wav failed");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        std::fprintf(stderr, "[call %d] ms=%.1f backend=%s samples=%zu\n", i, ms, backend.c_str(), wav.size());
    }
    set.reset();
    s3gen_unload();
    return 0;
}

// --degrade-budget: the budget (MiB) halfway between the ggml projection
// and the Core ML-inclusive one, which fit's memory-degrade turns into
// ggml, for tts-cli as it runs: with --t3 the T3 and S3Gen pair, else the
// one S3Gen call on --tokens FILE (speech tokens alone). Checks that the
// budget degrades and that one above the Core ML-inclusive projection does
// not, then prints "budget_mib=N".
int degrade_budget(const std::string & s3gen, const std::string & t3, const std::string & tokens_file,
                   const std::string & cache) {
    tts_cpp::chatterbox::FitOptions fit;
    fit.t3_gguf_path = t3;
    fit.s3gen_gguf_path = s3gen;
    fit.n_gpu_layers = 99;
    fit.coreml.cache_dir = cache;
    int tokens = -1;
    if (t3.empty()) {
        std::ifstream in(tokens_file);
        tokens = 0;
        for (long v; in >> v;) ++tokens;
    }
    const cb::coreml_memory_projection p = cb::project_coreml_memory(fit, tokens);
    require(p.assessed && p.generate && p.coreml_bytes > 0, "a projection of the generated route");
    const uint64_t budget_mib = (p.ggml_bytes + p.coreml_bytes / 2) >> 20;
    require(p.ggml_bytes + p.coreml_bytes <= p.device_free, "this host fits the Core ML-inclusive projection");
    fit.coreml.memory_budget_bytes = (int64_t) (budget_mib << 20);
    require(cb::coreml_memory_degrades(fit, tokens), "the halfway budget degrades");
    fit.coreml.memory_budget_bytes = (int64_t) (p.ggml_bytes + p.coreml_bytes + (64ull << 20));
    require(!cb::coreml_memory_degrades(fit, tokens), "a budget above both projections keeps Core ML");
    std::fprintf(stderr, "ggml %.1f MiB, Core ML %.1f MiB, free %.1f MiB\n", mib(p.ggml_bytes), mib(p.coreml_bytes),
                 mib(p.device_free));
    std::printf("budget_mib=%llu\n", (unsigned long long) budget_mib);
    return 0;
}
#endif

int main(int argc, char ** argv) {
    try {
        std::vector<std::string> twins;
        std::string generated, t3, memory_dir, memory_gguf, degrade, tokens_file, cache_dir, warm, unwind_oom;
        int calls = 5, warm_tokens = 200;
        bool ignore_prebuilt = false;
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
            } else if (a == "--degrade-budget" && i + 1 < argc) {
                degrade = argv[++i];
            } else if (a == "--tokens" && i + 1 < argc) {
                tokens_file = argv[++i];
            } else if (a == "--cache-dir" && i + 1 < argc) {
                cache_dir = argv[++i];
            } else if (a == "--warm-calls" && i + 1 < argc) {
                warm = argv[++i];
            } else if (a == "--calls" && i + 1 < argc) {
                calls = std::atoi(argv[++i]);
            } else if (a == "--speech-tokens" && i + 1 < argc) {
                warm_tokens = std::atoi(argv[++i]);
            } else if (a == "--ignore-prebuilt") {
                ignore_prebuilt = true;
            } else if (a == "--unwind-oom" && i + 1 < argc) {
                unwind_oom = argv[++i];
            } else {
                throw std::runtime_error("unknown argument " + a);
            }
        }
        if (!unwind_oom.empty()) {
#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__)
            return unwind_oom_child(unwind_oom);
#else
            std::puts("SKIP: built without TTS_CPP_COREML");
            return SKIP;
#endif
        }
        if (!warm.empty()) {
#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__)
            unset_coreml_env();
            return warm_calls(warm, cache_dir, calls, warm_tokens, ignore_prebuilt);
#else
            std::puts("SKIP: built without TTS_CPP_COREML");
            return SKIP;
#endif
        }
        if (!degrade.empty()) {
#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__)
            unset_coreml_env();
            return degrade_budget(degrade, t3, tokens_file, cache_dir);
#else
            std::puts("SKIP: built without TTS_CPP_COREML");
            return SKIP;
#endif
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
