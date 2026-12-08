// The CosyVoice3 front-end, F0 and HiFT Core ML routes and their fit envelope
// do not depend on the cache.
//
//   test-cosyvoice-fit-stable --flow FLOW.gguf --hift HIFT.gguf
//                             [--model-dir DIR --fit [--llm LLM.gguf]
//                              [--voice VOICE.gguf]] [--cache-dir DIR]
//
// The routes (prebuilt | generate | none) are decided from the options, OS,
// build, template match and a prebuilt sidecar's presence, never from the
// cache, so fit is the same before and after the first generation. This
// checks cosyvoice_plan_coreml (and, with --fit, cosyvoice::fit_params on the
// model directory) on an empty cache directory against a cache holding what a
// generation of the three stages leaves behind, then the same cache with
// non-stale warm hints and with stale ones, written where the runtime looks
// for them (fit_stable_cache.h).
//
// With --cache-dir DIR (a cache a real run populated) DIR itself is compared
// as it is and left untouched; it is then copied to scratch and the hint
// cases run on the copy.
//
// --flow and --hift may be twins of the templates' reference manifests (only
// the routes are checked) or the real GGUFs.
//
// With --fit (a model directory with the four GGUFs fit reads: the LM, flow,
// HiFT and voice; --llm and --voice override the first and last) the
// empty-cache fit must succeed on the generated route, and the public verdict
// (status, reason, route, charge, the ggml-only and Core ML verdicts and
// memory-degrade) must be the same in every cache state. It then checks
// memory-degrade at the budget boundary: a budget equal to the Core
// ML-inclusive requirement keeps Core ML, one byte less drops it, and an
// Engine made with each budget keeps or disables its three stages the same
// way.
//
// Always (no GGUF needed): the memory-degrade decision itself on a table of
// budgets around the inclusive requirement.

#include "cosyvoice_coreml_cli.h"
#include "cosyvoice_coreml_stages.h"
#include "cosyvoice_fit_internal.h"
#include "tts-cpp/cosyvoice/engine.h"
#include "tts-cpp/cosyvoice/fit.h"
#include "test_env_portable.h"
#include "fit_stable_cache.h"
#include "json.hpp"

#ifdef TTS_CPP_USE_COREML
#include "qvac_coreml/generation.h"
#include "qvac_coreml/manager.h"
#endif
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
namespace fsc = qvac_coreml_fit_stable;

namespace {

int g_failures = 0;

void check(bool ok, const std::string & what) {
    fprintf(stderr, "  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

std::string describe(const cosyvoice_coreml_plan & p) {
    std::string s = std::to_string(p.envelope_bytes) + "|" + (p.validated ? "validated" : "unvalidated");
    for (const cosyvoice_stage_route & r : p.stages) {
        s += "|" + r.route + ":" + r.state + ":" + r.reason + ":" + r.compute_units + ":" +
             std::to_string(r.resident_bytes) + ":" + std::to_string(r.prepare_peak_bytes) + ":" +
             std::to_string(r.load_peak_bytes) + ":" + std::to_string(r.ane_compile_reserve_bytes);
    }
    return s;
}

std::string describe(const tts_cpp::FitResult & f) {
    return std::to_string(static_cast<int>(f.status)) + "|" + f.reason + "|" + (f.fits ? "fits" : "no-fit") + "|" +
           f.coreml.route + "|" + std::to_string(f.coreml.bytes) + "|" +
           (f.coreml.validated ? "validated" : "unvalidated") + "|ggml-only " +
           (f.coreml.ggml_only_fits ? "fits" : "no-fit") + "|coreml " + (f.coreml.fits ? "fits" : "no-fit") + "|" +
           f.coreml.disabled_reason;
}

// The per-stage states of Engine::coreml_status(). A stage is counted idle or
// disabled only by its own "state" field; a status that does not parse, or
// has no stages, counts nothing.
struct stage_states {
    int stages = 0, idle = 0, disabled = 0;
};

stage_states stage_states_of(const std::string & status) {
    stage_states r;
    const nlohmann::json j = nlohmann::json::parse(status, nullptr, /*allow_exceptions=*/false);
    if (!j.is_object() || !j.contains("stages") || !j["stages"].is_array()) return r;
    for (const nlohmann::json & st : j["stages"]) {
        ++r.stages;
        const std::string state = st.value("state", std::string());
        if (state == "idle") ++r.idle;
        if (state == "disabled") ++r.disabled;
    }
    return r;
}

// The status strings an Engine prints for a kept (idle) and a memory-degraded
// (disabled) set of stages, and ones that must count as neither.
void check_stage_states_parse() {
    auto status = [](const char * a, const char * b, const char * c) {
        return std::string("{\"schema\":1,\"stages\":[{\"stage\":\"frontend\",\"state\":\"") + a +
               "\",\"route\":\"none\"},{\"stage\":\"f0\",\"state\":\"" + b +
               "\",\"route\":\"none\"},{\"stage\":\"hift\",\"state\":\"" + c + "\",\"route\":\"none\"}]}";
    };
    const stage_states idle = stage_states_of(status("idle", "idle", "idle"));
    const stage_states off = stage_states_of(status("disabled", "disabled", "disabled"));
    const stage_states mixed = stage_states_of(status("idle", "disabled", "unsupported(os)"));
    const stage_states none = stage_states_of("{}");
    const stage_states bad = stage_states_of("not json");
    check(idle.stages == 3 && idle.idle == 3 && idle.disabled == 0 && off.stages == 3 && off.disabled == 3 &&
              off.idle == 0 && mixed.idle == 1 && mixed.disabled == 1 && none.stages == 0 && bad.stages == 0,
          "Engine status: stage states are read per stage");
}

// Memory-degrade on the generated route: Core ML is dropped only when the
// Core ML-inclusive requirement exceeds the budget (inclusive) while the ggml
// one fits it. With a budget on a generated route every verdict (ggml-only,
// Core ML-inclusive and the final one) is taken against min(free, budget), so
// fit never approves more than the caller allowed; the budget never raises
// what the device has free.
void check_degrade_decision() {
    constexpr uint64_t REQUIRED = 1000, COREML = 400, FREE = 10000;
    struct row {
        std::optional<int64_t> budget;
        bool generate;
        bool degraded;
        uint64_t charged;
        bool ggml_only_fits, coreml_fits, fits;
        uint64_t capacity;
    };
    const row rows[] = {
        {std::nullopt, true, false, REQUIRED + COREML, true, true, true, FREE},
        // at the requirement: kept
        {(int64_t) (REQUIRED + COREML), true, false, REQUIRED + COREML, true, true, true, REQUIRED + COREML},
        // one byte under: degraded, and the Core ML-inclusive verdict fails
        {(int64_t) (REQUIRED + COREML - 1), true, true, REQUIRED, true, false, true, REQUIRED + COREML - 1},
        // only ggml fits
        {(int64_t) REQUIRED, true, true, REQUIRED, true, false, true, REQUIRED},
        // neither fits the budget: nothing to save, and nothing is approved
        {(int64_t) REQUIRED - 1, true, false, REQUIRED + COREML, false, false, false, REQUIRED - 1},
        {(int64_t) 0, true, false, REQUIRED + COREML, false, false, false, 0},
        // no generated route: the budget is not consulted
        {(int64_t) (REQUIRED + COREML - 1), false, false, REQUIRED, true, true, true, FREE},
        {(int64_t) (FREE * 2), true, false, REQUIRED + COREML, true, true, true, FREE},
    };
    for (const row & r : rows) {
        const cosyvoice_coreml_fit_verdict v = cosyvoice_decide_coreml_fit(REQUIRED, COREML, r.generate, FREE, r.budget);
        check(v.degraded == r.degraded && v.charged == r.charged && v.ggml_only_fits == r.ggml_only_fits &&
                  v.coreml_fits == r.coreml_fits && v.fits == r.fits && v.capacity == r.capacity,
              "memory-degrade at budget " + (r.budget ? std::to_string(*r.budget) : std::string("unset")) +
                  (r.generate ? " (generated route)" : " (no generated route)") + ": degraded " +
                  (v.degraded ? "yes" : "no") + ", charged " + std::to_string(v.charged) + ", ggml-only " +
                  (v.ggml_only_fits ? "fits" : "no-fit") + ", Core ML " + (v.coreml_fits ? "fits" : "no-fit") +
                  ", verdict " + (v.fits ? "fits" : "no-fit") + ", capacity " + std::to_string(v.capacity));
    }
    // The device's free memory caps the budget: with less free than the
    // Core ML-inclusive requirement, a larger budget still degrades.
    const cosyvoice_coreml_fit_verdict tight =
        cosyvoice_decide_coreml_fit(REQUIRED, COREML, true, REQUIRED + COREML - 1, (int64_t) FREE);
    check(tight.degraded && tight.fits && tight.ggml_only_fits && !tight.coreml_fits &&
              tight.capacity == REQUIRED + COREML - 1,
          "memory-degrade: the free memory caps a larger budget");
}

// cosyvoice-fit-params resolves the Core ML route options and the cache
// default exactly as cosyvoice-cli does, so fit charges the sidecars the CLI
// will generate: with the defaults (the Application Support cache on macOS),
// with explicit options, and with QVAC_COREML_CACHE_DIR set.
void check_cli_cache_agreement() {
    struct saved_env {
        const char * name;
        std::optional<std::string> value;
        explicit saved_env(const char * n) : name(n) {
            if (const char * v = std::getenv(n)) value = v;
        }
        ~saved_env() {
            if (value) setenv(name, value->c_str(), 1);
            else unsetenv(name);
        }
    } home("HOME"), shared("QVAC_COREML_CACHE_DIR");
    auto synthesis = [](std::vector<std::string> args) {
        args.insert(args.begin(), "cosyvoice-cli");
        std::vector<char *> argv;
        for (std::string & a : args) argv.push_back(a.data());
        cosyvoice_cli::coreml_args coreml;
        for (int i = 1; i < (int) argv.size(); ++i) cosyvoice_cli::parse_coreml_arg(i, (int) argv.size(), argv.data(), coreml);
        tts_cpp::cosyvoice::EngineOptions eo;
        cosyvoice_cli::apply_coreml_args(coreml, eo);
        return eo;
    };
    auto fit_cli = [](std::vector<std::string> args, int & rc) {
        args.insert(args.begin(), {"cosyvoice-fit-params", "--llm", "l.gguf", "--flow", "f.gguf", "--hift", "h.gguf",
                                   "--voice", "v.gguf"});
        std::vector<char *> argv;
        for (std::string & a : args) argv.push_back(a.data());
        tts_cpp::cosyvoice::FitOptions fo;
        bool json = false;
        rc = cosyvoice_fit_parse_cli((int) argv.size(), argv.data(), fo, json);
        return fo;
    };
    struct scenario {
        const char * what;
        std::vector<std::string> args;
        const char * env_cache;
        std::optional<std::string> expected;
    };
    const std::string home_dir = "/nonexistent/cosyvoice-fit-home";
#if defined(__APPLE__)
    const std::optional<std::string> default_cache = home_dir + "/Library/Application Support/qvac-speech/coreml";
#else
    const std::optional<std::string> default_cache = std::nullopt;
#endif
    const scenario scenarios[] = {
        {"defaults", {}, nullptr, default_cache},
        {"explicit options",
         {"--coreml-cache-dir", "/explicit/cache", "--coreml-units", "cpu_only", "--coreml-ignore-prebuilt"},
         nullptr,
         std::string("/explicit/cache")},
        {"QVAC_COREML_CACHE_DIR set", {}, "/env/cache", std::nullopt},
    };
    setenv("HOME", home_dir.c_str(), 1);
    for (const scenario & sc : scenarios) {
        if (sc.env_cache) setenv("QVAC_COREML_CACHE_DIR", sc.env_cache, 1);
        else unsetenv("QVAC_COREML_CACHE_DIR");
        int rc = 0;
        const tts_cpp::cosyvoice::EngineOptions eo = synthesis(sc.args);
        const tts_cpp::cosyvoice::FitOptions fo = fit_cli(sc.args, rc);
        auto show = [](const std::optional<std::string> & v) { return v ? *v : std::string("(unset)"); };
        check(rc == -1 && fo.coreml.cache_dir == eo.coreml.cache_dir && eo.coreml.cache_dir == sc.expected &&
                  fo.coreml.compute_units == eo.coreml.compute_units &&
                  fo.coreml_ignore_prebuilt == eo.coreml_ignore_prebuilt,
              std::string("cosyvoice-fit-params and cosyvoice-cli agree on the Core ML options (") + sc.what +
                  "): fit cache " + show(fo.coreml.cache_dir) + ", synthesis cache " + show(eo.coreml.cache_dir) +
                  ", units " + show(fo.coreml.compute_units) + " / " + show(eo.coreml.compute_units));
    }
}

constexpr const char * TEMPLATE_IDS[COSYVOICE_STAGE_COUNT] = {
    "cosyvoice3-frontend-f1024", "cosyvoice3-hift-f0-m512", "cosyvoice3-hift-m512"};

// The templates' charges under cpu_and_ane (the default) and the envelope fit
// charges. Each constant is 1.25 x the largest value measured over every
// overlapped generated-schedule run on the validated hosts, rounded up to
// 8 MiB, so the envelope's own margin is 1.0 (template.json memory.measured):
//   resident  weights + 2 x I/O, and for HiFT the workspace that makes the
//             three cover 1.25 x the steady state over the warm ggml baseline
//             (203.8 MiB, M2);
//   prepare   generation_peak_bytes + 8 MiB + compile_peak_bytes (largest
//             prepares 13.4, 11.2 and 48.1 MiB, M4 Max);
//   load      load_peak_bytes.cpu_and_ane (largest loads 3.2, 7.1 and 125.5 MiB, M4 Max);
//   reserve   ane_compile_reserve_bytes, shared across stages. The absolute
//             compiler peak during any stage load was 1066.6 MiB on M4 Max.
// The envelope is the resident parts summed plus the largest one-off charge
// (HiFT's load). A change of a template's memory changes these on purpose.
struct stage_charges {
    uint64_t resident, prepare, load, reserve;
};
constexpr uint64_t ANE_COMPILER_RESERVE = 1336 * (1ull << 20);
[[maybe_unused]] constexpr stage_charges CHARGES[COSYVOICE_STAGE_COUNT] = {
    {2896032, 25165824, 8388608, ANE_COMPILER_RESERVE},
    {7287552, 16777216, 16777216, ANE_COMPILER_RESERVE},
    {260046848, 67108864, 167772160, ANE_COMPILER_RESERVE},
};
[[maybe_unused]] constexpr uint64_t ENVELOPE = 2896032 + 7287552 + 260046848 + 167772160;  // 417.7 MiB

void template_charges(const cosyvoice_coreml_plan & p) {
#if defined(TTS_CPP_USE_COREML) && defined(__APPLE__) && TARGET_OS_OSX
    namespace pcm = QVAC_COREML_NS;
    const bool generator = pcm::generation::built();
    const bool os_supported = pcm::os_at_least(pcm::Manager::instance()->os_version(), 15, 0);
    if (!generator || !os_supported) {
        bool fallback = true;
        for (const cosyvoice_stage_route & r : p.stages) {
            fallback = fallback && r.route == "none" &&
                       (!generator ? r.state == "absent" && r.reason == "no sidecar"
                                   : r.state == "unsupported" && r.reason == "os");
        }
        check(fallback, std::string("template charges: ") + (!generator ? "no generator in this build" : "macOS before 15") +
                            ", so every route is none");
        return;
    }
    bool generate = true;
    for (const cosyvoice_stage_route & r : p.stages) generate = generate && r.route == "generate" && r.compute_units == "cpu_and_ane";
    // A macOS 15+ build with the generator generates every stage under
    // cpu_and_ane, so a charge it cannot check is a failure, not a skip.
    check(generate, "template charges: every route generate under cpu_and_ane (" + describe(p) + ")");
    if (!generate) return;
    check(p.validated, "every generated stage validated for cpu_and_ane");
    for (int i = 0; i < COSYVOICE_STAGE_COUNT; ++i) {
        const cosyvoice_stage_route & r = p.stages[i];
        const stage_charges & c = CHARGES[i];
        check(r.margin == 1.0 && r.resident_bytes == c.resident && r.prepare_peak_bytes == c.prepare &&
                  r.load_peak_bytes == c.load && r.ane_compile_reserve_bytes == c.reserve,
              std::string("template charges of ") + TEMPLATE_IDS[i] + ": resident " + std::to_string(r.resident_bytes) +
                  ", prepare " + std::to_string(r.prepare_peak_bytes) + ", load " + std::to_string(r.load_peak_bytes) +
                  ", compiler reserve " + std::to_string(r.ane_compile_reserve_bytes) + ", margin " +
                  std::to_string(r.margin));
    }
    check(p.envelope_bytes == ENVELOPE,
          "template envelope " + std::to_string(p.envelope_bytes) + " bytes (expected " + std::to_string(ENVELOPE) + ")");
#else
    fprintf(stderr, "template charges: not checked (no generated route in this build): %s\n", describe(p).c_str());
#endif
}

}  // namespace

int main(int argc, char ** argv) {
    std::string flow, hift, llm, voice, model_dir, given_cache;
    bool fit = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--flow" && i + 1 < argc) flow = argv[++i];
        else if (a == "--hift" && i + 1 < argc) hift = argv[++i];
        else if (a == "--llm" && i + 1 < argc) llm = argv[++i];
        else if (a == "--voice" && i + 1 < argc) voice = argv[++i];
        else if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--cache-dir" && i + 1 < argc) given_cache = argv[++i];
        else if (a == "--fit") fit = true;
    }
    check_degrade_decision();
    check_stage_states_parse();
    check_cli_cache_agreement();
    if (!model_dir.empty()) {
        if (flow.empty()) flow = model_dir + "/cosyvoice3-flow-f32.gguf";
        if (hift.empty()) hift = model_dir + "/cosyvoice3-hift-f32.gguf";
        if (llm.empty()) llm = model_dir + "/cosyvoice3-llm-q8_0.gguf";
        if (voice.empty()) voice = model_dir + "/voice.gguf";
    }
    if (flow.empty() || hift.empty() || !std::ifstream(flow).good() || !std::ifstream(hift).good()) {
        fprintf(stderr, "SKIP: no --flow / --hift GGUF (%s, %s)\n", flow.c_str(), hift.c_str());
        return g_failures ? 1 : 77;
    }
    if (fit && model_dir.empty()) {
        fprintf(stderr, "--fit needs --model-dir\n");
        return 2;
    }
    for (const char * v : {"COSYVOICE_COREML_DISABLE", "COSYVOICE_COREML_STRICT", "COSYVOICE_COREML_COMPUTE_UNITS",
                           "QVAC_COREML_CACHE_DIR"}) {
        unsetenv(v);
    }

    const fs::path scratch = fs::temp_directory_path() /
        ("cosyvoice-fit-stable-" + test_process_tag() + "-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const fs::path empty = scratch / "empty";
    fs::create_directories(empty);

    auto options_at = [](const fs::path & cache) {
        tts_cpp::CoremlOptions o;
        o.cache_dir = cache.string();
        return o;
    };
    auto route_at = [&](const fs::path & cache) { return describe(cosyvoice_plan_coreml(flow, hift, options_at(cache))); };
    auto fit_options = [&](const fs::path & cache, std::optional<int64_t> budget = std::nullopt) {
        tts_cpp::cosyvoice::FitOptions f;
        f.llm_gguf_path = llm;
        f.flow_gguf_path = flow;
        f.hift_gguf_path = hift;
        f.voice_gguf_path = voice;
        f.coreml = options_at(cache);
        f.coreml.memory_budget_bytes = budget;
        return f;
    };
    auto fit_at = [&](const fs::path & cache) { return describe(tts_cpp::cosyvoice::fit_params(fit_options(cache))); };

    const cosyvoice_coreml_plan plan0 = cosyvoice_plan_coreml(flow, hift, options_at(empty));
    template_charges(plan0);
    const std::string route0 = route_at(empty);
    std::string fit0;
    fprintf(stderr, "routes on an empty cache: %s\n", route0.c_str());
    if (fit) {
        const tts_cpp::FitResult r0 = tts_cpp::cosyvoice::fit_params(fit_options(empty));
        fit0 = describe(r0);
        fprintf(stderr, "fit on an empty cache:    %s\n", fit0.c_str());
        // A baseline that failed (an unreadable model, no backend) would make
        // every cache state agree vacuously.
        check(r0.status == tts_cpp::FitStatus::Success && r0.fits && r0.reason == "fits",
              "fit on an empty cache succeeds: " + fit0 + (r0.fits ? "" : "\n" + r0.report));
        if (plan0.any_generate) {
            check(r0.coreml.route == "generate" && r0.coreml.bytes == plan0.envelope_bytes && r0.coreml.fits &&
                      r0.coreml.ggml_only_fits && r0.coreml.disabled_reason.empty(),
                  "fit charges the generated route its template envelope: " + fit0);
            // Memory-degrade at the budget boundary, through fit_params and an
            // Engine made with the same options.
            uint64_t required = r0.device.total_bytes + fit_options(empty).margin_bytes;
            if (r0.device_shares_host_memory) required += r0.host_bytes;
            const uint64_t with_coreml = required + r0.coreml.bytes;
            {
                // A budget under the ggml requirement: neither verdict fits
                // it, so fit refuses even though the device has the memory.
                const int64_t budget = (int64_t) required - 1;
                const tts_cpp::FitResult rn = tts_cpp::cosyvoice::fit_params(fit_options(empty, budget));
                check(!rn.fits && rn.status == tts_cpp::FitStatus::Failure && !rn.coreml.ggml_only_fits &&
                          !rn.coreml.fits && rn.coreml.disabled_reason.empty(),
                      "fit with a budget one byte under the ggml requirement (" + std::to_string(budget) +
                          ") does not fit: " + describe(rn));
            }
            for (const bool under : {false, true}) {
                const int64_t budget = (int64_t) with_coreml - (under ? 1 : 0);
                const std::string at = std::string(under ? "one byte under" : "at") +
                                       " the Core ML-inclusive requirement (" + std::to_string(budget) + ")";
                const tts_cpp::FitResult rb = tts_cpp::cosyvoice::fit_params(fit_options(empty, budget));
                check(rb.fits && rb.coreml.ggml_only_fits && rb.coreml.fits == !under &&
                          rb.coreml.disabled_reason == (under ? "memory" : ""),
                      "fit with a budget " + at + ": " + describe(rb));
                tts_cpp::cosyvoice::EngineOptions eo;
                eo.model_dir = model_dir;
                eo.llm_gguf_path = llm;
                eo.flow_gguf_path = flow;
                eo.hift_gguf_path = hift;
                eo.voice_gguf_path = voice;
                eo.coreml = options_at(empty);
                eo.coreml.prewarm = tts_cpp::CoremlOptions::Prewarm::none;  // nothing is generated
                eo.coreml.memory_budget_bytes = budget;
                try {
                    tts_cpp::cosyvoice::Engine engine(eo);
                    const std::string status = engine.coreml_status();
                    // With prewarm none nothing loads, so a kept generated
                    // stage is idle (its status route stays none until a
                    // sidecar is generated or adopted) and a memory-degraded
                    // one is disabled.
                    const stage_states st = stage_states_of(status);
                    const bool kept = st.stages == COSYVOICE_STAGE_COUNT && st.idle == COSYVOICE_STAGE_COUNT;
                    const bool disabled = st.stages == COSYVOICE_STAGE_COUNT && st.disabled == COSYVOICE_STAGE_COUNT;
                    check(rb.coreml.route == "generate" && (under ? disabled : kept),
                          "an Engine with a budget " + at + (under ? " disables" : " keeps") +
                              " its three stages, as fit does (fit route " + rb.coreml.route + ", disabled reason '" +
                              rb.coreml.disabled_reason + "'): " + status);
                } catch (const std::exception & e) {
                    check(false, "an Engine with a budget " + at + ": " + e.what());
                }
            }
        }
    }

    auto same = [&](const fs::path & cache, const std::string & what) {
        check(route_at(cache) == route0, what + ": routes " + route_at(cache));
        if (fit) {
            const std::string f = fit_at(cache);
            check(f == fit0, what + ": fit " + f);
        }
    };

    fs::path cache;
    if (given_cache.empty()) {
        // What a generation of the three stages leaves: artifacts, memos, used markers.
        cache = scratch / "cache";
        const char * keys[COSYVOICE_STAGE_COUNT] = {"0123456789abcdef0123456789abcde0", "0123456789abcdef0123456789abcde1",
                                                    "0123456789abcdef0123456789abcde2"};
        for (int i = 0; i < COSYVOICE_STAGE_COUNT; ++i) fsc::simulate_generation(cache, TEMPLATE_IDS[i], keys[i]);
        same(cache, "after a generation (artifacts, memos)");
    } else {
        same(given_cache, "populated cache " + given_cache);
        cache = scratch / "copy";
        std::error_code cec;
        fs::copy(given_cache, cache, fs::copy_options::recursive | fs::copy_options::copy_symlinks, cec);
        check(!cec, "copied " + given_cache + " to " + cache.string() + (cec ? ": " + cec.message() : ""));
        same(cache, "a copy of the populated cache");
    }

#ifdef TTS_CPP_USE_COREML
    const std::string units = cosyvoice_plan_coreml(flow, hift, options_at(empty)).stages[0].compute_units;
    const size_t n_artifacts = fsc::artifact_dirs(cache).size();
    int written = fsc::write_hints(cache, units, /*stale=*/false);
    check(n_artifacts > 0 && written == (int) n_artifacts,
          "non-stale hints at the runtime's id for " + std::to_string(written) + " of " + std::to_string(n_artifacts) +
              " artifact(s)");
    same(cache, "with non-stale hints");
    written = fsc::write_hints(cache, units, /*stale=*/true);
    check(n_artifacts > 0 && written == (int) n_artifacts,
          "stale hints at the runtime's id for " + std::to_string(written) + " of " + std::to_string(n_artifacts) +
              " artifact(s)");
    same(cache, "with stale hints");
#else
    fprintf(stderr, "built without TTS_CPP_COREML: hint cases skipped\n");
#endif

    std::error_code ec;
    fs::remove_all(scratch, ec);
    fprintf(stderr, g_failures ? "FAILED (%d)\n" : "OK\n", g_failures);
    return g_failures ? 1 : 0;
}
