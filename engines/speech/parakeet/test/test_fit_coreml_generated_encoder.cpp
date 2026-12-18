// fit_params on a GGUF whose encoder the engine generates (no encoder bundle
// beside it; EOU 120M, TDT 0.6B, CTC 0.6B, Unified RNN-T 0.6B) charges the
// generated encoder's Core ML envelope and reports the generate route, and
// the charge never depends on the cache: an empty cache, a cache holding the
// generated encoder, and that encoder's
// warm hint fresh or stale all give the same Core ML bytes, validation and
// verdicts at free-memory readings at the Core ML-inclusive total and one
// byte under it. The charge is exactly the template's envelope under its
// default units (`all` for EOU, `cpu_and_ane` for the 0.6B encoders),
// recomputed here from template.json. With a bundle beside the GGUF (the
// same file under another name, next to an empty `-encoder.mlmodelc`) no
// generated encoder is charged.
//
// An Engine whose memory budget lies between the ggml-only total and the Core
// ML-inclusive total (one byte under the latter, or half the envelope above
// the former) resolves Core ML off for memory before any load, and its
// encoder stage has no generated route; a budget at the Core ML-inclusive
// total keeps generation on, and its encoder becomes ready from the cache.
// Compute units the template was not validated for (cpu_and_gpu) and
// generate = never charge nothing, report no generate route, and keep the
// encoder stage with the status that says why.
//
// Usage: test-fit-coreml-generated-encoder <model.gguf> <empty cache dir> <template id>
// The GGUF's directory must hold no encoder bundle. Never skips: every check
// needs Core ML generation (macOS 15, the generator built in).

#include "parakeet/engine.h"
#include "parakeet/fit.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace {

constexpr int kGpuLayers = 1;
std::string g_template;
bool g_passed = true;

void check(bool condition, const std::string & label) {
    std::printf("[%s] %s\n", condition ? "ok  " : "FAIL", label.c_str());
    g_passed = g_passed && condition;
}

bool contains(const std::string & text, const char * needle) { return text.find(needle) != std::string::npos; }

parakeet::CoremlOptions coreml_options(const std::string & cache_dir) {
    parakeet::CoremlOptions o;
    o.cache_dir = cache_dir;
    return o;
}

// The FitOptions the Engine's memory-degrade check builds for the same
// options (the default workload), at an injected free-memory reading when
// `free` is set.
parakeet::FitResult project(const std::string & gguf, const parakeet::CoremlOptions & coreml, uint64_t free = 0) {
    parakeet::FitOptions opts;
    opts.model_gguf_path = gguf;
    opts.n_gpu_layers = kGpuLayers;
    opts.coreml = coreml;
    if (free > 0) opts.device_free_bytes = free;
    return parakeet::fit_params(opts);
}

void print(const char * what, const parakeet::FitResult & r) {
    std::printf("%s: ggml %llu, coreml %llu (route %s, fits %d, validated %d), free %llu\n", what,
                (unsigned long long) r.ggml_required_bytes, (unsigned long long) r.coreml.bytes,
                r.coreml.encoder_route.c_str(), r.coreml.fits, r.coreml.validated,
                (unsigned long long) r.device_free_bytes);
}

// The template's envelope under its default units, as the runtime computes
// it: resident (runtime_weight_bytes + 2 x I/O + state + workspace) plus one
// transient, max(generation_peak_bytes + 8 MiB + compile_peak_bytes,
// load_peak_bytes.<units>), times the margin (1.0: the measured constants
// carry the 1.25).
struct Envelope {
    uint64_t bytes = 0;
    double   margin = 0;
};

Envelope template_envelope() {
    std::ifstream in(std::string(PARAKEET_TEST_TEMPLATE_DIR) + "/" + g_template + "/template.json");
    const nlohmann::json j = nlohmann::json::parse(in);
    const nlohmann::json & m = j.at("memory");
    uint64_t io = 0;
    for (const auto & fn : j.at("functions")) {
        for (const char * side : {"inputs", "outputs"}) {
            for (const auto & x : fn.at(side)) {
                uint64_t n = x.value("dtype", std::string("fp32")) == "fp16" ? 2 : 4;
                for (const auto & d : x.at("shape")) n *= d.get<uint64_t>();
                io += n;
            }
        }
    }
    const uint64_t resident = m.at("runtime_weight_bytes").get<uint64_t>() + 2 * io +
                              j.value("state_bytes", uint64_t{0}) + m.value("workspace_bytes", uint64_t{0});
    const uint64_t prepare =
        j.at("generation_peak_bytes").get<uint64_t>() + 8ull * 1024 * 1024 + m.at("compile_peak_bytes").get<uint64_t>();
    const std::string units = j.at("default_compute_units").get<std::string>();
    Envelope e;
    e.bytes = resident + std::max(prepare, m.at("load_peak_bytes").at(units).get<uint64_t>());
    e.margin = m.at("margin").get<double>();
    return e;
}

// The status JSON's encoder stage, or null.
nlohmann::json encoder_stage(const std::string & status) {
    const nlohmann::json j = nlohmann::json::parse(status, nullptr, false);
    if (j.is_discarded() || !j.contains("stages")) return nullptr;
    for (const auto & s : j["stages"]) {
        if (s.value("stage", std::string()) == "encoder") return s;
    }
    return nullptr;
}

std::string field(const nlohmann::json & stage, const char * key) {
    return stage.is_object() && stage.contains(key) && stage[key].is_string() ? stage[key].get<std::string>()
                                                                               : std::string();
}

// The warm-hint records whose artifact is this template's.
std::vector<std::filesystem::path> template_hints(const std::string & cache) {
    std::vector<std::filesystem::path> out;
    std::error_code ec;
    for (const auto & e :
         std::filesystem::directory_iterator(std::filesystem::path(cache) / "qvac-coreml-v1" / "hints", ec)) {
        std::ifstream in(e.path());
        const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
        if (j.is_discarded() || !j.contains("artifact") || !j["artifact"].is_string()) continue;
        if (j["artifact"].get<std::string>().find("/" + g_template + ".") != std::string::npos) {
            out.push_back(e.path());
        }
    }
    return out;
}

nlohmann::json read_json(const std::filesystem::path & path) {
    std::ifstream in(path);
    return nlohmann::json::parse(in, nullptr, false);
}

// The Engine's Core ML status after construction (waiting for it when asked),
// and its construction group in `construction`.
std::string engine_status(const std::string & gguf, parakeet::CoremlOptions coreml,
                          std::string * construction = nullptr) {
    parakeet::EngineOptions opts;
    opts.model_gguf_path = gguf;
    opts.n_gpu_layers = kGpuLayers;
    opts.coreml = std::move(coreml);
    parakeet::Engine engine(opts);
    if (opts.coreml.wait == parakeet::CoremlOptions::Wait::construct) engine.coreml_wait();
    if (construction != nullptr) *construction = engine.coreml_construction_json();
    return engine.coreml_status_json();
}

// The same fit result (charge, route, validation, ggml-only total).
bool same_charge(const parakeet::FitResult & a, const parakeet::FitResult & b) {
    return a.coreml.bytes == b.coreml.bytes && a.coreml.encoder_route == b.coreml.encoder_route &&
           a.coreml.validated == b.coreml.validated && a.ggml_required_bytes == b.ggml_required_bytes;
}

// The GGUF under another name in its own directory, beside an empty encoder
// bundle: the bundle wins over the template, so no generated encoder is
// charged.
void check_bundle_beside(const std::string & gguf, const std::string & cache) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(cache + "-bundle");
    std::error_code ec;
    fs::remove_all(dir, ec);
    bool staged = fs::create_directories(dir / "model-encoder.mlmodelc", ec);
    fs::create_symlink(fs::absolute(gguf), dir / "model.gguf", ec);
    staged = staged && !ec;
    const parakeet::FitResult r = project((dir / "model.gguf").string(), coreml_options(cache));
    print("bundle beside the GGUF", r);
    check(staged && r.status != parakeet::FitStatus::Error && r.coreml.encoder_route != "generate",
          "a bundle beside the GGUF: no generated encoder is charged (route " + r.coreml.encoder_route + ")");
    fs::remove_all(dir, ec);
}

// The returned verdicts at free-memory readings at the Core ML-inclusive
// total and one byte under it: the ggml-only verdict passes, the Core ML one
// passes exactly when the reading covers the total.
void check_verdicts(const std::string & gguf, const std::string & cache, const char * state, uint64_t at_charge) {
    for (const uint64_t free : {at_charge, at_charge - 1}) {
        const parakeet::FitResult r = project(gguf, coreml_options(cache), free);
        const bool covers = free == at_charge;
        check(r.device_free_bytes == free && r.ggml_only_fits && r.coreml.fits == covers &&
                  r.coreml.encoder_route == "generate",
              std::string(state) + (covers ? ", free = the total" : ", free = the total - 1") +
                  ": ggml-only passes, the Core ML verdict " + (covers ? "passes" : "fails"));
    }
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <empty cache dir> <template id>\n", argv[0]);
        return 2;
    }
    const std::string gguf = argv[1];
    const std::string cache = argv[2];
    g_template = argv[3];
    std::error_code ec;
    std::filesystem::remove_all(cache, ec);

    const Envelope envelope = template_envelope();
    std::printf("template %s: envelope %llu bytes, margin %.2f\n", g_template.c_str(),
                (unsigned long long) envelope.bytes, envelope.margin);
    check(envelope.margin == 1.0, "the template's memory.margin is 1.0 (the constants carry the 1.25)");

    // An empty cache.
    const parakeet::FitResult before = project(gguf, coreml_options(cache));
    print("empty cache", before);
    check(before.status != parakeet::FitStatus::Error, "fit_params projects the GGUF");
    check(before.coreml.disabled_reason.empty(), "Core ML is enabled for the projection");
    check(before.coreml.encoder_route == "generate", "the encoder route is generate");
    check(before.coreml.validated, "the charge is validated for the resolved units");
    check(before.coreml.bytes == envelope.bytes, "the Core ML bytes are the template's envelope");
    const uint64_t at_charge = before.ggml_required_bytes + before.coreml.bytes;
    check_verdicts(gguf, cache, "empty cache", at_charge);
    check_bundle_beside(gguf, cache);

    // A budget one byte under the Core ML-inclusive total, and one half the
    // envelope above the ggml-only total: Core ML off for memory before any
    // load, and no generated encoder.
    for (const uint64_t budget : {at_charge - 1, before.ggml_required_bytes + before.coreml.bytes / 2}) {
        parakeet::CoremlOptions tight = coreml_options(cache);
        tight.memory_budget_bytes = static_cast<int64_t>(budget);
        const std::string degraded = engine_status(gguf, tight);
        const nlohmann::json stage = encoder_stage(degraded);
        const std::string route = field(stage, "route");
        const std::string label = budget == at_charge - 1 ? "a budget one byte under the Core ML-inclusive total"
                                                          : "a budget half the envelope over the ggml-only total";
        check(contains(degraded, "\"generation\":{\"reason\":\"memory\",\"supported\":false}"),
              label + ": generation off, reason memory");
        check(route != "generated" && route != "cached" && route != "prebuilt",
              label + ": the encoder stage has no Core ML route (" + (route.empty() ? "none" : route) + ")");
    }
    const std::filesystem::path artifacts = std::filesystem::path(cache) / "qvac-coreml-v1" / "artifacts";
    check(!std::filesystem::exists(artifacts) || std::filesystem::is_empty(artifacts),
          "memory-degrade generated nothing into the cache");

    // A budget at the total: generation stays on; the Engine generates the
    // encoder into the cache and it becomes ready.
    parakeet::CoremlOptions exact = coreml_options(cache);
    exact.wait = parakeet::CoremlOptions::Wait::construct;
    exact.memory_budget_bytes = static_cast<int64_t>(at_charge);
    const std::string generated = engine_status(gguf, exact);
    const nlohmann::json gen_stage = encoder_stage(generated);
    check(contains(generated, "\"generation\":{\"reason\":null,\"supported\":true}"),
          "a budget at the Core ML-inclusive total keeps generation on");
    check(field(gen_stage, "route") == "generated" && field(gen_stage, "state") == "ready" &&
              field(gen_stage, "path").find("/" + g_template + ".") != std::string::npos,
          "the encoder was generated from the template into the cache and loaded (route " +
              field(gen_stage, "route") + ", state " + field(gen_stage, "state") + ")");

    // A cache holding the generated encoder: the same charge and verdicts.
    const parakeet::FitResult after = project(gguf, coreml_options(cache));
    print("after generation", after);
    check(same_charge(after, before), "fit-stable: the same charge, route and validation after generation");
    check_verdicts(gguf, cache, "a populated cache", at_charge);

    // The encoder's warm hint, fresh, then stale: the fit never reads it.
    const std::vector<std::filesystem::path> hints = template_hints(cache);
    check(!hints.empty(), "the generated encoder's load wrote a warm hint");
    bool fresh = !hints.empty();
    for (const std::filesystem::path & h : hints) {
        const nlohmann::json j = read_json(h);
        fresh = fresh && !j.is_discarded() && j.contains("stale_until") && j["stale_until"].is_null();
    }
    check(fresh, "the hint is not stale");
    check_verdicts(gguf, cache, "a fresh hint", at_charge);
    for (const std::filesystem::path & h : hints) {
        nlohmann::json j = read_json(h);
        j["stale_until"] = "2999-01-01T00:00:00Z";
        std::ofstream(h, std::ios::trunc) << j.dump();
    }
    const parakeet::FitResult stale = project(gguf, coreml_options(cache));
    print("stale hint", stale);
    check(same_charge(stale, before), "fit-stable: a stale hint gives the same charge, route and validation");
    check_verdicts(gguf, cache, "a stale hint", at_charge);
    {
        parakeet::CoremlOptions under = coreml_options(cache);
        under.memory_budget_bytes = static_cast<int64_t>(at_charge - 1);
        check(contains(engine_status(gguf, under), "\"generation\":{\"reason\":\"memory\",\"supported\":false}"),
              "with a stale hint, a budget one byte under the total still turns Core ML off for memory");
        parakeet::CoremlOptions at = coreml_options(cache);
        at.wait = parakeet::CoremlOptions::Wait::construct;
        at.memory_budget_bytes = static_cast<int64_t>(at_charge);
        const nlohmann::json s = encoder_stage(engine_status(gguf, at));
        check(field(s, "route") == "cached" && field(s, "state") == "ready",
              "a budget at the total: the encoder loads from the cache (route " + field(s, "route") + ")");
    }

    // Units the template was not validated for, and generation off: no
    // charge, no generate route, and the encoder stage says why.
    struct Off {
        const char * what;
        parakeet::CoremlOptions options;
        const char * generation;
        const char * state;
    };
    parakeet::CoremlOptions gpu = coreml_options(cache);
    gpu.compute_units = "cpu_and_gpu";
    parakeet::CoremlOptions never = coreml_options(cache);
    never.generate = parakeet::CoremlOptions::Generate::never;
    const Off offs[] = {
        {"cpu_and_gpu", gpu, "\"generation\":{\"reason\":\"unvalidated_units\",\"supported\":false}",
         "unsupported(unvalidated_units)"},
        {"generate = never", never, "\"generation\":{\"reason\":\"generate=never\",\"supported\":false}",
         nullptr},
    };
    for (const Off & off : offs) {
        const parakeet::FitResult r = project(gguf, off.options);
        print(off.what, r);
        check(r.coreml.bytes == 0 && r.coreml.encoder_route != "generate" &&
                  r.ggml_required_bytes == before.ggml_required_bytes,
              std::string(off.what) + ": no Core ML charge and no generate route");
        std::string group;
        const std::string status = engine_status(gguf, off.options, &group);
        const nlohmann::json stage = encoder_stage(status);
        check(contains(status, off.generation), std::string(off.what) + ": generation off with its reason");
        check(stage.is_object() && field(stage, "route") == "none" &&
                  (off.state == nullptr || field(stage, "state") == off.state),
              std::string(off.what) + ": the encoder stage is listed with route none (state " + field(stage, "state") +
                  ")");
        check(contains(group, "\"slots\":[]"), std::string(off.what) + ": the construction group loads nothing");
    }

    std::filesystem::remove_all(cache, ec);
    std::printf("%s\n", g_passed ? "PASS" : "FAIL");
    return g_passed ? 0 : 1;
}
