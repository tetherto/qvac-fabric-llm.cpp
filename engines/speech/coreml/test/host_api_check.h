#pragma once

// The check each engine's test-*-coreml-cache runs on its public host API
// (coreml_cache.h), linked from the engine library: the JSON shapes, the
// build flags, the embedded templates, eligibility without a GGUF for each
// embedded family, and prune of a cache directory that does not exist. It
// also runs in builds without Core ML, where every answer says so.
// check_wiring adds how each family reaches its engine's options.

#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace host_api_check {

using json = nlohmann::json;

struct Api {
    std::function<std::string()> capabilities;
    // With the engine's default options and `cache_dir` as the argument.
    std::function<std::string(const std::string & cache_dir, const std::string & family, const std::string & gguf)>
        eligibility;
    std::function<std::string(const std::string & cache_dir, const std::string & mode, std::optional<int64_t> grace_s,
                              const std::vector<std::string> & dead_paths)>
        prune;
};

struct Expect {
    bool coreml_build = false;
    bool generation_build = false;
    std::vector<std::string> template_ids;  // what the library embeds
};

// "a,b,c" -> {a, b, c}
inline std::vector<std::string> split_ids(const std::string & s) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= s.size()) {
        const size_t comma = s.find(',', at);
        const std::string id = s.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        if (!id.empty()) out.push_back(id);
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return out;
}

inline std::string join(const std::vector<std::string> & v) {
    std::string s;
    for (const std::string & x : v) s += (s.empty() ? "" : ",") + x;
    return "[" + s + "]";
}

// "15.7.3" / "15.0" -> {15, 7}
inline std::pair<int, int> major_minor(const std::string & v) {
    int major = 0, minor = 0;
    if (std::sscanf(v.c_str(), "%d.%d", &major, &minor) < 1) return {0, 0};
    return {major, minor};
}

inline int run(const char * suite, const Api & api, const Expect & ex) {
    namespace fs = std::filesystem;
    int failures = 0;
    auto check = [&](bool ok, const std::string & what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    };
    auto parse = [&](const std::string & text) {
        json j = json::parse(text, nullptr, false);
        if (!j.is_object()) {
            check(false, "a JSON object: " + text);
            return json::object();
        }
        return j;
    };

    std::random_device rd;
    const fs::path tmp = fs::temp_directory_path() /
                         ("qvac-coreml-host-" + std::to_string(rd()) + "-" +
                          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(tmp);
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleanup{tmp};
    const std::string cache = (tmp / "cache").string();

    // Capabilities.
    const json cap = parse(api.capabilities());
    check(cap.value("schema", 0) == 1, "capabilities: schema 1");
    check(cap.value("coreml_build", !ex.coreml_build) == ex.coreml_build,
          std::string("capabilities: coreml_build ") + (ex.coreml_build ? "true" : "false"));
    check(cap.value("generation_build", !ex.generation_build) == ex.generation_build,
          std::string("capabilities: generation_build ") + (ex.generation_build ? "true" : "false"));
    const json os = cap.contains("os") ? cap["os"] : json();
    check(ex.coreml_build ? os.is_object() && os.contains("platform") && os.contains("version") : os.is_null(),
          "capabilities: os " + os.dump());
    const bool macos = os.is_object() && os.value("platform", "") == "macos";
    const auto os_v = major_minor(os.is_object() ? os.value("version", "") : std::string());
    std::vector<std::string> ids;
    std::map<std::string, bool> os_ok;               // template id -> os_supported
    std::map<std::string, std::vector<std::string>> families;  // family -> template ids
    const json templates = cap.contains("templates") ? cap["templates"] : json::array();
    for (const json & t : templates) {
        const std::string id = t.value("id", "");
        ids.push_back(id);
        families[t.value("family", "")].push_back(id);
        os_ok[id] = t.value("os_supported", false);
        const auto floor = major_minor(t.value("min_os", ""));
        const bool expect_ok = macos && (os_v.first != floor.first ? os_v.first > floor.first
                                                                   : os_v.second >= floor.second);
        check(!t.value("stage", "").empty() && floor.first >= 15 && os_ok[id] == expect_ok,
              "capabilities: " + id + " stage, min_os " + t.value("min_os", "") + ", os_supported");
    }
    std::vector<std::string> want = ex.template_ids;
    std::sort(want.begin(), want.end());
    check(ids == want, "capabilities: templates " + join(ids) + " (expected " + join(want) + ")");
    check(cap.contains("retired_template_ids") && cap["retired_template_ids"].is_array(),
          "capabilities: retired_template_ids");
    check(cap.contains("invalid_templates") && cap["invalid_templates"].is_array() &&
              cap["invalid_templates"].empty(),
          "capabilities: every embedded template parses " + (cap.contains("invalid_templates")
                                                                 ? cap["invalid_templates"].dump()
                                                                 : std::string("(no invalid_templates)")));

    // Eligibility without a GGUF for each family: a stage's only template
    // can generate (when the OS allows it); a stage with several needs the GGUF.
    for (const auto & fam : families) {
        const json j = parse(api.eligibility(cache, fam.first, ""));
        check(j.value("schema", 0) == 1 && j.contains("templates") && j["templates"].size() == fam.second.size(),
              "eligibility " + fam.first + ": one entry per template");
        std::map<std::string, int> per_stage;
        for (const json & e : j["templates"]) ++per_stage[e.value("stage", "")];
        std::string first_generating;
        for (const json & e : j["templates"]) {
            const std::string id = e.value("id", "");
            const bool gen = e.value("generate", false);
            const std::string sr = e.value("state", "") + ":" + e.value("reason", "");
            if (gen && first_generating.empty()) first_generating = id;
            bool ok;
            if (per_stage[e.value("stage", "")] > 1) {
                ok = !gen && sr == "no_template:gguf_required";
            } else if (!os_ok[id]) {
                ok = !gen && sr == "unsupported:os";
            } else {
                ok = gen || sr == "unsupported:unvalidated_units" || sr == "unsupported:device";
            }
            check(ok, "eligibility " + fam.first + ": " + id + (gen ? " generates" : " " + sr));
        }
        check(j.value("generate", !first_generating.empty()) == !first_generating.empty() &&
                  j.value("template_id", "?") == first_generating,
              "eligibility " + fam.first + ": generate and template_id " + j.value("template_id", "?"));
    }
    const json none = parse(api.eligibility(cache, "qvac-no-such-family", ""));
    const std::string none_sr = none.value("state", "") + ":" + none.value("reason", "");
    check(!none.value("generate", true) && none["templates"].empty() &&
              none_sr == (ex.coreml_build ? "absent:no sidecar" : "unsupported:build"),
          "eligibility of an unknown family: " + none_sr);
    check(!fs::exists(cache), "eligibility creates no cache directory");

    // Prune of a cache directory that does not exist: nothing deleted, nothing created.
    for (const char * mode : {"routine", "scoped", "all"}) {
        const json j = parse(api.prune(cache, mode, std::nullopt, {(tmp / "deleted.gguf").string()}));
        check(j.value("schema", 0) == 1 && j.value("mode", "") == mode &&
                  j.value("generation_build", !ex.generation_build) == ex.generation_build &&
                  j.contains("deleted") && j["deleted"].empty() && j.contains("busy") && j["busy"].empty() &&
                  j.contains("swept"),
              std::string("prune ") + mode + ": " + j.dump());
    }
    check(!fs::exists(cache), "prune creates no cache directory");

    // Builds with Core ML check the arguments; the others ignore them.
    bool threw = false;
    try {
        api.prune(cache, "sometimes", std::nullopt, {});
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check(threw == ex.coreml_build, std::string("prune of an unknown mode ") + (threw ? "throws" : "does not throw"));

    std::printf("%s: %s\n", suite, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}

// The options check_wiring gives eligibility; each test maps them onto its
// engine's CoremlOptions.
struct Options {
    bool use_off = false;
    bool generate_never = false;
    std::string compute_units;
};

using EligibilityWith =
    std::function<std::string(const std::string & cache_dir, const std::string & family, const Options & options)>;

// How each family a library embeds is wired to its engine, through the
// public eligibility without a GGUF: its <P>_COREML_DISABLE (P from
// `env_prefixes`, which names every family) turns it off with that reason,
// and the options reach the answer: use = off, generate = never and
// compute_units, and an invalid compute_units throws. Builds with the
// generator only. Returns the failures.
inline int check_wiring(const std::function<std::string()> & capabilities, const EligibilityWith & eligibility,
                        const std::map<std::string, std::string> & env_prefixes) {
    namespace fs = std::filesystem;
    int failures = 0;
    auto check = [&](bool ok, const std::string & what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    };
    std::random_device rd;
    const fs::path cache = fs::temp_directory_path() / ("qvac-coreml-wiring-" + std::to_string(rd()));
    // The answer, or {"error": ...} when eligibility throws.
    auto ask = [&](const std::string & family, const Options & o) {
        try {
            return json::parse(eligibility(cache.string(), family, o));
        } catch (const std::exception & e) {
            return json{{"error", e.what()}};
        }
    };
    std::map<std::string, bool> families;
    for (const json & t : json::parse(capabilities()).value("templates", json::array())) {
        families[t.value("family", "")] = true;
    }
    check(!families.empty(), "wiring: the library embeds templates");
    for (const auto & fam : families) {
        const std::string & family = fam.first;
        const auto prefix = env_prefixes.find(family);
        check(prefix != env_prefixes.end(), "wiring " + family + ": the test names its environment prefix");
        if (prefix == env_prefixes.end()) continue;

        const std::string disable = prefix->second + "_COREML_DISABLE";
        ::setenv(disable.c_str(), "1", 1);
        json j = ask(family, Options{});
        ::unsetenv(disable.c_str());
        check(!j.value("generate", true) && j.value("state", "") == "disabled" && j.value("reason", "") == disable,
              "wiring " + family + ": " + disable + " disables it: " + j.dump());

        Options o;
        o.use_off = true;
        j = ask(family, o);
        check(!j.value("generate", true) && j.value("state", "") == "disabled" && j.value("reason", "") == "use=off",
              "wiring " + family + ": use = off disables it: " + j.dump());

        // generate = never is decided after the template match, so a stage
        // with several templates still answers gguf_required.
        o = Options{};
        o.generate_never = true;
        j = ask(family, o);
        bool never = !j.value("generate", true) && !j.value("templates", json::array()).empty();
        for (const json & e : j.value("templates", json::array())) {
            const std::string sr = e.value("state", "") + ":" + e.value("reason", "");
            never = never && (sr == "disabled:generate=never" || sr == "no_template:gguf_required");
        }
        check(never, "wiring " + family + ": generate = never generates nothing: " + j.dump());

        o = Options{};
        o.compute_units = "cpu_only";
        j = ask(family, o);
        bool units = !j.value("templates", json::array()).empty();
        for (const json & e : j.value("templates", json::array())) {
            units = units && e.value("compute_units", "") == "cpu_only";
        }
        check(units, "wiring " + family + ": compute_units = cpu_only reaches every template: " + j.dump());

        o.compute_units = "gpu";
        bool threw = false;
        try {
            (void) eligibility(cache.string(), family, o);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, "wiring " + family + ": an invalid compute_units throws");
    }
    std::error_code ec;
    check(!fs::exists(cache, ec), "wiring: eligibility creates no cache directory");
    return failures;
}

}  // namespace host_api_check
