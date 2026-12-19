// test-audiogen-coreml-cache: the Core ML host API of libaudiogen-cpp (audiogen-cpp/coreml_cache.h),
// called through the library, in builds with Core ML and without
// (coreml/test/host_api_check.h).

#include "audiogen-cpp/coreml_cache.h"

#include "host_api_check.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

using json = nlohmann::json;
using tts_cpp::acestep::CoremlOptions;

// Eligibility answers for the options the host gives the ACE-Step engine:
// use = off and generate = never turn generation off with the engine's
// reasons, the compute units reach the template's answer, and options the
// engine rejects throw. Builds with the generator only.
int options_mapping() {
    int failures = 0;
    auto check = [&](bool ok, const std::string & what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    };
    namespace fs = std::filesystem;
    const fs::path cache = fs::temp_directory_path() / ("audiogen-coreml-cache-" + std::to_string(::getpid()));
    auto vae = [&](const std::function<void(CoremlOptions &)> & set) {
        CoremlOptions o;
        set(o);
        const json j = json::parse(tts_cpp::acestep::coreml_eligibility_json(cache.string(), o, "acestep"));
        for (const json & t : j.value("templates", json::array())) {
            if (t.value("id", "") == "acestep-vae-t64") return t;
        }
        return json::object();
    };
    json t = vae([](CoremlOptions & o) { o.use = CoremlOptions::Use::off; });
    check(!t.value("generate", true) && t.value("state", "") == "disabled" && t.value("reason", "") == "use=off",
          "eligibility acestep, use = off: disabled, as the engine: " + t.dump());
    t = vae([](CoremlOptions & o) { o.generate = CoremlOptions::Generate::never; });
    check(!t.value("generate", true) && t.value("state", "") == "disabled" &&
              t.value("reason", "") == "generate=never",
          "eligibility acestep, generate = never: disabled: " + t.dump());
    t = vae([](CoremlOptions & o) { o.compute_units = "cpu_only"; });
    check(t.value("compute_units", "") == "cpu_only", "eligibility acestep, compute_units = cpu_only: " + t.dump());
    bool threw = false;
    try {
        (void) vae([](CoremlOptions & o) { o.compute_units = "gpu_only"; });
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check(threw, "eligibility acestep, an invalid compute_units throws, as the engine");
    std::error_code ec;
    check(!fs::exists(cache, ec), "eligibility creates no cache directory");
    return failures;
}

std::string eligibility_with(const std::string & cache_dir, const std::string & family,
                             const host_api_check::Options & o) {
    CoremlOptions options;
    if (o.use_off) options.use = CoremlOptions::Use::off;
    if (o.generate_never) options.generate = CoremlOptions::Generate::never;
    if (!o.compute_units.empty()) options.compute_units = o.compute_units;
    return tts_cpp::acestep::coreml_eligibility_json(cache_dir, options, family);
}

}  // namespace

int main() {
    host_api_check::Api api;
    api.capabilities = [] { return tts_cpp::acestep::coreml_capabilities_json(); };
    api.eligibility = [](const std::string & cache_dir, const std::string & family, const std::string & gguf) {
        return tts_cpp::acestep::coreml_eligibility_json(cache_dir, CoremlOptions{}, family, gguf);
    };
    api.prune = [](const std::string & cache_dir, const std::string & mode, std::optional<int64_t> grace_s,
                   const std::vector<std::string> & dead_paths) {
        return tts_cpp::acestep::coreml_prune_cache_json(cache_dir, mode, grace_s, dead_paths);
    };
    host_api_check::Expect ex;
    ex.coreml_build = QVAC_HOST_EXPECT_COREML != 0;
    ex.generation_build = QVAC_HOST_EXPECT_GENERATION != 0;
    ex.template_ids = host_api_check::split_ids(QVAC_HOST_EXPECT_TEMPLATES);
    int rc = host_api_check::run("test-audiogen-coreml-cache", api, ex);
    if (ex.generation_build && options_mapping() != 0) rc = 1;
    if (ex.generation_build &&
        host_api_check::check_wiring(api.capabilities, eligibility_with, {{"acestep", "ACESTEP"}}) != 0) {
        rc = 1;
    }
    return rc;
}
