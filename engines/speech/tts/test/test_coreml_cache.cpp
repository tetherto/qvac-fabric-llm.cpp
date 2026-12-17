// test-tts-coreml-cache: the Core ML host API of libtts-cpp (tts-cpp/coreml_cache.h),
// called through the library, in builds with Core ML and without
// (coreml/test/host_api_check.h).

#include "tts-cpp/coreml_cache.h"

#include "host_api_check.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace {

using json = nlohmann::json;

// Eligibility resolves a family's options as its engine does: CosyVoice's
// legacy COSYVOICE_COREML_COMPUTE_UNITS=disabled turns Core ML off, and
// Pocket's step keeps its cpu_and_gpu default when the environment asks for
// cpu_and_ane (Core ML state cannot run on the Neural Engine), while an
// explicit cpu_and_ane throws. Builds with the generator only.
int engine_resolution() {
    int failures = 0;
    auto check = [&](bool ok, const std::string & what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    };
    std::map<std::string, bool> os_ok;  // embedded template id -> os_supported
    const json cap = json::parse(tts_cpp::coreml_capabilities_json());
    for (const json & t : cap.value("templates", json::array())) {
        os_ok[t.value("id", "")] = t.value("os_supported", false);
    }
    check(os_ok.count("cosyvoice3-frontend-f1024") != 0 && os_ok.count("pocket-step-c1024") != 0 &&
              os_ok.count("pocket-mimi") != 0,
          "the CosyVoice and Pocket templates are embedded");
    namespace fs = std::filesystem;
    const fs::path cache = fs::temp_directory_path() / ("tts-coreml-cache-" + std::to_string(::getpid()));
    // The answer for `family` with `name`=`value` in the environment.
    auto eligibility = [&](const std::string & family, const char * name, const char * value) {
        ::setenv(name, value, 1);
        json j;
        try {
            j = json::parse(tts_cpp::coreml_eligibility_json(cache.string(), tts_cpp::CoremlOptions{}, family));
        } catch (const std::exception & e) {
            j = json{{"error", e.what()}};
        }
        ::unsetenv(name);
        return j;
    };
    auto entry = [](const json & doc, const std::string & id) -> json {
        for (const json & t : doc.value("templates", json::array())) {
            if (t.value("id", "") == id) return t;
        }
        return json::object();
    };

    if (os_ok.count("cosyvoice3-frontend-f1024") != 0) {
        const json j = eligibility("cosyvoice3", "COSYVOICE_COREML_COMPUTE_UNITS", "disabled");
        bool disabled = j.contains("templates") && !j["templates"].empty();
        for (const json & t : j.value("templates", json::array())) {
            disabled = disabled && !t.value("generate", true) && t.value("state", "") == "disabled";
        }
        check(!j.value("generate", true) && disabled,
              "eligibility cosyvoice3, COSYVOICE_COREML_COMPUTE_UNITS=disabled: Core ML off, as the engine: " +
                  j.dump());
    }
    if (os_ok.count("pocket-step-c1024") != 0 && os_ok.count("pocket-mimi") != 0) {
        const json j = eligibility("pocket", "POCKET_COREML_COMPUTE_UNITS", "cpu_and_ane");
        const json step = entry(j, "pocket-step-c1024");
        const json mimi = entry(j, "pocket-mimi");
        check(step.value("compute_units", "") == "cpu_and_gpu" &&
                  step.value("generate", false) == os_ok["pocket-step-c1024"],
              "eligibility pocket, POCKET_COREML_COMPUTE_UNITS=cpu_and_ane: the step keeps cpu_and_gpu, as the "
              "engine: " +
                  step.dump());
        check(mimi.value("compute_units", "") == "cpu_and_ane" && mimi.value("generate", false) == os_ok["pocket-mimi"],
              "eligibility pocket, POCKET_COREML_COMPUTE_UNITS=cpu_and_ane: Mimi takes it: " + mimi.dump());
        tts_cpp::CoremlOptions ane;
        ane.compute_units = "cpu_and_ane";
        bool threw = false;
        try {
            (void) tts_cpp::coreml_eligibility_json(cache.string(), ane, "pocket");
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, "eligibility pocket, compute_units = cpu_and_ane: throws, as the engine");
    }
    std::error_code ec;
    check(!fs::exists(cache, ec), "eligibility creates no cache directory");
    return failures;
}

// Eligibility matches a template that needs a provided() implementation
// (the Chatterbox encoder's chatterbox.relpos) in a host that links no
// Chatterbox engine code: the library registers the keys itself. Needs the
// encoder's twin (TTS_COREML_CACHE_CHATTERBOX_TWIN).
int provided_keys() {
    const char * twin = std::getenv("TTS_COREML_CACHE_CHATTERBOX_TWIN");
    if (twin == nullptr || *twin == '\0') {
        std::printf("skip: no Chatterbox encoder twin (TTS_COREML_CACHE_CHATTERBOX_TWIN)\n");
        return 0;
    }
    namespace fs = std::filesystem;
    const fs::path cache = fs::temp_directory_path() / ("tts-coreml-provided-" + std::to_string(::getpid()));
    const json j =
        json::parse(tts_cpp::coreml_eligibility_json(cache.string(), tts_cpp::CoremlOptions{}, "chatterbox", twin));
    json enc = json::object();
    for (const json & t : j.value("templates", json::array())) {
        if (t.value("id", "") == "chatterbox-enc") enc = t;
    }
    const bool ok = !enc.empty() && enc.value("state", "") != "no_template" &&
                    enc.value("reason", "").find("provided(") == std::string::npos;
    std::printf("%s eligibility chatterbox on the encoder twin: its template matches (provided keys registered): %s\n",
                ok ? "ok  " : "FAIL", enc.dump().c_str());
    return ok ? 0 : 1;
}

// The environment prefix of each family's engine.
const std::map<std::string, std::string> ENV_PREFIXES = {
    {"audio8", "AUDIO8"}, {"chatterbox", "CHATTERBOX"}, {"cosyvoice3", "COSYVOICE"}, {"moss", "MOSS"},
    {"parler", "PARLER"}, {"pocket", "POCKET"},         {"supertonic", "SUPERTONIC"},
};

std::string eligibility_with(const std::string & cache_dir, const std::string & family,
                             const host_api_check::Options & o) {
    tts_cpp::CoremlOptions options;
    if (o.use_off) options.use = tts_cpp::CoremlOptions::Use::off;
    if (o.generate_never) options.generate = tts_cpp::CoremlOptions::Generate::never;
    if (!o.compute_units.empty()) options.compute_units = o.compute_units;
    return tts_cpp::coreml_eligibility_json(cache_dir, options, family);
}

// machdep.cpu.brand_string ("" where it cannot be read).
std::string cpu_brand() {
#if defined(__APPLE__)
    char buf[256] = {};
    size_t n = sizeof(buf);
    if (::sysctlbyname("machdep.cpu.brand_string", buf, &n, nullptr, 0) == 0) return std::string(buf);
#endif
    return {};
}

// Supertonic skips a generated vocoder on the device classes its templates
// list in prefer_ggml_on (Max and Ultra chips), unless use = require. Needs
// a twin of the vocoder template (TTS_COREML_CACHE_SUPERTONIC_TWIN).
int supertonic_device_preference() {
    const char * twin = std::getenv("TTS_COREML_CACHE_SUPERTONIC_TWIN");
    if (twin == nullptr || *twin == '\0') {
        std::printf("skip: no Supertonic vocoder twin (TTS_COREML_CACHE_SUPERTONIC_TWIN)\n");
        return 0;
    }
    int failures = 0;
    auto check = [&](bool ok, const std::string & what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    };
    bool os_ok = false;
    for (const json & t : json::parse(tts_cpp::coreml_capabilities_json()).value("templates", json::array())) {
        if (t.value("family", "") == "supertonic") os_ok = t.value("os_supported", false);
    }
    if (!os_ok) {
        std::printf("skip: the Supertonic vocoder templates need a newer macOS\n");
        return 0;
    }
    const std::string brand = cpu_brand();
    const bool prefers_ggml = brand.rfind("Apple M", 0) == 0 &&
                              (brand.find(" Max") != std::string::npos || brand.find(" Ultra") != std::string::npos);
    namespace fs = std::filesystem;
    const fs::path cache = fs::temp_directory_path() / ("tts-coreml-supertonic-" + std::to_string(::getpid()));
    // The matched templates' reasons.
    auto reasons = [&](const tts_cpp::CoremlOptions & o) {
        std::vector<std::string> out;
        const json j = json::parse(tts_cpp::coreml_eligibility_json(cache.string(), o, "supertonic", twin));
        for (const json & t : j.value("templates", json::array())) {
            if (t.value("state", "") != "no_template") out.push_back(t.value("reason", ""));
        }
        return out;
    };
    std::vector<std::string> r = reasons(tts_cpp::CoremlOptions{});
    bool as_device = !r.empty();
    for (const std::string & why : r) as_device = as_device && (why == "device") == prefers_ggml;
    check(as_device, "eligibility supertonic on the vocoder twin (" + brand + "): " +
                         (prefers_ggml ? "skipped on this device" : "not skipped on this device"));
    tts_cpp::CoremlOptions require;
    require.use = tts_cpp::CoremlOptions::Use::require;
    r = reasons(require);
    bool required = !r.empty();
    for (const std::string & why : r) required = required && why != "device";
    check(required, "eligibility supertonic on the vocoder twin, use = require: never skipped for the device");
    std::error_code ec;
    check(!fs::exists(cache, ec), "eligibility creates no cache directory");
    return failures;
}

}  // namespace

int main() {
    host_api_check::Api api;
    api.capabilities = [] { return tts_cpp::coreml_capabilities_json(); };
    api.eligibility = [](const std::string & cache_dir, const std::string & family, const std::string & gguf) {
        return tts_cpp::coreml_eligibility_json(cache_dir, tts_cpp::CoremlOptions{}, family, gguf);
    };
    api.prune = [](const std::string & cache_dir, const std::string & mode, std::optional<int64_t> grace_s,
                   const std::vector<std::string> & dead_paths) {
        return tts_cpp::coreml_prune_cache_json(cache_dir, mode, grace_s, dead_paths);
    };
    host_api_check::Expect ex;
    ex.coreml_build = QVAC_HOST_EXPECT_COREML != 0;
    ex.generation_build = QVAC_HOST_EXPECT_GENERATION != 0;
    ex.template_ids = host_api_check::split_ids(QVAC_HOST_EXPECT_TEMPLATES);
    int rc = host_api_check::run("test-tts-coreml-cache", api, ex);
    if (ex.generation_build && engine_resolution() != 0) rc = 1;
    if (ex.generation_build && provided_keys() != 0) rc = 1;
    if (ex.generation_build && host_api_check::check_wiring(api.capabilities, eligibility_with, ENV_PREFIXES) != 0) {
        rc = 1;
    }
    if (ex.generation_build && supertonic_device_preference() != 0) rc = 1;
    return rc;
}
