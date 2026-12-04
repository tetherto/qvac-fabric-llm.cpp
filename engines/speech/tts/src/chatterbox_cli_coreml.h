#pragma once
// The Chatterbox S3Gen Core ML options both CLIs take (tts-cli and
// chatterbox-fit-params), with the same spellings and the same defaults, so
// fit projects the route tts-cli activates for the same model and
// environment.

#include "chatterbox_coreml.h"
#include "tts-cpp/coreml_options.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace tts_cpp::chatterbox::detail {

// The CLIs keep generated sidecars and warm hints under Application Support
// (Library/Caches can be purged, and a purge means a new path and a cold
// Neural Engine compile), unless the options or QVAC_COREML_CACHE_DIR name
// a directory.
inline void apply_cli_coreml_defaults(CoremlOptions & coreml) {
#if defined(__APPLE__)
    const char * shared = std::getenv("QVAC_COREML_CACHE_DIR");
    const char * home = std::getenv("HOME");
    if (!coreml.cache_dir && (shared == nullptr || *shared == '\0') && home != nullptr && *home != '\0') {
        coreml.cache_dir = std::string(home) + "/Library/Application Support/qvac-speech/coreml";
    }
#else
    (void) coreml;
#endif
}

// Parses argv[i] when it is one of the shared --coreml-* options, consuming
// its value: 1 parsed, 0 not one of them, -1 invalid (the message printed).
inline int parse_cli_coreml_option(int argc, char ** argv, int & i, CoremlOptions & o) {
    const std::string a = argv[i];
    auto value = [&]() -> const char * {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: %s requires an argument\n", a.c_str());
            return nullptr;
        }
        return argv[++i];
    };
    auto bad = [&](const char * v, const char * expected) {
        std::fprintf(stderr, "error: %s must be %s (got '%s')\n", a.c_str(), expected, v);
        return -1;
    };
    if (a == "--coreml-use") {
        const char * v = value();
        if (!v) return -1;
        const std::string m = v;
        if (m == "auto") o.use = CoremlOptions::Use::automatic;
        else if (m == "off") o.use = CoremlOptions::Use::off;
        else if (m == "require") o.use = CoremlOptions::Use::require;
        else return bad(v, "auto, off or require");
        return 1;
    }
    if (a == "--coreml-wait") {
        const char * v = value();
        if (!v) return -1;
        const std::string m = v;
        if (m == "none") o.wait = CoremlOptions::Wait::none;
        else if (m == "construct") o.wait = CoremlOptions::Wait::construct;
        else if (m == "call") o.wait = CoremlOptions::Wait::call;
        else return bad(v, "none, construct or call");
        return 1;
    }
    if (a == "--coreml-prewarm") {
        const char * v = value();
        if (!v) return -1;
        const std::string m = v;
        if (m == "none") o.prewarm = CoremlOptions::Prewarm::none;
        else if (m == "minimal") o.prewarm = CoremlOptions::Prewarm::minimal;
        else if (m == "predicted") o.prewarm = CoremlOptions::Prewarm::predicted;
        else if (m == "all") o.prewarm = CoremlOptions::Prewarm::all;
        else return bad(v, "none, minimal, predicted or all");
        return 1;
    }
    if (a == "--coreml-generate") {
        const char * v = value();
        if (!v) return -1;
        const std::string m = v;
        if (m == "never") o.generate = CoremlOptions::Generate::never;
        else if (m == "background") o.generate = CoremlOptions::Generate::background;
        else return bad(v, "never or background");
        return 1;
    }
    if (a == "--coreml-compute-units") {
        const char * v = value();
        if (!v) return -1;
        if (!coreml_valid_units(v)) return bad(v, "all, cpu_and_ane, cpu_and_gpu or cpu_only");
        o.compute_units = std::string(v);
        return 1;
    }
    if (a == "--coreml-cache-dir") {
        const char * v = value();
        if (!v) return -1;
        o.cache_dir = std::string(v);
        return 1;
    }
    if (a == "--coreml-memory-budget-mib") {
        const char * v = value();
        if (!v) return -1;
        char * end = nullptr;
        errno = 0;
        const long long mib = std::strtoll(v, &end, 10);
        if (errno != 0 || end == v || *end != '\0' || mib < 0 || mib > (INT64_MAX >> 20)) {
            return bad(v, "a non-negative number of MiB");
        }
        o.memory_budget_bytes = (int64_t) mib << 20;
        return 1;
    }
    if (a == "--coreml-ignore-prebuilt") {
        coreml_test().ignore_prebuilt = true;
        return 1;
    }
    return 0;
}

inline const char * cli_coreml_usage() {
    return "  --coreml-use MODE       auto (default: each sentence runs a stage on Core ML\n"
           "                          once its function is loaded, on ggml until then), off,\n"
           "                          or require (wait, and fail instead of falling back)\n"
           "  --coreml-wait MODE      none (default: never block), construct (load every\n"
           "                          requested function before synthesis) or call (each\n"
           "                          sentence waits for its functions)\n"
           "  --coreml-prewarm SCOPE  none, minimal (HiFT + the widths this host loaded\n"
           "                          last), predicted (default: minimal, then the widths\n"
           "                          the text needs) or all (every function)\n"
           "  --coreml-generate MODE  background (default: generate a missing sidecar from\n"
           "                          the GGUF into the cache directory) or never\n"
           "  --coreml-compute-units U  all, cpu_and_ane (default), cpu_and_gpu or cpu_only\n"
           "  --coreml-cache-dir DIR  generated sidecars and warm-load hints (default\n"
           "                          ~/Library/Application Support/qvac-speech/coreml, or\n"
           "                          QVAC_COREML_CACHE_DIR)\n"
           "  --coreml-memory-budget-mib N  the memory fit was assessed against: a generated\n"
           "                          route that only fits without Core ML runs on ggml\n"
           "                          (tts-cli: T3 and S3Gen, or the one S3Gen call of\n"
           "                          --tokens-file without --model)\n"
           "  --coreml-ignore-prebuilt  Development: plan every stage as if no prebuilt\n"
           "                          sidecar sat next to the S3Gen GGUF (the generated\n"
           "                          route, for benchmarks)\n";
}

}  // namespace tts_cpp::chatterbox::detail
