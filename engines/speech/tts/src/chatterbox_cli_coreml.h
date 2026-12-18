#pragma once
// The Chatterbox S3Gen Core ML options both CLIs take (tts-cli and
// chatterbox-fit-params), with the same spellings and the same defaults, so
// fit projects the route tts-cli activates for the same model and
// environment.

#include "chatterbox_coreml.h"
#include "tts-cpp/coreml_options.h"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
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
        o.ignore_prebuilt = true;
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

// tts-cli's S3Gen Core ML sidecar set. One that generates a stage is bound to
// the S3Gen weights this process loads, so it is made, and its construction
// group issued, on the thread that loaded them, right after the load (bind()).
// Every other set starts its construction group at once.
struct cli_coreml_set {
    std::string gguf;
    CoremlOptions options;
    bool wait_construct = false;  // the resolved options wait for the construction group

    // Issues the construction group of a set made now, unless it must wait for
    // the S3Gen weights.
    void start(const std::string & s3gen_gguf, const CoremlOptions & o, bool memory_degraded = false) {
        started = std::chrono::steady_clock::now();
        gguf = s3gen_gguf;
        options = o;
        // Core ML off (use = off, the environment, memory-degrade): a set of
        // statuses only, so --coreml-status-json lists each stage, disabled,
        // with the reason.
        auto early = coreml_resolves_off(options) || memory_degraded
            ? s3gen_sidecars::create(gguf, options, memory_degraded)
            : s3gen_sidecars::get(gguf, options);
        if (!early) return;
        wait_construct = early->waits_at_construction();
        std::lock_guard<std::mutex> lock(mu);
        if (early->needs_loaded_weights()) {
            after_load = true;
            return;
        }
        early->start_construction(nullptr, /*defer_wait=*/true);
        set = std::move(early);
    }
    // The S3Gen weights were loaded through `gguf` (or the load failed): a
    // set waiting for them is made now and its construction group issued.
    // Never throws (it runs on the preload thread, where an exception ends the
    // process): a set that cannot be made is reported and left unmade, and
    // current() asks for it again.
    void bind() {
        {
            std::lock_guard<std::mutex> lock(mu);
            if (!after_load) return;
            after_load = false;
            follows_load = true;
        }
        std::shared_ptr<s3gen_sidecars> bound;
        try {
            bound = s3gen_sidecars::get(gguf, options);
            if (bound) bound->start_construction(nullptr, /*defer_wait=*/true);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "chatterbox: cannot make the Core ML sidecars of %s: %s\n", gguf.c_str(), e.what());
            bound.reset();
        } catch (...) {
            std::fprintf(stderr, "chatterbox: cannot make the Core ML sidecars of %s\n", gguf.c_str());
            bound.reset();
        }
        std::lock_guard<std::mutex> lock(mu);
        set = std::move(bound);
    }
    bool waiting_for_weights() const {
        std::lock_guard<std::mutex> lock(mu);
        return after_load;
    }
    // The set the S3Gen calls use. One made by bind() follows this process's
    // latest S3Gen load: once a call loads the weights again (after a failed
    // preload) and so plans a new set, this returns that set.
    std::shared_ptr<s3gen_sidecars> current() const {
        std::lock_guard<std::mutex> lock(mu);
        if (follows_load && (!set || set->superseded())) {
            try {
                if (auto now = s3gen_sidecars::get(gguf, options)) set = std::move(now);
            } catch (...) {
                // Keeps the last set: the calls report the failure themselves.
            }
        }
        return set;
    }
    // With wait = construct: blocks until the construction group finished,
    // then reports when (since the sidecars were first resolved), whether it
    // succeeded and how many of its slots are ready.
    void wait() const {
        auto s = current();
        if (!s) return;
        s->wait_construction();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        const std::string group = s->construction_json();
        size_t ready = 0, slots = 0;
        const size_t listed = group.find("\"slots\":");  // after skipped_route_none (keys are sorted)
        for (size_t at = group.find("\"state\":", listed == std::string::npos ? group.size() : listed);
             at != std::string::npos; at = group.find("\"state\":", at + 1)) {
            ++slots;
            static const std::string READY = "\"state\":\"ready\"";
            ready += group.compare(at, READY.size(), READY) == 0 ? 1 : 0;
        }
        std::fprintf(stderr, "BENCH: COREML_CONSTRUCTION_MS=%.0f success=%d ready=%zu slots=%zu\n", ms,
                     group.find("\"success\":true") != std::string::npos ? 1 : 0, ready, slots);
    }

private:
    std::chrono::steady_clock::time_point started;
    mutable std::mutex mu;
    bool after_load = false;
    bool follows_load = false;  // made by bind()
    mutable std::shared_ptr<s3gen_sidecars> set;
};

}  // namespace tts_cpp::chatterbox::detail
