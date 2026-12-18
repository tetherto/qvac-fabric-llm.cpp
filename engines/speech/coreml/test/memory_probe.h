#pragma once

// Probes for the overlapped memory schedules that validate a generated Core
// ML sidecar's memory constants: this process's footprint, the resident size
// of ANECompilerService, and that service's growth during this process's
// loads. Header-only. Each probe says whether it measured: a failed probe
// (and every probe off macOS) is not a reading of 0, and a schedule must not
// count it as one. The value-only forms return 0 on failure.
// ane_compiler_growth(), ane_compiler_query_failure() and retry_once() are
// portable: the tts unit test test-parler-dac-coreml-self-test checks them in
// every build, with no model.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/wait.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#endif

namespace qvac_coreml_memory {

// This process's phys_footprint in bytes. False when the probe failed or
// there is none (off macOS); `out` is then 0.
inline bool phys_footprint(uint64_t & out) {
    out = 0;
#if defined(__APPLE__)
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &info, &count) != KERN_SUCCESS) return false;
    out = info.phys_footprint;
    return out > 0;
#else
    return false;
#endif
}

// The footprint, 0 when the probe failed.
inline uint64_t phys_footprint() {
    uint64_t v = 0;
    return phys_footprint(v) ? v : 0;
}

// One listing of every process (ps), summing ANECompilerService's resident
// sizes in bytes: true with 0 when none runs. The service is found by name in
// each listing, so a service that launchd restarted is simply listed again.
// False, with the reason in `why`, when ps could not be started or reaped,
// ended with a signal or a non-zero status, or listed no process (Apple's ps
// prints nothing and exits 0 when it cannot read the kernel's process list).
// Off macOS: false.
inline bool ane_compiler_rss_once(uint64_t & out, std::string & why) {
    out = 0;
    why.clear();
#if defined(__APPLE__)
    uint64_t total = 0;
    FILE * f = popen("ps -axo rss=,comm= 2>/dev/null", "r");
    if (!f) {
        why = std::string("ps could not be started: ") + std::strerror(errno);
        return false;
    }
    char line[1024];
    bool any_line = false;
    while (fgets(line, sizeof(line), f)) {
        any_line = true;
        if (strstr(line, "ANECompilerService")) total += (uint64_t) std::strtoull(line, nullptr, 10) * 1024;
    }
    const int status = pclose(f);
    if (status == -1) {
        why = std::string("ps could not be reaped: ") + std::strerror(errno);
    } else if (WIFSIGNALED(status)) {
        why = "ps ended with signal " + std::to_string(WTERMSIG(status));
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        why = "ps exited with status " + std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : status);
    } else if (!any_line) {
        // ps lists at least this process; an empty listing is no reading.
        why = "ps listed no process";
    }
    if (!why.empty()) return false;
    out = total;
    return true;
#else
    why = "no process list off macOS";
    return false;
#endif
}

// Runs `query` (bool(uint64_t &, std::string &)) and, when it fails, once
// more after `pause`. A retried ps lists every process afresh, so a failure
// that has cleared by then costs no sample. `why` (optional) gets the failed
// attempts' reasons: the first attempt's when the retry succeeded, both when
// it failed too, and nothing when the first attempt succeeded. On failure
// `out` is 0.
template <class Query>
inline bool retry_once(Query && query, uint64_t & out, std::string * why, std::chrono::milliseconds pause) {
    std::string first;
    std::string second;
    if (why) why->clear();
    if (query(out, first)) return true;
    if (pause.count() > 0) std::this_thread::sleep_for(pause);
    if (query(out, second)) {
        if (why) *why = first;
        return true;
    }
    out = 0;
    if (why) *why = first + "; retried: " + second;
    return false;
}

// How long ane_compiler_rss() waits before it retries a failed query.
constexpr std::chrono::milliseconds ANE_COMPILER_RETRY_PAUSE{10};

// The summed resident size of every ANECompilerService process in bytes:
// true with 0 when none runs; false when the process list could not be read
// twice in a row, ANE_COMPILER_RETRY_PAUSE apart (or off macOS). `why`: see
// retry_once().
inline bool ane_compiler_rss(uint64_t & out, std::string * why = nullptr) {
    return retry_once(ane_compiler_rss_once, out, why, ANE_COMPILER_RETRY_PAUSE);
}

// The summed size, 0 when the query failed.
inline uint64_t ane_compiler_rss() {
    uint64_t v = 0;
    return ane_compiler_rss(v) ? v : 0;
}

// One ANECompilerService sample, and whether this process was loading or
// warming a Core ML model when it was taken.
// `ok` false: the query failed (after its retry), so `rss` is no reading and
// is skipped. `why`: ane_compiler_rss()'s reasons, also set when only the
// first attempt failed.
struct AneSample {
    uint64_t rss = 0;
    bool loading = false;
    bool ok = true;
    std::string why;
};

struct AneGrowth {
    uint64_t before = 0;      // the last size sampled before the first load (0 when none precedes it)
    bool has_before = false;  // whether any sample precedes the first load
    uint64_t peak = 0;        // the largest size sampled while loading
    uint64_t growth = 0;      // peak - before
    size_t loading_samples = 0;     // successful samples while loading
    size_t queries = 0;             // every sample, failed or not
    size_t failed_samples = 0;      // failed queries (after their retry), skipped
    size_t longest_failed_run = 0;  // the most failed queries in a row
    size_t retried_samples = 0;     // queries whose first attempt failed and whose retry succeeded
    std::string first_why;          // the first reason any attempt failed (empty when none did)
};

// ANECompilerService is a long-lived system process: its absolute size
// includes whatever earlier processes on the host compiled, so a shared CI
// runner reads hundreds of MiB more than a clean host. What this process's
// cold loads add is its growth: the largest size sampled while loading, less
// its last size sampled before the first load. On a clean host the growth
// equals the absolute peak. A service that already holds memory reuses it for
// the next compile, so on such a dirty baseline the growth understates what
// the same compile needs on a clean service; a reserve derived from growth
// must come from clean starts (or from the absolute peak). The size is summed
// over every instance on the host, so another process that compiles for the
// Neural Engine during this process's load counts as growth too.
inline AneGrowth ane_compiler_growth(const std::vector<AneSample> & samples) {
    AneGrowth g;
    bool loaded = false;
    size_t failed_run = 0;
    for (const AneSample & s : samples) {
        ++g.queries;
        if (g.first_why.empty() && !s.why.empty()) g.first_why = s.why;
        if (!s.ok) {
            ++g.failed_samples;
            g.longest_failed_run = std::max(g.longest_failed_run, ++failed_run);
            continue;
        }
        failed_run = 0;
        if (!s.why.empty()) ++g.retried_samples;
        if (s.loading) {
            ++g.loading_samples;
            loaded = true;
            g.peak = std::max(g.peak, s.rss);
        } else if (!loaded) {
            g.before = s.rss;
            g.has_before = true;
        }
    }
    g.growth = g.peak > g.before ? g.peak - g.before : 0;
    return g;
}

// Whether the service was measured during this process's load: at least one
// successful query while loading or warming. Without one, a schedule on the
// Neural Engine has no compiler measurement (its growth and peak read 0).
inline bool ane_compiler_measured(const AneGrowth & g) { return g.loading_samples > 0; }

// At most one compiler query in this many may fail (after its retry).
constexpr size_t ANE_COMPILER_FAILED_QUERY_SHARE = 10;

// Whether the failed compiler queries leave the measurement whole. A failed
// query is skipped, never read as 0. When it is isolated (the queries next to
// it succeeded) the service went unsampled for one sampling interval, as when
// a query crosses the load's start or end and is dropped, so the run goes on
// without it. Two failed queries in a row, or failures in more than one query
// in ANE_COMPILER_FAILED_QUERY_SHARE, leave the service unmeasured for longer
// and fail the run: the message says how. ane_compiler_measured() is the
// separate rule that the load itself was sampled.
inline std::optional<std::string> ane_compiler_query_failure(const AneGrowth & g) {
    if (g.failed_samples == 0) return std::nullopt;
    const bool in_a_row = g.longest_failed_run > 1;
    const bool too_many = g.failed_samples * ANE_COMPILER_FAILED_QUERY_SHARE > g.queries;
    if (!in_a_row && !too_many) return std::nullopt;
    std::string m = std::to_string(g.failed_samples) + " of " + std::to_string(g.queries) +
                    " ANECompilerService queries failed after a retry";
    if (in_a_row) m += ", " + std::to_string(g.longest_failed_run) + " in a row";
    if (too_many) m += ", more than one in " + std::to_string(ANE_COMPILER_FAILED_QUERY_SHARE);
    if (!g.first_why.empty()) m += " (" + g.first_why + ")";
    return m;
}

// One line for a schedule's report about the compiler queries that needed
// their retry or failed after it; empty when every query succeeded at once.
inline std::string ane_compiler_query_note(const AneGrowth & g) {
    if (g.failed_samples == 0 && g.retried_samples == 0) return "";
    return "ANECompilerService queries: " + std::to_string(g.queries) + ", " + std::to_string(g.retried_samples) +
           " succeeded on their retry, " + std::to_string(g.failed_samples) + " failed after it (at most " +
           std::to_string(g.longest_failed_run) + " in a row; first reason: " + g.first_why + ")";
}

// Up to this size before the first load the service counts as clean: an
// idle instance holds about 1 MiB, one that has compiled a model for anyone
// hundreds of MiB.
constexpr uint64_t ANE_COMPILER_CLEAN_BYTES = 32ull << 20;

// The service's state before the first load: clean (its growth stands for a
// cold compile on a clean host), dirty (it already held memory, so its growth
// understates one) or unknown (no sample before the load, so the growth is
// its whole size while loading). Reports print it next to the size before the
// load, so a dirty or missing baseline is visible.
enum class AneBaseline { clean, dirty, unknown };

inline AneBaseline ane_compiler_baseline(const AneGrowth & g) {
    if (!g.has_before) return AneBaseline::unknown;
    return g.before <= ANE_COMPILER_CLEAN_BYTES ? AneBaseline::clean : AneBaseline::dirty;
}

inline const char * ane_baseline_name(AneBaseline b) {
    switch (b) {
        case AneBaseline::clean: return "clean";
        case AneBaseline::dirty: return "dirty";
        case AneBaseline::unknown: break;
    }
    return "unknown";
}

// Whether a run's growth was measured from a clean service.
inline bool ane_compiler_clean_start(const AneGrowth & g) { return ane_compiler_baseline(g) == AneBaseline::clean; }

}  // namespace qvac_coreml_memory
