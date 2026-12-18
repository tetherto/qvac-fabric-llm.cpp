#pragma once

// Phase attribution for the overlapped memory schedules that validate a
// generated Core ML sidecar's memory constants (each engine's test drives the
// schedule; this header holds what every one of them measures the same way).
// Header-only, portable: the tts unit tests check it in every build.

#include "memory_probe.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qvac_coreml_memory {

// The memory schedule (--memory-schedule) samples this process's footprint
// while the generated sidecar is prepared, loaded and warmed in the
// background, and attributes each sample to the stage slot's state when it
// was taken. Each phase needs 1.25 x its measurement (MEASURED_MARGIN) within
// the template constant that charges it:
//   prepare     digesting, generating and compiling: the peak over the
//               footprint just before generation began, against
//               generation_peak_bytes + 8 MiB + compile_peak_bytes;
//   load+warm   loading and the warm-up prediction: the peak over the
//               footprint just before the load began, against
//               load_peak_bytes for the resolved compute units;
//   steady      ready, Core ML predictions running: the peak over the
//               footprint just before the load began, against the resident
//               charge (weights, 2 x I/O, workspace_bytes and the engine's
//               adapter copies, such as Parler's host quantizer). Generation
//               memory the allocator still holds when the load begins is the
//               prepare transient's, which the envelope charges next to the
//               resident; the whole run checks the sum;
//   whole run   the peak over the baseline (the footprint once it settled
//               under the schedule's ggml calls: settle_baseline), against
//               the envelope fit charges
//               (as measured: the envelope adds phases that each carry the
//               margin);
//   compiler    ANECompilerService's size while loading and warming (its
//               peak over every instance), against ane_compile_reserve_bytes
//               (when the units include the Neural Engine): no run could
//               start the service clean, and its growth over a service that
//               already holds memory understates a cold compile, so the
//               reserve charges its absolute size. The report also prints its
//               growth (the peak less its size just before the first load;
//               see qvac_coreml_memory::ane_compiler_growth) and labels that
//               baseline clean, dirty or unknown (no sample before the load).
// A run whose probes failed (no baseline, failed footprint samples, or on the
// Neural Engine no successful ANECompilerService query while loading, or
// compiler queries that failed twice in a row or in more than one query in
// ten, each after a retry) fails instead of counting the missing readings as
// 0 (probe_failures). An isolated failed compiler query is skipped, like one
// that crossed the load's start or end (ane_compiler_query_failure).
// generate, compile, load and warm are also reported on their own, each over
// the footprint just before that state began.
// `digest` is charged with the generation (one prepare charge) but is not
// evidence that the schedule sampled the generation itself.
enum class mem_phase { ggml, digest, generate, compile, load, warm, ready };

inline mem_phase mem_phase_of(const std::string & state) {
    if (state == "digesting") return mem_phase::digest;
    if (state == "generating") return mem_phase::generate;
    if (state == "compiling") return mem_phase::compile;
    if (state == "loading") return mem_phase::load;
    if (state == "warming") return mem_phase::warm;
    if (state == "ready") return mem_phase::ready;
    return mem_phase::ggml;  // idle, queued, deferred(memory): nothing of the sidecar's yet
}

struct mem_sample {
    uint64_t footprint = 0;
    mem_phase phase = mem_phase::ggml;
};

// Increments in bytes; the flags say which states were sampled.
struct mem_breakdown {
    uint64_t prepare = 0, generate = 0, compile = 0, load = 0, warm = 0, load_warm = 0, steady = 0, total = 0;
    uint64_t steady_over_base = 0;  // reported only
    bool generated = false, compiled = false, loaded = false, warmed = false, ready = false;
};

inline mem_breakdown mem_breakdown_of(const std::vector<mem_sample> & samples, uint64_t base) {
    // 1: prepare (digest, generate, compile); 2: load and warm-up; 0: the rest.
    const auto group = [](mem_phase p) {
        if (p == mem_phase::digest || p == mem_phase::generate || p == mem_phase::compile) return 1;
        if (p == mem_phase::load || p == mem_phase::warm) return 2;
        return 0;
    };
    const auto over = [](uint64_t v, uint64_t from) { return v > from ? v - from : (uint64_t) 0; };
    mem_breakdown b;
    uint64_t prev = base, phase_start = base, group_start = base;
    // The footprint just before the first load: the steady state is measured
    // from there, so generation memory the allocator still holds when the
    // load begins counts as the prepare's, not as resident.
    std::optional<uint64_t> load_start;
    mem_phase last = mem_phase::ggml;
    // The digest and the generation share one increment (from the
    // footprint before the digest), as one state did before they were told
    // apart; only a generating sample marks the generation sampled.
    const auto merged = [](mem_phase p) { return p == mem_phase::digest ? mem_phase::generate : p; };
    for (const mem_sample & s : samples) {
        if (merged(s.phase) != merged(last)) phase_start = prev;
        if (group(s.phase) != group(last)) group_start = prev;
        if (group(s.phase) == 2 && !load_start) load_start = group_start;
        const uint64_t inc = over(s.footprint, phase_start);
        switch (s.phase) {
            case mem_phase::digest: b.generate = std::max(b.generate, inc); break;
            case mem_phase::generate: b.generated = true; b.generate = std::max(b.generate, inc); break;
            case mem_phase::compile: b.compiled = true; b.compile = std::max(b.compile, inc); break;
            case mem_phase::load: b.loaded = true; b.load = std::max(b.load, inc); break;
            case mem_phase::warm: b.warmed = true; b.warm = std::max(b.warm, inc); break;
            case mem_phase::ready:
                b.ready = true;
                b.steady = std::max(b.steady, over(s.footprint, load_start.value_or(base)));
                b.steady_over_base = std::max(b.steady_over_base, over(s.footprint, base));
                break;
            case mem_phase::ggml: break;
        }
        if (group(s.phase) == 1) b.prepare = std::max(b.prepare, over(s.footprint, group_start));
        if (group(s.phase) == 2) b.load_warm = std::max(b.load_warm, over(s.footprint, group_start));
        b.total = std::max(b.total, over(s.footprint, base));
        prev = s.footprint;
        last = s.phase;
    }
    return b;
}

// The baseline must hold everything the process keeps before Core ML
// starts: memory that lands after it is charged to whichever Core ML phase
// is in progress. Two ggml warm-up calls are not always enough: on the CI's
// M4 Max the footprint can still move by 130-160 MiB a second or two later
// with nothing of Core ML's running. So the schedule runs its ggml call and
// reads the footprint after each one until the reads stay flat: at least
// `reads` reads, spanning at least `window`, all within `tolerance` of each
// other. Memory that lands inside the window restarts it. The wait gives up
// after `timeout`, and the schedule then fails.
struct settle_rule {
    size_t reads = 3;
    std::chrono::milliseconds window{3000};
    uint64_t tolerance = 2ull << 20;
    std::chrono::milliseconds timeout{30000};
};

// One footprint read, `at` from the start of the wait.
struct footprint_read {
    std::chrono::milliseconds at{0};
    uint64_t footprint = 0;
};

// The index of the first read of the settled window: the longest run of
// trailing reads within the tolerance of each other, when it holds at least
// rule.reads reads spanning at least rule.window. nullopt until then.
inline std::optional<size_t> settled_from(const std::vector<footprint_read> & reads, const settle_rule & rule) {
    if (reads.empty()) return std::nullopt;
    uint64_t lo = reads.back().footprint, hi = lo;
    size_t first = reads.size() - 1;
    while (first > 0) {
        const uint64_t f = reads[first - 1].footprint;
        if (std::max(hi, f) - std::min(lo, f) > rule.tolerance) break;
        lo = std::min(lo, f);
        hi = std::max(hi, f);
        --first;
    }
    if (reads.size() - first < rule.reads || reads.back().at - reads[first].at < rule.window) return std::nullopt;
    return first;
}

enum class settle_status { settled, unit_failed, probe_failed, never_settled };

struct settled_baseline {
    settle_status status = settle_status::never_settled;
    uint64_t base = 0;                    // the settled window's last read
    uint64_t last = 0;                    // the last read, settled or not
    size_t calls = 0;                     // ggml calls made while waiting
    std::chrono::milliseconds waited{0};  // from the start of the wait to the last read
    uint64_t low = 0, high = 0;           // the smallest and largest read
};

// Waits for the footprint to settle (settle_rule): runs `unit` (one ggml
// call of the schedule: bool(), false when it failed, which ends the wait),
// then reads the footprint with `probe` (bool(uint64_t &), false when it
// failed, which also ends it), timed by `now` (std::chrono::milliseconds()
// from any fixed point).
template <class Unit, class Probe, class Clock>
settled_baseline settle_footprint(Unit && unit, Probe && probe, Clock && now, const settle_rule & rule = {}) {
    settled_baseline out;
    std::vector<footprint_read> reads;
    const std::chrono::milliseconds start = now();
    for (;;) {
        if (!unit()) {
            out.status = settle_status::unit_failed;
            return out;
        }
        ++out.calls;
        uint64_t fp = 0;
        if (!probe(fp)) {
            out.status = settle_status::probe_failed;
            return out;
        }
        const std::chrono::milliseconds at = now() - start;
        out.low = reads.empty() ? fp : std::min(out.low, fp);
        out.high = std::max(out.high, fp);
        out.waited = at;
        out.last = fp;
        reads.push_back({at, fp});
        if (settled_from(reads, rule)) {
            out.status = settle_status::settled;
            out.base = fp;
            return out;
        }
        if (at >= rule.timeout) {
            out.status = settle_status::never_settled;
            return out;
        }
    }
}

// This process's settled footprint under `unit` (see settle_footprint).
template <class Unit>
settled_baseline settle_baseline(Unit && unit, const settle_rule & rule = {}) {
    return settle_footprint(
        unit, [](uint64_t & v) { return phys_footprint(v); },
        [] {
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch());
        },
        rule);
}

// The wait in the report's words: "settled at 238.5 MiB after 212 ggml calls
// in 3.1 s (reads 119.5 to 238.5 MiB)", or that it never settled.
inline std::string settle_report(const settled_baseline & s) {
    const auto mib = [](uint64_t v) { return (double) v / (1024.0 * 1024.0); };
    char line[256];
    const char * what = s.status == settle_status::settled       ? "settled at"
                        : s.status == settle_status::never_settled ? "never settled; last read"
                                                                   : "not settled (a call or probe failed); last read";
    std::snprintf(line, sizeof(line), "%s %.1f MiB after %zu ggml calls in %.1f s (reads %.1f to %.1f MiB)", what,
                  mib(s.last), s.calls,
                  (double) s.waited.count() / 1000.0, mib(s.low), mib(s.high));
    return line;
}

// The template's charges for one run and the envelope.
struct mem_charges {
    uint64_t prepare = 0, load = 0, resident = 0, ane_reserve = 0, envelope = 0;
};

// The template's memory constants are 1.25 x the largest value measured for
// each phase over every validated host and run (template.json
// memory.measured.margin), so a run passes only when 1.25 x what it measured
// stays within the constant. The whole run is held to the envelope as
// measured: the envelope adds phases that each carry the margin.
constexpr double MEASURED_MARGIN = 1.25;

// One line per charge the run exceeds (with `margin` applied to every phase
// but the whole run), or per state it never sampled.
inline std::vector<std::string> mem_failures(const mem_breakdown & b, uint64_t ane_compiler_load_peak,
                                             const mem_charges & c, double margin = MEASURED_MARGIN) {
    std::vector<std::string> out;
    const std::pair<bool, const char *> states[] = {{b.generated, "generating"}, {b.compiled, "compiling"},
                                                    {b.loaded, "loading"},       {b.warmed, "warming"},
                                                    {b.ready, "ready"}};
    for (const auto & [seen, state] : states) {
        if (!seen) out.push_back(std::string("the schedule never sampled the slot ") + state);
    }
    const auto over = [&out](const char * what, uint64_t got, uint64_t charged, double m) {
        const uint64_t need = (uint64_t) std::ceil((double) got * m);
        if (need <= charged) return;
        char line[256];
        std::snprintf(line, sizeof(line), "%s: %llu bytes measured, x%.2f = %llu over the charged %llu", what,
                      (unsigned long long) got, m, (unsigned long long) need, (unsigned long long) charged);
        out.push_back(line);
    };
    over("prepare", b.prepare, c.prepare, margin);
    over("load and warm-up", b.load_warm, c.load, margin);
    over("steady state (resident)", b.steady, c.resident, margin);
    over("whole run (envelope)", b.total, c.envelope, 1.0);
    if (c.ane_reserve > 0) {
        over("ANECompilerService size while loading (reserve)", ane_compiler_load_peak, c.ane_reserve, margin);
    }
    return out;
}

// The label of an ANECompilerService query bracketed by two slot-state
// reads: while loading when both reads are the load or the warm-up, before
// or after it when neither is, and no label (the sample is dropped) when the
// query crossed the start or the end of the load, so a size read before the
// load never stands for one during it, nor the reverse.
inline std::optional<bool> ane_query_loading(mem_phase before, mem_phase after) {
    const auto loading = [](mem_phase p) { return p == mem_phase::load || p == mem_phase::warm; };
    if (loading(before) != loading(after)) return std::nullopt;
    return loading(before);
}

// One call of the overlapped schedule: it counts as a ggml call or a Core ML
// call only when it succeeded on that backend (`ggml_label` being the stage's
// ggml label, `coreml_label` the route's own); a failed call, or one on any
// other backend, is bad and fails the run instead of filling the call counts.
enum class schedule_call { ggml, coreml, bad };

inline schedule_call classify_call(bool ok, const std::string & backend, const std::string & ggml_label,
                                   const std::string & coreml_label) {
    if (!ok) return schedule_call::bad;
    if (backend == ggml_label) return schedule_call::ggml;
    if (backend == coreml_label) return schedule_call::coreml;
    return schedule_call::bad;
}

// What the probes failed to measure: the baseline, footprint samples, or (on
// the Neural Engine) ANECompilerService while loading, or for longer than an
// isolated failed query (ane_compiler_query_failure). A run with any of them
// fails instead of counting the missing readings as 0.
inline std::vector<std::string> probe_failures(bool base_ok, size_t footprint_failures, bool ane_units,
                                               const AneGrowth & ane) {
    std::vector<std::string> out;
    if (!base_ok) out.push_back("no footprint baseline (the probe failed)");
    if (footprint_failures > 0) out.push_back(std::to_string(footprint_failures) + " footprint probe(s) failed");
    if (ane_units && !ane_compiler_measured(ane)) {
        out.push_back("no successful ANECompilerService query while loading or warming");
    }
    if (ane_units) {
        if (std::optional<std::string> lost = ane_compiler_query_failure(ane)) out.push_back(*lost);
    }
    return out;
}

}  // namespace qvac_coreml_memory
