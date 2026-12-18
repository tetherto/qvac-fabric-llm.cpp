#pragma once

// Generation glue for engines: the template a stage generates from, its match
// against the engine's GGUF, the PrepareFn of route `generate` and the lease a
// LoadFn holds on a generated artifact.
//
// Every function is available in every build. Without <P>_COREML_GENERATE
// (built() false) probe() reports the template as unavailable, so plan()
// never chooses `generate` and nothing here touches the cache.

#include "qvac_coreml/options.h"
#include "qvac_coreml/slot.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace QVAC_COREML_NS {
namespace generation {

// Whether this library compiled the generator and its templates in.
bool built();

// The envelope margin when template.json gives none (or a non-positive one).
constexpr double kDefaultMargin = 1.25;

// template.json `memory` and the I/O of its functions: what the Core ML
// envelope of a generated stage charges. Optional values are the template's
// "use the default" nulls.
struct TemplateMemory {
    uint64_t weight_bin_size = 0;
    uint64_t runtime_weight_bytes = 0;
    uint64_t workspace_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t generation_peak_bytes = 0;
    uint64_t io_bytes = 0;  // every function's inputs and outputs, at their dtypes
    std::optional<uint64_t> compile_peak_bytes;
    std::optional<uint64_t> ane_compile_reserve_bytes;
    std::optional<uint64_t> load_peak_cpu_and_ane;
    std::optional<uint64_t> load_peak_all;
    std::optional<uint64_t> load_peak_cpu_and_gpu;
    std::optional<uint64_t> load_peak_cpu_only;
    double margin = kDefaultMargin;
    std::vector<ComputeUnits> validated_units;  // memory.validated_for[].units
};

// The margin envelope_bytes() applies: m.margin, or kDefaultMargin when that
// is not positive.
inline double margin_of(const TemplateMemory & m) {
    return m.margin > 0 ? m.margin : kDefaultMargin;
}

// The Core ML envelope of one generated stage, from its template:
//   resident  = runtime_weight_bytes + 2 x io_bytes + state + workspace
//   transient = max(prepare_peak, load_peak), where
//               prepare_peak = generation_peak_bytes + 8 MiB + compile_peak_bytes
//                              (default 0.5 x weight_bin_size)
//               load_peak    = the template's value for `units`, by default
//                              0.25 x weight_bin_size for cpu_and_ane and
//                              1.0 x for the other unit classes
// Each part is returned unmargined; envelope_bytes() applies the margin.
uint64_t resident_bytes(const TemplateMemory & m);
uint64_t prepare_peak_bytes(const TemplateMemory & m);
uint64_t load_peak_bytes(const TemplateMemory & m, ComputeUnits units);
uint64_t transient_bytes(const TemplateMemory & m, ComputeUnits units);
uint64_t envelope_bytes(const TemplateMemory & m, ComputeUnits units);
// The memory admission reserve of a cold ANE load (default 1.6 x weight_bin_size).
uint64_t ane_compile_reserve_bytes(const TemplateMemory & m, ComputeUnits units);

// One template considered for one stage of one GGUF.
struct Candidate {
    std::string template_id;
    bool available = false;  // the library has the template (embedded, or the development override)
    bool matched = false;    // template.json `match` and every recipe source accept the GGUF
    std::string reason;      // why not available or not matched
    const void * tmpl = nullptr;  // the template, alive for the process (PrepareRequest::tmpl)
    std::string sha256_hex;
    std::optional<ComputeUnits> default_units;  // template.json default_compute_units
    TemplateMemory memory;
    // template.json prefer_ggml_on: device classes where the engine prefers
    // its ggml stage over a generated sidecar. The engine decides the device
    // class (PlanInput::device_excluded); the runtime never reads it.
    std::vector<std::string> prefer_ggml_on;
    // template.json expected_warm_load_ms per function (positive values only):
    // the bounded wait's expected warm load before this host observed one
    // (SlotSpec::expected_warm_load_ms).
    std::map<std::string, int64_t> expected_warm_load_ms;
    // template.json functions[].name, in order ("main" for a one-function
    // template): the functions of the generated artifact, one slot each.
    std::vector<std::string> functions;
    // template.json multifunction_ane: generation needs macOS 15.7
    // (PlanInput::multifunction_ane).
    bool multifunction_ane = false;
};

// Looks the templates up (embedded, or <resolved.template_dir>/<id> where the
// development override is compiled in) and matches each against `gguf_path`,
// opened once. Reads only GGUF metadata and tensor shapes; never the cache.
std::vector<Candidate> probe(const std::vector<std::string> & template_ids, const std::string & gguf_path,
                             const Resolved & resolved);

// The stat tuple of `path` with its realpath (PrepareRequest::source).
bool source_stat(const std::string & path, SourceStat & out);

// The identity of the file an engine read through `fd`, for prepare_request:
// fstat of that descriptor, with `path`'s realpath (the path prepare opens).
// An engine that opens its GGUF once and reads the metadata and every weight
// through this one descriptor gets the loaded file's identity by
// construction; prepare then opens `path` and fails with source_changed unless
// it is that file. False when `fd` cannot be fstat'ed (or without the
// generator). The preferred form: path samples (below) cannot see a file
// swapped and restored between them.
bool source_stat_fd(int fd, const std::string & path, SourceStat & out);

// Check the source identity before the engine's first read and after its last
// read. Prefer source_stat_fd on the retained descriptor. Engines that reopen
// the file can use source_stat before the first open and after the last read,
// but cannot detect a pathname swap that was undone between the two samples.
// If either sample fails, the identity changes, or the resolved path changes,
// prepare fails with source_changed.
SourceStat loaded_source(const SourceStat & before, bool ok_before, const SourceStat & after, bool ok_after,
                         const std::string & path);

// The PrepareRequest of route `generate` for a matched candidate. A source
// marked `changed` is never deduplicated with another engine's job.
PrepareRequest prepare_request(const Candidate & c, const SourceStat & source, const Resolved & resolved);

// PrepareFn of route `generate`: the cache pipeline (memo, digest, generate,
// compile, publish, adopt) with the on-device compile. The artifact's lease
// is released when it returns; the LoadFn takes its own (begin_load). An
// unsupported cache volume returns PrepareResult::unsupported ("cache_fs").
PrepareResult prepare(const PrepareRequest & req, PrepareContext & ctx);

// LookupFn of route `generate` (SlotSpec::lookup_fn): the complete artifact
// the cache's memo maps this source (same file identity, template and
// options) to. Reads only the cache: no digest, no generation, no lock kept.
// A source marked `changed` always misses (prepare refuses it).
bool lookup(const PrepareRequest & req, PrepareResult & out);

// For LoadFns. A generated artifact (LoadRequest::tmpl set) loads under the
// shared lease of its cache entry: begin_load takes it and returns false
// when the load must not start (`out` then carries would_block, or the
// error with artifact_gone when the artifact is gone or incomplete, which
// returns the slot to preparation). end_load, after the engine's load,
// touches used/<key> and clears the (function, units) load failure record on
// success, and releases the lease on failure. A failure is recorded (a repeat
// in another process promotes it to deterministic, except resource errors,
// and begin_load then refuses to load); a rejection (LoadResult::rejected, or
// a deterministic error) that is not a resource error also moves the artifact
// to quarantine/ under the key's exclusive lock and sets artifact_gone, so the
// slot regenerates it once. Both do nothing for a prebuilt artifact.
bool begin_load(const LoadRequest & req, LoadResult & out);
void end_load(const LoadRequest & req, LoadResult & out);

// Tests: replaces the on-device compile of prepare(). It writes the compiled
// bundle at `mlmodelc_out` and returns "" on success or an error message.
// Null restores the Core ML compile.
using CompileOverride = std::string (*)(const std::string & mlpackage, const std::string & mlmodelc_out);
void set_compile_override(CompileOverride fn);

}  // namespace generation
}  // namespace QVAC_COREML_NS
