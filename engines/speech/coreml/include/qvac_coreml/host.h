#pragma once

// The host API behind each engine's public coreml_cache.h: what this library
// can generate (capabilities), whether a model would generate with given
// options and cache directory (eligibility), and the cache sweep (prune), each
// returned as a JSON string. Static: it needs no engine instance, reads the
// device facts itself and starts no runtime thread.
//
// Every function is available in every build. Without the generator
// (<P>_COREML_GENERATE off, or a test copy without ggml) capabilities report
// generation_build false and no template, eligibility never says generate,
// and prune deletes nothing.

#include "qvac_coreml/options.h"
#include "qvac_coreml/recipe.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace QVAC_COREML_NS {
namespace host {

// What a library generates from: the templates it embeds and the template
// ids it retired. Its prune owns exactly these ids (and the invalid ones);
// other ids belong to another library and are left alone.
struct Library {
    std::vector<std::shared_ptr<const recipe::Template>> templates;  // sorted by id
    std::vector<std::string> retired_ids;                            // sorted
    // Embedded templates that do not parse (a build defect), with the error:
    // capabilities list them, eligibility knows nothing of them (as engine
    // construction, which reports them absent), and prune still owns their
    // artifacts. Sorted by id.
    std::vector<std::pair<std::string, std::string>> invalid;
};

// This library's: the embedded templates (src/templates.h) and the retired
// ids its build lists. Empty without the generator.
Library embedded_library();

// The library of the templates `ids` (sorted), each made by `load` (null:
// none), and `retired_ids`: a template whose `load` throws is listed in
// `invalid` and the others stay usable (embedded_library() loads the
// embedded templates this way).
Library library_of(const std::vector<std::string> & ids,
                   const std::function<std::shared_ptr<const recipe::Template>(const std::string & id)> & load,
                   std::vector<std::string> retired_ids);

// The device facts the answers depend on. Tests inject their own.
struct Facts {
    Platform platform = Platform::other;
    OsVersion os;
    std::string os_build;
    // Whether generation can run on the volume that holds `dir` (or would
    // hold it: the nearest existing ancestor); `why` describes the volume when
    // not. Null: statfs, accepting a local apfs or hfs volume on Apple, as
    // generation does.
    std::function<bool(const std::string & dir, std::string & why)> cache_fs;
    GetenvFn getenv_fn = nullptr;  // resolve_coreml's; null: the process environment
};

// The device this library runs on.
Facts device_facts();

// {schema, coreml_build, generation_build, os: {platform, version, build},
//  templates: [{id, family, stage, min_os, os_supported}], retired_template_ids,
//  invalid_templates: [{id, error}]}
// min_os is the macOS floor plan() applies to the template (15.0, or 15.7 for
// a multifunction ANE template), so os_supported agrees with eligibility.
std::string capabilities_json(const Library & lib, const Facts & facts);

struct EligibilityRequest {
    std::string cache_dir;   // non-empty: replaces options.cache_dir
    Options options;
    std::string env_prefix;  // the family's <P>_COREML_* environment variables
    std::string family;      // template.json `family`
    std::string gguf_path;   // "": decide without the GGUF
    // The engine's device preference: true when this device's class is in
    // the template's prefer_ggml_on. Null: no template is excluded.
    std::function<bool(const std::vector<std::string> & prefer_ggml_on)> prefers_ggml;
    // The engine's own resolution of `options` (with `cache_dir`) for a
    // template stage, where it goes beyond resolve_coreml (legacy variables,
    // per-stage units). Null: resolve_coreml with env_prefix.
    std::function<Resolved(const std::string & stage)> resolve_stage;
};

// Whether a model of `family` would generate its sidecar. Decided as engine
// construction decides it (resolve_coreml, then plan() per template, with no
// adjacent prebuilt), plus the cache volume check generation applies; it
// never reads the cache, and does not assess memory (fit does).
//   {schema, generate, state, reason, template_id, cache_dir,
//    templates: [{id, stage, generate, state, reason, compute_units}]}
// With `gguf_path`, a template generates only if it matches the GGUF.
// Without it, a template generates only if it is its stage's only template
// (a single-geometry family such as Audio8 or ACE-Step); otherwise its state
// is no_template with reason gguf_required. The top level is the first
// template that generates; otherwise the first that matched; otherwise the
// first. A family with no template here gets plan()'s answer for "no
// template" and an empty list. Throws std::invalid_argument for an empty
// family and for options engine construction rejects.
std::string eligibility_json(const Library & lib, const Facts & facts, const EligibilityRequest & req);

struct PruneRequest {
    std::string cache_dir;
    std::string mode;                     // routine | scoped | all
    std::optional<int64_t> grace_s;       // routine; unset: 30 days
    std::vector<std::string> dead_paths;  // scoped; a relative path is in the working directory
    std::string tmp_dir;                  // tests: routine's sweep of compile outputs ("" -> the user temp dir)
    std::optional<int64_t> now_s;         // tests
};

// cache::prune() with the library's catalog:
//   {schema, generation_build, mode, deleted: [artifact directory names],
//    busy: [leased artifacts, skipped], swept: {memos, staging, tmp, failed,
//    quarantine, hints}}
// Throws std::invalid_argument for an empty cache directory, an unknown mode,
// a negative grace or a scoped prune without a path.
std::string prune_cache_json(const Library & lib, const PruneRequest & req);

// The engines' entries: embedded_library() and device_facts().
std::string capabilities_json();
std::string eligibility_json(const EligibilityRequest & req);
std::string prune_cache_json(const PruneRequest & req);

// The default <P> of a family's environment variables: the family upper-cased,
// with every character other than a letter or a digit written as '_'
// ("parler" -> "PARLER").
std::string env_prefix_of(const std::string & family);

}  // namespace host
}  // namespace QVAC_COREML_NS
