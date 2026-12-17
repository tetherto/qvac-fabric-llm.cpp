#pragma once

// Host API for the Core ML runtime of libaudiogen-cpp (ACE-Step): what this
// build can generate, whether a model would generate its sidecar, and the
// sweep of a Core ML cache directory. None of them needs an engine instance;
// each returns a JSON object (schema 1). coreml/README.md ("Host API")
// describes the fields.
//
// In builds without Core ML (AUDIOGEN_COREML off, every non-Apple build) they
// do nothing: capabilities report coreml_build and generation_build false,
// eligibility never says generate, and prune deletes nothing, without
// checking the arguments.

#include "audiogen-cpp/coreml_options.h"
#include "audiogen-cpp/export.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace tts_cpp::acestep {

// {schema, coreml_build, generation_build, os: {platform, version, build},
//  templates: [{id, family, stage, min_os, os_supported}],
//  retired_template_ids, invalid_templates: [{id, error}]}: whether this
// library has the generator, the device's OS, the templates it embeds with the
// macOS each needs, and any embedded template that does not parse.
AUDIOGEN_API std::string coreml_capabilities_json();

// Whether a model of `family` (a template's family: "acestep") would generate
// its sidecar with `options` (EngineOptions::coreml) and `cache_dir`
// (non-empty: replaces options.cache_dir), decided as the engine decides at
// construction (the options resolved with the family's environment,
// <FAMILY>_COREML_* and QVAC_COREML_CACHE_DIR; the OS, the build, the
// template match), with no prebuilt sidecar next to the GGUF, plus the check
// that the cache directory's volume supports generation. It reads only the
// GGUF header, never the cache, and does not assess memory (fit does).
//   {schema, generate, state, reason, template_id, cache_dir,
//    templates: [{id, stage, generate, state, reason, compute_units}]}
// Without `gguf_path` only a stage with a single template can generate;
// otherwise the reason is gguf_required. Throws std::invalid_argument for an
// empty family and for options the engine rejects (an invalid compute_units,
// a negative strict_wait_ms or memory budget).
AUDIOGEN_API std::string coreml_eligibility_json(const std::string & cache_dir, const CoremlOptions & options,
                                                 const std::string & family, const std::string & gguf_path = {});

// Sweeps `cache_dir` of this library's generated sidecars (the templates it
// embeds or retired; other libraries' entries are left alone):
//   routine: unreferenced artifacts unused for `grace_s` (default 30 days),
//            dead references older than that, and leftovers;
//   scoped:  artifacts every reference of which is dead and under
//            `dead_paths` (the deleted models' files or directories);
//   all:     every artifact, reference, hint and leftover of this library.
// An artifact a loaded model holds is skipped and listed as busy.
//   {schema, generation_build, mode, deleted: [...], busy: [...],
//    swept: {memos, staging, tmp, failed, quarantine, hints}}
// Throws std::invalid_argument for an empty cache_dir, an unknown mode, a
// negative grace_s or a scoped sweep without a path.
AUDIOGEN_API std::string coreml_prune_cache_json(const std::string & cache_dir, const std::string & mode,
                                                 std::optional<int64_t> grace_s = std::nullopt,
                                                 const std::vector<std::string> & dead_paths = {});

}  // namespace tts_cpp::acestep
