#pragma once

// Internal to the generation glue (src/generation.cpp); the cache tests drive
// the scheduler through it, and the host API (src/host.cpp) probes its catalog.

#include "cache.h"
#include "qvac_coreml/generation.h"
#include "qvac_coreml/recipe.h"
#include "qvac_coreml/slot.h"

#include <memory>
#include <string>
#include <vector>

namespace QVAC_COREML_NS {
namespace generation {
namespace internal {

// The PrepareResult of route `generate` for one run of the cache pipeline. An
// unsupported cache volume becomes PrepareResult::unsupported, not an error.
PrepareResult result_of(cache::PrepareOutcome & o);

// An available candidate for `t` that has not met a GGUF (matched false, no
// reason): its identity, default units, memory and device preference.
Candidate describe(const recipe::Template & t);

// probe() over templates the caller holds (the host API's catalog) instead of
// template ids: each is matched against `gguf_path`, which is opened once.
// Every candidate is available; Candidate::tmpl points into `templates`.
std::vector<Candidate> probe_templates(const std::vector<std::shared_ptr<const recipe::Template>> & templates,
                                       const std::string & gguf_path);

}  // namespace internal
}  // namespace generation
}  // namespace QVAC_COREML_NS
