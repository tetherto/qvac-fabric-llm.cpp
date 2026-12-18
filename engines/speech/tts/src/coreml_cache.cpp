#include "tts-cpp/coreml_cache.h"

#if defined(QVAC_COREML_NS)
#include "cosyvoice_coreml_stages.h"
#include "pocket/coreml.h"
#include "qvac_coreml/host.h"
#include "supertonic_vocoder_coreml.h"
#if defined(QVAC_COREML_GENERATE)
#include "../coreml-provided/chatterbox.h"
#include "../coreml-provided/pocket.h"
#endif
#endif

namespace tts_cpp {

#if defined(QVAC_COREML_NS)
namespace {

namespace host = QVAC_COREML_NS::host;

template <typename To, typename From> To map_enum(From v) { return static_cast<To>(static_cast<int>(v)); }

QVAC_COREML_NS::Options to_runtime_options(const CoremlOptions & o) {
    namespace rt = QVAC_COREML_NS;
    static_assert(static_cast<int>(CoremlOptions::Use::require) == static_cast<int>(rt::Use::require), "Use");
    static_assert(static_cast<int>(CoremlOptions::Generate::background) == static_cast<int>(rt::Generate::background),
                  "Generate");
    static_assert(static_cast<int>(CoremlOptions::Wait::call) == static_cast<int>(rt::Wait::call), "Wait");
    static_assert(static_cast<int>(CoremlOptions::Prewarm::all) == static_cast<int>(rt::Prewarm::all), "Prewarm");
    rt::Options r;
    r.use = map_enum<rt::Use>(o.use);
    r.generate = map_enum<rt::Generate>(o.generate);
    r.wait = map_enum<rt::Wait>(o.wait);
    r.prewarm = map_enum<rt::Prewarm>(o.prewarm);
    r.cache_dir = o.cache_dir;
    r.compute_units = o.compute_units;
    r.strict_wait_ms = o.strict_wait_ms;
    r.memory_budget_bytes = o.memory_budget_bytes;
    return r;
}

// The <P>_COREML_* prefix each family's engine resolves its options with: the
// family upper-cased (host::env_prefix_of), except CosyVoice's.
std::string env_prefix(const std::string & family) {
    return family == COSYVOICE_COREML_FAMILY ? COSYVOICE_COREML_ENV_PREFIX : host::env_prefix_of(family);
}

}  // namespace
#endif

std::string coreml_capabilities_json() {
#if defined(QVAC_COREML_NS)
    return host::capabilities_json();
#else
    return R"({"schema":1,"coreml_build":false,"generation_build":false,"os":null,"templates":[],)"
           R"("retired_template_ids":[],"invalid_templates":[]})";
#endif
}

std::string coreml_eligibility_json(const std::string & cache_dir, const CoremlOptions & options,
                                    const std::string & family, const std::string & gguf_path) {
#if defined(QVAC_COREML_NS)
    host::EligibilityRequest req;
    req.cache_dir = cache_dir;
    req.options = to_runtime_options(options);
    req.env_prefix = env_prefix(family);
    req.family = family;
    req.gguf_path = gguf_path;
#if defined(QVAC_COREML_GENERATE)
    // The provided() keys of the templates, registered as the engines do
    // before they probe, so a host that links none of their code gets them.
    QVAC_COREML_NS::chatterbox_provided::register_all();
    QVAC_COREML_NS::pocket_provided::register_all();
#endif
    // Supertonic skips a generated vocoder on the device classes its template
    // lists in prefer_ggml_on (supertonic_vocoder_coreml.h).
    if (family == supertonic::detail::SUPERTONIC_VOCODER_FAMILY) {
        req.prefers_ggml = [](const std::vector<std::string> & prefer_ggml_on) {
            return supertonic::detail::supertonic_prefers_ggml(prefer_ggml_on,
                                                               supertonic::detail::supertonic_cpu_brand());
        };
    }
    // CosyVoice and Pocket resolve their options beyond the common variables
    // (the legacy COSYVOICE_COREML_COMPUTE_UNITS=disabled; Pocket's step,
    // which keeps its default units for cpu_and_ane): ask them.
    CoremlOptions resolved = options;
    if (!cache_dir.empty()) resolved.cache_dir = cache_dir;
    if (family == COSYVOICE_COREML_FAMILY) {
        req.resolve_stage = [resolved](const std::string &) { return cosyvoice_resolve_coreml(resolved); };
    } else if (family == pocket::detail::COREML_FAMILY) {
        req.resolve_stage = [resolved](const std::string & stage) {
            namespace pd = pocket::detail;
            pd::CoremlEngineOptions engine;
            engine.coreml = resolved;
            return pd::coreml_resolve_stage(engine, stage == "step" ? pd::CoremlStage::step : pd::CoremlStage::decoder);
        };
    }
    return host::eligibility_json(req);
#else
    (void) cache_dir;
    (void) options;
    (void) family;
    (void) gguf_path;
    return R"({"schema":1,"generate":false,"state":"unsupported","reason":"build","template_id":"",)"
           R"("cache_dir":"","templates":[]})";
#endif
}

std::string coreml_prune_cache_json(const std::string & cache_dir, const std::string & mode,
                                    std::optional<int64_t> grace_s, const std::vector<std::string> & dead_paths) {
#if defined(QVAC_COREML_NS)
    host::PruneRequest req;
    req.cache_dir = cache_dir;
    req.mode = mode;
    req.grace_s = grace_s;
    req.dead_paths = dead_paths;
    return host::prune_cache_json(req);
#else
    (void) cache_dir;
    (void) grace_s;
    (void) dead_paths;
    const bool known = mode == "routine" || mode == "scoped" || mode == "all";
    return R"({"schema":1,"generation_build":false,"mode":")" + (known ? mode : std::string()) +
           R"(","deleted":[],"busy":[],"swept":{"memos":0,"staging":0,"tmp":0,"failed":0,"quarantine":0,"hints":0}})";
#endif
}

}  // namespace tts_cpp
