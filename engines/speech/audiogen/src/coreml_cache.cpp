#include "audiogen-cpp/coreml_cache.h"

#if defined(QVAC_COREML_NS)
#include "qvac_coreml/host.h"
#endif

namespace tts_cpp::acestep {

#if defined(QVAC_COREML_NS)
namespace {

namespace host = QVAC_COREML_NS::host;

// The <P>_COREML_* prefix each family's engine resolves its options with.
std::string env_prefix(const std::string & family) { return host::env_prefix_of(family); }

}  // namespace
#endif

std::string coreml_capabilities_json() {
#if defined(QVAC_COREML_NS)
    return host::capabilities_json();
#else
    return R"({"schema":1,"coreml_build":false,"generation_build":false,"os":null,"templates":[],)"
           R"("retired_template_ids":[]})";
#endif
}

std::string coreml_eligibility_json(const std::string & cache_dir, const std::string & family,
                                    const std::string & gguf_path) {
#if defined(QVAC_COREML_NS)
    host::EligibilityRequest req;
    req.cache_dir = cache_dir;
    req.env_prefix = env_prefix(family);
    req.family = family;
    req.gguf_path = gguf_path;
    return host::eligibility_json(req);
#else
    (void) cache_dir;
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

}  // namespace tts_cpp::acestep
