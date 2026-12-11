// test-audiogen-coreml-cache: the Core ML host API of libaudiogen-cpp (audiogen-cpp/coreml_cache.h),
// called through the library, in builds with Core ML and without
// (coreml/test/host_api_check.h).

#include "audiogen-cpp/coreml_cache.h"

#include "host_api_check.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

int main() {
    host_api_check::Api api;
    api.capabilities = [] { return tts_cpp::acestep::coreml_capabilities_json(); };
    api.eligibility = [](const std::string & cache_dir, const std::string & family, const std::string & gguf) {
        return tts_cpp::acestep::coreml_eligibility_json(cache_dir, family, gguf);
    };
    api.prune = [](const std::string & cache_dir, const std::string & mode, std::optional<int64_t> grace_s,
                   const std::vector<std::string> & dead_paths) {
        return tts_cpp::acestep::coreml_prune_cache_json(cache_dir, mode, grace_s, dead_paths);
    };
    host_api_check::Expect ex;
    ex.coreml_build = QVAC_HOST_EXPECT_COREML != 0;
    ex.generation_build = QVAC_HOST_EXPECT_GENERATION != 0;
    ex.template_ids = host_api_check::split_ids(QVAC_HOST_EXPECT_TEMPLATES);
    return host_api_check::run("test-audiogen-coreml-cache", api, ex);
}
