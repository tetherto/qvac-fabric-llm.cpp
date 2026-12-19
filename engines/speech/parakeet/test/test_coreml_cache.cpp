// test-parakeet-coreml-cache: the Core ML host API of libqvac-parakeet (parakeet/coreml_cache.h),
// called through the library, in builds with Core ML and without
// (coreml/test/host_api_check.h).

#include "parakeet/coreml_cache.h"

#include "host_api_check.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace {

// The environment prefix of each family's engine.
const std::map<std::string, std::string> ENV_PREFIXES = {
    {"moss-transcribe", "MOSS"},         {"nemotron-diarization", "PARAKEET"}, {"parakeet-ctc", "PARAKEET"},
    {"parakeet-eou", "PARAKEET"},        {"parakeet-rnnt", "PARAKEET"},        {"parakeet-tdt", "PARAKEET"},
    {"sortformer-diarization", "PARAKEET"},
};

std::string eligibility_with(const std::string & cache_dir, const std::string & family,
                             const host_api_check::Options & o) {
    parakeet::CoremlOptions options;
    if (o.use_off) options.use = parakeet::CoremlOptions::Use::off;
    if (o.generate_never) options.generate = parakeet::CoremlOptions::Generate::never;
    if (!o.compute_units.empty()) options.compute_units = o.compute_units;
    return parakeet::coreml_eligibility_json(cache_dir, options, family);
}

}  // namespace

int main() {
    host_api_check::Api api;
    api.capabilities = [] { return parakeet::coreml_capabilities_json(); };
    api.eligibility = [](const std::string & cache_dir, const std::string & family, const std::string & gguf) {
        return parakeet::coreml_eligibility_json(cache_dir, parakeet::CoremlOptions{}, family, gguf);
    };
    api.prune = [](const std::string & cache_dir, const std::string & mode, std::optional<int64_t> grace_s,
                   const std::vector<std::string> & dead_paths) {
        return parakeet::coreml_prune_cache_json(cache_dir, mode, grace_s, dead_paths);
    };
    host_api_check::Expect ex;
    ex.coreml_build = QVAC_HOST_EXPECT_COREML != 0;
    ex.generation_build = QVAC_HOST_EXPECT_GENERATION != 0;
    ex.template_ids = host_api_check::split_ids(QVAC_HOST_EXPECT_TEMPLATES);
    int rc = host_api_check::run("test-parakeet-coreml-cache", api, ex);
    if (ex.generation_build && host_api_check::check_wiring(api.capabilities, eligibility_with, ENV_PREFIXES) != 0) {
        rc = 1;
    }
    return rc;
}
