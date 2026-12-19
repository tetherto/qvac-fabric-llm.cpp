// test-coreml-host: the host API (qvac_coreml/host.h) of a library that embeds
// the toy templates and retires one template id (qvac-coreml-toy), through
// the engines' entries: the embedded table and the device. Capabilities list
// what the library embeds and retired; eligibility matches toy GGUFs against
// the embedded templates on this device; prune collects the embedded and
// retired ids and leaves another library's alone. No Core ML call.

#include "qvac_coreml/host.h"
#include "toy_gguf.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <climits>
#include <stdlib.h>
#include <unistd.h>

namespace host = QVAC_COREML_NS::host;
namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

int g_failures = 0;

void check(bool ok, const std::string & what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

json parse(const std::string & text) {
    json j = json::parse(text, nullptr, false);
    check(j.is_object(), "a JSON object: " + text);
    return j.is_object() ? j : json::object();
}

std::vector<std::string> strings(const json & a) {
    std::vector<std::string> v;
    if (a.is_array()) {
        for (const json & x : a) v.push_back(x.is_string() ? x.get<std::string>() : "?");
    }
    std::sort(v.begin(), v.end());
    return v;
}

const json * entry(const json & doc, const std::string & id) {
    for (const json & t : doc["templates"]) {
        if (t.value("id", "") == id) return &t;
    }
    return nullptr;
}

}  // namespace

int main() {
    const char * t = std::getenv("TMPDIR");
    std::string base = (t && *t ? std::string(t) : std::string("/tmp")) + "/qvac-coreml-host-XXXXXX";
    if (::mkdtemp(base.data()) == nullptr) {
        std::perror("mkdtemp");
        return 1;
    }
    char rp[PATH_MAX];
    const fs::path td = ::realpath(base.c_str(), rp) ? rp : base.c_str();

    // Capabilities: the embedded table and the retired id.
    const json cap = parse(host::capabilities_json());
    check(cap.value("coreml_build", false) && cap.value("generation_build", false), "generation is compiled in");
    std::vector<std::string> ids;
    for (const json & x : cap["templates"]) ids.push_back(x.value("id", ""));
    check(ids == std::vector<std::string>({"toy-multi", "toy-state", "toy-stateless"}), "the embedded toys");
    check(strings(cap["retired_template_ids"]) == std::vector<std::string>({"toy-retired"}), "the retired id");
    check(cap["os"].value("platform", "") == "macos", "the device: " + cap["os"].dump());
    const bool os_ok = cap["templates"][0].value("os_supported", false);

    // Eligibility on this device: the toys match their own GGUF and are
    // validated for no units (or the OS is below the floor).
    const std::string match = (td / "stateless.gguf").string();
    const std::string mismatch = (td / "mismatch.gguf").string();
    check(toy_gguf::write(match, "stateless") && toy_gguf::write(mismatch, "stateless", 16), "toy GGUFs");
    host::EligibilityRequest req;
    req.cache_dir = (td / "cache").string();
    req.env_prefix = "QVAC_TOY";
    req.family = "qvac-toy";
    req.gguf_path = match;
    json j = parse(host::eligibility_json(req));
    const json * e = entry(j, "toy-stateless");
    const std::string want = os_ok ? "unsupported:unvalidated_units" : "unsupported:os";
    check(!j.value("generate", true) && e && e->value("state", "") + ":" + e->value("reason", "") == want,
          "toy-stateless on its GGUF: " + want);
    e = entry(j, "toy-multi");
    check(e && e->value("state", "") == "no_template", "toy-multi does not match it");
    req.gguf_path = mismatch;
    j = parse(host::eligibility_json(req));
    check(!j.value("generate", true) && j.value("state", "") == "no_template", "no toy matches a wrong w1");

    // Prune: the embedded and retired ids are this library's; another id is not.
    const fs::path artifacts = td / "cache" / "qvac-coreml-v1" / "artifacts";
    const std::vector<std::string> mine = {"toy-retired.00000000000000000000000000000002",
                                           "toy-stateless.00000000000000000000000000000001"};
    const std::string theirs = "other-addon.00000000000000000000000000000003";
    for (const std::string & n : {mine[0], mine[1], theirs}) {
        fs::create_directories(artifacts / n / "model.mlmodelc");
        std::ofstream(artifacts / n / "artifact.json") << "{}";
    }
    host::PruneRequest pr;
    pr.cache_dir = (td / "cache").string();
    pr.mode = "routine";
    pr.tmp_dir = (td / "tmp").string();
    j = parse(host::prune_cache_json(pr));
    check(j["deleted"].empty(), "routine keeps fresh artifacts");
    pr.now_s = static_cast<int64_t>(std::time(nullptr)) + 31LL * 24 * 3600;
    j = parse(host::prune_cache_json(pr));
    check(strings(j["deleted"]) == mine, "routine collects the embedded and retired ids after the grace period");
    check(fs::exists(artifacts / theirs), "another library's artifact stays");
    pr.mode = "all";
    pr.now_s.reset();
    j = parse(host::prune_cache_json(pr));
    check(j["deleted"].empty() && fs::exists(artifacts / theirs), "all leaves another library's artifact");

    std::error_code ec;
    fs::remove_all(td, ec);
    std::printf("test-coreml-host: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
