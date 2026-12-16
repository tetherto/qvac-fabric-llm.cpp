// The host API (include/qvac_coreml/host.h): capabilities, eligibility and cache
// prune as JSON.

#include "qvac_coreml/host.h"

#include "device.h"
#include "qvac_coreml/generation.h"
#include "qvac_coreml/manager.h"
#include "qvac_coreml/status.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <stdexcept>

#if defined(QVAC_COREML_GENERATE)
#include "cache.h"
#include "generation_internal.h"
#include "templates.h"

#include <cerrno>
#include <filesystem>
#include <sys/stat.h>
#endif

namespace QVAC_COREML_NS {
namespace host {

namespace {

using json = nlohmann::json;

constexpr int SCHEMA = 1;

// Paths and reasons are reported as they are; bytes that are not UTF-8 never
// make dump() throw.
std::string dump(const json & j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

const char * platform_name(Platform p) {
    switch (p) {
        case Platform::macos: return "macos";
        case Platform::ios: return "ios";
        case Platform::other: break;
    }
    return "other";
}

std::string version_string(const OsVersion & v) {
    return std::to_string(v.major) + "." + std::to_string(v.minor) + "." + std::to_string(v.patch);
}

json os_json(const Facts & f) {
    return json{{"platform", platform_name(f.platform)}, {"version", version_string(f.os)}, {"build", f.os_build}};
}

// Throws std::invalid_argument for a request no build accepts.
void check_prune_request(const PruneRequest & req) {
    if (req.cache_dir.empty()) throw std::invalid_argument("coreml prune: the cache directory is empty");
    if (req.mode != "routine" && req.mode != "scoped" && req.mode != "all") {
        throw std::invalid_argument("coreml prune: unknown mode '" + req.mode + "' (expected routine, scoped or all)");
    }
    if (req.grace_s && *req.grace_s < 0) throw std::invalid_argument("coreml prune: the grace period is negative");
    if (req.mode == "scoped" &&
        std::none_of(req.dead_paths.begin(), req.dead_paths.end(), [](const std::string & p) { return !p.empty(); })) {
        throw std::invalid_argument("coreml prune: a scoped prune needs the deleted model's path");
    }
}

json prune_json(const std::string & mode, bool generation_build) {
    return json{{"schema", SCHEMA},
                {"generation_build", generation_build},
                {"mode", mode},
                {"deleted", json::array()},
                {"busy", json::array()},
                {"swept",
                 {{"memos", 0}, {"staging", 0}, {"tmp", 0}, {"failed", 0}, {"quarantine", 0}, {"hints", 0}}}};
}

// The request's options resolved for a template `stage`: the engine's own
// resolution when the request carries one.
Resolved resolve(const Facts & facts, const EligibilityRequest & req, const std::string & stage) {
    if (req.family.empty()) throw std::invalid_argument("coreml eligibility: the family is empty");
    if (req.resolve_stage) return req.resolve_stage(stage);
    Options o = req.options;
    if (!req.cache_dir.empty()) o.cache_dir = req.cache_dir;
    return resolve_coreml(o, req.env_prefix, facts.getenv_fn, facts.platform);
}

PlanInput base_input(const Facts & facts) {
    PlanInput in;
    in.coreml_built = true;
    in.generation_built = generation::built();
    // Eligibility asks whether the model would generate: an adjacent prebuilt
    // bundle is the caller's to stage, so it never counts here.
    in.prebuilt_present = false;
    in.platform = facts.platform;
    in.os = facts.os;
    return in;
}

// One template's answer.
struct Verdict {
    std::string id;
    std::string stage;
    bool generate = false;
    bool matched = false;
    std::string state;
    std::string reason;
    std::string units;
};

json verdict_json(const Verdict & v) {
    return json{{"id", v.id},         {"stage", v.stage},   {"generate", v.generate},
                {"state", v.state},   {"reason", v.reason}, {"compute_units", v.units}};
}

json eligibility_doc(const Verdict & top, const std::string & cache_dir, const std::vector<Verdict> & all) {
    json list = json::array();
    for (const Verdict & v : all) list.push_back(verdict_json(v));
    return json{{"schema", SCHEMA},  {"generate", top.generate}, {"state", top.state},
                {"reason", top.reason}, {"template_id", top.generate ? top.id : std::string()},
                {"cache_dir", cache_dir}, {"templates", std::move(list)}};
}

// plan()'s answer for a family with no template here.
std::string no_template_answer(const Facts & facts, const Resolved & r) {
    PlanInput in = base_input(facts);
    in.template_available = false;
    const Plan p = plan(in, r);
    Verdict v;
    v.state = p.route == Route::none ? to_string(p.none_state) : "";
    v.reason = p.reason;
    return dump(eligibility_doc(v, r.cache_dir, {}));
}

#if defined(QVAC_COREML_GENERATE)

using TemplatePtr = std::shared_ptr<const recipe::Template>;

constexpr int64_t DEFAULT_GRACE_S = 30LL * 24 * 3600;  // routine's default

const json & template_json(const recipe::Template & t, json & storage) {
    const recipe::TemplateFile * f = t.file("template.json");
    storage = f ? json::parse(std::string(reinterpret_cast<const char *>(f->data), f->size), nullptr, false)
                : json();
    if (!storage.is_object()) storage = json::object();
    return storage;
}

struct TemplateFacts {
    bool multifunction_ane = false;
    OsVersion min_os;
};

// "15" or "15.7" (a third component is ignored); false otherwise.
bool parse_os(const std::string & s, OsVersion & out) {
    OsVersion v;
    size_t i = 0;
    auto number = [&](int & dst) {
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        int n = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            if (n > 100000) return false;
            n = n * 10 + (s[i++] - '0');
        }
        dst = n;
        return true;
    };
    if (!number(v.major)) return false;
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (!number(v.minor)) return false;
    }
    out = v;
    return true;
}

bool os_less(const OsVersion & a, const OsVersion & b) {
    return a.major != b.major ? a.major < b.major : a.minor < b.minor;
}

TemplateFacts template_facts(const recipe::Template & t) {
    json storage;
    const json & j = template_json(t, storage);
    TemplateFacts f;
    if (auto m = j.find("multifunction_ane"); m != j.end() && m->is_boolean()) f.multifunction_ane = m->get<bool>();
    // The floors plan() applies: macOS 15, and 15.7 for multifunction ANE
    // templates.
    f.min_os.major = 15;
    f.min_os.minor = f.multifunction_ane ? 7 : 0;
    if (auto mo = j.find("min_os"); mo != j.end() && mo->is_object()) {
        if (auto mac = mo->find("macos"); mac != mo->end() && mac->is_string()) {
            OsVersion declared;
            if (parse_os(mac->get<std::string>(), declared) && os_less(f.min_os, declared)) f.min_os = declared;
        }
    }
    return f;
}

bool default_cache_fs(const std::string & dir, std::string & why) {
    // The root generation would create, or its nearest existing ancestor,
    // which must be a directory: only a missing component is climbed over.
    std::string p = cache::Layout(dir).root;
    struct stat st {};
    while (::stat(p.c_str(), &st) != 0) {
        const int e = errno;
        if (e != ENOENT || p == "." || p == "/") {
            why = "stat " + p + " failed (errno " + std::to_string(e) + ")";
            return false;
        }
        const size_t slash = p.find_last_of('/');
        p = slash == std::string::npos ? "." : slash == 0 ? "/" : p.substr(0, slash);
    }
    if (!S_ISDIR(st.st_mode)) {
        why = p + " is not a directory";
        return false;
    }
    cache::FsFacts f;
    if (!cache::default_fs_probe(p, f)) {
        why = "statfs " + p + " failed (errno " + std::to_string(errno) + ")";
        return false;
    }
    if (cache::fs_supported(f)) return true;
    why = "cache volume is " + f.fstype + (f.local ? "" : " (not local)") +
          ": generation needs a local apfs or hfs volume";
    return false;
}

cache::Catalog catalog_of(const Library & lib) {
    cache::Catalog c;
    for (const TemplatePtr & t : lib.templates) c.templates.emplace_back(t->id(), t->sha256_hex());
    c.retired_ids = lib.retired_ids;
    return c;
}

json templates_json(const Library & lib, const Facts & facts) {
    json list = json::array();
    for (const TemplatePtr & t : lib.templates) {
        const TemplateFacts tf = template_facts(*t);
        list.push_back({{"id", t->id()},
                        {"family", t->info().family},
                        {"stage", t->info().stage},
                        {"min_os", std::to_string(tf.min_os.major) + "." + std::to_string(tf.min_os.minor)},
                        {"os_supported", facts.platform == Platform::macos &&
                                             os_at_least(facts.os, tf.min_os.major, tf.min_os.minor)}});
    }
    return list;
}

#endif  // QVAC_COREML_GENERATE

}  // namespace

std::string env_prefix_of(const std::string & family) {
    std::string out;
    for (const char ch : family) {
        const unsigned char c = static_cast<unsigned char>(ch);
        out.push_back(std::isalnum(c) ? static_cast<char>(std::toupper(c)) : '_');
    }
    return out;
}

Facts device_facts() {
    Facts f;
    f.platform = detail::device_platform();
    f.os = detail::device_os_version();
    f.os_build = detail::device_os_build();
    return f;
}

std::string capabilities_json() { return capabilities_json(embedded_library(), device_facts()); }

std::string eligibility_json(const EligibilityRequest & req) {
    return eligibility_json(embedded_library(), device_facts(), req);
}

std::string prune_cache_json(const PruneRequest & req) { return prune_cache_json(embedded_library(), req); }

#if defined(QVAC_COREML_GENERATE)

Library embedded_library() {
    Library lib;
    for (const std::string & id : templates::embedded_ids()) {
        if (TemplatePtr t = templates::embedded(id)) lib.templates.push_back(std::move(t));
    }
    size_t n = 0;
    const char * const * retired = templates::retired_ids(n);
    for (size_t i = 0; i < n; ++i) lib.retired_ids.emplace_back(retired[i]);
    return lib;
}

std::string capabilities_json(const Library & lib, const Facts & facts) {
    return dump(json{{"schema", SCHEMA},
                     {"coreml_build", true},
                     {"generation_build", true},
                     {"os", os_json(facts)},
                     {"templates", templates_json(lib, facts)},
                     {"retired_template_ids", lib.retired_ids}});
}

std::string eligibility_json(const Library & lib, const Facts & facts, const EligibilityRequest & req) {
    std::vector<TemplatePtr> family;
    for (const TemplatePtr & t : lib.templates) {
        if (t->info().family == req.family) family.push_back(t);
    }
    const Resolved r = resolve(facts, req, family.empty() ? std::string() : family.front()->info().stage);
    if (family.empty()) return no_template_answer(facts, r);

    // The candidates, matched against the GGUF as engine construction does
    // (only with Core ML enabled; plan() answers `disabled` first otherwise).
    // Without a GGUF a stage's only template counts as matched.
    const bool with_gguf = !req.gguf_path.empty();
    std::vector<generation::Candidate> cands;
    if (with_gguf && r.enabled()) {
        cands = generation::internal::probe_templates(family, req.gguf_path);
    } else {
        std::map<std::string, int> per_stage;
        for (const TemplatePtr & t : family) ++per_stage[t->info().stage];
        for (const TemplatePtr & t : family) {
            generation::Candidate c = generation::internal::describe(*t);
            c.matched = !with_gguf && per_stage[t->info().stage] == 1;
            cands.push_back(std::move(c));
        }
    }

    std::vector<Verdict> verdicts;
    for (size_t i = 0; i < family.size(); ++i) {
        const recipe::Template & t = *family[i];
        const generation::Candidate & c = cands[i];
        const Resolved rs = req.resolve_stage ? req.resolve_stage(t.info().stage) : r;
        PlanInput in = base_input(facts);
        in.template_available = c.available;
        in.template_matched = c.available && c.matched;
        in.validated_units = c.memory.validated_units;
        in.multifunction_ane = template_facts(t).multifunction_ane;
        in.units = rs.units_or(c.default_units ? *c.default_units : ComputeUnits::all);
        // The template's device preference holds for use = automatic; use =
        // require generates anyway.
        in.device_excluded = !rs.strict() && req.prefers_ggml && !c.prefer_ggml_on.empty() &&
                             req.prefers_ggml(c.prefer_ggml_on);
        const Plan p = plan(in, rs);

        Verdict v;
        v.id = t.id();
        v.stage = t.info().stage;
        v.matched = in.template_matched;
        v.units = to_string(in.units);
        if (p.route == Route::generate) {
            std::string why;
            const bool fs_ok = facts.cache_fs ? facts.cache_fs(rs.cache_dir, why) : default_cache_fs(rs.cache_dir, why);
            v.generate = fs_ok;
            if (!fs_ok) {
                v.state = to_string(SlotState::unsupported);
                v.reason = "cache_fs: " + why;
            }
        } else {
            v.state = to_string(p.none_state);
            v.reason = p.reason;
            if (p.none_state == SlotState::no_template) {
                if (!with_gguf) {
                    v.reason = "gguf_required";
                } else if (!c.reason.empty()) {
                    v.reason += ": " + c.reason;
                }
            }
        }
        verdicts.push_back(std::move(v));
    }

    const Verdict * top = nullptr;
    for (const Verdict & v : verdicts) {
        if (v.generate) {
            top = &v;
            break;
        }
    }
    for (size_t i = 0; top == nullptr && i < verdicts.size(); ++i) {
        if (verdicts[i].matched) top = &verdicts[i];
    }
    if (top == nullptr) top = &verdicts.front();
    return dump(eligibility_doc(*top, r.cache_dir, verdicts));
}

std::string prune_cache_json(const Library & lib, const PruneRequest & req) {
    check_prune_request(req);
    cache::PrunePolicy policy;
    if (req.mode == "routine") {
        policy = cache::PrunePolicy::routine(req.grace_s ? *req.grace_s : DEFAULT_GRACE_S);
    } else if (req.mode == "scoped") {
        // Memos record absolute paths: a relative one names a file in the
        // working directory.
        std::vector<std::string> dead = req.dead_paths;
        for (std::string & p : dead) {
            std::error_code ec;
            if (!p.empty() && p[0] != '/') {
                const std::filesystem::path cwd = std::filesystem::current_path(ec);
                if (!ec) p = (cwd / p).string();
            }
        }
        policy = cache::PrunePolicy::scoped(std::move(dead));
    } else {
        policy = cache::PrunePolicy::all();
    }
    policy.tmp_dir = req.tmp_dir;
    policy.now_s = req.now_s;
    const cache::PruneReport rep = cache::prune(req.cache_dir, policy, catalog_of(lib));
    json j = prune_json(req.mode, true);
    j["deleted"] = rep.deleted_artifacts;
    j["busy"] = rep.busy_artifacts;
    j["swept"] = {{"memos", rep.deleted_memos.size()},
                  {"staging", rep.staging},
                  {"tmp", rep.tmp},
                  {"failed", rep.failed},
                  {"quarantine", rep.quarantine},
                  {"hints", rep.hints}};
    return dump(j);
}

#else  // !QVAC_COREML_GENERATE: the runtime half only, no template and no cache

Library embedded_library() { return {}; }

std::string capabilities_json(const Library &, const Facts & facts) {
    return dump(json{{"schema", SCHEMA},
                     {"coreml_build", true},
                     {"generation_build", false},
                     {"os", os_json(facts)},
                     {"templates", json::array()},
                     {"retired_template_ids", json::array()}});
}

std::string eligibility_json(const Library &, const Facts & facts, const EligibilityRequest & req) {
    return no_template_answer(facts, resolve(facts, req, std::string()));
}

std::string prune_cache_json(const Library &, const PruneRequest & req) {
    check_prune_request(req);
    return dump(prune_json(req.mode, false));
}

#endif

}  // namespace host
}  // namespace QVAC_COREML_NS
