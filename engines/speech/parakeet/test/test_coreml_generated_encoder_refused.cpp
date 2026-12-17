// A generated encoder bundle that Core ML refuses is quarantined and
// generated again. The encoder is generated from the GGUF alone into an
// empty cache and loads (route generated, ready). Then that bundle's
// coremldata.bin is overwritten with garbage of the same size (it still
// passes the inventory check; a garbage model.mil crashes Core ML itself, so
// it is not used): the next Engine's load is refused, the bundle moves to
// the cache's quarantine, and the encoder is generated again and ready on
// the generated route.
//
// Usage: test-coreml-generated-encoder-refused <model.gguf> <empty cache dir> <template id>
// The GGUF's directory must hold no encoder bundle. Never skips: every check
// needs Core ML generation (macOS 15, the generator built in).

#include "parakeet/engine.h"

#include "nlohmann/json.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

namespace fs = std::filesystem;

namespace {

constexpr int kGpuLayers = 1;
bool g_passed = true;

void check(bool condition, const std::string & label) {
    std::printf("[%s] %s\n", condition ? "ok  " : "FAIL", label.c_str());
    g_passed = g_passed && condition;
}

// The encoder stage of an Engine built on `cache`, once its construction
// group finished.
nlohmann::json encoder_stage(const std::string & gguf, const std::string & cache) {
    parakeet::EngineOptions opts;
    opts.model_gguf_path = gguf;
    opts.n_gpu_layers = kGpuLayers;
    opts.coreml.cache_dir = cache;
    opts.coreml.wait = parakeet::CoremlOptions::Wait::construct;
    parakeet::Engine engine(opts);
    engine.coreml_wait();
    const std::string status = engine.coreml_status_json();
    std::printf("status: %s\n", status.c_str());
    const nlohmann::json j = nlohmann::json::parse(status, nullptr, false);
    if (j.is_discarded() || !j.contains("stages")) return nullptr;
    for (const auto & s : j["stages"]) {
        if (s.value("stage", std::string()) == "encoder") return s;
    }
    return nullptr;
}

std::string field(const nlohmann::json & stage, const char * key) {
    return stage.is_object() && stage.contains(key) && stage[key].is_string() ? stage[key].get<std::string>()
                                                                               : std::string();
}

bool generated_and_ready(const nlohmann::json & stage, const std::string & tmpl) {
    return field(stage, "route") == "generated" && field(stage, "state") == "ready" &&
           field(stage, "path").find("/" + tmpl + ".") != std::string::npos;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <empty cache dir> <template id>\n", argv[0]);
        return 2;
    }
    const std::string gguf = argv[1];
    const fs::path cache = argv[2];
    const std::string tmpl = argv[3];
    std::error_code ec;
    fs::remove_all(cache, ec);

    check(generated_and_ready(encoder_stage(gguf, cache.string()), tmpl),
          "the encoder is generated from the template into the empty cache and loads");

    fs::path data;
    for (const auto & e : fs::recursive_directory_iterator(cache / "qvac-coreml-v1" / "artifacts", ec)) {
        if (e.path().filename() == "coremldata.bin" && e.path().parent_path().filename() == "model.mlmodelc" &&
            e.path().string().find(tmpl + ".") != std::string::npos) {
            data = e.path();
        }
    }
    check(!data.empty(), "the generated bundle is in the cache");
    if (!data.empty()) {
        const uintmax_t size = fs::file_size(data, ec);
        {
            std::ofstream out(data, std::ios::binary | std::ios::trunc);
            const std::string garbage(static_cast<size_t>(size), '#');
            out.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
        }
        check(fs::file_size(data, ec) == size, "coremldata.bin corrupted at the same size");

        const nlohmann::json repaired = encoder_stage(gguf, cache.string());
        int quarantined = 0;
        for (const auto & e : fs::directory_iterator(cache / "qvac-coreml-v1" / "quarantine", ec)) {
            (void) e;
            ++quarantined;
        }
        check(quarantined == 1, "the refused bundle is quarantined (one entry)");
        check(generated_and_ready(repaired, tmpl), "the encoder is generated again and ready (route " +
                                                       field(repaired, "route") + ", state " +
                                                       field(repaired, "state") + ")");
    }

    fs::remove_all(cache, ec);
    std::printf("%s\n", g_passed ? "PASS" : "FAIL");
    return g_passed ? 0 : 1;
}
