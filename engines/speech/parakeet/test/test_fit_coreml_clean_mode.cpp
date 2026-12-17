// fit_params and the loaders share one test of whether a Core ML sidecar
// serves Clean Mode: the bundle names the function and this OS loads named
// functions. On an OS that does not (before macOS 15 and iOS 18) the
// projection must charge no dual-mode sidecar in Clean Mode and must report
// a required Core ML sidecar as invalid, as the loader refuses it.
//
// The same test decides whether an encoder-less GGUF (strip-encoder-gguf.py)
// can be projected: its dual-mode encoder sidecar owns the encoder in both
// modes, so the projection holds no ggml encoder graph and charges the
// sidecar from the encoder geometry: below the full GGUF's charge, which
// also counts that file's stacked copy of the attention projections, and
// within a fifth of it. A sidecar that cannot own the encoder leaves the
// GGUF unreadable, as it fails to load.
//
//   test-fit-coreml-clean-mode CLEANMODE.gguf ENCODERLESS-CLEANMODE.gguf
//
// Built from sources: it hides named functions through a test-only switch.

#include "parakeet/fit.h"

#include "coreml/parakeet-encoder.h"
#include "parakeet_coreml_path.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

#include <unistd.h>

namespace {

namespace fs = std::filesystem;
using parakeet::CoremlOptions;

constexpr uint64_t kEncoderWeights = 64ull << 20;
constexpr uint64_t kDecoderWeights = 16ull << 20;
constexpr float kAudioSeconds = 60.0f;
constexpr const char * kDualModeMetadata =
    R"([{"inputSchema":[{"name":"mel"},{"name":"pad_mask"},{"name":"key_bias"}],)"
    R"("functions":[{"name":"main"},{"name":"clean"}]}])";
constexpr const char * kVerbatimOnlyMetadata =
    R"([{"inputSchema":[{"name":"mel"},{"name":"pad_mask"},{"name":"key_bias"}]}])";
constexpr const char * kInvalidArguments = "invalid-arguments";
constexpr const char * kModelUnreadable = "model-unreadable";
constexpr uint64_t kGeometryFloorSlackDivisor = 5;
constexpr const char * kNoEncoderRoute = "none";
constexpr const char * kPrebuiltEncoderRoute = "prebuilt";

bool g_passed = true;

void check(bool condition, const char * label) {
    std::printf("[%s] %s\n", condition ? "ok  " : "FAIL", label);
    g_passed = g_passed && condition;
}

struct HiddenNamedFunctions {
    HiddenNamedFunctions() { parakeet_coreml_hide_named_functions_for_testing(true); }
    ~HiddenNamedFunctions() { parakeet_coreml_hide_named_functions_for_testing(false); }
};

void write_dual_mode_bundle(const fs::path & bundle, uint64_t weight_bytes) {
    fs::create_directories(bundle / "weights");
    std::ofstream(bundle / "weights" / "weight.bin").close();
    fs::resize_file(bundle / "weights" / "weight.bin", weight_bytes);
    std::ofstream(bundle / "metadata.json") << kDualModeMetadata;
}

fs::path staged_model(const std::string & gguf, const char * label) {
    const fs::path dir =
        fs::temp_directory_path() / ("parakeet-fit-clean-mode-" + std::string(label) + "-" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    const fs::path staged = dir / "transcribepsy2.gguf";
    fs::create_symlink(fs::canonical(gguf), staged);
    write_dual_mode_bundle(parakeet::coreml_encoder_sidecar_path(staged.string()), kEncoderWeights);
    write_dual_mode_bundle(parakeet::coreml_decoder_sidecar_path(staged.string()), kDecoderWeights);
    return staged;
}

parakeet::FitResult fit_in_mode(const fs::path & staged, bool clean_mode,
                                CoremlOptions::Use use = CoremlOptions::Use::automatic) {
    parakeet::FitOptions options;
    options.model_gguf_path = staged.string();
    options.audio_seconds = kAudioSeconds;
    options.clean_mode = clean_mode;
    options.coreml.use = use;
    return parakeet::fit_params(options);
}

void check_named_functions_available(const fs::path & staged) {
    const parakeet::FitResult clean = fit_in_mode(staged, true);
    check(clean.coreml.encoder_route == kPrebuiltEncoderRoute && clean.coreml.bytes > 0,
          "where named functions load, Clean Mode charges the dual-mode sidecars");
    check(fit_in_mode(staged, true, CoremlOptions::Use::require).reason != kInvalidArguments,
          "where named functions load, a required dual-mode sidecar is accepted");
}

void check_named_functions_unavailable(const fs::path & staged) {
    const parakeet::FitResult verbatim = fit_in_mode(staged, false);
    const HiddenNamedFunctions hidden;
    const parakeet::FitResult clean = fit_in_mode(staged, true);
    std::printf("       without named functions: clean=%llu route=%s\n",
                (unsigned long long) clean.coreml.bytes, clean.coreml.encoder_route.c_str());
    check(clean.status != parakeet::FitStatus::Error && clean.coreml.bytes == 0 &&
              clean.coreml.encoder_route == kNoEncoderRoute,
          "without named functions, Clean Mode charges neither dual-mode sidecar");
    check(fit_in_mode(staged, true, CoremlOptions::Use::require).reason == kInvalidArguments,
          "without named functions, a required dual-mode sidecar is invalid");
    check(fit_in_mode(staged, false).coreml.bytes == verbatim.coreml.bytes,
          "without named functions, the verbatim charge is unchanged");
}

bool projects_as_owned(const parakeet::FitResult & fit) {
    return fit.status != parakeet::FitStatus::Error && fit.coreml.required && !fit.ggml_only_fits &&
           fit.coreml.encoder_route == kPrebuiltEncoderRoute && fit.device.encoder_compute_bytes == 0;
}

bool charged_close_to(const parakeet::FitResult & encoderless, const parakeet::FitResult & full) {
    return encoderless.coreml.bytes <= full.coreml.bytes &&
           encoderless.coreml.bytes >= full.coreml.bytes - full.coreml.bytes / kGeometryFloorSlackDivisor;
}

void check_encoderless_projection(const fs::path & encoderless, const fs::path & full) {
    for (const bool clean_mode : {false, true}) {
        const parakeet::FitResult owned = fit_in_mode(encoderless, clean_mode);
        const parakeet::FitResult reference = fit_in_mode(full, clean_mode);
        std::printf("       encoder-less %s: %s coreml=%llu (full GGUF %llu) ggml=%llu (full GGUF %llu)\n",
                    clean_mode ? "Clean Mode" : "verbatim", owned.reason.c_str(),
                    (unsigned long long) owned.coreml.bytes, (unsigned long long) reference.coreml.bytes,
                    (unsigned long long) owned.ggml_required_bytes,
                    (unsigned long long) reference.ggml_required_bytes);
        check(projects_as_owned(owned), clean_mode
                  ? "an encoder-less GGUF is projected in Clean Mode with Core ML required and no ggml encoder"
                  : "an encoder-less GGUF is projected verbatim with Core ML required and no ggml encoder");
        check(charged_close_to(owned, reference),
              "its sidecars are charged from the encoder geometry, within a fifth below the full GGUF's charge");
        check(owned.ggml_required_bytes < reference.ggml_required_bytes && !reference.coreml.required,
              "it needs less ggml memory than the full GGUF, whose Core ML route stays optional");
    }
}

void check_encoderless_rejections(const fs::path & encoderless) {
    check(fit_in_mode(encoderless, true, CoremlOptions::Use::off).reason == kModelUnreadable,
          "with use = off an encoder-less GGUF is model-unreadable");
    {
        const HiddenNamedFunctions hidden;
        check(fit_in_mode(encoderless, true).reason == kModelUnreadable,
              "without named functions an encoder-less GGUF is model-unreadable in Clean Mode");
    }
    std::ofstream(fs::path(parakeet::coreml_encoder_sidecar_path(encoderless.string())) / "metadata.json")
        << kVerbatimOnlyMetadata;
    check(fit_in_mode(encoderless, true).reason == kModelUnreadable,
          "with a verbatim-only encoder sidecar an encoder-less GGUF is model-unreadable in Clean Mode");
    check(fit_in_mode(encoderless, false).status != parakeet::FitStatus::Error,
          "and still projected verbatim");
}

void remove_staged(const fs::path & staged) {
    std::error_code ec;
    fs::remove_all(staged.parent_path(), ec);
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s CLEANMODE.gguf ENCODERLESS-CLEANMODE.gguf\n", argv[0]);
        return 1;
    }
    const fs::path staged = staged_model(argv[1], "full");
    const fs::path encoderless = staged_model(argv[2], "encoderless");
    check_named_functions_available(staged);
    check_named_functions_unavailable(staged);
    check_encoderless_projection(encoderless, staged);
    check_encoderless_rejections(encoderless);
    remove_staged(staged);
    remove_staged(encoderless);
    std::printf("[fit-coreml-clean-mode] %s\n", g_passed ? "PASS" : "FAIL");
    return g_passed ? 0 : 1;
}
