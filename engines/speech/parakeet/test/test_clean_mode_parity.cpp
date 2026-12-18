// TranscribePsy2 Clean Mode end to end: a GGUF converted with
// `--clean-mode embed` and loaded with EngineOptions::clean_mode transcribes
// exactly like the GGUF converted with `--clean-mode fold`, and transcribes
// verbatim like the GGUF converted without the adapter when the mode is off.
// The memory-fit projection charges the adapter only when the mode is on.
//
// Usage: test-clean-mode-parity <embed.gguf> <fold.gguf> <verbatim.gguf> <wav>
// Use f16 conversions: a quantized fold rounds different weights.

#include "parakeet/engine.h"
#include "parakeet/fit.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>

namespace {

constexpr int kArgumentCount = 5;
constexpr int kUsageError = 2;

int g_failures = 0;

void expect(bool condition, const char * what) {
    std::printf("[%s] %s\n", condition ? "ok  " : "FAIL", what);
    if (!condition) ++g_failures;
}

std::string transcribe(const std::string & gguf, const std::string & wav, bool clean_mode) {
    parakeet::EngineOptions options;
    options.model_gguf_path = gguf;
    options.clean_mode = clean_mode;
    parakeet::Engine engine(options);
    return engine.transcribe(wav).text;
}

uint64_t projected_weight_bytes(const std::string & gguf, bool clean_mode) {
    parakeet::FitOptions options;
    options.model_gguf_path = gguf;
    options.clean_mode = clean_mode;
    return parakeet::fit_params(options).device.weights_bytes;
}

bool clean_mode_is_refused(const std::string & gguf, const std::string & wav) {
    try {
        transcribe(gguf, wav, true);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != kArgumentCount) {
        std::fprintf(stderr, "usage: %s <embed.gguf> <fold.gguf> <verbatim.gguf> <wav>\n", argv[0]);
        return kUsageError;
    }
    const std::string embed = argv[1];
    const std::string fold = argv[2];
    const std::string verbatim = argv[3];
    const std::string wav = argv[4];

    const std::string folded_text = transcribe(fold, wav, false);
    const std::string verbatim_text = transcribe(verbatim, wav, false);
    expect(!folded_text.empty() && !verbatim_text.empty(), "both references transcribe the clip");
    expect(transcribe(embed, wav, true) == folded_text,
           "the embedded adapter with Clean Mode on matches the folded weights");
    expect(transcribe(embed, wav, false) == verbatim_text,
           "the embedded adapter with Clean Mode off matches the verbatim weights");
    expect(clean_mode_is_refused(verbatim, wav), "a GGUF without the adapter refuses Clean Mode");
    expect(projected_weight_bytes(embed, false) == projected_weight_bytes(verbatim, false),
           "the fit projection charges nothing for an adapter that is not applied");
    expect(projected_weight_bytes(embed, true) > projected_weight_bytes(embed, false),
           "the fit projection charges the adapter in Clean Mode");
    return g_failures == 0 ? 0 : 1;
}
