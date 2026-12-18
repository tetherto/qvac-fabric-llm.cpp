#pragma once
#include "moss/sfx_model.h"
#include "tts-cpp/moss/sound_effect.h"

namespace tts_cpp::moss::detail {

struct ResolvedRequest {
    std::string conditioning;
    std::string negative_prompt;
    int tenths = 0;
    int steps = 0;
    float guidance = 0.0f;
    float shift = 0.0f;
    uint32_t seed = 0;
};

ResolvedRequest resolve_sfx_request(const SfxConfig & config, const SoundEffectRequest & request);
inline constexpr int SFX_DECODE_WINDOW_FRAMES = 256;
inline constexpr int SFX_MAX_STEPS = 1000;
// Guidance 1 runs one DiT pass per step on the prompt alone; any other value
// also runs the negative prompt.
inline constexpr float SFX_UNGUIDED = 1.0f;

// The projection SoundEffectEngine assesses a memory budget against: the
// worst-case request's ggml requirement with options.fit_margin_bytes, and the
// device's free memory, read as fit_params reads them.
struct SfxBudgetBaseline {
    uint64_t ggml_bytes = 0;
    uint64_t free_bytes = 0;
};
SfxBudgetBaseline sfx_ggml_budget_baseline(const SoundEffectOptions & options);
}
