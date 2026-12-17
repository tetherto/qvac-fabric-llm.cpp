#pragma once

#include "llama.h"

#include <string_view>

inline bool mtmd_is_cohere_transcribe(const llama_model * model) {
    constexpr std::string_view architecture = "cohere_asr_v2";
    char name[architecture.size() + 1];
    return model && llama_model_meta_val_str(model, "general.architecture", name, sizeof(name)) == architecture.size() &&
           architecture == name;
}
