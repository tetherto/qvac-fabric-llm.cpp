#pragma once

#include "llama.h"
#include "mtmd-helper.h"

#include <string_view>

inline bool mtmd_is_cohere_transcribe(const llama_model * model) {
    constexpr std::string_view architecture = "cohere_asr_v2";
    char name[architecture.size() + 1];
    return model && llama_model_meta_val_str(model, "general.architecture", name, sizeof(name)) == architecture.size() &&
           architecture == name;
}

inline bool mtmd_cohere_names_device(const mtmd_cohere_file_params & request) {
    return request.use_gpu && request.device && *request.device;
}

inline bool mtmd_cohere_left_named_device(const mtmd_cohere_file_params & request, ggml_backend_dev_t requested,
                                          ggml_backend_dev_t loaded) {
    return mtmd_cohere_names_device(request) && requested != loaded;
}
