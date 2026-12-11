#pragma once

#include <string>

struct mtmd_model;
struct mtmd_qwen3tts_coreml;
struct mtmd_subctx_encode_params;

mtmd_qwen3tts_coreml * mtmd_qwen3tts_coreml_load(const char * path, const std::string & mmproj_path,
                                              const mtmd_model & model, std::string & error);
void mtmd_qwen3tts_coreml_free(mtmd_qwen3tts_coreml * predictor);
bool mtmd_qwen3tts_coreml_predict(mtmd_qwen3tts_coreml & predictor, mtmd_subctx_encode_params & params, std::string & error);
