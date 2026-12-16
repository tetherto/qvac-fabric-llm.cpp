#pragma once

#include <memory>
#include <string>
#include <vector>

struct mtmd_model;
struct mtmd_qwen3tts_speaker;
struct mtmd_image_f32;

mtmd_qwen3tts_speaker * mtmd_qwen3tts_speaker_load(const char * path, const std::string & mmproj_path,
                                                  int n_embd, std::string & error);
void mtmd_qwen3tts_speaker_free(mtmd_qwen3tts_speaker * speaker);
bool mtmd_qwen3tts_speaker_encode(mtmd_qwen3tts_speaker & speaker, const mtmd_image_f32 & mel,
                                  std::vector<float> & out, std::string & error);

struct mtmd_qwen3tts_decoder;
std::shared_ptr<mtmd_qwen3tts_decoder> mtmd_qwen3tts_decoder_load(const char * path, const std::string & mmproj_path,
                                                                    std::string & error);
bool mtmd_qwen3tts_decoder_predict(mtmd_qwen3tts_decoder & decoder, const std::vector<float> & features,
                                    std::vector<float> & history, std::vector<float> & pcm, std::string & error);

struct mtmd_qwen3tts_coreml;
struct mtmd_subctx_encode_params;

mtmd_qwen3tts_coreml * mtmd_qwen3tts_coreml_load(const char * path, const std::string & mmproj_path,
                                              const mtmd_model & model, std::string & error);
void mtmd_qwen3tts_coreml_free(mtmd_qwen3tts_coreml * predictor);
bool mtmd_qwen3tts_coreml_predict(mtmd_qwen3tts_coreml & predictor, mtmd_subctx_encode_params & params, std::string & error);
