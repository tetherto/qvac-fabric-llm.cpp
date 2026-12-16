#pragma once

// internal mtmd-helper entry points that test-mtmd-impl calls directly
// kept free of LOG_* macros so it can be included next to mtmd-internal.h
// NOT part of the public mtmd-helper.h API

#include "mtmd-helper.h"

#include <functional>
#include <string>

// mtmd_helper_bitmap_init_from_buf() with the model's audio sample rate passed in (< 0: no audio encoder), so that test-mtmd-impl can run the decoders without loading a model
mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_from_buf_impl(const mtmd_context * ctx, int audio_sample_rate,
                                                                 const unsigned char * buf, size_t len, bool placeholder,
                                                                 mtmd_helper_init_opt opt);

inline constexpr size_t MTMD_QWEN3TTS_N_CODEBOOKS = 16;
MTMD_API size_t mtmd_qwen3tts_reference_frames(const mtmd_context * ctx, const mtmd_bitmap * reference);
// Copy the speaker row, reference rows and codes into request-local buffers.
MTMD_API bool mtmd_qwen3tts_encode_reference(mtmd_context * ctx, const mtmd_input_chunk * chunk,
                                             std::vector<float> & embeddings, std::vector<int32_t> & codes,
                                             const std::function<bool()> & should_abort = {});

// Internal streaming interface. The worker receives owned features, never the GGML scheduler or gen state.
using mtmd_qwen3tts_dac_fn = std::function<bool(const std::vector<float> &, std::vector<float> &,
                                                std::vector<float> &, std::string &)>;
MTMD_API mtmd_qwen3tts_dac_fn mtmd_qwen3tts_get_decoder(mtmd_context * ctx);
MTMD_API bool mtmd_qwen3tts_decode_features(mtmd_context * ctx, mtmd_gen_state * state,
                                           std::vector<int32_t> & codes, std::vector<float> & features);
MTMD_API void mtmd_qwen3tts_set_decoder_used(mtmd_context * ctx, bool active);
