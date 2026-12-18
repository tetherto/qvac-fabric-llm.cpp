#pragma once

#include "conversation/adapters.h"
#include "tts-cpp/audio8/engine.h"
#include "tts-cpp/chatterbox/engine.h"
#include "tts-cpp/cosyvoice/engine.h"

#include <stdexcept>

namespace qvac::conversation::detail {

inline void require_clone_pace(const SynthesizerConfig & config) {
    if (!config.pace.empty()) throw std::invalid_argument("This cloning engine does not support static pace control");
}

inline tts_cpp::chatterbox::EngineOptions chatterbox_options(const SynthesizerConfig & config) {
    require_clone_pace(config);
    if (config.chatterbox_s3gen_path.empty()) throw std::invalid_argument("Chatterbox requires an S3Gen model path");
    tts_cpp::chatterbox::EngineOptions options;
    options.t3_gguf_path = config.model_path;
    options.s3gen_gguf_path = config.chatterbox_s3gen_path;
    options.reference_audio = config.reference_audio_path;
    options.language = config.language;
    options.n_threads = config.threads;
    options.n_gpu_layers = config.gpu_layers;
    options.backend = config.backend;
    options.backends_dir = config.backends_dir;
    options.seed = config.seed;
    options.n_predict = config.max_frames;
    options.cfm_steps = config.steps;
    options.output_sample_rate = config.sample_rate;
    options.stream_chunk_tokens = config.stream_chunk_size;
    return options;
}

inline tts_cpp::cosyvoice::EngineOptions cosyvoice_options(const SynthesizerConfig & config) {
    require_clone_pace(config);
    if (config.cosyvoice_model_dir.empty()) throw std::invalid_argument("CosyVoice requires its component model directory");
    if (config.steps != 0) throw std::invalid_argument("CosyVoice uses a fixed estimator step count");
    tts_cpp::cosyvoice::EngineOptions options;
    options.model_dir = config.cosyvoice_model_dir;
    options.llm_gguf_path = config.model_path;
    options.reference_audio = config.reference_audio_path;
    options.prompt_text = config.reference_text;
    options.language = config.language;
    options.n_threads = config.threads;
    options.n_gpu_layers = config.gpu_layers;
    options.backend = config.backend;
    options.backends_dir = config.backends_dir;
    options.seed = config.seed;
    options.stream_chunk_tokens = config.stream_chunk_size;
    return options;
}

inline tts_cpp::audio8::EngineOptions audio8_options(const SynthesizerConfig & config) {
    require_clone_pace(config);
    if (config.audio8_codec_decoder_path.empty()) throw std::invalid_argument("Audio8 requires a codec decoder model path");
    if (!config.reference_audio_path.empty() && (config.audio8_codec_encoder_path.empty() || config.reference_text.empty())) {
        throw std::invalid_argument("Audio8 voice cloning requires a codec encoder and the reference audio transcript");
    }
    if (!config.reference_text.empty() && config.reference_audio_path.empty()) {
        throw std::invalid_argument("Audio8 reference transcript requires reference audio");
    }
    if (config.steps != 0) throw std::invalid_argument("Audio8 does not use estimator steps");
    tts_cpp::audio8::EngineOptions options;
    options.lm_gguf_path = config.model_path;
    options.codec_decoder_gguf_path = config.audio8_codec_decoder_path;
    options.codec_encoder_gguf_path = config.audio8_codec_encoder_path;
    options.n_threads = config.threads;
    options.n_gpu_layers = config.gpu_layers;
    options.backend = config.backend;
    options.backends_dir = config.backends_dir;
    options.seed = config.seed;
    options.max_frames = config.max_frames;
    options.output_sample_rate = config.sample_rate;
    return options;
}
} // namespace qvac::conversation::detail
