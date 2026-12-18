#pragma once

#include "conversation/pipeline.h"
#include "conversation/tools.h"

#include <cstdint>
#include <memory>
#include <string>

namespace qvac::conversation {

constexpr float default_minimum_utterance_rms = 0.001f;
constexpr int default_reasoning_tokens = 64;
constexpr int maximum_reasoning_tokens = 512;
constexpr int reasoning_context_reserve = 16;

struct RecognizerConfig {
    std::string engine = "parakeet";
    std::string model_path;
    std::string language = "auto";
    std::string backend = "auto";
    std::string backends_dir;
    std::string vad_model_path;
    int threads = 4;
    int gpu_layers = 0;
    int max_tokens = 256;
    // Reject quiet utterances before ASR; zero explicitly disables the guard.
    float minimum_rms = default_minimum_utterance_rms;
    int streaming_chunk_ms = 0;
    int streaming_lookahead_ms = 500;
    int streaming_language_gate_ms = 3000;
};

struct LanguageModelConfig {
    std::string model_path;
    // Optional user-facing name; inference does not depend on it.
    std::string display_name;
    std::string backends_dir;
    // Empty uses the GGUF's Jinja template, with ChatML as the fallback for missing metadata.
    std::string chat_template;
    int threads = 4;
    int gpu_layers = 0;
    int context_tokens = defaults::context_tokens;
    int batch_tokens = 256;
    int max_tokens = defaults::max_tokens;
    float temperature = 0.3f;
    float top_p = 0.9f;
    int top_k = 40;
    float repeat_penalty = defaults::repeat_penalty;
    int repeat_last_n = defaults::repeat_last_n;
    uint32_t seed = 42;
    // Private reasoning is separate from the final-answer token budget.
    bool reasoning = false;
    int reasoning_tokens = default_reasoning_tokens;
    std::vector<ConversationTool> tools;
    int tool_max_tokens = 3072;
};

struct SynthesizerConfig {
    std::string engine = "supertonic";
    std::string model_path;
    std::string language = "en";
    std::string voice;
    std::string voice_json_path;
    std::string backend = "auto";
    std::string backends_dir;
    std::string pace;
    std::string description = defaults::parler_description;
    // Pocket requires separate FlowLM, Mimi, frontend, and prepared voice files.
    std::string pocket_mimi_path;
    std::string pocket_frontend_path;
    std::string reference_audio_path;
    std::string reference_text;
    std::string chatterbox_s3gen_path;
    std::string cosyvoice_model_dir;
    std::string audio8_codec_decoder_path;
    std::string audio8_codec_encoder_path;
    int threads = 4;
    int gpu_layers = 0;
    int steps = 0;
    int seed = 42;
    int sample_rate = 24000;
    int max_frames = 1290;
    int pocket_max_tokens = 256;
    // Zero preserves the pipeline's semantic segments; positive values split further.
    int stream_chunk_size = defaults::tts_stream_chunk;
    bool trim_silence = defaults::tts_trim_silence;
    int leading_silence_ms = defaults::tts_leading_silence_ms;
    int trailing_silence_ms = defaults::tts_trailing_silence_ms;
    float silence_rms = defaults::tts_silence_rms;
};

std::unique_ptr<Recognizer> make_recognizer(const RecognizerConfig & config);
std::unique_ptr<LanguageModel> make_language_model(const LanguageModelConfig & config);
std::unique_ptr<Synthesizer> make_synthesizer(const SynthesizerConfig & config);
// Set process-wide Fabric log sinks before constructing engines or starting workers.
void configure_runtime_logging(bool verbose);

} // namespace qvac::conversation
