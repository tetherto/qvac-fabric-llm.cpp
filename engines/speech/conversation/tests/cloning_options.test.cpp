#include "cloning_options.h"
#include "cloning_delivery.h"
#include "pocket_options.h"
#include "parler_options.h"

#include <array>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace qvac::conversation;
using namespace qvac::conversation::detail;

namespace {
constexpr int output_rate = 32000;
constexpr int configured_threads = 3;
constexpr int configured_gpu_layers = 2;
constexpr int configured_seed = 19;
constexpr int configured_frame_limit = 73;
constexpr int configured_stream_chunk = 17;

void require(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}

void rejects(const std::function<void()> & action, const char * message) {
    try { action(); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error(message);
}

SynthesizerConfig cloning_config() {
    SynthesizerConfig config;
    config.model_path = "speech-model.gguf";
    config.reference_audio_path = "speaker.wav";
    config.reference_text = "These are the words in the recording.";
    config.chatterbox_s3gen_path = "s3gen.gguf";
    config.cosyvoice_model_dir = "cosyvoice3";
    config.audio8_codec_decoder_path = "decoder.gguf";
    config.audio8_codec_encoder_path = "encoder.gguf";
    config.language = "es";
    config.threads = configured_threads;
    config.gpu_layers = configured_gpu_layers;
    config.backend = "cpu";
    config.backends_dir = "backends";
    config.seed = configured_seed;
    config.sample_rate = output_rate;
    config.max_frames = configured_frame_limit;
    config.stream_chunk_size = configured_stream_chunk;
    return config;
}

template<typename Options>
void require_runtime_options(const Options & options) {
    require(options.n_threads == configured_threads, "Thread configuration was lost");
    require(options.n_gpu_layers == configured_gpu_layers, "GPU configuration was lost");
    require(options.backend == "cpu" && options.backends_dir == "backends", "Backend configuration was lost");
    require(options.seed == configured_seed, "Random seed was lost");
}

void test_chatterbox_options() {
    auto config = cloning_config();
    constexpr int estimator_steps = 4;
    config.steps = estimator_steps;
    const auto options = chatterbox_options(config);
    require_runtime_options(options);
    require(options.t3_gguf_path == config.model_path && options.s3gen_gguf_path == config.chatterbox_s3gen_path,
            "Chatterbox did not receive both model components");
    require(options.reference_audio == config.reference_audio_path, "Chatterbox did not receive reference WAV");
    require(options.language == config.language, "Chatterbox language was lost");
    require(options.cfm_steps == estimator_steps && options.n_predict == configured_frame_limit, "Chatterbox generation limits were lost");
    require(options.output_sample_rate == output_rate && options.stream_chunk_tokens == configured_stream_chunk,
            "Chatterbox output configuration was lost");
    config.chatterbox_s3gen_path.clear();
    rejects([&] { chatterbox_options(config); }, "Chatterbox accepted a missing S3Gen model");
}

void test_cosyvoice_options() {
    auto config = cloning_config();
    const auto options = cosyvoice_options(config);
    require_runtime_options(options);
    require(options.model_dir == config.cosyvoice_model_dir && options.llm_gguf_path == config.model_path,
            "CosyVoice directory or explicit LM override was lost");
    require(options.reference_audio == config.reference_audio_path && options.prompt_text == config.reference_text,
            "CosyVoice zero-shot conditioning was lost");
    require(options.language == config.language && options.stream_chunk_tokens == configured_stream_chunk,
            "CosyVoice language or chunk size was lost");
    config.reference_text.clear();
    config.model_path.clear();
    const auto timbre_only = cosyvoice_options(config);
    require(timbre_only.prompt_text.empty() && timbre_only.reference_audio == config.reference_audio_path,
            "CosyVoice must allow cloning without a transcript");
    require(timbre_only.llm_gguf_path.empty(), "CosyVoice directory discovery must remain enabled");
    config.cosyvoice_model_dir.clear();
    rejects([&] { cosyvoice_options(config); }, "CosyVoice accepted a missing component directory");
    config = cloning_config();
    config.steps = 1;
    rejects([&] { cosyvoice_options(config); }, "CosyVoice silently ignored estimator steps");
}

void test_audio8_options() {
    auto config = cloning_config();
    const auto options = audio8_options(config);
    require_runtime_options(options);
    require(options.lm_gguf_path == config.model_path && options.codec_decoder_gguf_path == config.audio8_codec_decoder_path &&
            options.codec_encoder_gguf_path == config.audio8_codec_encoder_path, "Audio8 model components were lost");
    require(options.max_frames == configured_frame_limit && options.output_sample_rate == output_rate,
            "Audio8 output configuration was lost");
    config.reference_text.clear();
    rejects([&] { audio8_options(config); }, "Audio8 accepted cloning without a transcript");
    config = cloning_config();
    config.audio8_codec_encoder_path.clear();
    rejects([&] { audio8_options(config); }, "Audio8 accepted cloning without an encoder");
    config = cloning_config();
    config.reference_audio_path.clear();
    rejects([&] { audio8_options(config); }, "Audio8 accepted a transcript without its audio");
    config.reference_text.clear();
    config.audio8_codec_encoder_path.clear();
    require(audio8_options(config).codec_encoder_gguf_path.empty(), "Audio8 native voice should not need an encoder");
    config.audio8_codec_decoder_path.clear();
    rejects([&] { audio8_options(config); }, "Audio8 accepted a missing decoder");
    config = cloning_config();
    config.steps = 1;
    rejects([&] { audio8_options(config); }, "Audio8 silently ignored estimator steps");
}

void test_unsupported_pace() {
    auto config = cloning_config();
    config.pace = "fast";
    rejects([&] { chatterbox_options(config); }, "Chatterbox silently ignored pace");
    rejects([&] { cosyvoice_options(config); }, "CosyVoice silently ignored pace");
    rejects([&] { audio8_options(config); }, "Audio8 silently ignored pace");
}

void test_pocket_voice_sources() {
    auto config = cloning_config();
    config.pocket_mimi_path = "pocket/mimi.gguf";
    config.pocket_frontend_path = "pocket/frontend.json";
    const auto recorded = pocket_options(config);
    require(recorded.reference_audio_path == config.reference_audio_path && recorded.voice_path.empty(),
            "Pocket reference WAV source was lost");
    config.reference_audio_path.clear();
    rejects([&] { pocket_options(config); }, "Pocket accepted missing voice conditioning");
    config.voice = "pocket/voice.gguf";
    const auto prepared = pocket_options(config);
    require(prepared.voice_path == config.voice && prepared.reference_audio_path.empty(), "Pocket prepared voice was lost");
    require(prepared.flow_lm_path == config.model_path && prepared.mimi_path == config.pocket_mimi_path &&
            prepared.frontend_path == config.pocket_frontend_path, "Pocket model bundle configuration was lost");
    config.reference_audio_path = "speaker.wav";
    rejects([&] { pocket_options(config); }, "Pocket accepted two conflicting voice sources");
    config.reference_audio_path.clear();
    config.pocket_mimi_path.clear();
    rejects([&] { pocket_options(config); }, "Pocket accepted a missing Mimi codec");
}

void test_parler_speaker_conditioning() {
    constexpr auto named_speaker = "Jon speaks naturally. The recording is very high quality with no background noise.";
    auto config = cloning_config();
    config.description = named_speaker;
    const auto options = parler_options(config);
    require_runtime_options(options);
    require(options.default_description == named_speaker, "Parler lost its named speaker conditioning");
    require(options.seed == parler_options(config).seed, "Parler seed changed between segments");
    require(options.max_frames == configured_frame_limit && options.stream_chunk_frames == configured_stream_chunk,
            "Parler generation or streaming settings were lost");
    config.stream_chunk_size = 0;
    require(parler_options(config).stream_chunk_frames == 0, "Parler batch mode was overridden");
    constexpr int one_second_stream_frames = 86;
    config.stream_chunk_size = one_second_stream_frames;
    require(parler_options(config).stream_chunk_frames == one_second_stream_frames, "Parler explicit streaming cadence was lost");
    SpeechSegment segment{"Welcome to our conversation."};
    require(describe_parler_segment(named_speaker, segment) == named_speaker, "Neutral speech changed the speaker caption");
    segment.pace = 0.75f;
    segment.emotion = "happy";
    const auto expressive = describe_parler_segment(named_speaker, segment);
    require(expressive.rfind(named_speaker, 0) == 0, "Voice controls replaced the selected speaker caption");
    require(expressive.find("speaks slowly") != std::string::npos && expressive.find("sounds happy") != std::string::npos,
            "Parler voice controls were lost");
    segment.text = "A different sentence must retain the same speaker.";
    require(describe_parler_segment(named_speaker, segment) == expressive, "Sentence text changed speaker conditioning");
    config.description = "A custom narrator speaks softly.";
    require(parler_options(config).default_description == config.description, "Custom speaker caption was replaced");
    segment.emotion = "unsupported";
    rejects([&] { describe_parler_segment(named_speaker, segment); }, "Invalid emotion was accepted");
    segment.emotion = "neutral";
    segment.pace = 0;
    rejects([&] { describe_parler_segment(named_speaker, segment); }, "Invalid pace was accepted");
}

void test_stream_delivery() {
    auto config = cloning_config();
    config.trim_silence = false;
    Cancellation cancellation;
    std::vector<float> output;
    int callbacks = 0;
    const AudioCallback callback = [&](const float * pcm, std::size_t count, int rate) {
        require(rate == output_rate, "Delivered audio used the wrong sample rate");
        output.insert(output.end(), pcm, pcm + count);
        ++callbacks;
        return true;
    };
    const std::array<float, 4> pcm{0.1f, 0.2f, 0.3f, 0.4f};
    CloneAudioDelivery delivery(config, callback, cancellation);
    delivery.stream(pcm.data(), 2, output_rate);
    delivery.stream(pcm.data() + 2, 2, output_rate);
    delivery.finish(pcm.data(), pcm.size(), output_rate);
    require(callbacks == 2 && output == std::vector<float>(pcm.begin(), pcm.end()),
            "Returned PCM was replayed after streamed delivery");
    output.clear();
    callbacks = 0;
    CloneAudioDelivery batch(config, callback, cancellation);
    batch.stream(nullptr, 0, output_rate);
    batch.finish(pcm.data(), pcm.size(), output_rate);
    require(callbacks == 1 && output.size() == pcm.size(), "Batch fallback was lost after an empty callback");
}

void test_cancelled_delivery() {
    const auto config = cloning_config();
    Cancellation cancellation;
    int callbacks = 0;
    const AudioCallback callback = [&](const float *, std::size_t, int) { ++callbacks; return false; };
    const std::array<float, 2> pcm{0.1f, 0.2f};
    CloneAudioDelivery delivery(config, callback, cancellation);
    require(!delivery.stream(pcm.data(), pcm.size(), output_rate), "Callback rejection did not stop delivery");
    require(cancellation.cancelled(), "Callback rejection did not cancel synthesis");
    delivery.stream(pcm.data(), pcm.size(), output_rate);
    delivery.finish(pcm.data(), pcm.size(), output_rate);
    require(callbacks == 1, "Cancelled audio continued to reach playback");
    Cancellation already_cancelled;
    already_cancelled.cancel();
    CloneAudioDelivery silent(config, callback, already_cancelled);
    silent.finish(pcm.data(), pcm.size(), output_rate);
    require(callbacks == 1, "Cancelled batch fallback still reached playback");
}
} // namespace

int main() {
    try {
        test_chatterbox_options();
        test_cosyvoice_options();
        test_audio8_options();
        test_unsupported_pace();
        test_pocket_voice_sources();
        test_parler_speaker_conditioning();
        test_stream_delivery();
        test_cancelled_delivery();
        std::cout << "Voice cloning options and delivery tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
