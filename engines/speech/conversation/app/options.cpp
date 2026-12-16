#include "options.h"
#include "reply_language.h"
#include "host_context.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace qvac::conversation::app {
namespace {
using Setters = std::unordered_map<std::string, std::function<void(const std::string &)>>;
constexpr int maximum_asr_stream_milliseconds = 30000;
constexpr int maximum_asr_language_gate_milliseconds = 20000;
constexpr int minimum_interjection_output_chars = 32;
constexpr int milliseconds_per_second = 1000;
constexpr std::streamoff maximum_chat_template_bytes = 1024 * 1024;
int integer(const std::string & value, int minimum, int maximum) {
    std::size_t parsed = 0;
    long number = 0;
    try { number = std::stol(value, &parsed); } catch (...) { throw std::invalid_argument("Expected integer: " + value); }
    if (parsed != value.size() || number < minimum || number > maximum) throw std::invalid_argument("Integer out of range: " + value);
    return static_cast<int>(number);
}
float real(const std::string & value, float minimum, float maximum) {
    std::size_t parsed = 0;
    float number = 0;
    try { number = std::stof(value, &parsed); } catch (...) { throw std::invalid_argument("Expected number: " + value); }
    if (parsed != value.size() || !std::isfinite(number) || number < minimum || number > maximum) throw std::invalid_argument("Number out of range: " + value);
    return number;
}
void add_string(Setters & setters, const std::string & flag, std::string & target) {
    setters[flag] = [&target](const std::string & value) { target = value; };
}
void add_integer(Setters & setters, const std::string & flag, int & target, int minimum, int maximum) {
    setters[flag] = [&target, minimum, maximum](const std::string & value) { target = integer(value, minimum, maximum); };
}
void add_size(Setters & setters, const std::string & flag, std::size_t & target, int minimum, int maximum) {
    setters[flag] = [&target, minimum, maximum](const std::string & value) { target = static_cast<std::size_t>(integer(value, minimum, maximum)); };
}
std::string read_chat_template(const std::string & path) {
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size > maximum_chat_template_bytes) {
        throw std::invalid_argument("Expected a readable, nonempty Jinja template file of at most 1 MiB");
    }
    std::string contents(static_cast<std::size_t>(size), '\0');
    file.seekg(0);
    if (!file.read(contents.data(), static_cast<std::streamsize>(size))) {
        throw std::invalid_argument("Could not read chat template file");
    }
    return contents;
}

void add_model_options(Setters & setters, Options & o) {
    add_string(setters, "--asr", o.recognizer.engine);
    add_string(setters, "--asr-model", o.recognizer.model_path);
    add_integer(setters, "--asr-stream-chunk-ms", o.recognizer.streaming_chunk_ms, 0, maximum_asr_stream_milliseconds);
    add_integer(setters, "--asr-stream-lookahead-ms", o.recognizer.streaming_lookahead_ms, 0, maximum_asr_stream_milliseconds);
    add_integer(setters, "--asr-stream-language-gate-ms", o.recognizer.streaming_language_gate_ms, 0, maximum_asr_language_gate_milliseconds);
    add_string(setters, "--asr-backend", o.recognizer.backend);
    add_string(setters, "--vad-model", o.recognizer.vad_model_path);
    add_string(setters, "--speech-vad-model", o.speech_vad_model);
    add_string(setters, "--amphionlive-yield-model", o.amphionlive.yield_path);
    add_string(setters, "--amphionlive-encoder-model", o.amphionlive.encoder_path);
    add_string(setters, "--amphionlive-backend", o.amphionlive.backend);
    setters["--amphionlive-yield-threshold"] = [&o](const std::string & value) {
        o.amphionlive.threshold = real(value, 0.000001f, 0.999999f);
    };
    setters["--asr-min-rms"] = [&o](const std::string & v) { o.recognizer.minimum_rms = real(v, 0, 1); };
    add_string(setters, "--language", o.recognizer.language);
    add_string(setters, "--llm-model", o.language_model.model_path);
    add_string(setters, "--tool-workspace", o.tool_workspace);
    add_string(setters, "--tool-replace-document", o.tool_replace_document);
    add_string(setters, "--llm-name", o.language_model.display_name);
    add_string(setters, "--chat-template", o.language_model.chat_template);
    setters["--chat-template-file"] = [&o](const std::string & path) {
        o.language_model.chat_template = read_chat_template(path);
    };
    add_string(setters, "--tts", o.synthesizer.engine);
    add_string(setters, "--tts-model", o.synthesizer.model_path);
    add_string(setters, "--tts-backend", o.synthesizer.backend);
    add_string(setters, "--tts-language", o.synthesizer.language);
    setters["--reply-language"] = [&o](const std::string & value) { o.reply_language = normalize_reply_language(value); };
    add_string(setters, "--voice", o.synthesizer.voice);
    add_string(setters, "--voice-json", o.synthesizer.voice_json_path);
    add_string(setters, "--pace", o.synthesizer.pace);
    add_string(setters, "--description", o.synthesizer.description);
    add_string(setters, "--pocket-mimi", o.synthesizer.pocket_mimi_path);
    add_string(setters, "--pocket-frontend", o.synthesizer.pocket_frontend_path);
    add_string(setters, "--reference-audio", o.synthesizer.reference_audio_path);
    add_string(setters, "--reference-text", o.synthesizer.reference_text);
    add_string(setters, "--chatterbox-s3gen", o.synthesizer.chatterbox_s3gen_path);
    add_string(setters, "--cosyvoice-model-dir", o.synthesizer.cosyvoice_model_dir);
    add_string(setters, "--audio8-codec-decoder", o.synthesizer.audio8_codec_decoder_path);
    add_string(setters, "--audio8-codec-encoder", o.synthesizer.audio8_codec_encoder_path);
    setters["--backends-dir"] = [&o](const std::string & v) {
        o.recognizer.backends_dir = o.language_model.backends_dir = o.synthesizer.backends_dir = v;
        o.amphionlive.backends_dir = v;
    };
    setters["--threads"] = [&o](const std::string & v) {
        o.recognizer.threads = o.language_model.threads = o.synthesizer.threads = integer(v, 1, 1024);
        o.amphionlive.threads = o.recognizer.threads;
    };
    add_integer(setters, "--llm-gpu-layers", o.language_model.gpu_layers, -1, 1000);
    add_integer(setters, "--asr-gpu-layers", o.recognizer.gpu_layers, 0, 1000);
    add_integer(setters, "--tts-gpu-layers", o.synthesizer.gpu_layers, 0, 1000);
}
void add_limit_options(Setters & setters, Options & o) {
    add_integer(setters, "--context", o.language_model.context_tokens, 256, 131072);
    add_integer(setters, "--max-tokens", o.language_model.max_tokens, 1, 4096);
    add_integer(setters, "--reasoning-tokens", o.language_model.reasoning_tokens, 1, maximum_reasoning_tokens);
    add_integer(setters, "--tts-retries", o.pipeline.synthesis_retries, 0, 3);
    setters["--playback-feedback"] = [&o](const std::string & value) {
        if (value != "segment" && value != "word") throw std::invalid_argument("Expected segment or word");
        o.playback_feedback = value;
    };
    add_integer(setters, "--batch", o.language_model.batch_tokens, 1, 4096);
    add_integer(setters, "--top-k", o.language_model.top_k, 1, 1000);
    add_integer(setters, "--repeat-last-n", o.language_model.repeat_last_n, 0, 4096);
    setters["--repeat-penalty"] = [&o](const std::string & value) { o.language_model.repeat_penalty = real(value, 1, 2); };
    setters["--temperature"] = [&o](const std::string & v) { o.language_model.temperature = real(v, 0, 2); };
    setters["--top-p"] = [&o](const std::string & v) { o.language_model.top_p = real(v, 0.00001f, 1); };
    setters["--seed"] = [&o](const std::string & v) { o.language_model.seed = o.synthesizer.seed = integer(v, 0, std::numeric_limits<int>::max()); };
    add_integer(setters, "--tts-steps", o.synthesizer.steps, 0, 1000);
    add_integer(setters, "--tts-max-frames", o.synthesizer.max_frames, 1, 100000);
    add_integer(setters, "--tts-max-tokens", o.synthesizer.pocket_max_tokens, 1, 4096);
    add_integer(setters, "--tts-stream-chunk", o.synthesizer.stream_chunk_size, 0, 1000);
    add_integer(setters, "--tts-leading-silence-ms", o.synthesizer.leading_silence_ms, 0, 2000);
    add_integer(setters, "--tts-trailing-silence-ms", o.synthesizer.trailing_silence_ms, 0, 2000);
    setters["--tts-silence-rms"] = [&o](const std::string & value) { o.synthesizer.silence_rms = real(value, 0.000001f, 0.1f); };
    add_size(setters, "--history-messages", o.pipeline.max_history_messages, 3, 1000);
    add_size(setters, "--history-chars", o.pipeline.max_history_chars, 512, 1000000);
    add_size(setters, "--max-input-chars", o.pipeline.max_input_chars, 1, 100000);
    add_size(setters, "--max-output-chars", o.pipeline.max_output_chars, 1, 100000);
    add_size(setters, "--segment-chars", o.pipeline.max_segment_chars, 80, 4096);
    add_string(setters, "--system-prompt", o.pipeline.system_prompt);
}
void add_audio_options(Setters & setters, Options & o) {
    add_string(setters, "--input-wav", o.input_wav);
    add_string(setters, "--output-wav", o.output_wav);
    add_string(setters, "--text", o.text);
    add_integer(setters, "--capture-device", o.capture.device, 0, 10000);
    add_integer(setters, "--playback-device", o.playback_device, 0, 10000);
    add_integer(setters, "--turns", o.turns, 1, 100000);
    add_integer(setters, "--silence-ms", o.capture.silence_ms, 100, 10000);
    add_integer(setters, "--min-speech-ms", o.capture.minimum_speech_ms, 20, 5000);
    add_integer(setters, "--interruption-speech-ms", o.capture.interruption_speech_ms, 20, 5000);
    add_integer(setters, "--playback-barge-in-ms", o.capture.playback_barge_in_ms, 0, 5000);
    add_integer(setters, "--speech-preroll-ms", o.capture.speech_preroll_ms, 0, 5000);
    setters["--speech-vad-threshold"] = [&o](const std::string & v) { o.capture.speech_probability_threshold = real(v, 0.01f, 0.99f); };
    add_integer(setters, "--max-utterance-ms", o.capture.maximum_utterance_ms, 1000, 120000);
    setters["--vad-threshold"] = [&o](const std::string & v) { o.capture.threshold = real(v, 0.00001f, 0.99f); };
}
void validate_synthesis_options(const SynthesizerConfig & config) {
    const std::string engines[] = {"supertonic", "pocket", "parler", "chatterbox", "cosyvoice", "audio8"};
    bool supported = false;
    for (const auto & engine : engines) supported = supported || config.engine == engine;
    if (!supported) throw std::invalid_argument("Unsupported --tts engine");
    if (config.engine == "cosyvoice") {
        if (config.cosyvoice_model_dir.empty()) throw std::invalid_argument("--tts cosyvoice requires --cosyvoice-model-dir");
    } else if (config.model_path.empty()) {
        throw std::invalid_argument("--tts-model is required");
    }
    if (config.engine == "chatterbox" && config.chatterbox_s3gen_path.empty()) {
        throw std::invalid_argument("--tts chatterbox requires --chatterbox-s3gen");
    }
    if (config.engine != "audio8") return;
    if (config.audio8_codec_decoder_path.empty()) throw std::invalid_argument("--tts audio8 requires --audio8-codec-decoder");
    if (config.reference_audio_path.empty() && !config.reference_text.empty()) {
        throw std::invalid_argument("Audio8 --reference-text requires --reference-audio");
    }
    if (!config.reference_audio_path.empty() && (config.audio8_codec_encoder_path.empty() || config.reference_text.empty())) {
        throw std::invalid_argument("Audio8 cloning requires --audio8-codec-encoder and --reference-text");
    }
}
void validate_options(const Options & o) {
    if (o.help || o.list_devices) return;
    if (o.amphionlive.encoder_path.empty() != o.amphionlive.yield_path.empty()) {
        throw std::invalid_argument("AmphionLive requires both --amphionlive-yield-model and --amphionlive-encoder-model");
    }
    if (!o.amphionlive.yield_path.empty() && (!o.interruption || !o.play || !o.text.empty() || !o.input_wav.empty())) {
        throw std::invalid_argument("AmphionLive barge-in requires duplex microphone input and playback");
    }
    if (!o.input_wav.empty() && !o.text.empty()) throw std::invalid_argument("Choose either --input-wav or --text");
    if (o.language_model.model_path.empty()) throw std::invalid_argument("--llm-model must name a decoder-only GGUF");
    if (o.recognizer.model_path.empty() && o.text.empty()) throw std::invalid_argument("--asr-model is required for audio input");
    if (!o.tool_replace_document.empty() && o.tool_workspace.empty()) {
        throw std::invalid_argument("--tool-replace-document requires --tool-workspace");
    }
    validate_synthesis_options(o.synthesizer);
    if (o.pipeline.system_prompt.empty()) throw std::invalid_argument("--system-prompt must contain conversation style instructions");
    if (o.pipeline.voice_controls && o.synthesizer.engine != "parler") throw std::invalid_argument("--voice-controls requires --tts parler");
    if (o.assistant_interruption && o.pipeline.max_output_chars < minimum_interjection_output_chars) {
        throw std::invalid_argument("--assistant-interruption requires --max-output-chars of at least 32");
    }
    if (o.language_model.max_tokens >= o.language_model.context_tokens) throw std::invalid_argument("--max-tokens must be smaller than --context");
    if (o.language_model.reasoning && o.language_model.max_tokens + o.language_model.reasoning_tokens +
        reasoning_context_reserve >= o.language_model.context_tokens) {
        throw std::invalid_argument("--context must fit --max-tokens, --reasoning-tokens, and reasoning delimiters");
    }
    if (effective_system_prompt(o.pipeline).size() + o.pipeline.max_input_chars + o.pipeline.max_output_chars > o.pipeline.max_history_chars) {
        throw std::invalid_argument("--history-chars must fit application context, conversation style, maximum input and maximum output");
    }
    TurnDetector detector(o.capture);
}
}

Options parse_options(int argc, const char * const * argv) {
    Options o;
    Setters setters;
    add_model_options(setters, o);
    add_limit_options(setters, o);
    add_audio_options(setters, o);
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") o.help = true;
        else if (flag == "--list-devices") o.list_devices = true;
        else if (flag == "--verbose") o.verbose = true;
        else if (flag == "--events-json") o.events_json = true;
        else if (flag == "--control-stdin") o.control_stdin = true;
        else if (flag == "--no-interruption") o.interruption = false;
        else if (flag == "--assistant-interruption") o.assistant_interruption = true;
        else if (flag == "--desktop-tools") o.desktop_tools = true;
        else if (flag == "--asr-fast-final") o.asr_fast_final = true;
        else if (flag == "--fixed-vad-threshold") o.capture.adaptive_threshold = false;
        else if (flag == "--no-play" || flag == "--no-playback") o.play = false;
        else if (flag == "--voice-controls") o.pipeline.voice_controls = true;
        else if (flag == "--reasoning") o.language_model.reasoning = true;
        else if (flag == "--no-tts-trim-silence") o.synthesizer.trim_silence = false;
        else {
            const auto setter = setters.find(flag);
            if (setter == setters.end()) throw std::invalid_argument("Unknown option: " + flag);
            if (++i == argc) throw std::invalid_argument("Missing value for " + flag);
            try { setter->second(argv[i]); } catch (const std::exception & error) { throw std::invalid_argument(flag + ": " + error.what()); }
        }
    }
    o.pipeline.max_utterance_seconds = static_cast<float>(o.capture.maximum_utterance_ms) / milliseconds_per_second;
    o.pipeline.max_utterance_samples = static_cast<std::size_t>(o.capture.maximum_utterance_ms) * input_sample_rate / milliseconds_per_second;
    o.pipeline.assistant_interruption = o.assistant_interruption && o.text.empty() && o.input_wav.empty();
    o.pipeline.runtime_context = runtime_host_context(o);
    validate_options(o);
    return o;
}

std::string usage() {
    return R"(Usage: qvac-conversation-cli --llm-model MODEL.gguf --asr-model TRANSCRIBEPSY-EU.gguf
                        --tts-model SUPERTONIC.gguf [options]

Input and output:
  --list-devices                  List capture and playback devices, then exit
  --no-interruption               Disable speaking over the assistant to interrupt it
  --assistant-interruption        Let the assistant interject during user speech (default: off)
  --fixed-vad-threshold           Disable microphone noise-floor sensitivity adaptation
  --capture-device N              Capture device index (default: system default)
  --playback-device N             Playback device index (default: system default)
  --input-wav FILE                Process one audio file instead of the microphone
  --text TEXT                     Process one text turn without loading ASR
  --output-wav FILE               Save session speech as a mono float WAV
  --no-playback                   Disable speaker playback (--no-play is an alias)
  --turns N                       Number of turns (default: unlimited mic; 1 file/text)
  --verbose                       Print native model/backend diagnostic logs
  --events-json                   Emit newline-delimited JSON events on stdout
  --control-stdin                 Read stop commands from stdin; pipe EOF also stops

Models and hardware:
  --asr whisper|parakeet          Recognition engine (default: parakeet; TranscribePsy EU)
  --asr-model FILE                Recognition weights
  --asr-stream-chunk-ms N         Native streaming chunk; 0 uses model geometry (default)
  --asr-stream-lookahead-ms N     Native streaming lookahead (default: 500)
  --asr-stream-language-gate-ms N EU automatic language probe (default: 3000; 0 uses engine default)
  --language CODE                 ASR language (default: auto; TranscribePsy EU: auto/en/other)
  --vad-model FILE                Optional Silero VAD model for Whisper
  --asr-min-rms X                 Minimum active 20 ms frame RMS before ASR (default: 0.001; 0 disables)
  --llm-model FILE                Decoder-only GGUF weights
  --llm-name TEXT                 Optional assistant/model display name
  --desktop-tools                 Enable tool calls to open Calculator, Calendar, or Notes on macOS
  --tool-workspace DIRECTORY      Enable file tools in the supplied directory
  --tool-replace-document NAME    Authorize replacing this workspace filename for the session
  --chat-template TEMPLATE        Override with Jinja source or a legacy built-in name
  --chat-template-file FILE       Override with a Jinja template file
  --tts ENGINE                    supertonic|pocket|parler|chatterbox|cosyvoice|audio8
  --tts-model FILE                TTS weights; LM for Audio8/CosyVoice, T3 for Chatterbox
  --tts-language CODE             Synthesis language (default: en)
  --reply-language MODE           Reply language: speech (follow synthesis; default), auto, or code such as pt-BR
  --voice NAME                    Model-specific voice selection
  --voice-json FILE               Supertonic voice styles JSON
  --pocket-mimi FILE              Pocket Mimi codec weights
  --pocket-frontend FILE          Pocket text frontend
  --reference-audio FILE          Reference WAV for Pocket/Chatterbox/CosyVoice/Audio8
  --reference-text TEXT           Verbatim reference transcript (required for Audio8 cloning)
  --chatterbox-s3gen FILE          Chatterbox S3Gen GGUF matching the T3 model
  --cosyvoice-model-dir DIR        CosyVoice3 component GGUFs and text frontend
  --audio8-codec-decoder FILE      Audio8 codec decoder GGUF
  --audio8-codec-encoder FILE      Audio8 codec encoder GGUF (required for cloning)
  --pace slow|moderate|fast       Static Supertonic pace
  --description TEXT             Parler voice description
  --voice-controls               Let the assistant choose validated Parler pace/emotion
  --tts-retries N                Retry a failed segment only before any audio is delivered (default: 1; 0..3)
  --playback-feedback MODE        segment (default) or word (live-session ASR-confirmed prefix)
  --asr-backend NAME              ASR backend (default: auto; CPU with 0 GPU layers)
  --tts-backend NAME              TTS backend (default: auto; CPU with 0 GPU layers)
  --llm-gpu-layers N              LLM GPU layers (default: 0; -1: all)
  --asr-gpu-layers N              ASR GPU layers (default: 0)
  --tts-gpu-layers N              TTS GPU layers (default: 0)
  --backends-dir DIR              Dynamic ggml backend directory
  --threads N                     Threads per component (default: 4)

Conversation and limits:
  --reasoning                    Enable bounded private reasoning on a thinking-capable GGUF
  --reasoning-tokens N            Private token ceiling, separate from reply tokens (default: 64; 1..512)
  --system-prompt TEXT            Assistant conversation style (application context is retained)
  --context N                     LLM context tokens (default: 4096)
  --max-tokens N                  Reply token limit (default: 768)
  --batch N                       LLM prefill batch tokens (default: 256)
  --temperature X                 LLM sampling temperature (default: 0.3)
  --top-p X                       LLM top-p (default: 0.9)
  --top-k N                       LLM top-k (default: 40)
  --repeat-penalty X              Recent-token repetition penalty (default: 1.1; 1 disables)
  --repeat-last-n N               Repetition history tokens (default: 64; 0 disables)
  --seed N                        LLM and TTS seed (default: 42)
  --history-messages N            Retained message limit (default: 12)
  --history-chars N               Retained UTF-8 byte limit (default: 16384)
  --max-input-chars N             Transcript/text byte limit (default: 2048)
  --max-output-chars N            Reply UTF-8 byte limit (default: 4096)
  --segment-chars N               Maximum TTS segment bytes (default: 640)
  --tts-steps N                   Model synthesis steps (0: model default)
  --tts-max-frames N              Parler frame bound (default: 1290)
  --tts-max-tokens N              Pocket token bound (default: 256)
  --tts-stream-chunk N            Supertonic characters; Parler frames; Chatterbox/CosyVoice tokens
                                 0 synthesizes each segment as a whole (default: 0)
  --no-tts-trim-silence           Preserve Supertonic's original edge padding
  --tts-leading-silence-ms N      Retained leading margin after trimming (default: 80)
  --tts-trailing-silence-ms N     Retained trailing margin after trimming (default: 120)
  --tts-silence-rms X             Silence RMS ceiling (default: 0.00316228)
  --speech-vad-model PATH         Silero GGML speech/noise classifier for live input
  --speech-vad-threshold N        Speech probability threshold (default: 0.6)
  --interruption-speech-ms N      Confirmed speech before interruption (default: 200)
  --playback-barge-in-ms N        Extra speech confirmation during playback (default: 0, legacy)
  --amphionlive-yield-model FILE  Experimental AmphionLive 1.7B yield head GGUF
  --amphionlive-encoder-model FILE  Fabric Nemotron 3.5 streaming encoder GGUF
  --amphionlive-backend NAME      Barge-in ggml backend (default: cpu)
  --amphionlive-yield-threshold P  Learned yield probability threshold (default: 0.005)
  --asr-fast-final                Skip the batch pass when native streaming ASR repeats its last hypothesis
  --speech-preroll-ms N           Retained input before neural speech onset (default: 1500)
  --vad-threshold X               Calibrated microphone threshold cap (default: 0.012; fixed with --fixed-vad-threshold)
  --silence-ms N                  End turn after silence (default: 1500)
  --min-speech-ms N               Minimum voiced duration (default: 200)
  --max-utterance-ms N            Capture/file duration limit (default: 120000)

Overlong microphone turns are discarded after speech ends; truncated speech is not answered.

Speech interruption is enabled by default. Ctrl+C cancels work and exits.
)";
}
}
