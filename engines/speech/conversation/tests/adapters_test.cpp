#include "conversation/adapters.h"
#include "tts-cpp/supertonic/engine.h"

#include <cstdlib>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <chrono>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace qvac::conversation;

namespace {
constexpr int smoke_reply_tokens = 32;
constexpr int smoke_context_tokens = 512;
constexpr int smoke_tool_context_tokens = 1024;
constexpr int smoke_batch_tokens = 128;
constexpr int repeated_requests = 3;
constexpr std::size_t long_prompt_characters = 8192;
constexpr std::size_t fixture_max_samples = 60 * input_sample_rate;
constexpr float pcm16_scale = 32768.0f;
constexpr int legacy_stream_chunk_size = 50;
constexpr int unsplit_stream_chunk_size = 1000;
const std::string continuous_speech_sentence =
    "This process ensures that all participants have access to an accurate record "
    "of every transaction made on the network.";

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

void rejects(const std::function<void()> & action, const std::string & name) {
    try {
        action();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("Expected invalid_argument: " + name);
}

void test_recognizer_validation() {
    RecognizerConfig config;
    rejects([&] { make_recognizer(config); }, "missing ASR model");
    config.model_path = "unused.gguf";
    config.engine = "unknown";
    rejects([&] { make_recognizer(config); }, "unknown ASR engine");
    config.engine = "whisper";
    config.threads = 0;
    rejects([&] { make_recognizer(config); }, "zero ASR threads");
    config.threads = 1;
    config.max_tokens = 0;
    rejects([&] { make_recognizer(config); }, "zero ASR token limit");
    config.max_tokens = 1;
    config.gpu_layers = -1;
    rejects([&] { make_recognizer(config); }, "negative ASR GPU layers");
    config.gpu_layers = 0;
    config.minimum_rms = -1;
    rejects([&] { make_recognizer(config); }, "negative ASR minimum RMS");
    config.minimum_rms = 2;
    rejects([&] { make_recognizer(config); }, "excessive ASR minimum RMS");
    config.minimum_rms = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { make_recognizer(config); }, "nonfinite ASR minimum RMS");
    config.minimum_rms = default_minimum_utterance_rms;
    config.streaming_chunk_ms = -1;
    rejects([&] { make_recognizer(config); }, "negative ASR streaming chunk duration");
    config.streaming_chunk_ms = 0;
    config.streaming_lookahead_ms = -1;
    rejects([&] { make_recognizer(config); }, "negative ASR streaming lookahead");
    config.streaming_lookahead_ms = 500;
    config.streaming_language_gate_ms = -1;
    rejects([&] { make_recognizer(config); }, "negative ASR streaming language gate");
    config.streaming_language_gate_ms = 20001;
    rejects([&] { make_recognizer(config); }, "excessive ASR streaming language gate");
}

void test_llm_validation() {
    LanguageModelConfig config;
    rejects([&] { make_language_model(config); }, "missing LLM model");
    config.model_path = "unused.gguf";
    config.threads = 0;
    rejects([&] { make_language_model(config); }, "zero LLM threads");
    config.threads = 1;
    config.context_tokens = 0;
    rejects([&] { make_language_model(config); }, "zero context");
    config.context_tokens = smoke_context_tokens;
    config.max_tokens = smoke_context_tokens;
    rejects([&] { make_language_model(config); }, "reply consumes context");
    config.max_tokens = smoke_reply_tokens;
    config.batch_tokens = 0;
    rejects([&] { make_language_model(config); }, "zero batch");
    config.batch_tokens = smoke_batch_tokens;
    config.temperature = -1;
    rejects([&] { make_language_model(config); }, "negative temperature");
    config.temperature = 0;
    config.top_p = 0;
    rejects([&] { make_language_model(config); }, "zero top-p");
    config.top_p = 2;
    rejects([&] { make_language_model(config); }, "excessive top-p");
    config.top_p = 1;
    config.top_k = 0;
    rejects([&] { make_language_model(config); }, "zero top-k");
    config.top_k = 1;
    config.gpu_layers = -2;
    rejects([&] { make_language_model(config); }, "invalid LLM GPU layers");
    config.gpu_layers = 0;
    config.repeat_penalty = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { make_language_model(config); }, "nonfinite repetition penalty");
    config.repeat_penalty = 0.9f;
    rejects([&] { make_language_model(config); }, "repetition penalty below one");
    config.repeat_penalty = 2.1f;
    rejects([&] { make_language_model(config); }, "excessive repetition penalty");
    config.repeat_penalty = 1.1f;
    config.repeat_last_n = -1;
    rejects([&] { make_language_model(config); }, "negative repetition history");
    config.repeat_last_n = 4097;
    rejects([&] { make_language_model(config); }, "excessive repetition history");

}

void test_tts_validation() {
    SynthesizerConfig config;
    rejects([&] { make_synthesizer(config); }, "missing TTS model");
    config.model_path = "unused.gguf";
    config.engine = "unknown";
    rejects([&] { make_synthesizer(config); }, "unknown TTS engine");
    config.engine = "supertonic";
    config.sample_rate = 1;
    rejects([&] { make_synthesizer(config); }, "low output sample rate");
    config.sample_rate = 192001;
    rejects([&] { make_synthesizer(config); }, "high output sample rate");
    config.sample_rate = 24000;
    config.threads = 0;
    rejects([&] { make_synthesizer(config); }, "zero TTS threads");
    config.threads = 1;
    config.max_frames = 0;
    rejects([&] { make_synthesizer(config); }, "zero TTS frame cap");
    config.max_frames = 100;
    config.pocket_max_tokens = 0;
    rejects([&] { make_synthesizer(config); }, "zero Pocket token cap");
    config.pocket_max_tokens = 100;
    config.steps = -1;
    rejects([&] { make_synthesizer(config); }, "negative TTS steps");
    config.steps = 0;
    config.stream_chunk_size = -1;
    rejects([&] { make_synthesizer(config); }, "negative Supertonic chunk size");
    config.stream_chunk_size = 0;
    config.engine = "pocket";
    rejects([&] { make_synthesizer(config); }, "missing Pocket dependencies");
    config.pace = "fast";
    rejects([&] { make_synthesizer(config); }, "Pocket pace unsupported");
    config.engine = "parler";
    rejects([&] { make_synthesizer(config); }, "Parler static pace unsupported");
}

std::string environment(const char * name) {
    const char * value = std::getenv(name);
    return value ? value : "";
}

uint32_t little_u32(const unsigned char * bytes) {
    return uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8) |
           (uint32_t(bytes[2]) << 16) | (uint32_t(bytes[3]) << 24);
}

Audio read_fixture(const std::string & path) {
    std::ifstream stream(path, std::ios::binary);
    require(bool(stream), "Cannot open ASR WAV fixture");
    char header[12];
    stream.read(header, sizeof(header));
    require(bool(stream) && std::string(header, 4) == "RIFF" && std::string(header + 8, 4) == "WAVE",
            "ASR fixture must be a RIFF WAV");
    bool valid_format = false;
    std::vector<unsigned char> data;
    unsigned char chunk_header[8];
    while (stream.read(reinterpret_cast<char *>(chunk_header), sizeof(chunk_header))) {
        const std::string name(reinterpret_cast<char *>(chunk_header), 4);
        const uint32_t size = little_u32(chunk_header + 4);
        require(size <= fixture_max_samples * sizeof(int16_t), "ASR fixture chunk exceeds the test size limit");
        std::vector<unsigned char> chunk(size);
        stream.read(reinterpret_cast<char *>(chunk.data()), size);
        require(bool(stream), "ASR fixture contains a truncated chunk");
        if (name == "fmt ") {
            constexpr std::size_t pcm_format_bytes = 16;
            require(size >= pcm_format_bytes, "Truncated WAV format");
            valid_format = chunk[0] == 1 && chunk[1] == 0 && chunk[2] == 1 && chunk[3] == 0 &&
                           little_u32(chunk.data() + 4) == input_sample_rate && chunk[14] == 16 && chunk[15] == 0;
        } else if (name == "data") data = std::move(chunk);
        if (size & 1) stream.ignore(1);
    }
    require(valid_format && !data.empty() && data.size() % sizeof(int16_t) == 0,
            "ASR fixture must be 16 kHz mono PCM16");
    Audio audio;
    audio.samples.reserve(data.size() / sizeof(int16_t));
    for (std::size_t i = 0; i < data.size(); i += sizeof(int16_t)) {
        const uint16_t value = uint16_t(data[i]) | (uint16_t(data[i + 1]) << 8);
        const int signed_value = value < 32768 ? value : int(value) - 65536;
        audio.samples.push_back(signed_value / pcm16_scale);
    }
    return audio;
}

class UnexpectedLanguageModel final : public LanguageModel {
    void generate(const std::vector<Message> &, const TokenCallback &, Cancellation &) override {
        throw std::runtime_error("Silence invoked the language model");
    }
};

class UnexpectedSynthesizer final : public Synthesizer {
    void synthesize(const SpeechSegment &, const AudioCallback &, Cancellation &) override {
        throw std::runtime_error("Silence invoked speech synthesis");
    }
};

void test_silent_pipeline(Recognizer & recognizer, const Audio & silence, Cancellation & cancellation) {
    UnexpectedLanguageModel language_model;
    UnexpectedSynthesizer synthesizer;
    Pipeline pipeline(recognizer, language_model, synthesizer);
    TurnCallbacks callbacks;
    callbacks.on_transcript = [](const std::string &) { throw std::runtime_error("Silence emitted a transcript callback"); };
    callbacks.on_text = [](const std::string &) { throw std::runtime_error("Silence emitted a text callback"); };
    callbacks.on_audio = [](const float *, std::size_t, int) {
        throw std::runtime_error("Silence emitted an audio callback"); return false;
    };
    const auto history_before = pipeline.history().size();
    const auto result = pipeline.run_audio(silence, cancellation, callbacks);
    require(result.transcript.empty() && result.reply.empty(), "Silence produced a conversation turn");
    require(pipeline.history().size() == history_before, "Silence changed conversation history");
}

void test_recognizer_model(const std::string & engine, const std::string & path, const Audio & audio,
                           const std::string & expected) {
    RecognizerConfig config;
    config.engine = engine;
    config.model_path = path;
    auto recognizer = make_recognizer(config);
    Cancellation cancellation;
    rejects([&] { recognizer->transcribe({}, cancellation); }, "empty ASR input");
    Audio wrong_rate{{0}, input_sample_rate / 2};
    rejects([&] { recognizer->transcribe(wrong_rate, cancellation); }, "incorrect ASR sample rate");
    cancellation.cancel();
    require(recognizer->transcribe(audio, cancellation).empty(), "Cancelled ASR emitted a transcript");
    cancellation.reset();
    Audio silence;
    constexpr int silence_seconds = 2;
    silence.samples.resize(silence_seconds * input_sample_rate, 0.0f);
    require(recognizer->transcribe(silence, cancellation).empty(), engine + " hallucinated a transcript on silence");
    test_silent_pipeline(*recognizer, silence, cancellation);
    for (int request = 0; request < repeated_requests; ++request) {
        auto transcript = recognizer->transcribe(audio, cancellation);
        std::transform(transcript.begin(), transcript.end(), transcript.begin(), [](unsigned char c) { return std::tolower(c); });
        require(!transcript.empty(), engine + " emitted no transcript");
        require(expected.empty() || transcript.find(expected) != std::string::npos,
                engine + " missed expected fixture text: " + transcript);
    }
    std::cout << engine << " real WAV/reuse/cancellation smoke passed\n";
}

void test_llm_model(const std::string & path) {
    LanguageModelConfig config;
    config.model_path = path;
    config.context_tokens = smoke_context_tokens;
    config.batch_tokens = smoke_batch_tokens;
    config.max_tokens = smoke_reply_tokens;
    config.temperature = 0;
    auto model = make_language_model(config);
    Cancellation cancellation;
    const std::vector<Message> messages = {{"system", "Answer briefly in English."}, {"user", "Say hello."}};
    for (int request = 0; request < repeated_requests; ++request) {
        std::string response;
        model->generate(messages, [&](const std::string & piece) { response += piece; return true; }, cancellation);
        require(!response.empty(), "Real LLM generated no response");
        require(response.find("<think>") == std::string::npos && response.find("<tool_call>") == std::string::npos &&
                response.find("<|") == std::string::npos, "LLM emitted model control markup");
    }
    int callbacks = 0;
    model->generate(messages, [&](const std::string &) { ++callbacks; return false; }, cancellation);
    require(callbacks == 1, "LLM ignored callback backpressure stop");
    cancellation.cancel();
    model->generate(messages, [&](const std::string &) { throw std::runtime_error("Cancelled LLM emitted text"); return true; }, cancellation);
    cancellation.reset();
    rejects([&] {
        model->generate({{"system", "Answer briefly."}, {"user", std::string(long_prompt_characters, 'x')}},
            [](const std::string &) { return true; }, cancellation);
    }, "oversized current user prompt");
    std::vector<Message> history = {{"system", "Answer briefly."}};
    for (int turn = 0; turn < repeated_requests; ++turn) {
        history.push_back({"user", std::string(long_prompt_characters / repeated_requests, 'x')});
        history.push_back({"assistant", "I understand."});
    }
    history.push_back({"user", "Say hello."});
    std::string response;
    model->generate(history, [&](const std::string & piece) { response += piece; return true; }, cancellation);
    require(!response.empty(), "LLM failed to trim old turns to the context budget");
    std::cout << "BotPsy model smoke passed\n";
}

class TextTurnRecognizer final : public Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override {
        throw std::logic_error("Text turn unexpectedly invoked speech recognition");
    }
};

class RecordingSynthesizer final : public Synthesizer {
public:
    std::string spoken;

    void synthesize(const SpeechSegment & segment, const AudioCallback & output, Cancellation &) override {
        if (!spoken.empty()) spoken += ' ';
        spoken += segment.text;
        const float silence = 0.0f;
        output(&silence, 1, input_sample_rate);
    }
};

void test_qwen4_registered_tools(const std::string & path) {
    LanguageModelConfig config;
    config.model_path = path;
    config.gpu_layers = -1;
    config.context_tokens = smoke_tool_context_tokens;
    config.batch_tokens = smoke_batch_tokens;
    config.max_tokens = smoke_reply_tokens;
    config.tool_max_tokens = smoke_reply_tokens * 3;
    config.temperature = 0;
    int calls = 0;
    config.tools.push_back({"lookup_order", "Look up an order by its order ID. Call this tool to learn an order's status.",
        R"({"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]})",
        [&](std::string_view arguments, Cancellation &) {
            require(arguments == R"({"order_id":"QV-742"})", "Registered tool received wrong order ID");
            ++calls;
            return "Order QV-742 was delivered to Lisbon.";
        }});
    auto model = make_language_model(config);
    Cancellation cancellation;
    const auto answer = [&](const std::string & input) {
        TextTurnRecognizer recognizer;
        RecordingSynthesizer synthesizer;
        PipelineConfig pipeline_config;
        pipeline_config.system_prompt = "Answer briefly in English. Use the supplied tool for order lookups.";
        Pipeline pipeline(recognizer, *model, synthesizer, pipeline_config);
        const auto result = pipeline.run_text(input, cancellation);
        require(!result.cancelled && !synthesizer.spoken.empty() &&
                synthesizer.spoken.find("<tool_call>") == std::string::npos,
                "Qwen4 pipeline produced empty speech or spoke tool markup");
        return synthesizer.spoken;
    };
    answer("Say hello.");
    require(calls == 0, "Ordinary reply unexpectedly called a registered tool");
    const auto response = answer("Look up order QV-742 and tell me where it was delivered.");
    require(response.find("Lisbon") != std::string::npos && calls == 1,
            "Qwen4 pipeline spoke " + response + " after " + std::to_string(calls) + " tool calls");
    std::cout << "Qwen4 caller-registered tool smoke passed\n";
}

void test_qwen4_reasoning_and_tool_reply_limit(const std::string & path) {
    LanguageModelConfig config;
    config.model_path = path;
    config.gpu_layers = -1;
    config.context_tokens = smoke_tool_context_tokens;
    config.batch_tokens = smoke_batch_tokens;
    config.temperature = 0;
    config.max_tokens = 16;
    config.reasoning = true;
    config.reasoning_tokens = 24;
    config.tool_max_tokens = 128;
    int calls = 0;
    int pieces = 0;
    int pieces_before_call = 0;
    config.tools.push_back({"lookup_order", "Call this tool to learn an order's status.",
        R"({"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]})",
        [&](std::string_view, Cancellation &) {
            ++calls;
            pieces_before_call = pieces;
            return "Order QV-742 was delivered to Lisbon.";
        }});
    auto model = make_language_model(config);
    Cancellation cancellation;
    std::string reply;
    const TokenCallback emit = [&](const std::string & text) {
        ++pieces;
        reply += text;
        return true;
    };
    model->generate_turn({{"system", "Follow the request directly without preamble."},
                          {"user", "Count from one to fifty in English using a comma after each number."}},
                         emit, cancellation);
    require(calls == 0 && pieces > 0 && pieces <= config.max_tokens && reply.find("<think>") == std::string::npos,
            "A tool-enabled plain reply exceeded its visible token limit or exposed reasoning");

    reply.clear();
    pieces = 0;
    model->generate_turn({{"system", "For order lookups, call lookup_order immediately. Answer with the destination only."},
                          {"user", "Use lookup_order for order QV-742. Where was it delivered?"}},
                         emit, cancellation);
    require(calls == 1 && reply.find("Lisbon") != std::string::npos && reply.find("<think>") == std::string::npos,
            "Private reasoning or the small visible budget prevented a valid tool call and follow-up");

    reply.clear();
    pieces = 0;
    model->generate_turn({{"system", "Say 'Checking now.' as visible text before calling lookup_order. "
                                     "After the tool result, count from one to fifty in English."},
                          {"user", "Check order QV-742 using the tool. Say 'Checking now.' before invoking it."}},
                         emit, cancellation);
    require(calls == 2 && pieces_before_call > 0 && pieces > pieces_before_call && pieces <= config.max_tokens,
            "Tool preamble and follow-up did not share the same visible reply limit: " + reply);
}

void test_supertonic_model(const std::string & path) {
    SynthesizerConfig config;
    config.model_path = path;
    auto synthesizer = make_synthesizer(config);
    Cancellation cancellation;
    const SpeechSegment segment{"Hello. It is good to speak with you today."};
    for (int request = 0; request < repeated_requests; ++request) {
        std::size_t samples = 0;
        synthesizer->synthesize(segment, [&](const float *, std::size_t count, int rate) {
            require(rate == config.sample_rate, "TTS callback sample rate mismatch");
            samples += count;
            return true;
        }, cancellation);
        require(samples > 0, "TTS generated no PCM");
    }
    int callbacks = 0;
    synthesizer->synthesize(segment, [&](const float *, std::size_t, int) { ++callbacks; return false; }, cancellation);
    require(callbacks == 1 && cancellation.cancelled(), "TTS ignored callback cancellation");
    synthesizer->synthesize(segment, [&](const float *, std::size_t, int) {
        throw std::runtime_error("Cancelled TTS emitted audio"); return true;
    }, cancellation);
    cancellation.reset();
    std::size_t resumed_samples = 0;
    synthesizer->synthesize(segment, [&](const float *, std::size_t count, int) {
        resumed_samples += count;
        return true;
    }, cancellation);
    require(resumed_samples > 0 && !cancellation.cancelled(), "Supertonic could not synthesize again after cancellation");
    rejects([&] { synthesizer->synthesize({"Hello.", 1.5f, "happy"}, {}, cancellation); }, "Supertonic dynamic controls unsupported");
    std::cout << "Supertonic model smoke passed\n";
}

int count_speech_chunks(Synthesizer & synthesizer, const std::string & text) {
    Cancellation cancellation;
    int chunks = 0;
    std::size_t samples = 0;
    const auto started = std::chrono::steady_clock::now();
    synthesizer.synthesize({text}, [&](const float *, std::size_t count, int) {
        ++chunks;
        samples += count;
        return true;
    }, cancellation);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started).count();
    require(samples > 0 && !cancellation.cancelled(), "Continuous-speech fixture emitted no audio");
    std::cout << "Supertonic speech fixture: " << chunks << " chunk(s), " << samples
              << " samples, synthesis " << elapsed << " ms\n";
    return chunks;
}

void test_supertonic_segment_boundaries(const std::string & path) {
    SynthesizerConfig config;
    config.model_path = path;
    {
        auto synthesizer = make_synthesizer(config);
        require(count_speech_chunks(*synthesizer, continuous_speech_sentence) == 1,
                "Default Supertonic split a coherent sentence inside a phrase");
    }
    config.stream_chunk_size = legacy_stream_chunk_size;
    auto chunked = make_synthesizer(config);
    require(count_speech_chunks(*chunked, continuous_speech_sentence) > 1,
            "Explicit Supertonic chunk size no longer controls splitting");
}

void test_supertonic_segment_api(const std::string & path) {
    tts_cpp::supertonic::EngineOptions options;
    const SynthesizerConfig defaults;
    options.model_gguf_path = path;
    options.n_threads = defaults.threads;
    options.output_sample_rate = defaults.sample_rate;
    options.stream_chunk_tokens = unsplit_stream_chunk_size;
    tts_cpp::supertonic::Engine engine(options);
    const std::string continuation = "Each participant checks the record,";
    const auto reference = engine.synthesize(continuation, [](const float *, std::size_t, int, bool) {});
    int chunks = 0;
    std::vector<float> received;
    const auto preserved = engine.synthesize_segment(continuation,
        [&](const float * pcm, std::size_t count, int index, bool last) {
            require(index == 0 && last, "Whole-segment synthesis emitted an internal boundary");
            ++chunks;
            received.insert(received.end(), pcm, pcm + count);
        });
    require(chunks == 1 && !preserved.pcm.empty() && received == preserved.pcm,
            "Whole-segment callback differs from returned audio");
    require(preserved.pcm == reference.pcm,
            "Whole-segment synthesis changed continuation intonation or resampling");
    engine.cancel();
    const auto resumed = engine.synthesize_segment(continuation);
    require(resumed.pcm == reference.pcm, "Whole-segment synthesis failed optional callback or cancellation reuse");
    engine.release_thread_resources();
    engine.release_thread_resources();
    const auto after_release = engine.synthesize_segment(continuation);
    require(after_release.pcm == reference.pcm,
            "Explicit worker-cache release was not idempotent or changed subsequent synthesis");
    std::cout << "Supertonic whole-segment continuation/callback/cancellation tests passed\n";
}
} // namespace

int main() {
    try {
        configure_runtime_logging(false);
        test_recognizer_validation();
        test_llm_validation();
        test_tts_validation();
        const auto llm = environment("CONVERSATION_TEST_LLM");
        const auto qwen4 = environment("CONVERSATION_TEST_QWEN4");
        const auto tts = environment("CONVERSATION_TEST_SUPERTONIC");
        const auto asr_audio = environment("CONVERSATION_TEST_ASR_AUDIO");
        if (!llm.empty()) test_llm_model(llm);
        if (!qwen4.empty()) {
            test_qwen4_registered_tools(qwen4);
            test_qwen4_reasoning_and_tool_reply_limit(qwen4);
        }
        if (!tts.empty()) {
            test_supertonic_model(tts);
            test_supertonic_segment_boundaries(tts);
            test_supertonic_segment_api(tts);
        }
        if (!asr_audio.empty()) {
            const auto audio = read_fixture(asr_audio);
            const auto whisper = environment("CONVERSATION_TEST_WHISPER");
            const auto parakeet = environment("CONVERSATION_TEST_PARAKEET");
            const auto expected = environment("CONVERSATION_TEST_ASR_EXPECT");
            if (!whisper.empty()) test_recognizer_model("whisper", whisper, audio, expected);
            if (!parakeet.empty()) test_recognizer_model("parakeet", parakeet, audio, expected);
        }
        std::cout << "Conversation adapter tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
