#include "conversation/pipeline.h"
#include "../app/speech_outcome.h"
#include "../src/speech_outcome.h"

#include <iostream>
#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qvac::conversation;

namespace {

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

template <class Action>
void require_failure(Action action) {
    bool failed = false;
    try { action(); } catch (const std::exception &) { failed = true; }
    require(failed, "Expected operation to reject invalid input");
}

struct FakeRecognizer : Recognizer {
    std::string text = "Hello";
    int calls = 0;
    std::string transcribe(const Audio &, Cancellation &) override {
        ++calls;
        return text;
    }
};

struct FakeModel : LanguageModel {
    std::vector<std::string> tokens = {"Hello. ", "How are you?"};
    std::vector<Message> last_prompt;
    std::function<void()> before_token;
    bool fail = false;
    int calls = 0;
    void generate(const std::vector<Message> & messages, const TokenCallback & emit, Cancellation &) override {
        ++calls;
        last_prompt = messages;
        for (const auto & token : tokens) {
            if (before_token) before_token();
            if (!emit(token)) break;
        }
        if (fail) throw std::runtime_error("Synthetic model failure");
    }
};

struct FakeSynthesizer : Synthesizer {
    std::vector<SpeechSegment> segments;
    bool fail = false;
    std::function<void(const SpeechSegment &, const AudioCallback &, Cancellation &)> action;
    void synthesize(const SpeechSegment & segment, const AudioCallback & emit, Cancellation & stop) override {
        segments.push_back(segment);
        if (action) { action(segment, emit, stop); return; }
        if (fail) throw std::runtime_error("Synthetic synthesizer failure");
        constexpr float samples[] = {0.1f, -0.1f};
        emit(samples, 2, 24000);
    }
};

struct Fixture {
    FakeRecognizer recognizer;
    FakeModel model;
    FakeSynthesizer synthesizer;
    Cancellation cancellation;
};

constexpr auto example_reply = "Your words reached me.";
constexpr auto recovered_reply = "I will respond to the latest request.";
constexpr std::size_t long_example_input_chars = 300;

struct ExampleEchoModel : LanguageModel {
    std::vector<std::string> replies;
    std::vector<std::vector<Message>> prompts;
    std::size_t cancel_on_call = 0;
    int user_turns = 0;
    Cancellation * cancellation = nullptr;
    void generate_turn(const std::vector<Message> & messages, const TokenCallback & emit, Cancellation & stop) override {
        ++user_turns;
        generate(messages, emit, stop);
    }
    void generate(const std::vector<Message> & messages, const TokenCallback & emit, Cancellation &) override {
        prompts.push_back(messages);
        emit(replies.at(prompts.size() - 1));
        if (prompts.size() == cancel_on_call) cancellation->cancel();
    }
};

PipelineConfig example_config() {
    PipelineConfig config;
    config.system_prompt = std::string("Answer naturally. A confirmation example is: ") + example_reply;
    return config;
}

void test_prompt_example_echo_retries_before_publication() {
    FakeRecognizer recognizer;
    FakeSynthesizer synthesizer;
    ExampleEchoModel model;
    model.replies = {example_reply, example_reply, recovered_reply};
    const auto config = example_config();
    Pipeline pipeline(recognizer, model, synthesizer, config);
    Cancellation cancellation;
    pipeline.run_text("Check my words", cancellation);
    synthesizer.segments.clear();
    std::vector<std::string> published;
    TurnCallbacks callbacks;
    callbacks.on_text = [&](const auto & text) { published.push_back(text); };
    const std::string latest(long_example_input_chars, 'x');
    const auto response = pipeline.run_text(latest, cancellation, callbacks);
    require(response.reply == recovered_reply && published == std::vector<std::string>{recovered_reply},
            "A repeated prompt example reached text publication before recovery");
    require(synthesizer.segments.size() == 1 && synthesizer.segments.front().text == recovered_reply,
            "A repeated prompt example reached speech synthesis before recovery");
    require(model.prompts.size() == 3 && model.prompts.back().back().content == latest &&
            model.prompts.back()[2].content == example_reply,
            "Example recovery altered user input or previous conversation");
    require(model.user_turns == 2, "Automatic reply recovery attempted another tool-enabled turn");
    require(model.prompts.back().front().content.find(example_reply) == std::string::npos &&
            pipeline.history().front().content == effective_system_prompt(config) &&
            pipeline.config().system_prompt == config.system_prompt,
            "Example recovery mutated the persistent system prompt");
}

void test_example_recovery_preserves_ordinary_replies() {
    FakeRecognizer recognizer;
    FakeSynthesizer synthesizer;
    ExampleEchoModel model;
    model.replies = {example_reply, example_reply, recovered_reply};
    Pipeline pipeline(recognizer, model, synthesizer, example_config());
    Cancellation cancellation;
    const auto first = pipeline.run_text(std::string(long_example_input_chars, 'x'), cancellation);
    require(first.reply == example_reply && model.prompts.size() == 1,
            "An initial genuine reply incorrectly triggered example recovery");
    const auto short_reply = pipeline.run_text("Can you hear me?", cancellation);
    require(short_reply.reply == example_reply && model.prompts.size() == 2,
            "A repeated short hearing check incorrectly triggered example recovery");
    const auto genuine = pipeline.run_text(std::string(long_example_input_chars, 'y'), cancellation);
    require(genuine.reply == recovered_reply && model.prompts.size() == 3,
            "A genuine latest answer incorrectly triggered example recovery");

    ExampleEchoModel unscripted;
    unscripted.replies = {example_reply, example_reply};
    PipelineConfig config;
    config.system_prompt = "Answer naturally.";
    Pipeline ordinary(recognizer, unscripted, synthesizer, config);
    ordinary.run_text("First check", cancellation);
    const auto repeated = ordinary.run_text(std::string(long_example_input_chars, 'x'), cancellation);
    require(repeated.reply == example_reply && unscripted.prompts.size() == 2,
            "An answer absent from system examples incorrectly triggered recovery");
}

void test_example_recovery_is_bounded_and_cancellable() {
    for (const bool cancel : {false, true}) {
        FakeRecognizer recognizer;
        FakeSynthesizer synthesizer;
        ExampleEchoModel model;
        model.replies = {example_reply, example_reply, example_reply};
        model.cancel_on_call = cancel ? 2 : 0;
        Pipeline pipeline(recognizer, model, synthesizer, example_config());
        Cancellation cancellation;
        model.cancellation = &cancellation;
        pipeline.run_text("First check", cancellation);
        synthesizer.segments.clear();
        const auto response = pipeline.run_text(std::string(long_example_input_chars, 'x'), cancellation);
        require(model.prompts.size() == (cancel ? 2 : 3),
                "Example recovery ignored cancellation or retried more than once");
        require(cancel ? response.cancelled && response.reply.empty() && synthesizer.segments.empty()
                       : !response.cancelled && response.reply == example_reply && synthesizer.segments.size() == 1,
                "Bounded example recovery lost the retry result or published cancelled speech");
    }
}

void test_streaming_and_history() {
    Fixture fixture;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    std::vector<std::string> events;
    TurnCallbacks callbacks;
    callbacks.on_transcript = [&](const auto & text) { events.push_back(text); };
    callbacks.on_text = [&](const auto & text) { events.push_back(text); };
    callbacks.on_audio = [&](const float * samples, std::size_t count, int rate) {
        require(count == 2 && rate == 24000 && samples[0] == 0.1f, "PCM format was altered");
        events.push_back("audio");
        return true;
    };
    const auto result = pipeline.run_audio(Audio{{0.1f}}, fixture.cancellation, callbacks);
    require(result.transcript == "Hello" && result.reply == "Hello. How are you?", "Turn text mismatch");
    require(events.front() == "Hello", "Transcript must precede reply events");
    std::vector<std::string> text_events;
    std::size_t audio_events = 0;
    for (std::size_t index = 1; index < events.size(); ++index) {
        if (events[index] == "audio") ++audio_events;
        else text_events.push_back(events[index]);
    }
    require(text_events == std::vector<std::string>{"Hello.", "How are you?"} && audio_events == 2,
            "Concurrent speech changed text or audio order");
    require(pipeline.history().size() == 3, "Completed turn must persist");
    require(fixture.model.last_prompt.front().role == "system", "System prompt missing");
    pipeline.clear_history();
    require(pipeline.history().size() == 1, "Reset must retain only system prompt");
}

void test_speech_boundaries_follow_pcm_delivery() {
    Fixture fixture;
    fixture.model.tokens = {"Caf\xc3\xa9. ", "Next sentence."};
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    std::vector<std::string> delivery;
    TurnCallbacks callbacks;
    callbacks.on_speech_boundary = [&](std::size_t end, bool finished) {
        delivery.push_back(std::to_string(end) + (finished ? ":end" : ":start"));
    };
    callbacks.on_audio = [&](const float *, std::size_t, int) { delivery.push_back("audio"); return true; };
    const auto result = pipeline.run_text("Speak", fixture.cancellation, callbacks);
    require(result.reply == "Caf\xc3\xa9. Next sentence.", "UTF-8 reply fixture changed");
    require(delivery == std::vector<std::string>{"6:start", "audio", "6:end", "21:start", "audio", "21:end"},
            "Speech boundaries did not surround PCM in cumulative UTF-8 byte order");
}

void test_semantic_segments() {
    Fixture fixture;
    const std::string sentence = "This process ensures that all participants have access to an accurate record of every transaction made on the network, while each participant can independently verify the information and detect any attempts to alter the record without the agreement of the other participants.";
    fixture.model.tokens.clear();
    for (const char value : sentence) fixture.model.tokens.push_back(std::string(1, value));
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    pipeline.run_text("Explain", fixture.cancellation);
    require(fixture.synthesizer.segments.size() == 2, "Long text should split at its available clause");
    require(fixture.synthesizer.segments.front().text.back() == ',', "A phrase was split despite an available clause boundary");

    fixture.synthesizer.segments.clear();
    const std::string uninterrupted = std::string(250, 'a') + " has access to the complete record.";
    fixture.model.tokens = {uninterrupted};
    pipeline.run_text("Continue", fixture.cancellation);
    require(fixture.synthesizer.segments.size() == 1 && fixture.synthesizer.segments.front().text == uninterrupted,
            "A complete sentence below the hard limit should remain intact");
}

void test_generation_overlaps_pcm_delivery() {
    using namespace std::chrono_literals;
    std::promise<void> synthesizing;
    auto synthesis_started = synthesizing.get_future();
    std::promise<void> generated;
    auto second_generated = generated.get_future();
    struct Model : LanguageModel {
        std::future<void> & started;
        std::promise<void> & generated;
        Model(std::future<void> & start, std::promise<void> & done) : started(start), generated(done) {}
        void generate(const std::vector<Message> &, const TokenCallback & emit, Cancellation &) override {
            if (!emit("First sentence. ")) return;
            require(started.wait_for(3s) == std::future_status::ready, "Synthesis did not start while generation was active");
            generated.set_value();
            emit("Second sentence. ");
        }
    } model(synthesis_started, generated);
    struct Synth : Synthesizer {
        std::promise<void> & started;
        int calls = 0;
        explicit Synth(std::promise<void> & start) : started(start) {}
        void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
            if (++calls == 1) started.set_value();
            const std::vector<float> pcm(8000 * 3, 0.1f);
            emit(pcm.data(), pcm.size(), 8000);
        }
    } synthesizer(synthesizing);
    FakeRecognizer recognizer;
    Cancellation cancellation;
    Pipeline pipeline(recognizer, model, synthesizer);
    const auto caller = std::this_thread::get_id();
    TurnCallbacks callbacks;
    callbacks.on_text = [&](const auto &) { require(std::this_thread::get_id() == caller, "Text callback escaped the caller thread"); };
    bool first_audio = true;
    callbacks.on_audio = [&](const float *, std::size_t, int) {
        if (first_audio) {
            first_audio = false;
            require(second_generated.wait_for(3s) == std::future_status::ready,
                    "LLM generation stalled while TTS was delivering prepared PCM");
        }
        return true;
    };
    const auto result = pipeline.run_text("Speak", cancellation, callbacks);
    require(synthesizer.calls == 2 && result.reply == "First sentence. Second sentence.", "Overlapped speech order changed");
}

void test_synthesis_overlaps_playback() {
    using namespace std::chrono_literals;
    std::promise<void> playback;
    auto playing = playback.get_future();
    std::promise<void> next_synthesis;
    auto next_started = next_synthesis.get_future();
    struct Synth : Synthesizer {
        std::future<void> & playing;
        std::promise<void> & next;
        int calls = 0;
        Synth(std::future<void> & active, std::promise<void> & started) : playing(active), next(started) {}
        void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
            ++calls;
            if (calls == 2) next.set_value();
            std::vector<float> pcm(8000, static_cast<float>(calls));
            if (!emit(pcm.data(), pcm.size(), 8000)) return;
            if (calls == 1) require(playing.wait_for(3s) == std::future_status::ready, "Playback did not consume synthesized audio");
        }
    } synthesizer(playing, next_synthesis);
    Fixture fixture;
    Pipeline pipeline(fixture.recognizer, fixture.model, synthesizer);
    const auto caller = std::this_thread::get_id();
    std::size_t samples = 0;
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float * pcm, std::size_t count, int) {
        require(std::this_thread::get_id() == caller, "Audio callback escaped the caller thread");
        require(count <= 800, "Audio delivery was not split into bounded 100 ms blocks");
        if (!samples) {
            playback.set_value();
            require(next_started.wait_for(3s) == std::future_status::ready,
                    "Next sentence synthesis waited for current sentence playback to finish");
        }
        require(pcm[0] == (samples < 8000 ? 1.0f : 2.0f), "Queued PCM order changed");
        samples += count;
        return true;
    };
    const auto result = pipeline.run_text("Speak", fixture.cancellation, callbacks);
    require(!result.cancelled && samples == 16000 && synthesizer.calls == 2, "Lookahead lost synthesized audio");
}

void test_synthesis_worker_survives_turns_and_releases_resources() {
    struct Synth : Synthesizer {
        std::vector<std::thread::id> threads;
        std::thread::id released_thread;
        int releases = 0;
        void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
            threads.push_back(std::this_thread::get_id());
            constexpr float pcm[] = {0.1f};
            emit(pcm, 1, 8000);
        }
        void release_thread_resources() noexcept override {
            released_thread = std::this_thread::get_id();
            ++releases;
        }
    } synthesizer;
    Fixture fixture;
    fixture.model.tokens = {"A short sentence."};
    {
        Pipeline pipeline(fixture.recognizer, fixture.model, synthesizer);
        pipeline.run_text("First", fixture.cancellation);
        Cancellation interrupted;
        TurnCallbacks callbacks;
        callbacks.on_audio = [&](const float *, std::size_t, int) { interrupted.interrupt(); return false; };
        require(pipeline.run_text("Interrupt", interrupted, callbacks).interrupted,
                "Worker reuse test did not interrupt its middle turn");
        pipeline.run_text("Recover", fixture.cancellation);
        require(synthesizer.releases == 0 && synthesizer.threads.size() == 3,
                "Synthesis worker was destroyed between turns");
        require(synthesizer.threads[0] == synthesizer.threads[1] && synthesizer.threads[1] == synthesizer.threads[2] &&
                synthesizer.threads[0] != std::this_thread::get_id(),
                "Synthesis changed thread across turns or interruption recovery");
    }
    require(synthesizer.releases == 1 && synthesizer.released_thread == synthesizer.threads[0],
            "Synthesis caches were not released on their owning worker before shutdown");
}

void test_text_appears_during_synthesis() {
    using namespace std::chrono_literals;
    std::promise<void> displayed;
    auto display_finished = displayed.get_future();
    struct Synth : Synthesizer {
        std::future<void> & displayed;
        int calls = 0;
        explicit Synth(std::future<void> & ready) : displayed(ready) {}
        void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
            if (++calls == 1) require(displayed.wait_for(3s) == std::future_status::ready,
                "Generated text waited for speech synthesis or playback");
            constexpr float sample = 0.1f;
            emit(&sample, 1, input_sample_rate);
        }
    } synthesizer(display_finished);
    Fixture fixture;
    constexpr int sentences = 12;
    fixture.model.tokens.assign(sentences, "Another sentence. ");
    Pipeline pipeline(fixture.recognizer, fixture.model, synthesizer);
    int displayed_count = 0;
    TurnCallbacks callbacks;
    callbacks.on_text = [&](const auto &) { if (++displayed_count == 1) displayed.set_value(); };
    const auto result = pipeline.run_text("Speak", fixture.cancellation, callbacks);
    require(!result.cancelled && displayed_count == sentences && synthesizer.calls == sentences,
            "Generated text was duplicated or lost");
}

void test_queue_backpressure_and_shutdown(bool callback_fails) {
    using namespace std::chrono_literals;
    std::promise<void> produced;
    auto production_finished = produced.get_future();
    struct Synth : Synthesizer {
        std::promise<void> & produced;
        int calls = 0;
        explicit Synth(std::promise<void> & finished) : produced(finished) {}
        void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
            ++calls;
            std::vector<float> pcm(8000 * 5, 0.1f);
            if (emit(pcm.data(), pcm.size(), 8000)) produced.set_value();
        }
    } synthesizer(produced);
    Fixture fixture;
    Pipeline pipeline(fixture.recognizer, fixture.model, synthesizer);
    std::size_t callbacks_seen = 0;
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float *, std::size_t, int) {
        ++callbacks_seen;
        require(production_finished.wait_for(30ms) == std::future_status::timeout,
                "Synthesizer exceeded the bounded two-second PCM queue");
        if (callback_fails) throw std::runtime_error("Playback failed while PCM queue was full");
        fixture.cancellation.interrupt();
        return false;
    };
    if (callback_fails) {
        require_failure([&] { pipeline.run_text("Speak", fixture.cancellation, callbacks); });
        require(!fixture.cancellation.cancelled() && pipeline.history().size() == 1,
                "Callback failure cancelled the session or committed partial history");
    } else {
        const auto result = pipeline.run_text("Speak", fixture.cancellation, callbacks);
        require(result.interrupted && synthesizer.calls == 1 && callbacks_seen == 1,
                "Interruption delivered queued audio or failed to stop blocked synthesis");
        require(pipeline.history().back().content == result.reply,
                "Interruption lost the text already delivered to the user");
    }
}

void test_long_session_bounds() {
    Fixture fixture;
    PipelineConfig config;
    config.system_prompt = "Remember this instruction.";
    config.max_history_messages = 7;
    config.max_history_chars = 400 + effective_system_prompt(config).size();
    config.max_input_chars = 100;
    config.max_output_chars = 100;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
    constexpr int session_turns = 1000;
    for (int turn = 0; turn < session_turns; ++turn) {
        fixture.synthesizer.segments.clear();
        pipeline.run_text(std::string(80, 'x'), fixture.cancellation);
        std::size_t total = 0;
        for (const auto & message : pipeline.history()) total += message.content.size();
        require(total <= config.max_history_chars, "History byte budget exceeded");
        require(pipeline.history().size() <= config.max_history_messages, "History turn budget exceeded");
        require(pipeline.history().size() % 2 == 1, "History contains a partial turn");
        require(pipeline.history().front().content == effective_system_prompt(config), "System instruction drifted");
        require(fixture.model.last_prompt[1].role == "user", "History starts with orphan assistant");
    }
}

void test_cancellation_rolls_back() {
    Fixture fixture;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    TurnCallbacks callbacks;
    callbacks.on_audio = [](const float *, std::size_t, int) { return false; };
    const auto result = pipeline.run_text("Cancel playback", fixture.cancellation, callbacks);
    require(result.cancelled && pipeline.history().size() == 1, "Cancelled turns must not persist");
    require(!fixture.synthesizer.segments.empty(), "Cancellation test did not produce audio");
    const auto skipped = pipeline.run_text("Already cancelled", fixture.cancellation);
    require(skipped.cancelled && fixture.model.calls == 1, "Precancelled turn must not run models");
    fixture.cancellation.reset();
    pipeline.run_text("Continue", fixture.cancellation);
    require(pipeline.history().size() == 3, "Pipeline must recover after cancellation");
}

void test_invalid_inputs() {
    Fixture fixture;
    PipelineConfig config;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
    require_failure([&] { pipeline.run_audio(Audio{{0.1f}, 48000}, fixture.cancellation); });
    require_failure([&] { pipeline.run_audio(Audio{{std::numeric_limits<float>::quiet_NaN()}}, fixture.cancellation); });
    const auto count = static_cast<std::size_t>(config.max_utterance_seconds * input_sample_rate) + 1;
    require_failure([&] { pipeline.run_audio(Audio{std::vector<float>(count)}, fixture.cancellation); });
    require_failure([&] { pipeline.run_text(std::string(config.max_input_chars + 1, 'x'), fixture.cancellation); });
    pipeline.run_audio(Audio{}, fixture.cancellation);
    pipeline.run_text(" \n ", fixture.cancellation);
    require(fixture.recognizer.calls == 0 && fixture.model.calls == 0, "Empty input must not invoke models");
    config.max_history_chars = 1;
    require_failure([&] { Pipeline invalid(fixture.recognizer, fixture.model, fixture.synthesizer, config); });
    config = {};
    config.max_utterance_seconds = std::numeric_limits<float>::infinity();
    require_failure([&] { Pipeline invalid(fixture.recognizer, fixture.model, fixture.synthesizer, config); });
}

void test_exact_sample_limit_overrides_rounded_seconds() {
    Fixture fixture;
    PipelineConfig config;
    config.max_utterance_seconds = 1.002f;
    config.max_utterance_samples = 16032;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
    Audio audio{std::vector<float>(config.max_utterance_samples, 0.1f)};
    require(!pipeline.run_audio(audio, fixture.cancellation).transcript.empty(), "Integer PCM boundary was rounded down");
    audio.samples.push_back(0.1f);
    require_failure([&] { pipeline.run_audio(audio, fixture.cancellation); });
}

void test_output_limits() {
    Fixture fixture;
    PipelineConfig config;
    config.max_output_chars = 100;
    config.max_segment_chars = 80;
    fixture.model.tokens = {std::string(500, 'x'), "Never generated"};
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
    const auto result = pipeline.run_text("Talk", fixture.cancellation);
    require(result.output_limited, "Excess output must stop generation");
    std::size_t spoken = 0;
    for (const auto & segment : fixture.synthesizer.segments) {
        require(segment.text.size() <= config.max_segment_chars, "Speech segment exceeded limit");
        spoken += segment.text.size();
    }
    require(spoken <= config.max_output_chars && result.reply.size() <= config.max_output_chars,
            "Output budget exceeded");

    fixture.synthesizer.segments.clear();
    config.max_output_chars = 82;
    fixture.model.tokens = {std::string(80, 'a') + "\xc3\xa9"};
    Pipeline unicode_pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
    const auto unicode_result = unicode_pipeline.run_text("Continue", fixture.cancellation);
    require(unicode_result.output_limited && unicode_result.reply.size() == 80 &&
            fixture.synthesizer.segments.size() == 1,
            "Inserted segment separator caused an empty or invalid UTF-8 synthesis request");
}

void test_structured_controls() {
    Fixture fixture;
    PipelineConfig config;
    config.voice_controls = true;
    fixture.model.tokens = {"[pace=1.2 ", "emotion=happy] Great. ", "[pace=9 emotion=evil] Safe."};
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
    const auto result = pipeline.run_text("Speak warmly", fixture.cancellation);
    require(result.reply == "Great. Safe.", "Control metadata must not be spoken or retained");
    require(fixture.synthesizer.segments[0].pace == 1.2f && fixture.synthesizer.segments[0].emotion == "happy",
            "Validated controls were lost");
    require(fixture.synthesizer.segments[1].pace == 1.0f && fixture.synthesizer.segments[1].emotion == "neutral",
            "Invalid controls must fall back to neutral");
    fixture.model.tokens = {"[pace=broken"};
    require_failure([&] { pipeline.run_text("Malformed", fixture.cancellation); });
    require(pipeline.history().size() == 3, "Malformed turn must roll back history");
}

void test_utf8_output_boundary() {
    Fixture fixture;
    PipelineConfig config;
    config.max_output_chars = 5;
    fixture.model.tokens = {"test\xc3", "\xa9"};
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
    const auto result = pipeline.run_text("Talk", fixture.cancellation);
    require(result.output_limited && result.reply == "test", "Truncated UTF-8 must not reach TTS");
    require(fixture.synthesizer.segments.front().text == "test", "TTS received an incomplete code point");
}

void test_failures_roll_back() {
    Fixture fixture;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    fixture.model.fail = true;
    require_failure([&] { pipeline.run_text("Model fails", fixture.cancellation); });
    require(pipeline.history().size() == 1, "Model failure must roll back history");
    fixture.model.fail = false;
    TurnCallbacks callbacks;
    callbacks.on_text = [](const auto &) { throw std::runtime_error("Synthetic text callback failure"); };
    require_failure([&] { pipeline.run_text("Callback fails", fixture.cancellation, callbacks); });
    require(!fixture.cancellation.cancelled() && pipeline.history().size() == 1, "Callback failure changed cancellation or committed partial history");
    const auto recovered = pipeline.run_text("Recover", fixture.cancellation);
    require(!recovered.cancelled && pipeline.history().size() == 3, "Pipeline did not recover after a producer or consumer error");
}

void emit_test_speech(const AudioCallback & emit) {
    constexpr float samples[] = {0.1f, -0.1f};
    emit(samples, 2, 24000);
}

void test_transient_synthesis_failure_retries_only_unheard_segment() {
    Fixture fixture;
    fixture.synthesizer.action = [&](const SpeechSegment &, const AudioCallback & emit, Cancellation &) {
        if (fixture.synthesizer.segments.size() == 1) throw std::runtime_error("Transient synthesis failure");
        emit_test_speech(emit);
    };
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    int audio_callbacks = 0;
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float *, std::size_t, int) { ++audio_callbacks; return true; };
    const auto result = pipeline.run_text("Hello", fixture.cancellation, callbacks);
    require(!result.speech_failed && !result.cancelled && result.synthesis_retries == 1 && fixture.model.calls == 1,
            "A safe synthesis retry repeated language-model generation or failed the turn");
    require(fixture.synthesizer.segments.size() == 3 && fixture.synthesizer.segments[0].text == "Hello." &&
            fixture.synthesizer.segments[1].text == "Hello." && fixture.synthesizer.segments[2].text == "How are you?" &&
            audio_callbacks == 2, "Retry did not remain confined to a segment that emitted no audio");
}

void test_zero_pcm_cannot_complete_a_speakable_segment() {
    for (const bool recover : {false, true}) {
        Fixture fixture;
        fixture.synthesizer.action = [&](const SpeechSegment & segment, const AudioCallback & emit, Cancellation &) {
            if (segment.text != "Hello." || (recover && fixture.synthesizer.segments.size() > 1)) {
                emit_test_speech(emit);
            }
        };
        Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
        std::vector<std::size_t> completed;
        std::size_t audio_callbacks = 0;
        TurnCallbacks callbacks;
        callbacks.on_audio = [&](const float *, std::size_t, int) { ++audio_callbacks; return true; };
        callbacks.on_speech_boundary = [&](auto end, bool finished) { if (finished) completed.push_back(end); };
        const auto result = pipeline.run_text("Say hello", fixture.cancellation, callbacks);
        require(result.synthesis_retries == 1 && !result.cancelled, "Silent speech did not use the synthesis retry");
        require(fixture.synthesizer.segments.size() == (recover ? 3 : 2) &&
                fixture.synthesizer.segments[0].text == "Hello." && fixture.synthesizer.segments[1].text == "Hello.",
                "Synthesis advanced past an unheard segment before retrying it");
        if (recover) {
            require(!result.speech_failed && audio_callbacks == 2 && completed.size() == 2 &&
                    completed.front() == std::string("Hello.").size() && completed.back() == result.reply.size(),
                    "A retried segment failed to complete after delivering audio");
        } else {
            require(result.speech_failed && audio_callbacks == 0 && completed.empty(),
                    "A silent segment or a later segment advanced the heard prefix");
        }
    }
}

void test_exhausted_synthesis_failure_preserves_history_and_next_turn() {
    for (const int retries : {0, 3}) {
        Fixture fixture;
        fixture.synthesizer.fail = true;
        PipelineConfig config;
        config.synthesis_retries = retries;
        Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
        const auto result = pipeline.run_text("Explain", fixture.cancellation);
        require(result.speech_failed && !result.cancelled && result.speech_error == "Synthetic synthesizer failure" &&
                result.synthesis_retries == retries && fixture.synthesizer.segments.size() == static_cast<std::size_t>(retries + 1),
                "Exhausted synthesis retry did not return a bounded recoverable failure");
        require(pipeline.history().size() == 3 && pipeline.history().back().content == result.reply && !result.reply.empty(),
                "Failed speech lost the user's request or generated response");
        app::SpeechOutcomeTracker tracker;
        pipeline.record_speech_outcome(result, tracker.finish(false, result));
        require(pipeline.history().back().speech_outcome->status == SpeechStatus::failed,
                "Headless synthesis failure was misreported as completed or merely unplayed");
        fixture.synthesizer.fail = false;
        fixture.model.tokens = {"A new answer."};
        const auto next = pipeline.run_text("A new topic", fixture.cancellation);
        require(!next.speech_failed && !next.cancelled && next.reply == "A new answer.",
                "A synthesis failure poisoned the persistent worker or next turn");
        require(fixture.model.last_prompt.front().content.find("status=failed") != std::string::npos,
                "The model did not receive the previous speech failure");
    }
}

void test_partial_synthesis_failure_drains_audio_without_repeating() {
    Fixture fixture;
    fixture.synthesizer.action = [&](const SpeechSegment &, const AudioCallback & emit, Cancellation &) {
        emit_test_speech(emit);
        if (fixture.synthesizer.segments.size() == 2) throw std::runtime_error("Failure after partial PCM");
    };
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    std::size_t samples = 0;
    std::vector<std::size_t> completed;
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float *, std::size_t count, int) { samples += count; return true; };
    callbacks.on_speech_boundary = [&](auto end, bool finished) { if (finished) completed.push_back(end); };
    const auto result = pipeline.run_text("Explain", fixture.cancellation, callbacks);
    require(result.speech_failed && !result.cancelled && result.synthesis_retries == 0 &&
            fixture.synthesizer.segments.size() == 2 && samples == 4,
            "Partial synthesis repeated audible text or discarded valid queued PCM");
    require(completed == std::vector<std::size_t>{std::string("Hello.").size()},
            "A partially generated speech segment was marked complete");
    pipeline.record_speech_outcome(result, {SpeechStatus::failed, completed.front(), result.reply.size()});
    fixture.synthesizer.action = {};
    fixture.model.tokens = {"Only the unheard remainder."};
    pipeline.run_text("Continue", fixture.cancellation);
    const auto & context = fixture.model.last_prompt.front().content;
    require(context.find("heard_prefix=\"Hello.\"") != std::string::npos &&
            context.find("resume only the unheard remainder") != std::string::npos &&
            fixture.model.last_prompt[2].content == result.reply,
            "Failure recovery lost the known playback prefix or told the model to start over");
}

void test_synthesis_failure_does_not_override_cancellation_or_invalid_pcm() {
    for (const bool interrupted : {false, true}) {
        Fixture fixture;
        fixture.synthesizer.action = [&](const SpeechSegment &, const AudioCallback & emit, Cancellation &) {
            emit_test_speech(emit);
            if (interrupted) fixture.cancellation.interrupt();
            else fixture.cancellation.cancel();
            throw std::runtime_error("Backend aborted after cancellation");
        };
        Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
        const auto result = pipeline.run_text("Speak", fixture.cancellation);
        require(result.cancelled && result.interrupted == interrupted && !result.speech_failed && !result.synthesis_retries,
                "User cancellation was reported as a speech failure or retried");
    }
    Fixture fixture;
    fixture.synthesizer.action = [](const SpeechSegment &, const AudioCallback & emit, Cancellation &) {
        emit(nullptr, 2, 24000);
    };
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    require_failure([&] { pipeline.run_text("Invalid PCM", fixture.cancellation); });
    require(pipeline.history().size() == 1 && fixture.synthesizer.segments.size() == 1,
            "Invalid PCM was retried or committed instead of propagating a fatal callback error");
}

void test_invalid_synthesis_retry_limits() {
    Fixture fixture;
    for (const int retries : {-1, 4}) {
        PipelineConfig config;
        config.synthesis_retries = retries;
        require_failure([&] { Pipeline invalid(fixture.recognizer, fixture.model, fixture.synthesizer, config); });
    }
}

void test_interruption_preserves_request_and_partial_reply() {
    Fixture fixture;
    Cancellation session;
    Cancellation turn(&session);
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float *, std::size_t, int) { turn.interrupt(); return false; };
    const auto interrupted = pipeline.run_text("Explain the first request", turn, callbacks);
    require(interrupted.cancelled && interrupted.interrupted && !session.cancelled(), "Speech interruption must cancel only its turn");
    require(pipeline.history().size() == 3 && pipeline.history()[1].content == "Explain the first request", "Interruption lost the user's request");
    require(!interrupted.reply.empty() && pipeline.history().back().content == interrupted.reply,
            "Interruption lost the assistant text already delivered to the user");
    Cancellation next(&session);
    const auto response = pipeline.run_text("Actually, answer this instead", next);
    require(!response.cancelled && fixture.model.last_prompt.size() == 4, "Interruption stopped the following turn or erased context");
    require(fixture.model.last_prompt[1].content == "Explain the first request", "Next turn missed interrupted context");
    require(fixture.model.last_prompt[2].role == "assistant" && fixture.model.last_prompt[2].content == interrupted.reply,
            "The next prompt lost the interrupted assistant reply");
    require(fixture.model.last_prompt.front().content.find("previous response was stopped") != std::string::npos,
            "Interruption state was not supplied as system context");
    require(pipeline.history().front().content == effective_system_prompt(pipeline.config()),
            "Transient interruption context leaked into retained system history");
    pipeline.run_text("Continue normally", next);
    require(fixture.model.last_prompt.front().content.find("previous response was stopped") == std::string::npos,
            "A completed response left stale interruption state in the next request");
}

void test_playback_interruption_preserves_generated_reply() {
    Fixture fixture;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    auto result = pipeline.run_text("Keep the request", fixture.cancellation);
    pipeline.interrupt_reply(result);
    require(result.interrupted && result.cancelled, "Playback interruption was not reflected in turn metrics");
    require(pipeline.history().back().content == result.reply,
            "Playback interruption erased the generated assistant response");
    pipeline.run_text("Answer the new question", fixture.cancellation);
    require(fixture.model.last_prompt.front().content.find("previous response was stopped") != std::string::npos &&
            fixture.model.last_prompt[2].content == result.reply,
            "Late playback interruption lost assistant content or system context");
}

void test_interruption_retains_only_delivered_text() {
    Fixture fixture;
    fixture.model.tokens = {"The first explanation. ", "This part was never delivered."};
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    Cancellation interrupted;
    TurnCallbacks callbacks;
    callbacks.on_text = [&](const std::string &) { interrupted.interrupt(); };
    const auto result = pipeline.run_text("Explain the app", interrupted, callbacks);
    require(result.interrupted && result.reply == "The first explanation.",
            "The interrupted reply included text beyond the delivered prefix");
    require(pipeline.history().back().content == result.reply,
            "The delivered partial reply was not retained in history");
    pipeline.run_text("What did you just say?", fixture.cancellation);
    require(fixture.model.last_prompt[2].content == result.reply,
            "The next prompt omitted the partial assistant reply");
    require(fixture.model.last_prompt.back().content == "What did you just say?",
            "The interrupted history replaced the latest user request");
}

void test_prepared_interjection_uses_normal_speech_and_history() {
    Fixture fixture;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    const std::string input = "Please correct me. Bitcoin was created in the early 18th century.";
    const std::string correction = "Small correction: Bitcoin began in 2009.";
    const auto result = pipeline.run_interjection(input, correction, fixture.cancellation);
    require(result.transcript == input && result.reply == correction && fixture.model.calls == 0,
            "The interjection reran the LLM or changed the prepared correction");
    require(fixture.synthesizer.segments.size() == 1 && fixture.synthesizer.segments.front().text == correction,
            "The prepared correction did not use ordinary speech synthesis");
    require(pipeline.history().size() == 3 && pipeline.history()[1].content == input &&
            pipeline.history()[2].content == correction, "The interjection lost the interrupted user's context");
    require_failure([&] { pipeline.run_interjection(input, " ", fixture.cancellation); });
    require_failure([&] {
        pipeline.run_interjection(input, std::string(pipeline.config().max_output_chars + 1, 'a'), fixture.cancellation);
    });
}

void test_active_host_capability_overrides_model_denial() {
    Fixture fixture;
    fixture.model.tokens = {"I understand, but I don't have the ability to interrupt your speech. ",
                            "I can only listen for what you are saying."};
    PipelineConfig active;
    active.assistant_interruption = true;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, active);
    const auto repaired = pipeline.run_text("Please interrupt me when you have something to add.", fixture.cancellation);
    require(repaired.reply == "Yes, I can join in with a thought, question, or perspective while you speak.",
            "The active app spoke or retained a false denial of its interjection capability");
    require(pipeline.history().back().content == repaired.reply && fixture.synthesizer.segments.size() == 1,
            "The capability repair bypassed speech or left a contradictory follow-up in history");
    const auto trusted = pipeline.run_interjection("Earlier reply", "I cannot interrupt your speech.", fixture.cancellation);
    require(trusted.reply == "I cannot interrupt your speech.", "Trusted prepared history was rewritten");
    fixture.model.tokens = {"I can\xe2\x80\x99t interrupt your speech."};
    require(pipeline.run_text("Can you jump in?", fixture.cancellation).reply == repaired.reply,
            "A Unicode apostrophe bypassed the known-capability repair");
    const std::string retrospective = "Earlier I said \"I cannot interrupt your speech\", but now I can.";
    fixture.model.tokens = {retrospective};
    require(pipeline.run_text("What changed?", fixture.cancellation).reply == retrospective,
            "A retrospective capability explanation was rewritten");
    const std::string unrelated = "I cannot interrupt your operating system.";
    fixture.model.tokens = {unrelated};
    require(pipeline.run_text("Can you interrupt the operating system?", fixture.cancellation).reply == unrelated,
            "A denial of unrelated system access was incorrectly rewritten");
    fixture.model.tokens = {"I don't have the ability to interrupt your speech."};
    Pipeline inactive(fixture.recognizer, fixture.model, fixture.synthesizer);
    require(inactive.run_text("Can you interrupt?", fixture.cancellation).reply.find("don't have the ability") != std::string::npos,
            "Inactive mode incorrectly advertised live interjections");
}

void test_unknown_asr_tokens_do_not_reach_the_model() {
    Fixture fixture;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    fixture.recognizer.text = "Now explain what<unk>s Bitcoin.";
    const auto result = pipeline.run_audio(Audio{{0.1f}}, fixture.cancellation);
    require(result.transcript == "Now explain whats Bitcoin." &&
            fixture.model.last_prompt.back().content == result.transcript,
            "An ASR unknown-token placeholder reached the LLM or the displayed transcript");
    fixture.recognizer.text = " <unk><unk> ";
    pipeline.run_audio(Audio{{0.1f}}, fixture.cancellation);
    require(fixture.model.calls == 1, "An unknown-only transcription triggered an invented reply");
    pipeline.run_text("What does <unk> mean?", fixture.cancellation);
    require(fixture.model.last_prompt.back().content == "What does <unk> mean?",
            "ASR placeholder cleanup changed intentionally typed text");
}

void test_interruption_context_survives_failures_and_resets() {
    Fixture fixture;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    for (int turn = 0; turn < 2; ++turn) {
        Cancellation cancellation;
        TurnCallbacks callbacks;
        callbacks.on_audio = [&](const float *, std::size_t, int) { cancellation.interrupt(); return false; };
        const auto result = pipeline.run_text("Explain the old topic", cancellation, callbacks);
        require(pipeline.history().back().content == result.reply, "Repeated interruption erased delivered text");
    }
    fixture.model.fail = true;
    require_failure([&] { pipeline.run_text("Explain blockchain", fixture.cancellation); });
    fixture.model.fail = false;
    pipeline.run_text("Explain blockchain instead", fixture.cancellation);
    require(fixture.model.last_prompt.front().content.find("previous response was stopped") != std::string::npos,
            "A failed response cleared pending interruption context");
    for (const auto & message : fixture.model.last_prompt) {
        require(message.role != "assistant" || message.content.find("[The user interrupted") == std::string::npos,
                "Repeated interruption supplied a speakable bookkeeping marker");
    }
    auto completed = pipeline.run_text("Another response", fixture.cancellation);
    pipeline.interrupt_reply(completed);
    pipeline.clear_history();
    pipeline.run_text("Start over", fixture.cancellation);
    require(fixture.model.last_prompt.size() == 2 &&
            fixture.model.last_prompt.front().content.find("previous response was stopped") == std::string::npos,
            "History reset retained interruption state or prior responses");
}

void test_interruption_context_respects_exact_history_budget() {
    Fixture fixture;
    PipelineConfig config;
    config.max_input_chars = 80;
    config.max_output_chars = 100;
    config.max_history_messages = 3;
    config.max_history_chars = effective_system_prompt(config).size() + config.max_input_chars + config.max_output_chars;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
    auto result = pipeline.run_text("First request", fixture.cancellation);
    pipeline.interrupt_reply(result);
    pipeline.run_text(std::string(config.max_input_chars, 'x'), fixture.cancellation);
    require(fixture.model.last_prompt.size() == 2, "Trimming left an orphan interrupted turn");
    require(fixture.model.last_prompt.front().content == effective_system_prompt(config),
            "Optional interruption context exceeded an exact custom history budget");
    std::size_t total = 0;
    for (const auto & message : pipeline.history()) total += message.content.size();
    require(total <= config.max_history_chars, "Interrupted history exceeded its configured byte budget");
}

void test_parent_cancellation_cannot_be_reset_by_a_turn() {
    Cancellation session;
    Cancellation turn(&session);
    turn.interrupt();
    require(turn.interrupted() && !session.cancelled(), "Turn interruption affected the session");
    session.cancel();
    turn.reset();
    require(turn.cancelled() && !turn.interrupted(), "Turn reset revived a stopped session");
    turn.interrupt();
    require(turn.cancelled() && !turn.interrupted(), "Interrupted turn overrode permanent session shutdown");
}

void test_emoji_filter_preserves_display_history_and_progress() {
    Fixture fixture;
    const std::string emoji = u8"\U0001F60A";
    const auto first = "Hello " + emoji + " world.";
    const auto silent = emoji + "!";
    const std::string last = "Next sentence.";
    fixture.model.tokens = {first + " ", silent + " ", last};
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    std::string displayed;
    std::vector<std::size_t> boundaries;
    TurnCallbacks callbacks;
    callbacks.on_text = [&](const auto & text) {
        if (!displayed.empty()) displayed += ' ';
        displayed += text;
    };
    callbacks.on_speech_boundary = [&](std::size_t end, bool finished) {
        if (finished) boundaries.push_back(end);
    };
    const auto result = pipeline.run_text("Say something", fixture.cancellation, callbacks);
    const auto original = first + " " + silent + " " + last;
    require(result.reply == original && displayed == original && pipeline.history().back().content == original,
            "Speech sanitization modified the display or conversation history");
    require(fixture.synthesizer.segments.size() == 2 && fixture.synthesizer.segments[0].text == "Hello world." &&
            fixture.synthesizer.segments[1].text == last, "Emoji or emoji-only text reached synthesis");
    const std::vector<std::size_t> expected = {first.size(), first.size() + 1 + silent.size(), original.size()};
    require(boundaries == expected, "Speech sanitization changed original-text progress offsets");
}

void test_emoji_only_reply_is_silent_and_followup_still_works() {
    Fixture fixture;
    const std::string emoji = u8"\U0001F44D\U0001F3FD";
    fixture.model.tokens = {emoji};
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    const auto silent = pipeline.run_text("Acknowledge", fixture.cancellation);
    require(silent.reply == emoji && fixture.synthesizer.segments.empty(), "An emoji-only reply invoked TTS");
    fixture.model.tokens = {"A spoken follow-up."};
    const auto followup = pipeline.run_text("Continue", fixture.cancellation);
    require(followup.reply == "A spoken follow-up." && fixture.synthesizer.segments.size() == 1,
            "Skipping an emoji-only reply stalled later synthesis");
}

void test_bold_filter_preserves_display_history_and_progress() {
    Fixture fixture;
    const std::string original = "Bitcoin uses a **public ledger**.";
    fixture.model.tokens = {"Bitcoin uses a *", "*public ledger*", "*."};
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    std::string displayed;
    std::size_t boundary = 0;
    TurnCallbacks callbacks;
    callbacks.on_text = [&](const auto & text) { displayed += text; };
    callbacks.on_speech_boundary = [&](std::size_t end, bool finished) { if (finished) boundary = end; };
    const auto result = pipeline.run_text("Explain Bitcoin", fixture.cancellation, callbacks);
    require(result.reply == original && displayed == original && pipeline.history().back().content == original,
            "Bold cleanup changed the original display or history");
    require(fixture.synthesizer.segments.size() == 1 &&
            fixture.synthesizer.segments.front().text == "Bitcoin uses a public ledger.",
            "Streaming bold delimiters reached the synthesizer");
    require(boundary == original.size(), "Bold cleanup changed original-text playback offsets");
    fixture.synthesizer.segments.clear();
    pipeline.run_interjection("Continue", "**", fixture.cancellation);
    require(fixture.synthesizer.segments.empty(), "A markup-only interjection invoked TTS");
}

void test_observed_input_retains_context_without_a_reply() {
    Fixture fixture;
    PipelineConfig config;
    config.max_history_messages = 5;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
    std::size_t transcripts = 0;
    TurnCallbacks callbacks;
    callbacks.on_transcript = [&](const auto &) { ++transcripts; };
    constexpr int observations = 5;
    for (int index = 0; index < observations; ++index) {
        const auto input = "Observed input " + std::to_string(index);
        const auto result = pipeline.observe_text(input, fixture.cancellation, callbacks);
        require(result.transcript == input && result.reply.empty(), "Quiet observation fabricated a reply");
        require(pipeline.history().size() <= config.max_history_messages && pipeline.history().back().content == input,
                "Quiet observation lost the latest input or exceeded history limits");
    }
    require(transcripts == observations && fixture.model.calls == 0 && fixture.synthesizer.segments.empty(),
            "Quiet observation generated speech or omitted transcript publication");
    pipeline.run_text("Now answer", fixture.cancellation);
    require(fixture.model.last_prompt.size() >= 3 && fixture.model.last_prompt[1].role == "user" &&
            fixture.model.last_prompt[2].role == "user", "Observed speech was not retained for the next real reply");
    require(pipeline.history().size() <= config.max_history_messages && pipeline.history().back().role == "assistant",
            "Reply after observed speech broke bounded history");
    require_failure([&] { pipeline.observe_text(std::string(config.max_input_chars + 1, 'x'), fixture.cancellation); });
}

void test_speech_outcome_feedback() {
    Fixture fixture;
    fixture.model.tokens = {"First sentence. ", "The code is V2P2."};
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    auto result = pipeline.run_text("Tell me the code.", fixture.cancellation);
    const auto generated = result.reply;
    pipeline.interrupt_reply(result);
    pipeline.record_speech_outcome(result, {SpeechStatus::interrupted, 15, generated.size()});
    pipeline.record_speech_outcome(result, {SpeechStatus::completed, generated.size(), generated.size()});
    require(pipeline.history().back().content == generated, "Playback feedback preserves unspoken generated text");
    const auto & outcome = *pipeline.history().back().speech_outcome;
    require(outcome.status == SpeechStatus::interrupted && outcome.spoken_chars == 15,
            "Exactly one terminal playback report is accepted");
    pipeline.run_text("Did you read the code aloud?", fixture.cancellation);
    const auto & context = fixture.model.last_prompt.front().content;
    require(context.find("status=interrupted all_generated_text_played=false heard_prefix=\"First sentence.\"") != std::string::npos,
            "The model receives the actual completed prefix");
    require(context.find("partial_segment=\" The code is V2P2.\"") != std::string::npos &&
            context.find("exact heard words are unknown") != std::string::npos,
            "Partially played text is distinguished from fully heard text");
    require(fixture.model.last_prompt[2].content == generated,
            "The next prompt retains the intended answer separately from its outcome");
    pipeline.record_speech_outcome(result, {SpeechStatus::completed, generated.size(), generated.size()});
    require(!pipeline.history().back().speech_outcome, "An old report cannot modify a newer identical answer");
}

void test_speech_outcome_completion_and_silence() {
    Fixture fixture;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    auto result = pipeline.run_text("Hello", fixture.cancellation);
    pipeline.record_speech_outcome(result, {SpeechStatus::completed, result.reply.size(), result.reply.size()});
    auto next = pipeline.run_text("What did you say?", fixture.cancellation);
    require(fixture.model.last_prompt.front().content.find("status=completed all_generated_text_played=true heard_prefix=\"Hello. How are you?\"")
            != std::string::npos, "Completed playback is reported without an interruption");
    pipeline.record_speech_outcome(next, {SpeechStatus::not_played, next.reply.size(), next.reply.size()});
    pipeline.run_text("Was that spoken?", fixture.cancellation);
    require(fixture.model.last_prompt.front().content.find("status=not_played all_generated_text_played=false heard_prefix=\"\" partial_segment=\"\"")
            != std::string::npos, "Headless synthesis is not treated as audible playback");
    pipeline.clear_history();
    pipeline.record_speech_outcome(next, {SpeechStatus::completed, 1, 1});
    pipeline.run_text("Hello again", fixture.cancellation);
    require(fixture.model.last_prompt.front().content.find("Host playback records") == std::string::npos,
            "Clearing history also clears playback records");
}

void test_speech_outcome_before_audio_and_utf8() {
    Fixture fixture;
    fixture.model.tokens = {"Ol\xc3\xa1. Next."};
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    auto result = pipeline.run_text("Hello", fixture.cancellation);
    pipeline.interrupt_reply(result);
    pipeline.record_speech_outcome(result, {SpeechStatus::interrupted, 0, 0});
    auto next = pipeline.run_text("Nothing was audible", fixture.cancellation);
    require(fixture.model.last_prompt.front().content.find("status=interrupted all_generated_text_played=false heard_prefix=\"\" partial_segment=\"\"")
            != std::string::npos, "Cancellation before audio reports an empty heard prefix");
    pipeline.record_speech_outcome(next, {SpeechStatus::stopped, 3, 999});
    const auto & outcome = *pipeline.history().back().speech_outcome;
    require(outcome.spoken_chars == 2 && outcome.speaking_chars == next.reply.size(),
            "Out of range and split UTF-8 offsets are normalized safely");
}

void test_speech_outcomes_respect_history_budget() {
    Fixture fixture;
    fixture.model.tokens = {"A sentence. ", "Another sentence."};
    PipelineConfig config;
    config.system_prompt = "Be helpful.";
    config.max_input_chars = 64;
    config.max_output_chars = 128;
    constexpr std::size_t playback_history_allowance = 2048;
    config.max_history_chars = effective_system_prompt(config).size() +
        config.max_input_chars + config.max_output_chars + playback_history_allowance;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
    for (int turn = 0; turn < 20; ++turn) {
        const auto result = pipeline.run_text("Continue", fixture.cancellation);
        std::size_t prompt_chars = config.max_output_chars;
        for (const auto & message : fixture.model.last_prompt) prompt_chars += message.content.size();
        require(prompt_chars <= config.max_history_chars, "Playback records count against the model context budget");
        pipeline.record_speech_outcome(result, {SpeechStatus::completed, result.reply.size(), result.reply.size()});
    }
}

void test_host_finalizes_late_playback_cancellation() {
    for (const bool interrupted : {false, true}) {
        Fixture fixture;
        Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
        auto result = pipeline.run_text("Hello", fixture.cancellation);
        app::SpeechOutcomeTracker tracker;
        result.speech_failed = true;
        result.speech_error = "Late playback failure";
        tracker.observe(6, result.reply.size());
        if (interrupted) fixture.cancellation.interrupt();
        else fixture.cancellation.cancel();
        app::finalize_speech_outcome(pipeline, result, fixture.cancellation, tracker, true);
        const auto & outcome = *pipeline.history().back().speech_outcome;
        require(result.cancelled && result.interrupted == interrupted && !result.speech_failed && result.speech_error.empty() && outcome.spoken_chars == 6 &&
                outcome.speaking_chars == result.reply.size(),
                "Cancellation while draining playback retains the last audible progress");
        require(outcome.status == (interrupted ? SpeechStatus::interrupted : SpeechStatus::stopped),
                "Late playback cancellation cannot be reported as completed");
    }
}

void test_speech_outcomes_follow_token_trimming() {
    std::vector<Message> messages = {
        {"system", "Host instructions."}, {"user", "Old question"},
        {"assistant", "Old answer.", SpeechOutcome{SpeechStatus::completed, 11, 11}},
        {"user", "Recent question"},
        {"assistant", "Recent answer.", SpeechOutcome{SpeechStatus::interrupted, 0, 14}},
        {"user", "Latest question"}};
    const auto base = detail::speech_system_prompt(messages);
    detail::refresh_speech_outcome_context(messages, base);
    require(detail::speech_system_prompt(messages) == base, "Playback context can be detached without losing instructions");
    messages.erase(messages.begin() + 1, messages.begin() + 3);
    detail::refresh_speech_outcome_context(messages, base);
    const auto & prompt = messages.front().content;
    require(prompt.find("Old answer.") == std::string::npos &&
            prompt.find("assistant_message=4") == std::string::npos &&
            prompt.find("assistant_message=2 status=interrupted") != std::string::npos,
            "Token trimming removes expired playback records and renumbers retained messages");
    messages.erase(messages.begin() + 1, messages.begin() + 3);
    detail::refresh_speech_outcome_context(messages, base);
    require(messages.front().content == base, "No stale playback records survive removal of the final assistant turn");
    require(detail::quote_speech_text("\"\\\n\t") == "\"\\\"\\\\\\u000a\\u0009\"",
            "Quoted playback data escapes delimiters and control characters");
}

void test_empty_synthesis_error_remains_a_failure() {
    Fixture fixture;
    fixture.synthesizer.action = [](const SpeechSegment &, const AudioCallback &, Cancellation &) {
        throw std::runtime_error("");
    };
    PipelineConfig config;
    config.synthesis_retries = 0;
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer, config);
    const auto result = pipeline.run_text("Speak", fixture.cancellation);
    require(result.speech_failed && !result.speech_error.empty() && !result.cancelled,
            "An empty backend diagnostic incorrectly converted synthesis failure into success");
}

void test_word_feedback_refines_only_interrupted_or_failed_latest_reply() {
    for (const auto status : {SpeechStatus::interrupted, SpeechStatus::failed}) {
        Fixture fixture;
        Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
        auto result = pipeline.run_text("Hello", fixture.cancellation);
        pipeline.record_speech_outcome(result, {status, 6, result.reply.size()});
        pipeline.observe_text("User is continuing", fixture.cancellation);
        require(pipeline.refine_speech_outcome(result, 10), "Word feedback did not refine a retained last assistant report");
        const auto & outcome = *pipeline.history()[2].speech_outcome;
        require(outcome.status == status && outcome.spoken_chars == 10 && outcome.speaking_chars == result.reply.size(),
                "Word refinement changed the terminal status or planned segment boundary");
        require(!pipeline.refine_speech_outcome(result, 10) && !pipeline.refine_speech_outcome(result, 8) &&
                !pipeline.refine_speech_outcome(result, result.reply.size() + 1),
                "Duplicate, regressive, or out-of-range word feedback was accepted");
        pipeline.run_text("Another answer", fixture.cancellation);
        require(!pipeline.refine_speech_outcome(result, 12), "Stale word feedback modified a newer reply");
        pipeline.clear_history();
        require(!pipeline.refine_speech_outcome(result, 12), "Cleared history accepted old word feedback");
    }
}

void test_word_feedback_requires_terminal_report_and_safe_boundaries() {
    Fixture fixture;
    fixture.model.tokens = {"Ol\xc3\xa1. Next."};
    Pipeline pipeline(fixture.recognizer, fixture.model, fixture.synthesizer);
    const auto result = pipeline.run_text("Hello", fixture.cancellation);
    require(!pipeline.refine_speech_outcome(result, 2), "Word feedback invented a missing playback outcome");
    pipeline.record_speech_outcome(result, {SpeechStatus::interrupted, 0, 5});
    require(!pipeline.refine_speech_outcome(result, 3) && !pipeline.refine_speech_outcome(result, 6) &&
            pipeline.refine_speech_outcome(result, 4), "Word feedback split UTF-8 or exceeded the active audible segment");
    for (const auto status : {SpeechStatus::completed, SpeechStatus::stopped, SpeechStatus::not_played}) {
        Pipeline other(fixture.recognizer, fixture.model, fixture.synthesizer);
        const auto next = other.run_text("Next", fixture.cancellation);
        other.record_speech_outcome(next, {status, 0, next.reply.size()});
        require(!other.refine_speech_outcome(next, 2), "Word feedback changed a normal or unplayed outcome");
    }
}

} // namespace

int main() {
    try {
        test_streaming_and_history();
        test_speech_outcome_feedback();
        test_speech_outcome_completion_and_silence();
        test_speech_outcome_before_audio_and_utf8();
        test_speech_outcomes_respect_history_budget();
        test_host_finalizes_late_playback_cancellation();
        test_speech_outcomes_follow_token_trimming();
        test_word_feedback_refines_only_interrupted_or_failed_latest_reply();
        test_word_feedback_requires_terminal_report_and_safe_boundaries();
        test_empty_synthesis_error_remains_a_failure();
        test_emoji_filter_preserves_display_history_and_progress();
        test_emoji_only_reply_is_silent_and_followup_still_works();
        test_bold_filter_preserves_display_history_and_progress();
        test_observed_input_retains_context_without_a_reply();
        test_prompt_example_echo_retries_before_publication();
        test_example_recovery_preserves_ordinary_replies();
        test_example_recovery_is_bounded_and_cancellable();
        test_speech_boundaries_follow_pcm_delivery();
        test_semantic_segments();
        test_generation_overlaps_pcm_delivery();
        test_synthesis_overlaps_playback();
        test_synthesis_worker_survives_turns_and_releases_resources();
        test_text_appears_during_synthesis();
        test_queue_backpressure_and_shutdown(false);
        test_queue_backpressure_and_shutdown(true);
        test_long_session_bounds();
        test_cancellation_rolls_back();
        test_invalid_inputs();
        test_exact_sample_limit_overrides_rounded_seconds();
        test_output_limits();
        test_structured_controls();
        test_utf8_output_boundary();
        test_failures_roll_back();
        test_transient_synthesis_failure_retries_only_unheard_segment();
        test_zero_pcm_cannot_complete_a_speakable_segment();
        test_exhausted_synthesis_failure_preserves_history_and_next_turn();
        test_partial_synthesis_failure_drains_audio_without_repeating();
        test_synthesis_failure_does_not_override_cancellation_or_invalid_pcm();
        test_invalid_synthesis_retry_limits();
        test_interruption_preserves_request_and_partial_reply();
        test_playback_interruption_preserves_generated_reply();
        test_interruption_retains_only_delivered_text();
        test_prepared_interjection_uses_normal_speech_and_history();
        test_active_host_capability_overrides_model_denial();
        test_unknown_asr_tokens_do_not_reach_the_model();
        test_interruption_context_survives_failures_and_resets();
        test_interruption_context_respects_exact_history_budget();
        test_parent_cancellation_cannot_be_reset_by_a_turn();
        std::cout << "Conversation pipeline tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "Conversation pipeline test failed: " << error.what() << '\n';
        return 1;
    }
}
