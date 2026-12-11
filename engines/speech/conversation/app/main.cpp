#include "audio.h"
#include "control.h"
#include "host_tools.h"
#include "events.h"
#include "options.h"
#include "startup.h"
#include "speech_classifier.h"
#include "live_input.h"
#include "interjection_watch.h"
#include "interjection_delivery.h"
#include "endpoint_review.h"
#include "playback_feedback.h"
#include "speech_outcome.h"
#include "terminal_display.h"
#include "conversation/interjection.h"
#include "conversation/pipeline.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace qvac::conversation::app {
namespace {
constexpr float microphone_visual_gain = 8.0f;
constexpr int milliseconds_per_second = 1000;

TerminalDisplay & terminal_display() {
    static TerminalDisplay display(std::cout);
    return display;
}

LiveRecognitionOptions live_recognition_options(const Options & options) {
    LiveRecognitionOptions live;
    live.maximum_samples = static_cast<std::size_t>(options.capture.maximum_utterance_ms) *
        capture_sample_rate / milliseconds_per_second;
    live.skip_batch_when_stable = options.asr_fast_final;
    return live;
}

void publish_partial_transcript(EventWriter & events, int turn, const std::string & text) {
    events.text("transcript_partial", text, turn);
    if (!events.enabled()) terminal_display().preview(turn, text);
}

LiveRecognition::PartialCallback partial_transcripts(EventWriter & events) {
    return [&events](int turn, const std::string & text) { publish_partial_transcript(events, turn, text); };
}

class SpeechProgressBinding {
public:
    SpeechProgressBinding(AudioOutput & output, EventWriter & events, int turn) : output_(output) {
        output_.set_speech_progress({});
        output_.reset_interrupt();
        output_.set_speech_progress([this, &events, turn](std::size_t spoken, std::size_t speaking) {
            tracker_.observe(spoken, speaking);
            events.assistant_progress(turn, spoken, speaking);
        });
    }
    ~SpeechProgressBinding() { close(); }
    void close() { output_.set_speech_progress({}); }
    void finish(Pipeline & pipeline, TurnResult & result, const Cancellation & cancellation, bool playback_enabled) {
        close();
        finalize_speech_outcome(pipeline, result, cancellation, tracker_, playback_enabled);
    }
private:
    AudioOutput & output_;
    SpeechOutcomeTracker tracker_;
};

struct TurnActivity {
    explicit TurnActivity(const Cancellation & session) : cancellation(&session) {}
    Cancellation cancellation;
    std::mutex events_mutex;
    TurnTiming timing;
};

class MicrophoneEventLifetime {
public:
    explicit MicrophoneEventLifetime(EventWriter & events) : events_(events) {}
    ~MicrophoneEventLifetime() { events_.set_microphone_active(false); }
private:
    EventWriter & events_;
};

class PlaybackCaptureBinding {
public:
    PlaybackCaptureBinding(PersistentAudioInput & input, AudioOutput & output)
        : input_(input), output_(output) {
        output_.set_playback_reference([&input](const float * samples, std::size_t count, int rate) {
            input.record_playback(samples, count, rate);
        });
    }
    ~PlaybackCaptureBinding() {
        input_.set_interrupt_handler({});
        output_.set_playback_reference({});
    }
private:
    PersistentAudioInput & input_;
    AudioOutput & output_;
};

class UnusedRecognizer final : public Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override {
        throw std::logic_error("Text mode has no recognizer");
    }
};

void report_state(EventWriter & events, const std::string & state,
                  const std::string & message = {}, int turn = 0) {
    events.state(state, message, turn);
    if (!events.enabled() && !message.empty()) terminal_display().write(escape_terminal_text(message) + '\n');
}

TurnCallbacks callbacks_for(AudioOutput & output, const std::atomic<bool> & stop,
                             EventWriter & events, int turn,
                             const std::shared_ptr<TurnActivity> & activity,
                             PersistentAudioInput * input = nullptr, bool will_reply = true) {
    TurnCallbacks callbacks;
    callbacks.on_transcript = [&events, turn, activity, input, will_reply](const std::string & text) {
        if (input && will_reply) input->set_responding(true);
        std::lock_guard<std::mutex> lock(activity->events_mutex);
        if (activity->cancellation.cancelled()) return;
        events.text("transcript", text, turn);
        events.state(will_reply ? "thinking" : "listening", {}, turn);
        if (!events.enabled()) terminal_display().transcript(turn, text);
    };
    callbacks.on_text = [&events, turn, activity](const std::string & text) {
        std::lock_guard<std::mutex> lock(activity->events_mutex);
        if (activity->cancellation.cancelled()) return;
        events.state("answering", {}, turn);
        if (activity->timing.first_text == AudioClock::time_point{}) activity->timing.first_text = AudioClock::now();
        events.text("assistant_text", text, turn);
        if (!events.enabled()) terminal_display().write(escape_terminal_text(text) + ' ');
    };
    callbacks.on_audio = [&output, &stop, &events, turn, activity](const float * samples, std::size_t count, int rate) {
        {
            std::lock_guard<std::mutex> lock(activity->events_mutex);
            if (stop.load() || activity->cancellation.cancelled()) return false;
            if (count) {
                if (activity->timing.first_pcm == AudioClock::time_point{}) activity->timing.first_pcm = AudioClock::now();
                events.state("speaking", {}, turn);
            }
        }
        output.write(samples, count, rate);
        return !stop.load() && !activity->cancellation.cancelled();
    };
    callbacks.on_speech_boundary = [&output](std::size_t end, bool finished) {
        output.mark_speech_boundary(end, finished);
    };
    return callbacks;
}

Audio capture_user_turn(const Options & options, const std::atomic<bool> & stop,
                        EventWriter & events, int turn, LiveInputTranscription & transcription) {
    MicrophoneEventLifetime microphone_events(events);
    Audio audio;
    audio.samples = capture_turn(options.capture, stop,
        [&events, turn] {
            events.set_microphone_active(true);
            report_state(events, "listening", "Ready. Listening now; speak, then pause. Ctrl+C exits.", turn);
        },
        [&options, &events] {
            const auto message = "That turn exceeded " + std::to_string(options.capture.maximum_utterance_ms / 1000) +
                " seconds and was discarded. Please repeat in a shorter turn. Listening.";
            events.notice(message, /*actionable=*/true);
            if (!events.enabled()) terminal_display().write('\n' + message + '\n');
        },
        [&events](float rms) { events.input_level(rms * microphone_visual_gain); },
        [&transcription](const CaptureUpdate & update) { return transcription.observe(update); });
    transcription.discard_unfinished();
    events.input_level(0);
    events.set_microphone_active(false);
    return audio;
}

void report_turn(EventWriter & events, int turn, std::int64_t milliseconds,
                  const Pipeline & pipeline, const TurnResult & result) {
    if (result.speech_failed) {
        constexpr auto message = "Speech synthesis stopped before the answer finished. You can continue the conversation.";
        events.notice(message, /*actionable=*/true);
        if (!events.enabled()) terminal_display().write(std::string("\n") + message + '\n' + escape_terminal_text(result.speech_error) + '\n');
    }
    events.turn_end(turn, milliseconds, pipeline.history().size(), result);
    events.state(result.interrupted ? "listening" : "idle", {}, turn);
    if (events.enabled()) return;
    std::ostringstream summary;
    summary << "\n[turn " << turn << ", " << milliseconds << " ms, history " << pipeline.history().size() << " messages";
    if (result.output_limited) summary << ", reply limit reached";
    if (result.cancelled) summary << ", cancelled";
    if (result.interrupted) summary << ", interrupted";
    if (result.speech_failed) summary << ", speech failed";
    summary << "]\n";
    terminal_display().write(summary.str());
}

void refine_playback_feedback(PlaybackFeedback & feedback, Pipeline & pipeline,
                             LiveInputTranscription & transcription, Cancellation & stop, EventWriter & events) {
    try {
        feedback.refine(pipeline, stop,
            [&](Audio audio) { return transcription.transcribe_reference(std::move(audio)).get(); },
            [&](int turn, std::size_t heard) { events.assistant_heard(turn, heard); });
    } catch (const std::exception &) {
        events.notice("Word playback confirmation was unavailable; keeping conservative segment feedback.");
    }
}

void run_turns(const Options & options, Pipeline & pipeline, AudioOutput & output,
                SessionControl & controls, Cancellation & cancellation, EventWriter & events,
                Recognizer & recognizer) {
    const bool automatic_input = !options.text.empty() || !options.input_wav.empty();
    const int turns = options.turns ? options.turns : (automatic_input ? 1 : 0);
    Audio file_audio;
    std::unique_ptr<LiveInputTranscription> transcription;
    PlaybackFeedback playback_feedback;
    output.enable_word_feedback(options.play && options.playback_feedback == "word" && !automatic_input);
    if (!automatic_input) transcription = std::make_unique<LiveInputTranscription>(
        recognizer, cancellation, partial_transcripts(events), live_recognition_options(options));
    if (!options.input_wav.empty()) file_audio.samples = read_audio_file(options.input_wav, options.capture.maximum_utterance_ms);
    for (int turn = 1; !controls.stop().load() && (!turns || turn <= turns); ++turn) {
        Audio audio;
        if (!automatic_input) {
            audio = capture_user_turn(options, controls.stop(), events, turn, *transcription);
            if (audio.samples.empty()) break;
        }
        const auto start = std::chrono::steady_clock::now();
        auto activity = std::make_shared<TurnActivity>(cancellation);
        SpeechProgressBinding progress(output, events, turn);
        auto callbacks = callbacks_for(output, controls.stop(), events, turn, activity);
        events.state(options.text.empty() ? "transcribing" : "thinking", {}, turn);
        TurnResult result;
        if (transcription) {
            const auto text = transcription->take(turn);
            refine_playback_feedback(playback_feedback, pipeline, *transcription, cancellation, events);
            result = pipeline.run_text(text, activity->cancellation, callbacks);
        }
        else if (options.text.empty()) result = pipeline.run_audio(file_audio, activity->cancellation, callbacks);
        else result = pipeline.run_text(options.text, activity->cancellation, callbacks);
        output.drain();
        progress.finish(pipeline, result, activity->cancellation, options.play);
        if (options.playback_feedback == "word") playback_feedback.remember(output.take_played_speech(), result, turn);
        if (transcription && result.transcript.empty()) publish_partial_transcript(events, turn, {});
        const auto elapsed = std::chrono::steady_clock::now() - start;
        report_turn(events, turn, std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count(), pipeline, result);
        if (result.cancelled) break;
    }
}

void report_unrecognized(EventWriter & events) {
    constexpr auto message = "I heard audio but could not transcribe clear words. Please try again.";
    events.notice(message);
    if (!events.enabled()) terminal_display().write(std::string("\n") + message + '\n');
}

void install_interruption(PersistentAudioInput & input, AudioOutput & output,
                           EventWriter & events, int turn,
                           const std::shared_ptr<TurnActivity> & activity) {
    input.set_interrupt_handler([&output, &events, turn, activity](AudioClock::time_point onset) {
        activity->cancellation.interrupt();
        output.interrupt();
        const auto stopped = AudioClock::now();
        std::lock_guard<std::mutex> lock(activity->events_mutex);
        activity->timing.interruption_onset = onset;
        activity->timing.playback_stopped = stopped;
        constexpr auto message = "Response interrupted. Listening to your new turn.";
        events.notice(message);
        report_state(events, "listening", message, turn);
    });
}

InterjectionConfig interjection_config(const PipelineConfig & config) {
    InterjectionConfig result;
    result.maximum_partial_chars = std::min(result.maximum_partial_chars, config.max_input_chars);
    result.maximum_output_chars = std::min(result.maximum_output_chars, config.max_output_chars);
    return result;
}

class AssistantInterjections {
public:
    AssistantInterjections(LanguageModel & model, const Options & options)
        : watch_(interjection_config(options.pipeline).maximum_partial_chars),
          evaluator_(options.assistant_interruption
              ? std::make_unique<InterjectionEvaluator>(model, interjection_config(options.pipeline)) : nullptr),
          enabled_(options.assistant_interruption), verbose_(options.assistant_interruption && options.verbose) {}

    void observe(int turn, const std::string & text) {
        watch_.submit(turn, text);
        if (verbose_) trace(turn, "transcript bytes=" + std::to_string(text.size()));
    }

    void observe_capture(const CaptureUpdate & update) { reviews_.observe(update); }

    ListeningReply plan(const Pipeline & pipeline, const ListeningTurn & listening,
                         const std::string & transcript, Cancellation & session, EventWriter & events, int turn) {
        auto review = reviews_.review(turn, session);
        ListeningReply decision;
        try {
            decision = plan_listening_reply(evaluator_.get(), pipeline.history(), listening, transcript,
                                           review.cancellation(), enabled_);
        } catch (const std::exception & error) {
            if (!review.cancellation().cancelled()) disable(events, error);
        }
        if (review.continued()) {
            decision = {};
            trace(turn, "endpoint_review=continued_speech");
        }
        const auto action = decision.kind == ListeningReplyKind::ordinary ? "ORDINARY_REPLY" :
            decision.kind == ListeningReplyKind::interjection ? "CORRECTION_OR_INTERJECTION" : "KEEP_LISTENING";
        trace(turn, std::string("source=") + (listening.interjection.empty() ? "vad_endpoint" : "forced_endpoint") +
              " action=" + action);
        return decision;
    }

    ListeningTurn wait(PersistentAudioInput & input, const Pipeline & pipeline, Cancellation & session,
                        EventWriter & events, int turn, const std::function<void()> & accepted) {
        while (!session.cancelled()) {
            if (!enabled_) return {input.wait_turn(), {}};
            if (auto audio = input.wait_turn_for(poll_interval)) {
                trace(turn, "turn_ended_before_proposal");
                return {std::move(*audio), {}};
            }
            auto candidate = watch_.candidate(turn);
            if (!candidate) {
                const auto now = std::chrono::steady_clock::now();
                if (now - last_gate_trace_ >= gate_trace_interval) {
                    trace(turn, watch_.status(turn));
                    last_gate_trace_ = now;
                }
                continue;
            }
            auto speculation = reviews_.speculate(turn, session);
            const auto decision = decide(pipeline, *candidate, speculation.cancellation(), events, turn);
            if (!decision.interrupt || speculation.cancellation().cancelled()) continue;
            const auto checked = ready(turn, *candidate, decision.text, speculation.cancellation(), events);
            if (speculation.cancellation().cancelled()) continue;
            if (!checked) {
                trace(turn, "declined=updated_context");
                continue;
            }
            if (auto delivered = deliver(input, decision, *checked, events, turn, accepted)) return std::move(*delivered);
        }
        return {};
    }

private:
    static constexpr auto poll_interval = std::chrono::milliseconds(100);
    static constexpr auto gate_trace_interval = std::chrono::seconds(2);
    std::chrono::steady_clock::time_point last_gate_trace_{};
    InterjectionWatch watch_;
    EndpointReviews reviews_;
    std::unique_ptr<InterjectionEvaluator> evaluator_;
    bool enabled_;
    const bool verbose_;
    const bool diagnostics_enabled_ = evaluator_ != nullptr;
    std::mutex trace_mutex_;

    void trace(int turn, const std::string & message) {
        if (!diagnostics_enabled_) return;
        std::lock_guard<std::mutex> lock(trace_mutex_);
        terminal_display().diagnostic(std::cerr, "[interjection turn=" + std::to_string(turn) + "] " + message + '\n');
    }

    std::optional<ListeningTurn> deliver(PersistentAudioInput & input, const InterjectionDecision & decision,
                                         const InterjectionCandidate & checked, EventWriter & events,
                                         int turn, const std::function<void()> & accepted) {
        auto delivered = deliver_interjection(input, decision.text, checked.latest_text, poll_interval, [&] {
            watch_.interjected();
            accepted();
            constexpr auto message = "The assistant is joining the conversation.";
            events.notice(message);
            if (!events.enabled()) terminal_display().write(std::string("\n") + message + '\n');
            trace(turn, "accepted");
        }, checked.source_offset != 0);
        if (delivered && delivered->interjection.empty()) trace(turn, "delivery=ordinary_reply_after_endpoint");
        if (!delivered) trace(turn, "declined=no_active_speech");
        return delivered;
    }

    std::optional<InterjectionCandidate> ready(int turn, const InterjectionCandidate & candidate, const std::string & proposed_text,
               Cancellation & session, EventWriter & events) {
        const auto started = std::chrono::steady_clock::now();
        const auto latest = watch_.refresh(turn, candidate);
        bool accepted = false;
        if (!latest) {
            trace(turn, "refresh=discarded_source_or_window");
        } else {
            trace(turn, "refresh=checking_latest_context");
            try {
                // Final ASR must match this snapshot before the draft can be spoken.
                accepted = evaluator_->still_applies(latest->text, latest->latest_text, session, proposed_text) &&
                    watch_.compatible(turn, *latest);
            } catch (const std::exception & error) {
                if (!session.cancelled()) disable(events, error);
            }
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started).count();
        trace(turn, std::string("decision=") + (accepted ? "SPEAK" : "WAIT") +
                    " duration_ms=" + std::to_string(elapsed));
        return accepted ? latest : std::nullopt;
    }

    void disable(EventWriter & events, const std::exception & error) {
        enabled_ = false;
        events.notice("Interjection checks stopped after an inference error. Normal conversation continues.");
        terminal_display().diagnostic(std::cerr, "Interjection check failed: " + escape_terminal_text(error.what()) + '\n');
    }

    InterjectionDecision decide(const Pipeline & pipeline, const InterjectionCandidate & candidate,
                                Cancellation & session, EventWriter & events, int turn) {
        trace(turn, "candidate stable_bytes=" + std::to_string(candidate.text.size()) +
                    " latest_bytes=" + std::to_string(candidate.latest_text.size()));
        const auto started = std::chrono::steady_clock::now();
        InterjectionDecision decision;
        try {
            decision.text = evaluator_->draft(pipeline.history(), candidate.text, session, candidate.latest_text);
            decision.interrupt = !decision.text.empty();
        }
        catch (const std::exception & error) {
            if (!session.cancelled()) disable(events, error);
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started).count();
        trace(turn, std::string("draft=") + (decision.interrupt ? "READY" : "WAIT") +
                    " duration_ms=" + std::to_string(elapsed));
        return decision;
    }
};

void run_interactive_turns(const Options & options, Pipeline & pipeline, int playback_rate,
                            SessionControl & controls, Cancellation & session, EventWriter & events,
                            Recognizer & recognizer, LanguageModel & language_model) {
    MicrophoneEventLifetime microphone_events(events);
    report_state(events, "warming", "Calibrating microphone sensitivity...");
    PlaybackFeedback playback_feedback;
    AssistantInterjections interjections(language_model, options);
    const auto publish_partial = partial_transcripts(events);
    LiveInputTranscription transcription(recognizer, session,
        [&interjections, publish_partial](int turn, const std::string & text) {
            publish_partial(turn, text);
            interjections.observe(turn, text);
        }, live_recognition_options(options));
    std::shared_ptr<DuplexAudioDevice> duplex;
    if (options.interruption && options.play && !controls.stop().load()) {
        duplex = open_voice_processing_audio(options.capture.device, options.playback_device, playback_rate,
            [&events](const std::string & message) {
                events.notice(message);
                if (!events.enabled()) std::cerr << message << '\n';
            });
    }
    AudioOutput output(options.play, options.playback_device, options.output_wav, controls.stop(), duplex);
    output.enable_word_feedback(options.play && options.playback_feedback == "word");
    PersistentAudioInput input(options.capture, controls.stop(),
        [&events] { events.set_microphone_active(true); },
        [&events] {
            constexpr auto message = "That turn exceeded the recording limit and was discarded. Please repeat in a shorter turn.";
            events.notice(message, /*actionable=*/true);
            if (!events.enabled()) terminal_display().write(std::string("\n") + message + '\n');
        },
        [&events](float rms) { events.input_level(rms * microphone_visual_gain); },
        [&events](const std::string & message) {
            events.notice(message);
            if (!events.enabled()) terminal_display().write('\n' + message + '\n');
        },
        [&transcription, &interjections](const CaptureUpdate & update) {
            const auto accepted = transcription.observe(update);
            if (accepted) interjections.observe_capture(update);
            return accepted;
        }, duplex);
    PlaybackCaptureBinding binding(input, output);
    input.wait_ready();
    for (int turn = 1; !controls.stop().load() && (!options.turns || turn <= options.turns); ++turn) {
        report_state(events, "listening", "Ready. Listening now; speak, then pause. Ctrl+C exits.", turn);
        auto activity = std::make_shared<TurnActivity>(session);
        SpeechProgressBinding progress(output, events, turn);
        const auto accepted = [&] {
            input.set_responding(true);
            if (options.interruption) install_interruption(input, output, events, turn, activity);
        };
        const auto listening = interjections.wait(input, pipeline, session, events, turn, accepted);
        if (listening.samples.empty()) break;
        const auto start = std::chrono::steady_clock::now();
        events.state("transcribing", {}, turn);
        CaptureTiming capture_timing;
        const auto transcript = transcription.take(turn, &capture_timing);
        activity->timing.speech_end = capture_timing.speech_end;
        activity->timing.endpoint = capture_timing.endpoint;
        activity->timing.asr_ready = AudioClock::now();
        if (options.playback_feedback == "word") refine_playback_feedback(playback_feedback, pipeline, transcription, session, events);
        const auto decision = interjections.plan(pipeline, listening, transcript, session, events, turn);
        const bool will_reply = decision.kind != ListeningReplyKind::listen;
        if (will_reply && options.interruption) install_interruption(input, output, events, turn, activity);
        auto callbacks = callbacks_for(output, controls.stop(), events, turn, activity, &input, will_reply);
        activity->timing.reply_started = AudioClock::now();
        auto result = execute_listening_reply(pipeline, decision, transcript, activity->cancellation, callbacks);
        output.drain();
        input.set_responding(false);
        input.set_interrupt_handler({});
        progress.finish(pipeline, result, activity->cancellation, options.play);
        if (options.playback_feedback == "word") playback_feedback.remember(output.take_played_speech(), result, turn);
        if (result.transcript.empty()) publish_partial(turn, {});
        if (result.transcript.empty() && !result.cancelled) report_unrecognized(events);
        activity->timing.playback = output.playback_timing();
        events.turn_timing(turn, activity->timing);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        report_turn(events, turn, std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count(), pipeline, result);
        if (result.cancelled && !result.interrupted) break;
    }
    input.set_interrupt_handler({});
    events.set_microphone_active(false);
    events.input_level(0);
}

void configure_speech_detection(Options & options, EventWriter & events) {
    if (!options.text.empty() || !options.input_wav.empty()) return;
    if (!options.amphionlive.yield_path.empty()) {
        report_state(events, "loading", "Loading AmphionLive barge-in models...");
        options.capture.playback_yield = make_amphionlive_barge_in(options.amphionlive);
        options.capture.playback_yield_threshold = options.amphionlive.threshold;
    }
    if (options.speech_vad_model.empty()) {
        events.notice("Speech/noise classification is disabled. Set --speech-vad-model to a Silero GGML model to reduce noise-triggered interruptions.");
        if (!events.enabled()) std::cout << "Speech/noise classification disabled; microphone detection uses audio energy.\n";
        return;
    }
    report_state(events, "loading", "Loading speech/noise classifier...");
    auto classifier = make_speech_classifier(options.speech_vad_model);
    options.capture.speech_probability = [classifier](const float * pcm, std::size_t count) {
        return classifier->process(pcm, count);
    };
    options.capture.speech_probability_reset = [classifier] { classifier->reset(); };
}

int run_session(Options options, EventWriter & events) {
    std::string workspace_inventory;
    options.language_model.tools = make_host_tools(options.desktop_tools, options.tool_workspace, &workspace_inventory);
    if (!workspace_inventory.empty()) {
        options.pipeline.runtime_context += "\nFiles in the workspace at session startup: " + workspace_inventory + ".";
    }
    if (options.tool_workspace.empty()) {
        options.language_model.tool_max_tokens = options.language_model.max_tokens;
    }
    Cancellation cancellation;
    SessionControl controls(cancellation, options.control_stdin);
    report_state(events, "loading", "Loading language model and " + options.synthesizer.engine + " TTS" +
        (options.text.empty() ? " with " + options.recognizer.engine + " ASR..." : "..."));
    std::unique_ptr<Recognizer> recognizer;
    if (options.text.empty()) recognizer = make_recognizer(options.recognizer);
    else recognizer = std::make_unique<UnusedRecognizer>();
    if (controls.stop().load()) { events.state("stopped"); return 130; }
    auto language_model = make_language_model(options.language_model);
    if (controls.stop().load()) { events.state("stopped"); return 130; }
    auto synthesizer = make_synthesizer(options.synthesizer);
    Pipeline pipeline(*recognizer, *language_model, *synthesizer, options.pipeline);
    configure_speech_detection(options, events);
    int playback_rate = 0;
    if (options.text.empty() && options.input_wav.empty()) {
        playback_rate = warm_up_models(*recognizer, *language_model, *synthesizer, cancellation,
            [&events](const std::string & status) { report_state(events, "warming", status); });
    }
    if (controls.stop().load()) { events.state("stopped"); return 130; }
    if ((options.interruption || options.assistant_interruption) && options.text.empty() && options.input_wav.empty()) {
        run_interactive_turns(options, pipeline, playback_rate, controls, cancellation, events, *recognizer, *language_model);
    } else {
        AudioOutput output(options.play, options.playback_device, options.output_wav, controls.stop(), {}, options.input_wav);
        run_turns(options, pipeline, output, controls, cancellation, events, *recognizer);
    }
    if (!events.enabled()) terminal_display().clear_preview();
    events.state("stopped");
    return controls.stop().load() ? 130 : 0;
}

bool requests_json(int argc, char ** argv) {
    for (int index = 1; index < argc; ++index) {
        if (std::string(argv[index]) == "--events-json") return true;
    }
    return false;
}
}
}

int main(int argc, char ** argv) {
    using namespace qvac::conversation::app;
    EventWriter events(requests_json(argc, argv), std::cout, true);
    try {
        const auto options = parse_options(argc, argv);
        if (options.help) {
            if (events.enabled()) events.text("help", usage(), 0);
            else std::cout << usage();
            return 0;
        }
        if (options.list_devices) {
            if (events.enabled()) events.devices(audio_devices());
            else list_audio_devices();
            return 0;
        }
        qvac::conversation::configure_runtime_logging(options.verbose);
        return run_session(options, events);
    } catch (const std::exception & error) {
        if (!events.enabled()) terminal_display().clear_preview();
        try { events.state("error", error.what()); }
        catch (...) { /* The event sink may be the source of the failure. */ }
        std::cerr << "Error: " << escape_terminal_text(error.what()) << "\nUse --help for usage.\n";
        return 1;
    }
}
