#include "../src/amphionlive_queue.h"
#include "duplex_capture.h"
#include "live_input.h"
#include "conversation/pipeline.h"
#ifdef CONVERSATION_REPLAY_HAS_SILERO
#include "conversation/amphionlive_barge_in.h"
#include "speech_classifier.h"
#endif

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

using namespace qvac::conversation::app;
using namespace qvac::conversation;
namespace {
constexpr std::size_t frame_samples = capture_sample_rate / 50;
constexpr double tau = 6.283185307179586;
constexpr int replay_gate_ms = 400;
constexpr int milliseconds_per_second = 1000;

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Action> void rejects(Action action) {
    try { action(); } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("Expected invalid capture argument");
}

std::vector<float> tone(float amplitude, double frequency, std::size_t offset = 0) {
    std::vector<float> samples(frame_samples);
    for (std::size_t index = 0; index < samples.size(); ++index) {
        samples[index] = amplitude * static_cast<float>(std::sin(tau * frequency * (offset + index) / capture_sample_rate));
    }
    return samples;
}

CaptureUpdate feed(DuplexCaptureProcessor & processor, const std::vector<float> & frame, int frames) {
    CaptureUpdate result;
    for (int index = 0; index < frames; ++index) {
        auto update = processor.push(frame.data(), frame.size());
        if (update.completed) result = std::move(update);
    }
    return result;
}

void test_quiet_first_words() {
    CaptureOptions options;
    DuplexCaptureProcessor processor(options);
    const std::vector<float> silence(frame_samples);
    for (int frame = 0; frame < 24; ++frame) {
        require(!processor.push(silence.data(), silence.size()).became_ready, "Capture must prime before announcing readiness");
    }
    require(processor.push(silence.data(), silence.size()).became_ready, "Five hundred milliseconds of device frames announce readiness");
    require(processor.effective_threshold() < options.threshold, "Digital silence calibrates to the quiet speech floor");
    const auto speech = tone(0.004f, 200);
    feed(processor, speech, 20);
    const auto turn = feed(processor, silence, 75);
    require(turn.completed && !turn.samples.empty(), "Quiet first speech below the old fixed threshold must complete a turn");
    const auto first_word = std::find_if(turn.samples.begin(), turn.samples.end(), [](float sample) { return std::abs(sample) > 0.0001f; });
    require(first_word != turn.samples.end(), "Quiet first word must remain in captured PCM");
    require(turn.samples.size() < static_cast<std::size_t>(capture_sample_rate * 2), "Closing silence is trimmed for quiet ASR input");
}

void test_playback_barge_in() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.adaptive_threshold = false;
    options.silence_ms = 200;
    options.playback_barge_in_ms = 400;
    DuplexCaptureProcessor processor(options, true);
    const auto speech = tone(0.15f, 200);
    const auto playback = tone(0.1f, 300);
    const std::vector<float> quiet(frame_samples);
    processor.push(quiet.data(), quiet.size());
    processor.set_responding(true);
    processor.record_playback(playback.data(), playback.size(), capture_sample_rate);
    for (int frame = 0; frame < 13; ++frame) {
        const auto update = processor.push(speech.data(), speech.size());
        require(!update.interrupted && !update.speech_started, "A short overlap must not interrupt or open ASR");
    }
    require(!feed(processor, quiet, 10).completed, "A short overlap must not become a user turn on silence");
    for (int frame = 0; frame < 13; ++frame) {
        require(!processor.push(speech.data(), speech.size()).interrupted, "Separate overlaps must not accumulate");
    }
    feed(processor, quiet, 2);
    for (int frame = 0; frame < 6; ++frame) processor.push(speech.data(), speech.size());
    const auto update = processor.push(speech.data(), speech.size());
    require(update.interrupted && update.speech_started && !update.live_samples.empty() &&
            update.interruption_onset != AudioClock::time_point{}, "Sustained speech should interrupt with its onset retained");
    require(feed(processor, quiet, 10).speech_end != AudioClock::time_point{}, "The accepted turn should retain its speech end");

    processor.set_responding(true);
    processor.record_playback(playback.data(), playback.size(), capture_sample_rate);
    feed(processor, speech, 13);
    processor.set_responding(false);
    require(!feed(processor, quiet, 10).completed, "Playback ending must not promote a short overlap into a turn");

    processor.set_responding(true);
    for (int frame = 0; frame < 9; ++frame) processor.push(speech.data(), speech.size());
    require(processor.push(speech.data(), speech.size()).interrupted, "Speech before playback should use the original confirmation");
}

void test_learned_barge_in_accepts_a_short_candidate(int silence_ms) {
    CaptureOptions options;
    options.priming_ms = 0;
    options.adaptive_threshold = false;
    options.silence_ms = silence_ms;
    constexpr int short_candidate_frames = 8; // 160 ms, below the normal capture minimum.
    constexpr int pending_quiet_frames = 6; // The score arrives after a 100 ms endpoint.
    bool fire = false;
    int requests = 0;
    options.playback_yield = [&](const float *, std::size_t, bool active) -> AmphionLiveDecision {
        if (active) ++requests;
        if (active && fire) return {1.0f};
        return {};
    };
    DuplexCaptureProcessor processor(options, true);
    const auto speech = tone(0.15f, 200);
    const std::vector<float> quiet(frame_samples);
    processor.push(quiet.data(), quiet.size());
    processor.set_responding(true);
    processor.record_playback(speech.data(), speech.size(), capture_sample_rate);
    for (int frame = 0; frame < short_candidate_frames; ++frame) {
        require(!processor.push(speech.data(), speech.size()).interrupted, "Learned mode ignored the inactive score");
    }
    require(requests == short_candidate_frames, "Overlap PCM was not offered to the learned gate");
    const auto pending = feed(processor, quiet, pending_quiet_frames);
    require(!pending.interrupted && !pending.completed, "Capture published an overlap before the learned decision");
    fire = true;
    const auto cut = processor.push(quiet.data(), quiet.size());
    require(cut.interrupted && cut.speech_started && !cut.live_samples.empty(),
            "A delayed learned score should interrupt and retain the short overlap");
    const auto completed = cut.completed ? cut : feed(processor, quiet, silence_ms / 20 + 1);
    require(completed.completed && !completed.discarded &&
            completed.samples.size() >= short_candidate_frames * speech.size(),
            "Learning-based interruption lost the user's next turn");
}

void test_learned_barge_in_keeps_speech_after_pending_endpoint() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.adaptive_threshold = false;
    options.silence_ms = 100;
    bool accept = false;
    options.playback_yield = [&](const float *, std::size_t, bool active) -> AmphionLiveDecision {
        return active && accept ? AmphionLiveDecision{1.0f} : AmphionLiveDecision{};
    };
    DuplexCaptureProcessor processor(options, true);
    const auto onset = tone(0.15f, 200);
    const auto resumed = tone(0.19f, 300);
    const auto when_accepted = tone(0.20f, 350);
    const std::vector<float> quiet(frame_samples);
    processor.push(quiet.data(), quiet.size());
    processor.set_responding(true);
    processor.record_playback(onset.data(), onset.size(), capture_sample_rate);
    feed(processor, onset, 8);
    require(!feed(processor, quiet, 6).completed, "Capture finished before the learned score");
    require(!processor.push(resumed.data(), resumed.size()).completed, "Resumed speech did not reopen the endpoint");
    accept = true;
    const auto cut = processor.push(when_accepted.data(), when_accepted.size());
    require(cut.interrupted && cut.speech_started && !cut.completed, "A learned cut did not start streaming resumed speech");
    const auto contains_resumed = [&](const std::vector<float> & audio) {
        return std::search(audio.begin(), audio.end(), resumed.begin(), resumed.end()) != audio.end();
    };
    require(contains_resumed(cut.live_samples), "Streaming ASR missed speech resumed before the score");
    const auto complete = feed(processor, quiet, 5);
    require(complete.completed && contains_resumed(complete.samples), "Final capture missed speech resumed before the score");
}

void test_encoder_backlog_falls_back_to_duration() {
    constexpr int queued_frames = 3;
    constexpr int onset_frames = 10;
    qvac::conversation::detail::AmphionLiveQueue queue(frame_samples * queued_frames);
    CaptureOptions options;
    options.priming_ms = 0;
    options.adaptive_threshold = false;
    options.playback_yield = [&](const float * pcm, std::size_t count, bool active) {
        return queue.push(pcm, count, active);
    };
    DuplexCaptureProcessor processor(options, true);
    const auto speech = tone(0.15f, 200);
    const std::vector<float> quiet(frame_samples);
    processor.push(quiet.data(), quiet.size());
    qvac::conversation::detail::AmphionLiveQueue::Frame stalled;
    require(queue.take(stalled) && !stalled.active, "Idle PCM was not processed before the stall");
    processor.set_responding(true);
    processor.record_playback(speech.data(), speech.size(), capture_sample_rate);
    require(!processor.push(speech.data(), speech.size()).interrupted, "Overlap stopped before its duration threshold");
    require(queue.take(stalled) && stalled.active, "The stalled encoder never received the candidate");
    for (int frame = 1; frame < onset_frames - 1; ++frame) {
        require(!processor.push(speech.data(), speech.size()).interrupted, "Backlog accepted sub-threshold speech");
    }
    queue.publish(stalled.generation, 1.0f);
    const auto cut = processor.push(speech.data(), speech.size());
    require(cut.interrupted && cut.speech_started && !cut.playback_yield_score,
            "Backlog failed to fall back to duration or exposed a stale score");
    const auto turn = feed(processor, quiet, options.silence_ms / 20 + 1);
    require(turn.completed && !turn.samples.empty(), "Capture did not complete after encoder saturation");
}

void test_scoring_resumes_after_slow_encoder_reset() {
    constexpr std::size_t capacity = 4;
    const float pcm[capacity] = {};
    qvac::conversation::detail::AmphionLiveQueue queue(capacity);
    using Frame = qvac::conversation::detail::AmphionLiveQueue::Frame;
    Frame frame;
    queue.push(pcm, capacity, false);
    queue.push(pcm, capacity, false);
    queue.push(pcm, 1, false);
    require(queue.take(frame) && frame.discontinuity, "A backlog did not schedule encoder recovery");
    // Feed several queue windows while the worker is still priming.
    constexpr int stalled_windows = 5;
    for (int i = 0; i < stalled_windows; ++i) {
        require(queue.push(pcm, capacity, true).duration_fallback, "Recovery stopped offering duration fallback");
    }
    queue.resume_after_reset();
    require(!queue.push(pcm, 1, true).duration_fallback, "Slow recovery scheduled another reset");
    require(queue.take(frame) && frame.active && !frame.discontinuity && frame.samples.size() == 1,
            "Recovery replayed stale PCM or reset again");
    queue.publish(frame.generation, 0.8f);
    require(queue.push(pcm, 0, true).score.value_or(0.0f) == 0.8f, "Learned scoring did not resume");
}

class CaptureLengthRecognizer final : public Recognizer {
public:
    explicit CaptureLengthRecognizer(bool native) : native_(native) {}

    std::string transcribe(const Audio & audio, Cancellation &) override {
        return std::to_string(audio.samples.size());
    }

    std::unique_ptr<RecognitionStream> start_stream(const TranscriptCallback &) override {
        return native_ ? std::make_unique<Stream>() : nullptr;
    }

private:
    struct Stream final : RecognitionStream {
        void push(const Audio &, Cancellation &) override {}
        std::string finish(Cancellation &) override { return "provisional"; }
    };
    bool native_;
};

void test_final_recognition_uses_trimmed_capture() {
    constexpr int spoken_frames = 20;
    constexpr int endpoint_frames = 40;
    constexpr int retained_tail_frames = 10;
    CaptureOptions options;
    options.adaptive_threshold = false;
    options.preroll_ms = 0;
    options.silence_ms = endpoint_frames * 20;
    const auto speech = tone(0.1f, 200);
    const std::vector<float> silence(frame_samples);
    for (bool native : {false, true}) {
        DuplexCaptureProcessor capture(options);
        CaptureLengthRecognizer recognizer(native);
        Cancellation session;
        LiveInputTranscription input(recognizer, session, {});
        feed(capture, silence, options.priming_ms / 20);
        for (int index = 0; index < spoken_frames + endpoint_frames; ++index) {
            const auto & frame = index < spoken_frames ? speech : silence;
            require(input.observe(capture.push(frame.data(), frame.size())), "Capture was rejected");
        }
        const auto expected = (spoken_frames + retained_tail_frames) * frame_samples;
        require(input.take(1) == std::to_string(expected), "Final ASR received the untrimmed endpoint pause");
    }
}

void test_speech_during_priming_is_retained() {
    CaptureOptions options;
    DuplexCaptureProcessor processor(options);
    const std::vector<float> silence(frame_samples);
    const auto speech = tone(0.1f, 200);
    feed(processor, silence, 2);
    feed(processor, speech, 23);
    require(processor.ready(), "Readiness occurs after priming while speech is in progress");
    const auto turn = feed(processor, silence, 75);
    require(turn.completed, "Speech started before readiness completes normally");
    const auto expected_samples = frame_samples * 23;
    require(static_cast<std::size_t>(std::count_if(turn.samples.begin(), turn.samples.end(), [](float sample) { return std::abs(sample) > 0.001f; })) > expected_samples * 9 / 10,
            "Priming must not throw away the first spoken samples");
}

void test_priming_preserves_multiple_turn_boundaries() {
    CaptureOptions options;
    options.minimum_speech_ms = 20;
    options.silence_ms = 100;
    options.preroll_ms = 0;
    options.adaptive_threshold = false;
    DuplexCaptureProcessor processor(options);
    const std::vector<float> silence(frame_samples);
    const auto first = tone(0.1f, 200);
    const auto second = tone(0.2f, 733);
    constexpr int priming_frames = 25;
    constexpr int second_onset_frame = 6;
    std::vector<CaptureUpdate> events;
    for (int frame = 0; frame < priming_frames; ++frame) {
        const auto & pcm = frame == 0 ? first : frame == second_onset_frame ? second : silence;
        auto updates = processor.push_updates(pcm.data(), pcm.size());
        for (auto & update : updates) events.push_back(std::move(update));
    }
    bool active = false;
    int starts = 0, completed = 0, ready = 0;
    for (const auto & event : events) {
        ready += event.became_ready;
        if (event.speech_started) {
            require(!active, "Priming replay mixed a second onset into an unfinished transcription");
            active = true;
            ++starts;
        }
        if (!event.live_samples.empty()) require(active, "Priming PCM arrived without an onset");
        if (!event.completed) continue;
        require(active, "Priming completion arrived without a matching onset");
        const auto & expected = completed == 0 ? first : second;
        require(event.samples.size() >= expected.size() &&
            std::equal(expected.begin(), expected.end(), event.samples.begin()), "Priming reordered or dropped initial speech PCM");
        require(event.live_samples == event.samples, "Priming combined PCM from separate utterances");
        ++completed;
        active = false;
    }
    require(ready == 1 && starts == 2 && completed == 2 && !active,
        "Priming did not emit two ordered and complete speech turns after readiness");
}

void test_echo_search_ignores_only_silent_delay_windows() {
    constexpr std::size_t delay_samples = frame_samples * 3;
    std::vector<float> reference(frame_samples * 8);
    require(!capture_detail::find_echo_search_window(reference, frame_samples, delay_samples),
        "A zero-filled playback reference still enters correlation search");
    reference.front() = 0.25f;
    require(!capture_detail::find_echo_search_window(reference, frame_samples, delay_samples),
        "Audible reference older than the delay window kept silent correlation search active");
    const auto first_start = reference.size() - frame_samples - delay_samples;
    reference[first_start] = 0.25f;
    const auto tail = capture_detail::find_echo_search_window(reference, frame_samples, delay_samples);
    require(tail && tail->first_start == first_start && tail->last_start == reference.size() - frame_samples,
        "Silent device callbacks prematurely hid an audible delayed echo reference");
    reference[first_start] = 0;
    reference.back() = 0.25f;
    require(bool(capture_detail::find_echo_search_window(reference, frame_samples, delay_samples)),
        "Audible playback at the end of the search window was ignored");
}

void test_delayed_echo_after_audible_playback_ends() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.minimum_speech_ms = 20;
    options.silence_ms = 100;
    options.threshold = 0.003f;
    options.adaptive_threshold = false;
    DuplexCaptureProcessor processor(options);
    const std::vector<float> silence(frame_samples);
    processor.push(silence.data(), silence.size());
    processor.set_responding(true);
    const auto playback = tone(0.3f, 211);
    processor.record_playback(playback.data(), playback.size(), capture_sample_rate);
    constexpr int delayed_frames = 4;
    for (int frame = 0; frame < delayed_frames; ++frame) {
        processor.record_playback(silence.data(), silence.size(), capture_sample_rate);
    }
    auto echo = playback;
    for (auto & sample : echo) sample *= 0.4f;
    const auto tail = processor.push(echo.data(), echo.size());
    require(!tail.interrupted && !tail.speech_started && tail.live_samples.empty(),
        "Delayed audible playback tail became user speech after zero-filled output callbacks");
    constexpr int expired_delay_frames = 25;
    const auto ambient = tone(0.002f, 107);
    for (int frame = 0; frame < expired_delay_frames; ++frame) {
        processor.record_playback(silence.data(), silence.size(), capture_sample_rate);
        require(!processor.push(ambient.data(), ambient.size()).interrupted,
            "Ambient noise interrupted the answer after the playback tail expired");
    }
    const auto speech = tone(0.1f, 733);
    const auto user = processor.push(speech.data(), speech.size());
    require(user.interrupted && user.speech_started && !user.live_samples.empty(),
        "Silent playback callbacks prevented a fresh user interruption");
}

void test_interrupt_preserves_the_new_turn() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.adaptive_threshold = false;
    options.silence_ms = 200;
    options.minimum_speech_ms = 100;
    DuplexCaptureProcessor processor(options);
    const std::vector<float> silence(frame_samples);
    processor.push(silence.data(), silence.size());
    processor.set_responding(true);
    const auto speech = tone(0.1f, 200);
    int interruptions = 0;
    for (int frame = 0; frame < 10; ++frame) interruptions += processor.push(speech.data(), speech.size()).interrupted;
    require(interruptions == 1, "One voiced onset interrupts the answer exactly once");
    processor.set_responding(false);
    const auto turn = feed(processor, silence, 10);
    require(turn.completed && !turn.samples.empty(), "Interrupted reply must not discard new user speech");
    require(std::any_of(turn.samples.begin(), turn.samples.end(), [](float sample) { return sample > 0.09f; }), "First word PCM survives interruption");
}

void test_echo_rejection_and_double_talk() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.adaptive_threshold = false;
    options.threshold = 0.003f;
    DuplexCaptureProcessor processor(options);
    const std::vector<float> silence(frame_samples);
    processor.push(silence.data(), silence.size());
    processor.set_responding(true);
    std::vector<std::vector<float>> playback;
    int interruptions = 0;
    constexpr int echo_delay_samples = frame_samples * 3 + 3;
    constexpr float echo_gain = 0.4f;
    for (int frame = 0; frame < 40; ++frame) {
        auto reference = tone(0.3f, 211, frame * frame_samples);
        const auto upper = tone(0.07f, 1237, frame * frame_samples);
        for (std::size_t index = 0; index < reference.size(); ++index) reference[index] += upper[index];
        playback.push_back(reference);
        processor.record_playback(reference.data(), reference.size(), capture_sample_rate);
        auto microphone = silence;
        for (std::size_t index = 0; index < microphone.size(); ++index) {
            const auto position = static_cast<std::size_t>(frame) * frame_samples + index;
            if (position >= echo_delay_samples) {
                const auto source = position - echo_delay_samples;
                microphone[index] = echo_gain * playback[source / frame_samples][source % frame_samples];
            }
        }
        if (frame >= 25) {
            const auto user = tone(0.025f, 733, frame * frame_samples);
            for (std::size_t index = 0; index < microphone.size(); ++index) microphone[index] += user[index];
        }
        const auto update = processor.push(microphone.data(), microphone.size());
        if (frame < 25 && update.interrupted) throw std::runtime_error("Delayed and scaled speaker echo interrupted at frame " + std::to_string(frame));
        interruptions += update.interrupted;
    }
    require(interruptions == 1, "Real new speech remains detectable on top of louder echo");
}

void test_voice_processed_input_is_not_filtered_again() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.minimum_speech_ms = 60;
    options.adaptive_threshold = false;
    DuplexCaptureProcessor processor(options, true);
    const std::vector<float> silence(frame_samples);
    feed(processor, silence, 1);
    processor.set_responding(true);
    const auto speech = tone(0.1f, 211);
    CaptureUpdate update;
    for (int frame = 0; frame < 3; ++frame) {
        processor.record_playback(speech.data(), speech.size(), capture_sample_rate);
        update = processor.push(speech.data(), speech.size());
    }
    require(update.interrupted, "Voice-processed speech must still interrupt");
    require(update.live_samples.size() >= speech.size() &&
        std::equal(speech.begin(), speech.end(), update.live_samples.end() - speech.size()),
        "Voice-processed speech must reach recognition without reference subtraction");
}

void test_noise_and_explicit_fixed_threshold() {
    CaptureOptions options;
    options.priming_ms = 100;
    DuplexCaptureProcessor processor(options);
    const auto noise = tone(0.003f, 111);
    feed(processor, noise, 5);
    processor.set_responding(true);
    for (int frame = 0; frame < 100; ++frame) require(!processor.push(noise.data(), noise.size()).interrupted, "Steady calibration noise is not a new user response");
    options.adaptive_threshold = false;
    DuplexCaptureProcessor fixed(options);
    const std::vector<float> silence(frame_samples);
    feed(fixed, silence, 5);
    require(fixed.effective_threshold() == options.threshold, "Explicit fixed threshold remains unchanged");
    const auto quiet = tone(0.004f, 200);
    feed(fixed, quiet, 25);
    require(!feed(fixed, silence, 75).completed, "Fixed threshold remains available for a noisy microphone");
}

void test_playback_tail_is_not_a_new_user_turn() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.adaptive_threshold = false;
    options.threshold = 0.003f;
    DuplexCaptureProcessor processor(options);
    const std::vector<float> silence(frame_samples);
    processor.push(silence.data(), silence.size());
    for (int frame = 0; frame < 25; ++frame) {
        const auto playback = tone(0.1f, 211, frame * frame_samples);
        processor.record_playback(playback.data(), playback.size(), capture_sample_rate);
        auto echo = playback;
        for (auto & sample : echo) sample *= 0.4f;
        require(!processor.push(echo.data(), echo.size()).completed, "Speaker tail must stay out of idle microphone capture");
    }
    require(!feed(processor, silence, 75).completed, "Playback echo must not become a new turn after the bot stops responding");
}

void test_neural_gate_rejects_loud_non_speech() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.silence_ms = 200;
    float probability = 0.05f;
    options.speech_probability = [&](const float *, std::size_t) { return probability; };
    DuplexCaptureProcessor processor(options);
    const std::vector<float> silence(frame_samples);
    processor.push(silence.data(), silence.size());
    processor.set_responding(true);
    const auto noise = tone(0.5f, 211);
    for (int frame = 0; frame < 30; ++frame) {
        const auto update = processor.push(noise.data(), noise.size());
        require(!update.interrupted && !update.completed, "Loud rejected non-speech interrupted or created a turn");
    }
    require(!feed(processor, silence, 10).completed, "Rejected cough PCM was submitted to recognition");

    // Simulated uncertain impulses briefly cross the classifier threshold.
    // Their separated onsets must not add up to a speech confirmation.
    for (int burst = 0; burst < 8; ++burst) {
        for (int frame = 0; frame < 3; ++frame) {
            probability = 0.95f;
            const auto update = processor.push(noise.data(), noise.size());
            require(!update.interrupted && !update.completed, "Separated classifier spikes accumulated into speech");
        }
        probability = 0.05f;
        const auto update = processor.push(noise.data(), noise.size());
        require(!update.interrupted && !update.completed, "Rejected noise became an accepted turn");
    }
    require(!feed(processor, silence, 10).completed, "Classifier spikes were submitted to recognition");
}

void test_neural_gate_preserves_short_speech_and_resets() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.silence_ms = 200;
    float probability = -1;
    int resets = 0;
    options.speech_probability = [&](const float *, std::size_t) { return probability; };
    options.speech_probability_reset = [&] { ++resets; };
    DuplexCaptureProcessor processor(options);
    const std::vector<float> silence(frame_samples);
    processor.push(silence.data(), silence.size());
    processor.set_responding(true);
    processor.set_responding(true);
    require(resets == 1, "A continuing response unnecessarily reset streaming VAD state");
    const auto first_word = tone(0.2f, 233);
    for (int frame = 0; frame < 2; ++frame) {
        require(!processor.push(first_word.data(), first_word.size()).interrupted,
                "Pending classifier input interrupted before speech confirmation");
    }
    probability = 0.95f;
    for (int frame = 0; frame < 9; ++frame) {
        require(!processor.push(first_word.data(), first_word.size()).interrupted,
                "Neural interruption ignored the configured speech duration");
    }
    require(processor.push(first_word.data(), first_word.size()).interrupted,
            "A short confirmed word did not interrupt after two hundred milliseconds");
    probability = 0;
    const auto turn = feed(processor, silence, 10);
    require(turn.completed && !turn.samples.empty(), "Confirmed short speech was dropped after interruption");
    const auto expected = first_word.size() * 12;
    const auto retained = std::count_if(turn.samples.begin(), turn.samples.end(), [](float sample) { return std::abs(sample) > 0.001f; });
    require(static_cast<std::size_t>(retained) > expected * 9 / 10,
            "Classifier warmup discarded the new word's initial PCM");
    require(resets == 2, "Completed utterance did not reset streaming VAD state");
    for (int frame = 0; frame < 20; ++frame) {
        const auto update = processor.push(first_word.data(), first_word.size());
        require(!update.interrupted && !update.completed, "Prior speech probability leaked into a later noise turn");
    }
}

void test_neural_short_turn_completes_long_interruption_setting() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.silence_ms = 200;
    options.interruption_speech_ms = 1000;
    float probability = 0;
    options.speech_probability = [&](const float *, std::size_t) { return probability; };
    DuplexCaptureProcessor processor(options);
    const std::vector<float> silence(frame_samples);
    processor.push(silence.data(), silence.size());
    processor.set_responding(true);
    probability = 0.95f;
    const auto speech = tone(0.1f, 233);
    for (int frame = 0; frame < 10; ++frame) {
        require(!processor.push(speech.data(), speech.size()).interrupted, "Configured longer confirmation was ignored");
    }
    probability = 0;
    const auto turn = feed(processor, silence, 10);
    require(turn.completed && turn.interrupted && !turn.samples.empty(),
            "An accepted short turn waited behind the old response instead of interrupting on completion");
}

void test_neural_gate_validates_threshold_and_probability() {
    CaptureOptions options;
    options.speech_probability_threshold = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { DuplexCaptureProcessor invalid(options); });
    options.speech_probability_threshold = 0.7f;
    options.priming_ms = 0;
    float probability = 0.65f;
    options.speech_probability = [&](const float *, std::size_t) { return probability; };
    DuplexCaptureProcessor processor(options);
    const auto speech = tone(0.1f, 211);
    processor.set_responding(true);
    for (int frame = 0; frame < 15; ++frame) {
        require(!processor.push(speech.data(), speech.size()).interrupted, "Custom classifier threshold was ignored");
    }
    probability = std::numeric_limits<float>::quiet_NaN();
    bool failed = false;
    try { processor.push(speech.data(), speech.size()); }
    catch (const std::runtime_error &) { failed = true; }
    require(failed, "Invalid classifier output silently disabled microphone speech detection");
}

void test_invalid_frames() {
    DuplexCaptureProcessor processor({});
    rejects([&] { processor.push(nullptr, 1); });
    std::vector<float> oversized(frame_samples + 1);
    rejects([&] { processor.push(oversized.data(), oversized.size()); });
    std::vector<float> invalid(frame_samples, std::numeric_limits<float>::quiet_NaN());
    rejects([&] { processor.push(invalid.data(), invalid.size()); });
}

void test_live_speech_deltas_preserve_onset_and_reset() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.minimum_speech_ms = 60;
    options.silence_ms = 100;
    options.adaptive_threshold = false;
    DuplexCaptureProcessor processor(options);
    const auto speech = tone(0.1f, 211);
    const std::vector<float> silence(frame_samples);
    for (int turn = 0; turn < 2; ++turn) {
        require(processor.push(silence.data(), silence.size()).live_samples.empty(),
                "Silence generated a provisional speech stream");
        std::vector<float> streamed;
        int starts = 0;
        CaptureUpdate completed;
        for (int frame = 0; frame < 11; ++frame) {
            const auto & pcm = frame < 6 ? speech : silence;
            auto update = processor.push(pcm.data(), pcm.size());
            starts += update.speech_started;
            streamed.insert(streamed.end(), update.live_samples.begin(), update.live_samples.end());
            if (frame < 2) require(streamed.empty(), "Unconfirmed onset reached live recognition");
            if (update.completed) completed = std::move(update);
        }
        require(starts == 1 && completed.completed && streamed == completed.samples,
                "Live speech deltas dropped onset PCM, duplicated frames, or failed to reset between turns");
    }
}

void test_live_speech_waits_for_confirmed_interruption() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.minimum_speech_ms = 60;
    options.interruption_speech_ms = 200;
    options.speech_probability = [](const float *, std::size_t) { return 1.0f; };
    DuplexCaptureProcessor processor(options);
    processor.set_responding(true);
    const auto speech = tone(0.1f, 211);
    for (int frame = 0; frame < 9; ++frame) {
        require(processor.push(speech.data(), speech.size()).live_samples.empty(),
                "Live recognition started before interruption was confirmed");
    }
    const auto update = processor.push(speech.data(), speech.size());
    require(update.interrupted && update.speech_started && update.live_samples.size() == frame_samples * 10,
            "Confirmed interruption failed to stream its retained onset");
}

void test_forced_endpoint_preserves_live_speech_without_silence_crop() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.minimum_speech_ms = 60;
    options.adaptive_threshold = false;
    DuplexCaptureProcessor processor(options);
    require(!processor.force_endpoint().completed, "An empty capture was forced into a user turn");
    const auto speech = tone(0.1f, 211);
    std::vector<float> streamed;
    constexpr int spoken_frames = 15;
    for (int frame = 0; frame < spoken_frames; ++frame) {
        const auto update = processor.push(speech.data(), speech.size());
        streamed.insert(streamed.end(), update.live_samples.begin(), update.live_samples.end());
        if (frame == 0) require(!processor.can_endpoint(), "Unconfirmed onset could be force-finalized");
    }
    const auto completed = processor.force_endpoint();
    require(completed.completed && !completed.discarded && !completed.interrupted,
            "An assistant boundary failed to finalize the user turn cleanly");
    require(completed.samples.size() == frame_samples * spoken_frames && completed.samples == streamed,
            "Forced finalization trimmed actual speech as though it were trailing silence");
    require(completed.live_samples.empty() && !completed.speech_started,
            "Forced finalization duplicated PCM already delivered to live recognition");
    require(!processor.force_endpoint().completed, "A forced boundary produced the same completed turn twice");
}

void test_interjection_guard_suppresses_continuation_until_pause() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.minimum_speech_ms = 60;
    options.adaptive_threshold = false;
    options.interjection_guard_silence_ms = 100;
    DuplexCaptureProcessor processor(options);
    const auto speech = tone(0.1f, 211);
    const std::vector<float> silence(frame_samples);
    feed(processor, speech, 5);
    require(processor.force_endpoint().completed, "The correction did not acquire a user boundary");
    processor.set_responding(true);
    for (int frame = 0; frame < 10; ++frame) {
        const auto update = processor.push(speech.data(), speech.size());
        require(!update.interrupted && !update.completed && update.live_samples.empty(),
                "The interrupted user's existing speech immediately cancelled the correction");
    }
    const auto playback = tone(0.2f, 733);
    processor.record_playback(playback.data(), playback.size(), capture_sample_rate);
    feed(processor, silence, 5);
    CaptureUpdate resumed;
    for (int frame = 0; frame < 3; ++frame) resumed = processor.push(speech.data(), speech.size());
    require(resumed.interrupted && resumed.speech_started && resumed.live_samples.size() == frame_samples * 3,
            "A fresh user response after the pause did not resume normal interruption");
}

void test_interjection_guard_has_a_bounded_duration() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.minimum_speech_ms = 60;
    options.adaptive_threshold = false;
    options.interjection_guard_silence_ms = 60;
    options.interjection_guard_max_ms = 200;
    DuplexCaptureProcessor processor(options);
    const auto speech = tone(0.1f, 211);
    feed(processor, speech, 3);
    processor.force_endpoint();
    processor.set_responding(true);
    const auto playback = tone(0.2f, 733);
    processor.record_playback(playback.data(), playback.size(), capture_sample_rate);
    for (int frame = 0; frame < 10; ++frame) {
        require(!processor.push(speech.data(), speech.size()).interrupted,
                "The interjection guard ended before its configured maximum");
    }
    CaptureUpdate resumed;
    for (int frame = 0; frame < 3; ++frame) resumed = processor.push(speech.data(), speech.size());
    require(resumed.interrupted, "Continuous speech was blocked indefinitely by the assistant's correction");
}

void test_interjection_waits_for_audible_playback() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.minimum_speech_ms = 60;
    options.adaptive_threshold = false;
    options.interjection_guard_silence_ms = 100;
    options.interjection_guard_max_ms = 200;
    DuplexCaptureProcessor processor(options);
    const auto speech = tone(0.1f, 211);
    const auto playback = tone(0.2f, 733);
    const std::vector<float> silence(frame_samples);
    // Playback from an earlier response cannot arm a later interjection.
    processor.record_playback(playback.data(), playback.size(), capture_sample_rate);
    feed(processor, speech, 3);
    processor.force_endpoint();
    processor.set_responding(true);
    for (int frame = 0; frame < 200; ++frame) {
        processor.record_playback(silence.data(), silence.size(), capture_sample_rate);
        const auto update = processor.push(speech.data(), speech.size());
        require(!update.interrupted && !update.completed && update.live_samples.empty(),
                "Continuation cancelled an interjection during delayed synthesis or a silent playback underrun");
    }
    // A pause before the user can hear the assistant does not release protection.
    feed(processor, silence, 10);
    for (int frame = 0; frame < 10; ++frame) {
        require(!processor.push(speech.data(), speech.size()).interrupted,
                "A pre-playback pause allowed continuation to cancel the unheard correction");
    }
    processor.record_playback(playback.data(), playback.size(), capture_sample_rate);
    for (int frame = 0; frame < 10; ++frame) {
        require(!processor.push(speech.data(), speech.size()).interrupted,
                "Pre-playback waiting consumed the audible continuation guard");
    }
    CaptureUpdate resumed;
    for (int frame = 0; frame < 3; ++frame) resumed = processor.push(speech.data(), speech.size());
    require(resumed.interrupted, "Continuous speech did not regain barge-in after the audible guard maximum");
}

void test_interjection_response_end_releases_guard() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.minimum_speech_ms = 60;
    options.adaptive_threshold = false;
    DuplexCaptureProcessor processor(options);
    const auto speech = tone(0.1f, 211);
    const auto playback = tone(0.2f, 733);
    const std::vector<float> silence(frame_samples);
    for (bool audible : {false, true}) {
        feed(processor, speech, 3);
        require(processor.force_endpoint().completed, "A later turn inherited an old interjection guard");
        processor.set_responding(true);
        if (audible) processor.record_playback(playback.data(), playback.size(), capture_sample_rate);
        feed(processor, speech, 2);
        // Failed, cancelled, and empty responses all finish through this API.
        processor.set_responding(false);
        processor.set_responding(true);
        CaptureUpdate resumed;
        for (int frame = 0; frame < 3; ++frame) resumed = processor.push(speech.data(), speech.size());
        require(resumed.interrupted && resumed.live_samples.size() == frame_samples * 3,
                "An ended response suppressed the next turn or retained guarded continuation PCM");
        processor.set_responding(false);
        feed(processor, silence, 75);
    }
}

struct InterjectionRecognizer : Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override { return "The user is still speaking."; }
};

struct UnusedInterjectionModel : LanguageModel {
    void generate(const std::vector<Message> &, const TokenCallback &, Cancellation &) override {
        throw std::runtime_error("An accepted interjection must use its approved text");
    }
};

struct DelayedInterjectionSynthesizer : Synthesizer {
    std::function<void()> before_audio;
    void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
        before_audio();
        const auto playback = tone(0.2f, 733);
        emit(playback.data(), playback.size(), capture_sample_rate);
    }
};

void test_pipeline_interjection_survives_delayed_synthesis() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.minimum_speech_ms = 60;
    options.adaptive_threshold = false;
    DuplexCaptureProcessor capture(options);
    const auto speech = tone(0.1f, 211);
    feed(capture, speech, 3);
    require(capture.force_endpoint().completed, "The pipeline interjection did not acquire the speaking turn");
    capture.set_responding(true);
    Cancellation cancellation;
    const auto continue_speaking = [&](int frames) {
        for (int frame = 0; frame < frames; ++frame) {
            const auto update = capture.push(speech.data(), speech.size());
            if (update.interrupted) cancellation.interrupt();
            require(!update.completed && update.live_samples.empty(),
                    "Existing speech leaked into a new user turn while the interjection was unheard");
        }
    };
    InterjectionRecognizer recognizer;
    UnusedInterjectionModel model;
    DelayedInterjectionSynthesizer synthesizer;
    constexpr int delayed_synthesis_frames = 250;
    synthesizer.before_audio = [&] { continue_speaking(delayed_synthesis_frames); };
    Pipeline pipeline(recognizer, model, synthesizer);
    bool audible = false;
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float * samples, std::size_t count, int rate) {
        // Delivery may enqueue PCM before the playback device consumes it.
        continue_speaking(20);
        capture.record_playback(samples, count, rate);
        audible = true;
        continue_speaking(10);
        return !cancellation.cancelled();
    };
    const auto result = pipeline.run_interjection("The user is still speaking.", "Please pause.", cancellation, callbacks);
    require(audible && !result.cancelled && result.reply == "Please pause.",
            "The real pipeline cancelled its interjection before delayed synthesis became audible");
    const std::vector<float> silence(frame_samples);
    feed(capture, silence, 13);
    CaptureUpdate fresh;
    for (int frame = 0; frame < 3; ++frame) fresh = capture.push(speech.data(), speech.size());
    require(fresh.interrupted, "Fresh user speech after the heard interjection did not regain barge-in");
}

void test_forced_endpoint_can_leave_barge_in_unguarded() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.minimum_speech_ms = 60;
    options.adaptive_threshold = false;
    DuplexCaptureProcessor processor(options);
    const auto speech = tone(0.1f, 211);
    feed(processor, speech, 3);
    processor.force_endpoint(false);
    processor.set_responding(true);
    CaptureUpdate resumed;
    for (int frame = 0; frame < 3; ++frame) resumed = processor.push(speech.data(), speech.size());
    require(resumed.interrupted, "An explicitly unguarded boundary changed normal user interruption");
    options.interjection_guard_silence_ms = 0;
    rejects([&] { DuplexCaptureProcessor invalid(options); });
    options.interjection_guard_silence_ms = 500;
    options.interjection_guard_max_ms = 400;
    rejects([&] { DuplexCaptureProcessor invalid(options); });
}
void run_replay(const std::vector<float> & mic, const std::vector<float> & playback,
                CaptureOptions options, const char * label) {
    const std::vector<float> quiet(frame_samples);
    DuplexCaptureProcessor processor(options);
    processor.push(quiet.data(), quiet.size());
    processor.set_responding(true);
    const auto replay_start = AudioClock::now();
    std::optional<float> max_score;
    for (std::size_t offset = 0; offset < mic.size(); offset += frame_samples) {
        const auto count = std::min(frame_samples, mic.size() - offset);
        const auto milliseconds = (offset + count) * milliseconds_per_second / capture_sample_rate;
        if (options.playback_yield) std::this_thread::sleep_until(replay_start + std::chrono::milliseconds(milliseconds));
        processor.record_playback(playback.data() + offset, count, capture_sample_rate);
        const auto update = processor.push(mic.data() + offset, count);
        if (update.playback_yield_score) max_score = std::max(max_score.value_or(0.0f), *update.playback_yield_score);
        if (update.interrupted) {
            std::cout << label << ": interrupted at " << milliseconds << " ms from WAV start\n";
            if (max_score) std::cout << "Peak yield probability: " << *max_score << '\n';
            return;
        }
    }
    std::cout << label << ": no interruption\n";
    if (max_score) std::cout << "Peak yield probability: " << *max_score << '\n';
}

void use_replay_classifier(CaptureOptions & options, const std::string & path) {
    if (path.empty() || path == "-") return;
#ifdef CONVERSATION_REPLAY_HAS_SILERO
    auto classifier = make_speech_classifier(path);
    options.speech_probability = [classifier](const float * pcm, std::size_t count) {
        return classifier->process(pcm, count);
    };
    options.speech_probability_reset = [classifier] { classifier->reset(); };
#else
    throw std::invalid_argument("This replay executable was built without the Silero adapter");
#endif
}

void replay_files(int argc, const char * const * argv) {
    const std::string mode = argv[1];
    const bool learned = mode == "--replay-amphionlive";
    if ((mode != "--replay" && !learned) || (learned ? argc < 6 || argc > 8 : argc < 4 || argc > 5)) {
        throw std::invalid_argument("Usage: test-conversation-duplex-capture --replay MIC.wav PLAYBACK.wav [SILERO.bin]\n"
            "       test-conversation-duplex-capture --replay-amphionlive MIC.wav PLAYBACK.wav ENCODER.gguf HEAD.gguf [SILERO.bin|-] [BACKEND]");
    }
    CaptureOptions options;
    options.priming_ms = 0;
    options.adaptive_threshold = false;
    const int classifier_arg = learned ? 6 : 4;
    if (argc > classifier_arg) use_replay_classifier(options, argv[classifier_arg]);
    const auto mic = read_audio_file(argv[2], options.maximum_utterance_ms);
    const auto playback = read_audio_file(argv[3], options.maximum_utterance_ms);
    if (mic.empty() || mic.size() != playback.size()) {
        throw std::invalid_argument("Replay requires nonempty microphone and playback tracks on the same timeline");
    }
    run_replay(mic, playback, options, "Legacy");
    options.playback_barge_in_ms = replay_gate_ms;
    run_replay(mic, playback, options, "Playback gate (400 ms)");
    if (learned) {
#ifdef CONVERSATION_REPLAY_HAS_SILERO
        AmphionLiveConfig config;
        config.encoder_path = argv[4];
        config.yield_path = argv[5];
        if (argc > 7) config.backend = argv[7];
        options.playback_barge_in_ms = 0;
        options.playback_yield = make_amphionlive_barge_in(config);
        run_replay(mic, playback, options, "AmphionLive");
#else
        throw std::invalid_argument("This replay executable was built without AmphionLive");
#endif
    }
}
}

int main(int argc, char ** argv) {
    try {
        if (argc > 1) {
            replay_files(argc, argv);
            return 0;
        }
        test_quiet_first_words();
        test_playback_barge_in();
        test_learned_barge_in_accepts_a_short_candidate(600);
        test_learned_barge_in_accepts_a_short_candidate(100);
        test_learned_barge_in_keeps_speech_after_pending_endpoint();
        test_encoder_backlog_falls_back_to_duration();
        test_scoring_resumes_after_slow_encoder_reset();
        test_final_recognition_uses_trimmed_capture();
        test_speech_during_priming_is_retained();
        test_priming_preserves_multiple_turn_boundaries();
        test_echo_search_ignores_only_silent_delay_windows();
        test_delayed_echo_after_audible_playback_ends();
        test_interrupt_preserves_the_new_turn();
        test_echo_rejection_and_double_talk();
        test_voice_processed_input_is_not_filtered_again();
        test_noise_and_explicit_fixed_threshold();
        test_playback_tail_is_not_a_new_user_turn();
        test_neural_gate_rejects_loud_non_speech();
        test_neural_gate_preserves_short_speech_and_resets();
        test_neural_short_turn_completes_long_interruption_setting();
        test_neural_gate_validates_threshold_and_probability();
        test_invalid_frames();
        test_live_speech_deltas_preserve_onset_and_reset();
        test_live_speech_waits_for_confirmed_interruption();
        test_forced_endpoint_preserves_live_speech_without_silence_crop();
        test_interjection_guard_suppresses_continuation_until_pause();
        test_interjection_guard_has_a_bounded_duration();
        test_interjection_waits_for_audible_playback();
        test_interjection_response_end_releases_guard();
        test_pipeline_interjection_survives_delayed_synthesis();
        test_forced_endpoint_can_leave_barge_in_unguarded();
        std::cout << "Duplex capture tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
