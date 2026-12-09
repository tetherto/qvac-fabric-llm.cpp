#include "audio.h"
#include "playback_progress.h"
#include "speech_outcome.h"
#include "word_prefix.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace qvac::conversation::app;
namespace {
void require(bool condition, const char * message) { if (!condition) throw std::runtime_error(message); }
template<class F> void rejects(F action) {
    try { action(); } catch (const std::exception &) { return; }
    throw std::runtime_error("Expected audio error");
}
class TemporaryFile {
public:
    TemporaryFile() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("qvac-conversation-audio-" + std::to_string(stamp) + ".wav");
    }
    ~TemporaryFile() { std::error_code ignored; std::filesystem::remove(path, ignored); }
    std::filesystem::path path;
};

std::string file_bytes(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "Could not read WAV test fixture");
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void test_recording_rejects_input_aliases() {
    TemporaryFile source, hard_link, symlink, separate;
    std::atomic<bool> stop{false};
    const std::vector<float> pcm(capture_sample_rate / 10, 0.25f);
    {
        AudioOutput recording(false, -1, source.path.string(), stop);
        recording.write(pcm.data(), pcm.size(), capture_sample_rate);
    }
    const auto original = file_bytes(source.path);
    const auto try_alias = [&](const std::filesystem::path & destination) {
        AudioOutput output(false, -1, destination.string(), stop, {}, source.path.string());
        rejects([&] { output.write(pcm.data(), pcm.size(), capture_sample_rate); });
        require(file_bytes(source.path) == original, "Output alias changed the input WAV bytes");
    };
    try_alias(source.path);
    std::filesystem::create_hard_link(source.path, hard_link.path);
    try_alias(hard_link.path);
    std::error_code link_error;
    std::filesystem::create_symlink(source.path, symlink.path, link_error);
#ifndef _WIN32
    require(!link_error, "Could not create symlink regression fixture");
#endif
    if (!link_error) try_alias(symlink.path);
    {
        AudioOutput output(false, -1, separate.path.string(), stop, {}, source.path.string());
        output.write(pcm.data(), pcm.size(), capture_sample_rate);
    }
    require(file_bytes(separate.path) == original && file_bytes(source.path) == original,
            "A distinct WAV recording did not preserve the input");
}

void test_headless_recording() {
    TemporaryFile file;
    std::atomic<bool> stop{false};
    const std::vector<float> pcm(capture_sample_rate / 2, 0.25f);
    {
        AudioOutput output(false, -1, file.path.string(), stop);
        output.write(pcm.data(), pcm.size() / 2, capture_sample_rate);
        output.write(pcm.data(), pcm.size() / 2, capture_sample_rate);
        output.drain();
        rejects([&] { output.write(pcm.data(), pcm.size(), capture_sample_rate * 2); });
    }
    const auto decoded = read_audio_file(file.path.string(), 1000);
    require(decoded.size() == pcm.size(), "WAV sample count roundtrip");
    require(std::abs(decoded.front() - 0.25f) < 0.0001f, "float WAV amplitude roundtrip");
    rejects([&] { read_audio_file(file.path.string(), 100); });
    rejects([&] { read_audio_file(file.path.string(), 0); });
    rejects([&] { read_audio_file(file.path.string() + ".missing", 1000); });
    AudioOutput silent(false, -1, {}, stop);
    silent.enable_word_feedback(true);
    int progress_events = 0;
    silent.set_speech_progress([&](std::size_t, std::size_t) { ++progress_events; });
    silent.mark_speech_boundary(12, false);
    silent.write(pcm.data(), pcm.size(), capture_sample_rate);
    silent.mark_speech_boundary(12, true);
    silent.drain();
    require(progress_events == 0, "Headless output must not mark generated speech as audibly played");
    require(silent.take_played_speech().audio.samples.empty(), "Headless synthesis fabricated played PCM for ASR");
    AudioOutput invalid(false, -1, {}, stop);
    rejects([&] { invalid.write(pcm.data(), pcm.size(), 0); });
}

void test_played_speech_snapshot_uses_only_audible_frames() {
    PlayedSpeechBuffer buffer;
    buffer.enable(true);
    std::vector<float> samples(300);
    for (std::size_t frame = 0; frame < samples.size(); ++frame) samples[frame] = static_cast<float>(frame);
    buffer.mark(10, false, 0);
    buffer.mark(10, true, 100);
    buffer.mark(30, false, 100);
    buffer.mark(30, true, 200);
    buffer.mark(45, false, 200);
    buffer.mark(45, true, 300);
    buffer.append(samples.data(), samples.size(), 100, 0);
    buffer.advance(150);
    const auto played = buffer.take(150);
    require(played.text_begin == 11 && played.text_end == 30 && played.audio.sample_rate == 100 &&
            played.audio.samples.size() == 50 && played.audio.samples.front() == 100 && played.audio.samples.back() == 149,
            "Word refinement captured queued audio or the wrong original segment offsets");
    require(buffer.take(160).audio.samples.empty(), "An active played prefix was returned more than once");
}

void test_played_speech_snapshot_survives_interruption_reset() {
    PlayedSpeechBuffer buffer;
    buffer.enable(true);
    const std::vector<float> first(200, 0.25f), next(100, 0.5f);
    buffer.mark(30, false, 0);
    buffer.append(first.data(), first.size(), 100, 0);
    buffer.interrupt(70);
    buffer.append(next.data(), next.size(), 100, 200);
    buffer.reset();
    buffer.mark(15, false, 0);
    buffer.append(next.data(), next.size(), 100, 0);
    const auto frozen = buffer.take(20);
    require(frozen.text_begin == 0 && frozen.text_end == 30 && frozen.audio.samples.size() == 70 &&
            frozen.audio.samples.back() == first.back(), "Interruption lost its frozen prefix or included later samples");
    const auto current = buffer.take(20);
    require(current.text_end == 15 && current.audio.samples.size() == 20 && current.audio.samples.front() == next.front(),
            "Taking an older interruption prevented refinement of the next turn");
}

void test_played_speech_snapshot_fails_conservatively() {
    PlayedSpeechBuffer buffer;
    const std::vector<float> pcm(4000, 0.1f);
    buffer.mark(10, false, 0);
    buffer.append(pcm.data(), pcm.size(), 100, 0);
    require(buffer.take(100).audio.samples.empty(), "Disabled word feedback retained audio");
    buffer.enable(true);
    buffer.mark(10, false, 0);
    buffer.append(pcm.data(), 100, 100, 0);
    require(buffer.take(0).audio.samples.empty(), "Queued but unplayed audio was sent for confirmation");
    buffer.reset();
    buffer.mark(10, false, 0);
    buffer.append(pcm.data(), pcm.size(), 100, 0);
    require(buffer.take(3500).audio.samples.empty(), "An evicted segment beginning was replaced by a misleading tail");
    buffer.reset();
    buffer.mark(10, false, 0);
    buffer.append(pcm.data(), 100, 100, 0);
    buffer.mark(10, true, 100);
    require(buffer.take(100).audio.samples.empty(), "Completed speech was incorrectly treated as a partial segment");
}

void test_word_prefix_confirmation_holds_back_uncertain_words() {
    const std::string original = "The quick brown fox jumps.";
    require(original.substr(0, confirmed_word_prefix(original, "the QUICK brown")) == "The quick",
            "Confirmed prefix lost case normalization or included the last potentially completed word");
    require(original.substr(0, confirmed_word_prefix(original, "The quick brow")) == "The",
            "An incomplete recognized word or its uncertain predecessor was confirmed");
    require(confirmed_word_prefix(original, "the wrong brown") == 0 &&
            confirmed_word_prefix(original, "the quick brown fox jumps extra") == 0,
            "Divergent or hallucinated transcript words advanced the heard prefix");
    require(confirmed_word_prefix(original, "the") == 0 && confirmed_word_prefix("I am here.", "I am") == 0,
            "Insufficient recognition evidence advanced playback");
    require(confirmed_word_prefix(original, std::string("the quick") + '\xff' + " brown") == 0,
            "Malformed recognition text was treated as word-boundary evidence");
    const std::string portuguese = u8"**Ol\u00e1**, explica\u00e7\u00e3o em portugu\u00eas.";
    require(portuguese.substr(0, confirmed_word_prefix(portuguese, "OLA EXPLICACAO em")) == u8"**Ol\u00e1**, explica\u00e7\u00e3o",
            "Portuguese accent/case normalization changed original UTF-8 byte offsets");
    const std::string decomposed = u8"Cafe\u0301 portugu\u00eas agora.";
    require(decomposed.substr(0, confirmed_word_prefix(decomposed, u8"caf\u00e9 portugues agora")) == u8"Cafe\u0301 portugu\u00eas",
            "Combining accents were split or mistaken for word boundaries");
}

void test_word_feedback_requires_real_audio_evidence() {
    qvac::conversation::Audio audio;
    audio.samples.assign(capture_sample_rate / 2, 0);
    require(!has_word_feedback_evidence(audio), "Silence was accepted as confirmation evidence");
    std::fill(audio.samples.begin(), audio.samples.end(), 0.1f);
    require(has_word_feedback_evidence(audio), "A sufficiently long audible prefix was rejected");
    audio.samples.resize(capture_sample_rate / 10);
    require(!has_word_feedback_evidence(audio), "A short click was accepted for word confirmation");
    audio.samples.assign(capture_sample_rate / 2, std::numeric_limits<float>::quiet_NaN());
    require(!has_word_feedback_evidence(audio), "Invalid PCM was accepted as evidence");
}

void test_played_prefix_resampling_preserves_audio_extent() {
    qvac::conversation::Audio audio;
    constexpr int source_rate = 24000;
    audio.sample_rate = source_rate;
    audio.samples.assign(source_rate / 2, 0.25f);
    const auto converted = resample_played_speech(audio);
    require(converted.sample_rate == capture_sample_rate && converted.samples.size() <= capture_sample_rate / 2 &&
            converted.samples.size() >= capture_sample_rate / 2 - 32,
            "Played-prefix resampling changed duration or failed to produce ASR-rate PCM");
    require(has_word_feedback_evidence(converted), "Resampling discarded valid audible-prefix energy");
    audio.sample_rate = capture_sample_rate;
    require(resample_played_speech(audio).samples == audio.samples, "Already matching ASR-rate PCM changed unnecessarily");
    audio.sample_rate = 0;
    require(resample_played_speech(audio).samples.empty(), "Invalid sample rate produced alignment audio");
}

void test_speech_outcome_tracks_interrupted_playback() {
    SpeechOutcomeTracker tracker;
    qvac::conversation::TurnResult result;
    tracker.observe(0, 15);
    tracker.observe(15, 35);
    tracker.observe(15, 15);
    result.interrupted = true;
    result.cancelled = true;
    const auto outcome = tracker.finish(true, result);
    require(outcome.status == qvac::conversation::SpeechStatus::interrupted &&
            outcome.spoken_chars == 15 && outcome.speaking_chars == 35,
            "Interruption retains the partially audible segment after the UI highlight clears");
    const auto silent = tracker.finish(false, result);
    require(silent.status == qvac::conversation::SpeechStatus::not_played && !silent.speaking_chars,
            "Headless output has no audible speech");
    SpeechOutcomeTracker before_audio;
    require(before_audio.finish(true, result).speaking_chars == 0,
            "Interruption before audio does not invent a heard segment");
    result.interrupted = false;
    require(tracker.finish(true, result).status == qvac::conversation::SpeechStatus::stopped,
            "Session stop is distinct from user interruption");
    result.cancelled = false;
    tracker.observe(35, 35);
    require(tracker.finish(true, result).spoken_chars == 35,
            "Completed playback includes the final consumed segment");
}

void test_playback_progress_boundaries() {
    PlaybackProgress progress;
    progress.mark(6, false, 0);
    progress.mark(6, true, 100);
    progress.mark(17, false, 100);
    progress.mark(17, true, 200);
    auto current = progress.advance(0);
    require(current.spoken_chars == 0 && current.speaking_chars == 0,
            "Queued synthesis was reported as already playing");
    current = progress.advance(50);
    require(current.spoken_chars == 0 && current.speaking_chars == 6,
            "Partial playback must highlight only its current segment");
    current = progress.advance(100);
    require(current.spoken_chars == 6 && current.speaking_chars == 6,
            "A completed segment must not start a queued successor before its first frame");
    current = progress.advance(150);
    require(current.spoken_chars == 6 && current.speaking_chars == 17,
            "Upcoming generated text was confused with the current audible segment");
    progress.interrupt();
    current = progress.advance(200);
    require(current.spoken_chars == 6 && current.speaking_chars == 6,
            "Interrupted queued frames advanced the completed speech offset");
    progress.reset();
    progress.mark(9, false, 0);
    progress.mark(9, true, 20);
    current = progress.advance(20);
    require(current.spoken_chars == 9 && current.speaking_chars == 9,
            "The next response inherited stale playback boundaries");
    progress.reset();
    progress.mark(5, false, 0);
    progress.mark(5, true, 0);
    current = progress.advance(100);
    require(current.spoken_chars == 0 && current.speaking_chars == 0,
            "A segment without audible PCM was marked spoken");
    progress.mark(15, false, 100);
    progress.mark(15, true, 200);
    current = progress.advance(150);
    require(current.spoken_chars == 0 && current.speaking_chars == 15,
            "A silent filtered segment blocked progress for subsequent audible speech");
    current = progress.advance(200);
    require(current.spoken_chars == 15, "Playback could not finish after a silent segment");
}
void test_cancelled_capture() {
    std::atomic<bool> stop{true};
    bool ready = false;
    const auto audio = capture_turn({}, stop, [&] { ready = true; });
    require(audio.empty() && !ready, "Cancelled capture must not open or announce the microphone");
}

void test_voice_processing_requires_default_devices_and_rate() {
    require(!open_voice_processing_audio(0, -1, capture_sample_rate),
        "Explicit capture devices use the regular audio path");
    require(!open_voice_processing_audio(-1, 0, capture_sample_rate),
        "Explicit playback devices use the regular audio path");
    require(!open_voice_processing_audio(-1, -1, 0),
        "Voice processing requires a known playback rate");
}

void test_interrupted_recording_recovery() {
    TemporaryFile file;
    std::atomic<bool> stop{false};
    const std::vector<float> first(capture_sample_rate / 10, 0.1f);
    const std::vector<float> stale(capture_sample_rate / 10, 0.2f);
    const std::vector<float> resumed(capture_sample_rate / 10, -0.1f);
    {
        AudioOutput output(false, -1, file.path.string(), stop);
        output.write(first.data(), first.size(), capture_sample_rate);
        output.interrupt();
        output.write(stale.data(), stale.size(), capture_sample_rate);
        output.drain();
        output.reset_interrupt();
        output.write(resumed.data(), resumed.size(), capture_sample_rate);
        output.drain();
    }
    const auto recorded = read_audio_file(file.path.string(), 1000);
    require(recorded.size() == first.size() + resumed.size(), "Interrupted output must reject stale PCM and accept the next response");
    require(recorded.front() == first.front() && recorded.back() == resumed.back(), "Next response is recorded without replaying interrupted PCM");
}

void test_live_playback_interrupt(bool voice_processing) {
    if (!std::getenv(voice_processing ? "CONVERSATION_TEST_VOICE_PROCESSING" : "CONVERSATION_TEST_PLAYBACK")) return;
    std::atomic<bool> stop{false};
    std::atomic<int> phase{0};
    std::atomic<bool> first_played{false}, stale_played{false}, resumed_played{false};
    std::atomic<std::size_t> spoken{0}, speaking{0};
    constexpr std::size_t first_text_end = 15;
    constexpr std::size_t resumed_text_end = 9;
    constexpr int voice_processing_rate = 24000;
    const int rate = voice_processing ? voice_processing_rate : capture_sample_rate;
    std::shared_ptr<DuplexAudioDevice> duplex;
    std::atomic<unsigned> levels{0};
    std::unique_ptr<PersistentAudioInput> input;
    if (voice_processing) {
        duplex = open_voice_processing_audio(-1, -1, rate, [](const std::string & message) {
            throw std::runtime_error(message);
        });
        require(bool(duplex), "Expected a duplex voice-processing device");
        input = std::make_unique<PersistentAudioInput>(CaptureOptions{}, stop,
            std::function<void()>{}, std::function<void()>{}, [&](float) { ++levels; },
            std::function<void(const std::string &)>{}, CaptureObserver{}, duplex);
        input->wait_ready();
    }
    AudioOutput output(true, -1, {}, stop, duplex);
    const auto progress = [&](std::size_t completed, std::size_t current) {
        spoken.store(completed);
        speaking.store(current);
    };
    output.set_speech_progress(progress);
    output.set_playback_reference([&](const float * samples, std::size_t count, int reference_rate) {
        require(reference_rate == rate, "Playback reference preserves sample rate");
        for (std::size_t index = 0; index < count; ++index) {
            if (samples[index] > 0.01f) {
                if (phase.load() == 0) first_played.store(true);
                else stale_played.store(true);
            }
            if (phase.load() == 1 && samples[index] < -0.01f) resumed_played.store(true);
        }
    });
    const std::vector<float> first(rate, 0.02f);
    output.mark_speech_boundary(first_text_end, false);
    output.write(first.data(), first.size(), rate);
    output.mark_speech_boundary(first_text_end, true);
    for (int elapsed = 0; elapsed < 1000 && (!first_played.load() || speaking.load() != first_text_end); elapsed += 10) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    require(first_played.load(), "Real playback must begin before interruption");
    require(spoken.load() == 0 && speaking.load() == first_text_end,
            "Real playback progress must distinguish the active segment from completed speech");
    output.interrupt();
    require(spoken.load() == 0 && speaking.load() == 0,
            "Interrupted playback must clear its current segment without completing it");
    if (voice_processing) {
        const auto interrupted_levels = levels.load();
        for (int elapsed = 0; elapsed < 1000 && levels.load() <= interrupted_levels + 1; elapsed += 10) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        require(levels.load() > interrupted_levels + 1, "Voice-processed capture must continue after playback interruption");
    }
    phase.store(1);
    output.set_speech_progress({});
    output.reset_interrupt();
    output.set_speech_progress(progress);
    const std::vector<float> resumed(rate / 10, -0.02f);
    output.mark_speech_boundary(resumed_text_end, false);
    output.write(resumed.data(), resumed.size(), rate);
    output.mark_speech_boundary(resumed_text_end, true);
    output.drain();
    output.set_speech_progress({});
    output.set_playback_reference({});
    require(!stale_played.load(), "Hardware playback reset must not submit old queued PCM after interruption");
    require(resumed_played.load(), "The next response resumes normal hardware playback");
    require(spoken.load() == resumed_text_end && speaking.load() == resumed_text_end,
            "Drain must publish completed audible speech before the next response begins");
}

void test_persistent_microphone_readiness() {
    if (!std::getenv("CONVERSATION_TEST_MICROPHONE")) return;
    std::atomic<bool> stop{false};
    std::atomic<int> notifications{0}, levels{0};
    std::atomic<bool> allow_stop{false};
    CaptureOptions options;
    options.minimum_speech_ms = 5000;
    PersistentAudioInput input(options, stop, [&] { ++notifications; }, {}, [&](float level) {
        require(notifications.load() == 1, "Persistent levels follow primed microphone readiness");
        require(std::isfinite(level), "Persistent microphone levels must be finite");
        if (++levels >= 3 && allow_stop.load()) stop.store(true);
    });
    input.wait_ready();
    require(notifications.load() == 1, "Persistent microphone announces readiness once");
    require(!input.wait_turn_for(std::chrono::milliseconds(0)), "Polling uncompleted capture must report a timeout");
    require(!input.request_endpoint(), "A request accepted speech that had not completed onset confirmation");
    rejects([&] { input.wait_turn_for(std::chrono::milliseconds(-1)); });
    allow_stop.store(true);
    require(input.effective_threshold() <= CaptureOptions{}.threshold, "Calibrated threshold respects the configured ceiling");
    const auto ended = input.wait_turn_for(std::chrono::seconds(2));
    require(ended && ended->empty(), "Timed capture wait did not distinguish stop from a timeout");
    require(levels.load() >= 3, "Persistent device supplies multiple real frames without reopening");
}

void test_live_capture_readiness() {
    if (!std::getenv("CONVERSATION_TEST_MICROPHONE")) return;
    std::atomic<bool> stop{false};
    int notifications = 0;
    int level_notifications = 0;
    const auto audio = capture_turn({}, stop, [&] { ++notifications; }, {}, [&](float level) {
        require(notifications == 1, "Input levels follow microphone readiness");
        require(std::isfinite(level) && level >= 0, "Input level comes from finite microphone RMS");
        ++level_notifications;
        stop.store(true);
    });
    require(notifications == 1, "Microphone announces readiness after capture priming");
    require(level_notifications == 1, "Microphone emits an input level before cancellation");
    require(audio.empty(), "Stopping in the readiness callback cancels capture");
}
}
int main() {
    try {
        test_headless_recording();
        test_recording_rejects_input_aliases();
        test_played_speech_snapshot_uses_only_audible_frames();
        test_played_speech_snapshot_survives_interruption_reset();
        test_played_speech_snapshot_fails_conservatively();
        test_word_prefix_confirmation_holds_back_uncertain_words();
        test_word_feedback_requires_real_audio_evidence();
        test_played_prefix_resampling_preserves_audio_extent();
        test_speech_outcome_tracks_interrupted_playback();
        test_playback_progress_boundaries();
        test_cancelled_capture();
        test_voice_processing_requires_default_devices_and_rate();
        test_interrupted_recording_recovery();
        test_live_capture_readiness();
        test_live_playback_interrupt(false);
        test_live_playback_interrupt(true);
        test_persistent_microphone_readiness();
        std::cout << "Audio I/O tests passed\n";
    }
    catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}
