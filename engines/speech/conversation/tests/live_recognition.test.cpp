#include "conversation/live_recognition.h"

#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

using namespace qvac::conversation;
using namespace std::chrono_literals;

namespace {
constexpr std::size_t chunk_samples = 8;

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

struct SnapshotRecognizer : Recognizer {
    int calls = 0;
    bool fail = false;
    std::thread::id inference_thread;
    std::string transcribe(const Audio & audio, Cancellation &) override {
        inference_thread = std::this_thread::get_id();
        ++calls;
        if (fail) throw std::runtime_error("Recognition failed");
        return " heard<unk> " + std::to_string(audio.samples.size()) + " ";
    }
};

void test_snapshot_updates_and_finalization() {
    SnapshotRecognizer recognizer;
    Cancellation session;
    std::vector<std::string> partials;
    LiveRecognition live(recognizer, session, [&](int turn, const auto & text) {
        require(turn == 1, "A partial hypothesis used the wrong turn ID");
        partials.push_back(text);
    }, {chunk_samples * 4, chunk_samples});
    const std::vector<float> samples(chunk_samples, 0.1f);
    live.start(1);
    require(live.push(1, samples.data(), samples.size()), "Live PCM was refused");
    require(live.finish(1).get().text == "heard 8", "Snapshot finalization failed to clean ASR placeholders");
    require(partials == std::vector<std::string>{"heard 8"}, "Snapshot updates were duplicated or appended");
    require(recognizer.calls == 1, "Finalization repeated a snapshot inference for unchanged audio");
    require(recognizer.inference_thread != std::this_thread::get_id(), "Capture performed recognition inline");
}

struct StreamingRecognizer : Recognizer {
    struct Stream final : RecognitionStream {
        explicit Stream(TranscriptCallback callback) : callback(std::move(callback)) {}
        TranscriptCallback callback;
        void push(const Audio &, Cancellation &) override {
            callback("a draft<unk>");
            callback("a revised draft");
            callback("a revised draft");
        }
        std::string finish(Cancellation &) override { return " a final draft "; }
    };
    std::string transcribe(const Audio &, Cancellation &) override {
        throw std::logic_error("The native stream unexpectedly used batch inference");
    }
    std::unique_ptr<RecognitionStream> start_stream(const TranscriptCallback & callback) override {
        return std::make_unique<Stream>(callback);
    }
};

void test_worker_completion_precedes_delayed_retrieval() {
    SnapshotRecognizer recognizer;
    Cancellation cancellation;
    LiveRecognition live(recognizer, cancellation, {});
    live.start(1);
    const auto before_finish = std::chrono::steady_clock::now();
    auto completed = live.finish(1, Audio{{0.2f}});
    completed.wait();
    const auto before_retrieval = std::chrono::steady_clock::now();
    const auto result = completed.get();
    require(!result.text.empty() && result.completed >= before_finish && result.completed <= before_retrieval,
            "Final transcript did not retain its worker completion time");
}

void test_native_revisions_replace_partial_text() {
    StreamingRecognizer recognizer;
    Cancellation session;
    std::vector<std::string> partials;
    LiveRecognitionOptions options;
    options.finalize_with_batch = false;
    LiveRecognition live(recognizer, session, [&](int, const auto & text) { partials.push_back(text); }, options);
    const float sample = 0.1f;
    live.start(1);
    live.push(1, &sample, 1);
    require(live.finish(1).get().text == "a final draft", "The native stream did not supply its final transcript");
    require(partials == std::vector<std::string>{"a draft", "a revised draft"},
            "Native revisions were concatenated or duplicate hypotheses were emitted");
}

struct AuthoritativeRecognizer final : Recognizer {
    bool stream_alive = false;
    int batch_calls = 0;
    std::string stream_final = "a provisional draft";
    struct Stream final : RecognitionStream {
        AuthoritativeRecognizer & owner;
        TranscriptCallback callback;
        Stream(AuthoritativeRecognizer & owner, TranscriptCallback callback)
            : owner(owner), callback(std::move(callback)) { owner.stream_alive = true; }
        ~Stream() { owner.stream_alive = false; }
        void push(const Audio &, Cancellation &) override { callback("a provisional draft"); }
        std::string finish(Cancellation &) override {
            callback(owner.stream_final);
            return owner.stream_final;
        }
    };
    std::unique_ptr<RecognitionStream> start_stream(const TranscriptCallback & callback) override {
        return std::make_unique<Stream>(*this, callback);
    }
    std::string transcribe(const Audio & audio, Cancellation &) override {
        require(!stream_alive, "Batch finalization overlapped the native stream lifetime");
        require(audio.samples.size() == chunk_samples * 2, "Batch finalization lost captured PCM");
        ++batch_calls;
        return " the corrected final<unk> ";
    }
};

void test_native_final_pass_corrects_the_provisional_hypothesis() {
    AuthoritativeRecognizer recognizer;
    Cancellation session;
    std::vector<std::string> partials;
    LiveRecognition live(recognizer, session, [&](int, const auto & text) { partials.push_back(text); });
    const std::vector<float> samples(chunk_samples, 0.1f);
    live.start(1);
    live.push(1, samples.data(), samples.size());
    live.push(1, samples.data(), samples.size());
    require(live.finish(1).get().text == "the corrected final" && recognizer.batch_calls == 1,
            "The authoritative final transcript was not returned exactly once");
    require(partials == std::vector<std::string>{"a provisional draft", "the corrected final"},
            "The final correction was not published before resolving the completed transcript");
}

void test_fast_final_uses_stable_native_text() {
    AuthoritativeRecognizer recognizer;
    Cancellation session;
    LiveRecognitionOptions options;
    options.skip_batch_when_stable = true;
    LiveRecognition live(recognizer, session, {}, options);
    const std::vector<float> samples(chunk_samples * 2, 0.1f);
    live.start(1);
    live.push(1, samples.data(), samples.size());
    require(live.finish(1).get().text == "a provisional draft" && recognizer.batch_calls == 0,
            "Stable native ASR text should skip batch inference");
    recognizer.stream_final = "a revised final";
    live.start(2);
    live.push(2, samples.data(), samples.size());
    require(live.finish(2).get().text == "the corrected final" && recognizer.batch_calls == 1,
            "Native ASR revisions should use batch inference");
    recognizer.stream_final.clear();
    live.start(3);
    live.push(3, samples.data(), samples.size());
    require(live.finish(3).get().text == "the corrected final" && recognizer.batch_calls == 2,
            "An empty native result should use batch inference");
}

struct BlockedRecognizer : Recognizer {
    std::mutex mutex;
    std::condition_variable changed;
    bool entered = false, released = false;
    std::size_t block_call = 1;
    std::vector<std::size_t> decode_sizes;
    std::string transcribe(const Audio & audio, Cancellation &) override {
        std::unique_lock<std::mutex> lock(mutex);
        decode_sizes.push_back(audio.samples.size());
        if (decode_sizes.size() == block_call) {
            entered = true;
            changed.notify_all();
            changed.wait(lock, [&] { return released; });
        }
        return "generation " + std::to_string(static_cast<int>(audio.samples.front()));
    }
    void wait_entered() {
        std::unique_lock<std::mutex> lock(mutex);
        require(changed.wait_for(lock, 2s, [&] { return entered; }), "The recognition worker did not start");
    }
    void release() {
        std::lock_guard<std::mutex> lock(mutex);
        released = true;
        changed.notify_all();
    }
};

struct ReleaseBlockedRecognizer {
    BlockedRecognizer & recognizer;
    ~ReleaseBlockedRecognizer() { recognizer.release(); }
};

struct ReleaseCallback {
    std::promise<void> & signal;
    ~ReleaseCallback() { try { signal.set_value(); } catch (const std::future_error &) {} }
};

void test_batch_preview_decodes_a_bounded_prefix() {
    BlockedRecognizer recognizer;
    Cancellation session;
    LiveRecognition live(recognizer, session, {});
    ReleaseBlockedRecognizer release{recognizer};
    constexpr auto preview_samples = 15 * input_sample_rate;
    const std::vector<float> samples(2 * preview_samples, 1.0f);
    live.start(1);
    live.push(1, samples.data(), samples.size());
    recognizer.wait_entered();
    auto result = live.finish(1);
    recognizer.release();
    require(result.get().text == "generation 1" &&
        recognizer.decode_sizes == std::vector<std::size_t>{preview_samples, samples.size()},
        "Batch preview exceeded its window or finalization lost the complete utterance");
}

void test_final_pcm_bypasses_queued_batch_previews() {
    BlockedRecognizer recognizer;
    Cancellation session;
    std::vector<std::string> partials;
    LiveRecognition live(recognizer, session, [&](int, const auto & text) { partials.push_back(text); }, {64, chunk_samples});
    ReleaseBlockedRecognizer release{recognizer};
    const std::vector<float> preview(chunk_samples, 1.0f);
    const std::vector<float> final(chunk_samples * 3, 2.0f);
    live.start(1);
    live.push(1, preview.data(), preview.size());
    recognizer.wait_entered();
    live.push(1, preview.data(), preview.size());
    auto result = live.finish(1, Audio{final});
    recognizer.release();
    require(result.get().text == "generation 2" &&
        recognizer.decode_sizes == std::vector<std::size_t>{preview.size(), final.size()},
        "Queued provisional PCM delayed or replaced final batch recognition");
    require(partials == std::vector<std::string>{"generation 2"}, "An in-flight preview published after final PCM arrived");
}

void test_repeated_pending_discards_preserve_only_the_active_clear() {
    BlockedRecognizer recognizer;
    recognizer.block_call = 2;
    Cancellation session;
    std::promise<void> visible;
    std::vector<std::pair<int, std::string>> partials;
    LiveRecognition live(recognizer, session, [&](int turn, const auto & text) {
        partials.emplace_back(turn, text);
        if (partials.size() == 1) visible.set_value();
    }, {16, 1});
    ReleaseBlockedRecognizer release{recognizer};
    const float first = 1, next = 2;
    live.start(1);
    live.push(1, &first, 1);
    require(visible.get_future().wait_for(2s) == std::future_status::ready, "First hypothesis never became visible");
    live.push(1, &first, 1);
    recognizer.wait_entered();
    live.discard(1);
    constexpr int repeat_count = 2000;
    for (int turn = 2; turn <= repeat_count; ++turn) {
        require(live.try_start(turn), "A pending discard failed to release its slot");
        live.discard(turn);
    }
    live.start(1);
    live.push(1, &next, 1);
    auto result = live.finish(1);
    recognizer.release();
    require(result.get().text == "generation 2" &&
        partials == std::vector<std::pair<int, std::string>>{{1, "generation 1"}, {1, {}}, {1, "generation 2"}},
        "Queued discards accumulated clears or erased the reused turn's live transcript");
}

void test_discard_clear_follows_inflight_callback() {
    SnapshotRecognizer recognizer;
    Cancellation session;
    std::promise<void> entered, release;
    auto released = release.get_future().share();
    std::vector<std::string> partials;
    LiveRecognition live(recognizer, session, [&](int, const auto & text) {
        if (text == "heard 1") { entered.set_value(); released.wait(); }
        partials.push_back(text);
    }, {16, 1});
    ReleaseCallback release_on_failure{release};
    const std::vector<float> samples(2, 0.1f);
    live.start(1);
    live.push(1, samples.data(), 1);
    require(entered.get_future().wait_for(2s) == std::future_status::ready,
            "The callback concurrency regression did not reach its blocked partial");
    live.discard(1);
    live.start(1);
    live.push(1, samples.data(), samples.size());
    auto result = live.finish(1);
    release.set_value();
    require(result.get().text == "heard 2", "The reused generation inherited stale cancellation");
    require(partials == std::vector<std::string>{"heard 1", "", "heard 2"},
            "An in-flight stale callback appeared after the discarded transcript was cleared");
}

void test_discard_suppresses_stale_reused_turn() {
    BlockedRecognizer recognizer;
    Cancellation session;
    std::vector<std::string> partials;
    LiveRecognition live(recognizer, session, [&](int, const auto & text) { partials.push_back(text); }, {16, 1});
    ReleaseBlockedRecognizer release{recognizer};
    const float old_sample = 1, new_sample = 2;
    live.start(1);
    live.push(1, &old_sample, 1);
    recognizer.wait_entered();
    auto abandoned = live.finish(1);
    live.discard(1);
    live.start(1);
    live.push(1, &new_sample, 1);
    auto current = live.finish(1);
    recognizer.release();
    require(abandoned.get().text.empty(), "A discarded turn retained its pending final transcript");
    require(current.get().text == "generation 2", "Reusing a discarded turn ID selected the old recognition stream");
    require(partials == std::vector<std::string>{"", "generation 2"},
            "Discard did not clear the old hypothesis before the reused turn emitted new text");
}

void test_queued_pcm_is_bounded_without_blocking_capture() {
    BlockedRecognizer recognizer;
    Cancellation session;
    LiveRecognition live(recognizer, session, {}, {2, 1});
    ReleaseBlockedRecognizer release{recognizer};
    const float sample = 1;
    live.start(1);
    live.push(1, &sample, 1);
    recognizer.wait_entered();
    require(live.push(1, &sample, 1), "Bounded capture refused PCM within the turn limit");
    require(!live.push(1, &sample, 1), "The live PCM queue exceeded its maximum utterance size");
    auto result = live.finish(1);
    recognizer.release();
    require(result.get().text.empty(), "An oversized utterance produced a partial answer as if it were complete");
}

void test_try_start_reports_capacity_without_masking_invalid_turns() {
    BlockedRecognizer recognizer;
    Cancellation session;
    LiveRecognition live(recognizer, session, {}, {16, 1});
    ReleaseBlockedRecognizer release{recognizer};
    const float sample = 1;
    require(live.try_start(1), "The first ASR slot was unavailable");
    live.push(1, &sample, 1);
    recognizer.wait_entered();
    auto first = live.finish(1);
    require(live.try_start(2), "The second ASR slot was unavailable");
    live.push(2, &sample, 1);
    auto second = live.finish(2);
    require(!live.try_start(3), "ASR saturation was not reported as recoverable");
    bool duplicate = false, invalid = false;
    try { live.try_start(2); } catch (const std::logic_error &) { duplicate = true; }
    try { live.try_start(0); } catch (const std::invalid_argument &) { invalid = true; }
    require(duplicate && invalid, "Recoverable saturation masked an invalid ASR turn");
    recognizer.release();
    require(first.get().text == "generation 1" && second.get().text == "generation 1", "Saturation changed queued ASR results");
    require(live.try_start(3), "ASR capacity did not recover after finalization");
    live.push(3, &sample, 1);
    require(live.finish(3).get().text == "generation 1", "The retried ASR turn did not complete");
}

void test_throwing_discard_callback_does_not_stop_worker() {
    BlockedRecognizer recognizer;
    Cancellation session;
    std::atomic<int> clears{0};
    LiveRecognition live(recognizer, session, [&](int, const std::string & text) {
        if (text.empty()) { ++clears; throw std::runtime_error("Discard callback failed"); }
    }, {16, 1});
    ReleaseBlockedRecognizer release{recognizer};
    const float sample = 1;
    live.start(1);
    live.push(1, &sample, 1);
    recognizer.wait_entered();
    live.discard(1);
    live.start(2);
    live.push(2, &sample, 1);
    auto second = live.finish(2);
    recognizer.release();
    require(second.get().text == "generation 1", "A throwing discard callback terminated the ASR worker");
    require(clears.load() == 1, "The discard notification was skipped instead of handled");
}

void test_stale_discard_failure_preserves_new_stream() {
    BlockedRecognizer recognizer;
    Cancellation session;
    std::atomic<int> clears{0};
    LiveRecognition live(recognizer, session, [&](int, const std::string & text) {
        if (text.empty()) { ++clears; throw std::runtime_error("Discard callback failed"); }
    }, {16, 1});
    ReleaseBlockedRecognizer release{recognizer};
    const float first_sample = 1, second_sample = 2;
    live.start(1);
    live.push(1, &first_sample, 1);
    recognizer.wait_entered();
    auto first = live.finish(1);
    live.start(2);
    live.push(2, &second_sample, 1);
    live.discard(1);
    auto second = live.finish(2);
    recognizer.release();
    require(first.get().text.empty(), "Discarded recognition retained its queued result");
    require(second.get().text == "generation 2", "A stale discard failure reset another turn's stream");
    require(clears.load() == 1, "The stale discard notification was skipped instead of handled");
}

void test_failure_recovery_and_cancellation() {
    SnapshotRecognizer recognizer;
    Cancellation session;
    LiveRecognition live(recognizer, session, {}, {16, 1});
    const float sample = 0.1f;
    recognizer.fail = true;
    live.start(1);
    live.push(1, &sample, 1);
    bool failed = false;
    try { live.finish(1).get(); } catch (const std::runtime_error &) { failed = true; }
    require(failed, "Recognition failure was hidden by an empty successful final transcript");
    recognizer.fail = false;
    live.start(2);
    live.push(2, &sample, 1);
    require(live.finish(2).get().text == "heard 1", "The worker could not recover after an inference failure");
    session.cancel();
    live.start(3);
    live.push(3, &sample, 1);
    require(live.finish(3).get().text.empty() && recognizer.calls == 2, "Session cancellation started another inference");
}

void test_playback_reference_is_serial_and_never_a_user_transcript() {
    SnapshotRecognizer recognizer;
    Cancellation session;
    int partials = 0;
    LiveRecognition live(recognizer, session, [&](int, const auto &) { ++partials; }, {32, chunk_samples});
    Audio reference{std::vector<float>(chunk_samples, 0.2f)};
    require(live.transcribe_reference(reference).get() == "heard 8", "Reference ASR did not reuse the worker");
    require(partials == 0 && recognizer.inference_thread != std::this_thread::get_id(),
            "Playback ASR leaked into microphone transcripts or ran on the caller thread");
    live.start(1);
    require(live.transcribe_reference(reference).get().empty(), "Reference ASR interrupted an active microphone turn");
    live.push(1, reference.samples.data(), reference.samples.size());
    require(live.finish(1).get().text == "heard 8" && recognizer.calls == 2,
            "User recognition stopped working after optional reference ASR");
    recognizer.fail = true;
    bool failed = false;
    try { live.transcribe_reference(reference).get(); } catch (const std::runtime_error &) { failed = true; }
    require(failed, "Reference inference failure was reported as confirmed words");
    recognizer.fail = false;
    require(live.transcribe_reference(reference).get() == "heard 8", "Reference failure poisoned the recognition worker");
}

struct CancellableReferenceRecognizer : Recognizer {
    std::promise<void> started;
    std::atomic<int> calls{0};
    std::string transcribe(const Audio &, Cancellation & stop) override {
        if (++calls != 1) return "User speech";
        started.set_value();
        constexpr auto polling_interval = 1ms;
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (!stop.cancelled() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(polling_interval);
        require(stop.cancelled(), "New microphone speech did not cancel optional playback recognition");
        return "Stale playback words";
    }
};

void test_user_speech_cancels_playback_reference() {
    CancellableReferenceRecognizer recognizer;
    auto started = recognizer.started.get_future();
    Cancellation session;
    LiveRecognition live(recognizer, session, {}, {32, chunk_samples});
    Audio reference{std::vector<float>(chunk_samples, 0.2f)};
    auto words = live.transcribe_reference(reference);
    require(started.wait_for(2s) == std::future_status::ready, "Optional reference recognition did not start");
    live.start(1);
    live.push(1, reference.samples.data(), reference.samples.size());
    require(words.get().empty(), "Cancelled reference words were returned as heard evidence");
    require(live.finish(1).get().text == "User speech", "User input was lost while canceling playback recognition");
}

void test_playback_reference_validation_and_session_stop() {
    SnapshotRecognizer recognizer;
    Cancellation session;
    LiveRecognition live(recognizer, session, {}, {chunk_samples, chunk_samples});
    require(live.transcribe_reference({}).get().empty(), "Empty playback reference started inference");
    bool rejected = false;
    try { live.transcribe_reference({std::vector<float>(chunk_samples + 1, 0.2f)}); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "Reference audio exceeded the ASR memory bound");
    session.cancel();
    require(live.transcribe_reference({std::vector<float>(chunk_samples, 0.2f)}).get().empty() && recognizer.calls == 0,
            "Session shutdown still decoded optional reference audio");
}
} // namespace

int main() {
    try {
        test_worker_completion_precedes_delayed_retrieval();
        test_snapshot_updates_and_finalization();
        test_batch_preview_decodes_a_bounded_prefix();
        test_final_pcm_bypasses_queued_batch_previews();
        test_repeated_pending_discards_preserve_only_the_active_clear();
        test_native_revisions_replace_partial_text();
        test_native_final_pass_corrects_the_provisional_hypothesis();
        test_fast_final_uses_stable_native_text();
        test_discard_suppresses_stale_reused_turn();
        test_discard_clear_follows_inflight_callback();
        test_queued_pcm_is_bounded_without_blocking_capture();
        test_try_start_reports_capacity_without_masking_invalid_turns();
        test_throwing_discard_callback_does_not_stop_worker();
        test_stale_discard_failure_preserves_new_stream();
        test_failure_recovery_and_cancellation();
        test_playback_reference_is_serial_and_never_a_user_transcript();
        test_user_speech_cancels_playback_reference();
        test_playback_reference_validation_and_session_stop();
        std::cout << "Live recognition tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
