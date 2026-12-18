#include "conversation/live_recognition.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace qvac::conversation {
namespace {
constexpr std::size_t maximum_pending_turns = 2;
constexpr std::size_t maximum_preview_samples = input_sample_rate * 15;
constexpr auto unknown_token = "<unk>";

std::string clean_transcript(std::string text) {
    const auto token_size = std::char_traits<char>::length(unknown_token);
    for (auto offset = text.find(unknown_token); offset != std::string::npos;
         offset = text.find(unknown_token, offset)) text.erase(offset, token_size);
    const auto nonspace = [](unsigned char value) { return !std::isspace(value); };
    const auto begin = std::find_if(text.begin(), text.end(), nonspace);
    const auto end = std::find_if(text.rbegin(), text.rend(), nonspace).base();
    return begin < end ? std::string(begin, end) : std::string{};
}

class SnapshotStream final : public RecognitionStream {
public:
    SnapshotStream(Recognizer & recognizer, TranscriptCallback callback, std::size_t interval,
                   const std::atomic<bool> & final_capture)
        : recognizer_(recognizer), callback_(std::move(callback)), interval_(interval), final_capture_(final_capture) {}

    void push(const Audio & audio, Cancellation & stop) override {
        audio_.samples.insert(audio_.samples.end(), audio.samples.begin(), audio.samples.end());
        const auto preview_size = std::min(audio_.samples.size(), maximum_preview_samples);
        if (preview_size == decoded_samples_ || stop.cancelled() || final_capture_.load()) return;
        if (preview_size - decoded_samples_ < interval_ && preview_size != maximum_preview_samples) return;
        // Keep a stable prefix for consumers that compare successive transcript revisions.
        if (preview_size == audio_.samples.size()) decode(audio_, stop, true);
        else decode(Audio{std::vector<float>(audio_.samples.begin(), audio_.samples.begin() + preview_size)}, stop, true);
    }

    std::string finish(Cancellation & stop) override {
        if (!stop.cancelled() && decoded_samples_ != audio_.samples.size()) decode(audio_, stop, false);
        return stop.cancelled() ? std::string{} : text_;
    }

private:
    Recognizer & recognizer_;
    TranscriptCallback callback_;
    std::size_t interval_, decoded_samples_ = 0;
    const std::atomic<bool> & final_capture_;
    Audio audio_;
    std::string text_;

    void decode(const Audio & audio, Cancellation & stop, bool preview) {
        if (preview && final_capture_.load()) return;
        text_ = recognizer_.transcribe(audio, stop);
        decoded_samples_ = audio.samples.size();
        if (!stop.cancelled() && (!preview || !final_capture_.load())) callback_(text_);
    }
};
} // namespace

class LiveRecognition::Impl {
public:
    Impl(Recognizer & recognizer, Cancellation & session, PartialCallback callback, LiveRecognitionOptions options)
        : recognizer_(recognizer), callback_(std::move(callback)), options_(options), cancellation_(&session), reference_cancellation_(&session) {
        if (!options.maximum_samples || !options.snapshot_interval_samples) {
            throw std::invalid_argument("Live recognition sample limits must be positive");
        }
        worker_ = std::thread([this] { run(); });
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
            cancellation_.cancel();
            reference_cancellation_.cancel();
            for (auto & entry : turns_) entry.second->discarded.store(true);
        }
        changed_.notify_all();
        worker_.join();
    }

    void start(int turn) {
        if (!try_start(turn)) throw std::logic_error("Live recognition pending turn limit reached");
    }

    bool try_start(int turn) {
        if (turn <= 0) throw std::invalid_argument("Live recognition turn IDs must be positive");
        std::lock_guard<std::mutex> lock(mutex_);
        if (turns_.count(turn) || done_) {
            throw std::logic_error("Live recognition already has an active or pending turn");
        }
        if (turns_.size() >= maximum_pending_turns) return false;
        auto state = std::make_shared<State>(turn);
        reference_cancellation_.cancel();
        turns_.emplace(turn, state);
        enqueue({Kind::start, state, {}, {}});
        return true;
    }

    bool push(int turn, const float * samples, std::size_t count) {
        if (!count) return true;
        if (!samples) throw std::invalid_argument("Live recognition PCM must not be null");
        std::lock_guard<std::mutex> lock(mutex_);
        const auto state = find(turn);
        if (!state || state->ended || state->discarded.load() || done_) return false;
        if (count > options_.maximum_samples - state->samples) {
            invalidate(state);
            return false;
        }
        state->samples += count;
        if (!jobs_.empty() && jobs_.back().kind == Kind::audio && jobs_.back().state == state) {
            jobs_.back().audio.samples.insert(jobs_.back().audio.samples.end(), samples, samples + count);
        } else enqueue({Kind::audio, state, Audio{std::vector<float>(samples, samples + count)}, {}});
        return true;
    }

    std::future<LiveTranscript> finish(int turn, Audio final_audio) {
        if (final_audio.sample_rate != input_sample_rate || final_audio.samples.size() > options_.maximum_samples) {
            throw std::invalid_argument("Final capture exceeds the recognition format or sample limit");
        }
        auto result = std::make_shared<std::promise<LiveTranscript>>();
        auto future = result->get_future();
        std::lock_guard<std::mutex> lock(mutex_);
        const auto state = find(turn);
        if (!state || state->ended || done_) {
            result->set_value({});
        } else {
            state->ended = true;
            state->final_capture.store(!final_audio.samples.empty());
            enqueue({Kind::finish, state, std::move(final_audio), result});
        }
        return future;
    }

    std::future<std::string> transcribe_reference(Audio audio) {
        if (audio.sample_rate != input_sample_rate || audio.samples.size() > options_.maximum_samples ||
            std::any_of(audio.samples.begin(), audio.samples.end(), [](float sample) { return !std::isfinite(sample); })) {
            throw std::invalid_argument("Playback reference exceeds the recognition format or sample limit");
        }
        auto result = std::make_shared<std::promise<std::string>>();
        auto future = result->get_future();
        std::lock_guard<std::mutex> lock(mutex_);
        if (done_ || !turns_.empty() || reference_pending_ || audio.samples.empty()) {
            result->set_value({});
        } else {
            reference_cancellation_.reset();
            reference_pending_ = true;
            enqueue({Kind::reference, {}, std::move(audio), {}, result});
        }
        return future;
    }

    void discard(int turn) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (auto state = find(turn)) {
            invalidate(state);
            turns_.erase(turn);
            for (auto job = jobs_.begin(); job != jobs_.end();) {
                if (job->state != state) { ++job; continue; }
                if (job->result) job->result->set_value({});
                job = jobs_.erase(job);
            }
            // A queued turn cannot have published a hypothesis. Clear only the active
            // turn, before the worker can start another stream or reuse its turn ID.
            if (active_ == state) {
                jobs_.push_front({Kind::discard, state, {}, {}});
                changed_.notify_one();
            }
        }
    }

private:
    struct State {
        explicit State(int value) : turn(value) {}
        int turn;
        std::size_t samples = 0;
        bool ended = false;
        std::atomic<bool> discarded{false};
        std::atomic<bool> final_capture{false};
        std::exception_ptr failure;
    };
    enum class Kind { start, audio, finish, discard, reference };
    struct Job {
        Kind kind;
        std::shared_ptr<State> state;
        Audio audio;
        std::shared_ptr<std::promise<LiveTranscript>> result;
        std::shared_ptr<std::promise<std::string>> reference_result = {};
    };
    Recognizer & recognizer_;
    PartialCallback callback_;
    LiveRecognitionOptions options_;
    Cancellation cancellation_;
    Cancellation reference_cancellation_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Job> jobs_;
    std::map<int, std::shared_ptr<State>> turns_;
    std::shared_ptr<State> active_;
    std::unique_ptr<RecognitionStream> stream_;
    Audio active_audio_;
    bool native_stream_ = false;
    std::string last_partial_;
    bool done_ = false;
    bool reference_pending_ = false;
    std::thread worker_;

    std::shared_ptr<State> find(int turn) {
        const auto entry = turns_.find(turn);
        return entry == turns_.end() ? nullptr : entry->second;
    }

    void enqueue(Job job) {
        jobs_.push_back(std::move(job));
        changed_.notify_one();
    }

    void invalidate(const std::shared_ptr<State> & state) {
        state->discarded.store(true);
        if (active_ == state) cancellation_.cancel();
    }

    void publish(const std::shared_ptr<State> & state, const std::string & incoming) {
        if (state->discarded.load() || cancellation_.cancelled()) return;
        auto text = clean_transcript(incoming);
        if (text.empty() || text == last_partial_) return;
        last_partial_ = text;
        if (callback_) callback_(state->turn, text);
    }

    void begin(const std::shared_ptr<State> & state) {
        stream_.reset();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            cancellation_.reset();
            active_ = state;
            if (state->discarded.load()) cancellation_.cancel();
        }
        last_partial_.clear();
        active_audio_.samples.clear();
        if (cancellation_.cancelled()) return;
        const TranscriptCallback callback = [this, state](const std::string & text) { publish(state, text); };
        stream_ = recognizer_.start_stream(callback);
        native_stream_ = bool(stream_);
        if (!stream_) {
            stream_ = std::make_unique<SnapshotStream>(recognizer_, callback, options_.snapshot_interval_samples, state->final_capture);
        }
    }

    void complete(const Job & job) {
        std::string text;
        std::exception_ptr failure;
        try {
            if (job.state->failure) std::rethrow_exception(job.state->failure);
            const bool has_final_capture = !job.audio.samples.empty();
            const auto & batch_audio = has_final_capture ? job.audio : active_audio_;
            const bool run_batch = native_stream_ ? options_.finalize_with_batch : has_final_capture;
            // Finishing a stream can publish a revised hypothesis.
            const auto prior_hypothesis = options_.skip_batch_when_stable ? last_partial_ : std::string{};
            if (stream_ && (native_stream_ || !run_batch) &&
                !job.state->discarded.load() && !cancellation_.cancelled()) {
                text = clean_transcript(stream_->finish(cancellation_));
            }
            // Release the stream before starting the final batch pass on the same engine.
            stream_.reset();
            const bool stable = native_stream_ && !text.empty() && text == prior_hypothesis;
            if (run_batch && !stable && !batch_audio.samples.empty() &&
                !job.state->discarded.load() && !cancellation_.cancelled()) {
                text = clean_transcript(recognizer_.transcribe(batch_audio, cancellation_));
                publish(job.state, text);
            }
        } catch (...) { failure = std::current_exception(); }
        stream_.reset();
        active_audio_.samples.clear();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (find(job.state->turn) == job.state) turns_.erase(job.state->turn);
            if (active_ == job.state) active_.reset();
        }
        if (failure) job.result->set_exception(failure);
        else job.result->set_value({std::move(text), std::chrono::steady_clock::now()});
    }

    void process_reference(const Job & job) {
        std::string text;
        std::exception_ptr failure;
        try {
            if (!stream_ && !reference_cancellation_.cancelled()) {
                text = clean_transcript(recognizer_.transcribe(job.audio, reference_cancellation_));
                if (reference_cancellation_.cancelled()) text.clear();
            }
        } catch (...) { failure = std::current_exception(); }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            reference_pending_ = false;
        }
        if (failure) job.reference_result->set_exception(failure);
        else job.reference_result->set_value(std::move(text));
    }

    void process(const Job & job) {
        if (job.kind == Kind::reference) { process_reference(job); return; }
        if (job.kind == Kind::finish) { complete(job); return; }
        try {
            if (job.kind == Kind::discard) {
                if (active_ == job.state) { stream_.reset(); active_audio_.samples.clear(); }
                if (callback_) callback_(job.state->turn, {});
                return;
            }
            if (job.state->discarded.load() || job.state->failure) return;
            if (job.kind == Kind::start) begin(job.state);
            else if (stream_ && active_ == job.state && !cancellation_.cancelled()) {
                if (!native_stream_ && job.state->final_capture.load()) return;
                if (native_stream_ && options_.finalize_with_batch) {
                    active_audio_.samples.insert(active_audio_.samples.end(), job.audio.samples.begin(), job.audio.samples.end());
                }
                stream_->push(job.audio, cancellation_);
            }
        } catch (...) {
            job.state->failure = std::current_exception();
            if (active_ == job.state) stream_.reset();
        }
    }

    void run() {
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [this] { return done_ || !jobs_.empty(); });
                if (done_) break;
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            process(job);
        }
        stream_.reset();
        for (const auto & job : jobs_) {
            if (job.result) job.result->set_value({});
            if (job.reference_result) job.reference_result->set_value({});
        }
    }
};

LiveRecognition::LiveRecognition(Recognizer & recognizer, Cancellation & session, PartialCallback callback,
                                 LiveRecognitionOptions options)
    : impl_(std::make_unique<Impl>(recognizer, session, std::move(callback), options)) {}
LiveRecognition::~LiveRecognition() = default;
void LiveRecognition::start(int turn) { impl_->start(turn); }
bool LiveRecognition::try_start(int turn) { return impl_->try_start(turn); }
bool LiveRecognition::push(int turn, const float * samples, std::size_t count) { return impl_->push(turn, samples, count); }
std::future<LiveTranscript> LiveRecognition::finish(int turn, Audio final_audio) {
    return impl_->finish(turn, std::move(final_audio));
}
std::future<std::string> LiveRecognition::transcribe_reference(Audio audio) { return impl_->transcribe_reference(std::move(audio)); }
void LiveRecognition::discard(int turn) { impl_->discard(turn); }

} // namespace qvac::conversation
