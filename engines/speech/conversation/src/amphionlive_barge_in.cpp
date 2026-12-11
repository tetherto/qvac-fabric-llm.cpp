#include "conversation/amphionlive_barge_in.h"
#include "amphionlive_yield.h"
#include "conversation/pipeline.h"
#include "parakeet/engine.h"
#include "parakeet/streaming.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace qvac::conversation {
namespace {
constexpr int frame_ms = 80;
constexpr int right_context_frames = 1;
constexpr int chunk_ms = (1 + right_context_frames) * frame_ms;
constexpr int milliseconds_per_second = 1000;
constexpr int prime_frames = 76;
constexpr int prime_samples = prime_frames * frame_ms * input_sample_rate / milliseconds_per_second;
constexpr int maximum_queue_samples = input_sample_rate;

parakeet::EngineOptions encoder_options(const AmphionLiveConfig & config) {
    parakeet::EngineOptions options;
    options.model_gguf_path = config.encoder_path;
    options.backend = config.backend;
    options.backends_dir = config.backends_dir;
    options.n_threads = config.threads;
    options.n_gpu_layers = config.backend == "cpu" ? 0 : -1;
    return options;
}

class YieldWorker {
public:
    explicit YieldWorker(const AmphionLiveConfig & config)
        : encoder_(encoder_options(config)),
          head_(config.yield_path, encoder_.backend_name() == "CPU" ? "cpu" : encoder_.backend_name(), config.threads) {
        parakeet::StreamingOptions options;
        options.chunk_ms = chunk_ms;
        session_ = encoder_.stream_start(options, {});
        session_->set_encoder_callback([this](const float * rows, int frames, int width) {
            handle_encoder_frames(rows, frames, width);
        });
        const std::vector<float> silence(prime_samples);
        session_->feed_pcm_f32(silence.data(), silence.size());
        prime_remaining_ = 0;
        head_.reset();
        worker_ = std::thread([this] { run(); });
    }

    ~YieldWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_one();
        worker_.join();
    }

    std::optional<float> push(const float * samples, std::size_t count, bool active) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failure_) std::rethrow_exception(failure_);
        if (active != active_) {
            active_ = active;
            ++generation_;
            score_.reset();
        }
        if (count > maximum_queue_samples - pending_samples_) {
            throw std::runtime_error("AmphionLive encoder could not keep up with real-time capture");
        }
        if (!pending_.empty() && pending_.back().generation == generation_) {
            auto & pcm = pending_.back().samples;
            pcm.insert(pcm.end(), samples, samples + count);
        } else {
            pending_.push_back({std::vector<float>(samples, samples + count), generation_, active});
        }
        pending_samples_ += count;
        ready_.notify_one();
        return score_;
    }

private:
    struct Frame {
        std::vector<float> samples;
        std::uint64_t generation = 0;
        bool active = false;
    };

    parakeet::Engine encoder_;
    AmphionLiveYieldHead head_;
    std::unique_ptr<parakeet::StreamSession> session_;
    int prime_remaining_ = prime_frames;
    Frame current_;
    std::optional<float> current_score_;
    std::optional<float> score_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<Frame> pending_;
    std::size_t pending_samples_ = 0;
    std::uint64_t generation_ = 0;
    bool active_ = false, stopping_ = false;
    std::exception_ptr failure_;
    std::thread worker_;

    void handle_encoder_frames(const float * rows, int frames, int width) {
        if (width != AmphionLiveYieldHead::encoder_width) {
            throw std::runtime_error("AmphionLive requires 1024-wide Nemotron 3.5 features");
        }
        for (int index = 0; index < frames; ++index) {
            if (prime_remaining_) {
                --prime_remaining_;
                continue;
            }
            const float score = head_.push(rows + index * width);
            if (current_.active) {
                const float probability = 1.0f / (1.0f + std::exp(-score));
                current_score_ = std::max(current_score_.value_or(0.0f), probability);
            }
        }
    }

    bool next() {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !pending_.empty(); });
        if (stopping_) return false;
        current_ = std::move(pending_.front());
        pending_.pop_front();
        pending_samples_ -= current_.samples.size();
        return true;
    }

    void run() {
        try {
            while (next()) {
                current_score_.reset();
                session_->feed_pcm_f32(current_.samples.data(), current_.samples.size());
                if (current_score_) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (current_.generation == generation_) {
                        score_ = std::max(score_.value_or(0.0f), *current_score_);
                    }
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            failure_ = std::current_exception();
        }
    }
};
} // namespace

AmphionLiveBargeIn make_amphionlive_barge_in(const AmphionLiveConfig & config) {
    if (!(config.threshold > 0.0f && config.threshold < 1.0f) || config.threads < 1) {
        throw std::invalid_argument("AmphionLive requires a probability in (0, 1) and a positive thread count");
    }
    auto worker = std::make_shared<YieldWorker>(config);
    return [worker = std::move(worker)](const float * pcm, std::size_t count, bool active) {
        return worker->push(pcm, count, active);
    };
}

} // namespace qvac::conversation
