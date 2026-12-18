#include "conversation/amphionlive_barge_in.h"
#include "amphionlive_yield.h"
#include "amphionlive_queue.h"
#include "conversation/pipeline.h"
#include "parakeet/engine.h"
#include "parakeet/streaming.h"

#include <algorithm>
#include <cmath>
#include <exception>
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
constexpr int samples_per_frame = frame_ms * input_sample_rate / milliseconds_per_second;
constexpr int recovery_prime_frames = 1 + right_context_frames;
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
        reset_stream(prime_frames);
        worker_ = std::thread([this] { run(); });
    }

    ~YieldWorker() {
        queue_.stop();
        worker_.join();
    }

    AmphionLiveDecision push(const float * samples, std::size_t count, bool active) {
        return queue_.push(samples, count, active);
    }

private:
    parakeet::Engine encoder_;
    AmphionLiveYieldHead head_;
    std::unique_ptr<parakeet::StreamSession> session_;
    int prime_remaining_ = 0;
    detail::AmphionLiveQueue::Frame current_;
    detail::AmphionLiveQueue queue_{maximum_queue_samples};
    std::optional<float> current_score_;
    std::thread worker_;

    void reset_stream(int frames) {
        current_.active = false;
        prime_remaining_ = frames;
        parakeet::StreamingOptions options;
        options.chunk_ms = chunk_ms;
        session_ = encoder_.stream_start(options, {});
        session_->set_encoder_callback([this](const float * rows, int frames, int width) {
            handle_encoder_frames(rows, frames, width);
        });
        // Startup uses the full silence prefix. Recovery primes one encoder window.
        const std::vector<float> silence(frames * samples_per_frame);
        session_->feed_pcm_f32(silence.data(), silence.size());
        prime_remaining_ = 0;
        head_.reset();
    }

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

    void run() {
        try {
            while (queue_.take(current_)) {
                if (current_.discontinuity) {
                    reset_stream(recovery_prime_frames);
                    queue_.resume_after_reset();
                    continue;
                }
                current_score_.reset();
                session_->feed_pcm_f32(current_.samples.data(), current_.samples.size());
                if (current_score_) queue_.publish(current_.generation, *current_score_);
            }
        } catch (...) {
            queue_.fail(std::current_exception());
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
