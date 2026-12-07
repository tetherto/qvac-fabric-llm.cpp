#pragma once

#include "conversation/pipeline.h"

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace qvac::conversation::detail {
constexpr auto cancellation_poll_interval = std::chrono::milliseconds(10);

// Engine cancellation remains active until the synthesis worker has unwound.
class CancellationMonitor {
public:
    CancellationMonitor(Cancellation & cancellation, std::function<void()> cancel)
        : worker_([this, &cancellation, cancel = std::move(cancel)] {
            std::unique_lock<std::mutex> lock(mutex_);
            while (!stopped_) {
                if (cancellation.cancelled()) cancel();
                wake_.wait_for(lock, cancellation_poll_interval, [this] { return stopped_; });
            }
        }) {}

    ~CancellationMonitor() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
        }
        wake_.notify_one();
        worker_.join();
    }

private:
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stopped_ = false;
    std::thread worker_;
};
} // namespace qvac::conversation::detail
