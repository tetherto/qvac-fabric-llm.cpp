#pragma once

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

struct expert_read_copy {
    void * destination;
    size_t offset;
    size_t length;
};

struct expert_read_request {
    uint64_t                        offset;
    size_t                          length;
    std::array<expert_read_copy, 4> copies{};
    size_t                          copy_count = 0;
};

struct expert_read_batch {
    explicit expert_read_batch(size_t count) : remaining(count) {}

    std::mutex              mutex;
    std::condition_variable completed;
    size_t                  remaining;
    size_t                  bytes  = 0;
    int                     status = 0;
};

class expert_read_pool {
  public:
    expert_read_pool(int descriptor, size_t worker_count, uint64_t file_size, size_t read_capacity) : fd(descriptor), size(file_size), page(static_cast<size_t>(getpagesize())), scratch_bytes(read_capacity) {
        try {
            workers.reserve(worker_count);
            for (size_t i = 0; i < worker_count; ++i) {
                workers.emplace_back([this] { run(); });
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    ~expert_read_pool() {
        stop();
    }

    expert_read_batch * submit(const expert_read_request * requests, size_t count) {
        auto             batch = std::make_unique<expert_read_batch>(count);
        std::unique_lock lock(mutex);
        const size_t     previous = queue.size();
        try {
            for (size_t i = 0; i < count; ++i) {
                queue.push_back({ requests[i], batch.get() });
            }
        } catch (...) {
            while (queue.size() > previous) {
                queue.pop_back();
            }
            throw;
        }
        lock.unlock();
        available.notify_all();
        return batch.release();
    }

  private:
    struct read_job {
        expert_read_request request;
        expert_read_batch * batch;
    };

    void stop() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        available.notify_all();
        for (auto & worker : workers) {
            worker.join();
        }
    }

    std::pair<int, size_t> read(const expert_read_request & request, unsigned char * scratch) const {
        const auto & task = request;
        if (!scratch) {
            return { ENOMEM, 0 };
        }
        if (task.offset > size || task.length > size - task.offset || task.length > scratch_bytes) {
            return { EINVAL, 0 };
        }
        const auto start         = task.offset / page * page;
        const auto skip          = task.offset - start;
        const auto aligned_count = (skip + task.length + page - 1) / page * page;
        if (aligned_count > scratch_bytes) {
            return { EINVAL, 0 };
        }
        const size_t expected = std::min<uint64_t>(aligned_count, size - start);
        size_t       bytes    = 0;
        while (bytes < expected) {
            const auto count = pread(fd, scratch + bytes, expected - bytes, static_cast<off_t>(start + bytes));
            if (count < 0 && errno == EINTR) {
                continue;
            }
            if (count < 0) {
                return { errno, bytes };
            }
            if (count == 0) {
                return { EIO, bytes };
            }
            bytes += static_cast<size_t>(count);
        }
        if (!request.copy_count || request.copy_count > request.copies.size()) {
            return { EINVAL, 0 };
        }
        for (size_t i = 0; i < request.copy_count; ++i) {
            const auto & copy = request.copies[i];
            if (!copy.destination || copy.offset > task.length || copy.length > task.length - copy.offset) {
                return { EINVAL, 0 };
            }
            std::memcpy(copy.destination, scratch + skip + copy.offset, copy.length);
        }
        return { 0, bytes };
    }

    void run() {
        void * memory = nullptr;
        posix_memalign(&memory, page, scratch_bytes);
        std::unique_ptr<void, decltype(&std::free)> scratch(memory, std::free);
        while (true) {
            read_job job;
            {
                std::unique_lock lock(mutex);
                available.wait(lock, [this] { return stopping || !queue.empty(); });
                if (queue.empty()) {
                    return;
                }
                job = queue.front();
                queue.pop_front();
            }
            auto [status, count] = read(job.request, static_cast<unsigned char *>(scratch.get()));
            {
                std::lock_guard lock(job.batch->mutex);
                if (status && !job.batch->status) {
                    job.batch->status = status;
                }
                job.batch->bytes += count;
                if (--job.batch->remaining == 0) {
                    job.batch->completed.notify_all();
                }
            }
        }
    }

    const int                fd;
    const uint64_t           size;
    const size_t             page;
    const size_t             scratch_bytes;
    std::mutex               mutex;
    std::condition_variable  available;
    bool                     stopping = false;
    std::deque<read_job>     queue;
    std::vector<std::thread> workers;
};
