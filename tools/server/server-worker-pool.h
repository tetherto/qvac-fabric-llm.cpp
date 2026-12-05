#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

// threads kept alive across calls: run(n, fn) calls fn(i) once for every i in [0, n), on the workers and the caller,
// and returns when every call is done. One caller at a time.
struct server_worker_pool {
    explicit server_worker_pool(int n_workers) {
        spawn(n_workers);
    }

    ~server_worker_pool() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop = true;
        }
        cv_start.notify_all();
        join_all();
    }

    server_worker_pool(const server_worker_pool &) = delete;
    server_worker_pool & operator=(const server_worker_pool &) = delete;

    int n_workers() const {
        return (int) threads.size();
    }

    void run(int n, const std::function<void(int)> & fn) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            job    = &fn;
            n_jobs = n;
            n_busy = (int) threads.size();
            next.store(0, std::memory_order_relaxed);
            ++gen;
        }
        cv_start.notify_all();
        claim_all(fn, n);

        std::unique_lock<std::mutex> lock(mtx);
        cv_done.wait(lock, [this] { return n_busy == 0; });
        job = nullptr;
    }

private:
    void spawn(int n_workers) {
        threads.reserve(n_workers);
        for (int t = 0; t < n_workers; ++t) {
            threads.emplace_back([this] { worker_loop(); });
        }
    }

    void join_all() {
        for (auto & t : threads) {
            t.join();
        }
    }

    void claim_all(const std::function<void(int)> & fn, int n) {
        for (int i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
            fn(i);
        }
    }

    void worker_loop() {
        uint64_t seen = 0;
        while (true) {
            const std::function<void(int)> * fn = nullptr;
            int n = 0;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv_start.wait(lock, [&] { return stop || gen != seen; });
                if (stop) {
                    return;
                }
                seen = gen;
                fn   = job;
                n    = n_jobs;
            }
            claim_all(*fn, n);

            std::lock_guard<std::mutex> lock(mtx);
            if (--n_busy == 0) {
                cv_done.notify_one();
            }
        }
    }

    std::vector<std::thread> threads;

    std::mutex              mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;

    // guarded by mtx; a worker reads job and n_jobs once per generation
    const std::function<void(int)> * job = nullptr;
    int      n_jobs = 0;
    int      n_busy = 0; // workers that have not finished the current generation
    uint64_t gen    = 0;
    bool     stop   = false;

    std::atomic<int> next { 0 };
};
