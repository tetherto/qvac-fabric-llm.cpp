#include "server-worker-pool.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

static constexpr int N_WORKERS     = 7;
static constexpr int N_RUNS        = 2000;
static constexpr int MAX_JOBS      = 20;
static constexpr int BARRIER_SECS  = 10;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        exit(1);
    }
}

static void check_counts(const std::vector<int> & counts, int n) {
    for (int i = 0; i < MAX_JOBS; ++i) {
        check(counts[i] == (i < n ? 1 : 0), "every index runs once and no other index runs");
    }
}

// plain (non-atomic) writes by the workers must be visible to the caller once run returns
static void test_each_index_once(server_worker_pool & pool) {
    for (int r = 0; r < N_RUNS; ++r) {
        const int n = r % (MAX_JOBS + 1);
        std::vector<int> counts(MAX_JOBS, 0);
        pool.run(n, [&](int i) { counts[i] += 1; });
        check_counts(counts, n);
    }
}

// all n_workers + 1 jobs wait for each other, so they can only finish if the workers and the caller run at once
static void test_workers_run_concurrently(server_worker_pool & pool) {
    const int n = pool.n_workers() + 1;
    std::atomic<int> arrived { 0 };
    std::atomic<bool> timed_out { false };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(BARRIER_SECS);
    pool.run(n, [&](int) {
        arrived.fetch_add(1);
        while (arrived.load() < n) {
            if (std::chrono::steady_clock::now() > deadline) {
                timed_out = true;
                return;
            }
            std::this_thread::yield();
        }
    });
    check(!timed_out, "the workers and the caller run the jobs concurrently");
}

static void test_no_workers() {
    server_worker_pool pool(0);
    std::vector<int> counts(MAX_JOBS, 0);
    pool.run(MAX_JOBS, [&](int i) { counts[i] += 1; });
    check_counts(counts, MAX_JOBS);
}

int main() {
    {
        server_worker_pool pool(N_WORKERS);
        check(pool.n_workers() == N_WORKERS, "the pool starts the requested workers");
        test_each_index_once(pool);
        test_workers_run_concurrently(pool);
        test_each_index_once(pool);
    }
    test_no_workers();
    printf("OK\n");
    return 0;
}
