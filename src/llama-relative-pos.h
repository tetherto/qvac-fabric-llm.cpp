#pragma once

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <system_error>
#include <thread>
#include <vector>

// Distances of the queries of a ubatch to the cells of their KV stream, see llama_kv_cache::set_input_relative_pos.

// position of an empty cell: its distance to any query position wraps past every extent
static constexpr uint32_t LLAMA_RELATIVE_POS_EMPTY_CELL     = 0x80000000u;
static constexpr int64_t  LLAMA_RELATIVE_POS_MIN_PER_THREAD = 4 * 1024 * 1024; // elements one thread fills before another one pays off
static constexpr uint32_t LLAMA_RELATIVE_POS_MAX_THREADS    = 8;

struct llama_relative_pos_rows {
    const llama_pos *                     pos;      // per token
    const std::vector<const uint32_t *> * cell_pos; // per token: the positions of the cells of its stream
    uint32_t                              n_tokens;
    uint32_t                              extent;
    int64_t                               n_kv;
    int32_t *                             data;     // [n_kv, n_tokens]
};

// distance of one query to each cell, extent for a cell that is empty, later than the query, or too far before it
static inline void llama_relative_pos_row(const uint32_t * cell_pos, uint32_t pos, uint32_t extent, int64_t n_kv, int32_t * row) {
    for (int64_t j = 0; j < n_kv; ++j) {
        const uint32_t distance = pos - cell_pos[j];
        row[j] = (int32_t) (distance < extent ? distance : extent);
    }
}

static inline void llama_relative_pos_fill(const llama_relative_pos_rows & rows, uint32_t begin, uint32_t end) {
    for (uint32_t i = begin; i < end; ++i) {
        llama_relative_pos_row((*rows.cell_pos)[i], (uint32_t) rows.pos[i], rows.extent, rows.n_kv, rows.data + i * rows.n_kv);
    }
}

static inline uint32_t llama_relative_pos_thread_count(const llama_relative_pos_rows & rows) {
    const int64_t  n_elements = rows.n_kv * rows.n_tokens;
    const uint32_t wanted     = (uint32_t) std::min<int64_t>(LLAMA_RELATIVE_POS_MAX_THREADS, n_elements / LLAMA_RELATIVE_POS_MIN_PER_THREAD);
    return std::max<uint32_t>(1, std::min(wanted, std::max<uint32_t>(1, std::thread::hardware_concurrency() / 2)));
}

// the threads that fill rows, joined when the scope ends: also when starting one of them throws
struct llama_relative_pos_workers {
    std::vector<std::thread> threads;

    llama_relative_pos_workers() = default;
    llama_relative_pos_workers(const llama_relative_pos_workers &) = delete;
    llama_relative_pos_workers & operator=(const llama_relative_pos_workers &) = delete;

    ~llama_relative_pos_workers() {
        for (std::thread & thread : threads) {
            thread.join();
        }
    }
};

// starts a thread that fills the rows [begin, end); throws std::system_error when the system has no thread to give
using llama_relative_pos_start_fn = std::function<void(std::vector<std::thread> & threads, const llama_relative_pos_rows & rows, uint32_t begin, uint32_t end)>;

static inline void llama_relative_pos_start_thread(std::vector<std::thread> & threads, const llama_relative_pos_rows & rows, uint32_t begin, uint32_t end) {
    threads.emplace_back(llama_relative_pos_fill, std::cref(rows), begin, end);
}

// first row of the share of thread t when n_threads threads share the rows
static inline uint32_t llama_relative_pos_share_begin(const llama_relative_pos_rows & rows, uint32_t t, uint32_t n_threads) {
    return (uint32_t) ((uint64_t) rows.n_tokens * t / n_threads);
}

// Starts the threads 1 .. n_threads - 1 on their shares of the rows. Returns the first row that no thread took: the
// number of rows, or the start of the share of the thread that could not be started.
static inline uint32_t llama_relative_pos_start_workers(
        llama_relative_pos_workers & workers, const llama_relative_pos_rows & rows, uint32_t n_threads, const llama_relative_pos_start_fn & start) {
    for (uint32_t t = 1; t < n_threads; ++t) {
        const uint32_t begin = llama_relative_pos_share_begin(rows, t, n_threads);
        try {
            start(workers.threads, rows, begin, llama_relative_pos_share_begin(rows, t + 1, n_threads));
        } catch (const std::system_error &) {
            return begin;
        }
    }
    return rows.n_tokens;
}

// Fills all rows with n_threads threads, the calling one among them. The calling thread also fills the rows of the
// threads that could not be started.
static inline void llama_relative_pos_fill_parallel(
        const llama_relative_pos_rows & rows, uint32_t n_threads, const llama_relative_pos_start_fn & start = llama_relative_pos_start_thread) {
    llama_relative_pos_workers workers;
    const uint32_t first_untaken = llama_relative_pos_start_workers(workers, rows, n_threads, start);
    llama_relative_pos_fill(rows, 0, llama_relative_pos_share_begin(rows, 1, n_threads));
    llama_relative_pos_fill(rows, first_untaken, rows.n_tokens);
}
