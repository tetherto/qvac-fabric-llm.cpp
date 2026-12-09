#include "llama-relative-pos.h"

#include <cstdio>
#include <string>
#include <system_error>
#include <vector>

static int n_failed = 0;

static constexpr int64_t  N_KV        = 37;
static constexpr uint32_t N_TOKENS    = 23;
static constexpr uint32_t N_STREAMS   = 3;
static constexpr uint32_t EXTENT      = 16;
static constexpr uint32_t FIRST_POS   = 40; // position of the first query: cells up to EXTENT before it are in range
static constexpr int32_t  UNFILLED    = -1;

// cells of a stream: empty ones, ones in range of the queries, ones too far before them and ones after them
static std::vector<uint32_t> stream_cells(uint32_t stream) {
    std::vector<uint32_t> cells(N_KV);
    for (int64_t j = 0; j < N_KV; ++j) {
        const bool empty = (j + stream) % 5 == 0;
        cells[j] = empty ? LLAMA_RELATIVE_POS_EMPTY_CELL : (uint32_t) (2*j + 3*stream);
    }
    return cells;
}

struct relative_pos_case {
    std::vector<std::vector<uint32_t>> cells; // per stream
    std::vector<const uint32_t *>      cell_pos;
    std::vector<llama_pos>             pos;
    std::vector<int32_t>               data;

    llama_relative_pos_rows rows() {
        return { pos.data(), &cell_pos, (uint32_t) pos.size(), EXTENT, N_KV, data.data() };
    }
};

static void add_token(relative_pos_case & c, uint32_t i) {
    c.cell_pos.push_back(c.cells[i % N_STREAMS].data());
    c.pos.push_back((llama_pos) (FIRST_POS + i));
}

static relative_pos_case make_case(uint32_t n_tokens) {
    relative_pos_case c;
    for (uint32_t s = 0; s < N_STREAMS; ++s) {
        c.cells.push_back(stream_cells(s));
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        add_token(c, i);
    }
    c.data.assign((size_t) n_tokens * N_KV, UNFILLED);
    return c;
}

// the distance by its definition, without the unsigned wrap of the filled rows
static int32_t expected_distance(uint32_t cell, llama_pos pos) {
    if (cell == LLAMA_RELATIVE_POS_EMPTY_CELL || (int64_t) cell > (int64_t) pos || (int64_t) pos - cell >= EXTENT) {
        return (int32_t) EXTENT;
    }
    return (int32_t) (pos - (llama_pos) cell);
}

static bool row_matches(const relative_pos_case & c, uint32_t i) {
    for (int64_t j = 0; j < N_KV; ++j) {
        if (c.data[(size_t) i * N_KV + j] != expected_distance(c.cell_pos[i][j], c.pos[i])) {
            return false;
        }
    }
    return true;
}

static bool all_rows_match(const relative_pos_case & c) {
    for (uint32_t i = 0; i < c.pos.size(); ++i) {
        if (!row_matches(c, i)) {
            return false;
        }
    }
    return true;
}

static void expect(bool ok, const std::string & name) {
    if (!ok) {
        printf("FAIL %s\n", name.c_str());
        n_failed++;
    }
}

static void test_one_thread_fills_by_definition() {
    relative_pos_case c = make_case(N_TOKENS);
    llama_relative_pos_fill(c.rows(), 0, N_TOKENS);
    expect(all_rows_match(c), "one thread");
}

// the rows of several streams, also with fewer tokens than threads, which leaves some threads an empty share
static void test_threads_fill_what_one_thread_fills() {
    for (const uint32_t n_tokens : { 0u, 1u, 5u, N_TOKENS }) {
        for (const uint32_t n_threads : { 1u, 2u, 3u, 8u }) {
            relative_pos_case c = make_case(n_tokens);
            llama_relative_pos_fill_parallel(c.rows(), n_threads);
            expect(all_rows_match(c), std::to_string(n_threads) + " threads, " + std::to_string(n_tokens) + " tokens");
        }
    }
}

// a system that gives n_started threads and then no more: the calling thread fills the rest
static void test_calling_thread_fills_for_missing_threads() {
    for (const uint32_t n_started : { 0u, 1u, 3u }) {
        uint32_t n_asked = 0;
        const llama_relative_pos_start_fn start = [&](std::vector<std::thread> & threads, const llama_relative_pos_rows & rows, uint32_t begin, uint32_t end) {
            if (n_asked++ >= n_started) {
                throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
            }
            llama_relative_pos_start_thread(threads, rows, begin, end);
        };
        relative_pos_case c = make_case(N_TOKENS);
        llama_relative_pos_fill_parallel(c.rows(), LLAMA_RELATIVE_POS_MAX_THREADS, start);
        expect(all_rows_match(c), std::to_string(n_started) + " threads started of " + std::to_string(LLAMA_RELATIVE_POS_MAX_THREADS));
    }
}

int main() {
    test_one_thread_fills_by_definition();
    test_threads_fill_what_one_thread_fills();
    test_calling_thread_fills_for_missing_threads();

    printf("%s\n", n_failed == 0 ? "all checks passed" : "some checks failed");
    return n_failed == 0 ? 0 : 1;
}
