#pragma once

#include "llama.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// The DFlash drafter injects the target features of the rows that the target just processed into its own context, see
// common_speculative_impl_draft_dflash::process(). The draft context keeps the rows of a sequence together in a
// ubatch, so one decode can carry the rows of several sequences: one pass over the draft weights for all of them
// instead of one per sequence.

// rows [beg, beg + n_rows) of the processed batch: rows of one sequence that one draft ubatch injects
struct common_speculative_inject_chunk {
    llama_seq_id seq_id;
    int32_t      beg;
    int32_t      n_rows;
};

// the rows [beg, beg + n_rows) of a sequence in pieces of at most n_ubatch rows
static inline void common_speculative_inject_add_chunks(
        std::vector<common_speculative_inject_chunk> & chunks, llama_seq_id seq_id, int32_t beg, int32_t n_rows, int32_t n_ubatch) {
    for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
        chunks.push_back({ seq_id, beg + offset, std::min(n_ubatch, n_rows - offset) });
    }
}

// Number of chunks from first on that one draft decode takes: chunks of different sequences while their rows fit
// n_rows_max. Two chunks of one sequence stay in separate decodes, as a ubatch boundary keeps them apart.
static inline size_t common_speculative_inject_count_chunks(
        const std::vector<common_speculative_inject_chunk> & chunks, size_t first, int32_t n_rows_max) {
    size_t  n_chunks = 1;
    int32_t n_rows   = chunks[first].n_rows;
    while (first + n_chunks < chunks.size()) {
        const common_speculative_inject_chunk & next = chunks[first + n_chunks];
        if (next.seq_id == chunks[first + n_chunks - 1].seq_id || n_rows + next.n_rows > n_rows_max) {
            break;
        }
        n_rows += next.n_rows;
        ++n_chunks;
    }
    return n_chunks;
}

static inline int32_t common_speculative_inject_count_rows(
        const std::vector<common_speculative_inject_chunk> & chunks, size_t first, size_t n_chunks) {
    int32_t n_rows = 0;
    for (size_t c = first; c < first + n_chunks; ++c) {
        n_rows += chunks[c].n_rows;
    }
    return n_rows;
}

// the number of chunks of each draft decode, in order
static inline std::vector<size_t> common_speculative_inject_plan(
        const std::vector<common_speculative_inject_chunk> & chunks, int32_t n_rows_max) {
    std::vector<size_t> plan;
    for (size_t first = 0; first < chunks.size(); first += plan.back()) {
        plan.push_back(common_speculative_inject_count_chunks(chunks, first, n_rows_max));
    }
    return plan;
}
