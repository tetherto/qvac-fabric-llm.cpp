#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

// rows [first, first + count) of a batch run through a program of size rows, padded when count < size
struct llama_coreml_ffn_chunk {
    int64_t first, count, size;
};

// each chunk adds about 5 graph nodes per layer and 2 more with two packages; 64 one-package chunks (a 4096-token ubatch
// on 4B and 9B) fit within max_nodes, so two packages get half as many
constexpr size_t llama_coreml_ffn_max_chunks = 64;

// with both programs loaded, a longer rest after the full large chunks runs faster as one padded large chunk than as
// small chunks (measured on 0.8B and 2B, M4)
constexpr int64_t llama_coreml_ffn_max_small_rest = 128;

// Core ML chunks of an n-row batch: full large_rows chunks if the large program is loaded, then the rest in small_rows
// chunks (the last one padded) if the small program is loaded, unless the large one is too and the rest is longer than
// llama_coreml_ffn_max_small_rest rows. Otherwise a rest of min_tokens or more is padded to large_rows and a shorter one
// stays on Metal. Empty when the batch keeps the normal FFN: fewer than min_tokens rows or more than max_chunks chunks.
inline std::vector<llama_coreml_ffn_chunk> llama_coreml_ffn_plan(int64_t n, int64_t min_tokens, bool large, bool small,
        int64_t large_rows, int64_t small_rows, size_t max_chunks) {
    std::vector<llama_coreml_ffn_chunk> chunks;
    if (n < min_tokens) { return chunks; }
    int64_t covered = 0;
    for (; large && n - covered >= large_rows; covered += large_rows) { chunks.push_back({covered, large_rows, large_rows}); }
    const int64_t rest = n - covered;
    if (small && !(large && rest > llama_coreml_ffn_max_small_rest)) {
        for (; covered < n; covered += small_rows) { chunks.push_back({covered, std::min(small_rows, n - covered), small_rows}); }
    } else if (rest >= min_tokens) {
        chunks.push_back({covered, rest, large_rows});
    }
    if (chunks.size() > max_chunks) { chunks.clear(); }
    return chunks;
}
