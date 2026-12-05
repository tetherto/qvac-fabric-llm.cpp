#pragma once

#include "ggml.h"

#include <cstdint>

// a drafter that shares the target head can rank the vocabulary with a coarse copy of it and rescore only the best
// rows with the exact head
static constexpr ggml_type LLAMA_HEAD_SHORTLIST_TYPE     = GGML_TYPE_Q2_K;
static constexpr int64_t   LLAMA_HEAD_SHORTLIST_SIZE     = 64;
// batches with more rows than this run the full head, which is no slower there
static constexpr int64_t   LLAMA_HEAD_SHORTLIST_MAX_ROWS = 32;
// Maximum rows in a host transfer or in the workers' combined dequantization scratch.
static constexpr int64_t LLAMA_HEAD_SHORTLIST_CHUNK_ROWS = 256;

struct llama_head_candidates {
    ggml_tensor * ids;    // I32 [top_k, n_rows]
    ggml_tensor * logits; // F32 [top_k, n_rows]
};

// the top_k columns of logits [n_cols, n_rows] in each row
llama_head_candidates llama_build_top_k(ggml_context * ctx, ggml_tensor * logits, int64_t top_k);

// the top_k rows of head x h per column of h [n_embd, n_rows]: the n_shortlist rows with the largest head_coarse x h
// logits, rescored with head; head and head_coarse are [n_embd, n_vocab]
llama_head_candidates llama_build_head_shortlist_top_k(ggml_context * ctx, ggml_tensor * head, ggml_tensor * head_coarse,
        ggml_tensor * h, int64_t n_shortlist, int64_t top_k);

// converts n_rows rows of src to LLAMA_HEAD_SHORTLIST_TYPE in dst, split over n_threads
void llama_head_shortlist_quantize(const void * src, ggml_type src_type, void * dst, int64_t n_rows,
        int64_t n_per_row, int n_threads);
