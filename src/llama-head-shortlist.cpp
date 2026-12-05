#include "llama-head-shortlist.h"

#include <algorithm>
#include <future>
#include <vector>

// t[cols[k, i], i] for t: [n_cols, n_rows] and cols: [top_k, n_rows]
static ggml_tensor * gather_cols(ggml_context * ctx, ggml_tensor * t, ggml_tensor * cols) {
    const int64_t n_rows = t->ne[1];
    return ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, t, 1, t->ne[0], n_rows), cols), cols->ne[0], n_rows);
}

llama_head_candidates llama_build_top_k(ggml_context * ctx, ggml_tensor * logits, int64_t top_k) {
    ggml_tensor * cols = ggml_top_k(ctx, logits, top_k);
    return { cols, gather_cols(ctx, logits, cols) };
}

llama_head_candidates llama_build_head_shortlist_top_k(ggml_context * ctx, ggml_tensor * head, ggml_tensor * head_coarse,
        ggml_tensor * h, int64_t n_shortlist, int64_t top_k) {
    const int64_t n_embd = h->ne[0];
    const int64_t n_rows = h->ne[1];

    ggml_tensor * shortlist = ggml_top_k(ctx, ggml_mul_mat(ctx, head_coarse, h), n_shortlist);
    ggml_tensor * rows      = ggml_get_rows(ctx, head, ggml_reshape_1d(ctx, shortlist, n_shortlist * n_rows));

    ggml_tensor * logits = ggml_mul_mat(ctx,
            ggml_reshape_3d(ctx, rows, n_embd, n_shortlist, n_rows),
            ggml_reshape_3d(ctx, h,    n_embd, 1,           n_rows));

    const llama_head_candidates best = llama_build_top_k(ctx, ggml_reshape_2d(ctx, logits, n_shortlist, n_rows), top_k);
    return { gather_cols(ctx, shortlist, best.ids), best.logits };
}

static void quantize_rows(const void * src, ggml_type src_type, void * dst, int64_t row_begin, int64_t row_end,
        int64_t n_per_row, int64_t scratch_rows) {
    const size_t dst_row = ggml_row_size(LLAMA_HEAD_SHORTLIST_TYPE, n_per_row);

    if (src_type == GGML_TYPE_F32) {
        ggml_quantize_chunk(LLAMA_HEAD_SHORTLIST_TYPE, (const float *) src + row_begin * n_per_row,
                (char *) dst + row_begin * dst_row, 0, row_end - row_begin, n_per_row, nullptr);
        return;
    }

    const auto * traits = ggml_get_type_traits(src_type);
    const size_t src_row = ggml_row_size(src_type, n_per_row);
    const int64_t chunk_rows = std::min(scratch_rows, row_end - row_begin);
    std::vector<float> f32(chunk_rows * n_per_row);
    for (int64_t r = row_begin; r < row_end; r += chunk_rows) {
        const int64_t n = std::min(chunk_rows, row_end - r);
        traits->to_float((const char *) src + r * src_row, f32.data(), n * n_per_row);
        ggml_quantize_chunk(LLAMA_HEAD_SHORTLIST_TYPE, f32.data(), (char *) dst + r * dst_row, 0, n, n_per_row, nullptr);
    }
}

static void quantize_parallel(const void * src, ggml_type src_type, void * dst, int64_t n_rows, int64_t n_per_row,
        int64_t rows_per_thread, int64_t scratch_rows, std::vector<std::future<void>> & workers) {
    // Futures join on unwind if a later worker fails to start or a scratch allocation fails.
    for (int64_t begin = rows_per_thread; begin < n_rows; begin += rows_per_thread) {
        workers.emplace_back(std::async(std::launch::async, quantize_rows, src, src_type, dst, begin,
                std::min(n_rows, begin + rows_per_thread), n_per_row, scratch_rows));
    }
    quantize_rows(src, src_type, dst, 0, rows_per_thread, n_per_row, scratch_rows);
}

static void join_workers(std::vector<std::future<void>> & workers) {
    for (auto & w : workers) {
        w.get();
    }
}

void llama_head_shortlist_quantize(const void * src, ggml_type src_type, void * dst, int64_t n_rows,
        int64_t n_per_row, int n_threads) {
    if (n_rows <= 0) {
        return;
    }
    const int64_t threads = std::min({n_rows, LLAMA_HEAD_SHORTLIST_CHUNK_ROWS, int64_t(std::max(1, n_threads))});
    const int64_t rows_per_thread = (n_rows - 1) / threads + 1;
    std::vector<std::future<void>> workers;
    workers.reserve((n_rows - 1) / rows_per_thread);
    quantize_parallel(src, src_type, dst, n_rows, n_per_row, rows_per_thread, LLAMA_HEAD_SHORTLIST_CHUNK_ROWS / threads, workers);
    join_workers(workers);
}
