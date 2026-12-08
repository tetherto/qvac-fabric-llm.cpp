// A hybrid (recurrent) model makes context checkpoints near the end of a prompt, which splits the prompt batches before
// them. A task that does not cache its prompt makes no checkpoints, so its prompt runs in whole batches.

#include "server-context.h"
#include "server-task.h"

#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

static constexpr int  N_CTX          = 256;
static constexpr int  N_BATCH        = 32;
static constexpr int  N_PROMPT       = 90;
static constexpr int  N_THREADS      = 2;
static constexpr auto RESULT_TIMEOUT = std::chrono::seconds(60);

// with cache_prompt, batches also end N_BATCH and 4 tokens before the prompt end (the offsets 4 + n_ubatch clamped to
// n_batch, and 4)
static const std::vector<int32_t> SPLIT_BATCH_ENDS = {32, 58, 86, 90};
static const std::vector<int32_t> WHOLE_BATCH_ENDS = {32, 64, 90};

static void record_batch_end(std::vector<int32_t> & ends, const server_task_result_ptr & res) {
    const auto * partial = dynamic_cast<const server_task_result_cmpl_partial *>(res.get());
    if (partial == nullptr || !partial->is_progress || partial->progress.processed == 0) {
        return;
    }
    if (ends.empty() || ends.back() != partial->progress.processed) {
        ends.push_back(partial->progress.processed);
    }
}

static std::vector<int32_t> read_batch_ends(server_response_reader & reader) {
    const auto deadline = std::chrono::steady_clock::now() + RESULT_TIMEOUT;
    std::vector<int32_t> ends;
    while (true) {
        const auto res = reader.next([&] { return std::chrono::steady_clock::now() > deadline; });
        GGML_ASSERT(res != nullptr && !res->is_error());
        record_batch_end(ends, res);
        if (res->is_stop()) {
            return ends;
        }
    }
}

// the prompt tokens processed after each prompt batch, from the progress of a streamed completion
static std::vector<int32_t> prompt_batch_ends(server_context & ctx, llama_token token, bool cache_prompt) {
    auto reader = ctx.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.tokens = server_tokens(llama_tokens(N_PROMPT, token), false);
    task.params.cache_prompt    = cache_prompt;
    task.params.stream          = true;
    task.params.return_progress = true;
    task.params.n_predict       = 1;
    reader.post_task(std::move(task));
    return read_batch_ends(reader);
}

static void print_ends(const char * name, const std::vector<int32_t> & ends) {
    fprintf(stderr, "%s:", name);
    for (int32_t end : ends) {
        fprintf(stderr, " %d", end);
    }
    fprintf(stderr, "\n");
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <hybrid model.gguf>\n", argv[0]);
        return 1;
    }
    common_params params;
    params.model.path = argv[1];
    params.n_parallel = 1;
    params.n_ctx = N_CTX;
    params.n_batch = params.n_ubatch = N_BATCH;
    params.n_gpu_layers = 0;
    params.cpuparams.n_threads = params.cpuparams_batch.n_threads = N_THREADS;
    params.ctx_shift = false;

    server_context ctx;
    GGML_ASSERT(ctx.load_model(params));
    std::thread loop([&] { ctx.start_loop(); });

    // distinct prompts: neither request reuses the other's prefix
    const auto cached   = prompt_batch_ends(ctx, 7, true);
    const auto uncached = prompt_batch_ends(ctx, 9, false);

    ctx.terminate();
    loop.join();

    print_ends("cache_prompt=true batch ends", cached);
    print_ends("cache_prompt=false batch ends", uncached);
    GGML_ASSERT(cached == SPLIT_BATCH_ENDS);
    GGML_ASSERT(uncached == WHOLE_BATCH_ENDS);
    fprintf(stderr, "OK\n");
    return 0;
}
