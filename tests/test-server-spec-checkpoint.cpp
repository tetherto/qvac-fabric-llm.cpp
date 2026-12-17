#include "log.h"
#include "server-context.h"
#include "server-task.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

static constexpr llama_token MATCH = 7;
static constexpr int DRAFT = 15;
static constexpr int N_PREDICT = DRAFT + 2;

struct checkpoint_trace {
    bool saved = false;
    bool restored = false;

    static void observe(ggml_log_level, const char * text, void * data) {
        auto & trace = *static_cast<checkpoint_trace *>(data);
        trace.saved |= std::strstr(text, "created speculative checkpoint") != nullptr;
        trace.restored |= std::strstr(text, "restoring speculative checkpoint") != nullptr;
    }
};

static void check_completion(server_context & ctx, bool n_auto) {
    // The first sampled 7 completes an earlier [8,7]. Auto gets a full match on its very first (k = 0) step.
    llama_tokens prompt(24, 9);
    prompt[1] = prompt.back() = 8;
    std::fill_n(prompt.begin() + 2, n_auto ? DRAFT + 1 : 2, MATCH);
    auto reader = ctx.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.tokens = server_tokens(std::move(prompt), false);
    task.params.n_predict = N_PREDICT;
    task.params.return_tokens = true;
    task.params.cache_prompt = false;
    task.params.sampling.temp = 0;
    task.params.sampling.logit_bias = {{ MATCH, 10000.0f }};
    reader.post_task(std::move(task));

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (true) {
        auto result = reader.next([&] { return std::chrono::steady_clock::now() > deadline; });
        GGML_ASSERT(result && !result->is_error());
        if (result->is_stop()) {
            const auto * final = dynamic_cast<const server_task_result_cmpl_final *>(result.get());
            GGML_ASSERT(final && final->tokens == llama_tokens(N_PREDICT, MATCH));
            GGML_ASSERT(!n_auto || final->stats.n_draft_accepted == DRAFT);
            GGML_ASSERT(final->stats.n_draft_tokens >= DRAFT);
            return;
        }
    }
}

static void check_rollback(const char * model, const char * drafter, int32_t ubatch, int32_t cap,
                           uint32_t expected_slots, bool expect_checkpoint, bool n_auto = false) {
    common_params params;
    params.model.path = model;
    params.n_gpu_layers = 0;
    params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 2;
    params.n_parallel = 1;
    params.n_ctx = 128;
    params.n_batch = 32;
    params.n_ubatch = ubatch;
    params.speculative.draft.n_auto = n_auto;
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
    if (drafter) {
        params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        params.speculative.draft.mparams.path = drafter;
        params.speculative.draft.n_max = 7;
    }
    params.speculative.ngram_simple.size_n = 2;
    params.speculative.ngram_simple.size_m = DRAFT;
    params.speculative.ngram_rs_max = cap;
    server_context ctx;
    GGML_ASSERT(ctx.load_model(params));
    GGML_ASSERT(llama_n_rs_seq(ctx.get_llama_context()) == expected_slots);

    checkpoint_trace trace;
    common_log_set_callback(common_log_main(), checkpoint_trace::observe, &trace);
    std::thread loop([&] { ctx.start_loop(); });
    check_completion(ctx, n_auto);
    ctx.terminate();
    loop.join();
    common_log_set_callback(common_log_main(), nullptr, nullptr);
    GGML_ASSERT(trace.saved == expect_checkpoint);
    GGML_ASSERT(trace.restored == trace.saved);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 3);
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    check_rollback(argv[1], argv[2], 32, DRAFT, DRAFT, false, true);
    check_rollback(argv[1], nullptr, 32, DRAFT, 0, true);
    check_rollback(argv[1], argv[2], 32, DRAFT, DRAFT, false);
    check_rollback(argv[1], argv[2], 32, 7, 7, true);
    check_rollback(argv[1], argv[2], 16, DRAFT, 14, true);
    check_rollback(argv[1], argv[2], 2, DRAFT, 0, true);
    // The same target still needs replay if the drafter itself cannot remove a suffix.
    check_rollback(argv[1], argv[1], 32, DRAFT, DRAFT, true);
}
