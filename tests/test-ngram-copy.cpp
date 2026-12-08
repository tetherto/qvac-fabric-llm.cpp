#include "speculative.h"

#include <algorithm>
#include <numeric>

static llama_tokens range(size_t count, llama_token first) {
    llama_tokens tokens(count);
    std::iota(tokens.begin(), tokens.end(), first);
    return tokens;
}

struct fixture {
    common_speculative_ptr spec;
    llama_tokens prompt = range(256, 100);

    explicit fixture(bool fallback = false) {
        common_params_speculative params;
        params.types = common_speculative_types_from_names({ "ngram-copy" });
        if (fallback) {
            params.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
            params.ngram_simple.size_n = 4;
            params.ngram_simple.size_m = 6;
        }
        GGML_ASSERT(common_speculative_n_max(&params) == 63);
        GGML_ASSERT(common_speculative_n_max(&params, false) == (fallback ? 6 : 0));
        GGML_ASSERT(params.need_n_rs_seq() == 0);
        spec.reset(common_speculative_init(params, 1));
        GGML_ASSERT(common_speculative_n_max(spec.get()) == 63);
        GGML_ASSERT(common_speculative_n_max(spec.get(), false) == (fallback ? 6 : 0));
    }

    void begin() {
        common_speculative_begin(spec.get(), 0, prompt);
    }

    llama_tokens draft(llama_token last, size_t matched, int32_t copy_cap = 63, float temp = 0.0f, int32_t ordinary_cap = -1) {
        llama_tokens history = prompt;
        const auto suffix = range(matched - 1, last - (llama_token) matched + 1);
        history.insert(history.end(), suffix.begin(), suffix.end());
        llama_tokens result;
        auto & params = common_speculative_get_draft_params(spec.get(), 0);
        params = { true, ordinary_cap, (llama_pos) history.size(), last, &history, &result, nullptr, temp };
        params.prompt_copy = copy_cap > 0 && common_speculative_match_prompt(spec.get(), 0, history, last, copy_cap, temp);
        if (params.prompt_copy || ordinary_cap != 0) {
            common_speculative_draft(spec.get());
        }
        params = {};
        return result;
    }

    void accept(uint16_t n) {
        GGML_ASSERT(common_speculative_last_type(spec.get(), 0) == COMMON_SPECULATIVE_TYPE_NGRAM_COPY);
        common_speculative_accept(spec.get(), 0, n);
    }
};

static void test_lookup() {
    fixture f;
    // A newer occurrence has the same triple but a shorter backward match.
    const llama_tokens newer = { 2, 3, 4, 129, 130, 131, 7, 8, 9 };
    std::copy(newer.begin(), newer.end(), f.prompt.begin() + 100);
    f.begin();
    GGML_ASSERT(f.draft(131, 12).empty());
    GGML_ASSERT(f.draft(131, 11).empty());
    GGML_ASSERT(f.draft(131, 12, -1).empty()); // an unset copy budget is off
    GGML_ASSERT(f.draft(131, 12, 63, 0.5f).empty());
    GGML_ASSERT(f.draft(131, 12, 2).empty());
    GGML_ASSERT(f.draft(131, 12) == range(7, 132));
    f.accept(4);
    GGML_ASSERT(f.draft(135, 5) == range(7, 136));
    f.accept(3);
    GGML_ASSERT(f.draft(139, 5).empty());
    GGML_ASSERT(f.draft(353, 24).empty()); // only two source tokens left
    GGML_ASSERT(f.draft(999, 24).empty());
}

static void test_width() {
    fixture f;
    f.begin();
    GGML_ASSERT(f.draft(131, 24).empty());
    for (uint16_t width : { 7, 15, 31 }) {
        GGML_ASSERT(f.draft(131, 24, 3) == range(3, 132));
        f.accept(3);
        for (int i = 0; i < 2; ++i) {
            GGML_ASSERT(f.draft(131, 24) == range(width, 132));
            f.accept(width);
        }
    }
    for (int i = 0; i < 3; ++i) {
        GGML_ASSERT(f.draft(131, 24) == range(63, 132));
        f.accept(63);
    }
    GGML_ASSERT(f.draft(131, 24) == range(63, 132));
    f.accept(62);
    GGML_ASSERT(f.draft(131, 24) == range(7, 132));
    f.accept(0);
    GGML_ASSERT(f.draft(131, 24) == range(7, 132));
    f.accept(0);
    GGML_ASSERT(f.draft(131, 12).empty());
    GGML_ASSERT(f.draft(131, 23).empty());
    GGML_ASSERT(f.draft(131, 24) == range(7, 132));
    f.accept(7);
    f.begin();
    GGML_ASSERT(f.draft(131, 12).empty());
    GGML_ASSERT(f.draft(131, 12) == range(7, 132));
}

static void test_independent_budgets() {
    fixture f(true);
    f.begin();

    // Five matching tokens give the ordinary four-gram a hit but not prompt-copy.
    GGML_ASSERT(f.draft(131, 5, 63, 0.0f, 2) == range(2, 132));
    GGML_ASSERT(common_speculative_last_type(f.spec.get(), 0) == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
    GGML_ASSERT(f.draft(131, 5, 63, 0.0f, 0).empty());
    GGML_ASSERT(f.draft(131, 5, 0, 0.0f, 4) == range(4, 132));

    GGML_ASSERT(f.draft(131, 12, 4, 0.0f, 0) == range(4, 132));
    f.accept(4);
    GGML_ASSERT(f.draft(131, 12, 63, 0.0f, 2) == range(7, 132));
    f.accept(7);
}

static void test_stateful_drafters() {
    common_params_speculative params;
    for (const auto type : {COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, COMMON_SPECULATIVE_TYPE_DRAFT_MTP,
                            COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR}) {
        params.types = {COMMON_SPECULATIVE_TYPE_NGRAM_COPY, type};
        GGML_ASSERT(!common_speculative_supports_prompt_copy(params));
    }
}

int main() {
    test_lookup();
    test_width();
    test_independent_budgets();
    test_stateful_drafters();
}
