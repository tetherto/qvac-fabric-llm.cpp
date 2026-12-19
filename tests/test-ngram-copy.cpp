#include "ngram-copy.h"
#include "speculative.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

using copy = common_ngram_copy;

static constexpr size_t      prompt_len   = 256;
static constexpr llama_token first_token  = 100;
static constexpr int32_t     max_draft    = copy::max_rows - 1;
static constexpr int32_t     first_draft  = copy::initial_rows - 1;
static constexpr int32_t     fallback_m   = 6;

static llama_tokens range(size_t count, llama_token first) {
    llama_tokens tokens(count);
    std::iota(tokens.begin(), tokens.end(), first);
    return tokens;
}

struct fixture {
    common_speculative_ptr spec;
    llama_tokens prompt = range(prompt_len, first_token);

    explicit fixture(bool fallback = false) {
        common_params_speculative params;
        params.types = common_speculative_types_from_names({ "ngram-copy" });
        if (fallback) {
            params.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
            params.ngram_simple.size_n = 4;
            params.ngram_simple.size_m = fallback_m;
        }
        GGML_ASSERT(common_speculative_n_max(&params) == max_draft);
        GGML_ASSERT(common_speculative_n_max(&params, false) == (fallback ? fallback_m : 0));
        GGML_ASSERT(params.need_n_rs_seq() == 0);
        spec.reset(common_speculative_init(params, 1));
        GGML_ASSERT(common_speculative_n_max(spec.get()) == max_draft);
        GGML_ASSERT(common_speculative_n_max(spec.get(), false) == (fallback ? fallback_m : 0));
    }

    void begin(bool prompt_copy = true) {
        common_speculative_begin(spec.get(), 0, prompt, prompt_copy);
    }

    llama_tokens draft(llama_token last, size_t matched, int32_t copy_cap = max_draft, float temp = 0.0f, int32_t ordinary_cap = -1) {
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
    GGML_ASSERT(f.draft(131, copy::min_match).empty());
    GGML_ASSERT(f.draft(131, copy::min_match - 1).empty());
    GGML_ASSERT(f.draft(131, copy::min_match, -1).empty()); // an unset copy budget is off
    GGML_ASSERT(f.draft(131, copy::min_match, max_draft, 0.5f).empty());
    GGML_ASSERT(f.draft(131, copy::min_match, 2).empty());
    GGML_ASSERT(f.draft(131, copy::min_match) == range(first_draft, 132));
    f.accept(4);
    GGML_ASSERT(f.draft(135, copy::resume_match) == range(first_draft, 136));
    f.accept(copy::min_draft);
    GGML_ASSERT(f.draft(139, copy::resume_match).empty());
    GGML_ASSERT(f.draft(353, copy::low_trust_match).empty()); // only two source tokens left
    GGML_ASSERT(f.draft(999, copy::low_trust_match).empty());
}

static void test_request_that_cannot_copy_is_not_indexed() {
    fixture f;
    f.begin(false);
    GGML_ASSERT(f.draft(131, copy::min_match).empty());
    GGML_ASSERT(f.draft(131, copy::min_match).empty());
    f.begin();
    GGML_ASSERT(f.draft(131, copy::min_match).empty()); // the first lookup after begin is skipped
    GGML_ASSERT(f.draft(131, copy::min_match) == range(first_draft, 132));
}

static void test_miss_forgets_resume() {
    fixture f;
    f.begin();
    GGML_ASSERT(f.draft(131, copy::min_match).empty());
    GGML_ASSERT(f.draft(131, copy::min_match) == range(first_draft, 132));
    f.accept(copy::min_draft + 1);
    // A lookup that finds nothing drops the resume point, so a short match no longer passes.
    GGML_ASSERT(f.draft(999, copy::low_trust_match).empty());
    GGML_ASSERT(f.draft(135, copy::resume_match).empty());
}

static void test_miss_resets_growth() {
    fixture f;
    f.begin();
    GGML_ASSERT(f.draft(131, copy::low_trust_match).empty());
    GGML_ASSERT(f.draft(131, copy::low_trust_match) == range(first_draft, 132));
    f.accept(first_draft);
    GGML_ASSERT(f.draft(999, copy::low_trust_match).empty());
    // One full accept before the miss and one after are not two in a row.
    GGML_ASSERT(f.draft(131, copy::low_trust_match) == range(first_draft, 132));
    f.accept(first_draft);
    GGML_ASSERT(f.draft(131, copy::low_trust_match) == range(first_draft, 132));
}

static void test_begin_rebuilds_the_index() {
    fixture f;
    f.begin();
    GGML_ASSERT(f.draft(131, copy::min_match).empty());
    GGML_ASSERT(f.draft(131, copy::min_match) == range(first_draft, 132));
    f.prompt = range(prompt_len, first_token + 1000);
    f.begin();
    GGML_ASSERT(f.draft(131, copy::min_match).empty());
    GGML_ASSERT(f.draft(131, copy::min_match).empty());
    for (const size_t length : { size_t(0), size_t(1), copy::min_draft }) {
        f.prompt = range(length, first_token);
        f.begin();
        GGML_ASSERT(f.draft(131, copy::min_match).empty());
        GGML_ASSERT(f.draft(131, copy::min_match).empty());
    }
}

static void test_last_type_is_safe() {
    fixture f;
    GGML_ASSERT(common_speculative_last_type(nullptr, 0) == COMMON_SPECULATIVE_TYPE_NONE);
    GGML_ASSERT(common_speculative_last_type(f.spec.get(), 0) == COMMON_SPECULATIVE_TYPE_NONE);
    bool threw = false;
    try {
        common_speculative_last_type(f.spec.get(), 1);
    } catch (const std::out_of_range &) {
        threw = true;
    }
    GGML_ASSERT(threw);
}

static void test_width() {
    fixture f;
    f.begin();
    GGML_ASSERT(f.draft(131, copy::low_trust_match).empty());
    for (int32_t width = first_draft; width < max_draft; width = 2 * (width + 1) - 1) {
        GGML_ASSERT(f.draft(131, copy::low_trust_match, copy::min_draft) == range(copy::min_draft, 132));
        f.accept(copy::min_draft);
        for (int i = 0; i < 2; ++i) {
            GGML_ASSERT(f.draft(131, copy::low_trust_match) == range(width, 132));
            f.accept(width);
        }
    }
    for (int i = 0; i < 3; ++i) {
        GGML_ASSERT(f.draft(131, copy::low_trust_match) == range(max_draft, 132));
        f.accept(max_draft);
    }
    GGML_ASSERT(f.draft(131, copy::low_trust_match) == range(max_draft, 132));
    f.accept(max_draft - 1);
    GGML_ASSERT(f.draft(131, copy::low_trust_match) == range(first_draft, 132));
    f.accept(0);
    GGML_ASSERT(f.draft(131, copy::low_trust_match) == range(first_draft, 132));
    f.accept(0);
    GGML_ASSERT(f.draft(131, copy::min_match).empty());
    GGML_ASSERT(f.draft(131, copy::low_trust_match - 1).empty());
    GGML_ASSERT(f.draft(131, copy::low_trust_match) == range(first_draft, 132));
    f.accept(first_draft);
    f.begin();
    GGML_ASSERT(f.draft(131, copy::min_match).empty());
    GGML_ASSERT(f.draft(131, copy::min_match) == range(first_draft, 132));
}

static void test_independent_budgets() {
    fixture f(true);
    f.begin();

    // Five matching tokens give the ordinary four-gram a hit but not prompt-copy.
    GGML_ASSERT(f.draft(131, 5, max_draft, 0.0f, 2) == range(2, 132));
    GGML_ASSERT(common_speculative_last_type(f.spec.get(), 0) == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
    GGML_ASSERT(f.draft(131, 5, max_draft, 0.0f, 0).empty());
    GGML_ASSERT(f.draft(131, 5, 0, 0.0f, 4) == range(4, 132));

    GGML_ASSERT(f.draft(131, copy::min_match, 4, 0.0f, 0) == range(4, 132));
    f.accept(4);
    GGML_ASSERT(f.draft(131, copy::min_match, max_draft, 0.0f, 2) == range(first_draft, 132));
    f.accept(first_draft);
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
    test_last_type_is_safe();
    test_lookup();
    test_request_that_cannot_copy_is_not_indexed();
    test_miss_forgets_resume();
    test_miss_resets_growth();
    test_begin_rebuilds_the_index();
    test_width();
    test_independent_budgets();
    test_stateful_drafters();
}
