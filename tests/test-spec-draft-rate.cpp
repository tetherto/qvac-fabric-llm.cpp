#include "arg.h"
#include "spec-draft-rate.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <vector>

#undef NDEBUG
#include <cassert>
#include <cmath>

static void test_stream(bool flat, const std::vector<int32_t> & widths, const std::array<std::size_t, 8> & expected) {
    common_spec_draft_rate policy(flat);
    // Seven .8 proposals each round. Outcomes are matching tokens in the full proposal, censored at the chosen width.
    constexpr std::array<std::size_t, 8> matches = {7, 7, 0, 2, 7, 7, 7, 0};
    for (std::size_t i = 0; i < matches.size(); ++i) {
        policy.probs.assign(7, 0.8f);
        const std::size_t width = policy.choose(widths);
        assert(width == expected[i]);
        policy.probs.resize(width);
        policy.observe(std::min(width, matches[i]));
        assert(policy.probs.empty());
    }
}

static void test_caps() {
    common_spec_draft_rate policy(false);
    const std::vector<int32_t> widths = {2, 4, 7};
    constexpr std::array<std::size_t, 8> expected = {0, 0, 2, 2, 4, 4, 4, 7};
    for (std::size_t cap = 0; cap < expected.size(); ++cap) {
        policy.probs.assign(cap, 0.999f);
        assert(policy.choose(widths) == expected[cap]);
        assert(policy.choose({}) == cap);
    }
    policy.probs.assign(7, 0.01f); // All gains are negative: choose the least costly legal width, not zero.
    assert(policy.choose(widths) == 2);
    assert(policy.choose({}) == 1);
    policy.probs.assign(7, std::numeric_limits<float>::quiet_NaN());
    assert(policy.choose(widths) == 2);
}

static void test_rate_learning() {
    common_spec_draft_rate policy(false);
    // These rejections change the rate without touching the probe's bins. Its second row survives with .66 * .21.
    for (int n = 0; n <= 11; ++n) {
        policy.probs = {0.8f, 0.3f};
        assert(policy.choose({}) == (n < 11 ? 1u : 2u));
        policy.probs = {0.999f};
        policy.observe(0);
    }
}

static bool parse(common_params & params, std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto & arg : args) {
        argv.push_back(arg.data());
    }
    return common_params_parse(argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER);
}

static void test_width_args() {
    common_params p;
    assert(!parse(p, {"server", "--spec-draft-n-auto-confidence"}));
    for (const char * bad : {"0", "-1", "2,2", "4,2", "2,8", "1,", ",2", "2,,4", "2x", "2, 4",
                             "1.5", "+2", "3000000000"}) {
        assert(!parse(p, {"server", "--spec-draft-widths", bad, "--spec-draft-n-max", "7"}));
    }
    assert(parse(p, {"server", "--spec-draft-widths", "2,4,7", "--spec-draft-n-auto-confidence",
                     "--spec-draft-n-auto", "--spec-draft-n-max", "7"}));
    assert(p.speculative.draft.widths == std::vector<int32_t>({2, 4, 7}));
    assert(p.speculative.draft.n_auto_confidence);
    assert(parse(p, {"server", "--spec-draft-widths", ""}));
    assert(p.speculative.draft.widths.empty());
}

static void test_implicit_limit() {
    constexpr int32_t limit = common_params_speculative_draft::n_max_dflash;
    for (int32_t width : {limit, limit + 1}) {
        common_params p;
        assert(parse(p, {"server", "--offline", "--spec-type", "draft-dflash2", "--spec-draft-widths", std::to_string(width)}));
        auto handler = common_models_handler_init(p, LLAMA_EXAMPLE_SERVER);
        bool accepted = true;
        try {
            common_models_handler_apply(handler, p);
        } catch (const std::invalid_argument &) {
            accepted = false;
        }
        assert(accepted == (width == limit));
    }
}

static void test_packed() {
    common_spec_draft_rate a(false), b(false), c(false);
    a.probs.assign(7, 1.0f);
    b.probs.assign(7, 0.01f);
    const auto choose = common_spec_draft_rate::choose_packed;
    assert(choose({ &a, &b }) == std::vector<std::size_t>({7, 1}));
    assert(choose({ &b, &a }) == std::vector<std::size_t>({1, 7}));
    // A slot can run up against its remaining token budget.
    a.probs.resize(4);
    b.probs.assign(1, 1.0f);
    assert(choose({ &a, &b }) == std::vector<std::size_t>({4, 1}));
    assert(choose({ &a, &b, &c }) == std::vector<std::size_t>({4, 1, 0}));
    // A high-confidence suffix cannot bypass a low-confidence first token.
    c.probs.assign(7, 1.0f);
    c.probs.front() = 0;
    a.probs.assign(7, 1.0f);
    b.probs = a.probs;
    assert(choose({ &a, &b, &c }) == std::vector<std::size_t>({7, 7, 1}));
    assert(c.probs.size() == 7);
}

static void test_split_draft_warning_once() {
    using rate = common_spec_draft_rate;
    bool warned = false;
    assert(!rate::note_split_draft(warned, 0));
    assert(!rate::note_split_draft(warned, 1));
    assert(!warned);
    assert(rate::note_split_draft(warned, 2));
    for (int step = 0; step < 5; ++step) {
        assert(!rate::note_split_draft(warned, 3));
    }
}

static void test_joint_pricing_only_on_radv_gfx1151() {
    using rate = common_spec_draft_rate;
    const std::vector<int32_t> none, fixed = {2, 4};
    assert(rate::prices_jointly(true, 2, none));
    assert(rate::prices_jointly(true, 8, none));
    assert(!rate::prices_jointly(false, 2, none));
    assert(!rate::prices_jointly(false, 8, none));
    assert(!rate::prices_jointly(true, 1, none));
    assert(!rate::prices_jointly(true, 2, fixed));
}

static void test_other_devices_keep_the_learned_rate() {
    common_spec_draft_rate a(false), b(false);
    a.probs.assign(7, 0.9f);
    b.probs.assign(7, 0.9f);
    // off RADV gfx1151 each policy chooses alone from its learned rate; the fixed step costs would give 4 and 4
    assert(a.choose({}) == 7 && b.choose({}) == 7);
    assert(common_spec_draft_rate::choose_packed({ &a, &b }) == std::vector<std::size_t>({4, 4}));
}

static void test_packed_step_cost() {
    using rate = common_spec_draft_rate;
    const auto near = [](double a, double b) { return std::abs(a - b) < 1e-9; };
    // fixed + per-sequence + per-row, then the knee above 6 rows and the matrix saving above 32
    assert(near(rate::packed_step_ms(1, 0.0), rate::packed_fixed_ms + rate::packed_per_seq_ms));
    assert(near(rate::packed_step_ms(2, 6.0), rate::packed_fixed_ms + 2 * rate::packed_per_seq_ms + 6.0 * rate::packed_per_row_ms));
    assert(near(rate::packed_step_ms(2, 8.0) - rate::packed_step_ms(2, 6.0),
                2.0 * rate::packed_per_row_ms + 2.0 * rate::packed_knee_ms));
    const double marginal_above = rate::packed_step_ms(2, 40.0) - rate::packed_step_ms(2, 32.0);
    assert(near(marginal_above, 8.0 * (rate::packed_per_row_ms + rate::packed_knee_ms - rate::packed_matrix_save_ms)));
}

int main() {
    test_packed();
    test_packed_step_cost();
    test_split_draft_warning_once();
    test_joint_pricing_only_on_radv_gfx1151();
    test_other_devices_keep_the_learned_rate();
    test_stream(false, {2, 4, 7}, {4, 4, 7, 7, 4, 7, 7, 7});
    test_stream(true,  {2, 4, 7}, {2, 2, 2, 2, 4, 4, 4, 4});
    test_stream(false, {},        {4, 5, 6, 6, 5, 6, 7, 7});
    test_stream(true,  {},        {2, 2, 3, 3, 3, 3, 4, 4});
    test_caps();
    test_rate_learning();
    test_width_args();
    test_implicit_limit();
}
