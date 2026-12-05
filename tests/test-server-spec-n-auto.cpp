#include "server-spec-n-auto.h"
#include "speculative.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <vector>

// step seconds of a 27B Q4_0 verify on an M3 Ultra by row count (llama-bench, one forward of n tokens)
static double t_m3(int32_t rows) {
    if (rows <= 1)  { return 0.025; }
    if (rows <= 8)  { return 0.039; }
    if (rows <= 16) { return 0.063; }
    if (rows <= 32) { return 0.111; }
    if (rows <= 48) { return 0.159; }
    return 0.204;
}

static std::vector<int32_t> seqs_of(int32_t n_gen) {
    std::vector<int32_t> seqs;
    for (int32_t i = 0; i < n_gen; ++i) {
        seqs.push_back(i);
    }
    return seqs;
}

// the first sample of a row count is dropped
static void time_rows(server_spec_n_auto & sa, int32_t rows, double t) {
    sa.observe_step(rows, t);
    if (sa.n_timed[rows] == 1) {
        sa.observe_step(rows, t);
    }
}

// runs n_steps steps with the given cost model and per-position acceptance p, returns how often each k was picked
// over the last half. like the server, a draft shorter than n_min comes back empty, and such a step (fewer rows than
// planned) is not timed
static std::map<int32_t, int32_t> simulate(server_spec_n_auto & sa, int32_t n_gen, int32_t n_steps, double p, int32_t n_min = 0) {
    // raw mt19937 output is the same everywhere, unlike the standard distributions
    std::mt19937 rng(42);
    auto u = [&rng]() { return (double) rng() / 4294967296.0; };
    std::map<int32_t, int32_t> hist;
    const auto seqs = seqs_of(n_gen);
    for (int32_t step = 0; step < n_steps; ++step) {
        const int32_t k_pick = sa.pick(seqs);
        if (step >= n_steps / 2) {
            hist[k_pick]++;
        }
        const int32_t k = k_pick < n_min ? 0 : k_pick;
        if (k == k_pick) {
            sa.observe_step(n_gen * (k + 1), t_m3(n_gen * (k + 1)));
        }
        for (const int32_t seq : seqs) {
            int32_t n_acc = 0;
            while (n_acc < k && u() < p) {
                ++n_acc;
            }
            if (k > 0) {
                sa.observe_verify(seq, k, n_acc);
            }
        }
    }
    return hist;
}

static int32_t mode_of(const std::map<int32_t, int32_t> & hist) {
    int32_t k_mode = -1;
    int32_t n_mode = -1;
    for (const auto & [k, n] : hist) {
        if (n > n_mode) {
            n_mode = n;
            k_mode = k;
        }
    }
    return k_mode;
}

// nothing measured: k = 0 is timed first, and its first sample does not count
static bool check_first_pick() {
    server_spec_n_auto sa;
    sa.init(1, 7, 0);
    const auto seqs = seqs_of(1);
    if (sa.pick(seqs) != 0) {
        return false;
    }
    sa.observe_step(1, 0.025);
    if (sa.t_meas(1) != 0.0 || sa.pick(seqs) != 0) {
        return false;
    }
    sa.observe_step(1, 0.025);
    return sa.t_meas(1) == 0.025;
}

// the estimate is the minimum of the last t_window samples, also when fewer are kept
static bool check_window_min() {
    server_spec_n_auto sa;
    sa.init(1, 3, 0);
    sa.observe_step(4, 0.010); // dropped
    sa.observe_step(4, 0.050);
    sa.observe_step(4, 0.040);
    if (sa.t_meas(4) != 0.040) {
        return false;
    }
    sa.observe_step(4, 0.060);
    sa.observe_step(4, 0.070);
    sa.observe_step(4, 0.080);
    if (sa.t_meas(4) != 0.040) {
        return false;
    }
    sa.observe_step(4, 0.090); // the 0.040 sample leaves the window
    return sa.t_meas(4) == 0.060;
}

// an unmeasured row count takes the time of the nearest measured smaller one
static bool check_estimate() {
    server_spec_n_auto sa;
    sa.init(2, 7, 0);
    time_rows(sa, 2, 0.030);
    time_rows(sa, 8, 0.040);
    return sa.t_est(5) == 0.030 && sa.t_est(12) == 0.040 && sa.t_est(1) == 0.0;
}

// probes stay in range when the best k is 0 or n_max
static bool check_probe_bounds() {
    for (const int32_t n_gen : { 1, 8 }) {
        server_spec_n_auto sa;
        sa.init(8, 7, 0);
        const auto hist = simulate(sa, n_gen, 400, n_gen == 1 ? 0.9 : 0.05);
        for (const auto & [k, n] : hist) {
            if (k < 0 || k > 7) {
                return false;
            }
        }
        if (mode_of(hist) != (n_gen == 1 ? 7 : 0)) {
            return false;
        }
    }
    return true;
}

// with --spec-draft-n-min, drafts shorter than it come back empty, so they are never picked
static bool check_n_min() {
    server_spec_n_auto sa;
    sa.init(1, 7, 3);
    const auto hist = simulate(sa, 1, 300, 0.7, 3);
    return hist.count(1) == 0 && hist.count(2) == 0 && mode_of(hist) == 7;
}

// the last k stays unless another one is more than (1 - r_keep) better
static bool check_hysteresis() {
    server_spec_n_auto sa;
    sa.init(1, 2, 0);
    const auto seqs = seqs_of(1);
    // no verifies yet: every position accepts with the prior 0.5, len(0..2) = 1, 1.5, 1.75
    time_rows(sa, 1, 0.025);  // 40 tokens/s
    time_rows(sa, 2, 0.030);  // 50
    time_rows(sa, 3, 0.0345); // 50.7
    sa.k_last[0] = 1;
    if (sa.pick(seqs) != 1) {
        return false;
    }
    sa.observe_step(3, 0.033); // 53.0
    return sa.pick(seqs) == 2;
}

// a new task on a slot drops the slot's acceptance, the all-slot rate stays as the prior
static bool check_reset_seq() {
    server_spec_n_auto sa;
    sa.init(2, 3, 0);
    for (int32_t i = 0; i < 20; ++i) {
        sa.observe_verify(0, 3, 0);
        sa.observe_verify(1, 3, 3);
    }
    const double p_all = (sa.n_hit[0] + 1.0) / (sa.n_reached[0] + 2.0);
    if (sa.p_accept(0, 0) >= p_all) {
        return false;
    }
    sa.reset_seq(0);
    return std::fabs(sa.p_accept(0, 0) - p_all) < 1e-12 && sa.p_accept(1, 0) > p_all;
}

// on the M3 cost model with p = 0.7 per position: 7 drafts for one slot, 1 for four, 0 or 1 for eight (within 5%)
static bool check_converges() {
    const struct {
        int32_t n_gen;
        int32_t k_lo;
        int32_t k_hi;
    } cases[] = { { 1, 7, 7 }, { 4, 1, 1 }, { 8, 0, 1 } };
    for (const auto & c : cases) {
        server_spec_n_auto sa;
        sa.init(8, 7, 0);
        const int32_t k = mode_of(simulate(sa, c.n_gen, 400, 0.7));
        if (k < c.k_lo || k > c.k_hi) {
            fprintf(stderr, "n_gen = %d: picked k = %d\n", c.n_gen, k);
            return false;
        }
    }
    return true;
}

static std::vector<float> draft_of(int32_t n, float p) {
    return std::vector<float>(n, p);
}

static std::vector<const std::vector<float> *> ptrs_of(const std::vector<std::vector<float>> & drafts) {
    std::vector<const std::vector<float> *> ptrs;
    for (const auto & d : drafts) {
        ptrs.push_back(&d);
    }
    return ptrs;
}

static bool bins_increase() {
    int32_t b_prev = server_spec_n_auto::p_bin(0.0f);
    for (float p = 0.0f; p <= 1.0f; p += 0.001f) {
        const int32_t b = server_spec_n_auto::p_bin(p);
        if (b < b_prev || b >= server_spec_n_auto::n_p_bins) {
            return false;
        }
        b_prev = b;
    }
    return server_spec_n_auto::p_bin(0.0f) == 0 && server_spec_n_auto::p_bin(1.0f) == server_spec_n_auto::n_p_bins - 1;
}

// bins grow with p, an unvisited bin gives its middle probability, and misses in one bin leave the others alone
static bool check_drafted_bins() {
    if (!bins_increase()) {
        return false;
    }
    server_spec_n_auto sa;
    sa.init(1, 7, 0);
    // 0.9 has 1 - p = 2^-3.32, so with one bin per halving it is in bin 3, whose middle is 1 - 2^-3.5
    const double middle = 1.0 - std::exp2(-3.5);
    if (std::fabs(sa.p_accept_drafted(0.9f) - middle) > 1e-12) {
        return false;
    }
    const double other = sa.p_accept_drafted(0.5f);
    for (int32_t i = 0; i < 50; ++i) {
        sa.observe_drafted({ 0.9f }, 0);
    }
    return sa.p_accept_drafted(0.9f) < 0.2 && sa.p_accept_drafted(0.5f) == other;
}

static bool ignores_invalid_probability(float invalid) {
    constexpr float valid = 0.75f;
    server_spec_n_auto sa, prefix;
    sa.init(1, 3, 0);
    prefix.init(1, 3, 0);
    sa.observe_drafted({ valid, invalid, 0.5f }, 3);
    prefix.observe_drafted({ valid }, 1);
    return sa.n_reached_p == prefix.n_reached_p && sa.n_hit_p == prefix.n_hit_p &&
           sa.p_accept_drafted(invalid) == 0.0;
}

static bool check_invalid_observation() {
    const float inf = std::numeric_limits<float>::infinity();
    for (float invalid : { 1.5f, -0.5f, inf, -inf, std::numeric_limits<float>::quiet_NaN() }) {
        if (!ignores_invalid_probability(invalid)) {
            return false;
        }
    }
    return true;
}

// an n_min above the drafter's block (which the drafter clamps) must not stop every draft
static bool check_drafted_n_min_above_n_max() {
    server_spec_n_auto sa;
    sa.init(1, 3, 5);
    const std::vector<std::vector<float>> drafts = { draft_of(3, 0.9f) };
    return sa.pick_drafted(1, ptrs_of(drafts)) == 3;
}

// a cut keeps the candidates and probabilities aligned with the draft: the controller reads a draft's probabilities
// only when there is one per token, and a cut never lengthens a draft
static bool check_cut_draft() {
    llama_tokens draft = { 1, 2, 3, 4, 5 };
    std::vector<std::vector<llama_token_data>> draft_q(draft.size());
    std::vector<float> draft_p = draft_of((int32_t) draft.size(), 0.9f);
    common_speculative_cut_draft(draft, &draft_q, &draft_p, 3);
    if (draft.size() != 3 || draft_q.size() != 3 || draft_p.size() != 3) {
        return false;
    }
    common_speculative_cut_draft(draft, &draft_q, &draft_p, 4);
    return draft.size() == 3 && draft_q.size() == 3 && draft_p.size() == 3;
}

// verify rows of a slot that drafts n_drafted tokens within its budget, cut to the step's k like spec_n_auto_cut
static int32_t verify_rows(int32_t n_ctx_room, int32_t n_remaining, bool length_shared, int32_t n_drafted, int32_t k) {
    const int32_t n_draft_max = server_spec_n_draft_max(n_ctx_room, n_remaining, length_shared);
    llama_tokens draft(std::max(0, std::min(n_drafted, n_draft_max)), 1);
    common_speculative_cut_draft(draft, nullptr, nullptr, (size_t) k);
    return 1 + (int32_t) draft.size();
}

// two slots at n_auto's k = 3, the second with 2 tokens left: sharing the step's length it drafts k like the first, so
// both verify k + 1 rows (one ubatch); alone it keeps the n_remaining - 1 cap, and the context room always caps
static bool check_finishing_slot_shared_length() {
    const int32_t n_ctx_room = 1000;
    const int32_t n_drafted  = 7;
    const int32_t k          = 3;
    const int32_t rows_long  = verify_rows(n_ctx_room, 100, true, n_drafted, k);
    const int32_t rows_short = verify_rows(n_ctx_room, 2,   true, n_drafted, k);
    if (rows_long != k + 1 || rows_short != k + 1) {
        return false;
    }
    return verify_rows(n_ctx_room, 2, false, n_drafted, k) == 2 &&
           server_spec_n_draft_max(n_ctx_room, -1, false) == n_ctx_room &&
           server_spec_n_draft_max(2, 100, true) == 2;
}

// until two row counts are timed, the longest cumulative cut at 0.5 (0.9^6 >= 0.5 > 0.9^7, 0.6 >= 0.5 > 0.6 * 0.8);
// then E - rate * T: at rate 10 the 7th draft adds 0.912^7 = 0.52 tokens for 0.014 s more, so k = 7
static bool check_drafted_fallback() {
    server_spec_n_auto sa;
    sa.init(2, 7, 0);
    const std::vector<std::vector<float>> drafts = { draft_of(7, 0.9f), { 0.6f, 0.8f } };
    if (sa.pick_drafted(2, ptrs_of(drafts)) != 6) {
        return false;
    }
    time_rows(sa, 2, 0.025);
    if (sa.pick_drafted(2, ptrs_of(drafts)) != 6) {
        return false;
    }
    time_rows(sa, 16, 0.039);
    sa.rate = 10.0;
    return sa.pick_drafted(2, ptrs_of(drafts)) == 7;
}

static constexpr int32_t WALK_TOP_K  = 2;
static constexpr int32_t WALK_ROWS   = 8;
static constexpr int32_t WALK_DRAFTS = 200;

// greedy lattice rows whose argmax transition has probability max(p_i, 1 - p_i) at row i
static std::vector<float> lattice_of(const std::vector<float> & p) {
    const size_t stride = WALK_TOP_K + WALK_TOP_K * WALK_TOP_K;
    std::vector<float> rows(stride * WALK_ROWS, 0.0f);
    for (int32_t i = 1; i < WALK_ROWS; ++i) {
        float * row = rows.data() + stride * i;
        row[0] = (float) (100 + i);
        row[1] = (float) (200 + i);
        for (int32_t pred = 0; pred < WALK_TOP_K; ++pred) {
            row[WALK_TOP_K + pred * WALK_TOP_K] = std::log(p[i - 1] / (1.0f - p[i - 1]));
        }
    }
    return rows;
}

// the draft and its probabilities of a greedy walk over the rows, cut at p_cum_min
static llama_tokens walk(const std::vector<float> & rows, float p_cum_min, std::vector<float> * draft_p) {
    common_params_speculative_draft params;
    params.n_max     = WALK_ROWS - 1;
    params.p_cum_min = p_cum_min;
    llama_tokens draft;
    common_speculative_lattice_walk(rows.data(), WALK_TOP_K + WALK_TOP_K * WALK_TOP_K, WALK_ROWS, WALK_TOP_K, params,
            nullptr, 1.0f, draft, nullptr, draft_p);
    return draft;
}

static bool check_nonfinite_walk() {
    constexpr float valid = 0.75f;
    auto transitions = draft_of(WALK_ROWS - 1, valid);
    transitions[1] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> probabilities;
    const auto draft = walk(lattice_of(transitions), 0.0f, &probabilities);
    return draft == llama_tokens{101} && probabilities.size() == 1 && std::fabs(probabilities.front() - valid) < 1e-6f;
}

// one step of n_gen random drafts: the fallback width is the longest draft the walk keeps at p_cum_min_dflash2, and
// with one slot exactly that slot's own cut
static bool fallback_is_walk_cut(int32_t n_gen, const std::function<double()> & u) {
    std::vector<std::vector<float>> drafts_p(n_gen);
    size_t k_walk = 0;
    for (auto & draft_p : drafts_p) {
        std::vector<float> p(WALK_ROWS - 1);
        for (float & x : p) {
            x = (float) (0.3 + 0.7 * u());
        }
        const auto rows = lattice_of(p);
        k_walk = std::max(k_walk, walk(rows, common_params_speculative_draft::p_cum_min_dflash2, nullptr).size());
        if (walk(rows, 0.0f, &draft_p).size() != (size_t) WALK_ROWS - 1) {
            return false;
        }
    }
    server_spec_n_auto sa;
    sa.init(n_gen, WALK_ROWS - 1, 0);
    return sa.pick_drafted(n_gen, ptrs_of(drafts_p)) == (int32_t) k_walk;
}

static bool check_drafted_fallback_walk() {
    std::mt19937 rng(7);
    const std::function<double()> u = [&rng]() { return (double) rng() / 4294967296.0; };
    for (int32_t i = 0; i < WALK_DRAFTS; ++i) {
        if (!fallback_is_walk_cut(1, u) || !fallback_is_walk_cut(4, u)) {
            return false;
        }
    }
    return true;
}

// the rate is the tokens of a timed step (one per generating slot plus the accepted drafts) over its time
static bool check_drafted_rate() {
    server_spec_n_auto sa;
    sa.init(2, 7, 0);
    const std::vector<std::vector<float>> drafts = { draft_of(3, 0.9f), draft_of(3, 0.9f) };
    for (int32_t step = 0; step < 2; ++step) {
        sa.pick_drafted(2, ptrs_of(drafts));
        sa.observe_verify(0, 3, 3);
        sa.observe_verify(1, 3, 1);
        sa.observe_step(8, 0.05); // the first sample of 8 rows is dropped
        if (step == 0 && sa.rate != 0.0) {
            return false;
        }
    }
    return std::fabs(sa.rate - 6.0 / 0.05) < 1e-9;
}

// at the same step times and rate, confident drafts are drafted to n_max and doubtful ones not at all
static bool check_drafted_confidence() {
    server_spec_n_auto sa;
    sa.init(1, 7, 0);
    for (int32_t rows = 1; rows <= 8; ++rows) {
        time_rows(sa, rows, t_m3(rows));
    }
    sa.rate = 60.0;
    const std::vector<std::vector<float>> confident = { draft_of(7, 0.999f) };
    const std::vector<std::vector<float>> doubtful  = { draft_of(7, 0.3f) };
    return sa.pick_drafted(1, ptrs_of(confident)) == 7 && sa.pick_drafted(1, ptrs_of(doubtful)) == 0;
}

static constexpr float DRAFT_P_EASY = 0.95f;
static constexpr float DRAFT_P_HARD = 0.3f;

// how many of the first k tokens of a draft pass, each with its own probability
static int32_t n_passed(const std::vector<float> & draft_p, int32_t k, const std::function<double()> & u) {
    int32_t n_acc = 0;
    while (n_acc < k && u() < draft_p[n_acc]) {
        ++n_acc;
    }
    return n_acc;
}

static void draw_drafts(std::vector<std::vector<float>> & drafts, const std::function<double()> & u) {
    for (auto & d : drafts) {
        d = draft_of(7, u() < 0.5 ? DRAFT_P_EASY : DRAFT_P_HARD);
    }
}

// tokens of one step's verify, fed back to the controller
static int32_t verify_step(server_spec_n_auto & sa, const std::vector<std::vector<float>> & drafts, int32_t k, bool use_p,
        const std::function<double()> & u) {
    int32_t tokens = 0;
    for (int32_t seq = 0; seq < (int32_t) drafts.size(); ++seq) {
        const int32_t n_acc = n_passed(drafts[seq], k, u);
        if (k > 0) {
            sa.observe_verify(seq, k, n_acc);
            if (use_p) {
                sa.observe_drafted(std::vector<float>(drafts[seq].begin(), drafts[seq].begin() + k), n_acc);
            }
        }
        tokens += n_acc + 1;
    }
    return tokens;
}

enum class width_policy { drafted, positions, cum_cut };

static int32_t pick_width(server_spec_n_auto & sa, width_policy policy, const std::vector<std::vector<float>> & drafts) {
    switch (policy) {
        case width_policy::drafted:   return sa.pick_drafted((int32_t) drafts.size(), ptrs_of(drafts));
        case width_policy::positions: return sa.pick(seqs_of((int32_t) drafts.size()));
        case width_policy::cum_cut:   return sa.k_cut_longest(ptrs_of(drafts));
    }
    return 0;
}

// each step every slot drafts 7 tokens that are all easy or all hard, half the time each; tokens per second of the
// last half of the steps on the M3 cost model, with one k for all slots from the policy
static double simulate_drafted(int32_t n_gen, int32_t n_steps, width_policy policy) {
    server_spec_n_auto sa;
    sa.init(8, 7, 0);
    std::mt19937 rng(42);
    const std::function<double()> u = [&rng]() { return (double) rng() / 4294967296.0; };
    std::vector<std::vector<float>> drafts(n_gen);
    double tokens  = 0.0;
    double seconds = 0.0;
    for (int32_t step = 0; step < n_steps; ++step) {
        draw_drafts(drafts, u);
        const int32_t k = pick_width(sa, policy, drafts);
        const int32_t n = verify_step(sa, drafts, k, policy == width_policy::drafted, u);
        const double  t = t_m3(n_gen * (k + 1));
        sa.observe_step(n_gen * (k + 1), t);
        if (step >= n_steps / 2) {
            tokens  += n;
            seconds += t;
        }
    }
    return tokens / seconds;
}

// the drafts' probabilities tell easy steps from hard ones, which the positions cannot: one slot gains at least 5%,
// eight slots (one k for a mix of easy and hard drafts) lose nothing; against the cum .50 cut one slot loses at most 1%
// and eight slots, where the longest cut drafts 7 whenever one draft is easy, gain
static bool check_drafted_converges() {
    const struct {
        int32_t n_gen;
        double  min_gain_pos;
        double  min_gain_cut;
    } cases[] = { { 1, 1.05, 0.99 }, { 8, 1.0, 1.0 } };
    for (const auto & c : cases) {
        const double r_p   = simulate_drafted(c.n_gen, 2000, width_policy::drafted);
        const double r_pos = simulate_drafted(c.n_gen, 2000, width_policy::positions);
        const double r_cut = simulate_drafted(c.n_gen, 2000, width_policy::cum_cut);
        printf("%d slots: %.1f tokens/s from the probabilities, %.1f from the positions, %.1f from the cum .50 cut\n",
                c.n_gen, r_p, r_pos, r_cut);
        if (r_p < c.min_gain_pos * r_pos || r_p < c.min_gain_cut * r_cut) {
            return false;
        }
    }
    return true;
}

int main() {
    const struct {
        bool (*fn)();
        const char * name;
    } checks[] = {
        { check_first_pick,   "nothing measured: k = 0 first, first sample dropped" },
        { check_window_min,   "estimate is the minimum of the last samples" },
        { check_estimate,     "unmeasured rows take the nearest smaller measured time" },
        { check_probe_bounds, "probes stay in range at k = 0 and k = n_max" },
        { check_n_min,        "drafts shorter than n_min are never picked" },
        { check_hysteresis,   "the last k stays within r_keep of the best" },
        { check_reset_seq,    "a new task drops the slot's acceptance" },
        { check_converges,    "converges on the M3 cost model" },
        { check_drafted_bins,       "probability bins: ordered, middle prior, independent" },
        { check_invalid_observation,   "invalid transition does not score or train a probability bin or its suffix" },
        { check_nonfinite_walk,        "greedy walk publishes only the finite prefix" },
        { check_drafted_fallback,      "drafted: the longest cum .50 cut until two row counts are timed" },
        { check_drafted_n_min_above_n_max, "drafted: n_min above n_max is clamped, not every draft dropped" },
        { check_cut_draft,             "a cut draft keeps one probability and candidate list per token" },
        { check_finishing_slot_shared_length, "a finishing slot drafts the shared length: equal rows, one ubatch" },
        { check_drafted_fallback_walk, "drafted: the fallback is the walk's own cut, the longest one for 4 slots" },
        { check_drafted_rate,       "drafted: the rate is a timed step's tokens over its time" },
        { check_drafted_confidence, "drafted: confident drafts long, doubtful ones none" },
        { check_drafted_converges,  "drafted: beats the positions on easy/hard drafts" },
    };

    int failures = 0;
    for (const auto & check : checks) {
        if (!check.fn()) {
            fprintf(stderr, "FAIL: %s\n", check.name);
            ++failures;
        }
    }

    return failures == 0 ? 0 : 1;
}
