#include "ngram-map.h"

#include <algorithm>

#undef NDEBUG
#include <cassert>

// the lookup of the original ngram-simple, kept as the reference for strix_period = false
static llama_tokens original_ngram_simple_draft(uint16_t size_ngram, uint16_t size_mgram,
        const llama_tokens & tokens, llama_token sampled) {
    const size_t cur_len = tokens.size();
    const size_t n_draft_min = size_ngram;
    const size_t n_draft_max = size_mgram;
    llama_tokens draft_tokens;
    if (cur_len <= static_cast<size_t>(n_draft_min + n_draft_max + 1)) {
        return draft_tokens;
    }
    llama_tokens pattern;
    for (size_t j = cur_len - n_draft_min + 1; j < cur_len; ++j) {
        pattern.push_back(tokens[j]);
    }
    pattern.push_back(sampled);
    size_t match_pos = 0;
    for (size_t j = cur_len - n_draft_min - 1; j > 0; --j) {
        bool match = true;
        for (size_t k = 0; k < pattern.size(); ++k) {
            if (tokens[j + k] != pattern[k]) {
                match = false;
                break;
            }
        }
        if (match) {
            match_pos = j;
            break;
        }
    }
    if (match_pos == 0) {
        return draft_tokens;
    }
    const size_t copy_max = std::min(n_draft_max, cur_len - (match_pos + n_draft_min));
    if (copy_max < n_draft_min) {
        return draft_tokens;
    }
    for (size_t j = 0; j < copy_max; ++j) {
        draft_tokens.push_back(tokens[match_pos + n_draft_min + j]);
    }
    return draft_tokens;
}

static llama_tokens strix_draft(common_ngram_simple_config config, const llama_tokens & tokens, llama_token sampled) {
    config.strix_period = true;
    return common_ngram_simple_draft(config, tokens, sampled);
}

static uint32_t next_random(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return state >> 16;
}

// Off RADV gfx1151 the lookup returns exactly what the original one did, for every history prefix.
static void test_original_lookup_off_strix() {
    uint32_t state = 12345;
    for (uint16_t n : { 1, 2, 3, 4, 6, 12 }) {
        for (uint16_t m : { 1, 2, 5, 8, 48 }) {
            for (uint32_t alphabet : { 1, 2, 3, 5 }) {
                llama_tokens history;
                for (size_t k = 0; k < 160; ++k) {
                    const llama_token sampled = next_random(state) % alphabet;
                    assert(common_ngram_simple_draft({n, m}, history, sampled) == original_ngram_simple_draft(n, m, history, sampled));
                    history.push_back(sampled);
                }
            }
        }
    }
    // The cases the period branch changes: an overlapping match, a match at position 0, a short history.
    assert(common_ngram_simple_draft({6, 15}, {5, 8, 8, 8, 8, 8, 8}, 8).empty());
    assert(common_ngram_simple_draft({4, 7}, {1, 2, 1, 2, 1}, 2).empty());
    assert(common_ngram_simple_draft({3, 5}, {7, 1, 2, 7, 1}, 2).empty());
    assert(common_ngram_simple_draft({3, 1}, {1, 2, 3, 9, 9, 9, 1, 2}, 3).empty());
    assert(!common_ngram_simple_config{}.strix_period);
}

static void test_series() {
    const llama_tokens digits = {30, 31, 32, 33, 34, 35, 36, 37, 38, 39};
    auto encode = [&](const std::string & s) {
        llama_tokens t;
        for (char c : s) {
            t.push_back(c >= '0' && c <= '9' ? digits[c - '0'] : 100 + c);
        }
        return t;
    };
    auto draft = [&](const std::string & s, uint16_t m = 6, uint16_t n = 8) {
        llama_tokens input = encode(s);
        const llama_token last = input.back();
        input.pop_back();
        return common_ngram_series_draft({n, m}, digits, input, last);
    };
    assert(common_ngram_series_draft({4, 2}, {}, {}, 4).empty());
    assert(draft("1,2,3,4,") == encode("5,6,7,"));
    assert(draft("3,5,7,9,") == encode("11,13,"));
    assert(draft("10,12,14,16,1") == encode("8,20,2"));
    assert(draft("10,12,14,16,2").empty());
    assert(draft("06,07,08,09,") == encode("10,11,"));
    assert(draft("20,18,16,14,") == encode("12,10,"));
    assert(draft("0:20 1:19 2:18 3:17 ", 10) == encode("4:16 5:15 "));
    assert(draft("a00 a01 a02 a03 ", 12) == encode("a04 a05 a06 "));
    assert(draft("a00 a01 a02 a03 a04 a0", 6) == encode("5 a06 "));
    assert(draft("x1 x2 x3 x4 ", 9, 13).empty());
    assert(draft("1,2,3,").empty());
    assert(draft("1,2,4,8,").empty());
    assert(draft("1,1,1,1,").empty());
    assert(draft("4,3,2,1,").empty()); // would cross zero
    assert(draft("999999999996,999999999997,999999999998,999999999999,").empty());
    assert(draft(std::string(1200, '9') + ",1,2,3,4,") == encode("5,6,7,"));
    assert(draft(std::string(1200, '9')).empty());
    assert(draft("1,2,3,4,", 0).empty());
    assert(draft("1,2,3,4,", 65535).size() == 65535);
}

int main() {
    test_series();
    test_original_lookup_off_strix();
    // The last token of the lookup is supplied separately.
    assert(strix_draft({0, 8}, {1, 2, 3}, 1).empty());
    assert(strix_draft({3, 0}, {1, 2, 3, 1, 2}, 3).empty());
    assert(strix_draft({4, 8}, {}, 1).empty());
    assert(strix_draft({4, 8}, {1, 2, 3, 4}, 5).empty());
    assert(strix_draft({4, 8}, {1, 2, 1, 2, 1}, 3).empty());
    assert(strix_draft({1, 8}, {2}, 2).empty());

    // Periods of one, two and exactly n, starting away from and at the history boundary.
    assert(strix_draft({6, 15}, {5, 8, 8, 8, 8, 8, 8}, 8) == llama_tokens(15, 8));
    assert(strix_draft({4, 7}, {1, 2, 1, 2, 1}, 2) == llama_tokens({1, 2, 1, 2, 1, 2, 1}));
    assert(strix_draft({3, 5}, {7, 1, 2, 7, 1}, 2) == llama_tokens({7, 1, 2, 7, 1}));

    // Compare every prefix of a periodic sequence with its known continuation,
    // including the exact minimum history, the sampled boundary, and a partial last period.
    // The second configuration is the server default.
    const common_params_speculative defaults;
    for (const common_ngram_simple_config config : { common_ngram_simple_config{12, 15},
            common_ngram_simple_config{defaults.ngram_simple.size_n, defaults.ngram_simple.size_m} }) {
        for (uint16_t period = 1; period <= config.size_ngram; ++period) {
            llama_tokens history;
            for (size_t k = 0; k < 4 * (size_t) config.size_ngram; ++k) {
                const llama_token sampled = k % period;
                const auto draft = strix_draft(config, history, sampled);
                if (k + 1 < (size_t) config.size_ngram + period) {
                    assert(draft.empty());
                } else {
                    assert(draft.size() == config.size_mgram);
                    for (size_t j = 0; j < draft.size(); ++j) {
                        assert(draft[j] == llama_token((k + 1 + j) % period));
                    }
                }
                history.push_back(sampled);
            }
        }
    }

    // Non-overlapping history never invents a continuation past the copy source.
    assert(strix_draft({3, 7}, {1, 2, 3, 8, 9, 7, 1, 2}, 3) == llama_tokens({8, 9, 7, 1, 2}));
    assert(strix_draft({3, 2}, {0, 1, 2, 3, 8, 9, 7, 1, 2}, 3) == llama_tokens({8, 9}));
    assert(strix_draft({3, 3}, {1, 2, 3, 8, 8, 8, 1, 2, 3, 7, 7, 7, 1, 2}, 3) == llama_tokens(3, 7));

    return 0;
}
