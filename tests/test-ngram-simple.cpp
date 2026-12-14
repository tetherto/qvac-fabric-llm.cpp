#include "ngram-map.h"

#undef NDEBUG
#include <cassert>

int main() {
    // The last token of the lookup is supplied separately.
    assert(common_ngram_simple_draft({0, 8}, {1, 2, 3}, 1).empty());
    assert(common_ngram_simple_draft({3, 0}, {1, 2, 3, 1, 2}, 3).empty());
    assert(common_ngram_simple_draft({4, 8}, {}, 1).empty());
    assert(common_ngram_simple_draft({4, 8}, {1, 2, 3, 4}, 5).empty());
    assert(common_ngram_simple_draft({4, 8}, {1, 2, 1, 2, 1}, 3).empty());
    assert(common_ngram_simple_draft({1, 8}, {2}, 2).empty());

    // Periods of one, two and exactly n, starting away from and at the history boundary.
    assert(common_ngram_simple_draft({6, 15}, {5, 8, 8, 8, 8, 8, 8}, 8) == llama_tokens(15, 8));
    assert(common_ngram_simple_draft({4, 7}, {1, 2, 1, 2, 1}, 2) == llama_tokens({1, 2, 1, 2, 1, 2, 1}));
    assert(common_ngram_simple_draft({3, 5}, {7, 1, 2, 7, 1}, 2) == llama_tokens({7, 1, 2, 7, 1}));

    // Compare every prefix of a periodic sequence with its known continuation,
    // including the exact minimum history, the sampled boundary, and a partial last period.
    for (uint16_t period = 1; period <= 12; ++period) {
        llama_tokens history;
        for (size_t k = 0; k < 40; ++k) {
            const llama_token sampled = k % period;
            const auto draft = common_ngram_simple_draft({12, 15}, history, sampled);
            if (k + 1 < 12u + period) {
                assert(draft.empty());
            } else {
                assert(draft.size() == 15);
                for (size_t j = 0; j < draft.size(); ++j) {
                    assert(draft[j] == llama_token((k + 1 + j) % period));
                }
            }
            history.push_back(sampled);
        }
    }

    // Non-overlapping history never invents a continuation past the copy source.
    assert(common_ngram_simple_draft({3, 7}, {1, 2, 3, 8, 9, 7, 1, 2}, 3) == llama_tokens({8, 9, 7, 1, 2}));
    assert(common_ngram_simple_draft({3, 2}, {0, 1, 2, 3, 8, 9, 7, 1, 2}, 3) == llama_tokens({8, 9}));
    assert(common_ngram_simple_draft({3, 3}, {1, 2, 3, 8, 8, 8, 1, 2, 3, 7, 7, 7, 1, 2}, 3) == llama_tokens(3, 7));

    return 0;
}
