#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

// Return the unique maximum's index. Ties and NaNs need the full sampler chain.
// Most blocks contain no new record, so compare the entire block against
// the current best first. Inspect only the blocks that could change the result.
inline int32_t common_argmax_unique(const float * x, int32_t n) {
    constexpr int32_t block = 64;
    float             mx    = -std::numeric_limits<float>::infinity();
    int32_t           best  = -1;
    bool              tie   = false;
    int32_t           i     = 0;
    while (i < n) {
        const int32_t step = n - i >= block ? block : n - i;
        if (step == block) {
            // An unordered comparison must enter the scalar loop. After
            // a tie it takes a strictly larger value to restore uniqueness.
            int any = 0;
            if (tie) {
                for (int j = 0; j < block; ++j) {
                    any |= !(x[i + j] <= mx);
                }
            } else {
                for (int j = 0; j < block; ++j) {
                    any |= !(x[i + j] < mx);
                }
            }
            if (!any) {
                i += block;
                continue;
            }
        }
        const int32_t end = i + step;
        for (; i < end; ++i) {
            const float v = x[i];
            if (std::isnan(v)) {
                return -1;
            }
            if (v > mx || best < 0) {
                best = i;
                mx   = v;
                tie  = false;
            } else if (v == mx) {
                tie = true;
            }
        }
    }
    return tie ? -1 : best;
}
