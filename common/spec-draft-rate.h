#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

// Greedy DFlash2 width policy. Costs are fixed; only acceptance and the long-run rate learn.
struct common_spec_draft_rate {
    explicit common_spec_draft_rate(bool flat) {
        constexpr std::array<double, n_bins> prior = {
            0.05, 0.08, 0.08, 0.21, 0.26, 0.35, 0.46, 0.55, 0.66, 0.80, 0.84, 0.92, 0.97, 0.994,
        };
        for (std::size_t b = 0; b < n_bins; ++b) {
            seen[b] = 16.0;
            hits[b] = seen[b] * (flat ? 0.5 : prior[b]);
        }
    }

    // Full legal greedy proposal for choose(); truncate to the verified prefix before observe().
    std::vector<float> probs;

    std::size_t choose(const std::vector<int32_t> & widths) const {
        double survival = 1.0;
        double gain = 0.0;
        double best_gain = -std::numeric_limits<double>::infinity();
        std::size_t best = 0;
        std::size_t j = 0;
        double prev_ms = verify_ms(1);
        const std::size_t candidates = widths.empty() ? probs.size() : widths.size();
        for (std::size_t i = 0; i < candidates; ++i) {
            const std::size_t w = widths.empty() ? i + 1 : static_cast<std::size_t>(widths[i]);
            if (w > probs.size()) {
                break;
            }
            // Intermediate rows contribute survival and cost even when their width cannot win.
            for (; j < w; ++j) {
                const std::size_t b = bin(probs[j]);
                survival *= hits[b] / seen[b];
                const double ms = verify_ms(j + 2);
                gain += survival - rate * (ms - prev_ms);
                prev_ms = ms;
            }
            if (gain > best_gain) {
                best_gain = gain;
                best = w;
            }
        }
        return best;
    }

    // A packed verification step pays one fixed cost and a marginal cost
    // per row. The probability of keeping token j is the probability that
    // the entire prefix through j matches. These probabilities decrease
    // within a proposal, so a stable sort gives legal prefixes at every
    // budget, including ties. Keep an anchor and at least one draft per slot.
    static std::vector<std::size_t> choose_packed(const std::vector<common_spec_draft_rate *> & policies) {
        struct candidate {
            double probability;
            std::size_t seq;
        };
        const std::size_t n = policies.size();
        std::vector<candidate> candidates;
        std::vector<std::size_t> widths(n, 0);
        std::size_t base = n;
        double mass = double(n);
        for (std::size_t seq = 0; seq < n; ++seq) {
            const auto & policy = *policies[seq];
            double survival = 1.0;
            for (float p : policy.probs) {
                const std::size_t b = bin(p);
                survival *= policy.hits[b] / policy.seen[b];
                if (widths[seq] == 0) {
                    ++widths[seq];
                    ++base;
                    mass += survival;
                } else {
                    candidates.push_back({survival, seq});
                }
            }
        }
        std::stable_sort(candidates.begin(), candidates.end(), [](const candidate & a, const candidate & b) {
            return a.probability > b.probability;
        });

        const auto step = [n](double rows) { return packed_step_ms(n, rows); };
        double best_rate = mass / step(base);
        std::size_t best = 0;
        for (std::size_t k = 1; k <= candidates.size(); ++k) {
            mass += candidates[k - 1].probability;
            // Prefer a small set of reusable graph sizes. Always consider the full batch.
            if ((base + k) % 2 && k != candidates.size()) {
                continue;
            }
            const double rate = mass / step(base + k);
            if (rate > best_rate) {
                best = k;
                best_rate = rate;
            }
        }
        for (std::size_t k = 0; k < best; ++k) {
            ++widths[candidates[k].seq];
        }
        return widths;
    }

    void observe(std::size_t kept) {
        assert(kept <= probs.size());
        // Only the accepted prefix and the first mismatch have known labels.
        for (std::size_t j = 0; j < probs.size() && j <= kept; ++j) {
            const std::size_t b = bin(probs[j]);
            seen[b] += 1.0;
            hits[b] += j < kept ? 1.0 : 0.0;
            if (seen[b] > 1024.0) {
                seen[b] *= 0.5;
                hits[b] *= 0.5;
            }
        }
        rate += 0.05 * ((1.0 + kept) / step_ms(probs.size()) - rate);
        probs.clear();
    }

private:
    static constexpr std::size_t n_bins = 14;

    static std::size_t bin(float p) {
        if (!(p > 0.0f)) { // includes NaN
            return 0;
        }
        constexpr std::array<float, n_bins - 1> edges = {
            0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.99f, 0.998f,
        };
        return std::upper_bound(edges.begin(), edges.end(), p) - edges.begin();
    }

public:
    // Approximate DFlash2 step time (ms) of a packed verification on Strix Halo, fitted by hand: not measured on
    // other devices. The marginal cost per row drops once the verifier switches to matrix kernels above 32 rows.
    static constexpr double packed_fixed_ms      = 17.7;
    static constexpr double packed_per_seq_ms    = 1.6;
    static constexpr double packed_per_row_ms    = 2.0;
    static constexpr double packed_knee_rows     = 6.0;
    static constexpr double packed_knee_ms       = 0.5;
    static constexpr double packed_matrix_rows   = 32.0;
    static constexpr double packed_matrix_save_ms = 1.6;

    // Joint packed pricing needs the fixed Strix Halo costs, a packed batch and unrestricted widths;
    // every other draft chooses its own width from the learned rate.
    static bool prices_jointly(bool radv_gfx1151, std::size_t n_seqs, const std::vector<int32_t> & widths) {
        return radv_gfx1151 && n_seqs > 1 && widths.empty();
    }

    // True once per owner: the first draft that priced its packed widths in more than one decode call.
    static bool note_split_draft(bool & warned, int chunks) {
        if (chunks <= 1 || warned) {
            return false;
        }
        warned = true;
        return true;
    }

    static double packed_step_ms(std::size_t n_seqs, double rows) {
        return packed_fixed_ms + packed_per_seq_ms * double(n_seqs) + packed_per_row_ms * rows +
               packed_knee_ms * std::max(0.0, rows - packed_knee_rows) -
               packed_matrix_save_ms * std::max(0.0, rows - packed_matrix_rows);
    }

private:
    // Linear between the measured (rows, ms) points (3, 21.5), (5, 25.6), (7, 29.4); extrapolate at the ends.
    static double verify_ms(double rows) {
        return rows <= 5 ? 21.5 + (rows - 3) * ((25.6 - 21.5) / 2) : 25.6 + (rows - 5) * ((29.4 - 25.6) / 2);
    }

    static double step_ms(std::size_t width) {
        return 1.3 + 2.7 + verify_ms(width + 1); // idle + fixed draft + verify (including the anchor)
    }

    std::array<double, n_bins> seen, hits;
    double rate = 2.0 / step_ms(1);
};
