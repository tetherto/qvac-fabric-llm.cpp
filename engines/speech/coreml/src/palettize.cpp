// Grouped-channel palettization (palettize.h).
//
// Compiled with -ffp-contract=off like the rest of the generator: the fused
// multiply-adds below are explicit std::fma calls, the operations of
// coremltools' compiled kmeans1d, so the result is the same on every host.

#include "palettize.h"

#include "qvac_coreml/recipe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>

namespace QVAC_COREML_NS {
namespace palettize {

namespace {

// IEEE binary16 of a double, round to nearest even (numpy's
// float64.astype(float16)): directly from the double, without an
// intermediate float rounding.
uint16_t f64_to_f16(double x) {
    uint64_t b;
    std::memcpy(&b, &x, 8);
    const uint16_t sign = static_cast<uint16_t>((b >> 48) & 0x8000u);
    const int64_t exp = static_cast<int64_t>((b >> 52) & 0x7ffu);
    uint64_t man = b & ((uint64_t{1} << 52) - 1);
    if (exp == 0x7ff) return static_cast<uint16_t>(sign | (man ? 0x7e00u : 0x7c00u));
    const int64_t e = exp - 1023;  // unbiased
    if (e > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp == 0) return sign;  // double subnormals are far below half's range
    man |= uint64_t{1} << 52;   // implicit bit: value = man x 2^(e - 52)
    // Half: normal for e >= -14 (10 fraction bits), subnormal down to 2^-24.
    int shift;  // bits of `man` dropped
    uint16_t hexp;
    if (e >= -14) {
        shift = 52 - 10;
        hexp = static_cast<uint16_t>(e + 15);
    } else {
        shift = static_cast<int>(52 - 10 + (-14 - e));
        hexp = 0;
        if (shift > 63) return sign;
    }
    uint64_t q = man >> shift;
    const uint64_t rem = man & ((uint64_t{1} << shift) - 1);
    const uint64_t half = uint64_t{1} << (shift - 1);
    if (rem > half || (rem == half && (q & 1))) ++q;
    uint32_t out;
    if (hexp == 0) {
        out = static_cast<uint32_t>(q);  // q may round up to 0x400: the smallest normal
    } else {
        // q in [0x400, 0x800]; 0x800 carries into the exponent.
        out = (static_cast<uint32_t>(hexp) << 10) + static_cast<uint32_t>(q - 0x400);
        if (q == 0x800) out = (static_cast<uint32_t>(hexp) + 1) << 10;
        if (out >= 0x7c00u) out = 0x7c00u;
    }
    return static_cast<uint16_t>(sign | out);
}

// Every finite fp16 code in ascending value order, -0 merged into +0
// (numpy's unique treats them as one value).
const std::vector<uint16_t> & ascending_codes() {
    static const std::vector<uint16_t> codes = [] {
        std::vector<uint16_t> v;
        for (uint32_t c = 0xfbffu; c > 0x8000u; --c) v.push_back(static_cast<uint16_t>(c));
        for (uint32_t c = 0; c <= 0x7bffu; ++c) v.push_back(static_cast<uint16_t>(c));
        return v;
    }();
    return codes;
}

// Prefix sums and the cost of one cluster [i, j] of the sorted values.
struct Cost {
    std::vector<double> w, s1, s2;
    Cost(const double * x, const double * wt, size_t n) : w(n + 1, 0.0), s1(n + 1, 0.0), s2(n + 1, 0.0) {
        for (size_t i = 0; i < n; ++i) {
            w[i + 1] = wt[i] + w[i];
            s1[i + 1] = std::fma(wt[i], x[i], s1[i]);
            s2[i + 1] = std::fma(x[i] * wt[i], x[i], s2[i]);
        }
    }
    double calc(size_t i, size_t j) const {
        if (j < i) return 0.0;
        const double W = w[j + 1] - w[i];
        const double S1 = s1[j + 1] - s1[i];
        const double mu = S1 / W;
        const double S2 = s2[j + 1] - s2[i];
        const double r = std::fma(W, mu * mu, S2);
        return std::fma(mu * -2.0, S1, r);
    }
};

// SMAWK row minima of the implicit totally monotone matrix `lookup`, with
// kmeans1d's tie rules (reduce keeps the earlier column on a tie, interpolate
// the first minimum).
template <class F>
void smawk(const std::vector<size_t> & rows, const std::vector<size_t> & cols, const F & lookup,
           std::vector<size_t> & result) {
    if (rows.empty()) return;
    // A kept column at stack position p is compared on row rows[p] for as
    // long as it stays on top, so that value is computed once, at its push.
    std::vector<size_t> kept;
    std::vector<double> kept_value;
    kept.reserve(rows.size());
    kept_value.reserve(rows.size());
    for (size_t col : cols) {
        while (!kept.empty()) {
            const size_t row = rows[kept.size() - 1];
            if (lookup(row, col) >= kept_value.back()) break;
            kept.pop_back();
            kept_value.pop_back();
        }
        if (kept.size() < rows.size()) {
            kept_value.push_back(lookup(rows[kept.size()], col));
            kept.push_back(col);
        }
    }
    std::vector<size_t> odd;
    odd.reserve(rows.size() / 2);
    for (size_t i = 1; i < rows.size(); i += 2) odd.push_back(rows[i]);
    smawk(odd, kept, lookup, result);
    size_t start = 0;
    for (size_t r = 0; r < rows.size(); r += 2) {
        const size_t row = rows[r];
        size_t stop = kept.size() - 1;
        if (r + 1 < rows.size()) {
            stop = static_cast<size_t>(std::lower_bound(kept.begin(), kept.end(), result[rows[r + 1]]) - kept.begin());
        }
        size_t argmin = kept[start];
        double best = lookup(row, argmin);
        for (size_t c = start + 1; c <= stop; ++c) {
            const double v = lookup(row, kept[c]);
            if (v < best) {
                argmin = kept[c];
                best = v;
            }
        }
        result[row] = argmin;
        start = stop;
    }
}

}  // namespace

void kmeans1d(const double * x, const double * wt, size_t n, size_t k, uint32_t * clusters, double * centroids) {
    k = std::min(k, n);
    if (n == 0 || k == 0) return;
    const Cost cost(x, wt, n);
    std::vector<double> prev(n), cur(n);
    std::vector<uint32_t> T(k * n, 0);
    for (size_t i = 0; i < n; ++i) prev[i] = cost.calc(0, i);
    std::vector<size_t> rows(n), cols(n), argmins(n);
    std::iota(rows.begin(), rows.end(), size_t{0});
    std::iota(cols.begin(), cols.end(), size_t{0});
    for (size_t kk = 1; kk < k; ++kk) {
        auto C = [&](size_t i, size_t j) -> double {
            const size_t col = i < j - 1 ? i : j - 1;  // j = 0 wraps: col = i
            return prev[col] + cost.calc(j, i);
        };
        smawk(rows, cols, C, argmins);
        for (size_t i = 0; i < n; ++i) {
            cur[i] = C(i, argmins[i]);
            T[kk * n + i] = static_cast<uint32_t>(argmins[i]);
        }
        prev.swap(cur);
    }
    // Backtrack the clusters from the last; each centroid is the weighted
    // running mean of its values.
    size_t t = n, kk = k - 1, last = n - 1;
    for (;;) {
        const size_t end = t;
        t = T[kk * n + last];
        double c = 0.0;
        for (size_t i = t; i < end; ++i) {
            clusters[i] = static_cast<uint32_t>(kk);
            const double wi = cost.w[i + 1] - cost.w[i];
            const double wsum = cost.w[i + 1] - cost.w[t];
            c = c + ((x[i] - c) * wi) / wsum;
        }
        centroids[kk] = c;
        if (t == 0 || kk == 0) break;
        --kk;
        last = t - 1;
    }
}

uint64_t worker_bytes(uint64_t distinct, uint64_t k) {
    // counts + slots (65536 x 4 B each), values + weights + 3 prefix sums +
    // 2 DP rows (doubles), T (k x n uint32), rows/cols/argmins (size_t) and
    // the clusters.
    return 2 * 65536 * 4 + distinct * (2 + 3 + 2) * 8 + k * distinct * 4 + distinct * 3 * sizeof(size_t) +
           distinct * 4;
}

bool run(const uint16_t * half, const Geometry & g, unsigned threads, Result & out, std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = m;
        return false;
    };
    const size_t rank = g.shape.size();
    if (rank == 0 || g.axis < 0 || static_cast<size_t>(g.axis) >= rank) return fail("palettize: axis out of range");
    if (!(g.nbits == 1 || g.nbits == 2 || g.nbits == 3 || g.nbits == 4 || g.nbits == 6 || g.nbits == 8)) {
        return fail("palettize: nbits must be 1, 2, 3, 4, 6 or 8");
    }
    size_t outer = 1, inner = 1;
    for (int d = 0; d < g.axis; ++d) outer *= static_cast<size_t>(g.shape[d]);
    for (size_t d = static_cast<size_t>(g.axis) + 1; d < rank; ++d) inner *= static_cast<size_t>(g.shape[d]);
    const size_t channels = static_cast<size_t>(g.shape[static_cast<size_t>(g.axis)]);
    const size_t size = g.group == 0 ? channels : static_cast<size_t>(g.group);
    if (size == 0 || channels % size != 0) return fail("palettize: the group does not divide the channels");
    const size_t groups = channels / size;
    const size_t palette = size_t{1} << g.nbits;
    const size_t total = outer * channels * inner;
    out.indices.assign(total, 0);
    out.lut.assign(groups * palette, 0);

    std::atomic<size_t> next{0};
    auto worker = [&] {
        std::vector<uint32_t> counts(65536, 0), slot(65536, 0);
        std::vector<double> values, weights, centroids;
        std::vector<uint32_t> clusters;
        std::vector<uint16_t> seen;
        const std::vector<uint16_t> & order = ascending_codes();
        for (size_t grp = next.fetch_add(1); grp < groups; grp = next.fetch_add(1)) {
            auto each = [&](auto fn) {
                for (size_t o = 0; o < outer; ++o) {
                    for (size_t c = grp * size; c < (grp + 1) * size; ++c) {
                        const size_t base = (o * channels + c) * inner;
                        for (size_t i = 0; i < inner; ++i) fn(base + i);
                    }
                }
            };
            seen.clear();
            each([&](size_t e) {
                uint16_t h = half[e];
                if (h == 0x8000u) h = 0;
                if (counts[h]++ == 0) seen.push_back(h);
            });
            values.clear();
            weights.clear();
            if (seen.size() * 16 < order.size()) {
                // Few distinct values: sort them instead of walking every code.
                std::sort(seen.begin(), seen.end(), [](uint16_t a, uint16_t b) {
                    return recipe::f16_to_f32(a) < recipe::f16_to_f32(b);
                });
                for (uint16_t h : seen) {
                    slot[h] = static_cast<uint32_t>(values.size());
                    values.push_back(recipe::f16_to_f32(h));
                    weights.push_back(static_cast<double>(counts[h]));
                }
            } else {
                for (uint16_t h : order) {
                    if (counts[h] == 0) continue;
                    slot[h] = static_cast<uint32_t>(values.size());
                    values.push_back(recipe::f16_to_f32(h));
                    weights.push_back(static_cast<double>(counts[h]));
                }
            }
            const size_t n = values.size();
            const size_t k = std::min(n, palette);
            clusters.assign(n, 0);
            centroids.assign(k, 0.0);
            kmeans1d(values.data(), weights.data(), n, k, clusters.data(), centroids.data());
            for (size_t c = 0; c < k; ++c) out.lut[grp * palette + c] = f64_to_f16(centroids[c]);
            each([&](size_t e) {
                uint16_t h = half[e];
                if (h == 0x8000u) h = 0;
                out.indices[e] = static_cast<uint8_t>(clusters[slot[h]]);
            });
            for (uint16_t h : seen) counts[h] = 0;
        }
    };
    const unsigned n_threads = static_cast<unsigned>(std::max<size_t>(1, std::min<size_t>(threads, groups)));
    if (n_threads <= 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (unsigned t = 0; t < n_threads; ++t) pool.emplace_back(worker);
        for (std::thread & th : pool) th.join();
    }
    return true;
}

}  // namespace palettize
}  // namespace QVAC_COREML_NS
