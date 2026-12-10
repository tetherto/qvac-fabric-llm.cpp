// Grouped-channel palettization (palettize.h).
//
// Compiled with -ffp-contract=off like the rest of the generator: the fused
// multiply-adds below are explicit std::fma calls, the operations of
// coremltools' compiled kmeans1d, so the result is the same on every host.

#include "palettize.h"

#include "failed.h"
#include "qvac_coreml/recipe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <new>
#include <numeric>
#include <thread>

#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#endif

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

std::atomic<ThreadHook> g_thread_hook{nullptr};

// The finite fp16 codes, -0 merged into +0 (numpy's unique treats them as
// one value): 0x8001 to 0xfbff, then 0x0000 to 0x7bff.
constexpr size_t FINITE_CODES = 0x7bffu + 0x7c00u;

// Calls `fn` with every finite fp16 code in ascending value order, -0 merged
// into +0. No table: nothing to allocate, and nothing that a generation still
// running at exit could read after static destructors have run.
template <class F>
void for_each_ascending_code(F && fn) {
    for (uint32_t c = 0xfbffu; c > 0x8000u; --c) fn(static_cast<uint16_t>(c));
    for (uint32_t c = 0; c <= 0x7bffu; ++c) fn(static_cast<uint16_t>(c));
}

// One cluster of the ascending values, accumulated from its largest value
// x[j] down: the sums of w, w d and w d^2 with d = x - x[j], so a cluster of
// large values does not lose its error to the magnitude of the values below
// it (a prefix sum would).
struct Span {
    double last, W = 0.0, S1 = 0.0, S2 = 0.0;
    explicit Span(double x_last) : last(x_last) {}
    void add(double x, double w) {
        const double d = x - last;
        W = W + w;
        S1 = S1 + w * d;
        S2 = S2 + (w * d) * d;
    }
    // sum w (x - mean)^2, the least error of any centroid.
    double spread() const { return std::max(0.0, S2 - S1 * (S1 / W)); }
    // The fp16 value nearest the mean: the best fp16 centroid, as the error
    // of a centroid c is spread() + W (c - mean)^2.
    uint16_t centroid() const { return f64_to_f16(last + S1 / W); }
    // sum w (x - c)^2 for the fp16 centroid c.
    double error(uint16_t c) const {
        const double r = static_cast<double>(recipe::f16_to_f32(c)) - last;
        const double off = r - S1 / W;
        return spread() + W * off * off;
    }
};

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

namespace {

// fp16_kmeans(), asking `ask(ctx)` before every `every`-th end of the scan
// (every end for 1): false as soon as it says yes, the outputs then
// incomplete. The ends run in blocks with no exit inside and `ask` is called
// through a pointer, so the scan's loops compile as they would without it
// (a check inlined at every end made a large group up to 9% slower).
bool fp16_kmeans_scan(const double * x, const double * wt, size_t n, size_t k, uint32_t * clusters, uint16_t * lut,
                      size_t every, bool (*ask)(const void *), const void * ctx) {
    k = std::min(k, n);
    if (n == 0 || k == 0) return true;
    if (k == n) {
        // Every value its own centroid (each x is an fp16 value): no error.
        for (size_t i = 0; i < n; ++i) {
            clusters[i] = static_cast<uint32_t>(i);
            lut[i] = f64_to_f16(x[i]);
        }
        return true;
    }
    // prev[j] / cur[j]: the least error of x[0..j] in kk / kk + 1 clusters;
    // T[kk n + j]: the first value of the last cluster of cur[j]'s split.
    // The cluster errors are not a Monge array once the centroids are
    // rounded, so every start is tried (SMAWK would assume it), from the
    // shortest last cluster up: the first start whose cluster alone spreads
    // more than the best total ends the scan, as every earlier start only
    // adds values to that cluster. That start depends only on the total the
    // scan settles on, so no upper bound to begin with shortens it: the
    // scan costs up to O(k n^2) Span updates (coreml/README.md has timings).
    std::vector<double> prev(n), cur(n);
    std::vector<uint32_t> T(k * n, 0);
    size_t left = every - 1;  // ends before the next question
    // Runs `end(j)` for j in [from, to), asking between blocks; false if
    // `ask` said yes.
    auto ends = [&](size_t from, size_t to, auto && end) {
        for (size_t j = from; j < to;) {
            if (left == 0) {
                if (ask(ctx)) return false;
                left = every;
            }
            const size_t block_end = j + std::min(left, to - j);
            left -= block_end - j;
            for (; j < block_end; ++j) end(j);
        }
        return true;
    };
    const bool first = ends(0, n, [&](size_t j) {
        Span s(x[j]);
        for (size_t i = j + 1; i-- > 0;) s.add(x[i], wt[i]);
        prev[j] = s.error(s.centroid());
    });
    if (!first) return false;
    for (size_t kk = 1; kk < k; ++kk) {
        for (size_t j = 0; j < kk; ++j) cur[j] = INFINITY;  // fewer values than clusters
        const bool row = ends(kk, n, [&](size_t j) {
            Span s(x[j]);
            double best = INFINITY;
            size_t arg = j;
            for (size_t i = j + 1; i-- > kk;) {
                s.add(x[i], wt[i]);
                if (s.spread() >= best) break;
                const double e = prev[i - 1] + s.error(s.centroid());
                if (e < best) {
                    best = e;
                    arg = i;
                }
            }
            cur[j] = best;
            T[kk * n + j] = static_cast<uint32_t>(arg);
        });
        if (!row) return false;
        prev.swap(cur);
    }
    // Backtrack from the last cluster; each centroid is recomputed by the
    // same sums the scan scored it with.
    size_t end = n;
    for (size_t kk = k; kk-- > 0;) {
        const size_t j = end - 1;
        const size_t t = kk == 0 ? 0 : T[kk * n + j];
        Span s(x[j]);
        for (size_t i = j + 1; i-- > t;) s.add(x[i], wt[i]);
        lut[kk] = s.centroid();
        for (size_t i = t; i <= j; ++i) clusters[i] = static_cast<uint32_t>(kk);
        end = t;
    }
    return true;
}

}  // namespace

bool fp16_kmeans(const double * values, const double * weights, size_t n, size_t k, uint32_t * clusters, uint16_t * lut,
                 const std::function<bool()> & interrupted) {
    using Ask = bool (*)(const void *);
    const Ask never = [](const void *) { return false; };
    const Ask call = [](const void * f) { return (*static_cast<const std::function<bool()> *>(f))(); };
    const size_t no_question = std::numeric_limits<size_t>::max();
    if (!interrupted) return fp16_kmeans_scan(values, weights, n, k, clusters, lut, no_question, never, nullptr);
    return fp16_kmeans_scan(values, weights, n, k, clusters, lut, 1, call, &interrupted);
}

uint64_t worker_bytes(uint64_t distinct, uint64_t k) {
    // For the worker's life: counts + slot (65536 x 4 B each), and values,
    // weights (doubles), seen (fp16 codes) and clusters (uint32) reserved for
    // `distinct`, the centroids (k doubles). For one group, the larger of the
    // two clusterings, kmeans1d: 3 prefix sums (distinct + 1 doubles), 2 DP
    // rows (doubles), T (k x distinct uint32), rows / cols / argmins (size_t),
    // and at each level of SMAWK's recursion the kept columns (size_t) and
    // their values (doubles) for its rows plus the odd rows (size_t, half as
    // many), whose rows halve from `distinct`: under twice that in all.
    const uint64_t z = sizeof(size_t), d = sizeof(double);
    return 2 * 65536 * 4 + distinct * (2 * d + 2 + 4) + k * d + 3 * (distinct + 1) * d + 2 * distinct * d +
           k * distinct * 4 + 3 * distinct * z + 2 * distinct * (z + d) + distinct * z;
}

void set_thread_hook_for_tests(ThreadHook hook) { g_thread_hook.store(hook); }

Error run(const uint16_t * half, const Geometry & g, unsigned threads, Result & out, const Stop & stop) {
    auto fail = [](const std::string & m) { return Error::deterministic(m); };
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
    const size_t group_values = outer * size * inner;
    try {
        out.indices.assign(total, 0);
        out.lut.assign(groups * palette, 0);
    } catch (const std::bad_alloc &) {
        return Error::transient("palettize: out of memory", failed::ERROR_DOMAIN, failed::OUT_OF_MEMORY);
    }

    std::atomic<size_t> next{0};
    // Set when `stop` said yes or a worker failed: no worker takes another group.
    std::atomic<bool> halt{false};
    std::atomic<bool> stopped{false};  // `stop` said yes
    std::atomic<bool> any_failure{false};
    std::exception_ptr failure;  // the first worker's exception, read after the joins
    // Every worker asks `stop` before each group it takes (none after the
    // last), so none works on another group once it says yes, whichever
    // worker is busy.
    auto ask_stop = [&] {
        if (!stop || !stop()) return false;
        stopped.store(true);
        halt.store(true);
        return true;
    };
    // A group holds at most this many distinct values: every buffer is
    // reserved for it up front, as worker_bytes() charges.
    const size_t distinct = std::min<size_t>(group_values, 65536);
    auto worker = [&] {
        std::vector<uint32_t> counts(65536, 0), slot(65536, 0);
        std::vector<double> values, weights, centroids;
        std::vector<uint32_t> clusters;
        std::vector<uint16_t> seen;
        values.reserve(distinct);
        weights.reserve(distinct);
        clusters.reserve(distinct);
        seen.reserve(distinct);
        centroids.reserve(palette);
        for (;;) {
            if (halt.load()) return;
            const size_t grp = next.fetch_add(1);
            if (grp >= groups || ask_stop()) return;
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
            if (seen.size() * 16 < FINITE_CODES) {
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
                for_each_ascending_code([&](uint16_t h) {
                    if (counts[h] == 0) return;
                    slot[h] = static_cast<uint32_t>(values.size());
                    values.push_back(recipe::f16_to_f32(h));
                    weights.push_back(static_cast<double>(counts[h]));
                });
            }
            const size_t n = values.size();
            const size_t k = std::min(n, palette);
            clusters.assign(n, 0);
            if (group_values >= KMEANS1D_MIN_VALUES) {
                centroids.assign(k, 0.0);
                kmeans1d(values.data(), weights.data(), n, k, clusters.data(), centroids.data());
                for (size_t c = 0; c < k; ++c) out.lut[grp * palette + c] = f64_to_f16(centroids[c]);
            } else {
                // A group of thousands of values takes seconds (O(k n^2)):
                // every STOP_EVERY_ENDS ends of the scan look for a halt and
                // ask `stop`, so a stop or a failure never waits for the
                // group to finish.
                auto between = [&] { return halt.load() || ask_stop(); };
                using Between = decltype(between);
                const auto ask = [](const void * f) { return (*static_cast<const Between *>(f))(); };
                const bool done = fp16_kmeans_scan(values.data(), weights.data(), n, k, clusters.data(),
                                                   out.lut.data() + grp * palette, STOP_EVERY_ENDS, ask, &between);
                if (!done) return;
            }
            each([&](size_t e) {
                uint16_t h = half[e];
                if (h == 0x8000u) h = 0;
                out.indices[e] = static_cast<uint8_t>(clusters[slot[h]]);
            });
            for (uint16_t h : seen) counts[h] = 0;
        }
    };
#if defined(__APPLE__)
    // The helpers run at the caller's QoS class (the scheduler's prepare
    // worker is utility), not at the default a new thread gets.
    const qos_class_t qos = qos_class_self();
#endif
    // An exception ends its worker and halts the others; the first is kept.
    auto guarded = [&](bool caller, unsigned helper) noexcept {
        try {
            if (!caller) {
#if defined(__APPLE__)
                if (qos != QOS_CLASS_UNSPECIFIED) pthread_set_qos_class_self_np(qos, 0);
#endif
                if (ThreadHook hook = g_thread_hook.load()) hook(helper, true);
            }
            worker();
        } catch (...) {
            halt.store(true);
            if (!any_failure.exchange(true)) failure = std::current_exception();
        }
    };
    const unsigned n_threads = static_cast<unsigned>(std::max<size_t>(1, std::min<size_t>(threads, groups)));
    std::vector<std::thread> helpers;
    try {
        helpers.reserve(n_threads - 1);
        for (unsigned t = 1; t < n_threads; ++t) {
            if (ThreadHook hook = g_thread_hook.load()) hook(t, false);
            helpers.emplace_back(guarded, false, t);
        }
    } catch (...) {
        // No more helpers (no thread, or no memory for one): the started
        // ones and the calling thread take every group.
    }
    guarded(true, 0);
    for (std::thread & th : helpers) th.join();
    if (failure) return failed::exception_error(failure, "palettize");
    if (stopped.load()) return Error::transient("palettize: stopped", failed::ERROR_DOMAIN, failed::INTERRUPTED);
    return {};
}

}  // namespace palettize
}  // namespace QVAC_COREML_NS
