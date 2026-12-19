#pragma once

// Grouped-channel palettization of a weight, as coremltools'
// palettize_weights(mode="kmeans", granularity="per_grouped_channel") writes
// it: the weight rounded to fp16, its channels along one axis split into
// groups, each group clustered into at most 2^nbits centroids.
//
// A group of KMEANS1D_MIN_VALUES values or more, which coremltools clusters
// with the kmeans1d package it vendors, is clustered by the optimal 1-D
// k-means over its distinct fp16 values weighted by their counts, with
// kmeans1d's floating-point operations (prefix sums and costs with fused
// multiply-adds, Gronlund et al.'s dynamic program with SMAWK, centroids as a
// weighted running mean), so it gets the same indices and LUT bytes.
// coremltools clusters a smaller group with scikit-learn's k-means++, which
// is not reproduced: such a group gets fp16_kmeans(), the clustering whose
// fp16 LUT reconstructs the group with the least squared error, so no LUT of
// as many fp16 entries (coremltools' included) reconstructs it better.

#include "qvac_coreml/slot.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#ifndef QVAC_COREML_NS
#error "QVAC_COREML_NS must be defined"
#endif

namespace QVAC_COREML_NS {
namespace palettize {

struct Geometry {
    std::vector<int64_t> shape;  // numpy order
    int axis = 0;                // the channel axis
    int64_t group = 0;           // channels per group (0: the whole axis)
    int nbits = 6;               // 1, 2, 3, 4, 6 or 8
};

struct Result {
    std::vector<uint8_t> indices;  // one per element, row-major; each < 2^nbits
    std::vector<uint16_t> lut;     // groups x 2^nbits fp16 bit patterns, non-decreasing, zero padded
};

// True stops the run. Asked by every worker (the calling thread and the
// helpers, possibly at once) before each group it takes, and every
// STOP_EVERY_ENDS ends within a group clustered by fp16_kmeans(): it must be
// thread-safe (recipe::Stop's contract).
using Stop = std::function<bool()>;

// How often a worker asks `stop` within an fp16_kmeans() group: every this
// many ends of its scan. On an M2 at 64 clusters that is on average every 3
// to 27 ms of scan for groups of 4096 to 9984 values.
constexpr size_t STOP_EVERY_ENDS = 1024;

// Palettizes `half` (the weight's fp16 bit patterns, row-major, every value
// finite) on the calling thread and up to `threads` - 1 helper threads at
// its QoS class (Apple); the result does not depend on the thread count, and
// a helper that cannot be started leaves its groups to the others (the run
// completes with fewer workers and the same bytes). Errors (`out` is then
// incomplete): a geometry the recipe checker would have rejected
// (deterministic); `stop` returned true (transient, failed::INTERRUPTED); an
// exception in any worker, `stop` included (transient; out of memory is
// failed::OUT_OF_MEMORY), after which no worker takes another group, a
// worker inside a group leaves it within STOP_EVERY_ENDS ends of its scan,
// and every started thread is joined before the first is reported.
Error run(const uint16_t * half, const Geometry & g, unsigned threads, Result & out, const Stop & stop = nullptr);

// Test seam: called with a helper's number (1 .. threads - 1) on the calling
// thread before that helper is started (`started` false), and first thing on
// the helper (`started` true). It may throw. Null outside tests.
using ThreadHook = void (*)(unsigned helper, bool started);
void set_thread_hook_for_tests(ThreadHook hook);

// Weighted optimal 1-D k-means over `n` ascending distinct values with
// positive weights, k <= n clusters: each value's cluster (ascending) and the
// clusters' centroids. Exposed for tests.
void kmeans1d(const double * values, const double * weights, size_t n, size_t k, uint32_t * clusters,
              double * centroids);

// The size from which coremltools clusters a group with kmeans1d.
constexpr size_t KMEANS1D_MIN_VALUES = 10000;

// Groups of this many values up to KMEANS1D_MIN_VALUES - 1 take fp16_kmeans()
// seconds each at 64 clusters: recipe::parse() warns about them.
constexpr size_t SLOW_FP16_KMEANS_VALUES = 4097;

// Weighted 1-D k-means over `n` ascending distinct fp16 values (as doubles)
// with positive weights, k <= n clusters, scored with the centroids rounded
// to fp16: each value's cluster (ascending) and the clusters' fp16 centroids
// (`lut`, k entries, non-decreasing), minimising sum w (lut[cluster] - x)^2.
// That is the least error of any k fp16 values and any assignment: for a
// fixed LUT the nearest entry is best, which splits the sorted values into
// contiguous clusters, and for a fixed cluster the best entry is the fp16
// value nearest its mean. Every start of every cluster is scored, so it costs
// up to O(k n^2): milliseconds for a few hundred values, seconds from a few
// thousand (coreml/README.md). `interrupted`, when given, is asked at every
// end of the scan (at most k x n times); true abandons the clustering and
// returns false, the outputs then incomplete. Exposed for tests.
bool fp16_kmeans(const double * values, const double * weights, size_t n, size_t k, uint32_t * clusters, uint16_t * lut,
                 const std::function<bool()> & interrupted = nullptr);

// Bytes one worker holds at most, for groups of up to `distinct` distinct
// values and k clusters (generation_peak_bytes accounting).
uint64_t worker_bytes(uint64_t distinct, uint64_t k);

// The most threads the generator palettizes with (half the host's, 1 to 4);
// generation_peak_bytes charges this many workers on every host.
constexpr unsigned MAX_THREADS = 4;

}  // namespace palettize
}  // namespace QVAC_COREML_NS
