#pragma once

// Grouped-channel palettization of a weight, as coremltools'
// palettize_weights(mode="kmeans", granularity="per_grouped_channel") writes
// it: the weight rounded to fp16, its channels along one axis split into
// groups, each group clustered into at most 2^nbits centroids.
//
// Each group is clustered by the optimal 1-D k-means over its distinct fp16
// values weighted by their counts, with the floating-point operations of the
// kmeans1d package that coremltools vendors (prefix sums and costs with fused
// multiply-adds, Gronlund et al.'s dynamic program with SMAWK, centroids as a
// weighted running mean), so a group that coremltools clusters with kmeans1d
// (fp16, 10000 or more values) gets the same indices and LUT bytes.
// coremltools clusters a smaller group with scikit-learn's k-means++, which
// is not reproduced: such a group gets the optimal clustering.

#include <cstdint>
#include <string>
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
    std::vector<uint16_t> lut;     // groups x 2^nbits fp16 bit patterns, ascending, zero padded
};

// Palettizes `half` (the weight's fp16 bit patterns, row-major, every value
// finite) with up to `threads` worker threads; the result does not depend on
// the thread count. Returns false with `err` set on a geometry the
// recipe checker would have rejected.
bool run(const uint16_t * half, const Geometry & g, unsigned threads, Result & out, std::string * err = nullptr);

// Weighted optimal 1-D k-means over `n` ascending distinct values with
// positive weights, k <= n clusters: each value's cluster (ascending) and the
// clusters' centroids. Exposed for tests.
void kmeans1d(const double * values, const double * weights, size_t n, size_t k, uint32_t * clusters,
              double * centroids);

// Bytes of the work buffers one worker holds for a group of `distinct`
// values and k clusters (generation_peak_bytes accounting).
uint64_t worker_bytes(uint64_t distinct, uint64_t k);

}  // namespace palettize
}  // namespace QVAC_COREML_NS
