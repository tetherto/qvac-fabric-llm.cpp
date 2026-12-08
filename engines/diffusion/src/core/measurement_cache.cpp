#include "core/measurement_cache.h"

namespace sd {
    bool MeasurementCache::holds(GraphSignature signature, ggml_backend_t backend) const {
        return backend_ == backend && signature_ == signature && !measurement_.buffers.empty();
    }

    ComputeWorkspace::Measurement MeasurementCache::measure(GraphSignature signature, ggml_backend_t backend, const Measure& measure_graph) {
        if (holds(signature, backend)) {
            return measurement_;
        }
        auto measurement = measure_graph();
        ++measured_graphs_;
        if (!measurement.buffers.empty()) {
            signature_   = signature;
            backend_     = backend;
            measurement_ = measurement;
        }
        return measurement;
    }
}
