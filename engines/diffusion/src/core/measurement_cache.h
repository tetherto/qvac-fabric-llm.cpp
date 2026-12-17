#ifndef __SD_CORE_MEASUREMENT_CACHE_H__
#define __SD_CORE_MEASUREMENT_CACHE_H__

#include <functional>

#include "core/compute_workspace.h"
#include "core/graph_signature.h"

namespace sd {
    class MeasurementCache {
        GraphSignature signature_ = 0;
        ggml_backend_t backend_   = nullptr;
        ComputeWorkspace::Measurement measurement_;
        size_t measured_graphs_ = 0;

        bool holds(GraphSignature signature, ggml_backend_t backend) const;

    public:
        using Measure = std::function<ComputeWorkspace::Measurement()>;

        ComputeWorkspace::Measurement measure(GraphSignature signature, ggml_backend_t backend, const Measure& measure_graph);
        size_t measured_graphs() const { return measured_graphs_; }
    };
}

#endif
