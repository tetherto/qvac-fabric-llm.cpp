// checks that the Vulkan graph_optimize keeps a SIGMOID next to the MUL that reads it: the lookahead may not move an
// early-ready gate ahead of the nodes its MUL waits for (SIGMOID_MUL, and the gated norm SIGMOID_RMS_NORM_MUL_MUL)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstdlib>

namespace {

constexpr int     SKIP_STATUS = 77; // no Vulkan0 or graph_optimize turned off: CTest skips
constexpr const char * GRAPH_OPTIMIZE_OFF_ENV = "GGML_VK_DISABLE_GRAPH_OPTIMIZE";
constexpr int64_t N_EMBD      = 64;
constexpr int64_t N_TOKENS    = 8;
constexpr int     CHAIN_NODES = 4;  // dependent nodes before the tensor the MUL waits for, inside the lookahead window
constexpr float   CHAIN_SCALE = 0.5f;
constexpr float   NORM_EPS    = 1e-6f;
constexpr size_t  GRAPH_NODES = 64;

ggml_tensor * new_input(ggml_context * ctx) {
    return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, N_TOKENS);
}

// x0 through CHAIN_NODES dependent nodes, so the MUL's other input is computed late
ggml_tensor * late_chain(ggml_context * ctx, ggml_tensor * x0) {
    ggml_tensor * x = x0;
    for (int i = 0; i < CHAIN_NODES; ++i) {
        x = i % 2 == 0 ? ggml_scale(ctx, x, CHAIN_SCALE) : ggml_add(ctx, x, x0);
    }
    return x;
}

int node_index(ggml_cgraph * graph, const ggml_tensor * t) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (ggml_graph_node(graph, i) == t) {
            return i;
        }
    }
    return -1;
}

void ignore_alloc_dep(void *, ggml_tensor *, ggml_tensor *) {}

// the graph of out in emitted order, allocated on the backend and reordered by its graph_optimize
ggml_cgraph * optimized_graph(ggml_context * ctx, ggml_backend_t backend, ggml_tensor * out, ggml_backend_buffer_ptr & buf) {
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, GRAPH_NODES, false);
    ggml_build_forward_expand(graph, out);
    buf.reset(ggml_backend_alloc_ctx_tensors(ctx, backend));
    ggml_backend_graph_optimize_params params = { ignore_alloc_dep, nullptr };
    backend->iface.graph_optimize(backend, graph, &params);
    return graph;
}

ggml_context_ptr new_context() {
    ggml_init_params params = { ggml_tensor_overhead() * GRAPH_NODES + ggml_graph_overhead_custom(GRAPH_NODES, false), nullptr, true };
    return ggml_context_ptr(ggml_init(params));
}

// SIGMOID(g) -> MUL(x, gate) with x computed late: the pair must stay adjacent
bool sigmoid_mul_stays_adjacent(ggml_backend_t backend) {
    ggml_context_ptr ctx = new_context();
    ggml_tensor * gate = ggml_sigmoid(ctx.get(), new_input(ctx.get()));
    ggml_tensor * out = ggml_mul(ctx.get(), late_chain(ctx.get(), new_input(ctx.get())), gate);
    ggml_backend_buffer_ptr buf;
    ggml_cgraph * graph = optimized_graph(ctx.get(), backend, out, buf);
    const int s = node_index(graph, gate);
    const int m = node_index(graph, out);
    std::printf("SIGMOID_MUL: SIGMOID at %d, MUL at %d\n", s, m);
    return s >= 0 && m == s + 1;
}

// RMS_NORM -> MUL(gamma) -> SIGMOID(z) -> MUL(gate), the order the gated GDN norm is built in: the gate must end up
// right before the norm, the order of SIGMOID_RMS_NORM_MUL_MUL
bool gated_norm_stays_together(ggml_backend_t backend) {
    ggml_context_ptr ctx = new_context();
    ggml_tensor * gamma = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, N_EMBD);
    ggml_tensor * norm = ggml_rms_norm(ctx.get(), late_chain(ctx.get(), new_input(ctx.get())), NORM_EPS);
    ggml_tensor * scaled = ggml_mul(ctx.get(), norm, gamma);
    ggml_tensor * gate = ggml_sigmoid(ctx.get(), new_input(ctx.get()));
    ggml_tensor * out = ggml_mul(ctx.get(), scaled, gate);
    ggml_backend_buffer_ptr buf;
    ggml_cgraph * graph = optimized_graph(ctx.get(), backend, out, buf);
    const int s = node_index(graph, gate);
    std::printf("gated norm: SIGMOID at %d, RMS_NORM at %d, MUL at %d, MUL at %d\n", s, node_index(graph, norm),
                node_index(graph, scaled), node_index(graph, out));
    return s >= 0 && node_index(graph, norm) == s + 1 && node_index(graph, scaled) == s + 2 && node_index(graph, out) == s + 3;
}

} // namespace

int main() {
    if (std::getenv(GRAPH_OPTIMIZE_OFF_ENV) != nullptr) {
        std::printf("%s is set, skipped\n", GRAPH_OPTIMIZE_OFF_ENV);
        return SKIP_STATUS;
    }
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("Vulkan0");
    if (dev == nullptr) {
        std::printf("no Vulkan0, skipped\n");
        return SKIP_STATUS;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend || backend->iface.graph_optimize == nullptr) {
        std::fprintf(stderr, "Vulkan0 has no graph_optimize\n");
        return 1;
    }
    const bool pair_ok = sigmoid_mul_stays_adjacent(backend.get());
    const bool norm_ok = gated_norm_stays_together(backend.get());
    const bool ok = pair_ok && norm_ok;
    std::printf("%s\n", ok ? "passed" : "FAILED");
    return ok ? 0 : 1;
}
