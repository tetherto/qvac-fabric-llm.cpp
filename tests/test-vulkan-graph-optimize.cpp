// checks that the Vulkan graph_optimize keeps fusable nodes together: a SIGMOID next to the MUL that reads it (SIGMOID_MUL,
// and the gated norm SIGMOID_RMS_NORM_MUL_MUL), and the hc gate GEMM next to the DSV4_HC_PRE of its epilogue
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {

constexpr int     SKIP_STATUS = 77; // no Vulkan0 or graph_optimize turned off: CTest skips
constexpr const char * GRAPH_OPTIMIZE_OFF_ENV = "GGML_VK_DISABLE_GRAPH_OPTIMIZE";
constexpr int64_t N_EMBD      = 64;
constexpr int64_t N_TOKENS    = 8;
constexpr int     CHAIN_NODES = 4;  // dependent nodes before the tensor the MUL waits for, inside the lookahead window
constexpr float   CHAIN_SCALE = 0.5f;
constexpr float   NORM_EPS    = 1e-6f;
constexpr size_t  GRAPH_NODES = 128;
constexpr int64_t HC_STREAMS  = 4;  // the streams DSV4_HC_PRE mixes
constexpr int64_t SLOT_COUNT  = 9;  // an independent ARANGE -> SCALE -> CAST chain, like the conv rollback slot order
constexpr int     MAX_FILLER  = 32; // more nodes than the lookahead window, so one filler length puts the chain at its edge
constexpr const char * HC_PRE_SUPPORTED_PROC = "ggml_backend_vk_hc_pre_epilogue_supported";

ggml_tensor * new_input(ggml_context * ctx) {
    return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, N_TOKENS);
}

// x0 through n dependent nodes
ggml_tensor * dependent_chain(ggml_context * ctx, ggml_tensor * x0, int n) {
    ggml_tensor * x = x0;
    for (int i = 0; i < n; ++i) {
        x = i % 2 == 0 ? ggml_scale(ctx, x, CHAIN_SCALE) : ggml_add(ctx, x, x0);
    }
    return x;
}

// x0 through CHAIN_NODES dependent nodes, so the MUL's other input is computed late
ggml_tensor * late_chain(ggml_context * ctx, ggml_tensor * x0) {
    return dependent_chain(ctx, x0, CHAIN_NODES);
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

// the graph of outs in emitted order, allocated on the backend and reordered by its graph_optimize
ggml_cgraph * optimized_graph(ggml_context * ctx, ggml_backend_t backend, std::initializer_list<ggml_tensor *> outs,
                              ggml_backend_buffer_ptr & buf) {
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, GRAPH_NODES, false);
    for (ggml_tensor * out : outs) {
        ggml_build_forward_expand(graph, out);
    }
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
    ggml_cgraph * graph = optimized_graph(ctx.get(), backend, { out }, buf);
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
    ggml_cgraph * graph = optimized_graph(ctx.get(), backend, { out }, buf);
    const int s = node_index(graph, gate);
    std::printf("gated norm: SIGMOID at %d, RMS_NORM at %d, MUL at %d, MUL at %d\n", s, node_index(graph, norm),
                node_index(graph, scaled), node_index(graph, out));
    return s >= 0 && node_index(graph, norm) == s + 1 && node_index(graph, scaled) == s + 2 && node_index(graph, out) == s + 3;
}

// GEMM -> RESHAPE -> DSV4_HC_PRE with its activation computed late, n_filler nodes behind it and then an independent
// slot order chain: the GEMM, the reshape and the DSV4_HC_PRE stay consecutive
bool hc_pre_block_adjacent(ggml_backend_t backend, int n_filler) {
    ggml_context_ptr ctx = new_context();
    ggml_tensor * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, N_EMBD, HC_STREAMS, N_TOKENS);
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, N_EMBD, N_EMBD * HC_STREAMS);
    ggml_tensor * gemm = ggml_mul_mat(ctx.get(), w, late_chain(ctx.get(), new_input(ctx.get())));
    ggml_tensor * gate = ggml_reshape_3d(ctx.get(), gemm, N_EMBD, HC_STREAMS, N_TOKENS);
    ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(ctx.get(), x, gate, 1.0f / (float) HC_STREAMS);
    ggml_tensor * filler = dependent_chain(ctx.get(), mixed, n_filler);
    ggml_tensor * slots = ggml_arange(ctx.get(), 0.0f, (float) SLOT_COUNT, 1.0f);
    slots = ggml_cast(ctx.get(), ggml_scale_bias(ctx.get(), slots, -1.0f, (float) (SLOT_COUNT - 1)), GGML_TYPE_I32);
    ggml_backend_buffer_ptr buf;
    ggml_cgraph * graph = optimized_graph(ctx.get(), backend, { filler, slots }, buf);
    const int g = node_index(graph, gemm);
    const bool ok = g >= 0 && node_index(graph, gate) == g + 1 && node_index(graph, mixed) == g + 2;
    if (!ok) {
        std::printf("HC_PRE block with %d filler nodes: GEMM at %d, RESHAPE at %d, DSV4_HC_PRE at %d\n", n_filler, g,
                    node_index(graph, gate), node_index(graph, mixed));
    }
    return ok;
}

bool hc_pre_blocks_adjacent(ggml_backend_t backend) {
    for (int n_filler = 0; n_filler <= MAX_FILLER; ++n_filler) {
        if (!hc_pre_block_adjacent(backend, n_filler)) {
            return false;
        }
    }
    return true;
}

// the order is kept only where the epilogue exists, so other devices keep their order
bool hc_pre_epilogue_supported(ggml_backend_dev_t dev, ggml_backend_t backend) {
    using supported_fn = bool (*)(ggml_backend_t);
    auto fn = (supported_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), HC_PRE_SUPPORTED_PROC);
    return fn != nullptr && fn(backend);
}

bool hc_pre_gemm_stays_adjacent(ggml_backend_dev_t dev, ggml_backend_t backend) {
    if (!hc_pre_epilogue_supported(dev, backend)) {
        std::printf("HC_PRE epilogue: not supported on this device, skipped\n");
        return true;
    }
    const bool ok = hc_pre_blocks_adjacent(backend);
    std::printf("HC_PRE epilogue: GEMM, RESHAPE and DSV4_HC_PRE adjacent for 0-%d filler nodes: %s\n", MAX_FILLER, ok ? "yes" : "no");
    return ok;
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
    const bool hc_pre_ok = hc_pre_gemm_stays_adjacent(dev, backend.get());
    const bool ok = pair_ok && norm_ok && hc_pre_ok;
    std::printf("%s\n", ok ? "passed" : "FAILED");
    return ok ? 0 : 1;
}
