#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int n_embd = 2048;
constexpr int n_slots = 8;
constexpr int graph_capacity = 64;
constexpr int skip_status = 77;
constexpr uint32_t input_seed = 0x534758;
using count_fn = uint64_t (*)(ggml_backend_t);

enum class pad { none, shared, gate, shared_and_gate, slots };
enum class block { none, sigmoid_reader, product_reader, sigmoid_output, product_output, overwrite_gate, overwrite_shared, split };

struct test_case {
    const char * name;
    pad inputs;
    block blocker;
};

struct inputs {
    std::vector<float> slots, shared, gate;

    explicit inputs(int tokens) : slots(n_slots*n_embd*tokens), shared(n_embd*tokens), gate(tokens) {
        std::mt19937 rng(input_seed);
        // Full F32 significands and mixed signs expose contraction of shared * sigmoid + sum.
        const auto sample = [&]() { return (int32_t(rng() >> 8) - (1 << 23)) * 0x1p-23f; };
        std::generate(slots.begin(), slots.end(), sample);
        std::generate(shared.begin(), shared.end(), sample);
        for (int t = 0; t < tokens; ++t) {
            gate[t] = float(t) - 2.25f;
        }
    }
};

ggml_tensor * matrix(ggml_context * ctx, int width, int tokens, bool padded) {
    if (!padded) {
        return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
    }
    auto * storage = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width*tokens + 1);
    return ggml_view_2d(ctx, storage, width, tokens, width*sizeof(float), sizeof(float));
}

ggml_backend_buffer_ptr allocate_input(ggml_backend_t vk, ggml_tensor * t) {
    auto * base = t->view_src ? t->view_src : t;
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(ggml_backend_get_default_buffer_type(vk), &base, 1));
    if (buffer && t->view_offs) {
        ggml_backend_tensor_memset(base, 0xff, 0, t->view_offs); // NaN if the shader ignores the +4 offset
    }
    return buffer;
}

bool run(ggml_backend_t vk, count_fn count, bool enabled, const inputs & data, const test_case & tc,
         std::vector<uint32_t> & words) {
    const int tokens = int(data.gate.size());
    const size_t mem_size = graph_capacity*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_capacity, false);
    ggml_context_ptr context(ggml_init({mem_size, nullptr, true}));
    auto * ctx = context.get();
    auto * graph = ggml_new_graph_custom(ctx, graph_capacity, false);
    auto * routed = matrix(ctx, n_slots*n_embd, tokens, tc.inputs == pad::slots);
    auto * shared = matrix(ctx, n_embd, tokens, tc.inputs == pad::shared || tc.inputs == pad::shared_and_gate);
    auto * gate = matrix(ctx, 1, tokens, tc.inputs == pad::gate || tc.inputs == pad::shared_and_gate);
    auto * sigmoid = ggml_sigmoid(ctx, gate);
    auto * product = ggml_mul(ctx, shared, sigmoid);
    ggml_build_forward_expand(graph, product); // SIGMOID and MUL must precede the first ADD
    if (tc.blocker == block::overwrite_gate || tc.blocker == block::overwrite_shared) {
        auto * clobbered = tc.blocker == block::overwrite_gate ? gate : shared;
        ggml_build_forward_expand(graph, ggml_scale_inplace(ctx, clobbered, 2.0f));
    }
    std::array<ggml_tensor *, n_slots> slots;
    for (int s = 0; s < n_slots; ++s) {
        slots[s] = ggml_view_2d(ctx, routed, n_embd, tokens, routed->nb[1], s*n_embd*sizeof(float));
        ggml_build_forward_expand(graph, slots[s]); // keep views out of the contiguous ADD chain
    }
    auto * sum = slots[0];
    for (int s = 1; s < n_slots; ++s) {
        sum = ggml_add(ctx, sum, slots[s]);
    }
    sum = ggml_add(ctx, sum, product);
    ggml_set_output(sum);
    ggml_build_forward_expand(graph, sum);
    if (tc.blocker != block::split) {
        ggml_build_forward_expand(graph, ggml_sqr(ctx, sum));
    }
    if (tc.blocker == block::product_reader || tc.blocker == block::sigmoid_reader) {
        ggml_build_forward_expand(graph, ggml_sqr(ctx, tc.blocker == block::product_reader ? product : sigmoid));
    }
    if (tc.blocker == block::product_output || tc.blocker == block::sigmoid_output) {
        ggml_set_output(tc.blocker == block::product_output ? product : sigmoid);
    }

    // Separate Vulkan buffers exercise each descriptor independently. No input aliases a skipped intermediate.
    auto slots_buf = allocate_input(vk, routed);
    auto shared_buf = allocate_input(vk, shared);
    auto gate_buf = allocate_input(vk, gate);
    ggml_backend_buffer_ptr work(ggml_backend_alloc_ctx_tensors(ctx, vk));
    if (!slots_buf || !shared_buf || !gate_buf || !work) {
        std::fprintf(stderr, "T=%d %s: Vulkan allocation failed\n", tokens, tc.name);
        return false;
    }
    ggml_backend_tensor_set(routed, data.slots.data(), 0, ggml_nbytes(routed));
    ggml_backend_tensor_set(shared, data.shared.data(), 0, ggml_nbytes(shared));
    ggml_backend_tensor_set(gate, data.gate.data(), 0, ggml_nbytes(gate));
    // Different sentinel words ensure two unwritten outputs cannot compare equal.
    ggml_backend_tensor_memset(sum, tc.blocker == block::product_reader ? 0xff : 0x7f, 0, ggml_nbytes(sum));
    const uint64_t before = count(vk);
    if (ggml_backend_graph_compute(vk, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "T=%d %s: Vulkan compute failed\n", tokens, tc.name);
        return false;
    }
    const auto binding = (size_t (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(vk)), "ggml_backend_vk_binding_alignment");
    const bool aligned_slots = tc.inputs != pad::slots || (binding ? binding(vk) : ggml_backend_get_alignment(vk)) <= sizeof(float);
    const uint64_t expected = enabled && tc.blocker == block::none && aligned_slots;
    const uint64_t delta = count(vk) - before;
    if (delta != expected) {
        std::fprintf(stderr, "T=%d %s: expected %" PRIu64 " gate-add dispatches, got %" PRIu64 "\n",
                     tokens, tc.name, expected, delta);
        return false;
    }
    ggml_backend_tensor_get(sum, words.data(), 0, ggml_nbytes(sum));
    return true;
}

bool check_width(ggml_backend_t vk, count_fn count, bool enabled, int tokens) {
    const inputs data(tokens);
    std::vector<uint32_t> reference(tokens*n_embd);
    std::vector<uint32_t> actual(reference.size());
    // The second product reader preserves SIGMOID_MUL and the existing MULTI_ADD as the reference.
    if (!run(vk, count, enabled, data, {"product reader", pad::none, block::product_reader}, reference)) {
        return false;
    }
    constexpr test_case cases[] = {
        { "aligned",          pad::none,            block::none },
        { "shared +4",        pad::shared,          block::none },
        { "gate +4",          pad::gate,            block::none },
        { "shared/gate +4",   pad::shared_and_gate, block::none },
        { "slots +4",         pad::slots,           block::none },
        { "sigmoid reader",   pad::none,            block::sigmoid_reader },
        { "sigmoid output",   pad::none,            block::sigmoid_output },
        { "product output",   pad::none,            block::product_output },
        { "gate overwritten", pad::none,            block::overwrite_gate },
        { "shared overwritten", pad::none,          block::overwrite_shared },
        { "split after ADD",  pad::none,            block::split },
    };
    for (const test_case & tc : cases) {
        if (!run(vk, count, enabled, data, tc, actual)) {
            return false;
        }
        if (std::memcmp(reference.data(), actual.data(), actual.size()*sizeof(uint32_t)) != 0) {
            const size_t i = std::mismatch(reference.begin(), reference.end(), actual.begin()).first - reference.begin();
            std::fprintf(stderr, "T=%d %s: sum[%zu] expected 0x%08" PRIx32 ", got 0x%08" PRIx32 "\n",
                         tokens, tc.name, i, reference[i], actual[i]);
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    ggml_backend_load_all();
    auto * dev = ggml_backend_dev_by_name("Vulkan0");
    if (!dev) {
        std::puts("no Vulkan0, skipped");
        return skip_status;
    }
    ggml_backend_ptr vk(ggml_backend_dev_init(dev, nullptr));
    if (!vk) {
        std::fprintf(stderr, "Vulkan0 initialization failed\n");
        return 1;
    }
    auto * reg = ggml_backend_dev_backend_reg(dev);
    auto count = reinterpret_cast<count_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_moe_gate_add_count"));
    auto supported = reinterpret_cast<bool (*)(ggml_backend_t)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_moe_gate_add_supported"));
    if (!count || !supported) {
        std::fprintf(stderr, "missing Vulkan MoE gate-add counter or capability query\n");
        return 1;
    }
    const char * env = std::getenv("GGML_VK_FUSE_MOE_GATE_ADD");
    const bool enabled = !env || std::atoi(env) != 0;
    if (enabled && !supported(vk.get())) {
        std::puts("MoE gate-add unavailable on Vulkan0, skipped");
        return skip_status;
    }
    for (int tokens : {1, 3, 8}) {
        if (!check_width(vk.get(), count, enabled, tokens)) {
            return 1;
        }
    }
    std::puts("MoE gate-add sums bit-exact; all dispatch deltas matched");
    return 0;
}
