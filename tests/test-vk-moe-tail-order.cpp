#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-vulkan/ggml-vulkan-moe-tail-test.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#ifdef GGML_BACKEND_DL
#include "ggml-backend-dl.h"
#endif

namespace {
constexpr int slots = 8, taps = 4, history = taps - 1, channels = 64, seqs = 1;
constexpr int chain = slots - 1, conv_block = 9;
constexpr size_t capacity = 64;
enum class successor { none, empty_clear, live_clear };

struct fixture {
    ggml_context * ctx = ggml_init({ capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false), nullptr, true });
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, capacity, false);
    ggml_tensor * packed, * first, * concat, * out, * clear = nullptr, * follower_view;
    ggml_tensor * gathered = nullptr;
    bool pinned = false;

    ~fixture() { ggml_free(ctx); }

    ggml_tensor * slot_sum(int rows) {
        packed = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels, slots, rows);
        std::array<ggml_tensor *, slots> v;
        for (int i = 0; i < slots; ++i) {
            v[i] = ggml_view_2d(ctx, packed, channels, rows, packed->nb[2], i * packed->nb[1]);
            ggml_build_forward_expand(graph, v[i]);
        }
        first = ggml_add(ctx, v[0], v[1]);
        auto * sum = first;
        for (int i = 2; i < slots; ++i) {
            sum = ggml_add(ctx, sum, v[i]);
        }
        ggml_build_forward_expand(graph, sum);
        return sum;
    }

    ggml_tensor * build_past(bool gather) {
        auto * past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, history, channels, seqs);
        if (!gather) {
            return past;
        }
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, channels / 2);
        gathered = ggml_get_rows(ctx, past, ids);
        return ggml_cont(ctx, ggml_repeat_4d(ctx, gathered, history, channels, seqs, 1));
    }

    void build_tail(int tokens, bool gather) {
        const int rows = tokens * seqs;
        auto * sum = slot_sum(rows);
        auto * x = ggml_transpose(ctx, ggml_reshape_3d(ctx, sum, channels, tokens, seqs));
        concat = ggml_concat(ctx, build_past(gather), x, 0);
        auto * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, history * channels, seqs + 1);
        auto * tail = ggml_view_3d(ctx, concat, history, channels, seqs, concat->nb[1], concat->nb[2], tokens * sizeof(float));
        auto * cell = ggml_view_2d(ctx, cache, history * channels, seqs, cache->nb[1], cache->nb[1]);
        ggml_build_forward_expand(graph, ggml_cpy(ctx, tail, cell));
        auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, taps, channels);
        auto * conv = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, concat, w), channels, rows);
        auto * scaled = ggml_scale(ctx, ggml_add(ctx, sum, conv), 1.0f / sqrtf(5.0f));
        out = ggml_add(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, rows), scaled);
        ggml_build_forward_expand(graph, out);
    }

    // The next layer's build_rs: clear a cache row (possibly zero elements), gather, and copy its extra row.
    void build_successor(bool empty) {
        constexpr int width = history * channels, states = seqs + 1;
        auto * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, states);
        ggml_set_name(cache, "cache_r_l1");
        auto * rs = ggml_reshape_2d(ctx, cache, width, states);
        auto * zero = ggml_view_1d(ctx, rs, empty ? 0 : width, 0);
        clear = ggml_scale_inplace(ctx, zero, 0.0f);
        ggml_build_forward_expand(graph, clear);
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, states);
        auto * gathered = ggml_get_rows(ctx, rs, ids);
        ggml_build_forward_expand(graph, ggml_view_2d(ctx, gathered, width, seqs, gathered->nb[1], 0));
        auto * extra = ggml_view_2d(ctx, gathered, width, 1, gathered->nb[1], seqs * gathered->nb[1]);
        auto * target = ggml_view_2d(ctx, cache, width, 1, cache->nb[1], seqs * cache->nb[1]);
        ggml_build_forward_expand(graph, ggml_cpy(ctx, extra, target));
    }

    fixture(int tokens, successor next, bool gather) {
        build_tail(tokens, gather);
        if (next != successor::none) {
            build_successor(next == successor::empty_clear);
            GGML_ASSERT(ggml_is_empty(clear) == (next == successor::empty_clear));
        }
        follower_view = ggml_reshape_1d(ctx, out, ggml_nelements(out));
        ggml_build_forward_expand(graph, ggml_sqr(ctx, follower_view));
    }

    static void record_pin(void * user, ggml_tensor * input, ggml_tensor * until) {
        auto & f = *static_cast<fixture *>(user);
        f.pinned |= input == f.packed && until == f.out;
    }

    // Assign only after optimizing. The matcher computes offsets but never dereferences these addresses.
    void assign_addresses(ggml_backend_buffer_t buffer) {
        constexpr uintptr_t alignment = 256;
        uintptr_t address = 0x10000;
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buffer;
            if (t->view_src) {
                t->data = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(t->view_src->data) + t->view_offs);
            } else {
                t->data = reinterpret_cast<void *>(address);
                address += GGML_PAD(ggml_nbytes(t), alignment);
            }
        }
    }
};

int index_of(const std::vector<ggml_tensor *> & order, const ggml_tensor * t) {
    auto it = std::find(order.begin(), order.end(), t);
    GGML_ASSERT(it != order.end());
    return int(it - order.begin());
}

std::vector<int> node_order(const ggml_cgraph * graph, const std::vector<ggml_tensor *> & original) {
    std::vector<int> result;
    for (int i = 0; i < graph->n_nodes; ++i) {
        result.push_back(index_of(original, graph->nodes[i]));
    }
    return result;
}

void check_cuts(const ggml_vk_moe_tail_test_device & d, fixture & f, int first, int out) {
    auto * ctx = static_cast<ggml_backend_vk_context *>(d.backend->context);
    GGML_ASSERT(f.graph->nodes[out + 1] == f.follower_view);
    // Include cuts inside the reduction/suffix, at the outer ADD, and with only metadata after it.
    for (int end = first + 1; end <= out + 2; ++end) {
        auto slice = ggml_graph_view(f.graph, 0, end);
        if (d.multi_add(ctx, &slice, first) == chain) {
            GGML_ASSERT(d.match(ctx, &slice, first) < 0);
        }
    }
}

std::vector<int> run_case(const ggml_vk_moe_tail_test_device & d, int tokens, successor next, bool gather = false) {
    fixture f(tokens, next, gather);
    auto * g = f.graph;
    const std::vector<ggml_tensor *> original(g->nodes, g->nodes + g->n_nodes);
    ggml_backend_graph_optimize_params params { fixture::record_pin, &f };
    d.backend->iface.graph_optimize(d.backend, g, &params);
    GGML_ASSERT(f.pinned == d.enabled);
    const std::vector<ggml_tensor *> optimized(g->nodes, g->nodes + g->n_nodes);
    int first = index_of(optimized, f.first), concat = index_of(optimized, f.concat), out = index_of(optimized, f.out);
    const auto order = node_order(g, original);
    if (!d.enabled) {
        std::vector<int> baseline(order.size());
        std::iota(baseline.begin(), baseline.end(), 0);
        if (f.clear) {
            // The old lookahead rotates the entire next-cache prologue in front of the deferred CONCAT block.
            std::rotate(baseline.begin() + index_of(original, f.concat), baseline.begin() + index_of(original, f.out) + 1,
                        baseline.begin() + index_of(original, f.follower_view));
        }
        GGML_ASSERT(order == baseline);
    } else {
        GGML_ASSERT(concat - first == index_of(original, f.concat) - index_of(original, f.first));
        GGML_ASSERT(!f.clear || index_of(optimized, f.clear) > out);
    }

    f.assign_addresses(d.buffer);
    auto * ctx = static_cast<ggml_backend_vk_context *>(d.backend->context);
    GGML_ASSERT(d.multi_add(ctx, g, first) == chain && out == concat + conv_block - 1);
    GGML_ASSERT(d.short_conv(ctx, g, concat) == conv_block);
    if (d.enabled || !f.clear) {
        GGML_ASSERT(d.match(ctx, g, first) == concat);
    } else {
        GGML_ASSERT(d.match(ctx, g, first) < 0); // the old gap contains the next visit's SCALE
    }
    if (!f.clear) {
        check_cuts(d, f, first, out);
    }
    if (f.gathered) {
        // The ordering predicate accepts the gather. Its write range is known only at dispatch.
        GGML_ASSERT(index_of(optimized, f.gathered) >= first + chain && index_of(optimized, f.gathered) < concat);
        void * address = f.gathered->data;
        f.gathered->data = f.packed->data;
        GGML_ASSERT(d.match(ctx, g, first) < 0);
        f.gathered->data = address;
    }
    // Reject an unsafe late binding without losing either baseline fusion.
    f.out->data = f.packed->data;
    GGML_ASSERT(d.match(ctx, g, first) < 0 && d.multi_add(ctx, g, first) == chain && d.short_conv(ctx, g, concat) == conv_block);
    return order;
}

int test_order(const ggml_vk_moe_tail_test_device & d) {
    const char * enabled = std::getenv("GGML_VK_FUSE_MOE_TAIL");
    GGML_ASSERT(d.enabled == (!enabled || std::atoi(enabled) != 0));
    for (auto next : { successor::none, successor::empty_clear, successor::live_clear }) {
        const auto reserve = run_case(d, 2048, next);
        for (int tokens : { 1, 8 }) {
            GGML_ASSERT(run_case(d, tokens, next) == reserve);
        }
    }
    if (d.enabled) {
        const auto reserve = run_case(d, 2048, successor::live_clear, true);
        for (int tokens : { 1, 8 }) {
            GGML_ASSERT(run_case(d, tokens, successor::live_clear, true) == reserve);
        }
    }
    std::printf("MoE tail order/matcher: switch=%d, %d graphs passed\n", int(d.enabled), d.enabled ? 12 : 9);
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
#ifdef GGML_BACKEND_DL
    GGML_ASSERT(argc == 2);
    dl_handle_ptr module { dl_load_library(argv[1]) };
    auto with_device = module ? reinterpret_cast<decltype(&ggml_vk_with_moe_tail_test_device)>(
                                    dl_get_sym(module.get(), "ggml_vk_with_moe_tail_test_device")) : nullptr;
    if (!with_device) {
        std::fprintf(stderr, "cannot load MoE tail test entry point from %s: %s\n", argv[1], dl_error());
        return 1;
    }
    return with_device(test_order);
#else
    GGML_UNUSED(argc);
    GGML_UNUSED(argv);
    return ggml_vk_with_moe_tail_test_device(test_order);
#endif
}
