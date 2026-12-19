#include "ggml-vulkan/ggml-vulkan-cover-test.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#ifdef GGML_BACKEND_DL
#include "ggml-backend-dl.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

bool unary(const ggml_tensor * node, ggml_unary_op op) {
    return node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == op;
}

void print_range(const char * label, ggml_tensor * const * nodes, int first, int last) {
    std::fprintf(stderr, "  %s:", label);
    for (int i = first; i <= last; ++i) {
        std::fprintf(stderr, " [%d] %s '%s'", i, ggml_op_desc(nodes[i]), ggml_get_name(nodes[i]));
    }
    std::fprintf(stderr, "\n");
}

// Count raw consecutive nodes (including views), as in the backend's fusion matcher.
int post_group(ggml_tensor * const * nodes, int i, int n) {
    const ggml_tensor * post = nodes[i];
    if (post->op != GGML_OP_DSV4_HC_POST || i + 1 == n) {
        return 0;
    }
    const ggml_tensor * rms = nodes[i + 1];
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0] != post) {
        return 0;
    }
    const ggml_tensor * mul = i + 2 < n ? nodes[i + 2] : nullptr;
    return mul && mul->op == GGML_OP_MUL && (mul->src[0] == rms || mul->src[1] == rms) ? 3 : 2;
}

using order_fn = decltype(&ggml_vk_test_order_graph);
using dep_set = std::set<std::pair<const ggml_tensor *, const ggml_tensor *>>;

// Time the order hooks only. The allocator callback must be present to exercise dependency discovery,
// but appending a trace (and growing or initializing its storage) is not part of the pass.
void time_orders(ggml_cgraph * graph, const std::vector<ggml_tensor *> & original, const char * fixture, int width,
                 order_fn reference, order_fn current) {
    using clock = std::chrono::steady_clock;
    constexpr int warmup = 4, samples = 32;
    const order_fn order[] = { reference, current };
    std::array<double, samples> us[2];
    ggml_backend_graph_optimize_params params { [](void *, ggml_tensor *, ggml_tensor *) {}, nullptr };
    auto * nodes = ggml_graph_nodes(graph);
    for (int i = 0; i < warmup + samples; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int arm = (i + j) % 2; // AB, BA: neither implementation is always first
            std::copy(original.begin(), original.end(), nodes);
            const auto begin = clock::now();
            order[arm](graph, true, &params);
            const auto end = clock::now();
            if (i >= warmup) {
                us[arm][i - warmup] = std::chrono::duration<double, std::micro>(end - begin).count();
            }
        }
    }
    for (auto & times : us) {
        std::sort(times.begin(), times.end());
    }
    auto median = [](const std::array<double, samples> & v) { return (v[samples/2 - 1] + v[samples/2]) * 0.5; };
    std::printf("order-timing %s=%d nodes=%zu hc_act=1 warmup=%d samples=%d median_us reference=%.3f current=%.3f\n",
                fixture, width, original.size(), warmup, samples, median(us[0]), median(us[1]));
}

// A fused GEMM + HC_PRE gate writes its output while it still reads the GEMM input and the residual: both must stay allocated until the HC_PRE.
int unkept_hc_gates(int kv, ggml_tensor * const * nodes, int n, const dep_set & deps, int & gates) {
    int missing = 0;
    for (int i = 0; i + 2 < n; ++i) {
        const ggml_tensor * mm = nodes[i], * view = nodes[i + 1], * pre = nodes[i + 2];
        if (mm->op != GGML_OP_MUL_MAT || view->op != GGML_OP_RESHAPE || view->src[0] != mm ||
            pre->op != GGML_OP_DSV4_HC_PRE || pre->src[1] != view) {
            continue;
        }
        ++gates;
        for (const ggml_tensor * t : { mm->src[1], pre->src[0] }) {
            if (!deps.count({ t, pre }) && !deps.count({ t->view_src ? t->view_src : t, pre })) {
                ++missing;
                std::fprintf(stderr, "kv=%d HC_PRE '%s' input '%s' not kept until it\n", kv, ggml_get_name(pre), ggml_get_name(t));
            }
        }
    }
    return missing;
}

// A fused trio's MUL may be placed over a dead HC_POST input: each input must stay allocated until the MUL.
int unpinned_trios(int kv, ggml_tensor * const * nodes, int n, const dep_set & deps) {
    int missing = 0;
    for (int i = 0; i < n; ++i) {
        if (post_group(nodes, i, n) != 3) {
            continue;
        }
        for (int s = 0; s < 3; ++s) {
            const ggml_tensor * t = nodes[i]->src[s];
            if (!deps.count({ t->view_src ? t->view_src : t, nodes[i + 2] })) {
                ++missing;
                std::fprintf(stderr, "kv=%d HC_POST '%s' input %d not kept until its MUL\n", kv, ggml_get_name(nodes[i]), s);
                break;
            }
        }
    }
    return missing;
}

// Ignore only the branch nodes pulled to each SCALE. Keep the SCALE anchors in the comparison.
bool same_remaining_order(int kv, const std::vector<ggml_tensor *> & off, ggml_tensor * const * on,
                          const std::unordered_set<const ggml_tensor *> & moved) {
    const int n = int(off.size());
    for (int a = 0, b = 0; a < n; ++a) {
        if (moved.count(off[a])) {
            continue;
        }
        while (b < n && moved.count(on[b])) { ++b; }
        GGML_ASSERT(b < n);
        if (off[a] != on[b]) {
            std::fprintf(stderr, "kv=%d non-HC_ACT order changed:\n", kv);
            print_range("off", off.data(), a, a);
            print_range("on", on, b, b);
            return false;
        }
        ++b;
    }
    return true;
}

int compare_orders(ggml_cgraph * graph, int kv, order_fn order) {
    const int n = ggml_graph_n_nodes(graph);
    ggml_tensor ** nodes = ggml_graph_nodes(graph);
    const std::vector<ggml_tensor *> original(nodes, nodes + n);
    dep_set deps;
    ggml_backend_graph_optimize_params params { [](void * deps, ggml_tensor * t, ggml_tensor * until) {
        static_cast<dep_set *>(deps)->emplace(t, until);
    }, &deps };
    order(graph, false, &params);
    const std::vector<ggml_tensor *> off(nodes, nodes + n);
    std::copy(original.begin(), original.end(), nodes);
    deps.clear();
    order(graph, true, &params);
    const int unpinned = unpinned_trios(kv, nodes, n, deps);
    int hc_gates = 0;
    const int unkept = unkept_hc_gates(kv, nodes, n, deps, hc_gates);

    // Compare tensor identities, not label totals. A newly contiguous trio cannot make up for a lost one.
    std::unordered_map<const ggml_tensor *, int> pos;
    pos.reserve(n);
    for (int i = 0; i < n; ++i) {
        pos.emplace(nodes[i], i);
    }
    int pairs = 0, trios = 0, on_trios = 0, lost = 0;
    for (int i = 0; i < n; ++i) {
        on_trios += post_group(nodes, i, n) == 3;
        const int group = post_group(off.data(), i, n);
        if (!group) {
            continue;
        }
        ++pairs;
        const bool trio = group == 3;
        trios += trio;
        const int p = pos.at(off[i]), r = pos.at(off[i + 1]), m = trio ? pos.at(off[i + 2]) : r;
        if (r != p + 1 || (trio && m != r + 1)) {
            ++lost;
            std::fprintf(stderr, "kv=%d lost HC_POST/RMS_NORM%s\n", kv, trio ? "/MUL" : "");
            print_range("off", off.data(), i, i + 1 + int(trio));
            print_range("on", nodes, std::min({ p, r, m }), std::max({ p, r, m }));
        }
    }

    // Walk back from each real combine's injection weight. Only the final attention mix crops its inject
    // view with GET_ROWS; the other 79 must each yield their own contiguous six-node HC_ACT.
    std::unordered_set<const ggml_tensor *> moved;
    int mixers = 0, packed = 0;
    for (const ggml_tensor * post : original) {
        if (post->op != GGML_OP_DSV4_HC_POST) {
            continue;
        }
        const ggml_tensor * out = post->src[2];
        if (out->op != GGML_OP_SCALE || !unary(out->src[0], GGML_UNARY_OP_SIGMOID)) {
            continue;
        }
        const ggml_tensor * sig = out->src[0], * hi = sig->src[0];
        if (hi->op != GGML_OP_VIEW || hi->src[0]->op != GGML_OP_SCALE) {
            continue;
        }
        const ggml_tensor * head = hi->src[0];
        const int h = pos.at(head);
        ++mixers;
        if (h + 5 < n && !moved.count(hi) && nodes[h + 1]->op == GGML_OP_VIEW &&
                nodes[h + 1]->src[0] == head && nodes[h + 1]->view_offs == 0 &&
                unary(nodes[h + 2], GGML_UNARY_OP_SILU) && nodes[h + 2]->src[0] == nodes[h + 1] &&
                nodes[h + 3] == hi && nodes[h + 4] == sig && nodes[h + 5] == out) {
            ++packed;
            moved.insert(nodes + h + 1, nodes + h + 6);
        } else {
            std::fprintf(stderr, "kv=%d HC_ACT not packed for '%s', tail [%d] '%s'\n", kv,
                    ggml_get_name(post), pos.at(out), ggml_get_name(out));
            print_range("on", nodes, h, std::min(h + 5, n - 1));
        }
    }
    const bool stable = same_remaining_order(kv, off, nodes, moved);
    std::copy(original.begin(), original.end(), nodes);
    // A truncated or unfused fixture must not pass the differential check vacuously.
    const bool ok = trios >= 78 && lost == 0 && unpinned == 0 && hc_gates > 0 && unkept == 0 && packed == 79 && mixers == packed && stable;
    std::fprintf(stderr, "kv=%d nodes=%d off pairs=%d trios(off/on)=%d/%d lost=%d unpinned=%d hc_gates=%d unkept=%d HC_ACT packed=%d/%d stable=%d: %s\n",
            kv, n, pairs, trios, on_trios, lost, unpinned, hc_gates, unkept, packed, mixers, int(stable), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

void print_layout(const char * label, const ggml_tensor * t) {
    std::printf("  %s: %s %s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] nb(bytes)=[%zu,%zu,%zu,%zu]\n",
            label, ggml_op_name(t->op), ggml_type_name(t->type), t->ne[0], t->ne[1], t->ne[2], t->ne[3],
            t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
}

using hc_shape_fn = decltype(&ggml_vk_test_hc_gemm_shape);
using hc_producer_fn = decltype(&ggml_vk_test_hc_producer_down);

int check_hc_gemms(ggml_cgraph * graph, int n_tokens, hc_shape_fn shape, hc_producer_fn producer) {
    const int n = ggml_graph_n_nodes(graph);
    ggml_tensor ** nodes = ggml_graph_nodes(graph);
    // Index actual scatter branches, including the final attention mix's output-row gather.
    std::unordered_set<const ggml_tensor *> inject_sources;
    std::unordered_map<const ggml_tensor *, int> readers;
    for (int i = 0; i < n; ++i) {
        const auto * post = nodes[i];
        for (const auto * src : post->src) {
            if (src) {
                ++readers[src];
            }
        }
        if (post->op != GGML_OP_DSV4_HC_POST) {
            continue;
        }
        const auto * w = post->src[2];
        if (w->op == GGML_OP_SCALE && unary(w->src[0], GGML_UNARY_OP_SIGMOID)) {
            const auto * hi = w->src[0]->src[0];
            if (hi->op == GGML_OP_GET_ROWS) {
                hi = hi->src[0];
            }
            if (hi->op == GGML_OP_VIEW && hi->ne[0] == 4 && hi->view_offs == 256 * sizeof(float)) {
                inject_sources.insert(hi->src[0]);
            }
        }
    }

    // Walk the other branch from each gated HC_PRE back to the shared, merged down+inject GEMM.
    std::unordered_set<const ggml_tensor *> expected;
    struct site { const ggml_tensor * down; int pre_idx; };
    std::unordered_map<const ggml_tensor *, site> producers;
    int wide = 0, cropped = 0;
    for (int i = 0; i < n; ++i) {
        const auto * pre = nodes[i];
        if (pre->op != GGML_OP_DSV4_HC_PRE) {
            continue;
        }
        auto bad_edge = [&](const char * edge) {
            std::fprintf(stderr, "N=%d [%d] '%s': invalid HC %s\n", n_tokens, i, ggml_get_name(pre), edge);
            return 1;
        };
        const auto * gate = pre->src[1], * x = pre->src[0];
        if (!pre->op_params[1] || gate->op != GGML_OP_RESHAPE || x->op != GGML_OP_RESHAPE ||
                gate->ne[0] != 2048 || gate->ne[1] != 4 || gate->view_offs != 0) {
            return bad_edge("gated reduction");
        }
        const auto * up = gate->src[0];
        if (up->op != GGML_OP_MUL_MAT || !unary(up->src[1], GGML_UNARY_OP_SILU) ||
                readers[gate] != 1 || readers[up] != 1 || (up->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return bad_edge("private up GEMM");
        }
        const auto * lo = up->src[1]->src[0];
        if (lo->op != GGML_OP_VIEW || lo->view_offs != 0 || lo->ne[0] != 256 || !inject_sources.count(lo->src[0])) {
            return bad_edge("low/inject split");
        }
        const auto * scale = lo->src[0], * down = scale->src[0];
        if (scale->op != GGML_OP_SCALE || down->op != GGML_OP_MUL_MAT || down->ne[0] != 260 ||
                down->src[1] != x->src[0] || down->src[1]->ne[0] != 8192 ||
                down->src[0]->type != GGML_TYPE_Q8_0 || up->src[0]->type != GGML_TYPE_Q8_0) {
            return bad_edge("merged down GEMM");
        }
        if (pre->ne[1] == n_tokens) {
            const ggml_tensor * flat = down->src[1];
            if (flat->op != GGML_OP_RESHAPE || flat->src[0]->op != GGML_OP_MUL ||
                !producers.emplace(flat->src[0], site{down, i}).second) {
                return bad_edge("unique normalized producer");
            }
            expected.insert(down);
            expected.insert(up);
            ++wide;
        } else if (pre->ne[1] == 1) {
            ++cropped;
        } else {
            return bad_edge("token width");
        }
    }
    bool ok = wide == 79 && cropped == 1 && expected.size() == 2 * 79 && producers.size() == 79;
    int matched = 0;
    for (int i = 0; i < n; ++i) {
        const auto * mm = nodes[i];
        if (mm->op == GGML_OP_MUL_MAT && shape(mm) != (expected.count(mm) != 0)) {
            std::fprintf(stderr, "N=%d unexpected HC GEMM eligibility for [%d] '%s' weight '%s'\n",
                         n_tokens, i, ggml_get_name(mm), ggml_get_name(mm->src[0]));
            ok = false;
        }
        const auto it = producers.find(nodes[i]);
        const auto * want = it == producers.end() ? nullptr : it->second.down;
        const auto * got = producer(graph, i);
        matched += got != nullptr;
        if (got != want) {
            std::fprintf(stderr, "N=%d producer [%d] '%s': wanted '%s', got '%s'\n", n_tokens, i,
                         ggml_get_name(nodes[i]), want ? ggml_get_name(want) : "-", got ? ggml_get_name(got) : "-");
            ok = false;
        } else if (got) {
            // A scheduler slice has no leaves of its own. It must contain every consumer
            // we claim to have identified, not just the down if another reader is known.
            ggml_cgraph full_site = ggml_graph_view(graph, i - 1, it->second.pre_idx + 1);
            ggml_cgraph no_pre = ggml_graph_view(graph, i - 1, it->second.pre_idx);
            if (producer(&full_site, 1) != want || producer(&no_pre, 1) != nullptr) {
                std::fprintf(stderr, "N=%d bad slice eligibility for [%d] '%s'\n", n_tokens, i, ggml_get_name(nodes[i]));
                ok = false;
            }
        }
    }
    std::fprintf(stderr, "N=%d full-width HC down/up pairs=%d cropped=%d matched Q8 producers=%d/79: %s\n",
                 n_tokens, wide, cropped, matched, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
} // namespace

int test_vk_qwen4_order(ggml_cgraph * graph, int kv, const char * module);
int test_vk_qwen4_hc_gemm(ggml_cgraph * graph, int n_tokens, const char * module);
int test_vk_order_identity(ggml_cgraph * graph, const char * fixture, int width, bool require_deps, const char * module);

static bool check_gdn_norm_groups(ggml_tensor ** nodes, int n,
        const std::vector<std::pair<ggml_tensor *, ggml_tensor *>> & deps, int width) {
    constexpr int expected_layers = 30;
    int groups = 0;
    for (int i = 0; i < n; ++i) {
        auto * core = nodes[i];
        if (core->op != GGML_OP_GATED_DELTA_NET) { continue; }
        if (i + 7 >= n || nodes[i + 2]->op != GGML_OP_CPY || nodes[i + 2]->src[0] != nodes[i + 1] ||
            nodes[i + 1]->view_src != core || nodes[i + 3]->view_src != core || !unary(nodes[i + 4], GGML_UNARY_OP_SIGMOID) ||
            nodes[i + 5]->op != GGML_OP_RMS_NORM || nodes[i + 5]->src[0] != nodes[i + 3] ||
            nodes[i + 6]->src[0] != nodes[i + 5] || nodes[i + 7]->src[0] != nodes[i + 6] || nodes[i + 7]->src[1] != nodes[i + 4]) {
            print_range("GDN not packed", nodes, i, std::min(i + 15, n - 1));
            return false;
        }
        for (auto * t : { core->src[0], core->src[1], core->src[2], core->src[3], core->src[4], core->src[5],
                          nodes[i + 2]->src[1], nodes[i + 4]->src[0], nodes[i + 6]->src[1] }) {
            auto pin = std::make_pair(t->view_src ? t->view_src : t, nodes[i + 7]);
            if (std::find(deps.begin(), deps.end(), pin) == deps.end()) {
                std::fprintf(stderr, "GDN: '%s' not pinned until gated output\n", t->name);
                return false;
            }
        }
        ++groups;
    }
    std::fprintf(stderr, "N=%d packed GDN groups with allocation dependencies: %d/%d\n", width, groups, expected_layers);
    return groups == expected_layers;
}

int test_vk_order_identity(ggml_cgraph * graph, const char * fixture, int width, bool require_deps, const char * module) {
#ifdef GGML_BACKEND_DL
    dl_handle_ptr handle { dl_load_library(module) };
    auto reference = handle ? reinterpret_cast<order_fn>(dl_get_sym(handle.get(), "ggml_vk_test_order_graph_reference")) : nullptr;
    auto current = handle ? reinterpret_cast<order_fn>(dl_get_sym(handle.get(), "ggml_vk_test_order_graph")) : nullptr;
    if (!reference || !current) {
        std::fprintf(stderr, "cannot load both ordering hooks from %s\n", module);
        return 1;
    }
#else
    GGML_UNUSED(module);
    auto reference = ggml_vk_test_order_graph_reference;
    auto current = ggml_vk_test_order_graph;
#endif
    const int n = ggml_graph_n_nodes(graph);
    auto * nodes = ggml_graph_nodes(graph);
    const std::vector<ggml_tensor *> original(nodes, nodes + n);
    using trace = std::vector<std::pair<ggml_tensor *, ggml_tensor *>>;
    auto capture = [](void * log, ggml_tensor * t, ggml_tensor * until) {
        static_cast<trace *>(log)->emplace_back(t, until);
    };
    bool ok = true;
    for (bool hc_act : { false, true }) {
        trace expected, actual;
        ggml_backend_graph_optimize_params params { capture, &expected };
        reference(graph, hc_act, &params);
        GGML_ASSERT(n == ggml_graph_n_nodes(graph));
        const std::vector<ggml_tensor *> ref(nodes, nodes + n);
        std::copy(original.begin(), original.end(), nodes);
        params.user_data = &actual;
        current(graph, hc_act, &params);
        GGML_ASSERT(n == ggml_graph_n_nodes(graph));
        if (strcmp(fixture, "prefill") == 0) {
            ok &= check_gdn_norm_groups(nodes, n, actual, width);
        }
        const auto permutation = std::mismatch(ref.begin(), ref.end(), nodes);
        const auto callbacks = std::mismatch(expected.begin(), expected.end(), actual.begin(), actual.end());
        const bool same_order = permutation.first == ref.end();
        const bool same_calls = callbacks.first == expected.end() && callbacks.second == actual.end();
        // Qwen must exercise observably different callback arguments. A draft can legitimately emit none.
        const bool exercised = ref != original && (!require_deps || std::any_of(expected.begin(), expected.end(),
                [&](const auto & p) { return p != expected.front(); }));
        std::fprintf(stderr, "%s=%d hc_act=%d nodes=%d callbacks(ref/new)=%zu/%zu exercised=%d: %s\n",
                     fixture, width, int(hc_act), n, expected.size(), actual.size(), int(exercised),
                     same_order && same_calls && exercised ? "PASS" : "FAIL");
        if (!same_order) {
            const int i = int(permutation.first - ref.begin());
            print_range("reference", ref.data(), i, i);
            print_range("current", nodes, i, i);
        }
        if (!same_calls) {
            std::fprintf(stderr, "  first differing allocator callback at index %zu\n", size_t(callbacks.first - expected.begin()));
        }
        ok &= same_order && same_calls && exercised;
        std::copy(original.begin(), original.end(), nodes);
    }
    const char * bench = std::getenv("GGML_VK_ORDER_BENCH");
    if (ok && bench && std::strcmp(bench, "1") == 0) {
        time_orders(graph, original, fixture, width, reference, current);
        std::copy(original.begin(), original.end(), nodes);
    }
    return ok ? 0 : 1;
}

int test_vk_qwen4_order(ggml_cgraph * graph, int kv, const char * module) {
#ifdef GGML_BACKEND_DL
    dl_handle_ptr handle { dl_load_library(module) };
    auto order = handle ? reinterpret_cast<order_fn>(
                              dl_get_sym(handle.get(), "ggml_vk_test_order_graph")) : nullptr;
    if (!order) {
        std::fprintf(stderr, "cannot load test ordering entry point from %s: %s\n", module, dl_error());
        return 1;
    }
    return compare_orders(graph, kv, order);
#else
    GGML_UNUSED(module);
    return compare_orders(graph, kv, ggml_vk_test_order_graph);
#endif
}

static bool check_indexer_shape(const ggml_tensor * score, int n, bool expect_fast, bool rows_route, bool first,
                                decltype(&ggml_vk_test_indexer_fast_shape) shape) {
    const auto * q = score->src[0];
    const auto * k = score->src[1];
    const bool model_qk = q->ne[0] == 128 && q->ne[1] == 4 && k->type == GGML_TYPE_F32;
    const bool n_tile = q->ne[2] >= 64 && q->ne[2] % 32 == 0;
    const bool p_tile = k->ne[2] % 64 == 0;
    const bool stride16 = ((q->nb[1] | q->nb[2] | q->nb[3] | k->nb[2] | k->nb[3]) % 16) == 0;
    const bool fast_static = model_qk && n_tile && p_tile && stride16;
    const bool eligible = shape(score);
    const bool gathered = k->op == GGML_OP_RESHAPE && k->src[0]->op == GGML_OP_GET_ROWS;
    const bool q_ok = q->ne[0] == 128 && q->ne[1] == 4 && q->ne[2] == n;
    const bool k_ok = rows_route ? k->op == GGML_OP_VIEW && k->ne[0] == 128 : gathered && model_qk;
    const bool pass = q_ok && k_ok && eligible == expect_fast;
    if (!first && pass) {
        return true;
    }
    std::printf("  %s\n", ggml_get_name(score));
    print_layout("q", q);
    print_layout("k", k);
    print_layout("weights", score->src[2]);
    print_layout("mask", score->src[3]);
    print_layout("dst", score);
    std::printf("  K via GET_ROWS=%d; coopmat1 fast-shape static=%s (plain=1 F32K/D128/H4=%d N_tile=%d P_tile=%d strides16=%d); "
                "coopmat1 absolute Q/K binding offsets=unknown; device/pipeline=unknown; fast_shape=%d expected=%d: %s\n",
            gathered, fast_static ? "pass" : "fail", model_qk, n_tile, p_tile, stride16, eligible, expect_fast,
            pass ? "PASS" : "FAIL");
    return pass;
}

int test_vk_qwen4_indexer_shape(ggml_cgraph * graph, int n, bool expect_fast, int n_out, int layers, int rows_max, const char * module);

// The last QSA layer attends for the n_out output rows only, the other layers for all n; one row is never on the fast shape.
// A layer of at most rows_max queries reads its keys through the row list, the others through a gather.
int test_vk_qwen4_indexer_shape(ggml_cgraph * graph, int n, bool expect_fast, int n_out, int layers, int rows_max, const char * module) {
#ifdef GGML_BACKEND_DL
    dl_handle_ptr handle { dl_load_library(module) };
    if (!handle) {
        std::fprintf(stderr, "cannot load test module %s: %s\n", module, dl_error());
        return 1;
    }
    auto shape = reinterpret_cast<decltype(&ggml_vk_test_indexer_fast_shape)>(
            dl_get_sym(handle.get(), "ggml_vk_test_indexer_fast_shape"));
    auto order = reinterpret_cast<order_fn>(dl_get_sym(handle.get(), "ggml_vk_test_order_graph"));
    auto select_mask = reinterpret_cast<decltype(&ggml_vk_test_select_mask)>(
            dl_get_sym(handle.get(), "ggml_vk_test_select_mask"));
    if (!shape || !order || !select_mask) {
        std::fprintf(stderr, "missing indexer, ordering, or select-mask test hook in %s\n", module);
        return 1;
    }
#else
    GGML_UNUSED(module);
    auto shape = ggml_vk_test_indexer_fast_shape;
    auto order = ggml_vk_test_order_graph;
    auto select_mask = ggml_vk_test_select_mask;
#endif
    // Apply the production graph ordering before testing adjacency. Nothing is allocated or executed.
    ggml_backend_graph_optimize_params params { [](void *, ggml_tensor * t, ggml_tensor * until) {
        GGML_ASSERT(t && until);
    }, nullptr };
    order(graph, true, &params);

    int indexers = 0, masks = 0, matched = 0, enabled_by_size = 0;
    bool shapes_ok = true;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * node = ggml_graph_node(graph, i);
        indexers += node->op == GGML_OP_LIGHTNING_INDEXER;
        if (node->op != GGML_OP_TOP_K_MASK) {
            continue;
        }
        const auto * score = node->src[2];
        const auto * top_k = node->src[1];
        if (!score || score->op != GGML_OP_LIGHTNING_INDEXER || top_k->op != GGML_OP_TOP_K || top_k->src[0] != score) {
            std::fprintf(stderr, "N=%d %s: expected LIGHTNING_INDEXER -> TOP_K -> TOP_K_MASK\n", n, ggml_get_name(node));
            return 1;
        }
        const bool last = masks == layers - 1;
        const int n_q = last ? n_out : n;
        const bool rows_route = n_q <= rows_max;
        if ((score->src[4] != nullptr) != rows_route) {
            std::fprintf(stderr, "N=%d %s: %d queries expected the %s route\n", n, ggml_get_name(node), n_q, rows_route ? "rows" : "gather");
            return 1;
        }
        shapes_ok &= check_indexer_shape(score, n_q, expect_fast && !last, rows_route, masks == 0 || last, shape);
        ++masks;
        bool profitable = false;
        if (i > 0 && select_mask(graph, i - 1, &profitable)) {
            ++matched;
            enabled_by_size += profitable;
        } else {
            print_range("unmatched TOP_K_MASK after Vulkan ordering", ggml_graph_nodes(graph), std::max(0, i - 2), i);
        }
    }
    const int expected_by_size = (n >= 512 ? layers - 1 : 0) + (n_out >= 512 ? 1 : 0);
    const bool pass = shapes_ok && indexers == layers && masks == layers && matched == layers && enabled_by_size == expected_by_size;
    std::printf("N=%d indexers=%d masks=%d select-mask pairs=%d/%d enabled by size=%d/%d: %s\n",
                n, indexers, masks, matched, layers, enabled_by_size, expected_by_size, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

int test_vk_qwen4_hc_gemm(ggml_cgraph * graph, int n_tokens, const char * module) {
#ifdef GGML_BACKEND_DL
    dl_handle_ptr handle { dl_load_library(module) };
    auto shape = handle ? reinterpret_cast<hc_shape_fn>(dl_get_sym(handle.get(), "ggml_vk_test_hc_gemm_shape")) : nullptr;
    auto producer = handle ? reinterpret_cast<hc_producer_fn>(dl_get_sym(handle.get(), "ggml_vk_test_hc_producer_down")) : nullptr;
    auto census = handle ? reinterpret_cast<decltype(&ggml_vk_test_hc_norm_census)>(
                                dl_get_sym(handle.get(), "ggml_vk_test_hc_norm_census")) : nullptr;
    if (!shape || !producer || !census) {
        std::fprintf(stderr, "cannot load HC GEMM, producer, or layout census test hook from %s: %s\n", module, dl_error());
        return 1;
    }
#else
    GGML_UNUSED(module);
    auto shape = ggml_vk_test_hc_gemm_shape;
    auto producer = ggml_vk_test_hc_producer_down;
    auto census = ggml_vk_test_hc_norm_census;
#endif
    ggml_vk_hc_norm_census c{};
    if (!census(graph, &c)) {
        std::fprintf(stderr, "N=%d failed to run the single-domain HC layout fixture\n", n_tokens);
        return 1;
    }
    // The census has already applied the production optimizer; check the resulting graph,
    // not a second reordering. The cropped site must not count in either test.
    const int structural = check_hc_gemms(graph, n_tokens, shape, producer);
    const int qualified = c.plain + c.post + c.moe;
    const int rejected = c.producer_veto + c.side_veto + c.up_veto + c.joint_veto;
    const bool pass = qualified >= 41 && qualified + rejected == 79 && c.overlap_control;
    std::fprintf(stderr,
            "N=%d NORM_F16 planned plain=%d post=%d moe=%d total=%d/79; veto producer=%d Q8-side=%d "
            "up/PRE=%d joint=%d; forced PRE/x overlap veto=%d. Single-domain gallocr layout, "
            "4-byte binding alignment, 1 GiB chunks; no GPU execution: %s\n",
            n_tokens, c.plain, c.post, c.moe, qualified, c.producer_veto, c.side_veto, c.up_veto,
            c.joint_veto, int(c.overlap_control), pass ? "PASS" : "FAIL");
    // The shared expert is built after the routed MoE, so it sits between the routed ADD chain and the shared ADD: no
    // pair matches the post-defer or shared-gate fold. The synthetic fold cases prove the fusions where the pattern exists.
    bool pairs_ok = true;
    for (const int bindings : {13, 12}) {
        const auto & p = bindings == 13 ? c.bindings13 : c.bindings12;
        const bool ok = p.wide_pairs == 39 && p.cropped_pairs == 1 && p.gate_adjacent == 39 && p.split_add_chains == 0 &&
                        p.defer_post == 0 && p.shared_gate == 0 && p.both == 0 && p.bare_both == 0 && p.gate_fallback == 0 &&
                        p.q8 == 0;
        std::fprintf(stderr, "N=%d layout=%d DEFER_POST=%d SHARED_GATE=%d joint=%d (bare=%d), declined gates=%d "
                "Q8 G2=%d; wide pairs=%d adjacent gates=%d interrupted ADD chains=%d cropped=%d: %s\n",
                n_tokens, bindings, p.defer_post, p.shared_gate, p.both, p.bare_both, p.gate_fallback, p.q8,
                p.wide_pairs, p.gate_adjacent, p.split_add_chains, p.cropped_pairs, ok ? "PASS" : "FAIL");
        pairs_ok &= ok;
    }
    return structural || !pass || !pairs_ok;
}

int test_vk_alloc_dep_nodes(ggml_cgraph * graph, const char * label, const char * module, std::vector<ggml_op> & order);

namespace {

using dep_map = std::map<const ggml_tensor *, std::vector<const ggml_tensor *>>;

// the scheduler adds one dependency node per GGML_MAX_SRC tensors kept until the same node
int count_dep_nodes(const dep_map & deps) {
    int n = 0;
    for (const auto & [until, keep] : deps) {
        n += int((keep.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC);
    }
    return n;
}

void print_deps(const char * label, const dep_map & deps) {
    for (const auto & [until, keep] : deps) {
        for (const ggml_tensor * t : keep) {
            std::fprintf(stderr, "  %s: keep '%s' until %s '%s' (rows %" PRId64 ")\n", label, ggml_get_name(t),
                         ggml_op_desc(until), ggml_get_name(until), until->ne[1]);
        }
    }
}

}

// Order the graph with the Vulkan graph_optimize, return the ordered ops and count the dependency nodes its allocator
// callbacks make the scheduler add. The node order is restored afterwards.
int test_vk_alloc_dep_nodes(ggml_cgraph * graph, const char * label, const char * module, std::vector<ggml_op> & order) {
#ifdef GGML_BACKEND_DL
    dl_handle_ptr handle { dl_load_library(module) };
    auto optimize = handle ? reinterpret_cast<order_fn>(dl_get_sym(handle.get(), "ggml_vk_test_order_graph")) : nullptr;
    if (!optimize) {
        std::fprintf(stderr, "cannot load test ordering entry point from %s: %s\n", module, dl_error());
        return -1;
    }
#else
    GGML_UNUSED(module);
    auto optimize = ggml_vk_test_order_graph;
#endif
    const int n = ggml_graph_n_nodes(graph);
    auto * nodes = ggml_graph_nodes(graph);
    const std::vector<ggml_tensor *> original(nodes, nodes + n);
    dep_map deps;
    auto capture = [](void * log, ggml_tensor * t, ggml_tensor * until) {
        auto & keep = (*static_cast<dep_map *>(log))[until];
        if (std::find(keep.begin(), keep.end(), t) == keep.end()) {
            keep.push_back(t);
        }
    };
    ggml_backend_graph_optimize_params params { capture, &deps };
    optimize(graph, true, &params);
    order.clear();
    for (int i = 0; i < n; ++i) {
        order.push_back(nodes[i]->op);
    }
    std::copy(original.begin(), original.end(), nodes);
    const int dep_nodes = count_dep_nodes(deps);
    std::fprintf(stderr, "%s: nodes=%d kept tensors until %zu nodes, dependency nodes=%d\n", label, n, deps.size(), dep_nodes);
    print_deps(label, deps);
    return dep_nodes;
}
