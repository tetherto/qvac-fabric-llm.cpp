#include "ggml-vulkan/ggml-vulkan-cover-test.h"
#include "ggml-backend-impl.h"

#ifdef GGML_BACKEND_DL
#include "ggml-backend-dl.h"
#endif

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <set>
#include <unordered_map>
#include <unordered_set>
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
    const bool ok = trios >= 78 && lost == 0 && unpinned == 0 && packed == 79 && mixers == packed && stable;
    std::fprintf(stderr, "kv=%d nodes=%d off pairs=%d trios(off/on)=%d/%d lost=%d unpinned=%d HC_ACT packed=%d/%d stable=%d: %s\n",
            kv, n, pairs, trios, on_trios, lost, unpinned, packed, mixers, int(stable), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

void print_layout(const char * label, const ggml_tensor * t) {
    std::printf("  %s: %s %s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] nb(bytes)=[%zu,%zu,%zu,%zu]\n",
            label, ggml_op_name(t->op), ggml_type_name(t->type), t->ne[0], t->ne[1], t->ne[2], t->ne[3],
            t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
}
} // namespace

int test_vk_qwen4_order(ggml_cgraph * graph, int kv, const char * module);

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

static bool check_indexer_shape(const ggml_tensor * score, int n, bool expect_fast, bool first,
                                decltype(&ggml_vk_test_indexer_fast_shape) shape) {
    const auto * q = score->src[0];
    const auto * k = score->src[1];
    const bool model_qk = q->ne[0] == 128 && q->ne[1] == 4 && k->type == GGML_TYPE_F32;
    const bool n_tile = q->ne[2] >= 64 && q->ne[2] % 32 == 0;
    const bool p_tile = k->ne[2] % 64 == 0;
    const bool stride16 = ((q->nb[1] | q->nb[2] | q->nb[3] | k->nb[2] | k->nb[3]) % 16) == 0;
    const bool w46_static = model_qk && n_tile && p_tile && stride16;
    const bool eligible = shape(score);
    const bool gathered = k->op == GGML_OP_RESHAPE && k->src[0]->op == GGML_OP_GET_ROWS;
    const bool pass = gathered && model_qk && q->ne[2] == n && eligible == expect_fast;
    if (!first && pass) {
        return true;
    }
    std::printf("  %s\n", ggml_get_name(score));
    print_layout("q", q);
    print_layout("k", k);
    print_layout("weights", score->src[2]);
    print_layout("mask", score->src[3]);
    print_layout("dst", score);
    std::printf("  K via GET_ROWS=%d; W46 static=%s (plain=1 F32K/D128/H4=%d N_tile=%d P_tile=%d strides16=%d); "
                "W46 absolute Q/K binding offsets=unknown; device/pipeline=unknown; fast_shape=%d expected=%d: %s\n",
            gathered, w46_static ? "pass" : "fail", model_qk, n_tile, p_tile, stride16, eligible, expect_fast,
            pass ? "PASS" : "FAIL");
    return pass;
}

int test_vk_qwen4_indexer_shape(ggml_cgraph * graph, int n, bool expect_fast, const char * module);

int test_vk_qwen4_indexer_shape(ggml_cgraph * graph, int n, bool expect_fast, const char * module) {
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

    constexpr int layers = 10;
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
        if (!score || score->op != GGML_OP_LIGHTNING_INDEXER || score->src[4] ||
            top_k->op != GGML_OP_TOP_K || top_k->src[0] != score) {
            std::fprintf(stderr, "N=%d %s: expected plain LIGHTNING_INDEXER -> TOP_K -> TOP_K_MASK\n", n, ggml_get_name(node));
            return 1;
        }
        shapes_ok &= check_indexer_shape(score, n, expect_fast, masks == 0, shape);
        ++masks;
        bool profitable = false;
        if (i > 0 && select_mask(graph, i - 1, &profitable)) {
            ++matched;
            enabled_by_size += profitable;
        } else {
            print_range("unmatched TOP_K_MASK after Vulkan ordering", ggml_graph_nodes(graph), std::max(0, i - 2), i);
        }
    }
    const int expected_by_size = n >= 512 ? layers : 0;
    const bool pass = shapes_ok && indexers == layers && masks == layers && matched == layers && enabled_by_size == expected_by_size;
    std::printf("N=%d indexers=%d masks=%d select-mask pairs=%d/%d enabled by size=%d/%d: %s\n",
                n, indexers, masks, matched, layers, enabled_by_size, expected_by_size, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
