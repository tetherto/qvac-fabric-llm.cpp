#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-vulkan/ggml-vulkan-moe-tail-test.h"
#include "vk-order-fa-fixture.h"
#include "vk-order-loop-fixture.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

#ifdef GGML_BACKEND_DL
#include "ggml-backend-dl.h"
#endif

namespace {
constexpr int experts = 128, used = 8, embd = 2304, ff = 1152, reserve_tokens = 2048;
constexpr std::array<int, 6> test_token_counts = { 1, 3, 8, 17, 51, 64 };
constexpr std::array<bool, 2> scale_variants = { true, false };
constexpr float beta = 4.0f, linear_beta = 25.0f, router_scale = 8.0f, router_eps = 1e-20f;
constexpr size_t capacity = 256;
constexpr int few_limit = 8, tiled_min = 64, quant_fold_min = 64, f16_fold_min = 9;
constexpr size_t scaled_block_size = 13, unscaled_block_size = 12;

struct fixture {
    ggml_context * ctx = ggml_init({ capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false), nullptr, true });
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, capacity, false);
    const int tokens;
    ggml_tensor * ids, * gate_mm, * down_mm, * gate, * up, * situ, * weighted;
    ggml_tensor * gate_scale = nullptr;
    std::unordered_map<const ggml_tensor *, int> original;
    order_loop_nodes loop;
    order_fa_nodes fa;
    std::vector<std::pair<int, int>> pins;
    std::vector<int> marks;

    ggml_tensor * router(ggml_tensor * input) {
        auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd, experts);
        auto * logits = ggml_mul_mat(ctx, w, input);
        ggml_prec_set_acc(logits, GGML_PREC_F32);
        ggml_prec_set_src(logits, GGML_PREC_F32, 1);
        auto * probs = ggml_sigmoid(ctx, logits);
        auto * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, experts);
        ids = ggml_argsort_top_k(ctx, ggml_add(ctx, probs, bias), used);
        auto * weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, experts, tokens), ids);
        weights = ggml_reshape_2d(ctx, weights, used, tokens);
        weights = ggml_div(ctx, weights, ggml_scale_bias(ctx, ggml_sum_rows(ctx, weights), 1.0f, router_eps));
        weights = ggml_scale(ctx, ggml_reshape_3d(ctx, weights, 1, used, tokens), router_scale);
        ggml_build_forward_expand(graph, weights);
        return weights;
    }

    ggml_tensor * projection(ggml_tensor * input, int rows, ggml_tensor *& mm, const char * name, bool scaled) {
        auto * bank = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, input->ne[0], rows, experts);
        mm = ggml_set_name(ggml_mul_mat_id(ctx, bank, input, ids), name);
        ggml_prec_set_acc(mm, GGML_PREC_BF16);
        if (!scaled) {
            return mm;
        }
        auto * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, experts);
        scale = ggml_reshape_3d(ctx, scale, 1, experts, 1);
        scale = ggml_repeat_4d(ctx, scale, 1, experts, tokens, 1);
        ggml_format_name(scale, "%s.scale.repeat", name);
        scale = ggml_get_rows(ctx, scale, ids);
        ggml_format_name(scale, "%s.scale.rows", name);
        return ggml_mul(ctx, mm, scale);
    }

    ggml_tensor * softcap(ggml_tensor * x, float cap) {
        return ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f / cap)), cap);
    }

    using slot_views = std::array<ggml_tensor *, used>;

    void build_slot_views(slot_views & slots) {
        for (int i = 0; i < used; ++i) {
            slots[i] = ggml_view_2d(ctx, weighted, embd, tokens, weighted->nb[2], i * weighted->nb[1]);
            ggml_build_forward_expand(graph, slots[i]);
        }
    }

    ggml_tensor * add_slots(const slot_views & slots) {
        auto * sum = slots[0];
        for (int i = 1; i < used; ++i) {
            sum = ggml_add(ctx, sum, slots[i]);
            ggml_build_forward_expand(graph, sum);
        }
        return sum;
    }

    ggml_tensor * sum_slots() {
        ggml_build_forward_expand(graph, weighted);
        slot_views slots;
        build_slot_views(slots);
        return add_slots(slots);
    }

    // Leaves can be pin sources too. Creation order identifies them without relying on names.
    void index_build_tensors() {
        int id = 0;
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            original.emplace(t, id++);
        }
    }

    fixture(int tokens, bool scaled, int kv = order_fa_full_cache, ggml_type kv_type = GGML_TYPE_Q8_0) : tokens(tokens) {
        auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd, tokens);
        auto * weights = router(input);
        auto * x = ggml_reshape_3d(ctx, input, embd, 1, tokens);
        auto * merged = projection(x, 2 * ff, gate_mm, "gate_up", scaled);
        gate_scale = scaled ? merged->src[1] : nullptr;
        gate = ggml_view_3d(ctx, merged, ff, used, tokens, merged->nb[1], merged->nb[2], 0);
        up   = ggml_view_3d(ctx, merged, ff, used, tokens, merged->nb[1], merged->nb[2], ff * merged->nb[0]);
        auto * act = ggml_mul(ctx, softcap(gate, beta), ggml_sigmoid(ctx, gate));
        situ = ggml_mul(ctx, act, softcap(up, linear_beta));
        auto * down = projection(situ, embd, down_mm, "down", true);
        weighted = ggml_mul(ctx, down, weights);
        loop = build_order_loop(ctx, graph, tokens, sum_slots());
        fa = build_order_fa(ctx, graph, tokens, loop.out, kv, kv_type);
        index_build_tensors();
    }

    ~fixture() { ggml_free(ctx); }

    static void record_dep(void * user, ggml_tensor * input, ggml_tensor * until) {
        auto & f = *static_cast<fixture *>(user);
        f.pins.emplace_back(f.original.at(input), f.original.at(until));
    }

    bool pinned(const ggml_tensor * input, const ggml_tensor * until) const {
        return std::find(pins.begin(), pins.end(), std::make_pair(original.at(input), original.at(until))) != pins.end();
    }

    void collect_marks(const ggml_cgraph & copy, const std::array<bool, capacity> & keep) {
        for (int i = 0; i < copy.n_nodes; ++i) {
            if (keep[i]) {
                marks.push_back(original.at(copy.nodes[i]));
            }
        }
    }

    void record_marks(const ggml_vk_order_test_device & d) {
        ggml_cgraph copy = *graph;
        std::vector<ggml_tensor *> nodes(graph->nodes, graph->nodes + graph->n_nodes);
        copy.nodes = nodes.data();
        std::array<bool, capacity> keep {};
        d.mark_mmid(vk_context(d), &copy, keep.data());
        collect_marks(copy, keep);
    }

    void bind_tensors(ggml_backend_buffer_t buffer) {
        constexpr uintptr_t alignment = 256;
        constexpr uintptr_t first_address = 0x10000;
        uintptr_t address = first_address;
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

    static const ggml_backend_vk_context * vk_context(const ggml_vk_order_test_device & d) {
        return static_cast<const ggml_backend_vk_context *>(d.backend->context);
    }

    int index_of(const ggml_tensor * node) const {
        const auto end = graph->nodes + graph->n_nodes;
        const auto it = std::find(graph->nodes, end, node);
        GGML_ASSERT(it != end);
        return int(it - graph->nodes);
    }

    void optimize(const ggml_vk_order_test_device & d) {
        record_marks(d);
        ggml_backend_graph_optimize_params params { record_dep, this };
        d.backend->iface.graph_optimize(d.backend, graph, &params);
        bind_tensors(d.buffer);
    }

    bool check_mmid(const ggml_vk_order_test_device & d, bool fuse) const {
        const int dn = index_of(down_mm);
        const bool match = d.mmid(vk_context(d), graph, index_of(gate_mm));
        const bool kept = marks.size() == (gate_scale ? scaled_block_size : unscaled_block_size) &&
                          marks.front() == original.at(gate_mm) && marks.back() == original.at(situ);
        const bool deps = pinned(gate, situ) && pinned(up, situ) && pinned(ids, situ) == fuse &&
                          pinned(gate_mm->src[0], situ) == fuse && pinned(gate_mm->src[1], situ) == fuse &&
                          (!gate_scale || pinned(gate_scale, situ) == fuse);
        const bool down = !d.mmid(vk_context(d), graph, dn) && dn + 2 < graph->n_nodes &&
                          graph->nodes[dn + 1] == weighted->src[0] && graph->nodes[dn + 2] == weighted;
        std::printf(" MMID=%d marks=%zu deps=%d", match, marks.size(), deps);
        return kept && deps && down && match == (tokens == reserve_tokens);
    }

    bool check_controller(const ggml_vk_order_test_device & d) const {
        const auto * vk = vk_context(d);
        const int c = index_of(loop.concat), m = index_of(loop.mix);
        const bool match = d.controller(vk, graph, c), mix = d.mix(vk, graph, m);
        const bool cur_skip = d.skip_cont(vk, graph, index_of(loop.cur)), msg_skip = d.skip_cont(vk, graph, index_of(loop.msg));
        const bool deps = pinned(loop.cur->src[0]->view_src, loop.out) && pinned(loop.msg->src[0]->view_src, loop.out) &&
                          pinned(loop.mix->src[0], loop.out) && pinned(loop.out->src[1]->src[0]->src[0], loop.out);
        auto cut = ggml_graph_view(graph, 0, index_of(loop.out) + 1);
        const bool cut_ok = !d.controller(vk, &cut, c) && !d.skip_cont(vk, &cut, index_of(loop.cur)) &&
                            !d.skip_cont(vk, &cut, index_of(loop.msg));
        std::printf(" ctrl=%d mix=%d CONT=%d/%d deps=%d", match, mix, cur_skip, msg_skip, deps);
        return match == (tokens <= few_limit || (d.tiled && tokens >= tiled_min)) && (match || mix) && deps && cut_ok &&
               cur_skip == match && msg_skip == cur_skip;
    }

    bool check_fold(const ggml_vk_order_test_device & d, bool eligible) const {
        const int mm = index_of(fa.mm);
        const bool match = d.fold(vk_context(d), graph, mm);
        const bool deps = pinned(fa.weight, fa.fa) && pinned(fa.rows, fa.fa);
        std::printf(" FA=%d deps=%d", match, deps);
        return match == eligible && deps;
    }

    bool check_fold_bindings(const ggml_vk_order_test_device & d) const {
        const auto * vk = vk_context(d);
        const int mm = index_of(fa.mm);
        const bool eligible = d.fold(vk, graph, mm);
        void * weight = fa.weight->data;
        fa.weight->data = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(weight) + sizeof(float));
        const bool misaligned = d.fold(vk, graph, mm);
        fa.weight->data = weight;
        void * output = fa.fa->data;
        fa.fa->data = fa.rows->data;
        const bool clobbered = d.fold(vk, graph, mm);
        fa.fa->data = output;
        return eligible && !misaligned && !clobbered;
    }

    bool check(const ggml_vk_order_test_device & d, bool fuse, bool fold) const {
        std::printf("%s %s T=%d:", fuse ? "fuse" : "materialize", gate_scale ? "scaled" : "unscaled", tokens);
        bool ok = check_mmid(d, fuse);
        ok &= check_controller(d);
        ok &= check_fold(d, fold);
        std::puts(ok ? "" : " FAIL");
        return ok;
    }
};

bool compare_node_order(const fixture & reserve, const fixture & f) {
    for (int i = 0; i < f.graph->n_nodes; ++i) {
        auto * want = reserve.graph->nodes[i], * got = f.graph->nodes[i];
        if (reserve.original.at(want) != f.original.at(got) || want->op != got->op) {
            std::printf("  order[%d]: reserve %s/%s, T=%d %s/%s\n", i, want->name, ggml_op_desc(want),
                        f.tokens, got->name, ggml_op_desc(got));
            return false;
        }
    }
    return true;
}

bool same_order(const fixture & reserve, const fixture & f) {
    if (reserve.graph->n_nodes != f.graph->n_nodes) {
        std::printf("  node count: reserve %d, T=%d has %d\n", reserve.graph->n_nodes, f.tokens, f.graph->n_nodes);
        return false;
    }
    return compare_node_order(reserve, f);
}

bool compare_plan(const fixture & reference, const fixture & f) {
    const bool order = same_order(reference, f);
    if (reference.pins != f.pins || reference.marks != f.marks) {
        std::printf("  T=%d: reserve/actual deps=%zu/%zu, marks=%zu/%zu\n", f.tokens,
                    reference.pins.size(), f.pins.size(), reference.marks.size(), f.marks.size());
        return false;
    }
    return order;
}

struct device_pair {
    const ggml_vk_order_test_device & fuse;
    const ggml_vk_order_test_device & materialize;
};

struct plan_pair {
    fixture f, m;

    plan_pair(device_pair d, int tokens, bool scaled) : f(tokens, scaled), m(tokens, scaled) {
        f.optimize(d.fuse);
        m.optimize(d.materialize);
    }

    bool check(device_pair d) const {
        const bool fold = f.tokens >= quant_fold_min;
        bool ok = f.check(d.fuse, true, fold);
        ok &= m.check(d.materialize, false, fold);
        return same_order(f, m) && f.marks == m.marks && ok;
    }
};

bool compare_token_counts(device_pair d, bool scaled, const plan_pair & reserve) {
    bool ok = true;
    for (int tokens : test_token_counts) {
        plan_pair current(d, tokens, scaled);
        ok &= current.check(d);
        ok &= compare_plan(reserve.f, current.f);
        ok &= compare_plan(reserve.m, current.m);
    }
    return ok;
}

bool check_token_counts(device_pair d, bool scaled) {
    plan_pair reserve(d, reserve_tokens, scaled);
    const bool reserve_ok = reserve.check(d);
    return compare_token_counts(d, scaled, reserve) && reserve_ok;
}

bool check_scale_variants(device_pair d) {
    bool ok = true;
    for (bool scaled : scale_variants) {
        ok &= check_token_counts(d, scaled);
    }
    return ok;
}

bool check_fold_boundary(const ggml_vk_order_test_device & d, int tokens, int kv, ggml_type type, bool eligible) {
    fixture f(tokens, true, kv, type);
    f.optimize(d);
    return f.check(d, true, eligible);
}

void print_fa_gate_miss(ggml_tensor * const * start, ggml_tensor * const * end) {
    std::fprintf(stderr, "interleaved FA gate: expected FA/flat/sigmoid/mul/projection, got");
    for (auto it = start; it != end; ++it) {
        std::fprintf(stderr, " %s", ggml_op_name((*it)->op));
    }
    std::fputc('\n', stderr);
}

bool check_interleaved_fa_gate(const ggml_vk_order_test_device & d) {
    constexpr int width = 64, tokens = 8;
    auto * ctx = ggml_init({ capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false), nullptr, true });
    auto * graph = ggml_new_graph_custom(ctx, capacity, false);
    auto matrix = [&](ggml_type type, int cols) { return ggml_new_tensor_2d(ctx, type, width, cols); };
    auto * q = ggml_scale(ctx, matrix(GGML_TYPE_F32, tokens), 0.5f);
    auto * fa = ggml_flash_attn_ext(ctx, q, matrix(GGML_TYPE_F16, tokens), matrix(GGML_TYPE_F16, tokens), nullptr, 1.0f, 0.0f, 0.0f);
    auto * flat = ggml_reshape_2d(ctx, fa, width, tokens);
    ggml_build_forward_expand(graph, flat);
    auto * sig = ggml_sigmoid(ctx, matrix(GGML_TYPE_F32, tokens));
    auto * mul = ggml_mul(ctx, flat, sig);
    auto * mm = ggml_mul_mat(ctx, matrix(GGML_TYPE_Q8_0, width), mul);
    // The post-convolution concat visits its history view before the gate branch.
    auto * history = matrix(GGML_TYPE_F32, tokens);
    auto * past = ggml_view_2d(ctx, history, width, 1, history->nb[1], 0);
    ggml_build_forward_expand(graph, ggml_concat(ctx, past, mm, 1));
    auto * norm = ggml_rms_norm(ctx, q, 1e-6f);
    ggml_build_forward_expand(graph, ggml_add(ctx, mm, norm));

    ggml_backend_graph_optimize_params params {};
    d.backend->iface.graph_optimize(d.backend, graph, &params);
    const std::array<ggml_tensor *, 5> block = { fa, flat, sig, mul, mm };
    auto end = graph->nodes + graph->n_nodes;
    auto start = std::find(graph->nodes, end, fa);
    auto count = std::min<size_t>(end - start, block.size());
    const bool ok = count == block.size() && std::equal(block.begin(), block.end(), start);
    if (!ok) {
        print_fa_gate_miss(start, start + count);
    }
    ggml_free(ctx);
    return ok;
}

int test_order(const ggml_vk_order_test_device & fuse, const ggml_vk_order_test_device & materialize) {
    constexpr int unsupported_kv = 1001;
    fixture fold_bindings(quant_fold_min, true);
    fold_bindings.optimize(fuse);
    bool ok = check_scale_variants({ fuse, materialize });
    ok &= check_interleaved_fa_gate(fuse);
    fuse.cover_check(true, nullptr);
    ok &= check_interleaved_fa_gate(fuse);
    fuse.cover_check(false, nullptr);
    ok &= fold_bindings.check_fold_bindings(fuse);
    ok &= check_fold_boundary(fuse, quant_fold_min, unsupported_kv, GGML_TYPE_Q8_0, false);
    ok &= check_fold_boundary(fuse, quant_fold_min - 1, order_fa_full_cache, GGML_TYPE_Q8_0, false);
    ok &= check_fold_boundary(fuse, f16_fold_min - 1, order_fa_full_cache, GGML_TYPE_F16, false);
    ok &= check_fold_boundary(fuse, f16_fold_min, order_fa_full_cache, GGML_TYPE_F16, true);
    std::puts(ok ? "Vulkan graph order: PASS" : "Vulkan graph order: FAIL");
    return ok ? 0 : 1;
}

constexpr int qkv_jobs = 3, job_nodes = 14;

struct visit_fixture {
    struct branch { order_loop_nodes ctrl; ggml_tensor * mul, * proj; };
    using pin = std::pair<ggml_tensor *, ggml_tensor *>;
    ggml_context * ctx = ggml_init({ capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false), nullptr, true });
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, capacity, false);
    std::array<branch, qkv_jobs> jobs{};
    std::vector<ggml_tensor *> original;
    std::vector<pin> pins;
    const int count;

    static constexpr int taps = 4;

    // Full-attention visits weigh each tap per token as well, which puts about twice as many nodes between controllers.
    ggml_tensor * add_dynamic_taps(ggml_tensor * x, ggml_tensor * conv, int t) {
        const auto n = conv->ne[0];
        for (int k = 0; k < taps; ++k) {
            auto * tap = ggml_cont(ctx, ggml_transpose(ctx, ggml_view_2d(ctx, x, t, n, x->nb[1], k * x->nb[0])));
            conv = ggml_add(ctx, conv, ggml_mul(ctx, tap, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, t)));
        }
        return conv;
    }

    void expand_conv(ggml_tensor * proj, int t, bool dynamic) {
        const auto n = proj->ne[0];
        auto * past = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, taps - 1, n);
        auto * x = ggml_concat(ctx, past, ggml_transpose(ctx, ggml_reshape_3d(ctx, proj, n, t, 1)), 0);
        auto * last = ggml_view_2d(ctx, x, taps - 1, n, x->nb[1], t * x->nb[0]);
        ggml_build_forward_expand(graph, ggml_cpy(ctx, last, past));
        auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, taps, n);
        auto * conv = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, w), n, t);
        if (dynamic) {
            conv = add_dynamic_taps(x, conv, t);
        }
        ggml_build_forward_expand(graph, ggml_scale(ctx, ggml_add(ctx, proj, conv), 1.0f / std::sqrt(taps + 1.0f)));
    }

    visit_fixture(int t, bool full, bool dependent, bool dynamic) : count(dependent ? 2 : qkv_jobs) {
        constexpr int message_rows = 4;
        constexpr float norm_eps = 1e-6f;
        auto * shared = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd, t);
        auto * rows = full ? order_loop_attention_rows(ctx, shared, t) : nullptr;
        auto * msgs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, embd, message_rows, t);
        auto * gamma = full ? nullptr : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, embd);
        for (int j = 0; j < count; ++j) {
            auto * cur = dependent && j ? jobs[0].mul : full ? order_loop_cont_row(ctx, rows, j) : shared;
            auto & b = jobs[j];
            b.ctrl = order_loop_controller(ctx, cur, order_loop_cont_row(ctx, msgs, j));
            auto * w = full ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, embd) : gamma;
            b.mul = ggml_mul(ctx, ggml_rms_norm(ctx, b.ctrl.out, norm_eps), w);
            b.proj = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd, embd), b.mul);
            expand_conv(b.proj, t, dynamic);
        }
        original.assign(graph->nodes, graph->nodes + graph->n_nodes);
    }

    ~visit_fixture() { ggml_free(ctx); }

    static void record_dep(void * user, ggml_tensor * src, ggml_tensor * until) {
        static_cast<visit_fixture *>(user)->pins.emplace_back(src, until);
    }

    int index(ggml_tensor * node) const {
        return int(std::find(graph->nodes, graph->nodes + graph->n_nodes, node) - graph->nodes);
    }

    bool pinned(ggml_tensor * src) const {
        return std::find(pins.begin(), pins.end(), pin{ src, jobs[count - 1].mul }) != pins.end();
    }

    bool check_job(int j, bool clustered) const {
        const auto & b = jobs[j];
        const int first = index(jobs[0].ctrl.concat), head = index(b.ctrl.concat);
        auto * gate = b.ctrl.mix->src[0]->src[1];
        if (!clustered) {
            return !pinned(gate) && (j == 0 || index(jobs[j - 1].proj) < head);
        }
        auto built = std::find(original.begin(), original.end(), b.ctrl.concat);
        if (head != first + job_nodes*j || index(b.mul) != head + job_nodes - 1 ||
            !std::is_permutation(built, built + job_nodes, graph->nodes + head) ||
            !pinned(gate) || !pinned(b.mul->src[1]) || index(b.proj) < first + job_nodes*count) {
            return false;
        }
        for (auto * reshape : { b.ctrl.concat->src[0], b.ctrl.concat->src[1] }) {
            auto * row = reshape->src[0];
            if (index(reshape) >= first || !pinned(reshape) ||
                (row->op == GGML_OP_CONT && (index(row) >= first || index(row->src[0]) >= first || !pinned(row->src[0]->view_src)))) {
                return false;
            }
        }
        return true;
    }

    std::vector<int> order() const {
        std::vector<int> ids;
        for (int k = 0; k < graph->n_nodes; ++k) {
            ids.push_back(int(std::find(original.begin(), original.end(), graph->nodes[k]) - original.begin()));
        }
        return ids;
    }

    // leafs can be pin sources, so tensors are numbered in creation order, which matches across token counts
    std::unordered_map<const ggml_tensor *, int> creation_ids() const {
        std::unordered_map<const ggml_tensor *, int> id;
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            id.emplace(t, int(id.size()));
        }
        return id;
    }

    std::vector<std::pair<int, int>> pin_ids() const {
        const auto id = creation_ids();
        std::vector<std::pair<int, int>> out;
        for (const auto & p : pins) {
            out.emplace_back(id.at(p.first), id.at(p.second));
        }
        return out;
    }

    bool optimize(const ggml_vk_order_test_device & d, bool clustered) {
        ggml_backend_graph_optimize_params params { record_dep, this };
        d.backend->iface.graph_optimize(d.backend, graph, &params);
        bool ok = true;
        for (int j = 0; j < count; ++j) {
            ok &= check_job(j, clustered);
            std::printf(" %d", index(jobs[j].ctrl.concat));
        }
        return ok;
    }
};

bool check_visit_orders(const ggml_vk_order_test_device & d, bool enabled, bool full, bool dependent, bool dynamic) {
    const bool clustered = enabled && !dependent;
    visit_fixture reserve(reserve_tokens, full, dependent, dynamic);
    std::printf("%s%s %s T=%d:", full ? "full" : "SWA", dynamic ? " dynamic" : "", dependent ? "dependent" : "independent", reserve_tokens);
    bool ok = reserve.optimize(d, clustered);
    const auto expected = reserve.order();
    const auto expected_pins = reserve.pin_ids();
    std::puts(ok ? "" : " FAIL");
    for (int t : test_token_counts) {
        visit_fixture f(t, full, dependent, dynamic);
        std::printf(" T=%d:", t);
        const bool same_order = f.optimize(d, clustered) && f.order() == expected;
        const bool same_pins = f.pin_ids() == expected_pins;
        std::printf(" pins %zu/%zu%s", f.pins.size(), expected_pins.size(), same_pins ? "" : " PIN_MISMATCH");
        const bool match = same_order && same_pins;
        std::puts(match ? "" : " FAIL");
        ok &= match;
    }
    return ok;
}

template<bool enabled>
int test_jobs_order(const ggml_vk_order_test_device & d, const ggml_vk_order_test_device &) {
    bool ok = check_visit_orders(d, enabled, false, false, false);
    ok &= check_visit_orders(d, enabled, true, false, false);
    ok &= check_visit_orders(d, enabled, true, false, true);
    ok &= check_visit_orders(d, enabled, true, true, false);
    return ok ? 0 : 1;
}
} // namespace

int main(int argc, char ** argv) {
    auto test = test_order;
    if (argc == 3) {
        GGML_ASSERT(std::strcmp(argv[2], "jobs-0") == 0 || std::strcmp(argv[2], "jobs-1") == 0);
        test = std::strcmp(argv[2], "jobs-1") == 0 ? test_jobs_order<true> : test_jobs_order<false>;
    }
#ifdef GGML_BACKEND_DL
    GGML_ASSERT(argc == 2 || argc == 3);
    dl_handle_ptr module { dl_load_library(argv[1]) };
    auto with_device = module ? reinterpret_cast<decltype(&ggml_vk_with_order_test_devices)>(
                                    dl_get_sym(module.get(), "ggml_vk_with_order_test_devices")) : nullptr;
    if (!with_device) {
        std::fprintf(stderr, "cannot load graph-order test entry point from %s: %s\n", argv[1], dl_error());
        return 1;
    }
    return with_device(test);
#else
    return ggml_vk_with_order_test_devices(test);
#endif
}
