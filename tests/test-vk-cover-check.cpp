#include "ggml-backend-impl.h"
#include "ggml-vulkan/ggml-vulkan-cover-test.h"
#include "vk-order-loop-fixture.h"

#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdio>

#ifdef GGML_BACKEND_DL
#include "ggml-backend-dl.h"
#endif

// graph_optimize skips a pattern search where a node's cover bit is clear. With every pattern planted, each search must
// match somewhere and no clear bit may hide a match.
namespace {
constexpr size_t capacity = 256;

enum cover_slot { QSA, SITU, SHORT_CONV, CONTROL_MIX, DEPTH_MIX, L2_CLIP, LOOP_CTRL, COVER_BITS };
constexpr std::array<const char *, COVER_BITS> cover_names = {
    "qsa", "situ", "short_conv", "control_mix", "depth_mix", "l2_clip", "loop_ctrl"
};

struct planted_graph {
    ggml_context * ctx = ggml_init({ capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false), nullptr, true });
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, capacity, false);
    ~planted_graph() { ggml_free(ctx); }
};

ggml_tensor * f32(ggml_context * ctx, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) {
    return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
}

// test_topk_qsa: the block scores gathered per cell, plus the cast mask, into a top-k
void plant_qsa(planted_graph & g) {
    constexpr int64_t blocks = 512, cells = 2048, tokens = 2, width = 1500;
    auto * scores = ggml_cont(g.ctx, ggml_permute(g.ctx, f32(g.ctx, blocks, tokens), 1, 0, 2, 3));
    auto * picked = ggml_get_rows(g.ctx, scores, ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, cells, 1));
    picked = ggml_cont(g.ctx, ggml_permute(g.ctx, picked, 1, 0, 2, 3));
    auto * mask = ggml_cast(g.ctx, ggml_new_tensor_3d(g.ctx, GGML_TYPE_F16, cells, tokens, 1), GGML_TYPE_F32);
    auto * sum = ggml_add(g.ctx, picked, ggml_reshape_3d(g.ctx, mask, cells, tokens, 1));
    ggml_build_forward_expand(g.graph, ggml_top_k(g.ctx, sum, width));
}

// test_situ: softcapped gate times sigmoid gate, times the softcapped up half
void plant_situ(planted_graph & g) {
    constexpr int64_t ff = 1152, used = 8, tokens = 4;
    constexpr float beta = 4.0f, linear_beta = 25.0f;
    auto * gate_up = f32(g.ctx, 2 * ff, used, tokens);
    auto * gate = ggml_view_3d(g.ctx, gate_up, ff, used, tokens, gate_up->nb[1], gate_up->nb[2], 0);
    auto * up = ggml_view_3d(g.ctx, gate_up, ff, used, tokens, gate_up->nb[1], gate_up->nb[2], ff * sizeof(float));
    auto * act = ggml_scale_bias(g.ctx, ggml_tanh(g.ctx, ggml_scale_bias(g.ctx, gate, 1.0f / beta, 0.0f)), beta, 0.0f);
    act = ggml_mul(g.ctx, act, ggml_sigmoid(g.ctx, gate));
    up = ggml_scale_bias(g.ctx, ggml_tanh(g.ctx, ggml_scale_bias(g.ctx, up, 1.0f / linear_beta, 0.0f)), linear_beta, 0.0f);
    ggml_build_forward_expand(g.graph, ggml_mul(g.ctx, act, up));
}

// test_short_conv: (cur + ssm_conv(concat(past, cur^T), w)) * scale
void plant_short_conv(planted_graph & g) {
    constexpr int64_t channels = 1024, width = 4;
    auto * cur = f32(g.ctx, channels, 1);
    auto * x = ggml_concat(g.ctx, f32(g.ctx, width - 1, channels, 1), ggml_transpose(g.ctx, ggml_reshape_3d(g.ctx, cur, channels, 1, 1)), 0);
    auto * conv = ggml_reshape_2d(g.ctx, ggml_ssm_conv(g.ctx, x, f32(g.ctx, width, channels)), channels, 1);
    ggml_build_forward_expand(g.graph, ggml_scale(g.ctx, ggml_add(g.ctx, cur, conv), 1.0f / std::sqrt(5.0f)));
}

// test_l2_clip: L2 norm of the weighted rows, scaled back to the threshold
void plant_l2_clip(planted_graph & g) {
    constexpr int64_t cols = 128, rows = 24, heads = 3;
    constexpr float threshold = 22.6f;
    auto * cur = ggml_mul(g.ctx, ggml_scale(g.ctx, f32(g.ctx, cols, rows, heads), 1.0f), f32(g.ctx, cols, rows));
    ggml_build_forward_expand(g.graph, ggml_scale(g.ctx, ggml_l2_norm(g.ctx, cur, threshold), threshold));
}

// the Inkling loop controller: its attention rows hold a depth mix, the controller a controller mix
void plant_loop_ctrl(planted_graph & g) {
    constexpr int64_t embd = 2304, tokens = 1;
    build_order_loop(g.ctx, g.graph, tokens, f32(g.ctx, embd, tokens));
}

struct planted_pattern {
    const char * name;
    void (*plant)(planted_graph &);
    std::array<cover_slot, 3> slots;
    int n_slots;
};

constexpr std::array<planted_pattern, 5> planted_patterns = { {
    { "qsa", plant_qsa, { QSA }, 1 },
    { "situ", plant_situ, { SITU }, 1 },
    { "short_conv", plant_short_conv, { SHORT_CONV }, 1 },
    { "l2_clip", plant_l2_clip, { L2_CLIP }, 1 },
    { "loop_ctrl", plant_loop_ctrl, { LOOP_CTRL, CONTROL_MIX, DEPTH_MIX }, 3 },
} };

void ignore_dep(void *, ggml_tensor *, ggml_tensor *) {}

ggml_vk_cover_counts optimize_counted(const ggml_vk_cover_test_device & d, planted_graph & g) {
    ggml_backend_graph_optimize_params params { ignore_dep, nullptr };
    ggml_vk_cover_counts counts {};
    d.cover_check(true, nullptr);
    d.backend->iface.graph_optimize(d.backend, g.graph, &params);
    d.cover_check(false, &counts);
    return counts;
}

bool print_counts(const ggml_vk_cover_counts & counts) {
    bool ok = true;
    for (int slot = 0; slot < ggml_vk_cover_counts::slots; ++slot) {
        if (counts.found[slot] == 0 && counts.hidden[slot] == 0) {
            continue;
        }
        const bool known = slot < COVER_BITS;
        std::printf(" %s=%" PRIu64 "/%" PRIu64, known ? cover_names[slot] : "unplanted", counts.found[slot], counts.hidden[slot]);
        ok &= known && counts.hidden[slot] == 0;
    }
    return ok;
}

bool check_pattern(const ggml_vk_cover_test_device & d, const planted_pattern & p) {
    planted_graph g;
    p.plant(g);
    const ggml_vk_cover_counts counts = optimize_counted(d, g);
    std::printf("  %s (found/hidden):", p.name);
    bool ok = print_counts(counts);
    for (int k = 0; k < p.n_slots; ++k) {
        ok &= counts.found[p.slots[k]] > 0;
    }
    std::printf(" %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool check_routed_pair_order(const ggml_vk_cover_test_device & d, int tokens) {
    planted_graph g;
    constexpr int k = 256, m = 256, experts = 2, slots = 2;
    auto * ids = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, slots, tokens);
    auto * x = f32(g.ctx, k, 1, tokens);
    auto projection = [&]() {
        return ggml_mul_mat_id(g.ctx, ggml_new_tensor_3d(g.ctx, GGML_TYPE_Q4_K, k, m, experts), x, ids);
    };
    auto * up = projection(), * gate = projection();
    auto * glu = ggml_swiglu_split(g.ctx, gate, up);
    auto * down = ggml_mul_mat_id(g.ctx, ggml_new_tensor_3d(g.ctx, GGML_TYPE_Q4_K, m, k, experts), glu, ids);
    auto * scale = ggml_scale(g.ctx, f32(g.ctx, 1, slots, tokens), 0.5f);
    auto * out = ggml_mul(g.ctx, down, scale);
    // The first node's lookahead can steal either projection; down's independent scale arrives late.
    ggml_build_forward_expand(g.graph, ggml_sqr(g.ctx, f32(g.ctx, k)));
    ggml_build_forward_expand(g.graph, up);
    ggml_build_forward_expand(g.graph, out);
    ggml_backend_graph_optimize_params params { ignore_dep, nullptr };
    d.backend->iface.graph_optimize(d.backend, g.graph, &params);
    for (int i = 0; i + 4 < ggml_graph_n_nodes(g.graph); ++i) {
        if (ggml_graph_node(g.graph, i) == up && ggml_graph_node(g.graph, i+1) == gate &&
            ggml_graph_node(g.graph, i+2) == glu && ggml_graph_node(g.graph, i+3) == down &&
            ggml_graph_node(g.graph, i+4) == out) {
            std::printf("  routed pair order at %d rows/expert: OK\n", tokens);
            return true;
        }
    }
    std::fprintf(stderr, "routed pair lost adjacency at %d rows/expert\n", tokens);
    return false;
}

// Independent work near the end of the lookahead must not land inside the combine's norm.
bool check_hc_act_order(const ggml_vk_cover_test_device & d, bool competing_mul) {
    planted_graph g;
    constexpr int channels = 2048, streams = 4, pending = 17;
    auto * scaled = ggml_scale(g.ctx, f32(g.ctx, channels + streams), 1.0f / streams);
    auto * low = ggml_silu(g.ctx, ggml_view_1d(g.ctx, scaled, channels, 0));
    auto * inject = ggml_view_1d(g.ctx, scaled, streams, channels * sizeof(float));
    auto * weights = ggml_scale(g.ctx, ggml_sigmoid(g.ctx, inject), 2.0f);
    auto * x = competing_mul ? ggml_mul(g.ctx, low, f32(g.ctx, channels)) : ggml_sqr(g.ctx, low);
    ggml_build_forward_expand(g.graph, x);
    auto * other = f32(g.ctx, channels);
    for (int i = 0; i < pending; ++i) {
        other = ggml_sqr(g.ctx, other);
    }
    ggml_build_forward_expand(g.graph, other);
    auto * post = ggml_dsv4_hc_post(g.ctx, x, f32(g.ctx, channels, streams), weights, nullptr);
    auto * rms = ggml_rms_norm(g.ctx, post, 1e-6f);
    auto * mul = ggml_mul(g.ctx, rms, f32(g.ctx, channels));
    ggml_build_forward_expand(g.graph, mul);
    ggml_backend_graph_optimize_params params { ignore_dep, nullptr };
    d.backend->iface.graph_optimize(d.backend, g.graph, &params);
    if (competing_mul) {
        // SiLU is also the head of a valid UNARY_MUL: the two dispatches cannot both own it.
        for (int i = 1; i < ggml_graph_n_nodes(g.graph); ++i) {
            if (ggml_graph_node(g.graph, i) == x) {
                return ggml_graph_node(g.graph, i - 1) == low;
            }
        }
        return false;
    }
    for (int i = 0; i + 2 < ggml_graph_n_nodes(g.graph); ++i) {
        if (ggml_graph_node(g.graph, i) == post) {
            const auto * next = ggml_graph_node(g.graph, i + 1);
            std::printf("  HC_POST at %d, next: %s\n", i, ggml_op_desc(next));
            return next == rms && ggml_graph_node(g.graph, i + 2) == mul;
        }
    }
    return false;
}

// One overlap with the omitted sigmoid store per case: whether the HC pair analysis may still omit that store.
struct store_case {
    const char * name;
    ggml_tensor * over;
    size_t offset;
    bool omit;
};

// The scheduler binds a node to an input copy that is not in the graph's hash set; such a copy, a graph input and an
// output written later never read the omitted bytes. A tensor read after the store, or an output written before it, may.
bool check_private_store(decltype(&ggml_vk_test_hc_private_store) private_store) {
    planted_graph g;
    constexpr int64_t n = 64;
    constexpr size_t bytes = n * sizeof(float);
    auto * input = f32(g.ctx, n);
    ggml_set_input(input);
    auto * a = ggml_add(g.ctx, input, f32(g.ctx, n));
    auto * early = ggml_scale(g.ctx, a, 2.0f);
    ggml_set_output(early);
    auto * sig = ggml_sigmoid(g.ctx, a);
    auto * late = ggml_scale(g.ctx, ggml_mul(g.ctx, sig, a), 0.5f);
    ggml_set_output(late);
    ggml_build_forward_expand(g.graph, early);
    ggml_build_forward_expand(g.graph, late);
    GGML_ASSERT(ggml_graph_node(g.graph, 0) == a && ggml_graph_node(g.graph, 1) == early &&
                ggml_graph_node(g.graph, 2) == sig && ggml_graph_n_nodes(g.graph) == 5);
    auto * copy = f32(g.ctx, n);
    a->src[1] = copy;
    const store_case cases[] = {
        { "an input copy last read before it", copy, 0, true },
        { "a graph input last read before it", input, 0, true },
        { "an output written after it", late, 0, true },
        { "nothing (the copy placed beside it)", copy, bytes, true },
        { "a tensor read after it", a, 0, false },
        { "an output written before it", early, 0, false },
    };
    bool ok = true;
    for (const store_case & c : cases) {
        ggml_tensor * placed[] = { sig, c.over };
        const size_t offsets[] = { 0, c.offset };
        const bool omit = private_store(g.graph, 2, sig, placed, offsets, 2);
        std::printf("  sigmoid store over %s: %s (want %s): %s\n", c.name, omit ? "omitted" : "kept",
                    c.omit ? "omitted" : "kept", omit == c.omit ? "OK" : "FAIL");
        ok &= omit == c.omit;
    }
    return ok;
}

// ggml_cast lists its own result as a source: the HC pair analysis must still see the cast define it before its reader
bool check_cast_lifetime(decltype(&ggml_vk_test_hc_pair_lifetime) lifetime) {
    planted_graph g;
    auto * cast = ggml_cast(g.ctx, ggml_new_tensor_1d(g.ctx, GGML_TYPE_F16, 64), GGML_TYPE_F32);
    auto * reader = ggml_scale(g.ctx, cast, 2.0f);
    ggml_build_forward_expand(g.graph, reader);
    GGML_ASSERT(ggml_graph_node(g.graph, 0) == cast && ggml_graph_node(g.graph, 1) == reader);
    int defined = -2, first_read = -2;
    lifetime(g.graph, cast, &defined, &first_read);
    const bool ok = defined == 0 && first_read == 1;
    std::printf("  cast defined at %d, first read at %d (want 0, 1): %s\n", defined, first_read, ok ? "OK" : "FAIL");
    return ok;
}

// The input projection and live conv history cannot be recycled for either early SCALE store.
bool check_gdn_l2_lifetime(const ggml_vk_cover_test_device & d, int tokens, bool other_reader) {
    planted_graph g;
    constexpr int dim = 128, heads = 2, width = dim * heads, channels = 3 * width, k = 64;
    auto * x = f32(g.ctx, k, tokens);
    auto * mm = ggml_mul_mat(g.ctx, ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, k, channels + width), x);
    auto * qkv = ggml_view_2d(g.ctx, mm, channels, tokens, mm->nb[1], 0);
    auto * past = f32(g.ctx, 3, channels);
    auto * cc = ggml_concat(g.ctx, past, ggml_transpose(g.ctx, qkv), 0);
    auto * su = ggml_silu(g.ctx, ggml_ssm_conv(g.ctx, cc, f32(g.ctx, 4, channels)));
    ggml_build_forward_expand(g.graph, su);
    auto * tail = ggml_view_2d(g.ctx, cc, 3, channels, cc->nb[1], tokens * sizeof(float));
    ggml_build_forward_expand(g.graph, ggml_cpy(g.ctx, tail, past));
    const auto head = [&](int h) {
        return ggml_view_4d(g.ctx, su, dim, heads, tokens, 1, dim * sizeof(float), su->nb[1], su->nb[2],
                            h * width * sizeof(float));
    };
    const auto norm = [&](int h) {
        return ggml_scale(g.ctx, ggml_rms_norm(g.ctx, head(h), 1e-6f / dim), 1.0f / std::sqrt(float(dim)));
    };
    auto * q = norm(0), * key = norm(1);
    auto * core = ggml_gated_delta_net(g.ctx, q, key, head(2), f32(g.ctx, 1, heads, tokens),
                                       f32(g.ctx, 1, heads, tokens), f32(g.ctx, dim, dim, heads), 1);
    ggml_build_forward_expand(g.graph, core);
    if (other_reader) { ggml_build_forward_expand(g.graph, ggml_sqr(g.ctx, q)); }
    struct lifetimes { ggml_tensor * x, * past, * until; bool x_live, past_live; } deps {x, past, key, false, false};
    ggml_backend_graph_optimize_params params { [](void * data, ggml_tensor * t, ggml_tensor * until) {
        auto & dep = *static_cast<lifetimes *>(data);
        if (until == dep.until) {
            dep.x_live |= t == dep.x;
            dep.past_live |= t == dep.past;
        }
    }, &deps };
    d.backend->iface.graph_optimize(d.backend, g.graph, &params);
    bool packed = false;
    for (int i = 0; i + 11 < ggml_graph_n_nodes(g.graph); ++i) {
        if (ggml_graph_node(g.graph, i) == mm && ggml_graph_node(g.graph, i+5) == su &&
            ggml_graph_node(g.graph, i+8) == q && ggml_graph_node(g.graph, i+11) == key) { packed = true; }
    }
    const bool ok = other_reader ? !deps.x_live && !deps.past_live : packed && deps.x_live && deps.past_live;
    std::printf("  GDN L2 allocation at %d tokens, extra Q reader %d: %s\n", tokens, other_reader, ok ? "OK" : "FAIL");
    return ok;
}

int test_cover(const ggml_vk_cover_test_device & d) {
    bool ok = check_hc_act_order(d, false);
    ok &= check_hc_act_order(d, true);
    for (int n : {1, 8, 257, 1033, 4096}) { ok &= check_gdn_l2_lifetime(d, n, false); }
    ok &= check_gdn_l2_lifetime(d, 257, true);
    for (const planted_pattern & p : planted_patterns) {
        ok &= check_pattern(d, p);
    }
    for (int n : {1, 63, 64, 128, 256}) {
        ok &= check_routed_pair_order(d, n);
    }
    std::printf("%s\n", ok ? "every planted pattern was found and no cover bit hid a match" : "FAIL");
    return ok ? 0 : 1;
}
} // namespace

int main(int argc, char ** argv) {
#ifdef GGML_BACKEND_DL
    GGML_ASSERT(argc == 2);
    dl_handle_ptr module { dl_load_library(argv[1]) };
    auto with_device = module ? reinterpret_cast<decltype(&ggml_vk_with_cover_test_device)>(
                                    dl_get_sym(module.get(), "ggml_vk_with_cover_test_device")) : nullptr;
    auto private_store = module ? reinterpret_cast<decltype(&ggml_vk_test_hc_private_store)>(
                                      dl_get_sym(module.get(), "ggml_vk_test_hc_private_store")) : nullptr;
    auto lifetime = module ? reinterpret_cast<decltype(&ggml_vk_test_hc_pair_lifetime)>(
                                 dl_get_sym(module.get(), "ggml_vk_test_hc_pair_lifetime")) : nullptr;
    if (!with_device || !private_store || !lifetime) {
        std::fprintf(stderr, "cannot load cover-check entry points from %s: %s\n", argv[1], dl_error());
        return 1;
    }
    const int status = with_device(test_cover);
#else
    GGML_UNUSED(argc);
    GGML_UNUSED(argv);
    const int status = ggml_vk_with_cover_test_device(test_cover);
    auto private_store = ggml_vk_test_hc_private_store;
    auto lifetime = ggml_vk_test_hc_pair_lifetime;
#endif
    const bool stores = check_private_store(private_store);
    const bool cast = check_cast_lifetime(lifetime);
    return stores && cast ? status : 1;
}
