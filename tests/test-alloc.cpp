#include "ggml-alloc.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-impl.h"
#include "ggml.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

//
// dummy backend with configurable max_buffer_size, tracks allocations

uint8_t * const alloc_base = (uint8_t *) 16;

struct dummy_tensor_extra {
    size_t offset;
    size_t size;
};

struct dummy_tensor_extra_pool {
    std::vector<std::unique_ptr<dummy_tensor_extra>> entries;
    size_t next = 0;
};

struct dummy_backend_calls {
    int  allocs = 0, frees = 0, syncs = 0, reallocs = 0;
    bool placement_changed = false, size_changed = false;

    void check_idle() const {
        GGML_ASSERT(allocs == 0 && frees == 0 && syncs == 0 && reallocs == 0);
    }
};

struct dummy_backend_context {
    size_t max_buffer_size = 64;
    size_t alignment       = 8;

    ggml_backend_buffer_i              buffer_interface;
    ggml_backend_device                device;
    ggml_backend                       backend;
    std::vector<ggml_backend_buffer_t> buffers;
    std::unordered_map<ggml_backend_buffer_t, dummy_tensor_extra_pool> tensor_extras;
    dummy_backend_calls calls;

    bool custom_alloc_buffer_n_called   = false;
    bool custom_get_alloc_size_n_called = false;

    size_t allocated_total() const {
        size_t n = 0;
        for (ggml_backend_buffer_t buf : buffers) {
            n += ggml_backend_buffer_get_size(buf);
        }
        return n;
    }
};

// ggml_backend_buffer_type interface

static const char * dummy_backend_buffer_type_get_name(ggml_backend_buffer_type_t /*buft*/) {
    return "dummy_buffer_type";
}

static ggml_backend_buffer_t dummy_backend_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    dummy_backend_context * ctx    = (dummy_backend_context *) buft->context;
    ++ctx->calls.allocs;
    ggml_backend_buffer_t & buffer = ctx->buffers.emplace_back();
    buffer                         = ggml_backend_buffer_init(buft, ctx->buffer_interface, ctx, size);
    return buffer;
}

static size_t dummy_backend_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    return ctx->alignment;
}

static size_t dummy_backend_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    return ctx->max_buffer_size;
}

static ggml_backend_buffer_t dummy_backend_buffer_type_alloc_buffer_n_custom(
        ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    ctx->custom_alloc_buffer_n_called = true;

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, 64);
    if (buffer == nullptr) {
        return nullptr;
    }
    for (int i = 0; i < n_tensors; i++) {
        tensors[i]->buffer = buffer;
        tensors[i]->data   = (char *) ggml_backend_buffer_get_base(buffer);
    }
    return buffer;
}

static size_t dummy_backend_buffer_type_get_alloc_size_n_custom(
        ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    GGML_UNUSED(tensors);
    GGML_UNUSED(n_tensors);
    ctx->custom_get_alloc_size_n_called = true;
    return 64;
}

static bool dummy_backend_buffer_type_is_host(ggml_backend_buffer_type_t /*buft*/) {
    return true;
}

// ggml_backend_buffer interface

static void dummy_backend_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    dummy_backend_context * ctx = (dummy_backend_context *) buffer->context;
    ++ctx->calls.frees;

    auto i = std::find(ctx->buffers.begin(), ctx->buffers.end(), buffer);
    GGML_ASSERT(i != ctx->buffers.end());
    ctx->buffers.erase(i);
    ctx->tensor_extras.erase(buffer);
}

static void * dummy_backend_buffer_get_base(ggml_backend_buffer_t /*buft*/) {
    return alloc_base;
}

static ggml_status dummy_backend_buffer_init_tensor(ggml_backend_buffer_t /*buft*/, ggml_tensor * /*x*/) {
    return GGML_STATUS_SUCCESS;
}

static ggml_status dummy_backend_buffer_init_tensor_extra(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src != nullptr) {
        tensor->extra = tensor->view_src->extra;
        return GGML_STATUS_SUCCESS;
    }

    auto * ctx = (dummy_backend_context *) buffer->context;
    auto & pool = ctx->tensor_extras[buffer];
    if (pool.next == pool.entries.size()) {
        pool.entries.emplace_back(new dummy_tensor_extra{});
    }

    auto * extra = pool.entries[pool.next++].get();
    extra->offset = (uintptr_t) tensor->data - (uintptr_t) alloc_base;
    extra->size = ggml_nbytes(tensor);
    tensor->extra = extra;
    return GGML_STATUS_SUCCESS;
}

static void dummy_backend_buffer_reset_extras(ggml_backend_buffer_t buffer) {
    auto * ctx = (dummy_backend_context *) buffer->context;
    ctx->tensor_extras[buffer].next = 0;
}

static void dummy_backend_buffer_memset_tensor(ggml_backend_buffer_t /*buft*/, ggml_tensor * /*x*/, uint8_t, size_t, size_t) {}

static void dummy_backend_buffer_set_tensor(ggml_backend_buffer_t /*buft*/, ggml_tensor * /*x*/, const void *, size_t, size_t) {}

static void dummy_backend_buffer_get_tensor(ggml_backend_buffer_t /*buft*/, const ggml_tensor * /*x*/, void *, size_t, size_t) {}

static void dummy_backend_buffer_clear(ggml_backend_buffer_t /*buft*/, uint8_t /*val*/) {}

// ggml_backend_device interface

static enum ggml_backend_dev_type dummy_backend_device_get_type(ggml_backend_dev_t /*dev*/) {
    return GGML_BACKEND_DEVICE_TYPE_CPU;
}

static bool dummy_backend_device_supports_op(ggml_backend_dev_t /*dev*/, const ggml_tensor * /*x*/) {
    return true;
}

static bool dummy_backend_device_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    return device->context == buft->context;
}

// ggml_backend interface

static const char * dummy_backend_get_name(ggml_backend_t /*backend*/) {
    return "dummy_backend";
}

// dummy_backend

struct dummy_backend {
    std::unique_ptr<dummy_backend_context> context;
    ggml_backend_buffer_type               buffer_type;
};

static dummy_backend dummy_backend_init(size_t max_buffer_size, size_t alignment = 8) {
    dummy_backend b{};
    b.context                  = std::make_unique<dummy_backend_context>();
    b.context->alignment       = alignment;
    b.context->max_buffer_size = max_buffer_size;

    b.context->buffer_interface.free_buffer   = dummy_backend_buffer_free_buffer;
    b.context->buffer_interface.get_base      = dummy_backend_buffer_get_base;
    b.context->buffer_interface.init_tensor   = dummy_backend_buffer_init_tensor;
    b.context->buffer_interface.memset_tensor = dummy_backend_buffer_memset_tensor;
    b.context->buffer_interface.set_tensor    = dummy_backend_buffer_set_tensor;
    b.context->buffer_interface.get_tensor    = dummy_backend_buffer_get_tensor;
    b.context->buffer_interface.clear         = dummy_backend_buffer_clear;

    b.context->device.context             = b.context.get();
    b.context->device.iface.get_type      = dummy_backend_device_get_type;
    b.context->device.iface.supports_op   = dummy_backend_device_supports_op;
    b.context->device.iface.supports_buft = dummy_backend_device_supports_buft;

    b.context->backend.context        = b.context.get();
    b.context->backend.device         = &b.context->device;
    b.context->backend.iface.get_name = dummy_backend_get_name;
    b.context->backend.iface.synchronize = [](ggml_backend_t backend) {
        ++static_cast<dummy_backend_context *>(backend->context)->calls.syncs;
    };

    b.buffer_type.device              = &b.context->device;
    b.buffer_type.context             = b.context.get();
    b.buffer_type.iface.get_name      = dummy_backend_buffer_type_get_name;
    b.buffer_type.iface.alloc_buffer  = dummy_backend_buffer_type_alloc_buffer;
    b.buffer_type.iface.get_alignment = dummy_backend_buffer_type_get_alignment;
    b.buffer_type.iface.get_max_size  = dummy_backend_buffer_type_get_max_size;
    b.buffer_type.iface.is_host       = dummy_backend_buffer_type_is_host;
    return b;
}

static ggml_backend_sched_ptr dummy_backend_sched_new(dummy_backend & b, dummy_backend * second = nullptr, bool parallel = false) {
    ggml_backend_t             backends[] = { &b.context->backend, second ? &second->context->backend : nullptr };
    ggml_backend_buffer_type_t bufts[]    = { &b.buffer_type, second ? &second->buffer_type : nullptr };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, second ? 2 : 1, 64, parallel, false));
    ggml_backend_sched_set_realloc_callback(sched.get(), [](ggml_backend_sched_t, ggml_cgraph *, bool placement_changed,
                                                            bool size_changed, void * user_data) {
        auto & calls = *static_cast<dummy_backend_calls *>(user_data);
        ++calls.reallocs;
        calls.placement_changed = placement_changed;
        calls.size_changed = size_changed;
    }, &b.context->calls);
    return sched;
}

//
// test utilities

struct test_context_with_graph {
    ggml_context *   ctx;
    ggml_cgraph *    graph;
    ggml_context_ptr ctx_ptr;
};

static test_context_with_graph make_context() {
    ggml_init_params params{};
    params.mem_size = 48 * ggml_tensor_overhead() + ggml_graph_overhead();
    params.no_alloc = true;

    ggml_context *   ctx     = ggml_init(params);
    ggml_context_ptr ctx_ptr = ggml_context_ptr(ctx);
    ggml_cgraph *    graph   = ggml_new_graph(ctx);
    return { ctx, graph, std::move(ctx_ptr) };
}

static ggml_tensor * make_input_1d(ggml_context * ctx, int64_t n_elements) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elements);
    ggml_set_input(t);
    return t;
}

static ggml_tensor * make_input_with_size(ggml_context * ctx, size_t size_bytes) {
    GGML_ASSERT(size_bytes % 4 == 0);
    return make_input_1d(ctx, size_bytes / 4);
}

static ggml_tensor * make_scale_graph(ggml_context * ctx, ggml_cgraph * graph, size_t size_bytes) {
    ggml_tensor * out = ggml_scale(ctx, make_input_with_size(ctx, size_bytes), 2.0f);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
    return out;
}

static test_context_with_graph make_scale_graph(size_t size_bytes, int branches = 1) {
    auto g = make_context();
    for (int i = 0; i < branches; ++i) {
        make_scale_graph(g.ctx, g.graph, size_bytes);
    }
    return g;
}

static test_context_with_graph make_neg_graph(size_t size_bytes) {
    auto g = make_context();
    ggml_tensor * out = ggml_neg(g.ctx, make_input_with_size(g.ctx, size_bytes));
    ggml_set_output(out);
    ggml_build_forward_expand(g.graph, out);
    return g;
}

static void place_graph(ggml_backend_sched_t sched, const test_context_with_graph & g, dummy_backend & backend) {
    for (auto * t = ggml_get_first_tensor(g.ctx); t; t = ggml_get_next_tensor(g.ctx, t)) {
        ggml_backend_sched_set_tensor_backend(sched, t, &backend.context->backend);
    }
}

static void assign_names(ggml_context * ctx, const char * prefix = "x") {
    int i = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        ggml_format_name(t, "%s%d", prefix, i++);
    }
}

static int get_leaf_id(ggml_cgraph * graph, const char * tensor_name) {
    for (int i = 0; i < graph->n_leafs; ++i) {
        if (strncmp(graph->leafs[i]->name, tensor_name, GGML_MAX_NAME) == 0) {
            return i;
        }
    }
    fprintf(stderr, "leaf not found: %s\n", tensor_name);
    return -1;
}

static int get_node_id(ggml_cgraph * graph, const char * tensor_name) {
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (strncmp(graph->nodes[i]->name, tensor_name, GGML_MAX_NAME) == 0) {
            return i;
        }
    }
    fprintf(stderr, "node not found: %s", tensor_name);
    return -1;
}

static ggml_gallocr_ptr allocate_graph(ggml_cgraph * graph, ggml_tensor * out, ggml_backend_buffer_type_t buft) {
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);

    ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new(buft));
    bool             result = ggml_gallocr_alloc_graph(galloc.get(), graph);
    GGML_ASSERT(result);
    return galloc;
}

//
// correctness checks for result allocations

static void check_all_allocated(ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        GGML_ASSERT(t->buffer != nullptr);
        GGML_ASSERT(t->data != nullptr);
    }
}

static void check_max_size(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        auto * buft     = ggml_backend_buffer_get_type(t->buffer);
        size_t max_size = ggml_backend_buft_get_max_size(buft);
        size_t offset   = (char *) t->data - (char *) ggml_backend_buffer_get_base(t->buffer);
        GGML_ASSERT(t->data >= ggml_backend_buffer_get_base(t->buffer));
        GGML_ASSERT((size_t) offset + ggml_nbytes(t) <= max_size);
    }
}

static bool can_reuse_memory(ggml_cgraph * graph, int current_i, ggml_tensor * current, ggml_tensor * other) {
    if (other->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    // Check if `other` is still "alive", ie. an input to any node after the `current` op
    for (int i = current_i; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (t == current && ggml_op_can_inplace(t->op)) {
                continue;
            }
            if (t->src[s] == other) {
                return false;
            }
            if (t->src[s] && t->src[s]->view_src == other) {
                return false;
            }
        }
    }
    return true;
}

static bool memory_overlap(ggml_tensor * a, ggml_tensor * b) {
    if (a->buffer != b->buffer) {
        return false;
    }
    int64_t a0 = (int64_t) a->data;
    int64_t a1 = a0 + ggml_nbytes(a);
    int64_t b0 = (int64_t) b->data;
    int64_t b1 = b0 + ggml_nbytes(b);
    return a1 > b0 && b1 > a0;
}

static ggml_tensor * get_view_source(ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

static void check_no_overlap(ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        for (int j = 0; j < i; ++j) {
            ggml_tensor * t = ggml_graph_node(graph, i);
            ggml_tensor * o = ggml_graph_node(graph, j);
            GGML_ASSERT(t != o);

            if (get_view_source(t) == get_view_source(o)) {
                continue;
            }
            if (memory_overlap(t, o)) {
                GGML_ASSERT(can_reuse_memory(graph, i, t, o));
            }
        }
    }
}

//
// test cases

// Scenario where the first backend buffer is completely exhausted and there are further
// tensors which require a second buffer
static void test_max_size_too_many_tensors() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[7];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = ggml_mul(ctx, x[0], x[1]);
    x[4] = ggml_add(ctx, x[1], x[2]);
    x[5] = ggml_add(ctx, x[3], x[0]);
    x[6] = ggml_add(ctx, x[4], x[5]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[6], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 16 + 16);
}

// Scenario where there is some space left in the first buffer, but not enough to accommodate
// a larger tensor, so a second buffer is required
static void test_max_size_tensor_too_large() {
    dummy_backend backend      = dummy_backend_init(32);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[3];
    x[0] = make_input_with_size(ctx, 16);    // chunk 0, [0 , 16)
    x[1] = make_input_with_size(ctx, 8);     // chunk 0, [16, 24)
    x[2] = ggml_concat(ctx, x[0], x[1], 0);  // chunk 1, [0 , 24)
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[2], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 32 + 24);
}

// Scenario where a single tensor exceeds the max buffer size - in this case the allocator
// should try to create a bigger buffer anyway, and wait for the backend to throw an error.
// Backends may report an artificially lower max size in some cases for compatibility reasons.
static void test_tensor_larger_than_max_size() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 24);
    x[1] = ggml_scale(ctx, x[0], 2.0f);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[1], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() == 24);
}

// Cache banks can exceed the backend's preferred buffer size. Views after the
// final bank must still be initialized, even though they need no allocation.
static void test_context_alloc_trailing_views(size_t bank_size, bool trailing_tensor) {
    dummy_backend backend = dummy_backend_init(32);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * banks[3];
    for (auto & bank : banks) {
        bank = make_input_with_size(ctx, bank_size);
    }
    ggml_tensor * views[3];
    for (int i = 0; i < 3; ++i) {
        views[i] = ggml_view_1d(ctx, banks[i], 4, 8);
    }
    ggml_tensor * nested = ggml_view_1d(ctx, views[2], 2, 4);
    if (trailing_tensor) {
        make_input_with_size(ctx, 8);
    }
    assign_names(ctx);

    const size_t expected_size = 3 * bank_size + (trailing_tensor ? 8 : 0);
    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, &backend.buffer_type) == expected_size);
    GGML_ASSERT(backend.context->buffers.empty());
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        GGML_ASSERT(t->buffer == nullptr && t->data == nullptr);
    }

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(backend.context->allocated_total() == expected_size);
    GGML_ASSERT(backend.context->buffers.size() == (trailing_tensor ? 4 : 3));
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        GGML_ASSERT(t->buffer != nullptr && t->data != nullptr);
        if (t->view_src) {
            GGML_ASSERT(t->buffer == t->view_src->buffer);
            GGML_ASSERT(t->data == (char *) t->view_src->data + t->view_offs);
        }
    }
    GGML_ASSERT(nested->buffer == banks[2]->buffer);
    GGML_ASSERT(nested->data == (char *) banks[2]->data + 12);
    buffer.reset();
    GGML_ASSERT(backend.context->buffers.empty());
}

// This test assumes a max of 16 buffer chunks, and tries to allocate tensors that would
// require more. Expectation is that the last buffer should grow to fit everything,
// leaving it to the backend to error out if it can't allocate that much.
static void test_not_enough_chunks() {
    const int max_chunks = 16;
    const int max_size   = 8;

    dummy_backend backend      = dummy_backend_init(max_size);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[max_chunks + 1];
    for (int i = 0; i < max_chunks + 1; ++i) {
        x[i] = make_input_with_size(ctx, max_size);
    }
    ggml_tensor * acc = x[0];
    for (int i = 0; i < max_chunks; ++i) {
        acc = ggml_add(ctx, acc, x[i + 1]);
    }
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, acc, &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() > max_chunks * max_size);
}

// Fill up leftover unallocated space of a chunk after allocating a large tensor that
// requires a new chunk.
static void test_fill_leftover_space() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = ggml_pad(ctx, x[0], 2, 0, 0, 0);
    x[3] = ggml_mean(ctx, x[1]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[3], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 12 + 16);
}

// Check that views don't require any extra memory
static void test_view_inplace() {
    dummy_backend backend      = dummy_backend_init(32);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[6];
    x[0] = make_input_1d(ctx, 4);                // chunk 0, [0, 16)
    x[1] = ggml_reshape_2d(ctx, x[0], 2, 2);     // view of x0
    x[2] = ggml_permute(ctx, x[1], 1, 0, 2, 3);  // view of x0
    x[3] = ggml_view_1d(ctx, x[2], 2, 4);        // view of x0
    x[4] = make_input_1d(ctx, 2);                // chunk 0, [16, 24)
    x[5] = ggml_add(ctx, x[3], x[4]);            // reuse (inplace add)
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[5], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 24);
}

static void test_reuse_and_free() {
    dummy_backend backend      = dummy_backend_init(40);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 24);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = ggml_add(ctx, x[1], x[2]);        // reuse, free x2
    x[4] = ggml_pad(ctx, x[0], 2, 0, 0, 0);  // alloc new buffer, free x0
    x[5] = ggml_scale(ctx, x[4], 2.0f);      // alloc from free block
    x[6] = ggml_add(ctx, x[4], x[5]);        // reuse, free x5
    x[7] = ggml_view_1d(ctx, x[6], 2, 8);    // view
    x[8] = ggml_add(ctx, x[3], x[7]);        // reuse
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[8], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 40 + 32 + 32);
}

static void test_merge_free_block(size_t max_buffer_size) {
    dummy_backend backend      = dummy_backend_init(max_buffer_size);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = make_input_with_size(ctx, 16);
    x[2] = make_input_with_size(ctx, 16);
    x[3] = ggml_mean(ctx, x[0]);
    x[4] = ggml_mean(ctx, x[1]);
    x[5] = ggml_pad(ctx, x[2], 2, 0, 0, 0);
    x[6] = ggml_add(ctx, x[3], x[4]);
    x[7] = ggml_pad(ctx, x[6], 5, 0, 0, 0);
    x[8] = ggml_add(ctx, x[5], x[7]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[8], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 32 + 32 + 24);
}

// Check that previously allocated but freed memory is preferred over allocating
// additional memory, even if the remaining space in a chunk would match tensor size better
static void test_prefer_already_allocated_memory() {
    dummy_backend backend      = dummy_backend_init(32, /*align*/ 4);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[3];
    x[0] = make_input_with_size(ctx, 24);  // [24b][8b unused]
    x[1] = ggml_mean(ctx, x[0]);           // [24b free][4b][4b unused]
    x[2] = ggml_mean(ctx, x[1]);           // should be allocated in the 24b block
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[2], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() <= 28);
}

// test for allocating on multiple devices with some tensors in the graph
// allocated externally (not by gallocr).
static void test_multiple_buffer_types() {
    dummy_backend backend_a = dummy_backend_init(32);
    dummy_backend backend_b = dummy_backend_init(SIZE_MAX);

    auto [ctx_a, _a, ctx_a_ptr] = make_context();
    auto [ctx_b, _b, ctx_b_ptr] = make_context();
    auto [ctx, graph, ctx_ptr]  = make_context();

    ggml_tensor * a[2];
    a[0] = make_input_with_size(ctx_a, 16);
    a[1] = make_input_with_size(ctx_a, 16);
    assign_names(ctx_a, "a");

    ggml_tensor * b[2];
    b[0] = make_input_with_size(ctx_b, 24);
    b[1] = make_input_with_size(ctx_b, 4);
    assign_names(ctx_b, "b");

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_mul(ctx, x[0], a[0]);
    x[2] = ggml_pad(ctx, x[1], 2, 0, 0, 0);
    x[3] = ggml_mul(ctx, x[2], b[0]);
    x[4] = ggml_mean(ctx, x[3]);
    x[5] = ggml_add(ctx, x[4], b[1]);
    x[6] = ggml_pad(ctx, x[5], 3, 0, 0, 0);
    x[7] = ggml_add(ctx, x[6], a[1]);
    x[8] = ggml_scale(ctx, x[7], 2.0f);
    assign_names(ctx, "x");

    ggml_backend_buffer_ptr    buf_a(ggml_backend_alloc_ctx_tensors_from_buft(ctx_a, &backend_a.buffer_type));
    ggml_backend_buffer_ptr    buf_b(ggml_backend_alloc_ctx_tensors_from_buft(ctx_b, &backend_b.buffer_type));
    ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };

    // assign buffer types manually to avoid extra complexity from backend scheduler
    ggml_set_output(x[8]);
    ggml_build_forward_expand(graph, x[8]);

    GGML_ASSERT(graph->n_leafs == 5);
    int leaf_buffer_ids[5];
    leaf_buffer_ids[get_leaf_id(graph, "a0")] = 0;
    leaf_buffer_ids[get_leaf_id(graph, "a1")] = 0;
    leaf_buffer_ids[get_leaf_id(graph, "b0")] = 1;
    leaf_buffer_ids[get_leaf_id(graph, "b1")] = 1;
    leaf_buffer_ids[get_leaf_id(graph, "x0")] = 0;

    GGML_ASSERT(graph->n_nodes == 8);
    int node_buffer_ids[8];
    node_buffer_ids[get_node_id(graph, "x1")] = 0;
    node_buffer_ids[get_node_id(graph, "x2")] = 0;
    node_buffer_ids[get_node_id(graph, "x3")] = 1;
    node_buffer_ids[get_node_id(graph, "x4")] = 1;
    node_buffer_ids[get_node_id(graph, "x5")] = 1;
    node_buffer_ids[get_node_id(graph, "x6")] = 1;
    node_buffer_ids[get_node_id(graph, "x7")] = 0;
    node_buffer_ids[get_node_id(graph, "x8")] = 0;

    ggml_gallocr_ptr galloc(ggml_gallocr_new_n(bufts, 2));
    ggml_gallocr_reserve_n(galloc.get(), graph, node_buffer_ids, leaf_buffer_ids);
    ggml_gallocr_alloc_graph(galloc.get(), graph);

    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend_a.context->allocated_total() <= 32 + 32 + 24);
    GGML_ASSERT(backend_b.context->allocated_total() <= 32 + 24);
}

static void test_buffer_size_zero() {
    dummy_backend backend_a    = dummy_backend_init(SIZE_MAX);
    dummy_backend backend_b    = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_scale(ctx, x[0], 2.0f);

    ggml_set_output(x[1]);
    ggml_build_forward_expand(graph, x[1]);

    int leaf_buffer_ids[1] = { 0 };
    int node_buffer_ids[1] = { 0 };

    ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };
    ggml_gallocr_ptr           galloc   = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
    bool                       res1     = ggml_gallocr_reserve_n(galloc.get(), graph, node_buffer_ids, leaf_buffer_ids);
    bool                       res2     = ggml_gallocr_alloc_graph(galloc.get(), graph);
    GGML_ASSERT(res1 && res2);

    check_all_allocated(graph);
    GGML_ASSERT(backend_a.context->allocated_total() == 16);
    GGML_ASSERT(backend_b.context->allocated_total() == 0);
}

// Test re-using gallocr for a different graph. The new graph has the same
// total size, but one of the chunks is larger, so reallocation is required.
static void test_reallocation() {
    dummy_backend    backend = dummy_backend_init(32, /*align*/ 4);
    ggml_gallocr_ptr galloc;
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * x[4];
        x[0] = make_input_with_size(ctx, 24);
        x[1] = make_input_with_size(ctx, 16);
        x[2] = ggml_view_1d(ctx, x[0], 4, 0);
        x[3] = ggml_add(ctx, x[2], x[1]);
        assign_names(ctx);

        galloc = allocate_graph(graph, x[3], &backend.buffer_type);
        check_all_allocated(graph);
        GGML_ASSERT(backend.context->allocated_total() == 40);
    }
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * x[3];
        x[0] = make_input_with_size(ctx, 20);
        x[1] = make_input_with_size(ctx, 20);
        x[2] = ggml_add(ctx, x[0], x[1]);
        assign_names(ctx);
        ggml_set_output(x[2]);
        ggml_build_forward_expand(graph, x[2]);

        bool result = ggml_gallocr_alloc_graph(galloc.get(), graph);
        GGML_ASSERT(result);
        check_all_allocated(graph);
        GGML_ASSERT(backend.context->allocated_total() == 40);
    }
}

static void test_backend_graph_optimize(ggml_backend_t /*backend*/, ggml_cgraph * graph, ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(graph->n_nodes == 3);
    params->add_alloc_dep(params->user_data, graph->nodes[0], graph->nodes[2]);
}

static bool graph_reuses_allocation(bool add_alloc_dep) {
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_scale(ctx, x[0], 2.0f);
    x[2] = ggml_scale(ctx, x[1], 2.0f);
    x[3] = ggml_scale(ctx, x[2], 2.0f);

    ggml_set_output(x[3]);
    ggml_build_forward_expand(graph, x[3]);

    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    if (add_alloc_dep) {
        backend.context->backend.iface.graph_optimize = test_backend_graph_optimize;
    }

    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(&backend_ptr, &buft, 1, 8, false, true));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));

    return x[1]->data == x[2]->data;
}

static void test_graph_optimize_alloc_dep() {
    GGML_ASSERT(graph_reuses_allocation(false));
    GGML_ASSERT(!graph_reuses_allocation(true));
}

// Check that the size reported by ggml_backend_alloc_ctx_tensors_from_buft_size
// matches the actual size of the buffer allocated for the ctx tensors
static ggml_backend_buffer_ptr check_size_matches(ggml_backend_buffer_type_t buft, ggml_context * ctx) {
    std::vector<ggml_tensor *> tensors;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        tensors.push_back(t);
    }

    const size_t expected_size = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(buft, tensors.data(), (int) tensors.size()) == expected_size);

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft));
    GGML_ASSERT((buffer != nullptr) == (expected_size != 0));
    if (buffer) {
        GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == expected_size);
    }
    return buffer;
}

// Check that all tensors are placed in a single buffer when they fit within the
// backend's max size
static void test_buft_alloc_buffer_n_single_buffer() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[3];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = ggml_add(ctx, x[0], x[1]);
    assign_names(ctx);

    ggml_tensor * tensors[3] = { x[0], x[1], x[2] };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(!ggml_backend_buffer_is_multi_buffer(buffer.get()));
    GGML_ASSERT(backend.context->buffers.size() == 1);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 24);
    for (ggml_tensor * t : tensors) {
        GGML_ASSERT(t->buffer == buffer.get());
        GGML_ASSERT(t->data != nullptr);
    }
    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            GGML_ASSERT(!memory_overlap(tensors[i], tensors[j]));
        }
    }
}

// Check that tensors are split across multiple underlying buffers when they don't
// fit within the backend's max size
static void test_buft_alloc_buffer_n_multi_buffer() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[4] = { x[0], x[1], x[2], x[3] };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 4));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer.get()));
    GGML_ASSERT(backend.context->buffers.size() == 2);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 32);
    for (ggml_tensor * t : tensors) {
        GGML_ASSERT(t->buffer != nullptr);
        GGML_ASSERT(t->data != nullptr);
    }
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            GGML_ASSERT(!memory_overlap(tensors[i], tensors[j]));
        }
    }
}

// Check that allocating tensors with zero total size returns nullptr
static void test_buft_alloc_buffer_n_zero_size() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_1d(ctx, 0);
    x[1] = make_input_1d(ctx, 0);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2) == nullptr);
    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type) == nullptr);
    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, &backend.buffer_type) == 0);
}

// Check that tensors already allocated to a buffer are left in place, and only the
// remaining tensors are allocated to a new buffer
static void test_buft_alloc_buffer_n_already_allocated() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * a[2];
    a[0] = make_input_with_size(ctx, 8);
    a[1] = make_input_with_size(ctx, 8);
    assign_names(ctx, "a");

    ggml_backend_buffer_ptr buf_a(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type));
    GGML_ASSERT(buf_a != nullptr);

    ggml_tensor * b = make_input_with_size(ctx, 8);
    assign_names(ctx, "b");

    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, &backend.buffer_type) == 8);
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, a, 2) == nullptr);

    ggml_tensor * tensors[3] = { a[0], a[1], b };
    ggml_backend_buffer_ptr buf_b(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buf_b != nullptr);
    GGML_ASSERT(backend.context->buffers.size() == 2);
    GGML_ASSERT(a[0]->buffer == buf_a.get());
    GGML_ASSERT(a[1]->buffer == buf_a.get());
    GGML_ASSERT(b->buffer == buf_b.get());
    GGML_ASSERT(ggml_backend_buffer_get_size(buf_b.get()) == 8);
    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type) == nullptr);
}

// Check that views don't require any extra memory and share the base tensor's data
static void test_buft_alloc_buffer_n_views() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * base  = make_input_1d(ctx, 4);
    ggml_tensor * view  = ggml_view_1d(ctx, base, 2, 0);
    ggml_tensor * extra = make_input_1d(ctx, 2);
    assign_names(ctx);

    ggml_tensor * tensors[3] = { base, view, extra };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(backend.context->buffers.size() == 1);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 24);
    GGML_ASSERT(base->buffer == buffer.get());
    GGML_ASSERT(view->buffer == buffer.get());
    GGML_ASSERT(extra->buffer == buffer.get());
    GGML_ASSERT(view->data == base->data);
}

// Check that the reported size matches the allocated size in various scenarios:
// single buffer, multi buffer, and views
static void test_alloc_ctx_tensors_from_buft_size_matches() {
    {
        dummy_backend backend      = dummy_backend_init(SIZE_MAX, 8);
        auto [ctx, graph, ctx_ptr] = make_context();

        ggml_tensor * x[3];
        x[0] = make_input_with_size(ctx, 4);
        x[1] = make_input_with_size(ctx, 4);
        x[2] = make_input_with_size(ctx, 8);
        assign_names(ctx);

        GGML_UNUSED(x);

        ggml_backend_buffer_ptr buffer = check_size_matches(&backend.buffer_type, ctx);
        GGML_ASSERT(buffer != nullptr);
        GGML_ASSERT(backend.context->allocated_total() == 24);
    }
    {
        dummy_backend backend      = dummy_backend_init(16);
        auto [ctx, graph, ctx_ptr] = make_context();

        ggml_tensor * x[4];
        x[0] = make_input_with_size(ctx, 8);
        x[1] = make_input_with_size(ctx, 8);
        x[2] = make_input_with_size(ctx, 8);
        x[3] = make_input_with_size(ctx, 8);
        assign_names(ctx);

        GGML_UNUSED(x);

        ggml_backend_buffer_ptr buffer = check_size_matches(&backend.buffer_type, ctx);
        GGML_ASSERT(buffer != nullptr);
        GGML_ASSERT(backend.context->allocated_total() == 32);
    }
    {
        dummy_backend backend      = dummy_backend_init(SIZE_MAX);
        auto [ctx, graph, ctx_ptr] = make_context();

        ggml_tensor * base  = make_input_1d(ctx, 4);
        ggml_tensor * view  = ggml_view_1d(ctx, base, 2, 0);
        ggml_tensor * extra = make_input_1d(ctx, 2);
        assign_names(ctx);

        GGML_UNUSED(view);
        GGML_UNUSED(extra);

        ggml_backend_buffer_ptr buffer = check_size_matches(&backend.buffer_type, ctx);
        GGML_ASSERT(buffer != nullptr);
        GGML_ASSERT(backend.context->allocated_total() == 24);
    }
}

// Check that a backend-provided alloc_buffer_n implementation takes precedence over
// the default one
static void test_buft_alloc_buffer_n_custom_override() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.alloc_buffer_n = dummy_backend_buffer_type_alloc_buffer_n_custom;

    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(backend.context->custom_alloc_buffer_n_called);
    GGML_ASSERT(backend.context->buffers.size() == 1);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 64);
    GGML_ASSERT(x[0]->buffer == buffer.get());
    GGML_ASSERT(x[1]->buffer == buffer.get());
}

// Check that get_alloc_size_n predicts a single buffer allocation
static void test_buft_get_alloc_size_n_single_buffer() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 16);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 16);
}

// Check that get_alloc_size_n accounts for splitting into multiple buffers
static void test_buft_get_alloc_size_n_multi_buffer() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[4] = { x[0], x[1], x[2], x[3] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 4) == 32);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 4));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer.get()));
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 32);
}

// Check that a tensor larger than max_size is still accounted for
static void test_buft_get_alloc_size_n_single_tensor_exceeds_max() {
    dummy_backend backend      = dummy_backend_init(8);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x = make_input_with_size(ctx, 16);
    assign_names(ctx);

    ggml_tensor * tensors[1] = { x };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 1) == 16);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 1));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 16);
}

// Check that zero-size tensors report a total allocation size of 0
static void test_buft_get_alloc_size_n_zero_size() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_1d(ctx, 0);
    x[1] = make_input_1d(ctx, 0);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 0);
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2) == nullptr);
}

// Check that already-allocated tensors are not counted again
static void test_buft_get_alloc_size_n_already_allocated() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * a[2];
    a[0] = make_input_with_size(ctx, 8);
    a[1] = make_input_with_size(ctx, 8);
    assign_names(ctx, "a");

    ggml_backend_buffer_ptr buf_a(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type));
    GGML_ASSERT(buf_a != nullptr);

    ggml_tensor * b = make_input_with_size(ctx, 8);
    assign_names(ctx, "b");

    ggml_tensor * tensors[3] = { a[0], a[1], b };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 3) == 8);

    ggml_backend_buffer_ptr buf_b(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buf_b != nullptr);
    GGML_ASSERT(backend.context->buffers.size() == 2);
    GGML_ASSERT(a[0]->buffer == buf_a.get());
    GGML_ASSERT(a[1]->buffer == buf_a.get());
    GGML_ASSERT(b->buffer == buf_b.get());
    GGML_ASSERT(ggml_backend_buffer_get_size(buf_b.get()) == 8);
}

// Check that views do not add to the projected allocation size
static void test_buft_get_alloc_size_n_views() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * base  = make_input_1d(ctx, 4);
    ggml_tensor * view  = ggml_view_1d(ctx, base, 2, 0);
    ggml_tensor * extra = make_input_1d(ctx, 2);
    assign_names(ctx);

    ggml_tensor * tensors[3] = { base, view, extra };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 3) == 24);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 24);
}

// Check that n_tensors == 0 is handled
static void test_buft_get_alloc_size_n_n_tensors_zero() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, nullptr, 0) == 0);
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, nullptr, 0) == nullptr);
}

// Check that get_alloc_size_n respects the backend alignment
static void test_buft_get_alloc_size_n_alignment() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX, 16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 4);
    x[1] = make_input_with_size(ctx, 4);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 32);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 32);
}

// Check that a backend-provided get_alloc_size_n implementation takes precedence over
// the default one
static void test_buft_get_alloc_size_n_custom_override() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.alloc_buffer_n   = dummy_backend_buffer_type_alloc_buffer_n_custom;
    backend.buffer_type.iface.get_alloc_size_n = dummy_backend_buffer_type_get_alloc_size_n_custom;

    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 64);
    GGML_ASSERT(backend.context->custom_get_alloc_size_n_called);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(backend.context->custom_alloc_buffer_n_called);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 64);
}

// Check that the custom get_alloc_size_n override is used by the context size helper
static void test_buft_get_alloc_size_n_custom_override_ctx_size() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.get_alloc_size_n = dummy_backend_buffer_type_get_alloc_size_n_custom;

    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    GGML_UNUSED(x);

    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, &backend.buffer_type) == 64);
}

// Check that querying the projected allocation size does not allocate anything
static void test_buft_get_alloc_size_n_does_not_allocate() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 16);
    GGML_ASSERT(backend.context->buffers.empty());
    GGML_ASSERT(x[0]->data == nullptr);
    GGML_ASSERT(x[1]->data == nullptr);
}

static void test_gallocr_fit_size_only() {
    constexpr size_t bytes = 16;
    auto backend = dummy_backend_init(SIZE_MAX);
    ggml_gallocr_ptr alloc(ggml_gallocr_new(&backend.buffer_type));
    auto measure = make_scale_graph(bytes);
    size_t required;
    ggml_gallocr_reserve_n_size(alloc.get(), measure.graph, nullptr, nullptr, &required);
    GGML_ASSERT(required > 0);

    // A size-only plan has valid offsets but no backing storage.
    auto probe = make_scale_graph(bytes);
    GGML_ASSERT(!ggml_gallocr_alloc_graph_fit(alloc.get(), probe.graph));
    GGML_ASSERT(!probe.graph->nodes[0]->data && !probe.graph->leafs[0]->data);
    backend.context->calls.check_idle();
}

static uintptr_t next_input_offset(bool probe_growth) {
    constexpr size_t bytes = 16;
    auto backend = dummy_backend_init(SIZE_MAX);
    auto sched = dummy_backend_sched_new(backend, nullptr, /* parallel = */ true);
    auto measure = make_scale_graph(bytes);
    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), measure.graph));
    auto first = make_scale_graph(bytes);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), first.graph));
    ggml_backend_sched_reset(sched.get());
    backend.context->calls = {};

    if (probe_growth) {
        // Same topology, larger tensors: ordinary single-buffer gallocr would auto-reserve.
        auto probe = make_scale_graph(2 * bytes);
        GGML_ASSERT(!ggml_backend_sched_fit_graph(sched.get(), probe.graph));
        GGML_ASSERT(!probe.graph->nodes[0]->data && !probe.graph->leafs[0]->data);
        backend.context->calls.check_idle();
    }

    // No reset: ordinary allocation requires !is_alloc and must use the same rotating input copy.
    auto next = make_scale_graph(bytes);
    GGML_ASSERT(ggml_backend_sched_try_alloc_graph(sched.get(), next.graph, nullptr));
    check_all_allocated(next.graph);
    auto * input = next.graph->leafs[0];
    GGML_ASSERT(input->data && input->buffer);
    backend.context->calls.check_idle();
    return (uintptr_t) input->data - (uintptr_t) ggml_backend_buffer_get_base(input->buffer);
}

static void test_sched_fit_refuses_growth() {
    const uintptr_t baseline = next_input_offset(false);
    GGML_ASSERT(next_input_offset(true) == baseline);
}

static void test_sched_fit_refuses_placement() {
    constexpr size_t bytes = 16;
    auto a = dummy_backend_init(SIZE_MAX);
    auto b = dummy_backend_init(SIZE_MAX);
    auto sched = dummy_backend_sched_new(a, &b);
    auto measure = make_scale_graph(bytes);
    place_graph(sched.get(), measure, a);
    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), measure.graph));
    a.context->calls = {};
    b.context->calls = {};

    auto next = make_scale_graph(bytes);
    place_graph(sched.get(), next, a);
    auto probe = make_scale_graph(bytes);
    auto * output = probe.graph->nodes[0];
    auto * input  = probe.graph->leafs[0];
    ggml_backend_sched_set_tensor_backend(sched.get(), output, &b.context->backend);
    GGML_ASSERT(!ggml_backend_sched_fit_graph(sched.get(), probe.graph));
    GGML_ASSERT(!output->data && !input->data);
    a.context->calls.check_idle();
    b.context->calls.check_idle();

    // The explicit placement survives; the inferred input placement must not leak.
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), output) == &b.context->backend);
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), input) == nullptr);
    bool needs_reserve;
    GGML_ASSERT(ggml_backend_sched_try_alloc_graph(sched.get(), next.graph, &needs_reserve) && !needs_reserve);
    check_all_allocated(next.graph);
    GGML_ASSERT(next.graph->nodes[0]->buffer->buft == &a.buffer_type);
    GGML_ASSERT(next.graph->leafs[0]->buffer->buft == &a.buffer_type);
    a.context->calls.check_idle();
    b.context->calls.check_idle();
}

static void test_sched_fit_restores_graph_size() {
    constexpr size_t bytes = 16;
    auto a = dummy_backend_init(SIZE_MAX);
    auto b = dummy_backend_init(SIZE_MAX);
    auto sched = dummy_backend_sched_new(a, &b);
    auto measure = make_scale_graph(bytes);
    place_graph(sched.get(), measure, a);
    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), measure.graph));
    a.context->calls = {};
    b.context->calls = {};

    // Keep placement at backend 0, including the newly added node and leaf.
    auto probe = make_scale_graph(bytes, 2);
    place_graph(sched.get(), probe, a);
    GGML_ASSERT(!ggml_backend_sched_fit_graph(sched.get(), probe.graph));
    a.context->calls.check_idle();
    b.context->calls.check_idle();

    auto next = make_scale_graph(bytes, 2);
    place_graph(sched.get(), next, a);
    const char * debug = std::getenv("GGML_SCHED_DEBUG_REALLOC");
    if (debug && std::atoi(debug) > 1) {
        // Strict mode forbids even legitimate reallocation; request the ordinary bounded result.
        bool needs_reserve;
        GGML_ASSERT(!ggml_backend_sched_try_alloc_graph(sched.get(), next.graph, &needs_reserve) && needs_reserve);
        return;
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), next.graph));
    const auto & calls = a.context->calls;
    GGML_ASSERT(calls.reallocs == 1 && !calls.placement_changed && calls.size_changed);
    check_all_allocated(next.graph);
}

// creates a scheduler that aborts on an unexpected reallocation, as GGML_SCHED_DEBUG_REALLOC=1 does
static ggml_backend_sched_ptr debug_realloc_sched_new(dummy_backend & a, dummy_backend & b) {
    const char * name = "GGML_SCHED_DEBUG_REALLOC";
    const char * prev = std::getenv(name);
    const std::string saved = prev ? prev : "";
#ifdef _WIN32
    _putenv_s(name, "1");
#else
    setenv(name, "1", 1);
#endif
    ggml_backend_sched_ptr sched = dummy_backend_sched_new(a, &b);
#ifdef _WIN32
    _putenv_s(name, saved.c_str());
#else
    if (prev) {
        setenv(name, saved.c_str(), 1);
    } else {
        unsetenv(name);
    }
#endif
    return sched;
}

#ifndef _WIN32
[[noreturn]] static void exit_on_unexpected_realloc(const char * message) {
    std::_Exit(strstr(message, "unexpected graph reallocation") ? EXIT_SUCCESS : EXIT_FAILURE);
}

// a larger graph of the reserved operations outgrows the reserve; exits with success only from the debug check's abort
[[noreturn]] static void realloc_after_reserve_child() {
    ggml_set_abort_callback(exit_on_unexpected_realloc);
    constexpr size_t bytes = 16;
    auto a = dummy_backend_init(SIZE_MAX);
    auto b = dummy_backend_init(SIZE_MAX);
    auto sched = debug_realloc_sched_new(a, b);
    auto measure = make_scale_graph(bytes);
    place_graph(sched.get(), measure, a);
    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), measure.graph));
    auto larger = make_scale_graph(2 * bytes);
    place_graph(sched.get(), larger, a);
    ggml_backend_sched_alloc_graph(sched.get(), larger.graph);
    std::_Exit(EXIT_FAILURE);
}

static int wait_child(pid_t child) {
    int status = 0;
    while (waitpid(child, &status, 0) < 0) {
        GGML_ASSERT(errno == EINTR);
    }
    return status;
}
#endif

static void test_sched_realloc_after_reserve_aborts() {
#ifdef _WIN32
    printf("(skipped: needs fork) ");
#else
    fflush(stdout);
    const pid_t child = fork();
    GGML_ASSERT(child >= 0);
    if (child == 0) {
        realloc_after_reserve_child();
    }
    int status = wait_child(child);
    GGML_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS);
#endif
}

static void test_sched_realloc_after_own_plan() {
    constexpr size_t bytes = 16;
    auto a = dummy_backend_init(SIZE_MAX);
    auto b = dummy_backend_init(SIZE_MAX);
    auto sched = debug_realloc_sched_new(a, b);
    auto measure = make_scale_graph(bytes);
    place_graph(sched.get(), measure, a);
    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), measure.graph));
    a.context->calls = {};

    // a new topology replaces the reserved plan with a plan for that graph only
    auto two = make_scale_graph(bytes, 2);
    place_graph(sched.get(), two, a);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), two.graph));
    GGML_ASSERT(a.context->calls.reallocs == 1 && a.context->calls.size_changed);
    ggml_backend_sched_reset(sched.get());

    // larger tensors of the same topology outgrow that plan: a reallocation, not an abort
    auto larger = make_scale_graph(2 * bytes, 2);
    place_graph(sched.get(), larger, a);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), larger.graph));
    GGML_ASSERT(a.context->calls.reallocs == 2 && !a.context->calls.size_changed && !a.context->calls.placement_changed);
    check_all_allocated(larger.graph);
}

static void test_sched_realloc_after_reserve_of_other_ops() {
    constexpr size_t bytes = 16;
    auto a = dummy_backend_init(SIZE_MAX);
    auto b = dummy_backend_init(SIZE_MAX);
    auto sched = debug_realloc_sched_new(a, b);
    auto measure = make_scale_graph(bytes);
    place_graph(sched.get(), measure, a);
    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), measure.graph));
    a.context->calls = {};

    // other operations at the same graph size are not the graph the reserve was made for: a reallocation, not an abort
    auto other = make_neg_graph(2 * bytes);
    place_graph(sched.get(), other, a);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), other.graph));
    GGML_ASSERT(a.context->calls.reallocs == 1 && !a.context->calls.size_changed && !a.context->calls.placement_changed);
    check_all_allocated(other.graph);
}

static void test_sched_fit_binds_graph() {
    constexpr size_t bytes = 16;
    auto backend = dummy_backend_init(SIZE_MAX);
    backend.context->backend.iface.graph_compute = [](ggml_backend_t, ggml_cgraph * graph) {
        check_all_allocated(graph);
        return GGML_STATUS_SUCCESS;
    };
    auto sched = dummy_backend_sched_new(backend);
    auto owner = dummy_backend_sched_new(backend);
    auto owner_plan = make_scale_graph(bytes);
    GGML_ASSERT(ggml_backend_sched_reserve(owner.get(), owner_plan.graph));
    auto measure = make_scale_graph(bytes);
    size_t required;
    GGML_ASSERT(ggml_backend_sched_reserve_size(sched.get(), measure.graph, &required));
    ggml_backend_sched_reset(sched.get());
    GGML_ASSERT(ggml_backend_sched_share_compute_buffers(sched.get(), owner.get()));
    GGML_ASSERT(required == ggml_backend_sched_get_buffer_size(owner.get(), &backend.context->backend));
    backend.context->calls = {};

    auto fit = make_scale_graph(bytes / 2);
    GGML_ASSERT(ggml_backend_sched_fit_graph(sched.get(), fit.graph));
    check_all_allocated(fit.graph);
    GGML_ASSERT(fit.graph->leafs[0]->buffer && fit.graph->leafs[0]->data);
    backend.context->calls.check_idle();

    // If is_alloc was not set, compute would split the graph again and replace its uid.
    const auto uid = fit.graph->uid;
    GGML_ASSERT(ggml_backend_sched_graph_compute_async(sched.get(), fit.graph) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(fit.graph->uid == uid);

    ggml_backend_sched_reset(sched.get());
    auto next = make_scale_graph(bytes);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), next.graph));
    check_all_allocated(next.graph);
    backend.context->calls.check_idle();
}

static void test_shared_buffers() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);

    auto [ctx_src, graph_src, ctx_src_ptr] = make_context();
    ggml_tensor * src_out = make_scale_graph(ctx_src, graph_src, 16);

    ggml_backend_sched_ptr src = dummy_backend_sched_new(backend);
    GGML_ASSERT(ggml_backend_sched_reserve(src.get(), graph_src));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(src.get(), graph_src));
    const size_t shared_size = backend.context->allocated_total();
    GGML_ASSERT(shared_size > 0);

    auto [ctx_dst, graph_dst, ctx_dst_ptr] = make_context();
    ggml_tensor * dst_out = make_scale_graph(ctx_dst, graph_dst, 8);

    ggml_backend_sched_ptr dst = dummy_backend_sched_new(backend);
    GGML_ASSERT(ggml_backend_sched_share_compute_buffers(dst.get(), src.get()));
    GGML_ASSERT(ggml_backend_sched_reserve(dst.get(), graph_dst));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(dst.get(), graph_dst));
    GGML_ASSERT(backend.context->allocated_total() == shared_size);
    GGML_ASSERT(src_out->buffer == dst_out->buffer);

    // Schedulers keep independent allocation plans.
    ggml_backend_sched_reset(src.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(src.get(), graph_src));

    auto [ctx_big, graph_big, ctx_big_ptr] = make_context();
    ggml_tensor * big_out = make_scale_graph(ctx_big, graph_big, 64);

    // A larger reservation detaches from shared buffers.
    ggml_backend_sched_ptr big = dummy_backend_sched_new(backend);
    GGML_ASSERT(ggml_backend_sched_share_compute_buffers(big.get(), src.get()));
    GGML_ASSERT(ggml_backend_sched_reserve(big.get(), graph_big));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(big.get(), graph_big));
    GGML_ASSERT(big_out->buffer != src_out->buffer);
    GGML_ASSERT(backend.context->allocated_total() > shared_size);

    big.reset();
    GGML_ASSERT(backend.context->allocated_total() == shared_size);
    // Freeing the source does not invalidate the destination.
    src.reset();
    GGML_ASSERT(backend.context->allocated_total() == shared_size);
    ggml_backend_sched_reset(dst.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(dst.get(), graph_dst));
    GGML_ASSERT(backend.context->allocated_total() == shared_size);
    dst.reset();
    GGML_ASSERT(backend.context->allocated_total() == 0);
}

static test_context_with_graph make_chunk_graph(size_t first, size_t second) {
    auto result = make_context();
    auto * a = make_input_with_size(result.ctx, first);
    auto * b = make_input_with_size(result.ctx, second);
    auto * out = ggml_add(result.ctx, ggml_view_1d(result.ctx, a, b->ne[0], 0), b);
    ggml_set_output(out);
    ggml_build_forward_expand(result.graph, out);
    return result;
}

static void test_bounded_restore(size_t full_first) {
    constexpr size_t chunk = 32;
    dummy_backend backend = dummy_backend_init(chunk, 4);
    auto owner = dummy_backend_sched_new(backend);
    auto borrower = dummy_backend_sched_new(backend);
    constexpr size_t full_second = 16;
    constexpr size_t live_chunk = 20;
    auto full = make_chunk_graph(full_first, full_second);
    GGML_ASSERT(ggml_backend_sched_reserve(owner.get(), full.graph));
    const size_t full_size = backend.context->allocated_total();
    GGML_ASSERT(ggml_backend_sched_share_compute_buffers(borrower.get(), owner.get()));
    GGML_ASSERT(ggml_backend_sched_has_buffer_sizes(borrower.get(), &full_size));

    bool needs_growth;
    auto same = make_chunk_graph(full_first, full_second);
    GGML_ASSERT(ggml_backend_sched_try_reserve(borrower.get(), same.graph, &needs_growth) && !needs_growth);
    GGML_ASSERT(backend.context->allocated_total() == full_size);

    // A wider second chunk would detach. A bounded reserve must leave the borrower on the original storage.
    auto probe = make_chunk_graph(live_chunk, live_chunk);
    GGML_ASSERT(!ggml_backend_sched_try_reserve(borrower.get(), probe.graph, &needs_growth) && needs_growth);
    GGML_ASSERT(backend.context->allocated_total() == full_size);
    ggml_backend_sched_reset(borrower.get());
    auto live = make_chunk_graph(live_chunk, live_chunk);
    GGML_ASSERT(ggml_backend_sched_reserve(borrower.get(), live.graph));
    const size_t live_size = 2 * live_chunk;
    GGML_ASSERT(backend.context->allocated_total() == full_size + live_size);
    GGML_ASSERT(ggml_backend_sched_has_buffer_sizes(borrower.get(), &full_size) == (live_size >= full_size));
    const auto buffers = backend.context->buffers;

    // Even when the totals match, the original first chunk no longer fits.
    auto restore = make_chunk_graph(full_first, full_second);
    GGML_ASSERT(!ggml_backend_sched_try_reserve(borrower.get(), restore.graph, &needs_growth) && needs_growth);
    GGML_ASSERT(backend.context->buffers == buffers);
    ggml_backend_sched_reset(borrower.get());
    auto next = make_chunk_graph(live_chunk, full_second);
    GGML_ASSERT(ggml_backend_sched_reserve(borrower.get(), next.graph));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(borrower.get(), next.graph));
    GGML_ASSERT(backend.context->buffers == buffers);
}

static void test_shared_buffers_tensor_extras(size_t max_buffer_size) {
    dummy_backend backend = dummy_backend_init(max_buffer_size);
    backend.context->buffer_interface.init_tensor = dummy_backend_buffer_init_tensor_extra;
    backend.context->buffer_interface.reset = dummy_backend_buffer_reset_extras;

    auto [ctx_src, graph_src, ctx_src_ptr] = make_context();
    ggml_tensor * src_a = make_input_with_size(ctx_src, 16);
    ggml_tensor * src_b = make_input_with_size(ctx_src, 16);
    ggml_tensor * src_out = ggml_add(ctx_src, src_a, src_b);
    ggml_set_output(src_out);
    ggml_build_forward_expand(graph_src, src_out);

    auto src = dummy_backend_sched_new(backend);
    GGML_ASSERT(ggml_backend_sched_reserve(src.get(), graph_src));
    // Put the reset callback on the last chunk to check every backing buffer.
    for (size_t i = 0; i + 1 < backend.context->buffers.size(); ++i) {
        backend.context->buffers[i]->iface.reset = nullptr;
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(src.get(), graph_src));
    const size_t src_size = backend.context->allocated_total();

    auto [ctx_dst, graph_dst, ctx_dst_ptr] = make_context();
    ggml_tensor * dst_out = ggml_add(ctx_dst, make_input_with_size(ctx_dst, 8), make_input_with_size(ctx_dst, 8));
    ggml_set_output(dst_out);
    ggml_build_forward_expand(graph_dst, dst_out);

    auto dst = dummy_backend_sched_new(backend);
    const bool shared = ggml_backend_sched_share_compute_buffers(dst.get(), src.get());
    GGML_ASSERT(ggml_backend_sched_reserve(dst.get(), graph_dst));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(dst.get(), graph_dst));

    // The target can reuse its graph without initializing its tensor extras again.
    for (ggml_tensor * tensor : { src_a, src_b, src_out }) {
        auto * extra = (dummy_tensor_extra *) tensor->extra;
        GGML_ASSERT(extra->offset == (uintptr_t) tensor->data - (uintptr_t) alloc_base);
        GGML_ASSERT(extra->size == ggml_nbytes(tensor));
    }
    GGML_ASSERT(!shared);
    GGML_ASSERT(dst_out->buffer != src_out->buffer);

    dst.reset();
    GGML_ASSERT(backend.context->allocated_total() == src_size);
    src.reset();
    GGML_ASSERT(backend.context->allocated_total() == 0);
    GGML_ASSERT(backend.context->tensor_extras.empty());
}

static void run(const char * name, void (*f)()) {
    printf("%s ", name);
    fflush(stdout);
    f();
    printf("PASSED\n");
}

int main() {
    run("test_max_size_too_many_tensors", test_max_size_too_many_tensors);
    run("test_max_size_tensor_too_large", test_max_size_tensor_too_large);
    run("test_tensor_larger_than_max_size", test_tensor_larger_than_max_size);
    run("test_context_alloc_trailing_views(32, false)", []() { test_context_alloc_trailing_views(32, false); });
    run("test_context_alloc_trailing_views(40, false)", []() { test_context_alloc_trailing_views(40, false); });
    run("test_context_alloc_trailing_views(40, true)", []() { test_context_alloc_trailing_views(40, true); });
    run("test_not_enough_chunks", test_not_enough_chunks);
    run("test_fill_leftover_space", test_fill_leftover_space);
    run("test_view_inplace", test_view_inplace);
    run("test_reuse_and_free", test_reuse_and_free);
    run("test_merge_free_block(32)", []() { test_merge_free_block(32); });
    run("test_merge_free_block(SIZE_MAX)", []() { test_merge_free_block(SIZE_MAX); });
    run("test_prefer_already_allocated_memory", test_prefer_already_allocated_memory);
    run("test_multiple_buffer_types", test_multiple_buffer_types);
    run("test_buffer_size_zero", test_buffer_size_zero);
    run("test_reallocation", test_reallocation);
    run("test_graph_optimize_alloc_dep", test_graph_optimize_alloc_dep);
    run("test_buft_alloc_buffer_n_single_buffer", test_buft_alloc_buffer_n_single_buffer);
    run("test_buft_alloc_buffer_n_multi_buffer", test_buft_alloc_buffer_n_multi_buffer);
    run("test_buft_alloc_buffer_n_zero_size", test_buft_alloc_buffer_n_zero_size);
    run("test_buft_alloc_buffer_n_already_allocated", test_buft_alloc_buffer_n_already_allocated);
    run("test_buft_alloc_buffer_n_views", test_buft_alloc_buffer_n_views);
    run("test_alloc_ctx_tensors_from_buft_size_matches", test_alloc_ctx_tensors_from_buft_size_matches);
    run("test_buft_alloc_buffer_n_custom_override", test_buft_alloc_buffer_n_custom_override);
    run("test_buft_get_alloc_size_n_single_buffer", test_buft_get_alloc_size_n_single_buffer);
    run("test_buft_get_alloc_size_n_multi_buffer", test_buft_get_alloc_size_n_multi_buffer);
    run("test_buft_get_alloc_size_n_single_tensor_exceeds_max", test_buft_get_alloc_size_n_single_tensor_exceeds_max);
    run("test_buft_get_alloc_size_n_zero_size", test_buft_get_alloc_size_n_zero_size);
    run("test_buft_get_alloc_size_n_already_allocated", test_buft_get_alloc_size_n_already_allocated);
    run("test_buft_get_alloc_size_n_views", test_buft_get_alloc_size_n_views);
    run("test_buft_get_alloc_size_n_n_tensors_zero", test_buft_get_alloc_size_n_n_tensors_zero);
    run("test_buft_get_alloc_size_n_alignment", test_buft_get_alloc_size_n_alignment);
    run("test_buft_get_alloc_size_n_custom_override", test_buft_get_alloc_size_n_custom_override);
    run("test_buft_get_alloc_size_n_custom_override_ctx_size", test_buft_get_alloc_size_n_custom_override_ctx_size);
    run("test_buft_get_alloc_size_n_does_not_allocate", test_buft_get_alloc_size_n_does_not_allocate);
    run("test_gallocr_fit_size_only", test_gallocr_fit_size_only);
    run("test_sched_fit_refuses_growth", test_sched_fit_refuses_growth);
    run("test_sched_fit_refuses_placement", test_sched_fit_refuses_placement);
    run("test_sched_fit_restores_graph_size", test_sched_fit_restores_graph_size);
    run("test_sched_realloc_after_reserve_aborts", test_sched_realloc_after_reserve_aborts);
    run("test_sched_realloc_after_own_plan", test_sched_realloc_after_own_plan);
    run("test_sched_realloc_after_reserve_of_other_ops", test_sched_realloc_after_reserve_of_other_ops);
    run("test_sched_fit_binds_graph", test_sched_fit_binds_graph);
    run("test_shared_buffers", test_shared_buffers);
    run("test_bounded_restore(smaller total)", []() { test_bounded_restore(32); });
    run("test_bounded_restore(equal total)", []() { test_bounded_restore(24); });
    run("test_shared_buffers_tensor_extras(SIZE_MAX)", []() { test_shared_buffers_tensor_extras(SIZE_MAX); });
    run("test_shared_buffers_tensor_extras(16)", []() { test_shared_buffers_tensor_extras(16); });
    return 0;
}
