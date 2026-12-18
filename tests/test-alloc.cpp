#include "ggml-alloc.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-impl.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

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

struct dummy_backend_context {
    size_t max_buffer_size = 64;
    size_t alignment       = 8;

    ggml_backend_buffer_i              buffer_interface;
    ggml_backend_device                device;
    ggml_backend                       backend;
    std::vector<ggml_backend_buffer_t> buffers;
    std::unordered_map<ggml_backend_buffer_t, dummy_tensor_extra_pool> tensor_extras;

    size_t n_alloc = 0;
    size_t peak_total = 0;

    bool custom_alloc_buffer_n_called   = false;
    bool custom_get_alloc_size_n_called = false;

    int                        n_sync    = 0;       // ggml_backend_synchronize calls
    ggml_backend_buffer_type_t host_buft = nullptr; // the device's host buffer type (e.g. a GPU's pinned memory)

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
    ggml_backend_buffer_t & buffer = ctx->buffers.emplace_back();
    ctx->n_alloc++;
    buffer                         = ggml_backend_buffer_init(buft, ctx->buffer_interface, ctx, size);
    ctx->peak_total                = std::max(ctx->peak_total, ctx->allocated_total());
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

    b.buffer_type.device              = &b.context->device;
    b.buffer_type.context             = b.context.get();
    b.buffer_type.iface.get_name      = dummy_backend_buffer_type_get_name;
    b.buffer_type.iface.alloc_buffer  = dummy_backend_buffer_type_alloc_buffer;
    b.buffer_type.iface.get_alignment = dummy_backend_buffer_type_get_alignment;
    b.buffer_type.iface.get_max_size  = dummy_backend_buffer_type_get_max_size;
    b.buffer_type.iface.is_host       = dummy_backend_buffer_type_is_host;
    return b;
}

static ggml_backend_sched_ptr dummy_backend_sched_new(dummy_backend & b) {
    ggml_backend_t             backends[] = { &b.context->backend };
    ggml_backend_buffer_type_t bufts[]    = { &b.buffer_type };
    return ggml_backend_sched_ptr(ggml_backend_sched_new(backends, bufts, 1, 64, false, false));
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

//
// scheduler: before the allocator replaces a compute buffer, it synchronizes the backends that may still access it

static void sync_count_backend_synchronize(ggml_backend_t backend) {
    ((dummy_backend_context *) backend->context)->n_sync++;
}

static ggml_backend_buffer_type_t sync_count_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    return ((dummy_backend_context *) dev->context)->host_buft;
}

static bool sync_count_device_supports_no_op(ggml_backend_dev_t /*dev*/, const ggml_tensor * /*x*/) {
    return false;
}

// gpu: computes nothing here, but its host buffer type is the one the CPU backend computes on (the pinned host buffer of
// llama_context's CPU compute buffer), and it may copy from it asynchronously; other: computes nothing and touches no
// buffer of the CPU backend; cpu: runs the graph
struct sync_count_backends {
    dummy_backend gpu   = dummy_backend_init(SIZE_MAX);
    dummy_backend other = dummy_backend_init(SIZE_MAX);
    dummy_backend cpu   = dummy_backend_init(SIZE_MAX);

    sync_count_backends() {
        for (dummy_backend * b : { &gpu, &other, &cpu }) {
            b->context->backend.iface.synchronize = sync_count_backend_synchronize;
        }
        gpu.context->device.iface.supports_op           = sync_count_device_supports_no_op;
        other.context->device.iface.supports_op         = sync_count_device_supports_no_op;
        gpu.context->device.iface.get_host_buffer_type  = sync_count_device_get_host_buffer_type;
        gpu.context->host_buft                          = &cpu.buffer_type;
    }

    ggml_backend_sched_ptr sched_new() {
        ggml_backend_t             backends[] = { &gpu.context->backend, &other.context->backend, &cpu.context->backend };
        ggml_backend_buffer_type_t bufts[]    = { &gpu.buffer_type, &other.buffer_type, &cpu.buffer_type };
        return ggml_backend_sched_ptr(ggml_backend_sched_new(backends, bufts, 3, 64, false, false));
    }

    void reset_counts() {
        gpu.context->n_sync = other.context->n_sync = cpu.context->n_sync = 0;
    }
};

// two nodes, so the reallocation after the one-node graph changes the graph size (expected under GGML_SCHED_NO_REALLOC)
static ggml_tensor * make_scale2_graph(ggml_context * ctx, ggml_cgraph * graph, size_t size_bytes) {
    ggml_tensor * out = ggml_scale(ctx, ggml_scale(ctx, make_input_with_size(ctx, size_bytes), 2.0f), 2.0f);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
    return out;
}

static void test_sched_sync_before_buffer_grows() {
    sync_count_backends b;
    ggml_backend_sched_ptr sched = b.sched_new();

    auto [ctx_small, graph_small, ctx_small_ptr] = make_context();
    make_scale_graph(ctx_small, graph_small, 16);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph_small));
    GGML_ASSERT(b.cpu.context->allocated_total() > 0);
    GGML_ASSERT(b.gpu.context->allocated_total() == 0);

    // a larger graph: the CPU buffer grows while the gpu backend may still copy from it
    auto [ctx_big, graph_big, ctx_big_ptr] = make_context();
    make_scale2_graph(ctx_big, graph_big, 4096);
    ggml_backend_sched_reset(sched.get());
    b.reset_counts();
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph_big));

    GGML_ASSERT(b.cpu.context->n_sync > 0);   // computes on the buffer
    GGML_ASSERT(b.gpu.context->n_sync > 0);   // the buffer's type is its host buffer type
    GGML_ASSERT(b.other.context->n_sync == 0); // never reaches the buffer: its work overlaps the reallocation

    // a graph that fits the buffers: no synchronization
    ggml_backend_sched_reset(sched.get());
    b.reset_counts();
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph_small));
    GGML_ASSERT(b.cpu.context->n_sync == 0 && b.gpu.context->n_sync == 0 && b.other.context->n_sync == 0);
}

// a scheduler that leaves the compute buffers it shares (graph cache) frees them with the last reference: the backends
// that may access them are synchronized first, the gpu backend for the CPU buffer included
static void test_sched_sync_before_shared_buffers_detach() {
    sync_count_backends b;
    ggml_backend_sched_ptr src = b.sched_new();

    auto [ctx_src, graph_src, ctx_src_ptr] = make_context();
    make_scale_graph(ctx_src, graph_src, 16);
    GGML_ASSERT(ggml_backend_sched_reserve(src.get(), graph_src));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(src.get(), graph_src));

    ggml_backend_sched_ptr big = b.sched_new();
    GGML_ASSERT(ggml_backend_sched_share_compute_buffers(big.get(), src.get()));

    auto [ctx_big, graph_big, ctx_big_ptr] = make_context();
    make_scale2_graph(ctx_big, graph_big, 4096);
    b.reset_counts();
    GGML_ASSERT(ggml_backend_sched_alloc_graph(big.get(), graph_big));

    // every buffer is released on the detach, so each backend that computes on one is synchronized too (other included)
    GGML_ASSERT(b.cpu.context->n_sync > 0);
    GGML_ASSERT(b.gpu.context->n_sync > 0);
}

// ggml_backend_sched_set_replan_shrink: a graph far smaller than the plan is planned anew, and so is the larger graph after
// it; neither is reported to the realloc callback as a reservation that fell short (same graph size). The policy is off
// while reallocations are checked (GGML_SCHED_NO_REALLOC): then neither graph reallocates
struct realloc_counts {
    int n_same = 0;
    int n_diff = 0;
};

static void realloc_count_cb(ggml_backend_sched_t /*sched*/, ggml_cgraph * /*graph*/, bool backend_ids_changed, bool graph_size_changed,
                             void * user_data) {
    if (backend_ids_changed) {
        return;
    }
    realloc_counts * c = (realloc_counts *) user_data;
    (graph_size_changed ? c->n_diff : c->n_same)++;
}

static void test_sched_replan_shrink_not_reported() {
    sync_count_backends b;
    ggml_backend_sched_ptr sched = b.sched_new();

    realloc_counts counts;
    ggml_backend_sched_set_realloc_callback(sched.get(), realloc_count_cb, &counts);
    ggml_backend_sched_set_replan_shrink(sched.get(), true);

    // the shrink policy needs a graph at least 64 MiB below the plan (GGML_GALLOCR_REPLAN_SHRINK_MIN); dummy buffers
    // allocate nothing
    const size_t big_size   = (size_t) 256*1024*1024;
    const size_t small_size = (size_t) 1024*1024;

    auto [ctx_big, graph_big, ctx_big_ptr] = make_context();
    make_scale_graph(ctx_big, graph_big, big_size);
    auto [ctx_small, graph_small, ctx_small_ptr] = make_context();
    ggml_tensor * small_out = make_scale_graph(ctx_small, graph_small, small_size);

    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph_big));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph_big));
    counts = {};

    for (int i = 0; i < 3; ++i) {
        ggml_backend_sched_reset(sched.get());
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph_small));
        GGML_ASSERT(small_out->data != nullptr);
        ggml_backend_sched_reset(sched.get());
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph_big));
    }
    GGML_ASSERT(counts.n_same == 0);
    GGML_ASSERT(counts.n_diff == 0);
}

static int device_alloc_deps_calls = 0;

static void test_device_graph_alloc_deps(ggml_backend_dev_t /*dev*/, ggml_cgraph * graph, ggml_backend_graph_optimize_params * params) {
    device_alloc_deps_calls++;
    GGML_ASSERT(graph->n_nodes == 3);
    if (graph->nodes[1]->op == GGML_OP_SCALE) {
        params->add_alloc_dep(params->user_data, graph->nodes[0], graph->nodes[2]);
    }
}

static const char * test_reg_get_name(ggml_backend_reg_t /*reg*/) {
    return "dummy_reg";
}

static void * test_reg_get_proc_address(ggml_backend_reg_t /*reg*/, const char * name) {
    return strcmp(name, GGML_BACKEND_DEV_GRAPH_ALLOC_DEPS) == 0 ? (void *) test_device_graph_alloc_deps : nullptr;
}

static void test_device_graph_alloc_deps_per_chain(ggml_backend_dev_t /*dev*/, ggml_cgraph * graph,
                                                   ggml_backend_graph_optimize_params * params) {
    device_alloc_deps_calls++;
    GGML_ASSERT(graph->n_nodes == 3 && graph->n_leafs == 1);
    ggml_tensor * kept = graph->nodes[1]->op == GGML_OP_SCALE ? graph->nodes[0] : graph->leafs[0];
    params->add_alloc_dep(params->user_data, kept, graph->nodes[2]);
}

static void * test_reg_get_per_chain_proc_address(ggml_backend_reg_t /*reg*/, const char * name) {
    return strcmp(name, GGML_BACKEND_DEV_GRAPH_ALLOC_DEPS) == 0 ? (void *) test_device_graph_alloc_deps_per_chain : nullptr;
}

typedef void * (*reg_proc_lookup)(ggml_backend_reg_t, const char *);

static void attach_alloc_deps_reg(dummy_backend & backend, ggml_backend_reg & reg,
                                  reg_proc_lookup get_proc_address = test_reg_get_proc_address) {
    reg.iface.get_name         = test_reg_get_name;
    reg.iface.get_proc_address = get_proc_address;
    backend.context->device.reg = &reg;
}

typedef ggml_tensor * (*chain_op)(ggml_context *, ggml_tensor *);

static ggml_tensor * scale_op(ggml_context * ctx, ggml_tensor * a) {
    return ggml_scale(ctx, a, 2.0f);
}

static void build_chain(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * x[4], chain_op middle) {
    x[0] = make_input_with_size(ctx, 16);
    x[1] = scale_op(ctx, x[0]);
    x[2] = middle(ctx, x[1]);
    x[3] = scale_op(ctx, x[2]);
    ggml_set_output(x[3]);
    ggml_build_forward_expand(graph, x[3]);
}

static void build_scale_chain(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * x[4]) {
    build_chain(ctx, graph, x, scale_op);
}

static bool gallocr_reuses_allocation(bool device_alloc_deps) {
    auto [ctx, graph, ctx_ptr] = make_context();
    ggml_tensor * x[4];
    build_scale_chain(ctx, graph, x);

    dummy_backend    backend = dummy_backend_init(SIZE_MAX);
    ggml_backend_reg reg{};
    if (device_alloc_deps) {
        attach_alloc_deps_reg(backend, reg);
    }

    ggml_gallocr_ptr galloc(ggml_gallocr_new(&backend.buffer_type));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
    return x[1]->data == x[2]->data;
}

static void test_device_alloc_deps_keep_tensor_alive() {
    device_alloc_deps_calls = 0;
    GGML_ASSERT(gallocr_reuses_allocation(false));
    GGML_ASSERT(device_alloc_deps_calls == 0);
    GGML_ASSERT(!gallocr_reuses_allocation(true));
    GGML_ASSERT(device_alloc_deps_calls == 1);
}

struct reuse_chains {
    test_context_with_graph sqr;
    test_context_with_graph scale;
    ggml_tensor *           sqr_x[4];
    ggml_tensor *           x[4];
};

static reuse_chains build_reuse_chains() {
    reuse_chains chains{ make_context(), make_context(), {}, {} };
    build_chain(chains.sqr.ctx, chains.sqr.graph, chains.sqr_x, ggml_sqr);
    build_scale_chain(chains.scale.ctx, chains.scale.graph, chains.x);
    return chains;
}

static void test_device_alloc_deps_checked_before_layout_reuse() {
    reuse_chains     chains  = build_reuse_chains();
    dummy_backend    backend = dummy_backend_init(SIZE_MAX);
    ggml_backend_reg reg{};
    attach_alloc_deps_reg(backend, reg);

    device_alloc_deps_calls = 0;
    ggml_gallocr_ptr galloc(ggml_gallocr_new(&backend.buffer_type));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), chains.sqr.graph));
    GGML_ASSERT(chains.sqr_x[1]->data == chains.sqr_x[2]->data);
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), chains.scale.graph));
    GGML_ASSERT(chains.x[1]->data != chains.x[2]->data);
    GGML_ASSERT(device_alloc_deps_calls == 2);
}

static void test_device_alloc_deps_checked_before_multi_buffer_reuse() {
    reuse_chains     chains  = build_reuse_chains();
    dummy_backend    backend = dummy_backend_init(SIZE_MAX);
    ggml_backend_reg reg{};
    attach_alloc_deps_reg(backend, reg);

    ggml_backend_buffer_type_t bufts[] = { &backend.buffer_type, &backend.buffer_type };
    ggml_gallocr_ptr           galloc(ggml_gallocr_new_n(bufts, 2));
    GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), chains.sqr.graph, nullptr, nullptr));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), chains.sqr.graph));
    GGML_ASSERT(chains.sqr_x[1]->data == chains.sqr_x[2]->data);
    GGML_ASSERT(!ggml_gallocr_alloc_graph(galloc.get(), chains.scale.graph));
    GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), chains.scale.graph, nullptr, nullptr));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), chains.scale.graph));
    GGML_ASSERT(chains.x[1]->data != chains.x[2]->data);
}

static void test_device_alloc_deps_alternating_graphs_keep_layout() {
    reuse_chains     chains  = build_reuse_chains();
    dummy_backend    backend = dummy_backend_init(SIZE_MAX);
    ggml_backend_reg reg{};
    attach_alloc_deps_reg(backend, reg, test_reg_get_per_chain_proc_address);

    test_context_with_graph sqr_again = make_context();
    ggml_tensor *           sqr_again_x[4];
    build_chain(sqr_again.ctx, sqr_again.graph, sqr_again_x, ggml_sqr);

    ggml_gallocr_ptr galloc(ggml_gallocr_new(&backend.buffer_type));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), chains.sqr.graph));
    GGML_ASSERT(chains.sqr_x[1]->data == chains.sqr_x[2]->data);
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), chains.scale.graph));
    GGML_ASSERT(chains.x[1]->data != chains.x[2]->data);
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), sqr_again.graph));
    GGML_ASSERT(sqr_again_x[1]->data != sqr_again_x[2]->data);
}

static void test_device_alloc_deps_alternating_graphs_keep_multi_buffer_layout() {
    reuse_chains     chains  = build_reuse_chains();
    dummy_backend    backend = dummy_backend_init(SIZE_MAX);
    ggml_backend_reg reg{};
    attach_alloc_deps_reg(backend, reg, test_reg_get_per_chain_proc_address);

    ggml_backend_buffer_type_t bufts[] = { &backend.buffer_type, &backend.buffer_type };
    ggml_gallocr_ptr           galloc(ggml_gallocr_new_n(bufts, 2));
    GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), chains.sqr.graph, nullptr, nullptr));
    GGML_ASSERT(!ggml_gallocr_alloc_graph(galloc.get(), chains.scale.graph));
    GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), chains.scale.graph, nullptr, nullptr));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), chains.scale.graph));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), chains.sqr.graph));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), chains.scale.graph));
}

static void test_device_alloc_deps_called_once_per_reg() {
    auto [ctx, graph, ctx_ptr] = make_context();
    ggml_tensor * x[4];
    build_scale_chain(ctx, graph, x);

    dummy_backend    first  = dummy_backend_init(SIZE_MAX);
    dummy_backend    second = dummy_backend_init(SIZE_MAX);
    ggml_backend_reg reg{};
    attach_alloc_deps_reg(first, reg);
    attach_alloc_deps_reg(second, reg);

    ggml_backend_buffer_type_t bufts[] = { &first.buffer_type, &second.buffer_type };
    ggml_gallocr_ptr           galloc(ggml_gallocr_new_n(bufts, 2));
    device_alloc_deps_calls = 0;
    GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, nullptr, nullptr));
    GGML_ASSERT(device_alloc_deps_calls == 1);
}

static void test_device_alloc_deps_skip_device_rejecting_buft() {
    auto [ctx, graph, ctx_ptr] = make_context();
    ggml_tensor * x[4];
    build_scale_chain(ctx, graph, x);

    dummy_backend    backend = dummy_backend_init(SIZE_MAX);
    dummy_backend    owner   = dummy_backend_init(SIZE_MAX);
    ggml_backend_reg reg{};
    attach_alloc_deps_reg(owner, reg);
    backend.buffer_type.device = &owner.context->device;
    GGML_ASSERT(!ggml_backend_dev_supports_buft(backend.buffer_type.device, &backend.buffer_type));

    device_alloc_deps_calls = 0;
    ggml_gallocr_ptr galloc(ggml_gallocr_new(&backend.buffer_type));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
    GGML_ASSERT(device_alloc_deps_calls == 0);
    GGML_ASSERT(x[1]->data == x[2]->data);
}

static void test_device_alloc_deps_not_used_by_sched() {
    auto [ctx, graph, ctx_ptr] = make_context();
    ggml_tensor * x[4];
    build_scale_chain(ctx, graph, x);

    dummy_backend    backend = dummy_backend_init(SIZE_MAX);
    ggml_backend_reg reg{};
    attach_alloc_deps_reg(backend, reg);

    device_alloc_deps_calls = 0;
    ggml_backend_sched_ptr sched = dummy_backend_sched_new(backend);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    GGML_ASSERT(device_alloc_deps_calls == 0);
    GGML_ASSERT(x[1]->data == x[2]->data);
}

static const char * const FUSION_COUNTER_PROC = "ggml_backend_cuda_nvrtc_fusion_count";
static const char * const FUSION_CACHE_PROC   = "ggml_backend_cuda_nvrtc_alloc_deps_cache_stats";
static const int64_t      FUSION_REPLAY_WIDE_ROWS   = 48;
static const int64_t      FUSION_REPLAY_NARROW_ROWS = 12;
static const int64_t      FUSION_CACHE_KEPT_ROWS    = 1000;
static const int64_t      FUSION_CACHE_FILL_ROWS    = 2000;
static const int64_t      FUSION_ROW_SIZE     = 64;
static const int64_t      FUSION_WIDE_ROWS    = 64;
static const int64_t      FUSION_NARROW_ROWS  = 8;
static const int64_t      FUSION_SIDE_ROWS    = 16;
static const int64_t      FUSION_BIAS_ROWS    = 1;
static const size_t       FUSION_GRAPH_SIZE   = 16;
static const float        FUSION_VALUE_STEP   = 0.37f;
static const float        FUSION_VALUE_SCALE  = 2.0f;

using fusion_counter_fn     = uint64_t (*)(ggml_backend_t);
using fusion_cache_stats_fn = void (*)(uint64_t *, uint64_t *, uint64_t *);

struct fusion_device {
    ggml_backend_ptr      backend;
    fusion_counter_fn     counter     = nullptr;
    fusion_cache_stats_fn cache_stats = nullptr;
};

struct fusion_cache_stats {
    uint64_t hits     = 0;
    uint64_t misses   = 0;
    uint64_t capacity = 0;
};

struct fusion_inputs {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor *           main = nullptr;
    ggml_tensor *           side = nullptr;
};

struct fusion_graph {
    ggml_context_ptr ctx;
    ggml_cgraph *    graph = nullptr;
    ggml_tensor *    out   = nullptr;
};

struct fusion_run {
    uint64_t           fused = 0;
    std::vector<float> values;
};

static fusion_device find_fusion_device() {
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev     = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg     = ggml_backend_dev_backend_reg(dev);
        void *             counter = ggml_backend_reg_get_proc_address(reg, FUSION_COUNTER_PROC);
        void *             stats   = ggml_backend_reg_get_proc_address(reg, FUSION_CACHE_PROC);
        if (counter != nullptr && stats != nullptr) {
            return { ggml_backend_ptr(ggml_backend_dev_init(dev, nullptr)), (fusion_counter_fn) counter,
                     (fusion_cache_stats_fn) stats };
        }
    }
    return {};
}

static void fill_fusion_tensor(ggml_tensor * t, float offset) {
    std::vector<float> values(ggml_nelements(t));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = FUSION_VALUE_SCALE * std::sin(FUSION_VALUE_STEP * ((float) i + offset));
    }
    ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
}

static fusion_inputs make_unallocated_fusion_inputs(int64_t rows) {
    ggml_init_params params = { 2 * ggml_tensor_overhead(), nullptr, true };
    fusion_inputs in;
    in.ctx  = ggml_context_ptr(ggml_init(params));
    in.main = ggml_new_tensor_2d(in.ctx.get(), GGML_TYPE_F32, FUSION_ROW_SIZE, rows);
    in.side = ggml_new_tensor_2d(in.ctx.get(), GGML_TYPE_F32, FUSION_ROW_SIZE, FUSION_SIDE_ROWS);
    return in;
}

static fusion_inputs make_fusion_inputs(const fusion_device & dev, int64_t rows) {
    fusion_inputs in = make_unallocated_fusion_inputs(rows);
    in.buffer = ggml_backend_buffer_ptr(ggml_backend_alloc_ctx_tensors(in.ctx.get(), dev.backend.get()));
    fill_fusion_tensor(in.main, 0.0f);
    fill_fusion_tensor(in.side, 1.0f);
    return in;
}

static fusion_cache_stats read_cache_stats(const fusion_device & dev) {
    fusion_cache_stats stats;
    dev.cache_stats(&stats.hits, &stats.misses, &stats.capacity);
    return stats;
}

static fusion_graph build_fusion_graph(const fusion_inputs & in, chain_op activation = ggml_gelu) {
    ggml_init_params params = { FUSION_GRAPH_SIZE * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    fusion_graph g;
    g.ctx = ggml_context_ptr(ggml_init(params));
    ggml_context * ctx       = g.ctx.get();
    ggml_tensor *  head      = ggml_soft_max(ctx, in.main);
    ggml_tensor *  activated = activation(ctx, ggml_cont(ctx, head));
    ggml_tensor *  side      = ggml_soft_max(ctx, in.side);
    ggml_tensor *  bias      = ggml_view_2d(ctx, side, FUSION_ROW_SIZE, FUSION_BIAS_ROWS, side->nb[1], 0);
    g.out                    = ggml_add(ctx, activated, bias);
    ggml_set_output(g.out);
    g.graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(g.graph, g.out);
    return g;
}

static fusion_run compute_fusion_graph(const fusion_device & dev, ggml_gallocr_t galloc, const fusion_graph & g) {
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, g.graph));
    fusion_run r;
    const uint64_t before = dev.counter(dev.backend.get());
    GGML_ASSERT(ggml_backend_graph_compute(dev.backend.get(), g.graph) == GGML_STATUS_SUCCESS);
    r.fused = dev.counter(dev.backend.get()) - before;
    r.values.resize(ggml_nelements(g.out));
    ggml_backend_tensor_get(g.out, r.values.data(), 0, ggml_nbytes(g.out));
    return r;
}

struct fusion_graph_pair {
    fusion_graph wide;
    fusion_graph narrow;
};

static fusion_graph_pair build_fusion_graph_pair(const fusion_inputs & wide, const fusion_inputs & narrow) {
    return { build_fusion_graph(wide), build_fusion_graph(narrow) };
}

static fusion_run run_narrow_after_wide(const fusion_device & dev, const fusion_graph_pair & graphs) {
    ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(dev.backend.get())));
    compute_fusion_graph(dev, galloc.get(), graphs.wide);
    return compute_fusion_graph(dev, galloc.get(), graphs.narrow);
}

static fusion_run run_narrow_fresh(const fusion_device & dev, const fusion_inputs & narrow) {
    ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(dev.backend.get())));
    fusion_graph     narrow_graph = build_fusion_graph(narrow);
    return compute_fusion_graph(dev, galloc.get(), narrow_graph);
}

static bool fusion_device_missing(const fusion_device & dev) {
    if (!dev.backend) {
        printf("(no device with generated fused kernels) ");
    }
    return !dev.backend;
}

static void expect_same_fused_run(const fusion_run & actual, const fusion_run & expected) {
    GGML_ASSERT(expected.fused > 0);
    GGML_ASSERT(actual.fused == expected.fused);
    GGML_ASSERT(actual.values.size() == expected.values.size());
    GGML_ASSERT(memcmp(actual.values.data(), expected.values.data(), expected.values.size() * sizeof(float)) == 0);
}

static void test_device_alloc_deps_fusion_layout() {
    fusion_device dev = find_fusion_device();
    if (fusion_device_missing(dev)) {
        return;
    }
    fusion_inputs    wide      = make_fusion_inputs(dev, FUSION_WIDE_ROWS);
    fusion_inputs    narrow    = make_fusion_inputs(dev, FUSION_NARROW_ROWS);
    const fusion_run inherited = run_narrow_after_wide(dev, build_fusion_graph_pair(wide, narrow));
    const fusion_run fresh     = run_narrow_fresh(dev, narrow);
    expect_same_fused_run(inherited, fresh);
}

static void test_device_alloc_deps_fusion_layout_after_other_deps() {
    fusion_device dev = find_fusion_device();
    if (fusion_device_missing(dev)) {
        return;
    }
    fusion_inputs           wide   = make_fusion_inputs(dev, FUSION_WIDE_ROWS);
    fusion_inputs           narrow = make_fusion_inputs(dev, FUSION_NARROW_ROWS);
    const fusion_graph_pair graphs = { build_fusion_graph(wide, ggml_floor), build_fusion_graph(narrow) };
    const fusion_run        reused = run_narrow_after_wide(dev, graphs);
    const fusion_run        fresh  = run_narrow_fresh(dev, narrow);
    expect_same_fused_run(reused, fresh);
}

static void plan_fusion_rows(ggml_gallocr_t galloc, int64_t rows) {
    const fusion_inputs in = make_unallocated_fusion_inputs(rows);
    const fusion_graph  g  = build_fusion_graph(in);
    size_t              size = 0;
    ggml_gallocr_reserve_n_size(galloc, g.graph, nullptr, nullptr, &size);
}

static void plan_fusion_row_range(ggml_gallocr_t galloc, int64_t first_rows, int64_t count) {
    for (int64_t i = 0; i < count; ++i) {
        plan_fusion_rows(galloc, first_rows + i);
    }
}

static bool fusion_rows_cached(const fusion_device & dev, ggml_gallocr_t galloc, int64_t rows) {
    const fusion_cache_stats before = read_cache_stats(dev);
    plan_fusion_rows(galloc, rows);
    const fusion_cache_stats after = read_cache_stats(dev);
    return after.hits == before.hits + 1 && after.misses == before.misses;
}

static void test_device_alloc_deps_cache_keeps_recent_entries() {
    fusion_device dev = find_fusion_device();
    if (fusion_device_missing(dev)) {
        return;
    }
    ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(dev.backend.get())));
    const int64_t    capacity = (int64_t) read_cache_stats(dev).capacity;
    plan_fusion_rows(galloc.get(), FUSION_CACHE_KEPT_ROWS);
    plan_fusion_row_range(galloc.get(), FUSION_CACHE_FILL_ROWS, capacity - 1);
    GGML_ASSERT(fusion_rows_cached(dev, galloc.get(), FUSION_CACHE_KEPT_ROWS));
    plan_fusion_rows(galloc.get(), FUSION_CACHE_FILL_ROWS + capacity - 1);
    GGML_ASSERT(fusion_rows_cached(dev, galloc.get(), FUSION_CACHE_KEPT_ROWS));
    GGML_ASSERT(!fusion_rows_cached(dev, galloc.get(), FUSION_CACHE_FILL_ROWS));
}

static void test_device_alloc_deps_replayed_for_new_graphs() {
    fusion_device dev = find_fusion_device();
    if (fusion_device_missing(dev)) {
        return;
    }
    fusion_inputs            wide          = make_fusion_inputs(dev, FUSION_REPLAY_WIDE_ROWS);
    fusion_inputs            narrow        = make_fusion_inputs(dev, FUSION_REPLAY_NARROW_ROWS);
    const fusion_graph_pair  first         = build_fusion_graph_pair(wide, narrow);
    const fusion_graph_pair  second        = build_fusion_graph_pair(wide, narrow);
    const fusion_cache_stats before        = read_cache_stats(dev);
    const fusion_run         planned       = run_narrow_after_wide(dev, first);
    const fusion_cache_stats after_planned = read_cache_stats(dev);
    const fusion_run         replayed      = run_narrow_after_wide(dev, second);
    const fusion_cache_stats after_replay  = read_cache_stats(dev);
    GGML_ASSERT(after_planned.misses > before.misses);
    GGML_ASSERT(after_replay.misses == after_planned.misses);
    GGML_ASSERT(after_replay.hits > after_planned.hits);
    expect_same_fused_run(replayed, planned);
}

static constexpr int64_t fork_join_cols   = 4;
static constexpr int64_t fork_join_narrow = 1;
static constexpr int64_t fork_join_wide   = 2;

// x feeds a chain u -> w and a branch v that is joined last; both orders are valid schedules of one graph
static void build_fork_join(ggml_context * ctx, ggml_cgraph * graph, int64_t rows, bool branch_first) {
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fork_join_cols, rows);
    ggml_set_input(x);
    ggml_tensor * u   = ggml_sin(ctx, x);
    ggml_tensor * w   = ggml_cos(ctx, u);
    ggml_tensor * v   = ggml_sin(ctx, x);
    ggml_tensor * out = ggml_add(ctx, v, w);
    assign_names(ctx);
    if (!branch_first) {
        ggml_build_forward_expand(graph, w);
    }
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
}

// same node count and sizes in another order: the planned offsets belong to other lifetimes
static void test_reordered_graph_same_sizes() {
    dummy_backend    backend = dummy_backend_init(64);
    ggml_gallocr_ptr galloc  = ggml_gallocr_ptr(ggml_gallocr_new(&backend.buffer_type));
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        build_fork_join(ctx, graph, fork_join_narrow, false);
        GGML_ASSERT(ggml_gallocr_reserve(galloc.get(), graph));
        GGML_ASSERT(strcmp(ggml_graph_node(graph, 0)->name, "x1") == 0);
    }
    auto [ctx, graph, ctx_ptr] = make_context();
    build_fork_join(ctx, graph, fork_join_narrow, true);
    GGML_ASSERT(strcmp(ggml_graph_node(graph, 0)->name, "x3") == 0);
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
    check_all_allocated(graph);
    check_no_overlap(graph);
}

static constexpr int64_t view_kind_elements = 8;

// x -> a -> a viewed or reshaped -> out: the two graphs differ only in the kind of the view node
static void build_view_kind(ggml_context * ctx, ggml_cgraph * graph, bool reshape) {
    ggml_tensor * x = make_input_1d(ctx, view_kind_elements);
    ggml_tensor * a = ggml_sin(ctx, x);
    ggml_tensor * v = reshape ? ggml_reshape_1d(ctx, a, view_kind_elements) : ggml_view_1d(ctx, a, view_kind_elements, 0);
    ggml_tensor * out = ggml_cos(ctx, v);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
}

// a view owns no memory, so another view kind of the same source keeps the plan; two buffers make a re-plan visible
static void test_view_kind_keeps_plan() {
    dummy_backend              backend  = dummy_backend_init(64);
    ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &backend.buffer_type };
    ggml_gallocr_ptr           galloc   = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        build_view_kind(ctx, graph, false);
        GGML_ASSERT(ggml_graph_node(graph, 1)->op == GGML_OP_VIEW);
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, nullptr, nullptr));
    }
    auto [ctx, graph, ctx_ptr] = make_context();
    build_view_kind(ctx, graph, true);
    GGML_ASSERT(ggml_graph_node(graph, 1)->op == GGML_OP_RESHAPE);
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
    check_all_allocated(graph);
}

// the sqr plan runs x2 in place on x1; sin may not, so a sin graph of the same sizes re-plans
static void test_inplace_class_change_replans() {
    dummy_backend    backend = dummy_backend_init(SIZE_MAX);
    ggml_gallocr_ptr galloc(ggml_gallocr_new(&backend.buffer_type));
    test_context_with_graph sqr_chain = make_context();
    test_context_with_graph sin_chain = make_context();
    ggml_tensor *           sqr_x[4];
    ggml_tensor *           sin_x[4];
    build_chain(sqr_chain.ctx, sqr_chain.graph, sqr_x, ggml_sqr);
    build_chain(sin_chain.ctx, sin_chain.graph, sin_x, ggml_sin);

    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), sqr_chain.graph));
    GGML_ASSERT(sqr_x[1]->data == sqr_x[2]->data);
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), sin_chain.graph));
    GGML_ASSERT(sin_x[1]->data != sin_x[2]->data);
}

// moves the branch behind the chain for wide graphs only, like a fusion pass gated on the token count
static void order_fork_join_by_width(ggml_backend_t /*backend*/, ggml_cgraph * graph, ggml_backend_graph_optimize_params * /*params*/) {
    GGML_ASSERT(graph->n_nodes == 4);
    if (graph->nodes[0]->ne[1] >= fork_join_wide) {
        std::rotate(graph->nodes, graph->nodes + 1, graph->nodes + 3);
    }
}

// a narrow graph that fits the wide plan must not run on the offsets of the wide order
static void test_sched_width_dependent_order() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.context->backend.iface.graph_optimize = order_fork_join_by_width;
    ggml_backend_sched_ptr sched = dummy_backend_sched_new(backend);
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        build_fork_join(ctx, graph, fork_join_wide, true);
        GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
        GGML_ASSERT(strcmp(ggml_graph_node(graph, 0)->name, "x1") == 0);
    }
    auto [ctx, graph, ctx_ptr] = make_context();
    build_fork_join(ctx, graph, fork_join_narrow, true);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    GGML_ASSERT(strcmp(ggml_graph_node(graph, 0)->name, "x3") == 0);
    check_all_allocated(graph);
    check_no_overlap(graph);
}

#ifdef _WIN32
static void set_env(const char * name, const char * value) { _putenv_s(name, value ? value : ""); }
#else
static void set_env(const char * name, const char * value) {
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
}
#endif

// sets an environment variable for the lifetime of the object and restores the previous value
struct scoped_env {
    std::string name;
    std::string previous;
    bool        had_previous;

    scoped_env(const char * name, const char * value) : name(name) {
        const char * old = getenv(name);
        had_previous = old != nullptr;
        previous     = old ? old : "";
        set_env(name, value);
    }
    ~scoped_env() { set_env(name.c_str(), had_previous ? previous.c_str() : nullptr); }
};

// n0 = sqr(a); out = add(v, b) with v a view of n0, or out = add(n0, v) with v a view of the placed leaf b
static ggml_tensor * build_view_source_graph(ggml_context * ctx, ggml_cgraph * graph, bool view_of_leaf, size_t size_bytes = 64) {
    ggml_tensor * a   = make_input_with_size(ctx, size_bytes);
    ggml_tensor * b   = make_input_with_size(ctx, size_bytes);
    ggml_tensor * n0  = ggml_sqr(ctx, a);
    ggml_tensor * v   = ggml_view_1d(ctx, view_of_leaf ? b : n0, a->ne[0], 0);
    ggml_tensor * out = view_of_leaf ? ggml_add(ctx, n0, v) : ggml_add(ctx, v, b);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
    return v;
}

static void count_realloc(ggml_backend_sched_t, ggml_cgraph *, bool, bool, void * user_data) {
    ++*(int *) user_data;
}

static ggml_backend_sched_ptr dummy_backend_pair_sched_new(dummy_backend & first, dummy_backend & second) {
    ggml_backend_t             backends[] = { &first.context->backend, &second.context->backend };
    ggml_backend_buffer_type_t bufts[]    = { &first.buffer_type, &second.buffer_type };
    return ggml_backend_sched_ptr(ggml_backend_sched_new(backends, bufts, 2, 64, false, false));
}

// a same-size graph whose view reads a placed leaf instead of a node re-plans, and the debug check accepts it
static void test_sched_view_source_change_replans() {
    scoped_env             debug_realloc("GGML_SCHED_DEBUG_REALLOC", "1");
    dummy_backend          first  = dummy_backend_init(SIZE_MAX);
    dummy_backend          second = dummy_backend_init(SIZE_MAX);
    ggml_backend_sched_ptr sched  = dummy_backend_pair_sched_new(first, second);
    int                    n_realloc = 0;
    ggml_backend_sched_set_realloc_callback(sched.get(), count_realloc, &n_realloc);

    auto [ctx_node, graph_node, ctx_node_ptr] = make_context();
    auto [ctx_leaf, graph_leaf, ctx_leaf_ptr] = make_context();
    build_view_source_graph(ctx_node, graph_node, false);
    ggml_tensor * leaf_view = build_view_source_graph(ctx_leaf, graph_leaf, true);
    GGML_ASSERT(ggml_graph_n_nodes(graph_node) == ggml_graph_n_nodes(graph_leaf));
    GGML_ASSERT(graph_node->n_leafs == graph_leaf->n_leafs);

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph_node));
    const int n_first = n_realloc;
    ggml_backend_sched_reset(sched.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph_leaf));
    GGML_ASSERT(n_realloc == n_first + 1);
    GGML_ASSERT(ggml_graph_node(graph_leaf, 1) == leaf_view);
    check_all_allocated(graph_leaf);
    check_no_overlap(graph_leaf);
}

// a plan made at runtime for another, smaller graph promises no worst case: outgrowing it re-plans, and the debug check accepts it
static void test_sched_growth_past_runtime_plan_replans() {
    constexpr size_t       small_bytes = 64;
    constexpr size_t       large_bytes = 1024;
    scoped_env             debug_realloc("GGML_SCHED_DEBUG_REALLOC", "1");
    dummy_backend          first  = dummy_backend_init(SIZE_MAX);
    dummy_backend          second = dummy_backend_init(SIZE_MAX);
    ggml_backend_sched_ptr sched  = dummy_backend_pair_sched_new(first, second);
    int                    n_realloc = 0;
    ggml_backend_sched_set_realloc_callback(sched.get(), count_realloc, &n_realloc);

    auto [ctx_reserve, graph_reserve, ctx_reserve_ptr] = make_context();
    auto [ctx_small, graph_small, ctx_small_ptr]       = make_context();
    auto [ctx_large, graph_large, ctx_large_ptr]       = make_context();
    build_view_source_graph(ctx_reserve, graph_reserve, false, large_bytes);
    build_view_source_graph(ctx_small, graph_small, true, small_bytes);
    build_view_source_graph(ctx_large, graph_large, true, large_bytes);

    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph_reserve));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph_small));
    const int n_after_small = n_realloc;
    ggml_backend_sched_reset(sched.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph_large));
    GGML_ASSERT(n_realloc == n_after_small + 1);
    check_all_allocated(graph_large);
    check_no_overlap(graph_large);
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

    // A larger reservation detaches from shared buffers: a graph that was allocated in them keeps its tensor data
    // pointers, so storage another scheduler still references must not grow in place.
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

// a graph with one scaled input per backend, each tensor pinned to its backend
static void make_two_backend_graph(test_context_with_graph & g, ggml_backend_sched_t sched, ggml_backend_t backends[2],
        size_t size_a, size_t size_b) {
    const size_t sizes[2] = { size_a, size_b };
    for (int i = 0; i < 2; ++i) {
        ggml_tensor * in  = make_input_with_size(g.ctx, sizes[i]);
        ggml_tensor * out = ggml_scale(g.ctx, in, 2.0f);
        ggml_set_output(out);
        ggml_build_forward_expand(g.graph, out);
        ggml_backend_sched_set_tensor_backend(sched, in, backends[i]);
        ggml_backend_sched_set_tensor_backend(sched, out, backends[i]);
    }
}

// A shared set whose other holders are gone has a sole owner: growing one buffer leaves the other buffers alone.
static void test_shared_sole_owner_grows_one_buffer() {
    dummy_backend backend_a = dummy_backend_init(SIZE_MAX);
    dummy_backend backend_b = dummy_backend_init(SIZE_MAX);
    ggml_backend_t             backends[2] = { &backend_a.context->backend, &backend_b.context->backend };
    ggml_backend_buffer_type_t bufts[2]    = { &backend_a.buffer_type, &backend_b.buffer_type };
    auto new_sched = [&]() { return ggml_backend_sched_ptr(ggml_backend_sched_new(backends, bufts, 2, 64, false, false)); };

    auto src = new_sched();
    auto small = make_context();
    make_two_backend_graph(small, src.get(), backends, 16, 16);
    GGML_ASSERT(ggml_backend_sched_reserve(src.get(), small.graph));

    auto sharer = new_sched();
    GGML_ASSERT(ggml_backend_sched_share_compute_buffers(sharer.get(), src.get()));
    sharer.reset();

    const size_t n_alloc_b = backend_b.context->n_alloc;
    const size_t total_b   = backend_b.context->allocated_total();
    GGML_ASSERT(total_b > 0);

    auto grown = make_context();
    ggml_backend_sched_reset(src.get());
    make_two_backend_graph(grown, src.get(), backends, 64, 16);
    GGML_ASSERT(ggml_backend_sched_reserve(src.get(), grown.graph));

    GGML_ASSERT(backend_a.context->allocated_total() > 16);
    GGML_ASSERT(backend_b.context->n_alloc == n_alloc_b);
    GGML_ASSERT(backend_b.context->allocated_total() == total_b);
}

// While another scheduler holds the shared buffers, the one that grows allocates its new set next to the old one.
static void test_shared_growth_holds_both_sets() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);

    auto [ctx_src, graph_src, ctx_src_ptr] = make_context();
    make_scale_graph(ctx_src, graph_src, 16);
    ggml_backend_sched_ptr src = dummy_backend_sched_new(backend);
    GGML_ASSERT(ggml_backend_sched_reserve(src.get(), graph_src));
    const size_t old_total = backend.context->allocated_total();

    ggml_backend_sched_ptr sharer = dummy_backend_sched_new(backend);
    GGML_ASSERT(ggml_backend_sched_share_compute_buffers(sharer.get(), src.get()));

    auto [ctx_big, graph_big, ctx_big_ptr] = make_context();
    make_scale_graph(ctx_big, graph_big, 64);
    backend.context->peak_total = 0;
    ggml_backend_sched_reset(src.get());
    GGML_ASSERT(ggml_backend_sched_reserve(src.get(), graph_big));
    const size_t new_total = backend.context->allocated_total() - old_total;
    GGML_ASSERT(new_total > old_total);

    GGML_ASSERT(backend.context->peak_total == old_total + new_total);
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

// Two buffer ids of one buffer type share a buffer. The size measured without allocating must count
// it once, at its first id, as ggml_gallocr_get_buffer_size does after a real reservation.
static void test_reserve_size_shared_buffer_type() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    ggml_backend_buffer_type_t bufts[] = { &backend.buffer_type, &backend.buffer_type };

    auto [ctx, graph, ctx_ptr] = make_context();
    ggml_tensor * x = make_input_with_size(ctx, 32);
    ggml_tensor * y = ggml_scale(ctx, x, 2.0f);
    ggml_tensor * z = ggml_scale(ctx, y, 2.0f);
    ggml_set_output(z);
    ggml_build_forward_expand(graph, z);
    GGML_ASSERT(ggml_graph_n_nodes(graph) == 2);
    const int node_buffer_ids[] = { 0, 1 };
    const int leaf_buffer_ids[] = { 0 };

    size_t sizes[2] = { SIZE_MAX, SIZE_MAX };
    ggml_gallocr_ptr measured = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
    ggml_gallocr_reserve_n_size(measured.get(), graph, node_buffer_ids, leaf_buffer_ids, sizes);
    GGML_ASSERT(backend.context->allocated_total() == 0);

    ggml_gallocr_ptr reserved = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
    GGML_ASSERT(ggml_gallocr_reserve_n(reserved.get(), graph, node_buffer_ids, leaf_buffer_ids));
    GGML_ASSERT(sizes[0] > 0);
    GGML_ASSERT(sizes[0] == ggml_gallocr_get_buffer_size(reserved.get(), 0));
    GGML_ASSERT(sizes[1] == 0);
    GGML_ASSERT(sizes[1] == ggml_gallocr_get_buffer_size(reserved.get(), 1));
    GGML_ASSERT(sizes[0] + sizes[1] == backend.context->allocated_total());
}

static void test_farthest_point_sample_meta_fallback() {
    ggml_backend_load_all();
    auto cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu_dev);
    auto meta_dev = ggml_backend_meta_device(
        &cpu_dev, 1, [](const ggml_tensor *, void *) {
            return ggml_backend_meta_split_state{GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }, nullptr);
    ggml_backend_ptr meta(ggml_backend_dev_init(meta_dev, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_dev, nullptr));
    ggml_backend_t backends[] = { meta.get(), cpu.get() };

    constexpr size_t graph_size = 8;
    ggml_context_ptr ctx(ggml_init({ 2 * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true }));
    auto * points = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 3, 3, 1);
    auto * samples = ggml_farthest_point_sample(ctx.get(), points, 2, 0.001f);
    GGML_ASSERT(!ggml_backend_dev_supports_op(meta_dev, samples));
    auto * graph = ggml_new_graph_custom(ctx.get(), graph_size, false);
    ggml_build_forward_expand(graph, samples);
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, graph_size, false, false));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), samples) == cpu.get());
    const float xyz[] = { 0, 0, 0, 3, 0, 0, 2, 0, 0 };
    ggml_backend_tensor_set(points, xyz, 0, sizeof(xyz));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
    int32_t result[2];
    ggml_backend_tensor_get(samples, result, 0, sizeof(result));
    GGML_ASSERT(result[0] == 0 && result[1] == 1);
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
    run("test_device_alloc_deps_keep_tensor_alive", test_device_alloc_deps_keep_tensor_alive);
    run("test_device_alloc_deps_checked_before_layout_reuse", test_device_alloc_deps_checked_before_layout_reuse);
    run("test_device_alloc_deps_checked_before_multi_buffer_reuse", test_device_alloc_deps_checked_before_multi_buffer_reuse);
    run("test_device_alloc_deps_alternating_graphs_keep_layout", test_device_alloc_deps_alternating_graphs_keep_layout);
    run("test_device_alloc_deps_alternating_graphs_keep_multi_buffer_layout", test_device_alloc_deps_alternating_graphs_keep_multi_buffer_layout);
    run("test_device_alloc_deps_called_once_per_reg", test_device_alloc_deps_called_once_per_reg);
    run("test_device_alloc_deps_skip_device_rejecting_buft", test_device_alloc_deps_skip_device_rejecting_buft);
    run("test_device_alloc_deps_not_used_by_sched", test_device_alloc_deps_not_used_by_sched);
    run("test_reordered_graph_same_sizes", test_reordered_graph_same_sizes);
    run("test_sched_width_dependent_order", test_sched_width_dependent_order);
    run("test_sched_view_source_change_replans", test_sched_view_source_change_replans);
    run("test_sched_growth_past_runtime_plan_replans", test_sched_growth_past_runtime_plan_replans);
    run("test_view_kind_keeps_plan", test_view_kind_keeps_plan);
    run("test_inplace_class_change_replans", test_inplace_class_change_replans);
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
    run("test_shared_buffers", test_shared_buffers);
    run("test_reserve_size_shared_buffer_type", test_reserve_size_shared_buffer_type);
    run("test_shared_sole_owner_grows_one_buffer", test_shared_sole_owner_grows_one_buffer);
    run("test_shared_growth_holds_both_sets", test_shared_growth_holds_both_sets);
    run("test_shared_buffers_tensor_extras(SIZE_MAX)", []() { test_shared_buffers_tensor_extras(SIZE_MAX); });
    run("test_shared_buffers_tensor_extras(16)", []() { test_shared_buffers_tensor_extras(16); });
    run("test_device_alloc_deps_fusion_layout", test_device_alloc_deps_fusion_layout);
    run("test_device_alloc_deps_fusion_layout_after_other_deps", test_device_alloc_deps_fusion_layout_after_other_deps);
    run("test_device_alloc_deps_replayed_for_new_graphs", test_device_alloc_deps_replayed_for_new_graphs);
    run("test_device_alloc_deps_cache_keeps_recent_entries", test_device_alloc_deps_cache_keeps_recent_entries);
    run("test_farthest_point_sample_meta_fallback", test_farthest_point_sample_meta_fallback);
    run("test_sched_sync_before_buffer_grows", test_sched_sync_before_buffer_grows);
    run("test_sched_sync_before_shared_buffers_detach", test_sched_sync_before_shared_buffers_detach);
    run("test_sched_replan_shrink_not_reported", test_sched_replan_shrink_not_reported);
    return 0;
}
