// ggml-coreml: the M1 graph plumbing on top of the M0 skeleton.
//
// M1 claims GGML_OP_MUL_MAT with Q8_0 weights (fp16 activations) at
// shape-keyed sizes, extracts the operands into the CoreML runtime's
// descriptor, and writes the result back into the destination tensor. The
// runtime itself (the MIL program compiler + ANE execution) lands as the
// next unit; until it reports a compiled program the claim is soft —
// graph_compute fails loudly rather than silently degrading.

#include "ggml-coreml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#define GGML_COREML_MIN_M_DEFAULT 256
#define GGML_COREML_MAX_K 32768
#define GGML_COREML_MAX_N 65536

static int64_t g_min_m = GGML_COREML_MIN_M_DEFAULT;

struct ggml_backend_coreml_context {
    int64_t min_m = GGML_COREML_MIN_M_DEFAULT;
    char name[32] = "CoreML";
    int64_t claimed_ops = 0;   // ops actually executed by the runtime
    int64_t refused_ops = 0;   // ops routed here but refused (shape misses)
};

struct ggml_backend_coreml_buffer_context {
    size_t size;
    void * data;
};

// one matmul proposal from the graph walk
struct ggml_coreml_matmul {
    struct ggml_tensor * dst;   // [M, N] fp32 or fp16
    struct ggml_tensor * src_a; // activations [M, K] fp16
    struct ggml_tensor * src_b; // weights [N, K] as Q8_0 blocks
    int64_t m, k, n;
};

static bool ggml_coreml_is_claimed_matmul(const struct ggml_tensor * op, int64_t min_m) {
    if (op->op != GGML_OP_MUL_MAT) return false;
    const struct ggml_tensor * a = op->src[0];
    const struct ggml_tensor * b = op->src[1];
    if (a == nullptr || b == nullptr) return false;
    // Weights must be Q8_0 blocks; activations fp16 or fp32 (fp32 is cast at
    // extraction — the ANE path is fp16).
    if (b->type != GGML_TYPE_Q8_0) return false;
    if (a->type != GGML_TYPE_F16 && a->type != GGML_TYPE_F32) return false;
    // ggml MUL_MAT: result [M, N] = A [M, K] * B^T [K, N]; B is [N, K].
    const int64_t m = a->ne[1];
    if (m < min_m) return false;
    const int64_t k = a->ne[0];
    const int64_t n = b->ne[1];
    if (k <= 0 || k > GGML_COREML_MAX_K || n <= 0 || n > GGML_COREML_MAX_N) return false;
    // 2-D only for M1 (batched matmuls are M2's shape-keyed cache work).
    if (ggml_is_quantized(b->type) && (b->ne[2] != 1 || b->ne[3] != 1)) return false;
    return true;
}

static bool ggml_backend_coreml_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    return ggml_coreml_is_claimed_matmul(op, g_min_m);
}

static bool ggml_backend_coreml_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_get_device(buft) == dev;
}

// device

static const char * ggml_backend_coreml_device_get_name(ggml_backend_dev_t dev) {
    (void) dev;
    return "CoreML";
}

static const char * ggml_backend_coreml_device_get_description(ggml_backend_dev_t dev) {
    (void) dev;
    return "Apple Neural Engine (via CoreML, ML Program int8 matmul)";
}

static void ggml_backend_coreml_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    (void) dev;
    // ANE memory is not host-visible; report nothing rather than guess.
    *free = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_coreml_device_get_type(ggml_backend_dev_t dev) {
    (void) dev;
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_coreml_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_coreml_device_get_name(dev);
    props->description = ggml_backend_coreml_device_get_description(dev);
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    ggml_backend_coreml_device_get_memory(dev, &free_bytes, &total_bytes);
    props->memory_free   = free_bytes;
    props->memory_total  = total_bytes;
    props->type          = ggml_backend_coreml_device_get_type(dev);
    // Apple silicon unified memory: the ANE draws on the same physical pool
    // as the host, so schedulers must budget it together with the host.
    props->memory_unified = true;
    props->device_id      = nullptr;
}

static ggml_backend_t ggml_backend_coreml_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    (void) dev; (void) params;
    return ggml_backend_coreml_init(nullptr);
}

static ggml_backend_buffer_type_t ggml_backend_coreml_device_get_buffer_type(ggml_backend_dev_t dev) {
    (void) dev;
    return ggml_backend_coreml_buffer_type();
}

static bool ggml_backend_coreml_device_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    return ggml_backend_coreml_supports_op(dev, op);
}

// forward decls: the iface structs below are initialized with these.
static void ggml_backend_coreml_buffer_free_buffer(ggml_backend_buffer_t buffer);
static void * ggml_backend_coreml_buffer_get_base(ggml_backend_buffer_t buffer);
static void ggml_backend_coreml_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size);
static void ggml_backend_coreml_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
static void ggml_backend_coreml_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size);
static void ggml_backend_coreml_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value);
static const char * ggml_backend_coreml_buffer_type_get_name(ggml_backend_buffer_type_t buft);
static ggml_backend_buffer_t ggml_backend_coreml_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);
static size_t ggml_backend_coreml_buffer_type_get_alignment(ggml_backend_buffer_type_t buft);
static size_t ggml_backend_coreml_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
static bool ggml_backend_coreml_buffer_type_is_host(ggml_backend_buffer_type_t buft);

static const struct ggml_backend_buffer_i ggml_backend_coreml_buffer_i = {
    /* .free_buffer    = */ ggml_backend_coreml_buffer_free_buffer,
    /* .get_base       = */ ggml_backend_coreml_buffer_get_base,
    /* .init_tensor    = */ nullptr,
    /* .memset_tensor  = */ ggml_backend_coreml_buffer_memset_tensor,
    /* .set_tensor     = */ ggml_backend_coreml_buffer_set_tensor,
    /* .get_tensor     = */ ggml_backend_coreml_buffer_get_tensor,
    /* .set_tensor_2d  = */ nullptr,
    /* .get_tensor_2d  = */ nullptr,
    /* .cpy_tensor     = */ nullptr,
    /* .clear          = */ ggml_backend_coreml_buffer_clear,
    /* .reset          = */ nullptr,
    /* .set_tensor_n   = */ nullptr,
    /* .get_tensor_n   = */ nullptr,
    /* .cpy_tensor_n   = */ nullptr,
};

static const struct ggml_backend_buffer_type_i ggml_backend_coreml_buffer_type_i = {
    /* .get_name         = */ ggml_backend_coreml_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_coreml_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_coreml_buffer_type_get_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ ggml_backend_coreml_buffer_type_get_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ ggml_backend_coreml_buffer_type_is_host,
};

// buffer type (host-mirrored until the M1 IOSurface seam)

static const char * ggml_backend_coreml_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return "CoreML";
}

static ggml_backend_buffer_t ggml_backend_coreml_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = new ggml_backend_coreml_buffer_context();
    ctx->size = size;
    ctx->data = ggml_aligned_malloc(size);
    if (ctx->data == nullptr) {
        delete ctx;
        return nullptr;
    }
    ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft, ggml_backend_coreml_buffer_i, ctx, size);
    return buffer;
}

static size_t ggml_backend_coreml_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return 64;
}

static size_t ggml_backend_coreml_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    return ggml_nbytes(tensor);
}

static bool ggml_backend_coreml_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return true;
}

ggml_backend_buffer_type_t ggml_backend_coreml_buffer_type() {
    static ggml_backend_buffer_type buffer_type = {/* iface: */ ggml_backend_coreml_buffer_type_i, /* device: */ nullptr, /* context: */ nullptr};
    return &buffer_type;
}

// buffer

static void ggml_backend_coreml_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_coreml_buffer_context *) buffer->context;
    if (ctx->data != nullptr) {
        ggml_aligned_free(ctx->data, ctx->size);
    }
    delete ctx;
}

static void * ggml_backend_coreml_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_coreml_buffer_context *) buffer->context;
    return ctx->data;
}

static void ggml_backend_coreml_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_coreml_buffer_context *) buffer->context;
    memset((char *) ctx->data + offset, value, size);
    GGML_UNUSED(tensor);
}

static void ggml_backend_coreml_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_coreml_buffer_context *) buffer->context;
    memcpy((char *) ctx->data + offset, data, size);
    GGML_UNUSED(tensor);
}

static void ggml_backend_coreml_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_coreml_buffer_context *) buffer->context;
    memcpy(data, (const char *) ctx->data + offset, size);
    GGML_UNUSED(tensor);
}

static void ggml_backend_coreml_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_coreml_buffer_context *) buffer->context;
    memset(ctx->data, value, ctx->size);
}

// backend

static const char * ggml_backend_coreml_get_name(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_coreml_context *) backend->context;
    return ctx->name;
}

static void ggml_backend_coreml_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_coreml_context *) backend->context;
    GGML_LOG_INFO("ggml-coreml: session totals: claimed=%lld refused=%lld\n",
                  (long long) ctx->claimed_ops, (long long) ctx->refused_ops);
    delete ctx;
    delete backend;
}

// The runtime seam: M1's next unit fills this (the MIL compiler + ANE
// execution). Returning false keeps the scheduler honest while the runtime
// is unbuilt.
static bool ggml_coreml_runtime_execute(const std::vector<ggml_coreml_matmul> & jobs) {
    GGML_UNUSED(jobs);
    return false;
}

static enum ggml_status ggml_backend_coreml_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto * ctx = (ggml_backend_coreml_context *) backend->context;
    std::vector<ggml_coreml_matmul> jobs;
    jobs.reserve(cgraph->n_nodes);
    int64_t foreign = 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_NONE) continue;
        if (!ggml_coreml_is_claimed_matmul(node, ctx->min_m)) {
            foreign++;
            continue;
        }
        jobs.push_back({node, node->src[0], node->src[1], node->src[0]->ne[1], node->src[0]->ne[0], node->src[1]->ne[1]});
    }
    if (foreign > 0) {
        // The scheduler must not route unclaimed nodes here.
        GGML_LOG_ERROR("ggml-coreml: graph carries %lld unclaimed nodes; refusing\n", (long long) foreign);
        return GGML_STATUS_FAILED;
    }
    if (jobs.empty()) {
        return GGML_STATUS_SUCCESS;
    }
    if (!ggml_coreml_runtime_execute(jobs)) {
        ctx->refused_ops += (int64_t) jobs.size();
        GGML_LOG_WARN("ggml-coreml: runtime unavailable for %lld matmuls (M1 runtime not built yet)\n", (long long) jobs.size());
        return GGML_STATUS_FAILED;
    }
    ctx->claimed_ops += (int64_t) jobs.size();
    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i ggml_backend_coreml_i = {
    /* .get_name              = */ ggml_backend_coreml_get_name,
    /* .free                  = */ ggml_backend_coreml_free,
    /* .set_tensor_async      = */ nullptr,
    /* .get_tensor_async      = */ nullptr,
    /* .set_tensor_2d_async   = */ nullptr,
    /* .get_tensor_2d_async   = */ nullptr,
    /* .cpy_tensor_async      = */ nullptr,
    /* .synchronize           = */ nullptr,
    /* .graph_plan_create     = */ nullptr,
    /* .graph_plan_free       = */ nullptr,
    /* .graph_plan_update     = */ nullptr,
    /* .graph_plan_compute    = */ nullptr,
    /* .graph_compute         = */ ggml_backend_coreml_graph_compute,
    /* .event_record          = */ nullptr,
    /* .event_wait            = */ nullptr,
    /* .graph_optimize        = */ nullptr,
};

ggml_backend_t ggml_backend_coreml_init(const char * params) {
    (void) params;
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_coreml_reg(), 0);
    auto * ctx = new ggml_backend_coreml_context();
    auto * backend = new ggml_backend();
    if (backend == nullptr || ctx == nullptr) {
        delete ctx;
        delete backend;
        return nullptr;
    }
    *backend = {
        /* .guid   = */ nullptr,
        /* .iface  = */ ggml_backend_coreml_i,
        /* .device = */ dev,
        /* .context= */ ctx,
    };
    return backend;
}

int64_t ggml_backend_coreml_get_min_m(void) {
    return g_min_m;
}

void ggml_backend_coreml_set_min_m(int64_t min_m) {
    g_min_m = min_m;
}

// device iface

static const struct ggml_backend_device_i ggml_backend_coreml_device_i = {
    /* .get_name             = */ ggml_backend_coreml_device_get_name,
    /* .get_description      = */ ggml_backend_coreml_device_get_description,
    /* .get_memory           = */ ggml_backend_coreml_device_get_memory,
    /* .get_type             = */ ggml_backend_coreml_device_get_type,
    /* .get_props            = */ ggml_backend_coreml_device_get_props,
    /* .init_backend         = */ ggml_backend_coreml_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_coreml_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_coreml_supports_op,
    /* .supports_buft        = */ ggml_backend_coreml_supports_buft,
    /* .offload_op           = */ ggml_backend_coreml_device_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// reg

static const char * ggml_backend_coreml_reg_get_name(ggml_backend_reg_t reg) {
    (void) reg;
    return "CoreML";
}

static size_t ggml_backend_coreml_reg_get_device_count(ggml_backend_reg_t reg) {
    (void) reg;
    return 1;
}

static ggml_backend_dev_t ggml_backend_coreml_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    (void) reg; (void) index;
    static ggml_backend_coreml_context dev_ctx;
    static ggml_backend_device dev = {/* iface: */ ggml_backend_coreml_device_i, /* reg: */ nullptr, /* context: */ &dev_ctx};
    dev.reg = reg;
    return &dev;
}

static void * ggml_backend_coreml_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    (void) reg;
    if (strcmp(name, GGML_COREML_PROC_MIN_M) == 0) {
        return (void *) ggml_backend_coreml_get_min_m;
    }
    if (strcmp(name, GGML_COREML_PROC_SET_MIN_M) == 0) {
        return (void *) ggml_backend_coreml_set_min_m;
    }
    return nullptr;
}

static const struct ggml_backend_reg_i ggml_backend_coreml_reg_i = {
    /* .get_name          = */ ggml_backend_coreml_reg_get_name,
    /* .get_device_count  = */ ggml_backend_coreml_reg_get_device_count,
    /* .get_device        = */ ggml_backend_coreml_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_coreml_reg_get_proc_address,
};

ggml_backend_reg_t ggml_backend_coreml_reg(void) {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_coreml_reg_i,
        /* .context     = */ nullptr,
    };
    return &reg;
}
