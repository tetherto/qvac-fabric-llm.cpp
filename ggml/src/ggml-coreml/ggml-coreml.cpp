// ggml-coreml: a general ggml CoreML backend (the Tether ANE bounty).
//
// CoreML is strictly the ANE front door for GGML_OP_MUL_MAT (int8 weight-
// only / Q8_0 / Q4_0-mirror weights, fp16/fp32 activations); the host
// runtimes keep KV cache, attention, norms, sampling, scheduling and
// fallback. M0 (this file): registration, device, buffer type and a host-
// mirrored buffer; graph_compute declines every node so enabling the
// backend is free until M1 wires the first int8 MUL_MAT.

#include "ggml-coreml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#define GGML_COREML_MIN_M_DEFAULT 256

struct ggml_backend_coreml_context {
    int64_t min_m = GGML_COREML_MIN_M_DEFAULT;
    char name[32] = "CoreML";
};

struct ggml_backend_coreml_buffer_context {
    size_t size;
    void * data;
};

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

// M0: everything declines; M1 wires the int8 MUL_MAT claim set.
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

static bool ggml_backend_coreml_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    (void) dev; (void) op;
    return false;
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

// interfaces





ggml_backend_buffer_type_t ggml_backend_coreml_buffer_type() {
    static ggml_backend_buffer_type buffer_type = {/* iface: */ ggml_backend_coreml_buffer_type_i, /* device: */ nullptr, /* context: */ nullptr};
    return &buffer_type;
}

// backend

static const char * ggml_backend_coreml_get_name(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_coreml_context *) backend->context;
    return ctx->name;
}

static void ggml_backend_coreml_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_coreml_context *) backend->context;
    delete ctx;
    delete backend;
}

static enum ggml_status ggml_backend_coreml_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    // M0: nothing is claimed yet; the scheduler must not route nodes here.
    GGML_LOG_ERROR("ggml-coreml: graph_compute reached with %d nodes - M0 claims no ops; refusing to run\n", cgraph->n_nodes);
    return GGML_STATUS_FAILED;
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

static int64_t g_min_m = GGML_COREML_MIN_M_DEFAULT;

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
    static ggml_backend_device dev = {/* iface: */ ggml_backend_coreml_device_i, /* reg: */ nullptr, /* context: */ nullptr};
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
