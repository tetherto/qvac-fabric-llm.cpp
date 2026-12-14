// ggml-coreml: a ggml backend that runs GGML_OP_MUL_MAT through CoreML.
//
// Claim set: weights Q8_0 in src[0] ([K, N], 2-D), activations F32 or F16 in
// src[1] ([K, M]), result F32 [N, M], M >= min_m, and a CoreML program for
// the shape (see ggml-coreml-rt.h). graph_compute dequantizes the weights to
// fp16 once per weight tensor, converts the activations to fp16, runs the
// CoreML program and writes the result. Nodes the backend does not claim are
// refused with an error; the scheduler must route them elsewhere.
// CoreML picks the compute unit; this backend does not guarantee the ANE.

#include "ggml-coreml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-coreml-rt.h"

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
    struct ggml_tensor * dst;   // F32 [N, M]
    struct ggml_tensor * w;     // Q8_0 weights [K, N] (ggml: src[0])
    struct ggml_tensor * x;     // F32 or F16 activations [K, M] (ggml: src[1])
    int64_t m, k, n;
};

static bool ggml_coreml_is_claimed_matmul(const struct ggml_tensor * op, int64_t min_m) {
    if (op->op != GGML_OP_MUL_MAT) return false;
    // ggml_mul_mat(ctx, w, x): src[0] is the weight matrix, src[1] the activations.
    const struct ggml_tensor * w = op->src[0];
    const struct ggml_tensor * x = op->src[1];
    if (w == nullptr || x == nullptr) return false;
    if (w->type != GGML_TYPE_Q8_0) return false;
    if (x->type != GGML_TYPE_F16 && x->type != GGML_TYPE_F32) return false;
    if (op->type != GGML_TYPE_F32) return false;
    // 2-D only; batched matmuls are not claimed.
    if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) return false;
    const int64_t k = w->ne[0];
    const int64_t n = w->ne[1];
    const int64_t m = x->ne[1];
    if (x->ne[0] != k) return false;
    if (m < min_m) return false;
    if (k <= 0 || k > GGML_COREML_MAX_K || n <= 0 || n > GGML_COREML_MAX_N) return false;
    if (k % ggml_blck_size(GGML_TYPE_Q8_0) != 0) return false;
    // rows of x must be contiguous so the conversion can read them directly
    if (x->nb[0] != ggml_type_size(x->type)) return false;
    // never claim a shape the runtime has no program for
    if (!ggml_coreml_rt::have_program(k, n, m)) return false;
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
    return "CoreML (Q8_0 MUL_MAT; compute unit chosen by CoreML)";
}

static void ggml_backend_coreml_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    (void) dev;
    // CoreML does not report a memory budget; report nothing rather than guess.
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

// buffer type (host memory; tensor data is directly addressable)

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
    GGML_UNUSED(buffer);
    memset((char *) tensor->data + offset, value, size);
}

static void ggml_backend_coreml_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    memcpy((char *) tensor->data + offset, data, size);
}

static void ggml_backend_coreml_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    memcpy(data, (const char *) tensor->data + offset, size);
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

// Dequantized fp16 copy of a Q8_0 weight tensor, laid out [K, N] row-major
// (the layout the CoreML program takes). Cached per tensor; the key includes
// the address and size, and a sampled checksum guards against a tensor that
// was overwritten in place.
struct ggml_coreml_weight_entry {
    size_t nbytes = 0;
    uint64_t sample = 0;
    std::vector<uint16_t> w16;
};

static uint64_t ggml_coreml_sample_hash(const void * data, size_t nbytes) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 1469598103934665603ull ^ nbytes;
    const size_t step = std::max<size_t>(1, nbytes / 4096);
    for (size_t i = 0; i < nbytes; i += step) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}

static const std::vector<uint16_t> & ggml_coreml_weights_f16(const struct ggml_tensor * w) {
    static std::unordered_map<const void *, ggml_coreml_weight_entry> cache;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    const size_t nbytes = ggml_nbytes(w);
    const uint64_t sample = ggml_coreml_sample_hash(w->data, nbytes);
    ggml_coreml_weight_entry & e = cache[w->data];
    if (e.nbytes == nbytes && e.sample == sample && !e.w16.empty()) {
        return e.w16;
    }
    const int64_t K = w->ne[0], N = w->ne[1];
    e.w16.assign((size_t) (K * N), 0);
    const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<float> row((size_t) K);
    for (int64_t n = 0; n < N; n++) {
        tt->to_float((const char *) w->data + n * w->nb[1], row.data(), K);
        for (int64_t k = 0; k < K; k++) {
            e.w16[(size_t) (k * N + n)] = ggml_fp32_to_fp16(row[(size_t) k]);
        }
    }
    e.nbytes = nbytes;
    e.sample = sample;
    return e.w16;
}

static bool ggml_coreml_runtime_execute(const std::vector<ggml_coreml_matmul> & jobs) {
    for (const ggml_coreml_matmul & j : jobs) {
        const std::vector<uint16_t> & w16 = ggml_coreml_weights_f16(j.w);
        std::vector<uint16_t> x16((size_t) (j.m * j.k));
        for (int64_t m = 0; m < j.m; m++) {
            const char * row = (const char *) j.x->data + m * j.x->nb[1];
            if (j.x->type == GGML_TYPE_F16) {
                memcpy(&x16[(size_t) (m * j.k)], row, (size_t) j.k * sizeof(uint16_t));
            } else {
                ggml_fp32_to_fp16_row((const float *) row, (ggml_fp16_t *) &x16[(size_t) (m * j.k)], j.k);
            }
        }
        std::vector<float> y((size_t) (j.m * j.n));
        if (!ggml_coreml_rt::matmul_f16(x16.data(), w16.data(), y.data(), j.m, j.k, j.n)) {
            return false;
        }
        for (int64_t m = 0; m < j.m; m++) {
            memcpy((char *) j.dst->data + m * j.dst->nb[1], &y[(size_t) (m * j.n)], (size_t) j.n * sizeof(float));
        }
    }
    return true;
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
        jobs.push_back({node, node->src[0], node->src[1], node->src[1]->ne[1], node->src[0]->ne[0], node->src[0]->ne[1]});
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
        GGML_LOG_WARN("ggml-coreml: the CoreML runtime failed %lld matmul(s)\n", (long long) jobs.size());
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
