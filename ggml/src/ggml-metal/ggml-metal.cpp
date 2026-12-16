#include "ggml-metal.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-impl.h"
#include "ggml-metal-fusion.h"
#include "ggml-metal-context.h"
#include "ggml-metal-ops.h"
#include "ggml-metal-tuning.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <exception>
#include <thread>
#include <vector>

#define GGML_METAL_NAME "MTL"
#define GGML_METAL_MAX_DEVICES 16

// number of Metal devices
// note: can be overridden with GGML_METAL_DEVICES env to simulate virtual devices
static int g_devices = 1;

// forward declaration
static bool ggml_backend_buffer_is_metal(ggml_backend_buffer_t buffer);
static bool ggml_backend_buffer_is_metal_repack(ggml_backend_buffer_t buffer);

////////////////////////////////////////////////////////////////////////////////
// backend interface
////////////////////////////////////////////////////////////////////////////////

// shared buffer

static void ggml_backend_metal_buffer_shared_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_free(ctx);
}

static void * ggml_backend_metal_buffer_shared_get_base(ggml_backend_buffer_t buffer) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    return ggml_metal_buffer_get_base(ctx);
}

static void ggml_backend_metal_buffer_shared_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_memset_tensor(ctx, tensor, value, offset, size);
}

static void ggml_backend_metal_buffer_shared_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_set_tensor(ctx, tensor, data, offset, size);
}

static void ggml_backend_metal_buffer_shared_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_get_tensor(ctx, tensor, data, offset, size);
}

static void ggml_backend_metal_buffer_shared_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_set_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static void ggml_backend_metal_buffer_shared_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_get_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static bool ggml_backend_metal_buffer_shared_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    if (!ggml_backend_buffer_is_metal(src->buffer) || ggml_metal_tensor_is_r32(src)) {
        return false;
    }

    return ggml_metal_buffer_cpy_tensor(ctx, src, dst);
}

static bool ggml_backend_metal_buffer_shared_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    for (size_t i = 0; i < n_tensors; ++i) {
        if (!ggml_backend_buffer_is_metal(srcs[i]->buffer) || ggml_metal_tensor_is_r32(srcs[i])) {
            return false;
        }
    }

    return ggml_metal_buffer_cpy_tensor_n(ctx, srcs, dsts, n_tensors);
}

static void ggml_backend_metal_buffer_shared_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_clear(ctx, value);
}

static ggml_backend_buffer_i ggml_backend_metal_buffer_shared_i = {
    /* .free_buffer   = */ ggml_backend_metal_buffer_shared_free_buffer,
    /* .get_base      = */ ggml_backend_metal_buffer_shared_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ ggml_backend_metal_buffer_shared_memset_tensor,
    /* .set_tensor    = */ ggml_backend_metal_buffer_shared_set_tensor,
    /* .get_tensor    = */ ggml_backend_metal_buffer_shared_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ ggml_backend_metal_buffer_shared_cpy_tensor,
    /* .clear         = */ ggml_backend_metal_buffer_shared_clear,
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ ggml_backend_metal_buffer_shared_set_tensor_n,
    /* .get_tensor_n  = */ ggml_backend_metal_buffer_shared_get_tensor_n,
    /* .cpy_tensor_n  = */ ggml_backend_metal_buffer_shared_cpy_tensor_n,
};

// private buffer

static void ggml_backend_metal_buffer_private_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_free(ctx);
}

static void * ggml_backend_metal_buffer_private_get_base(ggml_backend_buffer_t buffer) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    return ggml_metal_buffer_get_base(ctx);
}

static void ggml_backend_metal_buffer_private_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_memset_tensor(ctx, tensor, value, offset, size);
}

static void ggml_backend_metal_buffer_private_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_set_tensor(ctx, tensor, data, offset, size);
}

static void ggml_backend_metal_buffer_private_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_get_tensor(ctx, tensor, data, offset, size);
}

static void ggml_backend_metal_buffer_private_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_set_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static void ggml_backend_metal_buffer_private_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_get_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static bool ggml_backend_metal_buffer_private_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    if (!ggml_backend_buffer_is_metal(src->buffer) || ggml_metal_tensor_is_r32(src)) {
        return false;
    }

    return ggml_metal_buffer_cpy_tensor(ctx, src, dst);
}

static bool ggml_backend_metal_buffer_private_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    for (size_t i = 0; i < n_tensors; ++i) {
        if (!ggml_backend_buffer_is_metal(srcs[i]->buffer) || ggml_metal_tensor_is_r32(srcs[i])) {
            return false;
        }
    }

    return ggml_metal_buffer_cpy_tensor_n(ctx, srcs, dsts, n_tensors);
}

static void ggml_backend_metal_buffer_private_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_clear(ctx, value);
}

static ggml_backend_buffer_i ggml_backend_metal_buffer_private_i = {
    /* .free_buffer   = */ ggml_backend_metal_buffer_private_free_buffer,
    /* .get_base      = */ ggml_backend_metal_buffer_private_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ ggml_backend_metal_buffer_private_memset_tensor,
    /* .set_tensor    = */ ggml_backend_metal_buffer_private_set_tensor,
    /* .get_tensor    = */ ggml_backend_metal_buffer_private_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ ggml_backend_metal_buffer_private_cpy_tensor,
    /* .clear         = */ ggml_backend_metal_buffer_private_clear,
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ ggml_backend_metal_buffer_private_set_tensor_n,
    /* .get_tensor_n  = */ ggml_backend_metal_buffer_private_get_tensor_n,
    /* .cpy_tensor_n  = */ ggml_backend_metal_buffer_private_cpy_tensor_n,
};

static bool ggml_backend_buffer_is_metal(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_metal_buffer_shared_free_buffer ||
           buffer->iface.free_buffer == ggml_backend_metal_buffer_private_free_buffer;
}

//
// buffer types
//

struct ggml_backend_metal_buffer_type {
    int device;
    std::string name;
};

struct ggml_backend_metal_buffer_type_deleter {
    void operator()(ggml_backend_metal_buffer_type * ctx) const {
        delete ctx;
    }
};

typedef std::unique_ptr<ggml_backend_metal_buffer_type, ggml_backend_metal_buffer_type_deleter> ggml_backend_metal_buffer_type_ptr;

// common method for allocating shread or private Metal buffers
static ggml_backend_buffer_t ggml_backend_metal_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size, bool shared) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)buft->device->context;
    ggml_metal_buffer_t res = ggml_metal_buffer_init(ctx_dev, size, shared);

    if (res == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate Metal buffer of %zu bytes (out of memory)\n", __func__, size);
        return NULL;
    }

    ggml_backend_buffer_i buf_i = ggml_metal_buffer_is_shared(res)
        ? ggml_backend_metal_buffer_shared_i
        : ggml_backend_metal_buffer_private_i;

    return ggml_backend_buffer_init(buft, buf_i, res, size);
}

static size_t ggml_backend_metal_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    size_t res = ggml_nbytes(tensor);

    // some operations require additional memory for fleeting data:
    switch (tensor->op) {
        case GGML_OP_MUL_MAT_CONVROT:
            {
                if (!ggml_get_op_params_i32(tensor, 1)) {
                    res = GGML_PAD(res, 256) + sizeof(float)*ggml_nelements(tensor->src[0]);
                }
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_metal_device_t ctx_dev = (ggml_metal_device_t) buft->device->context;
                const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx_dev);
                // the partial sums of the K slices, then the half or the int8 copy of an f32 src1 (see ggml_metal_op_mul_mat),
                // each sized by its own predicate
                const size_t extra     = ggml_metal_op_mul_mat_extra(tensor, props);
                const size_t extra_f16 = std::max(ggml_metal_op_mul_mat_extra_f16(tensor, props->has_tensor),
                                                  ggml_metal_op_mul_mat_extra_i8(tensor, props));
                if (extra_f16 > 0) {
                    res = GGML_PAD(res, 256) + GGML_PAD(extra, 256) + extra_f16;
                } else if (extra > 0) {
                    res = GGML_PAD(res, 256) + extra;
                }
            } break;
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_MUL_MAT_ID_X:
            {
                res += ggml_metal_op_mul_mat_id_extra_tpe(tensor);
                res += ggml_metal_op_mul_mat_id_extra_ids(tensor);
            } break;
        case GGML_OP_GLU:
            {
                // a sorted MUL_MAT_ID pair fused with its GLU sorts its pairs into the GLU's buffer
                // (GGML_METAL_FUSION_MUL_MV_GLU, ggml_metal_op_mul_mat_id_srt_glu). the sizes need the mat-mul's weights
                // (the number of experts) and ids: an RPC server rebuilds only one level of srcs, so it sees neither
                const ggml_tensor * mm = tensor->src[0];
                if (mm && (mm->op == GGML_OP_MUL_MAT_ID || mm->op == GGML_OP_MUL_MAT_ID_X) && mm->src[0] && mm->src[2]) {
                    res += ggml_metal_op_mul_mat_id_extra_tpe(mm);
                    res += ggml_metal_op_mul_mat_id_extra_ids(mm);
                    res += ggml_metal_op_mul_mat_id_extra_in_half(mm);
                    res += ggml_metal_op_moe_sp_extra(mm);
                }
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                res += ggml_metal_op_flash_attn_ext_extra_pad(tensor);
                res += ggml_metal_op_flash_attn_ext_extra_blk(tensor);
                res += ggml_metal_op_flash_attn_ext_extra_tmp(tensor, ggml_metal_device_get_props((ggml_metal_device_t) buft->device->context)->has_tensor);
                res += ggml_metal_op_flash_attn_ext_extra_kv_f16(tensor);
                res += ggml_metal_op_flash_attn_ext_extra_idx(tensor);
                res += ggml_metal_op_flash_attn_ext_extra_rows(tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_metal_device_t ctx_dev = (ggml_metal_device_t) buft->device->context;
                const size_t extra = ggml_metal_gdn_c8_prep_size(tensor, ggml_metal_device_get_props(ctx_dev)->has_tensor);
                if (extra > 0) {
                    res = GGML_PAD(res, 256) + extra;
                }
            } break;
        case GGML_OP_FLASH_ATTN_EXT_BACK:
            {
                res += ggml_metal_op_flash_attn_ext_back_extra_tmp(tensor);
            } break;
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
            {
                res *= 2;
            } break;
        case GGML_OP_TOP_K:
            {
                res = 2*sizeof(int32_t)*ggml_nelements(tensor->src[0]);
            } break;
        case GGML_OP_ARGMAX:
            {
                res += ggml_metal_op_argmax_extra(tensor);
            } break;
        default:
            break;
    }

    return res;

    GGML_UNUSED(buft);
}

// default (shared) buffer type
// ggml_backend_metal_buft_is_shared lists the shared-storage allocators; add new ones there

static const char * ggml_backend_metal_buffer_type_shared_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_metal_buffer_type * ctx = (ggml_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_metal_buffer_type_shared_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    return ggml_backend_metal_buffer_type_alloc_buffer(buft, size, true);
}

static size_t ggml_backend_metal_buffer_type_shared_get_alignment(ggml_backend_buffer_type_t buft) {
    return 32;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_metal_buffer_type_shared_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)buft->device->context;

    return ggml_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t ggml_backend_metal_buffer_type_shared_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    return ggml_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool ggml_backend_metal_buffer_type_shared_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_metal_buffer_type_shared(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<ggml_backend_buffer_type> bufts;
    static std::vector<ggml_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            ggml_backend_metal_buffer_type * raw_ctx =
                new ggml_backend_metal_buffer_type {
                    /* .device = */ i,
                    /* .name   = */ GGML_METAL_NAME + std::to_string(i),
                };
            ctxs.emplace_back(raw_ctx);

            ggml_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name            = */ ggml_backend_metal_buffer_type_shared_get_name,
                    /* .alloc_buffer        = */ ggml_backend_metal_buffer_type_shared_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ ggml_backend_metal_buffer_type_shared_get_alignment,
                    /* .get_max_size        = */ ggml_backend_metal_buffer_type_shared_get_max_size,
                    /* .get_alloc_size      = */ ggml_backend_metal_buffer_type_shared_get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ ggml_backend_metal_buffer_type_shared_is_host,
                },
                /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// default (private) buffer type

static const char * ggml_backend_metal_buffer_type_private_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_metal_buffer_type * ctx = (ggml_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_metal_buffer_type_private_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    return ggml_backend_metal_buffer_type_alloc_buffer(buft, size, false);
}

static size_t ggml_backend_metal_buffer_type_private_get_alignment(ggml_backend_buffer_type_t buft) {
    return 32;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_metal_buffer_type_private_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)buft->device->context;

    return ggml_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t ggml_backend_metal_buffer_type_private_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    return ggml_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool ggml_backend_metal_buffer_type_private_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_metal_buffer_type_private(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<ggml_backend_buffer_type> bufts;
    static std::vector<ggml_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            ggml_backend_metal_buffer_type * raw_ctx = new ggml_backend_metal_buffer_type{
                /* .device = */ i,
                /* .name   = */ GGML_METAL_NAME + std::to_string(i) + "_Private"
            };
            ctxs.emplace_back(raw_ctx);

            ggml_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name            = */ ggml_backend_metal_buffer_type_private_get_name,
                    /* .alloc_buffer        = */ ggml_backend_metal_buffer_type_private_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ ggml_backend_metal_buffer_type_private_get_alignment,
                    /* .get_max_size        = */ ggml_backend_metal_buffer_type_private_get_max_size,
                    /* .get_alloc_size      = */ ggml_backend_metal_buffer_type_private_get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ ggml_backend_metal_buffer_type_private_is_host,
                },
                /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// mapped buffer type

static const char * ggml_backend_metal_buffer_type_mapped_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_metal_buffer_type * ctx = (ggml_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_metal_buffer_type_mapped_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // for mapped buffers, prefer shared memory
    return ggml_backend_metal_buffer_type_alloc_buffer(buft, size, true);
}

static size_t ggml_backend_metal_buffer_type_mapped_get_alignment(ggml_backend_buffer_type_t buft) {
    return 32;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_metal_buffer_type_mapped_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)buft->device->context;

    return ggml_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t ggml_backend_metal_buffer_type_mapped_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    return ggml_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool ggml_backend_metal_buffer_type_mapped_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_metal_buffer_type_mapped(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<ggml_backend_buffer_type> bufts;
    static std::vector<ggml_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            ggml_backend_metal_buffer_type * raw_ctx = new ggml_backend_metal_buffer_type{
                /* .device = */ i,
                /* .name   = */ GGML_METAL_NAME + std::to_string(i) + "_Mapped"
            };
            ctxs.emplace_back(raw_ctx);

            // note: not obvious, but this buffer type still needs to implement .alloc_buffer:
            //       https://github.com/ggml-org/llama.cpp/pull/15832#discussion_r2333177099
            ggml_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name            = */ ggml_backend_metal_buffer_type_mapped_get_name,
                    /* .alloc_buffer        = */ ggml_backend_metal_buffer_type_mapped_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ ggml_backend_metal_buffer_type_mapped_get_alignment,
                    /* .get_max_size        = */ ggml_backend_metal_buffer_type_mapped_get_max_size,
                    /* .get_alloc_size      = */ ggml_backend_metal_buffer_type_mapped_get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ ggml_backend_metal_buffer_type_mapped_is_host,
                },
                /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// REPACK buffer type: MUL_MAT_ID weights (MoE experts) of the types of ggml_metal_r32_supported (q8_0, q4_K, q5_K, q6_K,
// iq4_xs) in the tile layouts of the matrix-unit kernels (GGML_METAL_R32_TILE_*). For q8_0 a lane of kernel_mul_mm_id_grp
// reads its quant bytes and scales of a block (4 rows) with three loads from one 1088-byte tile per 32 rows and block,
// instead of 20 two-byte reads spread over 4 rows of 34-byte blocks, and the mat-vec kernels read whole 16-byte words. A
// tile holds the same bytes as the 32 rows' blocks, so the sizes and the offsets of rows groups and experts do not change.
// A shared Metal buffer whose tensor reads and writes convert between the file layout and the tiles on the CPU, so the
// kernels bind it like any Metal buffer. Only MUL_MAT_ID weights of those types and a tile shape are repacked and usable
// by kernels in it; other tensors (the loader can place a weight without a test op here) are stored as they are and only
// copied out (see ggml_backend_metal_device_supports_op)

// rows of whole blocks, tiles of 32 rows that do not cross an expert. q4_K, q5_K, q6_K and iq4_xs experts too
// (GGML_METAL_R32_KQ=0: only q8_0)
static bool ggml_metal_r32_kq_enabled() {
    static const bool res = getenv("GGML_METAL_R32_KQ") == nullptr || atoi(getenv("GGML_METAL_R32_KQ")) != 0;
    return res;
}

static bool ggml_metal_r32_supported(const ggml_tensor * t) {
    const bool type_ok = t->type == GGML_TYPE_Q8_0 ||
        ((t->type == GGML_TYPE_Q4_K || t->type == GGML_TYPE_Q5_K || t->type == GGML_TYPE_Q6_K || t->type == GGML_TYPE_IQ4_XS) &&
         ggml_metal_r32_kq_enabled());
    return type_ok && t->ne[0] % ggml_blck_size(t->type) == 0 && t->ne[1] % GGML_METAL_R32_ROWS == 0 && t->ne[3] == 1 &&
        ggml_is_contiguous(t);
}

static bool ggml_metal_tensor_in_repack(const ggml_tensor * t) {
    if (t == nullptr) {
        return false;
    }
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->buffer != nullptr && ggml_backend_buffer_is_metal_repack(base->buffer);
}

bool ggml_metal_tensor_is_r32(const ggml_tensor * t) {
    return ggml_metal_tensor_in_repack(t) && ggml_metal_r32_supported(t->view_src ? t->view_src : t);
}

bool ggml_metal_tensor_can_r32(const ggml_tensor * t) {
    return ggml_metal_r32_supported(t->view_src ? t->view_src : t);
}

// a 2D Q8_0 MUL_MAT weight of at least GGML_METAL_R32_HEAD_MIN rows (65536: the LM heads) in the REPACK buffer, which
// kernel_mul_mm_sk reads as r32 tiles for any token count (see ggml_metal_op_mul_mat_r32): its lanes take each tile's
// 32 bytes and scales with three loads, where the file layout's 34-byte blocks take 20 two-byte loads. 0 keeps them out
bool ggml_metal_mul_mat_r32_head(const ggml_tensor * t) {
    static const int64_t nmin = getenv("GGML_METAL_R32_HEAD_MIN") ? atoll(getenv("GGML_METAL_R32_HEAD_MIN")) : 65536;

    // or a view of whole rows of one (the DFlash2 draft vocabulary's ranges of the target head)
    const ggml_tensor * base = t->view_src ? t->view_src : t;

    return nmin > 0 && base->type == GGML_TYPE_Q8_0 && base->ne[1] >= nmin && base->ne[2] == 1 && ggml_metal_tensor_is_r32(base) &&
        t->type == base->type && t->ne[0] == base->ne[0] && t->nb[1] == base->nb[1] && t->ne[2] == 1 && t->ne[3] == 1 &&
        t->view_offs % base->nb[1] == 0 && (int64_t) (t->view_offs/base->nb[1]) + t->ne[1] <= base->ne[1];
}

// the lane of the tile that holds quant bytes 2*kb .. 2*kb + 7 of tile row m0 + 8*t (kb = 0, 4, 8, 12)
static inline size_t ggml_metal_r32_lane(int m0, int kb) {
    return 16*(m0/4) + 8*(kb/8) + 2*(m0%4) + (kb/4)%2;
}

static inline size_t ggml_metal_r32_scale_offs(int r) {
    return 32*32 + 2*(4*(r%8) + r/8);
}

// quant bytes 8*k .. 8*k + 7 of tile row r
static inline size_t ggml_metal_r32_oct_offs(int r, int k) {
    return 32*ggml_metal_r32_lane(r%8, 4*k) + 8*(r/8);
}

// the areas of the k-quant tiles (ggml-metal-impl.h) end to end, and a tile holds the bytes of 32 rows' blocks
static_assert(GGML_METAL_R32_Q4_K_HEAD == 4*GGML_METAL_R32_KQ_UNIT && GGML_METAL_R32_TILE_Q4_K == GGML_METAL_R32_Q4_K_HEAD + 16*GGML_METAL_R32_ROWS &&
              GGML_METAL_R32_TILE_Q4_K == GGML_METAL_R32_ROWS*144, "q4_K tile layout");
static_assert(GGML_METAL_R32_KQ_QH == 4*GGML_METAL_R32_KQ_UNIT && GGML_METAL_R32_Q5_K_HEAD == GGML_METAL_R32_KQ_QH + 32*32 &&
              GGML_METAL_R32_TILE_Q5_K == GGML_METAL_R32_Q5_K_HEAD + 16*GGML_METAL_R32_ROWS && GGML_METAL_R32_TILE_Q5_K == GGML_METAL_R32_ROWS*176, "q5_K tile layout");
static_assert(GGML_METAL_R32_Q6_K_QH == 4*GGML_METAL_R32_KQ_UNIT && GGML_METAL_R32_Q6_K_SC == GGML_METAL_R32_Q6_K_QH + 2*GGML_METAL_R32_KQ_UNIT &&
              GGML_METAL_R32_Q6_K_D == GGML_METAL_R32_Q6_K_SC + 16*GGML_METAL_R32_ROWS && GGML_METAL_R32_TILE_Q6_K == GGML_METAL_R32_Q6_K_D + 2*GGML_METAL_R32_ROWS &&
              GGML_METAL_R32_TILE_Q6_K == GGML_METAL_R32_ROWS*210, "q6_K tile layout");
static_assert(GGML_METAL_R32_IQ4_XS_HEAD == 8*GGML_METAL_R32_IQ4_XS_SUB && GGML_METAL_R32_TILE_IQ4_XS == GGML_METAL_R32_IQ4_XS_HEAD + 8*GGML_METAL_R32_ROWS &&
              GGML_METAL_R32_TILE_IQ4_XS == GGML_METAL_R32_ROWS*136, "iq4_xs tile layout");

// the offset in its tile of byte b of the block of tile row r
static size_t ggml_metal_r32_tile_offs(ggml_type type, int r, int b) {
    switch (type) {
        case GGML_TYPE_Q8_0:
            return b < 2 ? ggml_metal_r32_scale_offs(r) + b : ggml_metal_r32_oct_offs(r, (b - 2)/8) + (b - 2)%8;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            {
                const int qs   = type == GGML_TYPE_Q4_K ? 16 : 48; // the quant bytes of the block
                const int head = type == GGML_TYPE_Q4_K ? GGML_METAL_R32_Q4_K_HEAD : GGML_METAL_R32_Q5_K_HEAD;
                if (b < 16) {
                    return head + 16*r + b;
                }
                if (b < qs) {
                    const int h = b - 16; // q5_K high bits
                    return GGML_METAL_R32_KQ_QH + ggml_metal_r32_oct_offs(r, h/8) + h%8;
                }
                const int q = b - qs;
                return GGML_METAL_R32_KQ_UNIT*(q/32) + ggml_metal_r32_oct_offs(r, (q%32)/8) + q%8;
            }
        case GGML_TYPE_Q6_K:
            {
                // ql bytes 0..127, qh 128..191, scales 192..207, d 208..209; a lane holds bytes kb .. kb + 3 and
                // 16 + kb .. 19 + kb of a 32-byte group
                const auto quad = [&](int area, int b32) {
                    return (size_t) area + 32*ggml_metal_r32_lane(r%8, 4*((b32%16)/4)) + 8*(r/8) + 4*(b32/16) + b32%4;
                };
                if (b < 128) {
                    return quad(GGML_METAL_R32_KQ_UNIT*(b/32), b%32);
                }
                if (b < 192) {
                    return quad(GGML_METAL_R32_Q6_K_QH + GGML_METAL_R32_KQ_UNIT*((b - 128)/32), (b - 128)%32);
                }
                if (b < 208) {
                    return GGML_METAL_R32_Q6_K_SC + 16*r + (b - 192);
                }
                return GGML_METAL_R32_Q6_K_D + 2*r + (b - 208);
            }
        case GGML_TYPE_IQ4_XS:
            {
                // d, scales_h, scales_l (8 bytes), then qs (128): qs bytes 16*j + kb .. kb + 3 of a lane
                if (b < 8) {
                    return GGML_METAL_R32_IQ4_XS_HEAD + 8*r + b;
                }
                const int q = b - 8;
                const int j = q/16;
                const int c = q%16;
                return GGML_METAL_R32_IQ4_XS_SUB*j + 16*ggml_metal_r32_lane(r%8, 4*(c/4)) + 4*(r/8) + c%4;
            }
        default:
            GGML_ABORT("unsupported repack type");
    }
}

static size_t ggml_metal_r32_tile_bytes(ggml_type type) {
    return GGML_METAL_R32_ROWS*ggml_type_size(type);
}

// the tile offset of byte `off` of the file layout of a tensor with nb01 bytes per row
static size_t ggml_metal_r32_offs(ggml_type type, size_t off, size_t nb01) {
    const size_t bs   = ggml_type_size(type);
    const size_t row  = off/nb01;
    const size_t ib   = (off%nb01)/bs;
    const size_t b    = (off%nb01)%bs;
    const int    r    = (int) (row%GGML_METAL_R32_ROWS);
    const size_t tile = (row/GGML_METAL_R32_ROWS)*GGML_METAL_R32_ROWS*nb01 + ib*ggml_metal_r32_tile_bytes(type);

    return tile + ggml_metal_r32_tile_offs(type, r, (int) b);
}

// whole 32-row groups g0 .. g1 between the tiles and the file layout; file points at byte `file_offs` of the file layout.
// the bytes move in runs of 8 (q8_0: the 2-byte scale, then 4 runs; k-quants: the 16-byte head in 2)
static void ggml_metal_r32_groups(ggml_type type, uint8_t * tiles, uint8_t * file, size_t file_offs, size_t nb01, size_t g0, size_t g1, bool pack) {
    const size_t bs   = ggml_type_size(type);
    const size_t nblk = nb01/bs;
    const size_t tb   = ggml_metal_r32_tile_bytes(type);

    // the runs of a block: (block offset, length)
    int runs[GGML_METAL_R32_RUNS_MAX][2];
    int nr = 0;
    const auto run = [&](int b, int n) {
        GGML_ASSERT(nr < GGML_METAL_R32_RUNS_MAX);
        runs[nr][0] = b;
        runs[nr][1] = n;
        nr++;
    };
    if (type == GGML_TYPE_Q8_0) {
        run(0, 2);
        for (int b = 2; b < (int) bs; b += 8) { run(b, 8); }
    } else if (type == GGML_TYPE_Q6_K) {
        for (int b = 0; b < 192; b += 4) { run(b, 4); }
        run(192, 16);
        run(208, 2);
    } else if (type == GGML_TYPE_IQ4_XS) {
        run(0, 8);
        for (int b = 8; b < (int) bs; b += 4) { run(b, 4); }
    } else {
        for (int b = 0; b < (int) bs; b += 8) { run(b, 8); }
    }

    for (size_t g = g0; g < g1; ++g) {
        const size_t base = g*GGML_METAL_R32_ROWS*nb01;
        for (size_t ib = 0; ib < nblk; ++ib) {
            uint8_t * tile = tiles + base + ib*tb;
            for (int r = 0; r < GGML_METAL_R32_ROWS; ++r) {
                uint8_t * blk = file + (base + r*nb01 + ib*bs - file_offs);
                for (int k = 0; k < nr; ++k) {
                    uint8_t * t = tile + ggml_metal_r32_tile_offs(type, r, runs[k][0]);
                    if (pack) {
                        memcpy(t, blk + runs[k][0], runs[k][1]);
                    } else {
                        memcpy(blk + runs[k][0], t, runs[k][1]);
                    }
                }
            }
        }
    }
}

// bytes [offset, offset + size) of the file layout to (pack) or from the tiles of a tensor
static void ggml_metal_r32_copy(const ggml_tensor * tensor, uint8_t * file, size_t offset, size_t size, bool pack) {
    GGML_ASSERT(ggml_metal_r32_supported(tensor));
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor));

    uint8_t * tiles = (uint8_t *) tensor->data;

    const size_t nb01 = tensor->nb[1];
    const size_t gsz  = GGML_METAL_R32_ROWS*nb01;
    const size_t end  = offset + size;

    // whole groups in the middle, the rest byte by byte
    const size_t g0 = (offset + gsz - 1)/gsz;
    const size_t g1 = end/gsz;

    const auto bytes = [&](size_t b0, size_t b1) {
        for (size_t b = b0; b < b1; ++b) {
            uint8_t * t = tiles + ggml_metal_r32_offs(tensor->type, b, nb01);
            if (pack) {
                *t = file[b - offset];
            } else {
                file[b - offset] = *t;
            }
        }
    };

    if (g0 >= g1) {
        bytes(offset, end);
        return;
    }

    bytes(offset, g0*gsz);

    // a whole expert tensor is hundreds of MiB: split the groups over a few threads, each converting at least
    // min_groups_per_thread groups (1-4 MiB for Qwen4-35B-A3B's experts), on at most half of the CPU threads
    constexpr size_t min_groups_per_thread = 64;
    const unsigned max_threads = std::max(1u, std::thread::hardware_concurrency()/2);
    const size_t n_groups  = g1 - g0;
    const int    n_threads = (int) std::min<size_t>(max_threads, std::max<size_t>(1, n_groups/min_groups_per_thread));
    if (n_threads <= 1) {
        ggml_metal_r32_groups(tensor->type, tiles, file, offset, nb01, g0, g1, pack);
    } else {
        // share i of n_threads: this thread converts share 0, the workers the others. a worker that cannot start (the
        // vector or the thread throws) leaves its share and the later ones to this thread, and the started ones are
        // joined before anything leaves this scope
        const auto split = [&](int i) { return g0 + n_groups*i/n_threads; };
        std::vector<std::thread> workers;
        int n_started = 1;
        try {
            workers.reserve(n_threads - 1);
            for (int i = 1; i < n_threads; ++i) {
                workers.emplace_back(ggml_metal_r32_groups, tensor->type, tiles, file, offset, nb01, split(i), split(i + 1), pack);
                n_started = i + 1;
            }
        } catch (const std::exception & e) {
            GGML_LOG_WARN("%s: started %d of %d repack threads (%s), converting the rest on this thread\n",
                    __func__, n_started - 1, n_threads - 1, e.what());
        }
        ggml_metal_r32_groups(tensor->type, tiles, file, offset, nb01, split(0), split(1), pack);
        if (n_started < n_threads) {
            ggml_metal_r32_groups(tensor->type, tiles, file, offset, nb01, split(n_started), g1, pack);
        }
        for (auto & w : workers) {
            w.join();
        }
    }

    bytes(g1*gsz, end);
}

static enum ggml_status ggml_backend_metal_buffer_repack_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src != nullptr) {
        // a view must cover its tensor as is
        const ggml_tensor * src = tensor->view_src;
        // or whole rows of an LM head, which only the r32 mat-mul reads (the DFlash2 draft vocabulary's ranges)
        if (ggml_metal_mul_mat_r32_head(tensor)) {
            return GGML_STATUS_SUCCESS;
        }
        if (tensor->view_offs != 0 || tensor->type != src->type || !ggml_are_same_shape(tensor, src) || !ggml_are_same_stride(tensor, src)) {
            GGML_LOG_ERROR("%s: invalid view %s of a repacked tensor\n", __func__, tensor->name);
            return GGML_STATUS_FAILED;
        }
        return GGML_STATUS_SUCCESS;
    }
    // other tensors are stored as they are
    return GGML_STATUS_SUCCESS;

    GGML_UNUSED(buffer);
}

static void ggml_backend_metal_buffer_repack_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (ggml_metal_r32_supported(tensor)) {
        ggml_metal_r32_copy(tensor, const_cast<uint8_t *>(static_cast<const uint8_t *>(data)), offset, size, true);
    } else {
        memcpy((char *) tensor->data + offset, data, size);
    }

    GGML_UNUSED(buffer);
}

static void ggml_backend_metal_buffer_repack_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (ggml_metal_r32_supported(tensor)) {
        ggml_metal_r32_copy(tensor, (uint8_t *) data, offset, size, false);
    } else {
        memcpy(data, (const char *) tensor->data + offset, size);
    }

    GGML_UNUSED(buffer);
}

static void ggml_backend_metal_buffer_repack_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (ggml_metal_r32_supported(tensor)) {
        std::vector<uint8_t> tmp(size, value);
        ggml_metal_r32_copy(tensor, tmp.data(), offset, size, true);
    } else {
        memset((char *) tensor->data + offset, value, size);
    }

    GGML_UNUSED(buffer);
}

static bool ggml_backend_metal_buffer_repack_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (src->type != dst->type || !ggml_are_same_shape(src, dst) || !ggml_are_same_stride(src, dst)) {
        return false;
    }
    if (ggml_metal_tensor_in_repack(src)) {
        // the same layout on both sides
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    if (src->buffer && ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_metal_buffer_repack_set_tensor(buffer, dst, src->data, 0, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static ggml_backend_buffer_i ggml_backend_metal_buffer_repack_i = {
    /* .free_buffer   = */ ggml_backend_metal_buffer_shared_free_buffer,
    /* .get_base      = */ ggml_backend_metal_buffer_shared_get_base,
    /* .init_tensor   = */ ggml_backend_metal_buffer_repack_init_tensor,
    /* .memset_tensor = */ ggml_backend_metal_buffer_repack_memset_tensor,
    /* .set_tensor    = */ ggml_backend_metal_buffer_repack_set_tensor,
    /* .get_tensor    = */ ggml_backend_metal_buffer_repack_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ ggml_backend_metal_buffer_repack_cpy_tensor,
    /* .clear         = */ ggml_backend_metal_buffer_shared_clear, // a constant fill is the same in both layouts
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ NULL,
    /* .get_tensor_n  = */ NULL,
    /* .cpy_tensor_n  = */ NULL,
};

static const char * ggml_backend_metal_buffer_type_repack_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_metal_buffer_type * ctx = (ggml_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_metal_buffer_type_repack_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)buft->device->context;

    // always shared: the conversions write and read the tiles on the CPU
    ggml_metal_buffer_t res = ggml_metal_buffer_init(ctx_dev, size, true);
    if (res == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate Metal buffer of %zu bytes (out of memory)\n", __func__, size);
        return NULL;
    }
    GGML_ASSERT(ggml_metal_buffer_is_shared(res));

    return ggml_backend_buffer_init(buft, ggml_backend_metal_buffer_repack_i, res, size);
}

static size_t ggml_backend_metal_buffer_type_repack_get_alignment(ggml_backend_buffer_type_t buft) {
    return 32;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_metal_buffer_type_repack_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)buft->device->context;

    return ggml_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t ggml_backend_metal_buffer_type_repack_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    return ggml_nbytes(tensor);

    GGML_UNUSED(buft);
}

static bool ggml_backend_metal_buffer_type_repack_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_metal_buffer_type_repack(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<ggml_backend_buffer_type> bufts;
    static std::vector<ggml_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            ggml_backend_metal_buffer_type * raw_ctx = new ggml_backend_metal_buffer_type{
                /* .device = */ i,
                /* .name   = */ GGML_METAL_NAME + std::to_string(i) + "_REPACK"
            };
            ctxs.emplace_back(raw_ctx);

            ggml_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name            = */ ggml_backend_metal_buffer_type_repack_get_name,
                    /* .alloc_buffer        = */ ggml_backend_metal_buffer_type_repack_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ ggml_backend_metal_buffer_type_repack_get_alignment,
                    /* .get_max_size        = */ ggml_backend_metal_buffer_type_repack_get_max_size,
                    /* .get_alloc_size      = */ ggml_backend_metal_buffer_type_repack_get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ ggml_backend_metal_buffer_type_repack_is_host,
                },
                /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// also dummy buffers (size 0), which have no interface, count by their type
static bool ggml_backend_buffer_is_metal_repack(ggml_backend_buffer_t buffer) {
    return buffer->buft != nullptr && buffer->buft->iface.get_name == ggml_backend_metal_buffer_type_repack_get_name;
}

// backend

static const char * ggml_backend_metal_name(ggml_backend_t backend) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    return ggml_metal_get_name(ctx);
}

static void ggml_backend_metal_free(ggml_backend_t backend) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    // wait for any ongoing async operations to finish
    ggml_metal_synchronize(ctx);

    ggml_metal_free(ctx);

    free(backend);
}

static void ggml_backend_metal_synchronize(ggml_backend_t backend) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_synchronize(ctx);
}

static void ggml_backend_metal_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    if (ggml_metal_tensor_is_r32(tensor)) {
        ggml_metal_synchronize(ctx);
        ggml_backend_tensor_set(tensor, data, offset, size);
        return;
    }

    ggml_metal_set_tensor_async(ctx, tensor, data, offset, size);
}

static void ggml_backend_metal_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    if (ggml_metal_tensor_is_r32(tensor)) {
        ggml_metal_synchronize(ctx);
        ggml_backend_tensor_get(tensor, data, offset, size);
        return;
    }

    ggml_metal_get_tensor_async(ctx, tensor, data, offset, size);
}

static bool ggml_backend_metal_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_is_metal(backend_src) || !ggml_backend_is_metal(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_metal(src->buffer) || !ggml_backend_buffer_is_metal(dst->buffer) ||
        ggml_metal_tensor_is_r32(src) || ggml_metal_tensor_is_r32(dst)) {
        return false;
    }

    ggml_metal_t ctx_src = (ggml_metal_t)backend_src->context;
    ggml_metal_t ctx_dst = (ggml_metal_t)backend_dst->context;

    //ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    //ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    //ggml_metal_buffer_t buf_ctx_src = (ggml_metal_buffer_t)buf_src->context;
    //ggml_metal_buffer_t buf_ctx_dst = (ggml_metal_buffer_t)buf_dst->context;

    return ggml_metal_cpy_tensor_async(ctx_src, ctx_dst, src, dst);
}

#ifdef GGML_METAL_CUSTOM_OPS
bool ggml_backend_metal_tensor_is_shared(const ggml_tensor * tensor) {
    auto * buffer = tensor->buffer;
    return buffer && ggml_backend_buffer_is_metal(buffer) && ggml_metal_buffer_is_shared((ggml_metal_buffer_t) buffer->context);
}

bool ggml_backend_metal_buft_is_shared(ggml_backend_buffer_type_t buft) {
    // compare the allocators, not get_name: the get_name bodies are identical; the private allocator asks for private storage
    if (!buft || (buft->iface.alloc_buffer != ggml_backend_metal_buffer_type_shared_alloc_buffer &&
                  buft->iface.alloc_buffer != ggml_backend_metal_buffer_type_mapped_alloc_buffer)) {
        return false;
    }
    // ggml_metal_buffer_init turns a shared request into private storage when the device does not use shared buffers
    return ggml_metal_device_get_props((ggml_metal_device_t) buft->device->context)->use_shared_buffers;
}

void ggml_backend_metal_shared_event(ggml_backend_t backend, void * event, uint64_t value, bool wait) {
    ggml_metal_shared_event((ggml_metal_t) backend->context, event, value, wait);
}

struct metal_custom_op {
    ggml_custom_op_t tag;
    ggml_metal_custom_execute execute;
};
static std::mutex custom_mutex;
static std::vector<metal_custom_op> custom_ops;

void ggml_backend_metal_set_custom_serial(ggml_custom_op_t tag, ggml_metal_custom_execute execute) {
    std::lock_guard<std::mutex> lock(custom_mutex);
    if (!tag) {
        custom_ops.clear();
        return;
    }
    for (auto it = custom_ops.begin(); it != custom_ops.end(); ++it) {
        if (it->tag != tag) { continue; }
        if (execute) { it->execute = execute; } else { custom_ops.erase(it); }
        return;
    }
    if (execute) { custom_ops.push_back({tag, execute}); }
}

// executor and userdata of a registered GGML_OP_CUSTOM node, or nullptr
static ggml_metal_custom_execute ggml_backend_metal_custom_op(const ggml_tensor * tensor, void ** userdata) {
    if (tensor->op != GGML_OP_CUSTOM) { return nullptr; }
    ggml_custom_op_params params;
    memcpy(&params, tensor->op_params, sizeof(params));
    std::lock_guard<std::mutex> lock(custom_mutex);
    for (const auto & entry : custom_ops) {
        if (params.fun != entry.tag) { continue; }
        *userdata = params.userdata;
        return entry.execute;
    }
    return nullptr;
}

static bool ggml_backend_metal_custom_matches(const ggml_tensor * tensor) {
    void * userdata = nullptr;
    return ggml_backend_metal_custom_op(tensor, &userdata) != nullptr;
}
#endif

static enum ggml_status ggml_backend_metal_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

#ifdef GGML_METAL_CUSTOM_OPS
    int first = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        void * userdata = nullptr;
        const auto execute = ggml_backend_metal_custom_op(node, &userdata);
        if (!execute) { continue; }
        if (first < i) {
            auto before = ggml_graph_view(cgraph, first, i);
            const auto status = ggml_metal_graph_compute(ctx, &before);
            if (status != GGML_STATUS_SUCCESS) { return status; }
        }
        if (!execute(backend, node, userdata)) { return GGML_STATUS_FAILED; }
        first = i + 1;
    }
    if (first != 0) {
        auto after = ggml_graph_view(cgraph, first, cgraph->n_nodes);
        return ggml_metal_graph_compute(ctx, &after);
    }
#endif
    return ggml_metal_graph_compute(ctx, cgraph);
}

static int ggml_backend_metal_default_n_cb(void);

static enum ggml_status ggml_backend_metal_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
#ifdef GGML_METAL_CUSTOM_OPS
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        void * userdata = nullptr;
        if (!ggml_backend_metal_custom_op(cgraph->nodes[i], &userdata)) { continue; }
        auto * ctx = (ggml_metal_t) backend->context;
        const int saved_n_cb = ggml_metal_get_n_cb(ctx);
        ggml_metal_set_n_cb(ctx, 0);
        const auto status = ggml_backend_metal_graph_compute_impl(backend, cgraph);
        ggml_metal_set_n_cb(ctx, saved_n_cb);
        return status;
    }
#endif
    return ggml_backend_metal_graph_compute_impl(backend, cgraph);
}

static void ggml_backend_metal_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;
    ggml_metal_event_t ev = (ggml_metal_event_t)event->context;

    ggml_metal_event_record(ctx, ev);
}

static void ggml_backend_metal_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;
    ggml_metal_event_t ev = (ggml_metal_event_t)event->context;

    // the backends of a device share its queue, which starts command buffers in commit order, and the buffers are
    // hazard-tracked: the wait is a no-op when the signal is on that queue. a wait command buffer would also make the next
    // synchronize of this backend wait for the signal, i.e. the host would wait for the work of the other backend, e.g.
    // in the input copies of the scheduler before the next graph of this backend
    if (ggml_metal_event_is_ordered(ctx, ev)) {
        return;
    }

    ggml_metal_event_wait(ctx, ev);
}

static void ggml_backend_metal_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(params && params->add_alloc_dep);

    // keep the MoE weighted-reduction inputs alive until the fused output so the
    // allocator cannot reuse them while the fused kernel is still reading them
    ggml_metal_fusion_sink_conv_copies(cgraph);
    ggml_metal_fusion_add_alloc_deps(params->user_data, params->add_alloc_dep, cgraph);

    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_graph_optimize(ctx, cgraph);
}

static void ggml_backend_metal_set_n_cb(ggml_backend_t backend, int n_cb) {
    GGML_ASSERT(ggml_backend_is_metal(backend));

    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_set_n_cb(ctx, n_cb);
}

static ggml_backend_i ggml_backend_metal_i = {
    /* .get_name                = */ ggml_backend_metal_name,
    /* .free                    = */ ggml_backend_metal_free,
    /* .set_tensor_async        = */ ggml_backend_metal_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_metal_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ ggml_backend_metal_cpy_tensor_async, // only needed for multi-GPU setups
    /* .synchronize             = */ ggml_backend_metal_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_metal_graph_compute,
    /* .event_record            = */ ggml_backend_metal_event_record,
    /* .event_wait              = */ ggml_backend_metal_event_wait,
    /* .graph_optimize          = */ ggml_backend_metal_graph_optimize,
};

static ggml_guid_t ggml_backend_metal_guid(void) {
    static ggml_guid guid = { 0x81, 0xa1, 0x8b, 0x1e, 0x71, 0xec, 0x79, 0xed, 0x2b, 0x85, 0xdc, 0x8a, 0x61, 0x98, 0x30, 0xe6 };
    return &guid;
}

static int ggml_backend_metal_default_n_cb(void) {
    const char * env_n_cb = getenv("GGML_METAL_N_CB");
    if (env_n_cb != nullptr) {
        const int n_cb = atoi(env_n_cb);
        return n_cb > 0 ? n_cb : 1;
    }

    return 1;
}

ggml_backend_t ggml_backend_metal_init(void) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_metal_reg(), 0);
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_t ctx = ggml_metal_init(ctx_dev);
    if (ctx == NULL) {
        GGML_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return NULL;
    }

    ggml_backend_t backend = (ggml_backend_t) malloc(sizeof(ggml_backend));

    *backend = {
        /* .guid      = */ ggml_backend_metal_guid(),
        /* .interface = */ ggml_backend_metal_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };

    ggml_backend_metal_set_n_cb(backend, ggml_backend_metal_default_n_cb());

    return backend;
}

bool ggml_backend_is_metal(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_metal_guid());
}

void ggml_backend_metal_set_abort_callback(ggml_backend_t backend, ggml_abort_callback abort_callback, void * user_data) {
    GGML_ASSERT(ggml_backend_is_metal(backend));

    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_set_abort_callback(ctx, abort_callback, user_data);
}

bool ggml_backend_metal_supports_family(ggml_backend_t backend, int family) {
    GGML_ASSERT(ggml_backend_is_metal(backend));

    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    return ggml_metal_supports_family(ctx, family);
}

void ggml_backend_metal_capture_next_compute(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_metal(backend));

    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_capture_next_compute(ctx);
}

// backend device

static const char * ggml_backend_metal_device_get_name(ggml_backend_dev_t dev) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx_dev);

    return props_dev->name;
}

static const char * ggml_backend_metal_device_get_description(ggml_backend_dev_t dev) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    return ggml_metal_device_get_props(ctx_dev)->desc;
}

static void ggml_backend_metal_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_device_get_memory(ctx_dev, free, total);
}

static enum ggml_backend_dev_type ggml_backend_metal_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_metal_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    props->name        = ggml_backend_metal_device_get_name(dev);
    props->description = ggml_backend_metal_device_get_description(dev);
    props->type        = ggml_backend_metal_device_get_type(dev);

    props->memory_unified = ggml_metal_device_get_props(ctx_dev)->has_unified_memory;

    ggml_backend_metal_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                = */ true,
        /* .host_buffer          = */ false,
        /* .buffer_from_host_ptr = */ true,
        /* .events               = */ true,
        /* .mmap_support         = */ true,
        /* .copy_stream          = */ false,
    };
}

static ggml_backend_t ggml_backend_metal_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_t ctx = ggml_metal_init(ctx_dev);
    if (ctx == NULL) {
        GGML_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return NULL;
    }

    ggml_backend_t backend = (ggml_backend_t) malloc(sizeof(ggml_backend));

    *backend = {
        /* .guid      = */ ggml_backend_metal_guid(),
        /* .interface = */ ggml_backend_metal_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };

    ggml_backend_metal_set_n_cb(backend, ggml_backend_metal_default_n_cb());

    return backend;

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_metal_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx_dev);

    return props_dev->use_shared_buffers ? ggml_backend_metal_buffer_type_shared(props_dev->device) : ggml_backend_metal_buffer_type_private(props_dev->device);
}

static ggml_backend_buffer_t ggml_backend_metal_device_buffer_mapped(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_buffer_t res = ggml_metal_buffer_map(ctx_dev, ptr, size, max_tensor_size);
    if (res == NULL) {
        return NULL;
    }

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx_dev);

    return ggml_backend_buffer_init(ggml_backend_metal_buffer_type_mapped(props_dev->device), ggml_backend_metal_buffer_shared_i, res, size);
}

static bool ggml_backend_metal_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
#ifdef GGML_METAL_CUSTOM_OPS
    if (ggml_backend_metal_custom_matches(op)) { return true; }
#endif

    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    if (op->op == GGML_OP_GATED_DELTA_NET_DEFERRED && !ggml_backend_dev_supports_inplace_src(dev, op->src[6])) {
        return false;
    }
    if (op->op == GGML_OP_GDN_CONV_DEFERRED && !ggml_backend_dev_supports_inplace_src(dev, op->src[2])) {
        return false;
    }

    // a tensor in the REPACK buffer can only be the repacked weights of a MUL_MAT_ID (the types of ggml_metal_r32_supported)
    // or a Q8_0 r32 LM head: the tile mat-vec kernels (also fused with the GLU or the routing weights), the grouped and
    // sorted matrix-unit kernels and, for q8_0 only, mul_mm_id read the expert tiles, the r32 skinny tile and
    // kernel_get_rows_q8_0_r32 the head's; no other kernel does
    // (the scheduler asks about the weights themselves too, as NONE ops that run nothing)
    if (op->op == GGML_OP_NONE) {
        return true;
    }
    if (ggml_metal_tensor_in_repack(op)) {
        // row views of an r32 LM head (the DFlash2 draft vocabulary's ranges), which run nothing
        return op->op == GGML_OP_VIEW && ggml_metal_mul_mat_r32_head(op);
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (op->src[i] && ggml_metal_tensor_in_repack(op->src[i])) {
            if (op->op == GGML_OP_MUL_MAT && i == 0) {
                if (!ggml_metal_mul_mat_r32_head(op->src[0]) || !ggml_metal_device_get_props(ctx_dev)->has_tensor_mmid ||
                    op->src[1]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                    op->src[1]->ne[2] != 1 || op->src[1]->ne[3] != 1 || op->src[1]->nb[0] != sizeof(float) ||
                    op->src[1]->nb[1] % 16 != 0 || op->nb[0] != sizeof(float)) {
                    return false;
                }
                continue;
            }
            // rows of a whole r32 LM head as f32 (kernel_get_rows_q8_0_r32: DSpine's lattice, clef's option embeddings)
            if (op->op == GGML_OP_GET_ROWS && i == 0) {
                if (op->src[0]->view_src != nullptr || !ggml_metal_mul_mat_r32_head(op->src[0]) ||
                    op->src[1]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
                    return false;
                }
                continue;
            }
            if ((op->op != GGML_OP_MUL_MAT_ID && op->op != GGML_OP_MUL_MAT_ID_X) || i != 0 || !ggml_metal_tensor_is_r32(op->src[i]) ||
                op->src[1]->type != GGML_TYPE_F32 || !ggml_metal_device_get_props(ctx_dev)->has_tensor_mmid) {
                return false;
            }
        }
    }

    return ggml_metal_device_supports_op(ctx_dev, op);
}

static bool ggml_backend_metal_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return
        buft->device == dev && (
        buft->iface.get_name == ggml_backend_metal_buffer_type_shared_get_name ||
        buft->iface.get_name == ggml_backend_metal_buffer_type_private_get_name ||
        buft->iface.get_name == ggml_backend_metal_buffer_type_mapped_get_name ||
        buft->iface.get_name == ggml_backend_metal_buffer_type_repack_get_name);

    GGML_UNUSED(dev);
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_metal_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    return (op->op == GGML_OP_MUL_MAT ||
            op->op == GGML_OP_MUL_MAT_ID) &&
            get_op_batch_size(op) >= ggml_metal_device_get_props(ctx_dev)->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_metal_device_event_new(ggml_backend_dev_t dev) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_event_t event = ggml_metal_device_event_init(ctx_dev);
    GGML_ASSERT(event);

    ggml_backend_event_t ev = new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };

    return ev;
}

static void ggml_backend_metal_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_event_t ev = (ggml_metal_event_t)event->context;

    ggml_metal_device_event_free(ctx_dev, ev);

    delete event;
}

static void ggml_backend_metal_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_event_t evt = (ggml_metal_event_t)event->context;

    ggml_metal_device_event_synchronize(ctx_dev, evt);
}

static ggml_backend_device_i ggml_backend_metal_device_i = {
    /* .get_name             = */ ggml_backend_metal_device_get_name,
    /* .get_description      = */ ggml_backend_metal_device_get_description,
    /* .get_memory           = */ ggml_backend_metal_device_get_memory,
    /* .get_type             = */ ggml_backend_metal_device_get_type,
    /* .get_props            = */ ggml_backend_metal_device_get_props,
    /* .init_backend         = */ ggml_backend_metal_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_metal_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_metal_device_buffer_mapped,
    /* .supports_op          = */ ggml_backend_metal_device_supports_op,
    /* .supports_buft        = */ ggml_backend_metal_device_supports_buft,
    /* .offload_op           = */ ggml_backend_metal_device_offload_op,
    /* .event_new            = */ ggml_backend_metal_device_event_new,
    /* .event_free           = */ ggml_backend_metal_device_event_free,
    /* .event_synchronize    = */ ggml_backend_metal_device_event_synchronize,
};

// backend registry

struct ggml_backend_metal_reg {
    std::vector<ggml_backend_dev_t> devices;
};

typedef struct ggml_backend_metal_reg * ggml_backend_metal_reg_t;

static ggml_backend_metal_reg_t ggml_backend_metal_reg_init(void) {
    ggml_backend_metal_reg_t ctx = new struct ggml_backend_metal_reg;

    return ctx;
}

static void ggml_backend_metal_reg_free(ggml_backend_metal_reg_t ctx) {
    delete ctx;
}

struct ggml_backend_metal_reg_deleter {
    void operator()(ggml_backend_metal_reg_t ctx) {
        ggml_backend_metal_reg_free(ctx);
    }
};

typedef std::unique_ptr<struct ggml_backend_metal_reg, ggml_backend_metal_reg_deleter> ggml_backend_metal_reg_ptr;

static const char * ggml_backend_metal_reg_get_name(ggml_backend_reg_t reg) {
    return GGML_METAL_NAME;

    GGML_UNUSED(reg);
}

static size_t ggml_backend_metal_reg_device_count(ggml_backend_reg_t reg) {
    ggml_backend_metal_reg_t ctx = (ggml_backend_metal_reg_t)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_metal_reg_device_get(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_metal_reg_t ctx = (ggml_backend_metal_reg_t)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature g_ggml_backend_metal_features[] = {
#if defined(GGML_METAL_EMBED_LIBRARY)
    { "EMBED_LIBRARY", "1" },
#endif
    { NULL, NULL },
};

static ggml_backend_feature * ggml_backend_metal_get_features(ggml_backend_reg_t reg) {
    return g_ggml_backend_metal_features;

    GGML_UNUSED(reg);
}

// whether a FLASH_ATTN_EXT op over kv_rows lists takes the matrix-unit kernel on this device, reached via proc_address:
// llama shares a list between 8 tokens of a prompt only where it does (on the vec kernel a shared list costs as much
// as 8 lists of their own)
static bool ggml_backend_metal_fa_rows_tensor(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    return op->op == GGML_OP_FLASH_ATTN_EXT &&
        ggml_metal_op_flash_attn_ext_use_rows_tensor(op, ggml_metal_device_get_props(ctx_dev)->has_tensor);
}

// the tokens that share a kv_rows list of a prompt-size ubatch where a device without the tensor API runs such lists
// on simdgroup matrices (kernel_flash_attn_ext_rows_sg), 0 where it keeps the prompt on the dense mask, reached via
// proc_address. a list attends the union of its tokens' picks: Qwen4-35B-A3B Q8_0 on an M3 Ultra, llama-bench pp2048
// at d0/d32k, ub 2048: dense mask 2053/1723, lists of 2 2170/1914, of 4 2206/1914, of 8 2164/1772 t/s
static int32_t ggml_backend_metal_fa_rows_sg(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    if (!ggml_metal_op_flash_attn_ext_use_rows_sg(op, ggml_metal_device_get_props(ctx_dev), true)) {
        return 0;
    }

    // GGML_METAL_FA_ROWS_SG_GRP=2/4/8, any other value takes the default with a warning
    static const int32_t n_grp = [] {
        const char * e = getenv("GGML_METAL_FA_ROWS_SG_GRP");
        const int32_t n = e ? atoi(e) : 4;
        if (n != 2 && n != 4 && n != 8) {
            GGML_LOG_WARN("%s: GGML_METAL_FA_ROWS_SG_GRP=%s is not 2, 4 or 8, using 4\n", "ggml_backend_metal_fa_rows_sg", e);
            return 4;
        }
        return n;
    }();

    // the lists stay on the dense mask where the pipeline cannot run a simdgroup per token of a list
    ggml_metal_library_t lib = ggml_metal_device_get_library(ctx_dev);
    ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_rows_sg(lib, op, n_grp);
    if (!pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < 32*n_grp) {
        return 0;
    }

    return n_grp;
}

// test/tune-only override for the FA vec (Q, NE) selection, reached via proc_address.
static void ggml_backend_metal_tuning_set_fa_vec_override(int Q, int NE) {
    ggml_metal_tuning::fa_vec_set_override({ (int8_t) Q, (int8_t) NE });
}

static void ggml_backend_metal_tuning_clear_fa_vec_override(void) {
    ggml_metal_tuning::fa_vec_clear_override();
}

static int ggml_backend_metal_tuning_fa_vec_ne11_bucket(int64_t ne11) {
    return ggml_metal_tuning::fa_vec_ne11_bucket(ne11);
}

static int ggml_backend_metal_tuning_fa_vec_ne01_bucket(int64_t ne01) {
    return ggml_metal_tuning::fa_vec_ne01_bucket(ne01);
}

static int ggml_backend_metal_tuning_fa_vec_baseline_ne(int dk, int dv) {
    return ggml_metal_tuning::fa_vec_baseline_ne(dk, dv);
}

static const char * ggml_backend_metal_tuning_device_token(ggml_backend_dev_t dev) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    return ggml_metal_device_id_token(ggml_metal_device_get_props(ctx_dev)->device_id);
}

// generic fusion debugging API (ad-hoc proc-address mechanism): the test resolves the device
// fusion context once and passes that opaque handle to the rest of the functions
typedef void * ggml_backend_fusion_t;

static ggml_backend_fusion_t ggml_backend_metal_fusion_get(ggml_backend_dev_t dev) {
    return ggml_metal_device_get_fusion_info((ggml_metal_device_t)dev->context);
}

static void ggml_backend_metal_fusion_stats_init(ggml_backend_fusion_t finfo) {
    ggml_metal_fusion_info_stats_init((struct ggml_metal_fusion_info *) finfo);
}

static void ggml_backend_metal_fusion_stats_reset(ggml_backend_fusion_t finfo) {
    ggml_metal_fusion_info_stats_reset((struct ggml_metal_fusion_info *) finfo);
}

static int ggml_backend_metal_fusion_stats_get(ggml_backend_fusion_t finfo, const char ** labels, uint64_t * counts, int n) {
    return ggml_metal_fusion_info_stats_get((struct ggml_metal_fusion_info *) finfo, labels, counts, n);
}

static void ggml_backend_metal_fusion_set_enabled(ggml_backend_fusion_t finfo, bool enabled) {
    ggml_metal_fusion_info_set_enabled((struct ggml_metal_fusion_info *) finfo, enabled);
}

// signed FWHT fusion counter for test-backend-ops; the first call turns the device stats on
static uint64_t ggml_backend_metal_fwht_fusion_count(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_metal(backend));

    struct ggml_metal_fusion_info * finfo = ggml_metal_device_get_fusion_info((ggml_metal_device_t) backend->device->context);
    ggml_metal_fusion_info_stats_init(finfo);

    // the counters are indexed like the fusion table
    const int n = ggml_metal_fusion_info_n_fusions(finfo);

    uint64_t res = 0;
    for (int i = 0; i < n; i++) {
        if (ggml_metal_fusion_id_at(i) == GGML_METAL_FUSION_FWHT_SIGNED) {
            res += ggml_metal_fusion_info_count(finfo, i);
        }
    }

    return res;
}

// depth mix fusion counter for test-backend-ops; the first call turns the device stats on
static uint64_t ggml_backend_metal_depth_mix_fusion_count(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_metal(backend));

    struct ggml_metal_fusion_info * finfo = ggml_metal_device_get_fusion_info((ggml_metal_device_t) backend->device->context);
    ggml_metal_fusion_info_stats_init(finfo);

    uint64_t res = 0;
    for (int i = 0; i < ggml_metal_fusion_info_n_fusions(finfo); i++) {
        if (ggml_metal_fusion_id_at(i) == GGML_METAL_FUSION_DEPTH_MIX) {
            res += ggml_metal_fusion_info_count(finfo, i);
        }
    }

    return res;
}

static bool ggml_backend_metal_enable_conv_1d_mm(ggml_backend_t backend, ggml_tensor * op) {
    auto * device = (ggml_metal_device_t) ggml_backend_get_device(backend)->context;
    auto * lib = ggml_metal_device_get_library(device);
    const auto * props = ggml_metal_device_get_props(device);
    if (!lib || !props->has_simdgroup_mm || op->op != GGML_OP_CONV_2D) {
        return false;
    }

    const auto * weights = op->src[0];
    const auto * input = op->src[1];
    constexpr int64_t tile_size = 64;
    constexpr int64_t max_dim = INT32_MAX - tile_size;
    if (weights->type != GGML_TYPE_F16 || input->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(weights) || !ggml_is_contiguous(input) ||
            weights->ne[1] != 1 || input->ne[1] != 1 || input->ne[3] != 1 || op->ne[1] != 1 ||
            op->ne[0] > max_dim || input->ne[0] > max_dim || weights->ne[3] > max_dim ||
            weights->ne[2] <= 0 || weights->ne[0] > max_dim / weights->ne[2] ||
            ggml_nbytes(input) > UINT32_MAX ||
            ggml_get_op_params_i32(op, 0) != 1 || ggml_get_op_params_i32(op, 1) != 1 ||
            ggml_get_op_params_i32(op, 2) != 0 || ggml_get_op_params_i32(op, 3) != 0 ||
            ggml_get_op_params_i32(op, 4) <= 0 || ggml_get_op_params_i32(op, 5) != 1) {
        return false;
    }

    const auto pipeline = ggml_metal_library_get_pipeline_conv_2d_mm(lib, op);
    if (!pipeline.pipeline || props->max_theadgroup_memory_size < pipeline.smem ||
            ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < 32 * pipeline.nsg) {
        return false;
    }
    ggml_set_op_params_i32(op, GGML_METAL_CONV_1D_MM_PARAM, 1);
    return true;
}

// the REPACK buffer type comes before the default one, so the loader puts the MUL_MAT_ID weights of the tile types in it; only on
// devices with the matrix-unit MUL_MAT_ID (has_tensor_mmid), whose lane layout the tiles follow, and by default not on iOS
// (use_repack, set at device init: GGML_METAL_REPACK_DISABLE keeps the weights in their file layout,
// GGML_METAL_REPACK_ENABLE opts in on iOS)
static ggml_backend_buffer_type_t * ggml_backend_metal_device_get_preferred_bufts(ggml_backend_dev_t dev) {
    static thread_local ggml_backend_buffer_type_t bufts[2] = {};

    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx_dev);

    bufts[0] = props_dev->use_repack ? ggml_backend_metal_buffer_type_repack(props_dev->device) : nullptr;
    bufts[1] = nullptr;

    return bufts;
}

static void * ggml_backend_metal_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "ggml_backend_dev_get_preferred_bufts") == 0) {
        return (void *)ggml_backend_metal_device_get_preferred_bufts;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_metal_get_features;
    }
    if (strcmp(name, "ggml_backend_metal_enable_conv_1d_mm") == 0) {
        return (void *)ggml_backend_metal_enable_conv_1d_mm;
    }
    if (strcmp(name, "ggml_backend_metal_fa_rows_tensor") == 0) {
        return (void *)ggml_backend_metal_fa_rows_tensor;
    }
    if (strcmp(name, "ggml_backend_metal_fa_rows_sg") == 0) {
        return (void *)ggml_backend_metal_fa_rows_sg;
    }
    if (strcmp(name, "ggml_backend_metal_tuning_set_fa_vec_override") == 0) {
        return (void *)ggml_backend_metal_tuning_set_fa_vec_override;
    }
    if (strcmp(name, "ggml_backend_metal_tuning_clear_fa_vec_override") == 0) {
        return (void *)ggml_backend_metal_tuning_clear_fa_vec_override;
    }
    if (strcmp(name, "ggml_backend_metal_tuning_fa_vec_ne11_bucket") == 0) {
        return (void *)ggml_backend_metal_tuning_fa_vec_ne11_bucket;
    }
    if (strcmp(name, "ggml_backend_metal_tuning_fa_vec_ne01_bucket") == 0) {
        return (void *)ggml_backend_metal_tuning_fa_vec_ne01_bucket;
    }
    if (strcmp(name, "ggml_backend_metal_tuning_fa_vec_baseline_ne") == 0) {
        return (void *)ggml_backend_metal_tuning_fa_vec_baseline_ne;
    }
    if (strcmp(name, "ggml_backend_metal_tuning_device_token") == 0) {
        return (void *)ggml_backend_metal_tuning_device_token;
    }
    // generic fusion debugging API (ad-hoc proc-address mechanism, not part of the official
    // ggml backend interface yet; a backend that adopts it exports these exact names)
    if (strcmp(name, "ggml_backend_fusion_get") == 0) {
        return (void *)ggml_backend_metal_fusion_get;
    }
    if (strcmp(name, "ggml_backend_fusion_stats_init") == 0) {
        return (void *)ggml_backend_metal_fusion_stats_init;
    }
    if (strcmp(name, "ggml_backend_fusion_stats_reset") == 0) {
        return (void *)ggml_backend_metal_fusion_stats_reset;
    }
    if (strcmp(name, "ggml_backend_fusion_stats_get") == 0) {
        return (void *)ggml_backend_metal_fusion_stats_get;
    }
    if (strcmp(name, "ggml_backend_fusion_set_enabled") == 0) {
        return (void *)ggml_backend_metal_fusion_set_enabled;
    }
    if (strcmp(name, "ggml_backend_metal_fwht_fusion_count") == 0) {
        return (void *)ggml_backend_metal_fwht_fusion_count;
    }
    if (strcmp(name, "ggml_backend_metal_depth_mix_fusion_count") == 0) {
        return (void *)ggml_backend_metal_depth_mix_fusion_count;
    }

    return NULL;

    GGML_UNUSED(reg);
}

static ggml_backend_reg_i ggml_backend_metal_reg_i = {
    /* .get_name         = */ ggml_backend_metal_reg_get_name,
    /* .get_device_count = */ ggml_backend_metal_reg_device_count,
    /* .get_device       = */ ggml_backend_metal_reg_device_get,
    /* .get_proc_address = */ ggml_backend_metal_get_proc_address,
};

static ggml_backend_dev_t ggml_backend_metal_device_init(ggml_backend_reg_t reg, int device) {
    return new ggml_backend_device {
        /* .iface   = */ ggml_backend_metal_device_i,
        /* .reg     = */ reg,
        /* .context = */ ggml_metal_device_get(device, g_devices),
    };
}

static void ggml_backend_metal_device_free(ggml_backend_dev_t dev) {
    delete dev;
}

struct ggml_backend_device_deleter {
    void operator()(ggml_backend_dev_t ctx) {
        ggml_backend_metal_device_free(ctx);
    }
};

typedef std::unique_ptr<ggml_backend_device, ggml_backend_device_deleter> ggml_backend_device_ptr;

ggml_backend_reg_t ggml_backend_metal_reg(void) {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);

        const char * env = getenv("GGML_METAL_DEVICES");
        if (env) {
            g_devices = atoi(env);
        }

        static std::vector<ggml_backend_device_ptr> devs;

        if (!initialized) {
            // workaround macOS limitation (kIOGPUCommandBufferCallbackErrorImpactingInteractivity) until proper fix becomes possible
            // ref: https://github.com/ggml-org/llama.cpp/issues/20141#issuecomment-4272947703
            setenv("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1", true);

            static ggml_backend_metal_reg_ptr reg_ctx(ggml_backend_metal_reg_init());

            for (int i = 0; i < g_devices; ++i) {
                auto * dev = ggml_backend_metal_device_init(&reg, i);

                // Skip unusable devices (e.g. paravirtualized GPUs with no working simdgroup
                // intrinsics).
                if (!ggml_metal_device_get_props((ggml_metal_device_t)dev->context)->has_simdgroup_reduction) {
                    GGML_LOG_WARN("%s: skipping Metal device %d (no simdgroup reduction support)\n", __func__, i);
                    ggml_backend_metal_device_free(dev);
                    continue;
                }

                devs.emplace_back(dev);

                reg_ctx->devices.push_back(dev);
            }

            reg = {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_metal_reg_i,
                /* .context     = */ reg_ctx.get(),
            };
        }

        initialized = true;
    }

    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_metal_reg)
