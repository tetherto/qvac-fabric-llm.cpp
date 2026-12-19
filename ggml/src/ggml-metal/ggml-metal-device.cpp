#include "ggml-metal-device.h"
#include "ggml-metal-common.h"
#include "ggml-metal-fusion.h"

#include "ggml-metal-impl.h"
#include "ggml-metal-tuning.h"

#include "ggml-impl.h"

#include <algorithm>
#include <cassert>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_metal_device_deleter {
    void operator()(ggml_metal_device_t ctx) {
        ggml_metal_device_free(ctx);
    }
};

typedef std::unique_ptr<ggml_metal_device, ggml_metal_device_deleter> ggml_metal_device_ptr;

ggml_metal_device_t ggml_metal_device_get(int device, int n_devices) {
    // Cache one ggml_metal_device per device index. Each ggml_metal_device_init
    // compiles the entire embedded ggml-metal source through MTLCompilerService,
    // which is a sizeable. Two concurrent library compiles inside MTLCompilerService blow
    // through its 100 MB ActiveSoft cap on iOS and the kernel jetsam-corpses it,
    // leaving the addon unable to build pipelines for the mmproj graph.
    static std::mutex mutex;
    static std::vector<ggml_metal_device_ptr> devs;

    std::lock_guard<std::mutex> lock(mutex);

    if (device < 0) {
        return nullptr;
    }

    while ((int) devs.size() <= device) {
        devs.emplace_back(nullptr);
    }

    if (devs[device] == nullptr) {
        GGML_LOG_INFO("ggml_metal_device_get: initialising device %d (this triggers a single newLibraryWithSource compile)\n", device);
        devs[device].reset(ggml_metal_device_init(device, n_devices));
        if (devs[device] != nullptr) {
            ggml_metal_fusion_set_hc_mix_big_supported(ggml_metal_device_get_props(devs[device].get())->has_tensor_mmid);
        }
    }

    return devs[device].get();
}

struct ggml_metal_pipelines {
    std::unordered_map<std::string, ggml_metal_pipeline_t> data;
};

ggml_metal_pipelines_t ggml_metal_pipelines_init(void) {
    ggml_metal_pipelines_t res = new ggml_metal_pipelines();

    return res;
}

void ggml_metal_pipelines_free(ggml_metal_pipelines_t ppls) {
    if (!ppls) {
        return;
    }

    for (auto it = ppls->data.begin(); it != ppls->data.end(); ++it) {
        ggml_metal_pipeline_free(it->second);
    }

    delete ppls;
}

void ggml_metal_pipelines_add(ggml_metal_pipelines_t ppls, const char * name, ggml_metal_pipeline_t pipeline) {
    ppls->data[name] = pipeline;
}

ggml_metal_pipeline_t ggml_metal_pipelines_get(ggml_metal_pipelines_t ppls, const char * name) {
    if (ppls->data.find(name) == ppls->data.end()) {
        return nullptr;
    }

    return ppls->data[name];
}

struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_base(ggml_metal_library_t lib, ggml_op op) {
    char base[256];
    char name[256];

    const char * op_str = "undefined";
    switch (op) {
        case GGML_OP_ADD_ID: op_str = "add_id"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_%s", op_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_cpy(ggml_metal_library_t lib, ggml_type tsrc, ggml_type tdst) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cpy_%s_%s", ggml_type_name(tsrc), ggml_type_name(tdst));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pool_1d(ggml_metal_library_t lib, const ggml_tensor * op, ggml_op_pool op_pool) {
    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32 && op->src[0]->type == op->type);

    const char * pool_str = "undefined";
    switch (op_pool) {
        case GGML_OP_POOL_AVG: pool_str = "avg"; break;
        case GGML_OP_POOL_MAX: pool_str = "max"; break;
        default: GGML_ASSERT(false && "not implemented");
    };

    char base[256];
    char name[256];

    snprintf(base, sizeof(base), "kernel_pool_1d_%s_%s", pool_str, ggml_type_name(op->src[0]->type));
    snprintf(name, sizeof(name), "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pool_2d(ggml_metal_library_t lib, const ggml_tensor * op, ggml_op_pool op_pool) {
    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32 && op->src[0]->type == op->type);

    const char * pool_str = "undefined";
    switch (op_pool) {
        case GGML_OP_POOL_AVG: pool_str = "avg"; break;
        case GGML_OP_POOL_MAX: pool_str = "max"; break;
        default: GGML_ASSERT(false && "not implemented");
    };

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_pool_2d_%s_%s", pool_str, ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_get_rows(ggml_metal_library_t lib, ggml_type tsrc, bool vec4, bool small) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_get_rows_%s%s%s", ggml_type_name(tsrc), vec4 ? "_4" : "", small ? "_small" : "");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_set_rows(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const auto tsrc = op->src[0]->type;
    const auto tidx = op->src[1]->type;
    const auto tdst = op->type;

    snprintf(base, 256, "kernel_set_rows_%s_%s_%s", ggml_type_name(tsrc), ggml_type_name(tidx), ggml_type_name(tdst));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_diag(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int n = op->src[0]->ne[0];

    snprintf(base, 256, "kernel_diag_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_n=%d", base, n);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.nsg  = 1;
    res.smem = 0;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_repeat(ggml_metal_library_t lib, ggml_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_repeat_%s", ggml_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_concat(ggml_metal_library_t lib, ggml_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_concat_%s", ggml_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_unary(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case GGML_OP_SCALE:      op_num = OP_UNARY_NUM_SCALE;      break;
        case GGML_OP_FILL:       op_num = OP_UNARY_NUM_FILL;       break;
        case GGML_OP_CLAMP:      op_num = OP_UNARY_NUM_CLAMP;      break;
        case GGML_OP_SQR:        op_num = OP_UNARY_NUM_SQR;        break;
        case GGML_OP_SQRT:       op_num = OP_UNARY_NUM_SQRT;       break;
        case GGML_OP_SIN:        op_num = OP_UNARY_NUM_SIN;        break;
        case GGML_OP_COS:        op_num = OP_UNARY_NUM_COS;        break;
        case GGML_OP_LOG:        op_num = OP_UNARY_NUM_LOG;        break;
        case GGML_OP_LEAKY_RELU: op_num = OP_UNARY_NUM_LEAKY_RELU; break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_TANH:        op_num = OP_UNARY_NUM_TANH;        break;
                case GGML_UNARY_OP_RELU:        op_num = OP_UNARY_NUM_RELU;        break;
                case GGML_UNARY_OP_SIGMOID:     op_num = OP_UNARY_NUM_SIGMOID;     break;
                case GGML_UNARY_OP_GELU:        op_num = OP_UNARY_NUM_GELU;        break;
                case GGML_UNARY_OP_GELU_ERF:    op_num = OP_UNARY_NUM_GELU_ERF;    break;
                case GGML_UNARY_OP_GELU_QUICK:  op_num = OP_UNARY_NUM_GELU_QUICK;  break;
                case GGML_UNARY_OP_SILU:        op_num = OP_UNARY_NUM_SILU;        break;
                case GGML_UNARY_OP_ELU:         op_num = OP_UNARY_NUM_ELU;         break;
                case GGML_UNARY_OP_NEG:         op_num = OP_UNARY_NUM_NEG;         break;
                case GGML_UNARY_OP_ABS:         op_num = OP_UNARY_NUM_ABS;         break;
                case GGML_UNARY_OP_SGN:         op_num = OP_UNARY_NUM_SGN;         break;
                case GGML_UNARY_OP_STEP:        op_num = OP_UNARY_NUM_STEP;        break;
                case GGML_UNARY_OP_HARDSWISH:   op_num = OP_UNARY_NUM_HARDSWISH;   break;
                case GGML_UNARY_OP_HARDSIGMOID: op_num = OP_UNARY_NUM_HARDSIGMOID; break;
                case GGML_UNARY_OP_EXP:         op_num = OP_UNARY_NUM_EXP;         break;
                case GGML_UNARY_OP_SOFTPLUS:    op_num = OP_UNARY_NUM_SOFTPLUS;    break;
                case GGML_UNARY_OP_EXPM1:       op_num = OP_UNARY_NUM_EXPM1;       break;
                case GGML_UNARY_OP_FLOOR:       op_num = OP_UNARY_NUM_FLOOR;       break;
                case GGML_UNARY_OP_CEIL:        op_num = OP_UNARY_NUM_CEIL;        break;
                case GGML_UNARY_OP_ROUND:       op_num = OP_UNARY_NUM_ROUND;       break;
                case GGML_UNARY_OP_TRUNC:       op_num = OP_UNARY_NUM_TRUNC;       break;
                case GGML_UNARY_OP_XIELU:       op_num = OP_UNARY_NUM_XIELU;       break;
                default: GGML_ABORT("fatal error");
            } break;
        default: GGML_ABORT("fatal error");
    };

    const char * t0_str = ggml_type_name(op->src[0]->type);
    const char * t_str  = ggml_type_name(op->type);

    const bool is_c4 = op->src[0]->ne[0] % 4 == 0;
    const bool is_cnt = ggml_is_contiguous(op->src[0]) && ggml_nelements(op) < 32768;

    snprintf(base, 256, "kernel_unary_%s_%s%s", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d_cnt=%d", base, op_num, is_cnt);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_UNARY + 0);
        ggml_metal_cv_set_bool (cv, is_cnt, FC_UNARY + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.c4  = is_c4;
    res.cnt = is_cnt;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_unary_mul(ggml_metal_library_t lib, const ggml_tensor * unary, const ggml_tensor * mul) {
    char base[256];
    char name[256];

    int op_num = -1;
    switch (ggml_get_unary_op(unary)) {
        case GGML_UNARY_OP_SIGMOID:  op_num = OP_UNARY_NUM_SIGMOID;  break;
        case GGML_UNARY_OP_SILU:     op_num = OP_UNARY_NUM_SILU;     break;
        case GGML_UNARY_OP_SOFTPLUS: op_num = OP_UNARY_NUM_SOFTPLUS; break;
        default: GGML_ABORT("fatal error");
    }

    const ggml_tensor * src0  = unary->src[0];
    const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];

    const bool is_c4 =
        src0->ne[0]  % 4 == 0 &&
        other->ne[0] % 4 == 0 &&
        mul->ne[0]   % 4 == 0 &&
        src0->nb[0]  == ggml_type_size(src0->type) &&
        other->nb[0] == ggml_type_size(other->type) &&
        mul->nb[0]   == ggml_type_size(mul->type);

    const bool is_cnt =
        ggml_are_same_shape(src0, other) &&
        ggml_is_contiguous(src0) &&
        ggml_is_contiguous(other) &&
        ggml_is_contiguous(mul) &&
        ggml_nelements(mul) < 32768;

    const char * t0_str = ggml_type_name(src0->type);
    const char * t_str  = ggml_type_name(mul->type);

    snprintf(base, 256, "kernel_unary_mul_%s_%s%s", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d_cnt=%d", base, op_num, is_cnt);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_UNARY + 0);
        ggml_metal_cv_set_bool (cv, is_cnt, FC_UNARY + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.c4  = is_c4;
    res.cnt = is_cnt;

    return res;
}

// true if every row of t starts 16-byte aligned, so a kernel can read it as float4
static bool ggml_metal_situ_float4_rows(const ggml_tensor * t) {
    constexpr int64_t width = 4;
    constexpr size_t  align = width*sizeof(float);

    return t->ne[0] % width == 0 && (uintptr_t) t->data % align == 0 && t->nb[1] % align == 0 && t->nb[2] % align == 0 && t->nb[3] % align == 0;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_situ(ggml_metal_library_t lib, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * dst) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    char base[256];
    char name[256];

    const bool is_c4 = ggml_metal_situ_float4_rows(gate) && ggml_metal_situ_float4_rows(up) && ggml_metal_situ_float4_rows(dst);

    snprintf(base, 256, "kernel_situ_f32%s", is_c4 ? "_4" : "");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.c4 = is_c4;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_glu(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(ggml_is_contiguous_1(op->src[0]));

    char base[256];
    char name[256];

    const char * op_str = "undefined";
    switch (op->op) {
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:        op_str = "reglu";        break;
                case GGML_GLU_OP_GEGLU:        op_str = "geglu";        break;
                case GGML_GLU_OP_SWIGLU:       op_str = "swiglu";       break;
                case GGML_GLU_OP_SWIGLU_OAI:   op_str = "swiglu_oai";   break;
                case GGML_GLU_OP_GEGLU_ERF:    op_str = "geglu_erf";    break;
                case GGML_GLU_OP_GEGLU_QUICK:  op_str = "geglu_quick";  break;
                case GGML_GLU_OP_SWIGLU_CLAMP: op_str = "swiglu_clamp"; break;
                case GGML_GLU_OP_SIGLU:        op_str = "siglu";        break;
                default: GGML_ABORT("fatal error");
            } break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_%s_%s", op_str, ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_sum(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_SUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_op_sum_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_sum_rows(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case GGML_OP_SUM_ROWS: op_num = OP_SUM_ROWS_NUM_SUM_ROWS; break;
        case GGML_OP_MEAN:     op_num = OP_SUM_ROWS_NUM_MEAN;     break;
        default: GGML_ABORT("fatal error");
    };

    const char * t0_str = ggml_type_name(op->src[0]->type);
    const char * t_str  = ggml_type_name(op->type);

    const bool is_c4 = op->src[0]->ne[0] % 4 == 0;

    snprintf(base, 256, "kernel_sum_rows_%s_%s%s", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d", base, op_num);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_SUM_ROWS + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 32*sizeof(float);

    if (is_c4) {
        res.smem *= 4;
    }

    res.c4  = is_c4;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_cumsum_blk(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_CUMSUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cumsum_blk_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_cumsum_add(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_CUMSUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cumsum_add_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_tri(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_TRI);
    GGML_ASSERT(op->src[0]->nb[0] == ggml_type_size(op->src[0]->type));

    char base[256];
    char name[256];

    const char * op_str = "tri";
    const int ttype = op->op_params[0];

    snprintf(base, 256, "kernel_%s_%s_%d", op_str, ggml_type_name(op->src[0]->type), ttype);

    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_soft_max(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(!op->src[1] || op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32);

    char base[256];
    char name[256];

    const char * suffix = "";

    if (op->src[0]->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    const ggml_type tsrc1 = op->src[1] ? op->src[1]->type : GGML_TYPE_F32;

    snprintf(base, 256, "kernel_soft_max_%s%s", ggml_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_depth_mix(ggml_metal_library_t lib, int last_mode) {
    GGML_ASSERT(last_mode >= GGML_METAL_DEPTH_MIX_LAST_NONE && last_mode <= GGML_METAL_DEPTH_MIX_LAST_NORM);

    static const char * names[] = { "kernel_depth_mix_none", "kernel_depth_mix_read", "kernel_depth_mix_norm" };
    const char * name = names[last_mode];

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    // the subgroup sums of every score and of the last state's sum of squares
    res.smem = (GGML_METAL_DEPTH_MIX_MAX_QUERIES*GGML_METAL_DEPTH_MIX_MAX_STATES + 1)*GGML_METAL_DEPTH_MIX_MAX_SIMDGROUPS*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_lightning_indexer(
        ggml_metal_library_t lib,
        const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_LIGHTNING_INDEXER);

    char base[256];
    char name[256];

    const int16_t nh   = op->src[0]->ne[1];
    const bool    rows = op->src[4] != nullptr; // ggml_lightning_indexer_rows

    snprintf(base, 256, "kernel_lightning_indexer_%s", ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s_nh=%d_rows=%d", base, nh, rows ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nh,   FC_LIGHTNING_INDEXER + 0);
        ggml_metal_cv_set_bool (cv, rows, FC_LIGHTNING_INDEXER_ROWS + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_lightning_indexer_fh(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        int32_t nsg) {
    GGML_ASSERT(op->op == GGML_OP_LIGHTNING_INDEXER);

    char base[256];
    char name[256];

    const int16_t nh   = op->src[0]->ne[1];
    const bool    rows = op->src[4] != nullptr; // ggml_lightning_indexer_rows

    snprintf(base, 256, "kernel_lightning_indexer_fh_%s_nsg%d", ggml_type_name(op->src[1]->type), nsg);
    snprintf(name, 256, "%s_nh=%d_rows=%d", base, nh, rows ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nh,   FC_LIGHTNING_INDEXER + 0);
        ggml_metal_cv_set_bool (cv, rows, FC_LIGHTNING_INDEXER_ROWS + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_rows(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K_ROWS);

    // ggml_top_k_rows_sel: an F32 score in src[0]
    const char * name = op->src[0]->type == GGML_TYPE_F32 ? "kernel_top_k_rows_sel" : "kernel_top_k_rows";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_mask(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool    fill,
        bool    has_score,
        bool    has_blocks,
        bool    has_extra,
        bool    vec) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K_MASK);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_mask%s_%s", fill ? "_fill" : "", ggml_type_name(op->type));

    ggml_metal_pipeline_with_params res;

    ggml_metal_cv_t cv = ggml_metal_cv_init();

    if (fill) {
        snprintf(name, 256, "%s_vec=%d", base, vec ? 1 : 0);

        ggml_metal_cv_set_bool(cv, vec, FC_TOP_K_MASK + 3);
    } else {
        snprintf(name, 256, "%s_sc=%d_bl=%d_ex=%d", base, has_score ? 1 : 0, has_blocks ? 1 : 0, has_extra ? 1 : 0);

        ggml_metal_cv_set_bool(cv, has_score,  FC_TOP_K_MASK + 0);
        ggml_metal_cv_set_bool(cv, has_blocks, FC_TOP_K_MASK + 1);
        ggml_metal_cv_set_bool(cv, has_extra,  FC_TOP_K_MASK + 2);
    }

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
    }

    ggml_metal_cv_free(cv);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_dsv4_hc(ggml_metal_library_t lib, const ggml_tensor * op) {
    char name[256];
    const char * base = nullptr;

    switch (op->op) {
        case GGML_OP_DSV4_HC_COMB:
            base = "kernel_dsv4_hc_comb_f32";
            snprintf(name, 256, "%s", base);
            break;
        case GGML_OP_DSV4_HC_PRE:
            base = ggml_get_op_params_i32(op, 1) != 0 ? "kernel_dsv4_hc_pre_gated_f32" : "kernel_dsv4_hc_pre_f32";
            snprintf(name, 256, "%s_n_hc=%d", base, (int) op->src[0]->ne[1]);
            break;
        case GGML_OP_DSV4_HC_POST:
            base = op->src[3] ? "kernel_dsv4_hc_post_f32" : "kernel_dsv4_hc_post_nocomb_f32";
            snprintf(name, 256, "%s", base);
            break;
        default:
            GGML_ABORT("fatal error");
    }

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = nullptr;

        if (op->op == GGML_OP_DSV4_HC_PRE) {
            cv = ggml_metal_cv_init();
            ggml_metal_cv_set_int32(cv, (int32_t) op->src[0]->ne[1], FC_DSV4_HC + 0);
        }

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        if (cv) {
            ggml_metal_cv_free(cv);
        }
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv_state(ggml_metal_library_t lib, bool norm) {
    const char * name = norm ? "kernel_ssm_conv_state_norm_f32" : "kernel_ssm_conv_state_f32";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_hc_pre_mm(ggml_metal_library_t lib, ggml_type type, int nt) {
    char base[128];
    char name[128];
    snprintf(base, sizeof(base), "kernel_hc_pre_mm_%s", ggml_type_name(type));
    snprintf(name, sizeof(name), "%s_nt=%d", base, nt);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int16(cv, (int16_t) nt, FC_HC_PRE_MM + 0);
        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_hc_pre_mm_mma(ggml_metal_library_t lib, ggml_type type, int rt) {
    GGML_ASSERT(type == GGML_TYPE_BF16 || type == GGML_TYPE_Q8_0);
    GGML_ASSERT(rt == 1 || rt == 2 || rt == 4);

    char name[128];
    snprintf(name, sizeof(name), "kernel_hc_pre_mm_mma_%s_rt%d", ggml_type_name(type), rt);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv_state_prefill(ggml_metal_library_t lib) {
    const char * name = "kernel_ssm_conv_state_prefill_f32";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv_verify(ggml_metal_library_t lib, bool tree) {
    const char * name = tree ? "kernel_ssm_conv_verify_tree_f32" : "kernel_ssm_conv_verify_f32";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_shexp_gate(ggml_metal_library_t lib) {
    const char * name = "kernel_shexp_gate_f32";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_hc_post_norm(ggml_metal_library_t lib, bool xh, bool xh_only) {
    const char * base = "kernel_dsv4_hc_post_norm_f32";
    const char * name = xh_only ? "kernel_dsv4_hc_post_norm_f32_xh_only" : xh ? "kernel_dsv4_hc_post_norm_f32_xh" : "kernel_dsv4_hc_post_norm_f32";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, xh || xh_only, FC_HC_POST_NORM + 0);
        ggml_metal_cv_set_bool(cv, xh_only,       FC_HC_POST_NORM + 1);
        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv_state_resid(ggml_metal_library_t lib, bool add) {
    const char * name = add ? "kernel_ssm_conv_state_resid_add_f32" : "kernel_ssm_conv_state_resid_f32";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_loop_ctrl(ggml_metal_library_t lib, bool up) {
    const char * name = up ? "kernel_loop_ctrl_up_f32" : "kernel_loop_ctrl_down_f32";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv(
        ggml_metal_library_t lib, const ggml_tensor * op, int32_t nc, bool use_silu) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));

    char base[256];
    char name[256];

    const char * suffix = "";

    if (op->src[1]->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    if (op->src[2]) {
        // tree windows, see ggml_ssm_conv_tree
        snprintf(base, 256, "kernel_ssm_conv_tree_%s", ggml_type_name(op->src[0]->type));
    } else {
        snprintf(base, 256, "kernel_ssm_conv_%s_%s%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type), suffix);
    }
    snprintf(name, 256, "%s_nc=%d_silu=%d", base, nc, use_silu ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, use_silu, FC_SSM_CONV + 1);
        ggml_metal_cv_set_int32(cv, nc,      FC_SSM_CONV + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv_batched(
        ggml_metal_library_t lib, const ggml_tensor * op, int ssm_conv_bs, int32_t nc, bool use_silu) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));

    char base[256];
    char name[256];

    const char * suffix = "";
    if (op->src[1]->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    snprintf(base, 256, "kernel_ssm_conv_%s_%s_batched%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type), suffix);
    snprintf(name, 256, "%s_ssm_conv_bs=%d_nc=%d_silu=%d", base, ssm_conv_bs, nc, use_silu ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, ssm_conv_bs, FC_SSM_CONV + 0);
        ggml_metal_cv_set_bool(cv, use_silu,     FC_SSM_CONV + 1);
        ggml_metal_cv_set_int32(cv, nc,          FC_SSM_CONV + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_scan(ggml_metal_library_t lib, const ggml_tensor * op, bool tail)  {
    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);

    char base[256];
    char name[256];

    const int nsg = (ne00 + 31)/32;

    snprintf(base, 256, "kernel_ssm_scan_%s%s", ggml_type_name(op->src[0]->type), tail ? "_tail" : "");
    snprintf(name, 256, "%s_nsg=%d", base, nsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    // Shared memory layout:
    // - sgptg * NW floats for partial sums (nsg * 32)
    // - sgptg floats for shared_x_dt (nsg)
    // - sgptg floats for shared_dA (nsg)
    // Total: nsg * (32 + 2) floats
    res.smem = GGML_PAD((32 + 2)*sizeof(float)*nsg, 16);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_scan_ssd_mma(ggml_metal_library_t lib, const ggml_tensor * op)  {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_ssm_scan_ssd_mma_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    // acs/exp(acs)/state-decay vectors + dtX + SAM rows + two 8x8 tiles per simdgroup
    res.smem = (3*OP_SSM_SCAN_SSD_CS +
                OP_SSM_SCAN_SSD_CS*OP_SSM_SCAN_SSD_HD +
                OP_SSM_SCAN_SSD_NSG*8*OP_SSM_SCAN_SSD_CS +
                OP_SSM_SCAN_SSD_NSG*2*8*8)*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_rwkv(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int64_t C = op->ne[0];
    const int64_t H = op->src[0]->ne[1];

    switch (op->op) {
        case GGML_OP_RWKV_WKV6:
            {
                GGML_ASSERT(op->src[5]->type == GGML_TYPE_F32);
                GGML_ASSERT(C % H == 0);
                GGML_ASSERT(C / H == 64);

                snprintf(base, 256, "kernel_rwkv_wkv6_%s", ggml_type_name(op->src[0]->type));
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                GGML_ASSERT(op->src[6]->type == GGML_TYPE_F32);
                GGML_ASSERT(C % H == 0);
                GGML_ASSERT(C / H == 64);

                snprintf(base, 256, "kernel_rwkv_wkv7_%s", ggml_type_name(op->src[0]->type));
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gdn_conv_deferred(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_UNUSED(op);

    const char * name = "kernel_gdn_conv_deferred_f32";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gated_delta_net_deferred(ggml_metal_library_t lib, const ggml_tensor * op, bool norm) {
    char base[256];
    char name[256];

    const int S_v = op->src[2]->ne[0];
    const int G   = op->src[3]->ne[0];
    const int K   = ggml_get_op_params_i32(op, 0);
    const int nsg = S_v/32;

    GGML_ASSERT(S_v % 32 == 0);

    // state rows per simdgroup: one load of k and q serves this many rows. One sequence takes 4: the scan is bound by the
    // chain of its reductions, and twice the simdgroups shorten it (M5 Ultra, Qwen4-35B-A3B, DFlash2 with 7-node trees:
    // 16.25 -> 16.02 ms a step); more sequences keep 8 (8 requests: 46.55 -> 46.72). GGML_METAL_GDN_RPS (1, 2, 4, 8) sets it
    static const int rps_env = getenv("GGML_METAL_GDN_RPS") ? atoi(getenv("GGML_METAL_GDN_RPS")) : 0;
    const int rps = rps_env == 1 || rps_env == 2 || rps_env == 4 || rps_env == 8 ? rps_env : (op->src[2]->ne[3] == 1 ? 4 : 8);

    snprintf(base, 256, "kernel_gated_delta_net_deferred_f32_%d", nsg);
    snprintf(name, 256, "%s_S_v=%d_G=%d_K=%d_rps=%d_norm=%d", base, S_v, G, K, rps, norm ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, S_v, FC_GATED_DELTA_NET_DEFERRED + 0);
        ggml_metal_cv_set_int16(cv, G,   FC_GATED_DELTA_NET_DEFERRED + 1);
        ggml_metal_cv_set_int16(cv, K,   FC_GATED_DELTA_NET_DEFERRED + 2);
        ggml_metal_cv_set_int16(cv, rps, FC_GATED_DELTA_NET_DEFERRED + 3);
        ggml_metal_cv_set_bool (cv, norm, FC_GATED_DELTA_NET_DEFERRED + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg = nsg;
    res.nr0 = rps;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gated_delta_net_verify(ggml_metal_library_t lib, const ggml_tensor * op, int nsg, bool norm) {
    char base[256];
    char name[256];

    const int K = ggml_get_op_params_i32(op, 0);

    GGML_ASSERT(nsg == 8 || nsg == 16);

    snprintf(base, 256, "kernel_gated_delta_net_verify_%d", nsg);
    snprintf(name, 256, "%s_K=%d_norm=%d", base, K, norm ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, K,    FC_GATED_DELTA_NET_DEFERRED + 2);
        ggml_metal_cv_set_bool (cv, norm, FC_GATED_DELTA_NET_DEFERRED + 5);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg = nsg;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gated_delta_net_deferred_scan(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int K = ggml_get_op_params_i32(op, 0);

    snprintf(base, 256, "kernel_gated_delta_net_deferred_scan_128");
    snprintf(name, 256, "%s_K=%d", base, K);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, K, FC_GATED_DELTA_NET_DEFERRED + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg = 4;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gated_delta_net_c8_prep(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_gated_delta_net_c8_prep");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_gated_delta_net_c8_prep", "kernel_gated_delta_net_c8_prep", nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gated_delta_net(ggml_metal_library_t lib, const ggml_tensor * op, bool raw_gates) {
    // The MLX-style SIMD-group path (two passes, see kernel_gated_delta_net_c8_prep) handles scalar-gate prefill
    // with one final-state snapshot. Other layouts and modes use the sequential kernel.
    // The chunked solve requires L2-normalized keys for stable results.
    const bool tree = op->src[6] != nullptr;

    const ggml_metal_device_props * props = ggml_metal_device_get_props(ggml_metal_library_get_device(lib));

    const bool use_mlx_c8 = !raw_gates && !tree && props->has_simdgroup_mm && ggml_metal_gdn_c8_ok(op);
    // the same prompt batches as a sequential scan with the state in registers (kernel_gated_delta_net_scan) on devices
    // with the tensor API, unless GGML_METAL_GDN_SCAN=0. With the scan on, get_alloc_size reserves no c8 scratch (ggml_metal_gdn_c8_prep_size), so a
    // scan pipeline that does not fit the device falls back to the sequential kernel below, not to c8
    const bool use_scan = use_mlx_c8 && ggml_metal_gdn_scan_ok(op, props->has_tensor);
    if (use_scan) {
        const int scan_nt = ggml_metal_gdn_scan_nt();

        char name[64];
        snprintf(name, sizeof(name), "kernel_gated_delta_net_scan_%d", scan_nt);

        ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
        if (!res.pipeline) {
            res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        }

        // threadgroup memory (floats), as kernel_gated_delta_net_scan_impl lays it out: the keys and the queries of a
        // block of 16 tokens (2 x [16, 128]), the values of the threadgroup's rows ([16, NT/8]), exp(g) and beta ([16] each)
        const int blk  = 16;
        const int d    = 128;
        const int rows = scan_nt/8;
        const size_t smem = (size_t) (2*blk*d + blk*rows + 2*blk)*sizeof(float);

        if (res.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(res) >= scan_nt && smem <= props->max_theadgroup_memory_size) {
            res.nsg      = scan_nt/32;
            res.nr0      = rows;
            res.gdn_scan = true;
            res.smem     = smem;
            return res;
        }
    }
    if (use_mlx_c8 && !use_scan) {
        ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_gated_delta_net_mlx_c8p");
        if (!res.pipeline) {
            res = ggml_metal_library_compile_pipeline(lib, "kernel_gated_delta_net_mlx_c8p", "kernel_gated_delta_net_mlx_c8p", nullptr);
        }
        if (res.pipeline) {
            res.nsg = 4;
            res.gdn_c8 = true;
            return res;
        }
    }

    char base[256];
    char name[256];

    // v is src[2], dimensions: S_v = ne[0], H = ne[1]
    const int ne20 = op->src[2]->ne[0]; // S_v
    const int ne21 = op->src[2]->ne[1]; // H
    const int ne30 = op->src[3]->ne[0]; // G
    // state is src[5], 4D [S_v, S_v, H_v, n_seqs] (s0 only); K is op param 0.
    const int K = ggml_get_op_params_i32(op, 0);

    const int nsg = op->src[2]->ne[0]/32;
    const int ne22 = op->src[2]->ne[2];
    const int16_t nt_fc = ne22 == 1 ? 1 : 0;

    GGML_ASSERT(op->src[5]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->ne[0] == ne20 * ne21);
    GGML_ASSERT(ne20 % 32 == 0);

    GGML_ASSERT(!raw_gates || ne30 == 1);

    snprintf(base, 256, "kernel_gated_delta_net_%s_%d", ggml_type_name(op->src[0]->type), nsg);
    snprintf(name, 256, "%s_ne20=%d_ne30=%d_K=%d_nt=%d_raw=%d_tree=%d", base, ne20, ne30, K, nt_fc, raw_gates, tree);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, ne20,  FC_GATED_DELTA_NET + 0);
        ggml_metal_cv_set_int16(cv, ne30,  FC_GATED_DELTA_NET + 1);
        ggml_metal_cv_set_int16(cv, K,     FC_GATED_DELTA_NET + 2);
        ggml_metal_cv_set_int16(cv, nt_fc, FC_GATED_DELTA_NET + 3);
        ggml_metal_cv_set_bool (cv, raw_gates, FC_GATED_DELTA_NET + 4);
        ggml_metal_cv_set_bool (cv, tree,      FC_GATED_DELTA_NET + 5);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg = nsg;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_solve_tri(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int nsg = 8;
    const int n   = op->src[1]->ne[1];
    const int k   = op->src[1]->ne[0];

    snprintf(base, 256, "kernel_solve_tri_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_nsg=%d_n=%d_k=%d", base, nsg, n, k);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg, FC_SOLVE_TRI + 0);
        ggml_metal_cv_set_int16(cv, n,   FC_SOLVE_TRI + 1);
        ggml_metal_cv_set_int16(cv, k,   FC_SOLVE_TRI + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg  = nsg;
    res.smem = GGML_PAD(GGML_PAD(n, 32)*nsg*sizeof(float), 16);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_ext(ggml_metal_library_t lib, const ggml_tensor * op, int nsg, int nxpsg, int r1ptg) {
    char base[256];
    char name[256];

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;
    const int       ne12  = op->src[1]->ne[2];
    const int       r2    = ne12 / op->src[0]->ne[2];
    const int       r3    = op->src[1]->ne[3] / op->src[0]->ne[3];

    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    snprintf(base, 256, "kernel_mul_mv_ext_%s_%s_r1_%d", ggml_type_name(tsrc0), ggml_type_name(tsrc1), r1ptg);
    snprintf(name, 256, "%s_nsg=%d_nxpsg=%d_ne12=%d_r2=%d_r3=%d", base, nsg, nxpsg, ne12, r2, r3);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, nxpsg,          FC_MUL_MV + 1);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

// threadgroups needed to fill the GPU
// TODO: dedup
static constexpr int64_t GGML_METAL_MIN_THREADGROUPS = 128;

// few-row MMA mat-mul: 8x8 simdgroup matrices for the src1 rows of ggml_metal_mul_mat_use_mma
static constexpr int     GGML_METAL_MMA_TILE          = 8;
static constexpr int     GGML_METAL_MMA_NT_MAX        = 4;
// the q5_K and q6_K kernels hold more state per tile: on an M3 Ultra 2 tiles beat 4 by up to 18%
static constexpr int     GGML_METAL_MMA_NT_MAX_K      = 2;
static constexpr int     GGML_METAL_MMA_SMEM_MAX      = 16384;
// from this Apple GPU family on (M5, A19) q4_K with one src1 tile runs faster on the generic kernel, and q5_K without the
// tile cap (both measured on an M5)
static constexpr int     GGML_METAL_MMA_FAMILY_APPLE10 = 10;
// q4_K with one src1 tile runs the q5_K kernel from two tiles of src0 rows per minimum threadgroup count on; with fewer
// rows the generic kernel is faster (M3 Ultra: 1024 rows 1.06x, 2048 rows 0.90-1.00x)
static constexpr int64_t GGML_METAL_MMA_Q4_K_MIN_ROWS = 2*GGML_METAL_MIN_THREADGROUPS*GGML_METAL_MMA_TILE;

// simdgroups per threadgroup for at most FEW_ROWS, at most MANY_ROWS, and more src0 rows
static constexpr int64_t GGML_METAL_MMA_FEW_ROWS      = 64;
static constexpr int64_t GGML_METAL_MMA_MANY_ROWS     = 6144;
static constexpr int     GGML_METAL_MMA_NSG_FEW_ROWS  = 32;
static constexpr int     GGML_METAL_MMA_NSG_MID_ROWS  = 16;
static constexpr int     GGML_METAL_MMA_NSG_MANY_ROWS = 8;
// simdgroups per threadgroup of MUL_MAT_ID
static constexpr int     GGML_METAL_MMA_ID_NSG        = 4;

struct ggml_metal_mma_tiling {
    int nsg; // simdgroups per threadgroup, each over a slice of K
    int nt;  // 8-row src0 tiles per threadgroup
    int rt;  // 8-row src1 tiles per threadgroup
};

// halves n while it is above limit
static int ggml_metal_halve_to_limit(int n, int64_t limit) {
    while (n > 1 && n > limit) {
        n /= 2;
    }
    return n;
}

// from APPLE10 on q8_0 runs the per-block kernel at 9..16 src1 rows too, where the generic kernel (dequantized to f32)
// was faster on an M3 Ultra: on an M5 Ultra the 2048 x 12288 q8_0 projection of Qwen4-35B-A3B at 16 rows 56.6 -> 50.6 us
static ggml_metal_mma_kind ggml_metal_mul_mv_mma_kind_on(int gpu_family, const ggml_tensor * op, int rt) {
    if (op->src[0]->type == GGML_TYPE_Q8_0 && gpu_family >= GGML_METAL_MMA_FAMILY_APPLE10) {
        return GGML_METAL_MMA_KIND_BLK;
    }

    const ggml_metal_mma_kind kind = ggml_metal_mul_mv_mma_kind(op->src[0]->type, rt);
    const bool q4_K_gen = gpu_family >= GGML_METAL_MMA_FAMILY_APPLE10 || op->src[0]->ne[1] < GGML_METAL_MMA_Q4_K_MIN_ROWS;

    return kind == GGML_METAL_MMA_KIND_Q4_K && q4_K_gen ? GGML_METAL_MMA_KIND_GEN : kind;
}

static int64_t ggml_metal_mul_mv_mma_k_step_on(int gpu_family, const ggml_tensor * op, int rt) {
    return ggml_metal_mul_mv_mma_kind_on(gpu_family, op, rt) == GGML_METAL_MMA_KIND_BLK ?
        ggml_blck_size(op->src[0]->type) : ggml_metal_mul_mv_mma_k_step(op->src[0]->type, rt);
}

// q8_0 from APPLE10 on: 17..24 src1 rows as 3 tiles of 8 rows instead of 2 of 16 (32 rows of work): on an M5 Ultra a
// Qwen4-35B-A3B Q8_0 step of 20 tokens 29.86 -> 28.77 ms, 24 tokens 30.39 -> 29.27
static int ggml_metal_mul_mv_mma_rt_on(int gpu_family, const ggml_tensor * op) {
    const int     rt    = ggml_metal_mul_mv_mma_rt(op);
    const int64_t tiles = (op->src[1]->ne[1] + GGML_METAL_MMA_TILE - 1)/GGML_METAL_MMA_TILE;

    return rt == 2 && tiles == 3 && op->src[0]->type == GGML_TYPE_Q8_0 && gpu_family >= GGML_METAL_MMA_FAMILY_APPLE10 ? 1 : rt;
}

static bool ggml_metal_mul_mv_mma_has_kind(ggml_type type) {
    return ggml_metal_mul_mv_mma_kind(type, 1) != GGML_METAL_MMA_KIND_GEN ||
           ggml_metal_mul_mv_mma_kind(type, 2) != GGML_METAL_MMA_KIND_GEN;
}

// q4_K on the q5_K kernel keeps 4 tiles: on an M3 Ultra 2 tiles run 0.88-0.95x at 4096, 6144 and 6272 src0 rows but
// 1.01-1.09x at 5120 rows and from 10240 rows, a net loss over the q4_K layers of a 27B UD-Q4_K_M model
static int ggml_metal_mul_mv_mma_nt_max(int gpu_family, ggml_metal_mma_kind kind) {
    const bool cap_q5_K = kind == GGML_METAL_MMA_KIND_Q5_K && gpu_family < GGML_METAL_MMA_FAMILY_APPLE10;

    return cap_q5_K || kind == GGML_METAL_MMA_KIND_Q6_K ? GGML_METAL_MMA_NT_MAX_K : GGML_METAL_MMA_NT_MAX;
}

static int ggml_metal_library_gpu_family(ggml_metal_library_t lib) {
    return ggml_metal_device_get_props(ggml_metal_library_get_device(lib))->gpu_family;
}

static size_t ggml_metal_mul_mv_mma_smem(int nsg, int nt, int rt) {
    // one 8x8 float simdgroup matrix per output tile
    constexpr size_t tile_bytes = 8*8*sizeof(float);
    return (size_t) nsg*nt*rt*tile_bytes;
}

// fewer src0 rows need more simdgroups per threadgroup (a finer K split) to fill the GPU.
// the tiles become narrower when the K-slice reduction buffer is too large or when too few threadgroups fill the GPU.
static ggml_metal_mma_tiling ggml_metal_op_mul_mat_mma_tiling(const ggml_tensor * op, int gpu_family) {
    const int64_t   ne00 = op->src[0]->ne[0];
    const int64_t   ne01 = op->src[0]->ne[1];

    ggml_metal_mma_tiling res;
    res.rt = ggml_metal_mul_mv_mma_rt_on(gpu_family, op);

    const int64_t n_steps = ne00/ggml_metal_mul_mv_mma_k_step_on(gpu_family, op, res.rt);

    int nsg = GGML_METAL_MMA_NSG_MANY_ROWS;
    if (ne01 <= GGML_METAL_MMA_FEW_ROWS) {
        nsg = GGML_METAL_MMA_NSG_FEW_ROWS;
    } else if (ne01 <= GGML_METAL_MMA_MANY_ROWS) {
        nsg = GGML_METAL_MMA_NSG_MID_ROWS;
    }
    res.nsg = ggml_metal_halve_to_limit(nsg, n_steps);

    const int64_t nt_smem   = GGML_METAL_MMA_SMEM_MAX/(int64_t) ggml_metal_mul_mv_mma_smem(res.nsg, 1, res.rt);
    const int64_t nt_rows   = ne01/(GGML_METAL_MIN_THREADGROUPS*GGML_METAL_MMA_TILE);
    const int nt_max = ggml_metal_mul_mv_mma_nt_max(gpu_family, ggml_metal_mul_mv_mma_kind_on(gpu_family, op, res.rt));
    res.nt = ggml_metal_halve_to_limit(nt_max, std::min(nt_smem, nt_rows));

    return res;
}

// the pipeline for the tiling, with fewer simdgroups when the device cannot run that many threads
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_auto(ggml_metal_library_t lib, const ggml_tensor * op, bool add) {
    ggml_metal_mma_tiling tiling = ggml_metal_op_mul_mat_mma_tiling(op, ggml_metal_library_gpu_family(lib));

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma(lib, op, tiling.nsg, tiling.nt, tiling.rt, add);
    while (tiling.nsg > 1 && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < tiling.nsg*32) {
        tiling.nsg /= 2;
        pipeline = ggml_metal_library_get_pipeline_mul_mv_mma(lib, op, tiling.nsg, tiling.nt, tiling.rt, add);
    }

    return pipeline;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_impl(
        ggml_metal_library_t lib, const ggml_tensor * op, int nsg, int nt, int rt, bool add, bool id, int nsplit = 1, bool glu = false) {
    char base[256];
    char name[256];

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;
    // MUL_MAT_ID picks the expert of a threadgroup from the ids, not from the batch index
    const int       ne12  = id ? 1 : op->src[1]->ne[2];
    const int       r2    = id ? 1 : ne12 / op->src[0]->ne[2];
    const int       r3    = id ? 1 : op->src[1]->ne[3] / op->src[0]->ne[3];

    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const ggml_metal_mma_kind kind = ggml_metal_mul_mv_mma_kind_on(ggml_metal_library_gpu_family(lib), op, rt);
    // the generic kernel of a type that also has its own kernel is named with _gen
    const char * gen = kind == GGML_METAL_MMA_KIND_GEN && ggml_metal_mul_mv_mma_has_kind(tsrc0) ? "_gen" : "";

    // the specialized kernels unroll over a compile-time row length
    const int ne00 = kind != GGML_METAL_MMA_KIND_GEN ? op->src[0]->ne[0] : 0;

    snprintf(base, 256, "kernel_mul_mv_mma_%s%s_%s_nt%d_rt%d", ggml_type_name(tsrc0), gen, ggml_type_name(tsrc1), nt, rt);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_ne00=%d_add=%d_id=%d_ns=%d_glu=%d", base, nsg, ne12, r2, r3, ne00, add, id, nsplit, glu);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int32(cv, ne00,           FC_MUL_MV_MMA + 4);
        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV_MMA + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV_MMA + 1);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV_MMA + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV_MMA + 3);
        ggml_metal_cv_set_bool (cv, add,            FC_MUL_MV_MMA + 5);
        ggml_metal_cv_set_bool (cv, id,             FC_MUL_MV_MMA + 6);
        ggml_metal_cv_set_int16(cv, (int16_t) nsplit, FC_MUL_MV_MMA + 7);
        ggml_metal_cv_set_bool (cv, glu,            FC_MUL_MV_MMA + 8);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    // the iq4 kernel keeps its 256-entry half2 table in shmem before the reduction
    constexpr size_t iq4_lut_bytes = 256*2*sizeof(uint16_t);
    const size_t smem = ggml_metal_mul_mv_mma_smem(nsg, nt, rt);

    res.nsg  = nsg;
    res.smem = kind == GGML_METAL_MMA_KIND_IQ4 ? std::max(smem, iq4_lut_bytes) : smem;

    res.nr0 = GGML_METAL_MMA_TILE*nt;
    res.nr1 = GGML_METAL_MMA_TILE*rt;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma(ggml_metal_library_t lib, const ggml_tensor * op, int nsg, int nt, int rt, bool add) {
    return ggml_metal_library_get_pipeline_mul_mv_mma_impl(lib, op, nsg, nt, rt, add, false);
}

// few-row MMA mat-muls whose row tiles make too few threadgroups for the GPU split K over the grid z dimension, nsplit
// slices writing partial sums: qwen4exp's hyper-connection mixer down projections [8192 -> 260] run 33 threadgroups.
// the per-block q8_0 kernel and the generic kernel (bf16, f16, f32) take the split, a batch of one, no fused residual.
// a slice keeps at least two K steps a simdgroup
static constexpr int64_t GGML_METAL_MMA_SPLITK_TG  = 128; // the threadgroups a split aims for
static constexpr int     GGML_METAL_MMA_SPLITK_MAX = 8;

int ggml_metal_op_mul_mat_mma_nsplit(const ggml_tensor * op, int gpu_family) {
    static const int     force   = getenv("GGML_METAL_MMA_SPLITK")    ? atoi(getenv("GGML_METAL_MMA_SPLITK"))    : -1;
    static const int64_t tg_want = getenv("GGML_METAL_MMA_SPLITK_TG") ? atoi(getenv("GGML_METAL_MMA_SPLITK_TG")) : GGML_METAL_MMA_SPLITK_TG;

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    if (force == 0 || src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        !ggml_is_contiguous(op)) {
        return 1;
    }

    const ggml_metal_mma_tiling tiling = ggml_metal_op_mul_mat_mma_tiling(op, gpu_family);
    const ggml_metal_mma_kind   kind   = ggml_metal_mul_mv_mma_kind_on(gpu_family, op, tiling.rt);

    const bool blk = kind == GGML_METAL_MMA_KIND_BLK && src0->type == GGML_TYPE_Q8_0;
    const bool gen = kind == GGML_METAL_MMA_KIND_GEN &&
        (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32);
    if (!blk && !gen) {
        return 1;
    }

    // the K steps of the kernel's loop: 32-weight blocks or 64-weight chunks
    const int64_t nk  = src0->ne[0]/(blk ? 32 : 64);
    const int64_t tgs = ((src0->ne[1] + 8*tiling.nt - 1)/(8*tiling.nt)) * ((src1->ne[1] + 8*tiling.rt - 1)/(8*tiling.rt));

    int64_t nsplit = force > 0 ? force : (tg_want + tgs - 1)/tgs;
    nsplit = std::min<int64_t>(nsplit, GGML_METAL_MMA_SPLITK_MAX);
    nsplit = std::min<int64_t>(nsplit, nk/(2*tiling.nsg));

    return nsplit >= 2 && 2*tgs <= tg_want ? (int) nsplit : 1;
}

// the pipeline of a K-split mat-mul, see ggml_metal_op_mul_mat_mma_nsplit
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_split(ggml_metal_library_t lib, const ggml_tensor * op, int nsplit) {
    ggml_metal_mma_tiling tiling = ggml_metal_op_mul_mat_mma_tiling(op, ggml_metal_library_gpu_family(lib));

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_impl(lib, op, tiling.nsg, tiling.nt, tiling.rt, false, false, nsplit);
    while (tiling.nsg > 1 && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < tiling.nsg*32) {
        tiling.nsg /= 2;
        pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_impl(lib, op, tiling.nsg, tiling.nt, tiling.rt, false, false, nsplit);
    }

    return pipeline;
}

// SWIGLU + few-row MMA mat-mul in one kernel: the per-block q8_0 kernel makes silu(gate)*up of src1 as it loads it
bool ggml_metal_op_mul_mat_mma_glu_ok(const ggml_tensor * op, int gpu_family) {
    const ggml_metal_mma_tiling tiling = ggml_metal_op_mul_mat_mma_tiling(op, gpu_family);

    return op->src[0]->type == GGML_TYPE_Q8_0 && ggml_metal_mul_mv_mma_kind_on(gpu_family, op, tiling.rt) == GGML_METAL_MMA_KIND_BLK;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_glu(ggml_metal_library_t lib, const ggml_tensor * op) {
    ggml_metal_mma_tiling tiling = ggml_metal_op_mul_mat_mma_tiling(op, ggml_metal_library_gpu_family(lib));

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_impl(lib, op, tiling.nsg, tiling.nt, tiling.rt, false, false, 1, true);
    while (tiling.nsg > 1 && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < tiling.nsg*32) {
        tiling.nsg /= 2;
        pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_impl(lib, op, tiling.nsg, tiling.nt, tiling.rt, false, false, 1, true);
    }

    return pipeline;
}

bool ggml_metal_op_mul_mat_hc_mix_down(const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];

    return op->op == GGML_OP_MUL_MAT && op->ne[0] == 256 + 4 && src0 != nullptr &&
        (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_Q8_0);
}

// the bytes of the partial sums after dst, for the most slices at any src1 row count (2 rows: the fewest threadgroups).
// only GGML_METAL_FUSION_HC_MIX splits a few-row MMA mat-mul, so only its down projection gets them
size_t ggml_metal_op_mul_mat_extra_splitk_mma(const ggml_tensor * op, int gpu_family) {
    if (op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_F32 ||
        !ggml_metal_op_mul_mat_hc_mix_down(op)) {
        return 0;
    }

    ggml_tensor src1 = *op->src[1];
    ggml_tensor tmp  = *op;
    src1.ne[1] = 2;
    tmp.ne[1]  = 2;
    tmp.src[1] = &src1;

    if (!ggml_metal_op_mul_mat_use_mma(&tmp)) {
        return 0;
    }

    const int nsplit = ggml_metal_op_mul_mat_mma_nsplit(&tmp, gpu_family);

    return nsplit > 1 ? (size_t) nsplit*ggml_nbytes(op) : 0;
}

// MUL_MAT_ID: each threadgroup computes 8*nt rows of one selected expert for a group of up to 8*rt (token, slot) pairs
// that selected it. there are many more threadgroups than in a mat-mul (one per row tile and group), so the K split is coarser
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_id(ggml_metal_library_t lib, const ggml_tensor * op) {
    const int gpu_family = ggml_metal_library_gpu_family(lib);

    const int rt = ggml_metal_mul_mv_mma_id_rt(op);

    int nsg = GGML_METAL_MMA_ID_NSG;
    int nt  = ggml_metal_mul_mv_mma_nt_max(gpu_family, ggml_metal_mul_mv_mma_kind_on(gpu_family, op, rt));

    nsg = ggml_metal_halve_to_limit(nsg, op->src[0]->ne[0]/ggml_metal_mul_mv_mma_k_step(op->src[0]->type, rt));

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_impl(lib, op, nsg, nt, rt, false, true);
    while (nsg > 1 && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < nsg*32) {
        nsg /= 2;
        pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_impl(lib, op, nsg, nt, rt, false, true);
    }

    return pipeline;
}

// simdgroups per threadgroup of kernel_mul_mm_id_grp, which split K
static constexpr int GGML_METAL_MM_ID_GRP_NSG = 2;
// q8_0 experts of at least GGML_METAL_MM_ID_GRP_LONG_K inputs split K over more simdgroups: the 512-row gate and up
// projections of Qwen4-35B-A3B made 16 row blocks a tile, too few threadgroups of 2 simdgroups to keep the loads in
// flight. M5 Ultra, ggml-org Q8_0: a 16-token step 24.2 -> 23.5 ms, 24 tokens 29.6 -> 28.7, 48 tokens 38.1 -> 37.1
// (16 simdgroups: 25.2 at 16 tokens; the 512-input down projections gain nothing from 4 or 8)
static constexpr int GGML_METAL_MM_ID_GRP_NSG_LONG_K = 8;
static constexpr int GGML_METAL_MM_ID_GRP_LONG_K     = 2048;

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_grp(ggml_metal_library_t lib, const ggml_tensor * op, bool sorted, bool glu, int r, int nsg_force, int h) {
    char name[256];

    GGML_ASSERT(!glu || (sorted && (op->src[0]->type == GGML_TYPE_Q8_0 || ggml_metal_tensor_is_r32(op->src[0]))));
    GGML_ASSERT(r == 1 || sorted);

    static const int pf_env = getenv("GGML_METAL_MMID_PF") ? atoi(getenv("GGML_METAL_MMID_PF")) : -1;

    const bool r32 = ggml_metal_tensor_is_r32(op->src[0]);

    // the sorted repacked q8_0 passes load the next block's activations ahead (M5 Ultra, Qwen4-35B-A3B Q8_0, with 2 gate/up
    // row tiles: llama-bench 16/32/64-token steps -0.7/-0.7/-1.5%); GGML_METAL_MMID_PF=0 turns it off
    const int pf = !sorted ? 0 : pf_env >= 0 ? (pf_env & 2) : r32 ? 2 : 0;

    char base[256];
    snprintf(base, 256, "kernel_mul_mm_id_%s%s_%s%s_%s", sorted ? "srt" : "grp", glu ? "_glu" : "", ggml_type_name(op->src[0]->type),
            r32 ? "_r32" : "", ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s_r%d_pf%d_h%d", base, r, pf, h);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int16(cv, (int16_t) r,   FC_MUL_MM_ID_GRP + 1);
        ggml_metal_cv_set_int16(cv, (int16_t) pf,  FC_MUL_MM_ID_GRP + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) h,   FC_MUL_MM_ID_GRP + 3);
        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }

    int nsg = op->src[0]->type == GGML_TYPE_Q8_0 && op->src[0]->ne[0] >= GGML_METAL_MM_ID_GRP_LONG_K ?
        GGML_METAL_MM_ID_GRP_NSG_LONG_K : GGML_METAL_MM_ID_GRP_NSG;
    if (nsg_force > 0) {
        nsg = nsg_force;
    }
    // every row tile of a threadgroup takes nsg/r simdgroups
    nsg = std::max(nsg, r);
    while (nsg > r && ggml_metal_pipeline_max_theads_per_threadgroup(res) < nsg*32) {
        nsg /= 2;
    }
    GGML_ASSERT(nsg % r == 0 && ggml_metal_pipeline_max_theads_per_threadgroup(res) >= nsg*32);

    // 32 rows per threadgroup; the iq4_nl table (256 half2), then the parts of K of simdgroups 1.. (32 rows x 16 pairs),
    // with glu those of the up rows after them
    res.nsg  = nsg;
    res.nr0  = 32;
    res.nr1  = 16;
    res.smem = std::max((size_t) 256*2*sizeof(uint16_t), (size_t) (glu ? 2 : 1)*(nsg - 1)*32*16*sizeof(float));

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm(ggml_metal_library_t lib, const ggml_tensor * op, int nsplit) {
    return ggml_metal_library_get_pipeline_mul_mm_t1(lib, op, nsplit, op->src[1]->type);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_t1(ggml_metal_library_t lib, const ggml_tensor * op, int nsplit, ggml_type tsrc1) {
    char base[256];
    char name[256];

    const ggml_type tsrc0 = op->src[0]->type;

    const bool bc_inp = op->src[0]->ne[0] % 32 != 0;

    constexpr int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;
    constexpr int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;

    const bool has_tensor = ggml_metal_device_get_props(ggml_metal_library_get_device(lib))->has_tensor;

    const bool bc_out = has_tensor
        ? (op->ne[0] % NRA != 0 || op->ne[1] % NRB != 0)
        : (op->ne[0] % 64  != 0 || op->ne[1] % 32  != 0);

    GGML_ASSERT(op->src[1]->ne[2] <= INT16_MAX && op->src[1]->ne[3] <= INT16_MAX);
    const int16_t ne12 = (int16_t) op->src[1]->ne[2];
    const int16_t ne13 = (int16_t) op->src[1]->ne[3];
    const int16_t r2   = (int16_t) (ne12 / op->src[0]->ne[2]);
    const int16_t r3   = (int16_t) (ne13 / op->src[0]->ne[3]);

    snprintf(base, 256, "kernel_mul_mm_%s_%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1));
    // nsplit is a kernel argument (ggml_metal_kargs_mul_mm), not part of the pipeline
    GGML_UNUSED(nsplit);
    snprintf(name, 256, "%s_bci=%d_bco=%d_ne12=%d_ne13=%d_r2=%d_r3=%d",
             base, bc_inp, bc_out, ne12, ne13, r2, r3);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, bc_inp, FC_MUL_MM + 0);
        ggml_metal_cv_set_bool(cv, bc_out, FC_MUL_MM + 1);
        ggml_metal_cv_set_int16(cv, ne12,  FC_MUL_MM + 2);
        ggml_metal_cv_set_int16(cv, ne13,  FC_MUL_MM + 3);
        ggml_metal_cv_set_int16(cv, r2,    FC_MUL_MM + 4);
        ggml_metal_cv_set_int16(cv, r3,    FC_MUL_MM + 5);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    if (has_tensor) {
        res.nr0 = NRA;
        res.nr1 = NRB;

        const size_t smem_a = NRA * N_MM_NK_TOTAL * sizeof(ggml_fp16_t);
        res.smem = smem_a;
    } else {
        res.nr0 = 64;
        res.nr1 = 32;

        res.smem = bc_out ? 8192 : (4096 + 2048);
    }

    res.nsg = N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;

    return res;
}

// Measured Bonsai projection shapes.
static bool ggml_metal_is_bonsai_ptq1_0_r4_shape(int64_t ne00, int64_t ne01) {
    return (ne01 == 5120 && ne00 == 17408) || (ne01 == 10240 && ne00 == 5120);
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_or_compile(ggml_metal_library_t lib, const char * name) {
    auto res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }
    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_splitk_reduce(ggml_metal_library_t lib) {
    return ggml_metal_library_get_or_compile(lib, "kernel_mul_mm_splitk_reduce");
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_hc_mix_lo(ggml_metal_library_t lib) {
    return ggml_metal_library_get_or_compile(lib, "kernel_hc_mix_lo");
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_hc_pre_mm_big(ggml_metal_library_t lib, ggml_type tw, int nf) {
    char name[128];
    snprintf(name, sizeof(name), "kernel_hc_pre_mm_big_%s_f%d", ggml_type_name(tw), nf);
    return ggml_metal_library_get_or_compile(lib, name);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mat_convrot(ggml_metal_library_t lib, const ggml_tensor * op, const char * stage) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);

    char name[256];
    snprintf(name, sizeof(name), "kernel_mul_mat_convrot_%s_%s", stage, op->src[0]->type == GGML_TYPE_F32 ? "f32" : "f16");
    return ggml_metal_library_get_or_compile(lib, name);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_convrot(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);

    return ggml_metal_library_get_or_compile(lib, "kernel_convrot_f32");
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_rope_flux(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);

    return ggml_metal_library_get_or_compile(lib, op->src[1] ? "kernel_rope_flux" : "kernel_rope_flux_permute");
}

// src1 columns per thread in the short mat-vec once all 32 lanes hold src0 rows: one column per thread launched
// ~400k one-simdgroup threadgroups for Inkling 2's relative-position bias table
static constexpr int GGML_METAL_MUL_MV_SHORT_NC = 8;

// more columns per thread only while the smaller grid still fills the GPU: decode keeps one column per thread
static int ggml_metal_mul_mv_short_nc(int ne01, int ne11, int ne12, int ne13) {
    const int     nc  = GGML_METAL_MUL_MV_SHORT_NC;
    const int64_t ntg = (int64_t) ((ne01 + 31)/32) * ((ne11 + nc - 1)/nc) * ne12 * ne13;

    return ne01 >= 32 && ntg >= GGML_METAL_MIN_THREADGROUPS ? nc : 1;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv(ggml_metal_library_t lib, const ggml_tensor * op, bool add, bool norm) {
    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    char base[256];
    char name[256];

    int nsg = 0; // number of simdgroups
    int nr0 = 0; // number of src0 rows per simdgroup
    int nr1 = 1; // number of src1 rows per threadgroup
    int nc  = 1; // number of src1 rows per thread (short kernel)

    size_t smem = 0; // shared memory

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;

    const char * suffix = "";

    bool split = false;

    // use custom matrix x vector kernel
    switch (tsrc0) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                if (ne00 < 32) {
                    nsg = 1;
                    nr0 = std::min(ne01, 32);
                    nc  = ggml_metal_mul_mv_short_nc(ne01, ne11, ne12, ne13);
                    nr1 = (32/nr0)*nc;
                    suffix = nc > 1 && ne00 % 4 == 0 ? "_short_4" : "_short";
                } else {
                    nsg = std::min(4, (ne00 + 127) / 128);
                    nr0 = 2;
                    nr1 = 1;
                    smem = 32*sizeof(float)*nr0;
                    suffix = ne00 % 4 == 0 ? "_4" : "";
                }
            } break;
        case GGML_TYPE_Q1_0:
            {
                nsg = N_SG_Q1_0;
                nr0 = N_R0_Q1_0;
            } break;
        case GGML_TYPE_Q2_0:
            {
                nsg = N_SG_Q2_0;
                nr0 = N_R0_Q2_0;
            } break;
        case GGML_TYPE_PQ2_0:
            {
                nsg = N_SG_PQ2_0;
                nr0 = N_R0_PQ2_0;
            } break;
        case GGML_TYPE_PTQ1_0:
            {
                nsg = N_SG_PTQ1_0;
                if (ne11 == 1 && ggml_metal_is_bonsai_ptq1_0_r4_shape(ne00, ne01)) {
                    nr0 = N_R0_PTQ1_0_R4;
                    suffix = "_r4";
                } else {
                    nr0 = N_R0_PTQ1_0;
                }
            } break;
        case GGML_TYPE_Q4_0:
            {
                nsg = N_SG_Q4_0;
                nr0 = N_R0_Q4_0;
            } break;
        case GGML_TYPE_Q4_1:
            {
                nsg = N_SG_Q4_1;
                nr0 = N_R0_Q4_1;
            } break;
        case GGML_TYPE_Q5_0:
            {
                nsg = N_SG_Q5_0;
                nr0 = N_R0_Q5_0;
            } break;
        case GGML_TYPE_Q5_1:
            {
                nsg = N_SG_Q5_1;
                nr0 = N_R0_Q5_1;
            } break;
        case GGML_TYPE_Q8_0:
            {
                nsg = N_SG_Q8_0;
                nr0 = N_R0_Q8_0;
                smem = 32*sizeof(float)*N_R0_Q8_0;
            } break;
        case GGML_TYPE_MXFP4:
            {
                nsg = N_SG_MXFP4;
                nr0 = N_R0_MXFP4;
            } break;
        case GGML_TYPE_NVFP4:
            {
                nsg = N_SG_NVFP4;
                nr0 = N_R0_NVFP4;
            } break;
        case GGML_TYPE_Q2_K:
            {
                nsg = N_SG_Q2_K;
                nr0 = N_R0_Q2_K;
            } break;
        case GGML_TYPE_Q3_K:
            {
                nsg = N_SG_Q3_K;
                nr0 = N_R0_Q3_K;
            } break;
        case GGML_TYPE_Q4_K:
            {
                nsg = N_SG_Q4_K;
                nr0 = N_R0_Q4_K;
            } break;
        case GGML_TYPE_Q5_K:
            {
                nsg = N_SG_Q5_K;
                nr0 = N_R0_Q5_K;
            } break;
        case GGML_TYPE_Q6_K:
            {
                nsg = N_SG_Q6_K;
                nr0 = N_R0_Q6_K;
            } break;
        case GGML_TYPE_IQ2_XXS:
            {
                nsg = N_SG_IQ2_XXS;
                nr0 = N_R0_IQ2_XXS;
                smem = 256*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XXS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ2_XS:
            {
                nsg = N_SG_IQ2_XS;
                nr0 = N_R0_IQ2_XS;
                smem = 512*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ3_XXS:
            {
                nsg = N_SG_IQ3_XXS;
                nr0 = N_R0_IQ3_XXS;
                smem = 256*4+128;

                // split the rows across threads when there are fewer than 32 chunks per row
                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_XXS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ3_S:
            {
                nsg = N_SG_IQ3_S;
                nr0 = N_R0_IQ3_S;
                smem = 512*4;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ2_S:
            {
                nsg = N_SG_IQ2_S;
                nr0 = N_R0_IQ2_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ1_S:
            {
                nsg = N_SG_IQ1_S;
                nr0 = N_R0_IQ1_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ1_M:
            {
                nsg = N_SG_IQ1_M;
                nr0 = N_R0_IQ1_M;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_M_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ4_NL:
            {
                nsg = N_SG_IQ4_NL;
                nr0 = N_R0_IQ4_NL;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_IQ4_XS:
            {
                nsg = N_SG_IQ4_XS;
                nr0 = N_R0_IQ4_XS;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_TQ2_0:
            {
                nsg = N_SG_TQ2_0;
                nr0 = N_R0_TQ2_0;
            } break;
        default:
            {
                GGML_LOG_ERROR("Asserting on type %d\n", (int) tsrc0);
                GGML_ABORT("not implemented");
            }
    };

    GGML_ASSERT(ne12 <= INT16_MAX && ne13 <= INT16_MAX);
    const int16_t r2 = (int16_t) (ne12 / ne02);
    const int16_t r3 = (int16_t) (ne13 / ne03);

    snprintf(base, 256, "kernel_mul_mv_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_split=%d_add=%d_norm=%d_nc=%d", base, nsg, ne12, r2, r3, split, add, norm, nc);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, r2,             FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, r3,             FC_MUL_MV + 4);
        ggml_metal_cv_set_bool (cv, split,          FC_MUL_MV + 5);
        ggml_metal_cv_set_bool (cv, add,            FC_MUL_MV + 7);
        ggml_metal_cv_set_bool (cv, norm,           FC_MUL_MV + 8);
        ggml_metal_cv_set_int16(cv, nc,             FC_MUL_MV + 9);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = smem;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_cvt_f16(ggml_metal_library_t lib) {
    const char * name = "kernel_mul_mm_cvt_f16";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_map(ggml_metal_library_t lib, const char * pass, int ntile) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_mul_mm_id_map_%s", pass);
    snprintf(name, 256, "%s_ntile=%d", base, ntile);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, ntile, FC_MUL_MM + 6);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_map0(ggml_metal_library_t lib, int ne02, int ne20, int ntile) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_mul_mm_id_map0_ne20_%d", ne20);
    snprintf(name, 256, "%s_ne02=%d_ntile=%d", base, ne02, ntile);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int32(cv, ne02, FC_MUL_MM + 7);
        ggml_metal_cv_set_int16(cv, ntile, FC_MUL_MM + 6);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    // per expert: entry count + base offset, followed by the staging of the ids of ntg tokens
    res.smem = 2*(size_t) ne02*sizeof(uint32_t) + (size_t) ne02*ne20*sizeof(uint16_t);
    res.smem = GGML_PAD(res.smem, 16);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_zero(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_mul_mm_id_zero");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_mul_mm_id_zero", "kernel_mul_mm_id_zero", nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;

    const bool bc_inp = op->src[0]->ne[0] % 32 != 0;

    const bool r32 = ggml_metal_tensor_is_r32(op->src[0]);
    // its r32 branch decodes Q8_0 tiles only (see ggml_metal_op_mul_mat_id_use_mm)
    GGML_ASSERT(!r32 || op->src[0]->type == GGML_TYPE_Q8_0);

    snprintf(base, 256, "kernel_mul_mm_id_%s_%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1));
    snprintf(name, 256, "%s_bci=%d_r32=%d", base, bc_inp, r32);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, bc_inp, FC_MUL_MM + 0);
        ggml_metal_cv_set_bool(cv, r32,    FC_MUL_MM + 9);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 8192;

    return res;
}

// simdgroups of the k-quant tile mat-vecs (kernel_mul_mv_kq_r32_f32_impl, kernel_mul_mv_k6_r32_f32_impl), which split K:
// M5 Ultra, Qwen4-35B-A3B UD-Q4_K_M: 1 token down [512 -> 2048] 7.8 -> 7.5 us, gate [2048 -> 512] 8.8 -> 7.8.
// GGML_METAL_KQ_R32_NSG overrides it with a divisor of 32 (a simdgroup writes 32/nsg rows of the tile)
static int ggml_metal_kq_r32_nsg(int64_t ne00) {
    static const int nsg_env = [] {
        const char * e = getenv("GGML_METAL_KQ_R32_NSG");
        if (e == nullptr) {
            return 0;
        }
        const int v = atoi(e);
        if (v < 1 || v > GGML_METAL_R32_ROWS || GGML_METAL_R32_ROWS % v != 0) {
            GGML_LOG_WARN("%s: GGML_METAL_KQ_R32_NSG=%s is not a divisor of %d, using the default\n", __func__, e, GGML_METAL_R32_ROWS);
            return 0;
        }
        return v;
    }();
    return nsg_env > 0 ? nsg_env : ne00 >= 2048 ? 2*N_SG_KQ_R32 : N_SG_KQ_R32/2;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_id(ggml_metal_library_t lib, const ggml_tensor * op, int has_scale) {
    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    char base[256];
    char name[256];

    int nsg = 0; // number of simdgroups
    int nr0 = 0; // number of src0 rows per simdgroup
    int nr1 = 1; // number of src1 rows per threadgroup

    size_t smem = 0; // shared memory

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;

    const char * suffix = "";

    bool split = false;

        // use custom matrix x vector kernel
    switch (tsrc0) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                nsg = std::min(4, (ne00 + 127) / 128);
                nr0 = 2;
                nr1 = 1;
                smem = 32*sizeof(float)*nr0;
                suffix = ne00 % 4 == 0 ? "_4" : "";
            } break;
        case GGML_TYPE_Q1_0:
            {
                nsg = N_SG_Q1_0;
                nr0 = N_R0_Q1_0;
            } break;
        case GGML_TYPE_Q2_0:
            {
                nsg = N_SG_Q2_0;
                nr0 = N_R0_Q2_0;
            } break;
        case GGML_TYPE_PQ2_0:
            {
                nsg = N_SG_PQ2_0;
                nr0 = N_R0_PQ2_0;
            } break;
        case GGML_TYPE_PTQ1_0:
            {
                nsg = N_SG_PTQ1_0;
                nr0 = N_R0_PTQ1_0_ID;
            } break;
        case GGML_TYPE_Q4_0:
            {
                nsg = N_SG_Q4_0;
                nr0 = N_R0_Q4_0;
            } break;
        case GGML_TYPE_Q4_1:
            {
                nsg = N_SG_Q4_1;
                nr0 = N_R0_Q4_1;
            } break;
        case GGML_TYPE_Q5_0:
            {
                nsg = N_SG_Q5_0;
                nr0 = N_R0_Q5_0;
            } break;
        case GGML_TYPE_Q5_1:
            {
                nsg = N_SG_Q5_1;
                nr0 = N_R0_Q5_1;
            } break;
        case GGML_TYPE_Q8_0:
            if (ggml_metal_tensor_is_r32(op->src[0])) {
                // a threadgroup per tile of 32 rows (kernel_mul_mv_q8_0_r32_f32_impl), its simdgroups split K and each
                // writes (and its caller scales) 32/nsg rows
                suffix = "";
                nsg = N_SG_Q8_0_R32;
                nr0 = GGML_METAL_R32_ROWS/nsg;
                smem = nsg*GGML_METAL_R32_ROWS*sizeof(float);
            } else if (ggml_metal_mul_mv_id_q8_0_rows(op)) {
                // nr0 rows for each of the nsg simdgroups, as the K-split kernels of the other block types
                suffix = "_rows";
                nsg = N_SG_Q8_0_ROWS;
                nr0 = N_R0_Q8_0_ROWS;
            } else {
                nsg = N_SG_Q8_0;
                nr0 = N_R0_Q8_0;
                smem = 32*sizeof(float)*N_R0_Q8_0;
            } break;
        case GGML_TYPE_MXFP4:
            {
                nsg = N_SG_MXFP4;
                nr0 = N_R0_MXFP4;
            } break;
        case GGML_TYPE_NVFP4:
            {
                nsg = N_SG_NVFP4;
                nr0 = N_R0_NVFP4;
            } break;
        case GGML_TYPE_Q2_K:
            {
                nsg = N_SG_Q2_K;
                nr0 = N_R0_Q2_K;
            } break;
        case GGML_TYPE_Q3_K:
            {
                nsg = N_SG_Q3_K;
                nr0 = N_R0_Q3_K;
            } break;
        case GGML_TYPE_Q4_K:
            if (ggml_metal_tensor_is_r32(op->src[0])) {
                // a threadgroup per tile of 32 rows (kernel_mul_mv_kq_r32_f32_impl), as q8_0's
                nsg = ggml_metal_kq_r32_nsg(ne00);
                nr0 = GGML_METAL_R32_ROWS/nsg;
                smem = nsg*GGML_METAL_R32_ROWS*sizeof(float);
            } else {
                nsg = N_SG_Q4_K;
                nr0 = N_R0_Q4_K_ID;
            } break;
        case GGML_TYPE_Q5_K:
            if (ggml_metal_tensor_is_r32(op->src[0])) {
                nsg = ggml_metal_kq_r32_nsg(ne00);
                nr0 = GGML_METAL_R32_ROWS/nsg;
                smem = nsg*GGML_METAL_R32_ROWS*sizeof(float);
            } else {
                nsg = N_SG_Q5_K;
                nr0 = N_R0_Q5_K_ID;
                if (const int rg = ggml_metal_mul_mv_id_kq_rg(op); rg > 1) {
                    // rg row groups of nr0 rows a simdgroup
                    suffix = rg == 2 ? "_rg2" : "_rg4";
                    nr0 *= rg;
                }
            } break;
        case GGML_TYPE_Q6_K:
            if (ggml_metal_tensor_is_r32(op->src[0])) {
                // a threadgroup per tile of 32 rows (kernel_mul_mv_k6_r32_f32_impl), then iq4_xs's 16 values
                nsg = ggml_metal_kq_r32_nsg(ne00);
                nr0 = GGML_METAL_R32_ROWS/nsg;
                smem = nsg*GGML_METAL_R32_ROWS*sizeof(float) + 16*sizeof(float);
            } else
            {
                nsg = N_SG_Q6_K;
                nr0 = N_R0_Q6_K_ID;
            } break;
        case GGML_TYPE_IQ2_XXS:
            {
                nsg = N_SG_IQ2_XXS;
                nr0 = N_R0_IQ2_XXS;
                smem = 256*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XXS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ2_XS:
            {
                nsg = N_SG_IQ2_XS;
                nr0 = N_R0_IQ2_XS;
                smem = 512*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ3_XXS:
            {
                nsg = N_SG_IQ3_XXS;
                nr0 = N_R0_IQ3_XXS;
                smem = 256*4+128;

                // split the rows across threads when there are fewer than 32 chunks per row
                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_XXS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ3_S:
            {
                nsg = N_SG_IQ3_S;
                nr0 = N_R0_IQ3_S;
                smem = 512*4;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ2_S:
            {
                nsg = N_SG_IQ2_S;
                nr0 = N_R0_IQ2_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ1_S:
            {
                nsg = N_SG_IQ1_S;
                nr0 = N_R0_IQ1_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ1_M:
            {
                nsg = N_SG_IQ1_M;
                nr0 = N_R0_IQ1_M;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_M_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ4_NL:
            {
                nsg = N_SG_IQ4_NL;
                nr0 = N_R0_IQ4_NL;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_IQ4_XS:
            if (ggml_metal_tensor_is_r32(op->src[0])) {
                // a threadgroup per tile of 32 rows (kernel_mul_mv_k6_r32_f32_impl), then iq4_xs's 16 values
                nsg = ggml_metal_kq_r32_nsg(ne00);
                nr0 = GGML_METAL_R32_ROWS/nsg;
                smem = nsg*GGML_METAL_R32_ROWS*sizeof(float) + 16*sizeof(float);
            } else
            {
                nsg = N_SG_IQ4_XS;
                nr0 = N_R0_IQ4_XS_ID;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_TQ2_0:
            {
                nsg = N_SG_TQ2_0;
                nr0 = N_R0_TQ2_0;
            } break;
        default:
            {
                GGML_LOG_ERROR("Asserting on type %d\n", (int)op->src[2]->type);
                GGML_ABORT("not implemented");
            }
    };

    snprintf(base, 256, "kernel_mul_mv_id_%s%s_%s%s", ggml_type_name(tsrc0), ggml_metal_tensor_is_r32(op->src[0]) ? "_r32" : "",
            ggml_type_name(tsrc1), suffix);
    if (has_scale) {
        snprintf(name, 256, "%s_nsg=%d_split=%d_scale=1", base, nsg, split);
    } else {
        snprintf(name, 256, "%s_nsg=%d_split=%d", base, nsg, split);
    }

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg, FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 4);
        ggml_metal_cv_set_bool (cv, split, FC_MUL_MV + 5);
        ggml_metal_cv_set_int16(cv, has_scale ? 1 : 0, FC_MUL_MV + 6);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = smem;

    return res;
}

static bool ggml_metal_mul_mv_glu_type_supported(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:   // tiles only
        case GGML_TYPE_IQ4_XS: // tiles only
            return true;
        default:
            return false;
    }
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_glu(ggml_metal_library_t lib, const ggml_tensor * op, bool norm) {
    GGML_TENSOR_LOCALS(int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(int32_t, ne1, op->src[1], ne);

    char base[256];
    char name[256];

    int nsg = 0;
    int nr0 = 0;
    int nr1 = 1;
    size_t smem = 0;

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;

    GGML_ASSERT(ggml_metal_mul_mv_glu_type_supported(tsrc0));

    const char * suffix = "";

    switch (tsrc0) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                nsg = std::min(4, (ne00 + 127) / 128);
                nr0 = 2;
                nr1 = 1;
                smem = 32*sizeof(float)*nr0*2;
                suffix = ne00 % 4 == 0 ? "_4" : "";
            } break;
        case GGML_TYPE_Q8_0:
            {
                nsg = N_SG_Q8_0;
                nr0 = N_R0_Q8_0;
                smem = 32*sizeof(float)*N_R0_Q8_0*2;
            } break;
        case GGML_TYPE_PQ2_0:
            {
                nsg = N_SG_PQ2_0;
                nr0 = N_R0_PQ2_0_GLU;
            } break;
        case GGML_TYPE_Q4_0:
            {
                nsg = N_SG_Q4_0;
                nr0 = N_R0_Q4_0_GLU;
            } break;
        case GGML_TYPE_Q4_K:
            {
                nsg = N_SG_Q4_K;
                nr0 = N_R0_Q4_K;
            } break;
        case GGML_TYPE_Q5_K:
            {
                nsg = N_SG_Q5_K;
                nr0 = N_R0_Q5_K;
            } break;
        default:
            GGML_ABORT("not implemented");
    }

    GGML_ASSERT(ne12 <= INT16_MAX && ne13 <= INT16_MAX);
    const int16_t r2 = (int16_t) (ne12 / ne02);
    const int16_t r3 = (int16_t) (ne13 / ne03);

    // the norm variant (a fused RMS_NORM + MUL) exists for Q4_0 only
    GGML_ASSERT(!norm || tsrc0 == GGML_TYPE_Q4_0);

    if (norm) {
        nr0 = N_R0_Q4_0_GLU_NORM;
    }

    snprintf(base, 256, "kernel_mul_mv_glu_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_norm=%d", base, nsg, ne12, r2, r3, norm);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, r2,             FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, r3,             FC_MUL_MV + 4);
        ggml_metal_cv_set_bool (cv, norm,           FC_MUL_MV + 8);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = smem;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_id_glu(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_TENSOR_LOCALS(int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(int32_t, ne1, op->src[1], ne);

    char base[256];
    char name[256];

    int nsg = 0;
    int nr0 = 0;
    int nr1 = 1;
    size_t smem = 0;

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;

    GGML_ASSERT(ggml_metal_mul_mv_glu_type_supported(tsrc0));

    const char * suffix = "";

    switch (tsrc0) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                nsg = std::min(4, (ne00 + 127) / 128);
                nr0 = 2;
                nr1 = 1;
                smem = 32*sizeof(float)*nr0*2;
                suffix = ne00 % 4 == 0 ? "_4" : "";
            } break;
        case GGML_TYPE_Q8_0:
            if (ggml_metal_tensor_is_r32(op->src[0])) {
                // a threadgroup per tile of 32 rows of the up and the gate weights, its simdgroups split K
                nsg = N_SG_Q8_0_R32_GLU;
                nr0 = GGML_METAL_R32_ROWS;
                smem = 2*nsg*GGML_METAL_R32_ROWS*sizeof(float);
            } else {
                nsg = N_SG_Q8_0;
                nr0 = N_R0_Q8_0;
                smem = 32*sizeof(float)*N_R0_Q8_0*2;
            } break;
        case GGML_TYPE_PQ2_0:
            {
                nsg = N_SG_PQ2_0;
                nr0 = N_R0_PQ2_0_GLU;
            } break;
        case GGML_TYPE_Q4_0:
            {
                nsg = N_SG_Q4_0;
                nr0 = N_R0_Q4_0_GLU;
            } break;
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
            GGML_ASSERT(ggml_metal_tensor_is_r32(op->src[0]));
            nsg = N_SG_KQ_R32_GLU;
            nr0 = GGML_METAL_R32_ROWS;
            smem = 2*nsg*GGML_METAL_R32_ROWS*sizeof(float) + 16*sizeof(float); // + iq4_xs's values
            break;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            if (ggml_metal_tensor_is_r32(op->src[0])) {
                // a threadgroup per tile of 32 rows of the up and the gate weights, its simdgroups split the units of K
                nsg = N_SG_KQ_R32_GLU;
                nr0 = GGML_METAL_R32_ROWS;
                smem = 2*nsg*GGML_METAL_R32_ROWS*sizeof(float);
            } else if (tsrc0 == GGML_TYPE_Q4_K) {
                nsg = N_SG_Q4_K;
                nr0 = N_R0_Q4_K_ID;
            } else {
                nsg = N_SG_Q5_K;
                nr0 = N_R0_Q5_K_ID;
            } break;
        default:
            GGML_ABORT("not implemented");
    }

    snprintf(base, 256, "kernel_mul_mv_id_glu_%s%s_%s%s", ggml_type_name(tsrc0), ggml_metal_tensor_is_r32(op->src[0]) ? "_r32" : "",
            ggml_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_nsg=%d", base, nsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg, FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = smem;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argmax(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_1(op->src[0]));
    GGML_ASSERT(op->src[0]->nb[0] == ggml_type_size(op->src[0]->type));

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_argmax_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 32*(sizeof(float) + sizeof(int32_t));

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argmax_part(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_argmax_part_f32");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_argmax_part_f32", "kernel_argmax_part_f32", nullptr);
    }

    res.smem = 32*(sizeof(float) + sizeof(int32_t));

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argmax_final(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_argmax_final_f32");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_argmax_final_f32", "kernel_argmax_final_f32", nullptr);
    }

    res.smem = 32*(sizeof(float) + sizeof(int32_t));

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_spec_tree(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_spec_tree");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_spec_tree", "kernel_spec_tree", nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ngram_hash(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_ngram_hash");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_ngram_hash", "kernel_ngram_hash", nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_tree_walk(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_tree_walk");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_tree_walk", "kernel_tree_walk", nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_tree_mask(ggml_metal_library_t lib, const ggml_tensor * op) {
    char name[64];
    snprintf(name, sizeof(name), "kernel_tree_mask_%s", ggml_type_name(op->type));
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_spec_accept(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_spec_accept");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_spec_accept", "kernel_spec_accept", nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argsort(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARGSORT);

    char base[256];
    char name[256];

    ggml_sort_order order = (ggml_sort_order) op->op_params[0];

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argsort_merge(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARGSORT);

    char base[256];
    char name[256];

    ggml_sort_order order = (ggml_sort_order) op->op_params[0];

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_merge_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_fwht(ggml_metal_library_t lib, int n, ggml_type tsrc, int nth) {
    char base[256];
    char name[256];

    if (nth == GGML_METAL_FWHT_TG_NT_FALLBACK) {
        snprintf(base, 256, "kernel_fwht_%s_%d_nt%d", ggml_type_name(tsrc), n, nth);
    } else {
        snprintf(base, 256, "kernel_fwht_%s_%d", ggml_type_name(tsrc), n);
    }
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

// threadgroup FWHT kernels named <prefix>_<n>, with an _nt<nth> suffix for the fallback width
static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_fwht_tg_kernel(ggml_metal_library_t lib, const char * prefix, int n, int nth) {
    char base[256];
    char name[256];

    if (nth == GGML_METAL_FWHT_TG_NT_FALLBACK) {
        snprintf(base, 256, "%s_%d_nt%d", prefix, n, nth);
    } else {
        snprintf(base, 256, "%s_%d", prefix, n);
    }
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_rms_norm_fwht(ggml_metal_library_t lib, int n, int nth) {
    return ggml_metal_library_get_pipeline_fwht_tg_kernel(lib, "kernel_rms_norm_mul_fwht_f32", n, nth);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_fwht_gather(ggml_metal_library_t lib, int n, int nth) {
    return ggml_metal_library_get_pipeline_fwht_tg_kernel(lib, "kernel_fwht_gather_f32", n, nth);
}

// note: reuse the argsort kernel for the bitonic top_k fallback
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    // note: the top_k kernel is always descending order
    ggml_sort_order order = GGML_SORT_ORDER_DESC;

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_radix(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

// the chunk pass or the merge pass of the chunked top-k
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_chunked(ggml_metal_library_t lib, const ggml_tensor * op, bool merge) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_%s_%s_%s", merge ? "merge_chunks" : "chunk", ggml_type_name(op->src[0]->type), ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_merge(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    ggml_sort_order order = GGML_SORT_ORDER_DESC;

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_merge_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_topk_moe(
        ggml_metal_library_t lib, int32_t n_expert, int32_t top_k, bool with_norm, int32_t gating, bool pbias, bool cat) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_topk_moe_f32");
    snprintf(name, 256, "%s_n_expert=%d_top_k=%d_with_norm=%d_gating=%d_pbias=%d_cat=%d",
            base, n_expert, top_k, with_norm ? 1 : 0, gating, pbias ? 1 : 0, cat ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool (cv, with_norm, FC_TOPK_MOE + 0);
        ggml_metal_cv_set_int32(cv, n_expert,  FC_TOPK_MOE + 1);
        ggml_metal_cv_set_int32(cv, top_k,     FC_TOPK_MOE + 2);
        ggml_metal_cv_set_int32(cv, gating,    FC_TOPK_MOE + 3);
        ggml_metal_cv_set_bool (cv, pbias,     FC_TOPK_MOE + 4);
        ggml_metal_cv_set_bool (cv, cat,       FC_TOPK_MOE + 5);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_moe_reduce(ggml_metal_library_t lib, int32_t n_expert_used, bool shexp) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_moe_reduce_f32");
    snprintf(name, 256, "%s_n_expert_used=%d_shexp=%d", base, n_expert_used, shexp ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int32(cv, n_expert_used, FC_MOE_REDUCE + 0);
        ggml_metal_cv_set_bool (cv, shexp,         FC_MOE_REDUCE + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_pad(
        ggml_metal_library_t lib,
        const struct ggml_tensor * op,
        bool    has_mask,
        int32_t ncpsg) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_%s",
            "flash_attn_ext_pad");

    snprintf(name, 256, "%s_mask=%d_ncpsg=%d",
            base,
            has_mask,
            ncpsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_PAD + 0);
        //ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_PAD + 1);
        //ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_PAD + 2);
        //ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_PAD + 3);

        //ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_PAD + 20);
        //ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_PAD + 21);
        //ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_PAD + 22);
        //ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_PAD + 23);
        //ggml_metal_cv_set_int32(cv, nqptg, FC_FLASH_ATTN_EXT_PAD + 24);
        ggml_metal_cv_set_int32(cv, ncpsg, FC_FLASH_ATTN_EXT_PAD + 25);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_kv_f16(
        ggml_metal_library_t lib,
        const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];

    snprintf(base, 256, "kernel_flash_attn_ext_kv_%s_f16", ggml_type_name(op->src[1]->type));

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, base);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, base, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_blk(
        ggml_metal_library_t lib,
        const struct ggml_tensor * op,
        int32_t nqptg,
        int32_t ncpsg,
        bool    has_rows) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_%s",
            "flash_attn_ext_blk");

    snprintf(name, 256, "%s_nqptg=%d_ncpsg=%d_rows=%d",
            base,
            nqptg,
            ncpsg,
            has_rows);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        //ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_BLK + 0);
        //ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_BLK + 1);
        //ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_BLK + 2);
        //ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_BLK + 3);

        //ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_BLK + 20);
        //ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_BLK + 21);
        //ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_BLK + 22);
        //ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_BLK + 23);
        ggml_metal_cv_set_bool (cv, has_rows, FC_FLASH_ATTN_EXT_BLK + 5);
        ggml_metal_cv_set_int32(cv, nqptg, FC_FLASH_ATTN_EXT_BLK + 24);
        ggml_metal_cv_set_int32(cv, ncpsg, FC_FLASH_ATTN_EXT_BLK + 25);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_tensor(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool has_mask,
        bool has_sinks,
        bool has_bias,
        bool has_scap,
        bool has_indexed_bias) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const char * type = op->src[1]->type == GGML_TYPE_BF16 ? "bf16" : "f16";

    snprintf(base, 256, "kernel_flash_attn_ext_tensor_%s_dk%d_dv%d", type, dk, dv);
    snprintf(name, 256, "%s_mask=%d_sinks=%d_bias=%d_scap=%d_ib=%d", base, has_mask, has_sinks, has_bias, has_scap, has_indexed_bias);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_TENSOR + 0);
        ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_TENSOR + 1);
        ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_TENSOR + 2);
        ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_TENSOR + 3);
        ggml_metal_cv_set_bool(cv, has_indexed_bias, FC_FLASH_ATTN_EXT_TENSOR + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        bool    has_rows,
        bool    has_indexed_bias,
        int32_t nsg,
        int32_t nwg,
        bool    use_kv_f16,
        int32_t ns10,
        int32_t ns20) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const char * type = use_kv_f16 ? "f16" : ggml_type_name(op->src[1]->type);

    // do bounds checks for the mask?
    const bool bc_mask = op->src[3] && (op->src[3]->ne[1] % 8 != 0);

    snprintf(base, 256, "kernel_%s_%s_dk%d_dv%d",
            "flash_attn_ext",
            type,
            dk,
            dv);

    snprintf(name, 256, "%s_mask=%d_sinks=%d_bias=%d_scap=%d_kvpad=%d_rows=%d_ib=%d_bcm=%d_ns10=%d_ns20=%d_nsg=%d_nwg=%d",
            base,
            has_mask,
            has_sinks,
            has_bias,
            has_scap,
            has_kvpad,
            has_rows,
            has_indexed_bias,
            bc_mask,
            ns10,
            ns20,
            nsg,
            nwg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT + 0);
        ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT + 1);
        ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT + 2);
        ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT + 3);
        ggml_metal_cv_set_bool(cv, has_kvpad, FC_FLASH_ATTN_EXT + 4);
        ggml_metal_cv_set_bool(cv, has_rows,  FC_FLASH_ATTN_EXT + 5);
        ggml_metal_cv_set_bool(cv, has_indexed_bias, FC_FLASH_ATTN_EXT + 6);

        ggml_metal_cv_set_bool(cv, bc_mask, FC_FLASH_ATTN_EXT + 10);

        ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT + 20);
        ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT + 21);
        ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT + 22);
        ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT + 23);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_rows(
        ggml_metal_library_t lib,
        const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const char * base = "kernel_flash_attn_ext_rows";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, base);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, base, nullptr);
    }

    GGML_UNUSED(op);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_vec_idx(
        ggml_metal_library_t lib,
        const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);
    assert(op->src[3]);

    char name[256];

    snprintf(name, 256, "kernel_flash_attn_ext_vec_idx");

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    GGML_UNUSED(op);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_vec(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        bool    has_sparse,
        bool    has_rows,
        bool    has_indexed_bias,
        int32_t nqpsg,
        int32_t ne,
        int32_t nsg,
        int32_t nwg,
        int32_t nhptg,
        bool    use_kv_f16,
        int32_t ns10,
        int32_t ns20) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const char * type = use_kv_f16 ? "f16" : ggml_type_name(op->src[1]->type);

    char qne_suffix[16] = {0};
    if (!(nqpsg == 1 && ne == ggml_metal_tuning::fa_vec_baseline_ne(dk, dv))) {
        snprintf(qne_suffix, sizeof(qne_suffix), "_q%d_ne%d", nqpsg, ne);
    }

    snprintf(base, 256, "kernel_%s_%s_dk%d_dv%d%s",
            "flash_attn_ext_vec",
            type,
            dk,
            dv,
            qne_suffix);

    snprintf(name, 256, "%s_mask=%d_sink=%d_bias=%d_scap=%d_kvpad=%d_sparse=%d_rows=%d_ib=%d_ns10=%d_ns20=%d_nsg=%d_nwg=%d_nhptg=%d",
            base,
            has_mask,
            has_sinks,
            has_bias,
            has_scap,
            has_kvpad,
            has_sparse,
            has_rows,
            has_indexed_bias,
            ns10,
            ns20,
            nsg, nwg, nhptg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_VEC + 0);
        ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_VEC + 1);
        ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_VEC + 2);
        ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_VEC + 3);
        ggml_metal_cv_set_bool(cv, has_kvpad,  FC_FLASH_ATTN_EXT_VEC + 4);
        ggml_metal_cv_set_bool(cv, has_sparse, FC_FLASH_ATTN_EXT_VEC + 5);
        ggml_metal_cv_set_bool(cv, has_rows,   FC_FLASH_ATTN_EXT_VEC + 6);
        ggml_metal_cv_set_bool(cv, has_indexed_bias, FC_FLASH_ATTN_EXT_VEC + 7);

        ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_VEC + 20);
        ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_VEC + 21);
        ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_VEC + 22);
        ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_VEC + 23);
        ggml_metal_cv_set_int32(cv, nhptg, FC_FLASH_ATTN_EXT_VEC + 24);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_rows_tensor(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        int32_t nrt,
        int32_t gqa,
        int32_t nwg) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    snprintf(base, 256, "kernel_flash_attn_ext_rows_tensor_f16_dk%d_dv%d_r%d_g%d", dk, dv, nrt, gqa);
    snprintf(name, 256, "%s_nwg=%d", base, nwg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int32(cv, nwg, FC_FLASH_ATTN_EXT_ROWS_TENSOR + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_rows_sg(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        int32_t nrt) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    snprintf(name, 256, "kernel_flash_attn_ext_rows_sg_f16_dk%d_dv%d_r%d", dk, dv, nrt);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_rows_reduce(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        int32_t dv,
        int32_t nwg,
        bool gate) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_flash_attn_ext_rows_reduce");
    snprintf(name, 256, "%s_dv=%d_nwg=%d_gate=%d", base, dv, nwg, gate ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int32(cv, dv,   FC_FLASH_ATTN_EXT_ROWS_TENSOR + 1);
        ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_ROWS_TENSOR + 2);
        ggml_metal_cv_set_bool (cv, gate, FC_FLASH_ATTN_EXT_ROWS_TENSOR + 3);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;

    GGML_UNUSED(op);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        int32_t dv,
        int32_t nwg,
        bool gate) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_flash_attn_ext_vec_reduce");
    snprintf(name, 256, "%s_dv=%d_nwg=%d_gate=%d", base, dv, nwg, gate ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int32(cv, dv,   FC_FLASH_ATTN_EXT_VEC_REDUCE + 0);
        ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_VEC_REDUCE + 1);
        ggml_metal_cv_set_bool (cv, gate, FC_FLASH_ATTN_EXT_VEC_REDUCE + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;

    GGML_UNUSED(op);
}

struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_back(
        ggml_metal_library_t lib,
        int32_t target,
        int32_t d_max,
        const struct ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT_BACK);

    char base[256];
    char name[256];

    constexpr const char * const target_names[] = {
        "stats",
        "dq",
        "dkv",
    };

    assert(target >= 0 && target < 3);
    assert((d_max >= 64 && d_max <= 256) && ((d_max % 64) == 0));
    assert(op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16);
    
    const char * const kv_typename = ggml_type_name(op->src[1]->type);

    snprintf(base, 256, "kernel_flash_attn_ext_back_%s_%s_d%d", target_names[target], kv_typename, d_max);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.nsg = 8;

    return res;
}

struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_back_mma(
        ggml_metal_library_t lib,
        int32_t target,
        int32_t d,
        bool split,
        bool seq,
        const struct ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT_BACK);

    char base[256];
    char name[256];

    constexpr const char * const target_names[] = {
        "stats",
        "dq",
        "dkv",
    };

    assert(target >= 0 && target < 3);
    assert(d == 32 || d == 64 || d == 80 || d == 96 || d == 112 || d == 128);
    assert(op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16);
    assert(!split || target == GGML_FLASH_ATTN_EXT_BACK_DKV);
    assert(!seq   || target == GGML_FLASH_ATTN_EXT_BACK_DKV);

    const char * const kv_typename = ggml_type_name(op->src[1]->type);

    // dkv is specialized on the q tile split and on seq (dO, Q and dO again through one tile)
    const bool dkv = target == GGML_FLASH_ATTN_EXT_BACK_DKV;

    snprintf(base, 256, "kernel_flash_attn_ext_back_mma_%s_%s_d%d", target_names[target], kv_typename, d);
    if (dkv) {
        snprintf(name, 256, "%s_split=%d_seq=%d", base, split, seq);
    } else {
        snprintf(name, 256, "%s", base);
    }

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        if (dkv) {
            ggml_metal_cv_t cv = ggml_metal_cv_init();

            ggml_metal_cv_set_bool(cv, split, FC_FLASH_ATTN_EXT_BACK_MMA + 0);
            ggml_metal_cv_set_bool(cv, seq,   FC_FLASH_ATTN_EXT_BACK_MMA + 1);

            res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

            ggml_metal_cv_free(cv);
        } else {
            res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
        }
    }

    // threadgroup memory as fab_mma_stats, fab_mma_dq and fab_mma_dkv carve smem_raw: the F32 tiles, masks, S and dP
    // (and L and D for dkv), then one int flag per simdgroup
    const auto fab_mma_smem = [seq](const int D, const int target) -> size_t {
        constexpr size_t BR = OP_FLASH_ATTN_EXT_BACK_MMA_BR;
        constexpr size_t BC = OP_FLASH_ATTN_EXT_BACK_MMA_BC;
        const size_t stride = D + 4;
        size_t n_f32 = 0;
        switch (target) {
            case GGML_FLASH_ATTN_EXT_BACK_STATS:
                n_f32 = BC*stride + BR*(BC + 4) + BR*BC;
                break;
            case GGML_FLASH_ATTN_EXT_BACK_DQ:
                n_f32 = BC*stride + BR*(BC + 4) + 2*BR*BC;
                break;
            default:
                n_f32 = (seq ? BC : std::max(BR, 2*BC))*stride + BC*(BR + 4) + 2*BR*BC + 2*BC;
                break;
        }
        return n_f32*sizeof(float) + OP_FLASH_ATTN_EXT_BACK_MMA_NSG*sizeof(int32_t);
    };

    res.nsg  = OP_FLASH_ATTN_EXT_BACK_MMA_NSG;
    res.smem = GGML_PAD(fab_mma_smem(d, target), 16);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_back_mma_sum_splits(
        ggml_metal_library_t lib,
        const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT_BACK);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_flash_attn_ext_back_mma_sum_splits");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;

    GGML_UNUSED(op);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_bin(ggml_metal_library_t lib, const ggml_tensor * op, int32_t n_fuse) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case GGML_OP_ADD: op_num = 0; break;
        case GGML_OP_SUB: op_num = 1; break;
        case GGML_OP_MUL: op_num = 2; break;
        case GGML_OP_DIV: op_num = 3; break;
        default: GGML_ABORT("fatal error");
    };

    const char * t0_str = ggml_type_name(op->src[0]->type);
    const char * t1_str = ggml_type_name(op->src[1]->type);
    const char * t_str  = ggml_type_name(op->type);

    const size_t f16x4_size = 4*sizeof(ggml_fp16_t);
    const bool is_f16_strided_4 =
        n_fuse == 1 &&
        op->op == GGML_OP_ADD &&
        op->src[0]->type == GGML_TYPE_F16 &&
        op->src[1]->type == GGML_TYPE_F16 &&
        op->type == GGML_TYPE_F16 &&
        ggml_are_same_shape(op->src[0], op->src[1]) &&
        op->ne[0] % 4 == 0 &&
        op->src[0]->nb[0] != sizeof(ggml_fp16_t) &&
        op->src[0]->nb[0] % sizeof(ggml_fp16_t) == 0 &&
        op->src[1]->nb[0] == sizeof(ggml_fp16_t) &&
        op->nb[0] == sizeof(ggml_fp16_t) &&
        (uintptr_t) op->src[1]->data % f16x4_size == 0 &&
        (uintptr_t) op->data % f16x4_size == 0 &&
        op->src[1]->nb[1] % f16x4_size == 0 &&
        op->src[1]->nb[2] % f16x4_size == 0 &&
        op->src[1]->nb[3] % f16x4_size == 0 &&
        op->nb[1] % f16x4_size == 0 &&
        op->nb[2] % f16x4_size == 0 &&
        op->nb[3] % f16x4_size == 0;

    if (is_f16_strided_4) {
        snprintf(base, 256, "kernel_add_f16_strided_4");
        snprintf(name, 256, "%s", base);

        ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
        if (!res.pipeline) {
            res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
        }

        res.c4 = true;
        return res;
    }

    const bool is_c4 =
        op->src[0]->ne[0] % 4 == 0 &&
        op->src[1]->ne[0] % 4 == 0 &&
        op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) &&
        op->src[1]->nb[0] == ggml_type_size(op->src[1]->type) &&
        op->nb[0] == ggml_type_size(op->type);

    const bool is_cb = op->src[0]->ne[0] != op->src[1]->ne[0];
    const bool is_rb = ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && (ggml_nrows(op->src[1]) == 1) && ggml_nelements(op) < 65536;

    snprintf(base, 256, "kernel_bin_fuse_%s_%s_%s%s", t0_str, t1_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d_nf=%d_rb=%d_cb=%d", base, op_num, n_fuse, is_rb, is_cb);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_BIN + 0);
        ggml_metal_cv_set_int16(cv, n_fuse, FC_BIN + 1);
        ggml_metal_cv_set_bool (cv, is_rb,  FC_BIN + 2);
        ggml_metal_cv_set_bool (cv, is_cb,  FC_BIN + 3);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.c4  = is_c4;
    res.cnt = is_rb;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_bin_one(ggml_metal_library_t lib, ggml_op op) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op) {
        case GGML_OP_ADD: op_num = 0; break;
        case GGML_OP_SUB: op_num = 1; break;
        case GGML_OP_MUL: op_num = 2; break;
        case GGML_OP_DIV: op_num = 3; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_bin_fuse_%s_%s_%s", "f32", "f32", "f32");
    snprintf(name, 256, "%s_op=%d_nf=%d", base, op_num, 1);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_BIN + 0);
        ggml_metal_cv_set_int16(cv, 1,      FC_BIN + 1);
        ggml_metal_cv_set_bool (cv, false,  FC_BIN + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_l2_norm(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_L2_NORM);

    char base[256];
    char name[256];

    const bool is_c4 = op->src[0]->ne[0] % 4 == 0;

    const char * t0_str = ggml_type_name(op->src[0]->type);
    const char * t_str  = ggml_type_name(op->type);

    snprintf(base, 256, "kernel_l2_norm_%s_%s%s", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.c4   = is_c4;
    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_l2_clip(ggml_metal_library_t lib, const ggml_tensor * l2, bool has_w, bool has_f) {
    assert(l2->op == GGML_OP_L2_NORM);

    char name[256];

    const bool is_c4 = l2->ne[0] % 4 == 0;

    snprintf(name, 256, "kernel_%sl2_clip%s_f32%s", has_w ? "mul_" : "", has_f ? "_mul" : "", is_c4 ? "_4" : "");

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    res.c4   = is_c4;
    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_group_norm(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_GROUP_NORM);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_group_norm_f32");

    const ggml_tensor * src0 = op->src[0];

    const bool flat = src0->nb[1] == src0->ne[0]*src0->nb[0] &&
                      src0->nb[2] == src0->nb[1]*src0->ne[1] &&
                      op->nb[1]   == op->ne[0] *op->nb[0]    &&
                      op->nb[2]   == op->nb[1] *op->ne[1];

    if (flat) {
        snprintf(name, 256, "%s", base);
    } else {
        snprintf(name, 256, "%s_strided", base);
    }

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, flat, FC_GROUP_NORM + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_norm(ggml_metal_library_t lib, const ggml_tensor * op, int n_fuse, int epilogue) {
    assert(op->op == GGML_OP_NORM || op->op == GGML_OP_RMS_NORM);
    GGML_ASSERT(epilogue == GGML_METAL_NORM_EPI_NONE || op->op == GGML_OP_RMS_NORM);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    const char * suffix = "";
    if (op->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    switch (op->op) {
        case GGML_OP_NORM:
            switch (n_fuse) {
                case 1: snprintf(base, 256, "kernel_norm_f32%s", suffix);         break;
                case 2: snprintf(base, 256, "kernel_norm_mul_f32%s", suffix);     break;
                case 3: snprintf(base, 256, "kernel_norm_mul_add_f32%s", suffix); break;
                default: GGML_ABORT("fatal error");
            } break;
        case GGML_OP_RMS_NORM:
            switch (epilogue) {
                case GGML_METAL_NORM_EPI_NONE:
                    switch (n_fuse) {
                        case 1: snprintf(base, 256, "kernel_rms_norm_f32%s", suffix);         break;
                        case 2: snprintf(base, 256, "kernel_rms_norm_mul_f32%s", suffix);     break;
                        case 3: snprintf(base, 256, "kernel_rms_norm_mul_add_f32%s", suffix); break;
                        default: GGML_ABORT("fatal error");
                    } break;
                case GGML_METAL_NORM_EPI_SILU_GATE:
                    GGML_ASSERT(n_fuse == 4);
                    snprintf(base, 256, "kernel_rms_norm_mul_silu_f32%s", suffix);
                    break;
                case GGML_METAL_NORM_EPI_SIGMOID_GATE:
                    GGML_ASSERT(n_fuse == 4);
                    snprintf(base, 256, "kernel_rms_norm_mul_sigmoid_f32%s", suffix);
                    break;
                default: GGML_ABORT("fatal error");
            } break;
        default: GGML_ABORT("fatal error");
    }

    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, false, FC_NORM + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_norm_scale(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_NORM || op->op == GGML_OP_RMS_NORM);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    const char * suffix = "";
    if (op->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    switch (op->op) {
        case GGML_OP_NORM:     snprintf(base, 256, "kernel_norm_mul_f32%s", suffix);     break;
        case GGML_OP_RMS_NORM: snprintf(base, 256, "kernel_rms_norm_mul_f32%s", suffix); break;
        default: GGML_ABORT("fatal error");
    }

    snprintf(name, 256, "%s_use_scale", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, true, FC_NORM + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_rope(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ROPE || op->op == GGML_OP_ROPE_BACK);

    const bool is_back = op->op == GGML_OP_ROPE_BACK;

    char base[256];
    char name[256];

    const int mode = ((const int32_t *) op->op_params)[2];

    const bool is_neox   = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope  = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_neox) {
        snprintf(base, 256, "kernel_rope_neox_%s", ggml_type_name(op->src[0]->type));
    } else if ((is_mrope || is_imrope) && !is_vision) {
        GGML_ASSERT(op->src[1]->ne[0]*4 >= op->src[0]->ne[2]); // need at least 4 pos per token
        snprintf(base, 256, "kernel_rope_multi_%s", ggml_type_name(op->src[0]->type));
    } else if (is_vision) {
        GGML_ASSERT(op->src[1]->ne[0]*4 >= op->src[0]->ne[2]); // need at least 4 pos per token
        snprintf(base, 256, "kernel_rope_vision_%s", ggml_type_name(op->src[0]->type));
    } else {
        snprintf(base, 256, "kernel_rope_norm_%s", ggml_type_name(op->src[0]->type));
    }

    snprintf(name, 256, "%s_imrope=%d_is_back=%d", base, is_imrope ? 1 : 0, is_back ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, is_imrope, FC_ROPE + 0);
        ggml_metal_cv_set_bool(cv, is_back,   FC_ROPE + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

// fused RMS_NORM + MUL + ROPE (+ SET_ROWS into a tdst cache)
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_mpp(ggml_metal_library_t lib, int nct, bool add) {
    GGML_ASSERT(nct == 1 || nct == 2 || nct == 4);

    char name[128];
    snprintf(name, sizeof(name), "kernel_mul_mm_mpp_q8_0_f32_nct%d%s", nct, add ? "_add" : "");

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_norm_rope(ggml_metal_library_t lib, int mode, int n_dims, ggml_type tdst) {
    GGML_ASSERT(tdst == GGML_TYPE_F32 || tdst == GGML_TYPE_F16);

    char base[256];
    char name[256];

    if (mode == GGML_ROPE_TYPE_IMROPE || mode == GGML_ROPE_TYPE_MROPE) {
        GGML_ASSERT(n_dims == 64 || n_dims == 128 || n_dims == 256);
        snprintf(base, 256, "kernel_rms_norm_rope_%s_q%d_%s", mode == GGML_ROPE_TYPE_IMROPE ? "imrope" : "mrope", n_dims/64,
                ggml_type_name(tdst));
    } else {
        snprintf(base, 256, "kernel_rms_norm_rope_%s_%s", mode == GGML_ROPE_TYPE_NEOX ? "neox" : "norm", ggml_type_name(tdst));
    }
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, false, FC_ROPE + 0);
        ggml_metal_cv_set_bool(cv, false, FC_ROPE + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

// qwen4exp's k-pool upkeep: gather + sum, RMS_NORM + MUL + multi-section ROPE, SET_ROWS (kernel_kpool_rope_multi)
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_kpool_rope(ggml_metal_library_t lib, int mode, int n_dims) {
    GGML_ASSERT((mode == GGML_ROPE_TYPE_IMROPE || mode == GGML_ROPE_TYPE_MROPE) && (n_dims == 64 || n_dims == 128 || n_dims == 256));

    char base[256];
    snprintf(base, 256, "kernel_kpool_rope_%s_q%d", mode == GGML_ROPE_TYPE_IMROPE ? "imrope" : "mrope", n_dims/64);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, base);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, false, FC_ROPE + 0);
        ggml_metal_cv_set_bool(cv, false, FC_ROPE + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, base, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_im2col(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_IM2COL);

    GGML_TENSOR_LOCALS(int64_t, ne0, op->src[0], ne);

    GGML_ASSERT(ggml_is_contiguous(op->src[1]));
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);

    const bool is_2D = ((const int32_t *)(op->op_params))[6] == 1;
    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    char base[256];
    char name[256];

    if (KH*KW <= 1024) {
        snprintf(base, 256, "kernel_im2col_%s", ggml_type_name(op->type));
    } else {
        snprintf(base, 256, "kernel_im2col_ext_%s", ggml_type_name(op->type));
    }
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_im2col_3d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_IM2COL_3D);

    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);

    char name[256];
    snprintf(name, 256, "kernel_im2col_3d_%s", ggml_type_name(op->type));

    return ggml_metal_library_get_or_compile(lib, name);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_transpose_1d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_TRANSPOSE_1D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_transpose_1d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_col2im_1d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_COL2IM_1D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_col2im_1d_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_snake(ggml_metal_library_t lib, enum ggml_type type) {
    GGML_ASSERT(type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_snake_%s", ggml_type_name(type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_dflash2_conv(ggml_metal_library_t lib) {
    const char * name = "kernel_dflash2_conv_f32";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_dflash2_conv_norm(ggml_metal_library_t lib) {
    const char * name = "kernel_dflash2_conv_norm_f32";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_transpose_2d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_TRANSPOSE_2D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_transpose_2d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_2d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_2D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_2d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_2d_mm(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_2D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    const int nr0 = op->src[0]->ne[3] <= 32 ? 32 : 64;
    const int nr1 = 2048/nr0;

    snprintf(base, 256, "kernel_conv_2d_mm_%s_%s_%dx%d", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type), nr0, nr1);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.nr0 = nr0;
    res.nr1 = nr1;
    res.nsg = 4;

    res.smem = nr0*nr1*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_2d_dw(ggml_metal_library_t lib, const ggml_tensor * op, bool tiled) {
    assert(op->op == GGML_OP_CONV_2D_DW);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_2d_dw%s_%s_%s",
             tiled ? "_tiled" : "",
             ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_3d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_3D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_3d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_upscale(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_UPSCALE);

    char base[256];
    char name[256];

    const int32_t mode_flags = ggml_get_op_params_i32(op, 0);
    const ggml_scale_mode mode = (ggml_scale_mode) (mode_flags & 0xFF);

    const bool antialias = (mode_flags & GGML_SCALE_FLAG_ANTIALIAS);

    if (mode == GGML_SCALE_MODE_BILINEAR) {
        snprintf(base, 256, "kernel_upscale_bilinear_%s", ggml_type_name(op->src[0]->type));
    } else if (mode == GGML_SCALE_MODE_BICUBIC) {
        snprintf(base, 256, "kernel_upscale_bicubic_%s", ggml_type_name(op->src[0]->type));
    } else {
        snprintf(base, 256, "kernel_upscale_nearest_%s", ggml_type_name(op->src[0]->type));
    }
    snprintf(name, 256, "%s_aa=%d", base, antialias);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, antialias, FC_UPSCALE + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_roll(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ROLL);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_roll_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pad(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_PAD);

    char base[256];
    char name[256];

    const bool circular = ggml_get_op_params_i32(op, 8) != 0;

    snprintf(base, 256, "kernel_pad_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_circular=%d", base, circular);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, circular, FC_PAD + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pad_reflect_1d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_PAD_REFLECT_1D);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_pad_reflect_1d_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_arange(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARANGE);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_arange_%s", ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_timestep_embedding(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TIMESTEP_EMBEDDING);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_timestep_embedding_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_out_prod(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_OUT_PROD);
    assert(op->type == GGML_TYPE_F32);

    char base[256];
    char name[256];

    const ggml_type src0t = op->src[0]->type;
    const ggml_type src1t = op->src[1]->type;

    if (src0t == GGML_TYPE_Q8_0) {
        snprintf(base, 256, "kernel_out_prod_q8_0_%s", ggml_type_name(src1t));
    } else if (src0t == GGML_TYPE_Q4_0) {
        snprintf(base, 256, "kernel_out_prod_q4_0_%s", ggml_type_name(src1t));
    } else if (src0t == GGML_TYPE_F16 && src1t == GGML_TYPE_F32) {
        snprintf(base, 256, "kernel_out_prod_f16_f32");
    } else if (src0t == GGML_TYPE_F32 && src1t == GGML_TYPE_F32) {
        snprintf(base, 256, "kernel_out_prod_f32");
    } else if (src0t == GGML_TYPE_F32 && src1t == GGML_TYPE_F16) {
        snprintf(base, 256, "kernel_out_prod_f32_f16");
    } else if (src0t == GGML_TYPE_F16 && src1t == GGML_TYPE_F16) {
        snprintf(base, 256, "kernel_out_prod_f16");
    } else {
        GGML_ABORT("fatal error");
    }

    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_soft_max_back(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_SOFT_MAX_BACK);

    char base[256];
    char name[256];

    const char * suffix = (op->src[0]->ne[0] % 4 == 0) ? "_4" : "";

    snprintf(base, 256, "kernel_soft_max_back%s", suffix);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_rms_norm_back(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_RMS_NORM_BACK);
    GGML_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_rms_norm_back");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 2*32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gelu_back(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_GELU_BACK);

    char base[256];
    char name[256];

    const int64_t n = ggml_nelements(op);
    const char * suffix = (n % 4 == 0) ? "_4" : "";

    snprintf(base, 256, "kernel_gelu_back%s", suffix);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_sigmoid_back(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_SIGMOID_BACK);

    char base[256];
    char name[256];

    const int64_t n = ggml_nelements(op);
    const char * suffix = (n % 4 == 0) ? "_4" : "";

    snprintf(base, 256, "kernel_sigmoid_back%s", suffix);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_l2_norm_back(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_L2_NORM_BACK);
    GGML_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_l2_norm_back");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 2*32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mat_id_back_a(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID_BACK_A);
    GGML_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_mul_mat_id_back_a");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mat_id_back_b(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID_BACK_B);

    char base[256];
    char name[256];

    const char * suffix = (op->src[0]->type == GGML_TYPE_Q8_0) ? "q8_0" : "f32";

    snprintf(base, 256, "kernel_mul_mat_id_back_b_%s", suffix);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv_back_sx(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_SSM_CONV_BACK_SX);
    GGML_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_ssm_conv_back_sx_f32");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv_back_c(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_SSM_CONV_BACK_C);
    GGML_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_ssm_conv_back_c_f32");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gated_delta_net_back(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_GATED_DELTA_NET_BACK);

    char base[256];
    char name[256];

    const int S_v = op->src[2]->ne[0]; // v: {S_v, H, n_tokens, n_seqs}
    const int kda = (op->src[3]->ne[0] == S_v) ? 1 : 0; // g: ne0 == S_v -> KDA, else 1

    const auto compute_lanes_per_col = [S_v](const uint32_t simdgroup_size) {

        uint32_t lanes_per_column =
            (S_v >= 128) ? 8u : std::min<uint32_t>(S_v, simdgroup_size);

        // gated_delta_net.comp relies on S_V % COLS_PER_WG == 0 and
        // S_V % LANES_PER_COLUMN == 0 to avoid bounds checks.
        while (lanes_per_column > 1u) {
            const bool valid_lanes = (simdgroup_size % lanes_per_column) == 0 &&
                                     (S_v % lanes_per_column) == 0;
            const uint32_t cols_per_wg = valid_lanes ? simdgroup_size / lanes_per_column : 0;
            if (valid_lanes && cols_per_wg > 0 && (S_v % cols_per_wg) == 0) {
                break;
            }
            lanes_per_column >>= 1u;
        }

        return static_cast<int16_t>(lanes_per_column);
    };

    snprintf(base, 256, "kernel_gated_delta_net_back");
    snprintf(name, 256, "%s_S_v=%d_kda=%d", base, S_v, kda);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);

    // threadExecutionWidth is not availble to after the pipeline is created...
    constexpr const uint32_t simdgroup_size = 32;

    const int16_t lanes_per_col = compute_lanes_per_col(simdgroup_size);

    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, S_v, FC_GATED_DELTA_NET + 10);
        ggml_metal_cv_set_int16(cv, kda, FC_GATED_DELTA_NET + 11);
        ggml_metal_cv_set_int16(cv, lanes_per_col, FC_GATED_DELTA_NET + 12);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    assert(simdgroup_size == ggml_metal_pipeline_thread_execution_width(res));

    const uint32_t max_nth = static_cast<uint32_t>(ggml_metal_pipeline_max_theads_per_threadgroup(res));

    // Several simdgroups per threadgroup hide the serial token loop's latency. Clamp so that
    // COLS_PER_STEP = nth/lanes_per_col stays <= S_v; all terms are powers of two, so it also
    // divides S_v. nsg_max is 0 when a single simdgroup already spans more columns than S_v
    // has, in which case fall back to one thread per column.
    uint32_t nth = std::min<uint32_t>(S_v, max_nth);

    const uint32_t nsg_max = std::min({ 32u,
                                        static_cast<uint32_t>(S_v) * static_cast<uint32_t>(lanes_per_col) / simdgroup_size,
                                        max_nth / simdgroup_size });
    if (nsg_max > 0) {
        uint32_t nsg = 1;
        while (2*nsg <= nsg_max) {
            nsg *= 2;
        }

        nth = nsg * simdgroup_size;
    }

    res.nth  = static_cast<int>(nth);
    res.smem = GGML_PAD(sizeof(float) * ((nth + simdgroup_size - 1) / simdgroup_size), 16);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_opt_step_adamw(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_OPT_STEP_ADAMW);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_opt_step_adamw_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_opt_step_sgd(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_OPT_STEP_SGD);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_opt_step_sgd_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_silu_back(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_SILU_BACK);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_silu_back_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_memset(ggml_metal_library_t lib, const ggml_tensor *  op) {
    GGML_ASSERT(op->type == GGML_TYPE_I64);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_memset_%s", ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_count_equal(ggml_metal_library_t lib, const ggml_tensor *  op) {
    assert(op->op == GGML_OP_COUNT_EQUAL);

    GGML_TENSOR_LOCALS(int64_t, ne0, op->src[0], ne);

    GGML_ASSERT(op->src[0]->type == op->src[1]->type);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->type == GGML_TYPE_I64);

    // note: the kernel only supports i32 output due to metal atomic add only supporting atomic_int
    GGML_ASSERT(ggml_nelements(op->src[0]) < (1LL << 31));

    char base[256];
    char name[256];

    int nsg = 1;
    while (32*nsg < ne00 && nsg < 32) {
        nsg *= 2;
    }

    snprintf(base, 256, "kernel_count_equal_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_nsg=%d", base, nsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg, FC_COUNT_EQUAL + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 32 * sizeof(int32_t);
    res.nsg  = nsg;

    return res;
}


ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_lstm_cell(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_LSTM_CELL);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);
    if (op->src[2]) {
        GGML_ASSERT(ggml_is_contiguous(op->src[2]));
        GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);
    }

    char base[256];
    char name[256];

    if (op->src[2]) {
        snprintf(base, 256, "kernel_lstm_cell_masked_%s", ggml_type_name(op->type));
    } else {
        snprintf(base, 256, "kernel_lstm_cell_%s", ggml_type_name(op->type));
    }
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_tdt_step(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TDT_STEP);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->src[3]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->type         == GGML_TYPE_I32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_tdt_step_%s", ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_1d_dw_direct(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_1D_DW_DIRECT);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_1d_dw_direct_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_1d_dw_direct_norm_channel(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_1D_DW_DIRECT);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_1d_dw_direct_norm_channel_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_norm_channel(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_NORM_CHANNEL);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_norm_channel_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_scale_residual(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_SCALE_RESIDUAL);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_scale_residual_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_bias_gelu(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_BIAS_GELU);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_bias_gelu_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pad_replicate_1d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_PAD_REPLICATE_1D);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_pad_replicate_1d_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}
