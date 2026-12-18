#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_unary_f32(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "leaky_relu.cl.h"
        };
#else
        const std::string kernel_src = read_file("leaky_relu.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->unary_f32.kernel_leaky_relu_f32 = clCreateKernel(prog, "kernel_leaky_relu_f32", &err), err));
        CL_CHECK((backend_ctx->unary_f32.kernel_leaky_relu_f32_4 = clCreateKernel(prog, "kernel_leaky_relu_f32_4", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "sin.cl.h"
        };
#else
        const std::string kernel_src = read_file("sin.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->unary_f32.kernel_sin_f32 = clCreateKernel(prog, "kernel_sin_f32", &err), err));
        CL_CHECK((backend_ctx->unary_f32.kernel_sin_f32_4 = clCreateKernel(prog, "kernel_sin_f32_4", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "cos.cl.h"
        };
#else
        const std::string kernel_src = read_file("cos.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->unary_f32.kernel_cos_f32 = clCreateKernel(prog, "kernel_cos_f32", &err), err));
        CL_CHECK((backend_ctx->unary_f32.kernel_cos_f32_4 = clCreateKernel(prog, "kernel_cos_f32_4", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
}

static void ggml_cl_unary_f32(ggml_backend_t backend, const ggml_tensor * src0, ggml_tensor * dst,
                              cl_kernel kernel_f32, cl_kernel kernel_f32_4, const float * scalar) {
    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(dst && dst->extra);
    GGML_ASSERT(ggml_is_contiguous(src0));

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int n = ggml_nelements(dst);
    cl_kernel kernel = kernel_f32;
    if (n % GGML_OPENCL_UNARY_F32_VEC == 0 &&
        offset0 % GGML_OPENCL_UNARY_F32_VEC_ALIGN == 0 && offsetd % GGML_OPENCL_UNARY_F32_VEC_ALIGN == 0) {
        kernel = kernel_f32_4;
        n /= GGML_OPENCL_UNARY_F32_VEC;
    }

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_int),   &n));
    if (scalar) {
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(float), scalar));
    }

    size_t global_work_size[] = {(size_t)CEIL_DIV(n, GGML_OPENCL_UNARY_F32_WG)*GGML_OPENCL_UNARY_F32_WG, 1, 1};
    size_t local_work_size[] = {GGML_OPENCL_UNARY_F32_WG, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

void ggml_cl_leaky_relu(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(src1);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    ggml_cl_unary_f32(backend, src0, dst, backend_ctx->unary_f32.kernel_leaky_relu_f32, backend_ctx->unary_f32.kernel_leaky_relu_f32_4,
                      &negative_slope);
}

void ggml_cl_sin(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(src1);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_cl_unary_f32(backend, src0, dst, backend_ctx->unary_f32.kernel_sin_f32, backend_ctx->unary_f32.kernel_sin_f32_4, nullptr);
}

void ggml_cl_cos(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(src1);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_cl_unary_f32(backend, src0, dst, backend_ctx->unary_f32.kernel_cos_f32, backend_ctx->unary_f32.kernel_cos_f32_4, nullptr);
}
