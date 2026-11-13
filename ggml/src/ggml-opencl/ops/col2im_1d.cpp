#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_col2im_1d(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "col2im_1d.cl.h"
        };
#else
        const std::string kernel_src = read_file("col2im_1d.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->col2im_1d.kernel_col2im_1d_f32 = clCreateKernel(prog, "kernel_col2im_1d_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
}

void ggml_cl_col2im_1d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(src1);
    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int s0 = ggml_get_op_params_i32(dst, 0);
    const int OC = ggml_get_op_params_i32(dst, 1);
    const int p0 = ggml_get_op_params_i32(dst, 2);

    const int K_OC  = src0->ne[0];
    const int T_in  = src0->ne[1];
    const int K     = K_OC / OC;
    const int T_out = dst->ne[0];

    cl_kernel kernel = backend_ctx->col2im_1d.kernel_col2im_1d_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(int),      &K_OC));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &T_in));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &T_out));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &OC));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &s0));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &p0));

    size_t global_work_size[] = {(size_t)CEIL_DIV(T_out, GGML_OPENCL_COL2IM_1D_WG)*GGML_OPENCL_COL2IM_1D_WG, (size_t)OC, 1};
    size_t local_work_size[] = {GGML_OPENCL_COL2IM_1D_WG, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
