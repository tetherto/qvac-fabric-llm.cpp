#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_pool_2d(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "pool_2d.cl.h"
    };
#else
    const std::string kernel_src = read_file("pool_2d.cl");
#endif
    cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
    CL_CHECK((backend_ctx->pool_2d.kernel_pool_2d_f32 = clCreateKernel(prog, "kernel_pool_2d_f32", &err), err));
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_CONT(".");
}

void ggml_cl_pool_2d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    UNUSED(src1);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int op = ggml_get_op_params_i32(dst, 0);
    const int k0 = ggml_get_op_params_i32(dst, 1);
    const int k1 = ggml_get_op_params_i32(dst, 2);
    const int s0 = ggml_get_op_params_i32(dst, 3);
    const int s1 = ggml_get_op_params_i32(dst, 4);
    const int p0 = ggml_get_op_params_i32(dst, 5);
    const int p1 = ggml_get_op_params_i32(dst, 6);

    const int IW = src0->ne[0];
    const int IH = src0->ne[1];
    const int OW = dst->ne[0];
    const int OH = dst->ne[1];
    const int np = (int)((int64_t)dst->ne[2] * dst->ne[3] * OW * OH);

    cl_kernel kernel = backend_ctx->pool_2d.kernel_pool_2d_f32;

    cl_uint idx = 0;
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &op));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &k0));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &k1));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &s0));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &s1));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &p0));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &p1));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &IW));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &IH));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &OW));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &OH));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(int),      &np));

    size_t global_work_size[] = {(size_t)np, 1, 1};
    size_t local_work_size[] = {64, 1, 1};

    size_t * local_work_size_ptr = local_work_size;
    if (np % 64 != 0 && !backend_ctx->non_uniform_workgroups) {
        local_work_size_ptr = nullptr;  // Let driver choose the work-group sizes.
    }

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size_ptr, dst);
}
