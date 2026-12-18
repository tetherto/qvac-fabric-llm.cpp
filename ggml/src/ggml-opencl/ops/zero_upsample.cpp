#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_zero_upsample(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "zero_upsample.cl.h"
    };
#else
    const std::string kernel_src = read_file("zero_upsample.cl");
#endif
    cl_program prog =
        build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
    CL_CHECK((backend_ctx->zero_upsample.kernel_zero_upsample_f32 = clCreateKernel(prog, "kernel_zero_upsample_f32", &err), err));
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_CONT(".");
}

void ggml_cl_zero_upsample(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(dst && dst->extra);
    GGML_UNUSED(src1);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * e0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * ed = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong off0 = e0->offset + src0->view_offs;
    cl_ulong offd = ed->offset + dst->view_offs;

    const int F  = src0->ne[0];
    const int R  = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const int Fu = dst->ne[0];
    const int s  = ggml_get_op_params_i32(dst, 0);

    cl_kernel kernel = backend_ctx->zero_upsample.kernel_zero_upsample_f32;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &e0->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &ed->data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),      &F));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &R));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &Fu));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int),      &s));

    const size_t gws0 = ((size_t) (F + 63) / 64) * 64;
    size_t global_work_size[] = { gws0, (size_t) R, 1 };
    size_t local_work_size[]  = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
