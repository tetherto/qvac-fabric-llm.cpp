#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_gru(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gru.cl.h"
    };
#else
    const std::string kernel_src = read_file("gru.cl");
#endif
    const std::string gru_opts = compile_opts + " -DGRU_MAX_H=" + std::to_string(GGML_OPENCL_GRU_MAX_H);
    cl_program prog =
        build_program_from_source(backend_ctx, kernel_src.c_str(), gru_opts.c_str());
    CL_CHECK((backend_ctx->gru.kernel_gru_f32 = clCreateKernel(prog, "kernel_gru_f32", &err), err));
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_CONT(".");
}

void ggml_cl_gru(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(src1 && src1->extra);
    const ggml_tensor * src2 = dst->src[2];
    GGML_ASSERT(src2 && src2->extra);
    GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * e0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * e1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * e2 = (ggml_tensor_extra_cl *)src2->extra;
    ggml_tensor_extra_cl * ed = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong off0 = e0->offset + src0->view_offs;
    cl_ulong off1 = e1->offset + src1->view_offs;
    cl_ulong off2 = e2->offset + src2->view_offs;
    cl_ulong offd = ed->offset + dst->view_offs;

    const int H       = src0->ne[0];
    const int B       = src1->ne[1];
    const int L       = src1->ne[2];
    const int reverse = ggml_get_op_params_i32(dst, 0);

    cl_kernel kernel = backend_ctx->gru.kernel_gru_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &e0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &e1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &off1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &e2->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &off2));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &ed->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &H));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &B));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &L));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &reverse));

    size_t global_work_size[] = { (size_t) H, (size_t) B, 1 };
    size_t local_work_size[]  = { (size_t) H, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
