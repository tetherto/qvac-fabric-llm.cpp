#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_snake(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "snake.cl.h"
    };
#else
    const std::string kernel_src = read_file("snake.cl");
#endif
    cl_program prog =
        build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
    CL_CHECK((backend_ctx->snake.kernel_snake_f32 = clCreateKernel(prog, "kernel_snake_f32", &err), err));
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_CONT(".");
}

void ggml_cl_snake(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const ggml_tensor * x     = dst->src[0];
    const ggml_tensor * a     = dst->src[1];
    const ggml_tensor * inv_b = dst->src[2];
    GGML_ASSERT(x && x->extra && a && a->extra && inv_b && inv_b->extra);
    GGML_ASSERT(dst && dst->extra);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * ex = (ggml_tensor_extra_cl *)x->extra;
    ggml_tensor_extra_cl * ea = (ggml_tensor_extra_cl *)a->extra;
    ggml_tensor_extra_cl * eb = (ggml_tensor_extra_cl *)inv_b->extra;
    ggml_tensor_extra_cl * ed = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong ofx = ex->offset + x->view_offs;
    cl_ulong ofa = ea->offset + a->view_offs;
    cl_ulong ofb = eb->offset + inv_b->view_offs;
    cl_ulong ofd = ed->offset + dst->view_offs;

    const int T = x->ne[0];
    const int C = x->ne[1];

    cl_kernel kernel = backend_ctx->snake.kernel_snake_f32;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &ex->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &ofx));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &ea->data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &ofa));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &eb->data_device));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &ofb));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_mem),   &ed->data_device));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_ulong), &ofd));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int),      &T));
    CL_CHECK(clSetKernelArg(kernel, 9, sizeof(int),      &C));

    const size_t gws0 = ((size_t) (T + 63) / 64) * 64;
    size_t global_work_size[] = { gws0, (size_t) C, 1 };
    size_t local_work_size[]  = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
