#include "../cl-common.h"
#include "../ops.h"

#include <climits>

void ggml_cl_load_kernels_sum_rows(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    // sum_rows
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "sum_rows.cl.h"
        };
#else
        const std::string kernel_src = read_file("sum_rows.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->sum_rows.kernel_sum_rows_f32   = clCreateKernel(prog, "kernel_sum_rows_f32", &err), err));
        CL_CHECK((backend_ctx->sum_rows.kernel_sum_rows_f32_4 = clCreateKernel(prog, "kernel_sum_rows_f32_4", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
}

static void ggml_cl_sum_rows_impl(ggml_backend_t backend, const ggml_tensor * src0, ggml_tensor * dst,
                                  int ne00, int ne01, int ne02, int ne03,
                                  cl_ulong nb01, cl_ulong nb02, cl_ulong nb03,
                                  cl_ulong nb1, cl_ulong nb2, cl_ulong nb3) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    cl_kernel kernel;

    const cl_ulong c4_align = 4 * sizeof(float);
    const bool is_c4 = ne00 % 4 == 0 && offset0 % c4_align == 0 &&
                       nb01 % c4_align == 0 && nb02 % c4_align == 0 && nb03 % c4_align == 0;
    if (is_c4) {
        kernel = backend_ctx->sum_rows.kernel_sum_rows_f32_4;
    } else {
        kernel = backend_ctx->sum_rows.kernel_sum_rows_f32;
    }

    CL_CHECK(clSetKernelArg(kernel,   0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,   1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,   2, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,   3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,   4, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,   5, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,   6, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,   7, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(kernel,   8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,   9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel,  10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel,  11, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel,  12, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel,  13, sizeof(cl_ulong), &nb3));

    size_t global_work_size[] = {64 * (size_t)ne01, (size_t)ne02, (size_t)ne03};
    size_t local_work_size[] = {(size_t)64, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

void ggml_cl_sum_rows(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);
    GGML_UNUSED(src1);

    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));

    ggml_cl_sum_rows_impl(backend, src0, dst, src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                          src0->nb[1], src0->nb[2], src0->nb[3], dst->nb[1], dst->nb[2], dst->nb[3]);
}

// sum of all elements: one row that spans the whole contiguous tensor
void ggml_cl_sum(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);
    GGML_UNUSED(src1);

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_nelements(src0) <= INT_MAX);

    const cl_ulong nbytes = ggml_nbytes(src0);
    ggml_cl_sum_rows_impl(backend, src0, dst, (int) ggml_nelements(src0), 1, 1, 1,
                          nbytes, nbytes, nbytes, dst->nb[0], dst->nb[0], dst->nb[0]);
}
