#include "common.h"

constant bool FC_norm_use_scale [[function_constant(FC_NORM + 0)]];

// F == 1 : norm (no fuse)
// F == 2 : norm + mul
// F == 3 : norm + mul + add
template <typename T, short F>
kernel void kernel_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    T sumft(0.0f);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumft += x[i00];
    }
    sumf = dot(sumft, T(1.0f));
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf/args.ne00;

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        y[i00] = x[i00] - mean;
        sumf += dot(y[i00], y[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float variance = sumf/args.ne00;

    const float scale = 1.0f/sqrt(variance + args.eps);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (y[i00]*scale);
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (y[i00]*scale) * args.scale + args.bias;
            } else {
                y[i00] = (y[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (y[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_norm_fuse_impl<float4, 1>) kernel_norm_fuse_t;

template [[host_name("kernel_norm_f32")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 1>;
template [[host_name("kernel_norm_mul_f32")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 2>;
template [[host_name("kernel_norm_mul_add_f32")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 3>;

template [[host_name("kernel_norm_f32_4")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_norm_mul_f32_4")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_norm_mul_add_f32_4")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 3>;

// F == 1 : rms_norm (no fuse)
// F == 2 : rms_norm + mul
// F == 3 : rms_norm + mul + add
// E      : epilogue (GGML_METAL_NORM_EPI_*): SILU_GATE or SIGMOID_GATE (gate in src1_1) with F == 2
template <typename T, short F, short E = GGML_METAL_NORM_EPI_NONE>
kernel void kernel_rms_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (x[i00]*scale);
        }
        if (F == 2 && E == GGML_METAL_NORM_EPI_SILU_GATE) {
            const T g = f1[i00];
            y[i00] = (g/(1 + exp(-g)))*((x[i00]*scale)*f0[i00]);
        } else if (F == 2 && E == GGML_METAL_NORM_EPI_SIGMOID_GATE) {
            const T g = f1[i00];
            y[i00] = (1/(1 + exp(-g)))*((x[i00]*scale)*f0[i00]);
        } else if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (x[i00]*scale) * args.scale + args.bias;
            } else {
                y[i00] = (x[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (x[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_rms_norm_fuse_impl<float4, 1>) kernel_rms_norm_fuse_t;

template [[host_name("kernel_rms_norm_f32")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 1>;
template [[host_name("kernel_rms_norm_mul_f32")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 3>;

template [[host_name("kernel_rms_norm_f32_4")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_rms_norm_mul_f32_4")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32_4")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 3>;

template [[host_name("kernel_rms_norm_mul_silu_f32")]]   kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float,  2, GGML_METAL_NORM_EPI_SILU_GATE>;
template [[host_name("kernel_rms_norm_mul_sigmoid_f32")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float,  2, GGML_METAL_NORM_EPI_SIGMOID_GATE>;

static float loop_ctrl_sum_partials(threadgroup const float * part, short nsg) {
    float sum = 0.0f;
    for (short s = 0; s < nsg; ++s) {
        sum += part[s];
    }
    return sum;
}

// Inkling 2 loop controller, pass 1: one threadgroup per (rank row, token). The gate is the down projection of
// [rms_norm(cur); rms_norm(msg)]: the norms scale the two half-row dot products, so the normalized rows are never written.
kernel void kernel_loop_ctrl_down_f32(
        constant ggml_metal_kargs_loop_ctrl & args,
        device const float * cur,
        device const float * msg,
        device const float * wd,
        device       float * gate,
        threadgroup  float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int r = tgpig.x;
    const int t = tgpig.y;

    device const float * c  = cur + t*args.n;
    device const float * m  = msg + t*args.n;
    device const float * wr = wd  + r*2*args.n;

    float cc = 0.0f;
    float mm = 0.0f;
    float wc = 0.0f;
    float wm = 0.0f;

    for (int i = tpitg.x; i < args.n; i += ntg.x) {
        const float ci = c[i];
        const float mi = m[i];
        cc += ci*ci;
        mm += mi*mi;
        wc += wr[i]*ci;
        wm += wr[args.n + i]*mi;
    }

    const short nsg = ntg.x/N_SIMDWIDTH;

    cc = simd_sum(cc);
    mm = simd_sum(mm);
    wc = simd_sum(wc);
    wm = simd_sum(wm);

    // four partial sums, nsg slots each
    if (tiisg == 0) {
        shmem_f32[0*nsg + sgitg] = cc;
        shmem_f32[1*nsg + sgitg] = mm;
        shmem_f32[2*nsg + sgitg] = wc;
        shmem_f32[3*nsg + sgitg] = wm;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tpitg.x == 0) {
        const float s_cc = loop_ctrl_sum_partials(shmem_f32 + 0*nsg, nsg);
        const float s_mm = loop_ctrl_sum_partials(shmem_f32 + 1*nsg, nsg);
        const float s_wc = loop_ctrl_sum_partials(shmem_f32 + 2*nsg, nsg);
        const float s_wm = loop_ctrl_sum_partials(shmem_f32 + 3*nsg, nsg);

        const float scale_c = 1.0f/sqrt(s_cc/args.n + args.eps);
        const float scale_m = 1.0f/sqrt(s_mm/args.n + args.eps);

        gate[t*args.rank + r] = scale_c*s_wc + scale_m*s_wm;
    }
}

// Inkling 2 loop controller, pass 2: the gain and forget projections of the gate and the mix
// (cur - tanh(forget)*cur) + tanh(gain)*msg. One simdgroup owns one output channel.
kernel void kernel_loop_ctrl_up_f32(
        constant ggml_metal_kargs_loop_ctrl & args,
        device const float * cur,
        device const float * msg,
        device const float * gate,
        device const float * wg,
        device const float * wf,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int nsg = ntg.x/N_SIMDWIDTH;
    const int ch  = tgpig.x*nsg + sgitg;
    const int t   = tgpig.y;

    if (ch >= args.n) {
        return;
    }

    device const float * g   = gate + t*args.rank;
    device const float * wgr = wg   + ch*args.rank;
    device const float * wfr = wf   + ch*args.rank;

    float gain   = 0.0f;
    float forget = 0.0f;

    for (int k = tiisg; k < args.rank; k += N_SIMDWIDTH) {
        const float x = g[k];
        gain   += wgr[k]*x;
        forget += wfr[k]*x;
    }

    gain   = simd_sum(gain);
    forget = simd_sum(forget);

    if (tiisg == 0) {
        const int   i = t*args.n + ch;
        const float c = cur[i];

        dst[i] = (c - precise::tanh(forget)*c) + precise::tanh(gain)*msg[i];
    }
}
template [[host_name("kernel_rms_norm_mul_silu_f32_4")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 2, GGML_METAL_NORM_EPI_SILU_GATE>;
template [[host_name("kernel_rms_norm_mul_sigmoid_f32_4")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 2, GGML_METAL_NORM_EPI_SIGMOID_GATE>;

kernel void kernel_rms_norm_back(
        constant ggml_metal_kargs_rms_norm_back & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    threadgroup float * shmem_xx  = shmem_f32;
    threadgroup float * shmem_xdz = shmem_f32 + 32;

    if (sgitg == 0) {
        shmem_xx[tiisg]  = 0.0f;
        shmem_xdz[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const float4 * dz = (device const float4 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device const float4 * x  = (device const float4 *) (src1 + i03*args.nb13 + i02*args.nb12 + i01*args.nb11);

    float sum_xx  = 0.0f;
    float sum_xdz = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_4; i00 += ntg.x) {
        const float4 x4  = x[i00];
        const float4 dz4 = dz[i00];
        sum_xx  += dot(x4, x4);
        sum_xdz += dot(x4, dz4);
    }

    sum_xx  = simd_sum(sum_xx);
    sum_xdz = simd_sum(sum_xdz);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_xx[sgitg]  = sum_xx;
        shmem_xdz[sgitg] = sum_xdz;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sum_xx  = shmem_xx[tiisg];
    sum_xdz = shmem_xdz[tiisg];

    sum_xx  = simd_sum(sum_xx);
    sum_xdz = simd_sum(sum_xdz);

    const float mean_eps = sum_xx/args.ne00 + args.eps;
    const float rrms     = rsqrt(mean_eps);
    const float sum_eps  = sum_xx + args.eps*args.ne00;
    const float scale    = -sum_xdz/sum_eps;

    device float4 * y = (device float4 *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    for (int i00 = tpitg.x; i00 < args.ne00_4; i00 += ntg.x) {
        float4 dx = dz[i00] + x[i00]*scale;
        y[i00] = dx*rrms;
    }
}

kernel void kernel_l2_norm_back(
        constant ggml_metal_kargs_l2_norm_back & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    threadgroup float * shmem_xx = shmem_f32;
    threadgroup float * shmem_xg = shmem_f32 + 32;

    if (sgitg == 0) {
        shmem_xx[tiisg] = 0.0f;
        shmem_xg[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const float4 * dy = (device const float4 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device const float4 * x  = (device const float4 *) (src1 + i03*args.nb13 + i02*args.nb12 + i01*args.nb11);

    float sum_xx = 0.0f;
    float sum_xg = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_4; i00 += ntg.x) {
        const float4 x4  = x[i00];
        const float4 dy4 = dy[i00];
        sum_xx += dot(x4, x4);
        sum_xg += dot(x4, dy4);
    }

    sum_xx = simd_sum(sum_xx);
    sum_xg = simd_sum(sum_xg);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_xx[sgitg] = sum_xx;
        shmem_xg[sgitg] = sum_xg;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sum_xx = shmem_xx[tiisg];
    sum_xg = shmem_xg[tiisg];

    sum_xx = simd_sum(sum_xx);
    sum_xg = simd_sum(sum_xg);

    const float eps  = args.eps;
    const float norm = sqrt(sum_xx);

    float scale_g;
    float scale_x;
    if (norm > eps) {
        scale_g = 1.0f/norm;
        scale_x = -scale_g*scale_g*scale_g*sum_xg;
    } else {
        scale_g = 1.0f/eps;
        scale_x = 0.0f;
    }

    device float4 * y = (device float4 *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    for (int i00 = tpitg.x; i00 < args.ne00_4; i00 += ntg.x) {
        y[i00] = scale_g*dy[i00] + scale_x*x[i00];
    }
}

template <typename T0, typename T>
kernel void kernel_l2_norm_impl(
        constant ggml_metal_kargs_l2_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const T0 * x = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       T  * y = (device       T  *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float scale = 1.0f/max(sqrt(sumf), args.eps);

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        y[i00] = x[i00] * scale;
    }
}

typedef decltype(kernel_l2_norm_impl<float, float>) kernel_l2_norm_t;

template [[host_name("kernel_l2_norm_f32_f32")]]   kernel kernel_l2_norm_t kernel_l2_norm_impl<float,  float>;
template [[host_name("kernel_l2_norm_f32_f32_4")]] kernel kernel_l2_norm_t kernel_l2_norm_impl<float4, float4>;

constant bool FC_group_norm_flat [[function_constant(FC_GROUP_NORM + 0)]];

// [x*w ->] L2_NORM -> SCALE [-> *f] with the sums of kernel_l2_norm_impl and the products of the MUL and SCALE kernels
template <typename T, bool W, bool F>
kernel void kernel_l2_clip_impl(
        constant ggml_metal_kargs_l2_clip & args,
        device const char * src0,
        device const char * srcw,
        device const char * srcf,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const T     * x = (device const T     *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device const T     * w = (device const T     *) (srcw + (i03%args.ne13)*args.nb13 + (i02%args.ne12)*args.nb12 + (i01%args.ne11)*args.nb11);
    device const float * f = (device const float *) (srcf + (i03%args.ne23)*args.nb23 + (i02%args.ne22)*args.nb22 + (i01%args.ne21)*args.nb21);
    device       T     * y = (device       T     *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        const T v = W ? x[i00]*w[i00] : x[i00];
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float scale = 1.0f/max(sqrt(sumf), args.eps);

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        // each product rounds as in its own kernel: no folding of args.scale into scale
        #pragma clang fp reassociate(off)
        const T v       = W ? x[i00]*w[i00] : x[i00];
        const T normed  = v * scale;
        const T clipped = args.scale * normed + args.bias;
        y[i00] = F ? clipped*f[0] : clipped;
    }
}

typedef decltype(kernel_l2_clip_impl<float, false, false>) kernel_l2_clip_t;

template [[host_name("kernel_l2_clip_f32")]]           kernel kernel_l2_clip_t kernel_l2_clip_impl<float,  false, false>;
template [[host_name("kernel_l2_clip_mul_f32")]]       kernel kernel_l2_clip_t kernel_l2_clip_impl<float,  false, true>;
template [[host_name("kernel_mul_l2_clip_f32")]]       kernel kernel_l2_clip_t kernel_l2_clip_impl<float,  true,  false>;
template [[host_name("kernel_mul_l2_clip_mul_f32")]]   kernel kernel_l2_clip_t kernel_l2_clip_impl<float,  true,  true>;
template [[host_name("kernel_l2_clip_f32_4")]]         kernel kernel_l2_clip_t kernel_l2_clip_impl<float4, false, false>;
template [[host_name("kernel_l2_clip_mul_f32_4")]]     kernel kernel_l2_clip_t kernel_l2_clip_impl<float4, false, true>;
template [[host_name("kernel_mul_l2_clip_f32_4")]]     kernel kernel_l2_clip_t kernel_l2_clip_impl<float4, true,  false>;
template [[host_name("kernel_mul_l2_clip_mul_f32_4")]] kernel kernel_l2_clip_t kernel_l2_clip_impl<float4, true,  true>;

kernel void kernel_group_norm_f32(
        constant ggml_metal_kargs_group_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float  * buf [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t ne00 = args.ne00;
    const int64_t ne01 = args.ne01;
    const int64_t ne02 = args.ne02;

    const int64_t ngrp = args.ngrp;

    const int64_t i03 = tgpig.z; // batch index
    const int64_t ig  = tgpig.x; // group index

    const int64_t cpg = (ne02 + ngrp - 1)/ngrp;

    const int64_t c0 =  ig*cpg;
    const int64_t c1 = (c0 + cpg < ne02) ? c0 + cpg : ne02;

    const int64_t npf  = ne00*ne01;      // elements per channel
    const int64_t gs   = npf*(c1 - c0);  // elements in this group

    device const char * x03 = src0 + i03*args.nb03 + c0*args.nb02;
    device       char * y03 = dst  + i03*args.nb3  + c0*args.nb2;

    float tmp = 0.0f; // partial sum for thread in warp

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            tmp += x[e];
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            tmp += *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float mean = tmp / gs;
    tmp = 0.0f;

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        device       float * y = (device       float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const float xi = x[e] - mean;
            y[e] = xi;
            tmp += xi*xi;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            const float xi = *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float)) - mean;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) = xi;

            tmp += xi*xi;
        }
    }

    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float variance = tmp / gs;
    const float scale = 1.0f/sqrt(variance + args.eps);

    if (FC_group_norm_flat) {
        device float * y = (device float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            y[e] *= scale;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) *= scale;
        }
    }
}

kernel void kernel_norm_channel_f32(
    constant   ggml_metal_kargs_norm_channel & args,
    device  const float * x,
    device  const float * g,
    device  const float * b,
    device        float * y,
    threadgroup    float * shared [[threadgroup(0)]],
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]],
    uint  sgitg [[simdgroup_index_in_threadgroup]],
    uint  tiisg [[thread_index_in_simdgroup]]) {

    const int t = (int) tgpig.x;
    const int batch = (int) tgpig.y;
    if (t >= args.L || batch >= args.B) return;

    const int C = args.C;
    // Element strides — let the same kernel handle both
    // [T, C] (sxt=1, sxc=L) and [C, T] (sxt=C, sxc=1) layouts.
    const int sxt = args.sxt, sxc = args.sxc;
    const int syt = args.syt, syc = args.syc;
    const size_t batch_offset = (size_t) batch * args.L * C;

    device const float * x_t = x + batch_offset + (size_t) t * sxt;
    device       float * y_t = y + batch_offset + (size_t) t * syt;

    // ---- Mean ----
    // Shifted two-pass: sums run over x - pivot so a large shared offset does
    // not swallow the channel variation.
    const float pivot = x_t[0];
    float my_sum = 0.0f;
    for (int c = (int) tpitg.x; c < C; c += (int) ntg.x) {
        my_sum += x_t[(size_t) c * sxc] - pivot;
    }
    // Simdgroup reduce within the simdgroup.
    my_sum = simd_sum(my_sum);
    if (tiisg == 0) {
        shared[sgitg] = my_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // First simdgroup reduces partial sums.
    if (sgitg == 0) {
        const uint n_sg = (ntg.x + 31) / 32;
        float total = (tiisg < n_sg) ? shared[tiisg] : 0.0f;
        total = simd_sum(total);
        if (tiisg == 0) shared[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float delta = shared[0] / (float) C;
    const float mean = pivot + delta;

    // ---- Variance ----
    float my_sq = 0.0f;
    for (int c = (int) tpitg.x; c < C; c += (int) ntg.x) {
        const float d = (x_t[(size_t) c * sxc] - pivot) - delta;
        my_sq = fma(d, d, my_sq);
    }
    my_sq = simd_sum(my_sq);
    // Every simdgroup must have read the mean from shared[0] before it is reused below.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shared[sgitg] = my_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        const uint n_sg = (ntg.x + 31) / 32;
        float total = (tiisg < n_sg) ? shared[tiisg] : 0.0f;
        total = simd_sum(total);
        if (tiisg == 0) shared[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt(shared[0] / (float) C + args.eps);

    // ---- Apply affine ----
    for (int c = (int) tpitg.x; c < C; c += (int) ntg.x) {
        const float xv = x_t[(size_t) c * sxc];
        y_t[(size_t) c * syc] = (xv - mean) * inv_std * g[c] + b[c];
    }
}
