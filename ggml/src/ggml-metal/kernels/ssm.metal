#include "common.h"

constant bool FC_ssm_conv_silu [[function_constant(FC_SSM_CONV + 1)]];
constant int  FC_ssm_conv_nc    [[function_constant(FC_SSM_CONV + 2)]];

// ref: ggml.c:ggml_compute_forward_ssm_conv_f32
constant short FC_ssm_conv_bs   [[function_constant(FC_SSM_CONV + 0)]];
kernel void kernel_ssm_conv_f32_f32(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;

    if (ir >= args.ne01) {
        return;
    }

    const int64_t nc  = FC_ssm_conv_nc;
  //const int64_t ncs = args.ne00;
  //const int64_t nr  = args.ne01;
  //const int64_t n_t = args.ne1;
  //const int64_t n_s = args.ne2;

    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);
    device       float * x = (device       float *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = 0.0f;

    FOR_UNROLL (int64_t i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

kernel void kernel_ssm_conv_f32_f32_4(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;

    if (ir >= args.ne01) {
        return;
    }

    const int64_t nc  = FC_ssm_conv_nc;
  //const int64_t ncs = args.ne00;
  //const int64_t nr  = args.ne01;
  //const int64_t n_t = args.ne1;
  //const int64_t n_s = args.ne2;

    device const float4 * s = (device const float4 *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float4 * c = (device const float4 *) ((device const char *) src1 + ir*args.nb11);
    device       float  * x = (device       float  *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = 0.0f;

    FOR_UNROLL (int64_t i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

// ggml_ssm_conv_tree: token i2 of sequence i3 reads the columns win[0 .. nc-2, i2, i3] of its channel's row of src0 for
// taps 0 .. nc-2 and its own column n_hist + i2 (n_hist = ne00 - ne1) for the last tap
kernel void kernel_ssm_conv_tree_f32(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        device const int32_t * win,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;

    if (ir >= args.ne01) {
        return;
    }

    const int nc = FC_ssm_conv_nc;

    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i3*args.nb02);
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);
    device const int32_t * w = win + (i3*args.ne1 + i2)*(nc - 1);

    float sumf = 0.0f;
    for (int l = 0; l < nc - 1; ++l) {
        sumf += s[w[l]] * c[l];
    }
    sumf += s[args.ne00 - args.ne1 + i2] * c[nc - 1];

    dst[(ir*args.nb0 + i2*args.nb1 + i3*args.nb2)/sizeof(float)] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

// one decode step of a depthwise conv with d_conv = 4 (CONCAT + SSM_CONV + SILU + the conv state CPY): the window is
// the 3 state columns and the new input x, y = silu(w . window), and the new state is the last 3 window columns. one
// thread per channel reads its state before it writes it, so the state may be updated in place
kernel void kernel_ssm_conv_state_f32(
        constant ggml_metal_kargs_ssm_conv_state & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        device       char * dst_s,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    const int c  = tgpig.x*ntg.x + tpitg;
    const int is = tgpig.y;

    if (c >= args.C) {
        return;
    }

    device const float * s = (device const float *) (src0 + c*args.nb01 + is*args.nb02);

    const float4 v = float4(s[0], s[1], s[2], *(device const float *) (src1 + c*args.nb11 + is*args.nb12));

    float sumf = 0.0f;
    sumf += dot(v, ((device const float4 *) src2)[c]);

    ((device float *) (dst + is*args.nb2))[c] = sumf/(1.0f + exp(-sumf));

    device float * so = (device float *) (dst_s + is*args.nbs1) + 3*c;
    so[0] = v[1];
    so[1] = v[2];
    so[2] = v[3];
}

// the conv of a verify batch, d_conv = 4 (CONCAT + SET_ROWS + SSM_CONV + SILU): n_t new columns x after the 3 state
// columns s, y_t = silu(w . [s|x][t .. t + 3]), and the rollback windows [s|x][off + i .. off + i + 2] go to the slots
// ids[i] of the conv state cache. one thread per channel and sequence reads its state before it writes a slot, so the
// state may be slot 0 of its own cache row
kernel void kernel_ssm_conv_verify_f32(
        constant ggml_metal_kargs_ssm_conv_verify & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device const char * src3,
        device       char * dst,
        device       char * dst_s,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    const int c  = tgpig.x*ntg.x + tpitg;
    const int is = tgpig.y;

    if (c >= args.C) {
        return;
    }

    device const float * s = (device const float *) (src0 + c*args.nb01 + is*args.nb02);
    device const char  * x = src1 + c*args.nb11 + is*args.nb12;

    const float s0 = s[0];
    const float s1 = s[1];
    const float s2 = s[2];

    const float4 w = ((device const float4 *) src2)[c];

    device char * y = dst + c*sizeof(float) + is*args.nb2;

    float a = s0;
    float b = s1;
    float d = s2;
    for (int t = 0; t < args.n_t; ++t) {
        const float e = *(device const float *) (x + t*args.nb10);
        const float v = dot(float4(a, b, d, e), w);
        *(device float *) (y + t*args.nb1) = v/(1.0f + exp(-v));
        a = b;
        b = d;
        d = e;
    }

    device char * so = dst_s + c*args.nbs2 + is*args.nbs3;
    for (int i = 0; i < args.kw; ++i) {
        device float * row = (device float *) (so + (int64_t) ((device const int32_t *) src3)[i]*args.nbs1);
        for (int k = 0; k < 3; ++k) {
            const int j = args.off + i + k;
            row[k] = j == 0 ? s0 : j == 1 ? s1 : j == 2 ? s2 : *(device const float *) (x + (j - 3)*args.nb10);
        }
    }
}

// kernel_ssm_conv_verify_f32 for a tree verify (one sequence, a slot per token): token t's window is the columns
// win[0..2][t] of [s|x] and x[t] (its path, ggml_ssm_conv_tree), and slot ids[t] takes the window after it, columns
// win[1][t], win[2][t] and x[t]. the state is read before any slot is written, so it may be slot 0 of its own cache row
kernel void kernel_ssm_conv_verify_tree_f32(
        constant ggml_metal_kargs_ssm_conv_verify & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device const char * src3,
        device       char * dst,
        device       char * dst_s,
        device const int32_t * win,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    const int c = tgpig.x*ntg.x + tpitg;

    if (c >= args.C) {
        return;
    }

    device const float * s = (device const float *) (src0 + c*args.nb01);
    device const char  * x = src1 + c*args.nb11;

    const float s0 = s[0];
    const float s1 = s[1];
    const float s2 = s[2];

    const float4 w = ((device const float4 *) src2)[c];

    device char * y  = dst + c*sizeof(float);
    device char * so = dst_s + c*args.nbs2;

    for (int t = 0; t < args.n_t; ++t) {
        float v4[3];
        for (int l = 0; l < 3; ++l) {
            const int j = win[3*t + l];
            v4[l] = j == 0 ? s0 : j == 1 ? s1 : j == 2 ? s2 : *(device const float *) (x + (j - 3)*args.nb10);
        }
        const float e = *(device const float *) (x + t*args.nb10);
        const float v = dot(float4(v4[0], v4[1], v4[2], e), w);
        *(device float *) (y + t*args.nb1) = v/(1.0f + exp(-v));

        device float * row = (device float *) (so + (int64_t) ((device const int32_t *) src3)[t]*args.nbs1);
        row[0] = v4[1];
        row[1] = v4[2];
        row[2] = e;
    }
}

// kernel_ssm_conv_state_f32 with the residual of the new input and a scale instead of the silu: y = scale*(x + w . window) + bias,
// plus a second residual (the trailing ADD) when ADD is set
template<bool ADD>
static void ssm_conv_state_resid_impl(
        constant ggml_metal_kargs_ssm_conv_state_resid & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        device       char * dst_s,
        device const char * res,
        uint3  tgpig,
        ushort tpitg,
        ushort3  ntg) {
    const int c  = tgpig.x*ntg.x + tpitg;
    const int is = tgpig.y;

    if (c >= args.C) {
        return;
    }

    device const float * s = (device const float *) (src0 + c*args.nb01 + is*args.nb02);

    const float4 v = float4(s[0], s[1], s[2], *(device const float *) (src1 + c*args.nb11 + is*args.nb12));

    float sumf = 0.0f;
    sumf += dot(v, ((device const float4 *) src2)[c]);

    // an explicit fma: the compiler may not fold the trailing add into the scale step
    float y = fma(args.scale, v[3] + sumf, args.bias);
    if (ADD) {
        y = y + ((device const float *) (res + is*args.nbr))[c];
    }

    ((device float *) (dst + is*args.nb2))[c] = y;

    device float * so = (device float *) (dst_s + is*args.nbs1) + 3*c;
    so[0] = v[1];
    so[1] = v[2];
    so[2] = v[3];
}

kernel void kernel_ssm_conv_state_resid_f32(
        constant ggml_metal_kargs_ssm_conv_state_resid & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        device       char * dst_s,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    ssm_conv_state_resid_impl<false>(args, src0, src1, src2, dst, dst_s, nullptr, tgpig, tpitg, ntg);
}

kernel void kernel_ssm_conv_state_resid_add_f32(
        constant ggml_metal_kargs_ssm_conv_state_resid & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        device       char * dst_s,
        device const char * res,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    ssm_conv_state_resid_impl<true>(args, src0, src1, src2, dst, dst_s, res, tgpig, tpitg, ntg);
}

// kernel_ssm_conv_state_f32 followed by the L2 norms of the q and k heads (RMS_NORM + SCALE). one simdgroup per head of
// hd <= 128 channels, 4 channels per thread, so the norms reduce as kernel_rms_norm_fuse_impl does for float4 rows.
// every head goes to dst; the leading n_q heads also go normalized to dst_q, the next n_k to dst_k
kernel void kernel_ssm_conv_state_norm_f32(
        constant ggml_metal_kargs_ssm_conv_state_norm & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        device       char * dst_s,
        device       char * dst_q,
        device       char * dst_k,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int ih = tgpig.x;
    const int is = tgpig.y;

    const bool act = tiisg < args.hd/4;
    const int  c0  = ih*args.hd + 4*tiisg;

    float4 y = 0.0f;

    if (act) {
        device float * so = (device float *) (dst_s + is*args.nbs1) + 3*c0;

        FOR_UNROLL (short j = 0; j < 4; ++j) {
            const int c = c0 + j;

            device const float * s = (device const float *) (src0 + c*args.nb01 + is*args.nb02);

            const float4 v = float4(s[0], s[1], s[2], *(device const float *) (src1 + c*args.nb11 + is*args.nb12));

            float sumf = 0.0f;
            sumf += dot(v, ((device const float4 *) src2)[c]);

            y[j] = sumf/(1.0f + exp(-sumf));

            so[3*j + 0] = v[1];
            so[3*j + 1] = v[2];
            so[3*j + 2] = v[3];
        }

        *(device float4 *) ((device float *) (dst + is*args.nb2) + c0) = y;
    }

    if (ih < args.n_q + args.n_k) {
        float sumf = 0.0f;
        sumf += dot(y, y);
        sumf = simd_sum(sumf);

        const float mean  = sumf/args.hd;
        const float scale = 1.0f/sqrt(mean + args.eps);

        if (act) {
            const float4 yn = (y*scale)*args.scale + args.bias;

            if (ih < args.n_q) {
                *(device float4 *) (dst_q + is*args.nbq3 + ih*args.nbq1 + 16*tiisg) = yn;
            } else {
                *(device float4 *) (dst_k + is*args.nbk3 + (ih - args.n_q)*args.nbk1 + 16*tiisg) = yn;
            }
        }
    }
}

// Batched version: each threadgroup processes multiple tokens for better efficiency
// Thread layout: each thread handles one token, threadgroup covers BATCH_SIZE tokens
// the prompt version of kernel_ssm_conv_state_f32: the window of token t is the concat of the 3 state columns and the
// T new columns at t..t+3, read where they are instead of from a materialized concat. one thread per (channel, token),
// channels fastest, so the reads of x and the writes of y are coalesced; the thread of the last token writes the new
// state, the last 3 window columns. the state must not alias the new state (see the fusion check)
kernel void kernel_ssm_conv_state_prefill_f32(
        constant ggml_metal_kargs_ssm_conv_state_prefill & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        device       char * dst_s,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    const int c  = tgpig.x*ntg.x + tpitg;
    const int t  = tgpig.y;
    const int is = tgpig.z;

    if (c >= args.C) {
        return;
    }

    device const float * s  = (device const float *) (src0 + c*args.nb01 + is*args.nb02);
    device const char  * xc = src1 + c*args.nb11 + is*args.nb12;

    // column j of the concat
    auto col = [&](int j) -> float {
        return j < 3 ? s[j] : *(device const float *) (xc + (j - 3)*args.nb10);
    };

    const float4 v = float4(col(t), col(t + 1), col(t + 2), col(t + 3));

    const float sumf = dot(v, ((device const float4 *) src2)[c]);

    *(device float *) (dst + c*sizeof(float) + t*args.nb1 + is*args.nb2) = sumf/(1.0f + exp(-sumf));

    if (t == args.T - 1) {
        device float * so = (device float *) (dst_s + is*args.nbs1) + 3*c;
        so[0] = col(args.T);
        so[1] = col(args.T + 1);
        so[2] = col(args.T + 2);
    }
}

kernel void kernel_ssm_conv_f32_f32_batched(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    // tgpig.x = row index (ir)
    // tgpig.y = batch of tokens (i2_base / BATCH_SIZE)
    // tgpig.z = sequence index (i3)
    // tpitg.x = thread within batch (0..BATCH_SIZE-1)
    const short BATCH_SIZE = FC_ssm_conv_bs;

    const int64_t ir      = tgpig.x;
    const int64_t i2_base = tgpig.y * BATCH_SIZE;
    const int64_t i3      = tgpig.z;
    const int64_t i2_off  = tpitg.x;
    const int64_t i2      = i2_base + i2_off;

    const int64_t nc  = FC_ssm_conv_nc;  // conv kernel size (typically 4)
    const int64_t n_t = args.ne1;   // number of tokens

    // Bounds check for partial batches at the end
    if (i2 >= n_t) {
        return;
    }

    // Load conv weights (shared across all tokens for this row)
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);

    // Load source for this specific token
    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);

    // Output location for this token
    device float * x = (device float *) ((device char *) dst + ir*args.nb0 + i2*args.nb1 + i3*args.nb2);

    float sumf = 0.0f;
    FOR_UNROLL (int64_t i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

kernel void kernel_ssm_conv_f32_f32_batched_4(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    // tgpig.x = row index (ir)
    // tgpig.y = batch of tokens (i2_base / BATCH_SIZE)
    // tgpig.z = sequence index (i3)
    // tpitg.x = thread within batch (0..BATCH_SIZE-1)
    const short BATCH_SIZE = FC_ssm_conv_bs;

    const int64_t ir      = tgpig.x;
    const int64_t i2_base = tgpig.y * BATCH_SIZE;
    const int64_t i3      = tgpig.z;
    const int64_t i2_off  = tpitg.x;
    const int64_t i2      = i2_base + i2_off;

    const int64_t nc  = FC_ssm_conv_nc;  // conv kernel size (typically 4)
    const int64_t n_t = args.ne1;   // number of tokens

    // Bounds check for partial batches at the end
    if (i2 >= n_t) {
        return;
    }

    // Load conv weights (shared across all tokens for this row)
    device const float4 * c = (device const float4 *) ((device const char *) src1 + ir*args.nb11);

    // Load source for this specific token
    device const float4 * s = (device const float4 *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);

    // Output location for this token
    device float * x = (device float *) ((device char *) dst + ir*args.nb0 + i2*args.nb1 + i3*args.nb2);

    float sumf = 0.0f;
    FOR_UNROLL (int64_t i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

// ref: ggml.c:ggml_compute_forward_ssm_conv_back_sx_f32
kernel void kernel_ssm_conv_back_sx_f32(
        constant ggml_metal_kargs_ssm_conv_back_sx & args,
        device const char * g_in,    // grad_out {d_inner, n_t, n_s}
        device const char * c_in,    // c        {d_conv, d_inner}
        device       char * dst,     // grad_sx  {ncs, d_inner, n_s}
        uint3 tpig[[thread_position_in_grid]]) {
    const int p  = tpig.x;
    const int i1 = tpig.y;
    const int i3 = tpig.z;

    if (p >= args.ncs || i1 >= args.nr || i3 >= args.n_s) {
        return;
    }

    device const float * grad = (device const float *) g_in;
    device const float * c    = (device const float *) c_in;
    device       float * d    = (device       float *) dst;

    float sumf = 0.0f;

    if (args.n_t > 0) {
        const uint64_t grad_base = i1*args.grad_nb0 + i3*args.grad_nb2;
        const uint64_t c_base    = i1*args.c_nb1;

        const int t0 = (p + 1 > args.nc) ? (p + 1 - args.nc) : 0;
        const int t1 = min(args.n_t - 1, p);

        for (int t = t0; t <= t1; ++t) {
            sumf += grad[grad_base + t*args.grad_nb1] * c[c_base + (p - t)];
        }
    }

    d[p*args.dst_nb0 + i1*args.dst_nb1 + i3*args.dst_nb2] = sumf;
}

// ref: ggml.c:ggml_compute_forward_ssm_conv_back_c_f32
kernel void kernel_ssm_conv_back_c_f32(
        constant ggml_metal_kargs_ssm_conv_back_c & args,
        device const char * g_in,    // grad_out {d_inner, n_t, n_s}
        device const char * sx_in,   // sx       {ncs, d_inner, n_s}
        device       char * dst,     // grad_c   {d_conv, d_inner}
        uint3 tpig[[thread_position_in_grid]]) {
    const int i0 = tpig.x;
    const int i1 = tpig.y;

    if (i0 >= args.nc || i1 >= args.nr) {
        return;
    }

    device const float * grad = (device const float *) g_in;
    device const float * sx   = (device const float *) sx_in;
    device       float * d    = (device       float *) dst;

    float sumf = 0.0f;

    for (int i3 = 0; i3 < args.n_s; ++i3) {
        const uint64_t grad_base = i1*args.grad_nb0 + i3*args.grad_nb2;
        const uint64_t sx_base   = i0*args.sx_nb0 + i1*args.sx_nb1 + i3*args.sx_nb2;
        for (int i2 = 0; i2 < args.n_t; ++i2) {
            sumf += grad[grad_base + i2*args.grad_nb1] * sx[sx_base + i2*args.sx_nb0];
        }
    }

    d[i0 + i1*args.dst_nb1] = sumf;
}

// ref: ggml.c:ggml_compute_forward_ssm_scan_f32, Mamba-2 part
// Optimized version: reduces redundant memory loads by having one thread load shared values
// TAIL == false is the whole-sequence / decode path: token_offset folds away at compile time.
template<bool TAIL>
kernel void kernel_ssm_scan_impl(
        constant ggml_metal_kargs_ssm_scan & args,
        device const void * src0,
        device const void * src1,
        device const void * src2,
        device const void * src3,
        device const void * src4,
        device const void * src5,
        device const void * src6,
        device      float * dst,
        threadgroup float * shared [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgptg[[simdgroups_per_threadgroup]],
        uint3    tgpg[[threadgroups_per_grid]]) {
    constexpr short NW = N_SIMDWIDTH;

    // Shared memory layout:
    // [0..sgptg*NW-1]: partial sums for reduction (existing)
    // [sgptg*NW..sgptg*NW+sgptg-1]: pre-computed x_dt values for each token in batch
    // [sgptg*NW+sgptg..sgptg*NW+2*sgptg-1]: pre-computed dA values for each token in batch
    threadgroup float * shared_sums = shared;
    threadgroup float * shared_x_dt = shared + sgptg * NW;
    threadgroup float * shared_dA   = shared + sgptg * NW + sgptg;

    shared_sums[tpitg.x] = 0.0f;

    const int32_t i0 = tpitg.x;
    const int32_t i1 = tgpig.x;
    const int32_t ir = tgpig.y; // current head
    const int32_t i3 = tgpig.z; // current seq

    const int32_t nc  = args.d_state;
    const int32_t nr  = args.d_inner;
    const int32_t nh  = args.n_head;
    const int32_t ng  = args.n_group;
    const int32_t n_t = args.n_seq_tokens;
    const int32_t n_s = args.n_seqs;
    const int32_t K   = args.K;
    const int32_t n_t_total = TAIL ? args.n_seq_tokens_total : n_t;
    const int32_t t_off     = TAIL ? args.token_offset       : 0;

    const int32_t s_off = args.s_off;

    device const int32_t * ids = (device const int32_t *) src6;

    device       float * s_buff  = (device       float *) ((device       char *) dst  + ir*args.nb02 +      i3*args.nb03 + s_off);
    device const float * s0_buff = t_off != 0 ?
        s_buff :
        (device const float *) ((device const char *) src0 + ir*args.nb02 + ids[i3]*args.nb03);

    const int32_t i = i0 + i1*nc;
    const int32_t g = ir / (nh / ng); // repeat_interleave

    float s0 = s0_buff[i];
    float s  = 0.0f;

    device const float * A = (device const float *) ((device const char *) src3 + ir*args.nb31); // {ne30, nh}

    const float A0 = A[i0%args.ne30];

    device const float * x  = (device const float *)((device const char *) src1 + i1*args.nb10 + ir*args.nb11 + t_off*args.nb12 + i3*args.nb13); // {dim, nh, nt, ns}
    device const float * dt = (device const float *)((device const char *) src2 + ir*args.nb20 + t_off*args.nb21 + i3*args.nb22);                 // {nh, nt, ns}
    device const float * B  = (device const float *)((device const char *) src4 + g*args.nb41 + t_off*args.nb42 + i3*args.nb43);                  // {d_state, ng, nt, ns}
    device const float * C  = (device const float *)((device const char *) src5 + g*args.nb51 + t_off*args.nb52 + i3*args.nb53);                  // {d_state, ng, nt, ns}

    device float * y = dst + (i1 + ir*nr + t_off*nh*nr + i3*(n_t_total*nh*nr)); // {dim, nh, nt, ns}

    for (int i2 = 0; i2 < n_t; i2 += sgptg) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pre-compute x_dt and dA for this batch of tokens
        // Only first sgptg threads do the loads and expensive math
        if (i0 < sgptg && i2 + i0 < n_t) {
            // ns12 and ns21 are element strides (nb12/nb10, nb21/nb20)
            device const float * x_t  = x  + i0 * args.ns12;
            device const float * dt_t = dt + i0 * args.ns21;

            const float dt0  = dt_t[0];
            const float dtsp = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
            shared_x_dt[i0] = x_t[0] * dtsp;
            shared_dA[i0]   = dtsp;  // Store dtsp, compute exp(dtsp * A0) per-thread since A0 varies
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < sgptg && i2 + t < n_t; t++) {
            const float x_dt = shared_x_dt[t];
            const float dA   = exp(shared_dA[t] * A0);

            s = (s0 * dA) + (B[i0] * x_dt);

            const float sumf = simd_sum(s * C[i0]);

            if (tiisg == 0) {
                shared_sums[t*NW + sgitg] = sumf;
            }

            // recurse
            s0 = s;

            const int32_t slot = n_t - 1 - (i2 + t);
            if (slot > 0 && slot < K) {
                device float * s_snapshot = (device float *) ((device char *) s_buff + (int64_t) slot*n_s*args.nb03);
                s_snapshot[i] = s;
            }

            B  += args.ns42;
            C  += args.ns52;
        }

        // Advance pointers for next batch
        x  += sgptg * args.ns12;
        dt += sgptg * args.ns21;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sumf = simd_sum(shared_sums[sgitg*NW + tiisg]);

        if (tiisg == 0 && i2 + sgitg < n_t) {
            y[sgitg*nh*nr] = sumf;
        }

        y += sgptg*nh*nr;
    }

    s_buff[i] = s;
}

typedef decltype(kernel_ssm_scan_impl<false>) kernel_ssm_scan_t;

template [[host_name("kernel_ssm_scan_f32")]]      kernel kernel_ssm_scan_t kernel_ssm_scan_impl<false>;
template [[host_name("kernel_ssm_scan_f32_tail")]] kernel kernel_ssm_scan_t kernel_ssm_scan_impl<true>;

// Chunked SSD SSM scan via Metal simdgroup MMatrix Multiply-Accumulate (simdgroup_float8x8) fast path.
// One threadgroup per (head, sequence) and tokens are processed in chunks.
// C*B^T computed in each chunk one time and reused across the head_dim channel tiles.
kernel void kernel_ssm_scan_ssd_mma_f32(
        constant ggml_metal_kargs_ssm_scan & args,
        device const void * src0,
        device const void * src1,
        device const void * src2,
        device const void * src3,
        device const void * src4,
        device const void * src5,
        device const void * src6,
        device      float * dst,
        threadgroup float * shared [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    constexpr short CS  = OP_SSM_SCAN_SSD_CS;
    constexpr short TC  = 8; // Tile Count of each edge in a simdgroup 8x8 tile
    constexpr short HD  = OP_SSM_SCAN_SSD_HD;
    constexpr short NSG = OP_SSM_SCAN_SSD_NSG;

    // acs/exp(acs)/state-decay vectors, dtX[CS][HD], four private SAM row tiles [8][CS],
    // and two 8x8 scratch tiles per simdgroup. Total: 26.75 KiB.
    threadgroup float * shared_acs         = shared;
    threadgroup float * shared_exp_acs     = shared + CS;
    threadgroup float * shared_state_decay = shared + 2*CS;
    threadgroup float * shared_dtx         = shared + 3*CS;
    threadgroup float * shared_sam         = shared + 3*CS + CS*HD;
    threadgroup float * sam_rows    = shared_sam + sgitg*TC*CS;
    threadgroup float * shared_tile = shared_sam + NSG*TC*CS;
    threadgroup float * tile0       = shared_tile + sgitg*2*TC*TC;
    threadgroup float * tile1       = tile0 + TC*TC;

    const int32_t ir = tgpig.y; // current head
    const int32_t i3 = tgpig.z; // current seq

    const int32_t nc  = args.d_state;
    const int32_t nr  = args.d_inner;
    const int32_t nh  = args.n_head;
    const int32_t ng  = args.n_group;
    const int32_t n_t = args.n_seq_tokens;
    const int32_t n_t_total = args.n_seq_tokens_total;
    const int32_t g   = ir / (nh / ng);

    device const int32_t * ids = (device const int32_t *) src6;

    device const float * s0_buff = (device const float *) ((device const char *) src0 + ir*args.nb02 + ids[i3]*args.nb03);
    device       float * s_buff  = (device       float *) ((device       char *) dst  + ir*args.nb02 +      i3*args.nb03 + args.s_off);

    device const float * A  = (device const float *) ((device const char *) src3 + ir*args.nb31);
    device const float * x  = (device const float *) ((device const char *) src1 + ir*args.nb11 + i3*args.nb13);
    device const float * dt = (device const float *) ((device const char *) src2 + ir*args.nb20 + i3*args.nb22);
    device const float * B  = (device const float *) ((device const char *) src4 +  g*args.nb41 + i3*args.nb43);
    device const float * C  = (device const float *) ((device const char *) src5 +  g*args.nb51 + i3*args.nb53);

    device float * y = dst + (ir*nr + i3*(n_t_total*nh*nr));

    for (int32_t t0 = 0; t0 < n_t; t0 += CS) {
        for (int32_t idx = tiitg; idx < CS*HD; idx += NSG*N_SIMDWIDTH) {
            const int32_t t = idx / HD;
            const int32_t c = idx % HD;
            const float dt0  = dt[(t0 + t) * (int32_t) args.ns21];
            const float dtsp = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
            shared_dtx[idx] = x[(t0 + t) * (int32_t) args.ns12 + c] * dtsp;
        }
        if (tiitg < CS) {
            const float dt0  = dt[(t0 + tiitg) * (int32_t) args.ns21];
            const float dtsp = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
            shared_acs[tiitg] = dtsp * A[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg == 0) {
            float acc = 0.0f;
            for (short t = 0; t < CS; ++t) {
                acc += shared_acs[t];
                shared_acs[t] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg < CS) {
            shared_exp_acs[tiitg] = exp(shared_acs[tiitg]);
            shared_state_decay[tiitg] = exp(shared_acs[CS - 1] - shared_acs[tiitg]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float * state = t0 == 0 ? s0_buff : s_buff;

        // Build one 8x64 row tile of SAM per simdgroup, then reuse it across every channel tile.
        for (short ib = sgitg; ib < CS/TC; ib += NSG) {
            for (short jb = 0; jb <= ib; ++jb) {
                simdgroup_float8x8 cb = make_filled_simdgroup_matrix<float, 8>(0.0f);

                for (int32_t k0 = 0; k0 < nc; k0 += TC) {
                    simdgroup_float8x8 mc;
                    simdgroup_float8x8 mb;
                    simdgroup_load(mc, C + (t0 + ib*TC)*(int32_t) args.ns52 + k0, args.ns52);
                    simdgroup_load(mb, B + (t0 + jb*TC)*(int32_t) args.ns42 + k0, args.ns42, 0, true);
                    simdgroup_multiply_accumulate(cb, mc, mb, cb);
                }

                threadgroup float * sam = sam_rows + jb*TC;
                simdgroup_store(cb, sam, CS);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (short e = tiisg; e < TC*TC; e += N_SIMDWIDTH) {
                    const short ri = e / TC;
                    const short rj = e % TC;
                    const short i  = ib*TC + ri;
                    const short j  = jb*TC + rj;
                    sam[ri*CS + rj] = j <= i ?
                        sam[ri*CS + rj] * exp(shared_acs[i] - shared_acs[j]) : 0.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (short ch = 0; ch < HD/TC; ++ch) {
                simdgroup_float8x8 y_diag  = make_filled_simdgroup_matrix<float, 8>(0.0f);
                simdgroup_float8x8 y_inter = make_filled_simdgroup_matrix<float, 8>(0.0f);

                for (short jb = 0; jb <= ib; ++jb) {
                    simdgroup_float8x8 sam;
                    simdgroup_float8x8 mdtx;
                    simdgroup_load(sam,  sam_rows + jb*TC,                   CS);
                    simdgroup_load(mdtx, shared_dtx + jb*TC*HD + ch*TC,     HD);
                    simdgroup_multiply_accumulate(y_diag, sam, mdtx, y_diag);
                }

                for (int32_t k0 = 0; k0 < nc; k0 += TC) {
                    simdgroup_float8x8 mc;
                    simdgroup_float8x8 ms;
                    simdgroup_load(mc, C + (t0 + ib*TC)*(int32_t) args.ns52 + k0, args.ns52);
                    simdgroup_load(ms, state + ch*TC*nc + k0, nc, 0, true);
                    simdgroup_multiply_accumulate(y_inter, mc, ms, y_inter);
                }

                simdgroup_store(y_diag,  tile0, TC);
                simdgroup_store(y_inter, tile1, TC);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (short e = tiisg; e < TC*TC; e += N_SIMDWIDTH) {
                    const short ri = e / TC;
                    const short ci = e % TC;
                    const int32_t token = t0 + ib*TC + ri;
                    y[token*nh*nr + ch*TC + ci] =
                        tile0[e] + shared_exp_acs[ib*TC + ri] * tile1[e];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // All simdgroups must finish reading s_buff before any thread overwrites it.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // Keep the carried-state reduction in token order. Reassociating this particular product
        // with MMA compounds rounding differences at every chunk boundary; CB, y_diag, and C*S
        // remain on the matrix unit.
        const float chunk_decay = exp(shared_acs[CS - 1]);
        for (int32_t idx = tiitg; idx < nc*HD; idx += NSG*N_SIMDWIDTH) {
            const int32_t ci = idx / nc;
            const int32_t si = idx % nc;
            float state_c = 0.0f;
            for (short t = 0; t < CS; ++t) {
                state_c += shared_state_decay[t] *
                    B[(t0 + t)*(int32_t) args.ns42 + si] *
                    shared_dtx[t*HD + ci];
            }
            s_buff[idx] = chunk_decay * state[idx] + state_c;
        }

        // All state tiles must be visible before the next chunk consumes s_buff as S_prev.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

// causal depthwise conv (d_conv = 4) + SiLU with a deferred conv-state commit, see ggml_gdn_conv_deferred.
// one threadgroup per (head of head_dim channels, token, seq), one thread per channel: the conv has no
// sequential dependency, so every token runs in parallel. the leading n_norm heads are L2-normalized with
// a threadgroup reduction. each token stores its own conv input into the history (token 0 also the window).
kernel void kernel_gdn_conv_deferred_f32(
        constant ggml_metal_kargs_gdn_conv_deferred & args,
        device const char * x,
        device const char * w,
        device       char * hist,
        device const char * rec_idx,
        device       char * dst,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int ih  = tgpig.x; // head
    const int ntg = ntg3.x;
    const int C   = args.C;
    const int c   = ih*ntg + tiitg;

    // ragged: one sequence axis, the seq of token tgpig.y is the rec_idx row whose {tok_off, n_tok} (its last two
    // entries) holds it. the seqs come in token order
    int is       = tgpig.z;
    int t        = tgpig.y;
    int n_tokens = args.n_tokens;
    int tok0     = 0;
    if (args.ragged) {
        is = 0;
        for (int s = 0; s < args.n_seqs; ++s) {
            device const int * r = (device const int *) rec_idx + args.n_idx*s;
            if (t < r[args.n_idx - 2] + r[args.n_idx - 1]) {
                is       = s;
                tok0     = r[args.n_idx - 2];
                n_tokens = r[args.n_idx - 1];
                break;
            }
        }
        t -= tok0;
    }

    // tree verify ((n_idx - 2*ragged) > 3): {pending, read_row, write_row, path[K], parents[K]}
    device const int * idx = (device const int *) rec_idx + args.n_idx*is;
    const bool tree    = args.n_idx - 2*args.ragged > 3;
    const int  pending = clamp(idx[0], 0, args.K);

    device const float * h_in  = (device const float *) (hist + (uint64_t) idx[1]*args.nb_h1);
    device       float * h_out = (device       float *) (hist + (uint64_t) idx[2]*args.nb_h1);

    device const char * xs = x + (args.ragged ? (uint64_t) tok0*args.nb_x1 : (uint64_t) is*args.nb_x2) + c*sizeof(float);

    // conv input column i: the window for i < 3, then the new inputs. tap j of token t reads the input 3 - j steps
    // back along its path (a chain: column t + j), past the root into the window from its last column down. window
    // column i is history column pending + i, or in a tree the last 3 of the columns 0, 1, 2, 3 + path[0], ..
    float ci[4];
    for (int j = 0; j < 4; ++j) {
        int e = t;
        if (tree) {
            // a block of more than K tokens is a chain
            const bool par = n_tokens <= args.K;
            for (int s = 0; s < 3 - j; ++s) {
                e = e >= 0 && par ? idx[3 + args.K + e] : e - 1;
            }
        } else {
            e = t + j - 3;
        }
        const int i = e + 3;
        if (i < 3) {
            const int w = pending + i;
            ci[j] = h_in[(tree && w >= 3 ? 3 + idx[3 + (w - 3)] : w)*C + c];
        } else {
            ci[j] = *(device const float *) (xs + (i - 3)*args.nb_x1);
        }
    }

    device const float * wc = (device const float *) w + 4*c;

    float sumf = 0.0f;
    sumf += ci[0]*wc[0];
    sumf += ci[1]*wc[1];
    sumf += ci[2]*wc[2];
    sumf += ci[3]*wc[3];

    float y = sumf/(1.0f + exp(-sumf));

    if (ih < args.n_norm) {
        const float sq = simd_sum(y*y);
        if (tiisg == 0) {
            shmem[sgitg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (short i = 0; i < ntg/32; ++i) {
            tot += shmem[i];
        }
        y *= 1.0f/sqrt(tot + args.eps);
    }

    *(device float *) (dst + (args.ragged ? (uint64_t) (tok0 + t)*args.nb1 : (uint64_t) t*args.nb1 + (uint64_t) is*args.nb2) + c*sizeof(float)) = y;

    // keep the last R + 3 conv input columns, i.e. column i - (n_tokens - R) for i >= n_tokens - R
    const int i0 = n_tokens - min(n_tokens, args.K);
    if (t + 3 >= i0) {
        h_out[(t + 3 - i0)*C + c] = ci[3];
    }
    if (t == 0) {
        for (int i = i0; i < 3; ++i) {
            h_out[(i - i0)*C + c] = ci[i];
        }
    }
}
