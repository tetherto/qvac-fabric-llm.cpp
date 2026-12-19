#include "common.h"

constant bool FC_rope_is_imrope [[function_constant(FC_ROPE + 0)]];
constant bool FC_rope_is_back   [[function_constant(FC_ROPE + 1)]];

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
static void rope_yarn(
    float theta_extrap, float freq_scale, float corr_dims[2], int i0, float ext_factor, float mscale,
    thread float * cos_theta, thread float * sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * log(1.0f / freq_scale);
    }
    *cos_theta = cos(theta) * mscale;
    *sin_theta = sin(theta) * mscale;
    if (FC_rope_is_back) {
        *sin_theta *= -1.0f;
    }
}

// Apparently solving `n_rot = 2pi * x * base^((2 * max_pos_emb) / n_dims)` for x, we get
// `corr_fac(n_rot) = n_dims * log(max_pos_emb / (n_rot * 2pi)) / (2 * log(base))`
static float rope_yarn_corr_factor(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * log(n_ctx_orig / (n_rot * 2 * M_PI_F)) / (2 * log(base));
}

static void rope_yarn_corr_dims(
    int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow, float dims[2]
) {
    // start and end correction dims
    dims[0] = max(0.0f,         floor(rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_fast, freq_base)));
    dims[1] = min(n_dims - 1.0f, ceil(rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_slow, freq_base)));
}

template<typename T>
kernel void kernel_rope_norm(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float theta_base = (float) pos[i2];
    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 >= args.n_offs && i0 < args.n_offs + args.n_dims) {
            const int iw = i0 - args.n_offs; // relative idx
            const int ic = iw/2;

            const float theta = theta_base * pow(args.freq_base, inv_ndims*iw);

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            const float x0 = src[0];
            const float x1 = src[1];

            const float sin_theta_mod = sin_theta * args.sin_sign;

            dst_data[0] = x0*cos_theta - x1*sin_theta_mod;
            dst_data[1] = x0*sin_theta_mod + x1*cos_theta;
        } else {
            if (args.inplace) {
                continue;
            }

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

template<typename T>
kernel void kernel_rope_neox(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float theta_base = (float) pos[i2];
    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 >= args.n_offs && i0 < args.n_offs + args.n_dims) {
            const int iw = i0 - args.n_offs; // relative idx
            const int ic = iw/2;

            const float theta = theta_base * pow(args.freq_base, inv_ndims*iw);

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + (args.n_offs + ic)*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + (args.n_offs + ic)*args.nb0);

            const float x0 = src[0];
            const float x1 = src[args.n_dims/2];

            const float sin_theta_mod = sin_theta * args.sin_sign;

            dst_data[0]             = x0*cos_theta - x1*sin_theta_mod;
            dst_data[args.n_dims/2] = x0*sin_theta_mod + x1*cos_theta;
        } else {
            if (args.inplace) {
                continue;
            }

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

template<typename T>
kernel void kernel_rope_multi(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 >= args.n_offs && i0 < args.n_offs + args.n_dims) {
            const int iw = i0 - args.n_offs; // relative idx
            const int ic = iw/2;

            // mrope theta calculations
            // note: the rest is the same as kernel_rope_neox
            const int sect_dims = args.sect_0 + args.sect_1 + args.sect_2 + args.sect_3;
            const int sec_w01   = args.sect_0 + args.sect_1;               // end of section 1
            const int sec_w012  = args.sect_0 + args.sect_1 + args.sect_2; // end of section 2
            const int sector    = ic % sect_dims;

            float theta_base;
            if (FC_rope_is_imrope) {
                if (sector % 3 == 1 && sector < 3 * args.sect_1) { // h
                    theta_base = (float) pos[i2 + args.ne02 * 1];
                } else if (sector % 3 == 2 && sector < 3 * args.sect_2) { // w
                    theta_base = (float) pos[i2 + args.ne02 * 2];
                } else if (sector % 3 == 0 && sector < 3 * args.sect_0) { // t
                    theta_base = (float) pos[i2 + args.ne02 * 0];
                } else { // e
                    theta_base = (float) pos[i2 + args.ne02 * 3];
                }
            } else {
                if (sector < args.sect_0) {
                    theta_base = (float) pos[i2];
                } else if (sector < sec_w01) {
                    theta_base = (float) pos[i2 + args.ne02 * 1];
                } else if (sector < sec_w012) {
                    theta_base = (float) pos[i2 + args.ne02 * 2];
                } else {
                    theta_base = (float) pos[i2 + args.ne02 * 3];
                }
            }
            // end of mrope

            const float theta = theta_base * pow(args.freq_base, inv_ndims*iw);

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + (args.n_offs + ic)*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + (args.n_offs + ic)*args.nb0);

            const float x0 = src[0];
            const float x1 = src[args.n_dims/2];

            const float sin_theta_mod = sin_theta * args.sin_sign;

            dst_data[0]             = x0*cos_theta - x1*sin_theta_mod;
            dst_data[args.n_dims/2] = x0*sin_theta_mod + x1*cos_theta;
        } else {
            if (args.inplace) {
                continue;
            }

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

template<typename T>
kernel void kernel_rope_vision(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 < 2*args.n_dims) { // different from kernel_rope_multi
            const int ic = i0/2;

            // mrope theta calculations (only support 2 dimensions)
            const int sect_dims = args.sect_0 + args.sect_1;
            const int sector    = ic % sect_dims;

            float p;
            float theta_base;
            if (sector < args.sect_1) {
                p = (float) sector;
                theta_base = (float) pos[i2];
            } else {
                p = (float) sector - args.sect_0;
                theta_base = (float) pos[i2 + args.ne02];
            }

            const float theta = theta_base * pow(args.freq_base, 2.0f * inv_ndims * p);
            // end of mrope

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, i0, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + ic*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + ic*args.nb0);

            const float x0 = src[0];
            const float x1 = src[args.n_dims]; // different from kernel_rope_multi

            const float sin_theta_mod = sin_theta * args.sin_sign;

            dst_data[0]           = x0*cos_theta - x1*sin_theta_mod;
            dst_data[args.n_dims] = x0*sin_theta_mod + x1*cos_theta; // different from kernel_rope_multi
        } else {
            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

// fused RMS_NORM + MUL + ROPE (+ SET_ROWS), e.g. the per-head Q/K norms of Qwen3 and the K-cache write.
// one simdgroup per row (head) of a token: each thread holds up to NP rotation pairs, the sum of squares is a single
// simd_sum, and the normalized, weighted values are rotated in registers. the rows are rotated over their full width
// (n_dims == ne00). with set_rows, token i2 is written as one f16/f32 row at index srci[i2] of dst (the cache)
template<typename T, bool NEOX>
kernel void kernel_rms_norm_rope(
        constant ggml_metal_kargs_norm_rope & args,
        device const char * src0,
        device const char * srcw,
        device const char * src1,
        device const char * src2,
        device const char * srci,
        device       char * dst,
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    constexpr short NP = 4; // rotation pairs per thread: rows up to 2*32*NP = 256 wide

    const int i1 = tgpig.x*ntg.y + sgitg;
    const int i2 = tgpig.y;

    if (i1 >= args.ne01) {
        return;
    }

    const int nh = args.ne00/2;

    device const float * x = (device const float *) (src0 + i2*args.nb02 + i1*args.nb01);
    device const float * w = (device const float *) srcw;

    float a[NP];
    float b[NP];

    float sumsq = 0.0f;

    FOR_UNROLL (short p = 0; p < NP; ++p) {
        const int j = tiisg + N_SIMDWIDTH*p;

        a[p] = 0.0f;
        b[p] = 0.0f;

        if (j < nh) {
            a[p] = NEOX ? x[j]      : x[2*j];
            b[p] = NEOX ? x[j + nh] : x[2*j + 1];

            sumsq += a[p]*a[p] + b[p]*b[p];
        }
    }

    const float scale = 1.0f/sqrt(simd_sum(sumsq)/args.ne00 + args.eps);

    float corr_dims[2];
    rope_yarn_corr_dims(args.ne00, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    const float theta_base = (float) ((device const int32_t *) src1)[i2];
    const float inv_ndims  = -1.f/args.ne00;

    device T * y;
    if (args.set_rows) {
        const int64_t r = args.idx_i32 ? (int64_t) ((device const int32_t *) srci)[i2] : ((device const int64_t *) srci)[i2];
        y = (device T *) (dst + r*args.nb_set) + i1*args.ne00;
    } else {
        y = (device T *) (dst + i2*args.nb2 + i1*args.nb1);
    }

    FOR_UNROLL (short p = 0; p < NP; ++p) {
        const int j = tiisg + N_SIMDWIDTH*p;

        if (j < nh) {
            const int ia = NEOX ? j      : 2*j;
            const int ib = NEOX ? j + nh : 2*j + 1;

            // same order of operations as the unfused norm, mul and rope
            const float x0 = (a[p]*scale)*w[ia];
            const float x1 = (b[p]*scale)*w[ib];

            const int iw = 2*j;

            const float theta       = theta_base * pow(args.freq_base, inv_ndims*iw);
            const float freq_factor = args.src2 ? ((device const float *) src2)[j] : 1.0f;

            float cos_theta;
            float sin_theta;
            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            y[ia] = (T) (x0*cos_theta - x1*sin_theta);
            y[ib] = (T) (x0*sin_theta + x1*cos_theta);
        }
    }
}

// fused RMS_NORM + MUL + multi-section ROPE (MROPE, IMROPE; NEOX ordering) over the first n_dims of each row, as the
// per-head Q/K norms of qwen4exp's attention (64 of 256 dims rotated). one simdgroup per row (head) of a token: lane t
// holds the elements t + 32*p of a row up to 256 wide (a multiple of 32), so the rotation pairs (ic, ic + n_dims/2) of
// NQ = n_dims/64 lanes sit in one thread, and the elements past n_dims are written as normalized and weighted
template<typename T, bool IMROPE, short NQ>
kernel void kernel_rms_norm_rope_multi(
        constant ggml_metal_kargs_norm_rope & args,
        device const char * src0,
        device const char * srcw,
        device const char * src1,
        device const char * src2,
        device const char * srci,
        device       char * dst,
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    constexpr short NE = 8; // elements per thread: rows up to 32*NE = 256 wide

    const int i1 = tgpig.x*ntg.y + sgitg;
    const int i2 = tgpig.y;

    if (i1 >= args.ne01) {
        return;
    }

    const short ne = args.ne00/N_SIMDWIDTH;

    device const float * x = (device const float *) (src0 + i2*args.nb02 + i1*args.nb01);
    device const float * w = (device const float *) srcw;

    float v[NE];

    float sumsq = 0.0f;

    FOR_UNROLL (short p = 0; p < NE; ++p) {
        v[p] = p < ne ? x[tiisg + N_SIMDWIDTH*p] : 0.0f;

        sumsq += v[p]*v[p];
    }

    const float scale = 1.0f/sqrt(simd_sum(sumsq)/args.ne00 + args.eps);

    // same order of operations as the unfused norm and mul
    FOR_UNROLL (short p = 0; p < NE; ++p) {
        if (p < ne) {
            v[p] = (v[p]*scale)*w[tiisg + N_SIMDWIDTH*p];
        }
    }

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float inv_ndims = -1.f/args.n_dims;
    const int   sect_dims = args.sect_0 + args.sect_1 + args.sect_2 + args.sect_3;

    // with a SET_ROWS, row i1 of token i2 goes to the cache row of the token
    device T * y;
    if (args.set_rows) {
        const int64_t r = args.idx_i32 ? (int64_t) ((device const int32_t *) srci)[i2] : ((device const int64_t *) srci)[i2];
        y = (device T *) (dst + r*args.nb_set) + i1*args.ne00;
    } else {
        y = (device T *) (dst + i2*args.nb2 + i1*args.nb1);
    }

    FOR_UNROLL (short q = 0; q < NQ; ++q) {
        const int ic     = tiisg + N_SIMDWIDTH*q;
        const int sector = ic % sect_dims;

        // the position component of this pair, as kernel_rope_multi picks it
        int k;
        if (IMROPE) {
            if (sector % 3 == 1 && sector < 3*args.sect_1) {
                k = 1;
            } else if (sector % 3 == 2 && sector < 3*args.sect_2) {
                k = 2;
            } else if (sector % 3 == 0 && sector < 3*args.sect_0) {
                k = 0;
            } else {
                k = 3;
            }
        } else {
            k = sector < args.sect_0 ? 0 : sector < args.sect_0 + args.sect_1 ? 1 : sector < args.sect_0 + args.sect_1 + args.sect_2 ? 2 : 3;
        }

        const int   iw    = 2*ic;
        const float theta = (float) pos[i2 + args.ne02*k] * pow(args.freq_base, inv_ndims*iw);

        const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

        float cos_theta;
        float sin_theta;
        rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

        const float x0 = v[q];
        const float x1 = v[q + NQ];

        y[ic]                  = (T) (x0*cos_theta - x1*sin_theta);
        y[ic + N_SIMDWIDTH*NQ] = (T) (x0*sin_theta + x1*cos_theta);
    }

    FOR_UNROLL (short p = 2*NQ; p < NE; ++p) {
        if (p < ne) {
            y[tiisg + N_SIMDWIDTH*p] = (T) v[p];
        }
    }
}

// qwen4exp's k-pool indexer upkeep in one kernel: GET_ROWS of a pool's kpool member rows of the f16 key cache, their
// sum (the ADDs of the slices, in member order), RMS_NORM + MUL + multi-section ROPE as kernel_rms_norm_rope_multi, and
// the SET_ROWS of the result into the pool's f16 slot. One simdgroup a pool
template<bool IMROPE, short NQ>
kernel void kernel_kpool_rope_multi(
        constant ggml_metal_kargs_kpool_rope & args,
        device const char * srcg,
        device const char * gidx,
        device const char * srcw,
        device const char * src1,
        device const char * src2,
        device const char * ridx,
        device       char * dst,
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    constexpr short NE = 8; // elements per thread: rows up to 32*NE = 256 wide

    const int i2 = tgpig.x*ntg.y + sgitg;

    if (i2 >= args.n_pool) {
        return;
    }

    const short ne = args.ne00/N_SIMDWIDTH;

    float v[NE];

    for (int m = 0; m < args.kpool; ++m) {
        const int64_t gi = (int64_t) i2*args.kpool + m;
        const int64_t r  = args.g_i32 ? (int64_t) ((device const int32_t *) gidx)[gi] : ((device const int64_t *) gidx)[gi];

        device const half * x = (device const half *) (srcg + r*args.nb_g);

        FOR_UNROLL (short p = 0; p < NE; ++p) {
            const float t = p < ne ? (float) x[tiisg + N_SIMDWIDTH*p] : 0.0f;
            v[p] = m == 0 ? t : v[p] + t;
        }
    }

    float sumsq = 0.0f;
    FOR_UNROLL (short p = 0; p < NE; ++p) {
        sumsq += v[p]*v[p];
    }

    const float scale = 1.0f/sqrt(simd_sum(sumsq)/args.ne00 + args.eps);

    device const float * w = (device const float *) srcw;

    // same order of operations as the unfused norm and mul
    FOR_UNROLL (short p = 0; p < NE; ++p) {
        if (p < ne) {
            v[p] = (v[p]*scale)*w[tiisg + N_SIMDWIDTH*p];
        }
    }

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float inv_ndims = -1.f/args.n_dims;
    const int   sect_dims = args.sect_0 + args.sect_1 + args.sect_2 + args.sect_3;

    const int64_t rr = args.r_i32 ? (int64_t) ((device const int32_t *) ridx)[i2] : ((device const int64_t *) ridx)[i2];

    device half * y = (device half *) (dst + rr*args.nb_set);

    FOR_UNROLL (short q = 0; q < NQ; ++q) {
        const int ic     = tiisg + N_SIMDWIDTH*q;
        const int sector = ic % sect_dims;

        int k;
        if (IMROPE) {
            if (sector % 3 == 1 && sector < 3*args.sect_1) {
                k = 1;
            } else if (sector % 3 == 2 && sector < 3*args.sect_2) {
                k = 2;
            } else if (sector % 3 == 0 && sector < 3*args.sect_0) {
                k = 0;
            } else {
                k = 3;
            }
        } else {
            k = sector < args.sect_0 ? 0 : sector < args.sect_0 + args.sect_1 ? 1 : sector < args.sect_0 + args.sect_1 + args.sect_2 ? 2 : 3;
        }

        const int   iw    = 2*ic;
        const float theta = (float) pos[i2 + args.n_pool*k] * pow(args.freq_base, inv_ndims*iw);

        const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

        float cos_theta;
        float sin_theta;
        rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

        const float x0 = v[q];
        const float x1 = v[q + NQ];

        const float y0 = x0*cos_theta - x1*sin_theta;
        const float y1 = x0*sin_theta + x1*cos_theta;

        y[ic]                  = (half) y0;
        y[ic + N_SIMDWIDTH*NQ] = (half) y1;
    }

    FOR_UNROLL (short p = 2*NQ; p < NE; ++p) {
        if (p < ne) {
            y[tiisg + N_SIMDWIDTH*p] = (half) v[p];
        }
    }
}

typedef decltype(kernel_kpool_rope_multi<true, 1>) kernel_kpool_rope_multi_t;

template [[host_name("kernel_kpool_rope_imrope_q1")]] kernel kernel_kpool_rope_multi_t kernel_kpool_rope_multi<true,  1>;
template [[host_name("kernel_kpool_rope_imrope_q2")]] kernel kernel_kpool_rope_multi_t kernel_kpool_rope_multi<true,  2>;
template [[host_name("kernel_kpool_rope_imrope_q4")]] kernel kernel_kpool_rope_multi_t kernel_kpool_rope_multi<true,  4>;
template [[host_name("kernel_kpool_rope_mrope_q1")]]  kernel kernel_kpool_rope_multi_t kernel_kpool_rope_multi<false, 1>;
template [[host_name("kernel_kpool_rope_mrope_q2")]]  kernel kernel_kpool_rope_multi_t kernel_kpool_rope_multi<false, 2>;
template [[host_name("kernel_kpool_rope_mrope_q4")]]  kernel kernel_kpool_rope_multi_t kernel_kpool_rope_multi<false, 4>;

typedef decltype(kernel_rms_norm_rope<float, true>) kernel_rms_norm_rope_t;
typedef decltype(kernel_rms_norm_rope_multi<float, true, 1>) kernel_rms_norm_rope_multi_t;

template [[host_name("kernel_rms_norm_rope_imrope_q1_f32")]] kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<float, true,  1>;
template [[host_name("kernel_rms_norm_rope_imrope_q2_f32")]] kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<float, true,  2>;
template [[host_name("kernel_rms_norm_rope_imrope_q4_f32")]] kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<float, true,  4>;
template [[host_name("kernel_rms_norm_rope_mrope_q1_f32")]]  kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<float, false, 1>;
template [[host_name("kernel_rms_norm_rope_mrope_q2_f32")]]  kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<float, false, 2>;
template [[host_name("kernel_rms_norm_rope_mrope_q4_f32")]]  kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<float, false, 4>;
template [[host_name("kernel_rms_norm_rope_imrope_q1_f16")]] kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<half,  true,  1>;
template [[host_name("kernel_rms_norm_rope_imrope_q2_f16")]] kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<half,  true,  2>;
template [[host_name("kernel_rms_norm_rope_imrope_q4_f16")]] kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<half,  true,  4>;
template [[host_name("kernel_rms_norm_rope_mrope_q1_f16")]]  kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<half,  false, 1>;
template [[host_name("kernel_rms_norm_rope_mrope_q2_f16")]]  kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<half,  false, 2>;
template [[host_name("kernel_rms_norm_rope_mrope_q4_f16")]]  kernel kernel_rms_norm_rope_multi_t kernel_rms_norm_rope_multi<half,  false, 4>;

template [[host_name("kernel_rms_norm_rope_neox_f32")]] kernel kernel_rms_norm_rope_t kernel_rms_norm_rope<float, true>;
template [[host_name("kernel_rms_norm_rope_neox_f16")]] kernel kernel_rms_norm_rope_t kernel_rms_norm_rope<half,  true>;
template [[host_name("kernel_rms_norm_rope_norm_f32")]] kernel kernel_rms_norm_rope_t kernel_rms_norm_rope<float, false>;
template [[host_name("kernel_rms_norm_rope_norm_f16")]] kernel kernel_rms_norm_rope_t kernel_rms_norm_rope<half,  false>;

typedef decltype(kernel_rope_norm<float>) kernel_rope_norm_t;
typedef decltype(kernel_rope_neox<float>) kernel_rope_neox_t;
typedef decltype(kernel_rope_multi<float>) kernel_rope_multi_t;
typedef decltype(kernel_rope_vision<float>) kernel_rope_vision_t;

template [[host_name("kernel_rope_norm_f32")]] kernel kernel_rope_norm_t kernel_rope_norm<float>;
template [[host_name("kernel_rope_norm_f16")]] kernel kernel_rope_norm_t kernel_rope_norm<half>;

template [[host_name("kernel_rope_neox_f32")]] kernel kernel_rope_neox_t kernel_rope_neox<float>;
template [[host_name("kernel_rope_neox_f16")]] kernel kernel_rope_neox_t kernel_rope_neox<half>;

template [[host_name("kernel_rope_multi_f32")]] kernel kernel_rope_multi_t kernel_rope_multi<float>;
template [[host_name("kernel_rope_multi_f16")]] kernel kernel_rope_multi_t kernel_rope_multi<half>;

template [[host_name("kernel_rope_vision_f32")]] kernel kernel_rope_vision_t kernel_rope_vision<float>;
template [[host_name("kernel_rope_vision_f16")]] kernel kernel_rope_vision_t kernel_rope_vision<half>;

kernel void kernel_rope_flux(
        constant ggml_metal_kargs_rope_flux & args,
        device const char * src0,
        device const char * src1,
        device       float * dst,
        uint tid [[thread_position_in_grid]]) {
    const uint total = (uint) args.d_head * (uint) args.L * (uint) args.N * (uint) args.n_head;
    if (tid >= total) {
        return;
    }

    const int d  = tid % args.d_head;
    const int l  = (tid / args.d_head) % args.L;
    const int bh = tid / (args.d_head * args.L);
    const int h  = bh % args.n_head;
    const int n  = bh / args.n_head;

    const int pair = d / 2;
    const int comp = d % 2;

    device const char * x = src0 + n*args.nb03 + l*args.nb02 + h*args.nb01 + (2*pair)*args.nb00;
    device const char * m = src1 + l*args.pe_nb3 + pair*args.pe_nb2 + comp*args.pe_nb1;

    const float x_even = *(device const float *) x;
    const float x_odd  = *(device const float *) (x + args.nb00);

    dst[tid] = x_even * *(device const float *) m + x_odd * *(device const float *) (m + args.pe_nb0);
}

kernel void kernel_rope_flux_permute(
        constant ggml_metal_kargs_rope_flux & args,
        device const char * src0,
        device       float * dst,
        uint tid [[thread_position_in_grid]]) {
    const uint total = (uint) args.d_head * (uint) args.L * (uint) args.N * (uint) args.n_head;
    if (tid >= total) {
        return;
    }

    const int d  = tid % args.d_head;
    const int l  = (tid / args.d_head) % args.L;
    const int bh = tid / (args.d_head * args.L);
    const int h  = bh % args.n_head;
    const int n  = bh / args.n_head;

    dst[tid] = *(device const float *) (src0 + n*args.nb03 + l*args.nb02 + h*args.nb01 + d*args.nb00);
}
