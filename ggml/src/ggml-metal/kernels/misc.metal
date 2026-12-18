#include "common.h"

kernel void kernel_farthest_point_sample(
        constant ggml_metal_kargs_farthest_point_sample & args,
        device const float * points,
        device int32_t * indices,
        uint batch [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]]) {
    constexpr uint group_size = 128;
    threadgroup float nearest[1024];
    threadgroup float best_distance[group_size];
    threadgroup uint best_point[group_size];
    threadgroup uint best_rank[group_size];
    threadgroup uint selected;
    points += batch * args.points * 3;
    indices += batch * args.samples;

    for (uint i = tid; i < args.points; i += group_size) {
        float3 xyz(points[i * 3], points[i * 3 + 1], points[i * 3 + 2]);
        nearest[i] = dot(xyz, xyz) > args.minimum ? INFINITY : -1.0f;
    }
    if (tid == 0) {
        selected = 0;
        indices[0] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint sample = 1; sample < args.samples; ++sample) {
        const uint base = selected * 3;
        const float3 xyz(points[base], points[base + 1], points[base + 2]);
        float distance = -1.0f;
        uint point = 0;
        uint rank = args.points * 512;
        for (uint i = tid; i < args.points; i += group_size) {
            if (nearest[i] < 0.0f) {
                continue;
            }
            const float3 diff = float3(points[i * 3], points[i * 3 + 1], points[i * 3 + 2]) - xyz;
            const float candidate = min(nearest[i], dot(diff, diff));
            nearest[i] = candidate;
            const uint candidate_rank = (reverse_bits(i % args.lanes) >> 23) * args.points + i;
            if (candidate > distance || (candidate == distance && candidate_rank < rank)) {
                distance = candidate;
                point = i;
                rank = candidate_rank;
            }
        }
        best_distance[tid] = distance;
        best_point[tid] = point;
        best_rank[tid] = rank;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint width = group_size / 2; width > 0; width /= 2) {
            if (tid < width) {
                const uint other = tid + width;
                if (best_distance[other] > best_distance[tid] ||
                    (best_distance[other] == best_distance[tid] && best_rank[other] < best_rank[tid])) {
                    best_distance[tid] = best_distance[other];
                    best_point[tid] = best_point[other];
                    best_rank[tid] = best_rank[other];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            selected = best_point[0];
            indices[sample] = int32_t(selected);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// GGML_OP_ARGMAX returns the index the CPU's ggml_vec_argmax_f32 returns: equal maxima keep the last index, -0.0 equals
// +0.0, and a NaN restarts the running maximum. the values compare as order keys (unsigned integers), which do not depend
// on the fast-math float compares; ARGMAX_KEY_NAN marks a range that holds a NaN, and such a row is scanned in order by one
// thread (the CPU loop)
constant uint ARGMAX_KEY_NONE = 0u;          // below the key of every value
constant uint ARGMAX_KEY_NAN  = 0xFFFFFFFFu; // above the key of every value that is not NaN

static inline bool argmax_is_nan(float v) {
    return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

static inline uint argmax_key(float v) {
    uint b = as_type<uint>(v);
    b = b == 0x80000000u ? 0u : b;
    return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}

// the CPU loop over a row
static int32_t argmax_in_order(device const float * x, int n) {
    uint    kmax    = ARGMAX_KEY_NONE;
    int32_t acol    = 0;
    bool    restart = false;
    for (int i = 0; i < n; ++i) {
        const float v = x[i];
        if (argmax_is_nan(v)) {
            restart = true;
        } else if (restart || argmax_key(v) >= kmax) {
            kmax    = argmax_key(v);
            acol    = i;
            restart = false;
        }
    }
    return acol;
}

// the last maximum of the values i0, i0 + step, .. below i1 (key ARGMAX_KEY_NAN if one is NaN)
static inline void argmax_scan(device const float * x, int i0, int i1, int step, thread uint & kmax, thread int32_t & larg) {
    kmax = ARGMAX_KEY_NONE;
    larg = -1;
    bool nan = false;
    for (int i = i0; i < i1; i += step) {
        const float v = x[i];
        if (argmax_is_nan(v)) {
            nan = true;
        } else if (argmax_key(v) >= kmax) {
            kmax = argmax_key(v);
            larg = i;
        }
    }
    if (nan) {
        kmax = ARGMAX_KEY_NAN;
    }
}

// the threadgroup's maximum key and, among the threads that hold it, the largest index; valid in every thread.
// shmem: N_SIMDWIDTH keys and N_SIMDWIDTH indices
static inline void argmax_reduce(
        thread uint & kmax, thread int32_t & larg, threadgroup char * shmem, uint ntg, ushort sgitg, ushort tiisg) {
    uint    k = simd_max(kmax);
    int32_t a = simd_max(select(-1, larg, kmax == k));

    if (ntg > N_SIMDWIDTH) {
        threadgroup uint    * shared_key = (threadgroup uint    *) shmem;
        threadgroup int32_t * shared_arg = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

        if (sgitg == 0) {
            shared_key[tiisg] = ARGMAX_KEY_NONE;
            shared_arg[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_key[sgitg] = k;
            shared_arg[sgitg] = a;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint    ks = shared_key[tiisg];
        const int32_t as = shared_arg[tiisg];

        k = simd_max(ks);
        a = simd_max(select(-1, as, ks == k));
    }

    kmax = k;
    larg = a;
}

kernel void kernel_argmax_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint  tgpig[[threadgroup_position_in_grid]],
        uint  tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint    ntg[[threads_per_threadgroup]]) {
    device const float * x_row = (device const float *) ((device const char *) src0 + tgpig * args.nb01);

    uint    kmax;
    int32_t larg;
    argmax_scan(x_row, tpitg, args.ne00, ntg, kmax, larg);
    argmax_reduce(kmax, larg, shmem, ntg, sgitg, tiisg);

    if (tpitg == 0) {
        device int32_t * dst_i32 = (device int32_t *) dst;
        dst_i32[tgpig] = kmax == ARGMAX_KEY_NAN ? argmax_in_order(x_row, args.ne00) : larg;
    }
}

// the key and the index of the last maximum of each part of a row (tmp: npart*ne01 keys, then as many indices)
kernel void kernel_argmax_part_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * tmp,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row  = tgpig.y;
    const int part = tgpig.x;
    const int ne00 = (int) args.ne00;
    const int npart = (int) args.npart;
    const int chunk = (ne00 + npart - 1) / npart;
    const int start = part * chunk;
    const int end   = min(start + chunk, ne00);

    device const float * x_row = (device const float *) ((device const char *) src0 + row * args.nb01);

    uint    kmax;
    int32_t larg;
    argmax_scan(x_row, start + tpitg.x, end, ntg.x, kmax, larg);
    argmax_reduce(kmax, larg, shmem, ntg.x, sgitg, tiisg);

    if (tpitg.x == 0) {
        device uint    * tmp_key = (device uint    *) tmp;
        device int32_t * tmp_arg = (device int32_t *) tmp + npart * (int) args.ne01;

        tmp_key[row*npart + part] = kmax;
        tmp_arg[row*npart + part] = larg;
    }
}

// the parts of a row: the largest key, the last part on equal keys (its index is the largest); a part with a NaN sends
// the row to the in-order scan
kernel void kernel_argmax_final_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * tmp,
        device         char * dst,
        device   const char * src0,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row = tgpig.x;
    const int npart = (int) args.npart;

    device const uint    * tmp_key = (device const uint    *) tmp;
    device const int32_t * tmp_arg = (device const int32_t *) tmp + npart * (int) args.ne01;

    uint    kmax = ARGMAX_KEY_NONE;
    int32_t larg = -1;

    for (int i = tpitg.x; i < npart; i += ntg.x) {
        // an empty part (key ARGMAX_KEY_NONE, index -1) is below every part that has a value
        const uint k = tmp_key[row*npart + i];
        if (k >= kmax) {
            kmax = k;
            larg = tmp_arg[row*npart + i];
        }
    }

    argmax_reduce(kmax, larg, shmem, ntg.x, sgitg, tiisg);

    if (tpitg.x == 0) {
        device const float * x_row = (device const float *) (src0 + row * args.nb01);
        ((device int32_t *) dst)[row] = kmax == ARGMAX_KEY_NAN ? argmax_in_order(x_row, (int) args.ne00) : larg;
    }
}

kernel void kernel_diag_f32(
        constant ggml_metal_kargs_diag & args,
        device   const char * src0,
        device         char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;

    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *)(src0 +                i2*args.nb02 + i3*args.nb03);
    device       float * dst_ptr  = (device       float *)(dst  + i1*args.nb01 + i2*args.nb2  + i3*args.nb3);

    for (int i0 = tiitg; i0 < args.ne0; i0 += NW) {
        dst_ptr[i0] = i0 == i1 ? src0_ptr[i0] : 0.0f;
    }
}

kernel void kernel_roll_f32(
    constant ggml_metal_kargs_roll & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *) src0;
    device       float * dst_ptr  = (device       float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        // apply shifts and wrap around
        int64_t i00 = i0 - args.s0;
        int64_t i01 = i1 - args.s1;
        int64_t i02 = i2 - args.s2;
        int64_t i03 = i3 - args.s3;

        if (i00 < 0) { i00 += args.ne00; } else if (i00 >= args.ne00) { i00 -= args.ne00; }
        if (i01 < 0) { i01 += args.ne01; } else if (i01 >= args.ne01) { i01 -= args.ne01; }
        if (i02 < 0) { i02 += args.ne02; } else if (i02 >= args.ne02) { i02 -= args.ne02; }
        if (i03 < 0) { i03 += args.ne03; } else if (i03 >= args.ne03) { i03 -= args.ne03; }

        int64_t src_idx = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00 + i00;
        int64_t dst_idx = i3 *args.ne2 *args.ne1 *args.ne0  + i2 *args.ne1 *args.ne0  + i1 *args.ne0  + i0;

        dst_ptr[dst_idx] = src0_ptr[src_idx];
    }
}

constant bool FC_pad_circular [[function_constant(FC_PAD + 0)]];

// circular means on a torus, so the coordinates wrap around
static inline int32_t wrap_around(int32_t coord, int32_t size) {
    return (coord + size) % size;
}

kernel void kernel_pad_f32(
    constant ggml_metal_kargs_pad & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {
    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t k0 = tgpig.x/args.ne1;
    const int32_t i1 = tgpig.x - k0*args.ne1;

    const int32_t ne00 = args.ne00;
    const int32_t ne01 = args.ne01;
    const int32_t ne02 = args.ne02;
    const int32_t ne03 = args.ne03;

    int32_t i01 = i1 - args.lp1;
    int32_t i02 = i2 - args.lp2;
    int32_t i03 = i3 - args.lp3;

    if (FC_pad_circular) {
        i01 = wrap_around(i01, ne01);
        i02 = wrap_around(i02, ne02);
        i03 = wrap_around(i03, ne03);
    }

    device float * dst_ptr = (device float *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1);

    // the row lies in the padded region, so no source row backs it
    if (i01 < 0 || i01 >= ne01 ||
        i02 < 0 || i02 >= ne02 ||
        i03 < 0 || i03 >= ne03) {
        for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
            const int32_t i0 = k0*1024 + tpitg.x + l0;
            if (i0 >= args.ne0) {
                break;
            }

            dst_ptr[i0] = 0.0f;
        }

        return;
    }

    device const char * src0_row = src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01;

    for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
        const int32_t i0 = k0*1024 + tpitg.x + l0;
        if (i0 >= args.ne0) {
            break;
        }

        int32_t i00 = i0 - args.lp0;

        if (FC_pad_circular) {
            i00 = wrap_around(i00, ne00);
        }

        dst_ptr[i0] = i00 >= 0 && i00 < ne00 ? *((device const float *) (src0_row + i00*args.nb00)) : 0.0f;
    }
}

// TODO: this is slow - optimize
kernel void kernel_pad_reflect_1d_f32(
    constant   ggml_metal_kargs_pad_reflect_1d & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3  tgpg[[threadgroups_per_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    const int64_t i03 = i3;
    const int64_t i02 = i2;
    const int64_t i01 = i1;

    device const float * src0_ptr = (device const float *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       float * dst_ptr  = (device       float *) (dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1);

    if (i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
        for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
            if (i0 < args.p0) {
                dst_ptr[i0] = src0_ptr[args.p0 - i0];
            } else if (i0 < args.ne0 - args.p1) {
                dst_ptr[i0] = src0_ptr[i0 - args.p0];
            } else {
                dst_ptr[i0] = src0_ptr[(args.ne0 - args.p1 - args.p0) - (args.p1 + 1 - (args.ne0 - i0)) - 1];
            }
        }
    }
}

kernel void kernel_arange_f32(
    constant   ggml_metal_kargs_arange & args,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    device float * dst_ptr = (device float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_ptr[i0] = args.start + args.step * i0;
    }
}

kernel void kernel_timestep_embedding_f32(
    constant  ggml_metal_kargs_timestep_embedding & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    int i = tgpig.x;
    device float * embed_data = (device float *)(dst + i*args.nb1);

    int half_ = args.dim / 2;
    for (int j = tpitg.x; j < half_; j += ntg.x) {
        float timestep = ((device float *)src0)[i];
        float freq = (float)exp(-log((float)args.max_period) * j / half_);
        float arg = timestep * freq;
        embed_data[j        ] = cos(arg);
        embed_data[j + half_] = sin(arg);
    }

    if (args.dim % 2 != 0 && tpitg.x == 0) {
        embed_data[2 * half_] = 0.f;
    }
}

kernel void kernel_opt_step_adamw_f32(
        constant    ggml_metal_kargs_opt_step_adamw & args,
        device       float * x,
        device const float * g,
        device       float * g_m,
        device       float * g_v,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    const float alpha  = pars[0];
    const float beta1  = pars[1];
    const float beta2  = pars[2];
    const float eps    = pars[3];
    const float wd     = pars[4];
    const float beta1h = pars[5];
    const float beta2h = pars[6];

    const float gi = g[gid];
    const float gmi = g_m[gid] * beta1 +      gi * (1.0f - beta1);
    const float gvi = g_v[gid] * beta2 + gi * gi * (1.0f - beta2);

    g_m[gid] = gmi;
    g_v[gid] = gvi;

    const float mh =      gmi * beta1h;
    const float vh = sqrt(gvi * beta2h) + eps;

    x[gid] = x[gid] * (1.0f - alpha * wd) - alpha * mh / vh;
}

kernel void kernel_opt_step_sgd_f32(
        constant    ggml_metal_kargs_opt_step_sgd & args,
        device       float * x,
        device const float * g,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    x[gid] = x[gid] * (1.0f - pars[0] * pars[1]) - pars[0] * g[gid];
}

template<typename T>
kernel void kernel_memset(
        constant ggml_metal_kargs_memset & args,
        device T * dst,
        uint tpig[[thread_position_in_grid]]) {
    dst[tpig] = args.val;
}

typedef decltype(kernel_memset<int64_t>) kernel_memset_t;

template [[host_name("kernel_memset_i64")]] kernel kernel_memset_t kernel_memset<int64_t>;

constant short FC_count_equal_nsg [[function_constant(FC_COUNT_EQUAL + 0)]];

template<typename T>
kernel void kernel_count_equal(
        constant ggml_metal_kargs_count_equal & args,
        device   const char * src0,
        device   const char * src1,
        device   atomic_int * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const short NSG = FC_count_equal_nsg;

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    if (i3 >= args.ne03 || i2 >= args.ne02 || i1 >= args.ne01) {
        return;
    }

    int sum = 0;

    device const char * base0 = src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03;
    device const char * base1 = src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13;

    for (int64_t i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        const T v0 = *(device const T *)(base0 + i0*args.nb00);
        const T v1 = *(device const T *)(base1 + i0*args.nb10);
        sum += (v0 == v1);
    }

    sum = simd_sum(sum);

    if (tiisg == 0) {
        shmem_i32[sgitg] = sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = 0.0f;
        if (tpitg.x < NSG) {
            v = shmem_i32[tpitg.x];
        }

        float total = simd_sum(v);
        if (tpitg.x == 0) {
            atomic_fetch_add_explicit(dst, (int32_t) total, memory_order_relaxed);
        }
    }
}

typedef decltype(kernel_count_equal<int32_t>) kernel_count_equal_t;

template [[host_name("kernel_count_equal_i32")]] kernel kernel_count_equal_t kernel_count_equal<int32_t>;

// DFlash2 drafter dynamic short conv of kernel 2, per block of tokens (build_dflash2_conv): for channel c of token t,
//   dst = (coef[t][0][c/gs] + base[0][c]) * x[t][c] + (coef[t][1][c/gs] + base[1][c]) * x[t-1][c]
// where the second term is zero for the first token of a block. one thread per 4 channels of a token
kernel void kernel_dflash2_conv_f32(
        constant ggml_metal_kargs_dflash2_conv & args,
        device const char * x,
        device const char * coef,
        device const char * base,
        device       char * dst,
        device const char * res,
        uint3   tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort3 ntg   [[threads_per_threadgroup]]) {
    const int t  = tgpig.y;
    const int c4 = tgpig.x*ntg.x + tpitg.x;
    if (4*c4 >= args.ne0) {
        return;
    }

    const int g = (4*c4)/args.gs;

    device const float * ct = (device const float *) (coef + (uint64_t) t*args.nbc2);
    const float4 w0 = ct[g] + ((device const float4 *) base)[c4];
    const float4 x0 = ((device const float4 *) (x + (uint64_t) t*args.nbx1))[c4];

    float4 r = x0*w0;
    if (t % args.block != 0) {
        const float4 w1 = ((device const float *) ((device const char *) ct + args.nbc1))[g] + ((device const float4 *) (base + args.nbb1))[c4];
        const float4 x1 = ((device const float4 *) (x + (uint64_t) (t - 1)*args.nbx1))[c4];
        r = r + x1*w1;
    }
    // GGML_METAL_FUSION_DFLASH2_CONV_ADD: plus the residual, conv + res as the ADD computes it
    if (args.nbr1 != 0) {
        r = r + ((device const float4 *) (res + (uint64_t) t*args.nbr1))[c4];
    }

    ((device float4 *) (dst + (uint64_t) t*args.nbd1))[c4] = r;
}

// the conv above plus the residual, then the RMS_NORM + MUL of that sum (GGML_METAL_FUSION_DFLASH2_CONV_NORM): one
// threadgroup per token, writing the sum to dst and its norm times the weight w to dst_n
kernel void kernel_dflash2_conv_norm_f32(
        constant ggml_metal_kargs_dflash2_conv & args,
        device const char * x,
        device const char * coef,
        device const char * base,
        device       char * dst,
        device const char * res,
        device const char * w,
        device       char * dst_n,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3   tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort  sgitg [[simdgroup_index_in_threadgroup]],
        ushort  tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg   [[threads_per_threadgroup]]) {
    const int t  = tgpig.y;
    const int n4 = args.ne0/4;

    if (sgitg == 0) {
        shmem[tiisg] = 0.0f;
    }

    device const float * ct = (device const float *) (coef + (uint64_t) t*args.nbc2);
    device       float4 * d = (device float4 *) (dst + (uint64_t) t*args.nbd1);

    float sumf = 0.0f;
    for (int c4 = tpitg.x; c4 < n4; c4 += ntg.x) {
        const int g = (4*c4)/args.gs;

        const float4 w0 = ct[g] + ((device const float4 *) base)[c4];
        const float4 x0 = ((device const float4 *) (x + (uint64_t) t*args.nbx1))[c4];

        float4 r = x0*w0;
        if (t % args.block != 0) {
            const float4 w1 = ((device const float *) ((device const char *) ct + args.nbc1))[g] + ((device const float4 *) (base + args.nbb1))[c4];
            const float4 x1 = ((device const float4 *) (x + (uint64_t) (t - 1)*args.nbx1))[c4];
            r = r + x1*w1;
        }
        r = r + ((device const float4 *) (res + (uint64_t) t*args.nbr1))[c4];

        d[c4] = r;
        sumf += dot(r, r);
    }

    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = simd_sum(shmem[tiisg]);

    const float scale = 1.0f/sqrt(sumf/args.ne0 + args.eps);

    device float4 * dn = (device float4 *) (dst_n + (uint64_t) t*args.nbn1);
    for (int c4 = tpitg.x; c4 < n4; c4 += ntg.x) {
        dn[c4] = (d[c4]*scale)*((device const float4 *) w)[c4];
    }
}

template <typename T>
kernel void kernel_snake(
        constant ggml_metal_kargs_snake & args,
        device const T     * x,
        device const float * a,
        device const float * inv_b,
        device       T     * dst,
        uint         tgpig [[threadgroup_position_in_grid]],
        uint         tpitg [[thread_position_in_threadgroup]],
        uint         ntg   [[threads_per_threadgroup]]) {

    const uint64_t idx = (uint64_t) tgpig * ntg + tpitg;
    if (idx >= (uint64_t) args.ne) {
        return;
    }

    const uint64_t c  = idx / (uint64_t) args.T;  // x is [T, C], a / inv_b collapse to [1, C]
    const float xi = float(x[idx]);
    const float si = sin(a[c] * xi);
    dst[idx] = T(xi + si * si * inv_b[c]);
}

template [[host_name("kernel_snake_f32")]]  kernel void kernel_snake<float>(constant ggml_metal_kargs_snake &, device const float *, device const float *, device const float *, device float *, uint, uint, uint);
template [[host_name("kernel_snake_f16")]]  kernel void kernel_snake<half>(constant ggml_metal_kargs_snake &, device const half *, device const float *, device const float *, device half *, uint, uint, uint);
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_snake_bf16")]] kernel void kernel_snake<bfloat>(constant ggml_metal_kargs_snake &, device const bfloat *, device const float *, device const float *, device bfloat *, uint, uint, uint);
#endif

template<int N, typename src_t>
kernel void kernel_fwht(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        device const float * signs,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NW;

    const float scale = 1.0f / sqrt((float) N);

    const int sg_per_tg = ntg.x / NW;
    const int64_t r = tgpig.x * sg_per_tg + sgitg;
    if (r >= args.nrows) {
        return;
    }
    signs += args.n_blk > 0 ? (r % args.n_blk) * N : 0;


    src += r * N;
    dst += r * N;

    const int lane = tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        const float s = args.n_blk > 0 ? signs[i*NW + lane] : 1.0f;
        reg[i] = float(src[i*NW + lane])*s*scale;
    }
    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = val2 - val + 2*((lane & i) == 0)*val;
        }
    }

    for (int i = NW; i < N; i *= 2) {
        const int step = i / NW;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NW + lane] = reg[i];
    }
}

// in-register FWHT of an N-block spread over NT threads (NE = N/NT values each, element i*NT + tid)
template<int N, int NT>
static inline void fwht_tg_butterfly(thread float * reg, threadgroup float * shmem, int tid) {
    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NT;

    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
    }

    for (int i = NW; i < NT; i *= 2) {
        for (int j = 0; j < NE; j++) {
            shmem[j*NT + tid] = reg[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = shmem[j*NT + (tid ^ i)];
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = NT; i < N; i *= 2) {
        const int step = i / NT;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

// Wide blocks: one row per threadgroup instead of per simdgroup, so each thread keeps
// N/NT values rather than N/32. Butterflies below the simdgroup width still shuffle;
// those up to NT go through threadgroup memory; the rest stay in registers.
// TODO: try avoiding branch https://github.com/ggml-org/llama.cpp/pull/29094#discussion_r4049563223
// TODO: try to unroll loops
template<int N, int NT, typename src_t>
kernel void kernel_fwht_tg(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        device const float * signs,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NT;

    threadgroup float shmem[N];

    const float scale = 1.0f / sqrt((float) N);

    const int64_t r = tgpig.x;
    if (r >= args.nrows) {
        return;
    }
    signs += args.n_blk > 0 ? (r % args.n_blk) * N : 0;


    src += r * N;
    dst += r * N;

    const int tid = sgitg * NW + tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        const float s = args.n_blk > 0 ? signs[i*NT + tid] : 1.0f;
        reg[i] = float(src[i*NT + tid])*s*scale;
    }

    fwht_tg_butterfly<N, NT>(reg, shmem, tid);

    for (int i = 0; i < NE; i++) {
        dst[i*NT + tid] = reg[i];
    }
}

// RMS_NORM + MUL (weight) + signed FWHT: one threadgroup per FWHT block of a row; each recomputes the row sum, so a
// single decode row still spreads over n_blk threadgroups
template<int N, int NT>
kernel void kernel_rms_norm_mul_fwht(
        constant ggml_metal_kargs_rms_norm_fwht & args,
        device const float * src,
        device const float * weight,
        device const float * signs,
        device       float * dst,
        device       float * dst_norm,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {

    constexpr int NW  = N_SIMDWIDTH;
    constexpr int NE  = N / NT;
    constexpr int NSG = NT / NW;

    threadgroup float shmem[N];

    const int64_t r = tgpig.x / args.n_blk;
    const int     b = tgpig.x % args.n_blk;

    const int tid = sgitg * NW + tiisg;

    device const float * x = src + r*args.ne00;

    // float4 loads keep the per-thread chain of dependent loads short (ne00 is a multiple of N; the fusion check aligns rows)
    device const float4 * x4 = (device const float4 *) x;

    float sumf = 0.0f;
    for (int i = tid; i < args.ne00/4; i += NT) {
        sumf += dot(x4[i], x4[i]);
    }
    sumf = simd_sum(sumf);

    if (tiisg == 0) {
        shmem[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = simd_sum(tiisg < NSG ? shmem[tiisg] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float rms   = 1.0f/sqrt(sumf/args.ne00 + args.eps);
    const float scale = 1.0f/sqrt((float) N);

    const int64_t offs = r*args.ne00 + b*N;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        const int j = b*N + i*NT + tid;
        const float y = (x[j]*rms)*weight[j];
        if (args.write_norm) {
            dst_norm[offs + i*NT + tid] = y;
        }
        reg[i] = y*signs[j]*scale;
    }

    fwht_tg_butterfly<N, NT>(reg, shmem, tid);

    for (int i = 0; i < NE; i++) {
        dst[offs + i*NT + tid] = reg[i];
    }
}

// element f of a contiguous CONT output: the f-th element of the CONT source view in its own shape
static inline float fwht_gather_load(constant ggml_metal_kargs_fwht_gather & args, device const char * src, int f) {
    const int i0 = f % args.ne0;
    const int i1 = (f / args.ne0) % args.ne1;
    const int i2 = (f / args.ne0 / args.ne1) % args.ne2;
    const int i3 =  f / args.ne0 / args.ne1 / args.ne2;

    return *(device const float *) (src + i0*args.nb0 + i1*args.nb1 + i2*args.nb2 + i3*args.nb3);
}

// CONT + signed FWHT: kernel_fwht_tg with its input loaded through the CONT source view instead of the CONT output
template<int N, int NT>
kernel void kernel_fwht_gather(
        constant ggml_metal_kargs_fwht_gather & args,
        device const char  * src,
        device       float * dst,
        device const float * signs,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NT;

    threadgroup float shmem[N];

    const float scale = 1.0f / sqrt((float) N);

    const int r   = tgpig.x;
    const int tid = sgitg * NW + tiisg;

    signs += (r % args.n_blk) * N;
    dst   += r * N;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = fwht_gather_load(args, src, r*N + i*NT + tid)*signs[i*NT + tid]*scale;
    }

    fwht_tg_butterfly<N, NT>(reg, shmem, tid);

    for (int i = 0; i < NE; i++) {
        dst[i*NT + tid] = reg[i];
    }
}

typedef decltype(kernel_fwht_gather<1024, GGML_METAL_FWHT_TG_NT>) kernel_fwht_gather_t;

template [[host_name("kernel_fwht_gather_f32_512")]]        kernel kernel_fwht_gather_t kernel_fwht_gather<512,  GGML_METAL_FWHT_TG_NT>;
template [[host_name("kernel_fwht_gather_f32_1024")]]       kernel kernel_fwht_gather_t kernel_fwht_gather<1024, GGML_METAL_FWHT_TG_NT>;
template [[host_name("kernel_fwht_gather_f32_2048")]]       kernel kernel_fwht_gather_t kernel_fwht_gather<2048, GGML_METAL_FWHT_TG_NT>;
template [[host_name("kernel_fwht_gather_f32_4096")]]       kernel kernel_fwht_gather_t kernel_fwht_gather<4096, GGML_METAL_FWHT_TG_NT>;
template [[host_name("kernel_fwht_gather_f32_8192")]]       kernel kernel_fwht_gather_t kernel_fwht_gather<8192, GGML_METAL_FWHT_TG_NT>;
template [[host_name("kernel_fwht_gather_f32_512_nt128")]]  kernel kernel_fwht_gather_t kernel_fwht_gather<512,  GGML_METAL_FWHT_TG_NT_FALLBACK>;
template [[host_name("kernel_fwht_gather_f32_1024_nt128")]] kernel kernel_fwht_gather_t kernel_fwht_gather<1024, GGML_METAL_FWHT_TG_NT_FALLBACK>;
template [[host_name("kernel_fwht_gather_f32_2048_nt128")]] kernel kernel_fwht_gather_t kernel_fwht_gather<2048, GGML_METAL_FWHT_TG_NT_FALLBACK>;
template [[host_name("kernel_fwht_gather_f32_4096_nt128")]] kernel kernel_fwht_gather_t kernel_fwht_gather<4096, GGML_METAL_FWHT_TG_NT_FALLBACK>;
template [[host_name("kernel_fwht_gather_f32_8192_nt128")]] kernel kernel_fwht_gather_t kernel_fwht_gather<8192, GGML_METAL_FWHT_TG_NT_FALLBACK>;

typedef decltype(kernel_rms_norm_mul_fwht<1024, GGML_METAL_FWHT_TG_NT>) kernel_rms_norm_mul_fwht_t;

template [[host_name("kernel_rms_norm_mul_fwht_f32_512")]]        kernel kernel_rms_norm_mul_fwht_t kernel_rms_norm_mul_fwht<512,  GGML_METAL_FWHT_TG_NT>;
template [[host_name("kernel_rms_norm_mul_fwht_f32_1024")]]       kernel kernel_rms_norm_mul_fwht_t kernel_rms_norm_mul_fwht<1024, GGML_METAL_FWHT_TG_NT>;
template [[host_name("kernel_rms_norm_mul_fwht_f32_2048")]]       kernel kernel_rms_norm_mul_fwht_t kernel_rms_norm_mul_fwht<2048, GGML_METAL_FWHT_TG_NT>;
template [[host_name("kernel_rms_norm_mul_fwht_f32_4096")]]       kernel kernel_rms_norm_mul_fwht_t kernel_rms_norm_mul_fwht<4096, GGML_METAL_FWHT_TG_NT>;
template [[host_name("kernel_rms_norm_mul_fwht_f32_8192")]]       kernel kernel_rms_norm_mul_fwht_t kernel_rms_norm_mul_fwht<8192, GGML_METAL_FWHT_TG_NT>;
template [[host_name("kernel_rms_norm_mul_fwht_f32_512_nt128")]]  kernel kernel_rms_norm_mul_fwht_t kernel_rms_norm_mul_fwht<512,  GGML_METAL_FWHT_TG_NT_FALLBACK>;
template [[host_name("kernel_rms_norm_mul_fwht_f32_1024_nt128")]] kernel kernel_rms_norm_mul_fwht_t kernel_rms_norm_mul_fwht<1024, GGML_METAL_FWHT_TG_NT_FALLBACK>;
template [[host_name("kernel_rms_norm_mul_fwht_f32_2048_nt128")]] kernel kernel_rms_norm_mul_fwht_t kernel_rms_norm_mul_fwht<2048, GGML_METAL_FWHT_TG_NT_FALLBACK>;
template [[host_name("kernel_rms_norm_mul_fwht_f32_4096_nt128")]] kernel kernel_rms_norm_mul_fwht_t kernel_rms_norm_mul_fwht<4096, GGML_METAL_FWHT_TG_NT_FALLBACK>;
template [[host_name("kernel_rms_norm_mul_fwht_f32_8192_nt128")]] kernel kernel_rms_norm_mul_fwht_t kernel_rms_norm_mul_fwht<8192, GGML_METAL_FWHT_TG_NT_FALLBACK>;

typedef decltype(kernel_fwht<64, float>) kernel_fwht_f32_t;
typedef decltype(kernel_fwht<64, half>)  kernel_fwht_f16_t;

template [[host_name("kernel_fwht_f32_64")]]         kernel kernel_fwht_f32_t kernel_fwht<64,   float>;
template [[host_name("kernel_fwht_f32_128")]]        kernel kernel_fwht_f32_t kernel_fwht<128,  float>;
template [[host_name("kernel_fwht_f32_256")]]        kernel kernel_fwht_f32_t kernel_fwht<256,  float>;
template [[host_name("kernel_fwht_f32_512")]]        kernel kernel_fwht_f32_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_1024")]]       kernel kernel_fwht_f32_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_2048")]]       kernel kernel_fwht_f32_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_4096")]]       kernel kernel_fwht_f32_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_8192")]]       kernel kernel_fwht_f32_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_512_nt128")]]  kernel kernel_fwht_f32_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT_FALLBACK, float>;
template [[host_name("kernel_fwht_f32_1024_nt128")]] kernel kernel_fwht_f32_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT_FALLBACK, float>;
template [[host_name("kernel_fwht_f32_2048_nt128")]] kernel kernel_fwht_f32_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT_FALLBACK, float>;
template [[host_name("kernel_fwht_f32_4096_nt128")]] kernel kernel_fwht_f32_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT_FALLBACK, float>;
template [[host_name("kernel_fwht_f32_8192_nt128")]] kernel kernel_fwht_f32_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT_FALLBACK, float>;

template [[host_name("kernel_fwht_f16_64")]]         kernel kernel_fwht_f16_t kernel_fwht<64,   half>;
template [[host_name("kernel_fwht_f16_128")]]        kernel kernel_fwht_f16_t kernel_fwht<128,  half>;
template [[host_name("kernel_fwht_f16_256")]]        kernel kernel_fwht_f16_t kernel_fwht<256,  half>;
template [[host_name("kernel_fwht_f16_512")]]        kernel kernel_fwht_f16_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_1024")]]       kernel kernel_fwht_f16_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_2048")]]       kernel kernel_fwht_f16_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_4096")]]       kernel kernel_fwht_f16_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_8192")]]       kernel kernel_fwht_f16_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_512_nt128")]]  kernel kernel_fwht_f16_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT_FALLBACK, half>;
template [[host_name("kernel_fwht_f16_1024_nt128")]] kernel kernel_fwht_f16_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT_FALLBACK, half>;
template [[host_name("kernel_fwht_f16_2048_nt128")]] kernel kernel_fwht_f16_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT_FALLBACK, half>;
template [[host_name("kernel_fwht_f16_4096_nt128")]] kernel kernel_fwht_f16_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT_FALLBACK, half>;
template [[host_name("kernel_fwht_f16_8192_nt128")]] kernel kernel_fwht_f16_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT_FALLBACK, half>;

constant int FC_dsv4_hc_n_hc [[function_constant(FC_DSV4_HC + 0)]];

kernel void kernel_dsv4_hc_comb_f32(
        constant ggml_metal_kargs_dsv4_hc_comb & args,
        device const char * mixes,
        device const char * scale,
        device const char * base,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;
    constexpr ushort comb_offset = 2*hc;

    const int it = tgpig.x*ntg.y + sgitg;
    if (it >= args.n_tokens) {
        return;
    }

    float scale_lane = 0.0f;
    if (tiisg == 0) {
        scale_lane = *(device const float *) (scale + 2*args.nb_s0);
    }
    const float scale_comb = simd_shuffle(scale_lane, 0);

    float v = 0.0f;
    if (tiisg < hc*hc) {
        v = *(device const float *) (mixes + (comb_offset + tiisg)*args.nb_m0 + it*args.nb_m1)*scale_comb
          + *(device const float *) (base   + (comb_offset + tiisg)*args.nb_b0);
    }

    // Softmax across destinations (the four contiguous lanes for each source).
    float vmax = max(v, simd_shuffle_xor(v, 1));
    vmax = max(vmax, simd_shuffle_xor(vmax, 2));
    v = exp(v - vmax);

    float sum = v + simd_shuffle_xor(v, 1);
    sum += simd_shuffle_xor(sum, 2);
    v = v/sum + args.eps;

    // Normalize columns: equal destination indices are four lanes apart.
    sum = v + simd_shuffle_xor(v, 4);
    sum += simd_shuffle_xor(sum, 8);
    v /= sum + args.eps;

    for (int i = 1; i < args.n_iter; ++i) {
        sum = v + simd_shuffle_xor(v, 1);
        sum += simd_shuffle_xor(sum, 2);
        v /= sum + args.eps;

        sum = v + simd_shuffle_xor(v, 4);
        sum += simd_shuffle_xor(sum, 8);
        v /= sum + args.eps;
    }

    if (tiisg < hc*hc) {
        const ushort idst = tiisg & 3;
        const ushort isrc = tiisg >> 2;
        *(device float *) (dst + idst*args.nb_d0 + isrc*args.nb_d1 + it*args.nb_d2) = v;
    }
}

kernel void kernel_dsv4_hc_pre_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * weights,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x + i0*args.nb_x0 + it*args.nb_x2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        const float wv = *(device const float *) (weights + ih*args.nb_w0 + it*args.nb_w1);
        result = fma(xv, wv, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

kernel void kernel_dsv4_hc_pre_gated_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * gate,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x    + i0*args.nb_x0 + it*args.nb_x2;
    device const char * gb = gate + i0*args.nb_w0 + it*args.nb_w2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float g  = 1.0f/(1.0f + exp(-*(device const float *) (gb + ih*args.nb_w1)));
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        result = fma(xv, g, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

// the post weight of a lane: as stored, or activated from the raw weight with the arithmetic of the SIGMOID and SCALE
// kernels it replaces
static inline float dsv4_hc_post_weight(constant ggml_metal_kargs_dsv4_hc_post & args, float w) {
    return args.act ? args.ps*(1 / (1 + exp(-w))) + args.pb : w;
}

kernel void kernel_dsv4_hc_post_nocomb_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float post_lane = 0.0f;
    if (tiisg < hc) {
        post_lane = dsv4_hc_post_weight(args, *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1));
    }

    float post_reg[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(post_lane, idst);
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        const float rv = *(device const float *) (rb + idst*args.nb_r1);
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = xv*post_reg[idst] + rv;
    }
}

// DSV4_HC_POST with identity comb and activated post weights, followed by the RMS_NORM + MUL of the next mixer (see
// GGML_METAL_FUSION_HC_POST_NORM): threadgroup (stream ih, token it) writes its combine row d = x*post + residual and the
// normed row d*rsqrt(mean(d^2) + eps)*w, each thread keeping 8 values of the row
constant bool FC_hc_post_norm_xh [[function_constant(FC_HC_POST_NORM + 0)]]; // xn also as half rows (xh)
constant bool FC_hc_post_norm_xh_only [[function_constant(FC_HC_POST_NORM + 1)]]; // xn only as half rows: no reader of the f32 xn

kernel void kernel_dsv4_hc_post_norm_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        constant ggml_metal_kargs_hc_post_norm & nargs,
        device const char * x,
        device const char * residual,
        device const char * post,
        device       char * dst,
        device const char * w,
        device       char * xn,
        device       half * xh,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr short NV = 8;

    const int ih  = tgpig.x;
    const int it  = tgpig.y;
    const int nth = ntg.x;

    const float pw = dsv4_hc_post_weight(args, *(device const float *) (post + ih*args.nb_p0 + it*args.nb_p1));

    float v[NV];
    float sumsq = 0.0f;
    FOR_UNROLL (short j = 0; j < NV; ++j) {
        const int i0 = tiitg + j*nth;
        v[j] = 0.0f;
        if (i0 < args.n_embd) {
            const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
            const float rv = *(device const float *) (residual + i0*args.nb_r0 + ih*args.nb_r1 + it*args.nb_r2);
            const float d  = xv*pw + rv;
            *(device float *) (dst + i0*args.nb_d0 + ih*args.nb_d1 + it*args.nb_d2) = d;
            v[j]   = d;
            sumsq += d*d;
        }
    }

    sumsq = simd_sum(sumsq);
    if (tiisg == 0) {
        shmem[sgitg] = sumsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    for (short i = 0; i < nth/32; ++i) {
        tot += shmem[i];
    }

    const float scale = 1.0f/sqrt(tot/args.n_embd + nargs.eps);

    FOR_UNROLL (short j = 0; j < NV; ++j) {
        const int i0 = tiitg + j*nth;
        if (i0 < args.n_embd) {
            const float g = *(device const float *) (w + i0*sizeof(float) + ih*nargs.nb_w1);
            if (!FC_hc_post_norm_xh_only) {
                *(device float *) (xn + i0*nargs.nb_n0 + ih*nargs.nb_n1 + it*nargs.nb_n2) = v[j]*scale*g;
            }
            if (FC_hc_post_norm_xh) {
                xh[(uint64_t) it*nargs.xh_ld + ih*args.n_embd + i0] = (half) (v[j]*scale*g);
            }
        }
    }
}

kernel void kernel_dsv4_hc_post_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device const char * comb,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float coeff_lane = 0.0f;
    if (tiisg < hc) {
        coeff_lane = dsv4_hc_post_weight(args, *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1));
    } else if (tiisg < hc + hc*hc) {
        const ushort idx  = tiisg - hc;
        const ushort idst = idx & 3;
        const ushort isrc = idx >> 2;
        coeff_lane = *(device const float *) (comb + idst*args.nb_c0 + isrc*args.nb_c1 + it*args.nb_c2);
    }

    float post_reg[hc];
    float comb_reg[hc][hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(coeff_lane, idst);
    }
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            comb_reg[isrc][idst] = simd_shuffle(coeff_lane, hc + idst + hc*isrc);
        }
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    float result[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        result[idst] = xv*post_reg[idst];
    }

    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        const float rv = *(device const float *) (rb + isrc*args.nb_r1);
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            result[idst] = fma(rv, comb_reg[isrc][idst], result[idst]);
        }
    }

    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = result[idst];
    }
}

constant bool FC_top_k_mask_has_score  [[function_constant(FC_TOP_K_MASK + 0)]];
constant bool FC_top_k_mask_has_blocks [[function_constant(FC_TOP_K_MASK + 1)]];
constant bool FC_top_k_mask_has_extra  [[function_constant(FC_TOP_K_MASK + 2)]];
constant bool FC_top_k_mask_vec        [[function_constant(FC_TOP_K_MASK + 3)]];

// the fill runs before the scatter, both are fully parallel over the whole dst and over the picks of one row
template <typename T, typename T4>
kernel void kernel_top_k_mask_fill(
        constant ggml_metal_kargs_top_k_mask & args,
        device char * dst,
        uint  tid[[thread_position_in_grid]],
        uint ntot[[threads_per_grid]]) {
    const T ninf = T(-INFINITY);

    if (FC_top_k_mask_vec) {
        device T4 * dst_4 = (device T4 *) dst;
        for (int64_t i = tid; i < args.n_elems/4; i += ntot) {
            dst_4[i] = T4(ninf);
        }
    } else {
        device T * dst_t = (device T *) dst;
        for (int64_t i = tid; i < args.n_elems; i += ntot) {
            dst_t[i] = ninf;
        }
    }
}

typedef decltype(kernel_top_k_mask_fill<half,  half4>)  kernel_top_k_mask_fill_h_t;
typedef decltype(kernel_top_k_mask_fill<float, float4>) kernel_top_k_mask_fill_f_t;

template [[host_name("kernel_top_k_mask_fill_f16")]] kernel kernel_top_k_mask_fill_h_t kernel_top_k_mask_fill<half,  half4>;
template [[host_name("kernel_top_k_mask_fill_f32")]] kernel kernel_top_k_mask_fill_f_t kernel_top_k_mask_fill<float, float4>;

// one threadgroup per row: copy the mask cells of the live picks and of the extra cells over the fill
template <typename T, typename T4>
kernel void kernel_top_k_mask(
        constant ggml_metal_kargs_top_k_mask & args,
        device const  char * mask,
        device const  char * top_k,
        device const  char * score,
        device const  char * blocks,
        device const  char * extra,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3   tpitg[[thread_position_in_threadgroup]],
        uint3 ntg_max[[threads_per_threadgroup]]) {
    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    const int   tiitg = tpitg.x;
    const int     ntg = ntg_max.x;

    device const char * mask_row  = mask  + (i1 % args.m1)*args.nbm1 + (i2 % args.m2)*args.nbm2 + (i3 % args.m3)*args.nbm3;
    device       char * dst_row   = dst   + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;
    device const char * top_k_row = top_k + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3;

    device const T * mask_row_t = (device const T *) mask_row;
    device       T * dst_row_t  = (device       T *) dst_row;

    for (int i = tiitg; i < args.n_top; i += ntg) {
        const int32_t p = *(device const int32_t *) (top_k_row + i*args.nbk0);
        if (p < 0 || p >= args.n_pick) {
            continue;
        }
        if (FC_top_k_mask_has_score && !(*(device const float *) (score + p*args.nbs0 + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) > -INFINITY)) {
            continue;
        }
        if (FC_top_k_mask_has_blocks) {
            FOR_UNROLL (int k = 0; k < args.n_blk; ++k) {
                const int32_t c = *(device const int32_t *) (blocks + k*args.nbb0 + p*args.nbb1);
                if (c >= 0 && c < args.n_kv) {
                    dst_row_t[c] = mask_row_t[c];
                }
            }
        } else if (p < args.n_kv) {
            dst_row_t[p] = mask_row_t[p];
        }
    }

    if (FC_top_k_mask_has_extra) {
        for (int i = tiitg; i < args.n_extra; i += ntg) {
            const int32_t c = *(device const int32_t *) (extra + i*args.nbe0 + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3);
            if (c >= 0 && c < args.n_kv) {
                dst_row_t[c] = mask_row_t[c];
            }
        }
    }
}

typedef decltype(kernel_top_k_mask<half,  half4>)  kernel_top_k_mask_h_t;
typedef decltype(kernel_top_k_mask<float, float4>) kernel_top_k_mask_f_t;

template [[host_name("kernel_top_k_mask_f16")]] kernel kernel_top_k_mask_h_t kernel_top_k_mask<half,  half4>;
template [[host_name("kernel_top_k_mask_f32")]] kernel kernel_top_k_mask_f_t kernel_top_k_mask<float, float4>;


// gate and output slots of the LSTM cell and the transducer step control, in ggml's order
constant uint LSTM_GATE_INPUT  = 0;
constant uint LSTM_GATE_FORGET = 1;
constant uint LSTM_GATE_CELL   = 2;
constant uint LSTM_GATE_OUTPUT = 3;
constant uint LSTM_N_GATES     = 4;
constant uint LSTM_OUT_H       = 0;
constant uint LSTM_OUT_C       = 1;
constant uint LSTM_N_OUTS      = 2;
constant uint TDT_STEP_IN_T      = 0;
constant uint TDT_STEP_IN_S      = 1;
constant uint TDT_STEP_IN_N      = 2;
constant uint TDT_STEP_OUT_T     = 0;
constant uint TDT_STEP_OUT_S     = 1;
constant uint TDT_STEP_OUT_N     = 2;
constant uint TDT_STEP_OUT_UPD   = 3;
constant uint TDT_STEP_OUT_HOLD  = 4;
constant uint TDT_STEP_OUT_FRAME = 5;
constant uint TDT_STEP_OUT_TOKEN = 6;
constant uint TDT_STEP_OUT_DUR   = 7;

static inline void lstm_cell_pair_f32(
        device const float * g, float c_prev, uint H, uint j,
        thread float & h_new, thread float & c_new) {
    const float gi = 1 / (1 + exp(-g[LSTM_GATE_INPUT  * H + j]));
    const float gf = 1 / (1 + exp(-g[LSTM_GATE_FORGET * H + j]));
    const float gg = precise::tanh(g[LSTM_GATE_CELL   * H + j]);
    const float go = 1 / (1 + exp(-g[LSTM_GATE_OUTPUT * H + j]));

    // Metal compiles with fast math; the barrier stops the two products from
    // contracting into an FMA, which the decomposed mul/mul/add graph cannot do.
    {
        #pragma clang fp contract(off)
        c_new = gf * c_prev + gi * gg;
    }

    h_new = go * precise::tanh(c_new);
}

kernel void kernel_lstm_cell_f32(
        constant ggml_metal_kargs_lstm_cell & args,
        device const float * gates,  // [4H, N]
        device const float * c_prev, // [H, N]
        device       float * dst,    // [2H, N]
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3  tgpg[[threadgroups_per_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {

    const uint H        = (uint) args.H;
    const uint prev_row = (uint) args.prev_row;
    const uint total    = H * (uint) args.N;

    const uint stride = ntg.x * tgpg.x;
    for (uint k = tgpig.x * ntg.x + tpitg.x; k < total; k += stride) {
        const uint n = k / H;
        const uint j = k - n * H;

        float h_new;
        float c_new;
        lstm_cell_pair_f32(gates + n * LSTM_N_GATES * H, c_prev[n * prev_row + j], H, j,
                           h_new, c_new);

        device float * out = dst + n * LSTM_N_OUTS * H;

        out[LSTM_OUT_H * H + j] = h_new;
        out[LSTM_OUT_C * H + j] = c_new;
    }
}

kernel void kernel_lstm_cell_masked_f32(
        constant ggml_metal_kargs_lstm_cell & args,
        device const float * gates,   // [4H, N]
        device const float * hc_prev, // [2H, N]
        device const int   * mask,    // [N] or [1]
        device       float * dst,     // [2H, N]
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3  tgpg[[threadgroups_per_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {

    const uint H        = (uint) args.H;
    const uint prev_row = (uint) args.prev_row;
    const uint c_base   = (uint) args.c_base;
    const uint m_stride = (uint) args.mask_stride;
    const uint total    = H * (uint) args.N;

    const uint stride = ntg.x * tgpg.x;
    for (uint k = tgpig.x * ntg.x + tpitg.x; k < total; k += stride) {
        const uint n = k / H;
        const uint j = k - n * H;

        device const float * p   = hc_prev + n * prev_row;
        device       float * out = dst     + n * LSTM_N_OUTS * H;

        if (mask[n * m_stride] == 0) {
            out[LSTM_OUT_H * H + j] = p[j];
            out[LSTM_OUT_C * H + j] = p[c_base + j];
            continue;
        }

        float h_new;
        float c_new;
        lstm_cell_pair_f32(gates + n * LSTM_N_GATES * H, p[c_base + j], H, j, h_new, c_new);

        out[LSTM_OUT_H * H + j] = h_new;
        out[LSTM_OUT_C * H + j] = c_new;
    }
}

kernel void kernel_tdt_step_i32(
        constant ggml_metal_kargs_tdt_step & args,
        device const int * token,
        device const int * dur_idx,
        device const int * state,
        device const int * dur_table,
        device       int * dst) {
    const int t = state[TDT_STEP_IN_T];
    const int s = state[TDT_STEP_IN_S];
    const int n = state[TDT_STEP_IN_N];

    int t_next = t;
    int s_next = s;
    int update = 0;

    if (t < n) {
        const int raw = dur_idx[0];
        const int di  = raw < 0 ? 0 : (raw < args.n_dur ? raw : args.n_dur - 1);
        const int dur = args.rnnt ? 0 : dur_table[di];
        const int adv = args.rnnt ? 1 : (dur > 1 ? dur : 1);

        if (token[0] == args.blank_id) {
            t_next = t + adv;
            s_next = 0;
        } else {
            update = 1;
            s_next = s + 1;
            if ((args.rnnt == 0 && dur > 0) || s_next >= args.max_symbols) {
                t_next = t + adv;
                s_next = 0;
            }
        }
    }

    int frame = t_next > n - 1 ? n - 1 : t_next;
    if (frame < 0) {
        frame = 0;
    }

    dst[TDT_STEP_OUT_T]     = t_next;
    dst[TDT_STEP_OUT_S]     = s_next;
    dst[TDT_STEP_OUT_N]     = n;
    dst[TDT_STEP_OUT_UPD]   = update;
    dst[TDT_STEP_OUT_HOLD]  = 1 - update;
    dst[TDT_STEP_OUT_FRAME] = frame;
    dst[TDT_STEP_OUT_TOKEN] = token[0];
    dst[TDT_STEP_OUT_DUR]   = dur_idx[0];
}

kernel void kernel_scale_residual_f32(
    constant   ggml_metal_kargs_scale_residual & args,
    device  const float * x,
    device  const float * bias,
    device  const float * gamma,
    device  const float * residual,
    device        float * y,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int c = (int) tgpig.x;
    const int batch = (int) tgpig.y;
    if (c >= args.C || batch >= args.B) return;

    const int L = args.L;
    const int sxt = args.sxt, sxc = args.sxc;
    const int syt = args.syt, syc = args.syc;
    const int srt = args.srt, src = args.src;
    const float bv = bias[c];
    const float gv = gamma[c];
    const size_t batch_offset = (size_t) batch * L * args.C;

    device const float * x_c = x        + batch_offset + (size_t) c * sxc;
    device const float * r_c = residual + batch_offset + (size_t) c * src;
    device       float * y_c = y        + batch_offset + (size_t) c * syc;

    for (int t = (int) tpitg.x; t < L; t += (int) ntg.x) {
        y_c[(size_t) t * syt] = r_c[(size_t) t * srt] + (x_c[(size_t) t * sxt] + bv) * gv;
    }
}

kernel void kernel_bias_gelu_f32(
    constant   ggml_metal_kargs_bias_gelu & args,
    device  const float * x,
    device  const float * bias,
    device        float * y,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int c = (int) tgpig.x;
    const int batch = (int) tgpig.y;
    if (c >= args.C || batch >= args.B) return;

    const int L = args.L;
    const int sxt = args.sxt, sxc = args.sxc;
    const int syt = args.syt, syc = args.syc;
    const float bv = bias[c];
    const size_t batch_offset = (size_t) batch * L * args.C;

    device const float * x_c = x + batch_offset + (size_t) c * sxc;
    device       float * y_c = y + batch_offset + (size_t) c * syc;

    // Use the same erf_approx template as kernel_gelu_erf_f32 above
    // (Abramowitz & Stegun 7.1.26 / Hastings approximation) so the fused
    // bias_gelu output is bit-identical to the unfused add + gelu_erf path.
    for (int t = (int) tpitg.x; t < L; t += (int) ntg.x) {
        const float v = x_c[(size_t) t * sxt] + bv;
        y_c[(size_t) t * syt] = 0.5f * v * (1.0f + erf_approx<float>(v * SQRT_2_INV));
    }
}

kernel void kernel_pad_replicate_1d_f32(
    constant   ggml_metal_kargs_pad_replicate_1d & args,
    device  const float * x,
    device        float * y,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int c = (int) tgpig.x;
    if (c >= args.C) return;

    const int L_in  = args.L_in;
    const int L_out = args.L_out;
    const int pad   = args.pad_left;
    const int sxt = args.sxt, sxc = args.sxc;
    const int syt = args.syt, syc = args.syc;

    device const float * x_c = x + (size_t) c * sxc;
    device       float * y_c = y + (size_t) c * syc;

    for (int t = (int) tpitg.x; t < L_out; t += (int) ntg.x) {
        int src_t = t - pad;
        if (src_t < 0)      src_t = 0;
        if (src_t >= L_in)  src_t = L_in - 1;
        y_c[(size_t) t * syt] = x_c[(size_t) src_t * sxt];
    }
}

// GGML_METAL_FUSION_SHEXP_GATE: a gated shared expert added to the MoE output, one token per threadgroup:
// dst = moe + sh*sigmoid(dot(w, x)), the gate as the SIGMOID kernel computes it
kernel void kernel_shexp_gate_f32(
        constant ggml_metal_kargs_shexp_gate & args,
        device const char * w,
        device const char * x,
        device const char * sh,
        device const char * moe,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort ntg  [[threads_per_threadgroup]]) {
    const int t = tgpig;

    device const float4 * w4 = (device const float4 *) w;
    device const float4 * x4 = (device const float4 *) (x + t*args.nbx1);

    float s = 0.0f;
    for (int i = tpitg; i < args.K/4; i += ntg) {
        s += dot(w4[i], x4[i]);
    }
    s = simd_sum(s);
    if (tiisg == 0) {
        shmem[sgitg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        s = tiisg < ntg/N_SIMDWIDTH ? shmem[tiisg] : 0.0f;
        s = simd_sum(s);
        if (tiisg == 0) {
            shmem[0] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g = 1 / (1 + exp(-shmem[0]));

    device const float4 * sh4  = (device const float4 *) (sh  + t*args.nbs1);
    device const float4 * moe4 = (device const float4 *) (moe + t*args.nbm1);
    device       float4 * dst4 = (device       float4 *) (dst + t*args.nb1);
    for (int i = tpitg; i < args.N/4; i += ntg) {
        dst4[i] = moe4[i] + sh4[i]*g;
    }
}

// GGML_OP_SPEC_ACCEPT, see ggml_compute_forward_spec_accept
static inline int32_t spec_accept_walk(
        device const int32_t * am,
        device const int32_t * tr,
        int32_t n_tree,
        int32_t root,
        int32_t n_rows,
        int32_t k1,
        thread int32_t * path,
        thread int32_t & next) {
    root   = clamp(root, 0, n_tree - 1);
    n_rows = clamp(n_rows, 1, n_tree - root);
    int32_t len = 1;
    int32_t cur = root;
    path[0] = root;
    while (len < k1) {
        const int32_t tok = am[cur];
        int32_t child = -1;
        for (int32_t r = root + 1; r < root + n_rows; ++r) {
            if (tr[2*r + 1] == cur && tr[2*r + 0] == tok) {
                child = r;
                break;
            }
        }
        if (child < 0) {
            break;
        }
        path[len++] = child;
        cur = child;
    }
    next = am[cur];
    return len;
}

// GGML_OP_NGRAM_HASH: a token a thread
kernel void kernel_ngram_hash(
        constant ggml_metal_kargs_ngram_hash & args,
        device const int32_t * win,
        device const int32_t * hp,
        device       int32_t * dst,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tiitg[[thread_index_in_threadgroup]],
        uint   ntg[[threads_per_threadgroup]]) {
    // a (token, head) a thread: one 64-bit modulo each, which the GPU emulates
    const int64_t x = (int64_t) tgpig*ntg + tiitg;
    if (x >= args.n_tokens*args.n_heads) {
        return;
    }
    const int64_t i  = x / args.n_heads;
    const int32_t hi = (int32_t) (x % args.n_heads);
    const int32_t n  = hi / args.per_gram + 2; // the n-gram of this head

    device const int32_t * w = win + i*args.n_gram;
    device const int32_t * vocab = hp + 2*args.n_gram;
    device const int32_t * offs  = vocab + args.n_heads;

    ulong mixed = (ulong) (int64_t) w[0] * ((ulong) (uint) hp[0] | ((ulong) (uint) hp[1] << 32));
    bool cut = false;
    for (int32_t j = 1; j < n; ++j) {
        const int32_t t = cut ? -1 : w[j];
        cut = cut || t < 0 || t == args.eos;
        const int64_t c = cut ? args.eos : t;
        mixed ^= (ulong) c * ((ulong) (uint) hp[2*j] | ((ulong) (uint) hp[2*j + 1] << 32));
    }
    dst[i*args.n_heads + hi] = (int32_t) (mixed % (ulong) (uint) vocab[hi] + (ulong) (uint) offs[hi]);
}

// GGML_OP_TREE_WALK: one threadgroup; the copy of base, then a thread a (row, step)
kernel void kernel_tree_walk(
        constant ggml_metal_kargs_tree_walk & args,
        device const int32_t * par,
        device const int32_t * tv,
        device const int32_t * hv,
        device const int32_t * base,
        device       int32_t * dst,
        device const int32_t * phase,
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    if (args.has_base) {
        for (int64_t i = tiitg; i < args.n_base; i += ntg.x) {
            dst[i] = base[i];
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    const int32_t cnt_a = args.cnt_a + (args.has_phase     ? phase[0] : 0);
    const int64_t off   = args.off   + (args.has_phase > 1 ? phase[1] : 0);

    for (int32_t x = tiitg; x < args.n_rows*args.n_steps; x += ntg.x) {
        const int32_t r  = x / args.n_steps;
        const int32_t j  = x % args.n_steps;
        const int32_t st = args.step0 + j*args.step_inc;

        int32_t depth = 0;
        if (args.cnt_m > 0 || args.d_mul != 0) {
            for (int32_t e = r; par[e] >= 0; e = par[e]) {
                ++depth;
            }
        }
        const int32_t cnt = args.cnt_m > 0 ? (cnt_a + depth) % args.cnt_m : INT_MAX;

        int32_t v = args.sentinel;
        if (st < cnt) {
            int32_t e = r;
            int32_t k = 0;
            for (int32_t q = 0; q < st; ++q) {
                if (e >= 0 && par[e] >= 0) {
                    e = par[e];
                } else {
                    e = -1;
                    ++k;
                }
            }
            if (e >= 0) {
                v = args.has_tv ? tv[e] : e*args.e_mul + args.tv_add;
            } else if (args.has_hv) {
                v = k <= args.H ? hv[args.H - k] : args.sentinel;
            } else {
                v = args.h_add - k;
            }
            v += args.d_mul*depth;
        }
        const int64_t o = off + r*args.s_row + j*args.s_step;
        if (!args.has_base || (o >= 0 && o < args.n_base)) {
            dst[o] = v;
        }
    }
}

// GGML_OP_TREE_MASK: a column of the mask a thread, copied, then the entries of tree rows by ancestry
template <typename T>
kernel void kernel_tree_mask(
        constant ggml_metal_kargs_tree_mask & args,
        device const T       * mask,
        device const int32_t * par,
        device const int32_t * cols,
        device       T       * dst,
        device const int32_t * phase,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tiitg[[thread_index_in_threadgroup]],
        uint   ntg[[threads_per_threadgroup]]) {
    const int64_t c = (int64_t) tgpig*ntg + tiitg;
    if (c >= args.n_cols) {
        return;
    }
    for (int64_t i = 0; i < args.n_mask_rows; ++i) {
        dst[i*args.n_cols + c] = mask[i*args.n_cols + c];
    }

    // the tree row whose cell is this column, if any
    int32_t u = -1;
    for (int32_t k = 0; k < args.n_rows; ++k) {
        if (cols[k] == c) {
            u = k;
        }
    }
    if (u < 0) {
        return;
    }
    int32_t du = 0;
    for (int32_t e = u; par[e] >= 0; e = par[e]) {
        ++du;
    }
    const int32_t d_a = args.d_a + (args.has_phase ? phase[0] : 0);
    const bool depth_ok = args.d_m == 0 || (d_a + du) % args.d_m == 0;
    for (int32_t i = 0; i < args.n_rows; ++i) {
        bool anc = false;
        for (int32_t a = i; a >= 0; a = par[a]) {
            anc = anc || a == u;
        }
        dst[(int64_t) i*args.n_cols + c] = anc && depth_ok ? T(0.0f) : T(-INFINITY);
    }
}

template [[host_name("kernel_tree_mask_f32")]] kernel void kernel_tree_mask<float>(constant ggml_metal_kargs_tree_mask &, device const float *, device const int32_t *, device const int32_t *, device float *, device const int32_t *, uint, uint, uint);
template [[host_name("kernel_tree_mask_f16")]] kernel void kernel_tree_mask<half> (constant ggml_metal_kargs_tree_mask &, device const half  *, device const int32_t *, device const int32_t *, device half  *, device const int32_t *, uint, uint, uint);

// GGML_OP_SPEC_TREE: common_speculative_lattice_tree on the device, one threadgroup a sequence. The estimates of every
// (row, predecessor) pair first, a thread a pair summing in the host's order; then the best-first selection in one
// simdgroup (a frontier array instead of a heap, the same order: path estimate, then row, candidate, parent); then the
// nodes in depth order
static inline bool spec_tree_better(float a, int32_t pa, float b, int32_t pb) {
    return a > b || (a == b && pa > pb);
}

kernel void kernel_spec_tree(
        constant ggml_metal_kargs_spec_tree & args,
        device const char    * lat,
        device const int32_t * anchor,
        device       char    * dst,
        threadgroup  char    * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    const int32_t s  = tgpig.x;
    const int32_t K  = args.top_k;
    const int32_t N  = args.n_nodes;
    const int32_t R  = args.n_rows;
    const int32_t F  = K + N*K;

    threadgroup float   * LP  = (threadgroup float   *) shmem;     // [R][K pred][K]
    threadgroup float   * fl  = LP + R*K*K;                         // frontier estimates [F]
    threadgroup int32_t * fi  = (threadgroup int32_t *) (fl + F);   // frontier row << 24 | k << 16 | parent + 1, -1 popped
    threadgroup int32_t * srw = fi + F;                             // selected nodes: row, k, parent, lp bits, new index
    threadgroup int32_t * skk = srw + N;
    threadgroup int32_t * spr = skk + N;
    threadgroup float   * slp = (threadgroup float *) (spr + N);
    threadgroup int32_t * snw = (threadgroup int32_t *) (slp + N);

    device const char * base = lat + s*args.nb2;

    constexpr float q_eps = 1e-7f;

    for (int32_t pair = tiitg; pair < (R - 1)*K; pair += ntg.x) {
        const int32_t i    = 1 + pair / K;
        const int32_t pred = pair % K;
        device const float * sc = (device const float *) (base + i*args.nb1) + K + pred*K;

        float lp[GGML_METAL_SPEC_TREE_K_MAX];
        float m = sc[0];
        for (int32_t k = 1; k < K; ++k) {
            m = max(m, sc[k]);
        }
        float sum = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            sum += precise::exp(sc[k] - m);
        }
        const float lse = m + precise::log(sum);
        for (int32_t k = 0; k < K; ++k) {
            lp[k] = sc[k] - lse;
        }
        if (args.n_cal >= 2) {
            const float b = args.cal[min(i, args.n_cal - 1)];
            // the candidates by estimate, ties by index (a stable sort)
            int32_t ord[GGML_METAL_SPEC_TREE_K_MAX];
            for (int32_t k = 0; k < K; ++k) {
                int32_t r = 0;
                for (int32_t j = 0; j < K; ++j) {
                    r += lp[j] > lp[k] || (lp[j] == lp[k] && j < k);
                }
                ord[r] = k;
            }
            float left = 1.0f;
            for (int32_t r = 0; r < K; ++r) {
                const int32_t k  = ord[r];
                const float   q  = min(max(precise::exp(lp[k]), q_eps), 1.0f - q_eps);
                const float   pk = min(left, 1.0f / (1.0f + precise::exp(-(args.cal[0] * precise::log(q / (1.0f - q)) + b))));
                left -= pk;
                lp[k] = pk > 0.0f ? precise::log(pk) : -INFINITY;
            }
        }
        for (int32_t k = 0; k < K; ++k) {
            LP[(i*K + pred)*K + k] = lp[k];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg != 0) {
        return;
    }

    for (int32_t k = tiisg; k < K; k += 32) {
        fl[k] = LP[(1*K + 0)*K + k];
        fi[k] = (1 << 24) | (k << 16);
    }
    int32_t n_f = K;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t n = 0; n < N; ++n) {
        float   bv = -INFINITY;
        int32_t bp = -1;
        int32_t bi = -1;
        for (int32_t j = tiisg; j < n_f; j += 32) {
            const int32_t pj = fi[j];
            if (pj >= 0 && (bi < 0 || spec_tree_better(fl[j], pj, bv, bp))) {
                bv = fl[j]; bp = pj; bi = j;
            }
        }
        for (ushort o = 16; o > 0; o >>= 1) {
            const float   ov = simd_shuffle_xor(bv, o);
            const int32_t op = simd_shuffle_xor(bp, o);
            const int32_t oi = simd_shuffle_xor(bi, o);
            if (oi >= 0 && (bi < 0 || spec_tree_better(ov, op, bv, bp))) {
                bv = ov; bp = op; bi = oi;
            }
        }
        const int32_t row = bp >> 24;
        const int32_t k   = (bp >> 16) & 0xff;
        if (tiisg == 0) {
            srw[n] = row;
            skk[n] = k;
            spr[n] = (bp & 0xffff) - 1;
            slp[n] = bv;
            fi[bi] = -1;
        }
        if (row + 1 < R) {
            for (int32_t k2 = tiisg; k2 < K; k2 += 32) {
                fl[n_f + k2] = bv + LP[((row + 1)*K + k)*K + k2];
                fi[n_f + k2] = ((row + 1) << 24) | (k2 << 16) | (n + 1);
            }
            n_f += K;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // depth order, stable: within a depth the selection order
    if (tiisg < N) {
        const int32_t r = srw[tiisg];
        int32_t ni = 0;
        for (int32_t j = 0; j < N; ++j) {
            ni += srw[j] < r || (srw[j] == r && j < (int32_t) tiisg);
        }
        snw[tiisg] = ni;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device int32_t * out = (device int32_t *) (dst + s*args.nbd2);
    const int32_t n_out = args.n_out;
    if (tiisg <= N) {
        int32_t r, tok, par, depth;
        float   est;
        if (tiisg == 0) {
            r = 0; tok = anchor[s]; par = -1; depth = 0; est = 1.0f;
        } else {
            const int32_t i = tiisg - 1;
            r     = 1 + snw[i];
            tok   = (int32_t) ((device const float *) (base + srw[i]*args.nb1))[skk[i]];
            par   = spr[i] < 0 ? 0 : 1 + snw[spr[i]];
            depth = srw[i];
            est   = precise::exp(slp[i]);
        }
        out[0*n_out + r] = tok;
        out[1*n_out + r] = par;
        out[2*n_out + r] = depth;
        out[3*n_out + r] = as_type<int32_t>(est);
        out[4*n_out + 2*r + 0] = tok;
        out[4*n_out + 2*r + 1] = par;
    }
}

kernel void kernel_spec_accept(
        constant ggml_metal_kargs_spec_accept & args,
        device const int32_t * am,
        device const int32_t * tr,
        device const int32_t * sq,
        device const char    * a,
        device const char    * b,
        device const char    * c,
        device const char    * d,
        device       char    * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        uint   tiitg[[thread_index_in_threadgroup]],
        uint3    ntg[[threads_per_threadgroup]]) {
    const int32_t s = tgpig.x;

    int32_t path[GGML_METAL_SPEC_ACCEPT_K1_MAX];
    int32_t next = 0;
    const int32_t len = spec_accept_walk(am, tr, args.n_tree, sq[2*s + 0], sq[2*s + 1], args.k1, path, next);

    const int32_t k1 = args.k1;
    const int32_t nb = args.nb;

    switch (args.mode) {
        case 0: // PATH
            {
                device int32_t * out = (device int32_t *) dst + s*k1;
                for (int32_t k = 0; k < k1; ++k) {
                    out[k] = path[min(k, len - 1)];
                }
            } break;
        case 1: // TOKENS
            {
                device int32_t * out = (device int32_t *) dst + s*nb;
                out[0] = next;
                for (int32_t i = 1; i < nb; ++i) {
                    out[i] = args.mask_token;
                }
            } break;
        case 2: // POS
            {
                const int64_t n_tok = (int64_t) nb*args.n_seq;
                device const int32_t * src = (device const int32_t *) a;
                device       int32_t * out = (device int32_t *) dst;
                for (int32_t sec = 0; sec < args.n_sec; ++sec) {
                    for (int32_t i = 0; i < nb; ++i) {
                        const int64_t r = sec*n_tok + (int64_t) s*nb + i;
                        out[r] = sec < 3 ? src[r] - k1 + len : src[r];
                    }
                }
            } break;
        case 3: // CELLS
            {
                device const int64_t * ub  = (device const int64_t *) a;
                device const int32_t * inj = (device const int32_t *) b;
                device       int64_t * out = (device int64_t *) dst;
                for (int32_t i = 0; i < nb; ++i) {
                    const int32_t j = len + i;
                    out[s*nb + i] = j < k1 ? (int64_t) inj[s*k1 + j] : ub[s*nb + j - k1];
                }
            } break;
        case 4: // MASK: a copy of the mask, the entries of the sequence's list cells set
            {
                const int64_t col = (int64_t) tgpig.y*ntg.x + tiitg;
                if (col >= args.n_kv) {
                    return;
                }
                // this sequence's rows of the column (the last one also the mask's rows past the batch)
                {
                    const int64_t slice = args.sliced ? s : 0;
                    const int64_t r0    = args.sliced ? 0 : (int64_t) s*nb;
                    const int64_t r1    = args.sliced ? args.n_rows_a : (s == args.n_seq - 1 ? args.n_rows_a : (int64_t) (s + 1)*nb);
                    for (int64_t r = r0; r < r1; ++r) {
                        const uint64_t off = col*args.nba0 + r*args.nba1 + slice*args.nba3;
                        *(device half *) (dst + off) = *(device const half *) (a + off);
                    }
                }
                device const int32_t * inj = (device const int32_t *) b;
                device const int64_t * ub  = (device const int64_t *) c;
                // the first cell of the sequence's stream
                const int64_t base = args.n_cells > 0 ? ub[s*nb]/args.n_cells*args.n_cells : 0;
                const int64_t cell = args.has_d ? (int64_t) *(device const int32_t *) (d + col*args.nbd0 + s*args.nbd1) : base + col;
                if (cell < 0) {
                    return;
                }
                int32_t j = -1;
                for (int32_t q = 0; q < k1 && j < 0; ++q) {
                    if (inj[s*k1 + q] == cell) {
                        j = q;
                    }
                }
                for (int32_t q = 0; q < nb && j < 0; ++q) {
                    if (ub[s*nb + q] == cell) {
                        j = k1 + q;
                    }
                }
                if (j < 0) {
                    return;
                }
                for (int32_t i = 0; i < nb; ++i) {
                    const int64_t row   = args.sliced ? i : (int64_t) s*nb + i;
                    const int64_t slice = args.sliced ? s : 0;
                    device half * m = (device half *) (dst + col*args.nba0 + row*args.nba1 + slice*args.nba3);
                    *m = j <= len + i ? 0.0h : -INFINITY;
                }
            } break;
        case 5: // RESULT
            {
                device int32_t * out = (device int32_t *) dst + 2*s;
                out[0] = len;
                out[1] = next;
            } break;
        default:
            break;
    }
}
