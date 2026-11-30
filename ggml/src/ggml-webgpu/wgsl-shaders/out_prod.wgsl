enable f16;
#define DECLARE_BYTE_LOADERS_SRC0
#include "common_decls.tmpl"

// Each pipeline is built for one src0 type. QK is its number of elements per block, BLOCK_BYTES
// the block size, and the other constants are byte offsets of the block fields (ggml-common.h).

#if defined(F32) || defined(F16) || defined(BF16)
const QK: u32 = 1u;
#endif

#ifdef Q4_0
// block_q4_0
const QK: u32          = 32u;
const QS: u32          = 2u;
const BLOCK_BYTES: u32 = QS + QK / 2u;
#endif

#ifdef Q8_0
// block_q8_0
const QK: u32          = 32u;
const QS: u32          = 2u;
const BLOCK_BYTES: u32 = QS + QK;
#endif

#if defined(Q4_K) || defined(Q5_K) || defined(Q6_K)
const QK: u32 = 256u;
#endif

#if defined(Q4_K) || defined(Q5_K)
const K_SUB: u32        = 32u;
const K_SCALE_SIZE: u32 = 12u;
const K_SCALE_MASK: u32 = 63u;
const SCALES: u32       = 4u;
#endif

#ifdef Q4_K
// block_q4_K
const QS: u32          = SCALES + K_SCALE_SIZE;
const BLOCK_BYTES: u32 = QS + QK / 2u;
#endif

#ifdef Q5_K
// block_q5_K
const QH: u32          = SCALES + K_SCALE_SIZE;
const QS: u32          = QH + QK / 8u;
const BLOCK_BYTES: u32 = QS + QK / 2u;
#endif

#ifdef Q6_K
// block_q6_K
const QL: u32          = 0u;
const QH: u32          = QL + QK / 2u;
const SCALES: u32      = QH + QK / 4u;
const D: u32           = SCALES + QK / 16u;
const BLOCK_BYTES: u32 = D + 2u;
#endif

struct Params {
    ne: u32,

    offset_src0: u32,
    offset_src1: u32,
    offset_dst: u32,

    ne01: u32,  // reduction dim, equal to src1 ne1
    ne02: u32,
    ne03: u32,

    nb00: u32,
    nb01: u32,
    nb02: u32,
    nb03: u32,

    stride_src1_0: u32,
    stride_src1_1: u32,
    stride_src1_2: u32,
    stride_src1_3: u32,

    ne0: u32,
    ne1: u32,
    ne2: u32,
    ne3: u32,

    stride_dst_0: u32,
    stride_dst_1: u32,
    stride_dst_2: u32,
    stride_dst_3: u32,
};

@group(0) @binding(0)
var<storage, read_write> src0: array<SRC0_TYPE>;

@group(0) @binding(1)
var<storage, read_write> src1: array<f32>;

@group(0) @binding(2)
var<storage, read_write> dst: array<f32>;

@group(0) @binding(3)
var<uniform> params: Params;

#ifdef BYTE_HELPERS
fn src0_byte(byte_offset: u32) -> u32 {
    return get_byte(load_u32_at_src0_aligned(byte_offset), byte_offset & 3u);
}

fn src0_byte_i32(byte_offset: u32) -> i32 {
    return get_byte_i32(load_u32_at_src0_aligned(byte_offset), byte_offset & 3u);
}

fn nibble(q: u32, high: bool) -> u32 {
    return select(q & 0xFu, q >> 4u, high);
}
#endif

fn block_offset(i0: u32) -> u32 {
#if defined(F32) || defined(F16) || defined(BF16)
    return i0 * params.nb00;
#else
    return (i0 / QK) * BLOCK_BYTES;
#endif
}

#ifdef F32
fn load_src0(blk: u32, j: u32) -> f32 {
    return src0[blk / 4u];
}
#endif

#ifdef F16
fn load_src0(blk: u32, j: u32) -> f32 {
    return f32(src0[blk / 2u]);
}
#endif

#ifdef BF16
fn load_src0(blk: u32, j: u32) -> f32 {
    return bf16_word_to_f32(src0[blk / 4u], (blk / 2u) & 1u);
}
#endif

#ifdef Q4_0
fn load_src0(blk: u32, j: u32) -> f32 {
    let q = src0_byte(blk + QS + j % (QK / 2u));
    return (f32(nibble(q, j >= QK / 2u)) - 8.0) * load_f16_as_f32_at_src0(blk);
}
#endif

#ifdef Q8_0
fn load_src0(blk: u32, j: u32) -> f32 {
    return f32(src0_byte_i32(blk + QS + j)) * load_f16_as_f32_at_src0(blk);
}
#endif

#if defined(Q4_K) || defined(Q5_K)
fn k_scale_min(blk: u32, is: u32) -> vec2<f32> {
    let sc = blk + SCALES;
    if (is < 4u) {
        return vec2<f32>(f32(src0_byte(sc + is) & K_SCALE_MASK),
                         f32(src0_byte(sc + is + 4u) & K_SCALE_MASK));
    }
    let lo = src0_byte(sc + is + 4u);
    return vec2<f32>(f32((lo & 0xFu) | ((src0_byte(sc + is - 4u) >> 6u) << 4u)),
                     f32((lo >> 4u)  | ((src0_byte(sc + is) >> 6u) << 4u)));
}

fn load_src0(blk: u32, j: u32) -> f32 {
    let is = j / K_SUB;
    var q  = nibble(src0_byte(blk + QS + (is / 2u) * K_SUB + j % K_SUB), (is & 1u) == 1u);
#ifdef Q5_K
    q |= ((src0_byte(blk + QH + j % K_SUB) >> is) & 1u) << 4u;
#endif
    let sm = k_scale_min(blk, is);
    let dm = unpack2x16float(load_u32_at_src0_aligned(blk));
    return dm.x * sm.x * f32(q) - dm.y * sm.y;
}
#endif

#ifdef Q6_K
fn load_src0(blk: u32, j: u32) -> f32 {
    let hb      = j / (QK / 2u);
    let quarter = (j % (QK / 2u)) / 32u;
    let l       = j % 32u;
    let ql      = src0_byte(blk + QL + hb * (QK / 4u) + (quarter & 1u) * 32u + l);
    let qh      = src0_byte(blk + QH + hb * (QK / 8u) + l);
    let q       = i32(nibble(ql, quarter >= 2u) | (((qh >> (2u * quarter)) & 3u) << 4u)) - 32;
    let sc      = src0_byte_i32(blk + SCALES + hb * (QK / 32u) + l / 16u + 2u * quarter);
    return load_f16_as_f32_at_src0(blk + D) * f32(sc) * f32(q);
}
#endif

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups)       num_wg: vec3<u32>) {
    let idx = gid.x + (num_wg.x * u32(WG_SIZE)) * gid.y;
    if (idx >= params.ne) {
        return;
    }

    var i = idx;
    let i0 = i % params.ne0;
    i = i / params.ne0;
    let i1 = i % params.ne1;
    i = i / params.ne1;
    let i2 = i % params.ne2;
    let i3 = i / params.ne2;
    let j  = i0 % QK;

    // src0 is broadcast over dims 2 and 3
    let a_i2 = i2 / (params.ne2 / params.ne02);
    let a_i3 = i3 / (params.ne3 / params.ne03);

    let a_base = params.offset_src0 + a_i3 * params.nb03 + a_i2 * params.nb02 + block_offset(i0);
    let b_base = params.offset_src1 + i3 * params.stride_src1_3 + i2 * params.stride_src1_2 + i1 * params.stride_src1_0;

    var sum = 0.0f;
    for (var k: u32 = 0; k < params.ne01; k++) {
        sum += load_src0(a_base + k * params.nb01, j) * src1[b_base + k * params.stride_src1_1];
    }

    dst[params.offset_dst + i3 * params.stride_dst_3 + i2 * params.stride_dst_2 + i1 * params.stride_dst_1 + i0 * params.stride_dst_0] = sum;
}
