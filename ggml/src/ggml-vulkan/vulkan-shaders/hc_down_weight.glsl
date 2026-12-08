layout(std430, binding = 0) readonly buffer Weights { uint weights[]; };
layout(std430, binding = 0) readonly buffer WeightHalves { uint16_t weights16[]; };
layout(std430, binding = 1) readonly buffer Activations { HcQTile x[]; };

struct HcWeight {
    uvec4 lo, hi;
    float d;
};

// Eight aligned dwords and the remaining halfword, all within the block
// even when its scale is the high half of a word in a widened descriptor.
HcWeight hc_weight(uint row, uint kb) {
    const uint ib = row * HC_K_BLOCKS + kb;
    const uint b = p.a_offset + 34u * ib;
    const bool high = (b & 2u) != 0u;
    const uint off = (b + 2u) / 4u;
    uvec4 lo = uvec4(weights[off], weights[off + 1], weights[off + 2], weights[off + 3]);
    uvec4 hi = uvec4(weights[off + 4], weights[off + 5], weights[off + 6], weights[off + 7]);
    const uint last = uint(weights16[b / 2u + (high ? 0u : 16u)]);
    const float dw = unpackHalf2x16(high ? last : lo.x).x;
    if (!high) {
        lo = (lo >> 16) | (uvec4(lo.yzw, hi.x) << 16);
        hi = (hi >> 16) | (uvec4(hi.yzw, last) << 16);
    }
    return HcWeight(lo, hi, dw);
}

float hc_scaled_dot(float dx, int dot32) {
    precise float v = dx * float(dot32);
    return v;
}

float hc_accumulate(float v, float dw, float acc) {
    precise float result = fma(v, dw, acc);
    return result;
}
