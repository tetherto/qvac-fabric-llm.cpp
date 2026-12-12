#extension GL_EXT_shader_16bit_storage : require
#if NORM_F16
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#endif
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require

#include "hc_down_layout.glsl"

layout(std430, binding = HC_SCRATCH_BINDING) writeonly buffer Scratch { uint words[]; };
layout(std430, binding = HC_SCRATCH_BINDING + 1) readonly buffer WeightHalves { uint16_t weights16[]; };
#define HC_WEIGHT_HALF_OFFSET 0u
#include "hc_down_pack.glsl"

// One WG owns both 256-lane parts of a token (concurrently or in succession).
// Keep the halves separate through the eight-wave sum, just like hc_down_quant.
shared vec4 inject_waves[2][8];

void hc_producer_add(vec4 a, uint tok, uint stream, uint col4, inout vec4 dots) {
    const uint k = stream * 2048u + col4 * 4u;
    quantize4(a, tok, k / 32u, gl_SubgroupInvocationID);
    const vec4 v = vec4(unpackHalf2x16(packHalf2x16(a.xy)), unpackHalf2x16(packHalf2x16(a.zw)));
    [[unroll]] for (uint o = 0; o < 4; ++o) {
        const vec4 w = inject_weight4(o, k);
        precise float d = stream == 0u ? w.x * v.x : fma(w.x, v.x, dots[o]);
        d = fma(w.y, v.y, d);
        d = fma(w.z, v.z, d);
        dots[o] = fma(w.w, v.w, d);
    }
}

void hc_producer_finish(uint tok, uint part, uint wave, vec4 dots) {
    const uint lane = gl_SubgroupInvocationID % 32u;
    precise vec4 sum = dots;
    [[unroll]] for (uint mask = 16u; mask > 0u; mask >>= 1u) {
        // The HC GEMM's logical waves are always 32 lanes, including on native wave64.
        sum += subgroupShuffle(sum, gl_SubgroupInvocationID ^ mask);
    }
    if (lane == 0u) { inject_waves[part][wave] = sum; }
    barrier();
    if (wave == 0u && lane < 4u) {
        precise float total = 0.0;
        [[unroll]] for (uint w = 0; w < 8; ++w) { total += inject_waves[part][w][lane]; }
        const uint ntiles = (gl_NumWorkGroups.x + HC_TILE_TOKENS - 1u) / HC_TILE_TOKENS;
        const uint qwords = ntiles * HC_K_BLOCKS * (576u / 4u);
        words[qwords + (tok * 2u + part) * 4u + lane] = floatBitsToUint(total);
    }
}
