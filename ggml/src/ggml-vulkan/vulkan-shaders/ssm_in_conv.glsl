#ifdef GDN_L2
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(binding = GDN_L2_BINDING)     writeonly buffer NormalizedQ { float norm_q[]; };
layout(binding = GDN_L2_BINDING + 1) writeonly buffer NormalizedK { float norm_k[]; };
#endif

layout(push_constant) uniform Parameters {
    uint M, N, K, C, tail_from;
#ifdef GDN_L2
    uint qk_width;
    float rms_eps, post_scale;
#endif
} p;

const uint TILE_T = 32;

// w[tap] contains that tap's coefficient for each of four adjacent channels.
// Pin the tap order, including which product rounds before the first FMA.
vec4 conv_silu(mat4 w, vec4 x0, vec4 x1, vec4 x2, vec4 x3) {
    precise vec4 acc = fma(w[0], x0, w[1] * x1);
    acc = fma(w[2], x2, acc);
    acc = fma(w[3], x3, acc);
    precise vec4 result = acc * (1.0 / (1.0 + exp(-acc)));
    return result;
}

#ifdef GDN_L2
// Lane l owns columns l, l+32, l+64, l+96 of one token/head, as in rms_norm_small.
void store_l2(uint t, uint head, vec4 x) {
    float sum = 0.0;
    [[unroll]] for (uint i = 0; i < 4; ++i) { sum += x[i] * x[i]; }
    sum = subgroupAdd(sum);
    const float scale = inversesqrt(sum / 128.0 + p.rms_eps);
    const bool q = head < p.qk_width;
    const uint base = t * p.qk_width + (q ? head : head - p.qk_width) + gl_SubgroupInvocationID;
    [[unroll]] for (uint i = 0; i < 4; ++i) {
        const float y = scale * x[i];
        if (q) { norm_q[base + 32 * i] = y * p.post_scale; }
        else   { norm_k[base + 32 * i] = y * p.post_scale; }
    }
}
#endif
