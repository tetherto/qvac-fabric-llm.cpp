layout(push_constant) uniform Parameters {
    uint M, N, K, C, tail_from;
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
