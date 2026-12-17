// 16 tokens x one K32 block: two K16 planes, then sixteen FP32 scales.
const uint HC_K_BLOCKS = 8192u / 32u;
const uint HC_TILE_TOKENS = 16u;
struct HcQTile {
    uvec4 qs[2 * HC_TILE_TOKENS];
    float d[HC_TILE_TOKENS];
};
const uint HC_RANK = 256u;
const uint HC_ROWS = HC_RANK + 4u;

#ifndef HC_PRODUCER_Q8
layout(push_constant) uniform parameter {
    uint N;
    uint a_offset; // bytes from the weight descriptor base
    uint b_offset, d_offset; // F32 elements from the input/output descriptor bases
} p;
#endif

uint hc_tile(uint token, uint kb) {
    return (token / HC_TILE_TOKENS) * HC_K_BLOCKS + kb;
}

#ifndef HC_PRODUCER_Q8
uint hc_tiled_tokens() {
    const uint tail = p.N % 128u;
    return tail <= 16u ? p.N - tail : p.N;
}
#endif
