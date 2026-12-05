// 34-byte blocks (d, then 32 qs bytes) are only 2-byte aligned: a lane reads its 8 qs bytes at b as two dwords and a word
// inside [b - 2, b + 8), like the q6_K loader. Lane row covers k 8 * row .. 8 * row + 7 of the block.
#define A_RAW_T uvec4   // xyz: the dwords at b & ~3 and the word at b + 6, w: d bits | (b & 2) << 15
#define A_BLOCK_BYTES 34
uint a_lane_off(const uint row, const uint col) { return (col * (p.stride_a / QUANT_K)) * A_BLOCK_BYTES + 2 + 8 * row; }
void fetch_a(const uint pos_a, const uint row, const uint col, const uint lane_off, out A_RAW_T raw) {
    const uint b  = (pos_a / 4) * A_BLOCK_BYTES + lane_off;
    const uint b4 = b & ~3u;
    raw = uvec4(data_a_u32[b4 / 4], data_a_u32[b4 / 4 + 1], uint(data_a_u16[(b + 6) / 2]),
                uint(data_a_u16[(b - 2 - 8 * row) / 2]) | ((b & 2u) << 15));
}
// Two int8 bytes (bits 0-7 and 16-23) as f16: with the byte offset by 128 in the mantissa of 1024 the value is exact.
f16vec2 i8x2(const uint v) {
    return unpackFloat2x16(v | 0x64006400u) - float16_t(1152.0);
}
void store_a_raw(const uint pos_a, const uint row, const uint col, const uint sidx, const A_RAW_T raw) {
    const uvec2 q = (raw.w & 0x10000u) != 0 ? uvec2((raw.x >> 16) | (raw.y << 16), (raw.y >> 16) | (raw.z << 16)) : raw.xy;
    const float16_t d = uint16BitsToFloat16(uint16_t(raw.w & 0xFFFFu));
    [[unroll]] for (uint w = 0; w < 2; w++) {
        const uint x = q[w] ^ 0x80808080u;
        buf_a[sidx + 2 * w]     = FLOAT_TYPEV2(i8x2((x & 0xFFu) | ((x & 0xFF00u) << 8)) * d);
        buf_a[sidx + 2 * w + 1] = FLOAT_TYPEV2(i8x2(((x >> 16) & 0xFFu) | ((x >> 8) & 0xFF0000u)) * d);
    }
}
