// Shared by the standalone pack pass and the producers. Tiles use full-F32
// normalized inputs; inject weights start at row HC_RANK of the same Q8_0 matrix.
// GLSL round() leaves half ties unspecified. HIP roundf() resolves them
// away from zero. Do not add 0.5f: nextafter(0.5f,0) would then round up.
uint hc_pack(vec4 v) {
    const vec4 a = abs(v);
    ivec4 q = ivec4(a);
    q += ivec4(greaterThanEqual(a - vec4(q), vec4(0.5)));
    return uint(pack32(i8vec4(mix(q, -q, lessThan(v, vec4(0.0))))));
}

void quantize4(vec4 v, uint tok, uint kb, uint lane) {
    const uint word = lane % 8u;
    const vec4 a = abs(v);
    float m = max(max(a.x, a.y), max(a.z, a.w));
    m = max(m, subgroupShuffle(m, lane ^ 4u));
    m = max(m, subgroupShuffle(m, lane ^ 2u));
    m = max(m, subgroupShuffle(m, lane ^ 1u));
    precise float d = m / 127.0;
    precise float inv = d == 0.0 ? 0.0 : 1.0 / d;
    precise vec4 scaled = v * inv;
    const uint tl = tok % HC_TILE_TOKENS;
    const uint tile = hc_tile(tok, kb) * (576u / 4u);
    words[tile + (word / 4u) * 64u + tl * 4u + word % 4u] = hc_pack(scaled);
    if (word == 0u) {
        words[tile + 128u + tl] = floatBitsToUint(d);
    }
}

vec4 inject_weight4(uint o, uint k) {
    const uint h = HC_WEIGHT_HALF_OFFSET + ((HC_RANK + o) * HC_K_BLOCKS + k / 32u) * 17u;
    const uint q = h + 1u + (k % 32u) / 2u;
    const uint word = uint(weights16[q]) | (uint(weights16[q + 1u]) << 16);
    return unpackHalf2x16(uint(weights16[h])).x * vec4(unpack8(int(word)));
}
