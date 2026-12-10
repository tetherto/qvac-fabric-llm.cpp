// Instantiated for binding 0, and for binding 5 in the pair. Only the SSBOs differ.
WeightRaw fetch_weight(uint block, uint k0, uint half_k) {
    const uint group = (k0 % QUANT_K) / GROUP_K;  // the stage's first group; BK = 2 groups, so it is even
    block += k0 / QUANT_K;
    WeightRaw raw;
#if defined(DATA_A_Q6_K)
    const uint base = block * 210;
    const uint h = group / 4;
    const uint qh_word = (base + 128 + 32 * h + half_k * F) / 4;
    [[unroll]] for (uint g = 0; g < GROUPS; ++g) {
        const uint ql_word = (base + 64 * h + 32 * ((group + g) & 1u) + half_k * F) / 4;
        raw.ql[g] = uvec4(data_a[ql_word], data_a[ql_word + 1], data_a[ql_word + 2], data_a[ql_word + 3]);
        raw.tail[g] = data_a[ql_word + 4];
        raw.scale_d[g] = data_a[(base + 192 + 2 * (group + g) + half_k) / 4];
    }
    raw.qh = uvec4(data_a[qh_word], data_a[qh_word + 1], data_a[qh_word + 2], data_a[qh_word + 3]);
    raw.tail[GROUPS] = data_a[qh_word + 4];
    raw.scale_d[3] = uint(data_a16[(base + 208) / 2]);
#else
#if defined(DATA_A_Q4_K)
    const uint base = block * 36, qs_offset = 4;
#else
    const uint base = block * 44, qs_offset = 12;
#endif
    // the low nibbles of these 16 bytes are the first group's codes and the high nibbles the second's
    const uint chunk = half_k * (F / 4);
    raw.head = data_a4[base / 4];
    raw.codes = data_a4[(base + qs_offset + 8 * (group / 2) + chunk) / 4];
#if defined(DATA_A_Q5_K)
    raw.high = data_a4[(base + 4 + chunk) / 4];
#endif
#endif
    return raw;
}

#if defined(HDR_HOIST)
// The header and the Q5 high bits sit at the same addresses for all four stages of a superblock.
HdrRaw fetch_hdr(uint block, uint k0, uint half_k) {
    block += k0 / QUANT_K;
#if defined(DATA_A_Q4_K)
    const uint base = block * 36;
#else
    const uint base = block * 44;
#endif
    HdrRaw h;
    h.head = data_a4[base / 4];
#if defined(DATA_A_Q5_K)
    h.high = data_a4[(base + 4 + half_k * (F / 4)) / 4];
#endif
    return h;
}

uvec4 fetch_codes(uint block, uint k0, uint half_k) {
    const uint group = (k0 % QUANT_K) / GROUP_K;
    block += k0 / QUANT_K;
#if defined(DATA_A_Q4_K)
    const uint base = block * 36, qs_offset = 4;
#else
    const uint base = block * 44, qs_offset = 12;
#endif
    return data_a4[(base + qs_offset + 8 * (group / 2) + half_k * (F / 4)) / 4];
}
#endif
