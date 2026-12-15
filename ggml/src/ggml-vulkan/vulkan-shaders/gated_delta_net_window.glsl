// Strix Halo, 128 values per head. One 512-thread workgroup keeps a whole
// head in registers. Each group of eight lanes owns two state columns and
// keeps the ordinary eight-lane dot product order for both columns.
const uint WINDOW = 8;
const uint WAVE   = 64;
const uint LANES  = 8;
const uint ROWS   = 16;

struct GdnRow {
    vec4 kq;
    vec2 v;
    vec2 z;
    vec2 gb;
};

shared vec4 kq_rows[WINDOW * WAVE];
shared vec2 v_rows[WINDOW * WAVE];
shared vec2 gates[WINDOW];
shared float scores[WINDOW * 128];

// Wave w loads token w of each window. Keep z in the loading wave for
// the output norm. Other waves consume k, q, v and the gates via LDS.
GdnRow load_row(uint t, uint h, uint s) {
    const uint i = gl_SubgroupInvocationID;
    const uint qi = (s / rq3) * sq3 + t * sq2 + (h % neq1) * sq1 + i;
    const uint vi = s * sv3 + t * sv2 + h * sv1 + i;
    const uint bi = s * sb3 + t * sb2 + h * sb1;
    const uint zi = z_off + s * z3 + t * z2 + h * z1 + i;
    GdnRow row;
    row.kq = vec4(data_k[qi], data_q[qi], data_k[qi + WAVE], data_q[qi + WAVE]);
    row.v  = vec2(data_v[vi], data_v[vi + WAVE]);
    row.gb = vec2(data_g[bi], data_beta[bi]);
    row.z  = vec2(data_z[zi], data_z[zi + WAVE]);
    return row;
}

void store_row(uint t, uint h, uint s, vec2 z) {
    const uint lane = gl_SubgroupInvocationID;
    const uint idx  = gl_SubgroupID * 128 + lane;
    const vec2 a = vec2(scores[idx], scores[idx + WAVE]);
    // Match the contraction selected by RADV for store_gated_row on wave64.
    precise float square = a.y * a.y;
    const float sum = subgroupAdd(fma(a.x, a.x, square));
    const float inv = inversesqrt(sum / 128.0 + eps);
#if GDN_OUT_F16
    // The private half buffer starts at zero. The offset field holds the row padding.
    const uint d = (s * n_tokens + t) * (H * 128 + dst_off) + h * 128 + lane;
#else
    const uint d = dst_off + ((s * n_tokens + t) * H + h) * 128 + lane;
#endif
    [[unroll]] for (uint j = 0; j < 2; ++j) {
        const float gate = 1.0 / (1.0 + exp(-z[j]));
        const float y = inv * a[j] * data_gamma[gamma_off + lane + j * WAVE];
#if GDN_OUT_F16
        // Round the gated output in F32 before converting the projection input.
        scores[idx + j * WAVE] = y * gate;
        subgroupMemoryBarrierShared();
        data_dst[d + j * WAVE] = float16_t(scores[idx + j * WAVE]);
#else
        data_dst[d + j * WAVE] = y * gate;
#endif
    }
}

void main() {
    const uint h = gl_WorkGroupID.x, s = gl_WorkGroupID.y;
    const uint i = gl_SubgroupInvocationID, wave = gl_SubgroupID;
    const uint lane = i % LANES, c = wave * (WAVE / LANES) + i / LANES;
    const uvec2 col = uvec2(c, c + WAVE);
    const uint off = (s * H + h) * 128 * 128;
    vec2 state[ROWS];
    [[unroll]] for (uint r = 0; r < ROWS; ++r) {
        const uvec2 id = off + col * 128 + LANES * r + lane;
        state[r] = vec2(data_state[id.x], data_state[id.y]);
    }

    // Keep the same load ordering constraint as the token-ahead pipeline.
    if (n_tokens > 0x7fffffffu) {
        data_k[0] = 0.0;
        data_q[0] = 0.0;
        data_v[0] = 0.0;
        data_g[0] = 0.0;
        data_beta[0] = 0.0;
    }
    GdnRow next = load_row(min(n_tokens - 1, wave), h, s);
    for (uint base = 0; base < n_tokens; base += WINDOW) {
        // Inactive waves can safely fetch the last valid token. Only the
        // live rows advance the state, write scores and emit snapshots.
        const GdnRow cur = next;
        next = load_row(min(n_tokens - 1, base + wave + WINDOW), h, s);
        kq_rows[wave * WAVE + i] = cur.kq;
        v_rows[wave * WAVE + i] = cur.v;
        if (i == 0) {
            gates[wave] = vec2(exp(cur.gb.x), cur.gb.y);
        }
        barrier();

        const uint valid = min(n_tokens - base, WINDOW);
        for (uint j = 0; j < valid; ++j) {
            const vec2 gb = gates[j], v = v_rows[j * WAVE + c];
            vec2 kq[ROWS];
            [[unroll]] for (uint r = 0; r < ROWS / 2; ++r) {
                const vec4 x = kq_rows[j * WAVE + r * LANES + lane];
                kq[r] = x.xy;
                kq[r + ROWS / 2] = x.zw;
            }
            precise vec2 kv = vec2(0.0);
            [[unroll]] for (uint r = 0; r < ROWS; ++r) {
                state[r] *= gb.x;
                kv = fma(state[r], vec2(kq[r].x), kv);
            }
            const vec2 delta = (v - subgroupClusteredAdd(kv, 8u)) * gb.y;
            precise vec2 attn = vec2(0.0);
            [[unroll]] for (uint r = 0; r < ROWS; ++r) {
                state[r] = fma(vec2(kq[r].x), delta, state[r]);
                attn = fma(state[r], vec2(kq[r].y), attn);
            }
            const vec2 value = subgroupClusteredAdd(attn, 8u);
            if (lane == 0) {
                scores[j * 128 + col.x] = value.x * scale;
                scores[j * 128 + col.y] = value.y * scale;
            }
            const uint back = n_tokens - 1 - base - j;
            if (K > 1u && back < K) {
                [[unroll]] for (uint r = 0; r < ROWS; ++r) {
                    const uvec2 id = state_off + back * state_slot_stride + off + col * 128 + LANES * r + lane;
                    data_state_out[id.x] = state[r].x;
                    data_state_out[id.y] = state[r].y;
                }
            }
        }
        // The barrier above the next recurrence also protects this read
        // from the next window's score writes.
        barrier();
        if (wave < valid) {
            store_row(base + wave, h, s, cur.z);
        }
    }
    if (K == 1u) {
        [[unroll]] for (uint r = 0; r < ROWS; ++r) {
            const uvec2 id = state_off + off + col * 128 + LANES * r + lane;
            data_state_out[id.x] = state[r].x;
            data_state_out[id.y] = state[r].y;
        }
    }
}
