// Match the term order in RADV's subgroup Q8_0 mat-vec before
// applying the block scale. Each lane accumulates eight terms.
float hc_dot8(ivec2 q, vec4 lo, vec4 hi) {
    const vec4 q0 = vec4(unpack8(q.x));
    const vec4 q1 = vec4(unpack8(q.y));
    precise float part = hi.w * q1.w;
    part = fma(hi.z, q1.z, part);
    part = fma(hi.y, q1.y, part);
    part = fma(hi.x, q1.x, part);
    part = fma(lo.w, q0.w, part);
    part = fma(lo.z, q0.z, part);
    part = fma(lo.y, q0.y, part);
    part = fma(lo.x, q0.x, part);
    return part;
}
