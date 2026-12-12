#ifdef GLU_SWIGLU
// Split SWIGLU: B holds the gate; the otherwise unused second epilogue slot holds up.
#if defined(DATA_A_Q5_K)
#define GLU_VEC vec2
#define GLU_GATE data_b_v2
#else
#define GLU_VEC vec4
#define GLU_GATE data_b_v4
#endif
layout (binding = 4) readonly buffer Up {GLU_VEC data_up[];};

GLU_VEC load_swiglu_b(uint idx) {
    const GLU_VEC g = GLU_GATE[idx];
    precise GLU_VEC b = g / (1.0f + exp(-g)) * data_up[idx];
    // Quantized rows have even K. Keep the rounded f32 bits opaque to the dot product,
    // including in loop copies where a SPIR-V optimizer drops NoContraction.
    return uintBitsToFloat(floatBitsToUint(b) | (p.ncols & 1u));
}
#define DMMV_LOAD_B2(idx) load_swiglu_b(idx)
#define DMMV_LOAD_B4(idx) load_swiglu_b(idx)
#else
#define DMMV_LOAD_B2(idx) vec2(data_b_v2[idx])
#define DMMV_LOAD_B4(idx) vec4(data_b_v4[idx])
#endif
