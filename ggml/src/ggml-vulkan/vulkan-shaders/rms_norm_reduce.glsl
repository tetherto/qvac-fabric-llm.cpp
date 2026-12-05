// Inline the same reduction in each caller, including shaders built without SPIR-V optimization.
sum = subgroupAdd(sum);
if (subgroupElect()) {
    sumsh[gl_SubgroupID] = sum;
}
barrier();
sum = FLOAT_TYPE(0.0f);
if (gl_NumSubgroups <= 4) {
    [[unroll]] for (uint i = 0; i < gl_NumSubgroups; ++i) {
        sum += sumsh[i];
    }
} else {
    // Each subgroup reads the partials, so one workgroup barrier is enough.
    for (uint i = gl_SubgroupInvocationID; i < gl_NumSubgroups; i += gl_SubgroupSize) {
        sum += sumsh[i];
    }
    sum = subgroupAdd(sum);
}
