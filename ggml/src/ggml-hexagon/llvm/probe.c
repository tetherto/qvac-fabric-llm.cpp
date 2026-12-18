// Some Hexagon CPUs accepted by Clang lack the extensions used by the kernels.
#if !defined(__HVX__) || __HVX_LENGTH__ != 128 || !defined(__HVX_IEEE_FP__) || !defined(__HMX__)
#error "Requires 128-byte HVX, IEEE FP and HMX"
#endif
