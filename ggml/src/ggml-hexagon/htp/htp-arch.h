#pragma once

#include <stdbool.h>
// Shared by the Android host and the DSP. A DMA descriptor with high address
// bits does not imply that the firmware mapping API is available to this build.
#define HTP_HAS_DMA64(arch)          ((arch) >= 81)
#define HTP_HAS_MMAP2(arch)          ((arch) >= 75)
#define HTP_HAS_MULTI_SESSION(arch)  ((arch) >= 75)
#ifdef GGML_HTP_LLVM
#define HTP_HAS_EXTENDED_MAP(arch)   0
#else
#define HTP_HAS_EXTENDED_MAP(arch)   HTP_HAS_DMA64(arch)
#endif

// Only schedule matrix kernels where we know the column control encoding.
// Other revisions can still run vector kernels.
#define HTP_HMX_EXPONENT_SCALE(arch) ((arch) == 69)
#define HTP_HMX_FP16_SCALE(arch)     ((arch) >= 73 && (arch) <= 85)
#define HTP_HAS_HMX_KERNELS(arch)    (HTP_HMX_EXPONENT_SCALE(arch) || HTP_HMX_FP16_SCALE(arch))

enum htp_queue_mode {
    HTP_QUEUE_CALLBACK,
    HTP_QUEUE_TIMED,
    HTP_QUEUE_POLL,
};

// FastRPC forbids blocking reads on queues imported with a packet callback.
static inline enum htp_queue_mode htp_queue_mode_for(int arch, int use_callbacks) {
    if (use_callbacks) {
        return HTP_QUEUE_CALLBACK;
    }
    return arch == 69 ? HTP_QUEUE_TIMED : HTP_QUEUE_POLL;
}

#ifdef __HVX_ARCH__
#define HTP_HVX_NATIVE_CONVERSIONS   (__HVX_ARCH__ >= 73)
#define HTP_HVX_NATIVE_FP_ARITH      (__HVX_ARCH__ >= 79)
#define HTP_HVX_DIRECT_QFLOAT        (__HVX_ARCH__ >= 81)
#define HTP_DMA_WIDE_STRIDE          (__HVX_ARCH__ >= 75)
#define HTP_DMA_CACHE_BYPASS         (__HVX_ARCH__ > 69)
#define HTP_HMX_LONG_POLL            (__HVX_ARCH__ >= 81)
#define HTP_POWER_HMX_V2             (__HVX_ARCH__ >= 75)
#define HTP_PROTECTED_BUS_CORNERS    (__HVX_ARCH__ >= 79)
#define HTP_PMU_DIRECT_READ          (__HVX_ARCH__ >= 79)

// Match the compiler mode selected by the LLVM build. SDK builds use
// their own conversion intrinsics.
#ifndef HTP_LLVM_LEGACY_QFLOAT
#define HTP_LLVM_LEGACY_QFLOAT 0
#endif

#if __HVX_ARCH__ <= 73
#define HTP_MAX_NTHREADS 6
#define HTP_MAX_NHVX     4
#elif __HVX_ARCH__ <= 75
#define HTP_MAX_NTHREADS 8
#define HTP_MAX_NHVX     6
#else
#define HTP_MAX_NTHREADS 10
#define HTP_MAX_NHVX     8
#endif
#endif
