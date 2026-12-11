#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>

// The fc2 fixture's BF16 conversion buffers are 147 MiB and 28 MiB before VMM rounding.
extern "C" CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle * handle, size_t size,
                                       const CUmemAllocationProp * properties, unsigned long long flags) {
    using create_t = decltype(&cuMemCreate);
    static const auto create = reinterpret_cast<create_t>(dlsym(RTLD_NEXT, "cuMemCreate"));
    if (!create) {
        std::abort();
    }
    static const char * requested = std::getenv("GGML_TEST_H3_SCRATCH_RESERVATION");
    static thread_local bool saw_weights = false;
    static thread_local bool injected = false;
    constexpr size_t mib = 1024 * 1024;
    const bool weight_scratch = size >= 147 * mib && size <= 165 * mib;
    const bool input_scratch = saw_weights && size >= 28 * mib && size <= 36 * mib;
    if (requested && !injected && ((requested[0] == '1' && weight_scratch) || (requested[0] == '2' && input_scratch))) {
        injected = true;
        std::fprintf(stderr, "Injected H3 scratch reservation %c failure (%zu bytes)\n", requested[0], size);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    saw_weights |= weight_scratch;
    return create(handle, size, properties, flags);
}

extern "C" cublasStatus_t CUBLASWINAPI cublasCreate_v2(cublasHandle_t * handle) {
    const char * requested = std::getenv("GGML_TEST_H3_SCRATCH_RESERVATION");
    if (requested && requested[0] == '3') {
        std::fprintf(stderr, "Injected H3 cuBLAS handle allocation failure\n");
        return CUBLAS_STATUS_ALLOC_FAILED;
    }
    using create_t = decltype(&cublasCreate_v2);
    static const auto create = reinterpret_cast<create_t>(dlsym(RTLD_NEXT, "cublasCreate_v2"));
    if (!create) {
        std::abort();
    }
    return create(handle);
}

extern "C" cudaError_t CUDARTAPI cudaMalloc(void ** pointer, size_t size) {
    const char * requested = std::getenv("GGML_TEST_H3_SCRATCH_RESERVATION");
    constexpr size_t workspace_bytes = 32 * 1024 * 1024;
    if (requested && requested[0] == '4' && size == workspace_bytes) {
        std::fprintf(stderr, "Injected H3 cuBLAS workspace allocation failure\n");
        return cudaErrorMemoryAllocation;
    }
    using alloc_t = decltype(&cudaMalloc);
    static const auto alloc = reinterpret_cast<alloc_t>(dlsym(RTLD_NEXT, "cudaMalloc"));
    if (!alloc) {
        std::abort();
    }
    return alloc(pointer, size);
}
