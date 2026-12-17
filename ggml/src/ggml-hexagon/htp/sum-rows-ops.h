#ifndef HTP_SUM_ROWS_OPS_H
#define HTP_SUM_ROWS_OPS_H

#include <stddef.h>
#include <stdint.h>

#define HTP_SUM_ROWS_DMA_BLOCK_BYTES 16384

struct htp_sum_rows_kernel_params {
    uint32_t n_hvx;
    uint32_t elems_per_hvx;
    float    row_scale; // 1/ne00 for MEAN, 1 otherwise
    uint32_t use_dma;   // rows are staged in VTCM, so the source may be an extended buffer
    uint32_t rows_per_block;
    uint32_t row_size_aligned;
};

// Each HVX thread double-buffers blocks of rows_per_block rows
static inline size_t htp_sum_rows_vtcm_bytes_per_hvx(uint32_t row_size_aligned, uint32_t rows_per_block) {
    return 2 * (size_t) row_size_aligned * rows_per_block;
}

#if defined(__cplusplus)
static_assert(sizeof(struct htp_sum_rows_kernel_params) <= 128, "htp_sum_rows_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_sum_rows_kernel_params) <= 128, "htp_sum_rows_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_SUM_ROWS_OPS_H
