#ifndef HTP_ROPE_FLUX_OPS_H
#define HTP_ROPE_FLUX_OPS_H

#include "hex-common.h"
#include "htp-vtcm.h"
#include <stddef.h>
#include <stdint.h>

#define HTP_ROPE_FLUX_BLOCK_ELEMS    64
#define HTP_ROPE_FLUX_BLOCK_PAIRS    32
#define HTP_ROPE_FLUX_MATRIX_ELEMS   4
#define HTP_ROPE_FLUX_IN_BUF_BUDGET  (64 * 1024)

struct htp_rope_flux_vtcm_layout {
    size_t total_bytes;
    size_t bytes_per_hvx;
    size_t off_in;
    size_t off_pe;
    size_t off_coef;
    size_t off_out;
    size_t token_bytes;
    size_t head_bytes;
    size_t pe_bytes;
    size_t in_buf_size;
    size_t pe_buf_size;
    size_t out_buf_size;
};

static inline void htp_rope_flux_vtcm_layout_build(
    struct htp_rope_flux_vtcm_layout * L,
    uint32_t                           d_head,
    uint32_t                           n_head,
    uint32_t                           chunk_tokens,
    uint32_t                           has_pe,
    uint32_t                           n_hvx
) {
    L->head_bytes   = (size_t) d_head * sizeof(float);
    L->token_bytes  = (size_t) n_head * L->head_bytes;
    L->pe_bytes     = has_pe ? (size_t) (d_head / 2) * HTP_ROPE_FLUX_MATRIX_ELEMS * sizeof(float) : 0;
    L->in_buf_size  = (size_t) chunk_tokens * L->token_bytes;
    L->pe_buf_size  = (size_t) chunk_tokens * L->pe_bytes;
    L->out_buf_size = (size_t) chunk_tokens * L->token_bytes;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_in,   2 * L->in_buf_size);
    VTCM_LAYOUT_ALLOC(off, off_pe,   2 * L->pe_buf_size);
    VTCM_LAYOUT_ALLOC(off, off_coef, L->pe_buf_size);
    VTCM_LAYOUT_ALLOC(off, off_out,  2 * L->out_buf_size);

    L->bytes_per_hvx = off;
    L->total_bytes   = off * n_hvx;
}

struct htp_rope_flux_kernel_params {
    uint32_t n_hvx;
    uint32_t d_head;
    uint32_t n_head;
    uint32_t n_tokens;
    uint32_t n_batch;
    uint32_t has_pe;
    uint32_t tokens_per_hvx;
    uint32_t chunk_tokens;
    uint32_t vtcm_size;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_rope_flux_kernel_params) <= 128, "htp_rope_flux_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_rope_flux_kernel_params) <= 128, "htp_rope_flux_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_ROPE_FLUX_OPS_H
