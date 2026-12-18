#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <stdint.h>

#include "hex-common.h"
#include "htp-trace.h"

#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "dma-queue.h"
#include "rope-flux-ops.h"


#define ROPE_FLUX_DEAL_F32          (-(int) sizeof(float))
#define ROPE_FLUX_VECS_PER_BLOCK    2
#define ROPE_FLUX_PE_VECS_PER_BLOCK 4
#define ROPE_FLUX_COEF_M00          0
#define ROPE_FLUX_COEF_M10          1
#define ROPE_FLUX_COEF_M01          2
#define ROPE_FLUX_COEF_M11          3
#define ROPE_FLUX_PING_PONG         2

struct htp_rope_flux_context {
    struct htp_ops_context *                   octx;
    const struct htp_rope_flux_kernel_params * kparams;
    struct htp_rope_flux_vtcm_layout           layout;
};

struct rope_flux_chunk {
    uint32_t batch;
    uint32_t token;
    uint32_t n_tokens;
};

static inline void rope_flux_deal_block(HVX_Vector * restrict coef, const HVX_Vector * restrict pe, uint32_t n_blocks, uint32_t block) {
    const HVX_Vector * p = pe + block * ROPE_FLUX_PE_VECS_PER_BLOCK;

    const HVX_VectorPair lo_pairs  = Q6_W_vdeal_VVR(p[1], p[0], ROPE_FLUX_DEAL_F32);
    const HVX_VectorPair hi_pairs  = Q6_W_vdeal_VVR(p[3], p[2], ROPE_FLUX_DEAL_F32);
    const HVX_VectorPair m00_m01   = Q6_W_vdeal_VVR(Q6_V_lo_W(hi_pairs), Q6_V_lo_W(lo_pairs), ROPE_FLUX_DEAL_F32);
    const HVX_VectorPair m10_m11   = Q6_W_vdeal_VVR(Q6_V_hi_W(hi_pairs), Q6_V_hi_W(lo_pairs), ROPE_FLUX_DEAL_F32);

    coef[ROPE_FLUX_COEF_M00 * n_blocks + block] = Q6_V_lo_W(m00_m01);
    coef[ROPE_FLUX_COEF_M10 * n_blocks + block] = Q6_V_lo_W(m10_m11);
    coef[ROPE_FLUX_COEF_M01 * n_blocks + block] = Q6_V_hi_W(m00_m01);
    coef[ROPE_FLUX_COEF_M11 * n_blocks + block] = Q6_V_hi_W(m10_m11);
}

static __attribute__((noinline)) void rope_flux_deal_tokens(HVX_Vector * restrict coef, const HVX_Vector * restrict pe,
                                                            uint32_t n_tokens, uint32_t n_blocks) {
    const uint32_t vecs_per_token = n_blocks * ROPE_FLUX_PE_VECS_PER_BLOCK;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t block = 0; block < n_blocks; ++block) {
            rope_flux_deal_block(coef + t * vecs_per_token, pe + t * vecs_per_token, n_blocks, block);
        }
    }
}

static inline void rope_flux_rotate_block(HVX_Vector * restrict out, const HVX_Vector * restrict x,
                                          const HVX_Vector * restrict coef, uint32_t n_blocks, uint32_t block) {
    const HVX_Vector * v = x + block * ROPE_FLUX_VECS_PER_BLOCK;

    const HVX_VectorPair even_odd = Q6_W_vdeal_VVR(v[1], v[0], ROPE_FLUX_DEAL_F32);
    const HVX_Vector     even     = Q6_V_lo_W(even_odd);
    const HVX_Vector     odd      = Q6_V_hi_W(even_odd);

    const HVX_Vector out_even = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(even, coef[ROPE_FLUX_COEF_M00 * n_blocks + block]),
                                                    hvx_vec_mul_f32_f32(odd,  coef[ROPE_FLUX_COEF_M10 * n_blocks + block]));
    const HVX_Vector out_odd  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(even, coef[ROPE_FLUX_COEF_M01 * n_blocks + block]),
                                                    hvx_vec_mul_f32_f32(odd,  coef[ROPE_FLUX_COEF_M11 * n_blocks + block]));

    const HVX_VectorPair rotated = Q6_W_vshuff_VVR(out_odd, out_even, ROPE_FLUX_DEAL_F32);
    out[block * ROPE_FLUX_VECS_PER_BLOCK]     = Q6_V_lo_W(rotated);
    out[block * ROPE_FLUX_VECS_PER_BLOCK + 1] = Q6_V_hi_W(rotated);
}

static inline void rope_flux_rotate_head(HVX_Vector * restrict out, const HVX_Vector * restrict x,
                                         const HVX_Vector * restrict coef, uint32_t n_blocks) {
    for (uint32_t block = 0; block < n_blocks; ++block) {
        rope_flux_rotate_block(out, x, coef, n_blocks, block);
    }
}

static inline void rope_flux_copy_head(HVX_Vector * restrict out, const HVX_Vector * restrict x, uint32_t n_vecs) {
    for (uint32_t i = 0; i < n_vecs; ++i) {
        out[i] = x[i];
    }
}

static __attribute__((noinline)) void rope_flux_rotate_tokens(HVX_Vector * restrict out, const HVX_Vector * restrict in,
                                                              const HVX_Vector * restrict coef, uint32_t n_tokens,
                                                              uint32_t chunk_tokens, uint32_t n_head, uint32_t n_blocks) {
    const uint32_t head_vecs = n_blocks * ROPE_FLUX_VECS_PER_BLOCK;
    const uint32_t coef_vecs = n_blocks * ROPE_FLUX_PE_VECS_PER_BLOCK;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t h = 0; h < n_head; ++h) {
            rope_flux_rotate_head(out + ((size_t) h * chunk_tokens + t) * head_vecs, in + ((size_t) t * n_head + h) * head_vecs,
                                  coef + (size_t) t * coef_vecs, n_blocks);
        }
    }
}

static __attribute__((noinline)) void rope_flux_copy_tokens(HVX_Vector * restrict out, const HVX_Vector * restrict in,
                                                            uint32_t n_tokens, uint32_t chunk_tokens, uint32_t n_head,
                                                            uint32_t head_vecs) {
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t h = 0; h < n_head; ++h) {
            rope_flux_copy_head(out + ((size_t) h * chunk_tokens + t) * head_vecs, in + ((size_t) t * n_head + h) * head_vecs, head_vecs);
        }
    }
}

static inline struct rope_flux_chunk rope_flux_chunk_at(uint32_t index, uint32_t token0, uint32_t token1, uint32_t chunk_tokens) {
    const uint32_t chunks_per_batch = (token1 - token0 + chunk_tokens - 1) / chunk_tokens;
    const uint32_t in_batch         = index % chunks_per_batch;
    const uint32_t token            = token0 + in_batch * chunk_tokens;
    const struct rope_flux_chunk chunk = {
        .batch    = index / chunks_per_batch,
        .token    = token,
        .n_tokens = MIN(chunk_tokens, token1 - token),
    };
    return chunk;
}

static inline void rope_flux_fetch_chunk(dma_queue * dma_q, const struct htp_rope_flux_context * rctx, struct rope_flux_chunk chunk,
                                         uint8_t * in_buf, uint8_t * pe_buf) {
    const struct htp_rope_flux_vtcm_layout * L    = &rctx->layout;
    const struct htp_tensor *                src0 = rctx->octx->src[0];
    const struct htp_tensor *                pe   = rctx->octx->src[1];

    const dma_addr_t src_addr = src0->data + (size_t) chunk.batch * src0->nb[3] + (size_t) chunk.token * src0->nb[2];
    dma_queue_push(dma_q, dma_make_data(in_buf, src_addr), L->token_bytes, src0->nb[2], L->token_bytes, chunk.n_tokens);

    if (rctx->kparams->has_pe) {
        const dma_addr_t pe_addr = pe->data + (size_t) chunk.token * pe->nb[3];
        dma_queue_push(dma_q, dma_make_data(pe_buf, pe_addr), L->pe_bytes, pe->nb[3], L->pe_bytes, chunk.n_tokens);
    }
}

static inline void rope_flux_store_chunk(dma_queue * dma_q, const struct htp_rope_flux_context * rctx, struct rope_flux_chunk chunk,
                                         const uint8_t * out_buf) {
    const struct htp_rope_flux_kernel_params * kparams = rctx->kparams;
    const struct htp_rope_flux_vtcm_layout *   L       = &rctx->layout;
    const struct htp_tensor *                  dst     = rctx->octx->dst;

    const size_t     first_row = ((size_t) chunk.batch * kparams->n_head) * kparams->n_tokens + chunk.token;
    const dma_addr_t dst_addr  = dst->data + first_row * L->head_bytes;
    dma_queue_push(dma_q, dma_make_data(dst_addr, out_buf), (size_t) kparams->n_tokens * L->head_bytes,
                   (size_t) kparams->chunk_tokens * L->head_bytes, (size_t) chunk.n_tokens * L->head_bytes, kparams->n_head);
}

static void rope_flux_pop_transfers(dma_queue * dma_q, uint32_t n_transfers) {
    for (uint32_t i = 0; i < n_transfers; ++i) {
        dma_queue_pop(dma_q);
    }
}

static void rope_flux_wait_for_chunk(dma_queue * dma_q, uint32_t chunk_index, uint32_t fetch_transfers) {
    const uint32_t store_transfers = chunk_index >= ROPE_FLUX_PING_PONG ? 1 : 0;
    rope_flux_pop_transfers(dma_q, store_transfers + fetch_transfers);
}

static bool rope_flux_output_belongs_to_other_device(const struct htp_ops_context * octx) {
    return octx->ctx->mdev.count > 1 && octx->ctx->mdev.idx != 0;
}

static void rope_flux_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_rope_flux_context *       rctx    = (const struct htp_rope_flux_context *) data;
    const struct htp_rope_flux_kernel_params * kparams = rctx->kparams;
    const struct htp_rope_flux_vtcm_layout *   L       = &rctx->layout;

    const uint32_t token0 = kparams->tokens_per_hvx * ith;
    const uint32_t token1 = MIN(token0 + kparams->tokens_per_hvx, kparams->n_tokens);
    if (token0 >= token1) {
        return;
    }

    const uint32_t chunk_tokens = kparams->chunk_tokens;
    const uint32_t n_chunks     = ((token1 - token0 + chunk_tokens - 1) / chunk_tokens) * kparams->n_batch;
    const uint32_t n_blocks     = kparams->d_head / HTP_ROPE_FLUX_BLOCK_ELEMS;
    const uint32_t head_vecs    = n_blocks * ROPE_FLUX_VECS_PER_BLOCK;
    const uint32_t in_pops      = kparams->has_pe ? 2 : 1;

    uint8_t * vtcm     = (uint8_t *) rctx->octx->ctx->vtcm_base + ith * L->bytes_per_hvx;
    uint8_t * in_buf[ROPE_FLUX_PING_PONG]  = { vtcm + L->off_in, vtcm + L->off_in + L->in_buf_size };
    uint8_t * pe_buf[ROPE_FLUX_PING_PONG]  = { vtcm + L->off_pe, vtcm + L->off_pe + L->pe_buf_size };
    uint8_t * out_buf[ROPE_FLUX_PING_PONG] = { vtcm + L->off_out, vtcm + L->off_out + L->out_buf_size };
    HVX_Vector * coef  = (HVX_Vector *) (vtcm + L->off_coef);

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    rope_flux_fetch_chunk(dma_q, rctx, rope_flux_chunk_at(0, token0, token1, chunk_tokens), in_buf[0], pe_buf[0]);

    for (uint32_t c = 0; c < n_chunks; ++c) {
        const struct rope_flux_chunk chunk = rope_flux_chunk_at(c, token0, token1, chunk_tokens);
        const uint32_t               slot  = c % ROPE_FLUX_PING_PONG;

        rope_flux_wait_for_chunk(dma_q, c, in_pops);

        if (c + 1 < n_chunks) {
            const uint32_t next = (c + 1) % ROPE_FLUX_PING_PONG;
            rope_flux_fetch_chunk(dma_q, rctx, rope_flux_chunk_at(c + 1, token0, token1, chunk_tokens), in_buf[next], pe_buf[next]);
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c);
        if (kparams->has_pe) {
            rope_flux_deal_tokens(coef, (const HVX_Vector *) pe_buf[slot], chunk.n_tokens, n_blocks);
            rope_flux_rotate_tokens((HVX_Vector *) out_buf[slot], (const HVX_Vector *) in_buf[slot], coef, chunk.n_tokens,
                                    chunk_tokens, kparams->n_head, n_blocks);
        } else {
            rope_flux_copy_tokens((HVX_Vector *) out_buf[slot], (const HVX_Vector *) in_buf[slot], chunk.n_tokens, chunk_tokens,
                                  kparams->n_head, head_vecs);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c);

        rope_flux_store_chunk(dma_q, rctx, chunk, out_buf[slot]);
    }

    dma_queue_flush(dma_q);
}

int op_rope_flux(struct htp_ops_context * octx) {
    const struct htp_rope_flux_kernel_params * kparams =
        (const struct htp_rope_flux_kernel_params *) octx->kernel_params;

    if (rope_flux_output_belongs_to_other_device(octx)) {
        return HTP_STATUS_OK;
    }

    if (octx->src[0]->type != HTP_TYPE_F32 || octx->dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_rope_flux_context rctx = {
        .octx    = octx,
        .kparams = kparams,
    };

    htp_rope_flux_vtcm_layout_build(&rctx.layout, kparams->d_head, kparams->n_head, kparams->chunk_tokens, kparams->has_pe, kparams->n_hvx);

    if (octx->ctx->vtcm_size < rctx.layout.total_bytes) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    FARF(HIGH, "rope-flux: %u tokens %u heads d-head %u batch %u pe %u n-hvx %u chunk-tokens %u\n",
         kparams->n_tokens, kparams->n_head, kparams->d_head, kparams->n_batch, kparams->has_pe, kparams->n_hvx, kparams->chunk_tokens);

    work_queue_run(octx->ctx->hvx_queue, rope_flux_thread, &rctx, kparams->n_hvx);

    return HTP_STATUS_OK;
}
