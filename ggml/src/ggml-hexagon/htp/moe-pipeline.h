// Qwen4 streamed prefill. Included inside matmul-ops.c after the HMX workers.
#pragma once

enum {
    MOE_EXPERTS = 256,
    MOE_TOP = 8,
    MOE_TOKENS = 2048,
    // Two compressed/expanded weight slots and three independent A/C slots.
    // 160 is the largest multiple of 32 fitting the IQ2 layout in 8 MiB.
    MOE_BLOCK = 160,
    MOE_MAX_BLOCKS = MOE_EXPERTS + MOE_TOKENS * MOE_TOP / MOE_BLOCK,
};

struct moe_block {
    uint16_t expert, start, count;
};

// The DSP executes operators serially per context. Never key the plan on
// the IDs pointer alone: the graph allocator reuses addresses between layers.
struct htp_moe_map {
    uint32_t tokens, nblocks, block_size;
    int32_t ids[MOE_TOKENS][MOE_TOP];
    struct mmid_row_mapping rows[MOE_TOKENS * MOE_TOP];
    struct moe_block blocks[MOE_MAX_BLOCKS];
    uint32_t offsets[MOE_EXPERTS + 1];
};

static bool moe_plan(struct htp_moe_map * map, const struct htp_tensor * ids, unsigned block_size) {
    const unsigned tokens = ids->ne[1];
    bool reuse = map->tokens == tokens && map->block_size == block_size;
    for (unsigned t = 0; t < tokens; ++t) {
        const int32_t * row = (const int32_t *) ((const uint8_t *) ids->data + t * ids->nb[1]);
        for (unsigned j = 0; j < MOE_TOP; ++j) {
            const unsigned e = row[j];
            if (e >= MOE_EXPERTS) {
                map->tokens = 0;
                return false;
            }
            reuse &= (unsigned) map->ids[t][j] == e;
            map->ids[t][j] = e;
        }
    }
    if (reuse) return true;

    uint32_t * off = map->offsets;
    memset(off, 0, sizeof(map->offsets));
    for (unsigned t = 0; t < tokens; ++t) {
        for (unsigned j = 0; j < MOE_TOP; ++j) ++off[map->ids[t][j] + 1];
    }
    map->nblocks = 0;
    for (unsigned e = 0; e < MOE_EXPERTS; ++e) {
        off[e+1] += off[e];
        for (unsigned r = off[e]; r < off[e+1]; r += block_size) {
            map->blocks[map->nblocks++] = (struct moe_block) { e, r, hex_smin(block_size, off[e+1] - r) };
        }
    }
    for (unsigned t = 0; t < tokens; ++t) {
        for (unsigned j = 0; j < MOE_TOP; ++j) {
            map->rows[off[map->ids[t][j]]++] = (struct mmid_row_mapping) { j, t };
        }
    }
    map->tokens = tokens;
    map->block_size = block_size;
    return true;
}

// Fixed-shape streamed projections. Each worker handles whole row pairs.
// The HMX layout interleaves a pair into each vector at 16-vector strides.
struct moe_stage {
    const struct mmid_row_mapping * rows;
    const struct htp_tensor * act, * dst;
    const float * scale;
    const __fp16 * output;
    __fp16 * input;
    struct moe_block gather, scatter;
    tiled_dequantize_state_t dq;
    bool expand;
};

static inline HVX_Vector moe_scale_vec(HVX_Vector x, HVX_Vector scale) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vmpy_VsfVsf(x, scale);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, scale));
#endif
}

static inline const float * moe_row(const struct htp_tensor * a, struct mmid_row_mapping row) {
    return (const float *) ((const uint8_t *)a->data + row.i2*a->nb[2] +
                           (a->ne[1] == 1 ? 0 : row.i1*a->nb[1]));
}

static inline void moe_gather_pairs(const struct moe_stage * st, unsigned first, unsigned end, unsigned k) {
    const struct mmid_row_mapping * rows = st->rows + st->gather.start;
    for (unsigned r = first; r < end; r += 2) {
        const HVX_Vector * x = (const HVX_Vector *)moe_row(st->act, rows[r]);
        const HVX_Vector * y = r+1 < end ? (const HVX_Vector *)moe_row(st->act, rows[r+1]) : x;
        if (r+2 < end) hex_l2fetch(moe_row(st->act, rows[r+2]), k*4, k*4, 1);
        if (r+3 < end) hex_l2fetch(moe_row(st->act, rows[r+3]), k*4, k*4, 1);
        HVX_Vector * tile = (HVX_Vector *)(st->input + (r & ~31u)*k) + (r%32)/2;
        #pragma unroll(4)
        for (unsigned c = 0; c < k/32; ++c) {
            tile[c*16] = hvx_vec_f32_to_f16_shuff(x[c], y[c]);
        }
    }
}

static inline void moe_store_pairs(const struct moe_stage * st, unsigned first, unsigned end,
                                   unsigned n, bool weighted) {
    const struct mmid_row_mapping * rows = st->rows + st->scatter.start;
    const HVX_Vector one = hvx_vec_splat_f16(1.0f);
    for (unsigned r = first; r < end; r += 2) {
        const unsigned p = rows[r].i2*MOE_TOP + rows[r].i1;
        const unsigned q = r+1 < end ? rows[r+1].i2*MOE_TOP + rows[r+1].i1 : p;
        HVX_Vector * x = (HVX_Vector *) ((float *)st->dst->data + p*n);
        HVX_Vector * y = (HVX_Vector *) ((float *)st->dst->data + q*n);
        const HVX_Vector sx = weighted ? hvx_vec_splat_f32(st->scale[p]) : one;
        const HVX_Vector sy = weighted ? hvx_vec_splat_f32(st->scale[q]) : one;
        const HVX_Vector * tile = (const HVX_Vector *)(st->output + (r & ~31u)*n) + (r%32)/2;
        #pragma unroll(4)
        for (unsigned c = 0; c < n/32; ++c) {
            const HVX_VectorPair fp = Q6_Wqf32_vmpy_VhfVhf(tile[c*16], one);
            HVX_Vector v0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(fp));
            HVX_Vector v1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(fp));
            x[c] = weighted ? moe_scale_vec(v0, sx) : v0;
            if (r+1 < end) y[c] = weighted ? moe_scale_vec(v1, sy) : v1;
        }
    }
}

// One HVX team launch handles all three independent buffers. Balance by
// actual pairs so partially filled tiles do not leave most workers idle.
static void moe_stage_worker(const htp_thread_t * th, unsigned n, unsigned i, void * data) {
    struct moe_stage * st = data;
    if (st->expand) dequantize_tiled_worker_loop(th, n, i, &st->dq);
    if (st->gather.count) {
        const unsigned pairs = (st->gather.count+1)/2;
        const unsigned first = 2*(pairs*i/n), end = hex_smin(st->gather.count, 2*(pairs*(i+1)/n));
        if (first < end) {
            htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_A_PREP, i);
            if (st->act->ne[0] == 2048) moe_gather_pairs(st, first, end, 2048);
            else moe_gather_pairs(st, first, end, 512);
            htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_A_PREP, i);
        }
    }
    if (st->scatter.count) {
        const unsigned pairs = (st->scatter.count+1)/2;
        const unsigned first = 2*(pairs*i/n), end = hex_smin(st->scatter.count, 2*(pairs*(i+1)/n));
        if (first < end) {
            htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_O_PROC, i);
            if (st->scale) moe_store_pairs(st, first, end, 2048, true);
            else if (st->dst->ne[0] == 2048) moe_store_pairs(st, first, end, 2048, false);
            else moe_store_pairs(st, first, end, 512, false);
            htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_O_PROC, i);
        }
    }
}

static inline void moe_dma_start(struct htp_context * ctx, const struct htp_tensor * w, void * raw,
                                 const struct htp_mm_kernel_params * kp, unsigned expert) {
    struct htp_thread_trace * tr = &ctx->trace[0];
    const uint32_t t = tr->summary ? hex_get_cycles() : 0;
    dma_queue_push(ctx->dma[0], dma_make_data(raw, w->data + expert*w->nb[2]),
                   kp->aligned_tile_size, kp->tile_size, kp->tile_size, 1024);
    if (tr->summary) tr->moe_push += (uint32_t)hex_get_cycles() - t;
}

static void moe_single(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kp,
                       tiled_dequant_task_fn_t dequant, void **raw, __fp16 **weight,
                       __fp16 **a, __fp16 **out, __fp16 *scales) {
    struct htp_context * ctx = octx->ctx;
    const struct htp_moe_map * map = ctx->moe_map;
    const struct htp_tensor * w = octx->src[0];
    const unsigned k = w->ne[0], n = w->ne[1], hvx = octx->n_hvx;
    const struct moe_block * blocks = map->blocks;
    struct htp_thread_trace * tr = &ctx->trace[0];
    hmx_matmul_job_t job[3];
    struct moe_stage st = {
        .rows = map->rows, .act = octx->src[1], .dst = octx->dst,
        .scale = octx->src[3] ? (const float *)octx->src[3]->data : NULL,
        .dq = {
            .n_tasks = hvx, .n_tot_tiles = 1024, .n_tiles_per_task = hmx_ceil_div(1024, hvx),
            .task_fn = dequant, .n_cols = n, .k_block = k,
            .row_stride = htp_tensor_get_row_size(w->type,k), .weight_type = w->type,
            .n_k_tiles = k/32, .n_weight_tiles = k/32, .n_k_tiles_div = init_fastdiv_values(k/32),
            .tile_size = kp->tile_size, .aligned_tile_size = kp->aligned_tile_size,
        },
    };
    tr->moe_weighted = st.scale != NULL;
    unsigned s = 0, retired = 0;
    moe_dma_start(ctx,w,raw[0],kp,blocks[0].expert);
    for (unsigned i = 0; i < map->nblocks; ++i) {
        const struct moe_block block = blocks[i];
        const bool expand = !i || blocks[i-1].expert != block.expert;
        if (expand && i) s ^= 1;
        // After a three-job burst two older jobs can still reference the
        // same slot. Drain one separately before the combined stage.
        if (expand && i-retired == 3 && blocks[i-2].expert != blocks[i-1].expert) {
            hmx_queue_pop(ctx->hmx_queue);
            st.expand = false;
            st.gather.count = 0;
            st.output = out[retired%3];
            st.scatter = blocks[retired++];
            work_queue_run(ctx->hvx_queue, moe_stage_worker, &st, hvx);
        }
        st.expand = expand;
        st.input = a[i%3];
        st.gather = block;
        st.scatter.count = 0;
        // Adjacent blocks of a hot expert share one immutable expanded W.
        // On a change of W, retire the older weight slot before writing it.
        if (i-retired == 3 || (expand && i-retired == 2)) {
            hmx_queue_pop(ctx->hmx_queue);
            st.output = out[retired%3];
            st.scatter = blocks[retired++];
        }
        if (expand) {
            const uint32_t t = tr->summary ? hex_get_cycles() : 0;
            st.dq.src = (const uint8_t *)dma_queue_pop(ctx->dma[0]).dst;
            if (tr->summary) tr->moe_wait += (uint32_t)hex_get_cycles() - t;
            st.dq.dst = weight[s];
            unsigned next = i+1;
            while (next < map->nblocks && blocks[next].expert == block.expert) ++next;
            if (next < map->nblocks) moe_dma_start(ctx,w,raw[s^1],kp,blocks[next].expert);
            ++tr->moe_expansions;
        }
        work_queue_run(ctx->hvx_queue, moe_stage_worker, &st, hvx);
        hmx_matmul_job_init(&job[i%3],out[i%3],a[i%3],weight[s],scales,
                            (block.count+31)/32,n/32,k/32);
        hmx_queue_push(ctx->hmx_queue,hmx_queue_make_desc(hmx_matmul_worker_fn,&job[i%3]));
        ++tr->moe_jobs;
        if (i+1-retired > tr->moe_depth) tr->moe_depth = i+1-retired;
    }
    st.expand = false;
    st.gather.count = 0;
    while (retired < map->nblocks) {
        hmx_queue_pop(ctx->hmx_queue);
        st.output = out[retired%3];
        st.scatter = blocks[retired++];
        work_queue_run(ctx->hvx_queue, moe_stage_worker, &st, hvx);
    }
}

static bool hmx_moe_pipeline(struct htp_ops_context * octx, unsigned nw) {
    struct htp_context * ctx = octx->ctx;
    const struct htp_mm_kernel_params * kp = (const struct htp_mm_kernel_params *) octx->kernel_params;
    if (nw < 1 || nw > 2 || ctx->mdev.count > 1 || !ctx->hmx_queue || !octx->n_hvx) return false;
    const struct htp_tensor * act = octx->src[nw];
    const struct htp_tensor * ids = octx->src[nw+1];
    const struct htp_tensor * w = octx->src[0];
    const unsigned k = w->ne[0], n = w->ne[1], type = w->type;
    const bool up = k == 2048 && n == 512 && act->ne[1] == 1;
    const bool down = k == 512 && n == 2048 && act->ne[1] == MOE_TOP && nw == 1;
    if ((!up && !down) || (type != HTP_TYPE_IQ2_XXS && type != HTP_TYPE_Q2_K) ||
        kp->tile_size != htp_tensor_get_tile_size(type) ||
        kp->aligned_tile_size != htp_tensor_get_tile_padded_size(type) ||
        htp_tensor_is_extended(act) || htp_tensor_is_extended(ids) ||
        act->type != HTP_TYPE_F32 || act->ne[0] != k || act->ne[2] != ids->ne[1] || act->ne[3] != 1 ||
        act->nb[0] != sizeof(float) || !hex_is_aligned((void *) act->data, VLEN) ||
        ids->type != HTP_TYPE_I32 || ids->ne[0] != MOE_TOP || ids->nb[0] != sizeof(int32_t) ||
        ids->ne[1] < 1024 || ids->ne[1] > MOE_TOKENS || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
    const unsigned tiles = (k / 32) * (n / 32);
    for (unsigned p = 0; p < nw; ++p) {
        const struct htp_tensor * wp = octx->src[p];
        const struct htp_tensor * d = octx->dsts[p];
        if (!wp || !d || !htp_tensor_is_tiled(wp) || wp->type != type ||
            wp->ne[0] != k || wp->ne[1] != n || wp->ne[2] != MOE_EXPERTS || wp->ne[3] != 1 ||
            wp->nb[2] < tiles * kp->tile_size || htp_tensor_is_extended(d) || d->type != HTP_TYPE_F32 ||
            d->ne[0] != n || d->ne[1] != MOE_TOP || d->ne[2] != ids->ne[1] || d->ne[3] != 1 ||
            d->nb[0] != sizeof(float) || !hex_is_aligned((void *) d->data, VLEN)) return false;
    }
    tiled_dequant_task_fn_t dequant = hmx_get_dequant_worker_fn(type, true);
    if (!dequant) return false;

    uint8_t * ptr = (uint8_t *) ctx->vtcm_base;
    const size_t lut_bytes = htp_mm_hmx_lut_bytes(type);
    const size_t raw_bytes = tiles * kp->aligned_tile_size;
    const unsigned block_size = nw == 1 ? MOE_BLOCK : 256;
    const unsigned slots = nw == 1 ? 3 : 2;
    const size_t budget = 2*(raw_bytes + k*n*sizeof(__fp16)) +
        slots*block_size*(k+n)*sizeof(__fp16) + HTP_MM_HMX_TILE_SIZE + lut_bytes;
    if (budget > ctx->vtcm_size) return false;
    if (nw == 1 && (!htp_tensor_is_contiguous(octx->dst, 4) ||
        act->nb[1] % VLEN || act->nb[2] % VLEN)) return false;
    if (!ctx->moe_map) {
        ctx->moe_map = memalign(128, sizeof(*ctx->moe_map));
        if (!ctx->moe_map) return false;
        memset(ctx->moe_map, 0, sizeof(*ctx->moe_map));
    }
    struct htp_moe_map * map = ctx->moe_map;
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, nw);
    if (!moe_plan(map, ids, block_size)) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, nw);
        return false;
    }
    void * raw[2];
    __fp16 * weight[2], * a[3], * out[3];
    hmx_matmul_job_t job[2];
    for (unsigned s = 0; s < 2; ++s) {
        raw[s] = vtcm_seq_alloc(&ptr, raw_bytes);
        weight[s] = (__fp16 *) vtcm_seq_alloc(&ptr, k * n * sizeof(__fp16));
    }
    for (unsigned s = 0; s < slots; ++s) {
        a[s] = (__fp16 *) vtcm_seq_alloc(&ptr, block_size * k * sizeof(__fp16));
        out[s] = (__fp16 *) vtcm_seq_alloc(&ptr, block_size * n * sizeof(__fp16));
    }
    __fp16 * scales = (__fp16 *) vtcm_seq_alloc(&ptr, HTP_MM_HMX_TILE_SIZE);
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    if (lut_bytes) iq2xxs_lut_copy(vtcm_seq_alloc(&ptr, lut_bytes));
    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, nw);

    if (nw == 1) {
        moe_single(octx,kp,dequant,raw,weight,a,out,scales);
        return true;
    }
    const unsigned hvx = octx->n_hvx;
    const struct fastdiv_values div = init_fastdiv_values(k / 32);
    const unsigned count = nw * map->nblocks;
    dma_queue * dma = ctx->dma[0];
    // Pipeline prologue. A raw DMA slot becomes free as soon as HVX has
    // expanded it, independently of HMX reading its FP16 weight slot.
    dma_queue_push(dma, dma_make_data(raw[0], w->data + map->blocks[0].expert * w->nb[2]),
                   kp->aligned_tile_size, kp->tile_size, kp->tile_size, tiles);
    for (unsigned i = 0; i <= count; ++i) {
        if (i < count) {
            const unsigned s = i & 1, b = i / nw;
            const struct moe_block block = map->blocks[b];
            const unsigned m = hex_align_up(block.count, 32);
            // Gate and up share A. Its slot changes per block, not per job.
            if (i % nw == 0) {
                transfer_activation_chunk_gathered_threaded(ctx, a[b&1], (const float *) act->data,
                    0, m, k, map->rows + block.start, 0, 1, act->ne[1], act->nb[1], act->nb[2],
                    block.count, hvx, k);
            }
            void * packed = (void *) dma_queue_pop(dma).dst;
            if (i+1 < count) {
                const struct htp_tensor * next = octx->src[(i+1) % nw];
                const unsigned e = map->blocks[(i+1) / nw].expert;
                dma_queue_push(dma, dma_make_data(raw[s^1], next->data + e * next->nb[2]),
                               kp->aligned_tile_size, kp->tile_size, kp->tile_size, tiles);
            }
            dequantize_tiled_weight_chunk_to_fp16_tiles(ctx, weight[s], packed, n, k,
                htp_tensor_get_row_size(type, k), type, k/32, div, dequant, hvx);
            hmx_matmul_job_init(&job[s], out[s], a[b&1], weight[s], scales, m/32, n/32, k/32);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job[s]));
        }
        // Retire one job behind submission, including the final drain.
        if (i) {
            const unsigned prev = i-1;
            const struct moe_block block = map->blocks[prev / nw];
            const struct htp_tensor * d = octx->dsts[prev % nw];
            hmx_queue_pop(ctx->hmx_queue);
            transfer_output_chunk_scattered_threaded(ctx, (float *) d->data, out[prev&1],
                0, hex_align_up(block.count, 32), n, map->rows + block.start, 0, 1,
                d->nb[1], d->nb[2], block.count, hvx);
        }
    }
    return true;
}
