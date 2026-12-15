#include "llama-memory-hybrid-iswa.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-context.h"

//
// llama_memory_hybrid_iswa
//

// the archs whose graphs build the attention of a ubatch per segment
static bool llama_attn_segments_arch(llm_arch arch) {
    return arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP;
}

static bool llama_attn_segments_off() {
    const char * env = getenv("LLAMA_ATTN_SEGMENTS");
    return env && atoi(env) == 0;
}

llama_memory_hybrid_iswa::llama_memory_hybrid_iswa(
        const llama_model & model,
                      bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   swa_full,
                 uint32_t   kv_size,
                 uint32_t   n_ubatch,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr) :
    segmented(llama_attn_segments_arch(model.arch) && !llama_attn_segments_off()),
    hparams(model.hparams),
    mem_attn(new llama_kv_cache_iswa(
        model,
        no_alloc,
        type_k,
        type_v,
        v_trans,
        offload,
        swa_full,
        unified,
        kv_size,
        n_seq_max,
        n_ubatch,
        nullptr,
        filter_attn == nullptr ?
            [&](int32_t il) { return !hparams.is_recr(il); }
            : filter_attn,
        nullptr,
        nullptr
    )),
    mem_recr(new llama_memory_recurrent(
        model,
        no_alloc,
        type_r,
        type_s,
        offload,
        rs_size,
        n_seq_max,
        n_rs_seq,
        filter_recr == nullptr ?
            [&](int32_t il) { return hparams.is_recr(il); }
            : filter_recr
    )) {}

llama_ubatch llama_memory_hybrid_iswa::split_next(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all, bool any_seqs, uint32_t n_seqs_max) const {
    if (embd_all) {
        // if all tokens are output, split by sequence
        return balloc.split_seq(n_ubatch);
    }

    // [TAG_RECURRENT_ROLLBACK_SPLITS]
    // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
    //   so that the rollback snapshots remain valid
    const uint32_t n_rs_seq = mem_recr->n_rs_seq;

    const uint32_t n_keep_tail = n_rs_seq > 0 ? n_rs_seq + 1 : 0;

    if (any_seqs && mem_recr->rs_ragged) {
        // sequences of different lengths share a ubatch
        return balloc.split_ragged(n_ubatch, n_seqs_max, n_keep_tail);
    }

    // sequential sequence ids only where the attention cache needs them for its streams
    return balloc.split_equal(n_ubatch, !any_seqs, n_keep_tail, n_seqs_max);
}

// any_seqs: the attention takes any sequences in a ubatch (a unified cache, or segments)
// n_seqs_max: most sequence sets of a ubatch
std::vector<llama_ubatch> llama_memory_hybrid_iswa::split(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all, bool any_seqs, uint32_t n_seqs_max) const {
    balloc.split_reset();

    std::vector<llama_ubatch> ubatches;
    while (true) {
        llama_ubatch ubatch = split_next(balloc, n_ubatch, embd_all, any_seqs, n_seqs_max);
        if (ubatch.n_tokens == 0) {
            break;
        }
        ubatches.push_back(std::move(ubatch)); // NOLINT
    }
    return ubatches;
}

// a segment holds sequence sets with one sequence id each
static bool llama_ubatches_segmentable(const std::vector<llama_ubatch> & ubatches) {
    for (const llama_ubatch & ubatch : ubatches) {
        if (ubatch.n_seqs_unq != ubatch.n_seqs) {
            return false;
        }
    }
    return true;
}

static std::vector<std::vector<llama_ubatch_segment>> llama_ubatches_split_segments(const std::vector<llama_ubatch> & ubatches) {
    std::vector<std::vector<llama_ubatch_segment>> segments;
    for (const llama_ubatch & ubatch : ubatches) {
        segments.push_back(llama_ubatch_split_segments(ubatch));
    }
    return segments;
}

// A segment adds the nodes of one attention to every layer of the graph. A ubatch with more segments than this is
// split again with at most as many sequence sets, which bounds the nodes of its graph: llama_context::graph_max_nodes
// budgets them from get_n_segments_max.
static constexpr uint32_t LLAMA_ATTN_SEGMENTS_MAX = 16;

static bool llama_segments_fit(const std::vector<std::vector<llama_ubatch_segment>> & segments) {
    for (const auto & of_ubatch : segments) {
        if (of_ubatch.size() > LLAMA_ATTN_SEGMENTS_MAX) {
            return false;
        }
    }
    return true;
}

static std::vector<llama_ubatch> llama_segment_ubatches(const std::vector<std::vector<llama_ubatch_segment>> & segments) {
    std::vector<llama_ubatch> ubatches;
    for (const auto & of_ubatch : segments) {
        for (const llama_ubatch_segment & segment : of_ubatch) {
            ubatches.push_back(segment.ubatch);
        }
    }
    return ubatches;
}

llama_memory_context_ptr llama_memory_hybrid_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        // follow the recurrent pattern for creating the ubatch splits
        // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
        const bool unified = (mem_attn->get_base()->get_n_stream() == 1);

        bool in_segments = segmented && !unified;

        std::vector<llama_ubatch> ubatches = split(balloc, n_ubatch, embd_all, unified || in_segments, UINT32_MAX);
        if (in_segments && !llama_ubatches_segmentable(ubatches)) {
            in_segments = false;
            ubatches    = split(balloc, n_ubatch, embd_all, unified, UINT32_MAX);
        }

        // the segments of the ubatches, split once: again only when a ubatch has too many and the batch is split anew
        std::vector<std::vector<llama_ubatch_segment>> segments;
        if (in_segments) {
            segments = llama_ubatches_split_segments(ubatches);
        }
        if (in_segments && !llama_segments_fit(segments)) {
            ubatches = split(balloc, n_ubatch, embd_all, true, LLAMA_ATTN_SEGMENTS_MAX);
            segments = llama_ubatches_split_segments(ubatches);
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!mem_recr->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the attention cache takes the ubatches, or the segments of all of them in their order
        const std::vector<llama_ubatch> ubatches_attn = in_segments ? llama_segment_ubatches(segments) : ubatches;

        // prepare the attention cache (iswa version returns both base and swa slot infos)
        auto sinfos_base = mem_attn->get_base()->prepare(ubatches_attn);
        if (sinfos_base.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention base ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        auto sinfos_swa = mem_attn->get_swa()->prepare(ubatches_attn);
        if (sinfos_swa.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention swa ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        if (in_segments) {
            return std::make_unique<llama_memory_hybrid_iswa_context>(
                    this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches), std::move(segments));
        }

        return std::make_unique<llama_memory_hybrid_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_iswa::init_full() {
    return std::make_unique<llama_memory_hybrid_iswa_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_iswa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_iswa_context>(this, lctx, optimize);
}

bool llama_memory_hybrid_iswa::get_any_seqs() const {
    return mem_attn->get_base()->get_n_stream() == 1 || segmented;
}

uint32_t llama_memory_hybrid_iswa::get_n_segments_max() const {
    const bool unified = mem_attn->get_base()->get_n_stream() == 1;
    return segmented && !unified ? LLAMA_ATTN_SEGMENTS_MAX : 1;
}

bool llama_memory_hybrid_iswa::get_ragged() const {
    // see init_batch: the ragged split needs an attention that takes any sequences in a ubatch
    return get_any_seqs() && mem_recr->rs_ragged;
}

bool llama_memory_hybrid_iswa::get_can_shift() const {
    // Shifting is trivially supported for recurrent
    return mem_attn->get_can_shift();
}

void llama_memory_hybrid_iswa::clear(bool data) {
    mem_attn->clear(data);
    mem_recr->clear(data);
}

bool llama_memory_hybrid_iswa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // Try removing from the recurrent cache first since it may fail. If it does
    // fail, the cache will not have been mutated.
    if (!mem_recr->seq_rm(seq_id, p0, p1)) {
        return false;
    }
    return mem_attn->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_iswa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_recr->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_hybrid_iswa::seq_keep(llama_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_recr->seq_keep(seq_id);
}

void llama_memory_hybrid_iswa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_recr->seq_add(seq_id, p0, p1, shift);
}

void llama_memory_hybrid_iswa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_recr->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_hybrid_iswa::seq_pos_min(llama_seq_id seq_id) const {
    // the min of the total cache is the max of the two caches' min values
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}

llama_pos llama_memory_hybrid_iswa::seq_pos_max(llama_seq_id seq_id) const {
    // the max of the total cache is the min of the two caches' max values
    return std::min(mem_attn->seq_pos_max(seq_id), mem_recr->seq_pos_max(seq_id));
}

uint32_t llama_memory_hybrid_iswa::seq_token_count(llama_seq_id seq_id) const {
    return std::max(
        mem_attn->seq_token_count(seq_id),
        mem_recr->seq_token_count(seq_id));
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_iswa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown();
    for (const auto & buft_size : mem_recr->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

void llama_memory_hybrid_iswa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    mem_attn->state_write(io, seq_id, flags);
    mem_recr->state_write(io, seq_id, flags);
}

void llama_memory_hybrid_iswa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    try {
        mem_attn->state_read(io, seq_id, flags);
        mem_recr->state_read(io, seq_id, flags);
    } catch (...) {
        // a failed restore drops the sequence from every cache
        mem_attn->state_clear(seq_id);
        mem_recr->state_clear(seq_id);

        throw;
    }
}

llama_kv_cache_iswa * llama_memory_hybrid_iswa::get_mem_attn() const {
    return mem_attn.get();
}

llama_memory_recurrent * llama_memory_hybrid_iswa::get_mem_recr() const {
    return mem_recr.get();
}

//
// llama_memory_hybrid_iswa_context
//

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(llama_memory_status status) : status(status) {}

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(llama_memory_hybrid_iswa * mem) :
    ctx_attn(mem->get_mem_attn()->init_full()),
    ctx_recr(mem->get_mem_recr()->init_full()),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(
        llama_memory_hybrid_iswa * mem,
                   llama_context * lctx,
                            bool   optimize) :
    ctx_attn(mem->get_mem_attn()->init_update(lctx, optimize)),
    ctx_recr(mem->get_mem_recr()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(
           llama_memory_hybrid_iswa * mem,
                    slot_info_vec_t   sinfos_base,
                    slot_info_vec_t   sinfos_swa,
          std::vector<llama_ubatch>   ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_attn(new llama_kv_cache_iswa_context(mem->get_mem_attn(), std::move(sinfos_base), std::move(sinfos_swa), this->ubatches)),
    ctx_recr(new llama_memory_recurrent_context(mem->get_mem_recr(), this->ubatches)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(
                         llama_memory_hybrid_iswa * mem,
                                  slot_info_vec_t   sinfos_base,
                                  slot_info_vec_t   sinfos_swa,
                        std::vector<llama_ubatch>   ubatches,
    std::vector<std::vector<llama_ubatch_segment>>  ubatch_segments) :
    ubatches(std::move(ubatches)),
    ctx_recr(new llama_memory_recurrent_context(mem->get_mem_recr(), this->ubatches)),
    status(ctx_recr->get_status()) {
    size_t i_sinfo = 0;
    for (auto & of_ubatch : ubatch_segments) {
        segments.emplace_back();
        for (llama_ubatch_segment & seg : of_ubatch) {
            segments.back().push_back({ seg.i_token, seg.ubatch, std::make_unique<llama_kv_cache_iswa_context>(
                    mem->get_mem_attn(), slot_info_vec_t { sinfos_base[i_sinfo] }, slot_info_vec_t { sinfos_swa[i_sinfo] },
                    std::vector<llama_ubatch> { seg.ubatch }) });
            ++i_sinfo;
        }
    }
}

bool llama_memory_hybrid_iswa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (ctx_attn) {
        ctx_attn->next();
    }
    ctx_recr->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_hybrid_iswa_context::apply_attn() {
    if (ctx_attn) {
        return ctx_attn->apply();
    }

    bool res = true;
    for (segment & seg : segments[i_next]) {
        res = res & seg.ctx->apply();
    }
    return res;
}

bool llama_memory_hybrid_iswa_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & apply_attn();
    res = res & ctx_recr->apply();

    return res;
}

llama_memory_status llama_memory_hybrid_iswa_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_hybrid_iswa_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);
    return ubatches[i_next];
}

const llama_kv_cache_iswa_context * llama_memory_hybrid_iswa_context::get_attn() const {
    return get_attn(0);
}

uint32_t llama_memory_hybrid_iswa_context::get_n_segments() const {
    return segments.empty() ? 1 : (uint32_t) segments[i_next].size();
}

const llama_kv_cache_iswa_context * llama_memory_hybrid_iswa_context::get_attn(uint32_t i) const {
    if (segments.empty()) {
        return static_cast<const llama_kv_cache_iswa_context *>(ctx_attn.get());
    }
    return segments[i_next][i].ctx.get();
}

const llama_ubatch * llama_memory_hybrid_iswa_context::get_segment_ubatch(uint32_t i) const {
    return segments.empty() ? nullptr : &segments[i_next][i].ubatch;
}

uint32_t llama_memory_hybrid_iswa_context::get_segment_row(uint32_t i) const {
    return segments.empty() ? 0 : segments[i_next][i].i_token;
}

const llama_memory_recurrent_context * llama_memory_hybrid_iswa_context::get_recr() const {
    return static_cast<const llama_memory_recurrent_context *>(ctx_recr.get());
}
