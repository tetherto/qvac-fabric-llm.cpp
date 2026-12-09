#include "llama-memory-recurrent.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <thread>

//
// llama_memory_recurrent
//

// whether dev can run the deferred gated delta net ops of a layer, as built by build_conv_deferred and build_recurrent_attn
static bool llama_gdn_deferred_supported(ggml_backend_dev_t dev, const llama_hparams & hparams, uint32_t n_rs_seq, bool tree = false,
        bool ragged = false) {
    const int64_t H_v    = hparams.ssm_dt_rank;
    const int64_t S_v    = hparams.ssm_d_inner / H_v;
    const int64_t H_k    = hparams.ssm_n_group;
    const int64_t S_k    = hparams.ssm_d_state;
    const int64_t C      = hparams.ssm_d_inner + 2*H_k*S_k;
    const int64_t d_conv = hparams.ssm_d_conv;
    const int64_t K      = n_rs_seq + 1;

    if (S_k != S_v || H_v % H_k != 0) {
        return false;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ 16*ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    ggml_context * ctx = ctx_ptr.get();

    // ragged: two seqs of one token each in one sequence axis, the rows end with {tok_off, n_tok}
    const int64_t n_s = ragged ? 2 : 1;

    ggml_tensor * rec_idx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, (tree ? 3 + 2*K : 3) + (ragged ? 2 : 0), n_s);

    ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, n_s, 1);
    ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, C);
    ggml_tensor * hist = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K + d_conv - 1)*C, 2*n_s);
    ggml_tensor * conv = ragged ?
        ggml_gdn_conv_deferred_ragged(ctx, x, w, hist, rec_idx, K, 2*H_k, S_k, hparams.f_norm_rms_eps) :
        ggml_gdn_conv_deferred       (ctx, x, w, hist, rec_idx, K, 2*H_k, S_k, hparams.f_norm_rms_eps);

    ggml_tensor * q   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_k, H_k, n_s, 1);
    ggml_tensor * k   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_k, H_k, n_s, 1);
    ggml_tensor * v   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_v, n_s, 1);
    ggml_tensor * g   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H_v, n_s, 1);
    ggml_tensor * b   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H_v, n_s, 1);
    ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H_v, n_s);
    ggml_tensor * rec = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ggml_gated_delta_net_rec_size(S_k, H_k, S_v, H_v, 1, K), 2*n_s);
    ggml_tensor * dt  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_v);
    ggml_tensor * a   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_v);
    ggml_tensor * gdn = ragged ?
        ggml_gated_delta_net_deferred_ragged(ctx, q, k, v, g, b, s, rec, rec_idx, dt, a, K) :
        ggml_gated_delta_net_deferred       (ctx, q, k, v, g, b, s, rec, rec_idx, dt, a, K);

    return ggml_backend_dev_supports_op(dev, conv) && ggml_backend_dev_supports_op(dev, gdn);
}

// whether dev can run the ragged conv and gated delta net ops of a layer, as built by build_layer_attn_linear_ragged
static bool llama_rs_ragged_supported(ggml_backend_dev_t dev, const llama_hparams & hparams) {
    const int64_t H_v    = hparams.ssm_dt_rank;
    const int64_t S_v    = hparams.ssm_d_inner / H_v;
    const int64_t H_k    = hparams.ssm_n_group;
    const int64_t S_k    = hparams.ssm_d_state;
    const int64_t C      = hparams.ssm_d_inner + 2*H_k*S_k;
    const int64_t d_conv = hparams.ssm_d_conv;

    if (S_k != S_v || H_v % H_k != 0) {
        return false;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ 16*ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * off = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);

    ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, 2);
    ggml_tensor * cs   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_conv - 1, C, 1);
    ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, C);
    ggml_tensor * conv = ggml_ssm_conv_ragged(ctx, x, cs, w, off, true);

    ggml_tensor * q   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S_k, H_k, 2);
    ggml_tensor * k   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S_k, H_k, 2);
    ggml_tensor * v   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S_v, H_v, 2);
    ggml_tensor * g   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H_v, 2);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H_v, 2);
    ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H_v, 1);
    ggml_tensor * gdn = ggml_gated_delta_net_ragged(ctx, q, k, v, g, b, s, off);

    return ggml_backend_dev_supports_op(dev, conv) && ggml_backend_dev_supports_op(dev, gdn);
}

llama_memory_recurrent::llama_memory_recurrent(
        const llama_model & model,
                 bool   no_alloc,
                ggml_type   type_r,
                ggml_type   type_s,
                     bool   offload,
                 uint32_t   mem_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
    const layer_filter_cb & filter) : hparams(model.hparams), n_seq_max(n_seq_max), ctxs_bufs(no_alloc) {
    const int32_t n_layer = hparams.n_layer();

    head = 0;
    size = mem_size;
    used = 0;

    this->n_rs_seq = n_rs_seq;
    rs_idx.assign(n_seq_max, 0);

    // the deferred gated delta net commit replaces the per-position ssm state snapshots: the accepted rows of a
    // speculative verify are replayed instead. on by default for qwen4exp where all its layers run on Metal (the backend
    // it was measured on), opt-in with LLAMA_GDN_DEFERRED=1 elsewhere and for the other archs whose graphs implement it;
    // LLAMA_GDN_DEFERRED=0 keeps the snapshots
    {
        const char * env = getenv("LLAMA_GDN_DEFERRED");
        const bool arch_ok  = model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP;
        // the states are offloaded and every layer kept by the filter runs on Metal
        bool all_mtl = offload;
        for (int32_t il = 0; all_mtl && il < n_layer; ++il) {
            if (filter && !filter(il)) {
                continue;
            }
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(model.dev_layer(il));
            all_mtl = reg != nullptr && strcmp(ggml_backend_reg_name(reg), "MTL") == 0;
        }
        const int  mode     = env ? atoi(env) : (model.arch == LLM_ARCH_QWEN4EXP && all_mtl ? 1 : 0);
        // without offload the records live in host memory, so the deferred ops would run on the CPU
        if (!offload && env && mode != 0) {
            LLAMA_LOG_WARN("%s: LLAMA_GDN_DEFERRED is ignored when the recurrent states are not offloaded\n", __func__);
        }
        gdn_deferred = offload && n_rs_seq > 0 && arch_ok && mode != 0;
        // the device of each layer has to run the deferred ops: the cpu cannot update records in device memory
        for (int32_t il = 0; gdn_deferred && il < n_layer; ++il) {
            if (filter && !filter(il)) {
                continue;
            }
            ggml_backend_dev_t dev = model.dev_layer(il);
            if (!llama_gdn_deferred_supported(dev, hparams, n_rs_seq)) {
                if (env) {
                    LLAMA_LOG_WARN("%s: LLAMA_GDN_DEFERRED is ignored, %s does not support the deferred gated delta net ops\n",
                            __func__, ggml_backend_dev_name(dev));
                } else {
                    LLAMA_LOG_INFO("%s: rollback snapshots: %s does not support the deferred gated delta net ops\n",
                            __func__, ggml_backend_dev_name(dev));
                }
                gdn_deferred = false;
            }
        }
        // LLAMA_GDN_DEFERRED=2 keeps gathering the base states (for A/B runs)
        gdn_inplace  = gdn_deferred && mode != 2;

        // tree verify on the replay, for the graphs that verify trees, where every layer's device runs the tree layout
        gdn_tree = gdn_deferred && model.arch == LLM_ARCH_QWEN4EXP;
        for (int32_t il = 0; gdn_tree && il < n_layer; ++il) {
            if (filter && !filter(il)) {
                continue;
            }
            if (!llama_gdn_deferred_supported(model.dev_layer(il), hparams, n_rs_seq, true)) {
                // Metal takes trees of up to 16 tokens; the server then verifies chains (LLAMA_GDN_DEFERRED=0 keeps the
                // snapshots, which verify trees of any size)
                LLAMA_LOG_WARN("%s: no tree verify on the deferred commit: %s does not support its tree layout for "
                        "trees of %u tokens (n_rs_seq + 1)\n",
                        __func__, ggml_backend_dev_name(model.dev_layer(il)), n_rs_seq + 1);
                gdn_tree = false;
            }
        }

        // Metal only: other backends fuse the gdn cache write through a binding that may not alias the state (WebGPU),
        // or match the gathered states in their own fusions (XDNA)
        rs_inplace = all_mtl && !gdn_deferred && n_rs_seq == 0 && mem_size == 1;
        if (gdn_deferred) {
            const int64_t H_v = hparams.ssm_dt_rank;
            const int64_t S_v = hparams.ssm_d_inner / H_v;
            gdn_rec_size = ggml_gated_delta_net_rec_size(hparams.ssm_d_state, hparams.ssm_n_group, S_v, H_v, 1, n_rs_seq + 1);
            GGML_ASSERT((int64_t) hparams.n_embd_s() == S_v * S_v * H_v);
        }
    }

    // ragged ubatches, on by default for the archs whose graphs implement them. LLAMA_RS_RAGGED=0 turns them off.
    // speculative rollback (n_rs_seq > 0) keeps the equal split, which its snapshots rely on, except with the deferred
    // commit of qwen4exp, whose records follow the tokens of each seq (ggml_gated_delta_net_deferred_ragged)
    {
        const char * env = getenv("LLAMA_RS_RAGGED");
        const bool arch_ok  = model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE;
        const bool deferred = model.arch == LLM_ARCH_QWEN4EXP && gdn_deferred;
        rs_ragged = ((n_rs_seq == 0 && arch_ok) || deferred) && !(env && atoi(env) == 0);
        for (int32_t il = 0; rs_ragged && il < n_layer; ++il) {
            if (filter && !filter(il)) {
                continue;
            }
            ggml_backend_dev_t dev = offload ? model.dev_layer(il) : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (deferred ? !llama_gdn_deferred_supported(dev, hparams, n_rs_seq, gdn_tree, true) : !llama_rs_ragged_supported(dev, hparams)) {
                LLAMA_LOG_INFO("%s: ragged ubatches disabled, %s does not support the ragged conv and gated delta net ops\n",
                        __func__, ggml_backend_dev_name(dev));
                rs_ragged = false;
            }
        }
    }

    rec_slot.assign(mem_size, 0);
    rec_rows.assign(mem_size, 0);
    if (gdn_tree) {
        rec_tree.assign(mem_size, 0);
        rec_plen.assign(mem_size, -1);
        rec_path.assign((size_t) mem_size * (n_rs_seq + 1), 0);
        rec_par .assign((size_t) mem_size * (n_rs_seq + 1), 0);
    }

    cells.clear();
    cells.resize(mem_size);

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                // r and s per layer, plus the separate PLE conv row and the gated delta net records
                /*.mem_size   =*/ size_t(5u*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    r_l.resize(n_layer);
    s_l.resize(n_layer);
    p_l.resize(n_layer);
    d_l.resize(n_layer);
    h_l.resize(n_layer);

    for (int i = 0; i < n_layer; i++) {
        if (filter && !filter(i)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: skipped\n", __func__, i);
            continue;
        }

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(i);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s, layer %3d: dev = %s\n", __func__, i, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for rs cache");
        }

        const uint32_t n_rows = mem_size * (1 + n_rs_seq);
        // with the deferred commit neither the conv nor the ssm state needs rollback snapshots
        const uint32_t n_rows_s = gdn_deferred ? mem_size : n_rows;
        ggml_tensor * r = ggml_new_tensor_2d(ctx, type_r, hparams.n_embd_r(), n_rows_s);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(), n_rows_s);
        ggml_format_name(r, "cache_r_l%d", i);
        ggml_format_name(s, "cache_s_l%d", i);
        r_l[i] = r;
        s_l[i] = s;

        if (gdn_deferred) {
            GGML_ASSERT(type_s == GGML_TYPE_F32);
            ggml_tensor * d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gdn_rec_size, 2 * mem_size);
            ggml_format_name(d, "cache_d_l%d", i);
            d_l[i] = d;

            GGML_ASSERT(type_r == GGML_TYPE_F32);
            const int64_t n_hist = (int64_t) (n_rs_seq + hparams.ssm_d_conv) * gdn_conv_channels();
            ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hist, 2 * mem_size);
            ggml_format_name(h, "cache_h_l%d", i);
            h_l[i] = h;
        }

        // the PLE history needs its own row: Meta must mirror it while the delta-net conv state next door stays split
        if (hparams.ple_conv_state() > 0 && hparams.is_ple(i)) {
            ggml_tensor * p = ggml_new_tensor_2d(ctx, type_r, hparams.ple_conv_state(), n_rows);
            ggml_format_name(p, "cache_ple_r_l%d", i);
            p_l[i] = p;
            ple_planes = n_rs_seq > 0;
        }
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "rs cache");

        LLAMA_LOG_INFO("%s: %10s RS buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (is_empty()) {
        if (n_rs_seq > 0) {
            n_rs_seq = 0;
            LLAMA_LOG_INFO("%s: disabling rollback snapshots because the memory module is empty\n", __func__);
        }
    }

    {
        const size_t memory_size_r = size_r_bytes();
        const size_t memory_size_s = size_s_bytes();
        const size_t memory_size_p = size_p_bytes();

        if (gdn_deferred) {
            LLAMA_LOG_INFO("%s: deferred gated delta net commit, records: %7.2f MiB\n", __func__, size_d_bytes() / (1024.0f * 1024.0f));
            GGML_ASSERT(hparams.n_embd_r() == (hparams.ssm_d_conv - 1) * gdn_conv_channels());
        }

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u seqs %2u rs_seq), R (%s): %7.2f MiB, S (%s): %7.2f MiB, P (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_r + memory_size_s + memory_size_p) / (1024.0f * 1024.0f), mem_size, n_layer, n_seq_max, n_rs_seq,
                ggml_type_name(type_r), (float)memory_size_r / (1024.0f * 1024.0f),
                ggml_type_name(type_s), (float)memory_size_s / (1024.0f * 1024.0f),
                ggml_type_name(type_r), (float)memory_size_p / (1024.0f * 1024.0f));
    }
}

void llama_memory_recurrent::clear(bool data) {
    for (int32_t i = 0; i < (int32_t) size; ++i) {
        cells[i].pos = -1;
        cells[i].seq_id.clear();
        cells[i].src = -1;
        cells[i].tail = -1;
        cells[i].rs_max = 0;
        cells[i].rs_tree = -1;
    }

    head = 0;
    used = 0;

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }

    std::fill(rs_idx.begin(), rs_idx.end(), 0);
    std::fill(rec_slot.begin(), rec_slot.end(), 0);
    std::fill(rec_rows.begin(), rec_rows.end(), 0);
    std::fill(rec_tree.begin(), rec_tree.end(), 0);
    std::fill(rec_plen.begin(), rec_plen.end(), -1);
}

// the tokens after the last accepted one, which seq_rm rolls back
static int32_t tree_accept_rollback(const std::vector<bool> & keep) {
    int32_t b = (int32_t) keep.size() - 1;
    while (b > 0 && !keep[b]) {
        --b;
    }
    return (int32_t) keep.size() - 1 - b;
}

bool llama_memory_recurrent::tree_accept_check(llama_seq_id seq_id, const std::vector<bool> & keep, llama_pos pos_last) const {
    GGML_UNUSED(pos_last);

    if (seq_id < 0 || seq_id >= (int64_t) size || keep.empty() || !keep[0]) {
        return false;
    }
    const int32_t tail_id = cells[seq_id].tail;
    if (tail_id < 0) {
        return false;
    }
    const auto & cell = cells[tail_id];

    const int32_t rollback = tree_accept_rollback(keep);
    // the PLE conv history (qwen4exp) keeps its rollback snapshots with the deferred commit too
    if (rollback > (int32_t) n_rs_seq || ((!gdn_deferred || ple_planes) && rollback > (int32_t) cell.rs_max)) {
        LLAMA_LOG_ERROR("%s: no rollback slot for token %d of a tree of %zu\n", __func__,
                (int32_t) keep.size() - 1 - rollback, keep.size());
        return false;
    }

    // the deferred commit replays the accepted path (the kept tokens, root first: a parent comes before its children),
    // so the mask has to be one root-to-node path of the tree that the last ubatch verified
    if (gdn_tree) {
        const uint32_t K = n_rs_seq + 1;
        if (!rec_tree[tail_id] || keep.size() != rec_rows[tail_id]) {
            LLAMA_LOG_ERROR("%s: the last ubatch of seq %d was not a tree of %zu tokens\n", __func__, seq_id, keep.size());
            return false;
        }
        const int32_t * par = rec_par.data() + (size_t) tail_id * K;
        int32_t prev = 0;
        for (size_t i = 1; i < keep.size(); ++i) {
            if (!keep[i]) {
                continue;
            }
            if (par[i] != prev) {
                LLAMA_LOG_ERROR("%s: token %zu is kept but its parent %d is not the previous kept token %d\n",
                        __func__, i, par[i], prev);
                return false;
            }
            prev = (int32_t) i;
        }
    }

    return true;
}

bool llama_memory_recurrent::tree_accept(llama_seq_id seq_id, const std::vector<bool> & keep, llama_pos pos_last) {
    if (!tree_accept_check(seq_id, keep, pos_last)) {
        return false;
    }

    const int32_t tail_id = cells[seq_id].tail;
    const uint32_t K = n_rs_seq + 1;

    // seq_rm(seq_id, pos_last + 1, -1) rolls back cell.pos - pos_last tokens, which reads the slot of the last accepted token
    cells[tail_id].pos = pos_last + tree_accept_rollback(keep);
    cells[tail_id].rs_tree = tree_accept_rollback(keep);

    if (gdn_tree) {
        int32_t n = 0;
        for (size_t i = 0; i < keep.size(); ++i) {
            if (keep[i]) {
                rec_path[(size_t) tail_id * K + n++] = (int32_t) i;
            }
        }
        rec_plen[tail_id] = n;
    }

    return true;
}

bool llama_memory_recurrent::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    uint32_t new_head = size;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id >= this->n_seq_max) {
        LLAMA_LOG_ERROR("%s: invalid seq_id (%d) - larger than n_seq_max (%d)\n", __func__, seq_id, this->n_seq_max);
        return false;
    }

    const bool rm_all = p0 == 0 && p1 == std::numeric_limits<llama_pos>::max();
    if (rm_all) {
        set_rs_idx(seq_id, 0);
    }

    // models like Mamba or RWKV can't have a state partially erased at the end
    // of the sequence because their state isn't preserved for previous tokens
    if (seq_id >= (int64_t) size) {
        // could be fatal
        return false;
    }
    if (0 <= seq_id) {
        int32_t & tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];

            // partial rollback via per-token snapshot index (bounded by the snapshots of the last ubatch)
            if (0 < p0 && p0 <= cell.pos && p1 > cell.pos) {
                // a cell shared by several sequences cannot move back for only one of them
                if (cell.seq_id.size() > 1) {
                    return false;
                }
                // the filter kept no layer (e.g. an MTP draft context), so only the position moves back
                if (is_empty()) {
                    cell.pos = p0 - 1;
                    return true;
                }
                const llama_pos rollback = cell.pos - (p0 - 1);
                // pending rollback is single-use
                const bool pending = rs_idx[seq_id] != 0;
                // snapshots: the bound the last ubatch guarantees (upstream #31368); with the deferred commit only the
                // rows recorded by the last ubatch can be dropped
                // the PLE conv history (qwen4exp) keeps its snapshots with the deferred commit, so it needs both bounds.
                // after an accepted tree only the rollback that tree_accept() set up keeps the PLE window and the replayed
                // path on the same token
                bool in_bound = gdn_deferred
                    ? rollback <= (llama_pos) rec_rows[tail_id] && rollback <= (llama_pos) n_rs_seq
                    : rollback <= (llama_pos) cell.rs_max;
                if (gdn_deferred && ple_planes) {
                    in_bound = in_bound && rollback <= (llama_pos) cell.rs_max;
                }
                if (gdn_tree && rec_tree[tail_id]) {
                    in_bound = in_bound && rollback <= (llama_pos) cell.rs_max && rec_plen[tail_id] >= 0 &&
                        rollback == gdn_tree_rollback(tail_id);
                }
                // the snapshots too: only the rollback that tree_accept() set up reads the accepted token's snapshot
                if (cell.rs_tree >= 0) {
                    in_bound = in_bound && rollback == cell.rs_tree;
                }
                if (!pending && in_bound && rollback >= 1) {
                    set_rs_idx(seq_id, (uint32_t) rollback);
                    cell.pos = p0 - 1;
                    return true;
                }
                return false;
            }
            // invalidate tails which will be cleared
            if (p0 <= cell.pos && cell.pos < p1) {
                tail_id = -1;
            }
        }
    } else {
        // seq_id is negative, then the range should include everything or nothing
        if (p0 != p1 && (p0 != 0 || p1 != std::numeric_limits<llama_pos>::max())) {
            //printf("[DEBUG] inside `llama_memory_recurrent::seq_rm`: `seq_id` is negative, so returning false\n");
            return false;
        }
    }

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].pos >= p0 && cells[i].pos < p1) {
            if (seq_id < 0) {
                cells[i].seq_id.clear();
            } else if (cells[i].has_seq_id(seq_id)) {
                cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cells[i].is_empty()) {
                // keep count of the number of used cells
                if (cells[i].pos >= 0) {
                    used--;
                }
                cells[i].pos = -1;
                cells[i].src = -1;
                if (new_head == size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }

    return true;
}

void llama_memory_recurrent::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id_dst < size && (uint32_t) seq_id_src < size) {
        auto & tail_src = cells[seq_id_src];
        auto & tail_dst = cells[seq_id_dst];
        if (tail_dst.tail >= 0) {
            // clear destination seq_id if it wasn't empty
            auto & cell_dst = cells[tail_dst.tail];

            cell_dst.seq_id.erase(seq_id_dst);
            tail_dst.tail = -1;
            if (cell_dst.seq_id.empty()) {
                cell_dst.pos = -1;
                cell_dst.src = -1;
                used -= 1;
            }
        }
        if (tail_src.tail >= 0) {
            auto & cell_src = cells[tail_src.tail];

            cell_src.seq_id.insert(seq_id_dst);
            tail_dst.tail = tail_src.tail;
        }
    }
}

void llama_memory_recurrent::seq_keep(llama_seq_id seq_id) {
    uint32_t new_head = size;

    for (uint32_t i = 0; i < size; ++i) {
        if ((llama_seq_id) i != seq_id) {
            cells[i].tail = -1;
        }

        if (!cells[i].has_seq_id(seq_id)) {
            if (cells[i].pos >= 0) {
                used--;
            }

            cells[i].pos = -1;
            cells[i].src = -1;
            cells[i].seq_id.clear();

            if (new_head == size){
                new_head = i;
            }
        } else {
            cells[i].seq_id.clear();
            cells[i].seq_id.insert(seq_id);
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }
}

void llama_memory_recurrent::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (shift == 0) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be shifted
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos += shift;
            }
        }
    }
}

void llama_memory_recurrent::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be changed
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos /= d;
            }
        }
    }
}

llama_pos llama_memory_recurrent::seq_pos_min(llama_seq_id seq_id) const {
    llama_pos result = std::numeric_limits<llama_pos>::max();

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::min(result, cells[i].pos);
        }
    }

    if (result == std::numeric_limits<llama_pos>::max()) {
        result = -1;
    }

    return result;
}

llama_pos llama_memory_recurrent::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos result = -1;

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cells[i].pos);
        }
    }

    return result;
}

uint32_t llama_memory_recurrent::seq_token_count(llama_seq_id seq_id) const {
    uint32_t result = 0;

    for (uint32_t i = 0; i < size; ++i) {
        if (seq_id < 0 ? !cells[i].is_empty() : cells[i].has_seq_id(seq_id)) {
            ++result;
        }
    }

    return result;
}

void llama_memory_recurrent::set_rs_idx(llama_seq_id seq_id, uint32_t idx) {
    if (seq_id < 0) {
        std::fill(rs_idx.begin(), rs_idx.end(), 0);
        return;
    }

    assert(n_seq_max == rs_idx.size());

    GGML_ASSERT((uint32_t) seq_id < n_seq_max);
    GGML_ASSERT(idx <= n_rs_seq);

    rs_idx[seq_id] = idx;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_recurrent::memory_breakdown() const {
    return ctxs_bufs.memory_breakdown();
}

llama_memory_context_ptr llama_memory_recurrent::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // TODO: non-sequential equal split can be done if using unified KV cache
                //       for simplicity, we always use sequential equal split for now
                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                ubatch = balloc.split_equal(n_ubatch, true, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        if (!prepare(ubatches)) {
            break;
        }

        return std::make_unique<llama_memory_recurrent_context>(this, std::move(ubatches));
    } while (false);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_recurrent::init_full() {
    return std::make_unique<llama_memory_recurrent_context>(this);
}

llama_memory_context_ptr llama_memory_recurrent::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(lctx);
    GGML_UNUSED(optimize);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

bool llama_memory_recurrent::prepare(const std::vector<llama_ubatch> & ubatches) {
    // simply remember the full state because it is very small for this type of cache
    // TODO: optimize
    auto org_cells = cells;
    auto org_used = used;
    auto org_head = head;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        if (!find_slot(ubatch)) {
            success = false;
            break;
        }
    }

    // restore the original state
    cells = std::move(org_cells);
    used = org_used;
    head = org_head;

    return success;
}

bool llama_memory_recurrent::find_slot(const llama_ubatch & ubatch) {
    const uint32_t n_seqs = ubatch.n_seqs;

    // if we have enough unused cells before the current head ->
    //   better to start searching from the beginning of the cache, hoping to fill it
    if (head > used + 2*n_seqs) {
        head = 0;
    }

    // For recurrent state architectures (like Mamba or RWKV),
    // each cache cell can store the state for a whole sequence.
    // A slot should be always be contiguous.

    // can only process batches with an equal number of new tokens in each sequence, or ragged ones whose
    // sequence sets are contiguous token ranges
    GGML_ASSERT(ubatch.equal_seqs() || ubatch.is_ragged());

    int32_t min = size - 1;
    int32_t max = 0;

    // everything should fit if all seq_ids are smaller than the max
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = ubatch.seq_start(s); // first token of sequence set s
        const uint32_t n_seq_id = ubatch.n_seq_id[i];

        for (uint32_t j = 0; j < n_seq_id; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];

            if (seq_id < 0 || (uint32_t) seq_id >= size) {
                // too big seq_id
                // TODO: would it be possible to resize the cache instead?
                LLAMA_LOG_ERROR("%s: seq_id=%d >= n_seq_max=%u Try using a bigger --parallel value\n", __func__, seq_id, n_seq_max);
                return false;
            }
            if (j > 0) {
                auto & seq = cells[seq_id];
                if (seq.tail >= 0) {
                    auto & cell = cells[seq.tail];
                    // clear cells from seq_ids that become shared
                    // (should not normally happen, but let's handle it anyway)
                    cell.seq_id.erase(seq_id);
                    seq.tail = -1;
                    if (cell.seq_id.empty()) {
                        cell.pos = -1;
                        cell.src = -1;
                        used -= 1;
                    }
                }
            }
        }
    }

#ifndef NDEBUG
    {
        std::vector<int32_t> tails_verif;
        tails_verif.assign(size, -1);
        for (uint32_t i = 0; i < size; ++i) {
            auto & cell = cells[i];
            for (llama_seq_id seq_id : cell.seq_id) {
                if (tails_verif[seq_id] != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tails_verif[seq_id]);
                }
                tails_verif[seq_id] = i;
            }
        }
        for (uint32_t i = 0; i < size; ++i) {
            if (tails_verif[i] != cells[i].tail) {
                LLAMA_LOG_ERROR("%s: wrong tail for seq_id %d, (%d instead of %d)\n", __func__, i, cells[i].tail, tails_verif[i]);
            }
        }
    }
#endif

    // find next empty cell
    uint32_t next_empty_cell = head;

    for (uint32_t i = 0; i < size; ++i) {
        if (next_empty_cell >= size) { next_empty_cell -= size; }
        auto & cell = cells[next_empty_cell];
        if (cell.is_empty()) { break; }
        next_empty_cell += 1;
    }

    // find usable cell range
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = ubatch.seq_start(s);
        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        auto & seq_meta = cells[seq_id];
        bool has_cell = false;
        if (seq_meta.tail >= 0) {
            auto & cell = cells[seq_meta.tail];
            GGML_ASSERT(cell.has_seq_id(seq_id));
            // does this seq_id "own" the cell?
            if (cell.seq_id.size() == 1) { has_cell = true; }
        }
        if (!has_cell) {
            auto & empty_cell = cells[next_empty_cell];
            GGML_ASSERT(empty_cell.is_empty());
            // copy old tail into the empty cell
            if (seq_meta.tail >= 0) {
                auto & orig_cell = cells[seq_meta.tail];
                empty_cell.pos = orig_cell.pos;
                empty_cell.src = orig_cell.src;
                orig_cell.seq_id.erase(seq_id);
                empty_cell.seq_id.insert(seq_id); // will be overwritten
                GGML_ASSERT(!orig_cell.is_empty()); // has at least one remaining seq_id
            }
            seq_meta.tail = next_empty_cell;
            // find next empty cell
            if (s + 1 < n_seqs) {
                for (uint32_t j = 0; j < size; ++j) {
                    next_empty_cell += 1;
                    if (next_empty_cell >= size) { next_empty_cell -= size; }
                    auto & cell = cells[next_empty_cell];
                    if (cell.is_empty()) { break; }
                }
            }
        }
        if (min > seq_meta.tail) { min = seq_meta.tail; }
        if (max < seq_meta.tail) { max = seq_meta.tail; }
    }

    // gather and re-order
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = ubatch.seq_start(s);
        const int32_t dst_id = s + min;
        const int32_t src_id = cells[ubatch.seq_id[i][0]].tail;
        if (dst_id != src_id) {
            auto & dst_cell = cells[dst_id];
            auto & src_cell = cells[src_id];

            // the rollback bound moves too: the cell moved out lands among the extra cells, which build_rs gives
            // their rollback snapshots along with their state
            std::swap(dst_cell.pos, src_cell.pos);
            std::swap(dst_cell.src, src_cell.src);
            std::swap(dst_cell.rs_max, src_cell.rs_max);
            std::swap(dst_cell.rs_tree, src_cell.rs_tree);
            std::swap(dst_cell.seq_id, src_cell.seq_id);

            // swap tails
            for (uint32_t j = 0; j < size; ++j) {
                int32_t & tail = cells[j].tail;
                if (tail == src_id) {
                    tail = dst_id;
                } else if (tail == dst_id) {
                    tail = src_id;
                }
            }
        }
    }

    // update the pos of the used seqs
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = ubatch.seq_start(s);
        const uint32_t n_new = ubatch.seq_len(s);
        const llama_pos last_pos = ubatch.pos[i + n_new - 1];
        const int32_t cell_id = s + min;
        auto & cell = cells[cell_id];

        // a tree (speculative verify) ends at the depth of its last token, see tree_accept()
        if (ubatch.n_pos == 1 && cell.pos >= 0 && !ubatch.is_tree() && last_pos != cell.pos + (llama_pos) n_new) {
            // What should happen when the pos backtracks or skips a value?
            // Clearing the state mid-batch would require special-casing which isn't done.
            LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n",
                __func__, last_pos, cell.pos, ubatch.seq_id[i][0], n_new);
        }
        cell.pos = last_pos;
        cell.rs_max = n_new <= n_rs_seq + 1 ? n_new - 1 : 0;
        cell.rs_tree = -1;
        cell.seq_id.clear();
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];
            cell.seq_id.insert(seq_id);
            cells[seq_id].tail = cell_id;
        }
    }

    // the gather applies the pending rollback of an extra cell (see s_copy), so its snapshots no longer end at its state
    for (int32_t i = min + n_seqs; i <= max; ++i) {
        auto & cell = cells[i];
        if (!cell.is_empty() && rs_idx[*cell.seq_id.begin()] != 0) {
            cell.rs_max = 0;
        }
    }

    // Find first cell without src refs, to use as the zero-ed state
    {
        // TODO: bake-in src refcounts in the cell metadata
        std::vector<int32_t> refcounts(size, 0);
        for (size_t i = 0; i < size; ++i) {
            const int32_t src = cells[i].src;
            if (src >= 0) {
                refcounts[src] += 1;
            }
        }

        rs_z = -1;
        for (int i = min; i <= max; ++i) {
            if (refcounts[i] == 0) {
                rs_z = i;
                break;
            }
        }

        for (int i = min; i <= max; ++i) {
            if (cells[i].src < 0) {
                GGML_ASSERT(rs_z >= 0);
                cells[i].src0 = rs_z;
            } else {
                // Stage the source ids for all used cells to allow correct seq_* behavior
                // and still make these values available when setting the inputs
                cells[i].src0 = cells[i].src;
            }
            cells[i].src = i; // avoid moving or clearing twice
        }
    }

    // allow getting the range of used cells, from head to head + n
    head = min;
    n    = max - min + 1;
    used = std::count_if(cells.begin(), cells.end(),
        [](const mem_cell & cell){ return !cell.is_empty(); });

    // sanity check
    return n >= n_seqs;
}

bool llama_memory_recurrent::get_can_shift() const {
    // shifting the pos is trivial for recurrent models
    return true;
}

bool llama_memory_recurrent::is_empty() const {
    const bool res = ctxs_bufs.empty();
    assert(!res || total_size() == 0);
    return res;
}

size_t llama_memory_recurrent::total_size() const {
    size_t size = 0;
    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_memory_recurrent::size_r_bytes() const {
    size_t size_r_bytes = 0;

    for (const auto & r : r_l) {
        if (r != nullptr) {
            size_r_bytes += ggml_nbytes(r);
        }
    }

    return size_r_bytes;
}

size_t llama_memory_recurrent::size_s_bytes() const {
    size_t size_s_bytes = 0;

    for (const auto & s : s_l) {
        if (s != nullptr) {
            size_s_bytes += ggml_nbytes(s);
        }
    }

    return size_s_bytes;
}

size_t llama_memory_recurrent::size_d_bytes() const {
    size_t size_d_bytes = 0;

    for (const auto & d : d_l) {
        if (d != nullptr) {
            size_d_bytes += ggml_nbytes(d);
        }
    }
    for (const auto & h : h_l) {
        if (h != nullptr) {
            size_d_bytes += ggml_nbytes(h);
        }
    }

    return size_d_bytes;
}

int32_t llama_memory_recurrent::gdn_tree_rollback(uint32_t cell_id) const {
    GGML_ASSERT(gdn_tree && rec_tree[cell_id] && rec_plen[cell_id] > 0);
    return (int32_t) rec_rows[cell_id] - 1 - rec_path[(size_t) cell_id * (n_rs_seq + 1) + rec_plen[cell_id] - 1];
}

std::vector<int32_t> llama_memory_recurrent::gdn_replay_rows(uint32_t cell_id, uint32_t rollback) const {
    if (gdn_tree && rec_tree[cell_id]) {
        // the rollback reads the PLE conv planes of the accepted token; the gated delta net replays the path. seq_rm
        // takes only the rollback to that token (see tree_accept)
        GGML_ASSERT(rec_plen[cell_id] >= 0 && "a tree verify needs llama_memory_tree_accept() before the next ubatch");
        GGML_ASSERT((rollback == 0 || (int32_t) rollback == gdn_tree_rollback(cell_id)) &&
                "a tree verify needs seq_rm(pos_last + 1, -1) after llama_memory_tree_accept()");
        const int32_t * path = rec_path.data() + (size_t) cell_id * (n_rs_seq + 1);
        return std::vector<int32_t>(path, path + rec_plen[cell_id]);
    }

    GGML_ASSERT(rollback <= rec_rows[cell_id]);
    std::vector<int32_t> rows(rec_rows[cell_id] - rollback);
    for (size_t r = 0; r < rows.size(); ++r) {
        rows[r] = (int32_t) r;
    }
    return rows;
}

void llama_memory_recurrent::set_input_gdn_deferred(int32_t * s_copy_base, int32_t * rec_idx, uint32_t n_rs, uint32_t n_seqs, uint32_t n_seq_tokens,
        const int32_t * tree_parent, const int32_t * seq_off) {
    GGML_ASSERT(gdn_deferred);
    // trees: one per seq, the seqs one after another (the equal split), each of at most K tokens
    GGML_ASSERT(!tree_parent || (gdn_tree && n_seq_tokens <= n_rs_seq + 1));
    GGML_ASSERT(!tree_parent || !seq_off);

    const uint32_t K       = n_rs_seq + 1;
    const int64_t  n_idx   = gdn_n_idx();
    const int64_t  n_row   = n_idx + (seq_off ? 2 : 0); // a ragged row ends with {tok_off, n_tok}

    // read everything before the metadata moves on: a cell can be both a source and a destination
    std::vector<uint8_t>  slot_new(n_rs);
    std::vector<uint32_t> rows_new(n_rs);
    std::vector<uint8_t>  tree_new(n_rs, 0);
    std::vector<int32_t>  plen_new(n_rs, -1);
    std::vector<int32_t>  path_new(gdn_tree ? (size_t) n_rs * K : 0, 0);
    std::vector<int32_t>  par_new (gdn_tree ? (size_t) n_rs * K : 0, 0);

    for (uint32_t i = 0; i < n_rs; ++i) {
        const uint32_t cell_id = head + i;
        const auto &   cell    = cells[cell_id];
        const int32_t  src0    = cell.src0;

        s_copy_base[i] = src0;

        // the pending rollback applies to extra cells too: s_copy() consumes it for every cell
        uint32_t rollback = 0;
        if (!cell.seq_id.empty()) {
            const llama_seq_id seq = *cell.seq_id.begin();
            if (seq >= 0 && (size_t) seq < rs_idx.size()) {
                rollback = rs_idx[seq];
            }
        }

        // a cell copied from the zeroed state starts with nothing to replay
        const bool     fresh = src0 == rs_z;
        const uint32_t rows  = fresh ? 0 : rec_rows[src0];
        GGML_ASSERT(rollback <= rows);

        const bool src_tree = !fresh && gdn_tree && rec_tree[src0];

        if (i < n_seqs) {
            const std::vector<int32_t> replay = fresh ? std::vector<int32_t>() : gdn_replay_rows(src0, rollback);

            // the tokens of this seq in the ubatch
            const uint32_t n_tok = seq_off ? (uint32_t) (seq_off[i + 1] - seq_off[i]) : n_seq_tokens;

            int32_t * r = rec_idx + n_row*i;
            if (seq_off) {
                r[n_idx + 0] = seq_off[i];
                r[n_idx + 1] = (int32_t) n_tok;
            }
            r[0] = (int32_t) replay.size();
            r[1] = 2*src0 + rec_slot[src0];
            r[2] = 2*cell_id + 1 - rec_slot[cell_id];
            if (gdn_tree) {
                for (uint32_t k = 0; k < K; ++k) {
                    r[3 + k] = k < replay.size() ? replay[k] : 0;
                }
                // the parents within the seq: its tokens are [i*n_seq_tokens, (i + 1)*n_seq_tokens) of the ubatch
                const int32_t t0 = (int32_t) (i*n_seq_tokens);
                for (uint32_t t = 0; t < K; ++t) {
                    int32_t par = (int32_t) t - 1;
                    if (tree_parent && t < n_seq_tokens) {
                        const int32_t p = tree_parent[t0 + t];
                        GGML_ASSERT((p < 0 || (p >= t0 && p < t0 + (int32_t) t)) && "tree verify: a parent in another seq");
                        par = p < 0 ? -1 : p - t0;
                    }
                    r[3 + K + t] = par;
                    par_new[(size_t) i * K + t] = par;
                }
            }

            slot_new[i] = 1 - rec_slot[cell_id];
            rows_new[i] = std::min(n_tok, K);
            tree_new[i] = tree_parent != nullptr;
        } else if (src_tree) {
            // extra cells get a copy of both record slots of their source (see build_conv_deferred and build_recurrent_attn),
            // and of the tree whose accepted path is still to be replayed
            slot_new[i] = rec_slot[src0];
            rows_new[i] = rows;
            tree_new[i] = 1;
            plen_new[i] = rec_plen[src0];
            std::copy_n(rec_path.data() + (size_t) src0 * K, K, path_new.data() + (size_t) i * K);
            std::copy_n(rec_par .data() + (size_t) src0 * K, K, par_new .data() + (size_t) i * K);
        } else {
            slot_new[i] = rec_slot[src0];
            rows_new[i] = rows - rollback;
        }
    }

    for (uint32_t i = 0; i < n_rs; ++i) {
        rec_slot[head + i] = slot_new[i];
        rec_rows[head + i] = rows_new[i];
        if (gdn_tree) {
            rec_tree[head + i] = tree_new[i];
            rec_plen[head + i] = plen_new[i];
            std::copy_n(path_new.data() + (size_t) i * K, K, rec_path.data() + (size_t) (head + i) * K);
            std::copy_n(par_new .data() + (size_t) i * K, K, rec_par .data() + (size_t) (head + i) * K);
        }
    }
}

std::vector<float> llama_memory_recurrent::gdn_deferred_state(int32_t il, uint32_t cell_id, const std::vector<int32_t> & rows) const {
    const int64_t H_v = hparams.ssm_dt_rank;
    const int64_t S   = hparams.ssm_d_inner / H_v;
    const int64_t H_k = hparams.ssm_n_group;
    const int64_t K   = n_rs_seq + 1;

    const int64_t n_state = S * S * H_v;

    std::vector<float> state(n_state);
    std::vector<float> rec(gdn_rec_size);

    ggml_backend_tensor_get(s_l[il], state.data(), (size_t) cell_id * s_l[il]->nb[1], n_state * sizeof(float));
    ggml_backend_tensor_get(d_l[il], rec.data(), (size_t) (2*cell_id + rec_slot[cell_id]) * d_l[il]->nb[1], gdn_rec_size * sizeof(float));

    const int64_t rec_v = K * S * H_k;
    const int64_t rec_g = rec_v + K * S * H_v;
    const int64_t rec_b = rec_g + K * H_v;

    std::vector<float> delta(S);

    // the same recurrence as the op; the state is stored transposed: s[j*S + i] = S[i][j].
    // four partial sums keep the dot products vectorizable
    for (int64_t h = 0; h < H_v; ++h) {
        float * st = state.data() + h * S * S;
        for (const int32_t r : rows) {
            const float * k    = rec.data() + (r * H_k + h % H_k) * S;
            const float * v    = rec.data() + rec_v + (r * H_v + h) * S;
            const float   g    = expf(rec[rec_g + r * H_v + h]);
            const float   beta = rec[rec_b + r * H_v + h];

            for (int64_t j = 0; j < S; ++j) {
                float * row = st + j * S;
                float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                int64_t i = 0;
                for (; i + 4 <= S; i += 4) {
                    for (int l = 0; l < 4; ++l) {
                        row[i + l] *= g;
                        acc[l] += row[i + l] * k[i + l];
                    }
                }
                for (; i < S; ++i) {
                    row[i] *= g;
                    acc[0] += row[i] * k[i];
                }
                delta[j] = (v[j] - ((acc[0] + acc[1]) + (acc[2] + acc[3]))) * beta;
            }
            for (int64_t j = 0; j < S; ++j) {
                float * row = st + j * S;
                const float d = delta[j];
                for (int64_t i = 0; i < S; ++i) {
                    row[i] += k[i] * d;
                }
            }
        }
    }

    return state;
}

std::vector<float> llama_memory_recurrent::gdn_deferred_conv_state(int32_t il, uint32_t cell_id, const std::vector<int32_t> & rows) const {
    const int64_t C     = gdn_conv_channels();
    const int64_t n_win = hparams.ssm_d_conv - 1;

    // the window is the last n_win of the history columns 0 .. n_win - 1 followed by n_win + rows[i] (see ggml_gdn_conv_deferred)
    std::vector<int64_t> cols;
    for (int64_t i = 0; i < n_win; ++i) {
        cols.push_back(i);
    }
    for (const int32_t r : rows) {
        cols.push_back(n_win + r);
    }

    std::vector<float> win(n_win * C);
    const size_t row_offs = (size_t) (2*cell_id + rec_slot[cell_id]) * h_l[il]->nb[1];
    for (int64_t j = 0; j < n_win; ++j) {
        const int64_t col = cols[cols.size() - n_win + j];
        ggml_backend_tensor_get(h_l[il], win.data() + j * C, row_offs + col * C * sizeof(float), C * sizeof(float));
    }

    // r rows are [n_win, C] with time fastest
    std::vector<float> state(n_win * C);
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t j = 0; j < n_win; ++j) {
            state[c * n_win + j] = win[j * C + c];
        }
    }

    return state;
}

void llama_memory_recurrent::gdn_deferred_set_conv_state(int32_t il, uint32_t cell_id, const float * conv_state) {
    const int64_t C     = gdn_conv_channels();
    const int64_t n_win = hparams.ssm_d_conv - 1;

    std::vector<float> win(n_win * C);
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t j = 0; j < n_win; ++j) {
            win[j * C + c] = conv_state[c * n_win + j];
        }
    }

    // with no rows pending, the conv window is the first n_win columns of the current slot
    ggml_backend_tensor_set(h_l[il], win.data(), (size_t) (2*cell_id + rec_slot[cell_id]) * h_l[il]->nb[1], win.size() * sizeof(float));
}

size_t llama_memory_recurrent::size_p_bytes() const {
    size_t size_p_bytes = 0;

    for (const auto & p : p_l) {
        if (p != nullptr) {
            size_p_bytes += ggml_nbytes(p);
        }
    }

    return size_p_bytes;
}

void llama_memory_recurrent::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    GGML_UNUSED(flags);

    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges; // ranges, from inclusive, to exclusive
    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges_data; // logical source row ranges
    std::vector<uint32_t> s_cells;               // gdn_deferred: s row of each cell
    std::vector<std::vector<int32_t>> s_rows;    // gdn_deferred: recorded rows still to replay into it
    uint32_t cell_count = 0;

    // Count the number of cells with the specified seq_id
    // Find all the ranges of cells with this seq id (or all, when -1)
    uint32_t cell_range_begin = size;
    for (uint32_t i = 0; i < size; ++i) {
        const auto & cell = cells[i];
        // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
        if ((seq_id == -1 && !cell.is_empty()) || cell.has_seq_id(seq_id)) {
            ++cell_count;
            uint32_t rs_idx_cur = 0;

            if (n_rs_seq != 0) {
                if (seq_id != -1) {
                    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < rs_idx.size());
                    rs_idx_cur = rs_idx[seq_id];
                } else {
                    bool has_rs_idx = false;
                    for (const llama_seq_id cell_seq_id : cell.seq_id) {
                        GGML_ASSERT(cell_seq_id >= 0 && (size_t) cell_seq_id < rs_idx.size());

                        const uint32_t seq_rs_idx = rs_idx[cell_seq_id];
                        if (!has_rs_idx) {
                            rs_idx_cur = seq_rs_idx;
                            has_rs_idx = true;
                        } else if (rs_idx_cur != seq_rs_idx) {
                            GGML_ABORT("cannot write shared recurrent state with different rollback indices");
                        }
                    }
                }
            }

            const uint32_t cell_id = rs_idx_cur * size + (cell.src >= 0 ? cell.src : (int32_t) i);

            if (gdn_deferred) {
                const uint32_t phys = cell.src >= 0 ? cell.src : (int32_t) i;
                GGML_ASSERT(rs_idx_cur <= rec_rows[phys]);
                s_cells.push_back(phys);
                s_rows.push_back(gdn_replay_rows(phys, rs_idx_cur));
            }
            if (cell_ranges_data.empty() || cell_ranges_data.back().second != cell_id) {
                cell_ranges_data.emplace_back(cell_id, cell_id + 1);
            } else {
                cell_ranges_data.back().second++;
            }

            if (cell_range_begin == size) {
                cell_range_begin = i;
            }
        } else {
            if (cell_range_begin != size) {
                cell_ranges.emplace_back(cell_range_begin, i);
                cell_range_begin = size;
            }
        }
    }
    if (cell_range_begin != size) {
        cell_ranges.emplace_back(cell_range_begin, size);
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) && cell_ranges.size() > 1) {
        GGML_ABORT("cannot save/load multiple ranges of cells to/from device memory\n");
    }

    // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
    uint32_t cell_count_check = 0;
    for (const auto & range : cell_ranges) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    cell_count_check = 0;
    for (const auto & range : cell_ranges_data) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    io.write(&cell_count, sizeof(cell_count));

    state_write_meta(io, cell_ranges, seq_id);
    state_write_data(io, cell_ranges_data, s_cells, s_rows);
}

void llama_memory_recurrent::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(flags);

    uint32_t cell_count;
    io.read(&cell_count, sizeof(cell_count));

    bool res = true;

    // save the head of the restored cells - could be needed to clear the state
    // the head is valid only when state_read_meta() succeeded
    const bool meta_read = state_read_meta(io, cell_count, seq_id);
    const uint32_t cell_head = head;

    res = res && meta_read;

    try {
        res = res && state_read_data(io, cell_count);
    } catch (...) {
        res = false;
    }

    if (res && gdn_deferred) {
        // the restored states are fully committed
        for (uint32_t i = head; i < head + cell_count && i < size; ++i) {
            rec_rows[i] = 0;
            if (gdn_tree) {
                rec_tree[i] = 0;
                rec_plen[i] = -1;
            }
        }
    }

    if (!res) {
        state_clear(seq_id, cell_head, meta_read ? cell_count : 0);
        throw std::runtime_error("failed to restore kv cache");
    }

    if (n_rs_seq != 0) {
        set_rs_idx(seq_id, 0);
    }
}

void llama_memory_recurrent::state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id) const {
    for (const auto & range : cell_ranges) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const auto & cell = cells[i];
            const llama_pos pos      = cell.pos;
            const uint32_t  n_seq_id = seq_id == -1 ? cell.seq_id.size() : 0;

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id) {
                for (auto seq_id : cell.seq_id) {
                    io.write(&seq_id, sizeof(seq_id));
                }
            }
        }
    }
}

void llama_memory_recurrent::state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges,
        const std::vector<uint32_t> & s_cells, const std::vector<std::vector<int32_t>> & s_rows) const {
    const uint32_t s_trans = 0;
    const uint32_t n_layer = hparams.n_layer();

    io.write(&s_trans, sizeof(s_trans));
    io.write(&n_layer, sizeof(n_layer));

    // Iterate and write all the R tensors first, each row is a cell
    // Get whole range at a time
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
        if (r_l[il] == nullptr) continue;

        // Write R tensor type
        const int32_t r_type_i = (int32_t)r_l[il]->type;
        io.write(&r_type_i, sizeof(r_type_i));

        // Write row size of R tensor
        const uint64_t r_size_row = ggml_row_size(r_l[il]->type, hparams.n_embd_r());
        io.write(&r_size_row, sizeof(r_size_row));

        if (gdn_deferred && h_l[il] != nullptr) {
            // the conv state is the window of the conv input history
            for (size_t c = 0; c < s_cells.size(); ++c) {
                const std::vector<float> conv_state = gdn_deferred_conv_state(il, s_cells[c], s_rows[c]);
                io.write_f32(conv_state.data(), r_size_row);
            }
        } else {
            // Write each logical cell row range. With pending recurrent rollback,
            // the logical current state may live in a rollback snapshot plane.
            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * r_size_row;
                io.write_tensor(r_l[il], range.first * r_size_row, buf_size);
            }
        }

        // the PLE conv history is a second recurrent row, so it has to travel with the first
        if (p_l[il] != nullptr) {
            const uint64_t p_size_row = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
            io.write(&p_size_row, sizeof(p_size_row));

            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                io.write_tensor(p_l[il], range.first * p_size_row, range_size * p_size_row);
            }
        }
    }

    // replay the pending rows of every (layer, cell) up front, spread over a few threads
    std::vector<std::vector<float>> s_replayed;
    if (gdn_deferred && std::any_of(s_rows.begin(), s_rows.end(), [](const std::vector<int32_t> & r) { return !r.empty(); })) {
        s_replayed.resize((size_t) n_layer * s_cells.size());

        std::vector<std::pair<uint32_t, size_t>> jobs;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (s_l[il] == nullptr) continue;
            for (size_t c = 0; c < s_cells.size(); ++c) {
                if (!s_rows[c].empty()) {
                    jobs.emplace_back(il, c);
                }
            }
        }

        const size_t n_threads = std::min<size_t>(jobs.size(), std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
        std::atomic<size_t> next(0);
        auto worker = [&]() {
            for (size_t j = next++; j < jobs.size(); j = next++) {
                const auto [il, c] = jobs[j];
                s_replayed[il * s_cells.size() + c] = gdn_deferred_state(il, s_cells[c], s_rows[c]);
            }
        };
        std::vector<std::thread> threads;
        for (size_t t = 1; t < n_threads; ++t) {
            threads.emplace_back(worker);
        }
        worker();
        for (auto & t : threads) {
            t.join();
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write row size of S tensor
            const uint64_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            io.write(&s_size_row, sizeof(s_size_row));

            if (gdn_deferred) {
                // the logical state is the base brought up to date with the pending recorded rows
                for (size_t c = 0; c < s_cells.size(); ++c) {
                    if (s_rows[c].empty()) {
                        io.write_tensor(s_l[il], s_cells[c] * s_size_row, s_size_row);
                    } else {
                        io.write_f32(s_replayed[il * s_cells.size() + c].data(), s_size_row);
                    }
                }
                continue;
            }

            // Write each logical cell row range. With pending recurrent rollback,
            // the logical current state may live in a rollback snapshot plane.
            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * s_size_row;
                io.write_tensor(s_l[il], range.first * s_size_row, buf_size);
            }
        }
    } else {
        // When S tensor is transposed, we also need the element size and get the element ranges from each row
        const uint32_t mem_size = size;
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write element size
            const uint32_t s_size_el = ggml_type_size(s_l[il]->type);
            io.write(&s_size_el, sizeof(s_size_el));

            // Write GQA embedding size
            io.write(&n_embd_s, sizeof(n_embd_s));

            // For each row, we get the element values of each logical cell
            for (uint32_t j = 0; j < n_embd_s; ++j) {
                for (const auto & range : cell_ranges) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * mem_size) * s_size_el;
                    const size_t buf_size = range_size * s_size_el;
                    io.write_tensor(s_l[il], src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_memory_recurrent::state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id) {
    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        if (cell_count == 0) {
            return true;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 0) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            ubatch.pos[i] = pos;
        }
        ubatch.n_seq_id[0] = 1;
        ubatch.seq_id[0] = &dest_seq_id;

        if (!find_slot(ubatch)) {
            LLAMA_LOG_ERROR("%s: failed to find available cells in kv cache\n", __func__);
            return false;
        }

        // DEBUG CHECK: kv.head should be our first cell, kv.head + cell_count - 1 should be our last cell (verify seq_id and pos values)
        // Assume that this is one contiguous block of cells
        GGML_ASSERT(head + cell_count <= size);
        GGML_ASSERT(cells[head].pos == ubatch.pos[0]);
        GGML_ASSERT(cells[head + cell_count - 1].pos == ubatch.pos[cell_count - 1]);
        GGML_ASSERT(cells[head].has_seq_id(dest_seq_id));
        GGML_ASSERT(cells[head + cell_count - 1].has_seq_id(dest_seq_id));
    } else {
        // whole KV cache restore

        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        clear(true);

        for (uint32_t i = 0; i < cell_count; ++i) {
            auto & cell = cells[i];

            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cell.pos = pos;

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= this->n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, this->n_seq_max);
                    return false;
                }

                cell.seq_id.insert(seq_id);

                int32_t & tail = cells[seq_id].tail;
                if (tail != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tail);
                    return false;
                }
                tail = i;
            }
        }

        head = 0;
        used = cell_count;
    }

    for (uint32_t i = 0; i < cell_count; ++i) {
        uint32_t cell_id = head + i;
        // make sure the recurrent states will keep their restored state
        cells[cell_id].src = cell_id;
    }

    return true;
}

bool llama_memory_recurrent::state_read_data(llama_io_read_i & io, uint32_t cell_count) {
    uint32_t s_trans;
    uint32_t n_layer;
    io.read(&s_trans, sizeof(s_trans));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, hparams.n_layer());
        return false;
    }
    if (cell_count > size) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, size);
        return false;
    }
    if (false != (bool) s_trans) {
        LLAMA_LOG_ERROR("%s: incompatible s transposition\n", __func__);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers
        if (r_l[il] == nullptr) continue;

        // Read type of key
        int32_t r_type_i_ref;
        io.read(&r_type_i_ref, sizeof(r_type_i_ref));
        const int32_t r_type_i = (int32_t) r_l[il]->type;
        if (r_type_i != r_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r type (%d != %d, layer %d)\n", __func__, r_type_i, r_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t r_size_row_ref;
        io.read(&r_size_row_ref, sizeof(r_size_row_ref));
        const size_t r_size_row = ggml_row_size(r_l[il]->type, hparams.n_embd_r());
        if (r_size_row != r_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r row size (%zu != %zu, layer %d)\n", __func__, r_size_row, (size_t) r_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            if (gdn_deferred && h_l[il] != nullptr) {
                // the conv states go straight into the conv input histories; read_tensor would only
                // land the data when the reader is destroyed
                std::vector<float> conv_states((size_t) cell_count * hparams.n_embd_r());
                io.read_to(conv_states.data(), cell_count * r_size_row);
                for (uint32_t c = 0; c < cell_count; ++c) {
                    gdn_deferred_set_conv_state(il, head + c, conv_states.data() + (size_t) c * hparams.n_embd_r());
                }
            } else {
                // Read and set the keys for the whole cell range
                io.read_tensor(r_l[il], head * r_size_row, cell_count * r_size_row);
            }
        }

        if (p_l[il] != nullptr) {
            uint64_t p_size_row_ref;
            io.read(&p_size_row_ref, sizeof(p_size_row_ref));
            const size_t p_size_row = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
            if (p_size_row != p_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched ple row size (%zu != %zu, layer %d)\n", __func__, p_size_row, (size_t) p_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                io.read_tensor(p_l[il], head * p_size_row, cell_count * p_size_row);
            }
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;

            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t s_size_row_ref;
            io.read(&s_size_row_ref, sizeof(s_size_row_ref));
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            if (s_size_row != s_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s row size (%zu != %zu, layer %d)\n", __func__, s_size_row, (size_t) s_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                // Read and set the values for the whole cell range
                io.read_tensor(s_l[il], head * s_size_row, cell_count * s_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t s_size_el_ref;
            io.read(&s_size_el_ref, sizeof(s_size_el_ref));
            const size_t s_size_el = ggml_type_size(s_l[il]->type);
            if (s_size_el != s_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s element size (%zu != %zu, layer %d)\n", __func__, s_size_el, (size_t) s_size_el_ref, il);
                return false;
            }

            // Read state embedding size
            uint32_t n_embd_s_ref;
            io.read(&n_embd_s_ref, sizeof(n_embd_s_ref));
            if (n_embd_s != n_embd_s_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s embedding size (%u != %u, layer %d)\n", __func__, n_embd_s, n_embd_s_ref, il);
                return false;
            }

            if (cell_count) {
                // For each row in the transposed matrix, read the values for the whole cell range
                for (uint32_t j = 0; j < n_embd_s; ++j) {
                    const size_t dst_offset = (head + j * size) * s_size_el;
                    io.read_tensor(s_l[il], dst_offset, cell_count * s_size_el);
                }
            }
        }
    }

    return true;
}

void llama_memory_recurrent::state_clear(llama_seq_id seq_id) {
    state_clear(seq_id, 0, 0);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
// the transposed s layout is not handled - state_read_data() rejects it before any write
void llama_memory_recurrent::state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count) {
    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    if (cell_count == 0) {
        return;
    }

    const uint32_t n_layer = hparams.n_layer();

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (r_l[il] != nullptr) {
            const size_t r_size_row = ggml_row_size(r_l[il]->type, hparams.n_embd_r());
            llama_clear_tensor_data(r_l[il], cell_head * r_size_row, cell_count * r_size_row);
        }

        if (s_l[il] != nullptr) {
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            llama_clear_tensor_data(s_l[il], cell_head * s_size_row, cell_count * s_size_row);
        }

        if (p_l[il] != nullptr) {
            const size_t p_size_row = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
            llama_clear_tensor_data(p_l[il], cell_head * p_size_row, cell_count * p_size_row);
        }
    }
}

//
// llama_memory_recurrent_context
//

llama_memory_recurrent_context::llama_memory_recurrent_context(llama_memory_status status) : status(status) {}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), is_full(true) {
}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), ubatches(std::move(ubatches)) {}

llama_memory_recurrent_context::~llama_memory_recurrent_context() = default;

bool llama_memory_recurrent_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_recurrent_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is an update
    if (ubatches.empty()) {
        // recurrent cache never performs updates
        assert(status == LLAMA_MEMORY_STATUS_NO_UPDATE);

        return true;
    }

    mem->find_slot(ubatches[i_next]);

    return true;
}

llama_memory_status llama_memory_recurrent_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_recurrent_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

uint32_t llama_memory_recurrent_context::get_n_rs() const {
    return is_full ? mem->size : mem->n;
}

uint32_t llama_memory_recurrent_context::get_head() const {
    return is_full ? 0 : mem->head;
}

int32_t llama_memory_recurrent_context::get_rs_z() const {
    return is_full ? 0 : mem->rs_z;
}

uint32_t llama_memory_recurrent_context::get_size() const {
    return mem->size;
}

ggml_tensor * llama_memory_recurrent_context::get_r_l(int32_t il) const {
    return mem->r_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_l(int32_t il) const {
    return mem->s_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_p_l(int32_t il) const {
    return mem->p_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_d_l(int32_t il) const {
    return mem->d_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_h_l(int32_t il) const {
    return mem->h_l[il];
}

bool llama_memory_recurrent_context::get_gdn_deferred() const {
    return mem->gdn_deferred;
}

int64_t llama_memory_recurrent_context::get_gdn_n_idx() const {
    return mem->gdn_n_idx();
}

bool llama_memory_recurrent_context::get_s_base_inplace(uint32_t n_seqs) const {
    GGML_UNUSED(n_seqs);

    // gdn_inplace and rs_inplace imply a single cell, which always keeps its own base state (also in the reserved graph)
    return mem->gdn_inplace || mem->rs_inplace;
}

int64_t llama_memory_recurrent_context::get_gdn_k() const {
    return (int64_t) mem->n_rs_seq + 1;
}

void llama_memory_recurrent_context::set_input_gdn_deferred(int32_t * s_copy_base, int32_t * rec_idx, const llama_ubatch & ubatch) const {
    mem->set_input_gdn_deferred(s_copy_base, rec_idx, get_n_rs(), ubatch.n_seqs, ubatch.n_seq_tokens,
            ubatch.is_tree() ? ubatch.tree_parent : nullptr, ubatch.is_ragged() ? ubatch.seq_off : nullptr);
}

int32_t llama_memory_recurrent_context::s_copy_src(int i) const {
    const uint32_t cell_idx = i + mem->head;
    const int32_t  src0     = mem->cells[cell_idx].src0;

    if (mem->n_rs_seq == 0) {
        return src0;
    }

    uint32_t idx = 0;
    if (!mem->cells[cell_idx].seq_id.empty()) {
        const llama_seq_id seq = *mem->cells[cell_idx].seq_id.begin();
        if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
            idx = mem->rs_idx[seq];
        }
    }
    return (int32_t)(idx * mem->size) + src0;
}

int32_t llama_memory_recurrent_context::s_copy(int i) const {
    const int32_t src = s_copy_src(i);

    const uint32_t cell_idx = i + mem->head;
    if (mem->n_rs_seq != 0 && !mem->cells[cell_idx].seq_id.empty()) {
        const llama_seq_id seq = *mem->cells[cell_idx].seq_id.begin();
        if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
            // reset rollback idx
            mem->rs_idx[seq] = 0;
        }
    }
    return src;
}

uint32_t llama_memory_recurrent_context::get_n_planes() const {
    return mem->n_rs_seq > 0 && !mem->gdn_deferred ? 1 + mem->n_rs_seq : 1;
}

uint32_t llama_memory_recurrent_context::n_moved_snapshots(uint32_t i) const {
    const uint32_t row  = mem->head + i;
    const auto &   cell = mem->cells[row];

    return !cell.is_empty() && cell.src0 != (int32_t) row ? cell.rs_max : 0;
}

uint32_t llama_memory_recurrent_context::get_n_snap_planes() const {
    return mem->n_rs_seq > 0 && (!mem->gdn_deferred || mem->ple_planes) ? 1 + mem->n_rs_seq : 1;
}

uint32_t llama_memory_recurrent_context::get_n_snapshot_rows(uint32_t n_seqs) const {
    // with the deferred gdn commit only the PLE conv history keeps snapshots: a cell moved out by the ubatch takes them
    // along, else its rollback after the ubatch reads another sequence's planes
    if (get_n_snap_planes() == 1) {
        return 0;
    }
    if (is_full) {
        return (get_n_snap_planes() - 1) * (get_n_rs() - n_seqs);
    }

    uint32_t n = 0;
    for (uint32_t i = n_seqs; i < get_n_rs(); ++i) {
        n += n_moved_snapshots(i);
    }
    return n;
}

uint32_t llama_memory_recurrent_context::set_input_cell_snapshot_rows(uint32_t i, int32_t * src, int32_t * dst) const {
    const uint32_t row = mem->head + i;
    const uint32_t n   = n_moved_snapshots(i);

    for (uint32_t k = 1; k <= n; ++k) {
        src[k - 1] = (int32_t) (k * mem->size) + mem->cells[row].src0;
        dst[k - 1] = (int32_t) (k * mem->size + row);
    }
    return n;
}

void llama_memory_recurrent_context::set_input_snapshot_rows(uint32_t n_seqs, int32_t * src, int32_t * dst) const {
    uint32_t j = 0;
    for (uint32_t i = n_seqs; i < get_n_rs(); ++i) {
        j += set_input_cell_snapshot_rows(i, src + j, dst + j);
    }
}

void llama_memory_recurrent_context::get_moved_range(uint32_t n_seqs, uint32_t & i0, uint32_t & i1) const {
    i0 = 0;
    i1 = 0;

    if (is_full) {
        i1 = n_seqs;
        return;
    }

    for (uint32_t i = 0; i < n_seqs; ++i) {
        // the deferred base states always live in plane 0 (see set_input_gdn_deferred)
        const int32_t src = mem->gdn_deferred ? mem->cells[mem->head + i].src0 : s_copy_src(i);
        if (src != (int32_t) (mem->head + i)) {
            if (i1 == 0) {
                i0 = i;
            }
            i1 = i + 1;
        }
    }
}
