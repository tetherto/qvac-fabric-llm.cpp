#include "fit.h"

#include "common.h"
#include "json.h"
#include "llama-cpp.h"
#include "log.h"

#include "../src/llama-ext.h"
#include "../ggml/src/ggml-impl.h"

#include <array>
#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <cinttypes>
#include <set>
#include <mutex>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

// this enum is only used in llama_params_fit_impl but needs to be defined outside of it to fix a Windows compilation issue
// enum to identify part of a layer for distributing its tensors:
enum common_layer_fraction_t {
    LAYER_FRACTION_NONE = 0, // nothing
    LAYER_FRACTION_ATTN = 1, // attention
    LAYER_FRACTION_UP   = 2, // attention + up
    LAYER_FRACTION_GATE = 3, // attention + up + gate
    LAYER_FRACTION_MOE  = 4, // everything but sparse MoE weights
};

class common_params_fit_exception : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

static std::mutex & common_fit_logger_mutex() {
    static std::mutex mutex;
    return mutex;
}

// RAII: on this thread, send llama logs below min_level to the debug log
// the scope also serializes fit/memory probes
struct common_fit_log_scope {
    explicit common_fit_log_scope(ggml_log_level min_level)
        : lock(common_fit_logger_mutex()), previous(ggml_log_set_thread_min_level(min_level)) {}

    ~common_fit_log_scope() {
        ggml_log_set_thread_min_level(previous);
    }

    common_fit_log_scope(const common_fit_log_scope &) = delete;
    common_fit_log_scope & operator=(const common_fit_log_scope &) = delete;

private:
    std::lock_guard<std::mutex> lock; // declared first: held until the level is restored
    ggml_log_level previous;
};

static bool common_fit_devices_support_mmap(const std::vector<ggml_backend_dev_t> & devs) {
    if (!llama_supports_mmap()) {
        return false;
    }
    for (ggml_backend_dev_t dev : devs) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.mmap_support) {
            return false;
        }
    }
    return true;
}

static bool common_fit_load_maps_file(enum llama_load_mode load_mode, bool mmap_supported) {
    return load_mode == LLAMA_LOAD_MODE_MMAP || load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK ||
        (load_mode == LLAMA_LOAD_MODE_AUTO && mmap_supported);
}

static size_t common_fit_page_size() {
#ifdef _WIN32
    return 4096;
#else
    return (size_t) sysconf(_SC_PAGESIZE);
#endif
}

// what a probe finds beyond its per-device rows
struct common_fit_probe_detail {
    size_t host_model_copied  = 0;    // host weights the CPU holds in its own layout, such as CPU_REPACK
    size_t host_model_wrapped = 0;    // mapped host weights a device wraps too, already in that device's row
    std::vector<size_t> view_overlap; // per device: bytes it counts twice for the views it maps weights in

    void add(const common_fit_probe_detail & other) {
        host_model_copied  += other.host_model_copied;
        host_model_wrapped += other.host_model_wrapped;
        view_overlap.resize(std::max(view_overlap.size(), other.view_overlap.size()), 0);
        for (size_t id = 0; id < other.view_overlap.size(); id++) {
            view_overlap[id] += other.view_overlap[id];
        }
    }
};

// a model probed next to the measured one, its context passed as the measured context's ctx_other
struct common_fit_probe_other {
    const std::vector<std::string> & paths_model;
    const llama_model_params * mparams;
    const llama_context_params * cparams;
};

// what earlier measurements of the extra model found, kept for the whole fit
struct common_fit_extra_state {
    bool borrows      = false; // measured next to the main model, skip the probe alone
    bool borrow_fails = false; // failed next to the main model too, do not retry that
};

static std::vector<llama_device_memory_data> common_get_device_memory_data_impl(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level,
        const common_fit_probe_other * other = nullptr,
        common_fit_probe_detail * detail = nullptr) {
    common_fit_log_scope log_scope(log_level);

    // declared first so that it outlives the measured context that borrows from it
    llama_model_ptr      model_other_owner;
    llama_context_ptr    ctx_other_owner;
    llama_context_params cparams_copy = *cparams;
    if (other != nullptr) {
        llama_model_params mparams_other = *other->mparams;
        mparams_other.no_alloc  = true;
        mparams_other.load_mode = LLAMA_LOAD_MODE_NONE;

        model_other_owner.reset(common_model_load(other->paths_model, mparams_other));
        if (!model_other_owner) {
            throw std::runtime_error("failed to load the model to borrow from");
        }
        ctx_other_owner.reset(llama_init_from_model(model_other_owner.get(), *other->cparams));
        if (!ctx_other_owner) {
            throw common_params_fit_exception("failed to create llama_context from the model to borrow from");
        }
        cparams_copy.ctx_other = ctx_other_owner.get();
        // as the load: the draft holds as many tokens as the context it borrows from
        cparams_copy.n_ctx = llama_n_ctx(ctx_other_owner.get());
    }

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model_ptr model_owner(common_model_load(paths_model, mparams_copy));
    llama_model * model = model_owner.get();
    if (model == nullptr) {
        throw std::runtime_error("failed to load model");
    }

    llama_context_ptr ctx_owner(llama_init_from_model(model, cparams_copy));
    llama_context * ctx = ctx_owner.get();
    if (ctx == nullptr) {
        throw common_params_fit_exception("failed to create llama_context from model");
    }

    const size_t nd = llama_model_n_devices(model);
    std::vector<llama_device_memory_data> ret(nd + 1);
    common_fit_probe_detail found;
    found.view_overlap.assign(nd, 0);

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    for (const auto & [buft, mb] : memory_breakdown) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        const bool host_memory = ggml_backend_buft_is_host(buft);
        const bool cpu_layout  = !host_memory && dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        if (host_memory || cpu_layout) {
            ret.back().mb.model   += mb.model;
            ret.back().mb.context += mb.context;
            ret.back().mb.compute += mb.compute;
            if (cpu_layout) {
                found.host_model_copied += mb.model;
            }
            continue;
        }

        if (!dev) {
            continue;
        }
        for (size_t i = 0; i < nd; i++) {
            if (dev == llama_model_get_device(model, i)) {
                ret[i].mb.model   += mb.model;
                ret[i].mb.context += mb.context;
                ret[i].mb.compute += mb.compute;
                break;
            }
        }
    }

    // the probe never maps the file, so what a mapping load wraps comes from the ranges the probe recorded
    std::vector<ggml_backend_dev_t> model_devs(nd);
    for (size_t i = 0; i < nd; i++) {
        model_devs[i] = llama_model_get_device(model, i);
    }
    if (common_fit_load_maps_file(mparams->load_mode, common_fit_devices_support_mmap(model_devs))) {
        const size_t page_size = common_fit_page_size();
        for (size_t i = 0; i < nd; i++) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(model_devs[i]);
            const size_t max_buffer_size = ggml_backend_buft_get_max_size(buft);
            for (int32_t r = 0; r < llama_model_n_mapped_ranges(model, buft); r++) {
                size_t range_size      = 0;
                size_t max_tensor_size = 0;
                llama_model_mapped_range(model, buft, r, &range_size, &max_tensor_size);
                found.view_overlap[i] += common_fit_mapped_views_overlap(range_size, max_buffer_size, max_tensor_size, page_size);
            }
            ret[i].mb.model += found.view_overlap[i];
        }
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev != nullptr) {
            found.host_model_wrapped = llama_model_mapped_shared_size(model, ggml_backend_dev_buffer_type(cpu_dev));
        }
    }
    if (detail != nullptr) {
        *detail = std::move(found);
    }

    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error("no CPU backend found");
        }
        size_t free;
        size_t total;
        ggml_backend_dev_memory(cpu_dev, &free, &total);
        ret.back().free  = free;
        ret.back().total = total;
    }
    for (size_t i = 0; i < nd; i++) {
        ggml_backend_dev_t dev = llama_model_get_device(model, i);

        size_t free;
        size_t total;
        ggml_backend_dev_memory(dev, &free, &total);

        // Some non-GPU accelerator backends, such as BLAS, report 0/0 and rely on
        // the host-memory fallback. For GPU-like backends, keep 0/0 so --fit does
        // not assign anything to a device with an unknown memory budget.
        if (free == 0 && total == 0) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                LOG_WRN("%s: device %s did not report memory; --fit will not use it\n",
                        __func__, ggml_backend_dev_name(dev));
            } else {
                free  = ret.back().free;
                total = ret.back().total;
            }
        }
        ret[i].free  = free;
        ret[i].total = total;
    }

    devs.clear();
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devs.push_back(llama_model_get_device(model, i));
    }

    hp_ngl         = llama_model_n_layer(model);
    if (mparams->load_mtp) {
        hp_ngl    += llama_model_n_layer_nextn(model);
    }
    // without MTP the NextN layers hold no weights but the model loader still counts them for n_gpu_layers
    hp_ngl_skip    = mparams->load_mtp ? 0 : llama_model_n_layer_nextn(model);
    hp_n_ctx_train = llama_model_n_ctx_train(model);
    hp_n_expert    = llama_model_n_expert(model);

    common_memory_breakdown_print(ctx);

    return ret;
}

std::vector<common_memory_breakdown_row> common_fit_measure(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        uint32_t * n_ctx_train,
        uint32_t * n_ctx,
        ggml_log_level log_level) {
    common_fit_log_scope log_scope(log_level);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model_ptr model(common_model_load(paths_model, mparams_copy));
    if (!model) {
        throw std::runtime_error("failed to load model");
    }

    llama_context_ptr ctx(llama_init_from_model(model.get(), *cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create llama_context from model");
    }

    if (n_ctx_train) {
        *n_ctx_train = llama_model_n_ctx_train(model.get());
    }
    if (n_ctx) {
        *n_ctx = llama_n_ctx(ctx.get());
    }

    return common_memory_breakdown_rows(ctx.get());
}

common_memory_reports common_measure_memory(common_params & params) {
    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    const std::vector<std::string> paths_model = params.model.get_paths();

    common_memory_reports res;

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    // max: what --fit picks now, no-op with -fit off
    {
        auto mparams_fit = mparams;
        auto cparams_fit = cparams;
        common_fit_apply(params, mparams_fit, cparams_fit);
        res.info_max = common_fit_measure(paths_model, &mparams_fit, &cparams_fit, &res.n_ctx_train, &res.n_ctx_max, log_level);
    }

    // min: the smallest context --fit may pick (--fit only changes n_ctx when it is 0)
    uint32_t n_ctx_min = cparams.n_ctx;
    if (n_ctx_min == 0 && params.fit_params) {
        const uint32_t n_streams = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
        // -c 0 sets fit_params_min_ctx to UINT32_MAX, cap at n_ctx_train like --fit
        n_ctx_min = (uint32_t) std::min<uint64_t>(
            uint64_t(params.fit_params_min_ctx) * n_streams,
            uint64_t(res.n_ctx_train) * n_streams);
    }
    if (n_ctx_min == 0 || n_ctx_min >= res.n_ctx_max) {
        // nothing to reduce, or -fit off with the trained context
        res.n_ctx_min = res.n_ctx_max;
        res.info_min  = res.info_max;
    } else {
        cparams.n_ctx = n_ctx_min;
        res.info_min  = common_fit_measure(paths_model, &mparams, &cparams, nullptr, &res.n_ctx_min, log_level);
    }

    return res;
}

static common_device_memory_data_vec common_device_memory_data_from(
        const std::vector<llama_device_memory_data> & impl, const common_fit_probe_detail & detail) {
    common_device_memory_data_vec ret(impl.size());
    for (size_t i = 0; i < impl.size(); i++) {
        ret[i].total   = impl[i].total;
        ret[i].free    = impl[i].free;
        ret[i].model   = impl[i].mb.model;
        ret[i].context = impl[i].mb.context;
        ret[i].compute = impl[i].mb.compute;
    }
    if (!ret.empty()) {
        ret.back().model_copied  = detail.host_model_copied;
        ret.back().model_wrapped = detail.host_model_wrapped;
    }
    return ret;
}

common_device_memory_data_vec common_get_device_memory_data(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level) {
    common_fit_probe_detail detail;
    auto rows = common_get_device_memory_data_impl(
        paths_model, mparams, cparams, devs, hp_ngl, hp_ngl_skip, hp_n_ctx_train, hp_n_expert, log_level, nullptr, &detail);
    return common_device_memory_data_from(rows, detail);
}

// a draft that cannot create its context alone is measured again next to a probe of the main model, as the load creates it
static std::vector<llama_device_memory_data> common_get_extra_device_memory_data_impl(
        const common_fit_extra_model & extra,
        const std::vector<std::string> & paths_main,
        const llama_model_params * mparams_main,
        const llama_context_params * cparams_main,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level,
        common_fit_extra_state & state,
        common_fit_probe_detail * detail = nullptr) {
    std::string error_alone;
    if (!state.borrows) {
        try {
            return common_get_device_memory_data_impl(
                extra.paths_model, extra.mparams, extra.cparams, devs, hp_ngl, hp_ngl_skip, hp_n_ctx_train, hp_n_expert, log_level,
                nullptr, detail);
        } catch (const common_params_fit_exception & e) {
            // an MTP context on the main model's weights never borrows through ctx_other
            if (extra.shares_model || state.borrow_fails) {
                throw;
            }
            error_alone = e.what();
        }
    }
    const common_fit_probe_other main = { paths_main, mparams_main, cparams_main };
    try {
        auto ret = common_get_device_memory_data_impl(
            extra.paths_model, extra.mparams, extra.cparams, devs, hp_ngl, hp_ngl_skip, hp_n_ctx_train, hp_n_expert, log_level, &main,
            detail);
        state.borrows = true;
        return ret;
    } catch (const std::runtime_error & e) {
        if (error_alone.empty()) {
            throw;
        }
        state.borrow_fails = true;
        throw std::runtime_error(error_alone + " (next to the main model: " + e.what() + ")");
    }
}

common_device_memory_data_vec common_get_extra_device_memory_data(
        const common_fit_extra_model * extra,
        const std::vector<std::string> & paths_main,
        const llama_model_params * mparams_main,
        const llama_context_params * cparams_main,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level) {
    GGML_ASSERT(extra != nullptr);
    // as the fit: the extra model follows the context of the main model
    llama_context_params cparams_extra = *extra->cparams;
    cparams_extra.n_ctx = cparams_main->n_ctx;
    const common_fit_extra_model extra_copy = { extra->paths_model, extra->mparams, &cparams_extra, extra->shares_model };

    common_fit_extra_state state;
    common_fit_probe_detail detail;
    auto rows = common_get_extra_device_memory_data_impl(
        extra_copy, paths_main, mparams_main, cparams_main, devs, hp_ngl, hp_ngl_skip, hp_n_ctx_train, hp_n_expert, log_level, state,
        &detail);
    common_device_memory_data_vec ret = common_device_memory_data_from(rows, detail);
    if (extra->shares_model) {
        for (common_device_memory_data & row : ret) {
            row.model         = 0;
            row.model_copied  = 0;
            row.model_wrapped = 0;
        }
    }
    return ret;
}

int64_t common_fit_shared_pool_deficit(
        const std::vector<int64_t> & dev_projected,
        const std::vector<bool>    & shares_host,
                           int64_t   host_free,
                           int64_t   host_projected_resident,
                           int64_t   host_margin) {
    GGML_ASSERT(dev_projected.size() == shares_host.size());
    int64_t shared_projected = 0;
    for (size_t id = 0; id < dev_projected.size(); id++) {
        if (shares_host[id]) {
            shared_projected += dev_projected[id];
        }
    }
    const int64_t host_free_after = host_free - host_projected_resident - shared_projected;
    return host_free_after < host_margin ? host_margin - host_free_after : 0;
}

int64_t common_fit_shared_pool_target(
                           int64_t   host_free,
                           int64_t   host_projected_resident,
                           int64_t   host_margin,
                            size_t   n_shares_host) {
    GGML_ASSERT(n_shares_host > 0);
    const int64_t budget = host_free - host_projected_resident - host_margin;
    // keep a negative budget whole: the descent reads it as "must reduce",
    // and a division would only make it look less short than it is
    if (budget <= 0) {
        return budget;
    }
    return budget / (int64_t) n_shares_host;
}

uint32_t common_fit_reduced_n_ctx(
        int64_t  sum_used_target,
        int64_t  sum_projected_used,
        int64_t  sum_projected_used_min_ctx,
        uint32_t hp_nct,
        uint32_t n_ctx_min,
        uint32_t n_streams) {
    // A context-independent memory profile (e.g. n_gpu_layers == 0 keeps the
    // whole KV cache host-side, so the device rows do not vary with context)
    // makes this delta exactly 0; an unguarded division faults on x86-64 and
    // silently returns 0 on AArch64.
    const int64_t used_delta = sum_projected_used - sum_projected_used_min_ctx;
    if (sum_used_target <= sum_projected_used_min_ctx || used_delta <= 0) {
        return 0;
    }
    uint32_t n_ctx = n_ctx_min + (hp_nct - n_ctx_min) * (sum_used_target - sum_projected_used_min_ctx) / used_delta;
    // No correct input yields a context above the training context, but the
    // interpolation can once the target exceeds the max-context sample.
    n_ctx = std::min(n_ctx, hp_nct);
    // round down context for CUDA backend, keep it divisible by the number of streams:
    const uint32_t align = 256 * n_streams;
    n_ctx = std::max(n_ctx - n_ctx % align, n_ctx_min);
    return n_ctx;
}

// Whether allocations on this device draw from the same physical pool as
// host memory. For such devices the per-device budget alone under-counts:
// their wired buffers, the host-assigned layers, and every other process all
// share one pool. The backend itself is the authority (ggml_backend_dev_props
// is memset by ggml_backend_dev_get_props, so backends that do not know
// report false); integrated GPUs share by definition.
static bool ggml_dev_shares_host_memory(ggml_backend_dev_t dev) {
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return true;
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    return props.memory_unified;
}

bool common_fit_host_weights_evictable(
        enum llama_load_mode load_mode, bool mmap_supported, bool any_device_shares_host) {
    const bool locked = load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK;
    return common_fit_load_maps_file(load_mode, mmap_supported) && !locked && !any_device_shares_host;
}

size_t common_fit_mapped_views_overlap(
        size_t mapped_size, size_t max_buffer_size, size_t max_tensor_size, size_t page_size) {
    const size_t mapped_aligned = GGML_PAD(mapped_size, page_size);
    const size_t view_overlap   = GGML_PAD(max_tensor_size, page_size) + page_size;
    if (mapped_aligned <= max_buffer_size || view_overlap >= max_buffer_size) {
        return 0;
    }
    const size_t view_step = max_buffer_size - view_overlap;
    size_t wrapped = 0;
    for (size_t offset = 0; offset < mapped_size; offset += view_step) {
        wrapped += offset + max_buffer_size <= mapped_size ? max_buffer_size : mapped_aligned - offset;
    }
    return wrapped - mapped_aligned;
}

size_t common_fit_host_model_resident(
           const llama_model_params & mparams,
    const std::vector<ggml_backend_dev_t> & devs,
    const common_device_memory_data & host_row) {
    const bool any_device_shares_host = std::any_of(devs.begin(), devs.end(), ggml_dev_shares_host_memory);
    const bool evictable = common_fit_host_weights_evictable(
        mparams.load_mode, common_fit_devices_support_mmap(devs), any_device_shares_host);
    return evictable ? host_row.model_copied : host_row.model - host_row.model_wrapped;
}

bool common_fit_auto_moe_cache_backend(const char * backend_name, bool explicit_auto) {
    if (backend_name && std::string(backend_name) == "OpenCL") {
        return false;
    }
    return explicit_auto || (backend_name && std::string(backend_name) == "CUDA");
}

bool common_fit_auto_moe_cache(
        const llama_model_params & mparams, const llama_context_params & cparams,
        uint32_t n_expert, size_t n_devices, bool shares_host, bool cache_supported) {
    // Cache sizing requires the placement probes in step 3. Explicit placement
    // is rejected there, so it must not defer the ordinary context reduction.
    if (mparams.n_gpu_layers != llama_model_default_params().n_gpu_layers ||
        (mparams.tensor_buft_overrides &&
         (mparams.tensor_buft_overrides->pattern || mparams.tensor_buft_overrides->buft))) {
        return false;
    }
    return cparams.moe_cache_auto && cparams.moe_cache_size == 0 && n_expert > 0 &&
        n_devices == 1 && !shares_host && cache_supported && cparams.op_offload && !cparams.training;
}

bool common_fit_auto_prefetch_weights(
        const llama_context_params & cparams, bool automatic,
        uint32_t n_expert, size_t n_devices, bool shares_host, bool copy_stream) {
    return automatic && !cparams.prefetch_weights && n_expert == 0 && n_devices == 1 &&
        !shares_host && copy_stream && cparams.op_offload && !cparams.training;
}

static void common_params_fit_impl(
        const std::vector<std::string> & paths_model, struct llama_model_params * mparams, struct llama_context_params * cparams,
        float * tensor_split, struct llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins_s, uint32_t n_ctx_min, const common_fit_extra_model * extra, bool prefetch_weights_auto, enum ggml_log_level log_level, bool moe_cache_auto_explicit,
        common_fit_measurement * measurement, common_fit_extra_state & extra_state) {
    if (mparams->split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        throw common_params_fit_exception("llama_params_fit is not implemented for SPLIT_MODE_TENSOR, abort");
    }
    constexpr int64_t MiB = 1024*1024;
    typedef std::vector<llama_device_memory_data> dmds_t;
    const llama_model_params default_mparams = llama_model_default_params();

    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nsk = 0; // number of skipped NextN layers, counted by the model loader but not by hp_ngl
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    // with non-unified kv, we need to take into account n_streams
    // for example, if memory can hold more than model's trained context size, we must extend the n_ctx to hold enough n_streams
    const uint32_t n_streams  = cparams->kv_unified ? 1 : std::max<uint32_t>(1, cparams->n_seq_max);
    const bool     n_ctx_auto = cparams->n_ctx == 0;

    dmds_t                  dmds_extra;   // memory of the extra model, laid out on the devices of the main model
    common_fit_probe_detail detail_extra; // its probe detail, laid out the same way
    uint32_t                n_ctx_extra = 0; // context that memory was measured at

    // the extra model competes for the same memory as the main model, add it to every measurement
    // its memory is measured again whenever the context it follows changes
    // a borrowing draft keeps the main model placement of its measurement, later placement changes do not move it
    auto add_extra_memory = [&](dmds_t & dmds, common_fit_probe_detail * detail = nullptr) {
        if (extra == nullptr) {
            return;
        }

        if (dmds_extra.empty() || n_ctx_extra != cparams->n_ctx) {
            std::vector<ggml_backend_dev_t> devs_extra;
            uint32_t ngl_extra = 0;
            uint32_t nsk_extra = 0;
            uint32_t nct_extra = 0;
            uint32_t nex_extra = 0;

            extra->cparams->n_ctx = cparams->n_ctx;

            LOG_TRC("%s: getting device memory data for the extra model at a context size of %" PRIu32 ":\n",
                __func__, cparams->n_ctx);

            dmds_t                  measured;
            common_fit_probe_detail measured_detail;
            detail_extra = {};
            detail_extra.view_overlap.assign(devs.size(), 0);
            try {
                measured = common_get_extra_device_memory_data_impl(
                    *extra, paths_model, mparams, cparams, devs_extra, ngl_extra, nsk_extra, nct_extra, nex_extra, log_level,
                    extra_state, &measured_detail);
            } catch (const std::runtime_error & e) {
                // the extra model is optional, fit the main model alone rather than giving up
                LOG_WRN("%s: failed to measure the memory of the extra model, fitting without it: %s\n", __func__, e.what());
                dmds_extra = dmds_t(devs.size() + 1);
                n_ctx_extra = cparams->n_ctx;
                return;
            }

            dmds_extra = dmds_t(devs.size() + 1);
            dmds_extra.back().mb = measured.back().mb;
            detail_extra.host_model_copied  = measured_detail.host_model_copied;
            detail_extra.host_model_wrapped = measured_detail.host_model_wrapped;
            for (size_t je = 0; je < devs_extra.size(); je++) {
                for (size_t id = 0; id < devs.size(); id++) {
                    if (devs_extra[je] == devs[id]) {
                        dmds_extra[id].mb.model   += measured[je].mb.model;
                        dmds_extra[id].mb.context += measured[je].mb.context;
                        dmds_extra[id].mb.compute += measured[je].mb.compute;
                        detail_extra.view_overlap[id] += measured_detail.view_overlap[je];
                        break;
                    }
                }
            }
            if (extra->shares_model) {
                for (llama_device_memory_data & dmd : dmds_extra) {
                    dmd.mb.model = 0;
                }
                detail_extra = {};
                detail_extra.view_overlap.assign(devs.size(), 0);
            }

            n_ctx_extra = cparams->n_ctx;
        }

        for (size_t id = 0; id < dmds.size(); id++) {
            dmds[id].mb.model   += dmds_extra[id].mb.model;
            dmds[id].mb.context += dmds_extra[id].mb.context;
            dmds[id].mb.compute += dmds_extra[id].mb.compute;
        }
        if (detail != nullptr) {
            detail->add(detail_extra);
        }
    };

    // step 1: get data for default parameters and check whether any changes are necessary in the first place

    LOG_TRC("%s: getting device memory data for initial parameters:\n", __func__);
    common_fit_probe_detail detail_full;
    dmds_t dmds_full = common_get_device_memory_data_impl(
        paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level, nullptr, &detail_full);

    // saturate instead of overflowing, this also preserves the UINT32_MAX sentinel of n_ctx_min:
    const uint32_t n_ctx_max       = (uint32_t) std::min<uint64_t>(uint64_t(hp_nct)    * n_streams, UINT32_MAX);
    const uint32_t n_ctx_min_total = (uint32_t) std::min<uint64_t>(uint64_t(n_ctx_min) * n_streams, UINT32_MAX);

    // llama_context would use only hp_nct in total for n_ctx == 0, resolve the context before measuring anything else:
    if (n_ctx_auto) {
        cparams->n_ctx = n_ctx_max;
        // with a frequency scale the first probe's context rescales hp_nct, so that probe measured a smaller context
        if (n_streams > 1 || cparams->rope_freq_scale != 0.0f) {
            LOG_TRC("%s: context size unset and KV cache not unified -> using %" PRIu32 " for %" PRIu32 " sequences:\n",
                __func__, n_ctx_max, n_streams);
            dmds_full = common_get_device_memory_data_impl(
                paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level, nullptr, &detail_full);
        }
    }
    const dmds_t                  dmds_main   = dmds_full;
    const common_fit_probe_detail detail_main = detail_full;
    add_extra_memory(dmds_full, &detail_full);

    // valid only while the parameters are still those of the first probe
    auto record_first_probe = [&]() {
        if (measurement == nullptr) {
            return;
        }
        measurement->measured     = true;
        measurement->memory       = common_device_memory_data_from(dmds_main, detail_main);
        measurement->devs         = devs;
        measurement->n_layer      = hp_ngl;
        measurement->n_layer_skip = hp_nsk;
        measurement->n_ctx_train  = hp_nct;
        measurement->n_expert     = hp_nex;
    };

    const size_t nd = devs.size(); // number of devices

    std::vector<int64_t> margins; // this function uses int64_t rather than size_t for memory sizes to more conveniently handle deficits
    margins.reserve(nd);
    if (nd == 0) {
        margins.push_back(margins_s[0]);
    } else {
        for (size_t id = 0; id < nd; id++) {
            margins.push_back(margins_s[id]);
        }
    }

    // Single registry touchpoint: the decision arithmetic below is pure over
    // these flags (and unit-testable without live devices, see fit.h).
    std::vector<bool> shares_host(nd);
    std::vector<bool> supports_copy_stream(nd);
    for (size_t id = 0; id < nd; id++) {
        shares_host[id] = ggml_dev_shares_host_memory(devs[id]);
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(devs[id], &props);
        supports_copy_stream[id] = props.caps.copy_stream;
    }

    bool cache_supported = false;
    if (nd == 1) {
        const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(devs[0]);
        cache_supported = common_fit_auto_moe_cache_backend(
            reg ? ggml_backend_reg_name(reg) : nullptr, moe_cache_auto_explicit);
    }
    const bool auto_moe_cache = common_fit_auto_moe_cache(
        *mparams, *cparams, hp_nex, nd, nd == 1 && shares_host[0], cache_supported);
    if (cparams->moe_cache_auto && cparams->moe_cache_size == 0 && hp_nex > 0 && !auto_moe_cache) {
        LOG_TRC("%s: automatic MoE cache is not supported by this configuration\n", __func__);
    }

    const bool auto_prefetch = common_fit_auto_prefetch_weights(
        *cparams, prefetch_weights_auto, hp_nex, nd, nd == 1 && shares_host[0], nd == 1 && supports_copy_stream[0]);

    std::vector<std::string> dev_names;
    {
        dev_names.reserve(nd);
        size_t max_length = 0;
        for (const auto & dev : devs) {
            std::string name = ggml_backend_dev_name(dev);
            name += " (";
            name += ggml_backend_dev_description(dev);
            name += ")";
            dev_names.push_back(name);
            max_length = std::max(max_length, name.length());
        }
        for (std::string & dn : dev_names) {
            dn.insert(dn.end(), max_length - dn.length(), ' ');
        }
    }

    // Host demand must be measured in the same currency as host availability.
    // The probe loads with LLAMA_LOAD_MODE_NONE, so mb.model counts the full
    // weight bytes as resident buffers — but when the real load maps the file
    // those pages are file-backed and evictable, i.e. exactly the pages the
    // availability metric deliberately leaves in the pool. Next to a device
    // that shares host memory the host's mapped weights count as resident,
    // except the ranges a device's mapping wraps too, which its row already
    // counts (common_fit_host_weights_evictable).
    const bool any_device_shares_host = std::find(shares_host.begin(), shares_host.end(), true) != shares_host.end();
    const bool host_model_evictable = common_fit_host_weights_evictable(
        mparams->load_mode, common_fit_devices_support_mmap(devs), any_device_shares_host);
    auto host_resident = [&](const llama_device_memory_data & host_row, const common_fit_probe_detail & detail) -> int64_t {
        int64_t projected = host_row.mb.total();
        if (host_model_evictable) {
            projected -= host_row.mb.model - detail.host_model_copied;
        } else {
            projected -= detail.host_model_wrapped;
        }
        return projected;
    };
    // the views a device maps weights in wrap the same physical pages twice, so the pool counts them once
    auto shared_pool_used = [&](const dmds_t & dmds, const common_fit_probe_detail & detail) -> int64_t {
        int64_t used = host_resident(dmds.back(), detail);
        for (size_t id = 0; id < nd; id++) {
            if (shares_host[id]) {
                used += dmds[id].mb.total() - (id < detail.view_overlap.size() ? detail.view_overlap[id] : 0);
            }
        }
        return used;
    };

    int64_t sum_free            = 0;
    int64_t sum_projected_free  = 0;
    int64_t sum_projected_used  = 0;
    int64_t sum_projected_model = 0;
    std::vector<int64_t> projected_free_per_device;
    projected_free_per_device.reserve(nd);

    if (nd == 0) {
        sum_projected_used = host_resident(dmds_full.back(), detail_full);
        sum_free           = dmds_full.back().free;
        sum_projected_free = sum_free - sum_projected_used;
        LOG_TRC("%s: projected to use %" PRId64 " MiB of host memory vs. %" PRId64 " MiB of available host memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (sum_projected_free >= margins[0]) {
            LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of system memory, no changes needed\n",
                __func__, sum_projected_free/MiB, margins[0]/MiB);
            record_first_probe();
            return;
        }
    } else {
        if (nd > 1) {
            LOG_TRC("%s: projected memory use with initial parameters [MiB]:\n", __func__);
        }
        for (size_t id = 0; id < nd; id++) {
            const llama_device_memory_data & dmd = dmds_full[id];

            const int64_t projected_used = dmd.mb.total();
            const int64_t projected_free = dmd.free - projected_used;
            projected_free_per_device.push_back(projected_free);

            sum_free            += dmd.free;
            sum_projected_used  += projected_used;
            sum_projected_free  += projected_free;
            sum_projected_model += dmd.mb.model;

            if (nd > 1) {
                LOG_TRC("%s:   - %s: %6" PRId64 " total, %6" PRId64 " used, %6" PRId64 " free vs. target of %6" PRId64 "\n",
                    __func__, dev_names[id].c_str(), dmd.total/MiB, projected_used/MiB, projected_free/MiB, margins[id]/MiB);
            }
        }
        assert(sum_free >= 0 && sum_projected_used >= 0);
        LOG_TRC("%s: projected to use %" PRId64 " MiB of device memory vs. %" PRId64 " MiB of free device memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
    }

    // Combined budget for the host row plus every device that shares physical
    // memory with the host. The per-device rows cannot see this sum: on
    // Apple silicon, a model with most layers on the GPU and the rest on the
    // CPU can pass both individual rows, load, and then fail every decode
    // because the two allocations plus the rest of the system exceed physical
    // memory. Uses the first margin as the host margin (callers size the
    // margins buffer per device with one policy value; the host has no
    // dedicated slot).
    int64_t host_shared_deficit = 0;
    bool    device_rows_ok      = true;
    if (nd > 0) {
        std::vector<int64_t> dev_projected(nd);
        for (size_t id = 0; id < nd; id++) {
            // the pool holds each page once, the views a device maps weights in wrap some twice
            dev_projected[id] = dmds_full[id].mb.total() - detail_full.view_overlap[id];
            if (projected_free_per_device[id] < margins[id]) {
                device_rows_ok = false;
            }
        }
        host_shared_deficit = common_fit_shared_pool_deficit(
            dev_projected, shares_host, dmds_full.back().free, host_resident(dmds_full.back(), detail_full), margins[0]);
        if (host_shared_deficit > 0) {
            LOG_TRC("%s: host + shared-memory devices projected to overshoot available host memory by %" PRId64 " MiB\n",
                __func__, host_shared_deficit/MiB);
        }
    }

    if (nd == 1) {
        if (projected_free_per_device[0] >= margins[0] && host_shared_deficit == 0) {
            LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of free device memory, no changes needed\n",
                __func__, projected_free_per_device[0]/MiB, margins[0]/MiB);
            record_first_probe();
            return;
        }
    } else if (nd > 1) {
        bool changes_needed = host_shared_deficit > 0;
        for (size_t id = 0; id < nd; id++) {
            if (projected_free_per_device[id] < margins[id]) {
                changes_needed = true;
                break;
            }
        }
        if (!changes_needed) {
            LOG_TRC("%s: targets for free memory can be met on all devices, no changes needed\n", __func__);
            record_first_probe();
            return;
        }
    }

    if (auto_prefetch) {
        cparams->prefetch_weights = true;
        // step 1 set an unset context to its full size; the fit with prefetch on may still reduce it
        if (n_ctx_auto) {
            cparams->n_ctx = 0;
        }
        common_params_fit_impl(
            paths_model, mparams, cparams, tensor_split, tensor_buft_overrides, margins_s, n_ctx_min, extra, false, log_level, moe_cache_auto_explicit,
            measurement, extra_state);
        if (mparams->n_gpu_layers == default_mparams.n_gpu_layers) {
            cparams->prefetch_weights = false;
            // the inner fit measured with prefetch on
            if (measurement != nullptr) {
                *measurement = {};
            }
        } else {
            LOG_INF("%s: automatic weight prefetch enabled for fitted host weights\n", __func__);
        }
        return;
    }

    // step 2: try reducing memory use by reducing the context size

    bool pool_short = host_shared_deficit > 0; // the host pool stays short at the context step 2 settles on
    {
        int64_t global_surplus = sum_projected_free;
        if (nd == 0) {
            global_surplus -= margins[0];
        } else {
            for (size_t id = 0; id < nd; id++) {
                global_surplus -= margins[id];
            }
            // the free memory of a shared device is the host pool itself, so its surplus cannot cover the pool's deficit
            if (host_shared_deficit > 0) {
                global_surplus = std::min(global_surplus, -host_shared_deficit);
            }
        }
        if (global_surplus < 0 && !auto_moe_cache) {
            if (nd <= 1) {
                LOG_TRC("%s: cannot meet free memory target of %" PRId64 " MiB, need to reduce device memory by %" PRId64 " MiB\n",
                    __func__, margins[0]/MiB, -global_surplus/MiB);
            } else {
                LOG_TRC(
                    "%s: cannot meet free memory targets on all devices, need to use %" PRId64 " MiB less in total\n",
                    __func__, -global_surplus/MiB);
            }
            if (n_ctx_auto) {
                if (n_ctx_max > n_ctx_min_total) {
                    int64_t sum_used_target = sum_free;
                    if (nd == 0) {
                        sum_used_target -= margins[0];
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_used_target -= margins[id];
                        }
                    }
                    if (nd > 1) {
                        // for multiple devices we need to be more conservative in terms of how much context we think can fit:
                        //   - for dense models only whole layers can be assigned to devices
                        //   - for MoE models only whole tensors can be assigned to devices, which we estimate to be <= 1/3 of a layer
                        //   - on average we expect a waste of 0.5 layers/tensors per device
                        //   - use slightly more than the expected average for nd devices to be safe
                        // n_gpu_layers can legitimately be 0 here (host-forced descent);
                        // an unguarded division faults on x86-64 and silently returns 0
                        // on AArch64.
                        const int64_t model_per_layer = sum_projected_model / std::max(1U, std::min(uint32_t(mparams->n_gpu_layers), hp_ngl));
                        sum_used_target -= (nd + 1) * model_per_layer / (hp_nex == 0 ? 2 : 6);
                    }

                    int64_t sum_projected_used_min_ctx = 0;
                    cparams->n_ctx = n_ctx_min_total;
                    common_fit_probe_detail detail_min_ctx;
                    dmds_t dmds_min_ctx = common_get_device_memory_data_impl(
                        paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level, nullptr, &detail_min_ctx);
                    add_extra_memory(dmds_min_ctx, &detail_min_ctx);
                    if (nd == 0) {
                        sum_projected_used_min_ctx = host_resident(dmds_min_ctx.back(), detail_min_ctx);
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_projected_used_min_ctx += dmds_min_ctx[id].mb.total();
                        }
                    }
                    auto reduced_n_ctx = [&](int64_t used_target, int64_t used, int64_t used_min_ctx) -> uint32_t {
                        if (used <= used_target) {
                            return n_ctx_max;
                        }
                        return common_fit_reduced_n_ctx(used_target, used, used_min_ctx, n_ctx_max, n_ctx_min_total, n_streams);
                    };
                    uint32_t n_ctx_reduced = reduced_n_ctx(sum_used_target, sum_projected_used, sum_projected_used_min_ctx);
                    if (nd > 0) {
                        // the host and the devices that share its memory draw on one pool, the host row alone next to
                        // discrete devices
                        const uint32_t n_ctx_pool = reduced_n_ctx(dmds_full.back().free - margins[0],
                            shared_pool_used(dmds_full, detail_full), shared_pool_used(dmds_min_ctx, detail_min_ctx));
                        pool_short    = n_ctx_pool == 0;
                        n_ctx_reduced = std::min(n_ctx_reduced, n_ctx_pool);
                    }
                    if (n_ctx_reduced > 0) {
                        cparams->n_ctx = n_ctx_reduced;

                        const int64_t bytes_per_ctx = (sum_projected_used - sum_projected_used_min_ctx) / (n_ctx_max - n_ctx_min_total);
                        const int64_t memory_reduction = ((int64_t) n_ctx_max - (int64_t) cparams->n_ctx) * bytes_per_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                        if (nd <= 1) {
                            LOG_TRC("%s: entire model can be fit by reducing context\n", __func__);
                            return;
                        }
                        LOG_TRC("%s: entire model should be fit across devices by reducing context\n", __func__);
                    } else {
                        const int64_t memory_reduction = sum_projected_used - sum_projected_used_min_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                    }
                } else {
                    if (n_ctx_min == UINT32_MAX) {
                        LOG_TRC("%s: user has requested full context size of %" PRIu32 " -> no change\n", __func__, n_ctx_max);
                    } else {
                        LOG_TRC("%s: default model context size is %" PRIu32 " which is <= the min. context size of %" PRIu32 " -> no change\n",
                            __func__, n_ctx_max, n_ctx_min_total);
                    }
                }
            } else {
                LOG_TRC("%s: context size set by user to %" PRIu32 " -> no change\n", __func__, cparams->n_ctx);
            }
        }
    }
    if (nd == 0) {
        throw common_params_fit_exception("was unable to fit model into system memory by reducing context, abort");
    }

    // when every device shares host memory, moving layers between them and the host frees none of that memory
    if (pool_short && std::all_of(shares_host.begin(), shares_host.end(), [](bool shares) { return shares; })) {
        throw common_params_fit_exception(
            "the memory shared by the host and unified devices stays short by reducing context, and moving layers "
            "frees none of it, abort");
    }

    // When only the combined host+shared budget was short (every device row
    // met its own margin), falling through to the generic pinned-parameter
    // throws below would blame n_gpu_layers for a host-memory shortfall.
    // Name the actual cause instead.
    if (host_shared_deficit > 0 && device_rows_ok &&
        mparams->n_gpu_layers != default_mparams.n_gpu_layers) {
        throw common_params_fit_exception(
            "available host memory is short by " + std::to_string(host_shared_deficit/MiB) +
            " MiB for the combined host + unified-device demand, and n_gpu_layers is pinned by the user, abort");
    }

    if (mparams->n_gpu_layers != default_mparams.n_gpu_layers) {
        throw common_params_fit_exception("n_gpu_layers already set by user to " + std::to_string(mparams->n_gpu_layers) + ", abort");
    }
    if (nd > 1) {
        if (!tensor_split) {
            throw common_params_fit_exception("did not provide a buffer to write the tensor_split to, abort");
        }
        if (mparams->tensor_split) {
            for (size_t id = 0; id < nd; id++) {
                if (mparams->tensor_split[id] != 0.0f) {
                    throw common_params_fit_exception("model_params::tensor_split already set by user, abort");
                }
            }
        }
        if (mparams->split_mode == LLAMA_SPLIT_MODE_ROW) {
            throw common_params_fit_exception("changing weight allocation for LLAMA_SPLIT_MODE_ROW not implemented, abort");
        }
    }
    if (!tensor_buft_overrides) {
        throw common_params_fit_exception("did not provide buffer to set tensor_buft_overrides, abort");
    }
    if (mparams->tensor_buft_overrides && (mparams->tensor_buft_overrides->pattern || mparams->tensor_buft_overrides->buft)) {
        throw common_params_fit_exception("model_params::tensor_buft_overrides already set by user, abort");
    }

    // step 3: iteratively fill the back to front with "dense" layers
    //   - for a dense model simply fill full layers, giving each device a contiguous slice of the model
    //   - for a MoE model, same as dense model but with all MoE tensors in system memory

    // utility function that returns a static C string matching the tensors for a specific layer index and layer fraction:
    auto get_overflow_pattern = [&](const size_t il, const common_layer_fraction_t lf) -> const char * {
        constexpr size_t n_strings = 1000;
        if (il >= n_strings) {
            throw std::runtime_error("at most " + std::to_string(n_strings) + " model layers are supported");
        }
        switch (lf) {
            case LAYER_FRACTION_ATTN: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|up|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_UP: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_GATE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_down.*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_MOE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate_up|gate)_(ch|)exps";
                }
                return patterns[il].c_str();
            }
            default:
                GGML_ABORT("fatal error");
        }
    };

    struct ngl_t {
        uint32_t n_layer = 0; // number of total layers
        uint32_t n_part  = 0; // number of partial layers, <= n_layer

        // for the first partial layer varying parts can overflow, all further layers use LAYER_FRACTION_MOE:
        common_layer_fraction_t overflow_type = LAYER_FRACTION_MOE;

        uint32_t n_full() const {
            assert(n_layer >= n_part);
            return n_layer - n_part;
        }
    };

    const size_t ntbo = llama_max_tensor_buft_overrides();

    // utility function to set n_gpu_layers and tensor_split
    auto set_ngl_tensor_split_tbo = [&](
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts,
            llama_model_params & mparams) {
        mparams.n_gpu_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            mparams.n_gpu_layers += ngl_per_device[id].n_layer;
            if (nd > 1) {
                tensor_split[id] = ngl_per_device[id].n_layer;
            }
        }
        assert(uint32_t(mparams.n_gpu_layers) <= hp_ngl + 1);
        uint32_t il0 = hp_ngl + 1 - mparams.n_gpu_layers; // start index for tensor buft overrides

        // the skipped NextN layers come right before the output layer, put them on the same device as the output layer
        // so that the layers assigned by the model loader match the layers above
        if (hp_nsk > 0 && mparams.n_gpu_layers > 0) {
            mparams.n_gpu_layers += hp_nsk;
            if (nd > 1) {
                // the last devices have no layers if not even the output layer fits
                size_t id_last = nd - 1;
                while (ngl_per_device[id_last].n_layer == 0) {
                    id_last--;
                }
                tensor_split[id_last] += hp_nsk;
            }
        }

        mparams.tensor_split = tensor_split;

        size_t itbo = 0;
        for (size_t id = 0; id < nd; id++) {
            il0 += ngl_per_device[id].n_full();
            for (uint32_t il = il0; il < il0 + ngl_per_device[id].n_part; il++) {
                if (itbo + 1 >= ntbo) {
                    tensor_buft_overrides[itbo].pattern = nullptr;
                    tensor_buft_overrides[itbo].buft    = nullptr;
                    itbo++;
                    mparams.tensor_buft_overrides = tensor_buft_overrides;
                    throw common_params_fit_exception("llama_max_tensor_buft_overrides() == "
                        + std::to_string(ntbo) + " is insufficient for model");
                }
                tensor_buft_overrides[itbo].pattern = get_overflow_pattern(il, il == il0 ? ngl_per_device[id].overflow_type : LAYER_FRACTION_MOE);
                tensor_buft_overrides[itbo].buft = il == il0 ? overflow_bufts[id] : ggml_backend_cpu_buffer_type();
                itbo++;
            }
            il0 += ngl_per_device[id].n_part;
        }
        tensor_buft_overrides[itbo].pattern = nullptr;
        tensor_buft_overrides[itbo].buft    = nullptr;
        itbo++;
        mparams.tensor_buft_overrides = tensor_buft_overrides;
    };

    // the placement get_memory_for_layers measured last, kept for the check of the final placement
    struct measured_placement {
        std::vector<ngl_t>                      ngl_per_device;
        std::vector<ggml_backend_buffer_type_t> overflow_bufts;
        dmds_t                                  dmds;
        common_fit_probe_detail                 detail;

        bool same_as(const std::vector<ngl_t> & ngl, const std::vector<ggml_backend_buffer_type_t> & bufts) const {
            if (ngl.size() != ngl_per_device.size() || bufts != overflow_bufts) {
                return false;
            }
            for (size_t id = 0; id < ngl.size(); id++) {
                if (ngl[id].n_layer != ngl_per_device[id].n_layer || ngl[id].n_part != ngl_per_device[id].n_part ||
                        ngl[id].overflow_type != ngl_per_device[id].overflow_type) {
                    return false;
                }
            }
            return true;
        }
    };
    measured_placement last_measured;

    // utility function that returns the memory use per device for given numbers of layers per device
    auto get_memory_for_layers = [&](
            const char * func_name,
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts) -> std::vector<int64_t> {
        llama_model_params mparams_copy = *mparams;
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, mparams_copy);

        common_fit_probe_detail detail_nl;
        dmds_t dmd_nl = common_get_device_memory_data_impl(
            paths_model, &mparams_copy, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level, nullptr, &detail_nl);
        add_extra_memory(dmd_nl, &detail_nl);
        last_measured = { ngl_per_device, overflow_bufts, dmd_nl, detail_nl };

        LOG_TRC("%s: memory for test allocation by device:\n", func_name);
        for (size_t id = 0; id < nd; id++) {
            const ngl_t & n = ngl_per_device[id];
            LOG_TRC(
                "%s: id=%zu, n_layer=%2" PRIu32 ", n_part=%2" PRIu32 ", overflow_type=%d, mem=%6" PRId64 " MiB\n",
                func_name, id, n.n_layer, n.n_part, int(n.overflow_type), dmd_nl[id].mb.total()/MiB);
        }

        std::vector<int64_t> ret;
        ret.reserve(nd);
        for (size_t id = 0; id < nd; id++) {
            ret.push_back(dmd_nl[id].mb.total());
        }
        return ret;
    };

    int64_t global_surplus_cpu_moe = 0;
    size_t auto_moe_cache_size = 0;
    if (hp_nex > 0) {
        const static std::string pattern_moe_all = "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps"; // matches all MoE tensors
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        tensor_buft_overrides[0] = {pattern_moe_all.c_str(), cpu_buft};
        tensor_buft_overrides[1] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;

        LOG_TRC("%s: getting device memory data with all MoE tensors moved to system memory:\n", __func__);
        dmds_t dmds_cpu_moe = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
        add_extra_memory(dmds_cpu_moe);

        if (auto_moe_cache) {
            constexpr int64_t cache_percent = 10;
            const int64_t expert_memory = dmds_full[0].mb.model - dmds_cpu_moe[0].mb.model;
            if (expert_memory > 0) {
                auto_moe_cache_size = size_t(expert_memory * cache_percent / 100);
                LOG_INF("%s: automatic MoE cache = %.2f MiB (%" PRId64 "%% of %.2f MiB expert weights)\n",
                    __func__, auto_moe_cache_size / double(MiB), cache_percent, expert_memory / double(MiB));
            }
        }

        for (size_t id = 0; id < nd; id++) {
            global_surplus_cpu_moe += dmds_cpu_moe[id].free;
            global_surplus_cpu_moe -= int64_t(dmds_cpu_moe[id].mb.total()) + margins[id];
        }

        if (global_surplus_cpu_moe > 0) {
            LOG_TRC("%s: with only dense weights in device memory there is a total surplus of %" PRId64 " MiB\n",
                __func__, global_surplus_cpu_moe/MiB);
        } else {
            LOG_TRC("%s: with only dense weights in device memory there is still a total deficit of %" PRId64 " MiB\n",
                __func__, -global_surplus_cpu_moe/MiB);
        }

        // reset
        tensor_buft_overrides[0] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;
    }

    if (auto_moe_cache_size > 0) {
        cparams->moe_cache_size = auto_moe_cache_size;
        common_params_fit_impl(
            paths_model, mparams, cparams, tensor_split, tensor_buft_overrides, margins_s, n_ctx_min, extra, prefetch_weights_auto, log_level, moe_cache_auto_explicit,
            measurement, extra_state);
        return;
    }

    std::vector<int64_t> targets; // maximum acceptable memory use per device
    targets.reserve(nd);
    // Resident host demand at the full-parameter probe caps the budget of
    // devices that draw from the host pool. Layers moved to the host add to
    // that demand, so the final placement is checked against the pool again.
    const int64_t host_resident_full = host_resident(dmds_full.back(), detail_full);
    size_t n_shares_host = 0;
    for (size_t id = 0; id < nd; id++) {
        n_shares_host += shares_host[id] ? 1 : 0;
    }
    for (size_t id = 0; id < nd; id++) {
        int64_t target = dmds_full[id].free - margins[id];
        if (shares_host[id]) {
            // The device's "free" is the same physical pool the host row
            // draws from; leave room for the host's own demand and margin or
            // step 3 fills the pool and starves the host. The budget is split
            // between the shared devices so they cannot each claim all of it.
            const int64_t pool_target = common_fit_shared_pool_target(
                dmds_full.back().free, host_resident_full, margins[0], n_shares_host);
            target = std::min(target, pool_target);
        }
        targets.push_back(target);
        LOG_TRC("%s: id=%zu, target=%" PRId64 " MiB\n", __func__, id, targets[id]/MiB);
    }

    auto set_placement_within_shared_pool = [&](
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts) {
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
        if (!any_device_shares_host) {
            return;
        }
        if (!last_measured.same_as(ngl_per_device, overflow_bufts)) {
            common_fit_probe_detail detail_placed;
            dmds_t dmds_placed = common_get_device_memory_data_impl(
                paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level, nullptr, &detail_placed);
            add_extra_memory(dmds_placed, &detail_placed);
            last_measured = { ngl_per_device, overflow_bufts, dmds_placed, detail_placed };
        }
        const int64_t pool_free_after = dmds_full.back().free - shared_pool_used(last_measured.dmds, last_measured.detail);
        if (pool_free_after < margins[0]) {
            throw common_params_fit_exception("the placement leaves " + std::to_string(pool_free_after/MiB) +
                " MiB of the memory shared by the host and unified devices, short of the " +
                std::to_string(margins[0]/MiB) + " MiB target, abort");
        }
    };

    std::vector<ggml_backend_buffer_type_t> overflow_bufts; // which bufts the first partial layer of a device overflows to:
    overflow_bufts.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        overflow_bufts.push_back(ggml_backend_cpu_buffer_type());
    }

    std::vector<ngl_t> ngl_per_device(nd);
    std::vector<int64_t> mem = get_memory_for_layers(__func__, ngl_per_device, overflow_bufts);

    // optimize the number of layers per device using the method of false position:
    //   - ngl_per_device has 0 layers for each device, lower bound
    //   - try a "high" configuration where a device is given all unassigned layers
    //   - interpolate the memory use / layer between low and high linearly to get a guess where it meets our target
    //   - check memory use of our guess, replace either the low or high bound
    //   - once we only have a difference of a single layer, stop and return the lower bound that just barely still fits
    //   - the last device has the output layer, which cannot be a partial layer
    if (hp_nex == 0) {
        LOG_TRC("%s: filling dense layers back-to-front:\n", __func__);
    } else {
        LOG_TRC("%s: filling dense-only layers back-to-front:\n", __func__);
    }
    for (int id = nd - 1; id >= 0; id--) {
        uint32_t n_unassigned = hp_ngl + 1;
        for (size_t jd = id + 1; jd < nd; ++jd) {
            assert(n_unassigned >= ngl_per_device[jd].n_layer);
            n_unassigned -= ngl_per_device[jd].n_layer;
        }

        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        ngl_per_device_high[id].n_layer = n_unassigned;
        if (hp_nex > 0) {
            ngl_per_device_high[id].n_part = size_t(id) < nd - 1 ? ngl_per_device_high[id].n_layer : ngl_per_device_high[id].n_layer - 1;
        }
        if (ngl_per_device_high[id].n_layer > 0) {
            std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);
            if (mem_high[id] > targets[id]) {
                assert(ngl_per_device_high[id].n_layer > ngl_per_device[id].n_layer);
                uint32_t delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                LOG_TRC("%s: start filling device %" PRIu32 ", delta=%" PRIu32 "\n", __func__, id, delta);
                while (delta > 1) {
                    uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                    step_size = std::max(step_size, uint32_t(1));
                    step_size = std::min(step_size, delta - 1);

                    std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                    ngl_per_device_test[id].n_layer += step_size;
                    if (hp_nex) {
                        ngl_per_device_test[id].n_part += size_t(id) == nd - 1 && ngl_per_device_test[id].n_part == 0 ?
                            step_size - 1 : step_size; // the first layer is the output layer which must always be full
                    }
                    const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                    if (mem_test[id] <= targets[id]) {
                        ngl_per_device = ngl_per_device_test;
                        mem            = mem_test;
                        LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
                    } else {
                        ngl_per_device_high = ngl_per_device_test;
                        mem_high            = mem_test;
                        LOG_TRC("%s: set ngl_per_device_high[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device_high[id].n_layer);
                    }
                    delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                }
            } else {
                assert(ngl_per_device_high[id].n_layer == n_unassigned);
                ngl_per_device = ngl_per_device_high;
                mem            = mem_high;
                LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers, %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, mem[id]/MiB, projected_margin/MiB);
    }
    if (hp_nex == 0 || global_surplus_cpu_moe <= 0) {
        set_placement_within_shared_pool(ngl_per_device, overflow_bufts);
        return;
    }

    // step 4: for a MoE model where all dense tensors fit,
    //     convert the dense-only layers in the back to full layers in the front until all devices are full
    // essentially the same procedure as for the dense-only layers except front-to-back
    // also, try fitting at least part of one more layer to reduce waste for "small" GPUs with e.g. 24 GiB VRAM

    size_t id_dense_start = nd;
    for (int id = nd - 1; id >= 0; id--) {
        if (ngl_per_device[id].n_layer > 0) {
            id_dense_start = id;
            continue;
        }
        break;
    }
    assert(id_dense_start < nd);

    LOG_TRC("%s: converting dense-only layers to full layers and filling them front-to-back with overflow to next device/system memory:\n", __func__);
    for (size_t id = 0; id <= id_dense_start && id_dense_start < nd; id++) {
        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        for (size_t jd = id_dense_start; jd < nd; jd++) {
            const uint32_t n_layer_move = jd < nd - 1 ? ngl_per_device_high[jd].n_layer : ngl_per_device_high[jd].n_layer - 1;
            ngl_per_device_high[id].n_layer += n_layer_move;
            ngl_per_device_high[jd].n_layer -= n_layer_move;
            ngl_per_device_high[jd].n_part = 0;
        }
        size_t id_dense_start_high = nd - 1;
        std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);

        if (mem_high[id] > targets[id]) {
            assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
            uint32_t delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            while (delta > 1) {
                uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                step_size = std::max(step_size, uint32_t(1));
                step_size = std::min(step_size, delta - 1);

                std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                size_t id_dense_start_test = id_dense_start;
                uint32_t n_converted_test = 0;
                for (;id_dense_start_test < nd; id_dense_start_test++) {
                    const uint32_t n_convert_jd = std::min(step_size - n_converted_test, ngl_per_device_test[id_dense_start_test].n_part);
                    ngl_per_device_test[id_dense_start_test].n_layer -= n_convert_jd;
                    ngl_per_device_test[id_dense_start_test].n_part -= n_convert_jd;
                    ngl_per_device_test[id].n_layer += n_convert_jd;
                    n_converted_test += n_convert_jd;

                    if (ngl_per_device_test[id_dense_start_test].n_part > 0) {
                        break;
                    }
                }
                const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                if (mem_test[id] <= targets[id]) {
                    ngl_per_device = ngl_per_device_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                } else {
                    ngl_per_device_high = ngl_per_device_test;
                    mem_high            = mem_test;
                    id_dense_start_high = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device_high[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start_high=%zu\n",
                        __func__, id, ngl_per_device_high[id].n_layer, ngl_per_device_high[id].n_part, id_dense_start_high);
                }
                assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
                delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            }
        } else {
            ngl_per_device = ngl_per_device_high;
            mem            = mem_high;
            id_dense_start = id_dense_start_high;
            LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
        }

        // try to fit at least part of one more layer
        if (ngl_per_device[id_dense_start].n_layer > (id < nd - 1 ? 0 : 1)) {
            std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
            size_t id_dense_start_test = id_dense_start;
            ngl_per_device_test[id_dense_start_test].n_layer--;
            ngl_per_device_test[id_dense_start_test].n_part--;
            ngl_per_device_test[id].n_layer++;
            ngl_per_device_test[id].n_part++;
            if (ngl_per_device_test[id_dense_start_test].n_part == 0) {
                id_dense_start_test++;
            }
            ngl_per_device_test[id].overflow_type = LAYER_FRACTION_UP;
            std::vector<ggml_backend_buffer_type_t> overflow_bufts_test = overflow_bufts;
            if (id < nd - 1) {
                overflow_bufts_test[id] = ggml_backend_dev_buffer_type(devs[id + 1]);
            }
            LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_UP\n", __func__);
            std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
            if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                ngl_per_device = ngl_per_device_test;
                overflow_bufts = overflow_bufts_test;
                mem            = mem_test;
                id_dense_start = id_dense_start_test;
                LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", UP), id_dense_start=%zu\n",
                    __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);

                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_GATE;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_GATE\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", GATE), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            } else {
                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_ATTN;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_ATTN\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", ATTN), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    // print info for devices that were not changed during the conversion from dense only to full layers:
    for (size_t id = id_dense_start + 1; id < nd; id++) {
        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    set_placement_within_shared_pool(ngl_per_device, overflow_bufts);
}

static enum common_params_fit_status common_fit_params_with_measurement(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams,
        float * tensor_split,
        llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins,
        uint32_t n_ctx_min,
        const common_fit_extra_model * extra,
        bool prefetch_weights_auto,
        ggml_log_level log_level,
        bool moe_cache_auto_explicit,
        common_fit_measurement * measurement) {
    const int64_t t0_us = llama_time_us();
    common_params_fit_status status = COMMON_PARAMS_FIT_STATUS_SUCCESS;
    // The impl mutates the params while it works (e.g. n_ctx during the
    // context-reduction probe). Callers that continue after failure would
    // otherwise load with a half-mutated configuration, silently clamping
    // the context.
    const llama_model_params   mparams_original = *mparams;
    const llama_context_params cparams_original = *cparams;
    // The structs only hold pointers to these caller-owned writable buffers.
    std::vector<float> split_original;
    std::vector<llama_model_tensor_buft_override> overrides_original;
    if (tensor_split) {
        split_original.assign(tensor_split, tensor_split + llama_max_devices());
    }
    if (tensor_buft_overrides) {
        // Explicit overrides can be compact. Save through the terminator only.
        // Restoring the terminator also hides any fitted entries.
        for (size_t i = 0; i < llama_max_tensor_buft_overrides(); ++i) {
            overrides_original.push_back(tensor_buft_overrides[i]);
            if (!tensor_buft_overrides[i].pattern) {
                break;
            }
        }
    }
    try {
        common_fit_extra_state extra_state;
        common_params_fit_impl(
            paths_model, mparams, cparams, tensor_split, tensor_buft_overrides, margins, n_ctx_min, extra, prefetch_weights_auto, log_level, moe_cache_auto_explicit,
            measurement, extra_state);
        LOG_TRC("%s: successfully fit params to free device memory\n", __func__);
    } catch (const common_params_fit_exception & e) {
        LOG_WRN("%s: failed to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_FAILURE;
    } catch (const std::runtime_error & e) {
        LOG_ERR("%s: encountered an error while trying to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_ERROR;
    } catch (const std::exception & e) {
        // A preflight gate must never take the caller down.
        LOG_ERR("%s: unexpected error while trying to fit params: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_ERROR;
    }
    if (status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
        std::copy(split_original.begin(), split_original.end(), tensor_split);
        std::copy(overrides_original.begin(), overrides_original.end(), tensor_buft_overrides);
        *mparams = mparams_original;
        *cparams = cparams_original;
    }
    const int64_t t1_us = llama_time_us();
    LOG_TRC("%s: fitting params to free memory took %.2f seconds\n", __func__, (t1_us - t0_us) * 1e-6);
    return status;
}

enum common_params_fit_status common_fit_params(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams,
        float * tensor_split,
        llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins,
        uint32_t n_ctx_min,
        const common_fit_extra_model * extra,
        bool prefetch_weights_auto,
        ggml_log_level log_level,
        bool moe_cache_auto_explicit) {
    return common_fit_params_with_measurement(
        paths_model, mparams, cparams, tensor_split, tensor_buft_overrides, margins, n_ctx_min, extra, prefetch_weights_auto, log_level, moe_cache_auto_explicit,
        nullptr);
}

enum common_params_fit_status common_fit_params_measured(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams,
        float * tensor_split,
        llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins,
        uint32_t n_ctx_min,
        const common_fit_extra_model * extra,
        bool prefetch_weights_auto,
        ggml_log_level log_level,
        common_fit_measurement * measurement,
        bool moe_cache_auto_explicit) {
    GGML_ASSERT(measurement != nullptr);
    *measurement = {};
    const common_params_fit_status status = common_fit_params_with_measurement(
        paths_model, mparams, cparams, tensor_split, tensor_buft_overrides, margins, n_ctx_min, extra, prefetch_weights_auto, log_level, moe_cache_auto_explicit,
        measurement);
    // a failed fit restores the caller's parameters, so the fit's own probes do not describe them
    if (status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
        *measurement = {};
    }
    if (status == COMMON_PARAMS_FIT_STATUS_ERROR || measurement->measured) {
        return status;
    }
    try {
        measurement->memory = common_get_device_memory_data(
            paths_model, mparams, cparams, measurement->devs, measurement->n_layer, measurement->n_layer_skip,
            measurement->n_ctx_train, measurement->n_expert, log_level);
        measurement->measured = true;
    } catch (const std::exception & e) {
        LOG_WRN("%s: failed to measure the fitted params: %s\n", __func__, e.what());
        *measurement = {};
    }
    return status;
}

std::vector<common_memory_breakdown_row> common_memory_breakdown_rows(const struct llama_context * ctx) {
    const auto * model = llama_get_model(ctx);

    std::vector<ggml_backend_dev_t> devices;
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devices.push_back(llama_model_get_device(model, i));
    }

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    const std::vector<std::string> desc_prefixes_strip = {"NVIDIA ", "GeForce ", "Tesla ", "AMD ", "Radeon ", "Instinct "};

    // track seen buffer types to avoid double counting:
    std::set<ggml_backend_buffer_type_t> seen_buffer_types;

    // accumulative memory breakdown for each device and for host:
    std::vector<llama_memory_breakdown_data> mb_dev(devices.size());
    llama_memory_breakdown_data              mb_host;

    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (ggml_backend_buft_is_host(buft)) {
            mb_host.model   += mb.model;
            mb_host.context += mb.context;
            mb_host.compute += mb.compute;
            seen_buffer_types.insert(buft);
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev) {
            int i_dev = -1;
            for (size_t i = 0; i < devices.size(); i++) {
                if (devices[i] == dev) {
                    i_dev = i;
                    break;
                }
            }
            if (i_dev != -1) {
                mb_dev[i_dev].model   += mb.model;
                mb_dev[i_dev].context += mb.context;
                mb_dev[i_dev].compute += mb.compute;
                seen_buffer_types.insert(buft);
                continue;
            }
        }
    }

    std::vector<common_memory_breakdown_row> rows;
    rows.reserve(devices.size() + 1 + memory_breakdown.size());

    for (size_t i = 0; i < devices.size(); i++) {
        ggml_backend_dev_t dev = devices[i];

        common_memory_breakdown_row row;
        row.kind        = common_memory_breakdown_row::DEVICE;
        row.name        = ggml_backend_dev_name(dev);
        row.description = ggml_backend_dev_description(dev);
        for (const std::string & prefix : desc_prefixes_strip) {
            if (row.description.length() >= prefix.length() && row.description.substr(0, prefix.length()) == prefix) {
                row.description = row.description.substr(prefix.length());
            }
        }

        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        row.total   = total;
        row.free    = free;
        row.model   = mb_dev[i].model;
        row.context = mb_dev[i].context;
        row.compute = mb_dev[i].compute;
        rows.push_back(std::move(row));
    }

    {
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::HOST;
        row.name    = "Host";
        row.model   = mb_host.model;
        row.context = mb_host.context;
        row.compute = mb_host.compute;
        rows.push_back(std::move(row));
    }

    // all remaining buffer types:
    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (seen_buffer_types.count(buft) == 1) {
            continue;
        }
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::BUFFER_TYPE;
        row.name    = ggml_backend_buft_name(buft);
        row.model   = mb.model;
        row.context = mb.context;
        row.compute = mb.compute;
        rows.push_back(std::move(row));

        seen_buffer_types.insert(buft);
    }

    return rows;
}

void common_memory_breakdown_print(const struct llama_context * ctx) {
    const std::vector<common_memory_breakdown_row> rows = common_memory_breakdown_rows(ctx);

    std::vector<std::array<std::string, 9>> table_data;
    table_data.reserve(rows.size() + 1);

    // same data as the table below, for --log-jsonl consumers
    common_json json_rows = common_json::array();
    const std::string template_header = "%s: | %s | %s   %s    %s   %s   %s   %s    %s |\n";
    const std::string template_gpu    = "%s: | %s | %s = %s + (%s = %s + %s + %s) + %s |\n";
    const std::string template_other  = "%s: | %s | %s   %s    %s = %s + %s + %s    %s |\n";

    table_data.push_back({template_header, "memory breakdown [MiB]", "total", "free", "self", "model", "context", "compute", "unaccounted"});

    constexpr size_t MiB = 1024 * 1024;

    for (const auto & row : rows) {
        const size_t self = row.model + row.context + row.compute;

        if (row.kind == common_memory_breakdown_row::DEVICE) {
            const int64_t unaccounted = row.total - row.free - static_cast<int64_t>(self);

            table_data.push_back({
                template_gpu,
                "  - " + row.name + " (" + row.description + ")",
                std::to_string(row.total / MiB),
                std::to_string(row.free / MiB),
                std::to_string(self / MiB),
                std::to_string(row.model / MiB),
                std::to_string(row.context / MiB),
                std::to_string(row.compute / MiB),
                std::to_string(unaccounted / static_cast<int64_t>(MiB))});

            json_rows.push_back({
                {"kind",        "device"},
                {"name",        row.name},
                {"description", row.description},
                {"total",       row.total / MiB},
                {"free",        row.free / MiB},
                {"self",        self / MiB},
                {"model",       row.model / MiB},
                {"context",     row.context / MiB},
                {"compute",     row.compute / MiB},
                {"unaccounted", unaccounted / static_cast<int64_t>(MiB)},
            });
            continue;
        }

        table_data.push_back({
            template_other,
            "  - " + row.name,
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(row.model / MiB),
            std::to_string(row.context / MiB),
            std::to_string(row.compute / MiB),
            ""}); // unaccounted

        json_rows.push_back({
            {"kind",    row.kind == common_memory_breakdown_row::HOST ? "host" : "buffer_type"},
            {"name",    row.name},
            {"self",    self / MiB},
            {"model",   row.model / MiB},
            {"context", row.context / MiB},
            {"compute", row.compute / MiB},
        });
    }

    for (size_t j = 1; j < table_data[0].size(); j++) {
        size_t max_len = 0;
        for (const auto & td : table_data) {
            max_len = std::max(max_len, td[j].length());
        }
        for (auto & td : table_data) {
            td[j].insert(j == 1 ? td[j].length() : 0, max_len - td[j].length(), ' ');
        }
    }
    for (const auto & td : table_data) {
        LOG_TRC(td[0].c_str(),
            __func__, td[1].c_str(), td[2].c_str(), td[3].c_str(), td[4].c_str(), td[5].c_str(),
            td[6].c_str(), td[7].c_str(), td[8].c_str());
    }

    LOG_JSON("fit_memory_breakdown", common_json({
        {"unit", "MiB"},
        {"rows", json_rows},
    }));
}

void common_fit_print(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams) {
    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nsk = 0; // number of skipped NextN layers, counted by the model loader but not by hp_ngl
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    auto dmd = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, GGML_LOG_LEVEL_ERROR);
    GGML_ASSERT(dmd.size() == devs.size() + 1);

    for (size_t id = 0; id < devs.size(); id++) {
        printf("%s ",  ggml_backend_dev_name(devs[id]));
        printf("%zu ", dmd[id].mb.model/1024/1024);
        printf("%zu ", dmd[id].mb.context/1024/1024);
        printf("%zu ", dmd[id].mb.compute/1024/1024);
        printf("\n");
    }

    printf("Host ");
    printf("%zu ", dmd.back().mb.model/1024/1024);
    printf("%zu ", dmd.back().mb.context/1024/1024);
    printf("%zu ", dmd.back().mb.compute/1024/1024);
    printf("\n");
}
