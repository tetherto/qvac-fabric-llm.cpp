#include "llama-coreml-ffn-impl.h"
#include "llama-coreml-ffn-plan.h"
#include "llama-context.h"

#include "gguf.h"

#ifdef LLAMA_USE_COREML_FFN
#include "ggml-metal.h"
#endif

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
// with the int8 weights once per loaded program, an upper estimate of every measurement on an M4: 0.8B and 2B keep
// about their int8 weights resident per program, 4B and 9B less
constexpr size_t coreml_ffn_overhead = size_t(192) << 20;

// a u32 key, or a u32 array with one value for every layer; 0 if missing or not uniform
uint32_t gguf_uniform_u32(const gguf_context * ctx, const std::string & key) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) { return 0; }
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_UINT32) { return gguf_get_val_u32(ctx, id); }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, id) != GGUF_TYPE_UINT32 ||
            gguf_get_arr_n(ctx, id) == 0) { return 0; }
    const auto * values = static_cast<const uint32_t *>(gguf_get_arr_data(ctx, id));
    for (size_t i = 1; i < gguf_get_arr_n(ctx, id); ++i) {
        if (values[i] != values[0]) { return 0; }
    }
    return values[0];
}
} // namespace

size_t llama_coreml_ffn_memory_estimate(const char * path, const llama_coreml_ffn_params * params) {
    if (!llama_supports_coreml_ffn() || !path || !params) { return 0; }
    std::unique_ptr<gguf_context, decltype(&gguf_free)> ctx(gguf_init_from_file(path, {true, nullptr}), gguf_free);
    if (!ctx) { return 0; }
    const int64_t arch = gguf_find_key(ctx.get(), "general.architecture");
    if (arch < 0 || gguf_get_kv_type(ctx.get(), arch) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(ctx.get(), arch)) != "qwen35") { return 0; }
    const int64_t hidden = gguf_uniform_u32(ctx.get(), "qwen35.embedding_length");
    const int64_t channels = gguf_uniform_u32(ctx.get(), "qwen35.feed_forward_length");
    const int64_t n_layer = gguf_uniform_u32(ctx.get(), "qwen35.block_count");
    // the shapes llama_coreml_ffn_load accepts
    const bool supported = (hidden == 1024 && channels == 3584 && n_layer == 24) || (hidden == 2048 && channels == 6144 && n_layer == 24) ||
        (hidden == 2560 && channels == 9216 && n_layer == 32) || (hidden == 4096 && channels == 12288 && n_layer == 32) ||
        (hidden == 5120 && channels == 17408 && n_layer == 64);
    const int64_t metal = params->metal_channels;
    if (!supported || params->n_packages < 1 || params->n_packages > 2 || metal <= 0 || metal >= channels ||
            (channels - metal) % params->n_packages != 0) { return 0; }
    bool large, small;
    llama_coreml_ffn_programs(hidden, params->n_packages, params->min_tokens, large, small);
    // int8 gate, up and down weights of the Core ML channels, once per loaded program
    const size_t weights = size_t(n_layer) * size_t(channels - metal) * size_t(hidden) * 3;
    return weights * (size_t(large) + size_t(small)) + coreml_ffn_overhead;
}

llama_coreml_ffn_params llama_coreml_ffn_default_params() {
    // Ultra chips have two 16-core Neural Engines and run two programs at once
    if (llama_coreml_ffn_neural_engine_cores() > 16) {
        return {nullptr, 8192, 2, 256};
    }
    return {nullptr, 11264, 1, 256};
}

bool llama_supports_coreml_ffn() {
#ifdef LLAMA_USE_COREML_FFN
    return true;
#else
    return false;
#endif
}

bool llama_set_coreml_ffn(llama_context * ctx, const llama_coreml_ffn_params * params, char * error, size_t error_size) {
    if (error && error_size) { error[0] = '\0'; }
    if (!ctx) {
        if (error && error_size) { snprintf(error, error_size, "null llama context"); }
        return false;
    }
    return ctx->set_coreml_ffn(params, error, error_size);
}

bool llama_context::set_coreml_ffn(const llama_coreml_ffn_params * params, char * error, size_t error_size) {
    try {
        synchronize();
        decltype(coreml_ffn) candidate(nullptr, llama_coreml_ffn_free);
        if (params) {
            if (!llama_supports_coreml_ffn()) {
                throw std::runtime_error("Core ML FFN support was not built (enable -DLLAMA_COREML=ON)");
            }
            if (!cparams.op_offload || !cparams.offload_kqv || cparams.training || cparams.training_ctx || cparams.cb_eval ||
                    cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || !ctx_compute.expired() || compute_share_source) {
                throw std::runtime_error("Core ML FFN requires a default inference context with Metal offload, its own scheduler and no eval callback");
            }
#ifdef LLAMA_USE_COREML_FFN
            // Core ML reads and writes the compute buffers directly; mapped weights can be shared while these are private.
            // Without MTL0, llama_coreml_ffn_load reports the missing Metal device.
            for (const auto & backend : backends) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
                if (dev && std::string(ggml_backend_dev_name(dev)) == "MTL0" &&
                        !ggml_backend_metal_buft_is_shared(ggml_backend_sched_get_buffer_type(sched.get(), backend.get()))) {
                    throw std::runtime_error("Core ML FFN requires shared Metal compute buffers");
                }
            }
#endif
            candidate.reset(llama_coreml_ffn_load(model, *params));
        }
        // Graphs contain pointers into the old runtime, so invalidate them before replacing it.
        for (auto & graph : gf_res_prev) { if (graph) { graph->reset(); } }
        gf_res_reserve->reset();
        gf_res_prev_active = nullptr;
        ggml_backend_sched_reset(sched.get());
        coreml_ffn = std::move(candidate);
        sched_need_reserve = true;
        return true;
    } catch (const std::exception & failure) {
        if (error && error_size) { snprintf(error, error_size, "%s", failure.what()); }
        return false;
    }
}

#ifndef LLAMA_USE_COREML_FFN
llama_coreml_ffn * llama_coreml_ffn_load(const llama_model &, const llama_coreml_ffn_params &) { return nullptr; }
int llama_coreml_ffn_neural_engine_cores() { return 0; }
void llama_coreml_ffn_free(llama_coreml_ffn *) {}
bool llama_coreml_ffn_check(llama_coreml_ffn *) { return true; }
ggml_tensor * llama_coreml_ffn_build(llama_coreml_ffn *, ggml_context *, ggml_cgraph *,
        ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, int) { return nullptr; }
#endif
