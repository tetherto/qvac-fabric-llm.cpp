#pragma once

#include "ggml-backend.h"
#include "llama.h"
#include "qwen-chat-model.h"

#include <exception>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace qwen_chat {

class inference_session {
  public:
    inference_session(const fs::path & path, const expert_stream_config * stream, uint32_t context_size, int threads, int metal_layers) : provider(stream ? std::make_unique<NativeExpertStream>(*stream) : nullptr),
                                                                                                                                          model(nullptr, llama_model_free),
                                                                                                                                          ctx(nullptr, llama_free),
                                                                                                                                          batch(nullptr, llama_batch_ext_free),
                                                                                                                                          sampler(nullptr, llama_sampler_free) {
        auto               model_params = llama_model_default_params();
        ggml_backend_dev_t devices[]    = { nullptr, nullptr };
        if (metal_layers > 0) {
            devices[0] = ggml_backend_dev_by_name("MTL0");
            require(devices[0] != nullptr, "The runtime does not expose the MTL0 Metal device");
        }
        model_params.devices         = devices;
        model_params.n_gpu_layers    = metal_layers;
        model_params.load_mode       = LLAMA_LOAD_MODE_MMAP;
        model_params.lazy_mode       = LLAMA_LAZY_MODE_ON;
        model_params.use_extra_bufts = false;
        model.reset(llama_model_load_from_file(path.c_str(), model_params));
        require(model != nullptr, "Unable to open GGUF in llama.cpp");
        vocab = llama_model_get_vocab(model.get());

        auto params            = llama_context_default_params();
        params.n_ctx           = context_size;
        params.n_batch         = 1;
        params.n_ubatch        = 1;
        params.n_threads       = threads;
        params.n_threads_batch = threads;
        params.offload_kqv     = metal_layers > 0;
        params.op_offload      = metal_layers > 0;
        if (provider) {
            params.cb_eval           = observe;
            params.cb_eval_user_data = this;
        }
        ctx.reset(llama_init_from_model(model.get(), params));
        require(ctx != nullptr, "Unable to initialize the decoder");
        batch.reset(llama_batch_ext_init(ctx.get()));
        sampler.reset(llama_sampler_init_greedy());
        require(batch != nullptr && sampler != nullptr, "Unable to initialize decode inputs");
    }

    int tokenize(const std::string & text, int32_t * tokens, int capacity, bool first, bool special) const {
        require(text.size() <= INT32_MAX, "Input is too large to tokenize");
        return llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), tokens, capacity, first, special);
    }

    int piece(int32_t token, char * buffer, int32_t capacity) const {
        return llama_token_to_piece(vocab, token, buffer, capacity, 0, false);
    }

    const ExpertStreamStats & stats() const {
        return provider->stats();
    }

    size_t cache_bytes() const {
        return provider->cached_bytes();
    }

    int32_t threads() const {
        return llama_n_threads(ctx.get());
    }

    bool is_eog(int32_t token) const {
        return llama_vocab_is_eog(vocab, token);
    }

    void reset() {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        llama_sampler_reset(sampler.get());
    }

    int32_t predict(int32_t token, int32_t position, bool decode) {
        llama_batch_ext_clear(batch.get());
        const auto entry = llama_batch_ext_add_token(batch.get(), 0, token);
        require(entry == 0, "Unable to add input token");
        require(llama_batch_ext_set_pos(batch.get(), entry, &position), "Unable to set the position");
        require(llama_batch_ext_set_output_logits(batch.get(), entry, true), "Unable to request logits");
        if (provider) {
            projections = 0;
            provider->begin_step(decode);
        }

        const int status = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        restore();
        if (callback_failure) {
            std::rethrow_exception(callback_failure);
        }
        require(status == 0, "llama.cpp decode failed");
        if (provider) {
            require(projections == qwen4_layer_count * qwen4_projections, "Incomplete routed Qwen4 graph");
            provider->finish_step();
        }
        return llama_sampler_sample(sampler.get(), ctx.get(), -1);
    }

  private:
    static bool observe(ggml_tensor * node, bool ask, void * data) noexcept {
        auto & self = *static_cast<inference_session *>(data);
        // Synchronize every graph node so routing IDs are ready when the routed operation is prepared.
        if (node->op != GGML_OP_MUL_MAT_ID) {
            return ask || !self.callback_failure;
        }
        if (!ask) {
            self.restore();
            ++self.projections;
            return !self.callback_failure;
        }

        try {
            self.prepare(node);
        } catch (...) {
            self.callback_failure = std::current_exception();
        }
        return true;
    }

    void prepare(ggml_tensor * node) {
        require(active == nullptr, "Previous routed operation has not completed");
        auto * weight  = node->src[0];
        auto * indices = node->src[2];
        require(weight && indices && indices->data && indices->type == GGML_TYPE_I32 &&
                    indices->ne[0] == routes.size() && indices->ne[1] == 1 && indices->ne[2] == 1 && indices->ne[3] == 1 &&
                    weight->ne[2] == qwen4_expert_count && weight->ne[3] == 1,
                "Unexpected Qwen4 routed projection shape");
        const auto * ids = static_cast<const unsigned char *>(indices->data);
        for (size_t i = 0; i < routes.size(); ++i) {
            std::memcpy(&routes[i], ids + i * indices->nb[0], sizeof(routes[i]));
        }

        auto * memory = provider->supply(ggml_get_name(weight), routes.data(), routes.size(), weight->nb[2], nullptr, nullptr);
        require(memory != nullptr, "Missing streamed expert weights");
        auto & buffer = buffers[memory];
        if (!buffer) {
            buffer.reset(ggml_backend_cpu_buffer_from_ptr(memory, ggml_nbytes(weight)));
            require(buffer != nullptr, "Unable to register resident expert weights");
        }

        resident_weight           = *weight;
        resident_weight.view_src  = nullptr;
        resident_weight.view_offs = 0;
        resident_weight.buffer    = buffer.get();
        resident_weight.extra     = nullptr;
        resident_weight.data      = memory;
        active                    = node;
        saved_weight              = weight;
        node->src[0]              = &resident_weight;
    }

    void restore() noexcept {
        if (active) {
            active->src[0] = saved_weight;
            active         = nullptr;
        }
    }

    struct free_buffer {
        void operator()(ggml_backend_buffer_t buffer) const {
            ggml_backend_buffer_free(buffer);
        }
    };

    std::unique_ptr<NativeExpertStream>                                           provider;
    std::unordered_map<void *, std::unique_ptr<ggml_backend_buffer, free_buffer>> buffers;
    std::unique_ptr<llama_model, decltype(&llama_model_free)>                     model;
    std::unique_ptr<llama_context, decltype(&llama_free)>                         ctx;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>             batch;
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>                 sampler;
    const llama_vocab *                                                           vocab = nullptr;
    std::exception_ptr                                                            callback_failure;
    std::array<int32_t, qwen4_route_count>                                        routes{};
    size_t                                                                        projections  = 0;
    ggml_tensor *                                                                 active       = nullptr;
    ggml_tensor *                                                                 saved_weight = nullptr;
    ggml_tensor                                                                   resident_weight{};
};

}  // namespace qwen_chat
