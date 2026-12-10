#pragma once

#include "common.h"
#include "llama-ext.h"

#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>

namespace qwen_chat {

inline void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

class inference_session {
  public:
    static constexpr int batch_size = 8;

    inference_session(const std::filesystem::path & path, uint32_t context_size, int threads, int gpu_layers,
                      size_t cache_bytes, ggml_backend_dev_t device)
        : model(nullptr, llama_model_free), ctx(nullptr, llama_free),
          batch(nullptr, llama_batch_ext_free), sampler(nullptr, llama_sampler_free) {
        auto model_params = llama_model_default_params();
        ggml_backend_dev_t devices[] = { device, nullptr };
        const llama_model_tensor_buft_override overrides[] = { llm_ffn_exps_cpu_override(), {} };
        model_params.devices = device ? devices : nullptr;
        model_params.n_gpu_layers = gpu_layers;
        model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
        model_params.lazy_mode = LLAMA_LAZY_MODE_ON;
        model_params.use_extra_bufts = false;
        if (cache_bytes) {
            model_params.tensor_buft_overrides = overrides;
        }

        model.reset(llama_model_load_from_file(path.string().c_str(), model_params));
        require(model != nullptr, "Unable to open GGUF in Fabric");
        require(context_limit() > 0 && context_size <= static_cast<uint32_t>(context_limit()),
                "The initial context exceeds the model's context limit");
        vocab = llama_model_get_vocab(model.get());

        params = llama_context_default_params();
        params.n_ctx = context_size;
        params.n_batch = batch_size;
        params.n_ubatch = batch_size;
        params.n_threads = threads;
        params.n_threads_batch = threads;
        params.offload_kqv = gpu_layers != 0;
        params.op_offload = gpu_layers != 0;
        params.moe_cache_size = cache_bytes;
        ctx.reset(llama_init_from_model(model.get(), params));
        require(ctx != nullptr, "Unable to initialize Fabric context");
        require(!cache_bytes || stats().cache_bytes > 0, "Fabric could not allocate an expert cache for this model and device");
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

    llama_moe_cache_stats stats() const {
        auto result = llama_get_moe_cache_stats(ctx.get());
        accumulate_io(result, retired);
        return result;
    }

    int context_limit() const {
        return llama_model_n_ctx_train(model.get());
    }

    bool grow_context(uint32_t capacity, bool has_tokens) {
        if (capacity <= llama_n_ctx_seq(ctx.get())) {
            return true;
        }
        std::vector<uint8_t> state;
        if (has_tokens) {
            const auto size = llama_state_seq_get_size(ctx.get(), 0);
            if (size == 0) {
                return false;
            }
            state.resize(size);
            if (llama_state_seq_get_data(ctx.get(), state.data(), size, 0) != size) {
                return false;
            }
        }

        auto new_params = params;
        new_params.n_ctx = capacity;
        context_ptr expanded(llama_init_from_model(model.get(), new_params), llama_free);
        if (!expanded || llama_n_ctx_seq(expanded.get()) < capacity ||
            (params.moe_cache_size && llama_get_moe_cache_stats(expanded.get()).cache_bytes == 0)) {
            return false;
        }
        if (has_tokens && llama_state_seq_set_data(expanded.get(), state.data(), state.size(), 0) != state.size()) {
            return false;
        }
        batch_ptr new_batch(llama_batch_ext_init(expanded.get()), llama_batch_ext_free);
        if (!new_batch) {
            return false;
        }

        accumulate_io(retired, llama_get_moe_cache_stats(ctx.get()));
        batch = std::move(new_batch);
        ctx = std::move(expanded);
        params = new_params;
        return true;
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

    int32_t predict(std::span<const int32_t> tokens, int32_t position) {
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < tokens.size(); ++i, ++position) {
            const auto entry = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            require(entry >= 0, "Unable to add input token");
            require(llama_batch_ext_set_pos(batch.get(), entry, &position), "Unable to set the position");
            require(llama_batch_ext_set_output_logits(batch.get(), entry, i + 1 == tokens.size()), "Unable to set logits request");
        }
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "Fabric decode failed");
        return llama_sampler_sample(sampler.get(), ctx.get(), -1);
    }

  private:
    static void accumulate_io(llama_moe_cache_stats & total, const llama_moe_cache_stats & previous) {
        total.hits += previous.hits;
        total.misses += previous.misses;
        total.cache_fill_bytes += previous.cache_fill_bytes;
        total.direct_read_bytes += previous.direct_read_bytes;
    }

    using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;
    using batch_ptr = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model;
    context_ptr ctx;
    batch_ptr batch;
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler;
    const llama_vocab * vocab = nullptr;
    llama_context_params params{};
    llama_moe_cache_stats retired{};
};

}  // namespace qwen_chat
