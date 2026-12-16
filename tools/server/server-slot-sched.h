#pragma once

#include "server-common.h"
#include "server-task.h"

#include <filesystem>
#include <list>
#include <memory>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// Optional backing for the embedded API's checkpoint storage policy.
// Live decoding and speculative rollback continue to use the server scheduler.
struct server_checkpoint_directory {
    std::filesystem::path path;
    explicit server_checkpoint_directory(const std::string & base);
    ~server_checkpoint_directory();
};

struct server_checkpoint_file {
    std::shared_ptr<server_checkpoint_directory> directory;
    std::filesystem::path                        path;
    size_t                                       target_size = 0, draft_size = 0;
    ~server_checkpoint_file();
};

struct server_prompt_checkpoint : common_prompt_checkpoint {
    bool                                    qvac_user_turn = false;
    std::shared_ptr<server_checkpoint_file> backing;
    void                                    clear();
    void                                    clear_dft();
    size_t                                  size() const;
    void                                    spill(const std::shared_ptr<server_checkpoint_directory> & directory);
    common_state_data                       target_data() const;
    common_state_data                       draft_data() const;
    bool load_tgt(llama_context * ctx, llama_seq_id seq, llama_state_seq_flags flags) const;
    bool load_dft(llama_context * ctx, llama_seq_id seq, llama_state_seq_flags flags) const;
};

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const server_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const server_prompt_checkpoint>> checkpoints;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

// discarded context checkpoints, kept so that new checkpoints reuse their memory instead of page-faulting fresh allocations
// only a checkpoint that nothing else references is kept, one shared with the prompt cache is released
struct server_checkpoint_pool {
    using checkpoint_list = decltype(server_prompt::checkpoints);

    std::list<std::shared_ptr<server_prompt_checkpoint>> spare;

    // remove the checkpoint at `it` from `checkpoints` (into the pool if unshared), returns the iterator that follows it
    checkpoint_list::iterator discard(checkpoint_list & checkpoints, checkpoint_list::iterator it);

    // append an empty checkpoint to `checkpoints`; a reused one keeps the capacity of its buffers for update_tgt() and update_dft()
    server_prompt_checkpoint & add(checkpoint_list & checkpoints);

    void clear();
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_state_files {
    std::shared_ptr<server_checkpoint_directory> directory;
    std::filesystem::path                        target, draft;
    size_t                                       target_bytes = 0, draft_bytes = 0;
    explicit server_state_files(std::shared_ptr<server_checkpoint_directory> directory);
    ~server_state_files();
    bool save(llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq);
    bool load(llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq) const;
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;
    std::vector<uint8_t> qvac_spec;
    std::shared_ptr<server_state_files> qvac_files;
    bool qvac_trim_only = false;

    size_t size() const {
        size_t res =
            data.size() + qvac_spec.size() + (qvac_files ? qvac_files->target_bytes + qvac_files->draft_bytes : 0);

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    bool load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task) const;
};
