#pragma once

// Core ML Neural Engine sidecar for the routed experts of a MoE prefill (Inkling 2 Mini).
//
// Each physical layer has a fixed set of experts compiled into Core ML programs that run on the Neural Engine,
// each expert with room for a fixed number of tokens (its capacity). For a batch of enough tokens:
//   plan : a worker reads the routing, gives every (token, expert) pair of a resident expert a capacity slot while
//          one is free, and returns the routing ids with those pairs set to -1, so the GPU expert mat-muls skip them
//   join : the worker gathers the slotted rows, runs the programs (which apply the routing weight), and adds the rows
//          back to their tokens; the GPU adds that to its own expert output
// Pairs past an expert's capacity, and every other expert, stay on the GPU.

#include "ggml.h"

#include <string>
#include <vector>

struct llama_model;
struct llama_coreml_moe;

// directory: config.txt, experts.txt and the compiled programs layer<NN>_<h>.mlmodelc (see export_inkling2_moe.py);
// layer_phys maps a layer slot (graph il) to its physical layer. nullptr and error on failure.
llama_coreml_moe * llama_coreml_moe_load(const char * directory, const llama_model & model,
        const std::vector<int> & layer_phys, int64_t n_ubatch, std::string & error);
void llama_coreml_moe_free(llama_coreml_moe * runtime);

// true if layer slot il of a batch of n_tokens uses the sidecar
bool llama_coreml_moe_active(const llama_coreml_moe * runtime, int il, int64_t n_tokens);
// the fewest tokens of a call
int64_t llama_coreml_moe_min_tokens(const llama_coreml_moe * runtime);

// cur [n_embd, n_tokens] F32, selected [n_expert_used, n_tokens] I32, weights [n_expert_used, n_tokens] F32
// (final routing weights) -> the ids for the GPU expert mat-muls, [n_expert_used, n_tokens] I32.
// row0: the first row of these tokens in the batch; the two halves of a pipelined layer are two calls
ggml_tensor * llama_coreml_moe_plan(llama_coreml_moe * runtime, ggml_context * ctx, ggml_cgraph * graph,
        ggml_tensor * cur, ggml_tensor * selected, ggml_tensor * weights, int il, int64_t row0);

// moe_out [n_embd, n_tokens] F32 of the GPU experts -> moe_out plus the Neural Engine's experts
// joins follow their plans in order
ggml_tensor * llama_coreml_moe_join(llama_coreml_moe * runtime, ggml_context * ctx, ggml_cgraph * graph,
        ggml_tensor * moe_out, int il, int64_t row0);

// after the graph has been computed: false if a prediction failed (the error is logged)
bool llama_coreml_moe_check(llama_coreml_moe * runtime);
