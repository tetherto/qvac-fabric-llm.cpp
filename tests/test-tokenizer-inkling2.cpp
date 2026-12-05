// checks that the inkling2 pre-tokenizer emits a word found whole in the vocabulary even when the BPE merges
// cannot build it (ignore_merges, as in the model's tokenizer.json), and that a GPT-4o vocabulary without the
// flag still applies the merges
#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <string>
#include <vector>

static const char * MODEL_PATH = "test-tokenizer-inkling2.gguf";

// byte-level tokens; "\xc4\xa0" is the GPT-2 byte-level space. The only merge builds " f", so " foos" is reachable
// whole only through the vocabulary.
static const std::vector<std::string> TOKENS = {
    "\xc4\xa0", "f", "o", "s", "a", "b", "c", "d", "e", "g", "h",
    "\xc4\xa0" "f", "\xc4\xa0" "foos", "<eos>",
};
static const std::vector<std::string> MERGES = { "\xc4\xa0 f" };
static const int32_t TOKEN_TYPE_NORMAL  = 1;
static const int32_t TOKEN_TYPE_CONTROL = 3;
static const char * TEXT = " foos";

static llama_token id_of(const std::string & text) {
    for (size_t i = 0; i < TOKENS.size(); ++i) {
        if (TOKENS[i] == text) {
            return (llama_token) i;
        }
    }
    return LLAMA_TOKEN_NULL;
}

static std::vector<const char *> c_strings(const std::vector<std::string> & strings) {
    std::vector<const char *> out;
    for (const auto & s : strings) {
        out.push_back(s.c_str());
    }
    return out;
}

static std::vector<int32_t> token_types() {
    std::vector<int32_t> types(TOKENS.size(), TOKEN_TYPE_NORMAL);
    types[id_of("<eos>")] = TOKEN_TYPE_CONTROL;
    return types;
}

static bool write_vocab(const char * pre) {
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "inkling2");
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(gguf, "tokenizer.ggml.pre", pre);
    auto tokens = c_strings(TOKENS);
    auto merges = c_strings(MERGES);
    const auto types  = token_types();
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_str(gguf, "tokenizer.ggml.merges", merges.data(), merges.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", (uint32_t) id_of("<eos>"));
    const bool ok = gguf_write_to_file(gguf, MODEL_PATH, false);
    gguf_free(gguf);
    return ok;
}

static std::vector<llama_token> tokenize_with(const char * pre) {
    std::vector<llama_token> out;
    if (!write_vocab(pre)) {
        return out;
    }
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    llama_model * model = llama_model_load_from_file(MODEL_PATH, params);
    if (!model) {
        return out;
    }
    out.resize(TOKENS.size());
    const int n = llama_tokenize(llama_model_get_vocab(model), TEXT, (int32_t) std::string(TEXT).size(), out.data(),
                                 (int32_t) out.size(), false, false);
    out.resize(n > 0 ? n : 0);
    llama_model_free(model);
    return out;
}

static bool check(const char * name, const std::vector<llama_token> & got, const std::vector<llama_token> & want) {
    const bool ok = got == want;
    printf("%s: %s (%zu tokens, want %zu)\n", name, ok ? "OK" : "FAIL", got.size(), want.size());
    return ok;
}

int main() {
    llama_backend_init();
    bool ok = check("inkling2 takes the whole word", tokenize_with("inkling2"), { id_of("\xc4\xa0" "foos") });
    ok &= check("gpt-4o applies the merges", tokenize_with("gpt-4o"),
                { id_of("\xc4\xa0" "f"), id_of("o"), id_of("o"), id_of("s") });
    std::remove(MODEL_PATH);
    llama_backend_free();
    return ok ? 0 : 1;
}
