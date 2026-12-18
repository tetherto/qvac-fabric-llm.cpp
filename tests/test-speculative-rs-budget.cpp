#include "arg.h"
#include "speculative.h"

static void check_limits() {
    common_params_speculative spec;
    spec.draft.n_max = 7;
    spec.ngram_simple.size_m = 15;
    GGML_ASSERT(spec.need_n_rs_seq() == 0);
    spec.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    GGML_ASSERT(spec.need_n_rs_seq() == 7);
    spec.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
    GGML_ASSERT(spec.need_n_rs_seq() == 15);
    std::reverse(spec.types.begin(), spec.types.end());
    GGML_ASSERT(spec.need_n_rs_seq() == 15);

    spec.ngram_rs_max = 0;
    GGML_ASSERT(spec.need_n_rs_seq() == 7);
    spec.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
    GGML_ASSERT(spec.need_n_rs_seq() == 0);
    spec.ngram_rs_max = 15;
    GGML_ASSERT(spec.need_n_rs_seq() == 0);
    GGML_ASSERT(common_speculative_n_max(&spec) == 15);
    spec.types = { COMMON_SPECULATIVE_TYPE_NGRAM_CACHE };
    GGML_ASSERT(spec.need_n_rs_seq() == 0);
    spec.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2);
    GGML_ASSERT(spec.need_n_rs_seq() == 8);
    spec.ngram_map_k.size_m = 10;
    spec.ngram_map_k4v.size_m = 12;
    spec.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2, COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K };
    GGML_ASSERT(spec.need_n_rs_seq() == 10);
    spec.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
    GGML_ASSERT(spec.need_n_rs_seq() == 12);
    spec.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
    GGML_ASSERT(spec.need_n_rs_seq() == 15);
    GGML_ASSERT(common_speculative_n_max(&spec) == 64); // storage cap does not truncate proposals
    spec.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
    spec.draft.n_max = 24;
    GGML_ASSERT(spec.need_n_rs_seq() == 24);
    spec.draft.n_max = 0;
    GGML_ASSERT(spec.need_n_rs_seq() == 15);
    spec.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
                   COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
    GGML_ASSERT(spec.need_n_rs_seq() == 0);
    GGML_ASSERT(common_speculative_n_max(&spec) == 64);
}

static void check_cap_option() {
    common_params params;
    char program[] = "test", option[] = "--spec-ngram-rs-max", bad[] = "-1", good[] = "8";
    char * argv[] = { program, option, bad };
    GGML_ASSERT(!common_params_parse(3, argv, params, LLAMA_EXAMPLE_SERVER));
    argv[2] = good;
    GGML_ASSERT(common_params_parse(3, argv, params, LLAMA_EXAMPLE_SERVER));
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
    GGML_ASSERT(params.speculative.need_n_rs_seq() == 0);
    params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
    GGML_ASSERT(params.speculative.need_n_rs_seq() == 8);
}

int main() {
    check_limits();
    check_cap_option();
}
