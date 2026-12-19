#include "arg.h"
#include "common.h"
#include "download.h"
#include "llama.h"
#include "preset.h"
#include "speculative.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <limits>
#include <string>
#include <vector>
#include <sstream>
#include <unordered_set>

#undef NDEBUG
#include <cassert>

static void test(void) {
    common_params params;

    auto assert_output_limits = [](int32_t n_batch, int32_t n_parallel, int32_t n_draft,
                                   int32_t total, int32_t per_seq) {
        const auto limits = common_speculative_get_output_limits(n_batch, n_parallel, n_draft);
        assert(limits.total == total);
        assert(limits.per_seq == per_seq);
    };

    assert_output_limits(16, 2,  3, 8, 4);
    assert_output_limits(16, 2, -1, 2, 1);
    assert_output_limits( 6, 2,  3, 6, 4);
    assert_output_limits( 2, 1,  3, 2, 2);
    assert_output_limits(
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max());

    {
        common_params_speculative spec;
        spec.synth_len = 3.4;

        auto assert_invalid = [](const common_params_speculative & value, int32_t n_max) {
            try {
                common_speculative_synth_rates_resolve(&value, n_max);
                assert(false);
            } catch (const std::invalid_argument &) {
            }
        };

        const auto rates = common_speculative_synth_rates_resolve(&spec, 4);
        assert(rates.size() == 4);
        assert(std::abs(rates[0] - 0.80581) < 1e-5);
        assert(std::abs(rates[1] - 0.64933) < 1e-5);
        assert(std::abs(rates[2] - 0.52323) < 1e-5);
        assert(std::abs(rates[3] - 0.42163) < 1e-5);
        assert(std::abs(1.0 + rates[0] + rates[1] + rates[2] + rates[3] - 3.4) < 1e-8);

        spec.synth_len = 1.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({0.0, 0.0, 0.0, 0.0}));

        spec.synth_len = 5.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({1.0, 1.0, 1.0, 1.0}));

        spec.synth_len = 5.1;
        assert_invalid(spec, 4);

        spec.synth_len = std::numeric_limits<double>::quiet_NaN();
        assert_invalid(spec, 4);

        spec.synth_len = 0.0;
        assert_invalid(spec, 4);

        spec.synth_len = -1.0;
        spec.synth_rates = {0.8, 0.6, 0.4};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        assert(common_speculative_synth_rates_resolve(&spec, 4) == spec.synth_rates);

        spec.synth_rates = {0.8, 0.9, 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, std::numeric_limits<double>::quiet_NaN(), 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, -0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        spec.synth_len = 3.0;
        assert_invalid(spec, 4);
    }

    {
        common_params base;
        base.n_parallel = 4;
        base.n_outputs_max_per_seq = 8;
        base.n_ubatch = 512;

        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_outputs_max == 4);
            assert(draft.n_outputs_max_per_seq == 1);
            assert(draft.n_ubatch == 512); // inherits the target by default
        }

        base.speculative.draft.n_ubatch = 8;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_ubatch == 8);
        }
    }

    printf("test-arg-parser: make sure there is no duplicated arguments in any examples\n\n");
    for (int ex = 0; ex < LLAMA_EXAMPLE_COUNT; ex++) {
        try {
            auto ctx_arg = common_params_parser_init(params, (enum llama_example)ex);
            common_params_add_preset_options(ctx_arg.options);
            std::unordered_set<std::string> seen_args;
            std::unordered_set<std::string> seen_env_vars;
            for (const auto & opt : ctx_arg.options) {
                // check for args duplications
                for (const auto & arg : opt.get_args()) {
                    if (seen_args.find(arg) == seen_args.end()) {
                        seen_args.insert(arg);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same argument: %s", arg.c_str());
                        exit(1);
                    }
                }
                // check for env var duplications
                for (const auto & env : opt.get_env()) {
                    if (seen_env_vars.find(env) == seen_env_vars.end()) {
                        seen_env_vars.insert(env);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same env var: %s", env.c_str());
                        exit(1);
                    }
                }

                // exclude spec args from this check
                // ref: https://github.com/ggml-org/llama.cpp/pull/22397
                const bool skip = opt.is_spec;

                // ensure shorter argument precedes longer argument
                if (!skip && opt.args.size() > 1) {
                    const std::string first(opt.args.front());
                    const std::string last(opt.args.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }

                // same check for negated arguments
                if (opt.args_neg.size() > 1) {
                    const std::string first(opt.args_neg.front());
                    const std::string last(opt.args_neg.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter negated argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }
            }
        } catch (std::exception & e) {
            printf("%s\n", e.what());
            assert(false);
        }
    }

    auto list_str_to_char = [](std::vector<std::string> & argv) -> std::vector<char *> {
        std::vector<char *> res;
        for (auto & arg : argv) {
            res.push_back(const_cast<char *>(arg.data()));
        }
        return res;
    };

    std::vector<std::string> argv;

    printf("test-arg-parser: test invalid usage\n\n");

    // missing value
    argv = {"binary_name", "-m"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (int)
    argv = {"binary_name", "-ngl", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (enum)
    argv = {"binary_name", "-sm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    {
        common_params penalty_params;
        assert(penalty_params.sampling.penalty_last_n == 64);
        assert(penalty_params.sampling.dry_penalty_last_n == 64);

        argv = {"binary_name", "--repeat-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--dry-penalty-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "0"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "nan"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        const char * penalty_options[] = {"--frequency-penalty", "--presence-penalty"};
        const char * nonfinite_values[] = {"nan", "inf", "-inf"};
        for (const char * option : penalty_options) {
            for (const char * value : nonfinite_values) {
                argv = {"binary_name", option, value};
                assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));
            }
        }
    }

    // non-existence arg in specific example (--draft cannot be used outside llama-speculative)
    argv = {"binary_name", "--draft", "123"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_EMBEDDING));

    argv = {"binary_name", "-lm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // draft vocabulary ranges are B:E pairs of integers (llama_set_draft_vocab checks their order and bounds)
    for (const char * ranges : {"0:10:20", "7", "a:5", "5:9x", "0:10,", "auto:0", "auto:-1", "auto:", "auto:5,8:11"}) {
        argv = {"binary_name", "--spec-draft-vocab", ranges};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SERVER));
    }

    printf("test-arg-parser: test valid usage\n\n");

    argv = {"binary_name", "-m", "model_file.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "model_file.gguf");

    {
        auto parse_shards = [&list_str_to_char](std::vector<std::string> args) {
            common_params shard_params;
            args.insert(args.begin(), {"binary_name", "-m", "model_file.gguf"});
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), shard_params, LLAMA_EXAMPLE_COMMON));
            auto paths = shard_params.model.get_paths();
            assert(paths.front() == "model_file.gguf");
            return std::vector<std::string>(paths.begin() + 1, paths.end());
        };
        assert(parse_shards({"--shard", "a.gguf"}) == std::vector<std::string>({"a.gguf"}));
        const std::vector<std::string> two = {"a.gguf", "b.gguf"};
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf"}) == two);
        assert(parse_shards({"--shard", "a.gguf,b.gguf"}) == two);
        const std::vector<std::string> three = {"a.gguf", "b.gguf", "c.gguf"};
        assert(parse_shards({"--shard", "a.gguf,b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--ple", "p.gguf"}) == parse_shards({"--shard", "p.gguf"}));
        assert(parse_shards({"--shard", "model_file.gguf,a.gguf,b.gguf,a.gguf"}) == two);
    }

    argv = {"binary_name", "-t", "1234"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.cpuparams.n_threads == 1234);

    argv = {"binary_name", "--verbose"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.verbosity > 1);

    argv = {"binary_name", "-m", "abc.gguf", "--predict", "6789", "--batch-size", "9090"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "abc.gguf");
    assert(params.n_predict == 6789);
    assert(params.n_batch == 9090);

    // --draft cannot be used outside llama-speculative
    argv = {"binary_name", "--spec-draft-n-max", "123"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(params.speculative.draft.n_max == 123);

    for (auto example : { LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SPECULATIVE }) {
        common_params series_params;
        assert(!series_params.speculative.ngram_simple_series);
        argv = {"binary_name", "-m", "abc.gguf", "--spec-type", "ngram-simple", "--spec-ngram-simple-series"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), series_params, example));
        assert(series_params.speculative.ngram_simple_series);
    }

    {
        common_params dflash_params;
        argv = {"binary_name", "-m", "abc.gguf", "--spec-type", "draft-dflash"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dflash_params, LLAMA_EXAMPLE_SPECULATIVE));
        assert(dflash_params.speculative.draft.n_max == common_params_speculative_draft::n_max_dflash);
    }

    {
        common_params dflash_params;
        argv = {"binary_name", "-m", "abc.gguf", "--spec-type", "draft-dflash", "--spec-draft-n-max", "3"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dflash_params, LLAMA_EXAMPLE_SPECULATIVE));
        assert(dflash_params.speculative.draft.n_max == 3);
    }

    {
        common_params dflash_params;
        argv = {"binary_name", "-m", "abc.gguf", "--spec-draft-n-max", "3", "--spec-type", "draft-dflash"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dflash_params, LLAMA_EXAMPLE_SPECULATIVE));
        assert(dflash_params.speculative.draft.n_max == 3);
    }

    {
        common_params mtp_params;
        argv = {"binary_name", "-m", "abc.gguf", "--spec-type", "draft-mtp"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mtp_params, LLAMA_EXAMPLE_SPECULATIVE));
        assert(mtp_params.speculative.draft.n_max == common_params_speculative_draft{}.n_max);
    }

    {
        common_params dspark_params;
        argv = {"binary_name", "-m", "abc.gguf", "--spec-type", "draft-dspark"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dspark_params, LLAMA_EXAMPLE_SPECULATIVE));
        assert(dspark_params.speculative.draft.n_max == common_params_speculative_draft{}.n_max);
    }

    // DFlash2 and LiliCorr drafts ran as draft-dflash before they had their own types
    for (const char * type : {"draft-dflash2", "draft-lilicorr"}) {
        common_params lattice_params;
        argv = {"binary_name", "-m", "abc.gguf", "--spec-type", type};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), lattice_params, LLAMA_EXAMPLE_SPECULATIVE));
        assert(lattice_params.speculative.draft.n_max == common_params_speculative_draft::n_max_dflash);
    }

    {
        // the server resolves the default after parsing, once it has resolved the models
        common_params server_params;
        argv = {"binary_name", "--spec-type", "draft-dflash"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), server_params, LLAMA_EXAMPLE_SERVER));
        assert(server_params.speculative.draft.n_max == common_params_speculative_draft{}.n_max);

        common_models_handler handler = common_models_handler_init(server_params, LLAMA_EXAMPLE_SERVER);
        common_models_handler_apply(handler, server_params);
        assert(server_params.speculative.draft.n_max == common_params_speculative_draft::n_max_dflash);
    }

    {
        // an explicit n_max is kept
        common_params_speculative spec;
        spec.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
        common_speculative_set_default_n_max(spec);
        assert(spec.draft.n_max == common_params_speculative_draft::n_max_dflash);

        spec.draft.n_max          = 7;
        spec.draft.n_max_explicit = true;
        common_speculative_set_default_n_max(spec);
        assert(spec.draft.n_max == 7);

        for (auto type : { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR }) {
            common_params_speculative spec_type;
            spec_type.types = { type };
            common_speculative_set_default_n_max(spec_type);
            assert(spec_type.draft.n_max == common_params_speculative_draft::n_max_dflash);
        }

        common_params_speculative spec_dspark;
        spec_dspark.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        common_speculative_set_default_n_max(spec_dspark);
        assert(spec_dspark.draft.n_max == common_params_speculative_draft{}.n_max);
    }

    argv = {"binary_name", "--spec-draft-n-short", "7", "--spec-draft-long-cost", "1.4"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SERVER));
    assert(params.speculative.draft.n_short == 7);
    assert(params.speculative.draft.long_cost == 1.4f);

    argv = {"binary_name", "--spec-draft-long-cost", "0"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SERVER));

    {
        common_params short_params;
        argv = {"binary_name", "--spec-draft-n-min", "8", "--spec-draft-n-short", "7"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), short_params, LLAMA_EXAMPLE_SERVER));
    }

    {
        common_params short_params;
        argv = {"binary_name", "--spec-draft-n-min", "7", "--spec-draft-n-short", "7"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), short_params, LLAMA_EXAMPLE_SERVER));
        assert(short_params.speculative.draft.n_short == 7);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_len == 3.4);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-rates", "0.8,0.6,0.2"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_rates == std::vector<double>({0.8, 0.6, 0.2}));
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4x"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
    }

    {
        common_params coreml_params;
        coreml_params.model.path = "model_file.gguf"; // LLAMA_EXAMPLE_COMMON requires a model
        argv = {"binary_name", "--coreml-ffn"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_COMMON));
        assert(coreml_params.coreml_ffn == true);

        argv = {"binary_name", "--no-coreml-ffn"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_COMMON));
        assert(coreml_params.coreml_ffn == false);

        argv = {"binary_name", "--coreml-ffn-vision"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_SERVER));
        assert(coreml_params.coreml_ffn_vision == true);

        argv = {"binary_name", "--no-coreml-ffn-vision"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_SERVER));
        assert(coreml_params.coreml_ffn_vision == false);

        // only tools that load a multimodal projector take the vision option
        argv = {"binary_name", "--coreml-ffn-vision"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_COMMON));

        // the batch threshold takes 2 to 512 tokens
        for (const char * accepted : {"2", "512"}) {
            argv = {"binary_name", "--coreml-ffn-min-tokens", accepted};
            assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_COMMON));
            assert(coreml_params.coreml_ffn_min_tokens == std::stoi(accepted));
        }
        for (const char * rejected : {"1", "513"}) {
            argv = {"binary_name", "--coreml-ffn-min-tokens", rejected};
            assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_COMMON));
        }
    }

    {
        // presets read the deprecated LLAMA_COREML key with the variable's rule
        const auto path = std::filesystem::temp_directory_path() /
                          ("test-arg-parser-coreml-" + std::to_string(std::random_device{}()) + ".ini");
        struct remove_on_exit {
            std::filesystem::path file;
            ~remove_on_exit() { std::error_code ec; std::filesystem::remove(file, ec); }
        } cleanup{path};
        {
            std::ofstream ini(path);
            ini << "[legacy]\nLLAMA_COREML = 1\n"
                   "[legacy-off]\nLLAMA_COREML = 0\n"
                   "[legacy-caps]\nLLAMA_COREML = ON\n"
                   "[new-env]\nLLAMA_ARG_COREML_FFN = false\nLLAMA_COREML = 1\n"
                   "[new-arg]\nno-coreml-ffn = true\nLLAMA_COREML = 1\n";
        }
        common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
        common_preset global;
        const common_presets presets = ctx.load_from_ini(path, global);

        auto coreml_ffn = [&](const char * name) {
            common_params preset_params;
            presets.at(name).apply_to_params(preset_params);
            return preset_params.coreml_ffn;
        };
        const std::vector<std::string> none;
        assert(coreml_ffn("legacy") == true);
        assert(presets.at("legacy").to_args("") == std::vector<std::string>{"--coreml-ffn"});
        assert(coreml_ffn("legacy-off") == false && presets.at("legacy-off").to_args("") == none);
        assert(coreml_ffn("legacy-caps") == false && presets.at("legacy-caps").to_args("") == none);
        // any other key for --coreml-ffn in the section wins, whatever the key order
        assert(presets.at("new-env").to_args("") == std::vector<std::string>{"--no-coreml-ffn"});
        assert(presets.at("new-arg").to_args("") == std::vector<std::string>{"--no-coreml-ffn"});
    }

    argv = {"binary_name", "--spec-draft-vocab", "auto:98304"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SERVER));
    assert(params.speculative.draft.vocab_auto);
    assert((params.speculative.draft.vocab_ranges == std::vector<int32_t>{0, 98304}));

    argv = {"binary_name", "--spec-draft-vocab", "0:98304,248032:248320"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SERVER));
    assert(!params.speculative.draft.vocab_auto);
    assert((params.speculative.draft.vocab_ranges == std::vector<int32_t>{0, 98304, 248032, 248320}));

    argv = {"binary_name", "-lm", "none"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);

    argv = {"binary_name", "-lm", "mmap"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    argv = {"binary_name", "-lm", "mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    argv = {"binary_name", "-lm", "mmap+mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    argv = {"binary_name", "-lm", "dio"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    {
        common_params cache_params;
        cache_params.model.path = "model_file.gguf";
        assert(cache_params.moe_cache_auto && !cache_params.moe_cache_auto_explicit);
        for (const char * value : {"auto", "0", "128", "auto"}) {
            argv = {"binary_name", "--moe-cache-mib", value};
            assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), cache_params, LLAMA_EXAMPLE_COMMON));
            const bool automatic = std::string(value) == "auto";
            assert(cache_params.moe_cache_auto == automatic);
            assert(cache_params.moe_cache_auto_explicit == automatic);
            assert(cache_params.moe_cache_size == (std::string(value) == "128" ? 128 * 1024 * 1024 : 0));
        }
    }

    {
        printf("test-arg-parser: test negated keys in presets\n\n");
        // a unique name, so concurrent runs on one host do not share the file
        const auto path = std::filesystem::temp_directory_path() /
                          ("test-arg-parser-preset-" + std::to_string(std::random_device{}()) + ".ini");
        // removes the file on every exit, including an exception that main() catches
        struct remove_on_exit {
            std::filesystem::path file;
            ~remove_on_exit() { std::error_code ec; std::filesystem::remove(file, ec); }
        } cleanup{path};
        auto write_ini = [&](const std::string & contents) {
            std::ofstream ini(path);
            ini << contents;
        };
        write_ini("[neg-arg]\nno-kv-offload = true\n"
                  "[neg-arg-false]\nno-kv-offload = false\n"
                  "[neg-env]\nLLAMA_ARG_NO_KV_OFFLOAD = true\n"
                  "[neg-env-false]\nLLAMA_ARG_NO_KV_OFFLOAD = false\n"
                  "[pos-env]\nLLAMA_ARG_KV_OFFLOAD = false\n");
        common_preset_context ctx(LLAMA_EXAMPLE_COMMON);
        common_preset global;
        const common_presets presets = ctx.load_from_ini(path, global);

        auto kv_offload = [&](const char * name) {
            common_params preset_params;
            presets.at(name).apply_to_params(preset_params);
            return !preset_params.no_kv_offload;
        };
        assert(kv_offload("neg-arg")       == false);
        assert(kv_offload("neg-arg-false") == true);
        assert(kv_offload("neg-env")       == false);
        assert(kv_offload("neg-env-false") == true);
        assert(kv_offload("pos-env")       == false);
        // router mode starts child servers from to_args(); it also shows the *-false keys are applied,
        // since KV offload is on by default
        assert(presets.at("neg-env").to_args("")       == std::vector<std::string>{"--no-kv-offload"});
        assert(presets.at("neg-arg-false").to_args("") == std::vector<std::string>{"--kv-offload"});
        assert(presets.at("neg-env-false").to_args("") == std::vector<std::string>{"--kv-offload"});

        // a negated key with a value that is neither true nor false is rejected
        for (const char * line : {"no-kv-offload = yes", "no-kv-offload = False", "LLAMA_ARG_NO_KV_OFFLOAD = no"}) {
            write_ini(std::string("[bad]\n") + line + "\n");
            bool rejected = false;
            try {
                common_preset bad_global;
                ctx.load_from_ini(path, bad_global);
            } catch (const std::runtime_error & e) {
                const std::string msg = e.what();
                rejected = msg.find("invalid boolean value") != std::string::npos &&
                           msg.find("in preset 'bad'") != std::string::npos;
            }
            assert(rejected);
        }
    }

    // multi-value args (CSV)
    argv = {"binary_name", "--lora", "file1.gguf,\"file2,2.gguf\",\"file3\"\"3\"\".gguf\",file4\".gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.lora_adapters.size() == 4);
    assert(params.lora_adapters[0].path == "file1.gguf");
    assert(params.lora_adapters[1].path == "file2,2.gguf");
    assert(params.lora_adapters[2].path == "file3\"3\".gguf");
    assert(params.lora_adapters[3].path == "file4\".gguf");

// skip this part on windows, because setenv is not supported
#ifdef _WIN32
    printf("test-arg-parser: skip on windows build\n");
#else
    printf("test-arg-parser: test environment variables (valid + invalid usages)\n\n");

    {
        common_params cache_params;
        cache_params.model.path = "model_file.gguf";
        setenv("LLAMA_ARG_MOE_CACHE_MIB", "auto", true);
        argv = {"binary_name"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), cache_params, LLAMA_EXAMPLE_COMMON));
        assert(cache_params.moe_cache_auto && cache_params.moe_cache_auto_explicit);
        argv = {"binary_name", "--moe-cache-mib", "0"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), cache_params, LLAMA_EXAMPLE_COMMON));
        assert(!cache_params.moe_cache_auto && !cache_params.moe_cache_auto_explicit);
        assert(cache_params.moe_cache_size == 0);
        unsetenv("LLAMA_ARG_MOE_CACHE_MIB");
    }

    {
        common_params dflash_params;
        dflash_params.model.path = "model_file.gguf";
        setenv("LLAMA_ARG_SPEC_DRAFT_N_MAX", "7", true);
        argv = {"binary_name", "--spec-type", "draft-dflash"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), dflash_params, LLAMA_EXAMPLE_SPECULATIVE));
        assert(dflash_params.speculative.draft.n_max == 7);
        unsetenv("LLAMA_ARG_SPEC_DRAFT_N_MAX");
    }

    {
        common_params coreml_params;
        argv = {"binary_name"};
        setenv("LLAMA_ARG_COREML_FFN", "1", true);
        setenv("LLAMA_ARG_COREML_FFN_VISION", "true", true);
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_SERVER));
        assert(coreml_params.coreml_ffn == true);
        assert(coreml_params.coreml_ffn_vision == true);

        setenv("LLAMA_ARG_COREML_FFN", "false", true);
        setenv("LLAMA_ARG_NO_COREML_FFN_VISION", "1", true);
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_SERVER));
        assert(coreml_params.coreml_ffn == false);
        assert(coreml_params.coreml_ffn_vision == false);

        // the LLAMA_ARG_NO_ variable wins over the positive one, and the command line wins over both
        setenv("LLAMA_ARG_COREML_FFN", "1", true);
        setenv("LLAMA_ARG_NO_COREML_FFN", "1", true);
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_SERVER));
        assert(coreml_params.coreml_ffn == false);

        argv = {"binary_name", "--coreml-ffn"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_SERVER));
        assert(coreml_params.coreml_ffn == true);

        setenv("LLAMA_ARG_COREML_FFN_MIN_TOKENS", "64", true);
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_SERVER));
        assert(coreml_params.coreml_ffn_min_tokens == 64);
        setenv("LLAMA_ARG_COREML_FFN_MIN_TOKENS", "513", true);
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), coreml_params, LLAMA_EXAMPLE_SERVER));
        unsetenv("LLAMA_ARG_COREML_FFN_MIN_TOKENS");

        unsetenv("LLAMA_ARG_COREML_FFN");
        unsetenv("LLAMA_ARG_NO_COREML_FFN");
        unsetenv("LLAMA_ARG_COREML_FFN_VISION");
        unsetenv("LLAMA_ARG_NO_COREML_FFN_VISION");
    }

    {
        // the deprecated LLAMA_COREML: only a true value enables, the new variables and the command line override it
        argv = {"binary_name"};
        auto legacy_coreml_ffn = [&](const char * value) {
            common_params legacy_params;
            setenv("LLAMA_COREML", value, true);
            assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), legacy_params, LLAMA_EXAMPLE_SERVER));
            return legacy_params.coreml_ffn;
        };
        assert(legacy_coreml_ffn("1")   == true);
        assert(legacy_coreml_ffn("0")   == false);
        assert(legacy_coreml_ffn("yes") == false);

        setenv("LLAMA_ARG_COREML_FFN", "0", true);
        assert(legacy_coreml_ffn("1") == false);
        unsetenv("LLAMA_ARG_COREML_FFN");

        setenv("LLAMA_ARG_NO_COREML_FFN", "1", true);
        assert(legacy_coreml_ffn("1") == false);
        unsetenv("LLAMA_ARG_NO_COREML_FFN");

        argv = {"binary_name", "--no-coreml-ffn"};
        assert(legacy_coreml_ffn("1") == false);

        unsetenv("LLAMA_COREML");
    }

    setenv("LLAMA_ARG_THREADS", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "blah.gguf");
    assert(params.cpuparams.n_threads == 1010);

    setenv("LLAMA_ARG_LOAD_MODE", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_LOAD_MODE", "mmap", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    setenv("LLAMA_ARG_LOAD_MODE", "mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "mmap+mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "dio", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    printf("test-arg-parser: test negated environment variables\n\n");

    setenv("LLAMA_ARG_LOAD_MODE", "none", true);
    setenv("LLAMA_ARG_NO_PERF", "1", true); // legacy format
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);
    assert(params.no_perf == true);

    printf("test-arg-parser: test environment variables being overwritten\n\n");

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name", "-m", "overwritten.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "overwritten.gguf");
    assert(params.cpuparams.n_threads == 1010);
#endif // _WIN32

    printf("test-arg-parser: test download functions\n\n");
    const char * GOOD_URL = "http://ggml.ai/";
    const char * BAD_URL  = "http://ggml.ai/404";

    {
        printf("test-arg-parser: test good URL\n\n");
        auto res = common_remote_get_content(GOOD_URL, {});
        assert(res.first == 200);
        assert(res.second.size() > 0);
        std::string str(res.second.data(), res.second.size());
        assert(str.find("llama.cpp") != std::string::npos);
    }

    {
        printf("test-arg-parser: test bad URL\n\n");
        auto res = common_remote_get_content(BAD_URL, {});
        assert(res.first == 404);
    }

    {
        printf("test-arg-parser: test max size error\n");
        common_remote_params params;
        params.max_size = 1;
        try {
            common_remote_get_content(GOOD_URL, params);
            assert(false && "it should throw an error");
        } catch (std::exception & e) {
            printf("  expected error: %s\n\n", e.what());
        }
    }

    printf("test-arg-parser: all tests OK\n\n");
}

int main(void) {
    try {
        test();
    } catch (std::exception & e) {
        fprintf(stderr, "test-arg-parser: exception: %s\n", e.what());
        return 1;
    }
    return 0;
}
