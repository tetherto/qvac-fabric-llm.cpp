#include "bergamot-ggml.h"
#include "ggml-backend.h"
#include "sentencepiece_processor.h"

#include <array>
#include <cstdio>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct test_case {
    std::array<std::string_view, 2> source;
    std::array<std::string_view, 2> expected;
};

constexpr std::array<test_case, 4> cases {{
    {{ "Hello, how are you today?", "" }, { "Ciao, come stai oggi?", "Ciao, come stai oggi?" }},
    {{ "The children are playing in the park.", "" },
     { "I bambini stanno giocando nel parco.", "I bambini stanno giocando nel parco." }},
    {{ "I would like to order a cup of coffee.", "" },
     { "Vorrei ordinare una tazza di caff\xc3\xa8.", "Vorrei ordinare una tazza di caff\xc3\xa8." }},
    {{ "Good morning.", "Can you help me find the train station?" },
     { "Buongiorno. Puoi aiutarmi a trovare la stazione?",
       "- Buongiorno. Buongiorno. Puoi aiutarmi a trovare la stazione dei treni?" }},
}};

bool run(const char * model_path, const char * vocab_path) {
    sentencepiece::SentencePieceProcessor vocabulary;
    const auto status = vocabulary.Load(vocab_path);
    if (!status.ok()) {
        std::fprintf(stderr, "%s\n", status.ToString().c_str());
        return false;
    }

    ggml_backend_load_all();
    fabric::marian::bergamot_model model(model_path, 2);
    fabric::marian::bergamot_decode_options options;
    options.eos = vocabulary.eos_id();
    options.unk = vocabulary.unk_id();
    bool ok = true;

    for (size_t variant = 0; variant < 2; ++variant) {
        options.beam_size = variant == 0 ? 1 : 4;
        for (const auto & example : cases) {
            std::string actual;
            for (const auto segment : example.source) {
                if (segment.empty()) {
                    continue;
                }
                std::vector<int> input;
                if (!vocabulary.Encode(std::string(segment), &input).ok()) {
                    return false;
                }
                input.push_back(options.eos);
                const auto ids = model.translate({ input.begin(), input.end() }, options);
                std::string decoded;
                if (!vocabulary.Decode(std::vector<int>(ids.begin(), ids.end()), &decoded).ok()) {
                    return false;
                }
                if (!actual.empty()) {
                    actual += ' ';
                }
                actual += decoded;
            }
            if (actual != example.expected[variant]) {
                std::fprintf(stderr, "beam %zu, %s\nexpected: %s\nactual:   %s\n",
                        options.beam_size, std::string(example.source[0]).c_str(),
                        std::string(example.expected[variant]).c_str(), actual.c_str());
                ok = false;
            } else {
                std::printf("beam %zu: %s\n", options.beam_size, actual.c_str());
            }
        }
    }
    return ok;
}

}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: test-bergamot-parity MODEL VOCABULARY\n");
        return 2;
    }
    try {
        return run(argv[1], argv[2]) ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
