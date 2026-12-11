#include "mtmd-helper.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
constexpr std::string_view usage =
    "Usage: cohere-cli [--cpu | --coreml-ffn-cache DIR] [--json] DECODER ENCODER TOKENIZER AUDIO LANGUAGE MODE [REFERENCE]\n"
    "  LANGUAGE is a two-letter code or auto. MODE is verbatim or clean.\n"
    "  Supply REFERENCE or --reference-file FILE for forced alignment.\n";

struct cli_options {
    bool gpu = true;
    bool json = false;
    bool help = false;
    const char * cache = nullptr;
    int first = 1;
};

cli_options parse_flags(int argc, char ** argv) {
    cli_options options;
    for (; options.first < argc; ++options.first) {
        const std::string_view flag(argv[options.first]);
        if (flag == "--cpu") {
            options.gpu = false;
        } else if (flag == "--json") {
            options.json = true;
        } else if (flag == "--coreml-ffn-cache") {
            if (options.first + 1 == argc || argv[options.first + 1][0] == '-') {
                throw std::invalid_argument("--coreml-ffn-cache requires a directory");
            }
            options.cache = argv[++options.first];
        } else if (flag == "--help" || flag == "-h") {
            options.help = true;
            break;
        } else {
            break;
        }
    }
    return options;
}

std::string read_reference(const char * path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot open the reference transcript");
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void print_alignment(const nlohmann::json & chunks) {
    for (const auto & chunk : chunks) {
        std::cout << chunk.at("text").get<std::string>() << "\n\n";
        for (const auto & word : chunk.at("words")) {
            std::cout << std::fixed << std::setprecision(2) << std::setw(8) << word.at("start").get<double>()
                      << " - " << std::setw(8) << word.at("end").get<double>() << " s  "
                      << word.at("text").get<std::string>();
            if (!word.at("refined").get<bool>()) {
                std::cout << " (CTC)";
            }
            std::cout << '\n';
        }
        std::cout << '\n';
    }
}

int run_cli(int argc, char ** argv) {
    const auto options = parse_flags(argc, argv);
    const int count = argc - options.first;
    const auto * args = argv + options.first;
    if (options.help) {
        std::cout << usage;
        return 0;
    }
    const bool reference_file = count == 8 && std::string_view(args[6]) == "--reference-file";
    if (count != 6 && count != 7 && !reference_file) {
        std::cerr << usage;
        return 2;
    }
    const std::string_view mode(args[5]);
    if (mode != "verbatim" && mode != "clean") {
        std::cerr << "Expected verbatim or clean.\n";
        return 2;
    }

    const std::string reference = reference_file ? read_reference(args[7]) : count == 7 ? args[6] : "";
    const mtmd_cohere_file_params params{
        args[0], args[1], args[2], args[3], args[4],
        count > 6 ? reference.c_str() : nullptr, mode == "clean", options.gpu,
    };
    ggml_backend_load_all();
    char * raw = nullptr;
    const auto status = mtmd_cohere_run_file_with_coreml(&params, options.cache, &raw);
    const std::unique_ptr<char, decltype(&mtmd_cohere_free_string)> output(raw, mtmd_cohere_free_string);
    if (status != 0) {
        throw std::runtime_error(output ? output.get() : "Cohere inference failed");
    }
    const auto chunks = nlohmann::json::parse(output.get());
    if (options.json) {
        std::cout << chunks.dump(2) << '\n';
    } else {
        print_alignment(chunks);
    }
    return 0;
}
}

int main(int argc, char ** argv) {
    try {
        return run_cli(argc, argv);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
