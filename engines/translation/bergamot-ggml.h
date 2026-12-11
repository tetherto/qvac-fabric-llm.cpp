#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

namespace fabric::marian {

class bergamot_unsupported : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct bergamot_decode_options {
    size_t beam_size = 1;
    float normalize = 1.0f;
    float max_length_factor = 2.5f;
    int32_t eos = 0;
    int32_t unk = 1;
};

// CPU inference for Bergamot's tied-embedding intgemm8 Transformer with an SSRU decoder.
class bergamot_model {
public:
    explicit bergamot_model(const std::filesystem::path & path, int threads = 1);
    ~bergamot_model();

    // Pass the source EOS as the last token. The result retains the target EOS if emitted.
    // Calls on the same instance must be serialized.
    std::vector<int32_t> translate(const std::vector<int32_t> & source, const bergamot_decode_options & options);

private:
    struct impl;
    std::unique_ptr<impl> model;
};

}
