#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace fabric::marian {

class bergamot_checkpoint {
public:
    struct tensor {
        std::vector<int64_t> shape;
        std::vector<float> values;
        float weight_multiplier = 0.0f;
    };

    struct tied_embedding {
        int64_t vocab;
        bool quantized;
    };

    explicit bergamot_checkpoint(const std::filesystem::path & path);

    std::string read_config();

    void validate_tensor(std::string_view name, const std::vector<int64_t> & shape, bool quantized) const;
    tied_embedding validate_tied_embedding(int64_t width) const;
    float read_scalar(std::string_view name, bool allow_quantized);

    // Intgemm projection matrices are stored transposed. The values retain that layout.
    tensor read_tensor(std::string_view name, bool dequantize = true);
    float read_weight_multiplier(std::string_view name);

private:
    struct item {
        uint64_t type;
        uint64_t size;
        uint64_t offset;
        std::vector<int64_t> shape;
    };

    void read(void * data, uint64_t size);
    uint64_t read_integer(size_t width);
    void seek(uint64_t position);
    const item & find(std::string_view name) const;
    static uint64_t element_count(const item & entry);

    std::ifstream input;
    uint64_t file_size;
    uint64_t position = 0;
    std::map<std::string, item, std::less<>> items;
};

}
