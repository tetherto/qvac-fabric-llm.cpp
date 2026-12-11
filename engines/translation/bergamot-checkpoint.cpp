#include "bergamot-checkpoint.h"

#include "ggml.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace fabric::marian {
namespace {

constexpr uint64_t format_version = 1;
constexpr uint64_t type_i8 = 0x0101;
constexpr uint64_t type_f32 = 0x0404;
constexpr uint64_t type_intgemm8 = 0x4101;
constexpr uint64_t max_embedding_elements = 64 * 1024 * 1024; // 256 MiB expanded to F32.

struct item_header {
    uint64_t name_size;
    uint64_t type;
    uint64_t rank;
    uint64_t size;
};

uint64_t decode_le(const uint8_t * bytes, size_t width) {
    uint64_t value = 0;
    for (size_t i = 0; i < width; ++i) {
        value |= uint64_t(bytes[i]) << (8 * i);
    }
    return value;
}

float decode_f32(const uint8_t * bytes) {
    const uint32_t bits = static_cast<uint32_t>(decode_le(bytes, sizeof(uint32_t)));
    static_assert(sizeof(float) == sizeof(bits));
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

}

bergamot_checkpoint::bergamot_checkpoint(const std::filesystem::path & path)
    : input(path, std::ios::binary | std::ios::ate) {
    const auto end = input.tellg();
    if (end < 0) {
        throw std::runtime_error("cannot open Bergamot checkpoint");
    }
    file_size = static_cast<uint64_t>(end);
    seek(0);

    if (read_integer(8) != format_version) {
        throw std::runtime_error("unsupported Bergamot checkpoint version");
    }
    const uint64_t count = read_integer(8);
    if (count == 0 || count > (file_size - position) / (4 * sizeof(uint64_t))) {
        throw std::runtime_error("invalid Bergamot checkpoint tensor count");
    }

    std::vector<item_header> headers;
    for (uint64_t i = 0; i < count; ++i) {
        const item_header header { read_integer(8), read_integer(8), read_integer(8), read_integer(8) };
        if (header.name_size < 2 || header.name_size > GGML_MAX_NAME || header.rank == 0 ||
                header.rank > GGML_MAX_DIMS || header.size == 0 || header.size > file_size) {
            throw std::runtime_error("invalid Bergamot checkpoint tensor header");
        }
        headers.push_back(header);
    }

    std::vector<item *> ordered;
    ordered.reserve(headers.size());
    for (const auto & header : headers) {
        std::string name(static_cast<size_t>(header.name_size), '\0');
        read(name.data(), header.name_size);
        if (name.find('\0') != name.size() - 1) {
            throw std::runtime_error("invalid Bergamot checkpoint tensor name");
        }
        name.pop_back();
        const auto [it, inserted] = items.emplace(std::move(name), item { header.type, header.size, 0, {} });
        if (!inserted) {
            throw std::runtime_error("duplicate Bergamot checkpoint tensor");
        }
        ordered.push_back(&it->second);
    }
    for (size_t i = 0; i < headers.size(); ++i) {
        for (uint64_t axis = 0; axis < headers[i].rank; ++axis) {
            const uint64_t dim = read_integer(4);
            if (dim == 0 || dim > std::numeric_limits<int32_t>::max()) {
                throw std::runtime_error("invalid Bergamot checkpoint tensor dimension");
            }
            ordered[i]->shape.push_back(static_cast<int64_t>(dim));
        }
    }

    const uint64_t padding = read_integer(8);
    if (padding > file_size - position) {
        throw std::runtime_error("truncated Bergamot checkpoint padding");
    }
    uint64_t offset = position + padding;
    for (auto * tensor : ordered) {
        if (tensor->size > file_size - offset) {
            throw std::runtime_error("truncated Bergamot checkpoint tensor data");
        }
        tensor->offset = offset;
        offset += tensor->size;
    }
}

std::string bergamot_checkpoint::read_config() {
    const auto & entry = find("special:model.yml");
    if (entry.type != type_i8 || entry.shape.size() != 1 || uint64_t(entry.shape[0]) > entry.size) {
        throw std::runtime_error("invalid Bergamot checkpoint configuration");
    }
    std::string config(static_cast<size_t>(entry.shape[0]), '\0');
    seek(entry.offset);
    read(config.data(), config.size());
    if (config.find('\0') != config.size() - 1) {
        throw std::runtime_error("invalid Bergamot checkpoint configuration text");
    }
    config.pop_back();
    return config;
}

uint64_t bergamot_checkpoint::element_count(const item & entry) {
    const bool quantized = entry.type == type_intgemm8;
    const uint64_t trailer = quantized ? sizeof(float) : 0;
    const uint64_t width = quantized ? 1 : sizeof(float);
    if (entry.size < trailer) {
        throw std::runtime_error("truncated Bergamot checkpoint tensor");
    }
    const uint64_t capacity = (entry.size - trailer) / width;
    uint64_t elements = 1;
    for (const auto dim : entry.shape) {
        if (uint64_t(dim) > capacity / elements) {
            throw std::runtime_error("truncated Bergamot checkpoint tensor");
        }
        elements *= uint64_t(dim);
    }
    return elements;
}

void bergamot_checkpoint::validate_tensor(std::string_view name, const std::vector<int64_t> & shape, bool quantized) const {
    const auto & entry = find(name);
    if (entry.shape != shape || entry.type != (quantized ? type_intgemm8 : type_f32)) {
        throw std::runtime_error("unexpected Bergamot checkpoint tensor shape or type: " + std::string(name));
    }
    element_count(entry);
}

bergamot_checkpoint::tied_embedding bergamot_checkpoint::validate_tied_embedding(int64_t width) const {
    const auto & entry = find("Wemb");
    const bool quantized = entry.type == type_intgemm8;
    if ((!quantized && entry.type != type_f32) || entry.shape.size() != 2 || entry.shape[1] != width ||
            element_count(entry) > max_embedding_elements) {
        throw std::runtime_error("invalid Bergamot tied embedding");
    }
    return { entry.shape[0], quantized };
}

float bergamot_checkpoint::read_scalar(std::string_view name, bool allow_quantized) {
    const auto & entry = find(name);
    if ((entry.type != type_f32 && !(allow_quantized && entry.type == type_intgemm8)) || element_count(entry) != 1) {
        throw std::runtime_error("invalid Bergamot scalar shape or type: " + std::string(name));
    }
    return read_tensor(name).values.front();
}

float bergamot_checkpoint::read_weight_multiplier(std::string_view name) {
    const auto & entry = find(name);
    if (entry.type != type_intgemm8) {
        throw std::runtime_error("expected intgemm8 tensor: " + std::string(name));
    }
    seek(entry.offset + element_count(entry));
    uint8_t bytes[sizeof(float)];
    read(bytes, sizeof(bytes));
    const float multiplier = decode_f32(bytes);
    if (!std::isfinite(multiplier) || multiplier <= 0.0f || !std::isfinite(128.0f / multiplier)) {
        throw std::runtime_error("invalid Bergamot checkpoint tensor scale: " + std::string(name));
    }
    return multiplier;
}

bergamot_checkpoint::tensor bergamot_checkpoint::read_tensor(std::string_view name, bool dequantize) {
    const auto & entry = find(name);
    const bool quantized = entry.type == type_intgemm8;
    if (!quantized && entry.type != type_f32) {
        throw std::runtime_error("unsupported Bergamot checkpoint tensor type: " + std::string(name));
    }
    const uint64_t trailer = quantized ? sizeof(float) : 0;
    const uint64_t width = quantized ? 1 : sizeof(float);
    const uint64_t elements = element_count(entry);
    const uint64_t payload_size = elements * width + trailer;
    if (payload_size > std::numeric_limits<size_t>::max() || elements > std::vector<float>().max_size()) {
        throw std::runtime_error("Bergamot checkpoint tensor is too large: " + std::string(name));
    }
    std::vector<uint8_t> payload(static_cast<size_t>(payload_size));
    seek(entry.offset);
    read(payload.data(), payload_size);

    tensor result { entry.shape, std::vector<float>(static_cast<size_t>(elements)) };
    if (quantized) {
        const float multiplier = decode_f32(payload.data() + elements);
        if (!std::isfinite(multiplier) || multiplier <= 0.0f || !std::isfinite(128.0f / multiplier)) {
            throw std::runtime_error("invalid Bergamot checkpoint tensor scale: " + std::string(name));
        }
        const float scale = dequantize ? 1.0f / multiplier : 1.0f;
        result.weight_multiplier = multiplier;
        for (size_t i = 0; i < result.values.size(); ++i) {
            const int value = payload[i] < 128 ? payload[i] : int(payload[i]) - 256;
            result.values[i] = value * scale;
        }
    } else {
        for (size_t i = 0; i < result.values.size(); ++i) {
            result.values[i] = decode_f32(payload.data() + i * sizeof(float));
        }
    }
    return result;
}

void bergamot_checkpoint::read(void * data, uint64_t size) {
    if (size > file_size - position || size > uint64_t(std::numeric_limits<std::streamsize>::max()) ||
            !input.read(static_cast<char *>(data), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("truncated Bergamot checkpoint");
    }
    position += size;
}

uint64_t bergamot_checkpoint::read_integer(size_t width) {
    uint8_t bytes[sizeof(uint64_t)];
    read(bytes, width);
    return decode_le(bytes, width);
}

void bergamot_checkpoint::seek(uint64_t offset) {
    if (!input.seekg(static_cast<std::streamoff>(offset))) {
        throw std::runtime_error("cannot seek in Bergamot checkpoint");
    }
    position = offset;
}

const bergamot_checkpoint::item & bergamot_checkpoint::find(std::string_view name) const {
    const auto it = items.find(name);
    if (it == items.end()) {
        throw std::runtime_error("missing Bergamot checkpoint tensor: " + std::string(name));
    }
    return it->second;
}

}
