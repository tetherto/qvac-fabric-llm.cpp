#pragma once

#include "expert_stream.h"
#include "gguf.h"

#include <sys/clonefile.h>
#include <sys/statvfs.h>

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace qwen_chat {

namespace fs                        = std::filesystem;
constexpr size_t mib                = 1024 * 1024;
constexpr size_t qwen4_layer_count  = 40;
constexpr size_t qwen4_expert_count = 256;
constexpr size_t qwen4_route_count  = 8;
constexpr size_t qwen4_projections  = 3;

inline void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

inline void require_system(bool ok, const char * message) {
    if (!ok) {
        throw std::system_error(errno, std::generic_category(), message);
    }
}

class temporary_directory {
  public:
    temporary_directory()                                        = default;
    temporary_directory(const temporary_directory &)             = delete;
    temporary_directory & operator=(const temporary_directory &) = delete;

    void create(const fs::path & parent) {
        auto pattern = (parent / ".qwen-chat-XXXXXXXX").string();
        require_system(mkdtemp(pattern.data()) != nullptr, "Create model scratch directory");
        path = pattern;
    }

    ~temporary_directory() {
        if (!path.empty()) {
            std::error_code error;
            fs::remove_all(path, error);
        }
    }

    fs::path path;
};

inline uint64_t metadata_number(const std::string & json, const char * field) {
    const std::string key    = '"' + std::string(field) + '"';
    const auto        key_at = json.find(key);
    const auto        colon  = json.find(':', key_at);
    const auto        begin  = colon == std::string::npos ? colon : json.find_first_not_of(" \t\r\n", colon + 1);
    uint64_t          value  = 0;
    require(begin != std::string::npos &&
                std::from_chars(json.data() + begin, json.data() + json.size(), value).ec == std::errc{},
            "Invalid expert pack manifest");
    return value;
}

class inventory {
  public:
    explicit inventory(const fs::path & model) : path(model), metadata(gguf_init_from_file(model.c_str(), { true, nullptr }), gguf_free) {
        require(metadata != nullptr, "Cannot open GGUF metadata");
        const auto arch = gguf_find_key(metadata.get(), "general.architecture");
        require(arch >= 0 && gguf_get_kv_type(metadata.get(), arch) == GGUF_TYPE_STRING &&
                    std::string_view(gguf_get_val_str(metadata.get(), arch)) == "qwen4exp",
                "This build expects a Qwen4-35B-A3B GGUF");
        layers  = value("qwen4exp.block_count");
        experts = value("qwen4exp.expert_count");
        require(layers == qwen4_layer_count && experts == qwen4_expert_count &&
                    value("qwen4exp.expert_used_count") == qwen4_route_count,
                "This build expects 40 layers, 256 experts and 8 selected per token");
        const auto size        = fs::file_size(model);
        const auto data_offset = gguf_get_data_offset(metadata.get());
        require(data_offset <= size, "GGUF data begins outside the file");
        std::vector<unsigned> planes(layers);
        for (int64_t tensor = 0; tensor < gguf_get_n_tensors(metadata.get()); ++tensor) {
            const char *           name = gguf_get_tensor_name(metadata.get(), tensor);
            const std::string_view label(name);
            const int              plane = expert_plane(label);
            if (plane < 0) {
                continue;
            }
            require(label.starts_with("blk."), "Unexpected expert tensor name");
            const auto dot = label.find('.', 4);
            require(dot != label.npos, "Missing expert tensor layer");
            size_t     layer  = 0;
            const auto parsed = std::from_chars(label.data() + 4, label.data() + dot, layer);
            require(parsed.ec == std::errc{} && parsed.ptr == label.data() + dot && layer < layers &&
                        (planes[layer] & (1U << plane)) == 0,
                    "Invalid or duplicated expert tensor");
            const auto * shape  = gguf_get_tensor_ne(metadata.get(), tensor);
            const auto   length = gguf_get_tensor_size(metadata.get(), tensor);
            const auto   offset = gguf_get_tensor_offset(metadata.get(), tensor);
            require(shape[2] == static_cast<int64_t>(experts) && shape[3] == 1 && length > 0 &&
                        length % experts == 0 && offset <= size - data_offset && length <= size - data_offset - offset,
                    "Expert tensor is outside the GGUF or has an unexpected shape");
            planes[layer] |= 1U << plane;
            tensors.push_back({ name, data_offset + offset, length / experts, layer, experts, 0 });
            bf16_experts += static_cast<size_t>(gguf_get_tensor_type(metadata.get(), tensor) == GGML_TYPE_BF16);
        }
        require(std::all_of(planes.begin(), planes.end(), [](unsigned mask) { return mask == 7; }),
                "Qwen4 GGUF is missing expert weights");
        std::sort(tensors.begin(), tensors.end(), [](const auto & a, const auto & b) { return a.offset < b.offset; });
        for (size_t i = 1; i < tensors.size(); ++i) {
            const auto & previous = tensors[i - 1];
            require(previous.offset + previous.stride * previous.experts <= tensors[i].offset,
                    "The GGUF has overlapping expert tensors");
        }
    }

    void attach_pack(const fs::path & weights) {
        const size_t                                   page = static_cast<size_t>(getpagesize());
        std::vector<std::array<ExpertTensorSpec *, 3>> order(layers);
        for (auto & tensor : tensors) {
            order[tensor.layer][expert_plane(tensor.name)] = &tensor;
        }
        size_t next = 0;
        for (auto & projections : order) {
            size_t payload = 0;
            for (auto * projection : projections) {
                projection->packed_offset = payload;
                payload += projection->stride;
            }
            const auto stride = (payload + page - 1) / page * page;
            pack.push_back({ next, stride, payload });
            next += stride * experts;
        }
        struct stat info{};
        require_system(stat(path.c_str(), &info) == 0, "Stat the source GGUF");
        const auto mtime         = uint64_t(info.st_mtimespec.tv_sec) * 1000000000ULL + uint64_t(info.st_mtimespec.tv_nsec);
        auto       manifest_path = weights;
        manifest_path.replace_extension(".json");
        std::ifstream input(manifest_path);
        require(bool(input), "Cannot open the expert pack manifest");
        const std::string manifest((std::istreambuf_iterator<char>(input)), {});
        require(metadata_number(manifest, "gguf_bytes") == uint64_t(info.st_size) &&
                    metadata_number(manifest, "gguf_mtime_ns") == mtime && metadata_number(manifest, "alignment") == page &&
                    metadata_number(manifest, "pack_bytes") == next && fs::file_size(weights) == next,
                "Expert pack does not match this GGUF");
    }

    fs::path                      path;
    size_t                        layers       = 0;
    size_t                        experts      = 0;
    size_t                        bf16_experts = 0;
    std::vector<ExpertTensorSpec> tensors;
    std::vector<ExpertPackSpec>   pack;

  private:
    size_t value(const char * key) const {
        const auto id = gguf_find_key(metadata.get(), key);
        require(id >= 0 && gguf_get_kv_type(metadata.get(), id) == GGUF_TYPE_UINT32, "Invalid Qwen4 expert metadata");
        return gguf_get_val_u32(metadata.get(), id);
    }

    static int expert_plane(std::string_view name) {
        if (name.ends_with(".ffn_gate_exps.weight")) {
            return 0;
        }
        if (name.ends_with(".ffn_up_exps.weight")) {
            return 1;
        }
        if (name.ends_with(".ffn_down_exps.weight")) {
            return 2;
        }
        return -1;
    }

    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata;
};

inline void clear_file_edge(int fd, size_t begin, size_t end) {
    if (begin == end) {
        return;
    }
    const std::vector<unsigned char> zeros(end - begin, 0);
    size_t                           written = 0;
    while (written < zeros.size()) {
        const auto count = pwrite(fd, zeros.data() + written, zeros.size() - written, static_cast<off_t>(begin + written));
        if (count < 0 && errno == EINTR) {
            continue;
        }
        require_system(count >= 0, "Write the expert range boundary");
        require(count != 0, "Short write at expert range boundary");
        written += static_cast<size_t>(count);
    }
}

inline void create_sparse_shadow(const inventory & inventory, const fs::path & shadow) {
    require_system(clonefile(inventory.path.c_str(), shadow.c_str(), 0) == 0, "Clone GGUF on APFS");
    struct statvfs info{};
    require_system(statvfs(shadow.c_str(), &info) == 0, "Read filesystem block size");
    require(info.f_frsize > 0, "Missing filesystem block size");
    const auto block = static_cast<size_t>(info.f_frsize);
    const int  fd    = open(shadow.c_str(), O_RDWR | O_CLOEXEC);
    require_system(fd >= 0, "Open the sparse GGUF clone");
    try {
        for (const auto & tensor : inventory.tensors) {
            const size_t begin = tensor.offset;
            const size_t end   = begin + tensor.stride * tensor.experts;
            const size_t first = std::min(end, (begin + block - 1) / block * block);
            const size_t last  = std::max(first, end / block * block);
            if (last > first) {
                fpunchhole_t range{ 0, 0, static_cast<off_t>(first), static_cast<off_t>(last - first) };
                require_system(fcntl(fd, F_PUNCHHOLE, &range) == 0, "Punch an expert weight range");
            }
            clear_file_edge(fd, begin, first);
            clear_file_edge(fd, last, end);
        }
    } catch (...) {
        close(fd);
        throw;
    }
    require_system(close(fd) == 0, "Close the sparse GGUF clone");
}

}  // namespace qwen_chat
