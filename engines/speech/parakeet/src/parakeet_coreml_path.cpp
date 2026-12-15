#include "parakeet_coreml_path.h"

#include <algorithm>
#include <iterator>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>

namespace parakeet {
namespace {

constexpr std::array<const char *, 11> kQuantTags = {
    "f32", "f16", "bf16", "q8_0", "q5_0", "q4_0", "q6_k", "q5_k", "q4_k", "mxfp4", "nvfp4",
};
constexpr std::array<const char *, 1> kQuantQualifiers = {"imat"};
constexpr const char * kDiarizerInfix = "-diarizer-";
constexpr const char * kSidecarExtension = ".mlmodelc";
constexpr int kDecimalBase = 10;

template <std::size_t N>
bool contains_token(const std::array<const char *, N> & tokens, const std::string & token) {
    for (const char * candidate : tokens) {
        if (token == candidate) {
            return true;
        }
    }
    return false;
}

bool is_quant_tag(const std::string & token) {
    return contains_token(kQuantTags, token);
}

bool is_quant_qualifier(const std::string & token) {
    return contains_token(kQuantQualifiers, token);
}

std::size_t basename_separator(const std::string & path, std::size_t slash) {
    const std::size_t sep = path.find_last_of(".-");
    if (sep == std::string::npos) {
        return std::string::npos;
    }
    if (slash != std::string::npos && sep <= slash) {
        return std::string::npos;
    }
    return sep;
}

std::string without_trailing_token(const std::string & path, std::size_t slash,
                                   bool (*matches)(const std::string &)) {
    const std::size_t sep = basename_separator(path, slash);
    if (sep == std::string::npos || !matches(path.substr(sep + 1))) {
        return path;
    }
    return path.substr(0, sep);
}

std::string without_quant_suffix(const std::string & path, std::size_t slash) {
    const std::string unqualified = without_trailing_token(path, slash, is_quant_qualifier);
    const std::string base = without_trailing_token(unqualified, slash, is_quant_tag);
    return base.size() < unqualified.size() ? base : path;
}

}  // namespace

static std::string coreml_sidecar_base(const std::string & gguf_path) {
    std::string path  = gguf_path;
    const std::size_t slash = path.find_last_of("/\\");

    const std::size_t dot = path.rfind('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        path.erase(dot);
    }

    return without_quant_suffix(path, slash);
}

std::string coreml_encoder_sidecar_path(const std::string & gguf_path) {
    return coreml_sidecar_base(gguf_path) + "-encoder.mlmodelc";
}

std::string coreml_eu_other_sidecar_path(const std::string & gguf_path) {
    return coreml_sidecar_base(gguf_path) + "-encoder-other.mlmodelc";
}

std::string coreml_eu_shared_sidecar_path(const std::string & gguf_path) {
    return coreml_sidecar_base(gguf_path) + "-encoder-shared.mlmodelc";
}

std::string coreml_eu_gate_sidecar_path(const std::string & gguf_path) {
    return coreml_sidecar_base(gguf_path) + "-encoder-gate.mlmodelc";
}

std::string coreml_eu_precise_sidecar_path(const std::string & gguf_path, bool adapters, int mel_frames) {
    return coreml_sidecar_base(gguf_path) + (adapters ? "-encoder-other-fp32-" : "-encoder-fp32-") +
        std::to_string(mel_frames) + kSidecarExtension;
}

std::string coreml_eu_flexible_sidecar_path(const std::string & gguf_path, bool adapters) {
    return coreml_sidecar_base(gguf_path) +
        (adapters ? "-encoder-other-flexible.mlmodelc" : "-encoder-flexible.mlmodelc");
}

std::string coreml_bypass_encoder_sidecar_path(const std::string & gguf_path) {
    return coreml_sidecar_base(gguf_path) + "-encoder-bypass-pre-encode.mlmodelc";
}

std::string coreml_decoder_sidecar_path(const std::string & gguf_path) {
    return coreml_sidecar_base(gguf_path) + "-decoder.mlmodelc";
}

std::string coreml_diarizer_sidecar_path(const std::string & gguf_path, int capacity) {
    return coreml_sidecar_base(gguf_path) + kDiarizerInfix + std::to_string(capacity) +
        kSidecarExtension;
}

static bool ends_with(const std::string & value, const std::string & suffix) {
    return value.size() >= suffix.size() &&
        value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static bool all_digits(const std::string & value) {
    if (value.empty()) return false;
    for (unsigned char character : value) {
        if (!std::isdigit(character)) return false;
    }
    return true;
}

int coreml_diarizer_sidecar_capacity(const std::string & gguf_path,
                                     const std::string & candidate_path) {
    const std::string prefix = coreml_sidecar_base(gguf_path) + kDiarizerInfix;
    const std::string extension = kSidecarExtension;
    if (candidate_path.size() <= prefix.size() + extension.size() ||
        candidate_path.compare(0, prefix.size(), prefix) != 0 ||
        !ends_with(candidate_path, extension)) {
        return 0;
    }
    const std::string digits = candidate_path.substr(
        prefix.size(), candidate_path.size() - prefix.size() - extension.size());
    if (!all_digits(digits) || digits.size() >= std::to_string(INT32_MAX).size()) return 0;
    return static_cast<int>(std::stol(digits, nullptr, kDecimalBase));
}

int coreml_diarizer_capacity_for(const std::vector<int> & sorted_capacities, int frames) {
    if (frames <= 0) return 0;
    for (int capacity : sorted_capacities) {
        if (capacity >= frames) return capacity;
    }
    return 0;
}

namespace {

constexpr uint64_t kAneWeightCopies = 2;
constexpr uint64_t kCoremlRuntimeBytes = 160ull * 1024 * 1024;

bool bundle_loaded(const std::vector<CoremlFrameRange> & ranges,
                   const std::vector<int> & capacities, int capacity) {
    return std::any_of(ranges.begin(), ranges.end(), [&](const CoremlFrameRange & range) {
        const int first = coreml_diarizer_capacity_for(capacities, range.min_frames);
        const int last = coreml_diarizer_capacity_for(capacities, range.max_frames);
        return first > 0 && capacity >= first && (last == 0 || capacity <= last);
    });
}

std::vector<int> bundle_capacities(const std::vector<CoremlDiarizerBundle> & bundles) {
    std::vector<int> capacities(bundles.size());
    std::transform(bundles.begin(), bundles.end(), capacities.begin(),
                   [](const CoremlDiarizerBundle & bundle) { return bundle.capacity; });
    return capacities;
}

struct LoadedWeights {
    int bundles = 0;
    uint64_t bytes = 0;
};

LoadedWeights loaded_weights(const std::vector<CoremlDiarizerBundle> & bundles,
                             const std::vector<CoremlFrameRange> & ranges) {
    const std::vector<int> capacities = bundle_capacities(bundles);
    LoadedWeights loaded;
    for (const CoremlDiarizerBundle & bundle : bundles) {
        if (!bundle_loaded(ranges, capacities, bundle.capacity)) continue;
        ++loaded.bundles;
        loaded.bytes += bundle.weights_bytes;
    }
    return loaded;
}

}  // namespace

std::vector<int> coreml_diarizer_loaded_capacities(const std::vector<int> & sorted_capacities,
                                                   const std::vector<CoremlFrameRange> & ranges) {
    std::vector<int> out;
    for (int capacity : sorted_capacities) {
        if (bundle_loaded(ranges, sorted_capacities, capacity)) out.push_back(capacity);
    }
    return out;
}

uint64_t coreml_diarizer_bundle_set_resident_bytes(int bundles, uint64_t weights_bytes) {
    return bundles == 0 ? 0 : kAneWeightCopies * weights_bytes + kCoremlRuntimeBytes;
}

uint64_t coreml_diarizer_resident_bytes(const std::vector<CoremlDiarizerBundle> & bundles,
                                        const std::vector<CoremlFrameRange> & ranges) {
    const LoadedWeights loaded = loaded_weights(bundles, ranges);
    return coreml_diarizer_bundle_set_resident_bytes(loaded.bundles, loaded.bytes);
}

std::vector<CoremlDiarizerBundle> coreml_diarizer_loaded_bundles(
        const std::vector<CoremlDiarizerBundle> & bundles, const std::vector<CoremlFrameRange> & ranges) {
    const std::vector<int> capacities = bundle_capacities(bundles);
    std::vector<CoremlDiarizerBundle> loaded;
    std::copy_if(bundles.begin(), bundles.end(), std::back_inserter(loaded),
                 [&](const CoremlDiarizerBundle & b) { return bundle_loaded(ranges, capacities, b.capacity); });
    return loaded;
}

std::vector<CoremlFrameRange> coreml_diarizer_construction_ranges(CoremlDiarizerPrewarm prewarm) {
    switch (prewarm) {
        case CoremlDiarizerPrewarm::none: return {};
        case CoremlDiarizerPrewarm::minimal: return {CoremlFrameRange{1, 1}};
        case CoremlDiarizerPrewarm::all: return {CoremlFrameRange{1, INT32_MAX}};
    }
    return {};
}

}  // namespace parakeet
