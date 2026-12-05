#pragma once

#if __has_include(<spirv/unified1/spirv.hpp>)
#    include <spirv/unified1/spirv.hpp>
#elif __has_include(<spirv-headers/spirv.hpp>)
#    include <spirv-headers/spirv.hpp>
#else
#    include <spirv.hpp>
#endif

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ggml_vk_spirv {

struct float_controls {
    bool rte_fp16;
    bool denorm_preserve_fp16;
    bool signed_zero_inf_nan_preserve_fp32;
};

struct float_control_patch {
    struct control {
        spv::Capability cap;
        spv::ExecutionMode mode;
        uint32_t width;
        bool add_cap, add_mode;

        control(spv::Capability cap, spv::ExecutionMode mode, uint32_t width, bool enable)
            : cap(cap), mode(mode), width(width), add_cap(enable), add_mode(enable) {}
    } controls[3];
    static constexpr char extension[] = "SPV_KHR_float_controls";
    static constexpr size_t extension_words = 1 + (sizeof(extension) + sizeof(uint32_t) - 1) / sizeof(uint32_t);
    static constexpr size_t header_words = 5;
    size_t cap_end = header_words, ext_end = header_words, exec_end = header_words;
    bool add_extension = true;
    uint32_t entry = 0;

    void omit_existing(const uint32_t * inst, uint32_t op, uint32_t len) {
        if (op == spv::OpExtension && len == extension_words && !std::memcmp(inst + 1, extension, sizeof(extension))) {
            add_extension = false;
        } else if (op == spv::OpCapability || op == spv::OpExecutionMode) {
            for (auto & c : controls) {
                if (op == spv::OpCapability && inst[1] == c.cap) {
                    c.add_cap = false;
                } else if (op == spv::OpExecutionMode && len == 4 && inst[1] == entry && inst[2] == c.mode && inst[3] == c.width) {
                    c.add_mode = false;
                }
            }
        }
    }

    void scan(const uint32_t * code, size_t words, bool merge_existing) {
        for (size_t pos = header_words; pos < words;) {
            const uint32_t op = code[pos] & spv::OpCodeMask;
            const uint32_t len = code[pos] >> spv::WordCountShift;
            assert(len && len <= words - pos);
            if (op == spv::OpCapability) {
                cap_end = ext_end = pos + len;
            } else if (op == spv::OpExtension) {
                ext_end = pos + len;
            } else if (op == spv::OpEntryPoint) {
                entry = code[pos + 2];
                exec_end = pos + len;
            } else if (op == spv::OpExecutionMode || op == spv::OpExecutionModeId) {
                exec_end = pos + len;
            } else if (entry != 0) {
                break;
            }
            if (merge_existing) {
                omit_existing(code + pos, op, len);
            }
            pos += len;
        }
        assert(entry != 0);
    }

    size_t extra_words() const {
        size_t n = add_extension ? extension_words : 0;
        for (const auto & c : controls) {
            n += 2 * c.add_cap + 4 * c.add_mode;
        }
        return n;
    }

    std::vector<uint32_t> emit(const uint32_t * code, size_t words) const {
        const size_t extra = extra_words();
        if (!extra) {
            return {};
        }
        std::vector<uint32_t> out;
        out.reserve(words + extra);
        out.insert(out.end(), code, code + cap_end);
        for (const auto & c : controls) {
            if (c.add_cap) {
                out.insert(out.end(), {(2u << spv::WordCountShift) | spv::OpCapability, static_cast<uint32_t>(c.cap)});
            }
        }
        out.insert(out.end(), code + cap_end, code + ext_end);
        if (add_extension) {
            uint32_t ext[extension_words] = {(extension_words << spv::WordCountShift) | spv::OpExtension};
            std::memcpy(ext + 1, extension, sizeof(extension));
            out.insert(out.end(), ext, ext + extension_words);
        }
        out.insert(out.end(), code + ext_end, code + exec_end);
        for (const auto & c : controls) {
            if (c.add_mode) {
                out.insert(out.end(), {(4u << spv::WordCountShift) | spv::OpExecutionMode, entry, static_cast<uint32_t>(c.mode), c.width});
            }
        }
        out.insert(out.end(), code + exec_end, code + words);
        return out;
    }
};

// Input is an embedded, single-entry-point compute shader. Empty output means use the original bytes.
inline std::vector<uint32_t> patch_float_controls(const uint32_t * code, size_t words, float_controls request) {
    if (!request.rte_fp16 && !request.denorm_preserve_fp16 && !request.signed_zero_inf_nan_preserve_fp32) {
        return {};
    }
    // Keep the fp16-only patch's original order and bytes; only the opt-in patch merges existing declarations.
    float_control_patch patch {{
        {spv::CapabilityDenormPreserve, spv::ExecutionModeDenormPreserve, 16, request.denorm_preserve_fp16},
        {spv::CapabilityRoundingModeRTE, spv::ExecutionModeRoundingModeRTE, 16, request.rte_fp16},
        {spv::CapabilitySignedZeroInfNanPreserve, spv::ExecutionModeSignedZeroInfNanPreserve, 32, request.signed_zero_inf_nan_preserve_fp32},
    }};
    patch.scan(code, words, request.signed_zero_inf_nan_preserve_fp32);
    return patch.emit(code, words);
}

} // namespace ggml_vk_spirv
